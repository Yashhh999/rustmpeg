//! `libavcodec/fflcms2.c` (FFmpeg release/9.1) — literal port.
//!
//! The upstream file is a thin wrapper around [LittleCMS 2] (lcms2): it builds
//! ICC profiles from `AVColorPrimariesDesc` + transfer characteristics, attaches
//! them to frames, sanitizes broken ICCv4 white points, and reads primaries /
//! detects transfer functions back out of arbitrary ICC profiles.
//!
//! This crate forbids `unsafe` and external crates, so the lcms2 API surface the
//! wrapper touches is reimplemented here as a self-contained, bit-exact
//! pure-Rust subset.  The subset covers exactly the calls made by
//! `fflcms2.c`:
//!
//! * context management (`cmsCreateContext`, `cmsSetLogErrorHandlerTHR`, …)
//! * tone curves (`cmsBuildGamma`, `cmsBuildParametricToneCurve`,
//!   `cmsFreeToneCurve`, `cmsEvalToneCurveFloat`, `cmsReverseToneCurve`)
//! * profile creation (`cmsCreateRGBProfileTHR`, `cmsCreateGrayProfileTHR`,
//!   `cmsCreateXYZProfileTHR`), tag read/write and `cmsSaveProfileToMem`
//!   (full ICC serialisation of the tag set those creators emit)
//! * transforms (`cmsCreateTransformTHR`, `cmsDoTransform`,
//!   `cmsDeleteTransform`, `cmsSetAdaptationStateTHR`) for the matrix-shaper
//!   RGB→XYZ and RGB→GRAY float pipelines the wrapper uses
//! * white point / chromatic adaptation helpers (`cmsD50_xyY`, …)
//!
//! The arithmetic follows the C source literally: `f64` parametric evaluation,
//! `f32` pipeline storage (lcms2's `cmsFloat32Number`), `_cmsQuickSaturateWord`
//! fast-floor rounding, s15Fixed16 tag encoding, and the ICC byte layout.
//!
//! The FFmpeg-side functions (`ff_icc_context_init`, `ff_icc_profile_generate`,
//! `ff_icc_profile_attach`, `ff_icc_profile_sanitize`,
//! `ff_icc_profile_read_primaries`, `ff_icc_profile_detect_transfer`) are a
//! line-by-line port of the C, including the exact `AVERROR` return codes.
//!
//! [LittleCMS 2]: https://github.com/mm2/Little-CMS
//!
//! ## Verified against
//!
//! Oracle fixtures were produced by compiling the real `fflcms2.c` (release/9.1)
//! against real lcms2 2.18 and real FFmpeg 9.1 `libavutil` (Gyan shared build,
//! libavutil 61.19.100) with MSYS2 gcc 16.2 UCRT64.  See
//! `tests/oracle_video_fflcms2.rs`.
//!
//! ## Documented limits
//!
//! * Only the lcms2 API used by `fflcms2.c` is implemented.  CLUT-based
//!   profiles, named-color profiles, Lab PCS, floating-point DToB/BToD tags,
//!   gamut checks, black-point compensation and the 16-bit integer transform
//!   path are not modelled (the wrapper never triggers them: its transforms
//!   always have a float output format, so lcms2 selects the float pipeline).
//! * `FFIccContext.avctx` is stored verbatim as an opaque pointer (the C
//!   `void *`), but the per-object `AVClass.log_level_offset` is not applied
//!   when logging, since safe Rust cannot dereference it.  Log message text is
//!   unchanged.
//! * The ICC profile creation date/time header field is set from the current
//!   UTC time, exactly like lcms2's `_cmsGetTime`.  It is therefore
//!   non-deterministic; oracle comparisons mask the 12-byte date field.

use rustmpeg_util::csp::{
    av_csp_primaries_desc_from_id, AVColorPrimariesDesc, AVCOL_PRI_NB, AVCOL_TRC_BT1361_ECG,
    AVCOL_TRC_BT2020_10, AVCOL_TRC_BT2020_12, AVCOL_TRC_BT709, AVCOL_TRC_GAMMA22,
    AVCOL_TRC_GAMMA28, AVCOL_TRC_IEC61966_2_1, AVCOL_TRC_IEC61966_2_4, AVCOL_TRC_LINEAR,
    AVCOL_TRC_LOG, AVCOL_TRC_LOG_SQRT, AVCOL_TRC_NB, AVCOL_TRC_SMPTE170M, AVCOL_TRC_SMPTE240M,
    AVCOL_TRC_SMPTE2084, AVCOL_TRC_SMPTE428, AVCOL_TRC_ARIB_STD_B67, AVCOL_TRC_V_LOG,
};
use rustmpeg_util::error::{
    averror, AVERROR_EXTERNAL, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use rustmpeg_util::frame::{
    av_frame_new_side_data_from_buf, AVBuffer, AVFrame, AV_FRAME_DATA_ICC_PROFILE,
};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_WARNING};
use rustmpeg_util::rational::{
    av_add_q, av_cmp_q, av_div_q, av_d2q, av_make_q, av_sub_q, AVRational,
};

// ============================================================
// SECTION 1 — pure-Rust lcms2 subset
// ============================================================

/// lcms2 `cmsContext` — an opaque context handle.  The C API passes it around
/// as a pointer; here it is a plain struct owning the log callback.
#[derive(Debug, Default)]
pub struct CmsContext {
    /// `cmsSetLogErrorHandlerTHR` callback (the FFmpeg wrapper installs
    /// `log_cb`, which forwards to `av_log`).
    log_cb: Option<fn(u32, &str)>,
}

impl CmsContext {
    fn new() -> Self {
        Self::default()
    }
}

/// lcms2 `cmsUInt32Number` error codes (only the ones the wrapper can observe).
const CMS_ERROR_UNKNOWN_EXTENSION: u32 = 4;

// ---------------------------------------------------------------------
// 1.1 fixed point helpers (lcms2_internal.h)
// ---------------------------------------------------------------------

/// `MAX_ENCODEABLE_XYZ` = `1.0 + 32767.0/32768.0` = `65535.0/32768.0`.
const MAX_ENCODEABLE_XYZ: f64 = 1.0 + 32767.0 / 32768.0;
/// `InpAdj` = `1.0/MAX_ENCODEABLE_XYZ` (1.15 → 0..1 scaling).
const INP_ADJ: f64 = 1.0 / MAX_ENCODEABLE_XYZ;
/// `OutpAdj` = `MAX_ENCODEABLE_XYZ` (0..1 → 1.15 scaling).
const OUTP_ADJ: f64 = MAX_ENCODEABLE_XYZ;
/// `MATRIX_DET_TOLERANCE`.
const MATRIX_DET_TOLERANCE: f64 = 0.0001;
/// `MINUS_INF` / `PLUS_INF` curve segment bounds.
const MINUS_INF: f64 = -1e22;
const PLUS_INF: f64 = 1e22;

/// `_cmsQuickFloor`: fast floor via the 2^36*1.5 magic double (little-endian
/// union trick).  Valid for the -32767..+32767 range used by the curve code.
#[inline]
fn quick_floor(val: f64) -> i32 {
    // 68719476736.0 * 1.5 == 103079215104.0 (2^36 * 1.5)
    const MAGIC: f64 = 103079215104.0;
    let bits = (val + MAGIC).to_bits();
    // temp.halves[0] is the low 32 bits on little-endian; arithmetic >> 16.
    ((bits & 0xFFFF_FFFF) as i32) >> 16
}

/// `_cmsQuickFloorWord`: fast floor restricted to 0..65535.0.
///
/// C: `(cmsUInt16Number) _cmsQuickFloor(d - 32767.0) + 32767U` — the cast to
/// u16 happens *before* the add, and the u32 sum is truncated back to u16.
#[inline]
fn quick_floor_word(d: f64) -> u16 {
    (quick_floor(d - 32767.0) as u16).wrapping_add(32767)
}

/// `_cmsQuickSaturateWord`: round-to-nearest with saturation to [0, 0xffff].
#[inline]
fn quick_saturate_word(d: f64) -> u16 {
    let d = d + 0.5;
    if d <= 0.0 {
        return 0;
    }
    if d >= 65535.0 {
        return 0xffff;
    }
    quick_floor_word(d)
}

/// `FROM_8_TO_16(rgb)` = `(rgb << 8) | rgb`.
#[inline]
fn from_8_to_16(rgb: u8) -> u16 {
    ((rgb as u16) << 8) | rgb as u16
}

// ---------------------------------------------------------------------
// 1.2 3x3 matrix (cmsmtrx.c)
// ---------------------------------------------------------------------

/// `cmsMAT3` — row-major 3x3.  `v[i].n[j]` is row `i`, column `j`.
#[derive(Debug, Clone, Copy)]
struct Mat3 {
    v: [[f64; 3]; 3],
}

impl Mat3 {
    fn identity() -> Self {
        Self {
            v: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// `_cmsMAT3eval`: `Out = M * In`.
    fn eval(&self, inp: [f64; 3]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for i in 0..3 {
            out[i] = self.v[i][0] * inp[0]
                + self.v[i][1] * inp[1]
                + self.v[i][2] * inp[2];
        }
        out
    }

    /// `_cmsMAT3per`: `r = a * b` (matrix product).
    fn per(a: &Mat3, b: &Mat3) -> Mat3 {
        let mut r = Mat3::identity();
        for i in 0..3 {
            for j in 0..3 {
                let mut t = 0.0;
                for k in 0..3 {
                    t += a.v[i][k] * b.v[k][j];
                }
                r.v[i][j] = t;
            }
        }
        r
    }

    /// `_cmsMAT3inverse`: explicit cofactor / determinant.  Returns `None`
    /// when `|det| < MATRIX_DET_TOLERANCE`.
    fn inverse(&self) -> Option<Mat3> {
        // C: _cmsMAT3inverse
        let c0 = self.v[1][1] * self.v[2][2] - self.v[1][2] * self.v[2][1];
        let c1 = -self.v[1][0] * self.v[2][2] + self.v[1][2] * self.v[2][0];
        let c2 = self.v[1][0] * self.v[2][1] - self.v[1][1] * self.v[2][0];
        let det = self.v[0][0] * c0 + self.v[0][1] * c1 + self.v[0][2] * c2;
        if det.abs() < MATRIX_DET_TOLERANCE {
            return None;
        }
        let mut r = Mat3::identity();
        r.v[0][0] = c0 / det;
        r.v[0][1] = (self.v[0][2] * self.v[2][1] - self.v[0][1] * self.v[2][2]) / det;
        r.v[0][2] = (self.v[0][1] * self.v[1][2] - self.v[0][2] * self.v[1][1]) / det;
        r.v[1][0] = c1 / det;
        r.v[1][1] = (self.v[0][0] * self.v[2][2] - self.v[0][2] * self.v[2][0]) / det;
        r.v[1][2] = (self.v[0][2] * self.v[1][0] - self.v[0][0] * self.v[1][2]) / det;
        r.v[2][0] = c2 / det;
        r.v[2][1] = (self.v[0][1] * self.v[2][0] - self.v[0][0] * self.v[2][1]) / det;
        r.v[2][2] = (self.v[0][0] * self.v[1][1] - self.v[0][1] * self.v[1][0]) / det;
        Some(r)
    }
}

// ---------------------------------------------------------------------
// 1.3 tone curves (cmsgamma.c)
// ---------------------------------------------------------------------

/// `cmsCurveSegment` — one segment of a tone curve.
#[derive(Debug, Clone)]
struct CurveSegment {
    x0: f64,
    x1: f64,
    /// Parametric type; 0 means a sampled (tabulated) segment.
    type_: i32,
    /// `Params[10]` (lcms2 uses `cmsFloat64Number Params[10]`).
    params: [f64; 10],
    n_grid_points: u32,
    sampled_points: Option<Vec<f32>>,
}

/// `cmsToneCurve` — a parametric or tabulated tone curve.
#[derive(Debug, Clone)]
pub struct CmsToneCurve {
    n_segments: u32,
    segments: Vec<CurveSegment>,
    n_entries: u32,
    table16: Vec<u16>,
}

impl CmsToneCurve {
    /// `cmsGetToneCurveEstimatedTableEntries`.
    #[must_use]
    pub fn estimated_table_entries(&self) -> u32 {
        self.n_entries
    }

    /// `cmsGetToneCurveEstimatedTable`.
    #[must_use]
    pub fn estimated_table(&self) -> &[u16] {
        &self.table16
    }

    /// `cmsGetToneCurveParametricType`: 0 unless a single segment.
    #[must_use]
    pub fn parametric_type(&self) -> i32 {
        if self.n_segments != 1 {
            return 0;
        }
        self.segments[0].type_
    }

    /// `cmsIsToneCurveDescending`.
    #[must_use]
    pub fn is_descending(&self) -> bool {
        self.table16[0] > self.table16[self.n_entries as usize - 1]
    }
}

/// `DefaultEvalParametricFn` — the built-in parametric curve evaluator.
/// `type_` is the ICC parametric type (negative = analytical inverse).
fn eval_parametric_fn(type_: i32, p: &[f64; 10], r: f64) -> f64 {
    let mut e;
    let mut val;
    let mut disc;
    match type_ {
        // X = Y ^ Gamma
        1 => {
            if r < 0.0 {
                val = if (p[0] - 1.0).abs() < MATRIX_DET_TOLERANCE {
                    r
                } else {
                    0.0
                };
            } else {
                val = r.powf(p[0]);
            }
        }
        // Type 1 reversed: X = Y ^ 1/gamma
        -1 => {
            if r < 0.0 {
                val = if (p[0] - 1.0).abs() < MATRIX_DET_TOLERANCE {
                    r
                } else {
                    0.0
                };
            } else if p[0].abs() < MATRIX_DET_TOLERANCE {
                val = PLUS_INF;
            } else {
                val = r.powf(1.0 / p[0]);
            }
        }
        // CIE 122-1966: Y = (aX + b)^Gamma | X >= -b/a ; Y = 0 otherwise
        2 => {
            if p[1].abs() < MATRIX_DET_TOLERANCE {
                val = 0.0;
            } else {
                disc = -p[2] / p[1];
                if r >= disc {
                    e = p[1] * r + p[2];
                    val = if e > 0.0 { e.powf(p[0]) } else { 0.0 };
                } else {
                    val = 0.0;
                }
            }
        }
        // Type 2 reversed: X = (Y^(1/g) - b) / a
        -2 => {
            if p[0].abs() < MATRIX_DET_TOLERANCE || p[1].abs() < MATRIX_DET_TOLERANCE {
                val = 0.0;
            } else {
                if r < 0.0 {
                    val = 0.0;
                } else {
                    val = (r.powf(1.0 / p[0]) - p[2]) / p[1];
                }
                if val < 0.0 {
                    val = 0.0;
                }
            }
        }
        // IEC 61966-3
        3 => {
            if p[1].abs() < MATRIX_DET_TOLERANCE {
                val = 0.0;
            } else {
                disc = -p[2] / p[1];
                if disc < 0.0 {
                    disc = 0.0;
                }
                if r >= disc {
                    e = p[1] * r + p[2];
                    val = if e > 0.0 { e.powf(p[0]) + p[3] } else { 0.0 };
                } else {
                    val = p[3];
                }
            }
        }
        // Type 3 reversed
        -3 => {
            if p[0].abs() < MATRIX_DET_TOLERANCE || p[1].abs() < MATRIX_DET_TOLERANCE {
                val = 0.0;
            } else if r >= p[3] {
                e = r - p[3];
                val = if e > 0.0 {
                    (e.powf(1.0 / p[0]) - p[2]) / p[1]
                } else {
                    0.0
                };
            } else {
                val = -p[2] / p[1];
            }
        }
        // IEC 61966-2.1 (sRGB)
        4 => {
            if r >= p[4] {
                e = p[1] * r + p[2];
                val = if e > 0.0 { e.powf(p[0]) } else { 0.0 };
            } else {
                val = r * p[3];
            }
        }
        // Type 4 reversed
        -4 => {
            e = p[1] * p[4] + p[2];
            disc = if e < 0.0 { 0.0 } else { e.powf(p[0]) };
            if r >= disc {
                if p[0].abs() < MATRIX_DET_TOLERANCE || p[1].abs() < MATRIX_DET_TOLERANCE {
                    val = 0.0;
                } else {
                    val = (r.powf(1.0 / p[0]) - p[2]) / p[1];
                }
            } else if p[3].abs() < MATRIX_DET_TOLERANCE {
                val = 0.0;
            } else {
                val = r / p[3];
            }
        }
        // Y = (aX + b)^Gamma + e | X >= d ; Y = cX + f | X < d
        5 => {
            if r >= p[4] {
                e = p[1] * r + p[2];
                val = if e > 0.0 {
                    e.powf(p[0]) + p[5]
                } else {
                    p[5]
                };
            } else {
                val = r * p[3] + p[6];
            }
        }
        // Reversed type 5
        -5 => {
            disc = p[3] * p[4] + p[6];
            if r >= disc {
                e = r - p[5];
                if e < 0.0 {
                    val = 0.0;
                } else if p[0].abs() < MATRIX_DET_TOLERANCE || p[1].abs() < MATRIX_DET_TOLERANCE {
                    val = 0.0;
                } else {
                    val = (e.powf(1.0 / p[0]) - p[2]) / p[1];
                }
            } else if p[3].abs() < MATRIX_DET_TOLERANCE {
                val = 0.0;
            } else {
                val = (r - p[6]) / p[3];
            }
        }
        // Y = (a * X + b) ^ Gamma + c
        6 => {
            e = p[1] * r + p[2];
            if p[0] == 1.0 {
                val = e + p[3];
            } else if e < 0.0 {
                val = p[3];
            } else {
                val = e.powf(p[0]) + p[3];
            }
        }
        // ((Y - c) ^ 1/Gamma - b) / a
        -6 => {
            if p[0].abs() < MATRIX_DET_TOLERANCE || p[1].abs() < MATRIX_DET_TOLERANCE {
                val = 0.0;
            } else {
                e = r - p[3];
                val = if e < 0.0 {
                    0.0
                } else {
                    (e.powf(1.0 / p[0]) - p[2]) / p[1]
                };
            }
        }
        // Y = a * log10(b * X^Gamma + c) + d
        7 => {
            e = p[2] * r.powf(p[0]) + p[3];
            val = if e <= 0.0 {
                p[4]
            } else {
                p[1] * e.log10() + p[4]
            };
        }
        // Type 7 reversed
        -7 => {
            if p[0].abs() < MATRIX_DET_TOLERANCE
                || p[1].abs() < MATRIX_DET_TOLERANCE
                || p[2].abs() < MATRIX_DET_TOLERANCE
            {
                val = 0.0;
            } else {
                val = ((10f64.powf((r - p[4]) / p[1]) - p[3]) / p[2]).powf(1.0 / p[0]);
            }
        }
        // Y = a * b^(c*X+d) + e
        8 => {
            val = p[0] * p[1].powf(p[2] * r + p[3]) + p[4];
        }
        // Type 8 reversed
        -8 => {
            disc = r - p[4];
            if disc < 0.0 {
                val = 0.0;
            } else if p[0].abs() < MATRIX_DET_TOLERANCE || p[2].abs() < MATRIX_DET_TOLERANCE {
                val = 0.0;
            } else {
                val = (disc / p[0]).ln() / p[1].ln();
                val = (val - p[3]) / p[2];
            }
        }
        // S-Shaped: (1 - (1-x)^1/g)^1/g
        108 => {
            val = if p[0].abs() < MATRIX_DET_TOLERANCE {
                0.0
            } else {
                (1.0 - (1.0 - r).powf(1.0 / p[0])).powf(1.0 / p[0])
            };
        }
        -108 => {
            val = 1.0 - (1.0 - r.powf(p[0])).powf(p[0]);
        }
        // Sigmoidals
        109 => {
            val = sigmoid_factory(p[0], r);
        }
        -109 => {
            val = inverse_sigmoid_factory(p[0], r);
        }
        default => {
            // Unsupported parametric curve.  Should never reach here.
            return 0.0;
        }
    }
    val
}

/// `sigmoid_base`.
fn sigmoid_base(k: f64, t: f64) -> f64 {
    1.0 / (1.0 + (-k * t).exp()) - 0.5
}

/// `inverted_sigmoid_base`.
fn inverted_sigmoid_base(k: f64, t: f64) -> f64 {
    -((1.0 / (t + 0.5)) - 1.0).ln() / k
}

/// `sigmoid_factory`.
fn sigmoid_factory(k: f64, t: f64) -> f64 {
    let correction = 0.5 / sigmoid_base(k, 1.0);
    correction * sigmoid_base(k, 2.0 * t - 1.0) + 0.5
}

/// `inverse_sigmoid_factory`.
fn inverse_sigmoid_factory(k: f64, t: f64) -> f64 {
    let correction = 0.5 / sigmoid_base(k, 1.0);
    (inverted_sigmoid_base(k, (t - 0.5) / correction) + 1.0) / 2.0
}

/// `EvalSegmentedFn`: evaluate the segmented curve at `r` (double).
fn eval_segmented_fn(g: &CmsToneCurve, r: f64) -> f64 {
    let mut i = g.n_segments as i64 - 1;
    while i >= 0 {
        let seg = &g.segments[i as usize];
        if r > seg.x0 && r <= seg.x1 {
            let out = if seg.type_ == 0 {
                // Sampled segment: linear interpolation on the float table.
                let r1 = ((r - seg.x0) / (seg.x1 - seg.x0)) as f32;
                let pts = seg.sampled_points.as_ref().unwrap();
                let n = seg.n_grid_points as usize;
                // _cmsComputeInterpParams(..., CMS_LERP_FLAGS_FLOAT) 1-D lerp
                let pos = r1 * (n - 1) as f32;
                let cell = (pos as usize).min(n - 2);
                let rest = pos - cell as f32;
                let v0 = pts[cell] as f64;
                let v1 = pts[cell + 1] as f64;
                v0 + (v1 - v0) * rest as f64
            } else {
                eval_parametric_fn(seg.type_, &seg.params, r)
            };
            if out.is_infinite() {
                return if out > 0.0 { PLUS_INF } else { MINUS_INF };
            }
            return out;
        }
        i -= 1;
    }
    MINUS_INF
}

/// `EntriesByGamma`.
fn entries_by_gamma(gamma: f64) -> u32 {
    if (gamma - 1.0).abs() < 0.001 {
        2
    } else {
        4096
    }
}

/// `AllocateToneCurveStruct` + `cmsBuildSegmentedToneCurve` (the table is
/// sampled from the segments).
fn build_segmented_tone_curve(n_segments: u32, segments: &[CurveSegment]) -> CmsToneCurve {
    // Optimization for identity curves.
    let n_grid_points = if n_segments == 1 && segments[0].type_ == 1 {
        entries_by_gamma(segments[0].params[0])
    } else {
        4096
    };

    let mut table16 = vec![0u16; n_grid_points as usize];
    let curve = CmsToneCurve {
        n_segments,
        segments: segments.to_vec(),
        n_entries: n_grid_points,
        table16: Vec::new(),
    };
    // Once we have the floating point version, approximate a 16-bit table.
    for i in 0..n_grid_points as usize {
        let r = i as f64 / (n_grid_points - 1) as f64;
        let val = eval_segmented_fn(&curve, r);
        table16[i] = quick_saturate_word(val * 65535.0);
    }
    CmsToneCurve {
        n_segments,
        segments: segments.to_vec(),
        n_entries: n_grid_points,
        table16,
    }
}

/// `cmsBuildParametricToneCurve`.
pub fn cms_build_parametric_tone_curve(type_: i32, params: &[f64]) -> Option<CmsToneCurve> {
    // GetParametricCurveByType: built-in types 1..8, 108, 109.
    let n_params = match type_.abs() {
        1 => 1,
        2 => 3,
        3 => 4,
        4 => 5,
        5 => 7,
        6 => 4,
        7 => 5,
        8 => 5,
        108 | 109 => 1,
        _ => return None,
    };
    let mut seg = CurveSegment {
        x0: MINUS_INF,
        x1: PLUS_INF,
        type_,
        params: [0.0; 10],
        n_grid_points: 0,
        sampled_points: None,
    };
    seg.params[..n_params].copy_from_slice(&params[..n_params]);
    Some(build_segmented_tone_curve(1, &[seg]))
}

/// `cmsBuildGamma`.
pub fn cms_build_gamma(gamma: f64) -> Option<CmsToneCurve> {
    cms_build_parametric_tone_curve(1, &[gamma])
}

/// `cmsBuildTabulatedToneCurve16`.
pub fn cms_build_tabulated_tone_curve_16(values: &[u16]) -> Option<CmsToneCurve> {
    if values.is_empty() {
        return None;
    }
    Some(CmsToneCurve {
        n_segments: 0,
        segments: Vec::new(),
        n_entries: values.len() as u32,
        table16: values.to_vec(),
    })
}

/// `cmsEvalToneCurveFloat` (returns f32 like lcms2's cmsFloat32Number).
pub fn cms_eval_tone_curve_float(curve: &CmsToneCurve, v: f32) -> f32 {
    if curve.n_segments == 0 {
        let inp = quick_saturate_word(v as f64 * 65535.0);
        let out = cms_eval_tone_curve_16(curve, inp);
        return (out as f64 / 65535.0) as f32;
    }
    eval_segmented_fn(curve, v as f64) as f32
}

/// `cmsEvalToneCurve16`: 16-bit table interpolation (`LinLerp1D` +
/// `LinearInterp`, 1-D).
pub fn cms_eval_tone_curve_16(curve: &CmsToneCurve, v: u16) -> u16 {
    // _cmsComputeInterpParams: Domain[0] = n_entries - 1.
    let n = curve.n_entries as usize;
    if n == 0 {
        return 0;
    }
    let domain = (n - 1) as u32;
    if v == 0xffff || domain == 0 {
        return curve.table16[domain as usize];
    }
    // val3 = Domain[0] * Value[0] (u32 product stored in i32; our tables are
    // <= 4096 entries so no i32 overflow).
    let val3 = (domain as i64 * v as i64) as i32;
    // _cmsToFixedDomain(a) = a + ((a + 0x7fff) / 0xffff)  (C truncating div)
    let val3 = val3.wrapping_add((val3.wrapping_add(0x7fff)) / 0xffff);
    let cell0 = (val3 >> 16) as usize; // FIXED_TO_INT
    let rest = (val3 & 0xFFFF) as u32; // FIXED_REST_TO_INT
    let y0 = curve.table16[cell0];
    let y1 = curve.table16[cell0 + 1];
    // LinearInterp(rest, y0, y1)
    let dif = (y1 as i32 - y0 as i32) as u32;
    let dif = dif.wrapping_mul(rest).wrapping_add(0x8000);
    let dif = (dif >> 16).wrapping_add(y0 as u32);
    dif as u16
}

/// `cmsReverseToneCurveEx`: analytical inverse when the curve is a single
/// parametric segment, otherwise a 4096-entry tabulated reversal.
pub fn cms_reverse_tone_curve_ex(n_result_samples: u32, curve: &CmsToneCurve) -> Option<CmsToneCurve> {
    if curve.n_segments == 1 && curve.segments[0].type_ > 0 {
        // GetParametricCurveByType(type) != NULL
        let t = curve.segments[0].type_;
        let supported = matches!(t, 1..=8 | 108 | 109);
        if supported {
            return cms_build_parametric_tone_curve(-t, &curve.segments[0].params);
        }
    }
    // Table reversal.
    let mut out = cms_build_tabulated_tone_curve_16(&vec![0u16; n_result_samples as usize])?;
    let ascending = !curve.is_descending();
    let n = n_result_samples as usize;
    for i in 0..n {
        let y = i as f64 * 65535.0 / (n_result_samples - 1) as f64;
        // GetInterval
        let j = get_interval(y, curve);
        let (mut a, mut b) = (0.0f64, 0.0f64);
        if let Some(j) = j {
            let x1 = curve.table16[j] as f64;
            let x2 = curve.table16[j + 1] as f64;
            let y1 = j as f64 * 65535.0 / (curve.n_entries - 1) as f64;
            let y2 = (j + 1) as f64 * 65535.0 / (curve.n_entries - 1) as f64;
            if x1 == x2 {
                out.table16[i] = quick_saturate_word(if ascending { y2 } else { y1 });
                continue;
            }
            a = (y2 - y1) / (x2 - x1);
            b = y2 - a * x2;
        }
        out.table16[i] = quick_saturate_word(a * y + b);
    }
    Some(out)
}

/// `cmsReverseToneCurve` (4096 samples).
pub fn cms_reverse_tone_curve(curve: &CmsToneCurve) -> Option<CmsToneCurve> {
    cms_reverse_tone_curve_ex(4096, curve)
}

/// `GetInterval`: find the table cell containing `in_`.
fn get_interval(in_: f64, curve: &CmsToneCurve) -> Option<usize> {
    let domain = curve.n_entries as usize;
    if domain < 1 {
        return None;
    }
    let table = &curve.table16;
    if table[0] < table[domain] {
        // overall ascending
        let mut i = domain as i64 - 1;
        while i >= 0 {
            let y0 = table[i as usize] as i32;
            let y1 = table[(i + 1) as usize] as i32;
            if y0 <= y1 {
                if in_ >= y0 as f64 && in_ <= y1 as f64 {
                    return Some(i as usize);
                }
            } else if in_ >= y1 as f64 && in_ <= y0 as f64 {
                return Some(i as usize);
            }
            i -= 1;
        }
    } else {
        for i in 0..domain {
            let y0 = table[i] as i32;
            let y1 = table[i + 1] as i32;
            if y0 <= y1 {
                if in_ >= y0 as f64 && in_ <= y1 as f64 {
                    return Some(i);
                }
            } else if in_ >= y1 as f64 && in_ <= y0 as f64 {
                return Some(i);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------
// 1.4 white point / chromatic adaptation (cmswtpnt.c)
// ---------------------------------------------------------------------

/// `cmsD50X`, `cmsD50Y`, `cmsD50Z` (lcms2.h).
const CMS_D50_X: f64 = 0.9642;
const CMS_D50_Y: f64 = 1.0;
const CMS_D50_Z: f64 = 0.8249;

/// `cmsD50_XYZ`.
fn cms_d50_xyz() -> [f64; 3] {
    [CMS_D50_X, CMS_D50_Y, CMS_D50_Z]
}

/// `cmsXYZ2xyY`.
fn cms_xyz2xyy(xyz: [f64; 3]) -> (f64, f64) {
    let d = 1.0 / (xyz[0] + xyz[1] + xyz[2]);
    (xyz[0] * d, xyz[1] * d)
}

/// `cmsD50_xyY`.
fn cms_d50_xyy() -> (f64, f64) {
    cms_xyz2xyy(cms_d50_xyz())
}

/// `cmsxyY2XYZ`.
fn cms_xyy2xyz(x: f64, y: f64, y_lum: f64) -> [f64; 3] {
    let d = y_lum / y;
    [x * d, y_lum, (1.0 - x - y) * d]
}

/// `ComputeChromaticAdaptation` + `_cmsAdaptationMatrix` (Bradford cone matrix).
fn adaptation_matrix(from_ill: [f64; 3], to_ill: [f64; 3]) -> Option<Mat3> {
    // Bradford matrix
    let chad = Mat3 {
        v: [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ],
    };
    let chad_inv = chad.inverse()?;
    let cone_source_xyz = from_ill;
    let cone_dest_xyz = to_ill;
    let cone_source_rgb = chad.eval(cone_source_xyz);
    let cone_dest_rgb = chad.eval(cone_dest_xyz);
    if cone_source_rgb[0].abs() < MATRIX_DET_TOLERANCE
        || cone_source_rgb[1].abs() < MATRIX_DET_TOLERANCE
        || cone_source_rgb[2].abs() < MATRIX_DET_TOLERANCE
    {
        return None;
    }
    let mut cone = Mat3::identity();
    cone.v[0][0] = cone_dest_rgb[0] / cone_source_rgb[0];
    cone.v[1][1] = cone_dest_rgb[1] / cone_source_rgb[1];
    cone.v[2][2] = cone_dest_rgb[2] / cone_source_rgb[2];
    let tmp = Mat3::per(&cone, &chad);
    Some(Mat3::per(&chad_inv, &tmp))
}

/// `_cmsAdaptMatrixToD50`.
fn adapt_matrix_to_d50(r: &mut Mat3, source_white_pt: (f64, f64)) -> bool {
    let dn = cms_xyy2xyz(source_white_pt.0, source_white_pt.1, 1.0);
    let bradford = match adaptation_matrix(dn, cms_d50_xyz()) {
        Some(m) => m,
        None => return false,
    };
    *r = Mat3::per(&bradford, r);
    true
}

/// `_cmsBuildRGB2XYZtransferMatrix`.
fn build_rgb2xyz_transfer_matrix(
    white_pt: (f64, f64),
    prim: &rustmpeg_util::csp::AVPrimaryCoefficients,
) -> Option<Mat3> {
    let (xn, yn) = white_pt;
    let (xr, yr) = (prim.r.x.q2d(), prim.r.y.q2d());
    let (xg, yg) = (prim.g.x.q2d(), prim.g.y.q2d());
    let (xb, yb) = (prim.b.x.q2d(), prim.b.y.q2d());

    // Build Primaries matrix
    let primaries = Mat3 {
        v: [
            [xr, xg, xb],
            [yr, yg, yb],
            [1.0 - xr - yr, 1.0 - xg - yg, 1.0 - xb - yb],
        ],
    };
    // Result = Primaries^(-1)
    let result = primaries.inverse()?;
    let white_point = [xn / yn, 1.0, (1.0 - xn - yn) / yn];
    // Across inverse primaries ...
    let coef = result.eval(white_point);
    let mut r = Mat3::identity();
    r.v[0][0] = coef[0] * xr;
    r.v[0][1] = coef[1] * xg;
    r.v[0][2] = coef[2] * xb;
    r.v[1][0] = coef[0] * yr;
    r.v[1][1] = coef[1] * yg;
    r.v[1][2] = coef[2] * yb;
    r.v[2][0] = coef[0] * (1.0 - xr - yr);
    r.v[2][1] = coef[1] * (1.0 - xg - yg);
    r.v[2][2] = coef[2] * (1.0 - xb - yb);
    if !adapt_matrix_to_d50(&mut r, white_pt) {
        return None;
    }
    Some(r)
}
