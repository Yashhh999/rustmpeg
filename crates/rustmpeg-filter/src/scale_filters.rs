//! `libavfilter/scale_filters.c` (FFmpeg release/9.1) — the swscale filter
//! *kernel generator*.
//!
//! Upstream `libavfilter/scale_filters.c` is a 19-line shim whose entire
//! body is `#include "libswscale/filters.c"` (byte-identical to the
//! release/9.1 `libswscale/filters.c`, md5 `501f31efdeb068c2ec6bc5d597adb207`).
//! This module is therefore a literal port of that file plus the design
//! constants / types of `libswscale/filters.h` and the `SwsScaler` enum of
//! `libswscale/swscale.h`.
//!
//! # What it does
//!
//! [`ff_sws_filter_generate`] builds the integer tap weights of a separable
//! resampling kernel for one axis: given the source/destination (and
//! "virtual" destination) sizes, a scaler algorithm and its tuning
//! parameters, it returns a [`SwsFilterWeights`] holding, per destination
//! sample, the first source tap offset and `filter_size` 14-bit fixed-point
//! coefficients summing to exactly [`SWS_FILTER_SCALE`] (`1 << 14`).
//!
//! The pipeline is:
//!
//! 1. normalize the scaler (`AUTO` -> `BICUBIC`, `AREA` -> `BILINEAR` for
//!    upscaling / `POINT` for downscaling), widen the kernel for
//!    downscaling (`stretch = 1 / ratio`, anti-aliasing),
//! 2. override the per-scaler default parameters with any non-
//!    [`SWS_PARAM_DEFAULT`] user values and validate them,
//! 3. pick the kernel radius: `0.5` for `POINT`, `1 - SWS_MAX_REDUCE_CUTOFF`
//!    for `BILINEAR`, otherwise a numerical estimate (`est_filter_radius`)
//!    of where the kernel tail drops below `SWS_MAX_REDUCE_CUTOFF` of its
//!    running integral,
//! 4. multiply the radius by `stretch`, clamp `filter_size = ceil(2 *
//!    radius)` to `src_size` and reject `> SWS_FILTER_SIZE_MAX` (256),
//! 5. for every destination sample, `compute_row` evaluates the kernel at
//!    `filter_size` fractional source positions, normalizes, and generates
//!    correctly-rounded 14-bit weights with error diffusion (the last tap
//!    absorbs the residual so each row sums to exactly `SWS_FILTER_SCALE`).
//!
//! # Rust model
//!
//! * The C refstruct-allocated `SwsFilterWeights` (with its
//!   `av_refstruct_unref` free callback `sws_filter_free`) becomes an owned
//!   Rust struct: `weights`/`offsets` are `Vec<i32>` (zero-initialized,
//!   like `av_refstruct_allocz`), so `Drop` replaces the refcounting.
//! * `void *log_ctx` is `Option<&OptObject>`; the two `av_log` calls
//!   (`AV_LOG_ERROR` for invalid parameters, `AV_LOG_DEBUG` for the
//!   "Generating ... taps" line) are preserved.  C `%f` is `{:.6}`;
//!   `%s` is the NUL-trimmed 16-byte `name` array.
//! * The C out-param `SwsFilterWeights **out` is `&mut Option<SwsFilterWeights>`:
//!   it is only assigned on success (the C code never writes `*out` on an
//!   error path either).  The return value is the literal `i32` error code
//!   (`0`, `AVERROR(EINVAL)`, `AVERROR(ENOTSUP)`, `AVERROR(ENOMEM)`).
//! * The `SwsFilterKernel` function pointers become a Rust `fn` pointer
//!   type; the `filter_functions[SWS_SCALE_NB]` designated-initializer
//!   table is a `const` array (the `AUTO`/`AREA` slots are zeroed, i.e.
//!   `kernel == None`, exactly as the C zero-initializer leaves them).
//! * `av_assert0` becomes `assert!` (both abort on failure; the two
//!   assertions `wsum > 0` and `filter_size >= 1` are unreachable for
//!   valid parameters).
//!
//! # Bit-exact integer math
//!
//! * All kernel evaluation is IEEE-754 `f64` in the same operation order as
//!   the C source (Rust `f64` is binary64 and does not contract to FMA at
//!   the default target; gcc `-O2` for baseline x86-64 does not either).
//!   `round()` is round-half-away-from-zero in both languages.
//! * The error-diffusion state, the positive/negative weight sums and the
//!   final tap are `i32` with C `-fwrapv` wrap semantics
//!   ([`i32::wrapping_add`] / [`i32::wrapping_sub`]).
//! * `num_weights` is the C `(size_t)dst_size * filter_size` wrapping
//!   `usize` multiply; the allocation byte counts are the logical element
//!   counts (see "Deviations").
//! * The tap index `dst_pos * filter_size` is computed in `usize` (the C
//!   `int` product can wrap for `dst_size * filter_size > INT_MAX`, which
//!   is a C out-of-bounds write; the Rust port is safe and identical for
//!   every input that does not overflow the C `int`).
//!
//! # Deviations / limits
//!
//! * `scaler < 0`: the C only checks `scaler >= SWS_SCALE_NB` and would
//!   index `filter_functions` out of bounds (UB); the Rust port returns
//!   `AVERROR(EINVAL)` for the whole range `scaler < 0 || scaler >=
//!   SWS_SCALE_NB`.
//! * Out-of-range `double` -> `int` conversions (only reachable for
//!   degenerate parameters such as `dst_size == 0` with a non-`POINT`
//!   scaler, where C has UB via `cvttsd2si`) use Rust's saturating `as`
//!   casts.  The oracle never exercises those inputs.
//! * `av_malloc`/`av_refstruct_allocz` failure is modeled with
//!   [`Vec::try_reserve_exact`] so `AVERROR(ENOMEM)` is returnable instead
//!   of aborting; the C allocation byte-count `size_t` wrap for absurd
//!   sizes is *not* replicated (the logical element count is allocated).
//! * `j1()` is not in Rust's standard library.  [`j1`] is a literal port
//!   of the fdlibm/glibc `__ieee754_j1` (the implementation behind glibc's
//!   `j1()`), so [`jinc`] is bit-exact with the C oracle; it is only
//!   reachable through the `av_unused static` kernels, never through
//!   [`ff_sws_filter_generate`] (no table entry uses `jinc`/`sphinx`).
//! * The `sws_filter_free` refstruct callback has no Rust counterpart
//!   (ownership is automatic).
//!
//! # Oracle
//!
//! `tests/oracle_filter_scale_filters.rs` replays a gcc-compiled
//! (`-O2 -fwrapv`) harness that `#include`s the **verbatim** release/9.1
//! `libswscale/filters.c` (copied next to it, md5 above) against the static
//! FFmpeg 9.1 `libavutil.a` (`/home/vscode/ffmpeg9-inst`, the build of the
//! live `/usr/local/bin/ffmpeg` `08fe207`).  It drives
//! `ff_sws_filter_generate()` over the full scaler matrix (all 9
//! `SwsScaler` values plus invalid ones, up/down/identity ratios,
//! `virtual_size` chroma-subsampling cases, offsets, every tunable
//! parameter and its invalid boundary, `ENOTSUP`/`EINVAL` paths) and every
//! kernel (including the `av_unused` ones and `j1`) on a deterministic
//! grid, comparing return codes, names, filter geometry,
//! `sum_positive`/`sum_negative`, and every weight/offset bit.  The
//! `AVERROR(ENOMEM)` path is implemented (via `try_reserve`) but not
//! exercised (allocation failure is not deterministically triggerable).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

use rustmpeg_util::{av_log, OptObject, AV_LOG_DEBUG, AV_LOG_ERROR};

// ------------------------------------------------------------------ constants

/// `SWS_FILTER_SCALE` (filters.h): 14-bit coefficient sum.
pub const SWS_FILTER_SCALE: i32 = 1 << 14;
/// `SWS_FILTER_SIZE_MAX` (filters.h): maximum number of taps.
pub const SWS_FILTER_SIZE_MAX: i32 = 256;
/// `SWS_NUM_SCALER_PARAMS` (swscale.h): tuning parameters per scaler.
pub const SWS_NUM_SCALER_PARAMS: usize = 2;
/// `SWS_PARAM_DEFAULT` (swscale.h): "use the algorithm default" sentinel.
pub const SWS_PARAM_DEFAULT: i32 = 123_456;
/// `SWS_MAX_REDUCE_CUTOFF` (swscale.h): kernel-tail cutoff fraction.
pub const SWS_MAX_REDUCE_CUTOFF: f64 = 0.002;
/// `RADIUS_MAX` (filters.c): maximum pre-stretching radius.
pub const RADIUS_MAX: f64 = 10.0;

/// `SWS_SCALE_AUTO` (swscale.h `SwsScaler`).
pub const SWS_SCALE_AUTO: i32 = 0;
/// `SWS_SCALE_BILINEAR`.
pub const SWS_SCALE_BILINEAR: i32 = 1;
/// `SWS_SCALE_BICUBIC`.
pub const SWS_SCALE_BICUBIC: i32 = 2;
/// `SWS_SCALE_POINT`.
pub const SWS_SCALE_POINT: i32 = 3;
/// `SWS_SCALE_AREA`.
pub const SWS_SCALE_AREA: i32 = 4;
/// `SWS_SCALE_GAUSSIAN`.
pub const SWS_SCALE_GAUSSIAN: i32 = 5;
/// `SWS_SCALE_SINC`.
pub const SWS_SCALE_SINC: i32 = 6;
/// `SWS_SCALE_LANCZOS`.
pub const SWS_SCALE_LANCZOS: i32 = 7;
/// `SWS_SCALE_SPLINE`.
pub const SWS_SCALE_SPLINE: i32 = 8;
/// `SWS_SCALE_NB`: one past the last valid scaler.
pub const SWS_SCALE_NB: i32 = 9;

/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOTSUP)`.
pub const AVERROR_ENOTSUP: i32 = -95;
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = -12;

// ------------------------------------------------------------------ types

/// `SwsFilterKernel` (`double (*)(double x, const double *params)`).
pub type SwsFilterKernel = fn(f64, &[f64; SWS_NUM_SCALER_PARAMS]) -> f64;

/// `SwsFilterFunction` (filters.c): one kernel table entry.
///
/// (`PartialEq` is deliberately not derived: it would compare the `kernel` /
/// `window` function pointers, whose addresses are not stable across codegen
/// units.)
#[derive(Debug, Clone, Copy)]
pub struct SwsFilterFunction {
    /// `char name[16]` — NUL-terminated, zero-padded.
    pub name: [u8; 16],
    /// `double radius` — negative means "resizable" (use `params[0]`).
    pub radius: f64,
    /// `SwsFilterKernel kernel` — `NULL` for the unused `AUTO`/`AREA` slots.
    pub kernel: Option<SwsFilterKernel>,
    /// `SwsFilterKernel window` — optional window (lanczos).
    pub window: Option<SwsFilterKernel>,
    /// `double params[SWS_NUM_SCALER_PARAMS]` — default parameters.
    pub params: [f64; SWS_NUM_SCALER_PARAMS],
}

impl SwsFilterFunction {
    /// NUL-trimmed view of [`SwsFilterFunction::name`].
    #[must_use]
    pub fn name_str(&self) -> &str {
        name_str(&self.name)
    }
}

/// `SwsFilterParams` (filters.h): filter generation input.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SwsFilterParams {
    /// `SwsScaler scaler`.
    pub scaler: i32,
    /// `double scaler_params[SWS_NUM_SCALER_PARAMS]`.
    pub scaler_params: [f64; SWS_NUM_SCALER_PARAMS],
    /// `int src_size`.
    pub src_size: i32,
    /// `int dst_size`.
    pub dst_size: i32,
    /// `double virtual_size` (0 means `dst_size`).
    pub virtual_size: f64,
    /// `double offset` (source-pixel shift).
    pub offset: f64,
}

/// `SwsFilterWeights` (filters.h): the computed filter kernel.
///
/// The C object is refstruct-allocated (`av_refstruct_unref` /
/// `sws_filter_free`); here it is a plain owned value whose `weights` /
/// `offsets` `Vec`s replace the two refstruct buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct SwsFilterWeights {
    /// `int filter_size` — taps per destination sample.
    pub filter_size: i32,
    /// `int *weights` — `[dst_size][filter_size]` row-major tap table.
    pub weights: Vec<i32>,
    /// `size_t num_weights` — `dst_size * filter_size`.
    pub num_weights: usize,
    /// `int *offsets` — first source tap per destination sample.
    pub offsets: Vec<i32>,
    /// `int src_size` (copy of the generation parameter).
    pub src_size: i32,
    /// `int dst_size` (copy of the generation parameter).
    pub dst_size: i32,
    /// `double virtual_size` (copy of the generation parameter).
    pub virtual_size: f64,
    /// `double offset` (copy of the generation parameter).
    pub offset: f64,
    /// `char name[16]` — kernel name, zero-padded.
    pub name: [u8; 16],
    /// `int sum_positive` — max sum of positive taps over all rows.
    pub sum_positive: i32,
    /// `int sum_negative` — min sum of negative taps over all rows.
    pub sum_negative: i32,
}

impl SwsFilterWeights {
    /// NUL-trimmed view of [`SwsFilterWeights::name`].
    #[must_use]
    pub fn name_str(&self) -> &str {
        name_str(&self.name)
    }

    /// Tap `tap` of destination sample `dst_pos`
    /// (`weights[dst_pos * filter_size + tap]`).
    #[must_use]
    pub fn weight(&self, dst_pos: usize, tap: usize) -> i32 {
        self.weights[dst_pos * self.filter_size as usize + tap]
    }

    /// First source tap of destination sample `dst_pos` (`offsets[dst_pos]`).
    #[must_use]
    pub fn offset(&self, dst_pos: usize) -> i32 {
        self.offsets[dst_pos]
    }
}

/// NUL-trimmed ASCII view of a C `char[16]` name (all table names are ASCII).
fn name_str(name: &[u8; 16]) -> &str {
    let len = name.iter().position(|&b| b == 0).unwrap_or(16);
    std::str::from_utf8(&name[..len]).unwrap_or("")
}

/// `const char name[16]` from a string literal: NUL-padded to 16 bytes,
/// exactly like the C `char name[16] = "..."` zero-initializer.
const fn name16(s: &str) -> [u8; 16] {
    let bytes = s.as_bytes();
    let mut out = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = if i < bytes.len() { bytes[i] } else { 0 };
        i += 1;
    }
    out
}

// ------------------------------------------------------------------ kernels
//
// All kernels are `av_unused static` in filters.c except the six reachable
// through `filter_functions` (triangle, cubic, box, gaussian, sinc, spline).
// They are `pub` here so the oracle can exercise every one directly.

/// `box` — 1.0 everywhere.
pub fn r#box(_x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    1.0
}

/// `triangle` — 1 - x.
pub fn triangle(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    1.0 - x
}

/// `cosine` — cos(x).
pub fn cosine(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    x.cos()
}

/// `hann` — 0.5 + 0.5 * cos(pi * x).
pub fn hann(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    0.5 + 0.5 * (std::f64::consts::PI * x).cos()
}

/// `hamming` — 0.54 + 0.46 * cos(pi * x).
pub fn hamming(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    0.54 + 0.46 * (std::f64::consts::PI * x).cos()
}

/// `welch` — 1 - x^2.
pub fn welch(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    1.0 - x * x
}

/// `bessel_i0` — 0th-order modified Bessel function, power series.
///
/// `i * i` is a wrapping `i32` multiply: for `x` large enough that the
/// series needs more than 46340 terms (e.g. `kaiser` with the raw
/// `SWS_PARAM_DEFAULT` sentinel as alpha), the C `int` product overflows
/// and gcc `-fwrapv` wraps it, terminating the loop with a negative `t`.
/// The wrapping multiply reproduces that bit-exactly.
pub fn bessel_i0(x: f64) -> f64 {
    let mut s = 1.0;
    let y = x * x / 4.0;
    let mut t = y;
    let mut i: i32 = 2;
    while t > 1e-12 {
        s += t;
        t *= y / i.wrapping_mul(i) as f64;
        i += 1;
    }
    s
}

/// `kaiser` — `bessel_i0(alpha * sqrt(1 - x^2)) / bessel_i0(alpha)`.
pub fn kaiser(x: f64, params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    let alpha = params[0].max(0.0);
    let scale = bessel_i0(alpha);
    bessel_i0(alpha * (1.0 - x * x).sqrt()) / scale
}

/// `blackman` — Blackman window with parameter `a`.
pub fn blackman(x: f64, params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    let a = params[0];
    let a0 = (1.0 - a) / 2.0;
    let a1 = 1.0 / 2.0;
    let a2 = a / 2.0;
    let x = std::f64::consts::PI * x;
    a0 + a1 * x.cos() + a2 * (2.0 * x).cos()
}

/// `bohman` — Bohman window.
pub fn bohman(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    let pix = std::f64::consts::PI * x;
    (1.0 - x) * pix.cos() + pix.sin() / std::f64::consts::PI
}

/// `gaussian` — `exp(-sigma * x^2)`.
pub fn gaussian(x: f64, params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    (-params[0] * x * x).exp()
}

/// `quadratic` — piecewise quadratic (Keys "a = -0.5" style).
pub fn quadratic(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    if x < 0.5 {
        1.0 - 4.0 / 3.0 * (x * x)
    } else {
        2.0 / 3.0 * (x - 1.5) * (x - 1.5)
    }
}

/// `sinc` — normalized sinc, `sin(pi x) / (pi x)`.
pub fn sinc(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    if x < 1e-8 {
        return 1.0;
    }
    let x = std::f64::consts::PI * x;
    x.sin() / x
}

/// `jinc` — `2 * j1(pi x) / (pi x)` (unreachable from the table).
pub fn jinc(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    if x < 1e-8 {
        return 1.0;
    }
    let x = std::f64::consts::PI * x;
    2.0 * j1(x) / x
}

/// `sphinx` — `3 * (sin(x) - x cos(x)) / x^3` (unreachable from the table).
pub fn sphinx(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    if x < 1e-8 {
        return 1.0;
    }
    let x = std::f64::consts::PI * x;
    3.0 * (x.sin() - x * x.cos()) / (x * x * x)
}

/// `cubic` — BC-spline with parameters `b = params[0]`, `c = params[1]`.
pub fn cubic(x: f64, params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    let b = params[0];
    let c = params[1];
    let p0 = 6.0 - 2.0 * b;
    let p2 = -18.0 + 12.0 * b + 6.0 * c;
    let p3 = 12.0 - 9.0 * b - 6.0 * c;
    let q0 = 8.0 * b + 24.0 * c;
    let q1 = -12.0 * b - 48.0 * c;
    let q2 = 6.0 * b + 30.0 * c;
    let q3 = -b - 6.0 * c;

    if x < 1.0 {
        (p0 + x * x * (p2 + x * p3)) / p0
    } else {
        (q0 + x * (q1 + x * (q2 + x * q3))) / p0
    }
}

/// `spline_coeff` — recursive cubic-spline coefficient evaluation.
pub fn spline_coeff(a: f64, b: f64, c: f64, d: f64, x: f64) -> f64 {
    if x <= 1.0 {
        ((d * x + c) * x + b) * x + a
    } else {
        spline_coeff(
            0.0,
            b + 2.0 * c + 3.0 * d,
            c + 3.0 * d,
            -b - 3.0 * c - 6.0 * d,
            x - 1.0,
        )
    }
}

/// `spline` — natural cubic spline (Mitchell-Netravali p = -2.196...).
pub fn spline(x: f64, _params: &[f64; SWS_NUM_SCALER_PARAMS]) -> f64 {
    let p = -2.196_152_422_706_632;
    spline_coeff(1.0, 0.0, p, -p - 1.0, x)
}

// ------------------------------------------------------------------ j1
//
// Literal port of fdlibm / glibc `__ieee754_j1` (sysdeps/ieee754/dbl-64/
// e_j1.c), the implementation behind glibc's `j1()`.  The sin/cos/sincos
// calls are the same glibc routines Rust's `f64::sin_cos` / `f64::cos`
// lower to, so the result is bit-identical to the C oracle.

const J1_HUGE: f64 = 1e300;
const J1_ONE: f64 = 1.0;
const J1_INVSQRTPI: f64 = 5.641_895_835_477_562_792_80e-01;

/* R0/S0 on [0,2] */
const J1_R: [f64; 4] = [
    -6.250_000_000_000_000_000_00e-02,
    1.407_056_669_551_897_060_48e-03,
    -1.599_556_310_840_355_975_20e-05,
    4.967_279_996_095_844_484_12e-08,
];
const J1_S: [f64; 6] = [
    0.0,
    1.915_375_995_383_634_608_05e-02,
    1.859_467_855_886_309_155_60e-04,
    1.177_184_640_426_236_832_63e-06,
    5.046_362_570_762_170_427_15e-09,
    1.235_422_744_261_379_139_08e-11,
];

/* Asymptotic expansions, x >= 2. */
const J1_PR8: [f64; 6] = [
    0.000_000_000_000_000_000_00e+00,
    1.171_874_999_999_886_479_70e-01,
    1.323_948_065_930_735_751_29e+01,
    4.120_518_543_073_785_622_25e+02,
    3.874_745_389_139_605_322_27e+03,
    7.914_479_540_318_917_315_74e+03,
];
const J1_PS8: [f64; 5] = [
    1.142_073_703_756_784_084_36e+02,
    3.650_930_834_208_534_633_94e+03,
    3.695_620_602_690_334_635_55e+04,
    9.760_279_359_349_508_013_11e+04,
    3.080_427_206_278_888_115_78e+04,
];
const J1_PR5: [f64; 6] = [
    1.319_905_195_562_435_227_49e-11,
    1.171_874_931_906_140_976_38e-01,
    6.802_751_278_684_328_717_36e+00,
    1.083_081_829_901_891_097_73e+02,
    5.176_361_395_331_997_528_05e+02,
    5.287_152_013_633_375_418_07e+02,
];
const J1_PS5: [f64; 5] = [
    5.928_059_872_211_313_319_21e+01,
    9.914_014_187_336_143_777_43e+02,
    5.353_266_952_914_879_766_47e+03,
    7.844_690_317_495_512_317_69e+03,
    1.504_046_888_103_610_626_79e+03,
];
const J1_PR3: [f64; 6] = [
    3.025_039_161_373_736_180_24e-09,
    1.171_868_655_672_535_924_91e-01,
    3.932_977_500_333_156_406_50e+00,
    3.511_940_355_916_369_327_36e+01,
    9.105_501_107_507_812_719_18e+01,
    4.855_906_851_973_649_196_45e+01,
];
const J1_PS3: [f64; 5] = [
    3.479_130_950_012_515_199_89e+01,
    3.367_624_587_478_257_467_41e+02,
    1.046_871_399_757_751_305_51e+03,
    8.908_113_463_982_564_326_22e+02,
    1.037_879_324_396_392_775_04e+02,
];
const J1_PR2: [f64; 6] = [
    1.077_108_301_068_737_430_82e-07,
    1.171_762_194_626_833_480_94e-01,
    2.368_514_966_676_087_851_74e+00,
    1.224_261_091_482_612_329_17e+01,
    1.769_397_112_716_877_273_90e+01,
    5.073_523_125_888_184_992_50e+00,
];
const J1_PS2: [f64; 5] = [
    2.143_648_593_638_214_094_88e+01,
    1.252_902_271_684_027_510_90e+02,
    2.322_764_690_571_628_136_69e+02,
    1.176_793_732_871_471_007_68e+02,
    8.364_638_933_716_182_833_68e+00,
];

const J1_QR8: [f64; 6] = [
    0.000_000_000_000_000_000_00e+00,
    -1.025_390_624_999_927_141_61e-01,
    -1.627_175_345_445_899_878_88e+01,
    -7.596_017_225_139_501_078_96e+02,
    -1.184_980_667_024_295_871_67e+04,
    -4.843_851_242_857_503_530_10e+04,
];
const J1_QS8: [f64; 6] = [
    1.613_953_697_007_229_095_56e+02,
    7.825_385_999_233_484_653_81e+03,
    1.338_753_362_872_495_781_63e+05,
    7.196_577_236_832_409_398_63e+05,
    6.666_012_326_177_763_752_64e+05,
    -2.944_902_643_038_346_432_15e+05,
];
const J1_QR5: [f64; 6] = [
    -2.089_799_311_417_641_042_97e-11,
    -1.025_390_502_413_754_262_31e-01,
    -8.056_448_281_239_360_298_40e+00,
    -1.836_696_074_748_883_802_39e+02,
    -1.373_193_760_655_081_632_65e+03,
    -2.612_444_404_532_156_568_17e+03,
];
const J1_QS5: [f64; 6] = [
    8.127_655_013_843_357_778_57e+01,
    1.991_798_734_604_859_646_42e+03,
    1.746_848_519_249_089_076_77e+04,
    4.985_142_709_103_522_793_16e+04,
    2.794_807_516_389_181_182_60e+04,
    -4.719_183_547_951_284_708_69e+03,
];
const J1_QR3: [f64; 6] = [
    -5.078_312_264_617_665_613_69e-09,
    -1.025_378_298_208_370_897_45e-01,
    -4.610_115_811_394_734_031_13e+00,
    -5.784_722_165_627_836_432_12e+01,
    -2.282_445_407_376_316_950_38e+02,
    -2.192_101_284_789_093_256_22e+02,
];
const J1_QS3: [f64; 6] = [
    4.766_515_503_237_295_092_73e+01,
    6.738_651_126_766_997_094_82e+02,
    3.380_152_866_795_263_435_05e+03,
    5.547_729_097_207_227_823_67e+03,
    1.903_119_193_388_107_987_63e+03,
    -1.352_011_914_443_073_408_17e+02,
];
const J1_QR2: [f64; 6] = [
    -1.783_817_275_109_588_655_72e-07,
    -1.025_170_426_079_855_534_60e-01,
    -2.752_205_682_781_874_607_20e+00,
    -1.966_361_626_437_037_202_21e+01,
    -4.232_531_333_728_304_900_89e+01,
    -2.137_192_117_037_040_617_33e+01,
];
const J1_QS2: [f64; 6] = [
    2.953_336_290_605_238_545_48e+01,
    2.529_815_499_821_905_291_36e+02,
    7.575_028_348_686_454_364_72e+02,
    7.393_932_053_204_672_456_56e+02,
    1.559_490_033_366_661_236_87e+02,
    -4.959_498_988_226_282_101_27e+00,
];

/// `pone` — asymptotic numerator polynomial helper.
fn j1_pone(x: f64) -> f64 {
    let ix = ((x.to_bits() >> 32) as i32) & 0x7fff_ffff;
    let (p, q): (&[f64], &[f64]) = if ix >= 0x41b0_0000 {
        return J1_ONE;
    } else if ix >= 0x4020_0000 {
        (&J1_PR8, &J1_PS8)
    } else if ix >= 0x4012_2e8b {
        (&J1_PR5, &J1_PS5)
    } else if ix >= 0x4006_db6d {
        (&J1_PR3, &J1_PS3)
    } else {
        (&J1_PR2, &J1_PS2)
    };
    let z = J1_ONE / (x * x);
    let r1 = p[0] + z * p[1];
    let z2 = z * z;
    let r2 = p[2] + z * p[3];
    let z4 = z2 * z2;
    let r3 = p[4] + z * p[5];
    let r = r1 + z2 * r2 + z4 * r3;
    let s1 = J1_ONE + z * q[0];
    let s2 = q[1] + z * q[2];
    let s3 = q[3] + z * q[4];
    let s = s1 + z2 * s2 + z4 * s3;
    J1_ONE + r / s
}

/// `qone` — asymptotic denominator polynomial helper.
fn j1_qone(x: f64) -> f64 {
    let ix = ((x.to_bits() >> 32) as i32) & 0x7fff_ffff;
    let (p, q): (&[f64], &[f64]) = if ix >= 0x41b0_0000 {
        return 0.375 / x;
    } else if ix >= 0x4020_0000 {
        (&J1_QR8, &J1_QS8)
    } else if ix >= 0x4012_2e8b {
        (&J1_QR5, &J1_QS5)
    } else if ix >= 0x4006_db6d {
        (&J1_QR3, &J1_QS3)
    } else {
        (&J1_QR2, &J1_QS2)
    };
    let z = J1_ONE / (x * x);
    let r1 = p[0] + z * p[1];
    let z2 = z * z;
    let r2 = p[2] + z * p[3];
    let z4 = z2 * z2;
    let r3 = p[4] + z * p[5];
    let z6 = z4 * z2;
    let r = r1 + z2 * r2 + z4 * r3;
    let s1 = J1_ONE + z * q[0];
    let s2 = q[1] + z * q[2];
    let s3 = q[3] + z * q[4];
    let s = s1 + z2 * s2 + z4 * s3 + z6 * q[5];
    (0.375 + r / s) / x
}

/// `j1` — Bessel function of the first kind, order 1 (fdlibm/glibc
/// `__ieee754_j1`).  Bit-exact with the C `j1()` used by [`jinc`].
pub fn j1(x: f64) -> f64 {
    let hx = (x.to_bits() >> 32) as i32;
    let ix = hx & 0x7fff_ffff;
    if ix >= 0x7ff0_0000 {
        return J1_ONE / x;
    }
    let y = x.abs();
    if ix >= 0x4000_0000 {
        /* |x| >= 2.0 */
        let (s, c) = y.sin_cos();
        let mut ss = -s - c;
        let mut cc = s - c;
        if ix < 0x7fe0_0000 {
            /* make sure y+y not overflow */
            let z = (y + y).cos();
            if s * c > 0.0 {
                cc = z / ss;
            } else {
                ss = z / cc;
            }
        }
        let z;
        if ix > 0x4800_0000 {
            z = (J1_INVSQRTPI * cc) / y.sqrt();
        } else {
            let u = j1_pone(y);
            let v = j1_qone(y);
            z = J1_INVSQRTPI * (u * cc - v * ss) / y.sqrt();
        }
        return if hx < 0 { -z } else { z };
    }
    if ix < 0x3e40_0000 {
        /* |x| < 2**-27 */
        if J1_HUGE + x > J1_ONE {
            /* inexact if x!=0 necessary */
            return 0.5 * x;
        }
    }
    let z = x * x;
    let r1 = z * J1_R[0];
    let z2 = z * z;
    let r2 = J1_R[1] + z * J1_R[2];
    let z4 = z2 * z2;
    let mut r = r1 + z2 * r2 + z4 * J1_R[3];
    r *= x;
    let s1 = J1_ONE + z * J1_S[1];
    let s2 = J1_S[2] + z * J1_S[3];
    let s3 = J1_S[4] + z * J1_S[5];
    let s = s1 + z2 * s2 + z4 * s3;
    x * 0.5 + r / s
}

// ------------------------------------------------------------------ generation

/// `filter_functions[SWS_SCALE_NB]` (filters.c).  The `AUTO` (0) and `AREA`
/// (4) slots are zero-initialized upstream (kernel `NULL`); they are
/// remapped before the table lookup.
const FILTER_FUNCTIONS: [SwsFilterFunction; SWS_SCALE_NB as usize] = [
    SwsFilterFunction {
        name: name16(""),
        radius: 0.0,
        kernel: None,
        window: None,
        params: [0.0; SWS_NUM_SCALER_PARAMS],
    },
    SwsFilterFunction {
        name: name16("bilinear"),
        radius: 1.0,
        kernel: Some(triangle),
        window: None,
        params: [0.0; SWS_NUM_SCALER_PARAMS],
    },
    SwsFilterFunction {
        name: name16("bicubic"),
        radius: 2.0,
        kernel: Some(cubic),
        window: None,
        params: [0.0, 0.6],
    },
    SwsFilterFunction {
        name: name16("point"),
        radius: 0.5,
        kernel: Some(r#box),
        window: None,
        params: [0.0; SWS_NUM_SCALER_PARAMS],
    },
    SwsFilterFunction {
        name: name16(""),
        radius: 0.0,
        kernel: None,
        window: None,
        params: [0.0; SWS_NUM_SCALER_PARAMS],
    },
    SwsFilterFunction {
        name: name16("gaussian"),
        radius: 4.0,
        kernel: Some(gaussian),
        window: None,
        params: [3.0, 0.0],
    },
    SwsFilterFunction {
        name: name16("sinc"),
        radius: RADIUS_MAX,
        kernel: Some(sinc),
        window: None,
        params: [0.0; SWS_NUM_SCALER_PARAMS],
    },
    SwsFilterFunction {
        name: name16("lanczos"),
        radius: -1.0,
        kernel: Some(sinc),
        window: Some(sinc),
        params: [3.0, 0.0],
    },
    SwsFilterFunction {
        name: name16("spline"),
        radius: RADIUS_MAX,
        kernel: Some(spline),
        window: None,
        params: [0.0; SWS_NUM_SCALER_PARAMS],
    },
];

/// `scaler_sample` — evaluate kernel (and optional window) at `|x|`,
/// zero outside `[0, radius]`.
fn scaler_sample(f: &SwsFilterFunction, x: f64) -> f64 {
    let x = x.abs();
    if x > f.radius {
        return 0.0;
    }

    let mut w = f
        .kernel
        .expect("SwsFilterFunction.kernel")(x, &f.params);
    if let Some(window) = f.window {
        w *= window(x / f.radius, &f.params);
    }
    w
}

/// `compute_row` — generate the taps of destination sample `dst_pos` into
/// `f.weights[dst_pos * filter_size ..]` and its first source offset into
/// `f.offsets[dst_pos]`.  `tmp` is a scratch buffer of `filter_size` f64s.
#[allow(clippy::too_many_arguments)]
fn compute_row(
    f: &mut SwsFilterWeights,
    fun: &SwsFilterFunction,
    radius: f64,
    ratio_inv: f64,
    stretch_inv: f64,
    dst_pos: i32,
    tmp: &mut [f64],
) {
    let filter_size = f.filter_size as usize;
    let out = &mut f.weights[dst_pos as usize * filter_size..][..filter_size];
    let pos = &mut f.offsets[dst_pos as usize];

    /*
     * Explanation of the 0.5 offsets: Normally, pixel samples are assumed
     * to be representative of the center of their containing area; e.g. for
     * a 2x2 image, the samples are located at {0.5, 1.5}^2. However, with
     * integer indexing, we round sample positions down (0-based indexing).
     * So the (0, 0) sample is actually located at (0.5, 0.5) and represents
     * the entire square from (0,0) to (1,1). When normalizing between different
     * image sizes, we therefore need to add/subtract off these 0.5 offsets.
     */
    let src_pos = (dst_pos as f64 + 0.5) * ratio_inv - 0.5 + f.offset;
    if f.filter_size == 1 {
        let hi = f.src_size.wrapping_sub(1) as f64;
        *pos = src_pos.round().max(0.0).min(hi) as i32;
        out[0] = SWS_FILTER_SCALE;
        return;
    }

    /* First pixel that is actually within the filter envelope */
    let start_pos = src_pos - radius;
    let mut start_idx = start_pos.ceil() as i64;
    start_idx = start_idx.max(0); /* edge clamping */
    start_idx = start_idx.min(f.src_size.wrapping_sub(f.filter_size) as i64);
    let offset = start_idx as f64 - src_pos;
    *pos = start_idx as i32;

    /*
     * Generate raw filter weights with maximum precision. Sum the positive
     * and negative weights separately to avoid catastrophic cancellation. This
     * summation order should already give the best precision because abs(w)
     * is monotonically decreasing
     */
    let base = stretch_inv * offset;
    let mut wsum_pos = 0.0;
    let mut wsum_neg = 0.0;
    for i in 0..filter_size {
        tmp[i] = scaler_sample(fun, base + stretch_inv * i as f64);
        if tmp[i] >= 0.0 {
            wsum_pos += tmp[i];
        } else {
            wsum_neg += tmp[i];
        }
    }

    let wsum = wsum_pos + wsum_neg;
    assert!(wsum > 0.0, "wsum > 0");

    /* Generate correctly rounded filter weights with error diffusion */
    let mut error = 0.0;
    let mut sum_pos = 0i32;
    let mut sum_neg = 0i32;
    for i in 0..filter_size {
        if i == filter_size - 1 {
            /* Ensure weights sum to exactly SWS_FILTER_SCALE */
            out[i] = SWS_FILTER_SCALE
                .wrapping_sub(sum_pos)
                .wrapping_sub(sum_neg);
        } else {
            let w = tmp[i] / wsum + error;
            out[i] = (w * SWS_FILTER_SCALE as f64).round() as i32;
            error = w - out[i] as f64 / SWS_FILTER_SCALE as f64;
        }
        if out[i] >= 0 {
            sum_pos = sum_pos.wrapping_add(out[i]);
        } else {
            sum_neg = sum_neg.wrapping_add(out[i]);
        }
    }

    if sum_pos > f.sum_positive {
        f.sum_positive = sum_pos;
    }
    if sum_neg < f.sum_negative {
        f.sum_negative = sum_neg;
    }
}

// `sws_filter_free` — the C refstruct free callback.  No Rust counterpart:
// `SwsFilterWeights` owns its `Vec`s.

/// `validate_params` — per-scaler parameter sanity check.
fn validate_params(fun: &SwsFilterFunction, scaler: i32) -> bool {
    match scaler {
        SWS_SCALE_GAUSSIAN => fun.params[0] >= 0.0, /* sigma */
        SWS_SCALE_LANCZOS => fun.params[0] >= 1.0 && fun.params[0] <= RADIUS_MAX, /* radius */
        SWS_SCALE_BICUBIC => fun.params[0] < 3.0, /* B param (division by zero) */
        _ => true,
    }
}

/*
 * Numerically estimate the last intersection between the function value
 * and the cutoff domain [-SWS_MAX_REDUCE_CUTOFF, SWS_MAX_REDUCE_CUTOFF].
 */
fn est_filter_radius(fun: &SwsFilterFunction) -> f64 {
    let bound = fun.radius;
    let step = 1e-2;

    let mut radius = bound;
    let mut prev = 0.0;
    let mut fprev = 1.0; /* f(0) is always 1.0 */
    let mut integral = 0.0;
    let mut x = step;
    while x < bound + step {
        let fx = scaler_sample(fun, x);
        integral += (fprev + fx) * step; /* trapezoidal rule (mirrored) */
        let cutoff = SWS_MAX_REDUCE_CUTOFF * integral;
        if (fprev > cutoff && fx <= cutoff) || (fprev < -cutoff && fx >= -cutoff) {
            /* estimate crossing with secant method; note that we have to
             * bias by the cutoff to find the actual cutoff radius */
            let estimate = fx + if fx > fprev { cutoff } else { -cutoff };
            let root = x - estimate * (x - prev) / (fx - fprev);
            radius = root.min(bound);
        }
        prev = x;
        fprev = fx;
        x += step;
    }

    radius
}

/// Zeroed `Vec<i32>` of `n` elements, or `None` on allocation failure
/// (models `av_refstruct_allocz` returning NULL).
fn alloc_zeroed_i32(n: usize) -> Option<Vec<i32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    v.resize(n, 0);
    Some(v)
}

/// Zeroed `Vec<f64>` of `n` elements, or `None` on allocation failure
/// (models `av_malloc` returning NULL).
fn alloc_zeroed_f64(n: usize) -> Option<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    v.resize(n, 0.0);
    Some(v)
}

/// `ff_sws_filter_generate` — generate the integer tap weights of a
/// separable resampling kernel for one axis.
///
/// Returns `0` on success (and stores the filter in `*out`), or a negative
/// `AVERROR` code: `AVERROR(EINVAL)` for an unknown scaler / invalid
/// parameters, `AVERROR(ENOTSUP)` if the filter would exceed
/// [`SWS_FILTER_SIZE_MAX`], `AVERROR(ENOMEM)` on allocation failure.
pub fn ff_sws_filter_generate(
    log: Option<&OptObject>,
    params: &SwsFilterParams,
    out: &mut Option<SwsFilterWeights>,
) -> i32 {
    let mut scaler = params.scaler;
    if scaler < 0 || scaler >= SWS_SCALE_NB {
        return AVERROR_EINVAL;
    }

    if scaler == SWS_SCALE_AUTO {
        scaler = SWS_SCALE_BICUBIC;
    }

    let mut virtual_size = params.virtual_size;
    if virtual_size == 0.0 {
        virtual_size = params.dst_size as f64;
    }

    let ratio = virtual_size / params.src_size as f64;
    let mut stretch = 1.0;
    if ratio < 1.0 && scaler != SWS_SCALE_POINT {
        /* Widen filter for downscaling (anti-aliasing) */
        stretch = 1.0 / ratio;
    }

    if scaler == SWS_SCALE_AREA {
        /*
         * SWS_SCALE_AREA is a pseudo-filter that is equivalent to bilinear
         * filtering for upscaling (since bilinear just evenly mixes samples
         * according to the relative distance), and equivalent to (anti-aliased)
         * point sampling for downscaling.
         */
        scaler = if ratio >= 1.0 {
            SWS_SCALE_BILINEAR
        } else {
            SWS_SCALE_POINT
        };
    }

    let mut fun = FILTER_FUNCTIONS[scaler as usize];
    if fun.kernel.is_none() {
        return AVERROR_EINVAL;
    }

    for i in 0..SWS_NUM_SCALER_PARAMS {
        if params.scaler_params[i] != SWS_PARAM_DEFAULT as f64 {
            fun.params[i] = params.scaler_params[i];
        }
    }

    if !validate_params(&fun, scaler) {
        av_log(
            log,
            AV_LOG_ERROR,
            &format!(
                "Invalid parameters for scaler {}: {{{:.6}, {:.6}}}\n",
                fun.name_str(),
                fun.params[0],
                fun.params[1]
            ),
        );
        return AVERROR_EINVAL;
    }

    if fun.radius < 0.0 {
        /* tunable width kernels like lanczos */
        fun.radius = fun.params[0];
    }

    let mut radius = match scaler {
        SWS_SCALE_POINT => 0.5,
        SWS_SCALE_BILINEAR => 1.0 - SWS_MAX_REDUCE_CUTOFF,
        _ => {
            /* Numerically estimate radius of nontrivial or parametric kernels */
            est_filter_radius(&fun)
        }
    };
    radius *= stretch;

    let mut filter_size = (radius * 2.0).ceil() as i32;
    filter_size = filter_size.min(params.src_size);
    assert!(filter_size >= 1, "filter_size >= 1");
    if filter_size > SWS_FILTER_SIZE_MAX {
        return AVERROR_ENOTSUP;
    }

    let mut filter = SwsFilterWeights {
        filter_size,
        weights: Vec::new(),
        num_weights: 0,
        offsets: Vec::new(),
        src_size: params.src_size,
        dst_size: params.dst_size,
        virtual_size,
        offset: params.offset,
        name: fun.name,
        sum_positive: 0,
        sum_negative: 0,
    };
    if filter.filter_size == 1 {
        filter.sum_positive = SWS_FILTER_SCALE;
    }

    av_log(
        log,
        AV_LOG_DEBUG,
        &format!(
            "Generating {} filter with {} taps (radius = {:.6})\n",
            filter.name_str(),
            filter.filter_size,
            radius
        ),
    );

    filter.num_weights = (params.dst_size as usize).wrapping_mul(filter.filter_size as usize);
    filter.weights = match alloc_zeroed_i32(filter.num_weights) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };

    filter.offsets = match alloc_zeroed_i32(params.dst_size as usize) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };

    let mut tmp = match alloc_zeroed_f64(filter.filter_size as usize) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };

    let ratio_inv = 1.0 / ratio;
    let stretch_inv = 1.0 / stretch;
    for i in 0..params.dst_size {
        compute_row(
            &mut filter,
            &fun,
            radius,
            ratio_inv,
            stretch_inv,
            i,
            &mut tmp,
        );
    }

    *out = Some(filter);
    0
}
