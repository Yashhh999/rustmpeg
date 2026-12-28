//! `libavfilter/transform.c` + `libavfilter/transform.h` (FFmpeg
//! release/9.1) — affine image transform with nearest / bilinear /
//! biquadratic interpolation and blank / original / clamp / mirror edge
//! filling.
//!
//! # Coverage
//!
//! * The three `INTERPOLATE_METHOD` instantiations, exposed `pub` like
//!   [`crate::bbox`]'s file-static kernels so the oracle can drive them
//!   directly: [`interpolate_nearest`], [`interpolate_bilinear`],
//!   [`interpolate_biquadratic`].
//! * The `PIXEL` macro as the shared bounds-checked fetch [`pixel`].
//! * [`ff_get_matrix`] — the 9-item affine matrix builder.
//! * [`ff_affine_transform`] — the per-pixel inverse-mapping loop.
//! * The two `libavutil` helpers the C file pulls in transitively:
//!   [`av_clipf`] (`libavutil/common.h`) and [`avpriv_mirror`]
//!   (`libavutil/internal.h`, reached through `common.h`'s
//!   `HAVE_AV_CONFIG_H` branch). Both are `pub` for oracle replay.
//! * The `enum InterpolateMethod` / `enum FillMethod` constants
//!   ([`INTERPOLATE_NEAREST`] … [`FILL_DEFAULT`]).
//!
//! # Mapping onto the local model
//!
//! C's `const uint8_t *src` / `uint8_t *dst` become `&[u8]` / `&mut [u8]`
//! byte slices; `src_stride` / `dst_stride` / `width` / `height` stay
//! `i32` to match the C `int` (the loop sentinels and the wrapping index
//! arithmetic depend on signed 32-bit semantics). Strides must be
//! non-negative: the crate forbids `unsafe`, so a negative stride cannot
//! be expressed as a slice view. `matrix` is `&mut [f32]` / `&[f32]`;
//! indexing `matrix[0..=8]` panics when fewer than 9 floats are supplied,
//! the safe equivalent of the C out-of-bounds access. Out-of-range
//! `src`/`dst` indices panic likewise.
//!
//! # Bit-exactness notes (traps)
//!
//! * **`x + 0.5` is a *double* add.** In `interpolate_nearest` the C
//!   literal `0.5` is a `double`, so `x + 0.5` promotes `x` to `double`
//!   before adding; `(int)` then truncates the double. Rust must write
//!   `(x as f64 + 0.5)`. Doing the add in `f32` differs observably: for
//!   `x = 0.49999997f` the double add yields `0.99999997… → 0` while the
//!   float add rounds to `1.0 → 1`.
//! * **`(int)float` uses x86 `cvttss2si`/`cvttsd2si` semantics.** The C
//!   conversion is undefined for NaN / out-of-range inputs; gcc `-O2`
//!   emits `cvttss2si`/`cvttsd2si`, which return `i32::MIN`
//!   (`0x80000000`) for those. [`c_int_f`] / [`c_int_d`] replicate that
//!   exactly (NaN, `>= 2^31`, `< -2^31` → `i32::MIN`; otherwise truncate
//!   toward zero). Plain Rust `as` would saturate instead.
//! * **`float → uint8_t` wraps modulo 256.** The interpolation kernels
//!   return `uint8_t`; gcc converts via `cvttss2si` to `i32` and keeps the
//!   low 8 bits. Bilinear weights can be negative (e.g. `x = -0.5` gives
//!   `x_f = 0`, `x_c = 1`, so `(x - x_f) = -0.5`), so the float result can
//!   leave `[0, 255]`: `-1.5 → -1 → 255`, `300.7 → 300 → 44`,
//!   `-300.7 → -300 → 212`. NaN / out-of-range → `i32::MIN → 0`.
//!   [`c_u8`] replicates this; Rust's saturating `as u8` would clamp.
//! * **`sqrt` is the *double* `sqrt`.** In `interpolate_biquadratic`,
//!   `sqrt((x_c - x) * (y_c - y))` promotes the `f32` product to `f64`,
//!   takes the double square root, subtracts from `1` in `f64`, and only
//!   then rounds back to `f32` for `f1`…`f4`. The final
//!   `(v1*f1 + …) / (f1 + …)` is `f32` throughout.
//! * **`cos`/`sin` are the double libm functions.** `ff_get_matrix`
//!   computes `scale_x * cos(angle)` in `f64` (angle promoted) and rounds
//!   the product to `f32`; `matrix[1] = -sin(angle)` likewise. Rust's
//!   `f64::cos`/`f64::sin` call the same platform libm, so the bits match.
//! * **`av_clipf` is the raw `FFMIN(FFMAX())` ternaries**, not
//!   `f32::min`/`f32::max`: with a NaN first argument `FFMAX(a, amin)`
//!   yields `amin` (the comparison is false), which matters for
//!   `FILL_CLAMP` with a NaN coordinate.
//! * **`avpriv_mirror` compares as `unsigned`.** The loop condition
//!   `(unsigned)x > (unsigned)w` and the negation/`+= 2*w` use wrapping
//!   32-bit arithmetic (`-fwrapv`); [`avpriv_mirror`] ports it with
//!   `wrapping_neg` / `wrapping_add`. `w == 0` returns 0 immediately.
//! * **`def` is *not* reset per pixel.** It is initialised to 0 once
//!   before the loops and only written by the `FILL_ORIGINAL` /
//!   `FILL_CLAMP` / `FILL_MIRROR` cases. With `FILL_BLANK` (or any
//!   invalid `fill`) it stays 0 for the whole call — the C `switch` has
//!   no `default`. The port keeps `def` in a loop-carried variable with a
//!   catch-all arm.
//! * **`av_assert2` is compiled out.** The two `FILL_MIRROR` assertions
//!   (`x_s >= 0 && y_s >= 0`, `x_s < width && y_s < height`) are no-ops
//!   unless `ASSERT_LEVEL >= 2`; the port omits them (default build).
//! * **Index arithmetic wraps.** `y * stride + x`, `(int)y_s * src_stride
//!   + (int)x_s` and `x_f + 1` are C `int` operations compiled with
//!   `-fwrapv`; the port uses `wrapping_mul` / `wrapping_add` /
//!   `wrapping_neg` throughout.
//!
//! # Documented limits
//!
//! * The architecture SIMD overrides do not exist for this file (it is
//!   scalar C only); nothing to dispatch.
//! * Float→int conversions outside `[-2^31, 2^31)` are UB in C; the port
//!   pins the x86-64 `cvttss*` result (`i32::MIN`) that gcc `-O2`
//!   actually produces, which is what the oracle harness records.
//! * `FILL_MIRROR` with a NaN or huge coordinate hangs the C mirror loop
//!   (≈2^31 iterations); the oracle never generates such a combination
//!   and the port inherits the same loop verbatim.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use rustmpeg_util::mem::EINVAL;

/// `enum InterpolateMethod` (`transform.h`).
pub const INTERPOLATE_NEAREST: i32 = 0;
/// `enum InterpolateMethod` (`transform.h`).
pub const INTERPOLATE_BILINEAR: i32 = 1;
/// `enum InterpolateMethod` (`transform.h`).
pub const INTERPOLATE_BIQUADRATIC: i32 = 2;
/// `enum InterpolateMethod` (`transform.h`).
pub const INTERPOLATE_COUNT: i32 = 3;
/// `INTERPOLATE_DEFAULT` (`transform.h`) — `INTERPOLATE_BILINEAR`.
pub const INTERPOLATE_DEFAULT: i32 = INTERPOLATE_BILINEAR;
/// `INTERPOLATE_FAST` (`transform.h`) — `INTERPOLATE_NEAREST`.
pub const INTERPOLATE_FAST: i32 = INTERPOLATE_NEAREST;
/// `INTERPOLATE_BEST` (`transform.h`) — `INTERPOLATE_BIQUADRATIC`.
pub const INTERPOLATE_BEST: i32 = INTERPOLATE_BIQUADRATIC;

/// `enum FillMethod` (`transform.h`).
pub const FILL_BLANK: i32 = 0;
/// `enum FillMethod` (`transform.h`).
pub const FILL_ORIGINAL: i32 = 1;
/// `enum FillMethod` (`transform.h`).
pub const FILL_CLAMP: i32 = 2;
/// `enum FillMethod` (`transform.h`).
pub const FILL_MIRROR: i32 = 3;
/// `enum FillMethod` (`transform.h`).
pub const FILL_COUNT: i32 = 4;
/// `FILL_DEFAULT` (`transform.h`) — `FILL_ORIGINAL`.
pub const FILL_DEFAULT: i32 = FILL_ORIGINAL;

/// The `PIXEL(img, x, y, w, h, stride, def)` macro (`transform.c`).
///
/// Returns `def` when `x < 0 || y < 0` or `x >= w || y >= h`, else
/// `img[x + y * stride]`. The index is computed with wrapping 32-bit
/// arithmetic (C `int`, `-fwrapv`) and only evaluated in the in-bounds
/// branch.
fn pixel(src: &[u8], x: i32, y: i32, w: i32, h: i32, stride: i32, def: u8) -> u8 {
    if x < 0 || y < 0 {
        def
    } else if x >= w || y >= h {
        def
    } else {
        src[x.wrapping_add(y.wrapping_mul(stride)) as usize]
    }
}

/// C `(int)float` as compiled by gcc `-O2` on x86-64 (`cvttss2si`).
///
/// NaN, `>= 2^31` and `< -2^31` yield `i32::MIN` (the x86 "integer
/// indefinite" sentinel); everything else truncates toward zero. C leaves
/// the out-of-range cases undefined; this pins the observed behaviour.
#[inline]
fn c_int_f(v: f32) -> i32 {
    if v.is_nan() || v >= 2147483648.0f32 || v < -2147483648.0f32 {
        i32::MIN
    } else {
        v as i32
    }
}

/// C `(int)double` as compiled by gcc `-O2` on x86-64 (`cvttsd2si`).
///
/// Same semantics as [`c_int_f`] for `f64` input.
#[inline]
fn c_int_d(v: f64) -> i32 {
    if v.is_nan() || v >= 2147483648.0f64 || v < -2147483648.0f64 {
        i32::MIN
    } else {
        v as i32
    }
}

/// C `float → uint8_t` return conversion as compiled by gcc `-O2`.
///
/// `cvttss2si` to `i32` (see [`c_int_f`]) followed by a truncating
/// narrowing to 8 bits, i.e. the result is `c_int_f(v) mod 256`.
#[inline]
fn c_u8(v: f32) -> u8 {
    c_int_f(v) as u8
}

/// `av_clipf_c` (`libavutil/common.h`) — the raw `FFMIN(FFMAX(a, amin),
/// amax)` ternaries.
///
/// Kept as the literal nested comparisons (not `f32::min`/`max`) so the
/// NaN path matches: `FFMAX(NaN, amin)` is `amin` because `NaN > amin` is
/// false.
#[inline]
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    let t = if a > amin { a } else { amin };
    if t > amax { amax } else { t }
}

/// `avpriv_mirror` (`libavutil/internal.h`, static-inline).
///
/// Mirrors `x` into `[0, w]` by repeated negation / `+= 2*w`. The loop
/// condition compares `(unsigned)x > (unsigned)w`; the negation and the
/// `2*w` add use wrapping 32-bit arithmetic (C `int`, `-fwrapv`). `w == 0`
/// returns 0 immediately.
pub fn avpriv_mirror(x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    let mut x = x;
    while (x as u32) > (w as u32) {
        x = x.wrapping_neg();
        if x < 0 {
            x = x.wrapping_add(2i32.wrapping_mul(w));
        }
    }
    x
}

/// `interpolate_nearest` — the `INTERPOLATE_METHOD(interpolate_nearest)`
/// instance (`transform.c`).
///
/// Nearest neighbour: `PIXEL(src, (int)(x + 0.5), (int)(y + 0.5), …)`.
/// The `0.5` literal is a `double`, so the add is performed in `f64`
/// before the truncating conversion (see module docs).
pub fn interpolate_nearest(
    x: f32,
    y: f32,
    src: &[u8],
    width: i32,
    height: i32,
    stride: i32,
    def: u8,
) -> u8 {
    pixel(
        src,
        c_int_d(x as f64 + 0.5),
        c_int_d(y as f64 + 0.5),
        width,
        height,
        stride,
        def,
    )
}

/// `interpolate_bilinear` — the `INTERPOLATE_METHOD(interpolate_bilinear)`
/// instance (`transform.c`).
///
/// Returns `def` when `x < -1 || x > width || y < -1 || y > height`
/// (float comparisons, so NaN passes the guard). Otherwise the four
/// corners are fetched with `PIXEL` and combined with the bilinear
/// weights; the `f32` result is converted with [`c_u8`] (mod-256 wrap,
/// negative weights can overshoot).
pub fn interpolate_bilinear(
    x: f32,
    y: f32,
    src: &[u8],
    width: i32,
    height: i32,
    stride: i32,
    def: u8,
) -> u8 {
    if x < -1.0 || x > width as f32 || y < -1.0 || y > height as f32 {
        return def;
    }
    let x_f = c_int_f(x);
    let x_c = x_f.wrapping_add(1);
    let y_f = c_int_f(y);
    let y_c = y_f.wrapping_add(1);

    let v1 = i32::from(pixel(src, x_c, y_c, width, height, stride, def));
    let v2 = i32::from(pixel(src, x_c, y_f, width, height, stride, def));
    let v3 = i32::from(pixel(src, x_f, y_c, width, height, stride, def));
    let v4 = i32::from(pixel(src, x_f, y_f, width, height, stride, def));

    let xf = x_f as f32;
    let xc = x_c as f32;
    let yf = y_f as f32;
    let yc = y_c as f32;
    c_u8(
        v1 as f32 * (x - xf) * (y - yf)
            + v2 as f32 * ((x - xf) * (yc - y))
            + v3 as f32 * ((xc - x) * (y - yf))
            + v4 as f32 * ((xc - x) * (yc - y)),
    )
}

/// `interpolate_biquadratic` — the
/// `INTERPOLATE_METHOD(interpolate_biquadratic)` instance
/// (`transform.c`).
///
/// Same guard / corner fetch as [`interpolate_bilinear`], but the weights
/// are `f1..f4 = 1 - sqrt(…)` computed with the *double* `sqrt` and
/// rounded back to `f32`; the weighted sum is divided by the weight sum in
/// `f32` and converted with [`c_u8`].
pub fn interpolate_biquadratic(
    x: f32,
    y: f32,
    src: &[u8],
    width: i32,
    height: i32,
    stride: i32,
    def: u8,
) -> u8 {
    if x < -1.0 || x > width as f32 || y < -1.0 || y > height as f32 {
        return def;
    }
    let x_f = c_int_f(x);
    let x_c = x_f.wrapping_add(1);
    let y_f = c_int_f(y);
    let y_c = y_f.wrapping_add(1);

    let v1 = pixel(src, x_c, y_c, width, height, stride, def);
    let v2 = pixel(src, x_c, y_f, width, height, stride, def);
    let v3 = pixel(src, x_f, y_c, width, height, stride, def);
    let v4 = pixel(src, x_f, y_f, width, height, stride, def);

    let xf = x_f as f32;
    let xc = x_c as f32;
    let yf = y_f as f32;
    let yc = y_c as f32;
    let f1 = (1.0f64 - (((xc - x) * (yc - y)) as f64).sqrt()) as f32;
    let f2 = (1.0f64 - (((xc - x) * (y - yf)) as f64).sqrt()) as f32;
    let f3 = (1.0f64 - (((x - xf) * (yc - y)) as f64).sqrt()) as f32;
    let f4 = (1.0f64 - (((x - xf) * (y - yf)) as f64).sqrt()) as f32;
    c_u8(
        (v1 as f32 * f1 + v2 as f32 * f2 + v3 as f32 * f3 + v4 as f32 * f4)
            / (f1 + f2 + f3 + f4),
    )
}

/// `ff_get_matrix` (`transform.c`).
///
/// Fills the 9-item affine matrix
///
/// ```text
/// [ scale_x * cos(angle),  -sin(angle),  x_shift,
///             sin(angle),  scale_y * cos(angle),  y_shift,
///                      0,               0,        1 ]
/// ```
///
/// `cos`/`sin` are the double libm functions: `angle` is promoted to
/// `f64`, the products are computed in `f64` and rounded to `f32` on
/// assignment. `matrix[3] = -matrix[1]` is an exact `f32` negation.
pub fn ff_get_matrix(
    x_shift: f32,
    y_shift: f32,
    angle: f32,
    scale_x: f32,
    scale_y: f32,
    matrix: &mut [f32],
) {
    matrix[0] = (scale_x as f64 * (angle as f64).cos()) as f32;
    matrix[1] = (-(angle as f64).sin()) as f32;
    matrix[2] = x_shift;
    matrix[3] = -matrix[1];
    matrix[4] = (scale_y as f64 * (angle as f64).cos()) as f32;
    matrix[5] = y_shift;
    matrix[6] = 0.0;
    matrix[7] = 0.0;
    matrix[8] = 1.0;
}

/// `ff_affine_transform` (`transform.c`).
///
/// Inverse-maps every destination pixel `(x, y)` through the 9-item
/// `matrix` (`x_s = x*m0 + y*m1 + m2`, `y_s = x*m3 + y*m4 + m5`, all
/// `f32`), selects the edge-fill `def` value according to `fill`, and
/// writes `func(x_s, y_s, …)` to `dst[y * dst_stride + x]`.
///
/// Returns 0 on success, `AVERROR(EINVAL)` (= -22) when `interpolate` is
/// not one of the three `INTERPOLATE_*` values. An invalid `fill` (not
/// `FILL_ORIGINAL` / `FILL_CLAMP` / `FILL_MIRROR`) leaves the
/// loop-carried `def` at its previous value (0 for the whole call when
/// `fill == FILL_BLANK`), exactly like the C `switch` without a
/// `default`.
pub fn ff_affine_transform(
    src: &[u8],
    dst: &mut [u8],
    src_stride: i32,
    dst_stride: i32,
    width: i32,
    height: i32,
    matrix: &[f32],
    interpolate: i32,
    fill: i32,
) -> i32 {
    let func: fn(f32, f32, &[u8], i32, i32, i32, u8) -> u8 =
        match interpolate {
            INTERPOLATE_NEAREST => interpolate_nearest,
            INTERPOLATE_BILINEAR => interpolate_bilinear,
            INTERPOLATE_BIQUADRATIC => interpolate_biquadratic,
            _ => return -EINVAL,
        };

    let mut def: u8 = 0;
    for y in 0..height {
        for x in 0..width {
            let mut x_s = x as f32 * matrix[0] + y as f32 * matrix[1] + matrix[2];
            let mut y_s = x as f32 * matrix[3] + y as f32 * matrix[4] + matrix[5];

            match fill {
                FILL_ORIGINAL => {
                    def = src[y.wrapping_mul(src_stride).wrapping_add(x) as usize];
                }
                FILL_CLAMP => {
                    y_s = av_clipf(y_s, 0.0, (height - 1) as f32);
                    x_s = av_clipf(x_s, 0.0, (width - 1) as f32);
                    def = src[(c_int_f(y_s)
                        .wrapping_mul(src_stride)
                        .wrapping_add(c_int_f(x_s))) as usize];
                }
                FILL_MIRROR => {
                    x_s = avpriv_mirror(c_int_f(x_s), width - 1) as f32;
                    y_s = avpriv_mirror(c_int_f(y_s), height - 1) as f32;
                    // The C av_assert2() checks (x_s/y_s in range) are
                    // compiled out at the default ASSERT_LEVEL.
                    def = src[(c_int_f(y_s)
                        .wrapping_mul(src_stride)
                        .wrapping_add(c_int_f(x_s))) as usize];
                }
                _ => {}
            }

            dst[y.wrapping_mul(dst_stride).wrapping_add(x) as usize] =
                func(x_s, y_s, src, width, height, src_stride, def);
        }
    }
    0
}
