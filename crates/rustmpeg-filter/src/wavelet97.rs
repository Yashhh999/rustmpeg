//! `libavfilter/wavelet97.c` + `libavfilter/wavelet97.h` — literal port of
//! the undecimated and decimated 9/7 wavelet transforms.
//!
//! # Provenance
//!
//! Upstream `wavelet97.c` lives on `master` (extracted from `vf_owdenoise.c`
//! by commits `c1fd7be5` / `20517294` / `ba940deb`, Oct 2026).  The local
//! `release/9.1` checkout (`08fe207`) predates the extraction: its
//! `libavfilter/vf_owdenoise.c` carries the *identical* core kernels inline
//! (`decompose` / `compose` / `decompose2D` / `compose2D` / `decompose2D2` /
//! `compose2D2`, byte-for-byte the same arithmetic).  This port follows the
//! extracted `master` module, which is a superset: it adds the `line0..line1`
//! line-range parameters (for slice threading) and the decimated transform.
//! The `release/9.1` inline kernels are the same code with `line0 = 0`,
//! `line1 = h` (resp. `w`), so the port is bit-exact for both.
//!
//! # Coverage
//!
//! * [`FF_WAVELET97_COEFF`] (`ff_wavelet97_coeff[2][5]`): analysis lowpass /
//!   highpass filters, both symmetric around tap 0.  The highpass row has
//!   only 4 taps; the 5th is the implicit C `0.0` (kept explicitly here
//!   because `0.0 * s` can flip the sign of a zero sum).
//! * The file-static inverse table `icoeff[2][5]` (lowpass row 4 taps +
//!   implicit `0.0`).
//! * [`ff_wavelet97_decompose_lines`] / [`ff_wavelet97_compose_lines`]:
//!   undecimated analysis / synthesis of lines `line0..line1-1` along one
//!   direction, with filter dilation `step` (`1 << level`).
//! * [`ff_wavelet97_decompose_decimated_lines`] /
//!   [`ff_wavelet97_compose_decimated_lines`]: decimated analysis /
//!   synthesis (lowpass at even, highpass at odd positions).
//! * [`ff_wavelet97_decompose`] / [`ff_wavelet97_compose`]: one level of 2D
//!   analysis / synthesis over 4 bands (LL, LH, HL, HH) with 2 scratch
//!   planes.
//!
//! # Mapping onto the local model
//!
//! C passes raw `float *` pointers and indexes them with `int` strides
//! (`xlinesize`, `ylinesize`, `xstride`, `ystride`, `linesize`).  Rust has
//! no pointer arithmetic, so:
//!
//! * Every plane is a `&[f32]` / `&mut [f32]` whose **start is the C
//!   pointer**.  The C expression `ptr + off` becomes a sub-slice
//!   `&plane[off..]`; all inner indices are relative to that start.
//! * Strides are the C `int` parameters, kept as `i32`.  They are required
//!   non-negative (all upstream callers pass top-down linesizes); a negative
//!   stride would make C read/write before the pointer (UB) and makes Rust
//!   panic on the slice bounds.
//! * Element offsets are computed with `i32` wrapping arithmetic, exactly
//!   matching a `-fwrapv` C build; an out-of-range offset panics on the
//!   slice bounds instead of reading out of bounds (C UB).
//! * 2D band arrays (`float *dst[4]`, `float *temp[2]`) become
//!   `[&mut [f32]; 4]` / `[&mut [f32]; 2]`; the caller must supply disjoint
//!   buffers (as in C, where they are separate allocations).
//!
//! # Floating-point exactness
//!
//! The kernels accumulate in `double` but store to `float`.  The critical
//! detail is that `src[a] + src[b]` (both `float`) is a **single-precision**
//! add in C (`FLT_EVAL_METHOD == 0` on x86-64 SSE); it is widened to
//! `double` only afterwards.  The Rust port therefore computes
//! `(src[a] + src[b]) as f64` — an `f32` add followed by a widening — and
//! never `(src[a] as f64) + (src[b] as f64)`.  All other operations are
//! plain `f64` mul/add and a final `as f32` store (round-to-nearest, as
//! `cvtsd2ss`).  No fused multiply-add is used (Rust does not contract;
//! the oracle harness is built with `-ffp-contract=off`).
//!
//! # Documented limits
//!
//! * `w >= 2` and `len >= 2` per the header docs (the mirror logic also
//!   behaves for `w == 1`, degenerating to `avpriv_mirror(_, 0) == 0`).
//! * `step >= 1`, `linesize >= 1`, non-negative line ranges with
//!   `line0 <= line1`.
//! * No architecture SIMD overrides exist for this file.
//!
//! # Traps
//!
//! * `ff_wavelet97_coeff[1][4]` and `icoeff[0][4]` are the implicit C `0.0`
//!   (the C initializers list only 4 taps for those rows).  They are kept
//!   explicitly: `0.0 * s` is `-0.0` for negative `s`, which can flip the
//!   sign of a zero accumulator.
//! * `avpriv_mirror(x, w)` (`libavutil/internal.h`) compares
//!   `(unsigned)x > (unsigned)w`, so negative `x` reflects; it is ported
//!   with `i32` wrapping ops.
//! * In `compose_decimated`, the tap selector is `(x + i) & 1` (not
//!   `x & 1`): the inverse highpass taps are read from the opposite
//!   polyphase row.
//! * `ff_wavelet97_decompose`'s vertical passes swap `w`/`h`
//!   (`w = h, h = w`) and use `xlinesize = linesize, ylinesize = 1`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::cast_lossless,
    clippy::manual_midpoint
)]

/// `ff_wavelet97_coeff[2][5]`: analysis lowpass and highpass filters, both
/// symmetric around tap 0.
pub const FF_WAVELET97_COEFF: [[f64; 5]; 2] = [
    [
        0.6029490182363579 * std::f64::consts::SQRT_2,
        0.2668641184428723 * std::f64::consts::SQRT_2,
        -0.07822326652898785 * std::f64::consts::SQRT_2,
        -0.01686411844287495 * std::f64::consts::SQRT_2,
        0.02674875741080976 * std::f64::consts::SQRT_2,
    ],
    [
        1.115087052456994 / std::f64::consts::SQRT_2,
        -0.5912717631142470 / std::f64::consts::SQRT_2,
        -0.05754352622849957 / std::f64::consts::SQRT_2,
        0.09127176311424948 / std::f64::consts::SQRT_2,
        // C initializer lists only 4 taps: the 5th is the implicit 0.0.
        0.0,
    ],
];

/// `icoeff[2][5]` (file-static in C): inverse filters.  The lowpass row has
/// only 4 taps; the 5th is the implicit C `0.0`.
const ICOEFF: [[f64; 5]; 2] = [
    [
        1.115087052456994 / std::f64::consts::SQRT_2,
        0.5912717631142470 / std::f64::consts::SQRT_2,
        -0.05754352622849957 / std::f64::consts::SQRT_2,
        -0.09127176311424948 / std::f64::consts::SQRT_2,
        // C initializer lists only 4 taps: the 5th is the implicit 0.0.
        0.0,
    ],
    [
        0.6029490182363579 * std::f64::consts::SQRT_2,
        -0.2668641184428723 * std::f64::consts::SQRT_2,
        -0.07822326652898785 * std::f64::consts::SQRT_2,
        0.01686411844287495 * std::f64::consts::SQRT_2,
        0.02674875741080976 * std::f64::consts::SQRT_2,
    ],
];

/// `avpriv_mirror()` (`libavutil/internal.h`): mirror `x` into `[0, w]`.
/// The `(unsigned)x > (unsigned)w` comparison makes negative `x` reflect.
fn avpriv_mirror(mut x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    while (x as u32) > (w as u32) {
        x = x.wrapping_neg();
        if x < 0 {
            x = x.wrapping_add(w.wrapping_mul(2));
        }
    }
    x
}

/// `decompose()` (file-static in C).
fn decompose(
    dst_l: &mut [f32],
    dst_h: &mut [f32],
    src: &[f32],
    coeff: &[[f64; 5]; 2],
    linesize: i32,
    w: i32,
) {
    for x in 0..w {
        let base = x.wrapping_mul(linesize) as usize;
        let mut sum_l = (src[base] as f64) * coeff[0][0];
        let mut sum_h = (src[base] as f64) * coeff[1][0];
        for i in 1..=4usize {
            let ii = i as i32;
            let i0 = avpriv_mirror(x.wrapping_sub(ii), w.wrapping_sub(1))
                .wrapping_mul(linesize) as usize;
            let i1 = avpriv_mirror(x.wrapping_add(ii), w.wrapping_sub(1))
                .wrapping_mul(linesize) as usize;
            // C: `float + float` is a single-precision add, widened to
            // double only when assigned to `s`.
            let s = (src[i0] + src[i1]) as f64;
            sum_l += coeff[0][i] * s;
            sum_h += coeff[1][i] * s;
        }
        dst_l[base] = sum_l as f32;
        dst_h[base] = sum_h as f32;
    }
}

/// `compose()` (file-static in C).
fn compose(
    dst: &mut [f32],
    src_l: &[f32],
    src_h: &[f32],
    linesize: i32,
    w: i32,
) {
    for x in 0..w {
        let base = x.wrapping_mul(linesize) as usize;
        let mut sum_l = (src_l[base] as f64) * ICOEFF[0][0];
        let mut sum_h = (src_h[base] as f64) * ICOEFF[1][0];
        for i in 1..=4usize {
            let ii = i as i32;
            let x0 = avpriv_mirror(x.wrapping_sub(ii), w.wrapping_sub(1))
                .wrapping_mul(linesize) as usize;
            let x1 = avpriv_mirror(x.wrapping_add(ii), w.wrapping_sub(1))
                .wrapping_mul(linesize) as usize;
            // C: `float + float` is a single-precision add, widened to
            // double only for the multiply.
            let sl = (src_l[x0] + src_l[x1]) as f64;
            let sh = (src_h[x0] + src_h[x1]) as f64;
            sum_l += ICOEFF[0][i] * sl;
            sum_h += ICOEFF[1][i] * sh;
        }
        dst[base] = ((sum_l + sum_h) * 0.5) as f32;
    }
}

/// `decompose_decimated()` (file-static in C).
fn decompose_decimated(
    dst: &mut [f32],
    src: &[f32],
    coeff: &[[f64; 5]; 2],
    stride: i32,
    n: i32,
) {
    for x in 0..n {
        let c = &coeff[(x & 1) as usize];
        let base = x.wrapping_mul(stride) as usize;
        let mut sum = (src[base] as f64) * c[0];
        for i in 1..=4usize {
            let ii = i as i32;
            let i0 = avpriv_mirror(x.wrapping_sub(ii), n.wrapping_sub(1))
                .wrapping_mul(stride) as usize;
            let i1 = avpriv_mirror(x.wrapping_add(ii), n.wrapping_sub(1))
                .wrapping_mul(stride) as usize;
            let s = (src[i0] + src[i1]) as f64;
            sum += c[i] * s;
        }
        dst[base] = sum as f32;
    }
}

/// `compose_decimated()` (file-static in C).
fn compose_decimated(dst: &mut [f32], src: &[f32], stride: i32, n: i32) {
    for x in 0..n {
        let base = x.wrapping_mul(stride) as usize;
        let mut sum = (src[base] as f64) * ICOEFF[(x & 1) as usize][0];
        for i in 1..=4usize {
            let ii = i as i32;
            let i0 = avpriv_mirror(x.wrapping_sub(ii), n.wrapping_sub(1))
                .wrapping_mul(stride) as usize;
            let i1 = avpriv_mirror(x.wrapping_add(ii), n.wrapping_sub(1))
                .wrapping_mul(stride) as usize;
            // C: the tap row is selected with `(x + i) & 1`.
            let c = &ICOEFF[x.wrapping_add(ii) as usize & 1];
            let s = (src[i0] + src[i1]) as f64;
            sum += c[i] * s;
        }
        dst[base] = sum as f32;
    }
}

/// `ff_wavelet97_decompose_lines()`: undecimated analysis of lines
/// `line0..line1-1` along one direction.  Line `y`, sample `x` is at
/// `src[y * ylinesize + x * xlinesize]`, `x < w`, `w >= 2`.
pub fn ff_wavelet97_decompose_lines(
    dst_l: &mut [f32],
    dst_h: &mut [f32],
    src: &[f32],
    coeff: &[[f64; 5]; 2],
    xlinesize: i32,
    ylinesize: i32,
    step: i32,
    w: i32,
    line0: i32,
    line1: i32,
) {
    for y in line0..line1 {
        for x in 0..step {
            let wsub = w
                .wrapping_sub(x)
                .wrapping_add(step.wrapping_sub(1))
                .wrapping_div(step);
            // C forms `ptr + ylinesize*y + xlinesize*x` and calls
            // decompose(..., wsub); with wsub == 0 that is a no-op (the
            // pointer is never dereferenced), so skip it — Rust would
            // otherwise bounds-check the sub-slice start.
            if wsub == 0 {
                continue;
            }
            let off = y
                .wrapping_mul(ylinesize)
                .wrapping_add(x.wrapping_mul(xlinesize)) as usize;
            decompose(
                &mut dst_l[off..],
                &mut dst_h[off..],
                &src[off..],
                coeff,
                step.wrapping_mul(xlinesize),
                wsub,
            );
        }
    }
}

/// `ff_wavelet97_compose_lines()`: inverse of
/// [`ff_wavelet97_decompose_lines`] with [`FF_WAVELET97_COEFF`].
pub fn ff_wavelet97_compose_lines(
    dst: &mut [f32],
    src_l: &[f32],
    src_h: &[f32],
    xlinesize: i32,
    ylinesize: i32,
    step: i32,
    w: i32,
    line0: i32,
    line1: i32,
) {
    for y in line0..line1 {
        for x in 0..step {
            let wsub = w
                .wrapping_sub(x)
                .wrapping_add(step.wrapping_sub(1))
                .wrapping_div(step);
            // See ff_wavelet97_decompose_lines: wsub == 0 is a no-op in C.
            if wsub == 0 {
                continue;
            }
            let off = y
                .wrapping_mul(ylinesize)
                .wrapping_add(x.wrapping_mul(xlinesize)) as usize;
            compose(
                &mut dst[off..],
                &src_l[off..],
                &src_h[off..],
                step.wrapping_mul(xlinesize),
                wsub,
            );
        }
    }
}

/// `ff_wavelet97_decompose_decimated_lines()`: decimated analysis of lines
/// `line0..line1-1` along one direction.  Line `y`, sample `x` is at
/// `src[y * ystride + x * xstride]`, `x < len`, `len >= 2`.  Lowpass
/// coefficients are written to even, highpass ones to odd `x` of `dst`.
pub fn ff_wavelet97_decompose_decimated_lines(
    dst: &mut [f32],
    src: &[f32],
    coeff: &[[f64; 5]; 2],
    xstride: i32,
    ystride: i32,
    len: i32,
    line0: i32,
    line1: i32,
) {
    for y in line0..line1 {
        let off = y.wrapping_mul(ystride) as usize;
        decompose_decimated(&mut dst[off..], &src[off..], coeff, xstride, len);
    }
}

/// `ff_wavelet97_compose_decimated_lines()`: inverse of
/// [`ff_wavelet97_decompose_decimated_lines`] with [`FF_WAVELET97_COEFF`].
pub fn ff_wavelet97_compose_decimated_lines(
    dst: &mut [f32],
    src: &[f32],
    xstride: i32,
    ystride: i32,
    len: i32,
    line0: i32,
    line1: i32,
) {
    for y in line0..line1 {
        let off = y.wrapping_mul(ystride) as usize;
        compose_decimated(&mut dst[off..], &src[off..], xstride, len);
    }
}

/// `ff_wavelet97_decompose()`: one level of undecimated 2D analysis, filters
/// mirrored at the plane borders.  `dst` holds the LL, LH, HL, HH bands
/// (horizontal/vertical filter), `temp` two scratch planes, all with the
/// same `linesize` (distance between lines in floats).
pub fn ff_wavelet97_decompose(
    dst: [&mut [f32]; 4],
    src: &[f32],
    temp: [&mut [f32]; 2],
    coeff: &[[f64; 5]; 2],
    linesize: i32,
    step: i32,
    w: i32,
    h: i32,
) {
    let [t0, t1] = temp;
    let [d0, d1, d2, d3] = dst;
    ff_wavelet97_decompose_lines(&mut *t0, &mut *t1, src, coeff, 1, linesize, step, w, 0, h);
    ff_wavelet97_decompose_lines(&mut *d0, &mut *d1, &*t0, coeff, linesize, 1, step, h, 0, w);
    ff_wavelet97_decompose_lines(&mut *d2, &mut *d3, &*t1, coeff, linesize, 1, step, h, 0, w);
}

/// `ff_wavelet97_compose()`: one level of 2D synthesis, the inverse of
/// [`ff_wavelet97_decompose`] with [`FF_WAVELET97_COEFF`].
pub fn ff_wavelet97_compose(
    dst: &mut [f32],
    src: [& [f32]; 4],
    temp: [&mut [f32]; 2],
    linesize: i32,
    step: i32,
    w: i32,
    h: i32,
) {
    let [t0, t1] = temp;
    let [s0, s1, s2, s3] = src;
    ff_wavelet97_compose_lines(&mut *t0, s0, s1, linesize, 1, step, h, 0, w);
    ff_wavelet97_compose_lines(&mut *t1, s2, s3, linesize, 1, step, h, 0, w);
    ff_wavelet97_compose_lines(dst, &*t0, &*t1, 1, linesize, step, w, 0, h);
}
