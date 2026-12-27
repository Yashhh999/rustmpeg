//! H.264 / AVC / MPEG-4 Part 10 DSP kernels - literal port of
//! `libavcodec/h264dsp_template.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! The C file is a preprocessor template: `libavcodec/h264dsp.c` `#include`s
//! it five times (`BIT_DEPTH` 8/9/10/12/14), instantiating 28 functions per
//! depth - 140 functions total, named exactly like the C symbols
//! (`FUNCC(a) = a ## _ ## BIT_DEPTH ## _c`):
//!
//! * Weighted prediction (`H264_WEIGHT(W)`, `W` = 16/8/4/2): 4
//!   [`weight_h264_pixels16_8_c`] ... [`weight_h264_pixels2_14_c`] + 4
//!   [`biweight_h264_pixels16_8_c`] ... [`biweight_h264_pixels2_14_c`].
//! * Luma loop filter: the `static av_always_inline` helper
//!   [`h264_loop_filter_luma_8_c`] ... [`h264_loop_filter_luma_14_c`] and its
//!   `v` / `h` / `h_mbaff` wrappers (inner_iters 4/4/2).
//! * Luma intra loop filter: [`h264_loop_filter_luma_intra_8_c`] ... and its
//!   `v` / `h` / `h_mbaff` wrappers (inner_iters 4/4/2).
//! * Chroma loop filter: [`h264_loop_filter_chroma_8_c`] ... and its
//!   `v` / `h` / `h_mbaff` / `h_422` / `h_422_mbaff` wrappers
//!   (inner_iters 2/2/1/4/2).
//! * Chroma intra loop filter: [`h264_loop_filter_chroma_intra_8_c`] ... and
//!   the same five wrappers (inner_iters 2/2/1/4/2).
//!
//! These are the C fallbacks installed by `ff_h264dsp_init` into
//! `H264DSPContext`; the x86/ARM/RISC-V SIMD overrides
//! (`libavcodec/x86/h264dsp_init.c`, ...) are out of scope for this file and
//! live in `rustmpeg-simd`. The SIMD kernels are bit-exact with the C ones
//! for every valid input, so this scalar port is the oracle.
//!
//! # The C template model
//!
//! ```c
//! #if BIT_DEPTH > 8
//! #   define pixel  uint16_t
//! #   define av_clip_pixel(a) av_clip_uintp2(a, BIT_DEPTH)
//! #else
//! #   define pixel  uint8_t
//! #   define av_clip_pixel(a) av_clip_uint8(a)
//! #endif
//! #define FUNCC(a)  a ## _ ## BIT_DEPTH ## _c
//! ```
//!
//! `bit_depth_template.c` is `#include`d once per depth; its
//! `AVCODEC_BIT_DEPTH_TEMPLATE_C` guard `#undef`s the previous instantiation
//! before redefining, which is why the five inclusions do not collide.
//!
//! # Mapping onto the local model
//!
//! The crate is `#![forbid(unsafe_code)]`, so the C pointer soup is expressed
//! with slices while keeping the C semantics exactly:
//!
//! * The weight/biweight kernels take `block: &mut [u8]` / `&mut [u16]`
//!   starting at the C `_block` pointer and a **byte** `stride: isize`
//!   (the C `ptrdiff_t`). The C `stride >>= sizeof(pixel)-1` is reproduced
//!   with `nonneg_stride(stride) >> (size_of::<pixel>() - 1)`, so the
//!   element stride is `stride` bytes for 8-bit and `stride / 2` for the
//!   high-depth forms. Row `y`, column `x` is element `y*stride + x`.
//! * The loop-filter helpers take the whole plane `pix: &mut [u8]` /
//!   `&mut [u16]` plus `pix_off: usize`, the **element** offset of the C
//!   `pix` pointer within the plane (the C kernels read `pix[-3*xstride]`
//!   etc., i.e. *before* the pointer). `xstride` / `ystride` are **byte**
//!   strides, converted with the same `>>= sizeof(pixel)-1`. The wrappers
//!   pass `size_of::<pixel>()` bytes as the `sizeof(pixel)` argument, so the
//!   `v_` forms step one element per inner iteration and the `h_` forms step
//!   one element per outer iteration.
//! * `tc0` is `&[i8; 4]` (the C `int8_t *tc0`, always 4 entries).
//! * The C `int` / `ptrdiff_t` parameters are `i32` / `isize`.
//!
//! All arithmetic is the C two's-complement `int` arithmetic. The
//! weight/biweight kernels use `wrapping_*` throughout because `weight`,
//! `offset`, `weightd`, `weights` are caller-controlled and the C expressions
//! (`(unsigned)offset << ...`, `block[x]*weight + offset`) wrap under
//! `-fwrapv`. The loop-filter pixel arithmetic is provably overflow-free for
//! any `u8`/`u16` pixel values (max intermediate ~73665), so plain operators
//! are used there; `alpha` / `beta` are caller-controlled and use
//! `wrapping_shl`. Variable shifts use `wrapping_shl` / `wrapping_shr`
//! (x86 masks the count to 5 bits, which is what a C compiler emits for a
//! variable shift; the C oracle only exercises the defined range).
//!
//! # Documented limits
//!
//! * Negative strides are unsupported: a Rust slice cannot address memory
//!   before its start, so `nonneg_stride` panics on a negative `stride` /
//!   `xstride` / `ystride` (C would walk backwards; no upstream call site
//!   ever passes a negative stride - all pass `linesize` or
//!   `sizeof(pixel)`).
//! * `log2_denom` must be in `0..=31` (H.264 uses `0..=7`); the C
//!   `>> log2_denom` / `<< log2_denom` is undefined outside that range.
//!   `height` / `inner_iters` may be any `i32` (the C loops simply do not
//!   execute for `<= 0`).
//! * `alpha` / `beta` / `weight` / `offset` / `weightd` / `weights` are
//!   caller-controlled `i32`s; the port wraps exactly like the C `-fwrapv`
//!   build for every value, including `INT_MIN` / `INT_MAX`.
//! * C does not bounds-check the pixel buffers; Rust panics if the plane /
//!   block slice is too short for the written region plus the filter's
//!   negative-offset reads. Valid inputs (plane large enough, `pix_off`
//!   with enough leading elements) behave identically.
//! * The architecture-specific `ff_h264dsp_init_*` overrides are not ported
//!   (SIMD kernels belong to `rustmpeg-simd`). The C reference functions
//!   here are bit-exact with the asm kernels for all valid inputs.
//! * `loop_filter_strength` is SIMD-only upstream (the C version is inlined
//!   in `h264_loopfilter.c`); it is not part of this template.
//!
//! # Traps
//!
//! * **The luma filter increments `tc` even when `tc_orig == 0`.** The
//!   `if(tc_orig)` guard only skips the `p1'` / `q1'` *stores*; `tc++`
//!   runs unconditionally inside the `|p2-p0| < beta` / `|q2-q0| < beta`
//!   branches. `i_delta` is then clipped to `[-tc, tc]` with the *incremented*
//!   `tc`, so a zero `tc0` still produces `i_delta != 0` (e.g. a flat ramp
//!   with `tc0 = {0,0,0,0}` yields `i_delta = 2`).
//! * **The `p1'` / `q1'` stores in the luma filter have no `av_clip_pixel`.**
//!   `pix[-2*xstride] = p1 + av_clip(...)` stores the raw `int` into the
//!   pixel type (truncation). For in-range pixels the result is provably
//!   within `[0, maxpixel]` (the clip argument is bounded by `maxpixel - p1`
//!   above and `-p1` below), so the truncation never fires for valid input;
//!   for out-of-range `u16` pixels (e.g. 65535 in a 10-bit stream) it can
//!   wrap, exactly like the C `uint16_t` store.
//! * **The chroma `tc` is computed in `unsigned`.** `const int tc =
//!   ((tc0[i] - 1U) << (BIT_DEPTH - 8)) + 1;` - `tc0[i] - 1U` wraps as
//!   `u32`, the shift is an unsigned shift, `+ 1` wraps as `u32`, and only
//!   then is the result reinterpreted as `int`. `tc0[i] = 0` gives `tc = 0`
//!   (skip), `tc0[i] = -1` gives `tc = -1` (skip), `tc0[i] = 1` gives
//!   `tc = 1`.
//! * **The weight `offset` is computed in `unsigned`.** `offset =
//!   (unsigned)offset << (log2_denom + (BIT_DEPTH-8))` then
//!   `offset += 1 << (log2_denom-1)` (signed, wrapping). The biweight
//!   variant is `offset = (unsigned)((offset + 1) | 1) << log2_denom` -
//!   the `+ 1` and `| 1` force the rounding constant to be odd *before* the
//!   shift.
//! * **The intra filters store raw values (no `av_clip_pixel`).** All eight
//!   intra formulas are convex combinations (coefficient sums 8 for `>> 3`
//!   and 4 for `>> 2`), so for any `u8`/`u16` pixel values the results stay
//!   in `[0, maxpixel]` and the store is exact.
//! * **The intra filters read all six (or four) neighbours into locals
//!   before writing.** The `p3` / `q3` reads happen before the `p0'`..`p2'`
//!   / `q0'`..`q2'` stores; later iterations advance `pix` by `ystride` and
//!   never re-read a written element within the same call.
//! * **`v_loop_filter_*` vs `h_loop_filter_*` swap the stride roles.**
//!   `v_` passes `xstride = stride`, `ystride = sizeof(pixel)` (the edge is
//!   horizontal, the filter scans *columns*); `h_` passes
//!   `xstride = sizeof(pixel)`, `ystride = stride` (vertical edge, scans
//!   *rows*). The `mbaff` forms use `inner_iters = 2` (luma) / `1` (chroma);
//!   the `422` forms use `inner_iters = 4` (chroma) / `2` (chroma mbaff).
//! * **`av_clip_uint8` / `av_clip_uintp2` return `uint8_t` / `unsigned`,
//!   not `int`.** The clamped value is then converted to the pixel type;
//!   the port's `clip_pixel` returns `i32` in the clamped range and the
//!   store casts to `u8` / `u16` (exact, since the range fits).
//! * **`FFABS` is the C macro, not `i32::abs`.** `FFABS(INT_MIN)` is UB in C
//!   (wraps to `INT_MIN` under `-fwrapv`); the port uses `wrapping_neg` to
//!   match. Pixel differences never reach `INT_MIN` in practice.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

use rustmpeg_util::char::{av_clip, av_clip_uint8};

/// `FFABS(a)` for i32 - the C macro `((a) >= 0 ? (a) : (-(a)))`, with
/// `wrapping_neg` so `INT_MIN` wraps like the C `-fwrapv` build.
#[inline]
fn ffabs(a: i32) -> i32 {
    if a >= 0 { a } else { a.wrapping_neg() }
}

/// `av_clip_uintp2_c` (`libavutil/common.h`): clip to `[0, 2^p - 1]`,
/// returning `unsigned` like the C function.
#[inline]
const fn av_clip_uintp2(a: i32, p: u32) -> u32 {
    if (a as u32) & !((1u32 << p) - 1) != 0 {
        ((!a) >> 31) as u32 & ((1u32 << p) - 1)
    } else {
        a as u32
    }
}

/// `av_clip_pixel(a)` (`bit_depth_template.c`): `av_clip_uint8` at
/// `BIT_DEPTH == 8`, `av_clip_uintp2(a, BIT_DEPTH)` above. Returns the
/// clamped value as `i32` (always in `[0, 2^bd - 1]`, so the store cast to
/// `u8` / `u16` is exact).
#[inline]
const fn clip_pixel(v: i32, bd: u32) -> i32 {
    if bd == 8 {
        av_clip_uint8(v) as i32
    } else {
        av_clip_uintp2(v, bd) as i32
    }
}

/// Assert a non-negative stride and widen it. Private so the public kernels
/// do not trip `clippy::missing_panics_doc`.
#[inline]
fn nonneg_stride(stride: isize) -> usize {
    assert!(
        stride >= 0,
        "negative stride {stride} cannot be addressed by a Rust slice"
    );
    stride as usize
}

/// Element stride from a C byte stride: `stride >>= sizeof(pixel) - 1`.
#[inline]
fn elem_stride(stride: isize, pixel: usize) -> usize {
    nonneg_stride(stride) >> (pixel - 1)
}

// ---------------------------------------------------------------------------
// Weighted prediction (H264_WEIGHT(W))
// ---------------------------------------------------------------------------

/// `op_scale1(x)`: `block[x] = av_clip_pixel((block[x]*weight + offset) >> log2_denom)`.
macro_rules! weight_fn {
    ($name:ident, $pix:ty, $bd:literal, $w:expr) => {
        pub fn $name(
            block: &mut [$pix],
            stride: isize,
            height: i32,
            log2_denom: i32,
            weight: i32,
            offset: i32,
        ) {
            let stride = elem_stride(stride, core::mem::size_of::<$pix>());
            // C: offset = (unsigned)offset << (log2_denom + (BIT_DEPTH-8));
            let mut offset =
                ((offset as u32).wrapping_shl((log2_denom + ($bd - 8)) as u32)) as i32;
            // C: if(log2_denom) offset += 1<<(log2_denom-1);
            if log2_denom != 0 {
                offset = offset.wrapping_add(1 << (log2_denom - 1));
            }
            let mut row: usize = 0;
            for _ in 0..height {
                for x in 0..$w {
                    let i = row + x;
                    // C: block[x]*weight + offset, both wrapping int ops.
                    let v = (block[i] as i32)
                        .wrapping_mul(weight)
                        .wrapping_add(offset)
                        .wrapping_shr(log2_denom as u32);
                    block[i] = clip_pixel(v, $bd) as $pix;
                }
                row = row.wrapping_add(stride);
            }
        }
    };
}

/// `op_scale2(x)`: `dst[x] = av_clip_pixel((src[x]*weights + dst[x]*weightd + offset) >> (log2_denom+1))`.
macro_rules! biweight_fn {
    ($name:ident, $pix:ty, $bd:literal, $w:expr) => {
        pub fn $name(
            dst: &mut [$pix],
            src: &[$pix],
            stride: isize,
            height: i32,
            log2_denom: i32,
            weightd: i32,
            weights: i32,
            offset: i32,
        ) {
            let stride = elem_stride(stride, core::mem::size_of::<$pix>());
            // C: offset = (unsigned)offset << (BIT_DEPTH-8);
            let mut offset = ((offset as u32).wrapping_shl(($bd - 8) as u32)) as i32;
            // C: offset = (unsigned)((offset + 1) | 1) << log2_denom;
            offset = (((offset.wrapping_add(1)) | 1) as u32)
                .wrapping_shl(log2_denom as u32)
                as i32;
            let mut row: usize = 0;
            for _ in 0..height {
                for x in 0..$w {
                    let i = row + x;
                    // C: src[x]*weights + dst[x]*weightd + offset, wrapping.
                    let v = (src[i] as i32)
                        .wrapping_mul(weights)
                        .wrapping_add((dst[i] as i32).wrapping_mul(weightd))
                        .wrapping_add(offset)
                        .wrapping_shr((log2_denom + 1) as u32);
                    dst[i] = clip_pixel(v, $bd) as $pix;
                }
                row = row.wrapping_add(stride);
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Luma loop filter (h264_loop_filter_luma)
// ---------------------------------------------------------------------------

macro_rules! lf_luma_helper {
    ($name:ident, $pix:ty, $bd:literal) => {
        pub fn $name(
            pix: &mut [$pix],
            pix_off: usize,
            xstride: isize,
            ystride: isize,
            inner_iters: i32,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            let xstride = elem_stride(xstride, core::mem::size_of::<$pix>()) as isize;
            let ystride = elem_stride(ystride, core::mem::size_of::<$pix>()) as isize;
            // C: alpha <<= BIT_DEPTH - 8; beta <<= BIT_DEPTH - 8;
            let alpha = alpha.wrapping_shl(($bd - 8) as u32);
            let beta = beta.wrapping_shl(($bd - 8) as u32);
            let mut off = pix_off as isize;
            for i in 0..4 {
                // C: const int tc_orig = tc0[i] * (1 << (BIT_DEPTH - 8));
                let tc_orig = (tc0[i] as i32).wrapping_mul(1 << ($bd - 8));
                if tc_orig < 0 {
                    // C: pix += inner_iters*ystride; continue;
                    off = off.wrapping_add((inner_iters as isize).wrapping_mul(ystride));
                    continue;
                }
                for _ in 0..inner_iters {
                    let p0 = pix[(off - xstride) as usize] as i32;
                    let p1 = pix[(off - 2 * xstride) as usize] as i32;
                    let p2 = pix[(off - 3 * xstride) as usize] as i32;
                    let q0 = pix[off as usize] as i32;
                    let q1 = pix[(off + xstride) as usize] as i32;
                    let q2 = pix[(off + 2 * xstride) as usize] as i32;

                    if ffabs(p0 - q0) < alpha
                        && ffabs(p1 - p0) < beta
                        && ffabs(q1 - q0) < beta
                    {
                        let mut tc = tc_orig;
                        if ffabs(p2 - p0) < beta {
                            // C: if(tc_orig) pix[-2*xstride] = p1 + av_clip(...); tc++;
                            if tc_orig != 0 {
                                let v = p1.wrapping_add(av_clip(
                                    ((p2.wrapping_add((p0.wrapping_add(q0).wrapping_add(1)) >> 1)) >> 1)
                                        .wrapping_sub(p1),
                                    -tc_orig,
                                    tc_orig,
                                ));
                                pix[(off - 2 * xstride) as usize] = v as $pix;
                            }
                            tc = tc.wrapping_add(1);
                        }
                        if ffabs(q2 - q0) < beta {
                            if tc_orig != 0 {
                                let v = q1.wrapping_add(av_clip(
                                    ((q2.wrapping_add((p0.wrapping_add(q0).wrapping_add(1)) >> 1)) >> 1)
                                        .wrapping_sub(q1),
                                    -tc_orig,
                                    tc_orig,
                                ));
                                pix[(off + xstride) as usize] = v as $pix;
                            }
                            tc = tc.wrapping_add(1);
                        }
                        // C: i_delta = av_clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
                        let i_delta = av_clip(
                            (((q0.wrapping_sub(p0)).wrapping_mul(4))
                                .wrapping_add(p1.wrapping_sub(q1))
                                .wrapping_add(4))
                                >> 3,
                            -tc,
                            tc,
                        );
                        pix[(off - xstride) as usize] =
                            clip_pixel(p0.wrapping_add(i_delta), $bd) as $pix;
                        pix[off as usize] =
                            clip_pixel(q0.wrapping_sub(i_delta), $bd) as $pix;
                    }
                    off = off.wrapping_add(ystride);
                }
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Luma intra loop filter (h264_loop_filter_luma_intra)
// ---------------------------------------------------------------------------

macro_rules! lf_luma_intra_helper {
    ($name:ident, $pix:ty, $bd:literal) => {
        pub fn $name(
            pix: &mut [$pix],
            pix_off: usize,
            xstride: isize,
            ystride: isize,
            inner_iters: i32,
            alpha: i32,
            beta: i32,
        ) {
            let xstride = elem_stride(xstride, core::mem::size_of::<$pix>()) as isize;
            let ystride = elem_stride(ystride, core::mem::size_of::<$pix>()) as isize;
            let alpha = alpha.wrapping_shl(($bd - 8) as u32);
            let beta = beta.wrapping_shl(($bd - 8) as u32);
            let mut off = pix_off as isize;
            // C: for( d = 0; d < 4 * inner_iters; d++ )
            for _ in 0..(4 * inner_iters) {
                let p2 = pix[(off - 3 * xstride) as usize] as i32;
                let p1 = pix[(off - 2 * xstride) as usize] as i32;
                let p0 = pix[(off - xstride) as usize] as i32;
                let q0 = pix[off as usize] as i32;
                let q1 = pix[(off + xstride) as usize] as i32;
                let q2 = pix[(off + 2 * xstride) as usize] as i32;

                if ffabs(p0 - q0) < alpha
                    && ffabs(p1 - p0) < beta
                    && ffabs(q1 - q0) < beta
                {
                    if ffabs(p0 - q0) < ((alpha >> 2) + 2) {
                        if ffabs(p2 - p0) < beta {
                            let p3 = pix[(off - 4 * xstride) as usize] as i32;
                            // C: p0', p1', p2' (raw stores, convex combinations)
                            pix[(off - xstride) as usize] =
                                ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as $pix;
                            pix[(off - 2 * xstride) as usize] =
                                ((p2 + p1 + p0 + q0 + 2) >> 2) as $pix;
                            pix[(off - 3 * xstride) as usize] =
                                ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as $pix;
                        } else {
                            pix[(off - xstride) as usize] =
                                ((2 * p1 + p0 + q1 + 2) >> 2) as $pix;
                        }
                        if ffabs(q2 - q0) < beta {
                            let q3 = pix[(off + 3 * xstride) as usize] as i32;
                            pix[off as usize] =
                                ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as $pix;
                            pix[(off + xstride) as usize] =
                                ((p0 + q0 + q1 + q2 + 2) >> 2) as $pix;
                            pix[(off + 2 * xstride) as usize] =
                                ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as $pix;
                        } else {
                            pix[off as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as $pix;
                        }
                    } else {
                        pix[(off - xstride) as usize] =
                            ((2 * p1 + p0 + q1 + 2) >> 2) as $pix;
                        pix[off as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as $pix;
                    }
                }
                off = off.wrapping_add(ystride);
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Chroma loop filter (h264_loop_filter_chroma)
// ---------------------------------------------------------------------------

macro_rules! lf_chroma_helper {
    ($name:ident, $pix:ty, $bd:literal) => {
        pub fn $name(
            pix: &mut [$pix],
            pix_off: usize,
            xstride: isize,
            ystride: isize,
            inner_iters: i32,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            let xstride = elem_stride(xstride, core::mem::size_of::<$pix>()) as isize;
            let ystride = elem_stride(ystride, core::mem::size_of::<$pix>()) as isize;
            let alpha = alpha.wrapping_shl(($bd - 8) as u32);
            let beta = beta.wrapping_shl(($bd - 8) as u32);
            let mut off = pix_off as isize;
            for i in 0..4 {
                // C: const int tc = ((tc0[i] - 1U) << (BIT_DEPTH - 8)) + 1;
                //    (unsigned arithmetic throughout, then reinterpret as int)
                let tc = ((((tc0[i] as u32).wrapping_sub(1))
                    .wrapping_shl(($bd - 8) as u32))
                    .wrapping_add(1)) as i32;
                if tc <= 0 {
                    off = off.wrapping_add((inner_iters as isize).wrapping_mul(ystride));
                    continue;
                }
                for _ in 0..inner_iters {
                    let p0 = pix[(off - xstride) as usize] as i32;
                    let p1 = pix[(off - 2 * xstride) as usize] as i32;
                    let q0 = pix[off as usize] as i32;
                    let q1 = pix[(off + xstride) as usize] as i32;

                    if ffabs(p0 - q0) < alpha
                        && ffabs(p1 - p0) < beta
                        && ffabs(q1 - q0) < beta
                    {
                        let delta = av_clip(
                            ((q0.wrapping_sub(p0)).wrapping_mul(4)
                                .wrapping_add(p1.wrapping_sub(q1))
                                .wrapping_add(4))
                                >> 3,
                            -tc,
                            tc,
                        );
                        pix[(off - xstride) as usize] =
                            clip_pixel(p0.wrapping_add(delta), $bd) as $pix;
                        pix[off as usize] =
                            clip_pixel(q0.wrapping_sub(delta), $bd) as $pix;
                    }
                    off = off.wrapping_add(ystride);
                }
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Chroma intra loop filter (h264_loop_filter_chroma_intra)
// ---------------------------------------------------------------------------

macro_rules! lf_chroma_intra_helper {
    ($name:ident, $pix:ty, $bd:literal) => {
        pub fn $name(
            pix: &mut [$pix],
            pix_off: usize,
            xstride: isize,
            ystride: isize,
            inner_iters: i32,
            alpha: i32,
            beta: i32,
        ) {
            let xstride = elem_stride(xstride, core::mem::size_of::<$pix>()) as isize;
            let ystride = elem_stride(ystride, core::mem::size_of::<$pix>()) as isize;
            let alpha = alpha.wrapping_shl(($bd - 8) as u32);
            let beta = beta.wrapping_shl(($bd - 8) as u32);
            let mut off = pix_off as isize;
            for _ in 0..(4 * inner_iters) {
                let p0 = pix[(off - xstride) as usize] as i32;
                let p1 = pix[(off - 2 * xstride) as usize] as i32;
                let q0 = pix[off as usize] as i32;
                let q1 = pix[(off + xstride) as usize] as i32;

                if ffabs(p0 - q0) < alpha
                    && ffabs(p1 - p0) < beta
                    && ffabs(q1 - q0) < beta
                {
                    pix[(off - xstride) as usize] =
                        ((2 * p1 + p0 + q1 + 2) >> 2) as $pix;
                    pix[off as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as $pix;
                }
                off = off.wrapping_add(ystride);
            }
        }
    };
}

// ---------------------------------------------------------------------------
// v/h/mbaff wrappers (the C FUNCC(h264_*_loop_filter_*) thin functions)
// ---------------------------------------------------------------------------

/// `v` wrapper: `xstride = stride`, `ystride = sizeof(pixel)`, tc0 form.
macro_rules! wrap_v {
    ($name:ident, $helper:ident, $pix:ty, $inner:expr) => {
        pub fn $name(
            pix: &mut [$pix],
            pix_off: usize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            $helper(
                pix,
                pix_off,
                stride,
                core::mem::size_of::<$pix>() as isize,
                $inner,
                alpha,
                beta,
                tc0,
            );
        }
    };
}

/// `h` wrapper: `xstride = sizeof(pixel)`, `ystride = stride`, tc0 form.
macro_rules! wrap_h {
    ($name:ident, $helper:ident, $pix:ty, $inner:expr) => {
        pub fn $name(
            pix: &mut [$pix],
            pix_off: usize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            $helper(
                pix,
                pix_off,
                core::mem::size_of::<$pix>() as isize,
                stride,
                $inner,
                alpha,
                beta,
                tc0,
            );
        }
    };
}

/// `v` wrapper, intra form (no tc0).
macro_rules! wrap_vi {
    ($name:ident, $helper:ident, $pix:ty, $inner:expr) => {
        pub fn $name(
            pix: &mut [$pix],
            pix_off: usize,
            stride: isize,
            alpha: i32,
            beta: i32,
        ) {
            $helper(
                pix,
                pix_off,
                stride,
                core::mem::size_of::<$pix>() as isize,
                $inner,
                alpha,
                beta,
            );
        }
    };
}

/// `h` wrapper, intra form (no tc0).
macro_rules! wrap_hi {
    ($name:ident, $helper:ident, $pix:ty, $inner:expr) => {
        pub fn $name(
            pix: &mut [$pix],
            pix_off: usize,
            stride: isize,
            alpha: i32,
            beta: i32,
        ) {
            $helper(
                pix,
                pix_off,
                core::mem::size_of::<$pix>() as isize,
                stride,
                $inner,
                alpha,
                beta,
            );
        }
    };
}

// ---------------------------------------------------------------------------
// Instantiation: BIT_DEPTH 8 (pixel = u8)
// ---------------------------------------------------------------------------

weight_fn!(weight_h264_pixels16_8_c, u8, 8, 16);
weight_fn!(weight_h264_pixels8_8_c, u8, 8, 8);
weight_fn!(weight_h264_pixels4_8_c, u8, 8, 4);
weight_fn!(weight_h264_pixels2_8_c, u8, 8, 2);
biweight_fn!(biweight_h264_pixels16_8_c, u8, 8, 16);
biweight_fn!(biweight_h264_pixels8_8_c, u8, 8, 8);
biweight_fn!(biweight_h264_pixels4_8_c, u8, 8, 4);
biweight_fn!(biweight_h264_pixels2_8_c, u8, 8, 2);

lf_luma_helper!(h264_loop_filter_luma_8_c, u8, 8);
wrap_v!(h264_v_loop_filter_luma_8_c, h264_loop_filter_luma_8_c, u8, 4);
wrap_h!(h264_h_loop_filter_luma_8_c, h264_loop_filter_luma_8_c, u8, 4);
wrap_h!(h264_h_loop_filter_luma_mbaff_8_c, h264_loop_filter_luma_8_c, u8, 2);
lf_luma_intra_helper!(h264_loop_filter_luma_intra_8_c, u8, 8);
wrap_vi!(h264_v_loop_filter_luma_intra_8_c, h264_loop_filter_luma_intra_8_c, u8, 4);
wrap_hi!(h264_h_loop_filter_luma_intra_8_c, h264_loop_filter_luma_intra_8_c, u8, 4);
wrap_hi!(h264_h_loop_filter_luma_mbaff_intra_8_c, h264_loop_filter_luma_intra_8_c, u8, 2);
lf_chroma_helper!(h264_loop_filter_chroma_8_c, u8, 8);
wrap_v!(h264_v_loop_filter_chroma_8_c, h264_loop_filter_chroma_8_c, u8, 2);
wrap_h!(h264_h_loop_filter_chroma_8_c, h264_loop_filter_chroma_8_c, u8, 2);
wrap_h!(h264_h_loop_filter_chroma_mbaff_8_c, h264_loop_filter_chroma_8_c, u8, 1);
wrap_h!(h264_h_loop_filter_chroma422_8_c, h264_loop_filter_chroma_8_c, u8, 4);
wrap_h!(h264_h_loop_filter_chroma422_mbaff_8_c, h264_loop_filter_chroma_8_c, u8, 2);
lf_chroma_intra_helper!(h264_loop_filter_chroma_intra_8_c, u8, 8);
wrap_vi!(h264_v_loop_filter_chroma_intra_8_c, h264_loop_filter_chroma_intra_8_c, u8, 2);
wrap_hi!(h264_h_loop_filter_chroma_intra_8_c, h264_loop_filter_chroma_intra_8_c, u8, 2);
wrap_hi!(h264_h_loop_filter_chroma_mbaff_intra_8_c, h264_loop_filter_chroma_intra_8_c, u8, 1);
wrap_hi!(h264_h_loop_filter_chroma422_intra_8_c, h264_loop_filter_chroma_intra_8_c, u8, 4);
wrap_hi!(h264_h_loop_filter_chroma422_mbaff_intra_8_c, h264_loop_filter_chroma_intra_8_c, u8, 2);

// ---------------------------------------------------------------------------
// Instantiation: BIT_DEPTH 9 (pixel = u16)
// ---------------------------------------------------------------------------

weight_fn!(weight_h264_pixels16_9_c, u16, 9, 16);
weight_fn!(weight_h264_pixels8_9_c, u16, 9, 8);
weight_fn!(weight_h264_pixels4_9_c, u16, 9, 4);
weight_fn!(weight_h264_pixels2_9_c, u16, 9, 2);
biweight_fn!(biweight_h264_pixels16_9_c, u16, 9, 16);
biweight_fn!(biweight_h264_pixels8_9_c, u16, 9, 8);
biweight_fn!(biweight_h264_pixels4_9_c, u16, 9, 4);
biweight_fn!(biweight_h264_pixels2_9_c, u16, 9, 2);

lf_luma_helper!(h264_loop_filter_luma_9_c, u16, 9);
wrap_v!(h264_v_loop_filter_luma_9_c, h264_loop_filter_luma_9_c, u16, 4);
wrap_h!(h264_h_loop_filter_luma_9_c, h264_loop_filter_luma_9_c, u16, 4);
wrap_h!(h264_h_loop_filter_luma_mbaff_9_c, h264_loop_filter_luma_9_c, u16, 2);
lf_luma_intra_helper!(h264_loop_filter_luma_intra_9_c, u16, 9);
wrap_vi!(h264_v_loop_filter_luma_intra_9_c, h264_loop_filter_luma_intra_9_c, u16, 4);
wrap_hi!(h264_h_loop_filter_luma_intra_9_c, h264_loop_filter_luma_intra_9_c, u16, 4);
wrap_hi!(h264_h_loop_filter_luma_mbaff_intra_9_c, h264_loop_filter_luma_intra_9_c, u16, 2);
lf_chroma_helper!(h264_loop_filter_chroma_9_c, u16, 9);
wrap_v!(h264_v_loop_filter_chroma_9_c, h264_loop_filter_chroma_9_c, u16, 2);
wrap_h!(h264_h_loop_filter_chroma_9_c, h264_loop_filter_chroma_9_c, u16, 2);
wrap_h!(h264_h_loop_filter_chroma_mbaff_9_c, h264_loop_filter_chroma_9_c, u16, 1);
wrap_h!(h264_h_loop_filter_chroma422_9_c, h264_loop_filter_chroma_9_c, u16, 4);
wrap_h!(h264_h_loop_filter_chroma422_mbaff_9_c, h264_loop_filter_chroma_9_c, u16, 2);
lf_chroma_intra_helper!(h264_loop_filter_chroma_intra_9_c, u16, 9);
wrap_vi!(h264_v_loop_filter_chroma_intra_9_c, h264_loop_filter_chroma_intra_9_c, u16, 2);
wrap_hi!(h264_h_loop_filter_chroma_intra_9_c, h264_loop_filter_chroma_intra_9_c, u16, 2);
wrap_hi!(h264_h_loop_filter_chroma_mbaff_intra_9_c, h264_loop_filter_chroma_intra_9_c, u16, 1);
wrap_hi!(h264_h_loop_filter_chroma422_intra_9_c, h264_loop_filter_chroma_intra_9_c, u16, 4);
wrap_hi!(h264_h_loop_filter_chroma422_mbaff_intra_9_c, h264_loop_filter_chroma_intra_9_c, u16, 2);

// ---------------------------------------------------------------------------
// Instantiation: BIT_DEPTH 10 (pixel = u16)
// ---------------------------------------------------------------------------

weight_fn!(weight_h264_pixels16_10_c, u16, 10, 16);
weight_fn!(weight_h264_pixels8_10_c, u16, 10, 8);
weight_fn!(weight_h264_pixels4_10_c, u16, 10, 4);
weight_fn!(weight_h264_pixels2_10_c, u16, 10, 2);
biweight_fn!(biweight_h264_pixels16_10_c, u16, 10, 16);
biweight_fn!(biweight_h264_pixels8_10_c, u16, 10, 8);
biweight_fn!(biweight_h264_pixels4_10_c, u16, 10, 4);
biweight_fn!(biweight_h264_pixels2_10_c, u16, 10, 2);

lf_luma_helper!(h264_loop_filter_luma_10_c, u16, 10);
wrap_v!(h264_v_loop_filter_luma_10_c, h264_loop_filter_luma_10_c, u16, 4);
wrap_h!(h264_h_loop_filter_luma_10_c, h264_loop_filter_luma_10_c, u16, 4);
wrap_h!(h264_h_loop_filter_luma_mbaff_10_c, h264_loop_filter_luma_10_c, u16, 2);
lf_luma_intra_helper!(h264_loop_filter_luma_intra_10_c, u16, 10);
wrap_vi!(h264_v_loop_filter_luma_intra_10_c, h264_loop_filter_luma_intra_10_c, u16, 4);
wrap_hi!(h264_h_loop_filter_luma_intra_10_c, h264_loop_filter_luma_intra_10_c, u16, 4);
wrap_hi!(h264_h_loop_filter_luma_mbaff_intra_10_c, h264_loop_filter_luma_intra_10_c, u16, 2);
lf_chroma_helper!(h264_loop_filter_chroma_10_c, u16, 10);
wrap_v!(h264_v_loop_filter_chroma_10_c, h264_loop_filter_chroma_10_c, u16, 2);
wrap_h!(h264_h_loop_filter_chroma_10_c, h264_loop_filter_chroma_10_c, u16, 2);
wrap_h!(h264_h_loop_filter_chroma_mbaff_10_c, h264_loop_filter_chroma_10_c, u16, 1);
wrap_h!(h264_h_loop_filter_chroma422_10_c, h264_loop_filter_chroma_10_c, u16, 4);
wrap_h!(h264_h_loop_filter_chroma422_mbaff_10_c, h264_loop_filter_chroma_10_c, u16, 2);
lf_chroma_intra_helper!(h264_loop_filter_chroma_intra_10_c, u16, 10);
wrap_vi!(h264_v_loop_filter_chroma_intra_10_c, h264_loop_filter_chroma_intra_10_c, u16, 2);
wrap_hi!(h264_h_loop_filter_chroma_intra_10_c, h264_loop_filter_chroma_intra_10_c, u16, 2);
wrap_hi!(h264_h_loop_filter_chroma_mbaff_intra_10_c, h264_loop_filter_chroma_intra_10_c, u16, 1);
wrap_hi!(h264_h_loop_filter_chroma422_intra_10_c, h264_loop_filter_chroma_intra_10_c, u16, 4);
wrap_hi!(h264_h_loop_filter_chroma422_mbaff_intra_10_c, h264_loop_filter_chroma_intra_10_c, u16, 2);

// ---------------------------------------------------------------------------
// Instantiation: BIT_DEPTH 12 (pixel = u16)
// ---------------------------------------------------------------------------

weight_fn!(weight_h264_pixels16_12_c, u16, 12, 16);
weight_fn!(weight_h264_pixels8_12_c, u16, 12, 8);
weight_fn!(weight_h264_pixels4_12_c, u16, 12, 4);
weight_fn!(weight_h264_pixels2_12_c, u16, 12, 2);
biweight_fn!(biweight_h264_pixels16_12_c, u16, 12, 16);
biweight_fn!(biweight_h264_pixels8_12_c, u16, 12, 8);
biweight_fn!(biweight_h264_pixels4_12_c, u16, 12, 4);
biweight_fn!(biweight_h264_pixels2_12_c, u16, 12, 2);

lf_luma_helper!(h264_loop_filter_luma_12_c, u16, 12);
wrap_v!(h264_v_loop_filter_luma_12_c, h264_loop_filter_luma_12_c, u16, 4);
wrap_h!(h264_h_loop_filter_luma_12_c, h264_loop_filter_luma_12_c, u16, 4);
wrap_h!(h264_h_loop_filter_luma_mbaff_12_c, h264_loop_filter_luma_12_c, u16, 2);
lf_luma_intra_helper!(h264_loop_filter_luma_intra_12_c, u16, 12);
wrap_vi!(h264_v_loop_filter_luma_intra_12_c, h264_loop_filter_luma_intra_12_c, u16, 4);
wrap_hi!(h264_h_loop_filter_luma_intra_12_c, h264_loop_filter_luma_intra_12_c, u16, 4);
wrap_hi!(h264_h_loop_filter_luma_mbaff_intra_12_c, h264_loop_filter_luma_intra_12_c, u16, 2);
lf_chroma_helper!(h264_loop_filter_chroma_12_c, u16, 12);
wrap_v!(h264_v_loop_filter_chroma_12_c, h264_loop_filter_chroma_12_c, u16, 2);
wrap_h!(h264_h_loop_filter_chroma_12_c, h264_loop_filter_chroma_12_c, u16, 2);
wrap_h!(h264_h_loop_filter_chroma_mbaff_12_c, h264_loop_filter_chroma_12_c, u16, 1);
wrap_h!(h264_h_loop_filter_chroma422_12_c, h264_loop_filter_chroma_12_c, u16, 4);
wrap_h!(h264_h_loop_filter_chroma422_mbaff_12_c, h264_loop_filter_chroma_12_c, u16, 2);
lf_chroma_intra_helper!(h264_loop_filter_chroma_intra_12_c, u16, 12);
wrap_vi!(h264_v_loop_filter_chroma_intra_12_c, h264_loop_filter_chroma_intra_12_c, u16, 2);
wrap_hi!(h264_h_loop_filter_chroma_intra_12_c, h264_loop_filter_chroma_intra_12_c, u16, 2);
wrap_hi!(h264_h_loop_filter_chroma_mbaff_intra_12_c, h264_loop_filter_chroma_intra_12_c, u16, 1);
wrap_hi!(h264_h_loop_filter_chroma422_intra_12_c, h264_loop_filter_chroma_intra_12_c, u16, 4);
wrap_hi!(h264_h_loop_filter_chroma422_mbaff_intra_12_c, h264_loop_filter_chroma_intra_12_c, u16, 2);

// ---------------------------------------------------------------------------
// Instantiation: BIT_DEPTH 14 (pixel = u16)
// ---------------------------------------------------------------------------

weight_fn!(weight_h264_pixels16_14_c, u16, 14, 16);
weight_fn!(weight_h264_pixels8_14_c, u16, 14, 8);
weight_fn!(weight_h264_pixels4_14_c, u16, 14, 4);
weight_fn!(weight_h264_pixels2_14_c, u16, 14, 2);
biweight_fn!(biweight_h264_pixels16_14_c, u16, 14, 16);
biweight_fn!(biweight_h264_pixels8_14_c, u16, 14, 8);
biweight_fn!(biweight_h264_pixels4_14_c, u16, 14, 4);
biweight_fn!(biweight_h264_pixels2_14_c, u16, 14, 2);

lf_luma_helper!(h264_loop_filter_luma_14_c, u16, 14);
wrap_v!(h264_v_loop_filter_luma_14_c, h264_loop_filter_luma_14_c, u16, 4);
wrap_h!(h264_h_loop_filter_luma_14_c, h264_loop_filter_luma_14_c, u16, 4);
wrap_h!(h264_h_loop_filter_luma_mbaff_14_c, h264_loop_filter_luma_14_c, u16, 2);
lf_luma_intra_helper!(h264_loop_filter_luma_intra_14_c, u16, 14);
wrap_vi!(h264_v_loop_filter_luma_intra_14_c, h264_loop_filter_luma_intra_14_c, u16, 4);
wrap_hi!(h264_h_loop_filter_luma_intra_14_c, h264_loop_filter_luma_intra_14_c, u16, 4);
wrap_hi!(h264_h_loop_filter_luma_mbaff_intra_14_c, h264_loop_filter_luma_intra_14_c, u16, 2);
lf_chroma_helper!(h264_loop_filter_chroma_14_c, u16, 14);
wrap_v!(h264_v_loop_filter_chroma_14_c, h264_loop_filter_chroma_14_c, u16, 2);
wrap_h!(h264_h_loop_filter_chroma_14_c, h264_loop_filter_chroma_14_c, u16, 2);
wrap_h!(h264_h_loop_filter_chroma_mbaff_14_c, h264_loop_filter_chroma_14_c, u16, 1);
wrap_h!(h264_h_loop_filter_chroma422_14_c, h264_loop_filter_chroma_14_c, u16, 4);
wrap_h!(h264_h_loop_filter_chroma422_mbaff_14_c, h264_loop_filter_chroma_14_c, u16, 2);
lf_chroma_intra_helper!(h264_loop_filter_chroma_intra_14_c, u16, 14);
wrap_vi!(h264_v_loop_filter_chroma_intra_14_c, h264_loop_filter_chroma_intra_14_c, u16, 2);
wrap_hi!(h264_h_loop_filter_chroma_intra_14_c, h264_loop_filter_chroma_intra_14_c, u16, 2);
wrap_hi!(h264_h_loop_filter_chroma_mbaff_intra_14_c, h264_loop_filter_chroma_intra_14_c, u16, 1);
wrap_hi!(h264_h_loop_filter_chroma422_intra_14_c, h264_loop_filter_chroma_intra_14_c, u16, 4);
wrap_hi!(h264_h_loop_filter_chroma422_mbaff_intra_14_c, h264_loop_filter_chroma_intra_14_c, u16, 2);

#[cfg(test)]
mod tests {
    use super::*;

    /// Filter plane size used by the step-edge tests (matches the C harness).
    const PLANE: usize = 64;

    /// Known answers for the weight kernels (hand-computed, cross-checked
    /// against the gcc-compiled C oracle).
    #[test]
    fn weight_known_answers() {
        // 8-bit: offset = (0<<3) + (1<<2) = 4; v = (128*16+4)>>3 = 256 -> 255.
        let mut b = [128u8; 64];
        weight_h264_pixels16_8_c(&mut b, 16, 4, 3, 16, 0);
        assert_eq!(b, [255u8; 64]);
        // 10-bit: offset = 4; v = (512*16+4)>>3 = 1024 -> 1023.
        let mut b = [512u16; 64];
        weight_h264_pixels16_10_c(&mut b, 32, 4, 3, 16, 0);
        assert_eq!(b, [1023u16; 64]);
        // 14-bit: offset = (0<<8) + 4 = 4; v = (8192*16+4)>>3 = 16384 -> 16383.
        let mut b = [8192u16; 64];
        weight_h264_pixels16_14_c(&mut b, 32, 4, 3, 16, 0);
        assert_eq!(b, [16383u16; 64]);
        // log2_denom 0: no rounding; v = 128*16 = 2048 -> 255.
        let mut b = [128u8; 64];
        weight_h264_pixels16_8_c(&mut b, 16, 4, 0, 16, 0);
        assert_eq!(b, [255u8; 64]);
        // weight 0: v = offset>>3 = 0.
        let mut b = [128u8; 64];
        weight_h264_pixels16_8_c(&mut b, 16, 4, 3, 0, 0);
        assert_eq!(b, [0u8; 64]);
        // negative weight: v = (128*(-1)+4)>>3 = -124>>3 = -16 -> 0.
        let mut b = [128u8; 64];
        weight_h264_pixels16_8_c(&mut b, 16, 4, 3, -1, 0);
        assert_eq!(b, [0u8; 64]);
        // W=2 kernel: only the first 2 columns of each row are touched.
        let mut b = [7u8; 64];
        weight_h264_pixels2_8_c(&mut b, 16, 4, 3, 0, 0);
        let mut want = [7u8; 64];
        for y in 0..4 {
            want[y * 16] = 0;
            want[y * 16 + 1] = 0;
        }
        assert_eq!(b, want);
    }

    /// Known answers for the biweight kernel.
    #[test]
    fn biweight_known_answers() {
        // dst 128, src 64, log2_denom 3: offset = ((0+1)|1)<<3 = 8;
        // v = (64*16 + 128*16 + 8)>>4 = 3080>>4 = 192.
        let mut dst = [128u8; 64];
        let src = [64u8; 64];
        biweight_h264_pixels16_8_c(&mut dst, &src, 16, 4, 3, 16, 16, 0);
        assert_eq!(dst, [192u8; 64]);
        // 10-bit: offset = ((0<<2 + 1)|1)<<3 = 8; v = (512*16+512*16+8)>>4
        // = 16392>>4 = 1024 -> 1023.
        let mut dst = [512u16; 64];
        let src = [512u16; 64];
        biweight_h264_pixels16_10_c(&mut dst, &src, 32, 4, 3, 16, 16, 0);
        assert_eq!(dst, [1023u16; 64]);
        // weightd 0: v = (src*weights + offset)>>(ld+1) = (64*16+8)>>4 = 64.
        let mut dst = [128u8; 64];
        let src = [64u8; 64];
        biweight_h264_pixels16_8_c(&mut dst, &src, 16, 4, 3, 0, 16, 0);
        assert_eq!(dst, [64u8; 64]);
    }

    /// Flat-plane known answers for the loop filters (the filter fires but
    /// every delta is zero, so the plane is unchanged).
    #[test]
    fn loop_filter_flat_known_answers() {
        let tc0 = [4i8, 4, 4, 4];
        let mut p = [100u8; 4096];
        h264_v_loop_filter_luma_8_c(&mut p, 1040, 64, 10, 5, &tc0);
        assert_eq!(p, [100u8; 4096], "luma v");
        let mut p = [100u8; 4096];
        h264_h_loop_filter_luma_8_c(&mut p, 1040, 64, 10, 5, &tc0);
        assert_eq!(p, [100u8; 4096], "luma h");
        let mut p = [100u8; 4096];
        h264_h_loop_filter_luma_mbaff_8_c(&mut p, 1040, 64, 10, 5, &tc0);
        assert_eq!(p, [100u8; 4096], "luma mbaff");
        let mut p = [100u8; 4096];
        h264_v_loop_filter_luma_intra_8_c(&mut p, 1040, 64, 10, 5);
        assert_eq!(p, [100u8; 4096], "luma intra");
        let tc0 = [1i8, 2, 3, 4];
        let mut p = [100u8; 4096];
        h264_v_loop_filter_chroma_8_c(&mut p, 1040, 64, 10, 5, &tc0);
        assert_eq!(p, [100u8; 4096], "chroma v");
        let mut p = [100u8; 4096];
        h264_h_loop_filter_chroma_intra_8_c(&mut p, 1040, 64, 10, 5);
        assert_eq!(p, [100u8; 4096], "chroma intra");
        // 10-bit flat: same, with the depth-scaled alpha/beta/tc.
        let tc0 = [4i8, 4, 4, 4];
        let mut p = [100u16; 4096];
        h264_v_loop_filter_luma_10_c(&mut p, 1040, 128, 10, 5, &tc0);
        assert_eq!(p, [100u16; 4096], "luma v 10");
    }

    /// A step edge exercises the actual filter math: p-side 100, q-side
    /// 110, alpha 11, beta 5, tc0 {4,4,4,4}.  Hand-computed (and
    /// cross-checked against the C oracle):
    ///   p1' = 102, p0' = 104, q0' = 106, q1' = 107 on columns 16..=31.
    #[test]
    fn loop_filter_step_edge() {
        let mut p = [0u8; 4096];
        for r in 0..PLANE {
            for c in 0..PLANE {
                p[r * PLANE + c] = if r < 16 { 100 } else { 110 };
            }
        }
        let tc0 = [4i8, 4, 4, 4];
        h264_v_loop_filter_luma_8_c(&mut p, 1040, 64, 11, 5, &tc0);
        for r in 0..PLANE {
            for c in 0..PLANE {
                let want = match (r, (16..32).contains(&c)) {
                    (14, true) => 102,
                    (15, true) => 104,
                    (16, true) => 106,
                    (17, true) => 107,
                    _ => if r < 16 { 100 } else { 110 },
                };
                assert_eq!(p[r * PLANE + c], want, "pixel ({r},{c})");
            }
        }
    }

    /// The intra weak branch on a step edge (alpha 11, beta 5):
    /// |p0-q0| = 10 < (11>>2)+2 = 4 is false, so the weak branch runs:
    /// p0' = (2*100+100+110+2)>>2 = 412>>2 = 103, q0' = (2*110+110+100+2)>>2
    /// = 432>>2 = 108 on columns 16..=31.
    #[test]
    fn loop_filter_intra_step_edge() {
        let mut p = [0u8; 4096];
        for r in 0..PLANE {
            for c in 0..PLANE {
                p[r * PLANE + c] = if r < 16 { 100 } else { 110 };
            }
        }
        h264_v_loop_filter_luma_intra_8_c(&mut p, 1040, 64, 11, 5);
        for r in 0..PLANE {
            for c in 0..PLANE {
                let want = match (r, (16..32).contains(&c)) {
                    (15, true) => 103,
                    (16, true) => 108,
                    _ => if r < 16 { 100 } else { 110 },
                };
                assert_eq!(p[r * PLANE + c], want, "pixel ({r},{c})");
            }
        }
    }

    /// Edge cases: zero/negative sizes, the tc0/tc skip paths, alpha=0, and
    /// the panic behaviour that replaces C's undefined behaviour.
    #[test]
    fn edge_cases() {
        // height <= 0: no writes.
        let mut b = [0x80u8; 64];
        let before = b;
        weight_h264_pixels16_8_c(&mut b, 16, 0, 3, 16, 0);
        assert_eq!(b, before);
        weight_h264_pixels16_8_c(&mut b, 16, -5, 3, 16, 0);
        assert_eq!(b, before);
        let mut b = [0x0808u16; 64];
        let before = b;
        weight_h264_pixels16_10_c(&mut b, 32, -1, 3, 16, 0);
        assert_eq!(b, before);

        // tc0 < 0: luma skips every column.
        let mut p = [0x80u8; 4096];
        let before = p;
        let tc0 = [-1i8; 4];
        h264_v_loop_filter_luma_8_c(&mut p, 1040, 64, 10, 5, &tc0);
        assert_eq!(p, before);
        // tc0 = 0: chroma tc = 0 -> skip; tc0 = -1: chroma tc = -1 -> skip.
        let tc0 = [0i8; 4];
        h264_v_loop_filter_chroma_8_c(&mut p, 1040, 64, 10, 5, &tc0);
        assert_eq!(p, before);
        let tc0 = [-1i8; 4];
        h264_v_loop_filter_chroma_8_c(&mut p, 1040, 64, 10, 5, &tc0);
        assert_eq!(p, before);
        // alpha = 0: no filter fires.
        let tc0 = [4i8; 4];
        h264_v_loop_filter_luma_8_c(&mut p, 1040, 64, 0, 5, &tc0);
        assert_eq!(p, before);
        h264_h_loop_filter_luma_intra_8_c(&mut p, 1040, 64, 0, 5);
        assert_eq!(p, before);

        // Negative stride / short buffers / bad pix_off must panic.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut b = [0u8; 64];
            weight_h264_pixels16_8_c(&mut b, -16, 1, 3, 16, 0);
        }));
        assert!(r.is_err(), "negative weight stride must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut p = [0u8; 4096];
            let tc0 = [1i8; 4];
            h264_v_loop_filter_luma_8_c(&mut p, 4090, 64, 10, 5, &tc0);
        }));
        assert!(r.is_err(), "pix_off too close to the end must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut b = [0u8; 4];
            weight_h264_pixels16_8_c(&mut b, 16, 4, 3, 16, 0);
        }));
        assert!(r.is_err(), "short weight block must panic");
    }

    /// Every one of the 120 instantiations is callable (smoke test).
    #[test]
    fn all_instantiations_callable() {
        let tc0 = [1i8; 4];
        let mut b8 = [0u8; 64];
        let mut b16 = [0u16; 64];
        let src8 = [0u8; 64];
        let src16 = [0u16; 64];
        let mut p8 = [0u8; 4096];
        let mut p16 = [0u16; 4096];
        weight_h264_pixels16_8_c(&mut b8, 16, 1, 0, 1, 0);
        weight_h264_pixels8_8_c(&mut b8, 16, 1, 0, 1, 0);
        weight_h264_pixels4_8_c(&mut b8, 16, 1, 0, 1, 0);
        weight_h264_pixels2_8_c(&mut b8, 16, 1, 0, 1, 0);
        biweight_h264_pixels16_8_c(&mut b8, &src8, 16, 1, 0, 1, 1, 0);
        biweight_h264_pixels8_8_c(&mut b8, &src8, 16, 1, 0, 1, 1, 0);
        biweight_h264_pixels4_8_c(&mut b8, &src8, 16, 1, 0, 1, 1, 0);
        biweight_h264_pixels2_8_c(&mut b8, &src8, 16, 1, 0, 1, 1, 0);
        weight_h264_pixels16_9_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels8_9_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels4_9_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels2_9_c(&mut b16, 32, 1, 0, 1, 0);
        biweight_h264_pixels16_9_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels8_9_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels4_9_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels2_9_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        weight_h264_pixels16_10_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels8_10_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels4_10_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels2_10_c(&mut b16, 32, 1, 0, 1, 0);
        biweight_h264_pixels16_10_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels8_10_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels4_10_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels2_10_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        weight_h264_pixels16_12_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels8_12_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels4_12_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels2_12_c(&mut b16, 32, 1, 0, 1, 0);
        biweight_h264_pixels16_12_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels8_12_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels4_12_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels2_12_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        weight_h264_pixels16_14_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels8_14_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels4_14_c(&mut b16, 32, 1, 0, 1, 0);
        weight_h264_pixels2_14_c(&mut b16, 32, 1, 0, 1, 0);
        biweight_h264_pixels16_14_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels8_14_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels4_14_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);
        biweight_h264_pixels2_14_c(&mut b16, &src16, 32, 1, 0, 1, 1, 0);

        h264_loop_filter_luma_8_c(&mut p8, 1040, 1, 64, 1, 10, 5, &tc0);
        h264_v_loop_filter_luma_8_c(&mut p8, 1040, 64, 10, 5, &tc0);
        h264_h_loop_filter_luma_8_c(&mut p8, 1040, 64, 10, 5, &tc0);
        h264_h_loop_filter_luma_mbaff_8_c(&mut p8, 1040, 64, 10, 5, &tc0);
        h264_loop_filter_luma_intra_8_c(&mut p8, 1040, 1, 64, 1, 10, 5);
        h264_v_loop_filter_luma_intra_8_c(&mut p8, 1040, 64, 10, 5);
        h264_h_loop_filter_luma_intra_8_c(&mut p8, 1040, 64, 10, 5);
        h264_h_loop_filter_luma_mbaff_intra_8_c(&mut p8, 1040, 64, 10, 5);
        h264_loop_filter_chroma_8_c(&mut p8, 1040, 1, 64, 1, 10, 5, &tc0);
        h264_v_loop_filter_chroma_8_c(&mut p8, 1040, 64, 10, 5, &tc0);
        h264_h_loop_filter_chroma_8_c(&mut p8, 1040, 64, 10, 5, &tc0);
        h264_h_loop_filter_chroma_mbaff_8_c(&mut p8, 1040, 64, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_8_c(&mut p8, 1040, 64, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_mbaff_8_c(&mut p8, 1040, 64, 10, 5, &tc0);
        h264_loop_filter_chroma_intra_8_c(&mut p8, 1040, 1, 64, 1, 10, 5);
        h264_v_loop_filter_chroma_intra_8_c(&mut p8, 1040, 64, 10, 5);
        h264_h_loop_filter_chroma_intra_8_c(&mut p8, 1040, 64, 10, 5);
        h264_h_loop_filter_chroma_mbaff_intra_8_c(&mut p8, 1040, 64, 10, 5);
        h264_h_loop_filter_chroma422_intra_8_c(&mut p8, 1040, 64, 10, 5);
        h264_h_loop_filter_chroma422_mbaff_intra_8_c(&mut p8, 1040, 64, 10, 5);

        h264_loop_filter_luma_9_c(&mut p16, 1040, 2, 128, 1, 10, 5, &tc0);
        h264_v_loop_filter_luma_9_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_luma_9_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_luma_mbaff_9_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_loop_filter_luma_intra_9_c(&mut p16, 1040, 2, 128, 1, 10, 5);
        h264_v_loop_filter_luma_intra_9_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_luma_intra_9_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_luma_mbaff_intra_9_c(&mut p16, 1040, 128, 10, 5);
        h264_loop_filter_chroma_9_c(&mut p16, 1040, 2, 128, 1, 10, 5, &tc0);
        h264_v_loop_filter_chroma_9_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma_9_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma_mbaff_9_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_9_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_mbaff_9_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_loop_filter_chroma_intra_9_c(&mut p16, 1040, 2, 128, 1, 10, 5);
        h264_v_loop_filter_chroma_intra_9_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma_intra_9_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma_mbaff_intra_9_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma422_intra_9_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma422_mbaff_intra_9_c(&mut p16, 1040, 128, 10, 5);

        h264_loop_filter_luma_10_c(&mut p16, 1040, 2, 128, 1, 10, 5, &tc0);
        h264_v_loop_filter_luma_10_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_luma_10_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_luma_mbaff_10_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_loop_filter_luma_intra_10_c(&mut p16, 1040, 2, 128, 1, 10, 5);
        h264_v_loop_filter_luma_intra_10_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_luma_intra_10_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_luma_mbaff_intra_10_c(&mut p16, 1040, 128, 10, 5);
        h264_loop_filter_chroma_10_c(&mut p16, 1040, 2, 128, 1, 10, 5, &tc0);
        h264_v_loop_filter_chroma_10_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma_10_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma_mbaff_10_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_10_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_mbaff_10_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_loop_filter_chroma_intra_10_c(&mut p16, 1040, 2, 128, 1, 10, 5);
        h264_v_loop_filter_chroma_intra_10_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma_intra_10_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma_mbaff_intra_10_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma422_intra_10_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma422_mbaff_intra_10_c(&mut p16, 1040, 128, 10, 5);

        h264_loop_filter_luma_12_c(&mut p16, 1040, 2, 128, 1, 10, 5, &tc0);
        h264_v_loop_filter_luma_12_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_luma_12_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_luma_mbaff_12_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_loop_filter_luma_intra_12_c(&mut p16, 1040, 2, 128, 1, 10, 5);
        h264_v_loop_filter_luma_intra_12_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_luma_intra_12_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_luma_mbaff_intra_12_c(&mut p16, 1040, 128, 10, 5);
        h264_loop_filter_chroma_12_c(&mut p16, 1040, 2, 128, 1, 10, 5, &tc0);
        h264_v_loop_filter_chroma_12_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma_12_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma_mbaff_12_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_12_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_mbaff_12_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_loop_filter_chroma_intra_12_c(&mut p16, 1040, 2, 128, 1, 10, 5);
        h264_v_loop_filter_chroma_intra_12_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma_intra_12_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma_mbaff_intra_12_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma422_intra_12_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma422_mbaff_intra_12_c(&mut p16, 1040, 128, 10, 5);

        h264_loop_filter_luma_14_c(&mut p16, 1040, 2, 128, 1, 10, 5, &tc0);
        h264_v_loop_filter_luma_14_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_luma_14_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_luma_mbaff_14_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_loop_filter_luma_intra_14_c(&mut p16, 1040, 2, 128, 1, 10, 5);
        h264_v_loop_filter_luma_intra_14_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_luma_intra_14_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_luma_mbaff_intra_14_c(&mut p16, 1040, 128, 10, 5);
        h264_loop_filter_chroma_14_c(&mut p16, 1040, 2, 128, 1, 10, 5, &tc0);
        h264_v_loop_filter_chroma_14_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma_14_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma_mbaff_14_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_14_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_h_loop_filter_chroma422_mbaff_14_c(&mut p16, 1040, 128, 10, 5, &tc0);
        h264_loop_filter_chroma_intra_14_c(&mut p16, 1040, 2, 128, 1, 10, 5);
        h264_v_loop_filter_chroma_intra_14_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma_intra_14_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma_mbaff_intra_14_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma422_intra_14_c(&mut p16, 1040, 128, 10, 5);
        h264_h_loop_filter_chroma422_mbaff_intra_14_c(&mut p16, 1040, 128, 10, 5);
    }
}
