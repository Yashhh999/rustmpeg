//! H.264/AVC DSP - literal port of `libavcodec/h264dsp.c`
//! (FFmpeg release/9.1) and every template it instantiates:
//!
//! * `libavcodec/h264dsp_template.c` - `weight_h264_pixels{16,8,4,2}`,
//!   `biweight_h264_pixels{16,8,4,2}` and the whole deblocking family
//!   (`h264_loop_filter_{luma,chroma}` + `_intra` + `_mbaff` + `_422`
//!   variants), instantiated for `BIT_DEPTH` 8, 9, 10, 12 and 14.
//! * `libavcodec/h264addpx_template.c` - `ff_h264_add_pixels{4,8}` for
//!   `PIXELSIZE` 8 (bit depth 8) and 16 (bit depths 9..16).
//! * `libavcodec/h264idct.c` + `libavcodec/h264idct_template.c` - the
//!   `ff_h264_idct*` family (4x4 / 8x8, `dc_add`, the `add16` /
//!   `add16intra` / `add8_add4` / `add8` / `add8_422` block drivers) and the
//!   luma / chroma DC dequant+IDCT helpers, instantiated for `BIT_DEPTH`
//!   8, 9, 10, 12, 14 (IDCT) and `PIXELSIZE` 8 / 16 (dequant).  These are
//!   the functions `ff_h264dsp_init` wires into `H264DSPContext`; a parallel
//!   typed-block port lives in `rustmpeg_codec_core::h264idct` (note: that
//!   port's `idct_add8_422` second pass uses the wrong block indices — see
//!   the trap below; this module is the corrected, oracle-verified one).
//! * `libavcodec/startcode.c` - `ff_startcode_find_candidate_c`, reused
//!   verbatim from [`crate::startcode`] (the same C function
//!   `ff_h264dsp_init` assigns to `startcode_find_candidate`).
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *` pixel pointers and a `ptrdiff_t stride` **in
//! bytes**, and `int16_t *` coefficient blocks that the >8-bit instantiations
//! reinterpret as `int32_t *` (C type punning).  Rust has no pointer
//! arithmetic, so:
//!
//! * Every pixel buffer is a `&mut [u8]` / `&[u8]` of raw bytes and every
//!   stride is a **byte** stride, exactly like the C signature.  For
//!   `BIT_DEPTH > 8` a pixel is a native-endian `u16` inside the byte buffer
//!   (the same convention as `rustmpeg_codec_core::h264idct`).
//! * Every coefficient block is a `&mut [u8]` of raw bytes holding
//!   native-endian `i16` (8-bit) or `i32` (>8-bit) coefficients.
//! * The deblocking kernels read *before* their `q0` pixel, so they take the
//!   whole padded buffer plus `pix_base`, the **pixel index** of `q0`
//!   (C's `uint8_t *pix` pointer).  All other kernels start at pixel /
//!   coefficient 0 of the slice they are given.
//! * `tc0` is `&[i8; 4]`, `block_offset` is `&[i32]` (byte offsets, as in
//!   C), `nnzc` is `&[u8]`.
//!
//! All integer math is the exact two's-complement wrapping of the C
//! reference (`wrapping_*`), compiled with `-fwrapv`.  `SUINT` is `unsigned`
//! (production builds), so every IDCT butterfly intermediate is a wrapping
//! 32-bit value and the store into `dctcoef` truncates to `i16` / reinterprets
//! `i32`.
//!
//! # Documented limits
//!
//! * C paths only; the architecture SIMD overrides (`ff_h264dsp_init_x86` /
//!   `_aarch64` / ...) are not ported (they belong to `rustmpeg-simd`).  The
//!   scalar C reference is bit-exact with them for all valid inputs.
//! * `loop_filter_strength` is `NULL` in the C context (SIMD only; the C
//!   version is inlined in `h264_loopfilter.c`), so the field is `None`.
//! * Negative strides are not representable (a Rust slice starts at row 0);
//!   the C caller always passes non-negative strides for these kernels.
//! * C does not bounds-check; Rust panics if a buffer is too short or an
//!   index is negative.  Valid inputs (the decoder's padded planes) never
//!   hit that.
//! * `ff_h264dsp_init` reproduces `av_assert0(bit_depth <= 8)` in the
//!   `default` switch arm: bit depths other than 8/9/10/12/14 panic.
//! * `log2_denom` is assumed `0..=7` (the H.264 spec bound); larger values
//!   are UB in C and wrap in Rust.
//!
//! # Traps
//!
//! * **`ff_h264_idct_add8_422` second pass**: the loop is
//!   `for (i = j*16+4; i < j*16+8; i++)` (blocks 20..23 / 36..39), **not**
//!   `j*16 .. j*16+4`.  It reads `nnzc[scan8[i+4]]`, writes
//!   `block_offset[i+4]`, but reuses `block + i*16` and the `block[i*16]` DC
//!   test.  It therefore touches coefficients up to `39*16+15 = 639`.
//!   (This is the one place where a naive reading of the template goes wrong;
//!   the fixtures here were generated from the verbatim compiled C.  The
//!   `rustmpeg_codec_core::h264idct` port has the naive/wrong indices.)
//! * The deblocking **intra** kernels assign the raw filter result to
//!   `pixel` (truncation to `u8` / `u16`), they do **not** clip.  The
//!   non-intra luma kernel clips `p0'`/`q0'` with `av_clip_pixel` but writes
//!   `p1'`/`q1'` with a *raw* assignment (truncation); the non-intra chroma
//!   kernel clips `p0'`/`q0'`.  All reproduced.
//! * The chroma non-intra filter computes
//!   `tc = ((tc0[i] - 1U) << (BIT_DEPTH-8)) + 1` in *unsigned* arithmetic,
//!   so `tc0[i] <= 0` skips the 4-lane group; the luma filter only skips
//!   `tc0[i] < 0`.
//! * `weight_h264_pixels`: `offset = (unsigned)offset << (log2_denom +
//!   BIT_DEPTH-8)` then `+= 1 << (log2_denom-1)`; `biweight`:
//!   `offset = ((unsigned)offset << (BIT_DEPTH-8) + 1 | 1) << log2_denom`
//!   (the `+1|1` forces odd).  Both reproduced with wrapping shifts.
//! * `ff_h264_idct_add16` / `idct8_add4` use the `nnz == 1 && block[i*16]`
//!   DC shortcut; `idct_add16intra` / `idct_add8` use the
//!   `nnz != 0`-else-`block[i*16]` shortcut.  The drivers zero the
//!   coefficients they transform (via the primitive kernels).
//! * `ff_h264_add_pixels{4,8}` do a *wrapping* `dst += (unsigned)src` (no
//!   clipping) and then `memset` the source block to zero.
//! * `ff_startcode_find_candidate_c` relies on `AV_INPUT_BUFFER_PADDING_SIZE`
//!   readable bytes past `size`; the reused [`crate::startcode`] port models
//!   that by reading missing bytes as zero, so any slice length works.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::missing_panics_doc,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::unnecessary_cast,
    clippy::unreadable_literal,
    clippy::excessive_precision
)]

use rustmpeg_util::char::{av_clip, ff_abs};

pub use crate::startcode::ff_startcode_find_candidate_c;

/// `scan8[16*3+3]` (`libavcodec/h264_parse.h`).
pub const SCAN8: [u8; 16 * 3 + 3] = [
    4 + 1 * 8, 5 + 1 * 8, 4 + 2 * 8, 5 + 2 * 8,
    6 + 1 * 8, 7 + 1 * 8, 6 + 2 * 8, 7 + 2 * 8,
    4 + 3 * 8, 5 + 3 * 8, 4 + 4 * 8, 5 + 4 * 8,
    6 + 3 * 8, 7 + 3 * 8, 6 + 4 * 8, 7 + 4 * 8,
    4 + 6 * 8, 5 + 6 * 8, 4 + 7 * 8, 5 + 7 * 8,
    6 + 6 * 8, 7 + 6 * 8, 6 + 7 * 8, 7 + 7 * 8,
    4 + 8 * 8, 5 + 8 * 8, 4 + 9 * 8, 5 + 9 * 8,
    6 + 8 * 8, 7 + 8 * 8, 6 + 9 * 8, 7 + 9 * 8,
    4 + 11 * 8, 5 + 11 * 8, 4 + 12 * 8, 5 + 12 * 8,
    6 + 11 * 8, 7 + 11 * 8, 6 + 12 * 8, 7 + 12 * 8,
    4 + 13 * 8, 5 + 13 * 8, 4 + 14 * 8, 5 + 14 * 8,
    6 + 13 * 8, 7 + 13 * 8, 6 + 14 * 8, 7 + 14 * 8,
    0 + 0 * 8, 0 + 5 * 8, 0 + 10 * 8,
];

// ============================================================================
// helpers
// ============================================================================

/// `av_clip_uint8_c` (`libavutil/common.h`).
#[inline]
fn av_clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clip_uintp2_c(a, p)` (`libavutil/common.h`).
#[inline]
fn av_clip_uintp2(a: i32, p: u32) -> u32 {
    let mask = (1u32 << p) - 1;
    if (a as u32) & !mask != 0 {
        (((!a) >> 31) as u32) & mask
    } else {
        a as u32
    }
}

/// `av_clip_pixel(a)` for the active bit depth.
#[inline]
fn clip_pixel<const BD: u32>(a: i32) -> i32 {
    if BD == 8 {
        av_clip_uint8(a) as i32
    } else {
        av_clip_uintp2(a, BD) as i32
    }
}

/// Read pixel `pix` (pixel index) from a byte buffer.
#[inline(always)]
fn px_rd<const BD: u32>(b: &[u8], pix: isize) -> i32 {
    if BD == 8 {
        b[pix as usize] as i32
    } else {
        let j = pix as usize * 2;
        u16::from_ne_bytes([b[j], b[j + 1]]) as i32
    }
}

/// Write pixel `pix` with `av_clip_pixel` (the non-intra filter / IDCT path).
#[inline(always)]
fn px_wr_clip<const BD: u32>(b: &mut [u8], pix: isize, v: i32) {
    let v = clip_pixel::<BD>(v);
    if BD == 8 {
        b[pix as usize] = v as u8;
    } else {
        let j = pix as usize * 2;
        b[j..j + 2].copy_from_slice(&(v as u16).to_ne_bytes());
    }
}

/// Write pixel `pix` with a plain C assignment (truncation, no clipping) -
/// the intra-filter path.
#[inline(always)]
fn px_wr_trunc<const BD: u32>(b: &mut [u8], pix: isize, v: i32) {
    if BD == 8 {
        b[pix as usize] = v as u8;
    } else {
        let j = pix as usize * 2;
        b[j..j + 2].copy_from_slice(&(v as u16).to_ne_bytes());
    }
}

/// Read coefficient `i` (coefficient index) as the C `SUINT` / `(unsigned)`
/// value: sign-extend `i16` then reinterpret (8-bit) or raw `i32` bits.
#[inline(always)]
fn coef_rd<const BD: u32>(b: &[u8], i: usize) -> u32 {
    if BD == 8 {
        i16::from_ne_bytes([b[i * 2], b[i * 2 + 1]]) as i32 as u32
    } else {
        u32::from_ne_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
    }
}

/// Store coefficient `i`: truncate to `i16` (8-bit) or reinterpret `i32`.
#[inline(always)]
fn coef_wr<const BD: u32>(b: &mut [u8], i: usize, v: u32) {
    if BD == 8 {
        let x = v as u16;
        b[i * 2..i * 2 + 2].copy_from_slice(&x.to_ne_bytes());
    } else {
        b[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }
}

/// Bytes per coefficient (`sizeof(dctcoef)`).
#[inline(always)]
fn coef_size<const BD: u32>() -> usize {
    if BD == 8 { 2 } else { 4 }
}

/// `stride >>= sizeof(pixel) - 1`: byte stride -> pixel stride.
#[inline(always)]
fn pix_stride<const BD: u32>(stride: isize) -> isize {
    if BD == 8 { stride } else { stride >> 1 }
}

/// Assert a non-negative stride (C supports negative strides via pointer
/// arithmetic; a Rust slice cannot address memory before its start).
#[inline]
fn nonneg(stride: isize) -> isize {
    assert!(
        stride >= 0,
        "negative stride {stride} cannot be addressed by a Rust slice"
    );
    stride
}

// ============================================================================
// h264dsp_template.c - weighted prediction
// ============================================================================

/// `weight_h264_pixelsW` (generic over `BIT_DEPTH` and width `W`).
fn weight_impl<const BD: u32, const W: usize>(
    block: &mut [u8],
    stride: isize,
    height: i32,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    let stride = nonneg(stride);
    let ps = pix_stride::<BD>(stride);
    // offset = (unsigned)offset << (log2_denom + (BIT_DEPTH-8));
    // if (log2_denom) offset += 1 << (log2_denom-1);
    let mut offset =
        ((offset as u32).wrapping_shl((log2_denom + BD as i32 - 8) as u32)) as i32;
    if log2_denom != 0 {
        offset = offset.wrapping_add(1i32 << (log2_denom - 1));
    }
    let mut row = 0isize;
    for _ in 0..height {
        for x in 0..W {
            let i = row + x as isize;
            let v = (px_rd::<BD>(block, i) as i32)
                .wrapping_mul(weight)
                .wrapping_add(offset)
                .wrapping_shr(log2_denom as u32);
            px_wr_clip::<BD>(block, i, v);
        }
        row += ps;
    }
}

/// `biweight_h264_pixelsW` (generic over `BIT_DEPTH` and width `W`).
#[allow(clippy::too_many_arguments)]
fn biweight_impl<const BD: u32, const W: usize>(
    dst: &mut [u8],
    src: &[u8],
    stride: isize,
    height: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    let stride = nonneg(stride);
    let ps = pix_stride::<BD>(stride);
    // offset = (unsigned)offset << (BIT_DEPTH-8);
    // offset = (unsigned)((offset + 1) | 1) << log2_denom;
    let offset = ((offset as u32).wrapping_shl((BD as i32 - 8) as u32)) as i32;
    let offset = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl(log2_denom as u32) as i32;
    let mut row = 0isize;
    for _ in 0..height {
        for x in 0..W {
            let i = row + x as isize;
            let v = (px_rd::<BD>(src, i) as i32)
                .wrapping_mul(weights)
                .wrapping_add((px_rd::<BD>(dst, i) as i32).wrapping_mul(weightd))
                .wrapping_add(offset)
                .wrapping_shr((log2_denom + 1) as u32);
            px_wr_clip::<BD>(dst, i, v);
        }
        row += ps;
    }
}

// ============================================================================
// h264dsp_template.c - deblocking
// ============================================================================

/// `h264_loop_filter_luma` (generic over `BIT_DEPTH`).  `xstride` / `ystride`
/// are **pixel** strides; `pix_base` is the pixel index of `q0`.
#[allow(clippy::too_many_arguments)]
fn loop_filter_luma<const BD: u32>(
    buf: &mut [u8],
    pix_base: isize,
    xstride: isize,
    ystride: isize,
    inner_iters: i32,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    let alpha = alpha << (BD as i32 - 8);
    let beta = beta << (BD as i32 - 8);
    let mut pix = pix_base;
    for i in 0..4 {
        let tc_orig = (tc0[i] as i32) * (1 << (BD as i32 - 8));
        if tc_orig < 0 {
            pix += (inner_iters as isize) * ystride;
            continue;
        }
        for _ in 0..inner_iters {
            let p0 = px_rd::<BD>(buf, pix - xstride);
            let p1 = px_rd::<BD>(buf, pix - 2 * xstride);
            let p2 = px_rd::<BD>(buf, pix - 3 * xstride);
            let q0 = px_rd::<BD>(buf, pix);
            let q1 = px_rd::<BD>(buf, pix + xstride);
            let q2 = px_rd::<BD>(buf, pix + 2 * xstride);

            if ff_abs(p0 - q0) < alpha && ff_abs(p1 - p0) < beta && ff_abs(q1 - q0) < beta {
                let mut tc = tc_orig;
                if ff_abs(p2 - p0) < beta {
                    if tc_orig != 0 {
                        // p1' is a RAW pixel assignment (truncation), not
                        // av_clip_pixel — only p0'/q0' clip below.
                        let v = p1
                            + av_clip(
                                ((p2 + ((p0 + q0 + 1) >> 1)) >> 1) - p1,
                                -tc_orig,
                                tc_orig,
                            );
                        px_wr_trunc::<BD>(buf, pix - 2 * xstride, v);
                    }
                    tc += 1;
                }
                if ff_abs(q2 - q0) < beta {
                    if tc_orig != 0 {
                        // q1' likewise raw assignment.
                        let v = q1
                            + av_clip(
                                ((q2 + ((p0 + q0 + 1) >> 1)) >> 1) - q1,
                                -tc_orig,
                                tc_orig,
                            );
                        px_wr_trunc::<BD>(buf, pix + xstride, v);
                    }
                    tc += 1;
                }
                let i_delta = av_clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
                px_wr_clip::<BD>(buf, pix - xstride, p0 + i_delta);
                px_wr_clip::<BD>(buf, pix, q0 - i_delta);
            }
            pix += ystride;
        }
    }
}

/// `h264_loop_filter_luma_intra` (generic over `BIT_DEPTH`).  Writes truncate.
#[allow(clippy::too_many_arguments)]
fn loop_filter_luma_intra<const BD: u32>(
    buf: &mut [u8],
    pix_base: isize,
    xstride: isize,
    ystride: isize,
    inner_iters: i32,
    alpha: i32,
    beta: i32,
) {
    let alpha = alpha << (BD as i32 - 8);
    let beta = beta << (BD as i32 - 8);
    let mut pix = pix_base;
    for _ in 0..4 * inner_iters {
        let p2 = px_rd::<BD>(buf, pix - 3 * xstride);
        let p1 = px_rd::<BD>(buf, pix - 2 * xstride);
        let p0 = px_rd::<BD>(buf, pix - xstride);
        let q0 = px_rd::<BD>(buf, pix);
        let q1 = px_rd::<BD>(buf, pix + xstride);
        let q2 = px_rd::<BD>(buf, pix + 2 * xstride);

        if ff_abs(p0 - q0) < alpha && ff_abs(p1 - p0) < beta && ff_abs(q1 - q0) < beta {
            if ff_abs(p0 - q0) < ((alpha >> 2) + 2) {
                if ff_abs(p2 - p0) < beta {
                    let p3 = px_rd::<BD>(buf, pix - 4 * xstride);
                    px_wr_trunc::<BD>(buf, pix - xstride, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
                    px_wr_trunc::<BD>(buf, pix - 2 * xstride, (p2 + p1 + p0 + q0 + 2) >> 2);
                    px_wr_trunc::<BD>(buf, pix - 3 * xstride, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
                } else {
                    px_wr_trunc::<BD>(buf, pix - xstride, (2 * p1 + p0 + q1 + 2) >> 2);
                }
                if ff_abs(q2 - q0) < beta {
                    let q3 = px_rd::<BD>(buf, pix + 3 * xstride);
                    px_wr_trunc::<BD>(buf, pix, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
                    px_wr_trunc::<BD>(buf, pix + xstride, (p0 + q0 + q1 + q2 + 2) >> 2);
                    px_wr_trunc::<BD>(buf, pix + 2 * xstride, (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
                } else {
                    px_wr_trunc::<BD>(buf, pix, (2 * q1 + q0 + p1 + 2) >> 2);
                }
            } else {
                px_wr_trunc::<BD>(buf, pix - xstride, (2 * p1 + p0 + q1 + 2) >> 2);
                px_wr_trunc::<BD>(buf, pix, (2 * q1 + q0 + p1 + 2) >> 2);
            }
        }
        pix += ystride;
    }
}

/// `h264_loop_filter_chroma` (generic over `BIT_DEPTH`).
#[allow(clippy::too_many_arguments)]
fn loop_filter_chroma<const BD: u32>(
    buf: &mut [u8],
    pix_base: isize,
    xstride: isize,
    ystride: isize,
    inner_iters: i32,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    let alpha = alpha << (BD as i32 - 8);
    let beta = beta << (BD as i32 - 8);
    let mut pix = pix_base;
    for i in 0..4 {
        // tc = ((tc0[i] - 1U) << (BIT_DEPTH-8)) + 1   (unsigned arithmetic)
        let tc = (((tc0[i] as i32 as u32).wrapping_sub(1))
            .wrapping_shl((BD as i32 - 8) as u32))
        .wrapping_add(1) as i32;
        if tc <= 0 {
            pix += (inner_iters as isize) * ystride;
            continue;
        }
        for _ in 0..inner_iters {
            let p0 = px_rd::<BD>(buf, pix - xstride);
            let p1 = px_rd::<BD>(buf, pix - 2 * xstride);
            let q0 = px_rd::<BD>(buf, pix);
            let q1 = px_rd::<BD>(buf, pix + xstride);

            if ff_abs(p0 - q0) < alpha && ff_abs(p1 - p0) < beta && ff_abs(q1 - q0) < beta {
                let delta = av_clip(((q0 - p0) * 4 + (p1 - q1) + 4) >> 3, -tc, tc);
                px_wr_clip::<BD>(buf, pix - xstride, p0 + delta);
                px_wr_clip::<BD>(buf, pix, q0 - delta);
            }
            pix += ystride;
        }
    }
}

/// `h264_loop_filter_chroma_intra` (generic over `BIT_DEPTH`).  Writes truncate.
#[allow(clippy::too_many_arguments)]
fn loop_filter_chroma_intra<const BD: u32>(
    buf: &mut [u8],
    pix_base: isize,
    xstride: isize,
    ystride: isize,
    inner_iters: i32,
    alpha: i32,
    beta: i32,
) {
    let alpha = alpha << (BD as i32 - 8);
    let beta = beta << (BD as i32 - 8);
    let mut pix = pix_base;
    for _ in 0..4 * inner_iters {
        let p0 = px_rd::<BD>(buf, pix - xstride);
        let p1 = px_rd::<BD>(buf, pix - 2 * xstride);
        let q0 = px_rd::<BD>(buf, pix);
        let q1 = px_rd::<BD>(buf, pix + xstride);

        if ff_abs(p0 - q0) < alpha && ff_abs(p1 - p0) < beta && ff_abs(q1 - q0) < beta {
            px_wr_trunc::<BD>(buf, pix - xstride, (2 * p1 + p0 + q1 + 2) >> 2);
            px_wr_trunc::<BD>(buf, pix, (2 * q1 + q0 + p1 + 2) >> 2);
        }
        pix += ystride;
    }
}

// ============================================================================
// h264idct_template.c - IDCT primitives
// ============================================================================

/// `ff_h264_idct_add` (4x4, add to dst, then zero the 16 coefficients).
fn idct_add_impl<const BD: u32>(dst: &mut [u8], block: &mut [u8], stride: isize) {
    let stride = nonneg(stride);
    let ps = pix_stride::<BD>(stride);

    let b0 = coef_rd::<BD>(block, 0);
    coef_wr::<BD>(block, 0, b0.wrapping_add(1 << 5));

    for i in 0..4 {
        let z0 = coef_rd::<BD>(block, i + 4 * 0).wrapping_add(coef_rd::<BD>(block, i + 4 * 2));
        let z1 = coef_rd::<BD>(block, i + 4 * 0).wrapping_sub(coef_rd::<BD>(block, i + 4 * 2));
        let z2 = (coef_rd::<BD>(block, i + 4 * 1) as i32 >> 1) as u32;
        let z2 = z2.wrapping_sub(coef_rd::<BD>(block, i + 4 * 3));
        let z3 = coef_rd::<BD>(block, i + 4 * 1)
            .wrapping_add((coef_rd::<BD>(block, i + 4 * 3) as i32 >> 1) as u32);

        coef_wr::<BD>(block, i + 4 * 0, z0.wrapping_add(z3));
        coef_wr::<BD>(block, i + 4 * 1, z1.wrapping_add(z2));
        coef_wr::<BD>(block, i + 4 * 2, z1.wrapping_sub(z2));
        coef_wr::<BD>(block, i + 4 * 3, z0.wrapping_sub(z3));
    }

    for i in 0..4 {
        let z0 = coef_rd::<BD>(block, 0 + 4 * i).wrapping_add(coef_rd::<BD>(block, 2 + 4 * i));
        let z1 = coef_rd::<BD>(block, 0 + 4 * i).wrapping_sub(coef_rd::<BD>(block, 2 + 4 * i));
        let z2 = (coef_rd::<BD>(block, 1 + 4 * i) as i32 >> 1) as u32;
        let z2 = z2.wrapping_sub(coef_rd::<BD>(block, 3 + 4 * i));
        let z3 = coef_rd::<BD>(block, 1 + 4 * i)
            .wrapping_add((coef_rd::<BD>(block, 3 + 4 * i) as i32 >> 1) as u32);

        let c = i as isize;
        let v0 = (z0.wrapping_add(z3) as i32) >> 6;
        let v1 = (z1.wrapping_add(z2) as i32) >> 6;
        let v2 = (z1.wrapping_sub(z2) as i32) >> 6;
        let v3 = (z0.wrapping_sub(z3) as i32) >> 6;
        let p = px_rd::<BD>(dst, c + 0 * ps);
        px_wr_clip::<BD>(dst, c + 0 * ps, p.wrapping_add(v0));
        let p = px_rd::<BD>(dst, c + 1 * ps);
        px_wr_clip::<BD>(dst, c + 1 * ps, p.wrapping_add(v1));
        let p = px_rd::<BD>(dst, c + 2 * ps);
        px_wr_clip::<BD>(dst, c + 2 * ps, p.wrapping_add(v2));
        let p = px_rd::<BD>(dst, c + 3 * ps);
        px_wr_clip::<BD>(dst, c + 3 * ps, p.wrapping_add(v3));
    }

    block[..16 * coef_size::<BD>()].fill(0);
}

/// `ff_h264_idct8_add` (8x8, add to dst, then zero the 64 coefficients).
fn idct8_add_impl<const BD: u32>(dst: &mut [u8], block: &mut [u8], stride: isize) {
    let stride = nonneg(stride);
    let ps = pix_stride::<BD>(stride);

    let b0 = coef_rd::<BD>(block, 0);
    coef_wr::<BD>(block, 0, b0.wrapping_add(32));

    // First pass: columns.  a0/a2/a4/a6/b0/b2/b4/b6 are `unsigned`,
    // a1/a3/a5/a7/b1/b3/b5/b7 are `int` (C types reproduced bit-for-bit).
    for i in 0..8 {
        let a0 = coef_rd::<BD>(block, i + 0 * 8).wrapping_add(coef_rd::<BD>(block, i + 4 * 8));
        let a2 = coef_rd::<BD>(block, i + 0 * 8).wrapping_sub(coef_rd::<BD>(block, i + 4 * 8));
        let a4 = (coef_rd::<BD>(block, i + 2 * 8) as i32 >> 1) as u32;
        let a4 = a4.wrapping_sub(coef_rd::<BD>(block, i + 6 * 8));
        let a6 = (coef_rd::<BD>(block, i + 6 * 8) as i32 >> 1) as u32;
        let a6 = a6.wrapping_add(coef_rd::<BD>(block, i + 2 * 8));

        let b0 = a0.wrapping_add(a6);
        let b2 = a2.wrapping_add(a4);
        let b4 = a2.wrapping_sub(a4);
        let b6 = a0.wrapping_sub(a6);

        let a1 = (0u32.wrapping_sub(coef_rd::<BD>(block, i + 3 * 8)))
            .wrapping_add(coef_rd::<BD>(block, i + 5 * 8))
            .wrapping_sub(coef_rd::<BD>(block, i + 7 * 8))
            .wrapping_sub((coef_rd::<BD>(block, i + 7 * 8) as i32 >> 1) as u32) as i32;
        let a3 = (coef_rd::<BD>(block, i + 1 * 8) as i32)
            .wrapping_add(coef_rd::<BD>(block, i + 7 * 8) as i32)
            .wrapping_sub(coef_rd::<BD>(block, i + 3 * 8) as i32)
            .wrapping_sub(coef_rd::<BD>(block, i + 3 * 8) as i32 >> 1);
        let a5 = (0i32.wrapping_sub(coef_rd::<BD>(block, i + 1 * 8) as i32))
            .wrapping_add(coef_rd::<BD>(block, i + 7 * 8) as i32)
            .wrapping_add(coef_rd::<BD>(block, i + 5 * 8) as i32)
            .wrapping_add(coef_rd::<BD>(block, i + 5 * 8) as i32 >> 1);
        let a7 = (coef_rd::<BD>(block, i + 3 * 8) as i32)
            .wrapping_add(coef_rd::<BD>(block, i + 5 * 8) as i32)
            .wrapping_add(coef_rd::<BD>(block, i + 1 * 8) as i32)
            .wrapping_add(coef_rd::<BD>(block, i + 1 * 8) as i32 >> 1);

        let b1 = ((a7 >> 2) as u32).wrapping_add(a1 as u32) as i32;
        let b3 = (a3 as u32).wrapping_add((a5 >> 2) as u32) as i32;
        let b5 = ((a3 >> 2) as u32).wrapping_sub(a5 as u32) as i32;
        let b7 = (a7 as u32).wrapping_sub((a1 >> 2) as u32) as i32;

        coef_wr::<BD>(block, i + 0 * 8, b0.wrapping_add(b7 as u32));
        coef_wr::<BD>(block, i + 7 * 8, b0.wrapping_sub(b7 as u32));
        coef_wr::<BD>(block, i + 1 * 8, b2.wrapping_add(b5 as u32));
        coef_wr::<BD>(block, i + 6 * 8, b2.wrapping_sub(b5 as u32));
        coef_wr::<BD>(block, i + 2 * 8, b4.wrapping_add(b3 as u32));
        coef_wr::<BD>(block, i + 5 * 8, b4.wrapping_sub(b3 as u32));
        coef_wr::<BD>(block, i + 3 * 8, b6.wrapping_add(b1 as u32));
        coef_wr::<BD>(block, i + 4 * 8, b6.wrapping_sub(b1 as u32));
    }

    // Second pass: rows.  Here b1/b3/b5/b7 are `unsigned` in C; the bit
    // patterns are identical either way, all adds are u32.
    for i in 0..8 {
        let r = i * 8;
        let a0 = coef_rd::<BD>(block, 0 + r).wrapping_add(coef_rd::<BD>(block, 4 + r));
        let a2 = coef_rd::<BD>(block, 0 + r).wrapping_sub(coef_rd::<BD>(block, 4 + r));
        let a4 = (coef_rd::<BD>(block, 2 + r) as i32 >> 1) as u32;
        let a4 = a4.wrapping_sub(coef_rd::<BD>(block, 6 + r));
        let a6 = (coef_rd::<BD>(block, 6 + r) as i32 >> 1) as u32;
        let a6 = a6.wrapping_add(coef_rd::<BD>(block, 2 + r));

        let b0 = a0.wrapping_add(a6);
        let b2 = a2.wrapping_add(a4);
        let b4 = a2.wrapping_sub(a4);
        let b6 = a0.wrapping_sub(a6);

        let a1 = (0u32.wrapping_sub(coef_rd::<BD>(block, 3 + r)))
            .wrapping_add(coef_rd::<BD>(block, 5 + r))
            .wrapping_sub(coef_rd::<BD>(block, 7 + r))
            .wrapping_sub((coef_rd::<BD>(block, 7 + r) as i32 >> 1) as u32) as i32;
        let a3 = (coef_rd::<BD>(block, 1 + r) as i32)
            .wrapping_add(coef_rd::<BD>(block, 7 + r) as i32)
            .wrapping_sub(coef_rd::<BD>(block, 3 + r) as i32)
            .wrapping_sub(coef_rd::<BD>(block, 3 + r) as i32 >> 1);
        let a5 = (0i32.wrapping_sub(coef_rd::<BD>(block, 1 + r) as i32))
            .wrapping_add(coef_rd::<BD>(block, 7 + r) as i32)
            .wrapping_add(coef_rd::<BD>(block, 5 + r) as i32)
            .wrapping_add(coef_rd::<BD>(block, 5 + r) as i32 >> 1);
        let a7 = (coef_rd::<BD>(block, 3 + r) as i32)
            .wrapping_add(coef_rd::<BD>(block, 5 + r) as i32)
            .wrapping_add(coef_rd::<BD>(block, 1 + r) as i32)
            .wrapping_add(coef_rd::<BD>(block, 1 + r) as i32 >> 1);

        let b1 = ((a7 >> 2) as u32).wrapping_add(a1 as u32);
        let b3 = (a3 as u32).wrapping_add((a5 >> 2) as u32);
        let b5 = ((a3 >> 2) as u32).wrapping_sub(a5 as u32);
        let b7 = (a7 as u32).wrapping_sub((a1 >> 2) as u32);

        let c = i as isize;
        let v0 = (b0.wrapping_add(b7) as i32) >> 6;
        let v1 = (b2.wrapping_add(b5) as i32) >> 6;
        let v2 = (b4.wrapping_add(b3) as i32) >> 6;
        let v3 = (b6.wrapping_add(b1) as i32) >> 6;
        let v4 = (b6.wrapping_sub(b1) as i32) >> 6;
        let v5 = (b4.wrapping_sub(b3) as i32) >> 6;
        let v6 = (b2.wrapping_sub(b5) as i32) >> 6;
        let v7 = (b0.wrapping_sub(b7) as i32) >> 6;
        let p = px_rd::<BD>(dst, c + 0 * ps);
        px_wr_clip::<BD>(dst, c + 0 * ps, p.wrapping_add(v0));
        let p = px_rd::<BD>(dst, c + 1 * ps);
        px_wr_clip::<BD>(dst, c + 1 * ps, p.wrapping_add(v1));
        let p = px_rd::<BD>(dst, c + 2 * ps);
        px_wr_clip::<BD>(dst, c + 2 * ps, p.wrapping_add(v2));
        let p = px_rd::<BD>(dst, c + 3 * ps);
        px_wr_clip::<BD>(dst, c + 3 * ps, p.wrapping_add(v3));
        let p = px_rd::<BD>(dst, c + 4 * ps);
        px_wr_clip::<BD>(dst, c + 4 * ps, p.wrapping_add(v4));
        let p = px_rd::<BD>(dst, c + 5 * ps);
        px_wr_clip::<BD>(dst, c + 5 * ps, p.wrapping_add(v5));
        let p = px_rd::<BD>(dst, c + 6 * ps);
        px_wr_clip::<BD>(dst, c + 6 * ps, p.wrapping_add(v6));
        let p = px_rd::<BD>(dst, c + 7 * ps);
        px_wr_clip::<BD>(dst, c + 7 * ps, p.wrapping_add(v7));
    }

    block[..64 * coef_size::<BD>()].fill(0);
}

/// `ff_h264_idct_dc_add` (assumes all AC coefficients are 0).
fn idct_dc_add_impl<const BD: u32>(dst: &mut [u8], block: &mut [u8], stride: isize) {
    let stride = nonneg(stride);
    let ps = pix_stride::<BD>(stride);
    let dc = (coef_rd::<BD>(block, 0) as i32).wrapping_add(32) >> 6;
    coef_wr::<BD>(block, 0, 0);
    for j in 0..4 {
        for i in 0..4 {
            let idx = i as isize + j as isize * ps;
            let p = px_rd::<BD>(dst, idx);
            px_wr_clip::<BD>(dst, idx, p.wrapping_add(dc));
        }
    }
}

/// `ff_h264_idct8_dc_add` (assumes all AC coefficients are 0).
fn idct8_dc_add_impl<const BD: u32>(dst: &mut [u8], block: &mut [u8], stride: isize) {
    let stride = nonneg(stride);
    let ps = pix_stride::<BD>(stride);
    let dc = (coef_rd::<BD>(block, 0) as i32).wrapping_add(32) >> 6;
    coef_wr::<BD>(block, 0, 0);
    for j in 0..8 {
        for i in 0..8 {
            let idx = i as isize + j as isize * ps;
            let p = px_rd::<BD>(dst, idx);
            px_wr_clip::<BD>(dst, idx, p.wrapping_add(dc));
        }
    }
}

// ============================================================================
// h264idct_template.c - IDCT block drivers
// ============================================================================

/// `ff_h264_idct_add16`.
fn idct_add16_impl<const BD: u32>(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [u8],
    stride: isize,
    nnzc: &[u8],
) {
    let cs = coef_size::<BD>();
    for i in 0..16 {
        let nnz = nnzc[SCAN8[i] as usize];
        if nnz != 0 {
            let off = block_offset[i] as usize;
            let boff = i * 16 * cs;
            let use_dc = nnz == 1 && coef_rd::<BD>(block, i * 16) != 0;
            let b = &mut block[boff..boff + 16 * cs];
            let d = &mut dst[off..];
            if use_dc {
                idct_dc_add_impl::<BD>(d, b, stride);
            } else {
                idct_add_impl::<BD>(d, b, stride);
            }
        }
    }
}

/// `ff_h264_idct_add16intra`.
fn idct_add16intra_impl<const BD: u32>(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [u8],
    stride: isize,
    nnzc: &[u8],
) {
    let cs = coef_size::<BD>();
    for i in 0..16 {
        let off = block_offset[i] as usize;
        let boff = i * 16 * cs;
        let dc_nonzero = coef_rd::<BD>(block, i * 16) != 0;
        let b = &mut block[boff..boff + 16 * cs];
        let d = &mut dst[off..];
        if nnzc[SCAN8[i] as usize] != 0 {
            idct_add_impl::<BD>(d, b, stride);
        } else if dc_nonzero {
            idct_dc_add_impl::<BD>(d, b, stride);
        }
    }
}

/// `ff_h264_idct8_add4`.
fn idct8_add4_impl<const BD: u32>(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [u8],
    stride: isize,
    nnzc: &[u8],
) {
    let cs = coef_size::<BD>();
    for i in (0..16).step_by(4) {
        let nnz = nnzc[SCAN8[i] as usize];
        if nnz != 0 {
            let off = block_offset[i] as usize;
            let boff = i * 16 * cs;
            let use_dc = nnz == 1 && coef_rd::<BD>(block, i * 16) != 0;
            let b = &mut block[boff..boff + 64 * cs];
            let d = &mut dst[off..];
            if use_dc {
                idct8_dc_add_impl::<BD>(d, b, stride);
            } else {
                idct8_add_impl::<BD>(d, b, stride);
            }
        }
    }
}

/// `ff_h264_idct_add8` (two chroma planes).
fn idct_add8_impl<const BD: u32>(
    dest: &mut [&mut [u8]; 2],
    block_offset: &[i32],
    block: &mut [u8],
    stride: isize,
    nnzc: &[u8],
) {
    let cs = coef_size::<BD>();
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let off = block_offset[i] as usize;
            let boff = i * 16 * cs;
            let dc_nonzero = coef_rd::<BD>(block, i * 16) != 0;
            let b = &mut block[boff..boff + 16 * cs];
            let d = &mut dest[j - 1][off..];
            if nnzc[SCAN8[i] as usize] != 0 {
                idct_add_impl::<BD>(d, b, stride);
            } else if dc_nonzero {
                idct_dc_add_impl::<BD>(d, b, stride);
            }
        }
    }
}

/// `ff_h264_idct_add8_422` (two chroma planes, 4:2:2 layout).
///
/// Trap preserved from C: the second pass runs `i = j*16+4 .. j*16+7`
/// (blocks 20..23 / 36..39), reads `nnzc[scan8[i+4]]` and writes
/// `block_offset[i+4]`, but reuses `block + i*16` and the `block[i*16]` DC
/// test.  It touches coefficients up to `39*16+15 = 639`.
fn idct_add8_422_impl<const BD: u32>(
    dest: &mut [&mut [u8]; 2],
    block_offset: &[i32],
    block: &mut [u8],
    stride: isize,
    nnzc: &[u8],
) {
    let cs = coef_size::<BD>();
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let off = block_offset[i] as usize;
            let boff = i * 16 * cs;
            let dc_nonzero = coef_rd::<BD>(block, i * 16) != 0;
            let b = &mut block[boff..boff + 16 * cs];
            let d = &mut dest[j - 1][off..];
            if nnzc[SCAN8[i] as usize] != 0 {
                idct_add_impl::<BD>(d, b, stride);
            } else if dc_nonzero {
                idct_dc_add_impl::<BD>(d, b, stride);
            }
        }
    }
    for j in 1..3 {
        for i in j * 16 + 4..j * 16 + 8 {
            let off = block_offset[i + 4] as usize;
            let boff = i * 16 * cs;
            let dc_nonzero = coef_rd::<BD>(block, i * 16) != 0;
            let b = &mut block[boff..boff + 16 * cs];
            let d = &mut dest[j - 1][off..];
            if nnzc[SCAN8[i + 4] as usize] != 0 {
                idct_add_impl::<BD>(d, b, stride);
            } else if dc_nonzero {
                idct_dc_add_impl::<BD>(d, b, stride);
            }
        }
    }
}

// ============================================================================
// h264idct_template.c - DC dequant + IDCT (PIXELSIZE 8 / 16)
// ============================================================================

/// `(int)((z)*qmul + round) >> shift` stored into `dctcoef`.
#[inline]
fn dequant_store(z: u32, qmul: u32, round: u32, shift: u32) -> u32 {
    let v = (z.wrapping_mul(qmul).wrapping_add(round) as i32) >> shift;
    v as u32
}

/// `ff_h264_luma_dc_dequant_idct` (PIXELSIZE 8/16).
fn luma_dc_dequant_impl<const BD: u32>(output: &mut [u8], input: &[u8], qmul: i32) {
    let mut temp = [0i32; 16];
    const X_OFFSET: [usize; 4] = [0, 2 * 16, 8 * 16, 10 * 16];

    for i in 0..4 {
        let z0 = (coef_rd::<BD>(input, 4 * i + 0) as i32)
            .wrapping_add(coef_rd::<BD>(input, 4 * i + 1) as i32);
        let z1 = (coef_rd::<BD>(input, 4 * i + 0) as i32)
            .wrapping_sub(coef_rd::<BD>(input, 4 * i + 1) as i32);
        let z2 = (coef_rd::<BD>(input, 4 * i + 2) as i32)
            .wrapping_sub(coef_rd::<BD>(input, 4 * i + 3) as i32);
        let z3 = (coef_rd::<BD>(input, 4 * i + 2) as i32)
            .wrapping_add(coef_rd::<BD>(input, 4 * i + 3) as i32);

        temp[4 * i + 0] = z0.wrapping_add(z3);
        temp[4 * i + 1] = z0.wrapping_sub(z3);
        temp[4 * i + 2] = z1.wrapping_sub(z2);
        temp[4 * i + 3] = z1.wrapping_add(z2);
    }

    let q = qmul as u32;
    for i in 0..4 {
        let offset = X_OFFSET[i];
        let z0 = (temp[4 * 0 + i] as u32).wrapping_add(temp[4 * 2 + i] as u32);
        let z1 = (temp[4 * 0 + i] as u32).wrapping_sub(temp[4 * 2 + i] as u32);
        let z2 = (temp[4 * 1 + i] as u32).wrapping_sub(temp[4 * 3 + i] as u32);
        let z3 = (temp[4 * 1 + i] as u32).wrapping_add(temp[4 * 3 + i] as u32);

        coef_wr::<BD>(output, 16 * 0 + offset, dequant_store(z0.wrapping_add(z3), q, 128, 8));
        coef_wr::<BD>(output, 16 * 1 + offset, dequant_store(z1.wrapping_add(z2), q, 128, 8));
        coef_wr::<BD>(output, 16 * 4 + offset, dequant_store(z1.wrapping_sub(z2), q, 128, 8));
        coef_wr::<BD>(output, 16 * 5 + offset, dequant_store(z0.wrapping_sub(z3), q, 128, 8));
    }
}

/// `ff_h264_chroma422_dc_dequant_idct` (PIXELSIZE 8/16).
fn chroma422_dc_dequant_impl<const BD: u32>(block: &mut [u8], qmul: i32) {
    const STRIDE: usize = 16 * 2;
    const XSTRIDE: usize = 16;
    let mut temp = [0u32; 8];

    for i in 0..4 {
        temp[2 * i + 0] = coef_rd::<BD>(block, STRIDE * i + XSTRIDE * 0)
            .wrapping_add(coef_rd::<BD>(block, STRIDE * i + XSTRIDE * 1));
        temp[2 * i + 1] = coef_rd::<BD>(block, STRIDE * i + XSTRIDE * 0)
            .wrapping_sub(coef_rd::<BD>(block, STRIDE * i + XSTRIDE * 1));
    }

    let q = qmul as u32;
    for i in 0..2 {
        let offset = i * XSTRIDE;
        let z0 = temp[2 * 0 + i].wrapping_add(temp[2 * 2 + i]);
        let z1 = temp[2 * 0 + i].wrapping_sub(temp[2 * 2 + i]);
        let z2 = temp[2 * 1 + i].wrapping_sub(temp[2 * 3 + i]);
        let z3 = temp[2 * 1 + i].wrapping_add(temp[2 * 3 + i]);

        coef_wr::<BD>(block, STRIDE * 0 + offset, dequant_store(z0.wrapping_add(z3), q, 128, 8));
        coef_wr::<BD>(block, STRIDE * 1 + offset, dequant_store(z1.wrapping_add(z2), q, 128, 8));
        coef_wr::<BD>(block, STRIDE * 2 + offset, dequant_store(z1.wrapping_sub(z2), q, 128, 8));
        coef_wr::<BD>(block, STRIDE * 3 + offset, dequant_store(z0.wrapping_sub(z3), q, 128, 8));
    }
}

/// `ff_h264_chroma_dc_dequant_idct` (PIXELSIZE 8/16).
fn chroma_dc_dequant_impl<const BD: u32>(block: &mut [u8], qmul: i32) {
    const STRIDE: usize = 16 * 2;
    const XSTRIDE: usize = 16;

    let a = coef_rd::<BD>(block, STRIDE * 0 + XSTRIDE * 0);
    let b = coef_rd::<BD>(block, STRIDE * 0 + XSTRIDE * 1);
    let c = coef_rd::<BD>(block, STRIDE * 1 + XSTRIDE * 0);
    let d = coef_rd::<BD>(block, STRIDE * 1 + XSTRIDE * 1);

    let e = a.wrapping_sub(b);
    let a = a.wrapping_add(b);
    let b = c.wrapping_sub(d);
    let c = c.wrapping_add(d);
    let q = qmul as u32;

    coef_wr::<BD>(block, STRIDE * 0 + XSTRIDE * 0, dequant_store(a.wrapping_add(c), q, 0, 7));
    coef_wr::<BD>(block, STRIDE * 0 + XSTRIDE * 1, dequant_store(e.wrapping_add(b), q, 0, 7));
    coef_wr::<BD>(block, STRIDE * 1 + XSTRIDE * 0, dequant_store(a.wrapping_sub(c), q, 0, 7));
    coef_wr::<BD>(block, STRIDE * 1 + XSTRIDE * 1, dequant_store(e.wrapping_sub(b), q, 0, 7));
}

// ============================================================================
// h264addpx_template.c - bypass-transform add
// ============================================================================

/// `ff_h264_add_pixels4` (wrapping add, then zero the 16 coefficients).
fn add_pixels4_impl<const BD: u32>(dst: &mut [u8], src: &mut [u8], stride: isize) {
    let stride = nonneg(stride);
    let ps = pix_stride::<BD>(stride);
    let mut row = 0isize;
    for y in 0..4 {
        for x in 0..4 {
            let i = row + x as isize;
            let d = px_rd::<BD>(dst, i) as u32;
            let s = coef_rd::<BD>(src, y * 4 + x);
            px_wr_trunc::<BD>(dst, i, d.wrapping_add(s) as i32);
        }
        row += ps;
    }
    src[..16 * coef_size::<BD>()].fill(0);
}

/// `ff_h264_add_pixels8` (wrapping add, then zero the 64 coefficients).
fn add_pixels8_impl<const BD: u32>(dst: &mut [u8], src: &mut [u8], stride: isize) {
    let stride = nonneg(stride);
    let ps = pix_stride::<BD>(stride);
    let mut row = 0isize;
    for y in 0..8 {
        for x in 0..8 {
            let i = row + x as isize;
            let d = px_rd::<BD>(dst, i) as u32;
            let s = coef_rd::<BD>(src, y * 8 + x);
            px_wr_trunc::<BD>(dst, i, d.wrapping_add(s) as i32);
        }
        row += ps;
    }
    src[..64 * coef_size::<BD>()].fill(0);
}

// ============================================================================
// per-depth public entry points (FUNCC / FUNCC2 names)
// ============================================================================

macro_rules! def_weight {
    ($bd:expr, $name:ident, $w:expr) => {
        pub fn $name(
            block: &mut [u8],
            stride: isize,
            height: i32,
            log2_denom: i32,
            weight: i32,
            offset: i32,
        ) {
            weight_impl::<$bd, $w>(block, stride, height, log2_denom, weight, offset);
        }
    };
}
macro_rules! def_biweight {
    ($bd:expr, $name:ident, $w:expr) => {
        pub fn $name(
            dst: &mut [u8],
            src: &[u8],
            stride: isize,
            height: i32,
            log2_denom: i32,
            weightd: i32,
            weights: i32,
            offset: i32,
        ) {
            biweight_impl::<$bd, $w>(dst, src, stride, height, log2_denom, weightd, weights, offset);
        }
    };
}
macro_rules! def_vlf {
    ($bd:expr, $name:ident) => {
        pub fn $name(
            buf: &mut [u8],
            pix_base: isize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            loop_filter_luma::<$bd>(
                buf,
                pix_base,
                pix_stride::<$bd>(nonneg(stride)),
                1,
                4,
                alpha,
                beta,
                tc0,
            );
        }
    };
}
macro_rules! def_hlf {
    ($bd:expr, $name:ident) => {
        pub fn $name(
            buf: &mut [u8],
            pix_base: isize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            loop_filter_luma::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                4,
                alpha,
                beta,
                tc0,
            );
        }
    };
}
macro_rules! def_hlf_mbaff {
    ($bd:expr, $name:ident) => {
        pub fn $name(
            buf: &mut [u8],
            pix_base: isize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            loop_filter_luma::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                2,
                alpha,
                beta,
                tc0,
            );
        }
    };
}
macro_rules! def_vli {
    ($bd:expr, $name:ident) => {
        pub fn $name(buf: &mut [u8], pix_base: isize, stride: isize, alpha: i32, beta: i32) {
            loop_filter_luma_intra::<$bd>(
                buf,
                pix_base,
                pix_stride::<$bd>(nonneg(stride)),
                1,
                4,
                alpha,
                beta,
            );
        }
    };
}
macro_rules! def_hli {
    ($bd:expr, $name:ident) => {
        pub fn $name(buf: &mut [u8], pix_base: isize, stride: isize, alpha: i32, beta: i32) {
            loop_filter_luma_intra::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                4,
                alpha,
                beta,
            );
        }
    };
}
macro_rules! def_hli_mbaff {
    ($bd:expr, $name:ident) => {
        pub fn $name(buf: &mut [u8], pix_base: isize, stride: isize, alpha: i32, beta: i32) {
            loop_filter_luma_intra::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                2,
                alpha,
                beta,
            );
        }
    };
}
macro_rules! def_vlc {
    ($bd:expr, $name:ident) => {
        pub fn $name(
            buf: &mut [u8],
            pix_base: isize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            loop_filter_chroma::<$bd>(
                buf,
                pix_base,
                pix_stride::<$bd>(nonneg(stride)),
                1,
                2,
                alpha,
                beta,
                tc0,
            );
        }
    };
}
macro_rules! def_hlc {
    ($bd:expr, $name:ident) => {
        pub fn $name(
            buf: &mut [u8],
            pix_base: isize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            loop_filter_chroma::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                2,
                alpha,
                beta,
                tc0,
            );
        }
    };
}
macro_rules! def_hlc_mbaff {
    ($bd:expr, $name:ident) => {
        pub fn $name(
            buf: &mut [u8],
            pix_base: isize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            loop_filter_chroma::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                1,
                alpha,
                beta,
                tc0,
            );
        }
    };
}
macro_rules! def_hlc422 {
    ($bd:expr, $name:ident) => {
        pub fn $name(
            buf: &mut [u8],
            pix_base: isize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            loop_filter_chroma::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                4,
                alpha,
                beta,
                tc0,
            );
        }
    };
}
macro_rules! def_hlc422_mbaff {
    ($bd:expr, $name:ident) => {
        pub fn $name(
            buf: &mut [u8],
            pix_base: isize,
            stride: isize,
            alpha: i32,
            beta: i32,
            tc0: &[i8; 4],
        ) {
            loop_filter_chroma::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                2,
                alpha,
                beta,
                tc0,
            );
        }
    };
}
macro_rules! def_vlci {
    ($bd:expr, $name:ident) => {
        pub fn $name(buf: &mut [u8], pix_base: isize, stride: isize, alpha: i32, beta: i32) {
            loop_filter_chroma_intra::<$bd>(
                buf,
                pix_base,
                pix_stride::<$bd>(nonneg(stride)),
                1,
                2,
                alpha,
                beta,
            );
        }
    };
}
macro_rules! def_hlci {
    ($bd:expr, $name:ident) => {
        pub fn $name(buf: &mut [u8], pix_base: isize, stride: isize, alpha: i32, beta: i32) {
            loop_filter_chroma_intra::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                2,
                alpha,
                beta,
            );
        }
    };
}
macro_rules! def_hlci_mbaff {
    ($bd:expr, $name:ident) => {
        pub fn $name(buf: &mut [u8], pix_base: isize, stride: isize, alpha: i32, beta: i32) {
            loop_filter_chroma_intra::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                1,
                alpha,
                beta,
            );
        }
    };
}
macro_rules! def_hlci422 {
    ($bd:expr, $name:ident) => {
        pub fn $name(buf: &mut [u8], pix_base: isize, stride: isize, alpha: i32, beta: i32) {
            loop_filter_chroma_intra::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                4,
                alpha,
                beta,
            );
        }
    };
}
macro_rules! def_hlci422_mbaff {
    ($bd:expr, $name:ident) => {
        pub fn $name(buf: &mut [u8], pix_base: isize, stride: isize, alpha: i32, beta: i32) {
            loop_filter_chroma_intra::<$bd>(
                buf,
                pix_base,
                1,
                pix_stride::<$bd>(nonneg(stride)),
                2,
                alpha,
                beta,
            );
        }
    };
}
macro_rules! def_idct {
    ($bd:expr, $name:ident, $impl:ident) => {
        pub fn $name(dst: &mut [u8], block: &mut [u8], stride: isize) {
            $impl::<$bd>(dst, block, stride);
        }
    };
}
macro_rules! def_idct_comp {
    ($bd:expr, $name:ident, $impl:ident) => {
        pub fn $name(
            dst: &mut [u8],
            block_offset: &[i32],
            block: &mut [u8],
            stride: isize,
            nnzc: &[u8],
        ) {
            $impl::<$bd>(dst, block_offset, block, stride, nnzc);
        }
    };
}
macro_rules! def_idct_comp2 {
    ($bd:expr, $name:ident, $impl:ident) => {
        pub fn $name(
            dest: &mut [&mut [u8]; 2],
            block_offset: &[i32],
            block: &mut [u8],
            stride: isize,
            nnzc: &[u8],
        ) {
            $impl::<$bd>(dest, block_offset, block, stride, nnzc);
        }
    };
}
macro_rules! def_luma_dc {
    ($bd:expr, $name:ident) => {
        pub fn $name(output: &mut [u8], input: &[u8], qmul: i32) {
            luma_dc_dequant_impl::<$bd>(output, input, qmul);
        }
    };
}
macro_rules! def_chroma_dc {
    ($bd:expr, $name:ident) => {
        pub fn $name(block: &mut [u8], qmul: i32) {
            chroma_dc_dequant_impl::<$bd>(block, qmul);
        }
    };
}
macro_rules! def_chroma422_dc {
    ($bd:expr, $name:ident) => {
        pub fn $name(block: &mut [u8], qmul: i32) {
            chroma422_dc_dequant_impl::<$bd>(block, qmul);
        }
    };
}
macro_rules! def_addpx {
    ($bd:expr, $name:ident, $impl:ident) => {
        pub fn $name(dst: &mut [u8], src: &mut [u8], stride: isize) {
            $impl::<$bd>(dst, src, stride);
        }
    };
}

// ---- weight / biweight: BIT_DEPTH 8, 9, 10, 12, 14 x W 16, 8, 4, 2 ----
def_weight!(8, weight_h264_pixels16_8_c, 16);
def_weight!(8, weight_h264_pixels8_8_c, 8);
def_weight!(8, weight_h264_pixels4_8_c, 4);
def_weight!(8, weight_h264_pixels2_8_c, 2);
def_weight!(9, weight_h264_pixels16_9_c, 16);
def_weight!(9, weight_h264_pixels8_9_c, 8);
def_weight!(9, weight_h264_pixels4_9_c, 4);
def_weight!(9, weight_h264_pixels2_9_c, 2);
def_weight!(10, weight_h264_pixels16_10_c, 16);
def_weight!(10, weight_h264_pixels8_10_c, 8);
def_weight!(10, weight_h264_pixels4_10_c, 4);
def_weight!(10, weight_h264_pixels2_10_c, 2);
def_weight!(12, weight_h264_pixels16_12_c, 16);
def_weight!(12, weight_h264_pixels8_12_c, 8);
def_weight!(12, weight_h264_pixels4_12_c, 4);
def_weight!(12, weight_h264_pixels2_12_c, 2);
def_weight!(14, weight_h264_pixels16_14_c, 16);
def_weight!(14, weight_h264_pixels8_14_c, 8);
def_weight!(14, weight_h264_pixels4_14_c, 4);
def_weight!(14, weight_h264_pixels2_14_c, 2);

def_biweight!(8, biweight_h264_pixels16_8_c, 16);
def_biweight!(8, biweight_h264_pixels8_8_c, 8);
def_biweight!(8, biweight_h264_pixels4_8_c, 4);
def_biweight!(8, biweight_h264_pixels2_8_c, 2);
def_biweight!(9, biweight_h264_pixels16_9_c, 16);
def_biweight!(9, biweight_h264_pixels8_9_c, 8);
def_biweight!(9, biweight_h264_pixels4_9_c, 4);
def_biweight!(9, biweight_h264_pixels2_9_c, 2);
def_biweight!(10, biweight_h264_pixels16_10_c, 16);
def_biweight!(10, biweight_h264_pixels8_10_c, 8);
def_biweight!(10, biweight_h264_pixels4_10_c, 4);
def_biweight!(10, biweight_h264_pixels2_10_c, 2);
def_biweight!(12, biweight_h264_pixels16_12_c, 16);
def_biweight!(12, biweight_h264_pixels8_12_c, 8);
def_biweight!(12, biweight_h264_pixels4_12_c, 4);
def_biweight!(12, biweight_h264_pixels2_12_c, 2);
def_biweight!(14, biweight_h264_pixels16_14_c, 16);
def_biweight!(14, biweight_h264_pixels8_14_c, 8);
def_biweight!(14, biweight_h264_pixels4_14_c, 4);
def_biweight!(14, biweight_h264_pixels2_14_c, 2);

// ---- deblocking: BIT_DEPTH 8, 9, 10, 12, 14 ----
def_vlf!(8, h264_v_loop_filter_luma_8_c);
def_hlf!(8, h264_h_loop_filter_luma_8_c);
def_hlf_mbaff!(8, h264_h_loop_filter_luma_mbaff_8_c);
def_vli!(8, h264_v_loop_filter_luma_intra_8_c);
def_hli!(8, h264_h_loop_filter_luma_intra_8_c);
def_hli_mbaff!(8, h264_h_loop_filter_luma_mbaff_intra_8_c);
def_vlc!(8, h264_v_loop_filter_chroma_8_c);
def_hlc!(8, h264_h_loop_filter_chroma_8_c);
def_hlc_mbaff!(8, h264_h_loop_filter_chroma_mbaff_8_c);
def_hlc422!(8, h264_h_loop_filter_chroma422_8_c);
def_hlc422_mbaff!(8, h264_h_loop_filter_chroma422_mbaff_8_c);
def_vlci!(8, h264_v_loop_filter_chroma_intra_8_c);
def_hlci!(8, h264_h_loop_filter_chroma_intra_8_c);
def_hlci_mbaff!(8, h264_h_loop_filter_chroma_mbaff_intra_8_c);
def_hlci422!(8, h264_h_loop_filter_chroma422_intra_8_c);
def_hlci422_mbaff!(8, h264_h_loop_filter_chroma422_mbaff_intra_8_c);

def_vlf!(9, h264_v_loop_filter_luma_9_c);
def_hlf!(9, h264_h_loop_filter_luma_9_c);
def_hlf_mbaff!(9, h264_h_loop_filter_luma_mbaff_9_c);
def_vli!(9, h264_v_loop_filter_luma_intra_9_c);
def_hli!(9, h264_h_loop_filter_luma_intra_9_c);
def_hli_mbaff!(9, h264_h_loop_filter_luma_mbaff_intra_9_c);
def_vlc!(9, h264_v_loop_filter_chroma_9_c);
def_hlc!(9, h264_h_loop_filter_chroma_9_c);
def_hlc_mbaff!(9, h264_h_loop_filter_chroma_mbaff_9_c);
def_hlc422!(9, h264_h_loop_filter_chroma422_9_c);
def_hlc422_mbaff!(9, h264_h_loop_filter_chroma422_mbaff_9_c);
def_vlci!(9, h264_v_loop_filter_chroma_intra_9_c);
def_hlci!(9, h264_h_loop_filter_chroma_intra_9_c);
def_hlci_mbaff!(9, h264_h_loop_filter_chroma_mbaff_intra_9_c);
def_hlci422!(9, h264_h_loop_filter_chroma422_intra_9_c);
def_hlci422_mbaff!(9, h264_h_loop_filter_chroma422_mbaff_intra_9_c);

def_vlf!(10, h264_v_loop_filter_luma_10_c);
def_hlf!(10, h264_h_loop_filter_luma_10_c);
def_hlf_mbaff!(10, h264_h_loop_filter_luma_mbaff_10_c);
def_vli!(10, h264_v_loop_filter_luma_intra_10_c);
def_hli!(10, h264_h_loop_filter_luma_intra_10_c);
def_hli_mbaff!(10, h264_h_loop_filter_luma_mbaff_intra_10_c);
def_vlc!(10, h264_v_loop_filter_chroma_10_c);
def_hlc!(10, h264_h_loop_filter_chroma_10_c);
def_hlc_mbaff!(10, h264_h_loop_filter_chroma_mbaff_10_c);
def_hlc422!(10, h264_h_loop_filter_chroma422_10_c);
def_hlc422_mbaff!(10, h264_h_loop_filter_chroma422_mbaff_10_c);
def_vlci!(10, h264_v_loop_filter_chroma_intra_10_c);
def_hlci!(10, h264_h_loop_filter_chroma_intra_10_c);
def_hlci_mbaff!(10, h264_h_loop_filter_chroma_mbaff_intra_10_c);
def_hlci422!(10, h264_h_loop_filter_chroma422_intra_10_c);
def_hlci422_mbaff!(10, h264_h_loop_filter_chroma422_mbaff_intra_10_c);

def_vlf!(12, h264_v_loop_filter_luma_12_c);
def_hlf!(12, h264_h_loop_filter_luma_12_c);
def_hlf_mbaff!(12, h264_h_loop_filter_luma_mbaff_12_c);
def_vli!(12, h264_v_loop_filter_luma_intra_12_c);
def_hli!(12, h264_h_loop_filter_luma_intra_12_c);
def_hli_mbaff!(12, h264_h_loop_filter_luma_mbaff_intra_12_c);
def_vlc!(12, h264_v_loop_filter_chroma_12_c);
def_hlc!(12, h264_h_loop_filter_chroma_12_c);
def_hlc_mbaff!(12, h264_h_loop_filter_chroma_mbaff_12_c);
def_hlc422!(12, h264_h_loop_filter_chroma422_12_c);
def_hlc422_mbaff!(12, h264_h_loop_filter_chroma422_mbaff_12_c);
def_vlci!(12, h264_v_loop_filter_chroma_intra_12_c);
def_hlci!(12, h264_h_loop_filter_chroma_intra_12_c);
def_hlci_mbaff!(12, h264_h_loop_filter_chroma_mbaff_intra_12_c);
def_hlci422!(12, h264_h_loop_filter_chroma422_intra_12_c);
def_hlci422_mbaff!(12, h264_h_loop_filter_chroma422_mbaff_intra_12_c);

def_vlf!(14, h264_v_loop_filter_luma_14_c);
def_hlf!(14, h264_h_loop_filter_luma_14_c);
def_hlf_mbaff!(14, h264_h_loop_filter_luma_mbaff_14_c);
def_vli!(14, h264_v_loop_filter_luma_intra_14_c);
def_hli!(14, h264_h_loop_filter_luma_intra_14_c);
def_hli_mbaff!(14, h264_h_loop_filter_luma_mbaff_intra_14_c);
def_vlc!(14, h264_v_loop_filter_chroma_14_c);
def_hlc!(14, h264_h_loop_filter_chroma_14_c);
def_hlc_mbaff!(14, h264_h_loop_filter_chroma_mbaff_14_c);
def_hlc422!(14, h264_h_loop_filter_chroma422_14_c);
def_hlc422_mbaff!(14, h264_h_loop_filter_chroma422_mbaff_14_c);
def_vlci!(14, h264_v_loop_filter_chroma_intra_14_c);
def_hlci!(14, h264_h_loop_filter_chroma_intra_14_c);
def_hlci_mbaff!(14, h264_h_loop_filter_chroma_mbaff_intra_14_c);
def_hlci422!(14, h264_h_loop_filter_chroma422_intra_14_c);
def_hlci422_mbaff!(14, h264_h_loop_filter_chroma422_mbaff_intra_14_c);

// ---- IDCT primitives: BIT_DEPTH 8, 9, 10, 12, 14 ----
def_idct!(8, ff_h264_idct_add_8_c, idct_add_impl);
def_idct!(8, ff_h264_idct8_add_8_c, idct8_add_impl);
def_idct!(8, ff_h264_idct_dc_add_8_c, idct_dc_add_impl);
def_idct!(8, ff_h264_idct8_dc_add_8_c, idct8_dc_add_impl);
def_idct!(9, ff_h264_idct_add_9_c, idct_add_impl);
def_idct!(9, ff_h264_idct8_add_9_c, idct8_add_impl);
def_idct!(9, ff_h264_idct_dc_add_9_c, idct_dc_add_impl);
def_idct!(9, ff_h264_idct8_dc_add_9_c, idct8_dc_add_impl);
def_idct!(10, ff_h264_idct_add_10_c, idct_add_impl);
def_idct!(10, ff_h264_idct8_add_10_c, idct8_add_impl);
def_idct!(10, ff_h264_idct_dc_add_10_c, idct_dc_add_impl);
def_idct!(10, ff_h264_idct8_dc_add_10_c, idct8_dc_add_impl);
def_idct!(12, ff_h264_idct_add_12_c, idct_add_impl);
def_idct!(12, ff_h264_idct8_add_12_c, idct8_add_impl);
def_idct!(12, ff_h264_idct_dc_add_12_c, idct_dc_add_impl);
def_idct!(12, ff_h264_idct8_dc_add_12_c, idct8_dc_add_impl);
def_idct!(14, ff_h264_idct_add_14_c, idct_add_impl);
def_idct!(14, ff_h264_idct8_add_14_c, idct8_add_impl);
def_idct!(14, ff_h264_idct_dc_add_14_c, idct_dc_add_impl);
def_idct!(14, ff_h264_idct8_dc_add_14_c, idct8_dc_add_impl);

// ---- IDCT drivers ----
def_idct_comp!(8, ff_h264_idct_add16_8_c, idct_add16_impl);
def_idct_comp!(8, ff_h264_idct_add16intra_8_c, idct_add16intra_impl);
def_idct_comp!(8, ff_h264_idct8_add4_8_c, idct8_add4_impl);
def_idct_comp2!(8, ff_h264_idct_add8_8_c, idct_add8_impl);
def_idct_comp2!(8, ff_h264_idct_add8_422_8_c, idct_add8_422_impl);
def_idct_comp!(9, ff_h264_idct_add16_9_c, idct_add16_impl);
def_idct_comp!(9, ff_h264_idct_add16intra_9_c, idct_add16intra_impl);
def_idct_comp!(9, ff_h264_idct8_add4_9_c, idct8_add4_impl);
def_idct_comp2!(9, ff_h264_idct_add8_9_c, idct_add8_impl);
def_idct_comp2!(9, ff_h264_idct_add8_422_9_c, idct_add8_422_impl);
def_idct_comp!(10, ff_h264_idct_add16_10_c, idct_add16_impl);
def_idct_comp!(10, ff_h264_idct_add16intra_10_c, idct_add16intra_impl);
def_idct_comp!(10, ff_h264_idct8_add4_10_c, idct8_add4_impl);
def_idct_comp2!(10, ff_h264_idct_add8_10_c, idct_add8_impl);
def_idct_comp2!(10, ff_h264_idct_add8_422_10_c, idct_add8_422_impl);
def_idct_comp!(12, ff_h264_idct_add16_12_c, idct_add16_impl);
def_idct_comp!(12, ff_h264_idct_add16intra_12_c, idct_add16intra_impl);
def_idct_comp!(12, ff_h264_idct8_add4_12_c, idct8_add4_impl);
def_idct_comp2!(12, ff_h264_idct_add8_12_c, idct_add8_impl);
def_idct_comp2!(12, ff_h264_idct_add8_422_12_c, idct_add8_422_impl);
def_idct_comp!(14, ff_h264_idct_add16_14_c, idct_add16_impl);
def_idct_comp!(14, ff_h264_idct_add16intra_14_c, idct_add16intra_impl);
def_idct_comp!(14, ff_h264_idct8_add4_14_c, idct8_add4_impl);
def_idct_comp2!(14, ff_h264_idct_add8_14_c, idct_add8_impl);
def_idct_comp2!(14, ff_h264_idct_add8_422_14_c, idct_add8_422_impl);

// ---- DC dequant (PIXELSIZE 8 = BIT_DEPTH 8, PIXELSIZE 16 = BIT_DEPTH 9) ----
def_luma_dc!(8, ff_h264_luma_dc_dequant_idct_8_c);
def_luma_dc!(9, ff_h264_luma_dc_dequant_idct_16_c);
def_chroma_dc!(8, ff_h264_chroma_dc_dequant_idct_8_c);
def_chroma_dc!(9, ff_h264_chroma_dc_dequant_idct_16_c);
def_chroma422_dc!(8, ff_h264_chroma422_dc_dequant_idct_8_c);
def_chroma422_dc!(9, ff_h264_chroma422_dc_dequant_idct_16_c);

// ---- add_pixels (PIXELSIZE 8 = BIT_DEPTH 8, PIXELSIZE 16 = BIT_DEPTH 16) ----
def_addpx!(8, ff_h264_add_pixels4_8_c, add_pixels4_impl);
def_addpx!(8, ff_h264_add_pixels8_8_c, add_pixels8_impl);
def_addpx!(16, ff_h264_add_pixels4_16_c, add_pixels4_impl);
def_addpx!(16, ff_h264_add_pixels8_16_c, add_pixels8_impl);

// ============================================================================
// H264DSPContext + ff_h264dsp_init
// ============================================================================

/// `h264_weight_func`: `void (*)(uint8_t *block, ptrdiff_t stride, int height,
/// int log2_denom, int weight, int offset)`.
pub type H264WeightFunc = fn(&mut [u8], isize, i32, i32, i32, i32);

/// `h264_biweight_func`: `void (*)(uint8_t *dst, uint8_t *src, ptrdiff_t
/// stride, int height, int log2_denom, int weightd, int weights, int offset)`.
pub type H264BiweightFunc = fn(&mut [u8], &[u8], isize, i32, i32, i32, i32, i32);

/// Deblocking kernel with `tc0`: `(buf, pix_base, stride, alpha, beta, tc0)`.
/// `pix_base` is the pixel index of `q0` (C's `uint8_t *pix`).
pub type H264LoopFilterFunc = fn(&mut [u8], isize, isize, i32, i32, &[i8; 4]);

/// Deblocking intra kernel: `(buf, pix_base, stride, alpha, beta)`.
pub type H264LoopFilterIntraFunc = fn(&mut [u8], isize, isize, i32, i32);

/// `void (*)(uint8_t *dst, int16_t *block, ptrdiff_t stride)` (block is a
/// byte buffer of native-endian `i16` / `i32` coefficients).
pub type H264IdctFunc = fn(&mut [u8], &mut [u8], isize);

/// `void (*)(uint8_t *dst, const int *blockoffset, int16_t *block,
/// ptrdiff_t stride, const uint8_t nnzc[5*8])`.
pub type H264IdctCompFunc = fn(&mut [u8], &[i32], &mut [u8], isize, &[u8]);

/// `void (*)(uint8_t **dest, const int *blockoffset, int16_t *block,
/// ptrdiff_t stride, const uint8_t nnzc[15*8])` (two chroma planes).
pub type H264IdctComp2Func = fn(&mut [&mut [u8]; 2], &[i32], &mut [u8], isize, &[u8]);

/// `void (*)(int16_t *output, int16_t *input, int qmul)`.
pub type H264LumaDcDequantFunc = fn(&mut [u8], &[u8], i32);

/// `void (*)(int16_t *block, int qmul)`.
pub type H264ChromaDcDequantFunc = fn(&mut [u8], i32);

/// `void (*)(uint8_t *dst, int16_t *block, ptrdiff_t stride)`.
pub type H264AddPixelsFunc = fn(&mut [u8], &mut [u8], isize);

/// `int (*)(const uint8_t *buf, int size)` (reused from `crate::startcode`).
pub type StartcodeFindCandidateFunc = fn(&[u8]) -> i32;

/// `loop_filter_strength` is SIMD-only upstream (the C version is inlined in
/// `h264_loopfilter.c`); the C context leaves it `NULL`.
pub type H264LoopFilterStrengthFunc = fn(
    &mut [[[i16; 4]; 4]; 2],
    &mut [u8; 40],
    &mut [[i8; 40]; 2],
    &mut [[[i16; 2]; 40]; 2],
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
);

/// `H264DSPContext` (`libavcodec/h264dsp.h`).
#[derive(Clone, Copy)]
pub struct H264DSPContext {
    /// `h264_weight_func weight_pixels_tab[4]`, widths `[0]=16, [1]=8, [2]=4, [3]=2`.
    pub weight_pixels_tab: [H264WeightFunc; 4],
    /// `h264_biweight_func biweight_pixels_tab[4]`.
    pub biweight_pixels_tab: [H264BiweightFunc; 4],
    pub v_loop_filter_luma: H264LoopFilterFunc,
    pub h_loop_filter_luma: H264LoopFilterFunc,
    pub h_loop_filter_luma_mbaff: H264LoopFilterFunc,
    pub v_loop_filter_luma_intra: H264LoopFilterIntraFunc,
    pub h_loop_filter_luma_intra: H264LoopFilterIntraFunc,
    pub h_loop_filter_luma_mbaff_intra: H264LoopFilterIntraFunc,
    pub v_loop_filter_chroma: H264LoopFilterFunc,
    pub h_loop_filter_chroma: H264LoopFilterFunc,
    pub h_loop_filter_chroma_mbaff: H264LoopFilterFunc,
    pub v_loop_filter_chroma_intra: H264LoopFilterIntraFunc,
    pub h_loop_filter_chroma_intra: H264LoopFilterIntraFunc,
    pub h_loop_filter_chroma_mbaff_intra: H264LoopFilterIntraFunc,
    /// SIMD only; `NULL` in the C context.
    pub loop_filter_strength: Option<H264LoopFilterStrengthFunc>,
    pub idct_add: H264IdctFunc,
    pub idct8_add: H264IdctFunc,
    pub idct_dc_add: H264IdctFunc,
    pub idct8_dc_add: H264IdctFunc,
    pub idct_add16: H264IdctCompFunc,
    pub idct8_add4: H264IdctCompFunc,
    pub idct_add8: H264IdctComp2Func,
    pub idct_add16intra: H264IdctCompFunc,
    pub luma_dc_dequant_idct: H264LumaDcDequantFunc,
    pub chroma_dc_dequant_idct: H264ChromaDcDequantFunc,
    pub add_pixels8_clear: H264AddPixelsFunc,
    pub add_pixels4_clear: H264AddPixelsFunc,
    pub startcode_find_candidate: StartcodeFindCandidateFunc,
}

impl Default for H264DSPContext {
    fn default() -> Self {
        let mut c = Self {
            weight_pixels_tab: [
                weight_h264_pixels16_8_c,
                weight_h264_pixels8_8_c,
                weight_h264_pixels4_8_c,
                weight_h264_pixels2_8_c,
            ],
            biweight_pixels_tab: [
                biweight_h264_pixels16_8_c,
                biweight_h264_pixels8_8_c,
                biweight_h264_pixels4_8_c,
                biweight_h264_pixels2_8_c,
            ],
            v_loop_filter_luma: h264_v_loop_filter_luma_8_c,
            h_loop_filter_luma: h264_h_loop_filter_luma_8_c,
            h_loop_filter_luma_mbaff: h264_h_loop_filter_luma_mbaff_8_c,
            v_loop_filter_luma_intra: h264_v_loop_filter_luma_intra_8_c,
            h_loop_filter_luma_intra: h264_h_loop_filter_luma_intra_8_c,
            h_loop_filter_luma_mbaff_intra: h264_h_loop_filter_luma_mbaff_intra_8_c,
            v_loop_filter_chroma: h264_v_loop_filter_chroma_8_c,
            h_loop_filter_chroma: h264_h_loop_filter_chroma_8_c,
            h_loop_filter_chroma_mbaff: h264_h_loop_filter_chroma_mbaff_8_c,
            v_loop_filter_chroma_intra: h264_v_loop_filter_chroma_intra_8_c,
            h_loop_filter_chroma_intra: h264_h_loop_filter_chroma_intra_8_c,
            h_loop_filter_chroma_mbaff_intra: h264_h_loop_filter_chroma_mbaff_intra_8_c,
            loop_filter_strength: None,
            idct_add: ff_h264_idct_add_8_c,
            idct8_add: ff_h264_idct8_add_8_c,
            idct_dc_add: ff_h264_idct_dc_add_8_c,
            idct8_dc_add: ff_h264_idct8_dc_add_8_c,
            idct_add16: ff_h264_idct_add16_8_c,
            idct8_add4: ff_h264_idct8_add4_8_c,
            idct_add8: ff_h264_idct_add8_8_c,
            idct_add16intra: ff_h264_idct_add16intra_8_c,
            luma_dc_dequant_idct: ff_h264_luma_dc_dequant_idct_8_c,
            chroma_dc_dequant_idct: ff_h264_chroma_dc_dequant_idct_8_c,
            add_pixels8_clear: ff_h264_add_pixels8_8_c,
            add_pixels4_clear: ff_h264_add_pixels4_8_c,
            startcode_find_candidate: ff_startcode_find_candidate_c,
        };
        ff_h264dsp_init(&mut c, 8, 1);
        c
    }
}

/// `ff_h264dsp_init` (C reference paths only).
pub fn ff_h264dsp_init(c: &mut H264DSPContext, bit_depth: i32, chroma_format_idc: i32) {
    // SET_PIXSIZE_FUNCS(depth)
    if bit_depth > 8 && bit_depth <= 16 {
        c.luma_dc_dequant_idct = ff_h264_luma_dc_dequant_idct_16_c;
        if chroma_format_idc <= 1 {
            c.chroma_dc_dequant_idct = ff_h264_chroma_dc_dequant_idct_16_c;
        } else {
            c.chroma_dc_dequant_idct = ff_h264_chroma422_dc_dequant_idct_16_c;
        }
        c.add_pixels4_clear = ff_h264_add_pixels4_16_c;
        c.add_pixels8_clear = ff_h264_add_pixels8_16_c;
    } else {
        c.luma_dc_dequant_idct = ff_h264_luma_dc_dequant_idct_8_c;
        if chroma_format_idc <= 1 {
            c.chroma_dc_dequant_idct = ff_h264_chroma_dc_dequant_idct_8_c;
        } else {
            c.chroma_dc_dequant_idct = ff_h264_chroma422_dc_dequant_idct_8_c;
        }
        c.add_pixels4_clear = ff_h264_add_pixels4_8_c;
        c.add_pixels8_clear = ff_h264_add_pixels8_8_c;
    }

    // H264_DSP(depth)
    match bit_depth {
        9 => {
            c.idct_add = ff_h264_idct_add_9_c;
            c.idct8_add = ff_h264_idct8_add_9_c;
            c.idct_dc_add = ff_h264_idct_dc_add_9_c;
            c.idct8_dc_add = ff_h264_idct8_dc_add_9_c;
            c.idct_add16 = ff_h264_idct_add16_9_c;
            c.idct8_add4 = ff_h264_idct8_add4_9_c;
            c.idct_add16intra = ff_h264_idct_add16intra_9_c;
            c.idct_add8 = if chroma_format_idc <= 1 { ff_h264_idct_add8_9_c } else { ff_h264_idct_add8_422_9_c };
            c.weight_pixels_tab = [weight_h264_pixels16_9_c, weight_h264_pixels8_9_c, weight_h264_pixels4_9_c, weight_h264_pixels2_9_c];
            c.biweight_pixels_tab = [biweight_h264_pixels16_9_c, biweight_h264_pixels8_9_c, biweight_h264_pixels4_9_c, biweight_h264_pixels2_9_c];
            c.v_loop_filter_luma = h264_v_loop_filter_luma_9_c;
            c.h_loop_filter_luma = h264_h_loop_filter_luma_9_c;
            c.h_loop_filter_luma_mbaff = h264_h_loop_filter_luma_mbaff_9_c;
            c.v_loop_filter_luma_intra = h264_v_loop_filter_luma_intra_9_c;
            c.h_loop_filter_luma_intra = h264_h_loop_filter_luma_intra_9_c;
            c.h_loop_filter_luma_mbaff_intra = h264_h_loop_filter_luma_mbaff_intra_9_c;
            c.v_loop_filter_chroma = h264_v_loop_filter_chroma_9_c;
            c.h_loop_filter_chroma = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_9_c } else { h264_h_loop_filter_chroma422_9_c };
            c.h_loop_filter_chroma_mbaff = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_9_c } else { h264_h_loop_filter_chroma422_mbaff_9_c };
            c.v_loop_filter_chroma_intra = h264_v_loop_filter_chroma_intra_9_c;
            c.h_loop_filter_chroma_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_intra_9_c } else { h264_h_loop_filter_chroma422_intra_9_c };
            c.h_loop_filter_chroma_mbaff_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_intra_9_c } else { h264_h_loop_filter_chroma422_mbaff_intra_9_c };
        }
        10 => {
            c.idct_add = ff_h264_idct_add_10_c;
            c.idct8_add = ff_h264_idct8_add_10_c;
            c.idct_dc_add = ff_h264_idct_dc_add_10_c;
            c.idct8_dc_add = ff_h264_idct8_dc_add_10_c;
            c.idct_add16 = ff_h264_idct_add16_10_c;
            c.idct8_add4 = ff_h264_idct8_add4_10_c;
            c.idct_add16intra = ff_h264_idct_add16intra_10_c;
            c.idct_add8 = if chroma_format_idc <= 1 { ff_h264_idct_add8_10_c } else { ff_h264_idct_add8_422_10_c };
            c.weight_pixels_tab = [weight_h264_pixels16_10_c, weight_h264_pixels8_10_c, weight_h264_pixels4_10_c, weight_h264_pixels2_10_c];
            c.biweight_pixels_tab = [biweight_h264_pixels16_10_c, biweight_h264_pixels8_10_c, biweight_h264_pixels4_10_c, biweight_h264_pixels2_10_c];
            c.v_loop_filter_luma = h264_v_loop_filter_luma_10_c;
            c.h_loop_filter_luma = h264_h_loop_filter_luma_10_c;
            c.h_loop_filter_luma_mbaff = h264_h_loop_filter_luma_mbaff_10_c;
            c.v_loop_filter_luma_intra = h264_v_loop_filter_luma_intra_10_c;
            c.h_loop_filter_luma_intra = h264_h_loop_filter_luma_intra_10_c;
            c.h_loop_filter_luma_mbaff_intra = h264_h_loop_filter_luma_mbaff_intra_10_c;
            c.v_loop_filter_chroma = h264_v_loop_filter_chroma_10_c;
            c.h_loop_filter_chroma = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_10_c } else { h264_h_loop_filter_chroma422_10_c };
            c.h_loop_filter_chroma_mbaff = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_10_c } else { h264_h_loop_filter_chroma422_mbaff_10_c };
            c.v_loop_filter_chroma_intra = h264_v_loop_filter_chroma_intra_10_c;
            c.h_loop_filter_chroma_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_intra_10_c } else { h264_h_loop_filter_chroma422_intra_10_c };
            c.h_loop_filter_chroma_mbaff_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_intra_10_c } else { h264_h_loop_filter_chroma422_mbaff_intra_10_c };
        }
        12 => {
            c.idct_add = ff_h264_idct_add_12_c;
            c.idct8_add = ff_h264_idct8_add_12_c;
            c.idct_dc_add = ff_h264_idct_dc_add_12_c;
            c.idct8_dc_add = ff_h264_idct8_dc_add_12_c;
            c.idct_add16 = ff_h264_idct_add16_12_c;
            c.idct8_add4 = ff_h264_idct8_add4_12_c;
            c.idct_add16intra = ff_h264_idct_add16intra_12_c;
            c.idct_add8 = if chroma_format_idc <= 1 { ff_h264_idct_add8_12_c } else { ff_h264_idct_add8_422_12_c };
            c.weight_pixels_tab = [weight_h264_pixels16_12_c, weight_h264_pixels8_12_c, weight_h264_pixels4_12_c, weight_h264_pixels2_12_c];
            c.biweight_pixels_tab = [biweight_h264_pixels16_12_c, biweight_h264_pixels8_12_c, biweight_h264_pixels4_12_c, biweight_h264_pixels2_12_c];
            c.v_loop_filter_luma = h264_v_loop_filter_luma_12_c;
            c.h_loop_filter_luma = h264_h_loop_filter_luma_12_c;
            c.h_loop_filter_luma_mbaff = h264_h_loop_filter_luma_mbaff_12_c;
            c.v_loop_filter_luma_intra = h264_v_loop_filter_luma_intra_12_c;
            c.h_loop_filter_luma_intra = h264_h_loop_filter_luma_intra_12_c;
            c.h_loop_filter_luma_mbaff_intra = h264_h_loop_filter_luma_mbaff_intra_12_c;
            c.v_loop_filter_chroma = h264_v_loop_filter_chroma_12_c;
            c.h_loop_filter_chroma = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_12_c } else { h264_h_loop_filter_chroma422_12_c };
            c.h_loop_filter_chroma_mbaff = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_12_c } else { h264_h_loop_filter_chroma422_mbaff_12_c };
            c.v_loop_filter_chroma_intra = h264_v_loop_filter_chroma_intra_12_c;
            c.h_loop_filter_chroma_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_intra_12_c } else { h264_h_loop_filter_chroma422_intra_12_c };
            c.h_loop_filter_chroma_mbaff_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_intra_12_c } else { h264_h_loop_filter_chroma422_mbaff_intra_12_c };
        }
        14 => {
            c.idct_add = ff_h264_idct_add_14_c;
            c.idct8_add = ff_h264_idct8_add_14_c;
            c.idct_dc_add = ff_h264_idct_dc_add_14_c;
            c.idct8_dc_add = ff_h264_idct8_dc_add_14_c;
            c.idct_add16 = ff_h264_idct_add16_14_c;
            c.idct8_add4 = ff_h264_idct8_add4_14_c;
            c.idct_add16intra = ff_h264_idct_add16intra_14_c;
            c.idct_add8 = if chroma_format_idc <= 1 { ff_h264_idct_add8_14_c } else { ff_h264_idct_add8_422_14_c };
            c.weight_pixels_tab = [weight_h264_pixels16_14_c, weight_h264_pixels8_14_c, weight_h264_pixels4_14_c, weight_h264_pixels2_14_c];
            c.biweight_pixels_tab = [biweight_h264_pixels16_14_c, biweight_h264_pixels8_14_c, biweight_h264_pixels4_14_c, biweight_h264_pixels2_14_c];
            c.v_loop_filter_luma = h264_v_loop_filter_luma_14_c;
            c.h_loop_filter_luma = h264_h_loop_filter_luma_14_c;
            c.h_loop_filter_luma_mbaff = h264_h_loop_filter_luma_mbaff_14_c;
            c.v_loop_filter_luma_intra = h264_v_loop_filter_luma_intra_14_c;
            c.h_loop_filter_luma_intra = h264_h_loop_filter_luma_intra_14_c;
            c.h_loop_filter_luma_mbaff_intra = h264_h_loop_filter_luma_mbaff_intra_14_c;
            c.v_loop_filter_chroma = h264_v_loop_filter_chroma_14_c;
            c.h_loop_filter_chroma = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_14_c } else { h264_h_loop_filter_chroma422_14_c };
            c.h_loop_filter_chroma_mbaff = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_14_c } else { h264_h_loop_filter_chroma422_mbaff_14_c };
            c.v_loop_filter_chroma_intra = h264_v_loop_filter_chroma_intra_14_c;
            c.h_loop_filter_chroma_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_intra_14_c } else { h264_h_loop_filter_chroma422_intra_14_c };
            c.h_loop_filter_chroma_mbaff_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_intra_14_c } else { h264_h_loop_filter_chroma422_mbaff_intra_14_c };
        }
        _ => {
            // av_assert0(bit_depth <= 8)
            assert!(bit_depth <= 8, "ff_h264dsp_init: bit_depth {bit_depth} > 8 in default arm");
            c.idct_add = ff_h264_idct_add_8_c;
            c.idct8_add = ff_h264_idct8_add_8_c;
            c.idct_dc_add = ff_h264_idct_dc_add_8_c;
            c.idct8_dc_add = ff_h264_idct8_dc_add_8_c;
            c.idct_add16 = ff_h264_idct_add16_8_c;
            c.idct8_add4 = ff_h264_idct8_add4_8_c;
            c.idct_add16intra = ff_h264_idct_add16intra_8_c;
            c.idct_add8 = if chroma_format_idc <= 1 { ff_h264_idct_add8_8_c } else { ff_h264_idct_add8_422_8_c };
            c.weight_pixels_tab = [weight_h264_pixels16_8_c, weight_h264_pixels8_8_c, weight_h264_pixels4_8_c, weight_h264_pixels2_8_c];
            c.biweight_pixels_tab = [biweight_h264_pixels16_8_c, biweight_h264_pixels8_8_c, biweight_h264_pixels4_8_c, biweight_h264_pixels2_8_c];
            c.v_loop_filter_luma = h264_v_loop_filter_luma_8_c;
            c.h_loop_filter_luma = h264_h_loop_filter_luma_8_c;
            c.h_loop_filter_luma_mbaff = h264_h_loop_filter_luma_mbaff_8_c;
            c.v_loop_filter_luma_intra = h264_v_loop_filter_luma_intra_8_c;
            c.h_loop_filter_luma_intra = h264_h_loop_filter_luma_intra_8_c;
            c.h_loop_filter_luma_mbaff_intra = h264_h_loop_filter_luma_mbaff_intra_8_c;
            c.v_loop_filter_chroma = h264_v_loop_filter_chroma_8_c;
            c.h_loop_filter_chroma = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_8_c } else { h264_h_loop_filter_chroma422_8_c };
            c.h_loop_filter_chroma_mbaff = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_8_c } else { h264_h_loop_filter_chroma422_mbaff_8_c };
            c.v_loop_filter_chroma_intra = h264_v_loop_filter_chroma_intra_8_c;
            c.h_loop_filter_chroma_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_intra_8_c } else { h264_h_loop_filter_chroma422_intra_8_c };
            c.h_loop_filter_chroma_mbaff_intra = if chroma_format_idc <= 1 { h264_h_loop_filter_chroma_mbaff_intra_8_c } else { h264_h_loop_filter_chroma422_mbaff_intra_8_c };
        }
    }
    c.loop_filter_strength = None;
    c.startcode_find_candidate = ff_startcode_find_candidate_c;
}

// ============================================================================
// unit tests
// ============================================================================

#[cfg(test)]
#[allow(unpredictable_function_pointer_comparisons)]
mod tests {
    use super::*;

    #[test]
    fn clip_helpers() {
        // av_clip_uint8
        assert_eq!(av_clip_uint8(-1000), 0);
        assert_eq!(av_clip_uint8(-1), 0);
        assert_eq!(av_clip_uint8(0), 0);
        assert_eq!(av_clip_uint8(127), 127);
        assert_eq!(av_clip_uint8(255), 255);
        assert_eq!(av_clip_uint8(256), 255);
        assert_eq!(av_clip_uint8(1000), 255);
        // av_clip_uintp2(a, 10) saturates into [0, 1023]
        assert_eq!(av_clip_uintp2(-1, 10), 0);
        assert_eq!(av_clip_uintp2(0, 10), 0);
        assert_eq!(av_clip_uintp2(1023, 10), 1023);
        assert_eq!(av_clip_uintp2(1024, 10), 1023);
        assert_eq!(av_clip_uintp2(-1000, 10), 0);
        // clip_pixel per depth (av_clip_pixel saturates into [0, 2^bd))
        assert_eq!(clip_pixel::<8>(300), 255);
        assert_eq!(clip_pixel::<10>(1024), 1023);
        assert_eq!(clip_pixel::<14>(16384), 16383);
        assert_eq!(clip_pixel::<14>(16383), 16383);
        assert_eq!(clip_pixel::<10>(-1), 0);
    }

    #[test]
    fn context_wiring() {
        // 8-bit / 420
        let mut c = H264DSPContext::default();
        ff_h264dsp_init(&mut c, 8, 1);
        assert!(c.idct_add == ff_h264_idct_add_8_c as H264IdctFunc);
        assert!(c.idct8_add == ff_h264_idct8_add_8_c as H264IdctFunc);
        assert!(c.idct_add16 == ff_h264_idct_add16_8_c as H264IdctCompFunc);
        assert!(c.idct_add8 == ff_h264_idct_add8_8_c as H264IdctComp2Func);
        assert!(c.luma_dc_dequant_idct == ff_h264_luma_dc_dequant_idct_8_c as H264LumaDcDequantFunc);
        assert!(c.chroma_dc_dequant_idct == ff_h264_chroma_dc_dequant_idct_8_c as H264ChromaDcDequantFunc);
        assert!(c.add_pixels4_clear == ff_h264_add_pixels4_8_c as H264AddPixelsFunc);
        assert!(c.startcode_find_candidate == ff_startcode_find_candidate_c);
        assert!(c.loop_filter_strength.is_none());
        // 10-bit / 422
        let mut c = H264DSPContext::default();
        ff_h264dsp_init(&mut c, 10, 2);
        assert!(c.idct_add == ff_h264_idct_add_10_c as H264IdctFunc);
        assert!(c.idct_add8 == ff_h264_idct_add8_422_10_c as H264IdctComp2Func);
        assert!(c.chroma_dc_dequant_idct == ff_h264_chroma422_dc_dequant_idct_16_c as H264ChromaDcDequantFunc);
        assert!(c.add_pixels4_clear == ff_h264_add_pixels4_16_c as H264AddPixelsFunc);
        // 14-bit / 420
        let mut c = H264DSPContext::default();
        ff_h264dsp_init(&mut c, 14, 0);
        assert!(c.idct_add == ff_h264_idct_add_14_c as H264IdctFunc);
        assert!(c.idct_add8 == ff_h264_idct_add8_14_c as H264IdctComp2Func);
        // invalid depth panics (av_assert0(bit_depth <= 8) in the default arm)
        let mut c = H264DSPContext::default();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ff_h264dsp_init(&mut c, 15, 1);
        }));
        assert!(r.is_err(), "bit_depth 15 must panic");
    }

    /// `ff_h264_idct_add` on a DC-only block: every pixel += (D+32)>>6 and the
    /// block is zeroed.
    #[test]
    fn idct_add_dc_only() {
        // 8-bit only (the high-depth paths are covered by the oracle fixtures).
        let mut block = vec![0u8; 16 * 2];
        block[..2].copy_from_slice(&64i16.to_ne_bytes());
        let mut dst = vec![100u8; 3 * 16 + 4];
        ff_h264_idct_add_8_c(&mut dst, &mut block, 16);
        // Only the 4x4 block (cols 0..3, rows 0..3 at stride 16) is +1.
        for (i, v) in dst.iter().enumerate() {
            let in_block = (i % 16) < 4 && (i / 16) < 4;
            assert_eq!(*v, if in_block { 101 } else { 100 }, "dst[{i}]");
        }
        assert!(block.iter().all(|&v| v == 0), "block not zeroed");
    }

    /// `ff_h264_idct8_add` on a DC-only block: every pixel += (D+32)>>6.
    #[test]
    fn idct8_add_dc_only() {
        let mut block = vec![0u8; 64 * 2];
        block[..2].copy_from_slice(&64i16.to_ne_bytes());
        let mut dst = vec![100u8; 7 * 16 + 8];
        ff_h264_idct8_add_8_c(&mut dst, &mut block, 16);
        // Only the 8x8 block (cols 0..7, rows 0..7 at stride 16) is +1.
        for (i, v) in dst.iter().enumerate() {
            let in_block = (i % 16) < 8 && (i / 16) < 8;
            assert_eq!(*v, if in_block { 101 } else { 100 }, "dst[{i}]");
        }
        assert!(block.iter().all(|&v| v == 0));
    }

    /// `weight_h264_pixels16_8_c` with weight = 1<<log2_denom, offset = 0 is
    /// the identity.
    #[test]
    fn weight_identity() {
        let mut block = vec![0u8; 4 * 16 + 16];
        for (i, v) in block.iter_mut().enumerate() {
            *v = (i * 7) as u8;
        }
        let want = block.clone();
        weight_h264_pixels16_8_c(&mut block, 16, 4, 4, 16, 0);
        assert_eq!(block, want);
    }

    /// `ff_h264_add_pixels4_8_c` wraps (no clipping) and zeroes the source.
    #[test]
    fn add_pixels4_wrapping() {
        let mut dst = vec![250u8; 3 * 8 + 4];
        let mut src = vec![0u8; 16 * 2];
        // src[0] = 10 -> dst[0] = 250 + 10 = 260 -> 4 (wrap)
        src[..2].copy_from_slice(&10i16.to_ne_bytes());
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 8);
        assert_eq!(dst[0], 4);
        assert!(src.iter().all(|&v| v == 0));
    }

    /// `ff_startcode_find_candidate_c` basic cases.
    #[test]
    fn startcode_cases() {
        assert_eq!(ff_startcode_find_candidate_c(&[]), 0);
        assert_eq!(ff_startcode_find_candidate_c(&[0]), 0);
        assert_eq!(ff_startcode_find_candidate_c(&[1, 2, 0, 3]), 2);
        assert_eq!(ff_startcode_find_candidate_c(&[0xff; 8]), 8);
        assert_eq!(ff_startcode_find_candidate_c(&[0xff; 9]), 9);
        assert_eq!(ff_startcode_find_candidate_c(&[0; 16]), 0);
        let mut v = vec![0xff; 17];
        v[16] = 0;
        assert_eq!(ff_startcode_find_candidate_c(&v), 16);
    }

    /// `ff_h264_idct_add8_422` second-pass trap: it must process blocks
    /// 20..23 / 36..39 (coefficients up to 639), not 16..19 / 32..35.
    /// Set nnzc so only the second-pass block 36 is active and verify the
    /// destination at `block_offset[40]` is written while `block_offset[36]`
    /// (first-pass-only index) is not.
    #[test]
    fn idct_add8_422_second_pass_indices() {
        let stride = 64usize;
        // Non-overlapping block offsets (i * 256 bytes, > one 4x4 block span).
        let dstsz = 48 * 256 + 64;
        let mut d0 = vec![0u8; dstsz];
        let mut d1 = vec![0u8; dstsz];
        // 640 coefficients, all zero except block 36 DC = 64.
        let mut block = vec![0u8; 640 * 2];
        block[36 * 16 * 2..36 * 16 * 2 + 2].copy_from_slice(&64i16.to_ne_bytes());
        let block_offset: Vec<i32> = (0..48).map(|i| (i * 256) as i32).collect();
        let mut nnzc = vec![0u8; 120];
        // Only nnzc[scan8[40]] (= scan8[8] = 28) is set -> second pass, i=36,
        // nnzc[scan8[i+4]] = nnzc[scan8[40]].
        nnzc[SCAN8[40] as usize] = 1;
        let mut dest: [&mut [u8]; 2] = [&mut d0, &mut d1];
        ff_h264_idct_add8_422_8_c(&mut dest, &block_offset, &mut block, stride as isize, &nnzc);
        // i=36 is in the j=2 group, so the write goes to dest[j-1] = dest[1]
        // = d1 at block_offset[i+4] = block_offset[40] = 10240.  block 36
        // DC = 64 -> (64+32)>>6 = 1 added to the 4x4 block there.
        let off = 40 * 256;
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(d1[off + y * stride + x], 1, "second-pass block 36 not written to d1");
            }
        }
        // d0 must be untouched (the j=1 group, blocks 20..23, has nnzc 0).
        assert!(d0.iter().all(|&v| v == 0), "d0 unexpectedly written");
        // block_offset[36] = 9216 (first-pass-only index) must NOT be written in
        // either plane: the first pass covers 16..19 / 32..35 only.
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(d0[36 * 256 + y * stride + x], 0, "first-pass index written (d0)");
                assert_eq!(d1[36 * 256 + y * stride + x], 0, "first-pass index written (d1)");
            }
        }
        // The transformed coefficients are zeroed.
        assert!(block.iter().all(|&v| v == 0));
    }
}
