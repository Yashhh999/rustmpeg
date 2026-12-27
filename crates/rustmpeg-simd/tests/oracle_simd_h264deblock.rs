//! Exhaustive differential oracle for `rustmpeg_simd::h264deblock`.
//!
//! Oracle: a literal transcription of the C reference
//! (`libavcodec/h264dsp_template.c` + `libavcodec/h264_loopfilter.c`,
//! `FFmpeg` release/9.1).  Every SIMD path (SSE2, AVX2), the
//! runtime-dispatched entry points and the scalar fallback are compared
//! against it over lane positions, canaries, unaligned offsets, negative
//! strides, edge patterns, all `tc0`/`alpha`/`beta` combinations and all
//! tail lengths.
//!
//! The upstream asm (`libavcodec/x86/h264_deblock.asm`) and the C reference
//! process fixed blocks (luma 16 wide, chroma 8, MBAFF 8/4/2); the Rust API
//! generalizes the loop bound so the vector kernels can be exercised at
//! every tail length.  The `tc0` group pattern repeats every
//! `4 * inner_iters` pixels/rows.

use rustmpeg_simd::dispatch::{has_avx2, has_sse2};
use rustmpeg_simd::h264deblock::{
    deblock_h_chroma, deblock_h_chroma422, deblock_h_chroma422_intra,
    deblock_h_chroma422_intra_scalar, deblock_h_chroma422_mbaff,
    deblock_h_chroma422_mbaff_intra, deblock_h_chroma422_mbaff_intra_scalar,
    deblock_h_chroma422_mbaff_scalar, deblock_h_chroma422_scalar,
    deblock_h_chroma422_wide, deblock_h_chroma_intra, deblock_h_chroma_intra_avx2,
    deblock_h_chroma_intra_scalar, deblock_h_chroma_intra_sse2,
    deblock_h_chroma_intra_wide, deblock_h_chroma_mbaff,
    deblock_h_chroma_mbaff_intra, deblock_h_chroma_mbaff_intra_scalar,
    deblock_h_chroma_mbaff_scalar, deblock_h_chroma_mbaff_wide, deblock_h_chroma_scalar,
    deblock_h_chroma_sse2_inner, deblock_h_chroma_avx2_inner, deblock_h_chroma_wide,
    deblock_h_luma, deblock_h_luma_intra, deblock_h_luma_intra_avx2,
    deblock_h_luma_intra_scalar, deblock_h_luma_intra_sse2, deblock_h_luma_intra_wide,
    deblock_h_luma_mbaff, deblock_h_luma_mbaff_intra, deblock_h_luma_mbaff_intra_scalar,
    deblock_h_luma_mbaff_scalar, deblock_h_luma_mbaff_wide, deblock_h_luma_scalar,
    deblock_h_luma_sse2_inner, deblock_h_luma_avx2_inner, deblock_h_luma_wide,
    deblock_v_chroma, deblock_v_chroma_intra, deblock_v_chroma_intra_avx2,
    deblock_v_chroma_intra_scalar, deblock_v_chroma_intra_sse2,
    deblock_v_chroma_intra_wide, deblock_v_chroma_scalar, deblock_v_chroma_sse2_inner,
    deblock_v_chroma_avx2_inner, deblock_v_chroma_wide, deblock_v_luma,
    deblock_v_luma_intra, deblock_v_luma_intra_avx2, deblock_v_luma_intra_scalar,
    deblock_v_luma_intra_sse2, deblock_v_luma_intra_wide, deblock_v_luma_scalar,
    deblock_v_luma_sse2_inner, deblock_v_luma_avx2_inner, deblock_v_luma_wide,
    loop_filter_strength, loop_filter_strength_avx2, loop_filter_strength_scalar,
    loop_filter_strength_sse2, ALPHA_TABLE, BETA_TABLE, TC0_TABLE,
};

/// Large enough for every stride/width/height combination exercised below
/// with `SRC` in the middle.
const BUF_LEN: usize = 1 << 14;
const SRC: usize = 8192;
const CANARY: u8 = 0xA5;

// ---------------------------------------------------------------- oracle

/// Literal `h264_loop_filter_luma` (h264dsp_template.c, BIT_DEPTH 8),
/// generalized to `width` columns (group = 4).
fn c_v_luma_inter(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in 0..width {
        let tc_orig = tc0[(x / 4) % 4] as i32;
        if tc_orig < 0 {
            continue;
        }
        let base = base0 + x as i64;
        let p2 = buf[(base - 3 * st) as usize] as i32;
        let p1 = buf[(base - 2 * st) as usize] as i32;
        let p0 = buf[(base - st) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + st) as usize] as i32;
        let q2 = buf[(base + 2 * st) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let mut tc = tc_orig;
            let mut p1n = p1;
            let mut q1n = q1;
            if (p2 - p0).abs() < beta {
                if tc_orig != 0 {
                    p1n = p1
                        + clip(((p2 + ((p0 + q0 + 1) >> 1)) >> 1) - p1, -tc_orig, tc_orig);
                }
                tc += 1;
            }
            if (q2 - q0).abs() < beta {
                if tc_orig != 0 {
                    q1n = q1
                        + clip(((q2 + ((p0 + q0 + 1) >> 1)) >> 1) - q1, -tc_orig, tc_orig);
                }
                tc += 1;
            }
            let d = clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - 2 * st) as usize] = clip_pixel(p1n);
            buf[(base - st) as usize] = clip_pixel(p0 + d);
            buf[base as usize] = clip_pixel(q0 - d);
            buf[(base + st) as usize] = clip_pixel(q1n);
        }
    }
}

/// Literal `h264_loop_filter_luma` horizontal (xstride = 1).
fn c_h_luma_inter(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in 0..height {
        let tc_orig = tc0[(y / 4) % 4] as i32;
        if tc_orig < 0 {
            continue;
        }
        let base = base0 + y as i64 * st;
        let p2 = buf[(base - 3) as usize] as i32;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        let q2 = buf[(base + 2) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let mut tc = tc_orig;
            let mut p1n = p1;
            let mut q1n = q1;
            if (p2 - p0).abs() < beta {
                if tc_orig != 0 {
                    p1n = p1
                        + clip(((p2 + ((p0 + q0 + 1) >> 1)) >> 1) - p1, -tc_orig, tc_orig);
                }
                tc += 1;
            }
            if (q2 - q0).abs() < beta {
                if tc_orig != 0 {
                    q1n = q1
                        + clip(((q2 + ((p0 + q0 + 1) >> 1)) >> 1) - q1, -tc_orig, tc_orig);
                }
                tc += 1;
            }
            let d = clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - 2) as usize] = clip_pixel(p1n);
            buf[(base - 1) as usize] = clip_pixel(p0 + d);
            buf[base as usize] = clip_pixel(q0 - d);
            buf[(base + 1) as usize] = clip_pixel(q1n);
        }
    }
}

/// Literal `h264_loop_filter_luma_intra` (h264dsp_template.c), vertical.
fn c_v_luma_intra(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in 0..width {
        let base = base0 + x as i64;
        let p3 = buf[(base - 4 * st) as usize] as i32;
        let p2 = buf[(base - 3 * st) as usize] as i32;
        let p1 = buf[(base - 2 * st) as usize] as i32;
        let p0 = buf[(base - st) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + st) as usize] as i32;
        let q2 = buf[(base + 2 * st) as usize] as i32;
        let q3 = buf[(base + 3 * st) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            if (p0 - q0).abs() < (alpha >> 2) + 2 {
                let (p0n, p1n, p2n) = if (p2 - p0).abs() < beta {
                    (
                        (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3,
                        (p2 + p1 + p0 + q0 + 2) >> 2,
                        (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3,
                    )
                } else {
                    ((2 * p1 + p0 + q1 + 2) >> 2, p1, p2)
                };
                let (q0n, q1n, q2n) = if (q2 - q0).abs() < beta {
                    (
                        (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3,
                        (p0 + q0 + q1 + q2 + 2) >> 2,
                        (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3,
                    )
                } else {
                    ((2 * q1 + q0 + p1 + 2) >> 2, q1, q2)
                };
                buf[(base - 3 * st) as usize] = p2n as u8;
                buf[(base - 2 * st) as usize] = p1n as u8;
                buf[(base - st) as usize] = p0n as u8;
                buf[base as usize] = q0n as u8;
                buf[(base + st) as usize] = q1n as u8;
                buf[(base + 2 * st) as usize] = q2n as u8;
            } else {
                buf[(base - st) as usize] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                buf[base as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
        }
    }
}

/// Literal `h264_loop_filter_luma_intra` horizontal.
fn c_h_luma_intra(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in 0..height {
        let base = base0 + y as i64 * st;
        let p3 = buf[(base - 4) as usize] as i32;
        let p2 = buf[(base - 3) as usize] as i32;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        let q2 = buf[(base + 2) as usize] as i32;
        let q3 = buf[(base + 3) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            if (p0 - q0).abs() < (alpha >> 2) + 2 {
                let (p0n, p1n, p2n) = if (p2 - p0).abs() < beta {
                    (
                        (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3,
                        (p2 + p1 + p0 + q0 + 2) >> 2,
                        (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3,
                    )
                } else {
                    ((2 * p1 + p0 + q1 + 2) >> 2, p1, p2)
                };
                let (q0n, q1n, q2n) = if (q2 - q0).abs() < beta {
                    (
                        (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3,
                        (p0 + q0 + q1 + q2 + 2) >> 2,
                        (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3,
                    )
                } else {
                    ((2 * q1 + q0 + p1 + 2) >> 2, q1, q2)
                };
                buf[(base - 3) as usize] = p2n as u8;
                buf[(base - 2) as usize] = p1n as u8;
                buf[(base - 1) as usize] = p0n as u8;
                buf[base as usize] = q0n as u8;
                buf[(base + 1) as usize] = q1n as u8;
                buf[(base + 2) as usize] = q2n as u8;
            } else {
                buf[(base - 1) as usize] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                buf[base as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
        }
    }
}

/// Literal `h264_loop_filter_chroma` (h264dsp_template.c), vertical.
fn c_v_chroma_inter(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in 0..width {
        let tc = tc0[(x / 2) % 4] as i32;
        if tc <= 0 {
            continue;
        }
        let base = base0 + x as i64;
        let p1 = buf[(base - 2 * st) as usize] as i32;
        let p0 = buf[(base - st) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + st) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let delta = clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - st) as usize] = clip_pixel(p0 + delta);
            buf[base as usize] = clip_pixel(q0 - delta);
        }
    }
}

/// Literal `h264_loop_filter_chroma` horizontal.
fn c_h_chroma_inter(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in 0..height {
        let tc = tc0[(y / 2) % 4] as i32;
        if tc <= 0 {
            continue;
        }
        let base = base0 + y as i64 * st;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let delta = clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - 1) as usize] = clip_pixel(p0 + delta);
            buf[base as usize] = clip_pixel(q0 - delta);
        }
    }
}

/// Literal `h264_loop_filter_chroma_intra`, vertical.
fn c_v_chroma_intra(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in 0..width {
        let base = base0 + x as i64;
        let p1 = buf[(base - 2 * st) as usize] as i32;
        let p0 = buf[(base - st) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + st) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            buf[(base - st) as usize] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            buf[base as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

/// Literal `h264_loop_filter_chroma_intra` horizontal.
fn c_h_chroma_intra(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in 0..height {
        let base = base0 + y as i64 * st;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            buf[(base - 1) as usize] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            buf[base as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

/// `av_clip`.
#[inline]
fn clip(x: i32, lo: i32, hi: i32) -> i32 {
    x.clamp(lo, hi)
}

/// `av_clip_pixel`.
#[inline]
fn clip_pixel(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// Literal `check_mv` (h264_loopfilter.c).
fn c_check_mv(
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    b_idx: usize,
    bn_idx: usize,
    mvy_limit: i32,
    bidir: bool,
) -> i32 {
    let mut v = (refs[0][b_idx] != refs[0][bn_idx]) as i32;
    if v == 0 && refs[0][b_idx] != -1 {
        let dx = mv[0][b_idx][0] as i32 - mv[0][bn_idx][0] as i32;
        let dy = mv[0][b_idx][1] as i32 - mv[0][bn_idx][1] as i32;
        v = (((dx + 3) as u32) >= 7) as i32 | ((dy.abs() as i32) >= mvy_limit) as i32;
    }
    if bidir {
        if v == 0 {
            let dx = mv[1][b_idx][0] as i32 - mv[1][bn_idx][0] as i32;
            let dy = mv[1][b_idx][1] as i32 - mv[1][bn_idx][1] as i32;
            v = (refs[1][b_idx] != refs[1][bn_idx]) as i32
                | (((dx + 3) as u32) >= 7) as i32
                | ((dy.abs() as i32) >= mvy_limit) as i32;
        }
        if v != 0 {
            if (refs[0][b_idx] != refs[1][bn_idx]) | (refs[1][b_idx] != refs[0][bn_idx]) {
                return 1;
            }
            let dx0 = mv[0][b_idx][0] as i32 - mv[1][bn_idx][0] as i32;
            let dy0 = mv[0][b_idx][1] as i32 - mv[1][bn_idx][1] as i32;
            let dx1 = mv[1][b_idx][0] as i32 - mv[0][bn_idx][0] as i32;
            let dy1 = mv[1][b_idx][1] as i32 - mv[0][bn_idx][1] as i32;
            return (((dx0 + 3) as u32) >= 7) as i32
                | ((dy0.abs() as i32) >= mvy_limit) as i32
                | (((dx1 + 3) as u32) >= 7) as i32
                | ((dy1.abs() as i32) >= mvy_limit) as i32;
        }
    }
    v
}

/// Literal `ff_h264_loop_filter_strength_mmxext` (the asm algorithm with the
/// C `check_mv` oracle).  `bs[dir][edge][i]`, dir 0 = vertical.
fn c_loop_filter_strength(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: bool,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: bool,
) {
    let mvy_limit = if field { 2 } else { 4 };
    let mut edge = 0i32;
    while edge < edges {
        let mut mv_or = [0i32; 4];
        if edge & mask_mv1 == 0 {
            for i in 0..4usize {
                let loc = 12 + i + 8 * edge as usize;
                mv_or[i] = c_check_mv(refs, mv, loc, loc - 8, mvy_limit, bidir);
            }
        }
        for i in 0..4usize {
            let loc = 12 + i + 8 * edge as usize;
            let nnz_or = (nnz[loc] | nnz[loc - 8]).min(1) as i16;
            bs[1][edge as usize][i] = ((nnz_or << 1) as i16).max(mv_or[i] as i16);
        }
        edge += step;
    }
    let mut prev_mv_or = [0i32; 4];
    for edge in 0..4usize {
        let mut mv_or = prev_mv_or;
        if (edge as i32) & mask_mv0 == 0 {
            for i in 0..4usize {
                let loc = 12 + edge + 8 * i;
                mv_or[i] = c_check_mv(refs, mv, loc, loc - 1, mvy_limit, bidir);
            }
            prev_mv_or = mv_or;
        }
        for i in 0..4usize {
            let loc = 12 + edge + 8 * i;
            let nnz_or = (nnz[loc] | nnz[loc - 1]).min(1) as i16;
            bs[0][edge][i] = ((nnz_or << 1) as i16).max(mv_or[i] as i16);
        }
    }
}

// ---------------------------------------------------------------- helpers

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn fill(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 24) as u8;
    }
}

/// Lowest/highest byte offset touched by a vertical filter.
fn v_range(src: usize, stride: isize, width: usize, rows_lo: i64, rows_hi: i64) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let w = width as i64;
    let mut lo = base;
    let mut hi = base + w - 1;
    for k in rows_lo..=rows_hi {
        let d = k * st;
        lo = lo.min(base + d);
        hi = hi.max(base + d + w - 1);
    }
    (lo, hi)
}

/// Lowest/highest byte offset touched by a horizontal filter.
fn h_range(src: usize, stride: isize, height: usize, cols_lo: i64, cols_hi: i64) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let h = height as i64;
    let last = (h - 1) * st;
    let (lo_row, hi_row) = if st >= 0 { (0, last) } else { (last, 0) };
    (base + lo_row + cols_lo, base + hi_row + cols_hi)
}

fn avx2_ok() -> bool {
    has_avx2() && std::is_x86_feature_detected!("avx2")
}

fn sse2_ok() -> bool {
    has_sse2()
}

/// Fill `buf[lo..=hi]` with random bytes; the rest stays `CANARY`.
fn fill_range(buf: &mut [u8], lo: i64, hi: i64, state: &mut u32) {
    for i in lo..=hi {
        buf[i as usize] = (lcg_next(state) >> 24) as u8;
    }
}

fn assert_canary(buf: &[u8], lo: i64, hi: i64, tag: &str) {
    for i in [0usize, 1, (lo as usize).saturating_sub(1)] {
        assert_eq!(buf[i], CANARY, "{tag} canary before i={i}");
    }
    for i in [(hi as usize + 1).min(BUF_LEN - 1), BUF_LEN - 1] {
        assert_eq!(buf[i], CANARY, "{tag} canary after i={i}");
    }
}

// ---------------------------------------------------------------- checks

#[allow(clippy::too_many_arguments)]
fn check_v_luma(
    width: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    seed: u32,
) {
    if stride != 0 && width > stride.unsigned_abs() {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_v_luma_inter(&mut want, SRC, stride, alpha, beta, tc0, width);

    let mut scalar = base.clone();
    deblock_v_luma_scalar(&mut scalar, SRC, stride, alpha, beta, tc0, width);
    assert_eq!(want, scalar, "scalar v_luma w={width} s={stride}");

    let mut wide = base.clone();
    deblock_v_luma_wide(&mut wide, SRC, stride, alpha, beta, tc0, width);
    assert_eq!(want, wide, "wide v_luma w={width} s={stride}");

    if sse2_ok() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 available; range covered.
        unsafe { deblock_v_luma_sse2_inner(&mut sse2, SRC, stride, alpha, beta, tc0, width, 4) };
        assert_eq!(want, sse2, "sse2 v_luma w={width} s={stride}");
    }
    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 available; range covered.
        unsafe { deblock_v_luma_avx2_inner(&mut avx2, SRC, stride, alpha, beta, tc0, width, 4) };
        assert_eq!(want, avx2, "avx2 v_luma w={width} s={stride}");
    }
}

#[allow(clippy::too_many_arguments)]
fn check_h_luma(
    height: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    inner_iters: usize,
    seed: u32,
) {
    if stride == 0 || stride.unsigned_abs() < 8 {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    // The C reference is the same per-row code for any inner_iters; the
    // generalized tc0 group is `inner_iters`.
    c_h_luma_inter_gen(&mut want, SRC, stride, alpha, beta, tc0, height, inner_iters);

    let mut scalar = base.clone();
    h_luma_scalar_gen(&mut scalar, SRC, stride, alpha, beta, tc0, height, inner_iters);
    assert_eq!(want, scalar, "scalar h_luma h={height} s={stride}");

    let mut wide = base.clone();
    h_luma_wide_gen(&mut wide, SRC, stride, alpha, beta, tc0, height, inner_iters);
    assert_eq!(want, wide, "wide h_luma h={height} s={stride}");

    if sse2_ok() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 available; range covered.
        unsafe { deblock_h_luma_sse2_inner(&mut sse2, SRC, stride, alpha, beta, tc0, height, inner_iters) };
        assert_eq!(want, sse2, "sse2 h_luma h={height} s={stride}");
    }
    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 available; range covered.
        unsafe { deblock_h_luma_avx2_inner(&mut avx2, SRC, stride, alpha, beta, tc0, height, inner_iters) };
        assert_eq!(want, avx2, "avx2 h_luma h={height} s={stride}");
    }
}

#[allow(clippy::too_many_arguments)]
fn check_v_luma_intra(width: usize, stride: isize, alpha: i32, beta: i32, seed: u32) {
    if stride != 0 && width > stride.unsigned_abs() {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_v_luma_intra(&mut want, SRC, stride, alpha, beta, width);

    let mut scalar = base.clone();
    deblock_v_luma_intra_scalar(&mut scalar, SRC, stride, alpha, beta, width);
    assert_eq!(want, scalar, "scalar v_luma_intra w={width} s={stride}");

    let mut wide = base.clone();
    deblock_v_luma_intra_wide(&mut wide, SRC, stride, alpha, beta, width);
    assert_eq!(want, wide, "wide v_luma_intra w={width} s={stride}");

    if sse2_ok() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 available; range covered.
        unsafe { deblock_v_luma_intra_sse2(&mut sse2, SRC, stride, alpha, beta, width) };
        assert_eq!(want, sse2, "sse2 v_luma_intra w={width} s={stride}");
    }
    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 available; range covered.
        unsafe { deblock_v_luma_intra_avx2(&mut avx2, SRC, stride, alpha, beta, width) };
        assert_eq!(want, avx2, "avx2 v_luma_intra w={width} s={stride}");
    }
}

#[allow(clippy::too_many_arguments)]
fn check_h_luma_intra(height: usize, stride: isize, alpha: i32, beta: i32, seed: u32) {
    if stride == 0 || stride.unsigned_abs() < 8 {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_h_luma_intra(&mut want, SRC, stride, alpha, beta, height);

    let mut scalar = base.clone();
    deblock_h_luma_intra_scalar(&mut scalar, SRC, stride, alpha, beta, height);
    assert_eq!(want, scalar, "scalar h_luma_intra h={height} s={stride}");

    let mut wide = base.clone();
    deblock_h_luma_intra_wide(&mut wide, SRC, stride, alpha, beta, height);
    assert_eq!(want, wide, "wide h_luma_intra h={height} s={stride}");

    if sse2_ok() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 available; range covered.
        unsafe { deblock_h_luma_intra_sse2(&mut sse2, SRC, stride, alpha, beta, height) };
        assert_eq!(want, sse2, "sse2 h_luma_intra h={height} s={stride}");
    }
    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 available; range covered.
        unsafe { deblock_h_luma_intra_avx2(&mut avx2, SRC, stride, alpha, beta, height) };
        assert_eq!(want, avx2, "avx2 h_luma_intra h={height} s={stride}");
    }
}

#[allow(clippy::too_many_arguments)]
fn check_v_chroma(
    width: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    seed: u32,
) {
    if stride != 0 && width > stride.unsigned_abs() {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_v_chroma_inter(&mut want, SRC, stride, alpha, beta, tc0, width);

    let mut scalar = base.clone();
    deblock_v_chroma_scalar(&mut scalar, SRC, stride, alpha, beta, tc0, width);
    assert_eq!(want, scalar, "scalar v_chroma w={width} s={stride}");

    let mut wide = base.clone();
    deblock_v_chroma_wide(&mut wide, SRC, stride, alpha, beta, tc0, width);
    assert_eq!(want, wide, "wide v_chroma w={width} s={stride}");

    if sse2_ok() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 available; range covered.
        unsafe { deblock_v_chroma_sse2_inner(&mut sse2, SRC, stride, alpha, beta, tc0, width, 2) };
        assert_eq!(want, sse2, "sse2 v_chroma w={width} s={stride}");
    }
    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 available; range covered.
        unsafe { deblock_v_chroma_avx2_inner(&mut avx2, SRC, stride, alpha, beta, tc0, width, 2) };
        assert_eq!(want, avx2, "avx2 v_chroma w={width} s={stride}");
    }
}

#[allow(clippy::too_many_arguments)]
fn check_h_chroma(
    height: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    inner_iters: usize,
    seed: u32,
) {
    if stride == 0 || stride.unsigned_abs() < 4 {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_h_chroma_inter_gen(&mut want, SRC, stride, alpha, beta, tc0, height, inner_iters);

    let mut scalar = base.clone();
    h_chroma_scalar_gen(&mut scalar, SRC, stride, alpha, beta, tc0, height, inner_iters);
    assert_eq!(want, scalar, "scalar h_chroma h={height} s={stride}");

    let mut wide = base.clone();
    h_chroma_wide_gen(&mut wide, SRC, stride, alpha, beta, tc0, height, inner_iters);
    assert_eq!(want, wide, "wide h_chroma h={height} s={stride}");

    if sse2_ok() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 available; range covered.
        unsafe { deblock_h_chroma_sse2_inner(&mut sse2, SRC, stride, alpha, beta, tc0, height, inner_iters) };
        assert_eq!(want, sse2, "sse2 h_chroma h={height} s={stride}");
    }
    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 available; range covered.
        unsafe { deblock_h_chroma_avx2_inner(&mut avx2, SRC, stride, alpha, beta, tc0, height, inner_iters) };
        assert_eq!(want, avx2, "avx2 h_chroma h={height} s={stride}");
    }
}

#[allow(clippy::too_many_arguments)]
fn check_v_chroma_intra(width: usize, stride: isize, alpha: i32, beta: i32, seed: u32) {
    if stride != 0 && width > stride.unsigned_abs() {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_v_chroma_intra(&mut want, SRC, stride, alpha, beta, width);

    let mut scalar = base.clone();
    deblock_v_chroma_intra_scalar(&mut scalar, SRC, stride, alpha, beta, width);
    assert_eq!(want, scalar, "scalar v_chroma_intra w={width} s={stride}");

    let mut wide = base.clone();
    deblock_v_chroma_intra_wide(&mut wide, SRC, stride, alpha, beta, width);
    assert_eq!(want, wide, "wide v_chroma_intra w={width} s={stride}");

    if sse2_ok() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 available; range covered.
        unsafe { deblock_v_chroma_intra_sse2(&mut sse2, SRC, stride, alpha, beta, width) };
        assert_eq!(want, sse2, "sse2 v_chroma_intra w={width} s={stride}");
    }
    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 available; range covered.
        unsafe { deblock_v_chroma_intra_avx2(&mut avx2, SRC, stride, alpha, beta, width) };
        assert_eq!(want, avx2, "avx2 v_chroma_intra w={width} s={stride}");
    }
}

#[allow(clippy::too_many_arguments)]
fn check_h_chroma_intra(height: usize, stride: isize, alpha: i32, beta: i32, seed: u32) {
    if stride == 0 || stride.unsigned_abs() < 4 {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_h_chroma_intra(&mut want, SRC, stride, alpha, beta, height);

    let mut scalar = base.clone();
    deblock_h_chroma_intra_scalar(&mut scalar, SRC, stride, alpha, beta, height);
    assert_eq!(want, scalar, "scalar h_chroma_intra h={height} s={stride}");

    let mut wide = base.clone();
    deblock_h_chroma_intra_wide(&mut wide, SRC, stride, alpha, beta, height);
    assert_eq!(want, wide, "wide h_chroma_intra h={height} s={stride}");

    if sse2_ok() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 available; range covered.
        unsafe { deblock_h_chroma_intra_sse2(&mut sse2, SRC, stride, alpha, beta, height) };
        assert_eq!(want, sse2, "sse2 h_chroma_intra h={height} s={stride}");
    }
    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 available; range covered.
        unsafe { deblock_h_chroma_intra_avx2(&mut avx2, SRC, stride, alpha, beta, height) };
        assert_eq!(want, avx2, "avx2 h_chroma_intra h={height} s={stride}");
    }
}

// ------------------------------------------------- generalized C + wrappers

/// C luma inter horizontal with a generalized tc0 group.
fn c_h_luma_inter_gen(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in 0..height {
        let tc_orig = tc0[(y / inner_iters) % 4] as i32;
        if tc_orig < 0 {
            continue;
        }
        let base = base0 + y as i64 * st;
        let p2 = buf[(base - 3) as usize] as i32;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        let q2 = buf[(base + 2) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let mut tc = tc_orig;
            let mut p1n = p1;
            let mut q1n = q1;
            if (p2 - p0).abs() < beta {
                if tc_orig != 0 {
                    p1n = p1
                        + clip(((p2 + ((p0 + q0 + 1) >> 1)) >> 1) - p1, -tc_orig, tc_orig);
                }
                tc += 1;
            }
            if (q2 - q0).abs() < beta {
                if tc_orig != 0 {
                    q1n = q1
                        + clip(((q2 + ((p0 + q0 + 1) >> 1)) >> 1) - q1, -tc_orig, tc_orig);
                }
                tc += 1;
            }
            let d = clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - 2) as usize] = clip_pixel(p1n);
            buf[(base - 1) as usize] = clip_pixel(p0 + d);
            buf[base as usize] = clip_pixel(q0 - d);
            buf[(base + 1) as usize] = clip_pixel(q1n);
        }
    }
}

/// C chroma inter horizontal with a generalized tc0 group.
fn c_h_chroma_inter_gen(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in 0..height {
        let tc = tc0[(y / inner_iters) % 4] as i32;
        if tc <= 0 {
            continue;
        }
        let base = base0 + y as i64 * st;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let delta = clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - 1) as usize] = clip_pixel(p0 + delta);
            buf[base as usize] = clip_pixel(q0 - delta);
        }
    }
}

/// Module scalar luma inter horizontal, generalized group (delegates to the
/// public mbaff/422 scalar entry points for the upstream group sizes).
fn h_luma_scalar_gen(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    match inner_iters {
        4 => deblock_h_luma_scalar(buf, src, stride, alpha, beta, tc0, height),
        2 => deblock_h_luma_mbaff_scalar(buf, src, stride, alpha, beta, tc0, height),
        _ => panic!("bad inner_iters {inner_iters}"),
    }
}

fn h_luma_wide_gen(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    match inner_iters {
        4 => deblock_h_luma_wide(buf, src, stride, alpha, beta, tc0, height),
        2 => deblock_h_luma_mbaff_wide(buf, src, stride, alpha, beta, tc0, height),
        _ => panic!("bad inner_iters {inner_iters}"),
    }
}

fn h_chroma_scalar_gen(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    match inner_iters {
        2 => deblock_h_chroma_scalar(buf, src, stride, alpha, beta, tc0, height),
        4 => deblock_h_chroma422_scalar(buf, src, stride, alpha, beta, tc0, height),
        1 => deblock_h_chroma_mbaff_scalar(buf, src, stride, alpha, beta, tc0, height),
        _ => panic!("bad inner_iters {inner_iters}"),
    }
}

fn h_chroma_wide_gen(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    match inner_iters {
        2 => deblock_h_chroma_wide(buf, src, stride, alpha, beta, tc0, height),
        4 => deblock_h_chroma422_wide(buf, src, stride, alpha, beta, tc0, height),
        1 => deblock_h_chroma_mbaff_wide(buf, src, stride, alpha, beta, tc0, height),
        _ => panic!("bad inner_iters {inner_iters}"),
    }
}

// ---------------------------------------------------------------- tests

#[test]
fn tables_match_ffmpeg() {
    // Literal transcriptions of the release/9.1 C tables (spot-checked
    // against libavcodec/h264_loopfilter.c; the full arrays are generated
    // from the C source).
    assert_eq!(ALPHA_TABLE.len(), 156);
    assert_eq!(BETA_TABLE.len(), 156);
    assert_eq!(TC0_TABLE.len(), 156);
    assert_eq!(&ALPHA_TABLE[52..90], &[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,4,5,6,7,8,9,10,12,13,15,17,20,22,25,28,32,36,40,45,50,56]);
    assert_eq!(&BETA_TABLE[52..90], &[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,2,3,3,3,3,4,4,4,6,6,7,7,8,8,9,9,10,10,11,11]);
    assert_eq!(TC0_TABLE[52], [-1, 0, 0, 0]);
    assert_eq!(TC0_TABLE[86], [-1, 2, 2, 4]);
    assert_eq!(TC0_TABLE[100], [-1, 9, 12, 18]);
    assert_eq!(TC0_TABLE[155], [-1, 13, 17, 25]);
    assert_eq!(ALPHA_TABLE[155], 255);
    assert_eq!(BETA_TABLE[155], 18);
}

#[test]
fn v_luma_scalar_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let alphas = [0i32, 1, 4, 8, 16, 32, 64, 128, 255];
    let betas = [0i32, 1, 2, 4, 8, 16, 32, 64, 128, 255];
    let tc0s: [[i8; 4]; 8] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
        [127, -128, 25, 0],
        [4, -2, 0, 13],
    ];
    let mut seed = 0x1234_5678u32;
    for width in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc0 in tc0s {
                        seed = seed.wrapping_add(1);
                        let mut base = vec![0u8; BUF_LEN];
                        let mut st = seed;
                        fill(&mut base, &mut st);
                        let mut want = base.clone();
                        let mut got = base.clone();
                        c_v_luma_inter(&mut want, SRC, stride, alpha, beta, &tc0, width);
                        deblock_v_luma_scalar(&mut got, SRC, stride, alpha, beta, &tc0, width);
                        assert_eq!(want, got, "v_luma w={width} s={stride} a={alpha} b={beta} tc={tc0:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn h_luma_scalar_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let tc0s: [[i8; 4]; 6] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
    ];
    let mut seed = 0x9ABC_DEF0u32;
    for height in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc0 in tc0s {
                        seed = seed.wrapping_add(1);
                        let mut base = vec![0u8; BUF_LEN];
                        let mut st = seed;
                        fill(&mut base, &mut st);
                        let mut want = base.clone();
                        let mut got = base.clone();
                        c_h_luma_inter(&mut want, SRC, stride, alpha, beta, &tc0, height);
                        deblock_h_luma_scalar(&mut got, SRC, stride, alpha, beta, &tc0, height);
                        assert_eq!(want, got, "h_luma h={height} s={stride} a={alpha} b={beta} tc={tc0:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn v_luma_intra_scalar_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let alphas = [0i32, 1, 4, 8, 16, 32, 64, 128, 255];
    let betas = [0i32, 1, 2, 4, 8, 16, 32, 64, 128, 255];
    let mut seed = 0x0FED_CBA9u32;
    for width in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    seed = seed.wrapping_add(0x9E37_79B9);
                    let mut base = vec![0u8; BUF_LEN];
                    let mut st = seed;
                    fill(&mut base, &mut st);
                    let mut want = base.clone();
                    let mut got = base.clone();
                    c_v_luma_intra(&mut want, SRC, stride, alpha, beta, width);
                    deblock_v_luma_intra_scalar(&mut got, SRC, stride, alpha, beta, width);
                    assert_eq!(want, got, "v_luma_intra w={width} s={stride} a={alpha} b={beta}");
                }
            }
        }
    }
}

#[test]
fn h_luma_intra_scalar_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let mut seed = 0xDEAD_BEEFu32;
    for height in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    seed = seed.wrapping_add(0x85EB_CA6B);
                    let mut base = vec![0u8; BUF_LEN];
                    let mut st = seed;
                    fill(&mut base, &mut st);
                    let mut want = base.clone();
                    let mut got = base.clone();
                    c_h_luma_intra(&mut want, SRC, stride, alpha, beta, height);
                    deblock_h_luma_intra_scalar(&mut got, SRC, stride, alpha, beta, height);
                    assert_eq!(want, got, "h_luma_intra h={height} s={stride} a={alpha} b={beta}");
                }
            }
        }
    }
}

#[test]
fn v_chroma_scalar_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let tc0s: [[i8; 4]; 7] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
        [127, -128, 25, 0],
    ];
    let mut seed = 0xCAFE_BABEu32;
    for width in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc0 in tc0s {
                        seed = seed.wrapping_add(1);
                        let mut base = vec![0u8; BUF_LEN];
                        let mut st = seed;
                        fill(&mut base, &mut st);
                        let mut want = base.clone();
                        let mut got = base.clone();
                        c_v_chroma_inter(&mut want, SRC, stride, alpha, beta, &tc0, width);
                        deblock_v_chroma_scalar(&mut got, SRC, stride, alpha, beta, &tc0, width);
                        assert_eq!(want, got, "v_chroma w={width} s={stride} a={alpha} b={beta} tc={tc0:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn h_chroma_scalar_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let tc0s: [[i8; 4]; 6] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
    ];
    let mut seed = 0xF00D_BABEu32;
    for height in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc0 in tc0s {
                        seed = seed.wrapping_add(1);
                        let mut base = vec![0u8; BUF_LEN];
                        let mut st = seed;
                        fill(&mut base, &mut st);
                        let mut want = base.clone();
                        let mut got = base.clone();
                        c_h_chroma_inter(&mut want, SRC, stride, alpha, beta, &tc0, height);
                        deblock_h_chroma_scalar(&mut got, SRC, stride, alpha, beta, &tc0, height);
                        assert_eq!(want, got, "h_chroma h={height} s={stride} a={alpha} b={beta} tc={tc0:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn v_chroma_intra_scalar_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let mut seed = 0x7777_8888u32;
    for width in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    seed = seed.wrapping_add(1);
                    let mut base = vec![0u8; BUF_LEN];
                    let mut st = seed;
                    fill(&mut base, &mut st);
                    let mut want = base.clone();
                    let mut got = base.clone();
                    c_v_chroma_intra(&mut want, SRC, stride, alpha, beta, width);
                    deblock_v_chroma_intra_scalar(&mut got, SRC, stride, alpha, beta, width);
                    assert_eq!(want, got, "v_chroma_intra w={width} s={stride} a={alpha} b={beta}");
                }
            }
        }
    }
}

#[test]
fn h_chroma_intra_scalar_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let mut seed = 0x9999_AAAAu32;
    for height in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    seed = seed.wrapping_add(1);
                    let mut base = vec![0u8; BUF_LEN];
                    let mut st = seed;
                    fill(&mut base, &mut st);
                    let mut want = base.clone();
                    let mut got = base.clone();
                    c_h_chroma_intra(&mut want, SRC, stride, alpha, beta, height);
                    deblock_h_chroma_intra_scalar(&mut got, SRC, stride, alpha, beta, height);
                    assert_eq!(want, got, "h_chroma_intra h={height} s={stride} a={alpha} b={beta}");
                }
            }
        }
    }
}

// ------------------------------------------------------- SIMD vs C sweeps

#[test]
fn v_luma_simd_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let tc0s: [[i8; 4]; 6] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
    ];
    let mut seed = 0x1357_9BDFu32;
    for width in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc0 in tc0s {
                        seed = seed.wrapping_add(0x9E37_79B9);
                        check_v_luma(width, stride, alpha, beta, &tc0, seed);
                    }
                }
            }
        }
    }
}

#[test]
fn h_luma_simd_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let tc0s: [[i8; 4]; 6] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
    ];
    let mut seed = 0x2468_ACE0u32;
    for height in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc0 in tc0s {
                        seed = seed.wrapping_add(0x85EB_CA6B);
                        check_h_luma(height, stride, alpha, beta, &tc0, 4, seed);
                        check_h_luma(height, stride, alpha, beta, &tc0, 2, seed);
                    }
                }
            }
        }
    }
}

#[test]
fn v_luma_intra_simd_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let mut seed = 0x3579_BDF1u32;
    for width in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    seed = seed.wrapping_add(0x9E37_79B9);
                    check_v_luma_intra(width, stride, alpha, beta, seed);
                }
            }
        }
    }
}

#[test]
fn h_luma_intra_simd_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let mut seed = 0x468A_CEF2u32;
    for height in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    seed = seed.wrapping_add(0x85EB_CA6B);
                    check_h_luma_intra(height, stride, alpha, beta, seed);
                }
            }
        }
    }
}

#[test]
fn v_chroma_simd_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let tc0s: [[i8; 4]; 6] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
    ];
    let mut seed = 0x579B_DF13u32;
    for width in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc0 in tc0s {
                        seed = seed.wrapping_add(0x9E37_79B9);
                        check_v_chroma(width, stride, alpha, beta, &tc0, seed);
                    }
                }
            }
        }
    }
}

#[test]
fn h_chroma_simd_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let tc0s: [[i8; 4]; 6] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
    ];
    let mut seed = 0x68AC_EF24u32;
    for height in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc0 in tc0s {
                        seed = seed.wrapping_add(0x85EB_CA6B);
                        check_h_chroma(height, stride, alpha, beta, &tc0, 2, seed);
                        check_h_chroma(height, stride, alpha, beta, &tc0, 4, seed);
                        check_h_chroma(height, stride, alpha, beta, &tc0, 1, seed);
                    }
                }
            }
        }
    }
}

#[test]
fn v_chroma_intra_simd_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let mut seed = 0x79BD_F135u32;
    for width in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    seed = seed.wrapping_add(0x9E37_79B9);
                    check_v_chroma_intra(width, stride, alpha, beta, seed);
                }
            }
        }
    }
}

#[test]
fn h_chroma_intra_simd_matches_c() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let alphas = [0i32, 1, 8, 32, 128, 255];
    let betas = [0i32, 1, 4, 16, 64, 255];
    let mut seed = 0x8ACE_F246u32;
    for height in 0..=40usize {
        for &stride in &strides {
            for &alpha in &alphas {
                for &beta in &betas {
                    seed = seed.wrapping_add(0x85EB_CA6B);
                    check_h_chroma_intra(height, stride, alpha, beta, seed);
                }
            }
        }
    }
}

// ------------------------------------------------------- lane positions

const PATTERNS6: [(u8, u8, u8, u8, u8, u8); 16] = [
    (0, 0, 0, 0, 0, 0),
    (255, 255, 255, 255, 255, 255),
    (0, 255, 0, 255, 0, 255),
    (255, 0, 255, 0, 255, 0),
    (0, 0, 0, 255, 255, 255),
    (255, 255, 255, 0, 0, 0),
    (128, 128, 128, 128, 128, 128),
    (0, 0, 100, 101, 0, 0),
    (0, 0, 100, 100, 0, 0),
    (255, 255, 0, 1, 255, 255),
    (0, 128, 255, 127, 0, 128),
    (128, 0, 255, 1, 128, 0),
    (1, 254, 2, 253, 1, 254),
    (254, 1, 253, 2, 254, 1),
    (10, 20, 30, 40, 50, 60),
    (60, 50, 40, 30, 20, 10),
];

const PATTERNS8: [(u8, u8, u8, u8, u8, u8, u8, u8); 16] = [
    (0, 0, 0, 0, 0, 0, 0, 0),
    (255, 255, 255, 255, 255, 255, 255, 255),
    (0, 255, 0, 255, 0, 255, 0, 255),
    (255, 0, 255, 0, 255, 0, 255, 0),
    (0, 0, 0, 0, 255, 255, 255, 255),
    (255, 255, 255, 255, 0, 0, 0, 0),
    (128, 128, 128, 128, 128, 128, 128, 128),
    (0, 0, 100, 101, 101, 100, 0, 0),
    (0, 0, 100, 100, 100, 100, 0, 0),
    (255, 255, 0, 1, 1, 0, 255, 255),
    (0, 128, 255, 127, 127, 255, 128, 0),
    (128, 0, 255, 1, 1, 255, 0, 128),
    (1, 254, 2, 253, 253, 2, 254, 1),
    (254, 1, 253, 2, 2, 253, 1, 254),
    (10, 20, 30, 40, 50, 60, 70, 80),
    (80, 70, 60, 50, 40, 30, 20, 10),
];

#[test]
fn v_luma_lane_positions() {
    // width = 16: drive each column through extreme patterns so every
    // branch (mask, cond_p/cond_q, tc0 skip/zero, delta clip) is hit at
    // every lane position.
    let tc0s: [[i8; 4]; 8] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
        [127, -128, 25, 0],
        [4, -2, 0, 13],
    ];
    let mut seed = 0x55AA_55AAu32;
    for lane in 0..16usize {
        for &(p2, p1, p0, q0, q1, q2) in PATTERNS6.iter() {
            for &alpha in &[1i32, 4, 16, 64, 255] {
                for &beta in &[1i32, 2, 8, 32, 255] {
                    for tc0 in tc0s {
                        let mut base = vec![CANARY; BUF_LEN];
                        let mut st = seed
                            ^ (lane as u32)
                            ^ ((p0 as u32) << 8)
                            ^ ((q0 as u32) << 16)
                            ^ (alpha as u32)
                            ^ ((beta as u32) << 8);
                        for k in [-3i64, -2, -1, 0, 1, 2] {
                            for x in 0..16usize {
                                base[(SRC as i64 + k * 32 + x as i64) as usize] =
                                    (lcg_next(&mut st) >> 24) as u8;
                            }
                        }
                        for (k, v) in [(-3i64, p2), (-2, p1), (-1, p0), (0, q0), (1, q1), (2, q2)] {
                            base[(SRC as i64 + k * 32 + lane as i64) as usize] = v;
                        }
                        let mut want = base.clone();
                        c_v_luma_inter(&mut want, SRC, 32, alpha, beta, &tc0, 16);
                        let mut scalar = base.clone();
                        deblock_v_luma_scalar(&mut scalar, SRC, 32, alpha, beta, &tc0, 16);
                        assert_eq!(want, scalar, "lane v_luma lane={lane} a={alpha} b={beta} tc={tc0:?}");
                        let mut wide = base.clone();
                        deblock_v_luma_wide(&mut wide, SRC, 32, alpha, beta, &tc0, 16);
                        assert_eq!(want, wide, "lane wide v_luma lane={lane}");
                        if sse2_ok() {
                            let mut sse2 = base.clone();
                            // SAFETY: SSE2 available; range covered.
                            unsafe { deblock_v_luma_sse2_inner(&mut sse2, SRC, 32, alpha, beta, &tc0, 16, 4) };
                            assert_eq!(want, sse2, "lane sse2 v_luma lane={lane}");
                        }
                        if avx2_ok() {
                            let mut avx2 = base.clone();
                            // SAFETY: AVX2 available; range covered.
                            unsafe { deblock_v_luma_avx2_inner(&mut avx2, SRC, 32, alpha, beta, &tc0, 16, 4) };
                            assert_eq!(want, avx2, "lane avx2 v_luma lane={lane}");
                        }
                        seed = seed.wrapping_add(1);
                    }
                }
            }
        }
    }
}

#[test]
fn h_luma_lane_positions() {
    let tc0s: [[i8; 4]; 8] = [
        [-1, -1, -1, -1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 3, 4, 5],
        [8, 13, 17, 25],
        [-1, 0, 1, 2],
        [127, -128, 25, 0],
        [4, -2, 0, 13],
    ];
    let mut seed = 0x33CC_33CCu32;
    for lane in 0..16usize {
        for &(p2, p1, p0, q0, q1, q2) in PATTERNS6.iter() {
            for &alpha in &[1i32, 4, 16, 64, 255] {
                for &beta in &[1i32, 2, 8, 32, 255] {
                    for tc0 in tc0s {
                        let mut base = vec![CANARY; BUF_LEN];
                        let mut st = seed
                            ^ (lane as u32)
                            ^ ((p0 as u32) << 8)
                            ^ ((q0 as u32) << 16)
                            ^ (alpha as u32)
                            ^ ((beta as u32) << 8);
                        for y in 0..16usize {
                            for c in -3..=2i64 {
                                base[(SRC as i64 + y as i64 * 32 + c) as usize] =
                                    (lcg_next(&mut st) >> 24) as u8;
                            }
                        }
                        for (c, v) in [(-3i64, p2), (-2, p1), (-1, p0), (0, q0), (1, q1), (2, q2)] {
                            base[(SRC as i64 + lane as i64 * 32 + c) as usize] = v;
                        }
                        let mut want = base.clone();
                        c_h_luma_inter(&mut want, SRC, 32, alpha, beta, &tc0, 16);
                        let mut scalar = base.clone();
                        deblock_h_luma_scalar(&mut scalar, SRC, 32, alpha, beta, &tc0, 16);
                        assert_eq!(want, scalar, "lane h_luma lane={lane}");
                        let mut wide = base.clone();
                        deblock_h_luma_wide(&mut wide, SRC, 32, alpha, beta, &tc0, 16);
                        assert_eq!(want, wide, "lane wide h_luma lane={lane}");
                        if sse2_ok() {
                            let mut sse2 = base.clone();
                            // SAFETY: SSE2 available; range covered.
                            unsafe { deblock_h_luma_sse2_inner(&mut sse2, SRC, 32, alpha, beta, &tc0, 16, 4) };
                            assert_eq!(want, sse2, "lane sse2 h_luma lane={lane}");
                        }
                        if avx2_ok() {
                            let mut avx2 = base.clone();
                            // SAFETY: AVX2 available; range covered.
                            unsafe { deblock_h_luma_avx2_inner(&mut avx2, SRC, 32, alpha, beta, &tc0, 16, 4) };
                            assert_eq!(want, avx2, "lane avx2 h_luma lane={lane}");
                        }
                        seed = seed.wrapping_add(1);
                    }
                }
            }
        }
    }
}

#[test]
fn v_luma_intra_lane_positions() {
    let mut seed = 0x1122_3344u32;
    for lane in 0..16usize {
        for &(p3, p2, p1, p0, q0, q1, q2, q3) in PATTERNS8.iter() {
            for &alpha in &[1i32, 4, 16, 64, 255] {
                for &beta in &[1i32, 2, 8, 32, 255] {
                    let mut base = vec![CANARY; BUF_LEN];
                    let mut st = seed
                        ^ (lane as u32)
                        ^ ((p0 as u32) << 8)
                        ^ ((q0 as u32) << 16)
                        ^ (alpha as u32)
                        ^ ((beta as u32) << 8);
                    for k in [-4i64, -3, -2, -1, 0, 1, 2, 3] {
                        for x in 0..16usize {
                            base[(SRC as i64 + k * 32 + x as i64) as usize] =
                                (lcg_next(&mut st) >> 24) as u8;
                        }
                    }
                    for (k, v) in [
                        (-4i64, p3), (-3, p2), (-2, p1), (-1, p0), (0, q0), (1, q1), (2, q2), (3, q3),
                    ] {
                        base[(SRC as i64 + k * 32 + lane as i64) as usize] = v;
                    }
                    let mut want = base.clone();
                    c_v_luma_intra(&mut want, SRC, 32, alpha, beta, 16);
                    let mut scalar = base.clone();
                    deblock_v_luma_intra_scalar(&mut scalar, SRC, 32, alpha, beta, 16);
                    assert_eq!(want, scalar, "lane v_luma_intra lane={lane}");
                    let mut wide = base.clone();
                    deblock_v_luma_intra_wide(&mut wide, SRC, 32, alpha, beta, 16);
                    assert_eq!(want, wide, "lane wide v_luma_intra lane={lane}");
                    if sse2_ok() {
                        let mut sse2 = base.clone();
                        // SAFETY: SSE2 available; range covered.
                        unsafe { deblock_v_luma_intra_sse2(&mut sse2, SRC, 32, alpha, beta, 16) };
                        assert_eq!(want, sse2, "lane sse2 v_luma_intra lane={lane}");
                    }
                    if avx2_ok() {
                        let mut avx2 = base.clone();
                        // SAFETY: AVX2 available; range covered.
                        unsafe { deblock_v_luma_intra_avx2(&mut avx2, SRC, 32, alpha, beta, 16) };
                        assert_eq!(want, avx2, "lane avx2 v_luma_intra lane={lane}");
                    }
                    seed = seed.wrapping_add(1);
                }
            }
        }
    }
}

#[test]
fn h_luma_intra_lane_positions() {
    let mut seed = 0x5566_7788u32;
    for lane in 0..16usize {
        for &(p3, p2, p1, p0, q0, q1, q2, q3) in PATTERNS8.iter() {
            for &alpha in &[1i32, 4, 16, 64, 255] {
                for &beta in &[1i32, 2, 8, 32, 255] {
                    let mut base = vec![CANARY; BUF_LEN];
                    let mut st = seed
                        ^ (lane as u32)
                        ^ ((p0 as u32) << 8)
                        ^ ((q0 as u32) << 16)
                        ^ (alpha as u32)
                        ^ ((beta as u32) << 8);
                    for y in 0..16usize {
                        for c in -4..=3i64 {
                            base[(SRC as i64 + y as i64 * 32 + c) as usize] =
                                (lcg_next(&mut st) >> 24) as u8;
                        }
                    }
                    for (c, v) in [
                        (-4i64, p3), (-3, p2), (-2, p1), (-1, p0), (0, q0), (1, q1), (2, q2), (3, q3),
                    ] {
                        base[(SRC as i64 + lane as i64 * 32 + c) as usize] = v;
                    }
                    let mut want = base.clone();
                    c_h_luma_intra(&mut want, SRC, 32, alpha, beta, 16);
                    let mut scalar = base.clone();
                    deblock_h_luma_intra_scalar(&mut scalar, SRC, 32, alpha, beta, 16);
                    assert_eq!(want, scalar, "lane h_luma_intra lane={lane}");
                    let mut wide = base.clone();
                    deblock_h_luma_intra_wide(&mut wide, SRC, 32, alpha, beta, 16);
                    assert_eq!(want, wide, "lane wide h_luma_intra lane={lane}");
                    if sse2_ok() {
                        let mut sse2 = base.clone();
                        // SAFETY: SSE2 available; range covered.
                        unsafe { deblock_h_luma_intra_sse2(&mut sse2, SRC, 32, alpha, beta, 16) };
                        assert_eq!(want, sse2, "lane sse2 h_luma_intra lane={lane}");
                    }
                    if avx2_ok() {
                        let mut avx2 = base.clone();
                        // SAFETY: AVX2 available; range covered.
                        unsafe { deblock_h_luma_intra_avx2(&mut avx2, SRC, 32, alpha, beta, 16) };
                        assert_eq!(want, avx2, "lane avx2 h_luma_intra lane={lane}");
                    }
                    seed = seed.wrapping_add(1);
                }
            }
        }
    }
}

// ------------------------------------------------------- canary/unaligned

#[test]
fn v_canary_unaligned() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let widths = [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33];
    let offsets = [0usize, 1, 3, 7, 15];
    let mut seed = 0x7777_8888u32;
    for &stride in &strides {
        for &width in &widths {
            if stride != 0 && width > stride.unsigned_abs() {
                continue;
            }
            for &off in &offsets {
                for &alpha in &[0i32, 1, 7, 15, 31, 255] {
                    for &beta in &[0i32, 1, 7, 15, 31, 255] {
                        let tc0 = [1i8, 2, 3, 4];
                        seed = seed.wrapping_add(1);
                        let src = SRC + off;
                        let (lo, hi) = v_range(src, stride, width, -3, 2);
                        let mut base = vec![CANARY; BUF_LEN];
                        let mut st = seed;
                        fill_range(&mut base, lo, hi, &mut st);
                        let mut want = base.clone();
                        let mut wide = base.clone();
                        c_v_luma_inter(&mut want, src, stride, alpha, beta, &tc0, width);
                        deblock_v_luma_wide(&mut wide, src, stride, alpha, beta, &tc0, width);
                        assert_eq!(want, wide, "canary v_luma w={width} s={stride} off={off}");
                        assert_canary(&wide, lo, hi, "v_luma");
                    }
                }
            }
        }
    }
}

#[test]
fn h_canary_unaligned() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let heights = [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33];
    let offsets = [0usize, 1, 3, 7, 15];
    let mut seed = 0x9999_AAAAu32;
    for &stride in &strides {
        for &height in &heights {
            for &off in &offsets {
                for &alpha in &[0i32, 1, 7, 15, 31, 255] {
                    for &beta in &[0i32, 1, 7, 15, 31, 255] {
                        let tc0 = [1i8, 2, 3, 4];
                        seed = seed.wrapping_add(1);
                        let src = SRC + off;
                        let (lo, hi) = h_range(src, stride, height, -4, 3);
                        let mut base = vec![CANARY; BUF_LEN];
                        let mut st = seed;
                        fill_range(&mut base, lo, hi, &mut st);
                        let mut want = base.clone();
                        let mut wide = base.clone();
                        c_h_luma_inter(&mut want, src, stride, alpha, beta, &tc0, height);
                        deblock_h_luma_wide(&mut wide, src, stride, alpha, beta, &tc0, height);
                        assert_eq!(want, wide, "canary h_luma h={height} s={stride} off={off}");
                        assert_canary(&wide, lo, hi, "h_luma");
                    }
                }
            }
        }
    }
}

#[test]
fn v_intra_canary_unaligned() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let widths = [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33];
    let offsets = [0usize, 1, 3, 7, 15];
    let mut seed = 0xBBBB_CCCCu32;
    for &stride in &strides {
        for &width in &widths {
            if stride != 0 && width > stride.unsigned_abs() {
                continue;
            }
            for &off in &offsets {
                for &alpha in &[0i32, 1, 7, 15, 31, 255] {
                    for &beta in &[0i32, 1, 7, 15, 31, 255] {
                        seed = seed.wrapping_add(1);
                        let src = SRC + off;
                        let (lo, hi) = v_range(src, stride, width, -4, 3);
                        let mut base = vec![CANARY; BUF_LEN];
                        let mut st = seed;
                        fill_range(&mut base, lo, hi, &mut st);
                        let mut want = base.clone();
                        let mut wide = base.clone();
                        c_v_luma_intra(&mut want, src, stride, alpha, beta, width);
                        deblock_v_luma_intra_wide(&mut wide, src, stride, alpha, beta, width);
                        assert_eq!(want, wide, "canary v_luma_intra w={width} s={stride} off={off}");
                        assert_canary(&wide, lo, hi, "v_luma_intra");
                    }
                }
            }
        }
    }
}

#[test]
fn h_intra_canary_unaligned() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let heights = [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33];
    let offsets = [0usize, 1, 3, 7, 15];
    let mut seed = 0xDDDD_EEEFu32;
    for &stride in &strides {
        for &height in &heights {
            for &off in &offsets {
                for &alpha in &[0i32, 1, 7, 15, 31, 255] {
                    for &beta in &[0i32, 1, 7, 15, 31, 255] {
                        seed = seed.wrapping_add(1);
                        let src = SRC + off;
                        let (lo, hi) = h_range(src, stride, height, -4, 3);
                        let mut base = vec![CANARY; BUF_LEN];
                        let mut st = seed;
                        fill_range(&mut base, lo, hi, &mut st);
                        let mut want = base.clone();
                        let mut wide = base.clone();
                        c_h_luma_intra(&mut want, src, stride, alpha, beta, height);
                        deblock_h_luma_intra_wide(&mut wide, src, stride, alpha, beta, height);
                        assert_eq!(want, wide, "canary h_luma_intra h={height} s={stride} off={off}");
                        assert_canary(&wide, lo, hi, "h_luma_intra");
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------- edge patterns

#[test]
fn v_edge_patterns() {
    let strides = [16isize, 32, 64, -16, -32, -64, 0];
    let mut seed = 0x1111_2222u32;
    for &stride in &strides {
        for &alpha in &[0i32, 1, 8, 32, 128, 255] {
            for &beta in &[0i32, 1, 4, 16, 64, 255] {
                for pattern in 0..5usize {
                    let tc0 = [1i8, 2, 3, 4];
                    let mut base = vec![CANARY; BUF_LEN];
                    let (lo, hi) = v_range(SRC, stride, 16, -3, 2);
                    let mut st = seed.wrapping_add(pattern as u32);
                    for i in lo..=hi {
                        let idx = i as usize;
                        base[idx] = match pattern {
                            0 => 0,
                            1 => 255,
                            2 => ((i & 1) * 255) as u8,
                            3 => (i % 256) as u8,
                            _ => (lcg_next(&mut st) >> 24) as u8,
                        };
                    }
                    let mut want = base.clone();
                    let mut wide = base.clone();
                    c_v_luma_inter(&mut want, SRC, stride, alpha, beta, &tc0, 16);
                    deblock_v_luma_wide(&mut wide, SRC, stride, alpha, beta, &tc0, 16);
                    assert_eq!(want, wide, "edge v_luma pattern={pattern} s={stride}");
                    if sse2_ok() {
                        let mut sse2 = base.clone();
                        // SAFETY: SSE2 available; range covered.
                        unsafe { deblock_v_luma_sse2_inner(&mut sse2, SRC, stride, alpha, beta, &tc0, 16, 4) };
                        assert_eq!(want, sse2, "edge sse2 v_luma pattern={pattern}");
                    }
                    if avx2_ok() {
                        let mut avx2 = base.clone();
                        // SAFETY: AVX2 available; range covered.
                        unsafe { deblock_v_luma_avx2_inner(&mut avx2, SRC, stride, alpha, beta, &tc0, 16, 4) };
                        assert_eq!(want, avx2, "edge avx2 v_luma pattern={pattern}");
                    }
                }
                seed = seed.wrapping_add(1);
            }
        }
    }
}

#[test]
fn h_edge_patterns() {
    let strides = [16isize, 32, 64, -16, -32, -64];
    let mut seed = 0x3333_4444u32;
    for &stride in &strides {
        for &alpha in &[0i32, 1, 8, 32, 128, 255] {
            for &beta in &[0i32, 1, 4, 16, 64, 255] {
                for pattern in 0..5usize {
                    let tc0 = [1i8, 2, 3, 4];
                    let mut base = vec![CANARY; BUF_LEN];
                    let (lo, hi) = h_range(SRC, stride, 16, -4, 3);
                    let mut st = seed.wrapping_add(pattern as u32);
                    for i in lo..=hi {
                        let idx = i as usize;
                        base[idx] = match pattern {
                            0 => 0,
                            1 => 255,
                            2 => ((i & 1) * 255) as u8,
                            3 => (i % 256) as u8,
                            _ => (lcg_next(&mut st) >> 24) as u8,
                        };
                    }
                    let mut want = base.clone();
                    let mut wide = base.clone();
                    c_h_luma_inter(&mut want, SRC, stride, alpha, beta, &tc0, 16);
                    deblock_h_luma_wide(&mut wide, SRC, stride, alpha, beta, &tc0, 16);
                    assert_eq!(want, wide, "edge h_luma pattern={pattern} s={stride}");
                    if sse2_ok() {
                        let mut sse2 = base.clone();
                        // SAFETY: SSE2 available; range covered.
                        unsafe { deblock_h_luma_sse2_inner(&mut sse2, SRC, stride, alpha, beta, &tc0, 16, 4) };
                        assert_eq!(want, sse2, "edge sse2 h_luma pattern={pattern}");
                    }
                    if avx2_ok() {
                        let mut avx2 = base.clone();
                        // SAFETY: AVX2 available; range covered.
                        unsafe { deblock_h_luma_avx2_inner(&mut avx2, SRC, stride, alpha, beta, &tc0, 16, 4) };
                        assert_eq!(want, avx2, "edge avx2 h_luma pattern={pattern}");
                    }
                }
                seed = seed.wrapping_add(1);
            }
        }
    }
}

// ------------------------------------------------------- stride sweeps

#[test]
fn v_negative_stride() {
    let mut seed = 0xBBBB_CCCCu32;
    for stride in [-8isize, -16, -24, -32, -48, -64] {
        for width in [1usize, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33] {
            if width > stride.unsigned_abs() {
                continue;
            }
            for &alpha in &[0i32, 3, 7, 12, 16, 24, 31, 255] {
                for &beta in &[0i32, 3, 7, 12, 16, 24, 31, 255] {
                    let tc0 = [1i8, 2, 3, 4];
                    seed = seed.wrapping_add(1);
                    check_v_luma(width, stride, alpha, beta, &tc0, seed);
                }
            }
        }
    }
}

#[test]
fn h_negative_stride() {
    let mut seed = 0xDDDD_EEEFu32;
    for stride in [-8isize, -16, -24, -32, -48, -64] {
        for height in [1usize, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33] {
            for &alpha in &[0i32, 3, 7, 12, 16, 24, 31, 255] {
                for &beta in &[0i32, 3, 7, 12, 16, 24, 31, 255] {
                    let tc0 = [1i8, 2, 3, 4];
                    seed = seed.wrapping_add(1);
                    check_h_luma(height, stride, alpha, beta, &tc0, 4, seed);
                }
            }
        }
    }
}

#[test]
fn v_stride_zero() {
    // stride == 0 collapses all six rows onto one; the C reference's
    // per-column no-op (p0 == q0 etc.) must be reproduced.
    let mut seed = 0x1010_2020u32;
    for width in [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        for &alpha in &[0i32, 1, 8, 32, 255] {
            for &beta in &[0i32, 1, 4, 16, 255] {
                let tc0 = [1i8, 2, 3, 4];
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut got = base.clone();
                c_v_luma_inter(&mut want, SRC, 0, alpha, beta, &tc0, width);
                deblock_v_luma_wide(&mut got, SRC, 0, alpha, beta, &tc0, width);
                assert_eq!(want, got, "zero v_luma w={width}");
                if sse2_ok() {
                    let mut sse2 = base.clone();
                    // SAFETY: SSE2 available; range covered.
                    unsafe { deblock_v_luma_sse2_inner(&mut sse2, SRC, 0, alpha, beta, &tc0, width, 4) };
                    assert_eq!(want, sse2, "zero sse2 v_luma w={width}");
                }
                if avx2_ok() {
                    let mut avx2 = base.clone();
                    // SAFETY: AVX2 available; range covered.
                    unsafe { deblock_v_luma_avx2_inner(&mut avx2, SRC, 0, alpha, beta, &tc0, width, 4) };
                    assert_eq!(want, avx2, "zero avx2 v_luma w={width}");
                }
            }
        }
    }
}

#[test]
fn h_stride_zero_scalar_only() {
    // stride == 0 aliases every row onto the same bytes; the C reference's
    // sequential in-place passes are not idempotent, so only the scalar path
    // (which reproduces them) is tested here.
    let mut seed = 0x3030_4040u32;
    for height in [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        for &alpha in &[0i32, 1, 8, 32, 255] {
            for &beta in &[0i32, 1, 4, 16, 255] {
                let tc0 = [1i8, 2, 3, 4];
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut got = base.clone();
                c_h_luma_inter(&mut want, SRC, 0, alpha, beta, &tc0, height);
                deblock_h_luma_scalar(&mut got, SRC, 0, alpha, beta, &tc0, height);
                assert_eq!(want, got, "zero h_luma scalar h={height}");
            }
        }
    }
}

#[test]
fn v_overlapping_rows_wide_falls_back_to_scalar() {
    let mut seed = 0x1357_9BDFu32;
    for width in 1..=24usize {
        for &alpha in &[0i32, 5, 12, 31, 255] {
            for &beta in &[0i32, 5, 12, 31, 255] {
                for &stride in &[1isize, 2, 3, 4, 7, -1, -2, -3, -4, -7] {
                    let tc0 = [1i8, 2, 3, 4];
                    seed = seed.wrapping_add(1);
                    let mut base = vec![0u8; BUF_LEN];
                    let mut st = seed;
                    fill(&mut base, &mut st);
                    let mut want = base.clone();
                    let mut got = base.clone();
                    c_v_luma_inter(&mut want, SRC, stride, alpha, beta, &tc0, width);
                    deblock_v_luma_wide(&mut got, SRC, stride, alpha, beta, &tc0, width);
                    assert_eq!(want, got, "overlap v_luma w={width} s={stride}");
                }
            }
        }
    }
}

#[test]
fn h_overlapping_rows_wide_falls_back_to_scalar() {
    let mut seed = 0x2468_ACE0u32;
    for height in 1..=24usize {
        for &alpha in &[0i32, 5, 12, 31, 255] {
            for &beta in &[0i32, 5, 12, 31, 255] {
                for &stride in &[0isize, 1, 2, 3, 4, 7, -1, -2, -3, -4, -7] {
                    let tc0 = [1i8, 2, 3, 4];
                    seed = seed.wrapping_add(1);
                    let mut base = vec![0u8; BUF_LEN];
                    let mut st = seed;
                    fill(&mut base, &mut st);
                    let mut want = base.clone();
                    let mut got = base.clone();
                    c_h_luma_inter(&mut want, SRC, stride, alpha, beta, &tc0, height);
                    deblock_h_luma_wide(&mut got, SRC, stride, alpha, beta, &tc0, height);
                    assert_eq!(want, got, "overlap h_luma h={height} s={stride}");
                }
            }
        }
    }
}

#[test]
fn zero_width_noop() {
    let mut base = vec![0u8; BUF_LEN];
    let mut st = 0x5151_5151u32;
    fill(&mut base, &mut st);
    let tc0 = [1i8, 2, 3, 4];
    let got = base.clone();
    let mut got2 = base.clone();
    deblock_v_luma_scalar(&mut got2, SRC, 32, 5, 5, &tc0, 0);
    assert_eq!(got, got2);
    let mut got3 = base.clone();
    deblock_v_luma_wide(&mut got3, SRC, 32, 5, 5, &tc0, 0);
    assert_eq!(got, got3);
    if sse2_ok() {
        let mut got4 = base.clone();
        // SAFETY: SSE2 available; zero width touches nothing.
        unsafe { deblock_v_luma_sse2_inner(&mut got4, SRC, 32, 5, 5, &tc0, 0, 4) };
        assert_eq!(got, got4);
    }
    if avx2_ok() {
        let mut got5 = base.clone();
        // SAFETY: AVX2 available; zero width touches nothing.
        unsafe { deblock_v_luma_avx2_inner(&mut got5, SRC, 32, 5, 5, &tc0, 0, 4) };
        assert_eq!(got, got5);
    }
}

// ------------------------------------------------------- dispatch

#[test]
fn dispatch_matches_scalar() {
    // The fixed-size dispatched entry points must match the C reference for
    // every upstream variant (luma/chroma, inter/intra, mbaff/422).
    let mut seed = 0x8888_9999u32;
    for &stride in &[16isize, 32, 64, -16, -32, -64] {
        for &alpha in &[0i32, 1, 8, 32, 128, 255] {
            for &beta in &[0i32, 1, 4, 16, 64, 255] {
                let tc0 = [1i8, 2, 3, 4];
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);

                let mut want = base.clone();
                let mut got = base.clone();
                c_v_luma_inter(&mut want, SRC, stride, alpha, beta, &tc0, 16);
                deblock_v_luma(&mut got, SRC, stride, alpha, beta, &tc0);
                assert_eq!(want, got, "dispatch v_luma s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_luma_inter(&mut want, SRC, stride, alpha, beta, &tc0, 16);
                deblock_h_luma(&mut got, SRC, stride, alpha, beta, &tc0);
                assert_eq!(want, got, "dispatch h_luma s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_luma_inter_gen(&mut want, SRC, stride, alpha, beta, &tc0, 8, 2);
                deblock_h_luma_mbaff(&mut got, SRC, stride, alpha, beta, &tc0);
                assert_eq!(want, got, "dispatch h_luma_mbaff s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_v_luma_intra(&mut want, SRC, stride, alpha, beta, 16);
                deblock_v_luma_intra(&mut got, SRC, stride, alpha, beta);
                assert_eq!(want, got, "dispatch v_luma_intra s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_luma_intra(&mut want, SRC, stride, alpha, beta, 16);
                deblock_h_luma_intra(&mut got, SRC, stride, alpha, beta);
                assert_eq!(want, got, "dispatch h_luma_intra s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_luma_intra(&mut want, SRC, stride, alpha, beta, 8);
                deblock_h_luma_mbaff_intra(&mut got, SRC, stride, alpha, beta);
                assert_eq!(want, got, "dispatch h_luma_mbaff_intra s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_v_chroma_inter(&mut want, SRC, stride, alpha, beta, &tc0, 8);
                deblock_v_chroma(&mut got, SRC, stride, alpha, beta, &tc0);
                assert_eq!(want, got, "dispatch v_chroma s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_chroma_inter_gen(&mut want, SRC, stride, alpha, beta, &tc0, 8, 2);
                deblock_h_chroma(&mut got, SRC, stride, alpha, beta, &tc0);
                assert_eq!(want, got, "dispatch h_chroma s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_chroma_inter_gen(&mut want, SRC, stride, alpha, beta, &tc0, 16, 4);
                deblock_h_chroma422(&mut got, SRC, stride, alpha, beta, &tc0);
                assert_eq!(want, got, "dispatch h_chroma422 s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_chroma_inter_gen(&mut want, SRC, stride, alpha, beta, &tc0, 4, 1);
                deblock_h_chroma_mbaff(&mut got, SRC, stride, alpha, beta, &tc0);
                assert_eq!(want, got, "dispatch h_chroma_mbaff s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_chroma_inter_gen(&mut want, SRC, stride, alpha, beta, &tc0, 8, 2);
                deblock_h_chroma422_mbaff(&mut got, SRC, stride, alpha, beta, &tc0);
                assert_eq!(want, got, "dispatch h_chroma422_mbaff s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_v_chroma_intra(&mut want, SRC, stride, alpha, beta, 8);
                deblock_v_chroma_intra(&mut got, SRC, stride, alpha, beta);
                assert_eq!(want, got, "dispatch v_chroma_intra s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_chroma_intra(&mut want, SRC, stride, alpha, beta, 8);
                deblock_h_chroma_intra(&mut got, SRC, stride, alpha, beta);
                assert_eq!(want, got, "dispatch h_chroma_intra s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_chroma_intra(&mut want, SRC, stride, alpha, beta, 16);
                deblock_h_chroma422_intra(&mut got, SRC, stride, alpha, beta);
                assert_eq!(want, got, "dispatch h_chroma422_intra s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_chroma_intra(&mut want, SRC, stride, alpha, beta, 4);
                deblock_h_chroma_mbaff_intra(&mut got, SRC, stride, alpha, beta);
                assert_eq!(want, got, "dispatch h_chroma_mbaff_intra s={stride}");

                let mut want = base.clone();
                let mut got = base.clone();
                c_h_chroma_intra(&mut want, SRC, stride, alpha, beta, 8);
                deblock_h_chroma422_mbaff_intra(&mut got, SRC, stride, alpha, beta);
                assert_eq!(want, got, "dispatch h_chroma422_mbaff_intra s={stride}");
            }
        }
    }
}

// ------------------------------------------------------- fuzz

#[test]
fn v_fuzz_random() {
    let mut state = 0xF00D_F00Du32;
    for iter in 0..4096usize {
        let width = (lcg_next(&mut state) % 41) as usize;
        let alpha = (lcg_next(&mut state) % 256) as i32;
        let beta = (lcg_next(&mut state) % 256) as i32;
        let stride = match lcg_next(&mut state) % 9 {
            0 => 0,
            1 => 16,
            2 => 32,
            3 => 64,
            4 => 128,
            5 => -16,
            6 => -32,
            7 => -64,
            _ => -128,
        };
        let off = (lcg_next(&mut state) % 16) as usize;
        let mut tc0 = [0i8; 4];
        for t in tc0.iter_mut() {
            *t = (lcg_next(&mut state) % 28) as i8 - 1;
        }
        let src = SRC + off;
        let mut base = vec![0u8; BUF_LEN];
        for b in base.iter_mut() {
            *b = (lcg_next(&mut state) >> 24) as u8;
        }
        let mut want = base.clone();
        c_v_luma_inter(&mut want, src, stride, alpha, beta, &tc0, width);
        let mut got = base.clone();
        deblock_v_luma_wide(&mut got, src, stride, alpha, beta, &tc0, width);
        assert_eq!(want, got, "fuzz v_luma iter={iter} w={width} s={stride}");
        if stride == 0 || width <= stride.unsigned_abs() {
            if sse2_ok() {
                let mut sse = base.clone();
                // SAFETY: SSE2 available; disjoint rows; range covered.
                unsafe { deblock_v_luma_sse2_inner(&mut sse, src, stride, alpha, beta, &tc0, width, 4) };
                assert_eq!(want, sse, "fuzz sse2 v_luma iter={iter}");
            }
            if avx2_ok() {
                let mut avx = base.clone();
                // SAFETY: AVX2 available; disjoint rows; range covered.
                unsafe { deblock_v_luma_avx2_inner(&mut avx, src, stride, alpha, beta, &tc0, width, 4) };
                assert_eq!(want, avx, "fuzz avx2 v_luma iter={iter}");
            }
        }
    }
}

#[test]
fn h_fuzz_random() {
    let mut state = 0xBEEF_BEEFu32;
    for iter in 0..4096usize {
        let height = (lcg_next(&mut state) % 41) as usize;
        let alpha = (lcg_next(&mut state) % 256) as i32;
        let beta = (lcg_next(&mut state) % 256) as i32;
        let stride = match lcg_next(&mut state) % 9 {
            0 => 16,
            1 => 32,
            2 => 64,
            3 => 128,
            4 => 192,
            5 => -16,
            6 => -32,
            7 => -64,
            _ => -128,
        };
        let off = (lcg_next(&mut state) % 16) as usize;
        let mut tc0 = [0i8; 4];
        for t in tc0.iter_mut() {
            *t = (lcg_next(&mut state) % 28) as i8 - 1;
        }
        let src = SRC + off;
        let mut base = vec![0u8; BUF_LEN];
        for b in base.iter_mut() {
            *b = (lcg_next(&mut state) >> 24) as u8;
        }
        let mut want = base.clone();
        c_h_luma_inter(&mut want, src, stride, alpha, beta, &tc0, height);
        let mut got = base.clone();
        deblock_h_luma_wide(&mut got, src, stride, alpha, beta, &tc0, height);
        assert_eq!(want, got, "fuzz h_luma iter={iter} h={height} s={stride}");
        if stride.unsigned_abs() >= 8 {
            if sse2_ok() {
                let mut sse = base.clone();
                // SAFETY: SSE2 available; disjoint rows; range covered.
                unsafe { deblock_h_luma_sse2_inner(&mut sse, src, stride, alpha, beta, &tc0, height, 4) };
                assert_eq!(want, sse, "fuzz sse2 h_luma iter={iter}");
            }
            if avx2_ok() {
                let mut avx = base.clone();
                // SAFETY: AVX2 available; disjoint rows; range covered.
                unsafe { deblock_h_luma_avx2_inner(&mut avx, src, stride, alpha, beta, &tc0, height, 4) };
                assert_eq!(want, avx, "fuzz avx2 h_luma iter={iter}");
            }
        }
    }
}

// ------------------------------------------------------- loop_filter_strength

fn strength_setup(seed: u32) -> ([u8; 40], [[i8; 40]; 2], [[[i16; 2]; 40]; 2]) {
    let mut st = seed;
    let mut nnz = [0u8; 40];
    let mut refs = [[0i8; 40]; 2];
    let mut mv = [[[0i16; 2]; 40]; 2];
    for i in 0..40 {
        nnz[i] = (lcg_next(&mut st) % 17) as u8;
        refs[0][i] = (lcg_next(&mut st) % 33) as i8 - 1;
        refs[1][i] = (lcg_next(&mut st) % 33) as i8 - 1;
        mv[0][i] = [
            (lcg_next(&mut st) % 65) as i16 - 32,
            (lcg_next(&mut st) % 65) as i16 - 32,
        ];
        mv[1][i] = [
            (lcg_next(&mut st) % 65) as i16 - 32,
            (lcg_next(&mut st) % 65) as i16 - 32,
        ];
    }
    (nnz, refs, mv)
}

const BS_INIT: [[[i16; 4]; 4]; 2] = [[[-12345i16; 4]; 4]; 2];

#[allow(clippy::too_many_arguments)]
fn check_strength(
    nnz: &[u8; 40],
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: bool,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: bool,
    tag: &str,
) {
    let mut want = BS_INIT;
    c_loop_filter_strength(
        &mut want, nnz, refs, mv, bidir, edges, step, mask_mv0, mask_mv1, field,
    );
    let mut scalar = BS_INIT;
    loop_filter_strength_scalar(
        &mut scalar, nnz, refs, mv, bidir, edges, step, mask_mv0, mask_mv1, field,
    );
    assert_eq!(want, scalar, "strength scalar {tag}");
    let mut wide = BS_INIT;
    loop_filter_strength(
        &mut wide, nnz, refs, mv, bidir, edges, step, mask_mv0, mask_mv1, field,
    );
    assert_eq!(want, wide, "strength wide {tag}");
    if sse2_ok() {
        let mut sse2 = BS_INIT;
        // SAFETY: SSE2 available; fixed-size arrays.
        unsafe {
            loop_filter_strength_sse2(
                &mut sse2, nnz, refs, mv, bidir, edges, step, mask_mv0, mask_mv1, field,
            )
        };
        assert_eq!(want, sse2, "strength sse2 {tag}");
    }
    if avx2_ok() {
        let mut avx2 = BS_INIT;
        // SAFETY: AVX2 available; fixed-size arrays.
        unsafe {
            loop_filter_strength_avx2(
                &mut avx2, nnz, refs, mv, bidir, edges, step, mask_mv0, mask_mv1, field,
            )
        };
        assert_eq!(want, avx2, "strength avx2 {tag}");
    }
}

#[test]
fn strength_scalar_matches_c() {
    let mut seed = 0xA1B2_C3D4u32;
    for iter in 0..2048usize {
        seed = seed.wrapping_add(0x9E37_79B9);
        let (nnz, refs, mv) = strength_setup(seed);
        let bidir = lcg_next(&mut seed) & 1 == 1;
        let field = lcg_next(&mut seed) & 1 == 1;
        let edges = if lcg_next(&mut seed) & 1 == 1 { 1 } else { 4 };
        let step = if lcg_next(&mut seed) & 1 == 1 { 1 } else { 2 };
        let mask_mv0 = (lcg_next(&mut seed) % 4) as i32;
        let mask_mv1 = (lcg_next(&mut seed) % 4) as i32;
        let tag = format!("rand iter={iter}");
        check_strength(
            &nnz, &refs, &mv, bidir, edges, step, mask_mv0, mask_mv1, field, &tag,
        );
    }
}

#[test]
fn strength_exhaustive_refs() {
    // Exhaustive over the four reference-index values that feed check_mv
    // (ref0[b], ref0[bn], ref1[b], ref1[bn]) for both dirs, both bidir/field
    // and the mask-skip paths.  nnz = 0 so bS == check_mv; mv = 0.
    let nnz = [0u8; 40];
    let mv = [[[0i16; 2]; 40]; 2];
    for &bidir in &[false, true] {
        for &field in &[false, true] {
            for &mask_mv1 in &[0i32, 3] {
                for &mask_mv0 in &[0i32, 3] {
                    for r0a in -1i8..=2 {
                        for r0b in -1i8..=2 {
                            for r1a in -1i8..=2 {
                                for r1b in -1i8..=2 {
                                    let mut refs = [[0i8; 40]; 2];
                                    // dir=1 edge=0 i=0: loc=12, locn=4
                                    refs[0][12] = r0a;
                                    refs[0][4] = r0b;
                                    refs[1][12] = r1a;
                                    refs[1][4] = r1b;
                                    // dir=0 edge=0 i=0: loc=12, locn=11
                                    refs[0][11] = r0b;
                                    refs[1][11] = r1b;
                                    let tag = format!(
                                        "refs b={bidir} f={field} m1={mask_mv1} m0={mask_mv0} {r0a},{r0b},{r1a},{r1b}"
                                    );
                                    check_strength(
                                        &nnz, &refs, &mv, bidir, 4, 1, mask_mv0, mask_mv1, field, &tag,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn strength_mv_boundaries() {
    // Exhaustive over the mv-difference boundaries: |dx| >= 4 and
    // |dy| >= mvy_limit (2 field / 4 frame), for both lists and the
    // cross-list terms.  refs = 0 (ref0ok true, no ref diffs), nnz = 0.
    let nnz = [0u8; 40];
    let refs = [[0i8; 40]; 2];
    let vals = [-5i16, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];
    for &bidir in &[false, true] {
        for &field in &[false, true] {
            for &dx0 in &vals {
                for &dy0 in &vals {
                    let mut mv = [[[0i16; 2]; 40]; 2];
                    mv[0][12] = [dx0, dy0];
                    // dir=1 edge=0 i=0: loc=12, locn=4; dir=0: loc=12, locn=11
                    let tag = format!("mv b={bidir} f={field} d={dx0},{dy0}");
                    check_strength(&nnz, &refs, &mv, bidir, 4, 1, 0, 0, field, &tag);
                }
            }
        }
    }
}

#[test]
fn strength_bidir_cross() {
    // Cross-list mv terms: mv0[b]-mv1[bn] and mv1[b]-mv0[bn].
    let nnz = [0u8; 40];
    let refs = [[0i8; 40]; 2];
    let vals = [-5i16, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];
    for &field in &[false, true] {
        for &dx01 in &vals {
            for &dy01 in &vals {
                let mut mv = [[[0i16; 2]; 40]; 2];
                mv[0][12] = [dx01, dy01];
                let tag = format!("cross f={field} d={dx01},{dy01}");
                check_strength(&nnz, &refs, &mv, true, 4, 1, 0, 0, field, &tag);
            }
        }
    }
}

#[test]
fn strength_mask_skip() {
    // The dir=0 mask-skip reuses the previous edge's mv mask (the asm's
    // persistent m0 register); the dir=1 skip zeroes it.  Sweep edges/step/
    // masks with random data to exercise both.
    let mut seed = 0xB16B_00B5u32;
    for iter in 0..512usize {
        seed = seed.wrapping_add(0x9E37_79B9);
        let (nnz, refs, mv) = strength_setup(seed);
        let bidir = lcg_next(&mut seed) & 1 == 1;
        let field = lcg_next(&mut seed) & 1 == 1;
        let edges = if lcg_next(&mut seed) & 1 == 1 { 1 } else { 4 };
        let step = if lcg_next(&mut seed) & 1 == 1 { 1 } else { 2 };
        for &mask_mv0 in &[0i32, 1, 2, 3] {
            for &mask_mv1 in &[0i32, 1, 2, 3] {
                let tag = format!(
                    "mask iter={iter} e={edges} st={step} m0={mask_mv0} m1={mask_mv1}"
                );
                check_strength(
                    &nnz, &refs, &mv, bidir, edges, step, mask_mv0, mask_mv1, field, &tag,
                );
            }
        }
    }
}

#[test]
fn strength_nnz_dominance() {
    // nnz != 0 forces bS = 2 regardless of the mv/ref check.
    let refs = [[0i8; 40]; 2];
    let mv = [[[0i16; 2]; 40]; 2];
    for &bidir in &[false, true] {
        for &field in &[false, true] {
            for &val in &[1u8, 2, 16, 255] {
                let mut nnz = [0u8; 40];
                nnz[12] = val;
                nnz[4] = val;
                nnz[11] = val;
                let tag = format!("nnz b={bidir} f={field} v={val}");
                check_strength(&nnz, &refs, &mv, bidir, 4, 1, 0, 0, field, &tag);
            }
        }
    }
}

#[test]
fn strength_ref_minus_one_guard() {
    // The C check_mv guards the list0 mv check with ref0[b] != -1.  With
    // ref0[b] == -1 and a nonzero mv0 diff, the C result is 0 (the asm's
    // simplified mask would be 1); the scalar oracle must follow the C.
    let nnz = [0u8; 40];
    let mut refs = [[0i8; 40]; 2];
    let mut mv = [[[0i16; 2]; 40]; 2];
    refs[0][12] = -1;
    refs[0][4] = 0;
    mv[0][12] = [10, 10];
    mv[0][4] = [0, 0];
    for &bidir in &[false, true] {
        for &field in &[false, true] {
            let tag = format!("ref-1 b={bidir} f={field}");
            check_strength(&nnz, &refs, &mv, bidir, 4, 1, 0, 0, field, &tag);
        }
    }
}

#[test]
fn strength_step_two() {
    // step == 2 visits every other dir=1 edge.
    let mut seed = 0xC0FF_EE00u32;
    for iter in 0..256usize {
        seed = seed.wrapping_add(0x9E37_79B9);
        let (nnz, refs, mv) = strength_setup(seed);
        let bidir = lcg_next(&mut seed) & 1 == 1;
        let field = lcg_next(&mut seed) & 1 == 1;
        for &mask_mv1 in &[0i32, 3] {
            let tag = format!("step2 iter={iter}");
            check_strength(&nnz, &refs, &mv, bidir, 4, 2, 0, mask_mv1, field, &tag);
        }
    }
}

#[test]
fn sse2_and_avx2_agree() {
    // Direct SSE2 vs AVX2 comparison for the strength kernel.
    if !sse2_ok() || !avx2_ok() {
        return;
    }
    let mut seed = 0x7777_1234u32;
    for iter in 0..1024usize {
        seed = seed.wrapping_add(1);
        let (nnz, refs, mv) = strength_setup(seed);
        let bidir = lcg_next(&mut seed) & 1 == 1;
        let field = lcg_next(&mut seed) & 1 == 1;
        let edges = if lcg_next(&mut seed) & 1 == 1 { 1 } else { 4 };
        let step = if lcg_next(&mut seed) & 1 == 1 { 1 } else { 2 };
        let mask_mv0 = (lcg_next(&mut seed) % 4) as i32;
        let mask_mv1 = (lcg_next(&mut seed) % 4) as i32;
        let mut sse2 = BS_INIT;
        let mut avx2 = BS_INIT;
        // SAFETY: both features are available; fixed-size arrays.
        unsafe {
            loop_filter_strength_sse2(
                &mut sse2, &nnz, &refs, &mv, bidir, edges, step, mask_mv0, mask_mv1, field,
            );
            loop_filter_strength_avx2(
                &mut avx2, &nnz, &refs, &mv, bidir, edges, step, mask_mv0, mask_mv1, field,
            );
        }
        assert_eq!(sse2, avx2, "strength sse2/avx2 iter={iter}");
    }
}

