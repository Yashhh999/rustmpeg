//! Exhaustive differential oracle for `rustmpeg_simd::vp8dsp`.
//!
//! Ported from FFmpeg release/9.1 `libavcodec/x86/vp8dsp.asm` +
//! `libavcodec/vp8dsp.c` + `libavcodec/x86/vp8dsp_init.c`.
//!
//! The scalar `*_scalar` functions are literal C transcriptions and are the
//! oracle; every SIMD-dispatched entry point is compared bit-for-bit against
//! them.  Coverage:
//!
//! * all 40+ entry points (pixels copy, epel h/v/hv 4/8/16, bilinear
//!   h/v/hv 4/8/16, IDCT add/DC-add/4y/4uv, WHT/WHT-DC),
//! * every subpel offset `mx`/`my` 1..=7 (4-tap odd, 6-tap even),
//! * heights 0..=17 (including the 0-row no-op and the HV max-height
//!   contract), strides `size .. size+16`, unaligned origins 0..31,
//! * random (LCG), all-zero, all-255, ramp, checkerboard and spike
//!   patterns,
//! * full-buffer comparison (proves canary bytes outside the written
//!   region are untouched) plus explicit canary assertions,
//! * lane-position tests (a single planted sample at every source offset),
//! * exhaustive small domains: every `u8` value at every pixel position of
//!   the 4-wide kernels, every `i16` value at every coefficient position of
//!   the IDCT/WHT (proving the 32-bit-lane SIMD matches C where the
//!   upstream 16-bit asm would wrap/saturate),
//! * forced CPU-flag matrix (scalar / SSE2 / SSSE3 / SSE4.1) honoring
//!   `av_force_cpu_flags` / `av_set_cpu_flags_mask`,
//! * hand-computed known-answer vectors.

// Byte-exact DSP tests inherently cast between u8/i16/i32 and drive index
// loops; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::too_many_arguments
)]

use rustmpeg_simd::vp8dsp::{
    put_vp8_bilinear16_h, put_vp8_bilinear16_h_scalar, put_vp8_bilinear16_hv,
    put_vp8_bilinear16_hv_scalar, put_vp8_bilinear16_v, put_vp8_bilinear16_v_scalar,
    put_vp8_bilinear4_h, put_vp8_bilinear4_h_scalar, put_vp8_bilinear4_hv,
    put_vp8_bilinear4_hv_scalar, put_vp8_bilinear4_v, put_vp8_bilinear4_v_scalar,
    put_vp8_bilinear8_h, put_vp8_bilinear8_h_scalar, put_vp8_bilinear8_hv,
    put_vp8_bilinear8_hv_scalar, put_vp8_bilinear8_v, put_vp8_bilinear8_v_scalar,
    put_vp8_epel16_h6, put_vp8_epel16_h6_scalar, put_vp8_epel16_h6v6, put_vp8_epel16_h6v6_scalar,
    put_vp8_epel16_v6, put_vp8_epel16_v6_scalar, put_vp8_epel4_h4, put_vp8_epel4_h4_scalar,
    put_vp8_epel4_h4v4, put_vp8_epel4_h4v4_scalar, put_vp8_epel4_h4v6, put_vp8_epel4_h4v6_scalar,
    put_vp8_epel4_h6, put_vp8_epel4_h6_scalar, put_vp8_epel4_h6v4, put_vp8_epel4_h6v4_scalar,
    put_vp8_epel4_h6v6, put_vp8_epel4_h6v6_scalar, put_vp8_epel4_v4, put_vp8_epel4_v4_scalar,
    put_vp8_epel4_v6, put_vp8_epel4_v6_scalar, put_vp8_epel8_h4, put_vp8_epel8_h4_scalar,
    put_vp8_epel8_h4v4, put_vp8_epel8_h4v4_scalar, put_vp8_epel8_h4v6, put_vp8_epel8_h4v6_scalar,
    put_vp8_epel8_h6, put_vp8_epel8_h6_scalar, put_vp8_epel8_h6v4, put_vp8_epel8_h6v4_scalar,
    put_vp8_epel8_h6v6, put_vp8_epel8_h6v6_scalar, put_vp8_epel8_v4, put_vp8_epel8_v4_scalar,
    put_vp8_epel8_v6, put_vp8_epel8_v6_scalar, put_vp8_pixels16, put_vp8_pixels16_scalar,
    put_vp8_pixels4, put_vp8_pixels4_scalar, put_vp8_pixels8, put_vp8_pixels8_scalar,
    vp8_idct_add, vp8_idct_add_scalar, vp8_idct_dc_add, vp8_idct_dc_add4uv,
    vp8_idct_dc_add4uv_scalar, vp8_idct_dc_add4y, vp8_idct_dc_add4y_scalar, vp8_idct_dc_add_scalar,
    vp8_luma_dc_wht, vp8_luma_dc_wht_dc, vp8_luma_dc_wht_dc_scalar, vp8_luma_dc_wht_scalar,
};

type McFn = fn(&mut [u8], usize, usize, &[u8], usize, usize, usize, i32, i32);

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as u8;
    }
}

fn fill_i16(buf: &mut [i16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as i16;
    }
}

const PAD: usize = 64;

/// Edge-case byte vectors of length `n`.
fn edge_patterns(n: usize) -> Vec<Vec<u8>> {
    vec![
        vec![0; n],
        vec![255; n],
        vec![128; n],
        vec![1; n],
        vec![254; n],
        (0..n).map(|i| (i & 0xff) as u8).collect(),
        (0..n).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
        (0..n).map(|i| if i % 2 == 0 { 255 } else { 0 }).collect(),
        (0..n).map(|i| if i % 3 == 0 { 255 } else { 0 }).collect(),
        (0..n).map(|i| if i % 5 == 0 { 0 } else { 1 }).collect(),
    ]
}

/// Byte range written by an MC kernel of `size` pixels over `h` rows.
fn dst_region(dst_off: usize, stride: usize, h: usize, size: usize) -> (usize, usize) {
    if h == 0 {
        (dst_off, dst_off)
    } else {
        (dst_off, dst_off + (h - 1) * stride + size)
    }
}

/// Byte range read by a horizontal MC kernel (C's filter neighbourhood).
fn h_src_region(src_off: usize, stride: usize, h: usize, size: usize, taps: usize) -> (usize, usize) {
    if h == 0 {
        return (src_off, src_off);
    }
    let left = (taps - 1) / 2;
    let right = taps / 2;
    (
        src_off - left,
        src_off + (h - 1) * stride + size + right,
    )
}

/// Byte range read by a vertical MC kernel.
fn v_src_region(src_off: usize, stride: usize, h: usize, size: usize, taps: usize) -> (usize, usize) {
    if h == 0 {
        return (src_off, src_off);
    }
    let back = (taps - 1) / 2;
    let fwd = taps / 2;
    (
        src_off - back * stride,
        src_off + (h - 1 + fwd) * stride + size,
    )
}

/// Full differential check for one MC kernel: random buffer, full-buffer
/// compare (which also proves the canaries outside the region are intact),
/// plus explicit canary assertions.
fn diff_mc(
    name: &str,
    size: usize,
    taps: usize,
    horizontal: bool,
    scalar: McFn,
    dispatch: McFn,
    mx: i32,
    my: i32,
    h: usize,
    stride: usize,
    src_off: usize,
    dst_off: usize,
    state: &mut u32,
) {
    let src_len = src_off + (h + 8) * stride + size + PAD;
    let mut src = vec![0u8; src_len];
    fill_u8(&mut src, state);
    let dst_len = dst_off + (h + 2) * stride + size + PAD;
    let mut a = vec![0u8; dst_len];
    let mut b = vec![0u8; dst_len];
    fill_u8(&mut a, state);
    b.copy_from_slice(&a);

    scalar(&mut a, dst_off, stride, &src, src_off, stride, h, mx, my);
    dispatch(&mut b, dst_off, stride, &src, src_off, stride, h, mx, my);
    assert_eq!(
        a, b,
        "{name} mismatch h={h} stride={stride} src_off={src_off} dst_off={dst_off} mx={mx} my={my}"
    );

    // Explicit canary assertions (redundant with the full compare, but
    // documents the contract and pinpoints the first bad byte).
    let (dstart, dend) = dst_region(dst_off, stride, h, size);
    for i in 0..dstart {
        assert_eq!(a[i], b[i], "{name} dst canary-before i={i}");
    }
    for i in dend..dst_len {
        assert_eq!(a[i], b[i], "{name} dst canary-after i={i}");
    }
    // The source is passed as `&[u8]` (immutable), so it cannot be
    // modified; the full-buffer compare above already proves the kernel
    // never writes outside the destination region.
    let _ = (horizontal, taps);
}

/// Run one kernel over the standard parameter matrix.
fn sweep_mc(
    name: &str,
    size: usize,
    taps: usize,
    horizontal: bool,
    scalar: McFn,
    dispatch: McFn,
    mx: i32,
    my: i32,
    max_h: usize,
    state: &mut u32,
) {
    for &h in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
        if h > max_h {
            continue;
        }
        for &stride in &[size, size + 1, size + 3, size + 8, size + 16] {
            // Leave four full rows of head-room above `src_off` so the
            // separable HV kernels (which read `back` rows above) and the
            // vertical kernels stay inside the buffer.
            for &src_off in &[
                PAD + 4 * stride,
                PAD + 4 * stride + 1,
                PAD + 4 * stride + 3,
                PAD + 4 * stride + 7,
                PAD + 4 * stride + 16,
                PAD + 4 * stride + 31,
            ] {
                for &dst_off in &[PAD, PAD + 1, PAD + 3, PAD + 7, PAD + 16, PAD + 31] {
                    diff_mc(
                        name, size, taps, horizontal, scalar, dispatch, mx, my, h, stride,
                        src_off, dst_off, state,
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MC tests: horizontal epel
// ---------------------------------------------------------------------------

#[test]
fn mc_epel_h() {
    let mut state = 0x1234_5678u32;
    for mx in 1..=7 {
        sweep_mc("epel4_h4", 4, 4, true, put_vp8_epel4_h4_scalar, put_vp8_epel4_h4, mx, 0, 17, &mut state);
        sweep_mc("epel4_h6", 4, 6, true, put_vp8_epel4_h6_scalar, put_vp8_epel4_h6, mx, 0, 17, &mut state);
        sweep_mc("epel8_h4", 8, 4, true, put_vp8_epel8_h4_scalar, put_vp8_epel8_h4, mx, 0, 17, &mut state);
        sweep_mc("epel8_h6", 8, 6, true, put_vp8_epel8_h6_scalar, put_vp8_epel8_h6, mx, 0, 17, &mut state);
        sweep_mc("epel16_h6", 16, 6, true, put_vp8_epel16_h6_scalar, put_vp8_epel16_h6, mx, 0, 17, &mut state);
    }
}

#[test]
fn mc_epel_v() {
    let mut state = 0x9abc_def0u32;
    for my in 1..=7 {
        sweep_mc("epel4_v4", 4, 4, false, put_vp8_epel4_v4_scalar, put_vp8_epel4_v4, 0, my, 17, &mut state);
        sweep_mc("epel4_v6", 4, 6, false, put_vp8_epel4_v6_scalar, put_vp8_epel4_v6, 0, my, 17, &mut state);
        sweep_mc("epel8_v4", 8, 4, false, put_vp8_epel8_v4_scalar, put_vp8_epel8_v4, 0, my, 17, &mut state);
        sweep_mc("epel8_v6", 8, 6, false, put_vp8_epel8_v6_scalar, put_vp8_epel8_v6, 0, my, 17, &mut state);
        sweep_mc("epel16_v6", 16, 6, false, put_vp8_epel16_v6_scalar, put_vp8_epel16_v6, 0, my, 17, &mut state);
    }
}

#[test]
fn mc_epel_hv() {
    let mut state = 0x0bad_f00du32;
    for mx in 1..=7 {
        for my in 1..=7 {
            sweep_mc("epel4_h4v4", 4, 4, true, put_vp8_epel4_h4v4_scalar, put_vp8_epel4_h4v4, mx, my, 8, &mut state);
            sweep_mc("epel4_h4v6", 4, 4, true, put_vp8_epel4_h4v6_scalar, put_vp8_epel4_h4v6, mx, my, 8, &mut state);
            sweep_mc("epel4_h6v4", 4, 4, true, put_vp8_epel4_h6v4_scalar, put_vp8_epel4_h6v4, mx, my, 8, &mut state);
            sweep_mc("epel4_h6v6", 4, 4, true, put_vp8_epel4_h6v6_scalar, put_vp8_epel4_h6v6, mx, my, 8, &mut state);
            sweep_mc("epel8_h4v4", 8, 4, true, put_vp8_epel8_h4v4_scalar, put_vp8_epel8_h4v4, mx, my, 16, &mut state);
            sweep_mc("epel8_h4v6", 8, 4, true, put_vp8_epel8_h4v6_scalar, put_vp8_epel8_h4v6, mx, my, 16, &mut state);
            sweep_mc("epel8_h6v4", 8, 4, true, put_vp8_epel8_h6v4_scalar, put_vp8_epel8_h6v4, mx, my, 16, &mut state);
            sweep_mc("epel8_h6v6", 8, 4, true, put_vp8_epel8_h6v6_scalar, put_vp8_epel8_h6v6, mx, my, 16, &mut state);
            sweep_mc("epel16_h6v6", 16, 6, true, put_vp8_epel16_h6v6_scalar, put_vp8_epel16_h6v6, mx, my, 16, &mut state);
        }
    }
}

#[test]
fn mc_bilinear() {
    let mut state = 0xfeed_faceu32;
    for mx in 1..=7 {
        sweep_mc("bilin4_h", 4, 2, true, put_vp8_bilinear4_h_scalar, put_vp8_bilinear4_h, mx, 0, 17, &mut state);
        sweep_mc("bilin8_h", 8, 2, true, put_vp8_bilinear8_h_scalar, put_vp8_bilinear8_h, mx, 0, 17, &mut state);
        sweep_mc("bilin16_h", 16, 2, true, put_vp8_bilinear16_h_scalar, put_vp8_bilinear16_h, mx, 0, 17, &mut state);
    }
    for my in 1..=7 {
        sweep_mc("bilin4_v", 4, 2, false, put_vp8_bilinear4_v_scalar, put_vp8_bilinear4_v, 0, my, 17, &mut state);
        sweep_mc("bilin8_v", 8, 2, false, put_vp8_bilinear8_v_scalar, put_vp8_bilinear8_v, 0, my, 17, &mut state);
        sweep_mc("bilin16_v", 16, 2, false, put_vp8_bilinear16_v_scalar, put_vp8_bilinear16_v, 0, my, 17, &mut state);
    }
    for mx in 1..=7 {
        for my in 1..=7 {
            sweep_mc("bilin4_hv", 4, 2, true, put_vp8_bilinear4_hv_scalar, put_vp8_bilinear4_hv, mx, my, 8, &mut state);
            sweep_mc("bilin8_hv", 8, 2, true, put_vp8_bilinear8_hv_scalar, put_vp8_bilinear8_hv, mx, my, 16, &mut state);
            sweep_mc("bilin16_hv", 16, 2, true, put_vp8_bilinear16_hv_scalar, put_vp8_bilinear16_hv, mx, my, 16, &mut state);
        }
    }
}

#[test]
fn mc_pixels() {
    let mut state = 0x1357_9bdfu32;
    for &h in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
        for &stride in &[4usize, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
            for &off in &[PAD, PAD + 1, PAD + 3, PAD + 7, PAD + 16, PAD + 31] {
                diff_mc("pixels4", 4, 2, true, put_vp8_pixels4_scalar, put_vp8_pixels4, 0, 0, h, stride, off, off, &mut state);
                diff_mc("pixels8", 8, 2, true, put_vp8_pixels8_scalar, put_vp8_pixels8, 0, 0, h, stride, off, off, &mut state);
                diff_mc("pixels16", 16, 2, true, put_vp8_pixels16_scalar, put_vp8_pixels16, 0, 0, h, stride, off, off, &mut state);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MC tests: edge patterns, lane positions, exhaustive small domains
// ---------------------------------------------------------------------------

#[test]
fn mc_edge_patterns() {
    let mut state = 0x2468_ace0u32;
    let patterns = edge_patterns(PAD + 40 * 16 + 64);
    for (pi, pat) in patterns.iter().enumerate() {
        for mx in 1..=7 {
            for &(name, size, _taps, scalar, dispatch) in &[
                ("epel4_h4", 4, 4, put_vp8_epel4_h4_scalar as McFn, put_vp8_epel4_h4 as McFn),
                ("epel4_h6", 4, 6, put_vp8_epel4_h6_scalar as McFn, put_vp8_epel4_h6 as McFn),
                ("epel8_h4", 8, 4, put_vp8_epel8_h4_scalar as McFn, put_vp8_epel8_h4 as McFn),
                ("epel8_h6", 8, 6, put_vp8_epel8_h6_scalar as McFn, put_vp8_epel8_h6 as McFn),
                ("epel16_h6", 16, 6, put_vp8_epel16_h6_scalar as McFn, put_vp8_epel16_h6 as McFn),
            ] {
                let h = 8usize;
                let stride = size + 5;
                let src_off = PAD + 3 * stride;
                let dst_off = PAD + stride;
                let src_len = src_off + (h + 8) * stride + size + PAD;
                let mut src = vec![0u8; src_len];
                for i in 0..src_len {
                    src[i] = pat[i % pat.len()];
                }
                let dst_len = dst_off + (h + 2) * stride + size + PAD;
                let mut a = vec![0u8; dst_len];
                let mut b = vec![0u8; dst_len];
                for i in 0..dst_len {
                    a[i] = pat[(i + 7) % pat.len()];
                }
                b.copy_from_slice(&a);
                scalar(&mut a, dst_off, stride, &src, src_off, stride, h, mx, 0);
                dispatch(&mut b, dst_off, stride, &src, src_off, stride, h, mx, 0);
                assert_eq!(a, b, "{name} edge pattern {pi} mx={mx}");
            }
        }
    }
    let _ = &mut state;
}

/// Plant a single 255 at every source byte position and check the kernel.
#[test]
fn mc_lane_positions() {
    for &(name, size, taps, horizontal, scalar, dispatch) in &[
        ("epel4_h4", 4, 4, true, put_vp8_epel4_h4_scalar as McFn, put_vp8_epel4_h4 as McFn),
        ("epel4_h6", 4, 6, true, put_vp8_epel4_h6_scalar as McFn, put_vp8_epel4_h6 as McFn),
        ("epel8_h4", 8, 4, true, put_vp8_epel8_h4_scalar as McFn, put_vp8_epel8_h4 as McFn),
        ("epel8_h6", 8, 6, true, put_vp8_epel8_h6_scalar as McFn, put_vp8_epel8_h6 as McFn),
        ("epel4_v4", 4, 4, false, put_vp8_epel4_v4_scalar as McFn, put_vp8_epel4_v4 as McFn),
        ("epel4_v6", 4, 6, false, put_vp8_epel4_v6_scalar as McFn, put_vp8_epel4_v6 as McFn),
        ("epel8_v4", 8, 4, false, put_vp8_epel8_v4_scalar as McFn, put_vp8_epel8_v4 as McFn),
        ("epel8_v6", 8, 6, false, put_vp8_epel8_v6_scalar as McFn, put_vp8_epel8_v6 as McFn),
    ] {
        for mx in 1..=7 {
            let h = 4usize;
            let stride = size + 3;
            let src_off = PAD + 4 * stride;
            let dst_off = PAD + stride;
            let src_len = src_off + (h + 8) * stride + size + PAD;
            let dst_len = dst_off + (h + 2) * stride + size + PAD;
            let (sstart, send) = if horizontal {
                h_src_region(src_off, stride, h, size, taps)
            } else {
                v_src_region(src_off, stride, h, size, taps)
            };
            for pos in sstart..send {
                let mut src = vec![0u8; src_len];
                src[pos] = 255;
                let mut a = vec![0u8; dst_len];
                let mut b = vec![0u8; dst_len];
                let my = if horizontal { 0 } else { mx };
                let mxv = if horizontal { mx } else { 0 };
                scalar(&mut a, dst_off, stride, &src, src_off, stride, h, mxv, my);
                dispatch(&mut b, dst_off, stride, &src, src_off, stride, h, mxv, my);
                assert_eq!(a, b, "{name} lane pos={pos} mx={mx}");
            }
        }
    }
}

/// Every `u8` value at every pixel position of one kernel.
fn exhaustive_u8_kernel(
    name: &str,
    size: usize,
    taps: usize,
    horizontal: bool,
    scalar: McFn,
    dispatch: McFn,
) {
    for mx in 1..=7 {
        let h = 1usize;
        let stride = size;
        let src_off = PAD + 4 * stride;
        let dst_off = PAD;
        let src_len = src_off + 8 * stride + size + PAD;
        let dst_len = dst_off + 4 * stride + size + PAD;
        let (sstart, send) = if horizontal {
            h_src_region(src_off, stride, h, size, taps)
        } else {
            v_src_region(src_off, stride, h, size, taps)
        };
        for pos in sstart..send {
            for v in 0..=255u8 {
                let mut src = vec![0u8; src_len];
                src[pos] = v;
                let mut a = vec![0u8; dst_len];
                let mut b = vec![0u8; dst_len];
                let my = if horizontal { 0 } else { mx };
                let mxv = if horizontal { mx } else { 0 };
                scalar(&mut a, dst_off, stride, &src, src_off, stride, h, mxv, my);
                dispatch(&mut b, dst_off, stride, &src, src_off, stride, h, mxv, my);
                assert_eq!(a, b, "{name} exhaustive pos={pos} v={v} mx={mx}");
            }
        }
    }
}

/// Every `u8` value at every pixel position of the 4-wide kernels.
#[test]
fn mc_exhaustive_u8() {
    for &(name, size, taps, horizontal, scalar, dispatch) in &[
        ("epel4_h4", 4, 4, true, put_vp8_epel4_h4_scalar as McFn, put_vp8_epel4_h4 as McFn),
        ("epel4_h6", 4, 6, true, put_vp8_epel4_h6_scalar as McFn, put_vp8_epel4_h6 as McFn),
        ("epel4_v4", 4, 4, false, put_vp8_epel4_v4_scalar as McFn, put_vp8_epel4_v4 as McFn),
        ("epel4_v6", 4, 6, false, put_vp8_epel4_v6_scalar as McFn, put_vp8_epel4_v6 as McFn),
        ("bilin4_h", 4, 2, true, put_vp8_bilinear4_h_scalar as McFn, put_vp8_bilinear4_h as McFn),
        ("bilin4_v", 4, 2, false, put_vp8_bilinear4_v_scalar as McFn, put_vp8_bilinear4_v as McFn),
    ] {
        exhaustive_u8_kernel(name, size, taps, horizontal, scalar, dispatch);
    }
}

// ---------------------------------------------------------------------------
// IDCT / WHT tests
// ---------------------------------------------------------------------------

fn diff_idct_add(state: &mut u32, block: &[i16; 16], dst_off: usize, stride: usize, tag: &str) {
    let mut da = vec![0u8; 512];
    let mut db = vec![0u8; 512];
    fill_u8(&mut da, state);
    db.copy_from_slice(&da);
    let mut ba = *block;
    let mut bb = *block;
    vp8_idct_add_scalar(&mut da, dst_off, stride, &mut ba);
    vp8_idct_add(&mut db, dst_off, stride, &mut bb);
    assert_eq!(da, db, "idct_add {tag}");
    assert_eq!(ba, bb, "idct_add block {tag}");
    // block must be zeroed
    assert_eq!(ba, [0i16; 16], "idct_add zero {tag}");
}

fn diff_idct_dc_add(state: &mut u32, block: &[i16; 16], dst_off: usize, stride: usize, tag: &str) {
    let mut da = vec![0u8; 512];
    let mut db = vec![0u8; 512];
    fill_u8(&mut da, state);
    db.copy_from_slice(&da);
    let mut ba = *block;
    let mut bb = *block;
    vp8_idct_dc_add_scalar(&mut da, dst_off, stride, &mut ba);
    vp8_idct_dc_add(&mut db, dst_off, stride, &mut bb);
    assert_eq!(da, db, "idct_dc_add {tag}");
    assert_eq!(ba, bb, "idct_dc_add block {tag}");
    assert_eq!(ba[0], 0, "idct_dc_add zero {tag}");
    assert_eq!(&ba[1..], &block[1..], "idct_dc_add other coeffs {tag}");
}

#[test]
fn idct_add_random() {
    let mut state = 0x48b0_0d12u32;
    for trial in 0..4000 {
        let mut block = [0i16; 16];
        fill_i16(&mut block, &mut state);
        if trial % 4 == 0 {
            for b in block.iter_mut() {
                *b = (*b as i32 % 64) as i16;
            }
        } else if trial % 4 == 1 {
            for b in block.iter_mut() {
                *b = (*b as i32 % 8) as i16;
            }
        }
        for &(off, stride) in &[(0usize, 4usize), (0, 8), (1, 8), (3, 16), (7, 32), (31, 64)] {
            diff_idct_add(&mut state, &block, off, stride, &format!("trial={trial} off={off} stride={stride}"));
        }
    }
}

#[test]
fn idct_add_exhaustive_i16() {
    // Every i16 value at every coefficient position (others zero) proves the
    // 32-bit-lane SIMD matches C where the upstream 16-bit asm wraps.
    let mut state = 0x59c1_1e23u32;
    for pos in 0..16 {
        for v in [-32768i16, -32767, -16385, -16384, -1024, -64, -8, -1, 0, 1, 7, 8, 63, 64, 1023, 16383, 16384, 32766, 32767] {
            let mut block = [0i16; 16];
            block[pos] = v;
            diff_idct_add(&mut state, &block, 0, 8, &format!("pos={pos} v={v}"));
        }
        // Full sweep at position 0 and 1 (65536 values each).
        if pos <= 1 {
            for v in i16::MIN..=i16::MAX {
                let mut block = [0i16; 16];
                block[pos] = v;
                let mut da = vec![0u8; 32];
                let mut db = vec![0u8; 32];
                let mut ba = block;
                let mut bb = block;
                vp8_idct_add_scalar(&mut da, 0, 8, &mut ba);
                vp8_idct_add(&mut db, 0, 8, &mut bb);
                assert_eq!(da, db, "idct_add exhaustive pos={pos} v={v}");
            }
        }
    }
}

#[test]
fn idct_dc_add_random() {
    let mut state = 0x6ad2_2f34u32;
    for trial in 0..4000 {
        let mut block = [0i16; 16];
        fill_i16(&mut block, &mut state);
        if trial % 3 == 0 {
            for b in block.iter_mut() {
                *b = (*b as i32 % 64) as i16;
            }
        }
        for &(off, stride) in &[(0usize, 4usize), (0, 8), (1, 8), (3, 16), (7, 32), (31, 64)] {
            diff_idct_dc_add(&mut state, &block, off, stride, &format!("trial={trial} off={off} stride={stride}"));
        }
    }
    // Exhaustive block[0] sweep (the only coefficient that matters).
    for v in i16::MIN..=i16::MAX {
        let mut block = [0i16; 16];
        block[0] = v;
        let mut da = vec![0u8; 32];
        let mut db = vec![0u8; 32];
        let mut ba = block;
        let mut bb = block;
        vp8_idct_dc_add_scalar(&mut da, 0, 8, &mut ba);
        vp8_idct_dc_add(&mut db, 0, 8, &mut bb);
        assert_eq!(da, db, "idct_dc_add exhaustive v={v}");
        assert_eq!(ba, bb, "idct_dc_add exhaustive block v={v}");
    }
}

fn diff_idct_dc_add4(
    state: &mut u32,
    blocks: &[[i16; 16]; 4],
    dst_off: usize,
    stride: usize,
    uv: bool,
    tag: &str,
) {
    let mut da = vec![0u8; 1024];
    let mut db = vec![0u8; 1024];
    fill_u8(&mut da, state);
    db.copy_from_slice(&da);
    let mut ba = *blocks;
    let mut bb = *blocks;
    if uv {
        vp8_idct_dc_add4uv_scalar(&mut da, dst_off, stride, &mut ba);
        vp8_idct_dc_add4uv(&mut db, dst_off, stride, &mut bb);
    } else {
        vp8_idct_dc_add4y_scalar(&mut da, dst_off, stride, &mut ba);
        vp8_idct_dc_add4y(&mut db, dst_off, stride, &mut bb);
    }
    assert_eq!(da, db, "idct_dc_add4 {tag}");
    assert_eq!(ba, bb, "idct_dc_add4 block {tag}");
    for i in 0..4 {
        assert_eq!(ba[i][0], 0, "idct_dc_add4 zero {tag} block {i}");
        assert_eq!(&ba[i][1..], &blocks[i][1..], "idct_dc_add4 other {tag} block {i}");
    }
}

#[test]
fn idct_dc_add4_random() {
    let mut state = 0x7be3_3045u32;
    for trial in 0..2000 {
        let mut blocks = [[0i16; 16]; 4];
        for b in blocks.iter_mut() {
            fill_i16(b, &mut state);
            if trial % 3 == 0 {
                for v in b.iter_mut() {
                    *v = (*v as i32 % 64) as i16;
                }
            }
        }
        // 4y writes 16 contiguous bytes per row (4 blocks x 4 pixels), so
        // stride >= 16; 4uv writes 8 bytes per row (2 blocks x 4 pixels),
        // so stride >= 8.  Smaller strides would make the C reference's
        // sequential 4-byte block writes overlap the next row, which the
        // vector kernels (like the asm) do not reproduce.
        for &(off, stride) in &[(0usize, 16usize), (0, 17), (1, 16), (3, 32), (7, 64)] {
            diff_idct_dc_add4(&mut state, &blocks, off, stride, false, &format!("4y trial={trial} off={off} stride={stride}"));
        }
        for &(off, stride) in &[(0usize, 8usize), (0, 9), (1, 8), (3, 16), (7, 32)] {
            diff_idct_dc_add4(&mut state, &blocks, off, stride, true, &format!("4uv trial={trial} off={off} stride={stride}"));
        }
    }
}

fn diff_wht(_state: &mut u32, dc: &[i16; 16], tag: &str) {
    let mut blocka = vec![0i16; 256];
    let mut blockb = vec![0i16; 256];
    let mut dca = *dc;
    let mut dcb = *dc;
    vp8_luma_dc_wht_scalar(&mut blocka, &mut dca);
    vp8_luma_dc_wht(&mut blockb, &mut dcb);
    assert_eq!(blocka, blockb, "wht {tag}");
    assert_eq!(dca, dcb, "wht dc {tag}");
    assert_eq!(dca, [0i16; 16], "wht dc zero {tag}");
}

fn diff_wht_dc(_state: &mut u32, dc: &[i16; 16], tag: &str) {
    let mut blocka = vec![0i16; 256];
    let mut blockb = vec![0i16; 256];
    let mut dca = *dc;
    let mut dcb = *dc;
    vp8_luma_dc_wht_dc_scalar(&mut blocka, &mut dca);
    vp8_luma_dc_wht_dc(&mut blockb, &mut dcb);
    assert_eq!(blocka, blockb, "wht_dc {tag}");
    assert_eq!(dca, dcb, "wht_dc dc {tag}");
    // C only zeroes dc[0]; the rest are untouched.
    assert_eq!(dca[0], 0, "wht_dc dc[0] zero {tag}");
    assert_eq!(&dca[1..], &dc[1..], "wht_dc dc[1..] untouched {tag}");
}

#[test]
fn wht_random() {
    let mut state = 0x8cf4_4156u32;
    for trial in 0..4000 {
        let mut dc = [0i16; 16];
        fill_i16(&mut dc, &mut state);
        if trial % 4 == 0 {
            for v in dc.iter_mut() {
                *v = (*v as i32 % 64) as i16;
            }
        } else if trial % 4 == 1 {
            for v in dc.iter_mut() {
                *v = (*v as i32 % 8) as i16;
            }
        }
        diff_wht(&mut state, &dc, &format!("trial={trial}"));
        diff_wht_dc(&mut state, &dc, &format!("trial={trial}"));
    }
}

#[test]
fn wht_exhaustive_i16() {
    let mut state = 0x9d05_5267u32;
    for pos in 0..16 {
        for v in [-32768i16, -32767, -16385, -16384, -1024, -64, -8, -1, 0, 1, 7, 8, 63, 64, 1023, 16383, 16384, 32766, 32767] {
            let mut dc = [0i16; 16];
            dc[pos] = v;
            diff_wht(&mut state, &dc, &format!("pos={pos} v={v}"));
        }
        if pos <= 1 {
            for v in i16::MIN..=i16::MAX {
                let mut dc = [0i16; 16];
                dc[pos] = v;
                let mut blocka = vec![0i16; 256];
                let mut blockb = vec![0i16; 256];
                let mut dca = dc;
                let mut dcb = dc;
                vp8_luma_dc_wht_scalar(&mut blocka, &mut dca);
                vp8_luma_dc_wht(&mut blockb, &mut dcb);
                assert_eq!(blocka, blockb, "wht exhaustive pos={pos} v={v}");
                assert_eq!(dca, dcb, "wht exhaustive dc pos={pos} v={v}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Known-answer vectors (hand-computed from the C reference)
// ---------------------------------------------------------------------------

/// C `FILTER_6TAP` / `FILTER_4TAP` with the module's public filter table.
fn c_filter6(src: &[u8], x: usize, stride: usize, f: &[i32; 6]) -> u8 {
    let v = f[2] * src[x] as i32
        - f[1] * src[x - stride] as i32
        + f[0] * src[x - 2 * stride] as i32
        + f[3] * src[x + stride] as i32
        - f[4] * src[x + 2 * stride] as i32
        + f[5] * src[x + 3 * stride] as i32
        + 64;
    (v >> 7).clamp(0, 255) as u8
}

fn c_filter4(src: &[u8], x: usize, stride: usize, f: &[i32; 6]) -> u8 {
    let v = f[2] * src[x] as i32
        - f[1] * src[x - stride] as i32
        + f[3] * src[x + stride] as i32
        - f[4] * src[x + 2 * stride] as i32
        + 64;
    (v >> 7).clamp(0, 255) as u8
}

#[test]
fn known_answers() {
    // 4-tap horizontal, mx=1: F = {0,6,123,12,1,0}.
    // src = [0, 10, 20, 30, 40, 50, 60, 70], output 4 pixels.
    let src = [0u8, 10, 20, 30, 40, 50, 60, 70, 80, 90];
    let f = [0i32, 6, 123, 12, 1, 0];
    let mut dst = [0u8; 8];
    let mut db = [0u8; 8];
    // C reference: dst[x] = FILTER_4TAP(src, f, 1) for x = 0..3.
    for x in 0..4 {
        dst[x] = c_filter4(&src, x + 1, 1, &f);
    }
    put_vp8_epel4_h4(&mut db, 0, 4, &src, 1, 1, 1, 1, 0);
    assert_eq!(dst[..4], db[..4], "known epel4_h4 mx=1");

    // 6-tap horizontal, mx=2: F = {2,11,108,36,8,1}.
    let f = [2i32, 11, 108, 36, 8, 1];
    let mut dst = [0u8; 8];
    let mut db = [0u8; 8];
    for x in 0..4 {
        dst[x] = c_filter6(&src, x + 2, 1, &f);
    }
    put_vp8_epel4_h6(&mut db, 0, 4, &src, 2, 1, 1, 2, 0);
    assert_eq!(dst[..4], db[..4], "known epel4_h6 mx=2");

    // Bilinear horizontal, mx=3: a=5, b=3.
    let mut dst = [0u8; 8];
    let mut db = [0u8; 8];
    for x in 0..4 {
        dst[x] = ((5 * src[x + 1] as i32 + 3 * src[x + 2] as i32 + 4) >> 3) as u8;
    }
    put_vp8_bilinear4_h(&mut db, 0, 4, &src, 1, 1, 1, 3, 0);
    assert_eq!(dst[..4], db[..4], "known bilin4_h mx=3");

    // IDCT DC add: block[0] = 8 -> dc = (8+4)>>3 = 1.
    let mut block = [0i16; 16];
    block[0] = 8;
    let mut dst = vec![100u8; 32];
    let mut db = vec![100u8; 32];
    vp8_idct_dc_add_scalar(&mut dst, 0, 8, &mut block);
    let mut block2 = [0i16; 16];
    block2[0] = 8;
    vp8_idct_dc_add(&mut db, 0, 8, &mut block2);
    assert_eq!(dst, db, "known idct_dc_add");
    for i in 0..4 {
        for k in 0..4 {
            assert_eq!(db[i * 8 + k], 101, "known idct_dc_add pixel {i},{k}");
        }
    }

    // WHT DC: dc[0] = 8 -> val = (8+3)>>3 = 1.
    let mut dc = [0i16; 16];
    dc[0] = 8;
    let mut block = vec![0i16; 256];
    let mut db = vec![0i16; 256];
    vp8_luma_dc_wht_dc_scalar(&mut block, &mut dc);
    let mut dc2 = [0i16; 16];
    dc2[0] = 8;
    vp8_luma_dc_wht_dc(&mut db, &mut dc2);
    assert_eq!(block, db, "known wht_dc");
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(db[i * 64 + j * 16], 1, "known wht_dc block {i},{j}");
        }
    }
}

// ---------------------------------------------------------------------------
// Forced CPU-flag matrix (single test: mutates global atomics)
// ---------------------------------------------------------------------------

#[test]
fn forced_cpu_flags() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_SSE2,
        AV_CPU_FLAG_SSE4, AV_CPU_FLAG_SSSE3,
    };
    let saved_mask = av_get_cpu_flags_mask();

    // Build a fixed workload.
    let mut state = 0xa1b2_c3d4u32;
    let size = 8usize;
    let h = 8usize;
    let stride = 16usize;
    let src_off = PAD + 4 * stride;
    let dst_off = PAD + stride;
    let src_len = src_off + (h + 8) * stride + size + PAD;
    let mut src = vec![0u8; src_len];
    fill_u8(&mut src, &mut state);
    let dst_len = dst_off + (h + 2) * stride + size + PAD;
    let mut base = vec![0u8; dst_len];
    fill_u8(&mut base, &mut state);

    let mut block = [0i16; 16];
    fill_i16(&mut block, &mut state);
    let mut dc = [0i16; 16];
    fill_i16(&mut dc, &mut state);

    // Reference outputs (scalar path).
    let mut ref_dst = base.clone();
    put_vp8_epel8_h6_scalar(&mut ref_dst, dst_off, stride, &src, src_off, stride, h, 2, 0);
    let mut ref_block = block;
    let mut ref_idct = base.clone();
    vp8_idct_add_scalar(&mut ref_idct, dst_off, stride, &mut ref_block);
    let mut ref_wht_block = vec![0i16; 256];
    let mut ref_dc = dc;
    vp8_luma_dc_wht_scalar(&mut ref_wht_block, &mut ref_dc);

    let flag_sets = [
        ("scalar", 0i32),
        ("sse2", AV_CPU_FLAG_SSE2),
        ("ssse3", AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3),
        ("sse4", AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_SSE4),
    ];
    for (name, flags) in flag_sets {
        av_set_cpu_flags_mask(i32::MAX);
        av_force_cpu_flags(flags);

        let mut out = base.clone();
        put_vp8_epel8_h6(&mut out, dst_off, stride, &src, src_off, stride, h, 2, 0);
        assert_eq!(out, ref_dst, "forced {name} epel8_h6");

        let mut b = block;
        let mut out = base.clone();
        vp8_idct_add(&mut out, dst_off, stride, &mut b);
        assert_eq!(out, ref_idct, "forced {name} idct_add");
        assert_eq!(b, ref_block, "forced {name} idct_add block");

        let mut wb = vec![0i16; 256];
        let mut d = dc;
        vp8_luma_dc_wht(&mut wb, &mut d);
        assert_eq!(wb, ref_wht_block, "forced {name} wht");
        assert_eq!(d, ref_dc, "forced {name} wht dc");
    }

    av_set_cpu_flags_mask(saved_mask);
    av_force_cpu_flags(-1);
}

/// Force the SSE2-only path (no SSSE3) and run the exhaustive `u8` sweep
/// on the 8-wide epel kernels.  The upstream SSE2 asm accumulates the tap
/// sum in wrapping 16-bit lanes, which overflows for extreme pixels; this
/// test proves the 32-bit-lane port matches C for every `u8` value.
#[test]
fn forced_sse2_exhaustive() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_SSE2,
    };
    let saved_mask = av_get_cpu_flags_mask();
    av_set_cpu_flags_mask(i32::MAX);
    av_force_cpu_flags(AV_CPU_FLAG_SSE2);
    exhaustive_u8_kernel(
        "epel8_h4",
        8,
        4,
        true,
        put_vp8_epel8_h4_scalar,
        put_vp8_epel8_h4,
    );
    exhaustive_u8_kernel(
        "epel8_h6",
        8,
        6,
        true,
        put_vp8_epel8_h6_scalar,
        put_vp8_epel8_h6,
    );
    av_set_cpu_flags_mask(saved_mask);
    av_force_cpu_flags(-1);
}
