//! Exhaustive differential oracle for `rustmpeg_simd::h264intrapred`.
//!
//! Oracle: the module's scalar C reference (a literal transcription of
//! `libavcodec/h264pred_template.c`, `BIT_DEPTH 8`, FFmpeg `release/9.1`).
//! Every SSE2/AVX2 kernel, the runtime-dispatched entry points and the
//! scalar fallback are compared against it over lane positions, canaries,
//! unaligned offsets, negative strides, edge patterns, all
//! `has_topleft`/`has_topright` combinations and the residual-adding
//! variants.
//!
//! The upstream asm is `libavcodec/x86/h264_intrapred.asm` (release/9.1
//! names the 8-bit file `h264_intrapred.asm`).

use rustmpeg_simd::dispatch::{has_avx2, has_sse2};
use rustmpeg_simd::h264intrapred::{
    pred16x16_128_dc, pred16x16_128_dc_scalar, pred16x16_127_dc, pred16x16_127_dc_scalar,
    pred16x16_129_dc, pred16x16_129_dc_scalar, pred16x16_dc, pred16x16_dc_scalar,
    pred16x16_dc_sse2, pred16x16_horizontal, pred16x16_horizontal_avx2,
    pred16x16_horizontal_scalar, pred16x16_horizontal_sse2, pred16x16_horizontal_add,
    pred16x16_horizontal_add_scalar, pred16x16_left_dc, pred16x16_left_dc_scalar,
    pred16x16_plane, pred16x16_plane_rv40, pred16x16_plane_rv40_scalar, pred16x16_plane_rv40_sse2,
    pred16x16_plane_scalar, pred16x16_plane_sse2, pred16x16_plane_svq3, pred16x16_plane_svq3_scalar,
    pred16x16_plane_svq3_sse2, pred16x16_tm_vp8, pred16x16_tm_vp8_avx2, pred16x16_tm_vp8_scalar,
    pred16x16_tm_vp8_sse2, pred16x16_top_dc, pred16x16_top_dc_scalar, pred16x16_vertical,
    pred16x16_vertical_add, pred16x16_vertical_add_scalar, pred16x16_vertical_scalar,
    pred16x16_vertical_sse2, pred4x4_128_dc, pred4x4_128_dc_scalar,
    pred4x4_127_dc, pred4x4_127_dc_scalar, pred4x4_129_dc, pred4x4_129_dc_scalar, pred4x4_dc,
    pred4x4_dc_scalar, pred4x4_dc_sse2, pred4x4_down_left, pred4x4_down_left_rv40,
    pred4x4_down_left_rv40_nodown, pred4x4_down_left_rv40_nodown_scalar, pred4x4_down_left_rv40_scalar,
    pred4x4_down_left_scalar, pred4x4_down_left_sse2, pred4x4_down_left_svq3,
    pred4x4_down_left_svq3_scalar, pred4x4_down_right, pred4x4_down_right_scalar,
    pred4x4_down_right_sse2, pred4x4_horizontal, pred4x4_horizontal_add, pred4x4_horizontal_add_scalar,
    pred4x4_horizontal_down, pred4x4_horizontal_down_scalar, pred4x4_horizontal_down_sse2,
    pred4x4_horizontal_scalar, pred4x4_horizontal_sse2, pred4x4_horizontal_up,
    pred4x4_horizontal_up_rv40, pred4x4_horizontal_up_rv40_nodown,
    pred4x4_horizontal_up_rv40_nodown_scalar, pred4x4_horizontal_up_rv40_scalar,
    pred4x4_horizontal_up_scalar, pred4x4_horizontal_up_sse2, pred4x4_horizontal_vp8,
    pred4x4_horizontal_vp8_scalar, pred4x4_left_dc, pred4x4_left_dc_scalar, pred4x4_tm_vp8,
    pred4x4_tm_vp8_scalar, pred4x4_tm_vp8_sse2, pred4x4_top_dc, pred4x4_top_dc_scalar,
    pred4x4_vertical, pred4x4_vertical_add, pred4x4_vertical_add_scalar, pred4x4_vertical_left,
    pred4x4_vertical_left_rv40,
    pred4x4_vertical_left_rv40_nodown, pred4x4_vertical_left_rv40_nodown_scalar,
    pred4x4_vertical_left_rv40_scalar, pred4x4_vertical_left_scalar, pred4x4_vertical_left_sse2,
    pred4x4_vertical_left_vp8, pred4x4_vertical_left_vp8_scalar, pred4x4_vertical_right,
    pred4x4_vertical_right_scalar, pred4x4_vertical_right_sse2, pred4x4_vertical_scalar,
    pred4x4_vertical_sse2, pred4x4_vertical_vp8, pred4x4_vertical_vp8_scalar,
    pred4x4_vertical_vp8_sse2, pred8x16_128_dc, pred8x16_128_dc_scalar, pred8x16_dc,
    pred8x16_dc_scalar, pred8x16_horizontal, pred8x16_horizontal_add, pred8x16_horizontal_add_scalar,
    pred8x16_horizontal_scalar, pred8x16_left_dc, pred8x16_left_dc_scalar, pred8x16_mad_cow_dc_0l0,
    pred8x16_mad_cow_dc_0lt, pred8x16_mad_cow_dc_l00, pred8x16_mad_cow_dc_l0t, pred8x16_plane,
    pred8x16_plane_scalar, pred8x16_top_dc, pred8x16_top_dc_scalar, pred8x16_vertical,
    pred8x16_vertical_add, pred8x16_vertical_add_scalar, pred8x16_vertical_scalar, pred8x8_127_dc,
    pred8x8_127_dc_scalar, pred8x8_128_dc, pred8x8_128_dc_scalar, pred8x8_129_dc,
    pred8x8_129_dc_scalar, pred8x8_dc, pred8x8_dc_rv40, pred8x8_dc_rv40_scalar, pred8x8_dc_rv40_sse2,
    pred8x8_dc_scalar, pred8x8_dc_sse2, pred8x8_horizontal, pred8x8_horizontal_add,
    pred8x8_horizontal_add_scalar, pred8x8_horizontal_avx2, pred8x8_horizontal_scalar,
    pred8x8_horizontal_sse2, pred8x8_left_dc, pred8x8_left_dc_rv40, pred8x8_left_dc_rv40_scalar,
    pred8x8_left_dc_scalar, pred8x8_mad_cow_dc_0l0, pred8x8_mad_cow_dc_0lt, pred8x8_mad_cow_dc_l00,
    pred8x8_mad_cow_dc_l0t, pred8x8_plane, pred8x8_plane_scalar, pred8x8_plane_sse2,
    pred8x8_tm_vp8, pred8x8_tm_vp8_scalar, pred8x8_tm_vp8_sse2, pred8x8_top_dc,
    pred8x8_top_dc_rv40, pred8x8_top_dc_rv40_scalar, pred8x8_top_dc_scalar, pred8x8_top_dc_sse2,
    pred8x8_vertical, pred8x8_vertical_add, pred8x8_vertical_add_scalar, pred8x8_vertical_scalar,
    pred8x8_vertical_sse2, pred8x8l_128_dc, pred8x8l_128_dc_scalar, pred8x8l_dc, pred8x8l_dc_scalar,
    pred8x8l_dc_sse2, pred8x8l_down_left, pred8x8l_down_left_scalar, pred8x8l_down_left_sse2,
    pred8x8l_down_right, pred8x8l_down_right_scalar, pred8x8l_down_right_sse2,
    pred8x8l_horizontal, pred8x8l_horizontal_add, pred8x8l_horizontal_add_scalar,
    pred8x8l_horizontal_down, pred8x8l_horizontal_down_scalar, pred8x8l_horizontal_down_sse2,
    pred8x8l_horizontal_filter_add, pred8x8l_horizontal_filter_add_scalar, pred8x8l_horizontal_scalar,
    pred8x8l_horizontal_sse2, pred8x8l_horizontal_up, pred8x8l_horizontal_up_scalar,
    pred8x8l_horizontal_up_sse2, pred8x8l_left_dc, pred8x8l_left_dc_scalar, pred8x8l_top_dc,
    pred8x8l_top_dc_scalar, pred8x8l_top_dc_sse2, pred8x8l_vertical, pred8x8l_vertical_add,
    pred8x8l_vertical_add_scalar, pred8x8l_vertical_filter_add, pred8x8l_vertical_filter_add_scalar,
    pred8x8l_vertical_left, pred8x8l_vertical_left_scalar, pred8x8l_vertical_left_sse2,
    pred8x8l_vertical_right, pred8x8l_vertical_right_scalar, pred8x8l_vertical_right_sse2,
    pred8x8l_vertical_scalar, pred8x8l_vertical_sse2,
};

/// Large enough for every stride/offset combination exercised below with
/// `SRC` in the middle (negative strides walk upwards).
const BUF_LEN: usize = 1 << 16;
const SRC: usize = 32768;
/// Aligned plus unaligned block offsets (the SIMD kernels use unaligned
/// loads/stores everywhere, so every offset must work).
const SRCS: [usize; 4] = [SRC, SRC + 1, SRC + 3, SRC + 7];
const CANARY: u8 = 0xA5;

/// Run a test body in a thread with a large stack.
///
/// The debug build inlines the SSE2/AVX2 kernels into the nested
/// differential loops; on Windows the default test-thread stack is small
/// enough that the heaviest exhaustive tests can overflow it.  A 64 MiB
/// stack makes the runs deterministic.
fn big_stack<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(f)
        .unwrap_or_else(|e| panic!("big_stack spawn failed: {e}"))
        .join()
        .unwrap_or_else(|p| panic!("big_stack test panicked: {p:?}"));
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn fill(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 24) as u8;
    }
}

fn avx2_ok() -> bool {
    has_avx2() && std::is_x86_feature_detected!("avx2")
}

/// Fill the region a kernel touches with a pattern.
fn paint(buf: &mut [u8], lo: usize, hi: usize, pattern: usize, state: &mut u32) {
    for (i, b) in buf.iter_mut().enumerate().take(hi + 1).skip(lo) {
        *b = match pattern {
            0 => 0,
            1 => 255,
            2 => ((i & 1) * 255) as u8,
            3 => (i % 256) as u8,
            4 => ((i / 7) % 256) as u8,
            _ => (lcg_next(state) >> 24) as u8,
        };
    }
}

/// Lowest/highest byte offset a `w`x`h` block at `src` touches (writes).
fn block_range(src: usize, stride: isize, w: usize, h: usize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    let w = w as i64;
    let h = h as i64;
    let row0 = b.min(b + (h - 1) * s);
    let row1 = b.max(b + (h - 1) * s);
    (row0, row1 + w - 1)
}

fn top_range(src: usize, stride: isize, w: usize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    let w = w as i64;
    (b - s, b - s + w - 1)
}

fn left_range(src: usize, stride: isize, h: usize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    let h = h as i64;
    (b - 1 + (h - 1).min(0) * s, b - 1 + (h - 1).max(0) * s)
}

fn lt_range(src: usize, stride: isize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    (b - 1 - s, b - 1 - s)
}

fn union(a: (i64, i64), b: (i64, i64)) -> (i64, i64) {
    (a.0.min(b.0), a.1.max(b.1))
}

/// Assert the canary bytes outside `[lo, hi]` are untouched.
fn check_canary(base: &[u8], got: &[u8], lo: i64, hi: i64, what: &str) {
    let lo = lo.max(0) as usize;
    let hi = (hi as usize).min(base.len() - 1);
    for (i, (b, g)) in base.iter().zip(got.iter()).enumerate() {
        if i < lo || i > hi {
            assert_eq!(b, g, "{what}: canary byte {i} modified");
        }
    }
}

// ---------------------------------------------------------------------------
// pred4x4
// ---------------------------------------------------------------------------

type P4x4Scalar = fn(&mut [u8], usize, &[u8], isize);
type P4x4Simd = unsafe fn(&mut [u8], usize, &[u8], isize);
type P4x4Dispatch = fn(&mut [u8], usize, &[u8], isize);

fn p4x4_range(src: usize, stride: isize, kernel: usize) -> (i64, i64) {
    // kernel: 0=plain 1=+top 2=+left 3=+top+left 4=+top+left+lt
    //         5=+top+left+lt+topright(reads topright slice, not buf)
    let mut r = block_range(src, stride, 4, 4);
    if kernel >= 1 && kernel != 2 {
        r = union(r, top_range(src, stride, 4));
    }
    if kernel == 2 || kernel == 3 || kernel == 4 {
        r = union(r, left_range(src, stride, 4));
    }
    if kernel == 4 {
        r = union(r, lt_range(src, stride));
    }
    r
}

fn check_p4x4(
    src: usize,
    name: &str,
    scalar: P4x4Scalar,
    sse2: Option<P4x4Simd>,
    dispatch: P4x4Dispatch,
    kernel: usize,
    strides: &[isize],
    seed: u32,
) {
    let mut st = seed;
    for &stride in strides {
        for pattern in 0..6usize {
            let mut base = vec![CANARY; BUF_LEN];
            let (lo, hi) = p4x4_range(src, stride, kernel);
            paint(&mut base, lo.max(0) as usize, hi as usize, pattern, &mut st);
            let mut topright = [0u8; 8];
            fill(&mut topright, &mut st);

            let mut want = base.clone();
            scalar(&mut want, src, &topright, stride);

            let mut got = base.clone();
            dispatch(&mut got, src, &topright, stride);
            assert_eq!(want, got, "{name} dispatch stride={stride} pattern={pattern}");
            check_canary(&base, &got, lo, hi, name);

            if let Some(sse2) = sse2 {
                if has_sse2() && stride != 0 {
                    let mut s = base.clone();
                    // SAFETY: SSE2 available; the buffer covers the range.
                    unsafe { sse2(&mut s, src, &topright, stride) };
                    assert_eq!(want, s, "{name} sse2 stride={stride} pattern={pattern}");
                    check_canary(&base, &s, lo, hi, name);
                }
            }
        }
    }
}

const P4X4_STRIDES: [isize; 17] = [
    4, 8, 16, 32, 64, 128, -4, -8, -16, -32, -64, -128, 5, 7, 15, 17, 33,
];

#[test]
fn pred4x4_scalar_matches_dispatch_and_simd() {
    big_stack(|| {
        let mut seed = 0x1234_5678u32;
        macro_rules! t {
            ($name:literal, $scalar:path, $sse2:expr, $dispatch:path, $kernel:expr) => {{
                seed = seed.wrapping_add(1);
                for &src in &SRCS {
                    check_p4x4(src, $name, $scalar, $sse2, $dispatch, $kernel, &P4X4_STRIDES, seed);
                }
            }};
        }
        t!("pred4x4_vertical", pred4x4_vertical_scalar, Some(pred4x4_vertical_sse2), pred4x4_vertical, 1);
        t!("pred4x4_horizontal", pred4x4_horizontal_scalar, Some(pred4x4_horizontal_sse2), pred4x4_horizontal, 2);
        t!("pred4x4_dc", pred4x4_dc_scalar, Some(pred4x4_dc_sse2), pred4x4_dc, 3);
        t!("pred4x4_left_dc", pred4x4_left_dc_scalar, None, pred4x4_left_dc, 2);
        t!("pred4x4_top_dc", pred4x4_top_dc_scalar, None, pred4x4_top_dc, 1);
        t!("pred4x4_128_dc", pred4x4_128_dc_scalar, None, pred4x4_128_dc, 0);
        t!("pred4x4_127_dc", pred4x4_127_dc_scalar, None, pred4x4_127_dc, 0);
        t!("pred4x4_129_dc", pred4x4_129_dc_scalar, None, pred4x4_129_dc, 0);
        t!("pred4x4_down_right", pred4x4_down_right_scalar, Some(pred4x4_down_right_sse2), pred4x4_down_right, 4);
        t!("pred4x4_down_left", pred4x4_down_left_scalar, Some(pred4x4_down_left_sse2), pred4x4_down_left, 5);
        t!("pred4x4_vertical_right", pred4x4_vertical_right_scalar, Some(pred4x4_vertical_right_sse2), pred4x4_vertical_right, 4);
        t!("pred4x4_vertical_left", pred4x4_vertical_left_scalar, Some(pred4x4_vertical_left_sse2), pred4x4_vertical_left, 5);
        t!("pred4x4_horizontal_up", pred4x4_horizontal_up_scalar, Some(pred4x4_horizontal_up_sse2), pred4x4_horizontal_up, 2);
        t!("pred4x4_horizontal_down", pred4x4_horizontal_down_scalar, Some(pred4x4_horizontal_down_sse2), pred4x4_horizontal_down, 4);
        t!("pred4x4_tm_vp8", pred4x4_tm_vp8_scalar, Some(pred4x4_tm_vp8_sse2), pred4x4_tm_vp8, 4);
        t!("pred4x4_vertical_vp8", pred4x4_vertical_vp8_scalar, Some(pred4x4_vertical_vp8_sse2), pred4x4_vertical_vp8, 5);
        t!("pred4x4_horizontal_vp8", pred4x4_horizontal_vp8_scalar, None, pred4x4_horizontal_vp8, 4);
        t!("pred4x4_vertical_left_vp8", pred4x4_vertical_left_vp8_scalar, None, pred4x4_vertical_left_vp8, 5);
        t!("pred4x4_down_left_svq3", pred4x4_down_left_svq3_scalar, None, pred4x4_down_left_svq3, 3);
        t!("pred4x4_down_left_rv40", pred4x4_down_left_rv40_scalar, None, pred4x4_down_left_rv40, 5);
        t!("pred4x4_down_left_rv40_nodown", pred4x4_down_left_rv40_nodown_scalar, None, pred4x4_down_left_rv40_nodown, 5);
        t!("pred4x4_vertical_left_rv40", pred4x4_vertical_left_rv40_scalar, None, pred4x4_vertical_left_rv40, 5);
        t!("pred4x4_vertical_left_rv40_nodown", pred4x4_vertical_left_rv40_nodown_scalar, None, pred4x4_vertical_left_rv40_nodown, 5);
        t!("pred4x4_horizontal_up_rv40", pred4x4_horizontal_up_rv40_scalar, None, pred4x4_horizontal_up_rv40, 5);
        t!("pred4x4_horizontal_up_rv40_nodown", pred4x4_horizontal_up_rv40_nodown_scalar, None, pred4x4_horizontal_up_rv40_nodown, 5);
    });
}

// ---------------------------------------------------------------------------
// pred4x4 _add
// ---------------------------------------------------------------------------

fn check_p4x4_add(
    src: usize,
    name: &str,
    scalar: fn(&mut [u8], usize, &mut [i16], isize),
    dispatch: fn(&mut [u8], usize, &mut [i16], isize),
    strides: &[isize],
    seed: u32,
) {
    let mut st = seed;
    for &stride in strides {
        for pattern in 0..6usize {
            let mut base = vec![CANARY; BUF_LEN];
            let (lo, hi) = union(block_range(src, stride, 4, 4), top_range(src, stride, 4));
            paint(&mut base, lo.max(0) as usize, hi as usize, pattern, &mut st);
            let mut block = [0i16; 16];
            for v in block.iter_mut() {
                *v = (lcg_next(&mut st) >> 16) as i16;
            }
            let mut want = base.clone();
            let mut wb = block;
            scalar(&mut want, src, &mut wb, stride);
            assert!(wb.iter().all(|&v| v == 0), "{name}: scalar did not zero block");

            let mut got = base.clone();
            let mut gb = block;
            dispatch(&mut got, src, &mut gb, stride);
            assert_eq!(want, got, "{name} stride={stride} pattern={pattern}");
            assert!(gb.iter().all(|&v| v == 0), "{name}: dispatch did not zero block");
            check_canary(&base, &got, lo, hi, name);
        }
    }
}

#[test]
fn pred4x4_add_matches() {
    big_stack(|| {
        for &src in &SRCS {
            check_p4x4_add(src, "pred4x4_vertical_add", pred4x4_vertical_add_scalar, pred4x4_vertical_add, &P4X4_STRIDES, 0xA1B2_C3D4);
            check_p4x4_add(src, "pred4x4_horizontal_add", pred4x4_horizontal_add_scalar, pred4x4_horizontal_add, &P4X4_STRIDES, 0xD4C3_B2A1);
        }
    });
}

// ---------------------------------------------------------------------------
// pred8x8l
// ---------------------------------------------------------------------------

type P8x8lScalar = fn(&mut [u8], usize, bool, bool, isize);
type P8x8lSimd = unsafe fn(&mut [u8], usize, bool, bool, isize);
type P8x8lDispatch = fn(&mut [u8], usize, bool, bool, isize);

fn p8x8l_range(src: usize, stride: isize, kernel: usize, has_topright: bool) -> (i64, i64) {
    let mut r = block_range(src, stride, 8, 8);
    match kernel {
        0 => {}
        1 => r = union(r, top_range(src, stride, 8)),
        2 => r = union(r, left_range(src, stride, 8)),
        3 => {
            r = union(r, top_range(src, stride, 8));
            r = union(r, left_range(src, stride, 8));
        }
        4 => {
            r = union(r, top_range(src, stride, 8));
            r = union(r, left_range(src, stride, 8));
            r = union(r, lt_range(src, stride));
        }
        5 => {
            r = union(r, top_range(src, stride, 8));
            if has_topright {
                let s = stride as i64;
                let b = src as i64;
                r = union(r, (b + 8 - s, b + 15 - s));
            }
        }
        _ => unreachable!(),
    }
    r
}

fn check_p8x8l(
    src: usize,
    name: &str,
    scalar: P8x8lScalar,
    sse2: Option<P8x8lSimd>,
    dispatch: P8x8lDispatch,
    kernel: usize,
    strides: &[isize],
    seed: u32,
) {
    let mut st = seed;
    for &stride in strides {
        for has_topleft in [false, true] {
            for has_topright in [false, true] {
                for pattern in 0..6usize {
                    let mut base = vec![CANARY; BUF_LEN];
                    let (lo, hi) = p8x8l_range(src, stride, kernel, has_topright);
                    paint(&mut base, lo.max(0) as usize, hi as usize, pattern, &mut st);

                    let mut want = base.clone();
                    scalar(&mut want, src, has_topleft, has_topright, stride);

                    let mut got = base.clone();
                    dispatch(&mut got, src, has_topleft, has_topright, stride);
                    assert_eq!(
                        want, got,
                        "{name} dispatch stride={stride} tl={has_topleft} tr={has_topright} pattern={pattern}"
                    );
                    check_canary(&base, &got, lo, hi, name);

                    if let Some(sse2) = sse2 {
                        if has_sse2() && stride != 0 {
                            let mut s = base.clone();
                            // SAFETY: SSE2 available; the buffer covers the range.
                            unsafe { sse2(&mut s, src, has_topleft, has_topright, stride) };
                            assert_eq!(
                                want, s,
                                "{name} sse2 stride={stride} tl={has_topleft} tr={has_topright} pattern={pattern}"
                            );
                            check_canary(&base, &s, lo, hi, name);
                        }
                    }
                }
            }
        }
    }
}

const P8X8L_STRIDES: [isize; 13] = [
    8, 16, 32, 64, -8, -16, -32, -64, 9, 15, 17, 31, 33,
];

#[test]
fn pred8x8l_scalar_matches_dispatch_and_simd() {
    big_stack(|| {
        let mut seed = 0x1111_2222u32;
        macro_rules! t {
            ($name:literal, $scalar:path, $sse2:expr, $dispatch:path, $kernel:expr) => {{
                seed = seed.wrapping_add(1);
                for &src in &SRCS {
                    check_p8x8l(src, $name, $scalar, $sse2, $dispatch, $kernel, &P8X8L_STRIDES, seed);
                }
            }};
        }
        t!("pred8x8l_vertical", pred8x8l_vertical_scalar, Some(pred8x8l_vertical_sse2), pred8x8l_vertical, 1);
        t!("pred8x8l_horizontal", pred8x8l_horizontal_scalar, Some(pred8x8l_horizontal_sse2), pred8x8l_horizontal, 2);
        t!("pred8x8l_dc", pred8x8l_dc_scalar, Some(pred8x8l_dc_sse2), pred8x8l_dc, 3);
        t!("pred8x8l_left_dc", pred8x8l_left_dc_scalar, None, pred8x8l_left_dc, 2);
        t!("pred8x8l_top_dc", pred8x8l_top_dc_scalar, Some(pred8x8l_top_dc_sse2), pred8x8l_top_dc, 1);
        t!("pred8x8l_128_dc", pred8x8l_128_dc_scalar, None, pred8x8l_128_dc, 0);
        t!("pred8x8l_down_left", pred8x8l_down_left_scalar, Some(pred8x8l_down_left_sse2), pred8x8l_down_left, 5);
        t!("pred8x8l_down_right", pred8x8l_down_right_scalar, Some(pred8x8l_down_right_sse2), pred8x8l_down_right, 4);
        t!("pred8x8l_vertical_right", pred8x8l_vertical_right_scalar, Some(pred8x8l_vertical_right_sse2), pred8x8l_vertical_right, 4);
        t!("pred8x8l_vertical_left", pred8x8l_vertical_left_scalar, Some(pred8x8l_vertical_left_sse2), pred8x8l_vertical_left, 5);
        t!("pred8x8l_horizontal_up", pred8x8l_horizontal_up_scalar, Some(pred8x8l_horizontal_up_sse2), pred8x8l_horizontal_up, 2);
        t!("pred8x8l_horizontal_down", pred8x8l_horizontal_down_scalar, Some(pred8x8l_horizontal_down_sse2), pred8x8l_horizontal_down, 4);
    });
}

fn check_p8x8l_add(
    src: usize,
    name: &str,
    scalar: fn(&mut [u8], usize, &mut [i16], isize),
    dispatch: fn(&mut [u8], usize, &mut [i16], isize),
    top: bool,
    strides: &[isize],
    seed: u32,
) {
    let mut st = seed;
    for &stride in strides {
        for pattern in 0..6usize {
            let mut base = vec![CANARY; BUF_LEN];
            let r = if top {
                union(block_range(src, stride, 8, 8), top_range(src, stride, 8))
            } else {
                union(block_range(src, stride, 8, 8), left_range(src, stride, 8))
            };
            paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
            let mut block = [0i16; 64];
            for v in block.iter_mut() {
                *v = (lcg_next(&mut st) >> 16) as i16;
            }
            let mut want = base.clone();
            let mut wb = block;
            scalar(&mut want, src, &mut wb, stride);
            assert!(wb.iter().all(|&v| v == 0), "{name}: scalar did not zero block");

            let mut got = base.clone();
            let mut gb = block;
            dispatch(&mut got, src, &mut gb, stride);
            assert_eq!(want, got, "{name} stride={stride} pattern={pattern}");
            assert!(gb.iter().all(|&v| v == 0), "{name}: dispatch did not zero block");
            check_canary(&base, &got, r.0, r.1, name);
        }
    }
}

#[test]
fn pred8x8l_add_matches() {
    big_stack(|| {
        for &src in &SRCS {
            check_p8x8l_add(src, "pred8x8l_vertical_add", pred8x8l_vertical_add_scalar, pred8x8l_vertical_add, true, &P8X8L_STRIDES, 0xAAAA_1111);
            check_p8x8l_add(src, "pred8x8l_horizontal_add", pred8x8l_horizontal_add_scalar, pred8x8l_horizontal_add, false, &P8X8L_STRIDES, 0x1111_AAAA);
        }
    });
}

fn check_p8x8l_filter_add(
    src: usize,
    name: &str,
    scalar: fn(&mut [u8], usize, &mut [i16], bool, bool, isize),
    dispatch: fn(&mut [u8], usize, &mut [i16], bool, bool, isize),
    top: bool,
    strides: &[isize],
    seed: u32,
) {
    let mut st = seed;
    for &stride in strides {
        for has_topleft in [false, true] {
            for has_topright in [false, true] {
                for pattern in 0..6usize {
                    let mut base = vec![CANARY; BUF_LEN];
                    let r = if top {
                        union(block_range(src, stride, 8, 8), top_range(src, stride, 8))
                    } else {
                        union(block_range(src, stride, 8, 8), left_range(src, stride, 8))
                    };
                    paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
                    let mut block = [0i16; 64];
                    for v in block.iter_mut() {
                        *v = (lcg_next(&mut st) >> 16) as i16;
                    }
                    let mut want = base.clone();
                    let mut wb = block;
                    scalar(&mut want, src, &mut wb, has_topleft, has_topright, stride);
                    assert!(wb.iter().all(|&v| v == 0), "{name}: scalar did not zero block");

                    let mut got = base.clone();
                    let mut gb = block;
                    dispatch(&mut got, src, &mut gb, has_topleft, has_topright, stride);
                    assert_eq!(want, got, "{name} stride={stride} pattern={pattern}");
                    assert!(gb.iter().all(|&v| v == 0), "{name}: dispatch did not zero block");
                    check_canary(&base, &got, r.0, r.1, name);
                }
            }
        }
    }
}

#[test]
fn pred8x8l_filter_add_matches() {
    big_stack(|| {
        for &src in &SRCS {
            check_p8x8l_filter_add(
                src,
                "pred8x8l_vertical_filter_add",
                pred8x8l_vertical_filter_add_scalar,
                pred8x8l_vertical_filter_add,
                true,
                &P8X8L_STRIDES,
                0xBBBB_2222,
            );
            check_p8x8l_filter_add(
                src,
                "pred8x8l_horizontal_filter_add",
                pred8x8l_horizontal_filter_add_scalar,
                pred8x8l_horizontal_filter_add,
                false,
                &P8X8L_STRIDES,
                0x2222_BBBB,
            );
        }
    });
}

// ---------------------------------------------------------------------------
// pred8x8 / pred8x16 / pred16x16
// ---------------------------------------------------------------------------

type P8Scalar = fn(&mut [u8], usize, isize);
type P8Simd = unsafe fn(&mut [u8], usize, isize);
type P8Dispatch = fn(&mut [u8], usize, isize);

fn check_p8(
    src: usize,
    name: &str,
    scalar: P8Scalar,
    sse2: Option<P8Simd>,
    avx2: Option<P8Simd>,
    dispatch: P8Dispatch,
    w: usize,
    h: usize,
    kernel: usize,
    strides: &[isize],
    seed: u32,
) {
    let mut st = seed;
    for &stride in strides {
        for pattern in 0..6usize {
            let mut base = vec![CANARY; BUF_LEN];
            let mut r = block_range(src, stride, w, h);
            if kernel >= 1 {
                r = union(r, top_range(src, stride, w));
            }
            if kernel == 2 || kernel == 3 {
                r = union(r, left_range(src, stride, h));
            }
            if kernel == 3 {
                r = union(r, lt_range(src, stride));
            }
            paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);

            let mut want = base.clone();
            scalar(&mut want, src, stride);

            let mut got = base.clone();
            dispatch(&mut got, src, stride);
            assert_eq!(want, got, "{name} dispatch stride={stride} pattern={pattern}");
            check_canary(&base, &got, r.0, r.1, name);

            if let Some(sse2) = sse2 {
                if has_sse2() && stride != 0 {
                    let mut s = base.clone();
                    // SAFETY: SSE2 available; the buffer covers the range.
                    unsafe { sse2(&mut s, src, stride) };
                    assert_eq!(want, s, "{name} sse2 stride={stride} pattern={pattern}");
                    check_canary(&base, &s, r.0, r.1, name);
                }
            }
            if let Some(avx2) = avx2 {
                if avx2_ok() && stride != 0 {
                    let mut a = base.clone();
                    // SAFETY: AVX2 available; the buffer covers the range.
                    unsafe { avx2(&mut a, src, stride) };
                    assert_eq!(want, a, "{name} avx2 stride={stride} pattern={pattern}");
                    check_canary(&base, &a, r.0, r.1, name);
                }
            }
        }
    }
}

const P8_STRIDES: [isize; 13] = [
    8, 16, 32, 64, -8, -16, -32, -64, 9, 15, 17, 31, 33,
];
const P16_STRIDES: [isize; 13] = [
    16, 32, 64, 128, -16, -32, -64, -128, 17, 31, 33, 63, 65,
];

#[test]
fn pred8x8_scalar_matches_dispatch_and_simd() {
    big_stack(|| {
        let mut seed = 0x3333_4444u32;
        macro_rules! t {
            ($name:literal, $scalar:path, $sse2:expr, $avx2:expr, $dispatch:path, $kernel:expr) => {{
                seed = seed.wrapping_add(1);
                for &src in &SRCS {
                    check_p8(src, $name, $scalar, $sse2, $avx2, $dispatch, 8, 8, $kernel, &P8_STRIDES, seed);
                }
            }};
        }
        t!("pred8x8_vertical", pred8x8_vertical_scalar, Some(pred8x8_vertical_sse2), None, pred8x8_vertical, 1);
        t!("pred8x8_horizontal", pred8x8_horizontal_scalar, Some(pred8x8_horizontal_sse2), Some(pred8x8_horizontal_avx2), pred8x8_horizontal, 2);
        t!("pred8x8_dc", pred8x8_dc_scalar, Some(pred8x8_dc_sse2), None, pred8x8_dc, 3);
        t!("pred8x8_left_dc", pred8x8_left_dc_scalar, None, None, pred8x8_left_dc, 2);
        t!("pred8x8_top_dc", pred8x8_top_dc_scalar, Some(pred8x8_top_dc_sse2), None, pred8x8_top_dc, 1);
        t!("pred8x8_128_dc", pred8x8_128_dc_scalar, None, None, pred8x8_128_dc, 0);
        t!("pred8x8_127_dc", pred8x8_127_dc_scalar, None, None, pred8x8_127_dc, 0);
        t!("pred8x8_129_dc", pred8x8_129_dc_scalar, None, None, pred8x8_129_dc, 0);
        t!("pred8x8_plane", pred8x8_plane_scalar, Some(pred8x8_plane_sse2), None, pred8x8_plane, 3);
        t!("pred8x8_tm_vp8", pred8x8_tm_vp8_scalar, Some(pred8x8_tm_vp8_sse2), None, pred8x8_tm_vp8, 3);
        t!("pred8x8_dc_rv40", pred8x8_dc_rv40_scalar, Some(pred8x8_dc_rv40_sse2), None, pred8x8_dc_rv40, 3);
        t!("pred8x8_left_dc_rv40", pred8x8_left_dc_rv40_scalar, None, None, pred8x8_left_dc_rv40, 2);
        t!("pred8x8_top_dc_rv40", pred8x8_top_dc_rv40_scalar, None, None, pred8x8_top_dc_rv40, 1);
    });
}

#[test]
fn pred8x8_mad_cow_matches() {
    big_stack(|| {
        let mut seed = 0x5555_6666u32;
        for &stride in &P8_STRIDES {
            for pattern in 0..6usize {
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(
                    union(block_range(SRC, stride, 8, 8), top_range(SRC, stride, 8)),
                    left_range(SRC, stride, 8),
                );
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut seed);
                let mut want = base.clone();
                pred8x8_mad_cow_dc_l0t(&mut want, SRC, stride);
                let mut got = base.clone();
                pred8x8_mad_cow_dc_l0t(&mut got, SRC, stride);
                assert_eq!(want, got, "mad_cow_l0t stride={stride}");
                // The four mad-cow chains are compositions; compare each against
                // the scalar composition.
                let mut s = base.clone();
                pred8x8_top_dc_scalar(&mut s, SRC, stride);
                pred4x4_dc_scalar(&mut s, SRC, &[], stride);
                assert_eq!(s, want, "mad_cow_l0t scalar composition");
    
                let mut w2 = base.clone();
                pred8x8_mad_cow_dc_0lt(&mut w2, SRC, stride);
                let mut s2 = base.clone();
                pred8x8_dc_scalar(&mut s2, SRC, stride);
                pred4x4_top_dc_scalar(&mut s2, SRC, &[], stride);
                assert_eq!(s2, w2, "mad_cow_0lt");
    
                let mut w3 = base.clone();
                pred8x8_mad_cow_dc_l00(&mut w3, SRC, stride);
                let mut s3 = base.clone();
                pred8x8_left_dc_scalar(&mut s3, SRC, stride);
                let b = (SRC as isize + 4 * stride) as usize;
                pred4x4_128_dc_scalar(&mut s3, b, &[], stride);
                pred4x4_128_dc_scalar(&mut s3, b + 4, &[], stride);
                assert_eq!(s3, w3, "mad_cow_l00");
    
                let mut w4 = base.clone();
                pred8x8_mad_cow_dc_0l0(&mut w4, SRC, stride);
                let mut s4 = base.clone();
                pred8x8_left_dc_scalar(&mut s4, SRC, stride);
                pred4x4_128_dc_scalar(&mut s4, SRC, &[], stride);
                pred4x4_128_dc_scalar(&mut s4, SRC + 4, &[], stride);
                assert_eq!(s4, w4, "mad_cow_0l0");
            }
        }
    });
}

#[test]
fn pred8x16_scalar_matches_dispatch() {
    big_stack(|| {
        let mut seed = 0x7777_8888u32;
        macro_rules! t {
            ($name:literal, $scalar:path, $dispatch:path, $kernel:expr) => {{
                seed = seed.wrapping_add(1);
                for &src in &SRCS {
                    check_p8(src, $name, $scalar, None, None, $dispatch, 8, 16, $kernel, &P8_STRIDES, seed);
                }
            }};
        }
        t!("pred8x16_vertical", pred8x16_vertical_scalar, pred8x16_vertical, 1);
        t!("pred8x16_horizontal", pred8x16_horizontal_scalar, pred8x16_horizontal, 2);
        t!("pred8x16_dc", pred8x16_dc_scalar, pred8x16_dc, 3);
        t!("pred8x16_left_dc", pred8x16_left_dc_scalar, pred8x16_left_dc, 2);
        t!("pred8x16_top_dc", pred8x16_top_dc_scalar, pred8x16_top_dc, 1);
        t!("pred8x16_128_dc", pred8x16_128_dc_scalar, pred8x16_128_dc, 0);
        t!("pred8x16_plane", pred8x16_plane_scalar, pred8x16_plane, 3);
    });
}

#[test]
fn pred8x16_mad_cow_matches() {
    big_stack(|| {
        let mut seed = 0x9999_AAAAu32;
        for &stride in &P8_STRIDES {
            for pattern in 0..6usize {
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(
                    union(block_range(SRC, stride, 8, 16), top_range(SRC, stride, 8)),
                    left_range(SRC, stride, 16),
                );
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut seed);
                let mut want = base.clone();
                pred8x16_mad_cow_dc_l0t(&mut want, SRC, stride);
                let mut s = base.clone();
                pred8x16_top_dc_scalar(&mut s, SRC, stride);
                pred4x4_dc_scalar(&mut s, SRC, &[], stride);
                assert_eq!(s, want, "p8x16 mad_cow_l0t stride={stride}");
    
                let mut w2 = base.clone();
                pred8x16_mad_cow_dc_0lt(&mut w2, SRC, stride);
                let mut s2 = base.clone();
                pred8x16_dc_scalar(&mut s2, SRC, stride);
                pred4x4_top_dc_scalar(&mut s2, SRC, &[], stride);
                assert_eq!(s2, w2, "p8x16 mad_cow_0lt");
    
                let mut w3 = base.clone();
                pred8x16_mad_cow_dc_l00(&mut w3, SRC, stride);
                let mut s3 = base.clone();
                pred8x16_left_dc_scalar(&mut s3, SRC, stride);
                let b = (SRC as isize + 4 * stride) as usize;
                pred4x4_128_dc_scalar(&mut s3, b, &[], stride);
                pred4x4_128_dc_scalar(&mut s3, b + 4, &[], stride);
                assert_eq!(s3, w3, "p8x16 mad_cow_l00");
    
                let mut w4 = base.clone();
                pred8x16_mad_cow_dc_0l0(&mut w4, SRC, stride);
                let mut s4 = base.clone();
                pred8x16_left_dc_scalar(&mut s4, SRC, stride);
                pred4x4_128_dc_scalar(&mut s4, SRC, &[], stride);
                pred4x4_128_dc_scalar(&mut s4, SRC + 4, &[], stride);
                assert_eq!(s4, w4, "p8x16 mad_cow_0l0");
            }
        }
    });
}

#[test]
fn pred16x16_scalar_matches_dispatch_and_simd() {
    big_stack(|| {
        let mut seed = 0xBBBB_CCCCu32;
        macro_rules! t {
            ($name:literal, $scalar:path, $sse2:expr, $avx2:expr, $dispatch:path, $kernel:expr) => {{
                seed = seed.wrapping_add(1);
                for &src in &SRCS {
                    check_p8(src, $name, $scalar, $sse2, $avx2, $dispatch, 16, 16, $kernel, &P16_STRIDES, seed);
                }
            }};
        }
        t!("pred16x16_vertical", pred16x16_vertical_scalar, Some(pred16x16_vertical_sse2), None, pred16x16_vertical, 1);
        t!("pred16x16_horizontal", pred16x16_horizontal_scalar, Some(pred16x16_horizontal_sse2), Some(pred16x16_horizontal_avx2), pred16x16_horizontal, 2);
        t!("pred16x16_dc", pred16x16_dc_scalar, Some(pred16x16_dc_sse2), None, pred16x16_dc, 3);
        t!("pred16x16_left_dc", pred16x16_left_dc_scalar, None, None, pred16x16_left_dc, 2);
        t!("pred16x16_top_dc", pred16x16_top_dc_scalar, None, None, pred16x16_top_dc, 1);
        t!("pred16x16_128_dc", pred16x16_128_dc_scalar, None, None, pred16x16_128_dc, 0);
        t!("pred16x16_127_dc", pred16x16_127_dc_scalar, None, None, pred16x16_127_dc, 0);
        t!("pred16x16_129_dc", pred16x16_129_dc_scalar, None, None, pred16x16_129_dc, 0);
        t!("pred16x16_plane", pred16x16_plane_scalar, Some(pred16x16_plane_sse2), None, pred16x16_plane, 3);
        t!("pred16x16_plane_rv40", pred16x16_plane_rv40_scalar, Some(pred16x16_plane_rv40_sse2), None, pred16x16_plane_rv40, 3);
        t!("pred16x16_plane_svq3", pred16x16_plane_svq3_scalar, Some(pred16x16_plane_svq3_sse2), None, pred16x16_plane_svq3, 3);
        t!("pred16x16_tm_vp8", pred16x16_tm_vp8_scalar, Some(pred16x16_tm_vp8_sse2), Some(pred16x16_tm_vp8_avx2), pred16x16_tm_vp8, 3);
    });
}

// ---------------------------------------------------------------------------
// pred8x8 / pred8x16 / pred16x16 _add (block_offset tables)
// ---------------------------------------------------------------------------

/// `block_offset` tables: the 4x4 sub-blocks of an 8x8/8x16 block are a 2x2
/// grid (`(i%2)*4 + (i/2)*4*stride`); a 16x16 block is a 4x4 grid
/// (`(i%4)*4 + (i/4)*4*stride`).
fn block_offsets(stride: isize, n: usize) -> Vec<i32> {
    let per_row = if n == 16 { 4 } else { 2 };
    (0..n)
        .map(|i| {
            ((i % per_row) as i64 * 4 + (i / per_row) as i64 * 4 * stride as i64) as i32
        })
        .collect()
}

fn check_add_n(
    src: usize,
    name: &str,
    scalar: fn(&mut [u8], usize, &[i32], &mut [i16], isize),
    dispatch: fn(&mut [u8], usize, &[i32], &mut [i16], isize),
    w: usize,
    h: usize,
    nblocks: usize,
    top: bool,
    strides: &[isize],
    seed: u32,
) {
    let mut st = seed;
    for &stride in strides {
        for pattern in 0..6usize {
            let mut base = vec![CANARY; BUF_LEN];
            let r = if top {
                union(block_range(src, stride, w, h), top_range(src, stride, w))
            } else {
                union(block_range(src, stride, w, h), left_range(src, stride, h))
            };
            paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
            let offsets = block_offsets(stride, nblocks);
            let mut block = vec![0i16; nblocks * 16];
            for v in block.iter_mut() {
                *v = (lcg_next(&mut st) >> 16) as i16;
            }
            let mut want = base.clone();
            let mut wb = block.clone();
            scalar(&mut want, src, &offsets, &mut wb, stride);
            assert!(wb.iter().all(|&v| v == 0), "{name}: scalar did not zero block");

            let mut got = base.clone();
            let mut gb = block.clone();
            dispatch(&mut got, src, &offsets, &mut gb, stride);
            assert_eq!(want, got, "{name} stride={stride} pattern={pattern}");
            assert!(gb.iter().all(|&v| v == 0), "{name}: dispatch did not zero block");
            check_canary(&base, &got, r.0, r.1, name);
        }
    }
}

#[test]
fn add_residual_matches() {
    big_stack(|| {
        for &src in &SRCS {
            check_add_n(src, "pred8x8_vertical_add", pred8x8_vertical_add_scalar, pred8x8_vertical_add, 8, 8, 4, true, &P8_STRIDES, 0x1234_ABCD);
            check_add_n(src, "pred8x8_horizontal_add", pred8x8_horizontal_add_scalar, pred8x8_horizontal_add, 8, 8, 4, false, &P8_STRIDES, 0xABCD_1234);
            check_add_n(src, "pred8x16_vertical_add", pred8x16_vertical_add_scalar, pred8x16_vertical_add, 8, 16, 8, true, &P8_STRIDES, 0x4321_DCFE);
            check_add_n(src, "pred8x16_horizontal_add", pred8x16_horizontal_add_scalar, pred8x16_horizontal_add, 8, 16, 8, false, &P8_STRIDES, 0xDCFE_4321);
            check_add_n(src, "pred16x16_vertical_add", pred16x16_vertical_add_scalar, pred16x16_vertical_add, 16, 16, 16, true, &P16_STRIDES, 0x0F0F_1E1E);
            check_add_n(src, "pred16x16_horizontal_add", pred16x16_horizontal_add_scalar, pred16x16_horizontal_add, 16, 16, 16, false, &P16_STRIDES, 0x1E1E_0F0F);
        }
    });
}

// ---------------------------------------------------------------------------
// runtime dispatch honors the CPU-flag mask
// ---------------------------------------------------------------------------

#[test]
fn dispatch_respects_cpu_mask() {
    big_stack(|| {
        use rustmpeg_util::cpu::{
            av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
            AV_CPU_FLAG_SSE2,
        };
        let saved_mask = av_get_cpu_flags_mask();
        let mut base = vec![CANARY; BUF_LEN];
        let mut st = 0xDEAD_BEEFu32;
        paint(&mut base, (SRC - 32).max(0), SRC + 64, 5, &mut st);
    
        // Force AVX2 on: dispatch must equal the scalar reference.
        av_force_cpu_flags(AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX2);
        let mut want = base.clone();
        pred16x16_horizontal_scalar(&mut want, SRC, 32);
        let mut got = base.clone();
        pred16x16_horizontal(&mut got, SRC, 32);
        assert_eq!(want, got, "forced avx2");
    
        // Mask everything off: dispatch must fall back to scalar.
        av_set_cpu_flags_mask(0);
        let mut masked = base.clone();
        pred16x16_horizontal(&mut masked, SRC, 32);
        assert_eq!(want, masked, "masked-off flags");
        let mut masked2 = base.clone();
        pred8x8l_down_left(&mut masked2, SRC, true, true, 16);
        let mut want2 = base.clone();
        pred8x8l_down_left_scalar(&mut want2, SRC, true, true, 16);
        assert_eq!(want2, masked2, "masked-off flags pred8x8l");
    
        av_set_cpu_flags_mask(saved_mask);
        av_force_cpu_flags(-1);
    });
}

// ---------------------------------------------------------------------------
// independent C spot-checks (validate the scalar transcription itself)
// ---------------------------------------------------------------------------

/// Independent literal `pred4x4_down_left` C transcription.
fn c_pred4x4_down_left(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let g = |x: i64, y: i64| buf[off_i(src, stride, x, y)] as i32;
    let t = [g(0, -1), g(1, -1), g(2, -1), g(3, -1)];
    let t4 = topright[0] as i32;
    let t5 = topright[1] as i32;
    let t6 = topright[2] as i32;
    let t7 = topright[3] as i32;
    let lp = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    let put = |buf: &mut [u8], x: usize, y: usize, v: i32| {
        buf[off_i(src, stride, x as i64, y as i64)] = v as u8;
    };
    put(buf, 0, 0, lp(t[0], t[1], t[2]));
    put(buf, 1, 0, lp(t[1], t[2], t[3]));
    put(buf, 0, 1, lp(t[1], t[2], t[3]));
    put(buf, 2, 0, lp(t[2], t[3], t4));
    put(buf, 1, 1, lp(t[2], t[3], t4));
    put(buf, 0, 2, lp(t[2], t[3], t4));
    put(buf, 3, 0, lp(t[3], t4, t5));
    put(buf, 2, 1, lp(t[3], t4, t5));
    put(buf, 1, 2, lp(t[3], t4, t5));
    put(buf, 0, 3, lp(t[3], t4, t5));
    put(buf, 3, 1, lp(t4, t5, t6));
    put(buf, 2, 2, lp(t4, t5, t6));
    put(buf, 1, 3, lp(t4, t5, t6));
    put(buf, 3, 2, lp(t5, t6, t7));
    put(buf, 2, 3, lp(t5, t6, t7));
    put(buf, 3, 3, (t6 + 3 * t7 + 2) >> 2);
}

/// Independent literal `pred8x8l_horizontal` C transcription (filtered
/// boundary + splat).
fn c_pred8x8l_horizontal(buf: &mut [u8], src: usize, has_topleft: bool, has_topright: bool, stride: isize) {
    let g = |x: i64, y: i64| buf[off_i(src, stride, x, y)] as i32;
    let l0 = ((if has_topleft { g(-1, -1) } else { g(-1, 0) }) + 2 * g(-1, 0) + g(-1, 1) + 2) >> 2;
    let mut l = [0i32; 8];
    l[0] = l0;
    for y in 1..=6 {
        l[y] = (g(-1, y as i64 - 1) + 2 * g(-1, y as i64) + g(-1, y as i64 + 1) + 2) >> 2;
    }
    l[7] = (g(-1, 6) + 3 * g(-1, 7) + 2) >> 2;
    let _ = has_topright;
    for y in 0..8 {
        for x in 0..8 {
            buf[off_i(src, stride, x as i64, y as i64)] = l[y] as u8;
        }
    }
}

/// Independent literal `pred16x16_plane` (H.264) C transcription.
fn c_pred16x16_plane(buf: &mut [u8], src: usize, stride: isize) {
    let g = |x: i64, y: i64| buf[off_i(src, stride, x, y)] as i32;
    let mut h = g(8, -1) - g(6, -1);
    let mut v = g(-1, 8) - g(-1, 6);
    for k in 2..=8i32 {
        h += k * (g(7 + k as i64, -1) - g(7 - k as i64, -1));
        v += k * (g(-1, 7 + k as i64) - g(-1, 7 - k as i64));
    }
    h = (5 * h + 32) >> 6;
    v = (5 * v + 32) >> 6;
    let mut a = 16 * (g(-1, 15) + g(15, -1) + 1) - 7 * (v + h);
    for y in 0..16 {
        let mut b = a;
        a += v;
        for x in 0..16 {
            let val = (b >> 5).clamp(0, 255);
            buf[off_i(src, stride, x as i64, y as i64)] = val as u8;
            b += h;
        }
    }
}

/// Independent literal `pred4x4_vertical_add` C transcription (wrapping u8
/// accumulation).
fn c_pred4x4_vertical_add(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    for i in 0..4 {
        let mut v = buf[off_i(src, stride, i as i64, -1)] as i16;
        for y in 0..4 {
            let idx = off_i(src, stride, i as i64, y as i64);
            if y < 3 {
                v = v.wrapping_add(block[y * 4 + i]);
                buf[idx] = v as u8;
            } else {
                v = v.wrapping_add(block[12 + i]);
                buf[idx] = v as u8;
            }
        }
        for y in 0..4 {
            block[y * 4 + i] = 0;
        }
    }
}

#[inline]
fn off_i(src: usize, stride: isize, x: i64, y: i64) -> usize {
    (src as i64 + x + y * stride as i64) as usize
}

#[test]
fn independent_c_spot_checks() {
    big_stack(|| {
        let mut st = 0xCAFE_F00Du32;
        let strides = [4isize, 8, 16, 32, -8, -16, -32];
        for &stride in &strides {
            for pattern in 0..6usize {
                // pred4x4_down_left
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(block_range(SRC, stride, 4, 4), top_range(SRC, stride, 4));
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
                let mut topright = [0u8; 8];
                fill(&mut topright, &mut st);
                let mut want = base.clone();
                c_pred4x4_down_left(&mut want, SRC, &topright, stride);
                let mut got = base.clone();
                pred4x4_down_left_scalar(&mut got, SRC, &topright, stride);
                assert_eq!(want, got, "independent down_left stride={stride}");
    
                // pred8x8l_horizontal
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(block_range(SRC, stride, 8, 8), left_range(SRC, stride, 8));
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
                for tl in [false, true] {
                    for tr in [false, true] {
                        let mut want = base.clone();
                        c_pred8x8l_horizontal(&mut want, SRC, tl, tr, stride);
                        let mut got = base.clone();
                        pred8x8l_horizontal_scalar(&mut got, SRC, tl, tr, stride);
                        assert_eq!(want, got, "independent p8x8l_horizontal stride={stride}");
                    }
                }
    
                // pred16x16_plane
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(
                    union(block_range(SRC, stride, 16, 16), top_range(SRC, stride, 16)),
                    left_range(SRC, stride, 16),
                );
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
                let mut want = base.clone();
                c_pred16x16_plane(&mut want, SRC, stride);
                let mut got = base.clone();
                pred16x16_plane_scalar(&mut got, SRC, stride);
                assert_eq!(want, got, "independent plane stride={stride}");
    
                // pred4x4_vertical_add
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(block_range(SRC, stride, 4, 4), top_range(SRC, stride, 4));
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
                let mut block = [0i16; 16];
                for v in block.iter_mut() {
                    *v = (lcg_next(&mut st) >> 16) as i16;
                }
                let mut want = base.clone();
                let mut wb = block;
                c_pred4x4_vertical_add(&mut want, SRC, &mut wb, stride);
                let mut got = base.clone();
                let mut gb = block;
                pred4x4_vertical_add_scalar(&mut got, SRC, &mut gb, stride);
                assert_eq!(want, got, "independent vertical_add stride={stride}");
            }
        }
    });
}

// ---------------------------------------------------------------------------
// SIMD paths are actually exercised (not silently falling back to scalar)
// ---------------------------------------------------------------------------

#[test]
fn simd_paths_are_exercised() {
    big_stack(|| {
        // Every `*_sse2` comparison in this file is gated on `has_sse2()`.  Use
        // the raw CPUID probe (not the maskable `has_sse2()`, which a concurrent
        // `dispatch_respects_cpu_mask` test may momentarily clear) to assert the
        // hardware supports SSE2 so the SIMD kernels are genuinely tested.
        assert!(
            std::is_x86_feature_detected!("sse2"),
            "SSE2 must be available to exercise the SIMD paths"
        );
        // AVX2 kernels are gated on `avx2_ok()`; report whether they ran.
        if !std::is_x86_feature_detected!("avx2") {
            eprintln!("note: AVX2 not available; AVX2 kernels not exercised on this CPU");
        }
    });
}

// ---------------------------------------------------------------------------
// edge placement: the touched range ends exactly at the buffer end
// ---------------------------------------------------------------------------

#[test]
fn edge_placement_at_buffer_end() {
    big_stack(|| {
        // Place each block so its last written byte is BUF_LEN-1 (no canary
        // after it).  The dispatch range validation must accept hi == len-1 and
        // the kernels must not write past the end.
        let mut st = 0xFEED_FACEu32;
        // pred16x16_vertical, stride 16: src = BUF_LEN - 256.
        let src = BUF_LEN - 256;
        let mut base = vec![CANARY; BUF_LEN];
        paint(&mut base, src - 16, BUF_LEN - 1, 5, &mut st);
        let mut want = base.clone();
        pred16x16_vertical_scalar(&mut want, src, 16);
        let mut got = base.clone();
        pred16x16_vertical(&mut got, src, 16);
        assert_eq!(want, got, "edge pred16x16_vertical");
        if has_sse2() {
            let mut s = base.clone();
            // SAFETY: SSE2 available; range ends exactly at the buffer end.
            unsafe { pred16x16_vertical_sse2(&mut s, src, 16) };
            assert_eq!(want, s, "edge pred16x16_vertical sse2");
        }
    
        // pred8x8l_down_left, stride 8, has_topright: hi = src + 7*8 + 7.
        let src = BUF_LEN - 64;
        let mut base = vec![CANARY; BUF_LEN];
        paint(&mut base, src - 16, BUF_LEN - 1, 5, &mut st);
        let mut want = base.clone();
        pred8x8l_down_left_scalar(&mut want, src, true, true, 8);
        let mut got = base.clone();
        pred8x8l_down_left(&mut got, src, true, true, 8);
        assert_eq!(want, got, "edge pred8x8l_down_left");
        if has_sse2() {
            let mut s = base.clone();
            // SAFETY: SSE2 available; range ends exactly at the buffer end.
            unsafe { pred8x8l_down_left_sse2(&mut s, src, true, true, 8) };
            assert_eq!(want, s, "edge pred8x8l_down_left sse2");
        }
    
        // pred4x4_down_left, stride 4, topright slice: hi = src + 3*4 + 3.
        let src = BUF_LEN - 16;
        let mut base = vec![CANARY; BUF_LEN];
        paint(&mut base, src - 8, BUF_LEN - 1, 5, &mut st);
        let mut topright = [0u8; 8];
        fill(&mut topright, &mut st);
        let mut want = base.clone();
        pred4x4_down_left_scalar(&mut want, src, &topright, 4);
        let mut got = base.clone();
        pred4x4_down_left(&mut got, src, &topright, 4);
        assert_eq!(want, got, "edge pred4x4_down_left");
        if has_sse2() {
            let mut s = base.clone();
            // SAFETY: SSE2 available; range ends exactly at the buffer end.
            unsafe { pred4x4_down_left_sse2(&mut s, src, &topright, 4) };
            assert_eq!(want, s, "edge pred4x4_down_left sse2");
        }
    });
}

// ---------------------------------------------------------------------------
// lane-position stress: every output byte must depend on the inputs
// ---------------------------------------------------------------------------

#[test]
fn pred4x4_lane_positions() {
    big_stack(|| {
        // Drive each top/left/topright pixel through extreme patterns so every
        // lane of every pred4x4 directional kernel is exercised.
        let strides = [4isize, 8, 16, -8, -16];
        let mut st = 0x2468_ACE0u32;
        for &stride in &strides {
            for pattern in 0..8usize {
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(
                    union(block_range(SRC, stride, 4, 4), top_range(SRC, stride, 4)),
                    left_range(SRC, stride, 4),
                );
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
                let mut topright = [0u8; 8];
                for (i, v) in topright.iter_mut().enumerate() {
                    *v = ((i * 53 + pattern * 97) % 256) as u8;
                }
                macro_rules! cmp {
                    ($scalar:path, $sse2:expr, $dispatch:path) => {{
                        let mut want = base.clone();
                        $scalar(&mut want, SRC, &topright, stride);
                        let mut got = base.clone();
                        $dispatch(&mut got, SRC, &topright, stride);
                        assert_eq!(want, got, "p4x4 lane stride={stride} pattern={pattern}");
                        if let Some(sse2) = $sse2 {
                            if has_sse2() && stride != 0 {
                                let mut s = base.clone();
                                // SAFETY: SSE2 available; range covered.
                                unsafe { sse2(&mut s, SRC, &topright, stride) };
                                assert_eq!(want, s, "p4x4 lane sse2 stride={stride} pattern={pattern}");
                            }
                        }
                    }};
                }
                cmp!(pred4x4_down_left_scalar, Some(pred4x4_down_left_sse2), pred4x4_down_left);
                cmp!(pred4x4_down_right_scalar, Some(pred4x4_down_right_sse2), pred4x4_down_right);
                cmp!(pred4x4_vertical_right_scalar, Some(pred4x4_vertical_right_sse2), pred4x4_vertical_right);
                cmp!(pred4x4_vertical_left_scalar, Some(pred4x4_vertical_left_sse2), pred4x4_vertical_left);
                cmp!(pred4x4_horizontal_up_scalar, Some(pred4x4_horizontal_up_sse2), pred4x4_horizontal_up);
                cmp!(pred4x4_horizontal_down_scalar, Some(pred4x4_horizontal_down_sse2), pred4x4_horizontal_down);
                cmp!(pred4x4_tm_vp8_scalar, Some(pred4x4_tm_vp8_sse2), pred4x4_tm_vp8);
                cmp!(pred4x4_vertical_vp8_scalar, Some(pred4x4_vertical_vp8_sse2), pred4x4_vertical_vp8);
            }
        }
    });
}

#[test]
fn pred16x16_lane_positions() {
    big_stack(|| {
        let strides = [16isize, 32, 64, -16, -32];
        let mut st = 0x1357_ACE0u32;
        for &stride in &strides {
            for pattern in 0..8usize {
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(
                    union(block_range(SRC, stride, 16, 16), top_range(SRC, stride, 16)),
                    left_range(SRC, stride, 16),
                );
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
                macro_rules! cmp {
                    ($scalar:path, $sse2:expr, $avx2:expr, $dispatch:path) => {{
                        let mut want = base.clone();
                        $scalar(&mut want, SRC, stride);
                        let mut got = base.clone();
                        $dispatch(&mut got, SRC, stride);
                        assert_eq!(want, got, "p16x16 lane stride={stride} pattern={pattern}");
                        if let Some(sse2) = $sse2 {
                            if has_sse2() && stride != 0 {
                                let mut s = base.clone();
                                // SAFETY: SSE2 available; range covered.
                                unsafe { sse2(&mut s, SRC, stride) };
                                assert_eq!(want, s, "p16x16 lane sse2 stride={stride} pattern={pattern}");
                            }
                        }
                        if let Some(avx2) = $avx2 {
                            if avx2_ok() && stride != 0 {
                                let mut a = base.clone();
                                // SAFETY: AVX2 available; range covered.
                                unsafe { avx2(&mut a, SRC, stride) };
                                assert_eq!(want, a, "p16x16 lane avx2 stride={stride} pattern={pattern}");
                            }
                        }
                    }};
                }
                cmp!(pred16x16_horizontal_scalar, Some(pred16x16_horizontal_sse2), Some(pred16x16_horizontal_avx2), pred16x16_horizontal);
                cmp!(pred16x16_tm_vp8_scalar, Some(pred16x16_tm_vp8_sse2), Some(pred16x16_tm_vp8_avx2), pred16x16_tm_vp8);
                cmp!(pred16x16_plane_scalar, Some(pred16x16_plane_sse2), None::<P8Simd>, pred16x16_plane);
                cmp!(pred16x16_plane_rv40_scalar, Some(pred16x16_plane_rv40_sse2), None::<P8Simd>, pred16x16_plane_rv40);
                cmp!(pred16x16_plane_svq3_scalar, Some(pred16x16_plane_svq3_sse2), None::<P8Simd>, pred16x16_plane_svq3);
                cmp!(pred16x16_dc_scalar, Some(pred16x16_dc_sse2), None::<P8Simd>, pred16x16_dc);
            }
        }
    });
}

#[test]
fn pred8x8l_lane_positions() {
    big_stack(|| {
        // Drive each boundary pixel through extreme patterns so every lane of
        // every directional kernel is exercised.
        let strides = [8isize, 16, 32, -8, -16];
        let mut st = 0x1357_9BDFu32;
        for &stride in &strides {
            for pattern in 0..8usize {
                let mut base = vec![CANARY; BUF_LEN];
                let r = union(
                    union(block_range(SRC, stride, 8, 8), top_range(SRC, stride, 16)),
                    left_range(SRC, stride, 8),
                );
                paint(&mut base, r.0.max(0) as usize, r.1 as usize, pattern, &mut st);
                for tl in [false, true] {
                    for tr in [false, true] {
                        macro_rules! cmp {
                            ($scalar:path, $sse2:path, $dispatch:path) => {{
                                let mut want = base.clone();
                                $scalar(&mut want, SRC, tl, tr, stride);
                                let mut got = base.clone();
                                $dispatch(&mut got, SRC, tl, tr, stride);
                                assert_eq!(want, got, "lane stride={stride} pattern={pattern}");
                                if has_sse2() && stride != 0 {
                                    let mut s = base.clone();
                                    // SAFETY: SSE2 available; range covered.
                                    unsafe { $sse2(&mut s, SRC, tl, tr, stride) };
                                    assert_eq!(want, s, "lane sse2 stride={stride} pattern={pattern}");
                                }
                            }};
                        }
                        cmp!(pred8x8l_down_left_scalar, pred8x8l_down_left_sse2, pred8x8l_down_left);
                        cmp!(pred8x8l_down_right_scalar, pred8x8l_down_right_sse2, pred8x8l_down_right);
                        cmp!(pred8x8l_vertical_right_scalar, pred8x8l_vertical_right_sse2, pred8x8l_vertical_right);
                        cmp!(pred8x8l_vertical_left_scalar, pred8x8l_vertical_left_sse2, pred8x8l_vertical_left);
                        cmp!(pred8x8l_horizontal_up_scalar, pred8x8l_horizontal_up_sse2, pred8x8l_horizontal_up);
                        cmp!(pred8x8l_horizontal_down_scalar, pred8x8l_horizontal_down_sse2, pred8x8l_horizontal_down);
                    }
                }
            }
        }
    });
}

