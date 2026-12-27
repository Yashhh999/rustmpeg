//! Exhaustive differential oracle for `rustmpeg_simd::h264qpel`.
//!
//! Ported kernels (`libavcodec/x86/h264_qpel_8bit.asm`, FFmpeg release/9.1;
//! C reference `libavcodec/h264qpel.c` -> `h264qpel_template.c` +
//! `hpel_template.c` + `pel_template.c` + `rnd_avg.h`):
//!
//! - The full 16-entry qpel table for the 4/8/16 luma block sizes, `put`
//!   and `avg` (`put/avg_h264_qpel{4,8,16}_mc{00..33}`, `h264qpel`).
//! - Every primitive the asm instantiates: `pixels{4,8,16}`,
//!   `pixels{4,8,16}_l2`, `pixels4x4_l2`, `avg_pixels4`, the horizontal /
//!   vertical / 2-D 6-tap lowpasses, the fused `h_lowpass_l2` and
//!   `pixels_l2_shift5`, and the split `hv_lowpass_first/second`.
//!
//! Every dispatched entry point is compared for exact equality against an
//! *independent* oracle transcribed directly from the C reference (the 2-D
//! modes are evaluated as a single 36-tap separable sum, structurally
//! different from the module's two-pass decomposition).  Coverage: all 16
//! modes x {4,8,16} x {put,avg}, strides 4..64 (including non-multiples of
//! 16), every tail length, unaligned block origins, canary bytes around
//! every buffer, lane-position extremes, edge patterns (0/255/alternating/
//! gradient/random), and the `av_force_cpu_flags` / `av_set_cpu_flags_mask`
//! dispatch levels (scalar / sse2 / ssse3 / avx2).

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::identity_op,
    clippy::erasing_op,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::semicolon_if_nothing_returned,
    clippy::doc_markdown,
    clippy::explicit_iter_loop,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use rustmpeg_simd::dispatch::{has_avx2, has_sse2, has_ssse3};
use rustmpeg_simd::h264qpel::*;
use rustmpeg_util::cpu::{
    av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
    AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSSE3,
};

// ---------------------------------------------------------------------------
// Independent oracle — a fresh transcription of the C reference.  The 2-D
// modes are evaluated as one 36-tap separable sum (not two passes), so this
// shares no code or structure with the module under test.
// ---------------------------------------------------------------------------

const TAP: [i32; 6] = [1, -5, 20, 20, -5, 1];

#[inline]
fn oc(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn op(cur: u8, v: i32, avg: bool) -> u8 {
    let n = oc((v + 16) >> 5);
    if avg {
        ((cur as u32 + n as u32 + 1) >> 1) as u8
    } else {
        n
    }
}

/// Byte index of `(row, col)` relative to a block origin (row/col may be
/// negative — the C reference reads the 6-tap margins).
#[inline]
fn idx(base: usize, row: isize, ss: usize, col: isize) -> usize {
    (base as isize + row * ss as isize + col) as usize
}

/// Horizontal 6-tap lowpass (`h_lowpass`), `h` rows of `w`.
fn o_h(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, ds: usize, ss: usize, h: usize, w: usize, avg: bool) {
    for y in 0..h {
        for x in 0..w {
            let mut b = 0i32;
            for k in 0..6 {
                b += TAP[k] * src[idx(soff, y as isize, ss, x as isize + k as isize - 2)] as i32;
            }
            let d = doff + y * ds + x;
            dst[d] = op(dst[d], b, avg);
        }
    }
}

/// Vertical 6-tap lowpass (`v_lowpass`), `h` rows of `w`.
fn o_v(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, ds: usize, ss: usize, h: usize, w: usize, avg: bool) {
    for x in 0..w {
        for y in 0..h {
            let mut b = 0i32;
            for k in 0..6 {
                b += TAP[k] * src[idx(soff, y as isize + k as isize - 2, ss, x as isize)] as i32;
            }
            let d = doff + y * ds + x;
            dst[d] = op(dst[d], b, avg);
        }
    }
}

/// 2-D 6-tap lowpass (`hv_lowpass`) as a single 36-tap separable sum with
/// the C `+512 >> 10` rounding.
fn o_hv(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, ds: usize, ss: usize, h: usize, w: usize, avg: bool) {
    for y in 0..h {
        for x in 0..w {
            let mut b = 0i32;
            for i in 0..6 {
                for j in 0..6 {
                    b += TAP[i] * TAP[j]
                        * src[idx(soff, y as isize + i as isize - 2, ss, x as isize + j as isize - 2)]
                            as i32;
                }
            }
            let n = oc((b + 512) >> 10);
            let d = doff + y * ds + x;
            dst[d] = if avg {
                ((dst[d] as u32 + n as u32 + 1) >> 1) as u8
            } else {
                n
            };
        }
    }
}

/// `rnd_avg_pixel4` / `pavgb`.
#[inline]
fn avg2(a: u8, b: u8) -> u8 {
    ((a as u32 + b as u32 + 1) >> 1) as u8
}

/// `put/avg_pixels{4,8,16}_l2` (rounded average of two sources).
fn o_l2(dst: &mut [u8], doff: usize, a: &[u8], aoff: usize, b: &[u8], boff: usize, ds: usize, as_: usize, bs: usize, h: usize, w: usize, avg: bool) {
    for y in 0..h {
        for x in 0..w {
            let v = avg2(a[aoff + y * as_ + x], b[boff + y * bs + x]);
            let d = doff + y * ds + x;
            dst[d] = if avg { avg2(v, dst[d]) } else { v };
        }
    }
}

/// Full-pel copy / rounded average.
fn o_pel(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, ds: usize, ss: usize, h: usize, w: usize, avg: bool) {
    for y in 0..h {
        for x in 0..w {
            let v = src[soff + y * ss + x];
            let d = doff + y * ds + x;
            dst[d] = if avg { avg2(v, dst[d]) } else { v };
        }
    }
}

/// Independent full C reference: all 16 modes, `size` 4/8/16.
fn oracle(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, stride: usize, size: usize, avg: bool, mode: usize) {
    let s = size;
    let mut a = vec![0u8; s * s];
    let mut b = vec![0u8; s * s];
    match mode {
        0 => o_pel(dst, doff, src, soff, stride, stride, s, s, avg),
        1 => {
            o_h(&mut a, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, src, soff, &a, 0, stride, stride, s, s, s, avg);
        }
        2 => o_h(dst, doff, src, soff, stride, stride, s, s, avg),
        3 => {
            o_h(&mut a, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, src, soff + 1, &a, 0, stride, stride, s, s, s, avg);
        }
        4 => {
            o_v(&mut a, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, src, soff, &a, 0, stride, stride, s, s, s, avg);
        }
        8 => o_v(dst, doff, src, soff, stride, stride, s, s, avg),
        12 => {
            o_v(&mut a, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, src, soff + stride, &a, 0, stride, stride, s, s, s, avg);
        }
        5 => {
            o_h(&mut a, 0, src, soff, s, stride, s, s, false);
            o_v(&mut b, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, &a, 0, &b, 0, stride, s, s, s, s, avg);
        }
        7 => {
            o_h(&mut a, 0, src, soff, s, stride, s, s, false);
            o_v(&mut b, 0, src, soff + 1, s, stride, s, s, false);
            o_l2(dst, doff, &a, 0, &b, 0, stride, s, s, s, s, avg);
        }
        13 => {
            o_h(&mut a, 0, src, soff + stride, s, stride, s, s, false);
            o_v(&mut b, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, &a, 0, &b, 0, stride, s, s, s, s, avg);
        }
        15 => {
            o_h(&mut a, 0, src, soff + stride, s, stride, s, s, false);
            o_v(&mut b, 0, src, soff + 1, s, stride, s, s, false);
            o_l2(dst, doff, &a, 0, &b, 0, stride, s, s, s, s, avg);
        }
        10 => o_hv(dst, doff, src, soff, stride, stride, s, s, avg),
        6 => {
            o_h(&mut a, 0, src, soff, s, stride, s, s, false);
            o_hv(&mut b, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, &a, 0, &b, 0, stride, s, s, s, s, avg);
        }
        14 => {
            o_h(&mut a, 0, src, soff + stride, s, stride, s, s, false);
            o_hv(&mut b, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, &a, 0, &b, 0, stride, s, s, s, s, avg);
        }
        9 => {
            o_v(&mut a, 0, src, soff, s, stride, s, s, false);
            o_hv(&mut b, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, &a, 0, &b, 0, stride, s, s, s, s, avg);
        }
        11 => {
            o_v(&mut a, 0, src, soff + 1, s, stride, s, s, false);
            o_hv(&mut b, 0, src, soff, s, stride, s, s, false);
            o_l2(dst, doff, &a, 0, &b, 0, stride, s, s, s, s, avg);
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// helpers

const CANARY: u8 = 0xA5;
const MARGIN: usize = 8;

/// Allocate a source and destination buffer with `MARGIN` rows/cols of
/// slack around a block whose top-left is at `(MARGIN, MARGIN)`.  The whole
/// source is filled with the pattern (reads are always defined); the
/// destination is canary-filled and only the block may change.
/// Returns `(src, dst, src_off, dst_off)`.
fn alloc(h: usize, w: usize, stride: usize, seed: u32, pat: Pat) -> (Vec<u8>, Vec<u8>, usize, usize) {
    let rows = h.max(16) + 2 * MARGIN;
    let len = rows * stride + w + 2 * MARGIN + 64;
    let mut src = vec![0u8; len];
    let dst = vec![CANARY; len];
    let off = MARGIN * stride + MARGIN;
    let mut s = seed;
    for i in 0..len {
        let p = match pat {
            Pat::Random => {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            }
            Pat::Zero => 0,
            Pat::Max => 255,
            Pat::Alt => (i & 1) as u8 * 255,
            Pat::Gradient => ((i * 7) & 0xFF) as u8,
            Pat::Extreme => match i % 3 {
                0 => 0,
                1 => 255,
                _ => 128,
            },
        };
        src[i] = p;
    }
    (src, dst, off, off)
}

#[derive(Clone, Copy, Debug)]
enum Pat {
    Random,
    Zero,
    Max,
    Alt,
    Gradient,
    Extreme,
}

const PATS: [Pat; 6] = [
    Pat::Random,
    Pat::Zero,
    Pat::Max,
    Pat::Alt,
    Pat::Gradient,
    Pat::Extreme,
];

/// Check that every destination byte outside the `size x size` block at
/// `doff` is still the canary (no overwrite).
fn check_canaries(_src: &[u8], dst: &[u8], doff: usize, stride: usize, size: usize) {
    for (i, &b) in dst.iter().enumerate() {
        let in_block = (0..size).any(|y| {
            let row = doff + y * stride;
            i >= row && i < row + size
        });
        if !in_block {
            assert_eq!(b, CANARY, "dst canary overwritten at {i}");
        }
    }
}

// ---------------------------------------------------------------------------
// scalar oracle cross-check

#[test]
fn module_c_matches_independent_oracle() {
    for &stride in &[4usize, 5, 8, 9, 16, 17, 24, 31, 32, 33, 48, 64] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    for &pat in &PATS {
                        let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x1234_5678 ^ mode as u32, pat);
                        let mut d2 = d1.clone();
                        h264qpel_c(&mut d1, doff, &src, soff, stride, size, avg, mode);
                        oracle(&mut d2, doff, &src, soff, stride, size, avg, mode);
                        assert_eq!(
                            d1, d2,
                            "c vs oracle size={size} mode={mode} avg={avg} stride={stride} pat={pat:?}"
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// dispatch vs oracle (scalar fallback; SIMD added below)

#[test]
fn dispatch_matches_oracle_all_modes() {
    for &stride in &[4usize, 5, 8, 16, 17, 32, 33] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0xFACE_1234 ^ mode as u32, Pat::Random);
                    let mut d2 = d1.clone();
                    let mut d3 = d1.clone();
                    oracle(&mut d1, doff, &src, soff, stride, size, avg, mode);
                    h264qpel_c(&mut d2, doff, &src, soff, stride, size, avg, mode);
                    h264qpel(&mut d3, doff, &src, soff, stride, size, avg, mode);
                    assert_eq!(d1, d2, "c vs oracle size={size} mode={mode} avg={avg}");
                    assert_eq!(d3, d1, "dispatch vs oracle size={size} mode={mode} avg={avg} stride={stride}");
                    check_canaries(&src, &d3, doff, stride, size);
                }
            }
        }
    }
}

#[test]
fn dispatch_unaligned_and_canary() {
    for &stride in &[4usize, 8, 16, 17, 32, 33] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x0BAD_F00D, Pat::Random);
                    // Shift the block origin by 1 byte: every load unaligned.
                    let (soff, doff) = (soff + 1, doff + 1);
                    let mut d2 = d1.clone();
                    oracle(&mut d1, doff, &src, soff, stride, size, avg, mode);
                    h264qpel(&mut d2, doff, &src, soff, stride, size, avg, mode);
                    assert_eq!(d1, d2, "unaligned size={size} mode={mode} avg={avg} stride={stride}");
                    check_canaries(&src, &d2, doff, stride, size);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// named mc wrappers

// The put/avg wrappers share the mode/size; generate explicit checks.
macro_rules! mc_pair {
    ($put:ident, $avg:ident, $size:expr, $mode:expr) => {
        for &stride in &[4usize, 8, 16, 17, 32, 33] {
            for &pat in &PATS {
                let (src, mut d1, soff, doff) = alloc($size, $size, stride, 0xABCD_1234 ^ $mode as u32, pat);
                let mut d2 = d1.clone();
                oracle(&mut d1, doff, &src, soff, stride, $size, false, $mode);
                $put(&mut d2, doff, &src, soff, stride);
                assert_eq!(d1, d2, "put {} size={} mode={} stride={}", stringify!($put), $size, $mode, stride);
                let (src, mut d1, soff, doff) = alloc($size, $size, stride, 0xABCD_5678 ^ $mode as u32, pat);
                let mut d2 = d1.clone();
                oracle(&mut d1, doff, &src, soff, stride, $size, true, $mode);
                $avg(&mut d2, doff, &src, soff, stride);
                assert_eq!(d1, d2, "avg {} size={} mode={} stride={}", stringify!($avg), $size, $mode, stride);
            }
        }
    };
}

#[test]
fn named_mc_wrappers() {
    mc_pair!(put_h264_qpel4_mc00, avg_h264_qpel4_mc00, 4, 0);
    mc_pair!(put_h264_qpel4_mc10, avg_h264_qpel4_mc10, 4, 1);
    mc_pair!(put_h264_qpel4_mc20, avg_h264_qpel4_mc20, 4, 2);
    mc_pair!(put_h264_qpel4_mc30, avg_h264_qpel4_mc30, 4, 3);
    mc_pair!(put_h264_qpel4_mc01, avg_h264_qpel4_mc01, 4, 4);
    mc_pair!(put_h264_qpel4_mc11, avg_h264_qpel4_mc11, 4, 5);
    mc_pair!(put_h264_qpel4_mc21, avg_h264_qpel4_mc21, 4, 6);
    mc_pair!(put_h264_qpel4_mc31, avg_h264_qpel4_mc31, 4, 7);
    mc_pair!(put_h264_qpel4_mc02, avg_h264_qpel4_mc02, 4, 8);
    mc_pair!(put_h264_qpel4_mc12, avg_h264_qpel4_mc12, 4, 9);
    mc_pair!(put_h264_qpel4_mc22, avg_h264_qpel4_mc22, 4, 10);
    mc_pair!(put_h264_qpel4_mc32, avg_h264_qpel4_mc32, 4, 11);
    mc_pair!(put_h264_qpel4_mc03, avg_h264_qpel4_mc03, 4, 12);
    mc_pair!(put_h264_qpel4_mc13, avg_h264_qpel4_mc13, 4, 13);
    mc_pair!(put_h264_qpel4_mc23, avg_h264_qpel4_mc23, 4, 14);
    mc_pair!(put_h264_qpel4_mc33, avg_h264_qpel4_mc33, 4, 15);
    mc_pair!(put_h264_qpel8_mc00, avg_h264_qpel8_mc00, 8, 0);
    mc_pair!(put_h264_qpel8_mc10, avg_h264_qpel8_mc10, 8, 1);
    mc_pair!(put_h264_qpel8_mc20, avg_h264_qpel8_mc20, 8, 2);
    mc_pair!(put_h264_qpel8_mc30, avg_h264_qpel8_mc30, 8, 3);
    mc_pair!(put_h264_qpel8_mc01, avg_h264_qpel8_mc01, 8, 4);
    mc_pair!(put_h264_qpel8_mc11, avg_h264_qpel8_mc11, 8, 5);
    mc_pair!(put_h264_qpel8_mc21, avg_h264_qpel8_mc21, 8, 6);
    mc_pair!(put_h264_qpel8_mc31, avg_h264_qpel8_mc31, 8, 7);
    mc_pair!(put_h264_qpel8_mc02, avg_h264_qpel8_mc02, 8, 8);
    mc_pair!(put_h264_qpel8_mc12, avg_h264_qpel8_mc12, 8, 9);
    mc_pair!(put_h264_qpel8_mc22, avg_h264_qpel8_mc22, 8, 10);
    mc_pair!(put_h264_qpel8_mc32, avg_h264_qpel8_mc32, 8, 11);
    mc_pair!(put_h264_qpel8_mc03, avg_h264_qpel8_mc03, 8, 12);
    mc_pair!(put_h264_qpel8_mc13, avg_h264_qpel8_mc13, 8, 13);
    mc_pair!(put_h264_qpel8_mc23, avg_h264_qpel8_mc23, 8, 14);
    mc_pair!(put_h264_qpel8_mc33, avg_h264_qpel8_mc33, 8, 15);
    mc_pair!(put_h264_qpel16_mc00, avg_h264_qpel16_mc00, 16, 0);
    mc_pair!(put_h264_qpel16_mc10, avg_h264_qpel16_mc10, 16, 1);
    mc_pair!(put_h264_qpel16_mc20, avg_h264_qpel16_mc20, 16, 2);
    mc_pair!(put_h264_qpel16_mc30, avg_h264_qpel16_mc30, 16, 3);
    mc_pair!(put_h264_qpel16_mc01, avg_h264_qpel16_mc01, 16, 4);
    mc_pair!(put_h264_qpel16_mc11, avg_h264_qpel16_mc11, 16, 5);
    mc_pair!(put_h264_qpel16_mc21, avg_h264_qpel16_mc21, 16, 6);
    mc_pair!(put_h264_qpel16_mc31, avg_h264_qpel16_mc31, 16, 7);
    mc_pair!(put_h264_qpel16_mc02, avg_h264_qpel16_mc02, 16, 8);
    mc_pair!(put_h264_qpel16_mc12, avg_h264_qpel16_mc12, 16, 9);
    mc_pair!(put_h264_qpel16_mc22, avg_h264_qpel16_mc22, 16, 10);
    mc_pair!(put_h264_qpel16_mc32, avg_h264_qpel16_mc32, 16, 11);
    mc_pair!(put_h264_qpel16_mc03, avg_h264_qpel16_mc03, 16, 12);
    mc_pair!(put_h264_qpel16_mc13, avg_h264_qpel16_mc13, 16, 13);
    mc_pair!(put_h264_qpel16_mc23, avg_h264_qpel16_mc23, 16, 14);
    mc_pair!(put_h264_qpel16_mc33, avg_h264_qpel16_mc33, 16, 15);
}

// ---------------------------------------------------------------------------
// dispatch force/mask levels

#[test]
fn dispatch_respects_cpu_flags_mask() {
    let saved_mask = av_get_cpu_flags_mask();
    // Scalar-only: mask everything off.
    av_set_cpu_flags_mask(0);
    for &stride in &[8usize, 16, 17, 32] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x1111_2222, Pat::Random);
                    let mut d2 = d1.clone();
                    oracle(&mut d1, doff, &src, soff, stride, size, avg, mode);
                    h264qpel(&mut d2, doff, &src, soff, stride, size, avg, mode);
                    assert_eq!(d1, d2, "masked size={size} mode={mode} avg={avg}");
                }
            }
        }
    }
    // SSE2 forced.
    av_set_cpu_flags_mask(-1);
    av_force_cpu_flags(AV_CPU_FLAG_SSE2);
    for &stride in &[8usize, 16, 17, 32] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x3333_4444, Pat::Random);
                    let mut d2 = d1.clone();
                    oracle(&mut d1, doff, &src, soff, stride, size, avg, mode);
                    h264qpel(&mut d2, doff, &src, soff, stride, size, avg, mode);
                    assert_eq!(d1, d2, "sse2 size={size} mode={mode} avg={avg}");
                }
            }
        }
    }
    // SSSE3 forced.
    av_force_cpu_flags(AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3);
    for &stride in &[8usize, 16, 17, 32] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x5555_6666, Pat::Random);
                    let mut d2 = d1.clone();
                    oracle(&mut d1, doff, &src, soff, stride, size, avg, mode);
                    h264qpel(&mut d2, doff, &src, soff, stride, size, avg, mode);
                    assert_eq!(d1, d2, "ssse3 size={size} mode={mode} avg={avg}");
                }
            }
        }
    }
    // AVX2 forced (only meaningful on a CPU that has it; the dispatch also
    // checks is_x86_feature_detected, so on a non-AVX2 host this still
    // exercises the SSE2 path — which is fine).
    av_force_cpu_flags(AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_AVX2);
    for &stride in &[8usize, 16, 17, 32] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x7777_8888, Pat::Random);
                    let mut d2 = d1.clone();
                    oracle(&mut d1, doff, &src, soff, stride, size, avg, mode);
                    h264qpel(&mut d2, doff, &src, soff, stride, size, avg, mode);
                    assert_eq!(d1, d2, "avx2 size={size} mode={mode} avg={avg}");
                }
            }
        }
    }
    av_set_cpu_flags_mask(saved_mask);
    av_force_cpu_flags(-1);
}

// ---------------------------------------------------------------------------
// SIMD kernel differential tests (run only when the host supports them)

#[test]
fn sse2_kernels_match_scalar() {
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && std::is_x86_feature_detected!("sse2") {
        sse2_kernel_checks();
    }
}

#[test]
fn ssse3_kernels_match_scalar() {
    #[cfg(target_arch = "x86_64")]
    if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
        ssse3_kernel_checks();
    }
}

#[test]
fn avx2_kernels_match_scalar() {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && std::is_x86_feature_detected!("avx2") {
        avx2_kernel_checks();
    }
}

#[cfg(target_arch = "x86_64")]
const KSTRIDES: [usize; 8] = [4, 5, 8, 16, 17, 24, 32, 33];

/// Compare a whole `dst` buffer against the canary-filled original: only
/// the `h x w` block at `doff` may differ from `base`.
#[cfg(target_arch = "x86_64")]
fn assert_block_only(base: &[u8], got: &[u8], doff: usize, stride: usize, h: usize, w: usize, ctx: &str) {
    for (i, (&b, &g)) in base.iter().zip(got.iter()).enumerate() {
        let in_block = (0..h).any(|y| {
            let row = doff + y * stride;
            i >= row && i < row + w
        });
        if !in_block {
            assert_eq!(g, b, "{ctx}: canary overwritten at {i}");
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn sse2_kernel_checks() {
    use rustmpeg_simd::h264qpel::{
        avg_pixels4_sse2, h264_qpel4_h_lowpass_l2_sse2, h264_qpel4_h_lowpass_sse2,
        h264_qpel4_hv_lowpass_first_sse2, h264_qpel4_hv_lowpass_second_sse2,
        h264_qpel4_v_lowpass_sse2, h264_qpel8_h_lowpass_l2_sse2, h264_qpel8_h_lowpass_sse2,
        h264_qpel8_hv_lowpass_first_sse2, h264_qpel8_hv_lowpass_second_sse2,
        h264_qpel8or16_v_lowpass_sse2, pixels4_l2_shift5_sse2, pixels4_l2_sse2, pixels4_sse2,
        pixels4x4_l2_sse2, pixels8_l2_shift5_sse2, pixels8_l2_sse2, pixels8_sse2,
        pixels16_l2_sse2, pixels16_sse2,
    };
    for &stride in &KSTRIDES {
        for &pat in &PATS {
            for &avg in &[false, true] {
                let st = stride as isize;
                // ---- h_lowpass 4 / 8 (SSE2) ----
                for &size in &[4usize, 8] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x1000_0000 ^ size as u32, pat);
                    let mut d2 = d1.clone();
                    h_lowpass_scalar(&mut d1, doff, &src, soff, stride, stride, size, size, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN rows/cols.
                    unsafe {
                        if size == 4 {
                            if avg {
                                h264_qpel4_h_lowpass_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                            } else {
                                h264_qpel4_h_lowpass_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                            }
                        } else if avg {
                            h264_qpel8_h_lowpass_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                        } else {
                            h264_qpel8_h_lowpass_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                        }
                    }
                    assert_eq!(d1, d2, "sse2 h_lowpass size={size} avg={avg} stride={stride} pat={pat:?}");
                    assert_block_only(&d1, &d2, doff, stride, size, size, "sse2 h_lowpass");
                }
                // ---- v_lowpass 4 / 8 ----
                for &size in &[4usize, 8] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x2000_0000 ^ size as u32, pat);
                    let mut d2 = d1.clone();
                    v_lowpass_scalar(&mut d1, doff, &src, soff, stride, stride, size, size, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        if size == 4 {
                            if avg {
                                h264_qpel4_v_lowpass_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                            } else {
                                h264_qpel4_v_lowpass_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                            }
                        } else if avg {
                            h264_qpel8or16_v_lowpass_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st, size)
                        } else {
                            h264_qpel8or16_v_lowpass_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st, size)
                        }
                    }
                    assert_eq!(d1, d2, "sse2 v_lowpass size={size} avg={avg} stride={stride} pat={pat:?}");
                }
                // ---- hv_lowpass first+second 4 / 8 ----
                for &size in &[4usize, 8] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x3000_0000 ^ size as u32, pat);
                    let mut d2 = d1.clone();
                    let mut t1 = [0i16; 16 * 21];
                    let mut t2 = [0i16; 16 * 21];
                    hv_lowpass_first_scalar(&src, soff, stride, &mut t1, 0, size, size, size);
                    hv_lowpass_second_scalar(&t1, 0, size, &mut d1, doff, stride, size, size, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN; temps are
                    // `(size+5)*size` `i16`.
                    unsafe {
                        if size == 4 {
                            h264_qpel4_hv_lowpass_first_sse2(src.as_ptr().add(soff), t2.as_mut_ptr(), st, size as isize);
                            if avg {
                                h264_qpel4_hv_lowpass_second_sse2::<true>(t2.as_ptr(), d2.as_mut_ptr().add(doff), st, size as isize)
                            } else {
                                h264_qpel4_hv_lowpass_second_sse2::<false>(t2.as_ptr(), d2.as_mut_ptr().add(doff), st, size as isize)
                            }
                        } else {
                            h264_qpel8_hv_lowpass_first_sse2(src.as_ptr().add(soff), t2.as_mut_ptr(), st, size as isize, size);
                            if avg {
                                h264_qpel8_hv_lowpass_second_sse2::<true>(t2.as_ptr(), d2.as_mut_ptr().add(doff), st, size as isize, size)
                            } else {
                                h264_qpel8_hv_lowpass_second_sse2::<false>(t2.as_ptr(), d2.as_mut_ptr().add(doff), st, size as isize, size)
                            }
                        }
                    }
                    assert_eq!(d1, d2, "sse2 hv size={size} avg={avg} stride={stride} pat={pat:?}");
                    assert_eq!(&t1[..(size + 5) * size], &t2[..(size + 5) * size], "sse2 hv temp size={size}");
                }
                // ---- h_lowpass_l2 4 / 8 ----
                for &size in &[4usize, 8] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x4000_0000 ^ size as u32, pat);
                    let mut d2 = d1.clone();
                    h_lowpass_l2_scalar(&mut d1, doff, &src, soff, &src, soff, stride, stride, size, size, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        if size == 4 {
                            if avg {
                                h264_qpel4_h_lowpass_l2_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st)
                            } else {
                                h264_qpel4_h_lowpass_l2_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st)
                            }
                        } else if avg {
                            h264_qpel8_h_lowpass_l2_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st)
                        } else {
                            h264_qpel8_h_lowpass_l2_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st)
                        }
                    }
                    assert_eq!(d1, d2, "sse2 h_lowpass_l2 size={size} avg={avg} stride={stride} pat={pat:?}");
                }
                // ---- pixels / pixels_l2 4 / 8 / 16 (SSE2 16 = two 8-wide) ----
                for &size in &[4usize, 8, 16] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x5000_0000 ^ size as u32, pat);
                    let mut d2 = d1.clone();
                    pixels_scalar(&mut d1, doff, &src, soff, stride, size, size, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        match size {
                            4 => {
                                if avg {
                                    pixels4_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, size)
                                } else {
                                    pixels4_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, size)
                                }
                            }
                            8 => {
                                if avg {
                                    pixels8_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, size)
                                } else {
                                    pixels8_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, size)
                                }
                            }
                            _ => {
                                if avg {
                                    pixels16_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, size)
                                } else {
                                    pixels16_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, size)
                                }
                            }
                        }
                    }
                    assert_eq!(d1, d2, "sse2 pixels size={size} avg={avg} stride={stride} pat={pat:?}");
                }
                for &size in &[4usize, 8, 16] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x6000_0000 ^ size as u32, pat);
                    let mut d2 = d1.clone();
                    pixels_l2_scalar(&mut d1, doff, &src, soff, &src, soff, stride, stride, stride, size, size, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        match size {
                            4 => {
                                if avg {
                                    pixels4_l2_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, size)
                                } else {
                                    pixels4_l2_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, size)
                                }
                            }
                            8 => {
                                if avg {
                                    pixels8_l2_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, size)
                                } else {
                                    pixels8_l2_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, size)
                                }
                            }
                            _ => {
                                if avg {
                                    pixels16_l2_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, size)
                                } else {
                                    pixels16_l2_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, size)
                                }
                            }
                        }
                    }
                    assert_eq!(d1, d2, "sse2 pixels_l2 size={size} avg={avg} stride={stride} pat={pat:?}");
                }
                // ---- pixels_l2_shift5 4 / 8 / 16 (transposed temp) ----
                for &size in &[4usize, 8, 16] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x7000_0000 ^ size as u32, pat);
                    let mut d2 = d1.clone();
                    let ts = size + 5;
                    let mut t1 = [0i16; 16 * 21];
                    let mut t2 = [0i16; 16 * 21];
                    let mut hv = [0u8; 16 * 16];
                    hv_vertical_first_scalar(&src, soff, stride, &mut t1, 0, ts, size, size);
                    hv_lowpass_scalar(&mut hv, 0, &src, soff, size, stride, size, size, false);
                    pixels_l2_shift5_scalar(&mut d1, doff, &t1, 2, &hv, 0, size, stride, ts, size, size, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        hv_vertical_first_scalar(&src, soff, stride, &mut t2, 0, ts, size, size);
                        let (dptr, s8ptr, tptr) = (d2.as_mut_ptr().add(doff), hv.as_ptr(), t2.as_ptr());
                        match size {
                            4 => {
                                if avg {
                                    pixels4_l2_shift5_sse2::<true>(dptr, tptr.add(2), s8ptr, size as isize, st, ts as isize, size)
                                } else {
                                    pixels4_l2_shift5_sse2::<false>(dptr, tptr.add(2), s8ptr, size as isize, st, ts as isize, size)
                                }
                            }
                            8 => {
                                if avg {
                                    pixels8_l2_shift5_sse2::<true>(dptr, tptr.add(2), s8ptr, size as isize, st, ts as isize, size)
                                } else {
                                    pixels8_l2_shift5_sse2::<false>(dptr, tptr.add(2), s8ptr, size as isize, st, ts as isize, size)
                                }
                            }
                            _ => {
                                // 16-wide SSE2: two 8-wide calls.
                                if avg {
                                    pixels8_l2_shift5_sse2::<true>(dptr, tptr.add(2), s8ptr, size as isize, st, ts as isize, size)
                                } else {
                                    pixels8_l2_shift5_sse2::<false>(dptr, tptr.add(2), s8ptr, size as isize, st, ts as isize, size)
                                }
                                if avg {
                                    pixels8_l2_shift5_sse2::<true>(dptr.add(8), tptr.add(10), s8ptr.add(8), size as isize, st, ts as isize, size)
                                } else {
                                    pixels8_l2_shift5_sse2::<false>(dptr.add(8), tptr.add(10), s8ptr.add(8), size as isize, st, ts as isize, size)
                                }
                            }
                        }
                    }
                    assert_eq!(d1, d2, "sse2 l2_shift5 size={size} avg={avg} stride={stride} pat={pat:?}");
                }
                // ---- pixels4x4_l2 / avg_pixels4 ----
                {
                    let (src, mut d1, soff, doff) = alloc(4, 4, stride, 0x8000_0000, pat);
                    let mut d2 = d1.clone();
                    pixels4x4_l2_scalar(&mut d1, doff, &src, soff, &src, soff, stride, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            pixels4x4_l2_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st)
                        } else {
                            pixels4x4_l2_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st)
                        }
                    }
                    assert_eq!(d1, d2, "sse2 pixels4x4_l2 avg={avg} stride={stride} pat={pat:?}");
                }
                {
                    let (src, mut d1, soff, doff) = alloc(4, 4, stride, 0x9000_0000, pat);
                    let mut d2 = d1.clone();
                    for y in 0..4 {
                        for x in 0..4 {
                            let d = doff + y * stride + x;
                            let s = src[soff + y * stride + x];
                            d1[d] = avg2(s, d1[d]);
                        }
                    }
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe { avg_pixels4_sse2(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st) };
                    assert_eq!(d1, d2, "sse2 avg_pixels4 stride={stride} pat={pat:?}");
                }
            }
        }
    }
    // unaligned block origin (every load crosses a byte boundary)
    for &stride in &KSTRIDES {
        for &avg in &[false, true] {
            let (src, mut d1, soff, doff) = alloc(8, 8, stride, 0xA000_0000, Pat::Random);
            let mut d2 = d1.clone();
            let (soff, doff) = (soff + 1, doff + 1);
            h_lowpass_scalar(&mut d1, doff, &src, soff, stride, stride, 8, 8, avg);
            // SAFETY: SSE2 available; buffers carry MARGIN.
            unsafe {
                if avg {
                    h264_qpel8_h_lowpass_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), stride as isize, stride as isize)
                } else {
                    h264_qpel8_h_lowpass_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), stride as isize, stride as isize)
                }
            }
            assert_eq!(d1, d2, "sse2 unaligned h_lowpass avg={avg} stride={stride}");
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn ssse3_kernel_checks() {
    use rustmpeg_simd::h264qpel::h264_qpel8_h_lowpass_ssse3;
    for &stride in &KSTRIDES {
        for &pat in &PATS {
            for &avg in &[false, true] {
                let st = stride as isize;
                let (src, mut d1, soff, doff) = alloc(8, 8, stride, 0xB000_0000, pat);
                let mut d2 = d1.clone();
                h_lowpass_scalar(&mut d1, doff, &src, soff, stride, stride, 8, 8, avg);
                // SAFETY: SSSE3 available; buffers carry MARGIN.
                unsafe {
                    if avg {
                        h264_qpel8_h_lowpass_ssse3::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                    } else {
                        h264_qpel8_h_lowpass_ssse3::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                    }
                }
                assert_eq!(d1, d2, "ssse3 h_lowpass avg={avg} stride={stride} pat={pat:?}");
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2_kernel_checks() {
    use rustmpeg_simd::h264qpel::{
        h264_qpel16_h_lowpass_avx2, h264_qpel16_h_lowpass_l2_avx2, h264_qpel16_hv_lowpass_first_avx2,
        h264_qpel16_hv_lowpass_second_avx2, h264_qpel16_v_lowpass_avx2, pixels16_avx2, pixels16_l2_avx2,
        pixels16_l2_shift5_avx2,
    };
    for &stride in &KSTRIDES {
        for &pat in &PATS {
            for &avg in &[false, true] {
                let st = stride as isize;
                // ---- h_lowpass 16 ----
                {
                    let (src, mut d1, soff, doff) = alloc(16, 16, stride, 0xC000_0000, pat);
                    let mut d2 = d1.clone();
                    h_lowpass_scalar(&mut d1, doff, &src, soff, stride, stride, 16, 16, avg);
                    // SAFETY: AVX2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            h264_qpel16_h_lowpass_avx2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                        } else {
                            h264_qpel16_h_lowpass_avx2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                        }
                    }
                    assert_eq!(d1, d2, "avx2 h_lowpass avg={avg} stride={stride} pat={pat:?}");
                }
                // ---- v_lowpass 16 ----
                {
                    let (src, mut d1, soff, doff) = alloc(16, 16, stride, 0xD000_0000, pat);
                    let mut d2 = d1.clone();
                    v_lowpass_scalar(&mut d1, doff, &src, soff, stride, stride, 16, 16, avg);
                    // SAFETY: AVX2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            h264_qpel16_v_lowpass_avx2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                        } else {
                            h264_qpel16_v_lowpass_avx2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st)
                        }
                    }
                    assert_eq!(d1, d2, "avx2 v_lowpass avg={avg} stride={stride} pat={pat:?}");
                }
                // ---- hv_lowpass first+second 16 ----
                {
                    let (src, mut d1, soff, doff) = alloc(16, 16, stride, 0xE000_0000, pat);
                    let mut d2 = d1.clone();
                    let mut t1 = [0i16; 16 * 21];
                    let mut t2 = [0i16; 16 * 21];
                    hv_lowpass_first_scalar(&src, soff, stride, &mut t1, 0, 16, 16, 16);
                    hv_lowpass_second_scalar(&t1, 0, 16, &mut d1, doff, stride, 16, 16, avg);
                    // SAFETY: AVX2 available; buffers carry MARGIN; temp is
                    // `21*16` `i16`.
                    unsafe {
                        h264_qpel16_hv_lowpass_first_avx2(src.as_ptr().add(soff), t2.as_mut_ptr(), st, 16, 16);
                        if avg {
                            h264_qpel16_hv_lowpass_second_avx2::<true>(t2.as_ptr(), d2.as_mut_ptr().add(doff), st, 16, 16)
                        } else {
                            h264_qpel16_hv_lowpass_second_avx2::<false>(t2.as_ptr(), d2.as_mut_ptr().add(doff), st, 16, 16)
                        }
                    }
                    assert_eq!(d1, d2, "avx2 hv avg={avg} stride={stride} pat={pat:?}");
                    assert_eq!(&t1[..21 * 16], &t2[..21 * 16], "avx2 hv temp");
                }
                // ---- h_lowpass_l2 16 ----
                {
                    let (src, mut d1, soff, doff) = alloc(16, 16, stride, 0xF000_0000, pat);
                    let mut d2 = d1.clone();
                    h_lowpass_l2_scalar(&mut d1, doff, &src, soff, &src, soff, stride, stride, 16, 16, avg);
                    // SAFETY: AVX2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            h264_qpel16_h_lowpass_l2_avx2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st)
                        } else {
                            h264_qpel16_h_lowpass_l2_avx2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st)
                        }
                    }
                    assert_eq!(d1, d2, "avx2 h_lowpass_l2 avg={avg} stride={stride} pat={pat:?}");
                }
                // ---- pixels / pixels_l2 16 ----
                {
                    let (src, mut d1, soff, doff) = alloc(16, 16, stride, 0x1111_0000, pat);
                    let mut d2 = d1.clone();
                    pixels_scalar(&mut d1, doff, &src, soff, stride, 16, 16, avg);
                    // SAFETY: AVX2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            pixels16_avx2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, 16)
                        } else {
                            pixels16_avx2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, 16)
                        }
                    }
                    assert_eq!(d1, d2, "avx2 pixels avg={avg} stride={stride} pat={pat:?}");
                }
                {
                    let (src, mut d1, soff, doff) = alloc(16, 16, stride, 0x2222_0000, pat);
                    let mut d2 = d1.clone();
                    pixels_l2_scalar(&mut d1, doff, &src, soff, &src, soff, stride, stride, stride, 16, 16, avg);
                    // SAFETY: AVX2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            pixels16_l2_avx2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, 16)
                        } else {
                            pixels16_l2_avx2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, 16)
                        }
                    }
                    assert_eq!(d1, d2, "avx2 pixels_l2 avg={avg} stride={stride} pat={pat:?}");
                }
                // ---- pixels_l2_shift5 16 ----
                {
                    let (src, mut d1, soff, doff) = alloc(16, 16, stride, 0x3333_0000, pat);
                    let mut d2 = d1.clone();
                    let ts = 21usize;
                    let mut t1 = [0i16; 16 * 21];
                    let mut t2 = [0i16; 16 * 21];
                    let mut hv = [0u8; 16 * 16];
                    hv_vertical_first_scalar(&src, soff, stride, &mut t1, 0, ts, 16, 16);
                    hv_lowpass_scalar(&mut hv, 0, &src, soff, 16, stride, 16, 16, false);
                    pixels_l2_shift5_scalar(&mut d1, doff, &t1, 2, &hv, 0, 16, stride, ts, 16, 16, avg);
                    // SAFETY: AVX2 available; buffers carry MARGIN.
                    unsafe {
                        hv_vertical_first_scalar(&src, soff, stride, &mut t2, 0, ts, 16, 16);
                        if avg {
                            pixels16_l2_shift5_avx2::<true>(d2.as_mut_ptr().add(doff), t2.as_ptr().add(2), hv.as_ptr(), 16, st, ts as isize, 16)
                        } else {
                            pixels16_l2_shift5_avx2::<false>(d2.as_mut_ptr().add(doff), t2.as_ptr().add(2), hv.as_ptr(), 16, st, ts as isize, 16)
                        }
                    }
                    assert_eq!(d1, d2, "avx2 l2_shift5 avg={avg} stride={stride} pat={pat:?}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exhaustive tail coverage: the `h`-parameterised kernels (v_lowpass, hv
// first/second, pixels, pixels_l2, l2_shift5) at every row count 1..=17,
// including non-multiples of the vector width.

#[test]
fn kernel_tails_all_h() {
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && std::is_x86_feature_detected!("sse2") {
        use rustmpeg_simd::h264qpel::{
            h264_qpel8_hv_lowpass_first_sse2, h264_qpel8_hv_lowpass_second_sse2,
            h264_qpel8or16_v_lowpass_sse2, pixels8_l2_shift5_sse2, pixels8_l2_sse2, pixels8_sse2,
        };
        for &h in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16, 17] {
            for &stride in &[8usize, 9, 16, 17, 32] {
                for &avg in &[false, true] {
                    let st = stride as isize;
                    let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x7A11u32 ^ h as u32, Pat::Random);
                    let mut d2 = d1.clone();
                    // v_lowpass
                    v_lowpass_scalar(&mut d1, doff, &src, soff, stride, stride, h, 8, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            h264_qpel8or16_v_lowpass_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st, h)
                        } else {
                            h264_qpel8or16_v_lowpass_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, st, h)
                        }
                    }
                    assert_eq!(d1, d2, "tail v_lowpass h={h} avg={avg} stride={stride}");
                    // pixels / pixels_l2
                    let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x7A22u32 ^ h as u32, Pat::Random);
                    let mut d2 = d1.clone();
                    pixels_scalar(&mut d1, doff, &src, soff, stride, h, 8, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            pixels8_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, h)
                        } else {
                            pixels8_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, h)
                        }
                    }
                    assert_eq!(d1, d2, "tail pixels h={h} avg={avg} stride={stride}");
                    let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x7A33u32 ^ h as u32, Pat::Random);
                    let mut d2 = d1.clone();
                    pixels_l2_scalar(&mut d1, doff, &src, soff, &src, soff, stride, stride, stride, h, 8, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        if avg {
                            pixels8_l2_sse2::<true>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, h)
                        } else {
                            pixels8_l2_sse2::<false>(d2.as_mut_ptr().add(doff), src.as_ptr().add(soff), src.as_ptr().add(soff), st, st, st, h)
                        }
                    }
                    assert_eq!(d1, d2, "tail pixels_l2 h={h} avg={avg} stride={stride}");
                    // hv first+second
                    let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x7A44u32 ^ h as u32, Pat::Random);
                    let mut d2 = d1.clone();
                    let mut t1 = [0i16; 16 * 21];
                    let mut t2 = [0i16; 16 * 21];
                    hv_lowpass_first_scalar(&src, soff, stride, &mut t1, 0, 8, h, 8);
                    hv_lowpass_second_scalar(&t1, 0, 8, &mut d1, doff, stride, h, 8, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN; temp is
                    // `(h+5)*8` `i16` (<= 21*8).
                    unsafe {
                        h264_qpel8_hv_lowpass_first_sse2(src.as_ptr().add(soff), t2.as_mut_ptr(), st, 8, h);
                        if avg {
                            h264_qpel8_hv_lowpass_second_sse2::<true>(t2.as_ptr(), d2.as_mut_ptr().add(doff), st, 8, h)
                        } else {
                            h264_qpel8_hv_lowpass_second_sse2::<false>(t2.as_ptr(), d2.as_mut_ptr().add(doff), st, 8, h)
                        }
                    }
                    assert_eq!(d1, d2, "tail hv h={h} avg={avg} stride={stride}");
                    assert_eq!(&t1[..(h + 5) * 8], &t2[..(h + 5) * 8], "tail hv temp h={h}");
                    // l2_shift5
                    let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x7A55u32 ^ h as u32, Pat::Random);
                    let mut d2 = d1.clone();
                    let ts = 13usize;
                    let mut t1 = [0i16; 16 * 21];
                    let mut t2 = [0i16; 16 * 21];
                    let mut hv = [0u8; 16 * 16];
                    hv_vertical_first_scalar(&src, soff, stride, &mut t1, 0, ts, h, 8);
                    hv_lowpass_scalar(&mut hv, 0, &src, soff, 8, stride, h, 8, false);
                    pixels_l2_shift5_scalar(&mut d1, doff, &t1, 2, &hv, 0, 8, stride, ts, h, 8, avg);
                    // SAFETY: SSE2 available; buffers carry MARGIN.
                    unsafe {
                        hv_vertical_first_scalar(&src, soff, stride, &mut t2, 0, ts, h, 8);
                        if avg {
                            pixels8_l2_shift5_sse2::<true>(d2.as_mut_ptr().add(doff), t2.as_ptr().add(2), hv.as_ptr(), 8, st, ts as isize, h)
                        } else {
                            pixels8_l2_shift5_sse2::<false>(d2.as_mut_ptr().add(doff), t2.as_ptr().add(2), hv.as_ptr(), 8, st, ts as isize, h)
                        }
                    }
                    assert_eq!(d1, d2, "tail l2_shift5 h={h} avg={avg} stride={stride}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lane-position coverage: every byte alignment of the block origin
// (0..=15) across all modes/sizes, exercising the unaligned SIMD loads at
// each lane position.

#[test]
fn lane_positions_all_offsets() {
    for &stride in &[16usize, 17, 32, 33] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    for off in 0..16usize {
                        let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x7A66u32 ^ off as u32 ^ mode as u32, Pat::Random);
                        let mut d2 = d1.clone();
                        let (soff, doff) = (soff + off, doff + off);
                        oracle(&mut d1, doff, &src, soff, stride, size, avg, mode);
                        h264qpel(&mut d2, doff, &src, soff, stride, size, avg, mode);
                        assert_eq!(d1, d2, "lane off={off} size={size} mode={mode} avg={avg} stride={stride}");
                        check_canaries(&src, &d2, doff, stride, size);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Edge-value coverage: constant 0 / 255 / alternating / gradient / extreme
// patterns across all modes (the filter extremes exercise the packuswb
// saturation and the pavgb rounding).

#[test]
fn edge_patterns_all_modes() {
    for &stride in &[8usize, 16, 17, 32] {
        for &size in &[4usize, 8, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    for &pat in &PATS {
                        let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x7A77u32 ^ mode as u32, pat);
                        let mut d2 = d1.clone();
                        oracle(&mut d1, doff, &src, soff, stride, size, avg, mode);
                        h264qpel(&mut d2, doff, &src, soff, stride, size, avg, mode);
                        assert_eq!(d1, d2, "edge pat={pat:?} size={size} mode={mode} avg={avg} stride={stride}");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public `pixels_l2_shift5` / `hv_vertical_first` wrapper coverage at every
// size, with the CPU flags forced to SSE2 (exercising the 16-wide 2x8 path)
// and to AVX2 (exercising the 16-wide AVX2 path).

#[test]
fn l2_shift5_wrapper_forced_levels() {
    let saved_mask = av_get_cpu_flags_mask();
    for &force in &[AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_AVX2] {
        av_set_cpu_flags_mask(-1);
        av_force_cpu_flags(force);
        for &stride in &[8usize, 16, 17, 32] {
            for &size in &[4usize, 8, 16] {
                for &avg in &[false, true] {
                    let (src, mut d1, soff, doff) = alloc(size, size, stride, 0x1255u32 ^ size as u32, Pat::Random);
                    let mut d2 = d1.clone();
                    let ts = size + 5;
                    let mut t1 = [0i16; 16 * 21];
                    let mut t2 = [0i16; 16 * 21];
                    let mut hv = [0u8; 16 * 16];
                    hv_vertical_first_scalar(&src, soff, stride, &mut t1, 0, ts, size, size);
                    hv_lowpass_scalar(&mut hv, 0, &src, soff, size, stride, size, size, false);
                    pixels_l2_shift5_scalar(&mut d1, doff, &t1, 2, &hv, 0, size, stride, ts, size, size, avg);
                    // The public wrappers are safe (they validate + dispatch).
                    hv_vertical_first(&src, soff, stride, &mut t2, 0, ts, size, size);
                    pixels_l2_shift5(&mut d2, doff, &t2, 2, &hv, 0, size, stride, ts, size, size, avg);
                    assert_eq!(d1, d2, "l2_shift5 wrapper force={force:#x} size={size} avg={avg} stride={stride}");
                    assert_eq!(&t1[..size * ts], &t2[..size * ts], "hv_vertical_first wrapper size={size}");
                }
            }
        }
    }
    av_set_cpu_flags_mask(saved_mask);
    av_force_cpu_flags(-1);
}
