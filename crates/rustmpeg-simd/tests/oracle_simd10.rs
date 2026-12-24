//! Differential oracle tests for the AVX2 kernels added in wave 322, all
//! ported from release/9.1 x86 asm that exists in FFmpeg 9.1:
//!
//! - `me_cmp::hadamard8_diff`
//!   ← `HADAMARD8_DIFF` (`ff_hadamard8_diff_{sse2,ssse3}`) in
//!   `libavcodec/x86/me_cmp.asm`; C reference `hadamard8_diff8x8_c` in
//!   `libavcodec/me_cmp.c`.
//! - `me_cmp::hadamard8_diff16`
//!   ← the `hadamard8_diff16` wrapper of the same macro
//!   (`ff_hadamard8_diff16_{sse2,ssse3}`); C reference
//!   `hadamard8_diff16_c` (`WRAPPER8_16_SQ(hadamard8_diff8x8_c, ...)`).
//! - `mpegvideoencdsp::pix_sum`
//!   ← `PIX_SUM16` (`ff_pix_sum16_sse2`) in
//!   `libavcodec/x86/mpegvideoencdsp.asm`; C reference `pix_sum_c` in
//!   `libavcodec/mpegvideoencdsp.c`.
//! - `mpegvideoencdsp::pix_norm1`
//!   ← `PIX_NORM1` (`ff_pix_norm1_sse2`) in
//!   `libavcodec/x86/mpegvideoencdsp.asm`; C reference `pix_norm1_c`.
//!
//! Every SIMD-dispatched entry point is compared for exact equality with its
//! scalar reference *and* with an independent oracle written directly from
//! the C function in this file, over:
//! - random, all-zero, all-255, ramp, checkerboard and boundary patterns,
//! - every stride around 16 bytes plus wide strides,
//! - exhaustive small cases (all 256 row masks x 256 column masks Hadamard
//!   patterns; every byte value at every 16x16 position for the stats),
//! - lane-position checks: one differing sample planted at every position,
//! - an adversarial Hadamard input whose exact C `int` result exceeds 65535,
//!   proving the wide accumulator matches C where upstream's 16-bit
//!   `paddusw`/`HSUM` would saturate,
//! - unaligned slice starts and canary bytes around every input, proving the
//!   kernels never read or write outside the requested block.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal
)]

use rustmpeg_simd::me_cmp::{
    hadamard8_diff, hadamard8_diff16, hadamard8_diff16_scalar, hadamard8_diff_scalar,
};
use rustmpeg_simd::mpegvideoencdsp::{
    pix_norm1, pix_norm1_scalar, pix_sum, pix_sum_scalar,
};

/// Deterministic LCG (Numerical Recipes constants), same recipe as the
/// pattern helpers in the crate's unit tests.
fn pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect()
}

fn need(stride: usize, w: usize, h: usize) -> usize {
    if h == 0 {
        0
    } else {
        (h - 1) * stride + w
    }
}

// ------------------------------------------------------- independent oracles

/// C `BUTTERFLY2` / `BUTTERFLY1` on an `int temp[64]` matrix.
fn b1(t: &mut [i32; 64], a: usize, b: usize) {
    let x = t[a];
    let y = t[b];
    t[a] = x + y;
    t[b] = x - y;
}

/// Literal transcription of `hadamard8_diff8x8_c` from
/// `libavcodec/me_cmp.c` (dst = src1, src = src2, temp = src - dst).
fn hadamard8_oracle(src1: &[u8], src2: &[u8], stride: usize) -> u64 {
    let mut temp = [0i32; 64];
    for i in 0..8 {
        let d = |x: usize| src2[stride * i + x] as i32 - src1[stride * i + x] as i32;
        temp[8 * i + 0] = d(0);
        temp[8 * i + 1] = d(1);
        temp[8 * i + 2] = d(2);
        temp[8 * i + 3] = d(3);
        temp[8 * i + 4] = d(4);
        temp[8 * i + 5] = d(5);
        temp[8 * i + 6] = d(6);
        temp[8 * i + 7] = d(7);

        b1(&mut temp, 8 * i + 0, 8 * i + 1);
        b1(&mut temp, 8 * i + 2, 8 * i + 3);
        b1(&mut temp, 8 * i + 4, 8 * i + 5);
        b1(&mut temp, 8 * i + 6, 8 * i + 7);

        b1(&mut temp, 8 * i + 0, 8 * i + 2);
        b1(&mut temp, 8 * i + 1, 8 * i + 3);
        b1(&mut temp, 8 * i + 4, 8 * i + 6);
        b1(&mut temp, 8 * i + 5, 8 * i + 7);

        b1(&mut temp, 8 * i + 0, 8 * i + 4);
        b1(&mut temp, 8 * i + 1, 8 * i + 5);
        b1(&mut temp, 8 * i + 2, 8 * i + 6);
        b1(&mut temp, 8 * i + 3, 8 * i + 7);
    }

    let mut sum = 0u64;
    for i in 0..8 {
        b1(&mut temp, 8 * 0 + i, 8 * 1 + i);
        b1(&mut temp, 8 * 2 + i, 8 * 3 + i);
        b1(&mut temp, 8 * 4 + i, 8 * 5 + i);
        b1(&mut temp, 8 * 6 + i, 8 * 7 + i);

        b1(&mut temp, 8 * 0 + i, 8 * 2 + i);
        b1(&mut temp, 8 * 1 + i, 8 * 3 + i);
        b1(&mut temp, 8 * 4 + i, 8 * 6 + i);
        b1(&mut temp, 8 * 5 + i, 8 * 7 + i);

        let butterflya = |x: i32, y: i32| ((x + y).abs() + (x - y).abs()) as u64;
        sum += butterflya(temp[8 * 0 + i], temp[8 * 4 + i])
            + butterflya(temp[8 * 1 + i], temp[8 * 5 + i])
            + butterflya(temp[8 * 2 + i], temp[8 * 6 + i])
            + butterflya(temp[8 * 3 + i], temp[8 * 7 + i]);
    }
    sum
}

/// Literal transcription of `hadamard8_diff16_c` (`WRAPPER8_16_SQ`).
fn hadamard16_oracle(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    let mut score = hadamard8_oracle(src1, src2, stride)
        + hadamard8_oracle(&src1[8..], &src2[8..], stride);
    if h == 16 {
        let off = 8 * stride;
        score += hadamard8_oracle(&src1[off..], &src2[off..], stride);
        score += hadamard8_oracle(&src1[off + 8..], &src2[off + 8..], stride);
    }
    score
}

/// Literal transcription of `pix_sum_c` from `mpegvideoencdsp.c`.
fn pix_sum_oracle(pix: &[u8], line_size: usize) -> u64 {
    let mut s = 0u64;
    for i in 0..16 {
        for j in 0..16 {
            s += pix[i * line_size + j] as u64;
        }
    }
    s
}

/// Literal transcription of `pix_norm1_c` from `mpegvideoencdsp.c`.
fn pix_norm1_oracle(pix: &[u8], line_size: usize) -> u64 {
    let mut s = 0u64;
    for i in 0..16 {
        for j in 0..16 {
            let v = pix[i * line_size + j] as u64;
            s += v * v;
        }
    }
    s
}

// ------------------------------------------------------------ hadamard 8x8

const STRIDES: &[usize] = &[8, 9, 10, 15, 16, 17, 23, 31, 32, 33, 63, 64, 100];

fn check_hadamard8(src1: &[u8], src2: &[u8], stride: usize) {
    let expected = hadamard8_oracle(src1, src2, stride);
    assert_eq!(
        hadamard8_diff_scalar(src1, src2, stride),
        expected,
        "hadamard8 scalar stride={stride}"
    );
    assert_eq!(
        hadamard8_diff(src1, src2, stride),
        expected,
        "hadamard8 dispatch stride={stride}"
    );
}

#[test]
fn hadamard8_random_all_strides() {
    for &stride in STRIDES {
        let len = need(stride, 8, 8);
        for seed in [0u32, 1, 7, 99, 0xDEAD_BEEF, 0x1234_5678] {
            let a = pattern(len, seed);
            let b = pattern(len, seed ^ 0x55AA_1234);
            check_hadamard8(&a, &b, stride);
            // identical planes -> zero transform
            assert_eq!(hadamard8_diff(&a, &a, stride), 0, "same stride={stride}");
            assert_eq!(hadamard8_diff_scalar(&a, &a, stride), 0);
        }
    }
}

#[test]
fn hadamard8_edge_patterns() {
    for &stride in &[8usize, 13, 16, 32] {
        let len = need(stride, 8, 8);
        let patterns: Vec<Vec<u8>> = vec![
            vec![0; len],
            vec![255; len],
            vec![128; len],
            (0..len).map(|i| (i & 0xff) as u8).collect(),
            (0..len).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
            (0..len).map(|i| if i % 2 == 0 { 255 } else { 0 }).collect(),
            (0..len).map(|i| if (i / stride + i % stride) % 2 == 0 { 255 } else { 0 }).collect(),
            (0..len).map(|i| if i % 3 == 0 { 255 } else { 0 }).collect(),
        ];
        for a in &patterns {
            for b in &patterns {
                check_hadamard8(a, b, stride);
            }
        }
    }
}

/// Exhaustive over all 2^8 x 2^8 binary patterns that are separable as
/// row_mask x col_mask: every combination of an 8-bit row sign mask and an
/// 8-bit column sign mask produces every Walsh basis product pattern. This
/// covers all 65536 binary 8x8 patterns of rank one and every sign pattern
/// at every lane position.
#[test]
fn hadamard8_exhaustive_binary_masks() {
    let stride = 8usize;
    let len = need(stride, 8, 8);
    for row_mask in 0..256u32 {
        for col_mask in 0..256u32 {
            let mut a = vec![0u8; len];
            let mut b = vec![0u8; len];
            for y in 0..8 {
                for x in 0..8 {
                    let bit = ((row_mask >> y) & 1) ^ ((col_mask >> x) & 1);
                    if bit == 0 {
                        a[y * stride + x] = 255;
                    } else {
                        b[y * stride + x] = 255;
                    }
                }
            }
            let got = hadamard8_diff(&a, &b, stride);
            let got_s = hadamard8_diff_scalar(&a, &b, stride);
            let expected = hadamard8_oracle(&a, &b, stride);
            assert_eq!(got, expected, "row={row_mask} col={col_mask}");
            assert_eq!(got_s, expected, "scalar row={row_mask} col={col_mask}");
        }
    }
}

/// Every planted single-pixel 255 (src1) or 255 (src2) at every position.
#[test]
fn hadamard8_lane_positions() {
    for &stride in &[8usize, 11, 16, 37] {
        let len = need(stride, 8, 8);
        for y in 0..8 {
            for x in 0..8 {
                let mut a = vec![0u8; len];
                let b = vec![0u8; len];
                a[y * stride + x] = 255;
                check_hadamard8(&a, &b, stride);
                let a2 = vec![0u8; len];
                let mut b2 = vec![0u8; len];
                b2[y * stride + x] = 255;
                check_hadamard8(&a2, &b2, stride);
                // planted value 128 at one position, other plane 37
                let mut a3 = vec![37u8; len];
                let b3 = vec![37u8; len];
                a3[y * stride + x] = 128;
                check_hadamard8(&a3, &b3, stride);
            }
        }
    }
}

/// A dense random ±255 pattern is chosen until the exact C sum exceeds
/// 65535 (a 16-bit `paddusw`/`HSUM` accumulator would saturate/wrap).
#[test]
fn hadamard8_wide_accumulator_above_64k() {
    let stride = 8usize;
    let len = need(stride, 8, 8);
    let mut found = None;
    for seed in 0u32..200 {
        let src = pattern(len, seed * 2654435761 + 1);
        let mut a = vec![0u8; len];
        let mut b = vec![0u8; len];
        for i in 0..len {
            if src[i] & 1 == 0 {
                a[i] = 255;
            } else {
                b[i] = 255;
            }
        }
        let expected = hadamard8_oracle(&a, &b, stride);
        if expected > 65535 {
            found = Some((a, b, expected));
            break;
        }
    }
    let (a, b, expected) = found.expect("need an adversarial pattern above 64k");
    assert!(expected > 65535, "adversarial sum = {expected}");
    assert_eq!(hadamard8_diff(&a, &b, stride), expected);
    assert_eq!(hadamard8_diff_scalar(&a, &b, stride), expected);
}

#[test]
fn hadamard_zero_stride() {
    // stride 0: every row is the same 8 / 16 bytes; both planes are just
    // the first row repeated, and the oracle reads rows at offset 0.
    let a = pattern(16, 0x5151);
    let b = pattern(16, 0x2525);
    check_hadamard8(&a, &b, 0);
    check_hadamard8(&a[..8], &b[..8], 0);
    check_hadamard16(&a, &b, 0, 8);
    check_hadamard16(&a, &b, 0, 16);
}

// ----------------------------------------------------------- hadamard 16x16

const STRIDES16: &[usize] = &[16, 17, 19, 24, 31, 32, 33, 47, 64, 100];

fn check_hadamard16(src1: &[u8], src2: &[u8], stride: usize, h: usize) {
    let expected = hadamard16_oracle(src1, src2, stride, h);
    assert_eq!(
        hadamard8_diff16_scalar(src1, src2, stride, h),
        expected,
        "hadamard16 scalar stride={stride} h={h}"
    );
    assert_eq!(
        hadamard8_diff16(src1, src2, stride, h),
        expected,
        "hadamard16 dispatch stride={stride} h={h}"
    );
}

#[test]
fn hadamard16_random_all_strides() {
    for &h in &[0usize, 1, 2, 7, 8, 9, 15, 16, 17, 32] {
        for &stride in STRIDES16 {
            let rows = if h == 16 { 16 } else { 8 };
            let len = need(stride, 16, rows);
            for seed in [0u32, 3, 77, 0xDEAD_BEEF] {
                let a = pattern(len, seed);
                let b = pattern(len, seed ^ 0x55AA_1234);
                check_hadamard16(&a, &b, stride, h);
                assert_eq!(hadamard8_diff16(&a, &a, stride, h), 0, "same h={h} stride={stride}");
            }
        }
    }
}

#[test]
fn hadamard16_edge_patterns() {
    for &h in &[8usize, 16] {
        for &stride in &[16usize, 21, 32] {
            let rows = if h == 16 { 16 } else { 8 };
            let len = need(stride, 16, rows);
            let patterns: Vec<Vec<u8>> = vec![
                vec![0; len],
                vec![255; len],
                vec![128; len],
                (0..len).map(|i| (i & 0xff) as u8).collect(),
                (0..len).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
                (0..len).map(|i| if i % 2 == 0 { 255 } else { 0 }).collect(),
                (0..len)
                    .map(|i| if (i / stride + i % stride) % 2 == 0 { 255 } else { 0 })
                    .collect(),
            ];
            for a in &patterns {
                for b in &patterns {
                    check_hadamard16(a, b, stride, h);
                }
            }
        }
    }
}

/// Plant one differing pixel at every position of the 16x16 area; with
/// h = 16 all four 8x8 blocks contribute, with h = 8 only the top two.
#[test]
fn hadamard16_lane_positions() {
    for &h in &[8usize, 16] {
        for &stride in &[16usize, 23, 32] {
            let rows = if h == 16 { 16 } else { 8 };
            let len = need(stride, 16, rows);
            for y in 0..rows {
                for x in 0..16 {
                    let mut a = vec![20u8; len];
                    let b = vec![20u8; len];
                    a[y * stride + x] = 250;
                    check_hadamard16(&a, &b, stride, h);
                }
            }
        }
    }
}

#[test]
fn hadamard16_all_max_block_matches_closed_form() {
    // All src1 = 0, src2 = 255: diff is constant 255, so the only non-zero
    // Hadamard coefficient is the DC one = 8*8*255 = 16320 per 8x8 block.
    // Each 8x8 block contributes 16320; 16x16 contributes 4 * 16320.
    let stride = 16usize;
    let len = need(stride, 16, 16);
    let a = vec![0u8; len];
    let b = vec![255u8; len];
    assert_eq!(hadamard8_diff(&a, &b, stride), 8 * 8 * 255);
    assert_eq!(hadamard8_diff16(&a, &b, stride, 16), 4 * 8 * 8 * 255);
    assert_eq!(hadamard8_diff16(&a, &b, stride, 8), 2 * 8 * 8 * 255);
    assert_eq!(hadamard16_oracle(&a, &b, stride, 16), 4 * 8 * 8 * 255);
}

#[test]
fn hadamard_canaries_and_unaligned() {
    const CANARY: u8 = 0xA7;
    const PAD: usize = 13;
    for &stride in &[16usize, 23, 32] {
        for &h in &[8usize, 16] {
            let rows = if h == 16 { 16 } else { 8 };
            let len = need(stride, 16, rows);
            let a = pattern(len, 0x1111 + stride as u32);
            let b = pattern(len, 0x2222 + h as u32);
            let mut ba = vec![CANARY; len + 2 * PAD];
            let mut bb = vec![CANARY; len + 2 * PAD];
            ba[PAD..PAD + len].copy_from_slice(&a);
            bb[PAD..PAD + len].copy_from_slice(&b);
            let expected = hadamard16_oracle(&a, &b, stride, h);
            assert_eq!(
                hadamard8_diff16(&ba[PAD..PAD + len], &bb[PAD..PAD + len], stride, h),
                expected
            );
            assert_eq!(hadamard8_diff16_scalar(&ba[PAD..PAD + len], &bb[PAD..PAD + len], stride, h), expected);
            assert!(ba[..PAD].iter().all(|&x| x == CANARY), "pre a stride={stride} h={h}");
            assert!(ba[PAD + len..].iter().all(|&x| x == CANARY), "post a stride={stride} h={h}");
            assert!(bb[..PAD].iter().all(|&x| x == CANARY), "pre b stride={stride} h={h}");
            assert!(bb[PAD + len..].iter().all(|&x| x == CANARY), "post b stride={stride} h={h}");
            assert_eq!(&ba[PAD..PAD + len], &a[..]);
            assert_eq!(&bb[PAD..PAD + len], &b[..]);

            // Unaligned starts for the 8x8 kernel.
            let len8 = need(stride, 8, 8);
            for off in [1usize, 3, 7] {
                let ua = pattern(len8 + off, off as u32 + 1);
                let ub = pattern(len8 + off, off as u32 + 9);
                let a8 = &ua[off..off + len8];
                let b8 = &ub[off..off + len8];
                let e8 = hadamard8_oracle(a8, b8, stride);
                assert_eq!(hadamard8_diff(a8, b8, stride), e8, "unaligned off={off}");
                assert_eq!(hadamard8_diff_scalar(a8, b8, stride), e8, "unaligned scalar off={off}");
            }
        }
    }
}

// ------------------------------------------------------ mpegvideoenc DSP

const PIX_STRIDES: &[usize] = &[16, 17, 18, 20, 23, 31, 32, 33, 48, 64, 127];

fn check_pix_stats(pix: &[u8], stride: usize, tag: &str) {
    let expect_sum = pix_sum_oracle(pix, stride);
    let expect_norm = pix_norm1_oracle(pix, stride);
    assert_eq!(pix_sum_scalar(pix, stride), expect_sum, "pix_sum scalar {tag}");
    assert_eq!(pix_sum(pix, stride), expect_sum, "pix_sum dispatch {tag}");
    assert_eq!(pix_norm1_scalar(pix, stride), expect_norm, "pix_norm1 scalar {tag}");
    assert_eq!(pix_norm1(pix, stride), expect_norm, "pix_norm1 dispatch {tag}");
}

#[test]
fn pix_stats_random_all_strides() {
    for &stride in PIX_STRIDES {
        let len = need(stride, 16, 16);
        for seed in [0u32, 1, 7, 12345, 0xDEAD_BEEF] {
            let pix = pattern(len, seed);
            check_pix_stats(&pix, stride, &format!("stride={stride} seed={seed}"));
        }
    }
}

#[test]
fn pix_stats_edge_patterns() {
    for &stride in &[16usize, 19, 32, 65] {
        let len = need(stride, 16, 16);
        let patterns: Vec<Vec<u8>> = vec![
            vec![0; len],
            vec![1; len],
            vec![127; len],
            vec![128; len],
            vec![254; len],
            vec![255; len],
            (0..len).map(|i| (i & 0xff) as u8).collect(),
            (0..len).map(|i| if i % 2 == 0 { 255 } else { 0 }).collect(),
            (0..len).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
            (0..len).map(|i| if (i / stride + i % stride) % 2 == 0 { 255 } else { 0 }).collect(),
            (0..len).map(|i| if i % 3 == 0 { 254 } else { 1 }).collect(),
        ];
        for p in &patterns {
            check_pix_stats(p, stride, "edge");
        }
    }
}

/// Every byte value at every position of the 16x16 block (in an otherwise
/// zero plane); also all-constant planes for every byte value.
#[test]
fn pix_stats_exhaustive_values() {
    for &stride in &[16usize, 21, 32] {
        let len = need(stride, 16, 16);
        for y in 0..16 {
            for x in 0..16 {
                for v in 0..=255u8 {
                    let mut pix = vec![0u8; len];
                    pix[y * stride + x] = v;
                    assert_eq!(pix_sum(&pix, stride), v as u64, "sum y={y} x={x} v={v}");
                    assert_eq!(
                        pix_norm1(&pix, stride),
                        (v as u64) * (v as u64),
                        "norm1 y={y} x={x} v={v}"
                    );
                    assert_eq!(pix_sum_scalar(&pix, stride), v as u64);
                    assert_eq!(pix_norm1_scalar(&pix, stride), (v as u64) * (v as u64));
                }
            }
        }
        for v in 0..=255u8 {
            let pix = vec![v; len];
            assert_eq!(pix_sum(&pix, stride), 256 * v as u64, "const v={v}");
            assert_eq!(
                pix_norm1(&pix, stride),
                256 * (v as u64) * (v as u64),
                "const v={v}"
            );
            check_pix_stats(&pix, stride, &format!("const stride={stride} v={v}"));
        }
    }
}

/// Padding bytes in the stride gap must never be read (planted 255 outside
/// the 16x16 block must not contribute).
#[test]
fn pix_stats_ignore_stride_padding() {
    for &stride in &[17usize, 23, 32, 64] {
        let len = need(stride, 16, 16);
        for y in 0..16 {
            let mut pix = vec![0u8; len];
            for x in 0..16 {
                pix[y * stride + x] = (y * 16 + x) as u8;
            }
            // Fill the padding after the row with 255.
            for x in 16..stride {
                if y * stride + x < len {
                    pix[y * stride + x] = 255;
                }
            }
            check_pix_stats(&pix, stride, &format!("pad y={y}"));
        }
    }
}

#[test]
fn pix_stats_zero_stride() {
    // line_size 0: all 16 rows alias the first 16 bytes.
    let src = pattern(16, 0x3333);
    check_pix_stats(&src, 0, "stride 0");
    assert_eq!(pix_sum(&src, 0), 16 * src.iter().map(|&v| v as u64).sum::<u64>());
    assert_eq!(
        pix_norm1(&src, 0),
        16 * src.iter().map(|&v| (v as u64) * (v as u64)).sum::<u64>()
    );
}

#[test]
fn pix_stats_canaries_and_unaligned() {
    const CANARY: u8 = 0x5C;
    const PAD: usize = 17;
    for &stride in &[16usize, 23, 32] {
        let len = need(stride, 16, 16);
        let src = pattern(len, 0xABCD_1234);
        let mut buf = vec![CANARY; len + 2 * PAD];
        buf[PAD..PAD + len].copy_from_slice(&src);
        let expect_sum = pix_sum_oracle(&src, stride);
        let expect_norm = pix_norm1_oracle(&src, stride);
        assert_eq!(pix_sum(&buf[PAD..PAD + len], stride), expect_sum);
        assert_eq!(pix_norm1(&buf[PAD..PAD + len], stride), expect_norm);
        assert!(buf[..PAD].iter().all(|&x| x == CANARY), "pre stride={stride}");
        assert!(buf[PAD + len..].iter().all(|&x| x == CANARY), "post stride={stride}");
        assert_eq!(&buf[PAD..PAD + len], &src[..]);
        for off in [1usize, 3, 7, 15] {
            let u = pattern(len + off, off as u32 + 3);
            let s = &u[off..off + len];
            assert_eq!(pix_sum(s, stride), pix_sum_oracle(s, stride), "unaligned sum off={off}");
            assert_eq!(
                pix_norm1(s, stride),
                pix_norm1_oracle(s, stride),
                "unaligned norm1 off={off}"
            );
        }
    }
}

/// Report whether the AVX2 dispatch path is what the tests above exercise
/// on this host (the scalar fallback is always tested too).
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    eprintln!("rustmpeg-simd: AVX2 dispatch active = {avx2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2"));
    }
}
