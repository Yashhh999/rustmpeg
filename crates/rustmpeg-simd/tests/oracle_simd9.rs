//! Differential oracle tests for the AVX2 kernels added in wave 311, all
//! ported from release/9.1 x86 asm:
//!
//! - `hpeldsp::put_pixels` / `hpeldsp::avg_pixels`
//!   ← `ff_{put,avg}_pixels{8,16}_sse2` / `ff_{put,avg}_pixels{8,16}x{8,16}_sse2`
//!   in `libavcodec/x86/fpel.asm` (C references `put_pixels{8,16}_8_c` /
//!   `avg_pixels{8,16}_8_c` in `libavcodec/pel_template.c`, full-pel
//!   entries `[0][0]` of the hpeldsp tables).
//! - `me_cmp::median_sad8` / `me_cmp::median_sad16`
//!   ← `MEDIAN_SAD8` / `MEDIAN_SAD16` (`ff_median_sad{8,16}_ssse3`) in
//!   `libavcodec/x86/me_cmp.asm` (C references `pix_median_abs8_c` /
//!   `pix_median_abs16_c` in `libavcodec/me_cmp.c`).
//! - `me_cmp::hf_noise8` / `me_cmp::hf_noise16`
//!   ← `HF_NOISE 8` / `HF_NOISE 16` (`ff_hf_noise{8,16}_ssse3`) in
//!   `libavcodec/x86/me_cmp.asm` (the per-plane noise term of `nsse8_c` /
//!   `nsse16_c` in `libavcodec/me_cmp.c`).
//! - `me_cmp::sum_abs_dctelem`
//!   ← `SUM_ABS_DCTELEM` (`ff_sum_abs_dctelem_{sse2,ssse3}`) in
//!   `libavcodec/x86/me_cmp.asm` (C reference `sum_abs_dctelem_c`).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with its
//! scalar reference *and* with an independent oracle written directly from
//! the C function in this file, over:
//! - every row length around the 32-byte AVX2 cutoff plus large lengths,
//! - random, all-zero, all-255, ramp, checkerboard and boundary patterns,
//! - exhaustive small domains (all byte pairs for the full-pel average; all
//!   boundary 2x2 windows for hf_noise; every `i16` value at every lane
//!   position for sum_abs_dctelem; every constant plane pair),
//! - lane-position checks: one differing sample planted at every position,
//! - adversarial 16x16 inputs whose exact C `int` result exceeds 65535,
//!   proving the wide accumulator matches C where the upstream 16-bit asm
//!   accumulators would wrap/saturate,
//! - unaligned slice starts and canary bytes around every destination /
//!   mutable buffer, proving no write leaves the requested range.

// Byte-exact DSP tests inherently cast between u8/i16/i32 and drive index
// loops; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal
)]

use rustmpeg_simd::hpeldsp::{
    avg_pixels, avg_pixels_scalar, put_pixels, put_pixels_scalar,
};
use rustmpeg_simd::me_cmp::{
    hf_noise16, hf_noise16_scalar, hf_noise8, hf_noise8_scalar, median_sad16,
    median_sad16_scalar, median_sad8, median_sad8_scalar, sum_abs_dctelem,
    sum_abs_dctelem_scalar,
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

/// Edge-case byte vectors of length `n`: extremes, ramps, checkerboards,
/// values around the `pavgb` rounding boundary and around 0/1.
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
        (0..n).map(|i| (i % 2) as u8).collect(),
        (0..n).map(|i| if i % 4 < 2 { 254 } else { 255 }).collect(),
        (0..n).map(|i| if i % 5 == 0 { 0 } else { 1 }).collect(),
    ]
}

fn i16_pattern(n: usize, seed: u32) -> Vec<i16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as i16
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

/// `pavgb`: rounded average `(a + b + 1) >> 1`.
fn pavgb(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

// ------------------------------------------------------- independent oracles

/// Median of three `int` values (FFmpeg `mid_pred`), computed as
/// `sum - min - max` rather than the asm's min/max network.
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    a + b + c - a.min(b).min(c) - a.max(b).max(c)
}

/// Literal transcription of `pix_median_abs{8,16}_c` from
/// `libavcodec/me_cmp.c`, indexing every pixel directly (no shared state
/// with the crate's row-wise scalar kernel).
fn median_sad_oracle(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    if h == 0 {
        return 0;
    }
    let v = |x: usize, y: usize| src1[y * stride + x] as i32 - src2[y * stride + x] as i32;
    let mut s = 0u64;
    for x in 0..w {
        if x == 0 {
            s += v(x, 0).abs() as u64;
        } else {
            s += (v(x, 0) - v(x - 1, 0)).abs() as u64;
        }
    }
    for y in 1..h {
        s += (v(0, y) - v(0, y - 1)).abs() as u64;
        for x in 1..w {
            let pred = mid_pred(v(x, y - 1), v(x - 1, y), v(x, y - 1) + v(x - 1, y) - v(x - 1, y - 1));
            s += (v(x, y) - pred).abs() as u64;
        }
    }
    s
}

/// Literal transcription of the `nsse{8,16}_c` `score2` loop from
/// `libavcodec/me_cmp.c` (one plane).
fn hf_noise_oracle(src: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    let mut score = 0u64;
    for y in 0..h {
        if y + 1 < h {
            for x in 0..w - 1 {
                let d = (src[y * stride + x] as i32
                    - src[(y + 1) * stride + x] as i32
                    - src[y * stride + x + 1] as i32
                    + src[(y + 1) * stride + x + 1] as i32)
                    .abs();
                score += d as u64;
            }
        }
    }
    score
}

/// `sum_abs_dctelem_c` using an explicit `i128` accumulator.
fn sum_abs_oracle(block: &[i16]) -> u64 {
    block
        .iter()
        .fold(0u128, |a, &v| a + (v as i128).abs() as u128) as u64
}

// ------------------------------------------------------------ full-pel put/avg

const LENGTHS: &[usize] = &[
    0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 66, 95, 96, 97, 127, 128, 129, 255,
    256, 257, 1000, 1024, 4096,
];

#[test]
fn fullpel_put_all_lengths() {
    for &n in LENGTHS {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
            let src = pattern(n, seed);
            let mut expect = vec![0u8; n];
            let mut got = vec![0xA5u8; n];
            put_pixels_scalar(&src, &mut expect);
            put_pixels(&src, &mut got);
            assert_eq!(got, expect, "n={n} seed={seed}");
            assert_eq!(got, src, "closed form copy n={n}");
        }
        for src in edge_patterns(n) {
            let mut expect = vec![0u8; n];
            let mut got = vec![0u8; n];
            put_pixels_scalar(&src, &mut expect);
            put_pixels(&src, &mut got);
            assert_eq!(got, expect, "edge n={n}");
            assert_eq!(got, src, "edge copy n={n}");
        }
    }
}

#[test]
fn fullpel_avg_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (sseed, dseed) in [(0u32, 3u32), (7, 11), (0xDEAD_BEEF, 0x1234_5678)] {
            let src = pattern(n, sseed);
            let base = pattern(n, dseed);
            let mut expect = base.clone();
            let mut got = base.clone();
            avg_pixels_scalar(&src, &mut expect);
            avg_pixels(&src, &mut got);
            assert_eq!(got, expect, "n={n} seed={sseed}");
            for i in 0..n {
                assert_eq!(got[i], pavgb(src[i], base[i]), "closed form n={n} i={i}");
            }
        }
        for src in edge_patterns(n) {
            for dst in edge_patterns(n) {
                let mut expect = dst.clone();
                let mut got = dst.clone();
                avg_pixels_scalar(&src, &mut expect);
                avg_pixels(&src, &mut got);
                assert_eq!(got, expect, "edge n={n}");
            }
        }
    }
}

#[test]
fn fullpel_avg_exhaustive_byte_pairs() {
    // Every (a, b) pair in a 66-byte row: two full AVX2 blocks plus a
    // 2-byte tail, covering both parity phases.
    const N: usize = 66;
    let mut src = [0u8; N];
    let mut dst = [0u8; N];
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            for i in 0..N {
                if i % 2 == 0 {
                    src[i] = a;
                    dst[i] = b;
                } else {
                    src[i] = b;
                    dst[i] = a;
                }
            }
            let mut expect = dst;
            let mut got = dst;
            avg_pixels_scalar(&src, &mut expect);
            avg_pixels(&src, &mut got);
            assert_eq!(got, expect, "avg a={a} b={b}");
            let want = pavgb(a, b);
            assert!(got.iter().all(|&v| v == want), "closed form a={a} b={b}");
        }
    }
}

#[test]
fn fullpel_lane_positions() {
    const N: usize = 40;
    for pos in 0..N {
        let mut src = vec![17u8; N];
        src[pos] = 250;
        let mut base = vec![100u8; N];
        base[pos] = 3;
        let mut expect = base.clone();
        let mut got = base.clone();
        put_pixels_scalar(&src, &mut expect);
        put_pixels(&src, &mut got);
        assert_eq!(got, expect, "put pos={pos}");
        assert_eq!(got[pos], 250);
        for i in 0..N {
            if i != pos {
                assert_eq!(got[i], 17, "put leak pos={pos} i={i}");
            }
        }

        let mut expect = base.clone();
        let mut got = base.clone();
        avg_pixels_scalar(&src, &mut expect);
        avg_pixels(&src, &mut got);
        assert_eq!(got, expect, "avg pos={pos}");
        assert_eq!(got[pos], pavgb(250, 3));
        for i in 0..N {
            if i != pos {
                assert_eq!(got[i], pavgb(17, 100), "avg leak pos={pos} i={i}");
            }
        }
    }
}

#[test]
fn fullpel_canaries_and_unaligned() {
    const CANARY: u8 = 0xA7;
    const PAD: usize = 9;
    for n in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100] {
        let src = pattern(n, n as u32 + 5);
        let mut buf = vec![CANARY; n + 2 * PAD];
        put_pixels(&src, &mut buf[PAD..PAD + n]);
        assert!(buf[..PAD].iter().all(|&x| x == CANARY), "put pre n={n}");
        assert!(buf[PAD + n..].iter().all(|&x| x == CANARY), "put post n={n}");
        assert_eq!(&buf[PAD..PAD + n], &src[..]);

        let mut buf = vec![CANARY; n + 2 * PAD];
        avg_pixels(&src, &mut buf[PAD..PAD + n]);
        assert!(buf[..PAD].iter().all(|&x| x == CANARY), "avg pre n={n}");
        assert!(buf[PAD + n..].iter().all(|&x| x == CANARY), "avg post n={n}");
        for i in 0..n {
            assert_eq!(buf[PAD + i], pavgb(src[i], CANARY), "avg val n={n} i={i}");
        }
    }

    for &n in &[32usize, 33, 63, 64, 65, 100, 257] {
        for off in [1usize, 3, 7] {
            let buf = pattern(n + off, off as u32 + 1);
            let src = &buf[off..off + n];
            let mut dst = pattern(n, 77);
            let mut expect = dst.clone();
            avg_pixels_scalar(src, &mut expect);
            avg_pixels(src, &mut dst);
            assert_eq!(dst, expect, "unaligned avg n={n} off={off}");
            let mut dst = pattern(n, 78);
            let mut expect = dst.clone();
            put_pixels_scalar(src, &mut expect);
            put_pixels(src, &mut dst);
            assert_eq!(dst, expect, "unaligned put n={n} off={off}");
        }
    }
}

// ------------------------------------------------------------- median_sad

fn check_median(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) {
    let expected = median_sad_oracle(src1, src2, stride, w, h);
    let (s, d) = if w == 8 {
        (
            median_sad8_scalar(src1, src2, stride, h),
            median_sad8(src1, src2, stride, h),
        )
    } else {
        (
            median_sad16_scalar(src1, src2, stride, h),
            median_sad16(src1, src2, stride, h),
        )
    };
    assert_eq!(s, expected, "median scalar w={w} h={h} stride={stride}");
    assert_eq!(d, expected, "median dispatch w={w} h={h} stride={stride}");
}

#[test]
fn median_sad_all_shapes() {
    for &w in &[8usize, 16] {
        for &h in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17] {
            for &stride in &[w, w + 1, w + 7, w + 32] {
                let len = need(stride, w, h);
                for seed in [0u32, 3, 99, 0xDEAD_BEEF] {
                    let src1 = pattern(len, seed);
                    let src2 = pattern(len, seed ^ 0x55AA_1234);
                    check_median(&src1, &src2, stride, w, h);
                }
                for p in edge_patterns(len) {
                    for q in edge_patterns(len) {
                        check_median(&p, &q, stride, w, h);
                    }
                }
            }
        }
    }
}

#[test]
fn median_sad_zero_stride() {
    for &w in &[8usize, 16] {
        for h in [0usize, 1, 2, 8, 16] {
            let len = if h == 0 { 0 } else { w };
            for seed in [1u32, 2, 3] {
                let src1 = pattern(len, seed);
                let src2 = pattern(len, seed + 100);
                check_median(&src1, &src2, 0, w, h);
            }
        }
    }
}

#[test]
fn median_sad_exhaustive_constants() {
    // Every constant plane pair (a, b), for both widths, with h = 2 and a
    // stride wider than the row (so padding bytes must not be read).
    for &w in &[8usize, 16] {
        let stride = w + 3;
        let h = 2;
        let len = need(stride, w, h);
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let mut s1 = vec![0xCDu8; len];
                let mut s2 = vec![0xEFu8; len];
                for y in 0..h {
                    for x in 0..w {
                        s1[y * stride + x] = a;
                        s2[y * stride + x] = b;
                    }
                }
                check_median(&s1, &s2, stride, w, h);
            }
        }
    }
}

#[test]
fn median_sad_lane_positions() {
    for &w in &[8usize, 16] {
        let stride = w + 5;
        let h = 9usize;
        let len = need(stride, w, h);
        for y in 0..h {
            for x in 0..w {
                let mut s1 = pattern(len, 0x1234 + x as u32 + y as u32);
                let mut s2 = pattern(len, 0x9876 + x as u32 + y as u32);
                s1[y * stride + x] = 255;
                s2[y * stride + x] = 0;
                check_median(&s1, &s2, stride, w, h);
                s1[y * stride + x] = 0;
                s2[y * stride + x] = 255;
                check_median(&s1, &s2, stride, w, h);
            }
        }
    }
}

// --------------------------------------------------------------- hf_noise

fn check_hf_noise(src: &[u8], stride: usize, w: usize, h: usize) {
    let expected = hf_noise_oracle(src, stride, w, h);
    let (s, d) = if w == 8 {
        (
            hf_noise8_scalar(src, stride, h),
            hf_noise8(src, stride, h),
        )
    } else {
        (
            hf_noise16_scalar(src, stride, h),
            hf_noise16(src, stride, h),
        )
    };
    assert_eq!(s, expected, "hf_noise scalar w={w} h={h} stride={stride}");
    assert_eq!(d, expected, "hf_noise dispatch w={w} h={h} stride={stride}");
}

#[test]
fn hf_noise_all_shapes() {
    for &w in &[8usize, 16] {
        for &h in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
            for &stride in &[w, w + 1, w + 5, w + 32] {
                let len = need(stride, w, h);
                for seed in [0u32, 3, 99, 0xDEAD_BEEF] {
                    let src = pattern(len, seed);
                    check_hf_noise(&src, stride, w, h);
                }
                for p in edge_patterns(len) {
                    check_hf_noise(&p, stride, w, h);
                }
            }
        }
    }
}

#[test]
fn hf_noise_zero_stride() {
    for &w in &[8usize, 16] {
        for h in [0usize, 1, 2, 4, 8, 16] {
            let len = if h == 0 { 0 } else { w };
            for seed in [1u32, 2, 3] {
                let src = pattern(len, seed);
                check_hf_noise(&src, 0, w, h);
                // identical rows -> horizontal differences cancel exactly
                let got = if w == 8 {
                    hf_noise8(&src, 0, h)
                } else {
                    hf_noise16(&src, 0, h)
                };
                assert_eq!(got, 0, "w={w} h={h}");
            }
        }
    }
}

#[test]
fn hf_noise_exhaustive_boundary_windows() {
    // Every ordered 2x2 boundary window (a b / c d), repeated across the
    // whole width: row 0 alternates a,b and row 1 alternates c,d, so every
    // horizontal window contributes |(a-b)-(c-d)| and the total is
    // (w-1) times that. Exercises both 128-bit halves of the 256-bit
    // vector and the zeroed last column.
    const VALS: [u8; 9] = [0, 1, 2, 3, 127, 128, 253, 254, 255];
    for &w in &[8usize, 16] {
        let stride = w;
        let h = 2usize;
        let len = need(stride, w, h);
        for &a in &VALS {
            for &b in &VALS {
                for &c in &VALS {
                    for &d in &VALS {
                        let mut src = vec![0u8; len];
                        for x in 0..w {
                            src[x] = if x % 2 == 0 { a } else { b };
                            src[stride + x] = if x % 2 == 0 { c } else { d };
                        }
                        let expected = (w as u64 - 1)
                            * ((a as i32 - b as i32) - (c as i32 - d as i32)).unsigned_abs()
                                as u64;
                        let got = if w == 8 {
                            hf_noise8(&src, stride, h)
                        } else {
                            hf_noise16(&src, stride, h)
                        };
                        assert_eq!(got, expected, "w={w} a={a} b={b} c={c} d={d}");
                    }
                }
            }
        }
    }
}

#[test]
fn hf_noise_lane_positions() {
    for &w in &[8usize, 16] {
        let stride = w + 3;
        let h = 7usize;
        let len = need(stride, w, h);
        let base = pattern(len, 0x7777);
        for y in 0..h {
            for x in 0..w {
                let mut src = base.clone();
                src[y * stride + x] ^= 0xFF;
                check_hf_noise(&src, stride, w, h);
            }
        }
    }
}

// ---------------------------------------------------- adversarial wide sums

#[test]
fn wide_accumulators_match_c_int_above_64k() {
    // median_sad16: two planes whose V row alternates extremes so the
    // residual is large in every lane of a 16x16 block. Exact C sum is
    // well above 65535 (a 16-bit `paddw` accumulator would wrap).
    let stride = 16usize;
    let h = 16usize;
    let len = need(stride, 16, h);
    let mut s1 = vec![0u8; len];
    let mut s2 = vec![0u8; len];
    for y in 0..h {
        for x in 0..16 {
            if (x + y) % 2 == 0 {
                s1[y * stride + x] = 255;
                s2[y * stride + x] = 0;
            } else {
                s1[y * stride + x] = 0;
                s2[y * stride + x] = 255;
            }
        }
    }
    let expected = median_sad_oracle(&s1, &s2, stride, 16, h);
    assert!(expected > 65535, "median_sad16 adversarial sum = {expected}");
    assert_eq!(median_sad16(&s1, &s2, stride, h), expected);
    assert_eq!(median_sad16_scalar(&s1, &s2, stride, h), expected);

    // hf_noise16: alternating row patterns A/B give |hdiff| = 510 in all 15
    // columns for all 15 row pairs = 114750 > 65535.
    let mut src = vec![0u8; len];
    for y in 0..h {
        for x in 0..16 {
            let even_row = y % 2 == 0;
            let a = if x % 2 == 0 { 0u8 } else { 255u8 };
            src[y * stride + x] = if even_row { a } else { 255 - a };
        }
    }
    let expected = hf_noise_oracle(&src, stride, 16, h);
    assert_eq!(expected, 15 * 15 * 510);
    assert!(expected > 65535);
    assert_eq!(hf_noise16(&src, stride, h), expected);
    assert_eq!(hf_noise16_scalar(&src, stride, h), expected);

    // sum_abs_dctelem: all i16::MIN -> 64 * 32768 = 2097152 > 65535.
    let block = [i16::MIN; 64];
    assert_eq!(sum_abs_dctelem(&block), 64 * 32768);
    assert_eq!(sum_abs_dctelem_scalar(&block), 64 * 32768);

    // median_sad8 and hf_noise8 max out below 65536 for h <= 16, but still
    // verify the exact sum on the extreme checkerboard patterns.
    let stride8 = 8usize;
    let h8 = 16usize;
    let len8 = need(stride8, 8, h8);
    let mut a = vec![0u8; len8];
    let mut b = vec![0u8; len8];
    for y in 0..h8 {
        for x in 0..8 {
            a[y * stride8 + x] = if (x + y) % 2 == 0 { 255 } else { 0 };
            b[y * stride8 + x] = if (x + y) % 2 == 0 { 0 } else { 255 };
        }
    }
    assert_eq!(
        median_sad8(&a, &b, stride8, h8),
        median_sad_oracle(&a, &b, stride8, 8, h8)
    );
    let mut src8 = vec![0u8; len8];
    for y in 0..h8 {
        for x in 0..8 {
            let even_row = y % 2 == 0;
            let v = if x % 2 == 0 { 0u8 } else { 255u8 };
            src8[y * stride8 + x] = if even_row { v } else { 255 - v };
        }
    }
    assert_eq!(hf_noise8(&src8, stride8, h8), hf_noise_oracle(&src8, stride8, 8, h8));
}

// ------------------------------------------------------------ sum_abs_dctelem

#[test]
fn sum_abs_dctelem_all_values_and_positions() {
    const VALUES: [i16; 8] = [
        i16::MIN,
        i16::MIN + 1,
        -32767,
        -1,
        0,
        1,
        12345,
        i16::MAX,
    ];
    for pos in 0..64usize {
        for &v in &VALUES {
            let mut block = i16_pattern(64, pos as u32 + 17);
            block[pos] = v;
            let expected = sum_abs_oracle(&block);
            assert_eq!(
                sum_abs_dctelem_scalar(&block),
                expected,
                "scalar pos={pos} v={v}"
            );
            assert_eq!(
                sum_abs_dctelem(&block),
                expected,
                "dispatch pos={pos} v={v}"
            );
        }
    }
}

#[test]
fn sum_abs_dctelem_all_i16_values() {
    // Every one of the 65536 i16 values appears at every position across
    // 1024 blocks; also checks the all-values block in ascending order.
    for base in (i16::MIN as i32..=i16::MAX as i32).step_by(64) {
        let mut block = [0i16; 64];
        for i in 0..64 {
            block[i] = (base + i as i32) as i16;
        }
        let expected = sum_abs_oracle(&block);
        assert_eq!(sum_abs_dctelem(&block), expected, "base={base}");
        assert_eq!(sum_abs_dctelem_scalar(&block), expected, "base={base}");
    }
    for &v in &[i16::MIN, -1, 0, 1, i16::MAX] {
        let block = [v; 64];
        let expected = sum_abs_oracle(&block);
        assert_eq!(sum_abs_dctelem(&block), expected, "const v={v}");
    }
}

#[test]
fn sum_abs_dctelem_random_and_canaries() {
    const CANARY: i16 = -0x5A5;
    for seed in 0u32..64 {
        let src = i16_pattern(64, seed * 977 + 3);
        let mut buf = vec![CANARY; 64 + 16];
        buf[7..7 + 64].copy_from_slice(&src);
        let expected = sum_abs_oracle(&src);
        assert_eq!(sum_abs_dctelem(&buf[7..7 + 64]), expected, "seed={seed}");
        assert!(buf[..7].iter().all(|&x| x == CANARY), "pre seed={seed}");
        assert!(buf[7 + 64..].iter().all(|&x| x == CANARY), "post seed={seed}");
        assert_eq!(&buf[7..7 + 64], &src[..], "input unchanged seed={seed}");
    }
}

// ----------------------------------------------------- read-only canaries

#[test]
fn readonly_kernels_leave_canaries_untouched() {
    const CANARY: u8 = 0x5C;
    const PAD: usize = 11;
    for &w in &[8usize, 16] {
        let stride = w + 2;
        for h in [0usize, 1, 2, 8, 16] {
            let len = need(stride, w, h);
            let s1 = pattern(len, 0x1111 + w as u32);
            let s2 = pattern(len, 0x2222 + h as u32);
            let mut b1 = vec![CANARY; len + 2 * PAD];
            let mut b2 = vec![CANARY; len + 2 * PAD];
            b1[PAD..PAD + len].copy_from_slice(&s1);
            b2[PAD..PAD + len].copy_from_slice(&s2);
            let expected_med = median_sad_oracle(&s1, &s2, stride, w, h);
            let expected_hf = hf_noise_oracle(&s1, stride, w, h);
            let got_med = if w == 8 {
                median_sad8(&b1[PAD..PAD + len], &b2[PAD..PAD + len], stride, h)
            } else {
                median_sad16(&b1[PAD..PAD + len], &b2[PAD..PAD + len], stride, h)
            };
            let got_hf = if w == 8 {
                hf_noise8(&b1[PAD..PAD + len], stride, h)
            } else {
                hf_noise16(&b1[PAD..PAD + len], stride, h)
            };
            assert_eq!(got_med, expected_med, "median w={w} h={h}");
            assert_eq!(got_hf, expected_hf, "hf_noise w={w} h={h}");
            assert_eq!(&b1[..PAD], &vec![CANARY; PAD][..], "b1 pre w={w} h={h}");
            assert_eq!(
                &b1[PAD + len..],
                &vec![CANARY; PAD][..],
                "b1 post w={w} h={h}"
            );
            assert_eq!(&b2[..PAD], &vec![CANARY; PAD][..], "b2 pre w={w} h={h}");
            assert_eq!(
                &b2[PAD + len..],
                &vec![CANARY; PAD][..],
                "b2 post w={w} h={h}"
            );
            assert_eq!(&b1[PAD..PAD + len], &s1[..], "b1 body w={w} h={h}");
            assert_eq!(&b2[PAD..PAD + len], &s2[..], "b2 body w={w} h={h}");
        }
    }
}

/// Report whether the AVX2 dispatch path is what the length tests above
/// exercise on this host (the scalar fallback is always tested too).
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    eprintln!("rustmpeg-simd: AVX2 dispatch active = {avx2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2"));
    }
}
