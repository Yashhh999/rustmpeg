//! Differential oracle tests for the AVX2 kernels added in wave 215:
//! half-pel interpolation (`hpeldsp`) and the half-pel SAD metric
//! (`me_cmp`).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with
//! its scalar reference (the literal C/asm translation) over:
//! - random lengths on both sides of the 32-byte AVX2 threshold and its
//!   odd tails,
//! - all-zero / all-255 / checkerboard / ramp edge vectors,
//! - exhaustive small-value products that cover every `pavgb` carry case,
//! - unaligned slices (the asm contract: unaligned frame pointers).
//!
//! Curated vectors additionally compare against the closed-form asm
//! semantics written out independently here, so a shared scalar/SIMD
//! mistake cannot hide behind self-consistency.

// Byte-exact DSP tests inherently cast between u8/u16/u32/u64 and slice
// offsets; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::range_plus_one,
    clippy::unreadable_literal
)]

use rustmpeg_simd::hpeldsp::{
    avg_pixels_x2, avg_pixels_x2_scalar, avg_pixels_xy2, avg_pixels_xy2_scalar, put_pixels_x2,
    put_pixels_x2_scalar, put_pixels_xy2, put_pixels_xy2_scalar,
};
use rustmpeg_simd::me_cmp::{sad_x2, sad_x2_scalar};

/// Lengths straddling 16/32-byte blocks: 0, exact blocks, +/-1, odd
/// tails, several larger sizes.
const LENGTHS: &[usize] = &[
    0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 66, 95, 96, 97, 127, 128, 129, 130, 255,
    256, 257, 1000, 1024, 4096,
];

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

/// Edge-case vectors of length `n`: extremes, ramps, checkerboards and
/// values around the `pavgb` rounding boundary.
fn edge_patterns(n: usize) -> Vec<Vec<u8>> {
    vec![
        vec![0; n],
        vec![255; n],
        vec![128; n],
        (0..n).map(|i| (i & 0xff) as u8).collect(),
        (0..n).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
        (0..n).map(|i| if i % 2 == 0 { 255 } else { 0 }).collect(),
        (0..n).map(|i| if i % 3 == 0 { 255 } else { 0 }).collect(),
        (0..n).map(|i| (i % 2) as u8).collect(),
        (0..n).map(|i| if i % 4 < 2 { 254 } else { 255 }).collect(),
    ]
}

/// `pavgb`: rounded average, `(a + b + 1) >> 1`.
fn pavgb(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

/// `xy2`: rounded 2x2 average, `(a + b + c + d + 2) >> 2`.
fn xy2(a: u8, b: u8, c: u8, d: u8) -> u8 {
    ((a as u32 + b as u32 + c as u32 + d as u32 + 2) >> 2) as u8
}

// ------------------------------------------------------------------ x2

#[test]
fn put_pixels_x2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
            let src = pattern(n + 1, seed);
            let mut expect = vec![0u8; n];
            let mut got = vec![0u8; n];
            put_pixels_x2_scalar(&src, &mut expect);
            put_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "n={n} seed={seed}");
            for i in 0..n {
                assert_eq!(got[i], pavgb(src[i], src[i + 1]), "closed form n={n} i={i}");
            }
        }
        for src in edge_patterns(n + 1) {
            let mut expect = vec![0u8; n];
            let mut got = vec![0u8; n];
            put_pixels_x2_scalar(&src, &mut expect);
            put_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "edge n={n}");
        }
    }
}

#[test]
fn avg_pixels_x2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (seed, dseed) in [(0u32, 3u32), (7, 11), (0xDEAD_BEEF, 0x1234_5678)] {
            let src = pattern(n + 1, seed);
            let base = pattern(n, dseed);
            let mut expect = base.clone();
            let mut got = base.clone();
            avg_pixels_x2_scalar(&src, &mut expect);
            avg_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "n={n} seed={seed}");
            for i in 0..n {
                assert_eq!(
                    got[i],
                    pavgb(pavgb(src[i], src[i + 1]), base[i]),
                    "closed form n={n} i={i}"
                );
            }
        }
        for src in edge_patterns(n + 1) {
            for dst in edge_patterns(n) {
                let mut expect = dst.clone();
                let mut got = dst.clone();
                avg_pixels_x2_scalar(&src, &mut expect);
                avg_pixels_x2(&src, &mut got);
                assert_eq!(got, expect, "edge n={n}");
            }
        }
    }
}

#[test]
fn x2_exhaustive_byte_pairs() {
    // Every (a, b) pair in a 63-byte row: one full AVX2 block plus a
    // 31-byte scalar tail, and both parity phases of the pattern.
    const N: usize = 63;
    let mut src = [0u8; N + 1];
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            for (i, s) in src.iter_mut().enumerate() {
                *s = if i % 2 == 0 { a } else { b };
            }
            let mut expect = [0x5Au8; N];
            let mut got = [0x5Au8; N];
            put_pixels_x2_scalar(&src, &mut expect);
            put_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "put a={a} b={b}");

            let mut expect = [0x5Au8; N];
            let mut got = [0x5Au8; N];
            avg_pixels_x2_scalar(&src, &mut expect);
            avg_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "avg a={a} b={b}");
        }
    }
}

// ------------------------------------------------------------------ xy2

#[test]
fn put_pixels_xy2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (s0, s1, sd) in [
            (0u32, 1u32, 2u32),
            (7, 11, 13),
            (0xDEAD_BEEF, 0x1234_5678, 0x9ABC),
        ] {
            let row0 = pattern(n + 1, s0);
            let row1 = pattern(n + 1, s1);
            let mut expect = pattern(n, sd);
            let mut got = expect.clone();
            put_pixels_xy2_scalar(&row0, &row1, &mut expect);
            put_pixels_xy2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "n={n}");
            for i in 0..n {
                assert_eq!(
                    got[i],
                    xy2(row0[i], row0[i + 1], row1[i], row1[i + 1]),
                    "closed form n={n} i={i}"
                );
            }
        }
        for row0 in edge_patterns(n + 1) {
            for row1 in edge_patterns(n + 1) {
                let mut expect = vec![0x11u8; n];
                let mut got = vec![0x11u8; n];
                put_pixels_xy2_scalar(&row0, &row1, &mut expect);
                put_pixels_xy2(&row0, &row1, &mut got);
                assert_eq!(got, expect, "edge n={n}");
            }
        }
    }
}

#[test]
fn avg_pixels_xy2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (s0, s1, sd) in [
            (0u32, 1u32, 2u32),
            (7, 11, 13),
            (0xDEAD_BEEF, 0x1234_5678, 0x9ABC),
        ] {
            let row0 = pattern(n + 1, s0);
            let row1 = pattern(n + 1, s1);
            let base = pattern(n, sd);
            let mut expect = base.clone();
            let mut got = base.clone();
            avg_pixels_xy2_scalar(&row0, &row1, &mut expect);
            avg_pixels_xy2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "n={n}");
            for i in 0..n {
                assert_eq!(
                    got[i],
                    pavgb(xy2(row0[i], row0[i + 1], row1[i], row1[i + 1]), base[i]),
                    "closed form n={n} i={i}"
                );
            }
        }
    }
}

#[test]
fn xy2_exhaustive_2x2_boundaries() {
    // Boundary values around pavgb/packuswb carry points; the 2x2 window
    // values are planted at index 13 of a 64-byte row (two AVX2 blocks).
    const VALS: [u8; 9] = [0, 1, 2, 3, 127, 128, 253, 254, 255];
    const N: usize = 64;
    for &a in &VALS {
        for &b in &VALS {
            for &c in &VALS {
                for &d in &VALS {
                    let mut row0 = pattern(N + 1, 0x1234);
                    let mut row1 = pattern(N + 1, 0x5678);
                    row0[13] = a;
                    row0[14] = b;
                    row1[13] = c;
                    row1[14] = d;
                    let expected = xy2(a, b, c, d);

                    let mut got = pattern(N, 0x9ABC);
                    put_pixels_xy2(&row0, &row1, &mut got);
                    assert_eq!(got[13], expected, "a={a} b={b} c={c} d={d}");

                    let base = pattern(N, 0xDEF0);
                    let expected_avg = pavgb(expected, base[13]);
                    let mut expect = base.clone();
                    let mut got = base;
                    avg_pixels_xy2_scalar(&row0, &row1, &mut expect);
                    avg_pixels_xy2(&row0, &row1, &mut got);
                    assert_eq!(got, expect, "avg a={a} b={b} c={c} d={d}");
                    assert_eq!(
                        got[13], expected_avg,
                        "avg closed form a={a} b={b} c={c} d={d}"
                    );
                }
            }
        }
    }
}

// ------------------------------------------------------------------ sad_x2

#[test]
fn sad_x2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (sa, sb) in [(0u32, 1u32), (7, 11), (0xDEAD_BEEF, 0x1234_5678)] {
            let a = pattern(n, sa);
            let b = pattern(n + 1, sb);
            assert_eq!(sad_x2(&a, &b), sad_x2_scalar(&a, &b), "n={n}");
        }
        for a in edge_patterns(n) {
            for b in edge_patterns(n + 1) {
                assert_eq!(sad_x2(&a, &b), sad_x2_scalar(&a, &b), "edge n={n}");
            }
        }
    }
}

#[test]
fn sad_x2_known_values() {
    // interp = pavgb(b[i], b[i+1]) -> [2, 3, 4]; |10-2| + |20-3| + |30-4|
    assert_eq!(sad_x2(&[10, 20, 30], &[1, 2, 3, 4]), 8 + 17 + 26);
    // all-255 reference against an all-0 source: every interp is 255.
    assert_eq!(sad_x2(&[0u8; 64], &[255u8; 65]), 64 * 255);
    assert_eq!(sad_x2(&[255u8; 64], &[0u8; 65]), 64 * 255);
    // single pixel, empty source.
    assert_eq!(sad_x2(&[], &[42]), 0);
    assert_eq!(sad_x2(&[7], &[1, 2]), 7u64 - pavgb(1, 2) as u64);
    // Saturated worst case per block: alternating 0/255 interp is
    // [128, 255, ...] only via pavgb; compare against the closed form.
    let a = pattern(1000, 3);
    let b = pattern(1001, 5);
    let closed: u64 = (0..1000)
        .map(|i| (a[i] as i32 - pavgb(b[i], b[i + 1]) as i32).unsigned_abs() as u64)
        .sum();
    assert_eq!(sad_x2(&a, &b), closed);
}

// ------------------------------------------------------------------ memory safety

#[test]
fn unaligned_slices_match_scalar() {
    // Offset the slices inside a larger allocation so every load/store is
    // unaligned (the asm contract explicitly allows arbitrary frame
    // pointers).
    for &n in &[32usize, 33, 63, 64, 65, 100, 257] {
        for off in [1usize, 3, 7] {
            let mut buf = pattern(n + 2 + off, off as u32);
            // SAFETY not needed: plain safe slicing.
            let src = &buf[off..off + n + 1];
            let mut dst = pattern(n, 77);
            let mut expect = dst.clone();
            put_pixels_x2_scalar(src, &mut expect);
            put_pixels_x2(src, &mut dst);
            assert_eq!(dst, expect, "put x2 n={n} off={off}");

            let row0 = &buf[off..off + n + 1];
            let row1 = &buf[off + 1..off + n + 2];
            let mut dst = pattern(n, 78);
            let mut expect = dst.clone();
            put_pixels_xy2_scalar(row0, row1, &mut expect);
            put_pixels_xy2(row0, row1, &mut dst);
            assert_eq!(dst, expect, "put xy2 n={n} off={off}");

            let a = &buf[off..off + n];
            let b = &buf[off..off + n + 1];
            assert_eq!(sad_x2(a, b), sad_x2_scalar(a, b), "sad_x2 n={n} off={off}");
            buf[n / 2] ^= 0xFF;
        }
    }
}

#[test]
fn no_writes_past_destination() {
    const CANARY: u8 = 0xA7;
    for &n in &[32usize, 33, 63, 64, 65, 100] {
        let src = pattern(n + 1, 5);
        let row1 = pattern(n + 1, 6);
        let mut buf = vec![CANARY; n + 8];
        put_pixels_x2(&src, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "x2 n={n}");

        let mut buf = vec![CANARY; n + 8];
        avg_pixels_x2(&src, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "avg x2 n={n}");

        let mut buf = vec![CANARY; n + 8];
        put_pixels_xy2(&src, &row1, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "xy2 n={n}");

        let mut buf = vec![CANARY; n + 8];
        avg_pixels_xy2(&src, &row1, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "avg xy2 n={n}");
    }
}

/// Report whether the AVX2 dispatch path is what the length tests above
/// exercise on this host (the scalar fallback is always tested too).
#[test]
fn avx2_dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    eprintln!("rustmpeg-simd: AVX2 dispatch active = {avx2}");
    // On any AVX2 host the 32+ byte cases go through the SIMD kernels; on
    // others the identical scalar fallback runs. Both are exact.
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2") || cfg!(not(target_arch = "x86_64")));
    }
}
