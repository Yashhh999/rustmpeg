//! Differential oracle tests for the AVX2 kernels added in wave 249:
//! no-rounding vertical half-pel (`hpeldsp::*_no_rnd_pixels_y2`) and the
//! vertical / 2-D half-pel SAD metrics (`me_cmp::{sad_y2, sad_xy2}`), all
//! ported from release/9.1 x86 asm (`NO_RND_PIXELS_Y2`, `SAD_Y2`,
//! `SAD_XY2`).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with
//! its scalar reference (the literal asm/C translation) over:
//! - random lengths on both sides of the 32-byte AVX2 threshold and odd
//!   tails,
//! - all-zero / all-255 / checkerboard / ramp edge vectors,
//! - exhaustive byte-pair products (every floor-average and `pavgb`
//!   carry case) and exhaustive 2x2 boundary windows,
//! - strided multi-row blocks and unaligned slice starts,
//! - canary buffers proving no store leaves the destination slice.
//!
//! The interpolating kernels are additionally cross-checked against the
//! already-verified `hpeldsp` interpolation output plus an independent
//! naive SAD loop, and every closure is written out independently here, so
//! a shared scalar/SIMD mistake cannot hide behind self-consistency.

// Byte-exact DSP tests inherently cast between u8/u16/u32/u64 and slice
// offsets; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::manual_midpoint,
    clippy::range_plus_one,
    clippy::similar_names,
    clippy::unreadable_literal
)]

use rustmpeg_simd::hpeldsp::{
    avg_no_rnd_pixels_y2, avg_no_rnd_pixels_y2_scalar, put_no_rnd_pixels_y2,
    put_no_rnd_pixels_y2_scalar, put_pixels_xy2, put_pixels_y2,
};
use rustmpeg_simd::me_cmp::{sad_xy2, sad_xy2_scalar, sad_y2, sad_y2_scalar};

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

/// No-rounding average: floor average, `(a + b) >> 1`.
fn no_rnd(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16) >> 1) as u8
}

/// `xy2`: rounded 2x2 average, `(a + b + c + d + 2) >> 2`.
fn xy2(a: u8, b: u8, c: u8, d: u8) -> u8 {
    ((a as u32 + b as u32 + c as u32 + d as u32 + 2) >> 2) as u8
}

// ------------------------------------------------------------------ no_rnd y2

#[test]
fn no_rnd_y2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (seed, dseed) in [(0u32, 3u32), (7, 11), (0xDEAD_BEEF, 0x1234_5678)] {
            let row0 = pattern(n, seed);
            let row1 = pattern(n, seed ^ 0x9E37_79B9);
            let base = pattern(n, dseed);

            let mut expect = vec![0u8; n];
            let mut got = vec![0u8; n];
            put_no_rnd_pixels_y2_scalar(&row0, &row1, &mut expect);
            put_no_rnd_pixels_y2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "put n={n} seed={seed}");
            for i in 0..n {
                assert_eq!(got[i], no_rnd(row0[i], row1[i]), "put closed n={n} i={i}");
            }

            let mut expect = base.clone();
            let mut got = base.clone();
            avg_no_rnd_pixels_y2_scalar(&row0, &row1, &mut expect);
            avg_no_rnd_pixels_y2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "avg n={n} seed={seed}");
            for i in 0..n {
                assert_eq!(
                    got[i],
                    pavgb(no_rnd(row0[i], row1[i]), base[i]),
                    "avg closed n={n} i={i}"
                );
            }
        }
        for row0 in edge_patterns(n) {
            for row1 in edge_patterns(n) {
                for base in edge_patterns(n) {
                    let mut expect = base.clone();
                    let mut got = base.clone();
                    avg_no_rnd_pixels_y2_scalar(&row0, &row1, &mut expect);
                    avg_no_rnd_pixels_y2(&row0, &row1, &mut got);
                    assert_eq!(got, expect, "avg edge n={n}");

                    let mut expect = vec![0u8; n];
                    let mut got = vec![0u8; n];
                    put_no_rnd_pixels_y2_scalar(&row0, &row1, &mut expect);
                    put_no_rnd_pixels_y2(&row0, &row1, &mut got);
                    assert_eq!(got, expect, "put edge n={n}");
                }
            }
        }
    }
}

#[test]
fn no_rnd_y2_exhaustive_byte_pairs() {
    // Every (a, b) pair in a 63-byte row: one full AVX2 block plus a
    // 31-byte scalar tail.
    const N: usize = 63;
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let row0 = [a; N];
            let row1 = [b; N];

            let mut expect = [0x5Au8; N];
            let mut got = [0x5Au8; N];
            put_no_rnd_pixels_y2_scalar(&row0, &row1, &mut expect);
            put_no_rnd_pixels_y2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "put a={a} b={b}");
            assert!(
                got.iter().all(|&x| x == no_rnd(a, b)),
                "put closed a={a} b={b}"
            );

            let mut expect = [0x5Au8; N];
            let mut got = [0x5Au8; N];
            avg_no_rnd_pixels_y2_scalar(&row0, &row1, &mut expect);
            avg_no_rnd_pixels_y2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "avg a={a} b={b}");
            assert_eq!(got[0], pavgb(no_rnd(a, b), 0x5A), "avg closed a={a} b={b}");
        }
    }
}

// ------------------------------------------------------------------ sad_y2

#[test]
fn sad_y2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (sa, s0, s1) in [
            (0u32, 1u32, 2u32),
            (7, 11, 13),
            (0xDEAD_BEEF, 0x1234_5678, 0x9ABC),
        ] {
            let a = pattern(n, sa);
            let b0 = pattern(n, s0);
            let b1 = pattern(n, s1);
            assert_eq!(sad_y2(&a, &b0, &b1), sad_y2_scalar(&a, &b0, &b1), "n={n}");
            let closed: u64 = (0..n)
                .map(|i| a[i].abs_diff(pavgb(b0[i], b1[i])) as u64)
                .sum();
            assert_eq!(sad_y2(&a, &b0, &b1), closed, "closed n={n}");
        }
        for a in edge_patterns(n) {
            for b0 in edge_patterns(n) {
                for b1 in edge_patterns(n) {
                    assert_eq!(
                        sad_y2(&a, &b0, &b1),
                        sad_y2_scalar(&a, &b0, &b1),
                        "edge n={n}"
                    );
                }
            }
        }
    }
}

#[test]
fn sad_y2_exhaustive_byte_pairs() {
    // A 63-byte row (full AVX2 block + tail) with every (b0, b1) pair
    // against a fixed 0x5A source, then every (a, interp) pair.
    const N: usize = 63;
    let a = [0x5Au8; N];
    for b0v in 0..=255u8 {
        for b1v in 0..=255u8 {
            let b0 = [b0v; N];
            let b1 = [b1v; N];
            let expect = N as u64 * a[0].abs_diff(pavgb(b0v, b1v)) as u64;
            assert_eq!(sad_y2(&a, &b0, &b1), expect, "b0={b0v} b1={b1v}");
            assert_eq!(sad_y2(&a, &b0, &b1), sad_y2_scalar(&a, &b0, &b1));
        }
    }
    let b = [0x33u8; N];
    for av in 0..=255u8 {
        let a = [av; N];
        assert_eq!(
            sad_y2(&a, &b, &b),
            N as u64 * av.abs_diff(0x33) as u64,
            "a={av}"
        );
    }
}

#[test]
fn sad_y2_cross_checks_interpolation() {
    // The interpolated reference must be exactly put_pixels_y2's output:
    // an independent composition check through the verified hpeldsp kernel.
    for &n in &[32usize, 33, 63, 64, 65, 100, 257, 1024] {
        let a = pattern(n, 3);
        let b0 = pattern(n, 5);
        let b1 = pattern(n, 7);
        let mut interp = vec![0u8; n];
        put_pixels_y2(&b0, &b1, &mut interp);
        let naive: u64 = (0..n).map(|i| a[i].abs_diff(interp[i]) as u64).sum();
        assert_eq!(sad_y2(&a, &b0, &b1), naive, "n={n}");
    }
}

// ------------------------------------------------------------------ sad_xy2

#[test]
fn sad_xy2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (sa, s0, s1) in [
            (0u32, 1u32, 2u32),
            (7, 11, 13),
            (0xDEAD_BEEF, 0x1234_5678, 0x9ABC),
        ] {
            let a = pattern(n, sa);
            let row0 = pattern(n + 1, s0);
            let row1 = pattern(n + 1, s1);
            assert_eq!(
                sad_xy2(&a, &row0, &row1),
                sad_xy2_scalar(&a, &row0, &row1),
                "n={n}"
            );
            let closed: u64 = (0..n)
                .map(|i| a[i].abs_diff(xy2(row0[i], row0[i + 1], row1[i], row1[i + 1])) as u64)
                .sum();
            assert_eq!(sad_xy2(&a, &row0, &row1), closed, "closed n={n}");
        }
        for a in edge_patterns(n) {
            for row0 in edge_patterns(n + 1) {
                for row1 in edge_patterns(n + 1) {
                    assert_eq!(
                        sad_xy2(&a, &row0, &row1),
                        sad_xy2_scalar(&a, &row0, &row1),
                        "edge n={n}"
                    );
                }
            }
        }
    }
}

#[test]
fn sad_xy2_exhaustive_2x2_boundaries() {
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
                    let src = pattern(N, 0x9ABC);
                    let mut got = src.clone();
                    put_pixels_xy2(&row0, &row1, &mut got);
                    assert_eq!(got[13], expected, "hpeldsp a={a} b={b} c={c} d={d}");
                    // Whole-row SAD must equal the naive sum over the
                    // verified interpolation.
                    let naive: u64 = (0..N).map(|i| src[i].abs_diff(got[i]) as u64).sum();
                    assert_eq!(
                        sad_xy2(&src, &row0, &row1),
                        naive,
                        "a={a} b={b} c={c} d={d}"
                    );
                    assert_eq!(
                        sad_xy2(&src, &row0, &row1),
                        sad_xy2_scalar(&src, &row0, &row1)
                    );
                }
            }
        }
    }
}

// ------------------------------------------------------------------ memory safety

#[test]
fn unaligned_slices_match_scalar() {
    // Offset the slices inside a larger allocation so every load/store is
    // unaligned (the asm contract explicitly allows arbitrary frame
    // pointers).
    for &n in &[32usize, 33, 63, 64, 65, 100, 257] {
        for off in [1usize, 3, 7] {
            let buf = pattern(n + 2 + off, off as u32);

            let row0 = &buf[off..off + n];
            let row1 = &buf[off + 1..off + n + 1];
            let mut dst = pattern(n, 77);
            let mut expect = dst.clone();
            put_no_rnd_pixels_y2_scalar(row0, row1, &mut expect);
            put_no_rnd_pixels_y2(row0, row1, &mut dst);
            assert_eq!(dst, expect, "put no_rnd y2 n={n} off={off}");

            let mut dst = pattern(n, 78);
            let mut expect = dst.clone();
            avg_no_rnd_pixels_y2_scalar(row0, row1, &mut expect);
            avg_no_rnd_pixels_y2(row0, row1, &mut dst);
            assert_eq!(dst, expect, "avg no_rnd y2 n={n} off={off}");

            let a = &buf[off..off + n];
            assert_eq!(
                sad_y2(a, row0, row1),
                sad_y2_scalar(a, row0, row1),
                "sad_y2 n={n} off={off}"
            );

            let src = &buf[off..off + n + 1];
            let b = &buf[off + 1..off + n + 2];
            assert_eq!(
                sad_xy2(a, src, b),
                sad_xy2_scalar(a, src, b),
                "sad_xy2 n={n} off={off}"
            );
        }
    }
}

#[test]
fn no_writes_past_destination() {
    const CANARY: u8 = 0xA7;
    for &n in &[32usize, 33, 63, 64, 65, 100] {
        let row0 = pattern(n, 6);
        let row1 = pattern(n, 7);

        let mut buf = vec![CANARY; n + 8];
        put_no_rnd_pixels_y2(&row0, &row1, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "put no_rnd y2 n={n}");

        let mut buf = vec![CANARY; n + 8];
        avg_no_rnd_pixels_y2(&row0, &row1, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "avg no_rnd y2 n={n}");
    }
}

/// Strided multi-row blocks: the asm block loop is a stride walk over the
/// per-row kernels, so exercising it here covers the real call shape.
#[test]
fn strided_block_accumulation_matches_scalar() {
    for &w in &[8usize, 16, 31, 32, 33, 64] {
        for &h in &[2usize, 4, 16] {
            for stride in [w, w + 1, w + 7] {
                let need = (h - 1) * stride + w;
                let a = pattern(need, 0x11);
                // xy2 reads one sample past each row's width, including the
                // last row, so the planes carry one spare byte.
                let b0 = pattern(need + 1, 0x22);
                let b1 = pattern(need + 1, 0x33);

                let mut got_y2 = 0u64;
                let mut got_xy2 = 0u64;
                let mut exp_y2 = 0u64;
                let mut exp_xy2 = 0u64;
                for y in 0..h {
                    let row = y * stride;
                    let arow = &a[row..row + w];
                    let r0 = &b0[row..row + w];
                    let r1 = &b1[row..row + w];
                    got_y2 += sad_y2(arow, r0, r1);
                    exp_y2 += sad_y2_scalar(arow, r0, r1);
                    // xy2 needs one extra sample per row.
                    let r0x = &b0[row..row + w + 1];
                    let r1x = &b1[row..row + w + 1];
                    got_xy2 += sad_xy2(arow, r0x, r1x);
                    exp_xy2 += sad_xy2_scalar(arow, r0x, r1x);
                }
                assert_eq!(got_y2, exp_y2, "y2 w={w} h={h} stride={stride}");
                assert_eq!(got_xy2, exp_xy2, "xy2 w={w} h={h} stride={stride}");

                // Whole-block SAD is the plain sum of per-pixel abs diffs
                // against the interpolated reference.
                let mut interp = vec![0u8; need];
                for y in 0..h {
                    let row = y * stride;
                    put_pixels_xy2(
                        &b0[row..row + w + 1],
                        &b1[row..row + w + 1],
                        &mut interp[row..row + w],
                    );
                }
                let naive: u64 = (0..h)
                    .flat_map(|y| (0..w).map(move |x| y * stride + x))
                    .map(|i| a[i].abs_diff(interp[i]) as u64)
                    .sum();
                assert_eq!(got_xy2, naive, "xy2 naive w={w} h={h} stride={stride}");
            }
        }
    }
}

/// Report whether the AVX2 dispatch path is what the length tests above
/// exercise on this host (the scalar fallback is always tested too).
#[test]
fn avx2_dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    eprintln!("rustmpeg-simd: AVX2 dispatch active = {avx2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2") || cfg!(not(target_arch = "x86_64")));
    }
}
