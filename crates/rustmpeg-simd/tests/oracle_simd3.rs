//! Differential oracle tests for the AVX2 kernels added in wave 231:
//! vertical half-pel (`hpeldsp::*_y2`), no-rounding horizontal half-pel
//! (`hpeldsp::*_no_rnd_pixels_x2`) and strided block SAD
//! (`pixelutils::sad_{8x8,16x16,32x32}`).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with
//! its scalar reference (the literal asm/C translation) over:
//! - random lengths on both sides of the 32-byte AVX2 threshold and odd
//!   tails,
//! - all-zero / all-255 / checkerboard / ramp edge vectors,
//! - exhaustive byte-pair products (every `pavgb` / floor-average carry
//!   case) and exhaustive constant-plane 8x8 block SAD,
//! - strided planes with padding, zero stride and unaligned starts,
//! - canary buffers proving no store leaves the destination slice.
//!
//! The block SAD kernels are additionally checked against the independent
//! C-port oracle in `rustmpeg_util::pixelutils` (`block_sad_*_c`), so a
//! shared scalar/SIMD mistake cannot hide behind self-consistency.

// Byte-exact DSP tests inherently cast between u8/u16/u32/u64 and slice
// offsets; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::range_plus_one,
    clippy::unreadable_literal
)]

use rustmpeg_simd::hpeldsp::{
    avg_no_rnd_pixels_x2, avg_no_rnd_pixels_x2_scalar, avg_pixels_y2, avg_pixels_y2_scalar,
    put_no_rnd_pixels_x2, put_no_rnd_pixels_x2_scalar, put_pixels_y2, put_pixels_y2_scalar,
};
use rustmpeg_simd::pixelutils::{
    sad_8x8, sad_8x8_scalar, sad_16x16, sad_16x16_scalar, sad_32x32, sad_32x32_scalar,
};
use rustmpeg_util::pixelutils::{block_sad_8x8_c, block_sad_16x16_c, block_sad_32x32_c};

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

/// `no_rnd`: floor average, `(a + b) >> 1`.
fn no_rnd(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16) >> 1) as u8
}

// ------------------------------------------------------------------ y2

#[test]
fn put_pixels_y2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
            let row0 = pattern(n, seed);
            let row1 = pattern(n, seed ^ 0x9E37_79B9);
            let mut expect = vec![0u8; n];
            let mut got = vec![0u8; n];
            put_pixels_y2_scalar(&row0, &row1, &mut expect);
            put_pixels_y2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "n={n} seed={seed}");
            for i in 0..n {
                assert_eq!(got[i], pavgb(row0[i], row1[i]), "closed form n={n} i={i}");
            }
        }
        for row0 in edge_patterns(n) {
            for row1 in edge_patterns(n) {
                let mut expect = vec![0u8; n];
                let mut got = vec![0u8; n];
                put_pixels_y2_scalar(&row0, &row1, &mut expect);
                put_pixels_y2(&row0, &row1, &mut got);
                assert_eq!(got, expect, "edge n={n}");
            }
        }
    }
}

#[test]
fn avg_pixels_y2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (s0, s1, sd) in [
            (0u32, 1u32, 2u32),
            (7, 11, 13),
            (0xDEAD_BEEF, 0x1234_5678, 0x9ABC),
        ] {
            let row0 = pattern(n, s0);
            let row1 = pattern(n, s1);
            let base = pattern(n, sd);
            let mut expect = base.clone();
            let mut got = base.clone();
            avg_pixels_y2_scalar(&row0, &row1, &mut expect);
            avg_pixels_y2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "n={n}");
            for i in 0..n {
                assert_eq!(
                    got[i],
                    pavgb(pavgb(row0[i], row1[i]), base[i]),
                    "closed form n={n} i={i}"
                );
            }
        }
        for row0 in edge_patterns(n) {
            for row1 in edge_patterns(n) {
                for base in edge_patterns(n) {
                    let mut expect = base.clone();
                    let mut got = base;
                    avg_pixels_y2_scalar(&row0, &row1, &mut expect);
                    avg_pixels_y2(&row0, &row1, &mut got);
                    assert_eq!(got, expect, "edge n={n}");
                }
            }
        }
    }
}

#[test]
fn y2_exhaustive_byte_pairs() {
    // Every (a, b) pair in a 63-byte row: one full AVX2 block plus a
    // 31-byte scalar tail.
    const N: usize = 63;
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let row0 = [a; N];
            let row1 = [b; N];

            let mut expect = [0x5Au8; N];
            let mut got = [0x5Au8; N];
            put_pixels_y2_scalar(&row0, &row1, &mut expect);
            put_pixels_y2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "put a={a} b={b}");
            assert!(
                got.iter().all(|&x| x == pavgb(a, b)),
                "put closed a={a} b={b}"
            );

            let mut expect = [0x5Au8; N];
            let mut got = [0x5Au8; N];
            avg_pixels_y2_scalar(&row0, &row1, &mut expect);
            avg_pixels_y2(&row0, &row1, &mut got);
            assert_eq!(got, expect, "avg a={a} b={b}");
            assert_eq!(got[0], pavgb(pavgb(a, b), 0x5A), "avg closed a={a} b={b}");
        }
    }
}

// ------------------------------------------------------------------ no_rnd_x2

#[test]
fn no_rnd_x2_matches_scalar_all_lengths() {
    for &n in LENGTHS {
        for (seed, dseed) in [(0u32, 3u32), (7, 11), (0xDEAD_BEEF, 0x1234_5678)] {
            let src = pattern(n + 1, seed);
            let base = pattern(n, dseed);

            let mut expect = base.clone();
            let mut got = base.clone();
            put_no_rnd_pixels_x2_scalar(&src, &mut expect);
            put_no_rnd_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "put n={n}");
            for i in 0..n {
                assert_eq!(got[i], no_rnd(src[i], src[i + 1]), "put closed n={n} i={i}");
            }

            let mut expect = base.clone();
            let mut got = base.clone();
            avg_no_rnd_pixels_x2_scalar(&src, &mut expect);
            avg_no_rnd_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "avg n={n}");
            for i in 0..n {
                assert_eq!(
                    got[i],
                    pavgb(no_rnd(src[i], src[i + 1]), base[i]),
                    "avg closed n={n} i={i}"
                );
            }
        }
        for src in edge_patterns(n + 1) {
            for dst in edge_patterns(n) {
                let mut expect = dst.clone();
                let mut got = dst.clone();
                put_no_rnd_pixels_x2_scalar(&src, &mut expect);
                put_no_rnd_pixels_x2(&src, &mut got);
                assert_eq!(got, expect, "put edge n={n}");

                let mut expect = dst.clone();
                let mut got = dst;
                avg_no_rnd_pixels_x2_scalar(&src, &mut expect);
                avg_no_rnd_pixels_x2(&src, &mut got);
                assert_eq!(got, expect, "avg edge n={n}");
            }
        }
    }
}

#[test]
fn no_rnd_x2_exhaustive_byte_pairs() {
    // Every (a, b) pair in a 63-byte destination: one full AVX2 block plus
    // a 31-byte scalar tail, both parity phases of the alternation.
    const N: usize = 63;
    let mut src = [0u8; N + 1];
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            for (i, s) in src.iter_mut().enumerate() {
                *s = if i % 2 == 0 { a } else { b };
            }
            let mut expect = [0x5Au8; N];
            let mut got = [0x5Au8; N];
            put_no_rnd_pixels_x2_scalar(&src, &mut expect);
            put_no_rnd_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "put a={a} b={b}");
            assert!(
                got.iter().all(|&x| x == no_rnd(a, b)),
                "put closed a={a} b={b}"
            );

            let mut expect = [0x5Au8; N];
            let mut got = [0x5Au8; N];
            avg_no_rnd_pixels_x2_scalar(&src, &mut expect);
            avg_no_rnd_pixels_x2(&src, &mut got);
            assert_eq!(got, expect, "avg a={a} b={b}");
            assert_eq!(got[0], pavgb(no_rnd(a, b), 0x5A), "avg closed a={a} b={b}");
        }
    }
}

// ------------------------------------------------------------------ pixelutils

/// Compute all three block sizes at `(w, w)` on padded planes.
#[test]
fn pixelutils_matches_scalar_all_strides() {
    for (w, h) in [(8usize, 8usize), (16, 16), (32, 32)] {
        for stride in [0usize, w, w + 1, w + 3, w + 16, w + 33] {
            for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
                let n = (h - 1) * stride + w;
                let a = pattern(n, seed);
                let b = pattern(n, seed ^ 0x5555);
                let (expect, got) = match w {
                    8 => (
                        sad_8x8_scalar(&a, stride, &b, stride),
                        sad_8x8(&a, stride, &b, stride),
                    ),
                    16 => (
                        sad_16x16_scalar(&a, stride, &b, stride),
                        sad_16x16(&a, stride, &b, stride),
                    ),
                    _ => (
                        sad_32x32_scalar(&a, stride, &b, stride),
                        sad_32x32(&a, stride, &b, stride),
                    ),
                };
                assert_eq!(got, expect, "w={w} stride={stride} seed={seed}");
            }
            // Edge planes.
            for pa in edge_patterns((h - 1) * stride + w) {
                for pb in edge_patterns((h - 1) * stride + w) {
                    let (expect, got) = match w {
                        8 => (
                            sad_8x8_scalar(&pa, stride, &pb, stride),
                            sad_8x8(&pa, stride, &pb, stride),
                        ),
                        16 => (
                            sad_16x16_scalar(&pa, stride, &pb, stride),
                            sad_16x16(&pa, stride, &pb, stride),
                        ),
                        _ => (
                            sad_32x32_scalar(&pa, stride, &pb, stride),
                            sad_32x32(&pa, stride, &pb, stride),
                        ),
                    };
                    assert_eq!(got, expect, "edge w={w} stride={stride}");
                }
            }
        }
    }
}

/// Cross-check against the independent C-port oracle in rustmpeg-util.
#[test]
fn pixelutils_matches_util_c_oracle() {
    for (w, stride) in [
        (8usize, 8usize),
        (8, 13),
        (16, 16),
        (16, 21),
        (32, 32),
        (32, 47),
    ] {
        let n = (w - 1) * stride + w;
        for seed in [0u32, 5, 0x1234_5678] {
            let a = pattern(n, seed);
            let b = pattern(n, seed ^ 0xA5A5);
            match w {
                8 => {
                    assert_eq!(
                        sad_8x8_scalar(&a, stride, &b, stride),
                        block_sad_8x8_c(&a, stride, &b, stride) as u64
                    );
                    assert_eq!(
                        sad_8x8(&a, stride, &b, stride),
                        block_sad_8x8_c(&a, stride, &b, stride) as u64
                    );
                }
                16 => {
                    assert_eq!(
                        sad_16x16_scalar(&a, stride, &b, stride),
                        block_sad_16x16_c(&a, stride, &b, stride) as u64
                    );
                    assert_eq!(
                        sad_16x16(&a, stride, &b, stride),
                        block_sad_16x16_c(&a, stride, &b, stride) as u64
                    );
                }
                _ => {
                    assert_eq!(
                        sad_32x32_scalar(&a, stride, &b, stride),
                        block_sad_32x32_c(&a, stride, &b, stride) as u64
                    );
                    assert_eq!(
                        sad_32x32(&a, stride, &b, stride),
                        block_sad_32x32_c(&a, stride, &b, stride) as u64
                    );
                }
            }
        }
    }
}

/// Exhaustive constant-plane 8x8 SAD: every `psadbw` lane combination.
#[test]
fn pixelutils_8x8_exhaustive_constants() {
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let pa = [a; 64];
            let pb = [b; 64];
            assert_eq!(
                sad_8x8(&pa, 8, &pb, 8),
                64 * a.abs_diff(b) as u64,
                "a={a} b={b}"
            );
            assert_eq!(sad_8x8(&pa, 8, &pb, 8), sad_8x8_scalar(&pa, 8, &pb, 8));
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
            put_pixels_y2_scalar(row0, row1, &mut expect);
            put_pixels_y2(row0, row1, &mut dst);
            assert_eq!(dst, expect, "put y2 n={n} off={off}");

            let mut dst = pattern(n, 78);
            let mut expect = dst.clone();
            avg_pixels_y2_scalar(row0, row1, &mut expect);
            avg_pixels_y2(row0, row1, &mut dst);
            assert_eq!(dst, expect, "avg y2 n={n} off={off}");

            let src = &buf[off..off + n + 1];
            let mut dst = pattern(n, 79);
            let mut expect = dst.clone();
            put_no_rnd_pixels_x2_scalar(src, &mut expect);
            put_no_rnd_pixels_x2(src, &mut dst);
            assert_eq!(dst, expect, "put no_rnd n={n} off={off}");

            let mut dst = pattern(n, 80);
            let mut expect = dst.clone();
            avg_no_rnd_pixels_x2_scalar(src, &mut expect);
            avg_no_rnd_pixels_x2(src, &mut dst);
            assert_eq!(dst, expect, "avg no_rnd n={n} off={off}");

            // Block SAD with an unaligned start and padded stride.
            let stride = n + 3;
            let need = (8 - 1) * stride + 8;
            let big1 = pattern(need + off, 0x11);
            let big2 = pattern(need + off, 0x22);
            let p1 = &big1[off..off + need];
            let p2 = &big2[off..off + need];
            assert_eq!(
                sad_8x8(p1, stride, p2, stride),
                sad_8x8_scalar(p1, stride, p2, stride)
            );
        }
    }
}

#[test]
fn no_writes_past_destination() {
    const CANARY: u8 = 0xA7;
    for &n in &[32usize, 33, 63, 64, 65, 100] {
        let src = pattern(n + 1, 5);
        let row0 = pattern(n, 6);
        let row1 = pattern(n, 7);

        let mut buf = vec![CANARY; n + 8];
        put_pixels_y2(&row0, &row1, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "y2 n={n}");

        let mut buf = vec![CANARY; n + 8];
        avg_pixels_y2(&row0, &row1, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "avg y2 n={n}");

        let mut buf = vec![CANARY; n + 8];
        put_no_rnd_pixels_x2(&src, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "no_rnd n={n}");

        let mut buf = vec![CANARY; n + 8];
        avg_no_rnd_pixels_x2(&src, &mut buf[..n]);
        assert!(buf[n..].iter().all(|&x| x == CANARY), "avg no_rnd n={n}");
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
