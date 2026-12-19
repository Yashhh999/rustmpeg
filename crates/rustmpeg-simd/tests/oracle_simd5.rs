//! Differential oracle tests for the AVX2 kernels added in wave 5, all
//! ported from release/9.1 `libavcodec/x86/me_cmp.asm`:
//! - `me_cmp::vsad_intra` ← `VSAD_INTRA` (`ff_vsad_intra{8,16}`),
//! - `me_cmp::block_sad` ← `SAD` (`ff_sad{8,16}{,u}_sse2`),
//! - `me_cmp::block_sse` ← `SUM_SQUARED_ERRORS` (`ff_sse{8,16}_sse2`).
//!
//! Each SIMD-dispatched entry point is compared for exact equality with its
//! scalar reference (the literal C translation) over:
//! - random block shapes on both sides of the 8/16/32-byte vector cutoffs,
//!   odd tails, zero strides and heavily padded strides,
//! - all-zero / all-255 / checkerboard / ramp edge vectors,
//! - exhaustive small cases (every byte pair for 1x1 blocks, every constant
//!   plane pair for 8x8 blocks, every constant row pair),
//! - an independent C-port oracle already in this workspace
//!   (`kernels::sad_u8_scalar`, `pixelutils::sad_block_scalar`,
//!   `pixelops::ssd_u8_scalar`) so a shared scalar/SIMD mistake cannot hide
//!   behind self-consistency,
//! - unaligned slice starts, and canary bytes around every source block
//!   proving the read-only kernels write nothing.

// Byte-exact DSP tests inherently cast between u8/u16/u32/u64 and slice
// offsets; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::range_plus_one,
    clippy::unreadable_literal
)]

use rustmpeg_simd::kernels::sad_u8_scalar;
use rustmpeg_simd::me_cmp::{
    block_sad, block_sad_scalar, block_sse, block_sse_scalar, vsad_intra, vsad_intra_scalar,
};
use rustmpeg_simd::pixelops::ssd_u8_scalar;
use rustmpeg_simd::pixelutils::sad_block_scalar;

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
/// values around the byte boundaries.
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

/// Required plane size for a `w`x`h` block with `stride` between rows.
fn need(stride: usize, w: usize, h: usize) -> usize {
    if h == 0 { 0 } else { (h - 1) * stride + w }
}

/// Block shapes: widths around the 8/16/32-byte vector cutoffs, heights
/// including 0/1 (empty), odd, and upstream-valid even ones, and strides
/// covering zero, tight, and heavily padded planes.
fn block_cases() -> Vec<(usize, usize, usize)> {
    let mut cases = Vec::new();
    for &w in &[1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100] {
        for &h in &[0usize, 1, 2, 3, 4, 5, 8, 16] {
            for stride in [0usize, w, w + 1, w + 7, w + 32] {
                cases.push((w, h, stride));
            }
        }
    }
    cases
}

// ------------------------------------------------------------------ vsad_intra

#[test]
fn vsad_intra_matches_scalar_all_blocks() {
    for (w, h, stride) in block_cases() {
        let len = need(stride, w, h);
        for seed in [0u32, 7, 0xDEAD_BEEF] {
            let src = pattern(len, seed);
            assert_eq!(
                vsad_intra(&src, stride, w, h),
                vsad_intra_scalar(&src, stride, w, h),
                "w={w} h={h} stride={stride} seed={seed}"
            );
        }
        for p in edge_patterns(len) {
            assert_eq!(
                vsad_intra(&p, stride, w, h),
                vsad_intra_scalar(&p, stride, w, h),
                "edge w={w} h={h} stride={stride}"
            );
        }
    }
}

/// Independent composition check through the already-verified `sad_u8`
/// kernel: vertical intra SAD is the sum of row-to-row SADs.
#[test]
fn vsad_intra_cross_checks_row_sad() {
    for (w, h, stride) in block_cases() {
        if h < 2 {
            continue;
        }
        let src = pattern(need(stride, w, h), 0x5EED);
        let mut expected = 0u64;
        for y in 0..h - 1 {
            expected += sad_u8_scalar(
                &src[y * stride..y * stride + w],
                &src[(y + 1) * stride..(y + 1) * stride + w],
            );
        }
        assert_eq!(
            vsad_intra(&src, stride, w, h),
            expected,
            "w={w} h={h} stride={stride}"
        );
    }
}

#[test]
fn vsad_intra_exhaustive_byte_pairs() {
    const N: usize = 63;
    // w=1, h=2: every (a, b) pair.
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let plane = [a, b];
            assert_eq!(
                vsad_intra(&plane, 1, 1, 2),
                a.abs_diff(b) as u64,
                "a={a} b={b}"
            );
            assert_eq!(
                vsad_intra(&plane, 1, 1, 2),
                vsad_intra_scalar(&plane, 1, 1, 2)
            );
        }
    }
    // Constant row pairs at w=63 (AVX2 block + tail).
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let plane = [vec![a; N], vec![b; N]].concat();
            assert_eq!(
                vsad_intra(&plane, N, N, 2),
                N as u64 * a.abs_diff(b) as u64,
                "a={a} b={b}"
            );
            assert_eq!(
                vsad_intra(&plane, N, N, 2),
                vsad_intra_scalar(&plane, N, N, 2)
            );
        }
    }
}

/// Plant a single differing byte at every position of a 64-byte row so the
/// `psadbw` group boundaries and the 128-bit halves are all exercised.
#[test]
fn vsad_intra_lane_positions() {
    const N: usize = 64;
    for pos in 0..N {
        let row = pattern(N, 0x1111);
        let mut r0 = row.clone();
        let mut r1 = row;
        r0[pos] = 200;
        r1[pos] = 100;
        let plane = [r0, r1].concat();
        assert_eq!(vsad_intra(&plane, N, N, 2), 100, "pos={pos}");
        assert_eq!(
            vsad_intra(&plane, N, N, 2),
            vsad_intra_scalar(&plane, N, N, 2)
        );
    }
}

// ------------------------------------------------------------------ block_sad

#[test]
fn block_sad_matches_scalar_all_blocks() {
    for (w, h, stride) in block_cases() {
        let len = need(stride, w, h);
        for (s1, s2) in [(0u32, 1u32), (7, 11), (0xDEAD_BEEF, 0x1234_5678)] {
            let a = pattern(len, s1);
            let b = pattern(len, s2);
            assert_eq!(
                block_sad(&a, &b, stride, w, h),
                block_sad_scalar(&a, &b, stride, w, h),
                "w={w} h={h} stride={stride} s1={s1} s2={s2}"
            );
            // Existing C-port oracle from pixelutils.
            assert_eq!(
                block_sad(&a, &b, stride, w, h),
                sad_block_scalar(&a, stride, &b, stride, w, h),
                "pixelutils w={w} h={h} stride={stride}"
            );
        }
        for pa in edge_patterns(len) {
            for pb in edge_patterns(len) {
                assert_eq!(
                    block_sad(&pa, &pb, stride, w, h),
                    block_sad_scalar(&pa, &pb, stride, w, h),
                    "edge w={w} h={h} stride={stride}"
                );
            }
        }
    }
}

#[test]
fn block_sad_lane_positions() {
    const N: usize = 64;
    for pos in 0..N {
        let base = pattern(N, 0x1111);
        let mut a = base.clone();
        let mut b = base;
        a[pos] = 250;
        b[pos] = 150;
        assert_eq!(block_sad(&a, &b, N, N, 1), 100, "pos={pos}");
        assert_eq!(
            block_sad(&a, &b, N, N, 1),
            block_sad_scalar(&a, &b, N, N, 1)
        );
    }
}

#[test]
fn block_sad_exhaustive_constants() {
    // Every constant plane pair over an 8x8 block: all psadbw lanes equal.
    const N: usize = 8;
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let pa = [a; N * N];
            let pb = [b; N * N];
            assert_eq!(
                block_sad(&pa, &pb, N, N, N),
                (N * N) as u64 * a.abs_diff(b) as u64,
                "a={a} b={b}"
            );
            assert_eq!(
                block_sad(&pa, &pb, N, N, N),
                block_sad_scalar(&pa, &pb, N, N, N)
            );
        }
    }
    // w=1, h=1: every byte pair.
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            assert_eq!(block_sad(&[a], &[b], 1, 1, 1), a.abs_diff(b) as u64);
        }
    }
}

// ------------------------------------------------------------------ block_sse

#[test]
fn block_sse_matches_scalar_all_blocks() {
    for (w, h, stride) in block_cases() {
        let len = need(stride, w, h);
        for (s1, s2) in [(0u32, 1u32), (7, 11), (0xDEAD_BEEF, 0x1234_5678)] {
            let a = pattern(len, s1);
            let b = pattern(len, s2);
            assert_eq!(
                block_sse(&a, &b, stride, w, h),
                block_sse_scalar(&a, &b, stride, w, h),
                "w={w} h={h} stride={stride} s1={s1} s2={s2}"
            );
            // Existing C-port oracle from pixelops, composed row-wise.
            let mut expected = 0u64;
            for y in 0..h {
                let row = y * stride;
                expected += ssd_u8_scalar(&a[row..row + w], &b[row..row + w]);
            }
            assert_eq!(
                block_sse(&a, &b, stride, w, h),
                expected,
                "pixelops w={w} h={h} stride={stride}"
            );
        }
        for pa in edge_patterns(len) {
            for pb in edge_patterns(len) {
                assert_eq!(
                    block_sse(&pa, &pb, stride, w, h),
                    block_sse_scalar(&pa, &pb, stride, w, h),
                    "edge w={w} h={h} stride={stride}"
                );
            }
        }
    }
}

#[test]
fn block_sse_lane_positions() {
    const N: usize = 64;
    for pos in 0..N {
        let base = pattern(N, 0x2222);
        let mut a = base.clone();
        let mut b = base;
        a[pos] = 255;
        b[pos] = 0;
        assert_eq!(block_sse(&a, &b, N, N, 1), 65025, "pos={pos}");
        assert_eq!(
            block_sse(&a, &b, N, N, 1),
            block_sse_scalar(&a, &b, N, N, 1)
        );
    }
}

#[test]
fn block_sse_exhaustive_constants() {
    // Every constant plane pair over an 8x8 block.
    const N: usize = 8;
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let pa = [a; N * N];
            let pb = [b; N * N];
            let d = a as i32 - b as i32;
            assert_eq!(
                block_sse(&pa, &pb, N, N, N),
                (N * N) as u64 * (d * d) as u64,
                "a={a} b={b}"
            );
            assert_eq!(
                block_sse(&pa, &pb, N, N, N),
                block_sse_scalar(&pa, &pb, N, N, N)
            );
        }
    }
    // w=1, h=1: every byte pair.
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let d = a as i32 - b as i32;
            assert_eq!(block_sse(&[a], &[b], 1, 1, 1), (d * d) as u64);
        }
    }
}

// ------------------------------------------------------------------ memory safety

#[test]
fn unaligned_slices_match_scalar() {
    // Offset the slices inside a larger allocation so every load is
    // unaligned (the asm contract explicitly allows arbitrary pointers).
    for &n in &[8usize, 16, 32, 33, 63, 64, 65, 100, 257] {
        for off in [1usize, 3, 7] {
            let stride = n + 3;
            let len = need(stride, n, 4);
            let buf = pattern(2 * len + off + 1, off as u32);
            let p1 = &buf[off..off + len];
            let p2 = &buf[off + 1..off + 1 + len];
            assert_eq!(
                vsad_intra(p1, stride, n, 4),
                vsad_intra_scalar(p1, stride, n, 4),
                "vsad_intra n={n} off={off}"
            );
            assert_eq!(
                block_sad(p1, p2, stride, n, 4),
                block_sad_scalar(p1, p2, stride, n, 4),
                "block_sad n={n} off={off}"
            );
            assert_eq!(
                block_sse(p1, p2, stride, n, 4),
                block_sse_scalar(p1, p2, stride, n, 4),
                "block_sse n={n} off={off}"
            );
        }
    }
}

#[test]
fn canaries_survive_read_only_kernels() {
    // The kernels have no destination; wrap the block in canary bytes and
    // check nothing is written anywhere in the buffer.
    const CANARY: u8 = 0xA7;
    for (w, h, stride) in [
        (8usize, 8usize, 8usize),
        (16, 16, 21),
        (32, 8, 40),
        (33, 5, 41),
    ] {
        let len = need(stride, w, h);
        for seed in [0u32, 5] {
            let inner = pattern(len, seed);
            let mut buf = vec![CANARY; len + 16];
            buf[8..8 + len].copy_from_slice(&inner);
            let block = &buf[8..8 + len];
            let _ = vsad_intra(block, stride, w, h);
            assert!(buf[..8].iter().all(|&x| x == CANARY), "vsad pre");
            assert!(buf[8 + len..].iter().all(|&x| x == CANARY), "vsad post");

            let mut buf2 = vec![CANARY; len + 16];
            buf2[8..8 + len].copy_from_slice(&inner);
            let block2 = &buf2[8..8 + len];
            let _ = block_sad(block, block2, stride, w, h);
            let _ = block_sse(block, block2, stride, w, h);
            assert!(buf2[..8].iter().all(|&x| x == CANARY), "blocks pre");
            assert!(buf2[8 + len..].iter().all(|&x| x == CANARY), "blocks post");
        }
    }
}

/// Report whether the AVX2 dispatch path is what the tests above exercise
/// on this host (the scalar fallback is always tested too).
#[test]
fn avx2_dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    eprintln!("rustmpeg-simd: AVX2 dispatch active = {avx2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2") || cfg!(not(target_arch = "x86_64")));
    }
}
