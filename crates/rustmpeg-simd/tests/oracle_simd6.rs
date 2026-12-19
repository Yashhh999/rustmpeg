//! Differential oracle tests for the AVX2 kernels added in wave 271, all
//! ported from release/9.1 x86 asm:
//! - `videodsp::emulated_edge_mc` ← `emu_edge_vfix{1..22}` / `emu_edge_vvar`
//!   and `emu_edge_hfix{2..22}` / `emu_edge_hvar`
//!   (`libavcodec/x86/videodsp.asm`, C reference
//!   `libavcodec/videodsp_template.c`),
//! - `pixblockdsp::get_pixels` ← `ff_get_pixels_sse2`,
//! - `pixblockdsp::diff_pixels` ← `ff_diff_pixels_sse2`
//!   (`libavcodec/x86/pixblockdsp.asm`, C references in
//!   `libavcodec/pixblockdsp.c`).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with its
//! scalar reference (the literal C translation) over:
//! - exhaustive small picture/block/origin combinations (edge emulation) and
//!   every stride on both sides of the vector cutoffs,
//! - random shapes with random origins far outside the picture on every
//!   side, and single-picture edge cases (1x1, tall, wide),
//! - all-zero / all-255 / ramp / checkerboard pictures,
//! - lane-position checks: one differing byte planted at every position,
//! - exhaustive byte values (every constant plane) and every byte pair for
//!   the `i16` difference,
//! - unaligned source slices and canary bytes around every destination,
//!   proving no write leaves the requested block.
//!
//! `emulated_edge_mc` is additionally checked against an independent
//! clamp-per-pixel oracle (no shared window/clamping logic), so a shared
//! scalar/SIMD mistake cannot hide behind self-consistency.

// Byte-exact DSP tests inherently cast between u8/u16/i16/i32 and slice
// offsets; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::unreadable_literal
)]

use rustmpeg_simd::pixblockdsp::{diff_pixels, diff_pixels_scalar, get_pixels, get_pixels_scalar};
use rustmpeg_simd::videodsp::{emulated_edge_mc, emulated_edge_mc_scalar};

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
    ]
}

/// Required plane size for a `w`x`h` block with `stride` between rows.
fn need(stride: usize, w: usize, h: usize) -> usize {
    if h == 0 { 0 } else { (h - 1) * stride + w }
}

// ------------------------------------------------------------------ videodsp

/// Independent clamp-per-pixel oracle (the shape several codec ports in this
/// workspace use): `dst[by][bx] = src[clamp(sy+by)][clamp(sx+bx)]`. No
/// window/clamping logic is shared with the kernels.
fn naive_edge_mc(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: usize,
    h: usize,
) {
    if w == 0 || h == 0 {
        return;
    }
    for by in 0..block_h {
        let sy = (src_y as i64 + by as i64).clamp(0, h as i64 - 1) as usize;
        for bx in 0..block_w {
            let sx = (src_x as i64 + bx as i64).clamp(0, w as i64 - 1) as usize;
            dst[by * dst_stride + bx] = src[sy * src_stride + sx];
        }
    }
}

/// Run all three implementations on one case and require exact equality.
fn check_edge_mc(
    src: &[u8],
    src_stride: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: usize,
    h: usize,
    dst_stride: usize,
) {
    let dst_len = need(dst_stride, block_w, block_h);
    let mut expect = vec![0xEEu8; dst_len];
    naive_edge_mc(
        &mut expect,
        dst_stride,
        src,
        src_stride,
        block_w,
        block_h,
        src_x,
        src_y,
        w,
        h,
    );
    let mut scalar = vec![0xEEu8; dst_len];
    emulated_edge_mc_scalar(
        &mut scalar,
        dst_stride,
        src,
        src_stride,
        block_w,
        block_h,
        src_x,
        src_y,
        w,
        h,
    );
    assert_eq!(
        scalar, expect,
        "scalar w={w} h={h} bw={block_w} bh={block_h} sx={src_x} sy={src_y} dstride={dst_stride}"
    );
    let mut simd = vec![0xEEu8; dst_len];
    emulated_edge_mc(
        &mut simd, dst_stride, src, src_stride, block_w, block_h, src_x, src_y, w, h,
    );
    assert_eq!(
        simd, expect,
        "simd w={w} h={h} bw={block_w} bh={block_h} sx={src_x} sy={src_y} dstride={dst_stride}"
    );
}

/// Exhaustive small cases: every picture size 1..=3, block 1..=4, every
/// origin in `[-block-2, w+2]` and three destination strides.
#[test]
fn emulated_edge_mc_exhaustive_small() {
    for w in 1..=3usize {
        for h in 1..=3usize {
            for stride in [w, w + 1, w + 5] {
                let src = pattern(need(stride, w, h), (w * 31 + h) as u32);
                for block_w in 1..=4usize {
                    for block_h in 1..=4usize {
                        for src_y in -(block_h as i32) - 2..=h as i32 + 2 {
                            for src_x in -(block_w as i32) - 2..=w as i32 + 2 {
                                for dst_stride in [block_w, block_w + 1, block_w + 7] {
                                    check_edge_mc(
                                        &src, stride, block_w, block_h, src_x, src_y, w, h,
                                        dst_stride,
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

fn lcg(s: &mut u32, bits: u32) -> u32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    *s >> (32 - bits)
}

#[test]
fn emulated_edge_mc_random_and_edges() {
    let mut s = 0xC0FFEEu32;
    for _ in 0..300 {
        let w = 1 + lcg(&mut s, 6) as usize * 4; // 1..=64-ish
        let h = 1 + lcg(&mut s, 6) as usize * 3;
        let stride = w + lcg(&mut s, 3) as usize * 5;
        let seed = s;
        let src = pattern(need(stride, w, h), seed);
        let block_w = 1 + lcg(&mut s, 6) as usize * 6;
        let block_h = 1 + lcg(&mut s, 4) as usize * 3;
        let src_x = lcg(&mut s, 9) as i32 - 4 - block_w as i32;
        let src_y = lcg(&mut s, 9) as i32 - 4 - block_h as i32;
        let dst_stride = block_w + lcg(&mut s, 2) as usize * 3;
        check_edge_mc(
            &src, stride, block_w, block_h, src_x, src_y, w, h, dst_stride,
        );
    }
    // Single-picture edge cases and every extreme constant picture.
    for &(w, h) in &[(1usize, 1usize), (1, 37), (37, 1), (2, 2), (16, 16)] {
        for stride in [w, w + 1, w + 11] {
            for p in edge_patterns(need(stride, w, h)) {
                for &(bw, bh) in &[(1usize, 1usize), (8, 8), (9, 3), (23, 17), (64, 5)] {
                    for &(sx, sy) in &[
                        (-100, -100),
                        (-1, -1),
                        (0, 0),
                        (1, 1),
                        (w as i32, h as i32),
                        (100, 100),
                    ] {
                        check_edge_mc(&p, stride, bw, bh, sx, sy, w, h, bw + 4);
                    }
                }
            }
        }
    }
    // Extreme i32 origins: the C clamps them into the picture (the C pointer
    // arithmetic would overflow, which is UB there; this port defines it as
    // the clamp result).
    let src = pattern(need(13, 8, 8), 7);
    for &(sx, sy) in &[
        (i32::MAX, i32::MAX),
        (i32::MIN, i32::MIN),
        (i32::MIN, i32::MAX),
        (i32::MAX, i32::MIN),
    ] {
        check_edge_mc(&src, 13, 8, 8, sx, sy, 8, 8, 12);
    }
}

/// Canary bytes around the destination and an unaligned source slice.
#[test]
fn emulated_edge_mc_canaries_and_unaligned() {
    const CANARY: u8 = 0xA7;
    const PAD: usize = 9;
    for &(w, h, stride) in &[
        (8usize, 8usize, 8usize),
        (17, 9, 21),
        (32, 5, 40),
        (63, 31, 64),
    ] {
        let src_len = need(stride, w, h);
        for off in [0usize, 1, 3, 7] {
            let big = pattern(src_len + off, off as u32 + 1);
            let src = &big[off..off + src_len];
            for &(bw, bh) in &[(8usize, 8usize), (16, 4), (33, 7), (22, 9)] {
                for &(sx, sy) in &[(-(bw as i32), -1), (0, 0), (1, 2), (w as i32, h as i32)] {
                    let dst_stride = bw + 3;
                    let dst_len = need(dst_stride, bw, bh);
                    let mut buf = vec![CANARY; dst_len + 2 * PAD];
                    {
                        let block = &mut buf[PAD..PAD + dst_len];
                        emulated_edge_mc(block, dst_stride, src, stride, bw, bh, sx, sy, w, h);
                    }
                    assert!(
                        buf[..PAD].iter().all(|&x| x == CANARY),
                        "pre canary w={w} off={off}"
                    );
                    assert!(
                        buf[PAD + dst_len..].iter().all(|&x| x == CANARY),
                        "post canary w={w} off={off}"
                    );
                    let mut expect = vec![CANARY; dst_len];
                    naive_edge_mc(&mut expect, dst_stride, src, stride, bw, bh, sx, sy, w, h);
                    assert_eq!(
                        &buf[PAD..PAD + dst_len],
                        &expect[..],
                        "data w={w} off={off} bw={bw} bh={bh} sx={sx} sy={sy}"
                    );
                }
            }
        }
    }
    // w == 0 or h == 0: the C function returns without touching dst.
    let src = pattern(64, 3);
    let mut buf = vec![CANARY; 128];
    emulated_edge_mc(&mut buf, 16, &src, 8, 8, 8, 0, 0, 0, 8);
    emulated_edge_mc(&mut buf, 16, &src, 8, 8, 8, 0, 0, 8, 0);
    assert!(buf.iter().all(|&x| x == CANARY), "zero dims wrote to dst");
}

// ------------------------------------------------------------------ pixblockdsp

fn i16_canary_pattern(n: usize, seed: u32) -> Vec<i16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as i16
        })
        .collect()
}

#[test]
fn get_pixels_matches_closed_form_all_strides() {
    for stride in 0..=40usize {
        let src = pattern(need(stride, 8, 8), stride as u32 + 1);
        let mut got = [0i16; 64];
        get_pixels(&mut got, &src, stride);
        let mut expect = [0i16; 64];
        get_pixels_scalar(&mut expect, &src, stride);
        assert_eq!(got, expect, "stride={stride}");
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(
                    got[y * 8 + x] as usize,
                    src[y * stride + x] as usize,
                    "stride={stride} y={y} x={x}"
                );
            }
        }
    }
    // All-constant planes: every byte value.
    for v in 0..=255u8 {
        let src = [v; 64];
        let mut got = [0i16; 64];
        get_pixels(&mut got, &src, 8);
        assert!(got.iter().all(|&x| x == v as i16), "v={v}");
    }
}

#[test]
fn get_pixels_lane_positions() {
    for &stride in &[8usize, 9, 13, 32] {
        for y in 0..8 {
            for x in 0..8 {
                let mut src = vec![0x55u8; need(stride, 8, 8)];
                src[y * stride + x] = 0xAB;
                let mut got = [0i16; 64];
                get_pixels(&mut got, &src, stride);
                for i in 0..64 {
                    let expected = if i == y * 8 + x { 0xAB } else { 0x55 };
                    assert_eq!(got[i], expected, "stride={stride} y={y} x={x} i={i}");
                }
            }
        }
    }
}

#[test]
fn diff_pixels_matches_closed_form_all_strides() {
    for stride in 0..=40usize {
        let s1 = pattern(need(stride, 8, 8), stride as u32 + 3);
        let s2 = pattern(need(stride, 8, 8), stride as u32 + 99);
        let mut got = [0i16; 64];
        diff_pixels(&mut got, &s1, &s2, stride);
        let mut expect = [0i16; 64];
        diff_pixels_scalar(&mut expect, &s1, &s2, stride);
        assert_eq!(got, expect, "stride={stride}");
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(
                    got[y * 8 + x] as i32,
                    s1[y * stride + x] as i32 - s2[y * stride + x] as i32,
                    "stride={stride} y={y} x={x}"
                );
            }
        }
    }
}

#[test]
fn diff_pixels_lane_positions() {
    for &stride in &[8usize, 9, 13, 32] {
        for y in 0..8 {
            for x in 0..8 {
                let mut s1 = vec![0x55u8; need(stride, 8, 8)];
                let mut s2 = vec![0x33u8; need(stride, 8, 8)];
                s1[y * stride + x] = 0xFF;
                s2[y * stride + x] = 0x00;
                let mut got = [0i16; 64];
                diff_pixels(&mut got, &s1, &s2, stride);
                for i in 0..64 {
                    let expected = if i == y * 8 + x { 255 } else { 0x55 - 0x33 };
                    assert_eq!(got[i], expected, "stride={stride} y={y} x={x} i={i}");
                }
            }
        }
    }
}

/// Every byte pair at one planted position (all 65536 `i16` differences).
#[test]
fn diff_pixels_exhaustive_byte_pairs() {
    const STRIDE: usize = 11;
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let mut s1 = vec![0u8; need(STRIDE, 8, 8)];
            let mut s2 = vec![0u8; need(STRIDE, 8, 8)];
            s1[3 * STRIDE + 5] = a;
            s2[3 * STRIDE + 5] = b;
            let mut got = [0i16; 64];
            diff_pixels(&mut got, &s1, &s2, STRIDE);
            assert_eq!(got[3 * 8 + 5], a as i16 - b as i16, "a={a} b={b}");
            for i in 0..64 {
                if i != 3 * 8 + 5 {
                    assert_eq!(got[i], 0, "a={a} b={b} i={i}");
                }
            }
        }
    }
}

/// Canary coefficients around the 64-element block, and unaligned sources.
#[test]
fn pixblock_canaries_and_unaligned_sources() {
    const PAD: usize = 5;
    let canary = i16_canary_pattern(64 + 2 * PAD, 0xBEEF);
    for &stride in &[8usize, 9, 17, 40] {
        let src_len = need(stride, 8, 8);
        for off in [0usize, 1, 3, 7] {
            let big1 = pattern(src_len + off, off as u32 + 2);
            let big2 = pattern(src_len + off, off as u32 + 77);
            let s1 = &big1[off..off + src_len];
            let s2 = &big2[off..off + src_len];

            let mut a = canary.clone();
            get_pixels(&mut a[PAD..PAD + 64], s1, stride);
            assert_eq!(a[..PAD], canary[..PAD], "get pre");
            assert_eq!(a[PAD + 64..], canary[PAD + 64..], "get post");

            let mut b = canary.clone();
            diff_pixels(&mut b[PAD..PAD + 64], s1, s2, stride);
            assert_eq!(b[..PAD], canary[..PAD], "diff pre");
            assert_eq!(b[PAD + 64..], canary[PAD + 64..], "diff post");

            let mut expect = [0i16; 64];
            get_pixels_scalar(&mut expect, s1, stride);
            assert_eq!(
                &a[PAD..PAD + 64],
                &expect[..],
                "get off={off} stride={stride}"
            );
            diff_pixels_scalar(&mut expect, s1, s2, stride);
            assert_eq!(
                &b[PAD..PAD + 64],
                &expect[..],
                "diff off={off} stride={stride}"
            );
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
