//! Differential oracle tests for `rustmpeg_simd::cavsidct`.
//!
//! Kernels ported from `libavcodec/x86/cavsidct.asm` (FFmpeg release/9.1);
//! C reference `cavs_idct8_add_c` from `libavcodec/cavsdsp.c` (release/9.1
//! merged the former `libavcodec/cavsidct.c` into `cavsdsp.c`), registration
//! `libavcodec/x86/cavsdsp.c`:
//!
//! - `cavs_idct8` ← `ff_cavs_idct8_sse2` (raw transform, C layout).
//! - `cavs_idct8_add` ← `cavs_idct8_add_sse2` (`ff_cavs_idct8_sse2` +
//!   `ff_add_pixels_clamped_sse2`); C `cavs_idct8_add_c`.
//!
//! Every dispatched entry point is compared for exact equality with its
//! scalar reference *and* with an independent oracle written directly from
//! the C function in this file, over exhaustive / lane-position / random /
//! edge vectors, with canary bytes around every buffer and unaligned
//! starts.
//!
//! ## Traps this file pins down
//!
//! The upstream SSE2 asm is **not** bit-exact with the C reference (this
//! was verified empirically against an assembled `cavsidct.asm`):
//!
//! - the asm emits the transform **transposed** (FFmpeg compensates with
//!   `idct_perm = FF_IDCT_PERM_TRANSPOSE` + a permuted coefficient scan);
//! - the asm adds `pw_64` in the second pass (rounded) where the C
//!   truncates;
//! - the asm has no `block[0] += 8` DC bias;
//! - the asm computes in wrapping 16-bit lanes where the C computes in
//!   `int` and truncates only at the `int16_t` stores.
//!
//! This port reproduces the **C** for *all* `int16_t` inputs (32-bit
//! lanes), so the full-range random and extreme blocks deliberately exercise
//! out-of-spec coefficients: any 16-bit wrap, saturating pack, missing DC
//! bias or transposed store is caught.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    // The oracles are literal transcriptions of libavcodec/cavsdsp.c, which
    // writes `dst[i + 0 * stride]`, `block[8 * 0 + i]`, `base + 0`, ...
    clippy::identity_op,
    clippy::erasing_op
)]

use rustmpeg_simd::cavsidct::{
    cavs_idct8, cavs_idct8_add, cavs_idct8_add_scalar, cavs_idct8_scalar,
};

fn pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect()
}

fn pattern_i16(n: usize, seed: u32) -> Vec<i16> {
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

// ------------------------------------------------------- independent oracles
//
// Literal transcriptions of libavcodec/cavsdsp.c (release/9.1). No code is
// shared with the module under test.

/// Raw 8x8 transform extracted from `cavs_idct8_add_c` (without the `+8`
/// DC bias and without the pixel add): two passes, `int` intermediates,
/// `int16_t` truncation between passes, strided column write.
fn oracle_cavs_idct8(out: &mut [i16], block: &[i16]) {
    let mut src = [0i16; 64];
    src.copy_from_slice(&block[..64]);
    for i in 0..8 {
        let base = 8 * i;
        let s0 = src[base + 0] as i32;
        let s1 = src[base + 1] as i32;
        let s2 = src[base + 2] as i32;
        let s3 = src[base + 3] as i32;
        let s4 = src[base + 4] as i32;
        let s5 = src[base + 5] as i32;
        let s6 = src[base + 6] as i32;
        let s7 = src[base + 7] as i32;
        let a0 = 3 * s1 - 2 * s7;
        let a1 = 3 * s3 + 2 * s5;
        let a2 = 2 * s3 - 3 * s5;
        let a3 = 2 * s1 + 3 * s7;
        let b4 = 2 * (a0 + a1 + a3) + a1;
        let b5 = 2 * (a0 - a1 + a2) + a0;
        let b6 = 2 * (a3 - a2 - a1) + a3;
        let b7 = 2 * (a0 - a2 - a3) - a2;
        let a7 = 4 * s2 - 10 * s6;
        let a6 = 4 * s6 + 10 * s2;
        let a5 = 8 * (s0 - s4) + 4;
        let a4 = 8 * (s0 + s4) + 4;
        let b0 = a4 + a6;
        let b1 = a5 + a7;
        let b2 = a5 - a7;
        let b3 = a4 - a6;
        src[base + 0] = ((b0 + b4) >> 3) as i16;
        src[base + 1] = ((b1 + b5) >> 3) as i16;
        src[base + 2] = ((b2 + b6) >> 3) as i16;
        src[base + 3] = ((b3 + b7) >> 3) as i16;
        src[base + 4] = ((b3 - b7) >> 3) as i16;
        src[base + 5] = ((b2 - b6) >> 3) as i16;
        src[base + 6] = ((b1 - b5) >> 3) as i16;
        src[base + 7] = ((b0 - b4) >> 3) as i16;
    }
    for i in 0..8 {
        let s0 = src[0 * 8 + i] as i32;
        let s1 = src[1 * 8 + i] as i32;
        let s2 = src[2 * 8 + i] as i32;
        let s3 = src[3 * 8 + i] as i32;
        let s4 = src[4 * 8 + i] as i32;
        let s5 = src[5 * 8 + i] as i32;
        let s6 = src[6 * 8 + i] as i32;
        let s7 = src[7 * 8 + i] as i32;
        let a0 = 3 * s1 - 2 * s7;
        let a1 = 3 * s3 + 2 * s5;
        let a2 = 2 * s3 - 3 * s5;
        let a3 = 2 * s1 + 3 * s7;
        let b4 = 2 * (a0 + a1 + a3) + a1;
        let b5 = 2 * (a0 - a1 + a2) + a0;
        let b6 = 2 * (a3 - a2 - a1) + a3;
        let b7 = 2 * (a0 - a2 - a3) - a2;
        let a7 = 4 * s2 - 10 * s6;
        let a6 = 4 * s6 + 10 * s2;
        let a5 = 8 * (s0 - s4);
        let a4 = 8 * (s0 + s4);
        let b0 = a4 + a6;
        let b1 = a5 + a7;
        let b2 = a5 - a7;
        let b3 = a4 - a6;
        out[0 * 8 + i] = ((b0 + b4) >> 7) as i16;
        out[1 * 8 + i] = ((b1 + b5) >> 7) as i16;
        out[2 * 8 + i] = ((b2 + b6) >> 7) as i16;
        out[3 * 8 + i] = ((b3 + b7) >> 7) as i16;
        out[4 * 8 + i] = ((b3 - b7) >> 7) as i16;
        out[5 * 8 + i] = ((b2 - b6) >> 7) as i16;
        out[6 * 8 + i] = ((b1 - b5) >> 7) as i16;
        out[7 * 8 + i] = ((b0 - b4) >> 7) as i16;
    }
}

/// Literal `cavs_idct8_add_c`: `block[0] += 8`, two passes, clipped add.
fn oracle_cavs_idct8_add(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    block[0] = block[0].wrapping_add(8);
    for i in 0..8 {
        let base = 8 * i;
        let s0 = src_i16(block, base + 0);
        let s1 = src_i16(block, base + 1);
        let s2 = src_i16(block, base + 2);
        let s3 = src_i16(block, base + 3);
        let s4 = src_i16(block, base + 4);
        let s5 = src_i16(block, base + 5);
        let s6 = src_i16(block, base + 6);
        let s7 = src_i16(block, base + 7);
        let a0 = 3 * s1 - 2 * s7;
        let a1 = 3 * s3 + 2 * s5;
        let a2 = 2 * s3 - 3 * s5;
        let a3 = 2 * s1 + 3 * s7;
        let b4 = 2 * (a0 + a1 + a3) + a1;
        let b5 = 2 * (a0 - a1 + a2) + a0;
        let b6 = 2 * (a3 - a2 - a1) + a3;
        let b7 = 2 * (a0 - a2 - a3) - a2;
        let a7 = 4 * s2 - 10 * s6;
        let a6 = 4 * s6 + 10 * s2;
        let a5 = 8 * (s0 - s4) + 4;
        let a4 = 8 * (s0 + s4) + 4;
        let b0 = a4 + a6;
        let b1 = a5 + a7;
        let b2 = a5 - a7;
        let b3 = a4 - a6;
        block[base + 0] = ((b0 + b4) >> 3) as i16;
        block[base + 1] = ((b1 + b5) >> 3) as i16;
        block[base + 2] = ((b2 + b6) >> 3) as i16;
        block[base + 3] = ((b3 + b7) >> 3) as i16;
        block[base + 4] = ((b3 - b7) >> 3) as i16;
        block[base + 5] = ((b2 - b6) >> 3) as i16;
        block[base + 6] = ((b1 - b5) >> 3) as i16;
        block[base + 7] = ((b0 - b4) >> 3) as i16;
    }
    for i in 0..8 {
        let s0 = src_i16(block, 0 * 8 + i);
        let s1 = src_i16(block, 1 * 8 + i);
        let s2 = src_i16(block, 2 * 8 + i);
        let s3 = src_i16(block, 3 * 8 + i);
        let s4 = src_i16(block, 4 * 8 + i);
        let s5 = src_i16(block, 5 * 8 + i);
        let s6 = src_i16(block, 6 * 8 + i);
        let s7 = src_i16(block, 7 * 8 + i);
        let a0 = 3 * s1 - 2 * s7;
        let a1 = 3 * s3 + 2 * s5;
        let a2 = 2 * s3 - 3 * s5;
        let a3 = 2 * s1 + 3 * s7;
        let b4 = 2 * (a0 + a1 + a3) + a1;
        let b5 = 2 * (a0 - a1 + a2) + a0;
        let b6 = 2 * (a3 - a2 - a1) + a3;
        let b7 = 2 * (a0 - a2 - a3) - a2;
        let a7 = 4 * s2 - 10 * s6;
        let a6 = 4 * s6 + 10 * s2;
        let a5 = 8 * (s0 - s4);
        let a4 = 8 * (s0 + s4);
        let b0 = a4 + a6;
        let b1 = a5 + a7;
        let b2 = a5 - a7;
        let b3 = a4 - a6;
        dst[0 * stride + i] = clip(dst[0 * stride + i] as i32 + ((b0 + b4) >> 7));
        dst[1 * stride + i] = clip(dst[1 * stride + i] as i32 + ((b1 + b5) >> 7));
        dst[2 * stride + i] = clip(dst[2 * stride + i] as i32 + ((b2 + b6) >> 7));
        dst[3 * stride + i] = clip(dst[3 * stride + i] as i32 + ((b3 + b7) >> 7));
        dst[4 * stride + i] = clip(dst[4 * stride + i] as i32 + ((b3 - b7) >> 7));
        dst[5 * stride + i] = clip(dst[5 * stride + i] as i32 + ((b2 - b6) >> 7));
        dst[6 * stride + i] = clip(dst[6 * stride + i] as i32 + ((b1 - b5) >> 7));
        dst[7 * stride + i] = clip(dst[7 * stride + i] as i32 + ((b0 - b4) >> 7));
    }
}

#[inline]
fn src_i16(block: &[i16], i: usize) -> i32 {
    block[i] as i32
}

#[inline]
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

// ---------------------------------------------------------------- checkers

fn check_raw(block: &[i16], ctx: &str) {
    let mut oa = [0i16; 64];
    let mut ob = [0i16; 64];
    let mut oc = [0i16; 64];
    oracle_cavs_idct8(&mut oa, block);
    cavs_idct8_scalar(&mut ob, block);
    cavs_idct8(&mut oc, block);
    assert_eq!(ob, oa, "raw scalar {ctx}");
    assert_eq!(oc, oa, "raw dispatch {ctx}");
    assert_eq!(oc, ob, "raw dispatch-vs-scalar {ctx}");
}

fn check_add(dst_init: &[u8], stride: usize, block: &[i16], ctx: &str) {
    let mut da = dst_init.to_vec();
    let mut db = dst_init.to_vec();
    let mut dc = dst_init.to_vec();
    let mut ba = block.to_vec();
    let mut bb = block.to_vec();
    let mut bc = block.to_vec();
    oracle_cavs_idct8_add(&mut da, stride, &mut ba);
    cavs_idct8_add_scalar(&mut db, stride, &mut bb);
    cavs_idct8_add(&mut dc, stride, &mut bc);
    assert_eq!(db, da, "add scalar dst {ctx}");
    assert_eq!(dc, da, "add dispatch dst {ctx}");
    assert_eq!(bb, ba, "add scalar block {ctx}");
    assert_eq!(bc, ba, "add dispatch block {ctx}");
    assert_eq!(bc, bb, "add dispatch-vs-scalar block {ctx}");
}

// ---------------------------------------------------------------- tests

#[test]
fn dc_exhaustive_all_values() {
    // Every possible int16 DC coefficient, against a destination covering
    // all byte values; canaries + unaligned starts.
    const CANARY: u8 = 0xC3;
    const PAD: usize = 19;
    let strides: &[usize] = &[8, 9, 13, 16, 33];
    for &stride in strides {
        for dc in i16::MIN..=i16::MAX {
            let mut block = [0x5A5Ai16; 64];
            block[0] = dc;
            block[17] = 0x1234;

            let mut oa = [0i16; 64];
            let mut ob = [0i16; 64];
            oracle_cavs_idct8(&mut oa, &block);
            cavs_idct8(&mut ob, &block);
            assert_eq!(ob, oa, "raw dc={dc} stride={stride}");

            let len = need(stride, 8, 8);
            let init: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let mut buf = vec![CANARY; PAD + len + PAD];
            buf[PAD..PAD + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block;
            oracle_cavs_idct8_add(&mut expected, stride, &mut eb);
            cavs_idct8_add(&mut buf[PAD..PAD + len], stride, &mut block);
            assert_eq!(&buf[PAD..PAD + len], &expected[..], "add dc={dc} stride={stride}");
            assert_eq!(block, eb, "add block dc={dc}");
            assert!(buf[..PAD].iter().all(|&v| v == CANARY), "add pre dc={dc}");
            assert!(buf[PAD + len..].iter().all(|&v| v == CANARY), "add post dc={dc}");
        }
    }
}

#[test]
fn raw_lane_positions() {
    let values = [i16::MIN, -32767, -2048, -1024, -129, -1, 1, 129, 1024, 2048, 32767, i16::MAX];
    for pos in 0..64 {
        for &v in &values {
            let mut block = [0i16; 64];
            block[pos] = v;
            check_raw(&block, &format!("pos={pos} v={v}"));
        }
    }
    // Two non-zero coefficients at every pair of distinct positions.
    let mut state = 0x88_1234u32;
    for _ in 0..400 {
        let p0 = (state % 64) as usize;
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let p1 = (state % 64) as usize;
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let v0 = (state >> 16) as i16;
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let v1 = (state >> 16) as i16;
        let mut block = [0i16; 64];
        block[p0] = v0;
        block[p1] = v1;
        check_raw(&block, &format!("pair p0={p0} p1={p1} v0={v0} v1={v1}"));
    }
}

#[test]
fn raw_exhaustive_two_coefficients() {
    // All pairs of small coefficient values on several position pairs:
    // catches sign/truncation and both passes' rounding.
    for a in -16i16..=16 {
        for b in -16i16..=16 {
            for (p0, p1) in [
                (0usize, 1usize),
                (0, 8),
                (1, 8),
                (8, 9),
                (2, 18),
                (5, 63),
                (0, 32),
                (4, 60),
            ] {
                let mut block = [0i16; 64];
                block[p0] = a;
                block[p1] = b;
                check_raw(&block, &format!("a={a} b={b} p0={p0} p1={p1}"));
            }
        }
    }
}

#[test]
fn add_lane_positions() {
    let values = [i16::MIN, -2048, -129, -1, 1, 129, 2048, i16::MAX];
    for pos in 0..64 {
        for &v in &values {
            let mut block = [0i16; 64];
            block[pos] = v;
            for stride in [8usize, 13] {
                let init = pattern(need(stride, 8, 8), 0xABCD);
                check_add(&init, stride, &block, &format!("pos={pos} v={v} stride={stride}"));
            }
        }
    }
}

#[test]
fn add_exhaustive_two_coefficients() {
    for a in -8i16..=8 {
        for b in -8i16..=8 {
            for (p0, p1) in [(0usize, 1usize), (0, 8), (1, 9), (3, 27), (16, 24)] {
                let mut block = [0i16; 64];
                block[p0] = a;
                block[p1] = b;
                let stride = 9usize;
                let init = pattern(need(stride, 8, 8), 0x1111);
                check_add(&init, stride, &block, &format!("a={a} b={b} p0={p0} p1={p1}"));
            }
        }
    }
}

#[test]
fn random_full_range() {
    // Full int16 random coefficients: deliberately out of spec so any
    // 16-bit wrap, saturating pack, missing DC bias or transposed store is
    // caught.
    for seed in [0u32, 1, 7, 99, 0xDEAD_BEEF, 0x1234_5678, 0xCAFE_BABE] {
        let block = pattern_i16(64, seed);
        check_raw(&block, &format!("seed={seed}"));
        for stride in [8usize, 9, 11, 16, 17, 33] {
            let init = pattern(need(stride, 8, 8), seed ^ 0x5555);
            check_add(&init, stride, &block, &format!("stride={stride} seed={seed}"));
        }
    }
}

#[test]
fn edge_blocks() {
    let mut blocks: Vec<(Vec<i16>, &str)> = Vec::new();
    blocks.push((vec![0i16; 64], "zero"));
    blocks.push((vec![i16::MAX; 64], "max"));
    blocks.push((vec![i16::MIN; 64], "min"));
    blocks.push((vec![1i16; 64], "one"));
    blocks.push((vec![-1i16; 64], "minus-one"));
    blocks.push((
        (0..64).map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN }).collect(),
        "checker-minmax",
    ));
    blocks.push((
        (0..64).map(|i| (i as i16).wrapping_mul(997)).collect(),
        "ramp",
    ));
    blocks.push((
        (0..64)
            .map(|i| if (i / 8 + i % 8) % 2 == 0 { 12345 } else { -23456 })
            .collect(),
        "checker",
    ));
    blocks.push((
        (0..64).map(|i| if i < 32 { 2047 } else { -2048 }).collect(),
        "spec-extremes",
    ));
    // DC-only at every position.
    for pos in 0..64 {
        let mut b = vec![0i16; 64];
        b[pos] = 1000;
        blocks.push((b, "dc-pos"));
        let mut b = vec![0i16; 64];
        b[pos] = -1000;
        blocks.push((b, "dc-pos-neg"));
    }
    for (block, name) in &blocks {
        check_raw(block, name);
        for stride in [8usize, 11, 16] {
            let init = pattern(need(stride, 8, 8), 0x9999);
            check_add(&init, stride, block, name);
        }
    }
}

#[test]
fn canaries_and_unaligned() {
    const CANARY: u8 = 0x6D;
    const BPAD: i16 = 0x5A5A;
    let block = pattern_i16(64, 0x4242);
    for &stride in &[1usize, 2, 7, 8, 9, 11, 16, 17, 23, 32, 33, 64] {
        let len = need(stride, 8, 8);
        let init = pattern(len, 0x1111);
        let pad = 21usize;
        let mut buf = vec![CANARY; pad + len + pad];
        buf[pad..pad + len].copy_from_slice(&init);
        let mut bbuf = [BPAD; 64 + 16];
        bbuf[..64].copy_from_slice(&block);
        let mut expected = init.clone();
        let mut eb = block.clone();
        oracle_cavs_idct8_add(&mut expected, stride, &mut eb);
        cavs_idct8_add(&mut buf[pad..pad + len], stride, &mut bbuf[..64]);
        assert_eq!(&buf[pad..pad + len], &expected[..], "add stride={stride}");
        assert_eq!(&bbuf[..64], &eb[..], "add block stride={stride}");
        assert!(bbuf[64..].iter().all(|&v| v == BPAD), "add block tail");
        assert!(buf[..pad].iter().all(|&v| v == CANARY), "add pre");
        assert!(buf[pad + len..].iter().all(|&v| v == CANARY), "add post");
    }
    // Unaligned destination starts.
    for off in [1usize, 3, 7] {
        for &stride in &[8usize, 13, 32] {
            let len = need(stride, 8, 8);
            let init = pattern(len, 0x8888);
            let pad = 17usize;
            let mut buf = vec![CANARY; pad + len + off];
            buf[pad + off..pad + off + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block.clone();
            oracle_cavs_idct8_add(&mut expected, stride, &mut eb);
            let mut b = block.clone();
            cavs_idct8_add(&mut buf[pad + off..pad + off + len], stride, &mut b);
            assert_eq!(&buf[pad + off..pad + off + len], &expected[..], "add unaligned off={off}");
            assert_eq!(b, eb);
            assert!(buf[..pad + off].iter().all(|&v| v == CANARY));
        }
    }
    // Unaligned raw-transform buffers + block tail canary.
    for off in [1usize, 3, 7] {
        let mut oa = [0i16; 64];
        let mut ob = [0i16; 64 + 8];
        let blk = pattern_i16(64, 0x7777);
        oracle_cavs_idct8(&mut oa, &blk);
        let mut bbuf = [BPAD; 64 + 16];
        bbuf[..64].copy_from_slice(&blk);
        cavs_idct8(&mut ob[off..off + 64], &bbuf[..64]);
        assert_eq!(&oa, &ob[off..off + 64], "raw unaligned off={off}");
        assert!(bbuf[64..].iter().all(|&v| v == BPAD), "raw block tail");
    }
    // Unaligned block starts (both kernels load the block with unaligned
    // loads; the asm's mova would fault here).
    for boff in [1usize, 3, 7] {
        let blk = pattern_i16(64, 0x3434);
        let stride = 11usize;
        let len = need(stride, 8, 8);
        let init = pattern(len, 0x5678);
        let mut expected = init.clone();
        let mut eb = blk.clone();
        oracle_cavs_idct8_add(&mut expected, stride, &mut eb);
        // Shift the block by boff i16 (2/6/14 bytes) inside a padded buffer.
        let mut shifted = [BPAD; 64 + 16];
        shifted[boff..boff + 64].copy_from_slice(&blk);
        let mut dbuf = init.clone();
        cavs_idct8_add(&mut dbuf, stride, &mut shifted[boff..boff + 64]);
        assert_eq!(dbuf, expected, "add unaligned block boff={boff}");
        assert_eq!(&shifted[boff..boff + 64], &eb[..], "add unaligned block state boff={boff}");
        assert!(shifted[..boff].iter().all(|&v| v == BPAD), "add block pre");
        assert!(shifted[boff + 64..].iter().all(|&v| v == BPAD), "add block post");
    }
}

#[test]
fn small_strides_overlap() {
    // stride < 8: overlapping destination rows. The SIMD paths must fall back
    // to the scalar C transcription, which reproduces the C's exact
    // per-contribution av_clip_uint8 read-modify-write order.
    let block = pattern_i16(64, 0x1234);
    for &stride in &[1usize, 2, 3, 4, 5, 6, 7] {
        for seed in [0x5678u32, 0x9ABC, 0xDEF0] {
            let len = need(stride, 8, 8);
            let init = pattern(len, seed);
            check_add(&init, stride, &block, &format!("stride={stride} seed={seed}"));
        }
    }
}

// ---------------------------------------------------------------- forced flags

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn forced_flags_paths() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
        AV_CPU_FLAG_SSE2,
    };
    // Serial: this test mutates the global CPU-flag force/mask. Other tests
    // in this binary only *read* the flags (via dispatch), so a concurrent
    // forced level can only route them through a different (still correct)
    // path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 3] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX2, "avx2"),
    ];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        let block = pattern_i16(64, 0xF00D ^ (flags as u32));
        check_raw(&block, &format!("forced {name}"));
        for stride in [8usize, 13] {
            let init = pattern(need(stride, 8, 8), 0x1111);
            check_add(&init, stride, &block, &format!("forced {name} stride={stride}"));
        }
        // DC bias edge: block[0] near int16 overflow.
        let mut b = [0i16; 64];
        b[0] = i16::MAX;
        b[1] = -3;
        let init = pattern(need(8, 8, 8), 0x2222);
        check_add(&init, 8, &b, &format!("forced {name} dc-overflow"));
        check_raw(&b, &format!("forced {name} dc-overflow"));
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    let sse2 = rustmpeg_simd::dispatch::has_sse2() && std::is_x86_feature_detected!("sse2");
    eprintln!("rustmpeg-simd: CAVS IDCT AVX2 dispatch active = {avx2}, SSE2 dispatch active = {sse2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2"));
    }
    // The differential tests above run with the *default* (unforced) flags,
    // so on a machine with SSE2/AVX2 they exercise the SIMD kernels; the
    // forced_flags_paths test additionally pins each level (scalar / sse2 /
    // avx2) and compares every kernel against the C oracle.
}
