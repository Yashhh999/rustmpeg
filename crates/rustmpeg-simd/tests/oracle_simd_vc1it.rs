//! Differential oracle tests for `rustmpeg_simd::vc1dsp_inv_trans`.
//!
//! Kernels ported from `libavcodec/x86/vc1dsp_inv_trans.asm` (FFmpeg
//! release/9.1); C reference `libavcodec/vc1dsp.c`, registration
//! `libavcodec/x86/vc1dsp_init.c`:
//!
//! - `vc1_inv_trans_8x8_dc` / `_4x8_dc` / `_8x4_dc` / `_4x4_dc`
//!   ← `ff_vc1_inv_trans_*_dc_sse2`; C `vc1_inv_trans_*_dc_c`.
//! - `vc1_inv_trans_8x8` ← `ff_vc1_inv_trans_8x8_sse2` /
//!   `ff_vc1_inv_trans_8x8_avx2`; C `vc1_inv_trans_8x8_c` (in place).
//! - `vc1_inv_trans_4x8` / `_8x4` / `_4x4` ← `ff_vc1_inv_trans_*_sse2`;
//!   C `vc1_inv_trans_*_c` (add to `dest`, first-pass intermediate written
//!   back to `block`).
//!
//! Every dispatched entry point is compared for exact equality with its
//! scalar reference *and* with an independent oracle written directly from
//! the C function in this file, over exhaustive / lane-position / random /
//! edge vectors, with canary bytes around every buffer and unaligned
//! starts.  The full-range random and extreme blocks deliberately exercise
//! out-of-spec coefficients: the asm's `packssdw` saturates where the C
//! truncates into `int16_t`, so any saturating-pack regression is caught.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    // The oracles are literal transcriptions of libavcodec/vc1dsp.c, which
    // writes `dst[0 * stride + i]`, `block[8 * 0 + i]`, `base + 0`, ...
    clippy::identity_op,
    clippy::erasing_op
)]

use rustmpeg_simd::vc1dsp_inv_trans::{
    vc1_inv_trans_4x4, vc1_inv_trans_4x4_dc, vc1_inv_trans_4x4_dc_scalar, vc1_inv_trans_4x4_scalar,
    vc1_inv_trans_4x8, vc1_inv_trans_4x8_dc, vc1_inv_trans_4x8_dc_scalar, vc1_inv_trans_4x8_scalar,
    vc1_inv_trans_8x4, vc1_inv_trans_8x4_dc, vc1_inv_trans_8x4_dc_scalar, vc1_inv_trans_8x4_scalar,
    vc1_inv_trans_8x8, vc1_inv_trans_8x8_dc, vc1_inv_trans_8x8_dc_scalar, vc1_inv_trans_8x8_scalar,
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
// Literal transcriptions of libavcodec/vc1dsp.c. No code is shared with the
// module under test.

fn oracle_8x8_dc(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    let mut dc = block[0] as i32;
    dc = (3 * dc + 1) >> 1;
    dc = (3 * dc + 16) >> 5;
    for i in 0..8 {
        for x in 0..8 {
            dst[i * stride + x] = (dst[i * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

fn oracle_4x8_dc(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    let mut dc = block[0] as i32;
    dc = (17 * dc + 4) >> 3;
    dc = (12 * dc + 64) >> 7;
    for i in 0..8 {
        for x in 0..4 {
            dst[i * stride + x] = (dst[i * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

fn oracle_8x4_dc(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    let mut dc = block[0] as i32;
    dc = (3 * dc + 1) >> 1;
    dc = (17 * dc + 64) >> 7;
    for i in 0..4 {
        for x in 0..8 {
            dst[i * stride + x] = (dst[i * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

fn oracle_4x4_dc(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    let mut dc = block[0] as i32;
    dc = (17 * dc + 4) >> 3;
    dc = (17 * dc + 64) >> 7;
    for i in 0..4 {
        for x in 0..4 {
            dst[i * stride + x] = (dst[i * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

fn oracle_8x8(block: &mut [i16]) {
    let mut temp = [0i16; 64];
    for i in 0..8 {
        let s0 = block[i] as i32;
        let s8 = block[8 + i] as i32;
        let s16 = block[16 + i] as i32;
        let s24 = block[24 + i] as i32;
        let s32 = block[32 + i] as i32;
        let s40 = block[40 + i] as i32;
        let s48 = block[48 + i] as i32;
        let s56 = block[56 + i] as i32;
        let mut t1 = 12 * (s0 + s32) + 4;
        let mut t2 = 12 * (s0 - s32) + 4;
        let mut t3 = 16 * s16 + 6 * s48;
        let mut t4 = 6 * s16 - 16 * s48;
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        t1 = 16 * s8 + 15 * s24 + 9 * s40 + 4 * s56;
        t2 = 15 * s8 - 4 * s24 - 16 * s40 - 9 * s56;
        t3 = 9 * s8 - 16 * s24 + 4 * s40 + 15 * s56;
        t4 = 4 * s8 - 9 * s24 + 15 * s40 - 16 * s56;
        temp[8 * i + 0] = ((t5 + t1) >> 3) as i16;
        temp[8 * i + 1] = ((t6 + t2) >> 3) as i16;
        temp[8 * i + 2] = ((t7 + t3) >> 3) as i16;
        temp[8 * i + 3] = ((t8 + t4) >> 3) as i16;
        temp[8 * i + 4] = ((t8 - t4) >> 3) as i16;
        temp[8 * i + 5] = ((t7 - t3) >> 3) as i16;
        temp[8 * i + 6] = ((t6 - t2) >> 3) as i16;
        temp[8 * i + 7] = ((t5 - t1) >> 3) as i16;
    }
    for i in 0..8 {
        let s0 = temp[i] as i32;
        let s8 = temp[8 + i] as i32;
        let s16 = temp[16 + i] as i32;
        let s24 = temp[24 + i] as i32;
        let s32 = temp[32 + i] as i32;
        let s40 = temp[40 + i] as i32;
        let s48 = temp[48 + i] as i32;
        let s56 = temp[56 + i] as i32;
        let mut t1 = 12 * (s0 + s32) + 64;
        let mut t2 = 12 * (s0 - s32) + 64;
        let mut t3 = 16 * s16 + 6 * s48;
        let mut t4 = 6 * s16 - 16 * s48;
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        t1 = 16 * s8 + 15 * s24 + 9 * s40 + 4 * s56;
        t2 = 15 * s8 - 4 * s24 - 16 * s40 - 9 * s56;
        t3 = 9 * s8 - 16 * s24 + 4 * s40 + 15 * s56;
        t4 = 4 * s8 - 9 * s24 + 15 * s40 - 16 * s56;
        block[8 * 0 + i] = ((t5 + t1) >> 7) as i16;
        block[8 * 1 + i] = ((t6 + t2) >> 7) as i16;
        block[8 * 2 + i] = ((t7 + t3) >> 7) as i16;
        block[8 * 3 + i] = ((t8 + t4) >> 7) as i16;
        block[8 * 4 + i] = ((t8 - t4 + 1) >> 7) as i16;
        block[8 * 5 + i] = ((t7 - t3 + 1) >> 7) as i16;
        block[8 * 6 + i] = ((t6 - t2 + 1) >> 7) as i16;
        block[8 * 7 + i] = ((t5 - t1 + 1) >> 7) as i16;
    }
}

fn oracle_4x4(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    for i in 0..4 {
        let base = 8 * i;
        let s0 = block[base] as i32;
        let s1 = block[base + 1] as i32;
        let s2 = block[base + 2] as i32;
        let s3 = block[base + 3] as i32;
        let t1 = 17 * (s0 + s2) + 4;
        let t2 = 17 * (s0 - s2) + 4;
        let t3 = 22 * s1 + 10 * s3;
        let t4 = 22 * s3 - 10 * s1;
        block[base + 0] = ((t1 + t3) >> 3) as i16;
        block[base + 1] = ((t2 - t4) >> 3) as i16;
        block[base + 2] = ((t2 + t4) >> 3) as i16;
        block[base + 3] = ((t1 - t3) >> 3) as i16;
    }
    for i in 0..4 {
        let s0 = block[i] as i32;
        let s8 = block[8 + i] as i32;
        let s16 = block[16 + i] as i32;
        let s24 = block[24 + i] as i32;
        let t1 = 17 * (s0 + s16) + 64;
        let t2 = 17 * (s0 - s16) + 64;
        let t3 = 22 * s8 + 10 * s24;
        let t4 = 22 * s24 - 10 * s8;
        dst[0 * stride + i] = (dst[0 * stride + i] as i32 + ((t1 + t3) >> 7)).clamp(0, 255) as u8;
        dst[1 * stride + i] = (dst[1 * stride + i] as i32 + ((t2 - t4) >> 7)).clamp(0, 255) as u8;
        dst[2 * stride + i] = (dst[2 * stride + i] as i32 + ((t2 + t4) >> 7)).clamp(0, 255) as u8;
        dst[3 * stride + i] = (dst[3 * stride + i] as i32 + ((t1 - t3) >> 7)).clamp(0, 255) as u8;
    }
}

fn oracle_4x8(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    for i in 0..8 {
        let base = 8 * i;
        let s0 = block[base] as i32;
        let s1 = block[base + 1] as i32;
        let s2 = block[base + 2] as i32;
        let s3 = block[base + 3] as i32;
        let t1 = 17 * (s0 + s2) + 4;
        let t2 = 17 * (s0 - s2) + 4;
        let t3 = 22 * s1 + 10 * s3;
        let t4 = 22 * s3 - 10 * s1;
        block[base + 0] = ((t1 + t3) >> 3) as i16;
        block[base + 1] = ((t2 - t4) >> 3) as i16;
        block[base + 2] = ((t2 + t4) >> 3) as i16;
        block[base + 3] = ((t1 - t3) >> 3) as i16;
    }
    for i in 0..4 {
        let s0 = block[i] as i32;
        let s8 = block[8 + i] as i32;
        let s16 = block[16 + i] as i32;
        let s24 = block[24 + i] as i32;
        let s32 = block[32 + i] as i32;
        let s40 = block[40 + i] as i32;
        let s48 = block[48 + i] as i32;
        let s56 = block[56 + i] as i32;
        let mut t1 = 12 * (s0 + s32) + 64;
        let mut t2 = 12 * (s0 - s32) + 64;
        let mut t3 = 16 * s16 + 6 * s48;
        let mut t4 = 6 * s16 - 16 * s48;
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        t1 = 16 * s8 + 15 * s24 + 9 * s40 + 4 * s56;
        t2 = 15 * s8 - 4 * s24 - 16 * s40 - 9 * s56;
        t3 = 9 * s8 - 16 * s24 + 4 * s40 + 15 * s56;
        t4 = 4 * s8 - 9 * s24 + 15 * s40 - 16 * s56;
        dst[0 * stride + i] = (dst[0 * stride + i] as i32 + ((t5 + t1) >> 7)).clamp(0, 255) as u8;
        dst[1 * stride + i] = (dst[1 * stride + i] as i32 + ((t6 + t2) >> 7)).clamp(0, 255) as u8;
        dst[2 * stride + i] = (dst[2 * stride + i] as i32 + ((t7 + t3) >> 7)).clamp(0, 255) as u8;
        dst[3 * stride + i] = (dst[3 * stride + i] as i32 + ((t8 + t4) >> 7)).clamp(0, 255) as u8;
        dst[4 * stride + i] =
            (dst[4 * stride + i] as i32 + ((t8 - t4 + 1) >> 7)).clamp(0, 255) as u8;
        dst[5 * stride + i] =
            (dst[5 * stride + i] as i32 + ((t7 - t3 + 1) >> 7)).clamp(0, 255) as u8;
        dst[6 * stride + i] =
            (dst[6 * stride + i] as i32 + ((t6 - t2 + 1) >> 7)).clamp(0, 255) as u8;
        dst[7 * stride + i] =
            (dst[7 * stride + i] as i32 + ((t5 - t1 + 1) >> 7)).clamp(0, 255) as u8;
    }
}

fn oracle_8x4(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    for i in 0..4 {
        let base = 8 * i;
        let s0 = block[base] as i32;
        let s1 = block[base + 1] as i32;
        let s2 = block[base + 2] as i32;
        let s3 = block[base + 3] as i32;
        let s4 = block[base + 4] as i32;
        let s5 = block[base + 5] as i32;
        let s6 = block[base + 6] as i32;
        let s7 = block[base + 7] as i32;
        let mut t1 = 12 * (s0 + s4) + 4;
        let mut t2 = 12 * (s0 - s4) + 4;
        let mut t3 = 16 * s2 + 6 * s6;
        let mut t4 = 6 * s2 - 16 * s6;
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        t1 = 16 * s1 + 15 * s3 + 9 * s5 + 4 * s7;
        t2 = 15 * s1 - 4 * s3 - 16 * s5 - 9 * s7;
        t3 = 9 * s1 - 16 * s3 + 4 * s5 + 15 * s7;
        t4 = 4 * s1 - 9 * s3 + 15 * s5 - 16 * s7;
        block[base + 0] = ((t5 + t1) >> 3) as i16;
        block[base + 1] = ((t6 + t2) >> 3) as i16;
        block[base + 2] = ((t7 + t3) >> 3) as i16;
        block[base + 3] = ((t8 + t4) >> 3) as i16;
        block[base + 4] = ((t8 - t4) >> 3) as i16;
        block[base + 5] = ((t7 - t3) >> 3) as i16;
        block[base + 6] = ((t6 - t2) >> 3) as i16;
        block[base + 7] = ((t5 - t1) >> 3) as i16;
    }
    for i in 0..8 {
        let s0 = block[i] as i32;
        let s8 = block[8 + i] as i32;
        let s16 = block[16 + i] as i32;
        let s24 = block[24 + i] as i32;
        let t1 = 17 * (s0 + s16) + 64;
        let t2 = 17 * (s0 - s16) + 64;
        let t3 = 22 * s8 + 10 * s24;
        let t4 = 22 * s24 - 10 * s8;
        dst[0 * stride + i] = (dst[0 * stride + i] as i32 + ((t1 + t3) >> 7)).clamp(0, 255) as u8;
        dst[1 * stride + i] = (dst[1 * stride + i] as i32 + ((t2 - t4) >> 7)).clamp(0, 255) as u8;
        dst[2 * stride + i] = (dst[2 * stride + i] as i32 + ((t2 + t4) >> 7)).clamp(0, 255) as u8;
        dst[3 * stride + i] = (dst[3 * stride + i] as i32 + ((t1 - t3) >> 7)).clamp(0, 255) as u8;
    }
}

// ---------------------------------------------------------------- checkers

fn check_8x8(block: &[i16], ctx: &str) {
    let mut ba = block.to_vec();
    let mut bb = block.to_vec();
    let mut bc = block.to_vec();
    oracle_8x8(&mut ba);
    vc1_inv_trans_8x8_scalar(&mut bb);
    vc1_inv_trans_8x8(&mut bc);
    assert_eq!(bb, ba, "8x8 scalar {ctx}");
    assert_eq!(bc, ba, "8x8 dispatch {ctx}");
    assert_eq!(bc, bb, "8x8 dispatch-vs-scalar {ctx}");
}

fn check_4x4(dst_init: &[u8], stride: usize, block: &[i16], ctx: &str) {
    let mut da = dst_init.to_vec();
    let mut db = dst_init.to_vec();
    let mut dc = dst_init.to_vec();
    let mut ba = block.to_vec();
    let mut bb = block.to_vec();
    let mut bc = block.to_vec();
    oracle_4x4(&mut da, stride, &mut ba);
    vc1_inv_trans_4x4_scalar(&mut db, stride, &mut bb);
    vc1_inv_trans_4x4(&mut dc, stride, &mut bc);
    assert_eq!(db, da, "4x4 scalar dst {ctx}");
    assert_eq!(dc, da, "4x4 dispatch dst {ctx}");
    assert_eq!(bb, ba, "4x4 scalar block {ctx}");
    assert_eq!(bc, ba, "4x4 dispatch block {ctx}");
}

fn check_4x8(dst_init: &[u8], stride: usize, block: &[i16], ctx: &str) {
    let mut da = dst_init.to_vec();
    let mut db = dst_init.to_vec();
    let mut dc = dst_init.to_vec();
    let mut ba = block.to_vec();
    let mut bb = block.to_vec();
    let mut bc = block.to_vec();
    oracle_4x8(&mut da, stride, &mut ba);
    vc1_inv_trans_4x8_scalar(&mut db, stride, &mut bb);
    vc1_inv_trans_4x8(&mut dc, stride, &mut bc);
    assert_eq!(db, da, "4x8 scalar dst {ctx}");
    assert_eq!(dc, da, "4x8 dispatch dst {ctx}");
    assert_eq!(bb, ba, "4x8 scalar block {ctx}");
    assert_eq!(bc, ba, "4x8 dispatch block {ctx}");
}

fn check_8x4(dst_init: &[u8], stride: usize, block: &[i16], ctx: &str) {
    let mut da = dst_init.to_vec();
    let mut db = dst_init.to_vec();
    let mut dc = dst_init.to_vec();
    let mut ba = block.to_vec();
    let mut bb = block.to_vec();
    let mut bc = block.to_vec();
    oracle_8x4(&mut da, stride, &mut ba);
    vc1_inv_trans_8x4_scalar(&mut db, stride, &mut bb);
    vc1_inv_trans_8x4(&mut dc, stride, &mut bc);
    assert_eq!(db, da, "8x4 scalar dst {ctx}");
    assert_eq!(dc, da, "8x4 dispatch dst {ctx}");
    assert_eq!(bb, ba, "8x4 scalar block {ctx}");
    assert_eq!(bc, ba, "8x4 dispatch block {ctx}");
}

// ---------------------------------------------------------------- tests

#[test]
fn dc_exhaustive_all_values() {
    // Every possible int16 DC coefficient, for all four DC kernels, against
    // a destination covering all byte values; canaries + unaligned starts.
    const CANARY: u8 = 0xC3;
    const PAD: usize = 19;
    let strides: &[usize] = &[8, 9, 13, 16, 33];
    for &stride in strides {
        for dc in i16::MIN..=i16::MAX {
            let mut block = [0x5A5Ai16; 64];
            block[0] = dc;
            block[17] = 0x1234;

            let len = need(stride, 8, 8);
            let init: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let mut buf = vec![CANARY; PAD + len + PAD];
            buf[PAD..PAD + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block;
            oracle_8x8_dc(&mut expected, stride, &mut eb);
            vc1_inv_trans_8x8_dc(&mut buf[PAD..PAD + len], stride, &mut block);
            assert_eq!(&buf[PAD..PAD + len], &expected[..], "8x8 dc={dc} stride={stride}");
            assert_eq!(block, eb, "8x8 block dc={dc}");
            assert!(buf[..PAD].iter().all(|&v| v == CANARY), "8x8 pre dc={dc}");
            assert!(buf[PAD + len..].iter().all(|&v| v == CANARY), "8x8 post dc={dc}");

            let len = need(stride, 4, 8);
            let init: Vec<u8> = (0..len).map(|i| (i * 53 + 7) as u8).collect();
            let mut buf = vec![CANARY; PAD + len + PAD];
            buf[PAD..PAD + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block;
            oracle_4x8_dc(&mut expected, stride, &mut eb);
            vc1_inv_trans_4x8_dc(&mut buf[PAD..PAD + len], stride, &mut block);
            assert_eq!(&buf[PAD..PAD + len], &expected[..], "4x8 dc={dc} stride={stride}");
            assert_eq!(block, eb, "4x8 block dc={dc}");
            assert!(buf[..PAD].iter().all(|&v| v == CANARY), "4x8 pre dc={dc}");
            assert!(buf[PAD + len..].iter().all(|&v| v == CANARY), "4x8 post dc={dc}");

            let len = need(stride, 8, 4);
            let init: Vec<u8> = (0..len).map(|i| (i * 71 + 3) as u8).collect();
            let mut buf = vec![CANARY; PAD + len + PAD];
            buf[PAD..PAD + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block;
            oracle_8x4_dc(&mut expected, stride, &mut eb);
            vc1_inv_trans_8x4_dc(&mut buf[PAD..PAD + len], stride, &mut block);
            assert_eq!(&buf[PAD..PAD + len], &expected[..], "8x4 dc={dc} stride={stride}");
            assert_eq!(block, eb, "8x4 block dc={dc}");
            assert!(buf[..PAD].iter().all(|&v| v == CANARY), "8x4 pre dc={dc}");
            assert!(buf[PAD + len..].iter().all(|&v| v == CANARY), "8x4 post dc={dc}");

            let len = need(stride, 4, 4);
            let init: Vec<u8> = (0..len).map(|i| (i * 97 + 5) as u8).collect();
            let mut buf = vec![CANARY; PAD + len + PAD];
            buf[PAD..PAD + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block;
            oracle_4x4_dc(&mut expected, stride, &mut eb);
            vc1_inv_trans_4x4_dc(&mut buf[PAD..PAD + len], stride, &mut block);
            assert_eq!(&buf[PAD..PAD + len], &expected[..], "4x4 dc={dc} stride={stride}");
            assert_eq!(block, eb, "4x4 block dc={dc}");
            assert!(buf[..PAD].iter().all(|&v| v == CANARY), "4x4 pre dc={dc}");
            assert!(buf[PAD + len..].iter().all(|&v| v == CANARY), "4x4 post dc={dc}");
        }
    }
    // Unaligned destination starts.
    for &stride in &[12usize, 17] {
        for off in [1usize, 3, 7] {
            for dc in [i16::MIN, -9248, -1, 0, 1, 9248, i16::MAX] {
                let mut block = [0i16; 64];
                block[0] = dc;
                let len = need(stride, 8, 8);
                let init = pattern(len, 0x1234);
                let mut buf = vec![CANARY; PAD + len + off];
                buf[PAD + off..PAD + off + len].copy_from_slice(&init);
                let mut expected = init.clone();
                let mut eb = block;
                oracle_8x8_dc(&mut expected, stride, &mut eb);
                vc1_inv_trans_8x8_dc(&mut buf[PAD + off..PAD + off + len], stride, &mut block);
                assert_eq!(&buf[PAD + off..PAD + off + len], &expected[..], "8x8 unaligned off={off} dc={dc}");
                assert!(buf[..PAD + off].iter().all(|&v| v == CANARY));

                let len = need(stride, 4, 4);
                let init = pattern(len, 0x5678);
                let mut buf = vec![CANARY; PAD + len + off];
                buf[PAD + off..PAD + off + len].copy_from_slice(&init);
                let mut expected = init.clone();
                let mut eb = block;
                oracle_4x4_dc(&mut expected, stride, &mut eb);
                vc1_inv_trans_4x4_dc(&mut buf[PAD + off..PAD + off + len], stride, &mut block);
                assert_eq!(&buf[PAD + off..PAD + off + len], &expected[..], "4x4 unaligned off={off} dc={dc}");
                assert!(buf[..PAD + off].iter().all(|&v| v == CANARY));
            }
        }
    }
}

#[test]
fn dc_scalar_matches_oracle() {
    // The four scalar DC transcriptions are public API: check them directly
    // against the C oracle (the dispatch tests above exercise the SIMD
    // paths).
    let mut block = [0x3A5Ci16; 64];
    block[0] = -700;
    block[17] = 0x1234;
    let stride = 11usize;
    let len = need(stride, 8, 8);
    let init = pattern(len, 0x6161);
    let mut expected = init.clone();
    let mut eb = block;
    oracle_8x8_dc(&mut expected, stride, &mut eb);
    let mut got = init.clone();
    let mut gb = block;
    vc1_inv_trans_8x8_dc_scalar(&mut got, stride, &mut gb);
    assert_eq!(got, expected, "8x8 dc scalar");
    assert_eq!(gb, eb);

    let len = need(stride, 4, 8);
    let init = pattern(len, 0x6262);
    let mut expected = init.clone();
    let mut eb = block;
    oracle_4x8_dc(&mut expected, stride, &mut eb);
    let mut got = init.clone();
    let mut gb = block;
    vc1_inv_trans_4x8_dc_scalar(&mut got, stride, &mut gb);
    assert_eq!(got, expected, "4x8 dc scalar");
    assert_eq!(gb, eb);

    let len = need(stride, 8, 4);
    let init = pattern(len, 0x6363);
    let mut expected = init.clone();
    let mut eb = block;
    oracle_8x4_dc(&mut expected, stride, &mut eb);
    let mut got = init.clone();
    let mut gb = block;
    vc1_inv_trans_8x4_dc_scalar(&mut got, stride, &mut gb);
    assert_eq!(got, expected, "8x4 dc scalar");
    assert_eq!(gb, eb);

    let len = need(stride, 4, 4);
    let init = pattern(len, 0x6464);
    let mut expected = init.clone();
    let mut eb = block;
    oracle_4x4_dc(&mut expected, stride, &mut eb);
    let mut got = init.clone();
    let mut gb = block;
    vc1_inv_trans_4x4_dc_scalar(&mut got, stride, &mut gb);
    assert_eq!(got, expected, "4x4 dc scalar");
    assert_eq!(gb, eb);
}

#[test]
fn full_8x8_lane_positions() {
    let values = [i16::MIN, -32767, -2048, -1024, -129, -1, 1, 129, 1024, 2048, 32767, i16::MAX];
    for pos in 0..64 {
        for &v in &values {
            let mut block = [0i16; 64];
            block[pos] = v;
            check_8x8(&block, &format!("pos={pos} v={v}"));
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
        check_8x8(&block, &format!("pair p0={p0} p1={p1} v0={v0} v1={v1}"));
    }
}

#[test]
fn full_8x8_exhaustive_two_coefficients() {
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
                check_8x8(&block, &format!("a={a} b={b} p0={p0} p1={p1}"));
            }
        }
    }
}

#[test]
fn full_small_lane_positions() {
    let values = [i16::MIN, -2048, -129, -1, 1, 129, 2048, i16::MAX];
    // 4x4 uses block[8r+k] r,k<4; 4x8 uses block[8r+k] r<8,k<4;
    // 8x4 uses block[8r+k] r<4,k<8. Sweep all 64 positions for each (the
    // unused ones must not influence the result).
    for pos in 0..64 {
        for &v in &values {
            let mut block = [0i16; 64];
            block[pos] = v;
            let stride = 13usize;
            let len4 = need(stride, 4, 4);
            let init = pattern(len4, 0xABCD);
            check_4x4(&init, stride, &block, &format!("pos={pos} v={v}"));
            let len8 = need(stride, 4, 8);
            let init = pattern(len8, 0xABCD);
            check_4x8(&init, stride, &block, &format!("pos={pos} v={v}"));
            let len8b = need(stride, 8, 4);
            let init = pattern(len8b, 0xABCD);
            check_8x4(&init, stride, &block, &format!("pos={pos} v={v}"));
        }
    }
}

#[test]
fn full_small_exhaustive_two_coefficients() {
    for a in -8i16..=8 {
        for b in -8i16..=8 {
            for (p0, p1) in [(0usize, 1usize), (0, 8), (1, 9), (3, 27), (16, 24)] {
                let mut block = [0i16; 64];
                block[p0] = a;
                block[p1] = b;
                let stride = 9usize;
                let init = pattern(need(stride, 4, 4), 0x1111);
                check_4x4(&init, stride, &block, &format!("a={a} b={b} p0={p0} p1={p1}"));
                let init = pattern(need(stride, 4, 8), 0x2222);
                check_4x8(&init, stride, &block, &format!("a={a} b={b} p0={p0} p1={p1}"));
                let init = pattern(need(stride, 8, 4), 0x3333);
                check_8x4(&init, stride, &block, &format!("a={a} b={b} p0={p0} p1={p1}"));
            }
        }
    }
}

#[test]
fn full_random_full_range() {
    // Full int16 random coefficients: deliberately out of spec so the
    // saturating-pack vs truncating-store difference is exercised.
    for seed in [0u32, 1, 7, 99, 0xDEAD_BEEF, 0x1234_5678, 0xCAFE_BABE] {
        let block = pattern_i16(64, seed);
        check_8x8(&block, &format!("seed={seed}"));
        for stride in [8usize, 9, 11, 16, 17, 33] {
            let init = pattern(need(stride, 8, 4), seed ^ 0x5555);
            check_8x4(&init, stride, &block, &format!("stride={stride} seed={seed}"));
            let init = pattern(need(stride, 4, 8), seed ^ 0x6666);
            check_4x8(&init, stride, &block, &format!("stride={stride} seed={seed}"));
            let init = pattern(need(stride, 4, 4), seed ^ 0x7777);
            check_4x4(&init, stride, &block, &format!("stride={stride} seed={seed}"));
        }
    }
}

#[test]
fn full_edge_blocks() {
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
        check_8x8(block, name);
        for stride in [8usize, 11, 16] {
            let init = pattern(need(stride, 8, 4), 0x9999);
            check_8x4(&init, stride, block, name);
            let init = pattern(need(stride, 4, 8), 0xAAAA);
            check_4x8(&init, stride, block, name);
            let init = pattern(need(stride, 4, 4), 0xBBBB);
            check_4x4(&init, stride, block, name);
        }
    }
}

#[test]
fn canaries_and_unaligned() {
    const CANARY: u8 = 0x6D;
    const BPAD: i16 = 0x5A5A;
    let block = pattern_i16(64, 0x4242);
    for &stride in &[1usize, 2, 7, 8, 9, 11, 16, 17, 23, 32, 33, 64] {
        // 8x4: 4 rows of 8
        let len = need(stride, 8, 4);
        let init = pattern(len, 0x1111);
        let pad = 21usize;
        let mut buf = vec![CANARY; pad + len + pad];
        buf[pad..pad + len].copy_from_slice(&init);
        let mut bbuf = [BPAD; 64 + 16];
        bbuf[..64].copy_from_slice(&block);
        let mut expected = init.clone();
        let mut eb = block.clone();
        oracle_8x4(&mut expected, stride, &mut eb);
        vc1_inv_trans_8x4(&mut buf[pad..pad + len], stride, &mut bbuf[..64]);
        assert_eq!(&buf[pad..pad + len], &expected[..], "8x4 stride={stride}");
        assert_eq!(&bbuf[..64], &eb[..], "8x4 block stride={stride}");
        assert!(bbuf[64..].iter().all(|&v| v == BPAD), "8x4 block tail");
        assert!(buf[..pad].iter().all(|&v| v == CANARY), "8x4 pre");
        assert!(buf[pad + len..].iter().all(|&v| v == CANARY), "8x4 post");

        // 4x8: 8 rows of 4
        let len = need(stride, 4, 8);
        let init = pattern(len, 0x2222);
        let mut buf = vec![CANARY; pad + len + pad];
        buf[pad..pad + len].copy_from_slice(&init);
        let mut bbuf = [BPAD; 64 + 16];
        bbuf[..64].copy_from_slice(&block);
        let mut expected = init.clone();
        let mut eb = block.clone();
        oracle_4x8(&mut expected, stride, &mut eb);
        vc1_inv_trans_4x8(&mut buf[pad..pad + len], stride, &mut bbuf[..64]);
        assert_eq!(&buf[pad..pad + len], &expected[..], "4x8 stride={stride}");
        assert_eq!(&bbuf[..64], &eb[..], "4x8 block stride={stride}");
        assert!(bbuf[64..].iter().all(|&v| v == BPAD), "4x8 block tail");
        assert!(buf[..pad].iter().all(|&v| v == CANARY), "4x8 pre");
        assert!(buf[pad + len..].iter().all(|&v| v == CANARY), "4x8 post");

        // 4x4: 4 rows of 4
        let len = need(stride, 4, 4);
        let init = pattern(len, 0x3333);
        let mut buf = vec![CANARY; pad + len + pad];
        buf[pad..pad + len].copy_from_slice(&init);
        let mut bbuf = [BPAD; 64 + 16];
        bbuf[..64].copy_from_slice(&block);
        let mut expected = init.clone();
        let mut eb = block.clone();
        oracle_4x4(&mut expected, stride, &mut eb);
        vc1_inv_trans_4x4(&mut buf[pad..pad + len], stride, &mut bbuf[..64]);
        assert_eq!(&buf[pad..pad + len], &expected[..], "4x4 stride={stride}");
        assert_eq!(&bbuf[..64], &eb[..], "4x4 block stride={stride}");
        assert!(bbuf[64..].iter().all(|&v| v == BPAD), "4x4 block tail");
        assert!(buf[..pad].iter().all(|&v| v == CANARY), "4x4 pre");
        assert!(buf[pad + len..].iter().all(|&v| v == CANARY), "4x4 post");
    }
    // Unaligned destination starts for the full transforms.
    for off in [1usize, 3, 7] {
        for &stride in &[8usize, 13, 32] {
            let block = pattern_i16(64, 0x7777);
            let len = need(stride, 8, 4);
            let init = pattern(len, 0x8888);
            let pad = 17usize;
            let mut buf = vec![CANARY; pad + len + off];
            buf[pad + off..pad + off + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block.clone();
            oracle_8x4(&mut expected, stride, &mut eb);
            let mut b = block.clone();
            vc1_inv_trans_8x4(&mut buf[pad + off..pad + off + len], stride, &mut b);
            assert_eq!(&buf[pad + off..pad + off + len], &expected[..], "8x4 unaligned off={off}");
            assert_eq!(b, eb);
            assert!(buf[..pad + off].iter().all(|&v| v == CANARY));

            let len = need(stride, 4, 8);
            let init = pattern(len, 0x9999);
            let mut buf = vec![CANARY; pad + len + off];
            buf[pad + off..pad + off + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block.clone();
            oracle_4x8(&mut expected, stride, &mut eb);
            let mut b = block.clone();
            vc1_inv_trans_4x8(&mut buf[pad + off..pad + off + len], stride, &mut b);
            assert_eq!(&buf[pad + off..pad + off + len], &expected[..], "4x8 unaligned off={off}");
            assert_eq!(b, eb);
            assert!(buf[..pad + off].iter().all(|&v| v == CANARY));

            let len = need(stride, 4, 4);
            let init = pattern(len, 0xAAAA);
            let mut buf = vec![CANARY; pad + len + off];
            buf[pad + off..pad + off + len].copy_from_slice(&init);
            let mut expected = init.clone();
            let mut eb = block.clone();
            oracle_4x4(&mut expected, stride, &mut eb);
            let mut b = block.clone();
            vc1_inv_trans_4x4(&mut buf[pad + off..pad + off + len], stride, &mut b);
            assert_eq!(&buf[pad + off..pad + off + len], &expected[..], "4x4 unaligned off={off}");
            assert_eq!(b, eb);
            assert!(buf[..pad + off].iter().all(|&v| v == CANARY));
        }
    }
    // 8x8 in-place: block canaries around the 64 coefficients.
    for seed in [0u32, 5, 0xDEAD] {
        let block = pattern_i16(64, seed);
        let mut bbuf = [BPAD; 64 + 16];
        bbuf[..64].copy_from_slice(&block);
        let mut expected = block.clone();
        oracle_8x8(&mut expected);
        vc1_inv_trans_8x8(&mut bbuf[..64]);
        assert_eq!(&bbuf[..64], &expected[..], "8x8 canary seed={seed}");
        assert!(bbuf[64..].iter().all(|&v| v == BPAD), "8x8 tail");
    }
}

#[test]
fn block_state_exact() {
    // The C overwrites block with the first-pass intermediate for the
    // add-to-dest kernels; the untouched words (stride padding / high
    // coefficients) must keep their values.
    let block = [0x1234i16; 64];
    let mut expected = block;
    let stride = 9usize;
    let init = pattern(need(stride, 4, 4), 0x1234);
    let mut dst = init.clone();
    oracle_4x4(&mut dst, stride, &mut expected);
    let mut got = block;
    let mut dst2 = init.clone();
    vc1_inv_trans_4x4(&mut dst2, stride, &mut got);
    assert_eq!(got, expected, "4x4 block state");
    // Words 4..7, 12..15, ... of each row are stride padding: untouched.
    for r in 0..4 {
        for k in 4..8 {
            assert_eq!(got[8 * r + k], 0x1234, "4x4 padding r={r} k={k}");
        }
    }
    for i in 32..64 {
        assert_eq!(got[i], 0x1234, "4x4 high coeff {i}");
    }

    let block = [0x1234i16; 64];
    let mut expected = block;
    let init = pattern(need(stride, 4, 8), 0x2345);
    let mut dst = init.clone();
    oracle_4x8(&mut dst, stride, &mut expected);
    let mut got = block;
    let mut dst2 = init.clone();
    vc1_inv_trans_4x8(&mut dst2, stride, &mut got);
    assert_eq!(got, expected, "4x8 block state");
    for r in 0..8 {
        for k in 4..8 {
            assert_eq!(got[8 * r + k], 0x1234, "4x8 padding r={r} k={k}");
        }
    }

    let block = [0x1234i16; 64];
    let mut expected = block;
    let init = pattern(need(stride, 8, 4), 0x3456);
    let mut dst = init.clone();
    oracle_8x4(&mut dst, stride, &mut expected);
    let mut got = block;
    let mut dst2 = init.clone();
    vc1_inv_trans_8x4(&mut dst2, stride, &mut got);
    assert_eq!(got, expected, "8x4 block state");
    for i in 32..64 {
        assert_eq!(got[i], 0x1234, "8x4 high coeff {i}");
    }
}

#[test]
fn dc_only_full_transform_matches_shortcut() {
    // A DC-only block must transform to a constant block. The full
    // transforms truncate the first-pass intermediate to int16_t (the C
    // `temp`/`block` stores), so for extreme DC values the full transform
    // and the *_dc_c shortcut (which keeps full i32) genuinely disagree —
    // exactly like upstream FFmpeg. The formula below reproduces the full
    // transform's truncation for every int16 DC value:
    //   8x8: e = i16((12*d+4)>>3), out = (12*e+64)>>7
    //   4x8: e = i16((17*d+4)>>3), out = (12*e+64)>>7
    //   8x4: e = i16((12*d+4)>>3), out = (17*e+64)>>7
    //   4x4: e = i16((17*d+4)>>3), out = (17*e+64)>>7
    // For |e| <= 32767 this equals the shortcut value (3*e+16)>>5 etc.
    let stride = 13usize;
    for d in i16::MIN..=i16::MAX {
        let di = d as i32;

        let mut block = [0i16; 64];
        block[0] = d;
        let mut got = block;
        vc1_inv_trans_8x8(&mut got);
        let e = (((12 * di + 4) >> 3) as i16) as i32;
        let want = ((12 * e + 64) >> 7) as i16;
        assert!(got.iter().all(|&v| v == want), "8x8 d={d} want={want}");
        // The 8x8_dc shortcut agrees whenever the intermediate fits i16.
        let efull = (3 * di + 1) >> 1;
        if (-32768..=32767).contains(&efull) {
            assert_eq!(want, ((3 * efull + 16) >> 5) as i16, "8x8 shortcut d={d}");
        }

        let mut block = [0i16; 64];
        block[0] = d;
        let mut got = block;
        let init = pattern(need(stride, 4, 8), 0x5151);
        let mut dst = init.clone();
        vc1_inv_trans_4x8(&mut dst, stride, &mut got);
        let e = (((17 * di + 4) >> 3) as i16) as i32;
        let want = (12 * e + 64) >> 7;
        for y in 0..8 {
            for x in 0..4 {
                assert_eq!(
                    dst[y * stride + x],
                    (init[y * stride + x] as i32 + want).clamp(0, 255) as u8,
                    "4x8 d={d}"
                );
            }
        }

        let mut block = [0i16; 64];
        block[0] = d;
        let mut got = block;
        let init = pattern(need(stride, 8, 4), 0x6262);
        let mut dst = init.clone();
        vc1_inv_trans_8x4(&mut dst, stride, &mut got);
        let e = (((12 * di + 4) >> 3) as i16) as i32;
        let want = (17 * e + 64) >> 7;
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(
                    dst[y * stride + x],
                    (init[y * stride + x] as i32 + want).clamp(0, 255) as u8,
                    "8x4 d={d}"
                );
            }
        }

        let mut block = [0i16; 64];
        block[0] = d;
        let mut got = block;
        let init = pattern(need(stride, 4, 4), 0x7373);
        let mut dst = init.clone();
        vc1_inv_trans_4x4(&mut dst, stride, &mut got);
        let e = (((17 * di + 4) >> 3) as i16) as i32;
        let want = (17 * e + 64) >> 7;
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(
                    dst[y * stride + x],
                    (init[y * stride + x] as i32 + want).clamp(0, 255) as u8,
                    "4x4 d={d}"
                );
            }
        }
    }
}

#[test]
fn unaligned_block_starts() {
    // The asm's SSE2 8x8/8x4 use `mova` (16-byte aligned block); this port
    // uses unaligned loads, so any 2-byte-aligned block start must work.
    // Offset the block by an odd number of int16 inside a larger storage.
    for off in [1usize, 3, 7] {
        let block = pattern_i16(64, 0x1357);
        let mut storage = vec![0x7E7Ei16; 64 + off + 8];
        storage[off..off + 64].copy_from_slice(&block);
        let mut expected = block.clone();
        oracle_8x8(&mut expected);
        vc1_inv_trans_8x8(&mut storage[off..off + 64]);
        assert_eq!(&storage[off..off + 64], &expected[..], "8x8 off={off}");
        assert!(storage[..off].iter().all(|&v| v == 0x7E7E), "8x8 pre off={off}");
        assert!(storage[off + 64..].iter().all(|&v| v == 0x7E7E), "8x8 post off={off}");

        for &stride in &[8usize, 13] {
            // 8x4
            let init = pattern(need(stride, 8, 4), 0x2468);
            let mut expected = init.clone();
            let mut eb = block.clone();
            oracle_8x4(&mut expected, stride, &mut eb);
            let mut st = vec![0x7E7Ei16; 64 + off + 8];
            st[off..off + 64].copy_from_slice(&block);
            let mut dst = init.clone();
            vc1_inv_trans_8x4(&mut dst, stride, &mut st[off..off + 64]);
            assert_eq!(dst, expected, "8x4 off={off} stride={stride}");
            assert_eq!(&st[off..off + 64], &eb[..], "8x4 block off={off}");
            assert!(st[..off].iter().all(|&v| v == 0x7E7E));
            assert!(st[off + 64..].iter().all(|&v| v == 0x7E7E));

            // 4x8
            let init = pattern(need(stride, 4, 8), 0x3579);
            let mut expected = init.clone();
            let mut eb = block.clone();
            oracle_4x8(&mut expected, stride, &mut eb);
            let mut st = vec![0x7E7Ei16; 64 + off + 8];
            st[off..off + 64].copy_from_slice(&block);
            let mut dst = init.clone();
            vc1_inv_trans_4x8(&mut dst, stride, &mut st[off..off + 64]);
            assert_eq!(dst, expected, "4x8 off={off} stride={stride}");
            assert_eq!(&st[off..off + 64], &eb[..], "4x8 block off={off}");
            assert!(st[..off].iter().all(|&v| v == 0x7E7E));
            assert!(st[off + 64..].iter().all(|&v| v == 0x7E7E));

            // 4x4
            let init = pattern(need(stride, 4, 4), 0x468A);
            let mut expected = init.clone();
            let mut eb = block.clone();
            oracle_4x4(&mut expected, stride, &mut eb);
            let mut st = vec![0x7E7Ei16; 64 + off + 8];
            st[off..off + 64].copy_from_slice(&block);
            let mut dst = init.clone();
            vc1_inv_trans_4x4(&mut dst, stride, &mut st[off..off + 64]);
            assert_eq!(dst, expected, "4x4 off={off} stride={stride}");
            assert_eq!(&st[off..off + 64], &eb[..], "4x4 block off={off}");
            assert!(st[..off].iter().all(|&v| v == 0x7E7E));
            assert!(st[off + 64..].iter().all(|&v| v == 0x7E7E));
        }
    }
}

#[test]
fn overlapping_strides_scalar_fallback() {
    // stride < width makes destination rows overlap. The C second pass walks
    // columns (read-modify-write per column), so the result is write-order
    // dependent; the SIMD row-batched walk is only equivalent for
    // stride >= width and must fall back to the scalar transcription.
    let block = pattern_i16(64, 0x3131);
    for &stride in &[0usize, 1, 2, 3] {
        // 4x4 (width 4) and 4x8 (width 4): strides 0..3 overlap.
        for h in [4usize, 8] {
            let len = need(stride, 4, h);
            let init = pattern(len, 0x4141);
            if h == 4 {
                check_4x4(&init, stride, &block, &format!("overlap stride={stride}"));
            } else {
                check_4x8(&init, stride, &block, &format!("overlap stride={stride}"));
            }
        }
        // 8x4 (width 8): strides 0..7 overlap.
        for &stride in &[4usize, 5, 6, 7] {
            let len = need(stride, 8, 4);
            let init = pattern(len, 0x5151);
            check_8x4(&init, stride, &block, &format!("overlap stride={stride}"));
        }
        // The DC kernels walk rows in both C and SIMD, so they accept any
        // stride (including overlapping rows).
        let mut b = [0x3A5Ci16; 64];
        b[0] = -700;
        let len = need(stride, 8, 8);
        let init = pattern(len, 0x6161);
        let mut expected = init.clone();
        let mut eb = b;
        oracle_8x8_dc(&mut expected, stride, &mut eb);
        let mut got = init.clone();
        let mut gb = b;
        vc1_inv_trans_8x8_dc(&mut got, stride, &mut gb);
        assert_eq!(got, expected, "8x8 dc overlap stride={stride}");
        assert_eq!(gb, eb);
        let len = need(stride, 4, 4);
        let init = pattern(len, 0x6262);
        let mut expected = init.clone();
        let mut eb = b;
        oracle_4x4_dc(&mut expected, stride, &mut eb);
        let mut got = init.clone();
        let mut gb = b;
        vc1_inv_trans_4x4_dc(&mut got, stride, &mut gb);
        assert_eq!(got, expected, "4x4 dc overlap stride={stride}");
        assert_eq!(gb, eb);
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
        check_8x8(&block, &format!("forced {name}"));
        for stride in [8usize, 13] {
            let init = pattern(need(stride, 8, 4), 0x1111);
            check_8x4(&init, stride, &block, &format!("forced {name}"));
            let init = pattern(need(stride, 4, 8), 0x2222);
            check_4x8(&init, stride, &block, &format!("forced {name}"));
            let init = pattern(need(stride, 4, 4), 0x3333);
            check_4x4(&init, stride, &block, &format!("forced {name}"));
            // DC kernels under forced flags.
            let mut b = [0i16; 64];
            b[0] = -700;
            let len = need(stride, 8, 8);
            let init = pattern(len, 0x4444);
            let mut expected = init.clone();
            let mut eb = b;
            oracle_8x8_dc(&mut expected, stride, &mut eb);
            let mut buf = init.clone();
            let mut bb = b;
            vc1_inv_trans_8x8_dc(&mut buf, stride, &mut bb);
            assert_eq!(buf, expected, "8x8 dc forced {name}");
            assert_eq!(bb, eb);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    let sse2 = rustmpeg_simd::dispatch::has_sse2() && std::is_x86_feature_detected!("sse2");
    eprintln!("rustmpeg-simd: AVX2 dispatch active = {avx2}, SSE2 dispatch active = {sse2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2"));
    }
    // The differential tests above run with the *default* (unforced) flags,
    // so on a machine with SSE2/AVX2 they exercise the SIMD kernels; the
    // forced_flags_paths test additionally pins each level (scalar / sse2 /
    // avx2) and compares every kernel against the C oracle.
}
