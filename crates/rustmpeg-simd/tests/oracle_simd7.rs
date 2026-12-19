//! Differential oracle tests for the AVX2 kernels added in wave 277, all
//! ported from release/9.1 x86 asm:
//! - `hpeldsp::put_no_rnd_pixels_xy2` / `hpeldsp::avg_no_rnd_pixels_xy2`
//!   ← `ff_{put,avg}_no_rnd_pixels{8,16}_xy2`
//!   (`libavcodec/x86/hpeldsp.asm`, C reference
//!   `libavcodec/hpeldsp.c`),
//! - `range_convert::lum_range_to_jpeg8` / `lum_range_from_jpeg8`
//!   ← `ff_lumRange{To,From}Jpeg8_avx2`
//!   (`libswscale/x86/range_convert.asm`, C references
//!   `lumRange{To,From}Jpeg_c` in `libswscale/swscale.c`).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with its
//! scalar reference (the literal C translation) over:
//! - every length on both sides of the vector cutoffs (0..=72 plus large),
//! - random vectors, all-zero / all-255 / ramp / checkerboard patterns,
//! - an *independent* oracle for the half-pel kernel: the per-byte
//!   high/low-bit split of the C `_no_rnd_pixels8_xy2_8_c` implementation,
//! - lane-position checks: one differing sample planted at every position,
//! - exhaustive small cases: every byte quadruple from a boundary set for
//!   the half-pel kernel, and every one of the 65536 `i16` sample values
//!   for the range converters,
//! - canary bytes around every destination and unaligned source slices,
//!   proving no write leaves the requested range.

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

use rustmpeg_simd::hpeldsp::{
    avg_no_rnd_pixels_xy2, avg_no_rnd_pixels_xy2_scalar, put_no_rnd_pixels_xy2,
    put_no_rnd_pixels_xy2_scalar,
};
use rustmpeg_simd::range_convert::{
    lum_range_from_jpeg8, lum_range_from_jpeg8_scalar, lum_range_to_jpeg8,
    lum_range_to_jpeg8_scalar,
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

fn i16_pattern(n: usize, seed: u32) -> Vec<i16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as i16
        })
        .collect()
}

/// Edge-case byte vectors of length `n`: extremes, ramps, checkerboards.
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

#[inline]
fn pavgb(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

// ------------------------------------------------------------------ hpeldsp

/// Independent oracle: the per-byte carry/low-bit split of the C
/// `no_rnd_pixels8_xy2_8_c` (hpeldsp.c), which is a different formulation
/// from both the scalar `(a+b+c+d+1)>>2` and the SIMD unpack pipeline.
fn no_rnd_xy2_c_oracle(row0: &[u8], row1: &[u8], dst: &mut [u8], avg: bool) {
    assert_eq!(row0.len(), dst.len() + 1);
    assert_eq!(row1.len(), dst.len() + 1);
    for i in 0..dst.len() {
        let a0 = row0[i] as u32;
        let b0 = row0[i + 1] as u32;
        let a1 = row1[i] as u32;
        let b1 = row1[i + 1] as u32;
        let l0 = (a0 & 0x03) + (b0 & 0x03) + 1;
        let h0 = ((a0 & 0xFC) >> 2) + ((b0 & 0xFC) >> 2);
        let l1 = (a1 & 0x03) + (b1 & 0x03);
        let h1 = ((a1 & 0xFC) >> 2) + ((b1 & 0xFC) >> 2);
        let v = (h0 + h1 + (((l0 + l1) >> 2) & 0x0F)) as u8;
        dst[i] = if avg { pavgb(v, dst[i]) } else { v };
    }
}

/// Run scalar, SIMD and the independent C oracle; require exact equality.
fn check_xy2(row0: &[u8], row1: &[u8], init: &[u8]) {
    let n = init.len();
    let mut scalar = init.to_vec();
    put_no_rnd_pixels_xy2_scalar(row0, row1, &mut scalar);
    let mut simd = init.to_vec();
    put_no_rnd_pixels_xy2(row0, row1, &mut simd);
    let mut expect = init.to_vec();
    no_rnd_xy2_c_oracle(row0, row1, &mut expect, false);
    assert_eq!(scalar, expect, "put scalar n={n}");
    assert_eq!(simd, expect, "put simd n={n}");

    let mut scalar = init.to_vec();
    avg_no_rnd_pixels_xy2_scalar(row0, row1, &mut scalar);
    let mut simd = init.to_vec();
    avg_no_rnd_pixels_xy2(row0, row1, &mut simd);
    let mut expect = init.to_vec();
    no_rnd_xy2_c_oracle(row0, row1, &mut expect, true);
    assert_eq!(scalar, expect, "avg scalar n={n}");
    assert_eq!(simd, expect, "avg simd n={n}");
}

#[test]
fn xy2_no_rnd_all_lengths() {
    for n in 0..=72usize {
        let row0 = pattern(n + 1, n as u32 + 1);
        let row1 = pattern(n + 1, n as u32 + 99);
        let init = pattern(n, n as u32 + 7);
        check_xy2(&row0, &row1, &init);
    }
    for &n in &[255usize, 256, 257, 1000] {
        let row0 = pattern(n + 1, 3);
        let row1 = pattern(n + 1, 5);
        let init = pattern(n, 9);
        check_xy2(&row0, &row1, &init);
    }
}

#[test]
fn xy2_no_rnd_edge_patterns() {
    for n in [0usize, 1, 15, 16, 31, 32, 33, 47, 48, 63, 64, 65] {
        for p0 in edge_patterns(n + 1) {
            for p1 in edge_patterns(n + 1) {
                let init = vec![0x5Au8; n];
                check_xy2(&p0, &p1, &init);
                let init = vec![0xA5u8; n];
                check_xy2(&p0, &p1, &init);
            }
        }
    }
}

/// Every byte quadruple from a boundary set, at one planted position:
/// exhausts the carries of the `>> 2` sum.
#[test]
fn xy2_no_rnd_exhaustive_small() {
    const VALUES: [u8; 8] = [0, 1, 2, 3, 127, 128, 254, 255];
    for &a in &VALUES {
        for &b in &VALUES {
            for &c in &VALUES {
                for &d in &VALUES {
                    let row0 = [a, b];
                    let row1 = [c, d];
                    let init = [0x33u8];
                    check_xy2(&row0, &row1, &init);
                    let init = [0xCCu8];
                    check_xy2(&row0, &row1, &init);
                }
            }
        }
    }
}

/// Plant one differing byte at every position of a 96-byte block.
#[test]
fn xy2_no_rnd_lane_positions() {
    const N: usize = 96;
    for pos in 0..N {
        let mut row0 = vec![0x40u8; N + 1];
        let mut row1 = vec![0x80u8; N + 1];
        row0[pos] = 0xFF;
        row1[pos + 1] = 0x00;
        let init = vec![0x20u8; N];
        check_xy2(&row0, &row1, &init);
        row0[pos] = 0x00;
        row1[pos + 1] = 0xFF;
        check_xy2(&row0, &row1, &init);
    }
}

/// Canary bytes around the destination and unaligned source slices.
#[test]
fn xy2_no_rnd_canaries_and_unaligned() {
    const CANARY: u8 = 0xA7;
    const PAD: usize = 9;
    for &n in &[31usize, 32, 33, 64, 65, 100] {
        for off in [0usize, 1, 3, 7] {
            let big0 = pattern(n + 1 + off, off as u32 + 1);
            let big1 = pattern(n + 1 + off, off as u32 + 50);
            let row0 = &big0[off..off + n + 1];
            let row1 = &big1[off..off + n + 1];
            let init = pattern(n, 4);
            let mut buf = vec![CANARY; n + 2 * PAD];
            {
                let dst = &mut buf[PAD..PAD + n];
                dst.copy_from_slice(&init);
                put_no_rnd_pixels_xy2(row0, row1, dst);
            }
            assert!(buf[..PAD].iter().all(|&x| x == CANARY), "put pre n={n}");
            assert!(
                buf[PAD + n..].iter().all(|&x| x == CANARY),
                "put post n={n}"
            );
            let mut expect = init.clone();
            no_rnd_xy2_c_oracle(row0, row1, &mut expect, false);
            assert_eq!(&buf[PAD..PAD + n], &expect[..], "put data n={n} off={off}");

            let mut buf = vec![CANARY; n + 2 * PAD];
            {
                let dst = &mut buf[PAD..PAD + n];
                dst.copy_from_slice(&init);
                avg_no_rnd_pixels_xy2(row0, row1, dst);
            }
            assert!(buf[..PAD].iter().all(|&x| x == CANARY), "avg pre n={n}");
            assert!(
                buf[PAD + n..].iter().all(|&x| x == CANARY),
                "avg post n={n}"
            );
            let mut expect = init.clone();
            no_rnd_xy2_c_oracle(row0, row1, &mut expect, true);
            assert_eq!(&buf[PAD..PAD + n], &expect[..], "avg data n={n} off={off}");
        }
    }
}

// ------------------------------------------------------------ range_convert

/// The two realistic 8-bit luma coefficient/offset pairs (see the module
/// tests: `solve_range_convert` with mult_shift 14, src_bits 15).
fn realistic() -> [(u32, i64); 2] {
    [(19078, -39_084_288), (14071, 33_561_472)]
}

#[test]
fn range_all_lengths() {
    for &(coeff, offset) in &realistic() {
        for n in 0..=40usize {
            let src = i16_pattern(n, n as u32 + 11);
            let mut a = src.clone();
            let mut b = src.clone();
            lum_range_to_jpeg8_scalar(&mut a, coeff, offset);
            lum_range_to_jpeg8(&mut b, coeff, offset);
            assert_eq!(a, b, "to coeff={coeff} n={n}");
            let mut a = src.clone();
            let mut b = src.clone();
            lum_range_from_jpeg8_scalar(&mut a, coeff, offset);
            lum_range_from_jpeg8(&mut b, coeff, offset);
            assert_eq!(a, b, "from coeff={coeff} n={n}");
        }
    }
}

/// Exhaustive over every `i16` sample value: the vector body and the scalar
/// tail must both reproduce the C reference for all inputs.
#[test]
fn range_exhaustive_sample_values() {
    let cases: [(u32, i64); 8] = [
        (0, 0),
        (0x7fff, 0),
        (0x7fff, i64::from(i32::MAX)),
        (0x7fff, i64::from(i32::MIN)),
        (8192, 0),
        (12345, -1234),
        (19078, -39_084_288),
        (14071, 33_561_472),
    ];
    let src: Vec<i16> = (i16::MIN..=i16::MAX).collect();
    for &(coeff, offset) in &cases {
        let mut a = src.clone();
        let mut b = src.clone();
        lum_range_to_jpeg8_scalar(&mut a, coeff, offset);
        lum_range_to_jpeg8(&mut b, coeff, offset);
        for i in 0..src.len() {
            assert_eq!(a[i], b[i], "to coeff={coeff} off={offset} v={}", src[i]);
        }
        let mut a = src.clone();
        let mut b = src.clone();
        lum_range_from_jpeg8_scalar(&mut a, coeff, offset);
        lum_range_from_jpeg8(&mut b, coeff, offset);
        for i in 0..src.len() {
            assert_eq!(a[i], b[i], "from coeff={coeff} off={offset} v={}", src[i]);
        }
    }
}

#[test]
fn range_lane_positions() {
    for &(coeff, offset) in &realistic() {
        for pos in 0..40usize {
            let mut src = vec![0i16; 40];
            src[pos] = 1234;
            let mut a = src.clone();
            let mut b = src.clone();
            lum_range_to_jpeg8_scalar(&mut a, coeff, offset);
            lum_range_to_jpeg8(&mut b, coeff, offset);
            assert_eq!(a, b, "to pos={pos}");
            let mut a = src.clone();
            let mut b = src.clone();
            lum_range_from_jpeg8_scalar(&mut a, coeff, offset);
            lum_range_from_jpeg8(&mut b, coeff, offset);
            assert_eq!(a, b, "from pos={pos}");
        }
    }
}

#[test]
fn range_canaries() {
    const CANARY: i16 = -0x5A5;
    for &(coeff, offset) in &realistic() {
        for n in [15usize, 16, 17, 31, 32, 33, 100] {
            let src = i16_pattern(n, n as u32 + 2);
            let mut buf = vec![CANARY; n + 10];
            buf[5..5 + n].copy_from_slice(&src);
            lum_range_to_jpeg8(&mut buf[5..5 + n], coeff, offset);
            assert_eq!(buf[..5], [CANARY; 5], "to pre n={n}");
            assert_eq!(buf[5 + n..], [CANARY; 5], "to post n={n}");
            let mut buf = vec![CANARY; n + 10];
            buf[5..5 + n].copy_from_slice(&src);
            lum_range_from_jpeg8(&mut buf[5..5 + n], coeff, offset);
            assert_eq!(buf[..5], [CANARY; 5], "from pre n={n}");
            assert_eq!(buf[5 + n..], [CANARY; 5], "from post n={n}");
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
