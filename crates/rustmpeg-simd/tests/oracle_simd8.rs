//! Differential oracle tests for the AVX2 range converters added in wave
//! 287, all ported from release/9.1 `libswscale/x86/range_convert.asm`:
//!
//! - `chr_range_to_jpeg8` / `chr_range_from_jpeg8`
//!   ← `ff_chrRange{To,From}Jpeg8_avx2` (`CHRCONVERTRANGE {To,From}, 8`),
//! - `lum_range_to_jpeg16` / `lum_range_from_jpeg16`
//!   ← `ff_lumRange{To,From}Jpeg16_avx2` (`LUMCONVERTRANGE {To,From}, 16`),
//! - `chr_range_to_jpeg16` / `chr_range_from_jpeg16`
//!   ← `ff_chrRange{To,From}Jpeg16_avx2` (`CHRCONVERTRANGE {To,From}, 16`).
//!
//! C references: `chrRange{To,From}Jpeg_c` and
//! `{lum,chr}Range{To,From}Jpeg16_c` in `libswscale/swscale.c`. The crate's
//! `*_scalar` functions are the literal C translations; the oracles below are
//! written independently (exact i64/i128 accumulation followed by an explicit
//! modulo-2^32 / modulo-2^64 reduction, which is what gcc's `int` /
//! `int64_t` conversions produce).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with its
//! scalar reference over:
//! - every length on both sides of the vector cutoffs (0..=40 plus large),
//! - random vectors, all-zero / extreme / ramp / alternating patterns,
//! - exhaustive sample domains: all 65536 `i16` values for the 8-bit paths,
//!   all 65536 sign-extended values plus the `i32` boundaries and random
//!   values for the 16-bit paths,
//! - lane-position checks: one differing sample planted at every position,
//! - canary elements around every destination plane, proving no write leaves
//!   the requested range,
//! - the closed-form identity coefficient, and the negative-accumulator
//!   cases where the asm's logical `psrlq` differs from C's arithmetic shift
//!   in the discarded high bits only.

// Byte-exact DSP tests inherently cast between u8/u16/i16/i32 and drive
// index loops; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::unreadable_literal
)]

use rustmpeg_simd::range_convert::{
    chr_range_from_jpeg8, chr_range_from_jpeg8_scalar, chr_range_from_jpeg16,
    chr_range_from_jpeg16_scalar, chr_range_to_jpeg8, chr_range_to_jpeg8_scalar,
    chr_range_to_jpeg16, chr_range_to_jpeg16_scalar, lum_range_from_jpeg16,
    lum_range_from_jpeg16_scalar, lum_range_to_jpeg16, lum_range_to_jpeg16_scalar,
};

/// Deterministic LCG (Numerical Recipes constants), same recipe as the
/// pattern helpers in the crate's unit tests.
fn pattern8(n: usize, seed: u32) -> Vec<i16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as i16
        })
        .collect()
}

fn pattern32(n: usize, seed: u32) -> Vec<i32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s as i32
        })
        .collect()
}

/// Edge-case `i16` vectors of length `n`: extremes, ramps, alternations.
fn edge8(n: usize) -> Vec<Vec<i16>> {
    vec![
        vec![0; n],
        vec![i16::MAX; n],
        vec![i16::MIN; n],
        vec![-1; n],
        (0..n).map(|i| (i as i16).wrapping_mul(257)).collect(),
        (0..n)
            .map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX })
            .collect(),
        (0..n)
            .map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN })
            .collect(),
    ]
}

/// Edge-case `i32` vectors of length `n`.
fn edge32(n: usize) -> Vec<Vec<i32>> {
    vec![
        vec![0; n],
        vec![i32::MAX; n],
        vec![i32::MIN; n],
        vec![-1; n],
        vec![1; n],
        vec![(1 << 19) - 1; n],
        vec![1 << 19; n],
        (0..n)
            .map(|i| (i as i32).wrapping_mul(0x0101_0101))
            .collect(),
        (0..n)
            .map(|i| if i % 2 == 0 { i32::MIN } else { i32::MAX })
            .collect(),
    ]
}

// ------------------------------------------------------------ independent oracles

/// `chrRange{To,From}Jpeg_c` per sample: exact `i64` product, then the
/// explicit wrap to `int` (gcc's modulo 2^32 on overflow) before `>> 14`.
fn range8_oracle(v: i16, coeff: u32, offset: i64, to: bool) -> i16 {
    let prod = v as i64 * (coeff as u16 as i64); // C int product cannot overflow
    let acc = (prod + offset as i32 as i64) as i32; // C int addition wraps
    let y = acc >> 14;
    if to {
        y.min(i16::MAX as i32) as i16
    } else {
        y as i16
    }
}

/// `{lum,chr}Range{To,From}Jpeg16_c` per sample: exact `i128` product, then
/// the explicit wrap to `int64_t` (the asm's `paddq`) before `>> 18`, then
/// the C `int` truncation of the shifted value.
fn range16_oracle(v: i32, coeff: u32, offset: i64, to: bool) -> i32 {
    let acc = ((v as i128) * (coeff as i128) + (offset as i128)) as i64;
    let y = (acc >> 18) as i32;
    if to { y.min((1 << 19) - 1) } else { y }
}

fn oracle8(src: &[i16], coeff: u32, offset: i64, to: bool) -> Vec<i16> {
    src.iter()
        .map(|&v| range8_oracle(v, coeff, offset, to))
        .collect()
}

fn oracle16(src: &[i32], coeff: u32, offset: i64, to: bool) -> Vec<i32> {
    src.iter()
        .map(|&v| range16_oracle(v, coeff, offset, to))
        .collect()
}

// ------------------------------------------------------------ check harnesses

/// Scalar, dispatched and independent oracle must agree for both directions
/// on both chroma planes.
fn check_chr8(u: &[i16], v: &[i16], coeff: u32, offset: i64) {
    assert_eq!(u.len(), v.len());
    let n = u.len();
    for to in [true, false] {
        let expect_u = oracle8(u, coeff, offset, to);
        let expect_v = oracle8(v, coeff, offset, to);
        let (mut su, mut sv) = (u.to_vec(), v.to_vec());
        let (mut du, mut dv) = (u.to_vec(), v.to_vec());
        if to {
            chr_range_to_jpeg8_scalar(&mut su, &mut sv, coeff, offset);
            chr_range_to_jpeg8(&mut du, &mut dv, coeff, offset);
        } else {
            chr_range_from_jpeg8_scalar(&mut su, &mut sv, coeff, offset);
            chr_range_from_jpeg8(&mut du, &mut dv, coeff, offset);
        }
        assert_eq!(
            su, expect_u,
            "chr8 to={to} scalar u n={n} coeff={coeff} off={offset}"
        );
        assert_eq!(
            sv, expect_v,
            "chr8 to={to} scalar v n={n} coeff={coeff} off={offset}"
        );
        assert_eq!(
            du, expect_u,
            "chr8 to={to} simd u n={n} coeff={coeff} off={offset}"
        );
        assert_eq!(
            dv, expect_v,
            "chr8 to={to} simd v n={n} coeff={coeff} off={offset}"
        );
    }
}

/// Scalar, dispatched and independent oracle must agree for both directions.
fn check_lum16(src: &[i32], coeff: u32, offset: i64) {
    let n = src.len();
    for to in [true, false] {
        let expect = oracle16(src, coeff, offset, to);
        let mut s = src.to_vec();
        let mut d = src.to_vec();
        if to {
            lum_range_to_jpeg16_scalar(&mut s, coeff, offset);
            lum_range_to_jpeg16(&mut d, coeff, offset);
        } else {
            lum_range_from_jpeg16_scalar(&mut s, coeff, offset);
            lum_range_from_jpeg16(&mut d, coeff, offset);
        }
        assert_eq!(
            s, expect,
            "lum16 to={to} scalar n={n} coeff={coeff} off={offset}"
        );
        assert_eq!(
            d, expect,
            "lum16 to={to} simd n={n} coeff={coeff} off={offset}"
        );
    }
}

/// Same for the 16-bit chroma pair.
fn check_chr16(u: &[i32], v: &[i32], coeff: u32, offset: i64) {
    assert_eq!(u.len(), v.len());
    let n = u.len();
    for to in [true, false] {
        let expect_u = oracle16(u, coeff, offset, to);
        let expect_v = oracle16(v, coeff, offset, to);
        let (mut su, mut sv) = (u.to_vec(), v.to_vec());
        let (mut du, mut dv) = (u.to_vec(), v.to_vec());
        if to {
            chr_range_to_jpeg16_scalar(&mut su, &mut sv, coeff, offset);
            chr_range_to_jpeg16(&mut du, &mut dv, coeff, offset);
        } else {
            chr_range_from_jpeg16_scalar(&mut su, &mut sv, coeff, offset);
            chr_range_from_jpeg16(&mut du, &mut dv, coeff, offset);
        }
        assert_eq!(
            su, expect_u,
            "chr16 to={to} scalar u n={n} coeff={coeff} off={offset}"
        );
        assert_eq!(
            sv, expect_v,
            "chr16 to={to} scalar v n={n} coeff={coeff} off={offset}"
        );
        assert_eq!(
            du, expect_u,
            "chr16 to={to} simd u n={n} coeff={coeff} off={offset}"
        );
        assert_eq!(
            dv, expect_v,
            "chr16 to={to} simd v n={n} coeff={coeff} off={offset}"
        );
    }
}

/// The 8-bit cases: realistic swscale pairs plus boundary coefficients.
fn cases8() -> Vec<(u32, i64)> {
    let mut c = vec![(0, 0), (0x7fff, 0), (8192, 0), (12345, -1234), (1, 0)];
    c.push((0x7fff, i64::from(i32::MAX)));
    c.push((0x7fff, i64::from(i32::MIN)));
    c.push((19078, -39_084_288)); // limited -> full
    c.push((14071, 33_561_472)); // full -> limited
    c
}

/// The 16-bit cases: realistic swscale pairs plus boundary coefficients and
/// offsets (all coefficients are `< 0x8000_0000`, the documented domain).
fn cases16() -> Vec<(u32, i64)> {
    let mut c = vec![(0, 0), (1, 0), (1 << 18, 0), (12345, -1234)];
    c.push((0x7fff_ffff, 0));
    c.push((0x7fff_ffff, i64::MIN));
    c.push((0x7fff_ffff, i64::MAX));
    c.push((0x7fff_ffff, i64::from(i32::MIN)));
    c.push((0x7fff_ffff, i64::from(i32::MAX)));
    c.push((306429, -10_041_161_728)); // limited -> full
    c.push((224260, 8_589_762_592)); // full -> limited
    c.push((299589, -9_816_997_888)); // limited -> full, chroma
    c
}

// ------------------------------------------------------------------ chr8

#[test]
fn chr8_all_lengths() {
    for n in 0..=40usize {
        let u = pattern8(n, n as u32 + 1);
        let v = pattern8(n, n as u32 + 99);
        for &(coeff, offset) in &cases8() {
            check_chr8(&u, &v, coeff, offset);
        }
    }
    for &n in &[63usize, 64, 65, 100, 1000] {
        let u = pattern8(n, 3);
        let v = pattern8(n, 5);
        for &(coeff, offset) in &cases8() {
            check_chr8(&u, &v, coeff, offset);
        }
    }
}

#[test]
fn chr8_edge_patterns() {
    for n in [0usize, 1, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65] {
        for pu in edge8(n) {
            for pv in edge8(n) {
                check_chr8(&pu, &pv, 19078, -39_084_288);
                check_chr8(&pu, &pv, 0x7fff, i64::from(i32::MIN));
            }
        }
    }
}

/// All 65536 `i16` values in the U plane and the reversed sequence in the V
/// plane: every sample value goes through the vector body and the tail.
#[test]
fn chr8_exhaustive_sample_values() {
    let u: Vec<i16> = (i16::MIN..=i16::MAX).collect();
    let v: Vec<i16> = u.iter().rev().copied().collect();
    for &(coeff, offset) in &cases8() {
        check_chr8(&u, &v, coeff, offset);
    }
}

#[test]
fn chr8_lane_positions() {
    const N: usize = 40;
    for pos in 0..N {
        let mut u = vec![0i16; N];
        let mut v = vec![0i16; N];
        u[pos] = 12345;
        v[N - 1 - pos] = -12345;
        check_chr8(&u, &v, 19078, -39_084_288);
        check_chr8(&u, &v, 0x7fff, i64::from(i32::MAX));
    }
}

#[test]
fn chr8_canaries() {
    const CANARY: i16 = -0x5A5;
    const PAD: usize = 7;
    for n in [0usize, 1, 15, 16, 17, 31, 32, 33, 100] {
        let src_u = pattern8(n, n as u32 + 2);
        let src_v = pattern8(n, n as u32 + 9);
        for to in [true, false] {
            let mut buf_u = vec![CANARY; n + 2 * PAD];
            let mut buf_v = vec![CANARY; n + 2 * PAD];
            buf_u[PAD..PAD + n].copy_from_slice(&src_u);
            buf_v[PAD..PAD + n].copy_from_slice(&src_v);
            {
                let du = &mut buf_u[PAD..PAD + n];
                let dv = &mut buf_v[PAD..PAD + n];
                if to {
                    chr_range_to_jpeg8(du, dv, 19078, -39_084_288);
                } else {
                    chr_range_from_jpeg8(du, dv, 19078, -39_084_288);
                }
            }
            assert!(
                buf_u[..PAD].iter().all(|&x| x == CANARY),
                "u pre n={n} to={to}"
            );
            assert!(
                buf_u[PAD + n..].iter().all(|&x| x == CANARY),
                "u post n={n} to={to}"
            );
            assert!(
                buf_v[..PAD].iter().all(|&x| x == CANARY),
                "v pre n={n} to={to}"
            );
            assert!(
                buf_v[PAD + n..].iter().all(|&x| x == CANARY),
                "v post n={n} to={to}"
            );
        }
    }
}

// ------------------------------------------------------------------ lum16

#[test]
fn lum16_all_lengths() {
    for n in 0..=40usize {
        let src = pattern32(n, n as u32 + 7);
        for &(coeff, offset) in &cases16() {
            check_lum16(&src, coeff, offset);
        }
    }
    for &n in &[63usize, 64, 65, 100, 1000] {
        let src = pattern32(n, 11);
        for &(coeff, offset) in &cases16() {
            check_lum16(&src, coeff, offset);
        }
    }
}

#[test]
fn lum16_edge_patterns() {
    for n in [
        0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65,
    ] {
        for p in edge32(n) {
            check_lum16(&p, 306429, -10_041_161_728);
            check_lum16(&p, 0x7fff_ffff, i64::MIN);
            check_lum16(&p, 0x7fff_ffff, i64::MAX);
        }
    }
}

/// All 65536 sign-extended `i16` values, the `i32` boundaries and a random
/// tail: every 16-bit sample domain of the `int32_t` API goes through both
/// the vector body and the tail.
#[test]
fn lum16_exhaustive_sample_domain() {
    let mut src: Vec<i32> = (i16::MIN..=i16::MAX).map(i32::from).collect();
    src.extend_from_slice(&[
        i32::MIN,
        i32::MIN + 1,
        -65537,
        -65536,
        -32769,
        32768,
        65535,
        65536,
        i32::MAX - 1,
        i32::MAX,
    ]);
    src.extend(pattern32(1000, 42));
    for &(coeff, offset) in &cases16() {
        check_lum16(&src, coeff, offset);
    }
}

#[test]
fn lum16_lane_positions() {
    const N: usize = 40;
    for pos in 0..N {
        for planted in [i32::MIN, -262_145, -1, 1, 262_144, i32::MAX] {
            let mut src = vec![0i32; N];
            src[pos] = planted;
            check_lum16(&src, 306429, -10_041_161_728);
            check_lum16(&src, 0x7fff_ffff, i64::MIN);
        }
    }
}

#[test]
fn lum16_canaries() {
    const CANARY: i32 = -0x5A5_A5A5;
    const PAD: usize = 7;
    for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100] {
        let src = pattern32(n, n as u32 + 2);
        for to in [true, false] {
            let mut buf = vec![CANARY; n + 2 * PAD];
            buf[PAD..PAD + n].copy_from_slice(&src);
            {
                let dst = &mut buf[PAD..PAD + n];
                if to {
                    lum_range_to_jpeg16(dst, 306429, -10_041_161_728);
                } else {
                    lum_range_from_jpeg16(dst, 306429, -10_041_161_728);
                }
            }
            assert!(buf[..PAD].iter().all(|&x| x == CANARY), "pre n={n} to={to}");
            assert!(
                buf[PAD + n..].iter().all(|&x| x == CANARY),
                "post n={n} to={to}"
            );
        }
    }
}

// ------------------------------------------------------------------ chr16

#[test]
fn chr16_all_lengths() {
    for n in 0..=40usize {
        let u = pattern32(n, n as u32 + 1);
        let v = pattern32(n, n as u32 + 99);
        for &(coeff, offset) in &cases16() {
            check_chr16(&u, &v, coeff, offset);
        }
    }
    for &n in &[63usize, 64, 65, 100, 1000] {
        let u = pattern32(n, 3);
        let v = pattern32(n, 5);
        for &(coeff, offset) in &cases16() {
            check_chr16(&u, &v, coeff, offset);
        }
    }
}

#[test]
fn chr16_edge_patterns() {
    for n in [
        0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65,
    ] {
        for pu in edge32(n) {
            for pv in edge32(n) {
                check_chr16(&pu, &pv, 306429, -10_041_161_728);
                check_chr16(&pu, &pv, 0x7fff_ffff, i64::MIN);
            }
        }
    }
}

/// Every ordered pair of boundary samples in adjacent lanes, repeated over
/// the vector: exhausts the even/odd interleaving of the `pmuldq` pairs.
#[test]
fn chr16_exhaustive_adjacent_pairs() {
    const VALUES: [i32; 9] = [
        i32::MIN,
        -262_145,
        -262_144,
        -1,
        0,
        1,
        262_143,
        262_144,
        i32::MAX,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            for n in [8usize, 9, 16, 17] {
                let u: Vec<i32> = (0..n).map(|i| if i % 2 == 0 { a } else { b }).collect();
                let v: Vec<i32> = (0..n).map(|i| if i % 2 == 0 { b } else { a }).collect();
                check_chr16(&u, &v, 306429, -10_041_161_728);
                check_chr16(&u, &v, 0x7fff_ffff, i64::from(i32::MIN));
            }
        }
    }
}

#[test]
fn chr16_exhaustive_sample_domain() {
    let mut u: Vec<i32> = (i16::MIN..=i16::MAX).map(i32::from).collect();
    u.extend(pattern32(1000, 17));
    let v: Vec<i32> = u.iter().rev().copied().collect();
    for &(coeff, offset) in &cases16() {
        check_chr16(&u, &v, coeff, offset);
    }
}

#[test]
fn chr16_lane_positions() {
    const N: usize = 40;
    for pos in 0..N {
        let mut u = vec![0i32; N];
        let mut v = vec![0i32; N];
        u[pos] = -262_145;
        v[N - 1 - pos] = 262_144;
        check_chr16(&u, &v, 306429, -10_041_161_728);
        check_chr16(&u, &v, 0x7fff_ffff, i64::MIN);
    }
}

#[test]
fn chr16_canaries() {
    const CANARY: i32 = -0x5A5_A5A5;
    const PAD: usize = 7;
    for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100] {
        let src_u = pattern32(n, n as u32 + 2);
        let src_v = pattern32(n, n as u32 + 9);
        for to in [true, false] {
            let mut buf_u = vec![CANARY; n + 2 * PAD];
            let mut buf_v = vec![CANARY; n + 2 * PAD];
            buf_u[PAD..PAD + n].copy_from_slice(&src_u);
            buf_v[PAD..PAD + n].copy_from_slice(&src_v);
            {
                let du = &mut buf_u[PAD..PAD + n];
                let dv = &mut buf_v[PAD..PAD + n];
                if to {
                    chr_range_to_jpeg16(du, dv, 306429, -10_041_161_728);
                } else {
                    chr_range_from_jpeg16(du, dv, 306429, -10_041_161_728);
                }
            }
            assert!(
                buf_u[..PAD].iter().all(|&x| x == CANARY),
                "u pre n={n} to={to}"
            );
            assert!(
                buf_u[PAD + n..].iter().all(|&x| x == CANARY),
                "u post n={n} to={to}"
            );
            assert!(
                buf_v[..PAD].iter().all(|&x| x == CANARY),
                "v pre n={n} to={to}"
            );
            assert!(
                buf_v[PAD + n..].iter().all(|&x| x == CANARY),
                "v post n={n} to={to}"
            );
        }
    }
}

// ------------------------------------------------------- shift semantics

/// The asm shifts the 64-bit accumulator logically (`psrlq 18`) while C
/// shifts the `int64_t` arithmetically. The kernel keeps only the low dword
/// of each shifted lane, and those 32 bits (bits 18..49 of the accumulator)
/// are identical for both shifts - including negative accumulators.
#[test]
fn logical_shift_matches_arithmetic_low_dword() {
    let mut accs: Vec<i64> = Vec::new();
    for &(coeff, offset) in &cases16() {
        for v in [
            i32::MIN,
            i32::MIN + 1,
            -262_145,
            -262_144,
            -1,
            0,
            1,
            262_143,
            262_144,
            i32::MAX - 1,
            i32::MAX,
        ] {
            accs.push(((v as i128) * (coeff as i128) + (offset as i128)) as i64);
        }
    }
    accs.extend_from_slice(&[
        -1,
        -(1 << 18),
        -(1 << 18) - 1,
        i64::MIN,
        i64::MIN + 1,
        -1 - (1 << 49),
    ]);
    for acc in accs {
        let arith = acc >> 18;
        let logical = ((acc as u64) >> 18) as i64;
        assert_eq!(arith as i32, logical as i32, "acc={acc}");
        // sanity: the two shifts really differ above the kept dword for
        // negative accumulators
        if acc < 0 {
            assert_ne!(arith, logical, "acc={acc} (expected high-bit difference)");
        }
    }
}

/// Negative accumulators flow through the public API exactly like C: both
/// paths and the oracle agree where the arithmetic result is negative.
#[test]
fn negative_accumulator_results() {
    let src = vec![-1i32, -262_144, -262_145, i32::MIN, i32::MIN + 1, -1];
    for &(coeff, offset) in &[(1, 0i64), (1, -(1 << 20)), (0x7fff_ffff, i64::MIN), (3, -7)] {
        check_lum16(&src, coeff, offset);
        check_chr16(
            &src,
            &src.iter().rev().copied().collect::<Vec<_>>(),
            coeff,
            offset,
        );
        // at least one shifted result is negative for these cases
        assert!(
            src.iter()
                .any(|&v| range16_oracle(v, coeff, offset, false) < 0)
        );
    }
}

/// The identity coefficient (`1 << shift`) turns the From converters into
/// exact copies and the To converters into the cap: a closed-form check of
/// the pipeline independent of the scalar functions.
#[test]
fn identity_coefficient_closed_form() {
    let src8 = pattern8(40, 7);
    let mut u = src8.clone();
    let mut v = src8.iter().rev().copied().collect::<Vec<_>>();
    let v0 = v.clone();
    chr_range_from_jpeg8(&mut u, &mut v, 1 << 14, 0);
    assert_eq!(u, src8);
    assert_eq!(v, v0);

    let src16 = pattern32(40, 9);
    let mut d = src16.clone();
    lum_range_from_jpeg16(&mut d, 1 << 18, 0);
    assert_eq!(d, src16);
    let mut d = src16.clone();
    lum_range_to_jpeg16(&mut d, 1 << 18, 0);
    let cap: Vec<i32> = src16.iter().map(|&x| x.min((1 << 19) - 1)).collect();
    assert_eq!(d, cap);

    let mut u = src16.clone();
    let mut v = src16.iter().rev().copied().collect::<Vec<_>>();
    let v0 = v.clone();
    chr_range_from_jpeg16(&mut u, &mut v, 1 << 18, 0);
    assert_eq!(u, src16);
    assert_eq!(v, v0);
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
