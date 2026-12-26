//! Differential oracle tests for the V210 SIMD kernels (wave 337).
//!
//! Kernels under test, all ported from FFmpeg release/9.1:
//!
//! - `v210::v210_planar_unpack` / `v210_planar_unpack_scalar`
//!   â† `v210_planar_unpack_{unaligned,aligned}_{ssse3,avx,avx2}` in
//!   `libavcodec/x86/v210.asm`; C reference `v210_planar_unpack_c`
//!   (`libavcodec/v210dec_init.h`).
//! - `v210::v210_decode_row` / `v210_decode_row_scalar`
//!   â† `decode_row` (`libavcodec/v210dec.c`), the per-row driver that
//!   calls the bulk unpacker on `(FFMAX(0,width-12)/12)*12` pixels and
//!   then runs the scalar `READ_PIXELS` tail.
//! - `v210::v210_planar_pack_10` / `v210_planar_pack_10_scalar`
//!   â† `v210_planar_pack_10_{ssse3,avx2}` in `libavcodec/x86/v210enc.asm`;
//!   C reference `v210_planar_pack_10_c` (`libavcodec/v210enc_init.h`).
//! - `v210::v210_planar_pack_8` / `v210_planar_pack_8_scalar`
//!   â† `v210_planar_pack_8_{ssse3,avx,avx2}` in `libavcodec/x86/v210enc.asm`;
//!   C reference `v210_planar_pack_8_c`.
//! - `v210::v210_enc_row_10` / `v210_enc_row_8` (+ `_scalar`)
//!   â† one row of `v210_template.c` (instantiated by `libavcodec/v210enc.c`).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with
//! its scalar reference *and* with independent oracles written directly
//! from the format definition in this file, over:
//! - every width 0..=300 (all residues mod 6 / mod 12) plus edge and large
//!   widths (47, 48, 49, 95, 96, 97, 191, 192, 193, 1920, 1921, 4096),
//! - random, all-zero, all-max, ramp, checkerboard and boundary patterns,
//! - exhaustive sample values: every 10-bit code at every position of a
//!   6-pixel group, every `u16` (including the out-of-range `>= 0x8000`
//!   clip domain) at every position, every `u8` at every position,
//! - lane-position checks: one planted sample at every position,
//! - canary bytes around every buffer, proving the kernels never read or
//!   write outside the documented (FFmpeg linesize-padding) regions,
//! - unaligned slice starts,
//! - forced CPU-flag levels (scalar-only / SSSE3 / AVX2) via
//!   `av_force_cpu_flags` / `av_set_cpu_flags_mask`,
//! - packâ†’unpack round-trips.
//!
//! The V210 sample stream is the period-4 sequence `u, y, v, y` (one U/V
//! pair per two pixels); the oracles below decode/encode that stream
//! directly, independently of the C control flow.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::too_many_arguments
)]

use rustmpeg_simd::v210::{
    v210_decode_row, v210_decode_row_scalar, v210_enc_row_10, v210_enc_row_10_scalar,
    v210_enc_row_8, v210_enc_row_8_scalar, v210_planar_pack_10, v210_planar_pack_10_scalar,
    v210_planar_pack_8, v210_planar_pack_8_scalar, v210_planar_unpack, v210_planar_unpack_scalar,
};

/// Deterministic LCG (Numerical Recipes constants).
fn lcg_words(n: usize, seed: u32) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        })
        .collect()
}

fn pattern_u8(n: usize, seed: u32) -> Vec<u8> {
    lcg_words(n, seed).iter().map(|&x| (x >> 24) as u8).collect()
}

fn pattern_u16(n: usize, seed: u32) -> Vec<u16> {
    lcg_words(n, seed).iter().map(|&x| (x >> 16) as u16).collect()
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(words.len() * 4);
    for w in words {
        v.extend_from_slice(&w.to_le_bytes());
    }
    v
}

// ---------------------------------------------------------------------------
// independent oracles (written from the format definition, not the C code)
// ---------------------------------------------------------------------------

#[inline]
fn clip10(v: u16) -> u32 {
    (v as i32).clamp(4, 1019) as u32
}

#[inline]
fn clip8(v: u8) -> u32 {
    (v as i32).clamp(1, 254) as u32
}

/// Decode `width` pixels of the period-4 `u,y,v,y` stream.  Used for both
/// the bulk unpack (`width` a multiple of 6) and the full row (any width).
fn oracle_decode(words: &[u32], width: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let nc = width.div_ceil(2);
    let mut y = vec![0u16; width];
    let mut u = vec![0u16; nc];
    let mut v = vec![0u16; nc];
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut idx = 0usize;
    let mut si = 0usize;
    while yi < width || ui < nc || vi < nc {
        let w = words[si];
        si += 1;
        for s in 0..3 {
            let sample = ((w >> (10 * s)) & 0x3FF) as u16;
            match idx % 4 {
                0 => {
                    if ui < nc {
                        u[ui] = sample;
                        ui += 1;
                    }
                }
                1 | 3 => {
                    if yi < width {
                        y[yi] = sample;
                        yi += 1;
                    }
                }
                _ => {
                    if vi < nc {
                        v[vi] = sample;
                        vi += 1;
                    }
                }
            }
            idx += 1;
        }
    }
    (y, u, v)
}

/// Encode `width` (even) pixels of the period-4 stream into V210 words,
/// zero-padding the final partial word; returns the packed bytes.
fn oracle_pack_stream(y: &[u16], u: &[u16], v: &[u16], width: usize, depth10: bool) -> Vec<u8> {
    let mut samples: Vec<u32> = Vec::with_capacity(2 * width + 2);
    if depth10 {
        for k in 0..width / 2 {
            samples.push(clip10(u[k]));
            samples.push(clip10(y[2 * k]));
            samples.push(clip10(v[k]));
            samples.push(clip10(y[2 * k + 1]));
        }
    } else {
        let y8: Vec<u8> = y.iter().map(|&x| x as u8).collect();
        let u8v: Vec<u8> = u.iter().map(|&x| x as u8).collect();
        let v8v: Vec<u8> = v.iter().map(|&x| x as u8).collect();
        for k in 0..width / 2 {
            samples.push(clip8(u8v[k]));
            samples.push(clip8(y8[2 * k]));
            samples.push(clip8(v8v[k]));
            samples.push(clip8(y8[2 * k + 1]));
        }
    }
    while samples.len() % 3 != 0 {
        samples.push(0);
    }
    let mut out = Vec::with_capacity(samples.len() / 3 * 4);
    for chunk in samples.chunks_exact(3) {
        let val = if depth10 {
            chunk[0] | (chunk[1] << 10) | (chunk[2] << 20)
        } else {
            (chunk[0] << 2) | (chunk[1] << 12) | (chunk[2] << 22)
        };
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

/// `v210_planar_pack_10_c` oracle: pack `floor(width/6)*6` pixels.
fn oracle_pack_10(y: &[u16], u: &[u16], v: &[u16], width: usize) -> Vec<u8> {
    oracle_pack_stream(y, u, v, width / 6 * 6, true)
}

/// `v210_planar_pack_8_c` oracle: pack `floor(width/12)*12` pixels.
fn oracle_pack_8(y: &[u8], u: &[u8], v: &[u8], width: usize) -> Vec<u8> {
    let y16: Vec<u16> = y.iter().map(|&x| x as u16).collect();
    let u16v: Vec<u16> = u.iter().map(|&x| x as u16).collect();
    let v16v: Vec<u16> = v.iter().map(|&x| x as u16).collect();
    oracle_pack_stream(&y16, &u16v, &v16v, width / 12 * 12, false)
}

/// One full `v210_template.c` DEPTH=10 row (even width): packed words
/// followed by zero `line_padding`, total `FFALIGN(width,48)*8/3` bytes.
fn oracle_enc_row_10(y: &[u16], u: &[u16], v: &[u16], width: usize) -> Vec<u8> {
    let stride = width.div_ceil(48) * 48 * 8 / 3;
    let mut out = vec![0u8; stride];
    let packed = oracle_pack_stream(y, u, v, width, true);
    out[..packed.len()].copy_from_slice(&packed);
    out
}

/// One full `v210_template.c` DEPTH=8 row (even width).
fn oracle_enc_row_8(y: &[u8], u: &[u8], v: &[u8], width: usize) -> Vec<u8> {
    let stride = width.div_ceil(48) * 48 * 8 / 3;
    let mut out = vec![0u8; stride];
    let y16: Vec<u16> = y.iter().map(|&x| x as u16).collect();
    let u16v: Vec<u16> = u.iter().map(|&x| x as u16).collect();
    let v16v: Vec<u16> = v.iter().map(|&x| x as u16).collect();
    let packed = oracle_pack_stream(&y16, &u16v, &v16v, width, false);
    out[..packed.len()].copy_from_slice(&packed);
    out
}

// ---------------------------------------------------------------------------
// canary / garbage helpers
// ---------------------------------------------------------------------------

const CANARY: u16 = 0xA75C;
const CANARY8: u8 = 0x5C;
const PAD: usize = 64;

/// Expected overstore of the AVX2 unpack kernel past the `n` processed
/// pixels: (y u16 count, u/v u16 count).  The asm's `pshufb` zeroing
/// fills those lanes with zero.
fn avx2_unpack_overstore(width: usize) -> (usize, usize) {
    let n12 = width / 12;
    let rem = width % 12;
    if rem >= 6 {
        (2, 1) // final step is the SSSE3 remainder chunk
    } else if n12 > 0 {
        (4, 2) // final step is an AVX2 chunk
    } else {
        (0, 0)
    }
}

/// Expected overstore of the SSSE3 unpack kernel.
fn ssse3_unpack_overstore(width: usize) -> (usize, usize) {
    if width / 6 > 0 {
        (2, 1)
    } else {
        (0, 0)
    }
}

fn check_canary_u16(buf: &[u16], valid: usize, garbage: usize, tag: &str) {
    for (i, &x) in buf.iter().enumerate() {
        if i < valid {
            continue;
        }
        if i < valid + garbage {
            assert_eq!(x, 0, "{tag}: garbage lane {i} not zero");
        } else {
            assert_eq!(x, CANARY, "{tag}: canary lane {i} clobbered");
        }
    }
}

fn check_canary_u8(buf: &[u8], valid: usize, tag: &str) {
    for (i, &x) in buf.iter().enumerate() {
        if i >= valid {
            assert_eq!(x, CANARY8, "{tag}: canary byte {i} clobbered");
        }
    }
}

/// Tolerant variant for the default (unforced) tests: a concurrent
/// forced-flags test can route the dispatch through any ISA level, so the
/// overstore lanes may be zero (SIMD wrote them) or canary (scalar / not
/// written).  Everything past the maximum overstore must be canary.
fn check_canary_u16_tolerant(buf: &[u16], valid: usize, max_garbage: usize, tag: &str) {
    for (i, &x) in buf.iter().enumerate() {
        if i < valid {
            continue;
        }
        if i < valid + max_garbage {
            assert!(
                x == 0 || x == CANARY,
                "{tag}: unexpected lane {i} = {x}"
            );
        } else {
            assert_eq!(x, CANARY, "{tag}: canary lane {i} clobbered");
        }
    }
}

// ---------------------------------------------------------------------------
// unpack differential tests
// ---------------------------------------------------------------------------

fn check_unpack(width: usize, words: &[u32], tag: &str) {
    let src = words_to_bytes(words);
    let n = width / 6 * 6;
    let nc = n / 2;
    let (oy, ou, ov) = oracle_decode(words, n);

    // scalar reference
    let mut ys = vec![CANARY; n + PAD];
    let mut us = vec![CANARY; nc + PAD];
    let mut vs = vec![CANARY; nc + PAD];
    v210_planar_unpack_scalar(&src, &mut ys, &mut us, &mut vs, width);
    assert_eq!(&ys[..n], &oy[..], "{tag}: scalar y width={width}");
    assert_eq!(&us[..nc], &ou[..], "{tag}: scalar u width={width}");
    assert_eq!(&vs[..nc], &ov[..], "{tag}: scalar v width={width}");
    // scalar writes nothing past the processed pixels
    check_canary_u16(&ys, n, 0, &format!("{tag} scalar y width={width}"));
    check_canary_u16(&us, nc, 0, &format!("{tag} scalar u width={width}"));
    check_canary_u16(&vs, nc, 0, &format!("{tag} scalar v width={width}"));

    // dispatched
    let mut yd = vec![CANARY; n + PAD];
    let mut ud = vec![CANARY; nc + PAD];
    let mut vd = vec![CANARY; nc + PAD];
    v210_planar_unpack(&src, &mut yd, &mut ud, &mut vd, width);
    assert_eq!(&yd[..n], &oy[..], "{tag}: dispatch y width={width}");
    assert_eq!(&ud[..nc], &ou[..], "{tag}: dispatch u width={width}");
    assert_eq!(&vd[..nc], &ov[..], "{tag}: dispatch v width={width}");
    // The SIMD overstore lanes are zero (or canary if the concurrent
    // forced-flags test routed us through the scalar path); everything
    // past the maximum overstore is canary.
    check_canary_u16_tolerant(&yd, n, 4, &format!("{tag} dispatch y width={width}"));
    check_canary_u16_tolerant(&ud, nc, 2, &format!("{tag} dispatch u width={width}"));
    check_canary_u16_tolerant(&vd, nc, 2, &format!("{tag} dispatch v width={width}"));
}

const WIDTHS_SMALL: &[usize] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 47, 48, 49, 59, 60, 61, 71, 72,
    73, 95, 96, 97, 100, 119, 120, 121, 143, 144, 145, 191, 192, 193, 240, 241, 287, 288, 289,
    300,
];

#[test]
fn unpack_width_sweep_random() {
    for &width in WIDTHS_SMALL {
        let nwords = width.div_ceil(3) * 2 + 8;
        for seed in [0u32, 1, 7, 99, 0xDEAD_BEEF, 0x1234_5678] {
            let words = lcg_words(nwords, seed ^ width as u32);
            check_unpack(width, &words, "random");
        }
    }
}

#[test]
fn unpack_edge_patterns() {
    for &width in WIDTHS_SMALL {
        let nwords = width.div_ceil(3) * 2 + 8;
        let patterns: Vec<Vec<u32>> = vec![
            vec![0; nwords],
            vec![0xFFFF_FFFF; nwords],
            vec![0x3FF; nwords],
            (0..nwords).map(|i| (i as u32).wrapping_mul(0x9E37_79B9)).collect(),
            (0..nwords).map(|i| if i % 2 == 0 { 0 } else { 0xFFFF_FFFF }).collect(),
            (0..nwords).map(|i| (i as u32) << 20).collect(),
            (0..nwords).map(|i| (i as u32) << 10).collect(),
            (0..nwords).map(|i| (i as u32) & 0x3FF).collect(),
        ];
        for (pi, p) in patterns.iter().enumerate() {
            check_unpack(width, p, &format!("pattern{pi}"));
        }
    }
}

/// Every 10-bit field value at every word/field position of a 24-pixel
/// (8-word) row, with the other fields held at a fixed pattern.
#[test]
fn unpack_exhaustive_field_values() {
    let width = 24usize;
    let nwords = width / 3 * 2;
    let base = lcg_words(nwords, 0xBEEF);
    for wi in 0..nwords {
        for field in 0..3u32 {
            for val in 0..=1023u32 {
                let mut words = base.clone();
                words[wi] = (words[wi] & !(0x3FF << (10 * field))) | (val << (10 * field));
                check_unpack(width, &words, "exhaustive");
            }
        }
    }
}

/// One planted non-zero word at every position (lane-position check).
#[test]
fn unpack_lane_positions() {
    for &width in &[12usize, 24, 36, 48] {
        let nwords = width / 3 * 2 + 4;
        for wi in 0..nwords {
            for val in [0x3FFu32, 0x400, 0x7FFFFFFF, 0xFFFF_FFFF] {
                let mut words = vec![0u32; nwords];
                words[wi] = val;
                check_unpack(width, &words, "lane");
            }
        }
    }
}

/// Unaligned byte starts for `src` and 2-aligned offsets for the planes.
#[test]
fn unpack_unaligned() {
    for &width in &[6usize, 12, 18, 24, 30, 48] {
        let nwords = width / 3 * 2 + 8;
        let words = lcg_words(nwords, 0x1234);
        let src = words_to_bytes(&words);
        let n = width / 6 * 6;
        let nc = n / 2;
        let (oy, ou, ov) = oracle_decode(&words, n);
        for off in [1usize, 3, 7, 15] {
            let mut s = vec![0u8; off + src.len()];
            s[off..].copy_from_slice(&src);
            let mut y = vec![CANARY; n + PAD];
            let mut u = vec![CANARY; nc + PAD];
            let mut v = vec![CANARY; nc + PAD];
            v210_planar_unpack(&s[off..], &mut y, &mut u, &mut v, width);
            assert_eq!(&y[..n], &oy[..], "unaligned off={off} width={width}");
            assert_eq!(&u[..nc], &ou[..], "unaligned off={off} width={width}");
            assert_eq!(&v[..nc], &ov[..], "unaligned off={off} width={width}");
        }
        // plane slices at varying 2-aligned offsets inside a byte buffer
        for off in [0usize, 2, 8, 14, 30] {
            let mut yb = vec![CANARY8; off + (n + PAD) * 2];
            let mut ub = vec![CANARY8; off + (nc + PAD) * 2];
            let mut vb = vec![CANARY8; off + (nc + PAD) * 2];
            {
                let y = unsafe {
                    // SAFETY: `off` is even, so the u16 slice is aligned;
                    // the buffer is large enough for n+PAD u16.
                    core::slice::from_raw_parts_mut(
                        yb.as_mut_ptr().add(off) as *mut u16,
                        n + PAD,
                    )
                };
                let u = unsafe {
                    core::slice::from_raw_parts_mut(
                        ub.as_mut_ptr().add(off) as *mut u16,
                        nc + PAD,
                    )
                };
                let v = unsafe {
                    core::slice::from_raw_parts_mut(
                        vb.as_mut_ptr().add(off) as *mut u16,
                        nc + PAD,
                    )
                };
                v210_planar_unpack(&src, y, u, v, width);
            }
            let ys: Vec<u16> = unsafe {
                // SAFETY: same alignment/length argument as above.
                core::slice::from_raw_parts(yb.as_ptr().add(off) as *const u16, n + PAD).to_vec()
            };
            let us: Vec<u16> = unsafe {
                core::slice::from_raw_parts(ub.as_ptr().add(off) as *const u16, nc + PAD).to_vec()
            };
            let vs: Vec<u16> = unsafe {
                core::slice::from_raw_parts(vb.as_ptr().add(off) as *const u16, nc + PAD).to_vec()
            };
            assert_eq!(&ys[..n], &oy[..], "plane off={off} width={width}");
            assert_eq!(&us[..nc], &ou[..], "plane off={off} width={width}");
            assert_eq!(&vs[..nc], &ov[..], "plane off={off} width={width}");
        }
    }
}

#[test]
fn unpack_large_widths() {
    for &width in &[1920usize, 1921, 1922, 4096, 4097] {
        let nwords = width / 3 * 2 + 8;
        for seed in [0u32, 0xCAFE_BABE] {
            let words = lcg_words(nwords, seed ^ width as u32);
            check_unpack(width, &words, "large");
        }
    }
}

// ---------------------------------------------------------------------------
// decode_row differential tests (full row, all widths, exact canary)
// ---------------------------------------------------------------------------

fn check_decode_row(width: usize, words: &[u32], tag: &str) {
    let src = words_to_bytes(words);
    let nc = width.div_ceil(2);
    let (oy, ou, ov) = oracle_decode(words, width);

    let mut ys = vec![CANARY; width + PAD];
    let mut us = vec![CANARY; nc + PAD];
    let mut vs = vec![CANARY; nc + PAD];
    v210_decode_row_scalar(&src, &mut ys, &mut us, &mut vs, width);
    assert_eq!(&ys[..width], &oy[..], "{tag}: scalar y width={width}");
    assert_eq!(&us[..nc], &ou[..], "{tag}: scalar u width={width}");
    assert_eq!(&vs[..nc], &ov[..], "{tag}: scalar v width={width}");
    check_canary_u16(&ys, width, 0, &format!("{tag} scalar y width={width}"));
    check_canary_u16(&us, nc, 0, &format!("{tag} scalar u width={width}"));
    check_canary_u16(&vs, nc, 0, &format!("{tag} scalar v width={width}"));

    let mut yd = vec![CANARY; width + PAD];
    let mut ud = vec![CANARY; nc + PAD];
    let mut vd = vec![CANARY; nc + PAD];
    v210_decode_row(&src, &mut yd, &mut ud, &mut vd, width);
    assert_eq!(&yd[..width], &oy[..], "{tag}: dispatch y width={width}");
    assert_eq!(&ud[..nc], &ou[..], "{tag}: dispatch u width={width}");
    assert_eq!(&vd[..nc], &ov[..], "{tag}: dispatch v width={width}");
    // decode_row's SIMD overstore is always overwritten by the scalar tail
    check_canary_u16(&yd, width, 0, &format!("{tag} dispatch y width={width}"));
    check_canary_u16(&ud, nc, 0, &format!("{tag} dispatch u width={width}"));
    check_canary_u16(&vd, nc, 0, &format!("{tag} dispatch v width={width}"));
}

#[test]
fn decode_row_all_widths_0_300() {
    for width in 0..=300usize {
        let nwords = width.div_ceil(3) * 2 + 8;
        let words = lcg_words(nwords, width as u32 ^ 0x5555);
        check_decode_row(width, &words, "sweep");
    }
}

#[test]
fn decode_row_edge_and_large() {
    for &width in &[
        0usize, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 17, 18, 19, 23, 24, 25, 47, 48, 49, 95, 96, 97,
        191, 192, 193, 287, 288, 289, 1920, 1921, 4096,
    ] {
        let nwords = width.div_ceil(3) * 2 + 8;
        for seed in [0u32, 3, 0xDEAD_BEEF] {
            let words = lcg_words(nwords, seed ^ width as u32);
            check_decode_row(width, &words, "edge");
        }
    }
}

#[test]
fn decode_row_unaligned() {
    for width in [1usize, 5, 6, 7, 12, 13, 18, 24, 25, 48, 49] {
        let nwords = width.div_ceil(3) * 2 + 8;
        let words = lcg_words(nwords, 0xABCD);
        let src = words_to_bytes(&words);
        let nc = width.div_ceil(2);
        let (oy, ou, ov) = oracle_decode(&words, width);
        for off in [1usize, 3, 7, 15] {
            let mut s = vec![0u8; off + src.len()];
            s[off..].copy_from_slice(&src);
            let mut y = vec![CANARY; width + PAD];
            let mut u = vec![CANARY; nc + PAD];
            let mut v = vec![CANARY; nc + PAD];
            v210_decode_row(&s[off..], &mut y, &mut u, &mut v, width);
            assert_eq!(&y[..width], &oy[..], "unaligned off={off} width={width}");
            assert_eq!(&u[..nc], &ou[..], "unaligned off={off} width={width}");
            assert_eq!(&v[..nc], &ov[..], "unaligned off={off} width={width}");
        }
    }
}

// ---------------------------------------------------------------------------
// pack_10 differential tests
// ---------------------------------------------------------------------------

fn check_pack_10(width: usize, y: &[u16], u: &[u16], v: &[u16], tag: &str) {
    let expected = oracle_pack_10(y, u, v, width);
    let nbytes = expected.len();

    let mut d0 = vec![CANARY8; nbytes + PAD];
    let s0 = v210_planar_pack_10_scalar(y, u, v, &mut d0, width);
    assert_eq!(s0, nbytes, "{tag}: scalar size width={width}");
    assert_eq!(&d0[..nbytes], &expected[..], "{tag}: scalar width={width}");
    check_canary_u8(&d0, nbytes, &format!("{tag} scalar width={width}"));

    let mut d1 = vec![CANARY8; nbytes + PAD];
    let s1 = v210_planar_pack_10(y, u, v, &mut d1, width);
    assert_eq!(s1, nbytes, "{tag}: dispatch size width={width}");
    assert_eq!(&d1[..nbytes], &expected[..], "{tag}: dispatch width={width}");
    check_canary_u8(&d1, nbytes, &format!("{tag} dispatch width={width}"));
}

fn sample_planes_10(width: usize, seed: u32) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let nc = width.div_ceil(2);
    let y = pattern_u16(width + 8, seed);
    let u = pattern_u16(nc + 8, seed ^ 0x1111);
    let v = pattern_u16(nc + 8, seed ^ 0x2222);
    (y, u, v)
}

#[test]
fn pack10_width_sweep_random() {
    for &width in WIDTHS_SMALL {
        let (y, u, v) = sample_planes_10(width, 0x1234);
        check_pack_10(width, &y, &u, &v, "random");
    }
}

#[test]
fn pack10_edge_patterns() {
    for &width in WIDTHS_SMALL {
        let nc = width.div_ceil(2);
        let patterns: Vec<(Vec<u16>, Vec<u16>, Vec<u16>)> = vec![
            (vec![0; width + 8], vec![0; nc + 8], vec![0; nc + 8]),
            (vec![1023; width + 8], vec![1023; nc + 8], vec![1023; nc + 8]),
            (vec![4; width + 8], vec![4; nc + 8], vec![4; nc + 8]),
            (vec![1019; width + 8], vec![1019; nc + 8], vec![1019; nc + 8]),
            (
                (0..width + 8).map(|i| (i as u16) & 0x3FF).collect(),
                (0..nc + 8).map(|i| (i as u16) & 0x3FF).collect(),
                (0..nc + 8).map(|i| (i as u16) & 0x3FF).collect(),
            ),
            (
                (0..width + 8).map(|i| ((i as u16) << 10) | 0x3FF).collect(),
                (0..nc + 8).map(|i| ((i as u16) << 10) | 0x3FF).collect(),
                (0..nc + 8).map(|i| ((i as u16) << 10) | 0x3FF).collect(),
            ),
            (
                (0..width + 8).map(|i| (i as u16) << 12).collect(),
                (0..nc + 8).map(|i| (i as u16) << 12).collect(),
                (0..nc + 8).map(|i| (i as u16) << 12).collect(),
            ),
            (
                vec![0xFFFF; width + 8],
                vec![0xFFFF; nc + 8],
                vec![0xFFFF; nc + 8],
            ),
            (
                vec![0x8000; width + 8],
                vec![0x8000; nc + 8],
                vec![0x8000; nc + 8],
            ),
        ];
        for (pi, (y, u, v)) in patterns.iter().enumerate() {
            check_pack_10(width, y, u, v, &format!("pattern{pi}"));
        }
    }
}

/// Every 10-bit code at every position of a 6-pixel group.
#[test]
fn pack10_exhaustive_valid_values() {
    let width = 6usize;
    let nc = 3usize;
    let base = lcg_words(width + 8, 0x7777);
    let yb: Vec<u16> = base[..width].iter().map(|&x| (x & 0x3FF) as u16).collect();
    let ub: Vec<u16> = base[width..width + nc].iter().map(|&x| (x & 0x3FF) as u16).collect();
    let vb: Vec<u16> = base[width + nc..width + 2 * nc]
        .iter()
        .map(|&x| (x & 0x3FF) as u16)
        .collect();
    for pos in 0..width {
        for val in 0..=1023u16 {
            let mut y = yb.clone();
            y[pos] = val;
            check_pack_10(width, &y, &ub, &vb, "exhaustive-y");
        }
    }
    for pos in 0..nc {
        for val in 0..=1023u16 {
            let mut u = ub.clone();
            u[pos] = val;
            check_pack_10(width, &yb, &u, &vb, "exhaustive-u");
            let mut v = vb.clone();
            v[pos] = val;
            check_pack_10(width, &yb, &ub, &v, "exhaustive-v");
        }
    }
}

/// Every `u16` (the full clip domain, including `>= 0x8000` where upstream's
/// signed `pmaxsw`/`pminsw` would diverge from C) at every position.
#[test]
fn pack10_exhaustive_u16_clip_domain() {
    let width = 6usize;
    let nc = 3usize;
    let base = lcg_words(width + 8, 0x8888);
    let yb: Vec<u16> = base[..width].iter().map(|&x| (x & 0x3FF) as u16).collect();
    let ub: Vec<u16> = base[width..width + nc].iter().map(|&x| (x & 0x3FF) as u16).collect();
    let vb: Vec<u16> = base[width + nc..width + 2 * nc]
        .iter()
        .map(|&x| (x & 0x3FF) as u16)
        .collect();
    for pos in 0..width {
        for val in 0..=65535u16 {
            let mut y = yb.clone();
            y[pos] = val;
            check_pack_10(width, &y, &ub, &vb, "clip-y");
        }
    }
    for pos in 0..nc {
        for val in 0..=65535u16 {
            let mut u = ub.clone();
            u[pos] = val;
            check_pack_10(width, &yb, &u, &vb, "clip-u");
            let mut v = vb.clone();
            v[pos] = val;
            check_pack_10(width, &yb, &ub, &v, "clip-v");
        }
    }
}

/// One planted sample at every position (lane-position check).
#[test]
fn pack10_lane_positions() {
    for &width in &[6usize, 12, 18, 24, 36] {
        let nc = width.div_ceil(2);
        let (yb, ub, vb) = sample_planes_10(width, 0x9999);
        for pos in 0..width {
            let mut y = yb.clone();
            y[pos] = 1019;
            check_pack_10(width, &y, &ub, &vb, "lane-y");
        }
        for pos in 0..nc {
            let mut u = ub.clone();
            u[pos] = 1019;
            check_pack_10(width, &yb, &u, &vb, "lane-u");
            let mut v = vb.clone();
            v[pos] = 1019;
            check_pack_10(width, &yb, &ub, &v, "lane-v");
        }
    }
}

#[test]
fn pack10_unaligned() {
    for &width in &[6usize, 12, 18, 24, 48] {
        let nc = width.div_ceil(2);
        let (y, u, v) = sample_planes_10(width, 0x2468);
        let n = width / 6 * 6;
        let nbytes = n / 6 * 16;
        let expected = oracle_pack_10(&y, &u, &v, width);
        // dst at odd byte offsets
        for off in [1usize, 3, 7, 15] {
            let mut d = vec![CANARY8; off + nbytes + PAD];
            let s = v210_planar_pack_10(&y, &u, &v, &mut d[off..], width);
            assert_eq!(s, nbytes, "dst off={off} width={width}");
            assert_eq!(&d[off..off + nbytes], &expected[..], "dst off={off} width={width}");
            check_canary_u8(&d[..off], 0, &format!("dst pre off={off}"));
            check_canary_u8(&d[off + nbytes..], 0, &format!("dst post off={off}"));
        }
        // plane slices at varying 2-aligned offsets
        for off in [0usize, 2, 8, 14, 30] {
            let mut yb = vec![CANARY8; off + (width + 8) * 2];
            let mut ub = vec![CANARY8; off + (nc + 8) * 2];
            let mut vb = vec![CANARY8; off + (nc + 8) * 2];
            yb[off..off + (width + 8) * 2].copy_from_slice(&bytemuck_u16(&y));
            ub[off..off + (nc + 8) * 2].copy_from_slice(&bytemuck_u16(&u));
            vb[off..off + (nc + 8) * 2].copy_from_slice(&bytemuck_u16(&v));
            let mut d = vec![CANARY8; nbytes + PAD];
            let (ys, us, vs) = unsafe {
                // SAFETY: `off` even â†’ aligned u16 slices, buffers sized above.
                (
                    core::slice::from_raw_parts(yb.as_ptr().add(off) as *const u16, width + 8),
                    core::slice::from_raw_parts(ub.as_ptr().add(off) as *const u16, nc + 8),
                    core::slice::from_raw_parts(vb.as_ptr().add(off) as *const u16, nc + 8),
                )
            };
            let s = v210_planar_pack_10(ys, us, vs, &mut d, width);
            assert_eq!(s, nbytes, "plane off={off} width={width}");
            assert_eq!(&d[..nbytes], &expected[..], "plane off={off} width={width}");
        }
    }
}

/// Raw little-endian bytes of a u16 slice (host is LE).
fn bytemuck_u16(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[test]
fn pack10_large_widths() {
    for &width in &[1920usize, 1921, 4096] {
        let (y, u, v) = sample_planes_10(width, 0x1357);
        check_pack_10(width, &y, &u, &v, "large");
    }
}

// ---------------------------------------------------------------------------
// pack_8 differential tests
// ---------------------------------------------------------------------------

fn check_pack_8(width: usize, y: &[u8], u: &[u8], v: &[u8], tag: &str) {
    let expected = oracle_pack_8(y, u, v, width);
    let nbytes = expected.len();

    let mut d0 = vec![CANARY8; nbytes + PAD];
    let s0 = v210_planar_pack_8_scalar(y, u, v, &mut d0, width);
    assert_eq!(s0, nbytes, "{tag}: scalar size width={width}");
    assert_eq!(&d0[..nbytes], &expected[..], "{tag}: scalar width={width}");
    check_canary_u8(&d0, nbytes, &format!("{tag} scalar width={width}"));

    let mut d1 = vec![CANARY8; nbytes + PAD];
    let s1 = v210_planar_pack_8(y, u, v, &mut d1, width);
    assert_eq!(s1, nbytes, "{tag}: dispatch size width={width}");
    assert_eq!(&d1[..nbytes], &expected[..], "{tag}: dispatch width={width}");
    check_canary_u8(&d1, nbytes, &format!("{tag} dispatch width={width}"));
}

fn sample_planes_8(width: usize, seed: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let nc = width.div_ceil(2);
    let y = pattern_u8(width + 8, seed);
    let u = pattern_u8(nc + 8, seed ^ 0x1111);
    let v = pattern_u8(nc + 8, seed ^ 0x2222);
    (y, u, v)
}

#[test]
fn pack8_width_sweep_random() {
    for &width in WIDTHS_SMALL {
        let (y, u, v) = sample_planes_8(width, 0x4321);
        check_pack_8(width, &y, &u, &v, "random");
    }
}

#[test]
fn pack8_edge_patterns() {
    for &width in WIDTHS_SMALL {
        let nc = width.div_ceil(2);
        let patterns: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = vec![
            (vec![0; width + 8], vec![0; nc + 8], vec![0; nc + 8]),
            (vec![255; width + 8], vec![255; nc + 8], vec![255; nc + 8]),
            (vec![1; width + 8], vec![1; nc + 8], vec![1; nc + 8]),
            (vec![254; width + 8], vec![254; nc + 8], vec![254; nc + 8]),
            (
                (0..width + 8).map(|i| i as u8).collect(),
                (0..nc + 8).map(|i| i as u8).collect(),
                (0..nc + 8).map(|i| i as u8).collect(),
            ),
            (
                (0..width + 8).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
                (0..nc + 8).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
                (0..nc + 8).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
            ),
        ];
        for (pi, (y, u, v)) in patterns.iter().enumerate() {
            check_pack_8(width, y, u, v, &format!("pattern{pi}"));
        }
    }
}

/// Every `u8` at every position of a 12-pixel group.
#[test]
fn pack8_exhaustive_values() {
    let width = 12usize;
    let nc = 6usize;
    let base = pattern_u8(width + 2 * nc + 8, 0x5678);
    let yb = base[..width].to_vec();
    let ub = base[width..width + nc].to_vec();
    let vb = base[width + nc..width + 2 * nc].to_vec();
    for pos in 0..width {
        for val in 0..=255u8 {
            let mut y = yb.clone();
            y[pos] = val;
            check_pack_8(width, &y, &ub, &vb, "exhaustive-y");
        }
    }
    for pos in 0..nc {
        for val in 0..=255u8 {
            let mut u = ub.clone();
            u[pos] = val;
            check_pack_8(width, &yb, &u, &vb, "exhaustive-u");
            let mut v = vb.clone();
            v[pos] = val;
            check_pack_8(width, &yb, &ub, &v, "exhaustive-v");
        }
    }
}

#[test]
fn pack8_lane_positions() {
    for &width in &[12usize, 24, 36, 48] {
        let nc = width.div_ceil(2);
        let (yb, ub, vb) = sample_planes_8(width, 0xAAAA);
        for pos in 0..width {
            let mut y = yb.clone();
            y[pos] = 254;
            check_pack_8(width, &y, &ub, &vb, "lane-y");
        }
        for pos in 0..nc {
            let mut u = ub.clone();
            u[pos] = 254;
            check_pack_8(width, &yb, &u, &vb, "lane-u");
            let mut v = vb.clone();
            v[pos] = 254;
            check_pack_8(width, &yb, &ub, &v, "lane-v");
        }
    }
}

#[test]
fn pack8_unaligned() {
    for &width in &[12usize, 24, 48] {
        let nc = width.div_ceil(2);
        let (y, u, v) = sample_planes_8(width, 0x3333);
        let nbytes = width / 12 * 32;
        let expected = oracle_pack_8(&y, &u, &v, width);
        for off in [1usize, 3, 7, 15] {
            let mut d = vec![CANARY8; off + nbytes + PAD];
            let s = v210_planar_pack_8(&y, &u, &v, &mut d[off..], width);
            assert_eq!(s, nbytes, "dst off={off} width={width}");
            assert_eq!(&d[off..off + nbytes], &expected[..], "dst off={off} width={width}");
        }
        for off in [0usize, 2, 8, 14, 30] {
            let mut yb = vec![CANARY8; off + width + 8];
            let mut ub = vec![CANARY8; off + nc + 8];
            let mut vb = vec![CANARY8; off + nc + 8];
            yb[off..off + width + 8].copy_from_slice(&y);
            ub[off..off + nc + 8].copy_from_slice(&u);
            vb[off..off + nc + 8].copy_from_slice(&v);
            let mut d = vec![CANARY8; nbytes + PAD];
            let s = v210_planar_pack_8(
                &yb[off..off + width + 8],
                &ub[off..off + nc + 8],
                &vb[off..off + nc + 8],
                &mut d,
                width,
            );
            assert_eq!(s, nbytes, "plane off={off} width={width}");
            assert_eq!(&d[..nbytes], &expected[..], "plane off={off} width={width}");
        }
    }
}

#[test]
fn pack8_large_widths() {
    for &width in &[1920usize, 1921, 4096] {
        let (y, u, v) = sample_planes_8(width, 0x2468);
        check_pack_8(width, &y, &u, &v, "large");
    }
}

// ---------------------------------------------------------------------------
// full-row encoder differential tests
// ---------------------------------------------------------------------------

fn check_enc_row_10(width: usize, y: &[u16], u: &[u16], v: &[u16], tag: &str) {
    let stride = width.div_ceil(48) * 48 * 8 / 3;
    let mut d0 = vec![CANARY8; stride + PAD];
    v210_enc_row_10_scalar(y, u, v, &mut d0, width);
    let mut d1 = vec![CANARY8; stride + PAD];
    v210_enc_row_10(y, u, v, &mut d1, width);
    if width % 2 == 0 {
        let expected = oracle_enc_row_10(y, u, v, width);
        assert_eq!(&d0[..stride], &expected[..], "{tag}: scalar width={width}");
        assert_eq!(&d1[..stride], &expected[..], "{tag}: dispatch width={width}");
    } else {
        // odd widths are rejected by encode_init; still require the
        // dispatched path to be bit-identical to the scalar C port.
        assert_eq!(&d0[..stride], &d1[..stride], "{tag}: odd width={width}");
    }
    check_canary_u8(&d0, stride, &format!("{tag} scalar width={width}"));
    check_canary_u8(&d1, stride, &format!("{tag} dispatch width={width}"));
}

fn check_enc_row_8(width: usize, y: &[u8], u: &[u8], v: &[u8], tag: &str) {
    let stride = width.div_ceil(48) * 48 * 8 / 3;
    let mut d0 = vec![CANARY8; stride + PAD];
    v210_enc_row_8_scalar(y, u, v, &mut d0, width);
    let mut d1 = vec![CANARY8; stride + PAD];
    v210_enc_row_8(y, u, v, &mut d1, width);
    if width % 2 == 0 {
        let expected = oracle_enc_row_8(y, u, v, width);
        assert_eq!(&d0[..stride], &expected[..], "{tag}: scalar width={width}");
        assert_eq!(&d1[..stride], &expected[..], "{tag}: dispatch width={width}");
    } else {
        assert_eq!(&d0[..stride], &d1[..stride], "{tag}: odd width={width}");
    }
    check_canary_u8(&d0, stride, &format!("{tag} scalar width={width}"));
    check_canary_u8(&d1, stride, &format!("{tag} dispatch width={width}"));
}

#[test]
fn enc_row10_all_widths() {
    for width in 0..=300usize {
        let nc = width.div_ceil(2);
        let mut y = pattern_u16(width + 8, width as u32 ^ 0x1111);
        let mut u = pattern_u16(nc + 8, width as u32 ^ 0x2222);
        let mut v = pattern_u16(nc + 8, width as u32 ^ 0x3333);
        for x in y.iter_mut().chain(u.iter_mut()).chain(v.iter_mut()) {
            *x = (*x % 1016) + 4;
        }
        check_enc_row_10(width, &y, &u, &v, "sweep");
    }
}

#[test]
fn enc_row8_all_widths() {
    for width in 0..=300usize {
        let nc = width.div_ceil(2);
        let y = pattern_u8(width + 8, width as u32 ^ 0x4444);
        let u = pattern_u8(nc + 8, width as u32 ^ 0x5555);
        let v = pattern_u8(nc + 8, width as u32 ^ 0x6666);
        check_enc_row_8(width, &y, &u, &v, "sweep");
    }
}

#[test]
fn enc_row10_edge_and_large() {
    for &width in &[
        0usize, 2, 4, 6, 8, 10, 12, 14, 16, 46, 48, 50, 94, 96, 98, 190, 192, 194, 1920, 1922,
        4096,
    ] {
        let nc = width / 2;
        let mut y = pattern_u16(width + 8, width as u32 ^ 0x7777);
        let mut u = pattern_u16(nc + 8, width as u32 ^ 0x8888);
        let mut v = pattern_u16(nc + 8, width as u32 ^ 0x9999);
        for x in y.iter_mut().chain(u.iter_mut()).chain(v.iter_mut()) {
            *x = (*x % 1016) + 4;
        }
        check_enc_row_10(width, &y, &u, &v, "edge");
    }
}

#[test]
fn enc_row8_edge_and_large() {
    for &width in &[
        0usize, 2, 4, 6, 8, 10, 12, 14, 16, 46, 48, 50, 94, 96, 98, 190, 192, 194, 1920, 1922,
        4096,
    ] {
        let nc = width / 2;
        let y = pattern_u8(width + 8, width as u32 ^ 0xAAAA);
        let u = pattern_u8(nc + 8, width as u32 ^ 0xBBBB);
        let v = pattern_u8(nc + 8, width as u32 ^ 0xCCCC);
        check_enc_row_8(width, &y, &u, &v, "edge");
    }
}

#[test]
fn enc_row10_unaligned() {
    for width in [2usize, 6, 8, 12, 14, 18, 24, 26, 48, 50] {
        let nc = width / 2;
        let mut y = pattern_u16(width + 8, 0x1357);
        let mut u = pattern_u16(nc + 8, 0x2468);
        let mut v = pattern_u16(nc + 8, 0x3579);
        for x in y.iter_mut().chain(u.iter_mut()).chain(v.iter_mut()) {
            *x = (*x % 1016) + 4;
        }
        let stride = width.div_ceil(48) * 48 * 8 / 3;
        let expected = oracle_enc_row_10(&y, &u, &v, width);
        for off in [1usize, 3, 7, 15] {
            let mut d = vec![CANARY8; off + stride + PAD];
            v210_enc_row_10(&y, &u, &v, &mut d[off..], width);
            assert_eq!(&d[off..off + stride], &expected[..], "dst off={off} width={width}");
        }
    }
}

// ---------------------------------------------------------------------------
// round-trip: pack then unpack must recover the valid-domain samples
// ---------------------------------------------------------------------------

#[test]
fn roundtrip_10() {
    for &width in &[6usize, 12, 18, 24, 30, 48, 96, 192, 1920] {
        let nc = width / 2;
        let mut y = pattern_u16(width + 8, width as u32 ^ 0xF00D);
        let mut u = pattern_u16(nc + 8, width as u32 ^ 0xBEEF);
        let mut v = pattern_u16(nc + 8, width as u32 ^ 0xCAFE);
        for x in y.iter_mut().chain(u.iter_mut()).chain(v.iter_mut()) {
            *x = (*x % 1016) + 4;
        }
        let mut dst = vec![0u8; width / 6 * 16 + 64];
        let d = v210_planar_pack_10(&y, &u, &v, &mut dst, width);
        let mut y2 = vec![0u16; width + 8];
        let mut u2 = vec![0u16; nc + 8];
        let mut v2 = vec![0u16; nc + 8];
        v210_planar_unpack(&dst[..d], &mut y2, &mut u2, &mut v2, width);
        assert_eq!(&y2[..width], &y[..width], "roundtrip y width={width}");
        assert_eq!(&u2[..nc], &u[..nc], "roundtrip u width={width}");
        assert_eq!(&v2[..nc], &v[..nc], "roundtrip v width={width}");
    }
}

#[test]
fn roundtrip_8() {
    // The 8-bit V210 format stores each sample in a 10-bit field shifted
    // left by 2 (and CLIPped to [1, 254]), so unpacking recovers
    // `clamp(sample, 1, 254) << 2`.
    fn expect(x: u8) -> u16 {
        ((x as u32).clamp(1, 254) as u16) << 2
    }
    for &width in &[12usize, 24, 48, 96, 192, 1920] {
        let nc = width / 2;
        let y = pattern_u8(width + 8, width as u32 ^ 0x1234);
        let u = pattern_u8(nc + 8, width as u32 ^ 0x5678);
        let v = pattern_u8(nc + 8, width as u32 ^ 0x9ABC);
        let mut dst = vec![0u8; width / 12 * 32 + 64];
        let d = v210_planar_pack_8(&y, &u, &v, &mut dst, width);
        let mut y2 = vec![0u16; width + 8];
        let mut u2 = vec![0u16; nc + 8];
        let mut v2 = vec![0u16; nc + 8];
        v210_planar_unpack(&dst[..d], &mut y2, &mut u2, &mut v2, width);
        for i in 0..width {
            assert_eq!(y2[i], expect(y[i]), "roundtrip8 y width={width} i={i}");
        }
        for i in 0..nc {
            assert_eq!(u2[i], expect(u[i]), "roundtrip8 u width={width} i={i}");
            assert_eq!(v2[i], expect(v[i]), "roundtrip8 v width={width} i={i}");
        }
    }
}

/// Full-row encode then full-row decode must recover the frame.
#[test]
fn roundtrip_rows() {
    for &width in &[2usize, 6, 12, 18, 24, 48, 96, 192, 1920] {
        let nc = width / 2;
        let mut y = pattern_u16(width + 8, width as u32 ^ 0xDEAD);
        let mut u = pattern_u16(nc + 8, width as u32 ^ 0xBEEF);
        let mut v = pattern_u16(nc + 8, width as u32 ^ 0xFACE);
        for x in y.iter_mut().chain(u.iter_mut()).chain(v.iter_mut()) {
            *x = (*x % 1016) + 4;
        }
        let stride = width.div_ceil(48) * 48 * 8 / 3;
        let mut dst = vec![0u8; stride + 64];
        v210_enc_row_10(&y, &u, &v, &mut dst, width);
        let mut y2 = vec![0u16; width + 8];
        let mut u2 = vec![0u16; nc + 8];
        let mut v2 = vec![0u16; nc + 8];
        v210_decode_row(&dst, &mut y2, &mut u2, &mut v2, width);
        assert_eq!(&y2[..width], &y[..width], "roundtrip_rows y width={width}");
        assert_eq!(&u2[..nc], &u[..nc], "roundtrip_rows u width={width}");
        assert_eq!(&v2[..nc], &v[..nc], "roundtrip_rows v width={width}");
    }
}

// ---------------------------------------------------------------------------
// forced CPU-flag dispatch (single test: mutates global force/mask)
// ---------------------------------------------------------------------------

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn dispatch_forced_flags_paths() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
        AV_CPU_FLAG_SSE, AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSSE3,
    };
    // Serial: this test mutates the global CPU-flag force/mask. Other tests
    // in this binary only *read* the flags (via dispatch), so a concurrent
    // forced level can only route them through a different (still correct)
    // path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 4] = [
        (0, "scalar-only"),
        (AV_CPU_FLAG_SSE | AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE | AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3, "ssse3"),
        (
            AV_CPU_FLAG_SSE | AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_AVX2,
            "avx2",
        ),
    ];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        let ctx = format!("forced {name}");
        for &width in &[0usize, 1, 5, 6, 7, 11, 12, 13, 17, 18, 19, 24, 25, 36, 48, 49, 100, 192] {
            let nwords = width.div_ceil(3) * 2 + 8;
            let words = lcg_words(nwords, width as u32 ^ 0xFEED);
            let src = words_to_bytes(&words);
            let n = width / 6 * 6;
            let nc = n / 2;
            let (oy, ou, ov) = oracle_decode(&words, n);

            let mut ys = vec![CANARY; n + PAD];
            let mut us = vec![CANARY; nc + PAD];
            let mut vs = vec![CANARY; nc + PAD];
            v210_planar_unpack_scalar(&src, &mut ys, &mut us, &mut vs, width);
            assert_eq!(&ys[..n], &oy[..], "{} scalar y width={width}", ctx);
            assert_eq!(&us[..nc], &ou[..], "{} scalar u width={width}", ctx);
            assert_eq!(&vs[..nc], &ov[..], "{} scalar v width={width}", ctx);

            let mut yd = vec![CANARY; n + PAD];
            let mut ud = vec![CANARY; nc + PAD];
            let mut vd = vec![CANARY; nc + PAD];
            v210_planar_unpack(&src, &mut yd, &mut ud, &mut vd, width);
            assert_eq!(&yd[..n], &oy[..], "{} dispatch y width={width}", ctx);
            assert_eq!(&ud[..nc], &ou[..], "{} dispatch u width={width}", ctx);
            assert_eq!(&vd[..nc], &ov[..], "{} dispatch v width={width}", ctx);
            // exact overstore for the path this level selects
            let (gy, gu) = if flags & AV_CPU_FLAG_AVX2 != 0
                && std::is_x86_feature_detected!("avx2")
            {
                avx2_unpack_overstore(width)
            } else if flags & AV_CPU_FLAG_SSSE3 != 0
                && std::is_x86_feature_detected!("ssse3")
            {
                ssse3_unpack_overstore(width)
            } else {
                (0, 0)
            };
            check_canary_u16(&yd, n, gy, &format!("{} y width={width}", ctx));
            check_canary_u16(&ud, nc, gu, &format!("{} u width={width}", ctx));
            check_canary_u16(&vd, nc, gu, &format!("{} v width={width}", ctx));

            // decode_row (full row, exact canary at every level)
            let ncw = width.div_ceil(2);
            let (oyw, ouw, ovw) = oracle_decode(&words, width);
            let mut yw = vec![CANARY; width + PAD];
            let mut uw = vec![CANARY; ncw + PAD];
            let mut vw = vec![CANARY; ncw + PAD];
            v210_decode_row(&src, &mut yw, &mut uw, &mut vw, width);
            assert_eq!(&yw[..width], &oyw[..], "{} decode_row y width={width}", ctx);
            assert_eq!(&uw[..ncw], &ouw[..], "{} decode_row u width={width}", ctx);
            assert_eq!(&vw[..ncw], &ovw[..], "{} decode_row v width={width}", ctx);
            check_canary_u16(&yw, width, 0, &format!("{} decode_row y width={width}", ctx));
            check_canary_u16(&uw, ncw, 0, &format!("{} decode_row u width={width}", ctx));
            check_canary_u16(&vw, ncw, 0, &format!("{} decode_row v width={width}", ctx));

            // pack_10
            let yp = pattern_u16(width + 8, width as u32 ^ 0x1111);
            let up = pattern_u16(nc + 8, width as u32 ^ 0x2222);
            let vp = pattern_u16(nc + 8, width as u32 ^ 0x3333);
            let expected = oracle_pack_10(&yp, &up, &vp, width);
            let nbytes = expected.len();
            let mut d0 = vec![CANARY8; nbytes + PAD];
            let s0 = v210_planar_pack_10_scalar(&yp, &up, &vp, &mut d0, width);
            let mut d1 = vec![CANARY8; nbytes + PAD];
            let s1 = v210_planar_pack_10(&yp, &up, &vp, &mut d1, width);
            assert_eq!(s0, nbytes, "{} pack10 scalar size width={width}", ctx);
            assert_eq!(s1, nbytes, "{} pack10 dispatch size width={width}", ctx);
            assert_eq!(&d0[..nbytes], &expected[..], "{} pack10 scalar width={width}", ctx);
            assert_eq!(&d1[..nbytes], &expected[..], "{} pack10 dispatch width={width}", ctx);
            check_canary_u8(&d0, nbytes, &format!("{} pack10 scalar width={width}", ctx));
            check_canary_u8(&d1, nbytes, &format!("{} pack10 dispatch width={width}", ctx));

            // pack_8
            let y8 = pattern_u8(width + 8, width as u32 ^ 0x4444);
            let u8v = pattern_u8(nc + 8, width as u32 ^ 0x5555);
            let v8v = pattern_u8(nc + 8, width as u32 ^ 0x6666);
            let expected8 = oracle_pack_8(&y8, &u8v, &v8v, width);
            let nbytes8 = expected8.len();
            let mut e0 = vec![CANARY8; nbytes8 + PAD];
            let t0 = v210_planar_pack_8_scalar(&y8, &u8v, &v8v, &mut e0, width);
            let mut e1 = vec![CANARY8; nbytes8 + PAD];
            let t1 = v210_planar_pack_8(&y8, &u8v, &v8v, &mut e1, width);
            assert_eq!(t0, nbytes8, "{} pack8 scalar size width={width}", ctx);
            assert_eq!(t1, nbytes8, "{} pack8 dispatch size width={width}", ctx);
            assert_eq!(&e0[..nbytes8], &expected8[..], "{} pack8 scalar width={width}", ctx);
            assert_eq!(&e1[..nbytes8], &expected8[..], "{} pack8 dispatch width={width}", ctx);
            check_canary_u8(&e0, nbytes8, &format!("{} pack8 scalar width={width}", ctx));
            check_canary_u8(&e1, nbytes8, &format!("{} pack8 dispatch width={width}", ctx));

            // full rows
            let stride = width.div_ceil(48) * 48 * 8 / 3;
            let mut r0 = vec![CANARY8; stride + PAD];
            let mut r1 = vec![CANARY8; stride + PAD];
            v210_enc_row_10_scalar(&yp, &up, &vp, &mut r0, width);
            v210_enc_row_10(&yp, &up, &vp, &mut r1, width);
            assert_eq!(&r0[..stride], &r1[..stride], "{} enc_row10 width={width}", ctx);
            check_canary_u8(&r0, stride, &format!("{} enc_row10 scalar width={width}", ctx));
            check_canary_u8(&r1, stride, &format!("{} enc_row10 dispatch width={width}", ctx));
            let mut r80 = vec![CANARY8; stride + PAD];
            let mut r81 = vec![CANARY8; stride + PAD];
            v210_enc_row_8_scalar(&y8, &u8v, &v8v, &mut r80, width);
            v210_enc_row_8(&y8, &u8v, &v8v, &mut r81, width);
            assert_eq!(&r80[..stride], &r81[..stride], "{} enc_row8 width={width}", ctx);
            check_canary_u8(&r80, stride, &format!("{} enc_row8 scalar width={width}", ctx));
            check_canary_u8(&r81, stride, &format!("{} enc_row8 dispatch width={width}", ctx));
        }
    }
}

// ---------------------------------------------------------------------------
// dispatch status
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[test]
fn dispatch_status() {
    let avx2 = rustmpeg_simd::dispatch::has_avx2() && std::is_x86_feature_detected!("avx2");
    let ssse3 = rustmpeg_simd::dispatch::has_ssse3() && std::is_x86_feature_detected!("ssse3");
    eprintln!(
        "rustmpeg-simd v210: AVX2 dispatch active = {avx2}, SSSE3 = {ssse3}"
    );
    if rustmpeg_simd::dispatch::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2"));
    }
    if rustmpeg_simd::dispatch::has_ssse3() {
        assert!(std::is_x86_feature_detected!("ssse3"));
    }
}


