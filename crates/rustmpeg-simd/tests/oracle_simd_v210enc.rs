//! Exhaustive differential oracle for `rustmpeg_simd::v210enc`.
//!
//! Oracle: independent literal transcriptions of the C reference
//! (FFmpeg release/9.1):
//!
//! - `v210_planar_pack_10_c` / `v210_planar_pack_8_c`
//!   (`libavcodec/v210enc_init.h`) -> [`c_pack_10`] / [`c_pack_8`]
//! - `v210_enc_10` / `v210_enc_8` (`libavcodec/v210_template.c`,
//!   instantiated by `libavcodec/v210enc.c`) -> [`c_v210_enc_10`] /
//!   [`c_v210_enc_8`]
//!
//! Every SIMD path (SSSE3 / AVX2 = the literal `libavcodec/x86/v210enc.asm`
//! translations), the runtime-dispatched entry points and the scalar
//! fallbacks are compared against those oracles over:
//!
//! - every width 0..=300 (all remainders mod 6 / mod 12, the "all tails"
//!   edge cases) plus large widths,
//! - lane-position checks: one distinctive sample planted at every Y and
//!   chroma position,
//! - exhaustive small domains: all 1024 10-bit values at every position,
//!   all 256 8-bit values at every position, all 65536 `u16` values at
//!   the first position,
//! - boundary values around the studio-range clips (4/1019 and 1/254),
//! - edge patterns (all-zero, all-ones, ramps, checkerboards, random),
//! - canary bytes around the source planes and the destination buffer,
//!   proving no write leaves the requested range and the source is never
//!   modified,
//! - unaligned source/destination offsets,
//! - full-frame drivers: widths x heights x strides x sample factors,
//!   line padding, plane offsets,
//! - the util CPU-flag mask forcing the scalar C path (dispatch parity).

// Byte-exact DSP tests inherently cast between u8/u16/u32 and drive index
// loops; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::similar_names,
    clippy::single_element_loop,
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::type_complexity,
    clippy::wildcard_imports,
    clippy::missing_safety_doc,
    clippy::missing_const_for_fn,
    clippy::must_use_candidate,
    clippy::unnecessary_wraps,
    clippy::items_after_statements,
    clippy::needless_pass_by_value,
    clippy::return_self_not_must_use,
    clippy::struct_excessive_bools,
    clippy::many_single_char_names,
    clippy::implicit_hasher,
    clippy::default_trait_access,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::cast_ptr_alignment,
    clippy::too_many_lines,
    clippy::unused_self
)]

use rustmpeg_simd::dispatch::{has_avx2, has_ssse3};
use rustmpeg_simd::v210enc::{
    v210_enc_10, v210_enc_10_scalar, v210_enc_8, v210_enc_8_scalar, v210_enc_strides,
    v210_planar_pack_10, v210_planar_pack_10_c, v210_planar_pack_8, v210_planar_pack_8_c,
    v210_sample_factor_10, v210_sample_factor_8, BLOCK_10, BLOCK_10_BYTES, BLOCK_8,
    BLOCK_8_BYTES, MAX_10, MAX_8, MIN_10, MIN_8,
};

#[cfg(target_arch = "x86_64")]
use rustmpeg_simd::v210enc::{
    v210_planar_pack_10_avx2 as pack10_avx2, v210_planar_pack_10_ssse3 as pack10_ssse3,
    v210_planar_pack_8_avx2 as pack8_avx2, v210_planar_pack_8_ssse3 as pack8_ssse3,
};

const CANARY: u8 = 0xA5;

// ---------------------------------------------------------------- independent C oracles

/// `av_clip(v, 1<<(depth-8), (1<<depth)-(1<<(depth-8))-1)` for depth 10.
fn c_clip10(v: u16) -> u32 {
    // CLIP(v, 10) = av_clip(v, 4, 1019)
    if v < 4 {
        4
    } else if v > 1019 {
        1019
    } else {
        v as u32
    }
}

/// `CLIP(v, 8)` = `av_clip(v, 1, 254)`.
fn c_clip8(v: u8) -> u32 {
    if v < 1 {
        1
    } else if v > 254 {
        254
    } else {
        v as u32
    }
}

/// `WRITE_PIXELS(a, b, c, depth)` with `AV_WL32(dst, val); dst += 4;`.
fn c_write(dst: &mut [u8], off: &mut usize, a: u32, b: u32, c: u32, depth: u32) {
    let val = (a << (10 - depth)) | (b << (20 - depth)) | (c << (30 - depth));
    dst[*off..*off + 4].copy_from_slice(&val.to_le_bytes());
    *off += 4;
}

/// Literal `v210_planar_pack_10_c` (libavcodec/v210enc_init.h).
fn c_pack_10(y: &[u16], u: &[u16], v: &[u16], dst: &mut [u8], width: usize) {
    let width = width as isize;
    let mut i: isize = 0;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut di = 0usize;
    while i < width - 5 {
        c_write(dst, &mut di, c_clip10(u[ui]), c_clip10(y[yi]), c_clip10(v[vi]), 10);
        ui += 1;
        yi += 1;
        vi += 1;
        c_write(
            dst,
            &mut di,
            c_clip10(y[yi]),
            c_clip10(u[ui]),
            c_clip10(y[yi + 1]),
            10,
        );
        yi += 2;
        ui += 1;
        c_write(
            dst,
            &mut di,
            c_clip10(v[vi]),
            c_clip10(y[yi]),
            c_clip10(u[ui]),
            10,
        );
        vi += 1;
        yi += 1;
        ui += 1;
        c_write(
            dst,
            &mut di,
            c_clip10(y[yi]),
            c_clip10(v[vi]),
            c_clip10(y[yi + 1]),
            10,
        );
        yi += 2;
        vi += 1;
        i += 6;
    }
}

/// Literal `v210_planar_pack_8_c` (libavcodec/v210enc_init.h).
fn c_pack_8(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], width: usize) {
    let width = width as isize;
    let mut i: isize = 0;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut di = 0usize;
    while i < width - 11 {
        c_write(dst, &mut di, c_clip8(u[ui]), c_clip8(y[yi]), c_clip8(v[vi]), 8);
        ui += 1;
        yi += 1;
        vi += 1;
        c_write(
            dst,
            &mut di,
            c_clip8(y[yi]),
            c_clip8(u[ui]),
            c_clip8(y[yi + 1]),
            8,
        );
        yi += 2;
        ui += 1;
        c_write(
            dst,
            &mut di,
            c_clip8(v[vi]),
            c_clip8(y[yi]),
            c_clip8(u[ui]),
            8,
        );
        vi += 1;
        yi += 1;
        ui += 1;
        c_write(
            dst,
            &mut di,
            c_clip8(y[yi]),
            c_clip8(v[vi]),
            c_clip8(y[yi + 1]),
            8,
        );
        yi += 2;
        vi += 1;
        c_write(dst, &mut di, c_clip8(u[ui]), c_clip8(y[yi]), c_clip8(v[vi]), 8);
        ui += 1;
        yi += 1;
        vi += 1;
        c_write(
            dst,
            &mut di,
            c_clip8(y[yi]),
            c_clip8(u[ui]),
            c_clip8(y[yi + 1]),
            8,
        );
        yi += 2;
        ui += 1;
        c_write(
            dst,
            &mut di,
            c_clip8(v[vi]),
            c_clip8(y[yi]),
            c_clip8(u[ui]),
            8,
        );
        vi += 1;
        yi += 1;
        ui += 1;
        c_write(
            dst,
            &mut di,
            c_clip8(y[yi]),
            c_clip8(v[vi]),
            c_clip8(y[yi + 1]),
            8,
        );
        yi += 2;
        vi += 1;
        i += 12;
    }
}

/// Literal `v210_enc_10` (libavcodec/v210_template.c, DEPTH 10).
#[allow(clippy::too_many_arguments)]
fn c_v210_enc_10(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    sample_factor: usize,
) -> usize {
    let aligned_width = ((width + 47) / 48) * 48;
    let stride = aligned_width * 8 / 3;
    let line_padding = stride - ((width * 8 + 11) / 12) * 4;
    let sample_size = 6 * sample_factor;
    let sample_w = width / sample_size;
    let width_i = width as isize;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut di = 0usize;
    for _ in 0..height {
        let w = sample_w * sample_size;
        c_pack_10(
            &y[yi..yi + w],
            &u[ui..ui + (w >> 1)],
            &v[vi..vi + (w >> 1)],
            &mut dst[di..],
            w,
        );
        yi += w;
        ui += w >> 1;
        vi += w >> 1;
        di += sample_w * 16 * sample_factor;

        let mut ww = w as isize;
        let mut val: u32 = 0;
        while ww < width_i - 5 {
            c_write(dst, &mut di, c_clip10(u[ui]), c_clip10(y[yi]), c_clip10(v[vi]), 10);
            ui += 1;
            yi += 1;
            vi += 1;
            c_write(dst, &mut di, c_clip10(y[yi]), c_clip10(u[ui]), c_clip10(y[yi + 1]), 10);
            yi += 2;
            ui += 1;
            c_write(dst, &mut di, c_clip10(v[vi]), c_clip10(y[yi]), c_clip10(u[ui]), 10);
            vi += 1;
            yi += 1;
            ui += 1;
            c_write(dst, &mut di, c_clip10(y[yi]), c_clip10(v[vi]), c_clip10(y[yi + 1]), 10);
            yi += 2;
            vi += 1;
            ww += 6;
        }
        if ww < width_i - 1 {
            c_write(dst, &mut di, c_clip10(u[ui]), c_clip10(y[yi]), c_clip10(v[vi]), 10);
            ui += 1;
            yi += 1;
            vi += 1;
            val = c_clip10(y[yi]);
            yi += 1;
            if ww == width_i - 2 {
                dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
                di += 4;
            }
        }
        if ww < width_i - 3 {
            val |= (c_clip10(u[ui]) << 10) | (c_clip10(y[yi]) << 20);
            ui += 1;
            yi += 1;
            dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
            di += 4;
            val = c_clip10(v[vi]) | (c_clip10(y[yi]) << 10);
            vi += 1;
            yi += 1;
            dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
            di += 4;
        }
        dst[di..di + line_padding].fill(0);
        di += line_padding;
        yi += y_stride - width;
        ui += u_stride - width / 2;
        vi += v_stride - width / 2;
    }
    stride
}

/// Literal `v210_enc_8` (libavcodec/v210_template.c, DEPTH 8).
#[allow(clippy::too_many_arguments)]
fn c_v210_enc_8(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    sample_factor: usize,
) -> usize {
    let aligned_width = ((width + 47) / 48) * 48;
    let stride = aligned_width * 8 / 3;
    let line_padding = stride - ((width * 8 + 11) / 12) * 4;
    let sample_size = 6 * sample_factor;
    let sample_w = width / sample_size;
    let width_i = width as isize;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut di = 0usize;
    for _ in 0..height {
        let w = sample_w * sample_size;
        c_pack_8(
            &y[yi..yi + w],
            &u[ui..ui + (w >> 1)],
            &v[vi..vi + (w >> 1)],
            &mut dst[di..],
            w,
        );
        yi += w;
        ui += w >> 1;
        vi += w >> 1;
        di += sample_w * 16 * sample_factor;

        let mut ww = w as isize;
        let mut val: u32 = 0;
        while ww < width_i - 5 {
            c_write(dst, &mut di, c_clip8(u[ui]), c_clip8(y[yi]), c_clip8(v[vi]), 8);
            ui += 1;
            yi += 1;
            vi += 1;
            c_write(dst, &mut di, c_clip8(y[yi]), c_clip8(u[ui]), c_clip8(y[yi + 1]), 8);
            yi += 2;
            ui += 1;
            c_write(dst, &mut di, c_clip8(v[vi]), c_clip8(y[yi]), c_clip8(u[ui]), 8);
            vi += 1;
            yi += 1;
            ui += 1;
            c_write(dst, &mut di, c_clip8(y[yi]), c_clip8(v[vi]), c_clip8(y[yi + 1]), 8);
            yi += 2;
            vi += 1;
            ww += 6;
        }
        if ww < width_i - 1 {
            c_write(dst, &mut di, c_clip8(u[ui]), c_clip8(y[yi]), c_clip8(v[vi]), 8);
            ui += 1;
            yi += 1;
            vi += 1;
            val = c_clip8(y[yi]);
            yi += 1;
            if ww == width_i - 2 {
                dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
                di += 4;
            }
        }
        if ww < width_i - 3 {
            val |= (c_clip8(u[ui]) << 10) | (c_clip8(y[yi]) << 20);
            ui += 1;
            yi += 1;
            dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
            di += 4;
            val = c_clip8(v[vi]) | (c_clip8(y[yi]) << 10);
            vi += 1;
            yi += 1;
            dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
            di += 4;
        }
        dst[di..di + line_padding].fill(0);
        di += line_padding;
        yi += y_stride - width;
        ui += u_stride - width / 2;
        vi += v_stride - width / 2;
    }
    stride
}

// ---------------------------------------------------------------- helpers

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn u16_pattern(n: usize, seed: u32) -> Vec<u16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = lcg_next(&mut s);
            (s >> 16) as u16
        })
        .collect()
}

fn u8_pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = lcg_next(&mut s);
            (s >> 24) as u8
        })
        .collect()
}

fn avx2_ok() -> bool {
    has_avx2() && std::is_x86_feature_detected!("avx2")
}

fn ssse3_ok() -> bool {
    has_ssse3() && std::is_x86_feature_detected!("ssse3")
}

/// Allocate a destination buffer with `PAD` canary bytes on both sides and
/// return (buffer, offset of the usable region).
fn dst_buf(bytes: usize) -> (Vec<u8>, usize) {
    const PAD: usize = 64;
    let v = vec![CANARY; bytes + 2 * PAD];
    (v, PAD)
}

/// Check the canaries around a destination region of `bytes` bytes at
/// `off` inside `buf` (every byte before and after the region must be
/// untouched canary).
fn check_dst_canary(buf: &[u8], off: usize, bytes: usize) {
    assert!(
        buf[..off].iter().all(|&b| b == CANARY),
        "pre-dst canary clobbered"
    );
    assert!(
        buf[off + bytes..].iter().all(|&b| b == CANARY),
        "post-dst canary clobbered"
    );
}

// ---------------------------------------------------------------- constants

#[test]
fn constants_match_upstream() {
    assert_eq!(MIN_10, 4);
    assert_eq!(MAX_10, 0x3FB);
    assert_eq!(MIN_8, 1);
    assert_eq!(MAX_8, 0xFE);
    assert_eq!(BLOCK_10, 6);
    assert_eq!(BLOCK_10_BYTES, 16);
    assert_eq!(BLOCK_8, 12);
    assert_eq!(BLOCK_8_BYTES, 32);
    assert_eq!(v210_enc_strides(0), (0, 0));
    assert_eq!(v210_enc_strides(2), (128, 120));
    assert_eq!(v210_enc_strides(48), (128, 0));
    assert_eq!(v210_enc_strides(50), (256, 120));
    assert_eq!(v210_enc_strides(1920), (5120, 0));
}

// ---------------------------------------------------------------- known answers

/// Hand-computed 10-bit known-answer for the studio-range clip: all-zero
/// inputs clip to the minimum 4 (`0x00401004` per word), all-`0xFFFF`
/// inputs clip to the maximum 1019 (`0x3FBF_EFFB`).  The independent C
/// oracle and every kernel must agree (the unsigned clamp).
#[test]
fn known_answer_10bit_clip() {
    for &(fill, want) in &[
        (0u16, 4u32 | (4u32 << 10) | (4u32 << 20)),
        (
            0xFFFFu16,
            1019u32 | (1019u32 << 10) | (1019u32 << 20),
        ),
    ] {
        let y = [fill; 6];
        let u = [fill; 3];
        let v = [fill; 3];
        let mut dst = [0u8; 16];
        c_pack_10(&y, &u, &v, &mut dst, 6);
        for w in 0..4 {
            assert_eq!(
                u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
                want,
                "oracle fill={fill:#x} word {w}"
            );
        }
        let mut got = [0u8; 16];
        v210_planar_pack_10_c(&y, &u, &v, &mut got, 6);
        assert_eq!(dst, got, "scalar fill={fill:#x}");
        let mut got = [0u8; 16];
        v210_planar_pack_10(&y, &u, &v, &mut got, 6);
        assert_eq!(dst, got, "dispatch fill={fill:#x}");
    }
}

/// Hand-computed 10-bit known-answer with in-range values.
#[test]
fn known_answer_10bit_values() {
    let y = [10u16, 20, 30, 40, 50, 60];
    let u = [70u16, 80, 90];
    let v = [100u16, 110, 120];
    let mut dst = [0u8; 16];
    c_pack_10(&y, &u, &v, &mut dst, 6);
    let want = [
        70u32 | (10u32 << 10) | (100u32 << 20),
        20u32 | (80u32 << 10) | (30u32 << 20),
        110u32 | (40u32 << 10) | (90u32 << 20),
        50u32 | (120u32 << 10) | (60u32 << 20),
    ];
    for (w, want) in want.into_iter().enumerate() {
        assert_eq!(
            u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
            want,
            "word {w}"
        );
    }
    // The module must agree with the hand-computed answer.
    let mut got = [0u8; 16];
    v210_planar_pack_10_c(&y, &u, &v, &mut got, 6);
    assert_eq!(dst, got);
    let mut got = [0u8; 16];
    v210_planar_pack_10(&y, &u, &v, &mut got, 6);
    assert_eq!(dst, got);
}

/// Hand-computed 8-bit known-answer: `y = 0..12`,
/// `u = [12..18]`, `v = [18..24]` (y[0]=0 clips to 1).
#[test]
fn known_answer_8bit() {
    let y: [u8; 12] = core::array::from_fn(|i| i as u8);
    let u = [12u8, 13, 14, 15, 16, 17];
    let v = [18u8, 19, 20, 21, 22, 23];
    let mut dst = [0u8; 32];
    c_pack_8(&y, &u, &v, &mut dst, 12);
    let want = [
        (c_clip8(u[0]) << 2) | (c_clip8(y[0]) << 12) | (c_clip8(v[0]) << 22),
        (c_clip8(y[1]) << 2) | (c_clip8(u[1]) << 12) | (c_clip8(y[2]) << 22),
        (c_clip8(v[1]) << 2) | (c_clip8(y[3]) << 12) | (c_clip8(u[2]) << 22),
        (c_clip8(y[4]) << 2) | (c_clip8(v[2]) << 12) | (c_clip8(y[5]) << 22),
        (c_clip8(u[3]) << 2) | (c_clip8(y[6]) << 12) | (c_clip8(v[3]) << 22),
        (c_clip8(y[7]) << 2) | (c_clip8(u[4]) << 12) | (c_clip8(y[8]) << 22),
        (c_clip8(v[4]) << 2) | (c_clip8(y[9]) << 12) | (c_clip8(u[5]) << 22),
        (c_clip8(y[10]) << 2) | (c_clip8(v[5]) << 12) | (c_clip8(y[11]) << 22),
    ];
    for (w, want) in want.into_iter().enumerate() {
        assert_eq!(
            u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
            want,
            "word {w}"
        );
    }
    let mut got = [0u8; 32];
    v210_planar_pack_8_c(&y, &u, &v, &mut got, 12);
    assert_eq!(dst, got);
    let mut got = [0u8; 32];
    v210_planar_pack_8(&y, &u, &v, &mut got, 12);
    assert_eq!(dst, got);
}

// ---------------------------------------------------------------- pack differential

/// Compare every 10-bit kernel against the independent C oracle.
fn check_pack_10(y: &[u16], u: &[u16], v: &[u16], width: usize, tag: &str) {
    let bytes = (width / BLOCK_10) * BLOCK_10_BYTES;
    let mut want = vec![0u8; bytes];
    c_pack_10(y, u, v, &mut want, width);

    let mut got = vec![0u8; bytes];
    v210_planar_pack_10_c(y, u, v, &mut got, width);
    assert_eq!(want, got, "scalar 10bit {tag} width={width}");

    let mut got = vec![0u8; bytes];
    v210_planar_pack_10(y, u, v, &mut got, width);
    assert_eq!(want, got, "dispatch 10bit {tag} width={width}");

    #[cfg(target_arch = "x86_64")]
    {
        if ssse3_ok() {
            let mut got = vec![0u8; bytes];
            // SAFETY: SSSE3 available; slices satisfy the kernel contract.
            unsafe { pack10_ssse3(y, u, v, &mut got, width) };
            assert_eq!(want, got, "ssse3 10bit {tag} width={width}");
        }
        if avx2_ok() {
            let mut got = vec![0u8; bytes];
            // SAFETY: AVX2 available; slices satisfy the kernel contract.
            unsafe { pack10_avx2(y, u, v, &mut got, width) };
            assert_eq!(want, got, "avx2 10bit {tag} width={width}");
        }
    }
}

/// Compare every 8-bit kernel against the independent C oracle.
fn check_pack_8(y: &[u8], u: &[u8], v: &[u8], width: usize, tag: &str) {
    let bytes = (width / BLOCK_8) * BLOCK_8_BYTES;
    let mut want = vec![0u8; bytes];
    c_pack_8(y, u, v, &mut want, width);

    let mut got = vec![0u8; bytes];
    v210_planar_pack_8_c(y, u, v, &mut got, width);
    assert_eq!(want, got, "scalar 8bit {tag} width={width}");

    let mut got = vec![0u8; bytes];
    v210_planar_pack_8(y, u, v, &mut got, width);
    assert_eq!(want, got, "dispatch 8bit {tag} width={width}");

    #[cfg(target_arch = "x86_64")]
    {
        if ssse3_ok() {
            let mut got = vec![0u8; bytes];
            // SAFETY: SSSE3 available; slices satisfy the kernel contract.
            unsafe { pack8_ssse3(y, u, v, &mut got, width) };
            assert_eq!(want, got, "ssse3 8bit {tag} width={width}");
        }
        if avx2_ok() {
            let mut got = vec![0u8; bytes];
            // SAFETY: AVX2 available; slices satisfy the kernel contract.
            unsafe { pack8_avx2(y, u, v, &mut got, width) };
            assert_eq!(want, got, "avx2 8bit {tag} width={width}");
        }
    }
}

/// Every width 0..=300 (all remainders mod 6 / mod 12) with random data.
#[test]
fn pack_all_widths_random() {
    let mut seed = 0x1234_5678u32;
    for width in 0..=300usize {
        seed = seed.wrapping_add(1);
        let y = u16_pattern(width + 8, seed);
        let u = u16_pattern(width / 2 + 8, seed ^ 0x55AA_55AA);
        let v = u16_pattern(width / 2 + 8, seed ^ 0xAAAA_5555);
        check_pack_10(&y, &u, &v, width, "random");

        let y8 = u8_pattern(width + 16, seed);
        let u8 = u8_pattern(width / 2 + 16, seed ^ 0x3333_3333);
        let v8 = u8_pattern(width / 2 + 16, seed ^ 0x4444_4444);
        check_pack_8(&y8, &u8, &v8, width, "random");
    }
}

/// Large widths (multi-block, SIMD-heavy) with random data.
#[test]
fn pack_large_widths() {
    let mut seed = 0x9ABC_DEF0u32;
    for &width in &[320usize, 384, 512, 720, 1024, 1920, 1922, 4096] {
        seed = seed.wrapping_add(1);
        let y = u16_pattern(width + 8, seed);
        let u = u16_pattern(width / 2 + 8, seed ^ 0x1111_2222);
        let v = u16_pattern(width / 2 + 8, seed ^ 0x3333_4444);
        check_pack_10(&y, &u, &v, width, "large");

        let y8 = u8_pattern(width + 16, seed);
        let u8 = u8_pattern(width / 2 + 16, seed ^ 0x5555_6666);
        let v8 = u8_pattern(width / 2 + 16, seed ^ 0x7777_8888);
        check_pack_8(&y8, &u8, &v8, width, "large");
    }
}

/// Edge patterns: all-zero, all-ones, ramps, checkerboards, random.
#[test]
fn pack_edge_patterns() {
    let mut seed = 0x0FED_CBA9u32;
    for width in [6usize, 12, 18, 24, 48, 60, 120, 192] {
        for pat in 0..6usize {
            seed = seed.wrapping_add(0x9E37_79B9);
            let fill16 = |n: usize, s: &mut u32| -> Vec<u16> {
                (0..n)
                    .map(|i| {
                        *s = lcg_next(s);
                        match pat {
                            0 => 0,
                            1 => 0xFFFF,
                            2 => 0x03FF,
                            3 => (i & 0x3FF) as u16,
                            4 => {
                                if i % 2 == 0 {
                                    0
                                } else {
                                    0xFFFF
                                }
                            }
                            _ => (*s >> 16) as u16,
                        }
                    })
                    .collect()
            };
            let fill8 = |n: usize, s: &mut u32| -> Vec<u8> {
                (0..n)
                    .map(|i| {
                        *s = lcg_next(s);
                        match pat {
                            0 => 0,
                            1 => 0xFF,
                            2 => 0xFE,
                            3 => (i & 0xFF) as u8,
                            4 => {
                                if i % 2 == 0 {
                                    0
                                } else {
                                    0xFF
                                }
                            }
                            _ => (*s >> 24) as u8,
                        }
                    })
                    .collect()
            };
            let y = fill16(width + 8, &mut seed);
            let u = fill16(width / 2 + 8, &mut seed);
            let v = fill16(width / 2 + 8, &mut seed);
            check_pack_10(&y, &u, &v, width, "edge10");
            let y8 = fill8(width + 16, &mut seed);
            let u8 = fill8(width / 2 + 16, &mut seed);
            let v8 = fill8(width / 2 + 16, &mut seed);
            check_pack_8(&y8, &u8, &v8, width, "edge8");
        }
    }
}

/// Lane-position checks: plant one distinctive sample at every Y and
/// chroma position, everything else at a fixed value.
/// Build 10-bit planes filled with `base`, planting `val` at Y position
/// `pos` (plane 0), U position `pos/2` (plane 1) or V position `pos/2`
/// (plane 2).
fn plant16(width: usize, base: u16, plane: usize, pos: usize, val: u16) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let mut y = vec![base; width + 8];
    let mut u = vec![base; width / 2 + 8];
    let mut v = vec![base; width / 2 + 8];
    match plane {
        0 => y[pos] = val,
        1 => u[pos / 2] = val,
        _ => v[pos / 2] = val,
    }
    (y, u, v)
}

/// Build 8-bit planes filled with `base`, planting `val` at Y position
/// `pos` (plane 0), U position `pos/2` (plane 1) or V position `pos/2`
/// (plane 2).
fn plant8(width: usize, base: u8, plane: usize, pos: usize, val: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![base; width + 16];
    let mut u = vec![base; width / 2 + 16];
    let mut v = vec![base; width / 2 + 16];
    match plane {
        0 => y[pos] = val,
        1 => u[pos / 2] = val,
        _ => v[pos / 2] = val,
    }
    (y, u, v)
}

#[test]
fn pack_10_lane_positions() {
    let width = 12usize;
    let base = 0x1234u16;
    for pos in 0..width {
        for &val in &[0u16, 1, 3, 4, 5, 0x3FF, 0x400, 1018, 1019, 1020, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF] {
            for plane in 0..3 {
                let (y, u, v) = plant16(width, base, plane, pos, val);
                check_pack_10(&y, &u, &v, width, "lane");
            }
        }
    }
}

#[test]
fn pack_8_lane_positions() {
    let width = 24usize;
    let base = 0x5Au8;
    for pos in 0..width {
        for &val in &[0u8, 1, 2, 0x7F, 0x80, 0xFD, 0xFE, 0xFF] {
            for plane in 0..3 {
                let (y, u, v) = plant8(width, base, plane, pos, val);
                check_pack_8(&y, &u, &v, width, "lane");
            }
        }
    }
}

/// Exhaustive 10-bit domain: all 1024 values at every Y and chroma
/// position of a 12-pixel block.
#[test]
fn pack_10_exhaustive_10bit_values() {
    let width = 12usize;
    let base = 0x200u16;
    let mut y = vec![base; width + 8];
    let mut u = vec![base; width / 2 + 8];
    let mut v = vec![base; width / 2 + 8];
    for val in 0..=1023u16 {
        for pos in 0..width {
            y[pos] = val;
            check_pack_10(&y, &u, &v, width, "exhaustive-y");
            y[pos] = base;
        }
        for pos in 0..width / 2 {
            u[pos] = val;
            check_pack_10(&y, &u, &v, width, "exhaustive-u");
            u[pos] = base;
            v[pos] = val;
            check_pack_10(&y, &u, &v, width, "exhaustive-v");
            v[pos] = base;
        }
    }
}

/// Exhaustive 8-bit domain: all 256 values at every Y and chroma position
/// of a 24-pixel block.
#[test]
fn pack_8_exhaustive_8bit_values() {
    let width = 24usize;
    let base = 0x80u8;
    let mut y = vec![base; width + 16];
    let mut u = vec![base; width / 2 + 16];
    let mut v = vec![base; width / 2 + 16];
    for val in 0..=255u8 {
        for pos in 0..width {
            y[pos] = val;
            check_pack_8(&y, &u, &v, width, "exhaustive-y");
            y[pos] = base;
        }
        for pos in 0..width / 2 {
            u[pos] = val;
            check_pack_8(&y, &u, &v, width, "exhaustive-u");
            u[pos] = base;
            v[pos] = val;
            check_pack_8(&y, &u, &v, width, "exhaustive-v");
            v[pos] = base;
        }
    }
}

/// Full `u16` domain at the first position (the clip boundaries and the
/// sign-extension trap).
#[test]
fn pack_10_exhaustive_u16_first_position() {
    let width = 6usize;
    let base = 0x1234u16;
    let mut y = vec![base; width + 8];
    let u = vec![base; width / 2 + 8];
    let v = vec![base; width / 2 + 8];
    for val in 0..=65535u16 {
        y[0] = val;
        check_pack_10(&y, &u, &v, width, "u16-y0");
    }
}

/// Boundary values around the studio-range clips at every position.
#[test]
fn pack_boundary_values() {
    let width = 12usize;
    let boundary16: [u16; 12] = [0, 1, 3, 4, 5, 1018, 1019, 1020, 1023, 0x7FFF, 0x8000, 0xFFFF];
    let boundary8: [u8; 8] = [0, 1, 2, 0x7F, 0x80, 0xFD, 0xFE, 0xFF];
    let mut y = vec![0x1234u16; width + 8];
    let mut u = vec![0x1234u16; width / 2 + 8];
    let mut v = vec![0x1234u16; width / 2 + 8];
    for &val in &boundary16 {
        for pos in 0..width {
            y[pos] = val;
            check_pack_10(&y, &u, &v, width, "boundary-y");
            y[pos] = 0x1234;
        }
        for pos in 0..width / 2 {
            u[pos] = val;
            check_pack_10(&y, &u, &v, width, "boundary-u");
            u[pos] = 0x1234;
            v[pos] = val;
            check_pack_10(&y, &u, &v, width, "boundary-v");
            v[pos] = 0x1234;
        }
    }
    let mut y = vec![0x5Au8; width + 16];
    let mut u = vec![0x5Au8; width / 2 + 16];
    let mut v = vec![0x5Au8; width / 2 + 16];
    for &val in &boundary8 {
        for pos in 0..width {
            y[pos] = val;
            check_pack_8(&y, &u, &v, width, "boundary-y");
            y[pos] = 0x5A;
        }
        for pos in 0..width / 2 {
            u[pos] = val;
            check_pack_8(&y, &u, &v, width, "boundary-u");
            u[pos] = 0x5A;
            v[pos] = val;
            check_pack_8(&y, &u, &v, width, "boundary-v");
            v[pos] = 0x5A;
        }
    }
}

// ---------------------------------------------------------------- canary / unaligned

/// Source and destination canaries: no write leaves the requested range
/// and the source is never modified.
#[test]
fn pack_canary() {
    let mut seed = 0xCAFE_BABEu32;
    for &width in &[6usize, 12, 18, 24, 48, 96, 192] {
        seed = seed.wrapping_add(1);
        let bytes10 = (width / BLOCK_10) * BLOCK_10_BYTES;
        let y = u16_pattern(width + 8, seed);
        let u = u16_pattern(width / 2 + 8, seed ^ 1);
        let v = u16_pattern(width / 2 + 8, seed ^ 2);
        let y_snap = y.clone();
        let u_snap = u.clone();
        let v_snap = v.clone();
        let (mut buf, off) = dst_buf(bytes10);
        v210_planar_pack_10(&y, &u, &v, &mut buf[off..], width);
        check_dst_canary(&buf, off, bytes10);
        assert_eq!(y, y_snap, "10bit source y modified width={width}");
        assert_eq!(u, u_snap, "10bit source u modified width={width}");
        assert_eq!(v, v_snap, "10bit source v modified width={width}");

        let bytes8 = (width / BLOCK_8) * BLOCK_8_BYTES;
        let y8 = u8_pattern(width + 16, seed);
        let u8 = u8_pattern(width / 2 + 16, seed ^ 3);
        let v8 = u8_pattern(width / 2 + 16, seed ^ 4);
        let y_snap = y8.clone();
        let u_snap = u8.clone();
        let v_snap = v8.clone();
        let (mut buf, off) = dst_buf(bytes8);
        v210_planar_pack_8(&y8, &u8, &v8, &mut buf[off..], width);
        check_dst_canary(&buf, off, bytes8);
        assert_eq!(y8, y_snap, "8bit source y modified width={width}");
        assert_eq!(u8, u_snap, "8bit source u modified width={width}");
        assert_eq!(v8, v_snap, "8bit source v modified width={width}");
    }
}

/// Unaligned source and destination offsets.
#[test]
fn pack_unaligned() {
    let mut seed = 0xDEAD_C0DEu32;
    for &width in &[12usize, 24, 48, 96] {
        for src_off in 0..8usize {
            for dst_off in 0..8usize {
                seed = seed.wrapping_add(1);
                let bytes10 = (width / BLOCK_10) * BLOCK_10_BYTES;
                let y = u16_pattern(width + 8 + src_off, seed);
                let u = u16_pattern(width / 2 + 8 + src_off, seed ^ 1);
                let v = u16_pattern(width / 2 + 8 + src_off, seed ^ 2);
                let (mut buf, off) = dst_buf(bytes10);
                let mut want = vec![0u8; bytes10];
                c_pack_10(&y[src_off..], &u[src_off..], &v[src_off..], &mut want, width);
                v210_planar_pack_10(
                    &y[src_off..],
                    &u[src_off..],
                    &v[src_off..],
                    &mut buf[off + dst_off..],
                    width,
                );
                assert_eq!(
                    want, buf[off + dst_off..off + dst_off + bytes10],
                    "unaligned 10bit width={width} src={src_off} dst={dst_off}"
                );
                check_dst_canary(&buf, off + dst_off, bytes10);

                let bytes8 = (width / BLOCK_8) * BLOCK_8_BYTES;
                let y8 = u8_pattern(width + 16 + src_off, seed);
                let u8 = u8_pattern(width / 2 + 16 + src_off, seed ^ 3);
                let v8 = u8_pattern(width / 2 + 16 + src_off, seed ^ 4);
                let (mut buf, off) = dst_buf(bytes8);
                let mut want = vec![0u8; bytes8];
                c_pack_8(&y8[src_off..], &u8[src_off..], &v8[src_off..], &mut want, width);
                v210_planar_pack_8(
                    &y8[src_off..],
                    &u8[src_off..],
                    &v8[src_off..],
                    &mut buf[off + dst_off..],
                    width,
                );
                assert_eq!(
                    want, buf[off + dst_off..off + dst_off + bytes8],
                    "unaligned 8bit width={width} src={src_off} dst={dst_off}"
                );
                check_dst_canary(&buf, off + dst_off, bytes8);
            }
        }
    }
}

// ---------------------------------------------------------------- frame-level differential

/// Compare the dispatched and scalar frame drivers against the C oracle
/// over widths x heights x strides x sample factors.
#[test]
fn frame_10_matches_c() {
    let mut seed = 0x1234_ABCDu32;
    let widths = [2usize, 4, 6, 10, 12, 14, 18, 24, 36, 48, 50, 52, 54, 96, 100, 1920, 1922];
    let heights = [1usize, 2, 3];
    let stride_offsets = [0usize, 1, 7, 32];
    for &width in &widths {
        for &height in &heights {
            for &so in &stride_offsets {
                for &sf in &[1usize, 2] {
                    seed = seed.wrapping_add(1);
                    let ys = width + so;
                    let us = width / 2 + so;
                    let y = u16_pattern(ys * height, seed);
                    let u = u16_pattern(us * height, seed ^ 0x1111_1111);
                    let v = u16_pattern(us * height, seed ^ 0x2222_2222);
                    let (stride, _) = v210_enc_strides(width);
                    let mut want = vec![0u8; stride * height];
                    let sw = c_v210_enc_10(
                        &y, &u, &v, ys, us, us, &mut want, width, height, sf,
                    );
                    let mut got = vec![0u8; stride * height];
                    let sg = v210_enc_10_scalar(
                        &y, &u, &v, ys, us, us, &mut got, width, height, sf,
                    );
                    assert_eq!(sw, sg, "10bit stride width={width}");
                    assert_eq!(want, got, "10bit scalar width={width} h={height} so={so} sf={sf}");
                    let mut got = vec![0u8; stride * height];
                    let _sg =
                        v210_enc_10(&y, &u, &v, ys, us, us, &mut got, width, height, sf);
                    assert_eq!(want, got, "10bit dispatch width={width} h={height} so={so} sf={sf}");
                }
            }
        }
    }
}

#[test]
fn frame_8_matches_c() {
    let mut seed = 0x9ABC_DEF0u32;
    let widths = [2usize, 4, 6, 10, 12, 14, 18, 24, 36, 48, 50, 52, 54, 96, 100, 1920, 1922];
    let heights = [1usize, 2, 3];
    let stride_offsets = [0usize, 1, 7, 32];
    for &width in &widths {
        for &height in &heights {
            for &so in &stride_offsets {
                for &sf in &[2usize] {
                    seed = seed.wrapping_add(1);
                    let ys = width + so;
                    let us = width / 2 + so;
                    let y = u8_pattern(ys * height, seed);
                    let u = u8_pattern(us * height, seed ^ 0x3333_3333);
                    let v = u8_pattern(us * height, seed ^ 0x4444_4444);
                    let (stride, _) = v210_enc_strides(width);
                    let mut want = vec![0u8; stride * height];
                    let sw = c_v210_enc_8(
                        &y, &u, &v, ys, us, us, &mut want, width, height, sf,
                    );
                    let mut got = vec![0u8; stride * height];
                    let sg = v210_enc_8_scalar(
                        &y, &u, &v, ys, us, us, &mut got, width, height, sf,
                    );
                    assert_eq!(sw, sg, "8bit stride width={width}");
                    assert_eq!(want, got, "8bit scalar width={width} h={height} so={so} sf={sf}");
                    let mut got = vec![0u8; stride * height];
                    let _sg = v210_enc_8(&y, &u, &v, ys, us, us, &mut got, width, height, sf);
                    assert_eq!(want, got, "8bit dispatch width={width} h={height} so={so} sf={sf}");
                }
            }
        }
    }
}

/// Line padding is zero, the row stride is exact, and nothing outside
/// `[0, stride*height)` is written.
#[test]
fn frame_line_padding_and_canary() {
    let mut seed = 0x55AA_55AAu32;
    for &(width, height) in &[
        (2usize, 1usize),
        (6, 2),
        (12, 1),
        (48, 3),
        (50, 2),
        (52, 4),
        (98, 2),
        (1920, 1),
        (1922, 2),
    ] {
        for &sf10 in &[1usize, 2] {
            seed = seed.wrapping_add(1);
            let ys = width + 5;
            let us = width / 2 + 3;
            let y = u16_pattern(ys * height, seed);
            let u = u16_pattern(us * height, seed ^ 1);
            let v = u16_pattern(us * height, seed ^ 2);
            let (stride, line_padding) = v210_enc_strides(width);
            // Canary-padded destination.
            let mut buf = vec![CANARY; stride * height + 128];
            let off = 64;
            let got_stride = v210_enc_10(
                &y, &u, &v, ys, us, us, &mut buf[off..], width, height, sf10,
            );
            assert_eq!(got_stride, stride);
            // Pre/post canaries intact.
            assert!(buf[..off].iter().all(|&b| b == CANARY));
            assert!(buf[off + stride * height..].iter().all(|&b| b == CANARY));
            // Every row's line padding is zero.
            for h in 0..height {
                let row = &buf[off + h * stride..off + (h + 1) * stride];
                let (_, lp) = v210_enc_strides(width);
                assert!(
                    row[stride - lp..].iter().all(|&b| b == 0),
                    "10bit line padding nonzero width={width} h={h}"
                );
                let _ = line_padding;
            }

            let y8 = u8_pattern(ys * height, seed);
            let u8 = u8_pattern(us * height, seed ^ 3);
            let v8 = u8_pattern(us * height, seed ^ 4);
            let mut buf = vec![CANARY; stride * height + 128];
            let got_stride = v210_enc_8(
                &y8, &u8, &v8, ys, us, us, &mut buf[off..], width, height, 2,
            );
            assert_eq!(got_stride, stride);
            assert!(buf[..off].iter().all(|&b| b == CANARY));
            assert!(buf[off + stride * height..].iter().all(|&b| b == CANARY));
            for h in 0..height {
                let row = &buf[off + h * stride..off + (h + 1) * stride];
                let (_, lp) = v210_enc_strides(width);
                assert!(
                    row[stride - lp..].iter().all(|&b| b == 0),
                    "8bit line padding nonzero width={width} h={h}"
                );
            }
        }
    }
}

/// The sample-factor helpers mirror `ff_v210enc_init_x86`.
#[test]
fn sample_factor_helpers() {
    assert_eq!(v210_sample_factor_8(), 2);
    let sf10 = v210_sample_factor_10();
    assert!(sf10 == 1 || sf10 == 2, "sample_factor_10 = {sf10}");
    if avx2_ok() {
        assert_eq!(sf10, 2, "AVX2 must select sample_factor_10 = 2");
    }
}

// ---------------------------------------------------------------- dispatch mask

/// The dispatch must honor the util CPU-flag mask (the test hook for
/// forcing the C path).  This is the only flag-mutating test in this test
/// binary; every other test only asserts bit-exact equality, which holds
/// no matter which path the dispatch picks.
#[test]
fn dispatch_mask_fallback() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
        AV_CPU_FLAG_SSSE3,
    };
    let saved_mask = av_get_cpu_flags_mask();
    let width = 96usize;
    let y = u16_pattern(width + 8, 0x1111_2222);
    let u = u16_pattern(width / 2 + 8, 0x3333_4444);
    let v = u16_pattern(width / 2 + 8, 0x5555_6666);
    let mut want = vec![0u8; (width / BLOCK_10) * BLOCK_10_BYTES];
    c_pack_10(&y, &u, &v, &mut want, width);
    let y8 = u8_pattern(width + 16, 0x7777_8888);
    let u8 = u8_pattern(width / 2 + 16, 0x9999_AAAA);
    let v8 = u8_pattern(width / 2 + 16, 0xBBBB_CCCC);
    let mut want8 = vec![0u8; (width / BLOCK_8) * BLOCK_8_BYTES];
    c_pack_8(&y8, &u8, &v8, &mut want8, width);

    // Mask everything off: the dispatch must fall back to the scalar C path.
    av_set_cpu_flags_mask(0);
    let mut got = vec![0u8; want.len()];
    v210_planar_pack_10(&y, &u, &v, &mut got, width);
    assert_eq!(want, got, "masked dispatch 10bit");
    let mut got8 = vec![0u8; want8.len()];
    v210_planar_pack_8(&y8, &u8, &v8, &mut got8, width);
    assert_eq!(want8, got8, "masked dispatch 8bit");
    assert_eq!(v210_sample_factor_10(), 1, "masked sample_factor_10");

    // Force AVX2|SSSE3 on: the dispatch must still be bit-exact.
    av_set_cpu_flags_mask(i32::MAX);
    av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSSE3);
    let mut got = vec![0u8; want.len()];
    v210_planar_pack_10(&y, &u, &v, &mut got, width);
    assert_eq!(want, got, "forced dispatch 10bit");
    let mut got8 = vec![0u8; want8.len()];
    v210_planar_pack_8(&y8, &u8, &v8, &mut got8, width);
    assert_eq!(want8, got8, "forced dispatch 8bit");

    av_set_cpu_flags_mask(saved_mask);
    av_force_cpu_flags(-1);
    // Restoration sanity (SSSE3 is not baseline, but SSE2 is; just check
    // the helpers are consistent).
    assert_eq!(v210_sample_factor_8(), 2);
}
