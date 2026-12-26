//! Differential oracle tests for the kernels added in wave 337.
//!
//! Ported from x86 asm that exists in FFmpeg release/9.1:
//!
//! `crates/rustmpeg-simd/src/blockdsp.rs` (from
//! `libavcodec/x86/blockdsp.asm`, registered by `ff_blockdsp_init_x86()`):
//! - `clear_block` ← `ff_clear_block_avx`; C `clear_block_c`.
//! - `clear_blocks` ← `ff_clear_blocks_avx`; C `clear_blocks_c`.
//! - `fill_block_tab_8` / `fill_block_tab_16` ←
//!   `ff_fill_block_tab_{8,16}_avx2`; C `fill_block8_c` / `fill_block16_c`.
//!
//! `crates/rustmpeg-simd/src/bswapdsp.rs` (from
//! `libavcodec/x86/bswapdsp.asm`, registered by `ff_bswapdsp_init_x86()`):
//! - `bswap_buf` ← `ff_bswap32_buf_avx2`; C `bswap_buf`.
//!
//! `crates/rustmpeg-simd/src/lossless_audiodsp.rs` (from
//! `libavcodec/x86/lossless_audiodsp.asm`, registered by
//! `ff_llauddsp_init_x86()`):
//! - `scalarproduct_and_madd_int16` ←
//!   `ff_scalarproduct_and_madd_int16_{sse2,ssse3}`; C
//!   `scalarproduct_and_madd_int16_c`.
//! - `scalarproduct_and_madd_int32` ←
//!   `ff_scalarproduct_and_madd_int32_sse4`; C
//!   `scalarproduct_and_madd_int32_c`.
//!
//! Every dispatched entry point is compared for exact equality with its
//! scalar reference and with an independent oracle written directly from the
//! C/asm semantics in this file, over random, edge, lane-position and
//! tail-residue vectors, with canary bytes around every buffer and unaligned
//! slice starts.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::unreadable_literal
)]

use rustmpeg_simd::blockdsp::{
    clear_block, clear_block_scalar, clear_blocks, clear_blocks_scalar, fill_block_tab_16,
    fill_block_tab_16_scalar, fill_block_tab_8, fill_block_tab_8_scalar,
};
use rustmpeg_simd::bswapdsp::{bswap_buf, bswap_buf_scalar};
use rustmpeg_simd::lossless_audiodsp::{
    scalarproduct_and_madd_int16, scalarproduct_and_madd_int16_scalar,
    scalarproduct_and_madd_int32, scalarproduct_and_madd_int32_scalar,
};

fn pattern_u8(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(0x9E37_79B9);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect()
}

fn pattern_i16(n: usize, seed: u32) -> Vec<i16> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(0x9E37_79B9);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as i16
        })
        .collect()
}

fn pattern_i32(n: usize, seed: u32) -> Vec<i32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(0x9E37_79B9);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s as i32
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

fn clear_block_oracle(block: &mut [i16]) {
    for v in &mut block[..64] {
        *v = 0;
    }
}

fn clear_blocks_oracle(blocks: &mut [i16]) {
    for v in &mut blocks[..6 * 64] {
        *v = 0;
    }
}

fn fill_block_oracle(block: &mut [u8], value: u8, line_size: usize, w: usize, h: usize) {
    for row in 0..h {
        for col in 0..w {
            block[row * line_size + col] = value;
        }
    }
}

fn bswap_oracle(dst: &mut [u8], src: &[u8], w: usize) {
    for i in 0..w {
        let off = i * 4;
        dst[off] = src[off + 3];
        dst[off + 1] = src[off + 2];
        dst[off + 2] = src[off + 1];
        dst[off + 3] = src[off];
    }
}

/// Literal C semantics of `scalarproduct_and_madd_int16_c`, using i64
/// intermediates and truncation to reproduce the 32-bit wrapping result and
/// 16-bit truncating store without any UB.
fn scalarproduct_and_madd_int16_oracle(
    v1: &mut [i16],
    v2: &[i16],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    let mut total: i64 = 0;
    for i in 0..order {
        let old = v1[i] as i64;
        total += old * v2[i] as i64;
        v1[i] = (old + mul as i64 * v3[i] as i64) as i16;
    }
    total as i32
}

/// Literal C semantics of `scalarproduct_and_madd_int32_c`.
fn scalarproduct_and_madd_int32_oracle(
    v1: &mut [i16],
    v2: &[i32],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    let mut total: i64 = 0;
    for i in 0..order {
        let old = v1[i] as i64;
        total += old * v2[i] as i64;
        v1[i] = (old + mul as i64 * v3[i] as i64) as i16;
    }
    total as i32
}

// ------------------------------------------------------- blockdsp tests

#[test]
fn blockdsp_clear_blocks_matches_scalar_oracle_with_canaries() {
    const F16: i16 = 0x5A5A;
    for &off in &[0usize, 1, 2, 3, 7] {
        for len in [64usize, 65, 80, 128, 384, 400, 512] {
            for seed in [0u32, 1, 7, 0xDEAD_BEEF, 0x1234_5678] {
                let init = pattern_i16(len, seed);
                let do_blocks = len >= 6 * 64;
                let mut scalar_buf = vec![F16; off + len + 9];
                scalar_buf[off..off + len].copy_from_slice(&init);
                clear_block_scalar(&mut scalar_buf[off..off + len]);
                let mut exp = vec![F16; off + len + 9];
                exp[off..off + len].copy_from_slice(&init);
                clear_block_oracle(&mut exp[off..off + len]);
                if do_blocks {
                    clear_blocks_scalar(&mut scalar_buf[off..off + len]);
                    clear_blocks_oracle(&mut exp[off..off + len]);
                }
                assert_eq!(scalar_buf, exp, "scalar clear off={off} len={len} seed={seed}");

                let mut buf = vec![F16; off + len + 9];
                buf[off..off + len].copy_from_slice(&init);
                clear_block(&mut buf[off..off + len]);
                if do_blocks {
                    clear_blocks(&mut buf[off..off + len]);
                }
                assert_eq!(buf, exp, "dispatch clear off={off} len={len} seed={seed}");
                assert_eq!(buf, scalar_buf);
            }
        }
    }

    // Edge initial contents: extremes and ramps.
    let len = 6 * 64;
    for edge in 0..4 {
        let init: Vec<i16> = match edge {
            0 => vec![i16::MIN; len],
            1 => vec![i16::MAX; len],
            2 => vec![-1; len],
            _ => (0..len).map(|i| (i as i16).wrapping_mul(997)).collect(),
        };
        let mut a = init.clone();
        let mut b = init.clone();
        clear_blocks_scalar(&mut a);
        clear_blocks(&mut b);
        assert!(a[..6 * 64].iter().all(|&v| v == 0));
        assert!(b[..6 * 64].iter().all(|&v| v == 0));
        assert_eq!(a, b, "edge {edge}");
    }
}

#[test]
fn blockdsp_fill_block_tab_matches_scalar_oracle_with_canaries() {
    for &w in &[8usize, 16] {
        for &line_size in &[8usize, 9, 15, 16, 17, 23, 32, 33, 48, 64] {
            if line_size < w {
                // Rows overlap in memory; the asm/C still write sequentially.
                // Include small strides too to verify exact overlap order.
            }
            for &h in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 31, 32] {
                let need_bytes = need(line_size, w, h);
                for &value in &[0u8, 1, 0x7F, 0x80, 0x5A, 0xFF] {
                    for &off in &[0usize, 1, 3, 7] {
                        let total = off + need_bytes + 13;
                        let init = pattern_u8(total, (h as u32) ^ (line_size as u32) ^ value as u32);
                        let mut exp = init.clone();
                        fill_block_oracle(&mut exp[off..off + need_bytes], value, line_size, w, h);

                        let mut sbuf = init.clone();
                        if w == 8 {
                            fill_block_tab_8_scalar(
                                &mut sbuf[off..off + need_bytes],
                                value,
                                line_size,
                                h,
                            );
                        } else {
                            fill_block_tab_16_scalar(
                                &mut sbuf[off..off + need_bytes],
                                value,
                                line_size,
                                h,
                            );
                        }
                        assert_eq!(
                            sbuf, exp,
                            "scalar fill w={w} line={line_size} h={h} value={value} off={off}"
                        );

                        let mut buf = init.clone();
                        if w == 8 {
                            fill_block_tab_8(
                                &mut buf[off..off + need_bytes],
                                value,
                                line_size,
                                h,
                            );
                        } else {
                            fill_block_tab_16(
                                &mut buf[off..off + need_bytes],
                                value,
                                line_size,
                                h,
                            );
                        }
                        assert_eq!(
                            buf, exp,
                            "dispatch fill w={w} line={line_size} h={h} value={value} off={off}"
                        );
                        assert_eq!(buf, sbuf);
                        // Canaries outside the slice must be untouched.
                        assert_eq!(&buf[..off], &init[..off]);
                        assert_eq!(&buf[off + need_bytes..], &init[off + need_bytes..]);
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------- bswapdsp tests

#[test]
fn bswap_buf_matches_scalar_oracle_all_tail_residues() {
    const CANARY: u8 = 0xC3;
    for w in 0usize..=80 {
        for &(soff, doff) in &[(0usize, 0usize), (1, 0), (0, 1), (3, 5), (7, 2)] {
            let nbytes = w * 4;
            let src_len = soff + nbytes + 7;
            let dst_len = doff + nbytes + 11;
            let src = pattern_u8(src_len, (w as u32) | ((soff as u32) << 8));
            let dst_init = vec![CANARY; dst_len];

            let mut exp = dst_init.clone();
            bswap_oracle(&mut exp[doff..doff + nbytes], &src[soff..soff + nbytes], w);
            let mut sbuf = dst_init.clone();
            bswap_buf_scalar(
                &mut sbuf[doff..doff + nbytes],
                &src[soff..soff + nbytes],
                w,
            );
            assert_eq!(sbuf, exp, "scalar bswap w={w} soff={soff} doff={doff}");

            let mut buf = dst_init.clone();
            bswap_buf(&mut buf[doff..doff + nbytes], &src[soff..soff + nbytes], w);
            assert_eq!(buf, exp, "dispatch bswap w={w} soff={soff} doff={doff}");
            assert_eq!(buf, sbuf);
            assert!(src.len() == src_len);
            // Canaries around the destination slice.
            assert!(buf[..doff].iter().all(|&v| v == CANARY));
            assert!(buf[doff + nbytes..].iter().all(|&v| v == CANARY));
        }
    }
}

#[test]
fn bswap_buf_edges_and_lane_position() {
    const CANARY: u8 = 0x3C;
    for &w in &[1usize, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 257] {
        let n = w * 4;
        let masks: Vec<Vec<u8>> = vec![
            vec![0u8; n],
            vec![0xFFu8; n],
            (0..n).map(|i| i as u8).collect(),
            (0..n).map(|i| if i % 4 == 0 { 0x80 } else { 0 }).collect(),
            pattern_u8(n, 77),
        ];
        for src in masks {
            let mut exp = vec![CANARY; n + 19];
            let mut sbuf = vec![CANARY; n + 19];
            let mut buf = vec![CANARY; n + 19];
            let d_off = 5usize;
            bswap_oracle(&mut exp[d_off..d_off + n], &src, w);
            bswap_buf_scalar(&mut sbuf[d_off..d_off + n], &src, w);
            bswap_buf(&mut buf[d_off..d_off + n], &src, w);
            assert_eq!(sbuf, exp, "scalar edge w={w}");
            assert_eq!(buf, exp, "dispatch edge w={w}");
            assert!(buf[..d_off].iter().all(|&v| v == CANARY));
            assert!(buf[d_off + n..].iter().all(|&v| v == CANARY));
        }
    }

    // Single-byte basis vectors: every source byte must land in the reversed
    // position inside its own 32-bit word and nowhere else.
    for &w in &[1usize, 2, 4, 7, 8, 16, 31] {
        let n = w * 4;
        for pos in 0..n {
            let mut src = vec![0u8; n];
            src[pos] = 0xA5;
            let mut dst = vec![0u8; n + 3];
            bswap_buf(&mut dst[1..1 + n], &src, w);
            let word = pos / 4;
            let within = pos % 4;
            let expected_pos = 1 + word * 4 + (3 - within);
            for i in 0..n + 3 {
                let want = if i == expected_pos { 0xA5 } else { 0 };
                assert_eq!(dst[i], want, "basis w={w} pos={pos} at {i}");
            }
        }
    }
}

// ------------------------------------------------- lossless_audiodsp tests

fn edge_i16(n: usize, variant: usize) -> Vec<i16> {
    match variant {
        0 => vec![0; n],
        1 => vec![i16::MAX; n],
        2 => vec![i16::MIN; n],
        3 => vec![-1; n],
        4 => (0..n).map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN }).collect(),
        5 => (0..n).map(|i| (i as i16).wrapping_mul(12345).wrapping_add(7)).collect(),
        _ => pattern_i16(n, 0x9000 + variant as u32),
    }
}

fn edge_i32(n: usize, variant: usize) -> Vec<i32> {
    match variant {
        0 => vec![0; n],
        1 => vec![i32::MAX; n],
        2 => vec![i32::MIN; n],
        3 => vec![-1; n],
        4 => (0..n).map(|i| if i % 2 == 0 { -1 } else { 1 }).collect(),
        5 => (0..n).map(|i| (i as i32).wrapping_mul(0x1234_5679)).collect(),
        _ => pattern_i32(n, 0xA000 + variant as u32),
    }
}

#[test]
fn scalarproduct_and_madd_int16_matches_scalar_oracle_and_canaries() {
    const C16: i16 = 0x5C5C;
    let muls = [
        0i32,
        1,
        -1,
        2,
        -3,
        0x1234,
        -32768,
        32767,
        0x7FFF_0001u32 as i32,
        i32::MAX,
        i32::MIN,
        0x1234_5678,
    ];
    let orders = [0usize, 2, 4, 6, 8, 14, 16, 18, 30, 32, 48, 64, 128];
    for &order in &orders {
        for &off in &[0usize, 1, 3, 7] {
            for seed in [0u32, 1, 7, 0xABCD_1234] {
                for &mul in &muls {
                    let mut v1_init = pattern_i16(order, seed ^ 0x11);
                    let v2 = pattern_i16(order, seed ^ 0x22);
                    let v3 = pattern_i16(order, seed ^ 0x33);
                    if seed == 0 && order > 0 {
                        // Mix in extremes for the first seed.
                        v1_init[0] = i16::MIN;
                        if order > 1 {
                            v1_init[order - 1] = i16::MAX;
                        }
                    }
                    let mut exp_buf = vec![C16; off + order + 6];
                    exp_buf[off..off + order].copy_from_slice(&v1_init);
                    let exp_ret = scalarproduct_and_madd_int16_oracle(
                        &mut exp_buf[off..off + order],
                        &v2,
                        &v3,
                        order,
                        mul,
                    );

                    let mut sbuf = vec![C16; off + order + 6];
                    sbuf[off..off + order].copy_from_slice(&v1_init);
                    let sret = scalarproduct_and_madd_int16_scalar(
                        &mut sbuf[off..off + order],
                        &v2,
                        &v3,
                        order,
                        mul,
                    );
                    assert_eq!(sbuf, exp_buf, "scalar i16 order={order} off={off} seed={seed} mul={mul}");
                    assert_eq!(sret, exp_ret, "scalar ret i16 order={order} mul={mul}");

                    let mut buf = vec![C16; off + order + 6];
                    buf[off..off + order].copy_from_slice(&v1_init);
                    let dret = scalarproduct_and_madd_int16(
                        &mut buf[off..off + order],
                        &v2,
                        &v3,
                        order,
                        mul,
                    );
                    assert_eq!(buf, exp_buf, "dispatch i16 order={order} off={off} seed={seed} mul={mul}");
                    assert_eq!(dret, exp_ret, "dispatch ret i16 order={order} mul={mul}");
                    assert_eq!(buf, sbuf);
                    // Canaries before and after the modified slice.
                    assert!(buf[..off].iter().all(|&v| v == C16));
                    assert!(buf[off + order..].iter().all(|&v| v == C16));
                }
            }
        }
    }

    // Edge arrays at order 32 (AVX2 path) and order 18 (scalar fallback).
    for &order in &[18usize, 32, 64] {
        for variant in 0..7 {
            let v1_init = edge_i16(order, variant);
            let v2 = edge_i16(order, variant + 1);
            let v3 = edge_i16(order, variant + 2);
            for &mul in &[-32768i32, -1, 0, 1, 3, 32767] {
                let mut a = v1_init.clone();
                let mut b = v1_init.clone();
                let ar = scalarproduct_and_madd_int16_oracle(&mut a, &v2, &v3, order, mul);
                let br = scalarproduct_and_madd_int16(&mut b, &v2, &v3, order, mul);
                assert_eq!(b, a, "edge i16 order={order} variant={variant} mul={mul}");
                assert_eq!(br, ar);
            }
        }
    }
}

#[test]
fn scalarproduct_and_madd_int32_matches_scalar_oracle_and_canaries() {
    const C16: i16 = 0x6D6D;
    let muls = [
        0i32,
        1,
        -1,
        2,
        -3,
        0x1234,
        -32768,
        32767,
        0x7FFF_0001u32 as i32,
        i32::MAX,
        i32::MIN,
        0x1234_5678,
    ];
    let orders = [0usize, 2, 4, 6, 8, 10, 16, 18, 24, 32, 48, 64, 128];
    for &order in &orders {
        for &off in &[0usize, 1, 3, 7] {
            for seed in [0u32, 1, 7, 0xABCD_1234] {
                for &mul in &muls {
                    let v1_init = pattern_i16(order, seed ^ 0x44);
                    let v2 = pattern_i32(order, seed ^ 0x55);
                    let v3 = pattern_i16(order, seed ^ 0x66);

                    let mut exp_buf = vec![C16; off + order + 6];
                    exp_buf[off..off + order].copy_from_slice(&v1_init);
                    let exp_ret = scalarproduct_and_madd_int32_oracle(
                        &mut exp_buf[off..off + order],
                        &v2,
                        &v3,
                        order,
                        mul,
                    );

                    let mut sbuf = vec![C16; off + order + 6];
                    sbuf[off..off + order].copy_from_slice(&v1_init);
                    let sret = scalarproduct_and_madd_int32_scalar(
                        &mut sbuf[off..off + order],
                        &v2,
                        &v3,
                        order,
                        mul,
                    );
                    assert_eq!(sbuf, exp_buf, "scalar i32 order={order} off={off} seed={seed} mul={mul}");
                    assert_eq!(sret, exp_ret, "scalar ret i32 order={order} mul={mul}");

                    let mut buf = vec![C16; off + order + 6];
                    buf[off..off + order].copy_from_slice(&v1_init);
                    let dret = scalarproduct_and_madd_int32(
                        &mut buf[off..off + order],
                        &v2,
                        &v3,
                        order,
                        mul,
                    );
                    assert_eq!(buf, exp_buf, "dispatch i32 order={order} off={off} seed={seed} mul={mul}");
                    assert_eq!(dret, exp_ret, "dispatch ret i32 order={order} mul={mul}");
                    assert_eq!(buf, sbuf);
                    assert!(buf[..off].iter().all(|&v| v == C16));
                    assert!(buf[off + order..].iter().all(|&v| v == C16));
                }
            }
        }
    }

    for &order in &[10usize, 16, 32, 64] {
        for variant in 0..7 {
            let v1_init = edge_i16(order, variant);
            let v2 = edge_i32(order, variant + 1);
            let v3 = edge_i16(order, variant + 2);
            for &mul in &[-32768i32, -1, 0, 1, 3, 32767] {
                let mut a = v1_init.clone();
                let mut b = v1_init.clone();
                let ar = scalarproduct_and_madd_int32_oracle(&mut a, &v2, &v3, order, mul);
                let br = scalarproduct_and_madd_int32(&mut b, &v2, &v3, order, mul);
                assert_eq!(b, a, "edge i32 order={order} variant={variant} mul={mul}");
                assert_eq!(br, ar);
            }
        }
    }
}

#[test]
fn scalarproduct_and_madd_lane_position_sweep() {
    // Single-lane probes catch any missing/duplicated lane in the
    // horizontal reduction and any wrong element updated in v1.
    for &order in &[8usize, 16, 32, 48] {
        for p in 0..order {
            // int16 path.
            if order % 16 == 0 {
                for &(vp, wp) in &[(p, p), (p, (p + 1) % order)] {
                    let mut v1 = vec![0i16; order];
                    let mut v2 = vec![0i16; order];
                    v1[vp] = 3;
                    v2[wp] = 5;
                    let mut v3 = vec![0i16; order];
                    v3[p] = 7;
                    let mut scalar_v1 = v1.clone();
                    let sr = scalarproduct_and_madd_int16_scalar(&mut scalar_v1, &v2, &v3, order, 11);
                    let dr = scalarproduct_and_madd_int16(&mut v1, &v2, &v3, order, 11);
                    assert_eq!(dr, sr, "i16 lane order={order} p={p}");
                    assert_eq!(v1, scalar_v1, "i16 update order={order} p={p}");
                    let want_ret = if vp == wp { 15 } else { 0 };
                    assert_eq!(dr, want_ret, "i16 ret order={order} p={p}");
                    for i in 0..order {
                        let want = if i == p { 80 } else { 0 };
                        assert_eq!(v1[i], want, "i16 only lane {p} updated");
                    }
                }
            }
            // int32 path.
            if order % 8 == 0 {
                for &vp in &[p] {
                    let mut v1 = vec![0i16; order];
                    let mut v2 = vec![0i32; order];
                    v1[vp] = -3;
                    v2[p] = 0x0100_0005i32;
                    let mut v3 = vec![0i16; order];
                    v3[p] = 7;
                    let mut scalar_v1 = v1.clone();
                    let sr = scalarproduct_and_madd_int32_scalar(&mut scalar_v1, &v2, &v3, order, -11);
                    let dr = scalarproduct_and_madd_int32(&mut v1, &v2, &v3, order, -11);
                    assert_eq!(dr, sr, "i32 lane order={order} p={p}");
                    assert_eq!(v1, scalar_v1, "i32 update order={order} p={p}");
                    let want_ret = if vp == p { (-3i32).wrapping_mul(0x0100_0005) } else { 0 };
                    assert_eq!(dr, want_ret, "i32 ret order={order} p={p}");
                    for i in 0..order {
                        let want = if i == p { -80 } else { 0 };
                        assert_eq!(v1[i], want, "i32 only lane {p} updated");
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_dispatch_status_simd12() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    eprintln!("rustmpeg-simd wave337: AVX2 dispatch active = {avx2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2"));
    }
}
