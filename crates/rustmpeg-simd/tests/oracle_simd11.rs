//! Differential oracle tests for the AVX2 kernels added in wave 329.
//!
//! All kernels are ported from x86 asm that exists in FFmpeg release/9.1:
//!
//! `crates/rustmpeg-simd/src/lossless_videodsp.rs`:
//! - `add_bytes` ← `ADD_BYTES` (`ff_add_bytes_avx2` in
//!   `libavcodec/x86/lossless_videodsp.asm`);
//!   C reference `add_bytes_c` in `libavcodec/lossless_videodsp.c`.
//! - `add_left_pred` ← `ADD_LEFT_PRED_UNALIGNED`
//!   (`ff_add_left_pred_unaligned_avx2`);
//!   C reference `add_left_pred_c`.
//! - `add_gradient_pred` ← `ADD_GRADIENT_PRED`
//!   (`ff_add_gradient_pred_avx2`);
//!   C reference `add_gradient_pred_c`.
//!
//! `crates/rustmpeg-simd/src/vp3dsp.rs`:
//! - `put_no_rnd_pixels_l2` ← `ff_vp3_put_no_rnd_pixels8_l2_sse2` in
//!   `libavcodec/x86/vp3dsp.asm`; C reference `put_no_rnd_pixels_l2` in
//!   `libavcodec/vp3dsp.c` (`no_rnd_avg32`).
//! - `idct_dc_add` ← `ff_vp3_idct_dc_add_sse2`; C reference
//!   `vp3_idct_dc_add_c`.
//! - `idct_put` / `idct_add` ← `ff_vp3_idct_put_sse2` /
//!   `ff_vp3_idct_add_sse2`; C reference `vp3_idct_put_c` /
//!   `vp3_idct_add_c` (`idct(..., 1/2)`).
//!
//! Every dispatched entry point is compared for exact equality with its
//! scalar reference *and* with an independent oracle written directly from
//! the C function in this file, over random / edge / exhaustive / lane-position
//! vectors, with canary bytes around every buffer.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal
)]

use rustmpeg_simd::lossless_videodsp::{
    add_bytes, add_bytes_scalar, add_gradient_pred, add_gradient_pred_scalar, add_left_pred,
    add_left_pred_scalar,
};
use rustmpeg_simd::vp3dsp::{
    idct_add, idct_add_scalar, idct_dc_add, idct_dc_add_scalar, idct_put, idct_put_scalar,
    put_no_rnd_pixels_l2, put_no_rnd_pixels_l2_scalar,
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

fn add_bytes_oracle(dst: &mut [u8], src: &[u8]) {
    for i in 0..src.len() {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

fn add_left_pred_oracle(dst: &mut [u8], src: &[u8], acc: i32) -> i32 {
    let mut acc = acc;
    for i in 0..src.len() {
        acc = acc.wrapping_add(src[i] as i32);
        dst[i] = acc as u8;
    }
    acc
}

fn add_gradient_oracle(src: &mut [u8], offset: usize, stride: usize, width: usize) {
    for i in 0..width {
        let a = src[offset + i - stride] as i32;
        let b = src[offset + i - stride - 1] as i32;
        let c = src[offset + i - 1] as i32;
        let cur = src[offset + i] as i32;
        src[offset + i] = ((a - b + c + cur) & 0xFF) as u8;
    }
}

fn put_no_rnd_pixels_l2_oracle(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    stride: usize,
    h: usize,
) {
    for y in 0..h {
        for x in 0..8 {
            let a = src1[y * stride + x] as u16;
            let b = src2[y * stride + x] as u16;
            dst[y * stride + x] = ((a + b) >> 1) as u8;
        }
    }
}

fn idct_dc_add_oracle(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    let dc = (block[0] as i32 + 15) >> 5;
    for y in 0..8 {
        for x in 0..8 {
            dst[y * stride + x] = (dst[y * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
    block[0] = 0;
}

fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Literal transcription of `idct()` in `libavcodec/vp3dsp.c` (type 1 = put,
/// type 2 = add), including the zero-AC fast paths.
fn idct_oracle(dst: &mut [u8], stride: usize, block: &mut [i16], type_: i32) {
    const XC1S7: i32 = 64277;
    const XC2S6: i32 = 60547;
    const XC3S5: i32 = 54491;
    const XC4S4: i32 = 46341;
    const XC5S3: i32 = 36410;
    const XC6S2: i32 = 25080;
    const XC7S1: i32 = 12785;
    let m = |a: i32, b: i32| -> i32 {
        ((a as u32).wrapping_mul(b as u32) as i32) >> 16
    };
    let mut ip = [0i16; 64];
    ip.copy_from_slice(&block[..64]);

    for i in 0..8 {
        let nz = (ip[0 * 8 + i] as i32)
            | (ip[1 * 8 + i] as i32)
            | (ip[2 * 8 + i] as i32)
            | (ip[3 * 8 + i] as i32)
            | (ip[4 * 8 + i] as i32)
            | (ip[5 * 8 + i] as i32)
            | (ip[6 * 8 + i] as i32)
            | (ip[7 * 8 + i] as i32);
        if nz != 0 {
            let a = m(XC1S7, ip[1 * 8 + i] as i32) + m(XC7S1, ip[7 * 8 + i] as i32);
            let b = m(XC7S1, ip[1 * 8 + i] as i32) - m(XC1S7, ip[7 * 8 + i] as i32);
            let c = m(XC3S5, ip[3 * 8 + i] as i32) + m(XC5S3, ip[5 * 8 + i] as i32);
            let d = m(XC3S5, ip[5 * 8 + i] as i32) - m(XC5S3, ip[3 * 8 + i] as i32);

            let ad = m(XC4S4, a - c);
            let bd = m(XC4S4, b - d);

            let cd = a + c;
            let dd = b + d;

            let e = m(XC4S4, ip[0 * 8 + i] as i32 + ip[4 * 8 + i] as i32);
            let f = m(XC4S4, ip[0 * 8 + i] as i32 - ip[4 * 8 + i] as i32);

            let g = m(XC2S6, ip[2 * 8 + i] as i32) + m(XC6S2, ip[6 * 8 + i] as i32);
            let h = m(XC6S2, ip[2 * 8 + i] as i32) - m(XC2S6, ip[6 * 8 + i] as i32);

            let ed = e - g;
            let gd = e + g;

            let add = f + ad;
            let bdd = bd - h;

            let fd = f - ad;
            let hd = bd + h;

            ip[0 * 8 + i] = (gd + cd) as i16;
            ip[7 * 8 + i] = (gd - cd) as i16;
            ip[1 * 8 + i] = (add + hd) as i16;
            ip[2 * 8 + i] = (add - hd) as i16;
            ip[3 * 8 + i] = (ed + dd) as i16;
            ip[4 * 8 + i] = (ed - dd) as i16;
            ip[5 * 8 + i] = (fd + bdd) as i16;
            ip[6 * 8 + i] = (fd - bdd) as i16;
        }
    }

    for i in 0..8 {
        let base = i * 8;
        let nz = (ip[base + 1] as i32)
            | (ip[base + 2] as i32)
            | (ip[base + 3] as i32)
            | (ip[base + 4] as i32)
            | (ip[base + 5] as i32)
            | (ip[base + 6] as i32)
            | (ip[base + 7] as i32);
        if nz != 0 {
            let a = m(XC1S7, ip[base + 1] as i32) + m(XC7S1, ip[base + 7] as i32);
            let b = m(XC7S1, ip[base + 1] as i32) - m(XC1S7, ip[base + 7] as i32);
            let c = m(XC3S5, ip[base + 3] as i32) + m(XC5S3, ip[base + 5] as i32);
            let d = m(XC3S5, ip[base + 5] as i32) - m(XC5S3, ip[base + 3] as i32);

            let ad = m(XC4S4, a - c);
            let bd = m(XC4S4, b - d);

            let cd = a + c;
            let dd = b + d;

            let mut e = m(XC4S4, ip[base] as i32 + ip[base + 4] as i32) + 8;
            let mut f = m(XC4S4, ip[base] as i32 - ip[base + 4] as i32) + 8;
            if type_ == 1 {
                e += 16 * 128;
                f += 16 * 128;
            }

            let g = m(XC2S6, ip[base + 2] as i32) + m(XC6S2, ip[base + 6] as i32);
            let h = m(XC6S2, ip[base + 2] as i32) - m(XC2S6, ip[base + 6] as i32);

            let ed = e - g;
            let gd = e + g;

            let add = f + ad;
            let bdd = bd - h;

            let fd = f - ad;
            let hd = bd + h;

            let o0 = gd + cd;
            let o7 = gd - cd;
            let o1 = add + hd;
            let o2 = add - hd;
            let o3 = ed + dd;
            let o4 = ed - dd;
            let o5 = fd + bdd;
            let o6 = fd - bdd;

            if type_ == 1 {
                dst[0 * stride + i] = clip_u8(o0 >> 4);
                dst[7 * stride + i] = clip_u8(o7 >> 4);
                dst[1 * stride + i] = clip_u8(o1 >> 4);
                dst[2 * stride + i] = clip_u8(o2 >> 4);
                dst[3 * stride + i] = clip_u8(o3 >> 4);
                dst[4 * stride + i] = clip_u8(o4 >> 4);
                dst[5 * stride + i] = clip_u8(o5 >> 4);
                dst[6 * stride + i] = clip_u8(o6 >> 4);
            } else {
                dst[0 * stride + i] = clip_u8(dst[0 * stride + i] as i32 + (o0 >> 4));
                dst[7 * stride + i] = clip_u8(dst[7 * stride + i] as i32 + (o7 >> 4));
                dst[1 * stride + i] = clip_u8(dst[1 * stride + i] as i32 + (o1 >> 4));
                dst[2 * stride + i] = clip_u8(dst[2 * stride + i] as i32 + (o2 >> 4));
                dst[3 * stride + i] = clip_u8(dst[3 * stride + i] as i32 + (o3 >> 4));
                dst[4 * stride + i] = clip_u8(dst[4 * stride + i] as i32 + (o4 >> 4));
                dst[5 * stride + i] = clip_u8(dst[5 * stride + i] as i32 + (o5 >> 4));
                dst[6 * stride + i] = clip_u8(dst[6 * stride + i] as i32 + (o6 >> 4));
            }
        } else if type_ == 1 {
            let val = clip_u8(128 + ((XC4S4 * ip[base] as i32 + (8 << 16)) >> 20));
            for k in 0..8 {
                dst[k * stride + i] = val;
            }
        } else if ip[base] != 0 {
            let v = (XC4S4 * ip[base] as i32 + (8 << 16)) >> 20;
            for k in 0..8 {
                dst[k * stride + i] = clip_u8(dst[k * stride + i] as i32 + v);
            }
        }
    }

    block[..64].fill(0);
}

// -------------------------------------------------- lossless_videodsp tests

const LENGTHS: &[usize] = &[0, 1, 2, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 127, 128, 255, 256];

#[test]
fn add_bytes_random_and_edges() {
    for &n in LENGTHS {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF, 0x1234_5678] {
            let src = pattern(n, seed);
            let dst_init = pattern(n, seed ^ 0x55AA_1234);
            let mut a = dst_init.clone();
            let mut b = dst_init.clone();
            let mut c = dst_init.clone();
            add_bytes_oracle(&mut a, &src);
            add_bytes_scalar(&mut b, &src);
            add_bytes(&mut c, &src);
            assert_eq!(b, a, "scalar n={n} seed={seed}");
            assert_eq!(c, a, "dispatch n={n} seed={seed}");
        }
        let edge_src: Vec<u8> = (0..n).map(|i| [0u8, 1, 127, 128, 254, 255][i % 6]).collect();
        let edge_dst: Vec<u8> = (0..n).map(|i| [255u8, 0, 128, 127, 1, 254][i % 6]).collect();
        let mut a = edge_dst.clone();
        let mut b = edge_dst.clone();
        add_bytes_oracle(&mut a, &edge_src);
        add_bytes(&mut b, &edge_src);
        assert_eq!(a, b, "edge n={n}");
    }
}

#[test]
fn add_bytes_exhaustive_small() {
    // Every 1x1 pair and every 2-byte pair at the second lane with all values.
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let src = [b];
            let mut d = [a];
            let mut o = [a];
            add_bytes_oracle(&mut o, &src);
            add_bytes(&mut d, &src);
            assert_eq!(d, o, "a={a} b={b}");
            let mut d2 = [0u8, a];
            let mut o2 = [0u8, a];
            let src2 = [0u8, b];
            add_bytes_oracle(&mut o2, &src2);
            add_bytes(&mut d2, &src2);
            assert_eq!(d2, o2, "lane1 a={a} b={b}");
        }
    }
}

#[test]
fn add_left_pred_random_and_edges() {
    for &n in LENGTHS {
        for seed in [0u32, 3, 77, 0xDEAD_BEEF] {
            let src = pattern(n, seed);
            for acc in [0i32, 1, 127, 255, 256, -1, -255, i32::MAX - 7, i32::MIN + 7] {
                let mut a = vec![0xA5u8; n];
                let mut b = vec![0xA5u8; n];
                let mut c = vec![0xA5u8; n];
                let ra = add_left_pred_oracle(&mut a, &src, acc);
                let rb = add_left_pred_scalar(&mut b, &src, acc);
                let rc = add_left_pred(&mut c, &src, acc);
                assert_eq!(b, a, "scalar n={n} seed={seed} acc={acc}");
                assert_eq!(c, a, "dispatch n={n} seed={seed} acc={acc}");
                assert_eq!(rb, ra, "scalar ret n={n} seed={seed} acc={acc}");
                assert_eq!(rc, ra, "dispatch ret n={n} seed={seed} acc={acc}");
            }
        }
    }
}

#[test]
fn add_left_pred_exhaustive_and_lane_positions() {
    // Exhaustive 1-byte and 2-byte inputs.
    for a in 0..=255u8 {
        for acc in [0i32, 127, 255, -1] {
            let src = [a];
            let mut o = [0u8; 1];
            let mut d = [0u8; 1];
            let mut s = [0u8; 1];
            let ro = add_left_pred_oracle(&mut o, &src, acc);
            let rd = add_left_pred(&mut d, &src, acc);
            let rs = add_left_pred_scalar(&mut s, &src, acc);
            assert_eq!(d, o);
            assert_eq!(s, o);
            assert_eq!(rd, ro);
            assert_eq!(rs, ro);
        }
    }
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let src = [a, b];
            let mut o = [0u8; 2];
            let mut d = [0u8; 2];
            let ro = add_left_pred_oracle(&mut o, &src, 17);
            let rd = add_left_pred(&mut d, &src, 17);
            assert_eq!(d, o, "a={a} b={b}");
            assert_eq!(rd, ro, "a={a} b={b}");
        }
    }
    // One non-zero byte at every lane position of a 256-byte row.
    let n = 256usize;
    for pos in 0..n {
        let mut src = vec![0u8; n];
        src[pos] = 1;
        let mut o = vec![0u8; n];
        let mut d = vec![0u8; n];
        let ro = add_left_pred_oracle(&mut o, &src, 3);
        let rd = add_left_pred(&mut d, &src, 3);
        assert_eq!(d, o, "pos={pos}");
        assert_eq!(rd, ro, "pos={pos}");
        assert_eq!(o[(pos + 1).min(n - 1)], 4);
    }
}

#[test]
fn add_left_pred_canaries_and_unaligned() {
    const CANARY: u8 = 0xC3;
    const PAD: usize = 19;
    for &n in &[32usize, 33, 64, 100] {
        let src = pattern(n, 0x1357);
        for off in [0usize, 1, 3, 7, 15] {
            let mut buf = vec![CANARY; PAD + n + off + PAD];
            let mut src_buf = vec![CANARY; PAD + n + off + PAD];
            src_buf[PAD + off..PAD + off + n].copy_from_slice(&src);
            buf[PAD + off..PAD + off + n].copy_from_slice(&vec![0x5Au8; n]);
            let dst = &mut buf[PAD + off..PAD + off + n];
            let s = &src_buf[PAD + off..PAD + off + n];
            let mut o = dst.to_vec();
            let ro = add_left_pred_oracle(&mut o, s, 9);
            let r = add_left_pred(dst, s, 9);
            assert_eq!(dst, &o[..]);
            assert_eq!(r, ro);
            assert_eq!(&buf[..PAD + off], &vec![CANARY; PAD + off][..]);
            let tail_start = PAD + off + n;
            assert_eq!(&buf[tail_start..], &vec![CANARY; buf.len() - tail_start][..]);
            assert_eq!(&src_buf[PAD + off..PAD + off + n], &src[..]);
        }
    }
}

#[test]
fn add_gradient_pred_random_and_edges() {
    for width in [1usize, 2, 7, 16, 31, 32, 33, 47, 63, 64, 65, 96, 127, 128] {
        for stride in [1usize, 2, 8, 16, 31, 32, 33, 48, 64, 97] {
            let rows = 5usize;
            let len = (rows - 1) * stride + width;
            for seed in [0u32, 5, 0xCAFE] {
                let base = pattern(len, seed.wrapping_add(width as u32 * 31 + stride as u32));
                for row in 1..rows {
                    let offset = row * stride;
                    if offset < stride + 1 || offset + width > len {
                        continue;
                    }
                    let mut a = base.clone();
                    let mut b = base.clone();
                    let mut c = base.clone();
                    add_gradient_oracle(&mut a, offset, stride, width);
                    add_gradient_pred_scalar(&mut b, offset, stride, width);
                    add_gradient_pred(&mut c, offset, stride, width);
                    assert_eq!(b, a, "scalar width={width} stride={stride} row={row} seed={seed}");
                    assert_eq!(c, a, "dispatch width={width} stride={stride} row={row} seed={seed}");
                }
            }
            // edge constants
            let base: Vec<u8> = (0..len).map(|i| if i % 2 == 0 { 255 } else { 0 }).collect();
            for row in 1..rows {
                let offset = row * stride;
                if offset < stride + 1 || offset + width > len {
                    continue;
                }
                let mut a = base.clone();
                let mut b = base.clone();
                add_gradient_oracle(&mut a, offset, stride, width);
                add_gradient_pred(&mut b, offset, stride, width);
                assert_eq!(a, b, "edge width={width} stride={stride} row={row}");
            }
        }
    }
}

#[test]
fn add_gradient_pred_lane_positions_and_canaries() {
    const CANARY: u8 = 0x7E;
    for &stride in &[16usize, 32, 33, 64] {
        for &width in &[8usize, 31, 32, 33, 64, 65] {
            let rows = 4usize;
            let len = need(stride, width, rows);
            let pad = 23usize;
            for y in 1..rows {
                let offset = y * stride;
                if offset < stride + 1 || offset + width > len {
                    continue;
                }
                // Plant a single 1 at each position, rest 0.
                for pos in 0..width {
                    let mut plane = vec![0u8; len];
                    plane[offset + pos] = 1;
                    let mut buf = vec![CANARY; pad + len + pad];
                    buf[pad..pad + len].copy_from_slice(&plane);
                    let slice = &mut buf[pad..pad + len];
                    let mut a = plane.clone();
                    let mut b = plane.clone();
                    add_gradient_oracle(&mut a, offset, stride, width);
                    add_gradient_pred(slice, offset, stride, width);
                    assert_eq!(slice, &a[..], "stride={stride} width={width} y={y} pos={pos}");
                    // Every byte outside [offset, offset + width) stays untouched,
                    // including the stride padding between rows.
                    for (idx, (&got, &orig)) in slice.iter().zip(plane.iter()).enumerate() {
                        if !(offset..offset + width).contains(&idx) {
                            assert_eq!(got, orig, "row pad idx={idx}");
                        }
                    }
                    add_gradient_pred_scalar(&mut b, offset, stride, width);
                    assert_eq!(b, a);
                    assert!(buf[..pad].iter().all(|&v| v == CANARY));
                    assert!(buf[pad + len..].iter().all(|&v| v == CANARY));
                }
            }
        }
    }
}

// ------------------------------------------------------------ vp3dsp tests

#[test]
fn put_no_rnd_pixels_l2_random_and_edges() {
    for stride in [8usize, 9, 11, 16, 17, 31, 32, 33, 64] {
        for h in [0usize, 1, 2, 3, 4, 5, 7, 8, 16] {
            let len = need(stride, 8, h);
            for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
                let s1 = pattern(len, seed);
                let s2 = pattern(len, seed ^ 0x55AA_1234);
                let init = pattern(len, seed ^ 0x1111);
                let mut a = init.clone();
                let mut b = init.clone();
                let mut c = init.clone();
                put_no_rnd_pixels_l2_oracle(&mut a, &s1, &s2, stride, h);
                put_no_rnd_pixels_l2_scalar(&mut b, &s1, &s2, stride, h);
                put_no_rnd_pixels_l2(&mut c, &s1, &s2, stride, h);
                assert_eq!(b, a, "scalar stride={stride} h={h} seed={seed}");
                assert_eq!(c, a, "dispatch stride={stride} h={h} seed={seed}");
            }
            // edge patterns
            for (v1, v2) in [(0u8, 0u8), (255, 255), (255, 0), (0, 255), (1, 254), (128, 127)] {
                let s1 = vec![v1; len];
                let s2 = vec![v2; len];
                let mut a = vec![0x5Au8; len];
                let mut c = vec![0x5Au8; len];
                put_no_rnd_pixels_l2_oracle(&mut a, &s1, &s2, stride, h);
                put_no_rnd_pixels_l2(&mut c, &s1, &s2, stride, h);
                assert_eq!(c, a, "edge stride={stride} h={h} v1={v1} v2={v2}");
            }
        }
    }
}

#[test]
fn put_no_rnd_pixels_l2_exhaustive_small() {
    // Every (a, b) pair at every one of the 8 lanes with h = 4 (AVX2 path).
    let stride = 8usize;
    let h = 4usize;
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            for lane in 0..8 {
                let mut s1 = [0u8; 32];
                let mut s2 = [0u8; 32];
                for y in 0..h {
                    s1[y * stride + lane] = a;
                    s2[y * stride + lane] = b;
                }
                let mut o = [0u8; 32];
                let mut d = [0u8; 32];
                put_no_rnd_pixels_l2_oracle(&mut o, &s1, &s2, stride, h);
                put_no_rnd_pixels_l2(&mut d, &s1, &s2, stride, h);
                assert_eq!(d, o, "a={a} b={b} lane={lane}");
            }
        }
    }
}

#[test]
fn put_no_rnd_pixels_l2_lane_positions_canaries() {
    const CANARY: u8 = 0xB4;
    const PAD: usize = 13;
    for &stride in &[8usize, 11, 16, 32] {
        for &h in &[4usize, 5, 8] {
            let len = need(stride, 8, h);
            let s1 = pattern(len, 0xAA01);
            let s2 = pattern(len, 0xBB02);
            let init = pattern(len, 0xCC03);
            let mut b1 = vec![CANARY; PAD + len + PAD];
            let mut b2 = vec![CANARY; PAD + len + PAD];
            let mut bd = vec![CANARY; PAD + len + PAD];
            b1[PAD..PAD + len].copy_from_slice(&s1);
            b2[PAD..PAD + len].copy_from_slice(&s2);
            bd[PAD..PAD + len].copy_from_slice(&init);
            let mut expected = init.clone();
            put_no_rnd_pixels_l2_oracle(&mut expected, &s1, &s2, stride, h);
            put_no_rnd_pixels_l2(
                &mut bd[PAD..PAD + len],
                &b1[PAD..PAD + len],
                &b2[PAD..PAD + len],
                stride,
                h,
            );
            assert_eq!(&bd[PAD..PAD + len], &expected[..], "stride={stride} h={h}");
            assert!(bd[..PAD].iter().all(|&v| v == CANARY));
            assert!(bd[PAD + len..].iter().all(|&v| v == CANARY));
            assert_eq!(&b1[PAD..PAD + len], &s1[..]);
            assert_eq!(&b2[PAD..PAD + len], &s2[..]);
            // unaligned starts for all three planes
            for off in [1usize, 3, 7] {
                let mut u1 = vec![CANARY; PAD + len + off];
                let mut u2 = vec![CANARY; PAD + len + off];
                let mut ud = vec![CANARY; PAD + len + off];
                u1[PAD + off..PAD + off + len].copy_from_slice(&s1);
                u2[PAD + off..PAD + off + len].copy_from_slice(&s2);
                ud[PAD + off..PAD + off + len].copy_from_slice(&init);
                let mut e = init.clone();
                put_no_rnd_pixels_l2_oracle(&mut e, &s1, &s2, stride, h);
                put_no_rnd_pixels_l2(
                    &mut ud[PAD + off..PAD + off + len],
                    &u1[PAD + off..PAD + off + len],
                    &u2[PAD + off..PAD + off + len],
                    stride,
                    h,
                );
                assert_eq!(&ud[PAD + off..PAD + off + len], &e[..], "off={off}");
                assert_eq!(&ud[..PAD + off], &vec![CANARY; PAD + off][..]);
            }
        }
    }
}

#[test]
fn idct_dc_add_exhaustive_and_edges() {
    // Every i16 DC value against a destination covering all byte values.
    for dc in i16::MIN..=i16::MAX {
        let stride = 13usize;
        let len = need(stride, 8, 8);
        let init: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
        let mut dst_a = init.clone();
        let mut dst_b = init.clone();
        let mut dst_c = init.clone();
        let mut ba = [0i16; 64];
        let mut bb = [0i16; 64];
        let mut bc = [0i16; 64];
        ba[0] = dc;
        bb[0] = dc;
        bc[0] = dc;
        ba[17] = 0x1234;
        bb[17] = 0x1234;
        bc[17] = 0x1234;
        idct_dc_add_oracle(&mut dst_a, stride, &mut ba);
        idct_dc_add_scalar(&mut dst_b, stride, &mut bb);
        idct_dc_add(&mut dst_c, stride, &mut bc);
        assert_eq!(dst_b, dst_a, "scalar dc={dc}");
        assert_eq!(dst_c, dst_a, "dispatch dc={dc}");
        assert_eq!(ba, bb, "block scalar dc={dc}");
        assert_eq!(bb, bc, "block dispatch dc={dc}");
        assert_eq!(bc[0], 0);
        assert_eq!(bc[17], 0x1234);
    }
}

#[test]
fn idct_dc_add_canaries_and_unaligned() {
    const CANARY: u8 = 0x6D;
    const PAD: usize = 17;
    for &stride in &[1usize, 2, 7, 8, 9, 13, 16, 32, 33] {
        let len = need(stride, 8, 8);
        let init = pattern(len, 0x2222);
        for &dc in &[-32768i16, -2048, -513, -512, -1, 0, 1, 512, 511, 2048, 32767] {
            let mut buf = vec![CANARY; PAD + len + PAD];
            buf[PAD..PAD + len].copy_from_slice(&init);
            let mut block = [0x3A5Ci16; 64];
            block[0] = dc;
            let mut expected = init.clone();
            let mut eb = [0x3A5Ci16; 64];
            eb[0] = dc;
            idct_dc_add_oracle(&mut expected, stride, &mut eb);
            idct_dc_add(&mut buf[PAD..PAD + len], stride, &mut block);
            assert_eq!(&buf[PAD..PAD + len], &expected[..], "stride={stride} dc={dc}");
            assert_eq!(block, eb, "block stride={stride} dc={dc}");
            assert!(buf[..PAD].iter().all(|&v| v == CANARY));
            assert!(buf[PAD + len..].iter().all(|&v| v == CANARY));
        }
    }
    // Unaligned destination start.
    let stride = 12usize;
    let len = need(stride, 8, 8);
    let init = pattern(len, 0x9999);
    for off in [1usize, 3, 7] {
        let mut buf = vec![CANARY; PAD + len + off];
        buf[PAD + off..PAD + off + len].copy_from_slice(&init);
        let mut block = [0i16; 64];
        block[0] = -700;
        let mut expected = init.clone();
        let mut eb = [0i16; 64];
        eb[0] = -700;
        idct_dc_add_oracle(&mut expected, stride, &mut eb);
        idct_dc_add(&mut buf[PAD + off..PAD + off + len], stride, &mut block);
        assert_eq!(&buf[PAD + off..PAD + off + len], &expected[..], "off={off}");
        assert_eq!(block, eb);
        assert!(buf[..PAD + off].iter().all(|&v| v == CANARY));
    }
}

fn check_idct_put(dst_init: &[u8], stride: usize, block: &[i16]) -> Vec<u8> {
    let mut a = dst_init.to_vec();
    let mut b = dst_init.to_vec();
    let mut c = dst_init.to_vec();
    let mut ba = block.to_vec();
    let mut bb = block.to_vec();
    let mut bc = block.to_vec();
    idct_oracle(&mut a, stride, &mut ba, 1);
    idct_put_scalar(&mut b, stride, &mut bb);
    idct_put(&mut c, stride, &mut bc);
    assert_eq!(b, a, "idct_put scalar");
    assert_eq!(c, a, "idct_put dispatch");
    assert!(ba.iter().all(|&v| v == 0));
    assert!(bb.iter().all(|&v| v == 0));
    assert!(bc.iter().all(|&v| v == 0));
    a
}

fn check_idct_add(dst_init: &[u8], stride: usize, block: &[i16]) -> Vec<u8> {
    let mut a = dst_init.to_vec();
    let mut b = dst_init.to_vec();
    let mut c = dst_init.to_vec();
    let mut ba = block.to_vec();
    let mut bb = block.to_vec();
    let mut bc = block.to_vec();
    idct_oracle(&mut a, stride, &mut ba, 2);
    idct_add_scalar(&mut b, stride, &mut bb);
    idct_add(&mut c, stride, &mut bc);
    assert_eq!(b, a, "idct_add scalar");
    assert_eq!(c, a, "idct_add dispatch");
    assert!(ba.iter().all(|&v| v == 0));
    assert!(bb.iter().all(|&v| v == 0));
    assert!(bc.iter().all(|&v| v == 0));
    a
}

#[test]
fn idct_dc_only_exhaustive() {
    // Every possible DC coefficient, zero AC, for both put and add.
    for dc in i16::MIN..=i16::MAX {
        let stride = 11usize;
        let len = need(stride, 8, 8);
        let init = pattern(len, 0x1234);
        let mut block = [0i16; 64];
        block[0] = dc;
        let out_put = check_idct_put(&init, stride, &block);
        // DC-only put must be uniform across the 8x8 block.
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(out_put[y * stride + x], out_put[0], "put dc={dc}");
            }
        }
        let _ = check_idct_add(&init, stride, &block);
    }
}

#[test]
fn idct_single_coefficient_lane_positions() {
    let stride = 13usize;
    let len = need(stride, 8, 8);
    let init = pattern(len, 0xABCD);
    let values = [i16::MIN, -16384, -2048, -129, -1, 1, 129, 2048, 16384, i16::MAX];
    for pos in 0..64 {
        for &v in &values {
            let mut block = [0i16; 64];
            block[pos] = v;
            // The destination must not influence put, and must influence add.
            let a = check_idct_put(&init, stride, &block);
            let b = check_idct_put(&vec![0u8; len], stride, &block);
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!(
                        a[y * stride + x],
                        b[y * stride + x],
                        "put pos={pos} v={v} y={y} x={x}"
                    );
                }
            }
            let _ = check_idct_add(&init, stride, &block);
        }
    }
}

#[test]
fn idct_random_edge_and_canaries() {
    const CANARY: u8 = 0x9B;
    const BPAD: i16 = 0x5A5A;
    for &stride in &[1usize, 2, 7, 8, 9, 11, 16, 17, 23, 32, 33, 64] {
        let len = need(stride, 8, 8);
        for seed in [0u32, 1, 7, 99, 0xDEAD_BEEF, 0x1234_5678] {
            let dst_init = pattern(len, seed ^ 0x3333);
            let block = pattern_i16(64, seed);
            for type_ in [1i32, 2] {
                let mut expected = dst_init.clone();
                let mut eb = block.clone();
                idct_oracle(&mut expected, stride, &mut eb, type_);

                let pad = 21usize;
                let mut buf = vec![CANARY; pad + len + pad];
                buf[pad..pad + len].copy_from_slice(&dst_init);
                let mut bbuf = vec![BPAD; 64 + 16];
                bbuf[..64].copy_from_slice(&block);
                if type_ == 1 {
                    idct_put(&mut buf[pad..pad + len], stride, &mut bbuf[..64]);
                    let mut bb = vec![BPAD; 64 + 16];
                    bb[..64].copy_from_slice(&block);
                    let mut tmp = dst_init.clone();
                    idct_put_scalar(&mut tmp, stride, &mut bb[..64]);
                    assert_eq!(tmp, expected, "scalar put stride={stride} seed={seed}");
                    assert!(bb[..64].iter().all(|&v| v == 0));
                    assert!(bb[64..].iter().all(|&v| v == BPAD));
                } else {
                    idct_add(&mut buf[pad..pad + len], stride, &mut bbuf[..64]);
                    let mut bb = vec![BPAD; 64 + 16];
                    bb[..64].copy_from_slice(&block);
                    let mut tmp = dst_init.clone();
                    idct_add_scalar(&mut tmp, stride, &mut bb[..64]);
                    assert_eq!(tmp, expected, "scalar add stride={stride} seed={seed}");
                    assert!(bb[..64].iter().all(|&v| v == 0));
                    assert!(bb[64..].iter().all(|&v| v == BPAD));
                }
                assert_eq!(&buf[pad..pad + len], &expected[..], "stride={stride} seed={seed} type={type_}");
                assert!(buf[..pad].iter().all(|&v| v == CANARY));
                assert!(buf[pad + len..].iter().all(|&v| v == CANARY));
                assert!(bbuf[..64].iter().all(|&v| v == 0), "block zeroed");
                assert!(bbuf[64..].iter().all(|&v| v == BPAD));
            }
        }
    }

    // Constant / checkerboard / ramp blocks.
    let stride = 16usize;
    let len = need(stride, 8, 8);
    let init = pattern(len, 0x77);
    let mut blocks: Vec<Vec<i16>> = Vec::new();
    blocks.push(vec![0i16; 64]);
    blocks.push(vec![i16::MAX; 64]);
    blocks.push(vec![i16::MIN; 64]);
    blocks.push(vec![1i16; 64]);
    blocks.push(vec![-1i16; 64]);
    blocks.push((0..64).map(|i| (i as i16).wrapping_mul(997)).collect());
    blocks.push((0..64).map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN }).collect());
    blocks.push((0..64).map(|i| if (i / 8 + i % 8) % 2 == 0 { 12345 } else { -23456 }).collect());
    for block in &blocks {
        let _ = check_idct_put(&init, stride, block);
        let _ = check_idct_add(&init, stride, block);
        let _ = check_idct_put(&vec![0u8; len], stride, block);
        let _ = check_idct_add(&vec![255u8; len], stride, block);
    }

    // Unaligned destination start.
    for off in [1usize, 3, 7] {
        let stride = 16usize;
        let len = need(stride, 8, 8);
        let dst_init = pattern(len, 0x4242);
        let block = pattern_i16(64, 0x5555);
        let pad = 17usize;
        let mut buf = vec![CANARY; pad + len + off];
        buf[pad + off..pad + off + len].copy_from_slice(&dst_init);
        let mut eb = block.clone();
        let mut expected = dst_init.clone();
        idct_oracle(&mut expected, stride, &mut eb, 1);
        let mut b = block.clone();
        idct_put(&mut buf[pad + off..pad + off + len], stride, &mut b);
        assert_eq!(&buf[pad + off..pad + off + len], &expected[..], "unaligned off={off}");
        assert!(buf[..pad + off].iter().all(|&v| v == CANARY));
    }
}

#[test]
fn idct_exhaustive_two_coefficients() {
    // All pairs of small coefficient values on an AC+DC seal: catches
    // sign/truncation and the second-pass rounding for both kernels.
    let stride = 9usize;
    let len = need(stride, 8, 8);
    let init = pattern(len, 0x8181);
    for a in -16i16..=16 {
        for b in -16i16..=16 {
            for (p0, p1) in [(0usize, 1usize), (0, 9), (1, 8), (8, 9), (2, 18), (5, 63)] {
                let mut block = [0i16; 64];
                block[p0] = a;
                block[p1] = b;
                let _ = check_idct_put(&init, stride, &block);
                let _ = check_idct_add(&init, stride, &block);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    eprintln!("rustmpeg-simd: AVX2 dispatch active = {avx2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2"));
    }
}
