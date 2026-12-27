//! Exhaustive differential oracle for `rustmpeg_simd::rv40dsp`.
//!
//! Ported from `libavcodec/x86/rv40dsp.asm` (FFmpeg release/9.1) plus the
//! C reference `libavcodec/rv40dsp.c`; the RV40 chroma MC x86 kernels
//! live in `libavcodec/x86/h264_chromamc.asm` (they reuse the H.264
//! bilinear code with the `ff_rv40_bias` table).
//!
//! Kernels covered:
//! - `RV40_LOWPASS`: `put/avg_rv40_qpel{8,16}_{h,v}_lowpass` (SSE2 8-wide,
//!   AVX2 16-wide extension, scalar C).
//! - `RV40_MC`: all twelve `put/avg_rv40_qpel{8,16}_mc{10,30,01,11,21,31,
//!   12,22,32,03,13,23}` plus `mc33` (`PIXOP2` `pixels{8,16}_xy2`).
//! - `RV40_CHROMA_MC`: `put/avg_rv40_chroma_mc{4,8}`.
//! - `RV40_WEIGHT_FUNC`: `rv40_weight_func_{rnd,nornd}_{8,16}`.
//! - Loop filters: `rv40_{h,v}_{weak,strong}_loop_filter` and
//!   `rv40_{h,v}_loop_filter_strength` (C-only upstream, no x86 asm).
//!
//! Oracles: (a) independent C transcriptions in this file (no code shared
//! with the module), (b) the module's `*_scalar` C reference, (c) the
//! dispatched SIMD paths.  Coverage: every tail length `h` (0..=20),
//! strides 8/16/17/32 (and negative/overlapping for the loop filters),
//! unaligned block origins, canary bytes around every buffer
//! (whole-buffer comparison), lane-position extremes, edge patterns
//! (0/255/alternating/gradient/LCG), all 64 chroma `(x,y)` pairs, all
//! `dmode` 0..=15, `chroma` 0/1, `edge` 0/1, `filter_p1/q1` 0/1, weight
//! pairs exhaustive in 0..=32 plus boundary/random 14-bit values, and the
//! `av_force_cpu_flags`/`av_set_cpu_flags_mask` dispatch levels
//! (scalar/sse2/avx/avx2).

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::identity_op,
    clippy::erasing_op,
    clippy::too_many_arguments
)]

use rustmpeg_simd::rv40dsp::{
    avg_pixels16_xy2, avg_pixels16_xy2_scalar, avg_pixels8_xy2, avg_pixels8_xy2_scalar,
    avg_rv40_chroma_mc4, avg_rv40_chroma_mc8, avg_rv40_qpel16_h_lowpass, avg_rv40_qpel16_mc01,
    avg_rv40_qpel16_mc03, avg_rv40_qpel16_mc10, avg_rv40_qpel16_mc11, avg_rv40_qpel16_mc12,
    avg_rv40_qpel16_mc13, avg_rv40_qpel16_mc21, avg_rv40_qpel16_mc22, avg_rv40_qpel16_mc23,
    avg_rv40_qpel16_mc30, avg_rv40_qpel16_mc31, avg_rv40_qpel16_mc32, avg_rv40_qpel16_mc33,
    avg_rv40_qpel16_v_lowpass, avg_rv40_qpel8_h_lowpass, avg_rv40_qpel8_h_lowpass_scalar,
    avg_rv40_qpel8_mc01, avg_rv40_qpel8_mc03, avg_rv40_qpel8_mc10, avg_rv40_qpel8_mc11,
    avg_rv40_qpel8_mc12, avg_rv40_qpel8_mc13, avg_rv40_qpel8_mc21, avg_rv40_qpel8_mc22,
    avg_rv40_qpel8_mc23, avg_rv40_qpel8_mc30, avg_rv40_qpel8_mc31, avg_rv40_qpel8_mc32,
    avg_rv40_qpel8_mc33, avg_rv40_qpel8_v_lowpass, put_pixels16_xy2, put_pixels16_xy2_scalar,
    put_pixels8_xy2, put_pixels8_xy2_scalar, put_rv40_chroma_mc4, put_rv40_chroma_mc8,
    put_rv40_qpel16_h_lowpass, put_rv40_qpel16_mc01, put_rv40_qpel16_mc03, put_rv40_qpel16_mc10,
    put_rv40_qpel16_mc11, put_rv40_qpel16_mc12, put_rv40_qpel16_mc13, put_rv40_qpel16_mc21,
    put_rv40_qpel16_mc22, put_rv40_qpel16_mc23, put_rv40_qpel16_mc30, put_rv40_qpel16_mc31,
    put_rv40_qpel16_mc32, put_rv40_qpel16_mc33, put_rv40_qpel16_v_lowpass, put_rv40_qpel8_h_lowpass,
    put_rv40_qpel8_h_lowpass_scalar, put_rv40_qpel8_mc01, put_rv40_qpel8_mc03, put_rv40_qpel8_mc10,
    put_rv40_qpel8_mc11, put_rv40_qpel8_mc12, put_rv40_qpel8_mc13, put_rv40_qpel8_mc21,
    put_rv40_qpel8_mc22, put_rv40_qpel8_mc23, put_rv40_qpel8_mc30, put_rv40_qpel8_mc31,
    put_rv40_qpel8_mc32, put_rv40_qpel8_mc33, put_rv40_qpel8_v_lowpass, rv40_h_loop_filter_strength,
    rv40_h_strong_loop_filter, rv40_h_weak_loop_filter, rv40_v_loop_filter_strength,
    rv40_v_strong_loop_filter, rv40_v_weak_loop_filter, rv40_weight_func_nornd_16,
    rv40_weight_func_nornd_8, rv40_weight_func_rnd_16, rv40_weight_func_rnd_8, RV40_BIAS,
    RV40_DITHER_L, RV40_DITHER_R,
};

// ---------------------------------------------------------------------------
// Independent oracles — literal transcriptions of libavcodec/rv40dsp.c
// (release/9.1).  No code is shared with the module under test.
// ---------------------------------------------------------------------------

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_pattern(buf: &mut [u8], seed: u32, pat: u32) {
    let mut st = seed;
    match pat {
        0 => buf.fill(0),
        1 => buf.fill(0xFF),
        2 => {
            for (i, b) in buf.iter_mut().enumerate() {
                *b = if i & 1 == 0 { 0 } else { 0xFF };
            }
        }
        3 => {
            for (i, b) in buf.iter_mut().enumerate() {
                *b = (i * 37 + 11) as u8;
            }
        }
        _ => {
            for b in buf.iter_mut() {
                *b = (lcg_next(&mut st) >> 24) as u8;
            }
        }
    }
}

#[inline]
fn c_clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// C `op_put` / `op_avg` for the lowpass kernels.
#[inline]
fn c_op(cur: u8, v: i32, avg: bool) -> u8 {
    let n = c_clip(v);
    if avg {
        ((cur as i32 + n as i32 + 1) >> 1) as u8
    } else {
        n
    }
}

/// C `RV40_LOWPASS` horizontal 8-wide (independent transcription).
fn oracle_qpel8_h(
    dst: &mut [u8],
    doff: usize,
    ds: usize,
    src: &[u8],
    soff: usize,
    ss: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
    avg: bool,
) {
    for y in 0..h {
        let s = soff + y * ss;
        let d = doff + y * ds;
        for x in 0..8 {
            let v = (src[s - 2 + x] as i32
                + src[s + 3 + x] as i32
                - 5 * (src[s - 1 + x] as i32 + src[s + 2 + x] as i32)
                + src[s + x] as i32 * c1
                + src[s + 1 + x] as i32 * c2
                + (1 << (shift - 1)))
                >> shift;
            dst[d + x] = c_op(dst[d + x], v, avg);
        }
    }
}

/// C `RV40_LOWPASS` vertical 8-wide (independent transcription).
fn oracle_qpel8_v(
    dst: &mut [u8],
    doff: usize,
    ds: usize,
    src: &[u8],
    soff: usize,
    ss: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
    avg: bool,
) {
    for y in 0..h {
        let s = soff + y * ss;
        let d = doff + y * ds;
        for x in 0..8 {
            let v = (src[s - 2 * ss + x] as i32
                + src[s + 3 * ss + x] as i32
                - 5 * (src[s - ss + x] as i32 + src[s + 2 * ss + x] as i32)
                + src[s + x] as i32 * c1
                + src[s + ss + x] as i32 * c2
                + (1 << (shift - 1)))
                >> shift;
            dst[d + x] = c_op(dst[d + x], v, avg);
        }
    }
}

/// C `rv40_qpel16_h_lowpass` (two 8-wide calls, then the row remainder).
fn oracle_qpel16_h(
    dst: &mut [u8],
    doff: usize,
    ds: usize,
    src: &[u8],
    soff: usize,
    ss: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
    avg: bool,
) {
    oracle_qpel8_h(dst, doff, ds, src, soff, ss, 8.min(h), c1, c2, shift, avg);
    oracle_qpel8_h(dst, doff + 8, ds, src, soff + 8, ss, 8.min(h), c1, c2, shift, avg);
    if h > 8 {
        oracle_qpel8_h(dst, doff + 8 * ds, ds, src, soff + 8 * ss, ss, h - 8, c1, c2, shift, avg);
        oracle_qpel8_h(dst, doff + 8 * ds + 8, ds, src, soff + 8 * ss + 8, ss, h - 8, c1, c2, shift, avg);
    }
}

/// C `rv40_qpel16_v_lowpass`.
fn oracle_qpel16_v(
    dst: &mut [u8],
    doff: usize,
    ds: usize,
    src: &[u8],
    soff: usize,
    ss: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
    avg: bool,
) {
    oracle_qpel8_v(dst, doff, ds, src, soff, ss, 8.min(h), c1, c2, shift, avg);
    oracle_qpel8_v(dst, doff + 8, ds, src, soff + 8, ss, 8.min(h), c1, c2, shift, avg);
    if h > 8 {
        oracle_qpel8_v(dst, doff + 8 * ds, ds, src, soff + 8 * ss, ss, h - 8, c1, c2, shift, avg);
        oracle_qpel8_v(dst, doff + 8 * ds + 8, ds, src, soff + 8 * ss + 8, ss, h - 8, c1, c2, shift, avg);
    }
}

fn coeffs(p: u8) -> (i32, i32, u32) {
    match p {
        1 => (52, 20, 6),
        2 => (20, 20, 5),
        3 => (20, 52, 6),
        _ => (0, 0, 0),
    }
}

/// C `RV40_MC` (independent transcription, including the two-pass
/// `full[SIZE*(SIZE+5)]` buffer).
fn oracle_mc(
    size: usize,
    ph: u8,
    pv: u8,
    avg: bool,
    dst: &mut [u8],
    doff: usize,
    stride: usize,
    src: &[u8],
    soff: usize,
) {
    let (hc1, hc2, hs) = coeffs(ph);
    let (vc1, vc2, vs) = coeffs(pv);
    if size == 8 {
        if ph == 0 {
            oracle_qpel8_v(dst, doff, stride, src, soff, stride, 8, vc1, vc2, vs, avg);
        } else if pv == 0 {
            oracle_qpel8_h(dst, doff, stride, src, soff, stride, 8, hc1, hc2, hs, avg);
        } else {
            let mut full = vec![0u8; 8 * 13];
            oracle_qpel8_h(&mut full, 0, 8, src, soff - 2 * stride, stride, 13, hc1, hc2, hs, false);
            oracle_qpel8_v(dst, doff, stride, &full, 16, 8, 8, vc1, vc2, vs, avg);
        }
    } else {
        let first = 8.min(size);
        let rem = size - first;
        if ph == 0 {
            oracle_qpel8_v(dst, doff, stride, src, soff, stride, first, vc1, vc2, vs, avg);
            oracle_qpel8_v(dst, doff + 8, stride, src, soff + 8, stride, first, vc1, vc2, vs, avg);
            if rem != 0 {
                oracle_qpel8_v(dst, doff + 8 * stride, stride, src, soff + 8 * stride, stride, rem, vc1, vc2, vs, avg);
                oracle_qpel8_v(dst, doff + 8 * stride + 8, stride, src, soff + 8 * stride + 8, stride, rem, vc1, vc2, vs, avg);
            }
        } else if pv == 0 {
            oracle_qpel8_h(dst, doff, stride, src, soff, stride, first, hc1, hc2, hs, avg);
            oracle_qpel8_h(dst, doff + 8, stride, src, soff + 8, stride, first, hc1, hc2, hs, avg);
            if rem != 0 {
                oracle_qpel8_h(dst, doff + 8 * stride, stride, src, soff + 8 * stride, stride, rem, hc1, hc2, hs, avg);
                oracle_qpel8_h(dst, doff + 8 * stride + 8, stride, src, soff + 8 * stride + 8, stride, rem, hc1, hc2, hs, avg);
            }
        } else {
            let mut full = vec![0u8; 16 * 21];
            let hoff = soff - 2 * stride;
            let hfirst = 8.min(21);
            let hrem = 21 - hfirst;
            oracle_qpel8_h(&mut full, 0, 16, src, hoff, stride, hfirst, hc1, hc2, hs, false);
            oracle_qpel8_h(&mut full, 8, 16, src, hoff + 8, stride, hfirst, hc1, hc2, hs, false);
            if hrem != 0 {
                oracle_qpel8_h(&mut full, 8 * 16, 16, src, hoff + 8 * stride, stride, hrem, hc1, hc2, hs, false);
                oracle_qpel8_h(&mut full, 8 * 16 + 8, 16, src, hoff + 8 * stride + 8, stride, hrem, hc1, hc2, hs, false);
            }
            let mid = 32;
            oracle_qpel8_v(dst, doff, stride, &full, mid, 16, first, vc1, vc2, vs, avg);
            oracle_qpel8_v(dst, doff + 8, stride, &full, mid + 8, 16, first, vc1, vc2, vs, avg);
            if rem != 0 {
                oracle_qpel8_v(dst, doff + 8 * stride, stride, &full, mid + 8 * 16, 16, rem, vc1, vc2, vs, avg);
                oracle_qpel8_v(dst, doff + 8 * stride + 8, stride, &full, mid + 8 * 16 + 8, 16, rem, vc1, vc2, vs, avg);
            }
        }
    }
}

/// C `PIXOP2` `pixels8_xy2_8_c` (independent transcription of the bit-trick).
fn oracle_xy2_8(
    avg: bool,
    dst: &mut [u8],
    doff: usize,
    stride: usize,
    src: &[u8],
    soff: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    fn rd(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }
    fn wr(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn ra(a: u32, b: u32) -> u32 {
        (a | b) - (((a ^ b) & 0xFEFE_FEFE) >> 1)
    }
    let ls = stride as i64;
    let mut p = soff as i64;
    let mut b = doff as i64;
    for _j in 0..2 {
        let a = rd(src, p as usize);
        let bb = rd(src, (p + 1) as usize);
        let mut l0 = (a & 0x0303_0303) + (bb & 0x0303_0303) + 0x0202_0202;
        let mut h0 = ((a & 0xFCFC_FCFC) >> 2) + ((bb & 0xFCFC_FCFC) >> 2);
        p += ls;
        let mut i = 0usize;
        while i < h {
            let a = rd(src, p as usize);
            let bb = rd(src, (p + 1) as usize);
            let l1 = (a & 0x0303_0303) + (bb & 0x0303_0303);
            let h1 = ((a & 0xFCFC_FCFC) >> 2) + ((bb & 0xFCFC_FCFC) >> 2);
            let v = h0 + h1 + (((l0 + l1) >> 2) & 0x0F0F_0F0F);
            if avg {
                wr(dst, b as usize, ra(rd(dst, b as usize), v));
            } else {
                wr(dst, b as usize, v);
            }
            p += ls;
            b += ls;
            let a = rd(src, p as usize);
            let bb = rd(src, (p + 1) as usize);
            l0 = (a & 0x0303_0303) + (bb & 0x0303_0303) + 0x0202_0202;
            h0 = ((a & 0xFCFC_FCFC) >> 2) + ((bb & 0xFCFC_FCFC) >> 2);
            let v = h0 + h1 + (((l0 + l1) >> 2) & 0x0F0F_0F0F);
            if avg {
                wr(dst, b as usize, ra(rd(dst, b as usize), v));
            } else {
                wr(dst, b as usize, v);
            }
            p += ls;
            b += ls;
            i += 2;
        }
        p += 4 - ls * (h as i64 + 1);
        b += 4 - ls * h as i64;
    }
}

/// C `pixels{8,16}_xy2_8_c` (`CALL_2X_PIXELS` for the 16-wide).
fn oracle_xy2(
    avg: bool,
    w: usize,
    dst: &mut [u8],
    doff: usize,
    stride: usize,
    src: &[u8],
    soff: usize,
    h: usize,
) {
    oracle_xy2_8(avg, dst, doff, stride, src, soff, h);
    if w == 16 {
        oracle_xy2_8(avg, dst, doff + 8, stride, src, soff + 8, h);
    }
}

/// C `RV40_CHROMA_MC` (independent transcription, with the `D == 0`
/// shortcut).
fn oracle_chroma(
    avg: bool,
    w: usize,
    dst: &mut [u8],
    doff: usize,
    stride: usize,
    src: &[u8],
    soff: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    let bias = RV40_BIAS[(y >> 1) as usize][(x >> 1) as usize];
    let op = |sum: i32, old: u8| -> u8 {
        if avg {
            ((old as i32 + (sum >> 6) + 1) >> 1) as u8
        } else {
            (sum >> 6) as u8
        }
    };
    if d != 0 {
        for row in 0..h {
            let dd = doff + row * stride;
            let ss = soff + row * stride;
            for i in 0..w {
                let sum = a * src[ss + i] as i32
                    + b * src[ss + 1 + i] as i32
                    + c * src[ss + stride + i] as i32
                    + d * src[ss + stride + 1 + i] as i32
                    + bias;
                dst[dd + i] = op(sum, dst[dd + i]);
            }
        }
    } else {
        let e = b + c;
        let step = if c != 0 { stride } else { 1 };
        for row in 0..h {
            let dd = doff + row * stride;
            let ss = soff + row * stride;
            for i in 0..w {
                let sum = a * src[ss + i] as i32 + e * src[ss + step + i] as i32 + bias;
                dst[dd + i] = op(sum, dst[dd + i]);
            }
        }
    }
}

/// C `RV40_WEIGHT_FUNC` (independent transcription, exact `u32` math).
fn oracle_weight(
    rnd: bool,
    size: usize,
    dst: &mut [u8],
    doff: usize,
    src1: &[u8],
    s1off: usize,
    src2: &[u8],
    s2off: usize,
    w1: i32,
    w2: i32,
    stride: usize,
) {
    for j in 0..size {
        let d = doff + j * stride;
        let s1 = s1off + j * stride;
        let s2 = s2off + j * stride;
        for i in 0..size {
            let v = if rnd {
                (((w2 as u32).wrapping_mul(src1[s1 + i] as u32) >> 9)
                    + ((w1 as u32).wrapping_mul(src2[s2 + i] as u32) >> 9)
                    + 0x10)
                    >> 5
            } else {
                (w2 as u32)
                    .wrapping_mul(src1[s1 + i] as u32)
                    .wrapping_add((w1 as u32).wrapping_mul(src2[s2 + i] as u32))
                    .wrapping_add(0x10)
                    >> 5
            };
            dst[d + i] = v as u8;
        }
    }
}

/// Read a byte at signed offset `o` (loop-filter oracle helper).
#[inline]
fn lf_byte(buf: &[u8], o: isize) -> i32 {
    buf[o as usize] as i32
}

/// C `rv40_weak_loop_filter` (independent transcription).
fn oracle_weak(
    buf: &mut [u8],
    src: isize,
    step: isize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    let both = filter_p1 != 0 && filter_q1 != 0;
    for i in 0..4 {
        let p = src + i * stride;
        let s2 = p - 2 * step;
        let s1 = p - step;
        let s0 = p;
        let q1 = p + step;
        let q2 = p + 2 * step;
        let p3 = p - 3 * step;
        let diff_p1p0 = lf_byte(buf, s2) - lf_byte(buf, s1);
        let diff_q1q0 = lf_byte(buf, q1) - lf_byte(buf, s0);
        let diff_p1p2 = lf_byte(buf, s2) - lf_byte(buf, p3);
        let diff_q1q2 = lf_byte(buf, q1) - lf_byte(buf, q2);
        let mut t = lf_byte(buf, s0) - lf_byte(buf, s1);
        if t == 0 {
            continue;
        }
        let u = (alpha * t.abs()) >> 7;
        if u > 3 - i32::from(both) {
            continue;
        }
        t *= 4;
        if both {
            t += lf_byte(buf, s2) - lf_byte(buf, q1);
        }
        let diff = ((t + 4) >> 3).clamp(-lim_p0q0, lim_p0q0);
        buf[s1 as usize] = c_clip(lf_byte(buf, s1) + diff);
        buf[s0 as usize] = c_clip(lf_byte(buf, s0) - diff);
        if filter_p1 != 0 && diff_p1p2.abs() <= beta {
            let t2 = (diff_p1p0 + diff_p1p2 - diff) >> 1;
            buf[s2 as usize] = c_clip(lf_byte(buf, s2) - t2.clamp(-lim_p1, lim_p1));
        }
        if filter_q1 != 0 && diff_q1q2.abs() <= beta {
            let t2 = (diff_q1q0 + diff_q1q2 + diff) >> 1;
            buf[q1 as usize] = c_clip(lf_byte(buf, q1) - t2.clamp(-lim_q1, lim_q1));
        }
    }
}

/// C `rv40_strong_loop_filter` (independent transcription).
fn oracle_strong(
    buf: &mut [u8],
    src: isize,
    step: isize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    for i in 0..4 {
        let p = src + i * stride;
        let s4 = p - 4 * step;
        let s3 = p - 3 * step;
        let s2 = p - 2 * step;
        let s1 = p - step;
        let s0 = p;
        let q1 = p + step;
        let q2 = p + 2 * step;
        let q3 = p + 3 * step;
        let t = lf_byte(buf, s0) - lf_byte(buf, s1);
        if t == 0 {
            continue;
        }
        let sflag = (alpha * t.abs()) >> 7;
        if sflag > 1 {
            continue;
        }
        let dl = RV40_DITHER_L[((dmode + i as i32) & 15) as usize] as i32;
        let dr = RV40_DITHER_R[((dmode + i as i32) & 15) as usize] as i32;
        let mut p0 = (25 * lf_byte(buf, s3)
            + 26 * lf_byte(buf, s2)
            + 26 * lf_byte(buf, s1)
            + 26 * lf_byte(buf, s0)
            + 25 * lf_byte(buf, q1)
            + dl)
            >> 7;
        let mut q0 = (25 * lf_byte(buf, s2)
            + 26 * lf_byte(buf, s1)
            + 26 * lf_byte(buf, s0)
            + 26 * lf_byte(buf, q1)
            + 25 * lf_byte(buf, q2)
            + dr)
            >> 7;
        if sflag != 0 {
            p0 = p0.clamp(lf_byte(buf, s1) - lims, lf_byte(buf, s1) + lims);
            q0 = q0.clamp(lf_byte(buf, s0) - lims, lf_byte(buf, s0) + lims);
        }
        let mut p1 = (25 * lf_byte(buf, s4)
            + 26 * lf_byte(buf, s3)
            + 26 * lf_byte(buf, s2)
            + 26 * p0
            + 25 * lf_byte(buf, s0)
            + dl)
            >> 7;
        let mut q1v = (25 * lf_byte(buf, s1)
            + 26 * q0
            + 26 * lf_byte(buf, q1)
            + 26 * lf_byte(buf, q2)
            + 25 * lf_byte(buf, q3)
            + dr)
            >> 7;
        if sflag != 0 {
            p1 = p1.clamp(lf_byte(buf, s2) - lims, lf_byte(buf, s2) + lims);
            q1v = q1v.clamp(lf_byte(buf, q1) - lims, lf_byte(buf, q1) + lims);
        }
        buf[s2 as usize] = p1 as u8;
        buf[s1 as usize] = p0 as u8;
        buf[s0 as usize] = q0 as u8;
        buf[q1 as usize] = q1v as u8;
        if chroma == 0 {
            buf[s3 as usize] = ((25 * lf_byte(buf, s1)
                + 26 * lf_byte(buf, s2)
                + 51 * lf_byte(buf, s3)
                + 26 * lf_byte(buf, s4)
                + 64)
                >> 7) as u8;
            buf[q2 as usize] = ((25 * lf_byte(buf, s0)
                + 26 * lf_byte(buf, q1)
                + 51 * lf_byte(buf, q2)
                + 26 * lf_byte(buf, q3)
                + 64)
                >> 7) as u8;
        }
    }
}

/// C `rv40_loop_filter_strength` (independent transcription).
fn oracle_strength(
    buf: &[u8],
    src: isize,
    step: isize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    let mut sum_p1p0 = 0i32;
    let mut sum_q1q0 = 0i32;
    let mut sum_p1p2 = 0i32;
    let mut sum_q1q2 = 0i32;
    for i in 0..4 {
        let p = src + i * stride;
        sum_p1p0 += buf[(p - 2 * step) as usize] as i32 - buf[(p - step) as usize] as i32;
        sum_q1q0 += buf[(p + step) as usize] as i32 - buf[p as usize] as i32;
    }
    *p1 = i32::from(sum_p1p0.abs() < (beta << 2));
    *q1 = i32::from(sum_q1q0.abs() < (beta << 2));
    if *p1 == 0 && *q1 == 0 {
        return 0;
    }
    if edge == 0 {
        return 0;
    }
    for i in 0..4 {
        let p = src + i * stride;
        sum_p1p2 += buf[(p - 2 * step) as usize] as i32 - buf[(p - 3 * step) as usize] as i32;
        sum_q1q2 += buf[(p + step) as usize] as i32 - buf[(p + 2 * step) as usize] as i32;
    }
    let strong0 = *p1 != 0 && sum_p1p2.abs() < beta2;
    let strong1 = *q1 != 0 && sum_q1q2.abs() < beta2;
    i32::from(strong0 && strong1)
}

// ---------------------------------------------------------------------------
// Buffer helpers
// ---------------------------------------------------------------------------

const PAD: usize = 96;

/// Allocate `len` payload bytes plus canary padding; returns the buffer and
/// the payload offset.  Canaries are filled with `0xA5`.
fn alloc(len: usize, seed: u32, pat: u32) -> (Vec<u8>, usize) {
    let mut data = vec![0xA5u8; len + 2 * PAD];
    fill_pattern(&mut data[PAD..PAD + len], seed, pat);
    (data, PAD)
}

/// Verify the canary padding around an `alloc`-created buffer of payload
/// length `len` is untouched (the block may live at any offset inside the
/// payload, so only the outer padding is checked).
fn canaries_ok(data: &[u8], len: usize) -> bool {
    data[..PAD].iter().all(|&b| b == 0xA5) && data[PAD + len..].iter().all(|&b| b == 0xA5)
}

// ---------------------------------------------------------------------------
// lowpass tests
// ---------------------------------------------------------------------------

#[test]
fn lowpass_matches_oracle_all_tails() {
    let strides = [8usize, 16, 17, 32];
    let deltas = [0usize, 1, 3, 8, 16];
    for &stride in &strides {
        for h in 0..=20usize {
            for &delta in &deltas {
                for pat in 0..=4u32 {
                    let seed = 0x1234_0000u32 ^ (h as u32) << 8 ^ stride as u32 ^ delta as u32 ^ pat;
                    let src_len = (h.saturating_sub(1)) * stride + 11 + delta + 2;
                    let (src, soff0) = alloc(src_len, seed, pat);
                    let soff = soff0 + delta + 2;
                    let dst_len = (h.saturating_sub(1)) * stride + 8 + delta;
                    for avg in [false, true] {
                        for (c1, c2, shift) in
                            [(52i32, 20i32, 6u32), (20, 20, 5), (20, 52, 6), (7, 9, 4)]
                        {
                            // horizontal: oracle vs module scalar vs dispatch
                            let (tmpl, doff0) = alloc(dst_len, seed ^ 0x5555, pat);
                            let doff = doff0 + delta;
                            let mut want = tmpl.clone();
                            oracle_qpel8_h(&mut want, doff, stride, &src, soff, stride, h, c1, c2, shift, avg);
                            let mut g = tmpl.clone();
                            if avg {
                                avg_rv40_qpel8_h_lowpass_scalar(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            } else {
                                put_rv40_qpel8_h_lowpass_scalar(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            }
                            assert_eq!(want, g, "h8 scalar h={h} stride={stride} delta={delta} pat={pat} avg={avg} c={c1},{c2},{shift}");
                            let mut g = tmpl.clone();
                            if avg {
                                avg_rv40_qpel8_h_lowpass(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            } else {
                                put_rv40_qpel8_h_lowpass(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            }
                            assert_eq!(want, g, "h8 dispatch h={h} stride={stride} delta={delta} pat={pat} avg={avg}");
                            assert!(canaries_ok(&g, dst_len), "h8 canary");
                            // vertical
                            let (tmpl2, _) = alloc(dst_len, seed ^ 0x9999, pat);
                            let mut want = tmpl2.clone();
                            oracle_qpel8_v(&mut want, doff, stride, &src, soff, stride, h, c1, c2, shift, avg);
                            let mut g = tmpl2.clone();
                            if avg {
                                avg_rv40_qpel8_v_lowpass(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            } else {
                                put_rv40_qpel8_v_lowpass(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            }
                            assert_eq!(want, g, "v8 dispatch h={h} stride={stride} delta={delta} pat={pat} avg={avg}");
                            assert!(canaries_ok(&g, dst_len), "v8 canary");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn lowpass16_matches_oracle() {
    let strides = [16usize, 32, 17];
    let deltas = [0usize, 1, 3, 8, 16];
    for &stride in &strides {
        for h in 0..=20usize {
            for &delta in &deltas {
                for pat in 0..=4u32 {
                    let seed = 0xABCD_0000u32 ^ (h as u32) << 8 ^ stride as u32 ^ delta as u32 ^ pat;
                    let src_len = (h.saturating_sub(1)) * stride + 19 + delta + 2;
                    let (src, soff0) = alloc(src_len, seed, pat);
                    let soff = soff0 + delta + 2;
                    let dst_len = (h.saturating_sub(1)) * stride + 16 + delta;
                    for avg in [false, true] {
                        for (c1, c2, shift) in
                            [(52i32, 20i32, 6u32), (20, 20, 5), (20, 52, 6)]
                        {
                            let (tmpl, doff0) = alloc(dst_len, seed ^ 0x1111, pat);
                            let doff = doff0 + delta;
                            let mut want = tmpl.clone();
                            oracle_qpel16_h(&mut want, doff, stride, &src, soff, stride, h, c1, c2, shift, avg);
                            let mut g = tmpl.clone();
                            if avg {
                                avg_rv40_qpel16_h_lowpass(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            } else {
                                put_rv40_qpel16_h_lowpass(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            }
                            assert_eq!(want, g, "h16 dispatch h={h} stride={stride} delta={delta} pat={pat} avg={avg}");
                            assert!(canaries_ok(&g, dst_len), "h16 canary");
                            let (tmpl2, _) = alloc(dst_len, seed ^ 0x2222, pat);
                            let mut want = tmpl2.clone();
                            oracle_qpel16_v(&mut want, doff, stride, &src, soff, stride, h, c1, c2, shift, avg);
                            let mut g = tmpl2.clone();
                            if avg {
                                avg_rv40_qpel16_v_lowpass(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            } else {
                                put_rv40_qpel16_v_lowpass(&mut g, doff, stride, &src, soff, stride, h, c1, c2, shift);
                            }
                            assert_eq!(want, g, "v16 dispatch h={h} stride={stride} delta={delta} pat={pat} avg={avg}");
                            assert!(canaries_ok(&g, dst_len), "v16 canary");
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mc tests
// ---------------------------------------------------------------------------

macro_rules! drive_mc {
    ($name:ident, $put8:ident, $avg8:ident, $put16:ident, $avg16:ident, $ph:literal, $pv:literal) => {
        #[test]
        fn $name() {
            let strides = [8usize, 16, 32, 17];
            let deltas = [0usize, 1, 3, 8, 16];
            for &stride in &strides {
                for &delta in &deltas {
                    for pat in 0..=4u32 {
                        let seed = 0x7777_0000u32 ^ stride as u32 ^ delta as u32 ^ pat
                            ^ ($ph as u32) << 4
                            ^ $pv as u32;
                        // two-pass reads src - 2*stride - 2 .. src + (SIZE+2)*stride + 21
                        let src_len = 2 * stride + 2 + 18 * stride + 21 + delta;
                        let (src, soff0) = alloc(src_len, seed, pat);
                        let soff = soff0 + delta + 2 * stride + 2;
                        for size in [8usize, 16] {
                            let dst_len = (size - 1) * stride + size + delta;
                            let (tmpl, doff0) = alloc(dst_len, seed ^ 0x3333, pat);
                            let doff = doff0 + delta;
                            for avg in [false, true] {
                                let mut want = tmpl.clone();
                                oracle_mc(size, $ph, $pv, avg, &mut want, doff, stride, &src, soff);
                                let mut got = tmpl.clone();
                                if size == 8 {
                                    if avg {
                                        $avg8(&mut got, doff, stride, &src, soff);
                                    } else {
                                        $put8(&mut got, doff, stride, &src, soff);
                                    }
                                } else {
                                    if avg {
                                        $avg16(&mut got, doff, stride, &src, soff);
                                    } else {
                                        $put16(&mut got, doff, stride, &src, soff);
                                    }
                                }
                                assert_eq!(
                                    want, got,
                                    "mc{} ph={} pv={} size={size} avg={avg} stride={stride} delta={delta} pat={pat}",
                                    stringify!($name), $ph, $pv
                                );
                                assert!(canaries_ok(&got, dst_len), "mc canary");
                            }
                        }
                    }
                }
            }
        }
    };
}

drive_mc!(mc10, put_rv40_qpel8_mc10, avg_rv40_qpel8_mc10, put_rv40_qpel16_mc10, avg_rv40_qpel16_mc10, 1, 0);
drive_mc!(mc30, put_rv40_qpel8_mc30, avg_rv40_qpel8_mc30, put_rv40_qpel16_mc30, avg_rv40_qpel16_mc30, 3, 0);
drive_mc!(mc01, put_rv40_qpel8_mc01, avg_rv40_qpel8_mc01, put_rv40_qpel16_mc01, avg_rv40_qpel16_mc01, 0, 1);
drive_mc!(mc11, put_rv40_qpel8_mc11, avg_rv40_qpel8_mc11, put_rv40_qpel16_mc11, avg_rv40_qpel16_mc11, 1, 1);
drive_mc!(mc21, put_rv40_qpel8_mc21, avg_rv40_qpel8_mc21, put_rv40_qpel16_mc21, avg_rv40_qpel16_mc21, 2, 1);
drive_mc!(mc31, put_rv40_qpel8_mc31, avg_rv40_qpel8_mc31, put_rv40_qpel16_mc31, avg_rv40_qpel16_mc31, 3, 1);
drive_mc!(mc12, put_rv40_qpel8_mc12, avg_rv40_qpel8_mc12, put_rv40_qpel16_mc12, avg_rv40_qpel16_mc12, 1, 2);
drive_mc!(mc22, put_rv40_qpel8_mc22, avg_rv40_qpel8_mc22, put_rv40_qpel16_mc22, avg_rv40_qpel16_mc22, 2, 2);
drive_mc!(mc32, put_rv40_qpel8_mc32, avg_rv40_qpel8_mc32, put_rv40_qpel16_mc32, avg_rv40_qpel16_mc32, 3, 2);
drive_mc!(mc03, put_rv40_qpel8_mc03, avg_rv40_qpel8_mc03, put_rv40_qpel16_mc03, avg_rv40_qpel16_mc03, 0, 3);
drive_mc!(mc13, put_rv40_qpel8_mc13, avg_rv40_qpel8_mc13, put_rv40_qpel16_mc13, avg_rv40_qpel16_mc13, 1, 3);
drive_mc!(mc23, put_rv40_qpel8_mc23, avg_rv40_qpel8_mc23, put_rv40_qpel16_mc23, avg_rv40_qpel16_mc23, 2, 3);

#[test]
fn mc33_matches_oracle() {
    let strides = [8usize, 16, 32, 17];
    let deltas = [0usize, 1, 3, 8, 16];
    for &stride in &strides {
        for &delta in &deltas {
            for pat in 0..=4u32 {
                let seed = 0x3333_0000u32 ^ stride as u32 ^ delta as u32 ^ pat;
                let src_len = 16 * stride + 17 + delta;
                let (src, soff0) = alloc(src_len, seed, pat);
                let soff = soff0 + delta;
                for size in [8usize, 16] {
                    let h = size;
                    let dst_len = (h - 1) * stride + size + delta;
                    let (tmpl, doff0) = alloc(dst_len, seed ^ 0x4444, pat);
                    let doff = doff0 + delta;
                    for avg in [false, true] {
                        let mut want = tmpl.clone();
                        oracle_xy2(avg, size, &mut want, doff, stride, &src, soff, h);
                        let mut got = tmpl.clone();
                        match (size, avg) {
                            (8, false) => put_rv40_qpel8_mc33(&mut got, doff, stride, &src, soff),
                            (8, true) => avg_rv40_qpel8_mc33(&mut got, doff, stride, &src, soff),
                            (16, false) => put_rv40_qpel16_mc33(&mut got, doff, stride, &src, soff),
                            (16, true) => avg_rv40_qpel16_mc33(&mut got, doff, stride, &src, soff),
                            _ => panic!("unreachable"),
                        }
                        assert_eq!(
                            want, got,
                            "mc33 size={size} avg={avg} stride={stride} delta={delta} pat={pat}"
                        );
                        assert!(canaries_ok(&got, dst_len), "mc33 canary");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// xy2 tests (all tails, odd heights included)
// ---------------------------------------------------------------------------

#[test]
fn xy2_matches_oracle_all_tails() {
    let strides = [8usize, 16, 32, 17];
    let deltas = [0usize, 1, 3, 8, 16];
    for &stride in &strides {
        for h in 0..=20usize {
            for &delta in &deltas {
                for pat in 0..=4u32 {
                    let seed = 0x2222_0000u32 ^ (h as u32) << 8 ^ stride as u32 ^ delta as u32 ^ pat;
                    let src_len = (h + 1) * stride + 17 + delta;
                    let (src, soff0) = alloc(src_len, seed, pat);
                    let soff = soff0 + delta;
                    for width in [8usize, 16] {
                        let dst_len = (h + 1) * stride + width + delta;
                        let (tmpl, doff0) = alloc(dst_len, seed ^ 0x6666, pat);
                        let doff = doff0 + delta;
                        for avg in [false, true] {
                            let mut want = tmpl.clone();
                            oracle_xy2(avg, width, &mut want, doff, stride, &src, soff, h);
                            let mut got = tmpl.clone();
                            match (width, avg) {
                                (8, false) => put_pixels8_xy2(&mut got, doff, stride, &src, soff, h),
                                (8, true) => avg_pixels8_xy2(&mut got, doff, stride, &src, soff, h),
                                (16, false) => put_pixels16_xy2(&mut got, doff, stride, &src, soff, h),
                                (16, true) => avg_pixels16_xy2(&mut got, doff, stride, &src, soff, h),
                                _ => panic!("unreachable"),
                            }
                            assert_eq!(
                                want, got,
                                "xy2 width={width} h={h} avg={avg} stride={stride} delta={delta} pat={pat}"
                            );
                            assert!(canaries_ok(&got, dst_len), "xy2 canary");
                            let mut g2 = tmpl.clone();
                            match (width, avg) {
                                (8, false) => {
                                    put_pixels8_xy2_scalar(&mut g2, doff, stride, &src, soff, h)
                                }
                                (8, true) => avg_pixels8_xy2_scalar(&mut g2, doff, stride, &src, soff, h),
                                (16, false) => {
                                    put_pixels16_xy2_scalar(&mut g2, doff, stride, &src, soff, h)
                                }
                                (16, true) => avg_pixels16_xy2_scalar(&mut g2, doff, stride, &src, soff, h),
                                _ => panic!("unreachable"),
                            }
                            assert_eq!(want, g2, "xy2 scalar width={width} h={h} avg={avg}");
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// chroma tests (all 64 (x,y) pairs, all tails)
// ---------------------------------------------------------------------------

#[test]
fn chroma_matches_oracle_all_pairs() {
    let strides = [8usize, 16, 32, 17];
    let deltas = [0usize, 1, 8, 16];
    for &stride in &strides {
        for h in 0..=8usize {
            for &delta in &deltas {
                for pat in 0..=4u32 {
                    let seed = 0xCC00_0000u32 ^ (h as u32) << 8 ^ stride as u32 ^ delta as u32 ^ pat;
                    let src_len = (h + 1) * stride + 9 + delta;
                    let (src, soff0) = alloc(src_len, seed, pat);
                    let soff = soff0 + delta;
                    for w in [4usize, 8] {
                        let dst_len = h.saturating_sub(1) * stride + w + delta;
                        let (tmpl, doff0) = alloc(dst_len, seed ^ 0x7777, pat);
                        let doff = doff0 + delta;
                        for x in 0..8i32 {
                            for y in 0..8i32 {
                                for avg in [false, true] {
                                    let mut want = tmpl.clone();
                                    oracle_chroma(avg, w, &mut want, doff, stride, &src, soff, h, x, y);
                                    let mut got = tmpl.clone();
                                    match (w, avg) {
                                        (4, false) => {
                                            put_rv40_chroma_mc4(&mut got, doff, stride, &src, soff, h, x, y)
                                        }
                                        (4, true) => {
                                            avg_rv40_chroma_mc4(&mut got, doff, stride, &src, soff, h, x, y)
                                        }
                                        (8, false) => {
                                            put_rv40_chroma_mc8(&mut got, doff, stride, &src, soff, h, x, y)
                                        }
                                        (8, true) => {
                                            avg_rv40_chroma_mc8(&mut got, doff, stride, &src, soff, h, x, y)
                                        }
                                        _ => panic!("unreachable"),
                                    }
                                    assert_eq!(
                                        want, got,
                                        "chroma w={w} h={h} x={x} y={y} avg={avg} stride={stride} delta={delta} pat={pat}"
                                    );
                                    assert!(canaries_ok(&got, dst_len), "chroma canary");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// weight tests (exhaustive small weights + boundaries + random 14-bit)
// ---------------------------------------------------------------------------

#[test]
fn weight_matches_oracle_exhaustive() {
    let strides = [8usize, 16, 32];
    let deltas = [0usize, 1, 8, 16];
    let mut wlist: Vec<(i32, i32)> = Vec::new();
    for w1 in 0..=32i32 {
        for w2 in 0..=32i32 {
            wlist.push((w1, w2));
        }
    }
    let boundaries = [
        0i32, 1, 2, 31, 32, 33, 511, 512, 513, 1023, 16383, 16384, 16385, 32766, 32767,
    ];
    for &a in &boundaries {
        for &b in &boundaries {
            wlist.push((a, b));
        }
    }
    let mut st = 0x1234_5678u32;
    for _ in 0..64 {
        wlist.push((
            (lcg_next(&mut st) & 0x7FFF) as i32,
            (lcg_next(&mut st) & 0x7FFF) as i32,
        ));
    }
    for &stride in &strides {
        for &delta in &deltas {
            for pat in 0..=4u32 {
                let seed = 0x9999_0000u32 ^ stride as u32 ^ delta as u32 ^ pat;
                let src_len = 16 * stride + delta;
                let (src1, s1off0) = alloc(src_len, seed, pat);
                let (src2, s2off0) = alloc(src_len, seed ^ 0x1234, pat);
                let s1off = s1off0 + delta;
                let s2off = s2off0 + delta;
                for size in [8usize, 16] {
                    let dlen = (size - 1) * stride + size + delta;
                    let (tmpl, doff0) = alloc(dlen, seed ^ 0x5678, pat);
                    let doff = doff0 + delta;
                    for &(w1, w2) in &wlist {
                        // The module scalar path is total: compare it against
                        // the C oracle for every weight pair.
                        for rnd in [true, false] {
                            let mut want = tmpl.clone();
                            oracle_weight(rnd, size, &mut want, doff, &src1, s1off, &src2, s2off, w1, w2, stride);
                            let mut g = tmpl.clone();
                            match (rnd, size) {
                                (true, 8) => rustmpeg_simd::rv40dsp::rv40_weight_func_rnd_8_scalar(&mut g, doff, &src1, s1off, &src2, s2off, w1, w2, stride),
                                (true, _) => rustmpeg_simd::rv40dsp::rv40_weight_func_rnd_16_scalar(&mut g, doff, &src1, s1off, &src2, s2off, w1, w2, stride),
                                (false, 8) => rustmpeg_simd::rv40dsp::rv40_weight_func_nornd_8_scalar(&mut g, doff, &src1, s1off, &src2, s2off, w1, w2, stride),
                                (false, _) => rustmpeg_simd::rv40dsp::rv40_weight_func_nornd_16_scalar(&mut g, doff, &src1, s1off, &src2, s2off, w1, w2, stride),
                            }
                            assert_eq!(
                                want, g,
                                "weight scalar rnd={rnd} size={size} w={w1},{w2} stride={stride} delta={delta} pat={pat}"
                            );
                        }
                        // The dispatched SIMD path is exact only inside the
                        // documented ranges (see the module docs): rnd for
                        // w1+w2 <= 16384, nornd for w1+w2 <= 32.
                        let rnd_ok = w1 >= 0 && w2 >= 0 && w1 + w2 <= 16384;
                        let nornd_ok = w1 >= 0 && w2 >= 0 && w1 + w2 <= 32;
                        if rnd_ok {
                            let mut want = tmpl.clone();
                            oracle_weight(true, size, &mut want, doff, &src1, s1off, &src2, s2off, w1, w2, stride);
                            let mut got = tmpl.clone();
                            if size == 8 {
                                rv40_weight_func_rnd_8(&mut got, doff, &src1, s1off, &src2, s2off, w1, w2, stride);
                            } else {
                                rv40_weight_func_rnd_16(&mut got, doff, &src1, s1off, &src2, s2off, w1, w2, stride);
                            }
                            assert_eq!(
                                want, got,
                                "weight rnd size={size} w={w1},{w2} stride={stride} delta={delta} pat={pat}"
                            );
                            assert!(canaries_ok(&got, dlen), "weight rnd canary");
                        }
                        if nornd_ok {
                            let mut want = tmpl.clone();
                            oracle_weight(false, size, &mut want, doff, &src1, s1off, &src2, s2off, w1, w2, stride);
                            let mut got = tmpl.clone();
                            if size == 8 {
                                rv40_weight_func_nornd_8(&mut got, doff, &src1, s1off, &src2, s2off, w1, w2, stride);
                            } else {
                                rv40_weight_func_nornd_16(&mut got, doff, &src1, s1off, &src2, s2off, w1, w2, stride);
                            }
                            assert_eq!(
                                want, got,
                                "weight nornd size={size} w={w1},{w2} stride={stride} delta={delta} pat={pat}"
                            );
                            assert!(canaries_ok(&got, dlen), "weight nornd canary");
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// loop filter tests
// ---------------------------------------------------------------------------

const LF_BUF: usize = 8192;
const LF_SRC: usize = 4096;

fn lf_alloc(seed: u32, pat: u32) -> Vec<u8> {
    let mut data = vec![0u8; LF_BUF];
    fill_pattern(&mut data, seed, pat);
    data
}

#[test]
fn weak_loop_filter_matches_oracle() {
    let strides = [8isize, 16, 32, -8, -16, -32, 1, 2, 3, 4, 5, 7];
    for &stride in &strides {
        for &fp1 in &[0i32, 1] {
            for &fq1 in &[0i32, 1] {
                for &alpha in &[0i32, 1, 128, 255] {
                    for &beta in &[0i32, 1, 128, 255] {
                        for &lim in &[0i32, 1, 64, 255] {
                            for pat in 0..=4u32 {
                                let seed = 0x1F00_0000u32
                                    ^ stride as u32
                                    ^ (fp1 as u32) << 3
                                    ^ (fq1 as u32) << 2
                                    ^ alpha as u32
                                    ^ beta as u32
                                    ^ lim as u32
                                    ^ pat;
                                let src = lf_alloc(seed, pat);
                                let mut want = src.clone();
                                let mut got = src.clone();
                                oracle_weak(
                                    &mut want, LF_SRC as isize, stride, 1, fp1, fq1, alpha, beta,
                                    lim, lim, lim,
                                );
                                rv40_h_weak_loop_filter(
                                    &mut got, LF_SRC, stride, fp1, fq1, alpha, beta, lim, lim, lim,
                                );
                                assert_eq!(
                                    want, got,
                                    "weak h stride={stride} fp1={fp1} fq1={fq1} alpha={alpha} beta={beta} lim={lim} pat={pat}"
                                );
                                let mut want = src.clone();
                                let mut got = src.clone();
                                oracle_weak(
                                    &mut want, LF_SRC as isize, 1, stride, fp1, fq1, alpha, beta,
                                    lim, lim, lim,
                                );
                                rv40_v_weak_loop_filter(
                                    &mut got, LF_SRC, stride, fp1, fq1, alpha, beta, lim, lim, lim,
                                );
                                assert_eq!(
                                    want, got,
                                    "weak v stride={stride} fp1={fp1} fq1={fq1} alpha={alpha} beta={beta} lim={lim} pat={pat}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn strong_loop_filter_matches_oracle() {
    let strides = [8isize, 16, 32, -8, -16, -32, 1, 2, 3, 4, 5, 7];
    for &stride in &strides {
        for &alpha in &[0i32, 1, 128, 255] {
            for &lims in &[0i32, 1, 64, 255] {
                for dmode in 0..16i32 {
                    for &chroma in &[0i32, 1] {
                        for pat in 0..=4u32 {
                            let seed = 0x5700_0000u32
                                ^ stride as u32
                                ^ alpha as u32
                                ^ lims as u32
                                ^ (dmode as u32) << 4
                                ^ chroma as u32
                                ^ pat;
                            let src = lf_alloc(seed, pat);
                            let mut want = src.clone();
                            let mut got = src.clone();
                            oracle_strong(&mut want, LF_SRC as isize, stride, 1, alpha, lims, dmode, chroma);
                            rv40_h_strong_loop_filter(&mut got, LF_SRC, stride, alpha, lims, dmode, chroma);
                            assert_eq!(
                                want, got,
                                "strong h stride={stride} alpha={alpha} lims={lims} dmode={dmode} chroma={chroma} pat={pat}"
                            );
                            let mut want = src.clone();
                            let mut got = src.clone();
                            oracle_strong(&mut want, LF_SRC as isize, 1, stride, alpha, lims, dmode, chroma);
                            rv40_v_strong_loop_filter(&mut got, LF_SRC, stride, alpha, lims, dmode, chroma);
                            assert_eq!(
                                want, got,
                                "strong v stride={stride} alpha={alpha} lims={lims} dmode={dmode} chroma={chroma} pat={pat}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn loop_filter_strength_matches_oracle() {
    let strides = [8isize, 16, 32, -8, -16, -32, 1, 2, 3, 4, 5, 7];
    for &stride in &strides {
        for &beta in &[0i32, 1, 128, 255] {
            for &beta2 in &[0i32, 1, 128, 255] {
                for &edge in &[0i32, 1] {
                    for pat in 0..=4u32 {
                        let seed = 0x5700_0000u32
                            ^ stride as u32
                            ^ beta as u32
                            ^ beta2 as u32
                            ^ edge as u32
                            ^ pat;
                        let src = lf_alloc(seed, pat);
                        let (mut p1w, mut q1w) = (-1i32, -1i32);
                        let (mut p1g, mut q1g) = (-1i32, -1i32);
                        let r_w = oracle_strength(
                            &src, LF_SRC as isize, stride, 1, beta, beta2, edge, &mut p1w, &mut q1w,
                        );
                        let r_g = rv40_h_loop_filter_strength(
                            &src, LF_SRC, stride, beta, beta2, edge, &mut p1g, &mut q1g,
                        );
                        assert_eq!(
                            (r_w, p1w, q1w),
                            (r_g, p1g, q1g),
                            "strength h stride={stride} beta={beta} beta2={beta2} edge={edge} pat={pat}"
                        );
                        let (mut p1w, mut q1w) = (-1i32, -1i32);
                        let (mut p1g, mut q1g) = (-1i32, -1i32);
                        let r_w = oracle_strength(
                            &src, LF_SRC as isize, 1, stride, beta, beta2, edge, &mut p1w, &mut q1w,
                        );
                        let r_g = rv40_v_loop_filter_strength(
                            &src, LF_SRC, stride, beta, beta2, edge, &mut p1g, &mut q1g,
                        );
                        assert_eq!(
                            (r_w, p1w, q1w),
                            (r_g, p1g, q1g),
                            "strength v stride={stride} beta={beta} beta2={beta2} edge={edge} pat={pat}"
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// forced dispatch levels (serial: mutates the global CPU-flag mask)
// ---------------------------------------------------------------------------

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn forced_flags_dispatch_levels() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX,
        AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2,
    };
    // Serial: this test mutates the global CPU-flag force/mask.  Other
    // tests in this binary only *read* the flags (via dispatch), and every
    // dispatch level is bit-exact, so a concurrent forced level can only
    // route them through a different (still correct) path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 4] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX, "avx"),
        (
            AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2,
            "avx2",
        ),
    ];
    let strides = [8usize, 16, 32, 17];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        for &stride in &strides {
            for h in 0..=17usize {
                for &delta in &[0usize, 1, 8, 16] {
                    for pat in 0..=4u32 {
                        let seed = 0xF000_0000u32
                            ^ flags as u32
                            ^ stride as u32
                            ^ (h as u32) << 8
                            ^ delta as u32
                            ^ pat;
                        let src_len = (h.saturating_sub(1)) * stride + 19 + delta + 2;
                        let (src, soff0) = alloc(src_len, seed, pat);
                        let soff = soff0 + delta + 2;
                        let dst_len = (h.saturating_sub(1)) * stride + 16 + delta;
                        for avg in [false, true] {
                            let (tmpl, doff0) = alloc(dst_len, seed ^ 0xABAB, pat);
                            let doff = doff0 + delta;
                            let mut want = tmpl.clone();
                            oracle_qpel8_h(&mut want, doff, stride, &src, soff, stride, h, 52, 20, 6, avg);
                            let mut g = tmpl.clone();
                            if avg {
                                avg_rv40_qpel8_h_lowpass(&mut g, doff, stride, &src, soff, stride, h, 52, 20, 6);
                            } else {
                                put_rv40_qpel8_h_lowpass(&mut g, doff, stride, &src, soff, stride, h, 52, 20, 6);
                            }
                            assert_eq!(
                                want, g,
                                "forced {name} h8 h={h} stride={stride} delta={delta} pat={pat} avg={avg}"
                            );
                        }
                        // 16-wide two-pass mc11 (exercises the AVX2 16-wide path);
                        // always writes 16 rows regardless of the outer h.
                        let mc_dst_len = 15 * stride + 16 + delta;
                        let (tmpl, doff0) = alloc(mc_dst_len, seed ^ 0xCDCD, pat);
                        let doff = doff0 + delta;
                        let src_len2 = 2 * stride + 2 + 18 * stride + 21 + delta;
                        let (src2, s2off0) = alloc(src_len2, seed ^ 0xEF01, pat);
                        let s2off = s2off0 + delta + 2 * stride + 2;
                        let mut want = tmpl.clone();
                        oracle_mc(16, 1, 1, true, &mut want, doff, stride, &src2, s2off);
                        let mut g = tmpl.clone();
                        avg_rv40_qpel16_mc11(&mut g, doff, stride, &src2, s2off);
                        assert_eq!(want, g, "forced {name} mc11 stride={stride} delta={delta} pat={pat}");
                        // weight
                        let wlen = 16 * stride + delta;
                        let (src1, s1off0) = alloc(wlen, seed ^ 0x1357, pat);
                        let (src2w, s2offw0) = alloc(wlen, seed ^ 0x2468, pat);
                        let s1off = s1off0 + delta;
                        let s2offw = s2offw0 + delta;
                        let (tmpl, doff0) = alloc(wlen, seed ^ 0x9753, pat);
                        let doff = doff0 + delta;
                        let mut want = tmpl.clone();
                        oracle_weight(true, 16, &mut want, doff, &src1, s1off, &src2w, s2offw, 8192, 8192, stride);
                        let mut g = tmpl.clone();
                        rv40_weight_func_rnd_16(&mut g, doff, &src1, s1off, &src2w, s2offw, 8192, 8192, stride);
                        assert_eq!(want, g, "forced {name} weight stride={stride} delta={delta} pat={pat}");
                        // chroma + xy2 + loop filter smoke
                        let clen = 16 * stride + delta;
                        let (cs, cso0) = alloc(clen, seed ^ 0x369C, pat);
                        let cso = cso0 + delta;
                        let (tmpl, doff0) = alloc(clen, seed ^ 0x7B1D, pat);
                        let doff = doff0 + delta;
                        let mut want = tmpl.clone();
                        oracle_chroma(true, 8, &mut want, doff, stride, &cs, cso, 16, 6, 4);
                        let mut g = tmpl.clone();
                        avg_rv40_chroma_mc8(&mut g, doff, stride, &cs, cso, 16, 6, 4);
                        assert_eq!(want, g, "forced {name} chroma stride={stride} delta={delta} pat={pat}");
                        let (tmpl, doff0) = alloc(clen, seed ^ 0x8D2E, pat);
                        let doff = doff0 + delta;
                        let mut want = tmpl.clone();
                        oracle_xy2(true, 16, &mut want, doff, stride, &cs, cso, 16);
                        let mut g = tmpl.clone();
                        avg_pixels16_xy2(&mut g, doff, stride, &cs, cso, 16);
                        assert_eq!(want, g, "forced {name} xy2 stride={stride} delta={delta} pat={pat}");
                        let lf = lf_alloc(seed ^ 0x4F4F, pat);
                        let mut want = lf.clone();
                        let mut g = lf.clone();
                        oracle_strong(&mut want, LF_SRC as isize, stride as isize, 1, 128, 64, 5, 0);
                        rv40_h_strong_loop_filter(&mut g, LF_SRC, stride as isize, 128, 64, 5, 0);
                        assert_eq!(want, g, "forced {name} strong stride={stride} pat={pat}");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// constants
// ---------------------------------------------------------------------------

#[test]
fn constants_match_c() {
    assert_eq!(
        RV40_BIAS,
        [
            [0, 16, 32, 16],
            [32, 28, 32, 28],
            [0, 32, 16, 32],
            [32, 28, 32, 28]
        ]
    );
    assert_eq!(
        RV40_DITHER_L,
        [
            0x40, 0x50, 0x20, 0x60, 0x30, 0x50, 0x40, 0x30, 0x50, 0x40, 0x50, 0x30, 0x60, 0x20,
            0x50, 0x40
        ]
    );
    assert_eq!(
        RV40_DITHER_R,
        [
            0x40, 0x30, 0x60, 0x20, 0x50, 0x30, 0x30, 0x40, 0x40, 0x40, 0x50, 0x30, 0x20, 0x60,
            0x30, 0x40
        ]
    );
}


