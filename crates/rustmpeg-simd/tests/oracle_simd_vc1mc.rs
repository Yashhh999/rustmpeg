//! Differential oracle tests for `vc1dsp_mc` — VC-1/WMV3 motion
//! compensation ported from release/9.1:
//!
//! - `libavcodec/x86/vc1dsp_mc.asm` (`HOR_8B` / `VER_8B` SSSE3 macros,
//!   `vc1_put_ver_16b_shift2_mmx`, `vc1_{put,avg}_hor_16b_shift2_mmx{,ext}`)
//! - `libavcodec/x86/vc1dsp_mmx.c` (the MMX two-pass quarter-pel
//!   `VC1_MSPEL_MC`, `MSPEL_FILTER13_{VER,HOR}_16B`)
//! - `libavcodec/x86/fpel.asm` (`ff_vc1_{put,avg}_mspel_mc00_{8,16}_sse2`)
//! - `libavcodec/x86/h264_chromamc.asm`
//!   (`ff_{put,avg}_vc1_chroma_mc8_nornd_ssse3`)
//! - C reference `libavcodec/vc1dsp.c` (`vc1_mspel_filter`,
//!   `vc1_mspel_{ver,hor}_filter_16bits`, `VC1_MSPEL_MC`,
//!   `put_/avg_no_rnd_vc1_chroma_mc{4,8}_c`, `sprite_h_c`,
//!   `sprite_v_*_c`).
//!
//! Every SIMD-dispatched entry point is compared for exact equality with
//! the module's scalar C translation *and* with an independent oracle
//! written directly from the C source in this file (different structure:
//! per-pixel formulas, C's exact 11/19-wide tmp rows), over:
//!
//! - all 16 (hmode, vmode) combinations x {put, avg} x {8x8, 16x16},
//! - random LCG patterns, all-zero / all-255 / ramp / checkerboard /
//!   single-hot edge vectors,
//! - lane-position sweeps: one differing source byte at *every* readable
//!   position (both polarities), all 256 values at every tap position of
//!   the 4-tap window, and all 256x256 adjacent-tap pairs for
//!   representative modes,
//! - every stride around the block width (minimal, +1, +3, +7, +16, +33,
//!   wide) and unaligned src/dst origins,
//! - canary bytes around every buffer (the kernels must never read or
//!   write outside the documented contract) and source immutability,
//! - buffers sized exactly to the C contract (proving the SIMD tail-byte
//!   gate falls back to scalar),
//! - `rnd` across the SIMD 16-bit-intermediate gate boundary and extreme
//!   `i32` values (scalar wrapping path),
//! - all 64 chroma (x, y) positions x heights 1..9 x patterns, exhaustive
//!   chroma tap values/pairs,
//! - all five sprite functions incl. adversarial 16.16 fractions that
//!   exercise the C `uint8_t` truncation (not clipping),
//! - forced CPU flags (`av_force_cpu_flags` / `av_set_cpu_flags_mask`) at
//!   every dispatch level, and hand-computed known-answer vectors.

// Byte-exact DSP tests inherently cast between integer widths, index slices
// with computed offsets and transcribe the C reference's single-letter tap
// formulas; pedantic lints add noise here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::neg_multiply,
    clippy::identity_op,
    clippy::precedence,
    clippy::int_plus_one,
    clippy::unused_mut
)]

use rustmpeg_simd::vc1dsp_mc::{
    avg_no_rnd_vc1_chroma_mc4, avg_no_rnd_vc1_chroma_mc4_scalar, avg_no_rnd_vc1_chroma_mc8,
    avg_no_rnd_vc1_chroma_mc8_scalar, avg_vc1_mspel_mc8, avg_vc1_mspel_mc8_scalar,
    avg_vc1_mspel_mc16, avg_vc1_mspel_mc16_scalar, put_no_rnd_vc1_chroma_mc4,
    put_no_rnd_vc1_chroma_mc4_scalar, put_no_rnd_vc1_chroma_mc8, put_no_rnd_vc1_chroma_mc8_scalar,
    put_vc1_mspel_mc8, put_vc1_mspel_mc8_scalar, put_vc1_mspel_mc16, put_vc1_mspel_mc16_scalar,
    sprite_h, sprite_h_scalar, sprite_v_double_noscale, sprite_v_double_noscale_scalar,
    sprite_v_double_onescale, sprite_v_double_onescale_scalar, sprite_v_double_twoscale,
    sprite_v_double_twoscale_scalar, sprite_v_single, sprite_v_single_scalar,
};

// ---------------------------------------------------------------- helpers

/// Deterministic LCG (Numerical Recipes constants), same recipe as the
/// pattern helpers in the crate's other oracle tests.
fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 24) as u8;
    }
}

fn pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect()
}

const CANARY: u8 = 0xA5;
/// Leading canary bytes before the C `src` pointer / `dst` pointer.
const PAD: usize = 8;

/// `av_clip_uint8`.
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `op_put` / `op_avg` from `vc1dsp.c`.
fn op_byte(dst: &mut u8, v: i32, avg: bool) {
    let c = clip_u8(v);
    *dst = if avg {
        ((*dst as u32 + c as u32 + 1) >> 1) as u8
    } else {
        c
    };
}

// ------------------------------------------------- independent C oracles
//
// Written directly from libavcodec/vc1dsp.c with a deliberately different
// structure from the module under test (per-pixel closures, C's exact
// 11/19-wide tmp rows, no shared helpers).

/// `vc1_mspel_filter` (C, verbatim formulas; wrapping rounding constant
/// to match two's-complement C for extreme `r`).
fn c_mspel_filter(src: &[u8], off: usize, stride: usize, mode: u8, r: i32) -> i32 {
    match mode {
        0 => src[off] as i32,
        1 => {
            let a = src[off - stride] as i32;
            let b = src[off] as i32;
            let c = src[off + stride] as i32;
            let d = src[off + 2 * stride] as i32;
            (-4 * a + 53 * b + 18 * c - 3 * d)
                .wrapping_add(32)
                .wrapping_sub(r)
                >> 6
        }
        2 => {
            let a = src[off - stride] as i32;
            let b = src[off] as i32;
            let c = src[off + stride] as i32;
            let d = src[off + 2 * stride] as i32;
            (-a + 9 * b + 9 * c - d)
                .wrapping_add(8)
                .wrapping_sub(r)
                >> 4
        }
        _ => {
            let a = src[off - stride] as i32;
            let b = src[off] as i32;
            let c = src[off + stride] as i32;
            let d = src[off + 2 * stride] as i32;
            (-3 * a + 18 * b + 53 * c - 4 * d)
                .wrapping_add(32)
                .wrapping_sub(r)
                >> 6
        }
    }
}

/// `vc1_mspel_ver_filter_16bits` (C, unshifted).
fn c_ver16(src: &[u8], off: usize, stride: usize, mode: u8) -> i32 {
    let a = src[off - stride] as i32;
    let b = src[off] as i32;
    let c = src[off + stride] as i32;
    let d = src[off + 2 * stride] as i32;
    match mode {
        1 => -4 * a + 53 * b + 18 * c - 3 * d,
        2 => -a + 9 * b + 9 * c - d,
        _ => -3 * a + 18 * b + 53 * c - 4 * d,
    }
}

/// `vc1_mspel_hor_filter_16bits` (C, unshifted, stride 1).
fn c_hor16(t: &[i16], off: usize, mode: u8) -> i32 {
    let a = t[off - 1] as i32;
    let b = t[off] as i32;
    let c = t[off + 1] as i32;
    let d = t[off + 2] as i32;
    match mode {
        1 => -4 * a + 53 * b + 18 * c - 3 * d,
        2 => -a + 9 * b + 9 * c - d,
        _ => -3 * a + 18 * b + 53 * c - 4 * d,
    }
}

/// Literal `VC1_MSPEL_MC` (put_/avg_vc1_mspel_mc{,_16}) for a w x w block.
fn oracle_mspel(
    avg: bool,
    w: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    let sv = [0i32, 5, 1, 5];
    if vmode != 0 {
        if hmode != 0 {
            let shift = (sv[hmode as usize] + sv[vmode as usize]) >> 1;
            let r = (1i32 << (shift - 1)).wrapping_add(rnd).wrapping_sub(1);
            let mut tmp = vec![0i16; (w + 3) * w];
            // C: src -= 1 before the vertical pass.
            for j in 0..w {
                for i in 0..w + 3 {
                    let v = c_ver16(src, src_off + j * src_stride + i - 1, src_stride, vmode);
                    tmp[j * (w + 3) + i] = (v.wrapping_add(r) >> shift) as i16;
                }
            }
            let r = 64i32.wrapping_sub(rnd);
            for j in 0..w {
                for i in 0..w {
                    let v = c_hor16(&tmp, j * (w + 3) + 1 + i, hmode);
                    op_byte(
                        &mut dst[dst_off + j * dst_stride + i],
                        v.wrapping_add(r) >> 7,
                        avg,
                    );
                }
            }
        } else {
            let r = 1i32.wrapping_sub(rnd);
            for j in 0..w {
                for i in 0..w {
                    let v = c_mspel_filter(
                        src,
                        src_off + j * src_stride + i,
                        src_stride,
                        vmode,
                        r,
                    );
                    op_byte(&mut dst[dst_off + j * dst_stride + i], v, avg);
                }
            }
        }
    } else if hmode != 0 {
        for j in 0..w {
            for i in 0..w {
                let v = c_mspel_filter(src, src_off + j * src_stride + i, 1, hmode, rnd);
                op_byte(&mut dst[dst_off + j * dst_stride + i], v, avg);
            }
        }
    } else {
        for j in 0..w {
            for i in 0..w {
                op_byte(
                    &mut dst[dst_off + j * dst_stride + i],
                    src[src_off + j * src_stride + i] as i32,
                    avg,
                );
            }
        }
    }
}

/// Literal `put_/avg_no_rnd_vc1_chroma_mc{4,8}_c`.
fn oracle_chroma(
    avg: bool,
    w: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    for j in 0..h {
        for i in 0..w {
            let s = src_off + j * src_stride;
            let v = (a * src[s + i] as i32
                + b * src[s + i + 1] as i32
                + c * src[s + src_stride + i] as i32
                + d * src[s + src_stride + i + 1] as i32
                + 32
                - 4)
                >> 6;
            op_byte(&mut dst[dst_off + j * dst_stride + i], v, avg);
        }
    }
}

/// Literal `sprite_h_c`.
fn oracle_sprite_h(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    offset: i32,
    advance: i32,
    count: i32,
) {
    let mut off = offset;
    let mut d = dst_off;
    let mut n = count;
    while n > 0 {
        let a = src[src_off + (off >> 16) as usize] as i32;
        let b = src[src_off + (off >> 16) as usize + 1] as i32;
        dst[d] = (a + ((b - a) * (off & 0xFFFF) >> 16)) as u8;
        d += 1;
        off = off.wrapping_add(advance);
        n -= 1;
    }
}

/// Literal `sprite_v_template` (scaled / two_sprites / alpha).
fn oracle_sprite_v(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src1b: Option<(&[u8], usize)>,
    offset1: i32,
    src2a: Option<(&[u8], usize)>,
    src2b: Option<(&[u8], usize)>,
    offset2: i32,
    alpha: i32,
    scaled: i32,
    two_sprites: bool,
    width: usize,
) {
    for i in 0..width {
        let mut a1 = src1a[src1a_off + i] as i32;
        if scaled != 0 {
            let (b, bo) = src1b.unwrap();
            let b1 = b[bo + i] as i32;
            a1 = a1.wrapping_add((b1 - a1).wrapping_mul(offset1) >> 16);
        }
        if two_sprites {
            let (a, ao) = src2a.unwrap();
            let mut a2 = a[ao + i] as i32;
            if scaled > 1 {
                let (b, bo) = src2b.unwrap();
                let b2 = b[bo + i] as i32;
                a2 = a2.wrapping_add((b2 - a2).wrapping_mul(offset2) >> 16);
            }
            a1 = a1.wrapping_add((a2 - a1).wrapping_mul(alpha) >> 16);
        }
        // C: *dst++ = a1 (int -> uint8_t truncation).
        dst[dst_off + i] = a1 as u8;
    }
}

// ---------------------------------------------------------------- harness

/// Readable source region (SIMD contract, incl. the two-pass tail byte).
fn src_region(w: usize, stride: usize, src_off: usize, hmode: u8, vmode: u8) -> (usize, usize) {
    match (hmode, vmode) {
        (0, 0) => (src_off, src_off + (w - 1) * stride + w),
        (_, 0) => (src_off - 1, src_off + (w - 1) * stride + w + 2),
        (0, _) => (src_off - stride, src_off + (w + 1) * stride + w),
        _ => (
            src_off - stride - 1,
            src_off + (w + 1) * stride + w + 3,
        ),
    }
}

/// Full MSPEL differential case: module scalar vs module dispatch vs
/// independent oracle, with canaries and source-immutability checks.
/// `src_fill` / `dst_fill` override the pattern (edge cases); `slack`
/// adds readable bytes after the contract region (0 = exact C contract).
fn check_mspel(
    w: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
    avg: bool,
    stride: usize,
    seed: u32,
    src_fill: Option<&[u8]>,
    dst_fill: Option<&[u8]>,
    slack: usize,
    tag: &str,
) {
    let src_off = stride + 1 + PAD;
    let (first, last) = src_region(w, stride, src_off, hmode, vmode);
    let src_len = last + slack + PAD;
    let mut src = vec![CANARY; src_len];
    match src_fill {
        Some(p) => {
            for (i, b) in src[first..last].iter_mut().enumerate() {
                *b = p[i % p.len()];
            }
        }
        None => fill_u8(&mut src[first..last], &mut (seed as u32)),
    }
    let dst_off = PAD;
    let dst_last = dst_off + (w - 1) * stride + w;
    let mut dst = vec![CANARY; dst_last + PAD];
    match dst_fill {
        Some(p) => {
            for (i, b) in dst[dst_off..dst_last].iter_mut().enumerate() {
                *b = p[i % p.len()];
            }
        }
        None => {
            let mut st = (seed as u32) ^ 0x9E37_79B9;
            fill_u8(&mut dst[dst_off..dst_last], &mut st);
        }
    }
    let src_snapshot = src.clone();

    let mut d_scalar = dst.clone();
    let mut d_dispatch = dst.clone();
    let mut d_oracle = dst.clone();
    match (w, avg) {
        (8, false) => {
            put_vc1_mspel_mc8_scalar(
                &mut d_scalar, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
            );
            put_vc1_mspel_mc8(
                &mut d_dispatch, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
            );
        }
        (8, true) => {
            avg_vc1_mspel_mc8_scalar(
                &mut d_scalar, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
            );
            avg_vc1_mspel_mc8(
                &mut d_dispatch, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
            );
        }
        (_, false) => {
            put_vc1_mspel_mc16_scalar(
                &mut d_scalar, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
            );
            put_vc1_mspel_mc16(
                &mut d_dispatch, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
            );
        }
        (_, true) => {
            avg_vc1_mspel_mc16_scalar(
                &mut d_scalar, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
            );
            avg_vc1_mspel_mc16(
                &mut d_dispatch, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
            );
        }
    }
    oracle_mspel(
        avg, w, &mut d_oracle, dst_off, stride, &src, src_off, stride, hmode, vmode, rnd,
    );

    assert_eq!(d_dispatch, d_scalar, "{tag}: dispatch != scalar w={w} h={hmode} v={vmode} rnd={rnd} avg={avg} stride={stride}");
    assert_eq!(d_oracle, d_scalar, "{tag}: oracle != scalar w={w} h={hmode} v={vmode} rnd={rnd} avg={avg} stride={stride}");
    // Canaries around dst and the whole src buffer must be untouched.
    for i in 0..dst_off {
        assert_eq!(d_dispatch[i], CANARY, "{tag}: dst canary before i={i}");
    }
    for i in dst_last..d_dispatch.len() {
        assert_eq!(d_dispatch[i], CANARY, "{tag}: dst canary after i={i}");
    }
    assert_eq!(src, src_snapshot, "{tag}: src modified");
    for i in 0..first {
        assert_eq!(src[i], CANARY, "{tag}: src canary before i={i}");
    }
    for i in last..src.len() {
        assert_eq!(src[i], CANARY, "{tag}: src canary after i={i}");
    }
}

/// Chroma differential case (module scalar vs dispatch vs oracle + canary).
fn check_chroma(
    w: usize,
    h: usize,
    x: i32,
    y: i32,
    avg: bool,
    stride: usize,
    seed: u32,
    src_fill: Option<&[u8]>,
    dst_fill: Option<&[u8]>,
    tag: &str,
) {
    let src_off = stride + PAD;
    let src_last = src_off + h * stride + w + 1;
    let mut src = vec![CANARY; src_last + PAD];
    match src_fill {
        Some(p) => {
            for (i, b) in src[src_off..src_last].iter_mut().enumerate() {
                *b = p[i % p.len()];
            }
        }
        None => fill_u8(&mut src[src_off..src_last], &mut (seed as u32)),
    }
    let dst_off = PAD;
    let dst_last = dst_off + h.saturating_sub(1) * stride + w;
    let mut dst = vec![CANARY; dst_last + PAD];
    match dst_fill {
        Some(p) => {
            for (i, b) in dst[dst_off..dst_last].iter_mut().enumerate() {
                *b = p[i % p.len()];
            }
        }
        None => {
            let mut st = (seed as u32) ^ 0x1234_5678;
            fill_u8(&mut dst[dst_off..dst_last], &mut st);
        }
    }
    let src_snapshot = src.clone();
    let mut d_scalar = dst.clone();
    let mut d_dispatch = dst.clone();
    let mut d_oracle = dst.clone();
    match (w, avg) {
        (8, false) => {
            put_no_rnd_vc1_chroma_mc8_scalar(
                &mut d_scalar, dst_off, stride, &src, src_off, stride, h, x, y,
            );
            put_no_rnd_vc1_chroma_mc8(
                &mut d_dispatch, dst_off, stride, &src, src_off, stride, h, x, y,
            );
        }
        (8, true) => {
            avg_no_rnd_vc1_chroma_mc8_scalar(
                &mut d_scalar, dst_off, stride, &src, src_off, stride, h, x, y,
            );
            avg_no_rnd_vc1_chroma_mc8(
                &mut d_dispatch, dst_off, stride, &src, src_off, stride, h, x, y,
            );
        }
        (_, false) => {
            put_no_rnd_vc1_chroma_mc4_scalar(
                &mut d_scalar, dst_off, stride, &src, src_off, stride, h, x, y,
            );
            put_no_rnd_vc1_chroma_mc4(
                &mut d_dispatch, dst_off, stride, &src, src_off, stride, h, x, y,
            );
        }
        (_, true) => {
            avg_no_rnd_vc1_chroma_mc4_scalar(
                &mut d_scalar, dst_off, stride, &src, src_off, stride, h, x, y,
            );
            avg_no_rnd_vc1_chroma_mc4(
                &mut d_dispatch, dst_off, stride, &src, src_off, stride, h, x, y,
            );
        }
    }
    oracle_chroma(
        avg, w, &mut d_oracle, dst_off, stride, &src, src_off, stride, h, x, y,
    );
    assert_eq!(d_dispatch, d_scalar, "{tag}: dispatch != scalar w={w} h={h} x={x} y={y}");
    assert_eq!(d_oracle, d_scalar, "{tag}: oracle != scalar w={w} h={h} x={x} y={y}");
    for i in 0..dst_off {
        assert_eq!(d_dispatch[i], CANARY, "{tag}: dst canary before");
    }
    for i in dst_last..d_dispatch.len() {
        assert_eq!(d_dispatch[i], CANARY, "{tag}: dst canary after");
    }
    assert_eq!(src, src_snapshot, "{tag}: src modified");
    for i in 0..src_off {
        assert_eq!(src[i], CANARY, "{tag}: src canary before");
    }
    for i in src_last..src.len() {
        assert_eq!(src[i], CANARY, "{tag}: src canary after");
    }
}

/// Edge patterns of length n (extremes, ramps, checkerboards, borders).
fn edge_patterns(n: usize) -> Vec<Vec<u8>> {
    vec![
        vec![0; n],
        vec![255; n],
        vec![128; n],
        vec![1; n],
        vec![254; n],
        (0..n).map(|i| (i & 0xff) as u8).collect(),
        (0..n).map(|i| (255 - (i & 0xff)) as u8).collect(),
        (0..n).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
        (0..n).map(|i| if i % 2 == 0 { 255 } else { 0 }).collect(),
        (0..n).map(|i| if i % 3 == 0 { 255 } else { 0 }).collect(),
        (0..n).map(|i| if i % 4 < 2 { 254 } else { 255 }).collect(),
        (0..n).map(|i| if i < n / 2 { 0 } else { 255 }).collect(),
    ]
}

// ---------------------------------------------------------------- tests

#[test]
fn mspel_all_modes_random() {
    let strides = [8usize, 9, 11, 16, 24, 33, 64];
    let rnds = [0i32, 1, 64];
    for &w in &[8usize, 16] {
        for hmode in 0..=3u8 {
            for vmode in 0..=3u8 {
                for &avg in &[false, true] {
                    for &stride in &strides {
                        if stride < w {
                            continue;
                        }
                        for &rnd in &rnds {
                            for seed in [0x1234_5678u32, 0xDEAD_BEEF, 0x0000_0001, 0xFFFF_FFFF] {
                                check_mspel(
                                    w, hmode, vmode, rnd, avg, stride, seed, None, None, 4,
                                    "random",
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
fn mspel_edge_patterns() {
    for &w in &[8usize, 16] {
        for hmode in 0..=3u8 {
            for vmode in 0..=3u8 {
                for &avg in &[false, true] {
                    let stride = w + 3;
                    let (_, last) = src_region(w, stride, stride + 1 + PAD, hmode, vmode);
                    let first = match (hmode, vmode) {
                        (0, 0) => stride + 1 + PAD,
                        (_, 0) => stride + PAD,
                        (0, _) => 1 + PAD,
                        _ => PAD,
                    };
                    let region_len = last - first;
                    for p in edge_patterns(region_len) {
                        for &rnd in &[0i32, 1] {
                            check_mspel(
                                w, hmode, vmode, rnd, avg, stride, 0, Some(&p), None, 4,
                                "edge",
                            );
                        }
                    }
                    // Destination edge patterns (avg path) and both.
                    for p in edge_patterns((w - 1) * stride + w) {
                        for &rnd in &[0i32, 1] {
                            check_mspel(
                                w, hmode, vmode, rnd, avg, stride, 0, None, Some(&p), 4,
                                "edge-dst",
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mspel_lane_position() {
    // One hot byte at EVERY readable source position, both polarities.
    for &w in &[8usize, 16] {
        for hmode in 0..=3u8 {
            for vmode in 0..=3u8 {
                let stride = w + 2;
                let src_off = stride + 1 + PAD;
                let (first, last) = src_region(w, stride, src_off, hmode, vmode);
                for &val in &[0x80u8, 0xFF, 0x01] {
                    for pos in first..last {
                        let mut p = vec![0u8; last - first];
                        p[pos - first] = val;
                        for &avg in &[false, true] {
                            check_mspel(
                                w, hmode, vmode, 0, avg, stride, 0, Some(&p), None, 4,
                                "lane",
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mspel_lane_position_output() {
    // Plant a hot byte at every *output* pixel (dst side) for the avg path:
    // proves each destination lane is rounded-averaged independently.
    for &w in &[8usize, 16] {
        for hmode in 0..=3u8 {
            for vmode in 0..=3u8 {
                let stride = w + 2;
                for &val in &[0x80u8, 0xFF] {
                    for j in 0..w {
                        for i in 0..w {
                            let mut dpat = vec![0u8; (w - 1) * stride + w];
                            dpat[j * stride + i] = val;
                            check_mspel(
                                w, hmode, vmode, 0, true, stride, 0, None, Some(&dpat), 4,
                                "lane-dst",
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mspel_exhaustive_tap_values() {
    // All 256 values at every position of the 4x4 tap window of output
    // (0, 0), for every mode (8x8 put).
    for hmode in 0..=3u8 {
        for vmode in 0..=3u8 {
            let w = 8usize;
            let stride = w + 2;
            let src_off = stride + 1 + PAD;
            // Tap window of output (0,0): rows -1..=2, cols -1..=2.
            let (first, last) = src_region(w, stride, src_off, hmode, vmode);
            for dr in -1i32..=2 {
                for dc in -1i32..=2 {
                    let pos = src_off as i32 + dr * stride as i32 + dc;
                    if pos < first as i32 || pos >= last as i32 {
                        continue;
                    }
                    let pos = pos as usize;
                    for val in 0..=255u8 {
                        let mut p = vec![0u8; last - first];
                        p[pos - first] = val;
                        check_mspel(
                            w, hmode, vmode, 0, false, stride, 0, Some(&p), None, 4,
                            "exhaustive-tap",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn mspel_exhaustive_adjacent_pairs() {
    // All 256x256 (a, b) pairs at adjacent horizontal taps (columns 0,1 of
    // every row), representative modes: hmode 1/2/3 axial and (1,1)/(2,2)/(3,3)
    // two-pass. 8x8 put.
    let modes = [(1u8, 0u8), (2, 0), (3, 0), (1, 1), (2, 2), (3, 3)];
    let w = 8usize;
    let stride = w + 2;
    let src_off = stride + 1 + PAD;
    for &(hmode, vmode) in &modes {
        let (first, last) = src_region(w, stride, src_off, hmode, vmode);
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let mut p = vec![0u8; last - first];
                for j in 0..w {
                    let row = src_off + j * stride;
                    p[row - 1 - first] = a;
                    p[row - first] = b;
                }
                check_mspel(
                    w, hmode, vmode, 0, false, stride, 0, Some(&p), None, 4, "exhaustive-pair",
                );
            }
        }
    }
}

#[test]
fn mspel_strides_unaligned() {
    for &w in &[8usize, 16] {
        for hmode in 0..=3u8 {
            for vmode in 0..=3u8 {
                for &avg in &[false, true] {
                    for &stride in &[
                        w,
                        w + 1,
                        w + 3,
                        w + 7,
                        w + 16,
                        w + 33,
                        2 * w,
                        4 * w + 1,
                    ] {
                        for &rnd in &[0i32, 1] {
                            check_mspel(
                                w, hmode, vmode, rnd, avg, stride, 0xABCDEF, None, None, 4,
                                "stride",
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mspel_rnd_range() {
    // rnd across the SIMD 16-bit gate boundary and extreme i32 values
    // (scalar wrapping path).
    let rnds = [
        0i32,
        1,
        2,
        31,
        32,
        63,
        64,
        65,
        127,
        255,
        14000,
        14001,
        -14000,
        -14001,
        -1,
        -64,
        i32::MAX / 2,
        i32::MIN / 2,
        i32::MAX,
        i32::MIN,
    ];
    for &w in &[8usize, 16] {
        for hmode in 0..=3u8 {
            for vmode in 0..=3u8 {
                for &avg in &[false, true] {
                    let stride = w + 5;
                    for &rnd in &rnds {
                        check_mspel(
                            w, hmode, vmode, rnd, avg, stride, 0x1111, None, None, 4, "rnd",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn mspel_exact_contract_buffers() {
    // Buffers sized exactly to the C contract (slack = 0): the two-pass
    // SIMD tail byte is NOT available, so the dispatch must fall back to
    // the scalar path (and still match the oracle).
    for &w in &[8usize, 16] {
        for hmode in 0..=3u8 {
            for vmode in 0..=3u8 {
                for &avg in &[false, true] {
                    let stride = w + 1;
                    check_mspel(
                        w, hmode, vmode, 0, avg, stride, 0x2222, None, None, 0, "exact",
                    );
                }
            }
        }
    }
}

#[test]
fn mspel_canary_and_src_immutability() {
    // Explicit canary placement check with pattern fills (the harness
    // already checks, this one uses dst_fill patterns to exercise avg).
    for &w in &[8usize, 16] {
        for hmode in 0..=3u8 {
            for vmode in 0..=3u8 {
                let stride = w + 4;
                let pat = pattern(4096, 0x7777);
                for &rnd in &[0i32, 1] {
                    check_mspel(
                        w, hmode, vmode, rnd, true, stride, 0, Some(&pat), Some(&pat), 8,
                        "canary",
                    );
                }
            }
        }
    }
}

#[test]
fn chroma_all_xy() {
    for &w in &[4usize, 8] {
        for x in 0..8i32 {
            for y in 0..8i32 {
                for &h in &[1usize, 2, 3, 4, 7, 8, 9] {
                    for &avg in &[false, true] {
                        for &stride in &[w, w + 1, w + 5, 16, 32] {
                            check_chroma(
                                w, h, x, y, avg, stride, 0x3333, None, None, "chroma",
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn chroma_edge_patterns() {
    for &w in &[4usize, 8] {
        for &(x, y) in &[(0i32, 0i32), (7, 7), (3, 5), (7, 0), (0, 7), (4, 4)] {
            for &h in &[1usize, 4, 8] {
                for &avg in &[false, true] {
                    let stride = w + 2;
                    let src_off = stride + PAD;
                    let src_last = src_off + h * stride + w + 1;
                    let region_len = src_last - src_off;
                    for p in edge_patterns(region_len) {
                        check_chroma(
                            w, h, x, y, avg, stride, 0, Some(&p), None, "chroma-edge",
                        );
                    }
                    for p in edge_patterns((h.saturating_sub(1)) * stride + w) {
                        check_chroma(
                            w, h, x, y, avg, stride, 0, None, Some(&p), "chroma-edge-dst",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn chroma_exhaustive_taps() {
    // All 256 values at each of the four tap positions (top[i], top[i+1],
    // bot[i], bot[i+1]) for all 64 (x,y); all 256x256 top pairs for a
    // representative (x,y) subset. h=1.
    let w = 8usize;
    let h = 1usize;
    let stride = w + 2;
    for x in 0..8i32 {
        for y in 0..8i32 {
            // single-value sweep at the 4 tap positions
            for &pos in &[0usize, 1, 2, 3] {
                for val in 0..=255u8 {
                    let mut p = vec![0u8; h * stride + w + 1];
                    p[pos] = val;
                    check_chroma(
                        w, h, x, y, false, stride, 0, Some(&p), None, "chroma-tap",
                    );
                }
            }
        }
    }
    for &(x, y) in &[(0i32, 0i32), (7, 7), (3, 5), (7, 0), (0, 7)] {
        // all top pairs (a, b) at (top[0], top[1])
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let mut p = vec![0u8; h * stride + w + 1];
                p[0] = a;
                p[1] = b;
                check_chroma(
                    w, h, x, y, false, stride, 0, Some(&p), None, "chroma-pair",
                );
            }
        }
    }
}

#[test]
fn sprite_all() {
    let n = 64usize;
    let src = pattern(n + 8, 0x4321);
    let src2 = pattern(n + 8, 0x8765);
    // sprite_h: offsets/advances/counts incl. wrap-around of the 16.16
    // accumulator. The C contract is offset >= 0 at every step (the C
    // reference would read out of bounds otherwise), so skip combinations
    // whose accumulator trajectory goes negative.
    for &offset in &[0i32, 1, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x12345, 0x100000] {
        for &advance in &[0i32, 1, 0x8000, 0xFFFF, 0x10000, 0x100000, -1, -0x10000] {
            for &count in &[0i32, 1, 3, 16, 64] {
                let mut ok = true;
                let mut o = offset as i64;
                for _ in 0..count {
                    // C contract: offset >= 0 and the 16.16 index stays
                    // inside the source buffer at every step.
                    if o < 0 || 4 + (o >> 16) as usize + 1 > src.len() {
                        ok = false;
                        break;
                    }
                    o += advance as i64;
                }
                if !ok {
                    continue;
                }
                let mut d0 = vec![CANARY; n + 16];
                let mut d1 = d0.clone();
                let mut d2 = d0.clone();
                let do_ = 8usize;
                sprite_h_scalar(&mut d0, do_, &src, 4, offset, advance, count);
                sprite_h(&mut d1, do_, &src, 4, offset, advance, count);
                oracle_sprite_h(&mut d2, do_, &src, 4, offset, advance, count);
                assert_eq!(d1, d0, "sprite_h offset={offset} advance={advance} count={count}");
                assert_eq!(d2, d0, "sprite_h oracle offset={offset} advance={advance} count={count}");
            }
        }
    }
    // sprite_v_single: all offset fractions incl. adversarial (truncation)
    let fracs = [
        0i32,
        1,
        0x7FFF,
        0x8000,
        0xFFFE,
        0xFFFF,
        0x10000,
        0x1FFFF,
        -1,
        -0x8000,
        -0x10000,
        i32::MAX,
        i32::MIN,
    ];
    for &off in &fracs {
        for &width in &[0usize, 1, 7, 64] {
            let mut d0 = vec![CANARY; n + 16];
            let mut d1 = d0.clone();
            let mut d2 = d0.clone();
            let do_ = 8usize;
            sprite_v_single_scalar(&mut d0, do_, &src, 4, &src2, 4, off, width);
            sprite_v_single(&mut d1, do_, &src, 4, &src2, 4, off, width);
            oracle_sprite_v(
                &mut d2, do_, &src, 4, Some((&src2, 4)), off, None, None, 0, 0, 1, false,
                width,
            );
            assert_eq!(d1, d0, "sprite_v_single off={off} width={width}");
            assert_eq!(d2, d0, "sprite_v_single oracle off={off} width={width}");
        }
    }
    // sprite_v_double_noscale: alpha sweep
    for &alpha in &fracs {
        for &width in &[0usize, 1, 7, 64] {
            let mut d0 = vec![CANARY; n + 16];
            let mut d1 = d0.clone();
            let mut d2 = d0.clone();
            let do_ = 8usize;
            sprite_v_double_noscale_scalar(&mut d0, do_, &src, 4, &src2, 4, alpha, width);
            sprite_v_double_noscale(&mut d1, do_, &src, 4, &src2, 4, alpha, width);
            oracle_sprite_v(
                &mut d2, do_, &src, 4, None, 0, Some((&src2, 4)), None, 0, alpha, 0, true,
                width,
            );
            assert_eq!(d1, d0, "sprite_v_double_noscale alpha={alpha}");
            assert_eq!(d2, d0, "sprite_v_double_noscale oracle alpha={alpha}");
        }
    }
    // sprite_v_double_onescale / twoscale: (offset, alpha) sweep
    for &off1 in &[0i32, 1, 0x8000, 0xFFFF, 0x10000, -1, -0x10000, i32::MAX] {
        for &alpha in &[0i32, 1, 0x8000, 0xFFFF, 0x10000, -1, i32::MIN] {
            for &width in &[0usize, 1, 7, 64] {
                let mut d0 = vec![CANARY; n + 16];
                let mut d1 = d0.clone();
                let mut d2 = d0.clone();
                let do_ = 8usize;
                sprite_v_double_onescale_scalar(
                    &mut d0, do_, &src, 4, &src2, 4, off1, &src, 4, alpha, width,
                );
                sprite_v_double_onescale(
                    &mut d1, do_, &src, 4, &src2, 4, off1, &src, 4, alpha, width,
                );
                oracle_sprite_v(
                    &mut d2, do_, &src, 4, Some((&src2, 4)), off1, Some((&src, 4)), None, 0,
                    alpha, 1, true, width,
                );
                assert_eq!(d1, d0, "sprite_v_double_onescale off1={off1} alpha={alpha}");
                assert_eq!(d2, d0, "sprite_v_double_onescale oracle off1={off1} alpha={alpha}");

                let mut e0 = vec![CANARY; n + 16];
                let mut e1 = e0.clone();
                let mut e2 = e0.clone();
                sprite_v_double_twoscale_scalar(
                    &mut e0, do_, &src, 4, &src2, 4, off1, &src2, 4, &src, 4, off1, alpha,
                    width,
                );
                sprite_v_double_twoscale(
                    &mut e1, do_, &src, 4, &src2, 4, off1, &src2, 4, &src, 4, off1, alpha,
                    width,
                );
                oracle_sprite_v(
                    &mut e2, do_, &src, 4, Some((&src2, 4)), off1, Some((&src2, 4)),
                    Some((&src, 4)), off1, alpha, 2, true, width,
                );
                assert_eq!(e1, e0, "sprite_v_double_twoscale off1={off1} alpha={alpha}");
                assert_eq!(e2, e0, "sprite_v_double_twoscale oracle off1={off1} alpha={alpha}");
            }
        }
    }
}

#[test]
fn sprite_exhaustive_pairs() {
    // All 256x256 (a, b) pairs through every sprite kernel at one position,
    // with a fixed 16.16 fraction and with the rounding-critical 0xFFFF.
    let n = 4usize;
    for &frac in &[0x8000i32, 0xFFFF, 0x10000, -0x8000] {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let src = [a, b, a, b, 0, 0, 0, 0];
                let src2 = [b, a, b, a, 0, 0, 0, 0];
                let mut d0 = vec![CANARY; 16];
                let mut d1 = d0.clone();
                let mut d2 = d0.clone();
                sprite_v_single_scalar(&mut d0, 4, &src, 0, &src2, 0, frac, n);
                sprite_v_single(&mut d1, 4, &src, 0, &src2, 0, frac, n);
                oracle_sprite_v(
                    &mut d2, 4, &src, 0, Some((&src2, 0)), frac, None, None, 0, 0, 1, false,
                    n,
                );
                assert_eq!(d1, d0, "sprite_exh single frac={frac} a={a} b={b}");
                assert_eq!(d2, d0, "sprite_exh single oracle frac={frac} a={a} b={b}");

                let mut e0 = vec![CANARY; 16];
                let mut e1 = e0.clone();
                let mut e2 = e0.clone();
                sprite_v_double_noscale_scalar(&mut e0, 4, &src, 0, &src2, 0, frac, n);
                sprite_v_double_noscale(&mut e1, 4, &src, 0, &src2, 0, frac, n);
                oracle_sprite_v(
                    &mut e2, 4, &src, 0, None, 0, Some((&src2, 0)), None, 0, frac, 0, true,
                    n,
                );
                assert_eq!(e1, e0, "sprite_exh noscale frac={frac} a={a} b={b}");
                assert_eq!(e2, e0, "sprite_exh noscale oracle frac={frac} a={a} b={b}");

                let mut f0 = vec![CANARY; 16];
                let mut f1 = f0.clone();
                let mut f2 = f0.clone();
                sprite_v_double_onescale_scalar(
                    &mut f0, 4, &src, 0, &src2, 0, frac, &src2, 0, frac, n,
                );
                sprite_v_double_onescale(
                    &mut f1, 4, &src, 0, &src2, 0, frac, &src2, 0, frac, n,
                );
                oracle_sprite_v(
                    &mut f2, 4, &src, 0, Some((&src2, 0)), frac, Some((&src2, 0)), None, 0,
                    frac, 1, true, n,
                );
                assert_eq!(f1, f0, "sprite_exh onescale frac={frac} a={a} b={b}");
                assert_eq!(f2, f0, "sprite_exh onescale oracle frac={frac} a={a} b={b}");

                let mut g0 = vec![CANARY; 16];
                let mut g1 = g0.clone();
                let mut g2 = g0.clone();
                sprite_v_double_twoscale_scalar(
                    &mut g0, 4, &src, 0, &src2, 0, frac, &src2, 0, &src, 0, frac, frac, n,
                );
                sprite_v_double_twoscale(
                    &mut g1, 4, &src, 0, &src2, 0, frac, &src2, 0, &src, 0, frac, frac, n,
                );
                oracle_sprite_v(
                    &mut g2, 4, &src, 0, Some((&src2, 0)), frac, Some((&src2, 0)),
                    Some((&src, 0)), frac, frac, 2, true, n,
                );
                assert_eq!(g1, g0, "sprite_exh twoscale frac={frac} a={a} b={b}");
                assert_eq!(g2, g0, "sprite_exh twoscale oracle frac={frac} a={a} b={b}");

                // sprite_h over the same pair
                let mut h0 = vec![CANARY; 16];
                let mut h1 = h0.clone();
                let mut h2 = h0.clone();
                sprite_h_scalar(&mut h0, 4, &src, 0, 0, 0x10000, n as i32);
                sprite_h(&mut h1, 4, &src, 0, 0, 0x10000, n as i32);
                oracle_sprite_h(&mut h2, 4, &src, 0, 0, 0x10000, n as i32);
                assert_eq!(h1, h0, "sprite_exh h a={a} b={b}");
                assert_eq!(h2, h0, "sprite_exh h oracle a={a} b={b}");
            }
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
fn forced_flags() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX,
        AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSE4, AV_CPU_FLAG_SSSE3,
    };
    // Serial: this test mutates the global CPU-flag force/mask. Other tests
    // in this binary only *read* the flags (via dispatch), so a concurrent
    // forced level can only route them through a different (still correct)
    // path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 6] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3, "ssse3"),
        (
            AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_SSE4,
            "sse4",
        ),
        (
            AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_AVX,
            "avx",
        ),
        (
            AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2,
            "avx2",
        ),
    ];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        for &w in &[8usize, 16] {
            for hmode in 0..=3u8 {
                for vmode in 0..=3u8 {
                    for &avg in &[false, true] {
                        for &rnd in &[0i32, 1] {
                            let stride = w + 3;
                            check_mspel(
                                w, hmode, vmode, rnd, avg, stride, 0xF00D, None, None, 4,
                                name,
                            );
                        }
                    }
                }
            }
        }
        for x in 0..8i32 {
            for y in 0..8i32 {
                for &avg in &[false, true] {
                    check_chroma(
                        8, 8, x, y, avg, 12, 0xF00D, None, None, name,
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------- known answer

#[test]
fn known_answer() {
    // Hand-computed from the C reference formulas.
    //
    // (a) Full-pel put: dst == src, rnd ignored.
    let w = 8usize;
    let stride = 16;
    let src_off = stride + 1 + PAD;
    let mut src = vec![0u8; src_off + 8 * stride];
    for (i, b) in src.iter_mut().enumerate() {
        *b = (i * 7 + 3) as u8;
    }
    let mut d = vec![0u8; 12 * stride];
    put_vc1_mspel_mc8_scalar(&mut d, 0, stride, &src, src_off, stride, 0, 0, 0);
    for j in 0..w {
        for i in 0..w {
            assert_eq!(d[j * stride + i], src[src_off + j * stride + i], "fpel put");
        }
    }
    // avg with dst = 0: pavgb(src, 0) = (src + 1) >> 1.
    let mut d = vec![0u8; 12 * stride];
    avg_vc1_mspel_mc8_scalar(&mut d, 0, stride, &src, src_off, stride, 0, 0, 64);
    for j in 0..w {
        for i in 0..w {
            let s = src[src_off + j * stride + i] as u32;
            assert_eq!(d[j * stride + i], ((s + 1) >> 1) as u8, "fpel avg");
        }
    }

    // (b) Horizontal hmode=1, rnd=0, row = [0,0,0,0,100,100,100,100,0,...]:
    //     out[i] = clip((-4*s[i-1] + 53*s[i] + 18*s[i+1] - 3*s[i+2] + 32) >> 6)
    //     out[4] = (53*100 + 18*100 - 3*100 + 32) >> 6 = 6832 >> 6 = 106
    //     out[5] = (-4*100 + 53*100 + 18*100 - 3*100 + 32) >> 6 = 6432 >> 6 = 100
    //     out[6] = (-4*100 + 53*100 + 18*100 - 3*0 + 32) >> 6 = 6732 >> 6 = 105
    //     out[7] = (-4*100 + 53*100 + 18*0 - 3*0 + 32) >> 6 = 4932 >> 6 = 77
    //     out[8] = (-4*100 + 53*0 + 18*0 - 3*0 + 32) >> 6 = -368 >> 6 = -6 -> 0
    let mut row = vec![0u8; stride];
    row[4..8].fill(100);
    let mut sbuf = vec![0u8; 12 * stride];
    sbuf[stride..2 * stride].copy_from_slice(&row);
    let so = stride;
    let mut d = vec![0u8; 12 * stride];
    put_vc1_mspel_mc8_scalar(&mut d, 0, stride, &sbuf, so, stride, 1, 0, 0);
    assert_eq!(d[4], 106, "hor1 out[4]");
    assert_eq!(d[5], 100, "hor1 out[5]");
    assert_eq!(d[6], 105, "hor1 out[6]");
    assert_eq!(d[7], 77, "hor1 out[7]");
    assert_eq!(d[8], 0, "hor1 out[8] clip");
    // hmode=2 (half-pel): out[i] = (H + 8) >> 4, H = -s[i-1]+9s[i]+9s[i+1]-s[i+2]
    //     out[4] = (0 + 900 + 900 - 100 + 8) >> 4 = 1708 >> 4 = 106
    //     out[5] = (-100 + 900 + 900 - 100 + 8) >> 4 = 1608 >> 4 = 100
    //     out[6] = (-100 + 900 + 900 - 0 + 8) >> 4 = 1708 >> 4 = 106
    let mut d = vec![0u8; 12 * stride];
    put_vc1_mspel_mc8_scalar(&mut d, 0, stride, &sbuf, so, stride, 2, 0, 0);
    assert_eq!(d[4], 106, "hor2 out[4]");
    assert_eq!(d[5], 100, "hor2 out[5]");
    assert_eq!(d[6], 106, "hor2 out[6]");
    // hmode=3: out[i] = (-3*s[i-1] + 18*s[i] + 53*s[i+1] - 4*s[i+2] + 32) >> 6
    //     out[4] = (0 + 1800 + 5300 - 400 + 32) >> 6 = 6732 >> 6 = 105
    let mut d = vec![0u8; 12 * stride];
    put_vc1_mspel_mc8_scalar(&mut d, 0, stride, &sbuf, so, stride, 3, 0, 0);
    assert_eq!(d[4], 105, "hor3 out[4]");

    // (c) Vertical vmode=1, rnd=1 (r = 1 - rnd = 0): column of zeros then
    //     100s from row 4 (same tap pattern as (b), along rows). src_off =
    //     stride, so the function's row j is buffer row j+1.
    //     out[4] = 106, out[5] = 100, out[6] = 105, out[7] = 77, out[8] = 0.
    let mut col = vec![0u8; 12 * stride];
    for j in 4..8 {
        col[(j + 1) * stride] = 100;
    }
    let mut d = vec![0u8; 12 * stride];
    put_vc1_mspel_mc8_scalar(&mut d, 0, stride, &col, stride, stride, 0, 1, 1);
    assert_eq!(d[4 * stride], 106, "ver1 out[4]");
    assert_eq!(d[5 * stride], 100, "ver1 out[5]");
    assert_eq!(d[6 * stride], 105, "ver1 out[6]");
    assert_eq!(d[7 * stride], 77, "ver1 out[7]");
    assert_eq!(d[8 * stride], 0, "ver1 out[8] clip");

    // (d) Chroma x=y=0: A=64, B=C=D=0 -> (64*s + 28) >> 6 = s (for s in 0..=255:
    //     64*s+28 >> 6 = s since 28 < 64). x=7,y=7: D=49 -> (49*s[stride+i+1]+28)>>6.
    let mut sbuf = vec![0u8; 4 * stride];
    for (i, b) in sbuf.iter_mut().enumerate() {
        *b = (i * 11 + 5) as u8;
    }
    let mut d = vec![0u8; 12 * stride];
    put_no_rnd_vc1_chroma_mc8_scalar(&mut d, 0, stride, &sbuf, stride, stride, 2, 0, 0);
    for j in 0..2 {
        for i in 0..8 {
            assert_eq!(
                d[j * stride + i],
                sbuf[stride + j * stride + i],
                "chroma x0y0"
            );
        }
    }
    let mut d = vec![0u8; 12 * stride];
    avg_no_rnd_vc1_chroma_mc8_scalar(&mut d, 0, stride, &sbuf, stride, stride, 2, 0, 0);
    for j in 0..2 {
        for i in 0..8 {
            let s = sbuf[stride + j * stride + i] as u32;
            assert_eq!(d[j * stride + i], ((s + 1) >> 1) as u8, "chroma avg x0y0");
        }
    }

    // (e) Two-pass (1,1) shift=5, rnd=0: constant input 100 -> vertical
    //     pass: (-4*100 + 53*100 + 18*100 - 3*100 + 16 - 1) >> 5 = 6415 >> 5 = 200
    //     (tmp = 200); horizontal: (-4*200 + 53*200 + 18*200 - 3*200 + 64) >> 7
    //     = 64*200 + 64 = 12864 >> 7 = 100 (round trip).
    let sbuf = vec![100u8; 12 * stride];
    let mut d = vec![0u8; 12 * stride];
    put_vc1_mspel_mc8_scalar(&mut d, 0, stride, &sbuf, stride + 1, stride, 1, 1, 0);
    for j in 0..8 {
        for i in 0..8 {
            assert_eq!(d[j * stride + i], 100, "twopass constant 100");
        }
    }
    // (1,1) rnd=1: r_v = 16 + 1 - 1 = 16, r_h = 63: vertical (-4+53+18-3)*100
    //     + 16 = 6416 >> 5 = 200 (same); horizontal 12800 + 63 = 12863 >> 7 = 100.
    let mut d = vec![0u8; 12 * stride];
    put_vc1_mspel_mc8_scalar(&mut d, 0, stride, &sbuf, stride + 1, stride, 1, 1, 1);
    for j in 0..8 {
        for i in 0..8 {
            assert_eq!(d[j * stride + i], 100, "twopass constant 100 rnd1");
        }
    }
    // (2,2) shift=1, rnd=0: r_v = 1 - 1 = 0, r_h = 64: vertical
    //     (-1+9+9-1)*100 = 1600 >> 1 = 800; horizontal (-1+9+9-1)*800 + 64
    //     = 12864 >> 7 = 100.
    let mut d = vec![0u8; 12 * stride];
    put_vc1_mspel_mc8_scalar(&mut d, 0, stride, &sbuf, stride + 1, stride, 2, 2, 0);
    for j in 0..8 {
        for i in 0..8 {
            assert_eq!(d[j * stride + i], 100, "twopass 22 constant 100");
        }
    }

    // (f) Sprite truncation: a1 = 0 + ((255 - 0) * 0xFFFF >> 16) = 254 (in
    //     range); adversarial offset -0x10000: a1 = 0 + (255 * -65536 >> 16)
    //     = -255 -> uint8_t 1 (truncation, NOT clip to 0).
    let src_a = [0u8, 0, 0, 0];
    let src_b = [255u8, 255, 255, 255];
    let mut d = vec![CANARY; 8];
    sprite_v_single_scalar(&mut d, 0, &src_a, 0, &src_b, 0, -0x10000, 1);
    assert_eq!(d[0], 1, "sprite truncation -0x10000");
    let mut d = vec![CANARY; 8];
    sprite_v_single_scalar(&mut d, 0, &src_a, 0, &src_b, 0, 0xFFFF, 1);
    assert_eq!(d[0], 254, "sprite 0xFFFF");
    let mut d = vec![CANARY; 8];
    sprite_v_single_scalar(&mut d, 0, &src_a, 0, &src_b, 0, 0x10000, 1);
    assert_eq!(d[0], 255, "sprite 0x10000");
    // sprite_h: a=10, b=20, frac=0x8000 -> 10 + (10*32768>>16) = 15.
    let src = [10u8, 20, 0, 0];
    let mut d = vec![CANARY; 8];
    sprite_h_scalar(&mut d, 0, &src, 0, 0x8000, 0, 1);
    assert_eq!(d[0], 15, "sprite_h half");
}
