//! VP9 12-bit DSP — clean-room 1:1 Rust port of FFmpeg release/9.1
//! `libavcodec/vp9dsp_12bpp.c`.
//!
//! Upstream `vp9dsp_12bpp.c` is just
//! ```c
//! #define BIT_DEPTH 12
//! #define dctint int64_t
//! #include "vp9dsp_template.c"
//! ```
//! so this module ports every translation-unit-active kernel of
//! `vp9dsp_template.c` instantiated with `BIT_DEPTH == 12` / `dctint == i64`:
//!
//! * intra prediction: `tm_*`, `dc_128_*`, `dc_127_*`, `dc_129_*` (4/8/16/32)
//!   and `ff_vp9dsp_intrapred_init_12`;
//! * inverse transforms: the DCT/ADST/WHT 1-D kernels, the 17 `*_add`
//!   wrappers (incl. the DC-only fast path) and `vp9dsp_itxfm_init`;
//! * the scalar loop-filter kernels (4/8/16-wide, 16-wide, mix2) and
//!   `vp9dsp_loopfilter_init`;
//! * 8-tap smooth/regular/sharp motion compensation (put/avg, h/v/hv,
//!   4..64) and `ff_vp9dsp_mc_init_12`;
//! * scaled 8-tap motion compensation and `ff_vp9dsp_scaled_mc_init_12`;
//! * `ff_vp9dsp_init_12`.
//!
//! # What is *not* here (mirrors the C `#if BIT_DEPTH != 12` guards)
//!
//! The C file compiles *out* `vert/hor/dc/dc_left/dc_top`, the diagonal /
//! vertical-right / horizontal-down / vertical-left / horizontal-up
//! predictors, `copy/avg` full-pel, and the bilinear (1-D/2-D/scaled) MC
//! kernels.  At link time those slots are filled by the *10bpp* translation
//! unit (`ff_vp9dsp_intrapred_init_10` / `ff_vp9dsp_mc_init_10` /
//! `ff_vp9dsp_scaled_mc_init_10`), which is bit-depth-generic.  This module
//! therefore only installs the 12-bit-specific entries; the remaining context
//! slots stay `None` until the 10bpp module is wired in.  This is exactly what
//! the C `#if BIT_DEPTH == 12` branches do.
//!
//! # Safe-Rust mapping
//!
//! The crate is `#![forbid(unsafe_code)]`, so the pointer-heavy C is expressed
//! with bounds-checked slices:
//!
//! * `pixel = u16`, `dctcoef = i32`, `dctint = i64` (the C `BIT_DEPTH > 8`
//!   instantiation).
//! * Intra prediction: `top[0]` is the C `top[-1]` (top-left) and `top[1 + i]`
//!   is the C `top[i]`; `left[0..size]`; `dst` is the block buffer with `stride`
//!   in pixels.
//! * Loop filter / MC: the whole plane is passed plus the pixel index of the
//!   C `q0` / `src` pointer (`q0` / `src_off`); reads/writes go through
//!   `lf_ld`/`lf_st`/`mc_ld`/`mc_st`, which clamp out-of-range indices (a
//!   safety net only — for valid inputs the frame guard margin makes every
//!   access in-bounds, exactly as in the C).
//!
//! # Bit exactness
//!
//! All integer math mirrors the C: two's-complement wrapping where C wraps,
//! arithmetic shifts, the exact rounding constants (`+64 >>7` 8-tap,
//! `+8192 >>14` transforms, `+8 >>4` / `+4 >>3` loop filter), and the
//! `dctint`(i64)→`dctcoef`(i32) truncation at every 1-D transform output.
//! `av_clip_uintp2` / `av_clip_intp2` are ported verbatim.
//!
//! # Documented limits
//!
//! * Scalar C reference only (no SIMD); it is the oracle the SIMD kernels must
//!   match bit-for-bit.
//! * Only the 12bpp-defined kernels are installed (see above); the
//!   bit-depth-generic slots require the 10bpp module.
//! * The C `av_assert*` debug checks are not reproduced (no output effect).

#![allow(clippy::all, clippy::pedantic)]

// ============================================================================
// Constants (vp9.h / vp9dsp.h)
// ============================================================================

// enum TxfmMode
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const N_TXFM_SIZES: usize = 4;

// enum TxfmType
pub const DCT_DCT: usize = 0;
pub const DCT_ADST: usize = 1;
pub const ADST_DCT: usize = 2;
pub const ADST_ADST: usize = 3;
pub const N_TXFM_TYPES: usize = 4;

// enum IntraPredMode
pub const VERT_PRED: u8 = 0;
pub const HOR_PRED: u8 = 1;
pub const DC_PRED: u8 = 2;
pub const DIAG_DOWN_LEFT_PRED: u8 = 3;
pub const DIAG_DOWN_RIGHT_PRED: u8 = 4;
pub const VERT_RIGHT_PRED: u8 = 5;
pub const HOR_DOWN_PRED: u8 = 6;
pub const VERT_LEFT_PRED: u8 = 7;
pub const HOR_UP_PRED: u8 = 8;
pub const TM_VP8_PRED: u8 = 9;
pub const LEFT_DC_PRED: u8 = 10;
pub const TOP_DC_PRED: u8 = 11;
pub const DC_128_PRED: u8 = 12;
pub const DC_127_PRED: u8 = 13;
pub const DC_129_PRED: u8 = 14;
pub const N_INTRA_PRED_MODES: usize = 15;

// enum FilterMode
pub const FILTER_8TAP_SMOOTH: usize = 0;
pub const FILTER_8TAP_REGULAR: usize = 1;
pub const FILTER_8TAP_SHARP: usize = 2;
pub const FILTER_BILINEAR: usize = 3;
pub const N_FILTERS: usize = 4;

/// `pixel` for `BIT_DEPTH > 8` (uint16_t).
pub type Pixel = u16;

/// `ff_vp9_subpel_filters[3][16][8]` (libavcodec/vp9dsp.c), indexed by the C
/// `FilterMode` enum: `[FILTER_8TAP_SMOOTH=0]`, `[FILTER_8TAP_REGULAR=1]`,
/// `[FILTER_8TAP_SHARP=2]`.  (Note: `vp9recon::SUBPEL_FILTERS` uses a
/// different order; this is the C-order table the 12bpp kernels index.)
pub const SUBPEL_FILTERS: [[[i16; 8]; 16]; 3] = [
    // FILTER_8TAP_SMOOTH
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-3, -1, 32, 64, 38, 1, -3, 0],
        [-2, -2, 29, 63, 41, 2, -3, 0],
        [-2, -2, 26, 63, 43, 4, -4, 0],
        [-2, -3, 24, 62, 46, 5, -4, 0],
        [-2, -3, 21, 60, 49, 7, -4, 0],
        [-1, -4, 18, 59, 51, 9, -4, 0],
        [-1, -4, 16, 57, 53, 12, -4, -1],
        [-1, -4, 14, 55, 55, 14, -4, -1],
        [-1, -4, 12, 53, 57, 16, -4, -1],
        [0, -4, 9, 51, 59, 18, -4, -1],
        [0, -4, 7, 49, 60, 21, -3, -2],
        [0, -4, 5, 46, 62, 24, -3, -2],
        [0, -4, 4, 43, 63, 26, -2, -2],
        [0, -3, 2, 41, 63, 29, -2, -2],
        [0, -3, 1, 38, 64, 32, -1, -3],
    ],
    // FILTER_8TAP_REGULAR
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 1, -5, 126, 8, -3, 1, 0],
        [-1, 3, -10, 122, 18, -6, 2, 0],
        [-1, 4, -13, 118, 27, -9, 3, -1],
        [-1, 4, -16, 112, 37, -11, 4, -1],
        [-1, 5, -18, 105, 48, -14, 4, -1],
        [-1, 5, -19, 97, 58, -16, 5, -1],
        [-1, 6, -19, 88, 68, -18, 5, -1],
        [-1, 6, -19, 78, 78, -19, 6, -1],
        [-1, 5, -18, 68, 88, -19, 6, -1],
        [-1, 5, -16, 58, 97, -19, 5, -1],
        [-1, 4, -14, 48, 105, -18, 5, -1],
        [-1, 4, -11, 37, 112, -16, 4, -1],
        [-1, 3, -9, 27, 118, -13, 4, -1],
        [0, 2, -6, 18, 122, -10, 3, -1],
        [0, 1, -3, 8, 126, -5, 1, 0],
    ],
    // FILTER_8TAP_SHARP
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-1, 3, -7, 127, 8, -3, 1, 0],
        [-2, 5, -13, 125, 17, -6, 3, -1],
        [-3, 7, -17, 121, 27, -10, 5, -2],
        [-4, 9, -20, 115, 37, -13, 6, -2],
        [-4, 10, -23, 108, 48, -16, 8, -3],
        [-4, 10, -24, 100, 59, -19, 9, -3],
        [-4, 11, -24, 90, 70, -21, 10, -4],
        [-4, 11, -23, 80, 80, -23, 11, -4],
        [-4, 10, -21, 70, 90, -24, 11, -4],
        [-3, 9, -19, 59, 100, -24, 10, -4],
        [-3, 8, -16, 48, 108, -23, 10, -4],
        [-2, 6, -13, 37, 115, -20, 9, -4],
        [-2, 5, -10, 27, 121, -17, 7, -3],
        [-1, 3, -6, 17, 125, -13, 5, -2],
        [0, 1, -3, 8, 127, -7, 3, -1],
    ],
];

// ============================================================================
// libavutil/common.h helpers (verbatim semantics)
// ============================================================================

/// `av_clip_uintp2(a, 12)` / `av_clip_pixel` for BIT_DEPTH 12.
#[inline]
fn clip_pixel(a: i32) -> u16 {
    if a & !0xFFF != 0 {
        (((!a) >> 31) as u32 & 0xFFF) as u16
    } else {
        a as u16
    }
}

/// `av_clip_intp2(a, p)` — verbatim from libavutil/common.h.
#[inline]
fn clip_intp2(a: i32, p: u32) -> i32 {
    if ((a as u32).wrapping_add(1u32 << p) & !((2u32 << p) - 1)) != 0 {
        (a >> 31) ^ ((1i32 << p) - 1)
    } else {
        a
    }
}

/// `FFABS(a)` (wrapping negation to avoid the C INT_MIN UB).
#[inline]
fn ffabs(a: i32) -> i32 {
    if a >= 0 { a } else { a.wrapping_neg() }
}

/// `FFMIN(a, b)`.
#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a > b { b } else { a }
}

/// Bounds-checked plane read for the loop filter (safety net only).
#[inline]
fn lf_ld(dst: &[u16], idx: isize) -> u16 {
    if idx < 0 {
        return 0;
    }
    dst.get(idx as usize).copied().unwrap_or(0)
}

/// Bounds-checked plane write for the loop filter (safety net only).
#[inline]
fn lf_st(dst: &mut [u16], idx: isize, v: u16) {
    if idx >= 0 {
        if let Some(p) = dst.get_mut(idx as usize) {
            *p = v;
        }
    }
}

/// Bounds-checked plane read for MC (safety net only).
#[inline]
fn mc_ld(src: &[u16], idx: isize) -> u16 {
    if idx < 0 {
        return 0;
    }
    src.get(idx as usize).copied().unwrap_or(0)
}

/// Bounds-checked plane write for MC (safety net only).
#[inline]
fn mc_st(dst: &mut [u16], idx: isize, v: u16) {
    if idx >= 0 {
        if let Some(p) = dst.get_mut(idx as usize) {
            *p = v;
        }
    }
}

/// `FILTER_8TAP(src, x, F, stride)`: the pixel at flat index `idx` is
/// `src[x]`; reads `idx + k*ds` for k = -3..=4, weights with `f`, rounds
/// `(+64) >> 7` and clips.  `f` is a `ff_vp9_subpel_filters` phase.
#[inline]
fn filter_8tap_at(src: &[u16], idx: isize, f: &[i16; 8], ds: isize) -> u16 {
    let mut sum = 64i32;
    let mut k = -3isize;
    while k <= 4 {
        sum += i32::from(f[(k + 3) as usize]) * i32::from(mc_ld(src, idx + k * ds));
        k += 1;
    }
    clip_pixel(sum >> 7)
}

// ============================================================================
// Intra prediction (vp9dsp_template.c, BIT_DEPTH == 12 active subset)
//
// Convention: top[0] == C top[-1] (top-left), top[1 + i] == C top[i].
// ============================================================================

/// `tm_4x4_c`
pub fn tm_4x4(dst: &mut [u16], stride: usize, left: &[u16], top: &[u16]) {
    let tl = i32::from(top[0]);
    for y in 0..4 {
        let l_m_tl = i32::from(left[3 - y]) - tl;
        for x in 0..4 {
            dst[y * stride + x] = clip_pixel(i32::from(top[1 + x]) + l_m_tl);
        }
    }
}

/// `tm_8x8_c`
pub fn tm_8x8(dst: &mut [u16], stride: usize, left: &[u16], top: &[u16]) {
    let tl = i32::from(top[0]);
    for y in 0..8 {
        let l_m_tl = i32::from(left[7 - y]) - tl;
        for x in 0..8 {
            dst[y * stride + x] = clip_pixel(i32::from(top[1 + x]) + l_m_tl);
        }
    }
}

/// `tm_16x16_c`
pub fn tm_16x16(dst: &mut [u16], stride: usize, left: &[u16], top: &[u16]) {
    let tl = i32::from(top[0]);
    for y in 0..16 {
        let l_m_tl = i32::from(left[15 - y]) - tl;
        for x in 0..16 {
            dst[y * stride + x] = clip_pixel(i32::from(top[1 + x]) + l_m_tl);
        }
    }
}

/// `tm_32x32_c`
pub fn tm_32x32(dst: &mut [u16], stride: usize, left: &[u16], top: &[u16]) {
    let tl = i32::from(top[0]);
    for y in 0..32 {
        let l_m_tl = i32::from(left[31 - y]) - tl;
        for x in 0..32 {
            dst[y * stride + x] = clip_pixel(i32::from(top[1 + x]) + l_m_tl);
        }
    }
}

/// `dc_128_4x4_c` — `PIXEL_SPLAT_X4(128 << (BIT_DEPTH - 8))`.
pub fn dc_128_4x4(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 4, 128 << 4);
}
/// `dc_128_8x8_c`
pub fn dc_128_8x8(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 8, 128 << 4);
}
/// `dc_128_16x16_c`
pub fn dc_128_16x16(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 16, 128 << 4);
}
/// `dc_128_32x32_c`
pub fn dc_128_32x32(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 32, 128 << 4);
}
/// `dc_127_4x4_c` — `(128 << (BIT_DEPTH - 8)) - 1`.
pub fn dc_127_4x4(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 4, (128 << 4) - 1);
}
/// `dc_127_8x8_c`
pub fn dc_127_8x8(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 8, (128 << 4) - 1);
}
/// `dc_127_16x16_c`
pub fn dc_127_16x16(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 16, (128 << 4) - 1);
}
/// `dc_127_32x32_c`
pub fn dc_127_32x32(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 32, (128 << 4) - 1);
}
/// `dc_129_4x4_c` — `(128 << (BIT_DEPTH - 8)) + 1`.
pub fn dc_129_4x4(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 4, (128 << 4) + 1);
}
/// `dc_129_8x8_c`
pub fn dc_129_8x8(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 8, (128 << 4) + 1);
}
/// `dc_129_16x16_c`
pub fn dc_129_16x16(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 16, (128 << 4) + 1);
}
/// `dc_129_32x32_c`
pub fn dc_129_32x32(dst: &mut [u16], stride: usize, _left: &[u16], _top: &[u16]) {
    dc_fill(dst, stride, 32, (128 << 4) + 1);
}

/// Shared body of the `dc_128/127/129` splat kernels (`AV_WN4PA` writes).
#[inline]
fn dc_fill(dst: &mut [u16], stride: usize, size: usize, val: u16) {
    for y in 0..size {
        for x in 0..size {
            dst[y * stride + x] = val;
        }
    }
}

// ============================================================================
// Inverse transforms (vp9dsp_template.c itxfm section)
//
// dctint = i64, dctcoef = i32.  IN(x) = i64::from(inp[x * stride]).
// Every 1-D output is truncated to i32 exactly like the C `dctcoef` arrays.
// ============================================================================

/// `idct4_1d`
fn idct4_1d(inp: &[i32], stride: usize, out: &mut [i32], _pass: i32) {
    let in0 = i64::from(inp[0 * stride]);
    let in1 = i64::from(inp[1 * stride]);
    let in2 = i64::from(inp[2 * stride]);
    let in3 = i64::from(inp[3 * stride]);

    let t0 = ((in0 + in2) * 11585 + (1 << 13)) >> 14;
    let t1 = ((in0 - in2) * 11585 + (1 << 13)) >> 14;
    let t2 = (in1 * 6270 - in3 * 15137 + (1 << 13)) >> 14;
    let t3 = (in1 * 15137 + in3 * 6270 + (1 << 13)) >> 14;

    out[0] = (t0 + t3) as i32;
    out[1] = (t1 + t2) as i32;
    out[2] = (t1 - t2) as i32;
    out[3] = (t0 - t3) as i32;
}

/// `iadst4_1d`
fn iadst4_1d(inp: &[i32], stride: usize, out: &mut [i32], _pass: i32) {
    let in0 = i64::from(inp[0 * stride]);
    let in1 = i64::from(inp[1 * stride]);
    let in2 = i64::from(inp[2 * stride]);
    let in3 = i64::from(inp[3 * stride]);

    let t0 = 5283 * in0 + 15212 * in2 + 9929 * in3;
    let t1 = 9929 * in0 - 5283 * in2 - 15212 * in3;
    let t2 = 13377 * (in0 - in2 + in3);
    let t3 = 13377 * in1;

    out[0] = ((t0 + t3 + (1 << 13)) >> 14) as i32;
    out[1] = ((t1 + t3 + (1 << 13)) >> 14) as i32;
    out[2] = ((t2 + (1 << 13)) >> 14) as i32;
    out[3] = ((t0 + t1 - t3 + (1 << 13)) >> 14) as i32;
}

/// `idct8_1d`
fn idct8_1d(inp: &[i32], stride: usize, out: &mut [i32], _pass: i32) {
    let in0 = i64::from(inp[0 * stride]);
    let in1 = i64::from(inp[1 * stride]);
    let in2 = i64::from(inp[2 * stride]);
    let in3 = i64::from(inp[3 * stride]);
    let in4 = i64::from(inp[4 * stride]);
    let in5 = i64::from(inp[5 * stride]);
    let in6 = i64::from(inp[6 * stride]);
    let in7 = i64::from(inp[7 * stride]);

    let t0a = ((in0 + in4) * 11585 + (1 << 13)) >> 14;
    let t1a = ((in0 - in4) * 11585 + (1 << 13)) >> 14;
    let t2a = (in2 * 6270 - in6 * 15137 + (1 << 13)) >> 14;
    let t3a = (in2 * 15137 + in6 * 6270 + (1 << 13)) >> 14;
    let t4a = (in1 * 3196 - in7 * 16069 + (1 << 13)) >> 14;
    let t5a = (in5 * 13623 - in3 * 9102 + (1 << 13)) >> 14;
    let t6a = (in5 * 9102 + in3 * 13623 + (1 << 13)) >> 14;
    let t7a = (in1 * 16069 + in7 * 3196 + (1 << 13)) >> 14;

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5a = t4a - t5a;
    let t7 = t7a + t6a;
    let t6a = t7a - t6a;

    let t5 = ((t6a - t5a) * 11585 + (1 << 13)) >> 14;
    let t6 = ((t6a + t5a) * 11585 + (1 << 13)) >> 14;

    out[0] = (t0 + t7) as i32;
    out[1] = (t1 + t6) as i32;
    out[2] = (t2 + t5) as i32;
    out[3] = (t3 + t4) as i32;
    out[4] = (t3 - t4) as i32;
    out[5] = (t2 - t5) as i32;
    out[6] = (t1 - t6) as i32;
    out[7] = (t0 - t7) as i32;
}

/// `iadst8_1d`
fn iadst8_1d(inp: &[i32], stride: usize, out: &mut [i32], _pass: i32) {
    let in0 = i64::from(inp[0 * stride]);
    let in1 = i64::from(inp[1 * stride]);
    let in2 = i64::from(inp[2 * stride]);
    let in3 = i64::from(inp[3 * stride]);
    let in4 = i64::from(inp[4 * stride]);
    let in5 = i64::from(inp[5 * stride]);
    let in6 = i64::from(inp[6 * stride]);
    let in7 = i64::from(inp[7 * stride]);

    let t0a = 16305 * in7 + 1606 * in0;
    let t1a = 1606 * in7 - 16305 * in0;
    let t2a = 14449 * in5 + 7723 * in2;
    let t3a = 7723 * in5 - 14449 * in2;
    let t4a = 10394 * in3 + 12665 * in4;
    let t5a = 12665 * in3 - 10394 * in4;
    let t6a = 4756 * in1 + 15679 * in6;
    let t7a = 15679 * in1 - 4756 * in6;

    let t0 = (t0a + t4a + (1 << 13)) >> 14;
    let t1 = (t1a + t5a + (1 << 13)) >> 14;
    let t2 = (t2a + t6a + (1 << 13)) >> 14;
    let t3 = (t3a + t7a + (1 << 13)) >> 14;
    let t4 = (t0a - t4a + (1 << 13)) >> 14;
    let t5 = (t1a - t5a + (1 << 13)) >> 14;
    let t6 = (t2a - t6a + (1 << 13)) >> 14;
    let t7 = (t3a - t7a + (1 << 13)) >> 14;

    // The C `15137U * t4` etc. are signed i64 multiplies: the u32 operand
    // converts to i64 because the other operand is dctint (int64_t).
    let t4a = 15137 * t4 + 6270 * t5;
    let t5a = 6270 * t4 - 15137 * t5;
    let t6a = 15137 * t7 - 6270 * t6;
    let t7a = 6270 * t7 + 15137 * t6;

    out[0] = (t0 + t2) as i32;
    out[7] = (-(t1 + t3)) as i32;
    let t2 = t0 - t2;
    let t3 = t1 - t3;

    out[1] = (-(((1i64 << 13) + t4a + t6a) >> 14)) as i32;
    out[6] = (((1i64 << 13) + t5a + t7a) >> 14) as i32;
    let t6 = (((1i64 << 13) + t4a - t6a) >> 14) as i64;
    let t7 = (((1i64 << 13) + t5a - t7a) >> 14) as i64;

    out[3] = (-((((t2 + t3) * 11585 + (1 << 13)) >> 14))) as i32;
    out[4] = ((((t2 - t3) * 11585 + (1 << 13)) >> 14)) as i32;
    out[2] = ((((t6 + t7) * 11585 + (1 << 13)) >> 14)) as i32;
    out[5] = (-((((t6 - t7) * 11585 + (1 << 13)) >> 14))) as i32;
}

/// `idct16_1d`
fn idct16_1d(inp: &[i32], stride: usize, out: &mut [i32], _pass: i32) {
    let mut inp_i = [0i64; 16];
    for i in 0..16 {
        inp_i[i] = i64::from(inp[i * stride]);
    }
    let in0 = inp_i[0];
    let in1 = inp_i[1];
    let in2 = inp_i[2];
    let in3 = inp_i[3];
    let in4 = inp_i[4];
    let in5 = inp_i[5];
    let in6 = inp_i[6];
    let in7 = inp_i[7];
    let in8 = inp_i[8];
    let in9 = inp_i[9];
    let in10 = inp_i[10];
    let in11 = inp_i[11];
    let in12 = inp_i[12];
    let in13 = inp_i[13];
    let in14 = inp_i[14];
    let in15 = inp_i[15];

    let t0a = ((in0 + in8) * 11585 + (1 << 13)) >> 14;
    let t1a = ((in0 - in8) * 11585 + (1 << 13)) >> 14;
    let t2a = (in4 * 6270 - in12 * 15137 + (1 << 13)) >> 14;
    let t3a = (in4 * 15137 + in12 * 6270 + (1 << 13)) >> 14;
    let t4a = (in2 * 3196 - in14 * 16069 + (1 << 13)) >> 14;
    let t7a = (in2 * 16069 + in14 * 3196 + (1 << 13)) >> 14;
    let t5a = (in10 * 13623 - in6 * 9102 + (1 << 13)) >> 14;
    let t6a = (in10 * 9102 + in6 * 13623 + (1 << 13)) >> 14;
    let t8a = (in1 * 1606 - in15 * 16305 + (1 << 13)) >> 14;
    let t15a = (in1 * 16305 + in15 * 1606 + (1 << 13)) >> 14;
    let t9a = (in9 * 12665 - in7 * 10394 + (1 << 13)) >> 14;
    let t14a = (in9 * 10394 + in7 * 12665 + (1 << 13)) >> 14;
    let t10a = (in5 * 7723 - in11 * 14449 + (1 << 13)) >> 14;
    let t13a = (in5 * 14449 + in11 * 7723 + (1 << 13)) >> 14;
    let t11a = (in13 * 15679 - in3 * 4756 + (1 << 13)) >> 14;
    let t12a = (in13 * 4756 + in3 * 15679 + (1 << 13)) >> 14;

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5 = t4a - t5a;
    let t6 = t7a - t6a;
    let t7 = t7a + t6a;
    let t8 = t8a + t9a;
    let t9 = t8a - t9a;
    let t10 = t11a - t10a;
    let t11 = t11a + t10a;
    let t12 = t12a + t13a;
    let t13 = t12a - t13a;
    let t14 = t15a - t14a;
    let t15 = t15a + t14a;

    let t5a = ((t6 - t5) * 11585 + (1 << 13)) >> 14;
    let t6a = ((t6 + t5) * 11585 + (1 << 13)) >> 14;
    let t9a = (t14 * 6270 - t9 * 15137 + (1 << 13)) >> 14;
    let t14a = (t14 * 15137 + t9 * 6270 + (1 << 13)) >> 14;
    let t10a = (-(t13 * 15137 + t10 * 6270) + (1 << 13)) >> 14;
    let t13a = (t13 * 6270 - t10 * 15137 + (1 << 13)) >> 14;

    let t0a = t0 + t7;
    let t1a = t1 + t6a;
    let t2a = t2 + t5a;
    let t3a = t3 + t4;
    let t4 = t3 - t4;
    let t5 = t2 - t5a;
    let t6 = t1 - t6a;
    let t7 = t0 - t7;
    let t8a = t8 + t11;
    let t9 = t9a + t10a;
    let t10 = t9a - t10a;
    let t11a = t8 - t11;
    let t12a = t15 - t12;
    let t13 = t14a - t13a;
    let t14 = t14a + t13a;
    let t15a = t15 + t12;

    let t10a = ((t13 - t10) * 11585 + (1 << 13)) >> 14;
    let t13a = ((t13 + t10) * 11585 + (1 << 13)) >> 14;
    let t11 = ((t12a - t11a) * 11585 + (1 << 13)) >> 14;
    let t12 = ((t12a + t11a) * 11585 + (1 << 13)) >> 14;

    out[0] = (t0a + t15a) as i32;
    out[1] = (t1a + t14) as i32;
    out[2] = (t2a + t13a) as i32;
    out[3] = (t3a + t12) as i32;
    out[4] = (t4 + t11) as i32;
    out[5] = (t5 + t10a) as i32;
    out[6] = (t6 + t9) as i32;
    out[7] = (t7 + t8a) as i32;
    out[8] = (t7 - t8a) as i32;
    out[9] = (t6 - t9) as i32;
    out[10] = (t5 - t10a) as i32;
    out[11] = (t4 - t11) as i32;
    out[12] = (t3a - t12) as i32;
    out[13] = (t2a - t13a) as i32;
    out[14] = (t1a - t14) as i32;
    out[15] = (t0a - t15a) as i32;
}

/// `iadst16_1d`
fn iadst16_1d(inp: &[i32], stride: usize, out: &mut [i32], _pass: i32) {
    let mut inp_i = [0i64; 16];
    for i in 0..16 {
        inp_i[i] = i64::from(inp[i * stride]);
    }
    let in0 = inp_i[0];
    let in1 = inp_i[1];
    let in2 = inp_i[2];
    let in3 = inp_i[3];
    let in4 = inp_i[4];
    let in5 = inp_i[5];
    let in6 = inp_i[6];
    let in7 = inp_i[7];
    let in8 = inp_i[8];
    let in9 = inp_i[9];
    let in10 = inp_i[10];
    let in11 = inp_i[11];
    let in12 = inp_i[12];
    let in13 = inp_i[13];
    let in14 = inp_i[14];
    let in15 = inp_i[15];

    let t0 = in15 * 16364 + in0 * 804;
    let t1 = in15 * 804 - in0 * 16364;
    let t2 = in13 * 15893 + in2 * 3981;
    let t3 = in13 * 3981 - in2 * 15893;
    let t4 = in11 * 14811 + in4 * 7005;
    let t5 = in11 * 7005 - in4 * 14811;
    let t6 = in9 * 13160 + in6 * 9760;
    let t7 = in9 * 9760 - in6 * 13160;
    let t8 = in7 * 11003 + in8 * 12140;
    let t9 = in7 * 12140 - in8 * 11003;
    let t10 = in5 * 8423 + in10 * 14053;
    let t11 = in5 * 14053 - in10 * 8423;
    let t12 = in3 * 5520 + in12 * 15426;
    let t13 = in3 * 15426 - in12 * 5520;
    let t14 = in1 * 2404 + in14 * 16207;
    let t15 = in1 * 16207 - in14 * 2404;

    let t0a = ((1i64 << 13) + t0 + t8) >> 14;
    let t1a = ((1i64 << 13) + t1 + t9) >> 14;
    let t2a = ((1i64 << 13) + t2 + t10) >> 14;
    let t3a = ((1i64 << 13) + t3 + t11) >> 14;
    let t4a = ((1i64 << 13) + t4 + t12) >> 14;
    let t5a = ((1i64 << 13) + t5 + t13) >> 14;
    let t6a = ((1i64 << 13) + t6 + t14) >> 14;
    let t7a = ((1i64 << 13) + t7 + t15) >> 14;
    let t8a = ((1i64 << 13) + t0 - t8) >> 14;
    let t9a = ((1i64 << 13) + t1 - t9) >> 14;
    let t10a = ((1i64 << 13) + t2 - t10) >> 14;
    let t11a = ((1i64 << 13) + t3 - t11) >> 14;
    let t12a = ((1i64 << 13) + t4 - t12) >> 14;
    let t13a = ((1i64 << 13) + t5 - t13) >> 14;
    let t14a = ((1i64 << 13) + t6 - t14) >> 14;
    let t15a = ((1i64 << 13) + t7 - t15) >> 14;

    let t8 = t8a * 16069 + t9a * 3196;
    let t9 = t8a * 3196 - t9a * 16069;
    let t10 = t10a * 9102 + t11a * 13623;
    let t11 = t10a * 13623 - t11a * 9102;
    let t12 = t13a * 16069 - t12a * 3196;
    let t13 = t13a * 3196 + t12a * 16069;
    let t14 = t15a * 9102 - t14a * 13623;
    let t15 = t15a * 13623 + t14a * 9102;

    let t0 = t0a + t4a;
    let t1 = t1a + t5a;
    let t2 = t2a + t6a;
    let t3 = t3a + t7a;
    let t4 = t0a - t4a;
    let t5 = t1a - t5a;
    let t6 = t2a - t6a;
    let t7 = t3a - t7a;
    let t8a = ((1i64 << 13) + t8 + t12) >> 14;
    let t9a = ((1i64 << 13) + t9 + t13) >> 14;
    let t10a = ((1i64 << 13) + t10 + t14) >> 14;
    let t11a = ((1i64 << 13) + t11 + t15) >> 14;
    let t12a = ((1i64 << 13) + t8 - t12) >> 14;
    let t13a = ((1i64 << 13) + t9 - t13) >> 14;
    let t14a = ((1i64 << 13) + t10 - t14) >> 14;
    let t15a = ((1i64 << 13) + t11 - t15) >> 14;

    let t4a = t4 * 15137 + t5 * 6270;
    let t5a = t4 * 6270 - t5 * 15137;
    let t6a = t7 * 15137 - t6 * 6270;
    let t7a = t7 * 6270 + t6 * 15137;
    let t12 = t12a * 15137 + t13a * 6270;
    let t13 = t12a * 6270 - t13a * 15137;
    let t14 = t15a * 15137 - t14a * 6270;
    let t15 = t15a * 6270 + t14a * 15137;

    out[0] = (t0 + t2) as i32;
    out[15] = (-(t1 + t3)) as i32;
    let t2a = t0 - t2;
    let t3a = t1 - t3;
    out[3] = (-(((1i64 << 13) + t4a + t6a) >> 14)) as i32;
    out[12] = (((1i64 << 13) + t5a + t7a) >> 14) as i32;
    let t6 = (((1i64 << 13) + t4a - t6a) >> 14) as i64;
    let t7 = (((1i64 << 13) + t5a - t7a) >> 14) as i64;
    out[1] = (-(t8a + t10a)) as i32;
    out[14] = (t9a + t11a) as i32;
    let t10 = t8a - t10a;
    let t11 = t9a - t11a;
    out[2] = (((1i64 << 13) + t12 + t14) >> 14) as i32;
    out[13] = (-(((1i64 << 13) + t13 + t15) >> 14)) as i32;
    let t14a = (((1i64 << 13) + t12 - t14) >> 14) as i64;
    let t15a = (((1i64 << 13) + t13 - t15) >> 14) as i64;

    out[7] = ((-(t2a + t3a) * 11585 + (1 << 13)) >> 14) as i32;
    out[8] = (((t2a - t3a) * 11585 + (1 << 13)) >> 14) as i32;
    out[4] = (((t7 + t6) * 11585 + (1 << 13)) >> 14) as i32;
    out[11] = (((t7 - t6) * 11585 + (1 << 13)) >> 14) as i32;
    out[6] = (((t11 + t10) * 11585 + (1 << 13)) >> 14) as i32;
    out[9] = (((t11 - t10) * 11585 + (1 << 13)) >> 14) as i32;
    out[5] = ((-(t14a + t15a) * 11585 + (1 << 13)) >> 14) as i32;
    out[10] = (((t14a - t15a) * 11585 + (1 << 13)) >> 14) as i32;
}

/// `idct32_1d`
fn idct32_1d(inp: &[i32], stride: usize, out: &mut [i32], _pass: i32) {
    let mut inp_i = [0i64; 32];
    for i in 0..32 {
        inp_i[i] = i64::from(inp[i * stride]);
    }

    let t0a = ((inp_i[0] + inp_i[16]) * 11585 + (1 << 13)) >> 14;
    let t1a = ((inp_i[0] - inp_i[16]) * 11585 + (1 << 13)) >> 14;
    let t2a = (inp_i[8] * 6270 - inp_i[24] * 15137 + (1 << 13)) >> 14;
    let t3a = (inp_i[8] * 15137 + inp_i[24] * 6270 + (1 << 13)) >> 14;
    let t4a = (inp_i[4] * 3196 - inp_i[28] * 16069 + (1 << 13)) >> 14;
    let t7a = (inp_i[4] * 16069 + inp_i[28] * 3196 + (1 << 13)) >> 14;
    let t5a = (inp_i[20] * 13623 - inp_i[12] * 9102 + (1 << 13)) >> 14;
    let t6a = (inp_i[20] * 9102 + inp_i[12] * 13623 + (1 << 13)) >> 14;
    let t8a = (inp_i[2] * 1606 - inp_i[30] * 16305 + (1 << 13)) >> 14;
    let t15a = (inp_i[2] * 16305 + inp_i[30] * 1606 + (1 << 13)) >> 14;
    let t9a = (inp_i[18] * 12665 - inp_i[14] * 10394 + (1 << 13)) >> 14;
    let t14a = (inp_i[18] * 10394 + inp_i[14] * 12665 + (1 << 13)) >> 14;
    let t10a = (inp_i[10] * 7723 - inp_i[22] * 14449 + (1 << 13)) >> 14;
    let t13a = (inp_i[10] * 14449 + inp_i[22] * 7723 + (1 << 13)) >> 14;
    let t11a = (inp_i[26] * 15679 - inp_i[6] * 4756 + (1 << 13)) >> 14;
    let t12a = (inp_i[26] * 4756 + inp_i[6] * 15679 + (1 << 13)) >> 14;
    let t16a = (inp_i[1] * 804 - inp_i[31] * 16364 + (1 << 13)) >> 14;
    let t31a = (inp_i[1] * 16364 + inp_i[31] * 804 + (1 << 13)) >> 14;
    let t17a = (inp_i[17] * 12140 - inp_i[15] * 11003 + (1 << 13)) >> 14;
    let t30a = (inp_i[17] * 11003 + inp_i[15] * 12140 + (1 << 13)) >> 14;
    let t18a = (inp_i[9] * 7005 - inp_i[23] * 14811 + (1 << 13)) >> 14;
    let t29a = (inp_i[9] * 14811 + inp_i[23] * 7005 + (1 << 13)) >> 14;
    let t19a = (inp_i[25] * 15426 - inp_i[7] * 5520 + (1 << 13)) >> 14;
    let t28a = (inp_i[25] * 5520 + inp_i[7] * 15426 + (1 << 13)) >> 14;
    let t20a = (inp_i[5] * 3981 - inp_i[27] * 15893 + (1 << 13)) >> 14;
    let t27a = (inp_i[5] * 15893 + inp_i[27] * 3981 + (1 << 13)) >> 14;
    let t21a = (inp_i[21] * 14053 - inp_i[11] * 8423 + (1 << 13)) >> 14;
    let t26a = (inp_i[21] * 8423 + inp_i[11] * 14053 + (1 << 13)) >> 14;
    let t22a = (inp_i[13] * 9760 - inp_i[19] * 13160 + (1 << 13)) >> 14;
    let t25a = (inp_i[13] * 13160 + inp_i[19] * 9760 + (1 << 13)) >> 14;
    let t23a = (inp_i[29] * 16207 - inp_i[3] * 2404 + (1 << 13)) >> 14;
    let t24a = (inp_i[29] * 2404 + inp_i[3] * 16207 + (1 << 13)) >> 14;

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5 = t4a - t5a;
    let t6 = t7a - t6a;
    let t7 = t7a + t6a;
    let t8 = t8a + t9a;
    let t9 = t8a - t9a;
    let t10 = t11a - t10a;
    let t11 = t11a + t10a;
    let t12 = t12a + t13a;
    let t13 = t12a - t13a;
    let t14 = t15a - t14a;
    let t15 = t15a + t14a;
    let t16 = t16a + t17a;
    let t17 = t16a - t17a;
    let t18 = t19a - t18a;
    let t19 = t19a + t18a;
    let t20 = t20a + t21a;
    let t21 = t20a - t21a;
    let t22 = t23a - t22a;
    let t23 = t23a + t22a;
    let t24 = t24a + t25a;
    let t25 = t24a - t25a;
    let t26 = t27a - t26a;
    let t27 = t27a + t26a;
    let t28 = t28a + t29a;
    let t29 = t28a - t29a;
    let t30 = t31a - t30a;
    let t31 = t31a + t30a;

    let t5a = ((t6 - t5) * 11585 + (1 << 13)) >> 14;
    let t6a = ((t6 + t5) * 11585 + (1 << 13)) >> 14;
    let t9a = (t14 * 6270 - t9 * 15137 + (1 << 13)) >> 14;
    let t14a = (t14 * 15137 + t9 * 6270 + (1 << 13)) >> 14;
    let t10a = (-(t13 * 15137 + t10 * 6270) + (1 << 13)) >> 14;
    let t13a = (t13 * 6270 - t10 * 15137 + (1 << 13)) >> 14;
    let t17a = (t30 * 3196 - t17 * 16069 + (1 << 13)) >> 14;
    let t30a = (t30 * 16069 + t17 * 3196 + (1 << 13)) >> 14;
    let t18a = (-(t29 * 16069 + t18 * 3196) + (1 << 13)) >> 14;
    let t29a = (t29 * 3196 - t18 * 16069 + (1 << 13)) >> 14;
    let t21a = (t26 * 13623 - t21 * 9102 + (1 << 13)) >> 14;
    let t26a = (t26 * 9102 + t21 * 13623 + (1 << 13)) >> 14;
    let t22a = (-(t25 * 9102 + t22 * 13623) + (1 << 13)) >> 14;
    let t25a = (t25 * 13623 - t22 * 9102 + (1 << 13)) >> 14;

    let t0a = t0 + t7;
    let t1a = t1 + t6a;
    let t2a = t2 + t5a;
    let t3a = t3 + t4;
    let t4a = t3 - t4;
    let t5 = t2 - t5a;
    let t6 = t1 - t6a;
    let t7a = t0 - t7;
    let t8a = t8 + t11;
    let t9 = t9a + t10a;
    let t10 = t9a - t10a;
    let t11a = t8 - t11;
    let t12a = t15 - t12;
    let t13 = t14a - t13a;
    let t14 = t14a + t13a;
    let t15a = t15 + t12;
    let t16a = t16 + t19;
    let t17 = t17a + t18a;
    let t18 = t17a - t18a;
    let t19a = t16 - t19;
    let t20a = t23 - t20;
    let t21 = t22a - t21a;
    let t22 = t22a + t21a;
    let t23a = t23 + t20;
    let t24a = t24 + t27;
    let t25 = t25a + t26a;
    let t26 = t25a - t26a;
    let t27a = t24 - t27;
    let t28a = t31 - t28;
    let t29 = t30a - t29a;
    let t30 = t30a + t29a;
    let t31a = t31 + t28;

    let t10a = ((t13 - t10) * 11585 + (1 << 13)) >> 14;
    let t13a = ((t13 + t10) * 11585 + (1 << 13)) >> 14;
    let t11 = ((t12a - t11a) * 11585 + (1 << 13)) >> 14;
    let t12 = ((t12a + t11a) * 11585 + (1 << 13)) >> 14;
    let t18a = (t29 * 6270 - t18 * 15137 + (1 << 13)) >> 14;
    let t29a = (t29 * 15137 + t18 * 6270 + (1 << 13)) >> 14;
    let t19 = (t28a * 6270 - t19a * 15137 + (1 << 13)) >> 14;
    let t28 = (t28a * 15137 + t19a * 6270 + (1 << 13)) >> 14;
    let t20 = (-(t27a * 15137 + t20a * 6270) + (1 << 13)) >> 14;
    let t27 = (t27a * 6270 - t20a * 15137 + (1 << 13)) >> 14;
    let t21a = (-(t26 * 15137 + t21 * 6270) + (1 << 13)) >> 14;
    let t26a = (t26 * 6270 - t21 * 15137 + (1 << 13)) >> 14;

    let t0 = t0a + t15a;
    let t1 = t1a + t14;
    let t2 = t2a + t13a;
    let t3 = t3a + t12;
    let t4 = t4a + t11;
    let t5a = t5 + t10a;
    let t6a = t6 + t9;
    let t7 = t7a + t8a;
    let t8 = t7a - t8a;
    let t9a = t6 - t9;
    let t10 = t5 - t10a;
    let t11a = t4a - t11;
    let t12a = t3a - t12;
    let t13 = t2a - t13a;
    let t14a = t1a - t14;
    let t15 = t0a - t15a;
    let t16 = t16a + t23a;
    let t17a = t17 + t22;
    let t18 = t18a + t21a;
    let t19a = t19 + t20;
    let t20a = t19 - t20;
    let t21 = t18a - t21a;
    let t22a = t17 - t22;
    let t23 = t16a - t23a;
    let t24 = t31a - t24a;
    let t25a = t30 - t25;
    let t26 = t29a - t26a;
    let t27a = t28 - t27;
    let t28a = t28 + t27;
    let t29 = t29a + t26a;
    let t30a = t30 + t25;
    let t31 = t31a + t24a;

    let t20 = ((t27a - t20a) * 11585 + (1 << 13)) >> 14;
    let t27 = ((t27a + t20a) * 11585 + (1 << 13)) >> 14;
    let t21a = ((t26 - t21) * 11585 + (1 << 13)) >> 14;
    let t26a = ((t26 + t21) * 11585 + (1 << 13)) >> 14;
    let t22 = ((t25a - t22a) * 11585 + (1 << 13)) >> 14;
    let t25 = ((t25a + t22a) * 11585 + (1 << 13)) >> 14;
    let t23a = ((t24 - t23) * 11585 + (1 << 13)) >> 14;
    let t24a = ((t24 + t23) * 11585 + (1 << 13)) >> 14;

    out[0] = (t0 + t31) as i32;
    out[1] = (t1 + t30a) as i32;
    out[2] = (t2 + t29) as i32;
    out[3] = (t3 + t28a) as i32;
    out[4] = (t4 + t27) as i32;
    out[5] = (t5a + t26a) as i32;
    out[6] = (t6a + t25) as i32;
    out[7] = (t7 + t24a) as i32;
    out[8] = (t8 + t23a) as i32;
    out[9] = (t9a + t22) as i32;
    out[10] = (t10 + t21a) as i32;
    out[11] = (t11a + t20) as i32;
    out[12] = (t12a + t19a) as i32;
    out[13] = (t13 + t18) as i32;
    out[14] = (t14a + t17a) as i32;
    out[15] = (t15 + t16) as i32;
    out[16] = (t15 - t16) as i32;
    out[17] = (t14a - t17a) as i32;
    out[18] = (t13 - t18) as i32;
    out[19] = (t12a - t19a) as i32;
    out[20] = (t11a - t20) as i32;
    out[21] = (t10 - t21a) as i32;
    out[22] = (t9a - t22) as i32;
    out[23] = (t8 - t23a) as i32;
    out[24] = (t7 - t24a) as i32;
    out[25] = (t6a - t25) as i32;
    out[26] = (t5a - t26a) as i32;
    out[27] = (t4 - t27) as i32;
    out[28] = (t3 - t28a) as i32;
    out[29] = (t2 - t29) as i32;
    out[30] = (t1 - t30a) as i32;
    out[31] = (t0 - t31) as i32;
}

/// `iwht4_1d` (lossless).  The temporaries are C `int` (i32), not dctint.
fn iwht4_1d(inp: &[i32], stride: usize, out: &mut [i32], pass: i32) {
    let (mut t0, mut t1, mut t2, mut t3): (i32, i32, i32, i32);
    if pass == 0 {
        t0 = ((i64::from(inp[0 * stride])) >> 2) as i32;
        t1 = ((i64::from(inp[3 * stride])) >> 2) as i32;
        t2 = ((i64::from(inp[1 * stride])) >> 2) as i32;
        t3 = ((i64::from(inp[2 * stride])) >> 2) as i32;
    } else {
        t0 = inp[0 * stride];
        t1 = inp[3 * stride];
        t2 = inp[1 * stride];
        t3 = inp[2 * stride];
    }

    t0 = t0.wrapping_add(t2);
    t3 = t3.wrapping_sub(t1);
    let t4 = (t0.wrapping_sub(t3)) >> 1;
    t1 = t4.wrapping_sub(t1);
    t2 = t4.wrapping_sub(t2);
    t0 = t0.wrapping_sub(t1);
    t3 = t3.wrapping_add(t2);

    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

/// `itxfm_wrapper()` core.  `ta` is the first-pass (type_a) 1-D kernel,
/// `tb` the second-pass (type_b) one.  `BITS` is the C `bits` macro arg
/// (0 for the lossless WHT), `HAS_DCONLY` the C `has_dconly`.
#[allow(clippy::too_many_arguments)]
fn itxfm_add_core<const SZ: usize, const BITS: u32, const HAS_DCONLY: bool>(
    dst: &mut [u16],
    stride: usize,
    block: &mut [i32],
    eob: usize,
    ta: fn(&[i32], usize, &mut [i32], i32),
    tb: fn(&[i32], usize, &mut [i32], i32),
) {
    // C: `dctcoef tmp[sz * sz]`.  Const generics cannot express `SZ * SZ` in
    // an array length, so use the maximum (32x32) and index by `SZ`.
    let mut tmp = [0i32; 32 * 32];
    let mut out = [0i32; SZ];

    if HAS_DCONLY && eob == 1 {
        // const int t = ((((dctint) block[0] * 11585 + (1 << 13)) >> 14)
        //                 * 11585 + (1 << 13)) >> 14;
        let t: i32 = ((((i64::from(block[0]) * 11585 + (1 << 13)) >> 14) * 11585 + (1 << 13)) >> 14) as i32;
        block[0] = 0;
        for i in 0..SZ {
            for j in 0..SZ {
                let add = if BITS != 0 {
                    (t.wrapping_add(1 << (BITS - 1))) >> BITS
                } else {
                    t
                };
                dst[i + j * stride] = clip_pixel(i32::from(dst[i + j * stride]) + add);
            }
        }
        return;
    }

    for i in 0..SZ {
        ta(&block[i..], SZ, &mut tmp[i * SZ..], 0);
    }
    block.fill(0);
    for i in 0..SZ {
        tb(&tmp[i..], SZ, &mut out, 1);
        for j in 0..SZ {
            let add = if BITS != 0 {
                (out[j].wrapping_add(1 << (BITS - 1))) >> BITS
            } else {
                out[j]
            };
            dst[i + j * stride] = clip_pixel(i32::from(dst[i + j * stride]) + add);
        }
    }
}

macro_rules! itxfm_wrap {
    ($name:ident, $sz:expr, $bits:expr, $dconly:expr, $ta:path, $tb:path) => {
        /// `*_add_c` itxfm wrapper.
        pub fn $name(dst: &mut [u16], stride: usize, block: &mut [i32], eob: usize) {
            itxfm_add_core::<$sz, $bits, $dconly>(dst, stride, block, eob, $ta, $tb);
        }
    };
}

itxfm_wrap!(idct_idct_4x4_add, 4, 4, true, idct4_1d, idct4_1d);
itxfm_wrap!(iadst_idct_4x4_add, 4, 4, false, iadst4_1d, idct4_1d);
itxfm_wrap!(idct_iadst_4x4_add, 4, 4, false, idct4_1d, iadst4_1d);
itxfm_wrap!(iadst_iadst_4x4_add, 4, 4, false, iadst4_1d, iadst4_1d);
itxfm_wrap!(idct_idct_8x8_add, 8, 5, true, idct8_1d, idct8_1d);
itxfm_wrap!(iadst_idct_8x8_add, 8, 5, false, iadst8_1d, idct8_1d);
itxfm_wrap!(idct_iadst_8x8_add, 8, 5, false, idct8_1d, iadst8_1d);
itxfm_wrap!(iadst_iadst_8x8_add, 8, 5, false, iadst8_1d, iadst8_1d);
itxfm_wrap!(idct_idct_16x16_add, 16, 6, true, idct16_1d, idct16_1d);
itxfm_wrap!(iadst_idct_16x16_add, 16, 6, false, iadst16_1d, idct16_1d);
itxfm_wrap!(idct_iadst_16x16_add, 16, 6, false, idct16_1d, iadst16_1d);
itxfm_wrap!(iadst_iadst_16x16_add, 16, 6, false, iadst16_1d, iadst16_1d);
itxfm_wrap!(idct_idct_32x32_add, 32, 6, true, idct32_1d, idct32_1d);
itxfm_wrap!(iwht_iwht_4x4_add, 4, 0, false, iwht4_1d, iwht4_1d);

/// `vp9dsp_itxfm_init` (the 12bpp instantiation; identical for all bpp).
pub fn vp9dsp_itxfm_init(dsp: &mut Vp9DspContext) {
    dsp.itxfm_add[TX_4X4][DCT_DCT] = Some(idct_idct_4x4_add);
    dsp.itxfm_add[TX_4X4][DCT_ADST] = Some(iadst_idct_4x4_add);
    dsp.itxfm_add[TX_4X4][ADST_DCT] = Some(idct_iadst_4x4_add);
    dsp.itxfm_add[TX_4X4][ADST_ADST] = Some(iadst_iadst_4x4_add);
    dsp.itxfm_add[TX_8X8][DCT_DCT] = Some(idct_idct_8x8_add);
    dsp.itxfm_add[TX_8X8][DCT_ADST] = Some(iadst_idct_8x8_add);
    dsp.itxfm_add[TX_8X8][ADST_DCT] = Some(idct_iadst_8x8_add);
    dsp.itxfm_add[TX_8X8][ADST_ADST] = Some(iadst_iadst_8x8_add);
    dsp.itxfm_add[TX_16X16][DCT_DCT] = Some(idct_idct_16x16_add);
    dsp.itxfm_add[TX_16X16][DCT_ADST] = Some(iadst_idct_16x16_add);
    dsp.itxfm_add[TX_16X16][ADST_DCT] = Some(idct_iadst_16x16_add);
    dsp.itxfm_add[TX_16X16][ADST_ADST] = Some(iadst_iadst_16x16_add);
    // init_idct(TX_32X32, idct_idct_32x32): all four txtp map to the same fn.
    dsp.itxfm_add[TX_32X32][DCT_DCT] = Some(idct_idct_32x32_add);
    dsp.itxfm_add[TX_32X32][DCT_ADST] = Some(idct_idct_32x32_add);
    dsp.itxfm_add[TX_32X32][ADST_DCT] = Some(idct_idct_32x32_add);
    dsp.itxfm_add[TX_32X32][ADST_ADST] = Some(idct_idct_32x32_add);
    // init_idct(4 /* lossless */, iwht_iwht_4x4).
    dsp.itxfm_add[4][DCT_DCT] = Some(iwht_iwht_4x4_add);
    dsp.itxfm_add[4][DCT_ADST] = Some(iwht_iwht_4x4_add);
    dsp.itxfm_add[4][ADST_DCT] = Some(iwht_iwht_4x4_add);
    dsp.itxfm_add[4][ADST_ADST] = Some(iwht_iwht_4x4_add);
}

// ============================================================================
// Loop filter (vp9dsp_template.c loop_filter section)
//
// Convention: `dst` is the whole plane, `q0` the pixel index of the C `dst`
// pointer (the first q0 pixel), `stride` in pixels.  The C `stridea`/`strideb`
// are expressed in pixels here.
// ============================================================================

/// `loop_filter()` core (`BIT_DEPTH == 12`).
#[allow(clippy::too_many_arguments)]
fn loop_filter_core(
    dst: &mut [u16],
    q0: isize,
    stride: isize,
    e: i32,
    i: i32,
    h: i32,
    stridea: isize,
    strideb: isize,
    wd: usize,
) {
    let f = 1i32 << 4; // 1 << (BIT_DEPTH - 8)
    let e = e << 4;
    let i = i << 4;
    let h = h << 4;

    for row in 0..8 {
        let base = q0 + row as isize * stridea;
        let p3 = i32::from(lf_ld(dst, base + strideb * -4));
        let p2 = i32::from(lf_ld(dst, base + strideb * -3));
        let p1 = i32::from(lf_ld(dst, base + strideb * -2));
        let p0 = i32::from(lf_ld(dst, base + strideb * -1));
        let q0v = i32::from(lf_ld(dst, base + strideb * 0));
        let q1 = i32::from(lf_ld(dst, base + strideb * 1));
        let q2 = i32::from(lf_ld(dst, base + strideb * 2));
        let q3 = i32::from(lf_ld(dst, base + strideb * 3));
        let mut p7 = 0;
        let mut p6 = 0;
        let mut p5 = 0;
        let mut p4 = 0;
        let mut q4 = 0;
        let mut q5 = 0;
        let mut q6 = 0;
        let mut q7 = 0;

        let fm = ffabs(p3 - p2) <= i
            && ffabs(p2 - p1) <= i
            && ffabs(p1 - p0) <= i
            && ffabs(q1 - q0v) <= i
            && ffabs(q2 - q1) <= i
            && ffabs(q3 - q2) <= i
            && ffabs(p0 - q0v) * 2 + (ffabs(p1 - q1) >> 1) <= e;
        let flat8out;
        let flat8in;

        if !fm {
            continue;
        }

        if wd >= 16 {
            p7 = i32::from(lf_ld(dst, base + strideb * -8));
            p6 = i32::from(lf_ld(dst, base + strideb * -7));
            p5 = i32::from(lf_ld(dst, base + strideb * -6));
            p4 = i32::from(lf_ld(dst, base + strideb * -5));
            q4 = i32::from(lf_ld(dst, base + strideb * 4));
            q5 = i32::from(lf_ld(dst, base + strideb * 5));
            q6 = i32::from(lf_ld(dst, base + strideb * 6));
            q7 = i32::from(lf_ld(dst, base + strideb * 7));

            flat8out = ffabs(p7 - p0) <= f
                && ffabs(p6 - p0) <= f
                && ffabs(p5 - p0) <= f
                && ffabs(p4 - p0) <= f
                && ffabs(q4 - q0v) <= f
                && ffabs(q5 - q0v) <= f
                && ffabs(q6 - q0v) <= f
                && ffabs(q7 - q0v) <= f;
        } else {
            flat8out = false;
        }

        if wd >= 8 {
            flat8in = ffabs(p3 - p0) <= f
                && ffabs(p2 - p0) <= f
                && ffabs(p1 - p0) <= f
                && ffabs(q1 - q0v) <= f
                && ffabs(q2 - q0v) <= f
                && ffabs(q3 - q0v) <= f;
        } else {
            flat8in = false;
        }

        if wd >= 16 && flat8out && flat8in {
            lf_st(dst, base + strideb * -7, ((p7 + p7 + p7 + p7 + p7 + p7 + p7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0v + 8) >> 4) as u16);
            lf_st(dst, base + strideb * -6, ((p7 + p7 + p7 + p7 + p7 + p7 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0v + q1 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * -5, ((p7 + p7 + p7 + p7 + p7 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0v + q1 + q2 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * -4, ((p7 + p7 + p7 + p7 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0v + q1 + q2 + q3 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * -3, ((p7 + p7 + p7 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0v + q1 + q2 + q3 + q4 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * -2, ((p7 + p7 + p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 + q0v + q1 + q2 + q3 + q4 + q5 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * -1, ((p7 + p6 + p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0v + q1 + q2 + q3 + q4 + q5 + q6 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * 0, ((p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0v * 2 + q1 + q2 + q3 + q4 + q5 + q6 + q7 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * 1, ((p5 + p4 + p3 + p2 + p1 + p0 + q0v + q1 * 2 + q2 + q3 + q4 + q5 + q6 + q7 + q7 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * 2, ((p4 + p3 + p2 + p1 + p0 + q0v + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 + q7 + q7 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * 3, ((p3 + p2 + p1 + p0 + q0v + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 + q7 + q7 + q7 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * 4, ((p2 + p1 + p0 + q0v + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * 5, ((p1 + p0 + q0v + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u16);
            lf_st(dst, base + strideb * 6, ((p0 + q0v + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u16);
        } else if wd >= 8 && flat8in {
            lf_st(dst, base + strideb * -3, ((p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0v + 4) >> 3) as u16);
            lf_st(dst, base + strideb * -2, ((p3 + p3 + p2 + 2 * p1 + p0 + q0v + q1 + 4) >> 3) as u16);
            lf_st(dst, base + strideb * -1, ((p3 + p2 + p1 + 2 * p0 + q0v + q1 + q2 + 4) >> 3) as u16);
            lf_st(dst, base + strideb * 0, ((p2 + p1 + p0 + 2 * q0v + q1 + q2 + q3 + 4) >> 3) as u16);
            lf_st(dst, base + strideb * 1, ((p1 + p0 + q0v + 2 * q1 + q2 + q3 + q3 + 4) >> 3) as u16);
            lf_st(dst, base + strideb * 2, ((p0 + q0v + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3) as u16);
        } else {
            let hev = ffabs(p1 - p0) > h || ffabs(q1 - q0v) > h;
            if hev {
                let mut fv = clip_intp2(p1 - q1, 11);
                fv = clip_intp2(3 * (q0v - p0) + fv, 11);
                let f1 = ffmin(fv + 4, (1 << 11) - 1) >> 3;
                let f2 = ffmin(fv + 3, (1 << 11) - 1) >> 3;
                lf_st(dst, base + strideb * -1, clip_pixel(p0 + f2));
                lf_st(dst, base + strideb * 0, clip_pixel(q0v - f1));
            } else {
                let fv = clip_intp2(3 * (q0v - p0), 11);
                let f1 = ffmin(fv + 4, (1 << 11) - 1) >> 3;
                let f2 = ffmin(fv + 3, (1 << 11) - 1) >> 3;
                lf_st(dst, base + strideb * -1, clip_pixel(p0 + f2));
                lf_st(dst, base + strideb * 0, clip_pixel(q0v - f1));
                let f = (f1 + 1) >> 1;
                lf_st(dst, base + strideb * -2, clip_pixel(p1 + f));
                lf_st(dst, base + strideb * 1, clip_pixel(q1 - f));
            }
        }
    }
}

// `h` => stridea = stride, strideb = 1; `v` => stridea = 1, strideb = stride.
// (The direction is a marker token so `stride` resolves to the generated
// function's parameter, not the macro invocation site.)
macro_rules! lf_8_fn {
    ($name:ident, $wd:expr, h) => {
        pub fn $name(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
            loop_filter_core(dst, q0, stride, e, i, h, stride, 1, $wd);
        }
    };
    ($name:ident, $wd:expr, v) => {
        pub fn $name(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
            loop_filter_core(dst, q0, stride, e, i, h, 1, stride, $wd);
        }
    };
}

lf_8_fn!(loop_filter_h_4_8, 4, h);
lf_8_fn!(loop_filter_v_4_8, 4, v);
lf_8_fn!(loop_filter_h_8_8, 8, h);
lf_8_fn!(loop_filter_v_8_8, 8, v);
lf_8_fn!(loop_filter_h_16_8, 16, h);
lf_8_fn!(loop_filter_v_16_8, 16, v);

/// `loop_filter_h_16_16_c`
pub fn loop_filter_h_16_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_h_16_8(dst, q0, stride, e, i, h);
    loop_filter_h_16_8(dst, q0 + 8 * stride, stride, e, i, h);
}
/// `loop_filter_v_16_16_c`
pub fn loop_filter_v_16_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_v_16_8(dst, q0, stride, e, i, h);
    loop_filter_v_16_8(dst, q0 + 8, stride, e, i, h);
}

// The mix2 wrappers are written out explicitly (the C macro picks the two
// sub-kernels by width and direction).
/// `loop_filter_h_44_16_c`
pub fn loop_filter_h_44_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_h_4_8(dst, q0, stride, e & 0xff, i & 0xff, h & 0xff);
    loop_filter_h_8_8(dst, q0 + 8 * stride, stride, e >> 8, i >> 8, h >> 8);
}
/// `loop_filter_v_44_16_c`
pub fn loop_filter_v_44_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_v_4_8(dst, q0, stride, e & 0xff, i & 0xff, h & 0xff);
    loop_filter_v_8_8(dst, q0 + 8, stride, e >> 8, i >> 8, h >> 8);
}
/// `loop_filter_h_48_16_c`
pub fn loop_filter_h_48_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_h_4_8(dst, q0, stride, e & 0xff, i & 0xff, h & 0xff);
    loop_filter_h_16_8(dst, q0 + 8 * stride, stride, e >> 8, i >> 8, h >> 8);
}
/// `loop_filter_v_48_16_c`
pub fn loop_filter_v_48_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_v_4_8(dst, q0, stride, e & 0xff, i & 0xff, h & 0xff);
    loop_filter_v_16_8(dst, q0 + 8, stride, e >> 8, i >> 8, h >> 8);
}
/// `loop_filter_h_84_16_c`
pub fn loop_filter_h_84_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_h_8_8(dst, q0, stride, e & 0xff, i & 0xff, h & 0xff);
    loop_filter_h_4_8(dst, q0 + 8 * stride, stride, e >> 8, i >> 8, h >> 8);
}
/// `loop_filter_v_84_16_c`
pub fn loop_filter_v_84_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_v_8_8(dst, q0, stride, e & 0xff, i & 0xff, h & 0xff);
    loop_filter_v_4_8(dst, q0 + 8, stride, e >> 8, i >> 8, h >> 8);
}
/// `loop_filter_h_88_16_c`
pub fn loop_filter_h_88_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_h_8_8(dst, q0, stride, e & 0xff, i & 0xff, h & 0xff);
    loop_filter_h_8_8(dst, q0 + 8 * stride, stride, e >> 8, i >> 8, h >> 8);
}
/// `loop_filter_v_88_16_c`
pub fn loop_filter_v_88_16(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32) {
    loop_filter_v_8_8(dst, q0, stride, e & 0xff, i & 0xff, h & 0xff);
    loop_filter_v_8_8(dst, q0 + 8, stride, e >> 8, i >> 8, h >> 8);
}

/// `vp9dsp_loopfilter_init`.
pub fn vp9dsp_loopfilter_init(dsp: &mut Vp9DspContext) {
    dsp.loop_filter_8[0][0] = Some(loop_filter_h_4_8);
    dsp.loop_filter_8[0][1] = Some(loop_filter_v_4_8);
    dsp.loop_filter_8[1][0] = Some(loop_filter_h_8_8);
    dsp.loop_filter_8[1][1] = Some(loop_filter_v_8_8);
    dsp.loop_filter_8[2][0] = Some(loop_filter_h_16_8);
    dsp.loop_filter_8[2][1] = Some(loop_filter_v_16_8);
    dsp.loop_filter_16[0] = Some(loop_filter_h_16_16);
    dsp.loop_filter_16[1] = Some(loop_filter_v_16_16);
    dsp.loop_filter_mix2[0][0][0] = Some(loop_filter_h_44_16);
    dsp.loop_filter_mix2[0][0][1] = Some(loop_filter_v_44_16);
    dsp.loop_filter_mix2[0][1][0] = Some(loop_filter_h_48_16);
    dsp.loop_filter_mix2[0][1][1] = Some(loop_filter_v_48_16);
    dsp.loop_filter_mix2[1][0][0] = Some(loop_filter_h_84_16);
    dsp.loop_filter_mix2[1][0][1] = Some(loop_filter_v_84_16);
    dsp.loop_filter_mix2[1][1][0] = Some(loop_filter_h_88_16);
    dsp.loop_filter_mix2[1][1][1] = Some(loop_filter_v_88_16);
}

// ============================================================================
// Motion compensation — 8-tap (vp9dsp_template.c FILTER_8TAP section)
//
// Convention: `dst` starts at the block origin (C dst_off == 0); `src` is the
// whole source plane and `src_off` is the pixel index of the C `src` pointer.
// ============================================================================

/// `do_8tap_1d_c`.  `ds` is the C `ds` argument (src_stride for v, 1 for h).
#[allow(clippy::too_many_arguments)]
fn do_8tap_1d(
    dst: &mut [u16],
    dst_stride: isize,
    src: &[u16],
    src_off: isize,
    src_stride: isize,
    w: usize,
    h: usize,
    ds: isize,
    filter: &[i16; 8],
    avg: bool,
) {
    let mut drow = 0isize;
    let mut srow = src_off;
    let mut r = 0usize;
    loop {
        for x in 0..w {
            let v = filter_8tap_at(src, srow + x as isize, filter, ds);
            if avg {
                let cur = i32::from(mc_ld(dst, drow + x as isize));
                mc_st(dst, drow + x as isize, ((cur + i32::from(v) + 1) >> 1) as u16);
            } else {
                mc_st(dst, drow + x as isize, v);
            }
        }
        drow += dst_stride;
        srow += src_stride;
        r += 1;
        if r >= h {
            break;
        }
    }
}

/// `put_8tap_1d_v_c` / `avg_8tap_1d_v_c`
fn put_8tap_1d_v(dst: &mut [u16], dst_stride: usize, src: &[u16], src_off: isize, src_stride: usize, w: usize, h: usize, filter: &[i16; 8]) {
    do_8tap_1d(dst, dst_stride as isize, src, src_off, src_stride as isize, w, h, src_stride as isize, filter, false);
}
/// `put_8tap_1d_h_c` / `avg_8tap_1d_h_c`
fn put_8tap_1d_h(dst: &mut [u16], dst_stride: usize, src: &[u16], src_off: isize, src_stride: usize, w: usize, h: usize, filter: &[i16; 8]) {
    do_8tap_1d(dst, dst_stride as isize, src, src_off, src_stride as isize, w, h, 1, filter, false);
}
fn avg_8tap_1d_v(dst: &mut [u16], dst_stride: usize, src: &[u16], src_off: isize, src_stride: usize, w: usize, h: usize, filter: &[i16; 8]) {
    do_8tap_1d(dst, dst_stride as isize, src, src_off, src_stride as isize, w, h, src_stride as isize, filter, true);
}
fn avg_8tap_1d_h(dst: &mut [u16], dst_stride: usize, src: &[u16], src_off: isize, src_stride: usize, w: usize, h: usize, filter: &[i16; 8]) {
    do_8tap_1d(dst, dst_stride as isize, src, src_off, src_stride as isize, w, h, 1, filter, true);
}

/// `do_8tap_2d_c` (hv).
#[allow(clippy::too_many_arguments)]
fn do_8tap_2d(
    dst: &mut [u16],
    dst_stride: isize,
    src: &[u16],
    src_off: isize,
    src_stride: isize,
    w: usize,
    h: usize,
    filterx: &[i16; 8],
    filtery: &[i16; 8],
    avg: bool,
) {
    let tmp_h = h + 7;
    let mut tmp = [0u16; 64 * 71];
    let mut srow = src_off - 3 * src_stride;
    for r in 0..tmp_h {
        for x in 0..w {
            tmp[r * 64 + x] = filter_8tap_at(src, srow + x as isize, filterx, 1);
        }
        srow += src_stride;
    }
    let mut trow = 3usize; // tmp + 64 * 3
    let mut drow = 0isize;
    for _ in 0..h {
        for x in 0..w {
            let v = filter_8tap_at(&tmp, trow as isize * 64 + x as isize, filtery, 64);
            if avg {
                let cur = i32::from(mc_ld(dst, drow + x as isize));
                mc_st(dst, drow + x as isize, ((cur + i32::from(v) + 1) >> 1) as u16);
            } else {
                mc_st(dst, drow + x as isize, v);
            }
        }
        trow += 1;
        drow += dst_stride;
    }
}

/// `avg_8tap_2d_hv_c` core (put/avg share it via `avg`).
fn do_8tap_2d_hv(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_off: isize,
    src_stride: usize,
    w: usize,
    h: usize,
    filterx: &[i16; 8],
    filtery: &[i16; 8],
    avg: bool,
) {
    do_8tap_2d(dst, dst_stride as isize, src, src_off, src_stride as isize, w, h, filterx, filtery, avg);
}

// The 90 public 8-tap MC kernels (3 filters x 5 sizes x 3 dirs x put/avg).
// `dir`: 0 = h (mx), 1 = v (my), 2 = hv (mx & my).
macro_rules! mc_fn {
    ($name:ident, $filter:expr, $sz:expr, $dir:expr, $avg:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u16],
            dst_stride: usize,
            src: &[u16],
            src_off: isize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            let f = &SUBPEL_FILTERS[$filter];
            if $dir == 2 {
                let fx = &f[mx as usize];
                let fy = &f[my as usize];
                do_8tap_2d_hv(dst, dst_stride, src, src_off, src_stride, $sz, h, fx, fy, $avg);
            } else if $dir == 0 {
                let fx = &f[mx as usize];
                if $avg {
                    avg_8tap_1d_h(dst, dst_stride, src, src_off, src_stride, $sz, h, fx);
                } else {
                    put_8tap_1d_h(dst, dst_stride, src, src_off, src_stride, $sz, h, fx);
                }
            } else {
                let fy = &f[my as usize];
                if $avg {
                    avg_8tap_1d_v(dst, dst_stride, src, src_off, src_stride, $sz, h, fy);
                } else {
                    put_8tap_1d_v(dst, dst_stride, src, src_off, src_stride, $sz, h, fy);
                }
            }
        }
    };
}

mc_fn!(put_8tap_smooth_64h, FILTER_8TAP_SMOOTH, 64, 0, false);
mc_fn!(put_8tap_smooth_64v, FILTER_8TAP_SMOOTH, 64, 1, false);
mc_fn!(put_8tap_smooth_64hv, FILTER_8TAP_SMOOTH, 64, 2, false);
mc_fn!(avg_8tap_smooth_64h, FILTER_8TAP_SMOOTH, 64, 0, true);
mc_fn!(avg_8tap_smooth_64v, FILTER_8TAP_SMOOTH, 64, 1, true);
mc_fn!(avg_8tap_smooth_64hv, FILTER_8TAP_SMOOTH, 64, 2, true);
mc_fn!(put_8tap_smooth_32h, FILTER_8TAP_SMOOTH, 32, 0, false);
mc_fn!(put_8tap_smooth_32v, FILTER_8TAP_SMOOTH, 32, 1, false);
mc_fn!(put_8tap_smooth_32hv, FILTER_8TAP_SMOOTH, 32, 2, false);
mc_fn!(avg_8tap_smooth_32h, FILTER_8TAP_SMOOTH, 32, 0, true);
mc_fn!(avg_8tap_smooth_32v, FILTER_8TAP_SMOOTH, 32, 1, true);
mc_fn!(avg_8tap_smooth_32hv, FILTER_8TAP_SMOOTH, 32, 2, true);
mc_fn!(put_8tap_smooth_16h, FILTER_8TAP_SMOOTH, 16, 0, false);
mc_fn!(put_8tap_smooth_16v, FILTER_8TAP_SMOOTH, 16, 1, false);
mc_fn!(put_8tap_smooth_16hv, FILTER_8TAP_SMOOTH, 16, 2, false);
mc_fn!(avg_8tap_smooth_16h, FILTER_8TAP_SMOOTH, 16, 0, true);
mc_fn!(avg_8tap_smooth_16v, FILTER_8TAP_SMOOTH, 16, 1, true);
mc_fn!(avg_8tap_smooth_16hv, FILTER_8TAP_SMOOTH, 16, 2, true);
mc_fn!(put_8tap_smooth_8h, FILTER_8TAP_SMOOTH, 8, 0, false);
mc_fn!(put_8tap_smooth_8v, FILTER_8TAP_SMOOTH, 8, 1, false);
mc_fn!(put_8tap_smooth_8hv, FILTER_8TAP_SMOOTH, 8, 2, false);
mc_fn!(avg_8tap_smooth_8h, FILTER_8TAP_SMOOTH, 8, 0, true);
mc_fn!(avg_8tap_smooth_8v, FILTER_8TAP_SMOOTH, 8, 1, true);
mc_fn!(avg_8tap_smooth_8hv, FILTER_8TAP_SMOOTH, 8, 2, true);
mc_fn!(put_8tap_smooth_4h, FILTER_8TAP_SMOOTH, 4, 0, false);
mc_fn!(put_8tap_smooth_4v, FILTER_8TAP_SMOOTH, 4, 1, false);
mc_fn!(put_8tap_smooth_4hv, FILTER_8TAP_SMOOTH, 4, 2, false);
mc_fn!(avg_8tap_smooth_4h, FILTER_8TAP_SMOOTH, 4, 0, true);
mc_fn!(avg_8tap_smooth_4v, FILTER_8TAP_SMOOTH, 4, 1, true);
mc_fn!(avg_8tap_smooth_4hv, FILTER_8TAP_SMOOTH, 4, 2, true);

mc_fn!(put_8tap_regular_64h, FILTER_8TAP_REGULAR, 64, 0, false);
mc_fn!(put_8tap_regular_64v, FILTER_8TAP_REGULAR, 64, 1, false);
mc_fn!(put_8tap_regular_64hv, FILTER_8TAP_REGULAR, 64, 2, false);
mc_fn!(avg_8tap_regular_64h, FILTER_8TAP_REGULAR, 64, 0, true);
mc_fn!(avg_8tap_regular_64v, FILTER_8TAP_REGULAR, 64, 1, true);
mc_fn!(avg_8tap_regular_64hv, FILTER_8TAP_REGULAR, 64, 2, true);
mc_fn!(put_8tap_regular_32h, FILTER_8TAP_REGULAR, 32, 0, false);
mc_fn!(put_8tap_regular_32v, FILTER_8TAP_REGULAR, 32, 1, false);
mc_fn!(put_8tap_regular_32hv, FILTER_8TAP_REGULAR, 32, 2, false);
mc_fn!(avg_8tap_regular_32h, FILTER_8TAP_REGULAR, 32, 0, true);
mc_fn!(avg_8tap_regular_32v, FILTER_8TAP_REGULAR, 32, 1, true);
mc_fn!(avg_8tap_regular_32hv, FILTER_8TAP_REGULAR, 32, 2, true);
mc_fn!(put_8tap_regular_16h, FILTER_8TAP_REGULAR, 16, 0, false);
mc_fn!(put_8tap_regular_16v, FILTER_8TAP_REGULAR, 16, 1, false);
mc_fn!(put_8tap_regular_16hv, FILTER_8TAP_REGULAR, 16, 2, false);
mc_fn!(avg_8tap_regular_16h, FILTER_8TAP_REGULAR, 16, 0, true);
mc_fn!(avg_8tap_regular_16v, FILTER_8TAP_REGULAR, 16, 1, true);
mc_fn!(avg_8tap_regular_16hv, FILTER_8TAP_REGULAR, 16, 2, true);
mc_fn!(put_8tap_regular_8h, FILTER_8TAP_REGULAR, 8, 0, false);
mc_fn!(put_8tap_regular_8v, FILTER_8TAP_REGULAR, 8, 1, false);
mc_fn!(put_8tap_regular_8hv, FILTER_8TAP_REGULAR, 8, 2, false);
mc_fn!(avg_8tap_regular_8h, FILTER_8TAP_REGULAR, 8, 0, true);
mc_fn!(avg_8tap_regular_8v, FILTER_8TAP_REGULAR, 8, 1, true);
mc_fn!(avg_8tap_regular_8hv, FILTER_8TAP_REGULAR, 8, 2, true);
mc_fn!(put_8tap_regular_4h, FILTER_8TAP_REGULAR, 4, 0, false);
mc_fn!(put_8tap_regular_4v, FILTER_8TAP_REGULAR, 4, 1, false);
mc_fn!(put_8tap_regular_4hv, FILTER_8TAP_REGULAR, 4, 2, false);
mc_fn!(avg_8tap_regular_4h, FILTER_8TAP_REGULAR, 4, 0, true);
mc_fn!(avg_8tap_regular_4v, FILTER_8TAP_REGULAR, 4, 1, true);
mc_fn!(avg_8tap_regular_4hv, FILTER_8TAP_REGULAR, 4, 2, true);

mc_fn!(put_8tap_sharp_64h, FILTER_8TAP_SHARP, 64, 0, false);
mc_fn!(put_8tap_sharp_64v, FILTER_8TAP_SHARP, 64, 1, false);
mc_fn!(put_8tap_sharp_64hv, FILTER_8TAP_SHARP, 64, 2, false);
mc_fn!(avg_8tap_sharp_64h, FILTER_8TAP_SHARP, 64, 0, true);
mc_fn!(avg_8tap_sharp_64v, FILTER_8TAP_SHARP, 64, 1, true);
mc_fn!(avg_8tap_sharp_64hv, FILTER_8TAP_SHARP, 64, 2, true);
mc_fn!(put_8tap_sharp_32h, FILTER_8TAP_SHARP, 32, 0, false);
mc_fn!(put_8tap_sharp_32v, FILTER_8TAP_SHARP, 32, 1, false);
mc_fn!(put_8tap_sharp_32hv, FILTER_8TAP_SHARP, 32, 2, false);
mc_fn!(avg_8tap_sharp_32h, FILTER_8TAP_SHARP, 32, 0, true);
mc_fn!(avg_8tap_sharp_32v, FILTER_8TAP_SHARP, 32, 1, true);
mc_fn!(avg_8tap_sharp_32hv, FILTER_8TAP_SHARP, 32, 2, true);
mc_fn!(put_8tap_sharp_16h, FILTER_8TAP_SHARP, 16, 0, false);
mc_fn!(put_8tap_sharp_16v, FILTER_8TAP_SHARP, 16, 1, false);
mc_fn!(put_8tap_sharp_16hv, FILTER_8TAP_SHARP, 16, 2, false);
mc_fn!(avg_8tap_sharp_16h, FILTER_8TAP_SHARP, 16, 0, true);
mc_fn!(avg_8tap_sharp_16v, FILTER_8TAP_SHARP, 16, 1, true);
mc_fn!(avg_8tap_sharp_16hv, FILTER_8TAP_SHARP, 16, 2, true);
mc_fn!(put_8tap_sharp_8h, FILTER_8TAP_SHARP, 8, 0, false);
mc_fn!(put_8tap_sharp_8v, FILTER_8TAP_SHARP, 8, 1, false);
mc_fn!(put_8tap_sharp_8hv, FILTER_8TAP_SHARP, 8, 2, false);
mc_fn!(avg_8tap_sharp_8h, FILTER_8TAP_SHARP, 8, 0, true);
mc_fn!(avg_8tap_sharp_8v, FILTER_8TAP_SHARP, 8, 1, true);
mc_fn!(avg_8tap_sharp_8hv, FILTER_8TAP_SHARP, 8, 2, true);
mc_fn!(put_8tap_sharp_4h, FILTER_8TAP_SHARP, 4, 0, false);
mc_fn!(put_8tap_sharp_4v, FILTER_8TAP_SHARP, 4, 1, false);
mc_fn!(put_8tap_sharp_4hv, FILTER_8TAP_SHARP, 4, 2, false);
mc_fn!(avg_8tap_sharp_4h, FILTER_8TAP_SHARP, 4, 0, true);
mc_fn!(avg_8tap_sharp_4v, FILTER_8TAP_SHARP, 4, 1, true);
mc_fn!(avg_8tap_sharp_4hv, FILTER_8TAP_SHARP, 4, 2, true);

/// `ff_vp9dsp_mc_init_12` (the `#if BIT_DEPTH == 12` branch: the fpel and
/// bilinear slots are installed by `ff_vp9dsp_mc_init_10`, not here).
///
/// This is `init_subpel3(0, put)` + `init_subpel3(1, avg)`: for every hsize
/// and every 8-tap filter, the kernels at `[idxh][idxv]` = (1,0)=h,
/// (0,1)=v, (1,1)=hv.
pub fn ff_vp9dsp_mc_init_12(dsp: &mut Vp9DspContext) {
    macro_rules! mc_init_size {
        ($avg:expr, $sz:expr,
         $sh:path, $sv:path, $shv:path,
         $rh:path, $rv:path, $rhv:path,
         $ch:path, $cv:path, $chv:path) => {
            dsp.mc[$sz][FILTER_8TAP_SMOOTH][$avg][1][0] = Some($sh);
            dsp.mc[$sz][FILTER_8TAP_SMOOTH][$avg][0][1] = Some($sv);
            dsp.mc[$sz][FILTER_8TAP_SMOOTH][$avg][1][1] = Some($shv);
            dsp.mc[$sz][FILTER_8TAP_REGULAR][$avg][1][0] = Some($rh);
            dsp.mc[$sz][FILTER_8TAP_REGULAR][$avg][0][1] = Some($rv);
            dsp.mc[$sz][FILTER_8TAP_REGULAR][$avg][1][1] = Some($rhv);
            dsp.mc[$sz][FILTER_8TAP_SHARP][$avg][1][0] = Some($ch);
            dsp.mc[$sz][FILTER_8TAP_SHARP][$avg][0][1] = Some($cv);
            dsp.mc[$sz][FILTER_8TAP_SHARP][$avg][1][1] = Some($chv);
        };
    }

    mc_init_size!(0, 0,
        put_8tap_smooth_64h, put_8tap_smooth_64v, put_8tap_smooth_64hv,
        put_8tap_regular_64h, put_8tap_regular_64v, put_8tap_regular_64hv,
        put_8tap_sharp_64h, put_8tap_sharp_64v, put_8tap_sharp_64hv);
    mc_init_size!(0, 1,
        put_8tap_smooth_32h, put_8tap_smooth_32v, put_8tap_smooth_32hv,
        put_8tap_regular_32h, put_8tap_regular_32v, put_8tap_regular_32hv,
        put_8tap_sharp_32h, put_8tap_sharp_32v, put_8tap_sharp_32hv);
    mc_init_size!(0, 2,
        put_8tap_smooth_16h, put_8tap_smooth_16v, put_8tap_smooth_16hv,
        put_8tap_regular_16h, put_8tap_regular_16v, put_8tap_regular_16hv,
        put_8tap_sharp_16h, put_8tap_sharp_16v, put_8tap_sharp_16hv);
    mc_init_size!(0, 3,
        put_8tap_smooth_8h, put_8tap_smooth_8v, put_8tap_smooth_8hv,
        put_8tap_regular_8h, put_8tap_regular_8v, put_8tap_regular_8hv,
        put_8tap_sharp_8h, put_8tap_sharp_8v, put_8tap_sharp_8hv);
    mc_init_size!(0, 4,
        put_8tap_smooth_4h, put_8tap_smooth_4v, put_8tap_smooth_4hv,
        put_8tap_regular_4h, put_8tap_regular_4v, put_8tap_regular_4hv,
        put_8tap_sharp_4h, put_8tap_sharp_4v, put_8tap_sharp_4hv);

    mc_init_size!(1, 0,
        avg_8tap_smooth_64h, avg_8tap_smooth_64v, avg_8tap_smooth_64hv,
        avg_8tap_regular_64h, avg_8tap_regular_64v, avg_8tap_regular_64hv,
        avg_8tap_sharp_64h, avg_8tap_sharp_64v, avg_8tap_sharp_64hv);
    mc_init_size!(1, 1,
        avg_8tap_smooth_32h, avg_8tap_smooth_32v, avg_8tap_smooth_32hv,
        avg_8tap_regular_32h, avg_8tap_regular_32v, avg_8tap_regular_32hv,
        avg_8tap_sharp_32h, avg_8tap_sharp_32v, avg_8tap_sharp_32hv);
    mc_init_size!(1, 2,
        avg_8tap_smooth_16h, avg_8tap_smooth_16v, avg_8tap_smooth_16hv,
        avg_8tap_regular_16h, avg_8tap_regular_16v, avg_8tap_regular_16hv,
        avg_8tap_sharp_16h, avg_8tap_sharp_16v, avg_8tap_sharp_16hv);
    mc_init_size!(1, 3,
        avg_8tap_smooth_8h, avg_8tap_smooth_8v, avg_8tap_smooth_8hv,
        avg_8tap_regular_8h, avg_8tap_regular_8v, avg_8tap_regular_8hv,
        avg_8tap_sharp_8h, avg_8tap_sharp_8v, avg_8tap_sharp_8hv);
    mc_init_size!(1, 4,
        avg_8tap_smooth_4h, avg_8tap_smooth_4v, avg_8tap_smooth_4hv,
        avg_8tap_regular_4h, avg_8tap_regular_4v, avg_8tap_regular_4hv,
        avg_8tap_sharp_4h, avg_8tap_sharp_4v, avg_8tap_sharp_4hv);
}

// ============================================================================
// Scaled motion compensation (vp9dsp_template.c do_scaled_8tap section)
// ============================================================================

/// `do_scaled_8tap_c`.
#[allow(clippy::too_many_arguments)]
fn do_scaled_8tap(
    dst: &mut [u16],
    dst_stride: isize,
    src: &[u16],
    src_off: isize,
    src_stride: isize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    avg: bool,
    filters: &[[i16; 8]; 16],
) {
    let tmp_h = (((h as i32 - 1) * dy + my) >> 4) + 8;
    let mut tmp = [0u16; 64 * 135];
    let mut srow = src_off - 3 * src_stride;
    for r in 0..tmp_h as usize {
        let mut imx = mx;
        let mut ioff = 0isize;
        for x in 0..w {
            tmp[r * 64 + x] = filter_8tap_at(src, srow + ioff, &filters[imx as usize], 1);
            imx += dx;
            ioff += (imx >> 4) as isize;
            imx &= 0xf;
        }
        srow += src_stride;
    }
    let mut trow = 3isize; // tmp + 64 * 3
    let mut drow = 0isize;
    let mut my = my;
    for _ in 0..h {
        let filter = &filters[my as usize];
        for x in 0..w {
            let v = filter_8tap_at(&tmp, trow * 64 + x as isize, filter, 64);
            if avg {
                let cur = i32::from(mc_ld(dst, drow + x as isize));
                mc_st(dst, drow + x as isize, ((cur + i32::from(v) + 1) >> 1) as u16);
            } else {
                mc_st(dst, drow + x as isize, v);
            }
        }
        my += dy;
        trow += (my >> 4) as isize;
        my &= 0xf;
        drow += dst_stride;
    }
}

macro_rules! smc_fn {
    ($name:ident, $filter:expr, $sz:expr, $avg:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u16],
            dst_stride: usize,
            src: &[u16],
            src_off: isize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
            dx: i32,
            dy: i32,
        ) {
            do_scaled_8tap(
                dst,
                dst_stride as isize,
                src,
                src_off,
                src_stride as isize,
                $sz,
                h,
                mx,
                my,
                dx,
                dy,
                $avg,
                &SUBPEL_FILTERS[$filter],
            );
        }
    };
}

smc_fn!(put_scaled_smooth_64, FILTER_8TAP_SMOOTH, 64, false);
smc_fn!(put_scaled_regular_64, FILTER_8TAP_REGULAR, 64, false);
smc_fn!(put_scaled_sharp_64, FILTER_8TAP_SHARP, 64, false);
smc_fn!(avg_scaled_smooth_64, FILTER_8TAP_SMOOTH, 64, true);
smc_fn!(avg_scaled_regular_64, FILTER_8TAP_REGULAR, 64, true);
smc_fn!(avg_scaled_sharp_64, FILTER_8TAP_SHARP, 64, true);
smc_fn!(put_scaled_smooth_32, FILTER_8TAP_SMOOTH, 32, false);
smc_fn!(put_scaled_regular_32, FILTER_8TAP_REGULAR, 32, false);
smc_fn!(put_scaled_sharp_32, FILTER_8TAP_SHARP, 32, false);
smc_fn!(avg_scaled_smooth_32, FILTER_8TAP_SMOOTH, 32, true);
smc_fn!(avg_scaled_regular_32, FILTER_8TAP_REGULAR, 32, true);
smc_fn!(avg_scaled_sharp_32, FILTER_8TAP_SHARP, 32, true);
smc_fn!(put_scaled_smooth_16, FILTER_8TAP_SMOOTH, 16, false);
smc_fn!(put_scaled_regular_16, FILTER_8TAP_REGULAR, 16, false);
smc_fn!(put_scaled_sharp_16, FILTER_8TAP_SHARP, 16, false);
smc_fn!(avg_scaled_smooth_16, FILTER_8TAP_SMOOTH, 16, true);
smc_fn!(avg_scaled_regular_16, FILTER_8TAP_REGULAR, 16, true);
smc_fn!(avg_scaled_sharp_16, FILTER_8TAP_SHARP, 16, true);
smc_fn!(put_scaled_smooth_8, FILTER_8TAP_SMOOTH, 8, false);
smc_fn!(put_scaled_regular_8, FILTER_8TAP_REGULAR, 8, false);
smc_fn!(put_scaled_sharp_8, FILTER_8TAP_SHARP, 8, false);
smc_fn!(avg_scaled_smooth_8, FILTER_8TAP_SMOOTH, 8, true);
smc_fn!(avg_scaled_regular_8, FILTER_8TAP_REGULAR, 8, true);
smc_fn!(avg_scaled_sharp_8, FILTER_8TAP_SHARP, 8, true);
smc_fn!(put_scaled_smooth_4, FILTER_8TAP_SMOOTH, 4, false);
smc_fn!(put_scaled_regular_4, FILTER_8TAP_REGULAR, 4, false);
smc_fn!(put_scaled_sharp_4, FILTER_8TAP_SHARP, 4, false);
smc_fn!(avg_scaled_smooth_4, FILTER_8TAP_SMOOTH, 4, true);
smc_fn!(avg_scaled_regular_4, FILTER_8TAP_REGULAR, 4, true);
smc_fn!(avg_scaled_sharp_4, FILTER_8TAP_SHARP, 4, true);

/// `ff_vp9dsp_scaled_mc_init_12` (the `#if BIT_DEPTH == 12` branch: the
/// bilinear slots are installed by `ff_vp9dsp_scaled_mc_init_10`, not here).
pub fn ff_vp9dsp_scaled_mc_init_12(dsp: &mut Vp9DspContext) {
    macro_rules! smc_init_size {
        ($sz:expr,
         $ps:path, $pr:path, $ph:path,
         $as:path, $ar:path, $ah:path) => {
            dsp.smc[$sz][FILTER_8TAP_SMOOTH][0] = Some($ps);
            dsp.smc[$sz][FILTER_8TAP_REGULAR][0] = Some($pr);
            dsp.smc[$sz][FILTER_8TAP_SHARP][0] = Some($ph);
            dsp.smc[$sz][FILTER_8TAP_SMOOTH][1] = Some($as);
            dsp.smc[$sz][FILTER_8TAP_REGULAR][1] = Some($ar);
            dsp.smc[$sz][FILTER_8TAP_SHARP][1] = Some($ah);
        };
    }

    smc_init_size!(0,
        put_scaled_smooth_64, put_scaled_regular_64, put_scaled_sharp_64,
        avg_scaled_smooth_64, avg_scaled_regular_64, avg_scaled_sharp_64);
    smc_init_size!(1,
        put_scaled_smooth_32, put_scaled_regular_32, put_scaled_sharp_32,
        avg_scaled_smooth_32, avg_scaled_regular_32, avg_scaled_sharp_32);
    smc_init_size!(2,
        put_scaled_smooth_16, put_scaled_regular_16, put_scaled_sharp_16,
        avg_scaled_smooth_16, avg_scaled_regular_16, avg_scaled_sharp_16);
    smc_init_size!(3,
        put_scaled_smooth_8, put_scaled_regular_8, put_scaled_sharp_8,
        avg_scaled_smooth_8, avg_scaled_regular_8, avg_scaled_sharp_8);
    smc_init_size!(4,
        put_scaled_smooth_4, put_scaled_regular_4, put_scaled_sharp_4,
        avg_scaled_smooth_4, avg_scaled_regular_4, avg_scaled_sharp_4);
}

// ============================================================================
// VP9DSPContext + ff_vp9dsp_init_12
// ============================================================================

/// `VP9DSPContext` (libavcodec/vp9dsp.h).  Slots the 12bpp translation unit
/// does not fill stay `None` (they belong to the 10bpp instantiation).
pub struct Vp9DspContext {
    pub intra_pred: [[Option<IntraPredFn>; N_INTRA_PRED_MODES]; N_TXFM_SIZES],
    pub itxfm_add: [[Option<TxfmAddFn>; N_TXFM_TYPES]; N_TXFM_SIZES + 1],
    pub loop_filter_8: [[Option<LfFn>; 2]; 3],
    pub loop_filter_16: [Option<LfFn>; 2],
    pub loop_filter_mix2: [[[Option<LfFn>; 2]; 2]; 2],
    pub mc: [[[[[Option<McFn>; 2]; 2]; 2]; N_FILTERS]; 5],
    pub smc: [[[Option<SmcFn>; 2]; N_FILTERS]; 5],
}

impl Default for Vp9DspContext {
    fn default() -> Self {
        Self {
            intra_pred: [[None; N_INTRA_PRED_MODES]; N_TXFM_SIZES],
            itxfm_add: [[None; N_TXFM_TYPES]; N_TXFM_SIZES + 1],
            loop_filter_8: [[None; 2]; 3],
            loop_filter_16: [None; 2],
            loop_filter_mix2: [[[None; 2]; 2]; 2],
            mc: [[[[[None; 2]; 2]; 2]; N_FILTERS]; 5],
            smc: [[[None; 2]; N_FILTERS]; 5],
        }
    }
}

pub type IntraPredFn = fn(dst: &mut [u16], stride: usize, left: &[u16], top: &[u16]);
pub type TxfmAddFn = fn(dst: &mut [u16], stride: usize, block: &mut [i32], eob: usize);
pub type LfFn = fn(dst: &mut [u16], q0: isize, stride: isize, e: i32, i: i32, h: i32);
pub type McFn = fn(dst: &mut [u16], dst_stride: usize, src: &[u16], src_off: isize, src_stride: usize, h: usize, mx: i32, my: i32);
pub type SmcFn = fn(dst: &mut [u16], dst_stride: usize, src: &[u16], src_off: isize, src_stride: usize, h: usize, mx: i32, my: i32, dx: i32, dy: i32);

/// `ff_vp9dsp_intrapred_init_12` (the `#if BIT_DEPTH == 12` branch: only the
/// TM / DC_128 / DC_127 / DC_129 predictors; the rest come from the 10bpp TU).
pub fn ff_vp9dsp_intrapred_init_12(dsp: &mut Vp9DspContext) {
    macro_rules! init_intra {
        ($tx:expr, $tm:path, $dc128:path, $dc127:path, $dc129:path) => {
            dsp.intra_pred[$tx][TM_VP8_PRED as usize] = Some($tm);
            dsp.intra_pred[$tx][DC_128_PRED as usize] = Some($dc128);
            dsp.intra_pred[$tx][DC_127_PRED as usize] = Some($dc127);
            dsp.intra_pred[$tx][DC_129_PRED as usize] = Some($dc129);
        };
    }
    init_intra!(TX_4X4, tm_4x4, dc_128_4x4, dc_127_4x4, dc_129_4x4);
    init_intra!(TX_8X8, tm_8x8, dc_128_8x8, dc_127_8x8, dc_129_8x8);
    init_intra!(TX_16X16, tm_16x16, dc_128_16x16, dc_127_16x16, dc_129_16x16);
    init_intra!(TX_32X32, tm_32x32, dc_128_32x32, dc_127_32x32, dc_129_32x32);
}

/// `ff_vp9dsp_init_12`.
pub fn ff_vp9dsp_init_12(dsp: &mut Vp9DspContext) {
    ff_vp9dsp_intrapred_init_12(dsp);
    vp9dsp_itxfm_init(dsp);
    vp9dsp_loopfilter_init(dsp);
    ff_vp9dsp_mc_init_12(dsp);
    ff_vp9dsp_scaled_mc_init_12(dsp);
}

// ============================================================================
// Unit tests (scalar self-consistency; the bit-exact oracle is the
// integration test `tests/oracle_video_vp9dsp_12bpp.rs`).
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_u16(s: &str) -> Vec<u16> {
        let b = s.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i + 3 < b.len() {
            let hi = (b[i] as char).to_digit(16).unwrap() as u16;
            let lo = (b[i + 1] as char).to_digit(16).unwrap() as u16;
            let hi2 = (b[i + 2] as char).to_digit(16).unwrap() as u16;
            let lo2 = (b[i + 3] as char).to_digit(16).unwrap() as u16;
            out.push((hi << 12) | (lo << 8) | (hi2 << 4) | lo2);
            i += 4;
        }
        out
    }

    #[test]
    fn clip_pixel_bounds() {
        for a in [-100_000i32, -1, 0, 1, 2047, 2048, 4095, 4096, 100_000] {
            let c = clip_pixel(a) as i32;
            assert_eq!(c, a.clamp(0, 4095), "clip_pixel({a})");
        }
    }

    #[test]
    fn dc_128_fill() {
        let mut dst = [0u16; 64];
        dc_128_8x8(&mut dst, 8, &[], &[]);
        assert!(dst.iter().all(|&v| v == 2048));
        let mut dst = [0u16; 16];
        dc_127_4x4(&mut dst, 4, &[], &[]);
        assert!(dst.iter().all(|&v| v == 2047));
        let mut dst = [0u16; 16];
        dc_129_4x4(&mut dst, 4, &[], &[]);
        assert!(dst.iter().all(|&v| v == 2049));
    }

    #[test]
    fn tm_4x4_hand() {
        // top[0]=tl=5, top[1..]=50,60,70,80 ; left=10,20,30,40
        let top = [5u16, 50, 60, 70, 80];
        let left = [10u16, 20, 30, 40];
        let mut dst = [0u16; 16];
        tm_4x4(&mut dst, 4, &left, &top);
        let tl = 5i32;
        for y in 0..4 {
            let l = left[3 - y] as i32 - tl;
            for x in 0..4 {
                assert_eq!(dst[y * 4 + x], (top[1 + x] as i32 + l).clamp(0, 4095) as u16);
            }
        }
    }

    #[test]
    fn itxfm_dconly_fastpath() {
        // idct_idct_4x4 with eob == 1: block[0] survives, block zeroed.
        let mut block = [0i32; 16];
        block[0] = 1000;
        let mut dst = [0u16; 16];
        idct_idct_4x4_add(&mut dst, 4, &mut block, 1);
        assert!(block.iter().all(|&v| v == 0));
        // t = ((1000*11585+8192)>>14 *11585+8192)>>14 ; add = (t+8)>>4
        let t = (((1000i64 * 11585 + 8192) >> 14) * 11585 + 8192) >> 14;
        let add = ((t as i32).wrapping_add(8)) >> 4;
        let want = clip_pixel(add);
        assert!(dst.iter().all(|&v| v == want), "dst={dst:?} want={want}");
    }

    #[test]
    fn context_init_wiring() {
        let mut dsp = Vp9DspContext::default();
        ff_vp9dsp_init_12(&mut dsp);
        assert!(dsp.intra_pred[TX_4X4][TM_VP8_PRED as usize].is_some());
        assert!(dsp.intra_pred[TX_32X32][DC_129_PRED as usize].is_some());
        assert!(dsp.intra_pred[TX_4X4][VERT_PRED as usize].is_none()); // 10bpp slot
        assert!(dsp.itxfm_add[TX_4X4][DCT_DCT].is_some());
        assert!(dsp.itxfm_add[4][ADST_ADST].is_some());
        assert!(dsp.loop_filter_8[0][0].is_some());
        assert!(dsp.loop_filter_mix2[1][1][1].is_some());
        assert!(dsp.mc[0][FILTER_8TAP_SMOOTH][0][1][1].is_some());
        assert!(dsp.mc[4][FILTER_8TAP_SHARP][1][0][1].is_some());
        assert!(dsp.mc[0][FILTER_BILINEAR][0][0][0].is_none()); // 10bpp slot
        assert!(dsp.smc[0][FILTER_8TAP_REGULAR][0].is_some());
        assert!(dsp.smc[0][FILTER_BILINEAR][0].is_none()); // 10bpp slot
    }
}
