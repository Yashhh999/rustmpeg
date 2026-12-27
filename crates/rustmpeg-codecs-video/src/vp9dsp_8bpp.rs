//! VP9 DSP — literal port of `libavcodec/vp9dsp_8bpp.c` (FFmpeg release/9.1).
//!
//! `vp9dsp_8bpp.c` is a one-line instantiation of `libavcodec/vp9dsp_template.c`
//! with `BIT_DEPTH == 8` and `dctint == int`; this module ports the whole
//! instantiation, i.e. every scalar (`_c`) kernel the 8-bit VP9 decoder
//! dispatches through `VP9DSPContext`:
//!
//! * intra prediction: `vert_*`, `hor_*`, `tm_*`, `dc_*`, `dc_left_*`,
//!   `dc_top_*`, `dc_128_*`, `dc_127_*`, `dc_129_*`, `diag_downleft_*`,
//!   `diag_downright_*`, `vert_right_*`, `hor_down_*`, `vert_left_*`,
//!   `hor_up_*` for 4x4/8x8/16x16/32x32, and `ff_vp9dsp_intrapred_init_8`;
//! * inverse transforms: `idct*_1d` / `iadst*_1d` / `iwht4_1d`, the
//!   `itxfm_wrapper()` instantiations (`idct_idct_4x4_add_c` …
//!   `iadst_iadst_16x16_add_c`, `idct_idct_32x32_add_c`,
//!   `iwht_iwht_4x4_add_c`) and `vp9dsp_itxfm_init`;
//! * loop filter: `loop_filter()` and the 12 `loop_filter_[hv]_*` kernels
//!   plus `vp9dsp_loopfilter_init`;
//! * motion compensation: `copy_c` / `avg_c`, the `copy/avg{64,32,16,8,4}_c`
//!   full-pel wrappers, the 8-tap / bilinear `put/avg_*` 1d/2d kernels
//!   (regular/smooth/sharp, all sizes) and the scaled-MC counterparts, plus
//!   `ff_vp9dsp_mc_init_8` / `ff_vp9dsp_scaled_mc_init_8`;
//! * `ff_vp9dsp_init_8`, the external entry point called by `vp9dsp.c`.
//!
//! `ff_vp9_subpel_filters` normally lives in `vp9dsp.c`; it is reproduced here
//! (verbatim) because this translation unit references it and `vp9dsp.c` is
//! not ported yet.
//!
//! # Mapping onto safe Rust (the crate forbids `unsafe`)
//!
//! * C pointers become a buffer slice plus a byte offset (`dst_base`,
//!   `src_base`) or a plain index (`base` for the loop filter, which points at
//!   `q0`).  Strides stay in **bytes** (`stride /= sizeof(pixel)` is a no-op
//!   for `BIT_DEPTH == 8`) and are `isize` so negative strides remain
//!   representable.
//! * `AV_RN4PA` / `AV_RN64A` / `AV_WN4PA` / `AV_WN64A` (aligned native-endian
//!   4/8-byte load/store) become byte copies: on every endianness the pixel
//!   bytes are what matter, and a byte copy is bit-identical.
//! * `PIXEL_SPLAT_X4(x)` (`x * 0x01010101`) becomes a 4-byte fill.
//! * `rnd_avg_pixel4` = `rnd_avg32` (`(a|b) - (((a^b) & ~0x01010101) >> 1)`,
//!   libavcodec/rnd_avg.h) is applied per byte; the `0xFE` mask makes each
//!   byte independent, so it equals `(a + b + 1) >> 1` per pixel.
//! * The C `top` pointer points at `top[0]` and the kernels read `top[-1]`
//!   (top-left).  The Rust `top` slice starts at C `top[-1]`: Rust `top[0]` is
//!   C `top[-1]`, Rust `top[k+1]` is C `top[k]`.  Access goes through
//!   [`t`].  `left[i]` is unchanged.
//! * Out-of-range loads/stores go through the bounds-checked [`ld`]/[`st`]
//!   helpers (return 0 / drop).  This is a safety net only: for valid inputs
//!   (the guard margins FFmpeg's frame buffers provide) every access is
//!   in-bounds and the helpers never trigger.
//!
//! # Bit exactness
//!
//! * `dctcoef` is `int16_t` for 8-bit: the transform scratch `tmp` / `out`
//!   arrays are `i16` and every 1-D pass output is truncated to `i16` exactly
//!   like the C implicit conversion; inputs are sign-extended (`IN(x)`).
//! * `dctint` is `int`: the 4/8-point DCT/ADST and the WHT use plain `i32`
//!   arithmetic (no overflow for `int16` inputs).  The 16/32-point DCT/ADST
//!   use the C `U`-suffixed **unsigned** operations (`11585U`, `1U << 13`,
//!   `-(…)`) — reproduced with `u32` wrapping arithmetic followed by a
//!   two's-complement `as i32` and an arithmetic `>> 14`, bit for bit.
//! * `av_clip_pixel` = `av_clip_uint8`, `av_clip_intp2` with `p == 7`
//!   (`BIT_DEPTH - 1`), `FFABS` / `FFMIN` as in libavutil/common.h.
//! * All shifts are arithmetic (Rust `>>` on signed integers).
//!
//! # Documented limits
//!
//! * 8-bit only (this file is the `BIT_DEPTH == 8` instantiation; the 10/12-bit
//!   files are separate ports).
//! * Scalar C reference only — no SIMD dispatch (the scalar path is the oracle
//!   the SIMD kernels must match bit-for-bit).
//! * The C `av_assert0` / `av_assert2` checks are debug-only and do not affect
//!   output; they are not reproduced.
//! * The loop-filter kernels duplicate the ones in [`crate::vp9lpf`] (which
//!   ports the `vp9lpf.c` driver); both are literal ports of the same
//!   `vp9dsp_template.c` kernels.

#![allow(clippy::all, clippy::pedantic)]
#![allow(non_upper_case_globals)]

// ============================================================================
// vp9.h enums (libavcodec/vp9.h)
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

// ============================================================================
// ff_vp9_subpel_filters[3][16][8] (libavcodec/vp9dsp.c, verbatim)
// ============================================================================

pub const ff_vp9_subpel_filters: [[[i16; 8]; 16]; 3] = [
    // [0] FILTER_8TAP_SMOOTH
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
    // [1] FILTER_8TAP_REGULAR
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
    // [2] FILTER_8TAP_SHARP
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
// helpers (libavutil/common.h, libavcodec/rnd_avg.h)
// ============================================================================

/// `av_clip_pixel` / `av_clip_uint8` (libavutil/common.h).
#[inline]
fn clip_pixel(a: i32) -> u8 {
    if a & !255 != 0 {
        ((-a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clip_intp2(a, BIT_DEPTH - 1)` = `av_clip_intp2(a, 7)`.
#[inline]
fn clip_intp2(a: i32) -> i32 {
    if (a as u32).wrapping_add(128) & !255 != 0 {
        (a >> 31) ^ 127
    } else {
        a
    }
}

/// Bounds-checked plane read (safety net only; valid inputs never trigger).
#[inline]
fn ld(buf: &[u8], i: isize) -> u8 {
    if i < 0 {
        return 0;
    }
    buf.get(i as usize).copied().unwrap_or(0)
}

/// Bounds-checked plane write (safety net only; valid inputs never trigger).
#[inline]
fn st(buf: &mut [u8], i: isize, v: u8) {
    if i >= 0 {
        if let Some(p) = buf.get_mut(i as usize) {
            *p = v;
        }
    }
}

/// C `top[k]` access.  The Rust `top` slice starts at C `top[-1]`, so C
/// `top[k]` is Rust `top[k + 1]`.
#[inline]
fn t(top: &[u8], k: isize) -> u8 {
    top[(k + 1) as usize]
}

/// `(a as u32) * b` — the C `U`-suffixed unsigned multiply.
#[inline]
fn umul(a: i32, b: u32) -> u32 {
    (a as u32).wrapping_mul(b)
}

/// `(v as i32) >> 14` — the C `(dctint)(…) >> 14` (two's-complement wrap +
/// arithmetic shift).
#[inline]
fn ushr14(v: u32) -> i32 {
    (v as i32) >> 14
}

/// Fill a `size`×`size` block (the C `AV_WN4PA` stores, byte for byte).
#[inline]
fn fill_block(dst: &mut [u8], base: usize, stride: isize, size: usize, v: u8) {
    let b = base as isize;
    for y in 0..size {
        for x in 0..size {
            st(dst, b + y as isize * stride + x as isize, v);
        }
    }
}

// Function-pointer types of VP9DSPContext (libavcodec/vp9dsp.h).
pub type IntraPredFn = fn(&mut [u8], usize, isize, &[u8], &[u8]);
pub type ItxfmAddFn = fn(&mut [u8], usize, isize, &mut [i16], i32);
pub type LfFn = fn(&mut [u8], isize, isize, i32, i32, i32);
pub type McFn = fn(&mut [u8], usize, isize, &[u8], usize, isize, i32, i32, i32);
pub type ScaledMcFn =
    fn(&mut [u8], usize, isize, &[u8], usize, isize, i32, i32, i32, i32, i32);

// ============================================================================
// Intra prediction (vp9dsp_template.c, BIT_DEPTH == 8)
//
// Signature: (dst buffer, byte offset of C `dst`, stride in bytes,
//             left[size], top[2*size+1] starting at C top[-1])
// ============================================================================

macro_rules! def_vert {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, _left: &[u8], top: &[u8]) {
            let b = dst_base as isize;
            for y in 0..$size {
                for x in 0..$size {
                    st(dst, b + y as isize * stride + x as isize, t(top, x as isize));
                }
            }
        }
    };
}

def_vert!(vert_4x4_c, 4);
def_vert!(vert_8x8_c, 8);
def_vert!(vert_16x16_c, 16);
def_vert!(vert_32x32_c, 32);

macro_rules! def_hor {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, left: &[u8], _top: &[u8]) {
            let b = dst_base as isize;
            for y in 0..$size {
                let v = left[$size - 1 - y];
                for x in 0..$size {
                    st(dst, b + y as isize * stride + x as isize, v);
                }
            }
        }
    };
}

def_hor!(hor_4x4_c, 4);
def_hor!(hor_8x8_c, 8);
def_hor!(hor_16x16_c, 16);
def_hor!(hor_32x32_c, 32);

macro_rules! def_tm {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, left: &[u8], top: &[u8]) {
            let b = dst_base as isize;
            let tl = i32::from(t(top, -1));
            for y in 0..$size {
                let l_m_tl = i32::from(left[$size - 1 - y]) - tl;
                for x in 0..$size {
                    let v = clip_pixel(i32::from(t(top, x as isize)) + l_m_tl);
                    st(dst, b + y as isize * stride + x as isize, v);
                }
            }
        }
    };
}

def_tm!(tm_4x4_c, 4);
def_tm!(tm_8x8_c, 8);
def_tm!(tm_16x16_c, 16);
def_tm!(tm_32x32_c, 32);

macro_rules! def_dc {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, left: &[u8], top: &[u8]) {
            let mut sum = 0i32;
            for i in 0..$size {
                sum += i32::from(left[i]) + i32::from(t(top, i as isize));
            }
            // (sum + size) >> (log2(size) + 1): 4x4 (+4)>>3 … 32x32 (+32)>>6
            let dc = ((sum + $size as i32) >> (($size as usize).trailing_zeros() + 1)) as u8;
            fill_block(dst, dst_base, stride, $size, dc);
        }
    };
}

def_dc!(dc_4x4_c, 4);
def_dc!(dc_8x8_c, 8);
def_dc!(dc_16x16_c, 16);
def_dc!(dc_32x32_c, 32);

macro_rules! def_dc_left {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, left: &[u8], _top: &[u8]) {
            let mut sum = 0i32;
            for i in 0..$size {
                sum += i32::from(left[i]);
            }
            // (sum + size/2) >> log2(size): 4x4 (+2)>>2 … 32x32 (+16)>>5
            let dc = ((sum + ($size as i32) / 2) >> ($size as usize).trailing_zeros()) as u8;
            fill_block(dst, dst_base, stride, $size, dc);
        }
    };
}

def_dc_left!(dc_left_4x4_c, 4);
def_dc_left!(dc_left_8x8_c, 8);
def_dc_left!(dc_left_16x16_c, 16);
def_dc_left!(dc_left_32x32_c, 32);

macro_rules! def_dc_top {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, _left: &[u8], top: &[u8]) {
            let mut sum = 0i32;
            for i in 0..$size {
                sum += i32::from(t(top, i as isize));
            }
            let dc = ((sum + ($size as i32) / 2) >> ($size as usize).trailing_zeros()) as u8;
            fill_block(dst, dst_base, stride, $size, dc);
        }
    };
}

def_dc_top!(dc_top_4x4_c, 4);
def_dc_top!(dc_top_8x8_c, 8);
def_dc_top!(dc_top_16x16_c, 16);
def_dc_top!(dc_top_32x32_c, 32);

macro_rules! def_dc_val {
    ($name:ident, $size:expr, $val:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, _left: &[u8], _top: &[u8]) {
            // 128 << (BIT_DEPTH - 8) == 128 for 8-bit.
            fill_block(dst, dst_base, stride, $size, $val);
        }
    };
}

def_dc_val!(dc_128_4x4_c, 4, 128);
def_dc_val!(dc_128_8x8_c, 8, 128);
def_dc_val!(dc_128_16x16_c, 16, 128);
def_dc_val!(dc_128_32x32_c, 32, 128);
def_dc_val!(dc_127_4x4_c, 4, 127);
def_dc_val!(dc_127_8x8_c, 8, 127);
def_dc_val!(dc_127_16x16_c, 16, 127);
def_dc_val!(dc_127_32x32_c, 32, 127);
def_dc_val!(dc_129_4x4_c, 4, 129);
def_dc_val!(dc_129_8x8_c, 8, 129);
def_dc_val!(dc_129_16x16_c, 16, 129);
def_dc_val!(dc_129_32x32_c, 32, 129);

/// `diag_downleft_4x4_c` (note: `DST(3,3) = a7`, unlike VP8).
pub fn diag_downleft_4x4_c(
    dst: &mut [u8],
    dst_base: usize,
    stride: isize,
    _left: &[u8],
    top: &[u8],
) {
    let b = dst_base as isize;
    let a: [i32; 8] = std::array::from_fn(|i| i32::from(t(top, i as isize)));
    let put = |dst: &mut [u8], x: usize, y: usize, v: i32| {
        st(dst, b + x as isize + y as isize * stride, v as u8);
    };
    put(dst, 0, 0, (a[0] + a[1] * 2 + a[2] + 2) >> 2);
    let v = (a[1] + a[2] * 2 + a[3] + 2) >> 2;
    put(dst, 1, 0, v);
    put(dst, 0, 1, v);
    let v = (a[2] + a[3] * 2 + a[4] + 2) >> 2;
    put(dst, 2, 0, v);
    put(dst, 1, 1, v);
    put(dst, 0, 2, v);
    let v = (a[3] + a[4] * 2 + a[5] + 2) >> 2;
    put(dst, 3, 0, v);
    put(dst, 2, 1, v);
    put(dst, 1, 2, v);
    put(dst, 0, 3, v);
    let v = (a[4] + a[5] * 2 + a[6] + 2) >> 2;
    put(dst, 3, 1, v);
    put(dst, 2, 2, v);
    put(dst, 1, 3, v);
    let v = (a[5] + a[6] * 2 + a[7] + 2) >> 2;
    put(dst, 3, 2, v);
    put(dst, 2, 3, v);
    put(dst, 3, 3, a[7]);
}

macro_rules! def_diag_downleft {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, _left: &[u8], top: &[u8]) {
            let b = dst_base as isize;
            let mut v = [0u8; $size - 1];
            for i in 0..$size - 2 {
                v[i] = ((i32::from(t(top, i as isize))
                    + i32::from(t(top, i as isize + 1)) * 2
                    + i32::from(t(top, i as isize + 2))
                    + 2)
                    >> 2) as u8;
            }
            v[$size - 2] = ((i32::from(t(top, $size as isize - 2))
                + i32::from(t(top, $size as isize - 1)) * 3
                + 2)
                >> 2) as u8;
            let fill = t(top, $size as isize - 1);
            for j in 0..$size {
                let row = b + j as isize * stride;
                let n = $size - 1 - j;
                for i in 0..n {
                    st(dst, row + i as isize, v[j + i]);
                }
                for i in n..$size {
                    st(dst, row + i as isize, fill);
                }
            }
        }
    };
}

def_diag_downleft!(diag_downleft_8x8_c, 8);
def_diag_downleft!(diag_downleft_16x16_c, 16);
def_diag_downleft!(diag_downleft_32x32_c, 32);

/// `diag_downright_4x4_c`.
pub fn diag_downright_4x4_c(
    dst: &mut [u8],
    dst_base: usize,
    stride: isize,
    left: &[u8],
    top: &[u8],
) {
    let b = dst_base as isize;
    let tl = i32::from(t(top, -1));
    let (a0, a1, a2, a3) = (
        i32::from(t(top, 0)),
        i32::from(t(top, 1)),
        i32::from(t(top, 2)),
        i32::from(t(top, 3)),
    );
    let (l0, l1, l2, l3) = (
        i32::from(left[3]),
        i32::from(left[2]),
        i32::from(left[1]),
        i32::from(left[0]),
    );
    let put = |dst: &mut [u8], x: usize, y: usize, v: i32| {
        st(dst, b + x as isize + y as isize * stride, v as u8);
    };
    put(dst, 0, 3, (l1 + l2 * 2 + l3 + 2) >> 2);
    let v = (l0 + l1 * 2 + l2 + 2) >> 2;
    put(dst, 0, 2, v);
    put(dst, 1, 3, v);
    let v = (tl + l0 * 2 + l1 + 2) >> 2;
    put(dst, 0, 1, v);
    put(dst, 1, 2, v);
    put(dst, 2, 3, v);
    let v = (l0 + tl * 2 + a0 + 2) >> 2;
    put(dst, 0, 0, v);
    put(dst, 1, 1, v);
    put(dst, 2, 2, v);
    put(dst, 3, 3, v);
    let v = (tl + a0 * 2 + a1 + 2) >> 2;
    put(dst, 1, 0, v);
    put(dst, 2, 1, v);
    put(dst, 3, 2, v);
    let v = (a0 + a1 * 2 + a2 + 2) >> 2;
    put(dst, 2, 0, v);
    put(dst, 3, 1, v);
    put(dst, 3, 0, (a1 + a2 * 2 + a3 + 2) >> 2);
}

macro_rules! def_diag_downright {
    ($name:ident, $size:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            stride: isize,
            left: &[u8],
            top: &[u8],
        ) {
            let b = dst_base as isize;
            let mut v = [0u8; $size + $size - 1];
            for i in 0..$size - 2 {
                v[i] = ((i32::from(left[i])
                    + i32::from(left[i + 1]) * 2
                    + i32::from(left[i + 2])
                    + 2)
                    >> 2) as u8;
                v[$size + 1 + i] = ((i32::from(t(top, i as isize))
                    + i32::from(t(top, i as isize + 1)) * 2
                    + i32::from(t(top, i as isize + 2))
                    + 2)
                    >> 2) as u8;
            }
            v[$size - 2] = ((i32::from(left[$size - 2])
                + i32::from(left[$size - 1]) * 2
                + i32::from(t(top, -1))
                + 2)
                >> 2) as u8;
            v[$size - 1] = ((i32::from(left[$size - 1])
                + i32::from(t(top, -1)) * 2
                + i32::from(t(top, 0))
                + 2)
                >> 2) as u8;
            v[$size] = ((i32::from(t(top, -1))
                + i32::from(t(top, 0)) * 2
                + i32::from(t(top, 1))
                + 2)
                >> 2) as u8;
            for j in 0..$size {
                let row = b + j as isize * stride;
                let off = $size - 1 - j;
                for i in 0..$size {
                    st(dst, row + i as isize, v[off + i]);
                }
            }
        }
    };
}

def_diag_downright!(diag_downright_8x8_c, 8);
def_diag_downright!(diag_downright_16x16_c, 16);
def_diag_downright!(diag_downright_32x32_c, 32);

/// `vert_right_4x4_c`.
pub fn vert_right_4x4_c(
    dst: &mut [u8],
    dst_base: usize,
    stride: isize,
    left: &[u8],
    top: &[u8],
) {
    let b = dst_base as isize;
    let tl = i32::from(t(top, -1));
    let (a0, a1, a2, a3) = (
        i32::from(t(top, 0)),
        i32::from(t(top, 1)),
        i32::from(t(top, 2)),
        i32::from(t(top, 3)),
    );
    let (l0, l1, l2) = (
        i32::from(left[3]),
        i32::from(left[2]),
        i32::from(left[1]),
    );
    let put = |dst: &mut [u8], x: usize, y: usize, v: i32| {
        st(dst, b + x as isize + y as isize * stride, v as u8);
    };
    put(dst, 0, 3, (l0 + l1 * 2 + l2 + 2) >> 2);
    put(dst, 0, 2, (tl + l0 * 2 + l1 + 2) >> 2);
    let v = (tl + a0 + 1) >> 1;
    put(dst, 0, 0, v);
    put(dst, 1, 2, v);
    put(dst, 0, 1, (l0 + tl * 2 + a0 + 2) >> 2);
    put(dst, 1, 3, (l0 + tl * 2 + a0 + 2) >> 2);
    let v = (a0 + a1 + 1) >> 1;
    put(dst, 1, 0, v);
    put(dst, 2, 2, v);
    let v = (tl + a0 * 2 + a1 + 2) >> 2;
    put(dst, 1, 1, v);
    put(dst, 2, 3, v);
    let v = (a1 + a2 + 1) >> 1;
    put(dst, 2, 0, v);
    put(dst, 3, 2, v);
    let v = (a0 + a1 * 2 + a2 + 2) >> 2;
    put(dst, 2, 1, v);
    put(dst, 3, 3, v);
    put(dst, 3, 0, (a2 + a3 + 1) >> 1);
    put(dst, 3, 1, (a1 + a2 * 2 + a3 + 2) >> 2);
}

macro_rules! def_vert_right {
    ($name:ident, $size:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            stride: isize,
            left: &[u8],
            top: &[u8],
        ) {
            let b = dst_base as isize;
            let mut ve = [0u8; $size + $size / 2 - 1];
            let mut vo = [0u8; $size + $size / 2 - 1];
            for i in 0..$size / 2 - 2 {
                vo[i] = ((i32::from(left[i * 2 + 3])
                    + i32::from(left[i * 2 + 2]) * 2
                    + i32::from(left[i * 2 + 1])
                    + 2)
                    >> 2) as u8;
                ve[i] = ((i32::from(left[i * 2 + 4])
                    + i32::from(left[i * 2 + 3]) * 2
                    + i32::from(left[i * 2 + 2])
                    + 2)
                    >> 2) as u8;
            }
            vo[$size / 2 - 2] = ((i32::from(left[$size - 1])
                + i32::from(left[$size - 2]) * 2
                + i32::from(left[$size - 3])
                + 2)
                >> 2) as u8;
            ve[$size / 2 - 2] = ((i32::from(t(top, -1))
                + i32::from(left[$size - 1]) * 2
                + i32::from(left[$size - 2])
                + 2)
                >> 2) as u8;
            ve[$size / 2 - 1] = ((i32::from(t(top, -1)) + i32::from(t(top, 0)) + 1) >> 1) as u8;
            vo[$size / 2 - 1] = ((i32::from(left[$size - 1])
                + i32::from(t(top, -1)) * 2
                + i32::from(t(top, 0))
                + 2)
                >> 2) as u8;
            for i in 0..$size - 1 {
                ve[$size / 2 + i] = ((i32::from(t(top, i as isize))
                    + i32::from(t(top, i as isize + 1))
                    + 1)
                    >> 1) as u8;
                vo[$size / 2 + i] = ((i32::from(t(top, i as isize - 1))
                    + i32::from(t(top, i as isize)) * 2
                    + i32::from(t(top, i as isize + 1))
                    + 2)
                    >> 2) as u8;
            }
            for j in 0..$size / 2 {
                let off = $size / 2 - 1 - j;
                let row = b + (j * 2) as isize * stride;
                for i in 0..$size {
                    st(dst, row + i as isize, ve[off + i]);
                }
                let row = b + (j * 2 + 1) as isize * stride;
                for i in 0..$size {
                    st(dst, row + i as isize, vo[off + i]);
                }
            }
        }
    };
}

def_vert_right!(vert_right_8x8_c, 8);
def_vert_right!(vert_right_16x16_c, 16);
def_vert_right!(vert_right_32x32_c, 32);

/// `hor_down_4x4_c`.
pub fn hor_down_4x4_c(
    dst: &mut [u8],
    dst_base: usize,
    stride: isize,
    left: &[u8],
    top: &[u8],
) {
    let b = dst_base as isize;
    let (l0, l1, l2, l3) = (
        i32::from(left[3]),
        i32::from(left[2]),
        i32::from(left[1]),
        i32::from(left[0]),
    );
    let tl = i32::from(t(top, -1));
    let (a0, a1, a2) = (
        i32::from(t(top, 0)),
        i32::from(t(top, 1)),
        i32::from(t(top, 2)),
    );
    let put = |dst: &mut [u8], x: usize, y: usize, v: i32| {
        st(dst, b + x as isize + y as isize * stride, v as u8);
    };
    put(dst, 2, 0, (tl + a0 * 2 + a1 + 2) >> 2);
    put(dst, 3, 0, (a0 + a1 * 2 + a2 + 2) >> 2);
    let v = (tl + l0 + 1) >> 1;
    put(dst, 0, 0, v);
    put(dst, 2, 1, v);
    put(dst, 1, 0, (a0 + tl * 2 + l0 + 2) >> 2);
    put(dst, 3, 1, (a0 + tl * 2 + l0 + 2) >> 2);
    let v = (l0 + l1 + 1) >> 1;
    put(dst, 0, 1, v);
    put(dst, 2, 2, v);
    let v = (tl + l0 * 2 + l1 + 2) >> 2;
    put(dst, 1, 1, v);
    put(dst, 3, 2, v);
    let v = (l1 + l2 + 1) >> 1;
    put(dst, 0, 2, v);
    put(dst, 2, 3, v);
    let v = (l0 + l1 * 2 + l2 + 2) >> 2;
    put(dst, 1, 2, v);
    put(dst, 3, 3, v);
    put(dst, 0, 3, (l2 + l3 + 1) >> 1);
    put(dst, 1, 3, (l1 + l2 * 2 + l3 + 2) >> 2);
}

macro_rules! def_hor_down {
    ($name:ident, $size:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            stride: isize,
            left: &[u8],
            top: &[u8],
        ) {
            let b = dst_base as isize;
            let mut v = [0u8; $size * 3 - 2];
            for i in 0..$size - 2 {
                v[i * 2] = ((i32::from(left[i + 1]) + i32::from(left[i]) + 1) >> 1) as u8;
                v[i * 2 + 1] = ((i32::from(left[i + 2])
                    + i32::from(left[i + 1]) * 2
                    + i32::from(left[i])
                    + 2)
                    >> 2) as u8;
                v[$size * 2 + i] = ((i32::from(t(top, i as isize - 1))
                    + i32::from(t(top, i as isize)) * 2
                    + i32::from(t(top, i as isize + 1))
                    + 2)
                    >> 2) as u8;
            }
            v[$size * 2 - 2] = ((i32::from(t(top, -1)) + i32::from(left[$size - 1]) + 1) >> 1)
                as u8;
            v[$size * 2 - 4] =
                ((i32::from(left[$size - 1]) + i32::from(left[$size - 2]) + 1) >> 1) as u8;
            v[$size * 2 - 1] = ((i32::from(t(top, 0))
                + i32::from(t(top, -1)) * 2
                + i32::from(left[$size - 1])
                + 2)
                >> 2) as u8;
            v[$size * 2 - 3] = ((i32::from(t(top, -1))
                + i32::from(left[$size - 1]) * 2
                + i32::from(left[$size - 2])
                + 2)
                >> 2) as u8;
            for j in 0..$size {
                let row = b + j as isize * stride;
                let off = $size * 2 - 2 - j * 2;
                for i in 0..$size {
                    st(dst, row + i as isize, v[off + i]);
                }
            }
        }
    };
}

def_hor_down!(hor_down_8x8_c, 8);
def_hor_down!(hor_down_16x16_c, 16);
def_hor_down!(hor_down_32x32_c, 32);

/// `vert_left_4x4_c`.
pub fn vert_left_4x4_c(
    dst: &mut [u8],
    dst_base: usize,
    stride: isize,
    _left: &[u8],
    top: &[u8],
) {
    let b = dst_base as isize;
    let a: [i32; 7] = std::array::from_fn(|i| i32::from(t(top, i as isize)));
    let put = |dst: &mut [u8], x: usize, y: usize, v: i32| {
        st(dst, b + x as isize + y as isize * stride, v as u8);
    };
    put(dst, 0, 0, (a[0] + a[1] + 1) >> 1);
    put(dst, 0, 1, (a[0] + a[1] * 2 + a[2] + 2) >> 2);
    let v = (a[1] + a[2] + 1) >> 1;
    put(dst, 1, 0, v);
    put(dst, 0, 2, v);
    let v = (a[1] + a[2] * 2 + a[3] + 2) >> 2;
    put(dst, 1, 1, v);
    put(dst, 0, 3, v);
    let v = (a[2] + a[3] + 1) >> 1;
    put(dst, 2, 0, v);
    put(dst, 1, 2, v);
    let v = (a[2] + a[3] * 2 + a[4] + 2) >> 2;
    put(dst, 2, 1, v);
    put(dst, 1, 3, v);
    let v = (a[3] + a[4] + 1) >> 1;
    put(dst, 3, 0, v);
    put(dst, 2, 2, v);
    let v = (a[3] + a[4] * 2 + a[5] + 2) >> 2;
    put(dst, 3, 1, v);
    put(dst, 2, 3, v);
    put(dst, 3, 2, (a[4] + a[5] + 1) >> 1);
    put(dst, 3, 3, (a[4] + a[5] * 2 + a[6] + 2) >> 2);
}

macro_rules! def_vert_left {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, _left: &[u8], top: &[u8]) {
            let b = dst_base as isize;
            let mut ve = [0u8; $size - 1];
            let mut vo = [0u8; $size - 1];
            for i in 0..$size - 2 {
                ve[i] = ((i32::from(t(top, i as isize))
                    + i32::from(t(top, i as isize + 1))
                    + 1)
                    >> 1) as u8;
                vo[i] = ((i32::from(t(top, i as isize))
                    + i32::from(t(top, i as isize + 1)) * 2
                    + i32::from(t(top, i as isize + 2))
                    + 2)
                    >> 2) as u8;
            }
            ve[$size - 2] = ((i32::from(t(top, $size as isize - 2))
                + i32::from(t(top, $size as isize - 1))
                + 1)
                >> 1) as u8;
            vo[$size - 2] = ((i32::from(t(top, $size as isize - 2))
                + i32::from(t(top, $size as isize - 1)) * 3
                + 2)
                >> 2) as u8;
            let fill = t(top, $size as isize - 1);
            for j in 0..$size / 2 {
                let n = $size - j - 1;
                let row = b + (j * 2) as isize * stride;
                for i in 0..n {
                    st(dst, row + i as isize, ve[j + i]);
                }
                for i in n..$size {
                    st(dst, row + i as isize, fill);
                }
                let row = b + (j * 2 + 1) as isize * stride;
                for i in 0..n {
                    st(dst, row + i as isize, vo[j + i]);
                }
                for i in n..$size {
                    st(dst, row + i as isize, fill);
                }
            }
        }
    };
}

def_vert_left!(vert_left_8x8_c, 8);
def_vert_left!(vert_left_16x16_c, 16);
def_vert_left!(vert_left_32x32_c, 32);

/// `hor_up_4x4_c`.
pub fn hor_up_4x4_c(
    dst: &mut [u8],
    dst_base: usize,
    stride: isize,
    left: &[u8],
    _top: &[u8],
) {
    let b = dst_base as isize;
    let (l0, l1, l2, l3) = (
        i32::from(left[0]),
        i32::from(left[1]),
        i32::from(left[2]),
        i32::from(left[3]),
    );
    let put = |dst: &mut [u8], x: usize, y: usize, v: i32| {
        st(dst, b + x as isize + y as isize * stride, v as u8);
    };
    put(dst, 0, 0, (l0 + l1 + 1) >> 1);
    put(dst, 1, 0, (l0 + l1 * 2 + l2 + 2) >> 2);
    let v = (l1 + l2 + 1) >> 1;
    put(dst, 0, 1, v);
    put(dst, 2, 0, v);
    let v = (l1 + l2 * 2 + l3 + 2) >> 2;
    put(dst, 1, 1, v);
    put(dst, 3, 0, v);
    let v = (l2 + l3 + 1) >> 1;
    put(dst, 0, 2, v);
    put(dst, 2, 1, v);
    let v = (l2 + l3 * 3 + 2) >> 2;
    put(dst, 1, 2, v);
    put(dst, 3, 1, v);
    put(dst, 0, 3, l3);
    put(dst, 1, 3, l3);
    put(dst, 2, 2, l3);
    put(dst, 2, 3, l3);
    put(dst, 3, 2, l3);
    put(dst, 3, 3, l3);
}

macro_rules! def_hor_up {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], dst_base: usize, stride: isize, left: &[u8], _top: &[u8]) {
            let b = dst_base as isize;
            let mut v = [0u8; $size * 2 - 2];
            for i in 0..$size - 2 {
                v[i * 2] = ((i32::from(left[i]) + i32::from(left[i + 1]) + 1) >> 1) as u8;
                v[i * 2 + 1] = ((i32::from(left[i])
                    + i32::from(left[i + 1]) * 2
                    + i32::from(left[i + 2])
                    + 2)
                    >> 2) as u8;
            }
            v[$size * 2 - 4] =
                ((i32::from(left[$size - 2]) + i32::from(left[$size - 1]) + 1) >> 1) as u8;
            v[$size * 2 - 3] = ((i32::from(left[$size - 2])
                + i32::from(left[$size - 1]) * 3
                + 2)
                >> 2) as u8;
            for j in 0..$size / 2 {
                let row = b + j as isize * stride;
                for i in 0..$size {
                    st(dst, row + i as isize, v[j * 2 + i]);
                }
            }
            for j in $size / 2..$size {
                let row = b + j as isize * stride;
                let n = $size * 2 - 2 - j * 2;
                for i in 0..n {
                    st(dst, row + i as isize, v[j * 2 + i]);
                }
                let fill = left[$size - 1];
                for i in n..$size {
                    st(dst, row + i as isize, fill);
                }
            }
        }
    };
}

def_hor_up!(hor_up_8x8_c, 8);
def_hor_up!(hor_up_16x16_c, 16);
def_hor_up!(hor_up_32x32_c, 32);

// ============================================================================
// Inverse transforms (vp9dsp_template.c, BIT_DEPTH == 8, dctint = int,
// dctcoef = int16_t)
//
// The 1-D passes read `in[x * stride]` (sign-extended i16) and write `out[x]`
// (truncated to i16).  `pass` is 0 for the first (column) pass and 1 for the
// second (row) pass; only iwht4_1d uses it.
// ============================================================================

/// `idct4_1d`.
fn idct4_1d(inp: &[i16], stride: usize, out: &mut [i16], _pass: i32) {
    let i0 = i32::from(inp[0 * stride]);
    let i1 = i32::from(inp[1 * stride]);
    let i2 = i32::from(inp[2 * stride]);
    let i3 = i32::from(inp[3 * stride]);
    let t0 = ((i0 + i2) * 11585 + (1 << 13)) >> 14;
    let t1 = ((i0 - i2) * 11585 + (1 << 13)) >> 14;
    let t2 = (i1 * 6270 - i3 * 15137 + (1 << 13)) >> 14;
    let t3 = (i1 * 15137 + i3 * 6270 + (1 << 13)) >> 14;
    out[0] = (t0 + t3) as i16;
    out[1] = (t1 + t2) as i16;
    out[2] = (t1 - t2) as i16;
    out[3] = (t0 - t3) as i16;
}

/// `iadst4_1d`.
fn iadst4_1d(inp: &[i16], stride: usize, out: &mut [i16], _pass: i32) {
    let i0 = i32::from(inp[0 * stride]);
    let i1 = i32::from(inp[1 * stride]);
    let i2 = i32::from(inp[2 * stride]);
    let i3 = i32::from(inp[3 * stride]);
    let t0 = 5283 * i0 + 15212 * i2 + 9929 * i3;
    let t1 = 9929 * i0 - 5283 * i2 - 15212 * i3;
    let t2 = 13377 * (i0 - i2 + i3);
    let t3 = 13377 * i1;
    out[0] = ((t0 + t3 + (1 << 13)) >> 14) as i16;
    out[1] = ((t1 + t3 + (1 << 13)) >> 14) as i16;
    out[2] = ((t2 + (1 << 13)) >> 14) as i16;
    out[3] = ((t0 + t1 - t3 + (1 << 13)) >> 14) as i16;
}

/// `idct8_1d`.
fn idct8_1d(inp: &[i16], stride: usize, out: &mut [i16], _pass: i32) {
    let i: [i32; 8] = std::array::from_fn(|k| i32::from(inp[k * stride]));
    let t0a = ((i[0] + i[4]) * 11585 + (1 << 13)) >> 14;
    let t1a = ((i[0] - i[4]) * 11585 + (1 << 13)) >> 14;
    let t2a = (i[2] * 6270 - i[6] * 15137 + (1 << 13)) >> 14;
    let t3a = (i[2] * 15137 + i[6] * 6270 + (1 << 13)) >> 14;
    let t4a = (i[1] * 3196 - i[7] * 16069 + (1 << 13)) >> 14;
    let t5a = (i[5] * 13623 - i[3] * 9102 + (1 << 13)) >> 14;
    let t6a = (i[5] * 9102 + i[3] * 13623 + (1 << 13)) >> 14;
    let t7a = (i[1] * 16069 + i[7] * 3196 + (1 << 13)) >> 14;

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

    out[0] = (t0 + t7) as i16;
    out[1] = (t1 + t6) as i16;
    out[2] = (t2 + t5) as i16;
    out[3] = (t3 + t4) as i16;
    out[4] = (t3 - t4) as i16;
    out[5] = (t2 - t5) as i16;
    out[6] = (t1 - t6) as i16;
    out[7] = (t0 - t7) as i16;
}

/// `iadst8_1d` (second stage uses the C `U`-suffixed unsigned arithmetic).
fn iadst8_1d(inp: &[i16], stride: usize, out: &mut [i16], _pass: i32) {
    let i: [i32; 8] = std::array::from_fn(|k| i32::from(inp[k * stride]));
    let t0a = 16305 * i[7] + 1606 * i[0];
    let t1a = 1606 * i[7] - 16305 * i[0];
    let t2a = 14449 * i[5] + 7723 * i[2];
    let t3a = 7723 * i[5] - 14449 * i[2];
    let t4a = 10394 * i[3] + 12665 * i[4];
    let t5a = 12665 * i[3] - 10394 * i[4];
    let t6a = 4756 * i[1] + 15679 * i[6];
    let t7a = 15679 * i[1] - 4756 * i[6];

    let t0 = (t0a + t4a + (1 << 13)) >> 14;
    let t1 = (t1a + t5a + (1 << 13)) >> 14;
    let t2 = (t2a + t6a + (1 << 13)) >> 14;
    let t3 = (t3a + t7a + (1 << 13)) >> 14;
    let t4 = (t0a - t4a + (1 << 13)) >> 14;
    let t5 = (t1a - t5a + (1 << 13)) >> 14;
    let t6 = (t2a - t6a + (1 << 13)) >> 14;
    let t7 = (t3a - t7a + (1 << 13)) >> 14;

    let t4a = umul(t4, 15137).wrapping_add(umul(t5, 6270));
    let t5a = umul(t4, 6270).wrapping_sub(umul(t5, 15137));
    let t6a = umul(t7, 15137).wrapping_sub(umul(t6, 6270));
    let t7a = umul(t7, 6270).wrapping_add(umul(t6, 15137));

    out[0] = (t0 + t2) as i16;
    out[7] = (-(t1 + t3)) as i16;
    let t2 = t0 - t2;
    let t3 = t1 - t3;

    out[1] = (-ushr14((1u32 << 13).wrapping_add(t4a).wrapping_add(t6a))) as i16;
    out[6] = ushr14((1u32 << 13).wrapping_add(t5a).wrapping_add(t7a)) as i16;
    let t6 = ushr14((1u32 << 13).wrapping_add(t4a).wrapping_sub(t6a));
    let t7 = ushr14((1u32 << 13).wrapping_add(t5a).wrapping_sub(t7a));

    out[3] = (-ushr14(umul(t2 + t3, 11585).wrapping_add(1 << 13))) as i16;
    out[4] = ushr14(umul(t2 - t3, 11585).wrapping_add(1 << 13)) as i16;
    out[2] = ushr14(umul(t6 + t7, 11585).wrapping_add(1 << 13)) as i16;
    out[5] = (-ushr14(umul(t6 - t7, 11585).wrapping_add(1 << 13))) as i16;
}

/// `idct16_1d` (C `U`-suffixed unsigned arithmetic throughout).
fn idct16_1d(inp: &[i16], stride: usize, out: &mut [i16], _pass: i32) {
    let i: [i32; 16] = std::array::from_fn(|k| i32::from(inp[k * stride]));

    let t0a = ushr14(umul(i[0] + i[8], 11585).wrapping_add(1 << 13));
    let t1a = ushr14(umul(i[0] - i[8], 11585).wrapping_add(1 << 13));
    let t2a = ushr14(umul(i[4], 6270).wrapping_sub(umul(i[12], 15137)).wrapping_add(1 << 13));
    let t3a = ushr14(umul(i[4], 15137).wrapping_add(umul(i[12], 6270)).wrapping_add(1 << 13));
    let t4a = ushr14(umul(i[2], 3196).wrapping_sub(umul(i[14], 16069)).wrapping_add(1 << 13));
    let t7a = ushr14(umul(i[2], 16069).wrapping_add(umul(i[14], 3196)).wrapping_add(1 << 13));
    let t5a = ushr14(umul(i[10], 13623).wrapping_sub(umul(i[6], 9102)).wrapping_add(1 << 13));
    let t6a = ushr14(umul(i[10], 9102).wrapping_add(umul(i[6], 13623)).wrapping_add(1 << 13));
    let t8a = ushr14(umul(i[1], 1606).wrapping_sub(umul(i[15], 16305)).wrapping_add(1 << 13));
    let t15a = ushr14(umul(i[1], 16305).wrapping_add(umul(i[15], 1606)).wrapping_add(1 << 13));
    let t9a = ushr14(umul(i[9], 12665).wrapping_sub(umul(i[7], 10394)).wrapping_add(1 << 13));
    let t14a = ushr14(umul(i[9], 10394).wrapping_add(umul(i[7], 12665)).wrapping_add(1 << 13));
    let t10a = ushr14(umul(i[5], 7723).wrapping_sub(umul(i[11], 14449)).wrapping_add(1 << 13));
    let t13a = ushr14(umul(i[5], 14449).wrapping_add(umul(i[11], 7723)).wrapping_add(1 << 13));
    let t11a = ushr14(umul(i[13], 15679).wrapping_sub(umul(i[3], 4756)).wrapping_add(1 << 13));
    let t12a = ushr14(umul(i[13], 4756).wrapping_add(umul(i[3], 15679)).wrapping_add(1 << 13));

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

    let t5a = ushr14(umul(t6 - t5, 11585).wrapping_add(1 << 13));
    let t6a = ushr14(umul(t6 + t5, 11585).wrapping_add(1 << 13));
    let t9a = ushr14(umul(t14, 6270).wrapping_sub(umul(t9, 15137)).wrapping_add(1 << 13));
    let t14a = ushr14(umul(t14, 15137).wrapping_add(umul(t9, 6270)).wrapping_add(1 << 13));
    let t10a = ushr14(umul(t13, 15137).wrapping_add(umul(t10, 6270)).wrapping_neg().wrapping_add(1 << 13));
    let t13a = ushr14(umul(t13, 6270).wrapping_sub(umul(t10, 15137)).wrapping_add(1 << 13));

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

    let t10a = ushr14(umul(t13 - t10, 11585).wrapping_add(1 << 13));
    let t13a = ushr14(umul(t13 + t10, 11585).wrapping_add(1 << 13));
    let t11 = ushr14(umul(t12a - t11a, 11585).wrapping_add(1 << 13));
    let t12 = ushr14(umul(t12a + t11a, 11585).wrapping_add(1 << 13));

    out[0] = (t0a + t15a) as i16;
    out[1] = (t1a + t14) as i16;
    out[2] = (t2a + t13a) as i16;
    out[3] = (t3a + t12) as i16;
    out[4] = (t4 + t11) as i16;
    out[5] = (t5 + t10a) as i16;
    out[6] = (t6 + t9) as i16;
    out[7] = (t7 + t8a) as i16;
    out[8] = (t7 - t8a) as i16;
    out[9] = (t6 - t9) as i16;
    out[10] = (t5 - t10a) as i16;
    out[11] = (t4 - t11) as i16;
    out[12] = (t3a - t12) as i16;
    out[13] = (t2a - t13a) as i16;
    out[14] = (t1a - t14) as i16;
    out[15] = (t0a - t15a) as i16;
}

/// `iadst16_1d` (C `U`-suffixed unsigned arithmetic throughout).
///
/// All `t*` variables are `dctint` (i32) exactly like the C; the `U`-suffixed
/// products are evaluated in u32 and converted back (two's complement) on
/// assignment.
fn iadst16_1d(inp: &[i16], stride: usize, out: &mut [i16], _pass: i32) {
    let i: [i32; 16] = std::array::from_fn(|k| i32::from(inp[k * stride]));

    let mut t0 = (umul(i[15], 16364).wrapping_add(umul(i[0], 804))) as i32;
    let mut t1 = (umul(i[15], 804).wrapping_sub(umul(i[0], 16364))) as i32;
    let mut t2 = (umul(i[13], 15893).wrapping_add(umul(i[2], 3981))) as i32;
    let mut t3 = (umul(i[13], 3981).wrapping_sub(umul(i[2], 15893))) as i32;
    let mut t4 = (umul(i[11], 14811).wrapping_add(umul(i[4], 7005))) as i32;
    let mut t5 = (umul(i[11], 7005).wrapping_sub(umul(i[4], 14811))) as i32;
    let mut t6 = (umul(i[9], 13160).wrapping_add(umul(i[6], 9760))) as i32;
    let mut t7 = (umul(i[9], 9760).wrapping_sub(umul(i[6], 13160))) as i32;
    let mut t8 = (umul(i[7], 11003).wrapping_add(umul(i[8], 12140))) as i32;
    let mut t9 = (umul(i[7], 12140).wrapping_sub(umul(i[8], 11003))) as i32;
    let mut t10 = (umul(i[5], 8423).wrapping_add(umul(i[10], 14053))) as i32;
    let mut t11 = (umul(i[5], 14053).wrapping_sub(umul(i[10], 8423))) as i32;
    let mut t12 = (umul(i[3], 5520).wrapping_add(umul(i[12], 15426))) as i32;
    let mut t13 = (umul(i[3], 15426).wrapping_sub(umul(i[12], 5520))) as i32;
    let mut t14 = (umul(i[1], 2404).wrapping_add(umul(i[14], 16207))) as i32;
    let mut t15 = (umul(i[1], 16207).wrapping_sub(umul(i[14], 2404))) as i32;

    let t0a = ushr14((1u32 << 13).wrapping_add(t0 as u32).wrapping_add(t8 as u32));
    let t1a = ushr14((1u32 << 13).wrapping_add(t1 as u32).wrapping_add(t9 as u32));
    let t2a = ushr14((1u32 << 13).wrapping_add(t2 as u32).wrapping_add(t10 as u32));
    let t3a = ushr14((1u32 << 13).wrapping_add(t3 as u32).wrapping_add(t11 as u32));
    let mut t4a = ushr14((1u32 << 13).wrapping_add(t4 as u32).wrapping_add(t12 as u32));
    let mut t5a = ushr14((1u32 << 13).wrapping_add(t5 as u32).wrapping_add(t13 as u32));
    let mut t6a = ushr14((1u32 << 13).wrapping_add(t6 as u32).wrapping_add(t14 as u32));
    let mut t7a = ushr14((1u32 << 13).wrapping_add(t7 as u32).wrapping_add(t15 as u32));
    let mut t8a = ushr14((1u32 << 13).wrapping_add(t0 as u32).wrapping_sub(t8 as u32));
    let mut t9a = ushr14((1u32 << 13).wrapping_add(t1 as u32).wrapping_sub(t9 as u32));
    let mut t10a = ushr14((1u32 << 13).wrapping_add(t2 as u32).wrapping_sub(t10 as u32));
    let mut t11a = ushr14((1u32 << 13).wrapping_add(t3 as u32).wrapping_sub(t11 as u32));
    let mut t12a = ushr14((1u32 << 13).wrapping_add(t4 as u32).wrapping_sub(t12 as u32));
    let mut t13a = ushr14((1u32 << 13).wrapping_add(t5 as u32).wrapping_sub(t13 as u32));
    let mut t14a = ushr14((1u32 << 13).wrapping_add(t6 as u32).wrapping_sub(t14 as u32));
    let mut t15a = ushr14((1u32 << 13).wrapping_add(t7 as u32).wrapping_sub(t15 as u32));

    t8 = (umul(t8a, 16069).wrapping_add(umul(t9a, 3196))) as i32;
    t9 = (umul(t8a, 3196).wrapping_sub(umul(t9a, 16069))) as i32;
    t10 = (umul(t10a, 9102).wrapping_add(umul(t11a, 13623))) as i32;
    t11 = (umul(t10a, 13623).wrapping_sub(umul(t11a, 9102))) as i32;
    t12 = (umul(t13a, 16069).wrapping_sub(umul(t12a, 3196))) as i32;
    t13 = (umul(t13a, 3196).wrapping_add(umul(t12a, 16069))) as i32;
    t14 = (umul(t15a, 9102).wrapping_sub(umul(t14a, 13623))) as i32;
    t15 = (umul(t15a, 13623).wrapping_add(umul(t14a, 9102))) as i32;

    t0 = t0a.wrapping_add(t4a);
    t1 = t1a.wrapping_add(t5a);
    t2 = t2a.wrapping_add(t6a);
    t3 = t3a.wrapping_add(t7a);
    t4 = t0a.wrapping_sub(t4a);
    t5 = t1a.wrapping_sub(t5a);
    t6 = t2a.wrapping_sub(t6a);
    t7 = t3a.wrapping_sub(t7a);
    t8a = ushr14((1u32 << 13).wrapping_add(t8 as u32).wrapping_add(t12 as u32));
    t9a = ushr14((1u32 << 13).wrapping_add(t9 as u32).wrapping_add(t13 as u32));
    t10a = ushr14((1u32 << 13).wrapping_add(t10 as u32).wrapping_add(t14 as u32));
    t11a = ushr14((1u32 << 13).wrapping_add(t11 as u32).wrapping_add(t15 as u32));
    t12a = ushr14((1u32 << 13).wrapping_add(t8 as u32).wrapping_sub(t12 as u32));
    t13a = ushr14((1u32 << 13).wrapping_add(t9 as u32).wrapping_sub(t13 as u32));
    t14a = ushr14((1u32 << 13).wrapping_add(t10 as u32).wrapping_sub(t14 as u32));
    t15a = ushr14((1u32 << 13).wrapping_add(t11 as u32).wrapping_sub(t15 as u32));

    t4a = (umul(t4, 15137).wrapping_add(umul(t5, 6270))) as i32;
    t5a = (umul(t4, 6270).wrapping_sub(umul(t5, 15137))) as i32;
    t6a = (umul(t7, 15137).wrapping_sub(umul(t6, 6270))) as i32;
    t7a = (umul(t7, 6270).wrapping_add(umul(t6, 15137))) as i32;
    t12 = (umul(t12a, 15137).wrapping_add(umul(t13a, 6270))) as i32;
    t13 = (umul(t12a, 6270).wrapping_sub(umul(t13a, 15137))) as i32;
    t14 = (umul(t15a, 15137).wrapping_sub(umul(t14a, 6270))) as i32;
    t15 = (umul(t15a, 6270).wrapping_add(umul(t14a, 15137))) as i32;

    out[0] = (t0 + t2) as i16;
    out[15] = (-(t1 + t3)) as i16;
    let t2a = t0 - t2;
    let t3a = t1 - t3;
    out[3] = (-ushr14((1u32 << 13).wrapping_add(t4a as u32).wrapping_add(t6a as u32))) as i16;
    out[12] = ushr14((1u32 << 13).wrapping_add(t5a as u32).wrapping_add(t7a as u32)) as i16;
    let t6 = ushr14((1u32 << 13).wrapping_add(t4a as u32).wrapping_sub(t6a as u32));
    let t7 = ushr14((1u32 << 13).wrapping_add(t5a as u32).wrapping_sub(t7a as u32));
    out[1] = (-(t8a + t10a)) as i16;
    out[14] = (t9a + t11a) as i16;
    let t10 = t8a - t10a;
    let t11 = t9a - t11a;
    out[2] = ushr14((1u32 << 13).wrapping_add(t12 as u32).wrapping_add(t14 as u32)) as i16;
    out[13] = (-ushr14((1u32 << 13).wrapping_add(t13 as u32).wrapping_add(t15 as u32))) as i16;
    let t14a = ushr14((1u32 << 13).wrapping_add(t12 as u32).wrapping_sub(t14 as u32));
    let t15a = ushr14((1u32 << 13).wrapping_add(t13 as u32).wrapping_sub(t15 as u32));

    out[7] = ushr14(umul(-(t2a + t3a), 11585).wrapping_add(1 << 13)) as i16;
    out[8] = ushr14(umul(t2a - t3a, 11585).wrapping_add(1 << 13)) as i16;
    out[4] = ushr14(umul(t7 + t6, 11585).wrapping_add(1 << 13)) as i16;
    out[11] = ushr14(umul(t7 - t6, 11585).wrapping_add(1 << 13)) as i16;
    out[6] = ushr14(umul(t11 + t10, 11585).wrapping_add(1 << 13)) as i16;
    out[9] = ushr14(umul(t11 - t10, 11585).wrapping_add(1 << 13)) as i16;
    out[5] = ushr14(umul(-(t14a + t15a), 11585).wrapping_add(1 << 13)) as i16;
    out[10] = ushr14(umul(t14a - t15a, 11585).wrapping_add(1 << 13)) as i16;
}

/// `idct32_1d` (C `U`-suffixed unsigned arithmetic throughout).
fn idct32_1d(inp: &[i16], stride: usize, out: &mut [i16], _pass: i32) {
    let i: [i32; 32] = std::array::from_fn(|k| i32::from(inp[k * stride]));

    let t0a = ushr14(umul(i[0] + i[16], 11585).wrapping_add(1 << 13));
    let t1a = ushr14(umul(i[0] - i[16], 11585).wrapping_add(1 << 13));
    let t2a = ushr14(umul(i[8], 6270).wrapping_sub(umul(i[24], 15137)).wrapping_add(1 << 13));
    let t3a = ushr14(umul(i[8], 15137).wrapping_add(umul(i[24], 6270)).wrapping_add(1 << 13));
    let t4a = ushr14(umul(i[4], 3196).wrapping_sub(umul(i[28], 16069)).wrapping_add(1 << 13));
    let t7a = ushr14(umul(i[4], 16069).wrapping_add(umul(i[28], 3196)).wrapping_add(1 << 13));
    let t5a = ushr14(umul(i[20], 13623).wrapping_sub(umul(i[12], 9102)).wrapping_add(1 << 13));
    let t6a = ushr14(umul(i[20], 9102).wrapping_add(umul(i[12], 13623)).wrapping_add(1 << 13));
    let t8a = ushr14(umul(i[2], 1606).wrapping_sub(umul(i[30], 16305)).wrapping_add(1 << 13));
    let t15a = ushr14(umul(i[2], 16305).wrapping_add(umul(i[30], 1606)).wrapping_add(1 << 13));
    let t9a = ushr14(umul(i[18], 12665).wrapping_sub(umul(i[14], 10394)).wrapping_add(1 << 13));
    let t14a = ushr14(umul(i[18], 10394).wrapping_add(umul(i[14], 12665)).wrapping_add(1 << 13));
    let t10a = ushr14(umul(i[10], 7723).wrapping_sub(umul(i[22], 14449)).wrapping_add(1 << 13));
    let t13a = ushr14(umul(i[10], 14449).wrapping_add(umul(i[22], 7723)).wrapping_add(1 << 13));
    let t11a = ushr14(umul(i[26], 15679).wrapping_sub(umul(i[6], 4756)).wrapping_add(1 << 13));
    let t12a = ushr14(umul(i[26], 4756).wrapping_add(umul(i[6], 15679)).wrapping_add(1 << 13));
    let t16a = ushr14(umul(i[1], 804).wrapping_sub(umul(i[31], 16364)).wrapping_add(1 << 13));
    let t31a = ushr14(umul(i[1], 16364).wrapping_add(umul(i[31], 804)).wrapping_add(1 << 13));
    let t17a = ushr14(umul(i[17], 12140).wrapping_sub(umul(i[15], 11003)).wrapping_add(1 << 13));
    let t30a = ushr14(umul(i[17], 11003).wrapping_add(umul(i[15], 12140)).wrapping_add(1 << 13));
    let t18a = ushr14(umul(i[9], 7005).wrapping_sub(umul(i[23], 14811)).wrapping_add(1 << 13));
    let t29a = ushr14(umul(i[9], 14811).wrapping_add(umul(i[23], 7005)).wrapping_add(1 << 13));
    let t19a = ushr14(umul(i[25], 15426).wrapping_sub(umul(i[7], 5520)).wrapping_add(1 << 13));
    let t28a = ushr14(umul(i[25], 5520).wrapping_add(umul(i[7], 15426)).wrapping_add(1 << 13));
    let t20a = ushr14(umul(i[5], 3981).wrapping_sub(umul(i[27], 15893)).wrapping_add(1 << 13));
    let t27a = ushr14(umul(i[5], 15893).wrapping_add(umul(i[27], 3981)).wrapping_add(1 << 13));
    let t21a = ushr14(umul(i[21], 14053).wrapping_sub(umul(i[11], 8423)).wrapping_add(1 << 13));
    let t26a = ushr14(umul(i[21], 8423).wrapping_add(umul(i[11], 14053)).wrapping_add(1 << 13));
    let t22a = ushr14(umul(i[13], 9760).wrapping_sub(umul(i[19], 13160)).wrapping_add(1 << 13));
    let t25a = ushr14(umul(i[13], 13160).wrapping_add(umul(i[19], 9760)).wrapping_add(1 << 13));
    let t23a = ushr14(umul(i[29], 16207).wrapping_sub(umul(i[3], 2404)).wrapping_add(1 << 13));
    let t24a = ushr14(umul(i[29], 2404).wrapping_add(umul(i[3], 16207)).wrapping_add(1 << 13));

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

    let t5a = ushr14(umul(t6 - t5, 11585).wrapping_add(1 << 13));
    let t6a = ushr14(umul(t6 + t5, 11585).wrapping_add(1 << 13));
    let t9a = ushr14(umul(t14, 6270).wrapping_sub(umul(t9, 15137)).wrapping_add(1 << 13));
    let t14a = ushr14(umul(t14, 15137).wrapping_add(umul(t9, 6270)).wrapping_add(1 << 13));
    let t10a = ushr14(umul(t13, 15137).wrapping_add(umul(t10, 6270)).wrapping_neg().wrapping_add(1 << 13));
    let t13a = ushr14(umul(t13, 6270).wrapping_sub(umul(t10, 15137)).wrapping_add(1 << 13));
    let t17a = ushr14(umul(t30, 3196).wrapping_sub(umul(t17, 16069)).wrapping_add(1 << 13));
    let t30a = ushr14(umul(t30, 16069).wrapping_add(umul(t17, 3196)).wrapping_add(1 << 13));
    let t18a = ushr14(umul(t29, 16069).wrapping_add(umul(t18, 3196)).wrapping_neg().wrapping_add(1 << 13));
    let t29a = ushr14(umul(t29, 3196).wrapping_sub(umul(t18, 16069)).wrapping_add(1 << 13));
    let t21a = ushr14(umul(t26, 13623).wrapping_sub(umul(t21, 9102)).wrapping_add(1 << 13));
    let t26a = ushr14(umul(t26, 9102).wrapping_add(umul(t21, 13623)).wrapping_add(1 << 13));
    let t22a = ushr14(umul(t25, 9102).wrapping_add(umul(t22, 13623)).wrapping_neg().wrapping_add(1 << 13));
    let t25a = ushr14(umul(t25, 13623).wrapping_sub(umul(t22, 9102)).wrapping_add(1 << 13));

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

    let t10a = ushr14(umul(t13 - t10, 11585).wrapping_add(1 << 13));
    let t13a = ushr14(umul(t13 + t10, 11585).wrapping_add(1 << 13));
    let t11 = ushr14(umul(t12a - t11a, 11585).wrapping_add(1 << 13));
    let t12 = ushr14(umul(t12a + t11a, 11585).wrapping_add(1 << 13));
    let t18a = ushr14(umul(t29, 6270).wrapping_sub(umul(t18, 15137)).wrapping_add(1 << 13));
    let t29a = ushr14(umul(t29, 15137).wrapping_add(umul(t18, 6270)).wrapping_add(1 << 13));
    let t19 = ushr14(umul(t28a, 6270).wrapping_sub(umul(t19a, 15137)).wrapping_add(1 << 13));
    let t28 = ushr14(umul(t28a, 15137).wrapping_add(umul(t19a, 6270)).wrapping_add(1 << 13));
    let t20 = ushr14(umul(t27a, 15137).wrapping_add(umul(t20a, 6270)).wrapping_neg().wrapping_add(1 << 13));
    let t27 = ushr14(umul(t27a, 6270).wrapping_sub(umul(t20a, 15137)).wrapping_add(1 << 13));
    let t21a = ushr14(umul(t26, 15137).wrapping_add(umul(t21, 6270)).wrapping_neg().wrapping_add(1 << 13));
    let t26a = ushr14(umul(t26, 6270).wrapping_sub(umul(t21, 15137)).wrapping_add(1 << 13));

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

    let t20 = ushr14(umul(t27a - t20a, 11585).wrapping_add(1 << 13));
    let t27 = ushr14(umul(t27a + t20a, 11585).wrapping_add(1 << 13));
    let t21a = ushr14(umul(t26 - t21, 11585).wrapping_add(1 << 13));
    let t26a = ushr14(umul(t26 + t21, 11585).wrapping_add(1 << 13));
    let t22 = ushr14(umul(t25a - t22a, 11585).wrapping_add(1 << 13));
    let t25 = ushr14(umul(t25a + t22a, 11585).wrapping_add(1 << 13));
    let t23a = ushr14(umul(t24 - t23, 11585).wrapping_add(1 << 13));
    let t24a = ushr14(umul(t24 + t23, 11585).wrapping_add(1 << 13));

    out[0] = (t0 + t31) as i16;
    out[1] = (t1 + t30a) as i16;
    out[2] = (t2 + t29) as i16;
    out[3] = (t3 + t28a) as i16;
    out[4] = (t4 + t27) as i16;
    out[5] = (t5a + t26a) as i16;
    out[6] = (t6a + t25) as i16;
    out[7] = (t7 + t24a) as i16;
    out[8] = (t8 + t23a) as i16;
    out[9] = (t9a + t22) as i16;
    out[10] = (t10 + t21a) as i16;
    out[11] = (t11a + t20) as i16;
    out[12] = (t12a + t19a) as i16;
    out[13] = (t13 + t18) as i16;
    out[14] = (t14a + t17a) as i16;
    out[15] = (t15 + t16) as i16;
    out[16] = (t15 - t16) as i16;
    out[17] = (t14a - t17a) as i16;
    out[18] = (t13 - t18) as i16;
    out[19] = (t12a - t19a) as i16;
    out[20] = (t11a - t20) as i16;
    out[21] = (t10 - t21a) as i16;
    out[22] = (t9a - t22) as i16;
    out[23] = (t8 - t23a) as i16;
    out[24] = (t7 - t24a) as i16;
    out[25] = (t6a - t25) as i16;
    out[26] = (t5a - t26a) as i16;
    out[27] = (t4 - t27) as i16;
    out[28] = (t3 - t28a) as i16;
    out[29] = (t2 - t29) as i16;
    out[30] = (t1 - t30a) as i16;
    out[31] = (t0 - t31) as i16;
}

/// `iwht4_1d` (the lossless WHT; `pass == 0` shifts the inputs right by 2).
fn iwht4_1d(inp: &[i16], stride: usize, out: &mut [i16], pass: i32) {
    let (mut t0, mut t1, mut t2, mut t3) = if pass == 0 {
        (
            i32::from(inp[0 * stride]) >> 2,
            i32::from(inp[3 * stride]) >> 2,
            i32::from(inp[1 * stride]) >> 2,
            i32::from(inp[2 * stride]) >> 2,
        )
    } else {
        (
            i32::from(inp[0 * stride]),
            i32::from(inp[3 * stride]),
            i32::from(inp[1 * stride]),
            i32::from(inp[2 * stride]),
        )
    };
    t0 += t2;
    t3 -= t1;
    let t4 = (t0 - t3) >> 1;
    t1 = t4 - t1;
    t2 = t4 - t2;
    t0 -= t1;
    t3 += t2;
    out[0] = t0 as i16;
    out[1] = t1 as i16;
    out[2] = t2 as i16;
    out[3] = t3 as i16;
}

/// `itxfm_wrapper(type_a, type_b, sz, bits, has_dconly)`.
macro_rules! itxfm_wrapper {
    ($name:ident, $ta:ident, $tb:ident, $sz:expr, $bits:expr, $dconly:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            stride: isize,
            block: &mut [i16],
            eob: i32,
        ) {
            let sz = $sz;
            let b = dst_base as isize;
            if $dconly && eob == 1 {
                // const int t = ((((dctint)block[0] * 11585 + (1<<13)) >> 14)
                //                * 11585 + (1<<13)) >> 14;
                let t = (((i32::from(block[0]) * 11585 + (1 << 13)) >> 14) * 11585
                    + (1 << 13))
                    >> 14;
                block[0] = 0;
                for i in 0..sz {
                    for j in 0..sz {
                        let add = if $bits != 0 {
                            ((t as u32).wrapping_add(1u32 << ($bits as u32 - 1)) as i32)
                                >> ($bits as u32)
                        } else {
                            t
                        };
                        let off = b + i as isize + j as isize * stride;
                        st(dst, off, clip_pixel(i32::from(ld(dst, off)) + add));
                    }
                }
                return;
            }

            let mut tmp = [0i16; $sz * $sz];
            let mut out = [0i16; $sz];
            for i in 0..sz {
                $ta(&block[i..], sz, &mut tmp[i * sz..i * sz + sz], 0);
            }
            for coef in block.iter_mut().take(sz * sz) {
                *coef = 0;
            }
            for i in 0..sz {
                $tb(&tmp[i..], sz, &mut out[..sz], 1);
                for j in 0..sz {
                    let add = if $bits != 0 {
                        ((i32::from(out[j]) as u32).wrapping_add(1u32 << ($bits as u32 - 1))
                            as i32)
                            >> ($bits as u32)
                    } else {
                        i32::from(out[j])
                    };
                    let off = b + i as isize + j as isize * stride;
                    st(dst, off, clip_pixel(i32::from(ld(dst, off)) + add));
                }
            }
        }
    };
}

itxfm_wrapper!(idct_idct_4x4_add_c, idct4_1d, idct4_1d, 4, 4, true);
itxfm_wrapper!(iadst_idct_4x4_add_c, iadst4_1d, idct4_1d, 4, 4, false);
itxfm_wrapper!(idct_iadst_4x4_add_c, idct4_1d, iadst4_1d, 4, 4, false);
itxfm_wrapper!(iadst_iadst_4x4_add_c, iadst4_1d, iadst4_1d, 4, 4, false);

itxfm_wrapper!(idct_idct_8x8_add_c, idct8_1d, idct8_1d, 8, 5, true);
itxfm_wrapper!(iadst_idct_8x8_add_c, iadst8_1d, idct8_1d, 8, 5, false);
itxfm_wrapper!(idct_iadst_8x8_add_c, idct8_1d, iadst8_1d, 8, 5, false);
itxfm_wrapper!(iadst_iadst_8x8_add_c, iadst8_1d, iadst8_1d, 8, 5, false);

itxfm_wrapper!(idct_idct_16x16_add_c, idct16_1d, idct16_1d, 16, 6, true);
itxfm_wrapper!(iadst_idct_16x16_add_c, iadst16_1d, idct16_1d, 16, 6, false);
itxfm_wrapper!(idct_iadst_16x16_add_c, idct16_1d, iadst16_1d, 16, 6, false);
itxfm_wrapper!(iadst_iadst_16x16_add_c, iadst16_1d, iadst16_1d, 16, 6, false);

itxfm_wrapper!(idct_idct_32x32_add_c, idct32_1d, idct32_1d, 32, 6, true);

itxfm_wrapper!(iwht_iwht_4x4_add_c, iwht4_1d, iwht4_1d, 4, 0, false);

// ============================================================================
// Loop filter (vp9dsp_template.c, BIT_DEPTH == 8)
// ============================================================================

/// `loop_filter()`: `base` is the byte index of `q0`, `stridea` advances one
/// filtered line (or pixel) per iteration, `strideb` steps across the edge.
#[allow(clippy::too_many_arguments)]
fn loop_filter(
    dst: &mut [u8],
    base: isize,
    e: i32,
    i: i32,
    h: i32,
    stridea: isize,
    strideb: isize,
    wd: usize,
) {
    // F = 1 << (BIT_DEPTH - 8) = 1; E/I/H are not shifted for 8-bit.
    for n in 0..8 {
        let o = base + n as isize * stridea;
        let p3 = i32::from(ld(dst, o - 4 * strideb));
        let p2 = i32::from(ld(dst, o - 3 * strideb));
        let p1 = i32::from(ld(dst, o - 2 * strideb));
        let p0 = i32::from(ld(dst, o - strideb));
        let q0 = i32::from(ld(dst, o));
        let q1 = i32::from(ld(dst, o + strideb));
        let q2 = i32::from(ld(dst, o + 2 * strideb));
        let q3 = i32::from(ld(dst, o + 3 * strideb));

        let fm = (p3 - p2).abs() <= i
            && (p2 - p1).abs() <= i
            && (p1 - p0).abs() <= i
            && (q1 - q0).abs() <= i
            && (q2 - q1).abs() <= i
            && (q3 - q2).abs() <= i
            && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= e;
        if !fm {
            continue;
        }

        let mut flat8out = false;
        let mut flat8in = false;
        let mut p4 = 0;
        let mut p5 = 0;
        let mut p6 = 0;
        let mut p7 = 0;
        let mut q4 = 0;
        let mut q5 = 0;
        let mut q6 = 0;
        let mut q7 = 0;

        if wd >= 16 {
            p7 = i32::from(ld(dst, o - 8 * strideb));
            p6 = i32::from(ld(dst, o - 7 * strideb));
            p5 = i32::from(ld(dst, o - 6 * strideb));
            p4 = i32::from(ld(dst, o - 5 * strideb));
            q4 = i32::from(ld(dst, o + 4 * strideb));
            q5 = i32::from(ld(dst, o + 5 * strideb));
            q6 = i32::from(ld(dst, o + 6 * strideb));
            q7 = i32::from(ld(dst, o + 7 * strideb));

            flat8out = (p7 - p0).abs() <= 1
                && (p6 - p0).abs() <= 1
                && (p5 - p0).abs() <= 1
                && (p4 - p0).abs() <= 1
                && (q4 - q0).abs() <= 1
                && (q5 - q0).abs() <= 1
                && (q6 - q0).abs() <= 1
                && (q7 - q0).abs() <= 1;
        }

        if wd >= 8 {
            flat8in = (p3 - p0).abs() <= 1
                && (p2 - p0).abs() <= 1
                && (p1 - p0).abs() <= 1
                && (q1 - q0).abs() <= 1
                && (q2 - q0).abs() <= 1
                && (q3 - q0).abs() <= 1;
        }

        if wd >= 16 && flat8out && flat8in {
            st(dst, o - 7 * strideb, ((p7 + p7 + p7 + p7 + p7 + p7 + p7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0 + 8) >> 4) as u8);
            st(dst, o - 6 * strideb, ((p7 + p7 + p7 + p7 + p7 + p7 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0 + q1 + 8) >> 4) as u8);
            st(dst, o - 5 * strideb, ((p7 + p7 + p7 + p7 + p7 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4) as u8);
            st(dst, o - 4 * strideb, ((p7 + p7 + p7 + p7 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + q2 + q3 + 8) >> 4) as u8);
            st(dst, o - 3 * strideb, ((p7 + p7 + p7 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 + 8) >> 4) as u8);
            st(dst, o - 2 * strideb, ((p7 + p7 + p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + q4 + q5 + 8) >> 4) as u8);
            st(dst, o - strideb, ((p7 + p6 + p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + q5 + q6 + 8) >> 4) as u8);
            st(dst, o, ((p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + q6 + q7 + 8) >> 4) as u8);
            st(dst, o + strideb, ((p5 + p4 + p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + q7 + q7 + 8) >> 4) as u8);
            st(dst, o + 2 * strideb, ((p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 + q7 + q7 + 8) >> 4) as u8);
            st(dst, o + 3 * strideb, ((p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 + q7 + q7 + q7 + 8) >> 4) as u8);
            st(dst, o + 4 * strideb, ((p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u8);
            st(dst, o + 5 * strideb, ((p1 + p0 + q0 + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u8);
            st(dst, o + 6 * strideb, ((p0 + q0 + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u8);
        } else if wd >= 8 && flat8in {
            st(dst, o - 3 * strideb, ((p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3) as u8);
            st(dst, o - 2 * strideb, ((p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3) as u8);
            st(dst, o - strideb, ((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3) as u8);
            st(dst, o, ((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3) as u8);
            st(dst, o + strideb, ((p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3) as u8);
            st(dst, o + 2 * strideb, ((p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3) as u8);
        } else {
            let hev = (p1 - p0).abs() > h || (q1 - q0).abs() > h;
            if hev {
                let f = clip_intp2(p1 - q1);
                let f = clip_intp2(3 * (q0 - p0) + f);
                let f1 = (f + 4).min(127) >> 3;
                let f2 = (f + 3).min(127) >> 3;
                st(dst, o - strideb, clip_pixel(p0 + f2));
                st(dst, o, clip_pixel(q0 - f1));
            } else {
                let f = clip_intp2(3 * (q0 - p0));
                let f1 = (f + 4).min(127) >> 3;
                let f2 = (f + 3).min(127) >> 3;
                st(dst, o - strideb, clip_pixel(p0 + f2));
                st(dst, o, clip_pixel(q0 - f1));
                let f = (f1 + 1) >> 1;
                st(dst, o - 2 * strideb, clip_pixel(p1 + f));
                st(dst, o + strideb, clip_pixel(q1 - f));
            }
        }
    }
}

macro_rules! lf_8_fn {
    ($name:ident, $wd:expr, h) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            loop_filter(dst, base, e, i, h, stride, 1, $wd);
        }
    };
    ($name:ident, $wd:expr, v) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            loop_filter(dst, base, e, i, h, 1, stride, $wd);
        }
    };
}

lf_8_fn!(loop_filter_h_4_8_c, 4, h);
lf_8_fn!(loop_filter_v_4_8_c, 4, v);
lf_8_fn!(loop_filter_h_8_8_c, 8, h);
lf_8_fn!(loop_filter_v_8_8_c, 8, v);
lf_8_fn!(loop_filter_h_16_8_c, 16, h);
lf_8_fn!(loop_filter_v_16_8_c, 16, v);

macro_rules! lf_16_fn {
    ($name:ident, $inner:ident, h) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            $inner(dst, base, stride, e, i, h);
            $inner(dst, base + 8 * stride, stride, e, i, h);
        }
    };
    ($name:ident, $inner:ident, v) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            $inner(dst, base, stride, e, i, h);
            $inner(dst, base + 8, stride, e, i, h);
        }
    };
}

lf_16_fn!(loop_filter_h_16_16_c, loop_filter_h_16_8_c, h);
lf_16_fn!(loop_filter_v_16_16_c, loop_filter_v_16_8_c, v);

macro_rules! lf_mix_fn {
    ($name:ident, $w1:ident, $w2:ident, h) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            $w1(dst, base, stride, e & 0xff, i & 0xff, h & 0xff);
            $w2(dst, base + 8 * stride, stride, e >> 8, i >> 8, h >> 8);
        }
    };
    ($name:ident, $w1:ident, $w2:ident, v) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            $w1(dst, base, stride, e & 0xff, i & 0xff, h & 0xff);
            $w2(dst, base + 8, stride, e >> 8, i >> 8, h >> 8);
        }
    };
}

lf_mix_fn!(loop_filter_h_44_16_c, loop_filter_h_4_8_c, loop_filter_h_4_8_c, h);
lf_mix_fn!(loop_filter_v_44_16_c, loop_filter_v_4_8_c, loop_filter_v_4_8_c, v);
lf_mix_fn!(loop_filter_h_48_16_c, loop_filter_h_4_8_c, loop_filter_h_8_8_c, h);
lf_mix_fn!(loop_filter_v_48_16_c, loop_filter_v_4_8_c, loop_filter_v_8_8_c, v);
lf_mix_fn!(loop_filter_h_84_16_c, loop_filter_h_8_8_c, loop_filter_h_4_8_c, h);
lf_mix_fn!(loop_filter_v_84_16_c, loop_filter_v_8_8_c, loop_filter_v_4_8_c, v);
lf_mix_fn!(loop_filter_h_88_16_c, loop_filter_h_8_8_c, loop_filter_h_8_8_c, h);
lf_mix_fn!(loop_filter_v_88_16_c, loop_filter_v_8_8_c, loop_filter_v_8_8_c, v);

// ============================================================================
// Motion compensation (vp9dsp_template.c, BIT_DEPTH == 8)
// ============================================================================

/// `copy_c` (the C `memcpy` per row).
pub fn copy_c(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
    w: i32,
    h: i32,
) {
    let mut d = dst_base as isize;
    let mut s = src_base as isize;
    let mut n = h;
    loop {
        for x in 0..w {
            st(dst, d + x as isize, ld(src, s + x as isize));
        }
        d += dst_stride;
        s += src_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }
}

/// `avg_c` — `rnd_avg_pixel4` = `rnd_avg32` applied per byte
/// (`(a|b) - (((a^b) & 0xFE) >> 1)` == `(a + b + 1) >> 1` per pixel).
pub fn avg_c(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
    w: i32,
    h: i32,
) {
    let mut d = dst_base as isize;
    let mut s = src_base as isize;
    let mut n = h;
    loop {
        let mut x = 0;
        while x < w {
            for k in 0..4 {
                let a = i32::from(ld(dst, d + x as isize + k));
                let b = i32::from(ld(src, s + x as isize + k));
                let v = ((a | b) - (((a ^ b) & 0xFE) >> 1)) as u8;
                st(dst, d + x as isize + k, v);
            }
            x += 4;
        }
        d += dst_stride;
        s += src_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }
}

macro_rules! fpel_fn {
    ($name:ident, $sz:expr, $inner:ident) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            _mx: i32,
            _my: i32,
        ) {
            $inner(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h);
        }
    };
}

fpel_fn!(copy64_c, 64, copy_c);
fpel_fn!(copy32_c, 32, copy_c);
fpel_fn!(copy16_c, 16, copy_c);
fpel_fn!(copy8_c, 8, copy_c);
fpel_fn!(copy4_c, 4, copy_c);
fpel_fn!(avg64_c, 64, avg_c);
fpel_fn!(avg32_c, 32, avg_c);
fpel_fn!(avg16_c, 16, avg_c);
fpel_fn!(avg8_c, 8, avg_c);
fpel_fn!(avg4_c, 4, avg_c);

/// `FILTER_8TAP(src, x, F, stride)`: 8-tap convolution + 64 rounding, >> 7,
/// `av_clip_pixel`.
#[inline]
fn filter_8tap(src: &[u8], base: isize, x: isize, f: &[i16], ds: isize) -> u8 {
    let mut sum = 0i32;
    for k in 0..8 {
        sum += i32::from(f[k]) * i32::from(ld(src, base + x + (k as isize - 3) * ds));
    }
    clip_pixel((sum + 64) >> 7)
}

/// `do_8tap_1d_c`.  `ds` is the byte distance between adjacent taps
/// (`src_stride` vertically, 1 horizontally).
#[allow(clippy::too_many_arguments)]
pub fn do_8tap_1d_c(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
    w: i32,
    h: i32,
    ds: isize,
    filter: &[i16],
    avg: i32,
) {
    let mut d = dst_base as isize;
    let mut s = src_base as isize;
    let mut n = h;
    loop {
        for x in 0..w {
            let tap = filter_8tap(src, s, x as isize, filter, ds);
            let off = d + x as isize;
            if avg != 0 {
                st(dst, off, ((i32::from(ld(dst, off)) + i32::from(tap) + 1) >> 1) as u8);
            } else {
                st(dst, off, tap);
            }
        }
        d += dst_stride;
        s += src_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }
}

macro_rules! filter_8tap_1d_fn {
    ($name:ident, $avg:expr, v) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            w: i32,
            h: i32,
            filter: &[i16],
        ) {
            // The C wrappers pass ds = src_stride / sizeof(pixel) (v) or 1 (h);
            // the horizontal distance is always 1 byte for 8-bit.
            do_8tap_1d_c(dst, dst_base, dst_stride, src, src_base, src_stride, w, h, src_stride, filter, $avg);
        }
    };
    ($name:ident, $avg:expr, h) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            w: i32,
            h: i32,
            filter: &[i16],
        ) {
            do_8tap_1d_c(dst, dst_base, dst_stride, src, src_base, src_stride, w, h, 1, filter, $avg);
        }
    };
}

filter_8tap_1d_fn!(put_8tap_1d_v_c, 0, v);
filter_8tap_1d_fn!(put_8tap_1d_h_c, 0, h);
filter_8tap_1d_fn!(avg_8tap_1d_v_c, 1, v);
filter_8tap_1d_fn!(avg_8tap_1d_h_c, 1, h);

/// `do_8tap_2d_c` (horizontal pass into `tmp[64*71]`, vertical pass out).
#[allow(clippy::too_many_arguments)]
pub fn do_8tap_2d_c(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
    w: i32,
    h: i32,
    filterx: &[i16],
    filtery: &[i16],
    avg: i32,
) {
    let tmp_h = h + 7;
    let mut tmp = [0u8; 64 * 71];
    let mut s = src_base as isize - src_stride * 3;
    let mut tp = 0usize;
    let mut n = tmp_h;
    loop {
        for x in 0..w {
            tmp[tp + x as usize] = filter_8tap(src, s, x as isize, filterx, 1);
        }
        tp += 64;
        s += src_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }

    let mut d = dst_base as isize;
    let mut tp = 64 * 3;
    let mut n = h;
    loop {
        for x in 0..w {
            let mut sum = 0i32;
            for k in 0..8 {
                let idx = tp as isize + x as isize + (k as isize - 3) * 64;
                sum += i32::from(filtery[k]) * i32::from(tmp[idx as usize]);
            }
            let tap = clip_pixel((sum + 64) >> 7);
            let off = d + x as isize;
            if avg != 0 {
                st(dst, off, ((i32::from(ld(dst, off)) + i32::from(tap) + 1) >> 1) as u8);
            } else {
                st(dst, off, tap);
            }
        }
        tp += 64;
        d += dst_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }
}

macro_rules! filter_8tap_2d_fn {
    ($name:ident, $avg:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            w: i32,
            h: i32,
            filterx: &[i16],
            filtery: &[i16],
        ) {
            do_8tap_2d_c(dst, dst_base, dst_stride, src, src_base, src_stride, w, h, filterx, filtery, $avg);
        }
    };
}

filter_8tap_2d_fn!(put_8tap_2d_hv_c, 0);
filter_8tap_2d_fn!(avg_8tap_2d_hv_c, 1);

/// Per-size/type 8-tap wrappers (`filter_fn_1d` / `filter_fn_2d`).
macro_rules! def_8tap_family {
    ($h:ident, $v:ident, $hv:ident, $sz:expr, $type_idx:expr, $avg:expr) => {
        pub fn $h(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            let _ = my;
            do_8tap_1d_c(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h, 1, &ff_vp9_subpel_filters[$type_idx][mx as usize], $avg);
        }
        pub fn $v(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            let _ = mx;
            do_8tap_1d_c(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h, src_stride, &ff_vp9_subpel_filters[$type_idx][my as usize], $avg);
        }
        pub fn $hv(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            do_8tap_2d_c(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h, &ff_vp9_subpel_filters[$type_idx][mx as usize], &ff_vp9_subpel_filters[$type_idx][my as usize], $avg);
        }
    };
}

def_8tap_family!(put_8tap_regular_64h_c, put_8tap_regular_64v_c, put_8tap_regular_64hv_c, 64, FILTER_8TAP_REGULAR, 0);
def_8tap_family!(put_8tap_regular_32h_c, put_8tap_regular_32v_c, put_8tap_regular_32hv_c, 32, FILTER_8TAP_REGULAR, 0);
def_8tap_family!(put_8tap_regular_16h_c, put_8tap_regular_16v_c, put_8tap_regular_16hv_c, 16, FILTER_8TAP_REGULAR, 0);
def_8tap_family!(put_8tap_regular_8h_c, put_8tap_regular_8v_c, put_8tap_regular_8hv_c, 8, FILTER_8TAP_REGULAR, 0);
def_8tap_family!(put_8tap_regular_4h_c, put_8tap_regular_4v_c, put_8tap_regular_4hv_c, 4, FILTER_8TAP_REGULAR, 0);
def_8tap_family!(put_8tap_smooth_64h_c, put_8tap_smooth_64v_c, put_8tap_smooth_64hv_c, 64, FILTER_8TAP_SMOOTH, 0);
def_8tap_family!(put_8tap_smooth_32h_c, put_8tap_smooth_32v_c, put_8tap_smooth_32hv_c, 32, FILTER_8TAP_SMOOTH, 0);
def_8tap_family!(put_8tap_smooth_16h_c, put_8tap_smooth_16v_c, put_8tap_smooth_16hv_c, 16, FILTER_8TAP_SMOOTH, 0);
def_8tap_family!(put_8tap_smooth_8h_c, put_8tap_smooth_8v_c, put_8tap_smooth_8hv_c, 8, FILTER_8TAP_SMOOTH, 0);
def_8tap_family!(put_8tap_smooth_4h_c, put_8tap_smooth_4v_c, put_8tap_smooth_4hv_c, 4, FILTER_8TAP_SMOOTH, 0);
def_8tap_family!(put_8tap_sharp_64h_c, put_8tap_sharp_64v_c, put_8tap_sharp_64hv_c, 64, FILTER_8TAP_SHARP, 0);
def_8tap_family!(put_8tap_sharp_32h_c, put_8tap_sharp_32v_c, put_8tap_sharp_32hv_c, 32, FILTER_8TAP_SHARP, 0);
def_8tap_family!(put_8tap_sharp_16h_c, put_8tap_sharp_16v_c, put_8tap_sharp_16hv_c, 16, FILTER_8TAP_SHARP, 0);
def_8tap_family!(put_8tap_sharp_8h_c, put_8tap_sharp_8v_c, put_8tap_sharp_8hv_c, 8, FILTER_8TAP_SHARP, 0);
def_8tap_family!(put_8tap_sharp_4h_c, put_8tap_sharp_4v_c, put_8tap_sharp_4hv_c, 4, FILTER_8TAP_SHARP, 0);
def_8tap_family!(avg_8tap_regular_64h_c, avg_8tap_regular_64v_c, avg_8tap_regular_64hv_c, 64, FILTER_8TAP_REGULAR, 1);
def_8tap_family!(avg_8tap_regular_32h_c, avg_8tap_regular_32v_c, avg_8tap_regular_32hv_c, 32, FILTER_8TAP_REGULAR, 1);
def_8tap_family!(avg_8tap_regular_16h_c, avg_8tap_regular_16v_c, avg_8tap_regular_16hv_c, 16, FILTER_8TAP_REGULAR, 1);
def_8tap_family!(avg_8tap_regular_8h_c, avg_8tap_regular_8v_c, avg_8tap_regular_8hv_c, 8, FILTER_8TAP_REGULAR, 1);
def_8tap_family!(avg_8tap_regular_4h_c, avg_8tap_regular_4v_c, avg_8tap_regular_4hv_c, 4, FILTER_8TAP_REGULAR, 1);
def_8tap_family!(avg_8tap_smooth_64h_c, avg_8tap_smooth_64v_c, avg_8tap_smooth_64hv_c, 64, FILTER_8TAP_SMOOTH, 1);
def_8tap_family!(avg_8tap_smooth_32h_c, avg_8tap_smooth_32v_c, avg_8tap_smooth_32hv_c, 32, FILTER_8TAP_SMOOTH, 1);
def_8tap_family!(avg_8tap_smooth_16h_c, avg_8tap_smooth_16v_c, avg_8tap_smooth_16hv_c, 16, FILTER_8TAP_SMOOTH, 1);
def_8tap_family!(avg_8tap_smooth_8h_c, avg_8tap_smooth_8v_c, avg_8tap_smooth_8hv_c, 8, FILTER_8TAP_SMOOTH, 1);
def_8tap_family!(avg_8tap_smooth_4h_c, avg_8tap_smooth_4v_c, avg_8tap_smooth_4hv_c, 4, FILTER_8TAP_SMOOTH, 1);
def_8tap_family!(avg_8tap_sharp_64h_c, avg_8tap_sharp_64v_c, avg_8tap_sharp_64hv_c, 64, FILTER_8TAP_SHARP, 1);
def_8tap_family!(avg_8tap_sharp_32h_c, avg_8tap_sharp_32v_c, avg_8tap_sharp_32hv_c, 32, FILTER_8TAP_SHARP, 1);
def_8tap_family!(avg_8tap_sharp_16h_c, avg_8tap_sharp_16v_c, avg_8tap_sharp_16hv_c, 16, FILTER_8TAP_SHARP, 1);
def_8tap_family!(avg_8tap_sharp_8h_c, avg_8tap_sharp_8v_c, avg_8tap_sharp_8hv_c, 8, FILTER_8TAP_SHARP, 1);
def_8tap_family!(avg_8tap_sharp_4h_c, avg_8tap_sharp_4v_c, avg_8tap_sharp_4hv_c, 4, FILTER_8TAP_SHARP, 1);

/// `FILTER_BILIN(src, x, mxy, stride)` — no clipping; the C implicit
/// conversion to `pixel` (u8) truncates.
#[inline]
fn filter_bilin(src: &[u8], base: isize, x: isize, mxy: i32, ds: isize) -> i32 {
    let s0 = i32::from(ld(src, base + x));
    let s1 = i32::from(ld(src, base + x + ds));
    s0 + ((mxy * (s1 - s0) + 8) >> 4)
}

/// `do_bilin_1d_c`.
#[allow(clippy::too_many_arguments)]
pub fn do_bilin_1d_c(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
    w: i32,
    h: i32,
    ds: isize,
    mxy: i32,
    avg: i32,
) {
    let mut d = dst_base as isize;
    let mut s = src_base as isize;
    let mut n = h;
    loop {
        for x in 0..w {
            let v = filter_bilin(src, s, x as isize, mxy, ds);
            let off = d + x as isize;
            if avg != 0 {
                st(dst, off, ((i32::from(ld(dst, off)) + v + 1) >> 1) as u8);
            } else {
                st(dst, off, v as u8);
            }
        }
        d += dst_stride;
        s += src_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }
}

macro_rules! bilin_1d_fn {
    ($name:ident, $avg:expr, v) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            w: i32,
            h: i32,
            mxy: i32,
        ) {
            do_bilin_1d_c(dst, dst_base, dst_stride, src, src_base, src_stride, w, h, src_stride, mxy, $avg);
        }
    };
    ($name:ident, $avg:expr, h) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            w: i32,
            h: i32,
            mxy: i32,
        ) {
            do_bilin_1d_c(dst, dst_base, dst_stride, src, src_base, src_stride, w, h, 1, mxy, $avg);
        }
    };
}

bilin_1d_fn!(put_bilin_1d_v_c, 0, v);
bilin_1d_fn!(put_bilin_1d_h_c, 0, h);
bilin_1d_fn!(avg_bilin_1d_v_c, 1, v);
bilin_1d_fn!(avg_bilin_1d_h_c, 1, h);

/// `do_bilin_2d_c` (horizontal pass into `tmp[64*65]`, vertical pass out;
/// unlike the 8-tap there is no 3-row source offset).
#[allow(clippy::too_many_arguments)]
pub fn do_bilin_2d_c(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    avg: i32,
) {
    let tmp_h = h + 1;
    let mut tmp = [0u8; 64 * 65];
    let mut s = src_base as isize;
    let mut tp = 0usize;
    let mut n = tmp_h;
    loop {
        for x in 0..w {
            tmp[tp + x as usize] = filter_bilin(src, s, x as isize, mx, 1) as u8;
        }
        tp += 64;
        s += src_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }

    let mut d = dst_base as isize;
    let mut tp = 0usize;
    let mut n = h;
    loop {
        for x in 0..w {
            let v = filter_bilin(&tmp, tp as isize, x as isize, my, 64);
            let off = d + x as isize;
            if avg != 0 {
                st(dst, off, ((i32::from(ld(dst, off)) + v + 1) >> 1) as u8);
            } else {
                st(dst, off, v as u8);
            }
        }
        tp += 64;
        d += dst_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }
}

macro_rules! bilin_2d_fn {
    ($name:ident, $avg:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            w: i32,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            do_bilin_2d_c(dst, dst_base, dst_stride, src, src_base, src_stride, w, h, mx, my, $avg);
        }
    };
}

bilin_2d_fn!(put_bilin_2d_hv_c, 0);
bilin_2d_fn!(avg_bilin_2d_hv_c, 1);

macro_rules! def_bilin_family {
    ($h:ident, $v:ident, $hv:ident, $sz:expr, $avg:expr) => {
        pub fn $h(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            let _ = my;
            do_bilin_1d_c(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h, 1, mx, $avg);
        }
        pub fn $v(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            let _ = mx;
            do_bilin_1d_c(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h, src_stride, my, $avg);
        }
        pub fn $hv(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            do_bilin_2d_c(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h, mx, my, $avg);
        }
    };
}

def_bilin_family!(put_bilin_64h_c, put_bilin_64v_c, put_bilin_64hv_c, 64, 0);
def_bilin_family!(put_bilin_32h_c, put_bilin_32v_c, put_bilin_32hv_c, 32, 0);
def_bilin_family!(put_bilin_16h_c, put_bilin_16v_c, put_bilin_16hv_c, 16, 0);
def_bilin_family!(put_bilin_8h_c, put_bilin_8v_c, put_bilin_8hv_c, 8, 0);
def_bilin_family!(put_bilin_4h_c, put_bilin_4v_c, put_bilin_4hv_c, 4, 0);
def_bilin_family!(avg_bilin_64h_c, avg_bilin_64v_c, avg_bilin_64hv_c, 64, 1);
def_bilin_family!(avg_bilin_32h_c, avg_bilin_32v_c, avg_bilin_32hv_c, 32, 1);
def_bilin_family!(avg_bilin_16h_c, avg_bilin_16v_c, avg_bilin_16hv_c, 16, 1);
def_bilin_family!(avg_bilin_8h_c, avg_bilin_8v_c, avg_bilin_8hv_c, 8, 1);
def_bilin_family!(avg_bilin_4h_c, avg_bilin_4v_c, avg_bilin_4hv_c, 4, 1);

/// `do_scaled_8tap_c` (scaled-MC 8-tap; `filters` is
/// `ff_vp9_subpel_filters[type]`).
#[allow(clippy::too_many_arguments)]
pub fn do_scaled_8tap_c(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    avg: i32,
    filters: &[[i16; 8]; 16],
) {
    let tmp_h = (((h - 1) * dy + my) >> 4) + 8;
    let mut tmp = [0u8; 64 * 135];
    let mut s = src_base as isize - src_stride * 3;
    let mut tp = 0usize;
    let mut n = tmp_h;
    loop {
        let mut imx = mx;
        let mut ioff: isize = 0;
        for x in 0..w {
            let f = &filters[imx as usize];
            let mut sum = 0i32;
            for k in 0..8 {
                sum += i32::from(f[k]) * i32::from(ld(src, s + ioff + (k as isize - 3)));
            }
            tmp[tp + x as usize] = clip_pixel((sum + 64) >> 7);
            imx += dx;
            ioff += (imx >> 4) as isize;
            imx &= 0xf;
        }
        tp += 64;
        s += src_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }

    let mut d = dst_base as isize;
    let mut tp = 64 * 3;
    let mut my = my;
    let mut n = h;
    loop {
        let f = &filters[my as usize];
        for x in 0..w {
            let mut sum = 0i32;
            for k in 0..8 {
                let idx = tp as isize + x as isize + (k as isize - 3) * 64;
                sum += i32::from(f[k]) * i32::from(tmp[idx as usize]);
            }
            let tap = clip_pixel((sum + 64) >> 7);
            let off = d + x as isize;
            if avg != 0 {
                st(dst, off, ((i32::from(ld(dst, off)) + i32::from(tap) + 1) >> 1) as u8);
            } else {
                st(dst, off, tap);
            }
        }
        my += dy;
        tp += ((my >> 4) * 64) as usize;
        my &= 0xf;
        d += dst_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }
}

macro_rules! scaled_filter_8tap_fn {
    ($name:ident, $avg:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            w: i32,
            h: i32,
            mx: i32,
            my: i32,
            dx: i32,
            dy: i32,
            filters: &[[i16; 8]; 16],
        ) {
            do_scaled_8tap_c(dst, dst_base, dst_stride, src, src_base, src_stride, w, h, mx, my, dx, dy, $avg, filters);
        }
    };
}

scaled_filter_8tap_fn!(put_scaled_8tap_c, 0);
scaled_filter_8tap_fn!(avg_scaled_8tap_c, 1);

macro_rules! def_scaled_family {
    ($name:ident, $sz:expr, $type_idx:expr, $avg:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            mx: i32,
            my: i32,
            dx: i32,
            dy: i32,
        ) {
            do_scaled_8tap_c(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h, mx, my, dx, dy, $avg, &ff_vp9_subpel_filters[$type_idx]);
        }
    };
}

def_scaled_family!(put_scaled_regular_64_c, 64, FILTER_8TAP_REGULAR, 0);
def_scaled_family!(put_scaled_regular_32_c, 32, FILTER_8TAP_REGULAR, 0);
def_scaled_family!(put_scaled_regular_16_c, 16, FILTER_8TAP_REGULAR, 0);
def_scaled_family!(put_scaled_regular_8_c, 8, FILTER_8TAP_REGULAR, 0);
def_scaled_family!(put_scaled_regular_4_c, 4, FILTER_8TAP_REGULAR, 0);
def_scaled_family!(put_scaled_smooth_64_c, 64, FILTER_8TAP_SMOOTH, 0);
def_scaled_family!(put_scaled_smooth_32_c, 32, FILTER_8TAP_SMOOTH, 0);
def_scaled_family!(put_scaled_smooth_16_c, 16, FILTER_8TAP_SMOOTH, 0);
def_scaled_family!(put_scaled_smooth_8_c, 8, FILTER_8TAP_SMOOTH, 0);
def_scaled_family!(put_scaled_smooth_4_c, 4, FILTER_8TAP_SMOOTH, 0);
def_scaled_family!(put_scaled_sharp_64_c, 64, FILTER_8TAP_SHARP, 0);
def_scaled_family!(put_scaled_sharp_32_c, 32, FILTER_8TAP_SHARP, 0);
def_scaled_family!(put_scaled_sharp_16_c, 16, FILTER_8TAP_SHARP, 0);
def_scaled_family!(put_scaled_sharp_8_c, 8, FILTER_8TAP_SHARP, 0);
def_scaled_family!(put_scaled_sharp_4_c, 4, FILTER_8TAP_SHARP, 0);
def_scaled_family!(avg_scaled_regular_64_c, 64, FILTER_8TAP_REGULAR, 1);
def_scaled_family!(avg_scaled_regular_32_c, 32, FILTER_8TAP_REGULAR, 1);
def_scaled_family!(avg_scaled_regular_16_c, 16, FILTER_8TAP_REGULAR, 1);
def_scaled_family!(avg_scaled_regular_8_c, 8, FILTER_8TAP_REGULAR, 1);
def_scaled_family!(avg_scaled_regular_4_c, 4, FILTER_8TAP_REGULAR, 1);
def_scaled_family!(avg_scaled_smooth_64_c, 64, FILTER_8TAP_SMOOTH, 1);
def_scaled_family!(avg_scaled_smooth_32_c, 32, FILTER_8TAP_SMOOTH, 1);
def_scaled_family!(avg_scaled_smooth_16_c, 16, FILTER_8TAP_SMOOTH, 1);
def_scaled_family!(avg_scaled_smooth_8_c, 8, FILTER_8TAP_SMOOTH, 1);
def_scaled_family!(avg_scaled_smooth_4_c, 4, FILTER_8TAP_SMOOTH, 1);
def_scaled_family!(avg_scaled_sharp_64_c, 64, FILTER_8TAP_SHARP, 1);
def_scaled_family!(avg_scaled_sharp_32_c, 32, FILTER_8TAP_SHARP, 1);
def_scaled_family!(avg_scaled_sharp_16_c, 16, FILTER_8TAP_SHARP, 1);
def_scaled_family!(avg_scaled_sharp_8_c, 8, FILTER_8TAP_SHARP, 1);
def_scaled_family!(avg_scaled_sharp_4_c, 4, FILTER_8TAP_SHARP, 1);

/// `do_scaled_bilin_c` (scaled-MC bilinear; no 3-row source offset).
#[allow(clippy::too_many_arguments)]
pub fn do_scaled_bilin_c(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    avg: i32,
) {
    let tmp_h = (((h - 1) * dy + my) >> 4) + 2;
    let mut tmp = [0u8; 64 * 129];
    let mut s = src_base as isize;
    let mut tp = 0usize;
    let mut n = tmp_h;
    loop {
        let mut imx = mx;
        let mut ioff: isize = 0;
        for x in 0..w {
            tmp[tp + x as usize] = filter_bilin(src, s + ioff, 0, imx, 1) as u8;
            imx += dx;
            ioff += (imx >> 4) as isize;
            imx &= 0xf;
        }
        tp += 64;
        s += src_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }

    let mut d = dst_base as isize;
    let mut tp = 0usize;
    let mut my = my;
    let mut n = h;
    loop {
        for x in 0..w {
            let v = filter_bilin(&tmp, tp as isize, x as isize, my, 64);
            let off = d + x as isize;
            if avg != 0 {
                st(dst, off, ((i32::from(ld(dst, off)) + v + 1) >> 1) as u8);
            } else {
                st(dst, off, v as u8);
            }
        }
        my += dy;
        tp += ((my >> 4) * 64) as usize;
        my &= 0xf;
        d += dst_stride;
        n -= 1;
        if n == 0 {
            break;
        }
    }
}

macro_rules! scaled_bilin_fn {
    ($name:ident, $avg:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            w: i32,
            h: i32,
            mx: i32,
            my: i32,
            dx: i32,
            dy: i32,
        ) {
            do_scaled_bilin_c(dst, dst_base, dst_stride, src, src_base, src_stride, w, h, mx, my, dx, dy, $avg);
        }
    };
}

scaled_bilin_fn!(put_scaled_bilin_c, 0);
scaled_bilin_fn!(avg_scaled_bilin_c, 1);

macro_rules! def_scaled_bilin_family {
    ($name:ident, $sz:expr, $avg:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_base: usize,
            dst_stride: isize,
            src: &[u8],
            src_base: usize,
            src_stride: isize,
            h: i32,
            mx: i32,
            my: i32,
            dx: i32,
            dy: i32,
        ) {
            do_scaled_bilin_c(dst, dst_base, dst_stride, src, src_base, src_stride, $sz, h, mx, my, dx, dy, $avg);
        }
    };
}

def_scaled_bilin_family!(put_scaled_bilin_64_c, 64, 0);
def_scaled_bilin_family!(put_scaled_bilin_32_c, 32, 0);
def_scaled_bilin_family!(put_scaled_bilin_16_c, 16, 0);
def_scaled_bilin_family!(put_scaled_bilin_8_c, 8, 0);
def_scaled_bilin_family!(put_scaled_bilin_4_c, 4, 0);
def_scaled_bilin_family!(avg_scaled_bilin_64_c, 64, 1);
def_scaled_bilin_family!(avg_scaled_bilin_32_c, 32, 1);
def_scaled_bilin_family!(avg_scaled_bilin_16_c, 16, 1);
def_scaled_bilin_family!(avg_scaled_bilin_8_c, 8, 1);
def_scaled_bilin_family!(avg_scaled_bilin_4_c, 4, 1);

// ============================================================================
// VP9DSPContext (libavcodec/vp9dsp.h) and ff_vp9dsp_init_8
// ============================================================================

/// `VP9DSPContext` (scalar C reference; SIMD dispatch is added by
/// `rustmpeg-simd` in a later wave).
#[derive(Clone, Copy)]
pub struct Vp9DspContext {
    /// `[tx 0=4x4, 1=8x8, 2=16x16, 3=32x32][intra mode]`
    pub intra_pred: [[IntraPredFn; N_INTRA_PRED_MODES]; N_TXFM_SIZES],
    /// `[tx 0..=3, 4=lossless][txtp]`
    pub itxfm_add: [[ItxfmAddFn; N_TXFM_TYPES]; N_TXFM_SIZES + 1],
    /// `[width 0=4, 1=8, 2=16][0=col-edge(h), 1=row-edge(v)]`
    pub loop_filter_8: [[LfFn; 2]; 3],
    /// `[0=col-edge(h), 1=row-edge(v)]`
    pub loop_filter_16: [LfFn; 2],
    /// `[width1 0=4, 1=8][width2 0=4, 1=8][0=col-edge(h), 1=row-edge(v)]`
    pub loop_filter_mix2: [[[LfFn; 2]; 2]; 2],
    /// `[hsize 0=64, 1=32, 2=16, 3=8, 4=4][filter][put/avg][!!mx][!!my]`
    pub mc: [[[[[McFn; 2]; 2]; 2]; N_FILTERS]; 5],
    /// `[hsize][filter][put/avg]`
    pub smc: [[[ScaledMcFn; 2]; N_FILTERS]; 5],
}

// Placeholder entry points used only to build an "empty" context before
// `ff_vp9dsp_init_8()` overwrites every slot (exactly like the C init, which
// fills all fields).  They are never called.
fn intra_pred_stub(_dst: &mut [u8], _base: usize, _stride: isize, _left: &[u8], _top: &[u8]) {}
fn itxfm_add_stub(_dst: &mut [u8], _base: usize, _stride: isize, _block: &mut [i16], _eob: i32) {}
fn lf_stub(_dst: &mut [u8], _base: isize, _stride: isize, _e: i32, _i: i32, _h: i32) {}
fn mc_stub(
    _dst: &mut [u8],
    _base: usize,
    _stride: isize,
    _src: &[u8],
    _src_base: usize,
    _src_stride: isize,
    _h: i32,
    _mx: i32,
    _my: i32,
) {
}
fn smc_stub(
    _dst: &mut [u8],
    _base: usize,
    _stride: isize,
    _src: &[u8],
    _src_base: usize,
    _src_stride: isize,
    _h: i32,
    _mx: i32,
    _my: i32,
    _dx: i32,
    _dy: i32,
) {
}

impl Default for Vp9DspContext {
    fn default() -> Self {
        let mut dsp = Self {
            intra_pred: [[intra_pred_stub; N_INTRA_PRED_MODES]; N_TXFM_SIZES],
            itxfm_add: [[itxfm_add_stub; N_TXFM_TYPES]; N_TXFM_SIZES + 1],
            loop_filter_8: [[lf_stub; 2]; 3],
            loop_filter_16: [lf_stub; 2],
            loop_filter_mix2: [[[lf_stub; 2]; 2]; 2],
            mc: [[[[[mc_stub; 2]; 2]; 2]; N_FILTERS]; 5],
            smc: [[[smc_stub; 2]; N_FILTERS]; 5],
        };
        ff_vp9dsp_init_8(&mut dsp);
        dsp
    }
}

/// `ff_vp9dsp_intrapred_init_8` (static in C).
fn ff_vp9dsp_intrapred_init_8(dsp: &mut Vp9DspContext) {
    macro_rules! init_intra_pred {
        ($tx:expr, $vert:ident, $hor:ident, $dc:ident, $ddl:ident, $ddr:ident, $vr:ident, $hd:ident, $vl:ident, $hu:ident, $tm:ident, $dcl:ident, $dct:ident, $dc128:ident, $dc127:ident, $dc129:ident) => {
            dsp.intra_pred[$tx] = [
                $vert, $hor, $dc, $ddl, $ddr, $vr, $hd, $vl, $hu, $tm, $dcl, $dct, $dc128,
                $dc127, $dc129,
            ];
        };
    }

    init_intra_pred!(TX_4X4, vert_4x4_c, hor_4x4_c, dc_4x4_c, diag_downleft_4x4_c, diag_downright_4x4_c, vert_right_4x4_c, hor_down_4x4_c, vert_left_4x4_c, hor_up_4x4_c, tm_4x4_c, dc_left_4x4_c, dc_top_4x4_c, dc_128_4x4_c, dc_127_4x4_c, dc_129_4x4_c);
    init_intra_pred!(TX_8X8, vert_8x8_c, hor_8x8_c, dc_8x8_c, diag_downleft_8x8_c, diag_downright_8x8_c, vert_right_8x8_c, hor_down_8x8_c, vert_left_8x8_c, hor_up_8x8_c, tm_8x8_c, dc_left_8x8_c, dc_top_8x8_c, dc_128_8x8_c, dc_127_8x8_c, dc_129_8x8_c);
    init_intra_pred!(TX_16X16, vert_16x16_c, hor_16x16_c, dc_16x16_c, diag_downleft_16x16_c, diag_downright_16x16_c, vert_right_16x16_c, hor_down_16x16_c, vert_left_16x16_c, hor_up_16x16_c, tm_16x16_c, dc_left_16x16_c, dc_top_16x16_c, dc_128_16x16_c, dc_127_16x16_c, dc_129_16x16_c);
    init_intra_pred!(TX_32X32, vert_32x32_c, hor_32x32_c, dc_32x32_c, diag_downleft_32x32_c, diag_downright_32x32_c, vert_right_32x32_c, hor_down_32x32_c, vert_left_32x32_c, hor_up_32x32_c, tm_32x32_c, dc_left_32x32_c, dc_top_32x32_c, dc_128_32x32_c, dc_127_32x32_c, dc_129_32x32_c);
}

/// `vp9dsp_itxfm_init` (static in C).
fn vp9dsp_itxfm_init(dsp: &mut Vp9DspContext) {
    macro_rules! init_itxfm {
        ($tx:expr, $dd:ident, $da:ident, $ad:ident, $aa:ident) => {
            dsp.itxfm_add[$tx] = [$dd, $da, $ad, $aa];
        };
    }

    init_itxfm!(TX_4X4, idct_idct_4x4_add_c, iadst_idct_4x4_add_c, idct_iadst_4x4_add_c, iadst_iadst_4x4_add_c);
    init_itxfm!(TX_8X8, idct_idct_8x8_add_c, iadst_idct_8x8_add_c, idct_iadst_8x8_add_c, iadst_iadst_8x8_add_c);
    init_itxfm!(TX_16X16, idct_idct_16x16_add_c, iadst_idct_16x16_add_c, idct_iadst_16x16_add_c, iadst_iadst_16x16_add_c);
    // init_idct(TX_32X32, idct_idct_32x32): all four txtp slots.
    dsp.itxfm_add[TX_32X32] = [idct_idct_32x32_add_c; N_TXFM_TYPES];
    // init_idct(4 /* lossless */, iwht_iwht_4x4): all four txtp slots.
    dsp.itxfm_add[4] = [iwht_iwht_4x4_add_c; N_TXFM_TYPES];
}

/// `vp9dsp_loopfilter_init` (static in C).
fn vp9dsp_loopfilter_init(dsp: &mut Vp9DspContext) {
    dsp.loop_filter_8 = [
        [loop_filter_h_4_8_c, loop_filter_v_4_8_c],
        [loop_filter_h_8_8_c, loop_filter_v_8_8_c],
        [loop_filter_h_16_8_c, loop_filter_v_16_8_c],
    ];
    dsp.loop_filter_16 = [loop_filter_h_16_16_c, loop_filter_v_16_16_c];
    dsp.loop_filter_mix2 = [
        [
            [loop_filter_h_44_16_c, loop_filter_v_44_16_c],
            [loop_filter_h_48_16_c, loop_filter_v_48_16_c],
        ],
        [
            [loop_filter_h_84_16_c, loop_filter_v_84_16_c],
            [loop_filter_h_88_16_c, loop_filter_v_88_16_c],
        ],
    ];
}

// Per-size full-pel / sub-pel function tables (the C init_copy_avg /
// init_subpel1 macros).
const COPY_FNS: [McFn; 5] = [copy64_c, copy32_c, copy16_c, copy8_c, copy4_c];
const AVG_FNS: [McFn; 5] = [avg64_c, avg32_c, avg16_c, avg8_c, avg4_c];

const PUT_REGULAR_H: [McFn; 5] = [
    put_8tap_regular_64h_c, put_8tap_regular_32h_c, put_8tap_regular_16h_c,
    put_8tap_regular_8h_c, put_8tap_regular_4h_c,
];
const PUT_REGULAR_V: [McFn; 5] = [
    put_8tap_regular_64v_c, put_8tap_regular_32v_c, put_8tap_regular_16v_c,
    put_8tap_regular_8v_c, put_8tap_regular_4v_c,
];
const PUT_REGULAR_HV: [McFn; 5] = [
    put_8tap_regular_64hv_c, put_8tap_regular_32hv_c, put_8tap_regular_16hv_c,
    put_8tap_regular_8hv_c, put_8tap_regular_4hv_c,
];
const PUT_SMOOTH_H: [McFn; 5] = [
    put_8tap_smooth_64h_c, put_8tap_smooth_32h_c, put_8tap_smooth_16h_c,
    put_8tap_smooth_8h_c, put_8tap_smooth_4h_c,
];
const PUT_SMOOTH_V: [McFn; 5] = [
    put_8tap_smooth_64v_c, put_8tap_smooth_32v_c, put_8tap_smooth_16v_c,
    put_8tap_smooth_8v_c, put_8tap_smooth_4v_c,
];
const PUT_SMOOTH_HV: [McFn; 5] = [
    put_8tap_smooth_64hv_c, put_8tap_smooth_32hv_c, put_8tap_smooth_16hv_c,
    put_8tap_smooth_8hv_c, put_8tap_smooth_4hv_c,
];
const PUT_SHARP_H: [McFn; 5] = [
    put_8tap_sharp_64h_c, put_8tap_sharp_32h_c, put_8tap_sharp_16h_c,
    put_8tap_sharp_8h_c, put_8tap_sharp_4h_c,
];
const PUT_SHARP_V: [McFn; 5] = [
    put_8tap_sharp_64v_c, put_8tap_sharp_32v_c, put_8tap_sharp_16v_c,
    put_8tap_sharp_8v_c, put_8tap_sharp_4v_c,
];
const PUT_SHARP_HV: [McFn; 5] = [
    put_8tap_sharp_64hv_c, put_8tap_sharp_32hv_c, put_8tap_sharp_16hv_c,
    put_8tap_sharp_8hv_c, put_8tap_sharp_4hv_c,
];
const AVG_REGULAR_H: [McFn; 5] = [
    avg_8tap_regular_64h_c, avg_8tap_regular_32h_c, avg_8tap_regular_16h_c,
    avg_8tap_regular_8h_c, avg_8tap_regular_4h_c,
];
const AVG_REGULAR_V: [McFn; 5] = [
    avg_8tap_regular_64v_c, avg_8tap_regular_32v_c, avg_8tap_regular_16v_c,
    avg_8tap_regular_8v_c, avg_8tap_regular_4v_c,
];
const AVG_REGULAR_HV: [McFn; 5] = [
    avg_8tap_regular_64hv_c, avg_8tap_regular_32hv_c, avg_8tap_regular_16hv_c,
    avg_8tap_regular_8hv_c, avg_8tap_regular_4hv_c,
];
const AVG_SMOOTH_H: [McFn; 5] = [
    avg_8tap_smooth_64h_c, avg_8tap_smooth_32h_c, avg_8tap_smooth_16h_c,
    avg_8tap_smooth_8h_c, avg_8tap_smooth_4h_c,
];
const AVG_SMOOTH_V: [McFn; 5] = [
    avg_8tap_smooth_64v_c, avg_8tap_smooth_32v_c, avg_8tap_smooth_16v_c,
    avg_8tap_smooth_8v_c, avg_8tap_smooth_4v_c,
];
const AVG_SMOOTH_HV: [McFn; 5] = [
    avg_8tap_smooth_64hv_c, avg_8tap_smooth_32hv_c, avg_8tap_smooth_16hv_c,
    avg_8tap_smooth_8hv_c, avg_8tap_smooth_4hv_c,
];
const AVG_SHARP_H: [McFn; 5] = [
    avg_8tap_sharp_64h_c, avg_8tap_sharp_32h_c, avg_8tap_sharp_16h_c,
    avg_8tap_sharp_8h_c, avg_8tap_sharp_4h_c,
];
const AVG_SHARP_V: [McFn; 5] = [
    avg_8tap_sharp_64v_c, avg_8tap_sharp_32v_c, avg_8tap_sharp_16v_c,
    avg_8tap_sharp_8v_c, avg_8tap_sharp_4v_c,
];
const AVG_SHARP_HV: [McFn; 5] = [
    avg_8tap_sharp_64hv_c, avg_8tap_sharp_32hv_c, avg_8tap_sharp_16hv_c,
    avg_8tap_sharp_8hv_c, avg_8tap_sharp_4hv_c,
];
const PUT_BILIN_H: [McFn; 5] = [
    put_bilin_64h_c, put_bilin_32h_c, put_bilin_16h_c, put_bilin_8h_c, put_bilin_4h_c,
];
const PUT_BILIN_V: [McFn; 5] = [
    put_bilin_64v_c, put_bilin_32v_c, put_bilin_16v_c, put_bilin_8v_c, put_bilin_4v_c,
];
const PUT_BILIN_HV: [McFn; 5] = [
    put_bilin_64hv_c, put_bilin_32hv_c, put_bilin_16hv_c, put_bilin_8hv_c, put_bilin_4hv_c,
];
const AVG_BILIN_H: [McFn; 5] = [
    avg_bilin_64h_c, avg_bilin_32h_c, avg_bilin_16h_c, avg_bilin_8h_c, avg_bilin_4h_c,
];
const AVG_BILIN_V: [McFn; 5] = [
    avg_bilin_64v_c, avg_bilin_32v_c, avg_bilin_16v_c, avg_bilin_8v_c, avg_bilin_4v_c,
];
const AVG_BILIN_HV: [McFn; 5] = [
    avg_bilin_64hv_c, avg_bilin_32hv_c, avg_bilin_16hv_c, avg_bilin_8hv_c, avg_bilin_4hv_c,
];

/// `ff_vp9dsp_mc_init_8` (static in C).
fn ff_vp9dsp_mc_init_8(dsp: &mut Vp9DspContext) {
    // init_copy_avg(idx, sz): the full-pel slots [0][0] of all 4 filters.
    for (idx, (&copy, &avg)) in COPY_FNS.iter().zip(AVG_FNS.iter()).enumerate() {
        for &f in &[
            FILTER_8TAP_SMOOTH,
            FILTER_8TAP_REGULAR,
            FILTER_8TAP_SHARP,
            FILTER_BILINEAR,
        ] {
            dsp.mc[idx][f][0][0][0] = copy;
            dsp.mc[idx][f][1][0][0] = avg;
        }
    }

    // init_subpel3(0, put) / init_subpel3(1, avg): the (1,1)/(0,1)/(1,0)
    // sub-pel slots of all 4 filters.
    fn init_subpel(
        dsp: &mut Vp9DspContext,
        idx2: usize,
        ih: usize,
        iv: usize,
        smooth: [McFn; 5],
        regular: [McFn; 5],
        sharp: [McFn; 5],
        bilin: [McFn; 5],
    ) {
        for idx1 in 0..5 {
            dsp.mc[idx1][FILTER_8TAP_SMOOTH][idx2][ih][iv] = smooth[idx1];
            dsp.mc[idx1][FILTER_8TAP_REGULAR][idx2][ih][iv] = regular[idx1];
            dsp.mc[idx1][FILTER_8TAP_SHARP][idx2][ih][iv] = sharp[idx1];
            dsp.mc[idx1][FILTER_BILINEAR][idx2][ih][iv] = bilin[idx1];
        }
    }

    init_subpel(dsp, 0, 1, 1, PUT_SMOOTH_HV, PUT_REGULAR_HV, PUT_SHARP_HV, PUT_BILIN_HV);
    init_subpel(dsp, 0, 0, 1, PUT_SMOOTH_V, PUT_REGULAR_V, PUT_SHARP_V, PUT_BILIN_V);
    init_subpel(dsp, 0, 1, 0, PUT_SMOOTH_H, PUT_REGULAR_H, PUT_SHARP_H, PUT_BILIN_H);
    init_subpel(dsp, 1, 1, 1, AVG_SMOOTH_HV, AVG_REGULAR_HV, AVG_SHARP_HV, AVG_BILIN_HV);
    init_subpel(dsp, 1, 0, 1, AVG_SMOOTH_V, AVG_REGULAR_V, AVG_SHARP_V, AVG_BILIN_V);
    init_subpel(dsp, 1, 1, 0, AVG_SMOOTH_H, AVG_REGULAR_H, AVG_SHARP_H, AVG_BILIN_H);
}

// Per-size scaled-MC function tables (the C init_scaled macros).
const PUT_SCALED_REGULAR: [ScaledMcFn; 5] = [
    put_scaled_regular_64_c, put_scaled_regular_32_c, put_scaled_regular_16_c,
    put_scaled_regular_8_c, put_scaled_regular_4_c,
];
const PUT_SCALED_SMOOTH: [ScaledMcFn; 5] = [
    put_scaled_smooth_64_c, put_scaled_smooth_32_c, put_scaled_smooth_16_c,
    put_scaled_smooth_8_c, put_scaled_smooth_4_c,
];
const PUT_SCALED_SHARP: [ScaledMcFn; 5] = [
    put_scaled_sharp_64_c, put_scaled_sharp_32_c, put_scaled_sharp_16_c,
    put_scaled_sharp_8_c, put_scaled_sharp_4_c,
];
const PUT_SCALED_BILIN: [ScaledMcFn; 5] = [
    put_scaled_bilin_64_c, put_scaled_bilin_32_c, put_scaled_bilin_16_c,
    put_scaled_bilin_8_c, put_scaled_bilin_4_c,
];
const AVG_SCALED_REGULAR: [ScaledMcFn; 5] = [
    avg_scaled_regular_64_c, avg_scaled_regular_32_c, avg_scaled_regular_16_c,
    avg_scaled_regular_8_c, avg_scaled_regular_4_c,
];
const AVG_SCALED_SMOOTH: [ScaledMcFn; 5] = [
    avg_scaled_smooth_64_c, avg_scaled_smooth_32_c, avg_scaled_smooth_16_c,
    avg_scaled_smooth_8_c, avg_scaled_smooth_4_c,
];
const AVG_SCALED_SHARP: [ScaledMcFn; 5] = [
    avg_scaled_sharp_64_c, avg_scaled_sharp_32_c, avg_scaled_sharp_16_c,
    avg_scaled_sharp_8_c, avg_scaled_sharp_4_c,
];
const AVG_SCALED_BILIN: [ScaledMcFn; 5] = [
    avg_scaled_bilin_64_c, avg_scaled_bilin_32_c, avg_scaled_bilin_16_c,
    avg_scaled_bilin_8_c, avg_scaled_bilin_4_c,
];

/// `ff_vp9dsp_scaled_mc_init_8` (static in C).
fn ff_vp9dsp_scaled_mc_init_8(dsp: &mut Vp9DspContext) {
    // init_scaled_put_avg(idx, sz): smc[idx][filter][0=put/1=avg].
    fn init_scaled(
        dsp: &mut Vp9DspContext,
        idx2: usize,
        regular: [ScaledMcFn; 5],
        smooth: [ScaledMcFn; 5],
        sharp: [ScaledMcFn; 5],
        bilin: [ScaledMcFn; 5],
    ) {
        for idx1 in 0..5 {
            dsp.smc[idx1][FILTER_8TAP_SMOOTH][idx2] = smooth[idx1];
            dsp.smc[idx1][FILTER_8TAP_REGULAR][idx2] = regular[idx1];
            dsp.smc[idx1][FILTER_8TAP_SHARP][idx2] = sharp[idx1];
            dsp.smc[idx1][FILTER_BILINEAR][idx2] = bilin[idx1];
        }
    }

    init_scaled(dsp, 0, PUT_SCALED_REGULAR, PUT_SCALED_SMOOTH, PUT_SCALED_SHARP, PUT_SCALED_BILIN);
    init_scaled(dsp, 1, AVG_SCALED_REGULAR, AVG_SCALED_SMOOTH, AVG_SCALED_SHARP, AVG_SCALED_BILIN);
}

/// `ff_vp9dsp_init_8` — the external entry point (`FUNC(ff_vp9dsp_init)` for
/// `BIT_DEPTH == 8`), called by `vp9dsp.c`'s `ff_vp9dsp_init(dsp, 8, …)`.
pub fn ff_vp9dsp_init_8(dsp: &mut Vp9DspContext) {
    ff_vp9dsp_intrapred_init_8(dsp);
    vp9dsp_itxfm_init(dsp);
    vp9dsp_loopfilter_init(dsp);
    ff_vp9dsp_mc_init_8(dsp);
    ff_vp9dsp_scaled_mc_init_8(dsp);
}

// ============================================================================
// Unit tests (known-answer vectors hand-computed from vp9dsp_template.c)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Build the C `a_buf` layout: the Rust `top` slice starts at C top[-1].
    fn top_slice(vals: &[u8]) -> Vec<u8> {
        vals.to_vec()
    }

    #[test]
    fn kat_vert_4x4() {
        // Rust top[0] = C top[-1]; C top = 50,60,70,80.
        let top = top_slice(&[0, 50, 60, 70, 80, 90]);
        let mut dst = [0u8; 32];
        vert_4x4_c(&mut dst, 0, 8, &[], &top);
        let want = [50, 60, 70, 80, 0, 0, 0, 0, 50, 60, 70, 80, 0, 0, 0, 0, 50, 60, 70, 80, 0, 0,
                    0, 0, 50, 60, 70, 80, 0, 0, 0, 0];
        assert_eq!(dst, want);
    }

    #[test]
    fn kat_hor_4x4() {
        let left = [10, 20, 30, 40];
        let mut dst = [0u8; 32];
        hor_4x4_c(&mut dst, 0, 8, &left, &[]);
        // row y = left[3-y]
        let mut want = [0u8; 32];
        for y in 0..4 {
            for x in 0..4 {
                want[y * 8 + x] = left[3 - y];
            }
        }
        assert_eq!(dst, want);
    }

    #[test]
    fn kat_dc_4x4() {
        // left = 10,20,30,40 (sum 100); C top = 50,60,70,80 (sum 260);
        // (100 + 260 + 4) >> 3 = 45.
        let top = top_slice(&[0, 50, 60, 70, 80]);
        let left = [10, 20, 30, 40];
        let mut dst = [0u8; 32];
        dc_4x4_c(&mut dst, 0, 8, &left, &top);
        let mut want = [0u8; 32];
        for y in 0..4 {
            for x in 0..4 {
                want[y * 8 + x] = 45;
            }
        }
        assert_eq!(dst, want);
    }

    #[test]
    fn kat_tm_4x4() {
        // tl = 5, left = 10,20,30,40, top = 50,60,70,80.
        // row y: l_m_tl = left[3-y] - 5; dst = clip(top + l_m_tl).
        let top = top_slice(&[5, 50, 60, 70, 80]);
        let left = [10, 20, 30, 40];
        let mut dst = [0u8; 32];
        tm_4x4_c(&mut dst, 0, 8, &left, &top);
        let mut want = [0u8; 32];
        for y in 0..4 {
            let d = left[3 - y] as i32 - 5;
            for x in 0..4 {
                want[y * 8 + x] = clip_pixel(top[x + 1] as i32 + d);
            }
        }
        assert_eq!(dst, want);
        // row 0: left[3]=40-5=35 -> 85,95,105,115 ; row 3: left[0]=10-5=5 -> 55,65,75,85
        assert_eq!(&dst[0..4], &[85, 95, 105, 115]);
        assert_eq!(&dst[24..28], &[55, 65, 75, 85]);
    }

    #[test]
    fn kat_diag_downleft_4x4_corner() {
        // DST(3,3) = a7 (raw top[7]), unlike VP8's smoothed value.
        // Rust top[0] = C top[-1] = 0; C top[0..7] = 1..8.
        let top = top_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
        let mut dst = [0u8; 32];
        diag_downleft_4x4_c(&mut dst, 0, 8, &[], &top);
        assert_eq!(dst[3 + 3 * 8], 8, "DST(3,3) = a7");
        // DST(0,0) = (a0 + 2*a1 + a2 + 2) >> 2 = (1+4+3+2)>>2 = 2
        assert_eq!(dst[0], 2);
    }

    #[test]
    fn kat_dc_128_8x8() {
        let mut dst = [0u8; 64];
        dc_128_8x8_c(&mut dst, 0, 8, &[], &[]);
        assert!(dst.iter().all(|&v| v == 128));
        let mut dst = [0u8; 64];
        dc_127_8x8_c(&mut dst, 0, 8, &[], &[]);
        assert!(dst.iter().all(|&v| v == 127));
        let mut dst = [0u8; 64];
        dc_129_8x8_c(&mut dst, 0, 8, &[], &[]);
        assert!(dst.iter().all(|&v| v == 129));
    }

    #[test]
    fn kat_idct_idct_4x4_dconly() {
        // eob == 1: t = ((block[0]*11585 + 8192)>>14 * 11585 + 8192)>>14,
        // dst += (t + 8) >> 4 (bits = 4).
        let mut block = [0i16; 16];
        block[0] = 1000;
        let t = (((1000i32 * 11585 + 8192) >> 14) * 11585 + 8192) >> 14;
        let add = (t + 8) >> 4;
        let mut dst = [10u8; 32];
        idct_idct_4x4_add_c(&mut dst, 0, 8, &mut block, 1);
        assert_eq!(block[0], 0, "dconly path clears block[0]");
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 8 + x], clip_pixel(10 + add));
            }
        }
        // untouched neighbours stay
        assert_eq!(dst[4], 10);
    }

    #[test]
    fn kat_idct_idct_4x4_dc_only_full() {
        // eob == 16 with only block[0] != 0: full two-pass path, same result
        // as the dconly fast path (up to the (t+8)>>4 rounding).
        let mut block = [0i16; 16];
        block[0] = 1000;
        let mut dst = [10u8; 32];
        idct_idct_4x4_add_c(&mut dst, 0, 8, &mut block, 16);
        assert!(block.iter().all(|&c| c == 0), "block is memset");
        let t = (((1000i32 * 11585 + 8192) >> 14) * 11585 + 8192) >> 14;
        let add = (t + 8) >> 4;
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 8 + x], clip_pixel(10 + add));
            }
        }
    }

    #[test]
    fn kat_iwht_4x4_lossless() {
        // WHT of a DC-only block: pass 0 shifts inputs right by 2.
        let mut block = [0i16; 16];
        block[0] = 400;
        let mut dst = [0u8; 32];
        iwht_iwht_4x4_add_c(&mut dst, 0, 8, &mut block, 16);
        // First pass (column 0, pass 0): in = [400,0,0,0] >> 2 = [100,0,0,0];
        //   t0=100,t3=0,t4=(100-0)>>1=50,t1=50,t2=50,t0=50,t3=50 -> [50,50,50,50].
        //   tmp = [50,50,50,50, 0,0,0,0, ...].
        // Second pass (pass 1, no >>2): column i reads tmp[i],tmp[i+4],tmp[i+8],
        //   tmp[i+12] = [50,0,0,0]; t4=(50-0)>>1=25 -> out [25,25,25,25].
        // bits = 0 -> dst += out for every (i,j): all pixels become 25.
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 8 + x], 25, "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn context_table_fully_populated() {
        let dsp = Vp9DspContext::default();
        // Every slot must be a real kernel (call each with a tiny buffer).
        let mut dst = [0u8; 128 * 128];
        let left = [7u8; 32];
        let top = [9u8; 128];
        for tx in 0..N_TXFM_SIZES {
            for mode in 0..N_INTRA_PRED_MODES {
                (dsp.intra_pred[tx][mode])(&mut dst, 0, 64, &left, &top);
            }
        }
        for tx in 0..=N_TXFM_SIZES {
            for txtp in 0..N_TXFM_TYPES {
                let mut block = [0i16; 32 * 32];
                (dsp.itxfm_add[tx][txtp])(&mut dst, 0, 64, &mut block, 0);
            }
        }
        for w in 0..3 {
            for d in 0..2 {
                (dsp.loop_filter_8[w][d])(&mut dst, 64, 128, 16, 16, 16);
            }
        }
        for d in 0..2 {
            (dsp.loop_filter_16[d])(&mut dst, 64, 128, 16, 16, 16);
        }
        for w1 in 0..2 {
            for w2 in 0..2 {
                for d in 0..2 {
                    (dsp.loop_filter_mix2[w1][w2][d])(&mut dst, 64, 128, 0x1010, 0x1010, 0x1010);
                }
            }
        }
        let src = [3u8; 128 * 128];
        for sz in 0..5 {
            for f in 0..N_FILTERS {
                for a in 0..2 {
                    for ih in 0..2 {
                        for iv in 0..2 {
                            (dsp.mc[sz][f][a][ih][iv])(&mut dst, 0, 128, &src, 0, 128, 8, 4, 4);
                        }
                    }
                    (dsp.smc[sz][f][a])(&mut dst, 0, 128, &src, 0, 128, 8, 4, 4, 16, 16);
                }
            }
        }
    }

    #[test]
    fn subpel_filters_match_ffmpeg() {
        // Spot-check ff_vp9_subpel_filters against the published VP9 spec
        // 8-tap regular/sharp/smooth tables (vp9dsp.c).
        assert_eq!(ff_vp9_subpel_filters[FILTER_8TAP_REGULAR][0], [0, 0, 0, 128, 0, 0, 0, 0]);
        assert_eq!(ff_vp9_subpel_filters[FILTER_8TAP_REGULAR][8], [-1, 6, -19, 78, 78, -19, 6, -1]);
        assert_eq!(ff_vp9_subpel_filters[FILTER_8TAP_SHARP][8], [-4, 11, -23, 80, 80, -23, 11, -4]);
        assert_eq!(ff_vp9_subpel_filters[FILTER_8TAP_SMOOTH][8], [-1, -4, 14, 55, 55, 14, -4, -1]);
        assert_eq!(ff_vp9_subpel_filters[FILTER_8TAP_SMOOTH][15], [0, -3, 1, 38, 64, 32, -1, -3]);
    }
}
