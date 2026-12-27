//! VP9 10-bit DSP kernels — literal port of FFmpeg release/9.1
//! `libavcodec/vp9dsp_10bpp.c`.
//!
//! The C file is a thin instantiation wrapper:
//!
//! ```c
//! #define BIT_DEPTH 10
//! #define dctint int64_t
//! #include "vp9dsp_template.c"
//! ```
//!
//! so this module is the `BIT_DEPTH == 10` instantiation of
//! `vp9dsp_template.c`: `pixel = uint16_t`, `pixel4 = uint64_t`,
//! `dctcoef = int32_t`, `dctint = int64_t`, `av_clip_pixel =
//! av_clip_uintp2(a, 10)`.  Every kernel is the scalar C reference path
//! (`_c`); SIMD dispatch is out of scope (the scalar path is the oracle the
//! SIMD kernels must match bit-for-bit).
//!
//! # Mapping onto safe Rust
//!
//! The crate forbids `unsafe_code`, so the pointer-heavy C is expressed with
//! byte buffers plus explicit offsets:
//!
//! * Every plane/block is a `&[u8]` / `&mut [u8]`; a `u16` pixel is read /
//!   written with [`rd_u16`] / [`wr_u16`] (native-endian, matching the C
//!   `AV_RN*`/`AV_WN*` unaligned accesses).  Strides are **byte** strides,
//!   exactly like the C `ptrdiff_t stride` before `stride /= sizeof(pixel)`.
//! * Intra predictors take the C `a_buf` / `l` layout: `top[i]` is at byte
//!   `32 + 2*i` and `top[-1]` at byte `30` (the 96-byte `a_buf`), `left[i]`
//!   at byte `2*i` (the 64-byte `l`).  This is the layout `vp9recon.c` /
//!   `vp9recon.rs` use, so fixtures are directly reusable.
//! * Inverse transforms operate on `int32_t` coefficient buffers (`dctcoef`);
//!   the two-pass butterflies accumulate in `i64` (`dctint`) and truncate to
//!   `i32` exactly where the C stores into a `dctcoef` array.
//! * All reads/writes are bounds-checked (out-of-range reads yield 0, writes
//!   are dropped).  For valid inputs — which always carry the FFmpeg frame
//!   padding — this is a no-op safety net, never a semantic change.
//!
//! # Bit exactness
//!
//! All integer math mirrors the C: two's-complement wrapping where C wraps,
//! arithmetic shifts, the exact rounding constants (`+64 >> 7` for the 8-tap,
//! `+8 >> 4` for bilinear, `+4/+8/+16/+32 >> log2` for DC, `F = 4`,
//! `E/I/H <<= 2`, `av_clip_intp2(a, 9)` in the loop filter).  The 8-tap and
//! bilinear MC sums are accumulated in `i64` (the C uses `int`, which cannot
//! overflow for valid 10-bit pixels; the result is identical).
//!
//! # Documented limits
//!
//! * Scalar C reference only; no SIMD.
//! * Only `BIT_DEPTH == 10` (the 8/12-bit instantiations live in
//!   `vp9dsp_8bpp.rs` / `vp9dsp_12bpp.rs`).
//! * The C `av_assert*` debug checks are not reproduced (they do not affect
//!   output).
//! * `ff_vp9_subpel_filters` is embedded below in the C memory order
//!   (`[FILTER_8TAP_SMOOTH, FILTER_8TAP_REGULAR, FILTER_8TAP_SHARP]`, i.e. the
//!   designated-initializer order of `vp9dsp.c`).

#![allow(clippy::all, clippy::pedantic)]
#![allow(non_upper_case_globals)]

// ============================================================================
// Constants (vp9.h)
// ============================================================================

// enum TxfmMode
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const N_TXFM_SIZES: usize = 4;
pub const TX_SWITCHABLE: usize = N_TXFM_SIZES;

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
pub const FILTER_SWITCHABLE: usize = N_FILTERS;

/// `BIT_DEPTH` for this instantiation.
pub const BIT_DEPTH: u32 = 10;
/// `av_clip_uintp2(a, BIT_DEPTH)` maximum.
const PIXEL_MAX: i64 = (1 << BIT_DEPTH) - 1;

// ============================================================================
// ff_vp9_subpel_filters[3][16][8] (vp9dsp.c) — C memory order:
// [FILTER_8TAP_SMOOTH, FILTER_8TAP_REGULAR, FILTER_8TAP_SHARP].
// ============================================================================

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
// Bounds-checked byte / pixel / coefficient access
// ============================================================================

/// Read a native-endian `u16` at byte offset `off` (0 if out of range).
#[inline]
fn rd_u16(buf: &[u8], off: isize) -> u16 {
    if off < 0 {
        return 0;
    }
    let o = off as usize;
    if o + 1 < buf.len() {
        u16::from_ne_bytes([buf[o], buf[o + 1]])
    } else {
        0
    }
}

/// Write a native-endian `u16` at byte offset `off` (dropped if out of range).
#[inline]
fn wr_u16(buf: &mut [u8], off: isize, v: u16) {
    if off < 0 {
        return;
    }
    let o = off as usize;
    if o + 1 < buf.len() {
        let b = v.to_ne_bytes();
        buf[o] = b[0];
        buf[o + 1] = b[1];
    }
}

/// Read a native-endian `u32` at byte offset `off` (0 if out of range).
#[inline]
fn rd_u32(buf: &[u8], off: isize) -> u32 {
    if off < 0 {
        return 0;
    }
    let o = off as usize;
    if o + 3 < buf.len() {
        u32::from_ne_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
    } else {
        0
    }
}

/// Write a native-endian `u32` at byte offset `off` (dropped if out of range).
#[inline]
fn wr_u32(buf: &mut [u8], off: isize, v: u32) {
    if off < 0 {
        return;
    }
    let o = off as usize;
    if o + 3 < buf.len() {
        let b = v.to_ne_bytes();
        buf[o..o + 4].copy_from_slice(&b);
    }
}

/// Read a native-endian `u64` at byte offset `off` (0 if out of range).
#[inline]
fn rd_u64(buf: &[u8], off: isize) -> u64 {
    if off < 0 {
        return 0;
    }
    let o = off as usize;
    if o + 7 < buf.len() {
        u64::from_ne_bytes([
            buf[o], buf[o + 1], buf[o + 2], buf[o + 3], buf[o + 4], buf[o + 5], buf[o + 6],
            buf[o + 7],
        ])
    } else {
        0
    }
}

/// Write a native-endian `u64` at byte offset `off` (dropped if out of range).
#[inline]
fn wr_u64(buf: &mut [u8], off: isize, v: u64) {
    if off < 0 {
        return;
    }
    let o = off as usize;
    if o + 7 < buf.len() {
        let b = v.to_ne_bytes();
        buf[o..o + 8].copy_from_slice(&b);
    }
}

/// `av_clip_pixel(a)` = `av_clip_uintp2(a, 10)`.
#[inline]
fn clip_pixel(a: i64) -> u16 {
    a.clamp(0, PIXEL_MAX) as u16
}

/// `av_clip_intp2(a, 9)` (the loop-filter clamp).
#[inline]
fn clip_intp2(a: i32) -> i32 {
    if (a.wrapping_add(1 << 9) & !((2 << 9) - 1)) != 0 {
        (a >> 31) ^ ((1 << 9) - 1)
    } else {
        a
    }
}

/// `rnd_avg64(a, b)` (rnd_avg.h): per-`u16`-lane `(a + b + 1) >> 1`.
#[inline]
fn rnd_avg64(a: u64, b: u64) -> u64 {
    (a | b) - (((a ^ b) & !0x0001_0001_0001_0001u64) >> 1)
}

/// `top[i]` pixel from the C `a_buf` (top[-1] at byte 30, top[0] at byte 32).
#[inline]
fn top_at(top: &[u8], i: isize) -> u16 {
    rd_u16(top, 32 + 2 * i)
}

/// `left[i]` pixel from the C `l` buffer.
#[inline]
fn left_at(left: &[u8], i: usize) -> u16 {
    rd_u16(left, 2 * i as isize)
}

/// `DST(x, y)` for a `u16` plane with byte `stride`.
#[inline]
fn dst_at(dst: &mut [u8], stride: usize, x: usize, y: usize) -> isize {
    y as isize * stride as isize + x as isize * 2
}

// ============================================================================
// Intra predictors (vp9dsp_template.c)
//
// `top` is the C `a_buf` (96 bytes); `top[i]` = top_at(top, i).
// `left` is the C `l` buffer (64 bytes); `left[i]` = left_at(left, i).
// `stride` is the byte stride.
// ============================================================================

pub fn vert_4x4(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let p = [
        top_at(top, 0),
        top_at(top, 1),
        top_at(top, 2),
        top_at(top, 3),
    ];
    for y in 0..4 {
        for x in 0..4 {
            wr_u16(dst, dst_at(dst, stride, x, y), p[x]);
        }
    }
}

pub fn vert_8x8(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let p: [u16; 8] = std::array::from_fn(|x| top_at(top, x as isize));
    for y in 0..8 {
        for x in 0..8 {
            wr_u16(dst, dst_at(dst, stride, x, y), p[x]);
        }
    }
}

pub fn vert_16x16(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let p: [u16; 16] = std::array::from_fn(|x| top_at(top, x as isize));
    for y in 0..16 {
        for x in 0..16 {
            wr_u16(dst, dst_at(dst, stride, x, y), p[x]);
        }
    }
}

pub fn vert_32x32(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let p: [u16; 32] = std::array::from_fn(|x| top_at(top, x as isize));
    for y in 0..32 {
        for x in 0..32 {
            wr_u16(dst, dst_at(dst, stride, x, y), p[x]);
        }
    }
}

pub fn hor_4x4(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    for y in 0..4 {
        let v = left_at(left, 3 - y);
        for x in 0..4 {
            wr_u16(dst, dst_at(dst, stride, x, y), v);
        }
    }
}

pub fn hor_8x8(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    for y in 0..8 {
        let v = left_at(left, 7 - y);
        for x in 0..8 {
            wr_u16(dst, dst_at(dst, stride, x, y), v);
        }
    }
}

pub fn hor_16x16(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    for y in 0..16 {
        let v = left_at(left, 15 - y);
        for x in 0..16 {
            wr_u16(dst, dst_at(dst, stride, x, y), v);
        }
    }
}

pub fn hor_32x32(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    for y in 0..32 {
        let v = left_at(left, 31 - y);
        for x in 0..32 {
            wr_u16(dst, dst_at(dst, stride, x, y), v);
        }
    }
}

pub fn tm_4x4(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let tl = i32::from(top_at(top, -1));
    for y in 0..4 {
        let l_m_tl = i32::from(left_at(left, 3 - y)) - tl;
        for x in 0..4 {
            let v = i32::from(top_at(top, x as isize)) + l_m_tl;
            wr_u16(dst, dst_at(dst, stride, x, y), clip_pixel(i64::from(v)));
        }
    }
}

pub fn tm_8x8(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let tl = i32::from(top_at(top, -1));
    for y in 0..8 {
        let l_m_tl = i32::from(left_at(left, 7 - y)) - tl;
        for x in 0..8 {
            let v = i32::from(top_at(top, x as isize)) + l_m_tl;
            wr_u16(dst, dst_at(dst, stride, x, y), clip_pixel(i64::from(v)));
        }
    }
}

pub fn tm_16x16(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let tl = i32::from(top_at(top, -1));
    for y in 0..16 {
        let l_m_tl = i32::from(left_at(left, 15 - y)) - tl;
        for x in 0..16 {
            let v = i32::from(top_at(top, x as isize)) + l_m_tl;
            wr_u16(dst, dst_at(dst, stride, x, y), clip_pixel(i64::from(v)));
        }
    }
}

pub fn tm_32x32(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let tl = i32::from(top_at(top, -1));
    for y in 0..32 {
        let l_m_tl = i32::from(left_at(left, 31 - y)) - tl;
        for x in 0..32 {
            let v = i32::from(top_at(top, x as isize)) + l_m_tl;
            wr_u16(dst, dst_at(dst, stride, x, y), clip_pixel(i64::from(v)));
        }
    }
}

pub fn dc_4x4(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let dc: u16 = ((left_at(left, 0) as u32
        + left_at(left, 1) as u32
        + left_at(left, 2) as u32
        + left_at(left, 3) as u32
        + top_at(top, 0) as u32
        + top_at(top, 1) as u32
        + top_at(top, 2) as u32
        + top_at(top, 3) as u32
        + 4)
        >> 3) as u16;
    for y in 0..4 {
        for x in 0..4 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_8x8(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let mut s: u32 = 8;
    for i in 0..8 {
        s += left_at(left, i) as u32 + top_at(top, i as isize) as u32;
    }
    let dc = (s >> 4) as u16;
    for y in 0..8 {
        for x in 0..8 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_16x16(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let mut s: u32 = 16;
    for i in 0..16 {
        s += left_at(left, i) as u32 + top_at(top, i as isize) as u32;
    }
    let dc = (s >> 5) as u16;
    for y in 0..16 {
        for x in 0..16 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_32x32(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let mut s: u32 = 32;
    for i in 0..32 {
        s += left_at(left, i) as u32 + top_at(top, i as isize) as u32;
    }
    let dc = (s >> 6) as u16;
    for y in 0..32 {
        for x in 0..32 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_left_4x4(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    let dc: u16 = ((left_at(left, 0) as u32
        + left_at(left, 1) as u32
        + left_at(left, 2) as u32
        + left_at(left, 3) as u32
        + 2)
        >> 2) as u16;
    for y in 0..4 {
        for x in 0..4 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_left_8x8(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    let mut s: u32 = 4;
    for i in 0..8 {
        s += left_at(left, i) as u32;
    }
    let dc = (s >> 3) as u16;
    for y in 0..8 {
        for x in 0..8 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_left_16x16(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    let mut s: u32 = 8;
    for i in 0..16 {
        s += left_at(left, i) as u32;
    }
    let dc = (s >> 4) as u16;
    for y in 0..16 {
        for x in 0..16 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_left_32x32(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    let mut s: u32 = 16;
    for i in 0..32 {
        s += left_at(left, i) as u32;
    }
    let dc = (s >> 5) as u16;
    for y in 0..32 {
        for x in 0..32 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_top_4x4(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let dc: u16 = ((top_at(top, 0) as u32
        + top_at(top, 1) as u32
        + top_at(top, 2) as u32
        + top_at(top, 3) as u32
        + 2)
        >> 2) as u16;
    for y in 0..4 {
        for x in 0..4 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_top_8x8(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let mut s: u32 = 4;
    for i in 0..8 {
        s += top_at(top, i as isize) as u32;
    }
    let dc = (s >> 3) as u16;
    for y in 0..8 {
        for x in 0..8 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_top_16x16(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let mut s: u32 = 8;
    for i in 0..16 {
        s += top_at(top, i as isize) as u32;
    }
    let dc = (s >> 4) as u16;
    for y in 0..16 {
        for x in 0..16 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

pub fn dc_top_32x32(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let mut s: u32 = 16;
    for i in 0..32 {
        s += top_at(top, i as isize) as u32;
    }
    let dc = (s >> 5) as u16;
    for y in 0..32 {
        for x in 0..32 {
            wr_u16(dst, dst_at(dst, stride, x, y), dc);
        }
    }
}

/// `dc_128_##sz##_c`: fill with `128 << (BIT_DEPTH - 8)` = 512.
pub fn dc_128_4x4(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 4, 512);
}
pub fn dc_128_8x8(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 8, 512);
}
pub fn dc_128_16x16(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 16, 512);
}
pub fn dc_128_32x32(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 32, 512);
}

/// `dc_127_##sz##_c`: fill with `(128 << (BIT_DEPTH - 8)) - 1` = 511.
pub fn dc_127_4x4(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 4, 511);
}
pub fn dc_127_8x8(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 8, 511);
}
pub fn dc_127_16x16(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 16, 511);
}
pub fn dc_127_32x32(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 32, 511);
}

/// `dc_129_##sz##_c`: fill with `(128 << (BIT_DEPTH - 8)) + 1` = 513.
pub fn dc_129_4x4(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 4, 513);
}
pub fn dc_129_8x8(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 8, 513);
}
pub fn dc_129_16x16(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 16, 513);
}
pub fn dc_129_32x32(dst: &mut [u8], stride: usize, _left: &[u8], _top: &[u8]) {
    dc_fill(dst, stride, 32, 513);
}

#[inline]
fn dc_fill(dst: &mut [u8], stride: usize, size: usize, v: u16) {
    for y in 0..size {
        for x in 0..size {
            wr_u16(dst, dst_at(dst, stride, x, y), v);
        }
    }
}

// ---- diag_downleft ----

pub fn diag_downleft_4x4(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let a: [i32; 8] = std::array::from_fn(|i| i32::from(top_at(top, i as isize)));
    let (a0, a1, a2, a3, a4, a5, a6, a7) = (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    let d = |x: usize, y: usize, v: i32| {
        wr_u16(dst, dst_at(dst, stride, x, y), v as u16);
    };
    d(0, 0, (a0 + a1 * 2 + a2 + 2) >> 2);
    d(1, 0, (a1 + a2 * 2 + a3 + 2) >> 2);
    d(0, 1, (a1 + a2 * 2 + a3 + 2) >> 2);
    d(2, 0, (a2 + a3 * 2 + a4 + 2) >> 2);
    d(1, 1, (a2 + a3 * 2 + a4 + 2) >> 2);
    d(0, 2, (a2 + a3 * 2 + a4 + 2) >> 2);
    d(3, 0, (a3 + a4 * 2 + a5 + 2) >> 2);
    d(2, 1, (a3 + a4 * 2 + a5 + 2) >> 2);
    d(1, 2, (a3 + a4 * 2 + a5 + 2) >> 2);
    d(0, 3, (a3 + a4 * 2 + a5 + 2) >> 2);
    d(3, 1, (a4 + a5 * 2 + a6 + 2) >> 2);
    d(2, 2, (a4 + a5 * 2 + a6 + 2) >> 2);
    d(1, 3, (a4 + a5 * 2 + a6 + 2) >> 2);
    d(3, 2, (a5 + a6 * 2 + a7 + 2) >> 2);
    d(2, 3, (a5 + a6 * 2 + a7 + 2) >> 2);
    d(3, 3, a7);
}

/// `def_diag_downleft(size)` for size 8/16/32.
macro_rules! def_diag_downleft {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
            let size = $size;
            let mut v = [0u16; 32];
            for i in 0..size - 2 {
                v[i] = ((top_at(top, i as isize) as u32
                    + top_at(top, i as isize + 1) as u32 * 2
                    + top_at(top, i as isize + 2) as u32
                    + 2)
                    >> 2) as u16;
            }
            v[size - 2] = ((top_at(top, size as isize - 2) as u32
                + top_at(top, size as isize - 1) as u32 * 3
                + 2)
                >> 2) as u16;
            let last = top_at(top, size as isize - 1);
            for j in 0..size {
                for x in 0..size - 1 - j {
                    wr_u16(dst, dst_at(dst, stride, x, j), v[j + x]);
                }
                for x in size - 1 - j..size {
                    wr_u16(dst, dst_at(dst, stride, x, j), last);
                }
            }
        }
    };
}

def_diag_downleft!(diag_downleft_8x8, 8);
def_diag_downleft!(diag_downleft_16x16, 16);
def_diag_downleft!(diag_downleft_32x32, 32);

// ---- diag_downright ----

pub fn diag_downright_4x4(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let tl = i32::from(top_at(top, -1));
    let a0 = i32::from(top_at(top, 0));
    let a1 = i32::from(top_at(top, 1));
    let a2 = i32::from(top_at(top, 2));
    let a3 = i32::from(top_at(top, 3));
    let l0 = i32::from(left_at(left, 3));
    let l1 = i32::from(left_at(left, 2));
    let l2 = i32::from(left_at(left, 1));
    let l3 = i32::from(left_at(left, 0));
    let d = |x: usize, y: usize, v: i32| {
        wr_u16(dst, dst_at(dst, stride, x, y), v as u16);
    };
    d(0, 3, (l1 + l2 * 2 + l3 + 2) >> 2);
    d(0, 2, (l0 + l1 * 2 + l2 + 2) >> 2);
    d(1, 3, (l0 + l1 * 2 + l2 + 2) >> 2);
    d(0, 1, (tl + l0 * 2 + l1 + 2) >> 2);
    d(1, 2, (tl + l0 * 2 + l1 + 2) >> 2);
    d(2, 3, (tl + l0 * 2 + l1 + 2) >> 2);
    d(0, 0, (l0 + tl * 2 + a0 + 2) >> 2);
    d(1, 1, (l0 + tl * 2 + a0 + 2) >> 2);
    d(2, 2, (l0 + tl * 2 + a0 + 2) >> 2);
    d(3, 3, (l0 + tl * 2 + a0 + 2) >> 2);
    d(1, 0, (tl + a0 * 2 + a1 + 2) >> 2);
    d(2, 1, (tl + a0 * 2 + a1 + 2) >> 2);
    d(3, 2, (tl + a0 * 2 + a1 + 2) >> 2);
    d(2, 0, (a0 + a1 * 2 + a2 + 2) >> 2);
    d(3, 1, (a0 + a1 * 2 + a2 + 2) >> 2);
    d(3, 0, (a1 + a2 * 2 + a3 + 2) >> 2);
}

/// `def_diag_downright(size)` for size 8/16/32.
macro_rules! def_diag_downright {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
            let size = $size;
            let mut v = [0u16; 64];
            for i in 0..size - 2 {
                v[i] = ((left_at(left, i) as u32
                    + left_at(left, i + 1) as u32 * 2
                    + left_at(left, i + 2) as u32
                    + 2)
                    >> 2) as u16;
                v[size + 1 + i] = ((top_at(top, i as isize) as u32
                    + top_at(top, i as isize + 1) as u32 * 2
                    + top_at(top, i as isize + 2) as u32
                    + 2)
                    >> 2) as u16;
            }
            v[size - 2] = ((left_at(left, size - 2) as u32
                + left_at(left, size - 1) as u32 * 2
                + top_at(top, -1) as u32
                + 2)
                >> 2) as u16;
            v[size - 1] = ((left_at(left, size - 1) as u32
                + top_at(top, -1) as u32 * 2
                + top_at(top, 0) as u32
                + 2)
                >> 2) as u16;
            v[size] = ((top_at(top, -1) as u32
                + top_at(top, 0) as u32 * 2
                + top_at(top, 1) as u32
                + 2)
                >> 2) as u16;
            for j in 0..size {
                for x in 0..size {
                    wr_u16(dst, dst_at(dst, stride, x, j), v[size - 1 - j + x]);
                }
            }
        }
    };
}

def_diag_downright!(diag_downright_8x8, 8);
def_diag_downright!(diag_downright_16x16, 16);
def_diag_downright!(diag_downright_32x32, 32);

// ---- vert_right ----

pub fn vert_right_4x4(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let tl = i32::from(top_at(top, -1));
    let a0 = i32::from(top_at(top, 0));
    let a1 = i32::from(top_at(top, 1));
    let a2 = i32::from(top_at(top, 2));
    let a3 = i32::from(top_at(top, 3));
    let l0 = i32::from(left_at(left, 3));
    let l1 = i32::from(left_at(left, 2));
    let l2 = i32::from(left_at(left, 1));
    let d = |x: usize, y: usize, v: i32| {
        wr_u16(dst, dst_at(dst, stride, x, y), v as u16);
    };
    d(0, 3, (l0 + l1 * 2 + l2 + 2) >> 2);
    d(0, 2, (tl + l0 * 2 + l1 + 2) >> 2);
    d(0, 0, (tl + a0 + 1) >> 1);
    d(1, 2, (tl + a0 + 1) >> 1);
    d(0, 1, (l0 + tl * 2 + a0 + 2) >> 2);
    d(1, 3, (l0 + tl * 2 + a0 + 2) >> 2);
    d(1, 0, (a0 + a1 + 1) >> 1);
    d(2, 2, (a0 + a1 + 1) >> 1);
    d(1, 1, (tl + a0 * 2 + a1 + 2) >> 2);
    d(2, 3, (tl + a0 * 2 + a1 + 2) >> 2);
    d(2, 0, (a1 + a2 + 1) >> 1);
    d(3, 2, (a1 + a2 + 1) >> 1);
    d(2, 1, (a0 + a1 * 2 + a2 + 2) >> 2);
    d(3, 3, (a0 + a1 * 2 + a2 + 2) >> 2);
    d(3, 0, (a2 + a3 + 1) >> 1);
    d(3, 1, (a1 + a2 * 2 + a3 + 2) >> 2);
}

/// `def_vert_right(size)` for size 8/16/32.
macro_rules! def_vert_right {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
            let size = $size;
            let half = size / 2;
            let mut ve = [0u16; 48];
            let mut vo = [0u16; 48];
            for i in 0..half - 2 {
                vo[i] = ((left_at(left, i * 2 + 3) as u32
                    + left_at(left, i * 2 + 2) as u32 * 2
                    + left_at(left, i * 2 + 1) as u32
                    + 2)
                    >> 2) as u16;
                ve[i] = ((left_at(left, i * 2 + 4) as u32
                    + left_at(left, i * 2 + 3) as u32 * 2
                    + left_at(left, i * 2 + 2) as u32
                    + 2)
                    >> 2) as u16;
            }
            vo[half - 2] = ((left_at(left, size - 1) as u32
                + left_at(left, size - 2) as u32 * 2
                + left_at(left, size - 3) as u32
                + 2)
                >> 2) as u16;
            ve[half - 2] = ((top_at(top, -1) as u32
                + left_at(left, size - 1) as u32 * 2
                + left_at(left, size - 2) as u32
                + 2)
                >> 2) as u16;
            ve[half - 1] = ((top_at(top, -1) as u32 + top_at(top, 0) as u32 + 1) >> 1) as u16;
            vo[half - 1] = ((left_at(left, size - 1) as u32
                + top_at(top, -1) as u32 * 2
                + top_at(top, 0) as u32
                + 2)
                >> 2) as u16;
            for i in 0..size - 1 {
                ve[half + i] = ((top_at(top, i as isize) as u32
                    + top_at(top, i as isize + 1) as u32
                    + 1)
                    >> 1) as u16;
                vo[half + i] = ((top_at(top, i as isize - 1) as u32
                    + top_at(top, i as isize) as u32 * 2
                    + top_at(top, i as isize + 1) as u32
                    + 2)
                    >> 2) as u16;
            }
            for j in 0..half {
                for x in 0..size {
                    wr_u16(dst, dst_at(dst, stride, x, j * 2), ve[half - 1 - j + x]);
                    wr_u16(dst, dst_at(dst, stride, x, j * 2 + 1), vo[half - 1 - j + x]);
                }
            }
        }
    };
}

def_vert_right!(vert_right_8x8, 8);
def_vert_right!(vert_right_16x16, 16);
def_vert_right!(vert_right_32x32, 32);

// ---- hor_down ----

pub fn hor_down_4x4(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let l0 = i32::from(left_at(left, 3));
    let l1 = i32::from(left_at(left, 2));
    let l2 = i32::from(left_at(left, 1));
    let l3 = i32::from(left_at(left, 0));
    let tl = i32::from(top_at(top, -1));
    let a0 = i32::from(top_at(top, 0));
    let a1 = i32::from(top_at(top, 1));
    let a2 = i32::from(top_at(top, 2));
    let d = |x: usize, y: usize, v: i32| {
        wr_u16(dst, dst_at(dst, stride, x, y), v as u16);
    };
    d(2, 0, (tl + a0 * 2 + a1 + 2) >> 2);
    d(3, 0, (a0 + a1 * 2 + a2 + 2) >> 2);
    d(0, 0, (tl + l0 + 1) >> 1);
    d(2, 1, (tl + l0 + 1) >> 1);
    d(1, 0, (a0 + tl * 2 + l0 + 2) >> 2);
    d(3, 1, (a0 + tl * 2 + l0 + 2) >> 2);
    d(0, 1, (l0 + l1 + 1) >> 1);
    d(2, 2, (l0 + l1 + 1) >> 1);
    d(1, 1, (tl + l0 * 2 + l1 + 2) >> 2);
    d(3, 2, (tl + l0 * 2 + l1 + 2) >> 2);
    d(0, 2, (l1 + l2 + 1) >> 1);
    d(2, 3, (l1 + l2 + 1) >> 1);
    d(1, 2, (l0 + l1 * 2 + l2 + 2) >> 2);
    d(3, 3, (l0 + l1 * 2 + l2 + 2) >> 2);
    d(0, 3, (l2 + l3 + 1) >> 1);
    d(1, 3, (l1 + l2 * 2 + l3 + 2) >> 2);
}

/// `def_hor_down(size)` for size 8/16/32.
macro_rules! def_hor_down {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
            let size = $size;
            let mut v = [0u16; 96];
            for i in 0..size - 2 {
                v[i * 2] = ((left_at(left, i + 1) as u32 + left_at(left, i) as u32 + 1) >> 1)
                    as u16;
                v[i * 2 + 1] = ((left_at(left, i + 2) as u32
                    + left_at(left, i + 1) as u32 * 2
                    + left_at(left, i) as u32
                    + 2)
                    >> 2) as u16;
                v[size * 2 + i] = ((top_at(top, i as isize - 1) as u32
                    + top_at(top, i as isize) as u32 * 2
                    + top_at(top, i as isize + 1) as u32
                    + 2)
                    >> 2) as u16;
            }
            v[size * 2 - 2] = ((top_at(top, -1) as u32 + left_at(left, size - 1) as u32 + 1)
                >> 1) as u16;
            v[size * 2 - 4] = ((left_at(left, size - 1) as u32
                + left_at(left, size - 2) as u32
                + 1)
                >> 1) as u16;
            v[size * 2 - 1] = ((top_at(top, 0) as u32
                + top_at(top, -1) as u32 * 2
                + left_at(left, size - 1) as u32
                + 2)
                >> 2) as u16;
            v[size * 2 - 3] = ((top_at(top, -1) as u32
                + left_at(left, size - 1) as u32 * 2
                + left_at(left, size - 2) as u32
                + 2)
                >> 2) as u16;
            for j in 0..size {
                for x in 0..size {
                    wr_u16(dst, dst_at(dst, stride, x, j), v[size * 2 - 2 - j * 2 + x]);
                }
            }
        }
    };
}

def_hor_down!(hor_down_8x8, 8);
def_hor_down!(hor_down_16x16, 16);
def_hor_down!(hor_down_32x32, 32);

// ---- vert_left ----

pub fn vert_left_4x4(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
    let a: [i32; 7] = std::array::from_fn(|i| i32::from(top_at(top, i as isize)));
    let (a0, a1, a2, a3, a4, a5, a6) = (a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
    let d = |x: usize, y: usize, v: i32| {
        wr_u16(dst, dst_at(dst, stride, x, y), v as u16);
    };
    d(0, 0, (a0 + a1 + 1) >> 1);
    d(0, 1, (a0 + a1 * 2 + a2 + 2) >> 2);
    d(1, 0, (a1 + a2 + 1) >> 1);
    d(0, 2, (a1 + a2 + 1) >> 1);
    d(1, 1, (a1 + a2 * 2 + a3 + 2) >> 2);
    d(0, 3, (a1 + a2 * 2 + a3 + 2) >> 2);
    d(2, 0, (a2 + a3 + 1) >> 1);
    d(1, 2, (a2 + a3 + 1) >> 1);
    d(2, 1, (a2 + a3 * 2 + a4 + 2) >> 2);
    d(1, 3, (a2 + a3 * 2 + a4 + 2) >> 2);
    d(3, 0, (a3 + a4 + 1) >> 1);
    d(2, 2, (a3 + a4 + 1) >> 1);
    d(3, 1, (a3 + a4 * 2 + a5 + 2) >> 2);
    d(2, 3, (a3 + a4 * 2 + a5 + 2) >> 2);
    d(3, 2, (a4 + a5 + 1) >> 1);
    d(3, 3, (a4 + a5 * 2 + a6 + 2) >> 2);
}

/// `def_vert_left(size)` for size 8/16/32.
macro_rules! def_vert_left {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], stride: usize, _left: &[u8], top: &[u8]) {
            let size = $size;
            let mut ve = [0u16; 32];
            let mut vo = [0u16; 32];
            for i in 0..size - 2 {
                ve[i] = ((top_at(top, i as isize) as u32
                    + top_at(top, i as isize + 1) as u32
                    + 1)
                    >> 1) as u16;
                vo[i] = ((top_at(top, i as isize) as u32
                    + top_at(top, i as isize + 1) as u32 * 2
                    + top_at(top, i as isize + 2) as u32
                    + 2)
                    >> 2) as u16;
            }
            ve[size - 2] = ((top_at(top, size as isize - 2) as u32
                + top_at(top, size as isize - 1) as u32
                + 1)
                >> 1) as u16;
            vo[size - 2] = ((top_at(top, size as isize - 2) as u32
                + top_at(top, size as isize - 1) as u32 * 3
                + 2)
                >> 2) as u16;
            let last = top_at(top, size as isize - 1);
            for j in 0..size / 2 {
                for x in 0..size - j - 1 {
                    wr_u16(dst, dst_at(dst, stride, x, j * 2), ve[j + x]);
                    wr_u16(dst, dst_at(dst, stride, x, j * 2 + 1), vo[j + x]);
                }
                for x in size - j - 1..size {
                    wr_u16(dst, dst_at(dst, stride, x, j * 2), last);
                    wr_u16(dst, dst_at(dst, stride, x, j * 2 + 1), last);
                }
            }
        }
    };
}

def_vert_left!(vert_left_8x8, 8);
def_vert_left!(vert_left_16x16, 16);
def_vert_left!(vert_left_32x32, 32);

// ---- hor_up ----

pub fn hor_up_4x4(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
    let l0 = i32::from(left_at(left, 0));
    let l1 = i32::from(left_at(left, 1));
    let l2 = i32::from(left_at(left, 2));
    let l3 = i32::from(left_at(left, 3));
    let d = |x: usize, y: usize, v: i32| {
        wr_u16(dst, dst_at(dst, stride, x, y), v as u16);
    };
    d(0, 0, (l0 + l1 + 1) >> 1);
    d(1, 0, (l0 + l1 * 2 + l2 + 2) >> 2);
    d(0, 1, (l1 + l2 + 1) >> 1);
    d(2, 0, (l1 + l2 + 1) >> 1);
    d(1, 1, (l1 + l2 * 2 + l3 + 2) >> 2);
    d(3, 0, (l1 + l2 * 2 + l3 + 2) >> 2);
    d(0, 2, (l2 + l3 + 1) >> 1);
    d(2, 1, (l2 + l3 + 1) >> 1);
    d(1, 2, (l2 + l3 * 3 + 2) >> 2);
    d(3, 1, (l2 + l3 * 3 + 2) >> 2);
    d(0, 3, l3);
    d(1, 3, l3);
    d(2, 2, l3);
    d(2, 3, l3);
    d(3, 2, l3);
    d(3, 3, l3);
}

/// `def_hor_up(size)` for size 8/16/32.
macro_rules! def_hor_up {
    ($name:ident, $size:expr) => {
        pub fn $name(dst: &mut [u8], stride: usize, left: &[u8], _top: &[u8]) {
            let size = $size;
            let mut v = [0u16; 64];
            for i in 0..size - 2 {
                v[i * 2] = ((left_at(left, i) as u32 + left_at(left, i + 1) as u32 + 1) >> 1)
                    as u16;
                v[i * 2 + 1] = ((left_at(left, i) as u32
                    + left_at(left, i + 1) as u32 * 2
                    + left_at(left, i + 2) as u32
                    + 2)
                    >> 2) as u16;
            }
            v[size * 2 - 4] = ((left_at(left, size - 2) as u32
                + left_at(left, size - 1) as u32
                + 1)
                >> 1) as u16;
            v[size * 2 - 3] = ((left_at(left, size - 2) as u32
                + left_at(left, size - 1) as u32 * 3
                + 2)
                >> 2) as u16;
            for j in 0..size / 2 {
                for x in 0..size {
                    wr_u16(dst, dst_at(dst, stride, x, j), v[j * 2 + x]);
                }
            }
            let last = left_at(left, size - 1);
            for j in size / 2..size {
                let n = size * 2 - 2 - j * 2;
                for x in 0..n {
                    wr_u16(dst, dst_at(dst, stride, x, j), v[j * 2 + x]);
                }
                for x in n..size {
                    wr_u16(dst, dst_at(dst, stride, x, j), last);
                }
            }
        }
    };
}

def_hor_up!(hor_up_8x8, 8);
def_hor_up!(hor_up_16x16, 16);
def_hor_up!(hor_up_32x32, 32);

// ============================================================================
// Inverse transforms (vp9dsp_template.c)
//
// dctcoef = i32, dctint = i64.  The 1-D kernels read a gathered i32 column /
// row and write i32 outputs (truncated exactly like the C `dctcoef` arrays).
// ============================================================================

/// Transform kind selector for [`tx_1d`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum TxfmKind {
    Dct,
    Adst,
    Wht,
}

// The C `dctint` is `int64_t`; the `U`-suffixed constants are `unsigned int`
// which promote to signed `int64_t` (the other operand is always `dctint`),
// so every intermediate is *signed* i64 arithmetic.  These helpers mirror the
// C two's-complement wrapping exactly.
#[inline]
fn dm(a: i64, b: i64) -> i64 {
    a.wrapping_mul(b)
}
#[inline]
fn da(a: i64, b: i64) -> i64 {
    a.wrapping_add(b)
}
#[inline]
fn ds(a: i64, b: i64) -> i64 {
    a.wrapping_sub(b)
}
#[inline]
fn dn(a: i64) -> i64 {
    a.wrapping_neg()
}
/// `(x + (1 << 13)) >> 14` (arithmetic shift).
#[inline]
fn r14(x: i64) -> i64 {
    x.wrapping_add(1 << 13) >> 14
}
/// `x >> 14` (arithmetic shift).
#[inline]
fn sh14(x: i64) -> i64 {
    x >> 14
}

fn idct4_1d(inp: &[i32], out: &mut [i32], _pass: usize) {
    let i = |x: usize| -> i64 { i64::from(inp[x]) };
    let t0 = r14(dm(da(i(0), i(2)), 11585));
    let t1 = r14(dm(ds(i(0), i(2)), 11585));
    let t2 = r14(ds(dm(i(1), 6270), dm(i(3), 15137)));
    let t3 = r14(da(dm(i(1), 15137), dm(i(3), 6270)));
    out[0] = da(t0, t3) as i32;
    out[1] = da(t1, t2) as i32;
    out[2] = ds(t1, t2) as i32;
    out[3] = ds(t0, t3) as i32;
}

fn iadst4_1d(inp: &[i32], out: &mut [i32], _pass: usize) {
    let i = |x: usize| -> i64 { i64::from(inp[x]) };
    let t0 = da(da(dm(5283, i(0)), dm(15212, i(2))), dm(9929, i(3)));
    let t1 = ds(ds(dm(9929, i(0)), dm(5283, i(2))), dm(15212, i(3)));
    let t2 = dm(13377, da(ds(i(0), i(2)), i(3)));
    let t3 = dm(13377, i(1));
    out[0] = sh14(da(da(t0, t3), 1 << 13)) as i32;
    out[1] = sh14(da(da(t1, t3), 1 << 13)) as i32;
    out[2] = sh14(da(t2, 1 << 13)) as i32;
    out[3] = sh14(da(ds(da(t0, t1), t3), 1 << 13)) as i32;
}

fn idct8_1d(inp: &[i32], out: &mut [i32], _pass: usize) {
    let i = |x: usize| -> i64 { i64::from(inp[x]) };
    let t0a = r14(dm(da(i(0), i(4)), 11585));
    let t1a = r14(dm(ds(i(0), i(4)), 11585));
    let t2a = r14(ds(dm(i(2), 6270), dm(i(6), 15137)));
    let t3a = r14(da(dm(i(2), 15137), dm(i(6), 6270)));
    let t4a = r14(ds(dm(i(1), 3196), dm(i(7), 16069)));
    let t5a = r14(ds(dm(i(5), 13623), dm(i(3), 9102)));
    let t6a = r14(da(dm(i(5), 9102), dm(i(3), 13623)));
    let t7a = r14(da(dm(i(1), 16069), dm(i(7), 3196)));

    let t0 = da(t0a, t3a);
    let t1 = da(t1a, t2a);
    let t2 = ds(t1a, t2a);
    let t3 = ds(t0a, t3a);
    let t4 = da(t4a, t5a);
    let t5a = ds(t4a, t5a);
    let t7 = da(t7a, t6a);
    let t6a = ds(t7a, t6a);

    let t5 = r14(dm(ds(t6a, t5a), 11585));
    let t6 = r14(dm(da(t6a, t5a), 11585));

    out[0] = da(t0, t7) as i32;
    out[1] = da(t1, t6) as i32;
    out[2] = da(t2, t5) as i32;
    out[3] = da(t3, t4) as i32;
    out[4] = ds(t3, t4) as i32;
    out[5] = ds(t2, t5) as i32;
    out[6] = ds(t1, t6) as i32;
    out[7] = ds(t0, t7) as i32;
}

fn iadst8_1d(inp: &[i32], out: &mut [i32], _pass: usize) {
    let i = |x: usize| -> i64 { i64::from(inp[x]) };
    let t0a = da(dm(16305, i(7)), dm(1606, i(0)));
    let t1a = ds(dm(1606, i(7)), dm(16305, i(0)));
    let t2a = da(dm(14449, i(5)), dm(7723, i(2)));
    let t3a = ds(dm(7723, i(5)), dm(14449, i(2)));
    let t4a = da(dm(10394, i(3)), dm(12665, i(4)));
    let t5a = ds(dm(12665, i(3)), dm(10394, i(4)));
    let t6a = da(dm(4756, i(1)), dm(15679, i(6)));
    let t7a = ds(dm(15679, i(1)), dm(4756, i(6)));

    let t0 = sh14(da(da(t0a, t4a), 1 << 13));
    let t1 = sh14(da(da(t1a, t5a), 1 << 13));
    let t2 = sh14(da(da(t2a, t6a), 1 << 13));
    let t3 = sh14(da(da(t3a, t7a), 1 << 13));
    let t4 = sh14(da(ds(t0a, t4a), 1 << 13));
    let t5 = sh14(da(ds(t1a, t5a), 1 << 13));
    let t6 = sh14(da(ds(t2a, t6a), 1 << 13));
    let t7 = sh14(da(ds(t3a, t7a), 1 << 13));

    let t4a = da(dm(15137, t4), dm(6270, t5));
    let t5a = ds(dm(6270, t4), dm(15137, t5));
    let t6a = ds(dm(15137, t7), dm(6270, t6));
    let t7a = da(dm(6270, t7), dm(15137, t6));

    out[0] = da(t0, t2) as i32;
    out[7] = dn(da(t1, t3)) as i32;
    let t2 = ds(t0, t2);
    let t3 = ds(t1, t3);

    out[1] = dn(sh14(da(da(1 << 13, t4a), t6a))) as i32;
    out[6] = sh14(da(da(1 << 13, t5a), t7a)) as i32;
    let t6 = sh14(ds(da(1 << 13, t4a), t6a));
    let t7 = sh14(ds(da(1 << 13, t5a), t7a));

    out[3] = dn(sh14(da(dm(da(t2, t3), 11585), 1 << 13))) as i32;
    out[4] = sh14(da(dm(ds(t2, t3), 11585), 1 << 13)) as i32;
    out[2] = sh14(da(dm(da(t6, t7), 11585), 1 << 13)) as i32;
    out[5] = dn(sh14(da(dm(ds(t6, t7), 11585), 1 << 13))) as i32;
}

fn idct16_1d(inp: &[i32], out: &mut [i32], _pass: usize) {
    let i = |x: usize| -> i64 { i64::from(inp[x]) };
    let mut t0: i64;
    let mut t1: i64;
    let mut t2: i64;
    let mut t3: i64;
    let mut t4: i64;
    let mut t5: i64;
    let mut t6: i64;
    let mut t7: i64;
    let mut t8: i64;
    let mut t9: i64;
    let mut t10: i64;
    let mut t11: i64;
    let mut t12: i64;
    let mut t13: i64;
    let mut t14: i64;
    let mut t15: i64;
    let mut t0a: i64;
    let mut t1a: i64;
    let mut t2a: i64;
    let mut t3a: i64;
    let mut t4a: i64;
    let mut t5a: i64;
    let mut t6a: i64;
    let mut t7a: i64;
    let mut t8a: i64;
    let mut t9a: i64;
    let mut t10a: i64;
    let mut t11a: i64;
    let mut t12a: i64;
    let mut t13a: i64;
    let mut t14a: i64;
    let mut t15a: i64;

    t0a = r14(dm(da(i(0), i(8)), 11585));
    t1a = r14(dm(ds(i(0), i(8)), 11585));
    t2a = r14(ds(dm(i(4), 6270), dm(i(12), 15137)));
    t3a = r14(da(dm(i(4), 15137), dm(i(12), 6270)));
    t4a = r14(ds(dm(i(2), 3196), dm(i(14), 16069)));
    t7a = r14(da(dm(i(2), 16069), dm(i(14), 3196)));
    t5a = r14(ds(dm(i(10), 13623), dm(i(6), 9102)));
    t6a = r14(da(dm(i(10), 9102), dm(i(6), 13623)));
    t8a = r14(ds(dm(i(1), 1606), dm(i(15), 16305)));
    t15a = r14(da(dm(i(1), 16305), dm(i(15), 1606)));
    t9a = r14(ds(dm(i(9), 12665), dm(i(7), 10394)));
    t14a = r14(da(dm(i(9), 10394), dm(i(7), 12665)));
    t10a = r14(ds(dm(i(5), 7723), dm(i(11), 14449)));
    t13a = r14(da(dm(i(5), 14449), dm(i(11), 7723)));
    t11a = r14(ds(dm(i(13), 15679), dm(i(3), 4756)));
    t12a = r14(da(dm(i(13), 4756), dm(i(3), 15679)));

    t0 = da(t0a, t3a);
    t1 = da(t1a, t2a);
    t2 = ds(t1a, t2a);
    t3 = ds(t0a, t3a);
    t4 = da(t4a, t5a);
    t5 = ds(t4a, t5a);
    t6 = ds(t7a, t6a);
    t7 = da(t7a, t6a);
    t8 = da(t8a, t9a);
    t9 = ds(t8a, t9a);
    t10 = ds(t11a, t10a);
    t11 = da(t11a, t10a);
    t12 = da(t12a, t13a);
    t13 = ds(t12a, t13a);
    t14 = ds(t15a, t14a);
    t15 = da(t15a, t14a);

    t5a = r14(dm(ds(t6, t5), 11585));
    t6a = r14(dm(da(t6, t5), 11585));
    t9a = r14(ds(dm(t14, 6270), dm(t9, 15137)));
    t14a = r14(da(dm(t14, 15137), dm(t9, 6270)));
    t10a = r14(dn(da(dm(t13, 15137), dm(t10, 6270))));
    t13a = r14(ds(dm(t13, 6270), dm(t10, 15137)));

    t0a = da(t0, t7);
    t1a = da(t1, t6a);
    t2a = da(t2, t5a);
    t3a = da(t3, t4);
    t4 = ds(t3, t4);
    t5 = ds(t2, t5a);
    t6 = ds(t1, t6a);
    t7 = ds(t0, t7);
    t8a = da(t8, t11);
    t9 = da(t9a, t10a);
    t10 = ds(t9a, t10a);
    t11a = ds(t8, t11);
    t12a = ds(t15, t12);
    t13 = ds(t14a, t13a);
    t14 = da(t14a, t13a);
    t15a = da(t15, t12);

    t10a = r14(dm(ds(t13, t10), 11585));
    t13a = r14(dm(da(t13, t10), 11585));
    t11 = r14(dm(ds(t12a, t11a), 11585));
    t12 = r14(dm(da(t12a, t11a), 11585));

    out[0] = da(t0a, t15a) as i32;
    out[1] = da(t1a, t14) as i32;
    out[2] = da(t2a, t13a) as i32;
    out[3] = da(t3a, t12) as i32;
    out[4] = da(t4, t11) as i32;
    out[5] = da(t5, t10a) as i32;
    out[6] = da(t6, t9) as i32;
    out[7] = da(t7, t8a) as i32;
    out[8] = ds(t7, t8a) as i32;
    out[9] = ds(t6, t9) as i32;
    out[10] = ds(t5, t10a) as i32;
    out[11] = ds(t4, t11) as i32;
    out[12] = ds(t3a, t12) as i32;
    out[13] = ds(t2a, t13a) as i32;
    out[14] = ds(t1a, t14) as i32;
    out[15] = ds(t0a, t15a) as i32;
}

fn iadst16_1d(inp: &[i32], out: &mut [i32], _pass: usize) {
    let i = |x: usize| -> i64 { i64::from(inp[x]) };
    let mut t0: i64;
    let mut t1: i64;
    let mut t2: i64;
    let mut t3: i64;
    let mut t4: i64;
    let mut t5: i64;
    let mut t6: i64;
    let mut t7: i64;
    let mut t8: i64;
    let mut t9: i64;
    let mut t10: i64;
    let mut t11: i64;
    let mut t12: i64;
    let mut t13: i64;
    let mut t14: i64;
    let mut t15: i64;
    let mut t0a: i64;
    let mut t1a: i64;
    let mut t2a: i64;
    let mut t3a: i64;
    let mut t4a: i64;
    let mut t5a: i64;
    let mut t6a: i64;
    let mut t7a: i64;
    let mut t8a: i64;
    let mut t9a: i64;
    let mut t10a: i64;
    let mut t11a: i64;
    let mut t12a: i64;
    let mut t13a: i64;
    let mut t14a: i64;
    let mut t15a: i64;

    t0 = da(dm(i(15), 16364), dm(i(0), 804));
    t1 = ds(dm(i(15), 804), dm(i(0), 16364));
    t2 = da(dm(i(13), 15893), dm(i(2), 3981));
    t3 = ds(dm(i(13), 3981), dm(i(2), 15893));
    t4 = da(dm(i(11), 14811), dm(i(4), 7005));
    t5 = ds(dm(i(11), 7005), dm(i(4), 14811));
    t6 = da(dm(i(9), 13160), dm(i(6), 9760));
    t7 = ds(dm(i(9), 9760), dm(i(6), 13160));
    t8 = da(dm(i(7), 11003), dm(i(8), 12140));
    t9 = ds(dm(i(7), 12140), dm(i(8), 11003));
    t10 = da(dm(i(5), 8423), dm(i(10), 14053));
    t11 = ds(dm(i(5), 14053), dm(i(10), 8423));
    t12 = da(dm(i(3), 5520), dm(i(12), 15426));
    t13 = ds(dm(i(3), 15426), dm(i(12), 5520));
    t14 = da(dm(i(1), 2404), dm(i(14), 16207));
    t15 = ds(dm(i(1), 16207), dm(i(14), 2404));

    t0a = sh14(da(da(1 << 13, t0), t8));
    t1a = sh14(da(da(1 << 13, t1), t9));
    t2a = sh14(da(da(1 << 13, t2), t10));
    t3a = sh14(da(da(1 << 13, t3), t11));
    t4a = sh14(da(da(1 << 13, t4), t12));
    t5a = sh14(da(da(1 << 13, t5), t13));
    t6a = sh14(da(da(1 << 13, t6), t14));
    t7a = sh14(da(da(1 << 13, t7), t15));
    t8a = sh14(ds(da(1 << 13, t0), t8));
    t9a = sh14(ds(da(1 << 13, t1), t9));
    t10a = sh14(ds(da(1 << 13, t2), t10));
    t11a = sh14(ds(da(1 << 13, t3), t11));
    t12a = sh14(ds(da(1 << 13, t4), t12));
    t13a = sh14(ds(da(1 << 13, t5), t13));
    t14a = sh14(ds(da(1 << 13, t6), t14));
    t15a = sh14(ds(da(1 << 13, t7), t15));

    t8 = da(dm(t8a, 16069), dm(t9a, 3196));
    t9 = ds(dm(t8a, 3196), dm(t9a, 16069));
    t10 = da(dm(t10a, 9102), dm(t11a, 13623));
    t11 = ds(dm(t10a, 13623), dm(t11a, 9102));
    t12 = ds(dm(t13a, 16069), dm(t12a, 3196));
    t13 = da(dm(t13a, 3196), dm(t12a, 16069));
    t14 = ds(dm(t15a, 9102), dm(t14a, 13623));
    t15 = da(dm(t15a, 13623), dm(t14a, 9102));

    t0 = da(t0a, t4a);
    t1 = da(t1a, t5a);
    t2 = da(t2a, t6a);
    t3 = da(t3a, t7a);
    t4 = ds(t0a, t4a);
    t5 = ds(t1a, t5a);
    t6 = ds(t2a, t6a);
    t7 = ds(t3a, t7a);
    t8a = sh14(da(da(1 << 13, t8), t12));
    t9a = sh14(da(da(1 << 13, t9), t13));
    t10a = sh14(da(da(1 << 13, t10), t14));
    t11a = sh14(da(da(1 << 13, t11), t15));
    t12a = sh14(ds(da(1 << 13, t8), t12));
    t13a = sh14(ds(da(1 << 13, t9), t13));
    t14a = sh14(ds(da(1 << 13, t10), t14));
    t15a = sh14(ds(da(1 << 13, t11), t15));

    t4a = da(dm(t4, 15137), dm(t5, 6270));
    t5a = ds(dm(t4, 6270), dm(t5, 15137));
    t6a = ds(dm(t7, 15137), dm(t6, 6270));
    t7a = da(dm(t7, 6270), dm(t6, 15137));
    t12 = da(dm(t12a, 15137), dm(t13a, 6270));
    t13 = ds(dm(t12a, 6270), dm(t13a, 15137));
    t14 = ds(dm(t15a, 15137), dm(t14a, 6270));
    t15 = da(dm(t15a, 6270), dm(t14a, 15137));

    out[0] = da(t0, t2) as i32;
    out[15] = dn(da(t1, t3)) as i32;
    t2a = ds(t0, t2);
    t3a = ds(t1, t3);
    out[3] = dn(sh14(da(da(1 << 13, t4a), t6a))) as i32;
    out[12] = sh14(da(da(1 << 13, t5a), t7a)) as i32;
    t6 = sh14(ds(da(1 << 13, t4a), t6a));
    t7 = sh14(ds(da(1 << 13, t5a), t7a));
    out[1] = dn(da(t8a, t10a)) as i32;
    out[14] = da(t9a, t11a) as i32;
    t10 = ds(t8a, t10a);
    t11 = ds(t9a, t11a);
    out[2] = sh14(da(da(1 << 13, t12), t14)) as i32;
    out[13] = dn(sh14(da(da(1 << 13, t13), t15))) as i32;
    t14a = sh14(ds(da(1 << 13, t12), t14));
    t15a = sh14(ds(da(1 << 13, t13), t15));

    out[7] = sh14(da(dm(dn(da(t2a, t3a)), 11585), 1 << 13)) as i32;
    out[8] = sh14(da(dm(ds(t2a, t3a), 11585), 1 << 13)) as i32;
    out[4] = sh14(da(dm(da(t7, t6), 11585), 1 << 13)) as i32;
    out[11] = sh14(da(dm(ds(t7, t6), 11585), 1 << 13)) as i32;
    out[6] = sh14(da(dm(da(t11, t10), 11585), 1 << 13)) as i32;
    out[9] = sh14(da(dm(ds(t11, t10), 11585), 1 << 13)) as i32;
    out[5] = sh14(da(dm(dn(da(t14a, t15a)), 11585), 1 << 13)) as i32;
    out[10] = sh14(da(dm(ds(t14a, t15a), 11585), 1 << 13)) as i32;
}

fn idct32_1d(inp: &[i32], out: &mut [i32], _pass: usize) {
    let i = |x: usize| -> i64 { i64::from(inp[x]) };
    let mut t0a = ((i(0) + i(16)) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    let mut t1a = ((i(0) - i(16)) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    let mut t2a = ((i(8) as u64).wrapping_mul(6270).wrapping_sub((i(24) as u64).wrapping_mul(15137)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t3a = ((i(8) as u64).wrapping_mul(15137).wrapping_add((i(24) as u64).wrapping_mul(6270)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t4a = ((i(4) as u64).wrapping_mul(3196).wrapping_sub((i(28) as u64).wrapping_mul(16069)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t7a = ((i(4) as u64).wrapping_mul(16069).wrapping_add((i(28) as u64).wrapping_mul(3196)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t5a = ((i(20) as u64).wrapping_mul(13623).wrapping_sub((i(12) as u64).wrapping_mul(9102)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t6a = ((i(20) as u64).wrapping_mul(9102).wrapping_add((i(12) as u64).wrapping_mul(13623)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t8a = ((i(2) as u64).wrapping_mul(1606).wrapping_sub((i(30) as u64).wrapping_mul(16305)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t15a = ((i(2) as u64).wrapping_mul(16305).wrapping_add((i(30) as u64).wrapping_mul(1606)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t9a = ((i(18) as u64).wrapping_mul(12665).wrapping_sub((i(14) as u64).wrapping_mul(10394)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t14a = ((i(18) as u64).wrapping_mul(10394).wrapping_add((i(14) as u64).wrapping_mul(12665)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t10a = ((i(10) as u64).wrapping_mul(7723).wrapping_sub((i(22) as u64).wrapping_mul(14449)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t13a = ((i(10) as u64).wrapping_mul(14449).wrapping_add((i(22) as u64).wrapping_mul(7723)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t11a = ((i(26) as u64).wrapping_mul(15679).wrapping_sub((i(6) as u64).wrapping_mul(4756)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t12a = ((i(26) as u64).wrapping_mul(4756).wrapping_add((i(6) as u64).wrapping_mul(15679)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t16a = ((i(1) as u64).wrapping_mul(804).wrapping_sub((i(31) as u64).wrapping_mul(16364)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t31a = ((i(1) as u64).wrapping_mul(16364).wrapping_add((i(31) as u64).wrapping_mul(804)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t17a = ((i(17) as u64).wrapping_mul(12140).wrapping_sub((i(15) as u64).wrapping_mul(11003)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t30a = ((i(17) as u64).wrapping_mul(11003).wrapping_add((i(15) as u64).wrapping_mul(12140)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t18a = ((i(9) as u64).wrapping_mul(7005).wrapping_sub((i(23) as u64).wrapping_mul(14811)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t29a = ((i(9) as u64).wrapping_mul(14811).wrapping_add((i(23) as u64).wrapping_mul(7005)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t19a = ((i(25) as u64).wrapping_mul(15426).wrapping_sub((i(7) as u64).wrapping_mul(5520)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t28a = ((i(25) as u64).wrapping_mul(5520).wrapping_add((i(7) as u64).wrapping_mul(15426)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t20a = ((i(5) as u64).wrapping_mul(3981).wrapping_sub((i(27) as u64).wrapping_mul(15893)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t27a = ((i(5) as u64).wrapping_mul(15893).wrapping_add((i(27) as u64).wrapping_mul(3981)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t21a = ((i(21) as u64).wrapping_mul(14053).wrapping_sub((i(11) as u64).wrapping_mul(8423)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t26a = ((i(21) as u64).wrapping_mul(8423).wrapping_add((i(11) as u64).wrapping_mul(14053)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t22a = ((i(13) as u64).wrapping_mul(9760).wrapping_sub((i(19) as u64).wrapping_mul(13160)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t25a = ((i(13) as u64).wrapping_mul(13160).wrapping_add((i(19) as u64).wrapping_mul(9760)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t23a = ((i(29) as u64).wrapping_mul(16207).wrapping_sub((i(3) as u64).wrapping_mul(2404)))
        .wrapping_add(1 << 13) as i64 >> 14;
    let mut t24a = ((i(29) as u64).wrapping_mul(2404).wrapping_add((i(3) as u64).wrapping_mul(16207)))
        .wrapping_add(1 << 13) as i64 >> 14;

    let mut t0 = t0a + t3a;
    let mut t1 = t1a + t2a;
    let mut t2 = t1a - t2a;
    let mut t3 = t0a - t3a;
    let mut t4 = t4a + t5a;
    let mut t5 = t4a - t5a;
    let mut t6 = t7a - t6a;
    let mut t7 = t7a + t6a;
    let mut t8 = t8a + t9a;
    let mut t9 = t8a - t9a;
    let mut t10 = t11a - t10a;
    let mut t11 = t11a + t10a;
    let mut t12 = t12a + t13a;
    let mut t13 = t12a - t13a;
    let mut t14 = t15a - t14a;
    let mut t15 = t15a + t14a;
    let mut t16 = t16a + t17a;
    let mut t17 = t16a - t17a;
    let mut t18 = t19a - t18a;
    let mut t19 = t19a + t18a;
    let mut t20 = t20a + t21a;
    let mut t21 = t20a - t21a;
    let mut t22 = t23a - t22a;
    let mut t23 = t23a + t22a;
    let mut t24 = t24a + t25a;
    let mut t25 = t24a - t25a;
    let mut t26 = t27a - t26a;
    let mut t27 = t27a + t26a;
    let mut t28 = t28a + t29a;
    let mut t29 = t28a - t29a;
    let mut t30 = t31a - t30a;
    let mut t31 = t31a + t30a;

    t5a = ((t6 - t5) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t6a = ((t6 + t5) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t9a = ((t14 as u64).wrapping_mul(6270).wrapping_sub((t9 as u64).wrapping_mul(15137)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t14a = ((t14 as u64).wrapping_mul(15137).wrapping_add((t9 as u64).wrapping_mul(6270)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t10a = (-((t13 as u64).wrapping_mul(15137).wrapping_add((t10 as u64).wrapping_mul(6270)))
        as i64)
        .wrapping_add(1 << 13) >> 14;
    t13a = ((t13 as u64).wrapping_mul(6270).wrapping_sub((t10 as u64).wrapping_mul(15137)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t17a = ((t30 as u64).wrapping_mul(3196).wrapping_sub((t17 as u64).wrapping_mul(16069)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t30a = ((t30 as u64).wrapping_mul(16069).wrapping_add((t17 as u64).wrapping_mul(3196)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t18a = (-((t29 as u64).wrapping_mul(16069).wrapping_add((t18 as u64).wrapping_mul(3196)))
        as i64)
        .wrapping_add(1 << 13) >> 14;
    t29a = ((t29 as u64).wrapping_mul(3196).wrapping_sub((t18 as u64).wrapping_mul(16069)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t21a = ((t26 as u64).wrapping_mul(13623).wrapping_sub((t21 as u64).wrapping_mul(9102)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t26a = ((t26 as u64).wrapping_mul(9102).wrapping_add((t21 as u64).wrapping_mul(13623)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t22a = (-((t25 as u64).wrapping_mul(9102).wrapping_add((t22 as u64).wrapping_mul(13623)))
        as i64)
        .wrapping_add(1 << 13) >> 14;
    t25a = ((t25 as u64).wrapping_mul(13623).wrapping_sub((t22 as u64).wrapping_mul(9102)))
        .wrapping_add(1 << 13) as i64 >> 14;

    t0a = t0 + t7;
    t1a = t1 + t6a;
    t2a = t2 + t5a;
    t3a = t3 + t4;
    t4a = t3 - t4;
    t5 = t2 - t5a;
    t6 = t1 - t6a;
    t7a = t0 - t7;
    t8a = t8 + t11;
    t9 = t9a + t10a;
    t10 = t9a - t10a;
    t11a = t8 - t11;
    t12a = t15 - t12;
    t13 = t14a - t13a;
    t14 = t14a + t13a;
    t15a = t15 + t12;
    t16a = t16 + t19;
    t17 = t17a + t18a;
    t18 = t17a - t18a;
    t19a = t16 - t19;
    t20a = t23 - t20;
    t21 = t22a - t21a;
    t22 = t22a + t21a;
    t23a = t23 + t20;
    t24a = t24 + t27;
    t25 = t25a + t26a;
    t26 = t25a - t26a;
    t27a = t24 - t27;
    t28a = t31 - t28;
    t29 = t30a - t29a;
    t30 = t30a + t29a;
    t31a = t31 + t28;

    t10a = ((t13 - t10) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t13a = ((t13 + t10) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t11 = ((t12a - t11a) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t12 = ((t12a + t11a) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t18a = ((t29 as u64).wrapping_mul(6270).wrapping_sub((t18 as u64).wrapping_mul(15137)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t29a = ((t29 as u64).wrapping_mul(15137).wrapping_add((t18 as u64).wrapping_mul(6270)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t19 = ((t28a as u64).wrapping_mul(6270).wrapping_sub((t19a as u64).wrapping_mul(15137)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t28 = ((t28a as u64).wrapping_mul(15137).wrapping_add((t19a as u64).wrapping_mul(6270)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t20 = (-((t27a as u64).wrapping_mul(15137).wrapping_add((t20a as u64).wrapping_mul(6270)))
        as i64)
        .wrapping_add(1 << 13) >> 14;
    t27 = ((t27a as u64).wrapping_mul(6270).wrapping_sub((t20a as u64).wrapping_mul(15137)))
        .wrapping_add(1 << 13) as i64 >> 14;
    t21a = (-((t26 as u64).wrapping_mul(15137).wrapping_add((t21 as u64).wrapping_mul(6270)))
        as i64)
        .wrapping_add(1 << 13) >> 14;
    t26a = ((t26 as u64).wrapping_mul(6270).wrapping_sub((t21 as u64).wrapping_mul(15137)))
        .wrapping_add(1 << 13) as i64 >> 14;

    t0 = t0a + t15a;
    t1 = t1a + t14;
    t2 = t2a + t13a;
    t3 = t3a + t12;
    t4 = t4a + t11;
    t5a = t5 + t10a;
    t6a = t6 + t9;
    t7 = t7a + t8a;
    t8 = t7a - t8a;
    t9a = t6 - t9;
    t10 = t5 - t10a;
    t11a = t4a - t11;
    t12a = t3a - t12;
    t13 = t2a - t13a;
    t14a = t1a - t14;
    t15 = t0a - t15a;
    t16 = t16a + t23a;
    t17a = t17 + t22;
    t18 = t18a + t21a;
    t19a = t19 + t20;
    t20a = t19 - t20;
    t21 = t18a - t21a;
    t22a = t17 - t22;
    t23 = t16a - t23a;
    t24 = t31a - t24a;
    t25a = t30 - t25;
    t26 = t29a - t26a;
    t27a = t28 - t27;
    t28a = t28 + t27;
    t29 = t29a + t26a;
    t30a = t30 + t25;
    t31 = t31a + t24a;

    t20 = ((t27a - t20a) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t27 = ((t27a + t20a) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t21a = ((t26 - t21) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t26a = ((t26 + t21) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t22 = ((t25a - t22a) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t25 = ((t25a + t22a) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t23a = ((t24 - t23) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;
    t24a = ((t24 + t23) as u64).wrapping_mul(11585).wrapping_add(1 << 13) as i64 >> 14;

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

fn iwht4_1d(inp: &[i32], out: &mut [i32], pass: usize) {
    // C uses `int` (i32) arithmetic here, not dctint.
    let mut t0: i32;
    let mut t1: i32;
    let mut t2: i32;
    let mut t3: i32;
    if pass == 0 {
        t0 = (i64::from(inp[0]) >> 2) as i32;
        t1 = (i64::from(inp[3]) >> 2) as i32;
        t2 = (i64::from(inp[1]) >> 2) as i32;
        t3 = (i64::from(inp[2]) >> 2) as i32;
    } else {
        t0 = inp[0];
        t1 = inp[3];
        t2 = inp[1];
        t3 = inp[2];
    }
    t0 = t0.wrapping_add(t2);
    t3 = t3.wrapping_sub(t1);
    let t4 = t0.wrapping_sub(t3) >> 1;
    t1 = t4.wrapping_sub(t1);
    t2 = t4.wrapping_sub(t2);
    t0 = t0.wrapping_sub(t1);
    t3 = t3.wrapping_add(t2);
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

fn tx_1d(kind: TxfmKind, sz: usize, inp: &[i32], out: &mut [i32], pass: usize) {
    match (kind, sz) {
        (TxfmKind::Dct, 4) => idct4_1d(inp, out, pass),
        (TxfmKind::Adst, 4) => iadst4_1d(inp, out, pass),
        (TxfmKind::Wht, 4) => iwht4_1d(inp, out, pass),
        (TxfmKind::Dct, 8) => idct8_1d(inp, out, pass),
        (TxfmKind::Adst, 8) => iadst8_1d(inp, out, pass),
        (TxfmKind::Dct, 16) => idct16_1d(inp, out, pass),
        (TxfmKind::Adst, 16) => iadst16_1d(inp, out, pass),
        (TxfmKind::Dct, 32) => idct32_1d(inp, out, pass),
        _ => unreachable!("invalid transform"),
    }
}

/// `itxfm_wrapper()` from vp9dsp_template.c.
#[allow(clippy::too_many_arguments)]
fn itxfm_add_impl(
    dst: &mut [u8],
    stride: usize,
    block: &mut [u8],
    eob: usize,
    sz: usize,
    bits: u32,
    has_dconly: bool,
    ta: TxfmKind,
    tb: TxfmKind,
) {
    if has_dconly && eob == 1 {
        let b0 = i64::from(rd_u32(block, 0) as i32);
        let t = (((b0.wrapping_mul(11585).wrapping_add(1 << 13)) >> 14)
            .wrapping_mul(11585)
            .wrapping_add(1 << 13))
            >> 14;
        wr_u32(block, 0, 0);
        for i in 0..sz {
            for j in 0..sz {
                let add = if bits != 0 {
                    ((t.wrapping_add(1 << (bits - 1))) as i32) >> bits
                } else {
                    t as i32
                };
                let off = i as isize * stride as isize + j as isize * 2;
                let d = i64::from(rd_u16(dst, off));
                wr_u16(dst, off, clip_pixel(d + i64::from(add)));
            }
        }
        return;
    }

    let mut tmp = vec![0i32; sz * sz];
    let mut col = vec![0i32; sz];
    let mut out = vec![0i32; sz];
    for i in 0..sz {
        for x in 0..sz {
            col[x] = rd_u32(block, (i + x * sz) as isize * 4) as i32;
        }
        tx_1d(ta, sz, &col, &mut tmp[i * sz..i * sz + sz], 0);
    }
    for k in 0..sz * sz {
        wr_u32(block, k as isize * 4, 0);
    }
    for i in 0..sz {
        for x in 0..sz {
            col[x] = tmp[i + x * sz];
        }
        tx_1d(tb, sz, &col, &mut out, 1);
        for j in 0..sz {
            let add = if bits != 0 {
                ((i64::from(out[j]).wrapping_add(1 << (bits - 1))) as i32) >> bits
            } else {
                out[j]
            };
            let off = i as isize * 2 + j as isize * stride as isize;
            let d = i64::from(rd_u16(dst, off));
            wr_u16(dst, off, clip_pixel(d + i64::from(add)));
        }
    }
}

/// `idct_idct_4x4_add_c` etc. — the four 4x4 transform types.
pub fn idct_idct_4x4_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 4, 4, true, TxfmKind::Dct, TxfmKind::Dct);
}
pub fn iadst_idct_4x4_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 4, 4, false, TxfmKind::Adst, TxfmKind::Dct);
}
pub fn idct_iadst_4x4_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 4, 4, false, TxfmKind::Dct, TxfmKind::Adst);
}
pub fn iadst_iadst_4x4_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 4, 4, false, TxfmKind::Adst, TxfmKind::Adst);
}

pub fn idct_idct_8x8_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 8, 5, true, TxfmKind::Dct, TxfmKind::Dct);
}
pub fn iadst_idct_8x8_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 8, 5, false, TxfmKind::Adst, TxfmKind::Dct);
}
pub fn idct_iadst_8x8_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 8, 5, false, TxfmKind::Dct, TxfmKind::Adst);
}
pub fn iadst_iadst_8x8_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 8, 5, false, TxfmKind::Adst, TxfmKind::Adst);
}

pub fn idct_idct_16x16_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 16, 6, true, TxfmKind::Dct, TxfmKind::Dct);
}
pub fn iadst_idct_16x16_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 16, 6, false, TxfmKind::Adst, TxfmKind::Dct);
}
pub fn idct_iadst_16x16_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 16, 6, false, TxfmKind::Dct, TxfmKind::Adst);
}
pub fn iadst_iadst_16x16_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 16, 6, false, TxfmKind::Adst, TxfmKind::Adst);
}

// Only idct/idct is wired for 32x32 (init_idct(TX_32X32, idct_idct_32x32)).
pub fn idct_idct_32x32_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 32, 6, true, TxfmKind::Dct, TxfmKind::Dct);
}

// Lossless (tx index 4): iwht_iwht_4x4 for all four TxfmType slots.
pub fn iwht_iwht_4x4_add(dst: &mut [u8], stride: usize, block: &mut [u8], eob: usize) {
    itxfm_add_impl(dst, stride, block, eob, 4, 0, false, TxfmKind::Wht, TxfmKind::Wht);
}

// ============================================================================
// Loop filter (vp9dsp_template.c, BIT_DEPTH == 10)
// ============================================================================

/// `loop_filter()` — `stridea`/`strideb` are **byte** strides (pixel stride
/// times `sizeof(pixel) == 2`); `base` is the byte index of `q0`.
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
    let f = 1i32 << (BIT_DEPTH - 8);
    let e = e << (BIT_DEPTH - 8);
    let i = i << (BIT_DEPTH - 8);
    let h = h << (BIT_DEPTH - 8);
    for n in 0..8 {
        let o = base + n as isize * stridea;
        let p3 = i32::from(rd_u16(dst, o - 4 * strideb));
        let p2 = i32::from(rd_u16(dst, o - 3 * strideb));
        let p1 = i32::from(rd_u16(dst, o - 2 * strideb));
        let p0 = i32::from(rd_u16(dst, o - strideb));
        let q0 = i32::from(rd_u16(dst, o));
        let q1 = i32::from(rd_u16(dst, o + strideb));
        let q2 = i32::from(rd_u16(dst, o + 2 * strideb));
        let q3 = i32::from(rd_u16(dst, o + 3 * strideb));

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
            p7 = i32::from(rd_u16(dst, o - 8 * strideb));
            p6 = i32::from(rd_u16(dst, o - 7 * strideb));
            p5 = i32::from(rd_u16(dst, o - 6 * strideb));
            p4 = i32::from(rd_u16(dst, o - 5 * strideb));
            q4 = i32::from(rd_u16(dst, o + 4 * strideb));
            q5 = i32::from(rd_u16(dst, o + 5 * strideb));
            q6 = i32::from(rd_u16(dst, o + 6 * strideb));
            q7 = i32::from(rd_u16(dst, o + 7 * strideb));
            flat8out = (p7 - p0).abs() <= f
                && (p6 - p0).abs() <= f
                && (p5 - p0).abs() <= f
                && (p4 - p0).abs() <= f
                && (q4 - q0).abs() <= f
                && (q5 - q0).abs() <= f
                && (q6 - q0).abs() <= f
                && (q7 - q0).abs() <= f;
        }
        if wd >= 8 {
            flat8in = (p3 - p0).abs() <= f
                && (p2 - p0).abs() <= f
                && (p1 - p0).abs() <= f
                && (q1 - q0).abs() <= f
                && (q2 - q0).abs() <= f
                && (q3 - q0).abs() <= f;
        }

        if wd >= 16 && flat8out && flat8in {
            wr_u16(dst, o - 7 * strideb, ((p7 + p7 + p7 + p7 + p7 + p7 + p7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0 + 8) >> 4) as u16);
            wr_u16(dst, o - 6 * strideb, ((p7 + p7 + p7 + p7 + p7 + p7 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0 + q1 + 8) >> 4) as u16);
            wr_u16(dst, o - 5 * strideb, ((p7 + p7 + p7 + p7 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4) as u16);
            wr_u16(dst, o - 4 * strideb, ((p7 + p7 + p7 + p7 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + q2 + q3 + 8) >> 4) as u16);
            wr_u16(dst, o - 3 * strideb, ((p7 + p7 + p7 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 + 8) >> 4) as u16);
            wr_u16(dst, o - 2 * strideb, ((p7 + p7 + p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + q4 + q5 + 8) >> 4) as u16);
            wr_u16(dst, o - strideb, ((p7 + p6 + p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + q5 + q6 + 8) >> 4) as u16);
            wr_u16(dst, o, ((p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + q6 + q7 + 8) >> 4) as u16);
            wr_u16(dst, o + strideb, ((p5 + p4 + p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + q7 + q7 + 8) >> 4) as u16);
            wr_u16(dst, o + 2 * strideb, ((p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 + q7 + q7 + 8) >> 4) as u16);
            wr_u16(dst, o + 3 * strideb, ((p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 + q7 + q7 + q7 + 8) >> 4) as u16);
            wr_u16(dst, o + 4 * strideb, ((p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u16);
            wr_u16(dst, o + 5 * strideb, ((p1 + p0 + q0 + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u16);
            wr_u16(dst, o + 6 * strideb, ((p0 + q0 + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4) as u16);
        } else if wd >= 8 && flat8in {
            wr_u16(dst, o - 3 * strideb, ((p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3) as u16);
            wr_u16(dst, o - 2 * strideb, ((p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3) as u16);
            wr_u16(dst, o - strideb, ((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3) as u16);
            wr_u16(dst, o, ((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3) as u16);
            wr_u16(dst, o + strideb, ((p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3) as u16);
            wr_u16(dst, o + 2 * strideb, ((p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3) as u16);
        } else {
            let hev = (p1 - p0).abs() > h || (q1 - q0).abs() > h;
            if hev {
                let mut f = clip_intp2(p1 - q1);
                f = clip_intp2(3 * (q0 - p0) + f);
                let f1 = (f + 4).min((1 << (BIT_DEPTH - 1)) - 1) >> 3;
                let f2 = (f + 3).min((1 << (BIT_DEPTH - 1)) - 1) >> 3;
                wr_u16(dst, o - strideb, clip_pixel(i64::from(p0 + f2)));
                wr_u16(dst, o, clip_pixel(i64::from(q0 - f1)));
            } else {
                let f = clip_intp2(3 * (q0 - p0));
                let f1 = (f + 4).min((1 << (BIT_DEPTH - 1)) - 1) >> 3;
                let f2 = (f + 3).min((1 << (BIT_DEPTH - 1)) - 1) >> 3;
                wr_u16(dst, o - strideb, clip_pixel(i64::from(p0 + f2)));
                wr_u16(dst, o, clip_pixel(i64::from(q0 - f1)));
                let f = (f1 + 1) >> 1;
                wr_u16(dst, o - 2 * strideb, clip_pixel(i64::from(p1 + f)));
                wr_u16(dst, o + strideb, clip_pixel(i64::from(q1 - f)));
            }
        }
    }
}

macro_rules! lf_8_fn {
    ($name:ident, $wd:expr, h) => {
        pub fn $name(dst: &mut [u8], stride: usize, e: i32, i: i32, h: i32) {
            loop_filter(dst, 0, e, i, h, stride as isize, 2, $wd);
        }
    };
    ($name:ident, $wd:expr, v) => {
        pub fn $name(dst: &mut [u8], stride: usize, e: i32, i: i32, h: i32) {
            loop_filter(dst, 0, e, i, h, 2, stride as isize, $wd);
        }
    };
}

lf_8_fn!(loop_filter_h_4_8, 4, h);
lf_8_fn!(loop_filter_v_4_8, 4, v);
lf_8_fn!(loop_filter_h_8_8, 8, h);
lf_8_fn!(loop_filter_v_8_8, 8, v);
lf_8_fn!(loop_filter_h_16_8, 16, h);
lf_8_fn!(loop_filter_v_16_8, 16, v);

macro_rules! lf_16_fn {
    ($name:ident, $inner:ident, h) => {
        pub fn $name(dst: &mut [u8], stride: usize, e: i32, i: i32, h: i32) {
            $inner(dst, stride, e, i, h);
            let base = 8 * stride as isize;
            $inner(&mut dst[base as usize..], stride, e, i, h);
        }
    };
    ($name:ident, $inner:ident, v) => {
        pub fn $name(dst: &mut [u8], stride: usize, e: i32, i: i32, h: i32) {
            $inner(dst, stride, e, i, h);
            let base = 8 * 2;
            $inner(&mut dst[base..], stride, e, i, h);
        }
    };
}

lf_16_fn!(loop_filter_h_16_16, loop_filter_h_16_8, h);
lf_16_fn!(loop_filter_v_16_16, loop_filter_v_16_8, v);

macro_rules! lf_mix_fn {
    ($name:ident, $w1:ident, $w2:ident, h) => {
        pub fn $name(dst: &mut [u8], stride: usize, e: i32, i: i32, h: i32) {
            $w1(dst, stride, e & 0xff, i & 0xff, h & 0xff);
            let base = 8 * stride as isize;
            $w2(&mut dst[base as usize..], stride, e >> 8, i >> 8, h >> 8);
        }
    };
    ($name:ident, $w1:ident, $w2:ident, v) => {
        pub fn $name(dst: &mut [u8], stride: usize, e: i32, i: i32, h: i32) {
            $w1(dst, stride, e & 0xff, i & 0xff, h & 0xff);
            let base = 8 * 2;
            $w2(&mut dst[base..], stride, e >> 8, i >> 8, h >> 8);
        }
    };
}

lf_mix_fn!(loop_filter_h_44_16, loop_filter_h_4_8, loop_filter_h_4_8, h);
lf_mix_fn!(loop_filter_v_44_16, loop_filter_v_4_8, loop_filter_v_4_8, v);
lf_mix_fn!(loop_filter_h_48_16, loop_filter_h_4_8, loop_filter_h_8_8, h);
lf_mix_fn!(loop_filter_v_48_16, loop_filter_v_4_8, loop_filter_v_8_8, v);
lf_mix_fn!(loop_filter_h_84_16, loop_filter_h_8_8, loop_filter_h_4_8, h);
lf_mix_fn!(loop_filter_v_84_16, loop_filter_v_8_8, loop_filter_v_4_8, v);
lf_mix_fn!(loop_filter_h_88_16, loop_filter_h_8_8, loop_filter_h_8_8, h);
lf_mix_fn!(loop_filter_v_88_16, loop_filter_v_8_8, loop_filter_v_8_8, v);

// ============================================================================
// Motion compensation (vp9dsp_template.c)
// ============================================================================

/// `copy_c` (BIT_DEPTH != 12).
pub fn copy_c(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, w: usize, h: usize) {
    for y in 0..h {
        let row = src_off + y as isize * src_stride as isize;
        for x in 0..w {
            let v = rd_u16(src, row + x as isize * 2);
            wr_u16(dst, y as isize * dst_stride as isize + x as isize * 2, v);
        }
    }
}

/// `avg_c` (BIT_DEPTH != 12): `rnd_avg_pixel4` per 4 pixels.
pub fn avg_c(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, w: usize, h: usize) {
    for y in 0..h {
        let row = src_off + y as isize * src_stride as isize;
        for x in (0..w).step_by(4) {
            let doff = y as isize * dst_stride as isize + x as isize * 2;
            let a = rd_u64(dst, doff);
            let b = rd_u64(src, row + x as isize * 2);
            wr_u64(dst, doff, rnd_avg64(a, b));
        }
    }
}

macro_rules! fpel_fn {
    ($name:ident, $sz:expr, copy) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, h: usize, _mx: i32, _my: i32) {
            copy_c(dst, dst_stride, src, src_off, src_stride, $sz, h);
        }
    };
    ($name:ident, $sz:expr, avg) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, h: usize, _mx: i32, _my: i32) {
            avg_c(dst, dst_stride, src, src_off, src_stride, $sz, h);
        }
    };
}

fpel_fn!(copy64_c, 64, copy);
fpel_fn!(copy32_c, 32, copy);
fpel_fn!(copy16_c, 16, copy);
fpel_fn!(copy8_c, 8, copy);
fpel_fn!(copy4_c, 4, copy);
fpel_fn!(avg64_c, 64, avg);
fpel_fn!(avg32_c, 32, avg);
fpel_fn!(avg16_c, 16, avg);
fpel_fn!(avg8_c, 8, avg);
fpel_fn!(avg4_c, 4, avg);

/// `FILTER_8TAP(src, x, F, stride)` (8-tap, clipped).
#[inline]
fn filter_8tap(src: &[u8], x: isize, f: &[i16; 8], ds: isize) -> u16 {
    let mut sum = 0i64;
    for k in 0..8 {
        sum += i64::from(f[k]) * i64::from(rd_u16(src, x + ds * (k as isize - 3)));
    }
    clip_pixel((sum + 64) >> 7)
}

/// `do_8tap_1d_c`.  `ds` is the **byte** distance between adjacent taps.
#[allow(clippy::too_many_arguments)]
fn do_8tap_1d(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    w: usize,
    h: usize,
    ds: isize,
    filter: &[i16; 8],
    avg: bool,
) {
    for y in 0..h {
        let row = src_off + y as isize * src_stride as isize;
        for x in 0..w {
            let v = filter_8tap(src, row + x as isize * 2, filter, ds);
            let off = y as isize * dst_stride as isize + x as isize * 2;
            let d = rd_u16(dst, off);
            wr_u16(dst, off, if avg { avg_px(d, v) } else { v });
        }
    }
}

macro_rules! filter_8tap_1d_fn {
    ($name:ident, $avg:expr, $ds_h:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, w: usize, h: usize, filter: &[i16; 8]) {
            let ds: isize = if $ds_h { 2 } else { src_stride as isize };
            do_8tap_1d(dst, dst_stride, src, src_off, src_stride, w, h, ds, filter, $avg);
        }
    };
}

filter_8tap_1d_fn!(put_8tap_1d_v_c, false, false);
filter_8tap_1d_fn!(put_8tap_1d_h_c, false, true);
filter_8tap_1d_fn!(avg_8tap_1d_v_c, true, false);
filter_8tap_1d_fn!(avg_8tap_1d_h_c, true, true);

/// `do_8tap_2d_c`.
#[allow(clippy::too_many_arguments)]
fn do_8tap_2d(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    w: usize,
    h: usize,
    filterx: &[i16; 8],
    filtery: &[i16; 8],
    avg: bool,
) {
    let tmp_h = h + 7;
    let mut tmp = vec![0u16; 64 * 71];
    let mut sp = src_off - src_stride as isize * 3;
    for r in 0..tmp_h {
        for x in 0..w {
            tmp[r * 64 + x] = filter_8tap(src, sp + x as isize * 2, filterx, 2);
        }
        sp += src_stride as isize;
    }
    let mut tp = 64 * 3;
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += i64::from(filtery[k]) * i64::from(tmp[(tp + k) * 64 + x]);
            }
            let v = clip_pixel((sum + 64) >> 7);
            let off = y as isize * dst_stride as isize + x as isize * 2;
            let d = rd_u16(dst, off);
            wr_u16(dst, off, if avg { avg_px(d, v) } else { v });
        }
        tp += 64;
    }
}

macro_rules! filter_8tap_2d_fn {
    ($name:ident, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, w: usize, h: usize, filterx: &[i16; 8], filtery: &[i16; 8]) {
            do_8tap_2d(dst, dst_stride, src, src_off, src_stride, w, h, filterx, filtery, $avg);
        }
    };
}

filter_8tap_2d_fn!(put_8tap_2d_hv_c, false);
filter_8tap_2d_fn!(avg_8tap_2d_hv_c, true);

/// `avg_px(a, b)` = `(a + b + 1) >> 1` (the per-pixel rounded average).
#[inline]
fn avg_px(a: u16, b: u16) -> u16 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u16
}

// ---- 8-tap per-size / per-filter wrappers (filter_fn_1d / filter_fn_2d) ----

macro_rules! def_8tap_1d {
    ($name:ident, $sz:expr, $is_h:expr, $tyidx:expr, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, h: usize, mx: i32, my: i32) {
            let m = if $is_h { mx } else { my };
            let f = &SUBPEL_FILTERS[$tyidx][m as usize];
            let ds: isize = if $is_h { 2 } else { src_stride as isize };
            do_8tap_1d(dst, dst_stride, src, src_off, src_stride, $sz, h, ds, f, $avg);
        }
    };
}

macro_rules! def_8tap_2d {
    ($name:ident, $sz:expr, $tyidx:expr, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, h: usize, mx: i32, my: i32) {
            let fx = &SUBPEL_FILTERS[$tyidx][mx as usize];
            let fy = &SUBPEL_FILTERS[$tyidx][my as usize];
            do_8tap_2d(dst, dst_stride, src, src_off, src_stride, $sz, h, fx, fy, $avg);
        }
    };
}

/// Generate the h/v/hv 8-tap wrappers for one (size, filter, put/avg).
macro_rules! def_8tap_sz {
    ($h:ident, $v:ident, $hv:ident, $sz:expr, $tyidx:expr, $avg:expr) => {
        def_8tap_1d!($h, $sz, true, $tyidx, $avg);
        def_8tap_1d!($v, $sz, false, $tyidx, $avg);
        def_8tap_2d!($hv, $sz, $tyidx, $avg);
    };
}

// put / regular
def_8tap_sz!(put_8tap_regular_64h, put_8tap_regular_64v, put_8tap_regular_64hv, 64, FILTER_8TAP_REGULAR, false);
def_8tap_sz!(put_8tap_regular_32h, put_8tap_regular_32v, put_8tap_regular_32hv, 32, FILTER_8TAP_REGULAR, false);
def_8tap_sz!(put_8tap_regular_16h, put_8tap_regular_16v, put_8tap_regular_16hv, 16, FILTER_8TAP_REGULAR, false);
def_8tap_sz!(put_8tap_regular_8h, put_8tap_regular_8v, put_8tap_regular_8hv, 8, FILTER_8TAP_REGULAR, false);
def_8tap_sz!(put_8tap_regular_4h, put_8tap_regular_4v, put_8tap_regular_4hv, 4, FILTER_8TAP_REGULAR, false);
// put / smooth
def_8tap_sz!(put_8tap_smooth_64h, put_8tap_smooth_64v, put_8tap_smooth_64hv, 64, FILTER_8TAP_SMOOTH, false);
def_8tap_sz!(put_8tap_smooth_32h, put_8tap_smooth_32v, put_8tap_smooth_32hv, 32, FILTER_8TAP_SMOOTH, false);
def_8tap_sz!(put_8tap_smooth_16h, put_8tap_smooth_16v, put_8tap_smooth_16hv, 16, FILTER_8TAP_SMOOTH, false);
def_8tap_sz!(put_8tap_smooth_8h, put_8tap_smooth_8v, put_8tap_smooth_8hv, 8, FILTER_8TAP_SMOOTH, false);
def_8tap_sz!(put_8tap_smooth_4h, put_8tap_smooth_4v, put_8tap_smooth_4hv, 4, FILTER_8TAP_SMOOTH, false);
// put / sharp
def_8tap_sz!(put_8tap_sharp_64h, put_8tap_sharp_64v, put_8tap_sharp_64hv, 64, FILTER_8TAP_SHARP, false);
def_8tap_sz!(put_8tap_sharp_32h, put_8tap_sharp_32v, put_8tap_sharp_32hv, 32, FILTER_8TAP_SHARP, false);
def_8tap_sz!(put_8tap_sharp_16h, put_8tap_sharp_16v, put_8tap_sharp_16hv, 16, FILTER_8TAP_SHARP, false);
def_8tap_sz!(put_8tap_sharp_8h, put_8tap_sharp_8v, put_8tap_sharp_8hv, 8, FILTER_8TAP_SHARP, false);
def_8tap_sz!(put_8tap_sharp_4h, put_8tap_sharp_4v, put_8tap_sharp_4hv, 4, FILTER_8TAP_SHARP, false);
// avg / regular
def_8tap_sz!(avg_8tap_regular_64h, avg_8tap_regular_64v, avg_8tap_regular_64hv, 64, FILTER_8TAP_REGULAR, true);
def_8tap_sz!(avg_8tap_regular_32h, avg_8tap_regular_32v, avg_8tap_regular_32hv, 32, FILTER_8TAP_REGULAR, true);
def_8tap_sz!(avg_8tap_regular_16h, avg_8tap_regular_16v, avg_8tap_regular_16hv, 16, FILTER_8TAP_REGULAR, true);
def_8tap_sz!(avg_8tap_regular_8h, avg_8tap_regular_8v, avg_8tap_regular_8hv, 8, FILTER_8TAP_REGULAR, true);
def_8tap_sz!(avg_8tap_regular_4h, avg_8tap_regular_4v, avg_8tap_regular_4hv, 4, FILTER_8TAP_REGULAR, true);
// avg / smooth
def_8tap_sz!(avg_8tap_smooth_64h, avg_8tap_smooth_64v, avg_8tap_smooth_64hv, 64, FILTER_8TAP_SMOOTH, true);
def_8tap_sz!(avg_8tap_smooth_32h, avg_8tap_smooth_32v, avg_8tap_smooth_32hv, 32, FILTER_8TAP_SMOOTH, true);
def_8tap_sz!(avg_8tap_smooth_16h, avg_8tap_smooth_16v, avg_8tap_smooth_16hv, 16, FILTER_8TAP_SMOOTH, true);
def_8tap_sz!(avg_8tap_smooth_8h, avg_8tap_smooth_8v, avg_8tap_smooth_8hv, 8, FILTER_8TAP_SMOOTH, true);
def_8tap_sz!(avg_8tap_smooth_4h, avg_8tap_smooth_4v, avg_8tap_smooth_4hv, 4, FILTER_8TAP_SMOOTH, true);
// avg / sharp
def_8tap_sz!(avg_8tap_sharp_64h, avg_8tap_sharp_64v, avg_8tap_sharp_64hv, 64, FILTER_8TAP_SHARP, true);
def_8tap_sz!(avg_8tap_sharp_32h, avg_8tap_sharp_32v, avg_8tap_sharp_32hv, 32, FILTER_8TAP_SHARP, true);
def_8tap_sz!(avg_8tap_sharp_16h, avg_8tap_sharp_16v, avg_8tap_sharp_16hv, 16, FILTER_8TAP_SHARP, true);
def_8tap_sz!(avg_8tap_sharp_8h, avg_8tap_sharp_8v, avg_8tap_sharp_8hv, 8, FILTER_8TAP_SHARP, true);
def_8tap_sz!(avg_8tap_sharp_4h, avg_8tap_sharp_4v, avg_8tap_sharp_4hv, 4, FILTER_8TAP_SHARP, true);

// ============================================================================
// Bilinear MC (vp9dsp_template.c, BIT_DEPTH != 12)
// ============================================================================

/// `FILTER_BILIN(src, x, mxy, stride)` (no clip).
#[inline]
fn filter_bilin(src: &[u8], x: isize, mxy: i32, ds: isize) -> u16 {
    let s0 = i64::from(rd_u16(src, x));
    let s1 = i64::from(rd_u16(src, x + ds));
    (s0 + ((i64::from(mxy) * (s1 - s0) + 8) >> 4)) as u16
}

/// `do_bilin_1d_c`.
#[allow(clippy::too_many_arguments)]
fn do_bilin_1d(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    w: usize,
    h: usize,
    ds: isize,
    mxy: i32,
    avg: bool,
) {
    for y in 0..h {
        let row = src_off + y as isize * src_stride as isize;
        for x in 0..w {
            let v = filter_bilin(src, row + x as isize * 2, mxy, ds);
            let off = y as isize * dst_stride as isize + x as isize * 2;
            let d = rd_u16(dst, off);
            wr_u16(dst, off, if avg { avg_px(d, v) } else { v });
        }
    }
}

macro_rules! bilin_1d_fn {
    ($name:ident, $avg:expr, $ds_h:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, w: usize, h: usize, mxy: i32) {
            let ds: isize = if $ds_h { 2 } else { src_stride as isize };
            do_bilin_1d(dst, dst_stride, src, src_off, src_stride, w, h, ds, mxy, $avg);
        }
    };
}

bilin_1d_fn!(put_bilin_1d_v_c, false, false);
bilin_1d_fn!(put_bilin_1d_h_c, false, true);
bilin_1d_fn!(avg_bilin_1d_v_c, true, false);
bilin_1d_fn!(avg_bilin_1d_h_c, true, true);

/// `do_bilin_2d_c`.
#[allow(clippy::too_many_arguments)]
fn do_bilin_2d(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    avg: bool,
) {
    let mut tmp = vec![0u16; 64 * 65];
    let tmp_h = h + 1;
    let mut sp = src_off;
    for r in 0..tmp_h {
        for x in 0..w {
            tmp[r * 64 + x] = filter_bilin(src, sp + x as isize * 2, mx, 2);
        }
        sp += src_stride as isize;
    }
    for y in 0..h {
        for x in 0..w {
            let s0 = i64::from(tmp[y * 64 + x]);
            let s1 = i64::from(tmp[(y + 1) * 64 + x]);
            let v = (s0 + ((i64::from(my) * (s1 - s0) + 8) >> 4)) as u16;
            let off = y as isize * dst_stride as isize + x as isize * 2;
            let d = rd_u16(dst, off);
            wr_u16(dst, off, if avg { avg_px(d, v) } else { v });
        }
    }
}

macro_rules! bilin_2d_fn {
    ($name:ident, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, w: usize, h: usize, mx: i32, my: i32) {
            do_bilin_2d(dst, dst_stride, src, src_off, src_stride, w, h, mx, my, $avg);
        }
    };
}

bilin_2d_fn!(put_bilin_2d_hv_c, false);
bilin_2d_fn!(avg_bilin_2d_hv_c, true);

macro_rules! def_bilin_1d {
    ($name:ident, $sz:expr, $is_h:expr, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, h: usize, mx: i32, my: i32) {
            let m = if $is_h { mx } else { my };
            let ds: isize = if $is_h { 2 } else { src_stride as isize };
            do_bilin_1d(dst, dst_stride, src, src_off, src_stride, $sz, h, ds, m, $avg);
        }
    };
}

macro_rules! def_bilin_2d {
    ($name:ident, $sz:expr, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, h: usize, mx: i32, my: i32) {
            do_bilin_2d(dst, dst_stride, src, src_off, src_stride, $sz, h, mx, my, $avg);
        }
    };
}

/// Generate the h/v/hv bilinear wrappers for one (size, put/avg).
macro_rules! def_bilin_sz {
    ($h:ident, $v:ident, $hv:ident, $sz:expr, $avg:expr) => {
        def_bilin_1d!($h, $sz, true, $avg);
        def_bilin_1d!($v, $sz, false, $avg);
        def_bilin_2d!($hv, $sz, $avg);
    };
}

def_bilin_sz!(put_bilin_64h, put_bilin_64v, put_bilin_64hv, 64, false);
def_bilin_sz!(put_bilin_32h, put_bilin_32v, put_bilin_32hv, 32, false);
def_bilin_sz!(put_bilin_16h, put_bilin_16v, put_bilin_16hv, 16, false);
def_bilin_sz!(put_bilin_8h, put_bilin_8v, put_bilin_8hv, 8, false);
def_bilin_sz!(put_bilin_4h, put_bilin_4v, put_bilin_4hv, 4, false);
def_bilin_sz!(avg_bilin_64h, avg_bilin_64v, avg_bilin_64hv, 64, true);
def_bilin_sz!(avg_bilin_32h, avg_bilin_32v, avg_bilin_32hv, 32, true);
def_bilin_sz!(avg_bilin_16h, avg_bilin_16v, avg_bilin_16hv, 16, true);
def_bilin_sz!(avg_bilin_8h, avg_bilin_8v, avg_bilin_8hv, 8, true);
def_bilin_sz!(avg_bilin_4h, avg_bilin_4v, avg_bilin_4hv, 4, true);

// ============================================================================
// Scaled MC (vp9dsp_template.c)
// ============================================================================

/// `do_scaled_8tap_c`.
#[allow(clippy::too_many_arguments)]
fn do_scaled_8tap(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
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
    let mut tmp = vec![0u16; 64 * 135];
    let mut sp = src_off - src_stride as isize * 3;
    for r in 0..tmp_h as usize {
        let mut imx = mx;
        let mut ioff = 0isize;
        for x in 0..w {
            tmp[r * 64 + x] = filter_8tap(src, sp + ioff * 2, &filters[imx as usize], 2);
            imx += dx;
            ioff += (imx >> 4) as isize;
            imx &= 0xf;
        }
        sp += src_stride as isize;
    }
    let mut tp = 64 * 3;
    let mut my = my;
    for y in 0..h {
        let filter = &filters[my as usize];
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += i64::from(filter[k]) * i64::from(tmp[(tp + k) * 64 + x]);
            }
            let v = clip_pixel((sum + 64) >> 7);
            let off = y as isize * dst_stride as isize + x as isize * 2;
            let d = rd_u16(dst, off);
            wr_u16(dst, off, if avg { avg_px(d, v) } else { v });
        }
        my += dy;
        tp += (my >> 4) as usize * 64;
        my &= 0xf;
    }
}

macro_rules! scaled_filter_8tap_fn {
    ($name:ident, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, w: usize, h: usize, mx: i32, my: i32, dx: i32, dy: i32, filters: &[[i16; 8]; 16]) {
            do_scaled_8tap(dst, dst_stride, src, src_off, src_stride, w, h, mx, my, dx, dy, $avg, filters);
        }
    };
}

scaled_filter_8tap_fn!(put_scaled_8tap_c, false);
scaled_filter_8tap_fn!(avg_scaled_8tap_c, true);

macro_rules! def_scaled_8tap {
    ($name:ident, $sz:expr, $tyidx:expr, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, h: usize, mx: i32, my: i32, dx: i32, dy: i32) {
            do_scaled_8tap(dst, dst_stride, src, src_off, src_stride, $sz, h, mx, my, dx, dy, $avg, &SUBPEL_FILTERS[$tyidx]);
        }
    };
}

/// `do_scaled_bilin_c`.
#[allow(clippy::too_many_arguments)]
fn do_scaled_bilin(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    avg: bool,
) {
    let mut tmp = vec![0u16; 64 * 129];
    let tmp_h = (((h as i32 - 1) * dy + my) >> 4) + 2;
    let mut sp = src_off;
    for r in 0..tmp_h as usize {
        let mut imx = mx;
        let mut ioff = 0isize;
        for x in 0..w {
            tmp[r * 64 + x] = filter_bilin(src, sp + ioff * 2, imx, 2);
            imx += dx;
            ioff += (imx >> 4) as isize;
            imx &= 0xf;
        }
        sp += src_stride as isize;
    }
    let mut my = my;
    let mut tp = 0usize;
    for y in 0..h {
        for x in 0..w {
            let s0 = i64::from(tmp[tp + x]);
            let s1 = i64::from(tmp[tp + 64 + x]);
            let v = (s0 + ((i64::from(my) * (s1 - s0) + 8) >> 4)) as u16;
            let off = y as isize * dst_stride as isize + x as isize * 2;
            let d = rd_u16(dst, off);
            wr_u16(dst, off, if avg { avg_px(d, v) } else { v });
        }
        my += dy;
        tp += (my >> 4) as usize * 64;
        my &= 0xf;
    }
}

macro_rules! scaled_bilin_fn {
    ($name:ident, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, w: usize, h: usize, mx: i32, my: i32, dx: i32, dy: i32) {
            do_scaled_bilin(dst, dst_stride, src, src_off, src_stride, w, h, mx, my, dx, dy, $avg);
        }
    };
}

scaled_bilin_fn!(put_scaled_bilin_c, false);
scaled_bilin_fn!(avg_scaled_bilin_c, true);

macro_rules! def_scaled_bilin {
    ($name:ident, $sz:expr, $avg:expr) => {
        pub fn $name(dst: &mut [u8], dst_stride: usize, src: &[u8], src_off: isize, src_stride: usize, h: usize, mx: i32, my: i32, dx: i32, dy: i32) {
            do_scaled_bilin(dst, dst_stride, src, src_off, src_stride, $sz, h, mx, my, dx, dy, $avg);
        }
    };
}

def_scaled_8tap!(put_scaled_regular_64, 64, FILTER_8TAP_REGULAR, false);
def_scaled_8tap!(put_scaled_smooth_64, 64, FILTER_8TAP_SMOOTH, false);
def_scaled_8tap!(put_scaled_sharp_64, 64, FILTER_8TAP_SHARP, false);
def_scaled_bilin!(put_scaled_bilin_64, 64, false);
def_scaled_8tap!(put_scaled_regular_32, 32, FILTER_8TAP_REGULAR, false);
def_scaled_8tap!(put_scaled_smooth_32, 32, FILTER_8TAP_SMOOTH, false);
def_scaled_8tap!(put_scaled_sharp_32, 32, FILTER_8TAP_SHARP, false);
def_scaled_bilin!(put_scaled_bilin_32, 32, false);
def_scaled_8tap!(put_scaled_regular_16, 16, FILTER_8TAP_REGULAR, false);
def_scaled_8tap!(put_scaled_smooth_16, 16, FILTER_8TAP_SMOOTH, false);
def_scaled_8tap!(put_scaled_sharp_16, 16, FILTER_8TAP_SHARP, false);
def_scaled_bilin!(put_scaled_bilin_16, 16, false);
def_scaled_8tap!(put_scaled_regular_8, 8, FILTER_8TAP_REGULAR, false);
def_scaled_8tap!(put_scaled_smooth_8, 8, FILTER_8TAP_SMOOTH, false);
def_scaled_8tap!(put_scaled_sharp_8, 8, FILTER_8TAP_SHARP, false);
def_scaled_bilin!(put_scaled_bilin_8, 8, false);
def_scaled_8tap!(put_scaled_regular_4, 4, FILTER_8TAP_REGULAR, false);
def_scaled_8tap!(put_scaled_smooth_4, 4, FILTER_8TAP_SMOOTH, false);
def_scaled_8tap!(put_scaled_sharp_4, 4, FILTER_8TAP_SHARP, false);
def_scaled_bilin!(put_scaled_bilin_4, 4, false);
def_scaled_8tap!(avg_scaled_regular_64, 64, FILTER_8TAP_REGULAR, true);
def_scaled_8tap!(avg_scaled_smooth_64, 64, FILTER_8TAP_SMOOTH, true);
def_scaled_8tap!(avg_scaled_sharp_64, 64, FILTER_8TAP_SHARP, true);
def_scaled_bilin!(avg_scaled_bilin_64, 64, true);
def_scaled_8tap!(avg_scaled_regular_32, 32, FILTER_8TAP_REGULAR, true);
def_scaled_8tap!(avg_scaled_smooth_32, 32, FILTER_8TAP_SMOOTH, true);
def_scaled_8tap!(avg_scaled_sharp_32, 32, FILTER_8TAP_SHARP, true);
def_scaled_bilin!(avg_scaled_bilin_32, 32, true);
def_scaled_8tap!(avg_scaled_regular_16, 16, FILTER_8TAP_REGULAR, true);
def_scaled_8tap!(avg_scaled_smooth_16, 16, FILTER_8TAP_SMOOTH, true);
def_scaled_8tap!(avg_scaled_sharp_16, 16, FILTER_8TAP_SHARP, true);
def_scaled_bilin!(avg_scaled_bilin_16, 16, true);
def_scaled_8tap!(avg_scaled_regular_8, 8, FILTER_8TAP_REGULAR, true);
def_scaled_8tap!(avg_scaled_smooth_8, 8, FILTER_8TAP_SMOOTH, true);
def_scaled_8tap!(avg_scaled_sharp_8, 8, FILTER_8TAP_SHARP, true);
def_scaled_bilin!(avg_scaled_bilin_8, 8, true);
def_scaled_8tap!(avg_scaled_regular_4, 4, FILTER_8TAP_REGULAR, true);
def_scaled_8tap!(avg_scaled_smooth_4, 4, FILTER_8TAP_SMOOTH, true);
def_scaled_8tap!(avg_scaled_sharp_4, 4, FILTER_8TAP_SHARP, true);
def_scaled_bilin!(avg_scaled_bilin_4, 4, true);

// ============================================================================
// VP9DSPContext + ff_vp9dsp_init_10
// ============================================================================

pub type IntraPredFn = fn(&mut [u8], usize, &[u8], &[u8]);
pub type ItxfmFn = fn(&mut [u8], usize, &mut [u8], usize);
pub type LfFn = fn(&mut [u8], usize, i32, i32, i32);
/// `vp9_mc_func`: `(dst, dst_stride, src, src_off, src_stride, h, mx, my)`.
/// `src_off` is the byte index of the reference pixel in `src` (the Rust
/// encoding of the C raw pointer; the C caller passes a pointer into a
/// margin-padded buffer).
pub type McFn = fn(&mut [u8], usize, &[u8], isize, usize, usize, i32, i32);
/// `vp9_scaled_mc_func`: `(dst, dst_stride, src, src_off, src_stride, h, mx, my, dx, dy)`.
pub type SmcFn = fn(&mut [u8], usize, &[u8], isize, usize, usize, i32, i32, i32, i32);

/// `VP9DSPContext` (vp9dsp.h), 10-bit scalar instantiation.
#[derive(Clone, Copy)]
pub struct Vp9Dsp10 {
    /// `[tx][mode]`
    pub intra_pred: [[IntraPredFn; N_INTRA_PRED_MODES]; N_TXFM_SIZES],
    /// `[tx][txtp]` (tx 4 = lossless)
    pub itxfm_add: [[ItxfmFn; N_TXFM_TYPES]; N_TXFM_SIZES + 1],
    /// `[width 0=4,1=8,2=16][0=col(h),1=row(v)]`
    pub loop_filter_8: [[LfFn; 2]; 3],
    /// `[0=col(h),1=row(v)]`
    pub loop_filter_16: [LfFn; 2],
    /// `[w1 0=4,1=8][w2 0=4,1=8][0=col(h),1=row(v)]`
    pub loop_filter_mix2: [[[LfFn; 2]; 2]; 2],
    /// `[hsize][filter][put/avg][!!mx][!!my]`
    pub mc: [[[[[McFn; 2]; 2]; N_FILTERS]; 2]; 5],
    /// `[hsize][filter][put/avg]`
    pub smc: [[[SmcFn; 2]; N_FILTERS]; 5],
}

impl Default for Vp9Dsp10 {
    fn default() -> Self {
        let mut dsp = Self {
            intra_pred: [[vert_4x4; N_INTRA_PRED_MODES]; N_TXFM_SIZES],
            itxfm_add: [[idct_idct_4x4_add; N_TXFM_TYPES]; N_TXFM_SIZES + 1],
            loop_filter_8: [[loop_filter_h_4_8; 2]; 3],
            loop_filter_16: [loop_filter_h_16_16; 2],
            loop_filter_mix2: [[[loop_filter_h_44_16; 2]; 2]; 2],
            mc: [[[[[copy64_c; 2]; 2]; N_FILTERS]; 2]; 5],
            smc: [[[put_scaled_regular_64; 2]; N_FILTERS]; 5],
        };
        ff_vp9dsp_init_10(&mut dsp);
        dsp
    }
}

fn vp9dsp_intrapred_init(dsp: &mut Vp9Dsp10) {
    macro_rules! init_tx {
        ($tx:expr, $vert:ident, $hor:ident, $dc:ident, $dll:ident, $ddr:ident, $vr:ident, $hd:ident, $vl:ident, $hu:ident, $tm:ident, $dcl:ident, $dct:ident, $dc128:ident, $dc127:ident, $dc129:ident) => {
            dsp.intra_pred[$tx][VERT_PRED as usize] = $vert;
            dsp.intra_pred[$tx][HOR_PRED as usize] = $hor;
            dsp.intra_pred[$tx][DC_PRED as usize] = $dc;
            dsp.intra_pred[$tx][DIAG_DOWN_LEFT_PRED as usize] = $dll;
            dsp.intra_pred[$tx][DIAG_DOWN_RIGHT_PRED as usize] = $ddr;
            dsp.intra_pred[$tx][VERT_RIGHT_PRED as usize] = $vr;
            dsp.intra_pred[$tx][HOR_DOWN_PRED as usize] = $hd;
            dsp.intra_pred[$tx][VERT_LEFT_PRED as usize] = $vl;
            dsp.intra_pred[$tx][HOR_UP_PRED as usize] = $hu;
            dsp.intra_pred[$tx][TM_VP8_PRED as usize] = $tm;
            dsp.intra_pred[$tx][LEFT_DC_PRED as usize] = $dcl;
            dsp.intra_pred[$tx][TOP_DC_PRED as usize] = $dct;
            dsp.intra_pred[$tx][DC_128_PRED as usize] = $dc128;
            dsp.intra_pred[$tx][DC_127_PRED as usize] = $dc127;
            dsp.intra_pred[$tx][DC_129_PRED as usize] = $dc129;
        };
    }
    init_tx!(TX_4X4, vert_4x4, hor_4x4, dc_4x4, diag_downleft_4x4, diag_downright_4x4, vert_right_4x4, hor_down_4x4, vert_left_4x4, hor_up_4x4, tm_4x4, dc_left_4x4, dc_top_4x4, dc_128_4x4, dc_127_4x4, dc_129_4x4);
    init_tx!(TX_8X8, vert_8x8, hor_8x8, dc_8x8, diag_downleft_8x8, diag_downright_8x8, vert_right_8x8, hor_down_8x8, vert_left_8x8, hor_up_8x8, tm_8x8, dc_left_8x8, dc_top_8x8, dc_128_8x8, dc_127_8x8, dc_129_8x8);
    init_tx!(TX_16X16, vert_16x16, hor_16x16, dc_16x16, diag_downleft_16x16, diag_downright_16x16, vert_right_16x16, hor_down_16x16, vert_left_16x16, hor_up_16x16, tm_16x16, dc_left_16x16, dc_top_16x16, dc_128_16x16, dc_127_16x16, dc_129_16x16);
    init_tx!(TX_32X32, vert_32x32, hor_32x32, dc_32x32, diag_downleft_32x32, diag_downright_32x32, vert_right_32x32, hor_down_32x32, vert_left_32x32, hor_up_32x32, tm_32x32, dc_left_32x32, dc_top_32x32, dc_128_32x32, dc_127_32x32, dc_129_32x32);
}

fn vp9dsp_itxfm_init(dsp: &mut Vp9Dsp10) {
    dsp.itxfm_add[TX_4X4][DCT_DCT] = idct_idct_4x4_add;
    dsp.itxfm_add[TX_4X4][DCT_ADST] = iadst_idct_4x4_add;
    dsp.itxfm_add[TX_4X4][ADST_DCT] = idct_iadst_4x4_add;
    dsp.itxfm_add[TX_4X4][ADST_ADST] = iadst_iadst_4x4_add;
    dsp.itxfm_add[TX_8X8][DCT_DCT] = idct_idct_8x8_add;
    dsp.itxfm_add[TX_8X8][DCT_ADST] = iadst_idct_8x8_add;
    dsp.itxfm_add[TX_8X8][ADST_DCT] = idct_iadst_8x8_add;
    dsp.itxfm_add[TX_8X8][ADST_ADST] = iadst_iadst_8x8_add;
    dsp.itxfm_add[TX_16X16][DCT_DCT] = idct_idct_16x16_add;
    dsp.itxfm_add[TX_16X16][DCT_ADST] = iadst_idct_16x16_add;
    dsp.itxfm_add[TX_16X16][ADST_DCT] = idct_iadst_16x16_add;
    dsp.itxfm_add[TX_16X16][ADST_ADST] = iadst_iadst_16x16_add;
    // init_idct(TX_32X32, idct_idct_32x32): all four slots = idct_idct_32x32.
    dsp.itxfm_add[TX_32X32][DCT_DCT] = idct_idct_32x32_add;
    dsp.itxfm_add[TX_32X32][DCT_ADST] = idct_idct_32x32_add;
    dsp.itxfm_add[TX_32X32][ADST_DCT] = idct_idct_32x32_add;
    dsp.itxfm_add[TX_32X32][ADST_ADST] = idct_idct_32x32_add;
    // init_idct(4, iwht_iwht_4x4): lossless.
    dsp.itxfm_add[4][DCT_DCT] = iwht_iwht_4x4_add;
    dsp.itxfm_add[4][DCT_ADST] = iwht_iwht_4x4_add;
    dsp.itxfm_add[4][ADST_DCT] = iwht_iwht_4x4_add;
    dsp.itxfm_add[4][ADST_ADST] = iwht_iwht_4x4_add;
}

fn vp9dsp_loopfilter_init(dsp: &mut Vp9Dsp10) {
    dsp.loop_filter_8[0][0] = loop_filter_h_4_8;
    dsp.loop_filter_8[0][1] = loop_filter_v_4_8;
    dsp.loop_filter_8[1][0] = loop_filter_h_8_8;
    dsp.loop_filter_8[1][1] = loop_filter_v_8_8;
    dsp.loop_filter_8[2][0] = loop_filter_h_16_8;
    dsp.loop_filter_8[2][1] = loop_filter_v_16_8;
    dsp.loop_filter_16[0] = loop_filter_h_16_16;
    dsp.loop_filter_16[1] = loop_filter_v_16_16;
    dsp.loop_filter_mix2[0][0][0] = loop_filter_h_44_16;
    dsp.loop_filter_mix2[0][0][1] = loop_filter_v_44_16;
    dsp.loop_filter_mix2[0][1][0] = loop_filter_h_48_16;
    dsp.loop_filter_mix2[0][1][1] = loop_filter_v_48_16;
    dsp.loop_filter_mix2[1][0][0] = loop_filter_h_84_16;
    dsp.loop_filter_mix2[1][0][1] = loop_filter_v_84_16;
    dsp.loop_filter_mix2[1][1][0] = loop_filter_h_88_16;
    dsp.loop_filter_mix2[1][1][1] = loop_filter_v_88_16;
}

fn vp9dsp_mc_init(dsp: &mut Vp9Dsp10) {
    macro_rules! init_fpel {
        ($idx1:expr, $idx2:expr, $copy:ident, $avg:ident) => {
            dsp.mc[$idx1][FILTER_8TAP_SMOOTH][$idx2][0][0] = $copy;
            dsp.mc[$idx1][FILTER_8TAP_REGULAR][$idx2][0][0] = $copy;
            dsp.mc[$idx1][FILTER_8TAP_SHARP][$idx2][0][0] = $copy;
            dsp.mc[$idx1][FILTER_BILINEAR][$idx2][0][0] = $copy;
            dsp.mc[$idx1][FILTER_8TAP_SMOOTH][$idx2 + 1][0][0] = $avg;
            dsp.mc[$idx1][FILTER_8TAP_REGULAR][$idx2 + 1][0][0] = $avg;
            dsp.mc[$idx1][FILTER_8TAP_SHARP][$idx2 + 1][0][0] = $avg;
            dsp.mc[$idx1][FILTER_BILINEAR][$idx2 + 1][0][0] = $avg;
        };
    }
    init_fpel!(0, 0, copy64_c, avg64_c);
    init_fpel!(1, 0, copy32_c, avg32_c);
    init_fpel!(2, 0, copy16_c, avg16_c);
    init_fpel!(3, 0, copy8_c, avg8_c);
    init_fpel!(4, 0, copy4_c, avg4_c);

    macro_rules! init_subpel1 {
        ($idx1:expr, $idx2:expr, $idxh:expr, $idxv:expr, $smooth:ident, $regular:ident, $sharp:ident, $bilin:ident) => {
            dsp.mc[$idx1][FILTER_8TAP_SMOOTH][$idx2][$idxh][$idxv] = $smooth;
            dsp.mc[$idx1][FILTER_8TAP_REGULAR][$idx2][$idxh][$idxv] = $regular;
            dsp.mc[$idx1][FILTER_8TAP_SHARP][$idx2][$idxh][$idxv] = $sharp;
            dsp.mc[$idx1][FILTER_BILINEAR][$idx2][$idxh][$idxv] = $bilin;
        };
    }
    // put, hv
    init_subpel1!(0, 0, 1, 1, put_8tap_smooth_64hv, put_8tap_regular_64hv, put_8tap_sharp_64hv, put_bilin_64hv);
    init_subpel1!(0, 1, 1, 1, put_8tap_smooth_32hv, put_8tap_regular_32hv, put_8tap_sharp_32hv, put_bilin_32hv);
    init_subpel1!(0, 2, 1, 1, put_8tap_smooth_16hv, put_8tap_regular_16hv, put_8tap_sharp_16hv, put_bilin_16hv);
    init_subpel1!(0, 3, 1, 1, put_8tap_smooth_8hv, put_8tap_regular_8hv, put_8tap_sharp_8hv, put_bilin_8hv);
    init_subpel1!(0, 4, 1, 1, put_8tap_smooth_4hv, put_8tap_regular_4hv, put_8tap_sharp_4hv, put_bilin_4hv);
    // put, v
    init_subpel1!(0, 0, 0, 1, put_8tap_smooth_64v, put_8tap_regular_64v, put_8tap_sharp_64v, put_bilin_64v);
    init_subpel1!(0, 1, 0, 1, put_8tap_smooth_32v, put_8tap_regular_32v, put_8tap_sharp_32v, put_bilin_32v);
    init_subpel1!(0, 2, 0, 1, put_8tap_smooth_16v, put_8tap_regular_16v, put_8tap_sharp_16v, put_bilin_16v);
    init_subpel1!(0, 3, 0, 1, put_8tap_smooth_8v, put_8tap_regular_8v, put_8tap_sharp_8v, put_bilin_8v);
    init_subpel1!(0, 4, 0, 1, put_8tap_smooth_4v, put_8tap_regular_4v, put_8tap_sharp_4v, put_bilin_4v);
    // put, h
    init_subpel1!(0, 0, 1, 0, put_8tap_smooth_64h, put_8tap_regular_64h, put_8tap_sharp_64h, put_bilin_64h);
    init_subpel1!(0, 1, 1, 0, put_8tap_smooth_32h, put_8tap_regular_32h, put_8tap_sharp_32h, put_bilin_32h);
    init_subpel1!(0, 2, 1, 0, put_8tap_smooth_16h, put_8tap_regular_16h, put_8tap_sharp_16h, put_bilin_16h);
    init_subpel1!(0, 3, 1, 0, put_8tap_smooth_8h, put_8tap_regular_8h, put_8tap_sharp_8h, put_bilin_8h);
    init_subpel1!(0, 4, 1, 0, put_8tap_smooth_4h, put_8tap_regular_4h, put_8tap_sharp_4h, put_bilin_4h);
    // avg, hv
    init_subpel1!(1, 0, 1, 1, avg_8tap_smooth_64hv, avg_8tap_regular_64hv, avg_8tap_sharp_64hv, avg_bilin_64hv);
    init_subpel1!(1, 1, 1, 1, avg_8tap_smooth_32hv, avg_8tap_regular_32hv, avg_8tap_sharp_32hv, avg_bilin_32hv);
    init_subpel1!(1, 2, 1, 1, avg_8tap_smooth_16hv, avg_8tap_regular_16hv, avg_8tap_sharp_16hv, avg_bilin_16hv);
    init_subpel1!(1, 3, 1, 1, avg_8tap_smooth_8hv, avg_8tap_regular_8hv, avg_8tap_sharp_8hv, avg_bilin_8hv);
    init_subpel1!(1, 4, 1, 1, avg_8tap_smooth_4hv, avg_8tap_regular_4hv, avg_8tap_sharp_4hv, avg_bilin_4hv);
    // avg, v
    init_subpel1!(1, 0, 0, 1, avg_8tap_smooth_64v, avg_8tap_regular_64v, avg_8tap_sharp_64v, avg_bilin_64v);
    init_subpel1!(1, 1, 0, 1, avg_8tap_smooth_32v, avg_8tap_regular_32v, avg_8tap_sharp_32v, avg_bilin_32v);
    init_subpel1!(1, 2, 0, 1, avg_8tap_smooth_16v, avg_8tap_regular_16v, avg_8tap_sharp_16v, avg_bilin_16v);
    init_subpel1!(1, 3, 0, 1, avg_8tap_smooth_8v, avg_8tap_regular_8v, avg_8tap_sharp_8v, avg_bilin_8v);
    init_subpel1!(1, 4, 0, 1, avg_8tap_smooth_4v, avg_8tap_regular_4v, avg_8tap_sharp_4v, avg_bilin_4v);
    // avg, h
    init_subpel1!(1, 0, 1, 0, avg_8tap_smooth_64h, avg_8tap_regular_64h, avg_8tap_sharp_64h, avg_bilin_64h);
    init_subpel1!(1, 1, 1, 0, avg_8tap_smooth_32h, avg_8tap_regular_32h, avg_8tap_sharp_32h, avg_bilin_32h);
    init_subpel1!(1, 2, 1, 0, avg_8tap_smooth_16h, avg_8tap_regular_16h, avg_8tap_sharp_16h, avg_bilin_16h);
    init_subpel1!(1, 3, 1, 0, avg_8tap_smooth_8h, avg_8tap_regular_8h, avg_8tap_sharp_8h, avg_bilin_8h);
    init_subpel1!(1, 4, 1, 0, avg_8tap_smooth_4h, avg_8tap_regular_4h, avg_8tap_sharp_4h, avg_bilin_4h);
}

fn vp9dsp_scaled_mc_init(dsp: &mut Vp9Dsp10) {
    macro_rules! init_scaled {
        ($idx1:expr, $idx2:expr, $smooth:ident, $regular:ident, $sharp:ident, $bilin:ident) => {
            dsp.smc[$idx1][FILTER_8TAP_SMOOTH][$idx2] = $smooth;
            dsp.smc[$idx1][FILTER_8TAP_REGULAR][$idx2] = $regular;
            dsp.smc[$idx1][FILTER_8TAP_SHARP][$idx2] = $sharp;
            dsp.smc[$idx1][FILTER_BILINEAR][$idx2] = $bilin;
        };
    }
    init_scaled!(0, 0, put_scaled_smooth_64, put_scaled_regular_64, put_scaled_sharp_64, put_scaled_bilin_64);
    init_scaled!(0, 1, put_scaled_smooth_32, put_scaled_regular_32, put_scaled_sharp_32, put_scaled_bilin_32);
    init_scaled!(0, 2, put_scaled_smooth_16, put_scaled_regular_16, put_scaled_sharp_16, put_scaled_bilin_16);
    init_scaled!(0, 3, put_scaled_smooth_8, put_scaled_regular_8, put_scaled_sharp_8, put_scaled_bilin_8);
    init_scaled!(0, 4, put_scaled_smooth_4, put_scaled_regular_4, put_scaled_sharp_4, put_scaled_bilin_4);
    init_scaled!(1, 0, avg_scaled_smooth_64, avg_scaled_regular_64, avg_scaled_sharp_64, avg_scaled_bilin_64);
    init_scaled!(1, 1, avg_scaled_smooth_32, avg_scaled_regular_32, avg_scaled_sharp_32, avg_scaled_bilin_32);
    init_scaled!(1, 2, avg_scaled_smooth_16, avg_scaled_regular_16, avg_scaled_sharp_16, avg_scaled_bilin_16);
    init_scaled!(1, 3, avg_scaled_smooth_8, avg_scaled_regular_8, avg_scaled_sharp_8, avg_scaled_bilin_8);
    init_scaled!(1, 4, avg_scaled_smooth_4, avg_scaled_regular_4, avg_scaled_sharp_4, avg_scaled_bilin_4);
}

/// `ff_vp9dsp_init_10(VP9DSPContext *dsp)` — wire every scalar kernel.
pub fn ff_vp9dsp_init_10(dsp: &mut Vp9Dsp10) {
    vp9dsp_intrapred_init(dsp);
    vp9dsp_itxfm_init(dsp);
    vp9dsp_loopfilter_init(dsp);
    vp9dsp_mc_init(dsp);
    vp9dsp_scaled_mc_init(dsp);
}
