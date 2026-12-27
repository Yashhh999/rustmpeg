//! H.264 / AVC / MPEG-4 Part 10 / SVQ3 / RV40 / VP7 / VP8 intra prediction.
//!
//! Literal port of `libavcodec/h264pred.c` + `libavcodec/h264pred_template.c`
//! + `libavcodec/bit_depth_template.c` (FFmpeg `release/9.1`).
//!
//! # Upstream surface
//!
//! `ff_h264_pred_init()` fills an [`H264PredContext`] with four prediction
//! tables plus five residual-adding tables:
//!
//! ```text
//! pred4x4[15]   (src, topright, stride)
//! pred8x8l[12]  (src, has_topleft, has_topright, stride)
//! pred8x8[11]   (src, stride)          // 8x8 or 8x16 depending on chroma_format_idc
//! pred16x16[9]  (src, stride)
//! pred4x4_add[2] / pred8x8l_add[2] / pred8x8l_filter_add[2]
//! pred8x8_add[3] / pred16x16_add[3]
//! ```
//!
//! The C `uint8_t *` pixel buffers are Rust `&mut [u8]` byte slices with the
//! byte offset of `src` passed separately (`src: usize`); `stride` is the
//! **byte** stride (`ptrdiff_t`).  For `BIT_DEPTH > 8` a pixel is a
//! native-endian `u16`, exactly like `bit_depth_template.c`'s
//! `pixel = uint16_t`.  `topright` is a separate slice of at least 4 pixels
//! (the C `const uint8_t *topright`); kernels that ignore it never read it.
//! The `*_add` kernels take the residual block as `&mut [T]` where `T` is
//! [`DctCoef`] (`i16` for 8-bit, `i32` otherwise) and zero it in place at the
//! end, matching the C `memset`.
//!
//! # Bit-exactness notes (traps)
//!
//! * `BIT_DEPTH == 8`: `pixel = u8`, `dctcoef = i16`, `CLIP = av_clip_uint8`.
//!   `BIT_DEPTH > 8`: `pixel = u16`, `dctcoef = i32`,
//!   `CLIP = av_clip_uintp2(a, BIT_DEPTH)`.
//! * `stride >>= sizeof(pixel) - 1` is a byte-stride -> pixel-stride shift.
//!   This port keeps the byte stride and multiplies the column by the pixel
//!   size instead; identical for every valid (pixel-aligned) stride.
//! * The C `>>` on signed `int` is arithmetic; Rust `i32 >>` matches.  C `/`
//!   truncates toward zero; the SVQ3 plane path uses `/ 4` and `/ 16` and is
//!   transcribed with Rust `/` (same semantics).
//! * `pred4x4_horizontal_up` and `pred4x4_horizontal_vp8` contain an upstream
//!   typo: `(l2 + 2*l3 + l3 + 2) >> 2` (the second `l3` should be `l4`).  It
//!   is reproduced bit-for-bit.
//! * The `*_add` / `*_filter_add` kernels accumulate in a `pixel` (`u8`/`u16`)
//!   with wrapping truncation after *every* residual addition (`v += block[k]`),
//!   not a single wide sum.
//! * `pred8x8l_*` first low-pass filters the boundary pixels
//!   (`PREDICT_8x8_LOAD_TOP` / `_LEFT`, including the `has_topleft` /
//!   `has_topright` edge replication) and *then* applies the directional
//!   filter to the filtered values (double filtering).
//! * `pred8x8l_horizontal_up`'s tail is `(l6 + 3*l7 + 2) >> 2` then an `l7`
//!   splat; `pred8x8l_vertical_left`'s tail is `(t10 + 2*t11 + t12 + 2) >> 2`.
//! * `tm_vp8` is `clip(top[x] + left - lt, 0, 255)` (the C `ff_crop_tab`
//!   indirection).
//! * `pred4x4_127_dc` / `pred4x4_129_dc` and the `pred8x8`/`pred16x16`
//!   `127_dc`/`129_dc` variants only exist for `BIT_DEPTH == 8` (the C guards
//!   them with `#if BIT_DEPTH == 8`).
//! * The C `H264PredContext` leaves entries that `ff_h264_pred_init` does not
//!   install uninitialised (calling one is UB).  Rust models that as
//!   `Option<fn>`; `None` means "not installed".
//! * `pred8x8_dc` / `pred8x16_dc` compute **all** quadrant splats from the
//!   *accumulated* `dc0..dc4` (`dc3splat = (dc1 + dc2 + 4) >> 3`,
//!   `dc4splat = (dc3 + 2) >> 2`, ...).  Shadowing the accumulators with the
//!   splatted values silently corrupts the cross-quadrant entries.
//! * `pred8x8l_dc` / `pred8x8l_top_dc` sum only `t0..t7` (the eight top
//!   samples), **not** the full 16-sample filtered boundary.
//! * `pred8x8_mad_cow_dc_l00` / `_0l0` (and the `8x16` twins) address the
//!   bottom-right / top-right 4x4 with `src + 4*sizeof(pixel)` — a *column*
//!   offset, not a row offset.
//! * The `*_add` drivers address each 4x4 sub-block at `pix + block_offset[i]`
//!   (`block_offset` is relative to `pix`, not absolute).  The 8x16 drivers
//!   read `block_offset[0..3]` and `block_offset[8..11]` (never `[4..7]`) and
//!   `block[0..127]`.
//! * `pred4x4_vertical_left_vp8`'s `(3,2)` entry is `(t4 + 2*t5 + t6 + 2) >> 2`
//!   (the RV40 twin uses `avg2(t4, t5)` there).
//! * `pred4x4_vertical_left_rv40` takes an `l0` parameter the C never uses.
//! * The C header declares `int16_t *block` for the `*_add` tables, but for
//!   `BIT_DEPTH > 8` the real functions take `int32_t *` (the upstream
//!   assignment is an incompatible-pointer-type warning).  The Rust API
//!   models this correctly with `DctCoef` (`i16` / `i32`).
//! * The C `topright` argument is `src + 4 - stride` (the top row, four pixels
//!   to the right), not `src + 4`.
//!
//! # Documented limits
//!
//! * The C API takes raw pointers and happily reads/writes out of bounds on
//!   malformed arguments.  The safe port panics on slice bounds instead; valid
//!   inputs are bit-identical.
//! * `stride == 0` aliases every row onto the same bytes.  The port reproduces
//!   the C sequential read-modify-write order.
//! * Architecture SIMD overrides (`x86` / `arm` / `mips` / ...) are not
//!   ported; the C reference kernels are bit-exact with them for all valid
//!   inputs.
//! * `ff_h264_pred_init` asserts `bit_depth <= 8` for the 8-bit entry point and
//!   `bit_depth in {9,10,12,14}` for the high-bit-depth one, matching the C
//!   `av_assert0(bit_depth<=8)` / `switch (bit_depth)`.
//! * The `pred8x8l_*` kernels require `topright.len() >= 4` pixels only for
//!   the `pred4x4` modes that read it; the rest ignore the slice.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::missing_panics_doc,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::fn_params_excessive_bools,
    clippy::module_name_repetitions,
    clippy::needless_range_loop,
    non_upper_case_globals
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_RV40, AV_CODEC_ID_SVQ3, AV_CODEC_ID_VP7, AV_CODEC_ID_VP8};

// ---------------------------------------------------------------------------
// Prediction-mode indices (libavcodec/h264pred.h)
// ---------------------------------------------------------------------------

pub const VERT_PRED: usize = 0;
pub const HOR_PRED: usize = 1;
pub const DC_PRED: usize = 2;
pub const DIAG_DOWN_LEFT_PRED: usize = 3;
pub const DIAG_DOWN_RIGHT_PRED: usize = 4;
pub const VERT_RIGHT_PRED: usize = 5;
pub const HOR_DOWN_PRED: usize = 6;
pub const VERT_LEFT_PRED: usize = 7;
pub const HOR_UP_PRED: usize = 8;

// DC edge (not for VP8)
pub const LEFT_DC_PRED: usize = 9;
pub const TOP_DC_PRED: usize = 10;
pub const DC_128_PRED: usize = 11;

// RV40 specific
pub const DIAG_DOWN_LEFT_PRED_RV40_NODOWN: usize = 12;
pub const HOR_UP_PRED_RV40_NODOWN: usize = 13;
pub const VERT_LEFT_PRED_RV40_NODOWN: usize = 14;

// VP8 specific
pub const TM_VP8_PRED: usize = 9;
pub const VERT_VP8_PRED: usize = 10;
pub const HOR_VP8_PRED: usize = 14;
pub const DC_127_PRED: usize = 12;
pub const DC_129_PRED: usize = 13;

pub const DC_PRED8x8: usize = 0;
pub const HOR_PRED8x8: usize = 1;
pub const VERT_PRED8x8: usize = 2;
pub const PLANE_PRED8x8: usize = 3;

// DC edge
pub const LEFT_DC_PRED8x8: usize = 4;
pub const TOP_DC_PRED8x8: usize = 5;
pub const DC_128_PRED8x8: usize = 6;

// H.264/SVQ3 (8x8) specific
pub const ALZHEIMER_DC_L0T_PRED8x8: usize = 7;
pub const ALZHEIMER_DC_0LT_PRED8x8: usize = 8;
pub const ALZHEIMER_DC_L00_PRED8x8: usize = 9;
pub const ALZHEIMER_DC_0L0_PRED8x8: usize = 10;

// VP8 specific
pub const DC_127_PRED8x8: usize = 7;
pub const DC_129_PRED8x8: usize = 8;

pub const PART_NOT_AVAILABLE: i32 = -2;

// ---------------------------------------------------------------------------
// Coefficient type (bit_depth_template.c: dctcoef)
// ---------------------------------------------------------------------------

/// `dctcoef`: `int16_t` for `BIT_DEPTH == 8`, `int32_t` otherwise.
///
/// [`DctCoef::put`] reproduces the C store into `dctcoef` (truncating for
/// `i16`, bit-reinterpreting for `i32`).
pub trait DctCoef: Copy {
    fn get(self) -> i32;
    fn put(v: i32) -> Self;
}

impl DctCoef for i16 {
    #[inline]
    fn get(self) -> i32 {
        self as i32
    }
    #[inline]
    fn put(v: i32) -> Self {
        v as i16
    }
}

impl DctCoef for i32 {
    #[inline]
    fn get(self) -> i32 {
        self
    }
    #[inline]
    fn put(v: i32) -> Self {
        v
    }
}

// ---------------------------------------------------------------------------
// Pixel access (bit_depth_template.c + libavutil/common.h)
// ---------------------------------------------------------------------------

/// `av_clip_uint8_c`.
#[inline]
fn clip_u8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clip_uintp2_c`.
#[inline]
fn clip_u2(a: i32, p: u32) -> u16 {
    let mask = (1u32 << p) - 1;
    if (a as u32) & !mask != 0 {
        (((!a) >> 31) as u32 & mask) as u16
    } else {
        a as u16
    }
}

/// Byte offset of pixel `(x, y)` relative to `src` (a byte offset into `buf`).
///
/// `src + x * pixel_size + y * byte_stride`; identical to the C
/// `src[x + y * (stride >> (sizeof(pixel) - 1))]` for pixel-aligned strides.
#[inline(always)]
fn poff<const BD: u32>(src: usize, stride: isize, x: isize, y: isize) -> usize {
    let ps: isize = if BD == 8 { 1 } else { 2 };
    (src as isize + x * ps + y * stride) as usize
}

/// Read pixel `(x, y)` (may be negative: top row / left column).
#[inline(always)]
fn g<const BD: u32>(buf: &[u8], src: usize, stride: isize, x: isize, y: isize) -> i32 {
    let i = poff::<BD>(src, stride, x, y);
    if BD == 8 {
        buf[i] as i32
    } else {
        u16::from_ne_bytes([buf[i], buf[i + 1]]) as i32
    }
}

/// Store pixel `(x, y)` without clipping (the C prediction kernels assign an
/// in-range `int` to `pixel`, i.e. truncate).
#[inline(always)]
fn st<const BD: u32>(buf: &mut [u8], src: usize, stride: isize, x: isize, y: isize, v: i32) {
    let i = poff::<BD>(src, stride, x, y);
    if BD == 8 {
        buf[i] = v as u8;
    } else {
        let e = (v as u16).to_ne_bytes();
        buf[i] = e[0];
        buf[i + 1] = e[1];
    }
}

/// Store pixel `(x, y)` with `CLIP` (`av_clip_uint8` / `av_clip_uintp2`).
#[inline(always)]
fn stc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize, x: isize, y: isize, v: i32) {
    if BD == 8 {
        st::<8>(buf, src, stride, x, y, clip_u8(v) as i32);
    } else {
        st::<BD>(buf, src, stride, x, y, clip_u2(v, BD) as i32);
    }
}

/// Read `topright[i]` (the C `const uint8_t *topright`).
#[inline(always)]
fn trg<const BD: u32>(tr: &[u8], i: usize) -> i32 {
    if BD == 8 {
        tr[i] as i32
    } else {
        u16::from_ne_bytes([tr[2 * i], tr[2 * i + 1]]) as i32
    }
}

/// Fill a `w` x `h` block starting at `src` with `v`.
#[inline]
fn fill<const BD: u32>(buf: &mut [u8], src: usize, stride: isize, w: usize, h: usize, v: i32) {
    for y in 0..h {
        for x in 0..w {
            st::<BD>(buf, src, stride, x as isize, y as isize, v);
        }
    }
}

/// Wrap an accumulator into the `pixel` type (`u8`/`u16`), matching the C
/// `pixel v = ...; v += block[k];` truncation after every step.
#[inline(always)]
fn px_wrap<const BD: u32>(v: i32) -> i32 {
    if BD == 8 {
        (v as u8) as i32
    } else {
        (v as u16) as i32
    }
}

/// `(a + 2*b + c + 2) >> 2` (the H.264 3-tap low-pass).
#[inline(always)]
fn lp3(a: i32, b: i32, c: i32) -> i32 {
    (a + 2 * b + c + 2) >> 2
}

/// `(a + b + 1) >> 1` (the H.264 2-tap average).
#[inline(always)]
fn avg2(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

// ---------------------------------------------------------------------------
// H264PredContext (libavcodec/h264pred.h)
// ---------------------------------------------------------------------------

pub type Pred4x4Fn = fn(&mut [u8], usize, &[u8], isize);
pub type Pred8x8lFn = fn(&mut [u8], usize, bool, bool, isize);
pub type Pred8x8Fn = fn(&mut [u8], usize, isize);
pub type Pred16x16Fn = fn(&mut [u8], usize, isize);
pub type Pred4x4AddFn<T> = fn(&mut [u8], usize, &mut [T], isize);
pub type Pred8x8lAddFn<T> = fn(&mut [u8], usize, &mut [T], isize);
pub type Pred8x8lFilterAddFn<T> = fn(&mut [u8], usize, &mut [T], bool, bool, isize);
pub type Pred8x8AddFn<T> = fn(&mut [u8], usize, &[i32], &mut [T], isize);
pub type Pred16x16AddFn<T> = fn(&mut [u8], usize, &[i32], &mut [T], isize);

/// `H264PredContext`: the four prediction tables plus the residual-adding
/// tables.  `None` marks an entry that `ff_h264_pred_init` does not install
/// (the C leaves it uninitialised).
#[derive(Clone, Debug)]
pub struct H264PredContext<T: DctCoef> {
    pub pred4x4: [Option<Pred4x4Fn>; 15],
    pub pred8x8l: [Option<Pred8x8lFn>; 12],
    pub pred8x8: [Option<Pred8x8Fn>; 11],
    pub pred16x16: [Option<Pred16x16Fn>; 9],
    pub pred4x4_add: [Option<Pred4x4AddFn<T>>; 2],
    pub pred8x8l_add: [Option<Pred8x8lAddFn<T>>; 2],
    pub pred8x8l_filter_add: [Option<Pred8x8lFilterAddFn<T>>; 2],
    pub pred8x8_add: [Option<Pred8x8AddFn<T>>; 3],
    pub pred16x16_add: [Option<Pred16x16AddFn<T>>; 3],
}

impl<T: DctCoef> Default for H264PredContext<T> {
    fn default() -> Self {
        Self {
            pred4x4: [None; 15],
            pred8x8l: [None; 12],
            pred8x8: [None; 11],
            pred16x16: [None; 9],
            pred4x4_add: [None; 2],
            pred8x8l_add: [None; 2],
            pred8x8l_filter_add: [None; 2],
            pred8x8_add: [None; 3],
            pred16x16_add: [None; 3],
        }
    }
}

// ---------------------------------------------------------------------------
// pred4x4 (libavcodec/h264pred_template.c)
// ---------------------------------------------------------------------------

/// `pred4x4_vertical`.
pub fn pred4x4_vertical<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let t = [
        g::<BD>(buf, src, stride, 0, -1),
        g::<BD>(buf, src, stride, 1, -1),
        g::<BD>(buf, src, stride, 2, -1),
        g::<BD>(buf, src, stride, 3, -1),
    ];
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    for y in 0..4 {
        for x in 0..4 {
            p(x, y, t[x as usize]);
        }
    }
}

/// `pred4x4_horizontal`.
pub fn pred4x4_horizontal<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let l = [
        g::<BD>(buf, src, stride, -1, 0),
        g::<BD>(buf, src, stride, -1, 1),
        g::<BD>(buf, src, stride, -1, 2),
        g::<BD>(buf, src, stride, -1, 3),
    ];
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    for y in 0..4 {
        for x in 0..4 {
            p(x, y, l[y as usize]);
        }
    }
}

/// `pred4x4_dc`.
pub fn pred4x4_dc<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let dc = (g::<BD>(buf, src, stride, 0, -1)
        + g::<BD>(buf, src, stride, 1, -1)
        + g::<BD>(buf, src, stride, 2, -1)
        + g::<BD>(buf, src, stride, 3, -1)
        + g::<BD>(buf, src, stride, -1, 0)
        + g::<BD>(buf, src, stride, -1, 1)
        + g::<BD>(buf, src, stride, -1, 2)
        + g::<BD>(buf, src, stride, -1, 3)
        + 4)
        >> 3;
    fill::<BD>(buf, src, stride, 4, 4, dc);
}

/// `pred4x4_left_dc`.
pub fn pred4x4_left_dc<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let dc = (g::<BD>(buf, src, stride, -1, 0)
        + g::<BD>(buf, src, stride, -1, 1)
        + g::<BD>(buf, src, stride, -1, 2)
        + g::<BD>(buf, src, stride, -1, 3)
        + 2)
        >> 2;
    fill::<BD>(buf, src, stride, 4, 4, dc);
}

/// `pred4x4_top_dc`.
pub fn pred4x4_top_dc<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let dc = (g::<BD>(buf, src, stride, 0, -1)
        + g::<BD>(buf, src, stride, 1, -1)
        + g::<BD>(buf, src, stride, 2, -1)
        + g::<BD>(buf, src, stride, 3, -1)
        + 2)
        >> 2;
    fill::<BD>(buf, src, stride, 4, 4, dc);
}

/// `pred4x4_128_dc`.
pub fn pred4x4_128_dc<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    fill::<BD>(buf, src, stride, 4, 4, 1 << (BD - 1));
}

/// `pred4x4_down_right`.
pub fn pred4x4_down_right<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let lt = g::<BD>(buf, src, stride, -1, -1);
    let t = [
        g::<BD>(buf, src, stride, 0, -1),
        g::<BD>(buf, src, stride, 1, -1),
        g::<BD>(buf, src, stride, 2, -1),
        g::<BD>(buf, src, stride, 3, -1),
    ];
    let l = [
        g::<BD>(buf, src, stride, -1, 0),
        g::<BD>(buf, src, stride, -1, 1),
        g::<BD>(buf, src, stride, -1, 2),
        g::<BD>(buf, src, stride, -1, 3),
    ];
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 3, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
    p(0, 2, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
    p(1, 3, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
    p(0, 1, (l[1] + 2 * l[0] + lt + 2) >> 2);
    p(1, 2, (l[1] + 2 * l[0] + lt + 2) >> 2);
    p(2, 3, (l[1] + 2 * l[0] + lt + 2) >> 2);
    p(0, 0, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(1, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(2, 2, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(3, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(1, 0, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(2, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(3, 2, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(2, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(3, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(3, 0, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
}

/// `pred4x4_down_left`.
pub fn pred4x4_down_left<const BD: u32>(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let t = [
        g::<BD>(buf, src, stride, 0, -1),
        g::<BD>(buf, src, stride, 1, -1),
        g::<BD>(buf, src, stride, 2, -1),
        g::<BD>(buf, src, stride, 3, -1),
    ];
    let t4 = trg::<BD>(tr, 0);
    let t5 = trg::<BD>(tr, 1);
    let t6 = trg::<BD>(tr, 2);
    let t7 = trg::<BD>(tr, 3);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 0, (t[0] + t[2] + 2 * t[1] + 2) >> 2);
    p(1, 0, (t[1] + t[3] + 2 * t[2] + 2) >> 2);
    p(0, 1, (t[1] + t[3] + 2 * t[2] + 2) >> 2);
    p(2, 0, (t[2] + t4 + 2 * t[3] + 2) >> 2);
    p(1, 1, (t[2] + t4 + 2 * t[3] + 2) >> 2);
    p(0, 2, (t[2] + t4 + 2 * t[3] + 2) >> 2);
    p(3, 0, (t[3] + t5 + 2 * t4 + 2) >> 2);
    p(2, 1, (t[3] + t5 + 2 * t4 + 2) >> 2);
    p(1, 2, (t[3] + t5 + 2 * t4 + 2) >> 2);
    p(0, 3, (t[3] + t5 + 2 * t4 + 2) >> 2);
    p(3, 1, (t4 + t6 + 2 * t5 + 2) >> 2);
    p(2, 2, (t4 + t6 + 2 * t5 + 2) >> 2);
    p(1, 3, (t4 + t6 + 2 * t5 + 2) >> 2);
    p(3, 2, (t5 + t7 + 2 * t6 + 2) >> 2);
    p(2, 3, (t5 + t7 + 2 * t6 + 2) >> 2);
    p(3, 3, (t6 + 3 * t7 + 2) >> 2);
}

/// `pred4x4_vertical_right`.
pub fn pred4x4_vertical_right<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let lt = g::<BD>(buf, src, stride, -1, -1);
    let t = [
        g::<BD>(buf, src, stride, 0, -1),
        g::<BD>(buf, src, stride, 1, -1),
        g::<BD>(buf, src, stride, 2, -1),
        g::<BD>(buf, src, stride, 3, -1),
    ];
    let l = [
        g::<BD>(buf, src, stride, -1, 0),
        g::<BD>(buf, src, stride, -1, 1),
        g::<BD>(buf, src, stride, -1, 2),
        g::<BD>(buf, src, stride, -1, 3),
    ];
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 0, avg2(lt, t[0]));
    p(1, 2, avg2(lt, t[0]));
    p(1, 0, avg2(t[0], t[1]));
    p(2, 2, avg2(t[0], t[1]));
    p(2, 0, avg2(t[1], t[2]));
    p(3, 2, avg2(t[1], t[2]));
    p(3, 0, avg2(t[2], t[3]));
    p(0, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(1, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(1, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(2, 3, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(2, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(3, 3, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(3, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(0, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
    p(0, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
}

/// `pred4x4_vertical_left`.
pub fn pred4x4_vertical_left<const BD: u32>(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let t = [
        g::<BD>(buf, src, stride, 0, -1),
        g::<BD>(buf, src, stride, 1, -1),
        g::<BD>(buf, src, stride, 2, -1),
        g::<BD>(buf, src, stride, 3, -1),
    ];
    let t4 = trg::<BD>(tr, 0);
    let t5 = trg::<BD>(tr, 1);
    let t6 = trg::<BD>(tr, 2);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 0, avg2(t[0], t[1]));
    p(1, 0, avg2(t[1], t[2]));
    p(0, 2, avg2(t[1], t[2]));
    p(2, 0, avg2(t[2], t[3]));
    p(1, 2, avg2(t[2], t[3]));
    p(3, 0, avg2(t[3], t4));
    p(2, 2, avg2(t[3], t4));
    p(3, 2, avg2(t4, t5));
    p(0, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(1, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(0, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(2, 1, (t[2] + 2 * t[3] + t4 + 2) >> 2);
    p(1, 3, (t[2] + 2 * t[3] + t4 + 2) >> 2);
    p(3, 1, (t[3] + 2 * t4 + t5 + 2) >> 2);
    p(2, 3, (t[3] + 2 * t4 + t5 + 2) >> 2);
    p(3, 3, (t4 + 2 * t5 + t6 + 2) >> 2);
}

/// `pred4x4_horizontal_up`.
///
/// Trap: the upstream `(l2 + 2*l3 + l3 + 2) >> 2` typo (second `l3` should be
/// `l4`) is reproduced bit-for-bit.
pub fn pred4x4_horizontal_up<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let l = [
        g::<BD>(buf, src, stride, -1, 0),
        g::<BD>(buf, src, stride, -1, 1),
        g::<BD>(buf, src, stride, -1, 2),
        g::<BD>(buf, src, stride, -1, 3),
    ];
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 0, avg2(l[0], l[1]));
    p(1, 0, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
    p(2, 0, avg2(l[1], l[2]));
    p(0, 1, avg2(l[1], l[2]));
    p(3, 0, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
    p(1, 1, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
    p(2, 1, avg2(l[2], l[3]));
    p(0, 2, avg2(l[2], l[3]));
    p(3, 1, (l[2] + 2 * l[3] + l[3] + 2) >> 2);
    p(1, 2, (l[2] + 2 * l[3] + l[3] + 2) >> 2);
    p(3, 2, l[3]);
    p(1, 3, l[3]);
    p(0, 3, l[3]);
    p(2, 2, l[3]);
    p(2, 3, l[3]);
    p(3, 3, l[3]);
}

/// `pred4x4_horizontal_down`.
pub fn pred4x4_horizontal_down<const BD: u32>(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let lt = g::<BD>(buf, src, stride, -1, -1);
    let t = [
        g::<BD>(buf, src, stride, 0, -1),
        g::<BD>(buf, src, stride, 1, -1),
        g::<BD>(buf, src, stride, 2, -1),
        g::<BD>(buf, src, stride, 3, -1),
    ];
    let l = [
        g::<BD>(buf, src, stride, -1, 0),
        g::<BD>(buf, src, stride, -1, 1),
        g::<BD>(buf, src, stride, -1, 2),
        g::<BD>(buf, src, stride, -1, 3),
    ];
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 0, avg2(lt, l[0]));
    p(2, 1, avg2(lt, l[0]));
    p(1, 0, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(3, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(2, 0, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(3, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(0, 1, avg2(l[0], l[1]));
    p(2, 2, avg2(l[0], l[1]));
    p(1, 1, (lt + 2 * l[0] + l[1] + 2) >> 2);
    p(3, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
    p(0, 2, avg2(l[1], l[2]));
    p(2, 3, avg2(l[1], l[2]));
    p(1, 2, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
    p(3, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
    p(0, 3, avg2(l[2], l[3]));
    p(1, 3, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
}

// ---------------------------------------------------------------------------
// pred16x16 (libavcodec/h264pred_template.c)
// ---------------------------------------------------------------------------

/// `pred16x16_vertical`.
pub fn pred16x16_vertical<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut t = [0i32; 16];
    for x in 0..16 {
        t[x] = g::<BD>(buf, src, stride, x as isize, -1);
    }
    for y in 0..16 {
        for x in 0..16 {
            st::<BD>(buf, src, stride, x as isize, y as isize, t[x]);
        }
    }
}

/// `pred16x16_horizontal`.
pub fn pred16x16_horizontal<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    for y in 0..16 {
        let v = g::<BD>(buf, src, stride, -1, y as isize);
        for x in 0..16 {
            st::<BD>(buf, src, stride, x as isize, y as isize, v);
        }
    }
}

/// `pred16x16_dc`.
pub fn pred16x16_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc = 0;
    for i in 0..16 {
        dc += g::<BD>(buf, src, stride, -1, i as isize);
    }
    for i in 0..16 {
        dc += g::<BD>(buf, src, stride, i as isize, -1);
    }
    fill::<BD>(buf, src, stride, 16, 16, (dc + 16) >> 5);
}

/// `pred16x16_left_dc`.
pub fn pred16x16_left_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc = 0;
    for i in 0..16 {
        dc += g::<BD>(buf, src, stride, -1, i as isize);
    }
    fill::<BD>(buf, src, stride, 16, 16, (dc + 8) >> 4);
}

/// `pred16x16_top_dc`.
pub fn pred16x16_top_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc = 0;
    for i in 0..16 {
        dc += g::<BD>(buf, src, stride, i as isize, -1);
    }
    fill::<BD>(buf, src, stride, 16, 16, (dc + 8) >> 4);
}

/// `pred16x16_128_dc`.
pub fn pred16x16_128_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    fill::<BD>(buf, src, stride, 16, 16, 1 << (BD - 1));
}

/// `pred16x16_127_dc` (only instantiated for `BIT_DEPTH == 8`).
pub fn pred16x16_127_dc(buf: &mut [u8], src: usize, stride: isize) {
    fill::<8>(buf, src, stride, 16, 16, 127);
}

/// `pred16x16_129_dc` (only instantiated for `BIT_DEPTH == 8`).
pub fn pred16x16_129_dc(buf: &mut [u8], src: usize, stride: isize) {
    fill::<8>(buf, src, stride, 16, 16, 129);
}

/// `pred16x16_plane_compat` (`svq3` / `rv40` select the SVQ3 / RV40 H/V
/// scaling; both false is the plain H.264 plane).
fn pred16x16_plane_compat<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    svq3: bool,
    rv40: bool,
) {
    let mut h = g::<BD>(buf, src, stride, 8, -1) - g::<BD>(buf, src, stride, 6, -1);
    let mut v = g::<BD>(buf, src, stride, -1, 8) - g::<BD>(buf, src, stride, -1, 6);
    for k in 2..=8 {
        let k = k as isize;
        h += k as i32
            * (g::<BD>(buf, src, stride, 7 + k, -1) - g::<BD>(buf, src, stride, 7 - k, -1));
        v += k as i32
            * (g::<BD>(buf, src, stride, -1, 7 + k) - g::<BD>(buf, src, stride, -1, 7 - k));
    }
    if svq3 {
        h = (5 * (h / 4)) / 16;
        v = (5 * (v / 4)) / 16;
        // required for 100% accuracy
        std::mem::swap(&mut h, &mut v);
    } else if rv40 {
        h = (h + (h >> 2)) >> 4;
        v = (v + (v >> 2)) >> 4;
    } else {
        h = (5 * h + 32) >> 6;
        v = (5 * v + 32) >> 6;
    }
    let mut a = 16 * (g::<BD>(buf, src, stride, -1, 15) + g::<BD>(buf, src, stride, 15, -1) + 1)
        - 7 * (v + h);
    for y in 0..16 {
        let b = a;
        a += v;
        for x in 0..16 {
            stc::<BD>(buf, src, stride, x as isize, y as isize, (b + x * h) >> 5);
        }
    }
}

/// `pred16x16_plane`.
pub fn pred16x16_plane<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred16x16_plane_compat::<BD>(buf, src, stride, false, false);
}

// ---------------------------------------------------------------------------
// pred8x8 / pred8x16 (libavcodec/h264pred_template.c)
// ---------------------------------------------------------------------------

/// `pred8x8_vertical`.
pub fn pred8x8_vertical<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut t = [0i32; 8];
    for x in 0..8 {
        t[x] = g::<BD>(buf, src, stride, x as isize, -1);
    }
    for y in 0..8 {
        for x in 0..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, t[x]);
        }
    }
}

/// `pred8x16_vertical`.
pub fn pred8x16_vertical<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut t = [0i32; 8];
    for x in 0..8 {
        t[x] = g::<BD>(buf, src, stride, x as isize, -1);
    }
    for y in 0..16 {
        for x in 0..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, t[x]);
        }
    }
}

/// `pred8x8_horizontal`.
pub fn pred8x8_horizontal<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    for y in 0..8 {
        let v = g::<BD>(buf, src, stride, -1, y as isize);
        for x in 0..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, v);
        }
    }
}

/// `pred8x16_horizontal`.
pub fn pred8x16_horizontal<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    for y in 0..16 {
        let v = g::<BD>(buf, src, stride, -1, y as isize);
        for x in 0..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, v);
        }
    }
}

/// `pred8x8_128_dc`.
pub fn pred8x8_128_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    fill::<BD>(buf, src, stride, 8, 8, 1 << (BD - 1));
}

/// `pred8x16_128_dc` (two `pred8x8_128_dc` calls, second at `+8*stride`).
pub fn pred8x16_128_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_128_dc::<BD>(buf, src, stride);
    let s2 = (src as isize + 8 * stride) as usize;
    pred8x8_128_dc::<BD>(buf, s2, stride);
}

/// `pred8x8_127_dc` (only instantiated for `BIT_DEPTH == 8`).
pub fn pred8x8_127_dc(buf: &mut [u8], src: usize, stride: isize) {
    fill::<8>(buf, src, stride, 8, 8, 127);
}

/// `pred8x8_129_dc` (only instantiated for `BIT_DEPTH == 8`).
pub fn pred8x8_129_dc(buf: &mut [u8], src: usize, stride: isize) {
    fill::<8>(buf, src, stride, 8, 8, 129);
}

/// `pred8x8_left_dc`.
pub fn pred8x8_left_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0;
    let mut dc2 = 0;
    for i in 0..4 {
        dc0 += g::<BD>(buf, src, stride, -1, i as isize);
        dc2 += g::<BD>(buf, src, stride, -1, (i + 4) as isize);
    }
    let dc0 = (dc0 + 2) >> 2;
    let dc2 = (dc2 + 2) >> 2;
    for y in 0..4 {
        for x in 0..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, dc0);
        }
    }
    for y in 4..8 {
        for x in 0..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, dc2);
        }
    }
}

/// `pred8x16_left_dc` (two `pred8x8_left_dc` calls).
pub fn pred8x16_left_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_left_dc::<BD>(buf, src, stride);
    let s2 = (src as isize + 8 * stride) as usize;
    pred8x8_left_dc::<BD>(buf, s2, stride);
}

/// `pred8x8_top_dc`.
pub fn pred8x8_top_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0;
    let mut dc1 = 0;
    for i in 0..4 {
        dc0 += g::<BD>(buf, src, stride, i as isize, -1);
        dc1 += g::<BD>(buf, src, stride, (i + 4) as isize, -1);
    }
    let dc0 = (dc0 + 2) >> 2;
    let dc1 = (dc1 + 2) >> 2;
    for y in 0..8 {
        for x in 0..4 {
            st::<BD>(buf, src, stride, x as isize, y as isize, dc0);
        }
        for x in 4..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, dc1);
        }
    }
}

/// `pred8x16_top_dc`.
pub fn pred8x16_top_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0;
    let mut dc1 = 0;
    for i in 0..4 {
        dc0 += g::<BD>(buf, src, stride, i as isize, -1);
        dc1 += g::<BD>(buf, src, stride, (i + 4) as isize, -1);
    }
    let dc0 = (dc0 + 2) >> 2;
    let dc1 = (dc1 + 2) >> 2;
    for y in 0..16 {
        for x in 0..4 {
            st::<BD>(buf, src, stride, x as isize, y as isize, dc0);
        }
        for x in 4..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, dc1);
        }
    }
}

/// `pred8x8_dc`.
pub fn pred8x8_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0;
    let mut dc1 = 0;
    let mut dc2 = 0;
    for i in 0..4 {
        dc0 += g::<BD>(buf, src, stride, -1, i as isize) + g::<BD>(buf, src, stride, i as isize, -1);
        dc1 += g::<BD>(buf, src, stride, (i + 4) as isize, -1);
        dc2 += g::<BD>(buf, src, stride, -1, (i + 4) as isize);
    }
    // The C computes the four quadrant splats from the *accumulated* dc0..dc2
    // (dc3splat reuses dc1/dc2, not the splatted dc1splat/dc2splat).
    let s0 = (dc0 + 4) >> 3;
    let s1 = (dc1 + 2) >> 2;
    let s2 = (dc2 + 2) >> 2;
    let s3 = (dc1 + dc2 + 4) >> 3;
    for y in 0..4 {
        for x in 0..4 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s0);
        }
        for x in 4..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s1);
        }
    }
    for y in 4..8 {
        for x in 0..4 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s2);
        }
        for x in 4..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s3);
        }
    }
}

/// `pred8x16_dc`.
pub fn pred8x16_dc<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0;
    let mut dc1 = 0;
    let mut dc2 = 0;
    let mut dc3 = 0;
    let mut dc4 = 0;
    for i in 0..4 {
        dc0 += g::<BD>(buf, src, stride, -1, i as isize) + g::<BD>(buf, src, stride, i as isize, -1);
        dc1 += g::<BD>(buf, src, stride, (i + 4) as isize, -1);
        dc2 += g::<BD>(buf, src, stride, -1, (i + 4) as isize);
        dc3 += g::<BD>(buf, src, stride, -1, (i + 8) as isize);
        dc4 += g::<BD>(buf, src, stride, -1, (i + 12) as isize);
    }
    // The C computes all eight quadrant splats from the *accumulated*
    // dc0..dc4 (dc4splat..dc7splat reuse dc1/dc3/dc4, not the splatted values).
    let s0 = (dc0 + 4) >> 3;
    let s1 = (dc1 + 2) >> 2;
    let s2 = (dc2 + 2) >> 2;
    let s3 = (dc1 + dc2 + 4) >> 3;
    let s4 = (dc3 + 2) >> 2;
    let s5 = (dc1 + dc3 + 4) >> 3;
    let s6 = (dc4 + 2) >> 2;
    let s7 = (dc1 + dc4 + 4) >> 3;
    for y in 0..4 {
        for x in 0..4 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s0);
        }
        for x in 4..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s1);
        }
    }
    for y in 4..8 {
        for x in 0..4 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s2);
        }
        for x in 4..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s3);
        }
    }
    for y in 8..12 {
        for x in 0..4 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s4);
        }
        for x in 4..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s5);
        }
    }
    for y in 12..16 {
        for x in 0..4 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s6);
        }
        for x in 4..8 {
            st::<BD>(buf, src, stride, x as isize, y as isize, s7);
        }
    }
}

/// `pred8x8_plane`.
pub fn pred8x8_plane<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut h = g::<BD>(buf, src, stride, 4, -1) - g::<BD>(buf, src, stride, 2, -1);
    let mut v = g::<BD>(buf, src, stride, -1, 4) - g::<BD>(buf, src, stride, -1, 2);
    for k in 2..=4 {
        let k = k as isize;
        h += k as i32
            * (g::<BD>(buf, src, stride, 3 + k, -1) - g::<BD>(buf, src, stride, 3 - k, -1));
        v += k as i32
            * (g::<BD>(buf, src, stride, -1, 3 + k) - g::<BD>(buf, src, stride, -1, 3 - k));
    }
    h = (17 * h + 16) >> 5;
    v = (17 * v + 16) >> 5;
    let mut a = 16 * (g::<BD>(buf, src, stride, -1, 7) + g::<BD>(buf, src, stride, 7, -1) + 1)
        - 3 * (v + h);
    for y in 0..8 {
        let b = a;
        a += v;
        for x in 0..8 {
            stc::<BD>(buf, src, stride, x as isize, y as isize, (b + x * h) >> 5);
        }
    }
}

/// `pred8x16_plane`.
pub fn pred8x16_plane<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    let mut h = g::<BD>(buf, src, stride, 4, -1) - g::<BD>(buf, src, stride, 2, -1);
    let mut v = g::<BD>(buf, src, stride, -1, 8) - g::<BD>(buf, src, stride, -1, 6);
    for k in 2..=4 {
        let k = k as isize;
        h += k as i32
            * (g::<BD>(buf, src, stride, 3 + k, -1) - g::<BD>(buf, src, stride, 3 - k, -1));
        v += k as i32
            * (g::<BD>(buf, src, stride, -1, 7 + k) - g::<BD>(buf, src, stride, -1, 7 - k));
    }
    for k in 5..=8 {
        let k = k as isize;
        v += k as i32
            * (g::<BD>(buf, src, stride, -1, 7 + k) - g::<BD>(buf, src, stride, -1, 7 - k));
    }
    h = (17 * h + 16) >> 5;
    v = (5 * v + 32) >> 6;
    let mut a = 16 * (g::<BD>(buf, src, stride, -1, 15) + g::<BD>(buf, src, stride, 7, -1) + 1)
        - 7 * v
        - 3 * h;
    for y in 0..16 {
        let b = a;
        a += v;
        for x in 0..8 {
            stc::<BD>(buf, src, stride, x as isize, y as isize, (b + x * h) >> 5);
        }
    }
}

// ---------------------------------------------------------------------------
// Pixel-stride helpers for the C `src + n*stride` / `src + n*sizeof(pixel)`
// pointer arithmetic used by the mad_cow chains and the 8x16 wrappers.
// ---------------------------------------------------------------------------

/// `stride >>= sizeof(pixel) - 1` (byte stride -> pixel stride).
#[inline(always)]
fn pix_stride<const BD: u32>(stride: isize) -> isize {
    if BD == 8 {
        stride
    } else {
        stride >> 1
    }
}

/// Byte offset of `src + n` pixels (`n * pixel_stride * pixel_size`).
#[inline(always)]
fn pix_off<const BD: u32>(src: usize, stride: isize, n: isize) -> usize {
    let ps: isize = if BD == 8 { 1 } else { 2 };
    (src as isize + n * pix_stride::<BD>(stride) * ps) as usize
}

/// Byte offset of `src + n` pixels to the *right* (`n * sizeof(pixel)`).
#[inline(always)]
fn col_off<const BD: u32>(src: usize, n: isize) -> usize {
    let ps: isize = if BD == 8 { 1 } else { 2 };
    (src as isize + n * ps) as usize
}

// ---------------------------------------------------------------------------
// pred8x8_mad_cow_dc_* (libavcodec/h264pred_template.c, FUNC not FUNCC)
// ---------------------------------------------------------------------------

/// `pred8x8_mad_cow_dc_l0t`.
pub fn pred8x8_mad_cow_dc_l0t<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_top_dc::<BD>(buf, src, stride);
    pred4x4_dc::<BD>(buf, src, &[], stride);
}

/// `pred8x16_mad_cow_dc_l0t`.
pub fn pred8x16_mad_cow_dc_l0t<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_top_dc::<BD>(buf, src, stride);
    pred4x4_dc::<BD>(buf, src, &[], stride);
}

/// `pred8x8_mad_cow_dc_0lt`.
pub fn pred8x8_mad_cow_dc_0lt<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_dc::<BD>(buf, src, stride);
    pred4x4_top_dc::<BD>(buf, src, &[], stride);
}

/// `pred8x16_mad_cow_dc_0lt`.
pub fn pred8x16_mad_cow_dc_0lt<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_dc::<BD>(buf, src, stride);
    pred4x4_top_dc::<BD>(buf, src, &[], stride);
}

/// `pred8x8_mad_cow_dc_l00`.
pub fn pred8x8_mad_cow_dc_l00<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_left_dc::<BD>(buf, src, stride);
    let s2 = pix_off::<BD>(src, stride, 4);
    pred4x4_128_dc::<BD>(buf, s2, &[], stride);
    let s3 = col_off::<BD>(s2, 4);
    pred4x4_128_dc::<BD>(buf, s3, &[], stride);
}

/// `pred8x16_mad_cow_dc_l00`.
pub fn pred8x16_mad_cow_dc_l00<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_left_dc::<BD>(buf, src, stride);
    let s2 = pix_off::<BD>(src, stride, 4);
    pred4x4_128_dc::<BD>(buf, s2, &[], stride);
    let s3 = col_off::<BD>(s2, 4);
    pred4x4_128_dc::<BD>(buf, s3, &[], stride);
}

/// `pred8x8_mad_cow_dc_0l0`.
pub fn pred8x8_mad_cow_dc_0l0<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_left_dc::<BD>(buf, src, stride);
    pred4x4_128_dc::<BD>(buf, src, &[], stride);
    let s3 = col_off::<BD>(src, 4);
    pred4x4_128_dc::<BD>(buf, s3, &[], stride);
}

/// `pred8x16_mad_cow_dc_0l0`.
pub fn pred8x16_mad_cow_dc_0l0<const BD: u32>(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_left_dc::<BD>(buf, src, stride);
    pred4x4_128_dc::<BD>(buf, src, &[], stride);
    let s3 = col_off::<BD>(src, 4);
    pred4x4_128_dc::<BD>(buf, s3, &[], stride);
}

// ---------------------------------------------------------------------------
// pred8x8l (libavcodec/h264pred_template.c)
// ---------------------------------------------------------------------------

/// Filtered `pred8x8l` boundary: `t[0..16]`, `l[0..8]`, `lt`
/// (`PREDICT_8x8_LOAD_TOP` / `_LEFT` / `_TOPLEFT` / `_TOPRIGHT`).
#[inline]
fn load8x8l<const BD: u32>(
    buf: &[u8],
    src: usize,
    stride: isize,
    has_topleft: bool,
    has_topright: bool,
) -> ([i32; 16], [i32; 8], i32) {
    let rd = |x: isize, y: isize| g::<BD>(buf, src, stride, x, y);
    let mut l = [0i32; 8];
    let tl = if has_topleft { rd(-1, -1) } else { rd(-1, 0) };
    l[0] = (tl + 2 * rd(-1, 0) + rd(-1, 1) + 2) >> 2;
    for y in 1..=6 {
        let y = y as isize;
        l[y as usize] = (rd(-1, y - 1) + 2 * rd(-1, y) + rd(-1, y + 1) + 2) >> 2;
    }
    l[7] = (rd(-1, 6) + 3 * rd(-1, 7) + 2) >> 2;

    let mut t = [0i32; 16];
    let tt = if has_topleft { rd(-1, -1) } else { rd(0, -1) };
    t[0] = (tt + 2 * rd(0, -1) + rd(1, -1) + 2) >> 2;
    for x in 1..=6 {
        let x = x as isize;
        t[x as usize] = (rd(x - 1, -1) + 2 * rd(x, -1) + rd(x + 1, -1) + 2) >> 2;
    }
    let t7 = if has_topright { rd(8, -1) } else { rd(7, -1) };
    t[7] = (t7 + 2 * rd(7, -1) + rd(6, -1) + 2) >> 2;
    if has_topright {
        for x in 8..=14 {
            let x = x as isize;
            t[x as usize] = (rd(x - 1, -1) + 2 * rd(x, -1) + rd(x + 1, -1) + 2) >> 2;
        }
        t[15] = (rd(14, -1) + 3 * rd(15, -1) + 2) >> 2;
    } else {
        let v = rd(7, -1);
        for x in 8..16 {
            t[x] = v;
        }
    }
    let lt = (rd(-1, 0) + 2 * rd(-1, -1) + rd(0, -1) + 2) >> 2;
    (t, l, lt)
}

/// `pred8x8l_128_dc`.
pub fn pred8x8l_128_dc<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    _has_topleft: bool,
    _has_topright: bool,
    stride: isize,
) {
    fill::<BD>(buf, src, stride, 8, 8, 1 << (BD - 1));
}

/// `pred8x8l_left_dc`.
pub fn pred8x8l_left_dc<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let dc = (l.iter().sum::<i32>() + 4) >> 3;
    fill::<BD>(buf, src, stride, 8, 8, dc);
}

/// `pred8x8l_top_dc`.
///
/// Only `t0..t7` enter the DC (the C macro sums the eight top samples, not
/// the full 16-sample filtered boundary).
pub fn pred8x8l_top_dc<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let dc = (t[..8].iter().sum::<i32>() + 4) >> 3;
    fill::<BD>(buf, src, stride, 8, 8, dc);
}

/// `pred8x8l_dc`.
///
/// Only `t0..t7` enter the DC (the C macro sums the eight top samples, not
/// the full 16-sample filtered boundary).
pub fn pred8x8l_dc<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let dc = (l.iter().sum::<i32>() + t[..8].iter().sum::<i32>() + 8) >> 4;
    fill::<BD>(buf, src, stride, 8, 8, dc);
}

/// `pred8x8l_horizontal`.
pub fn pred8x8l_horizontal<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    for y in 0..8 {
        for x in 0..8 {
            p(x, y, l[y as usize]);
        }
    }
}

/// `pred8x8l_vertical`.
pub fn pred8x8l_vertical<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    for y in 0..8 {
        for x in 0..8 {
            p(x, y, t[x as usize]);
        }
    }
}

/// `pred8x8l_down_left`.
pub fn pred8x8l_down_left<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    for y in 0..8 {
        for x in 0..8 {
            let s = x + y;
            let v = if s < 14 {
                lp3(t[s], t[s + 1], t[s + 2])
            } else {
                (t[14] + 3 * t[15] + 2) >> 2
            };
            p(x as isize, y as isize, v);
        }
    }
}

/// `pred8x8l_down_right`.
pub fn pred8x8l_down_right<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    // D[k] for k = x - y + 7, k = 0..14.
    let mut d = [0i32; 15];
    for k in 0..6 {
        d[k] = lp3(l[7 - k], l[6 - k], l[5 - k]);
    }
    d[6] = lp3(l[1], l[0], lt);
    d[7] = lp3(l[0], lt, t[0]);
    d[8] = lp3(lt, t[0], t[1]);
    for k in 9..15 {
        d[k] = lp3(t[k - 9], t[k - 8], t[k - 7]);
    }
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    for y in 0..8 {
        for x in 0..8 {
            p(
                x as isize,
                y as isize,
                d[(x as isize - y as isize + 7) as usize],
            );
        }
    }
}

/// `pred8x8l_vertical_right`.
pub fn pred8x8l_vertical_right<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 6, (l[5] + 2 * l[4] + l[3] + 2) >> 2);
    p(0, 7, (l[6] + 2 * l[5] + l[4] + 2) >> 2);
    p(0, 4, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
    p(1, 6, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
    p(0, 5, (l[4] + 2 * l[3] + l[2] + 2) >> 2);
    p(1, 7, (l[4] + 2 * l[3] + l[2] + 2) >> 2);
    p(0, 2, (l[1] + 2 * l[0] + lt + 2) >> 2);
    p(1, 4, (l[1] + 2 * l[0] + lt + 2) >> 2);
    p(2, 6, (l[1] + 2 * l[0] + lt + 2) >> 2);
    p(0, 3, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
    p(1, 5, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
    p(2, 7, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
    p(0, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(1, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(2, 5, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(3, 7, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(0, 0, avg2(lt, t[0]));
    p(1, 2, avg2(lt, t[0]));
    p(2, 4, avg2(lt, t[0]));
    p(3, 6, avg2(lt, t[0]));
    p(1, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(2, 3, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(3, 5, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(4, 7, (lt + 2 * t[0] + t[1] + 2) >> 2);
    p(1, 0, avg2(t[0], t[1]));
    p(2, 2, avg2(t[0], t[1]));
    p(3, 4, avg2(t[0], t[1]));
    p(4, 6, avg2(t[0], t[1]));
    p(2, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(3, 3, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(4, 5, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(5, 7, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(2, 0, avg2(t[1], t[2]));
    p(3, 2, avg2(t[1], t[2]));
    p(4, 4, avg2(t[1], t[2]));
    p(5, 6, avg2(t[1], t[2]));
    p(3, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(4, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(5, 5, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(6, 7, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(3, 0, avg2(t[2], t[3]));
    p(4, 2, avg2(t[2], t[3]));
    p(5, 4, avg2(t[2], t[3]));
    p(6, 6, avg2(t[2], t[3]));
    p(4, 1, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(5, 3, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(6, 5, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(7, 7, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(4, 0, avg2(t[3], t[4]));
    p(5, 2, avg2(t[3], t[4]));
    p(6, 4, avg2(t[3], t[4]));
    p(7, 6, avg2(t[3], t[4]));
    p(5, 1, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(6, 3, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(7, 5, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(5, 0, avg2(t[4], t[5]));
    p(6, 2, avg2(t[4], t[5]));
    p(7, 4, avg2(t[4], t[5]));
    p(6, 1, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
    p(7, 3, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
    p(6, 0, avg2(t[5], t[6]));
    p(7, 2, avg2(t[5], t[6]));
    p(7, 1, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
    p(7, 0, avg2(t[6], t[7]));
}

/// `pred8x8l_horizontal_down`.
pub fn pred8x8l_horizontal_down<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 7, avg2(l[6], l[7]));
    p(1, 7, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
    p(0, 6, avg2(l[5], l[6]));
    p(2, 7, avg2(l[5], l[6]));
    p(1, 6, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
    p(3, 7, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
    p(0, 5, avg2(l[4], l[5]));
    p(2, 6, avg2(l[4], l[5]));
    p(4, 7, avg2(l[4], l[5]));
    p(1, 5, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(3, 6, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(5, 7, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(0, 4, avg2(l[3], l[4]));
    p(2, 5, avg2(l[3], l[4]));
    p(4, 6, avg2(l[3], l[4]));
    p(6, 7, avg2(l[3], l[4]));
    p(1, 4, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
    p(3, 5, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
    p(5, 6, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
    p(7, 7, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
    p(0, 3, avg2(l[2], l[3]));
    p(2, 4, avg2(l[2], l[3]));
    p(4, 5, avg2(l[2], l[3]));
    p(6, 6, avg2(l[2], l[3]));
    p(1, 3, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
    p(3, 4, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
    p(5, 5, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
    p(7, 6, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
    p(0, 2, avg2(l[1], l[2]));
    p(2, 3, avg2(l[1], l[2]));
    p(4, 4, avg2(l[1], l[2]));
    p(6, 5, avg2(l[1], l[2]));
    p(1, 2, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
    p(3, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
    p(5, 4, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
    p(7, 5, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
    p(0, 1, avg2(l[0], l[1]));
    p(2, 2, avg2(l[0], l[1]));
    p(4, 3, avg2(l[0], l[1]));
    p(6, 4, avg2(l[0], l[1]));
    p(1, 1, (lt + 2 * l[0] + l[1] + 2) >> 2);
    p(3, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
    p(5, 3, (lt + 2 * l[0] + l[1] + 2) >> 2);
    p(7, 4, (lt + 2 * l[0] + l[1] + 2) >> 2);
    p(0, 0, avg2(lt, l[0]));
    p(2, 1, avg2(lt, l[0]));
    p(4, 2, avg2(lt, l[0]));
    p(6, 3, avg2(lt, l[0]));
    p(1, 0, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(3, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(5, 2, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(7, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
    p(2, 0, (t[1] + 2 * t[0] + lt + 2) >> 2);
    p(4, 1, (t[1] + 2 * t[0] + lt + 2) >> 2);
    p(6, 2, (t[1] + 2 * t[0] + lt + 2) >> 2);
    p(3, 0, (t[2] + 2 * t[1] + t[0] + 2) >> 2);
    p(5, 1, (t[2] + 2 * t[1] + t[0] + 2) >> 2);
    p(7, 2, (t[2] + 2 * t[1] + t[0] + 2) >> 2);
    p(4, 0, (t[3] + 2 * t[2] + t[1] + 2) >> 2);
    p(6, 1, (t[3] + 2 * t[2] + t[1] + 2) >> 2);
    p(5, 0, (t[4] + 2 * t[3] + t[2] + 2) >> 2);
    p(7, 1, (t[4] + 2 * t[3] + t[2] + 2) >> 2);
    p(6, 0, (t[5] + 2 * t[4] + t[3] + 2) >> 2);
    p(7, 0, (t[6] + 2 * t[5] + t[4] + 2) >> 2);
}

/// `pred8x8l_vertical_left`.
pub fn pred8x8l_vertical_left<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 0, avg2(t[0], t[1]));
    p(0, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(0, 2, avg2(t[1], t[2]));
    p(1, 0, avg2(t[1], t[2]));
    p(0, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(1, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(0, 4, avg2(t[2], t[3]));
    p(1, 2, avg2(t[2], t[3]));
    p(2, 0, avg2(t[2], t[3]));
    p(0, 5, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(1, 3, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(2, 1, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(0, 6, avg2(t[3], t[4]));
    p(1, 4, avg2(t[3], t[4]));
    p(2, 2, avg2(t[3], t[4]));
    p(3, 0, avg2(t[3], t[4]));
    p(0, 7, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(1, 5, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(2, 3, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(3, 1, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(1, 6, avg2(t[4], t[5]));
    p(2, 4, avg2(t[4], t[5]));
    p(3, 2, avg2(t[4], t[5]));
    p(4, 0, avg2(t[4], t[5]));
    p(1, 7, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
    p(2, 5, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
    p(3, 3, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
    p(4, 1, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
    p(2, 6, avg2(t[5], t[6]));
    p(3, 4, avg2(t[5], t[6]));
    p(4, 2, avg2(t[5], t[6]));
    p(5, 0, avg2(t[5], t[6]));
    p(2, 7, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
    p(3, 5, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
    p(4, 3, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
    p(5, 1, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
    p(3, 6, avg2(t[6], t[7]));
    p(4, 4, avg2(t[6], t[7]));
    p(5, 2, avg2(t[6], t[7]));
    p(6, 0, avg2(t[6], t[7]));
    p(3, 7, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
    p(4, 5, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
    p(5, 3, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
    p(6, 1, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
    p(4, 6, avg2(t[7], t[8]));
    p(5, 4, avg2(t[7], t[8]));
    p(6, 2, avg2(t[7], t[8]));
    p(7, 0, avg2(t[7], t[8]));
    p(4, 7, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
    p(5, 5, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
    p(6, 3, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
    p(7, 1, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
    p(5, 6, avg2(t[8], t[9]));
    p(6, 4, avg2(t[8], t[9]));
    p(7, 2, avg2(t[8], t[9]));
    p(5, 7, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
    p(6, 5, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
    p(7, 3, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
    p(6, 6, avg2(t[9], t[10]));
    p(7, 4, avg2(t[9], t[10]));
    p(6, 7, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
    p(7, 5, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
    p(7, 6, avg2(t[10], t[11]));
    p(7, 7, (t[10] + 2 * t[11] + t[12] + 2) >> 2);
}

/// `pred8x8l_horizontal_up`.
pub fn pred8x8l_horizontal_up<const BD: u32>(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    let mut p = |x: isize, y: isize, v: i32| st::<BD>(buf, src, stride, x, y, v);
    p(0, 0, avg2(l[0], l[1]));
    p(1, 0, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
    p(0, 1, avg2(l[1], l[2]));
    p(2, 0, avg2(l[1], l[2]));
    p(1, 1, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
    p(3, 0, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
    p(0, 2, avg2(l[2], l[3]));
    p(2, 1, avg2(l[2], l[3]));
    p(4, 0, avg2(l[2], l[3]));
    p(1, 2, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
    p(3, 1, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
    p(5, 0, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
    p(0, 3, avg2(l[3], l[4]));
    p(2, 2, avg2(l[3], l[4]));
    p(4, 1, avg2(l[3], l[4]));
    p(6, 0, avg2(l[3], l[4]));
    p(1, 3, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(3, 2, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(5, 1, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(7, 0, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(0, 4, avg2(l[4], l[5]));
    p(2, 3, avg2(l[4], l[5]));
    p(4, 2, avg2(l[4], l[5]));
    p(6, 1, avg2(l[4], l[5]));
    p(1, 4, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
    p(3, 3, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
    p(5, 2, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
    p(7, 1, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
    p(0, 5, avg2(l[5], l[6]));
    p(2, 4, avg2(l[5], l[6]));
    p(4, 3, avg2(l[5], l[6]));
    p(6, 2, avg2(l[5], l[6]));
    p(1, 5, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
    p(3, 4, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
    p(5, 3, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
    p(7, 2, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
    p(0, 6, avg2(l[6], l[7]));
    p(2, 5, avg2(l[6], l[7]));
    p(4, 4, avg2(l[6], l[7]));
    p(6, 3, avg2(l[6], l[7]));
    p(1, 6, (l[6] + 3 * l[7] + 2) >> 2);
    p(3, 5, (l[6] + 3 * l[7] + 2) >> 2);
    p(5, 4, (l[6] + 3 * l[7] + 2) >> 2);
    p(7, 3, (l[6] + 3 * l[7] + 2) >> 2);
    for &(x, y) in &[
        (0, 7),
        (1, 7),
        (2, 6),
        (2, 7),
        (3, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (4, 7),
        (5, 5),
        (5, 6),
        (5, 7),
        (6, 4),
        (6, 5),
        (6, 6),
        (6, 7),
        (7, 4),
        (7, 5),
        (7, 6),
        (7, 7),
    ] {
        p(x, y, l[7]);
    }
}

// ---------------------------------------------------------------------------
// pred8x8l_*_filter_add (libavcodec/h264pred_template.c)
// ---------------------------------------------------------------------------

/// `pred8x8l_vertical_filter_add`.
pub fn pred8x8l_vertical_filter_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block: &mut [T],
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    for i in 0..8 {
        let mut v = t[i];
        for y in 0..8 {
            v = px_wrap::<BD>(v + block[8 * y + i].get());
            st::<BD>(buf, src, stride, i as isize, y as isize, v);
        }
    }
    block[..64].fill(T::put(0));
}

/// `pred8x8l_horizontal_filter_add`.
pub fn pred8x8l_horizontal_filter_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block: &mut [T],
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = load8x8l::<BD>(buf, src, stride, has_topleft, has_topright);
    for i in 0..8 {
        let mut v = l[i];
        for x in 0..8 {
            v = px_wrap::<BD>(v + block[8 * i + x].get());
            st::<BD>(buf, src, stride, x as isize, i as isize, v);
        }
    }
    block[..64].fill(T::put(0));
}

// ---------------------------------------------------------------------------
// *_add (libavcodec/h264pred_template.c)
// ---------------------------------------------------------------------------

/// `pred4x4_vertical_add`.
pub fn pred4x4_vertical_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block: &mut [T],
    stride: isize,
) {
    for i in 0..4 {
        let mut v = g::<BD>(buf, src, stride, i as isize, -1);
        for y in 0..4 {
            v = px_wrap::<BD>(v + block[4 * y + i].get());
            st::<BD>(buf, src, stride, i as isize, y as isize, v);
        }
    }
    block[..16].fill(T::put(0));
}

/// `pred4x4_horizontal_add`.
pub fn pred4x4_horizontal_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block: &mut [T],
    stride: isize,
) {
    for y in 0..4 {
        let mut v = g::<BD>(buf, src, stride, -1, y as isize);
        for x in 0..4 {
            v = px_wrap::<BD>(v + block[4 * y + x].get());
            st::<BD>(buf, src, stride, x as isize, y as isize, v);
        }
    }
    block[..16].fill(T::put(0));
}

/// `pred8x8l_vertical_add`.
pub fn pred8x8l_vertical_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block: &mut [T],
    stride: isize,
) {
    for i in 0..8 {
        let mut v = g::<BD>(buf, src, stride, i as isize, -1);
        for y in 0..8 {
            v = px_wrap::<BD>(v + block[8 * y + i].get());
            st::<BD>(buf, src, stride, i as isize, y as isize, v);
        }
    }
    block[..64].fill(T::put(0));
}

/// `pred8x8l_horizontal_add`.
pub fn pred8x8l_horizontal_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block: &mut [T],
    stride: isize,
) {
    for y in 0..8 {
        let mut v = g::<BD>(buf, src, stride, -1, y as isize);
        for x in 0..8 {
            v = px_wrap::<BD>(v + block[8 * y + x].get());
            st::<BD>(buf, src, stride, x as isize, y as isize, v);
        }
    }
    block[..64].fill(T::put(0));
}

/// `pred16x16_vertical_add`.
pub fn pred16x16_vertical_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
) {
    for i in 0..16 {
        let off = src + block_offset[i] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        pred4x4_vertical_add::<T, BD>(buf, off, b, stride);
    }
}

/// `pred16x16_horizontal_add`.
pub fn pred16x16_horizontal_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
) {
    for i in 0..16 {
        let off = src + block_offset[i] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        pred4x4_horizontal_add::<T, BD>(buf, off, b, stride);
    }
}

/// `pred8x8_vertical_add`.
pub fn pred8x8_vertical_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
) {
    for i in 0..4 {
        let off = src + block_offset[i] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        pred4x4_vertical_add::<T, BD>(buf, off, b, stride);
    }
}

/// `pred8x16_vertical_add`.
pub fn pred8x16_vertical_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
) {
    for i in 0..4 {
        let off = src + block_offset[i] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        pred4x4_vertical_add::<T, BD>(buf, off, b, stride);
    }
    for i in 4..8 {
        let off = src + block_offset[i + 4] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        pred4x4_vertical_add::<T, BD>(buf, off, b, stride);
    }
}

/// `pred8x8_horizontal_add`.
pub fn pred8x8_horizontal_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
) {
    for i in 0..4 {
        let off = src + block_offset[i] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        pred4x4_horizontal_add::<T, BD>(buf, off, b, stride);
    }
}

/// `pred8x16_horizontal_add`.
pub fn pred8x16_horizontal_add<T: DctCoef, const BD: u32>(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
) {
    for i in 0..4 {
        let off = src + block_offset[i] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        pred4x4_horizontal_add::<T, BD>(buf, off, b, stride);
    }
    for i in 4..8 {
        let off = src + block_offset[i + 4] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        pred4x4_horizontal_add::<T, BD>(buf, off, b, stride);
    }
}

// ---------------------------------------------------------------------------
// h264pred.c: 8-bit-only specials
// ---------------------------------------------------------------------------

/// `pred4x4_127_dc_c`.
pub fn pred4x4_127_dc(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    fill::<8>(buf, src, stride, 4, 4, 0x7F);
}

/// `pred4x4_129_dc_c`.
pub fn pred4x4_129_dc(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    fill::<8>(buf, src, stride, 4, 4, 0x81);
}

/// `pred4x4_vertical_vp8_c`.
pub fn pred4x4_vertical_vp8(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let lt = g::<8>(buf, src, stride, -1, -1);
    let t = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
        trg::<8>(tr, 0),
        trg::<8>(tr, 1),
        trg::<8>(tr, 2),
        trg::<8>(tr, 3),
    ];
    let v = [
        (lt + 2 * t[0] + t[1] + 2) >> 2,
        (t[0] + 2 * t[1] + t[2] + 2) >> 2,
        (t[1] + 2 * t[2] + t[3] + 2) >> 2,
        (t[2] + 2 * t[3] + t[4] + 2) >> 2,
    ];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    for y in 0..4 {
        for x in 0..4 {
            p(x, y, v[x as usize]);
        }
    }
}

/// `pred4x4_horizontal_vp8_c`.
///
/// Trap: the upstream `(l2 + 2*l3 + l3 + 2) >> 2` typo (second `l3` should be
/// `l4`) is reproduced bit-for-bit.
pub fn pred4x4_horizontal_vp8(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let lt = g::<8>(buf, src, stride, -1, -1);
    let l = [
        g::<8>(buf, src, stride, -1, 0),
        g::<8>(buf, src, stride, -1, 1),
        g::<8>(buf, src, stride, -1, 2),
        g::<8>(buf, src, stride, -1, 3),
    ];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    let v = [
        (lt + 2 * l[0] + l[1] + 2) >> 2,
        (l[0] + 2 * l[1] + l[2] + 2) >> 2,
        (l[1] + 2 * l[2] + l[3] + 2) >> 2,
        (l[2] + 2 * l[3] + l[3] + 2) >> 2,
    ];
    for y in 0..4 {
        for x in 0..4 {
            p(x, y, v[y as usize]);
        }
    }
}

/// `pred4x4_down_left_svq3_c`.
pub fn pred4x4_down_left_svq3(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let t = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
    ];
    let l = [
        g::<8>(buf, src, stride, -1, 0),
        g::<8>(buf, src, stride, -1, 1),
        g::<8>(buf, src, stride, -1, 2),
        g::<8>(buf, src, stride, -1, 3),
    ];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    p(0, 0, (l[1] + t[1]) >> 1);
    p(1, 0, (l[2] + t[2]) >> 1);
    p(0, 1, (l[2] + t[2]) >> 1);
    for &(x, y) in &[
        (2, 0),
        (1, 1),
        (0, 2),
        (3, 0),
        (2, 1),
        (1, 2),
        (0, 3),
        (3, 1),
        (2, 2),
        (1, 3),
        (3, 2),
        (2, 3),
        (3, 3),
    ] {
        p(x, y, (l[3] + t[3]) >> 1);
    }
}

/// `pred4x4_down_left_rv40_c`.
pub fn pred4x4_down_left_rv40(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let t = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
        trg::<8>(tr, 0),
        trg::<8>(tr, 1),
        trg::<8>(tr, 2),
        trg::<8>(tr, 3),
    ];
    let l = [
        g::<8>(buf, src, stride, -1, 0),
        g::<8>(buf, src, stride, -1, 1),
        g::<8>(buf, src, stride, -1, 2),
        g::<8>(buf, src, stride, -1, 3),
        g::<8>(buf, src, stride, -1, 4),
        g::<8>(buf, src, stride, -1, 5),
        g::<8>(buf, src, stride, -1, 6),
        g::<8>(buf, src, stride, -1, 7),
    ];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    p(0, 0, (t[0] + t[2] + 2 * t[1] + 2 + l[0] + l[2] + 2 * l[1] + 2) >> 3);
    p(1, 0, (t[1] + t[3] + 2 * t[2] + 2 + l[1] + l[3] + 2 * l[2] + 2) >> 3);
    p(0, 1, (t[1] + t[3] + 2 * t[2] + 2 + l[1] + l[3] + 2 * l[2] + 2) >> 3);
    p(2, 0, (t[2] + t[4] + 2 * t[3] + 2 + l[2] + l[4] + 2 * l[3] + 2) >> 3);
    p(1, 1, (t[2] + t[4] + 2 * t[3] + 2 + l[2] + l[4] + 2 * l[3] + 2) >> 3);
    p(0, 2, (t[2] + t[4] + 2 * t[3] + 2 + l[2] + l[4] + 2 * l[3] + 2) >> 3);
    p(3, 0, (t[3] + t[5] + 2 * t[4] + 2 + l[3] + l[5] + 2 * l[4] + 2) >> 3);
    p(2, 1, (t[3] + t[5] + 2 * t[4] + 2 + l[3] + l[5] + 2 * l[4] + 2) >> 3);
    p(1, 2, (t[3] + t[5] + 2 * t[4] + 2 + l[3] + l[5] + 2 * l[4] + 2) >> 3);
    p(0, 3, (t[3] + t[5] + 2 * t[4] + 2 + l[3] + l[5] + 2 * l[4] + 2) >> 3);
    p(3, 1, (t[4] + t[6] + 2 * t[5] + 2 + l[4] + l[6] + 2 * l[5] + 2) >> 3);
    p(2, 2, (t[4] + t[6] + 2 * t[5] + 2 + l[4] + l[6] + 2 * l[5] + 2) >> 3);
    p(1, 3, (t[4] + t[6] + 2 * t[5] + 2 + l[4] + l[6] + 2 * l[5] + 2) >> 3);
    p(3, 2, (t[5] + t[7] + 2 * t[6] + 2 + l[5] + l[7] + 2 * l[6] + 2) >> 3);
    p(2, 3, (t[5] + t[7] + 2 * t[6] + 2 + l[5] + l[7] + 2 * l[6] + 2) >> 3);
    p(3, 3, (t[6] + t[7] + 1 + l[6] + l[7] + 1) >> 2);
}

/// `pred4x4_down_left_rv40_nodown_c`.
pub fn pred4x4_down_left_rv40_nodown(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let t = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
        trg::<8>(tr, 0),
        trg::<8>(tr, 1),
        trg::<8>(tr, 2),
        trg::<8>(tr, 3),
    ];
    let l = [
        g::<8>(buf, src, stride, -1, 0),
        g::<8>(buf, src, stride, -1, 1),
        g::<8>(buf, src, stride, -1, 2),
        g::<8>(buf, src, stride, -1, 3),
    ];
    let l3 = l[3];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    p(0, 0, (t[0] + t[2] + 2 * t[1] + 2 + l[0] + l[2] + 2 * l[1] + 2) >> 3);
    p(1, 0, (t[1] + t[3] + 2 * t[2] + 2 + l[1] + l3 + 2 * l[2] + 2) >> 3);
    p(0, 1, (t[1] + t[3] + 2 * t[2] + 2 + l[1] + l3 + 2 * l[2] + 2) >> 3);
    p(2, 0, (t[2] + t[4] + 2 * t[3] + 2 + l[2] + 3 * l3 + 2) >> 3);
    p(1, 1, (t[2] + t[4] + 2 * t[3] + 2 + l[2] + 3 * l3 + 2) >> 3);
    p(0, 2, (t[2] + t[4] + 2 * t[3] + 2 + l[2] + 3 * l3 + 2) >> 3);
    p(3, 0, (t[3] + t[5] + 2 * t[4] + 2 + l3 * 4 + 2) >> 3);
    p(2, 1, (t[3] + t[5] + 2 * t[4] + 2 + l3 * 4 + 2) >> 3);
    p(1, 2, (t[3] + t[5] + 2 * t[4] + 2 + l3 * 4 + 2) >> 3);
    p(0, 3, (t[3] + t[5] + 2 * t[4] + 2 + l3 * 4 + 2) >> 3);
    p(3, 1, (t[4] + t[6] + 2 * t[5] + 2 + l3 * 4 + 2) >> 3);
    p(2, 2, (t[4] + t[6] + 2 * t[5] + 2 + l3 * 4 + 2) >> 3);
    p(1, 3, (t[4] + t[6] + 2 * t[5] + 2 + l3 * 4 + 2) >> 3);
    p(3, 2, (t[5] + t[7] + 2 * t[6] + 2 + l3 * 4 + 2) >> 3);
    p(2, 3, (t[5] + t[7] + 2 * t[6] + 2 + l3 * 4 + 2) >> 3);
    p(3, 3, (t[6] + t[7] + 1 + 2 * l3 + 1) >> 2);
}

/// `pred4x4_vertical_left_rv40` (the C helper called by the two wrappers).
fn pred4x4_vertical_left_rv40(
    buf: &mut [u8],
    src: usize,
    tr: &[u8],
    stride: isize,
    _l0: i32,
    l1: i32,
    l2: i32,
    l3: i32,
    l4: i32,
) {
    let t = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
        trg::<8>(tr, 0),
        trg::<8>(tr, 1),
        trg::<8>(tr, 2),
        trg::<8>(tr, 3),
    ];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    p(0, 0, (2 * t[0] + 2 * t[1] + l1 + 2 * l2 + l3 + 4) >> 3);
    p(1, 0, avg2(t[1], t[2]));
    p(0, 2, avg2(t[1], t[2]));
    p(2, 0, avg2(t[2], t[3]));
    p(1, 2, avg2(t[2], t[3]));
    p(3, 0, avg2(t[3], t[4]));
    p(2, 2, avg2(t[3], t[4]));
    p(3, 2, avg2(t[4], t[5]));
    p(0, 1, (t[0] + 2 * t[1] + t[2] + l2 + 2 * l3 + l4 + 4) >> 3);
    p(1, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(0, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(2, 1, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(1, 3, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(3, 1, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(2, 3, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(3, 3, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
}

/// `pred4x4_vertical_left_rv40_c`.
pub fn pred4x4_vertical_left_rv40_c(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let l = [
        g::<8>(buf, src, stride, -1, 0),
        g::<8>(buf, src, stride, -1, 1),
        g::<8>(buf, src, stride, -1, 2),
        g::<8>(buf, src, stride, -1, 3),
    ];
    let l4 = g::<8>(buf, src, stride, -1, 4);
    pred4x4_vertical_left_rv40(buf, src, tr, stride, l[0], l[1], l[2], l[3], l4);
}

/// `pred4x4_vertical_left_rv40_nodown_c`.
pub fn pred4x4_vertical_left_rv40_nodown_c(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let l = [
        g::<8>(buf, src, stride, -1, 0),
        g::<8>(buf, src, stride, -1, 1),
        g::<8>(buf, src, stride, -1, 2),
        g::<8>(buf, src, stride, -1, 3),
    ];
    pred4x4_vertical_left_rv40(buf, src, tr, stride, l[0], l[1], l[2], l[3], l[3]);
}

/// `pred4x4_vertical_left_vp8_c`.
pub fn pred4x4_vertical_left_vp8(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let t = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
        trg::<8>(tr, 0),
        trg::<8>(tr, 1),
        trg::<8>(tr, 2),
        trg::<8>(tr, 3),
    ];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    p(0, 0, avg2(t[0], t[1]));
    p(1, 0, avg2(t[1], t[2]));
    p(0, 2, avg2(t[1], t[2]));
    p(2, 0, avg2(t[2], t[3]));
    p(1, 2, avg2(t[2], t[3]));
    p(3, 0, avg2(t[3], t[4]));
    p(2, 2, avg2(t[3], t[4]));
    p(3, 2, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
    p(0, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
    p(1, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(0, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
    p(2, 1, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(1, 3, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
    p(3, 1, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(2, 3, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
    p(3, 3, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
}

/// `pred4x4_horizontal_up_rv40_c`.
pub fn pred4x4_horizontal_up_rv40(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let l = [
        g::<8>(buf, src, stride, -1, 0),
        g::<8>(buf, src, stride, -1, 1),
        g::<8>(buf, src, stride, -1, 2),
        g::<8>(buf, src, stride, -1, 3),
        g::<8>(buf, src, stride, -1, 4),
        g::<8>(buf, src, stride, -1, 5),
        g::<8>(buf, src, stride, -1, 6),
    ];
    let t = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
        trg::<8>(tr, 0),
        trg::<8>(tr, 1),
        trg::<8>(tr, 2),
        trg::<8>(tr, 3),
    ];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    p(0, 0, (t[1] + 2 * t[2] + t[3] + 2 * l[0] + 2 * l[1] + 4) >> 3);
    p(1, 0, (t[2] + 2 * t[3] + t[4] + l[0] + 2 * l[1] + l[2] + 4) >> 3);
    p(2, 0, (t[3] + 2 * t[4] + t[5] + 2 * l[1] + 2 * l[2] + 4) >> 3);
    p(0, 1, (t[3] + 2 * t[4] + t[5] + 2 * l[1] + 2 * l[2] + 4) >> 3);
    p(3, 0, (t[4] + 2 * t[5] + t[6] + l[1] + 2 * l[2] + l[3] + 4) >> 3);
    p(1, 1, (t[4] + 2 * t[5] + t[6] + l[1] + 2 * l[2] + l[3] + 4) >> 3);
    p(2, 1, (t[5] + 2 * t[6] + t[7] + 2 * l[2] + 2 * l[3] + 4) >> 3);
    p(0, 2, (t[5] + 2 * t[6] + t[7] + 2 * l[2] + 2 * l[3] + 4) >> 3);
    p(3, 1, (t[6] + 3 * t[7] + l[2] + 3 * l[3] + 4) >> 3);
    p(1, 2, (t[6] + 3 * t[7] + l[2] + 3 * l[3] + 4) >> 3);
    p(3, 2, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(1, 3, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
    p(0, 3, (t[6] + t[7] + l[3] + l[4] + 2) >> 2);
    p(2, 2, (t[6] + t[7] + l[3] + l[4] + 2) >> 2);
    p(2, 3, avg2(l[4], l[5]));
    p(3, 3, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
}

/// `pred4x4_horizontal_up_rv40_nodown_c`.
pub fn pred4x4_horizontal_up_rv40_nodown(buf: &mut [u8], src: usize, tr: &[u8], stride: isize) {
    let l = [
        g::<8>(buf, src, stride, -1, 0),
        g::<8>(buf, src, stride, -1, 1),
        g::<8>(buf, src, stride, -1, 2),
        g::<8>(buf, src, stride, -1, 3),
    ];
    let l3 = l[3];
    let t = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
        trg::<8>(tr, 0),
        trg::<8>(tr, 1),
        trg::<8>(tr, 2),
        trg::<8>(tr, 3),
    ];
    let mut p = |x: isize, y: isize, w: i32| st::<8>(buf, src, stride, x, y, w);
    p(0, 0, (t[1] + 2 * t[2] + t[3] + 2 * l[0] + 2 * l[1] + 4) >> 3);
    p(1, 0, (t[2] + 2 * t[3] + t[4] + l[0] + 2 * l[1] + l[2] + 4) >> 3);
    p(2, 0, (t[3] + 2 * t[4] + t[5] + 2 * l[1] + 2 * l[2] + 4) >> 3);
    p(0, 1, (t[3] + 2 * t[4] + t[5] + 2 * l[1] + 2 * l[2] + 4) >> 3);
    p(3, 0, (t[4] + 2 * t[5] + t[6] + l[1] + 2 * l[2] + l[3] + 4) >> 3);
    p(1, 1, (t[4] + 2 * t[5] + t[6] + l[1] + 2 * l[2] + l[3] + 4) >> 3);
    p(2, 1, (t[5] + 2 * t[6] + t[7] + 2 * l[2] + 2 * l[3] + 4) >> 3);
    p(0, 2, (t[5] + 2 * t[6] + t[7] + 2 * l[2] + 2 * l[3] + 4) >> 3);
    p(3, 1, (t[6] + 3 * t[7] + l[2] + 3 * l[3] + 4) >> 3);
    p(1, 2, (t[6] + 3 * t[7] + l[2] + 3 * l[3] + 4) >> 3);
    p(3, 2, l3);
    p(1, 3, l3);
    p(0, 3, (t[6] + t[7] + 2 * l3 + 2) >> 2);
    p(2, 2, (t[6] + t[7] + 2 * l3 + 2) >> 2);
    p(2, 3, l3);
    p(3, 3, l3);
}

/// `pred4x4_tm_vp8_c` (`ff_crop_tab` true-motion).
pub fn pred4x4_tm_vp8(buf: &mut [u8], src: usize, _tr: &[u8], stride: isize) {
    let lt = g::<8>(buf, src, stride, -1, -1);
    let top = [
        g::<8>(buf, src, stride, 0, -1),
        g::<8>(buf, src, stride, 1, -1),
        g::<8>(buf, src, stride, 2, -1),
        g::<8>(buf, src, stride, 3, -1),
    ];
    for y in 0..4 {
        let d = g::<8>(buf, src, stride, -1, y as isize) - lt;
        for x in 0..4 {
            st::<8>(
                buf,
                src,
                stride,
                x as isize,
                y as isize,
                (top[x] + d).clamp(0, 255),
            );
        }
    }
}

/// `pred16x16_plane_svq3_c`.
pub fn pred16x16_plane_svq3(buf: &mut [u8], src: usize, stride: isize) {
    pred16x16_plane_compat::<8>(buf, src, stride, true, false);
}

/// `pred16x16_plane_rv40_c`.
pub fn pred16x16_plane_rv40(buf: &mut [u8], src: usize, stride: isize) {
    pred16x16_plane_compat::<8>(buf, src, stride, false, true);
}

/// `pred16x16_tm_vp8_c`.
pub fn pred16x16_tm_vp8(buf: &mut [u8], src: usize, stride: isize) {
    let lt = g::<8>(buf, src, stride, -1, -1);
    let mut top = [0i32; 16];
    for x in 0..16 {
        top[x] = g::<8>(buf, src, stride, x as isize, -1);
    }
    for y in 0..16 {
        let d = g::<8>(buf, src, stride, -1, y as isize) - lt;
        for x in 0..16 {
            st::<8>(
                buf,
                src,
                stride,
                x as isize,
                y as isize,
                (top[x] + d).clamp(0, 255),
            );
        }
    }
}

/// `pred8x8_left_dc_rv40_c`.
pub fn pred8x8_left_dc_rv40(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0;
    for i in 0..8 {
        dc0 += g::<8>(buf, src, stride, -1, i as isize);
    }
    fill::<8>(buf, src, stride, 8, 8, (dc0 + 4) >> 3);
}

/// `pred8x8_top_dc_rv40_c`.
pub fn pred8x8_top_dc_rv40(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0;
    for i in 0..8 {
        dc0 += g::<8>(buf, src, stride, i as isize, -1);
    }
    fill::<8>(buf, src, stride, 8, 8, (dc0 + 4) >> 3);
}

/// `pred8x8_dc_rv40_c`.
pub fn pred8x8_dc_rv40(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0;
    for i in 0..4 {
        dc0 += g::<8>(buf, src, stride, -1, i as isize) + g::<8>(buf, src, stride, i as isize, -1);
        dc0 += g::<8>(buf, src, stride, (i + 4) as isize, -1);
        dc0 += g::<8>(buf, src, stride, -1, (i + 4) as isize);
    }
    fill::<8>(buf, src, stride, 8, 8, (dc0 + 8) >> 4);
}

/// `pred8x8_tm_vp8_c`.
pub fn pred8x8_tm_vp8(buf: &mut [u8], src: usize, stride: isize) {
    let lt = g::<8>(buf, src, stride, -1, -1);
    let mut top = [0i32; 8];
    for x in 0..8 {
        top[x] = g::<8>(buf, src, stride, x as isize, -1);
    }
    for y in 0..8 {
        let d = g::<8>(buf, src, stride, -1, y as isize) - lt;
        for x in 0..8 {
            st::<8>(
                buf,
                src,
                stride,
                x as isize,
                y as isize,
                (top[x] + d).clamp(0, 255),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// ff_h264_pred_init (libavcodec/h264pred.c)
// ---------------------------------------------------------------------------

/// `H264_PRED(depth)` + the codec-specific overrides.
fn init_impl<T: DctCoef, const BD: u32>(
    codec_id: i32,
    chroma_format_idc: i32,
) -> H264PredContext<T> {
    let mut h = H264PredContext::<T>::default();

    h.pred4x4[VERT_PRED] = Some(pred4x4_vertical::<BD>);
    h.pred4x4[HOR_PRED] = Some(pred4x4_horizontal::<BD>);
    h.pred4x4[DC_PRED] = Some(pred4x4_dc::<BD>);
    h.pred4x4[DIAG_DOWN_LEFT_PRED] = Some(pred4x4_down_left::<BD>);
    h.pred4x4[DIAG_DOWN_RIGHT_PRED] = Some(pred4x4_down_right::<BD>);
    h.pred4x4[VERT_RIGHT_PRED] = Some(pred4x4_vertical_right::<BD>);
    h.pred4x4[HOR_DOWN_PRED] = Some(pred4x4_horizontal_down::<BD>);
    h.pred4x4[VERT_LEFT_PRED] = Some(pred4x4_vertical_left::<BD>);
    h.pred4x4[HOR_UP_PRED] = Some(pred4x4_horizontal_up::<BD>);
    h.pred4x4[LEFT_DC_PRED] = Some(pred4x4_left_dc::<BD>);
    h.pred4x4[TOP_DC_PRED] = Some(pred4x4_top_dc::<BD>);
    if BD > 8 || codec_id != AV_CODEC_ID_VP8 {
        h.pred4x4[DC_128_PRED] = Some(pred4x4_128_dc::<BD>);
    }

    h.pred8x8l[VERT_PRED] = Some(pred8x8l_vertical::<BD>);
    h.pred8x8l[HOR_PRED] = Some(pred8x8l_horizontal::<BD>);
    h.pred8x8l[DC_PRED] = Some(pred8x8l_dc::<BD>);
    h.pred8x8l[DIAG_DOWN_LEFT_PRED] = Some(pred8x8l_down_left::<BD>);
    h.pred8x8l[DIAG_DOWN_RIGHT_PRED] = Some(pred8x8l_down_right::<BD>);
    h.pred8x8l[VERT_RIGHT_PRED] = Some(pred8x8l_vertical_right::<BD>);
    h.pred8x8l[HOR_DOWN_PRED] = Some(pred8x8l_horizontal_down::<BD>);
    h.pred8x8l[VERT_LEFT_PRED] = Some(pred8x8l_vertical_left::<BD>);
    h.pred8x8l[HOR_UP_PRED] = Some(pred8x8l_horizontal_up::<BD>);
    h.pred8x8l[LEFT_DC_PRED] = Some(pred8x8l_left_dc::<BD>);
    h.pred8x8l[TOP_DC_PRED] = Some(pred8x8l_top_dc::<BD>);
    h.pred8x8l[DC_128_PRED] = Some(pred8x8l_128_dc::<BD>);

    if chroma_format_idc <= 1 {
        h.pred8x8[VERT_PRED8x8] = Some(pred8x8_vertical::<BD>);
        h.pred8x8[HOR_PRED8x8] = Some(pred8x8_horizontal::<BD>);
        h.pred8x8[PLANE_PRED8x8] = Some(pred8x8_plane::<BD>);
    } else {
        h.pred8x8[VERT_PRED8x8] = Some(pred8x16_vertical::<BD>);
        h.pred8x8[HOR_PRED8x8] = Some(pred8x16_horizontal::<BD>);
        h.pred8x8[PLANE_PRED8x8] = Some(pred8x16_plane::<BD>);
    }
    if BD > 8
        || (codec_id != AV_CODEC_ID_RV40
            && codec_id != AV_CODEC_ID_VP7
            && codec_id != AV_CODEC_ID_VP8)
    {
        if chroma_format_idc <= 1 {
            h.pred8x8[DC_PRED8x8] = Some(pred8x8_dc::<BD>);
            h.pred8x8[LEFT_DC_PRED8x8] = Some(pred8x8_left_dc::<BD>);
            h.pred8x8[TOP_DC_PRED8x8] = Some(pred8x8_top_dc::<BD>);
            h.pred8x8[ALZHEIMER_DC_L0T_PRED8x8] = Some(pred8x8_mad_cow_dc_l0t::<BD>);
            h.pred8x8[ALZHEIMER_DC_0LT_PRED8x8] = Some(pred8x8_mad_cow_dc_0lt::<BD>);
            h.pred8x8[ALZHEIMER_DC_L00_PRED8x8] = Some(pred8x8_mad_cow_dc_l00::<BD>);
            h.pred8x8[ALZHEIMER_DC_0L0_PRED8x8] = Some(pred8x8_mad_cow_dc_0l0::<BD>);
        } else {
            h.pred8x8[DC_PRED8x8] = Some(pred8x16_dc::<BD>);
            h.pred8x8[LEFT_DC_PRED8x8] = Some(pred8x16_left_dc::<BD>);
            h.pred8x8[TOP_DC_PRED8x8] = Some(pred8x16_top_dc::<BD>);
            h.pred8x8[ALZHEIMER_DC_L0T_PRED8x8] = Some(pred8x16_mad_cow_dc_l0t::<BD>);
            h.pred8x8[ALZHEIMER_DC_0LT_PRED8x8] = Some(pred8x16_mad_cow_dc_0lt::<BD>);
            h.pred8x8[ALZHEIMER_DC_L00_PRED8x8] = Some(pred8x16_mad_cow_dc_l00::<BD>);
            h.pred8x8[ALZHEIMER_DC_0L0_PRED8x8] = Some(pred8x16_mad_cow_dc_0l0::<BD>);
        }
    } else {
        h.pred8x8[DC_PRED8x8] = Some(pred8x8_dc_rv40);
        h.pred8x8[LEFT_DC_PRED8x8] = Some(pred8x8_left_dc_rv40);
        h.pred8x8[TOP_DC_PRED8x8] = Some(pred8x8_top_dc_rv40);
    }
    if chroma_format_idc <= 1 {
        h.pred8x8[DC_128_PRED8x8] = Some(pred8x8_128_dc::<BD>);
    } else {
        h.pred8x8[DC_128_PRED8x8] = Some(pred8x16_128_dc::<BD>);
    }

    h.pred16x16[DC_PRED8x8] = Some(pred16x16_dc::<BD>);
    h.pred16x16[VERT_PRED8x8] = Some(pred16x16_vertical::<BD>);
    h.pred16x16[HOR_PRED8x8] = Some(pred16x16_horizontal::<BD>);
    h.pred16x16[PLANE_PRED8x8] = Some(pred16x16_plane::<BD>);
    h.pred16x16[LEFT_DC_PRED8x8] = Some(pred16x16_left_dc::<BD>);
    h.pred16x16[TOP_DC_PRED8x8] = Some(pred16x16_top_dc::<BD>);
    h.pred16x16[DC_128_PRED8x8] = Some(pred16x16_128_dc::<BD>);

    // special lossless h/v prediction for H.264
    h.pred4x4_add[VERT_PRED] = Some(pred4x4_vertical_add::<T, BD>);
    h.pred4x4_add[HOR_PRED] = Some(pred4x4_horizontal_add::<T, BD>);
    h.pred8x8l_add[VERT_PRED] = Some(pred8x8l_vertical_add::<T, BD>);
    h.pred8x8l_add[HOR_PRED] = Some(pred8x8l_horizontal_add::<T, BD>);
    h.pred8x8l_filter_add[VERT_PRED] = Some(pred8x8l_vertical_filter_add::<T, BD>);
    h.pred8x8l_filter_add[HOR_PRED] = Some(pred8x8l_horizontal_filter_add::<T, BD>);
    if chroma_format_idc <= 1 {
        h.pred8x8_add[VERT_PRED8x8] = Some(pred8x8_vertical_add::<T, BD>);
        h.pred8x8_add[HOR_PRED8x8] = Some(pred8x8_horizontal_add::<T, BD>);
    } else {
        h.pred8x8_add[VERT_PRED8x8] = Some(pred8x16_vertical_add::<T, BD>);
        h.pred8x8_add[HOR_PRED8x8] = Some(pred8x16_horizontal_add::<T, BD>);
    }
    h.pred16x16_add[VERT_PRED8x8] = Some(pred16x16_vertical_add::<T, BD>);
    h.pred16x16_add[HOR_PRED8x8] = Some(pred16x16_horizontal_add::<T, BD>);

    // The C applies these only in the `default: av_assert0(bit_depth<=8)` arm.
    if BD == 8 {
        match codec_id {
            AV_CODEC_ID_SVQ3 => {
                h.pred4x4[DIAG_DOWN_LEFT_PRED] = Some(pred4x4_down_left_svq3);
                h.pred16x16[PLANE_PRED8x8] = Some(pred16x16_plane_svq3);
            }
            AV_CODEC_ID_RV40 => {
                h.pred4x4[DIAG_DOWN_LEFT_PRED] = Some(pred4x4_down_left_rv40);
                h.pred4x4[VERT_LEFT_PRED] = Some(pred4x4_vertical_left_rv40_c);
                h.pred4x4[HOR_UP_PRED] = Some(pred4x4_horizontal_up_rv40);
                h.pred4x4[DIAG_DOWN_LEFT_PRED_RV40_NODOWN] = Some(pred4x4_down_left_rv40_nodown);
                h.pred4x4[HOR_UP_PRED_RV40_NODOWN] = Some(pred4x4_horizontal_up_rv40_nodown);
                h.pred4x4[VERT_LEFT_PRED_RV40_NODOWN] = Some(pred4x4_vertical_left_rv40_nodown_c);
                h.pred16x16[PLANE_PRED8x8] = Some(pred16x16_plane_rv40);
            }
            AV_CODEC_ID_VP7 | AV_CODEC_ID_VP8 => {
                h.pred4x4[VERT_PRED] = Some(pred4x4_vertical_vp8);
                h.pred4x4[HOR_PRED] = Some(pred4x4_horizontal_vp8);
                h.pred4x4[VERT_LEFT_PRED] = Some(pred4x4_vertical_left_vp8);
                h.pred4x4[TM_VP8_PRED] = Some(pred4x4_tm_vp8);
                h.pred4x4[VERT_VP8_PRED] = Some(pred4x4_vertical::<8>);
                h.pred4x4[DC_127_PRED] = Some(pred4x4_127_dc);
                h.pred4x4[DC_129_PRED] = Some(pred4x4_129_dc);
                h.pred4x4[HOR_VP8_PRED] = Some(pred4x4_horizontal::<8>);
                h.pred8x8[PLANE_PRED8x8] = Some(pred8x8_tm_vp8);
                h.pred8x8[DC_127_PRED8x8] = Some(pred8x8_127_dc);
                h.pred8x8[DC_129_PRED8x8] = Some(pred8x8_129_dc);
                h.pred16x16[PLANE_PRED8x8] = Some(pred16x16_tm_vp8);
                h.pred16x16[DC_127_PRED8x8] = Some(pred16x16_127_dc);
                h.pred16x16[DC_129_PRED8x8] = Some(pred16x16_129_dc);
            }
            _ => {}
        }
    }

    h
}

/// `ff_h264_pred_init` with a compile-time `BIT_DEPTH` (`dctcoef` is `T`).
///
/// The C `switch (bit_depth)` maps to the `BD` const generic; `BD` must be 8,
/// 9, 10, 12 or 14.
pub fn ff_h264_pred_init<T: DctCoef, const BD: u32>(
    codec_id: i32,
    chroma_format_idc: i32,
) -> H264PredContext<T> {
    init_impl::<T, BD>(codec_id, chroma_format_idc)
}

/// `ff_h264_pred_init` for `BIT_DEPTH == 8` (`dctcoef = i16`).
pub fn ff_h264_pred_init_8(codec_id: i32, chroma_format_idc: i32) -> H264PredContext<i16> {
    init_impl::<i16, 8>(codec_id, chroma_format_idc)
}

/// `ff_h264_pred_init` for `BIT_DEPTH > 8` (`dctcoef = i32`), dispatching on a
/// runtime `bit_depth`.
///
/// Panics unless `bit_depth` is 9, 10, 12 or 14 (the C `switch (bit_depth)`
/// has no default for those).
pub fn ff_h264_pred_init_16(
    bit_depth: u32,
    codec_id: i32,
    chroma_format_idc: i32,
) -> H264PredContext<i32> {
    match bit_depth {
        9 => init_impl::<i32, 9>(codec_id, chroma_format_idc),
        10 => init_impl::<i32, 10>(codec_id, chroma_format_idc),
        12 => init_impl::<i32, 12>(codec_id, chroma_format_idc),
        14 => init_impl::<i32, 14>(codec_id, chroma_format_idc),
        _ => panic!("ff_h264_pred_init_16: unsupported bit_depth {bit_depth}"),
    }
}

// ---------------------------------------------------------------------------
// Unit tests (the full compiled-C oracle lives in
// `tests/oracle_video_h264pred.rs`).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_RV40, AV_CODEC_ID_VP8};

    const W: usize = 32;
    const SRC: usize = 512;

    fn set(raw: &mut [u8], v: u16, x: i32, y: i32) {
        let i = SRC as i32 + x + y * W as i32;
        raw[i as usize] = v as u8;
    }
    fn get(raw: &[u8], x: i32, y: i32) -> u8 {
        raw[(SRC as i32 + x + y * W as i32) as usize]
    }

    #[test]
    fn kat_pred4x4_dc_8() {
        let mut raw = vec![0u8; 4096];
        for (i, x) in (0..4).enumerate() {
            set(&mut raw, [10, 20, 30, 40][i], x as i32, -1);
            set(&mut raw, [1, 2, 3, 4][i], -1, x as i32);
        }
        pred4x4_dc::<8>(&mut raw, SRC, &[], W as isize);
        // (10+20+30+40 + 1+2+3+4 + 4) >> 3 = 14
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(get(&raw, x, y), 14, "at ({x},{y})");
            }
        }
    }

    #[test]
    fn kat_pred16x16_128_dc_14() {
        let mut raw = vec![0u8; 4096];
        pred16x16_128_dc::<14>(&mut raw, SRC, (W * 2) as isize);
        for y in 0..16 {
            for x in 0..16 {
                let i = (SRC as i32 + x * 2 + y * W as i32 * 2) as usize;
                assert_eq!(u16::from_ne_bytes([raw[i], raw[i + 1]]), 1 << 13);
            }
        }
    }

    #[test]
    fn init_dispatch_counts() {
        let h = ff_h264_pred_init_8(AV_CODEC_ID_H264, 1);
        assert_eq!(h.pred4x4.iter().filter(|x| x.is_some()).count(), 12);
        assert_eq!(h.pred8x8l.iter().filter(|x| x.is_some()).count(), 12);
        assert_eq!(h.pred8x8.iter().filter(|x| x.is_some()).count(), 11);
        assert_eq!(h.pred16x16.iter().filter(|x| x.is_some()).count(), 7);
        assert!(h.pred4x4[DC_128_PRED].is_some());
        assert!(h.pred4x4[DC_127_PRED].is_none());

        let v = ff_h264_pred_init_8(AV_CODEC_ID_VP8, 1);
        assert_eq!(v.pred4x4.iter().filter(|x| x.is_some()).count(), 14);
        assert!(v.pred4x4[DC_128_PRED].is_none());
        assert!(v.pred4x4[DC_127_PRED].is_some());
        assert!(v.pred4x4[TM_VP8_PRED].is_some());

        let r = ff_h264_pred_init_8(AV_CODEC_ID_RV40, 1);
        assert_eq!(r.pred4x4.iter().filter(|x| x.is_some()).count(), 15);
        assert!(r.pred4x4[DIAG_DOWN_LEFT_PRED_RV40_NODOWN].is_some());

        let h10 = ff_h264_pred_init_16(10, AV_CODEC_ID_H264, 1);
        assert_eq!(h10.pred4x4.iter().filter(|x| x.is_some()).count(), 12);
        assert!(h10.pred8x8[ALZHEIMER_DC_L0T_PRED8x8].is_some());
    }
}
