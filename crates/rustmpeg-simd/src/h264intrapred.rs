//! H.264 / AVC / MPEG-4 / SVQ3 / RV40 / VP8 intra prediction kernels.
//!
//! Port of `libavcodec/x86/h264_intrapred.asm` (FFmpeg `release/9.1`, where the
//! 8-bit file is named `h264_intrapred.asm`) and the C reference
//! `libavcodec/h264pred.c` + `libavcodec/h264pred_template.c` (`BIT_DEPTH 8`)
//! into `std::arch` SSE2/AVX2 intrinsics with scalar fallbacks and runtime
//! dispatch.
//!
//! # Upstream surface
//!
//! The C reference fills an `H264PredContext` (`libavcodec/h264pred.h`) with
//! four function tables:
//!
//! ```text
//! pred4x4[15]   (uint8_t *src, const uint8_t *topright, ptrdiff_t stride)
//! pred8x8l[12]  (uint8_t *src, int has_topleft, int has_topright, ptrdiff_t stride)
//! pred8x8[11]   (uint8_t *src, ptrdiff_t stride)
//! pred16x16[9]  (uint8_t *src, ptrdiff_t stride)
//! ```
//!
//! plus the `*_add` residual-adding variants (`pred4x4_add[2]`,
//! `pred8x8l_add[2]`, `pred8x8l_filter_add[2]`, `pred8x8_add[3]`,
//! `pred16x16_add[3]`).  This module exposes every one of those functions as
//! a scalar C reference, an SSE2 (and, where upstream has one, an AVX2)
//! kernel, and a runtime-dispatched safe entry point.
//!
//! # Buffer contract
//!
//! The C API takes raw pointers; the Rust API takes the whole plane (`buf`)
//! plus the byte offset of `src` inside it (`src`).  `stride` is a signed
//! `isize` (negative strides supported, like `ptrdiff_t`).  `topright` is a
//! separate byte slice (the C `const uint8_t *topright`); the dispatch entry
//! points require `topright.len() >= 4` for the `pred4x4` kernels that read
//! it.  Every byte read or written must lie inside `buf` / `topright`; the
//! safe entry points validate this and panic otherwise.
//!
//! The `*_add` kernels take the residual block as a separate `&mut [i16]`
//! slice (the C `int16_t *block`, zeroed in place at the end) and, for the
//! 8x8/16x16 variants, the `block_offset` table (`&[i32]`).
//!
//! # Bit-exactness notes (traps)
//!
//! * The C `>>` on signed ints is an arithmetic shift; Rust `>>` on `i32`
//!   matches.  C `/` truncates toward zero; the SVQ3 plane path uses `/ 4`
//!   and `/ 16` and is transcribed with Rust `/` (same semantics).
//! * `pred4x4_horizontal_up` and `pred4x4_horizontal_vp8` contain an
//!   upstream typo: `(l2 + 2*l3 + l3 + 2) >> 2` (the second `l3` should be
//!   `l4`).  It is reproduced bit-for-bit.
//! * The `*_filter_add` / `*_add` kernels accumulate in a `pixel` (`u8`)
//!   with wrapping truncation after *every* residual addition
//!   (`v += block[k]`), not a single wide sum.
//! * `pred8x8l_*` first low-pass filters the boundary pixels
//!   (`PREDICT_8x8_LOAD_TOP` / `_LEFT`, including the `has_topleft` /
//!   `has_topright` edge replication) and *then* applies the directional
//!   filter to the filtered values (double filtering).
//! * `pred8x8l_horizontal_up`'s tail is `(l6 + 3*l7 + 2) >> 2` then `l7`
//!   splat; `pred8x8l_vertical_left`'s tail is `(t10 + 2*t11 + t12 + 2)>>2`.
//! * `tm_vp8` is `clip(top[x] + left - lt, 0, 255)` (the C `ff_crop_tab`
//!   indirection); the asm saturates with `packuswb`.
//! * The asm over-reads a few bytes past the C reference's reads (e.g.
//!   `movq` of the top row).  The Rust kernels never over-read: they load
//!   exactly the bytes the C reference reads (gathered into contiguous stack
//!   scratch when the source layout is strided), so results are identical
//!   and memory-safe.
//!
//! # Documented limits
//!
//! * `stride == 0` aliases every row onto the same bytes.  The scalar
//!   reference reproduces the C sequential read-modify-write order; the
//!   vector kernels (like the upstream asm) cannot, so the dispatch entry
//!   points fall back to scalar for `stride == 0`.
//! * Kernels without upstream x86 asm are scalar-dispatched: the VP8
//!   `127_dc` / `129_dc` constants, the RV40 / SVQ3 / VP8 special modes, the
//!   `8x16` chroma variants, the `mad_cow` chains, all `*_add` variants, and
//!   the C-only `left_dc` / `top_dc` / `128_dc` splats.  (`pred8x8_top_dc`
//!   and `pred8x8l_top_dc` do have upstream SSE2 asm and are ported.)
//! * No alignment requirements: all loads/stores are unaligned.
//!
//! # Translation notes
//!
//! The SSE2 kernels are clean re-derivations of the upstream asm arithmetic
//! (the `PRED4x4_LOWPASS` macro is reproduced exactly as
//! `pavgb(b, pavgb(a,c) - ((a^c)&1))`, which equals `(a + 2*b + c + 2) >> 2`
//! for every byte triple).  Where the upstream asm gathers strided boundary
//! pixels into vectors with `punpck*`/`pshufd`, this port copies the boundary
//! into contiguous stack scratch first and then runs the same SIMD arithmetic
//! on it; the lane results are identical.  The AVX2 kernels (`pred16x16_horizontal`,
//! `pred8x8_horizontal`, `pred16x16_tm_vp8`) follow the upstream `INIT_YMM`
//! bodies (`vpbroadcastb` + `pmovzxbw` + `vpackuswb` + `vpermq`).  Upstream
//! also ships SSSE3 variants (result-identical to the SSE2 paths, using
//! `pshufb`/`palignr` only for speed); this port dispatches SSE2 and AVX2,
//! which produce identical results.

use crate::dispatch::{has_avx2, has_sse2};

/// Integer types accepted by [`off`] (loop counters are `usize`, pixel
/// offsets are negative literals).
trait IX: Copy {
    fn ix(self) -> i64;
}
impl IX for usize {
    fn ix(self) -> i64 {
        self as i64
    }
}
impl IX for isize {
    fn ix(self) -> i64 {
        self as i64
    }
}
impl IX for i64 {
    fn ix(self) -> i64 {
        self
    }
}
impl IX for i32 {
    fn ix(self) -> i64 {
        self as i64
    }
}
impl IX for u32 {
    fn ix(self) -> i64 {
        self as i64
    }
}

/// Byte offset of pixel `(x, y)` relative to `src` (C `src + x + y*stride`).
#[inline]
#[must_use]
fn off(src: usize, stride: isize, x: impl IX, y: impl IX) -> usize {
    (src as i64 + x.ix() + y.ix() * stride as i64) as usize
}

/// Fill a `w` x `h` block starting at `src` with `v`.
#[inline]
fn fill_block(buf: &mut [u8], src: usize, stride: isize, w: usize, h: usize, v: u8) {
    for y in 0..h {
        let row = off(src, stride, 0, y as i64);
        for x in 0..w {
            buf[row + x] = v;
        }
    }
}

/// `clip(v, 0, 255)` (the C `CLIP` macro / `ff_crop_tab` result).
#[inline]
#[must_use]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `(a + 2*b + c + 2) >> 2` (the H.264 3-tap low-pass).
#[inline]
#[must_use]
fn lp3(a: i32, b: i32, c: i32) -> i32 {
    (a + 2 * b + c + 2) >> 2
}

/// `(a + b + 1) >> 1` (the H.264 2-tap average).
#[inline]
#[must_use]
fn avg2(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

// ---------------------------------------------------------------------------
// pred4x4 scalar reference (libavcodec/h264pred_template.c, BIT_DEPTH 8)
// ---------------------------------------------------------------------------

/// Scalar `pred4x4_vertical`.
pub fn pred4x4_vertical_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let t = [
        buf[off(src, stride, 0, -1)],
        buf[off(src, stride, 1, -1)],
        buf[off(src, stride, 2, -1)],
        buf[off(src, stride, 3, -1)],
    ];
    for y in 0..4 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = t[x];
        }
    }
}

/// Scalar `pred4x4_horizontal`.
pub fn pred4x4_horizontal_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    for y in 0..4 {
        let v = buf[off(src, stride, -1, y)];
        for x in 0..4 {
            buf[off(src, stride, x, y)] = v;
        }
    }
}

/// Scalar `pred4x4_dc`.
pub fn pred4x4_dc_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let mut dc = 4;
    for i in 0..4 {
        dc += buf[off(src, stride, i, -1)] as i32;
        dc += buf[off(src, stride, -1, i)] as i32;
    }
    fill_block(buf, src, stride, 4, 4, (dc >> 3) as u8);
}

/// Scalar `pred4x4_left_dc`.
pub fn pred4x4_left_dc_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let mut dc = 2;
    for i in 0..4 {
        dc += buf[off(src, stride, -1, i)] as i32;
    }
    fill_block(buf, src, stride, 4, 4, (dc >> 2) as u8);
}

/// Scalar `pred4x4_top_dc`.
pub fn pred4x4_top_dc_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let mut dc = 2;
    for i in 0..4 {
        dc += buf[off(src, stride, i, -1)] as i32;
    }
    fill_block(buf, src, stride, 4, 4, (dc >> 2) as u8);
}

/// Scalar `pred4x4_128_dc`.
pub fn pred4x4_128_dc_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    fill_block(buf, src, stride, 4, 4, 128);
}

/// Scalar `pred4x4_127_dc` (VP8).
pub fn pred4x4_127_dc_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    fill_block(buf, src, stride, 4, 4, 127);
}

/// Scalar `pred4x4_129_dc` (VP8).
pub fn pred4x4_129_dc_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    fill_block(buf, src, stride, 4, 4, 129);
}

/// Scalar `pred4x4_down_right`.
pub fn pred4x4_down_right_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let lt = buf[off(src, stride, -1, -1)] as i32;
    let t = [
        buf[off(src, stride, 0, -1)] as i32,
        buf[off(src, stride, 1, -1)] as i32,
        buf[off(src, stride, 2, -1)] as i32,
        buf[off(src, stride, 3, -1)] as i32,
    ];
    let l = [
        buf[off(src, stride, -1, 0)] as i32,
        buf[off(src, stride, -1, 1)] as i32,
        buf[off(src, stride, -1, 2)] as i32,
        buf[off(src, stride, -1, 3)] as i32,
    ];
    buf[off(src, stride, 0, 3)] = lp3(l[3], l[2], l[1]) as u8;
    buf[off(src, stride, 0, 2)] = lp3(l[2], l[1], l[0]) as u8;
    buf[off(src, stride, 1, 3)] = lp3(l[2], l[1], l[0]) as u8;
    buf[off(src, stride, 0, 1)] = lp3(l[1], l[0], lt) as u8;
    buf[off(src, stride, 1, 2)] = lp3(l[1], l[0], lt) as u8;
    buf[off(src, stride, 2, 3)] = lp3(l[1], l[0], lt) as u8;
    buf[off(src, stride, 0, 0)] = lp3(l[0], lt, t[0]) as u8;
    buf[off(src, stride, 1, 1)] = lp3(l[0], lt, t[0]) as u8;
    buf[off(src, stride, 2, 2)] = lp3(l[0], lt, t[0]) as u8;
    buf[off(src, stride, 3, 3)] = lp3(l[0], lt, t[0]) as u8;
    buf[off(src, stride, 1, 0)] = lp3(lt, t[0], t[1]) as u8;
    buf[off(src, stride, 2, 1)] = lp3(lt, t[0], t[1]) as u8;
    buf[off(src, stride, 3, 2)] = lp3(lt, t[0], t[1]) as u8;
    buf[off(src, stride, 2, 0)] = lp3(t[0], t[1], t[2]) as u8;
    buf[off(src, stride, 3, 1)] = lp3(t[0], t[1], t[2]) as u8;
    buf[off(src, stride, 3, 0)] = lp3(t[1], t[2], t[3]) as u8;
}

/// Scalar `pred4x4_down_left`.
pub fn pred4x4_down_left_scalar(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let mut t = [0i32; 8];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
        t[i + 4] = topright[i] as i32;
    }
    buf[off(src, stride, 0, 0)] = lp3(t[0], t[1], t[2]) as u8;
    buf[off(src, stride, 1, 0)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 0, 1)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 2, 0)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 1, 1)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 0, 2)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 3, 0)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 2, 1)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 1, 2)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 0, 3)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 3, 1)] = lp3(t[4], t[5], t[6]) as u8;
    buf[off(src, stride, 2, 2)] = lp3(t[4], t[5], t[6]) as u8;
    buf[off(src, stride, 1, 3)] = lp3(t[4], t[5], t[6]) as u8;
    buf[off(src, stride, 3, 2)] = lp3(t[5], t[6], t[7]) as u8;
    buf[off(src, stride, 2, 3)] = lp3(t[5], t[6], t[7]) as u8;
    buf[off(src, stride, 3, 3)] = ((t[6] + 3 * t[7] + 2) >> 2) as u8;
}

/// Scalar `pred4x4_vertical_right`.
pub fn pred4x4_vertical_right_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let lt = buf[off(src, stride, -1, -1)] as i32;
    let t = [
        buf[off(src, stride, 0, -1)] as i32,
        buf[off(src, stride, 1, -1)] as i32,
        buf[off(src, stride, 2, -1)] as i32,
        buf[off(src, stride, 3, -1)] as i32,
    ];
    let l = [
        buf[off(src, stride, -1, 0)] as i32,
        buf[off(src, stride, -1, 1)] as i32,
        buf[off(src, stride, -1, 2)] as i32,
        buf[off(src, stride, -1, 3)] as i32,
    ];
    buf[off(src, stride, 0, 0)] = avg2(lt, t[0]) as u8;
    buf[off(src, stride, 1, 2)] = avg2(lt, t[0]) as u8;
    buf[off(src, stride, 1, 0)] = avg2(t[0], t[1]) as u8;
    buf[off(src, stride, 2, 2)] = avg2(t[0], t[1]) as u8;
    buf[off(src, stride, 2, 0)] = avg2(t[1], t[2]) as u8;
    buf[off(src, stride, 3, 2)] = avg2(t[1], t[2]) as u8;
    buf[off(src, stride, 3, 0)] = avg2(t[2], t[3]) as u8;
    buf[off(src, stride, 0, 1)] = lp3(l[0], lt, t[0]) as u8;
    buf[off(src, stride, 1, 3)] = lp3(l[0], lt, t[0]) as u8;
    buf[off(src, stride, 1, 1)] = lp3(lt, t[0], t[1]) as u8;
    buf[off(src, stride, 2, 3)] = lp3(lt, t[0], t[1]) as u8;
    buf[off(src, stride, 2, 1)] = lp3(t[0], t[1], t[2]) as u8;
    buf[off(src, stride, 3, 3)] = lp3(t[0], t[1], t[2]) as u8;
    buf[off(src, stride, 3, 1)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 0, 2)] = lp3(lt, l[0], l[1]) as u8;
    buf[off(src, stride, 0, 3)] = lp3(l[0], l[1], l[2]) as u8;
}

/// Scalar `pred4x4_vertical_left`.
pub fn pred4x4_vertical_left_scalar(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let mut t = [0i32; 8];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
        t[i + 4] = topright[i] as i32;
    }
    buf[off(src, stride, 0, 0)] = avg2(t[0], t[1]) as u8;
    buf[off(src, stride, 1, 0)] = avg2(t[1], t[2]) as u8;
    buf[off(src, stride, 0, 2)] = avg2(t[1], t[2]) as u8;
    buf[off(src, stride, 2, 0)] = avg2(t[2], t[3]) as u8;
    buf[off(src, stride, 1, 2)] = avg2(t[2], t[3]) as u8;
    buf[off(src, stride, 3, 0)] = avg2(t[3], t[4]) as u8;
    buf[off(src, stride, 2, 2)] = avg2(t[3], t[4]) as u8;
    buf[off(src, stride, 3, 2)] = avg2(t[4], t[5]) as u8;
    buf[off(src, stride, 0, 1)] = lp3(t[0], t[1], t[2]) as u8;
    buf[off(src, stride, 1, 1)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 0, 3)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 2, 1)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 1, 3)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 3, 1)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 2, 3)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 3, 3)] = lp3(t[4], t[5], t[6]) as u8;
}

/// Scalar `pred4x4_horizontal_up`.
pub fn pred4x4_horizontal_up_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let l = [
        buf[off(src, stride, -1, 0)] as i32,
        buf[off(src, stride, -1, 1)] as i32,
        buf[off(src, stride, -1, 2)] as i32,
        buf[off(src, stride, -1, 3)] as i32,
    ];
    buf[off(src, stride, 0, 0)] = avg2(l[0], l[1]) as u8;
    buf[off(src, stride, 1, 0)] = lp3(l[0], l[1], l[2]) as u8;
    buf[off(src, stride, 2, 0)] = avg2(l[1], l[2]) as u8;
    buf[off(src, stride, 0, 1)] = avg2(l[1], l[2]) as u8;
    // Upstream typo: (l2 + 2*l3 + l3 + 2) >> 2, not l4.
    buf[off(src, stride, 3, 0)] = lp3(l[1], l[2], l[3]) as u8;
    buf[off(src, stride, 1, 1)] = lp3(l[1], l[2], l[3]) as u8;
    buf[off(src, stride, 2, 1)] = avg2(l[2], l[3]) as u8;
    buf[off(src, stride, 0, 2)] = avg2(l[2], l[3]) as u8;
    buf[off(src, stride, 3, 1)] = ((l[2] + 3 * l[3] + 2) >> 2) as u8;
    buf[off(src, stride, 1, 2)] = ((l[2] + 3 * l[3] + 2) >> 2) as u8;
    buf[off(src, stride, 1, 3)] = l[3] as u8;
    buf[off(src, stride, 0, 3)] = l[3] as u8;
    buf[off(src, stride, 2, 2)] = l[3] as u8;
    buf[off(src, stride, 2, 3)] = l[3] as u8;
    buf[off(src, stride, 3, 3)] = l[3] as u8;
    buf[off(src, stride, 3, 2)] = l[3] as u8;
}

/// Scalar `pred4x4_horizontal_down`.
pub fn pred4x4_horizontal_down_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let lt = buf[off(src, stride, -1, -1)] as i32;
    let t = [
        buf[off(src, stride, 0, -1)] as i32,
        buf[off(src, stride, 1, -1)] as i32,
        buf[off(src, stride, 2, -1)] as i32,
        buf[off(src, stride, 3, -1)] as i32,
    ];
    let l = [
        buf[off(src, stride, -1, 0)] as i32,
        buf[off(src, stride, -1, 1)] as i32,
        buf[off(src, stride, -1, 2)] as i32,
        buf[off(src, stride, -1, 3)] as i32,
    ];
    buf[off(src, stride, 0, 0)] = avg2(lt, l[0]) as u8;
    buf[off(src, stride, 2, 1)] = avg2(lt, l[0]) as u8;
    buf[off(src, stride, 1, 0)] = lp3(l[0], lt, t[0]) as u8;
    buf[off(src, stride, 3, 1)] = lp3(l[0], lt, t[0]) as u8;
    buf[off(src, stride, 2, 0)] = lp3(lt, t[0], t[1]) as u8;
    buf[off(src, stride, 3, 0)] = lp3(t[0], t[1], t[2]) as u8;
    buf[off(src, stride, 0, 1)] = avg2(l[0], l[1]) as u8;
    buf[off(src, stride, 2, 2)] = avg2(l[0], l[1]) as u8;
    buf[off(src, stride, 1, 1)] = lp3(lt, l[0], l[1]) as u8;
    buf[off(src, stride, 3, 2)] = lp3(lt, l[0], l[1]) as u8;
    buf[off(src, stride, 0, 2)] = avg2(l[1], l[2]) as u8;
    buf[off(src, stride, 2, 3)] = avg2(l[1], l[2]) as u8;
    buf[off(src, stride, 1, 2)] = lp3(l[0], l[1], l[2]) as u8;
    buf[off(src, stride, 3, 3)] = lp3(l[0], l[1], l[2]) as u8;
    buf[off(src, stride, 0, 3)] = avg2(l[2], l[3]) as u8;
    buf[off(src, stride, 1, 3)] = lp3(l[1], l[2], l[3]) as u8;
}

/// Scalar `pred4x4_tm_vp8` (VP8 true motion).
pub fn pred4x4_tm_vp8_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let lt = buf[off(src, stride, -1, -1)] as i32;
    for y in 0..4 {
        let l = buf[off(src, stride, -1, y)] as i32;
        for x in 0..4 {
            let t = buf[off(src, stride, x, -1)] as i32;
            buf[off(src, stride, x, y)] = clip_u8(l + t - lt);
        }
    }
}

/// Scalar `pred4x4_vertical_vp8`.
pub fn pred4x4_vertical_vp8_scalar(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let lt = buf[off(src, stride, -1, -1)] as i32;
    let mut t = [0i32; 5];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
    }
    t[4] = topright[0] as i32;
    let v = [
        lp3(lt, t[0], t[1]) as u8,
        lp3(t[0], t[1], t[2]) as u8,
        lp3(t[1], t[2], t[3]) as u8,
        lp3(t[2], t[3], t[4]) as u8,
    ];
    for y in 0..4 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = v[x];
        }
    }
}

/// Scalar `pred4x4_horizontal_vp8`.
pub fn pred4x4_horizontal_vp8_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let lt = buf[off(src, stride, -1, -1)] as i32;
    let l = [
        buf[off(src, stride, -1, 0)] as i32,
        buf[off(src, stride, -1, 1)] as i32,
        buf[off(src, stride, -1, 2)] as i32,
        buf[off(src, stride, -1, 3)] as i32,
    ];
    let v = [
        lp3(lt, l[0], l[1]) as u8,
        lp3(l[0], l[1], l[2]) as u8,
        lp3(l[1], l[2], l[3]) as u8,
        // Upstream typo: (l2 + 2*l3 + l3 + 2) >> 2.
        ((l[2] + 3 * l[3] + 2) >> 2) as u8,
    ];
    for y in 0..4 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = v[y];
        }
    }
}

/// Scalar `pred4x4_vertical_left_vp8`.
pub fn pred4x4_vertical_left_vp8_scalar(
    buf: &mut [u8],
    src: usize,
    topright: &[u8],
    stride: isize,
) {
    let mut t = [0i32; 8];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
        t[i + 4] = topright[i] as i32;
    }
    buf[off(src, stride, 0, 0)] = avg2(t[0], t[1]) as u8;
    buf[off(src, stride, 1, 0)] = avg2(t[1], t[2]) as u8;
    buf[off(src, stride, 0, 2)] = avg2(t[1], t[2]) as u8;
    buf[off(src, stride, 2, 0)] = avg2(t[2], t[3]) as u8;
    buf[off(src, stride, 1, 2)] = avg2(t[2], t[3]) as u8;
    buf[off(src, stride, 3, 0)] = avg2(t[3], t[4]) as u8;
    buf[off(src, stride, 2, 2)] = avg2(t[3], t[4]) as u8;
    buf[off(src, stride, 0, 1)] = lp3(t[0], t[1], t[2]) as u8;
    buf[off(src, stride, 1, 1)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 0, 3)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 2, 1)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 1, 3)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 3, 1)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 2, 3)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 3, 2)] = lp3(t[4], t[5], t[6]) as u8;
    buf[off(src, stride, 3, 3)] = lp3(t[5], t[6], t[7]) as u8;
}

/// Scalar `pred4x4_down_left_svq3`.
pub fn pred4x4_down_left_svq3_scalar(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let t = [
        buf[off(src, stride, 0, -1)] as i32,
        buf[off(src, stride, 1, -1)] as i32,
        buf[off(src, stride, 2, -1)] as i32,
        buf[off(src, stride, 3, -1)] as i32,
    ];
    let l = [
        buf[off(src, stride, -1, 0)] as i32,
        buf[off(src, stride, -1, 1)] as i32,
        buf[off(src, stride, -1, 2)] as i32,
        buf[off(src, stride, -1, 3)] as i32,
    ];
    buf[off(src, stride, 0, 0)] = avg2(l[1], t[1]) as u8;
    buf[off(src, stride, 1, 0)] = avg2(l[2], t[2]) as u8;
    buf[off(src, stride, 0, 1)] = avg2(l[2], t[2]) as u8;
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
    ] {
        buf[off(src, stride, x, y)] = avg2(l[3], t[3]) as u8;
    }
}

/// Scalar `pred4x4_down_left_rv40`.
pub fn pred4x4_down_left_rv40_scalar(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let mut t = [0i32; 8];
    let mut l = [0i32; 8];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
        t[i + 4] = topright[i] as i32;
        l[i] = buf[off(src, stride, -1, i)] as i32;
        l[i + 4] = buf[off(src, stride, -1, i + 4)] as i32;
    }
    buf[off(src, stride, 0, 0)] = ((t[0] + t[2] + 2 * t[1] + 2 + l[0] + l[2] + 2 * l[1] + 2) >> 3) as u8;
    buf[off(src, stride, 1, 0)] = ((t[1] + t[3] + 2 * t[2] + 2 + l[1] + l[3] + 2 * l[2] + 2) >> 3) as u8;
    buf[off(src, stride, 0, 1)] = ((t[1] + t[3] + 2 * t[2] + 2 + l[1] + l[3] + 2 * l[2] + 2) >> 3) as u8;
    buf[off(src, stride, 2, 0)] = ((t[2] + t[4] + 2 * t[3] + 2 + l[2] + l[4] + 2 * l[3] + 2) >> 3) as u8;
    buf[off(src, stride, 1, 1)] = ((t[2] + t[4] + 2 * t[3] + 2 + l[2] + l[4] + 2 * l[3] + 2) >> 3) as u8;
    buf[off(src, stride, 0, 2)] = ((t[2] + t[4] + 2 * t[3] + 2 + l[2] + l[4] + 2 * l[3] + 2) >> 3) as u8;
    buf[off(src, stride, 3, 0)] = ((t[3] + t[5] + 2 * t[4] + 2 + l[3] + l[5] + 2 * l[4] + 2) >> 3) as u8;
    buf[off(src, stride, 2, 1)] = ((t[3] + t[5] + 2 * t[4] + 2 + l[3] + l[5] + 2 * l[4] + 2) >> 3) as u8;
    buf[off(src, stride, 1, 2)] = ((t[3] + t[5] + 2 * t[4] + 2 + l[3] + l[5] + 2 * l[4] + 2) >> 3) as u8;
    buf[off(src, stride, 0, 3)] = ((t[3] + t[5] + 2 * t[4] + 2 + l[3] + l[5] + 2 * l[4] + 2) >> 3) as u8;
    buf[off(src, stride, 3, 1)] = ((t[4] + t[6] + 2 * t[5] + 2 + l[4] + l[6] + 2 * l[5] + 2) >> 3) as u8;
    buf[off(src, stride, 2, 2)] = ((t[4] + t[6] + 2 * t[5] + 2 + l[4] + l[6] + 2 * l[5] + 2) >> 3) as u8;
    buf[off(src, stride, 1, 3)] = ((t[4] + t[6] + 2 * t[5] + 2 + l[4] + l[6] + 2 * l[5] + 2) >> 3) as u8;
    buf[off(src, stride, 3, 2)] = ((t[5] + t[7] + 2 * t[6] + 2 + l[5] + l[7] + 2 * l[6] + 2) >> 3) as u8;
    buf[off(src, stride, 2, 3)] = ((t[5] + t[7] + 2 * t[6] + 2 + l[5] + l[7] + 2 * l[6] + 2) >> 3) as u8;
    buf[off(src, stride, 3, 3)] = ((t[6] + t[7] + 1 + l[6] + l[7] + 1) >> 2) as u8;
}

/// Scalar `pred4x4_down_left_rv40_nodown`.
pub fn pred4x4_down_left_rv40_nodown_scalar(
    buf: &mut [u8],
    src: usize,
    topright: &[u8],
    stride: isize,
) {
    let mut t = [0i32; 8];
    let mut l = [0i32; 4];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
        t[i + 4] = topright[i] as i32;
        l[i] = buf[off(src, stride, -1, i)] as i32;
    }
    buf[off(src, stride, 0, 0)] = ((t[0] + t[2] + 2 * t[1] + 2 + l[0] + l[2] + 2 * l[1] + 2) >> 3) as u8;
    buf[off(src, stride, 1, 0)] = ((t[1] + t[3] + 2 * t[2] + 2 + l[1] + l[3] + 2 * l[2] + 2) >> 3) as u8;
    buf[off(src, stride, 0, 1)] = ((t[1] + t[3] + 2 * t[2] + 2 + l[1] + l[3] + 2 * l[2] + 2) >> 3) as u8;
    buf[off(src, stride, 2, 0)] = ((t[2] + t[4] + 2 * t[3] + 2 + l[2] + 3 * l[3] + 2) >> 3) as u8;
    buf[off(src, stride, 1, 1)] = ((t[2] + t[4] + 2 * t[3] + 2 + l[2] + 3 * l[3] + 2) >> 3) as u8;
    buf[off(src, stride, 0, 2)] = ((t[2] + t[4] + 2 * t[3] + 2 + l[2] + 3 * l[3] + 2) >> 3) as u8;
    for &(x, y) in &[
        (3, 0),
        (2, 1),
        (1, 2),
        (0, 3),
        (3, 1),
        (2, 2),
        (1, 3),
        (3, 2),
        (2, 3),
    ] {
        buf[off(src, stride, x, y)] = ((t[3] + t[5] + 2 * t[4] + 2 + 4 * l[3] + 2) >> 3) as u8;
    }
    buf[off(src, stride, 3, 3)] = ((t[6] + t[7] + 1 + 2 * l[3] + 1) >> 2) as u8;
}

/// Scalar `pred4x4_vertical_left_rv40` (shared body).
fn pred4x4_vertical_left_rv40_body(
    buf: &mut [u8],
    src: usize,
    topright: &[u8],
    stride: isize,
    l: &[i32; 5],
) {
    let mut t = [0i32; 8];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
        t[i + 4] = topright[i] as i32;
    }
    buf[off(src, stride, 0, 0)] = ((2 * t[0] + 2 * t[1] + l[1] + 2 * l[2] + l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 1, 0)] = avg2(t[1], t[2]) as u8;
    buf[off(src, stride, 0, 2)] = avg2(t[1], t[2]) as u8;
    buf[off(src, stride, 2, 0)] = avg2(t[2], t[3]) as u8;
    buf[off(src, stride, 1, 2)] = avg2(t[2], t[3]) as u8;
    buf[off(src, stride, 3, 0)] = avg2(t[3], t[4]) as u8;
    buf[off(src, stride, 2, 2)] = avg2(t[3], t[4]) as u8;
    buf[off(src, stride, 3, 2)] = avg2(t[4], t[5]) as u8;
    buf[off(src, stride, 0, 1)] = ((t[0] + 2 * t[1] + t[2] + l[2] + 2 * l[3] + l[4] + 4) >> 3) as u8;
    buf[off(src, stride, 1, 1)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 0, 3)] = lp3(t[1], t[2], t[3]) as u8;
    buf[off(src, stride, 2, 1)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 1, 3)] = lp3(t[2], t[3], t[4]) as u8;
    buf[off(src, stride, 3, 1)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 2, 3)] = lp3(t[3], t[4], t[5]) as u8;
    buf[off(src, stride, 3, 3)] = lp3(t[4], t[5], t[6]) as u8;
}

/// Scalar `pred4x4_vertical_left_rv40`.
pub fn pred4x4_vertical_left_rv40_scalar(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let mut l = [0i32; 5];
    for i in 0..5 {
        l[i] = buf[off(src, stride, -1, i)] as i32;
    }
    pred4x4_vertical_left_rv40_body(buf, src, topright, stride, &l);
}

/// Scalar `pred4x4_vertical_left_rv40_nodown`.
pub fn pred4x4_vertical_left_rv40_nodown_scalar(
    buf: &mut [u8],
    src: usize,
    topright: &[u8],
    stride: isize,
) {
    let mut l = [0i32; 5];
    for i in 0..4 {
        l[i] = buf[off(src, stride, -1, i)] as i32;
    }
    l[4] = l[3];
    pred4x4_vertical_left_rv40_body(buf, src, topright, stride, &l);
}

/// Scalar `pred4x4_horizontal_up_rv40`.
pub fn pred4x4_horizontal_up_rv40_scalar(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let mut t = [0i32; 8];
    let mut l = [0i32; 8];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
        t[i + 4] = topright[i] as i32;
        l[i] = buf[off(src, stride, -1, i)] as i32;
        l[i + 4] = buf[off(src, stride, -1, i + 4)] as i32;
    }
    buf[off(src, stride, 0, 0)] = ((t[1] + 2 * t[2] + t[3] + 2 * l[0] + 2 * l[1] + 4) >> 3) as u8;
    buf[off(src, stride, 1, 0)] = ((t[2] + 2 * t[3] + t[4] + l[0] + 2 * l[1] + l[2] + 4) >> 3) as u8;
    buf[off(src, stride, 2, 0)] = ((t[3] + 2 * t[4] + t[5] + 2 * l[1] + 2 * l[2] + 4) >> 3) as u8;
    buf[off(src, stride, 0, 1)] = ((t[3] + 2 * t[4] + t[5] + 2 * l[1] + 2 * l[2] + 4) >> 3) as u8;
    buf[off(src, stride, 3, 0)] = ((t[4] + 2 * t[5] + t[6] + l[1] + 2 * l[2] + l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 1, 1)] = ((t[4] + 2 * t[5] + t[6] + l[1] + 2 * l[2] + l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 2, 1)] = ((t[5] + 2 * t[6] + t[7] + 2 * l[2] + 2 * l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 0, 2)] = ((t[5] + 2 * t[6] + t[7] + 2 * l[2] + 2 * l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 3, 1)] = ((t[6] + 3 * t[7] + l[2] + 3 * l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 1, 2)] = ((t[6] + 3 * t[7] + l[2] + 3 * l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 3, 2)] = lp3(l[3], l[4], l[5]) as u8;
    buf[off(src, stride, 1, 3)] = lp3(l[3], l[4], l[5]) as u8;
    buf[off(src, stride, 0, 3)] = ((t[6] + t[7] + l[3] + l[4] + 2) >> 2) as u8;
    buf[off(src, stride, 2, 2)] = ((t[6] + t[7] + l[3] + l[4] + 2) >> 2) as u8;
    buf[off(src, stride, 2, 3)] = avg2(l[4], l[5]) as u8;
    buf[off(src, stride, 3, 3)] = lp3(l[4], l[5], l[6]) as u8;
}

/// Scalar `pred4x4_horizontal_up_rv40_nodown`.
pub fn pred4x4_horizontal_up_rv40_nodown_scalar(
    buf: &mut [u8],
    src: usize,
    topright: &[u8],
    stride: isize,
) {
    let mut t = [0i32; 8];
    let mut l = [0i32; 4];
    for i in 0..4 {
        t[i] = buf[off(src, stride, i, -1)] as i32;
        t[i + 4] = topright[i] as i32;
        l[i] = buf[off(src, stride, -1, i)] as i32;
    }
    buf[off(src, stride, 0, 0)] = ((t[1] + 2 * t[2] + t[3] + 2 * l[0] + 2 * l[1] + 4) >> 3) as u8;
    buf[off(src, stride, 1, 0)] = ((t[2] + 2 * t[3] + t[4] + l[0] + 2 * l[1] + l[2] + 4) >> 3) as u8;
    buf[off(src, stride, 2, 0)] = ((t[3] + 2 * t[4] + t[5] + 2 * l[1] + 2 * l[2] + 4) >> 3) as u8;
    buf[off(src, stride, 0, 1)] = ((t[3] + 2 * t[4] + t[5] + 2 * l[1] + 2 * l[2] + 4) >> 3) as u8;
    buf[off(src, stride, 3, 0)] = ((t[4] + 2 * t[5] + t[6] + l[1] + 2 * l[2] + l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 1, 1)] = ((t[4] + 2 * t[5] + t[6] + l[1] + 2 * l[2] + l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 2, 1)] = ((t[5] + 2 * t[6] + t[7] + 2 * l[2] + 2 * l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 0, 2)] = ((t[5] + 2 * t[6] + t[7] + 2 * l[2] + 2 * l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 3, 1)] = ((t[6] + 3 * t[7] + l[2] + 3 * l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 1, 2)] = ((t[6] + 3 * t[7] + l[2] + 3 * l[3] + 4) >> 3) as u8;
    buf[off(src, stride, 3, 2)] = l[3] as u8;
    buf[off(src, stride, 1, 3)] = l[3] as u8;
    buf[off(src, stride, 0, 3)] = ((t[6] + t[7] + 2 * l[3] + 2) >> 2) as u8;
    buf[off(src, stride, 2, 2)] = ((t[6] + t[7] + 2 * l[3] + 2) >> 2) as u8;
    buf[off(src, stride, 2, 3)] = l[3] as u8;
    buf[off(src, stride, 3, 3)] = l[3] as u8;
}

/// Scalar `pred4x4_vertical_add`.
///
/// The C accumulates in a `pixel` (`u8`) with wrapping truncation after every
/// residual addition: `v = pix[0]; pix[stride] = v += block[0]; ...`.
pub fn pred4x4_vertical_add_scalar(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    for i in 0..4 {
        let mut v = buf[off(src, stride, i, -1)] as i16;
        let b = &mut block[i..];
        v = v.wrapping_add(b[0]);
        buf[off(src, stride, i, 0)] = v as u8;
        v = v.wrapping_add(b[4]);
        buf[off(src, stride, i, 1)] = v as u8;
        v = v.wrapping_add(b[8]);
        buf[off(src, stride, i, 2)] = v as u8;
        v = v.wrapping_add(b[12]);
        buf[off(src, stride, i, 3)] = v as u8;
        b[0] = 0;
        b[4] = 0;
        b[8] = 0;
        b[12] = 0;
    }
}

/// Scalar `pred4x4_horizontal_add`.
pub fn pred4x4_horizontal_add_scalar(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    for y in 0..4 {
        let mut v = buf[off(src, stride, -1, y)] as i16;
        let b = &mut block[y * 4..];
        v = v.wrapping_add(b[0]);
        buf[off(src, stride, 0, y)] = v as u8;
        v = v.wrapping_add(b[1]);
        buf[off(src, stride, 1, y)] = v as u8;
        v = v.wrapping_add(b[2]);
        buf[off(src, stride, 2, y)] = v as u8;
        v = v.wrapping_add(b[3]);
        buf[off(src, stride, 3, y)] = v as u8;
        b[0] = 0;
        b[1] = 0;
        b[2] = 0;
        b[3] = 0;
    }
}

// ---------------------------------------------------------------------------
// pred8x8l scalar reference (libavcodec/h264pred_template.c, BIT_DEPTH 8)
// ---------------------------------------------------------------------------

/// Filtered `pred8x8l` boundary: `t[0..16]`, `l[0..8]`, `lt`
/// (`PREDICT_8x8_LOAD_TOP` / `_LEFT` / `_TOPLEFT` / `_TOPRIGHT`).
#[inline]
fn p8x8l_load(
    buf: &[u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) -> ([i32; 16], [i32; 8], i32) {
    // Every buffer read uses `get` so the loader never reads outside `buf`
    // even for kernels that only use a subset of the boundary (the dispatch
    // validation covers exactly the bytes each kernel consumes; the unused
    // entries are zero).
    let g = |x: i64, y: i64| buf.get(off(src, stride, x, y)).copied().unwrap_or(0) as i32;
    let mut t = [0i32; 16];
    let mut l = [0i32; 8];
    l[0] = ((if has_topleft { g(-1, -1) } else { g(-1, 0) }) + 2 * g(-1, 0) + g(-1, 1) + 2) >> 2;
    for y in 1..=6i64 {
        l[y as usize] = (g(-1, y - 1) + 2 * g(-1, y) + g(-1, y + 1) + 2) >> 2;
    }
    l[7] = (g(-1, 6) + 3 * g(-1, 7) + 2) >> 2;
    t[0] = ((if has_topleft { g(-1, -1) } else { g(0, -1) }) + 2 * g(0, -1) + g(1, -1) + 2) >> 2;
    for x in 1..=6i64 {
        t[x as usize] = (g(x - 1, -1) + 2 * g(x, -1) + g(x + 1, -1) + 2) >> 2;
    }
    t[7] = ((if has_topright { g(8, -1) } else { g(7, -1) }) + 2 * g(7, -1) + g(6, -1) + 2) >> 2;
    if has_topright {
        for x in 8..=14i64 {
            t[x as usize] = (g(x - 1, -1) + 2 * g(x, -1) + g(x + 1, -1) + 2) >> 2;
        }
        t[15] = (g(14, -1) + 3 * g(15, -1) + 2) >> 2;
    } else {
        let v = g(7, -1);
        for x in 8..16usize {
            t[x] = v;
        }
    }
    let lt = (g(-1, 0) + 2 * g(-1, -1) + g(0, -1) + 2) >> 2;
    (t, l, lt)
}

/// Scalar `pred8x8l_vertical`.
pub fn pred8x8l_vertical_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    for y in 0..8 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = t[x] as u8;
        }
    }
}

/// Scalar `pred8x8l_horizontal`.
pub fn pred8x8l_horizontal_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    for y in 0..8 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = l[y] as u8;
        }
    }
}

/// Scalar `pred8x8l_dc`.
pub fn pred8x8l_dc_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let mut dc = 8;
    for i in 0..8 {
        dc += l[i] + t[i];
    }
    fill_block(buf, src, stride, 8, 8, (dc >> 4) as u8);
}

/// Scalar `pred8x8l_left_dc`.
pub fn pred8x8l_left_dc_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let mut dc = 4;
    for i in 0..8 {
        dc += l[i];
    }
    fill_block(buf, src, stride, 8, 8, (dc >> 3) as u8);
}

/// Scalar `pred8x8l_top_dc`.
pub fn pred8x8l_top_dc_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let mut dc = 4;
    for i in 0..8 {
        dc += t[i];
    }
    fill_block(buf, src, stride, 8, 8, (dc >> 3) as u8);
}

/// Scalar `pred8x8l_128_dc`.
pub fn pred8x8l_128_dc_scalar(
    buf: &mut [u8],
    src: usize,
    _has_topleft: bool,
    _has_topright: bool,
    stride: isize,
) {
    fill_block(buf, src, stride, 8, 8, 128);
}

/// Scalar `pred8x8l_down_left`.
pub fn pred8x8l_down_left_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    for y in 0..8 {
        for x in 0..8 {
            let s = x + y;
            let v = if s < 14 {
                lp3(t[s], t[s + 1], t[s + 2])
            } else {
                (t[14] + 3 * t[15] + 2) >> 2
            };
            buf[off(src, stride, x, y)] = v as u8;
        }
    }
}

/// Scalar `pred8x8l_down_right`.
pub fn pred8x8l_down_right_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    // D[k] for k = x - y + 7, k = 0..14.
    let mut d = [0i32; 15];
    for k in 0..8 {
        // D[0..7] = lp3(l[7-k], l[6-k], l[5-k]) for k=0..5, then l1,l0,lt / l0,lt,t0.
        d[k] = match k {
            0 => lp3(l[7], l[6], l[5]),
            1 => lp3(l[6], l[5], l[4]),
            2 => lp3(l[5], l[4], l[3]),
            3 => lp3(l[4], l[3], l[2]),
            4 => lp3(l[3], l[2], l[1]),
            5 => lp3(l[2], l[1], l[0]),
            6 => lp3(l[1], l[0], lt),
            _ => lp3(l[0], lt, t[0]),
        };
    }
    d[8] = lp3(lt, t[0], t[1]);
    for k in 9..15 {
        d[k] = lp3(t[k - 9], t[k - 8], t[k - 7]);
    }
    for y in 0..8 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = d[x + 7 - y] as u8;
        }
    }
}

/// Scalar `pred8x8l_vertical_right`.
pub fn pred8x8l_vertical_right_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    // W[j]: j>=0 -> [lt, t0..t7]; j<0 -> [l0, l1, .. l7] (W[-1]=l0 .. W[-8]=l7).
    let w = |j: i64| -> i32 {
        if j >= 0 {
            if j == 0 {
                lt
            } else {
                t[(j - 1) as usize]
            }
        } else {
            l[(-j - 1) as usize]
        }
    };
    for y in 0..8 {
        for x in 0..8 {
            // Row y is P[2*(7-y) .. 2*(7-y)+8]; P[2k]=avg_{7-k},
            // P[2k+1]=lp_{7-k} for k=0..7, then P[16+j]=lp_{-1-j}.
            let p = 2 * (7 - y) + x;
            let v = if p < 16 {
                let k = (p / 2) as i64;
                if p % 2 == 0 {
                    avg2(w(7 - k), w(8 - k))
                } else {
                    lp3(w(6 - k), w(7 - k), w(8 - k))
                }
            } else {
                let k = (p - 16) as i64; // lp_{-1-k} = lp3(W[-2-k],W[-1-k],W[-k])
                lp3(w(-2 - k), w(-1 - k), w(-k))
            };
            buf[off(src, stride, x, y)] = v as u8;
        }
    }
}

/// Scalar `pred8x8l_vertical_left`.
pub fn pred8x8l_vertical_left_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    for y in 0..8 {
        for x in 0..8 {
            let v = if y % 2 == 0 {
                let k = (y / 2 + x) as usize;
                avg2(t[k], t[k + 1])
            } else {
                let k = ((y - 1) / 2 + x) as usize;
                lp3(t[k], t[k + 1], t[k + 2])
            };
            buf[off(src, stride, x, y)] = v as u8;
        }
    }
}

/// Scalar `pred8x8l_horizontal_up`.
pub fn pred8x8l_horizontal_up_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    // Q[2k]=avg2(l[k],l[k+1]), Q[2k+1]=lp3(l[k],l[k+1],l[k+2]) for k=0..5,
    // Q[12]=avg2(l6,l7), Q[13]=(l6+3*l7+2)>>2, Q[14..]=l7.
    let q = |n: usize| -> i32 {
        if n >= 14 {
            l[7]
        } else if n == 13 {
            (l[6] + 3 * l[7] + 2) >> 2
        } else if n == 12 {
            avg2(l[6], l[7])
        } else if n % 2 == 0 {
            let k = n / 2;
            avg2(l[k], l[k + 1])
        } else {
            let k = n / 2;
            lp3(l[k], l[k + 1], l[k + 2])
        }
    };
    for y in 0..8 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = q(2 * y + x) as u8;
        }
    }
}

/// Scalar `pred8x8l_horizontal_down`.
///
/// Full 8x8 matrix transcribed from `h264pred_template.c` (the C writes the
/// cells in a zig-zag; the matrix below is the same set of values).
pub fn pred8x8l_horizontal_down_scalar(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let mut m = [[0u8; 8]; 8];
    m[0] = [
        avg2(lt, l[0]) as u8,
        lp3(l[0], lt, t[0]) as u8,
        lp3(t[1], t[0], lt) as u8,
        lp3(t[2], t[1], t[0]) as u8,
        lp3(t[3], t[2], t[1]) as u8,
        lp3(t[4], t[3], t[2]) as u8,
        lp3(t[5], t[4], t[3]) as u8,
        lp3(t[6], t[5], t[4]) as u8,
    ];
    m[1] = [
        avg2(l[0], l[1]) as u8,
        lp3(lt, l[0], l[1]) as u8,
        avg2(lt, l[0]) as u8,
        lp3(l[0], lt, t[0]) as u8,
        lp3(t[1], t[0], lt) as u8,
        lp3(t[2], t[1], t[0]) as u8,
        lp3(t[3], t[2], t[1]) as u8,
        lp3(t[4], t[3], t[2]) as u8,
    ];
    m[2] = [
        avg2(l[1], l[2]) as u8,
        lp3(l[0], l[1], l[2]) as u8,
        avg2(l[0], l[1]) as u8,
        lp3(lt, l[0], l[1]) as u8,
        avg2(lt, l[0]) as u8,
        lp3(l[0], lt, t[0]) as u8,
        lp3(t[1], t[0], lt) as u8,
        lp3(t[2], t[1], t[0]) as u8,
    ];
    m[3] = [
        avg2(l[2], l[3]) as u8,
        lp3(l[1], l[2], l[3]) as u8,
        avg2(l[1], l[2]) as u8,
        lp3(l[0], l[1], l[2]) as u8,
        avg2(l[0], l[1]) as u8,
        lp3(lt, l[0], l[1]) as u8,
        avg2(lt, l[0]) as u8,
        lp3(l[0], lt, t[0]) as u8,
    ];
    m[4] = [
        avg2(l[3], l[4]) as u8,
        lp3(l[2], l[3], l[4]) as u8,
        avg2(l[2], l[3]) as u8,
        lp3(l[1], l[2], l[3]) as u8,
        avg2(l[1], l[2]) as u8,
        lp3(l[0], l[1], l[2]) as u8,
        avg2(l[0], l[1]) as u8,
        lp3(lt, l[0], l[1]) as u8,
    ];
    m[5] = [
        avg2(l[4], l[5]) as u8,
        lp3(l[3], l[4], l[5]) as u8,
        avg2(l[3], l[4]) as u8,
        lp3(l[2], l[3], l[4]) as u8,
        avg2(l[2], l[3]) as u8,
        lp3(l[1], l[2], l[3]) as u8,
        avg2(l[1], l[2]) as u8,
        lp3(l[0], l[1], l[2]) as u8,
    ];
    m[6] = [
        avg2(l[5], l[6]) as u8,
        lp3(l[4], l[5], l[6]) as u8,
        avg2(l[4], l[5]) as u8,
        lp3(l[3], l[4], l[5]) as u8,
        avg2(l[3], l[4]) as u8,
        lp3(l[2], l[3], l[4]) as u8,
        avg2(l[2], l[3]) as u8,
        lp3(l[1], l[2], l[3]) as u8,
    ];
    m[7] = [
        avg2(l[6], l[7]) as u8,
        lp3(l[5], l[6], l[7]) as u8,
        avg2(l[5], l[6]) as u8,
        lp3(l[4], l[5], l[6]) as u8,
        avg2(l[4], l[5]) as u8,
        lp3(l[3], l[4], l[5]) as u8,
        avg2(l[3], l[4]) as u8,
        lp3(l[2], l[3], l[4]) as u8,
    ];
    for y in 0..8 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = m[y][x];
        }
    }
}

/// Scalar `pred8x8l_vertical_add`.
pub fn pred8x8l_vertical_add_scalar(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    for i in 0..8 {
        let mut v = buf[off(src, stride, i, -1)] as i16;
        let b = &mut block[i..];
        for y in 0..7 {
            v = v.wrapping_add(b[y * 8]);
            buf[off(src, stride, i, y)] = v as u8;
        }
        buf[off(src, stride, i, 7)] = v.wrapping_add(b[56]) as u8;
        for y in 0..8 {
            b[y * 8] = 0;
        }
    }
}

/// Scalar `pred8x8l_horizontal_add`.
pub fn pred8x8l_horizontal_add_scalar(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    for y in 0..8 {
        let mut v = buf[off(src, stride, -1, y)] as i16;
        let b = &mut block[y * 8..];
        for x in 0..7 {
            v = v.wrapping_add(b[x]);
            buf[off(src, stride, x, y)] = v as u8;
        }
        buf[off(src, stride, 7, y)] = v.wrapping_add(b[7]) as u8;
        for x in 0..8 {
            b[x] = 0;
        }
    }
}

/// Scalar `pred8x8l_vertical_filter_add`.
pub fn pred8x8l_vertical_filter_add_scalar(
    buf: &mut [u8],
    src: usize,
    block: &mut [i16],
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    for i in 0..8 {
        let mut v = t[i] as i16;
        let b = &mut block[i..];
        for y in 0..7 {
            v = v.wrapping_add(b[y * 8]);
            buf[off(src, stride, i, y)] = v as u8;
        }
        buf[off(src, stride, i, 7)] = v.wrapping_add(b[56]) as u8;
        for y in 0..8 {
            b[y * 8] = 0;
        }
    }
}

/// Scalar `pred8x8l_horizontal_filter_add`.
pub fn pred8x8l_horizontal_filter_add_scalar(
    buf: &mut [u8],
    src: usize,
    block: &mut [i16],
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    for y in 0..8 {
        let mut v = l[y] as i16;
        let b = &mut block[y * 8..];
        for x in 0..7 {
            v = v.wrapping_add(b[x]);
            buf[off(src, stride, x, y)] = v as u8;
        }
        buf[off(src, stride, 7, y)] = v.wrapping_add(b[7]) as u8;
        for x in 0..8 {
            b[x] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// pred8x8 scalar reference (libavcodec/h264pred_template.c, BIT_DEPTH 8)
// ---------------------------------------------------------------------------

/// Scalar `pred8x8_vertical`.
pub fn pred8x8_vertical_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let t: Vec<u8> = (0..8).map(|x| buf[off(src, stride, x, -1)]).collect();
    for y in 0..8 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = t[x];
        }
    }
}

/// Scalar `pred8x8_horizontal`.
pub fn pred8x8_horizontal_scalar(buf: &mut [u8], src: usize, stride: isize) {
    for y in 0..8 {
        let v = buf[off(src, stride, -1, y)];
        for x in 0..8 {
            buf[off(src, stride, x, y)] = v;
        }
    }
}

/// Scalar `pred8x8_dc`.
pub fn pred8x8_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0i32;
    let mut dc1 = 0i32;
    let mut dc2 = 0i32;
    for i in 0..4 {
        dc0 += buf[off(src, stride, -1, i)] as i32 + buf[off(src, stride, i, -1)] as i32;
        dc1 += buf[off(src, stride, 4 + i, -1)] as i32;
        dc2 += buf[off(src, stride, -1, i + 4)] as i32;
    }
    // dc3 uses the RAW dc1/dc2 sums (C `(dc1 + dc2 + 4) >> 3`), not the
    // rounded quadrant values.
    let s0 = ((dc0 + 4) >> 3) as u8;
    let s1 = ((dc1 + 2) >> 2) as u8;
    let s2 = ((dc2 + 2) >> 2) as u8;
    let s3 = ((dc1 + dc2 + 4) >> 3) as u8;
    for y in 0..4 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = s0;
            buf[off(src, stride, x + 4, y)] = s1;
        }
    }
    for y in 4..8 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = s2;
            buf[off(src, stride, x + 4, y)] = s3;
        }
    }
}

/// Scalar `pred8x8_left_dc`.
pub fn pred8x8_left_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0i32;
    let mut dc2 = 0i32;
    for i in 0..4 {
        dc0 += buf[off(src, stride, -1, i)] as i32;
        dc2 += buf[off(src, stride, -1, i + 4)] as i32;
    }
    let dc0 = ((dc0 + 2) >> 2) as u8;
    let dc2 = ((dc2 + 2) >> 2) as u8;
    for y in 0..4 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = dc0;
        }
    }
    for y in 4..8 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = dc2;
        }
    }
}

/// Scalar `pred8x8_top_dc`.
pub fn pred8x8_top_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0i32;
    let mut dc1 = 0i32;
    for i in 0..4 {
        dc0 += buf[off(src, stride, i, -1)] as i32;
        dc1 += buf[off(src, stride, 4 + i, -1)] as i32;
    }
    let dc0 = ((dc0 + 2) >> 2) as u8;
    let dc1 = ((dc1 + 2) >> 2) as u8;
    for y in 0..8 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = dc0;
        }
        for x in 4..8 {
            buf[off(src, stride, x, y)] = dc1;
        }
    }
}

/// Scalar `pred8x8_128_dc`.
pub fn pred8x8_128_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    fill_block(buf, src, stride, 8, 8, 128);
}

/// Scalar `pred8x8_127_dc` (VP8).
pub fn pred8x8_127_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    fill_block(buf, src, stride, 8, 8, 127);
}

/// Scalar `pred8x8_129_dc` (VP8).
pub fn pred8x8_129_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    fill_block(buf, src, stride, 8, 8, 129);
}

/// Scalar `pred8x8_plane`.
pub fn pred8x8_plane_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let s = stride as i64;
    let base = src as i64;
    let get = |x: i64, y: i64| buf[(base + x + y * s) as usize] as i32;
    let mut h = get(4, -1) - get(2, -1);
    let mut v = get(-1, 4) - get(-1, 2);
    for k in 2..=4i32 {
        h += k * (get(3 + k as i64, -1) - get(3 - k as i64, -1));
        v += k * (get(-1, 3 + k as i64) - get(-1, 3 - k as i64));
    }
    h = (17 * h + 16) >> 5;
    v = (17 * v + 16) >> 5;
    let mut a = 16 * (get(-1, 7) + get(7, -1) + 1) - 3 * (v + h);
    for y in 0..8 {
        let mut b = a;
        a += v;
        for x in 0..8 {
            buf[off(src, stride, x, y)] = clip_u8(b >> 5);
            b += h;
        }
    }
}

/// Scalar `pred8x8_tm_vp8`.
pub fn pred8x8_tm_vp8_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let lt = buf[off(src, stride, -1, -1)] as i32;
    for y in 0..8 {
        let l = buf[off(src, stride, -1, y)] as i32;
        for x in 0..8 {
            let t = buf[off(src, stride, x, -1)] as i32;
            buf[off(src, stride, x, y)] = clip_u8(l + t - lt);
        }
    }
}

/// Scalar `pred8x8_dc_rv40`.
pub fn pred8x8_dc_rv40_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0i32;
    for i in 0..4 {
        dc0 += buf[off(src, stride, -1, i)] as i32 + buf[off(src, stride, i, -1)] as i32;
        dc0 += buf[off(src, stride, 4 + i, -1)] as i32;
        dc0 += buf[off(src, stride, -1, i + 4)] as i32;
    }
    fill_block(buf, src, stride, 8, 8, ((dc0 + 8) >> 4) as u8);
}

/// Scalar `pred8x8_left_dc_rv40`.
pub fn pred8x8_left_dc_rv40_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0i32;
    for i in 0..8 {
        dc0 += buf[off(src, stride, -1, i)] as i32;
    }
    fill_block(buf, src, stride, 8, 8, ((dc0 + 4) >> 3) as u8);
}

/// Scalar `pred8x8_top_dc_rv40`.
pub fn pred8x8_top_dc_rv40_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0i32;
    for i in 0..8 {
        dc0 += buf[off(src, stride, i, -1)] as i32;
    }
    fill_block(buf, src, stride, 8, 8, ((dc0 + 4) >> 3) as u8);
}

/// Scalar `pred8x8_mad_cow_dc_l0t` (top_dc then 4x4 dc on the top-left).
pub fn pred8x8_mad_cow_dc_l0t_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_top_dc_scalar(buf, src, stride);
    pred4x4_dc_scalar(buf, src, &[], stride);
}

/// Scalar `pred8x8_mad_cow_dc_0lt` (dc then 4x4 top_dc on the top-left).
pub fn pred8x8_mad_cow_dc_0lt_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_dc_scalar(buf, src, stride);
    pred4x4_top_dc_scalar(buf, src, &[], stride);
}

/// Scalar `pred8x8_mad_cow_dc_l00` (left_dc then 128_dc on the bottom half).
pub fn pred8x8_mad_cow_dc_l00_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_left_dc_scalar(buf, src, stride);
    let b = off(src, stride, 0, 4);
    pred4x4_128_dc_scalar(buf, b, &[], stride);
    pred4x4_128_dc_scalar(buf, b + 4, &[], stride);
}

/// Scalar `pred8x8_mad_cow_dc_0l0` (left_dc then 128_dc on the top-left 4x8).
pub fn pred8x8_mad_cow_dc_0l0_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_left_dc_scalar(buf, src, stride);
    pred4x4_128_dc_scalar(buf, src, &[], stride);
    pred4x4_128_dc_scalar(buf, src + 4, &[], stride);
}

/// Scalar `pred8x8_vertical_add` (4 sub-blocks).
pub fn pred8x8_vertical_add_scalar(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    for i in 0..4 {
        let b = &mut block[i * 16..];
        let s = src.wrapping_add(block_offset[i] as usize);
        for c in 0..4 {
            let mut v = buf[off(s, stride, c, -1)] as i16;
            let bb = &mut b[c..];
            v = v.wrapping_add(bb[0]);
            buf[off(s, stride, c, 0)] = v as u8;
            v = v.wrapping_add(bb[4]);
            buf[off(s, stride, c, 1)] = v as u8;
            v = v.wrapping_add(bb[8]);
            buf[off(s, stride, c, 2)] = v as u8;
            v = v.wrapping_add(bb[12]);
            buf[off(s, stride, c, 3)] = v as u8;
            bb[0] = 0;
            bb[4] = 0;
            bb[8] = 0;
            bb[12] = 0;
        }
    }
}

/// Scalar `pred8x8_horizontal_add` (4 sub-blocks).
pub fn pred8x8_horizontal_add_scalar(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    for i in 0..4 {
        let b = &mut block[i * 16..];
        let s = src.wrapping_add(block_offset[i] as usize);
        for y in 0..4 {
            let mut v = buf[off(s, stride, -1, y)] as i16;
            let bb = &mut b[y * 4..];
            v = v.wrapping_add(bb[0]);
            buf[off(s, stride, 0, y)] = v as u8;
            v = v.wrapping_add(bb[1]);
            buf[off(s, stride, 1, y)] = v as u8;
            v = v.wrapping_add(bb[2]);
            buf[off(s, stride, 2, y)] = v as u8;
            v = v.wrapping_add(bb[3]);
            buf[off(s, stride, 3, y)] = v as u8;
            bb[0] = 0;
            bb[1] = 0;
            bb[2] = 0;
            bb[3] = 0;
        }
    }
}

// --- pred8x16 (chroma_format_idc > 1) -------------------------------------

/// Scalar `pred8x16_vertical`.
pub fn pred8x16_vertical_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let t: Vec<u8> = (0..8).map(|x| buf[off(src, stride, x, -1)]).collect();
    for y in 0..16 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = t[x];
        }
    }
}

/// Scalar `pred8x16_horizontal`.
pub fn pred8x16_horizontal_scalar(buf: &mut [u8], src: usize, stride: isize) {
    for y in 0..16 {
        let v = buf[off(src, stride, -1, y)];
        for x in 0..8 {
            buf[off(src, stride, x, y)] = v;
        }
    }
}

/// Scalar `pred8x16_dc`.
pub fn pred8x16_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc = [0i32; 5];
    for i in 0..4 {
        dc[0] += buf[off(src, stride, -1, i)] as i32 + buf[off(src, stride, i, -1)] as i32;
        dc[1] += buf[off(src, stride, 4 + i, -1)] as i32;
        dc[2] += buf[off(src, stride, -1, i + 4)] as i32;
        dc[3] += buf[off(src, stride, -1, i + 8)] as i32;
        dc[4] += buf[off(src, stride, -1, i + 12)] as i32;
    }
    let s = [
        ((dc[0] + 4) >> 3) as u8,
        ((dc[1] + 2) >> 2) as u8,
        ((dc[2] + 2) >> 2) as u8,
        ((dc[1] + dc[2] + 4) >> 3) as u8,
        ((dc[3] + 2) >> 2) as u8,
        ((dc[1] + dc[3] + 4) >> 3) as u8,
        ((dc[4] + 2) >> 2) as u8,
        ((dc[1] + dc[4] + 4) >> 3) as u8,
    ];
    for y in 0..4 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = s[0];
            buf[off(src, stride, x + 4, y)] = s[1];
        }
    }
    for y in 4..8 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = s[2];
            buf[off(src, stride, x + 4, y)] = s[3];
        }
    }
    for y in 8..12 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = s[4];
            buf[off(src, stride, x + 4, y)] = s[5];
        }
    }
    for y in 12..16 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = s[6];
            buf[off(src, stride, x + 4, y)] = s[7];
        }
    }
}

/// Scalar `pred8x16_left_dc` (C calls `pred8x8_left_dc` on each 8x8 half).
pub fn pred8x16_left_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc = [0i32; 4];
    for i in 0..4 {
        dc[0] += buf[off(src, stride, -1, i)] as i32;
        dc[1] += buf[off(src, stride, -1, i + 4)] as i32;
        dc[2] += buf[off(src, stride, -1, i + 8)] as i32;
        dc[3] += buf[off(src, stride, -1, i + 12)] as i32;
    }
    let s = [
        ((dc[0] + 2) >> 2) as u8,
        ((dc[1] + 2) >> 2) as u8,
        ((dc[2] + 2) >> 2) as u8,
        ((dc[3] + 2) >> 2) as u8,
    ];
    for y in 0..4 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = s[0];
        }
    }
    for y in 4..8 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = s[1];
        }
    }
    for y in 8..12 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = s[2];
        }
    }
    for y in 12..16 {
        for x in 0..8 {
            buf[off(src, stride, x, y)] = s[3];
        }
    }
}

/// Scalar `pred8x16_top_dc`.
pub fn pred8x16_top_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc0 = 0i32;
    let mut dc1 = 0i32;
    for i in 0..4 {
        dc0 += buf[off(src, stride, i, -1)] as i32;
        dc1 += buf[off(src, stride, 4 + i, -1)] as i32;
    }
    let dc0 = ((dc0 + 2) >> 2) as u8;
    let dc1 = ((dc1 + 2) >> 2) as u8;
    for y in 0..16 {
        for x in 0..4 {
            buf[off(src, stride, x, y)] = dc0;
        }
        for x in 4..8 {
            buf[off(src, stride, x, y)] = dc1;
        }
    }
}

/// Scalar `pred8x16_128_dc`.
pub fn pred8x16_128_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    fill_block(buf, src, stride, 8, 16, 128);
}

/// Scalar `pred8x16_plane`.
pub fn pred8x16_plane_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let s = stride as i64;
    let base = src as i64;
    let g = |p: i64, d: i64| buf[(p + d) as usize] as i32;
    let src0 = base + 3 - s;
    let mut src1 = base + 8 * s - 1;
    let mut src2 = src1 - 2 * s;
    let mut h = g(src0, 1) - g(src0, -1);
    let mut v = g(src1, 0) - g(src2, 0);
    for k in 2..=4i32 {
        src1 += s;
        src2 -= s;
        h += k * (g(src0, k as i64) - g(src0, -(k as i64)));
        v += k * (g(src1, 0) - g(src2, 0));
    }
    for k in 5..=8i32 {
        src1 += s;
        src2 -= s;
        v += k * (g(src1, 0) - g(src2, 0));
    }
    h = (17 * h + 16) >> 5;
    v = (5 * v + 32) >> 6;
    let mut a = 16 * (g(src1, 0) + g(src2, 8) + 1) - 7 * v - 3 * h;
    for y in 0..16 {
        let mut b = a;
        a += v;
        for x in 0..8 {
            buf[(base + x + y * s) as usize] = clip_u8(b >> 5);
            b += h;
        }
    }
}

/// Scalar `pred8x16_vertical_add` (8 sub-blocks).
pub fn pred8x16_vertical_add_scalar(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    for i in 0..8 {
        let b = &mut block[i * 16..];
        let s = src.wrapping_add(block_offset[i] as usize);
        for c in 0..4 {
            let mut v = buf[off(s, stride, c, -1)] as i16;
            let bb = &mut b[c..];
            v = v.wrapping_add(bb[0]);
            buf[off(s, stride, c, 0)] = v as u8;
            v = v.wrapping_add(bb[4]);
            buf[off(s, stride, c, 1)] = v as u8;
            v = v.wrapping_add(bb[8]);
            buf[off(s, stride, c, 2)] = v as u8;
            v = v.wrapping_add(bb[12]);
            buf[off(s, stride, c, 3)] = v as u8;
            bb[0] = 0;
            bb[4] = 0;
            bb[8] = 0;
            bb[12] = 0;
        }
    }
}

/// Scalar `pred8x16_horizontal_add` (8 sub-blocks).
pub fn pred8x16_horizontal_add_scalar(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    for i in 0..8 {
        let b = &mut block[i * 16..];
        let s = src.wrapping_add(block_offset[i] as usize);
        for y in 0..4 {
            let mut v = buf[off(s, stride, -1, y)] as i16;
            let bb = &mut b[y * 4..];
            v = v.wrapping_add(bb[0]);
            buf[off(s, stride, 0, y)] = v as u8;
            v = v.wrapping_add(bb[1]);
            buf[off(s, stride, 1, y)] = v as u8;
            v = v.wrapping_add(bb[2]);
            buf[off(s, stride, 2, y)] = v as u8;
            v = v.wrapping_add(bb[3]);
            buf[off(s, stride, 3, y)] = v as u8;
            bb[0] = 0;
            bb[1] = 0;
            bb[2] = 0;
            bb[3] = 0;
        }
    }
}

/// Scalar `pred8x16_mad_cow_dc_l0t`.
pub fn pred8x16_mad_cow_dc_l0t_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_top_dc_scalar(buf, src, stride);
    pred4x4_dc_scalar(buf, src, &[], stride);
}

/// Scalar `pred8x16_mad_cow_dc_0lt`.
pub fn pred8x16_mad_cow_dc_0lt_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_dc_scalar(buf, src, stride);
    pred4x4_top_dc_scalar(buf, src, &[], stride);
}

/// Scalar `pred8x16_mad_cow_dc_l00`.
pub fn pred8x16_mad_cow_dc_l00_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_left_dc_scalar(buf, src, stride);
    let b = off(src, stride, 0, 4);
    pred4x4_128_dc_scalar(buf, b, &[], stride);
    pred4x4_128_dc_scalar(buf, b + 4, &[], stride);
}

/// Scalar `pred8x16_mad_cow_dc_0l0`.
pub fn pred8x16_mad_cow_dc_0l0_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_left_dc_scalar(buf, src, stride);
    pred4x4_128_dc_scalar(buf, src, &[], stride);
    pred4x4_128_dc_scalar(buf, src + 4, &[], stride);
}

// ---------------------------------------------------------------------------
// pred16x16 scalar reference (libavcodec/h264pred_template.c, BIT_DEPTH 8)
// ---------------------------------------------------------------------------

/// Scalar `pred16x16_vertical`.
pub fn pred16x16_vertical_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let t: Vec<u8> = (0..16).map(|x| buf[off(src, stride, x, -1)]).collect();
    for y in 0..16 {
        for x in 0..16 {
            buf[off(src, stride, x, y)] = t[x];
        }
    }
}

/// Scalar `pred16x16_horizontal`.
pub fn pred16x16_horizontal_scalar(buf: &mut [u8], src: usize, stride: isize) {
    for y in 0..16 {
        let v = buf[off(src, stride, -1, y)];
        for x in 0..16 {
            buf[off(src, stride, x, y)] = v;
        }
    }
}

/// Scalar `pred16x16_dc`.
pub fn pred16x16_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc = 0i32;
    for i in 0..16 {
        dc += buf[off(src, stride, -1, i)] as i32;
        dc += buf[off(src, stride, i, -1)] as i32;
    }
    fill_block(buf, src, stride, 16, 16, ((dc + 16) >> 5) as u8);
}

/// Scalar `pred16x16_left_dc`.
pub fn pred16x16_left_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc = 0i32;
    for i in 0..16 {
        dc += buf[off(src, stride, -1, i)] as i32;
    }
    fill_block(buf, src, stride, 16, 16, ((dc + 8) >> 4) as u8);
}

/// Scalar `pred16x16_top_dc`.
pub fn pred16x16_top_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let mut dc = 0i32;
    for i in 0..16 {
        dc += buf[off(src, stride, i, -1)] as i32;
    }
    fill_block(buf, src, stride, 16, 16, ((dc + 8) >> 4) as u8);
}

/// Scalar `pred16x16_128_dc`.
pub fn pred16x16_128_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    fill_block(buf, src, stride, 16, 16, 128);
}

/// Scalar `pred16x16_127_dc` (VP8).
pub fn pred16x16_127_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    fill_block(buf, src, stride, 16, 16, 127);
}

/// Scalar `pred16x16_129_dc` (VP8).
pub fn pred16x16_129_dc_scalar(buf: &mut [u8], src: usize, stride: isize) {
    fill_block(buf, src, stride, 16, 16, 129);
}

/// Scalar `pred16x16_plane_compat` (the C `svq3` / `rv40` flag walk).
pub fn pred16x16_plane_compat_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    svq3: bool,
    rv40: bool,
) {
    let s = stride as i64;
    let base = src as i64;
    let g = |p: i64, d: i64| buf[(p + d) as usize] as i32;
    let src0 = base + 7 - s;
    let mut src1 = base + 8 * s - 1;
    let mut src2 = src1 - 2 * s;
    let mut h = g(src0, 1) - g(src0, -1);
    let mut v = g(src1, 0) - g(src2, 0);
    for k in 2..=8i32 {
        src1 += s;
        src2 -= s;
        h += k * (g(src0, k as i64) - g(src0, -(k as i64)));
        v += k * (g(src1, 0) - g(src2, 0));
    }
    if svq3 {
        h = (5 * (h / 4)) / 16;
        v = (5 * (v / 4)) / 16;
        std::mem::swap(&mut h, &mut v);
    } else if rv40 {
        h = (h + (h >> 2)) >> 4;
        v = (v + (v >> 2)) >> 4;
    } else {
        h = (5 * h + 32) >> 6;
        v = (5 * v + 32) >> 6;
    }
    let mut a = 16 * (g(src1, 0) + g(src2, 16) + 1) - 7 * (v + h);
    for y in 0..16 {
        let mut b = a;
        a += v;
        for x in 0..16 {
            buf[(base + x + y * s) as usize] = clip_u8(b >> 5);
            b += h;
        }
    }
}

/// Scalar `pred16x16_plane` (H.264).
pub fn pred16x16_plane_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred16x16_plane_compat_scalar(buf, src, stride, false, false);
}

/// Scalar `pred16x16_plane_rv40`.
pub fn pred16x16_plane_rv40_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred16x16_plane_compat_scalar(buf, src, stride, false, true);
}

/// Scalar `pred16x16_plane_svq3`.
pub fn pred16x16_plane_svq3_scalar(buf: &mut [u8], src: usize, stride: isize) {
    pred16x16_plane_compat_scalar(buf, src, stride, true, false);
}

/// Scalar `pred16x16_tm_vp8`.
pub fn pred16x16_tm_vp8_scalar(buf: &mut [u8], src: usize, stride: isize) {
    let lt = buf[off(src, stride, -1, -1)] as i32;
    for y in 0..16 {
        let l = buf[off(src, stride, -1, y)] as i32;
        for x in 0..16 {
            let t = buf[off(src, stride, x, -1)] as i32;
            buf[off(src, stride, x, y)] = clip_u8(l + t - lt);
        }
    }
}

/// Scalar `pred16x16_vertical_add` (16 sub-blocks).
pub fn pred16x16_vertical_add_scalar(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    for i in 0..16 {
        let b = &mut block[i * 16..];
        let s = src.wrapping_add(block_offset[i] as usize);
        for c in 0..4 {
            let mut v = buf[off(s, stride, c, -1)] as i16;
            let bb = &mut b[c..];
            v = v.wrapping_add(bb[0]);
            buf[off(s, stride, c, 0)] = v as u8;
            v = v.wrapping_add(bb[4]);
            buf[off(s, stride, c, 1)] = v as u8;
            v = v.wrapping_add(bb[8]);
            buf[off(s, stride, c, 2)] = v as u8;
            v = v.wrapping_add(bb[12]);
            buf[off(s, stride, c, 3)] = v as u8;
            bb[0] = 0;
            bb[4] = 0;
            bb[8] = 0;
            bb[12] = 0;
        }
    }
}

/// Scalar `pred16x16_horizontal_add` (16 sub-blocks).
pub fn pred16x16_horizontal_add_scalar(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    for i in 0..16 {
        let b = &mut block[i * 16..];
        let s = src.wrapping_add(block_offset[i] as usize);
        for y in 0..4 {
            let mut v = buf[off(s, stride, -1, y)] as i16;
            let bb = &mut b[y * 4..];
            v = v.wrapping_add(bb[0]);
            buf[off(s, stride, 0, y)] = v as u8;
            v = v.wrapping_add(bb[1]);
            buf[off(s, stride, 1, y)] = v as u8;
            v = v.wrapping_add(bb[2]);
            buf[off(s, stride, 2, y)] = v as u8;
            v = v.wrapping_add(bb[3]);
            buf[off(s, stride, 3, y)] = v as u8;
            bb[0] = 0;
            bb[1] = 0;
            bb[2] = 0;
            bb[3] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD helpers (SSE2 unless noted)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Unaligned 16-byte load (asm `movu`/`mova`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn loadu16(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { _mm_loadu_si128(p as *const __m128i) }
}

/// Unaligned 16-byte store.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn storeu16(p: *mut u8, v: __m128i) {
    // SAFETY: the caller guarantees 16 writable bytes at `p`.
    unsafe { _mm_storeu_si128(p as *mut __m128i, v) }
}

/// Unaligned 8-byte load (asm `movq`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn loadl8(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 8 readable bytes at `p`.
    unsafe { _mm_loadl_epi64(p as *const __m128i) }
}

/// Unaligned 8-byte store.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn storel8(p: *mut u8, v: __m128i) {
    // SAFETY: the caller guarantees 8 writable bytes at `p`.
    unsafe { _mm_storel_epi64(p as *mut __m128i, v) }
}

/// Unaligned 4-byte store (asm `movd`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn storeu32(p: *mut u8, v: __m128i) {
    // SAFETY: the caller guarantees 4 writable bytes at `p`.
    unsafe { _mm_storeu_si32(p, v) }
}

/// `PRED4x4_LOWPASS` asm macro: `(a + 2*b + c + 2) >> 2` for every byte.
///
/// `pavgb(b, pavgb(a,c) - ((a^c)&1))` is the exact FFmpeg formulation.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn lowpass(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
    // SAFETY: SSE2 is available; all lanes are independent.  (The SSE2
    // intrinsics used here are safe on x86-64; the `unsafe fn` is the
    // dispatch-contract marker.)
    let ac = _mm_avg_epu8(a, c);
    let lsb = _mm_and_si128(_mm_xor_si128(a, c), _mm_set1_epi8(1));
    _mm_avg_epu8(b, _mm_subs_epu8(ac, lsb))
}

/// 16-byte splat of a byte value.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn splat8(v: u8) -> __m128i {
    // SAFETY: SSE2 is available (the intrinsic is safe on x86-64).
    _mm_set1_epi8(v as i8)
}

/// Read a pixel (bounds-checked by the dispatch validation).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn px(base: *const u8, src: usize, stride: isize, x: i64, y: i64) -> u8 {
    // SAFETY: the caller validated the whole touched range.
    unsafe {
        *base.wrapping_offset(src as isize + x as isize + y as isize * stride)
    }
}

/// Runtime byte-shift right of a 16-byte vector (asm `psrldq` with a
/// variable count; the intrinsic needs a constant, so match on the count).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn shr_bytes(v: __m128i, n: usize) -> __m128i {
    // SAFETY: SSE2 is available (the intrinsics are safe on x86-64).
    match n {
        0 => v,
        1 => _mm_srli_si128(v, 1),
        2 => _mm_srli_si128(v, 2),
        3 => _mm_srli_si128(v, 3),
        4 => _mm_srli_si128(v, 4),
        5 => _mm_srli_si128(v, 5),
        6 => _mm_srli_si128(v, 6),
        7 => _mm_srli_si128(v, 7),
        8 => _mm_srli_si128(v, 8),
        9 => _mm_srli_si128(v, 9),
        10 => _mm_srli_si128(v, 10),
        11 => _mm_srli_si128(v, 11),
        12 => _mm_srli_si128(v, 12),
        13 => _mm_srli_si128(v, 13),
        14 => _mm_srli_si128(v, 14),
        15 => _mm_srli_si128(v, 15),
        _ => _mm_setzero_si128(),
    }
}

// ---------------------------------------------------------------------------
// pred16x16 SIMD
// ---------------------------------------------------------------------------

/// SSE2 `pred16x16_vertical` (asm `pred16x16_vertical_8`, `INIT_XMM sse`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred16x16_vertical_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range; 16 readable bytes at src-stride
    // and 16 writable bytes at each of the 16 rows.
    unsafe {
        let t = loadu16(base.wrapping_offset(src as isize - stride));
        for y in 0..16 {
            storeu16(base.wrapping_offset(src as isize + y as isize * stride), t);
        }
    }
}

/// SSE2 `pred16x16_horizontal` (asm `PRED16x16_H`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred16x16_horizontal_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range; one readable byte left of each
    // row and 16 writable bytes per row.
    unsafe {
        for y in 0..16 {
            let v = splat8(px(base, src, stride, -1, y as i64));
            storeu16(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// AVX2 `pred16x16_horizontal` (asm `PRED16x16_H`, `INIT_XMM avx2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn pred16x16_horizontal_avx2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: AVX2 is available; the caller validated the range.
    unsafe {
        for y in 0..16 {
            let b = px(base, src, stride, -1, y as i64);
            let v = _mm256_broadcastb_epi8(_mm_cvtsi32_si128(b as i32));
            storeu16(
                base.wrapping_offset(src as isize + y as isize * stride),
                _mm256_castsi256_si128(v),
            );
        }
    }
}

/// SSE2 `pred16x16_dc` (asm `PRED16x16_DC`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred16x16_dc_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut dc = 16i32;
        for i in 0..16 {
            dc += px(base, src, stride, -1, i as i64) as i32;
            dc += px(base, src, stride, i as i64, -1) as i32;
        }
        let v = splat8((dc >> 5) as u8);
        for y in 0..16 {
            storeu16(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred16x16_tm_vp8` (asm `pred16x16_tm_vp8_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred16x16_tm_vp8_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let lt = px(base, src, stride, -1, -1) as i32;
        let top = loadu16(base.wrapping_offset(src as isize - stride));
        let topw = _mm_unpacklo_epi8(top, _mm_setzero_si128());
        let tophi = _mm_unpackhi_epi8(top, _mm_setzero_si128());
        for y in 0..16 {
            let l = px(base, src, stride, -1, y as i64) as i32 - lt;
            let d = _mm_set1_epi16(l as i16);
            let lo = _mm_add_epi16(topw, d);
            let hi = _mm_add_epi16(tophi, d);
            let packed = _mm_packus_epi16(lo, hi);
            storeu16(base.wrapping_offset(src as isize + y as isize * stride), packed);
        }
    }
}

/// AVX2 `pred16x16_tm_vp8` (asm `pred16x16_tm_vp8_8`, `INIT_YMM avx2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn pred16x16_tm_vp8_avx2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: AVX2 is available; the caller validated the range.
    unsafe {
        let lt = px(base, src, stride, -1, -1) as i32;
        let top = loadu16(base.wrapping_offset(src as isize - stride));
        let topw = _mm256_cvtepu8_epi16(top);
        for y in 0..16 {
            let l = px(base, src, stride, -1, y as i64) as i32 - lt;
            let d = _mm256_set1_epi16(l as i16);
            let sum = _mm256_add_epi16(topw, d);
            let packed = _mm256_packus_epi16(sum, sum);
            let q = _mm256_permute4x64_epi64(packed, 0x08);
            storeu16(
                base.wrapping_offset(src as isize + y as isize * stride),
                _mm256_castsi256_si128(q),
            );
        }
    }
}

/// Shared body of the SSE2 `pred16x16_plane_{h264,rv40,svq3}` kernels
/// (asm `H264_PRED16x16_PLANE`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn pred16x16_plane_body(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    svq3: bool,
    rv40: bool,
) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let g = |x: i64, y: i64| px(base, src, stride, x, y) as i32;
        // The C walks src0 = src+7-stride and src1/src2 = src+8*stride-1 /
        // src+6*stride-1; the equivalent absolute-coordinate reads are used
        // here (identical values, no pointer walk).
        let mut h = g(8, -1) - g(6, -1);
        let mut v = g(-1, 8) - g(-1, 6);
        for k in 2..=8i32 {
            h += k * (g(7 + k as i64, -1) - g(7 - k as i64, -1));
            v += k * (g(-1, 7 + k as i64) - g(-1, 7 - k as i64));
        }
        if svq3 {
            h = (5 * (h / 4)) / 16;
            v = (5 * (v / 4)) / 16;
            std::mem::swap(&mut h, &mut v);
        } else if rv40 {
            h = (h + (h >> 2)) >> 4;
            v = (v + (v >> 2)) >> 4;
        } else {
            h = (5 * h + 32) >> 6;
            v = (5 * v + 32) >> 6;
        }
        let mut a = 16 * (g(-1, 15) + g(15, -1) + 1) - 7 * (v + h);
        let idx_lo = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
        let idx_hi = _mm_setr_epi16(8, 9, 10, 11, 12, 13, 14, 15);
        let h16 = _mm_set1_epi16(h as i16);
        for y in 0..16 {
            let bb = a;
            a += v;
            let b16 = _mm_set1_epi16(bb as i16);
            let lo = _mm_srai_epi16(_mm_add_epi16(b16, _mm_mullo_epi16(idx_lo, h16)), 5);
            let hi = _mm_srai_epi16(_mm_add_epi16(b16, _mm_mullo_epi16(idx_hi, h16)), 5);
            let packed = _mm_packus_epi16(lo, hi);
            storeu16(base.wrapping_offset(src as isize + y as isize * stride), packed);
        }
    }
}

/// SSE2 `pred16x16_plane` (H.264).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred16x16_plane_sse2(buf: &mut [u8], src: usize, stride: isize) {
    // SAFETY: the caller validated the range; SSE2 is available.
    unsafe { pred16x16_plane_body(buf, src, stride, false, false) }
}

/// SSE2 `pred16x16_plane_rv40`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred16x16_plane_rv40_sse2(buf: &mut [u8], src: usize, stride: isize) {
    // SAFETY: the caller validated the range; SSE2 is available.
    unsafe { pred16x16_plane_body(buf, src, stride, false, true) }
}

/// SSE2 `pred16x16_plane_svq3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred16x16_plane_svq3_sse2(buf: &mut [u8], src: usize, stride: isize) {
    // SAFETY: the caller validated the range; SSE2 is available.
    unsafe { pred16x16_plane_body(buf, src, stride, true, false) }
}

// ---------------------------------------------------------------------------
// pred8x8 SIMD
// ---------------------------------------------------------------------------

/// SSE2 `pred8x8_vertical` (asm `pred8x8_vertical_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8_vertical_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let t = loadl8(base.wrapping_offset(src as isize - stride));
        for y in 0..8 {
            storel8(base.wrapping_offset(src as isize + y as isize * stride), t);
        }
    }
}

/// SSE2 `pred8x8_horizontal` (asm `PRED8x8_H`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8_horizontal_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        for y in 0..8 {
            let v = splat8(px(base, src, stride, -1, y as i64));
            storel8(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// AVX2 `pred8x8_horizontal` (asm `PRED8x8_H`, `INIT_XMM avx2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn pred8x8_horizontal_avx2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: AVX2 is available; the caller validated the range.
    unsafe {
        for y in 0..8 {
            let b = px(base, src, stride, -1, y as i64);
            let v = _mm256_broadcastb_epi8(_mm_cvtsi32_si128(b as i32));
            storel8(
                base.wrapping_offset(src as isize + y as isize * stride),
                _mm256_castsi256_si128(v),
            );
        }
    }
}

/// SSE2 `pred8x8_top_dc` (asm `pred8x8_top_dc_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8_top_dc_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut dc0 = 2i32;
        let mut dc1 = 2i32;
        for i in 0..4 {
            dc0 += px(base, src, stride, i as i64, -1) as i32;
            dc1 += px(base, src, stride, 4 + i as i64, -1) as i32;
        }
        let v0 = splat8((dc0 >> 2) as u8);
        let v1 = splat8((dc1 >> 2) as u8);
        // [dc0 x4, dc1 x4] in the low 8 bytes (epi32 interleave of the two
        // splats; epi64 would put dc0 in all 8 low bytes).
        let row = _mm_unpacklo_epi32(v0, v1);
        for y in 0..8 {
            storel8(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred8x8_dc` (asm `pred8x8_dc_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8_dc_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut dc0 = 0i32;
        let mut dc1 = 0i32;
        let mut dc2 = 0i32;
        for i in 0..4 {
            dc0 += px(base, src, stride, -1, i as i64) as i32 + px(base, src, stride, i as i64, -1) as i32;
            dc1 += px(base, src, stride, 4 + i as i64, -1) as i32;
            dc2 += px(base, src, stride, -1, 4 + i as i64) as i32;
        }
        let s0 = splat8(((dc0 + 4) >> 3) as u8);
        let s1 = splat8(((dc1 + 2) >> 2) as u8);
        let s2 = splat8(((dc2 + 2) >> 2) as u8);
        let s3 = splat8(((dc1 + dc2 + 4) >> 3) as u8);
        // [s0 x4, s1 x4] / [s2 x4, s3 x4] in the low 8 bytes.
        let top = _mm_unpacklo_epi32(s0, s1);
        let bot = _mm_unpacklo_epi32(s2, s3);
        for y in 0..4 {
            storel8(base.wrapping_offset(src as isize + y as isize * stride), top);
        }
        for y in 4..8 {
            storel8(base.wrapping_offset(src as isize + y as isize * stride), bot);
        }
    }
}

/// SSE2 `pred8x8_dc_rv40` (asm `pred8x8_dc_rv40_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8_dc_rv40_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut dc = 8i32;
        for i in 0..4 {
            dc += px(base, src, stride, -1, i as i64) as i32 + px(base, src, stride, i as i64, -1) as i32;
            dc += px(base, src, stride, 4 + i as i64, -1) as i32;
            dc += px(base, src, stride, -1, 4 + i as i64) as i32;
        }
        let v = splat8((dc >> 4) as u8);
        for y in 0..8 {
            storel8(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred8x8_plane` (asm `H264_PRED8x8_PLANE`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8_plane_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut h = px(base, src, stride, 4, -1) as i32 - px(base, src, stride, 2, -1) as i32;
        let mut v = px(base, src, stride, -1, 4) as i32 - px(base, src, stride, -1, 2) as i32;
        for k in 2..=4i32 {
            h += k * (px(base, src, stride, 3 + k as i64, -1) as i32 - px(base, src, stride, 3 - k as i64, -1) as i32);
            v += k * (px(base, src, stride, -1, 3 + k as i64) as i32 - px(base, src, stride, -1, 3 - k as i64) as i32);
        }
        h = (17 * h + 16) >> 5;
        v = (17 * v + 16) >> 5;
        let mut a = 16 * (px(base, src, stride, -1, 7) as i32 + px(base, src, stride, 7, -1) as i32 + 1) - 3 * (v + h);
        let idx = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
        let h16 = _mm_set1_epi16(h as i16);
        for y in 0..8 {
            let bb = a;
            a += v;
            let val = _mm_srai_epi16(_mm_add_epi16(_mm_set1_epi16(bb as i16), _mm_mullo_epi16(idx, h16)), 5);
            let packed = _mm_packus_epi16(val, val);
            storel8(base.wrapping_offset(src as isize + y as isize * stride), packed);
        }
    }
}

/// SSE2 `pred8x8_tm_vp8` (asm `pred8x8_tm_vp8_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8_tm_vp8_sse2(buf: &mut [u8], src: usize, stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let lt = px(base, src, stride, -1, -1) as i32;
        let top = loadl8(base.wrapping_offset(src as isize - stride));
        let topw = _mm_unpacklo_epi8(top, _mm_setzero_si128());
        for y in 0..8 {
            let l = px(base, src, stride, -1, y as i64) as i32 - lt;
            let d = _mm_set1_epi16(l as i16);
            let sum = _mm_add_epi16(topw, d);
            let packed = _mm_packus_epi16(sum, sum);
            storel8(base.wrapping_offset(src as isize + y as isize * stride), packed);
        }
    }
}

/// Filtered `pred4x4` boundary: `t[0..8]`, `l[0..8]`, `lt`.
///
/// `topright` may be empty for kernels that do not read it (the `t[4..8]`
/// entries are then zero and unused).  Every buffer read uses `get` so the
/// loader never reads outside `buf` even for kernels that only use a subset
/// of the boundary (the dispatch validation covers exactly the bytes each
/// kernel consumes; the unused entries are zero).
#[inline]
fn p4x4_load(buf: &[u8], src: usize, topright: &[u8], stride: isize) -> ([i32; 8], [i32; 8], i32) {
    let g = |x: i64, y: i64| buf.get(off(src, stride, x, y)).copied().unwrap_or(0) as i32;
    let mut t = [0i32; 8];
    let mut l = [0i32; 8];
    for i in 0..4 {
        t[i] = g(i as i64, -1);
        t[i + 4] = topright.get(i).copied().unwrap_or(0) as i32;
        l[i] = g(-1, i as i64);
        l[i + 4] = g(-1, i as i64 + 4);
    }
    let lt = g(-1, -1);
    (t, l, lt)
}

/// Build a 4-byte vector from four pixel values (low dword).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn vec4(a: i32, b: i32, c: i32, d: i32) -> __m128i {
    // SAFETY: SSE2 is available (the intrinsic is safe on x86-64).
    _mm_setr_epi8(a as i8, b as i8, c as i8, d as i8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
}

/// Blend `avg2(a,b)` (mask 0xFF) with `lowpass(a,b,c)` (mask 0x00) per byte.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn blend_avg_lp(a: __m128i, b: __m128i, c: __m128i, avg_mask: __m128i) -> __m128i {
    // SAFETY: SSE2 is available.
    unsafe {
        let avgv = _mm_avg_epu8(a, b);
        let lpv = lowpass(a, b, c);
        _mm_or_si128(
            _mm_and_si128(avgv, avg_mask),
            _mm_andnot_si128(avg_mask, lpv),
        )
    }
}

/// 4-byte mask from a per-position `true` = average / `false` = low-pass.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn mask4(m: [bool; 4]) -> __m128i {
    // SAFETY: SSE2 is available (the intrinsic is safe on x86-64).
    _mm_setr_epi8(
        if m[0] { -1 } else { 0 },
        if m[1] { -1 } else { 0 },
        if m[2] { -1 } else { 0 },
        if m[3] { -1 } else { 0 },
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    )
}

// ---------------------------------------------------------------------------
// pred8x8l SIMD
// ---------------------------------------------------------------------------

/// SSE2 `pred8x8l_vertical` (asm `pred8x8l_vertical_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_vertical_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut tt = [0u8; 8];
        for i in 0..8 {
            tt[i] = t[i] as u8;
        }
        let v = loadl8(tt.as_ptr());
        for y in 0..8 {
            storel8(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred8x8l_horizontal` (asm `pred8x8l_horizontal_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_horizontal_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        for y in 0..8 {
            let v = splat8(l[y] as u8);
            storel8(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred8x8l_dc` (asm `pred8x8l_dc_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_dc_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut dc = 8i32;
        for i in 0..8 {
            dc += l[i] + t[i];
        }
        let v = splat8((dc >> 4) as u8);
        for y in 0..8 {
            storel8(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred8x8l_top_dc` (asm `pred8x8l_top_dc_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_top_dc_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut dc = 4i32;
        for i in 0..8 {
            dc += t[i];
        }
        let v = splat8((dc >> 3) as u8);
        for y in 0..8 {
            storel8(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred8x8l_down_left` (asm `pred8x8l_down_left_8`, `INIT_XMM sse2`).
///
/// The filtered top `t[0..16]` is low-pass filtered again; row `y` is the
/// 8-byte slice `L[y..y+8]` of the result.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_down_left_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut tt = [0u8; 20];
        for i in 0..16 {
            tt[i] = t[i] as u8;
        }
        tt[16] = t[15] as u8;
        tt[17] = t[15] as u8;
        tt[18] = t[15] as u8;
        tt[19] = t[15] as u8;
        let l = lowpass(
            loadu16(tt.as_ptr()),
            loadu16(tt.as_ptr().add(1)),
            loadu16(tt.as_ptr().add(2)),
        );
        for y in 0..8 {
            let row = shr_bytes(l, y);
            storel8(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred8x8l_down_right` (asm `pred8x8l_down_right_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_down_right_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        // W = [l7..l0, lt, t0..t7]; D[k] = lp3(W[k],W[k+1],W[k+2]).
        let mut w = [0u8; 20];
        for i in 0..8 {
            w[i] = l[7 - i] as u8;
        }
        w[8] = lt as u8;
        for i in 0..8 {
            w[9 + i] = t[i] as u8;
        }
        w[17] = t[7] as u8;
        w[18] = t[7] as u8;
        w[19] = t[7] as u8;
        let d = lowpass(
            loadu16(w.as_ptr()),
            loadu16(w.as_ptr().add(1)),
            loadu16(w.as_ptr().add(2)),
        );
        for y in 0..8 {
            let row = shr_bytes(d, 7 - y);
            storel8(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred8x8l_vertical_right` (asm `pred8x8l_vertical_right_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_vertical_right_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        // Warr = [l7..l0, lt, t0..t7]; P[2k]=avg2(Warr[15-k],Warr[16-k]),
        // P[2k+1]=lp3(Warr[14-k..16-k]), P[16+j]=lp3(Warr[6-j..8-j]).
        let mut w = [0u8; 20];
        for i in 0..8 {
            w[i] = l[7 - i] as u8;
        }
        w[8] = lt as u8;
        for i in 0..8 {
            w[9 + i] = t[i] as u8;
        }
        w[17] = t[7] as u8;
        w[18] = t[7] as u8;
        w[19] = t[7] as u8;
        let a = loadu16(w.as_ptr());
        let b = loadu16(w.as_ptr().add(1));
        let c = loadu16(w.as_ptr().add(2));
        let mut av = [0u8; 16];
        let mut lpv = [0u8; 16];
        storeu16(av.as_mut_ptr(), _mm_avg_epu8(a, b));
        storeu16(lpv.as_mut_ptr(), lowpass(a, b, c));
        let mut p = [0u8; 24];
        for k in 0..8 {
            p[2 * k] = av[15 - k];
            p[2 * k + 1] = lpv[14 - k];
        }
        for j in 0..7 {
            p[16 + j] = lpv[6 - j];
        }
        for y in 0..8 {
            let row = loadl8(p.as_ptr().add(2 * (7 - y)));
            storel8(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred8x8l_vertical_left` (asm `pred8x8l_vertical_left_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_vertical_left_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, _, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut tt = [0u8; 20];
        for i in 0..16 {
            tt[i] = t[i] as u8;
        }
        tt[16] = t[15] as u8;
        tt[17] = t[15] as u8;
        tt[18] = t[15] as u8;
        tt[19] = t[15] as u8;
        let a = loadu16(tt.as_ptr());
        let b = loadu16(tt.as_ptr().add(1));
        let c = loadu16(tt.as_ptr().add(2));
        let mut av = [0u8; 16];
        let mut lpv = [0u8; 16];
        storeu16(av.as_mut_ptr(), _mm_avg_epu8(a, b));
        storeu16(lpv.as_mut_ptr(), lowpass(a, b, c));
        for y in 0..8 {
            let row = if y % 2 == 0 {
                loadl8(av.as_ptr().add(y / 2))
            } else {
                loadl8(lpv.as_ptr().add((y - 1) / 2))
            };
            storel8(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred8x8l_horizontal_up` (asm `pred8x8l_horizontal_up_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_horizontal_up_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (_, l, _) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        // L = [l0..l7, l7..]; Q[2k]=avg2(L[k],L[k+1]), Q[2k+1]=lp3(...).
        let mut ll = [0u8; 20];
        for i in 0..8 {
            ll[i] = l[i] as u8;
        }
        ll[8..20].fill(l[7] as u8);
        let a = loadu16(ll.as_ptr());
        let b = loadu16(ll.as_ptr().add(1));
        let c = loadu16(ll.as_ptr().add(2));
        let mut av = [0u8; 16];
        let mut lpv = [0u8; 16];
        storeu16(av.as_mut_ptr(), _mm_avg_epu8(a, b));
        storeu16(lpv.as_mut_ptr(), lowpass(a, b, c));
        let mut q = [0u8; 24];
        for k in 0..8 {
            q[2 * k] = av[k];
            q[2 * k + 1] = lpv[k];
        }
        q[16..24].fill(l[7] as u8);
        for y in 0..8 {
            let row = loadl8(q.as_ptr().add(2 * y));
            storel8(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred8x8l_horizontal_down` (asm `PRED8x8L_HORIZONTAL_DOWN`, `INIT_XMM sse2`).
///
/// The 8 columns are contiguous slices of the average / low-pass sequences
/// over the filtered left column and top row; the matrix is assembled from
/// those sequences and stored column-wise.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred8x8l_horizontal_down_sse2(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (t, l, lt) = p8x8l_load(buf, src, has_topleft, has_topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        // AV[k] = avg2 over (lt,l0),(l0,l1),..,(l6,l7).  20 bytes so the
        // `loadu16` at offset 2 stays in bounds.
        let mut ll = [0u8; 20];
        ll[0] = lt as u8;
        for i in 0..8 {
            ll[1 + i] = l[i] as u8;
        }
        let mut av = [0u8; 16];
        let mut lpv = [0u8; 16];
        storeu16(
            av.as_mut_ptr(),
            _mm_avg_epu8(loadu16(ll.as_ptr()), loadu16(ll.as_ptr().add(1))),
        );
        storeu16(
            lpv.as_mut_ptr(),
            lowpass(
                loadu16(ll.as_ptr()),
                loadu16(ll.as_ptr().add(1)),
                loadu16(ll.as_ptr().add(2)),
            ),
        );
        // LP[0] = lp3(l0, lt, t0); LP[1..8] = lpv[0..7].
        let lp0 = lp3(l[0], lt, t[0]) as u8;
        // T[j] = lp3(t[j],t[j-1],t[j-2]) (T1..T6) from the reversed top.
        // 20 bytes so the `loadu16` at offset 2 stays in bounds.
        let mut tr = [0u8; 20];
        for i in 0..7 {
            tr[i] = t[6 - i] as u8;
        }
        tr[7] = lt as u8;
        let mut tv = [0u8; 16];
        storeu16(
            tv.as_mut_ptr(),
            lowpass(
                loadu16(tr.as_ptr()),
                loadu16(tr.as_ptr().add(1)),
                loadu16(tr.as_ptr().add(2)),
            ),
        );
        let (t1, t2, t3, t4, t5, t6) = (tv[5], tv[4], tv[3], tv[2], tv[1], tv[0]);
        let cols: [[u8; 8]; 8] = [
            [av[0], av[1], av[2], av[3], av[4], av[5], av[6], av[7]],
            [lp0, lpv[0], lpv[1], lpv[2], lpv[3], lpv[4], lpv[5], lpv[6]],
            [t1, av[0], av[1], av[2], av[3], av[4], av[5], av[6]],
            [t2, lp0, lpv[0], lpv[1], lpv[2], lpv[3], lpv[4], lpv[5]],
            [t3, t1, av[0], av[1], av[2], av[3], av[4], av[5]],
            [t4, t2, lp0, lpv[0], lpv[1], lpv[2], lpv[3], lpv[4]],
            [t5, t3, t1, av[0], av[1], av[2], av[3], av[4]],
            [t6, t4, t2, lp0, lpv[0], lpv[1], lpv[2], lpv[3]],
        ];
        for x in 0..8 {
            for y in 0..8 {
                *base.wrapping_offset(src as isize + x as isize + y as isize * stride) = cols[x][y];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// pred4x4 SIMD
// ---------------------------------------------------------------------------

/// SSE2 `pred4x4_vertical` (C `AV_RN4PA` / `AV_WN4PA`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_vertical_sse2(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let t = _mm_cvtsi32_si128((base.wrapping_offset(src as isize - stride) as *const i32).read_unaligned());
        for y in 0..4 {
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), t);
        }
    }
}

/// SSE2 `pred4x4_horizontal` (C `PIXEL_SPLAT_X4`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_horizontal_sse2(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        for y in 0..4 {
            let v = splat8(px(base, src, stride, -1, y as i64));
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred4x4_dc` (asm `pred4x4_dc_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_dc_sse2(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (t, l, _) = p4x4_load(buf, src, topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut dc = 4i32;
        for i in 0..4 {
            dc += t[i] + l[i];
        }
        let v = splat8((dc >> 3) as u8);
        for y in 0..4 {
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred4x4_tm_vp8` (asm `pred4x4_tm_vp8_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_tm_vp8_sse2(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let lt = px(base, src, stride, -1, -1) as i32;
        for y in 0..4 {
            let l = px(base, src, stride, -1, y as i64) as i32 - lt;
            let mut row = [0u8; 4];
            for x in 0..4 {
                let t = px(base, src, stride, x as i64, -1) as i32;
                row[x] = clip_u8(l + t);
            }
            let v = _mm_cvtsi32_si128(i32::from_le_bytes(row));
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred4x4_vertical_vp8` (asm `pred4x4_vertical_vp8_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_vertical_vp8_sse2(
    buf: &mut [u8],
    src: usize,
    topright: &[u8],
    stride: isize,
) {
    let (t, _, lt) = p4x4_load(buf, src, topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let v = vec4(
            lp3(lt, t[0], t[1]) as i32,
            lp3(t[0], t[1], t[2]) as i32,
            lp3(t[1], t[2], t[3]) as i32,
            lp3(t[2], t[3], t[4]) as i32,
        );
        for y in 0..4 {
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), v);
        }
    }
}

/// SSE2 `pred4x4_down_left` (asm `pred4x4_down_left_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_down_left_sse2(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (t, _, _) = p4x4_load(buf, src, topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut tt = [0u8; 20];
        for i in 0..8 {
            tt[i] = t[i] as u8;
        }
        tt[8..20].fill(t[7] as u8);
        let l = lowpass(
            loadu16(tt.as_ptr()),
            loadu16(tt.as_ptr().add(1)),
            loadu16(tt.as_ptr().add(2)),
        );
        for y in 0..4 {
            let row = shr_bytes(l, y);
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred4x4_vertical_left` (asm `pred4x4_vertical_left_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_vertical_left_sse2(
    buf: &mut [u8],
    src: usize,
    topright: &[u8],
    stride: isize,
) {
    let (t, _, _) = p4x4_load(buf, src, topright, stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut tt = [0u8; 20];
        for i in 0..8 {
            tt[i] = t[i] as u8;
        }
        tt[8..20].fill(t[7] as u8);
        let a = loadu16(tt.as_ptr());
        let b = loadu16(tt.as_ptr().add(1));
        let c = loadu16(tt.as_ptr().add(2));
        // 20 bytes so the `loadu16` at offset 1 (y = 2) stays in bounds.
        let mut av = [0u8; 20];
        let mut lpv = [0u8; 20];
        storeu16(av.as_mut_ptr(), _mm_avg_epu8(a, b));
        storeu16(lpv.as_mut_ptr(), lowpass(a, b, c));
        for y in 0..4 {
            let row = if y % 2 == 0 {
                loadu16(av.as_ptr().add(y / 2))
            } else {
                loadu16(lpv.as_ptr().add((y - 1) / 2))
            };
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred4x4_horizontal_up` (asm `pred4x4_horizontal_up_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_horizontal_up_sse2(
    buf: &mut [u8],
    src: usize,
    _topright: &[u8],
    stride: isize,
) {
    let (_, l, _) = p4x4_load(buf, src, &[], stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let mut ll = [0u8; 20];
        for i in 0..4 {
            ll[i] = l[i] as u8;
        }
        ll[4..20].fill(l[3] as u8);
        let a = loadu16(ll.as_ptr());
        let b = loadu16(ll.as_ptr().add(1));
        let c = loadu16(ll.as_ptr().add(2));
        let mut av = [0u8; 16];
        let mut lpv = [0u8; 16];
        storeu16(av.as_mut_ptr(), _mm_avg_epu8(a, b));
        storeu16(lpv.as_mut_ptr(), lowpass(a, b, c));
        let mut q = [0u8; 12];
        for k in 0..4 {
            q[2 * k] = av[k];
            q[2 * k + 1] = lpv[k];
        }
        q[8..12].fill(l[3] as u8);
        for y in 0..4 {
            let row = _mm_cvtsi32_si128(i32::from_le_bytes([q[2 * y], q[2 * y + 1], q[2 * y + 2], q[2 * y + 3]]));
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred4x4_down_right` (asm `pred4x4_down_right_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_down_right_sse2(buf: &mut [u8], src: usize, _topright: &[u8], stride: isize) {
    let (_, l, lt) = p4x4_load(buf, src, &[], stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let t = [
            px(base, src, stride, 0, -1) as i32,
            px(base, src, stride, 1, -1) as i32,
            px(base, src, stride, 2, -1) as i32,
            px(base, src, stride, 3, -1) as i32,
        ];
        // W = [l3,l2,l1,l0,lt,t0..t3]; D[k] = lp3(W[k],W[k+1],W[k+2]).
        let mut w = [0u8; 20];
        for i in 0..4 {
            w[i] = l[3 - i] as u8;
        }
        w[4] = lt as u8;
        for i in 0..4 {
            w[5 + i] = t[i] as u8;
        }
        w[9..20].fill(t[3] as u8);
        let d = lowpass(
            loadu16(w.as_ptr()),
            loadu16(w.as_ptr().add(1)),
            loadu16(w.as_ptr().add(2)),
        );
        for y in 0..4 {
            let row = shr_bytes(d, 3 - y);
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred4x4_vertical_right` (asm `pred4x4_vertical_right_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_vertical_right_sse2(
    buf: &mut [u8],
    src: usize,
    _topright: &[u8],
    stride: isize,
) {
    let (_, l, lt) = p4x4_load(buf, src, &[], stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let t = [
            px(base, src, stride, 0, -1) as i32,
            px(base, src, stride, 1, -1) as i32,
            px(base, src, stride, 2, -1) as i32,
            px(base, src, stride, 3, -1) as i32,
        ];
        let r0 = _mm_avg_epu8(vec4(lt, t[0], t[1], t[2]), vec4(t[0], t[1], t[2], t[3]));
        let r1 = lowpass(
            vec4(l[0], lt, t[0], t[1]),
            vec4(lt, t[0], t[1], t[2]),
            vec4(t[0], t[1], t[2], t[3]),
        );
        // Row 2 = [lp3(lt,l0,l1), avg2(lt,t0), avg2(t0,t1), avg2(t1,t2)].
        let r2 = blend_avg_lp(
            vec4(lt, lt, t[0], t[1]),
            vec4(l[0], t[0], t[1], t[2]),
            vec4(l[1], 0, 0, 0),
            mask4([false, true, true, true]),
        );
        let r3 = lowpass(
            vec4(l[0], l[0], lt, t[0]),
            vec4(l[1], lt, t[0], t[1]),
            vec4(l[2], t[0], t[1], t[2]),
        );
        for (y, row) in [r0, r1, r2, r3].into_iter().enumerate() {
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

/// SSE2 `pred4x4_horizontal_down` (asm `pred4x4_horizontal_down_8`, `INIT_XMM sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pred4x4_horizontal_down_sse2(
    buf: &mut [u8],
    src: usize,
    _topright: &[u8],
    stride: isize,
) {
    let (_, l, lt) = p4x4_load(buf, src, &[], stride);
    let base = buf.as_mut_ptr();
    // SAFETY: the caller validated the range.
    unsafe {
        let t = [
            px(base, src, stride, 0, -1) as i32,
            px(base, src, stride, 1, -1) as i32,
            px(base, src, stride, 2, -1) as i32,
            px(base, src, stride, 3, -1) as i32,
        ];
        let m = mask4([true, false, false, false]);
        let m2 = mask4([true, false, true, false]);
        let r0 = blend_avg_lp(vec4(lt, l[0], lt, t[0]), vec4(l[0], lt, t[0], t[1]), vec4(0, t[0], t[1], t[2]), m);
        let r1 = blend_avg_lp(vec4(l[0], lt, lt, l[0]), vec4(l[1], l[0], l[0], lt), vec4(0, l[1], 0, t[0]), m2);
        let r2 = blend_avg_lp(vec4(l[1], l[0], l[0], lt), vec4(l[2], l[1], l[1], l[0]), vec4(0, l[2], 0, l[1]), m2);
        let r3 = blend_avg_lp(vec4(l[2], l[1], l[1], l[0]), vec4(l[3], l[2], l[2], l[1]), vec4(0, l[3], 0, l[2]), m2);
        for (y, row) in [r0, r1, r2, r3].into_iter().enumerate() {
            storeu32(base.wrapping_offset(src as isize + y as isize * stride), row);
        }
    }
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

/// Assert that the inclusive byte range `[lo, hi]` lies inside a buffer of
/// `len` bytes.
fn validate_range(len: usize, lo: i64, hi: i64, what: &str) {
    assert!(lo >= 0, "{what}: access below buffer (offset {lo})");
    assert!(
        hi < i64::try_from(len).unwrap_or(i64::MAX),
        "{what}: access past buffer (offset {hi}, len {len})"
    );
}

/// Union of two inclusive ranges.
#[inline]
#[must_use]
fn union(a: (i64, i64), b: (i64, i64)) -> (i64, i64) {
    (a.0.min(b.0), a.1.max(b.1))
}

/// Inclusive byte range written by a `w` x `h` block at `src`.
#[inline]
#[must_use]
fn block_span(src: usize, stride: isize, w: usize, h: usize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    let w = i64::try_from(w).unwrap_or(i64::MAX);
    let h = i64::try_from(h).unwrap_or(i64::MAX);
    let row0 = b.min(b + (h - 1) * s);
    let row1 = b.max(b + (h - 1) * s);
    (row0, row1 + w - 1)
}

/// Inclusive byte range read by the `w`-byte top row at `src - stride`.
#[inline]
#[must_use]
fn span_top(src: usize, stride: isize, w: usize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    let w = i64::try_from(w).unwrap_or(i64::MAX);
    (b - s, b - s + w - 1)
}

/// Inclusive byte range read by the `h`-byte left column at `src - 1`.
#[inline]
#[must_use]
fn span_left(src: usize, stride: isize, h: usize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    let h = i64::try_from(h).unwrap_or(i64::MAX);
    let lo = b - 1 + (h - 1).min(0) * s;
    let hi = b - 1 + (h - 1).max(0) * s;
    (lo, hi)
}

/// Inclusive byte range of the top-left pixel `src[-1 - stride]`.
#[inline]
#[must_use]
fn span_lt(src: usize, stride: isize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    (b - 1 - s, b - 1 - s)
}

/// Inclusive byte range of the `pred8x8l` top-right pixels
/// `src[8 - stride .. 15 - stride]`.
#[inline]
#[must_use]
fn span_topright8(src: usize, stride: isize) -> (i64, i64) {
    let s = stride as i64;
    let b = src as i64;
    (b + 8 - s, b + 15 - s)
}

/// Validate a `pred4x4` topright slice (4 readable bytes).
fn validate_topright(topright: &[u8], what: &str) {
    assert!(
        topright.len() >= 4,
        "{what}: topright must have at least 4 bytes (got {})",
        topright.len()
    );
}

/// Runtime dispatch: SSE2 (and AVX2 where noted) with scalar fallback.
///
/// `stride == 0` always uses the scalar reference (the vector kernels, like
/// the upstream asm, cannot reproduce the C sequential read-modify-write
/// order when every row aliases the same bytes).
#[cfg(target_arch = "x86_64")]
#[inline]
fn use_sse2() -> bool {
    has_sse2()
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn use_avx2() -> bool {
    has_avx2() && std::is_x86_feature_detected!("avx2")
}

// ---------------------------------------------------------------------------
// pred4x4 dispatch
// ---------------------------------------------------------------------------

/// Dispatched `pred4x4_vertical`.
pub fn pred4x4_vertical(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_top(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_vertical");
    if stride == 0 {
        pred4x4_vertical_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred4x4_vertical_sse2(buf, src, topright, stride) };
        return;
    }
    let _ = topright;
    pred4x4_vertical_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_horizontal`.
pub fn pred4x4_horizontal(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_left(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_horizontal");
    if stride == 0 {
        pred4x4_horizontal_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred4x4_horizontal_sse2(buf, src, topright, stride) };
        return;
    }
    let _ = topright;
    pred4x4_horizontal_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_dc`.
pub fn pred4x4_dc(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_left(src, stride, 4),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_dc");
    if stride == 0 {
        pred4x4_dc_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred4x4_dc_sse2(buf, src, topright, stride) };
        return;
    }
    let _ = topright;
    pred4x4_dc_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_left_dc` (C-only upstream).
pub fn pred4x4_left_dc(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_left(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_left_dc");
    let _ = topright;
    pred4x4_left_dc_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_top_dc` (C-only upstream).
pub fn pred4x4_top_dc(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_top(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_top_dc");
    let _ = topright;
    pred4x4_top_dc_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_128_dc` (C-only upstream).
pub fn pred4x4_128_dc(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = block_span(src, stride, 4, 4);
    validate_range(buf.len(), lo, hi, "pred4x4_128_dc");
    let _ = topright;
    pred4x4_128_dc_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_127_dc`.
pub fn pred4x4_127_dc(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = block_span(src, stride, 4, 4);
    validate_range(buf.len(), lo, hi, "pred4x4_127_dc");
    let _ = (topright, stride);
    pred4x4_127_dc_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_129_dc`.
pub fn pred4x4_129_dc(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = block_span(src, stride, 4, 4);
    validate_range(buf.len(), lo, hi, "pred4x4_129_dc");
    let _ = (topright, stride);
    pred4x4_129_dc_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_down_right`.
pub fn pred4x4_down_right(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
            span_left(src, stride, 4),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_down_right");
    if stride == 0 {
        pred4x4_down_right_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred4x4_down_right_sse2(buf, src, topright, stride) };
        return;
    }
    let _ = topright;
    pred4x4_down_right_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_down_left`.
pub fn pred4x4_down_left(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_down_left");
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_top(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_down_left");
    if stride == 0 {
        pred4x4_down_left_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available, topright has 4 bytes and the range was
        // validated above.
        unsafe { pred4x4_down_left_sse2(buf, src, topright, stride) };
        return;
    }
    pred4x4_down_left_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_vertical_right`.
pub fn pred4x4_vertical_right(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
            span_left(src, stride, 4),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_vertical_right");
    if stride == 0 {
        pred4x4_vertical_right_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred4x4_vertical_right_sse2(buf, src, topright, stride) };
        return;
    }
    let _ = topright;
    pred4x4_vertical_right_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_vertical_left`.
pub fn pred4x4_vertical_left(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_vertical_left");
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_top(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_vertical_left");
    if stride == 0 {
        pred4x4_vertical_left_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available, topright has 4 bytes and the range was
        // validated above.
        unsafe { pred4x4_vertical_left_sse2(buf, src, topright, stride) };
        return;
    }
    pred4x4_vertical_left_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_horizontal_up`.
pub fn pred4x4_horizontal_up(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_left(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_horizontal_up");
    if stride == 0 {
        pred4x4_horizontal_up_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred4x4_horizontal_up_sse2(buf, src, topright, stride) };
        return;
    }
    let _ = topright;
    pred4x4_horizontal_up_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_horizontal_down`.
pub fn pred4x4_horizontal_down(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
            span_left(src, stride, 4),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_horizontal_down");
    if stride == 0 {
        pred4x4_horizontal_down_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred4x4_horizontal_down_sse2(buf, src, topright, stride) };
        return;
    }
    let _ = topright;
    pred4x4_horizontal_down_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_tm_vp8`.
pub fn pred4x4_tm_vp8(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
            span_left(src, stride, 4),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_tm_vp8");
    if stride == 0 {
        pred4x4_tm_vp8_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred4x4_tm_vp8_sse2(buf, src, topright, stride) };
        return;
    }
    let _ = topright;
    pred4x4_tm_vp8_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_vertical_vp8`.
pub fn pred4x4_vertical_vp8(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_vertical_vp8");
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_vertical_vp8");
    if stride == 0 {
        pred4x4_vertical_vp8_scalar(buf, src, topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available, topright has 4 bytes and the range was
        // validated above.
        unsafe { pred4x4_vertical_vp8_sse2(buf, src, topright, stride) };
        return;
    }
    pred4x4_vertical_vp8_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_horizontal_vp8` (C-only upstream).
pub fn pred4x4_horizontal_vp8(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_left(src, stride, 4)),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_horizontal_vp8");
    let _ = topright;
    pred4x4_horizontal_vp8_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_vertical_left_vp8` (C-only upstream).
pub fn pred4x4_vertical_left_vp8(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_vertical_left_vp8");
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_top(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_vertical_left_vp8");
    pred4x4_vertical_left_vp8_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_down_left_svq3`.
pub fn pred4x4_down_left_svq3(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_left(src, stride, 4),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_down_left_svq3");
    let _ = (topright, stride);
    pred4x4_down_left_svq3_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_down_left_rv40` (C-only upstream).
pub fn pred4x4_down_left_rv40(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_down_left_rv40");
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_left(src, stride, 8),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_down_left_rv40");
    pred4x4_down_left_rv40_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_down_left_rv40_nodown`.
pub fn pred4x4_down_left_rv40_nodown(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_down_left_rv40_nodown");
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_left(src, stride, 4),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_down_left_rv40_nodown");
    let _ = (topright, stride);
    pred4x4_down_left_rv40_nodown_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_vertical_left_rv40`.
pub fn pred4x4_vertical_left_rv40(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_vertical_left_rv40");
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_left(src, stride, 5),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_vertical_left_rv40");
    let _ = (topright, stride);
    pred4x4_vertical_left_rv40_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_vertical_left_rv40_nodown`.
pub fn pred4x4_vertical_left_rv40_nodown(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_vertical_left_rv40_nodown");
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_left(src, stride, 4),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_vertical_left_rv40_nodown");
    let _ = (topright, stride);
    pred4x4_vertical_left_rv40_nodown_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_horizontal_up_rv40` (C-only upstream).
pub fn pred4x4_horizontal_up_rv40(buf: &mut [u8], src: usize, topright: &[u8], stride: isize) {
    validate_topright(topright, "pred4x4_horizontal_up_rv40");
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_left(src, stride, 8),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_horizontal_up_rv40");
    pred4x4_horizontal_up_rv40_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_horizontal_up_rv40_nodown`.
pub fn pred4x4_horizontal_up_rv40_nodown(
    buf: &mut [u8],
    src: usize,
    topright: &[u8],
    stride: isize,
) {
    validate_topright(topright, "pred4x4_horizontal_up_rv40_nodown");
    let (lo, hi) = union(
        union(block_span(src, stride, 4, 4), span_top(src, stride, 4)),
        span_left(src, stride, 4),
    );
    validate_range(buf.len(), lo, hi, "pred4x4_horizontal_up_rv40_nodown");
    let _ = (topright, stride);
    pred4x4_horizontal_up_rv40_nodown_scalar(buf, src, topright, stride);
}

/// Dispatched `pred4x4_vertical_add` (C-only upstream).
pub fn pred4x4_vertical_add(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    assert!(block.len() >= 16, "pred4x4_vertical_add: block must have 16 i16");
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_top(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_vertical_add");
    pred4x4_vertical_add_scalar(buf, src, block, stride);
}

/// Dispatched `pred4x4_horizontal_add` (C-only upstream).
pub fn pred4x4_horizontal_add(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    assert!(block.len() >= 16, "pred4x4_horizontal_add: block must have 16 i16");
    let (lo, hi) = union(block_span(src, stride, 4, 4), span_left(src, stride, 4));
    validate_range(buf.len(), lo, hi, "pred4x4_horizontal_add");
    pred4x4_horizontal_add_scalar(buf, src, block, stride);
}

// ---------------------------------------------------------------------------
// pred8x8l dispatch
// ---------------------------------------------------------------------------

/// Dispatched `pred8x8l_vertical`.
pub fn pred8x8l_vertical(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_vertical");
    if stride == 0 {
        pred8x8l_vertical_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_vertical_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_vertical_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_horizontal`.
pub fn pred8x8l_horizontal(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_left(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_horizontal");
    if stride == 0 {
        pred8x8l_horizontal_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_horizontal_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_horizontal_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_dc`.
pub fn pred8x8l_dc(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(
        union(block_span(src, stride, 8, 8), span_top(src, stride, 8)),
        span_left(src, stride, 8),
    );
    validate_range(buf.len(), lo, hi, "pred8x8l_dc");
    if stride == 0 {
        pred8x8l_dc_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_dc_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_dc_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_left_dc` (C-only upstream).
pub fn pred8x8l_left_dc(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_left(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_left_dc");
    pred8x8l_left_dc_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_top_dc`.
pub fn pred8x8l_top_dc(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_top_dc");
    if stride == 0 {
        pred8x8l_top_dc_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_top_dc_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_top_dc_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_128_dc` (C-only upstream).
pub fn pred8x8l_128_dc(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = block_span(src, stride, 8, 8);
    validate_range(buf.len(), lo, hi, "pred8x8l_128_dc");
    pred8x8l_128_dc_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_down_left`.
pub fn pred8x8l_down_left(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let mut span = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    if has_topright {
        span = union(span, span_topright8(src, stride));
    }
    validate_range(buf.len(), span.0, span.1, "pred8x8l_down_left");
    if stride == 0 {
        pred8x8l_down_left_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_down_left_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_down_left_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_down_right`.
pub fn pred8x8l_down_right(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 8, 8), span_top(src, stride, 8)),
            span_left(src, stride, 8),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred8x8l_down_right");
    if stride == 0 {
        pred8x8l_down_right_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_down_right_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_down_right_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_vertical_right`.
pub fn pred8x8l_vertical_right(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 8, 8), span_top(src, stride, 8)),
            span_left(src, stride, 8),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred8x8l_vertical_right");
    if stride == 0 {
        pred8x8l_vertical_right_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_vertical_right_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_vertical_right_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_vertical_left`.
pub fn pred8x8l_vertical_left(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let mut span = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    if has_topright {
        span = union(span, span_topright8(src, stride));
    }
    validate_range(buf.len(), span.0, span.1, "pred8x8l_vertical_left");
    if stride == 0 {
        pred8x8l_vertical_left_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_vertical_left_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_vertical_left_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_horizontal_up`.
pub fn pred8x8l_horizontal_up(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_left(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_horizontal_up");
    if stride == 0 {
        pred8x8l_horizontal_up_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_horizontal_up_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_horizontal_up_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_horizontal_down`.
pub fn pred8x8l_horizontal_down(
    buf: &mut [u8],
    src: usize,
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 8, 8), span_top(src, stride, 8)),
            span_left(src, stride, 8),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred8x8l_horizontal_down");
    if stride == 0 {
        pred8x8l_horizontal_down_scalar(buf, src, has_topleft, has_topright, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8l_horizontal_down_sse2(buf, src, has_topleft, has_topright, stride) };
        return;
    }
    pred8x8l_horizontal_down_scalar(buf, src, has_topleft, has_topright, stride);
}

/// Validate one 4x4 residual sub-block at `s` (top or left read).
fn validate_sub4(buf_len: usize, s: usize, stride: isize, top: bool, what: &str) {
    let (lo, hi) = if top {
        union(block_span(s, stride, 4, 4), span_top(s, stride, 4))
    } else {
        union(block_span(s, stride, 4, 4), span_left(s, stride, 4))
    };
    validate_range(buf_len, lo, hi, what);
}

/// Dispatched `pred8x8l_vertical_add` (C-only upstream).
pub fn pred8x8l_vertical_add(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    assert!(block.len() >= 64, "pred8x8l_vertical_add: block must have 64 i16");
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_vertical_add");
    pred8x8l_vertical_add_scalar(buf, src, block, stride);
}

/// Dispatched `pred8x8l_horizontal_add` (C-only upstream).
pub fn pred8x8l_horizontal_add(buf: &mut [u8], src: usize, block: &mut [i16], stride: isize) {
    assert!(block.len() >= 64, "pred8x8l_horizontal_add: block must have 64 i16");
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_left(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_horizontal_add");
    pred8x8l_horizontal_add_scalar(buf, src, block, stride);
}

/// Dispatched `pred8x8l_vertical_filter_add` (C-only upstream).
pub fn pred8x8l_vertical_filter_add(
    buf: &mut [u8],
    src: usize,
    block: &mut [i16],
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    assert!(
        block.len() >= 64,
        "pred8x8l_vertical_filter_add: block must have 64 i16"
    );
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_vertical_filter_add");
    pred8x8l_vertical_filter_add_scalar(buf, src, block, has_topleft, has_topright, stride);
}

/// Dispatched `pred8x8l_horizontal_filter_add` (C-only upstream).
pub fn pred8x8l_horizontal_filter_add(
    buf: &mut [u8],
    src: usize,
    block: &mut [i16],
    has_topleft: bool,
    has_topright: bool,
    stride: isize,
) {
    assert!(
        block.len() >= 64,
        "pred8x8l_horizontal_filter_add: block must have 64 i16"
    );
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_left(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8l_horizontal_filter_add");
    pred8x8l_horizontal_filter_add_scalar(buf, src, block, has_topleft, has_topright, stride);
}

// ---------------------------------------------------------------------------
// pred8x8 dispatch
// ---------------------------------------------------------------------------

/// Dispatched `pred8x8_vertical`.
pub fn pred8x8_vertical(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8_vertical");
    if stride == 0 {
        pred8x8_vertical_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8_vertical_sse2(buf, src, stride) };
        return;
    }
    pred8x8_vertical_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_horizontal`.
pub fn pred8x8_horizontal(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_left(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8_horizontal");
    if stride == 0 {
        pred8x8_horizontal_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2() {
            // SAFETY: AVX2 is available and the range was validated above.
            unsafe { pred8x8_horizontal_avx2(buf, src, stride) };
            return;
        }
        if use_sse2() {
            // SAFETY: SSE2 is available and the range was validated above.
            unsafe { pred8x8_horizontal_sse2(buf, src, stride) };
            return;
        }
    }
    pred8x8_horizontal_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_dc`.
pub fn pred8x8_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 8, 8), span_top(src, stride, 8)),
        span_left(src, stride, 8),
    );
    validate_range(buf.len(), lo, hi, "pred8x8_dc");
    if stride == 0 {
        pred8x8_dc_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8_dc_sse2(buf, src, stride) };
        return;
    }
    pred8x8_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_left_dc` (C-only upstream).
pub fn pred8x8_left_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_left(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8_left_dc");
    pred8x8_left_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_top_dc`.
pub fn pred8x8_top_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8_top_dc");
    if stride == 0 {
        pred8x8_top_dc_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8_top_dc_sse2(buf, src, stride) };
        return;
    }
    pred8x8_top_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_128_dc` (C-only upstream).
pub fn pred8x8_128_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = block_span(src, stride, 8, 8);
    validate_range(buf.len(), lo, hi, "pred8x8_128_dc");
    pred8x8_128_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_127_dc` (C-only upstream).
pub fn pred8x8_127_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = block_span(src, stride, 8, 8);
    validate_range(buf.len(), lo, hi, "pred8x8_127_dc");
    pred8x8_127_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_129_dc` (C-only upstream).
pub fn pred8x8_129_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = block_span(src, stride, 8, 8);
    validate_range(buf.len(), lo, hi, "pred8x8_129_dc");
    pred8x8_129_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_plane`.
pub fn pred8x8_plane(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 8, 8), span_top(src, stride, 8)),
        span_left(src, stride, 8),
    );
    validate_range(buf.len(), lo, hi, "pred8x8_plane");
    if stride == 0 {
        pred8x8_plane_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8_plane_sse2(buf, src, stride) };
        return;
    }
    pred8x8_plane_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_tm_vp8`.
pub fn pred8x8_tm_vp8(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 8, 8), span_top(src, stride, 8)),
            span_left(src, stride, 8),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred8x8_tm_vp8");
    if stride == 0 {
        pred8x8_tm_vp8_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8_tm_vp8_sse2(buf, src, stride) };
        return;
    }
    pred8x8_tm_vp8_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_dc_rv40`.
pub fn pred8x8_dc_rv40(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 8, 8), span_top(src, stride, 8)),
        span_left(src, stride, 8),
    );
    validate_range(buf.len(), lo, hi, "pred8x8_dc_rv40");
    if stride == 0 {
        pred8x8_dc_rv40_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred8x8_dc_rv40_sse2(buf, src, stride) };
        return;
    }
    pred8x8_dc_rv40_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_left_dc_rv40` (C-only upstream).
pub fn pred8x8_left_dc_rv40(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_left(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8_left_dc_rv40");
    pred8x8_left_dc_rv40_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_top_dc_rv40` (C-only upstream).
pub fn pred8x8_top_dc_rv40(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 8), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x8_top_dc_rv40");
    pred8x8_top_dc_rv40_scalar(buf, src, stride);
}

/// Dispatched `pred8x8_mad_cow_dc_l0t` (top_dc then 4x4 dc).
pub fn pred8x8_mad_cow_dc_l0t(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_top_dc(buf, src, stride);
    pred4x4_dc(buf, src, &[], stride);
}

/// Dispatched `pred8x8_mad_cow_dc_0lt` (dc then 4x4 top_dc).
pub fn pred8x8_mad_cow_dc_0lt(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_dc(buf, src, stride);
    pred4x4_top_dc(buf, src, &[], stride);
}

/// Dispatched `pred8x8_mad_cow_dc_l00` (left_dc then 128_dc on the bottom).
pub fn pred8x8_mad_cow_dc_l00(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_left_dc(buf, src, stride);
    let b = off(src, stride, 0, 4);
    pred4x4_128_dc(buf, b, &[], stride);
    pred4x4_128_dc(buf, b + 4, &[], stride);
}

/// Dispatched `pred8x8_mad_cow_dc_0l0` (left_dc then 128_dc on the top-left).
pub fn pred8x8_mad_cow_dc_0l0(buf: &mut [u8], src: usize, stride: isize) {
    pred8x8_left_dc(buf, src, stride);
    pred4x4_128_dc(buf, src, &[], stride);
    pred4x4_128_dc(buf, src + 4, &[], stride);
}

/// Dispatched `pred8x8_vertical_add` (C-only upstream).
pub fn pred8x8_vertical_add(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    assert!(block.len() >= 64, "pred8x8_vertical_add: block must have 64 i16");
    assert!(
        block_offset.len() >= 4,
        "pred8x8_vertical_add: block_offset must have 4 entries"
    );
    for i in 0..4 {
        let s = src as i64 + block_offset[i] as i64;
        assert!(s >= 0, "pred8x8_vertical_add: negative block offset");
        validate_sub4(buf.len(), s as usize, stride, true, "pred8x8_vertical_add");
    }
    pred8x8_vertical_add_scalar(buf, src, block_offset, block, stride);
}

/// Dispatched `pred8x8_horizontal_add` (C-only upstream).
pub fn pred8x8_horizontal_add(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    assert!(block.len() >= 64, "pred8x8_horizontal_add: block must have 64 i16");
    assert!(
        block_offset.len() >= 4,
        "pred8x8_horizontal_add: block_offset must have 4 entries"
    );
    for i in 0..4 {
        let s = src as i64 + block_offset[i] as i64;
        assert!(s >= 0, "pred8x8_horizontal_add: negative block offset");
        validate_sub4(buf.len(), s as usize, stride, false, "pred8x8_horizontal_add");
    }
    pred8x8_horizontal_add_scalar(buf, src, block_offset, block, stride);
}

// ---------------------------------------------------------------------------
// pred8x16 dispatch (C-only upstream; chroma_format_idc > 1)
// ---------------------------------------------------------------------------

/// Dispatched `pred8x16_vertical`.
pub fn pred8x16_vertical(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 16), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x16_vertical");
    pred8x16_vertical_scalar(buf, src, stride);
}

/// Dispatched `pred8x16_horizontal`.
pub fn pred8x16_horizontal(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 16), span_left(src, stride, 16));
    validate_range(buf.len(), lo, hi, "pred8x16_horizontal");
    pred8x16_horizontal_scalar(buf, src, stride);
}

/// Dispatched `pred8x16_dc`.
pub fn pred8x16_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 8, 16), span_top(src, stride, 8)),
        span_left(src, stride, 16),
    );
    validate_range(buf.len(), lo, hi, "pred8x16_dc");
    pred8x16_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x16_left_dc`.
pub fn pred8x16_left_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 16), span_left(src, stride, 16));
    validate_range(buf.len(), lo, hi, "pred8x16_left_dc");
    pred8x16_left_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x16_top_dc`.
pub fn pred8x16_top_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 8, 16), span_top(src, stride, 8));
    validate_range(buf.len(), lo, hi, "pred8x16_top_dc");
    pred8x16_top_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x16_128_dc`.
pub fn pred8x16_128_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = block_span(src, stride, 8, 16);
    validate_range(buf.len(), lo, hi, "pred8x16_128_dc");
    pred8x16_128_dc_scalar(buf, src, stride);
}

/// Dispatched `pred8x16_plane`.
pub fn pred8x16_plane(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 8, 16), span_top(src, stride, 8)),
        span_left(src, stride, 16),
    );
    validate_range(buf.len(), lo, hi, "pred8x16_plane");
    pred8x16_plane_scalar(buf, src, stride);
}

/// Dispatched `pred8x16_mad_cow_dc_l0t`.
pub fn pred8x16_mad_cow_dc_l0t(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_top_dc(buf, src, stride);
    pred4x4_dc(buf, src, &[], stride);
}

/// Dispatched `pred8x16_mad_cow_dc_0lt`.
pub fn pred8x16_mad_cow_dc_0lt(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_dc(buf, src, stride);
    pred4x4_top_dc(buf, src, &[], stride);
}

/// Dispatched `pred8x16_mad_cow_dc_l00`.
pub fn pred8x16_mad_cow_dc_l00(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_left_dc(buf, src, stride);
    let b = off(src, stride, 0, 4);
    pred4x4_128_dc(buf, b, &[], stride);
    pred4x4_128_dc(buf, b + 4, &[], stride);
}

/// Dispatched `pred8x16_mad_cow_dc_0l0`.
pub fn pred8x16_mad_cow_dc_0l0(buf: &mut [u8], src: usize, stride: isize) {
    pred8x16_left_dc(buf, src, stride);
    pred4x4_128_dc(buf, src, &[], stride);
    pred4x4_128_dc(buf, src + 4, &[], stride);
}

/// Dispatched `pred8x16_vertical_add` (C-only upstream).
pub fn pred8x16_vertical_add(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    assert!(
        block.len() >= 128,
        "pred8x16_vertical_add: block must have 128 i16"
    );
    assert!(
        block_offset.len() >= 8,
        "pred8x16_vertical_add: block_offset must have 8 entries"
    );
    for i in 0..8 {
        let s = src as i64 + block_offset[i] as i64;
        assert!(s >= 0, "pred8x16_vertical_add: negative block offset");
        validate_sub4(buf.len(), s as usize, stride, true, "pred8x16_vertical_add");
    }
    pred8x16_vertical_add_scalar(buf, src, block_offset, block, stride);
}

/// Dispatched `pred8x16_horizontal_add` (C-only upstream).
pub fn pred8x16_horizontal_add(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    assert!(
        block.len() >= 128,
        "pred8x16_horizontal_add: block must have 128 i16"
    );
    assert!(
        block_offset.len() >= 8,
        "pred8x16_horizontal_add: block_offset must have 8 entries"
    );
    for i in 0..8 {
        let s = src as i64 + block_offset[i] as i64;
        assert!(s >= 0, "pred8x16_horizontal_add: negative block offset");
        validate_sub4(buf.len(), s as usize, stride, false, "pred8x16_horizontal_add");
    }
    pred8x16_horizontal_add_scalar(buf, src, block_offset, block, stride);
}

// ---------------------------------------------------------------------------
// pred16x16 dispatch
// ---------------------------------------------------------------------------

/// Dispatched `pred16x16_vertical`.
pub fn pred16x16_vertical(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 16, 16), span_top(src, stride, 16));
    validate_range(buf.len(), lo, hi, "pred16x16_vertical");
    if stride == 0 {
        pred16x16_vertical_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred16x16_vertical_sse2(buf, src, stride) };
        return;
    }
    pred16x16_vertical_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_horizontal`.
pub fn pred16x16_horizontal(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 16, 16), span_left(src, stride, 16));
    validate_range(buf.len(), lo, hi, "pred16x16_horizontal");
    if stride == 0 {
        pred16x16_horizontal_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2() {
            // SAFETY: AVX2 is available and the range was validated above.
            unsafe { pred16x16_horizontal_avx2(buf, src, stride) };
            return;
        }
        if use_sse2() {
            // SAFETY: SSE2 is available and the range was validated above.
            unsafe { pred16x16_horizontal_sse2(buf, src, stride) };
            return;
        }
    }
    pred16x16_horizontal_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_dc`.
pub fn pred16x16_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 16, 16), span_top(src, stride, 16)),
        span_left(src, stride, 16),
    );
    validate_range(buf.len(), lo, hi, "pred16x16_dc");
    if stride == 0 {
        pred16x16_dc_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred16x16_dc_sse2(buf, src, stride) };
        return;
    }
    pred16x16_dc_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_left_dc` (C-only upstream).
pub fn pred16x16_left_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 16, 16), span_left(src, stride, 16));
    validate_range(buf.len(), lo, hi, "pred16x16_left_dc");
    pred16x16_left_dc_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_top_dc` (C-only upstream).
pub fn pred16x16_top_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(block_span(src, stride, 16, 16), span_top(src, stride, 16));
    validate_range(buf.len(), lo, hi, "pred16x16_top_dc");
    pred16x16_top_dc_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_128_dc` (C-only upstream).
pub fn pred16x16_128_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = block_span(src, stride, 16, 16);
    validate_range(buf.len(), lo, hi, "pred16x16_128_dc");
    pred16x16_128_dc_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_127_dc` (C-only upstream).
pub fn pred16x16_127_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = block_span(src, stride, 16, 16);
    validate_range(buf.len(), lo, hi, "pred16x16_127_dc");
    pred16x16_127_dc_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_129_dc` (C-only upstream).
pub fn pred16x16_129_dc(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = block_span(src, stride, 16, 16);
    validate_range(buf.len(), lo, hi, "pred16x16_129_dc");
    pred16x16_129_dc_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_plane` (H.264).
pub fn pred16x16_plane(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 16, 16), span_top(src, stride, 16)),
        span_left(src, stride, 16),
    );
    validate_range(buf.len(), lo, hi, "pred16x16_plane");
    if stride == 0 {
        pred16x16_plane_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred16x16_plane_sse2(buf, src, stride) };
        return;
    }
    pred16x16_plane_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_plane_rv40`.
pub fn pred16x16_plane_rv40(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 16, 16), span_top(src, stride, 16)),
        span_left(src, stride, 16),
    );
    validate_range(buf.len(), lo, hi, "pred16x16_plane_rv40");
    if stride == 0 {
        pred16x16_plane_rv40_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred16x16_plane_rv40_sse2(buf, src, stride) };
        return;
    }
    pred16x16_plane_rv40_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_plane_svq3`.
pub fn pred16x16_plane_svq3(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(block_span(src, stride, 16, 16), span_top(src, stride, 16)),
        span_left(src, stride, 16),
    );
    validate_range(buf.len(), lo, hi, "pred16x16_plane_svq3");
    if stride == 0 {
        pred16x16_plane_svq3_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_sse2() {
        // SAFETY: SSE2 is available and the range was validated above.
        unsafe { pred16x16_plane_svq3_sse2(buf, src, stride) };
        return;
    }
    pred16x16_plane_svq3_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_tm_vp8`.
pub fn pred16x16_tm_vp8(buf: &mut [u8], src: usize, stride: isize) {
    let (lo, hi) = union(
        union(
            union(block_span(src, stride, 16, 16), span_top(src, stride, 16)),
            span_left(src, stride, 16),
        ),
        span_lt(src, stride),
    );
    validate_range(buf.len(), lo, hi, "pred16x16_tm_vp8");
    if stride == 0 {
        pred16x16_tm_vp8_scalar(buf, src, stride);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2() {
            // SAFETY: AVX2 is available and the range was validated above.
            unsafe { pred16x16_tm_vp8_avx2(buf, src, stride) };
            return;
        }
        if use_sse2() {
            // SAFETY: SSE2 is available and the range was validated above.
            unsafe { pred16x16_tm_vp8_sse2(buf, src, stride) };
            return;
        }
    }
    pred16x16_tm_vp8_scalar(buf, src, stride);
}

/// Dispatched `pred16x16_vertical_add` (C-only upstream).
pub fn pred16x16_vertical_add(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    assert!(
        block.len() >= 256,
        "pred16x16_vertical_add: block must have 256 i16"
    );
    assert!(
        block_offset.len() >= 16,
        "pred16x16_vertical_add: block_offset must have 16 entries"
    );
    for i in 0..16 {
        let s = src as i64 + block_offset[i] as i64;
        assert!(s >= 0, "pred16x16_vertical_add: negative block offset");
        validate_sub4(buf.len(), s as usize, stride, true, "pred16x16_vertical_add");
    }
    pred16x16_vertical_add_scalar(buf, src, block_offset, block, stride);
}

/// Dispatched `pred16x16_horizontal_add` (C-only upstream).
pub fn pred16x16_horizontal_add(
    buf: &mut [u8],
    src: usize,
    block_offset: &[i32],
    block: &mut [i16],
    stride: isize,
) {
    assert!(
        block.len() >= 256,
        "pred16x16_horizontal_add: block must have 256 i16"
    );
    assert!(
        block_offset.len() >= 16,
        "pred16x16_horizontal_add: block_offset must have 16 entries"
    );
    for i in 0..16 {
        let s = src as i64 + block_offset[i] as i64;
        assert!(s >= 0, "pred16x16_horizontal_add: negative block offset");
        validate_sub4(buf.len(), s as usize, stride, false, "pred16x16_horizontal_add");
    }
    pred16x16_horizontal_add_scalar(buf, src, block_offset, block, stride);
}

