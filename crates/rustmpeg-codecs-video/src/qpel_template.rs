//! Quarter-pel DSP pixel-combination templates - literal port of
//! `libavcodec/qpel_template.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * The `PIXOP2(OPNAME, OP)` macro's six functions, instantiated twice
//!   (`PIXOP2(avg, op_avg)` then `PIXOP2(put, op_put)`) - 12 public
//!   kernels:
//!   * [`put_no_rnd_pixels8_l2_8`] / [`avg_no_rnd_pixels8_l2_8`] and the
//!     16-wide [`put_no_rnd_pixels16_l2_8`] / [`avg_no_rnd_pixels16_l2_8`]:
//!     two-source average (`(src1 + src2) >> 1` per byte, no rounding),
//!     put or read-modify-write averaged into `dst`.
//!   * [`put_pixels8_l4_8`] / [`avg_pixels8_l4_8`],
//!     [`put_no_rnd_pixels8_l4_8`] / [`avg_no_rnd_pixels8_l4_8`] and the
//!     16-wide [`put_pixels16_l4_8`] / [`avg_pixels16_l4_8`],
//!     [`put_no_rnd_pixels16_l4_8`] / [`avg_no_rnd_pixels16_l4_8`]:
//!     four-source average (`(src1 + src2 + src3 + src4 + 2) >> 2`, or
//!     `+ 1` for the `no_rnd` variants), put or averaged into `dst`.
//! * [`rnd_avg32`] / [`no_rnd_avg32`] from `libavcodec/rnd_avg.h`
//!   (`BYTE_VEC32(c) = (c) * 0x01010101UL`), the SWAR byte-averaging
//!   primitives the C template expands `op_avg` / the `no_rnd_avg32`
//!   calls into.
//! * [`put_no_rnd_pixels8_8_c`]: the C file's
//!   `#define put_no_rnd_pixels8_8_c put_pixels8_8_c` alias (see below).
//!
//! # Instantiation
//!
//! Upstream this file is a *template*: `libavcodec/qpeldsp.c` does
//!
//! ```c
//! #define BIT_DEPTH 8
//! #include "hpel_template.c"
//! #include "pel_template.c"
//! #include "qpel_template.c"
//! ```
//!
//! so the `_8` suffixes and the hard `uint8_t` / `uint32_t` types are the
//! `BIT_DEPTH 8` instantiation (with `BIT_DEPTH 8`, `bit_depth_template.c`
//! defines `pixel = uint8_t`, `pixel4 = uint32_t`). The
//! `/* FIXME HIGH BIT DEPTH */` comments in the C file mark the
//! not-yet-instantiated `> 8`-bit path; no `BIT_DEPTH > 8` build of this
//! template exists upstream. The template relies on the includer's
//! includes: `AV_RN32` from `libavutil/intreadwrite.h` (pulled in by
//! `pel_template.c`), `rnd_avg32` / `no_rnd_avg32` from
//! `libavcodec/rnd_avg.h` (pulled in by `pel_template.c` via
//! `bit_depth_template.c`), and `put_pixels8_8_c` from `pel_template.c`.
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *` pointers and `ptrdiff_t` strides in bytes.
//! The Rust kernels take `dst: &mut [u8]`, `src1..src4: &[u8]` (each at
//! row 0, column 0) and `dst_stride` / `src_stride1..4: isize`. Row `r`,
//! column `c` is byte `r * stride + c`. `h` is `i32` (C `int`).
//!
//! `AV_RN32(p)` is an unaligned **native-endian** 32-bit load
//! (`libavutil/intreadwrite.h`, GCC packed-union path:
//! `((const union unaligned_32 *)p)->l`); the C stores
//! `*((uint32_t *)&dst[..])` are native-endian 32-bit stores. The port
//! uses `u32::from_ne_bytes` / `to_ne_bytes`, which is bit-identical on
//! every platform (the SWAR masks below process each byte lane
//! independently - no carry ever crosses a lane boundary, see
//! [`no_rnd_avg32`] - so the result does not depend on byte order).
//!
//! All 32-bit arithmetic is unsigned wrapping (`wrapping_add` /
//! `wrapping_sub`), matching C's `uint32_t` semantics; the C expressions
//! provably never overflow a byte lane, so the wrapping forms are exact.
//! The C masks `0x03030303UL` / `0xFCFCFCFCUL` / `0x0F0F0F0FUL` are
//! `unsigned long`, which is 32-bit on the Windows LLP64 ABI (and the
//! values fit `u32` on any ABI), so `u32` is exact.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_qpeldsp_init_x86` / `_mips` overrides
//!   are not ported (SIMD kernels belong to `rustmpeg-simd`). These 12
//!   kernels are the pure-C reference the SIMD kernels must be bit-exact
//!   with.
//! * C supports `dst` aliasing `src1` (the `qpel8/16_mc11_c` paths of
//!   `qpeldsp.c` call `put_pixelsN_l2_8(halfH, halfH, full, ...)`
//!   in-place). Two disjoint Rust slices cannot express that, so the port
//!   requires `dst` to be a distinct buffer from every `src`; callers
//!   that need in-place operation must split the buffer first.
//! * C takes `ptrdiff_t` strides and supports negative strides when the
//!   caller points at the last row of a larger buffer. A safe Rust slice
//!   cannot address memory before its start, so only non-negative strides
//!   are supported; a negative row offset panics with a clear message.
//! * C does not bounds-check the pixel buffers; Rust panics if `dst` /
//!   `src` is too short for the written block (the sources are read up to
//!   `stride * (h - 1) + 15` for the 16-wide kernels, `+ 11` for the
//!   8-wide ones).
//! * `h <= 0` writes nothing (C's `for (i = 0; i < h; i++)` is empty for
//!   non-positive `h`; the Rust `0..h` range is empty too).
//! * [`put_no_rnd_pixels8_8_c`] is a function here, while upstream it is
//!   an object-like macro aliasing `pel_template.c`'s
//!   `put_pixels8_8_c` (a plain `h`-row x 8-byte copy, *not* an average).
//!   It is not referenced anywhere in the `qpeldsp.c` translation unit
//!   (historical artifact); the Rust wrapper implements the aliased
//!   behaviour so the module is self-contained. It is not oracled by the
//!   C harness (the macro is unused there) - only by the in-module unit
//!   test.
//!
//! # Traps
//!
//! * The `avg` instantiation is a read-modify-write of `dst` with
//!   **rounding**: `dst = rnd_avg32(dst, value)`, i.e.
//!   `(dst + value + 1) >> 1` per byte - while the `l2` source average is
//!   always the **non-rounding** `no_rnd_avg32(src1, src2)`. Every `l2`
//!   kernel in this template is a `no_rnd` source average (there is no
//!   rounding-source `l2` kernel here).
//! * The `l4` `no_rnd` / rounding pair differs only in the bias added to
//!   the low nibbles: `+ 0x02020202UL` (rounding, `(a+b+c+d+2) >> 2`)
//!   vs `+ 0x01010101UL` (no rounding, `(a+b+c+d+1) >> 2`).
//! * The `l4` expression is evaluated as a 32-bit word:
//!   `h0 + h1 + (((l0 + l1) >> 2) & 0x0F0F0F0FUL)` (left-associative).
//!   The `& 0x0F0F0F0F` is *required*: the word shift `>> 2` bleeds the
//!   low bits of byte `i+1` into the top of byte `i`, and the mask drops
//!   that bleed (each byte's true quotient fits in 2 bits).
//! * The 16-wide kernels are **two 8-wide calls at `+8`**
//!   (`dst + 8`, `src1 + 8`, ...), not a single 16-byte SWAR operation -
//!   the C calls the 8-wide `static inline` twice.
//! * `op_avg` / `op_put` are C macros over the `uint32_t *` lvalue; the
//!   port mirrors them with private `op_avg!` / `op_put!` macros over
//!   `(dst, byte_offset, value)`.
//! * The `l2` kernels read/write two 32-bit words per row (columns
//!   0..7 and 8..15 for the 16-wide), so an 8-wide call consumes
//!   `stride * (h - 1) + 8` bytes of each buffer, and a 16-wide call
//!   `stride * (h - 1) + 16`.

// Literal port of C pointer arithmetic and C identifier spelling, so the
// pedantic lints below are inherent here (same convention as g728_template.rs).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments
)]

/// `AV_RN32(p)` (libavutil/intreadwrite.h): unaligned native-endian
/// 32-bit load of the 4 bytes at `p[off..off+4]`.
#[inline]
fn av_rn32(p: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes([p[off], p[off + 1], p[off + 2], p[off + 3]])
}

/// `*((uint32_t *)p) = v`: unaligned native-endian 32-bit store of `v`
/// at `p[off..off+4]`.
#[inline]
fn av_wn32(p: &mut [u8], off: usize, v: u32) {
    let b = v.to_ne_bytes();
    p[off..off + 4].copy_from_slice(&b);
}

/// Row offset of the C loop `for (i = 0; i < h; i++) ... [i * stride]`:
/// `row * stride` as `isize`, asserted non-negative (a Rust slice cannot
/// address before its start; C would read/write the preceding memory).
#[inline]
fn row_offset(row: i32, stride: isize) -> usize {
    let off = row as isize * stride;
    assert!(
        off >= 0,
        "negative stride row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

/// `rnd_avg32(a, b)` (libavcodec/rnd_avg.h): rounded byte-wise average
/// `(a | b) - (((a ^ b) & ~BYTE_VEC32(0x01)) >> 1)`, i.e. per byte
/// `(a + b + 1) >> 1`. No borrow can cross a byte lane (each lane result
/// is `<= (a | b)`), so the wrapping form is exact.
#[inline]
#[must_use]
pub fn rnd_avg32(a: u32, b: u32) -> u32 {
    (a | b).wrapping_sub(((a ^ b) & !0x0101_0101u32) >> 1)
}

/// `no_rnd_avg32(a, b)` (libavcodec/rnd_avg.h): non-rounded byte-wise
/// average `(a & b) + (((a ^ b) & ~BYTE_VEC32(0x01)) >> 1)`, i.e. per
/// byte `(a + b) >> 1`. No carry can cross a byte lane (each lane sum is
/// `<= 255`), so the wrapping form is exact.
#[inline]
#[must_use]
pub fn no_rnd_avg32(a: u32, b: u32) -> u32 {
    (a & b).wrapping_add(((a ^ b) & !0x0101_0101u32) >> 1)
}

// C: #define op_avg(a, b) a = rnd_avg32(a, b)
// C: #define op_put(a, b) a = b
// Applied to the C lvalue *((uint32_t *) &dst[off]): read-modify-write
// for op_avg, plain store for op_put.
macro_rules! op_avg {
    ($dst:expr, $off:expr, $val:expr) => {{
        let d = av_rn32($dst, $off);
        let v = rnd_avg32(d, $val);
        av_wn32($dst, $off, v);
    }};
}
macro_rules! op_put {
    ($dst:expr, $off:expr, $val:expr) => {{
        av_wn32($dst, $off, $val);
    }};
}

/// `put_no_rnd_pixels8_l2_8()` (qpel_template.c, `PIXOP2(put, op_put)`):
/// 8-wide two-source non-rounded average, put.
///
/// C: `OP(*((uint32_t *) &dst[i * dst_stride]), no_rnd_avg32(a, b));`
/// for the words at columns 0 and 4 of every row.
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / `src1` / `src2` is
/// shorter than `stride * (h - 1) + 8` (C reads/writes out of bounds).
#[inline]
pub fn put_no_rnd_pixels8_l2_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    for i in 0..h {
        let d = row_offset(i, dst_stride);
        let s1 = row_offset(i, src_stride1);
        let s2 = row_offset(i, src_stride2);
        let a = av_rn32(src1, s1);
        let b = av_rn32(src2, s2);
        op_put!(dst, d, no_rnd_avg32(a, b));
        let a = av_rn32(src1, s1 + 4);
        let b = av_rn32(src2, s2 + 4);
        op_put!(dst, d + 4, no_rnd_avg32(a, b));
    }
}

/// `avg_no_rnd_pixels8_l2_8()` (qpel_template.c, `PIXOP2(avg, op_avg)`):
/// 8-wide two-source non-rounded average, averaged into `dst` with
/// rounding (`dst = (dst + ((src1 + src2) >> 1) + 1) >> 1` per byte).
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / `src1` / `src2` is
/// shorter than `stride * (h - 1) + 8` (C reads/writes out of bounds).
#[inline]
pub fn avg_no_rnd_pixels8_l2_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    for i in 0..h {
        let d = row_offset(i, dst_stride);
        let s1 = row_offset(i, src_stride1);
        let s2 = row_offset(i, src_stride2);
        let a = av_rn32(src1, s1);
        let b = av_rn32(src2, s2);
        op_avg!(dst, d, no_rnd_avg32(a, b));
        let a = av_rn32(src1, s1 + 4);
        let b = av_rn32(src2, s2 + 4);
        op_avg!(dst, d + 4, no_rnd_avg32(a, b));
    }
}

/// `put_no_rnd_pixels16_l2_8()` (qpel_template.c): 16-wide two-source
/// non-rounded average, put - two 8-wide calls at `dst + 8` / `src + 8`.
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / `src1` / `src2` is
/// shorter than `stride * (h - 1) + 16` (C reads/writes out of bounds).
#[inline]
pub fn put_no_rnd_pixels16_l2_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    put_no_rnd_pixels8_l2_8(dst, src1, src2, dst_stride, src_stride1, src_stride2, h);
    put_no_rnd_pixels8_l2_8(
        &mut dst[8..],
        &src1[8..],
        &src2[8..],
        dst_stride,
        src_stride1,
        src_stride2,
        h,
    );
}

/// `avg_no_rnd_pixels16_l2_8()` (qpel_template.c): 16-wide two-source
/// non-rounded average, rounded average into `dst` - two 8-wide calls at
/// `dst + 8` / `src + 8`.
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / `src1` / `src2` is
/// shorter than `stride * (h - 1) + 16` (C reads/writes out of bounds).
#[inline]
pub fn avg_no_rnd_pixels16_l2_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    avg_no_rnd_pixels8_l2_8(dst, src1, src2, dst_stride, src_stride1, src_stride2, h);
    avg_no_rnd_pixels8_l2_8(
        &mut dst[8..],
        &src1[8..],
        &src2[8..],
        dst_stride,
        src_stride1,
        src_stride2,
        h,
    );
}

/// `put_pixels8_l4_8()` (qpel_template.c, `PIXOP2(put, op_put)`):
/// 8-wide four-source **rounding** average, put: per byte
/// `(src1 + src2 + src3 + src4 + 2) >> 2`.
///
/// C: `l0 = (a & 0x03030303UL) + (b & 0x03030303UL) + 0x02020202UL;`
/// `h0 = ((a & 0xFCFCFCFCUL) >> 2) + ((b & 0xFCFCFCFCUL) >> 2);` (etc.)
/// `OP(*((uint32_t *) &dst[..]), h0 + h1 + (((l0 + l1) >> 2) & 0x0F0F0F0FUL));`
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / any `src` is shorter
/// than `stride * (h - 1) + 8` (C reads/writes out of bounds).
#[inline]
pub fn put_pixels8_l4_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
) {
    for i in 0..h {
        let doff = row_offset(i, dst_stride);
        let s1 = row_offset(i, src_stride1);
        let s2 = row_offset(i, src_stride2);
        let s3 = row_offset(i, src_stride3);
        let s4 = row_offset(i, src_stride4);
        let a = av_rn32(src1, s1);
        let b = av_rn32(src2, s2);
        let c = av_rn32(src3, s3);
        let d = av_rn32(src4, s4);
        let l0 = (a & 0x0303_0303)
            .wrapping_add(b & 0x0303_0303)
            .wrapping_add(0x0202_0202);
        let h0 = ((a & 0xFCFC_FCFC) >> 2).wrapping_add((b & 0xFCFC_FCFC) >> 2);
        let l1 = (c & 0x0303_0303).wrapping_add(d & 0x0303_0303);
        let h1 = ((c & 0xFCFC_FCFC) >> 2).wrapping_add((d & 0xFCFC_FCFC) >> 2);
        op_put!(
            dst,
            doff,
            h0.wrapping_add(h1)
                .wrapping_add(((l0.wrapping_add(l1)) >> 2) & 0x0F0F_0F0F)
        );
        let a = av_rn32(src1, s1 + 4);
        let b = av_rn32(src2, s2 + 4);
        let c = av_rn32(src3, s3 + 4);
        let d = av_rn32(src4, s4 + 4);
        let l0 = (a & 0x0303_0303)
            .wrapping_add(b & 0x0303_0303)
            .wrapping_add(0x0202_0202);
        let h0 = ((a & 0xFCFC_FCFC) >> 2).wrapping_add((b & 0xFCFC_FCFC) >> 2);
        let l1 = (c & 0x0303_0303).wrapping_add(d & 0x0303_0303);
        let h1 = ((c & 0xFCFC_FCFC) >> 2).wrapping_add((d & 0xFCFC_FCFC) >> 2);
        op_put!(
            dst,
            doff + 4,
            h0.wrapping_add(h1)
                .wrapping_add(((l0.wrapping_add(l1)) >> 2) & 0x0F0F_0F0F)
        );
    }
}

/// `avg_pixels8_l4_8()` (qpel_template.c, `PIXOP2(avg, op_avg)`):
/// 8-wide four-source **rounding** average, rounded average into `dst`
/// (`dst = (dst + ((src1+src2+src3+src4+2) >> 2) + 1) >> 1` per byte).
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / any `src` is shorter
/// than `stride * (h - 1) + 8` (C reads/writes out of bounds).
#[inline]
pub fn avg_pixels8_l4_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
) {
    for i in 0..h {
        let doff = row_offset(i, dst_stride);
        let s1 = row_offset(i, src_stride1);
        let s2 = row_offset(i, src_stride2);
        let s3 = row_offset(i, src_stride3);
        let s4 = row_offset(i, src_stride4);
        let a = av_rn32(src1, s1);
        let b = av_rn32(src2, s2);
        let c = av_rn32(src3, s3);
        let d = av_rn32(src4, s4);
        let l0 = (a & 0x0303_0303)
            .wrapping_add(b & 0x0303_0303)
            .wrapping_add(0x0202_0202);
        let h0 = ((a & 0xFCFC_FCFC) >> 2).wrapping_add((b & 0xFCFC_FCFC) >> 2);
        let l1 = (c & 0x0303_0303).wrapping_add(d & 0x0303_0303);
        let h1 = ((c & 0xFCFC_FCFC) >> 2).wrapping_add((d & 0xFCFC_FCFC) >> 2);
        op_avg!(
            dst,
            doff,
            h0.wrapping_add(h1)
                .wrapping_add(((l0.wrapping_add(l1)) >> 2) & 0x0F0F_0F0F)
        );
        let a = av_rn32(src1, s1 + 4);
        let b = av_rn32(src2, s2 + 4);
        let c = av_rn32(src3, s3 + 4);
        let d = av_rn32(src4, s4 + 4);
        let l0 = (a & 0x0303_0303)
            .wrapping_add(b & 0x0303_0303)
            .wrapping_add(0x0202_0202);
        let h0 = ((a & 0xFCFC_FCFC) >> 2).wrapping_add((b & 0xFCFC_FCFC) >> 2);
        let l1 = (c & 0x0303_0303).wrapping_add(d & 0x0303_0303);
        let h1 = ((c & 0xFCFC_FCFC) >> 2).wrapping_add((d & 0xFCFC_FCFC) >> 2);
        op_avg!(
            dst,
            doff + 4,
            h0.wrapping_add(h1)
                .wrapping_add(((l0.wrapping_add(l1)) >> 2) & 0x0F0F_0F0F)
        );
    }
}

/// `put_no_rnd_pixels8_l4_8()` (qpel_template.c, `PIXOP2(put, op_put)`):
/// 8-wide four-source **non-rounding** average, put: per byte
/// `(src1 + src2 + src3 + src4 + 1) >> 2` (the only difference from
/// [`put_pixels8_l4_8`] is the `+ 0x01010101UL` low-nibble bias).
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / any `src` is shorter
/// than `stride * (h - 1) + 8` (C reads/writes out of bounds).
#[inline]
pub fn put_no_rnd_pixels8_l4_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
) {
    for i in 0..h {
        let doff = row_offset(i, dst_stride);
        let s1 = row_offset(i, src_stride1);
        let s2 = row_offset(i, src_stride2);
        let s3 = row_offset(i, src_stride3);
        let s4 = row_offset(i, src_stride4);
        let a = av_rn32(src1, s1);
        let b = av_rn32(src2, s2);
        let c = av_rn32(src3, s3);
        let d = av_rn32(src4, s4);
        let l0 = (a & 0x0303_0303)
            .wrapping_add(b & 0x0303_0303)
            .wrapping_add(0x0101_0101);
        let h0 = ((a & 0xFCFC_FCFC) >> 2).wrapping_add((b & 0xFCFC_FCFC) >> 2);
        let l1 = (c & 0x0303_0303).wrapping_add(d & 0x0303_0303);
        let h1 = ((c & 0xFCFC_FCFC) >> 2).wrapping_add((d & 0xFCFC_FCFC) >> 2);
        op_put!(
            dst,
            doff,
            h0.wrapping_add(h1)
                .wrapping_add(((l0.wrapping_add(l1)) >> 2) & 0x0F0F_0F0F)
        );
        let a = av_rn32(src1, s1 + 4);
        let b = av_rn32(src2, s2 + 4);
        let c = av_rn32(src3, s3 + 4);
        let d = av_rn32(src4, s4 + 4);
        let l0 = (a & 0x0303_0303)
            .wrapping_add(b & 0x0303_0303)
            .wrapping_add(0x0101_0101);
        let h0 = ((a & 0xFCFC_FCFC) >> 2).wrapping_add((b & 0xFCFC_FCFC) >> 2);
        let l1 = (c & 0x0303_0303).wrapping_add(d & 0x0303_0303);
        let h1 = ((c & 0xFCFC_FCFC) >> 2).wrapping_add((d & 0xFCFC_FCFC) >> 2);
        op_put!(
            dst,
            doff + 4,
            h0.wrapping_add(h1)
                .wrapping_add(((l0.wrapping_add(l1)) >> 2) & 0x0F0F_0F0F)
        );
    }
}

/// `avg_no_rnd_pixels8_l4_8()` (qpel_template.c, `PIXOP2(avg, op_avg)`):
/// 8-wide four-source **non-rounding** average, rounded average into
/// `dst` (`dst = (dst + ((src1+src2+src3+src4+1) >> 2) + 1) >> 1` per
/// byte).
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / any `src` is shorter
/// than `stride * (h - 1) + 8` (C reads/writes out of bounds).
#[inline]
pub fn avg_no_rnd_pixels8_l4_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
) {
    for i in 0..h {
        let doff = row_offset(i, dst_stride);
        let s1 = row_offset(i, src_stride1);
        let s2 = row_offset(i, src_stride2);
        let s3 = row_offset(i, src_stride3);
        let s4 = row_offset(i, src_stride4);
        let a = av_rn32(src1, s1);
        let b = av_rn32(src2, s2);
        let c = av_rn32(src3, s3);
        let d = av_rn32(src4, s4);
        let l0 = (a & 0x0303_0303)
            .wrapping_add(b & 0x0303_0303)
            .wrapping_add(0x0101_0101);
        let h0 = ((a & 0xFCFC_FCFC) >> 2).wrapping_add((b & 0xFCFC_FCFC) >> 2);
        let l1 = (c & 0x0303_0303).wrapping_add(d & 0x0303_0303);
        let h1 = ((c & 0xFCFC_FCFC) >> 2).wrapping_add((d & 0xFCFC_FCFC) >> 2);
        op_avg!(
            dst,
            doff,
            h0.wrapping_add(h1)
                .wrapping_add(((l0.wrapping_add(l1)) >> 2) & 0x0F0F_0F0F)
        );
        let a = av_rn32(src1, s1 + 4);
        let b = av_rn32(src2, s2 + 4);
        let c = av_rn32(src3, s3 + 4);
        let d = av_rn32(src4, s4 + 4);
        let l0 = (a & 0x0303_0303)
            .wrapping_add(b & 0x0303_0303)
            .wrapping_add(0x0101_0101);
        let h0 = ((a & 0xFCFC_FCFC) >> 2).wrapping_add((b & 0xFCFC_FCFC) >> 2);
        let l1 = (c & 0x0303_0303).wrapping_add(d & 0x0303_0303);
        let h1 = ((c & 0xFCFC_FCFC) >> 2).wrapping_add((d & 0xFCFC_FCFC) >> 2);
        op_avg!(
            dst,
            doff + 4,
            h0.wrapping_add(h1)
                .wrapping_add(((l0.wrapping_add(l1)) >> 2) & 0x0F0F_0F0F)
        );
    }
}

/// `put_pixels16_l4_8()` (qpel_template.c): 16-wide four-source
/// **rounding** average, put - two 8-wide calls at `dst + 8` / `src + 8`.
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / any `src` is shorter
/// than `stride * (h - 1) + 16` (C reads/writes out of bounds).
#[inline]
pub fn put_pixels16_l4_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
) {
    put_pixels8_l4_8(
        dst,
        src1,
        src2,
        src3,
        src4,
        dst_stride,
        src_stride1,
        src_stride2,
        src_stride3,
        src_stride4,
        h,
    );
    put_pixels8_l4_8(
        &mut dst[8..],
        &src1[8..],
        &src2[8..],
        &src3[8..],
        &src4[8..],
        dst_stride,
        src_stride1,
        src_stride2,
        src_stride3,
        src_stride4,
        h,
    );
}

/// `avg_pixels16_l4_8()` (qpel_template.c): 16-wide four-source
/// **rounding** average, rounded average into `dst` - two 8-wide calls at
/// `dst + 8` / `src + 8`.
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / any `src` is shorter
/// than `stride * (h - 1) + 16` (C reads/writes out of bounds).
#[inline]
pub fn avg_pixels16_l4_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
) {
    avg_pixels8_l4_8(
        dst,
        src1,
        src2,
        src3,
        src4,
        dst_stride,
        src_stride1,
        src_stride2,
        src_stride3,
        src_stride4,
        h,
    );
    avg_pixels8_l4_8(
        &mut dst[8..],
        &src1[8..],
        &src2[8..],
        &src3[8..],
        &src4[8..],
        dst_stride,
        src_stride1,
        src_stride2,
        src_stride3,
        src_stride4,
        h,
    );
}

/// `put_no_rnd_pixels16_l4_8()` (qpel_template.c): 16-wide four-source
/// **non-rounding** average, put - two 8-wide calls at `dst + 8` /
/// `src + 8`.
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / any `src` is shorter
/// than `stride * (h - 1) + 16` (C reads/writes out of bounds).
#[inline]
pub fn put_no_rnd_pixels16_l4_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
) {
    put_no_rnd_pixels8_l4_8(
        dst,
        src1,
        src2,
        src3,
        src4,
        dst_stride,
        src_stride1,
        src_stride2,
        src_stride3,
        src_stride4,
        h,
    );
    put_no_rnd_pixels8_l4_8(
        &mut dst[8..],
        &src1[8..],
        &src2[8..],
        &src3[8..],
        &src4[8..],
        dst_stride,
        src_stride1,
        src_stride2,
        src_stride3,
        src_stride4,
        h,
    );
}

/// `avg_no_rnd_pixels16_l4_8()` (qpel_template.c): 16-wide four-source
/// **non-rounding** average, rounded average into `dst` - two 8-wide
/// calls at `dst + 8` / `src + 8`.
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / any `src` is shorter
/// than `stride * (h - 1) + 16` (C reads/writes out of bounds).
#[inline]
pub fn avg_no_rnd_pixels16_l4_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
) {
    avg_no_rnd_pixels8_l4_8(
        dst,
        src1,
        src2,
        src3,
        src4,
        dst_stride,
        src_stride1,
        src_stride2,
        src_stride3,
        src_stride4,
        h,
    );
    avg_no_rnd_pixels8_l4_8(
        &mut dst[8..],
        &src1[8..],
        &src2[8..],
        &src3[8..],
        &src4[8..],
        dst_stride,
        src_stride1,
        src_stride2,
        src_stride3,
        src_stride4,
        h,
    );
}

/// `put_no_rnd_pixels8_8_c()` - the C file's
/// `#define put_no_rnd_pixels8_8_c put_pixels8_8_c` alias. Despite the
/// name it is **not** a no-rounding average: it is `pel_template.c`'s
/// `DEF_PEL(put)` `pixels8` kernel, a plain copy of `h` rows of 8 bytes
/// (`line_size` stride). The alias is unused in the `qpeldsp.c`
/// translation unit (historical artifact); it is ported as a function so
/// the module is self-contained.
///
/// # Panics
///
/// Panics if a row offset is negative or if `dst` / `src` is shorter than
/// `line_size * (h - 1) + 8` (C reads/writes out of bounds).
#[inline]
pub fn put_no_rnd_pixels8_8_c(dst: &mut [u8], src: &[u8], line_size: isize, h: i32) {
    for i in 0..h {
        let d = row_offset(i, line_size);
        let s = row_offset(i, line_size);
        dst[d..d + 8].copy_from_slice(&src[s..s + 8]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Per-byte references, written directly from the C semantics (the
    /// SWAR port above must equal these for all inputs).  The `>> 1`
    /// forms are deliberate (they mirror the C expressions;
    /// `u32::midpoint` would round the `+ 1` variant differently).
    #[allow(clippy::manual_midpoint)]
    fn ref_rnd_avg(a: u8, b: u8) -> u8 {
        ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
    }
    #[allow(clippy::manual_midpoint)]
    fn ref_no_rnd_avg(a: u8, b: u8) -> u8 {
        ((u32::from(a) + u32::from(b)) >> 1) as u8
    }

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn fill_random(p: &mut [u8], state: &mut u32) {
        for b in p.iter_mut() {
            *b = (lcg(state) >> 24) as u8;
        }
    }

    /// Exhaustive SWAR check: all 256 x 256 byte pairs, broadcast to all
    /// four lanes and mixed across lanes (cross-lane isolation).
    #[test]
    fn avg32_exhaustive() {
        for a in 0..=255u32 {
            for b in 0..=255u32 {
                let wa = a * 0x0101_0101;
                let wb = b * 0x0101_0101;
                let want_r = u32::from(ref_rnd_avg(a as u8, b as u8)) * 0x0101_0101;
                let want_n = u32::from(ref_no_rnd_avg(a as u8, b as u8)) * 0x0101_0101;
                assert_eq!(rnd_avg32(wa, wb), want_r, "rnd_avg32({a},{b})");
                assert_eq!(no_rnd_avg32(wa, wb), want_n, "no_rnd_avg32({a},{b})");

                let w1 = a | (b << 8) | ((255 - a) << 16) | ((255 - b) << 24);
                let w2 = b | (a << 8) | ((255 - b) << 16) | ((255 - a) << 24);
                let r = rnd_avg32(w1, w2);
                let n = no_rnd_avg32(w1, w2);
                let lanes = [
                    ref_rnd_avg(a as u8, b as u8),
                    ref_rnd_avg(b as u8, a as u8),
                    ref_rnd_avg((255 - a) as u8, (255 - b) as u8),
                    ref_rnd_avg((255 - b) as u8, (255 - a) as u8),
                ];
                let lanes_n = [
                    ref_no_rnd_avg(a as u8, b as u8),
                    ref_no_rnd_avg(b as u8, a as u8),
                    ref_no_rnd_avg((255 - a) as u8, (255 - b) as u8),
                    ref_no_rnd_avg((255 - b) as u8, (255 - a) as u8),
                ];
                for lane in 0..4 {
                    assert_eq!(
                        (r >> (8 * lane)) & 0xFF,
                        u32::from(lanes[lane]),
                        "rnd_avg32 mixed lane {lane} ({a},{b})"
                    );
                    assert_eq!(
                        (n >> (8 * lane)) & 0xFF,
                        u32::from(lanes_n[lane]),
                        "no_rnd_avg32 mixed lane {lane} ({a},{b})"
                    );
                }
            }
        }
    }

    type L2Fn = fn(&mut [u8], &[u8], &[u8], isize, isize, isize, i32);
    type L4Fn = fn(&mut [u8], &[u8], &[u8], &[u8], &[u8], isize, isize, isize, isize, isize, i32);

    const L2_FNS: [(&str, L2Fn, bool); 4] = [
        ("put_no_rnd_pixels8_l2_8", put_no_rnd_pixels8_l2_8, false),
        ("avg_no_rnd_pixels8_l2_8", avg_no_rnd_pixels8_l2_8, true),
        ("put_no_rnd_pixels16_l2_8", put_no_rnd_pixels16_l2_8, false),
        ("avg_no_rnd_pixels16_l2_8", avg_no_rnd_pixels16_l2_8, true),
    ];
    const L4_FNS: [(&str, L4Fn, bool, bool); 8] = [
        ("put_pixels8_l4_8", put_pixels8_l4_8, false, false),
        ("avg_pixels8_l4_8", avg_pixels8_l4_8, true, false),
        (
            "put_no_rnd_pixels8_l4_8",
            put_no_rnd_pixels8_l4_8,
            false,
            true,
        ),
        (
            "avg_no_rnd_pixels8_l4_8",
            avg_no_rnd_pixels8_l4_8,
            true,
            true,
        ),
        ("put_pixels16_l4_8", put_pixels16_l4_8, false, false),
        ("avg_pixels16_l4_8", avg_pixels16_l4_8, true, false),
        (
            "put_no_rnd_pixels16_l4_8",
            put_no_rnd_pixels16_l4_8,
            false,
            true,
        ),
        (
            "avg_no_rnd_pixels16_l4_8",
            avg_no_rnd_pixels16_l4_8,
            true,
            true,
        ),
    ];

    const HEIGHTS: [i32; 10] = [0, 1, 2, 3, 7, 8, 15, 16, 17, -1];
    const GEOM: [(isize, isize, isize, isize, isize); 8] = [
        (8, 8, 8, 8, 8),
        (9, 16, 17, 9, 16),
        (16, 9, 9, 17, 17),
        (17, 17, 16, 16, 9),
        (24, 32, 33, 24, 32),
        (33, 8, 9, 16, 17),
        (8, 33, 24, 32, 33),
        (17, 24, 32, 33, 8),
    ];
    const SEEDS: [u32; 3] = [0x1234_5678, 0x9E37_79B9, 0xDEAD_BEEF];

    fn check_l2(
        name: &str,
        f: L2Fn,
        avg: bool,
        width: usize,
        h: i32,
        ds: isize,
        s1s: isize,
        s2s: isize,
        seed: u32,
        random_dst: bool,
    ) {
        let rows = h.max(0) as usize + 2;
        let mut dst = vec![0xA5u8; ds as usize * rows + 16];
        let mut src1 = vec![0u8; s1s as usize * rows + 16];
        let mut src2 = vec![0u8; s2s as usize * rows + 16];
        let mut st = seed;
        fill_random(&mut src1, &mut st);
        fill_random(&mut src2, &mut st);
        if random_dst {
            fill_random(&mut dst, &mut st);
        }
        // Reference mirrors the C write order: the 16-wide kernels are two
        // 8-wide passes (columns 0..7 for *all* rows, then columns 8..15
        // for *all* rows). With `dst_stride < width` the rows overlap in
        // memory, so the pass order decides the final bytes.
        let mut want = dst.clone();
        let passes: [(usize, usize); 2] = [(0, width.min(8)), (8, width.saturating_sub(8))];
        for (off, w) in passes {
            if w == 0 {
                continue;
            }
            for i in 0..h.max(0) {
                let d = i as usize * ds as usize + off;
                let s1 = i as usize * s1s as usize;
                let s2 = i as usize * s2s as usize;
                for x in 0..w {
                    let v = ref_no_rnd_avg(src1[s1 + off + x], src2[s2 + off + x]);
                    want[d + x] = if avg { ref_rnd_avg(want[d + x], v) } else { v };
                }
            }
        }
        f(&mut dst, &src1, &src2, ds, s1s, s2s, h);
        assert_eq!(
            dst, want,
            "{name} width={width} h={h} ds={ds} s1={s1s} s2={s2s} seed={seed:#x}"
        );
    }

    fn check_l4(
        name: &str,
        f: L4Fn,
        avg: bool,
        no_rnd: bool,
        width: usize,
        h: i32,
        ds: isize,
        s1s: isize,
        s2s: isize,
        s3s: isize,
        s4s: isize,
        seed: u32,
        random_dst: bool,
    ) {
        let rows = h.max(0) as usize + 2;
        let mut dst = vec![0xA5u8; ds as usize * rows + 16];
        let mut src1 = vec![0u8; s1s as usize * rows + 16];
        let mut src2 = vec![0u8; s2s as usize * rows + 16];
        let mut src3 = vec![0u8; s3s as usize * rows + 16];
        let mut src4 = vec![0u8; s4s as usize * rows + 16];
        let mut st = seed;
        fill_random(&mut src1, &mut st);
        fill_random(&mut src2, &mut st);
        fill_random(&mut src3, &mut st);
        fill_random(&mut src4, &mut st);
        if random_dst {
            fill_random(&mut dst, &mut st);
        }
        let bias = if no_rnd { 1 } else { 2 };
        // Two-pass write order, exactly like the C 16-wide kernels (see
        // check_l2).
        let mut want = dst.clone();
        let passes: [(usize, usize); 2] = [(0, width.min(8)), (8, width.saturating_sub(8))];
        for (off, w) in passes {
            if w == 0 {
                continue;
            }
            for i in 0..h.max(0) {
                let d = i as usize * ds as usize + off;
                let s1 = i as usize * s1s as usize;
                let s2 = i as usize * s2s as usize;
                let s3 = i as usize * s3s as usize;
                let s4 = i as usize * s4s as usize;
                for x in 0..w {
                    let v = ((u32::from(src1[s1 + off + x])
                        + u32::from(src2[s2 + off + x])
                        + u32::from(src3[s3 + off + x])
                        + u32::from(src4[s4 + off + x])
                        + bias)
                        >> 2) as u8;
                    want[d + x] = if avg { ref_rnd_avg(want[d + x], v) } else { v };
                }
            }
        }
        f(
            &mut dst, &src1, &src2, &src3, &src4, ds, s1s, s2s, s3s, s4s, h,
        );
        assert_eq!(
            dst, want,
            "{name} width={width} h={h} ds={ds} s1={s1s} s2={s2s} s3={s3s} s4={s4s} seed={seed:#x}"
        );
    }

    #[test]
    fn l2_kernels_match_byte_reference() {
        let mut n = 0usize;
        for &(name, f, avg) in &L2_FNS {
            let width = if name.contains("16") { 16 } else { 8 };
            for &h in &HEIGHTS {
                for &(ds, s1s, s2s, _, _) in &GEOM {
                    for &seed in &SEEDS {
                        check_l2(name, f, avg, width, h, ds, s1s, s2s, seed, seed == SEEDS[2]);
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, 4 * 10 * 8 * 3);
    }

    #[test]
    fn l4_kernels_match_byte_reference() {
        let mut n = 0usize;
        for &(name, f, avg, no_rnd) in &L4_FNS {
            let width = if name.contains("16") { 16 } else { 8 };
            for &h in &HEIGHTS {
                for &(ds, s1s, s2s, s3s, s4s) in &GEOM {
                    for &seed in &SEEDS {
                        check_l4(
                            name,
                            f,
                            avg,
                            no_rnd,
                            width,
                            h,
                            ds,
                            s1s,
                            s2s,
                            s3s,
                            s4s,
                            seed,
                            seed == SEEDS[2],
                        );
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, 8 * 10 * 8 * 3);
    }

    /// Hand-computed known answers (independent of the SWAR machinery).
    #[test]
    fn l2_known_answer_vectors() {
        let s1 = [0xFEu8; 8];
        let s2 = [0x01u8; 8];
        let mut dst = vec![0u8; 8];
        put_no_rnd_pixels8_l2_8(&mut dst, &s1, &s2, 8, 8, 8, 1);
        assert_eq!(dst, [0x7F; 8]); // (254 + 1) >> 1
        let mut dst = vec![0u8; 8];
        avg_no_rnd_pixels8_l2_8(&mut dst, &s1, &s2, 8, 8, 8, 1);
        assert_eq!(dst, [64u8; 8]); // (0 + 127 + 1) >> 1
        let mut dst = vec![0xA5u8; 8];
        avg_no_rnd_pixels8_l2_8(&mut dst, &s1, &s2, 8, 8, 8, 1);
        assert_eq!(dst, [146u8; 8]); // (165 + 127 + 1) >> 1
    }

    #[test]
    fn l4_known_answer_vectors() {
        let s1 = [0xFEu8; 8];
        let s2 = [0x00u8; 8];
        let s3 = [0x00u8; 8];
        let s4 = [0x00u8; 8];
        let mut dst = vec![0u8; 8];
        put_pixels8_l4_8(&mut dst, &s1, &s2, &s3, &s4, 8, 8, 8, 8, 8, 1);
        assert_eq!(dst, [64u8; 8]); // (254 + 2) >> 2
        let mut dst = vec![0u8; 8];
        put_no_rnd_pixels8_l4_8(&mut dst, &s1, &s2, &s3, &s4, 8, 8, 8, 8, 8, 1);
        assert_eq!(dst, [63u8; 8]); // (254 + 1) >> 2
        let mut dst = vec![0xA5u8; 8];
        avg_pixels8_l4_8(&mut dst, &s1, &s2, &s3, &s4, 8, 8, 8, 8, 8, 1);
        assert_eq!(dst, [115u8; 8]); // (165 + 64 + 1) >> 1
        let mut dst = vec![0u8; 8];
        avg_no_rnd_pixels8_l4_8(&mut dst, &s1, &s2, &s3, &s4, 8, 8, 8, 8, 8, 1);
        assert_eq!(dst, [32u8; 8]); // (0 + 63 + 1) >> 1
    }

    #[test]
    fn put_no_rnd_pixels8_8_c_alias() {
        // the C #define aliases pel_template.c's put_pixels8_8_c: a plain
        // copy of h rows of 8 bytes, NOT an average.
        let src: Vec<u8> = (0..64).map(|i| (i * 7 + 3) as u8).collect();
        let mut dst = vec![0xA5u8; 64];
        put_no_rnd_pixels8_8_c(&mut dst, &src, 16, 3);
        let mut want = vec![0xA5u8; 64];
        for i in 0..3 {
            want[i * 16..i * 16 + 8].copy_from_slice(&src[i * 16..i * 16 + 8]);
        }
        assert_eq!(dst, want);
    }

    #[test]
    fn zero_and_negative_h_write_nothing() {
        for &h in &[0i32, -1, -17] {
            let src = vec![0x5Au8; 128];
            let mut dst = vec![0xA5u8; 128];
            put_no_rnd_pixels8_l2_8(&mut dst, &src, &src, 8, 8, 8, h);
            avg_no_rnd_pixels16_l2_8(&mut dst, &src, &src, 8, 8, 8, h);
            put_pixels8_l4_8(&mut dst, &src, &src, &src, &src, 8, 8, 8, 8, 8, h);
            avg_no_rnd_pixels16_l4_8(&mut dst, &src, &src, &src, &src, 8, 8, 8, 8, 8, h);
            assert!(dst.iter().all(|&b| b == 0xA5), "h={h}");
        }
    }

    #[test]
    #[should_panic(expected = "range end index 8 out of range")]
    fn short_dst_panics() {
        let mut dst = vec![0u8; 4];
        let src = vec![0u8; 16];
        put_no_rnd_pixels8_l2_8(&mut dst, &src, &src, 8, 8, 8, 1);
    }

    #[test]
    #[should_panic(expected = "negative stride row offset")]
    fn negative_stride_panics() {
        let mut dst = vec![0u8; 64];
        let src = vec![0u8; 64];
        avg_no_rnd_pixels8_l2_8(&mut dst, &src, &src, -8, 8, 8, 2);
    }
}
