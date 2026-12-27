//! Half-pel "linear" (`l2`) pixel kernels — literal port of
//! `libavcodec/hpel_template.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! `hpel_template.c` is a preprocessor template. Upstream `#define`s
//! `BIT_DEPTH 8` and `#include`s it from `libavcodec/hpeldsp.c` and
//! `libavcodec/qpeldsp.c` — the *only* instantiation (the 2014 commit
//! "dsputil: Move hpel_template #include out of dsputil_template" notes
//! "it is only used in the 8-bit case"). With
//! `FUNC(n) = n ## _ ## BIT_DEPTH` (`bit_depth_template.c`) it
//! instantiates, for each of the two ops (`op_put`: `a = b`,
//! `op_avg`: `a = rnd_avg_pixel4(a, b)`), four widths:
//!
//! | op  | 2                    | 4                    | 8                    | 16                   |
//! |-----|----------------------|----------------------|----------------------|----------------------|
//! | put | [`put_pixels2_l2_8`]  | [`put_pixels4_l2_8`]  | [`put_pixels8_l2_8`]  | [`put_pixels16_l2_8`] |
//! | avg | [`avg_pixels2_l2_8`]  | [`avg_pixels4_l2_8`]  | [`avg_pixels8_l2_8`]  | [`avg_pixels16_l2_8`] |
//!
//! `pixels16_l2` is two `pixels8_l2` calls (offset `8 * sizeof(pixel)`).
//! `qpeldsp.c` additionally exports the `int`-stride wrapper
//! [`ff_put_pixels8_l2_8`]. This module also ports the `BIT_DEPTH > 8`
//! branch (`pixel = uint16_t`, `pixel4 = uint64_t`, `rnd_avg64`) as the
//! `*_16` functions for template completeness, although upstream never
//! builds it.
//!
//! The file transitively includes `libavcodec/rnd_avg.h` (via
//! `bit_depth_template.c`); [`rnd_avg32`]/[`no_rnd_avg32`] and
//! [`rnd_avg64`]/[`no_rnd_avg64`] are ported verbatim.
//!
//! # The C template model
//!
//! ```c
//! #define DEF_HPEL(OPNAME, OP)                                        \
//! static inline void FUNC(OPNAME ## _pixels8_l2)(uint8_t *dst,        \
//!        const uint8_t *src1, const uint8_t *src2,                    \
//!        ptrdiff_t dst_stride, ptrdiff_t src_stride1,                 \
//!        ptrdiff_t src_stride2, int h)                                \
//! { int i; for (i = 0; i < h; i++) {                                  \
//!     pixel4 a, b;                                                    \
//!     a = AV_RN4P(&src1[i * src_stride1]);                            \
//!     b = AV_RN4P(&src2[i * src_stride2]);                            \
//!     OP(*((pixel4 *) &dst[i * dst_stride]), rnd_avg_pixel4(a, b));   \
//!     a = AV_RN4P(&src1[i * src_stride1] + 4 * sizeof(pixel));        \
//!     b = AV_RN4P(&src2[i * src_stride2] + 4 * sizeof(pixel));        \
//!     OP(*((pixel4 *) &dst[i * dst_stride] + 4 * sizeof(pixel)),      \
//!        rnd_avg_pixel4(a, b));                                       \
//! } }
//! /* pixels4_l2: one pixel4; pixels2_l2: one pixel2 (AV_RN2P);
//!    pixels16_l2: two pixels8_l2 at +8*sizeof(pixel). */
//! #define op_avg(a, b) a = rnd_avg_pixel4(a, b)
//! #define op_put(a, b) a = b
//! DEF_HPEL(avg, op_avg)
//! DEF_HPEL(put, op_put)
//! ```
//!
//! # Mapping onto Rust
//!
//! The crate is `#![forbid(unsafe_code)]`, so the C raw-pointer model is
//! replaced by byte slices:
//!
//! * `uint8_t *dst, const uint8_t *src1, const uint8_t *src2` become
//!   `&mut [u8]`, `&[u8]`, `&[u8]`. Row `i` of a plane is the byte range
//!   `[i * stride, i * stride + width)`; each kernel reads and writes
//!   exactly `width` bytes per row. The C `pixel4`/`pixel2` word reads are
//!   native-endian and unaligned-safe.
//! * `ptrdiff_t dst_stride/src_stride1/src_stride2` stay `isize`; `int h`
//!   stays `i32`.
//! * `AV_RN4P`/`AV_RN2P` (native reads) and the `OP(*((pixel4 *) &dst[..]), ..)`
//!   cast stores become [`rustmpeg_util::intreadwrite::av_rn16`]/`av_rn32`/
//!   `av_rn64` and `av_wn16`/`av_wn32`/`av_wn64` — identical native-endian
//!   unaligned-safe word IO. The `op_avg` read-modify-write of the
//!   destination is preserved (read the old word, `rnd_avg`, store).
//!
//! # Documented limits
//!
//! * Negative strides are not supported (a Rust slice cannot address memory
//!   before its start); the row-offset conversion asserts `i * stride >= 0`.
//! * Out-of-bounds accesses are undefined in C; the Rust slices panic
//!   instead. Valid buffers behave identically.
//! * `h <= 0` is a no-op (the C loop does not execute).
//! * The `*_16` high-bit-depth functions are a faithful port of the template
//!   branch but are not instantiated by any upstream caller.
//!
//! # Traps
//!
//! * **`rnd_avg32`/`rnd_avg64` are carry-free bytewise / 16-bit-lane
//!   averages**, not `(a + b + 1) >> 1` on the whole word. The mask is
//!   `~BYTE_VEC32(0x01) = 0xFEFEFEFE` (8-bit lanes) and
//!   `~BYTE_VEC64(0x01) = 0xFFFEFFFEFFFEFFFE` (16-bit lanes) — the 64-bit
//!   mask clears the LSB of each *16-bit* lane, not each byte.
//! * **`pixels2_l2` reads a `pixel2` (`AV_RN2P`), not a `pixel4`.** For
//!   8-bit that is a `u16` zero-extended to `u32` before `rnd_avg32`; for
//!   16-bit a `u32` zero-extended to `u64` before `rnd_avg64`. Reading a
//!   full `pixel4` would over-read.
//! * **`op_avg` averages the destination with the rounding `rnd_avg`:**
//!   `dst = rnd_avg(rnd_avg(src1, src2), dst_old)` (commutative, so argument
//!   order is irrelevant). `op_put` overwrites.
//! * **`pixels16_l2` is two `pixels8_l2` passes**, not a single 16-byte
//!   loop; the port preserves the two-call structure (bit-identical).
//! * The 8-bit `pixels2_l2` result is truncated to `u16` on store; the high
//!   16 bits of the intermediate `u32` are always zero.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use rustmpeg_util::intreadwrite::{av_rn16, av_rn32, av_rn64, av_wn16, av_wn32, av_wn64};

// ---------------------------------------------------------------------------
// libavcodec/rnd_avg.h (included by bit_depth_template.c).
// ---------------------------------------------------------------------------

/// `static inline uint32_t rnd_avg32(uint32_t a, uint32_t b)`
/// (`rnd_avg.h`): carry-free rounded average, per 8-bit lane.
#[inline]
#[must_use]
pub fn rnd_avg32(a: u32, b: u32) -> u32 {
    (a | b) - (((a ^ b) & !0x0101_0101u32) >> 1)
}

/// `static inline uint32_t no_rnd_avg32(uint32_t a, uint32_t b)`
/// (`rnd_avg.h`): carry-free truncating average, per 8-bit lane.
#[inline]
#[must_use]
pub fn no_rnd_avg32(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) & !0x0101_0101u32) >> 1)
}

/// `static inline uint64_t rnd_avg64(uint64_t a, uint64_t b)`
/// (`rnd_avg.h`): carry-free rounded average, per 16-bit lane.
#[inline]
#[must_use]
pub fn rnd_avg64(a: u64, b: u64) -> u64 {
    (a | b) - (((a ^ b) & !0x0001_0001_0001_0001u64) >> 1)
}

/// `static inline uint64_t no_rnd_avg64(uint64_t a, uint64_t b)`
/// (`rnd_avg.h`): carry-free truncating average, per 16-bit lane.
#[inline]
#[must_use]
pub fn no_rnd_avg64(a: u64, b: u64) -> u64 {
    (a & b) + (((a ^ b) & !0x0001_0001_0001_0001u64) >> 1)
}

/// Byte offset of row `row` at `stride` (C `row * stride`, `ptrdiff_t`).
///
/// A Rust slice cannot address memory before its start, so a negative
/// offset (negative stride) is rejected instead of wrapping.
#[inline]
fn row_off(row: i32, stride: isize) -> usize {
    let off = row as isize * stride;
    assert!(
        off >= 0,
        "negative stride row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

/// `op_put`/`op_avg` for one 32-bit `pixel4` (8-bit depth) at byte `off`.
#[inline]
fn op32<const AVG: bool>(new: u32, dst: &mut [u8], off: usize) {
    if AVG {
        let old = av_rn32(&dst[off..off + 4]);
        av_wn32(&mut dst[off..off + 4], rnd_avg32(new, old));
    } else {
        av_wn32(&mut dst[off..off + 4], new);
    }
}

/// `op_put`/`op_avg` for one 64-bit `pixel4` (16-bit depth) at byte `off`.
#[inline]
fn op64<const AVG: bool>(new: u64, dst: &mut [u8], off: usize) {
    if AVG {
        let old = av_rn64(&dst[off..off + 8]);
        av_wn64(&mut dst[off..off + 8], rnd_avg64(new, old));
    } else {
        av_wn64(&mut dst[off..off + 8], new);
    }
}

// ---------------------------------------------------------------------------
// BIT_DEPTH 8 — the instantiation upstream actually builds.
// ---------------------------------------------------------------------------

/// `put/avg_pixels8_l2_8`: two `pixel4` (u32) rounded averages per row.
#[inline]
fn pixels8_l2_8_core<const AVG: bool>(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    for i in 0..h {
        let d = row_off(i, dst_stride);
        let a = row_off(i, src_stride1);
        let b = row_off(i, src_stride2);
        let n0 = rnd_avg32(av_rn32(&src1[a..a + 4]), av_rn32(&src2[b..b + 4]));
        op32::<AVG>(n0, dst, d);
        let n1 = rnd_avg32(av_rn32(&src1[a + 4..a + 8]), av_rn32(&src2[b + 4..b + 8]));
        op32::<AVG>(n1, dst, d + 4);
    }
}

/// `put/avg_pixels4_l2_8`: one `pixel4` (u32) rounded average per row.
#[inline]
fn pixels4_l2_8_core<const AVG: bool>(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    for i in 0..h {
        let d = row_off(i, dst_stride);
        let a = row_off(i, src_stride1);
        let b = row_off(i, src_stride2);
        let n = rnd_avg32(av_rn32(&src1[a..a + 4]), av_rn32(&src2[b..b + 4]));
        op32::<AVG>(n, dst, d);
    }
}

/// `put/avg_pixels2_l2_8`: one `pixel2` (u16, `AV_RN2P`) per row.
///
/// The C reads a `u16` (`AV_RN16`), zero-extends it to the `pixel4` `u32`,
/// applies `rnd_avg32`, and stores the low `u16` back. The high 16 bits of
/// the intermediate are always zero.
#[inline]
fn pixels2_l2_8_core<const AVG: bool>(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    for i in 0..h {
        let d = row_off(i, dst_stride);
        let a = row_off(i, src_stride1);
        let b = row_off(i, src_stride2);
        let n = rnd_avg32(
            u32::from(av_rn16(&src1[a..a + 2])),
            u32::from(av_rn16(&src2[b..b + 2])),
        );
        if AVG {
            let old = u32::from(av_rn16(&dst[d..d + 2]));
            av_wn16(&mut dst[d..d + 2], rnd_avg32(n, old) as u16);
        } else {
            av_wn16(&mut dst[d..d + 2], n as u16);
        }
    }
}

/// `put/avg_pixels16_l2_8`: two `pixels8_l2_8` passes at `+8 * sizeof(pixel)`.
#[inline]
fn pixels16_l2_8_core<const AVG: bool>(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    pixels8_l2_8_core::<AVG>(dst, src1, src2, dst_stride, src_stride1, src_stride2, h);
    pixels8_l2_8_core::<AVG>(
        &mut dst[8..],
        &src1[8..],
        &src2[8..],
        dst_stride,
        src_stride1,
        src_stride2,
        h,
    );
}

/// Generate the `put`/`avg` public pair for one width from a private core.
macro_rules! def_hpel_l2 {
    ($put:ident, $avg:ident, $core:ident) => {
        /// `static inline void FUNC(OPNAME ## _pixelsN_l2)(...)`, `op_put`.
        #[inline]
        pub fn $put(
            dst: &mut [u8],
            src1: &[u8],
            src2: &[u8],
            dst_stride: isize,
            src_stride1: isize,
            src_stride2: isize,
            h: i32,
        ) {
            $core::<false>(dst, src1, src2, dst_stride, src_stride1, src_stride2, h);
        }

        /// `static inline void FUNC(OPNAME ## _pixelsN_l2)(...)`, `op_avg`.
        #[inline]
        pub fn $avg(
            dst: &mut [u8],
            src1: &[u8],
            src2: &[u8],
            dst_stride: isize,
            src_stride1: isize,
            src_stride2: isize,
            h: i32,
        ) {
            $core::<true>(dst, src1, src2, dst_stride, src_stride1, src_stride2, h);
        }
    };
}

def_hpel_l2!(put_pixels2_l2_8, avg_pixels2_l2_8, pixels2_l2_8_core);
def_hpel_l2!(put_pixels4_l2_8, avg_pixels4_l2_8, pixels4_l2_8_core);
def_hpel_l2!(put_pixels8_l2_8, avg_pixels8_l2_8, pixels8_l2_8_core);
def_hpel_l2!(put_pixels16_l2_8, avg_pixels16_l2_8, pixels16_l2_8_core);

/// `void ff_put_pixels8_l2_8(uint8_t *dst, const uint8_t *src1,
/// const uint8_t *src2, int dst_stride, int src_stride1, int src_stride2,
/// int h)` — the `int`-stride wrapper `qpeldsp.c` exports around
/// [`put_pixels8_l2_8`].
#[inline]
pub fn ff_put_pixels8_l2_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: i32,
    src_stride1: i32,
    src_stride2: i32,
    h: i32,
) {
    put_pixels8_l2_8(
        dst,
        src1,
        src2,
        dst_stride as isize,
        src_stride1 as isize,
        src_stride2 as isize,
        h,
    );
}

// ---------------------------------------------------------------------------
// BIT_DEPTH > 8 — the template branch upstream never instantiates.
// pixel = uint16_t, pixel2 = uint32_t, pixel4 = uint64_t, rnd_avg64.
// ---------------------------------------------------------------------------

/// `put/avg_pixels8_l2_16`: two `pixel4` (u64) rounded averages per row.
#[inline]
fn pixels8_l2_16_core<const AVG: bool>(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    for i in 0..h {
        let d = row_off(i, dst_stride);
        let a = row_off(i, src_stride1);
        let b = row_off(i, src_stride2);
        let n0 = rnd_avg64(av_rn64(&src1[a..a + 8]), av_rn64(&src2[b..b + 8]));
        op64::<AVG>(n0, dst, d);
        let n1 = rnd_avg64(av_rn64(&src1[a + 8..a + 16]), av_rn64(&src2[b + 8..b + 16]));
        op64::<AVG>(n1, dst, d + 8);
    }
}

/// `put/avg_pixels4_l2_16`: one `pixel4` (u64) rounded average per row.
#[inline]
fn pixels4_l2_16_core<const AVG: bool>(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    for i in 0..h {
        let d = row_off(i, dst_stride);
        let a = row_off(i, src_stride1);
        let b = row_off(i, src_stride2);
        let n = rnd_avg64(av_rn64(&src1[a..a + 8]), av_rn64(&src2[b..b + 8]));
        op64::<AVG>(n, dst, d);
    }
}

/// `put/avg_pixels2_l2_16`: one `pixel2` (u32, `AV_RN2P`) per row.
///
/// The C reads a `u32` (`AV_RN32`), zero-extends it to the `pixel4` `u64`,
/// applies `rnd_avg64`, and stores the low `u32` back. The high 32 bits of
/// the intermediate are always zero.
#[inline]
fn pixels2_l2_16_core<const AVG: bool>(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    for i in 0..h {
        let d = row_off(i, dst_stride);
        let a = row_off(i, src_stride1);
        let b = row_off(i, src_stride2);
        let n = rnd_avg64(
            u64::from(av_rn32(&src1[a..a + 4])),
            u64::from(av_rn32(&src2[b..b + 4])),
        );
        if AVG {
            let old = u64::from(av_rn32(&dst[d..d + 4]));
            av_wn32(&mut dst[d..d + 4], rnd_avg64(n, old) as u32);
        } else {
            av_wn32(&mut dst[d..d + 4], n as u32);
        }
    }
}

/// `put/avg_pixels16_l2_16`: two `pixels8_l2_16` passes at `+8 * sizeof(pixel)`.
#[inline]
fn pixels16_l2_16_core<const AVG: bool>(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
) {
    pixels8_l2_16_core::<AVG>(dst, src1, src2, dst_stride, src_stride1, src_stride2, h);
    pixels8_l2_16_core::<AVG>(
        &mut dst[16..],
        &src1[16..],
        &src2[16..],
        dst_stride,
        src_stride1,
        src_stride2,
        h,
    );
}

def_hpel_l2!(put_pixels2_l2_16, avg_pixels2_l2_16, pixels2_l2_16_core);
def_hpel_l2!(put_pixels4_l2_16, avg_pixels4_l2_16, pixels4_l2_16_core);
def_hpel_l2!(put_pixels8_l2_16, avg_pixels8_l2_16, pixels8_l2_16_core);
def_hpel_l2!(put_pixels16_l2_16, avg_pixels16_l2_16, pixels16_l2_16_core);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // `(a + b + 1) >> 1` is the C rounding average; clippy's `midpoint`
    // suggestion would floor it, so keep the explicit form.
    #[allow(clippy::manual_midpoint)]
    fn rnd_avg_matches_per_lane() {
        let v32 = [
            0u32,
            1,
            0x0101_0101,
            0xFEFE_FEFE,
            0x8080_8080,
            0x1234_5678,
            0xFFFF_FFFF,
            0xDEAD_BEEF,
        ];
        for &a in &v32 {
            for &b in &v32 {
                let mut r = 0u32;
                let mut n = 0u32;
                for k in 0..4 {
                    let xa = ((a >> (8 * k)) & 0xFF) as u8;
                    let ya = ((b >> (8 * k)) & 0xFF) as u8;
                    r |= u32::from(((u32::from(xa) + u32::from(ya) + 1) >> 1) as u8) << (8 * k);
                    n |= u32::from(((u32::from(xa) + u32::from(ya)) >> 1) as u8) << (8 * k);
                }
                assert_eq!(rnd_avg32(a, b), r, "rnd_avg32 {a:x} {b:x}");
                assert_eq!(no_rnd_avg32(a, b), n, "no_rnd_avg32 {a:x} {b:x}");
            }
        }
        let v64 = [
            0u64,
            1,
            0x0001_0001_0001_0001,
            0xFFFE_FFFE_FFFE_FFFE,
            0x8000_8000_8000_8000,
            0x1234_5678_9ABC_DEF0,
            0xFFFF_FFFF_FFFF_FFFF,
        ];
        for &a in &v64 {
            for &b in &v64 {
                let mut r = 0u64;
                let mut n = 0u64;
                for k in 0..4 {
                    let xa = ((a >> (16 * k)) & 0xFFFF) as u16;
                    let ya = ((b >> (16 * k)) & 0xFFFF) as u16;
                    r |= u64::from(((u32::from(xa) + u32::from(ya) + 1) >> 1) as u16) << (16 * k);
                    n |= u64::from(((u32::from(xa) + u32::from(ya)) >> 1) as u16) << (16 * k);
                }
                assert_eq!(rnd_avg64(a, b), r, "rnd_avg64 {a:x} {b:x}");
                assert_eq!(no_rnd_avg64(a, b), n, "no_rnd_avg64 {a:x} {b:x}");
            }
        }
    }

    #[test]
    fn l2_put_avg_basic() {
        // put_pixels8_l2_8: 0x00 vs 0xFF -> 0x80.
        let s1 = [0u8; 8];
        let s2 = [0xFFu8; 8];
        let mut d = [0u8; 8];
        put_pixels8_l2_8(&mut d, &s1, &s2, 8, 8, 8, 1);
        assert_eq!(d, [0x80u8; 8]);
        // avg_pixels8_l2_8: v = 0x80, dst = 0 -> 0x40.
        let mut d = [0u8; 8];
        avg_pixels8_l2_8(&mut d, &s1, &s2, 8, 8, 8, 1);
        assert_eq!(d, [0x40u8; 8]);
        // pixels16_l2 = two pixels8 passes.
        let s1 = [0u8; 16];
        let s2 = [0xFFu8; 16];
        let mut d = [0u8; 16];
        put_pixels16_l2_8(&mut d, &s1, &s2, 16, 16, 16, 1);
        assert_eq!(d, [0x80u8; 16]);
        // pixels2_l2_8 (u16 word), 2 rows of 2 pixels: 0x00 vs 0xFF -> 0x80.
        let s1 = [0u8, 0, 0, 0];
        let s2 = [0xFFu8, 0xFF, 0xFF, 0xFF];
        let mut d = [0u8; 4];
        put_pixels2_l2_8(&mut d, &s1, &s2, 2, 2, 2, 2);
        assert_eq!(d, [0x80u8; 4]);
        // 16-bit pixels2_l2_16 (2 u16 pixels): 0 vs 0xFFFF -> 0x8000.
        let s1 = [0u8; 4];
        let s2 = [0xFFu8; 4];
        let mut d = [0u8; 4];
        put_pixels2_l2_16(&mut d, &s1, &s2, 4, 4, 4, 1);
        assert_eq!(d, [0x00, 0x80, 0x00, 0x80]);
    }

    #[test]
    fn h_non_positive_is_noop() {
        let s = [0x5Au8; 64];
        let mut d = [0xA5u8; 64];
        put_pixels16_l2_8(&mut d, &s, &s, 16, 16, 16, 0);
        avg_pixels8_l2_16(&mut d, &s, &s, 16, 16, 16, -2);
        ff_put_pixels8_l2_8(&mut d, &s, &s, 16, 16, 16, 0);
        assert!(d.iter().all(|&v| v == 0xA5));
    }

    #[test]
    #[should_panic(expected = "negative stride")]
    fn negative_stride_panics() {
        let s = [0u8; 64];
        let mut d = [0u8; 64];
        // h = 2 so row 1 computes offset 1 * (-8) < 0.
        put_pixels8_l2_8(&mut d, &s, &s, -8, 8, 8, 2);
    }
}
