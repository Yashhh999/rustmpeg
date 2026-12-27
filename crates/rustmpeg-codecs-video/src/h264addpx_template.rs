//! H.264 transform-bypass residual addition - literal port of
//! `libavcodec/h264addpx_template.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`ff_h264_add_pixels4_8_c`] / [`ff_h264_add_pixels8_8_c`] - the
//!   `BIT_DEPTH 8` instantiation (`pixel = uint8_t`, `dctcoef = int16_t`).
//! * [`ff_h264_add_pixels4_16_c`] / [`ff_h264_add_pixels8_16_c`] - the
//!   `BIT_DEPTH 16` instantiation (`pixel = uint16_t`, `dctcoef = int32_t`).
//!
//! # Instantiation
//!
//! Upstream this file is a *template*: `libavcodec/h264dsp.c` `#include`s it
//! twice, with `BIT_DEPTH 8` and `BIT_DEPTH 16` **only** (unlike
//! `h264dsp_template.c`, which is instantiated at 8/9/10/12/14).  `FUNCC`
//! appends `_<BIT_DEPTH>_c`, giving the four symbols above.
//! `ff_h264dsp_init` installs them as
//! `H264DSPContext::add_pixels4_clear` / `add_pixels8_clear`: the 16-bit pair
//! when `8 < bit_depth <= 16`, the 8-bit pair otherwise.
//!
//! The only call sites are the transform-bypass (lossless) paths:
//! `hl_decode_mb_predict_luma` / `hl_decode_mb_idct_luma` in
//! `libavcodec/h264_mb.c` (intra 4x4 / 8x8 / 16x16 luma) and the inter chroma
//! path of `hl_decode_mb` in `libavcodec/h264_mb_template.c`, selected when
//! `sps->transform_bypass` is set (e.g. x264 `-qp 0`, which signals the
//! High 4:4:4 family of profiles).  The residual block is added straight to
//! the prediction without an IDCT and then zeroed.
//!
//! # Mapping onto the local model
//!
//! C passes `uint8_t *_dst`, `int16_t *_src` and a `ptrdiff_t stride` in
//! bytes.  The Rust kernels take `dst: &mut [u8]` / `&mut [u16]` (block at
//! row 0, column 0), `src: &mut [i16]` / `&mut [i32]` (the coefficient
//! block) and `stride: isize` (bytes).  Row `r`, column `c` is element
//! `r * (stride / sizeof(pixel)) + c`.  The C pointer walks (`dst += stride`,
//! `src += 4` / `src += 8`) become slice indices; out-of-bounds accesses
//! panic where C would corrupt memory.
//!
//! The pixel update is the C expression `dst[j] += (unsigned)src[j]`
//! evaluated literally: the signed `dctcoef` is cast to `unsigned int`
//! (32-bit, sign-extended), added to the zero-extended pixel in 32-bit
//! unsigned arithmetic, and truncated back to the pixel width.  This is
//! plain modular addition (`wrapping_add` at the pixel width) - **no**
//! saturation and **no** `av_clip_pixel`: out-of-range residuals wrap.
//!
//! # Traps
//!
//! * `stride /= sizeof(pixel)` divides by **1** (8-bit) or **2** (16-bit) -
//!   `sizeof(pixel)`, *not* `PIXELSIZE` (8/16, which is `sizeof(pixel4)`).
//!   A 9-byte stride stays 9 pixels at 8-bit but truncates to 4 at 16-bit.
//! * The 16-bit instantiation keeps the C signature `int16_t *block`
//!   (`H264DSPContext::add_pixels4_clear` is declared with `int16_t *` for
//!   all bit depths) but reinterprets it as `int32_t *`: the block really is
//!   `dctcoef`-sized.  `h264_mb.c`'s `dctcoef_get` / `dctcoef_set` cast
//!   `sl->mb` to `int32_t *` when `pixel_shift != 0`.  The Rust port takes
//!   `&mut [i32]` - the type-safe rendering of the reinterpretation.
//! * The trailing `memset(_src, 0, sizeof(dctcoef) * N)` uses the *original*
//!   `_src` pointer (not the advanced `src`) and zeroes exactly 16
//!   (`pixels4`) or 64 (`pixels8`) `dctcoef`: 32/128 bytes at 8-bit, 64/256
//!   bytes at 16-bit.  A longer Rust slice keeps its tail (matching C).
//! * `dst[0] += (unsigned)src[0]` promotes the `uint8_t`/`uint16_t` pixel to
//!   `int`, then converts to `unsigned int` for the addition; the result
//!   truncates modulo 256 / 65536.  Negative residuals therefore wrap
//!   (`255 + 1 == 0`, `0 + (-1) == 255`), they do not saturate.
//!
//! # Documented limits
//!
//! * The architecture-specific overrides (`ff_h264dsp_init_x86` etc.) are not
//!   ported; SIMD kernels belong to `rustmpeg-simd`.  These scalar functions
//!   are the C reference path and are bit-exact with the asm kernels for all
//!   valid inputs.
//! * C takes `ptrdiff_t stride` and supports negative strides when the caller
//!   points at the last row of a larger buffer.  A safe Rust slice cannot
//!   address memory before its start, so only non-negative strides are
//!   supported; a negative stride panics with a clear message (same
//!   convention as `mpeg4videodsp.rs`).
//! * C does not bounds-check: `dst` must hold `(rows - 1) * pixel_stride +
//!   width` elements and `src` at least 16 / 64 elements.  Rust panics on
//!   violation.
//! * No alignment requirement: the scalar C path performs plain element
//!   accesses only (the `align 16` comments in `h264dsp.h` are for SIMD).
//! * `stride == 0` is well-defined (all rows accumulate into row 0), matching
//!   C; it is exercised by the oracle battery.

// Literal port of C pointer arithmetic and C identifier spelling, so the
// pedantic lints below are inherent here (same convention as mpeg4videodsp.rs).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names
)]

/// Assert a non-negative stride and widen it. Private so the public kernels
/// do not trip `clippy::missing_panics_doc`.
#[inline]
fn nonneg_stride(stride: isize) -> usize {
    assert!(
        stride >= 0,
        "negative stride {stride} cannot be addressed by a Rust slice"
    );
    stride as usize
}

/// `ff_h264_add_pixels4_8_c` (h264addpx_template.c, `BIT_DEPTH 8`):
/// `dst[j] += (unsigned)src[j]` over a 4x4 block, then zero the 16
/// coefficients.
///
/// * `dst` - 4 rows of 4 `uint8_t` pixels; row `r` starts at element
///   `r * stride` (the C byte stride is unchanged: `sizeof(uint8_t) == 1`).
/// * `src` - 16 `int16_t` coefficients, row-major; zeroed on return
///   (`memset(_src, 0, sizeof(dctcoef) * 16)`).
/// * `stride` - byte stride (C `ptrdiff_t`), must be >= 0.
///
/// # Panics
///
/// Panics if `stride < 0`, if `dst` is shorter than `3 * stride + 4`, or if
/// `src` is shorter than 16 (C reads/writes out of bounds in these cases).
pub fn ff_h264_add_pixels4_8_c(dst: &mut [u8], src: &mut [i16], stride: isize) {
    // C: stride /= sizeof(pixel); sizeof(uint8_t) == 1.
    let stride = nonneg_stride(stride);

    for i in 0..4 {
        let row = i * stride; // C: dst += stride; src += 4;
        for j in 0..4 {
            // C: dst[j] += (unsigned)src[j];
            // (unsigned int add, truncation to uint8_t). `u32::from`
            // zero-extends the pixel; `as u32` sign-extends the i16 exactly
            // like the C integer promotion followed by the (unsigned) cast.
            dst[row + j] = (u32::from(dst[row + j]).wrapping_add(src[i * 4 + j] as u32)) as u8;
        }
    }

    // C: memset(_src, 0, sizeof(dctcoef) * 16);
    src[..16].fill(0);
}

/// `ff_h264_add_pixels8_8_c` (h264addpx_template.c, `BIT_DEPTH 8`):
/// `dst[j] += (unsigned)src[j]` over an 8x8 block, then zero the 64
/// coefficients.
///
/// * `dst` - 8 rows of 8 `uint8_t` pixels; row `r` starts at element
///   `r * stride`.
/// * `src` - 64 `int16_t` coefficients, row-major; zeroed on return
///   (`memset(_src, 0, sizeof(dctcoef) * 64)`).
/// * `stride` - byte stride (C `ptrdiff_t`), must be >= 0.
///
/// # Panics
///
/// Panics if `stride < 0`, if `dst` is shorter than `7 * stride + 8`, or if
/// `src` is shorter than 64 (C reads/writes out of bounds in these cases).
pub fn ff_h264_add_pixels8_8_c(dst: &mut [u8], src: &mut [i16], stride: isize) {
    // C: stride /= sizeof(pixel); sizeof(uint8_t) == 1.
    let stride = nonneg_stride(stride);

    for i in 0..8 {
        let row = i * stride; // C: dst += stride; src += 8;
        for j in 0..8 {
            // C: dst[j] += (unsigned)src[j];
            dst[row + j] = (u32::from(dst[row + j]).wrapping_add(src[i * 8 + j] as u32)) as u8;
        }
    }

    // C: memset(_src, 0, sizeof(dctcoef) * 64);
    src[..64].fill(0);
}

/// `ff_h264_add_pixels4_16_c` (h264addpx_template.c, `BIT_DEPTH 16`):
/// `dst[j] += (unsigned)src[j]` over a 4x4 block, then zero the 16
/// coefficients.
///
/// * `dst` - 4 rows of 4 `uint16_t` pixels; row `r` starts at element
///   `r * (stride / 2)` (C `stride /= sizeof(uint16_t)`, truncating).
/// * `src` - 16 `int32_t` coefficients, row-major; zeroed on return
///   (`memset(_src, 0, sizeof(dctcoef) * 16)` = 64 bytes).  Note the C
///   signature still says `int16_t *` - see the module docs.
/// * `stride` - byte stride (C `ptrdiff_t`), must be >= 0.
///
/// # Panics
///
/// Panics if `stride < 0`, if `dst` is shorter than `3 * (stride / 2) + 4`,
/// or if `src` is shorter than 16 (C reads/writes out of bounds in these
/// cases).
pub fn ff_h264_add_pixels4_16_c(dst: &mut [u16], src: &mut [i32], stride: isize) {
    // C: stride /= sizeof(pixel); sizeof(uint16_t) == 2 (truncating division).
    let stride = nonneg_stride(stride) / 2;

    for i in 0..4 {
        let row = i * stride; // C: dst += stride; src += 4;
        for j in 0..4 {
            // C: dst[j] += (unsigned)src[j];
            // (unsigned int add, truncation to uint16_t; see the 8-bit fn)
            dst[row + j] = (u32::from(dst[row + j]).wrapping_add(src[i * 4 + j] as u32)) as u16;
        }
    }

    // C: memset(_src, 0, sizeof(dctcoef) * 16);
    src[..16].fill(0);
}

/// `ff_h264_add_pixels8_16_c` (h264addpx_template.c, `BIT_DEPTH 16`):
/// `dst[j] += (unsigned)src[j]` over an 8x8 block, then zero the 64
/// coefficients.
///
/// * `dst` - 8 rows of 8 `uint16_t` pixels; row `r` starts at element
///   `r * (stride / 2)`.
/// * `src` - 64 `int32_t` coefficients, row-major; zeroed on return
///   (`memset(_src, 0, sizeof(dctcoef) * 64)` = 256 bytes).
/// * `stride` - byte stride (C `ptrdiff_t`), must be >= 0.
///
/// # Panics
///
/// Panics if `stride < 0`, if `dst` is shorter than `7 * (stride / 2) + 8`,
/// or if `src` is shorter than 64 (C reads/writes out of bounds in these
/// cases).
pub fn ff_h264_add_pixels8_16_c(dst: &mut [u16], src: &mut [i32], stride: isize) {
    // C: stride /= sizeof(pixel); sizeof(uint16_t) == 2 (truncating division).
    let stride = nonneg_stride(stride) / 2;

    for i in 0..8 {
        let row = i * stride; // C: dst += stride; src += 8;
        for j in 0..8 {
            // C: dst[j] += (unsigned)src[j];
            dst[row + j] = (u32::from(dst[row + j]).wrapping_add(src[i * 8 + j] as u32)) as u16;
        }
    }

    // C: memset(_src, 0, sizeof(dctcoef) * 64);
    src[..64].fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_pixels4_8_known_answers() {
        // Tight stride: each row adds its own 4 coefficients.
        let mut dst = [0u8; 16];
        let mut src = [1i16; 16];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        assert_eq!(dst, [1u8; 16]);
        assert_eq!(src, [0i16; 16]);

        // Modular wrap-around, no clipping: 255 + 1 == 0.
        let mut dst = [255u8; 16];
        let mut src = [1i16; 16];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        assert_eq!(dst, [0u8; 16]);

        // Negative residual: 0 + (-1) == 255.
        let mut dst = [0u8; 16];
        let mut src = [-1i16; 16];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        assert_eq!(dst, [255u8; 16]);

        // No saturation: 200 + 100 = 300 -> 44 (not 255).
        let mut dst = [200u8; 16];
        let mut src = [100i16; 16];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        assert_eq!(dst, [44u8; 16]);

        // i16 extremes: 0 + (-32768) -> 0 (low byte of 0xFFFF8000).
        let mut dst = [0u8; 16];
        let mut src = [i16::MIN; 16];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        assert_eq!(dst, [0u8; 16]);
        // 0 + 32767 -> 255 (low byte of 0x00007FFF).
        let mut dst = [0u8; 16];
        let mut src = [i16::MAX; 16];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        assert_eq!(dst, [255u8; 16]);
    }

    #[test]
    fn add_pixels8_8_known_answers() {
        let mut dst = [0u8; 64];
        let mut src = [1i16; 64];
        ff_h264_add_pixels8_8_c(&mut dst, &mut src, 8);
        assert_eq!(dst, [1u8; 64]);
        assert_eq!(src, [0i16; 64]);

        let mut dst = [255u8; 64];
        let mut src = [2i16; 64];
        ff_h264_add_pixels8_8_c(&mut dst, &mut src, 8);
        assert_eq!(dst, [1u8; 64]);

        // Strided rows: stride 16, only the first 8 columns of each row.
        let mut dst = [0u8; 128];
        let mut src = [3i16; 64];
        ff_h264_add_pixels8_8_c(&mut dst, &mut src, 16);
        for i in 0..8 {
            assert_eq!(&dst[i * 16..i * 16 + 8], &[3u8; 8]);
            assert_eq!(&dst[i * 16 + 8..i * 16 + 16], &[0u8; 8]);
        }
    }

    #[test]
    fn add_pixels4_16_known_answers() {
        // 16-bit modular arithmetic: 65535 + 1 == 0.
        let mut dst = [65535u16; 16];
        let mut src = [1i32; 16];
        ff_h264_add_pixels4_16_c(&mut dst, &mut src, 8);
        assert_eq!(dst, [0u16; 16]);
        assert_eq!(src, [0i32; 16]);

        let mut dst = [0u16; 16];
        let mut src = [-1i32; 16];
        ff_h264_add_pixels4_16_c(&mut dst, &mut src, 8);
        assert_eq!(dst, [65535u16; 16]);

        // Values above 16 bits truncate: 1000 + 70000 = 71000 -> 5464.
        let mut dst = [1000u16; 16];
        let mut src = [70000i32; 16];
        ff_h264_add_pixels4_16_c(&mut dst, &mut src, 8);
        assert_eq!(dst, [5464u16; 16]);

        // i32 extremes: 0 + 0x80000000 -> 0, 0 + 0x7FFFFFFF -> 0xFFFF.
        let mut dst = [0u16; 16];
        let mut src = [i32::MIN; 16];
        ff_h264_add_pixels4_16_c(&mut dst, &mut src, 8);
        assert_eq!(dst, [0u16; 16]);
        let mut dst = [0u16; 16];
        let mut src = [i32::MAX; 16];
        ff_h264_add_pixels4_16_c(&mut dst, &mut src, 8);
        assert_eq!(dst, [65535u16; 16]);
    }

    #[test]
    fn add_pixels8_16_known_answers() {
        let mut dst = [0u16; 64];
        let mut src = [1i32; 64];
        ff_h264_add_pixels8_16_c(&mut dst, &mut src, 16);
        assert_eq!(dst, [1u16; 64]);
        assert_eq!(src, [0i32; 64]);

        let mut dst = [65535u16; 64];
        let mut src = [-2i32; 64];
        ff_h264_add_pixels8_16_c(&mut dst, &mut src, 16);
        assert_eq!(dst, [65533u16; 64]);
    }

    #[test]
    fn stride_zero_accumulates_into_row0() {
        // C: stride /= sizeof(pixel) == 0 -> all 4 rows add into dst[0..4].
        let mut dst = [0u8; 8];
        let mut src = [1i16; 16];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 0);
        assert_eq!(dst[..4], [4u8; 4]); // 4 rows * 1
        assert_eq!(dst[4..], [0u8; 4]); // untouched
    }

    #[test]
    fn stride_truncation() {
        // 16-bit: stride /= 2 (truncating). 9 bytes -> 4 pixels.
        let mut dst = [0u16; 32];
        let mut src = [1i32; 16];
        ff_h264_add_pixels4_16_c(&mut dst, &mut src, 9);
        assert_eq!(dst[..16], [1u16; 16]); // rows at 0, 4, 8, 12
        assert_eq!(dst[16..], [0u16; 16]); // untouched

        // 8-bit: stride /= 1, a 9-byte stride stays 9 pixels.
        let mut dst = [0u8; 40];
        let mut src = [1i16; 16];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 9);
        for i in 0..4 {
            assert_eq!(&dst[i * 9..i * 9 + 4], &[1u8; 4]);
        }
        // gaps and tail untouched
        assert_eq!(&dst[4..9], &[0u8; 5]);
        assert_eq!(&dst[31..], &[0u8; 9]);
    }

    #[test]
    fn memset_only_first_block() {
        // pixels4 zeroes exactly 16 dctcoef; a longer slice keeps its tail.
        let mut dst = [0u8; 16];
        let mut src = [7i16; 20];
        ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        assert_eq!(src[..16], [0i16; 16]);
        assert_eq!(src[16..], [7i16; 4]);

        // pixels8 zeroes all 64.
        let mut dst = [0u8; 64];
        let mut src = [7i16; 64];
        ff_h264_add_pixels8_8_c(&mut dst, &mut src, 8);
        assert_eq!(src, [0i16; 64]);

        // 16-bit pixels4: 16 i32 = 64 bytes, tail kept.
        let mut dst = [0u16; 16];
        let mut src = [7i32; 20];
        ff_h264_add_pixels4_16_c(&mut dst, &mut src, 8);
        assert_eq!(src[..16], [0i32; 16]);
        assert_eq!(src[16..], [7i32; 4]);
    }

    #[test]
    fn panics_on_bad_inputs() {
        // Negative stride (C would walk backwards; a Rust slice cannot).
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u8; 16];
            let mut src = [0i16; 16];
            ff_h264_add_pixels4_8_c(&mut dst, &mut src, -4);
        }));
        assert!(r.is_err(), "p4_8 negative stride must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u16; 16];
            let mut src = [0i32; 16];
            ff_h264_add_pixels4_16_c(&mut dst, &mut src, -8);
        }));
        assert!(r.is_err(), "p4_16 negative stride must panic");

        // Short dst.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u8; 3]; // need 3 * 4 + 4 = 16
            let mut src = [0i16; 16];
            ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        }));
        assert!(r.is_err(), "p4_8 short dst must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u16; 7]; // need 7 * 8 + 8 = 64
            let mut src = [0i32; 64];
            ff_h264_add_pixels8_16_c(&mut dst, &mut src, 16);
        }));
        assert!(r.is_err(), "p8_16 short dst must panic");

        // Short src.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u8; 16];
            let mut src = [0i16; 15];
            ff_h264_add_pixels4_8_c(&mut dst, &mut src, 4);
        }));
        assert!(r.is_err(), "p4_8 short src must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u8; 64];
            let mut src = [0i16; 63];
            ff_h264_add_pixels8_8_c(&mut dst, &mut src, 8);
        }));
        assert!(r.is_err(), "p8_8 short src must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u16; 16];
            let mut src = [0i32; 15];
            ff_h264_add_pixels4_16_c(&mut dst, &mut src, 8);
        }));
        assert!(r.is_err(), "p4_16 short src must panic");
    }
}
