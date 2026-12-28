//! RV60 decoder DSP - literal port of `libavcodec/rv60dsp.c` +
//! `libavcodec/rv60dsp.h` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`ff_rv60_idct4x4_add`] - 4x4 inverse DCT + rounded add, the
//!   13/7/17 coefficient set (`+16 >> 5` per pass).
//! * [`ff_rv60_idct8x8_add`] - 8x8 inverse DCT + rounded add, the
//!   37/48/20/51/43/29/10 coefficient set (`+64 >> 7` per pass).
//! * [`ff_rv60_idct16x16_add`] - 16x16 inverse DCT + rounded add, the
//!   26/14/34 + 31/7/36/20 + 37/35/32/28/23/17/11/4 coefficient set
//!   (`+64 >> 7` per pass); the first pass clips to `int16_t` through
//!   `av_clip_intp2(x, 15)`.
//!
//! # Mapping onto the local model
//!
//! C passes `const int16_t *block`, `uint8_t *dst` and `int dst_stride`.
//! The Rust kernels take `block: &[i16]` (read-only, exactly like the C
//! `const` - the block is never modified), `dst: &mut [u8]` (the block
//! origin at row 0, column 0) and `dst_stride: isize`. Row `r`, column
//! `c` is byte `r * dst_stride + c`.
//!
//! The C `IDCT4X4` / `IDCT8X8` / `IDCT16X16` macros are ported as
//! `macro_rules!` with the same body; the C `STORE` macro redefinition
//! becomes a closure parameter (`|&mut T, i32|`), so both passes share
//! one literal copy of the butterflies exactly like the C source.
//!
//! All arithmetic is 32-bit two's-complement. For `int16_t` block inputs
//! every intermediate fits `i32` (largest `|t|` ~ 1.64e6 for 4x4,
//! ~9.0e6 for 8x8, ~1.25e7 for 16x16), so the butterflies use plain
//! `i32` math - no `wrapping_*` is needed and the result is bit-identical
//! to the C/x86 build for every possible input.
//!
//! # Documented limits
//!
//! * C supports negative strides when the caller points at the last row of
//!   a larger buffer. A safe Rust slice cannot address memory before its
//!   start, so only non-negative strides are supported; a negative stride
//!   panics with a clear message.
//! * C does not bounds-check the pixel / block buffers; Rust panics if
//!   `block.len() < n*n` or `dst.len() < (n-1)*dst_stride + n`.
//! * There is no `ff_rv60dsp_init`: `rv60dsp.h` exports only the three
//!   transform functions and `rv60dec.c` calls them directly (no context
//!   struct, no arch dispatch in this file).
//!
//! # Traps
//!
//! * The transposed indexing: the first pass reads the block *column-wise*
//!   (`block[y + n*k]`, `src_stride = 1`, `src_step = n`) and writes the
//!   scratch *column-major* (`tmp[y + n*k]`); the second pass reads the
//!   scratch *row-wise* (`tmp[y*n + k]`, `src_stride = n`, `src_step = 1`)
//!   and writes `dst[y*stride + k]`. Getting the transposition wrong is
//!   the classic bug.
//! * 4x4/8x8 keep the first pass in `int` scratch (no clipping); 16x16
//!   stores through `av_clip_intp2(x, 15)` into `int16_t tmp[256]`, so the
//!   second pass only ever sees `[-32768, 32767]`.
//! * The rounding constant is added *per pass* (`+16 >> 5` for 4x4,
//!   `+64 >> 7` for 8x8/16x16), not once at the end.
//! * `av_clip_uint8(a + b)` adds the transform output to the destination
//!   pixel *before* clipping; the C `STORE` macro is
//!   `a = av_clip_uint8(a + (b))`.
//! * The 16x16 output permutation is not the natural butterfly order:
//!   outputs 0..7 are `(tm0+tt0) (tm4+tt1) (tm6+tt2) (tm2+tt3) (tm3+tt4)
//!   (tm7+tt5) (tm5+tt6) (tm1+tt7)` and outputs 8..15 are the mirrored
//!   `(tm1-tt7) (tm5-tt6) (tm7-tt5) (tm3-tt4) (tm2-tt3) (tm6-tt2)
//!   (tm4-tt1) (tm0-tt0)`.
//! * `av_clip_intp2` is not shipped by `rustmpeg-util`; the local helper
//!   is the verbatim `av_clip_intp2_c` body (the unsigned wrap-around
//!   range test, not a naive clamp).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::useless_conversion
)]

use rustmpeg_util::char::av_clip_uint8;

/// `av_clip_intp2_c` (`libavutil/common.h`), verbatim:
///
/// ```c
/// if (((unsigned)a + (1U << p)) & ~((2U << p) - 1))
///     return (a >> 31) ^ ((1 << p) - 1);
/// else
///     return a;
/// ```
///
/// The unsigned wrap-around test is what makes `a = -32768` / `a = 32767`
/// (the `int16_t` extremes) pass through unclipped for `p = 15`.
#[inline]
fn av_clip_intp2(a: i32, p: u32) -> i32 {
    if (a as u32).wrapping_add(1u32 << p) & !((2u32 << p) - 1) != 0 {
        (a >> 31) ^ ((1i32 << p) - 1)
    } else {
        a
    }
}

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

/// The C `IDCT4X4` macro, verbatim. `$store` is the C `STORE` macro of the
/// corresponding pass, passed as a closure `|&mut T, i32|`.
macro_rules! idct4x4 {
    ($src:expr, $src_stride:expr, $src_step:expr, $dst:expr, $dst_stride:expr, $dst_step:expr, $store:expr) => {
        for y in 0..4 {
            let a = i32::from($src[y * $src_stride + 0 * $src_step]);
            let b = i32::from($src[y * $src_stride + 1 * $src_step]);
            let c = i32::from($src[y * $src_stride + 2 * $src_step]);
            let d = i32::from($src[y * $src_stride + 3 * $src_step]);
            let t0 = 13 * (a + c);
            let t1 = 13 * (a - c);
            let t2 = 7 * b - 17 * d;
            let t3 = 7 * d + 17 * b;
            $store(&mut $dst[y * $dst_stride + 0 * $dst_step], (t0 + t3 + 16) >> 5);
            $store(&mut $dst[y * $dst_stride + 1 * $dst_step], (t1 + t2 + 16) >> 5);
            $store(&mut $dst[y * $dst_stride + 2 * $dst_step], (t1 - t2 + 16) >> 5);
            $store(&mut $dst[y * $dst_stride + 3 * $dst_step], (t0 - t3 + 16) >> 5);
        }
    };
}

/// The C `IDCT8X8` macro, verbatim.
macro_rules! idct8x8 {
    ($src:expr, $src_stride:expr, $src_step:expr, $dst:expr, $dst_stride:expr, $dst_step:expr, $store:expr) => {
        for y in 0..8 {
            let a = i32::from($src[y * $src_stride + 0 * $src_step]);
            let b = i32::from($src[y * $src_stride + 1 * $src_step]);
            let c = i32::from($src[y * $src_stride + 2 * $src_step]);
            let d = i32::from($src[y * $src_stride + 3 * $src_step]);
            let e = i32::from($src[y * $src_stride + 4 * $src_step]);
            let f = i32::from($src[y * $src_stride + 5 * $src_step]);
            let g = i32::from($src[y * $src_stride + 6 * $src_step]);
            let h = i32::from($src[y * $src_stride + 7 * $src_step]);
            let t0 = 37 * (a + e);
            let t1 = 37 * (a - e);
            let t2 = 48 * c + 20 * g;
            let t3 = 20 * c - 48 * g;
            let t4 = t0 + t2;
            let t5 = t0 - t2;
            let t6 = t1 + t3;
            let t7 = t1 - t3;
            let t8 = 51 * b + 43 * d + 29 * f + 10 * h;
            let t9 = 43 * b - 10 * d - 51 * f - 29 * h;
            let ta = 29 * b - 51 * d + 10 * f + 43 * h;
            let tb = 10 * b - 29 * d + 43 * f - 51 * h;
            $store(&mut $dst[y * $dst_stride + 0 * $dst_step], (t4 + t8 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 1 * $dst_step], (t6 + t9 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 2 * $dst_step], (t7 + ta + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 3 * $dst_step], (t5 + tb + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 4 * $dst_step], (t5 - tb + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 5 * $dst_step], (t7 - ta + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 6 * $dst_step], (t6 - t9 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 7 * $dst_step], (t4 - t8 + 64) >> 7);
        }
    };
}

/// The C `IDCT16X16` macro, verbatim.
macro_rules! idct16x16 {
    ($src:expr, $src_stride:expr, $src_step:expr, $dst:expr, $dst_stride:expr, $dst_step:expr, $store:expr) => {
        for y in 0..16 {
            let a = i32::from($src[y * $src_stride +  0 * $src_step]);
            let b = i32::from($src[y * $src_stride +  1 * $src_step]);
            let c = i32::from($src[y * $src_stride +  2 * $src_step]);
            let d = i32::from($src[y * $src_stride +  3 * $src_step]);
            let e = i32::from($src[y * $src_stride +  4 * $src_step]);
            let f = i32::from($src[y * $src_stride +  5 * $src_step]);
            let g = i32::from($src[y * $src_stride +  6 * $src_step]);
            let h = i32::from($src[y * $src_stride +  7 * $src_step]);
            let i = i32::from($src[y * $src_stride +  8 * $src_step]);
            let j = i32::from($src[y * $src_stride +  9 * $src_step]);
            let k = i32::from($src[y * $src_stride + 10 * $src_step]);
            let l = i32::from($src[y * $src_stride + 11 * $src_step]);
            let m = i32::from($src[y * $src_stride + 12 * $src_step]);
            let n = i32::from($src[y * $src_stride + 13 * $src_step]);
            let o = i32::from($src[y * $src_stride + 14 * $src_step]);
            let p = i32::from($src[y * $src_stride + 15 * $src_step]);
            let t0 = 26 * (a + i);
            let t1 = 26 * (a - i);
            let t2 = 14 * e - 34 * m;
            let t3 = 34 * e + 14 * m;
            let t4 = t0 + t3;
            let t5 = t0 - t3;
            let t6 = t1 + t2;
            let t7 = t1 - t2;
            let tmp00 = 31 * c -  7 * g - 36 * k - 20 * o;
            let tmp01 = 36 * c + 31 * g + 20 * k +  7 * o;
            let tmp02 = 20 * c - 36 * g +  7 * k + 31 * o;
            let tmp03 =  7 * c - 20 * g + 31 * k - 36 * o;
            let tm0 = t4 + tmp01;
            let tm1 = t4 - tmp01;
            let tm2 = t5 + tmp03;
            let tm3 = t5 - tmp03;
            let tm4 = t6 + tmp00;
            let tm5 = t6 - tmp00;
            let tm6 = t7 + tmp02;
            let tm7 = t7 - tmp02;
            let tt0 = 37 * b + 35 * d + 32 * f + 28 * h + 23 * j + 17 * l + 11 * n +  4 * p;
            let tt1 = 35 * b + 23 * d +  4 * f - 17 * h - 32 * j - 37 * l - 28 * n - 11 * p;
            let tt2 = 32 * b +  4 * d - 28 * f - 35 * h - 11 * j + 23 * l + 37 * n + 17 * p;
            let tt3 = 28 * b - 17 * d - 35 * f +  4 * h + 37 * j + 11 * l - 32 * n - 23 * p;
            let tt4 = 23 * b - 32 * d - 11 * f + 37 * h -  4 * j - 35 * l + 17 * n + 28 * p;
            let tt5 = 17 * b - 37 * d + 23 * f + 11 * h - 35 * j + 28 * l +  4 * n - 32 * p;
            let tt6 = 11 * b - 28 * d + 37 * f - 32 * h + 17 * j +  4 * l - 23 * n + 35 * p;
            let tt7 =  4 * b - 11 * d + 17 * f - 23 * h + 28 * j - 32 * l + 35 * n - 37 * p;
            $store(&mut $dst[y * $dst_stride +  0 * $dst_step], (tm0 + tt0 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  1 * $dst_step], (tm4 + tt1 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  2 * $dst_step], (tm6 + tt2 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  3 * $dst_step], (tm2 + tt3 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  4 * $dst_step], (tm3 + tt4 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  5 * $dst_step], (tm7 + tt5 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  6 * $dst_step], (tm5 + tt6 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  7 * $dst_step], (tm1 + tt7 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  8 * $dst_step], (tm1 - tt7 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride +  9 * $dst_step], (tm5 - tt6 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 10 * $dst_step], (tm7 - tt5 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 11 * $dst_step], (tm3 - tt4 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 12 * $dst_step], (tm2 - tt3 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 13 * $dst_step], (tm6 - tt2 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 14 * $dst_step], (tm4 - tt1 + 64) >> 7);
            $store(&mut $dst[y * $dst_stride + 15 * $dst_step], (tm0 - tt0 + 64) >> 7);
        }
    };
}

/// `ff_rv60_idct4x4_add`: 4x4 inverse DCT added to the destination, with
/// rounding (`+16 >> 5` per pass).
///
/// Slice contract: `block.len() >= 16`, `dst.len() >= 3*stride + 4`.
/// The block is read-only (C `const int16_t *`).
pub fn ff_rv60_idct4x4_add(block: &[i16], dst: &mut [u8], dst_stride: isize) {
    debug_assert!(block.len() >= 16);
    // STORE(a, b) a = b
    let mut tmp = [0i32; 16];
    let store = |d: &mut i32, v: i32| *d = v;
    idct4x4!(block, 1, 4, tmp, 1, 4, store);
    // STORE(a, b) a = av_clip_uint8(a + (b))
    let stride = nonneg_stride(dst_stride);
    debug_assert!(dst.len() >= 3 * stride + 4);
    let store = |d: &mut u8, v: i32| *d = av_clip_uint8(i32::from(*d) + v);
    idct4x4!(tmp, 4, 1, dst, stride, 1, store);
}

/// `ff_rv60_idct8x8_add`: 8x8 inverse DCT added to the destination, with
/// rounding (`+64 >> 7` per pass).
///
/// Slice contract: `block.len() >= 64`, `dst.len() >= 7*stride + 8`.
/// The block is read-only (C `const int16_t *`).
pub fn ff_rv60_idct8x8_add(block: &[i16], dst: &mut [u8], dst_stride: isize) {
    debug_assert!(block.len() >= 64);
    // STORE(a, b) a = b
    let mut tmp = [0i32; 64];
    let store = |d: &mut i32, v: i32| *d = v;
    idct8x8!(block, 1, 8, tmp, 1, 8, store);
    // STORE(a, b) a = av_clip_uint8(a + (b))
    let stride = nonneg_stride(dst_stride);
    debug_assert!(dst.len() >= 7 * stride + 8);
    let store = |d: &mut u8, v: i32| *d = av_clip_uint8(i32::from(*d) + v);
    idct8x8!(tmp, 8, 1, dst, stride, 1, store);
}

/// `ff_rv60_idct16x16_add`: 16x16 inverse DCT added to the destination,
/// with rounding (`+64 >> 7` per pass). The first pass clips every
/// butterfly output to `int16_t` through `av_clip_intp2(x, 15)` before
/// storing into the scratch.
///
/// Slice contract: `block.len() >= 256`, `dst.len() >= 15*stride + 16`.
/// The block is read-only (C `const int16_t *`).
pub fn ff_rv60_idct16x16_add(block: &[i16], dst: &mut [u8], dst_stride: isize) {
    debug_assert!(block.len() >= 256);
    // STORE(a, x) a = av_clip_intp2(x, 15)
    let mut tmp = [0i16; 256];
    let store = |d: &mut i16, v: i32| *d = av_clip_intp2(v, 15) as i16;
    idct16x16!(block, 1, 16, tmp, 1, 16, store);
    // STORE(a, x) a = av_clip_uint8(a + (x))
    let stride = nonneg_stride(dst_stride);
    debug_assert!(dst.len() >= 15 * stride + 16);
    let store = |d: &mut u8, v: i32| *d = av_clip_uint8(i32::from(*d) + v);
    idct16x16!(tmp, 16, 1, dst, stride, 1, store);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn unhex_arr<const N: usize>(s: &str) -> [u8; N] {
        unhex(s).try_into().unwrap()
    }

    /// `kat4`: block[0] = 1000, dst 0xA5, stride 4 -> all 0xFF.
    #[test]
    fn kat_idct4x4_dc() {
        let mut block = [0i16; 16];
        block[0] = 1000;
        let mut dst = [0xA5u8; 16];
        ff_rv60_idct4x4_add(&block, &mut dst, 4);
        assert_eq!(dst, [0xFFu8; 16]);
    }

    /// `kat4z`: zero block leaves the destination untouched.
    #[test]
    fn kat_idct4x4_zero() {
        let block = [0i16; 16];
        let mut dst = [0x3Cu8; 16];
        ff_rv60_idct4x4_add(&block, &mut dst, 4);
        assert_eq!(dst, [0x3Cu8; 16]);
    }

    /// `kat4r`: ramp block `(i*257) as i16`, dst 0x00, stride 4.
    #[test]
    fn kat_idct4x4_ramp() {
        let block: [i16; 16] = std::array::from_fn(|i| (i as i32 * 257) as i16);
        let mut dst = [0u8; 16];
        ff_rv60_idct4x4_add(&block, &mut dst, 4);
        assert_eq!(dst, unhex_arr("ff00ff0000ff0000ff00e20600550000"));
    }

    /// `kat4o`: impulse block[5] = -32768, dst 0x00, stride 5. Rows
    /// overlap into the byte after each 4-wide row; the sequential
    /// read-modify-write order is part of the C semantics.
    #[test]
    fn kat_idct4x4_overlap() {
        let mut block = [0i16; 16];
        block[5] = -32768;
        let mut dst = [0u8; 20];
        ff_rv60_idct4x4_add(&block, &mut dst, 5);
        assert_eq!(
            dst,
            unhex_arr("0000ffff000000ffff00ffff000000ffff000000")
        );
    }

    /// `kat8`: block[0] = -32768, dst 0x00, stride 8 -> all 0x00.
    #[test]
    fn kat_idct8x8_dc() {
        let mut block = [0i16; 64];
        block[0] = -32768;
        let mut dst = [0u8; 64];
        ff_rv60_idct8x8_add(&block, &mut dst, 8);
        assert_eq!(dst, [0u8; 64]);
    }

    /// `kat8c`: checkerboard block, dst 0xA5, stride 8.
    #[test]
    fn kat_idct8x8_checker() {
        let block: [i16; 64] =
            std::array::from_fn(|i| if i & 1 != 0 { i16::MIN } else { i16::MAX });
        let mut dst = [0xA5u8; 64];
        ff_rv60_idct8x8_add(&block, &mut dst, 8);
        assert_eq!(
            dst,
            unhex_arr(
                "ffff00ff00ff00ff0000ff00ff00ff00ffff00ff00ff00ff0000ff00ff00ff00\
                 ffff00ff00ff00ff6f33b700ff00ff00ffff33ff00ff00ffffff6fff00ff00ff"
            )
        );
    }

    /// `kat16`: block[0] = 32767, dst 0xFF, stride 16 -> all 0xFF.
    #[test]
    fn kat_idct16x16_dc() {
        let mut block = [0i16; 256];
        block[0] = 32767;
        let mut dst = [0xFFu8; 256];
        ff_rv60_idct16x16_add(&block, &mut dst, 16);
        assert_eq!(dst, [0xFFu8; 256]);
    }

    /// `kat16i`: block[0] = 1, dst 0x00, stride 16 -> all 0x00.
    #[test]
    fn kat_idct16x16_impulse0() {
        let mut block = [0i16; 256];
        block[0] = 1;
        let mut dst = [0u8; 256];
        ff_rv60_idct16x16_add(&block, &mut dst, 16);
        assert_eq!(dst, [0u8; 256]);
    }

    /// `kat16l`: LCG block (seed 0x12345678), dst 0x00, stride 16.
    #[test]
    fn kat_idct16x16_lcg() {
        let mut block = [0i16; 256];
        let mut s = 0x1234_5678u32;
        for v in &mut block {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (s & 0xFFFF) as u16 as i16;
        }
        let mut dst = [0u8; 256];
        ff_rv60_idct16x16_add(&block, &mut dst, 16);
        assert_eq!(
            dst,
            unhex_arr(
                "00ffffffff0000ff000000000000ff0000ffff004eff000000ff00ff0000ffffff00\
                 ffff000000ffff00ff000000ff0000ff0000ffff00ff000000ffff000000ffff00ff\
                 0000ff00000000ffffff00fffffffff2ff00ffffff000000ffffff00ff00ff00ffff\
                 00ff00ff00ff00ff00000000ffff00ffffffffff000000ff00ffffffff00000000ff\
                 ffff0000ff0000ff00ff00ffffff00ffff00ff00ffffff00ff00ff00ffffffff0000\
                 00000000ff00ffff00ff0000ffff0000ff00ffff00ff000000ffffffffffff0000ff\
                 ff00ffff00000000ffff00ffff00ffffff0000ffffffffffffffffffff0000ff0000\
                 ff0000ff0000ffff0000ff00ffffffff00ff"
            )
        );
    }

    /// `kat16p`: impulse block[17] = 32767, dst 0x55, stride 16.
    #[test]
    fn kat_idct16x16_impulse17() {
        let mut block = [0i16; 256];
        block[17] = 32767;
        let mut dst = [0x55u8; 256];
        ff_rv60_idct16x16_add(&block, &mut dst, 16);
        assert_eq!(
            dst,
            unhex_arr(
                "ffffffffffffffff0000000000000000ffffffffffffffff0000000000000000\
                 ffffffffffffffff0000000000000000ffffffffffffffff0000000000000000\
                 ffffffffffffffff0000000000000000ffffffffffffffdd0000000000000000\
                 ffffffffffffffad0000000000000000ffffffffffddad753500000000000000\
                 000000000000003575adddffffffffff0000000000000000adffffffffffffff\
                 0000000000000000ddffffffffffffff0000000000000000ffffffffffffffff\
                 0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff\
                 0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff"
            )
        );
    }

    /// The block is `const` in C: no kernel may modify it.
    #[test]
    fn block_is_never_modified() {
        fn fill(n: usize, seed: u32) -> Vec<i16> {
            let mut s = seed;
            let mut v = vec![0i16; n];
            for x in &mut v {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *x = (s & 0xFFFF) as u16 as i16;
            }
            v
        }
        let b4 = fill(16, 0xDEAD_BEEF);
        let b8 = fill(64, 0xDEAD_BEEF);
        let b16 = fill(256, 0xDEAD_BEEF);
        let (b4_orig, b8_orig, b16_orig) = (b4.clone(), b8.clone(), b16.clone());
        let mut d4 = [0u8; 64];
        let mut d8 = [0u8; 128];
        let mut d16 = [0u8; 256];
        ff_rv60_idct4x4_add(&b4, &mut d4, 16);
        ff_rv60_idct8x8_add(&b8, &mut d8, 16);
        ff_rv60_idct16x16_add(&b16, &mut d16, 16);
        assert_eq!(b4, b4_orig, "idct4x4 modified the block");
        assert_eq!(b8, b8_orig, "idct8x8 modified the block");
        assert_eq!(b16, b16_orig, "idct16x16 modified the block");
    }

    /// Negative strides / short slices panic (C would be UB); overlapping
    /// rows (stride < n) are sequential and keep the canaries.
    #[test]
    fn edge_cases() {
        // Negative stride must panic.
        for n in [4usize, 8, 16] {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut d = [0u8; 1024];
                let b = vec![0i16; n * n];
                match n {
                    4 => ff_rv60_idct4x4_add(&b, &mut d, -16),
                    8 => ff_rv60_idct8x8_add(&b, &mut d, -16),
                    _ => ff_rv60_idct16x16_add(&b, &mut d, -16),
                }
            }));
            assert!(r.is_err(), "negative stride must panic for n={n}");
        }

        // Short block must panic.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = [0u8; 64];
            let b = [0i16; 8];
            ff_rv60_idct4x4_add(&b, &mut d, 4);
        }));
        assert!(r.is_err(), "short idct4x4 block must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = [0u8; 128];
            let b = [0i16; 63];
            ff_rv60_idct8x8_add(&b, &mut d, 8);
        }));
        assert!(r.is_err(), "short idct8x8 block must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = [0u8; 256];
            let b = [0i16; 255];
            ff_rv60_idct16x16_add(&b, &mut d, 16);
        }));
        assert!(r.is_err(), "short idct16x16 block must panic");

        // Short dst must panic.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = [0u8; 8];
            let b = [0i16; 16];
            ff_rv60_idct4x4_add(&b, &mut d, 4);
        }));
        assert!(r.is_err(), "short idct4x4 dst must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = [0u8; 16];
            let b = [0i16; 64];
            ff_rv60_idct8x8_add(&b, &mut d, 8);
        }));
        assert!(r.is_err(), "short idct8x8 dst must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = [0u8; 32];
            let b = [0i16; 256];
            ff_rv60_idct16x16_add(&b, &mut d, 16);
        }));
        assert!(r.is_err(), "short idct16x16 dst must panic");

        // stride 1: the 4x4 block overlaps into 7 bytes; sequential
        // read-modify-write order matters and canaries stay untouched.
        let mut d = [0xA5u8; 16];
        let mut b = [0i16; 16];
        b[0] = 100;
        ff_rv60_idct4x4_add(&b, &mut d[4..12], 1);
        assert_eq!(&d[..4], &[0xA5u8; 4], "leading canary clobbered");
        assert_eq!(&d[12..], &[0xA5u8; 4], "trailing canary clobbered");
    }
}
