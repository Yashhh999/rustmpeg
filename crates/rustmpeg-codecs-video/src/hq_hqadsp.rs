//! Canopus HQ/HQA variant of the AAN IDCT - literal port of
//! `libavcodec/hq_hqadsp.c` + `libavcodec/hq_hqadsp.h` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`idct_row`] - the 1-D 8-point inverse AAN row transform
//!   (`static inline idct_row` in C).
//! * [`idct_col`] - the 1-D 8-point inverse AAN column transform with the
//!   Canopus precision tweaks (`static inline idct_col` in C).
//! * [`hq_idct_put`] - full 8x8 row+column transform, clipped store to
//!   `uint8_t` (`hq_idct_put` in C), installed in
//!   [`HQDSPContext::idct_put`].
//! * [`HQDSPContext`] - the full `HQDSPContext` of `hq_hqadsp.h` - and
//!   [`ff_hqdsp_init`].
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *` / `int16_t *` pointers and an `int stride` in
//! bytes. The Rust kernels take `dst: &mut [u8]` (block at row 0, column 0),
//! `block: &mut [i16; 64]` and `stride: isize`. Row `r`, column `c` is byte
//! `r * stride + c`. [`idct_row`] / [`idct_col`] take a plain `&mut [i16]`
//! slice starting at the first coefficient they touch, exactly like the C
//! pointer arithmetic (`block + i * 8` / `block + i`); they require
//! `len() >= 8` / `len() >= 57` respectively.
//!
//! All arithmetic is 32-bit two's-complement (`int` in C). With `int16_t`
//! block inputs every transform intermediate fits `i32` except the
//! `IDCTMUL` product, which is an *unsigned* 32-bit multiply by
//! construction (see [`idct_mul`]); the port uses `wrapping_*` throughout
//! so the bit pattern matches the C build (`-fwrapv`) for every input.
//!
//! # Traps
//!
//! * `IDCTMUL(a, b)` is `((int)((a) * (unsigned)(b)) >> 16)`: the product
//!   is computed in `unsigned int` (mod 2^32), cast back to `int`
//!   (two's-complement wrap), then *arithmetic* `>> 16`. It is NOT a
//!   signed 64-bit multiply-shift; [`idct_mul`] reproduces the unsigned
//!   wrap exactly.
//! * `tmpC = blk[2 * 8] + (blk[6 * 8] >> 1) >> 1;` parses as
//!   `(blk[16] + (blk[48] >> 1)) >> 1` - `+` binds tighter than `>>`.
//! * All `>>` on negative values are arithmetic (floor), e.g.
//!   `blk[7 * 8] >> 2` and the final `>> 6` of the column pass.
//! * The column pass is the Canopus variant: `blk[1*8] * 2`,
//!   `blk[7*8] >> 2`, `blk[6*8] >> 1`, the `0x2020` rounding bias in
//!   `tmpE`/`tmpF`, and the final `>> 6`. The row pass has no bias and no
//!   shift. Getting the two passes swapped (or the bias in the wrong pass)
//!   is the classic bug.
//! * The `0x2020` bias means an all-zero block decodes to a flat 128
//!   (not 0): `(0 >> 1) + 0x2020 = 0x2020`, `0x2020 >> 6 = 128`.
//! * `idct_row` stores truncate to `int16_t` (mod 2^16); `idct_col` stores
//!   `(value >> 6)` truncated to `int16_t`. Neither saturates.
//! * [`hq_idct_put`] transforms the block **in place** (the caller's
//!   coefficients are destroyed) and writes only the 8x8 pixel rectangle;
//!   it never reads the destination.
//! * `av_clip_uint8` is the upstream `av_clip_uint8_c`
//!   (`if a & ~0xFF != 0 { (!a >> 31) as u8 } else { a as u8 }`), used
//!   verbatim from `rustmpeg_util::char`.
//!
//! # Documented limits
//!
//! * FFmpeg ships **no** SIMD for this kernel (there is no
//!   `libavcodec/x86/hq_hqadsp*` and no arm/riscv override); the C path is
//!   the only path, so this module needs no runtime dispatch.
//! * C supports negative strides when the caller points at the last row of
//!   a larger buffer. A safe Rust slice cannot address memory before its
//!   start, so only non-negative strides are supported; a negative stride
//!   panics with a clear message.
//! * C does not bounds-check the pixel / block buffers; Rust panics if
//!   `dst` is shorter than `7 * stride + 8` bytes (the exact 8x8
//!   rectangle) or if the [`idct_row`] / [`idct_col`] slices are too
//!   short (`debug_assert` in debug builds, slice panic otherwise).
//! * [`idct_row`] / [`idct_col`] are `static inline` in C; they are
//!   exposed `pub` here so the oracle tests can pin the intermediate
//!   passes directly.
//! * [`HQDSPContext`] is plain data with no constructor, exactly like the
//!   C struct: [`ff_hqdsp_init`] installs the single `idct_put` slot.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use rustmpeg_util::char::av_clip_uint8;

/// `FIX_1_082` (hq_hqadsp.c).
const FIX_1_082: i32 = 17734;
/// `FIX_1_847` (hq_hqadsp.c).
const FIX_1_847: i32 = 30274;
/// `FIX_1_414` (hq_hqadsp.c).
const FIX_1_414: i32 = 23170;
/// `FIX_2_613`, divided by two to fit the range (hq_hqadsp.c).
const FIX_2_613: i32 = 21407;

/// `IDCTMUL(a, b)` = `((int)((a) * (unsigned)(b)) >> 16)`.
///
/// The product is an unsigned 32-bit multiply (mod 2^32), cast back to
/// `i32` with two's-complement wrap, then an arithmetic shift right by 16.
#[inline]
fn idct_mul(a: i32, b: i32) -> i32 {
    ((a as u32).wrapping_mul(b as u32) as i32) >> 16
}

/// `idct_put` function pointer: `void (*)(uint8_t *dst, int stride,
/// int16_t *block)`.
pub type HqIdctPutFunc = fn(&mut [u8], isize, &mut [i16; 64]);

/// `HQDSPContext` (`hq_hqadsp.h`).
///
/// Plain data with no constructor, exactly like the C struct:
/// [`ff_hqdsp_init`] installs the single [`HQDSPContext::idct_put`] slot.
#[derive(Clone, Copy)]
pub struct HQDSPContext {
    /// `idct_put`: full 8x8 inverse AAN transform + clipped store.
    pub idct_put: HqIdctPutFunc,
}

/// `ff_hqdsp_init` (C path; FFmpeg has no SIMD override for this kernel).
pub fn ff_hqdsp_init(c: &mut HQDSPContext) {
    c.idct_put = hq_idct_put;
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

/// `idct_row` (static `inline` in C): 1-D inverse AAN row transform of
/// `blk[0..8]`.
///
/// No rounding bias and no final shift; stores truncate to `i16`.
/// Requires `blk.len() >= 8`.
#[inline]
pub fn idct_row(blk: &mut [i16]) {
    debug_assert!(blk.len() >= 8);
    let s = |i: usize| i32::from(blk[i]);
    let tmp0 = s(5) - s(3);
    let tmp1 = s(5) + s(3);
    let tmp2 = s(1) - s(7);
    let tmp3 = s(1) + s(7);
    let tmp4 = tmp3 - tmp1;
    let tmp5 = idct_mul(tmp0.wrapping_add(tmp2), FIX_1_847);
    let tmp6 = idct_mul(tmp2, FIX_1_082).wrapping_sub(tmp5);
    let tmp7 = tmp5.wrapping_sub(idct_mul(tmp0, FIX_2_613).wrapping_mul(2));
    let tmp8 = tmp3.wrapping_add(tmp1);
    let tmp9 = tmp7.wrapping_mul(4).wrapping_sub(tmp8);
    let tmp_a = idct_mul(tmp4, FIX_1_414)
        .wrapping_mul(4)
        .wrapping_sub(tmp9);
    let tmp_b = tmp6.wrapping_mul(4).wrapping_add(tmp_a);
    let tmp_c = s(2).wrapping_add(s(6));
    let tmp_d = s(2).wrapping_sub(s(6));
    let tmp_e = s(0).wrapping_sub(s(4));
    let tmp_f = s(0).wrapping_add(s(4));

    let tmp10 = idct_mul(tmp_d, FIX_1_414)
        .wrapping_mul(4)
        .wrapping_sub(tmp_c);
    let tmp11 = tmp_e.wrapping_sub(tmp10);
    let tmp12 = tmp_f.wrapping_sub(tmp_c);
    let tmp13 = tmp_e.wrapping_add(tmp10);
    let tmp14 = tmp_f.wrapping_add(tmp_c);

    blk[0] = tmp14.wrapping_add(tmp8) as i16;
    blk[1] = tmp13.wrapping_add(tmp9) as i16;
    blk[2] = tmp11.wrapping_add(tmp_a) as i16;
    blk[3] = tmp12.wrapping_sub(tmp_b) as i16;
    blk[4] = tmp12.wrapping_add(tmp_b) as i16;
    blk[5] = tmp11.wrapping_sub(tmp_a) as i16;
    blk[6] = tmp13.wrapping_sub(tmp9) as i16;
    blk[7] = tmp14.wrapping_sub(tmp8) as i16;
}

/// `idct_col` (static `inline` in C): 1-D inverse AAN column transform of
/// the strided coefficients `blk[0], blk[8], .., blk[56]`.
///
/// The Canopus precision variant: doubled/shifted inputs, the `0x2020`
/// rounding bias and the final `>> 6`. Stores truncate to `i16`.
/// Requires `blk.len() >= 57`.
#[inline]
pub fn idct_col(blk: &mut [i16]) {
    debug_assert!(blk.len() >= 57);
    let s = |i: usize| i32::from(blk[i * 8]);
    let tmp0 = s(5) - s(3);
    let tmp1 = s(5) + s(3);
    let tmp2 = s(1).wrapping_mul(2).wrapping_sub(s(7) >> 2);
    let tmp3 = s(1).wrapping_mul(2).wrapping_add(s(7) >> 2);
    let tmp4 = tmp3 - tmp1;
    let tmp5 = idct_mul(tmp0.wrapping_add(tmp2), FIX_1_847);
    let tmp6 = idct_mul(tmp2, FIX_1_082).wrapping_sub(tmp5);
    let tmp7 = tmp5.wrapping_sub(idct_mul(tmp0, FIX_2_613).wrapping_mul(2));
    let tmp8 = (tmp3.wrapping_add(tmp1)) >> 1;
    let tmp9 = tmp7.wrapping_mul(2).wrapping_sub(tmp8);
    let tmp_a = idct_mul(tmp4, FIX_1_414)
        .wrapping_mul(2)
        .wrapping_sub(tmp9);
    let tmp_b = tmp6.wrapping_mul(2).wrapping_add(tmp_a);
    // C: `blk[2 * 8] + (blk[6 * 8] >> 1) >> 1` - `+` binds tighter than `>>`.
    let tmp_c = (s(2).wrapping_add(s(6) >> 1)) >> 1;
    let tmp_d = s(2).wrapping_sub(s(6) >> 1);
    let tmp_e = (s(0) >> 1)
        .wrapping_sub(s(4) >> 1)
        .wrapping_add(0x2020);
    let tmp_f = (s(0) >> 1)
        .wrapping_add(s(4) >> 1)
        .wrapping_add(0x2020);

    let tmp10 = idct_mul(tmp_d, FIX_1_414)
        .wrapping_mul(2)
        .wrapping_sub(tmp_c);
    let tmp11 = tmp_e.wrapping_sub(tmp10);
    let tmp12 = tmp_f.wrapping_sub(tmp_c);
    let tmp13 = tmp_e.wrapping_add(tmp10);
    let tmp14 = tmp_f.wrapping_add(tmp_c);

    blk[0] = (tmp14.wrapping_add(tmp8) >> 6) as i16;
    blk[8] = (tmp13.wrapping_add(tmp9) >> 6) as i16;
    blk[16] = (tmp11.wrapping_add(tmp_a) >> 6) as i16;
    blk[24] = (tmp12.wrapping_sub(tmp_b) >> 6) as i16;
    blk[32] = (tmp12.wrapping_add(tmp_b) >> 6) as i16;
    blk[40] = (tmp11.wrapping_sub(tmp_a) >> 6) as i16;
    blk[48] = (tmp13.wrapping_sub(tmp9) >> 6) as i16;
    blk[56] = (tmp14.wrapping_sub(tmp8) >> 6) as i16;
}

/// `hq_idct_put`: full 8x8 inverse AAN transform (row pass, then column
/// pass) with clipped store to `dst`.
///
/// The block is transformed **in place**. `dst` must hold the 8x8
/// rectangle: `dst.len() >= 7 * stride + 8`. Row `i`, column `j` is byte
/// `i * stride + j`.
pub fn hq_idct_put(dst: &mut [u8], stride: isize, block: &mut [i16; 64]) {
    for i in 0..8 {
        idct_row(&mut block[i * 8..]);
    }
    for i in 0..8 {
        idct_col(&mut block[i..]);
    }
    let stride = nonneg_stride(stride);
    debug_assert!(dst.len() >= 7 * stride + 8);
    for i in 0..8 {
        for j in 0..8 {
            dst[i * stride + j] = av_clip_uint8(i32::from(block[j + i * 8]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode a little-endian i16 hex string (the raw-dump format of the C
    /// oracle harness) into a vector.
    fn i16_from_hex(hex: &str) -> Vec<i16> {
        assert_eq!(hex.len() % 4, 0, "hex must be i16-aligned");
        (0..hex.len() / 4)
            .map(|i| {
                let lo = u8::from_str_radix(&hex[4 * i..4 * i + 2], 16).unwrap();
                let hi = u8::from_str_radix(&hex[4 * i + 2..4 * i + 4], 16).unwrap();
                i16::from_le_bytes([lo, hi])
            })
            .collect()
    }

    #[test]
    fn kat_idct_row_dc_splat() {
        // A DC-only row splats the coefficient unchanged (no bias/shift).
        let mut r = [0i16; 8];
        r[0] = 30000;
        idct_row(&mut r);
        assert_eq!(r, [30000; 8]);

        let mut r = [0i16; 8];
        r[0] = -30000;
        idct_row(&mut r);
        assert_eq!(r, [-30000; 8]);

        // C oracle raw dump: row_bp5 / row_bp13.
        let mut r = [0i16; 8];
        r[0] = 30000;
        idct_row(&mut r);
        assert_eq!(&r[..], i16_from_hex("30753075307530753075307530753075").as_slice());
    }

    #[test]
    fn kat_idct_row_vectors() {
        // C oracle raw dumps (row_bp7, row_mix).
        let mut r = [0i16; 8];
        r[3] = 1000;
        idct_row(&mut r);
        assert_eq!(&r[..], i16_from_hex("e80318ff60fb68fd9802a004e80018fc").as_slice());

        let mut r = [0i16; 8];
        r[0] = 1;
        r[7] = -1;
        idct_row(&mut r);
        assert_eq!(&r[..], i16_from_hex("00000200fcff0600fcff060000000200").as_slice());
    }

    #[test]
    fn kat_idct_col_dc() {
        // DC-only column: (v >> 1) + 0x2020, then >> 6, on the strided
        // coefficients only. Values from the C oracle raw dumps.
        let cases: [(i16, i16); 5] = [
            (64, 129),
            (-65, 127),
            (32767, 384),
            (-32768, -128),
            (30000, 362),
        ];
        for (v, want) in cases {
            let mut blk = [0i16; 64];
            blk[0] = v;
            idct_col(&mut blk);
            let mut expect = [0i16; 64];
            for k in 0..8 {
                expect[k * 8] = want;
            }
            assert_eq!(blk, expect, "dc {v}");
        }
        // C oracle raw dump: col_bp5 first column.
        let mut blk = [0i16; 64];
        blk[0] = 30000;
        idct_col(&mut blk);
        assert_eq!(blk[0], 362);
        assert_eq!(blk[8], 362);
        assert_eq!(blk[56], 362);
        assert_eq!(&blk[1..8], &[0; 7]);
    }

    #[test]
    fn kat_hq_idct_put_zero_block() {
        // The 0x2020 bias: an all-zero block decodes to a flat 128.
        let mut dst = [0u8; 64];
        let mut blk = [0i16; 64];
        hq_idct_put(&mut dst, 8, &mut blk);
        assert_eq!(dst, [128u8; 64]);
        assert_eq!(blk, [128i16; 64]);
    }

    #[test]
    fn kat_hq_idct_put_dc_clips() {
        // block[0] = 30000 -> every pixel 362 -> clips to 255.
        let mut dst = [0u8; 64];
        let mut blk = [0i16; 64];
        blk[0] = 30000;
        hq_idct_put(&mut dst, 8, &mut blk);
        assert_eq!(dst, [255u8; 64]);
    }

    #[test]
    fn kat_hq_idct_put_mix_vector() {
        // C oracle raw dump: put_mix_dst (stride 8, contiguous).
        let mut dst = [0u8; 64];
        let mut blk = [0i16; 64];
        blk[0] = 30000;
        blk[1] = -30000;
        blk[8] = 12345;
        blk[63] = -12345;
        hq_idct_put(&mut dst, 8, &mut blk);
        let want: [u8; 64] = [
            255, 255, 255, 255, 97, 151, 255, 255, 255, 255, 255, 255, 41, 219, 44, 180, 134, 20,
            255, 255, 35, 0, 255, 255, 255, 255, 141, 255, 0, 148, 0, 2, 0, 0, 255, 243, 0, 0,
            255, 168, 122, 255, 13, 235, 0, 0, 0, 0, 0, 0, 138, 133, 0, 0, 55, 0, 0, 30, 12, 130,
            0, 0, 0, 0,
        ];
        assert_eq!(dst, want);
        // The block is transformed in place; first coefficients of the C
        // raw dump put_mix_blk.
        assert_eq!(blk[0], 0x0129);
        assert_eq!(blk[1], 0x0129);
        assert_eq!(blk[2], 0x01c0);
        assert_eq!(blk[3], 0x01f6);
    }

    #[test]
    fn context_dispatch() {
        let mut ctx = HQDSPContext {
            idct_put: hq_idct_put,
        };
        ff_hqdsp_init(&mut ctx);
        let expected: HqIdctPutFunc = hq_idct_put;
        // Address comparison, exactly like the C harness's
        // `ctx.idct_put == hq_idct_put`; cast to usize to sidestep
        // clippy::fn_ptr_comparisons (same-function comparison is exact).
        assert_eq!(ctx.idct_put as usize, expected as usize);

        let mut dst = [0u8; 64];
        let mut blk = [0i16; 64];
        (ctx.idct_put)(&mut dst, 8, &mut blk);
        assert_eq!(dst, [128u8; 64]);
    }

    #[test]
    fn negative_stride_panics() {
        let mut dst = [0u8; 64];
        let mut blk = [0i16; 64];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            hq_idct_put(&mut dst, -8, &mut blk);
        }));
        assert!(r.is_err());
    }
}
