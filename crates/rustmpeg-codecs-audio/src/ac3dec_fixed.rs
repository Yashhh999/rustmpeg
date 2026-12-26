/*
 * AC-3 fixed-point decoder helpers
 * Port of `libavcodec/ac3dec_fixed.c` (FFmpeg release/9.1).
 *
 * This module ports the fixed-point specific functions from ac3dec_fixed.c:
 * scaling of coefficients, fixed downmix, and fixed-point constants.
 * The full fixed-point AC-3 decode path is not wired as a standalone decoder
 * here (the main AC-3 decoder in this crate is the float path in `ac3.rs`);
 * this module provides the literal fixed-point primitives.
 */

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names
)]

/// `AC3_FIXED_COEFF_BITS`: keep two fractional bits in fixed-point transform coefficients.
pub const AC3_FIXED_COEFF_BITS: i32 = 2;
/// `AC3_FIXED_EXPONENT_MAX`.
pub const AC3_FIXED_EXPONENT_MAX: i32 = 24;

/// `end_freq_inv_tab`.
pub const END_FREQ_INV_TAB: [i32; 8] = [
    50_529_027, 44_278_013, 39_403_370, 32_292_987, 27_356_480, 23_729_101, 20_951_060, 18_755_316,
];

fn sign_extend(value: i32, bits: u32) -> i32 {
    let shift = 32 - bits as i32;
    (value << shift) >> shift
}

fn av_clipl_int32(v: i64) -> i32 {
    if v > i64::from(i32::MAX) {
        i32::MAX
    } else if v < i64::from(i32::MIN) {
        i32::MIN
    } else {
        v as i32
    }
}

/// Port of `scale_coefs()`.
pub fn scale_coefs(dst: &mut [i32], src: &[i32], dynrng: i32, len: usize) {
    let mut shift: i32;
    let mul: u32;
    let round: u32;

    mul = ((dynrng & 0x1f) as u32) + 0x20;
    shift = 4 - (sign_extend(dynrng, 9) >> 5);
    let n = len.min(dst.len()).min(src.len());
    if shift > 0 {
        round = 1u32 << (shift - 1);
        let mut i = 0usize;
        while i + 8 <= n {
            let temp = (src[i] as i64 * mul as i64) as i32;
            let temp1 = (src[i + 1] as i64 * mul as i64) as i32;
            let temp = temp.wrapping_add(round as i32);
            let temp2 = (src[i + 2] as i64 * mul as i64) as i32;

            let temp1 = temp1.wrapping_add(round as i32);
            dst[i] = temp >> shift;
            let temp3 = (src[i + 3] as i64 * mul as i64) as i32;
            let temp2 = temp2.wrapping_add(round as i32);

            dst[i + 1] = temp1 >> shift;
            let temp4 = (src[i + 4] as i64 * mul as i64) as i32;
            let temp3 = temp3.wrapping_add(round as i32);
            dst[i + 2] = temp2 >> shift;

            let temp5 = (src[i + 5] as i64 * mul as i64) as i32;
            let temp4 = temp4.wrapping_add(round as i32);
            dst[i + 3] = temp3 >> shift;
            let temp6 = (src[i + 6] as i64 * mul as i64) as i32;

            dst[i + 4] = temp4 >> shift;
            let temp5 = temp5.wrapping_add(round as i32);
            let temp7 = (src[i + 7] as i64 * mul as i64) as i32;
            let temp6 = temp6.wrapping_add(round as i32);

            dst[i + 5] = temp5 >> shift;
            let temp7 = temp7.wrapping_add(round as i32);
            dst[i + 6] = temp6 >> shift;
            dst[i + 7] = temp7 >> shift;
            i += 8;
        }
        while i < n {
            let temp = ((src[i] as i64 * mul as i64) as i32).wrapping_add(round as i32);
            dst[i] = temp >> shift;
            i += 1;
        }
    } else {
        shift = -shift;
        let mul2 = mul << shift;
        let mut i = 0usize;
        while i + 8 <= n {
            dst[i] = (src[i] as i64 * mul2 as i64) as i32;
            dst[i + 1] = (src[i + 1] as i64 * mul2 as i64) as i32;
            dst[i + 2] = (src[i + 2] as i64 * mul2 as i64) as i32;
            dst[i + 3] = (src[i + 3] as i64 * mul2 as i64) as i32;
            dst[i + 4] = (src[i + 4] as i64 * mul2 as i64) as i32;
            dst[i + 5] = (src[i + 5] as i64 * mul2 as i64) as i32;
            dst[i + 6] = (src[i + 6] as i64 * mul2 as i64) as i32;
            dst[i + 7] = (src[i + 7] as i64 * mul2 as i64) as i32;
            i += 8;
        }
        while i < n {
            dst[i] = (src[i] as i64 * mul2 as i64) as i32;
            i += 1;
        }
    }
}

/// Port of `scale_coefs_q2()`.
pub fn scale_coefs_q2(dst: &mut [i32], src: &[i32], dynrng: i32, len: usize) {
    let mul: i32 = (dynrng & 0x1f) + 0x20;
    let shift: i32 = 4 - (sign_extend(dynrng, 9) >> 5);
    let n = len.min(dst.len()).min(src.len());

    // AC-3 mantissas have magnitude at most 2^23, hence Q2 coefficients
    // have magnitude at most 2^25. ...
    if dynrng == 32 {
        for i in 0..n {
            dst[i] = src[i].wrapping_mul(4);
        }
        return;
    }

    if shift >= 4 {
        let round: i32 = 1 << (shift - 1);
        let unit: i32 = 1 << shift;
        for i in 0..n {
            let quotient = src[i] >> shift;
            let remainder = src[i] - quotient * unit;
            dst[i] = quotient.wrapping_mul(mul) + ((remainder.wrapping_mul(mul) + round) >> shift);
        }
    } else if shift > 0 {
        let round: i64 = 1i64 << (shift - 1);
        for i in 0..n {
            dst[i] = av_clipl_int32(((src[i] as i64 * mul as i64) + round) >> shift);
        }
    } else {
        let mul2 = mul << (-shift);
        for i in 0..n {
            dst[i] = av_clipl_int32(src[i] as i64 * mul2 as i64);
        }
    }
}

/// Port of `ac3_downmix_c_fixed16()`.
pub fn ac3_downmix_c_fixed16(
    samples: &mut [Vec<i16>],
    matrix: &[[i16; 8]; 2],
    out_ch: usize,
    in_ch: usize,
    len: usize,
) {
    if out_ch == 2 {
        for i in 0..len {
            let mut v0: i32 = 0;
            let mut v1: i32 = 0;
            for j in 0..in_ch {
                let s = samples[j][i] as i32;
                v0 += s * matrix[0][j] as i32;
                v1 += s * matrix[1][j] as i32;
            }
            samples[0][i] = ((v0 + 2048) >> 12) as i16;
            samples[1][i] = ((v1 + 2048) >> 12) as i16;
        }
    } else if out_ch == 1 {
        for i in 0..len {
            let mut v0: i32 = 0;
            for j in 0..in_ch {
                v0 += samples[j][i] as i32 * matrix[0][j] as i32;
            }
            samples[0][i] = ((v0 + 2048) >> 12) as i16;
        }
    }
}

/// `fixed_coeff_bits()` from ac3dec_fixed.c.
#[must_use]
pub const fn fixed_coeff_bits(eac3: bool) -> i32 {
    if eac3 { 0 } else { AC3_FIXED_COEFF_BITS }
}
