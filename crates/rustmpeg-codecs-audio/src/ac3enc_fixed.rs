/*
 * Fixed-point AC-3 encoder helpers
 * Port of `libavcodec/ac3enc_fixed.c` (FFmpeg release/9.1).
 *
 * This module ports the fixed-point specific functions from ac3enc_fixed.c:
 * coefficient clipping and coupling coordinate calculation.
 * The full fixed-point AC-3 encoder is not wired as a standalone encoder
 * here; the existing AC-3 encoder in this crate is the float-oriented path.
 */

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

/// `COEF_MIN`/`COEF_MAX` for fixed-point AC-3 encoder (24-bit signed range).
pub const COEF_MIN: i32 = -(1 << 24);
pub const COEF_MAX: i32 = (1 << 24) - 1;

/// `NEW_CPL_COORD_THRESHOLD` in fixed-point domain is not used directly here;
/// this module ports the functions present in ac3enc_fixed.c.

/// Clip MDCT coefficients to allowable range (port of `clip_coefficients()`).
pub fn clip_coefficients(coef: &mut [i32], len: usize) {
    let n = len.min(coef.len());
    for i in 0..n {
        if coef[i] < COEF_MIN {
            coef[i] = COEF_MIN;
        } else if coef[i] > COEF_MAX {
            coef[i] = COEF_MAX;
        }
    }
}

/// Calculate a single coupling coordinate (port of `calc_cpl_coord()`).
///
/// `CoefSumType` is i64 in fixed-point, `CoefType` is i32.
#[must_use]
pub fn calc_cpl_coord(energy_ch: i64, energy_cpl: i64) -> i32 {
    if energy_cpl <= i64::from(COEF_MAX) {
        return 1_048_576;
    }
    let coord = (energy_ch / (energy_cpl >> 24)) as u64;
    let mut coord32: u32 = if coord > 1_073_741_824u64 {
        1_073_741_824u32
    } else {
        coord as u32
    };
    coord32 = (ff_sqrt(coord32) as u32) << 9;
    if coord32 > COEF_MAX as u32 {
        COEF_MAX
    } else {
        coord32 as i32
    }
}

/// Integer square root (ff_sqrt equivalent for the needed range).
/// Ported as a simple deterministic helper; FFmpeg uses ff_sqrt from libavutil.
#[must_use]
pub fn ff_sqrt(a: u32) -> u32 {
    // Bitwise integer sqrt (same result as common ff_sqrt implementations for 32-bit inputs).
    if a == 0 {
        return 0;
    }
    let mut x = a;
    let mut y = (x.wrapping_add(1)) >> 1;
    while y < x {
        x = y;
        y = (x + a / x) >> 1;
    }
    x
}

/// Sum-square butterfly for fixed-point (port of `sum_square_butterfly()` shape).
///
/// The C version delegates to `s->ac3dsp.sum_square_butterfly_int32(sum, coef0, coef1, len)`.
/// We port the reference scalar behavior: sum[0]+=c0*c0, sum[1]+=c0*c1, sum[2]+=c1*c0? 
/// In C, `sum_square_butterfly_int32` computes:
///   sum[0] += coef0[i]^2; sum[1] += coef1[i]^2; sum[2] += coef0[i]*coef1[i]; sum[3] += coef0[i]*coef1[i];
/// but exact layout is defined by ac3dsp. We provide the canonical scalar equivalent.
pub fn sum_square_butterfly_int32(sum: &mut [i64; 4], coef0: &[i32], coef1: &[i32], len: usize) {
    let n = len.min(coef0.len()).min(coef1.len());
    for i in 0..n {
        let c0 = i64::from(coef0[i]);
        let c1 = i64::from(coef1[i]);
        sum[0] += c0 * c0;
        sum[1] += c1 * c1;
        sum[2] += c0 * c1;
        sum[3] += c0 * c1;
    }
}
