//! Video/JPEG range conversion of 8-bit intermediate samples, from
//! `libswscale/x86/range_convert.asm` (release/9.1; the file has genuine
//! `INIT_YMM avx2` instantiations of every macro).
//!
//! C references (`libswscale/swscale.c`):
//! - `lumRangeToJpeg_c`: `dst[i] = FFMIN((dst[i] * (uint16_t)coeff +
//!   (int32_t)offset) >> 14, 32767)`
//! - `lumRangeFromJpeg_c`: `dst[i] = (dst[i] * (uint16_t)coeff +
//!   (int32_t)offset) >> 14`
//!
//! The asm (`LUMCONVERTRANGE`, 8-bit):
//! `punpckhwd/punpcklwd` with zero, `pmaddwd` with the broadcast `coeff`
//! dword, `paddd` the broadcast `offset` dword, `psrad 14`, `packssdw`.
//!
//! Bit-exactness notes (the traps of this kernel):
//! - `pmaddwd` interprets the 16-bit coefficient as *signed*, while C uses
//!   `uint16_t`. The two agree for every coefficient FFmpeg computes
//!   (`coeff < 0x8000`); this port requires that and documents it.
//! - `packssdw` saturates, while the C assignment to `int16_t` truncates
//!   (gcc: modulo 2^16, implementation-defined). This port reproduces the
//!   C truncation with `pslld 16` / `psrad 16` before the pack, so the AVX2
//!   path equals the C reference for *every* input, not just the range
//!   where the asm happens to agree.
//! - `paddd` and the C `int` addition both wrap on 32-bit overflow (C
//!   overflow is UB; the scalar reference uses `wrapping_add` to match the
//!   asm).
//!
//! Only the 8-bit luma converters are ported; the 16-bit variants work on
//! `int32_t` samples cast through `int16_t *` and use `pmuldq`/`psrlq`
//! (logical shift where C uses arithmetic), and the chroma variants are
//! the same pipeline over two planes.

use crate::dispatch::has_avx2;

// ---------------------------------------------------------------- scalar

/// `lumRangeToJpeg_c` (8-bit): literal C reference.
pub fn lum_range_to_jpeg8_scalar(dst: &mut [i16], coeff: u32, offset: i64) {
    let coeff = coeff as u16;
    let offset = offset as i32;
    for v in dst.iter_mut() {
        let y = (*v as i32).wrapping_mul(coeff as i32).wrapping_add(offset) >> 14;
        *v = y.min(i16::MAX as i32) as i16;
    }
}

/// `lumRangeFromJpeg_c` (8-bit): literal C reference.
pub fn lum_range_from_jpeg8_scalar(dst: &mut [i16], coeff: u32, offset: i64) {
    let coeff = coeff as u16;
    let offset = offset as i32;
    for v in dst.iter_mut() {
        let y = (*v as i32).wrapping_mul(coeff as i32).wrapping_add(offset) >> 14;
        *v = y as i16;
    }
}

// ---------------------------------------------------------------- public dispatch

/// `ff_lumRangeToJpeg8_avx2`: AVX2 when available, else the C reference.
///
/// `coeff` must be `< 0x8000` (true for every coefficient FFmpeg computes);
/// larger values are interpreted as signed by `pmaddwd` in the AVX2 path.
pub fn lum_range_to_jpeg8(dst: &mut [i16], coeff: u32, offset: i64) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 16 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // slice is valid for dst.len() elements, and the loop only
            // touches i + 16 <= dst.len().
            unsafe { lum_range8_avx2(dst, coeff, offset, true) };
            return;
        }
    }
    lum_range_to_jpeg8_scalar(dst, coeff, offset);
}

/// `ff_lumRangeFromJpeg8_avx2`: AVX2 when available, else the C reference.
///
/// Same `coeff < 0x8000` requirement as [`lum_range_to_jpeg8`].
pub fn lum_range_from_jpeg8(dst: &mut [i16], coeff: u32, offset: i64) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 16 {
            // SAFETY: feature checks as in `lum_range_to_jpeg8`; the slice
            // is valid for dst.len() elements.
            unsafe { lum_range8_avx2(dst, coeff, offset, false) };
            return;
        }
    }
    lum_range_from_jpeg8_scalar(dst, coeff, offset);
}

// ---------------------------------------------------------------- AVX2

/// Shared AVX2 body of the 8-bit luma converters (`to_jpeg` selects the
/// `FFMIN` step and the final truncation semantics).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lum_range8_avx2(dst: &mut [i16], coeff: u32, offset: i64, to_jpeg: bool) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that `dst` is a valid slice of
    // dst.len() i16. Full iterations need i + 16 <= dst.len(); the tail
    // indexes i < dst.len() only.
    unsafe {
        let n = dst.len();
        let zero = _mm256_setzero_si256();
        // VBROADCASTSS m2, xm2: every dword is the coefficient bit pattern.
        let c = _mm256_set1_epi32(coeff as i32);
        let off = _mm256_set1_epi32(offset as i32);
        let cap = _mm256_set1_epi32(i16::MAX as i32);
        let mut i = 0usize;
        while i + 16 <= n {
            let v = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            // punpcklwd/punpckhwd with zero, pmaddwd: the even lanes hold the
            // sample, the odd lanes zero, so each i32 lane is
            // sample * (i16)coeff (exactly the asm's pmaddwd).
            let lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(v, zero), c);
            let hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(v, zero), c);
            let lo = _mm256_srai_epi32(_mm256_add_epi32(lo, off), 14);
            let hi = _mm256_srai_epi32(_mm256_add_epi32(hi, off), 14);
            // PMINSD for the ToJpeg variant, exactly C's FFMIN (the 8-bit
            // asm path relies on packssdw's upper saturation instead).
            let (lo, hi) = if to_jpeg {
                (_mm256_min_epi32(lo, cap), _mm256_min_epi32(hi, cap))
            } else {
                (lo, hi)
            };
            // C assigns to int16_t: truncate to the low word and sign
            // extend, then packssdw is exact (no saturation).
            let lo = _mm256_srai_epi32(_mm256_slli_epi32(lo, 16), 16);
            let hi = _mm256_srai_epi32(_mm256_slli_epi32(hi, 16), 16);
            let r = _mm256_packs_epi32(lo, hi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 16;
        }
        // Tail: per-element C reference (with the same truncating i16
        // conversion the vector body implements).
        while i < n {
            let v = *dst.get_unchecked(i);
            let y = (v as i32)
                .wrapping_mul(coeff as u16 as i32)
                .wrapping_add(offset as i32)
                >> 14;
            let y = if to_jpeg { y.min(i16::MAX as i32) } else { y };
            *dst.get_unchecked_mut(i) = y as i16;
            i += 1;
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: u32) -> Vec<i16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 16) as i16
            })
            .collect()
    }

    /// Realistic 8-bit lum coefficients: limited range (16..235) to full
    /// (0..255) and back, as `solve_range_convert` computes them for
    /// `mult_shift = 14`, `src_bits = 15`, `bit_depth = 8`.
    fn realistic() -> [(u32, i64); 2] {
        // limited -> full: src_min=16, src_max=235, dst_min=0, dst_max=255
        // full -> limited: src_min=0,  src_max=255, dst_min=16, dst_max=235
        let solve = |src_min: i64, src_max: i64, dst_min: i64, dst_max: i64| {
            let src_range = src_max - src_min;
            let dst_range = dst_max - dst_min;
            let total_shift = 14 + 7;
            // *coeff = AV_CEIL_RSHIFT(((uint64_t)dst_range << total_shift)
            //                         / src_range, src_shift)
            let q = (dst_range << total_shift) / src_range;
            let coeff = (q + (1 << 7) - 1) >> 7;
            let offset = (dst_max << total_shift) - (src_max << 7) * coeff + (1 << 13);
            (coeff as u32, offset)
        };
        [solve(16, 235, 0, 255), solve(0, 255, 16, 235)]
    }

    #[test]
    fn realistic_coefficients_match_swscale() {
        let r = realistic();
        assert_eq!(r[0], (19078, -39_084_288), "limited->full");
        assert_eq!(r[1], (14071, 33_561_472), "full->limited");
        assert!(r.iter().all(|&(c, _)| c < 0x8000));
    }

    #[test]
    fn matches_scalar_all_lengths() {
        for &(coeff, offset) in &realistic() {
            for n in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 100] {
                let src = pattern(n, n as u32 + 1);
                let mut a = src.clone();
                let mut b = src.clone();
                lum_range_to_jpeg8_scalar(&mut a, coeff, offset);
                lum_range_to_jpeg8(&mut b, coeff, offset);
                assert_eq!(a, b, "to coeff={coeff} n={n}");
                let mut a = src.clone();
                let mut b = src.clone();
                lum_range_from_jpeg8_scalar(&mut a, coeff, offset);
                lum_range_from_jpeg8(&mut b, coeff, offset);
                assert_eq!(a, b, "from coeff={coeff} n={n}");
            }
        }
    }

    /// Exhaustive over every i16 sample for coefficients small enough that
    /// the whole range stays representable, plus the realistic pairs over
    /// the full i16 domain (the truncation fixup makes every input valid).
    #[test]
    fn exhaustive_sample_values() {
        let cases: [(u32, i64); 6] = [
            (0, 0),
            (0x7fff, 0),
            (8192, 0),
            (12345, -1234),
            (19078, -39_084_288),
            (14071, 33_561_472),
        ];
        for &(coeff, offset) in &cases {
            let src: Vec<i16> = (i16::MIN..=i16::MAX).collect();
            let mut a = src.clone();
            let mut b = src.clone();
            lum_range_to_jpeg8_scalar(&mut a, coeff, offset);
            lum_range_to_jpeg8(&mut b, coeff, offset);
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x, y, "to coeff={coeff} off={offset} v={}", src[i]);
            }
            let mut a = src.clone();
            let mut b = src.clone();
            lum_range_from_jpeg8_scalar(&mut a, coeff, offset);
            lum_range_from_jpeg8(&mut b, coeff, offset);
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x, y, "from coeff={coeff} off={offset} v={}", src[i]);
            }
        }
    }

    #[test]
    fn lane_positions() {
        for &(coeff, offset) in &realistic() {
            for pos in 0..48usize {
                let mut src = vec![0i16; 48];
                src[pos] = 1234;
                let mut a = src.clone();
                let mut b = src.clone();
                lum_range_to_jpeg8_scalar(&mut a, coeff, offset);
                lum_range_to_jpeg8(&mut b, coeff, offset);
                assert_eq!(a, b, "to pos={pos}");
                let mut a = src.clone();
                let mut b = src.clone();
                lum_range_from_jpeg8_scalar(&mut a, coeff, offset);
                lum_range_from_jpeg8(&mut b, coeff, offset);
                assert_eq!(a, b, "from pos={pos}");
                // only the planted lane may change for the from-variant
                // (offset is shared, so compare to the all-zero baseline).
                let mut base = vec![0i16; 48];
                lum_range_from_jpeg8(&mut base, coeff, offset);
                for i in 0..48 {
                    if i != pos {
                        assert_eq!(b[i], base[i], "from leak pos={pos} i={i}");
                    }
                }
            }
        }
    }

    #[test]
    fn canaries() {
        const CANARY: i16 = -0x5A5;
        for &(coeff, offset) in &realistic() {
            for n in [16usize, 17, 31, 32, 33] {
                let mut buf = vec![CANARY; n + 10];
                lum_range_to_jpeg8(&mut buf[5..5 + n], coeff, offset);
                assert_eq!(buf[..5], [CANARY; 5], "to pre n={n}");
                assert_eq!(buf[5 + n..], [CANARY; 5], "to post n={n}");
                let mut buf = vec![CANARY; n + 10];
                lum_range_from_jpeg8(&mut buf[5..5 + n], coeff, offset);
                assert_eq!(buf[..5], [CANARY; 5], "from pre n={n}");
                assert_eq!(buf[5 + n..], [CANARY; 5], "from post n={n}");
            }
        }
    }
}
