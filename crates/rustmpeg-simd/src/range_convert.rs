//! Video/JPEG range conversion of intermediate samples, from
//! `libswscale/x86/range_convert.asm` (release/9.1; the file has genuine
//! `INIT_YMM avx2` instantiations of every macro: 8-bit and 16-bit, luma and
//! chroma, to and from JPEG range).
//!
//! C references (`libswscale/swscale.c`):
//! - `lumRangeToJpeg_c`: `dst[i] = FFMIN((dst[i] * (uint16_t)coeff +
//!   (int32_t)offset) >> 14, 32767)`
//! - `lumRangeFromJpeg_c`: `dst[i] = (dst[i] * (uint16_t)coeff +
//!   (int32_t)offset) >> 14`
//! - `chrRangeToJpeg_c` / `chrRangeFromJpeg_c`: the same per-plane body on
//!   `dstU` and `dstV`.
//! - `{lum,chr}Range{To,From}Jpeg16_c`: the samples are `int32_t` (C casts
//!   the `int16_t *` arguments), `coeff` is a full `uint32_t`, the
//!   accumulator is `int64_t` shifted right by 18, and the To variants take
//!   `FFMIN(.., (1 << 19) - 1)`.
//!
//! The asm (`LUMCONVERTRANGE` / `CHRCONVERTRANGE`):
//! - 8-bit: `punpckhwd/punpcklwd` with zero, `pmaddwd` with the broadcast
//!   `coeff` dword, `paddd` the broadcast `offset` dword, `psrad 14`,
//!   `packssdw`.
//! - 16-bit: `pmuldq` of the even `int32` samples (the odd ones after
//!   `pshufd 0xb1`) with the broadcast `coeff`, `paddq` the broadcast
//!   `offset`, `psrlq 18`, `pshufd 0xd8`, `punpckldq`, and `pminsd` with
//!   `(1 << 19) - 1` for the To variants.
//!
//! Bit-exactness notes (the traps of these kernels):
//! - 8-bit: `pmaddwd` interprets the 16-bit coefficient as *signed*, while
//!   C uses `uint16_t`. The two agree for every coefficient FFmpeg computes
//!   (`coeff < 0x8000`); this port requires that and documents it.
//! - 8-bit: `packssdw` saturates, while the C assignment to `int16_t`
//!   truncates (gcc: modulo 2^16, implementation-defined). This port
//!   reproduces the C truncation with `pslld 16` / `psrad 16` before the
//!   pack, so the AVX2 path equals the C reference for *every* input, not
//!   just the range where the asm happens to agree.
//! - 16-bit: `pmuldq` also interprets `coeff` as a *signed* dword; this
//!   port requires `coeff < 0x8000_0000` (true for every coefficient
//!   FFmpeg computes).
//! - 16-bit: the asm shifts the 64-bit accumulator *logically* (`psrlq`)
//!   while C shifts the `int64_t` arithmetically. The final `punpckldq`
//!   keeps only the low dword of each shifted lane, i.e. bits 18..49 of the
//!   accumulator, and those bits are identical for both shifts. This port
//!   follows the asm; the documented equivalence makes the result equal to
//!   C's `int` (the assignment to `int32_t` truncates anyway).
//! - `paddd`/`paddq` and the C `int`/`int64_t` additions both wrap on
//!   overflow (C overflow is UB; the scalar reference uses `wrapping_*` to
//!   match the asm).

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

/// `chrRangeToJpeg_c` (8-bit): the 8-bit luma body on both chroma planes.
pub fn chr_range_to_jpeg8_scalar(dst_u: &mut [i16], dst_v: &mut [i16], coeff: u32, offset: i64) {
    lum_range_to_jpeg8_scalar(dst_u, coeff, offset);
    lum_range_to_jpeg8_scalar(dst_v, coeff, offset);
}

/// `chrRangeFromJpeg_c` (8-bit): the 8-bit luma body on both chroma planes.
pub fn chr_range_from_jpeg8_scalar(dst_u: &mut [i16], dst_v: &mut [i16], coeff: u32, offset: i64) {
    lum_range_from_jpeg8_scalar(dst_u, coeff, offset);
    lum_range_from_jpeg8_scalar(dst_v, coeff, offset);
}

/// `lumRangeToJpeg16_c`: `int32_t` samples, `int64_t` accumulator,
/// `FFMIN(.., (1 << 19) - 1)`.
pub fn lum_range_to_jpeg16_scalar(dst: &mut [i32], coeff: u32, offset: i64) {
    for v in dst.iter_mut() {
        let y = ((*v as i64).wrapping_mul(coeff as i64).wrapping_add(offset) >> 18) as i32;
        *v = y.min((1 << 19) - 1);
    }
}

/// `lumRangeFromJpeg16_c`: `int32_t` samples, `int64_t` accumulator.
pub fn lum_range_from_jpeg16_scalar(dst: &mut [i32], coeff: u32, offset: i64) {
    for v in dst.iter_mut() {
        *v = ((*v as i64).wrapping_mul(coeff as i64).wrapping_add(offset) >> 18) as i32;
    }
}

/// `chrRangeToJpeg16_c`: the 16-bit luma body on both chroma planes.
pub fn chr_range_to_jpeg16_scalar(dst_u: &mut [i32], dst_v: &mut [i32], coeff: u32, offset: i64) {
    lum_range_to_jpeg16_scalar(dst_u, coeff, offset);
    lum_range_to_jpeg16_scalar(dst_v, coeff, offset);
}

/// `chrRangeFromJpeg16_c`: the 16-bit luma body on both chroma planes.
pub fn chr_range_from_jpeg16_scalar(dst_u: &mut [i32], dst_v: &mut [i32], coeff: u32, offset: i64) {
    lum_range_from_jpeg16_scalar(dst_u, coeff, offset);
    lum_range_from_jpeg16_scalar(dst_v, coeff, offset);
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
            unsafe { range8_avx2(dst, coeff, offset, true) };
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
            unsafe { range8_avx2(dst, coeff, offset, false) };
            return;
        }
    }
    lum_range_from_jpeg8_scalar(dst, coeff, offset);
}

/// `ff_chrRangeToJpeg8_avx2` (both chroma planes): AVX2 when available,
/// else the C reference.
///
/// Same `coeff < 0x8000` requirement as [`lum_range_to_jpeg8`]. The C
/// function takes one `width` for both planes; here both slices are
/// processed over their own length (equal lengths are the C contract).
pub fn chr_range_to_jpeg8(dst_u: &mut [i16], dst_v: &mut [i16], coeff: u32, offset: i64) {
    debug_assert_eq!(dst_u.len(), dst_v.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && dst_u.len() >= 16
            && dst_v.len() >= 16
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; both
            // slices are valid for their lengths and the kernel's vector
            // loop only touches i + 16 <= len with a scalar tail.
            unsafe {
                range8_avx2(dst_u, coeff, offset, true);
                range8_avx2(dst_v, coeff, offset, true);
            }
            return;
        }
    }
    chr_range_to_jpeg8_scalar(dst_u, dst_v, coeff, offset);
}

/// `ff_chrRangeFromJpeg8_avx2` (both chroma planes): AVX2 when available,
/// else the C reference.
///
/// Same `coeff < 0x8000` requirement as [`lum_range_to_jpeg8`].
pub fn chr_range_from_jpeg8(dst_u: &mut [i16], dst_v: &mut [i16], coeff: u32, offset: i64) {
    debug_assert_eq!(dst_u.len(), dst_v.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && dst_u.len() >= 16
            && dst_v.len() >= 16
        {
            // SAFETY: feature checks as in `chr_range_to_jpeg8`; both
            // slices are valid for their lengths.
            unsafe {
                range8_avx2(dst_u, coeff, offset, false);
                range8_avx2(dst_v, coeff, offset, false);
            }
            return;
        }
    }
    chr_range_from_jpeg8_scalar(dst_u, dst_v, coeff, offset);
}

/// `ff_lumRangeToJpeg16_avx2`: AVX2 when available, else the C reference.
///
/// `dst` holds `int32_t` samples (C receives an `int16_t *` and casts it).
/// `coeff` must be `< 0x8000_0000` (true for every coefficient FFmpeg
/// computes); larger values are interpreted as signed by `pmuldq` in the
/// AVX2 path.
pub fn lum_range_to_jpeg16(dst: &mut [i32], coeff: u32, offset: i64) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 8 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // slice is valid for dst.len() i32 and the loop only touches
            // i + 8 <= dst.len().
            unsafe { range16_avx2(dst, coeff, offset, true) };
            return;
        }
    }
    lum_range_to_jpeg16_scalar(dst, coeff, offset);
}

/// `ff_lumRangeFromJpeg16_avx2`: AVX2 when available, else the C reference.
///
/// Same `coeff < 0x8000_0000` requirement as [`lum_range_to_jpeg16`].
pub fn lum_range_from_jpeg16(dst: &mut [i32], coeff: u32, offset: i64) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 8 {
            // SAFETY: feature checks as in `lum_range_to_jpeg16`; the slice
            // is valid for dst.len() i32.
            unsafe { range16_avx2(dst, coeff, offset, false) };
            return;
        }
    }
    lum_range_from_jpeg16_scalar(dst, coeff, offset);
}

/// `ff_chrRangeToJpeg16_avx2` (both chroma planes): AVX2 when available,
/// else the C reference.
///
/// Same `coeff < 0x8000_0000` requirement as [`lum_range_to_jpeg16`].
pub fn chr_range_to_jpeg16(dst_u: &mut [i32], dst_v: &mut [i32], coeff: u32, offset: i64) {
    debug_assert_eq!(dst_u.len(), dst_v.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && dst_u.len() >= 8
            && dst_v.len() >= 8
        {
            // SAFETY: feature checks as in `lum_range_to_jpeg16`; both
            // slices are valid for their lengths and the kernel's vector
            // loop only touches i + 8 <= len with a scalar tail.
            unsafe {
                range16_avx2(dst_u, coeff, offset, true);
                range16_avx2(dst_v, coeff, offset, true);
            }
            return;
        }
    }
    chr_range_to_jpeg16_scalar(dst_u, dst_v, coeff, offset);
}

/// `ff_chrRangeFromJpeg16_avx2` (both chroma planes): AVX2 when available,
/// else the C reference.
///
/// Same `coeff < 0x8000_0000` requirement as [`lum_range_to_jpeg16`].
pub fn chr_range_from_jpeg16(dst_u: &mut [i32], dst_v: &mut [i32], coeff: u32, offset: i64) {
    debug_assert_eq!(dst_u.len(), dst_v.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && dst_u.len() >= 8
            && dst_v.len() >= 8
        {
            // SAFETY: feature checks as in `lum_range_to_jpeg16`; both
            // slices are valid for their lengths.
            unsafe {
                range16_avx2(dst_u, coeff, offset, false);
                range16_avx2(dst_v, coeff, offset, false);
            }
            return;
        }
    }
    chr_range_from_jpeg16_scalar(dst_u, dst_v, coeff, offset);
}

// ---------------------------------------------------------------- AVX2

/// Shared AVX2 body of the 8-bit luma converters (`to_jpeg` selects the
/// `FFMIN` step and the final truncation semantics).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn range8_avx2(dst: &mut [i16], coeff: u32, offset: i64, to_jpeg: bool) {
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

/// Shared AVX2 body of the 16-bit converters (`LUMCONVERTRANGE`/
/// `CHRCONVERTRANGE`, `%2 == 16`): `pmuldq` pairs, `paddq` offset,
/// `psrlq 18`, dword gather, optional `pminsd` cap.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn range16_avx2(dst: &mut [i32], coeff: u32, offset: i64, to_jpeg: bool) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that `dst` is a valid slice of
    // dst.len() i32. Full iterations need i + 8 <= dst.len(); the tail
    // indexes i < dst.len() only.
    unsafe {
        let n = dst.len();
        // movd xm2, coeffd; VBROADCASTSS m2: the coeff bit pattern per dword.
        let c = _mm256_set1_epi32(coeff as i32);
        // movq xm3, offsetq; VBROADCASTSD m3: the offset per qword.
        let off = _mm256_set1_epi64x(offset);
        let cap = _mm256_set1_epi32((1 << 19) - 1);
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            // pshufd m1, m0, 0xb1: move the odd samples into even dwords.
            let w = _mm256_shuffle_epi32::<0xb1>(v);
            // pmuldq: even dwords sign-extended, multiplied into i64 lanes.
            let lo = _mm256_mul_epi32(v, c);
            let hi = _mm256_mul_epi32(w, c);
            let lo = _mm256_add_epi64(lo, off);
            let hi = _mm256_add_epi64(hi, off);
            // psrlq 18: logical, unlike C's arithmetic >> 18; the gather
            // below keeps only bits 18..49, where both shifts agree.
            let lo = _mm256_srli_epi64::<18>(lo);
            let hi = _mm256_srli_epi64::<18>(hi);
            // pshufd 0xd8 gathers the low dword of every i64 lane and drops
            // the sign-extension dwords; punpckldq re-interleaves the pairs.
            let lo = _mm256_shuffle_epi32::<0xd8>(lo);
            let hi = _mm256_shuffle_epi32::<0xd8>(hi);
            let mut r = _mm256_unpacklo_epi32(lo, hi);
            if to_jpeg {
                // PMINSD m0, m4: C's FFMIN(Y, (1 << 19) - 1) on the int Y.
                r = _mm256_min_epi32(r, cap);
            }
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 8;
        }
        // Tail: per-element C reference (arithmetic shift, int truncation).
        while i < n {
            let v = *dst.get_unchecked(i);
            let y = (v as i64).wrapping_mul(coeff as i64).wrapping_add(offset) >> 18;
            let y = y as i32;
            *dst.get_unchecked_mut(i) = if to_jpeg { y.min((1 << 19) - 1) } else { y };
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

    /// Realistic 16-bit coefficients (`solve_range_convert` with
    /// `mult_shift = 18`, `src_bits = 19`, `bit_depth = 16`).
    fn realistic16() -> [(u32, i64); 2] {
        let solve = |src_min: i64, src_max: i64, dst_min: i64, dst_max: i64| {
            let src_range = src_max - src_min;
            let dst_range = dst_max - dst_min;
            let total_shift = 18 + 3;
            let q = ((dst_range as u64) << total_shift) / src_range as u64;
            let coeff = (q + (1 << 3) - 1) >> 3;
            let offset = (dst_max << total_shift) - (src_max << 3) * coeff as i64 + (1 << 17);
            (coeff as u32, offset)
        };
        // limited -> full: src 4096..60160, full -> limited: dst 4096..60160
        [solve(4096, 60160, 0, 65535), solve(0, 65535, 4096, 60160)]
    }

    #[test]
    fn realistic16_coefficients_match_swscale() {
        let r = realistic16();
        assert_eq!(r[0], (306_429, -10_041_161_728), "limited->full");
        assert_eq!(r[1], (224260, 8_589_762_592), "full->limited");
        assert!(r.iter().all(|&(c, _)| c < 0x8000_0000));
    }

    fn pattern32(n: usize, seed: u32) -> Vec<i32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                s as i32
            })
            .collect()
    }

    #[test]
    fn chroma_and_16bit_match_scalar_all_lengths() {
        for &(coeff, offset) in &realistic() {
            for n in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 100] {
                let su = pattern(n, n as u32 + 1);
                let sv = pattern(n, n as u32 + 2);
                let (mut au, mut av) = (su.clone(), sv.clone());
                let (mut bu, mut bv) = (su.clone(), sv.clone());
                chr_range_to_jpeg8_scalar(&mut au, &mut av, coeff, offset);
                chr_range_to_jpeg8(&mut bu, &mut bv, coeff, offset);
                assert_eq!((au, av), (bu, bv), "chr to coeff={coeff} n={n}");
                let (mut au, mut av) = (su.clone(), sv.clone());
                let (mut bu, mut bv) = (su.clone(), sv.clone());
                chr_range_from_jpeg8_scalar(&mut au, &mut av, coeff, offset);
                chr_range_from_jpeg8(&mut bu, &mut bv, coeff, offset);
                assert_eq!((au, av), (bu, bv), "chr from coeff={coeff} n={n}");
            }
        }
        for &(coeff, offset) in &realistic16() {
            for n in [
                0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 100,
            ] {
                let s = pattern32(n, n as u32 + 1);
                let t = pattern32(n, n as u32 + 2);
                let mut a = s.clone();
                let mut b = s.clone();
                lum_range_to_jpeg16_scalar(&mut a, coeff, offset);
                lum_range_to_jpeg16(&mut b, coeff, offset);
                assert_eq!(a, b, "lum16 to coeff={coeff} n={n}");
                let mut a = s.clone();
                let mut b = s.clone();
                lum_range_from_jpeg16_scalar(&mut a, coeff, offset);
                lum_range_from_jpeg16(&mut b, coeff, offset);
                assert_eq!(a, b, "lum16 from coeff={coeff} n={n}");
                let (mut au, mut av) = (s.clone(), t.clone());
                let (mut bu, mut bv) = (s.clone(), t.clone());
                chr_range_to_jpeg16_scalar(&mut au, &mut av, coeff, offset);
                chr_range_to_jpeg16(&mut bu, &mut bv, coeff, offset);
                assert_eq!((au, av), (bu, bv), "chr16 to coeff={coeff} n={n}");
                let (mut au, mut av) = (s.clone(), t.clone());
                let (mut bu, mut bv) = (s.clone(), t.clone());
                chr_range_from_jpeg16_scalar(&mut au, &mut av, coeff, offset);
                chr_range_from_jpeg16(&mut bu, &mut bv, coeff, offset);
                assert_eq!((au, av), (bu, bv), "chr16 from coeff={coeff} n={n}");
            }
        }
    }

    /// The identity coefficient (`1 << shift`) makes the From variants exact
    /// copies, and the To variants the cap `min(v, (1 << 19) - 1)`: a
    /// closed-form check of the whole pipeline independent of the scalar.
    #[test]
    fn identity_coefficients() {
        let src = pattern32(40, 7);
        let mut a = src.clone();
        lum_range_from_jpeg16(&mut a, 1 << 18, 0);
        assert_eq!(a, src);
        let mut a = src.clone();
        lum_range_to_jpeg16(&mut a, 1 << 18, 0);
        let expect: Vec<i32> = src.iter().map(|&v| v.min((1 << 19) - 1)).collect();
        assert_eq!(a, expect);

        let src8 = pattern(40, 7);
        let mut a = src8.clone();
        lum_range_from_jpeg8(&mut a, 1 << 14, 0);
        assert_eq!(a, src8);
        let mut u = src8.clone();
        let mut v = src8.clone();
        chr_range_from_jpeg8(&mut u, &mut v, 1 << 14, 0);
        assert_eq!(u, src8);
        assert_eq!(v, src8);
    }
}
