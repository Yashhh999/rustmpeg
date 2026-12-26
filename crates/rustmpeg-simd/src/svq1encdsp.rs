/*
 * SVQ1 encoder DSP.
 *
 * Ported from FFmpeg libavcodec/svq1encdsp.h (scalar C reference) and
 * libavcodec/x86/svq1enc.asm (SSE2, Loren Merritt).
 */

/// Scalar C reference: sum of squared differences between signed 8-bit `pix1`
/// and signed 16-bit `pix2` over `size` elements.
#[inline]
pub fn ssd_int8_vs_int16_scalar(pix1: &[i8], pix2: &[i16], size: usize) -> i32 {
    debug_assert!(pix1.len() >= size && pix2.len() >= size);
    let mut score: i32 = 0;
    let mut i = 0usize;
    while i < size {
        let d = (pix1[i] as i32) - (pix2[i] as i32);
        score = score.wrapping_add(d.wrapping_mul(d));
        i += 1;
    }
    score
}

/// Runtime-dispatched SSD (int8 vs int16).
#[inline]
pub fn ssd_int8_vs_int16(pix1: &[i8], pix2: &[i16], size: usize) -> i32 {
    debug_assert!(pix1.len() >= size && pix2.len() >= size);
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() {
            // SAFETY: AVX2 verified by runtime check.
            unsafe {
                return ssd_int8_vs_int16_avx2(pix1, pix2, size);
            }
        }
    }
    ssd_int8_vs_int16_scalar(pix1, pix2, size)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ssd_int8_vs_int16_avx2(pix1: &[i8], pix2: &[i16], size: usize) -> i32 {
    use core::arch::x86_64::*;

    // SAFETY: caller guarantees AVX2. All loads are unaligned.
    // We use 32-bit lanes to match the C reference exactly for the full i16 range.
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut i: usize = 0;
        while i + 8 <= size {
            // Load 8 i8 and sign-extend to 8 i32.
            let p1_128 = _mm_loadl_epi64(pix1.as_ptr().add(i) as *const __m128i);
            let p1_32 = _mm256_cvtepi8_epi32(p1_128);
            // Load 8 i16 and sign-extend to 8 i32.
            let p2_128 = _mm_loadu_si128(pix2.as_ptr().add(i) as *const __m128i);
            let p2_32 = _mm256_cvtepi16_epi32(p2_128);
            let diff = _mm256_sub_epi32(p2_32, p1_32);
            let sq = _mm256_mullo_epi32(diff, diff);
            acc = _mm256_add_epi32(acc, sq);
            i += 8;
        }

        // Horizontal sum 256 -> scalar
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256(acc, 1);
        let sum128 = _mm_add_epi32(lo, hi);
        let sum_hi = _mm_shuffle_epi32(sum128, 0xEE);
        let sum2 = _mm_add_epi32(sum128, sum_hi);
        let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0x55));
        let mut score = _mm_cvtsi128_si32(sum1);

        while i < size {
            let d = (pix1[i] as i32) - (pix2[i] as i32);
            score = score.wrapping_add(d.wrapping_mul(d));
            i += 1;
        }
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }

    #[test]
    fn test_ssd_int8_vs_int16_basic() {
        let a: [i8; 8] = [1, -2, 3, -4, 5, -6, 7, -8];
        let b: [i16; 8] = [2, -1, 4, -3, 6, -5, 8, -7];
        let s = ssd_int8_vs_int16_scalar(&a, &b, 8);
        // each diff is -1 or 1 => sq 1, 8 times = 8
        assert_eq!(s, 8);
    }

    #[test]
    fn test_ssd_int8_vs_int16_random_and_tails() {
        let mut state = 0x1234_5678u32;
        for &size in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 255, 256] {
            let mut p1 = vec![0i8; size + 16];
            let mut p2 = vec![0i16; size + 16];
            for i in 0..size {
                p1[i] = (lcg_next(&mut state) & 0xFF) as i8;
                p2[i] = (lcg_next(&mut state) & 0xFFFF) as i16;
            }
            let scalar = ssd_int8_vs_int16_scalar(&p1, &p2, size);
            let disp = ssd_int8_vs_int16(&p1, &p2, size);
            assert_eq!(scalar, disp, "size={size}");
            #[cfg(target_arch = "x86_64")]
            {
                if crate::dispatch::has_avx2() {
                    let avx2 = unsafe { ssd_int8_vs_int16_avx2(&p1, &p2, size) };
                    assert_eq!(scalar, avx2, "avx2 size={size}");
                }
            }
        }
    }
}
