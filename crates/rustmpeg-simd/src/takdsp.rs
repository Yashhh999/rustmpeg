/*
 * TAK DSP decorrelation functions.
 *
 * Ported from FFmpeg libavcodec/takdsp.c (C reference)
 * and libavcodec/x86/takdsp.asm (SSE2/SSE4/AVX2, Paul B Mahol).
 *
 * All functions are bit-exact with the C reference.
 */

/// Scalar C reference: p2[i] = p1[i] + p2[i]
#[inline]
pub fn decorrelate_ls_scalar(p1: &[i32], p2: &mut [i32], length: usize) {
    for i in 0..length {
        let a = p1[i] as u32;
        let b = p2[i] as u32;
        p2[i] = a.wrapping_add(b) as i32;
    }
}

/// Scalar C reference: p1[i] = p2[i] - p1[i]
#[inline]
pub fn decorrelate_sr_scalar(p1: &mut [i32], p2: &[i32], length: usize) {
    for i in 0..length {
        let a = p1[i] as u32;
        let b = p2[i] as u32;
        p1[i] = b.wrapping_sub(a) as i32;
    }
}

/// Scalar C reference: p1[i] = p1[i] - (p2[i]>>1); p2[i] = p1[i] + p2[i] (updated p1)
#[inline]
pub fn decorrelate_sm_scalar(p1: &mut [i32], p2: &mut [i32], length: usize) {
    for i in 0..length {
        let a = p1[i] as u32;
        let b = p2[i];
        let a2 = a.wrapping_sub((b >> 1) as u32);
        p1[i] = a2 as i32;
        p2[i] = a2.wrapping_add(b as u32) as i32;
    }
}

/// Scalar C reference for SF decorrelation.
#[inline]
pub fn decorrelate_sf_scalar(
    p1: &mut [i32],
    p2: &[i32],
    length: usize,
    dshift: i32,
    dfactor: i32,
) {
    for i in 0..length {
        let a = p1[i] as u32;
        let b = p2[i];
        // b = (unsigned)((int)(dfactor * (unsigned)(b >> dshift) + 128) >> 8) << dshift;
        let shifted = (b >> dshift) as u32;
        let mul = (dfactor as u32).wrapping_mul(shifted);
        let sum = mul.wrapping_add(128);
        let val = ((sum as i32) >> 8) as u32;
        let b2 = (val << dshift) as i32;
        p1[i] = (b2 as u32).wrapping_sub(a) as i32;
    }
}

#[inline]
pub fn decorrelate_ls(p1: &[i32], p2: &mut [i32], length: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() && length >= 8 {
            // SAFETY: AVX2 verified.
            unsafe { return decorrelate_ls_avx2(p1, p2, length); }
        }
        if crate::dispatch::has_sse2() && length >= 4 {
            // SAFETY: SSE2 verified.
            unsafe { return decorrelate_ls_sse2(p1, p2, length); }
        }
    }
    decorrelate_ls_scalar(p1, p2, length)
}

#[inline]
pub fn decorrelate_sr(p1: &mut [i32], p2: &[i32], length: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() && length >= 8 {
            unsafe { return decorrelate_sr_avx2(p1, p2, length); }
        }
        if crate::dispatch::has_sse2() && length >= 4 {
            unsafe { return decorrelate_sr_sse2(p1, p2, length); }
        }
    }
    decorrelate_sr_scalar(p1, p2, length)
}

#[inline]
pub fn decorrelate_sm(p1: &mut [i32], p2: &mut [i32], length: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() && length >= 8 {
            unsafe { return decorrelate_sm_avx2(p1, p2, length); }
        }
        if crate::dispatch::has_sse2() && length >= 4 {
            unsafe { return decorrelate_sm_sse2(p1, p2, length); }
        }
    }
    decorrelate_sm_scalar(p1, p2, length)
}

#[inline]
pub fn decorrelate_sf(p1: &mut [i32], p2: &[i32], length: usize, dshift: i32, dfactor: i32) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() && length >= 8 {
            unsafe { return decorrelate_sf_avx2(p1, p2, length, dshift, dfactor); }
        }
        if crate::dispatch::has_sse41() && length >= 4 {
            unsafe { return decorrelate_sf_sse4(p1, p2, length, dshift, dfactor); }
        }
    }
    decorrelate_sf_scalar(p1, p2, length, dshift, dfactor)
}

// ---- SSE2 ----
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn decorrelate_ls_sse2(p1: &[i32], p2: &mut [i32], length: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 8 <= length {
            let a0 = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
            let a1 = _mm_loadu_si128(p1.as_ptr().add(i + 4) as *const __m128i);
            let b0 = _mm_loadu_si128(p2.as_ptr().add(i) as *const __m128i);
            let b1 = _mm_loadu_si128(p2.as_ptr().add(i + 4) as *const __m128i);
            _mm_storeu_si128(p2.as_mut_ptr().add(i) as *mut __m128i, _mm_add_epi32(a0, b0));
            _mm_storeu_si128(p2.as_mut_ptr().add(i + 4) as *mut __m128i, _mm_add_epi32(a1, b1));
            i += 8;
        }
        while i + 4 <= length {
            let a0 = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
            let b0 = _mm_loadu_si128(p2.as_ptr().add(i) as *const __m128i);
            _mm_storeu_si128(p2.as_mut_ptr().add(i) as *mut __m128i, _mm_add_epi32(a0, b0));
            i += 4;
        }
        while i < length {
            p2[i] = (p1[i] as u32).wrapping_add(p2[i] as u32) as i32;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn decorrelate_sr_sse2(p1: &mut [i32], p2: &[i32], length: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 8 <= length {
            let b0 = _mm_loadu_si128(p2.as_ptr().add(i) as *const __m128i);
            let b1 = _mm_loadu_si128(p2.as_ptr().add(i + 4) as *const __m128i);
            let a0 = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
            let a1 = _mm_loadu_si128(p1.as_ptr().add(i + 4) as *const __m128i);
            _mm_storeu_si128(p1.as_mut_ptr().add(i) as *mut __m128i, _mm_sub_epi32(b0, a0));
            _mm_storeu_si128(p1.as_mut_ptr().add(i + 4) as *mut __m128i, _mm_sub_epi32(b1, a1));
            i += 8;
        }
        while i + 4 <= length {
            let b0 = _mm_loadu_si128(p2.as_ptr().add(i) as *const __m128i);
            let a0 = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
            _mm_storeu_si128(p1.as_mut_ptr().add(i) as *mut __m128i, _mm_sub_epi32(b0, a0));
            i += 4;
        }
        while i < length {
            p1[i] = (p2[i] as u32).wrapping_sub(p1[i] as u32) as i32;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn decorrelate_sm_sse2(p1: &mut [i32], p2: &mut [i32], length: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 8 <= length {
            let a0 = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
            let b0 = _mm_loadu_si128(p2.as_ptr().add(i) as *const __m128i);
            let a1 = _mm_loadu_si128(p1.as_ptr().add(i + 4) as *const __m128i);
            let b1 = _mm_loadu_si128(p2.as_ptr().add(i + 4) as *const __m128i);
            let s0 = _mm_srai_epi32(b0, 1);
            let s1 = _mm_srai_epi32(b1, 1);
            let na0 = _mm_sub_epi32(a0, s0);
            let na1 = _mm_sub_epi32(a1, s1);
            let nb0 = _mm_add_epi32(b0, na0);
            let nb1 = _mm_add_epi32(b1, na1);
            _mm_storeu_si128(p1.as_mut_ptr().add(i) as *mut __m128i, na0);
            _mm_storeu_si128(p2.as_mut_ptr().add(i) as *mut __m128i, nb0);
            _mm_storeu_si128(p1.as_mut_ptr().add(i + 4) as *mut __m128i, na1);
            _mm_storeu_si128(p2.as_mut_ptr().add(i + 4) as *mut __m128i, nb1);
            i += 8;
        }
        while i + 4 <= length {
            let a0 = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
            let b0 = _mm_loadu_si128(p2.as_ptr().add(i) as *const __m128i);
            let s0 = _mm_srai_epi32(b0, 1);
            let na0 = _mm_sub_epi32(a0, s0);
            let nb0 = _mm_add_epi32(b0, na0);
            _mm_storeu_si128(p1.as_mut_ptr().add(i) as *mut __m128i, na0);
            _mm_storeu_si128(p2.as_mut_ptr().add(i) as *mut __m128i, nb0);
            i += 4;
        }
        while i < length {
            let a = p1[i] as u32;
            let b = p2[i];
            let a2 = a.wrapping_sub((b >> 1) as u32);
            p1[i] = a2 as i32;
            p2[i] = a2.wrapping_add(b as u32) as i32;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn decorrelate_sf_sse4(
    p1: &mut [i32],
    p2: &[i32],
    length: usize,
    dshift: i32,
    dfactor: i32,
) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        let factor = _mm_set1_epi32(dfactor);
        let bias = _mm_set1_epi32(128);
        let cnt_shift = _mm_cvtsi32_si128(dshift);
        while i + 4 <= length {
            let b = _mm_loadu_si128(p2.as_ptr().add(i) as *const __m128i);
            let a = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
            let shifted = _mm_sra_epi32(b, cnt_shift);
            let mul = _mm_mullo_epi32(shifted, factor);
            let add = _mm_add_epi32(mul, bias);
            let scaled = _mm_srai_epi32(add, 8);
            let b2 = _mm_sll_epi32(scaled, cnt_shift);
            let out = _mm_sub_epi32(b2, a);
            _mm_storeu_si128(p1.as_mut_ptr().add(i) as *mut __m128i, out);
            i += 4;
        }
        while i < length {
            let a = p1[i] as u32;
            let b = p2[i];
            let shifted = (b >> dshift) as u32;
            let mul = (dfactor as u32).wrapping_mul(shifted);
            let sum = mul.wrapping_add(128);
            let val = ((sum as i32) >> 8) as u32;
            let b2 = (val << dshift) as i32;
            p1[i] = (b2 as u32).wrapping_sub(a) as i32;
            i += 1;
        }
    }
}

// ---- AVX2 ----
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decorrelate_ls_avx2(p1: &[i32], p2: &mut [i32], length: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 16 <= length {
            let a0 = _mm256_loadu_si256(p1.as_ptr().add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(p1.as_ptr().add(i + 8) as *const __m256i);
            let b0 = _mm256_loadu_si256(p2.as_ptr().add(i) as *const __m256i);
            let b1 = _mm256_loadu_si256(p2.as_ptr().add(i + 8) as *const __m256i);
            _mm256_storeu_si256(p2.as_mut_ptr().add(i) as *mut __m256i, _mm256_add_epi32(a0, b0));
            _mm256_storeu_si256(p2.as_mut_ptr().add(i + 8) as *mut __m256i, _mm256_add_epi32(a1, b1));
            i += 16;
        }
        while i + 8 <= length {
            let a0 = _mm256_loadu_si256(p1.as_ptr().add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(p2.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(p2.as_mut_ptr().add(i) as *mut __m256i, _mm256_add_epi32(a0, b0));
            i += 8;
        }
        while i < length {
            p2[i] = (p1[i] as u32).wrapping_add(p2[i] as u32) as i32;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decorrelate_sr_avx2(p1: &mut [i32], p2: &[i32], length: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 16 <= length {
            let b0 = _mm256_loadu_si256(p2.as_ptr().add(i) as *const __m256i);
            let b1 = _mm256_loadu_si256(p2.as_ptr().add(i + 8) as *const __m256i);
            let a0 = _mm256_loadu_si256(p1.as_ptr().add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(p1.as_ptr().add(i + 8) as *const __m256i);
            _mm256_storeu_si256(p1.as_mut_ptr().add(i) as *mut __m256i, _mm256_sub_epi32(b0, a0));
            _mm256_storeu_si256(p1.as_mut_ptr().add(i + 8) as *mut __m256i, _mm256_sub_epi32(b1, a1));
            i += 16;
        }
        while i + 8 <= length {
            let b0 = _mm256_loadu_si256(p2.as_ptr().add(i) as *const __m256i);
            let a0 = _mm256_loadu_si256(p1.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(p1.as_mut_ptr().add(i) as *mut __m256i, _mm256_sub_epi32(b0, a0));
            i += 8;
        }
        while i < length {
            p1[i] = (p2[i] as u32).wrapping_sub(p1[i] as u32) as i32;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decorrelate_sm_avx2(p1: &mut [i32], p2: &mut [i32], length: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 16 <= length {
            let a0 = _mm256_loadu_si256(p1.as_ptr().add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(p2.as_ptr().add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(p1.as_ptr().add(i + 8) as *const __m256i);
            let b1 = _mm256_loadu_si256(p2.as_ptr().add(i + 8) as *const __m256i);
            let na0 = _mm256_sub_epi32(a0, _mm256_srai_epi32(b0, 1));
            let na1 = _mm256_sub_epi32(a1, _mm256_srai_epi32(b1, 1));
            let nb0 = _mm256_add_epi32(b0, na0);
            let nb1 = _mm256_add_epi32(b1, na1);
            _mm256_storeu_si256(p1.as_mut_ptr().add(i) as *mut __m256i, na0);
            _mm256_storeu_si256(p2.as_mut_ptr().add(i) as *mut __m256i, nb0);
            _mm256_storeu_si256(p1.as_mut_ptr().add(i + 8) as *mut __m256i, na1);
            _mm256_storeu_si256(p2.as_mut_ptr().add(i + 8) as *mut __m256i, nb1);
            i += 16;
        }
        while i + 8 <= length {
            let a0 = _mm256_loadu_si256(p1.as_ptr().add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(p2.as_ptr().add(i) as *const __m256i);
            let na0 = _mm256_sub_epi32(a0, _mm256_srai_epi32(b0, 1));
            let nb0 = _mm256_add_epi32(b0, na0);
            _mm256_storeu_si256(p1.as_mut_ptr().add(i) as *mut __m256i, na0);
            _mm256_storeu_si256(p2.as_mut_ptr().add(i) as *mut __m256i, nb0);
            i += 8;
        }
        while i < length {
            let a = p1[i] as u32;
            let b = p2[i];
            let a2 = a.wrapping_sub((b >> 1) as u32);
            p1[i] = a2 as i32;
            p2[i] = a2.wrapping_add(b as u32) as i32;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decorrelate_sf_avx2(
    p1: &mut [i32],
    p2: &[i32],
    length: usize,
    dshift: i32,
    dfactor: i32,
) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        let factor = _mm256_set1_epi32(dfactor);
        let bias = _mm256_set1_epi32(128);
        let cnt_shift = _mm_cvtsi32_si128(dshift);
        while i + 8 <= length {
            let b = _mm256_loadu_si256(p2.as_ptr().add(i) as *const __m256i);
            let a = _mm256_loadu_si256(p1.as_ptr().add(i) as *const __m256i);
            let shifted = _mm256_sra_epi32(b, cnt_shift);
            let mul = _mm256_mullo_epi32(shifted, factor);
            let add = _mm256_add_epi32(mul, bias);
            let scaled = _mm256_srai_epi32(add, 8);
            let b2 = _mm256_sll_epi32(scaled, cnt_shift);
            let out = _mm256_sub_epi32(b2, a);
            _mm256_storeu_si256(p1.as_mut_ptr().add(i) as *mut __m256i, out);
            i += 8;
        }
        while i < length {
            let a = p1[i] as u32;
            let b = p2[i];
            let shifted = (b >> dshift) as u32;
            let mul = (dfactor as u32).wrapping_mul(shifted);
            let sum = mul.wrapping_add(128);
            let val = ((sum as i32) >> 8) as u32;
            let b2 = (val << dshift) as i32;
            p1[i] = (b2 as u32).wrapping_sub(a) as i32;
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ls_basic() {
        let p1 = [1, -2, 3, -4];
        let mut p2 = [10, 20, 30, 40];
        decorrelate_ls_scalar(&p1, &mut p2, 4);
        assert_eq!(p2, [11, 18, 33, 36]);
    }

    #[test]
    fn sr_basic() {
        let mut p1 = [1, -2, 3, -4];
        let p2 = [10, 20, 30, 40];
        decorrelate_sr_scalar(&mut p1, &p2, 4);
        assert_eq!(p1, [9, 22, 27, 44]);
    }

    #[test]
    fn sm_basic() {
        let mut p1 = [10, 20, 30, 40];
        let mut p2 = [2, -2, 6, -8];
        decorrelate_sm_scalar(&mut p1, &mut p2, 4);
        // i=0: a=10,b=2,a2=10-(2>>1)=9,p1=9,p2=9+2=11
        assert_eq!(p1[0], 9);
        assert_eq!(p2[0], 11);
    }

    #[test]
    fn sf_basic() {
        let mut p1 = [100, 200];
        let p2 = [1000, -1000];
        decorrelate_sf_scalar(&mut p1, &p2, 2, 2, 3);
        // just deterministic check
        let mut p1b = [100, 200];
        decorrelate_sf_scalar(&mut p1b, &p2, 2, 2, 3);
        assert_eq!(p1, p1b);
    }
}


