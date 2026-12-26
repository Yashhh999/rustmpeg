/*
 * Ut Video DSP: restore RGB planes.
 *
 * Ported from FFmpeg libavcodec/utvideodsp.c (scalar C reference) and
 * libavcodec/x86/utvideodsp.asm (SSE2/AVX2, Paul B Mahol).
 *
 * The Ut Video codec stores G as-is and R/B as (R-G+0x80) / (B-G+0x80)
 * (8-bit) or (R-G+0x200)/(B-G+0x200) masked to 10 bits. Restoration is:
 *   R = R + G - bias
 *   B = B + G - bias
 */

/// Scalar C reference: restore 8-bit RGB planes in place.
///
/// `src_r/src_g/src_b` point to the top-left pixel of each plane. `linesize_*`
/// are byte strides (may be larger than `width`). `width` and `height` are in
/// pixels.
#[inline]
pub fn restore_rgb_planes_scalar(
    src_r: &mut [u8],
    src_g: &mut [u8],
    src_b: &mut [u8],
    linesize_r: usize,
    linesize_g: usize,
    linesize_b: usize,
    width: usize,
    height: usize,
) {
    for j in 0..height {
        let r_row = j * linesize_r;
        let g_row = j * linesize_g;
        let b_row = j * linesize_b;
        for i in 0..width {
            let g = src_g[g_row + i];
            let r = src_r[r_row + i];
            let b = src_b[b_row + i];
            src_r[r_row + i] = r.wrapping_add(g).wrapping_sub(0x80);
            src_b[b_row + i] = b.wrapping_add(g).wrapping_sub(0x80);
        }
    }
}

/// Scalar C reference: restore 10-bit RGB planes in place.
///
/// Each sample is a `u16` in the low 10 bits. `linesize_*` are in samples
/// (not bytes), matching FFmpeg's `ptrdiff_t` element stride convention.
#[inline]
pub fn restore_rgb_planes10_scalar(
    src_r: &mut [u16],
    src_g: &mut [u16],
    src_b: &mut [u16],
    linesize_r: usize,
    linesize_g: usize,
    linesize_b: usize,
    width: usize,
    height: usize,
) {
    for j in 0..height {
        let r_row = j * linesize_r;
        let g_row = j * linesize_g;
        let b_row = j * linesize_b;
        for i in 0..width {
            let g = src_g[g_row + i] as i32;
            let r = src_r[r_row + i] as i32;
            let b = src_b[b_row + i] as i32;
            src_r[r_row + i] = ((r + g - 0x200) & 0x3FF) as u16;
            src_b[b_row + i] = ((b + g - 0x200) & 0x3FF) as u16;
        }
    }
}

/// Runtime-dispatched restore of 8-bit RGB planes.
#[inline]
pub fn restore_rgb_planes(
    src_r: &mut [u8],
    src_g: &mut [u8],
    src_b: &mut [u8],
    linesize_r: usize,
    linesize_g: usize,
    linesize_b: usize,
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() {
            // SAFETY: AVX2 verified by runtime check.
            unsafe {
                restore_rgb_planes_avx2(src_r, src_g, src_b, linesize_r, linesize_g, linesize_b, width, height);
            }
            return;
        }
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by runtime check.
            unsafe {
                restore_rgb_planes_sse2(src_r, src_g, src_b, linesize_r, linesize_g, linesize_b, width, height);
            }
            return;
        }
    }
    restore_rgb_planes_scalar(src_r, src_g, src_b, linesize_r, linesize_g, linesize_b, width, height);
}

/// Runtime-dispatched restore of 10-bit RGB planes.
#[inline]
pub fn restore_rgb_planes10(
    src_r: &mut [u16],
    src_g: &mut [u16],
    src_b: &mut [u16],
    linesize_r: usize,
    linesize_g: usize,
    linesize_b: usize,
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() {
            // SAFETY: AVX2 verified by runtime check.
            unsafe {
                restore_rgb_planes10_avx2(src_r, src_g, src_b, linesize_r, linesize_g, linesize_b, width, height);
            }
            return;
        }
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by runtime check.
            unsafe {
                restore_rgb_planes10_sse2(src_r, src_g, src_b, linesize_r, linesize_g, linesize_b, width, height);
            }
            return;
        }
    }
    restore_rgb_planes10_scalar(src_r, src_g, src_b, linesize_r, linesize_g, linesize_b, width, height);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn restore_rgb_planes_sse2(
    src_r: &mut [u8],
    src_g: &mut [u8],
    src_b: &mut [u8],
    linesize_r: usize,
    linesize_g: usize,
    linesize_b: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2. Unaligned loads/stores used.
    unsafe {
        let bias = _mm_set1_epi8(0x80u8 as i8);
        for j in 0..height {
            let r_row = j * linesize_r;
            let g_row = j * linesize_g;
            let b_row = j * linesize_b;
            let mut i = 0usize;
            while i + 16 <= width {
                let g = _mm_loadu_si128(src_g.as_ptr().add(g_row + i) as *const __m128i);
                let r = _mm_loadu_si128(src_r.as_ptr().add(r_row + i) as *const __m128i);
                let b = _mm_loadu_si128(src_b.as_ptr().add(b_row + i) as *const __m128i);
                let g_bias = _mm_sub_epi8(g, bias);
                let r_out = _mm_add_epi8(r, g_bias);
                let b_out = _mm_add_epi8(b, g_bias);
                _mm_storeu_si128(src_r.as_mut_ptr().add(r_row + i) as *mut __m128i, r_out);
                _mm_storeu_si128(src_b.as_mut_ptr().add(b_row + i) as *mut __m128i, b_out);
                i += 16;
            }
            while i < width {
                let g = src_g[g_row + i];
                let r = src_r[r_row + i];
                let b = src_b[b_row + i];
                src_r[r_row + i] = r.wrapping_add(g).wrapping_sub(0x80);
                src_b[b_row + i] = b.wrapping_add(g).wrapping_sub(0x80);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn restore_rgb_planes_avx2(
    src_r: &mut [u8],
    src_g: &mut [u8],
    src_b: &mut [u8],
    linesize_r: usize,
    linesize_g: usize,
    linesize_b: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. Unaligned loads/stores used.
    unsafe {
        let bias = _mm256_set1_epi8(0x80u8 as i8);
        for j in 0..height {
            let r_row = j * linesize_r;
            let g_row = j * linesize_g;
            let b_row = j * linesize_b;
            let mut i = 0usize;
            while i + 32 <= width {
                let g = _mm256_loadu_si256(src_g.as_ptr().add(g_row + i) as *const __m256i);
                let r = _mm256_loadu_si256(src_r.as_ptr().add(r_row + i) as *const __m256i);
                let b = _mm256_loadu_si256(src_b.as_ptr().add(b_row + i) as *const __m256i);
                let g_bias = _mm256_sub_epi8(g, bias);
                let r_out = _mm256_add_epi8(r, g_bias);
                let b_out = _mm256_add_epi8(b, g_bias);
                _mm256_storeu_si256(src_r.as_mut_ptr().add(r_row + i) as *mut __m256i, r_out);
                _mm256_storeu_si256(src_b.as_mut_ptr().add(b_row + i) as *mut __m256i, b_out);
                i += 32;
            }
            while i < width {
                let g = src_g[g_row + i];
                let r = src_r[r_row + i];
                let b = src_b[b_row + i];
                src_r[r_row + i] = r.wrapping_add(g).wrapping_sub(0x80);
                src_b[b_row + i] = b.wrapping_add(g).wrapping_sub(0x80);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn restore_rgb_planes10_sse2(
    src_r: &mut [u16],
    src_g: &mut [u16],
    src_b: &mut [u16],
    linesize_r: usize,
    linesize_g: usize,
    linesize_b: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2. Unaligned loads/stores used.
    unsafe {
        let bias = _mm_set1_epi16(0x200);
        let mask10 = _mm_set1_epi16(0x3FFu16 as i16);
        for j in 0..height {
            let r_row = j * linesize_r;
            let g_row = j * linesize_g;
            let b_row = j * linesize_b;
            let mut i = 0usize;
            while i + 8 <= width {
                let g = _mm_loadu_si128(src_g.as_ptr().add(g_row + i) as *const __m128i);
                let r = _mm_loadu_si128(src_r.as_ptr().add(r_row + i) as *const __m128i);
                let b = _mm_loadu_si128(src_b.as_ptr().add(b_row + i) as *const __m128i);
                let g_bias = _mm_sub_epi16(g, bias);
                let r_out = _mm_and_si128(_mm_add_epi16(r, g_bias), mask10);
                let b_out = _mm_and_si128(_mm_add_epi16(b, g_bias), mask10);
                _mm_storeu_si128(src_r.as_mut_ptr().add(r_row + i) as *mut __m128i, r_out);
                _mm_storeu_si128(src_b.as_mut_ptr().add(b_row + i) as *mut __m128i, b_out);
                i += 8;
            }
            while i < width {
                let g = src_g[g_row + i] as i32;
                let r = src_r[r_row + i] as i32;
                let b = src_b[b_row + i] as i32;
                src_r[r_row + i] = ((r + g - 0x200) & 0x3FF) as u16;
                src_b[b_row + i] = ((b + g - 0x200) & 0x3FF) as u16;
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn restore_rgb_planes10_avx2(
    src_r: &mut [u16],
    src_g: &mut [u16],
    src_b: &mut [u16],
    linesize_r: usize,
    linesize_g: usize,
    linesize_b: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. Unaligned loads/stores used.
    unsafe {
        let bias = _mm256_set1_epi16(0x200);
        let mask10 = _mm256_set1_epi16(0x3FFu16 as i16);
        for j in 0..height {
            let r_row = j * linesize_r;
            let g_row = j * linesize_g;
            let b_row = j * linesize_b;
            let mut i = 0usize;
            while i + 16 <= width {
                let g = _mm256_loadu_si256(src_g.as_ptr().add(g_row + i) as *const __m256i);
                let r = _mm256_loadu_si256(src_r.as_ptr().add(r_row + i) as *const __m256i);
                let b = _mm256_loadu_si256(src_b.as_ptr().add(b_row + i) as *const __m256i);
                let g_bias = _mm256_sub_epi16(g, bias);
                let r_out = _mm256_and_si256(_mm256_add_epi16(r, g_bias), mask10);
                let b_out = _mm256_and_si256(_mm256_add_epi16(b, g_bias), mask10);
                _mm256_storeu_si256(src_r.as_mut_ptr().add(r_row + i) as *mut __m256i, r_out);
                _mm256_storeu_si256(src_b.as_mut_ptr().add(b_row + i) as *mut __m256i, b_out);
                i += 16;
            }
            while i < width {
                let g = src_g[g_row + i] as i32;
                let r = src_r[r_row + i] as i32;
                let b = src_b[b_row + i] as i32;
                src_r[r_row + i] = ((r + g - 0x200) & 0x3FF) as u16;
                src_b[b_row + i] = ((b + g - 0x200) & 0x3FF) as u16;
                i += 1;
            }
        }
    }
}
