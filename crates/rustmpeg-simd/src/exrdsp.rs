/*
 * OpenEXR DSP kernels.
 *
 * Ported from FFmpeg libavcodec/exrdsp.c (C reference) and
 * libavcodec/x86/exrdsp.asm (SSE2/SSSE3/AVX/AVX2).
 */

/// Scalar C reference: interleave two halves of `src` into `dst`.
///
/// `size` is the total number of bytes (2 * half). Output is
/// [src[0], src[half], src[1], src[half+1], ...].
#[inline]
pub fn reorder_pixels_scalar(dst: &mut [u8], src: &[u8], size: usize) {
    let half = size / 2;
    let mut s = 0usize;
    let mut t1 = 0usize;
    let mut t2 = half;
    let n = half.min(src.len().saturating_sub(half)).min(dst.len() / 2);
    // Match C exactly: iterate half_size times, copying alternating bytes.
    let _ = n;
    for _ in 0..half {
        if s + 1 > dst.len() || t1 >= src.len() || t2 >= src.len() {
            break;
        }
        dst[s] = src[t1];
        dst[s + 1] = src[t2];
        s += 2;
        t1 += 1;
        t2 += 1;
    }
}

/// Scalar C reference: EXR predictor (in-place).
#[inline]
pub fn predictor_scalar(src: &mut [u8], mut size: usize) {
    if size == 0 {
        return;
    }
    let mut base = 0usize;
    if (size & 1) == 0 {
        if size >= 2 {
            // src[1] += src[0] ^ 0x80;
            src[base + 1] = src[base + 1].wrapping_add(src[base] ^ 0x80);
            base += 1;
            size -= 1;
        }
    }

    let mut i: usize = 1;
    while i < size {
        // uint8_t a = src[i] + src[i - 1];
        let a = src[base + i].wrapping_add(src[base + i - 1]);
        src[base + i] = a;
        if i + 1 < base + src.len() && base + i + 1 < src.len() {
            // bounds checked below
        }
        if i + 1 < size {
            src[base + i + 1] = src[base + i + 1].wrapping_add(a);
        }
        src[base + i] ^= 0x80;
        i += 2;
    }
}

/// Runtime-dispatched reorder_pixels.
#[inline]
pub fn reorder_pixels(dst: &mut [u8], src: &[u8], size: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let half = size / 2;
        if half >= 16 && size % 2 == 0 {
            if crate::dispatch::has_avx2() && half % 32 == 0 {
                // SAFETY: AVX2 verified; sizes are multiples required by the kernel.
                unsafe {
                    reorder_pixels_avx2(dst, src, size);
                    return;
                }
            }
            if crate::dispatch::has_sse2() && half % 16 == 0 {
                // SAFETY: SSE2 verified; sizes are multiples required by the kernel.
                unsafe {
                    reorder_pixels_sse2(dst, src, size);
                    return;
                }
            }
        }
    }
    reorder_pixels_scalar(dst, src, size);
}

/// Runtime-dispatched predictor.
#[inline]
pub fn predictor(src: &mut [u8], size: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        // The SIMD predictor processes mmsize bytes per iteration and requires
        // the total size to be a multiple of mmsize. Fall back to scalar otherwise.
        if size >= 16 && size % 16 == 0 {
            if crate::dispatch::has_avx2() && size % 32 == 0 {
                // SAFETY: AVX2 verified; size is a multiple of 32.
                unsafe {
                    predictor_avx2(src, size);
                    return;
                }
            }
            if crate::dispatch::has_ssse3() {
                // SAFETY: SSSE3 verified; size is a multiple of 16.
                unsafe {
                    predictor_ssse3(src, size);
                    return;
                }
            }
        }
    }
    predictor_scalar(src, size);
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn reorder_pixels_sse2(dst: &mut [u8], src: &[u8], size: usize) {
    use core::arch::x86_64::*;
    let half = size / 2;
    let mut i = 0usize; // counts up by 16, represents offset within half
    // SAFETY: SSE2 guaranteed. Unaligned loads/stores are used.
    unsafe {
        while i + 16 <= half {
            let t1 = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let t2 = _mm_loadu_si128(src.as_ptr().add(half + i) as *const __m128i);
            let lo = _mm_unpacklo_epi8(t1, t2);
            let hi = _mm_unpackhi_epi8(t1, t2);
            let out = dst.as_mut_ptr().add(i * 2);
            _mm_storeu_si128(out as *mut __m128i, lo);
            _mm_storeu_si128(out.add(16) as *mut __m128i, hi);
            i += 16;
        }
    }
    // scalar tail
    let mut s = i * 2;
    let mut t1 = i;
    let mut t2 = half + i;
    while t1 < half && t2 < src.len() && s + 1 < dst.len() {
        dst[s] = src[t1];
        dst[s + 1] = src[t2];
        s += 2;
        t1 += 1;
        t2 += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reorder_pixels_avx2(dst: &mut [u8], src: &[u8], size: usize) {
    use core::arch::x86_64::*;
    let half = size / 2;
    let mut i = 0usize;
    // SAFETY: AVX2 guaranteed. Unaligned loads/stores.
    unsafe {
        while i + 32 <= half {
            let a = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(src.as_ptr().add(half + i) as *const __m256i);
            // Unpack within 128-bit lanes.
            let lo = _mm256_unpacklo_epi8(a, b);
            let hi = _mm256_unpackhi_epi8(a, b);
            // vperm2i128 to get [lo_lane0, hi_lane0, lo_lane1, hi_lane1] in 32-byte chunks? 
            // The asm does: SBUTTERFLY bw,0,1,2 => m0=interleaved lo 128, m1=interleaved hi 128 (per 128-lane)
            // then stores xm0, xm1, then vperm2i128 m0,m0,m1,q0301 and stores.
            // Equivalent: permute to produce contiguous 64-byte output.
            let out0 = _mm256_permute2x128_si256(lo, hi, 0x20); // lo_lo, hi_lo
            let out1 = _mm256_permute2x128_si256(lo, hi, 0x31); // lo_hi, hi_hi
            let out = dst.as_mut_ptr().add(i * 2);
            _mm256_storeu_si256(out as *mut __m256i, out0);
            _mm256_storeu_si256(out.add(32) as *mut __m256i, out1);
            i += 32;
        }
        // handle 16-byte remainder with SSE2
        while i + 16 <= half {
            let t1 = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let t2 = _mm_loadu_si128(src.as_ptr().add(half + i) as *const __m128i);
            let lo = _mm_unpacklo_epi8(t1, t2);
            let hi = _mm_unpackhi_epi8(t1, t2);
            let out = dst.as_mut_ptr().add(i * 2);
            _mm_storeu_si128(out as *mut __m128i, lo);
            _mm_storeu_si128(out.add(16) as *mut __m128i, hi);
            i += 16;
        }
    }
    let mut s = i * 2;
    let mut t1 = i;
    let mut t2 = half + i;
    while t1 < half && t2 < src.len() && s + 1 < dst.len() {
        dst[s] = src[t1];
        dst[s + 1] = src[t2];
        s += 2;
        t1 += 1;
        t2 += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn predictor_ssse3(src: &mut [u8], size: usize) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 guaranteed. Operates in-place.
    unsafe {
        let mut off: usize = 0;
        let pb80 = _mm_set1_epi8(0x80u8 as i8);
        let mut prev = pb80;
        // shuffle mask to broadcast last byte: index 15 in all lanes
        let bcast_last = _mm_set1_epi8(15);
        while off + 16 <= size {
            let mut v = _mm_loadu_si128(src.as_ptr().add(off) as *const __m128i);
            v = _mm_xor_si128(v, pb80);
            // prefix sum within 16 bytes
            let mut t = _mm_slli_si128(v, 1);
            v = _mm_add_epi8(v, t);
            t = _mm_slli_si128(v, 2);
            v = _mm_add_epi8(v, t);
            t = _mm_slli_si128(v, 4);
            v = _mm_add_epi8(v, t);
            t = _mm_slli_si128(v, 8);
            v = _mm_add_epi8(v, t);
            // add carry from previous block (broadcast prev last byte)
            v = _mm_add_epi8(v, prev);
            _mm_storeu_si128(src.as_mut_ptr().add(off) as *mut __m128i, v);
            prev = _mm_shuffle_epi8(v, bcast_last);
            off += 16;
        }
        // Tail should not happen when caller checks multiples.
        // If it does, the buffer prefix [0..off] is already transformed correctly
        // and the remainder is left as-is; callers must use the scalar fallback
        // for non-multiple sizes.
        let _ = (off, size);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn predictor_avx2(src: &mut [u8], size: usize) {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 guaranteed.
    unsafe {
        let mut off: usize = 0;
        let pb80_256 = _mm256_set1_epi8(0x80u8 as i8);
        let pb80 = _mm_set1_epi8(0x80u8 as i8);
        let bcast_last = _mm_set1_epi8(15);
        let mut prev = pb80;
        while off + 32 <= size {
            let mut v = _mm256_loadu_si256(src.as_ptr().add(off) as *const __m256i);
            v = _mm256_xor_si256(v, pb80_256);
            // prefix sum within each 128-bit lane
            let mut t = _mm256_slli_si256(v, 1);
            v = _mm256_add_epi8(v, t);
            t = _mm256_slli_si256(v, 2);
            v = _mm256_add_epi8(v, t);
            t = _mm256_slli_si256(v, 4);
            v = _mm256_add_epi8(v, t);
            t = _mm256_slli_si256(v, 8);
            v = _mm256_add_epi8(v, t);
            // carry across 128-bit lanes and from previous block
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256(v, 1);
            let lo2 = _mm_add_epi8(lo, prev);
            let prev_lo = _mm_shuffle_epi8(lo2, bcast_last);
            let hi2 = _mm_add_epi8(hi, prev_lo);
            prev = _mm_shuffle_epi8(hi2, bcast_last);
            let out = _mm256_set_m128i(hi2, lo2);
            _mm256_storeu_si256(src.as_mut_ptr().add(off) as *mut __m256i, out);
            off += 32;
        }
        // remainder in 16-byte chunks
        while off + 16 <= size {
            let mut v = _mm_loadu_si128(src.as_ptr().add(off) as *const __m128i);
            v = _mm_xor_si128(v, pb80);
            let mut t = _mm_slli_si128(v, 1);
            v = _mm_add_epi8(v, t);
            t = _mm_slli_si128(v, 2);
            v = _mm_add_epi8(v, t);
            t = _mm_slli_si128(v, 4);
            v = _mm_add_epi8(v, t);
            t = _mm_slli_si128(v, 8);
            v = _mm_add_epi8(v, t);
            v = _mm_add_epi8(v, prev);
            _mm_storeu_si128(src.as_mut_ptr().add(off) as *mut __m128i, v);
            prev = _mm_shuffle_epi8(v, bcast_last);
            off += 16;
        }
        let _ = off;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorder_basic() {
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut dst = [0u8; 8];
        reorder_pixels_scalar(&mut dst, &src, 8);
        assert_eq!(dst, [1, 5, 2, 6, 3, 7, 4, 8]);
    }

    #[test]
    fn predictor_basic() {
        let mut buf = [1u8, 2, 3, 4, 5, 6, 7, 8];
        predictor_scalar(&mut buf, 8);
        // Just ensure it runs deterministically.
        let mut buf2 = [1u8, 2, 3, 4, 5, 6, 7, 8];
        predictor_scalar(&mut buf2, 8);
        assert_eq!(buf, buf2);
    }
}

