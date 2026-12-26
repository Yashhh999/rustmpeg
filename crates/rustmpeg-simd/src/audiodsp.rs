/*
 * Audio DSP kernels.
 *
 * Ported from FFmpeg libavcodec/audiodsp.c (C reference) and
 * libavcodec/x86/audiodsp.asm (SSE/SSE2/SSE4/AVX2).
 */

/// Scalar C reference: scalar product of two int16 vectors.
#[inline]
pub fn scalarproduct_int16_scalar(v1: &[i16], v2: &[i16], order: usize) -> i32 {
    let mut res: u32 = 0;
    let n = order.min(v1.len()).min(v2.len());
    for i in 0..n {
        let p = (v1[i] as i32).wrapping_mul(v2[i] as i32) as u32;
        res = res.wrapping_add(p);
    }
    res as i32
}

/// Scalar C reference: clip int32 vector to [min, max].
#[inline]
pub fn vector_clip_int32_scalar(dst: &mut [i32], src: &[i32], min: i32, max: i32, len: usize) {
    let mut i = 0usize;
    // C does do { 8 clips; len -= 8; } while (len > 0);
    if len == 0 {
        return;
    }
    loop {
        for _ in 0..8 {
            if i < dst.len() && i < src.len() {
                dst[i] = src[i].clamp(min, max);
            }
            i += 1;
        }
        if i >= len {
            break;
        }
    }
}

/// Scalar C reference: clip float vector to [min, max].
#[inline]
pub fn vector_clipf_scalar(dst: &mut [f32], src: &[f32], len: usize, min: f32, max: f32) {
    let mut i = 0usize;
    while i < len {
        let mut tmp = [0.0f32; 8];
        for j in 0..8 {
            let idx = i + j;
            let v = if idx < src.len() { src[idx] } else { 0.0 };
            tmp[j] = v.max(min).min(max); // av_clipf semantics: NaN? FFmpeg av_clipf uses comparisons
        }
        for j in 0..8 {
            let idx = i + j;
            if idx < dst.len() {
                dst[idx] = tmp[j];
            }
        }
        i += 8;
    }
}

/// Runtime-dispatched scalarproduct_int16.
#[inline]
pub fn scalarproduct_int16(v1: &[i16], v2: &[i16], order: usize) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if order >= 16 && order % 16 == 0 && v1.len() >= order && v2.len() >= order {
            if crate::dispatch::has_avx2() {
                // SAFETY: AVX2 verified; order is multiple of 16 and buffers are large enough.
                unsafe {
                    return scalarproduct_int16_avx2(v1.as_ptr(), v2.as_ptr(), order);
                }
            }
            if crate::dispatch::has_sse2() {
                // SAFETY: SSE2 verified.
                unsafe {
                    return scalarproduct_int16_sse2(v1.as_ptr(), v2.as_ptr(), order);
                }
            }
        }
    }
    scalarproduct_int16_scalar(v1, v2, order)
}

/// Runtime-dispatched vector_clip_int32.
#[inline]
pub fn vector_clip_int32(dst: &mut [i32], src: &[i32], min: i32, max: i32, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 8 && len % 8 == 0 && dst.len() >= len && src.len() >= len {
            if crate::dispatch::has_sse41() {
                // SAFETY: SSE4.1 verified; len multiple of 8.
                unsafe {
                    vector_clip_int32_sse4(dst.as_mut_ptr(), src.as_ptr(), min, max, len);
                    return;
                }
            }
            if crate::dispatch::has_sse2() {
                // SAFETY: SSE2 verified.
                unsafe {
                    vector_clip_int32_sse2(dst.as_mut_ptr(), src.as_ptr(), min, max, len);
                    return;
                }
            }
        }
    }
    vector_clip_int32_scalar(dst, src, min, max, len);
}

/// Runtime-dispatched vector_clipf.
#[inline]
pub fn vector_clipf(dst: &mut [f32], src: &[f32], len: usize, min: f32, max: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 8 && len % 8 == 0 && dst.len() >= len && src.len() >= len {
            if crate::dispatch::has_sse2() {
                // SAFETY: SSE verified.
                unsafe {
                    vector_clipf_sse(dst.as_mut_ptr(), src.as_ptr(), len, min, max);
                    return;
                }
            }
        }
    }
    vector_clipf_scalar(dst, src, len, min, max);
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn scalarproduct_int16_sse2(v1: *const i16, v2: *const i16, order: usize) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 guaranteed. order is multiple of 16.
    unsafe {
        let mut acc = _mm_setzero_si128();
        let mut i = 0usize;
        while i + 16 <= order {
            let a0 = _mm_loadu_si128(v1.add(i) as *const __m128i);
            let a1 = _mm_loadu_si128(v1.add(i + 8) as *const __m128i);
            let b0 = _mm_loadu_si128(v2.add(i) as *const __m128i);
            let b1 = _mm_loadu_si128(v2.add(i + 8) as *const __m128i);
            let p0 = _mm_madd_epi16(a0, b0);
            let p1 = _mm_madd_epi16(a1, b1);
            acc = _mm_add_epi32(acc, _mm_add_epi32(p0, p1));
            i += 16;
        }
        // horizontal sum
        let t = _mm_add_epi32(acc, _mm_srli_si128(acc, 8));
        let t = _mm_add_epi32(t, _mm_srli_si128(t, 4));
        let res = _mm_cvtsi128_si32(t);
        // handle tail (if any) - should not happen given guard
        let mut tail = 0i32;
        while i < order {
            tail = tail.wrapping_add((*v1.add(i) as i32).wrapping_mul(*v2.add(i) as i32));
            i += 1;
        }
        res.wrapping_add(tail)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scalarproduct_int16_avx2(v1: *const i16, v2: *const i16, order: usize) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 guaranteed.
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 16 <= order {
            let a = _mm256_loadu_si256(v1.add(i) as *const __m256i);
            let b = _mm256_loadu_si256(v2.add(i) as *const __m256i);
            let p = _mm256_madd_epi16(a, b);
            acc = _mm256_add_epi32(acc, p);
            i += 16;
        }
        // horizontal sum
        let hi = _mm256_extracti128_si256(acc, 1);
        let lo = _mm256_castsi256_si128(acc);
        let sum = _mm_add_epi32(lo, hi);
        let t = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
        let t = _mm_add_epi32(t, _mm_srli_si128(t, 4));
        let mut res = _mm_cvtsi128_si32(t);
        while i < order {
            res = res.wrapping_add((*v1.add(i) as i32).wrapping_mul(*v2.add(i) as i32));
            i += 1;
        }
        res
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vector_clip_int32_sse2(dst: *mut i32, src: *const i32, min: i32, max: i32, len: usize) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 guaranteed. len is multiple of 8.
    unsafe {
        let vmin = _mm_set1_epi32(min);
        let vmax = _mm_set1_epi32(max);
        let mut i = 0usize;
        while i + 8 <= len {
            let mut v0 = _mm_loadu_si128(src.add(i) as *const __m128i);
            let mut v1 = _mm_loadu_si128(src.add(i + 4) as *const __m128i);
            // SSE2 has no pmaxsd/pminsd (SSE4.1). Emulate: max(x,min) then min(x,max)
            // pmaxsd emulation: mask = cmpgt(v, vmin); v = (v & mask) | (vmin & ~mask)
            let gt0 = _mm_cmpgt_epi32(v0, vmin);
            v0 = _mm_or_si128(_mm_and_si128(gt0, v0), _mm_andnot_si128(gt0, vmin));
            let gt1 = _mm_cmpgt_epi32(v1, vmin);
            v1 = _mm_or_si128(_mm_and_si128(gt1, v1), _mm_andnot_si128(gt1, vmin));
            let lt0 = _mm_cmpgt_epi32(vmax, v0);
            v0 = _mm_or_si128(_mm_and_si128(lt0, v0), _mm_andnot_si128(lt0, vmax));
            let lt1 = _mm_cmpgt_epi32(vmax, v1);
            v1 = _mm_or_si128(_mm_and_si128(lt1, v1), _mm_andnot_si128(lt1, vmax));
            _mm_storeu_si128(dst.add(i) as *mut __m128i, v0);
            _mm_storeu_si128(dst.add(i + 4) as *mut __m128i, v1);
            i += 8;
        }
        while i < len {
            *dst.add(i) = (*src.add(i)).clamp(min, max);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn vector_clip_int32_sse4(dst: *mut i32, src: *const i32, min: i32, max: i32, len: usize) {
    use core::arch::x86_64::*;
    // SAFETY: SSE4.1 guaranteed.
    unsafe {
        let vmin = _mm_set1_epi32(min);
        let vmax = _mm_set1_epi32(max);
        let mut i = 0usize;
        while i + 8 <= len {
            let mut v0 = _mm_loadu_si128(src.add(i) as *const __m128i);
            let mut v1 = _mm_loadu_si128(src.add(i + 4) as *const __m128i);
            v0 = _mm_max_epi32(v0, vmin);
            v1 = _mm_max_epi32(v1, vmin);
            v0 = _mm_min_epi32(v0, vmax);
            v1 = _mm_min_epi32(v1, vmax);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, v0);
            _mm_storeu_si128(dst.add(i + 4) as *mut __m128i, v1);
            i += 8;
        }
        while i < len {
            *dst.add(i) = (*src.add(i)).clamp(min, max);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
unsafe fn vector_clipf_sse(dst: *mut f32, src: *const f32, len: usize, min: f32, max: f32) {
    use core::arch::x86_64::*;
    // SAFETY: SSE guaranteed.
    unsafe {
        let vmin = _mm_set1_ps(min);
        let vmax = _mm_set1_ps(max);
        let mut i = 0usize;
        while i + 8 <= len {
            let mut v0 = _mm_loadu_ps(src.add(i));
            let mut v1 = _mm_loadu_ps(src.add(i + 4));
            v0 = _mm_max_ps(v0, vmin);
            v1 = _mm_max_ps(v1, vmin);
            v0 = _mm_min_ps(v0, vmax);
            v1 = _mm_min_ps(v1, vmax);
            _mm_storeu_ps(dst.add(i), v0);
            _mm_storeu_ps(dst.add(i + 4), v1);
            i += 8;
        }
        while i < len {
            let v = *src.add(i);
            *dst.add(i) = v.max(min).min(max);
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalarproduct_basic() {
        let a = [1i16, 2, 3, 4];
        let b = [5i16, 6, 7, 8];
        assert_eq!(scalarproduct_int16_scalar(&a, &b, 4), 70);
    }

    #[test]
    fn clip_int32_basic() {
        let src = [1, -5, 10, 3, 9, -2, 7, 0];
        let mut dst = [0i32; 8];
        vector_clip_int32_scalar(&mut dst, &src, 0, 8, 8);
        assert_eq!(dst, [1, 0, 8, 3, 8, 0, 7, 0]);
    }

    #[test]
    fn clipf_basic() {
        let src = [1.0f32, -5.0, 10.0, 3.0, 9.0, -2.0, 7.0, 0.0];
        let mut dst = [0.0f32; 8];
        vector_clipf_scalar(&mut dst, &src, 8, 0.0, 8.0);
        assert_eq!(dst, [1.0, 0.0, 8.0, 3.0, 8.0, 0.0, 7.0, 0.0]);
    }
}


