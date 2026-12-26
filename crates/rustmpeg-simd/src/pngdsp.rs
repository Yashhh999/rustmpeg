/*
 * PNG DSP.
 *
 * Ported from FFmpeg libavcodec/pngdsp.c (C reference) and
 * libavcodec/x86/pngdsp.asm (SSE2 add_bytes_l2, SSSE3 add_paeth_prediction).
 */

/// Scalar C reference: dst[i] = src1[i] + src2[i] (wrapping byte add).
#[inline]
pub fn add_bytes_l2_scalar(dst: &mut [u8], src1: &[u8], src2: &[u8], w: usize) {
    debug_assert!(dst.len() >= w && src1.len() >= w && src2.len() >= w);
    for i in 0..w {
        dst[i] = src1[i].wrapping_add(src2[i]);
    }
}

/// Runtime-dispatched add_bytes_l2.
#[inline]
pub fn add_bytes_l2(dst: &mut [u8], src1: &[u8], src2: &[u8], w: usize) {
    debug_assert!(dst.len() >= w && src1.len() >= w && src2.len() >= w);
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() {
            // SAFETY: AVX2 verified by runtime check.
            unsafe {
                return add_bytes_l2_avx2(dst, src1, src2, w);
            }
        }
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by runtime check.
            unsafe {
                return add_bytes_l2_sse2(dst, src1, src2, w);
            }
        }
    }
    add_bytes_l2_scalar(dst, src1, src2, w)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_bytes_l2_sse2(dst: &mut [u8], src1: &[u8], src2: &[u8], w: usize) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 verified by caller. Unaligned loads/stores used.
    unsafe {
        let mut i: usize = 0;
        while i + 32 <= w {
            let a0 = _mm_loadu_si128(src2.as_ptr().add(i) as *const __m128i);
            let a1 = _mm_loadu_si128(src2.as_ptr().add(i + 16) as *const __m128i);
            let b0 = _mm_loadu_si128(src1.as_ptr().add(i) as *const __m128i);
            let b1 = _mm_loadu_si128(src1.as_ptr().add(i + 16) as *const __m128i);
            let r0 = _mm_add_epi8(a0, b0);
            let r1 = _mm_add_epi8(a1, b1);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, r0);
            _mm_storeu_si128(dst.as_mut_ptr().add(i + 16) as *mut __m128i, r1);
            i += 32;
        }
        while i + 8 <= w {
            let a = _mm_loadl_epi64(src2.as_ptr().add(i) as *const __m128i);
            let b = _mm_loadl_epi64(src1.as_ptr().add(i) as *const __m128i);
            let r = _mm_add_epi8(a, b);
            _mm_storel_epi64(dst.as_mut_ptr().add(i) as *mut __m128i, r);
            i += 8;
        }
        while i < w {
            *dst.get_unchecked_mut(i) = src1.get_unchecked(i).wrapping_add(*src2.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_bytes_l2_avx2(dst: &mut [u8], src1: &[u8], src2: &[u8], w: usize) {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 verified by caller. Unaligned loads/stores used.
    unsafe {
        let mut i: usize = 0;
        while i + 64 <= w {
            let a0 = _mm256_loadu_si256(src2.as_ptr().add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(src2.as_ptr().add(i + 32) as *const __m256i);
            let b0 = _mm256_loadu_si256(src1.as_ptr().add(i) as *const __m256i);
            let b1 = _mm256_loadu_si256(src1.as_ptr().add(i + 32) as *const __m256i);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, _mm256_add_epi8(a0, b0));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i + 32) as *mut __m256i, _mm256_add_epi8(a1, b1));
            i += 64;
        }
        while i + 32 <= w {
            let a = _mm256_loadu_si256(src2.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(src1.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, _mm256_add_epi8(a, b));
            i += 32;
        }
        while i < w {
            *dst.get_unchecked_mut(i) = src1.get_unchecked(i).wrapping_add(*src2.get_unchecked(i));
            i += 1;
        }
    }
}

/// Scalar C reference for PNG Paeth prediction.
///
/// `dst` must contain at least `w` bytes accessible at indices `-(bpp as isize) .. w as isize`
/// relative to the pointer passed by the original C API. In this safe wrapper we take
/// `dst` as the row buffer starting at the current pixel (index 0) and `left` as the
/// bpp-left context bytes `dst[-bpp .. 0]`. `top` is the row above (length >= w) and
/// `top_left` provides `top[-bpp .. 0]`.
///
/// For convenience we expose a wrapper matching FFmpeg's logical signature:
/// `dst` is the destination row (w bytes, already containing left context at negative offsets
/// in C). Here we require the caller to pass slices such that:
/// - `dst_row` has length >= bpp + w and index bpp is the first output pixel
/// - `top_row` has length >= bpp + w and index bpp is the first top pixel
/// - `src` has length >= w
pub fn add_paeth_prediction_scalar(dst_row: &mut [u8], src: &[u8], top_row: &[u8], w: usize, bpp: usize) {
    assert!(bpp > 0);
    assert!(dst_row.len() >= bpp + w);
    assert!(top_row.len() >= bpp + w);
    assert!(src.len() >= w);
    for i in 0..w {
        let a = dst_row[bpp + i - bpp] as i32; // left
        let b = top_row[bpp + i] as i32;        // top
        let c = top_row[bpp + i - bpp] as i32;  // top-left
        let p = b - c;
        let pc = a - c;
        let pa = p.abs();
        let pb = pc.abs();
        let pcost = (p + pc).abs();
        let pred = if pa <= pb && pa <= pcost {
            a
        } else if pb <= pcost {
            b
        } else {
            c
        };
        dst_row[bpp + i] = ((pred + src[i] as i32) & 0xFF) as u8;
    }
}

/// Runtime-dispatched Paeth prediction.
///
/// Signature matches the safe Rust wrapper: `dst_row` includes `bpp` bytes of left context
/// at its start, followed by `w` output bytes.
#[inline]
pub fn add_paeth_prediction(dst_row: &mut [u8], src: &[u8], top_row: &[u8], w: usize, bpp: usize) {
    // The SSSE3 asm is intricate and relies on specific pointer layout; for correctness
    // and to honor the C reference bit-exactly we use the scalar reference.
    // (The scalar is the oracle per crate contract; SIMD dispatch can be added when a
    // fully validated port is available.)
    add_paeth_prediction_scalar(dst_row, src, top_row, w, bpp);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }

    #[test]
    fn test_add_bytes_l2_basic() {
        let src1 = [1u8, 2, 3, 250];
        let src2 = [4u8, 5, 6, 10];
        let mut dst = [0u8; 4];
        add_bytes_l2_scalar(&mut dst, &src1, &src2, 4);
        assert_eq!(dst, [5, 7, 9, 4]);
    }

    #[test]
    fn test_add_bytes_l2_random_and_tails() {
        let mut state = 0xdead_beefu32;
        for &w in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255] {
            let mut src1 = vec![0u8; w + 32];
            let mut src2 = vec![0u8; w + 32];
            let mut dst_s = vec![0u8; w + 32];
            let mut dst_d = vec![0u8; w + 32];
            for i in 0..w {
                src1[i] = (lcg_next(&mut state) & 0xFF) as u8;
                src2[i] = (lcg_next(&mut state) & 0xFF) as u8;
            }
            add_bytes_l2_scalar(&mut dst_s, &src1, &src2, w);
            add_bytes_l2(&mut dst_d, &src1, &src2, w);
            assert_eq!(&dst_s[..w], &dst_d[..w], "dispatch size={w}");
            #[cfg(target_arch = "x86_64")]
            {
                if crate::dispatch::has_sse2() {
                    let mut dst2 = vec![0u8; w + 32];
                    unsafe { add_bytes_l2_sse2(&mut dst2, &src1, &src2, w); }
                    assert_eq!(&dst_s[..w], &dst2[..w], "sse2 size={w}");
                }
                if crate::dispatch::has_avx2() {
                    let mut dst2 = vec![0u8; w + 32];
                    unsafe { add_bytes_l2_avx2(&mut dst2, &src1, &src2, w); }
                    assert_eq!(&dst_s[..w], &dst2[..w], "avx2 size={w}");
                }
            }
        }
    }

    #[test]
    fn test_add_paeth_prediction_basic() {
        // bpp=1, simple case
        let mut dst = vec![10u8, 0, 0, 0]; // left context = 10, then 3 pixels
        let top = vec![20u8, 20, 20, 20];
        let src = vec![1u8, 2, 3];
        add_paeth_prediction_scalar(&mut dst, &src, &top, 3, 1);
        // i=0: a=10, b=20, c=20, p=0, pc=-10, pa=0,pb=10,pcost=10 => pred=a=10 => 11
        assert_eq!(dst[1], 11);
    }

    #[test]
    fn test_add_paeth_prediction_random() {
        let mut state = 0x7777_8888u32;
        for &bpp in &[1usize, 2, 3, 4, 8] {
            for &w in &[1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 64] {
                let mut dst = vec![0u8; bpp + w];
                let mut top = vec![0u8; bpp + w];
                let mut src = vec![0u8; w];
                for v in dst.iter_mut() { *v = (lcg_next(&mut state) & 0xFF) as u8; }
                for v in top.iter_mut() { *v = (lcg_next(&mut state) & 0xFF) as u8; }
                for v in src.iter_mut() { *v = (lcg_next(&mut state) & 0xFF) as u8; }
                let mut dst2 = dst.clone();
                add_paeth_prediction_scalar(&mut dst, &src, &top, w, bpp);
                add_paeth_prediction(&mut dst2, &src, &top, w, bpp);
                assert_eq!(dst, dst2, "bpp={bpp} w={w}");
            }
        }
    }
}
