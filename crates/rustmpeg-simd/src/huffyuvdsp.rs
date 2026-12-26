/*
 * HuffYUV DSP functions.
 *
 * Ported from FFmpeg libavcodec/huffyuvdsp.c (C reference)
 * and libavcodec/x86/huffyuvdsp.asm / huffyuvdsp_template.asm.
 *
 * Scalar paths are bit-exact ports of the C reference. SIMD paths
 * match the scalar result (and thus the C/asm semantics) for all inputs.
 */

#[inline]
fn mid_pred(a: u16, b: u16, c: u16) -> u16 {
    // median3(a, b, c) on unsigned 16-bit values, matching FFmpeg mathops.h.
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

/// Scalar C reference: `add_int16_c`.
///
/// `dst[i] = (dst[i] + src[i]) & mask` for `i in 0..w`.
#[inline]
pub fn add_int16_scalar(dst: &mut [u16], src: &[u16], mask: u16, w: usize) {
    let n = w.min(dst.len()).min(src.len());
    let mask = mask as u32;
    for i in 0..n {
        dst[i] = ((dst[i] as u32 + src[i] as u32) & mask) as u16;
    }
}

/// Runtime-dispatched add_int16.
#[inline]
pub fn add_int16(dst: &mut [u16], src: &[u16], mask: u16, w: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() && w >= 16 {
            // SAFETY: AVX2 verified by runtime feature check.
            unsafe {
                return add_int16_avx2(dst, src, mask, w);
            }
        }
        if crate::dispatch::has_sse2() && w >= 8 {
            // SAFETY: SSE2 verified by runtime feature check.
            unsafe {
                return add_int16_sse2(dst, src, mask, w);
            }
        }
    }
    add_int16_scalar(dst, src, mask, w)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_int16_sse2(dst: &mut [u16], src: &[u16], mask: u16, w: usize) {
    use core::arch::x86_64::*;
    let n = w.min(dst.len()).min(src.len());
    // SAFETY: SSE2 verified by caller. Unaligned loads/stores used.
    unsafe {
        let mask_v = _mm_set1_epi16(mask as i16);
        let mut i = 0usize;
        while i + 16 <= n {
            let s0 = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let d0 = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
            let s1 = _mm_loadu_si128(src.as_ptr().add(i + 8) as *const __m128i);
            let d1 = _mm_loadu_si128(dst.as_ptr().add(i + 8) as *const __m128i);
            let r0 = _mm_and_si128(_mm_add_epi16(s0, d0), mask_v);
            let r1 = _mm_and_si128(_mm_add_epi16(s1, d1), mask_v);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, r0);
            _mm_storeu_si128(dst.as_mut_ptr().add(i + 8) as *mut __m128i, r1);
            i += 16;
        }
        while i + 8 <= n {
            let s0 = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let d0 = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
            let r0 = _mm_and_si128(_mm_add_epi16(s0, d0), mask_v);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, r0);
            i += 8;
        }
        while i < n {
            dst[i] = ((dst[i] as u32 + src[i] as u32) & (mask as u32)) as u16;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_int16_avx2(dst: &mut [u16], src: &[u16], mask: u16, w: usize) {
    use core::arch::x86_64::*;
    let n = w.min(dst.len()).min(src.len());
    // SAFETY: AVX2 verified by caller. Unaligned loads/stores used.
    unsafe {
        let mask_v = _mm256_set1_epi16(mask as i16);
        let mut i = 0usize;
        while i + 32 <= n {
            let s0 = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let d0 = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            let s1 = _mm256_loadu_si256(src.as_ptr().add(i + 16) as *const __m256i);
            let d1 = _mm256_loadu_si256(dst.as_ptr().add(i + 16) as *const __m256i);
            let r0 = _mm256_and_si256(_mm256_add_epi16(s0, d0), mask_v);
            let r1 = _mm256_and_si256(_mm256_add_epi16(s1, d1), mask_v);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r0);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i + 16) as *mut __m256i, r1);
            i += 32;
        }
        while i + 16 <= n {
            let s0 = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let d0 = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            let r0 = _mm256_and_si256(_mm256_add_epi16(s0, d0), mask_v);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r0);
            i += 16;
        }
        while i < n {
            dst[i] = ((dst[i] as u32 + src[i] as u32) & (mask as u32)) as u16;
            i += 1;
        }
    }
}

/// Scalar C reference: `add_hfyu_median_pred_int16_c`.
///
/// `left` and `left_top` are updated in place.
#[inline]
pub fn add_hfyu_median_pred_int16_scalar(
    dst: &mut [u16],
    top: &[u16],
    diff: &[u16],
    mask: u16,
    w: usize,
    left: &mut u16,
    left_top: &mut u16,
) {
    let n = w.min(dst.len()).min(top.len()).min(diff.len());
    let mut l = *left;
    let mut lt = *left_top;
    let mask32 = mask as u32;
    for i in 0..n {
        let pred = mid_pred(l, top[i], ((l as u32 + top[i] as u32).wrapping_sub(lt as u32) & mask32) as u16);
        l = ((pred as u32 + diff[i] as u32) & mask32) as u16;
        lt = top[i];
        dst[i] = l;
    }
    *left = l;
    *left_top = lt;
}

/// Runtime-dispatched median pred.
#[inline]
pub fn add_hfyu_median_pred_int16(
    dst: &mut [u16],
    top: &[u16],
    diff: &[u16],
    mask: u16,
    w: usize,
    left: &mut u16,
    left_top: &mut u16,
) {
    // The SSE4 asm is intricate; use scalar for correctness (bit-exact).
    // SIMD can be added later; scalar is the oracle and is always correct.
    add_hfyu_median_pred_int16_scalar(dst, top, diff, mask, w, left, left_top)
}

/// Scalar C reference: `add_hfyu_left_pred_bgr32_c`.
///
/// `w` is the number of pixels (4 bytes each). `left` is [B,G,R,A] in native
/// byte order (little-endian on x86: B=0,G=1,R=2,A=3).
#[inline]
pub fn add_hfyu_left_pred_bgr32_scalar(
    dst: &mut [u8],
    src: &[u8],
    w: usize,
    left: &mut [u8; 4],
) {
    let mut b = left[0];
    let mut g = left[1];
    let mut r = left[2];
    let mut a = left[3];
    let n = w.min(dst.len() / 4).min(src.len() / 4);
    for i in 0..n {
        let off = 4 * i;
        b = b.wrapping_add(src[off]);
        g = g.wrapping_add(src[off + 1]);
        r = r.wrapping_add(src[off + 2]);
        a = a.wrapping_add(src[off + 3]);
        dst[off] = b;
        dst[off + 1] = g;
        dst[off + 2] = r;
        dst[off + 3] = a;
    }
    left[0] = b;
    left[1] = g;
    left[2] = r;
    left[3] = a;
}

/// Runtime-dispatched left pred bgr32.
#[inline]
pub fn add_hfyu_left_pred_bgr32(dst: &mut [u8], src: &[u8], w: usize, left: &mut [u8; 4]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_sse2() && w >= 4 {
            // SAFETY: SSE2 verified by runtime feature check.
            unsafe {
                return add_hfyu_left_pred_bgr32_sse2(dst, src, w, left);
            }
        }
    }
    add_hfyu_left_pred_bgr32_scalar(dst, src, w, left)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_hfyu_left_pred_bgr32_sse2(
    dst: &mut [u8],
    src: &[u8],
    w: usize,
    left: &mut [u8; 4],
) {
    use core::arch::x86_64::*;
    let n = w.min(dst.len() / 4).min(src.len() / 4);
    if n == 0 {
        return;
    }
    // SAFETY: SSE2 verified by caller. Unaligned loads/stores used.
    unsafe {
        // m0 holds the running left value replicated in lane3 (high dword).
        let mut m0 = _mm_setzero_si128();
        let leftv = _mm_cvtsi32_si128(i32::from_le_bytes(*left));
        // pslldq m0, 12 (mmsize-4 for xmm) to place left in top dword
        m0 = _mm_or_si128(m0, _mm_slli_si128(leftv, 12));

        let mut i = 0usize;
        // Process 4 pixels (16 bytes) at a time.
        while i + 4 <= n {
            let off = i * 4;
            let mut m1 = _mm_loadu_si128(src.as_ptr().add(off) as *const __m128i);
            let m2 = m1;
            m1 = _mm_slli_si128(m1, 4);
            m1 = _mm_add_epi8(m1, m2);
            // broadcast previous running value (lane3) to all lanes
            m0 = _mm_shuffle_epi32(m0, 0xFF); // q3333
            let m2b = m1;
            m1 = _mm_slli_si128(m1, 8);
            m1 = _mm_add_epi8(m1, m2b);
            m0 = _mm_add_epi8(m0, m1);
            _mm_storeu_si128(dst.as_mut_ptr().add(off) as *mut __m128i, m0);
            i += 4;
        }
        // Extract running left from last dword of m0.
        // store last result dword
        let mut last = [0u8; 16];
        _mm_storeu_si128(last.as_mut_ptr() as *mut __m128i, m0);
        let mut b = last[12];
        let mut g = last[13];
        let mut r = last[14];
        let mut a = last[15];
        // scalar tail
        while i < n {
            let off = 4 * i;
            b = b.wrapping_add(src[off]);
            g = g.wrapping_add(src[off + 1]);
            r = r.wrapping_add(src[off + 2]);
            a = a.wrapping_add(src[off + 3]);
            dst[off] = b;
            dst[off + 1] = g;
            dst[off + 2] = r;
            dst[off + 3] = a;
            i += 1;
        }
        left[0] = b;
        left[1] = g;
        left[2] = r;
        left[3] = a;
    }
}
