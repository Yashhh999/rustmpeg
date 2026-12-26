/*
 * ALAC DSP kernels.
 *
 * Ported from FFmpeg libavcodec/alacdsp.c (C reference) and
 * libavcodec/x86/alacdsp.asm (SSE2/SSE4, James Almer).
 *
 * The C reference is bit-identical; SIMD paths use unaligned loads and
 * are dispatched only when the CPU supports them and lengths are suitable.
 */

/// Scalar C reference: stereo decorrelation.
///
/// `buf0`/`buf1` are the two channel buffers (length >= `nb_samples`).
#[inline]
pub fn decorrelate_stereo_scalar(
    buf0: &mut [i32],
    buf1: &mut [i32],
    nb_samples: usize,
    decorr_shift: i32,
    decorr_left_weight: i32,
) {
    let n = nb_samples.min(buf0.len()).min(buf1.len());
    for i in 0..n {
        let a = buf0[i];
        let b = buf1[i];
        // C: a -= (int)(b * decorr_left_weight) >> decorr_shift;
        // Multiply is 32-bit wrapping (pmulld), shift is arithmetic.
        let a2 = a.wrapping_sub(b.wrapping_mul(decorr_left_weight) >> decorr_shift);
        let b2 = b.wrapping_add(a2);
        buf0[i] = b2;
        buf1[i] = a2;
    }
}

/// Scalar C reference: append extra bits to samples.
///
/// For each channel, `buf[i] = ((unsigned)buf[i] << extra_bits) | extra[i]`.
#[inline]
pub fn append_extra_bits_scalar(
    buf: &mut [i32],
    extra: &[i32],
    extra_bits: i32,
    nb_samples: usize,
) {
    let n = nb_samples.min(buf.len()).min(extra.len());
    for i in 0..n {
        let v = ((buf[i] as u32) << extra_bits) | (extra[i] as u32);
        buf[i] = v as i32;
    }
}

/// Scalar reference for stereo/multi-channel append_extra_bits (matches C signature shape).
#[inline]
pub fn append_extra_bits_stereo_scalar(
    buf0: &mut [i32],
    buf1: &mut [i32],
    extra0: &[i32],
    extra1: &[i32],
    extra_bits: i32,
    channels: usize,
    nb_samples: usize,
) {
    if channels >= 1 {
        append_extra_bits_scalar(buf0, extra0, extra_bits, nb_samples);
    }
    if channels >= 2 {
        append_extra_bits_scalar(buf1, extra1, extra_bits, nb_samples);
    }
}

/// Runtime-dispatched stereo decorrelation.
#[inline]
pub fn decorrelate_stereo(
    buf0: &mut [i32],
    buf1: &mut [i32],
    nb_samples: usize,
    decorr_shift: i32,
    decorr_left_weight: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_sse41() && nb_samples >= 8 {
            // SAFETY: SSE4.1 is verified by runtime check. We process 8 samples per
            // iteration and fall back to scalar for the tail.
            unsafe {
                decorrelate_stereo_sse4(buf0, buf1, nb_samples, decorr_shift, decorr_left_weight);
                return;
            }
        }
    }
    decorrelate_stereo_scalar(buf0, buf1, nb_samples, decorr_shift, decorr_left_weight);
}

/// Runtime-dispatched append extra bits for 1 or 2 channels.
#[inline]
pub fn append_extra_bits(
    buf0: &mut [i32],
    buf1: &mut [i32],
    extra0: &[i32],
    extra1: &[i32],
    extra_bits: i32,
    channels: usize,
    nb_samples: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_sse2() && nb_samples >= 8 {
            // SAFETY: SSE2 is verified by runtime check. Tail handled by scalar.
            unsafe {
                append_extra_bits_sse2(buf0, buf1, extra0, extra1, extra_bits, channels, nb_samples);
                return;
            }
        }
    }
    append_extra_bits_stereo_scalar(buf0, buf1, extra0, extra1, extra_bits, channels, nb_samples);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn decorrelate_stereo_sse4(
    buf0: &mut [i32],
    buf1: &mut [i32],
    nb_samples: usize,
    decorr_shift: i32,
    decorr_left_weight: i32,
) {
    use core::arch::x86_64::*;

    let n = nb_samples.min(buf0.len()).min(buf1.len());
    let mut i = 0usize;
    // SAFETY: SSE4.1 guaranteed by caller. Unaligned loads/stores are used.
    unsafe {
        let shift = _mm_cvtsi32_si128(decorr_shift);
        let weight = _mm_set1_epi32(decorr_left_weight);
        while i + 8 <= n {
            let p0 = buf0.as_mut_ptr().add(i) as *mut __m128i;
            let p1 = buf1.as_mut_ptr().add(i) as *mut __m128i;
            let mut a0 = _mm_loadu_si128(p0);
            let mut a1 = _mm_loadu_si128(p0.add(1));
            let mut b0 = _mm_loadu_si128(p1);
            let mut b1 = _mm_loadu_si128(p1.add(1));

            let t0 = _mm_sra_epi32(_mm_mullo_epi32(b0, weight), shift);
            let t1 = _mm_sra_epi32(_mm_mullo_epi32(b1, weight), shift);
            a0 = _mm_sub_epi32(a0, t0);
            a1 = _mm_sub_epi32(a1, t1);
            b0 = _mm_add_epi32(b0, a0);
            b1 = _mm_add_epi32(b1, a1);

            _mm_storeu_si128(p1, a0);
            _mm_storeu_si128(p1.add(1), a1);
            _mm_storeu_si128(p0, b0);
            _mm_storeu_si128(p0.add(1), b1);
            i += 8;
        }
    }
    // scalar tail
    if i < n {
        decorrelate_stereo_scalar(&mut buf0[i..n], &mut buf1[i..n], n - i, decorr_shift, decorr_left_weight);
        // The tail wrote into slices starting at 0 of those subslices; they alias the original - correct.
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn append_extra_bits_sse2(
    buf0: &mut [i32],
    buf1: &mut [i32],
    extra0: &[i32],
    extra1: &[i32],
    extra_bits: i32,
    channels: usize,
    nb_samples: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 guaranteed by caller. Unaligned loads/stores.
    unsafe {
        let sh = _mm_cvtsi32_si128(extra_bits);
        if channels >= 1 {
            let n = nb_samples.min(buf0.len()).min(extra0.len());
            let mut i = 0usize;
            let bptr = buf0.as_mut_ptr();
            let eptr = extra0.as_ptr();
            while i + 8 <= n {
                let bp = bptr.add(i) as *mut __m128i;
                let ep = eptr.add(i) as *const __m128i;
                let mut v0 = _mm_loadu_si128(bp);
                let mut v1 = _mm_loadu_si128(bp.add(1));
                v0 = _mm_sll_epi32(v0, sh);
                v1 = _mm_sll_epi32(v1, sh);
                v0 = _mm_or_si128(v0, _mm_loadu_si128(ep));
                v1 = _mm_or_si128(v1, _mm_loadu_si128(ep.add(1)));
                _mm_storeu_si128(bp, v0);
                _mm_storeu_si128(bp.add(1), v1);
                i += 8;
            }
            while i < n {
                let v = ((buf0[i] as u32) << extra_bits) | (extra0[i] as u32);
                buf0[i] = v as i32;
                i += 1;
            }
        }
        if channels >= 2 {
            let n = nb_samples.min(buf1.len()).min(extra1.len());
            let mut i = 0usize;
            let bptr = buf1.as_mut_ptr();
            let eptr = extra1.as_ptr();
            while i + 8 <= n {
                let bp = bptr.add(i) as *mut __m128i;
                let ep = eptr.add(i) as *const __m128i;
                let mut v0 = _mm_loadu_si128(bp);
                let mut v1 = _mm_loadu_si128(bp.add(1));
                v0 = _mm_sll_epi32(v0, sh);
                v1 = _mm_sll_epi32(v1, sh);
                v0 = _mm_or_si128(v0, _mm_loadu_si128(ep));
                v1 = _mm_or_si128(v1, _mm_loadu_si128(ep.add(1)));
                _mm_storeu_si128(bp, v0);
                _mm_storeu_si128(bp.add(1), v1);
                i += 8;
            }
            while i < n {
                let v = ((buf1[i] as u32) << extra_bits) | (extra1[i] as u32);
                buf1[i] = v as i32;
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decorrelate_zero() {
        let mut b0 = vec![0i32; 16];
        let mut b1 = vec![0i32; 16];
        decorrelate_stereo_scalar(&mut b0, &mut b1, 16, 2, 1);
        assert!(b0.iter().all(|&x| x == 0));
        assert!(b1.iter().all(|&x| x == 0));
    }

    #[test]
    fn append_extra_basic() {
        let mut b0 = vec![1i32, 2, 3, 4];
        let mut b1 = vec![5i32, 6, 7, 8];
        let e0 = vec![1i32, 0, 1, 0];
        let e1 = vec![0i32, 1, 0, 1];
        append_extra_bits_stereo_scalar(&mut b0, &mut b1, &e0, &e1, 1, 2, 4);
        assert_eq!(b0, &[3, 4, 7, 8]);
        assert_eq!(b1, &[10, 13, 14, 17]);
    }
}
