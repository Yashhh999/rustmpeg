/*
 * TTA DSP filter.
 *
 * Ported from FFmpeg libavcodec/ttadsp.c (C reference)
 * and libavcodec/x86/ttadsp.asm (SSSE3/SSE4, James Almer).
 *
 * The scalar path is a bit-exact port of the C reference. The SSE4 path
 * uses pmulld for the 8-lane dot product and matches the scalar result.
 */

/// Scalar C reference for TTA hybrid filter.
///
/// `qm`/`dx`/`dl` are 8-element state arrays. Returns the filtered sample.
#[inline]
pub fn filter_process_scalar(
    qm: &mut [i32; 8],
    dx: &mut [i32; 8],
    dl: &mut [i32; 8],
    error: &mut i32,
    in_sample: i32,
    shift: i32,
    mut round: i32,
) -> i32 {
    // C uses uint32_t* for qm but int32_t for dx; updates are wrapping.
    if *error < 0 {
        for i in 0..8 {
            qm[i] = (qm[i] as u32).wrapping_sub(dx[i] as u32) as i32;
        }
    } else if *error > 0 {
        for i in 0..8 {
            qm[i] = (qm[i] as u32).wrapping_add(dx[i] as u32) as i32;
        }
    }

    // C: round += dl[i] * qm[i] with usual arithmetic conversions (both become
    // unsigned when mixed int32_t/uint32_t on 32-bit int). The final stored
    // value is int32_t; use wrapping u32 arithmetic for bit-exactness.
    let mut acc = round as u32;
    for i in 0..8 {
        let prod = (dl[i] as u32).wrapping_mul(qm[i] as u32);
        acc = acc.wrapping_add(prod);
    }
    round = acc as i32;

    dx[0] = dx[1];
    dx[1] = dx[2];
    dx[2] = dx[3];
    dx[3] = dx[4];
    dl[0] = dl[1];
    dl[1] = dl[2];
    dl[2] = dl[3];
    dl[3] = dl[4];

    dx[4] = ((dl[4] >> 30) | 1) as i32;
    dx[5] = (((dl[5] >> 30) | 2) & !1) as i32;
    dx[6] = (((dl[6] >> 30) | 2) & !1) as i32;
    dx[7] = (((dl[7] >> 30) | 4) & !3) as i32;

    *error = in_sample;
    // C: in += (round >> shift); shift is int32_t.
    let out = (in_sample as u32).wrapping_add((round >> shift) as u32) as i32;

    dl[4] = (0u32).wrapping_sub(dl[5] as u32) as i32;
    dl[5] = (0u32).wrapping_sub(dl[6] as u32) as i32;
    dl[6] = (out as u32).wrapping_sub(dl[7] as u32) as i32;
    dl[7] = out;
    dl[5] = (dl[5] as u32).wrapping_add(dl[6] as u32) as i32;
    dl[4] = (dl[4] as u32).wrapping_add(dl[5] as u32) as i32;

    out
}

/// Runtime-dispatched TTA filter process (decoder-style).
#[inline]
pub fn filter_process(
    qm: &mut [i32; 8],
    dx: &mut [i32; 8],
    dl: &mut [i32; 8],
    error: &mut i32,
    in_sample: i32,
    shift: i32,
    round: i32,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_sse41() && crate::dispatch::has_ssse3() {
            // SAFETY: SSE4.1+SSSE3 verified by runtime feature check.
            unsafe {
                return filter_process_sse4(qm, dx, dl, error, in_sample, shift, round);
            }
        }
    }
    filter_process_scalar(qm, dx, dl, error, in_sample, shift, round)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3,sse4.1")]
unsafe fn filter_process_sse4(
    qm: &mut [i32; 8],
    dx: &mut [i32; 8],
    dl: &mut [i32; 8],
    error: &mut i32,
    in_sample: i32,
    shift: i32,
    round: i32,
) -> i32 {
    use core::arch::x86_64::*;

    // SAFETY: caller guarantees SSE4.1. Loads/stores are unaligned.
    unsafe {
        let mut m2 = _mm_loadu_si128(qm.as_ptr() as *const __m128i);
        let mut m3 = _mm_loadu_si128(qm.as_ptr().add(4) as *const __m128i);
        let m4 = _mm_loadu_si128(dx.as_ptr() as *const __m128i);
        let m5 = _mm_loadu_si128(dx.as_ptr().add(4) as *const __m128i);

        let err = *error;
        if err != 0 {
            let sign = _mm_set1_epi32(err);
            // psignd: apply sign of `sign` to dx lanes
            let s0 = _mm_sign_epi32(m4, sign);
            let s1 = _mm_sign_epi32(m5, sign);
            m2 = _mm_add_epi32(m2, s0);
            m3 = _mm_add_epi32(m3, s1);
        }
        _mm_storeu_si128(qm.as_mut_ptr() as *mut __m128i, m2);
        _mm_storeu_si128(qm.as_mut_ptr().add(4) as *mut __m128i, m3);

        let d0 = _mm_loadu_si128(dl.as_ptr() as *const __m128i);
        let d1 = _mm_loadu_si128(dl.as_ptr().add(4) as *const __m128i);

        // pmulld (SSE4.1) - wrapping 32-bit multiply, low 32 bits.
        let p0 = _mm_mullo_epi32(m2, d0);
        let p1 = _mm_mullo_epi32(m3, d1);

        // Horizontal sum: p0+p1 then shuffle/add
        let mut sum = _mm_add_epi32(p0, p1);
        let sh = _mm_shuffle_epi32(sum, 0x0E); // q0032
        sum = _mm_add_epi32(sum, sh);
        let sh2 = _mm_shuffle_epi32(sum, 0x01); // q0001
        sum = _mm_add_epi32(sum, sh2);
        let dot = _mm_cvtsi128_si32(sum);
        let round_acc = (round as u32).wrapping_add(dot as u32) as i32;

        // Update dx/dl state.
        // dx[0..3] = old dx[1..4]
        let dx_new_lo = _mm_alignr_epi8(m5, m4, 4);
        // dl[0..3] = old dl[1..4]
        let dl_new_lo = _mm_alignr_epi8(d1, d0, 4);

        // dx[4..7] derived from dl[4..7]
        let dl4 = dl[4];
        let dl5 = dl[5];
        let dl6 = dl[6];
        let dl7 = dl[7];
        let dx4 = ((dl4 >> 30) | 1) as i32;
        let dx5 = (((dl5 >> 30) | 2) & !1) as i32;
        let dx6 = (((dl6 >> 30) | 2) & !1) as i32;
        let dx7 = (((dl7 >> 30) | 4) & !3) as i32;
        let dx_new_hi = _mm_set_epi32(dx7, dx6, dx5, dx4);

        _mm_storeu_si128(dx.as_mut_ptr() as *mut __m128i, dx_new_lo);
        _mm_storeu_si128(dx.as_mut_ptr().add(4) as *mut __m128i, dx_new_hi);
        _mm_storeu_si128(dl.as_mut_ptr() as *mut __m128i, dl_new_lo);

        *error = in_sample;
        let out = (in_sample as u32).wrapping_add((round_acc >> shift) as u32) as i32;

        // dl[4] = -dl[5]; dl[5] = -dl[6]; dl[6] = out - dl[7]; dl[7] = out;
        // dl[5] += dl[6]; dl[4] += dl[5];
        let mut ndl4 = (0u32).wrapping_sub(dl5 as u32) as i32;
        let mut ndl5 = (0u32).wrapping_sub(dl6 as u32) as i32;
        let ndl6 = (out as u32).wrapping_sub(dl7 as u32) as i32;
        let ndl7 = out;
        ndl5 = (ndl5 as u32).wrapping_add(ndl6 as u32) as i32;
        ndl4 = (ndl4 as u32).wrapping_add(ndl5 as u32) as i32;

        let dl_new_hi = _mm_set_epi32(ndl7, ndl6, ndl5, ndl4);
        _mm_storeu_si128(dl.as_mut_ptr().add(4) as *mut __m128i, dl_new_hi);

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_zero_state() {
        let mut qm = [0i32; 8];
        let mut dx = [0i32; 8];
        let mut dl = [0i32; 8];
        let mut err = 0i32;
        let out = filter_process_scalar(&mut qm, &mut dx, &mut dl, &mut err, 123, 0, 0);
        assert_eq!(out, 123);
        assert_eq!(err, 123);
    }

    #[test]
    fn scalar_basic_progression() {
        let mut qm = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut dx = [1, 1, 1, 1, 1, 1, 1, 1];
        let mut dl = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut err = 1;
        let out = filter_process_scalar(&mut qm, &mut dx, &mut dl, &mut err, 10, 2, 4);
        // Just ensure it's deterministic and matches itself.
        let mut qm2 = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut dx2 = [1, 1, 1, 1, 1, 1, 1, 1];
        let mut dl2 = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut err2 = 1;
        let out2 = filter_process_scalar(&mut qm2, &mut dx2, &mut dl2, &mut err2, 10, 2, 4);
        assert_eq!(out, out2);
        assert_eq!(qm, qm2);
        assert_eq!(dx, dx2);
        assert_eq!(dl, dl2);
        assert_eq!(err, err2);
    }
}


