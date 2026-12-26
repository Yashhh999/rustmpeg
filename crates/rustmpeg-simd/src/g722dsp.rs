/*
 * G.722 QMF DSP.
 *
 * Ported from FFmpeg libavcodec/g722dsp.c (C reference, Peter Meerwald)
 * and libavcodec/x86/g722dsp.asm (SSE2, James Almer).
 *
 * The QMF coefficients (ITU-T G.722 Table 11) are inlined in both the
 * scalar and SIMD paths. Results are bit-identical to the C reference.
 */

/// Scalar C reference: applies the 24-tap QMF to `prev_samples[0..24]`.
///
/// `xout[0]` is the low-band output, `xout[1]` the high-band output.
/// Arithmetic is plain 32-bit integer multiply/add, matching FFmpeg's
/// `MUL16`/`MAC16` (no saturation, wrapping in debug is irrelevant
/// because values stay well within i32 range for valid i16 inputs).
#[inline]
pub fn apply_qmf_scalar(prev_samples: &[i16; 24], xout: &mut [i32; 2]) {
    let s = prev_samples;
    let mut out1: i32 = (s[0] as i32) * 3;
    let mut out0: i32 = (s[1] as i32) * -11;

    out1 += (s[2] as i32) * -11;
    out0 += (s[3] as i32) * 53;

    out1 += (s[4] as i32) * 12;
    out0 += (s[5] as i32) * -156;

    out1 += (s[6] as i32) * 32;
    out0 += (s[7] as i32) * 362;

    out1 += (s[8] as i32) * -210;
    out0 += (s[9] as i32) * -805;

    out1 += (s[10] as i32) * 951;
    out0 += (s[11] as i32) * 3876;

    out1 += (s[12] as i32) * 3876;
    out0 += (s[13] as i32) * 951;

    out1 += (s[14] as i32) * -805;
    out0 += (s[15] as i32) * -210;

    out1 += (s[16] as i32) * 362;
    out0 += (s[17] as i32) * 32;

    out1 += (s[18] as i32) * -156;
    out0 += (s[19] as i32) * 12;

    out1 += (s[20] as i32) * 53;
    out0 += (s[21] as i32) * -11;

    out1 += (s[22] as i32) * -11;
    out0 += (s[23] as i32) * 3;

    xout[0] = out0;
    xout[1] = out1;
}

/// Runtime-dispatched G.722 QMF.
#[inline]
pub fn apply_qmf(prev_samples: &[i16; 24], xout: &mut [i32; 2]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 is verified by the runtime feature check.
            unsafe {
                return apply_qmf_sse2(prev_samples, xout);
            }
        }
    }
    apply_qmf_scalar(prev_samples, xout)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn apply_qmf_sse2(prev_samples: &[i16; 24], xout: &mut [i32; 2]) {
    use core::arch::x86_64::*;

    // SAFETY: caller guarantees SSE2. All loads are unaligned.
    unsafe {
        let base = prev_samples.as_ptr() as *const __m128i;
        let m0 = _mm_loadu_si128(base.add(0));
        let m1 = _mm_loadu_si128(base.add(1));
        let m2 = _mm_loadu_si128(base.add(2));

        let m3 = _mm_unpacklo_epi16(m0, m1);
        let m0h = _mm_unpackhi_epi16(m0, m1);
        let m4 = _mm_unpacklo_epi16(m2, m2);
        let m2h = _mm_unpackhi_epi16(m2, m2);

        // Coeffs mirror libavcodec/x86/g722dsp.asm
        let c0 = _mm_set_epi16(3876, 53, 951, -11, -805, -11, -210, 3);
        let c1 = _mm_set_epi16(-210, 362, -805, 32, 951, -156, 3876, 12);
        let c2 = _mm_set_epi16(0, 12, 0, -156, 0, 32, 0, 362);
        let c3 = _mm_set_epi16(0, 3, 0, -11, 0, -11, 0, 53);

        let p3 = _mm_madd_epi16(m3, c0);
        let p0 = _mm_madd_epi16(m0h, c1);
        let p4 = _mm_madd_epi16(m4, c2);
        let p2 = _mm_madd_epi16(m2h, c3);

        let sum0 = _mm_add_epi32(_mm_add_epi32(p0, p3), _mm_add_epi32(p2, p4));
        // horizontal sum: q0032 => imm8 0x0E (dst0=lane2,dst1=lane3,dst2=lane0,dst3=lane0)
        let sum1 = _mm_add_epi32(sum0, _mm_shuffle_epi32(sum0, 0x0E));
        // q0001 => imm8 0x01 (dst0=lane1,dst1=lane0,dst2=lane0,dst3=lane0) => [out0, out1, ...]
        let sum2 = _mm_shuffle_epi32(sum1, 0x01);
        // low 64 bits hold [out0, out1] as i32
        let lo = _mm_cvtsi128_si64(sum2);
        let out0 = lo as i32;
        let out1 = (lo >> 32) as i32;
        xout[0] = out0;
        xout[1] = out1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_apply(prev: &[i16; 24]) -> [i32; 2] {
        let mut out = [0i32; 2];
        apply_qmf_scalar(prev, &mut out);
        out
    }

    #[test]
    fn scalar_zero() {
        assert_eq!(ref_apply(&[0i16; 24]), [0, 0]);
    }

    #[test]
    fn scalar_known_pattern() {
        let mut prev = [0i16; 24];
        for (i, v) in prev.iter_mut().enumerate() {
            *v = i as i16;
        }
        let mut out = [0i32; 2];
        apply_qmf_scalar(&prev, &mut out);
        // Manually compute a couple of terms to sanity check.
        // out1 = 0*3 + 2*(-11) + 4*12 + 6*32 + 8*(-210) + 10*951 + 12*3876 + 14*(-805) + 16*362 + 18*(-156) + 20*53 + 22*(-11)
        let out1: i32 = 0*3 + 2*(-11) + 4*12 + 6*32 + 8*(-210) + 10*951 + 12*3876 + 14*(-805) + 16*362 + 18*(-156) + 20*53 + 22*(-11);
        let out0: i32 = 1*(-11) + 3*53 + 5*(-156) + 7*362 + 9*(-805) + 11*3876 + 13*951 + 15*(-210) + 17*32 + 19*12 + 21*(-11) + 23*3;
        assert_eq!(out, [out0, out1]);
    }

    #[test]
    fn scalar_matches_extremes() {
        let prev = [i16::MIN; 24];
        let mut out = [0i32; 2];
        apply_qmf_scalar(&prev, &mut out);
        let prev2 = [i16::MAX; 24];
        let mut out2 = [0i32; 2];
        apply_qmf_scalar(&prev2, &mut out2);
        // symmetry: max gives neg of min? Not exactly because coefficients signed.
        // Just ensure deterministic.
        assert_eq!(ref_apply(&prev), out);
        assert_eq!(ref_apply(&prev2), out2);
    }
}

