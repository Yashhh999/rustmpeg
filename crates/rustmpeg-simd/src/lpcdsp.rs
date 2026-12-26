/*
 * LPC DSP.
 *
 * Ported from FFmpeg libavcodec/lpc_functions.h / lpc.c (scalar C reference)
 * and libavcodec/x86/lpc.asm (SSE2/AVX2, Lynne).
 */

/// Scalar C reference: apply Welch window to `data` producing `w_data`.
///
/// Matches `lpc_apply_welch_window_c` in libavcodec/lpc.c exactly.
#[inline]
pub fn lpc_apply_welch_window_scalar(data: &[i32], len: usize, w_data: &mut [f64]) {
    debug_assert!(data.len() >= len);
    debug_assert!(w_data.len() >= len);
    if len == 1 {
        w_data[0] = 0.0;
        return;
    }
    let n2 = len >> 1;
    let c = 2.0f64 / ((len as f64) - 1.0);

    if (len & 1) != 0 {
        for i in 0..n2 {
            let mut w = c - (i as f64) - 1.0;
            w = 1.0 - (w * w);
            w_data[i] = (data[i] as f64) * w;
            w_data[len - 1 - i] = (data[len - 1 - i] as f64) * w;
        }
        w_data[n2] = 0.0;
    } else {
        let w_data_ptr = w_data.as_mut_ptr();
        let data_ptr = data.as_ptr();
        // SAFETY: indices are within bounds by construction (i < n2, n2 = len/2).
        unsafe {
            let w_mid = w_data_ptr.add(n2);
            let d_mid = data_ptr.add(n2);
            for i in 0..n2 {
                let mut w = c - (n2 as f64) + (i as f64);
                w = 1.0 - (w * w);
                *w_mid.sub(i + 1) = (*d_mid.sub(i + 1) as f64) * w;
                *w_mid.add(i) = (*d_mid.add(i) as f64) * w;
            }
        }
    }
}

/// Runtime-dispatched Welch window.
#[inline]
pub fn lpc_apply_welch_window(data: &[i32], len: usize, w_data: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() {
            // SAFETY: AVX2 verified by runtime check.
            unsafe {
                lpc_apply_welch_window_avx2(data, len, w_data);
            }
            return;
        }
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by runtime check.
            unsafe {
                lpc_apply_welch_window_sse2(data, len, w_data);
            }
            return;
        }
    }
    lpc_apply_welch_window_scalar(data, len, w_data);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn lpc_apply_welch_window_sse2(data: &[i32], len: usize, w_data: &mut [f64]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2. All accesses are bounds-checked by len.
    unsafe {
        if len == 1 {
            w_data[0] = 0.0;
            return;
        }
        let n2 = len >> 1;
        let c = 2.0f64 / ((len as f64) - 1.0);
        let c_vec = _mm_set1_pd(c);
        let one = _mm_set1_pd(1.0);

        if (len & 1) != 0 {
            let mut i: usize = 0;
            let mut idx = _mm_set_pd(1.0, 0.0); // i, i+1
            let two = _mm_set1_pd(2.0);
            while i + 2 <= n2 {
                // w = c - i - 1.0  (match scalar op order: (c - i) - 1.0)
                let mut w = _mm_sub_pd(_mm_sub_pd(c_vec, idx), one);
                // w = 1.0 - w*w
                w = _mm_sub_pd(one, _mm_mul_pd(w, w));
                // load 2 int32
                let d0 = *data.as_ptr().add(i) as f64;
                let d1 = *data.as_ptr().add(i + 1) as f64;
                let d = _mm_set_pd(d1, d0);
                let out = _mm_mul_pd(d, w);
                let mut out_arr = [0.0f64; 2];
                _mm_storeu_pd(out_arr.as_mut_ptr(), out);
                w_data[i] = out_arr[0];
                w_data[i + 1] = out_arr[1];

                let dr0 = *data.as_ptr().add(len - 1 - i) as f64;
                let dr1 = *data.as_ptr().add(len - 2 - i) as f64;
                // mirror: for i, w same; for i+1, w same index
                let dr = _mm_set_pd(dr1, dr0); // corresponds to len-1-i, len-2-i
                let outr = _mm_mul_pd(dr, w);
                let mut outr_arr = [0.0f64; 2];
                _mm_storeu_pd(outr_arr.as_mut_ptr(), outr);
                w_data[len - 1 - i] = outr_arr[0];
                w_data[len - 2 - i] = outr_arr[1];

                idx = _mm_add_pd(idx, two);
                i += 2;
            }
            while i < n2 {
                let mut w = c - (i as f64) - 1.0;
                w = 1.0 - (w * w);
                w_data[i] = (data[i] as f64) * w;
                w_data[len - 1 - i] = (data[len - 1 - i] as f64) * w;
                i += 1;
            }
            w_data[n2] = 0.0;
        } else {
            // even case: match C's pointer-offset layout
            let mut i: usize = 0;
            let n2f = n2 as f64;
            let mut idx = _mm_set_pd(1.0, 0.0);
            let two = _mm_set1_pd(2.0);
            let base = _mm_sub_pd(c_vec, _mm_set1_pd(n2f));
            while i + 2 <= n2 {
                let mut w = _mm_add_pd(base, idx);
                w = _mm_sub_pd(one, _mm_mul_pd(w, w));
                // +i side: w_mid[i], w_mid[i+1]
                let dp0 = *data.as_ptr().add(n2 + i) as f64;
                let dp1 = *data.as_ptr().add(n2 + i + 1) as f64;
                let dp = _mm_set_pd(dp1, dp0);
                let outp = _mm_mul_pd(dp, w);
                let mut outp_arr = [0.0f64; 2];
                _mm_storeu_pd(outp_arr.as_mut_ptr(), outp);
                w_data[n2 + i] = outp_arr[0];
                w_data[n2 + i + 1] = outp_arr[1];
                // -i-1 side: w_mid[-i-1], w_mid[-i-2]
                let dn0 = *data.as_ptr().add(n2 - 1 - i) as f64;
                let dn1 = *data.as_ptr().add(n2 - 2 - i) as f64;
                // dn0 corresponds to -i-1 (uses w for i), dn1 to -i-2 (uses w for i+1)
                let dn = _mm_set_pd(dn1, dn0);
                let outn = _mm_mul_pd(dn, w);
                let mut outn_arr = [0.0f64; 2];
                _mm_storeu_pd(outn_arr.as_mut_ptr(), outn);
                w_data[n2 - 1 - i] = outn_arr[0];
                w_data[n2 - 2 - i] = outn_arr[1];

                idx = _mm_add_pd(idx, two);
                i += 2;
            }
            while i < n2 {
                let mut w = c - (n2 as f64) + (i as f64);
                w = 1.0 - (w * w);
                w_data[n2 - 1 - i] = (data[n2 - 1 - i] as f64) * w;
                w_data[n2 + i] = (data[n2 + i] as f64) * w;
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lpc_apply_welch_window_avx2(data: &[i32], len: usize, w_data: &mut [f64]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. All accesses are bounds-checked by len.
    unsafe {
        if len == 1 {
            w_data[0] = 0.0;
            return;
        }
        let n2 = len >> 1;
        let c = 2.0f64 / ((len as f64) - 1.0);
        let c_vec = _mm256_set1_pd(c);
        let one = _mm256_set1_pd(1.0);

        if (len & 1) != 0 {
            let mut i: usize = 0;
            let mut idx = _mm256_set_pd(3.0, 2.0, 1.0, 0.0);
            let four = _mm256_set1_pd(4.0);
            while i + 4 <= n2 {
                // Match scalar op order: (c - i) - 1.0
                let mut w = _mm256_sub_pd(_mm256_sub_pd(c_vec, idx), one);
                w = _mm256_sub_pd(one, _mm256_mul_pd(w, w));
                let d0 = *data.as_ptr().add(i) as f64;
                let d1 = *data.as_ptr().add(i + 1) as f64;
                let d2 = *data.as_ptr().add(i + 2) as f64;
                let d3 = *data.as_ptr().add(i + 3) as f64;
                let d = _mm256_set_pd(d3, d2, d1, d0);
                let out = _mm256_mul_pd(d, w);
                let mut out_arr = [0.0f64; 4];
                _mm256_storeu_pd(out_arr.as_mut_ptr(), out);
                w_data[i] = out_arr[0];
                w_data[i + 1] = out_arr[1];
                w_data[i + 2] = out_arr[2];
                w_data[i + 3] = out_arr[3];

                let dr0 = *data.as_ptr().add(len - 1 - i) as f64;
                let dr1 = *data.as_ptr().add(len - 2 - i) as f64;
                let dr2 = *data.as_ptr().add(len - 3 - i) as f64;
                let dr3 = *data.as_ptr().add(len - 4 - i) as f64;
                let dr = _mm256_set_pd(dr3, dr2, dr1, dr0);
                let outr = _mm256_mul_pd(dr, w);
                let mut outr_arr = [0.0f64; 4];
                _mm256_storeu_pd(outr_arr.as_mut_ptr(), outr);
                w_data[len - 1 - i] = outr_arr[0];
                w_data[len - 2 - i] = outr_arr[1];
                w_data[len - 3 - i] = outr_arr[2];
                w_data[len - 4 - i] = outr_arr[3];

                idx = _mm256_add_pd(idx, four);
                i += 4;
            }
            while i < n2 {
                let mut w = c - (i as f64) - 1.0;
                w = 1.0 - (w * w);
                w_data[i] = (data[i] as f64) * w;
                w_data[len - 1 - i] = (data[len - 1 - i] as f64) * w;
                i += 1;
            }
            w_data[n2] = 0.0;
        } else {
            let mut i: usize = 0;
            let n2f = n2 as f64;
            let mut idx = _mm256_set_pd(3.0, 2.0, 1.0, 0.0);
            let four = _mm256_set1_pd(4.0);
            let base = _mm256_sub_pd(c_vec, _mm256_set1_pd(n2f));
            while i + 4 <= n2 {
                let mut w = _mm256_add_pd(base, idx);
                w = _mm256_sub_pd(one, _mm256_mul_pd(w, w));

                let dp0 = *data.as_ptr().add(n2 + i) as f64;
                let dp1 = *data.as_ptr().add(n2 + i + 1) as f64;
                let dp2 = *data.as_ptr().add(n2 + i + 2) as f64;
                let dp3 = *data.as_ptr().add(n2 + i + 3) as f64;
                let dp = _mm256_set_pd(dp3, dp2, dp1, dp0);
                let outp = _mm256_mul_pd(dp, w);
                let mut outp_arr = [0.0f64; 4];
                _mm256_storeu_pd(outp_arr.as_mut_ptr(), outp);
                w_data[n2 + i] = outp_arr[0];
                w_data[n2 + i + 1] = outp_arr[1];
                w_data[n2 + i + 2] = outp_arr[2];
                w_data[n2 + i + 3] = outp_arr[3];

                let dn0 = *data.as_ptr().add(n2 - 1 - i) as f64;
                let dn1 = *data.as_ptr().add(n2 - 2 - i) as f64;
                let dn2 = *data.as_ptr().add(n2 - 3 - i) as f64;
                let dn3 = *data.as_ptr().add(n2 - 4 - i) as f64;
                let dn = _mm256_set_pd(dn3, dn2, dn1, dn0);
                let outn = _mm256_mul_pd(dn, w);
                let mut outn_arr = [0.0f64; 4];
                _mm256_storeu_pd(outn_arr.as_mut_ptr(), outn);
                w_data[n2 - 1 - i] = outn_arr[0];
                w_data[n2 - 2 - i] = outn_arr[1];
                w_data[n2 - 3 - i] = outn_arr[2];
                w_data[n2 - 4 - i] = outn_arr[3];

                idx = _mm256_add_pd(idx, four);
                i += 4;
            }
            while i < n2 {
                let mut w = c - (n2 as f64) + (i as f64);
                w = 1.0 - (w * w);
                w_data[n2 - 1 - i] = (data[n2 - 1 - i] as f64) * w;
                w_data[n2 + i] = (data[n2 + i] as f64) * w;
                i += 1;
            }
        }
    }
}
