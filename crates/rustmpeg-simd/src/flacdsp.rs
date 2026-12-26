/*
 * FLAC DSP functions (SIMD crate).
 *
 * Ported from FFmpeg libavcodec/flacdsp.c (C reference)
 * and libavcodec/x86/flacdsp.asm (SSE2/SSE4/XOP).
 *
 * Scalar paths are bit-exact ports of the C reference. SIMD paths match
 * scalar results for all inputs.
 */

/// Scalar C reference: `flac_lpc_16_c`.
///
/// 16-bit LPC synthesis with wrapping 32-bit unsigned arithmetic (`SUINT`).
#[inline]
pub fn lpc_16_scalar(
    decoded: &mut [i32],
    coeffs: &[i32],
    pred_order: usize,
    qlevel: u32,
    len: usize,
) {
    let len = len.min(decoded.len());
    if pred_order == 0 {
        return;
    }
    let mut i = pred_order;
    // Process 2 samples at a time, matching C structure.
    while i + 1 < len {
        let base = i - pred_order;
        let mut c = coeffs.first().copied().unwrap_or(0) as u32;
        let mut d = decoded[base] as u32;
        let mut s0: i32 = 0;
        let mut s1: i32 = 0;
        let mut j = 1usize;
        while j < pred_order {
            s0 = s0.wrapping_add((c.wrapping_mul(d)) as i32);
            d = decoded[base + j] as u32;
            s1 = s1.wrapping_add((c.wrapping_mul(d)) as i32);
            c = coeffs.get(j).copied().unwrap_or(0) as u32;
            j += 1;
        }
        s0 = s0.wrapping_add((c.wrapping_mul(d)) as i32);
        let d_next = (decoded[i] as u32).wrapping_add(s0.wrapping_shr(qlevel) as u32);
        decoded[i] = d_next as i32;
        s1 = s1.wrapping_add((c.wrapping_mul(d_next)) as i32);
        decoded[i + 1] =
            (decoded[i + 1] as u32).wrapping_add(s1.wrapping_shr(qlevel) as u32) as i32;
        i += 2;
    }
    if i < len {
        let base = i - pred_order;
        let mut sum: i32 = 0;
        for j in 0..pred_order {
            let c = coeffs.get(j).copied().unwrap_or(0) as u32;
            sum = sum.wrapping_add((c.wrapping_mul(decoded[base + j] as u32)) as i32);
        }
        decoded[i] = (decoded[i] as u32).wrapping_add(sum.wrapping_shr(qlevel) as u32) as i32;
    }
}

/// Scalar C reference: `flac_lpc_32_c`.
#[inline]
pub fn lpc_32_scalar(
    decoded: &mut [i32],
    coeffs: &[i32],
    pred_order: usize,
    qlevel: u32,
    len: usize,
) {
    let len = len.min(decoded.len());
    for i in pred_order..len {
        let base = i - pred_order;
        let mut sum: i64 = 0;
        for j in 0..pred_order {
            sum += i64::from(coeffs.get(j).copied().unwrap_or(0))
                * i64::from(decoded[base + j]);
        }
        decoded[i] = decoded[i].wrapping_add(sum.wrapping_shr(qlevel) as i32);
    }
}

/// Scalar C reference: `flac_lpc_33_c`.
#[inline]
pub fn lpc_33_scalar(
    decoded: &mut [i64],
    residual: &[i32],
    coeffs: &[i32],
    pred_order: usize,
    qlevel: u32,
    len: usize,
) {
    let len = len.min(decoded.len()).min(residual.len());
    for i in pred_order..len {
        let base = i - pred_order;
        let mut sum: i64 = 0;
        for j in 0..pred_order {
            let c = coeffs.get(j).copied().unwrap_or(0) as i64 as u64;
            sum = sum.wrapping_add((c.wrapping_mul(decoded[base + j] as u64)) as i64);
        }
        decoded[i] = (residual[i] as i64 as u64)
            .wrapping_add(sum.wrapping_shr(qlevel) as u64) as i64;
    }
}

/// Scalar C reference: `flac_wasted_32_c`.
#[inline]
pub fn wasted_32_scalar(decoded: &mut [i32], wasted: u32, len: usize) {
    let n = len.min(decoded.len());
    for i in 0..n {
        decoded[i] = ((decoded[i] as u32) << wasted) as i32;
    }
}

/// Scalar C reference: `flac_wasted_33_c`.
#[inline]
pub fn wasted_33_scalar(decoded: &mut [i64], residual: &[i32], wasted: u32, len: usize) {
    let n = len.min(decoded.len()).min(residual.len());
    for i in 0..n {
        decoded[i] = ((residual[i] as i64 as u64) << wasted) as i64;
    }
}

/// Runtime-dispatched wasted_32.
#[inline]
pub fn wasted_32(decoded: &mut [i32], wasted: u32, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by runtime feature check.
            unsafe {
                return wasted_32_sse2(decoded, wasted, len);
            }
        }
    }
    wasted_32_scalar(decoded, wasted, len)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn wasted_32_sse2(decoded: &mut [i32], wasted: u32, len: usize) {
    use core::arch::x86_64::*;
    let n = len.min(decoded.len());
    // SAFETY: SSE2 verified by caller. Unaligned loads/stores used.
    unsafe {
        let count = _mm_cvtsi32_si128(wasted as i32);
        let mut i = 0usize;
        while i + 16 <= n {
            let p = decoded.as_mut_ptr().add(i) as *mut __m128i;
            let m0 = _mm_sll_epi32(_mm_loadu_si128(p), count);
            let m1 = _mm_sll_epi32(_mm_loadu_si128(p.add(1)), count);
            let m2 = _mm_sll_epi32(_mm_loadu_si128(p.add(2)), count);
            let m3 = _mm_sll_epi32(_mm_loadu_si128(p.add(3)), count);
            _mm_storeu_si128(p, m0);
            _mm_storeu_si128(p.add(1), m1);
            _mm_storeu_si128(p.add(2), m2);
            _mm_storeu_si128(p.add(3), m3);
            i += 16;
        }
        while i + 4 <= n {
            let p = decoded.as_mut_ptr().add(i) as *mut __m128i;
            let m0 = _mm_sll_epi32(_mm_loadu_si128(p), count);
            _mm_storeu_si128(p, m0);
            i += 4;
        }
        while i < n {
            decoded[i] = ((decoded[i] as u32) << wasted) as i32;
            i += 1;
        }
    }
}

/// Runtime-dispatched wasted_33.
#[inline]
pub fn wasted_33(decoded: &mut [i64], residual: &[i32], wasted: u32, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_sse41() {
            // SAFETY: SSE4.1 verified by runtime feature check.
            unsafe {
                return wasted_33_sse4(decoded, residual, wasted, len);
            }
        }
    }
    wasted_33_scalar(decoded, residual, wasted, len)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn wasted_33_sse4(decoded: &mut [i64], residual: &[i32], wasted: u32, len: usize) {
    use core::arch::x86_64::*;
    let n = len.min(decoded.len()).min(residual.len());
    // SAFETY: SSE4.1 verified by caller. Unaligned loads/stores used.
    unsafe {
        let count = _mm_cvtsi32_si128(wasted as i32);
        let mut i = 0usize;
        while i + 8 <= n {
            let rp = residual.as_ptr().add(i) as *const __m128i;
            let r0 = _mm_loadu_si128(rp);
            let r1 = _mm_loadu_si128(rp.add(1));
            // sign-extend i32 -> i64
            let m0 = _mm_sll_epi64(_mm_cvtepi32_epi64(r0), count);
            let m1 = _mm_sll_epi64(_mm_cvtepi32_epi64(_mm_srli_si128(r0, 8)), count);
            let m2 = _mm_sll_epi64(_mm_cvtepi32_epi64(r1), count);
            let m3 = _mm_sll_epi64(_mm_cvtepi32_epi64(_mm_srli_si128(r1, 8)), count);
            let dp = decoded.as_mut_ptr().add(i) as *mut __m128i;
            _mm_storeu_si128(dp, m0);
            _mm_storeu_si128(dp.add(1), m1);
            _mm_storeu_si128(dp.add(2), m2);
            _mm_storeu_si128(dp.add(3), m3);
            i += 8;
        }
        while i < n {
            decoded[i] = ((residual[i] as i64 as u64) << wasted) as i64;
            i += 1;
        }
    }
}

/// Runtime-dispatched lpc_16 (scalar; C is the oracle).
#[inline]
pub fn lpc_16(decoded: &mut [i32], coeffs: &[i32], pred_order: usize, qlevel: u32, len: usize) {
    lpc_16_scalar(decoded, coeffs, pred_order, qlevel, len)
}

/// Runtime-dispatched lpc_32 (scalar; C is the oracle).
#[inline]
pub fn lpc_32(decoded: &mut [i32], coeffs: &[i32], pred_order: usize, qlevel: u32, len: usize) {
    lpc_32_scalar(decoded, coeffs, pred_order, qlevel, len)
}

/// Runtime-dispatched lpc_33 (scalar; C is the oracle).
#[inline]
pub fn lpc_33(
    decoded: &mut [i64],
    residual: &[i32],
    coeffs: &[i32],
    pred_order: usize,
    qlevel: u32,
    len: usize,
) {
    lpc_33_scalar(decoded, residual, coeffs, pred_order, qlevel, len)
}

