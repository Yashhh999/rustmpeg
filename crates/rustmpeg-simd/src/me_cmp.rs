//! Motion-estimation metrics from `libavcodec/x86/me_cmp.asm`.
//!
//! Translated from the `SAD_X2` macro (`ff_sad{8,16}_x2`, SSE2 upstream;
//! the AVX2 path here processes 32 bytes per iteration with the same
//! `pavgb` + `psadbw` semantics):
//!
//! `sad_x2(a, b) = sum_i |a[i] - pavgb(b[i], b[i+1])|`
//!
//! i.e. the sum of absolute differences between `a` and the horizontally
//! half-pel interpolated reference row `b`, accumulated in `u64` like the
//! C caller's `unsigned` accumulator (`psadbw` produces the per-8-byte
//! sums).

use crate::dispatch::has_avx2;

/// `pavgb` semantics: rounded average `(a + b + 1) >> 1` on `u8`.
#[inline]
fn pavgb(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

// ---------------------------------------------------------------- scalar

/// `ff_sad{8,16}_x2`: SAD against the horizontally interpolated `b`.
///
/// `b.len()` must be `a.len() + 1` (the last sample reads one past the
/// row, exactly like the asm's `movu m3, [pix2q+1]`).
pub fn sad_x2_scalar(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(b.len(), a.len() + 1);
    let mut acc = 0u64;
    for i in 0..a.len() {
        let interp = pavgb(b[i], b[i + 1]);
        acc = acc.wrapping_add(a[i].abs_diff(interp) as u64);
    }
    acc
}

// ---------------------------------------------------------------- public dispatch

/// SAD against a horizontally half-pel interpolated row: AVX2 when
/// available, else scalar.
pub fn sad_x2(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(b.len(), a.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && a.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // b.len() == a.len() + 1 and both slices are valid.
            return unsafe { sad_x2_avx2(a, b) };
        }
    }
    sad_x2_scalar(a, b)
}

// ---------------------------------------------------------------- AVX2

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sad_x2_avx2(a: &[u8], b: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and b.len() == a.len() + 1. For a
    // 32-byte chunk at `i` we need i + 32 <= a.len(): loads from `a` stay
    // in bounds, and the two loads from `b` at i and i + 1 need
    // i + 33 <= b.len() = a.len() + 1, i.e. i + 32 <= a.len(). The tail
    // only indexes i < a.len() with b reads at i + 1 <= a.len() < b.len().
    unsafe {
        let n = a.len();
        let full = n & !31usize;
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < full {
            let x = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            let b1 = _mm256_loadu_si256(b.as_ptr().add(i + 1) as *const __m256i);
            // pavgb then psadbw, exactly as the asm's `pavgb m1, m3` /
            // `psadbw m1, [pix1q]`.
            let interp = _mm256_avg_epu8(b0, b1);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(interp, x));
            i += 32;
        }
        // horizontal reduce of u64 lanes: fold 256->128, then shuffle-add.
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let s = _mm_add_epi64(lo, hi); // [t0+t2, t1+t3]
        let s = _mm_add_epi64(s, _mm_shuffle_epi32::<0b01_00_11_10>(s)); // low lane = total
        let mut total: u64 = _mm_cvtsi128_si64(s) as u64;
        while i < n {
            let interp = pavgb(*b.get_unchecked(i), *b.get_unchecked(i + 1));
            total = total.wrapping_add((*a.get_unchecked(i)).abs_diff(interp) as u64);
            i += 1;
        }
        total
    }
}
