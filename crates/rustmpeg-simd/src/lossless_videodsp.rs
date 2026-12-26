//! Lossless-video DSP kernels from `libavcodec/x86/lossless_videodsp.asm`
//! (release/9.1).
//!
//! Upstream release/9.1 has genuine `INIT_YMM avx2` instantiations of the
//! `ADD_BYTES`, `ADD_LEFT_PRED_UNALIGNED` and `ADD_GRADIENT_PRED` macros,
//! registered by `ff_llviddsp_init_x86()` as:
//!
//! - `ff_add_bytes_avx2` ← C `add_bytes_c` in `libavcodec/lossless_videodsp.c`:
//!   `dst[i] += src[i]` on bytes.
//! - `ff_add_left_pred_unaligned_avx2` ← C `add_left_pred_c`: byte prefix sum
//!   `dst[i] = acc = acc + src[i]` starting from the caller's `acc`, returning
//!   the final `int acc`.
//! - `ff_add_gradient_pred_avx2` ← C `add_gradient_pred_c`:
//!   `src[i] = (src[i] + src[i-stride] - src[i-stride-1] + src[i-1]) & 0xFF`
//!   in place.
//!
//! Bit-exactness notes (the traps of these kernels):
//! - `add_bytes` and `add_gradient_pred` keep C's `uint8_t` arithmetic with
//!   wrapping byte lanes (`paddb` / `psubb`), which is exactly what the AVX2
//!   asm does (`paddb`, `psubb`, `pslldq` prefix sum). `add_gradient_pred`
//!   is only vectorised when `stride >= 32`; for smaller strides the current
//!   row overlaps the rows read at `i - stride`, and C's sequential order
//!   (newly written bytes feed later pixels) is preserved exactly by the
//!   scalar fallback.
//! - `add_left_pred_c` returns a full `int` accumulator, but the x86 asm
//!   (`ADDL_LEFT_LOOP`) returns only the last `uint8_t` written.  This port
//!   returns the exact 32-bit wrapped `int` like the C reference (the byte
//!   values stored in `dst` are identical to both).
//! - Unaligned loads/stores are used everywhere, matching the `_unaligned`
//!   asm entry point and never faulting on unaligned frame pointers.

use crate::dispatch::has_avx2;

/// Literal `add_bytes_c`: `dst[i] = (uint8_t)(dst[i] + src[i])`.
pub fn add_bytes_scalar(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add(s);
    }
}

/// Literal `add_left_pred_c`: byte prefix sum with an `int` accumulator.
///
/// The stored bytes are `acc` truncated to `uint8_t` at every sample; the
/// returned value is the full 32-bit wrapped accumulator, exactly like C.
pub fn add_left_pred_scalar(dst: &mut [u8], src: &[u8], acc: i32) -> i32 {
    debug_assert_eq!(dst.len(), src.len());
    let mut acc = acc;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        acc = acc.wrapping_add(s as i32);
        *d = acc as u8;
    }
    acc
}

/// Literal `add_gradient_pred_c`.
///
/// `offset` is the first byte of the current row/block inside `src`; for
/// every `i < width` the C reference reads `src[offset + i - stride]`,
/// `src[offset + i - stride - 1]`, `src[offset + i - 1]` and updates
/// `src[offset + i]` in place.  Requires `offset >= stride + 1` and
/// `offset + width <= src.len()`.
pub fn add_gradient_pred_scalar(src: &mut [u8], offset: usize, stride: usize, width: usize) {
    debug_assert!(offset >= stride + 1);
    debug_assert!(offset + width <= src.len());
    for i in 0..width {
        let a = src[offset + i - stride] as i32;
        let b = src[offset + i - (stride + 1)] as i32;
        let c = src[offset + i - 1] as i32;
        let cur = src[offset + i] as i32;
        src[offset + i] = ((a - b + c + cur) & 0xFF) as u8;
    }
}

// ---------------------------------------------------------------- public dispatch

/// `add_bytes`: AVX2 (`ff_add_bytes_avx2`) when available, else C scalar.
pub fn add_bytes(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // slices are equal length and valid for dst.len() bytes.
            unsafe { add_bytes_avx2(dst, src) };
            return;
        }
    }
    add_bytes_scalar(dst, src);
}

/// `add_left_pred`: AVX2 (`ff_add_left_pred_unaligned_avx2`) when
/// available, else C scalar.
pub fn add_left_pred(dst: &mut [u8], src: &[u8], acc: i32) -> i32 {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // slices are equal length and valid for src.len() bytes.
            return unsafe { add_left_pred_avx2(dst, src, acc) };
        }
    }
    add_left_pred_scalar(dst, src, acc)
}

/// `add_gradient_pred`: AVX2 (`ff_add_gradient_pred_avx2`) when available
/// and `stride >= 32`, else C scalar.
pub fn add_gradient_pred(src: &mut [u8], offset: usize, stride: usize, width: usize) {
    debug_assert!(offset >= stride + 1);
    debug_assert!(offset + width <= src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && width >= 32
            && stride >= 32
            && offset >= stride + 1
            && offset + width <= src.len()
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // bounds checks guarantee every 32-byte load/store at
            // `offset + i` (and the row-above reads) stays within `src`;
            // stride >= 32 guarantees the row above does not overlap the
            // current 32-byte chunk.
            unsafe { add_gradient_pred_avx2(src, offset, stride, width) };
            return;
        }
    }
    add_gradient_pred_scalar(src, offset, stride, width);
}

// ---------------------------------------------------------------- AVX2

/// Per-128-bit-lane inclusive prefix sum of 16 bytes, using the exact
/// shuffle masks from the upstream `ADD_LEFT_LOOP` macro (shift 1 pair,
/// 2, 4, 8).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prefix_sum_u8_avx2(v0: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; pure register arithmetic, no memory.
    let mut v = _mm256_add_epi8(v0, _mm256_slli_epi16(v0, 8));
    let m1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        -1, -1, 1, 1, -1, -1, 5, 5, -1, -1, 9, 9, -1, -1, 13, 13,
    ));
    v = _mm256_add_epi8(v, _mm256_shuffle_epi8(v, m1));
    let m2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        -1, -1, -1, -1, 3, 3, 3, 3, -1, -1, -1, -1, 11, 11, 11, 11,
    ));
    v = _mm256_add_epi8(v, _mm256_shuffle_epi8(v, m2));
    let m3 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, 7, 7, 7, 7, 7, 7, 7, 7,
    ));
    _mm256_add_epi8(v, _mm256_shuffle_epi8(v, m3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_bytes_avx2(dst: &mut [u8], src: &[u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and equal-length valid slices; every
    // 32-byte load/store is guarded by `i + 32 <= n`, and the tail indexes
    // `i < n`.
    unsafe {
        let n = dst.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let s = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let d = _mm256_loadu_si256(dp.add(i) as *const __m256i);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_add_epi8(s, d));
            i += 32;
        }
        while i < n {
            *dp.add(i) = (*dp.add(i)).wrapping_add(*sp.add(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_left_pred_avx2(dst: &mut [u8], src: &[u8], acc: i32) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and equal-length valid slices; every
    // 32-byte load/store is guarded by `i + 32 <= n`, and the tail indexes
    // `i < n`.
    unsafe {
        let n = dst.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let zero = _mm256_setzero_si256();
        let mut sum = _mm256_setzero_si256();
        let mut carry: u8 = acc as u8;
        let mut i = 0usize;
        while i + 32 <= n {
            let raw = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            // Exact full-width 32-bit sum of the source bytes for the return
            // value (the C function returns full `int acc`, not a byte).
            sum = _mm256_add_epi64(sum, _mm256_sad_epu8(raw, zero));
            let pref = prefix_sum_u8_avx2(raw);
            let lo = _mm256_castsi256_si128(pref);
            let hi = _mm256_extracti128_si256::<1>(pref);
            let lo = _mm_add_epi8(lo, _mm_set1_epi8(carry as i8));
            // Carry into the high 128-bit lane is the last byte of the low
            // lane after adding the incoming carry.
            let last = _mm_shuffle_epi8(lo, _mm_set1_epi8(15));
            let hi = _mm_add_epi8(hi, last);
            _mm_storeu_si128(dp.add(i) as *mut __m128i, lo);
            _mm_storeu_si128(dp.add(i + 16) as *mut __m128i, hi);
            carry = _mm_extract_epi8::<15>(hi) as u8;
            i += 32;
        }
        let s0 = _mm256_extract_epi64::<0>(sum) as u64;
        let s1 = _mm256_extract_epi64::<1>(sum) as u64;
        let s2 = _mm256_extract_epi64::<2>(sum) as u64;
        let s3 = _mm256_extract_epi64::<3>(sum) as u64;
        let total = s0
            .wrapping_add(s1)
            .wrapping_add(s2)
            .wrapping_add(s3);
        let mut full = acc.wrapping_add(total as i32);
        while i < n {
            full = full.wrapping_add(*sp.add(i) as i32);
            *dp.add(i) = full as u8;
            i += 1;
        }
        full
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_gradient_pred_avx2(src: &mut [u8], offset: usize, stride: usize, width: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, offset >= stride + 1,
    // offset + width <= src.len(), and stride >= 32.  Every 32-byte load at
    // `offset + i` needs i + 32 <= width; the loads at `offset + i - stride`
    // and `offset + i - stride - 1` need offset >= stride + 1 and are inside
    // the slice.  The scalar tail only indexes within `offset + width`.
    unsafe {
        let p = src.as_mut_ptr();
        let mut carry = *p.add(offset - 1);
        let mut i = 0usize;
        while i + 32 <= width {
            let cur = _mm256_loadu_si256(p.add(offset + i) as *const __m256i);
            let a = _mm256_loadu_si256(p.add(offset + i - stride) as *const __m256i);
            let b = _mm256_loadu_si256(p.add(offset + i - stride - 1) as *const __m256i);
            // (A - B + src[i]) mod 256, matching the C expression.
            let d = _mm256_add_epi8(cur, _mm256_sub_epi8(a, b));
            let pref = prefix_sum_u8_avx2(d);
            let lo = _mm256_castsi256_si128(pref);
            let hi = _mm256_extracti128_si256::<1>(pref);
            let lo = _mm_add_epi8(lo, _mm_set1_epi8(carry as i8));
            let last = _mm_shuffle_epi8(lo, _mm_set1_epi8(15));
            let hi = _mm_add_epi8(hi, last);
            _mm_storeu_si128(p.add(offset + i) as *mut __m128i, lo);
            _mm_storeu_si128(p.add(offset + i + 16) as *mut __m128i, hi);
            carry = _mm_extract_epi8::<15>(hi) as u8;
            i += 32;
        }
        while i < width {
            let a = *p.add(offset + i - stride) as i32;
            let b = *p.add(offset + i - stride - 1) as i32;
            let c = *p.add(offset + i - 1) as i32;
            let cur = *p.add(offset + i) as i32;
            *p.add(offset + i) = ((a - b + c + cur) & 0xFF) as u8;
            i += 1;
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn add_bytes_matches() {
        for n in [0usize, 1, 15, 31, 32, 33, 63, 64, 65, 255, 256] {
            let src = pattern(n, 7);
            let mut a = pattern(n, 99);
            let mut b = a.clone();
            add_bytes_scalar(&mut a, &src);
            add_bytes(&mut b, &src);
            assert_eq!(a, b, "n={n}");
            for i in 0..n {
                assert_eq!(a[i], pattern(n, 99)[i].wrapping_add(src[i]));
            }
        }
    }

    #[test]
    fn add_left_pred_matches() {
        for n in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1024] {
            for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
                let src = pattern(n, seed);
                for acc in [0i32, 1, 127, 255, -1, -255, i32::MAX - 5] {
                    let mut a = vec![0xAAu8; n];
                    let mut b = vec![0xAAu8; n];
                    let ra = add_left_pred_scalar(&mut a, &src, acc);
                    let rb = add_left_pred(&mut b, &src, acc);
                    assert_eq!(a, b, "n={n} seed={seed} acc={acc}");
                    assert_eq!(ra, rb, "ret n={n} seed={seed} acc={acc}");
                }
            }
        }
    }

    #[test]
    fn add_gradient_pred_matches() {
        for width in [1usize, 7, 31, 32, 33, 63, 64, 65, 128] {
            for stride in [1usize, 8, 16, 31, 32, 33, 64, 97] {
                let rows = 4usize;
                let len = (rows - 1) * stride + width;
                let base = pattern(len, width as u32 * 31 + stride as u32);
                for row in 1..rows {
                    let offset = row * stride;
                    if offset < stride + 1 || offset + width > len {
                        continue;
                    }
                    let mut a = base.clone();
                    let mut b = base.clone();
                    add_gradient_pred_scalar(&mut a, offset, stride, width);
                    add_gradient_pred(&mut b, offset, stride, width);
                    assert_eq!(a, b, "width={width} stride={stride} row={row}");
                }
            }
        }
    }
}
