//! Half-pixel interpolation kernels from `libavcodec/x86/hpeldsp.asm`.
//!
//! Translated from the `PIXELS_X2` and `SET_PIXELS_XY2` macros (SSE2/SSSE3
//! upstream; the AVX2 paths here process 32 bytes per iteration with the
//! same per-lane semantics):
//! - `put_pixels` / `avg_pixels` ← `ff_{put,avg}_pixels{8,16}_{sse2,x2}`
//!   in `libavcodec/x86/fpel.asm` (the `[0][0]` entries of the hpel
//!   tables): full-pel copy and rounded `pavgb` average into the
//!   destination.
//! - `put_pixels_x2` / `avg_pixels_x2` ← `ff_{put,avg}_pixels{8,16}_x2`:
//!   horizontal half-pel, `pavgb` of neighbouring samples, optionally
//!   averaged into the destination (`pavgb` again).
//! - `put_pixels_xy2` / `avg_pixels_xy2` ← `ff_{put,avg}_pixels16_xy2`:
//!   2-D half-pel, `(a + b + c + d + 2) >> 2` over the 2x2 neighbourhood
//!   (rounded), optionally averaged into the destination.
//! - `put_pixels_y2` / `avg_pixels_y2` ← `ff_{put,avg}_pixels{8,16}_y2`:
//!   vertical half-pel, `pavgb` of the row and the row below, optionally
//!   averaged into the destination.
//! - `put_no_rnd_pixels_x2` / `avg_no_rnd_pixels_x2` ←
//!   `ff_{put,avg}_no_rnd_pixels{8,16}_x2`: horizontal half-pel without
//!   rounding, `(a + b) >> 1` (asm: complement both, `pavgb`, complement
//!   back), optionally averaged into the destination.
//! - `put_no_rnd_pixels_y2` / `avg_no_rnd_pixels_y2` ←
//!   `ff_{put,avg}_no_rnd_pixels{8,16}_y2`: vertical half-pel without
//!   rounding, `(a + b) >> 1`, optionally averaged into the destination.
//! - `put_no_rnd_pixels_xy2` / `avg_no_rnd_pixels_xy2` ←
//!   `ff_{put,avg}_no_rnd_pixels{8,16}_xy2`: 2-D half-pel without rounding,
//!   `(a + b + c + d + 1) >> 2` (the asm subtracts `-1` from the
//!   `pmaddubsw` row sum before `psrlw 2`; the 16-wide SSE2 variant uses
//!   the same `psubw`-with-`pcmpeqw` bias), optionally averaged into the
//!   destination.
//!
//! Upstream operates on strided blocks; these are the per-row kernels
//! (the block loop is a plain stride walk in the caller). `src.len()`
//! must be `dst.len() + 1` for horizontal interpolation: the last output
//! sample reads one sample past the row, exactly like the asm's
//! `movu m0, [pix + 1]` at the end of a line.

use crate::dispatch::has_avx2;

/// `pavgb` semantics: rounded average `(a + b + 1) >> 1` on `u8`.
#[inline]
fn pavgb(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

// ---------------------------------------------------------------- scalar

/// `ff_put_pixels{8,16}_sse2` (C `put_pixels{8,16}_8_c`): full-pel copy
/// `dst[i] = src[i]`.
pub fn put_pixels_scalar(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    dst.copy_from_slice(src);
}

/// `ff_avg_pixels{8,16}_sse2` (C `avg_pixels{8,16}_8_c`): full-pel rounded
/// average `dst[i] = pavgb(src[i], dst[i])` (`rnd_avg_pixel4` upstream).
pub fn avg_pixels_scalar(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = pavgb(s, *d);
    }
}

/// `ff_put_pixels{8,16}_x2`: `dst[i] = pavgb(src[i], src[i+1])`.
pub fn put_pixels_x2_scalar(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len() + 1);
    for (i, d) in dst.iter_mut().enumerate() {
        *d = pavgb(src[i], src[i + 1]);
    }
}

/// `ff_avg_pixels{8,16}_x2`: `dst[i] = pavgb(pavgb(src[i], src[i+1]), dst[i])`.
pub fn avg_pixels_x2_scalar(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len() + 1);
    for (i, d) in dst.iter_mut().enumerate() {
        *d = pavgb(pavgb(src[i], src[i + 1]), *d);
    }
}

/// `ff_put_pixels16_xy2`: `dst[i] = (r0[i] + r0[i+1] + r1[i] + r1[i+1] + 2) >> 2`.
pub fn put_pixels_xy2_scalar(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len() + 1);
    debug_assert_eq!(row1.len(), dst.len() + 1);
    for (i, d) in dst.iter_mut().enumerate() {
        let sum = row0[i] as u32 + row0[i + 1] as u32 + row1[i] as u32 + row1[i + 1] as u32;
        *d = ((sum + 2) >> 2) as u8;
    }
}

/// `ff_avg_pixels16_xy2`: `xy2` result rounded-averaged into the destination.
pub fn avg_pixels_xy2_scalar(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len() + 1);
    debug_assert_eq!(row1.len(), dst.len() + 1);
    for (i, d) in dst.iter_mut().enumerate() {
        let sum = row0[i] as u32 + row0[i + 1] as u32 + row1[i] as u32 + row1[i + 1] as u32;
        *d = pavgb(((sum + 2) >> 2) as u8, *d);
    }
}

/// `ff_put_no_rnd_pixels{8,16}_xy2`: 2-D half-pel without rounding,
/// `dst[i] = (r0[i] + r0[i+1] + r1[i] + r1[i+1] + 1) >> 2`.
///
/// The C reference computes the same value with a per-byte
/// carry/low-bit split (`(sum + 1) >> 2`); the asm subtracts `-1` (i.e.
/// adds 1) from the row sum before shifting right by two.
pub fn put_no_rnd_pixels_xy2_scalar(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len() + 1);
    debug_assert_eq!(row1.len(), dst.len() + 1);
    for (i, d) in dst.iter_mut().enumerate() {
        let sum = row0[i] as u32 + row0[i + 1] as u32 + row1[i] as u32 + row1[i + 1] as u32;
        *d = ((sum + 1) >> 2) as u8;
    }
}

/// `ff_avg_no_rnd_pixels16_xy2`: the no-rounding 2-D result
/// rounded-averaged into the destination.
pub fn avg_no_rnd_pixels_xy2_scalar(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len() + 1);
    debug_assert_eq!(row1.len(), dst.len() + 1);
    for (i, d) in dst.iter_mut().enumerate() {
        let sum = row0[i] as u32 + row0[i + 1] as u32 + row1[i] as u32 + row1[i + 1] as u32;
        *d = pavgb(((sum + 1) >> 2) as u8, *d);
    }
}

/// `ff_put_pixels{8,16}_y2`: vertical half-pel, `dst[i] = pavgb(row0[i], row1[i])`.
pub fn put_pixels_y2_scalar(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len());
    debug_assert_eq!(row1.len(), dst.len());
    for (i, d) in dst.iter_mut().enumerate() {
        *d = pavgb(row0[i], row1[i]);
    }
}

/// `ff_avg_pixels{8,16}_y2`: `dst[i] = pavgb(pavgb(row0[i], row1[i]), dst[i])`.
pub fn avg_pixels_y2_scalar(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len());
    debug_assert_eq!(row1.len(), dst.len());
    for (i, d) in dst.iter_mut().enumerate() {
        *d = pavgb(pavgb(row0[i], row1[i]), *d);
    }
}

/// `ff_put_no_rnd_pixels{8,16}_x2`: horizontal half-pel without rounding,
/// `dst[i] = (src[i] + src[i+1]) >> 1` (the asm complements both operands,
/// `pavgb`s and complements the result back).
pub fn put_no_rnd_pixels_x2_scalar(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len() + 1);
    for (i, d) in dst.iter_mut().enumerate() {
        *d = ((src[i] as u16 + src[i + 1] as u16) >> 1) as u8;
    }
}

/// `ff_avg_no_rnd_pixels{8,16}_x2`: the no-rounding result rounded-averaged
/// into the destination.
pub fn avg_no_rnd_pixels_x2_scalar(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len() + 1);
    for (i, d) in dst.iter_mut().enumerate() {
        let no_rnd = ((src[i] as u16 + src[i + 1] as u16) >> 1) as u8;
        *d = pavgb(no_rnd, *d);
    }
}

/// `ff_put_no_rnd_pixels{8,16}_y2`: vertical half-pel without rounding,
/// `dst[i] = (row0[i] + row1[i]) >> 1` (the asm complements both rows,
/// `pavgb`s and complements the result back).
pub fn put_no_rnd_pixels_y2_scalar(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len());
    debug_assert_eq!(row1.len(), dst.len());
    for (i, d) in dst.iter_mut().enumerate() {
        *d = ((row0[i] as u16 + row1[i] as u16) >> 1) as u8;
    }
}

/// `ff_avg_no_rnd_pixels{8,16}_y2`: the no-rounding vertical result
/// rounded-averaged into the destination.
pub fn avg_no_rnd_pixels_y2_scalar(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len());
    debug_assert_eq!(row1.len(), dst.len());
    for (i, d) in dst.iter_mut().enumerate() {
        let no_rnd = ((row0[i] as u16 + row1[i] as u16) >> 1) as u8;
        *d = pavgb(no_rnd, *d);
    }
}

// ---------------------------------------------------------------- public dispatch

/// Full-pel copy (`ff_put_pixels{8,16}_sse2`): AVX2 when available, else
/// scalar.
pub fn put_pixels(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // src.len() == dst.len() and both slices are valid for their
            // lengths.
            unsafe { put_pixels_avx2(src, dst) };
            return;
        }
    }
    put_pixels_scalar(src, dst);
}

/// Full-pel rounded average (`ff_avg_pixels{8,16}_sse2`): AVX2 when
/// available, else scalar.
pub fn avg_pixels(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_pixels`; src.len() ==
            // dst.len() and both slices are valid for their lengths.
            unsafe { avg_pixels_avx2(src, dst) };
            return;
        }
    }
    avg_pixels_scalar(src, dst);
}

/// Horizontal half-pel put: AVX2 when available, else scalar.
pub fn put_pixels_x2(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // src.len() == dst.len() + 1 and both slices are valid for
            // their lengths.
            unsafe { put_pixels_x2_avx2(src, dst) };
            return;
        }
    }
    put_pixels_x2_scalar(src, dst);
}

/// Horizontal half-pel average: AVX2 when available, else scalar.
pub fn avg_pixels_x2(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_pixels_x2`; slices are
            // valid for their lengths.
            unsafe { avg_pixels_x2_avx2(src, dst) };
            return;
        }
    }
    avg_pixels_x2_scalar(src, dst);
}

/// 2-D half-pel put: AVX2 when available, else scalar.
pub fn put_pixels_xy2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len() + 1);
    debug_assert_eq!(row1.len(), dst.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_pixels_x2`; both source
            // rows and the destination are valid for their lengths.
            unsafe { put_pixels_xy2_avx2(row0, row1, dst) };
            return;
        }
    }
    put_pixels_xy2_scalar(row0, row1, dst);
}

/// 2-D half-pel average: AVX2 when available, else scalar.
pub fn avg_pixels_xy2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len() + 1);
    debug_assert_eq!(row1.len(), dst.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_pixels_x2`; slices are
            // valid for their lengths.
            unsafe { avg_pixels_xy2_avx2(row0, row1, dst) };
            return;
        }
    }
    avg_pixels_xy2_scalar(row0, row1, dst);
}

/// Vertical half-pel put: AVX2 when available, else scalar.
pub fn put_pixels_y2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len());
    debug_assert_eq!(row1.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit; all
            // three slices have the same length, so 32-byte loads/stores
            // at i + 32 <= dst.len() stay in bounds.
            unsafe { put_pixels_y2_avx2(row0, row1, dst) };
            return;
        }
    }
    put_pixels_y2_scalar(row0, row1, dst);
}

/// Vertical half-pel average: AVX2 when available, else scalar.
pub fn avg_pixels_y2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len());
    debug_assert_eq!(row1.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_pixels_y2`; destination
            // load/store stays within dst.len().
            unsafe { avg_pixels_y2_avx2(row0, row1, dst) };
            return;
        }
    }
    avg_pixels_y2_scalar(row0, row1, dst);
}

/// Horizontal half-pel put without rounding: AVX2 when available, else
/// scalar. `src.len()` must be `dst.len() + 1`.
pub fn put_no_rnd_pixels_x2(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_pixels_x2`; src.len() ==
            // dst.len() + 1 and both slices are valid for their lengths.
            unsafe { put_no_rnd_pixels_x2_avx2(src, dst) };
            return;
        }
    }
    put_no_rnd_pixels_x2_scalar(src, dst);
}

/// Horizontal half-pel average without rounding: AVX2 when available, else
/// scalar. `src.len()` must be `dst.len() + 1`.
pub fn avg_no_rnd_pixels_x2(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_pixels_x2`; src.len() ==
            // dst.len() + 1 and both slices are valid for their lengths.
            unsafe { avg_no_rnd_pixels_x2_avx2(src, dst) };
            return;
        }
    }
    avg_no_rnd_pixels_x2_scalar(src, dst);
}

/// Vertical half-pel put without rounding: AVX2 when available, else scalar.
pub fn put_no_rnd_pixels_y2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len());
    debug_assert_eq!(row1.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit; all
            // three slices have the same length, so 32-byte loads/stores at
            // i + 32 <= dst.len() stay in bounds.
            unsafe { put_no_rnd_pixels_y2_avx2(row0, row1, dst) };
            return;
        }
    }
    put_no_rnd_pixels_y2_scalar(row0, row1, dst);
}

/// Vertical half-pel average without rounding: AVX2 when available, else
/// scalar.
pub fn avg_no_rnd_pixels_y2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len());
    debug_assert_eq!(row1.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_no_rnd_pixels_y2`; the
            // destination load/store at `i` stays within dst.len().
            unsafe { avg_no_rnd_pixels_y2_avx2(row0, row1, dst) };
            return;
        }
    }
    avg_no_rnd_pixels_y2_scalar(row0, row1, dst);
}

/// 2-D half-pel put without rounding: AVX2 when available, else scalar.
/// `row0.len()` and `row1.len()` must be `dst.len() + 1`.
pub fn put_no_rnd_pixels_xy2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len() + 1);
    debug_assert_eq!(row1.len(), dst.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit; both
            // source rows are dst.len() + 1 bytes, so the 32-byte loads at
            // i and i + 1 stay in bounds for i + 32 <= dst.len().
            unsafe { put_no_rnd_pixels_xy2_avx2(row0, row1, dst) };
            return;
        }
    }
    put_no_rnd_pixels_xy2_scalar(row0, row1, dst);
}

/// 2-D half-pel average without rounding: AVX2 when available, else
/// scalar. `row0.len()` and `row1.len()` must be `dst.len() + 1`.
pub fn avg_no_rnd_pixels_xy2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(row0.len(), dst.len() + 1);
    debug_assert_eq!(row1.len(), dst.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && dst.len() >= 32 {
            // SAFETY: feature checks as in `put_no_rnd_pixels_xy2`; the
            // destination load/store at `i` stays within dst.len().
            unsafe { avg_no_rnd_pixels_xy2_avx2(row0, row1, dst) };
            return;
        }
    }
    avg_no_rnd_pixels_xy2_scalar(row0, row1, dst);
}

// ---------------------------------------------------------------- AVX2

/// `OP_PIXELS put, {8,16}`: full-pel row copy.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_pixels_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and src.len() == dst.len() == n.
    // A 32-byte load/store at `i` needs i + 32 <= n, which the loop
    // condition enforces; the tail indexes i < n only.
    unsafe {
        let n = dst.len();
        let mut i = 0usize;
        while i + 32 <= n {
            let v = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, v);
            i += 32;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = *src.get_unchecked(i);
            i += 1;
        }
    }
}

/// `OP_PIXELS avg, {8,16}`: full-pel rounded average (`pavgb`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_pixels_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: as in `put_pixels_avx2`; the destination load/store at `i`
    // stays within dst.len().
    unsafe {
        let n = dst.len();
        let mut i = 0usize;
        while i + 32 <= n {
            let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            // OP_PIXELS avg: `pavgb m0, [r0]`.
            let r = _mm256_avg_epu8(s, d);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = pavgb(*src.get_unchecked(i), *dst.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_pixels_x2_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and src.len() == dst.len() + 1. A
    // 32-byte load at `i` needs i + 32 <= src.len(); since i + 32 <=
    // dst.len() and src.len() = dst.len() + 1 this holds. The second load
    // at i + 1 needs i + 33 <= src.len(), i.e. i + 32 <= dst.len(), also
    // true. Stores stay within dst.len(). The tail only indexes i < n
    // with a read at i + 1 <= n < src.len().
    unsafe {
        let n = dst.len();
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(src.as_ptr().add(i + 1) as *const __m256i);
            // pavgb: rounded average, exactly the asm's `pavgb m0, m2`.
            let r = _mm256_avg_epu8(a, b);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = pavgb(*src.get_unchecked(i), *src.get_unchecked(i + 1));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_pixels_x2_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: as in `put_pixels_x2_avx2`; the destination load/store at
    // `i` stays within dst.len().
    unsafe {
        let n = dst.len();
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(src.as_ptr().add(i + 1) as *const __m256i);
            let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            let r = _mm256_avg_epu8(_mm256_avg_epu8(a, b), d);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = pavgb(
                pavgb(*src.get_unchecked(i), *src.get_unchecked(i + 1)),
                *dst.get_unchecked(i),
            );
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_pixels_xy2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and row0.len() == row1.len() ==
    // dst.len() + 1. For i + 32 <= dst.len(), loads at i and i + 1 in both
    // rows stay within their lengths (same bound as in
    // `put_pixels_x2_avx2`), and stores stay within dst.len().
    unsafe {
        let n = dst.len();
        let zero = _mm256_setzero_si256();
        let two = _mm256_set1_epi16(2);
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_loadu_si256(row0.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(row0.as_ptr().add(i + 1) as *const __m256i);
            let c = _mm256_loadu_si256(row1.as_ptr().add(i) as *const __m256i);
            let d = _mm256_loadu_si256(row1.as_ptr().add(i + 1) as *const __m256i);
            // Mirror the asm: punpcklbw/punpckhbw with zero, paddw the four
            // planes, add the rounding bias, psrlw 2, packuswb.
            let lo = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_unpacklo_epi8(a, zero), _mm256_unpacklo_epi8(b, zero)),
                _mm256_add_epi16(_mm256_unpacklo_epi8(c, zero), _mm256_unpacklo_epi8(d, zero)),
            );
            let hi = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_unpackhi_epi8(a, zero), _mm256_unpackhi_epi8(b, zero)),
                _mm256_add_epi16(_mm256_unpackhi_epi8(c, zero), _mm256_unpackhi_epi8(d, zero)),
            );
            let lo = _mm256_srli_epi16(_mm256_add_epi16(lo, two), 2);
            let hi = _mm256_srli_epi16(_mm256_add_epi16(hi, two), 2);
            // packuswb is per 128-bit lane: low lane = lo[0..8] ++ hi[0..8]
            // (outputs 0..16), high lane = lo[8..16] ++ hi[8..16]
            // (outputs 16..32), so the result is already in pixel order.
            let r = _mm256_packus_epi16(lo, hi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            let sum = *row0.get_unchecked(i) as u32
                + *row0.get_unchecked(i + 1) as u32
                + *row1.get_unchecked(i) as u32
                + *row1.get_unchecked(i + 1) as u32;
            *dst.get_unchecked_mut(i) = ((sum + 2) >> 2) as u8;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_pixels_xy2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: as in `put_pixels_xy2_avx2`; the destination load/store at
    // `i` stays within dst.len().
    unsafe {
        let n = dst.len();
        let zero = _mm256_setzero_si256();
        let two = _mm256_set1_epi16(2);
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_loadu_si256(row0.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(row0.as_ptr().add(i + 1) as *const __m256i);
            let c = _mm256_loadu_si256(row1.as_ptr().add(i) as *const __m256i);
            let d = _mm256_loadu_si256(row1.as_ptr().add(i + 1) as *const __m256i);
            let lo = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_unpacklo_epi8(a, zero), _mm256_unpacklo_epi8(b, zero)),
                _mm256_add_epi16(_mm256_unpacklo_epi8(c, zero), _mm256_unpacklo_epi8(d, zero)),
            );
            let hi = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_unpackhi_epi8(a, zero), _mm256_unpackhi_epi8(b, zero)),
                _mm256_add_epi16(_mm256_unpackhi_epi8(c, zero), _mm256_unpackhi_epi8(d, zero)),
            );
            let lo = _mm256_srli_epi16(_mm256_add_epi16(lo, two), 2);
            let hi = _mm256_srli_epi16(_mm256_add_epi16(hi, two), 2);
            let r = _mm256_packus_epi16(lo, hi);
            let r = _mm256_avg_epu8(r, _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            let sum = *row0.get_unchecked(i) as u32
                + *row0.get_unchecked(i + 1) as u32
                + *row1.get_unchecked(i) as u32
                + *row1.get_unchecked(i + 1) as u32;
            *dst.get_unchecked_mut(i) = pavgb(((sum + 2) >> 2) as u8, *dst.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_pixels_y2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and row0.len() == row1.len() ==
    // dst.len() == n. A 32-byte load/store at `i` needs i + 32 <= n, which
    // the loop condition enforces; the tail indexes i < n only.
    unsafe {
        let n = dst.len();
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_loadu_si256(row0.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(row1.as_ptr().add(i) as *const __m256i);
            // PIXELS_Y2: `pavgb m0, m1`.
            let r = _mm256_avg_epu8(a, b);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = pavgb(*row0.get_unchecked(i), *row1.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_pixels_y2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: as in `put_pixels_y2_avx2`; the destination load/store at
    // `i` stays within dst.len().
    unsafe {
        let n = dst.len();
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_loadu_si256(row0.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(row1.as_ptr().add(i) as *const __m256i);
            let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            let r = _mm256_avg_epu8(_mm256_avg_epu8(a, b), d);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = pavgb(
                pavgb(*row0.get_unchecked(i), *row1.get_unchecked(i)),
                *dst.get_unchecked(i),
            );
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_no_rnd_pixels_x2_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and src.len() == dst.len() + 1. For a
    // 32-byte chunk at `i` we need i + 32 <= dst.len(): loads from `src` at
    // i and i + 1 need i + 33 <= src.len(), i.e. i + 32 <= dst.len(), and
    // stores stay within dst.len(). The tail indexes i < dst.len() with a
    // read at i + 1 <= dst.len() < src.len().
    unsafe {
        let n = dst.len();
        let ones = _mm256_set1_epi8(-1);
        let mut i = 0usize;
        while i + 32 <= n {
            // NO_RND_PIXELS_X2: complement, pavgb, complement back =
            // floor average (the +1 rounding of pavgb cancels).
            let a = _mm256_xor_si256(
                _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i),
                ones,
            );
            let b = _mm256_xor_si256(
                _mm256_loadu_si256(src.as_ptr().add(i + 1) as *const __m256i),
                ones,
            );
            let r = _mm256_xor_si256(_mm256_avg_epu8(a, b), ones);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            *dst.get_unchecked_mut(i) =
                ((*src.get_unchecked(i) as u16 + *src.get_unchecked(i + 1) as u16) >> 1) as u8;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_no_rnd_pixels_x2_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: as in `put_no_rnd_pixels_x2_avx2`; the destination load/store
    // at `i` stays within dst.len().
    unsafe {
        let n = dst.len();
        let ones = _mm256_set1_epi8(-1);
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_xor_si256(
                _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i),
                ones,
            );
            let b = _mm256_xor_si256(
                _mm256_loadu_si256(src.as_ptr().add(i + 1) as *const __m256i),
                ones,
            );
            let r = _mm256_xor_si256(_mm256_avg_epu8(a, b), ones);
            let r = _mm256_avg_epu8(r, _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            let no_rnd =
                ((*src.get_unchecked(i) as u16 + *src.get_unchecked(i + 1) as u16) >> 1) as u8;
            *dst.get_unchecked_mut(i) = pavgb(no_rnd, *dst.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_no_rnd_pixels_y2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and row0.len() == row1.len() ==
    // dst.len() == n. 32-byte loads/stores at `i` need i + 32 <= n, which
    // the loop condition enforces; the tail indexes i < n only.
    unsafe {
        let n = dst.len();
        let ones = _mm256_set1_epi8(-1);
        let mut i = 0usize;
        while i + 32 <= n {
            // NO_RND_PIXELS_Y2: complement both rows, pavgb, complement
            // back = floor average (the +1 rounding of pavgb cancels).
            let a = _mm256_xor_si256(
                _mm256_loadu_si256(row0.as_ptr().add(i) as *const __m256i),
                ones,
            );
            let b = _mm256_xor_si256(
                _mm256_loadu_si256(row1.as_ptr().add(i) as *const __m256i),
                ones,
            );
            let r = _mm256_xor_si256(_mm256_avg_epu8(a, b), ones);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            *dst.get_unchecked_mut(i) =
                ((*row0.get_unchecked(i) as u16 + *row1.get_unchecked(i) as u16) >> 1) as u8;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_no_rnd_pixels_y2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: as in `put_no_rnd_pixels_y2_avx2`; the destination load/store
    // at `i` stays within dst.len().
    unsafe {
        let n = dst.len();
        let ones = _mm256_set1_epi8(-1);
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_xor_si256(
                _mm256_loadu_si256(row0.as_ptr().add(i) as *const __m256i),
                ones,
            );
            let b = _mm256_xor_si256(
                _mm256_loadu_si256(row1.as_ptr().add(i) as *const __m256i),
                ones,
            );
            let r = _mm256_xor_si256(_mm256_avg_epu8(a, b), ones);
            let r = _mm256_avg_epu8(r, _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            let no_rnd =
                ((*row0.get_unchecked(i) as u16 + *row1.get_unchecked(i) as u16) >> 1) as u8;
            *dst.get_unchecked_mut(i) = pavgb(no_rnd, *dst.get_unchecked(i));
            i += 1;
        }
    }
}

/// `no_rnd` 2-D half-pel core: `(a + b + c + d + 1) >> 2`, optionally
/// `pavgb`-averaged into the destination.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn no_rnd_xy2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8], avg: bool) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and row0.len() == row1.len() ==
    // dst.len() + 1. For i + 32 <= dst.len(), the 32-byte loads at i and
    // i + 1 stay within both source rows, and the store stays within
    // dst.len(); the tail indexes i < dst.len() with a read at i + 1.
    unsafe {
        let n = dst.len();
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi16(1);
        let mut i = 0usize;
        while i + 32 <= n {
            let a = _mm256_loadu_si256(row0.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(row0.as_ptr().add(i + 1) as *const __m256i);
            let c = _mm256_loadu_si256(row1.as_ptr().add(i) as *const __m256i);
            let d = _mm256_loadu_si256(row1.as_ptr().add(i + 1) as *const __m256i);
            // Same unpacking as the rounded kernel, but the asm's
            // `psubw m, m3` with m3 = -1 adds 1 instead of 2.
            let lo = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_unpacklo_epi8(a, zero), _mm256_unpacklo_epi8(b, zero)),
                _mm256_add_epi16(_mm256_unpacklo_epi8(c, zero), _mm256_unpacklo_epi8(d, zero)),
            );
            let hi = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_unpackhi_epi8(a, zero), _mm256_unpackhi_epi8(b, zero)),
                _mm256_add_epi16(_mm256_unpackhi_epi8(c, zero), _mm256_unpackhi_epi8(d, zero)),
            );
            let lo = _mm256_srli_epi16(_mm256_add_epi16(lo, one), 2);
            let hi = _mm256_srli_epi16(_mm256_add_epi16(hi, one), 2);
            let mut r = _mm256_packus_epi16(lo, hi);
            if avg {
                r = _mm256_avg_epu8(r, _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i));
            }
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        while i < n {
            let sum = *row0.get_unchecked(i) as u32
                + *row0.get_unchecked(i + 1) as u32
                + *row1.get_unchecked(i) as u32
                + *row1.get_unchecked(i + 1) as u32;
            let v = ((sum + 1) >> 2) as u8;
            *dst.get_unchecked_mut(i) = if avg {
                pavgb(v, *dst.get_unchecked(i))
            } else {
                v
            };
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_no_rnd_pixels_xy2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    // SAFETY: caller guarantees AVX2 and row0.len() == row1.len() ==
    // dst.len() + 1; see `no_rnd_xy2_avx2`.
    unsafe { no_rnd_xy2_avx2(row0, row1, dst, false) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_no_rnd_pixels_xy2_avx2(row0: &[u8], row1: &[u8], dst: &mut [u8]) {
    // SAFETY: caller guarantees AVX2 and row0.len() == row1.len() ==
    // dst.len() + 1; see `no_rnd_xy2_avx2`.
    unsafe { no_rnd_xy2_avx2(row0, row1, dst, true) }
}
