//! Lossless-audio DSP kernels from `libavcodec/x86/lossless_audiodsp.asm`
//! (release/9.1).
//!
//! Ported kernels (registered by `ff_llauddsp_init_x86()` in
//! `libavcodec/x86/lossless_audiodsp_init.c`):
//!
//! - `scalarproduct_and_madd_int16` ←
//!   `ff_scalarproduct_and_madd_int16_{sse2,ssse3}`: for `i < order`,
//!   accumulates `res += v1[i] * v2[i]` (wrapping 32-bit) and updates
//!   `v1[i] += mul * v3[i]` (wrapping 16-bit).  The product uses the *old*
//!   `v1[i]` before the update.  C reference
//!   `scalarproduct_and_madd_int16_c` in `libavcodec/lossless_audiodsp.c`.
//! - `scalarproduct_and_madd_int32` ←
//!   `ff_scalarproduct_and_madd_int32_sse4`: same, but `v2` is `int32_t`
//!   (`pmulld` of sign-extended `v1` with `v2`).  C reference
//!   `scalarproduct_and_madd_int32_c`.
//!
//! Bit-exactness notes / traps:
//! - The C reference is written as a `do { ... } while (order -= 2)` pair
//!   loop and uses `unsigned res` (int16) or `int res` with a
//!   `(uint32_t)` cast (int32); both wrap modulo 2^32.  The SIMD asm
//!   accumulates `paddd`/`pmaddwd` lanes modulo 2^32 and horizontally sums
//!   them, identical to `res as i32`.
//! - `*v1++ += mul * *v3++` stores an `int16_t`: the asm computes
//!   `pmullw` with the low 16 bits of `mul` and `paddw`, i.e. the low 16
//!   bits of the product.  The scalar reference here uses the same
//!   `(mul as i16).wrapping_mul(v3[i])` arithmetic so there is no Rust
//!   intermediate overflow for extreme `mul` values and it matches asm
//!   bit-for-bit.
//! - The asm processes fixed chunks per iteration: the int16 SSE2 path
//!   consumes 16 `int16_t` per loop (`order` must be a positive multiple of
//!   16), and the int32 SSE4 path consumes 8 elements per loop (`order`
//!   must be a positive multiple of 8).  This port dispatches AVX2 only for
//!   those exact chunk multiples and uses the scalar reference for every
//!   other even `order` (the asm has no tail loop and would overrun).
//! - All vector loads/stores are unaligned, so `v1`/`v2`/`v3` slices may
//!   start at any 2-byte alignment (the asm's `mova` on `v1` is more
//!   restrictive but produces identical bytes).

use crate::dispatch::has_avx2;

// ---------------------------------------------------------------- scalar

/// `scalarproduct_and_madd_int16_c` (wrapping 32-bit accumulator and
/// wrapping 16-bit update).
pub fn scalarproduct_and_madd_int16_scalar(
    v1: &mut [i16],
    v2: &[i16],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    debug_assert!(v1.len() >= order);
    debug_assert!(v2.len() >= order);
    debug_assert!(v3.len() >= order);
    let mul16 = mul as i16;
    let mut res: u32 = 0;
    for i in 0..order {
        res = res.wrapping_add((v1[i] as i32 * v2[i] as i32) as u32);
        v1[i] = v1[i].wrapping_add(mul16.wrapping_mul(v3[i]));
    }
    res as i32
}

/// `scalarproduct_and_madd_int32_c` (wrapping 32-bit accumulator and
/// wrapping 16-bit update).
pub fn scalarproduct_and_madd_int32_scalar(
    v1: &mut [i16],
    v2: &[i32],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    debug_assert!(v1.len() >= order);
    debug_assert!(v2.len() >= order);
    debug_assert!(v3.len() >= order);
    let mul16 = mul as i16;
    let mut res: u32 = 0;
    for i in 0..order {
        res = res.wrapping_add((v1[i] as i32).wrapping_mul(v2[i]) as u32);
        v1[i] = v1[i].wrapping_add(mul16.wrapping_mul(v3[i]));
    }
    res as i32
}

// ---------------------------------------------------------------- public dispatch

/// `scalarproduct_and_madd_int16`: AVX2 when available and `order` is a
/// positive multiple of 16, else the C scalar reference.
pub fn scalarproduct_and_madd_int16(
    v1: &mut [i16],
    v2: &[i16],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    debug_assert!(v1.len() >= order);
    debug_assert!(v2.len() >= order);
    debug_assert!(v3.len() >= order);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && order > 0
            && order % 16 == 0
            && v1.len() >= order
            && v2.len() >= order
            && v3.len() >= order
        {
            // SAFETY: the feature checks guard AVX2 execution; order is a
            // positive multiple of 16 and every slice has at least `order`
            // elements, so each 32-byte load/store in the loop is in bounds.
            return unsafe { scalarproduct_and_madd_int16_avx2(v1, v2, v3, order, mul) };
        }
    }
    scalarproduct_and_madd_int16_scalar(v1, v2, v3, order, mul)
}

/// `scalarproduct_and_madd_int32`: AVX2 when available and `order` is a
/// positive multiple of 8, else the C scalar reference.
pub fn scalarproduct_and_madd_int32(
    v1: &mut [i16],
    v2: &[i32],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    debug_assert!(v1.len() >= order);
    debug_assert!(v2.len() >= order);
    debug_assert!(v3.len() >= order);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && order > 0
            && order % 8 == 0
            && v1.len() >= order
            && v2.len() >= order
            && v3.len() >= order
        {
            // SAFETY: the feature checks guard AVX2 execution; order is a
            // positive multiple of 8 and every slice has at least `order`
            // elements, so each 16-byte v1/v3 and 32-byte v2 access in the
            // loop is in bounds.
            return unsafe { scalarproduct_and_madd_int32_avx2(v1, v2, v3, order, mul) };
        }
    }
    scalarproduct_and_madd_int32_scalar(v1, v2, v3, order, mul)
}

// ---------------------------------------------------------------- AVX2

/// Horizontal wrapping sum of eight `i32` lanes to a scalar `i32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi32_avx2(v: core::arch::x86_64::__m256i) -> i32 {
    use core::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let mut s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
    s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
    _mm_cvtsi128_si32(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scalarproduct_and_madd_int16_avx2(
    v1: &mut [i16],
    v2: &[i16],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, order > 0, order % 16 == 0 and slice
    // lengths >= order.  Each iteration reads/writes 16 i16 (32 bytes) at
    // offset i < order, staying inside all slices.
    unsafe {
        let mul16 = _mm256_set1_epi16(mul as i16);
        let mut acc = _mm256_setzero_si256();
        let p1 = v1.as_mut_ptr();
        let p2 = v2.as_ptr();
        let p3 = v3.as_ptr();
        let mut i = 0usize;
        while i < order {
            let a = _mm256_loadu_si256(p1.add(i) as *const __m256i);
            let b = _mm256_loadu_si256(p2.add(i) as *const __m256i);
            let c = _mm256_loadu_si256(p3.add(i) as *const __m256i);
            // pmaddwd: 16 signed products, pairwise summed into 8 i32 lanes.
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
            let upd = _mm256_add_epi16(a, _mm256_mullo_epi16(c, mul16));
            _mm256_storeu_si256(p1.add(i) as *mut __m256i, upd);
            i += 16;
        }
        hsum_epi32_avx2(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scalarproduct_and_madd_int32_avx2(
    v1: &mut [i16],
    v2: &[i32],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, order > 0, order % 8 == 0 and slice
    // lengths >= order.  Each iteration reads 8 i16 (16 bytes) of v1/v3 and
    // 8 i32 (32 bytes) of v2, and writes 8 i16 (16 bytes) to v1 at offset
    // i < order, staying inside all slices.
    unsafe {
        let mul16 = _mm_set1_epi16(mul as i16);
        let mut acc = _mm256_setzero_si256();
        let p1 = v1.as_mut_ptr();
        let p2 = v2.as_ptr();
        let p3 = v3.as_ptr();
        let mut i = 0usize;
        while i < order {
            let a16 = _mm_loadu_si128(p1.add(i) as *const __m128i);
            let a32 = _mm256_cvtepi16_epi32(a16);
            let b32 = _mm256_loadu_si256(p2.add(i) as *const __m256i);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(a32, b32));
            let c16 = _mm_loadu_si128(p3.add(i) as *const __m128i);
            let upd = _mm_add_epi16(a16, _mm_mullo_epi16(c16, mul16));
            _mm_storeu_si128(p1.add(i) as *mut __m128i, upd);
            i += 8;
        }
        hsum_epi32_avx2(acc)
    }
}
