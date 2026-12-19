//! Block sum-of-absolute-differences kernels from
//! `libavutil/x86/pixelutils.asm` (release/9.1).
//!
//! Translated from the strided block SAD functions:
//! - `ff_pixelutils_sad_8x8_<opt>` ← `pixelutils_sad_8x8` (`SAD_XMM_8x2`)
//! - `ff_pixelutils_sad_16x16_<opt>` ← `pixelutils_sad_16x16`
//! - `ff_pixelutils_sad_32x32_<opt>` ← `pixelutils_sad_32x32` (`PROCESS_SAD_32x4`)
//!
//! Each reads an `w`x`h` block from two independently strided planes and
//! returns `sum |src1[y][x] - src2[y][x]|`. The asm accumulates `psadbw`
//! results and returns an `int`; here the accumulator is `u64` like the
//! other SAD kernels in this crate (the asm value is non-negative and at
//! most `w*h*255`, so the two representations agree exactly).
//!
//! Slice contract (same as `rustmpeg_util::pixelutils`): `src.len()` must
//! cover `(h - 1) * stride + w` bytes; a too-short slice panics, it never
//! over-reads.

use crate::dispatch::has_avx2;

// ---------------------------------------------------------------- scalar

/// `sad_wxh()`: SAD over a `w`x`h` block read with independent strides.
pub fn sad_block_scalar(
    src1: &[u8],
    stride1: usize,
    src2: &[u8],
    stride2: usize,
    w: usize,
    h: usize,
) -> u64 {
    let mut acc = 0u64;
    for y in 0..h {
        let row1 = &src1[y * stride1..y * stride1 + w];
        let row2 = &src2[y * stride2..y * stride2 + w];
        for (&x, &z) in row1.iter().zip(row2.iter()) {
            acc += x.abs_diff(z) as u64;
        }
    }
    acc
}

/// `ff_pixelutils_sad_8x8` scalar reference.
pub fn sad_8x8_scalar(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    sad_block_scalar(src1, stride1, src2, stride2, 8, 8)
}

/// `ff_pixelutils_sad_16x16` scalar reference.
pub fn sad_16x16_scalar(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    sad_block_scalar(src1, stride1, src2, stride2, 16, 16)
}

/// `ff_pixelutils_sad_32x32` scalar reference.
pub fn sad_32x32_scalar(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    sad_block_scalar(src1, stride1, src2, stride2, 32, 32)
}

// ---------------------------------------------------------------- public dispatch

/// 8x8 block SAD: AVX2 when available, else scalar.
pub fn sad_8x8(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    debug_assert!(src1.len() >= 7 * stride1 + 8);
    debug_assert!(src2.len() >= 7 * stride2 + 8);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && src1.len() >= 7 * stride1 + 8
            && src2.len() >= 7 * stride2 + 8
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit; the
            // length checks guarantee every row load is in bounds.
            return unsafe { sad_8x8_avx2(src1, stride1, src2, stride2) };
        }
    }
    sad_8x8_scalar(src1, stride1, src2, stride2)
}

/// 16x16 block SAD: AVX2 when available, else scalar.
pub fn sad_16x16(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    debug_assert!(src1.len() >= 15 * stride1 + 16);
    debug_assert!(src2.len() >= 15 * stride2 + 16);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && src1.len() >= 15 * stride1 + 16
            && src2.len() >= 15 * stride2 + 16
        {
            // SAFETY: feature checks as in `sad_8x8`; the length checks
            // guarantee every 16-byte row load is in bounds.
            return unsafe { sad_16x16_avx2(src1, stride1, src2, stride2) };
        }
    }
    sad_16x16_scalar(src1, stride1, src2, stride2)
}

/// 32x32 block SAD: AVX2 when available, else scalar.
pub fn sad_32x32(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    debug_assert!(src1.len() >= 31 * stride1 + 32);
    debug_assert!(src2.len() >= 31 * stride2 + 32);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && src1.len() >= 31 * stride1 + 32
            && src2.len() >= 31 * stride2 + 32
        {
            // SAFETY: feature checks as in `sad_8x8`; the length checks
            // guarantee every 32-byte row load is in bounds.
            return unsafe { sad_32x32_avx2(src1, stride1, src2, stride2) };
        }
    }
    sad_32x32_scalar(src1, stride1, src2, stride2)
}

// ---------------------------------------------------------------- AVX2

/// Horizontal sum of the four `u64` lanes of `psadbw` accumulators.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_u64_256(v: core::arch::x86_64::__m256i) -> u64 {
    use core::arch::x86_64::*;
    // The target feature makes the intrinsic calls safe; the shuffles only
    // mix lanes of `v`.
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi64(lo, hi); // [t0+t2, t1+t3]
    let s = _mm_add_epi64(s, _mm_shuffle_epi32::<0b01_00_11_10>(s)); // low lane = total
    _mm_cvtsi128_si64(s) as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sad_8x8_avx2(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both slices cover
    // 7*stride + 8 bytes. Each `read_unaligned::<u64>` touches 8 bytes at
    // y*stride for y < 8, i.e. at most 7*stride + 8, which is in bounds.
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut y = 0usize;
        while y < 8 {
            let mut a = [0u64; 4];
            let mut b = [0u64; 4];
            for k in 0..4 {
                let off1 = (y + k) * stride1;
                let off2 = (y + k) * stride2;
                a[k] = (src1.as_ptr().add(off1) as *const u64).read_unaligned();
                b[k] = (src2.as_ptr().add(off2) as *const u64).read_unaligned();
            }
            // psadbw sees each 8-byte row in its own u64 lane.
            let va = _mm256_set_epi64x(a[3] as i64, a[2] as i64, a[1] as i64, a[0] as i64);
            let vb = _mm256_set_epi64x(b[3] as i64, b[2] as i64, b[1] as i64, b[0] as i64);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
            y += 4;
        }
        hsum_u64_256(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sad_16x16_avx2(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both slices cover
    // 15*stride + 16 bytes. The 16-byte loads at y*stride for y < 16 stay
    // within 15*stride + 16.
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut y = 0usize;
        while y < 16 {
            // Two rows per 256-bit vector; psadbw then gives two u64 lanes
            // per row, exactly like the asm's 16-byte `psadbw` pairs.
            let a0 = _mm_loadu_si128(src1.as_ptr().add(y * stride1) as *const __m128i);
            let a1 = _mm_loadu_si128(src1.as_ptr().add((y + 1) * stride1) as *const __m128i);
            let b0 = _mm_loadu_si128(src2.as_ptr().add(y * stride2) as *const __m128i);
            let b1 = _mm_loadu_si128(src2.as_ptr().add((y + 1) * stride2) as *const __m128i);
            let va = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a0), a1);
            let vb = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b0), b1);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
            y += 2;
        }
        hsum_u64_256(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sad_32x32_avx2(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both slices cover
    // 31*stride + 32 bytes. The 32-byte loads at y*stride for y < 32 stay
    // within 31*stride + 32.
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut y = 0usize;
        while y < 32 {
            let a = _mm256_loadu_si256(src1.as_ptr().add(y * stride1) as *const __m256i);
            let b = _mm256_loadu_si256(src2.as_ptr().add(y * stride2) as *const __m256i);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(a, b));
            y += 1;
        }
        hsum_u64_256(acc)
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
    fn block_sad_matches_scalar() {
        for (w, h) in [(8usize, 8usize), (16, 16), (32, 32)] {
            for stride in [w, w + 1, w + 7, w + 32] {
                let n = (h - 1) * stride + w;
                let a = pattern(n, 3);
                let b = pattern(n, 5);
                let expect = sad_block_scalar(&a, stride, &b, stride, w, h);
                let got = match w {
                    8 => sad_8x8(&a, stride, &b, stride),
                    16 => sad_16x16(&a, stride, &b, stride),
                    _ => sad_32x32(&a, stride, &b, stride),
                };
                assert_eq!(got, expect, "w={w} stride={stride}");
            }
        }
        assert_eq!(sad_8x8(&[255u8; 64], 8, &[0u8; 64], 8), 64 * 255);
    }
}
