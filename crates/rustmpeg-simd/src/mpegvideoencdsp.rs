//! MPEG encoder pixel statistics from
//! `libavcodec/x86/mpegvideoencdsp.asm` (release/9.1).
//!
//! - `pix_sum` ← `PIX_SUM16` (`ff_pix_sum16_sse2`), C reference
//!   `pix_sum_c` in `libavcodec/mpegvideoencdsp.c`: sum of the 16x16 byte
//!   block `sum_{y<16} sum_{x<16} pix[y*line_size + x]`.
//! - `pix_norm1` ← `PIX_NORM1` (`ff_pix_norm1_sse2`), C reference
//!   `pix_norm1_c`: sum of squares of the same 16x16 block,
//!   `sum_{y<16} sum_{x<16} pix[y*line_size + x]^2`.
//!
//! Both are exact integer kernels: `pix_sum` is at most 16*16*255 = 65280
//! and `pix_norm1` at most 16*16*255^2 = 16646400, both fitting the C `int`
//! return value; this port returns them as `u64` like the other reduction
//! kernels in the crate.
//!
//! Slice contract: `pix` must cover `15 * line_size + 16` bytes (the
//! caller's 16x16 block). `line_size` is non-negative here (upstream takes
//! a `ptrdiff_t`).

use crate::dispatch::has_avx2;

/// True when a plane of `len` bytes covers a `w`x`h` block with `stride`
/// bytes between rows (checked arithmetic: an overflowing request can
/// never be covered).
#[inline]
fn covers_plane(len: usize, stride: usize, w: usize, h: usize) -> bool {
    match h {
        0 => true,
        _ => (h - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(w))
            .is_some_and(|need| len >= need),
    }
}

// ---------------------------------------------------------------- scalar

/// `pix_sum_c`: sum of the 16x16 byte block.
pub fn pix_sum_scalar(pix: &[u8], line_size: usize) -> u64 {
    debug_assert!(covers_plane(pix.len(), line_size, 16, 16));
    let mut s = 0u64;
    for y in 0..16 {
        let row = y * line_size;
        for x in 0..16 {
            s = s.wrapping_add(pix[row + x] as u64);
        }
    }
    s
}

/// `pix_norm1_c`: sum of squares of the 16x16 byte block.
pub fn pix_norm1_scalar(pix: &[u8], line_size: usize) -> u64 {
    debug_assert!(covers_plane(pix.len(), line_size, 16, 16));
    let mut s = 0u64;
    for y in 0..16 {
        let row = y * line_size;
        for x in 0..16 {
            let v = pix[row + x] as i32;
            s = s.wrapping_add((v * v) as u64);
        }
    }
    s
}

// ---------------------------------------------------------------- public dispatch

/// 16x16 pixel sum (`ff_pix_sum16_sse2`): AVX2 when available, else scalar.
///
/// `pix` must cover `15 * line_size + 16` bytes.
pub fn pix_sum(pix: &[u8], line_size: usize) -> u64 {
    debug_assert!(covers_plane(pix.len(), line_size, 16, 16));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && covers_plane(pix.len(), line_size, 16, 16)
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // covers_plane() guarantees every 16-byte row load is in bounds.
            return unsafe { pix_sum_avx2(pix, line_size) };
        }
    }
    pix_sum_scalar(pix, line_size)
}

/// 16x16 sum of squares (`ff_pix_norm1_sse2`): AVX2 when available, else
/// scalar.
///
/// `pix` must cover `15 * line_size + 16` bytes.
pub fn pix_norm1(pix: &[u8], line_size: usize) -> u64 {
    debug_assert!(covers_plane(pix.len(), line_size, 16, 16));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && covers_plane(pix.len(), line_size, 16, 16)
        {
            // SAFETY: feature checks as in `pix_sum`; covers_plane()
            // guarantees every 16-byte row load is in bounds.
            return unsafe { pix_norm1_avx2(pix, line_size) };
        }
    }
    pix_norm1_scalar(pix, line_size)
}

// ---------------------------------------------------------------- AVX2

/// Horizontal sum of the four `u64` lanes of a `psadbw` accumulator.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_u64_256(v: core::arch::x86_64::__m256i) -> u64 {
    use core::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi64(lo, hi); // [t0+t2, t1+t3]
    let s = _mm_add_epi64(s, _mm_shuffle_epi32::<0b01_00_11_10>(s)); // low lane = total
    _mm_cvtsi128_si64(s) as u64
}

/// Horizontal sum of the eight `i32` lanes of an accumulator.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_256(v: core::arch::x86_64::__m256i) -> u64 {
    use core::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
    _mm_cvtsi128_si32(s) as u32 as u64
}

/// `PIX_SUM16`: two rows per 256-bit `psadbw`, accumulated in `u64` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pix_sum_avx2(pix: &[u8], line_size: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that `pix` covers
    // 15 * line_size + 16 bytes. Each iteration reads 16 bytes from rows y
    // and y + 1 for even y < 16, both inside the block.
    unsafe {
        let p = pix.as_ptr();
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        let mut y = 0usize;
        while y < 16 {
            let a = _mm_loadu_si128(p.add(y * line_size) as *const __m128i);
            let b = _mm_loadu_si128(p.add((y + 1) * line_size) as *const __m128i);
            let v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b);
            // psadbw against zero: per-8-byte sums widened to u64 lanes.
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, zero));
            y += 2;
        }
        hsum_u64_256(acc)
    }
}

/// `PIX_NORM1`: one 16-byte row per 256-bit vector, zero-extended to
/// 16-bit words, `pmaddwd` squares, accumulated in `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pix_norm1_avx2(pix: &[u8], line_size: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that `pix` covers
    // 15 * line_size + 16 bytes. Each iteration reads exactly 16 bytes of
    // row y (y < 16), all inside the block.
    unsafe {
        let p = pix.as_ptr();
        let mut acc = _mm256_setzero_si256();
        let mut y = 0usize;
        while y < 16 {
            let row = _mm_loadu_si128(p.add(y * line_size) as *const __m128i);
            let w = _mm256_cvtepu8_epi16(row);
            // pmaddwd(w, w): pairwise sums of squares (<= 2 * 65025) in
            // i32 lanes; the 16-row total (<= 16646400) cannot overflow.
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w, w));
            y += 1;
        }
        hsum_i32_256(acc)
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
    fn pix_stats_match_scalar() {
        for stride in [16usize, 17, 23, 32, 63] {
            let len = 15 * stride + 16;
            for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
                let src = pattern(len, seed);
                assert_eq!(
                    pix_sum(&src, stride),
                    pix_sum_scalar(&src, stride),
                    "sum stride={stride} seed={seed}"
                );
                assert_eq!(
                    pix_norm1(&src, stride),
                    pix_norm1_scalar(&src, stride),
                    "norm1 stride={stride} seed={seed}"
                );
            }
        }
    }

    #[test]
    fn pix_stats_extremes() {
        let zeros = vec![0u8; 16 * 16];
        assert_eq!(pix_sum(&zeros, 16), 0);
        assert_eq!(pix_norm1(&zeros, 16), 0);
        let ones = vec![1u8; 16 * 16];
        assert_eq!(pix_sum(&ones, 16), 256);
        assert_eq!(pix_norm1(&ones, 16), 256);
        let maxs = vec![255u8; 16 * 16];
        assert_eq!(pix_sum(&maxs, 16), 256 * 255);
        assert_eq!(pix_norm1(&maxs, 16), 256 * 255 * 255);
    }
}
