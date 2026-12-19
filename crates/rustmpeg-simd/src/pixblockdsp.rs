//! Pixel-block preparation from `libavcodec/x86/pixblockdsp.asm`
//! (release/9.1).
//!
//! - `get_pixels` ← `ff_get_pixels_sse2`: zero-extend an 8x8 byte block
//!   into 64 `i16` coefficients (`movh` + `punpcklbw` with zero).
//! - `diff_pixels` ← `ff_diff_pixels_sse2`: subtract two 8x8 byte blocks
//!   into 64 `i16` coefficients (`punpcklbw` both, `psubw`); the signed
//!   difference fits exactly in `i16` (`-255..=255`).
//!
//! Both are pure integer data movement, so every path is bit-exact with
//! the C references in `libavcodec/pixblockdsp.c`.
//!
//! Slice contract: `block` holds 64 coefficients; the source planes cover
//! `7 * stride + 8` bytes.

use crate::dispatch::has_avx2;

// ---------------------------------------------------------------- scalar

/// `get_pixels_8_c`: `block[y*8 + x] = pixels[y*stride + x]` as `i16`.
pub fn get_pixels_scalar(block: &mut [i16], pixels: &[u8], stride: usize) {
    debug_assert_eq!(block.len(), 64);
    for y in 0..8 {
        for x in 0..8 {
            block[y * 8 + x] = pixels[y * stride + x] as i16;
        }
    }
}

/// `diff_pixels_c`: `block[y*8 + x] = s1[y*stride + x] - s2[y*stride + x]`.
pub fn diff_pixels_scalar(block: &mut [i16], s1: &[u8], s2: &[u8], stride: usize) {
    debug_assert_eq!(block.len(), 64);
    for y in 0..8 {
        for x in 0..8 {
            block[y * 8 + x] = s1[y * stride + x] as i16 - s2[y * stride + x] as i16;
        }
    }
}

// ---------------------------------------------------------------- public dispatch

/// 8x8 bytes to `i16` coefficients: AVX2 when available, else scalar.
pub fn get_pixels(block: &mut [i16], pixels: &[u8], stride: usize) {
    debug_assert_eq!(block.len(), 64);
    debug_assert!(pixels.len() >= 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && pixels.len() >= 7 * stride + 8 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // length checks guarantee every 8-byte row load is in bounds
            // and block has room for all 64 coefficients.
            unsafe { get_pixels_avx2(block, pixels, stride) };
            return;
        }
    }
    get_pixels_scalar(block, pixels, stride);
}

/// 8x8 block difference into `i16`: AVX2 when available, else scalar.
pub fn diff_pixels(block: &mut [i16], s1: &[u8], s2: &[u8], stride: usize) {
    debug_assert_eq!(block.len(), 64);
    debug_assert!(s1.len() >= 7 * stride + 8);
    debug_assert!(s2.len() >= 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && s1.len() >= 7 * stride + 8
            && s2.len() >= 7 * stride + 8
        {
            // SAFETY: feature checks as in `get_pixels`; both length checks
            // guarantee every 8-byte row load is in bounds and block has
            // room for all 64 coefficients.
            unsafe { diff_pixels_avx2(block, s1, s2, stride) };
            return;
        }
    }
    diff_pixels_scalar(block, s1, s2, stride);
}

// ---------------------------------------------------------------- AVX2

/// Load two 8-byte rows into one 128-bit register (row `y` low, row `y+1`
/// high), matching the asm's two `movq` halves.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn load_2_rows(p: *const u8, stride: usize) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 8 valid bytes at `p` and `p + stride`.
    unsafe {
        let a = _mm_loadl_epi64(p as *const __m128i);
        let b = _mm_loadl_epi64(p.add(stride) as *const __m128i);
        _mm_unpacklo_epi64(a, b)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn get_pixels_avx2(block: &mut [i16], pixels: &[u8], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that `pixels` covers
    // 7*stride + 8 bytes; `block` has 64 coefficients. Each iteration loads
    // rows y and y+1 (y <= 6) and stores 16 coefficients at y*8.
    unsafe {
        let p = pixels.as_ptr();
        let b = block.as_mut_ptr();
        let mut y = 0usize;
        while y < 8 {
            let rows = load_2_rows(p.add(y * stride), stride);
            let v = _mm256_cvtepu8_epi16(rows);
            _mm256_storeu_si256(b.add(y * 8) as *mut __m256i, v);
            y += 2;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_pixels_avx2(block: &mut [i16], s1: &[u8], s2: &[u8], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both planes cover
    // 7*stride + 8 bytes; `block` has 64 coefficients. Each iteration
    // loads rows y and y+1 (y <= 6) from both planes and stores 16
    // coefficients at y*8.
    unsafe {
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let b = block.as_mut_ptr();
        let mut y = 0usize;
        while y < 8 {
            let a = _mm256_cvtepu8_epi16(load_2_rows(p1.add(y * stride), stride));
            let c = _mm256_cvtepu8_epi16(load_2_rows(p2.add(y * stride), stride));
            let d = _mm256_sub_epi16(a, c);
            _mm256_storeu_si256(b.add(y * 8) as *mut __m256i, d);
            y += 2;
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
    fn pixels_match_scalar() {
        for stride in [8usize, 9, 16, 31] {
            let src = pattern(7 * stride + 8, 5);
            let src2 = pattern(7 * stride + 8, 9);
            let mut a = [0i16; 64];
            let mut b = [0i16; 64];
            get_pixels_scalar(&mut a, &src, stride);
            get_pixels(&mut b, &src, stride);
            assert_eq!(a, b, "get stride={stride}");
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x, y, "get i={i}");
                assert_eq!(x as usize, src[(i / 8) * stride + i % 8] as usize);
            }

            let mut a = [0i16; 64];
            let mut b = [0i16; 64];
            diff_pixels_scalar(&mut a, &src, &src2, stride);
            diff_pixels(&mut b, &src, &src2, stride);
            assert_eq!(a, b, "diff stride={stride}");
            for (i, &x) in a.iter().enumerate() {
                assert_eq!(
                    x as i32,
                    src[(i / 8) * stride + i % 8] as i32 - src2[(i / 8) * stride + i % 8] as i32
                );
            }
        }
    }
}
