//! `libavutil/pixelutils.c` + `pixelutils.h` (release/9.1) port: the scalar
//! sum-of-absolute-differences (SAD) block functions and the function
//! selector.
//!
//! API mapping vs the C header:
//! * [`AvPixelutilsSadFn`] is the C `av_pixelutils_sad_fn`; the C
//!   `const uint8_t *src + ptrdiff_t stride` pair becomes
//!   `&[u8] + usize stride`. The slice starts at the first row, so only
//!   non-negative strides are representable (C also allows negative strides
//!   for bottom-up frames; callers with such a layout must pass a slice that
//!   already starts at the first row to be read).
//! * `av_pixelutils_get_sad_fn(w_bits, h_bits, aligned, log_ctx)` drops
//!   `log_ctx`: the C parameter is only used in the `!CONFIG_PIXELUTILS`
//!   build, and this port always includes the scalar implementation. `aligned`
//!   is accepted for signature fidelity and ignored: only the C reference
//!   functions exist here (the x86/arm/aarch64/... SIMD overrides are in
//!   `pixelutils.asm`/`*_init.c`, separate registry entries). SAD is exact
//!   integer arithmetic, so the SIMD kernels return the same values anyway.
//!
//! The `sad_wxh` loop and the five `block_sad_NxN_c` wrappers are literal
//! ports. Like C, the functions read `h` rows of `stride` bytes starting at
//! the slice; a too-short slice panics instead of overreading.

/// `av_pixelutils_sad_fn`: SAD of a `w x h` block read from two strided
/// planes.
pub type AvPixelutilsSadFn = fn(&[u8], usize, &[u8], usize) -> i32;

/// `sad_wxh()`: sum of absolute differences over a `w`x`h` block.
#[inline]
fn sad_wxh(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize, w: usize, h: usize) -> i32 {
    let mut sum = 0i32;
    for y in 0..h {
        for x in 0..w {
            sum += (src1[y * stride1 + x] as i32 - src2[y * stride2 + x] as i32).abs();
        }
    }
    sum
}

// No `paste` dependency: spell the five wrappers out like C's
// DECLARE_BLOCK_FUNCTIONS macro does.
macro_rules! block_sad {
    ($name:ident, $size:literal) => {
        /// C `block_sad_` `$size` `x` `$size` `_c`: `sad_wxh(size, size)`.
        pub fn $name(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> i32 {
            sad_wxh(src1, stride1, src2, stride2, $size, $size)
        }
    };
}

block_sad!(block_sad_2x2_c, 2);
block_sad!(block_sad_4x4_c, 4);
block_sad!(block_sad_8x8_c, 8);
block_sad!(block_sad_16x16_c, 16);
block_sad!(block_sad_32x32_c, 32);

/// `sad_c[]`: the C reference table indexed by `w_bits - 1`.
pub const SAD_C: [AvPixelutilsSadFn; 5] = [
    block_sad_2x2_c,
    block_sad_4x4_c,
    block_sad_8x8_c,
    block_sad_16x16_c,
    block_sad_32x32_c,
];

/// `av_pixelutils_get_sad_fn()`: pick the SAD function for a
/// `(1 << w_bits) x (1 << h_bits)` block.
///
/// Returns `None` for out-of-range sizes and for non-square requests (only
/// squared SAD exists), exactly like C.
pub fn av_pixelutils_get_sad_fn(
    w_bits: i32,
    h_bits: i32,
    _aligned: i32,
) -> Option<AvPixelutilsSadFn> {
    let sad = SAD_C;
    if w_bits < 1 || w_bits as usize > sad.len() || h_bits < 1 || h_bits as usize > sad.len() {
        return None;
    }
    if w_bits != h_bits {
        // only squared sad for now
        return None;
    }
    Some(sad[w_bits as usize - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_bounds() {
        assert!(av_pixelutils_get_sad_fn(0, 1, 0).is_none());
        assert!(av_pixelutils_get_sad_fn(1, 0, 0).is_none());
        assert!(av_pixelutils_get_sad_fn(6, 6, 0).is_none());
        assert!(av_pixelutils_get_sad_fn(2, 3, 0).is_none());
        for n in 1..=5 {
            let f = av_pixelutils_get_sad_fn(n, n, 2).expect("sad fn");
            assert_eq!(f as usize, SAD_C[n as usize - 1] as usize);
        }
    }

    #[test]
    fn sad_matches_naive() {
        let a: Vec<u8> = (0..64u32).map(|i| (i * 37 % 251) as u8).collect();
        let b: Vec<u8> = (0..64u32).map(|i| (i * 91 % 253) as u8).collect();
        let mut naive = 0i32;
        for y in 0..8 {
            for x in 0..8 {
                naive += (a[y * 8 + x] as i32 - b[y * 8 + x] as i32).abs();
            }
        }
        assert_eq!(block_sad_8x8_c(&a, 8, &b, 8), naive);
        assert_eq!(block_sad_8x8_c(&a, 8, &a, 8), 0);
    }
}
