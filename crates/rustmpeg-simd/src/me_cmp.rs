//! Motion-estimation metrics from `libavcodec/x86/me_cmp.asm`.
//!
//! Translated from the `SAD_X2`, `SAD_Y2` and `SAD_XY2` macros
//! (`ff_sad{8,16}_{x2,y2,xy2}`, SSE2 upstream; the AVX2 paths here process
//! 32 bytes per iteration with the same `pavgb` / unpack / `psadbw`
//! semantics):
//!
//! - `sad_x2(a, b) = sum_i |a[i] - pavgb(b[i], b[i+1])|`
//! - `sad_y2(a, b0, b1) = sum_i |a[i] - pavgb(b0[i], b1[i])|`
//! - `sad_xy2(a, r0, r1) = sum_i |a[i] - ((r0[i] + r0[i+1] + r1[i] + r1[i+1] + 2) >> 2)|`
//!
//! i.e. the sum of absolute differences between `a` and the horizontally /
//! vertically / 2-D half-pel interpolated reference row, accumulated in
//! `u64` like the C caller's `unsigned` accumulator (`psadbw` produces the
//! per-8-byte sums; the asm adds them with 16-bit `paddw`, this port keeps
//! the exact 64-bit sum the C function returns for all block heights).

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

/// `ff_sad{8,16}_y2`: SAD against the vertically interpolated row.
/// All three slices have the same length.
pub fn sad_y2_scalar(a: &[u8], b0: &[u8], b1: &[u8]) -> u64 {
    debug_assert_eq!(b0.len(), a.len());
    debug_assert_eq!(b1.len(), a.len());
    let mut acc = 0u64;
    for i in 0..a.len() {
        let interp = pavgb(b0[i], b1[i]);
        acc = acc.wrapping_add(a[i].abs_diff(interp) as u64);
    }
    acc
}

/// `ff_sad{8,16}_xy2`: SAD against the 2-D interpolated row
/// `(r0[i] + r0[i+1] + r1[i] + r1[i+1] + 2) >> 2`.
/// `row0.len()` and `row1.len()` must be `a.len() + 1`.
pub fn sad_xy2_scalar(a: &[u8], row0: &[u8], row1: &[u8]) -> u64 {
    debug_assert_eq!(row0.len(), a.len() + 1);
    debug_assert_eq!(row1.len(), a.len() + 1);
    let mut acc = 0u64;
    for i in 0..a.len() {
        let sum = row0[i] as u32 + row0[i + 1] as u32 + row1[i] as u32 + row1[i + 1] as u32;
        let interp = ((sum + 2) >> 2) as u8;
        acc = acc.wrapping_add(a[i].abs_diff(interp) as u64);
    }
    acc
}

/// `ff_vsad_intra{8,16}`: vertical intra SAD,
/// `sum_{y=0}^{h-2} sum_x |src[y][x] - src[y+1][x]|`, reading `w` samples per
/// row with `stride` bytes between rows.
///
/// Upstream only calls this with even `h` (8/16); any `h >= 1` is accepted
/// here and for even `h` the result is identical to the asm's. The asm
/// accumulates in 16-bit lanes, which cannot overflow for an 8x8 or 16x16
/// block (max 61200); this port keeps the exact `u64` sum for all sizes.
///
/// `src.len()` must cover `(h - 1) * stride + w` bytes.
pub fn vsad_intra_scalar(src: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    let mut acc = 0u64;
    for y in 0..h.saturating_sub(1) {
        let row0 = &src[y * stride..y * stride + w];
        let row1 = &src[(y + 1) * stride..(y + 1) * stride + w];
        for (&a, &b) in row0.iter().zip(row1.iter()) {
            acc = acc.wrapping_add(a.abs_diff(b) as u64);
        }
    }
    acc
}

/// `pix_abs{8,16}_c` (the `SAD` macro's C target): block SAD,
/// `sum_{y<h} sum_x |src1[y][x] - src2[y][x]|`, both planes read with the
/// same `stride`.
///
/// The asm accumulates `psadbw` results in 16-bit lanes and returns an
/// `int`; an 8x8 or 16x16 block is at most 65280, so the exact `u64` sum
/// kept here agrees with the C return value for every upstream size.
/// Upstream assumes an even `h` (its loop walks two rows per iteration);
/// any `h` is accepted here and for even `h` the result is identical.
///
/// Both slices must cover `(h - 1) * stride + w` bytes (`0` when `h == 0`).
pub fn block_sad_scalar(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    let mut acc = 0u64;
    for y in 0..h {
        for x in 0..w {
            acc = acc.wrapping_add(src1[y * stride + x].abs_diff(src2[y * stride + x]) as u64);
        }
    }
    acc
}

/// `sse{4,8,16}_c` (the `SUM_SQUARED_ERRORS` macro's C target): block sum of
/// squared errors, `sum_{y<h} sum_x (src1[y][x] - src2[y][x])^2`, both planes
/// read with the same `stride`.
///
/// The asm accumulates in 32-bit lanes and returns an `int`; an 8x8 or
/// 16x16 block is at most 16646400, so the exact `u64` sum kept here agrees
/// with the C return value for every upstream size. Upstream assumes an
/// even `h`; any `h` is accepted here and for even `h` the result is
/// identical.
///
/// Both slices must cover `(h - 1) * stride + w` bytes (`0` when `h == 0`).
pub fn block_sse_scalar(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    let mut acc = 0u64;
    for y in 0..h {
        for x in 0..w {
            let d = src1[y * stride + x] as i32 - src2[y * stride + x] as i32;
            acc = acc.wrapping_add((d * d) as u64);
        }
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

/// SAD against a vertically half-pel interpolated row: AVX2 when
/// available, else scalar.
pub fn sad_y2(a: &[u8], b0: &[u8], b1: &[u8]) -> u64 {
    debug_assert_eq!(b0.len(), a.len());
    debug_assert_eq!(b1.len(), a.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && a.len() >= 32 {
            // SAFETY: feature checks as in `sad_x2`; all three slices are
            // equal-length and valid.
            return unsafe { sad_y2_avx2(a, b0, b1) };
        }
    }
    sad_y2_scalar(a, b0, b1)
}

/// SAD against a 2-D half-pel interpolated row: AVX2 when available, else
/// scalar.
pub fn sad_xy2(a: &[u8], row0: &[u8], row1: &[u8]) -> u64 {
    debug_assert_eq!(row0.len(), a.len() + 1);
    debug_assert_eq!(row1.len(), a.len() + 1);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && a.len() >= 32 {
            // SAFETY: feature checks as in `sad_x2`; both source rows are
            // a.len() + 1 bytes and the destination length is a.len().
            return unsafe { sad_xy2_avx2(a, row0, row1) };
        }
    }
    sad_xy2_scalar(a, row0, row1)
}

/// True when a plane of `len` bytes covers a `w`x`h` block with `stride`
/// bytes between rows (checked arithmetic: an overflowing request can
/// never be covered).
#[inline]
fn covers_block(len: usize, stride: usize, w: usize, h: usize) -> bool {
    match h {
        0 => true,
        _ => (h - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(w))
            .is_some_and(|need| len >= need),
    }
}

/// Vertical intra SAD (`ff_vsad_intra{8,16}`): AVX2 when available, else
/// scalar.
pub fn vsad_intra(src: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    debug_assert!(covers_block(src.len(), stride, w, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && w >= 16
            && covers_block(src.len(), stride, w, h)
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // covers_block() guarantees every row load is in bounds.
            return unsafe { vsad_intra_avx2(src, stride, w, h) };
        }
    }
    vsad_intra_scalar(src, stride, w, h)
}

/// Block SAD (`ff_sad{8,16}{,u}_sse2`): AVX2 when available, else scalar.
pub fn block_sad(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    debug_assert!(covers_block(src1.len(), stride, w, h));
    debug_assert!(covers_block(src2.len(), stride, w, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && w >= 8
            && covers_block(src1.len(), stride, w, h)
            && covers_block(src2.len(), stride, w, h)
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // covers_block() guarantees every row load of both planes is
            // in bounds.
            return unsafe { block_sad_avx2(src1, src2, stride, w, h) };
        }
    }
    block_sad_scalar(src1, src2, stride, w, h)
}

/// Block sum of squared errors (`ff_sse{8,16}_sse2`): AVX2 when available,
/// else scalar.
pub fn block_sse(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    debug_assert!(covers_block(src1.len(), stride, w, h));
    debug_assert!(covers_block(src2.len(), stride, w, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && w >= 8
            && covers_block(src1.len(), stride, w, h)
            && covers_block(src2.len(), stride, w, h)
        {
            // SAFETY: feature checks as in `block_sad`; both length
            // checks guarantee every row load of both planes is in bounds.
            return unsafe { block_sse_avx2(src1, src2, stride, w, h) };
        }
    }
    block_sse_scalar(src1, src2, stride, w, h)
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sad_y2_avx2(a: &[u8], b0: &[u8], b1: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and b0.len() == b1.len() == a.len().
    // 32-byte loads at `i` need i + 32 <= a.len(), which the loop bound
    // enforces; the tail indexes i < a.len() only.
    unsafe {
        let n = a.len();
        let full = n & !31usize;
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < full {
            let x = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let y0 = _mm256_loadu_si256(b0.as_ptr().add(i) as *const __m256i);
            let y1 = _mm256_loadu_si256(b1.as_ptr().add(i) as *const __m256i);
            // pavgb then psadbw, exactly as the asm's `pavgb m1, m0` /
            // `psadbw m1, [pix1q]`.
            let interp = _mm256_avg_epu8(y0, y1);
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
            let interp = pavgb(*b0.get_unchecked(i), *b1.get_unchecked(i));
            total = total.wrapping_add((*a.get_unchecked(i)).abs_diff(interp) as u64);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sad_xy2_avx2(a: &[u8], row0: &[u8], row1: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and row0.len() == row1.len() ==
    // a.len() + 1. For a 32-byte chunk at `i` we need i + 32 <= a.len():
    // loads from `a` stay in bounds, and the loads from the rows at i and
    // i + 1 need i + 33 <= a.len() + 1, i.e. i + 32 <= a.len(). The tail
    // only indexes i < a.len() with row reads at i + 1 <= a.len().
    unsafe {
        let n = a.len();
        let full = n & !31usize;
        let zero = _mm256_setzero_si256();
        let two = _mm256_set1_epi16(2);
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < full {
            let a0 = _mm256_loadu_si256(row0.as_ptr().add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(row0.as_ptr().add(i + 1) as *const __m256i);
            let b0 = _mm256_loadu_si256(row1.as_ptr().add(i) as *const __m256i);
            let b1 = _mm256_loadu_si256(row1.as_ptr().add(i + 1) as *const __m256i);
            // Mirror the asm's punpcklbw/punpckhbw + paddw + paddw PW_2 +
            // psraw 2 + packuswb (the sum is < 2^15, so psraw == psrlw).
            let lo = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_unpacklo_epi8(a0, zero),
                    _mm256_unpacklo_epi8(a1, zero),
                ),
                _mm256_add_epi16(
                    _mm256_unpacklo_epi8(b0, zero),
                    _mm256_unpacklo_epi8(b1, zero),
                ),
            );
            let hi = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_unpackhi_epi8(a0, zero),
                    _mm256_unpackhi_epi8(a1, zero),
                ),
                _mm256_add_epi16(
                    _mm256_unpackhi_epi8(b0, zero),
                    _mm256_unpackhi_epi8(b1, zero),
                ),
            );
            let lo = _mm256_srli_epi16(_mm256_add_epi16(lo, two), 2);
            let hi = _mm256_srli_epi16(_mm256_add_epi16(hi, two), 2);
            // packuswb is per 128-bit lane, which yields pixel order (see
            // hpeldsp::put_pixels_xy2_avx2).
            let interp = _mm256_packus_epi16(lo, hi);
            let x = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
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
            let sum = *row0.get_unchecked(i) as u32
                + *row0.get_unchecked(i + 1) as u32
                + *row1.get_unchecked(i) as u32
                + *row1.get_unchecked(i + 1) as u32;
            total =
                total.wrapping_add((*a.get_unchecked(i)).abs_diff(((sum + 2) >> 2) as u8) as u64);
            i += 1;
        }
        total
    }
}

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
unsafe fn vsad_intra_avx2(src: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that `src` covers
    // (h - 1) * stride + w bytes. For row pair y (y + 1 <= h - 1) the
    // 32-byte loads at x with x + 32 <= w stay inside row y and row y + 1;
    // likewise the 16-byte loads. The scalar tail indexes x < w only.
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut acc128 = _mm_setzero_si128();
        let mut total = 0u64;
        let mut y = 0usize;
        while y + 1 < h {
            let row0 = src.as_ptr().add(y * stride);
            let row1 = src.as_ptr().add((y + 1) * stride);
            let mut x = 0usize;
            while x + 32 <= w {
                let a = _mm256_loadu_si256(row0.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(row1.add(x) as *const __m256i);
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(a, b));
                x += 32;
            }
            if x + 16 <= w {
                let a = _mm_loadu_si128(row0.add(x) as *const __m128i);
                let b = _mm_loadu_si128(row1.add(x) as *const __m128i);
                acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(a, b));
                x += 16;
            }
            while x < w {
                total = total.wrapping_add((*row0.add(x)).abs_diff(*row1.add(x)) as u64);
                x += 1;
            }
            y += 1;
        }
        total.wrapping_add(hsum_u64_256(_mm256_add_epi64(
            acc,
            _mm256_zextsi128_si256(acc128),
        )))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn block_sad_avx2(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both slices cover
    // (h - 1) * stride + w bytes. For row y the 32/16/8-byte loads at x stay
    // inside row y of both planes; the scalar tail indexes x < w only.
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut acc128 = _mm_setzero_si128();
        let mut total = 0u64;
        let mut y = 0usize;
        while y < h {
            let p1 = src1.as_ptr().add(y * stride);
            let p2 = src2.as_ptr().add(y * stride);
            let mut x = 0usize;
            while x + 32 <= w {
                let a = _mm256_loadu_si256(p1.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(p2.add(x) as *const __m256i);
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(a, b));
                x += 32;
            }
            while x + 16 <= w {
                let a = _mm_loadu_si128(p1.add(x) as *const __m128i);
                let b = _mm_loadu_si128(p2.add(x) as *const __m128i);
                acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(a, b));
                x += 16;
            }
            while x + 8 <= w {
                // 8-byte rows (the upstream sad8 case): the upper half is
                // zeroed by movq, contributing 0 to the second psadbw lane.
                let a = _mm_loadl_epi64(p1.add(x) as *const __m128i);
                let b = _mm_loadl_epi64(p2.add(x) as *const __m128i);
                acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(a, b));
                x += 8;
            }
            while x < w {
                total = total.wrapping_add((*p1.add(x)).abs_diff(*p2.add(x)) as u64);
                x += 1;
            }
            y += 1;
        }
        total.wrapping_add(hsum_u64_256(_mm256_add_epi64(
            acc,
            _mm256_zextsi128_si256(acc128),
        )))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn block_sse_avx2(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both slices cover
    // (h - 1) * stride + w bytes. For row y the 32/16/8-byte loads at x stay
    // inside row y of both planes; the scalar tail indexes x < w only.
    unsafe {
        let mut acc = _mm256_setzero_si256(); // u64 lanes, cannot overflow
        let mut total = 0u64;
        let mut y = 0usize;
        while y < h {
            let p1 = src1.as_ptr().add(y * stride);
            let p2 = src2.as_ptr().add(y * stride);
            let mut x = 0usize;
            while x + 32 <= w {
                let a = _mm256_loadu_si256(p1.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(p2.add(x) as *const __m256i);
                // psubusb both ways + por = unsigned |a - b|, as in the asm.
                let d = _mm256_or_si256(
                    _mm256_subs_epu8(a, b),
                    _mm256_subs_epu8(b, a),
                );
                let lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d));
                let hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(d));
                let plo = _mm256_madd_epi16(lo, lo);
                let phi = _mm256_madd_epi16(hi, hi);
                acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(plo)));
                acc = _mm256_add_epi64(
                    acc,
                    _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(plo)),
                );
                acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(phi)));
                acc = _mm256_add_epi64(
                    acc,
                    _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(phi)),
                );
                x += 32;
            }
            while x + 16 <= w {
                let a = _mm_loadu_si128(p1.add(x) as *const __m128i);
                let b = _mm_loadu_si128(p2.add(x) as *const __m128i);
                let d = _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));
                // cvtepu8_epi16 only widens the low 8 bytes: do both halves.
                let lo = _mm_cvtepu8_epi16(d);
                let hi = _mm_cvtepu8_epi16(_mm_srli_si128::<8>(d));
                let plo = _mm_madd_epi16(lo, lo);
                let phi = _mm_madd_epi16(hi, hi);
                acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(plo));
                acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(phi));
                x += 16;
            }
            while x + 8 <= w {
                let a = _mm_loadl_epi64(p1.add(x) as *const __m128i);
                let b = _mm_loadl_epi64(p2.add(x) as *const __m128i);
                let d = _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));
                let dw = _mm_cvtepu8_epi16(d);
                let p = _mm_madd_epi16(dw, dw);
                acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(p));
                x += 8;
            }
            while x < w {
                let d = *p1.add(x) as i32 - *p2.add(x) as i32;
                total = total.wrapping_add((d * d) as u64);
                x += 1;
            }
            y += 1;
        }
        total.wrapping_add(hsum_u64_256(acc))
    }
}
