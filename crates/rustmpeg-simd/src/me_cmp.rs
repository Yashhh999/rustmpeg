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
//!
//! Also ported from the same file (SSSE3 upstream, AVX2 here):
//! - `median_sad8` / `median_sad16` ← `MEDIAN_SAD8` / `MEDIAN_SAD16`
//!   (`ff_median_sad{8,16}_ssse3`), C references `pix_median_abs8_c` /
//!   `pix_median_abs16_c`: gradient-predicted residual SAD.
//! - `hf_noise8` / `hf_noise16` ← `HF_NOISE 8` / `HF_NOISE 16`
//!   (`ff_hf_noise{8,16}_ssse3`), the per-plane high-frequency noise term
//!   of `nsse8_c` / `nsse16_c`: `sum |(r[x]-r[x+1]) - (r2[x]-r2[x+1])|`.
//! - `sum_abs_dctelem` ← `SUM_ABS_DCTELEM` (`ff_sum_abs_dctelem_{sse2,ssse3}`),
//!   C reference `sum_abs_dctelem_c`: `sum_{i<64} |block[i]|`.
//! - `hadamard8_diff` ← `HADAMARD8_DIFF` (`ff_hadamard8_diff_{sse2,ssse3}`),
//!   C reference `hadamard8_diff8x8_c`: 2-D 8x8 Walsh-Hadamard transform
//!   of `src - dst` with the sum of absolute values of all 64 coefficients.
//! - `hadamard8_diff16` ← the `hadamard8_diff16` wrapper of the same macro
//!   (`ff_hadamard8_diff16_{sse2,ssse3}`), C reference
//!   `hadamard8_diff16_c`: the two top 8x8 blocks, plus the two bottom
//!   blocks when `h == 16`.
//!
//! Accumulator note: the upstream asm uses 16-bit `paddw`/`paddusw`
//! accumulators (the `HADAMARD8_DIFF` and `SUM_ABS_DCTELEM` macros even have
//! a FIXME noting saturation at 64k where the C `int` reference can reach
//! ~100k or ~2M). To stay bit-exact with the C `int` accumulators for *every*
//! input, the new kernels accumulate widened values in 32-bit lanes (`u32`
//! per lane, then a `u64` horizontal sum), exactly like the existing
//! `vsad_intra`/`block_sad` ports keep exact sums instead of the asm's
//! 16-bit lanes.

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

/// FFmpeg's `mid_pred(a, b, c)` = median of the three values =
/// `max(min(a, b), min(max(a, b), c))`, matching the asm's
/// `pminsw`/`pmaxsw` sequence.
#[inline]
fn mid_pred_i32(a: i32, b: i32, c: i32) -> i32 {
    let mn = a.min(b);
    let mx = a.max(b);
    mn.max(mx.min(c))
}

/// Shared scalar body of `pix_median_abs{8,16}_c`.
fn median_sad_scalar(src1: &[u8], src2: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    if h == 0 {
        return 0;
    }
    let mut acc = 0u64;
    let mut prev = [0i32; 16];
    let mut cur = [0i32; 16];
    for y in 0..h {
        let base = y * stride;
        for x in 0..w {
            cur[x] = src1[base + x] as i32 - src2[base + x] as i32;
        }
        for x in 0..w {
            // The first row has no top/top-left predictors (zeroed `prev`);
            // the median formula then degenerates to left (or zero at x=0),
            // exactly the asm's zero-prefixed left vectors.
            let left = if x == 0 { 0 } else { cur[x - 1] };
            let topleft = if x == 0 { 0 } else { prev[x - 1] };
            let pred = mid_pred_i32(prev[x], left, prev[x] + left - topleft);
            acc = acc.wrapping_add((cur[x] - pred).unsigned_abs() as u64);
        }
        prev[..w].copy_from_slice(&cur[..w]);
    }
    acc
}

/// `pix_median_abs8_c`: 8-wide gradient-predicted residual SAD.
pub fn median_sad8_scalar(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    median_sad_scalar(src1, src2, stride, 8, h)
}

/// `pix_median_abs16_c`: 16-wide gradient-predicted residual SAD.
pub fn median_sad16_scalar(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    median_sad_scalar(src1, src2, stride, 16, h)
}

/// Shared scalar body of the `nsse{8,16}_c` high-frequency noise term
/// (`ff_hf_noise{8,16}_ssse3`).
fn hf_noise_scalar(src: &[u8], stride: usize, w: usize, h: usize) -> u64 {
    if h < 2 {
        return 0;
    }
    let mut acc = 0u64;
    for y in 0..h - 1 {
        let r0 = y * stride;
        let r1 = r0 + stride;
        for x in 0..w - 1 {
            let d0 = src[r0 + x] as i32 - src[r0 + x + 1] as i32;
            let d1 = src[r1 + x] as i32 - src[r1 + x + 1] as i32;
            acc = acc.wrapping_add((d0 - d1).unsigned_abs() as u64);
        }
    }
    acc
}

/// `ff_hf_noise8_ssse3`: high-frequency noise over an 8-wide plane.
pub fn hf_noise8_scalar(src: &[u8], stride: usize, h: usize) -> u64 {
    hf_noise_scalar(src, stride, 8, h)
}

/// `ff_hf_noise16_ssse3`: high-frequency noise over a 16-wide plane.
pub fn hf_noise16_scalar(src: &[u8], stride: usize, h: usize) -> u64 {
    hf_noise_scalar(src, stride, 16, h)
}

/// `sum_abs_dctelem_c`: sum of absolute values of 64 `i16` coefficients.
pub fn sum_abs_dctelem_scalar(block: &[i16]) -> u64 {
    debug_assert_eq!(block.len(), 64);
    block[..64]
        .iter()
        .map(|&v| (v as i32).unsigned_abs() as u64)
        .sum()
}

/// C `BUTTERFLY1` / half of `BUTTERFLY2`: `(t[a], t[b]) = (t[a] + t[b],
/// t[a] - t[b])` on `int` accumulators.
#[inline]
fn butterfly_at(t: &mut [i32; 64], a: usize, b: usize) {
    let x = t[a];
    let y = t[b];
    t[a] = x + y;
    t[b] = x - y;
}

/// C `BUTTERFLYA(x, y) = FFABS(x + y) + FFABS(x - y)`.
#[inline]
fn butterflya(x: i32, y: i32) -> u64 {
    (x + y).unsigned_abs() as u64 + (x - y).unsigned_abs() as u64
}

/// Literal transcription of `hadamard8_diff8x8_c` (`libavcodec/me_cmp.c`)
/// at the beginning of `dst`/`src`.
///
/// The transform values fit in `i16` (max magnitude 8 * 8 * 255 = 16320)
/// but the sum of their absolute values can exceed 65535 (the L1 bound for
/// 64 coefficients with this energy is 130560), so the sum is kept in `u64`
/// exactly like C's `int` accumulator (the upstream asm's `paddusw`/`HSUM`
/// saturates at 64k, an upstream FIXME; this port keeps the exact C result
/// for every input).
fn hadamard8_diff8x8_scalar_at(dst: &[u8], src: &[u8], stride: usize) -> u64 {
    let mut temp = [0i32; 64];
    for i in 0..8 {
        let base = stride * i;
        for j in 0..8 {
            temp[8 * i + j] = src[base + j] as i32 - dst[base + j] as i32;
        }
        // First three BUTTERFLY2s: pairs (0,1), (2,3), (4,5), (6,7).
        for k in (0..8).step_by(2) {
            butterfly_at(&mut temp, 8 * i + k, 8 * i + k + 1);
        }
        // Next BUTTERFLY1s: (0,2), (1,3), (4,6), (5,7).
        for k in [0usize, 1, 4, 5] {
            butterfly_at(&mut temp, 8 * i + k, 8 * i + k + 2);
        }
        // Last BUTTERFLY1s: (0,4), (1,5), (2,6), (3,7).
        for k in 0..4 {
            butterfly_at(&mut temp, 8 * i + k, 8 * i + k + 4);
        }
    }
    let mut sum = 0u64;
    for i in 0..8 {
        butterfly_at(&mut temp, 8 * 0 + i, 8 * 1 + i);
        butterfly_at(&mut temp, 8 * 2 + i, 8 * 3 + i);
        butterfly_at(&mut temp, 8 * 4 + i, 8 * 5 + i);
        butterfly_at(&mut temp, 8 * 6 + i, 8 * 7 + i);

        butterfly_at(&mut temp, 8 * 0 + i, 8 * 2 + i);
        butterfly_at(&mut temp, 8 * 1 + i, 8 * 3 + i);
        butterfly_at(&mut temp, 8 * 4 + i, 8 * 6 + i);
        butterfly_at(&mut temp, 8 * 5 + i, 8 * 7 + i);

        sum += butterflya(temp[8 * 0 + i], temp[8 * 4 + i])
            + butterflya(temp[8 * 1 + i], temp[8 * 5 + i])
            + butterflya(temp[8 * 2 + i], temp[8 * 6 + i])
            + butterflya(temp[8 * 3 + i], temp[8 * 7 + i]);
    }
    sum
}

/// `hadamard8_diff8x8_c`: 8x8 Walsh-Hadamard SAD.
///
/// Both slices must cover `7 * stride + 8` bytes.
pub fn hadamard8_diff_scalar(src1: &[u8], src2: &[u8], stride: usize) -> u64 {
    debug_assert!(covers_block(src1.len(), stride, 8, 8));
    debug_assert!(covers_block(src2.len(), stride, 8, 8));
    hadamard8_diff8x8_scalar_at(src1, src2, stride)
}

/// True bytes needed for `hadamard8_diff16`: with `h == 16` all four 8x8
/// blocks, otherwise only the two top ones (matching `WRAPPER8_16_SQ`).
#[inline]
fn covers_hadamard16(len: usize, stride: usize, h: usize) -> bool {
    if h == 16 {
        covers_block(len, stride, 16, 16)
    } else {
        covers_block(len, stride, 16, 8)
    }
}

/// `hadamard8_diff16_c`: two top 8x8 blocks, plus two bottom blocks when
/// `h == 16` (the `WRAPPER8_16_SQ` wrapper).
///
/// Both slices must cover `15 * stride + 16` bytes when `h == 16` and
/// `7 * stride + 16` bytes otherwise.
pub fn hadamard8_diff16_scalar(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    debug_assert!(covers_hadamard16(src1.len(), stride, h));
    debug_assert!(covers_hadamard16(src2.len(), stride, h));
    let mut score =
        hadamard8_diff8x8_scalar_at(src1, src2, stride) + hadamard8_diff8x8_scalar_at(&src1[8..], &src2[8..], stride);
    if h == 16 {
        let off = 8 * stride;
        score += hadamard8_diff8x8_scalar_at(&src1[off..], &src2[off..], stride);
        score += hadamard8_diff8x8_scalar_at(&src1[off + 8..], &src2[off + 8..], stride);
    }
    score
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

/// 8-wide median-predicted residual SAD: AVX2 when available, else scalar.
///
/// Both slices must cover `(h - 1) * stride + 8` bytes (`0` when `h == 0`).
pub fn median_sad8(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    debug_assert!(covers_block(src1.len(), stride, 8, h));
    debug_assert!(covers_block(src2.len(), stride, 8, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && covers_block(src1.len(), stride, 8, h)
            && covers_block(src2.len(), stride, 8, h)
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit;
            // covers_block() guarantees every 8-byte row load is in bounds.
            return unsafe { median_sad8_avx2(src1, src2, stride, h) };
        }
    }
    median_sad8_scalar(src1, src2, stride, h)
}

/// 16-wide median-predicted residual SAD: AVX2 when available, else
/// scalar.
///
/// Both slices must cover `(h - 1) * stride + 16` bytes (`0` when `h == 0`).
pub fn median_sad16(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    debug_assert!(covers_block(src1.len(), stride, 16, h));
    debug_assert!(covers_block(src2.len(), stride, 16, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && covers_block(src1.len(), stride, 16, h)
            && covers_block(src2.len(), stride, 16, h)
        {
            // SAFETY: feature checks as in `median_sad8`; covers_block()
            // guarantees every 16-byte row load is in bounds.
            return unsafe { median_sad16_avx2(src1, src2, stride, h) };
        }
    }
    median_sad16_scalar(src1, src2, stride, h)
}

/// 8-wide high-frequency noise: AVX2 when available, else scalar.
///
/// `src` must cover `(h - 1) * stride + 8` bytes (`0` when `h == 0`).
pub fn hf_noise8(src: &[u8], stride: usize, h: usize) -> u64 {
    debug_assert!(covers_block(src.len(), stride, 8, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && covers_block(src.len(), stride, 8, h)
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit;
            // covers_block() guarantees every 8-byte row load is in bounds.
            return unsafe { hf_noise8_avx2(src, stride, h) };
        }
    }
    hf_noise8_scalar(src, stride, h)
}

/// 16-wide high-frequency noise: AVX2 when available, else scalar.
///
/// `src` must cover `(h - 1) * stride + 16` bytes (`0` when `h == 0`).
pub fn hf_noise16(src: &[u8], stride: usize, h: usize) -> u64 {
    debug_assert!(covers_block(src.len(), stride, 16, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && covers_block(src.len(), stride, 16, h)
        {
            // SAFETY: feature checks as in `hf_noise8`; covers_block()
            // guarantees every 16-byte row load is in bounds.
            return unsafe { hf_noise16_avx2(src, stride, h) };
        }
    }
    hf_noise16_scalar(src, stride, h)
}

/// Sum of absolute 64-coeff coefficients: AVX2 when available, else scalar.
pub fn sum_abs_dctelem(block: &[i16]) -> u64 {
    debug_assert_eq!(block.len(), 64);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && block.len() == 64 {
            // SAFETY: feature checks as above; block.len() == 64 guarantees
            // the four 32-byte loads read exactly block[0..64].
            return unsafe { sum_abs_dctelem_avx2(block) };
        }
    }
    sum_abs_dctelem_scalar(block)
}

/// 8x8 Walsh-Hadamard SAD (`ff_hadamard8_diff_{sse2,ssse3}`): AVX2 when
/// available, else scalar.
///
/// Both slices must cover `7 * stride + 8` bytes.
pub fn hadamard8_diff(src1: &[u8], src2: &[u8], stride: usize) -> u64 {
    debug_assert!(covers_block(src1.len(), stride, 8, 8));
    debug_assert!(covers_block(src2.len(), stride, 8, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && covers_block(src1.len(), stride, 8, 8)
            && covers_block(src2.len(), stride, 8, 8)
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // covers_block() guarantees every 8-byte row load of both planes
            // is in bounds.
            return unsafe { hadamard8_diff8x8_avx2(src1, src2, stride) };
        }
    }
    hadamard8_diff_scalar(src1, src2, stride)
}

/// 16x16 Walsh-Hadamard SAD (`ff_hadamard8_diff16_{sse2,ssse3}`): AVX2
/// when available, else scalar.
///
/// Both slices must cover `15 * stride + 16` bytes when `h == 16` and
/// `7 * stride + 16` bytes otherwise.
pub fn hadamard8_diff16(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    debug_assert!(covers_hadamard16(src1.len(), stride, h));
    debug_assert!(covers_hadamard16(src2.len(), stride, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && covers_hadamard16(src1.len(), stride, h)
            && covers_hadamard16(src2.len(), stride, h)
        {
            // SAFETY: feature checks as in `hadamard8_diff`; coverage of the
            // two or four 8x8 blocks is guaranteed by covers_hadamard16().
            return unsafe { hadamard8_diff16_avx2(src1, src2, stride, h) };
        }
    }
    hadamard8_diff16_scalar(src1, src2, stride, h)
}

// ---------------------------------------------------------------- AVX2

/// Horizontal sum of four `i32` lanes to `u64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_128(v: core::arch::x86_64::__m128i) -> u64 {
    use core::arch::x86_64::*;
    let s = _mm_add_epi32(v, _mm_shuffle_epi32::<0x4E>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
    _mm_cvtsi128_si32(s) as u32 as u64
}

/// Horizontal sum of eight `i32` lanes to `u64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_256(v: core::arch::x86_64::__m256i) -> u64 {
    use core::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi32(lo, hi);
    // SAFETY: AVX2 is enabled on this function; `s` is a plain value.
    unsafe { hsum_i32_128(s) }
}

/// Shift 16 `i16` lanes toward higher indices by one lane, inserting zero
/// at lane 0 (the asm's zero-prefixed left predictors).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shift_left_1_word_256(v: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let top = _mm_extract_epi16::<7>(lo);
    let slo = _mm_slli_si128::<2>(lo);
    let shi = _mm_insert_epi16::<0>(_mm_slli_si128::<2>(hi), top);
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(slo), shi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn median_sad8_avx2(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both slices cover
    // (h - 1) * stride + 8 bytes. Every row load reads exactly 8 bytes.
    unsafe {
        if h == 0 {
            return 0;
        }
        let mut prev = _mm_setzero_si128();
        let mut acc = _mm_setzero_si128();
        let ones = _mm_set1_epi16(1);
        for y in 0..h {
            let p1 = src1.as_ptr().add(y * stride);
            let p2 = src2.as_ptr().add(y * stride);
            let v = _mm_sub_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(p1 as *const __m128i)),
                _mm_cvtepu8_epi16(_mm_loadl_epi64(p2 as *const __m128i)),
            );
            let left = _mm_slli_si128::<2>(v);
            let topleft = _mm_slli_si128::<2>(prev);
            // MEDIAN_ABS_ACC: mid_pred(top, left, top + left - topleft).
            let mn = _mm_min_epi16(prev, left);
            let mx = _mm_max_epi16(prev, left);
            let c = _mm_sub_epi16(_mm_add_epi16(prev, left), topleft);
            let pred = _mm_max_epi16(mn, _mm_min_epi16(mx, c));
            let diff = _mm_abs_epi16(_mm_sub_epi16(v, pred));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(diff, ones));
            prev = v;
        }
        hsum_i32_128(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn median_sad16_avx2(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both slices cover
    // (h - 1) * stride + 16 bytes. Every row load reads exactly 16 bytes.
    unsafe {
        if h == 0 {
            return 0;
        }
        let mut prev = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        for y in 0..h {
            let p1 = src1.as_ptr().add(y * stride);
            let p2 = src2.as_ptr().add(y * stride);
            let v = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128(p1 as *const __m128i)),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(p2 as *const __m128i)),
            );
            let left = shift_left_1_word_256(v);
            let topleft = shift_left_1_word_256(prev);
            let mn = _mm256_min_epi16(prev, left);
            let mx = _mm256_max_epi16(prev, left);
            let c = _mm256_sub_epi16(_mm256_add_epi16(prev, left), topleft);
            let pred = _mm256_max_epi16(mn, _mm256_min_epi16(mx, c));
            let diff = _mm256_abs_epi16(_mm256_sub_epi16(v, pred));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(diff, ones));
            prev = v;
        }
        hsum_i32_256(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hf_noise8_avx2(src: &[u8], stride: usize, h: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that `src` covers
    // (h - 1) * stride + 8 bytes. Every row load reads exactly 8 bytes.
    unsafe {
        if h < 2 {
            return 0;
        }
        // The last 16-bit lane has no horizontal neighbour and is zeroed,
        // matching the asm's zero-filled pshufb lane.
        let mask = _mm_setr_epi16(-1, -1, -1, -1, -1, -1, -1, 0);
        let ones = _mm_set1_epi16(1);
        let mut prev = _mm_setzero_si128();
        let mut acc = _mm_setzero_si128();
        for y in 0..h {
            let p = src.as_ptr().add(y * stride);
            let row = _mm_loadl_epi64(p as *const __m128i);
            let next = _mm_srli_si128::<1>(row);
            let diff = _mm_and_si128(
                _mm_sub_epi16(_mm_cvtepu8_epi16(row), _mm_cvtepu8_epi16(next)),
                mask,
            );
            if y > 0 {
                let d = _mm_abs_epi16(_mm_sub_epi16(prev, diff));
                acc = _mm_add_epi32(acc, _mm_madd_epi16(d, ones));
            }
            prev = diff;
        }
        hsum_i32_128(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hf_noise16_avx2(src: &[u8], stride: usize, h: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that `src` covers
    // (h - 1) * stride + 16 bytes. Every row load reads exactly 16 bytes.
    unsafe {
        if h < 2 {
            return 0;
        }
        let mask = _mm256_setr_epi16(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
        );
        let ones = _mm256_set1_epi16(1);
        let mut prev = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        for y in 0..h {
            let p = src.as_ptr().add(y * stride);
            let row = _mm_loadu_si128(p as *const __m128i);
            let next = _mm_srli_si128::<1>(row);
            let diff = _mm256_and_si256(
                _mm256_sub_epi16(_mm256_cvtepu8_epi16(row), _mm256_cvtepu8_epi16(next)),
                mask,
            );
            if y > 0 {
                let d = _mm256_abs_epi16(_mm256_sub_epi16(prev, diff));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d, ones));
            }
            prev = diff;
        }
        hsum_i32_256(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_abs_dctelem_avx2(block: &[i16]) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and block.len() == 64. Four 32-byte
    // loads read exactly block[0..64].
    unsafe {
        let p = block.as_ptr();
        let mut acc = _mm256_setzero_si256();
        let mut k = 0usize;
        while k < 4 {
            let v = _mm256_loadu_si256(p.add(k * 16) as *const __m256i);
            // pabsw maps -32768 to 0x8000 (= 32768 unsigned); zero-extend
            // to 32-bit lanes so it sums as 32768 like C's FFABS.
            let a = _mm256_abs_epi16(v);
            let lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(a));
            let hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(a));
            acc = _mm256_add_epi32(acc, lo);
            acc = _mm256_add_epi32(acc, hi);
            k += 1;
        }
        hsum_i32_256(acc)
    }
}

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
                let d = _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a));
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

/// Load two consecutive 8-byte rows of `src` and `dst`, zero-extend to
/// 16-bit words, and return `src - dst`. Low 128-bit lane = row `y`, high
/// lane = row `y + 1`, mirroring `DIFF_PIXELS_1` of `HADAMARD8_DIFF`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn load_row_pair_diff(
    src: *const u8,
    dst: *const u8,
    stride: usize,
    row: usize,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees that both planes cover the 8x8 block being
    // processed, so 8 bytes at row*stride and (row+1)*stride are valid.
    unsafe {
        let s0 = _mm_loadl_epi64(src.add(row * stride) as *const __m128i);
        let s1 = _mm_loadl_epi64(src.add((row + 1) * stride) as *const __m128i);
        let d0 = _mm_loadl_epi64(dst.add(row * stride) as *const __m128i);
        let d1 = _mm_loadl_epi64(dst.add((row + 1) * stride) as *const __m128i);
        let sv = _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(s0, s1));
        let dv = _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(d0, d1));
        _mm256_sub_epi16(sv, dv)
    }
}

/// 8-point Walsh-Hadamard butterfly on eight `i16` words in each 128-bit
/// lane (the row pass of `HADAMARD8`). Swap distances 1, 2 and 4 correspond
/// to the three butterfly stages; the result is exact in `i16` because the
/// largest magnitude is 8 * 255 = 2040.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn wht8_words_256(
    v: core::arch::x86_64::__m256i,
    swap1: core::arch::x86_64::__m256i,
    swap2: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // AVX2 is enabled on this function; all shuffle masks are constants
    // defined inside the 128-bit lanes.
    let p = _mm256_shuffle_epi8(v, swap1);
    let v = _mm256_blend_epi16::<0xAA>(_mm256_add_epi16(v, p), _mm256_sub_epi16(v, p));
    let p = _mm256_shuffle_epi8(v, swap2);
    let v = _mm256_blend_epi16::<0xCC>(_mm256_add_epi16(v, p), _mm256_sub_epi16(v, p));
    let p = _mm256_shuffle_epi32::<0x4E>(v);
    _mm256_blend_epi16::<0xF0>(_mm256_add_epi16(v, p), _mm256_sub_epi16(v, p))
}

/// Butterfly across the two 128-bit lanes of one vector: returns
/// `[lo + hi, lo - hi]` (each lane is one row of the 8x8 block).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn butterfly_lanes_256(v: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // AVX2 is enabled on this function; the permutes only move 128-bit
    // halves of `v`.
    let p = _mm256_permute2x128_si256::<0x01>(v, v);
    let s = _mm256_add_epi16(v, p);
    let d = _mm256_sub_epi16(v, p);
    // Low lane = lo + hi, high lane = lo - hi.
    _mm256_permute2x128_si256::<0x20>(s, d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hadamard8_diff8x8_avx2(dst: &[u8], src: &[u8], stride: usize) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that both slices cover
    // 7 * stride + 8 bytes. Each row-pair load reads 8 bytes at row*stride
    // and (row+1)*stride for row in {0,2,4,6}, all inside the block.
    unsafe {
        let swap1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        ));
        let swap2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11,
        ));
        let sp = src.as_ptr();
        let dp = dst.as_ptr();

        // Row-pass WHT for all eight rows, two rows per 256-bit vector.
        let v0 = wht8_words_256(load_row_pair_diff(sp, dp, stride, 0), swap1, swap2);
        let v1 = wht8_words_256(load_row_pair_diff(sp, dp, stride, 2), swap1, swap2);
        let v2 = wht8_words_256(load_row_pair_diff(sp, dp, stride, 4), swap1, swap2);
        let v3 = wht8_words_256(load_row_pair_diff(sp, dp, stride, 6), swap1, swap2);

        // Column-pass WHT over the eight rows: first the pair inside each
        // vector (lane butterfly), then the distance-2 and distance-4
        // butterflies between vectors.
        let v0 = butterfly_lanes_256(v0);
        let v1 = butterfly_lanes_256(v1);
        let v2 = butterfly_lanes_256(v2);
        let v3 = butterfly_lanes_256(v3);

        let a0 = _mm256_add_epi16(v0, v1);
        let a1 = _mm256_sub_epi16(v0, v1);
        let a2 = _mm256_add_epi16(v2, v3);
        let a3 = _mm256_sub_epi16(v2, v3);

        let b0 = _mm256_add_epi16(a0, a2);
        let b1 = _mm256_add_epi16(a1, a3);
        let b2 = _mm256_sub_epi16(a0, a2);
        let b3 = _mm256_sub_epi16(a1, a3);

        // ABS_SUM_8x8 without the asm's 16-bit saturation: |x| fits in
        // u16 (max 16320), pairwise sums in i32, total in u64.
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_abs_epi16(b0), ones));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_abs_epi16(b1), ones));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_abs_epi16(b2), ones));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_abs_epi16(b3), ones));
        hsum_i32_256(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hadamard8_diff16_avx2(src1: &[u8], src2: &[u8], stride: usize, h: usize) -> u64 {
    // SAFETY: caller guarantees AVX2 and coverage of the two or four 8x8
    // blocks (covers_hadamard16). Each 8x8 call only reads inside its block.
    unsafe {
        let mut score = hadamard8_diff8x8_avx2(src1, src2, stride)
            + hadamard8_diff8x8_avx2(&src1[8..], &src2[8..], stride);
        if h == 16 {
            let off = 8 * stride;
            score += hadamard8_diff8x8_avx2(&src1[off..], &src2[off..], stride);
            score += hadamard8_diff8x8_avx2(&src1[off + 8..], &src2[off + 8..], stride);
        }
        score
    }
}
