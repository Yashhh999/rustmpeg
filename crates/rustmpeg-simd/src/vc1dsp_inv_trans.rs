//! VC-1 inverse transform DSP kernels — port of
//! `libavcodec/x86/vc1dsp_inv_trans.asm` (FFmpeg release/9.1) with the C
//! reference from `libavcodec/vc1dsp.c` and the x86 registration in
//! `libavcodec/x86/vc1dsp_init.c`.
//!
//! ## Ported kernels
//!
//! | Rust entry point | upstream asm | C reference |
//! |---|---|---|
//! | `vc1_inv_trans_8x8_dc` | `ff_vc1_inv_trans_8x8_dc_sse2` | `vc1_inv_trans_8x8_dc_c` |
//! | `vc1_inv_trans_4x8_dc` | `ff_vc1_inv_trans_4x8_dc_sse2` | `vc1_inv_trans_4x8_dc_c` |
//! | `vc1_inv_trans_8x4_dc` | `ff_vc1_inv_trans_8x4_dc_sse2` | `vc1_inv_trans_8x4_dc_c` |
//! | `vc1_inv_trans_4x4_dc` | `ff_vc1_inv_trans_4x4_dc_sse2` | `vc1_inv_trans_4x4_dc_c` |
//! | `vc1_inv_trans_8x8` | `ff_vc1_inv_trans_8x8_sse2` / `_avx2` | `vc1_inv_trans_8x8_c` |
//! | `vc1_inv_trans_4x8` | `ff_vc1_inv_trans_4x8_sse2` | `vc1_inv_trans_4x8_c` |
//! | `vc1_inv_trans_8x4` | `ff_vc1_inv_trans_8x4_sse2` | `vc1_inv_trans_8x4_c` |
//! | `vc1_inv_trans_4x4` | `ff_vc1_inv_trans_4x4_sse2` | `vc1_inv_trans_4x4_c` |
//!
//! Dispatch mirrors `ff_vc1dsp_init_x86()`: SSE2 for all eight kernels, AVX2
//! (x86_64 only) overriding `vc1_inv_trans_8x8`. Every entry point falls
//! back to the scalar C transcription, which is the differential oracle.
//!
//! ## Bit-exactness notes (the traps of these kernels)
//!
//! - **Saturating pack vs truncating store.** The asm finishes each 1-D pass
//!   with `packssdw` (signed *saturation*), but the C stores the 32-bit
//!   results into `int16_t` (wrapping *truncation*). For specification
//!   inputs (-2048..2047) both agree; for out-of-spec `int16_t` coefficients
//!   they diverge (the asm comment itself bounds the agreement at
//!   |coeff| <= 2912 / 3971). This port reproduces the C exactly for *all*
//!   `int16_t` inputs: every pass is computed in 32-bit lanes and truncated
//!   with `(v << 16) >> 16` (wrap) before the final `packssdw`, which is
//!   then exact because the lanes are already in `int16_t` range.
//! - **Destination add.** The asm adds the transform to `dest` with
//!   `paddw` + `packuswb` (16-bit *wrapping* add, then unsigned saturation);
//!   the C adds in `int` and calls `av_clip_uint8`. For out-of-spec inputs
//!   the 16-bit add can wrap. This port widens `dest` to 32 bits, adds, and
//!   clips with `packssdw` + `packuswb` (saturating i32->i16->u8 is exactly
//!   `clamp(v, 0, 255)` for any i32).
//! - **`block` mutation.** The C `4x4`/`4x8`/`8x4` transforms overwrite
//!   `block` with the first-pass intermediate (the second pass reads it);
//!   the asm leaves `block` untouched. This port replicates the C state:
//!   the intermediate is written back to `block` in the C layout (first
//!   `width` words of each of the `height` rows).
//! - **Row width.** The asm DC kernels process 16 bytes per row (bytes past
//!   the block width are read-modify-written with `+0`/`-0`); the C touches
//!   exactly 4/8 bytes. This port processes exactly the C width so canary
//!   bytes and adjacent rows are never touched.
//! - **Alignment.** The SSE2 `8x8`/`8x4` asm uses `mova` (16-byte
//!   alignment); all loads/stores here are unaligned.
//! - **Strides.** The C second pass of the add-to-dest kernels walks
//!   columns while the SIMD walk is row-batched; the two are equivalent
//!   only when no two destination rows overlap. The SIMD paths therefore
//!   require `stride >= width` (4 or 8); smaller (pathological) strides
//!   fall back to the scalar C transcription, which reproduces the C's
//!   exact read-modify-write order. The DC kernels walk rows in both C and
//!   SIMD, so they accept any stride.
//! - **DC splat.** The asm splats `block[0]` through `movd` + `pshuflw`,
//!   i.e. the low 16 bits of the 32-bit DC value; the C keeps the full
//!   `int`. The DC scale factors bound `dc` to [-9248, 9248] for every
//!   `int16_t` `block[0]`, so both are identical, and the saturating
//!   `paddusb`/`psubusb` pair equals `av_clip_uint8(dest + dc)` exactly
//!   (proved by cases on the sign of `dc`).
//! - **DC shortcut vs full transform.** The `*_dc_c` shortcuts compute in
//!   full `int`, but the full transforms store the first-pass intermediate
//!   into `int16_t` (`temp` / `block`). For extreme DC coefficients the
//!   intermediate `(12*d+4)>>3` / `(17*d+4)>>3` exceeds `int16_t` range
//!   (|d| > ~10922 / ~7700), so the full transform truncates it and the
//!   two C functions genuinely disagree — exactly like upstream FFmpeg.
//!   Each Rust kernel matches its own C counterpart bit-for-bit (the
//!   differential tests cover all 65536 DC values for both families).
//!
//! ## Lane model
//!
//! The SIMD kernels transform 4 (SSE2) or 8 (AVX2) independent 1-D
//! transforms in parallel, one per dword lane, using `pmaddwd` coefficient
//! pairs exactly like the asm: `(x0,x4)`, `(x1,x5)`, `(x2,x6)`, `(x3,x7)`
//! for the 8-point transform and `(x0,x2)`, `(x1,x3)` for the 4-point one.
//! Between the two passes the intermediate is truncated to `int16_t` and
//! transposed, reproducing the C's transposed `temp` / `block` intermediate
//! layout (the C first pass writes column `i` of the input to row `i` of
//! `temp`).

use crate::dispatch::{has_avx2, has_sse2};

/// True when a plane of `len` bytes covers a `w`x`h` block with `stride`
/// bytes between rows.
#[inline]
fn covers_plane(len: usize, stride: usize, w: usize, h: usize) -> bool {
    if h == 0 {
        return true;
    }
    (h - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(w))
        .is_some_and(|need| len >= need)
}

/// `av_clip_uint8`.
#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

// ---------------------------------------------------------------- scalar
//
// Literal transcriptions of the C reference. All intermediates are `int`
// (i32); for any `int16_t` input the largest magnitude intermediate is
// bounded by 22 * 32767 * 4 + ... < 2^23, so the plain `+`/`-`/`*` below
// can never overflow and match the C bit-for-bit.

/// One 1-D 4-point pass of the C reference (`rnd` = 4 first pass, 64 second).
#[inline]
fn idct4_pass_c(x: [i32; 4], rnd: i32, shift: u32) -> [i32; 4] {
    let t1 = 17 * (x[0] + x[2]) + rnd;
    let t2 = 17 * (x[0] - x[2]) + rnd;
    let t3 = 22 * x[1] + 10 * x[3];
    let t4 = 22 * x[3] - 10 * x[1];
    [
        (t1 + t3) >> shift,
        (t2 - t4) >> shift,
        (t2 + t4) >> shift,
        (t1 - t3) >> shift,
    ]
}

/// One 1-D 8-point pass of the C reference (`rnd` = 4 first pass, 64 second;
/// `extra1` adds the `+1` of the second-pass outputs 4..7).
#[inline]
fn idct8_pass_c(x: [i32; 8], rnd: i32, shift: u32, extra1: bool) -> [i32; 8] {
    let mut t1 = 12 * (x[0] + x[4]) + rnd;
    let mut t2 = 12 * (x[0] - x[4]) + rnd;
    let mut t3 = 16 * x[2] + 6 * x[6];
    let mut t4 = 6 * x[2] - 16 * x[6];

    let t5 = t1 + t3;
    let t6 = t2 + t4;
    let t7 = t2 - t4;
    let t8 = t1 - t3;

    t1 = 16 * x[1] + 15 * x[3] + 9 * x[5] + 4 * x[7];
    t2 = 15 * x[1] - 4 * x[3] - 16 * x[5] - 9 * x[7];
    t3 = 9 * x[1] - 16 * x[3] + 4 * x[5] + 15 * x[7];
    t4 = 4 * x[1] - 9 * x[3] + 15 * x[5] - 16 * x[7];

    let one = if extra1 { 1 } else { 0 };
    [
        (t5 + t1) >> shift,
        (t6 + t2) >> shift,
        (t7 + t3) >> shift,
        (t8 + t4) >> shift,
        (t8 - t4 + one) >> shift,
        (t7 - t3 + one) >> shift,
        (t6 - t2 + one) >> shift,
        (t5 - t1 + one) >> shift,
    ]
}

/// `vc1_inv_trans_8x8_dc_c`: DC-only 8x8 inverse transform added to `dest`.
pub fn vc1_inv_trans_8x8_dc_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));
    let mut dc = block[0] as i32;
    dc = (3 * dc + 1) >> 1;
    dc = (3 * dc + 16) >> 5;
    for y in 0..8 {
        for x in 0..8 {
            dst[y * stride + x] = clip_u8(dst[y * stride + x] as i32 + dc);
        }
    }
}

/// `vc1_inv_trans_4x8_dc_c`: DC-only 4x8 inverse transform added to `dest`.
pub fn vc1_inv_trans_4x8_dc_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 4, 8));
    let mut dc = block[0] as i32;
    dc = (17 * dc + 4) >> 3;
    dc = (12 * dc + 64) >> 7;
    for y in 0..8 {
        for x in 0..4 {
            dst[y * stride + x] = clip_u8(dst[y * stride + x] as i32 + dc);
        }
    }
}

/// `vc1_inv_trans_8x4_dc_c`: DC-only 8x4 inverse transform added to `dest`.
pub fn vc1_inv_trans_8x4_dc_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 4));
    let mut dc = block[0] as i32;
    dc = (3 * dc + 1) >> 1;
    dc = (17 * dc + 64) >> 7;
    for y in 0..4 {
        for x in 0..8 {
            dst[y * stride + x] = clip_u8(dst[y * stride + x] as i32 + dc);
        }
    }
}

/// `vc1_inv_trans_4x4_dc_c`: DC-only 4x4 inverse transform added to `dest`.
pub fn vc1_inv_trans_4x4_dc_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 4, 4));
    let mut dc = block[0] as i32;
    dc = (17 * dc + 4) >> 3;
    dc = (17 * dc + 64) >> 7;
    for y in 0..4 {
        for x in 0..4 {
            dst[y * stride + x] = clip_u8(dst[y * stride + x] as i32 + dc);
        }
    }
}

/// `vc1_inv_trans_8x8_c`: full 8x8 inverse transform of `block` in place.
pub fn vc1_inv_trans_8x8_scalar(block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    let mut temp = [0i16; 64];
    // First pass: down the columns; column `i` is written to row `i` of
    // `temp` (the C transposes through `temp`).
    for i in 0..8 {
        let x = [
            block[i] as i32,
            block[8 + i] as i32,
            block[16 + i] as i32,
            block[24 + i] as i32,
            block[32 + i] as i32,
            block[40 + i] as i32,
            block[48 + i] as i32,
            block[56 + i] as i32,
        ];
        let o = idct8_pass_c(x, 4, 3, false);
        for (k, &v) in o.iter().enumerate() {
            temp[8 * i + k] = v as i16;
        }
    }
    // Second pass: down the columns of `temp`, back into `block`.
    for i in 0..8 {
        let x = [
            temp[i] as i32,
            temp[8 + i] as i32,
            temp[16 + i] as i32,
            temp[24 + i] as i32,
            temp[32 + i] as i32,
            temp[40 + i] as i32,
            temp[48 + i] as i32,
            temp[56 + i] as i32,
        ];
        let o = idct8_pass_c(x, 64, 7, true);
        for (k, &v) in o.iter().enumerate() {
            block[8 * k + i] = v as i16;
        }
    }
}

/// `vc1_inv_trans_4x8_c`: full 4x8 inverse transform added to `dest`.
///
/// `block` is overwritten with the first-pass intermediate exactly like the
/// C (first 4 words of each of the 8 rows).
pub fn vc1_inv_trans_4x8_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 4, 8));
    for i in 0..8 {
        let base = 8 * i;
        let x = [
            block[base] as i32,
            block[base + 1] as i32,
            block[base + 2] as i32,
            block[base + 3] as i32,
        ];
        let o = idct4_pass_c(x, 4, 3);
        for (k, &v) in o.iter().enumerate() {
            block[base + k] = v as i16;
        }
    }
    for i in 0..4 {
        let x = [
            block[i] as i32,
            block[8 + i] as i32,
            block[16 + i] as i32,
            block[24 + i] as i32,
            block[32 + i] as i32,
            block[40 + i] as i32,
            block[48 + i] as i32,
            block[56 + i] as i32,
        ];
        let o = idct8_pass_c(x, 64, 7, true);
        for (k, &v) in o.iter().enumerate() {
            dst[k * stride + i] = clip_u8(dst[k * stride + i] as i32 + v);
        }
    }
}

/// `vc1_inv_trans_8x4_c`: full 8x4 inverse transform added to `dest`.
///
/// `block` is overwritten with the first-pass intermediate exactly like the
/// C (all 4 rows of 8 words).
pub fn vc1_inv_trans_8x4_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 4));
    for i in 0..4 {
        let base = 8 * i;
        let x = [
            block[base] as i32,
            block[base + 1] as i32,
            block[base + 2] as i32,
            block[base + 3] as i32,
            block[base + 4] as i32,
            block[base + 5] as i32,
            block[base + 6] as i32,
            block[base + 7] as i32,
        ];
        let o = idct8_pass_c(x, 4, 3, false);
        for (k, &v) in o.iter().enumerate() {
            block[base + k] = v as i16;
        }
    }
    for i in 0..8 {
        let x = [
            block[i] as i32,
            block[8 + i] as i32,
            block[16 + i] as i32,
            block[24 + i] as i32,
        ];
        let o = idct4_pass_c(x, 64, 7);
        for (k, &v) in o.iter().enumerate() {
            dst[k * stride + i] = clip_u8(dst[k * stride + i] as i32 + v);
        }
    }
}

/// `vc1_inv_trans_4x4_c`: full 4x4 inverse transform added to `dest`.
///
/// `block` is overwritten with the first-pass intermediate exactly like the
/// C (first 4 words of each of the 4 rows).
pub fn vc1_inv_trans_4x4_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 4, 4));
    for i in 0..4 {
        let base = 8 * i;
        let x = [
            block[base] as i32,
            block[base + 1] as i32,
            block[base + 2] as i32,
            block[base + 3] as i32,
        ];
        let o = idct4_pass_c(x, 4, 3);
        for (k, &v) in o.iter().enumerate() {
            block[base + k] = v as i16;
        }
    }
    for i in 0..4 {
        let x = [
            block[i] as i32,
            block[8 + i] as i32,
            block[16 + i] as i32,
            block[24 + i] as i32,
        ];
        let o = idct4_pass_c(x, 64, 7);
        for (k, &v) in o.iter().enumerate() {
            dst[k * stride + i] = clip_u8(dst[k * stride + i] as i32 + v);
        }
    }
}

// ---------------------------------------------------------------- dispatch

/// `vc1_inv_trans_8x8_dc_c`: SSE2 when available, else C scalar.
pub fn vc1_inv_trans_8x8_dc(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: has_sse2() honors the util force/mask overrides and
            // is_x86_feature_detected!("sse2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch SSE2 on a CPU lacking it; the
            // debug_asserts above guarantee the plane and block bounds.
            unsafe { vc1_inv_trans_8x8_dc_sse2(dst, stride, block) };
            return;
        }
    }
    vc1_inv_trans_8x8_dc_scalar(dst, stride, block);
}

/// `vc1_inv_trans_4x8_dc_c`: SSE2 when available, else C scalar.
pub fn vc1_inv_trans_4x8_dc(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 4, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: feature checks as in `vc1_inv_trans_8x8_dc`; the
            // debug_asserts guarantee the plane and block bounds.
            unsafe { vc1_inv_trans_4x8_dc_sse2(dst, stride, block) };
            return;
        }
    }
    vc1_inv_trans_4x8_dc_scalar(dst, stride, block);
}

/// `vc1_inv_trans_8x4_dc_c`: SSE2 when available, else C scalar.
pub fn vc1_inv_trans_8x4_dc(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 4));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: feature checks as in `vc1_inv_trans_8x8_dc`; the
            // debug_asserts guarantee the plane and block bounds.
            unsafe { vc1_inv_trans_8x4_dc_sse2(dst, stride, block) };
            return;
        }
    }
    vc1_inv_trans_8x4_dc_scalar(dst, stride, block);
}

/// `vc1_inv_trans_4x4_dc_c`: SSE2 when available, else C scalar.
pub fn vc1_inv_trans_4x4_dc(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 4, 4));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: feature checks as in `vc1_inv_trans_8x8_dc`; the
            // debug_asserts guarantee the plane and block bounds.
            unsafe { vc1_inv_trans_4x4_dc_sse2(dst, stride, block) };
            return;
        }
    }
    vc1_inv_trans_4x4_dc_scalar(dst, stride, block);
}

/// `vc1_inv_trans_8x8_c`: AVX2 when available (x86_64), else SSE2, else C
/// scalar.
pub fn vc1_inv_trans_8x8(block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // debug_assert guarantees 64 coefficients.
            unsafe { vc1_inv_trans_8x8_avx2(block) };
            return;
        }
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: feature checks as in `vc1_inv_trans_8x8_dc`; the
            // debug_assert guarantees 64 coefficients.
            unsafe { vc1_inv_trans_8x8_sse2(block) };
            return;
        }
    }
    vc1_inv_trans_8x8_scalar(block);
}

/// `vc1_inv_trans_4x8_c`: SSE2 when available, else C scalar.
///
/// The SSE2 path requires `stride >= 4` (non-overlapping rows): the C
/// second pass walks columns while the SIMD walk is row-batched, which is
/// only equivalent when no two destination rows overlap.
pub fn vc1_inv_trans_4x8(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 4, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2()
            && std::is_x86_feature_detected!("sse2")
            && stride >= 4
        {
            // SAFETY: feature checks as in `vc1_inv_trans_8x8_dc`; the
            // debug_asserts guarantee the plane and block bounds, and
            // stride >= 4 means the destination rows do not overlap.
            unsafe { vc1_inv_trans_4x8_sse2(dst, stride, block) };
            return;
        }
    }
    vc1_inv_trans_4x8_scalar(dst, stride, block);
}

/// `vc1_inv_trans_8x4_c`: SSE2 when available, else C scalar.
///
/// The SSE2 path requires `stride >= 8` (non-overlapping rows): the C
/// second pass walks columns while the SIMD walk is row-batched, which is
/// only equivalent when no two destination rows overlap.
pub fn vc1_inv_trans_8x4(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 4));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && std::is_x86_feature_detected!("sse2") && stride >= 8 {
            // SAFETY: feature checks as in `vc1_inv_trans_8x8_dc`; the
            // debug_asserts guarantee the plane and block bounds, and
            // stride >= 8 means the destination rows do not overlap.
            unsafe { vc1_inv_trans_8x4_sse2(dst, stride, block) };
            return;
        }
    }
    vc1_inv_trans_8x4_scalar(dst, stride, block);
}

/// `vc1_inv_trans_4x4_c`: SSE2 when available, else C scalar.
///
/// The SSE2 path requires `stride >= 4` (non-overlapping rows): the C
/// second pass walks columns while the SIMD walk is row-batched, which is
/// only equivalent when no two destination rows overlap.
pub fn vc1_inv_trans_4x4(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 4, 4));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && std::is_x86_feature_detected!("sse2") && stride >= 4 {
            // SAFETY: feature checks as in `vc1_inv_trans_8x8_dc`; the
            // debug_asserts guarantee the plane and block bounds, and
            // stride >= 4 means the destination rows do not overlap.
            unsafe { vc1_inv_trans_4x4_sse2(dst, stride, block) };
            return;
        }
    }
    vc1_inv_trans_4x4_scalar(dst, stride, block);
}

// ---------------------------------------------------------------- SSE2

/// Truncate 4 i32 lanes to i16 (wrapping, like the C `int16_t` store) and
/// pack them into the low 64 bits. The high 64 bits are a duplicate of the
/// low ones (from `packssdw v, v`) and must be ignored.
///
/// The `<< 16 >> 16` sign-extend trick makes the following `packssdw`
/// exact: every lane is already in `int16_t` range, so no saturation can
/// occur. This is the C truncation, not the asm's saturating pack.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn trunc4_i32_to_i16(v: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
    let t = _mm_slli_epi32(v, 16);
    let t = _mm_srai_epi32(t, 16);
    _mm_packs_epi32(t, t)
}

/// One 1-D 4-point pass on 4 dword lanes (one independent transform per
/// lane). `p02` holds `(x0,x2)` pairs, `p13` `(x1,x3)` pairs.
#[target_feature(enable = "sse2")]
unsafe fn idct4_1d_sse2<const SHIFT: i32>(
    p02: core::arch::x86_64::__m128i,
    p13: core::arch::x86_64::__m128i,
    rnd: i32,
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
    let c17_17 = _mm_setr_epi16(17, 17, 17, 17, 17, 17, 17, 17);
    let c17_m17 = _mm_setr_epi16(17, -17, 17, -17, 17, -17, 17, -17);
    let c22_10 = _mm_setr_epi16(22, 10, 22, 10, 22, 10, 22, 10);
    let cm10_22 = _mm_setr_epi16(-10, 22, -10, 22, -10, 22, -10, 22);
    let r = _mm_set1_epi32(rnd);
    // t1 = 17 * (x0 + x2) + rnd, t2 = 17 * (x0 - x2) + rnd
    let t1 = _mm_add_epi32(_mm_madd_epi16(p02, c17_17), r);
    let t2 = _mm_add_epi32(_mm_madd_epi16(p02, c17_m17), r);
    // t3 = 22 * x1 + 10 * x3, t4 = 22 * x3 - 10 * x1
    let t3 = _mm_madd_epi16(p13, c22_10);
    let t4 = _mm_madd_epi16(p13, cm10_22);
    [
        _mm_srai_epi32::<SHIFT>(_mm_add_epi32(t1, t3)),
        _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(t2, t4)),
        _mm_srai_epi32::<SHIFT>(_mm_add_epi32(t2, t4)),
        _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(t1, t3)),
    ]
}

/// One 1-D 8-point pass on 4 dword lanes (one independent transform per
/// lane). `p04`/`p15`/`p26`/`p37` hold `(x0,x4)`/`(x1,x5)`/`(x2,x6)`/
/// `(x3,x7)` pairs. `extra1` adds the `+1` of the second-pass outputs
/// 4..7.
#[target_feature(enable = "sse2")]
unsafe fn idct8_1d_sse2<const SHIFT: i32>(
    p04: core::arch::x86_64::__m128i,
    p15: core::arch::x86_64::__m128i,
    p26: core::arch::x86_64::__m128i,
    p37: core::arch::x86_64::__m128i,
    rnd: i32,
    extra1: bool,
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
    let c12_12 = _mm_setr_epi16(12, 12, 12, 12, 12, 12, 12, 12);
    let c12_m12 = _mm_setr_epi16(12, -12, 12, -12, 12, -12, 12, -12);
    let c16_6 = _mm_setr_epi16(16, 6, 16, 6, 16, 6, 16, 6);
    let c6_m16 = _mm_setr_epi16(6, -16, 6, -16, 6, -16, 6, -16);
    let c16_9 = _mm_setr_epi16(16, 9, 16, 9, 16, 9, 16, 9);
    let c15_4 = _mm_setr_epi16(15, 4, 15, 4, 15, 4, 15, 4);
    let c15_m16 = _mm_setr_epi16(15, -16, 15, -16, 15, -16, 15, -16);
    let cm4_m9 = _mm_setr_epi16(-4, -9, -4, -9, -4, -9, -4, -9);
    let c9_4 = _mm_setr_epi16(9, 4, 9, 4, 9, 4, 9, 4);
    let cm16_15 = _mm_setr_epi16(-16, 15, -16, 15, -16, 15, -16, 15);
    let c4_15 = _mm_setr_epi16(4, 15, 4, 15, 4, 15, 4, 15);
    let cm9_m16 = _mm_setr_epi16(-9, -16, -9, -16, -9, -16, -9, -16);
    let r = _mm_set1_epi32(rnd);
    let one = _mm_set1_epi32(1);
    // even part
    let t1 = _mm_add_epi32(_mm_madd_epi16(p04, c12_12), r);
    let t2 = _mm_add_epi32(_mm_madd_epi16(p04, c12_m12), r);
    let t3 = _mm_madd_epi16(p26, c16_6);
    let t4 = _mm_madd_epi16(p26, c6_m16);
    let t5 = _mm_add_epi32(t1, t3);
    let t8 = _mm_sub_epi32(t1, t3);
    let t6 = _mm_add_epi32(t2, t4);
    let t7 = _mm_sub_epi32(t2, t4);
    // odd part
    let odd0 = _mm_add_epi32(_mm_madd_epi16(p15, c16_9), _mm_madd_epi16(p37, c15_4));
    let odd1 = _mm_add_epi32(_mm_madd_epi16(p15, c15_m16), _mm_madd_epi16(p37, cm4_m9));
    let odd2 = _mm_add_epi32(_mm_madd_epi16(p15, c9_4), _mm_madd_epi16(p37, cm16_15));
    let odd3 = _mm_add_epi32(_mm_madd_epi16(p15, c4_15), _mm_madd_epi16(p37, cm9_m16));
    let o0 = _mm_add_epi32(t5, odd0);
    let mut o7 = _mm_sub_epi32(t5, odd0);
    let o1 = _mm_add_epi32(t6, odd1);
    let mut o6 = _mm_sub_epi32(t6, odd1);
    let o2 = _mm_add_epi32(t7, odd2);
    let mut o5 = _mm_sub_epi32(t7, odd2);
    let o3 = _mm_add_epi32(t8, odd3);
    let mut o4 = _mm_sub_epi32(t8, odd3);
    if extra1 {
        o7 = _mm_add_epi32(o7, one);
        o6 = _mm_add_epi32(o6, one);
        o5 = _mm_add_epi32(o5, one);
        o4 = _mm_add_epi32(o4, one);
    }
    [
        _mm_srai_epi32::<SHIFT>(o0),
        _mm_srai_epi32::<SHIFT>(o1),
        _mm_srai_epi32::<SHIFT>(o2),
        _mm_srai_epi32::<SHIFT>(o3),
        _mm_srai_epi32::<SHIFT>(o4),
        _mm_srai_epi32::<SHIFT>(o5),
        _mm_srai_epi32::<SHIFT>(o6),
        _mm_srai_epi32::<SHIFT>(o7),
    ]
}

/// Truncate 4 i32 vectors (4 lanes) to i16 and transpose the 4x4 i16
/// matrix. Returns `(f0, f1)` with
/// `f0 = [o0[0],o1[0],o2[0],o3[0], o0[1],o1[1],o2[1],o3[1]]` and `f1` the
/// same for rows 2/3 — i.e. the transposed intermediate with two rows per
/// register.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn trunc_transpose4x4_sse2(
    o0: core::arch::x86_64::__m128i,
    o1: core::arch::x86_64::__m128i,
    o2: core::arch::x86_64::__m128i,
    o3: core::arch::x86_64::__m128i,
) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
    unsafe {
        let a = trunc4_i32_to_i16(o0);
        let b = trunc4_i32_to_i16(o1);
        let c = trunc4_i32_to_i16(o2);
        let d = trunc4_i32_to_i16(o3);
        let e0 = _mm_unpacklo_epi16(a, b);
        let e1 = _mm_unpacklo_epi16(c, d);
        let f0 = _mm_unpacklo_epi32(e0, e1);
        let f1 = _mm_unpackhi_epi32(e0, e1);
        (f0, f1)
    }
}

/// `ff_vc1_inv_trans_8x8_dc_sse2`: saturating add/sub of the splatted DC.
#[target_feature(enable = "sse2")]
unsafe fn vc1_inv_trans_8x8_dc_sse2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, block.len() >= 64 and that dst covers
    // an 8x8 plane. Only block[0] is read; each row loads/stores exactly 8
    // bytes inside the plane.
    unsafe {
        let mut dc = block[0] as i32;
        dc = (3 * dc + 1) >> 1;
        dc = (3 * dc + 16) >> 5;
        // packuswb of the i16 splat: saturate to [0,255]; the negative splat
        // is the saturate of -dc. adds_epu8 then subs_epu8 equals
        // av_clip_uint8(dest + dc) exactly (see module docs).
        let m0 = _mm_set1_epi8(dc.clamp(0, 255) as i8);
        let m1 = _mm_set1_epi8((-dc).clamp(0, 255) as i8);
        let dp = dst.as_mut_ptr();
        for y in 0..8 {
            let p = dp.add(y * stride);
            let v = _mm_loadl_epi64(p as *const __m128i);
            let r = _mm_subs_epu8(_mm_adds_epu8(v, m0), m1);
            _mm_storel_epi64(p as *mut __m128i, r);
        }
    }
}

/// `ff_vc1_inv_trans_4x8_dc_sse2`.
#[target_feature(enable = "sse2")]
unsafe fn vc1_inv_trans_4x8_dc_sse2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, block.len() >= 64 and that dst covers
    // a 4x8 plane. Only block[0] is read; each row loads/stores exactly 4
    // bytes inside the plane.
    unsafe {
        let mut dc = block[0] as i32;
        dc = (17 * dc + 4) >> 3;
        dc = (12 * dc + 64) >> 7;
        let m0 = _mm_set1_epi8(dc.clamp(0, 255) as i8);
        let m1 = _mm_set1_epi8((-dc).clamp(0, 255) as i8);
        let dp = dst.as_mut_ptr();
        for y in 0..8 {
            let p = dp.add(y * stride);
            let v = _mm_cvtsi32_si128((p as *const u32).read_unaligned() as i32);
            let r = _mm_subs_epu8(_mm_adds_epu8(v, m0), m1);
            (p as *mut u32).write_unaligned(_mm_cvtsi128_si32(r) as u32);
        }
    }
}

/// `ff_vc1_inv_trans_8x4_dc_sse2`.
#[target_feature(enable = "sse2")]
unsafe fn vc1_inv_trans_8x4_dc_sse2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, block.len() >= 64 and that dst covers
    // an 8x4 plane. Only block[0] is read; each row loads/stores exactly 8
    // bytes inside the plane.
    unsafe {
        let mut dc = block[0] as i32;
        dc = (3 * dc + 1) >> 1;
        dc = (17 * dc + 64) >> 7;
        let m0 = _mm_set1_epi8(dc.clamp(0, 255) as i8);
        let m1 = _mm_set1_epi8((-dc).clamp(0, 255) as i8);
        let dp = dst.as_mut_ptr();
        for y in 0..4 {
            let p = dp.add(y * stride);
            let v = _mm_loadl_epi64(p as *const __m128i);
            let r = _mm_subs_epu8(_mm_adds_epu8(v, m0), m1);
            _mm_storel_epi64(p as *mut __m128i, r);
        }
    }
}

/// `ff_vc1_inv_trans_4x4_dc_sse2`.
#[target_feature(enable = "sse2")]
unsafe fn vc1_inv_trans_4x4_dc_sse2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, block.len() >= 64 and that dst covers
    // a 4x4 plane. Only block[0] is read; each row loads/stores exactly 4
    // bytes inside the plane.
    unsafe {
        let mut dc = block[0] as i32;
        dc = (17 * dc + 4) >> 3;
        dc = (17 * dc + 64) >> 7;
        let m0 = _mm_set1_epi8(dc.clamp(0, 255) as i8);
        let m1 = _mm_set1_epi8((-dc).clamp(0, 255) as i8);
        let dp = dst.as_mut_ptr();
        for y in 0..4 {
            let p = dp.add(y * stride);
            let v = _mm_cvtsi32_si128((p as *const u32).read_unaligned() as i32);
            let r = _mm_subs_epu8(_mm_adds_epu8(v, m0), m1);
            (p as *mut u32).write_unaligned(_mm_cvtsi128_si32(r) as u32);
        }
    }
}

/// Load 4 rows of 4 int16 (row `base + r` at `block[8*(base+r)]`) and build
/// the `(x0,x2)` / `(x1,x3)` pair vectors, one dword lane per row.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load4x4_pairs_sse2(
    bp: *const i16,
    base: usize,
) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees rows base..base+4 exist (block.len() >= 64)
    // and SSE2. Each load reads 8 bytes = the 4 valid words of the row.
    unsafe {
        let r0 = _mm_loadl_epi64(bp.add(8 * base) as *const __m128i);
        let r1 = _mm_loadl_epi64(bp.add(8 * base + 8) as *const __m128i);
        let r2 = _mm_loadl_epi64(bp.add(8 * base + 16) as *const __m128i);
        let r3 = _mm_loadl_epi64(bp.add(8 * base + 24) as *const __m128i);
        let t0 = _mm_unpacklo_epi16(r0, r1);
        let t1 = _mm_unpacklo_epi16(r2, r3);
        let u0 = _mm_unpacklo_epi32(t0, t1);
        let u1 = _mm_unpackhi_epi32(t0, t1);
        (_mm_unpacklo_epi16(u0, u1), _mm_unpackhi_epi16(u0, u1))
    }
}

/// Store the 4x4 transposed intermediate `f0`/`f1` (from
/// `trunc_transpose4x4_sse2`) back to `block` in the C layout:
/// `block[8*r + k] = o_k[r]` for r, k in 0..4.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store_intermediate4x4_sse2(
    bp: *mut i16,
    base: usize,
    f0: core::arch::x86_64::__m128i,
    f1: core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees rows base..base+4 exist (block.len() >= 64)
    // and SSE2. Each store writes exactly the 4 valid words of a row.
    unsafe {
        _mm_storel_epi64(bp.add(8 * base) as *mut __m128i, f0);
        _mm_storel_epi64(bp.add(8 * base + 8) as *mut __m128i, _mm_srli_si128(f0, 8));
        _mm_storel_epi64(bp.add(8 * base + 16) as *mut __m128i, f1);
        _mm_storel_epi64(bp.add(8 * base + 24) as *mut __m128i, _mm_srli_si128(f1, 8));
    }
}

/// Add the 4 clipped transform results `o` (i32 lanes) to the 4 bytes of
/// `dest` row `row` and store them back.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn add_row4_clip_sse2(
    dp: *mut u8,
    row: usize,
    stride: usize,
    o: core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees the plane covers (rows-1)*stride + 4 bytes
    // and row < rows; SSE2 guaranteed.
    unsafe {
        let p = dp.add(row * stride);
        let d = _mm_cvtsi32_si128((p as *const u32).read_unaligned() as i32);
        let zero = _mm_setzero_si128();
        let d16 = _mm_unpacklo_epi8(d, zero);
        let d32 = _mm_unpacklo_epi16(d16, zero);
        let sum = _mm_add_epi32(d32, o);
        // packssdw + packuswb == clamp(v, 0, 255) for any i32 lane.
        let p16 = _mm_packs_epi32(sum, sum);
        let p8 = _mm_packus_epi16(p16, p16);
        (p as *mut u32).write_unaligned(_mm_cvtsi128_si32(p8) as u32);
    }
}

/// `ff_vc1_inv_trans_4x4_sse2`.
#[target_feature(enable = "sse2")]
unsafe fn vc1_inv_trans_4x4_sse2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, block.len() >= 64 and that dst covers
    // a 4x4 plane. All block accesses stay within the first 32 coefficients.
    unsafe {
        let bp = block.as_mut_ptr();
        let (p02, p13) = load4x4_pairs_sse2(bp, 0);
        let o = idct4_1d_sse2::<3>(p02, p13, 4);
        let (f0, f1) = trunc_transpose4x4_sse2(o[0], o[1], o[2], o[3]);
        // The C overwrites block with the first-pass intermediate.
        store_intermediate4x4_sse2(bp, 0, f0, f1);
        // Second pass: (x0,x2)/(x1,x3) pairs of the transposed intermediate.
        let q02 = _mm_unpacklo_epi16(f0, f1);
        let q13 = _mm_unpackhi_epi16(f0, f1);
        let p = idct4_1d_sse2::<7>(q02, q13, 64);
        let dp = dst.as_mut_ptr();
        for (k, &o) in p.iter().enumerate() {
            add_row4_clip_sse2(dp, k, stride, o);
        }
    }
}

/// `ff_vc1_inv_trans_4x8_sse2`.
#[target_feature(enable = "sse2")]
unsafe fn vc1_inv_trans_4x8_sse2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, block.len() >= 64 and that dst covers
    // a 4x8 plane. All block accesses stay within the first 64 coefficients.
    unsafe {
        let bp = block.as_mut_ptr();
        // First pass: 8 rows of 4, two batches of 4 rows.
        let (p02a, p13a) = load4x4_pairs_sse2(bp, 0);
        let oa = idct4_1d_sse2::<3>(p02a, p13a, 4);
        let (p02b, p13b) = load4x4_pairs_sse2(bp, 4);
        let ob = idct4_1d_sse2::<3>(p02b, p13b, 4);
        let (f0a, f1a) = trunc_transpose4x4_sse2(oa[0], oa[1], oa[2], oa[3]);
        let (f0b, f1b) = trunc_transpose4x4_sse2(ob[0], ob[1], ob[2], ob[3]);
        // The C overwrites block with the first-pass intermediate.
        store_intermediate4x4_sse2(bp, 0, f0a, f1a);
        store_intermediate4x4_sse2(bp, 4, f0b, f1b);
        // Second pass: 4 columns of 8, (x0,x4)..(x3,x7) pairs.
        let p04 = _mm_unpacklo_epi16(f0a, f0b);
        let p15 = _mm_unpackhi_epi16(f0a, f0b);
        let p26 = _mm_unpacklo_epi16(f1a, f1b);
        let p37 = _mm_unpackhi_epi16(f1a, f1b);
        let p = idct8_1d_sse2::<7>(p04, p15, p26, p37, 64, true);
        let dp = dst.as_mut_ptr();
        for (k, &o) in p.iter().enumerate() {
            add_row4_clip_sse2(dp, k, stride, o);
        }
    }
}

/// Transpose the 8x4 i16 matrix `o[0..7]` (each 4 i16 in the low 64 bits)
/// into `x0..x3`, each 8 i16: `x_r[j] = o_j[r]`.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x4_i16(
    o: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
    let t0 = _mm_unpacklo_epi16(o[0], o[1]);
    let t1 = _mm_unpacklo_epi16(o[2], o[3]);
    let t2 = _mm_unpacklo_epi16(o[4], o[5]);
    let t3 = _mm_unpacklo_epi16(o[6], o[7]);
    let u0 = _mm_unpacklo_epi32(t0, t1);
    let u1 = _mm_unpackhi_epi32(t0, t1);
    let u2 = _mm_unpacklo_epi32(t2, t3);
    let u3 = _mm_unpackhi_epi32(t2, t3);
    [
        _mm_unpacklo_epi64(u0, u2),
        _mm_unpackhi_epi64(u0, u2),
        _mm_unpacklo_epi64(u1, u3),
        _mm_unpackhi_epi64(u1, u3),
    ]
}

/// Add the 8 clipped transform results `o` (i32 lanes) to the 8 bytes of
/// `dest` row `row` and store them back.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn add_row8_clip_sse2(
    dp: *mut u8,
    row: usize,
    stride: usize,
    o: [core::arch::x86_64::__m128i; 2],
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees the plane covers (rows-1)*stride + 8 bytes
    // and row < rows; SSE2 guaranteed.
    unsafe {
        let p = dp.add(row * stride);
        let d = _mm_loadl_epi64(p as *const __m128i);
        let zero = _mm_setzero_si128();
        let d16 = _mm_unpacklo_epi8(d, zero);
        let dlo = _mm_unpacklo_epi16(d16, zero);
        let dhi = _mm_unpackhi_epi16(d16, zero);
        let sum_lo = _mm_add_epi32(dlo, o[0]);
        let sum_hi = _mm_add_epi32(dhi, o[1]);
        // packssdw + packuswb == clamp(v, 0, 255) for any i32 lane.
        let p16 = _mm_packs_epi32(sum_lo, sum_hi);
        let p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64(p as *mut __m128i, p8);
    }
}

/// `ff_vc1_inv_trans_8x4_sse2`.
#[target_feature(enable = "sse2")]
unsafe fn vc1_inv_trans_8x4_sse2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, block.len() >= 64 and that dst covers
    // an 8x4 plane. All block accesses stay within the first 32 coefficients.
    unsafe {
        let bp = block.as_mut_ptr();
        // First pass: 4 rows of 8. Per-row (x0,x4)..(x3,x7) pairs, then a
        // 4x4 dword transpose so each lane is one row.
        let r0 = _mm_loadu_si128(bp as *const __m128i);
        let r1 = _mm_loadu_si128(bp.add(8) as *const __m128i);
        let r2 = _mm_loadu_si128(bp.add(16) as *const __m128i);
        let r3 = _mm_loadu_si128(bp.add(24) as *const __m128i);
        let s0 = _mm_shuffle_epi32(r0, 0x4E);
        let s1 = _mm_shuffle_epi32(r1, 0x4E);
        let s2 = _mm_shuffle_epi32(r2, 0x4E);
        let s3 = _mm_shuffle_epi32(r3, 0x4E);
        let a = _mm_unpacklo_epi16(r0, s0);
        let b = _mm_unpacklo_epi16(r1, s1);
        let c = _mm_unpacklo_epi16(r2, s2);
        let d = _mm_unpacklo_epi16(r3, s3);
        let t0 = _mm_unpacklo_epi32(a, b);
        let t1 = _mm_unpackhi_epi32(a, b);
        let t2 = _mm_unpacklo_epi32(c, d);
        let t3 = _mm_unpackhi_epi32(c, d);
        let p04 = _mm_unpacklo_epi64(t0, t2);
        let p15 = _mm_unpackhi_epi64(t0, t2);
        let p26 = _mm_unpacklo_epi64(t1, t3);
        let p37 = _mm_unpackhi_epi64(t1, t3);
        let o = idct8_1d_sse2::<3>(p04, p15, p26, p37, 4, false);
        let o16 = [
            trunc4_i32_to_i16(o[0]),
            trunc4_i32_to_i16(o[1]),
            trunc4_i32_to_i16(o[2]),
            trunc4_i32_to_i16(o[3]),
            trunc4_i32_to_i16(o[4]),
            trunc4_i32_to_i16(o[5]),
            trunc4_i32_to_i16(o[6]),
            trunc4_i32_to_i16(o[7]),
        ];
        let x = transpose8x4_i16(o16);
        // The C overwrites block with the first-pass intermediate (all 4
        // rows).
        _mm_storeu_si128(bp as *mut __m128i, x[0]);
        _mm_storeu_si128(bp.add(8) as *mut __m128i, x[1]);
        _mm_storeu_si128(bp.add(16) as *mut __m128i, x[2]);
        _mm_storeu_si128(bp.add(24) as *mut __m128i, x[3]);
        // Second pass: 8 columns of 4, two batches of 4 columns.
        let q02lo = _mm_unpacklo_epi16(x[0], x[2]);
        let q02hi = _mm_unpackhi_epi16(x[0], x[2]);
        let q13lo = _mm_unpacklo_epi16(x[1], x[3]);
        let q13hi = _mm_unpackhi_epi16(x[1], x[3]);
        let pa = idct4_1d_sse2::<7>(q02lo, q13lo, 64);
        let pb = idct4_1d_sse2::<7>(q02hi, q13hi, 64);
        let dp = dst.as_mut_ptr();
        for k in 0..4 {
            add_row8_clip_sse2(dp, k, stride, [pa[k], pb[k]]);
        }
    }
}

/// `ff_vc1_inv_trans_8x8_sse2`.
#[target_feature(enable = "sse2")]
unsafe fn vc1_inv_trans_8x8_sse2(block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2 and block.len() >= 64. All loads and
    // stores are unaligned and stay within the 64 coefficients.
    unsafe {
        let bp = block.as_mut_ptr();
        let r0 = _mm_loadu_si128(bp as *const __m128i);
        let r1 = _mm_loadu_si128(bp.add(8) as *const __m128i);
        let r2 = _mm_loadu_si128(bp.add(16) as *const __m128i);
        let r3 = _mm_loadu_si128(bp.add(24) as *const __m128i);
        let r4 = _mm_loadu_si128(bp.add(32) as *const __m128i);
        let r5 = _mm_loadu_si128(bp.add(40) as *const __m128i);
        let r6 = _mm_loadu_si128(bp.add(48) as *const __m128i);
        let r7 = _mm_loadu_si128(bp.add(56) as *const __m128i);
        // First pass: down the columns, two batches of 4 columns.
        let p04a = _mm_unpacklo_epi16(r0, r4);
        let p15a = _mm_unpacklo_epi16(r1, r5);
        let p26a = _mm_unpacklo_epi16(r2, r6);
        let p37a = _mm_unpacklo_epi16(r3, r7);
        let oa = idct8_1d_sse2::<3>(p04a, p15a, p26a, p37a, 4, false);
        let p04b = _mm_unpackhi_epi16(r0, r4);
        let p15b = _mm_unpackhi_epi16(r1, r5);
        let p26b = _mm_unpackhi_epi16(r2, r6);
        let p37b = _mm_unpackhi_epi16(r3, r7);
        let ob = idct8_1d_sse2::<3>(p04b, p15b, p26b, p37b, 4, false);
        // Truncate + transpose + pair for the second pass (two batches of 4
        // transforms).
        let (f0a, f1a) = trunc_transpose4x4_sse2(oa[0], oa[1], oa[2], oa[3]);
        let (f0b, f1b) = trunc_transpose4x4_sse2(ob[0], ob[1], ob[2], ob[3]);
        let (g0a, g1a) = trunc_transpose4x4_sse2(oa[4], oa[5], oa[6], oa[7]);
        let (g0b, g1b) = trunc_transpose4x4_sse2(ob[4], ob[5], ob[6], ob[7]);
        let q04a = _mm_unpacklo_epi16(f0a, f0b);
        let q15a = _mm_unpackhi_epi16(f0a, f0b);
        let q26a = _mm_unpacklo_epi16(f1a, f1b);
        let q37a = _mm_unpackhi_epi16(f1a, f1b);
        let pa = idct8_1d_sse2::<7>(q04a, q15a, q26a, q37a, 64, true);
        let q04b = _mm_unpacklo_epi16(g0a, g0b);
        let q15b = _mm_unpackhi_epi16(g0a, g0b);
        let q26b = _mm_unpacklo_epi16(g1a, g1b);
        let q37b = _mm_unpackhi_epi16(g1a, g1b);
        let pb = idct8_1d_sse2::<7>(q04b, q15b, q26b, q37b, 64, true);
        // Store the final block (rows of 8 int16).
        for k in 0..8 {
            let lo = trunc4_i32_to_i16(pa[k]);
            let hi = trunc4_i32_to_i16(pb[k]);
            let row = _mm_unpacklo_epi64(lo, hi);
            _mm_storeu_si128(bp.add(8 * k) as *mut __m128i, row);
        }
    }
}

// ---------------------------------------------------------------- AVX2

/// One 1-D 8-point pass on 8 dword lanes (one independent transform per
/// lane). AVX2 twin of `idct8_1d_sse2`.
#[target_feature(enable = "avx2")]
unsafe fn idct8_1d_avx2<const SHIFT: i32>(
    p04: core::arch::x86_64::__m256i,
    p15: core::arch::x86_64::__m256i,
    p26: core::arch::x86_64::__m256i,
    p37: core::arch::x86_64::__m256i,
    rnd: i32,
    extra1: bool,
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic; AVX2 guaranteed by the caller.
    let c12_12 = _mm256_setr_epi16(
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    );
    let c12_m12 = _mm256_setr_epi16(
        12, -12, 12, -12, 12, -12, 12, -12, 12, -12, 12, -12, 12, -12, 12, -12,
    );
    let c16_6 = _mm256_setr_epi16(
        16, 6, 16, 6, 16, 6, 16, 6, 16, 6, 16, 6, 16, 6, 16, 6,
    );
    let c6_m16 = _mm256_setr_epi16(
        6, -16, 6, -16, 6, -16, 6, -16, 6, -16, 6, -16, 6, -16, 6, -16,
    );
    let c16_9 = _mm256_setr_epi16(
        16, 9, 16, 9, 16, 9, 16, 9, 16, 9, 16, 9, 16, 9, 16, 9,
    );
    let c15_4 = _mm256_setr_epi16(
        15, 4, 15, 4, 15, 4, 15, 4, 15, 4, 15, 4, 15, 4, 15, 4,
    );
    let c15_m16 = _mm256_setr_epi16(
        15, -16, 15, -16, 15, -16, 15, -16, 15, -16, 15, -16, 15, -16, 15, -16,
    );
    let cm4_m9 = _mm256_setr_epi16(
        -4, -9, -4, -9, -4, -9, -4, -9, -4, -9, -4, -9, -4, -9, -4, -9,
    );
    let c9_4 = _mm256_setr_epi16(
        9, 4, 9, 4, 9, 4, 9, 4, 9, 4, 9, 4, 9, 4, 9, 4,
    );
    let cm16_15 = _mm256_setr_epi16(
        -16, 15, -16, 15, -16, 15, -16, 15, -16, 15, -16, 15, -16, 15, -16, 15,
    );
    let c4_15 = _mm256_setr_epi16(
        4, 15, 4, 15, 4, 15, 4, 15, 4, 15, 4, 15, 4, 15, 4, 15,
    );
    let cm9_m16 = _mm256_setr_epi16(
        -9, -16, -9, -16, -9, -16, -9, -16, -9, -16, -9, -16, -9, -16, -9, -16,
    );
    let r = _mm256_set1_epi32(rnd);
    let one = _mm256_set1_epi32(1);
    let t1 = _mm256_add_epi32(_mm256_madd_epi16(p04, c12_12), r);
    let t2 = _mm256_add_epi32(_mm256_madd_epi16(p04, c12_m12), r);
    let t3 = _mm256_madd_epi16(p26, c16_6);
    let t4 = _mm256_madd_epi16(p26, c6_m16);
    let t5 = _mm256_add_epi32(t1, t3);
    let t8 = _mm256_sub_epi32(t1, t3);
    let t6 = _mm256_add_epi32(t2, t4);
    let t7 = _mm256_sub_epi32(t2, t4);
    let odd0 = _mm256_add_epi32(_mm256_madd_epi16(p15, c16_9), _mm256_madd_epi16(p37, c15_4));
    let odd1 = _mm256_add_epi32(_mm256_madd_epi16(p15, c15_m16), _mm256_madd_epi16(p37, cm4_m9));
    let odd2 = _mm256_add_epi32(_mm256_madd_epi16(p15, c9_4), _mm256_madd_epi16(p37, cm16_15));
    let odd3 = _mm256_add_epi32(_mm256_madd_epi16(p15, c4_15), _mm256_madd_epi16(p37, cm9_m16));
    let o0 = _mm256_add_epi32(t5, odd0);
    let mut o7 = _mm256_sub_epi32(t5, odd0);
    let o1 = _mm256_add_epi32(t6, odd1);
    let mut o6 = _mm256_sub_epi32(t6, odd1);
    let o2 = _mm256_add_epi32(t7, odd2);
    let mut o5 = _mm256_sub_epi32(t7, odd2);
    let o3 = _mm256_add_epi32(t8, odd3);
    let mut o4 = _mm256_sub_epi32(t8, odd3);
    if extra1 {
        o7 = _mm256_add_epi32(o7, one);
        o6 = _mm256_add_epi32(o6, one);
        o5 = _mm256_add_epi32(o5, one);
        o4 = _mm256_add_epi32(o4, one);
    }
    [
        _mm256_srai_epi32::<SHIFT>(o0),
        _mm256_srai_epi32::<SHIFT>(o1),
        _mm256_srai_epi32::<SHIFT>(o2),
        _mm256_srai_epi32::<SHIFT>(o3),
        _mm256_srai_epi32::<SHIFT>(o4),
        _mm256_srai_epi32::<SHIFT>(o5),
        _mm256_srai_epi32::<SHIFT>(o6),
        _mm256_srai_epi32::<SHIFT>(o7),
    ]
}

/// Truncate 8 i32 lanes to i16 (wrapping) and pack them into a __m128i.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn trunc8_i32_to_i16(v: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic; AVX2 guaranteed by the caller.
    let t = _mm256_slli_epi32(v, 16);
    let t = _mm256_srai_epi32(t, 16);
    let lo = _mm256_castsi256_si128(t);
    let hi = _mm256_extracti128_si256::<1>(t);
    _mm_packs_epi32(lo, hi)
}

/// Transpose the 8x8 i16 matrix `o[0..7]` (each 8 i16) into `t[0..7]`
/// with `t_r[j] = o_j[r]`.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x8_i16(
    o: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
    let t0 = _mm_unpacklo_epi16(o[0], o[1]);
    let t1 = _mm_unpackhi_epi16(o[0], o[1]);
    let t2 = _mm_unpacklo_epi16(o[2], o[3]);
    let t3 = _mm_unpackhi_epi16(o[2], o[3]);
    let t4 = _mm_unpacklo_epi16(o[4], o[5]);
    let t5 = _mm_unpackhi_epi16(o[4], o[5]);
    let t6 = _mm_unpacklo_epi16(o[6], o[7]);
    let t7 = _mm_unpackhi_epi16(o[6], o[7]);
    let s0 = _mm_unpacklo_epi32(t0, t2);
    let s1 = _mm_unpackhi_epi32(t0, t2);
    let s2 = _mm_unpacklo_epi32(t1, t3);
    let s3 = _mm_unpackhi_epi32(t1, t3);
    let s4 = _mm_unpacklo_epi32(t4, t6);
    let s5 = _mm_unpackhi_epi32(t4, t6);
    let s6 = _mm_unpacklo_epi32(t5, t7);
    let s7 = _mm_unpackhi_epi32(t5, t7);
    [
        _mm_unpacklo_epi64(s0, s4),
        _mm_unpackhi_epi64(s0, s4),
        _mm_unpacklo_epi64(s1, s5),
        _mm_unpackhi_epi64(s1, s5),
        _mm_unpacklo_epi64(s2, s6),
        _mm_unpackhi_epi64(s2, s6),
        _mm_unpacklo_epi64(s3, s7),
        _mm_unpackhi_epi64(s3, s7),
    ]
}

/// `ff_vc1_inv_trans_8x8_avx2`: 8 columns in parallel.
#[target_feature(enable = "avx2")]
unsafe fn vc1_inv_trans_8x8_avx2(block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and block.len() >= 64. All loads and
    // stores are unaligned and stay within the 64 coefficients.
    unsafe {
        let bp = block.as_mut_ptr();
        let r0 = _mm_loadu_si128(bp as *const __m128i);
        let r1 = _mm_loadu_si128(bp.add(8) as *const __m128i);
        let r2 = _mm_loadu_si128(bp.add(16) as *const __m128i);
        let r3 = _mm_loadu_si128(bp.add(24) as *const __m128i);
        let r4 = _mm_loadu_si128(bp.add(32) as *const __m128i);
        let r5 = _mm_loadu_si128(bp.add(40) as *const __m128i);
        let r6 = _mm_loadu_si128(bp.add(48) as *const __m128i);
        let r7 = _mm_loadu_si128(bp.add(56) as *const __m128i);
        // First pass: down the columns, all 8 in parallel. The low 128-bit
        // lane holds columns 0-3, the high lane columns 4-7.
        let p04 = _mm256_set_m128i(_mm_unpackhi_epi16(r0, r4), _mm_unpacklo_epi16(r0, r4));
        let p15 = _mm256_set_m128i(_mm_unpackhi_epi16(r1, r5), _mm_unpacklo_epi16(r1, r5));
        let p26 = _mm256_set_m128i(_mm_unpackhi_epi16(r2, r6), _mm_unpacklo_epi16(r2, r6));
        let p37 = _mm256_set_m128i(_mm_unpackhi_epi16(r3, r7), _mm_unpacklo_epi16(r3, r7));
        let o = idct8_1d_avx2::<3>(p04, p15, p26, p37, 4, false);
        let o16 = [
            trunc8_i32_to_i16(o[0]),
            trunc8_i32_to_i16(o[1]),
            trunc8_i32_to_i16(o[2]),
            trunc8_i32_to_i16(o[3]),
            trunc8_i32_to_i16(o[4]),
            trunc8_i32_to_i16(o[5]),
            trunc8_i32_to_i16(o[6]),
            trunc8_i32_to_i16(o[7]),
        ];
        let t = transpose8x8_i16(o16);
        // Second pass: 8 transforms in parallel.
        let q04 = _mm256_set_m128i(_mm_unpackhi_epi16(t[0], t[4]), _mm_unpacklo_epi16(t[0], t[4]));
        let q15 = _mm256_set_m128i(_mm_unpackhi_epi16(t[1], t[5]), _mm_unpacklo_epi16(t[1], t[5]));
        let q26 = _mm256_set_m128i(_mm_unpackhi_epi16(t[2], t[6]), _mm_unpacklo_epi16(t[2], t[6]));
        let q37 = _mm256_set_m128i(_mm_unpackhi_epi16(t[3], t[7]), _mm_unpacklo_epi16(t[3], t[7]));
        let p = idct8_1d_avx2::<7>(q04, q15, q26, q37, 64, true);
        for (k, &o) in p.iter().enumerate() {
            let row = trunc8_i32_to_i16(o);
            _mm_storeu_si128(bp.add(8 * k) as *mut __m128i, row);
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern_i16(n: usize, seed: u32) -> Vec<i16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 16) as i16
            })
            .collect()
    }

    fn pattern_u8(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn dc_matches_scalar() {
        for stride in [8usize, 12, 16, 33] {
            for &dc in &[i16::MIN, -9248, -2048, -1, 0, 1, 2048, 9248, i16::MAX] {
                let mut ba = [0i16; 64];
                let mut bb = [0i16; 64];
                ba[0] = dc;
                bb[0] = dc;
                let len = 7 * stride + 8;
                let init = pattern_u8(len, 5);
                let mut da = init.clone();
                let mut db = init.clone();
                vc1_inv_trans_8x8_dc_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_8x8_dc(&mut db, stride, &mut bb);
                assert_eq!(da, db, "8x8 stride={stride} dc={dc}");
                assert_eq!(ba, bb);

                let len = 7 * stride + 4;
                let init = pattern_u8(len, 6);
                let mut da = init.clone();
                let mut db = init.clone();
                vc1_inv_trans_4x8_dc_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_4x8_dc(&mut db, stride, &mut bb);
                assert_eq!(da, db, "4x8 stride={stride} dc={dc}");

                let len = 3 * stride + 8;
                let init = pattern_u8(len, 7);
                let mut da = init.clone();
                let mut db = init.clone();
                vc1_inv_trans_8x4_dc_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_8x4_dc(&mut db, stride, &mut bb);
                assert_eq!(da, db, "8x4 stride={stride} dc={dc}");

                let len = 3 * stride + 4;
                let init = pattern_u8(len, 8);
                let mut da = init.clone();
                let mut db = init.clone();
                vc1_inv_trans_4x4_dc_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_4x4_dc(&mut db, stride, &mut bb);
                assert_eq!(da, db, "4x4 stride={stride} dc={dc}");
            }
        }
    }

    #[test]
    fn full_transforms_match_scalar() {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
            let block = pattern_i16(64, seed);
            let mut ba = block.clone();
            let mut bb = block.clone();
            vc1_inv_trans_8x8_scalar(&mut ba);
            vc1_inv_trans_8x8(&mut bb);
            assert_eq!(ba, bb, "8x8 seed={seed}");

            for stride in [8usize, 12, 33] {
                let len = 7 * stride + 8;
                let init = pattern_u8(len, seed ^ 0x1234);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block.clone();
                let mut bb = block.clone();
                vc1_inv_trans_8x4_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_8x4(&mut db, stride, &mut bb);
                assert_eq!(da, db, "8x4 stride={stride} seed={seed}");
                assert_eq!(ba, bb, "8x4 block stride={stride} seed={seed}");

                let len = 7 * stride + 4;
                let init = pattern_u8(len, seed ^ 0x2345);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block.clone();
                let mut bb = block.clone();
                vc1_inv_trans_4x8_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_4x8(&mut db, stride, &mut bb);
                assert_eq!(da, db, "4x8 stride={stride} seed={seed}");
                assert_eq!(ba, bb, "4x8 block stride={stride} seed={seed}");

                let len = 3 * stride + 4;
                let init = pattern_u8(len, seed ^ 0x3456);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block.clone();
                let mut bb = block.clone();
                vc1_inv_trans_4x4_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_4x4(&mut db, stride, &mut bb);
                assert_eq!(da, db, "4x4 stride={stride} seed={seed}");
                assert_eq!(ba, bb, "4x4 block stride={stride} seed={seed}");
            }
        }
    }

    #[test]
    fn extreme_blocks_match_scalar() {
        // Out-of-spec coefficients: catches saturating-pack vs truncation.
        let blocks: Vec<Vec<i16>> = vec![
            vec![i16::MAX; 64],
            vec![i16::MIN; 64],
            vec![1i16; 64],
            vec![-1i16; 64],
            (0..64)
                .map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN })
                .collect(),
            (0..64).map(|i| (i as i16).wrapping_mul(997)).collect(),
            (0..64)
                .map(|i| if (i / 8 + i % 8) % 2 == 0 { 12345 } else { -23456 })
                .collect(),
        ];
        for block in &blocks {
            let mut ba = block.clone();
            let mut bb = block.clone();
            vc1_inv_trans_8x8_scalar(&mut ba);
            vc1_inv_trans_8x8(&mut bb);
            assert_eq!(ba, bb, "8x8 extreme");

            for stride in [8usize, 11] {
                let len = 7 * stride + 8;
                let init = pattern_u8(len, 0x9999);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block.clone();
                let mut bb = block.clone();
                vc1_inv_trans_8x4_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_8x4(&mut db, stride, &mut bb);
                assert_eq!(da, db, "8x4 extreme stride={stride}");
                assert_eq!(ba, bb);

                let len = 7 * stride + 4;
                let init = pattern_u8(len, 0xAAAA);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block.clone();
                let mut bb = block.clone();
                vc1_inv_trans_4x8_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_4x8(&mut db, stride, &mut bb);
                assert_eq!(da, db, "4x8 extreme stride={stride}");
                assert_eq!(ba, bb);

                let len = 3 * stride + 4;
                let init = pattern_u8(len, 0xBBBB);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block.clone();
                let mut bb = block.clone();
                vc1_inv_trans_4x4_scalar(&mut da, stride, &mut ba);
                vc1_inv_trans_4x4(&mut db, stride, &mut bb);
                assert_eq!(da, db, "4x4 extreme stride={stride}");
                assert_eq!(ba, bb);
            }
        }
    }
}
