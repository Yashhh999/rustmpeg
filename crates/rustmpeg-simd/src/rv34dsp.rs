//! RV30/40 decoder DSP kernels from `libavcodec/x86/rv34dsp.asm` and the C
//! reference `libavcodec/rv34dsp.c` (release/9.1).
//!
//! Upstream x86 symbols registered by `ff_rv34dsp_init_x86()`
//! (`libavcodec/x86/rv34dsp_init.c`):
//!
//! - `ff_rv34_idct_dc_noround_sse2` ← C `rv34_inv_transform_dc_noround_c`
//!   (SSE2, registered under `EXTERNAL_SSE2`).
//! - `ff_rv34_idct_dc_add_sse2` / `ff_rv34_idct_dc_add_sse4`
//!   ← C `rv34_idct_dc_add_c` (SSE2 under `EXTERNAL_SSE2`, then re-registered
//!   with the SSE4 variant under `EXTERNAL_SSE4`).
//! - `ff_rv34_idct_add_ssse3` ← C `rv34_idct_add_c` (SSSE3, registered under
//!   `EXTERNAL_SSSE3`).
//!
//! The C reference additionally defines `rv34_inv_transform_noround_c` (the
//! full 4x4 inverse transform, no rounding).  It has **no** upstream x86 SIMD
//! instantiation (only ARM/RISCV provide it), so this module ports it to a
//! scalar reference plus an exact SSE4.1 kernel of its own.
//!
//! # Bit-exactness — the central trap
//!
//! The upstream x86 asm is **not** bit-exact with the C reference for
//! arbitrary `int16_t` blocks / `int` DC values; it is only exact for the
//! narrower range that real decoder output is designed to satisfy:
//!
//! - `ff_rv34_idct_add_ssse3` performs the row transform with 16-bit
//!   *saturating* adds/subs (`paddsw`/`psubsw`) and 16-bit *wrapping*
//!   multiplies (`pmullw`).  The C reference (`rv34_row_transform`) computes
//!   every intermediate in `int`.  For example `block[8] = 3000` gives
//!   `z0 = 13*(block[0]+block[8]) = 39000` in C, but the asm computes
//!   `pmullw(3000, 13) = 39000 mod 65536 = -26536` (as `int16_t`).  The
//!   column pass (`pmaddwd`) is exact, but it consumes the already-wrapped
//!   16-bit row-transform outputs.
//! - `ff_rv34_idct_dc_add_sse2/sse4` splats the rounded DC into 16-bit lanes
//!   and uses `paddw` (wrapping) + `packuswb`.  The C reference adds the full
//!   `int` DC and clips.  They agree only while the rounded DC fits `int16_t`
//!   *and* `pixel + dc` cannot wrap `int16_t` (rounded DC in
//!   `[-32768, 32512]`, i.e. roughly `|dc| < 197000`).
//!
//! This port therefore **widens every intermediate to 32-bit lanes** so the
//! SIMD kernels reproduce the C reference bit-for-bit for *all* `int16_t`
//! blocks and *all* `int32_t` DC values, exactly like the approach used for
//! `vp3dsp` in this crate.  The differential oracle tests probe the extreme
//! inputs on which the upstream asm would diverge.
//!
//! # Other traps
//!
//! - `rv34_inv_transform_noround_c` stores its results with a plain C
//!   `int16_t` assignment, i.e. **truncation** (mod 2^16), *not* saturation.
//!   The SIMD epilogue uses `pshufb` to grab the low 16 bits of each 32-bit
//!   lane; `packssdw`/`packusdw` (saturating) would be wrong.
//! - `rv34_idct_add_c` zeroes all 16 coefficients (`memset(block, 0, ...)`)
//!   after the row transform; `rv34_inv_transform_noround_c` does **not**
//!   touch the block beyond writing its results.
//! - `rv34_inv_transform_dc_noround_c` computes
//!   `dc = (int16_t)((507 * block[0]) >> 11)` (arithmetic shift, then
//!   truncation) and splats it; the asm matches via `imul`/`sar`/`movd`/`SPLATW`.
//! - The upstream `rv34_idct_dc_noround_sse2` uses aligned stores (`mova`) and
//!   `rv34_idct_add_ssse3` uses aligned loads of the shuffle constant; this
//!   port uses unaligned loads/stores everywhere (identical results, never
//!   faults on unaligned frame pointers).
//! - Upstream has **no AVX2** instantiation, and a 4-point transform maps
//!   naturally onto 128-bit (4 x `i32`) lanes, so the SIMD kernels are SSE2 /
//!   SSE4.1.  AVX2-capable CPUs use the SSE4.1 path.
//! - The exact `rv34_idct_add` kernel needs `pmulld` (SSE4.1).  Upstream
//!   registers its (inexact) kernel at SSSE3; on an SSSE3-only CPU this port
//!   falls back to the scalar C reference, which is always correct.
//! - For `stride < 4` the four destination rows overlap and the sequential
//!   read-modify-write order matters; the SIMD paths require `stride >= 4`
//!   and the scalar fallback handles the overlapping case (both are exact).
//!
//! Slice contract: `block.len() >= 16`; for the `idct_*`/`idct_dc_add`
//! kernels `dst.len() >= 3*stride + 4` (four rows of four pixels).  A
//! too-short slice panics, it never over-reads/over-writes.

use crate::dispatch::{has_sse2, has_sse41};

/// `13 * 13 * 3`, the DC scaling of `rv34_inv_transform_dc_noround_c`.
const DC_NOROUND_MUL: i32 = 13 * 13 * 3; // 507
/// `13 * 13`, the DC scaling of `rv34_idct_dc_add_c`.
const DC_ADD_MUL: i32 = 13 * 13; // 169

// ---------------------------------------------------------------- scalar

/// Literal `rv34_row_transform()` from `libavcodec/rv34dsp.c`.
///
/// For each column `i` the four rows are combined with the 13/7/17
/// coefficients; `temp[4*i + k]` receives the `k`-th butterfly output.  All
/// intermediates are `int` (no overflow for `int16_t` inputs: the largest
/// `|temp|` is ~1.64e6).
fn rv34_row_transform_c(temp: &mut [i32; 16], block: &[i16]) {
    for i in 0..4 {
        let z0 = 13 * (block[i] as i32 + block[i + 8] as i32);
        let z1 = 13 * (block[i] as i32 - block[i + 8] as i32);
        let z2 = 7 * block[i + 4] as i32 - 17 * block[i + 12] as i32;
        let z3 = 17 * block[i + 4] as i32 + 7 * block[i + 12] as i32;

        temp[4 * i] = z0 + z3;
        temp[4 * i + 1] = z1 + z2;
        temp[4 * i + 2] = z1 - z2;
        temp[4 * i + 3] = z0 - z3;
    }
}

/// `rv34_inv_transform_noround_c`: full 4x4 inverse transform, no rounding.
///
/// The second pass uses the 39/21/51 coefficients (3x the 13/7/17 set) and a
/// `>> 11`, and stores with `int16_t` **truncation**.  The block is not
/// zeroed.
pub fn rv34_inv_transform_noround_scalar(block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    let mut temp = [0i32; 16];
    rv34_row_transform_c(&mut temp, block);
    for i in 0..4 {
        let z0 = 39 * (temp[i] + temp[8 + i]);
        let z1 = 39 * (temp[i] - temp[8 + i]);
        let z2 = 21 * temp[4 + i] - 51 * temp[12 + i];
        let z3 = 51 * temp[4 + i] + 21 * temp[12 + i];

        block[i * 4] = ((z0 + z3) >> 11) as i16;
        block[i * 4 + 1] = ((z1 + z2) >> 11) as i16;
        block[i * 4 + 2] = ((z1 - z2) >> 11) as i16;
        block[i * 4 + 3] = ((z0 - z3) >> 11) as i16;
    }
}

/// `rv34_inv_transform_dc_noround_c`: DC-only inverse transform, no rounding.
pub fn rv34_inv_transform_dc_noround_scalar(block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    let dc = (DC_NOROUND_MUL.wrapping_mul(block[0] as i32) >> 11) as i16;
    block[..16].fill(dc);
}

/// `rv34_idct_add_c`: 4x4 inverse transform added to the destination, with
/// rounding, then all 16 coefficients are zeroed.
pub fn rv34_idct_add_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    let mut temp = [0i32; 16];
    rv34_row_transform_c(&mut temp, block);
    block[..16].fill(0);
    for i in 0..4 {
        let z0 = 13 * (temp[i] + temp[8 + i]) + 0x200;
        let z1 = 13 * (temp[i] - temp[8 + i]) + 0x200;
        let z2 = 7 * temp[4 + i] - 17 * temp[12 + i];
        let z3 = 17 * temp[4 + i] + 7 * temp[12 + i];

        let row = i * stride;
        dst[row] = (dst[row] as i32 + ((z0 + z3) >> 10)).clamp(0, 255) as u8;
        dst[row + 1] = (dst[row + 1] as i32 + ((z1 + z2) >> 10)).clamp(0, 255) as u8;
        dst[row + 2] = (dst[row + 2] as i32 + ((z1 - z2) >> 10)).clamp(0, 255) as u8;
        dst[row + 3] = (dst[row + 3] as i32 + ((z0 - z3) >> 10)).clamp(0, 255) as u8;
    }
}

/// `rv34_idct_dc_add_c`: add a rounded DC term to a 4x4 block.
pub fn rv34_idct_dc_add_scalar(dst: &mut [u8], stride: usize, dc: i32) {
    debug_assert!(dst.len() >= 3 * stride + 4);
    // C: `dc = (13*13*dc + 0x200) >> 10;` in `int`.  Wrapping multiply matches
    // the two's-complement `imul` of the upstream asm for every `int32_t`.
    let dc = DC_ADD_MUL.wrapping_mul(dc).wrapping_add(0x200) >> 10;
    for i in 0..4 {
        for j in 0..4 {
            let v = dst[i * stride + j] as i32 + dc;
            dst[i * stride + j] = v.clamp(0, 255) as u8;
        }
    }
}

// ---------------------------------------------------------------- public dispatch

/// `rv34_inv_transform_noround`: SSE4.1 when available, else the C reference.
pub fn rv34_inv_transform_noround(block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse41() && std::is_x86_feature_detected!("sse4.1") && block.len() >= 16 {
            // SAFETY: has_sse41() honors the util force/mask overrides and
            // is_x86_feature_detected!("sse4.1") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch SSE4.1 on a CPU lacking it; the
            // block holds at least 16 int16_t (two 16-byte loads).
            unsafe { rv34_inv_transform_noround_sse41(block) };
            return;
        }
    }
    rv34_inv_transform_noround_scalar(block);
}

/// `rv34_inv_transform_dc_noround`: SSE2 when available, else the C reference.
pub fn rv34_inv_transform_dc_noround(block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && std::is_x86_feature_detected!("sse2") && block.len() >= 16 {
            // SAFETY: has_sse2() honors the util force/mask overrides and
            // is_x86_feature_detected!("sse2") confirms the CPUID bit; the
            // block holds at least 16 int16_t (two 16-byte stores).
            unsafe { rv34_inv_transform_dc_noround_sse2(block) };
            return;
        }
    }
    rv34_inv_transform_dc_noround_scalar(block);
}

/// `rv34_idct_add`: SSE4.1 when available (and `stride >= 4`), else the C
/// reference.
pub fn rv34_idct_add(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse41()
            && std::is_x86_feature_detected!("sse4.1")
            && stride >= 4
            && block.len() >= 16
            && dst.len() >= 3 * stride + 4
        {
            // SAFETY: feature checks as in `rv34_inv_transform_noround`; the
            // block holds 16 int16_t, `stride >= 4` keeps the four destination
            // rows non-overlapping and `dst.len() >= 3*stride + 4` keeps every
            // 4-byte row load/store in bounds.
            unsafe { rv34_idct_add_sse41(dst, stride, block) };
            return;
        }
    }
    rv34_idct_add_scalar(dst, stride, block);
}

/// `rv34_idct_dc_add`: SSE2 when available (and `stride >= 4`), else the C
/// reference.
pub fn rv34_idct_dc_add(dst: &mut [u8], stride: usize, dc: i32) {
    debug_assert!(dst.len() >= 3 * stride + 4);
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2()
            && std::is_x86_feature_detected!("sse2")
            && stride >= 4
            && dst.len() >= 3 * stride + 4
        {
            // SAFETY: feature checks as in `rv34_inv_transform_dc_noround`;
            // `stride >= 4` keeps the four rows non-overlapping and the length
            // check keeps every 4-byte row load/store in bounds.
            unsafe { rv34_idct_dc_add_sse2(dst, stride, dc) };
            return;
        }
    }
    rv34_idct_dc_add_scalar(dst, stride, dc);
}

// ---------------------------------------------------------------- SSE2 kernels

/// `ff_rv34_idct_dc_noround_sse2`: compute the DC scalar-ly (the asm also uses
/// a scalar `imul`/`sar`), splat it with `pshuflw`+`punpcklqdq` (here
/// `_mm_set1_epi16`) and store all 16 coefficients with two unaligned stores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn rv34_inv_transform_dc_noround_sse2(block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2 and block.len() >= 16.
    unsafe {
        let dc = (DC_NOROUND_MUL.wrapping_mul(block[0] as i32) >> 11) as i16;
        let v = _mm_set1_epi16(dc);
        let bp = block.as_mut_ptr();
        _mm_storeu_si128(bp as *mut __m128i, v);
        _mm_storeu_si128(bp.add(8) as *mut __m128i, v);
    }
}

/// `ff_rv34_idct_dc_add_sse2` / `_sse4`, made exact for every `int32_t` DC.
///
/// The upstream asm splats the rounded DC into 16-bit lanes and uses
/// `paddw` + `packuswb`, which wraps for large DC values.  This port keeps the
/// pixels in 32-bit lanes (`_mm_add_epi32`) and clips with
/// `packssdw`+`packuswb`, whose composition is exactly `av_clip_uint8` for any
/// 32-bit sum.  Only SSE2 is required.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn rv34_idct_dc_add_sse2(dst: &mut [u8], stride: usize, dc: i32) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, stride >= 4 and dst.len() >= 3*stride+4.
    unsafe {
        let dc = DC_ADD_MUL.wrapping_mul(dc).wrapping_add(0x200) >> 10;
        let dcv = _mm_set1_epi32(dc);
        let zero = _mm_setzero_si128();
        let dp = dst.as_mut_ptr();
        for i in 0..4 {
            let p = dp.add(i * stride);
            // Four destination bytes, zero-extended to four 32-bit lanes.
            let b = _mm_cvtsi32_si128((p as *const i32).read_unaligned());
            let w = _mm_unpacklo_epi8(b, zero);
            let d = _mm_unpacklo_epi16(w, zero);
            let s = _mm_add_epi32(d, dcv);
            // packssdw + packuswb == clip to [0, 255] for every i32 sum.
            let p16 = _mm_packs_epi32(s, s);
            let p8 = _mm_packus_epi16(p16, p16);
            let v = _mm_cvtsi128_si32(p8);
            (p as *mut i32).write_unaligned(v);
        }
    }
}

// ---------------------------------------------------------------- SSE4.1 kernels

/// 4x4 transpose of `i32` lanes: `(r0, r1, r2, r3)` -> columns, where the
/// returned `j`-th vector is `[r0[j], r1[j], r2[j], r3[j]]`.  Applying it
/// twice is the identity.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn transpose4x4_epi32(
    r: [core::arch::x86_64::__m128i; 4],
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1; pure register arithmetic, no memory.
    let [r0, r1, r2, r3] = r;
    let t0 = _mm_unpacklo_epi32(r0, r1); // [r0[0], r1[0], r0[1], r1[1]]
    let t1 = _mm_unpacklo_epi32(r2, r3); // [r2[0], r3[0], r2[1], r3[1]]
    let t2 = _mm_unpackhi_epi32(r0, r1); // [r0[2], r1[2], r0[3], r1[3]]
    let t3 = _mm_unpackhi_epi32(r2, r3); // [r2[2], r3[2], r2[3], r3[3]]
    [
        _mm_unpacklo_epi64(t0, t1), // [r0[0], r1[0], r2[0], r3[0]]
        _mm_unpackhi_epi64(t0, t1), // [r0[1], r1[1], r2[1], r3[1]]
        _mm_unpacklo_epi64(t2, t3), // [r0[2], r1[2], r2[2], r3[2]]
        _mm_unpackhi_epi64(t2, t3), // [r0[3], r1[3], r2[3], r3[3]]
    ]
}

/// The `rv34_row_transform()` butterfly in 32-bit lanes, lane `i` = column
/// `i`.  `a, b, c, d` are rows 0..3 sign-extended to `i32`.  Returns
/// `[t0, t1, t2, t3]` = `[z0+z3, z1+z2, z1-z2, z0-z3]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn row_transform_sse41(
    a: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
    c: core::arch::x86_64::__m128i,
    d: core::arch::x86_64::__m128i,
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1; pure register arithmetic, no memory.
    let c13 = _mm_set1_epi32(13);
    let c7 = _mm_set1_epi32(7);
    let c17 = _mm_set1_epi32(17);
    let z0 = _mm_mullo_epi32(_mm_add_epi32(a, c), c13);
    let z1 = _mm_mullo_epi32(_mm_sub_epi32(a, c), c13);
    let z2 = _mm_sub_epi32(_mm_mullo_epi32(b, c7), _mm_mullo_epi32(d, c17));
    let z3 = _mm_add_epi32(_mm_mullo_epi32(b, c17), _mm_mullo_epi32(d, c7));
    [
        _mm_add_epi32(z0, z3),
        _mm_add_epi32(z1, z2),
        _mm_sub_epi32(z1, z2),
        _mm_sub_epi32(z0, z3),
    ]
}

/// The second (column) pass butterfly in 32-bit lanes.
///
/// `s` is the transposed row-transform output (`s[j][i] = t_i[j]`, lane `i` =
/// output row `i`).  Computes, for the coefficient set `(m0, m1, m2)` and
/// rounding `round`:
///
/// ```text
/// a = m0*(s0+s2) + round   b = m0*(s0-s2) + round
/// c = m1*s1 - m2*s3        d = m2*s1 + m1*s3
/// o0 = (a+d)>>SHIFT  o1 = (b+c)>>SHIFT  o2 = (b-c)>>SHIFT  o3 = (a-d)>>SHIFT
/// ```
///
/// `rv34_idct_add_c` uses `(13, 7, 17, 0x200, SHIFT=10)`;
/// `rv34_inv_transform_noround_c` uses `(39, 21, 51, 0, SHIFT=11)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn col_pass_sse41<const SHIFT: i32>(
    s: [core::arch::x86_64::__m128i; 4],
    m0: i32,
    m1: i32,
    m2: i32,
    round: i32,
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1; pure register arithmetic, no memory.
    let [s0, s1, s2, s3] = s;
    let vm0 = _mm_set1_epi32(m0);
    let vm1 = _mm_set1_epi32(m1);
    let vm2 = _mm_set1_epi32(m2);
    let rnd = _mm_set1_epi32(round);
    let sum02 = _mm_add_epi32(s0, s2);
    let dif02 = _mm_sub_epi32(s0, s2);
    let a = _mm_add_epi32(_mm_mullo_epi32(sum02, vm0), rnd);
    let b = _mm_add_epi32(_mm_mullo_epi32(dif02, vm0), rnd);
    let c = _mm_sub_epi32(_mm_mullo_epi32(s1, vm1), _mm_mullo_epi32(s3, vm2));
    let d = _mm_add_epi32(_mm_mullo_epi32(s1, vm2), _mm_mullo_epi32(s3, vm1));
    [
        _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a, d)),
        _mm_srai_epi32::<SHIFT>(_mm_add_epi32(b, c)),
        _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(b, c)),
        _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a, d)),
    ]
}

/// Load the 16 `int16_t` coefficients and sign-extend the four rows to four
/// `i32` vectors (lane = column).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn load_rows_sse41(
    bp: *const i16,
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1 and that 16 int16_t (32 bytes) are
    // readable at `bp`.
    unsafe {
        let v0 = _mm_loadu_si128(bp as *const __m128i); // block[0..7]
        let v1 = _mm_loadu_si128(bp.add(8) as *const __m128i); // block[8..15]
        [
            _mm_cvtepi16_epi32(v0),
            _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v0)),
            _mm_cvtepi16_epi32(v1),
            _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v1)),
        ]
    }
}

/// `ff_rv34_idct_add_ssse3`, made exact for every `int16_t` block.
///
/// The row transform, the two transposes and the column pass all run in 32-bit
/// lanes so no intermediate saturates or wraps (the upstream asm uses 16-bit
/// `paddsw`/`psubsw`/`pmullw`).  The block is zeroed afterwards like the C
/// reference.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn rv34_idct_add_sse41(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1, block.len() >= 16, stride >= 4 and
    // dst.len() >= 3*stride + 4.
    unsafe {
        let bp = block.as_mut_ptr();
        let rows = load_rows_sse41(bp);
        let t = row_transform_sse41(rows[0], rows[1], rows[2], rows[3]);
        let s = transpose4x4_epi32(t);
        let o = col_pass_sse41::<10>(s, 13, 7, 17, 0x200);
        let r = transpose4x4_epi32(o);

        // rv34_idct_add_c: memset(block, 0, 16*sizeof(int16_t)).
        core::ptr::write_bytes(bp, 0, 16);

        let dp = dst.as_mut_ptr();
        for i in 0..4 {
            let d8 = _mm_cvtsi32_si128((dp.add(i * stride) as *const i32).read_unaligned());
            let d32 = _mm_cvtepu8_epi32(d8);
            let sum = _mm_add_epi32(r[i], d32);
            // packs_epi32 (signed saturate i32->i16) then packus_epi16
            // (signed i16 -> u8) == av_clip_uint8 for every i32 sum.  Using
            // packus_epi32 here would be wrong: its u16 output above 32767
            // reads back as a negative i16 in packus_epi16 and clips to 0.
            let p16 = _mm_packs_epi32(sum, sum);
            let p8 = _mm_packus_epi16(p16, p16);
            let v = _mm_cvtsi128_si32(p8);
            (dp.add(i * stride) as *mut i32).write_unaligned(v);
        }
    }
}

/// `rv34_inv_transform_noround_c` (no upstream x86 SIMD), exact for every
/// `int16_t` block.
///
/// Same 32-bit-lane pipeline as `rv34_idct_add_sse41` but with the 39/21/51
/// coefficient set, `>> 11`, no rounding, and a **truncating** `i32 -> i16`
/// epilogue (the C `int16_t` assignment).  The block is not zeroed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn rv34_inv_transform_noround_sse41(block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1 and block.len() >= 16.
    unsafe {
        let bp = block.as_mut_ptr();
        let rows = load_rows_sse41(bp);
        let t = row_transform_sse41(rows[0], rows[1], rows[2], rows[3]);
        let s = transpose4x4_epi32(t);
        let o = col_pass_sse41::<11>(s, 39, 21, 51, 0);
        let r = transpose4x4_epi32(o);

        // Truncate each i32 lane to its low 16 bits (C int16_t assignment,
        // NOT saturation): gather bytes 0,1 / 4,5 / 8,9 / 12,13 of each row.
        let trunc = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
        for i in 0..4 {
            let t16 = _mm_shuffle_epi8(r[i], trunc);
            _mm_storel_epi64(bp.add(i * 4) as *mut __m128i, t16);
        }
    }
}
