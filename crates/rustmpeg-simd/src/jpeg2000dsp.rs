/*
 * JPEG 2000 DSP — inverse multiple-component transform (MCT).
 *
 * Ported from FFmpeg release/9.1:
 *   - libavcodec/jpeg2000dsp.c        (C reference: ict_float, ict_int, rct_int)
 *   - libavcodec/x86/jpeg2000dsp.asm  (ict_float: SSE/AVX; rct_int: SSE2/AVX2)
 *   - libavcodec/x86/jpeg2000dsp_init.c (runtime dispatch)
 *
 * Kernels
 * -------
 * * `ict_float` — inverse irreversible (9/7) color transform, float.
 *   SIMD: SSE (`ff_ict_float_sse`) and AVX (`ff_ict_float_avx`).
 * * `rct_int` — reversible (5/3) color transform, int32.
 *   SIMD: SSE2 (`ff_rct_int_sse2`) and AVX2 (`ff_rct_int_avx2`).
 * * `ict_int` — integer (9/7) inverse ICT, int32.
 *   C reference only: upstream ships NO x86 SIMD for `FF_DWT97_INT`
 *   (`ff_jpeg2000dsp_init_x86` never overrides it), so this is the scalar
 *   C reference itself.
 *
 * Bit-exactness contract
 * ----------------------
 * * Every kernel matches the C reference (`jpeg2000dsp.c`) bit-for-bit.
 *   The scalar `*_scalar` functions are the oracle; the differential tests
 *   compare every SIMD lane / tail against an independent transcription.
 * * The upstream FMA3 / FMA4 variants of `ict_float` are deliberately NOT
 *   ported: FMA performs the multiply-add with a SINGLE rounding, whereas the
 *   C reference (and the non-FMA asm) rounds the product first and then
 *   adds/subtracts (TWO roundings). Fusing them changes the result, so using
 *   FMA here would break bit-exactness with the C reference. Rust also does
 *   not auto-contract `a + b*c` into FMA (verified: no `vfmadd` emitted even
 *   with `-C target-cpu=haswell`), so the scalar oracle keeps separate rounding.
 * * All SIMD loads/stores are UNALIGNED (`loadu`/`storeu`). Results are
 *   identical to the asm's aligned `movaps`/`mova` paths; unaligned accesses
 *   never fault on arbitrary frame pointers (see `.rustmpeg/contexts/ctx_simd_asm.md`).
 * * The asm loops over full vectors only and relies on the 64-byte
 *   `AV_INPUT_BUFFER_PADDING_SIZE` tail of the component buffers to absorb a
 *   final partial-vector overshoot. This port instead finishes EVERY tail with
 *   the scalar C path, which is bit-identical for all `csize` and never reads
 *   or writes out of bounds.
 *
 * Integer arithmetic wraps two's-complement exactly like the C reference
 * (which relies on the same wraparound); the scalar refs use `wrapping_*`.
 *
 * NaN payload propagation is NOT part of the portable contract: LLVM does not
 * preserve NaN payloads (it may rewrite `a - b` to `a + (-b)`, changing the
 * NaN precedence rule) and the C reference's own payloads differ between
 * non-FMA and FMA builds. The kernels match the C reference bit-for-bit for
 * all finite values, signed zero and infinities; the differential tests treat
 * two NaNs as equal. JPEG2000 DWT coefficients are always finite in practice.
 *
 * Signature note: the C API is `void f(void *src0, void *src1, void *src2,
 * int csize)`. The safe Rust wrappers take three mutable slices plus `csize`
 * (the number of ELEMENTS, matching C's `int csize`); the SIMD helpers take
 * raw pointers mirroring the `void*` API.
 */

#[cfg(target_arch = "x86_64")]
use rustmpeg_util::cpu::{
    AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE, AV_CPU_FLAG_SSE2,
};

/// Inverse ICT float parameters, bit-identical to `ff_jpeg2000_f_ict_params`
/// (`const float ff_jpeg2000_f_ict_params[4]` in libavcodec/jpeg2000dsp.c).
pub const JPEG2000_F_ICT_PARAMS: [f32; 4] = [1.402, 0.34413, 0.71414, 1.772];

/// Integer inverse ICT parameters, bit-identical to the file-static
/// `i_ict_params[4]` in libavcodec/jpeg2000dsp.c. Only `[1]` (22553) and
/// `[2]` (46802) are used by `ict_int`; `[0]` (91881) and `[3]` (116130) are
/// kept for fidelity with upstream (the integer kernel uses the split
/// integer/fraction form with the hard-coded 26345 / -14942 coefficients).
const I_ICT_PARAMS: [i32; 4] = [91881, 22553, 46802, 116130];

// ---------------------------------------------------------------------------
// ict_float — inverse irreversible (9/7) color transform, float.
// ---------------------------------------------------------------------------

/// Scalar C reference (`ict_float` in libavcodec/jpeg2000dsp.c):
/// ```text
/// i0f = *src0 + (f_ict_params[0] * *src2);
/// i1f = *src0 - (f_ict_params[1] * *src1)
///             - (f_ict_params[2] * *src2);
/// i2f = *src0 + (f_ict_params[3] * *src1);
/// ```
/// Operand order mirrors the C expression exactly so that even NaN payload
/// propagation and signed-zero results match bit-for-bit.
#[inline]
pub fn ict_float_scalar(src0: &mut [f32], src1: &mut [f32], src2: &mut [f32], csize: usize) {
    debug_assert!(src0.len() >= csize && src1.len() >= csize && src2.len() >= csize);
    let [p0, p1, p2, p3] = JPEG2000_F_ICT_PARAMS;
    for i in 0..csize {
        let s0 = src0[i];
        let s1 = src1[i];
        let s2 = src2[i];
        let i0f = s0 + p0 * s2;
        let i1f = s0 - p1 * s1 - p2 * s2;
        let i2f = s0 + p3 * s1;
        src0[i] = i0f;
        src1[i] = i1f;
        src2[i] = i2f;
    }
}

/// Runtime-dispatched `ict_float`. Mirrors `ff_jpeg2000dsp_init_x86`:
/// AVX (`ff_ict_float_avx`) > SSE (`ff_ict_float_sse`) > scalar C.
/// The FMA3/FMA4 asm variants are intentionally skipped (see module docs).
#[inline]
pub fn ict_float(src0: &mut [f32], src1: &mut [f32], src2: &mut [f32], csize: usize) {
    debug_assert!(src0.len() >= csize && src1.len() >= csize && src2.len() >= csize);
    #[cfg(target_arch = "x86_64")]
    {
        if csize >= 8 && crate::dispatch::has(AV_CPU_FLAG_AVX) {
            // SAFETY: AVX verified by runtime check; slices hold >= csize elements.
            unsafe {
                return ict_float_avx(
                    src0.as_mut_ptr(),
                    src1.as_mut_ptr(),
                    src2.as_mut_ptr(),
                    csize,
                );
            }
        }
        if csize >= 4 && crate::dispatch::has(AV_CPU_FLAG_SSE) {
            // SAFETY: SSE verified by runtime check; slices hold >= csize elements.
            unsafe {
                return ict_float_sse(
                    src0.as_mut_ptr(),
                    src1.as_mut_ptr(),
                    src2.as_mut_ptr(),
                    csize,
                );
            }
        }
    }
    ict_float_scalar(src0, src1, src2, csize)
}

/// SSE (`ff_ict_float_sse`, `INIT_XMM sse`): 4 floats per iteration.
/// Unaligned loads/stores; scalar tail for `csize % 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
pub unsafe fn ict_float_sse(src0: *mut f32, src1: *mut f32, src2: *mut f32, csize: usize) {
    use core::arch::x86_64::*;
    // SAFETY: SSE guaranteed by the caller. `src0`/`src1`/`src2` are valid for
    // `csize` reads/writes each (guaranteed by the safe wrapper). Unaligned
    // loads/stores are used, so no alignment precondition applies.
    unsafe {
        let p0 = _mm_set1_ps(JPEG2000_F_ICT_PARAMS[0]);
        let p1 = _mm_set1_ps(JPEG2000_F_ICT_PARAMS[1]);
        let p2 = _mm_set1_ps(JPEG2000_F_ICT_PARAMS[2]);
        let p3 = _mm_set1_ps(JPEG2000_F_ICT_PARAMS[3]);
        let mut i = 0usize;
        while i + 4 <= csize {
            let s0 = _mm_loadu_ps(src0.add(i));
            let s1 = _mm_loadu_ps(src1.add(i));
            let s2 = _mm_loadu_ps(src2.add(i));
            // Same operand order as the C reference / non-FMA asm.
            let i0 = _mm_add_ps(s0, _mm_mul_ps(p0, s2));
            let i1 = _mm_sub_ps(_mm_sub_ps(s0, _mm_mul_ps(p1, s1)), _mm_mul_ps(p2, s2));
            let i2 = _mm_add_ps(s0, _mm_mul_ps(p3, s1));
            _mm_storeu_ps(src0.add(i), i0);
            _mm_storeu_ps(src1.add(i), i1);
            _mm_storeu_ps(src2.add(i), i2);
            i += 4;
        }
        // Scalar tail — bit-identical to `ict_float_scalar`.
        let [q0, q1, q2, q3] = JPEG2000_F_ICT_PARAMS;
        while i < csize {
            let s0 = *src0.add(i);
            let s1 = *src1.add(i);
            let s2 = *src2.add(i);
            *src0.add(i) = s0 + q0 * s2;
            *src1.add(i) = s0 - q1 * s1 - q2 * s2;
            *src2.add(i) = s0 + q3 * s1;
            i += 1;
        }
    }
}

/// AVX (`ff_ict_float_avx`, `INIT_YMM avx`): 8 floats per iteration.
/// Unaligned loads/stores; scalar tail for `csize % 8`. No FMA (see module docs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
pub unsafe fn ict_float_avx(src0: *mut f32, src1: *mut f32, src2: *mut f32, csize: usize) {
    use core::arch::x86_64::*;
    // SAFETY: AVX guaranteed by the caller. Pointers valid for `csize`
    // reads/writes each. Unaligned loads/stores only.
    unsafe {
        let p0 = _mm256_set1_ps(JPEG2000_F_ICT_PARAMS[0]);
        let p1 = _mm256_set1_ps(JPEG2000_F_ICT_PARAMS[1]);
        let p2 = _mm256_set1_ps(JPEG2000_F_ICT_PARAMS[2]);
        let p3 = _mm256_set1_ps(JPEG2000_F_ICT_PARAMS[3]);
        let mut i = 0usize;
        while i + 8 <= csize {
            let s0 = _mm256_loadu_ps(src0.add(i));
            let s1 = _mm256_loadu_ps(src1.add(i));
            let s2 = _mm256_loadu_ps(src2.add(i));
            let i0 = _mm256_add_ps(s0, _mm256_mul_ps(p0, s2));
            let i1 = _mm256_sub_ps(_mm256_sub_ps(s0, _mm256_mul_ps(p1, s1)), _mm256_mul_ps(p2, s2));
            let i2 = _mm256_add_ps(s0, _mm256_mul_ps(p3, s1));
            _mm256_storeu_ps(src0.add(i), i0);
            _mm256_storeu_ps(src1.add(i), i1);
            _mm256_storeu_ps(src2.add(i), i2);
            i += 8;
        }
        // Scalar tail — bit-identical to `ict_float_scalar`.
        let [q0, q1, q2, q3] = JPEG2000_F_ICT_PARAMS;
        while i < csize {
            let s0 = *src0.add(i);
            let s1 = *src1.add(i);
            let s2 = *src2.add(i);
            *src0.add(i) = s0 + q0 * s2;
            *src1.add(i) = s0 - q1 * s1 - q2 * s2;
            *src2.add(i) = s0 + q3 * s1;
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// rct_int — reversible (5/3) color transform, int32.
// ---------------------------------------------------------------------------

/// Scalar C reference (`rct_int` in libavcodec/jpeg2000dsp.c):
/// ```text
/// uint32_t i1 = *src0 - ((int32_t)(*src2 + *src1) >> 2);
/// int32_t  i0 = i1 + *src2;
/// int32_t  i2 = i1 + *src1;
/// *src0 = i0; *src1 = i1; *src2 = i2;
/// ```
/// `*src2 + *src1` is a wrapping uint32 add, the `>> 2` is an arithmetic
/// (floor) shift of the reinterpreted int32, and the final subtract wraps.
#[inline]
pub fn rct_int_scalar(src0: &mut [i32], src1: &mut [i32], src2: &mut [i32], csize: usize) {
    debug_assert!(src0.len() >= csize && src1.len() >= csize && src2.len() >= csize);
    for i in 0..csize {
        let s0 = src0[i] as u32;
        let s1 = src1[i] as u32;
        let s2 = src2[i] as u32;
        let i1 = s0.wrapping_sub((((s2.wrapping_add(s1)) as i32) >> 2) as u32);
        let i0 = i1.wrapping_add(s2) as i32;
        let i2 = i1.wrapping_add(s1) as i32;
        src0[i] = i0;
        src1[i] = i1 as i32;
        src2[i] = i2;
    }
}

/// Runtime-dispatched `rct_int`. Mirrors `ff_jpeg2000dsp_init_x86`:
/// AVX2 (`ff_rct_int_avx2`) > SSE2 (`ff_rct_int_sse2`) > scalar C.
#[inline]
pub fn rct_int(src0: &mut [i32], src1: &mut [i32], src2: &mut [i32], csize: usize) {
    debug_assert!(src0.len() >= csize && src1.len() >= csize && src2.len() >= csize);
    #[cfg(target_arch = "x86_64")]
    {
        if csize >= 8 && crate::dispatch::has(AV_CPU_FLAG_AVX2) {
            // SAFETY: AVX2 verified by runtime check; slices hold >= csize elements.
            unsafe {
                return rct_int_avx2(
                    src0.as_mut_ptr(),
                    src1.as_mut_ptr(),
                    src2.as_mut_ptr(),
                    csize,
                );
            }
        }
        if csize >= 4 && crate::dispatch::has(AV_CPU_FLAG_SSE2) {
            // SAFETY: SSE2 verified by runtime check; slices hold >= csize elements.
            unsafe {
                return rct_int_sse2(
                    src0.as_mut_ptr(),
                    src1.as_mut_ptr(),
                    src2.as_mut_ptr(),
                    csize,
                );
            }
        }
    }
    rct_int_scalar(src0, src1, src2, csize)
}

/// SSE2 (`ff_rct_int_sse2`, `INIT_XMM sse2`): 4 int32 per iteration.
/// `paddd` / `psrad` / `psubd` wrap two's-complement exactly like the C ref.
/// Unaligned loads/stores; scalar tail for `csize % 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn rct_int_sse2(src0: *mut i32, src1: *mut i32, src2: *mut i32, csize: usize) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 guaranteed by the caller. Pointers valid for `csize`
    // reads/writes each. Unaligned loads/stores only. All three sources are
    // loaded before any store, matching the asm / C read-then-write order.
    unsafe {
        let mut i = 0usize;
        while i + 4 <= csize {
            let s1 = _mm_loadu_si128(src1.add(i) as *const __m128i);
            let s2 = _mm_loadu_si128(src2.add(i) as *const __m128i);
            let s0 = _mm_loadu_si128(src0.add(i) as *const __m128i);
            let sum = _mm_add_epi32(s1, s2); // *src2 + *src1 (wrapping)
            let avg = _mm_srai_epi32(sum, 2); // (int32)(sum) >> 2 (arithmetic)
            let i1 = _mm_sub_epi32(s0, avg); // i1 = *src0 - avg (wrapping)
            let i2 = _mm_add_epi32(s1, i1); // i2 = *src1 + i1
            let i0 = _mm_add_epi32(s2, i1); // i0 = *src2 + i1
            _mm_storeu_si128(src1.add(i) as *mut __m128i, i1);
            _mm_storeu_si128(src2.add(i) as *mut __m128i, i2);
            _mm_storeu_si128(src0.add(i) as *mut __m128i, i0);
            i += 4;
        }
        // Scalar tail — bit-identical to `rct_int_scalar`.
        while i < csize {
            let s0 = *src0.add(i) as u32;
            let s1 = *src1.add(i) as u32;
            let s2 = *src2.add(i) as u32;
            let i1 = s0.wrapping_sub((((s2.wrapping_add(s1)) as i32) >> 2) as u32);
            let i0 = i1.wrapping_add(s2) as i32;
            let i2 = i1.wrapping_add(s1) as i32;
            *src0.add(i) = i0;
            *src1.add(i) = i1 as i32;
            *src2.add(i) = i2;
            i += 1;
        }
    }
}

/// AVX2 (`ff_rct_int_avx2`, `INIT_YMM avx2`): 8 int32 per iteration.
/// Unaligned loads/stores; scalar tail for `csize % 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn rct_int_avx2(src0: *mut i32, src1: *mut i32, src2: *mut i32, csize: usize) {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 guaranteed by the caller. Pointers valid for `csize`
    // reads/writes each. Unaligned loads/stores only. All three sources are
    // loaded before any store, matching the asm / C read-then-write order.
    unsafe {
        let mut i = 0usize;
        while i + 8 <= csize {
            let s1 = _mm256_loadu_si256(src1.add(i) as *const __m256i);
            let s2 = _mm256_loadu_si256(src2.add(i) as *const __m256i);
            let s0 = _mm256_loadu_si256(src0.add(i) as *const __m256i);
            let sum = _mm256_add_epi32(s1, s2);
            let avg = _mm256_srai_epi32(sum, 2);
            let i1 = _mm256_sub_epi32(s0, avg);
            let i2 = _mm256_add_epi32(s1, i1);
            let i0 = _mm256_add_epi32(s2, i1);
            _mm256_storeu_si256(src1.add(i) as *mut __m256i, i1);
            _mm256_storeu_si256(src2.add(i) as *mut __m256i, i2);
            _mm256_storeu_si256(src0.add(i) as *mut __m256i, i0);
            i += 8;
        }
        // Scalar tail — bit-identical to `rct_int_scalar`.
        while i < csize {
            let s0 = *src0.add(i) as u32;
            let s1 = *src1.add(i) as u32;
            let s2 = *src2.add(i) as u32;
            let i1 = s0.wrapping_sub((((s2.wrapping_add(s1)) as i32) >> 2) as u32);
            let i0 = i1.wrapping_add(s2) as i32;
            let i2 = i1.wrapping_add(s1) as i32;
            *src0.add(i) = i0;
            *src1.add(i) = i1 as i32;
            *src2.add(i) = i2;
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// ict_int — integer (9/7) inverse ICT, int32. C reference only (no x86 SIMD).
// ---------------------------------------------------------------------------

/// Scalar C reference (`ict_int` in libavcodec/jpeg2000dsp.c):
/// ```text
/// i0 = *src0 + *src2
///    + ((int)((26345U * *src2) + (1 << 15)) >> 16);
/// i1 = *src0
///    - ((int)(((unsigned)i_ict_params[1] * *src1) + (1 << 15)) >> 16)
///    - ((int)(((unsigned)i_ict_params[2] * *src2) + (1 << 15)) >> 16);
/// i2 = *src0 + (2 * *src1)
///    + ((int)((-14942U * *src1) + (1 << 15)) >> 16);
/// ```
/// Each coefficient product is a wrapping uint32 multiply, `+ (1<<15)` wraps,
/// the cast to int32 is bit-preserving and `>> 16` is an arithmetic shift.
#[inline]
pub fn ict_int_scalar(src0: &mut [i32], src1: &mut [i32], src2: &mut [i32], csize: usize) {
    debug_assert!(src0.len() >= csize && src1.len() >= csize && src2.len() >= csize);
    for i in 0..csize {
        let s0 = src0[i];
        let s1 = src1[i];
        let s2 = src2[i];
        let t0 = (26345u32.wrapping_mul(s2 as u32).wrapping_add(1 << 15) as i32) >> 16;
        let i0 = s0.wrapping_add(s2).wrapping_add(t0);
        let t1 = (I_ICT_PARAMS[1] as u32)
            .wrapping_mul(s1 as u32)
            .wrapping_add(1 << 15) as i32
            >> 16;
        let t2 = (I_ICT_PARAMS[2] as u32)
            .wrapping_mul(s2 as u32)
            .wrapping_add(1 << 15) as i32
            >> 16;
        let i1 = s0.wrapping_sub(t1).wrapping_sub(t2);
        let t3 = ((-14942i32) as u32)
            .wrapping_mul(s1 as u32)
            .wrapping_add(1 << 15) as i32
            >> 16;
        let i2 = s0.wrapping_add(2i32.wrapping_mul(s1)).wrapping_add(t3);
        src0[i] = i0;
        src1[i] = i1;
        src2[i] = i2;
    }
}

/// Runtime-dispatched `ict_int`.
///
/// Upstream has NO x86 SIMD for `FF_DWT97_INT`: `ff_jpeg2000dsp_init_x86`
/// only overrides `FF_DWT97` (`ict_float`) and `FF_DWT53` (`rct_int`). This
/// entry point therefore always runs the scalar C reference, which IS the
/// upstream implementation. Kept as a dispatched entry for API symmetry with
/// `ict_float` / `rct_int` and so callers have a single MCT entry surface.
#[inline]
pub fn ict_int(src0: &mut [i32], src1: &mut [i32], src2: &mut [i32], csize: usize) {
    debug_assert!(src0.len() >= csize && src1.len() >= csize && src2.len() >= csize);
    ict_int_scalar(src0, src1, src2, csize)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }

    fn rand_f32(state: &mut u32) -> f32 {
        f32::from_bits(lcg_next(state))
    }

    fn rand_i32(state: &mut u32) -> i32 {
        lcg_next(state) as i32
    }

    /// Compare two f32 buffers bit-exactly. Two NaNs compare equal: NaN payload
    /// propagation is not portable (LLVM may rewrite `a - b` to `a + (-b)`,
    /// changing the NaN precedence; the C reference's own payloads differ
    /// between non-FMA and FMA builds). Everything else — finite values,
    /// signed zero, infinities, NaN-vs-non-NaN — is compared bit-exactly.
    fn assert_f32_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{ctx}: lane {i} differs: {:?} (0x{:08x}) vs {:?} (0x{:08x})",
                x,
                x.to_bits(),
                y,
                y.to_bits()
            );
        }
    }

    fn fill_f32(buf: &mut [f32], state: &mut u32) {
        for v in buf.iter_mut() {
            *v = rand_f32(state);
        }
    }

    #[test]
    fn constants_match_ffmpeg() {
        // ff_jpeg2000_f_ict_params = { 1.402f, 0.34413f, 0.71414f, 1.772f }
        assert_eq!(JPEG2000_F_ICT_PARAMS, [1.402f32, 0.34413, 0.71414, 1.772]);
        // i_ict_params = { 91881, 22553, 46802, 116130 }
        assert_eq!(I_ICT_PARAMS, [91881, 22553, 46802, 116130]);
    }

    #[test]
    fn ict_float_scalar_known_answer() {
        // Hand-computed with the C reference expression order.
        let a = [1.0f32, 2.0, -3.0, 0.5];
        let b = [0.25f32, -1.0, 4.0, 0.0];
        let c = [-0.5f32, 0.5, 1.0, 2.0];
        let mut oa = a.clone();
        let mut ob = b.clone();
        let mut oc = c.clone();
        ict_float_scalar(&mut oa, &mut ob, &mut oc, 4);
        let p = JPEG2000_F_ICT_PARAMS;
        for i in 0..4 {
            assert_eq!(oa[i].to_bits(), (a[i] + p[0] * c[i]).to_bits());
            assert_eq!(ob[i].to_bits(), (a[i] - p[1] * b[i] - p[2] * c[i]).to_bits());
            assert_eq!(oc[i].to_bits(), (a[i] + p[3] * b[i]).to_bits());
        }
    }

    #[test]
    fn rct_int_scalar_known_answer() {
        let a = [10i32, -10, 0, i32::MAX];
        let b = [20i32, -20, 0, i32::MIN];
        let c = [30i32, -30, 0, 1];
        let mut oa = a.clone();
        let mut ob = b.clone();
        let mut oc = c.clone();
        rct_int_scalar(&mut oa, &mut ob, &mut oc, 4);
        for i in 0..4 {
            let s0 = a[i] as u32;
            let s1 = b[i] as u32;
            let s2 = c[i] as u32;
            let i1 = s0.wrapping_sub((((s2.wrapping_add(s1)) as i32) >> 2) as u32);
            assert_eq!(oa[i], i1.wrapping_add(s2) as i32);
            assert_eq!(ob[i], i1 as i32);
            assert_eq!(oc[i], i1.wrapping_add(s1) as i32);
        }
    }

    #[test]
    fn ict_int_scalar_known_answer() {
        let a = [100i32, -100, 0, i32::MAX];
        let b = [200i32, -200, 0, i32::MIN];
        let c = [300i32, -300, 0, 1];
        let mut oa = a.clone();
        let mut ob = b.clone();
        let mut oc = c.clone();
        ict_int_scalar(&mut oa, &mut ob, &mut oc, 4);
        for i in 0..4 {
            let s0 = a[i];
            let s1 = b[i];
            let s2 = c[i];
            let t0 = (26345u32.wrapping_mul(s2 as u32).wrapping_add(1 << 15) as i32) >> 16;
            assert_eq!(oa[i], s0.wrapping_add(s2).wrapping_add(t0));
            let t1 = (22553u32.wrapping_mul(s1 as u32).wrapping_add(1 << 15) as i32) >> 16;
            let t2 = (46802u32.wrapping_mul(s2 as u32).wrapping_add(1 << 15) as i32) >> 16;
            assert_eq!(ob[i], s0.wrapping_sub(t1).wrapping_sub(t2));
            let t3 = ((-14942i32) as u32)
                .wrapping_mul(s1 as u32)
                .wrapping_add(1 << 15) as i32
                >> 16;
            assert_eq!(oc[i], s0.wrapping_add(2i32.wrapping_mul(s1)).wrapping_add(t3));
        }
    }

    #[test]
    fn ict_float_dispatch_matches_scalar_random_tails() {
        let mut state = 0x1234_5678u32;
        let sizes = [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128,
            129, 255, 256, 257, 1000, 1024, 4096,
        ];
        for &n in &sizes {
            let mut a = vec![0.0f32; n];
            let mut b = vec![0.0f32; n];
            let mut c = vec![0.0f32; n];
            fill_f32(&mut a, &mut state);
            fill_f32(&mut b, &mut state);
            fill_f32(&mut c, &mut state);
            let (mut oa, mut ob, mut oc) = (a.clone(), b.clone(), c.clone());
            let (mut da, mut db, mut dc) = (a.clone(), b.clone(), c.clone());
            ict_float_scalar(&mut oa, &mut ob, &mut oc, n);
            ict_float(&mut da, &mut db, &mut dc, n);
            assert_f32_bits_eq(&oa, &da, &format!("ict_float dispatch n={n} src0"));
            assert_f32_bits_eq(&ob, &db, &format!("ict_float dispatch n={n} src1"));
            assert_f32_bits_eq(&oc, &dc, &format!("ict_float dispatch n={n} src2"));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ict_float_simd_matches_scalar_random_tails() {
        use crate::dispatch::has;
        let mut state = 0xdead_beefu32;
        let sizes = [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128,
            129, 255, 256, 257, 1000, 4096,
        ];
        for &n in &sizes {
            let mut a = vec![0.0f32; n];
            let mut b = vec![0.0f32; n];
            let mut c = vec![0.0f32; n];
            fill_f32(&mut a, &mut state);
            fill_f32(&mut b, &mut state);
            fill_f32(&mut c, &mut state);
            let (oa, ob, oc) = (a.clone(), b.clone(), c.clone());
            let mut sa = oa.clone();
            let mut sb = ob.clone();
            let mut sc = oc.clone();
            ict_float_scalar(&mut sa, &mut sb, &mut sc, n);
            if has(AV_CPU_FLAG_AVX) {
                let (mut x, mut y, mut z) = (oa.clone(), ob.clone(), oc.clone());
                // SAFETY: AVX verified; buffers hold n elements.
                unsafe { ict_float_avx(x.as_mut_ptr(), y.as_mut_ptr(), z.as_mut_ptr(), n) };
                assert_f32_bits_eq(&sa, &x, &format!("ict_float avx n={n} src0"));
                assert_f32_bits_eq(&sb, &y, &format!("ict_float avx n={n} src1"));
                assert_f32_bits_eq(&sc, &z, &format!("ict_float avx n={n} src2"));
            }
            if has(AV_CPU_FLAG_SSE) {
                let (mut x, mut y, mut z) = (oa.clone(), ob.clone(), oc.clone());
                // SAFETY: SSE verified; buffers hold n elements.
                unsafe { ict_float_sse(x.as_mut_ptr(), y.as_mut_ptr(), z.as_mut_ptr(), n) };
                assert_f32_bits_eq(&sa, &x, &format!("ict_float sse n={n} src0"));
                assert_f32_bits_eq(&sb, &y, &format!("ict_float sse n={n} src1"));
                assert_f32_bits_eq(&sc, &z, &format!("ict_float sse n={n} src2"));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rct_int_simd_matches_scalar_random_tails() {
        use crate::dispatch::has;
        let mut state = 0xcafe_babeu32;
        let sizes = [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128,
            129, 255, 256, 257, 1000, 4096,
        ];
        for &n in &sizes {
            let mut a = vec![0i32; n];
            let mut b = vec![0i32; n];
            let mut c = vec![0i32; n];
            for i in 0..n {
                a[i] = rand_i32(&mut state);
                b[i] = rand_i32(&mut state);
                c[i] = rand_i32(&mut state);
            }
            let (oa, ob, oc) = (a.clone(), b.clone(), c.clone());
            let mut sa = oa.clone();
            let mut sb = ob.clone();
            let mut sc = oc.clone();
            rct_int_scalar(&mut sa, &mut sb, &mut sc, n);
            if has(AV_CPU_FLAG_AVX2) {
                let (mut x, mut y, mut z) = (oa.clone(), ob.clone(), oc.clone());
                // SAFETY: AVX2 verified; buffers hold n elements.
                unsafe { rct_int_avx2(x.as_mut_ptr(), y.as_mut_ptr(), z.as_mut_ptr(), n) };
                assert_eq!(sa, x, "rct_int avx2 n={n} src0");
                assert_eq!(sb, y, "rct_int avx2 n={n} src1");
                assert_eq!(sc, z, "rct_int avx2 n={n} src2");
            }
            if has(AV_CPU_FLAG_SSE2) {
                let (mut x, mut y, mut z) = (oa.clone(), ob.clone(), oc.clone());
                // SAFETY: SSE2 verified; buffers hold n elements.
                unsafe { rct_int_sse2(x.as_mut_ptr(), y.as_mut_ptr(), z.as_mut_ptr(), n) };
                assert_eq!(sa, x, "rct_int sse2 n={n} src0");
                assert_eq!(sb, y, "rct_int sse2 n={n} src1");
                assert_eq!(sc, z, "rct_int sse2 n={n} src2");
            }
        }
    }

    #[test]
    fn ict_int_dispatch_matches_scalar_random_tails() {
        let mut state = 0x0bad_f00du32;
        let sizes = [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 127, 128, 255,
            256, 1000, 4096,
        ];
        for &n in &sizes {
            let mut a = vec![0i32; n];
            let mut b = vec![0i32; n];
            let mut c = vec![0i32; n];
            for i in 0..n {
                a[i] = rand_i32(&mut state);
                b[i] = rand_i32(&mut state);
                c[i] = rand_i32(&mut state);
            }
            let (mut oa, mut ob, mut oc) = (a.clone(), b.clone(), c.clone());
            let (mut da, mut db, mut dc) = (a.clone(), b.clone(), c.clone());
            ict_int_scalar(&mut oa, &mut ob, &mut oc, n);
            ict_int(&mut da, &mut db, &mut dc, n);
            assert_eq!(oa, da, "ict_int dispatch n={n} src0");
            assert_eq!(ob, db, "ict_int dispatch n={n} src1");
            assert_eq!(oc, dc, "ict_int dispatch n={n} src2");
        }
    }
}
