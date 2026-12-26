//! CAVS (AVS1-P2, JiZhun profile) 8x8 inverse DCT — port of
//! `libavcodec/x86/cavsidct.asm` (FFmpeg release/9.1) with the C reference
//! `cavs_idct8_add_c` from `libavcodec/cavsdsp.c` (release/9.1 merged the
//! former `libavcodec/cavsidct.c` into `cavsdsp.c`) and the x86 registration
//! in `libavcodec/x86/cavsdsp.c`.
//!
//! ## Ported kernels
//!
//! | Rust entry point | upstream asm | C reference |
//! |---|---|---|
//! | `cavs_idct8` | `ff_cavs_idct8_sse2` | transform extracted from `cavs_idct8_add_c` |
//! | `cavs_idct8_add` | `cavs_idct8_add_sse2` (`ff_cavs_idct8_sse2` + `ff_add_pixels_clamped_sse2`) | `cavs_idct8_add_c` |
//!
//! Dispatch mirrors `ff_cavsdsp_init_x86()`: SSE2 for both kernels, AVX2
//! (x86_64 only) overriding them. Every entry point falls back to the scalar
//! C transcription, which is the differential oracle.
//!
//! ## Bit-exactness notes (the traps of this kernel)
//!
//! The upstream SSE2 asm is **not** bit-exact with the C reference (verified
//! empirically against an assembled `cavsidct.asm`). This port reproduces the
//! **C** exactly for *all* `int16_t` inputs by computing in 32-bit lanes,
//! following the `vc1dsp_inv_trans` precedent:
//!
//! - **Output transpose.** The asm emits the transform *transposed*: its
//!   second pass runs on the transposed intermediate and stores the rows
//!   directly. FFmpeg compensates in the decoder by setting
//!   `idct_perm = FF_IDCT_PERM_TRANSPOSE` and permuting the coefficient
//!   scan (`ff_permute_scantable`). The C reference uses
//!   `idct_perm = FF_IDCT_PERM_NONE` and writes the untransposed layout.
//!   This port always produces the **C layout**.
//! - **Pass-2 rounding.** The asm adds `pw_64` to the second-pass `a4`/`a5`
//!   before the final `>> 7`; the C adds nothing (pure truncation). The asm
//!   is a rounded IDCT, the C truncates. This port follows the C.
//! - **DC bias.** The C does `block[0] += 8` before the first pass; the asm
//!   does not (its `+4` first-pass rounding is a different constant). This
//!   port follows the C.
//! - **16-bit vs 32-bit intermediates.** The asm computes every intermediate
//!   in wrapping 16-bit lanes (`paddw`/`psubw`); the C computes in `int`
//!   and truncates only at the `int16_t` stores. For out-of-spec
//!   coefficients the asm wraps mid-transform where the C does not. This
//!   port computes in 32-bit lanes and truncates with `(v << 16) >> 16` +
//!   `packssdw`, which is exact because every lane is already in `int16_t`
//!   range — the C truncation, not the asm's saturating/wrapping pack.
//! - **`block` mutation.** The C overwrites `block` with the first-pass
//!   intermediate (after the `+8` DC bias); the asm leaves `block`
//!   untouched. This port replicates the C state in *all* paths (scalar and
//!   SIMD), so the block after the call is identical everywhere.
//! - **Alignment.** The asm uses `mova` (16-byte alignment) on `in`/`out`;
//!   all loads/stores here are unaligned.
//! - **Stride.** The C second pass walks columns while the SIMD walk is
//!   row-batched; the two are equivalent only when no two destination rows
//!   overlap, so the SIMD add paths require `stride >= 8` and fall back to
//!   the scalar C transcription otherwise (which reproduces the C's exact
//!   per-contribution `av_clip_uint8` read-modify-write order).
//!
//! ## Lane model
//!
//! One 1-D pass transforms 8 independent rows. `pmaddwd` coefficient pairs
//! `(s0,s4)`, `(s1,s5)`, `(s2,s6)`, `(s3,s7)` build the even part
//! (`a4..a7`) directly; the odd part (`a0..a3`) mixes two pairs per value
//! (`3*s1 - 2*s7` etc.), so it uses two `pmaddwd` per output. All lanes are
//! `i32`; between the two passes the intermediate is truncated to `int16_t`
//! and transposed, reproducing the C's in-place `block` intermediate.

use crate::dispatch::{has_avx2, has_sse2};

/// True when a plane of `len` bytes covers an 8x8 block with `stride` bytes
/// between rows.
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
// bounded by ~2.13 * 10^6 < 2^31, so the plain `+`/`-`/`*` below can never
// overflow and match the C bit-for-bit.

/// One 1-D 8-point pass of the C reference (`rnd` = 4 first pass, 0 second;
/// `shift` = 3 first pass, 7 second).
#[inline]
fn idct8_pass_c(x: [i32; 8], rnd: i32, shift: u32) -> [i32; 8] {
    let a0 = 3 * x[1] - 2 * x[7];
    let a1 = 3 * x[3] + 2 * x[5];
    let a2 = 2 * x[3] - 3 * x[5];
    let a3 = 2 * x[1] + 3 * x[7];

    let b4 = 2 * (a0 + a1 + a3) + a1;
    let b5 = 2 * (a0 - a1 + a2) + a0;
    let b6 = 2 * (a3 - a2 - a1) + a3;
    let b7 = 2 * (a0 - a2 - a3) - a2;

    let a7 = 4 * x[2] - 10 * x[6];
    let a6 = 4 * x[6] + 10 * x[2];
    let a5 = 8 * (x[0] - x[4]) + rnd;
    let a4 = 8 * (x[0] + x[4]) + rnd;

    let b0 = a4 + a6;
    let b1 = a5 + a7;
    let b2 = a5 - a7;
    let b3 = a4 - a6;

    [
        (b0 + b4) >> shift,
        (b1 + b5) >> shift,
        (b2 + b6) >> shift,
        (b3 + b7) >> shift,
        (b3 - b7) >> shift,
        (b2 - b6) >> shift,
        (b1 - b5) >> shift,
        (b0 - b4) >> shift,
    ]
}

/// Raw 8x8 transform in the C layout (`ff_cavs_idct8_sse2`'s contract:
/// `out` = transform of `block`, no DC bias, no pixel add). The upstream
/// asm returns the transpose of this; see the module docs.
pub fn cavs_idct8_scalar(out: &mut [i16], block: &[i16]) {
    debug_assert!(out.len() >= 64);
    debug_assert!(block.len() >= 64);
    let mut src = [0i16; 64];
    src.copy_from_slice(&block[..64]);
    // First pass: rows, in place (the C writes the intermediate back).
    for i in 0..8 {
        let x: [i32; 8] = core::array::from_fn(|j| src[8 * i + j] as i32);
        let o = idct8_pass_c(x, 4, 3);
        for (j, &v) in o.iter().enumerate() {
            src[8 * i + j] = v as i16;
        }
    }
    // Second pass: columns, strided write (the C's `dst[i + k*stride]`).
    for i in 0..8 {
        let x: [i32; 8] = core::array::from_fn(|j| src[8 * j + i] as i32);
        let o = idct8_pass_c(x, 0, 7);
        for k in 0..8 {
            out[8 * k + i] = o[k] as i16;
        }
    }
}

/// `cavs_idct8_add_c`: 8x8 inverse transform added to `dst` (clipped),
/// overwriting `block` with the first-pass intermediate exactly like the C.
pub fn cavs_idct8_add_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));
    block[0] = block[0].wrapping_add(8);
    for i in 0..8 {
        let x: [i32; 8] = core::array::from_fn(|j| block[8 * i + j] as i32);
        let o = idct8_pass_c(x, 4, 3);
        for (j, &v) in o.iter().enumerate() {
            block[8 * i + j] = v as i16;
        }
    }
    for i in 0..8 {
        let x: [i32; 8] = core::array::from_fn(|j| block[8 * j + i] as i32);
        let o = idct8_pass_c(x, 0, 7);
        for k in 0..8 {
            dst[k * stride + i] = clip_u8(dst[k * stride + i] as i32 + o[k]);
        }
    }
}

// ---------------------------------------------------------------- dispatch

/// Raw 8x8 transform in the C layout: AVX2 when available (x86_64), else
/// SSE2, else C scalar.
pub fn cavs_idct8(out: &mut [i16], block: &[i16]) {
    debug_assert!(out.len() >= 64);
    debug_assert!(block.len() >= 64);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // debug_asserts above guarantee the 64-coefficient buffers.
            unsafe { simd::cavs_idct8_avx2(out, block) };
            return;
        }
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: feature checks as in `cavs_idct8`; the debug_asserts
            // guarantee the 64-coefficient buffers.
            unsafe { simd::cavs_idct8_sse2(out, block) };
            return;
        }
    }
    cavs_idct8_scalar(out, block);
}

/// `cavs_idct8_add_c`: AVX2 when available (x86_64), else SSE2, else C
/// scalar.
///
/// The SIMD paths require `stride >= 8` (non-overlapping destination rows):
/// the C second pass walks columns while the SIMD walk is row-batched, which
/// is only equivalent when no two destination rows overlap. Smaller
/// (pathological) strides fall back to the scalar C transcription, which
/// reproduces the C's exact read-modify-write order.
pub fn cavs_idct8_add(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if stride >= 8 {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: feature checks as in `cavs_idct8`; the debug_asserts
                // guarantee the plane and block bounds, and stride >= 8 means
                // the destination rows do not overlap.
                unsafe { simd::cavs_idct8_add_avx2(dst, stride, block) };
                return;
            }
            if has_sse2() && std::is_x86_feature_detected!("sse2") {
                // SAFETY: feature checks as in `cavs_idct8`; the debug_asserts
                // guarantee the plane and block bounds, and stride >= 8 means
                // the destination rows do not overlap.
                unsafe { simd::cavs_idct8_add_sse2(dst, stride, block) };
                return;
            }
        }
    }
    cavs_idct8_add_scalar(dst, stride, block);
}

// ---------------------------------------------------------------- SIMD

/// x86_64 SSE2/AVX2 kernels. Every operation is the wrapping two's-complement
/// `i32` equivalent of the C `int` arithmetic; the only 16-bit steps are the
/// loads, the `int16_t` intermediate truncation and the final `packuswb`
/// clip, each of which is exact by construction (see the module docs).
#[cfg(target_arch = "x86_64")]
mod simd {
    use core::arch::x86_64::*;

    /// Gather the `(s0,s4)`, `(s1,s5)`, `(s2,s6)`, `(s3,s7)` pairs of 4 rows
    /// (8 `i16` each) into 4 dword-lane vectors (lane `k` = row `k`).
    ///
    /// Per row, `unpacklo_epi16(r, r>>64)` yields the dwords
    /// `[(s0,s4),(s1,s5),(s2,s6),(s3,s7)]`; the 4x4 dword transpose then
    /// puts one pair-column per output register.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn gather_pairs_sse2(
        r0: __m128i,
        r1: __m128i,
        r2: __m128i,
        r3: __m128i,
    ) -> (__m128i, __m128i, __m128i, __m128i) {
        // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
        unsafe {
            let p0 = _mm_unpacklo_epi16(r0, _mm_srli_si128(r0, 8));
            let p1 = _mm_unpacklo_epi16(r1, _mm_srli_si128(r1, 8));
            let p2 = _mm_unpacklo_epi16(r2, _mm_srli_si128(r2, 8));
            let p3 = _mm_unpacklo_epi16(r3, _mm_srli_si128(r3, 8));
            let t0 = _mm_unpacklo_epi32(p0, p1);
            let t1 = _mm_unpackhi_epi32(p0, p1);
            let t2 = _mm_unpacklo_epi32(p2, p3);
            let t3 = _mm_unpackhi_epi32(p2, p3);
            (
                _mm_unpacklo_epi64(t0, t2),
                _mm_unpackhi_epi64(t0, t2),
                _mm_unpacklo_epi64(t1, t3),
                _mm_unpackhi_epi64(t1, t3),
            )
        }
    }

    /// One 1-D 8-point pass on 4 dword lanes (one independent transform per
    /// lane). `p04`/`p15`/`p26`/`p37` hold the `(s0,s4)`/`(s1,s5)`/
    /// `(s2,s6)`/`(s3,s7)` pairs. `rnd` = 4 first pass, 0 second.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn idct8_1d_sse2<const SHIFT: i32>(
        p04: __m128i,
        p15: __m128i,
        p26: __m128i,
        p37: __m128i,
        rnd: i32,
    ) -> [__m128i; 8] {
        // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
        unsafe {
            let c8_8 = _mm_setr_epi16(8, 8, 8, 8, 8, 8, 8, 8);
            let c8_m8 = _mm_setr_epi16(8, -8, 8, -8, 8, -8, 8, -8);
            let c10_4 = _mm_setr_epi16(10, 4, 10, 4, 10, 4, 10, 4);
            let c4_m10 = _mm_setr_epi16(4, -10, 4, -10, 4, -10, 4, -10);
            let c3_0 = _mm_setr_epi16(3, 0, 3, 0, 3, 0, 3, 0);
            let c2_0 = _mm_setr_epi16(2, 0, 2, 0, 2, 0, 2, 0);
            let c0_2 = _mm_setr_epi16(0, 2, 0, 2, 0, 2, 0, 2);
            let c0_m3 = _mm_setr_epi16(0, -3, 0, -3, 0, -3, 0, -3);
            let c0_3 = _mm_setr_epi16(0, 3, 0, 3, 0, 3, 0, 3);
            let c0_m2 = _mm_setr_epi16(0, -2, 0, -2, 0, -2, 0, -2);
            let r = _mm_set1_epi32(rnd);
            // even part
            let a4 = _mm_add_epi32(_mm_madd_epi16(p04, c8_8), r);
            let a5 = _mm_add_epi32(_mm_madd_epi16(p04, c8_m8), r);
            let a6 = _mm_madd_epi16(p26, c10_4);
            let a7 = _mm_madd_epi16(p26, c4_m10);
            // odd part: a0 = 3*s1 - 2*s7, a3 = 2*s1 + 3*s7,
            //           a1 = 3*s3 + 2*s5, a2 = 2*s3 - 3*s5
            let a0 = _mm_add_epi32(_mm_madd_epi16(p15, c3_0), _mm_madd_epi16(p37, c0_m2));
            let a3 = _mm_add_epi32(_mm_madd_epi16(p15, c2_0), _mm_madd_epi16(p37, c0_3));
            let a1 = _mm_add_epi32(_mm_madd_epi16(p37, c3_0), _mm_madd_epi16(p15, c0_2));
            let a2 = _mm_add_epi32(_mm_madd_epi16(p37, c2_0), _mm_madd_epi16(p15, c0_m3));
            let b0 = _mm_add_epi32(a4, a6);
            let b1 = _mm_add_epi32(a5, a7);
            let b2 = _mm_sub_epi32(a5, a7);
            let b3 = _mm_sub_epi32(a4, a6);
            // b4 = 2*(a0+a1+a3) + a1, b5 = 2*(a0-a1+a2) + a0,
            // b6 = 2*(a3-a2-a1) + a3, b7 = 2*(a0-a2-a3) - a2
            let s = _mm_add_epi32(_mm_add_epi32(a0, a1), a3);
            let b4 = _mm_add_epi32(_mm_slli_epi32(s, 1), a1);
            let s = _mm_add_epi32(_mm_sub_epi32(a0, a1), a2);
            let b5 = _mm_add_epi32(_mm_slli_epi32(s, 1), a0);
            let s = _mm_sub_epi32(_mm_sub_epi32(a3, a2), a1);
            let b6 = _mm_add_epi32(_mm_slli_epi32(s, 1), a3);
            let s = _mm_sub_epi32(_mm_sub_epi32(a0, a2), a3);
            let b7 = _mm_sub_epi32(_mm_slli_epi32(s, 1), a2);
            [
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(b0, b4)),
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(b1, b5)),
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(b2, b6)),
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(b3, b7)),
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(b3, b7)),
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(b2, b6)),
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(b1, b5)),
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(b0, b4)),
            ]
        }
    }

    /// Truncate 4 i32 lanes to i16 (wrapping, like the C `int16_t` store)
    /// and pack them into the low 64 bits. The high 64 bits are a duplicate
    /// of the low ones (from `packssdw v, v`) and must be ignored.
    ///
    /// The `<< 16 >> 16` sign-extend trick makes the following `packssdw`
    /// exact: every lane is already in `int16_t` range, so no saturation can
    /// occur. This is the C truncation, not the asm's wrapping/saturating
    /// 16-bit arithmetic.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn trunc4_i32_to_i16(v: __m128i) -> __m128i {
        // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
        unsafe {
            let t = _mm_slli_epi32(v, 16);
            let t = _mm_srai_epi32(t, 16);
            _mm_packs_epi32(t, t)
        }
    }

    /// Transpose the 4x4 `i16` matrix `o[0..3]` (each 4 `i16` in the low
    /// 64 bits) into its 4 columns, each 4 `i16` in the low 64 bits.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn transpose4x4_i16(
        o0: __m128i,
        o1: __m128i,
        o2: __m128i,
        o3: __m128i,
    ) -> [__m128i; 4] {
        // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
        unsafe {
            let t0 = _mm_unpacklo_epi16(o0, o1);
            let t1 = _mm_unpacklo_epi16(o2, o3);
            let u0 = _mm_unpacklo_epi32(t0, t1);
            let u1 = _mm_unpackhi_epi32(t0, t1);
            [u0, _mm_srli_si128(u0, 8), u1, _mm_srli_si128(u1, 8)]
        }
    }

    /// Add the 8 clipped transform results `o` (i32 lanes) to the 8 bytes of
    /// `dest` row `row` and store them back.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn add_row8_clip_sse2(dp: *mut u8, row: usize, stride: usize, o: [__m128i; 2]) {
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

    /// Shared SSE2 core: first pass (rows) + second pass (columns), C layout.
    /// Writes the first-pass intermediate (64 `i16`, row-major) to `inter`
    /// exactly like the C writes it back to `block`, and returns the 8 output
    /// rows as `(lo, hi)` i32 lane pairs (lo = output columns 0..3, hi = 4..7).
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn cavs_core_sse2(inter: *mut i16, r: [__m128i; 8]) -> [[__m128i; 2]; 8] {
        // SAFETY: caller guarantees SSE2, that `r` holds the 8 loaded rows and
        // that `inter` points to 64 writable i16. All stores stay within
        // those 64 coefficients.
        unsafe {
            let (p04a, p15a, p26a, p37a) = gather_pairs_sse2(r[0], r[1], r[2], r[3]);
            let oa = idct8_1d_sse2::<3>(p04a, p15a, p26a, p37a, 4);
            let (p04b, p15b, p26b, p37b) = gather_pairs_sse2(r[4], r[5], r[6], r[7]);
            let ob = idct8_1d_sse2::<3>(p04b, p15b, p26b, p37b, 4);
            let oa16 = [
                trunc4_i32_to_i16(oa[0]),
                trunc4_i32_to_i16(oa[1]),
                trunc4_i32_to_i16(oa[2]),
                trunc4_i32_to_i16(oa[3]),
                trunc4_i32_to_i16(oa[4]),
                trunc4_i32_to_i16(oa[5]),
                trunc4_i32_to_i16(oa[6]),
                trunc4_i32_to_i16(oa[7]),
            ];
            let ob16 = [
                trunc4_i32_to_i16(ob[0]),
                trunc4_i32_to_i16(ob[1]),
                trunc4_i32_to_i16(ob[2]),
                trunc4_i32_to_i16(ob[3]),
                trunc4_i32_to_i16(ob[4]),
                trunc4_i32_to_i16(ob[5]),
                trunc4_i32_to_i16(ob[6]),
                trunc4_i32_to_i16(ob[7]),
            ];
            // First-pass intermediate in the C layout: row j =
            // [oa16[0][j]..oa16[7][j]] (rows 0..3) and
            // [ob16[0][j]..ob16[7][j]] (rows 4..7).
            let ta0123 = transpose4x4_i16(oa16[0], oa16[1], oa16[2], oa16[3]);
            let tb0123 = transpose4x4_i16(ob16[0], ob16[1], ob16[2], ob16[3]);
            let ta4567 = transpose4x4_i16(oa16[4], oa16[5], oa16[6], oa16[7]);
            let tb4567 = transpose4x4_i16(ob16[4], ob16[5], ob16[6], ob16[7]);
            for j in 0..4 {
                let row = _mm_unpacklo_epi64(ta0123[j], ta4567[j]);
                _mm_storeu_si128(inter.add(8 * j) as *mut __m128i, row);
            }
            for j in 0..4 {
                let row = _mm_unpacklo_epi64(tb0123[j], tb4567[j]);
                _mm_storeu_si128(inter.add(8 * (4 + j)) as *mut __m128i, row);
            }
            // Second pass: column c of the intermediate is
            // [oa16[c][0..3], ob16[c][0..3]].
            let t0 = _mm_unpacklo_epi64(oa16[0], ob16[0]);
            let t1 = _mm_unpacklo_epi64(oa16[1], ob16[1]);
            let t2 = _mm_unpacklo_epi64(oa16[2], ob16[2]);
            let t3 = _mm_unpacklo_epi64(oa16[3], ob16[3]);
            let t4 = _mm_unpacklo_epi64(oa16[4], ob16[4]);
            let t5 = _mm_unpacklo_epi64(oa16[5], ob16[5]);
            let t6 = _mm_unpacklo_epi64(oa16[6], ob16[6]);
            let t7 = _mm_unpacklo_epi64(oa16[7], ob16[7]);
            let (q04a, q15a, q26a, q37a) = gather_pairs_sse2(t0, t1, t2, t3);
            let pa = idct8_1d_sse2::<7>(q04a, q15a, q26a, q37a, 0);
            let (q04b, q15b, q26b, q37b) = gather_pairs_sse2(t4, t5, t6, t7);
            let pb = idct8_1d_sse2::<7>(q04b, q15b, q26b, q37b, 0);
            let mut rows: [[__m128i; 2]; 8] = [[_mm_setzero_si128(); 2]; 8];
            for k in 0..8 {
                rows[k] = [pa[k], pb[k]];
            }
            rows
        }
    }

    /// `ff_cavs_idct8_sse2` (C layout): raw 8x8 transform, no DC bias, no
    /// pixel add. `out` is fully overwritten.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn cavs_idct8_sse2(out: &mut [i16], block: &[i16]) {
        // SAFETY: caller guarantees SSE2, out.len() >= 64 and
        // block.len() >= 64. All loads and stores are unaligned and stay
        // within the 64 coefficients.
        unsafe {
            let bp = block.as_ptr();
            let op = out.as_mut_ptr();
            let r = [
                _mm_loadu_si128(bp as *const __m128i),
                _mm_loadu_si128(bp.add(8) as *const __m128i),
                _mm_loadu_si128(bp.add(16) as *const __m128i),
                _mm_loadu_si128(bp.add(24) as *const __m128i),
                _mm_loadu_si128(bp.add(32) as *const __m128i),
                _mm_loadu_si128(bp.add(40) as *const __m128i),
                _mm_loadu_si128(bp.add(48) as *const __m128i),
                _mm_loadu_si128(bp.add(56) as *const __m128i),
            ];
            // The core also writes the intermediate to `out`; the final store
            // below overwrites all of it.
            let rows = cavs_core_sse2(op, r);
            for k in 0..8 {
                let row = _mm_unpacklo_epi64(
                    trunc4_i32_to_i16(rows[k][0]),
                    trunc4_i32_to_i16(rows[k][1]),
                );
                _mm_storeu_si128(op.add(8 * k) as *mut __m128i, row);
            }
        }
    }

    /// `cavs_idct8_add_sse2`: transform + clamped add, C layout, `block`
    /// overwritten with the first-pass intermediate.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn cavs_idct8_add_sse2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
        // SAFETY: caller guarantees SSE2, block.len() >= 64, the plane covers
        // 7*stride + 8 bytes and stride >= 8 (non-overlapping rows). All
        // loads and stores are unaligned and stay within those bounds.
        unsafe {
            let bp = block.as_mut_ptr();
            let mut r = [
                _mm_loadu_si128(bp as *const __m128i),
                _mm_loadu_si128(bp.add(8) as *const __m128i),
                _mm_loadu_si128(bp.add(16) as *const __m128i),
                _mm_loadu_si128(bp.add(24) as *const __m128i),
                _mm_loadu_si128(bp.add(32) as *const __m128i),
                _mm_loadu_si128(bp.add(40) as *const __m128i),
                _mm_loadu_si128(bp.add(48) as *const __m128i),
                _mm_loadu_si128(bp.add(56) as *const __m128i),
            ];
            // C's `src[0][0] += 8` DC bias, applied before the first pass.
            r[0] = _mm_add_epi16(r[0], _mm_setr_epi16(8, 0, 0, 0, 0, 0, 0, 0));
            let rows = cavs_core_sse2(bp, r);
            let dp = dst.as_mut_ptr();
            for k in 0..8 {
                add_row8_clip_sse2(dp, k, stride, rows[k]);
            }
        }
    }

    // ---------------------------------------------------------------- AVX2

    /// Gather the `(s0,s4)`, `(s1,s5)`, `(s2,s6)`, `(s3,s7)` pairs of 8 rows
    /// (8 `i16` each) into 4 dword-lane vectors (lane `k` = row `k`). AVX2
    /// twin of `gather_pairs_sse2`: two SSE2 gathers combined per register.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_pairs_avx2(r: [__m128i; 8]) -> (__m256i, __m256i, __m256i, __m256i) {
        // SAFETY: pure register arithmetic; AVX2 guaranteed by the caller.
        unsafe {
            let (a04, a15, a26, a37) = gather_pairs_sse2(r[0], r[1], r[2], r[3]);
            let (b04, b15, b26, b37) = gather_pairs_sse2(r[4], r[5], r[6], r[7]);
            (
                _mm256_set_m128i(b04, a04),
                _mm256_set_m128i(b15, a15),
                _mm256_set_m128i(b26, a26),
                _mm256_set_m128i(b37, a37),
            )
        }
    }

    /// One 1-D 8-point pass on 8 dword lanes (one independent transform per
    /// lane). AVX2 twin of `idct8_1d_sse2`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn idct8_1d_avx2<const SHIFT: i32>(
        p04: __m256i,
        p15: __m256i,
        p26: __m256i,
        p37: __m256i,
        rnd: i32,
    ) -> [__m256i; 8] {
        // SAFETY: pure register arithmetic; AVX2 guaranteed by the caller.
        unsafe {
            let c8_8 = _mm256_setr_epi16(
                8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
            );
            let c8_m8 = _mm256_setr_epi16(
                8, -8, 8, -8, 8, -8, 8, -8, 8, -8, 8, -8, 8, -8, 8, -8,
            );
            let c10_4 = _mm256_setr_epi16(
                10, 4, 10, 4, 10, 4, 10, 4, 10, 4, 10, 4, 10, 4, 10, 4,
            );
            let c4_m10 = _mm256_setr_epi16(
                4, -10, 4, -10, 4, -10, 4, -10, 4, -10, 4, -10, 4, -10, 4, -10,
            );
            let c3_0 = _mm256_setr_epi16(
                3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0,
            );
            let c2_0 = _mm256_setr_epi16(
                2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0,
            );
            let c0_2 = _mm256_setr_epi16(
                0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2,
            );
            let c0_m3 = _mm256_setr_epi16(
                0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3,
            );
            let c0_3 = _mm256_setr_epi16(
                0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3,
            );
            let c0_m2 = _mm256_setr_epi16(
                0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2,
            );
            let r = _mm256_set1_epi32(rnd);
            let a4 = _mm256_add_epi32(_mm256_madd_epi16(p04, c8_8), r);
            let a5 = _mm256_add_epi32(_mm256_madd_epi16(p04, c8_m8), r);
            let a6 = _mm256_madd_epi16(p26, c10_4);
            let a7 = _mm256_madd_epi16(p26, c4_m10);
            let a0 = _mm256_add_epi32(_mm256_madd_epi16(p15, c3_0), _mm256_madd_epi16(p37, c0_m2));
            let a3 = _mm256_add_epi32(_mm256_madd_epi16(p15, c2_0), _mm256_madd_epi16(p37, c0_3));
            let a1 = _mm256_add_epi32(_mm256_madd_epi16(p37, c3_0), _mm256_madd_epi16(p15, c0_2));
            let a2 = _mm256_add_epi32(_mm256_madd_epi16(p37, c2_0), _mm256_madd_epi16(p15, c0_m3));
            let b0 = _mm256_add_epi32(a4, a6);
            let b1 = _mm256_add_epi32(a5, a7);
            let b2 = _mm256_sub_epi32(a5, a7);
            let b3 = _mm256_sub_epi32(a4, a6);
            let s = _mm256_add_epi32(_mm256_add_epi32(a0, a1), a3);
            let b4 = _mm256_add_epi32(_mm256_slli_epi32(s, 1), a1);
            let s = _mm256_add_epi32(_mm256_sub_epi32(a0, a1), a2);
            let b5 = _mm256_add_epi32(_mm256_slli_epi32(s, 1), a0);
            let s = _mm256_sub_epi32(_mm256_sub_epi32(a3, a2), a1);
            let b6 = _mm256_add_epi32(_mm256_slli_epi32(s, 1), a3);
            let s = _mm256_sub_epi32(_mm256_sub_epi32(a0, a2), a3);
            let b7 = _mm256_sub_epi32(_mm256_slli_epi32(s, 1), a2);
            [
                _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(b0, b4)),
                _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(b1, b5)),
                _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(b2, b6)),
                _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(b3, b7)),
                _mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(b3, b7)),
                _mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(b2, b6)),
                _mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(b1, b5)),
                _mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(b0, b4)),
            ]
        }
    }

    /// Truncate 8 i32 lanes to i16 (wrapping) and pack them into a __m128i.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn trunc8_i32_to_i16(v: __m256i) -> __m128i {
        // SAFETY: pure register arithmetic; AVX2 guaranteed by the caller.
        unsafe {
            let t = _mm256_slli_epi32(v, 16);
            let t = _mm256_srai_epi32(t, 16);
            let lo = _mm256_castsi256_si128(t);
            let hi = _mm256_extracti128_si256::<1>(t);
            _mm_packs_epi32(lo, hi)
        }
    }

    /// Transpose the 8x8 i16 matrix `o[0..7]` (each 8 i16) into `t[0..7]`
    /// with `t_r[j] = o_j[r]`.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn transpose8x8_i16(o: [__m128i; 8]) -> [__m128i; 8] {
        // SAFETY: pure register arithmetic; SSE2 guaranteed by the caller.
        unsafe {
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
    }

    /// Add the 8 clipped transform results `o` (i32 lanes) to the 8 bytes of
    /// `dest` row `row` and store them back.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn add_row8_clip_avx2(dp: *mut u8, row: usize, stride: usize, o: __m256i) {
        // SAFETY: caller guarantees the plane covers (rows-1)*stride + 8 bytes
        // and row < rows; AVX2 guaranteed.
        unsafe {
            let p = dp.add(row * stride);
            let d = _mm_loadl_epi64(p as *const __m128i);
            let d32 = _mm256_cvtepu8_epi32(d);
            let sum = _mm256_add_epi32(d32, o);
            let lo = _mm256_castsi256_si128(sum);
            let hi = _mm256_extracti128_si256::<1>(sum);
            // packssdw + packuswb == clamp(v, 0, 255) for any i32 lane.
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(p as *mut __m128i, p8);
        }
    }

    /// Shared AVX2 core: first pass (8 rows in parallel) + second pass
    /// (8 columns in parallel), C layout. Writes the first-pass intermediate
    /// (64 `i16`, row-major) to `inter` exactly like the C writes it back to
    /// `block`, and returns the 8 output rows (lane `k` = row `k`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cavs_core_avx2(inter: *mut i16, r: [__m128i; 8]) -> [__m256i; 8] {
        // SAFETY: caller guarantees AVX2, that `r` holds the 8 loaded rows and
        // that `inter` points to 64 writable i16. All stores stay within
        // those 64 coefficients.
        unsafe {
            let (p04, p15, p26, p37) = gather_pairs_avx2(r);
            let o = idct8_1d_avx2::<3>(p04, p15, p26, p37, 4);
            // o[k] = column k of the first-pass result (all 8 rows).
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
            // First-pass intermediate in the C layout: row j is the transpose
            // of the o16 matrix's row j.
            let t = transpose8x8_i16(o16);
            for j in 0..8 {
                _mm_storeu_si128(inter.add(8 * j) as *mut __m128i, t[j]);
            }
            // Second pass: lane c transforms column c of the intermediate
            // (= o16[c]); the result p[k] is output row k directly.
            let (q04, q15, q26, q37) = gather_pairs_avx2(o16);
            idct8_1d_avx2::<7>(q04, q15, q26, q37, 0)
        }
    }

    /// `ff_cavs_idct8_sse2` (C layout): raw 8x8 transform, no DC bias, no
    /// pixel add. `out` is fully overwritten.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn cavs_idct8_avx2(out: &mut [i16], block: &[i16]) {
        // SAFETY: caller guarantees AVX2, out.len() >= 64 and
        // block.len() >= 64. All loads and stores are unaligned and stay
        // within the 64 coefficients.
        unsafe {
            let bp = block.as_ptr();
            let op = out.as_mut_ptr();
            let r = [
                _mm_loadu_si128(bp as *const __m128i),
                _mm_loadu_si128(bp.add(8) as *const __m128i),
                _mm_loadu_si128(bp.add(16) as *const __m128i),
                _mm_loadu_si128(bp.add(24) as *const __m128i),
                _mm_loadu_si128(bp.add(32) as *const __m128i),
                _mm_loadu_si128(bp.add(40) as *const __m128i),
                _mm_loadu_si128(bp.add(48) as *const __m128i),
                _mm_loadu_si128(bp.add(56) as *const __m128i),
            ];
            // The core also writes the intermediate to `out`; the final store
            // below overwrites all of it.
            let p = cavs_core_avx2(op, r);
            for k in 0..8 {
                _mm_storeu_si128(op.add(8 * k) as *mut __m128i, trunc8_i32_to_i16(p[k]));
            }
        }
    }

    /// `cavs_idct8_add_sse2` (AVX2): transform + clamped add, C layout,
    /// `block` overwritten with the first-pass intermediate.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn cavs_idct8_add_avx2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
        // SAFETY: caller guarantees AVX2, block.len() >= 64, the plane covers
        // 7*stride + 8 bytes and stride >= 8 (non-overlapping rows). All
        // loads and stores are unaligned and stay within those bounds.
        unsafe {
            let bp = block.as_mut_ptr();
            let mut r = [
                _mm_loadu_si128(bp as *const __m128i),
                _mm_loadu_si128(bp.add(8) as *const __m128i),
                _mm_loadu_si128(bp.add(16) as *const __m128i),
                _mm_loadu_si128(bp.add(24) as *const __m128i),
                _mm_loadu_si128(bp.add(32) as *const __m128i),
                _mm_loadu_si128(bp.add(40) as *const __m128i),
                _mm_loadu_si128(bp.add(48) as *const __m128i),
                _mm_loadu_si128(bp.add(56) as *const __m128i),
            ];
            // C's `src[0][0] += 8` DC bias, applied before the first pass.
            r[0] = _mm_add_epi16(r[0], _mm_setr_epi16(8, 0, 0, 0, 0, 0, 0, 0));
            let p = cavs_core_avx2(bp, r);
            let dp = dst.as_mut_ptr();
            for k in 0..8 {
                add_row8_clip_avx2(dp, k, stride, p[k]);
            }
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

    fn need(stride: usize, w: usize, h: usize) -> usize {
        if h == 0 {
            0
        } else {
            (h - 1) * stride + w
        }
    }

    #[test]
    fn raw_matches_scalar() {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
            let block = pattern_i16(64, seed);
            let mut oa = [0i16; 64];
            let mut ob = [0i16; 64];
            cavs_idct8_scalar(&mut oa, &block);
            cavs_idct8(&mut ob, &block);
            assert_eq!(oa, ob, "raw seed={seed}");
        }
    }

    #[test]
    fn add_matches_scalar() {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
            let block = pattern_i16(64, seed);
            for stride in [8usize, 9, 11, 16, 17, 33] {
                let len = need(stride, 8, 8);
                let init = pattern_u8(len, seed ^ 0x1234);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block.clone();
                let mut bb = block.clone();
                cavs_idct8_add_scalar(&mut da, stride, &mut ba);
                cavs_idct8_add(&mut db, stride, &mut bb);
                assert_eq!(da, db, "add stride={stride} seed={seed}");
                assert_eq!(ba, bb, "add block stride={stride} seed={seed}");
            }
        }
    }

    #[test]
    fn lane_positions_match_scalar() {
        let values = [i16::MIN, -32767, -2048, -129, -1, 0, 1, 129, 2048, 32767, i16::MAX];
        for pos in 0..64 {
            for &v in &values {
                let mut block = [0i16; 64];
                block[pos] = v;
                let mut oa = [0i16; 64];
                let mut ob = [0i16; 64];
                cavs_idct8_scalar(&mut oa, &block);
                cavs_idct8(&mut ob, &block);
                assert_eq!(oa, ob, "raw pos={pos} v={v}");

                let stride = 13usize;
                let len = need(stride, 8, 8);
                let init = pattern_u8(len, 0xABCD);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block;
                let mut bb = block;
                cavs_idct8_add_scalar(&mut da, stride, &mut ba);
                cavs_idct8_add(&mut db, stride, &mut bb);
                assert_eq!(da, db, "add pos={pos} v={v}");
                assert_eq!(ba, bb);
            }
        }
    }

    #[test]
    fn extreme_blocks_match_scalar() {
        let blocks: Vec<Vec<i16>> = vec![
            vec![0i16; 64],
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
            let mut oa = [0i16; 64];
            let mut ob = [0i16; 64];
            cavs_idct8_scalar(&mut oa, block);
            cavs_idct8(&mut ob, block);
            assert_eq!(oa, ob, "raw extreme");

            for stride in [8usize, 11, 16] {
                let len = need(stride, 8, 8);
                let init = pattern_u8(len, 0x9999);
                let mut da = init.clone();
                let mut db = init.clone();
                let mut ba = block.clone();
                let mut bb = block.clone();
                cavs_idct8_add_scalar(&mut da, stride, &mut ba);
                cavs_idct8_add(&mut db, stride, &mut bb);
                assert_eq!(da, db, "add extreme stride={stride}");
                assert_eq!(ba, bb);
            }
        }
    }

    #[test]
    fn canaries_and_unaligned() {
        const CANARY: u8 = 0x6D;
        const BPAD: i16 = 0x5A5A;
        let block = pattern_i16(64, 0x4242);
        for &stride in &[1usize, 2, 7, 8, 9, 11, 16, 17, 23, 32, 33, 64] {
            let len = need(stride, 8, 8);
            let init = pattern_u8(len, 0x1111);
            let pad = 21usize;
            let mut buf = vec![CANARY; pad + len + pad];
            buf[pad..pad + len].copy_from_slice(&init);
            let mut bbuf = [BPAD; 64 + 16];
            bbuf[..64].copy_from_slice(&block);
            let mut expected = init.clone();
            let mut eb = block.clone();
            cavs_idct8_add_scalar(&mut expected, stride, &mut eb);
            cavs_idct8_add(&mut buf[pad..pad + len], stride, &mut bbuf[..64]);
            assert_eq!(&buf[pad..pad + len], &expected[..], "add stride={stride}");
            assert_eq!(&bbuf[..64], &eb[..], "add block stride={stride}");
            assert!(bbuf[64..].iter().all(|&v| v == BPAD), "add block tail");
            assert!(buf[..pad].iter().all(|&v| v == CANARY), "add pre");
            assert!(buf[pad + len..].iter().all(|&v| v == CANARY), "add post");
        }
        // Unaligned destination starts.
        for off in [1usize, 3, 7] {
            for &stride in &[8usize, 13, 32] {
                let len = need(stride, 8, 8);
                let init = pattern_u8(len, 0x8888);
                let pad = 17usize;
                let mut buf = vec![CANARY; pad + len + off];
                buf[pad + off..pad + off + len].copy_from_slice(&init);
                let mut expected = init.clone();
                let mut eb = block.clone();
                cavs_idct8_add_scalar(&mut expected, stride, &mut eb);
                let mut b = block.clone();
                cavs_idct8_add(&mut buf[pad + off..pad + off + len], stride, &mut b);
                assert_eq!(&buf[pad + off..pad + off + len], &expected[..], "add unaligned off={off}");
                assert_eq!(b, eb);
                assert!(buf[..pad + off].iter().all(|&v| v == CANARY));
            }
        }
        // Unaligned raw-transform buffers.
        for off in [1usize, 3, 7] {
            let mut oa = [0i16; 64 + 8];
            let mut ob = [0i16; 64 + 8];
            let block = pattern_i16(64, 0x7777);
            cavs_idct8_scalar(&mut oa[..64], &block);
            cavs_idct8(&mut ob[off..off + 64], &block);
            assert_eq!(&oa[..64], &ob[off..off + 64], "raw unaligned off={off}");
        }
    }

    #[test]
    fn small_strides_fall_back_to_scalar() {
        // stride < 8: overlapping destination rows. The SIMD paths must fall
        // back to the scalar C transcription, which reproduces the C's exact
        // per-contribution clip order.
        let block = pattern_i16(64, 0x1234);
        for &stride in &[1usize, 2, 3, 4, 5, 6, 7] {
            let len = need(stride, 8, 8);
            let init = pattern_u8(len, 0x5678);
            let mut da = init.clone();
            let mut db = init.clone();
            let mut ba = block.clone();
            let mut bb = block.clone();
            cavs_idct8_add_scalar(&mut da, stride, &mut ba);
            cavs_idct8_add(&mut db, stride, &mut bb);
            assert_eq!(da, db, "small stride={stride}");
            assert_eq!(ba, bb);
        }
    }

    #[test]
    fn dispatch_respects_mask() {
        // Single test touching the global CPU-flag atomics (serial by
        // construction). Forcing the mask off must select the scalar path,
        // which is bit-identical to the SIMD paths.
        use rustmpeg_util::cpu::{
            av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
            AV_CPU_FLAG_SSE2,
        };
        let saved_mask = av_get_cpu_flags_mask();
        let block = pattern_i16(64, 0xBEEF);
        let stride = 9usize;
        let len = need(stride, 8, 8);
        let init = pattern_u8(len, 0xCAFE);

        let mut expected = init.clone();
        let mut eb = block.clone();
        cavs_idct8_add_scalar(&mut expected, stride, &mut eb);

        // Force SIMD on (only meaningful when the CPU actually has it).
        av_set_cpu_flags_mask(i32::MAX);
        av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2);
        let mut db = init.clone();
        let mut bb = block.clone();
        cavs_idct8_add(&mut db, stride, &mut bb);
        assert_eq!(db, expected, "forced simd");
        assert_eq!(bb, eb);

        // Mask everything off: the scalar path must be selected and match.
        av_set_cpu_flags_mask(0);
        av_force_cpu_flags(-1);
        let mut dc = init.clone();
        let mut bc = block.clone();
        cavs_idct8_add(&mut dc, stride, &mut bc);
        assert_eq!(dc, expected, "masked scalar");
        assert_eq!(bc, eb);

        // Raw transform under the mask as well.
        let mut oa = [0i16; 64];
        let mut ob = [0i16; 64];
        cavs_idct8_scalar(&mut oa, &block);
        cavs_idct8(&mut ob, &block);
        assert_eq!(oa, ob, "raw masked");

        av_set_cpu_flags_mask(saved_mask);
        av_force_cpu_flags(-1);
    }
}
