/*
 * Vorbis DSP kernels.
 *
 * Clean-room port of FFmpeg release/9.1:
 *   * `libavcodec/vorbisdsp.c`          — C reference
 *                                         (`vorbis_inverse_coupling_c`),
 *   * `libavcodec/vorbisdsp.h`          — `VorbisDSPContext` ("assume len
 *                                         is a multiple of 4, and arrays
 *                                         are 16-byte aligned"),
 *   * `libavcodec/x86/vorbisdsp.asm`    — SSE kernel (`vorbis_inverse_coupling`,
 *                                         Loren Merritt, 2006),
 *   * `libavcodec/x86/vorbisdsp_init.c` — runtime dispatch (`EXTERNAL_SSE`),
 *   * `tests/checkasm/vorbisdsp.c`      — checkasm harness (LEN 512,
 *                                         `randomize_stddev(.., 10.0)`,
 *                                         `float_near_abs_eps`).
 *
 * # Kernel — Vorbis square-polar inverse coupling
 *
 * The Vorbis decoder couples channel pairs in the square-polar domain:
 * for every coupling step (applied in reverse order, see
 * `libavcodec/vorbisdec.c` `apply_coupling`) the magnitude `mag` and
 * angle `ang` of one channel are folded into another.  The kernel is the
 * per-block inverse transform:
 *
 * ```text
 * for i in 0..blocksize:
 *     angi = ang[i]; magi = mag[i];
 *     if magi > 0:
 *         if angi > 0: ang[i] = magi - angi
 *         else:        ang[i] = magi; mag[i] = magi + angi
 *     else:
 *         if angi > 0: ang[i] = magi + angi
 *         else:        ang[i] = magi; mag[i] = magi - angi
 * ```
 *
 * # The asm (line-by-line) and the signed-zero trap
 *
 * `libavcodec/x86/vorbisdsp.asm` (`INIT_XMM sse`) processes 4 floats per
 * iteration.  The pointer walk is a counting trick (mag/ang are advanced
 * to `base + blocksize`, the index starts at `-blocksize` and counts up);
 * the lane order is forward:
 *
 * ```asm
 * mova    m5, [pdw_80000000]      ; broadcast sign-bit mask
 * ...
 * .loop:
 * mova    m0, [magq+block_sizeq]  ; m = mag
 * mova    m1, [angq+block_sizeq]  ; a = ang
 * xorps   m2, m2
 * xorps   m3, m3
 * cmpltps m2, m0                  ; m2 = (0 < m)  ->  m > 0.0
 * cmpltps m3, m1                  ; m3 = (0 < a)  ->  a > 0.0
 * andps   m2, m5                  ; sign(m) where m > 0
 * xorps   m1, m2                  ; a ^= sign(m) where m > 0
 * mova    m4, m3
 * andps   m3, m1                  ; (a > 0) & (a ^ sign(m))
 * andnps  m4, m1                  ; ~(a > 0) & (a ^ sign(m))
 * addps   m3, m0                  ; ang = m + ((a > 0) & (a ^ sign(m)))
 * subps   m0, m4                  ; mag = m - (~(a > 0) & (a ^ sign(m)))
 * mova    [angq+block_sizeq], m3
 * mova    [magq+block_sizeq], m0
 * add     block_sizeq, mmsize
 * jl      .loop
 * ```
 *
 * (`cmpltps` is the `CMPPS` LT pseudo-op: `cmpltps x, y` expands to
 * `CMPPS x, y, 1`, i.e. `x = (x < y)`.  With a zeroed destination the
 * mask is `0 < m`, i.e. `m > 0.0`; the upstream comments `; m < 0.0` /
 * `; a < 0.0` are misleading — the mask selects *positive* values.)
 *
 * The asm is NOT bit-exact with the C reference.  Both compute the same
 * four sign cases, but the C reference *copies* `ang[i] = magi` in the
 * two `angi <= 0` branches while the asm computes `ang = m + 0`.  The two
 * differ exactly when `magi` is `-0.0` (then `m + 0.0 = +0.0`):
 *
 * ```text
 * mag = -0.0, ang = -0.0:  C: ang = -0.0   asm: ang = +0.0
 * mag = -0.0, ang = +0.0:  C: ang = -0.0   asm: ang = +0.0
 * mag = -0.0, ang <  0.0:  C: ang = -0.0   asm: ang = +0.0
 * mag = -0.0, ang = NaN:   C: ang = -0.0   asm: ang = +0.0
 * ```
 *
 * (checkasm compares with `float_near_abs_eps`, and `-0.0 == +0.0`, so
 * upstream never notices; real Vorbis magnitudes are never `-0.0` either.
 * The `mag` result is bit-exact in every case.)
 *
 * This port follows the **C reference bit-exactly** (it is the oracle for
 * the differential tests).  The SIMD kernels therefore use the C-exact
 * select formulation instead of the asm's add/sub trick:
 *
 * ```text
 * mgt0 = m > 0.0;  agt0 = a > 0.0        (false for NaN and +-0.0)
 * sum  = m + a;    diff = m - a
 * sel_ang = mgt0 ? diff : sum            ; m > 0 ? m - a : m + a
 * sel_mag = mgt0 ? sum : diff            ; m > 0 ? m + a : m - a
 * ang = agt0 ? sel_ang : m               ; a > 0 ? (m>0 ? m-a : m+a) : m
 * mag = agt0 ? m     : sel_mag           ; a > 0 ? m : (m>0 ? m+a : m-a)
 * ```
 *
 * Every selected lane is the exact C expression (same operand order, same
 * rounding — there is no multiply, so no FMA-contraction hazard); the
 * unselected eager `m + a` / `m - a` have no side effects.  The `m` copy
 * lanes preserve `-0.0` and NaN payloads bit-for-bit.  The `and/or`
 * select is a bitwise blend, so LLVM may legally turn it into
 * `blendvps`/`vblendvps` with identical results.
 *
 * # NaN payloads
 *
 * NaN payload propagation is NOT part of the portable contract: LLVM does
 * not preserve NaN payloads (it may commute `a + b`, changing which NaN
 * operand wins the x86 precedence rule), and the C reference's own
 * payloads differ between compilers.  The differential tests therefore
 * compare two NaNs as EQUAL; signed zero, infinities and NaN-vs-finite
 * are still compared bit-exactly.  Matches `opusdsp` / `jpeg2000dsp`.
 *
 * # Buffer contract / tails
 *
 * Upstream assumes `blocksize % 4 == 0` and 16-byte-aligned arrays (the
 * asm uses `mova` and has no scalar tail).  This port uses unaligned
 * loads/stores everywhere and finishes every length with a scalar tail,
 * so any `blocksize` and any alignment is safe; results are identical.
 *
 * # Limit: aliasing
 *
 * `mag == ang` (the same buffer for both arguments) is NOT supported.
 * The C reference happens to be aliasing-safe (it skips the `mag[i]`
 * write in the two `angi > 0` branches), but the upstream asm stores
 * BOTH arrays unconditionally every iteration (and checkasm declares
 * `float *restrict mag, float *restrict ang`), so the SIMD kernels
 * inherit that contract: they write `mag[i]` and `ang[i]` on every
 * iteration.  The Vorbis decoder always passes distinct channels'
 * residue vectors (`mag * vlen` / `ang * vlen`), so this is the only
 * supported use.  The C reference is aliasing-safe by construction (it
 * skips the `mag` write in the `angi > 0` branches); the SIMD contract
 * is not.
 *
 * # Dispatch
 *
 * Upstream (`ff_vorbisdsp_init_x86`) installs the SSE kernel when
 * `EXTERNAL_SSE(cpu_flags)` (`AV_CPU_FLAG_SSE`).  This crate's dispatch
 * exposes `has_sse2()` — a superset gate (SSE2 is architectural on
 * x86_64 and the util detector sets SSE|SSE2 together); the
 * `av_force_cpu_flags` / `av_set_cpu_flags_mask` semantics are identical.
 * An AVX2 kernel (8 lanes, NOT upstream — a natural widening of the same
 * select formulation) is preferred when `has_avx2()` and
 * `is_x86_feature_detected!("avx2")`.  Both SIMD paths are bit-exact with
 * the scalar C reference.
 *
 * # Verification
 *
 * `crates/rustmpeg-simd/tests/oracle_simd_vorbisdsp.rs` — exhaustive
 * differential tests vs the scalar C reference: lane-position, canary,
 * unaligned, edge values (NaN/Inf/-0.0/denormals/FLT_MAX), every tail
 * size around the 4/8-lane boundaries, realistic Vorbis block sizes,
 * and forced CPU flags (mask 0 -> scalar, forced AVX2|SSE2 -> SIMD).
 * The module's own `#[cfg(test)]` pins the signed-zero trap and the
 * asm-formulation divergence pattern.
 */

// std::arch intrinsic glob (every kernel module in this crate).
#![allow(clippy::wildcard_imports)]
#![allow(clippy::needless_range_loop)] // lane-index assertions are the point
#![allow(clippy::verbose_bit_mask)] // `x & 3 == 0` reads clearer than trailing_zeros
#![allow(clippy::neg_cmp_op_on_partial_ord)] // `!(a > 0.0)` is the C else-branch (NaN-inclusive)

// ---------------------------------------------------------------------------
// scalar C reference
// ---------------------------------------------------------------------------

/// Scalar C reference (`vorbis_inverse_coupling_c` in
/// `libavcodec/vorbisdsp.c`).  The oracle for every SIMD path.
///
/// Requires `mag.len() >= blocksize` and `ang.len() >= blocksize`.
/// The loop body is the literal C statement order; Rust never
/// reassociates or contracts float operations, so this is bit-identical
/// to the C reference (including `-0.0` copies and NaN payloads).
#[inline]
pub fn vorbis_inverse_coupling_scalar(mag: &mut [f32], ang: &mut [f32], blocksize: usize) {
    debug_assert!(mag.len() >= blocksize, "mag too short");
    debug_assert!(ang.len() >= blocksize, "ang too short");
    for i in 0..blocksize {
        let angi = ang[i];
        let magi = mag[i];
        if magi > 0.0 {
            if angi > 0.0 {
                ang[i] = magi - angi;
            } else {
                ang[i] = magi;
                mag[i] = magi + angi;
            }
        } else {
            if angi > 0.0 {
                ang[i] = magi + angi;
            } else {
                ang[i] = magi;
                mag[i] = magi - angi;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// shared scalar tail (bit-identical to `vorbis_inverse_coupling_scalar`)
// ---------------------------------------------------------------------------

/// Scalar tail shared by the SIMD kernels: processes `mag[start..blocksize]`
/// / `ang[start..blocksize]` with the exact C statement order.
///
/// # Safety
///
/// `mag` and `ang` must be valid for `blocksize` `f32` reads/writes each
/// and be distinct buffers (aliasing is not supported — see the module
/// docs), and `start <= blocksize`.
#[inline]
unsafe fn coupling_tail(mag: *mut f32, ang: *mut f32, start: usize, blocksize: usize) {
    // SAFETY: caller contract — `mag`/`ang` valid for `blocksize` elements
    // and `start <= blocksize`, so every access below is in bounds.
    unsafe {
        let mut i = start;
        while i < blocksize {
            let angi = *ang.add(i);
            let magi = *mag.add(i);
            if magi > 0.0 {
                if angi > 0.0 {
                    *ang.add(i) = magi - angi;
                } else {
                    *ang.add(i) = magi;
                    *mag.add(i) = magi + angi;
                }
            } else {
                if angi > 0.0 {
                    *ang.add(i) = magi + angi;
                } else {
                    *ang.add(i) = magi;
                    *mag.add(i) = magi - angi;
                }
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// runtime dispatch
// ---------------------------------------------------------------------------

/// Runtime-dispatched Vorbis inverse coupling.
///
/// Mirrors `ff_vorbisdsp_init_x86`: AVX2 (extension) > SSE (upstream) >
/// scalar C.  All paths are bit-exact with
/// [`vorbis_inverse_coupling_scalar`].
///
/// Requires `mag.len() >= blocksize` and `ang.len() >= blocksize`.
#[inline]
pub fn vorbis_inverse_coupling(mag: &mut [f32], ang: &mut [f32], blocksize: usize) {
    debug_assert!(mag.len() >= blocksize, "mag too short");
    debug_assert!(ang.len() >= blocksize, "ang too short");
    #[cfg(target_arch = "x86_64")]
    {
        if blocksize >= 8
            && crate::dispatch::has_avx2()
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 verified by the runtime check. `mag`/`ang` hold
            // `blocksize` elements (debug asserts / caller contract).
            // Unaligned loads/stores only.
            unsafe {
                return vorbis_inverse_coupling_avx2(mag.as_mut_ptr(), ang.as_mut_ptr(), blocksize);
            }
        }
        if blocksize >= 4 && crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by the runtime check. Same slice
            // contract as the AVX2 path. Unaligned loads/stores only.
            unsafe {
                return vorbis_inverse_coupling_sse(mag.as_mut_ptr(), ang.as_mut_ptr(), blocksize);
            }
        }
    }
    vorbis_inverse_coupling_scalar(mag, ang, blocksize);
}

// ---------------------------------------------------------------------------
// SSE kernel (upstream `vorbis_inverse_coupling_sse`)
// ---------------------------------------------------------------------------

/// SSE kernel, 4 floats per iteration — the C-exact select formulation of
/// `libavcodec/x86/vorbisdsp.asm` (see the module docs for the asm
/// transcription and the signed-zero trap).  Scalar tail for
/// `blocksize % 4`.  Unaligned loads/stores only.
///
/// # Safety
///
/// The caller must guarantee SSE2 support (see [`crate::dispatch::has_sse2`]),
/// that `mag` and `ang` are valid for `blocksize` `f32` reads/writes each
/// and are **distinct** buffers (aliasing is not supported — see the
/// module docs), and that `blocksize` is arbitrary (the scalar tail
/// handles every remainder).  All accesses are unaligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn vorbis_inverse_coupling_sse(mag: *mut f32, ang: *mut f32, blocksize: usize) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 guaranteed by the caller. `mag`/`ang` are valid for
    // `blocksize` elements (caller contract). Unaligned loads/stores only,
    // so no alignment precondition applies.
    unsafe {
        let zero = _mm_setzero_ps();
        let mut i = 0usize;
        while i + 4 <= blocksize {
            let m = _mm_loadu_ps(mag.add(i));
            let a = _mm_loadu_ps(ang.add(i));
            // C: if (m > 0) { if (a > 0) { ang = m - a; } else { ang = m; mag = m + a; } }
            //    else      { if (a > 0) { ang = m + a; } else { ang = m; mag = m - a; } }
            // Both comparisons are ordered `>` (false for NaN and +-0.0),
            // exactly like the C `magi > 0.f` / `angi > 0.f`.
            let mgt0 = _mm_cmpgt_ps(m, zero);
            let agt0 = _mm_cmpgt_ps(a, zero);
            let sum = _mm_add_ps(m, a);
            let diff = _mm_sub_ps(m, a);
            // sel_ang = m > 0 ? m - a : m + a ; sel_mag = m > 0 ? m + a : m - a
            let sel_ang = _mm_or_ps(_mm_and_ps(mgt0, diff), _mm_andnot_ps(mgt0, sum));
            let sel_mag = _mm_or_ps(_mm_and_ps(mgt0, sum), _mm_andnot_ps(mgt0, diff));
            // ang = a > 0 ? sel_ang : m ; mag = a > 0 ? m : sel_mag
            let ang_new = _mm_or_ps(_mm_and_ps(agt0, sel_ang), _mm_andnot_ps(agt0, m));
            let mag_new = _mm_or_ps(_mm_and_ps(agt0, m), _mm_andnot_ps(agt0, sel_mag));
            _mm_storeu_ps(ang.add(i), ang_new);
            _mm_storeu_ps(mag.add(i), mag_new);
            i += 4;
        }
        coupling_tail(mag, ang, i, blocksize);
    }
}

// ---------------------------------------------------------------------------
// AVX2 kernel (extension — upstream ships SSE only)
// ---------------------------------------------------------------------------

/// AVX2 kernel, 8 floats per iteration — same C-exact select formulation
/// as [`vorbis_inverse_coupling_sse`], widened to 256-bit lanes.  Scalar
/// tail for `blocksize % 8`.  Unaligned loads/stores only.
///
/// # Safety
///
/// The caller must guarantee AVX2 support (see [`crate::dispatch::has_avx2`]),
/// that `mag` and `ang` are valid for `blocksize` `f32` reads/writes each
/// and are **distinct** buffers (aliasing is not supported — see the
/// module docs), and that `blocksize` is arbitrary (the scalar tail
/// handles every remainder).  All accesses are unaligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vorbis_inverse_coupling_avx2(mag: *mut f32, ang: *mut f32, blocksize: usize) {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 guaranteed by the caller. Same pointer contract as
    // `vorbis_inverse_coupling_sse`. Unaligned loads/stores only.
    unsafe {
        let zero = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= blocksize {
            let m = _mm256_loadu_ps(mag.add(i));
            let a = _mm256_loadu_ps(ang.add(i));
            let mgt0 = _mm256_cmp_ps(m, zero, _CMP_GT_OQ);
            let agt0 = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
            let sum = _mm256_add_ps(m, a);
            let diff = _mm256_sub_ps(m, a);
            let sel_ang = _mm256_or_ps(_mm256_and_ps(mgt0, diff), _mm256_andnot_ps(mgt0, sum));
            let sel_mag = _mm256_or_ps(_mm256_and_ps(mgt0, sum), _mm256_andnot_ps(mgt0, diff));
            let ang_new = _mm256_or_ps(_mm256_and_ps(agt0, sel_ang), _mm256_andnot_ps(agt0, m));
            let mag_new = _mm256_or_ps(_mm256_and_ps(agt0, m), _mm256_andnot_ps(agt0, sel_mag));
            _mm256_storeu_ps(ang.add(i), ang_new);
            _mm256_storeu_ps(mag.add(i), mag_new);
            i += 8;
        }
        coupling_tail(mag, ang, i, blocksize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compare two f32 buffers BIT-exactly (catches -0.0 vs +0.0); two
    /// NaNs compare EQUAL (NaN payloads are not portable — see the
    /// module-level NaN note).  Matches `opusdsp` / `oracle_simd_j2k`.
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

    fn xorshift32(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    fn fill_f32(buf: &mut [f32], seed: &mut u32) {
        for v in buf.iter_mut() {
            *v = f32::from_bits(xorshift32(seed));
        }
    }

    /// Literal scalar transcription of `libavcodec/x86/vorbisdsp.asm`
    /// (the `andps`/`andnps`/`xorps`/`addps`/`subps` sequence, per lane):
    ///
    /// ```text
    /// sign = (m > 0) ? 0x80000000 : 0
    /// t    = a ^ sign
    /// ang  = m + ((a > 0) ? t : 0)
    /// mag  = m - ((a > 0) ? 0 : t)
    /// ```
    ///
    /// Used only to document/verify the signed-zero divergence from the C
    /// reference (see the module docs).
    fn asm_formulation(mag: &mut [f32], ang: &mut [f32], blocksize: usize) {
        for i in 0..blocksize {
            let m = mag[i];
            let a = ang[i];
            let sign = if m > 0.0 {
                f32::from_bits(0x8000_0000)
            } else {
                0.0
            };
            let t = f32::from_bits(a.to_bits() ^ sign.to_bits());
            let agt0 = a > 0.0;
            ang[i] = m + if agt0 { t } else { 0.0 };
            mag[i] = m - if agt0 { 0.0 } else { t };
        }
    }

    #[test]
    fn scalar_known_answer() {
        // Hand-computed with the C expression order (independent
        // transcription of the C loop).
        let mut mag = [1.0f32, -2.0, 3.0, -4.0, 0.0, -0.0, 5.0, -6.0];
        let mut ang = [0.5f32, 0.25, -0.25, -0.5, 1.0, 1.0, -1.0, -1.0];
        let orig_mag = mag;
        let orig_ang = ang;
        vorbis_inverse_coupling_scalar(&mut mag, &mut ang, 8);
        let mut exp_mag = orig_mag;
        let mut exp_ang = orig_ang;
        for i in 0..8 {
            // The C reference reads BOTH lanes into locals before writing
            // either (`float angi = ang[i], magi = mag[i];`).
            let magi = exp_mag[i];
            let angi = exp_ang[i];
            let (m, a) = if magi > 0.0 {
                if angi > 0.0 {
                    (magi, magi - angi)
                } else {
                    (magi + angi, magi)
                }
            } else if angi > 0.0 {
                (magi, magi + angi)
            } else {
                (magi - angi, magi)
            };
            exp_mag[i] = m;
            exp_ang[i] = a;
        }
        assert_f32_bits_eq(&mag, &exp_mag, "scalar known answer mag");
        assert_f32_bits_eq(&ang, &exp_ang, "scalar known answer ang");
    }

    #[test]
    fn scalar_minus_zero_copy() {
        // The C reference COPIES ang = mag in the ang <= 0 branches:
        // with mag = -0.0 the result must stay -0.0 (bit pattern), not
        // become +0.0.  This is the case where the upstream asm diverges.
        for &a in &[0.0f32, -0.0, -1.0, f32::NAN, f32::NEG_INFINITY] {
            let mut mag = [-0.0f32; 4];
            let mut ang = [a; 4];
            vorbis_inverse_coupling_scalar(&mut mag, &mut ang, 4);
            for i in 0..4 {
                assert_eq!(
                    ang[i].to_bits(),
                    (-0.0f32).to_bits(),
                    "ang must be copied as -0.0 (a = {a:?})"
                );
            }
        }
        // ... and with mag = +0.0 the copy keeps +0.0.
        let mut mag = [0.0f32; 4];
        let mut ang = [-1.0f32; 4];
        vorbis_inverse_coupling_scalar(&mut mag, &mut ang, 4);
        for i in 0..4 {
            assert_eq!(ang[i].to_bits(), 0.0f32.to_bits());
            assert_eq!(mag[i].to_bits(), (0.0f32 - (-1.0f32)).to_bits());
        }
    }

    #[test]
    fn scalar_zero_len() {
        let mut mag = [1.0f32; 4];
        let mut ang = [2.0f32; 4];
        let (m0, a0) = (mag, ang);
        vorbis_inverse_coupling_scalar(&mut mag, &mut ang, 0);
        assert_eq!(mag, m0);
        assert_eq!(ang, a0);
    }

    #[test]
    fn dispatch_matches_scalar() {
        // Exercises whatever path the CPU supports (no flag mutation —
        // those tests live in the separate oracle binary).
        let mut seed = 0x51ed_270bu32;
        for n in 0..=64usize {
            let mut m1 = vec![0.0f32; n];
            let mut a1 = vec![0.0f32; n];
            fill_f32(&mut m1, &mut seed);
            fill_f32(&mut a1, &mut seed);
            let mut m2 = m1.clone();
            let mut a2 = a1.clone();
            vorbis_inverse_coupling_scalar(&mut m1, &mut a1, n);
            vorbis_inverse_coupling(&mut m2, &mut a2, n);
            assert_f32_bits_eq(&m1, &m2, &format!("dispatch mag n={n}"));
            assert_f32_bits_eq(&a1, &a2, &format!("dispatch ang n={n}"));
        }
    }

    #[test]
    fn asm_formulation_diverges_only_on_minus_zero() {
        // Documents the trap: the upstream asm (transcribed scalar) matches
        // the C reference EXCEPT when the original mag lane is -0.0 and
        // the original ang lane is not > 0 (C copies ang = -0.0, the asm
        // computes ang = m + 0 = +0.0).  The mag result never diverges.
        let mut seed = 0xa5a5_5a5au32;
        let mut divergences = 0usize;
        for _ in 0..512 {
            let n = 1 + (xorshift32(&mut seed) as usize % 33);
            let mut m0 = vec![0.0f32; n];
            let mut a0 = vec![0.0f32; n];
            fill_f32(&mut m0, &mut seed);
            fill_f32(&mut a0, &mut seed);
            // Sprinkle in -0.0 magnitudes / special angles.
            for i in 0..n {
                if xorshift32(&mut seed) & 3 == 0 {
                    m0[i] = -0.0;
                }
                if xorshift32(&mut seed) & 7 == 0 {
                    a0[i] = [0.0, -0.0, -1.0, f32::NAN][(xorshift32(&mut seed) & 3) as usize];
                }
            }
            let mut m1 = m0.clone();
            let mut a1 = a0.clone();
            let mut m2 = m0.clone();
            let mut a2 = a0.clone();
            vorbis_inverse_coupling_scalar(&mut m1, &mut a1, n);
            asm_formulation(&mut m2, &mut a2, n);
            for i in 0..n {
                let mag_eq = m1[i].is_nan() && m2[i].is_nan()
                    || m1[i].to_bits() == m2[i].to_bits();
                let ang_eq = a1[i].is_nan() && a2[i].is_nan()
                    || a1[i].to_bits() == a2[i].to_bits();
                let diverges = !mag_eq || !ang_eq;
                let expected = m0[i].to_bits() == 0x8000_0000 && !(a0[i] > 0.0);
                assert_eq!(
                    diverges, expected,
                    "n={n} i={i} m={:?} a={:?}: c=({:?},{:?}) asm=({:?},{:?})",
                    m0[i], a0[i], m1[i], a1[i], m2[i], a2[i]
                );
                if diverges {
                    divergences += 1;
                    assert!(!ang_eq && mag_eq, "only ang may diverge");
                }
            }
        }
        assert!(
            divergences > 0,
            "the signed-zero divergence must actually be exercised"
        );
    }
}
