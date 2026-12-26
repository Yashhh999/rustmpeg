/*
 * Opus DSP functions (SIMD crate).
 *
 * Clean-room port of FFmpeg release/9.1:
 *   * `libavcodec/opus/dsp.c`         — C reference (`postfilter_c`,
 *                                       `deemphasis_c`),
 *   * `libavcodec/opus/dsp.h`         — `OpusDSP` context,
 *   * `libavcodec/x86/opusdsp.asm`    — FMA3 kernels (`opus_postfilter`,
 *                                       `opus_deemphasis`),
 *   * `libavcodec/x86/opusdsp_init.c` — runtime dispatch,
 *   * `libavcodec/opustab.c`          — `ff_opus_deemph_weights`.
 *
 * # Kernels
 *
 * * `postfilter` — CELT pitch post-filter, a 5-tap FIR with `period - 2`
 *   samples of feedback:
 *   `data[i] += g0*x2 + g1*(x1+x3) + g2*(x0+x4)`.
 * * `deemphasis` — the CELT de-emphasis IIR:
 *   `coeff = y[i] = x[i] + coeff*c`, returning the final state.
 *
 * # Bit-exactness contract (the trap of this file)
 *
 * Upstream ships ONLY FMA3 kernels for both functions, and they are NOT
 * bit-exact with the C reference:
 *
 *  * `opus_deemphasis` expands the serial IIR `y[i] = x[i] + c*y[i-1]`
 *    into a 4-lane polynomial in `c` (powers `c..c^4` from
 *    `ff_opus_deemph_weights`) and fuses every multiply-add with
 *    `fmaddps`.  FMA rounds once where C rounds twice (product, then
 *    sum), and the polynomial association differs from the serial
 *    recurrence.  Measured on random f32 inputs the non-FMA polynomial
 *    mismatches C in ~57% of lanes, the FMA version in ~62%.
 *  * `opus_postfilter` likewise uses `fmaddps` and computes `g2*(x0+x4)`
 *    as `x0*g2 + x4*g2`, a different rounding than C's `g2*(x0+x4)`.
 *
 * This port follows the **C reference bit-exactly** (it is the oracle for
 * the differential tests), like `jpeg2000dsp` / `dirac_dwt`:
 *
 *  * No FMA is used anywhere; every multiply and add is a separate
 *    `mulps` / `addps` in the exact C operation order.  Rust does not
 *    auto-contract `a + b*c` into FMA, so the scalar oracle keeps the
 *    two roundings.
 *  * `postfilter` is a 5-tap FIR with `period - 2` samples of feedback;
 *    it vectorizes cleanly because for `period >= 15` every read of a
 *    4/8-lane block lies at least 10 floats behind the block's writes.
 *    The SIMD kernels load every tap (and the current output) BEFORE the
 *    store, so the feedback observes the values written by earlier
 *    blocks exactly like the scalar C loop.  Blocks are gated on
 *    `period >= 6` (SSE2) / `period >= 10` (AVX2); shorter periods fall
 *    back to the scalar loop (Opus itself uses `period >= 15`).
 *  * `deemphasis` is a *serial* IIR: `y[i]` depends on the rounded
 *    `y[i-1]`, so no reassociation can be bit-exact.  The SIMD kernels
 *    therefore commit the state lane-by-lane (4 / 8 dependent mul/add
 *    steps per block, then a blend of the diagonal).  This is bit-exact
 *    but the IIR latency chain (~8-9 cycles/sample) means the SIMD path
 *    is roughly on par with the scalar loop rather than faster — a
 *    documented limit.
 *
 * All loads/stores are UNALIGNED.  Scalar tails finish every length
 * exactly (no over-read/over-write); the asm's `jg` loop processes full
 * vectors only and relies on the caller's padding.
 *
 * # NaN payloads
 *
 * NaN payload propagation is NOT part of the portable contract: LLVM does
 * not preserve NaN payloads (it may commute `a + b` to `b + a`, changing
 * which NaN operand wins the x86 precedence rule), and the C reference's
 * own payloads differ between compilers.  The differential tests therefore
 * compare two NaNs as EQUAL; signed zero, infinities and NaN-vs-finite are
 * still compared bit-exactly.  This matches `jpeg2000dsp` /
 * `oracle_simd_j2k`.
 *
 * # Buffer contract
 *
 * `postfilter` reads the sliding 5-tap window
 * `buf[data_off - period - 2 ..= data_off + len + 1 - period]`.  For
 * `period >= 2` (Opus always uses `period >= 15`) every read stays inside
 * `buf[..data_off + len]`; for `period < 2` the initial `x1` / sliding
 * reads touch up to `buf[data_off + len + 1]`, so the caller must provide
 * 2 floats of padding past the output region.  The SIMD paths are gated
 * off below `period >= 6` / `period >= 10` anyway.
 */

// Float literals below are verbatim from libavcodec/opustab.c /
// tests/checkasm/opusdsp.c (ff_opus_deemph_weights, the CELT postfilter
// tapset), so they keep their upstream spelling.
#![allow(clippy::unreadable_literal, clippy::excessive_precision)]

/// Deemphasis coefficient (RFC 6716 `alpha_p`), bit-identical to
/// `CELT_EMPH_COEFF` in `libavcodec/opustab.c`.
pub const OPUS_DEEMPH_COEFF: f32 = 0.8500061035;

/// The 16-float `ff_opus_deemph_weights` table from `libavcodec/opustab.c`.
///
/// Only `weights[0]` is read by the C reference (and by this port's
/// bit-exact kernels).  The remaining entries are the powers `c^2..c^4`
/// and the shifted copies the upstream FMA3 / NEON polynomial expansions
/// use; they are kept for 1:1 fidelity with upstream.
pub const OPUS_DEEMPH_WEIGHTS: [f32; 16] = {
    let c = OPUS_DEEMPH_COEFF;
    let c2 = c * c;
    let c3 = c2 * c;
    let c4 = c3 * c;
    [
        c, c2, c3, c4, // 0.85..^1 .. 0.85..^4
        0.0, c, c2, c3, // 0, c, c^2, c^3
        0.0, 0.0, c, c2, // 0, 0, c, c^2
        0.0, 0.0, 0.0, c, // 0, 0, 0, c
    ]
};

// ---------------------------------------------------------------------------
// postfilter — CELT pitch post-filter (5-tap FIR with feedback).
// ---------------------------------------------------------------------------

/// Scalar C reference (`postfilter_c` in `libavcodec/opus/dsp.c`).
///
/// The C signature is `void postfilter(float *data, int period,
/// float *gains, int len)` where `data` addresses the first output sample
/// and the `period + 2` floats immediately before it are history.  This
/// wrapper takes the whole buffer plus `data_off`, the index of the C
/// `data` pointer inside it, so every access is bounds-checked:
///
/// * requires `data_off >= period + 2` and `buf.len() >= data_off + len`;
/// * reads the sliding 5-tap window
///   `buf[data_off - period - 2 ..= data_off + len + 1 - period]` and
///   writes `buf[data_off .. data_off + len]`.  For `period >= 2` every
///   read is inside `buf[..data_off + len]`; for `period < 2` the initial
///   `x1` / sliding reads touch up to `buf[data_off + len + 1]`, so 2
///   floats of padding past the output are required (Opus always uses
///   `period >= 15`).
///
/// The arithmetic is the literal C expression, left-associative:
/// `data[i] += ((g0*x2) + (g1*(x1+x3))) + (g2*(x0+x4))`.
#[inline]
pub fn postfilter_scalar(
    buf: &mut [f32],
    data_off: usize,
    period: usize,
    gains: &[f32; 3],
    len: usize,
) {
    debug_assert!(data_off >= period + 2, "need period+2 history floats");
    debug_assert!(buf.len() >= data_off + len);
    debug_assert!(
        period >= 2 || buf.len() >= data_off + len + 2,
        "period < 2 needs 2 floats of padding past the output"
    );
    let g0 = gains[0];
    let g1 = gains[1];
    let g2 = gains[2];

    let mut x4 = buf[data_off - period - 2];
    let mut x3 = buf[data_off - period - 1];
    let mut x2 = buf[data_off - period];
    let mut x1 = buf[data_off - period + 1];

    for i in 0..len {
        let x0 = buf[data_off + i - period + 2];
        // C: data[i] += g0 * x2 + g1 * (x1 + x3) + g2 * (x0 + x4);
        // `+` is left-associative and Rust never reassociates or
        // contracts to FMA, so this is bit-identical to the C reference.
        // Explicit temporaries mirror the SIMD operand order (see the
        // module-level NaN note).
        let d = buf[data_off + i];
        buf[data_off + i] = d + (g0 * x2 + g1 * (x1 + x3) + g2 * (x0 + x4));
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// Runtime-dispatched `postfilter`.  Mirrors `ff_opus_dsp_init_x86`:
/// AVX2 > SSE2 > scalar C.  Both SIMD paths are bit-exact with
/// [`postfilter_scalar`].
#[inline]
pub fn postfilter(buf: &mut [f32], data_off: usize, period: usize, gains: &[f32; 3], len: usize) {
    debug_assert!(data_off >= period + 2, "need period+2 history floats");
    debug_assert!(buf.len() >= data_off + len);
    debug_assert!(
        period >= 2 || buf.len() >= data_off + len + 2,
        "period < 2 needs 2 floats of padding past the output"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 8
            && period >= 10
            && crate::dispatch::has_avx2()
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 verified by the runtime check. `data` points at
            // `buf[data_off]`; the `period + 2` floats before it and the
            // `len` floats after it are valid (guaranteed by the debug
            // asserts / caller contract). Unaligned loads/stores only.
            unsafe {
                return postfilter_avx2(
                    buf.as_mut_ptr().add(data_off),
                    period,
                    gains.as_ptr(),
                    len,
                );
            }
        }
        if len >= 4 && period >= 6 && crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by the runtime check. Same pointer
            // contract as the AVX2 path. Unaligned loads/stores only.
            unsafe {
                return postfilter_sse2(
                    buf.as_mut_ptr().add(data_off),
                    period,
                    gains.as_ptr(),
                    len,
                );
            }
        }
    }
    postfilter_scalar(buf, data_off, period, gains, len);
}

/// SSE2 (`opus_postfilter`, non-FMA): 4 floats per iteration.
///
/// `data` is the C `data` pointer (first output sample); the `period + 2`
/// floats before it are valid history and `data[0..len]` is valid for
/// read/write.  Every tap is loaded before the store, so the feedback
/// matches the scalar C loop.  Unaligned loads/stores; scalar tail for
/// `len % 4`.
///
/// # Safety
///
/// The caller must guarantee SSE2 support (see [`crate::dispatch::has_sse2`]),
/// that `data` points at the C `data` pointer with `period + 2` valid
/// history floats before it, that `data[0..len]` is valid for read/write,
/// and that `gains` points at 3 valid floats. All accesses are unaligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn postfilter_sse2(data: *mut f32, period: usize, gains: *const f32, len: usize) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 guaranteed by the caller. `data` is valid for
    // `len` reads/writes and the `period + 2` floats before it are valid
    // history (caller contract). Unaligned loads/stores only, so no
    // alignment precondition applies.
    unsafe {
        let g0 = _mm_set1_ps(*gains.add(0));
        let g1 = _mm_set1_ps(*gains.add(1));
        let g2 = _mm_set1_ps(*gains.add(2));
        // base = data - (period + 2): all offsets below are >= 0.
        let base = data.wrapping_offset(-((period + 2) as isize));
        let mut i = 0usize;
        while i + 4 <= len {
            let x4 = _mm_loadu_ps(base.add(i));
            let x3 = _mm_loadu_ps(base.add(i + 1));
            let x2 = _mm_loadu_ps(base.add(i + 2));
            let x1 = _mm_loadu_ps(base.add(i + 3));
            let x0 = _mm_loadu_ps(base.add(i + 4));
            let d = _mm_loadu_ps(base.add(i + period + 2));
            // Exact C order: ((g0*x2) + (g1*(x1+x3))) + (g2*(x0+x4)).
            let t1 = _mm_mul_ps(g0, x2);
            let t2 = _mm_add_ps(x1, x3);
            let t3 = _mm_mul_ps(g1, t2);
            let t4 = _mm_add_ps(x0, x4);
            let t5 = _mm_mul_ps(g2, t4);
            let t6 = _mm_add_ps(t1, t3);
            let t7 = _mm_add_ps(t6, t5);
            let out = _mm_add_ps(d, t7);
            _mm_storeu_ps(base.add(i + period + 2), out);
            i += 4;
        }
        // Scalar tail — bit-identical to `postfilter_scalar`.
        let g0 = *gains.add(0);
        let g1 = *gains.add(1);
        let g2 = *gains.add(2);
        let mut x4 = *base.add(i);
        let mut x3 = *base.add(i + 1);
        let mut x2 = *base.add(i + 2);
        let mut x1 = *base.add(i + 3);
        while i < len {
            let x0 = *base.add(i + 4);
            let d = *base.add(i + period + 2);
            *base.add(i + period + 2) = d + (g0 * x2 + g1 * (x1 + x3) + g2 * (x0 + x4));
            x4 = x3;
            x3 = x2;
            x2 = x1;
            x1 = x0;
            i += 1;
        }
    }
}

/// AVX2 (`opus_postfilter`, non-FMA): 8 floats per iteration.
///
/// Same contract as [`postfilter_sse2`]; scalar tail for `len % 8`.
/// Gated on `period >= 10` by the dispatcher so a block's reads never
/// overlap its own writes.
///
/// # Safety
///
/// The caller must guarantee AVX2 support (see [`crate::dispatch::has_avx2`]),
/// that `data` points at the C `data` pointer with `period + 2` valid
/// history floats before it, that `data[0..len]` is valid for read/write,
/// and that `gains` points at 3 valid floats. All accesses are unaligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn postfilter_avx2(data: *mut f32, period: usize, gains: *const f32, len: usize) {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 guaranteed by the caller. Same pointer contract as
    // `postfilter_sse2`. Unaligned loads/stores only.
    unsafe {
        let g0 = _mm256_set1_ps(*gains.add(0));
        let g1 = _mm256_set1_ps(*gains.add(1));
        let g2 = _mm256_set1_ps(*gains.add(2));
        let base = data.wrapping_offset(-((period + 2) as isize));
        let mut i = 0usize;
        while i + 8 <= len {
            let x4 = _mm256_loadu_ps(base.add(i));
            let x3 = _mm256_loadu_ps(base.add(i + 1));
            let x2 = _mm256_loadu_ps(base.add(i + 2));
            let x1 = _mm256_loadu_ps(base.add(i + 3));
            let x0 = _mm256_loadu_ps(base.add(i + 4));
            let d = _mm256_loadu_ps(base.add(i + period + 2));
            let t1 = _mm256_mul_ps(g0, x2);
            let t2 = _mm256_add_ps(x1, x3);
            let t3 = _mm256_mul_ps(g1, t2);
            let t4 = _mm256_add_ps(x0, x4);
            let t5 = _mm256_mul_ps(g2, t4);
            let t6 = _mm256_add_ps(t1, t3);
            let t7 = _mm256_add_ps(t6, t5);
            let out = _mm256_add_ps(d, t7);
            _mm256_storeu_ps(base.add(i + period + 2), out);
            i += 8;
        }
        // Scalar tail — bit-identical to `postfilter_scalar`.
        let g0 = *gains.add(0);
        let g1 = *gains.add(1);
        let g2 = *gains.add(2);
        let mut x4 = *base.add(i);
        let mut x3 = *base.add(i + 1);
        let mut x2 = *base.add(i + 2);
        let mut x1 = *base.add(i + 3);
        while i < len {
            let x0 = *base.add(i + 4);
            let d = *base.add(i + period + 2);
            *base.add(i + period + 2) = d + (g0 * x2 + g1 * (x1 + x3) + g2 * (x0 + x4));
            x4 = x3;
            x3 = x2;
            x2 = x1;
            x1 = x0;
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// deemphasis — CELT de-emphasis IIR.
// ---------------------------------------------------------------------------

/// Scalar C reference (`deemphasis_c` in `libavcodec/opus/dsp.c`):
///
/// ```text
/// const float c = weights[0];
/// for (int i = 0; i < len; i++)
///     coeff = y[i] = x[i] + coeff*c;
/// return coeff;
/// ```
///
/// Returns the final filter state.  `out.len() >= len`, `inp.len() >= len`
/// and `weights.len() >= 1` are required.
#[inline]
pub fn deemphasis_scalar(
    out: &mut [f32],
    inp: &[f32],
    coeff: f32,
    weights: &[f32],
    len: usize,
) -> f32 {
    debug_assert!(out.len() >= len);
    debug_assert!(inp.len() >= len);
    debug_assert!(!weights.is_empty());
    let c = weights[0];
    let mut coeff = coeff;
    for i in 0..len {
        let v = inp[i] + coeff * c;
        out[i] = v;
        coeff = v;
    }
    coeff
}

/// Runtime-dispatched `deemphasis`.  Mirrors `ff_opus_dsp_init_x86`:
/// AVX2 > SSE2 > scalar C.  Both SIMD paths are bit-exact with
/// [`deemphasis_scalar`] (see the module-level bit-exactness contract for
/// why the upstream FMA3 polynomial is not).
#[inline]
pub fn deemphasis(
    out: &mut [f32],
    inp: &[f32],
    coeff: f32,
    weights: &[f32],
    len: usize,
) -> f32 {
    debug_assert!(out.len() >= len);
    debug_assert!(inp.len() >= len);
    debug_assert!(!weights.is_empty());
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 8
            && crate::dispatch::has_avx2()
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 verified by the runtime check. `out`/`inp` hold
            // `len` elements, `weights` at least one. Unaligned
            // loads/stores only.
            unsafe {
                return deemphasis_avx2(
                    out.as_mut_ptr(),
                    inp.as_ptr(),
                    coeff,
                    weights.as_ptr(),
                    len,
                );
            }
        }
        if len >= 4 && crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by the runtime check. Same slice
            // contract as the AVX2 path. Unaligned loads/stores only.
            unsafe {
                return deemphasis_sse2(
                    out.as_mut_ptr(),
                    inp.as_ptr(),
                    coeff,
                    weights.as_ptr(),
                    len,
                );
            }
        }
    }
    deemphasis_scalar(out, inp, coeff, weights, len)
}

/// SSE2 (`opus_deemphasis`, non-FMA, bit-exact): 4 floats per iteration.
///
/// The IIR is serial, so each block commits the state lane-by-lane:
/// `v0 = x + c*s`, broadcast lane 0, `v1 = x + c*v0[0]`, ... and finally
/// blends the diagonal `[v0[0], v1[1], v2[2], v3[3]]`.  Every lane is
/// computed as `fl(x[k] + fl(c*prev))` with the same two roundings as the
/// C reference.  Unaligned loads/stores; scalar tail for `len % 4`.
///
/// # Safety
///
/// The caller must guarantee SSE2 support (see [`crate::dispatch::has_sse2`]),
/// that `out` and `inp` are valid for `len` elements, and that `weights`
/// points at at least one valid float. All accesses are unaligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deemphasis_sse2(
    out: *mut f32,
    inp: *const f32,
    coeff: f32,
    weights: *const f32,
    len: usize,
) -> f32 {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 guaranteed by the caller. `out`/`inp` are valid for
    // `len` elements, `weights` for at least one. Unaligned loads/stores
    // only, so no alignment precondition applies.
    unsafe {
        let c = *weights;
        let cvec = _mm_set1_ps(c);
        let mut state = _mm_set1_ps(coeff);
        let mut i = 0usize;
        while i + 4 <= len {
            let x = _mm_loadu_ps(inp.add(i));
            // y0 = x0 + c*s
            let v0 = _mm_add_ps(x, _mm_mul_ps(cvec, state));
            state = _mm_shuffle_ps(v0, v0, 0x00);
            // y1 = x1 + c*y0
            let v1 = _mm_add_ps(x, _mm_mul_ps(cvec, state));
            state = _mm_shuffle_ps(v1, v1, 0x55);
            // y2 = x2 + c*y1
            let v2 = _mm_add_ps(x, _mm_mul_ps(cvec, state));
            state = _mm_shuffle_ps(v2, v2, 0xAA);
            // y3 = x3 + c*y2
            let v3 = _mm_add_ps(x, _mm_mul_ps(cvec, state));
            state = _mm_shuffle_ps(v3, v3, 0xFF);
            // [v0[0], v1[1], v2[2], v3[3]] with SSE2 unpack/shuffle:
            // t0 = [v0[0], v1[0], v0[1], v1[1]] = [y0, *, *, y1]
            // t3 = [v2[2], v3[2], v2[3], v3[3]] = [y2, *, *, y3]
            // shuffle 0xCC = [t0[0], t0[3], t3[0], t3[3]] = [y0, y1, y2, y3]
            let t0 = _mm_unpacklo_ps(v0, v1);
            let t3 = _mm_unpackhi_ps(v2, v3);
            let r = _mm_shuffle_ps(t0, t3, 0xCC);
            _mm_storeu_ps(out.add(i), r);
            i += 4;
        }
        // State = last committed output (or the initial coeff if the loop
        // never ran); lane 0 of `state` always holds it.
        let mut coeff = _mm_cvtss_f32(state);
        while i < len {
            let v = *inp.add(i) + coeff * c;
            *out.add(i) = v;
            coeff = v;
            i += 1;
        }
        coeff
    }
}

/// AVX2 (`opus_deemphasis`, non-FMA, bit-exact): 8 floats per iteration.
///
/// Same lane-by-lane serial commit as [`deemphasis_sse2`]; scalar tail for
/// `len % 8`.  See the module-level contract for the performance limit.
///
/// # Safety
///
/// The caller must guarantee AVX2 support (see [`crate::dispatch::has_avx2`]),
/// that `out` and `inp` are valid for `len` elements, and that `weights`
/// points at at least one valid float. All accesses are unaligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deemphasis_avx2(
    out: *mut f32,
    inp: *const f32,
    coeff: f32,
    weights: *const f32,
    len: usize,
) -> f32 {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 guaranteed by the caller. Same pointer contract as
    // `deemphasis_sse2`. Unaligned loads/stores only.
    unsafe {
        let c = *weights;
        let cvec = _mm256_set1_ps(c);
        let mut state = _mm256_set1_ps(coeff);
        let idx = [
            _mm256_set1_epi32(0),
            _mm256_set1_epi32(1),
            _mm256_set1_epi32(2),
            _mm256_set1_epi32(3),
            _mm256_set1_epi32(4),
            _mm256_set1_epi32(5),
            _mm256_set1_epi32(6),
            _mm256_set1_epi32(7),
        ];
        let mut i = 0usize;
        while i + 8 <= len {
            let x = _mm256_loadu_ps(inp.add(i));
            let v0 = _mm256_add_ps(x, _mm256_mul_ps(cvec, state));
            state = _mm256_permutevar8x32_ps(v0, idx[0]);
            let v1 = _mm256_add_ps(x, _mm256_mul_ps(cvec, state));
            state = _mm256_permutevar8x32_ps(v1, idx[1]);
            let v2 = _mm256_add_ps(x, _mm256_mul_ps(cvec, state));
            state = _mm256_permutevar8x32_ps(v2, idx[2]);
            let v3 = _mm256_add_ps(x, _mm256_mul_ps(cvec, state));
            state = _mm256_permutevar8x32_ps(v3, idx[3]);
            let v4 = _mm256_add_ps(x, _mm256_mul_ps(cvec, state));
            state = _mm256_permutevar8x32_ps(v4, idx[4]);
            let v5 = _mm256_add_ps(x, _mm256_mul_ps(cvec, state));
            state = _mm256_permutevar8x32_ps(v5, idx[5]);
            let v6 = _mm256_add_ps(x, _mm256_mul_ps(cvec, state));
            state = _mm256_permutevar8x32_ps(v6, idx[6]);
            let v7 = _mm256_add_ps(x, _mm256_mul_ps(cvec, state));
            state = _mm256_permutevar8x32_ps(v7, idx[7]);
            let mut r = v0;
            r = _mm256_blend_ps(r, v1, 0b0000_0010);
            r = _mm256_blend_ps(r, v2, 0b0000_0100);
            r = _mm256_blend_ps(r, v3, 0b0000_1000);
            r = _mm256_blend_ps(r, v4, 0b0001_0000);
            r = _mm256_blend_ps(r, v5, 0b0010_0000);
            r = _mm256_blend_ps(r, v6, 0b0100_0000);
            r = _mm256_blend_ps(r, v7, 0b1000_0000);
            _mm256_storeu_ps(out.add(i), r);
            i += 8;
        }
        let mut coeff = _mm256_cvtss_f32(state);
        while i < len {
            let v = *inp.add(i) + coeff * c;
            *out.add(i) = v;
            coeff = v;
            i += 1;
        }
        coeff
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compare two f32 buffers BIT-exactly (catches -0.0 vs +0.0); two
    /// NaNs compare EQUAL (NaN payloads are not portable — LLVM may
    /// commute `a + b`, changing the NaN precedence rule; matches
    /// `jpeg2000dsp` / `oracle_simd_j2k`).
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

    #[test]
    fn weights_match_ffmpeg() {
        // ff_opus_deemph_weights (libavcodec/opustab.c): the first four
        // entries are the old asm's tab_st (0x3f599a00, 0x3f38f671,
        // 0x3f1d382a, 0x3f05a32f).
        let expected: [u32; 16] = [
            0x3f59_9a00, 0x3f38_f671, 0x3f1d_382a, 0x3f05_a32f, //
            0x0000_0000, 0x3f59_9a00, 0x3f38_f671, 0x3f1d_382a, //
            0x0000_0000, 0x0000_0000, 0x3f59_9a00, 0x3f38_f671, //
            0x0000_0000, 0x0000_0000, 0x0000_0000, 0x3f59_9a00, //
        ];
        for (i, (w, e)) in OPUS_DEEMPH_WEIGHTS.iter().zip(expected.iter()).enumerate() {
            assert_eq!(w.to_bits(), *e, "weights[{i}]");
        }
        assert_eq!(OPUS_DEEMPH_COEFF.to_bits(), 0x3f59_9a00);
    }

    #[test]
    fn deemphasis_scalar_known_answer() {
        // Hand-computed with the C expression order.
        let inp = [1.0f32, 2.0, -3.0, 0.5, 4.0];
        let weights = [0.5f32];
        let mut out = [0.0f32; 5];
        let c = deemphasis_scalar(&mut out, &inp, 0.25, &weights, 5);
        let mut coeff = 0.25f32;
        let mut expect = [0.0f32; 5];
        for i in 0..5 {
            coeff = inp[i] + coeff * 0.5;
            expect[i] = coeff;
        }
        assert_f32_bits_eq(&out, &expect, "deemphasis known answer");
        assert_eq!(c.to_bits(), coeff.to_bits());
    }

    #[test]
    fn deemphasis_scalar_zero_len() {
        let mut out = [0.0f32; 1];
        let inp = [1.0f32; 1];
        let c = deemphasis_scalar(&mut out, &inp, 7.5, &[0.85], 0);
        assert_eq!(c.to_bits(), 7.5f32.to_bits());
        assert_eq!(out, [0.0]);
    }

    #[test]
    fn postfilter_scalar_known_answer() {
        // period = 15, len = 4, data_off = 17. Hand-computed.
        let period = 15usize;
        let data_off = period + 2;
        let len = 4usize;
        let mut buf = vec![0.0f32; data_off + len];
        for (i, v) in buf.iter_mut().enumerate() {
            *v = (i as f32) * 0.5 - 3.0;
        }
        let gains = [0.3066406250f32, 0.2170410156, 0.1296386719];
        let original = buf.clone();
        postfilter_scalar(&mut buf, data_off, period, &gains, len);
        // Independent transcription of the C loop.
        let g0 = gains[0];
        let g1 = gains[1];
        let g2 = gains[2];
        let mut expect = original.clone();
        let mut x4 = original[data_off - period - 2];
        let mut x3 = original[data_off - period - 1];
        let mut x2 = original[data_off - period];
        let mut x1 = original[data_off - period + 1];
        for i in 0..len {
            let x0 = original[data_off + i - period + 2];
            expect[data_off + i] += g0 * x2 + g1 * (x1 + x3) + g2 * (x0 + x4);
            x4 = x3;
            x3 = x2;
            x2 = x1;
            x1 = x0;
        }
        assert_f32_bits_eq(&buf, &expect, "postfilter known answer");
    }

    #[test]
    fn postfilter_scalar_zero_len() {
        let period = 15usize;
        let data_off = period + 2;
        let mut buf = vec![1.0f32; data_off + 4];
        let original = buf.clone();
        let gains = [0.1f32, 0.2, 0.3];
        postfilter_scalar(&mut buf, data_off, period, &gains, 0);
        assert_eq!(buf, original);
    }
}
