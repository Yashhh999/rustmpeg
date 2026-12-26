/*
 * DCA synthesis filter (`synth_filter`).
 *
 * Ported from:
 *   * libavcodec/synth_filter.c          — C reference (all four variants)
 *   * libavcodec/x86/synth_filter.asm    — SSE2 / AVX / FMA3 inner kernel
 *   * libavcodec/x86/synth_filter_init.c — x86 dispatch (fma3 > avx > sse2)
 *   * libavcodec/dcamath.h               — norm20 / norm21 / clip23 helpers
 *
 * The 32-band float kernel is the only one upstream vectorizes; the
 * 64-band float and both fixed-point variants stay scalar (as upstream).
 *
 * # Bit-exactness contract
 *
 * Every SIMD path is bit-identical to [`synth_filter_inner_scalar`] (a
 * literal port of the C loops) for every input value; the only freedom
 * is NaN payload/sign propagation, which IEEE-754 leaves unspecified
 * (even two compilations of the C reference disagree). Three deliberate
 * deviations from the asm achieve this:
 *
 * 1. **Accumulation order.** The asm walks `j` *downwards* (`OFFQ -> 0`);
 *    the C reference walks it *upwards* (`0 .. 512-off`, then the wrapped
 *    tail). IEEE-754 addition is not associative, so we iterate `j`
 *    upwards like C. The set of products per lane and the vector layout
 *    (4/8 `i` lanes per register, reversed loads for the `15-i` / `31-i`
 *    terms, exactly the asm's `SHUF`) are unchanged.
 * 2. **No FMA.** Upstream's `fma3` variant uses `fmaddps` / `fnmaddps`
 *    (single-rounding multiply-add), which is *not* bit-equal to the C
 *    `a += w * x` (two roundings). We therefore ship no FMA kernel and
 *    dispatch never selects one: `avx2 > avx > sse2 > scalar`, all with
 *    separate `mul` + `add` / `sub`.
 * 3. **`a -= w * x` spelling.** The C expression `a += w * (-synth_buf)`
 *    is implemented as `a -= w * synth_buf` everywhere (scalar included).
 *    IEEE-754 negation distributes exactly through multiplication and
 *    addition (`w*(-x) = -(w*x)` and `a+(-b) = a-b`), so the spellings
 *    are bit-identical for every input except the sign bit of a NaN
 *    result when the *window* value is NaN (unspecified anyway); this
 *    also matches the asm's `mulps` + `subps` structure.
 *
 * The asm's `SHUF` (reverse a 4/8-float block) becomes
 * `shuffle_ps(0x1B)` (SSE2), `permute2f128(1) + shuffle_ps(0x1B)` (AVX,
 * exactly the asm sequence) or `permutevar8x32_ps` (AVX2 — our addition;
 * upstream has no AVX2 variant, the kernel is pure FP and AVX1 suffices,
 * `vpermps` is a one-uop full reverse).
 *
 * # API adaptation
 *
 * Upstream passes `synth_buf_ptr + *synth_buf_offset` (a raw pointer
 * into the middle of the 512-float history) plus the offset value. We
 * pass the whole buffer plus the offset and add it internally, so the
 * kernels stay slice-safe. The `imdct_fn` / `imdct_half` callbacks drop
 * the opaque `AVTXContext*` and the byte stride (always `sizeof(float)`
 * at this call site); they write exactly 32 (or 64) samples.
 *
 * Preconditions (maintained by the wrappers, as in C):
 * `*synth_buf_offset` is a multiple of 32 in `[0, 512)` (resp. a
 * multiple of 64 in `[0, 1024)`), so every computed index stays inside
 * the buffer. The scalar entry points `debug_assert` this.
 */

// Clippy: this is a 1:1 C translation. The index math mirrors C's
// `int` / `ptrdiff_t` arithmetic (i32/usize casts are the point, not an
// accident), the accumulators keep the C variable names (a/b/c/d/i/j)
// so the port stays diff-able against synth_filter.c, and the intrinsic
// blocks use the crate-wide `use core::arch::x86_64::*;` pattern.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::wildcard_imports,
    clippy::unreadable_literal
)]

/// Length of the circular history buffer for the 32-band (512-tap) filters.
pub const SYNTH_BUF_SIZE: usize = 512;
/// Length of the circular history buffer for the 64-band (1024-tap) filters.
pub const SYNTH_BUF64_SIZE: usize = 1024;
/// Number of output bands for the 32-band (512-tap) filters.
pub const SYNTH_BANDS: usize = 32;
/// Number of output bands for the 64-band (1024-tap) filters.
pub const SYNTH_BANDS64: usize = 64;

/// `av_tx_fn imdct_fn` for the 32-band float filter: writes 32 samples to
/// `dst` (the `synth_buf_ptr + offset` window). The opaque `AVTXContext*`
/// and the byte stride (always `sizeof(float)` here) are dropped.
pub type SynthFilterImdctFn = fn(dst: &mut [f32], src: &[f32; 32]);
/// `av_tx_fn imdct_fn` for the 64-band float filter: writes 64 samples.
pub type SynthFilterImdctFn64 = fn(dst: &mut [f32], src: &[f32; 64]);
/// `DCADCTContext::imdct_half[0]` for the 32-band fixed filter.
pub type SynthFilterImdctFixedFn = fn(dst: &mut [i32], src: &[i32; 32]);
/// `DCADCTContext::imdct_half[1]` for the 64-band fixed filter.
pub type SynthFilterImdctFixedFn64 = fn(dst: &mut [i32], src: &[i32; 64]);

/// dcamath.h `norm__(a, 21)`: `(a + (1 << 20)) >> 21`, arithmetic shift.
/// The add wraps like GCC's int64 two's-complement wrap (C overflow is UB;
/// wrapping is the practical model and keeps debug builds panic-free).
#[inline]
fn norm21(a: i64) -> i32 {
    ((a.wrapping_add(1i64 << 20)) >> 21) as i32
}

/// dcamath.h `norm__(a, 20)`: `(a + (1 << 19)) >> 20`, arithmetic shift.
#[inline]
fn norm20(a: i64) -> i32 {
    ((a.wrapping_add(1i64 << 19)) >> 20) as i32
}

/// dcamath.h `clip23` = `av_clip_intp2(a, 23)`.
#[inline]
fn clip23(a: i32) -> i32 {
    a.clamp(-(1i32 << 23), (1i32 << 23) - 1)
}

/// Scalar reference for `ff_synth_filter_inner` (the inner loops of
/// `synth_filter_float`). This is the differential oracle for the SIMD
/// kernels.
///
/// `synth_buf` is the full 512-float history buffer (upstream passes
/// `synth_buf_ptr + offset`); `offset` is `*synth_buf_offset`, a multiple
/// of 32 in `[0, 512)`. `synth_buf2`, `window` and `out` are the C
/// arrays of the same names.
///
/// # Panics
/// Panics (in debug builds, via the `debug_assert`) if `offset` is not a
/// multiple of 32 in `[0, 512)`; indexing panics on any out-of-range
/// offset in all builds.
pub fn synth_filter_inner_scalar(
    synth_buf: &[f32; SYNTH_BUF_SIZE],
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    offset: i32,
    scale: f32,
) {
    let off = offset;
    debug_assert!(off >= 0 && off < SYNTH_BUF_SIZE as i32 && off % 32 == 0);
    for i in 0..16 {
        let ii = i as i32;
        let mut a = synth_buf2[i];
        let mut b = synth_buf2[i + 16];
        let mut c = 0.0f32;
        let mut d = 0.0f32;
        let mut j = 0i32;
        // C: for (j = 0; j < 512 - off; j += 64) — direct window.
        while j < 512 - off {
            a -= window[(ii + j) as usize] * synth_buf[(off + 15 - ii + j) as usize];
            b += window[(ii + j + 16) as usize] * synth_buf[(off + ii + j) as usize];
            c += window[(ii + j + 32) as usize] * synth_buf[(off + 16 + ii + j) as usize];
            d += window[(ii + j + 48) as usize] * synth_buf[(off + 31 - ii + j) as usize];
            j += 64;
        }
        // C: for (; j < 512; j += 64) — wrapped window (at most one wrap).
        while j < 512 {
            a -= window[(ii + j) as usize] * synth_buf[(off + 15 - ii + j - 512) as usize];
            b += window[(ii + j + 16) as usize] * synth_buf[(off + ii + j - 512) as usize];
            c += window[(ii + j + 32) as usize] * synth_buf[(off + 16 + ii + j - 512) as usize];
            d += window[(ii + j + 48) as usize] * synth_buf[(off + 31 - ii + j - 512) as usize];
            j += 64;
        }
        out[i] = a * scale;
        out[i + 16] = b * scale;
        synth_buf2[i] = c;
        synth_buf2[i + 16] = d;
    }
}

/// Runtime-dispatched `ff_synth_filter_inner`: `avx2 > avx > sse2 > scalar`
/// (upstream priority is `fma3 > avx > sse2`; FMA is intentionally
/// absent, see module docs). Honors `av_force_cpu_flags` /
/// `av_set_cpu_flags_mask` through [`crate::dispatch`].
#[inline]
pub fn synth_filter_inner(
    synth_buf: &[f32; SYNTH_BUF_SIZE],
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    offset: i32,
    scale: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        use rustmpeg_util::cpu::{AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2};
        if crate::dispatch::has(AV_CPU_FLAG_AVX2) {
            // SAFETY: AVX2 verified by the runtime CPU-flag check.
            unsafe {
                synth_filter_inner_avx2(synth_buf, synth_buf2, window, out, offset, scale);
            }
            return;
        }
        if crate::dispatch::has(AV_CPU_FLAG_AVX) {
            // SAFETY: AVX verified by the runtime CPU-flag check.
            unsafe {
                synth_filter_inner_avx(synth_buf, synth_buf2, window, out, offset, scale);
            }
            return;
        }
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by the runtime CPU-flag check.
            unsafe {
                synth_filter_inner_sse2(synth_buf, synth_buf2, window, out, offset, scale);
            }
            return;
        }
    }
    synth_filter_inner_scalar(synth_buf, synth_buf2, window, out, offset, scale);
}

/// Scalar C reference: `synth_filter_float` (32-band float QMF synthesis).
///
/// # Panics
/// Panics if `*synth_buf_offset` is not a multiple of 32 in `[0, 512)`
/// (debug assertion / slice indexing), as above.
#[allow(clippy::too_many_arguments)]
pub fn synth_filter_float_scalar(
    synth_buf_ptr: &mut [f32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    input: &[f32; SYNTH_BANDS],
    scale: f32,
    imdct_fn: SynthFilterImdctFn,
) {
    let off = *synth_buf_offset;
    // imdct_fn(imdct, synth_buf, in, sizeof(float));
    imdct_fn(&mut synth_buf_ptr[off as usize..off as usize + 32], input);
    synth_filter_inner_scalar(synth_buf_ptr, synth_buf2, window, out, off, scale);
    *synth_buf_offset = (off - 32) & 511;
}

/// Runtime-dispatched `synth_filter_float` (mirrors
/// `ff_synth_filter_init_x86`: the x86 inner kernel overrides the C
/// function; the imdct call and offset update stay scalar, exactly as in
/// `SYNTH_FILTER_FUNC` in `libavcodec/x86/synth_filter_init.c`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn synth_filter_float(
    synth_buf_ptr: &mut [f32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    input: &[f32; SYNTH_BANDS],
    scale: f32,
    imdct_fn: SynthFilterImdctFn,
) {
    #[cfg(target_arch = "x86_64")]
    {
        use rustmpeg_util::cpu::{AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2};
        if crate::dispatch::has(AV_CPU_FLAG_AVX2) {
            // SAFETY: AVX2 verified by the runtime CPU-flag check.
            unsafe {
                synth_filter_float_avx2(
                    synth_buf_ptr,
                    synth_buf_offset,
                    synth_buf2,
                    window,
                    out,
                    input,
                    scale,
                    imdct_fn,
                );
            }
            return;
        }
        if crate::dispatch::has(AV_CPU_FLAG_AVX) {
            // SAFETY: AVX verified by the runtime CPU-flag check.
            unsafe {
                synth_filter_float_avx(
                    synth_buf_ptr,
                    synth_buf_offset,
                    synth_buf2,
                    window,
                    out,
                    input,
                    scale,
                    imdct_fn,
                );
            }
            return;
        }
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by the runtime CPU-flag check.
            unsafe {
                synth_filter_float_sse2(
                    synth_buf_ptr,
                    synth_buf_offset,
                    synth_buf2,
                    window,
                    out,
                    input,
                    scale,
                    imdct_fn,
                );
            }
            return;
        }
    }
    synth_filter_float_scalar(
        synth_buf_ptr,
        synth_buf_offset,
        synth_buf2,
        window,
        out,
        input,
        scale,
        imdct_fn,
    );
}

/// Scalar C reference: `synth_filter_float_64` (64-band float QMF).
/// No x86 SIMD upstream; scalar only.
///
/// # Panics
/// Panics if `*synth_buf_offset` is not a multiple of 64 in `[0, 1024)`.
#[allow(clippy::too_many_arguments)]
pub fn synth_filter_float_64_scalar(
    synth_buf_ptr: &mut [f32; SYNTH_BUF64_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS64],
    window: &[f32; SYNTH_BUF64_SIZE],
    out: &mut [f32; SYNTH_BANDS64],
    input: &[f32; SYNTH_BANDS64],
    scale: f32,
    imdct_fn: SynthFilterImdctFn64,
) {
    let off = *synth_buf_offset;
    debug_assert!(off >= 0 && off < SYNTH_BUF64_SIZE as i32 && off % 64 == 0);
    // imdct_fn(imdct, synth_buf, in, sizeof(float));
    imdct_fn(&mut synth_buf_ptr[off as usize..off as usize + 64], input);

    for i in 0..32 {
        let ii = i as i32;
        let mut a = synth_buf2[i];
        let mut b = synth_buf2[i + 32];
        let mut c = 0.0f32;
        let mut d = 0.0f32;
        let mut j = 0i32;
        while j < 1024 - off {
            a -= window[(ii + j) as usize] * synth_buf_ptr[(off + 31 - ii + j) as usize];
            b += window[(ii + j + 32) as usize] * synth_buf_ptr[(off + ii + j) as usize];
            c += window[(ii + j + 64) as usize] * synth_buf_ptr[(off + 32 + ii + j) as usize];
            d += window[(ii + j + 96) as usize] * synth_buf_ptr[(off + 63 - ii + j) as usize];
            j += 128;
        }
        while j < 1024 {
            a -= window[(ii + j) as usize] * synth_buf_ptr[(off + 31 - ii + j - 1024) as usize];
            b += window[(ii + j + 32) as usize] * synth_buf_ptr[(off + ii + j - 1024) as usize];
            c +=
                window[(ii + j + 64) as usize] * synth_buf_ptr[(off + 32 + ii + j - 1024) as usize];
            d +=
                window[(ii + j + 96) as usize] * synth_buf_ptr[(off + 63 - ii + j - 1024) as usize];
            j += 128;
        }
        out[i] = a * scale;
        out[i + 32] = b * scale;
        synth_buf2[i] = c;
        synth_buf2[i + 32] = d;
    }

    *synth_buf_offset = (off - 64) & 1023;
}

/// `synth_filter_float_64`: no x86 SIMD upstream (`libavcodec/x86/
/// synth_filter.asm` only covers the 32-band float path); alias of the
/// scalar reference, kept for `SynthFilterContext` API symmetry.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn synth_filter_float_64(
    synth_buf_ptr: &mut [f32; SYNTH_BUF64_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS64],
    window: &[f32; SYNTH_BUF64_SIZE],
    out: &mut [f32; SYNTH_BANDS64],
    input: &[f32; SYNTH_BANDS64],
    scale: f32,
    imdct_fn: SynthFilterImdctFn64,
) {
    synth_filter_float_64_scalar(
        synth_buf_ptr,
        synth_buf_offset,
        synth_buf2,
        window,
        out,
        input,
        scale,
        imdct_fn,
    );
}

/// Scalar C reference: `synth_filter_fixed` (32-band fixed-point QMF).
/// `imdct_half` is `DCADCTContext::imdct_half[0]` (upstream reaches it
/// through the context pointer; the context itself is dropped).
///
/// # Panics
/// Panics if `*synth_buf_offset` is not a multiple of 32 in `[0, 512)`.
#[allow(clippy::too_many_arguments)]
pub fn synth_filter_fixed_scalar(
    imdct_half: SynthFilterImdctFixedFn,
    synth_buf_ptr: &mut [i32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [i32; SYNTH_BANDS],
    window: &[i32; SYNTH_BUF_SIZE],
    out: &mut [i32; SYNTH_BANDS],
    input: &[i32; SYNTH_BANDS],
) {
    let off = *synth_buf_offset;
    debug_assert!(off >= 0 && off < SYNTH_BUF_SIZE as i32 && off % 32 == 0);
    // imdct->imdct_half[0](synth_buf, in);
    imdct_half(&mut synth_buf_ptr[off as usize..off as usize + 32], input);

    for i in 0..16 {
        let ii = i as i32;
        let mut a = (synth_buf2[i] as i64).wrapping_mul(1i64 << 21);
        let mut b = (synth_buf2[i + 16] as i64).wrapping_mul(1i64 << 21);
        let mut c = 0i64;
        let mut d = 0i64;
        let mut j = 0i32;
        // NOTE: the fixed-point variant uses the *opposite* a/b index
        // pattern from the float one (a: synth_buf[i+j], b:
        // synth_buf[15-i+j]) — exactly as in synth_filter.c.
        while j < 512 - off {
            a = a.wrapping_add(
                (window[(ii + j) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + ii + j) as usize] as i64),
            );
            b = b.wrapping_add(
                (window[(ii + j + 16) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 15 - ii + j) as usize] as i64),
            );
            c = c.wrapping_add(
                (window[(ii + j + 32) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 16 + ii + j) as usize] as i64),
            );
            d = d.wrapping_add(
                (window[(ii + j + 48) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 31 - ii + j) as usize] as i64),
            );
            j += 64;
        }
        while j < 512 {
            a = a.wrapping_add(
                (window[(ii + j) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + ii + j - 512) as usize] as i64),
            );
            b = b.wrapping_add(
                (window[(ii + j + 16) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 15 - ii + j - 512) as usize] as i64),
            );
            c = c.wrapping_add(
                (window[(ii + j + 32) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 16 + ii + j - 512) as usize] as i64),
            );
            d = d.wrapping_add(
                (window[(ii + j + 48) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 31 - ii + j - 512) as usize] as i64),
            );
            j += 64;
        }
        out[i] = clip23(norm21(a));
        out[i + 16] = clip23(norm21(b));
        synth_buf2[i] = norm21(c);
        synth_buf2[i + 16] = norm21(d);
    }

    *synth_buf_offset = (off - 32) & 511;
}

/// `synth_filter_fixed`: no x86 SIMD upstream; alias of the scalar
/// reference, kept for `SynthFilterContext` API symmetry.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn synth_filter_fixed(
    imdct_half: SynthFilterImdctFixedFn,
    synth_buf_ptr: &mut [i32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [i32; SYNTH_BANDS],
    window: &[i32; SYNTH_BUF_SIZE],
    out: &mut [i32; SYNTH_BANDS],
    input: &[i32; SYNTH_BANDS],
) {
    synth_filter_fixed_scalar(
        imdct_half,
        synth_buf_ptr,
        synth_buf_offset,
        synth_buf2,
        window,
        out,
        input,
    );
}

/// Scalar C reference: `synth_filter_fixed_64` (64-band fixed-point QMF).
///
/// # Panics
/// Panics if `*synth_buf_offset` is not a multiple of 64 in `[0, 1024)`.
#[allow(clippy::too_many_arguments)]
pub fn synth_filter_fixed_64_scalar(
    imdct_half: SynthFilterImdctFixedFn64,
    synth_buf_ptr: &mut [i32; SYNTH_BUF64_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [i32; SYNTH_BANDS64],
    window: &[i32; SYNTH_BUF64_SIZE],
    out: &mut [i32; SYNTH_BANDS64],
    input: &[i32; SYNTH_BANDS64],
) {
    let off = *synth_buf_offset;
    debug_assert!(off >= 0 && off < SYNTH_BUF64_SIZE as i32 && off % 64 == 0);
    // imdct->imdct_half[1](synth_buf, in);
    imdct_half(&mut synth_buf_ptr[off as usize..off as usize + 64], input);

    for i in 0..32 {
        let ii = i as i32;
        let mut a = (synth_buf2[i] as i64).wrapping_mul(1i64 << 20);
        let mut b = (synth_buf2[i + 32] as i64).wrapping_mul(1i64 << 20);
        let mut c = 0i64;
        let mut d = 0i64;
        let mut j = 0i32;
        while j < 1024 - off {
            a = a.wrapping_add(
                (window[(ii + j) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + ii + j) as usize] as i64),
            );
            b = b.wrapping_add(
                (window[(ii + j + 32) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 31 - ii + j) as usize] as i64),
            );
            c = c.wrapping_add(
                (window[(ii + j + 64) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 32 + ii + j) as usize] as i64),
            );
            d = d.wrapping_add(
                (window[(ii + j + 96) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 63 - ii + j) as usize] as i64),
            );
            j += 128;
        }
        while j < 1024 {
            a = a.wrapping_add(
                (window[(ii + j) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + ii + j - 1024) as usize] as i64),
            );
            b = b.wrapping_add(
                (window[(ii + j + 32) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 31 - ii + j - 1024) as usize] as i64),
            );
            c = c.wrapping_add(
                (window[(ii + j + 64) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 32 + ii + j - 1024) as usize] as i64),
            );
            d = d.wrapping_add(
                (window[(ii + j + 96) as usize] as i64)
                    .wrapping_mul(synth_buf_ptr[(off + 63 - ii + j - 1024) as usize] as i64),
            );
            j += 128;
        }
        out[i] = clip23(norm20(a));
        out[i + 32] = clip23(norm20(b));
        synth_buf2[i] = norm20(c);
        synth_buf2[i + 32] = norm20(d);
    }

    *synth_buf_offset = (off - 64) & 1023;
}

/// `synth_filter_fixed_64`: no x86 SIMD upstream; alias of the scalar
/// reference, kept for `SynthFilterContext` API symmetry.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn synth_filter_fixed_64(
    imdct_half: SynthFilterImdctFixedFn64,
    synth_buf_ptr: &mut [i32; SYNTH_BUF64_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [i32; SYNTH_BANDS64],
    window: &[i32; SYNTH_BUF64_SIZE],
    out: &mut [i32; SYNTH_BANDS64],
    input: &[i32; SYNTH_BANDS64],
) {
    synth_filter_fixed_64_scalar(
        imdct_half,
        synth_buf_ptr,
        synth_buf_offset,
        synth_buf2,
        window,
        out,
        input,
    );
}

// ---------------------------------------------------------------------------
// SSE2 / AVX / AVX2 inner kernels (32-band float only, as upstream).
//
// Layout: one register holds L consecutive `i` lanes (L = 4 SSE2, 8 AVX).
// For a 64-float `j` block with base `B = off + j` (or `off + j - 512` in
// the wrapped region) and lane block start `ib`:
//
//   a -= window[ib+j ..]      * reverse(synth_buf[B + 16-L-ib ..])
//   b += window[ib+j+16 ..]   *          synth_buf[B + ib ..]
//   c += window[ib+j+32 ..]   *          synth_buf[B + 16+ib ..]
//   d += window[ib+j+48 ..]   * reverse(synth_buf[B + 32-L-ib ..])
//
// which is the asm's INNER_LOOP (its SHUF loads the block *ending* at the
// high index and reverses it; we load the block starting at the low index
// and reverse in-register — same values, same reversal).
// ---------------------------------------------------------------------------

/// SSE2 inner kernel: 4 `i` lanes per register. Bit-identical to
/// [`synth_filter_inner_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn synth_filter_inner_sse2(
    synth_buf: &[f32; SYNTH_BUF_SIZE],
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    offset: i32,
    scale: f32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 is guaranteed by #[target_feature] and the runtime
    // check in `synth_filter_inner`. All loads/stores are unaligned
    // (loadu/storeu), so arbitrary buffer alignment is fine. Every
    // computed index is in [0, 512) for any offset that is a multiple of
    // 32 in [0, 512) (the invariant maintained by the wrappers).
    unsafe {
        let buf = synth_buf.as_ptr();
        let win = window.as_ptr();
        let b2 = synth_buf2.as_mut_ptr();
        let dst = out.as_mut_ptr();
        let off = offset as isize;
        let vscale = _mm_set1_ps(scale);
        let n1 = (512 - offset) as usize;
        let mut ib = 0usize;
        while ib < 16 {
            let ibi = ib as isize;
            let mut a = _mm_loadu_ps(b2.add(ib));
            let mut b = _mm_loadu_ps(b2.add(ib + 16));
            let mut c = _mm_setzero_ps();
            let mut d = _mm_setzero_ps();
            let mut j = 0usize;
            // Ascending j (C order); the asm descends — see module docs.
            while j < 512 {
                let base = if j < n1 {
                    off + j as isize
                } else {
                    off + j as isize - 512
                };
                // a -= window[ib+j ..] * reverse(synth_buf[base+12-ib ..])
                let wa = _mm_loadu_ps(win.add(ib + j));
                let sa = _mm_loadu_ps(buf.offset(base + 12 - ibi));
                let sa = _mm_shuffle_ps(sa, sa, 0x1B);
                a = _mm_sub_ps(a, _mm_mul_ps(wa, sa));
                // b += window[ib+j+16 ..] * synth_buf[base+ib ..]
                let wb = _mm_loadu_ps(win.add(ib + j + 16));
                let sb = _mm_loadu_ps(buf.offset(base + ibi));
                b = _mm_add_ps(b, _mm_mul_ps(wb, sb));
                // c += window[ib+j+32 ..] * synth_buf[base+16+ib ..]
                let wc = _mm_loadu_ps(win.add(ib + j + 32));
                let sc = _mm_loadu_ps(buf.offset(base + 16 + ibi));
                c = _mm_add_ps(c, _mm_mul_ps(wc, sc));
                // d += window[ib+j+48 ..] * reverse(synth_buf[base+28-ib ..])
                let wd = _mm_loadu_ps(win.add(ib + j + 48));
                let sd = _mm_loadu_ps(buf.offset(base + 28 - ibi));
                let sd = _mm_shuffle_ps(sd, sd, 0x1B);
                d = _mm_add_ps(d, _mm_mul_ps(wd, sd));
                j += 64;
            }
            _mm_storeu_ps(dst.add(ib), _mm_mul_ps(a, vscale));
            _mm_storeu_ps(dst.add(ib + 16), _mm_mul_ps(b, vscale));
            _mm_storeu_ps(b2.add(ib), c);
            _mm_storeu_ps(b2.add(ib + 16), d);
            ib += 4;
        }
    }
}

/// AVX inner kernel: 8 `i` lanes per register. The reversed loads use
/// `vperm2f128` + `vshufps` — exactly the asm's SHUF macro. Bit-identical
/// to [`synth_filter_inner_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn synth_filter_inner_avx(
    synth_buf: &[f32; SYNTH_BUF_SIZE],
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    offset: i32,
    scale: f32,
) {
    use core::arch::x86_64::*;
    // SAFETY: AVX is guaranteed by #[target_feature] and the runtime
    // check in `synth_filter_inner`. All loads/stores are unaligned.
    // Index bounds as in the SSE2 kernel.
    unsafe {
        let buf = synth_buf.as_ptr();
        let win = window.as_ptr();
        let b2 = synth_buf2.as_mut_ptr();
        let dst = out.as_mut_ptr();
        let off = offset as isize;
        let vscale = _mm256_set1_ps(scale);
        let n1 = (512 - offset) as usize;
        let mut ib = 0usize;
        while ib < 16 {
            let ibi = ib as isize;
            let mut a = _mm256_loadu_ps(b2.add(ib));
            let mut b = _mm256_loadu_ps(b2.add(ib + 16));
            let mut c = _mm256_setzero_ps();
            let mut d = _mm256_setzero_ps();
            let mut j = 0usize;
            while j < 512 {
                let base = if j < n1 {
                    off + j as isize
                } else {
                    off + j as isize - 512
                };
                // a -= window[ib+j ..] * reverse(synth_buf[base+8-ib ..])
                let wa = _mm256_loadu_ps(win.add(ib + j));
                let sa0 = _mm256_loadu_ps(buf.offset(base + 8 - ibi));
                let sa = _mm256_permute2f128_ps(sa0, sa0, 0x01);
                let sa = _mm256_shuffle_ps(sa, sa, 0x1B);
                a = _mm256_sub_ps(a, _mm256_mul_ps(wa, sa));
                // b += window[ib+j+16 ..] * synth_buf[base+ib ..]
                let wb = _mm256_loadu_ps(win.add(ib + j + 16));
                let sb = _mm256_loadu_ps(buf.offset(base + ibi));
                b = _mm256_add_ps(b, _mm256_mul_ps(wb, sb));
                // c += window[ib+j+32 ..] * synth_buf[base+16+ib ..]
                let wc = _mm256_loadu_ps(win.add(ib + j + 32));
                let sc = _mm256_loadu_ps(buf.offset(base + 16 + ibi));
                c = _mm256_add_ps(c, _mm256_mul_ps(wc, sc));
                // d += window[ib+j+48 ..] * reverse(synth_buf[base+24-ib ..])
                let wd = _mm256_loadu_ps(win.add(ib + j + 48));
                let sd0 = _mm256_loadu_ps(buf.offset(base + 24 - ibi));
                let sd = _mm256_permute2f128_ps(sd0, sd0, 0x01);
                let sd = _mm256_shuffle_ps(sd, sd, 0x1B);
                d = _mm256_add_ps(d, _mm256_mul_ps(wd, sd));
                j += 64;
            }
            _mm256_storeu_ps(dst.add(ib), _mm256_mul_ps(a, vscale));
            _mm256_storeu_ps(dst.add(ib + 16), _mm256_mul_ps(b, vscale));
            _mm256_storeu_ps(b2.add(ib), c);
            _mm256_storeu_ps(b2.add(ib + 16), d);
            ib += 8;
        }
    }
}

/// AVX2 inner kernel: 8 `i` lanes per register, reversed loads via the
/// one-uop `vpermps` (`permutevar8x32_ps`). Our addition — upstream has
/// no AVX2 variant (pure-FP kernel). Bit-identical to
/// [`synth_filter_inner_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn synth_filter_inner_avx2(
    synth_buf: &[f32; SYNTH_BUF_SIZE],
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    offset: i32,
    scale: f32,
) {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 is guaranteed by #[target_feature] and the runtime
    // check in `synth_filter_inner`. All loads/stores are unaligned.
    // Index bounds as in the SSE2 kernel.
    unsafe {
        let buf = synth_buf.as_ptr();
        let win = window.as_ptr();
        let b2 = synth_buf2.as_mut_ptr();
        let dst = out.as_mut_ptr();
        let off = offset as isize;
        let vscale = _mm256_set1_ps(scale);
        // lane k <- element 7-k: full 8-float reverse in one vpermps.
        let rev = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let n1 = (512 - offset) as usize;
        let mut ib = 0usize;
        while ib < 16 {
            let ibi = ib as isize;
            let mut a = _mm256_loadu_ps(b2.add(ib));
            let mut b = _mm256_loadu_ps(b2.add(ib + 16));
            let mut c = _mm256_setzero_ps();
            let mut d = _mm256_setzero_ps();
            let mut j = 0usize;
            while j < 512 {
                let base = if j < n1 {
                    off + j as isize
                } else {
                    off + j as isize - 512
                };
                // a -= window[ib+j ..] * reverse(synth_buf[base+8-ib ..])
                let wa = _mm256_loadu_ps(win.add(ib + j));
                let sa = _mm256_permutevar8x32_ps(_mm256_loadu_ps(buf.offset(base + 8 - ibi)), rev);
                a = _mm256_sub_ps(a, _mm256_mul_ps(wa, sa));
                // b += window[ib+j+16 ..] * synth_buf[base+ib ..]
                let wb = _mm256_loadu_ps(win.add(ib + j + 16));
                let sb = _mm256_loadu_ps(buf.offset(base + ibi));
                b = _mm256_add_ps(b, _mm256_mul_ps(wb, sb));
                // c += window[ib+j+32 ..] * synth_buf[base+16+ib ..]
                let wc = _mm256_loadu_ps(win.add(ib + j + 32));
                let sc = _mm256_loadu_ps(buf.offset(base + 16 + ibi));
                c = _mm256_add_ps(c, _mm256_mul_ps(wc, sc));
                // d += window[ib+j+48 ..] * reverse(synth_buf[base+24-ib ..])
                let wd = _mm256_loadu_ps(win.add(ib + j + 48));
                let sd =
                    _mm256_permutevar8x32_ps(_mm256_loadu_ps(buf.offset(base + 24 - ibi)), rev);
                d = _mm256_add_ps(d, _mm256_mul_ps(wd, sd));
                j += 64;
            }
            _mm256_storeu_ps(dst.add(ib), _mm256_mul_ps(a, vscale));
            _mm256_storeu_ps(dst.add(ib + 16), _mm256_mul_ps(b, vscale));
            _mm256_storeu_ps(b2.add(ib), c);
            _mm256_storeu_ps(b2.add(ib + 16), d);
            ib += 8;
        }
    }
}

/// SSE2 wrapper: `SYNTH_FILTER_FUNC(sse2)` from
/// `libavcodec/x86/synth_filter_init.c` (imdct + inner + offset update).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn synth_filter_float_sse2(
    synth_buf_ptr: &mut [f32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    input: &[f32; SYNTH_BANDS],
    scale: f32,
    imdct_fn: SynthFilterImdctFn,
) {
    // SAFETY: SSE2 guaranteed by #[target_feature] and the caller's
    // runtime flag check.
    unsafe {
        let off = *synth_buf_offset;
        imdct_fn(&mut synth_buf_ptr[off as usize..off as usize + 32], input);
        synth_filter_inner_sse2(synth_buf_ptr, synth_buf2, window, out, off, scale);
        *synth_buf_offset = (off - 32) & 511;
    }
}

/// AVX wrapper: `SYNTH_FILTER_FUNC(avx)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn synth_filter_float_avx(
    synth_buf_ptr: &mut [f32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    input: &[f32; SYNTH_BANDS],
    scale: f32,
    imdct_fn: SynthFilterImdctFn,
) {
    // SAFETY: AVX guaranteed by #[target_feature] and the caller's
    // runtime flag check.
    unsafe {
        let off = *synth_buf_offset;
        imdct_fn(&mut synth_buf_ptr[off as usize..off as usize + 32], input);
        synth_filter_inner_avx(synth_buf_ptr, synth_buf2, window, out, off, scale);
        *synth_buf_offset = (off - 32) & 511;
    }
}

/// AVX2 wrapper: like `SYNTH_FILTER_FUNC(avx)` but for our AVX2 kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn synth_filter_float_avx2(
    synth_buf_ptr: &mut [f32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    input: &[f32; SYNTH_BANDS],
    scale: f32,
    imdct_fn: SynthFilterImdctFn,
) {
    // SAFETY: AVX2 guaranteed by #[target_feature] and the caller's
    // runtime flag check.
    unsafe {
        let off = *synth_buf_offset;
        imdct_fn(&mut synth_buf_ptr[off as usize..off as usize + 32], input);
        synth_filter_inner_avx2(synth_buf_ptr, synth_buf2, window, out, off, scale);
        *synth_buf_offset = (off - 32) & 511;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }

    fn fill_audio(buf: &mut [f32], state: &mut u32) {
        for v in buf.iter_mut() {
            *v = (lcg_next(state) as f32) * (1.0 / 4294967296.0) - 0.5;
        }
    }

    fn zero_imdct(dst: &mut [f32], _src: &[f32; 32]) {
        for v in dst.iter_mut() {
            *v = 0.0;
        }
    }

    #[test]
    fn norm21_clip23_sanity() {
        assert_eq!(norm21(0), 0);
        assert_eq!(norm21(1i64 << 21), 1);
        assert_eq!(norm21((1i64 << 21) - 1), 1); // 1 - 2^-21 rounds to 1
        assert_eq!(norm21((1i64 << 20) - 1), 0); // 0.5 - 2^-21 rounds to 0
        assert_eq!(norm21(1i64 << 20), 1);
        assert_eq!(norm21(-(1i64 << 20)), 0);
        assert_eq!(norm21(-(1i64 << 20) - 1), -1);
        assert_eq!(norm21(i64::MAX), 0); // +2^20 wraps i64 (C UB; GCC wrap)
        assert_eq!(norm21(i64::MIN), 0); // -2^63 + 2^20 >> 21 = -2^42 -> i32 0
        assert_eq!(norm20(1i64 << 20), 1);
        assert_eq!(norm20((1i64 << 20) - 1), 1);
        assert_eq!(norm20((1i64 << 19) - 1), 0);
        assert_eq!(norm20(1i64 << 19), 1);
        assert_eq!(clip23(0), 0);
        assert_eq!(clip23(1 << 23), (1 << 23) - 1);
        assert_eq!(clip23(-(1 << 23) - 1), -(1 << 23));
        assert_eq!(clip23(i32::MAX), (1 << 23) - 1);
        assert_eq!(clip23(i32::MIN), -(1 << 23));
    }

    #[test]
    fn scalar_inner_zero() {
        let buf = [0.0f32; 512];
        let mut b2 = [0.0f32; 32];
        let win = [0.0f32; 512];
        let mut out = [123.0f32; 32];
        synth_filter_inner_scalar(&buf, &mut b2, &win, &mut out, 0, 2.0);
        assert_eq!(out, [0.0f32; 32]);
        assert_eq!(b2, [0.0f32; 32]);
    }

    #[test]
    fn scalar_inner_delta_window() {
        // window[0] = 1 only: out[i] = (b2[i] - buf[off+15-i]) * scale,
        // out[i+16] = b2[i+16] * scale, new b2 = 0 (hand-derived).
        let mut state = 0xD017_A5EDu32;
        for &off in &[0i32, 96, 480] {
            let mut buf = [0.0f32; 512];
            let mut b2 = [0.0f32; 32];
            let mut win = [0.0f32; 512];
            fill_audio(&mut buf, &mut state);
            fill_audio(&mut b2, &mut state);
            win[0] = 1.0;
            let b2_orig = b2;
            let mut out = [f32::NAN; 32];
            let mut b2_new = b2;
            synth_filter_inner_scalar(&buf, &mut b2_new, &win, &mut out, off, 1.0);
            for k in 0..32 {
                let expect = if k == 0 {
                    (b2_orig[0] - buf[off as usize + 15]) * 1.0
                } else {
                    b2_orig[k] * 1.0
                };
                assert_eq!(out[k].to_bits(), expect.to_bits(), "off={off} k={k}");
            }
            assert_eq!(b2_new, [0.0f32; 32]);
        }
    }

    #[test]
    fn scalar_float_offset_sequence() {
        // 32 calls: offset walks 0, 480, 448, ... 32, 0, ... (mod 512).
        let mut buf = [0.0f32; 512];
        let mut b2 = [0.0f32; 32];
        let win = [0.0f32; 512];
        let mut out = [0.0f32; 32];
        let input = [0.0f32; 32];
        let mut off = 0i32;
        for step in 0..32u32 {
            synth_filter_float_scalar(
                &mut buf, &mut off, &mut b2, &win, &mut out, &input, 1.0, zero_imdct,
            );
            assert_eq!(off, (0i32 - 32 * (step as i32 + 1)) & 511, "step={step}");
        }
    }

    #[test]
    fn simd_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            use rustmpeg_util::cpu::{AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2};
            let mut state = 0x1234_5678u32;
            let mut buf = [0.0f32; 512];
            let mut win = [0.0f32; 512];
            fill_audio(&mut buf, &mut state);
            fill_audio(&mut win, &mut state);
            for &off in &[0i32, 32, 96, 480] {
                for &scale in &[1.0f32, -0.5] {
                    let mut b2 = [0.0f32; 32];
                    fill_audio(&mut b2, &mut state);
                    let mut out_s = [f32::NAN; 32];
                    let mut b2_s = b2;
                    synth_filter_inner_scalar(&buf, &mut b2_s, &win, &mut out_s, off, scale);

                    let mut out_d = [f32::NAN; 32];
                    let mut b2_d = b2;
                    synth_filter_inner(&buf, &mut b2_d, &win, &mut out_d, off, scale);
                    assert_eq!(out_s, out_d, "dispatched off={off}");
                    assert_eq!(b2_s, b2_d);

                    // Exercise each kernel directly, regardless of dispatch.
                    macro_rules! check {
                        ($name:ident) => {
                            let mut out_k = [f32::NAN; 32];
                            let mut b2_k = b2;
                            // SAFETY: feature verified below by the same
                            // runtime detection the dispatcher uses.
                            unsafe { $name(&buf, &mut b2_k, &win, &mut out_k, off, scale) };
                            assert_eq!(out_s, out_k, "off={off} scale={scale}");
                            assert_eq!(b2_s, b2_k);
                        };
                    }
                    if crate::dispatch::has_sse2() {
                        check!(synth_filter_inner_sse2);
                    }
                    if crate::dispatch::has(AV_CPU_FLAG_AVX) {
                        check!(synth_filter_inner_avx);
                    }
                    if crate::dispatch::has(AV_CPU_FLAG_AVX2) {
                        check!(synth_filter_inner_avx2);
                    }
                }
            }
        }
    }
}
