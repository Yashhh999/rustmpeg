//! `libavcodec/float_scalarproduct.c` (FFmpeg release/9.1) port.
//!
//! The libavcodec file is a one-line wrapper: it `#include`s
//! `libavutil/float_scalarproduct.c`, which defines the single C reference
//! kernel [`ff_scalarproduct_float_c`]. The sibling double-precision kernel
//! `ff_scalarproduct_double_c` is *not* part of this file - upstream defines
//! it in `libavutil/float_dsp.c` (a separate registry entry, ported in
//! `rustmpeg-util::float_dsp`).
//!
//! # Coverage
//!
//! * [`ff_scalarproduct_float_c`] - sum of elementwise products, sequential
//!   accumulation in `f32` starting from `+0.0`.
//!
//! # Mapping onto the local model
//!
//! C passes raw `const float *` pointers plus an `int len`. The Rust port
//! takes `&[f32]` slices and a `usize len` (the project-wide convention for
//! this kernel, see `rustmpeg_util::float_dsp::ff_scalarproduct_float_c`);
//! `v1` and `v2` must each have at least `len` elements. C's
//! `for (int i = 0; i < len; i++)` is a no-op for `len <= 0`, so the C
//! function returns `+0.0` for negative `len`; that case is unrepresentable
//! with `usize`, and `len == 0` returns `+0.0`.
//!
//! All arithmetic is IEEE-754 binary32 with the C evaluation order: each
//! iteration computes `v1[i] * v2[i]` (single rounding) and adds it to `p`
//! (second rounding). No FMA contraction is assumed: FFmpeg's reference
//! build targets baseline x86-64 (no FMA), and Rust/LLVM never contracts by
//! default. The oracle harness is compiled with `-ffp-contract=off`
//! (`-O3 -march=native` would let GCC contract and change the rounding).
//!
//! # Documented limits
//!
//! * The x86 `scalarproduct_float` SIMD overrides (`ff_scalarproduct_float_sse`
//!   / `_fma3`, installed by `ff_float_dsp_init_x86` when the CPU flags
//!   allow) are NOT bit-exact with this C kernel: they reassociate the sum
//!   into 4/8 lanes and (FMA3) use fused multiply-add. They belong to
//!   `rustmpeg-simd` and are not ported here. Every audio decoder that uses
//!   this kernel (`g728dec.c`, `qcelpdec.c`, `sipr.c`, `sipr16k.c`,
//!   `ra288.c`, `wmavoice.c`, `acelp_pitch_delay.c`, `acelp_vectors.c`)
//!   calls `ff_scalarproduct_float_c` directly, so the C kernel is the
//!   bit-exact reference for them. Only the `fdsp->scalarproduct_float`
//!   consumers (the `anlms` / `aap` / `arls` / `arnndn` / `headphone` /
//!   `sofalizer` audio filters, the `nnedi` video filter and the AAC
//!   encoder's PNS path) can reach the SIMD overrides.
//! * C does not bounds-check: `v1` / `v2` must have at least `len`
//!   elements. Rust panics on violation where C would read out of bounds.
//! * `v1` and `v2` may alias (the C signature takes both as `const`); the
//!   Rust port accepts two shared slices referencing the same buffer.
//! * NaN sign/payload propagation (`inf + -inf`, `inf * 0`, `NaN + x`) is
//!   compiler-dependent in general; the oracle KATs cover finite inputs only
//!   (the `inf` classes multiply by 1.0 and never mix +inf with -inf).
//!   Bit-exact NaN results are not asserted.
//!
//! # Traps
//!
//! * `p` starts at `+0.0`, not `-0.0`: `0.0 + (-0.0) == +0.0`, so an all
//!   `-0.0` input returns `+0.0` (bits `0x00000000`), not `-0.0`.
//! * The accumulation is strictly sequential - no pairwise / Kahan / SIMD
//!   horizontal reassociation. Any reassociation changes the rounding.
//! * `len` is the element count, not the byte count.
//! * The x86 SIMD kernels are *not* bit-exact with this C kernel (see
//!   above); do not "verify" this port against a default-CPU-flags ffmpeg
//!   run of an `fdsp->scalarproduct_float` consumer.

// C identifier spelling and doc prose are inherent to a literal port
// (same convention as g728_template.rs / mpeg4videodsp.rs).
#![allow(clippy::doc_markdown)]

/// `ff_scalarproduct_float_c()` (libavutil/float_scalarproduct.c, included
/// by libavcodec/float_scalarproduct.c):
/// `p = 0.0f; for (i = 0; i < len; i++) p += v1[i] * v2[i]; return p;`
///
/// # Panics
///
/// Panics if `v1.len() < len` or `v2.len() < len` (C reads out of bounds).
#[must_use]
pub fn ff_scalarproduct_float_c(v1: &[f32], v2: &[f32], len: usize) -> f32 {
    let mut p = 0.0f32;
    for i in 0..len {
        p += v1[i] * v2[i];
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_dot_product() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [4.0f32, 5.0, 6.0];
        assert_eq!(ff_scalarproduct_float_c(&a, &b, 3), 32.0);
    }

    #[test]
    fn zero_length_returns_positive_zero() {
        assert_eq!(
            ff_scalarproduct_float_c(&[1.0], &[1.0], 0).to_bits(),
            0x0000_0000
        );
        assert_eq!(
            ff_scalarproduct_float_c(&[], &[], 0).to_bits(),
            0x0000_0000
        );
    }

    #[test]
    fn sequential_accumulation_is_left_to_right() {
        // 1.0 + 2^-24 + 2^-24: each add rounds back to 1.0 (ties-to-even),
        // so the sequential result is 1.0, not 1.0 + 2^-23.
        let a = [
            1.0f32,
            f32::from_bits(0x3380_0000), // 2^-24
            f32::from_bits(0x3380_0000),
        ];
        let b = [1.0f32; 3];
        assert_eq!(ff_scalarproduct_float_c(&a, &b, 3), 1.0);
        // The exact sum would be 1.0 + 2^-23:
        assert_eq!(
            1.0f32 + f32::from_bits(0x3380_0000) * 2.0,
            f32::from_bits(0x3f80_0001)
        );
    }

    #[test]
    fn self_dot_product_and_commutativity() {
        let a = [1.5f32, -2.25, 0.125];
        assert_eq!(
            ff_scalarproduct_float_c(&a, &a, 3),
            ff_scalarproduct_float_c(&a, &a, 3)
        );
        let b = [0.5f32, 4.0, -8.0];
        assert_eq!(
            ff_scalarproduct_float_c(&a, &b, 3),
            ff_scalarproduct_float_c(&b, &a, 3)
        );
    }

    #[test]
    fn negative_zero_input_returns_positive_zero() {
        let a = [-0.0f32; 4];
        assert_eq!(
            ff_scalarproduct_float_c(&a, &a, 4).to_bits(),
            0x0000_0000
        );
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn short_v1_panics() {
        let _ = ff_scalarproduct_float_c(&[1.0f32], &[1.0f32], 2);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn short_v2_panics() {
        let _ = ff_scalarproduct_float_c(&[1.0f32; 2], &[1.0f32], 2);
    }
}
