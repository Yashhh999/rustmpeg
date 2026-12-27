//! Vorbis DSP - literal port of `libavcodec/vorbisdsp.c` +
//! `libavcodec/vorbisdsp.h` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`vorbis_inverse_coupling_c`] - the Vorbis square-polar inverse
//!   coupling kernel, the only function in the C file (the C fallback
//!   installed in [`VorbisDSPContext::vorbis_inverse_coupling`]).
//! * [`VorbisDSPContext`] with the one C function pointer and
//!   [`ff_vorbisdsp_init`].
//!
//! # Mapping onto the local model
//!
//! C passes raw `float *mag` / `float *ang` pointers and a
//! `ptrdiff_t blocksize`. The Rust kernel takes `mag: &mut [f32]`,
//! `ang: &mut [f32]` and `blocksize: isize` and processes
//! `mag[0..blocksize]` / `ang[0..blocksize]`. The two slices must be
//! distinct: the Vorbis decoder always passes two different channels'
//! residue vectors (`vorbisdec.c` `apply_coupling`), and Rust's borrow
//! checker enforces exactly that. (The C reference happens to be
//! aliasing-safe - it skips the `mag[i]` store in the two `angi > 0`
//! branches - but `mag == ang` is not a supported use.)
//!
//! The arithmetic is IEEE-754 binary32 add/sub only (no multiply, hence no
//! FMA-contraction hazard). Rust never reassociates or contracts float
//! operations, and the comparisons `magi > 0.0` / `angi > 0.0` have the
//! same semantics as C: false for NaN (any payload) and for both signed
//! zeros. The loads happen before any store, exactly like the C
//! declaration order `float angi = ang[i], magi = mag[i];`.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_vorbisdsp_init_{aarch64,arm,ppc,riscv,x86}`
//!   overrides are not ported (SIMD kernels belong to `rustmpeg-simd`,
//!   which ships `vorbisdsp::{vorbis_inverse_coupling, ...}` with the
//!   runtime dispatch). [`ff_vorbisdsp_init`] installs the C reference
//!   function only, exactly like the C file does before the arch hook.
//! * C does not bounds-check; Rust panics if `mag` / `ang` is shorter than
//!   `blocksize`.
//! * `blocksize <= 0` processes nothing (the C loop condition fails
//!   immediately).
//! * The header's alignment contract ("assume len is a multiple of 4, and
//!   arrays are 16-byte aligned") is a SIMD-only concern: the scalar C
//!   kernel (and therefore this port) performs plain element accesses, so
//!   any length and any alignment is fine.
//!
//! # Traps
//!
//! * The two `angi <= 0` branches **copy** `ang[i] = magi` instead of
//!   computing `magi + 0`. They differ exactly when `magi` is `-0.0`:
//!   the copy preserves `-0.0` while `magi + 0.0` would give `+0.0`.
//!   Upstream's SSE asm (`libavcodec/x86/vorbisdsp.asm`) computes
//!   `ang = m + 0` and therefore diverges from the C reference on `-0.0`
//!   inputs (checkasm's `float_near_abs_eps` cannot see it because
//!   `-0.0 == +0.0`). This port follows the C reference bit-exactly.
//! * `magi > 0.0` / `angi > 0.0` are false for NaN and for `-0.0`, so
//!   NaN and `-0.0` always take the `else` branches.
//! * `magi - angi` / `magi + angi` can overflow to `±inf` or cancel to
//!   `+0.0` (round-to-nearest). NaN payload propagation is not part of
//!   the portable contract (the C reference's own payloads differ
//!   between compilers); signed zero, infinities and NaN-vs-finite are
//!   bit-exact.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

/// `vorbis_inverse_coupling`: `void (*)(float *mag, float *ang,
/// ptrdiff_t blocksize)`.
pub type VorbisInverseCouplingFunc = fn(&mut [f32], &mut [f32], isize);

/// `VorbisDSPContext` (`vorbisdsp.h`).
#[derive(Clone, Copy)]
pub struct VorbisDSPContext {
    /// square-polar inverse coupling.
    pub vorbis_inverse_coupling: VorbisInverseCouplingFunc,
}

impl Default for VorbisDSPContext {
    fn default() -> Self {
        let mut c = Self {
            vorbis_inverse_coupling: vorbis_inverse_coupling_c,
        };
        ff_vorbisdsp_init(&mut c);
        c
    }
}

/// `ff_vorbisdsp_init` (C paths only).
pub fn ff_vorbisdsp_init(dsp: &mut VorbisDSPContext) {
    dsp.vorbis_inverse_coupling = vorbis_inverse_coupling_c;
}

/// `vorbis_inverse_coupling_c` - Vorbis square-polar inverse coupling.
///
/// Requires `mag.len() >= blocksize` and `ang.len() >= blocksize`
/// (panics otherwise; C would read/write out of bounds).
pub fn vorbis_inverse_coupling_c(mag: &mut [f32], ang: &mut [f32], blocksize: isize) {
    for i in 0..blocksize {
        let i = i as usize;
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

/// Unit tests: hand-computed known-answer vectors, the signed-zero trap,
/// NaN/Inf behaviour, and the context wiring. The full differential
/// oracle lives in `tests/oracle_video_vorbisdsp.rs`.
#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-computed: all four sign combinations of (magi > 0, angi > 0).
    #[test]
    fn known_answer_all_four_branches() {
        // i=0: magi= 1 > 0, angi= 0.5 > 0 -> ang = 1 - 0.5 = 0.5
        // i=1: magi= 1 > 0, angi=-0.5    -> ang = 1, mag = 1 + (-0.5) = 0.5
        // i=2: magi=-1,     angi= 0.5 > 0 -> ang = -1 + 0.5 = -0.5
        // i=3: magi=-1,     angi=-0.5    -> ang = -1, mag = -1 - (-0.5) = -0.5
        let mut mag = [1.0_f32, 1.0, -1.0, -1.0];
        let mut ang = [0.5_f32, -0.5, 0.5, -0.5];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 4);
        assert_eq!(mag, [1.0_f32, 0.5, -1.0, -0.5]);
        assert_eq!(ang, [0.5_f32, 1.0, -0.5, -1.0]);
    }

    /// The signed-zero trap: the `angi <= 0` branches *copy* `magi`, so a
    /// `-0.0` magnitude stays `-0.0` in `ang` (the upstream SSE asm would
    /// produce `+0.0` there). `mag = magi - angi` with both `-0.0` gives
    /// `+0.0` (round-to-nearest).
    #[test]
    fn minus_zero_trap() {
        let mut mag = [-0.0_f32];
        let mut ang = [-0.0_f32];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(ang[0].to_bits(), 0x8000_0000, "ang must stay -0.0");
        assert_eq!(mag[0].to_bits(), 0x0000_0000, "mag must become +0.0");

        // magi = -0.0, angi = +0.5: angi > 0 branch -> ang = -0.0 + 0.5 = 0.5.
        let mut mag = [-0.0_f32];
        let mut ang = [0.5_f32];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(ang[0], 0.5);
        assert_eq!(mag[0].to_bits(), 0x8000_0000, "mag untouched");

        // magi = +0.0, angi = -0.0: both comparisons false -> ang = +0.0
        // (copy), mag = +0.0 - (-0.0) = +0.0.
        let mut mag = [0.0_f32];
        let mut ang = [-0.0_f32];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(ang[0].to_bits(), 0x0000_0000);
        assert_eq!(mag[0].to_bits(), 0x0000_0000);
    }

    /// NaN comparisons are false, so NaN always takes the `else` branches.
    #[test]
    fn nan_handling() {
        // magi = NaN, angi = 1.0: magi > 0 false, angi > 0 true ->
        // ang = NaN + 1.0 = NaN, mag untouched.
        let mut mag = [f32::NAN];
        let mut ang = [1.0_f32];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert!(ang[0].is_nan());
        assert!(mag[0].is_nan());

        // magi = 1.0, angi = NaN: angi > 0 false -> ang = 1.0 (copy),
        // mag = 1.0 + NaN = NaN.
        let mut mag = [1.0_f32];
        let mut ang = [f32::NAN];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(ang[0], 1.0);
        assert!(mag[0].is_nan());
    }

    /// Infinities: `inf + (-inf)` and `inf - inf` are NaN. Note the kernel
    /// can never *produce* an infinity from finite inputs: every branch
    /// result is bounded by `max(|magi|, |angi|)`.
    #[test]
    fn inf_nan() {
        // magi = +inf > 0, angi = -inf: ang = +inf (copy),
        // mag = inf + (-inf) = NaN.
        let mut mag = [f32::INFINITY];
        let mut ang = [f32::NEG_INFINITY];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(ang[0], f32::INFINITY);
        assert!(mag[0].is_nan());

        // magi = +inf, angi = +inf: ang = inf - inf = NaN, mag = +inf.
        let mut mag = [f32::INFINITY];
        let mut ang = [f32::INFINITY];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert!(ang[0].is_nan());
        assert_eq!(mag[0], f32::INFINITY);

        // magi = -inf, angi = +inf: ang = -inf + inf = NaN, mag = -inf.
        let mut mag = [f32::NEG_INFINITY];
        let mut ang = [f32::INFINITY];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert!(ang[0].is_nan());
        assert_eq!(mag[0], f32::NEG_INFINITY);

        // magi = -inf, angi = -inf: ang = -inf (copy),
        // mag = -inf - (-inf) = NaN.
        let mut mag = [f32::NEG_INFINITY];
        let mut ang = [f32::NEG_INFINITY];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(ang[0], f32::NEG_INFINITY);
        assert!(mag[0].is_nan());
    }

    /// Cancellation to `+0.0` (round-to-nearest): `x + (-x)` and `x - x`.
    #[test]
    fn cancellation_to_plus_zero() {
        let mut mag = [1.0_f32];
        let mut ang = [-1.0_f32];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(mag[0].to_bits(), 0x0000_0000);

        let mut mag = [-1.0_f32];
        let mut ang = [1.0_f32];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(ang[0].to_bits(), 0x0000_0000);

        let mut mag = [-1.0_f32];
        let mut ang = [-1.0_f32];
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 1);
        assert_eq!(mag[0].to_bits(), 0x0000_0000);
    }

    /// `blocksize <= 0` writes nothing; short slices panic (C UB).
    #[test]
    fn zero_and_negative_blocksize() {
        let mut mag = [1.0_f32, 2.0, 3.0];
        let mut ang = [4.0_f32, 5.0, 6.0];
        let before_m = mag;
        let before_a = ang;
        vorbis_inverse_coupling_c(&mut mag, &mut ang, 0);
        vorbis_inverse_coupling_c(&mut mag, &mut ang, -3);
        assert_eq!(mag, before_m);
        assert_eq!(ang, before_a);
    }

    #[test]
    fn short_slices_panic() {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut mag = [0.0_f32; 1];
            let mut ang = [0.0_f32; 4];
            vorbis_inverse_coupling_c(&mut mag, &mut ang, 2);
        }));
        assert!(r.is_err(), "short mag must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut mag = [0.0_f32; 4];
            let mut ang = [0.0_f32; 1];
            vorbis_inverse_coupling_c(&mut mag, &mut ang, 2);
        }));
        assert!(r.is_err(), "short ang must panic");
    }

    /// `ff_vorbisdsp_init` / `Default` install the C reference path.
    #[test]
    fn context_installs_c_path() {
        // i=0: magi= 1 > 0, angi= 0.5 > 0 -> ang = 0.5, mag = 1
        // i=1: magi=-2,     angi= 0.25 > 0 -> ang = -2 + 0.25 = -1.75
        let mut ctx = VorbisDSPContext {
            vorbis_inverse_coupling: |_, _, _| {},
        };
        ff_vorbisdsp_init(&mut ctx);
        let mut mag = [1.0_f32, -2.0];
        let mut ang = [0.5_f32, 0.25];
        (ctx.vorbis_inverse_coupling)(&mut mag, &mut ang, 2);
        assert_eq!(mag, [1.0_f32, -2.0]);
        assert_eq!(ang, [0.5_f32, -1.75]);

        let d = VorbisDSPContext::default();
        let mut mag = [1.0_f32, -2.0];
        let mut ang = [0.5_f32, 0.25];
        (d.vorbis_inverse_coupling)(&mut mag, &mut ang, 2);
        assert_eq!(mag, [1.0_f32, -2.0]);
        assert_eq!(ang, [0.5_f32, -1.75]);
    }
}
