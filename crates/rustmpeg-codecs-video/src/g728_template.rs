//! G.728 / RealAudio 2.0 (28.8K) hybrid window filtering - literal port of
//! `libavcodec/g728_template.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`convolve`] - autocorrelation helper: `tgt[n] = dot(src, src - n, len)`
//!   for `n` descending, accumulated by [`ff_scalarproduct_float_c`].
//! * [`do_hybrid_window`] - hybrid window filtering (blocks 36 and 49 of the
//!   G.728 specification), with a caller-supplied `vector_fmul` kernel.
//!
//! # Instantiation
//!
//! Upstream this file is a *template*: it is `#include`d by
//! `libavcodec/g728dec.c` (G.728 decoder) and `libavcodec/ra288.c`
//! (RealAudio 2.0), which first define the buffer-size macros and `ATTEN`.
//! This module instantiates the **g728dec.c** values (`libavcodec/g728data.h`:
//! `LPC = 50`, `NFRSZ = 20`, `NONR = 35`, `ATTEN = 0.75f`). The ra288.c
//! instantiation (`36 / 40 / 35`, `ATTEN 0.5625`) lives in
//! `rustmpeg-codecs-audio::ra288`. The functions themselves are
//! instantiation-independent: the runtime `order` / `n` / `non_rec` only need
//! to fit the fixed stack buffers (see [`do_hybrid_window`]).
//!
//! # Mapping onto the local model
//!
//! C passes raw `float *` pointers. [`convolve`]'s `src` is a pointer into
//! the caller's `work` buffer and `src - n` reads *before* it; the Rust port
//! takes the whole backing buffer plus the element offset of the C `src`
//! pointer (`work[src ..]`), so every read is a checked slice index.
//! [`do_hybrid_window`] takes
//! `vector_fmul: fn(&mut [f32], &[f32], &[f32], usize)` - the same shape as
//! `rustmpeg_util::float_dsp::AVFloatDSPContext::vector_fmul` (the C path
//! installed by `avpriv_float_dsp_alloc`).
//!
//! All arithmetic is IEEE-754 binary32 with the C evaluation order:
//! sequential accumulation in [`ff_scalarproduct_float_c`],
//! `out2[i] * ATTEN + buffer1[i]` left-to-right, and the WNCF
//! `*out *= 257.0 / 256.0`. The C expression promotes to double because
//! `257.0 / 256.0` is a double literal, but the product is exact in double,
//! so the single rounding to f32 is identical to an f32 multiply. No FMA
//! contraction is assumed (FFmpeg bit-exact builds compile with
//! `-ffp-contract=off`; Rust/LLVM never contracts by default).
//!
//! # Documented limits
//!
//! * `LOCAL_ALIGNED(32, ...)` alignment of the C `work` array exists for SIMD
//!   `vector_fmul` kernels only; it has no effect on the results ported here.
//! * `av_assert2(order >= 0)` is a no-op in release builds (`ASSERT_LEVEL < 2`)
//!   and trivially true for `usize`.
//! * C does not bounds-check: `order` must be `<= MAX_BACKWARD_FILTER_ORDER`
//!   (the `buffer1` / `buffer2` stack arrays), and `order + n + non_rec` must
//!   be `<= FFALIGN(MAX_BACKWARD_FILTER_ORDER + MAX_BACKWARD_FILTER_LEN +
//!   MAX_BACKWARD_FILTER_NONREC, 16)` (the `work` array, 112 floats).
//!   `window` / `hist` must have at least `FFALIGN(order + n + non_rec, 16)`
//!   elements - the upstream tables are padded (`g728_wnr_r[FFALIGN(NSBSZ, 16)]`,
//!   `g728_wnrg_r[FFALIGN(NSBGSZ, 16)]`). Rust panics on violation where C
//!   would corrupt the stack.
//! * [`convolve`] requires `src >= n` and `src + len <= work.len()`; C reads
//!   `work[src - n .. src + len]` unchecked.
//!
//! # Traps
//!
//! * [`convolve`] writes `tgt[0..=n]` (n + 1 entries), but the C loop variable
//!   *shadows* the `n` parameter: the scalar product uses the *current* loop
//!   value, so `src - n` walks backwards as `n` decrements.
//! * [`do_hybrid_window`] calls `vector_fmul` with `FFALIGN(order + n +
//!   non_rec, 16)` - the *aligned* length, not `order + n + non_rec`; the
//!   tail of `work` (and of the caller's window/hist tables) participates in
//!   the multiplication.
//! * `out2` is read-modify-write (`out2[i] = out2[i] * ATTEN + buffer1[i]`)
//!   and `out[i]` is computed from the *updated* `out2[i]`.
//! * The WNCF multiply applies to `out[0]` only, after the whole loop.

// Literal port of C pointer arithmetic and C identifier spelling, so the
// pedantic lints below are inherent here (same convention as mpeg4videodsp.rs).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use rustmpeg_util::float_dsp::ff_scalarproduct_float_c;

/// `MAX_BACKWARD_FILTER_ORDER` (g728dec.c: `LPC`, synthesis filter order).
pub const MAX_BACKWARD_FILTER_ORDER: usize = 50;
/// `MAX_BACKWARD_FILTER_LEN` (g728dec.c: `NFRSZ`, frame size).
pub const MAX_BACKWARD_FILTER_LEN: usize = 20;
/// `MAX_BACKWARD_FILTER_NONREC` (g728dec.c: `NONR`, non-recursive samples).
pub const MAX_BACKWARD_FILTER_NONREC: usize = 35;
/// `ATTEN` (g728dec.c: `0.75f`).
pub const ATTEN: f32 = 0.75;

/// `FFALIGN(x, a)` for power-of-two `a` (libavutil/macros.h).
const fn ffalign(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

/// Length of the C `work` stack array:
/// `FFALIGN(MAX_BACKWARD_FILTER_ORDER + MAX_BACKWARD_FILTER_LEN +
/// MAX_BACKWARD_FILTER_NONREC, 16)` = 112.
const WORK_LEN: usize = ffalign(
    MAX_BACKWARD_FILTER_ORDER + MAX_BACKWARD_FILTER_LEN + MAX_BACKWARD_FILTER_NONREC,
    16,
);

/// `convolve()` (g728_template.c): `tgt[n] = dot(src, src - n, len)` for
/// `n` descending, where the C `src` pointer is `work[src ..]`.
///
/// The C loop is `for (; n >= 0; n--) tgt[n] = ff_scalarproduct_float_c(src,
/// src - n, len);` - the loop variable shadows the `n` parameter, so the
/// second operand of the dot product walks backwards through `work`.
///
/// # Panics
///
/// Panics if `tgt.len() < n + 1`, if `src < n`, or if
/// `src + len > work.len()` (C reads/writes out of bounds in these cases).
pub fn convolve(tgt: &mut [f32], work: &[f32], src: usize, len: usize, n: usize) {
    for k in (0..=n).rev() {
        tgt[k] = ff_scalarproduct_float_c(
            &work[src..src + len],
            &work[src - k..src - k + len],
            len,
        );
    }
}

/// `do_hybrid_window()` (g728_template.c): hybrid window filtering, see
/// blocks 36 and 49 of the G.728 specification.
///
/// * `order` - filter order (`LPCLG` = 10 or `LPC` = 50 at the g728dec.c
///   call sites).
/// * `n` - input length (`NUPDATE` = 4 or `NFRSZ` = 20).
/// * `non_rec` - number of non-recursive samples (`NONRLG` = 20 or `NONR` = 35).
/// * `out` - filter output (overwritten for `0..=order`, then `out[0]` is
///   multiplied by the white noise correcting factor `257.0 / 256.0`).
/// * `hist` - pointer to the input history of the filter.
/// * `out2` - pointer to the recursive part of the output (read-modify-write:
///   `out2[i] = out2[i] * ATTEN + buffer1[i]`).
/// * `window` - pointer to the windowing function table.
///
/// `vector_fmul` is called as `vector_fmul(work, window, hist,
/// FFALIGN(order + n + non_rec, 16))` with the *aligned* length.
///
/// # Panics
///
/// Panics if `order > MAX_BACKWARD_FILTER_ORDER`, if
/// `order + n + non_rec > WORK_LEN` (112), if `window` / `hist` are shorter
/// than `FFALIGN(order + n + non_rec, 16)`, or if `out` / `out2` are shorter
/// than `order + 1` (C corrupts the stack in these cases).
pub fn do_hybrid_window(
    vector_fmul: fn(&mut [f32], &[f32], &[f32], usize),
    order: usize,
    n: usize,
    non_rec: usize,
    out: &mut [f32],
    hist: &[f32],
    out2: &mut [f32],
    window: &[f32],
) {
    // C: float buffer1[MAX_BACKWARD_FILTER_ORDER + 1];
    let mut buffer1 = [0.0f32; MAX_BACKWARD_FILTER_ORDER + 1];
    let mut buffer2 = [0.0f32; MAX_BACKWARD_FILTER_ORDER + 1];
    // C: LOCAL_ALIGNED(32, float, work, [FFALIGN(...)]);
    let mut work = [0.0f32; WORK_LEN];

    let len = ffalign(order + n + non_rec, 16);
    vector_fmul(&mut work[..len], &window[..len], &hist[..len], len);

    // C: convolve(buffer1, work + order,     n,      order);
    convolve(&mut buffer1, &work, order, n, order);
    // C: convolve(buffer2, work + order + n, non_rec, order);
    convolve(&mut buffer2, &work, order + n, non_rec, order);

    for i in 0..=order {
        out2[i] = out2[i] * ATTEN + buffer1[i];
        out[i] = out2[i] + buffer2[i];
    }

    // Multiply by the white noise correcting factor (WNCF).
    out[0] *= 257.0 / 256.0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::fmt::Write as _;

    fn from_hex_bits(s: &str) -> Vec<f32> {
        (0..s.len())
            .step_by(8)
            .map(|i| f32::from_bits(u32::from_str_radix(&s[i..i + 8], 16).unwrap()))
            .collect()
    }

    fn to_hex_bits(v: &[f32]) -> String {
        let mut s = String::with_capacity(v.len() * 8);
        for &x in v {
            let _ = write!(s, "{:08x}", x.to_bits());
        }
        s
    }

    // `vector_fmul` wrapper that records the `len` it is called with.
    // Thread-local: the test harness runs tests in parallel and the
    // recorded length must not race across tests.
    thread_local! {
        static VMUL_LEN: Cell<usize> = const { Cell::new(usize::MAX) };
    }
    fn vmul_record(dst: &mut [f32], src0: &[f32], src1: &[f32], len: usize) {
        VMUL_LEN.with(|c| c.set(len));
        for i in 0..len {
            dst[i] = src0[i] * src1[i];
        }
    }

    /// Known answers from the gcc-compiled C oracle (`raw conv c=0`).
    #[test]
    fn g728_template_convolve_known_answers() {
        let work = from_hex_bits(
            "4188596cbc733ac540d6dd92bf25a0e33fb77908c218b8913ebf0d4ebd42c14f",
        );
        let mut tgt = [0.0f32; 4];
        convolve(&mut tgt, &work, 3, 4, 3);
        assert_eq!(
            to_hex_bits(&tgt),
            "44b68afcc2947d9b420b7bf7c385d38d"
        );

        let work = from_hex_bits(
            "be21bf7942ed2256c12f4ef741da92acbc4b0d0540eabcd2bf2f11233fd84e48c24956d13ef9a88ebd2f9d8f3df24124c01c48dd3ca1018ac36c403b43a3a740",
        );
        let mut tgt = [0.0f32; 5];
        convolve(&mut tgt, &work, 4, 4, 4);
        assert_eq!(
            to_hex_bits(&tgt),
            "42648908c0d3405e4354f5a8c2c918c74466dade"
        );
    }

    /// Edge cases: `n == 0` (one dot product), `len == 0` (zero result),
    /// zero input, and the panic behaviour that replaces C's UB.
    #[test]
    fn g728_template_convolve_edges() {
        // n == 0: tgt[0] = dot(src, src, len).
        let work = [1.0f32, 2.0, 3.0, 4.0];
        let mut tgt = [0.0f32; 1];
        convolve(&mut tgt, &work, 0, 4, 0);
        assert_eq!(tgt[0], 30.0); // 1+4+9+16

        // len == 0: the scalar product of empty slices is 0.0 (src >= n is
        // still required: the C pointer arithmetic src - n is unconditional).
        let mut tgt = [0.0f32; 3];
        convolve(&mut tgt, &work, 2, 0, 2);
        assert_eq!(tgt, [0.0; 3]);

        // Zero input stays zero (also for denormal inputs, which underflow).
        let work = [0.0f32; 8];
        let mut tgt = [0.0f32; 4];
        convolve(&mut tgt, &work, 3, 4, 3);
        assert_eq!(tgt, [0.0; 4]);

        // C reads work[src - n ..] unchecked; Rust panics.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tgt = [0.0f32; 1];
            let work = [1.0f32; 8];
            convolve(&mut tgt, &work, 0, 4, 1); // src < n
        }));
        assert!(r.is_err(), "src < n must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tgt = [0.0f32; 1];
            let work = [1.0f32; 8];
            convolve(&mut tgt, &work, 0, 9, 0); // src + len > work.len()
        }));
        assert!(r.is_err(), "src + len beyond work must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tgt = [0.0f32; 1];
            let work = [1.0f32; 8];
            convolve(&mut tgt, &work, 0, 1, 1); // tgt too short for n + 1
        }));
        assert!(r.is_err(), "short tgt must panic");
    }

    /// Known answers from the gcc-compiled C oracle (`raw dhw c=6`, the
    /// LCG-filled order=2 shape, and `raw dhw c=7`, the all-zero shape).
    #[test]
    fn g728_template_do_hybrid_window_known_answers() {
        let window = from_hex_bits(
            "3ca0bdbac34ea82b43e985f0be634b9942acf0f6c104d21741df244cbc440f25408e3972bf54da433fd19de8c220eef13e86732ebd2bccaf3db0eec4c07f96fd",
        );
        let hist = from_hex_bits(
            "3c9aba2ac31af55b438652e0be17f349428f6a66c103e0474190463cbc202fd540a41fe2bf0459733f9e84d8c258b8a13e8fb69ebd226cdf3dae0ab4c05839ad",
        );
        // The C oracle sentinel-initializes out/out2 (out2 is read-modify-write,
        // so its initial value participates in the result).
        let sentinel = f32::from_bits(0x1234_5678);
        let mut out = [sentinel; 3];
        let mut out2 = [sentinel; 3];
        do_hybrid_window(vmul_record, 2, 2, 2, &mut out, &hist, &mut out2, &window);
        assert_eq!(to_hex_bits(&out), "506c145a4f6f84104e397d39");
        assert_eq!(to_hex_bits(&out2), "506a96824f6f7d964489a89e");

        // All-zero tables: work is zero, so out2[i] = sentinel * ATTEN and
        // out[0] additionally gets the WNCF multiply.
        let window = [0.0f32; 16];
        let hist = [0.0f32; 16];
        let mut out = [sentinel; 3];
        let mut out2 = [sentinel; 3];
        do_hybrid_window(vmul_record, 2, 2, 2, &mut out, &hist, &mut out2, &window);
        assert_eq!(
            to_hex_bits(&out),
            "1207c81b120740da120740da"
        );
        assert_eq!(
            to_hex_bits(&out2),
            "120740da120740da120740da"
        );
    }

    /// Edge cases: zero sizes, the aligned `vector_fmul` length, and the
    /// panic behaviour that replaces C's UB.
    #[test]
    fn g728_template_do_hybrid_window_edges() {
        // order = n = non_rec = 0: vector_fmul is called with len 0, the
        // convolves produce 0.0, and only out[0] / out2[0] are touched.
        let window = [1.0f32; 16];
        let hist = [1.0f32; 16];
        let mut out = [f32::from_bits(0x1234_5678); 2];
        let mut out2 = [f32::from_bits(0x1234_5678); 2];
        do_hybrid_window(vmul_record, 0, 0, 0, &mut out, &hist, &mut out2, &window);
        assert_eq!(VMUL_LEN.with(Cell::get), 0);
        assert_eq!(out[1].to_bits(), 0x1234_5678, "out[1] must stay untouched");
        assert_eq!(out2[1].to_bits(), 0x1234_5678, "out2[1] must stay untouched");

        // The aligned length: FFALIGN(10 + 4 + 20, 16) = 48, not 34.
        let window = [1.0f32; 48];
        let hist = [1.0f32; 48];
        let mut out = [0.0f32; 11];
        let mut out2 = [0.0f32; 11];
        do_hybrid_window(vmul_record, 10, 4, 20, &mut out, &hist, &mut out2, &window);
        assert_eq!(VMUL_LEN.with(Cell::get), 48);
        // window == hist == 1 -> work[i] = 1, buffer1[i] = sum of 4 ones = 4,
        // buffer2[i] = sum of 20 ones = 20, out2[i] = 0 * 0.75 + 4 = 4.
        assert_eq!(out2, [4.0f32; 11]);
        // out[0] = (4 + 20) * 257/256, out[i>0] = 4 + 20 = 24.
        assert_eq!(out[0], 24.0 * (257.0 / 256.0));
        assert_eq!(out[1..], [24.0f32; 10]);

        // C corrupts the stack when the buffers are too small; Rust panics.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let window = [1.0f32; 16];
            let hist = [1.0f32; 16];
            let mut out = [0.0f32; 1];
            let mut out2 = [0.0f32; 1];
            do_hybrid_window(vmul_record, 2, 2, 2, &mut out, &hist, &mut out2, &window);
        }));
        assert!(r.is_err(), "short out/out2 must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let window = [1.0f32; 15]; // FFALIGN(2+2+2, 16) = 16
            let hist = [1.0f32; 16];
            let mut out = [0.0f32; 3];
            let mut out2 = [0.0f32; 3];
            do_hybrid_window(vmul_record, 2, 2, 2, &mut out, &hist, &mut out2, &window);
        }));
        assert!(r.is_err(), "short window must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let window = [1.0f32; 16];
            let hist = [1.0f32; 15];
            let mut out = [0.0f32; 3];
            let mut out2 = [0.0f32; 3];
            do_hybrid_window(vmul_record, 2, 2, 2, &mut out, &hist, &mut out2, &window);
        }));
        assert!(r.is_err(), "short hist must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let window = [1.0f32; 16];
            let hist = [1.0f32; 16];
            let mut out = [0.0f32; 52]; // order 51 > MAX_BACKWARD_FILTER_ORDER
            let mut out2 = [0.0f32; 52];
            do_hybrid_window(vmul_record, 51, 0, 0, &mut out, &hist, &mut out2, &window);
        }));
        assert!(r.is_err(), "order > MAX_BACKWARD_FILTER_ORDER must panic");
    }
}
