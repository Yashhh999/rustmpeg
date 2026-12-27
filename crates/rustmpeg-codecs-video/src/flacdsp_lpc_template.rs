//! FLAC LPC *encode* DSP - literal port of `libavcodec/flacdsp_lpc_template.c`
//! (FFmpeg release/9.1), the template that `libavcodec/flacencdsp.c`
//! instantiates twice (`SAMPLE_SIZE` 16 and 32) and installs as
//! `FLACEncDSPContext.lpc16_encode` / `lpc32_encode` via
//! `ff_flacencdsp_init`.
//!
//! # Coverage
//!
//! * [`lpc_encode_unrolled_16`] / [`lpc_encode_unrolled_32`] - the
//!   `static av_always_inline FUNC(lpc_encode_unrolled)` kernel, including
//!   the runtime `big` flag that selects the order 9..=32 / 1..=8
//!   `av_fallthrough` switch chains.
//! * [`flac_lpc_encode_c_16`] / [`flac_lpc_encode_c_32`] -
//!   `FUNC(flac_lpc_encode_c)`, the production entry points.
//! * [`flac_lpc_encode_small_c_16`] / [`flac_lpc_encode_small_c_32`] - the
//!   `#if CONFIG_SMALL` generic-loop build variant. `CONFIG_SMALL` is 0 in
//!   every normal build, so upstream this is dead code; it is ported for
//!   completeness and cross-checked against the production path in tests.
//! * [`need_len`] - the exact buffer-size contract (see below).
//!
//! # Arithmetic (bit-exact)
//!
//! * `SAMPLE_SIZE == 16`: `sum_type` is `int32_t`, `MUL(a, b)` is the
//!   wrapping `int` product, `CLIP(x)` is the identity.
//! * `SAMPLE_SIZE == 32`: `sum_type` is `int64_t`,
//!   `MUL64(a, b)` is `(int64_t)a * (int64_t)b` (a 32x32 -> 64 product
//!   never overflows), `CLIP(x)` is `av_clipl_int32` (saturating i64 -> i32,
//!   transcribed verbatim from `libavutil/common.h`).
//! * Every C `int` operation that can overflow uses `wrapping_*` (the C
//!   source relies on two's-complement wrap; the oracle harness is
//!   compiled with `gcc -fwrapv`).
//! * `p0 >> shift` / `p1 >> shift` are arithmetic shifts. C leaves an
//!   oversized shift count undefined; compiled C on x86 masks it, and the
//!   port uses `wrapping_shr`, which masks identically (5 bits for `i32`,
//!   6 for `i64`). Valid FLAC shifts are 0..=15.
//! * `res[i] = smp[i] - CLIP(...)` uses `wrapping_sub` (the C `int`
//!   subtraction wraps; the FLAC encoder guards the residual range
//!   separately in `lpc_encode_with_residual_limit`).
//!
//! # The unrolled switch
//!
//! `LPC1(x)` is `{ c = coefs[x-1]; p0 += MUL(c, s); s = smp[i-x+1];
//! p1 += MUL(c, s); }`. The C `switch (order)` with `av_fallthrough`
//! executes `LPC1(order)`, `LPC1(order-1)`, ..., `LPC1(1)`; the port
//! reproduces the same fallthrough structure with the `lpc1_seq!` macro so
//! the Rust reads like the C. (Any execution order would be bit-identical
//! because wrapping integer addition is commutative and associative, but
//! the literal structure is kept for reviewability.)
//!
//! # Bounds contract (C has none)
//!
//! The C kernel indexes raw pointers. Its exact access pattern is:
//!
//! * warm-up loop: `res[0..order] = smp[0..order]` (unconditional, even
//!   when `order > len`);
//! * main loop `i = order, order+2, ... < len`: reads
//!   `smp[i-order ..= i+1]`, writes `res[i]` and `res[i+1]`.
//!
//! [`need_len`] computes the exact number of elements touched: `order`
//! when `len <= order`, else `last_i + 2` where
//! `last_i = order + 2*floor((len-1-order)/2)`. When `len - order` is odd
//! the kernel writes `res[len]` and reads `smp[len]` - one past the
//! logical end. Upstream callers rely on this: `FlacSubframe.residual` is
//! `int32_t[FLAC_MAX_BLOCKSIZE+11]` precisely to absorb the extra write
//! (the value is never read back), and the extra `smp[len]` read is a
//! benign out-of-logical-bounds read in C. The Rust port requires both
//! slices to hold [`need_len`] elements and panics otherwise (C would be
//! undefined behaviour). `coefs` must hold `order` elements exactly when
//! the selected switch arm runs (orders 1..=32); for `order == 0` or
//! `order > 32` no switch arm matches and `coefs` is never read.
//!
//! # Documented limits
//!
//! * The x86 SIMD overrides of `ff_flacencdsp_init_x86` are not ported
//!   (SIMD kernels belong to `rustmpeg-simd`); the C paths here are the
//!   bit-exact reference.
//! * `CONFIG_SMALL` is hardcoded to the production `0` dispatch; the
//!   `CONFIG_SMALL=1` variant is exposed separately (see above).
//! * The crate forbids `unsafe_code`; the port is entirely safe Rust and
//!   replaces C's undefined behaviour (out-of-bounds indexing, oversized
//!   shifts, signed overflow) with panics / documented wrapping.
//!
//! # Traps
//!
//! * The odd-length tail (`len - order` odd) writes/reads index `len`
//!   (see above) - callers must pad `res` AND `smp` by one element in that
//!   case, exactly like the C caller's `+11` residual padding.
//! * The warm-up loop runs `order` times even when `order > len`; the
//!   buffers must hold `order` elements in that case.
//! * `big == true` with `order < 9` (or `big == false` with `order > 8`,
//!   or any `order > 32` / `order == 0`) matches no switch case: the
//!   prediction is zero and the kernel degenerates to a plain copy. The
//!   dispatcher only ever selects `big == false` for orders 1..=8 and
//!   `big == true` otherwise, but the unrolled kernels are public and
//!   honour the flag literally.
//! * FLAC fixed predictors are LPC with `shift == 0` and binomial
//!   coefficients in descending order (`{1}`, `{2,-1}`, `{3,-3,1}`,
//!   `{4,-6,4,-1}`); the kernel handles them unchanged.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

/// `av_clipl_int32(a)` (`libavutil/common.h`), verbatim transcription of
///
/// ```c
/// static av_always_inline av_const int32_t av_clipl_int32_c(int64_t a)
/// {
///     if ((a+UINT64_C(0x80000000)) & ~UINT64_C(0xFFFFFFFF)) return (int32_t)((a>>63) ^ 0x7FFFFFFF);
///     else                                                  return (int32_t)a;
/// }
/// ```
#[inline]
fn av_clipl_int32(a: i64) -> i32 {
    if (a as u64).wrapping_add(0x8000_0000) & !0xFFFF_FFFFu64 != 0 {
        ((a >> 63) ^ 0x7FFF_FFFF) as i32
    } else {
        a as i32
    }
}

/// Elements touched by the 2-at-a-time main loop alone: 0 when it does not
/// run (`len <= order`), else `last_i + 2` with
/// `last_i = order + 2*floor((len-1-order)/2)`. This is the exact need of
/// the raw [`lpc_encode_unrolled_16`] / [`lpc_encode_unrolled_32`] kernels,
/// which do not perform the warm-up copy.
const fn need_len_loop(len: usize, order: usize) -> usize {
    if len <= order {
        0
    } else {
        order + ((len - 1 - order) / 2) * 2 + 2
    }
}

/// Exact number of `i32` elements the C kernel touches for `len` / `order`
/// (see the module docs for the access pattern): the warm-up copy needs
/// `order` elements, the main loop [`need_len_loop`]. Callers sizing
/// buffers for the odd-length tail need this to add the one-element
/// padding.
#[must_use]
pub const fn need_len(len: usize, order: usize) -> usize {
    let loop_need = need_len_loop(len, order);
    if order > loop_need {
        order
    } else {
        loop_need
    }
}

/// `coefs` elements read by the unrolled kernel: `order` exactly when the
/// main loop runs AND the selected `switch` arm matches (orders 1..=8 with
/// `big == false`, 9..=32 with `big == true`); 0 otherwise - C never reads
/// `coefs` in those cases.
fn coefs_need(len: usize, order: usize, big: bool) -> usize {
    if len > order
        && ((big && (9..=32).contains(&order)) || (!big && (1..=8).contains(&order)))
    {
        order
    } else {
        0
    }
}

/// Expand `$step(n); $step(n-1); ...; $step(1);` - the C `switch`
/// `av_fallthrough` unrolling of `LPC1`. One rule per literal so the
/// recursion terminates.
macro_rules! lpc1_seq {
    ($step:ident, 32) => { $step(32); lpc1_seq!($step, 31); };
    ($step:ident, 31) => { $step(31); lpc1_seq!($step, 30); };
    ($step:ident, 30) => { $step(30); lpc1_seq!($step, 29); };
    ($step:ident, 29) => { $step(29); lpc1_seq!($step, 28); };
    ($step:ident, 28) => { $step(28); lpc1_seq!($step, 27); };
    ($step:ident, 27) => { $step(27); lpc1_seq!($step, 26); };
    ($step:ident, 26) => { $step(26); lpc1_seq!($step, 25); };
    ($step:ident, 25) => { $step(25); lpc1_seq!($step, 24); };
    ($step:ident, 24) => { $step(24); lpc1_seq!($step, 23); };
    ($step:ident, 23) => { $step(23); lpc1_seq!($step, 22); };
    ($step:ident, 22) => { $step(22); lpc1_seq!($step, 21); };
    ($step:ident, 21) => { $step(21); lpc1_seq!($step, 20); };
    ($step:ident, 20) => { $step(20); lpc1_seq!($step, 19); };
    ($step:ident, 19) => { $step(19); lpc1_seq!($step, 18); };
    ($step:ident, 18) => { $step(18); lpc1_seq!($step, 17); };
    ($step:ident, 17) => { $step(17); lpc1_seq!($step, 16); };
    ($step:ident, 16) => { $step(16); lpc1_seq!($step, 15); };
    ($step:ident, 15) => { $step(15); lpc1_seq!($step, 14); };
    ($step:ident, 14) => { $step(14); lpc1_seq!($step, 13); };
    ($step:ident, 13) => { $step(13); lpc1_seq!($step, 12); };
    ($step:ident, 12) => { $step(12); lpc1_seq!($step, 11); };
    ($step:ident, 11) => { $step(11); lpc1_seq!($step, 10); };
    ($step:ident, 10) => { $step(10); lpc1_seq!($step, 9); };
    ($step:ident,  9) => { $step( 9); lpc1_seq!($step, 8); };
    ($step:ident,  8) => { $step( 8); lpc1_seq!($step, 7); };
    ($step:ident,  7) => { $step( 7); lpc1_seq!($step, 6); };
    ($step:ident,  6) => { $step( 6); lpc1_seq!($step, 5); };
    ($step:ident,  5) => { $step( 5); lpc1_seq!($step, 4); };
    ($step:ident,  4) => { $step( 4); lpc1_seq!($step, 3); };
    ($step:ident,  3) => { $step( 3); lpc1_seq!($step, 2); };
    ($step:ident,  2) => { $step( 2); lpc1_seq!($step, 1); };
    ($step:ident,  1) => { $step( 1); };
}

/// Instantiate the C template for one `SAMPLE_SIZE`.
///
/// `$mul` is `MUL(a, b)` / `MUL64(a, b)`, `$clip` is `CLIP(x)`.
macro_rules! flac_lpc_encode_template {
    ($unrolled:ident, $dispatch:ident, $small:ident, $sum:ty, $mul:expr, $clip:expr) => {
        /// `FUNC(lpc_encode_unrolled)` - the unrolled
        /// two-samples-per-iteration LPC residual kernel
        /// (`static av_always_inline` in C).
        ///
        /// `big` selects the C `switch (order)` chain: `true` = orders
        /// 9..=32, `false` = orders 1..=8. Any other order matches no case
        /// and degenerates to a plain copy (zero prediction), exactly like
        /// C.
        ///
        /// Like the C function, this kernel does **not** perform the
        /// warm-up copy: `res[0..order]` must already hold `smp[0..order]`
        /// (the dispatcher [`$dispatch`] does this). It only writes
        /// `res[order..]` / reads `smp[..]`.
        ///
        /// # Panics
        ///
        /// Panics if `res` / `smp` hold fewer than [`need_len_loop`]
        /// elements, or if `coefs` holds fewer than `order` elements when
        /// the main loop runs and the selected switch arm matches (orders
        /// 1..=32). C would read/write out of bounds; see the module docs
        /// for the exact access pattern.
        pub fn $unrolled(
            res: &mut [i32],
            smp: &[i32],
            len: usize,
            order: usize,
            coefs: &[i32],
            shift: u32,
            big: bool,
        ) {
            let need = need_len_loop(len, order);
            assert!(
                res.len() >= need,
                "{}: res has {} elements but the C kernel writes up to index {} (len={len}, order={order})",
                stringify!($unrolled),
                res.len(),
                need
            );
            assert!(
                smp.len() >= need,
                "{}: smp has {} elements but the C kernel reads up to index {} (len={len}, order={order})",
                stringify!($unrolled),
                smp.len(),
                need
            );
            let coefs_need_n = coefs_need(len, order, big);
            assert!(
                coefs.len() >= coefs_need_n,
                "{}: coefs has {} elements but the C kernel reads {} (len={len}, order={order}, big={big})",
                stringify!($unrolled),
                coefs.len(),
                coefs_need_n
            );

            let mul = $mul;
            let clip = $clip;

            for i in (order..len).step_by(2) {
                let mut s = smp[i - order];
                let mut p0: $sum = 0;
                let mut p1: $sum = 0;
                // LPC1(x), literal:
                //   int c = coefs[(x)-1];
                //   p0 += MUL(c, s);
                //   s     = smp[i-(x)+1];
                //   p1 += MUL(c, s);
                let mut step = |x: usize| {
                    let c = coefs[x - 1];
                    p0 = p0.wrapping_add(mul(c, s));
                    s = smp[i - x + 1];
                    p1 = p1.wrapping_add(mul(c, s));
                };
                if big {
                    match order {
                        32 => { lpc1_seq!(step, 32); }
                        31 => { lpc1_seq!(step, 31); }
                        30 => { lpc1_seq!(step, 30); }
                        29 => { lpc1_seq!(step, 29); }
                        28 => { lpc1_seq!(step, 28); }
                        27 => { lpc1_seq!(step, 27); }
                        26 => { lpc1_seq!(step, 26); }
                        25 => { lpc1_seq!(step, 25); }
                        24 => { lpc1_seq!(step, 24); }
                        23 => { lpc1_seq!(step, 23); }
                        22 => { lpc1_seq!(step, 22); }
                        21 => { lpc1_seq!(step, 21); }
                        20 => { lpc1_seq!(step, 20); }
                        19 => { lpc1_seq!(step, 19); }
                        18 => { lpc1_seq!(step, 18); }
                        17 => { lpc1_seq!(step, 17); }
                        16 => { lpc1_seq!(step, 16); }
                        15 => { lpc1_seq!(step, 15); }
                        14 => { lpc1_seq!(step, 14); }
                        13 => { lpc1_seq!(step, 13); }
                        12 => { lpc1_seq!(step, 12); }
                        11 => { lpc1_seq!(step, 11); }
                        10 => { lpc1_seq!(step, 10); }
                        9 => { lpc1_seq!(step, 9); }
                        _ => {}
                    }
                } else {
                    match order {
                        8 => { lpc1_seq!(step, 8); }
                        7 => { lpc1_seq!(step, 7); }
                        6 => { lpc1_seq!(step, 6); }
                        5 => { lpc1_seq!(step, 5); }
                        4 => { lpc1_seq!(step, 4); }
                        3 => { lpc1_seq!(step, 3); }
                        2 => { lpc1_seq!(step, 2); }
                        1 => { lpc1_seq!(step, 1); }
                        _ => {}
                    }
                }
                res[i] = smp[i].wrapping_sub(clip(p0.wrapping_shr(shift)));
                res[i + 1] = smp[i + 1].wrapping_sub(clip(p1.wrapping_shr(shift)));
            }
        }

        /// `FUNC(flac_lpc_encode_c)` - production entry point
        /// (`FLACEncDSPContext.lpc16_encode` / `lpc32_encode`).
        ///
        /// Copies the `order` warm-up samples, then dispatches to
        /// [`$unrolled`] exactly like the C `switch (order)`: orders 1..=8
        /// with `big = false`, everything else (including 0 and > 32) with
        /// `big = true`.
        ///
        /// # Panics
        ///
        /// Panics if `res` / `smp` hold fewer than [`need_len`] elements,
        /// or if `coefs` holds fewer than `order` elements when the main
        /// loop runs and the selected switch arm matches (orders 1..=32).
        /// See the module docs for the exact access pattern.
        pub fn $dispatch(
            res: &mut [i32],
            smp: &[i32],
            len: usize,
            order: usize,
            coefs: &[i32],
            shift: u32,
        ) {
            let need = need_len(len, order);
            assert!(
                res.len() >= need,
                "{}: res has {} elements but the C kernel writes up to index {} (len={len}, order={order})",
                stringify!($dispatch),
                res.len(),
                need
            );
            assert!(
                smp.len() >= need,
                "{}: smp has {} elements but the C kernel reads up to index {} (len={len}, order={order})",
                stringify!($dispatch),
                smp.len(),
                need
            );
            // C: for (i = 0; i < order; i++) res[i] = smp[i];
            res[..order].copy_from_slice(&smp[..order]);
            // C: switch (order) { case 1..8: unrolled(..., 0); default: unrolled(..., 1); }
            match order {
                1 => $unrolled(res, smp, len, 1, coefs, shift, false),
                2 => $unrolled(res, smp, len, 2, coefs, shift, false),
                3 => $unrolled(res, smp, len, 3, coefs, shift, false),
                4 => $unrolled(res, smp, len, 4, coefs, shift, false),
                5 => $unrolled(res, smp, len, 5, coefs, shift, false),
                6 => $unrolled(res, smp, len, 6, coefs, shift, false),
                7 => $unrolled(res, smp, len, 7, coefs, shift, false),
                8 => $unrolled(res, smp, len, 8, coefs, shift, false),
                _ => $unrolled(res, smp, len, order, coefs, shift, true),
            }
        }

        /// `FUNC(flac_lpc_encode_c)` as built with `CONFIG_SMALL = 1`:
        /// the generic `for (j = 0; j < order; j++)` loop instead of the
        /// unrolled switch. Dead code in every normal build; bit-exactly
        /// equivalent to [`$dispatch`] (wrapping addition is commutative).
        ///
        /// # Panics
        ///
        /// Panics if `res` / `smp` hold fewer than [`need_len`] elements,
        /// or if `coefs` holds fewer than `order` elements. See the module
        /// docs for the exact access pattern.
        pub fn $small(
            res: &mut [i32],
            smp: &[i32],
            len: usize,
            order: usize,
            coefs: &[i32],
            shift: u32,
        ) {
            let need = need_len(len, order);
            assert!(
                res.len() >= need,
                "{}: res has {} elements but the C kernel writes up to index {} (len={len}, order={order})",
                stringify!($small),
                res.len(),
                need
            );
            assert!(
                smp.len() >= need,
                "{}: smp has {} elements but the C kernel reads up to index {} (len={len}, order={order})",
                stringify!($small),
                smp.len(),
                need
            );
            assert!(
                coefs.len() >= if len > order { order } else { 0 },
                "{}: coefs has {} elements but the C kernel reads {} (len={len}, order={order})",
                stringify!($small),
                coefs.len(),
                if len > order { order } else { 0 }
            );
            // C: for (i = 0; i < order; i++) res[i] = smp[i];
            res[..order].copy_from_slice(&smp[..order]);
            let mul = $mul;
            let clip = $clip;
            // C CONFIG_SMALL branch:
            //   for (i = order; i < len; i += 2) {
            //       int s = smp[i]; sum_type p0 = 0, p1 = 0;
            //       for (j = 0; j < order; j++) {
            //           int c = coefs[j];
            //           p1 += MUL(c, s); s = smp[i-j-1]; p0 += MUL(c, s);
            //       }
            //       res[i] = smp[i] - CLIP(p0 >> shift);
            //       res[i+1] = smp[i+1] - CLIP(p1 >> shift);
            //   }
            for i in (order..len).step_by(2) {
                let mut s = smp[i];
                let mut p0: $sum = 0;
                let mut p1: $sum = 0;
                for j in 0..order {
                    let c = coefs[j];
                    p1 = p1.wrapping_add(mul(c, s));
                    s = smp[i - j - 1];
                    p0 = p0.wrapping_add(mul(c, s));
                }
                res[i] = smp[i].wrapping_sub(clip(p0.wrapping_shr(shift)));
                res[i + 1] = smp[i + 1].wrapping_sub(clip(p1.wrapping_shr(shift)));
            }
        }
    };
}

// SAMPLE_SIZE 16: sum_type int32_t, MUL(a,b) = (a)*(b), CLIP(x) = x.
flac_lpc_encode_template!(
    lpc_encode_unrolled_16,
    flac_lpc_encode_c_16,
    flac_lpc_encode_small_c_16,
    i32,
    |a: i32, b: i32| a.wrapping_mul(b),
    |x: i32| x
);

// SAMPLE_SIZE 32: sum_type int64_t, MUL(a,b) = MUL64(a,b), CLIP = av_clipl_int32.
flac_lpc_encode_template!(
    lpc_encode_unrolled_32,
    flac_lpc_encode_c_32,
    flac_lpc_encode_small_c_32,
    i64,
    |a: i32, b: i32| i64::from(a).wrapping_mul(i64::from(b)),
    av_clipl_int32
);

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u32) -> i32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state as i32
    }

    /// Direct transcription of the de-obfuscation comment at the bottom of
    /// the C file: `res[i] = smp[i] - (sum_j coefs[j]*smp[i-1-j] >> shift)`.
    fn reference(
        res: &mut [i32],
        smp: &[i32],
        len: usize,
        order: usize,
        coefs: &[i32],
        shift: u32,
        wide: bool,
    ) {
        res[..order].copy_from_slice(&smp[..order]);
        for i in order..len {
            if wide {
                let mut p: i64 = 0;
                for j in 0..order {
                    p = p
                        .wrapping_add(i64::from(coefs[j]).wrapping_mul(i64::from(smp[i - 1 - j])));
                }
                res[i] = smp[i].wrapping_sub(av_clipl_int32(p.wrapping_shr(shift)));
            } else {
                let mut p: i32 = 0;
                for j in 0..order {
                    p = p.wrapping_add(coefs[j].wrapping_mul(smp[i - 1 - j]));
                }
                res[i] = smp[i].wrapping_sub(p.wrapping_shr(shift));
            }
        }
    }

    #[test]
    fn order_one_golden() {
        // Hand-computed: coefs = {2}, smp = {3, 5, 7}, shift = 0.
        //   res[0] = 3 (warm-up)
        //   i = 1: p0 = 2*3 = 6, p1 = 2*5 = 10
        //   res[1] = 5 - 6 = -1, res[2] = 7 - 10 = -3
        let smp = [3i32, 5, 7];
        let coefs = [2i32];
        let mut res = [0i32; 3];
        flac_lpc_encode_c_16(&mut res, &smp, 2, 1, &coefs, 0);
        assert_eq!(res, [3, -1, -3], "16-bit");
        let mut res = [0i32; 3];
        flac_lpc_encode_c_32(&mut res, &smp, 2, 1, &coefs, 0);
        assert_eq!(res, [3, -1, -3], "32-bit");
    }

    #[test]
    fn lpc16_matches_reference() {
        let mut st = 0x2468_ACE0u32;
        for order in 1..=32usize {
            for len in [order, order + 1, order + 2, 33, 64, 65] {
                let need = need_len(len, order);
                let smp: Vec<i32> = (0..need).map(|_| lcg(&mut st) >> 8).collect();
                let coefs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 24).collect();
                let shift = st % 15;
                let mut a = vec![0i32; need];
                let mut b = vec![0i32; need];
                flac_lpc_encode_c_16(&mut a, &smp, len, order, &coefs, shift);
                reference(&mut b, &smp, len, order, &coefs, shift, false);
                assert_eq!(a[..len], b[..len], "order {order} len {len}");
            }
        }
    }

    #[test]
    fn lpc32_matches_reference() {
        let mut st = 0x1357_9BDFu32;
        for order in 1..=32usize {
            for len in [order, order + 1, 47, 64] {
                let need = need_len(len, order);
                let smp: Vec<i32> = (0..need).map(|_| lcg(&mut st)).collect();
                let coefs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 20).collect();
                let shift = st % 15;
                let mut a = vec![0i32; need];
                let mut b = vec![0i32; need];
                flac_lpc_encode_c_32(&mut a, &smp, len, order, &coefs, shift);
                reference(&mut b, &smp, len, order, &coefs, shift, true);
                assert_eq!(a[..len], b[..len], "order {order} len {len}");
            }
        }
    }

    #[test]
    fn small_matches_dispatch() {
        let mut st = 0xFEED_C0DEu32;
        for order in 1..=32usize {
            for len in [order, order + 1, order + 2, 64] {
                let need = need_len(len, order);
                let smp: Vec<i32> = (0..need).map(|_| lcg(&mut st)).collect();
                let coefs: Vec<i32> = (0..order).map(|_| lcg(&mut st)).collect();
                let shift = st % 15;
                let mut a = vec![0i32; need];
                let mut b = vec![0i32; need];
                flac_lpc_encode_small_c_16(&mut a, &smp, len, order, &coefs, shift);
                flac_lpc_encode_c_16(&mut b, &smp, len, order, &coefs, shift);
                assert_eq!(a, b, "16-bit order {order} len {len}");
                let mut a = vec![0i32; need];
                let mut b = vec![0i32; need];
                flac_lpc_encode_small_c_32(&mut a, &smp, len, order, &coefs, shift);
                flac_lpc_encode_c_32(&mut b, &smp, len, order, &coefs, shift);
                assert_eq!(a, b, "32-bit order {order} len {len}");
            }
        }
    }

    #[test]
    fn unrolled_matches_dispatch() {
        let mut st = 0x0BAD_F00Du32;
        for order in 1..=32usize {
            for len in [order, order + 1, 64] {
                let need = need_len(len, order);
                let smp: Vec<i32> = (0..need).map(|_| lcg(&mut st)).collect();
                let coefs: Vec<i32> = (0..order).map(|_| lcg(&mut st)).collect();
                let shift = st % 15;
                let big = order > 8;
                // The unrolled kernel does not do the warm-up copy: pre-fill
                // res[0..order] exactly like the dispatcher does.
                let mut a = vec![0i32; need];
                a[..order].copy_from_slice(&smp[..order]);
                lpc_encode_unrolled_16(&mut a, &smp, len, order, &coefs, shift, big);
                let mut b = vec![0i32; need];
                flac_lpc_encode_c_16(&mut b, &smp, len, order, &coefs, shift);
                assert_eq!(a, b, "16-bit order {order} len {len}");
                let mut a = vec![0i32; need];
                a[..order].copy_from_slice(&smp[..order]);
                lpc_encode_unrolled_32(&mut a, &smp, len, order, &coefs, shift, big);
                let mut b = vec![0i32; need];
                flac_lpc_encode_c_32(&mut b, &smp, len, order, &coefs, shift);
                assert_eq!(a, b, "32-bit order {order} len {len}");
            }
        }
    }

    #[test]
    fn no_case_degenerates_to_copy() {
        // big = true with order < 9, big = false with order > 8, order 0 and
        // order > 32 all match no C switch case: prediction zero, plain copy.
        // (The dispatcher itself only ever passes big = false for orders
        // 1..=8, so e.g. dispatch(order = 5) is a real prediction while
        // unrolled(big = true, order = 5) is a copy - not comparable.)
        let mut st = 0xCAFE_BABEu32;
        let len = 33;
        let smp: Vec<i32> = (0..=len).map(|_| lcg(&mut st)).collect();
        for &(big, order) in &[
            (true, 0usize),
            (true, 5),
            (true, 33),
            (false, 0),
            (false, 9),
            (false, 32),
        ] {
            let need = need_len(len, order);
            let coefs: Vec<i32> = (0..order.max(1)).map(|_| lcg(&mut st)).collect();
            let mut a = vec![0i32; need];
            a[..order].copy_from_slice(&smp[..order]);
            lpc_encode_unrolled_16(&mut a, &smp, len, order, &coefs, 3, big);
            assert_eq!(a[..len], smp[..len], "16-bit unrolled big={big} order={order}");
            let mut a = vec![0i32; need];
            a[..order].copy_from_slice(&smp[..order]);
            lpc_encode_unrolled_32(&mut a, &smp, len, order, &coefs, 3, big);
            assert_eq!(a[..len], smp[..len], "32-bit unrolled big={big} order={order}");
        }
        // The dispatcher degenerates to a copy for order 0 and order > 32
        // (the default big = true arm matches no case).
        for &order in &[0usize, 33] {
            let need = need_len(len, order);
            let coefs: Vec<i32> = (0..order.max(1)).map(|_| lcg(&mut st)).collect();
            let mut b = vec![0i32; need];
            flac_lpc_encode_c_16(&mut b, &smp, len, order, &coefs, 3);
            assert_eq!(b[..len], smp[..len], "16-bit dispatch order={order}");
            let mut b = vec![0i32; need];
            flac_lpc_encode_c_32(&mut b, &smp, len, order, &coefs, 3);
            assert_eq!(b[..len], smp[..len], "32-bit dispatch order={order}");
        }
    }

    #[test]
    fn odd_tail_writes_one_past_len() {
        // len - order odd: the C kernel writes res[len] and reads smp[len].
        let smp = [1i32, 2, 3, 4, 5, 6];
        let coefs = [2i32, -1];
        let need = need_len(3, 2); // 3 - 2 = 1 (odd) -> need = 4 = len + 1
        assert_eq!(need, 4);
        let mut res = vec![0x1111_1111i32; need];
        flac_lpc_encode_c_16(&mut res, &smp, 3, 2, &coefs, 0);
        assert_ne!(res[3], 0x1111_1111, "res[len] must be written on odd tail");
        // len - order even: res[len] must stay untouched.
        let need = need_len(4, 2); // 4 - 2 = 2 (even) -> need = 4 = len
        assert_eq!(need, 4);
        let mut res = vec![0x1111_1111i32; need + 1];
        flac_lpc_encode_c_16(&mut res, &smp, 4, 2, &coefs, 0);
        assert_eq!(res[4], 0x1111_1111, "res[len] must stay untouched on even tail");
    }

    #[test]
    fn warmup_order_gt_len() {
        // C copies `order` warm-up samples even when order > len.
        let smp: Vec<i32> = (0..40).map(|i| i * 10).collect();
        let coefs5 = [1i32, -1, 2, -2, 3];
        let mut res = vec![0i32; 40];
        flac_lpc_encode_c_16(&mut res, &smp, 2, 5, &coefs5, 0);
        assert_eq!(res[..5], smp[..5], "warm-up runs order times");
        // order 0 / > 32 never read coefs (empty slice is fine).
        let empty: &[i32] = &[];
        let mut res = vec![0i32; 40];
        flac_lpc_encode_c_16(&mut res, &smp, 5, 0, empty, 0);
        assert_eq!(res[..6], smp[..6]);
        let mut res = vec![0i32; 40];
        flac_lpc_encode_c_32(&mut res, &smp, 5, 33, empty, 0);
        assert_eq!(res[..33], smp[..33]);
    }

    #[test]
    fn bounds_panic() {
        let smp = [1i32, 2, 3, 4];
        let coefs = [1i32, -1];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut res = [0i32; 2];
            flac_lpc_encode_c_16(&mut res, &smp, 3, 2, &coefs, 0);
        }));
        assert!(r.is_err(), "short res must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut res = [0i32; 4];
            let short = &smp[..2];
            flac_lpc_encode_c_16(&mut res, short, 3, 2, &coefs, 0);
        }));
        assert!(r.is_err(), "short smp must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut res = [0i32; 4];
            let empty: &[i32] = &[];
            flac_lpc_encode_c_16(&mut res, &smp, 3, 2, empty, 0);
        }));
        assert!(r.is_err(), "short coefs must panic for order 2");
        // ... but not for order 0 / > 32 (no switch arm reads coefs).
        let smp40: Vec<i32> = (0..40i32).collect();
        let empty: &[i32] = &[];
        let mut res = vec![0i32; 40];
        flac_lpc_encode_c_16(&mut res, &smp40, 4, 0, empty, 0);
        flac_lpc_encode_c_16(&mut res, &smp40, 33, 33, empty, 0);
        flac_lpc_encode_c_32(&mut res, &smp40, 33, 33, empty, 0);
        // The raw unrolled kernels: len <= order is a no-op (no warm-up,
        // no main loop), so empty slices are fine.
        let mut res = [0i32; 4];
        lpc_encode_unrolled_16(&mut res, &[], 2, 5, empty, 0, false);
        lpc_encode_unrolled_32(&mut res, &[], 2, 5, empty, 0, true);
    }

    #[test]
    fn shift_masking_matches_x86() {
        // C's >> with an oversized count is UB; x86 masks it. wrapping_shr
        // masks identically, so shift 32 == 0 and 33 == 1 on i32, and
        // shift 64 == 0 on i64. (Valid FLAC shifts are 0..=15.)
        let smp: Vec<i32> = (0..17).map(|i| (i * 37) - 100).collect();
        let coefs: Vec<i32> = (0..3).map(|i| (i * 11) - 5).collect();
        let need = need_len(16, 3);
        let mut a = vec![0i32; need];
        let mut b = vec![0i32; need];
        flac_lpc_encode_c_16(&mut a, &smp, 16, 3, &coefs, 0);
        flac_lpc_encode_c_16(&mut b, &smp, 16, 3, &coefs, 32);
        assert_eq!(a, b, "i32 shift 32 must mask to 0");
        flac_lpc_encode_c_16(&mut b, &smp, 16, 3, &coefs, 33);
        let mut c = vec![0i32; need];
        flac_lpc_encode_c_16(&mut c, &smp, 16, 3, &coefs, 1);
        assert_eq!(b, c, "i32 shift 33 must mask to 1");
        let mut a = vec![0i32; need];
        let mut b = vec![0i32; need];
        flac_lpc_encode_c_32(&mut a, &smp, 16, 3, &coefs, 0);
        flac_lpc_encode_c_32(&mut b, &smp, 16, 3, &coefs, 64);
        assert_eq!(a, b, "i64 shift 64 must mask to 0");
    }

    #[test]
    fn fixed_predictors() {
        // FLAC fixed predictors are LPC with shift 0 and binomial
        // coefficients in descending order.
        const FIXED: [&[i32]; 5] = [
            &[],
            &[1],
            &[2, -1],
            &[3, -3, 1],
            &[4, -6, 4, -1],
        ];
        let mut st = 0xDEAD_BEEFu32;
        let len = 37;
        for (order, &fixed) in FIXED.iter().enumerate() {
            let need = need_len(len, order);
            let smp: Vec<i32> = (0..need).map(|_| lcg(&mut st) >> 12).collect();
            let mut res = vec![0i32; need];
            flac_lpc_encode_c_16(&mut res, &smp, len, order, fixed, 0);
            for i in order..len {
                let mut p: i32 = 0;
                for (j, &c) in fixed.iter().enumerate() {
                    p = p.wrapping_add(c.wrapping_mul(smp[i - 1 - j]));
                }
                assert_eq!(res[i], smp[i].wrapping_sub(p), "order {order} i {i}");
            }
        }
    }

    #[test]
    fn need_len_values() {
        assert_eq!(need_len(0, 0), 0);
        assert_eq!(need_len(5, 0), 6); // odd tail: i = 0, 2, 4 -> writes res[5]
        assert_eq!(need_len(6, 0), 6); // even tail: i = 0, 2, 4 -> writes res[5]
        assert_eq!(need_len(2, 1), 3); // odd tail
        assert_eq!(need_len(3, 1), 3); // even tail
        assert_eq!(need_len(1, 5), 5); // len <= order: warm-up only
        assert_eq!(need_len(33, 32), 34);
        assert_eq!(need_len(34, 32), 34);
        assert_eq!(need_len(64, 8), 64);
        assert_eq!(need_len(65, 8), 66);
    }
}
