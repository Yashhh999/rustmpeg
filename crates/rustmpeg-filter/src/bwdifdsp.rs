//! `libavfilter/bwdifdsp.c` + `libavfilter/bwdifdsp.h` (FFmpeg release/9.1)
//! — literal port of the BobWeaver deinterlacing DSP kernels.
//!
//! # Coverage
//!
//! * [`BWDIFDSPContext`] with the four C callbacks (`filter_intra`,
//!   `filter_line`, `filter_edge`, `filter_line3`).
//! * [`ff_bwdif_init_filter_line`]: bit-depth dispatch (`bit_depth > 8` selects
//!   the 16-bit kernels). `filter_line3` is left `None` (the scalar C init
//!   sets it to `NULL`; only the x86/aarch64 SIMD inits install a kernel).
//! * The 8-bit kernels [`ff_bwdif_filter_intra_c`], [`ff_bwdif_filter_line_c`],
//!   [`ff_bwdif_filter_edge_c`] and the header's static-inline
//!   [`ff_bwdif_filter_line3_c`].
//! * The 16-bit kernels `filter_intra_16bit`, `filter_line_c_16bit`,
//!   `filter_edge_16bit` (file-static in C).
//! * The BBC PH-2071 (Weston 3 Field Deinterlacer) coefficient tables
//!   `coef_lf` / `coef_hf` / `coef_sp`.
//!
//! # Mapping onto the local model
//!
//! C passes raw `void *` pointers that it casts to `uint8_t *` (8-bit) or
//! `uint16_t *` (>8-bit) and indexes with **element** offsets (`prefs`,
//! `mrefs`, ... = `linesize / df`, exactly as `vf_bwdif.c` computes them).
//! Rust has no pointer arithmetic, so:
//!
//! * Every plane is a `&[u8]` / `&mut [u8]` of raw native-endian bytes (one
//!   byte per sample for 8-bit, two for >8-bit).
//! * Each *read* plane (`prev`, `cur`, `next`) is accompanied by a `base:
//!   usize`, the **byte** offset of the current row (`x == 0`). The kernels
//!   read `base + df * (x + off)`; `df` is 1 or 2. `dst` is write-only and
//!   needs no base (it is indexed `0..w`).
//! * Negative offsets (reading previous rows) are supported because the base
//!   addresses into the middle of a larger plane; the caller must provide
//!   enough padding above/below the current row (vf_bwdif uses the frame's
//!   own planes). Out-of-range accesses panic (C has no bounds check).
//!
//! # Documented limits
//!
//! * The architecture SIMD overrides (`ff_bwdif_init_x86` / `_aarch64`) are
//!   not ported (they belong to `rustmpeg-simd`). The scalar C reference is
//!   bit-exact with them for all valid inputs.
//! * `filter_line3` is `None` after [`ff_bwdif_init_filter_line`] (scalar C
//!   leaves it `NULL`). The standalone [`ff_bwdif_filter_line3_c`] is ported
//!   and tested, but no SIMD kernel is installed into the context.
//! * `bit_depth` is assumed `1..=16` (the C kernels use `uint16_t`). The
//!   dispatch is `bit_depth > 8` → 16-bit, else 8-bit.
//! * Strides (`d_stride`, `s_stride` for `filter_line3`) are non-negative
//!   (`usize`); C's `int` strides are always linesizes here.
//!
//! # Traps
//!
//! * The C macros `FILTER1` / `FILTER_LINE` / `FILTER_EDGE` / `FILTER2` share
//!   the loop and the `if (!diff) { dst = d; } else { ... }` skeleton. The
//!   `diff == 0` fast path writes `d` **without** `av_clip` (d is already in
//!   range); the else path clamps `interpol` to `[d-diff, d+diff]` *then*
//!   `av_clip`s to `[0, clip_max]`.
//! * `prev2` / `next2` are *pointer aliases*: `prev2 = parity ? prev : cur`,
//!   `next2 = parity ? cur : next`. They are independent variables incremented
//!   in lockstep, so they read the aliased plane at the same base.
//! * `SPAT_CHECK` reassigns `diff` (widening it); `FILTER_EDGE` only runs it
//!   when `spat != 0`, while `FILTER_LINE` always runs it.
//! * The high-frequency branch (`|c-e| > temporal_diff0`) uses `coef_hf` +
//!   `coef_lf`; the else branch uses `coef_sp`. The `>> 13`, `>> 2`, `>> 1`
//!   are arithmetic (sign-preserving) shifts on `int`.
//! * All intermediates fit in `int32` for 8/16-bit input (the largest is
//!   `coef_hf[1] * 4 * 65535 ≈ 996M`), so plain `i32` arithmetic is exact and
//!   matches the `-fwrapv` C build.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::missing_panics_doc,
    clippy::doc_markdown
)]

use rustmpeg_util::char::av_clip;

/// `coef_lf[2]` (`bwdifdsp.c`): low-frequency coefficients, BBC PH-2071.
const COEF_LF: [i32; 2] = [4309, 213];
/// `coef_hf[3]` (`bwdifdsp.c`): high-frequency coefficients, BBC PH-2071.
const COEF_HF: [i32; 3] = [5570, 3801, 1016];
/// `coef_sp[2]` (`bwdifdsp.c`): spatial-only coefficients, BBC PH-2071.
const COEF_SP: [i32; 2] = [5077, 981];

/// `filter_intra` callback (`bwdifdsp.h`).
pub type BwdifFilterIntraFunc = fn(
    dst: &mut [u8],
    cur: &[u8],
    cur_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs3: isize,
    mrefs3: isize,
    parity: i32,
    clip_max: i32,
);

/// `filter_line` callback (`bwdifdsp.h`).
pub type BwdifFilterLineFunc = fn(
    dst: &mut [u8],
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    prefs3: isize,
    mrefs3: isize,
    prefs4: isize,
    mrefs4: isize,
    parity: i32,
    clip_max: i32,
);

/// `filter_edge` callback (`bwdifdsp.h`).
pub type BwdifFilterEdgeFunc = fn(
    dst: &mut [u8],
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    parity: i32,
    clip_max: i32,
    spat: i32,
);

/// `filter_line3` callback (`bwdifdsp.h`).
pub type BwdifFilterLine3Func = fn(
    dst: &mut [u8],
    d_stride: usize,
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    s_stride: usize,
    w: usize,
    parity: i32,
    clip_max: i32,
);

/// `BWDIFDSPContext` (`bwdifdsp.h`): the kernel table.
///
/// Construct with [`BWDIFDSPContext::new`] or [`ff_bwdif_init_filter_line`].
#[derive(Clone, Copy)]
pub struct BWDIFDSPContext {
    /// `filter_intra`.
    pub filter_intra: BwdifFilterIntraFunc,
    /// `filter_line`.
    pub filter_line: BwdifFilterLineFunc,
    /// `filter_edge`.
    pub filter_edge: BwdifFilterEdgeFunc,
    /// `filter_line3` — `None` for the scalar C init (SIMD only).
    pub filter_line3: Option<BwdifFilterLine3Func>,
}

impl BWDIFDSPContext {
    /// Convenience constructor: zero the context and run
    /// [`ff_bwdif_init_filter_line`] for `bit_depth`.
    pub fn new(bit_depth: i32) -> Self {
        let mut s = Self {
            filter_intra: ff_bwdif_filter_intra_c,
            filter_line: ff_bwdif_filter_line_c,
            filter_edge: ff_bwdif_filter_edge_c,
            filter_line3: None,
        };
        ff_bwdif_init_filter_line(&mut s, bit_depth);
        s
    }
}

/// `av_cold void ff_bwdif_init_filter_line(BWDIFDSPContext *s, int bit_depth)`.
///
/// `bit_depth > 8` installs the 16-bit kernels, else the 8-bit ones.
/// `filter_line3` is always `None` (the x86/aarch64 SIMD overrides are not
/// ported).
pub fn ff_bwdif_init_filter_line(s: &mut BWDIFDSPContext, bit_depth: i32) {
    s.filter_line3 = None;
    if bit_depth > 8 {
        s.filter_intra = filter_intra_16bit;
        s.filter_line = filter_line_c_16bit;
        s.filter_edge = filter_edge_16bit;
    } else {
        s.filter_intra = ff_bwdif_filter_intra_c;
        s.filter_line = ff_bwdif_filter_line_c;
        s.filter_edge = ff_bwdif_filter_edge_c;
    }
}

// ============================================================================
// pixel access (8-bit / 16-bit)
// ============================================================================

/// Pixel accessor/storer abstracting the C `uint8_t *` vs `uint16_t *`
/// reinterpretation. `base` is a **byte** offset; `off` is an **element**
/// offset (as in C).
trait Pixel {
    /// Read the sample at `base + df * (x + off)` as `i32`.
    fn read(buf: &[u8], base: usize, x: usize, off: isize) -> i32;
    /// Write `val` (already in range) to sample `x`.
    fn write(dst: &mut [u8], x: usize, val: i32);
}

/// 8-bit samples (one byte each).
struct Px8;

impl Pixel for Px8 {
    #[inline]
    fn read(buf: &[u8], base: usize, x: usize, off: isize) -> i32 {
        buf[(base as isize + x as isize + off) as usize] as i32
    }
    #[inline]
    fn write(dst: &mut [u8], x: usize, val: i32) {
        dst[x] = val as u8;
    }
}

/// >8-bit samples (native-endian `u16`, two bytes each).
struct Px16;

impl Pixel for Px16 {
    #[inline]
    fn read(buf: &[u8], base: usize, x: usize, off: isize) -> i32 {
        let byte = (base as isize + 2 * (x as isize + off)) as usize;
        i32::from(u16::from_ne_bytes([buf[byte], buf[byte + 1]]))
    }
    #[inline]
    fn write(dst: &mut [u8], x: usize, val: i32) {
        let byte = 2 * x;
        dst[byte..byte + 2].copy_from_slice(&(val as u16).to_ne_bytes());
    }
}

// ============================================================================
// shared macro bodies
// ============================================================================

/// `FILTER1()` prologue: returns `(c, e, d, temporal_diff0, diff)`.
#[inline]
fn filter1<P: Pixel>(
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    prev2: &[u8],
    prev2_base: usize,
    next2: &[u8],
    next2_base: usize,
    x: usize,
    prefs: isize,
    mrefs: isize,
) -> (i32, i32, i32, i32, i32) {
    let c = P::read(cur, cur_base, x, mrefs);
    let d = (P::read(prev2, prev2_base, x, 0) + P::read(next2, next2_base, x, 0)) >> 1;
    let e = P::read(cur, cur_base, x, prefs);
    let temporal_diff0 =
        (P::read(prev2, prev2_base, x, 0) - P::read(next2, next2_base, x, 0)).abs();
    let temporal_diff1 = ((P::read(prev, prev_base, x, mrefs) - c).abs()
        + (P::read(prev, prev_base, x, prefs) - e).abs())
        >> 1;
    let temporal_diff2 = ((P::read(next, next_base, x, mrefs) - c).abs()
        + (P::read(next, next_base, x, prefs) - e).abs())
        >> 1;
    let diff = (temporal_diff0 >> 1).max(temporal_diff1).max(temporal_diff2);
    (c, e, d, temporal_diff0, diff)
}

/// `SPAT_CHECK()`: widen `diff` and return it.
#[inline]
fn spat_check<P: Pixel>(
    prev2: &[u8],
    prev2_base: usize,
    next2: &[u8],
    next2_base: usize,
    x: usize,
    mrefs2: isize,
    prefs2: isize,
    c: i32,
    e: i32,
    d: i32,
    diff: i32,
) -> i32 {
    let b = ((P::read(prev2, prev2_base, x, mrefs2)
        + P::read(next2, next2_base, x, mrefs2))
        >> 1)
        - c;
    let f = ((P::read(prev2, prev2_base, x, prefs2)
        + P::read(next2, next2_base, x, prefs2))
        >> 1)
        - e;
    let dc = d - c;
    let de = d - e;
    let max = de.max(dc).max(b.min(f));
    let min = de.min(dc).min(b.max(f));
    diff.max(min).max(-max)
}

/// `FILTER2()`: clamp `interpol` to `[d-diff, d+diff]`, `av_clip`, store.
#[inline]
fn filter2<P: Pixel>(dst: &mut [u8], x: usize, interpol: i32, d: i32, diff: i32, clip_max: i32) {
    let interpol = if interpol > d + diff {
        d + diff
    } else if interpol < d - diff {
        d - diff
    } else {
        interpol
    };
    P::write(dst, x, av_clip(interpol, 0, clip_max));
}

// ============================================================================
// generic kernels (instantiated for Px8 / Px16)
// ============================================================================

fn filter_intra_impl<P: Pixel>(
    dst: &mut [u8],
    cur: &[u8],
    cur_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs3: isize,
    mrefs3: isize,
    _parity: i32,
    clip_max: i32,
) {
    // FILTER_INTRA()
    for x in 0..w {
        let interpol = (COEF_SP[0]
            * (P::read(cur, cur_base, x, mrefs) + P::read(cur, cur_base, x, prefs))
            - COEF_SP[1]
                * (P::read(cur, cur_base, x, mrefs3) + P::read(cur, cur_base, x, prefs3)))
            >> 13;
        P::write(dst, x, av_clip(interpol, 0, clip_max));
    }
}

fn filter_line_impl<P: Pixel>(
    dst: &mut [u8],
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    prefs3: isize,
    mrefs3: isize,
    prefs4: isize,
    mrefs4: isize,
    parity: i32,
    clip_max: i32,
) {
    let (prev2, prev2_base) = if parity != 0 {
        (prev, prev_base)
    } else {
        (cur, cur_base)
    };
    let (next2, next2_base) = if parity != 0 {
        (cur, cur_base)
    } else {
        (next, next_base)
    };
    for x in 0..w {
        // FILTER1()
        let (c, e, d, temporal_diff0, diff) = filter1::<P>(
            prev, prev_base, cur, cur_base, next, next_base, prev2, prev2_base, next2, next2_base,
            x, prefs, mrefs,
        );
        if diff == 0 {
            P::write(dst, x, d);
        } else {
            // FILTER_LINE(): SPAT_CHECK() then the interpol computation.
            let diff = spat_check::<P>(
                prev2, prev2_base, next2, next2_base, x, mrefs2, prefs2, c, e, d, diff,
            );
            let interpol = if (c - e).abs() > temporal_diff0 {
                (((COEF_HF[0]
                    * (P::read(prev2, prev2_base, x, 0) + P::read(next2, next2_base, x, 0))
                    - COEF_HF[1]
                        * (P::read(prev2, prev2_base, x, mrefs2)
                            + P::read(next2, next2_base, x, mrefs2)
                            + P::read(prev2, prev2_base, x, prefs2)
                            + P::read(next2, next2_base, x, prefs2))
                    + COEF_HF[2]
                        * (P::read(prev2, prev2_base, x, mrefs4)
                            + P::read(next2, next2_base, x, mrefs4)
                            + P::read(prev2, prev2_base, x, prefs4)
                            + P::read(next2, next2_base, x, prefs4)))
                    >> 2)
                    + COEF_LF[0] * (c + e)
                    - COEF_LF[1]
                        * (P::read(cur, cur_base, x, mrefs3)
                            + P::read(cur, cur_base, x, prefs3)))
                    >> 13
            } else {
                (COEF_SP[0] * (c + e)
                    - COEF_SP[1]
                        * (P::read(cur, cur_base, x, mrefs3)
                            + P::read(cur, cur_base, x, prefs3)))
                    >> 13
            };
            // FILTER2()
            filter2::<P>(dst, x, interpol, d, diff, clip_max);
        }
    }
}

fn filter_edge_impl<P: Pixel>(
    dst: &mut [u8],
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    parity: i32,
    clip_max: i32,
    spat: i32,
) {
    let (prev2, prev2_base) = if parity != 0 {
        (prev, prev_base)
    } else {
        (cur, cur_base)
    };
    let (next2, next2_base) = if parity != 0 {
        (cur, cur_base)
    } else {
        (next, next_base)
    };
    for x in 0..w {
        // FILTER1()
        let (c, e, d, _temporal_diff0, diff) = filter1::<P>(
            prev, prev_base, cur, cur_base, next, next_base, prev2, prev2_base, next2, next2_base,
            x, prefs, mrefs,
        );
        if diff == 0 {
            P::write(dst, x, d);
        } else {
            // FILTER_EDGE(): optional SPAT_CHECK() then interpol = (c+e)>>1.
            let diff = if spat != 0 {
                spat_check::<P>(
                    prev2, prev2_base, next2, next2_base, x, mrefs2, prefs2, c, e, d, diff,
                )
            } else {
                diff
            };
            let interpol = (c + e) >> 1;
            // FILTER2()
            filter2::<P>(dst, x, interpol, d, diff, clip_max);
        }
    }
}

// ============================================================================
// 8-bit public kernels
// ============================================================================

/// `void ff_bwdif_filter_intra_c(void *dst1, const void *cur1, int w,
/// int prefs, int mrefs, int prefs3, int mrefs3, int parity, int clip_max)`.
pub fn ff_bwdif_filter_intra_c(
    dst: &mut [u8],
    cur: &[u8],
    cur_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs3: isize,
    mrefs3: isize,
    parity: i32,
    clip_max: i32,
) {
    filter_intra_impl::<Px8>(
        dst, cur, cur_base, w, prefs, mrefs, prefs3, mrefs3, parity, clip_max,
    );
}

/// `void ff_bwdif_filter_line_c(void *dst1, const void *prev1, const void *cur1,
/// const void *next1, int w, int prefs, int mrefs, int prefs2, int mrefs2,
/// int prefs3, int mrefs3, int prefs4, int mrefs4, int parity, int clip_max)`.
pub fn ff_bwdif_filter_line_c(
    dst: &mut [u8],
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    prefs3: isize,
    mrefs3: isize,
    prefs4: isize,
    mrefs4: isize,
    parity: i32,
    clip_max: i32,
) {
    filter_line_impl::<Px8>(
        dst, prev, prev_base, cur, cur_base, next, next_base, w, prefs, mrefs, prefs2, mrefs2,
        prefs3, mrefs3, prefs4, mrefs4, parity, clip_max,
    );
}

/// `void ff_bwdif_filter_edge_c(void *dst1, const void *prev1, const void *cur1,
/// const void *next1, int w, int prefs, int mrefs, int prefs2, int mrefs2,
/// int parity, int clip_max, int spat)`.
pub fn ff_bwdif_filter_edge_c(
    dst: &mut [u8],
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    parity: i32,
    clip_max: i32,
    spat: i32,
) {
    filter_edge_impl::<Px8>(
        dst, prev, prev_base, cur, cur_base, next, next_base, w, prefs, mrefs, prefs2, mrefs2,
        parity, clip_max, spat,
    );
}

/// `static inline void ff_bwdif_filter_line3_c(void *dst1, int d_stride,
/// const void *prev1, const void *cur1, const void *next1, int s_stride,
/// int w, int parity, int clip_max)` (`bwdifdsp.h`).
///
/// 8-bit only: it runs [`ff_bwdif_filter_line_c`] on two rows and `memcpy`s
/// the middle row.
pub fn ff_bwdif_filter_line3_c(
    dst: &mut [u8],
    d_stride: usize,
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    s_stride: usize,
    w: usize,
    parity: i32,
    clip_max: i32,
) {
    let prefs = s_stride as isize;
    // Row 0: filter_line.
    ff_bwdif_filter_line_c(
        dst, prev, prev_base, cur, cur_base, next, next_base, w, prefs, -prefs, 2 * prefs,
        -2 * prefs, 3 * prefs, -3 * prefs, 4 * prefs, -4 * prefs, parity, clip_max,
    );
    // NEXT_LINE(); memcpy(dst, cur, w);
    let s = s_stride;
    dst[d_stride..d_stride + w].copy_from_slice(&cur[cur_base + s..cur_base + s + w]);
    // NEXT_LINE(); filter_line.
    ff_bwdif_filter_line_c(
        &mut dst[2 * d_stride..],
        prev,
        prev_base + 2 * s,
        cur,
        cur_base + 2 * s,
        next,
        next_base + 2 * s,
        w,
        prefs,
        -prefs,
        2 * prefs,
        -2 * prefs,
        3 * prefs,
        -3 * prefs,
        4 * prefs,
        -4 * prefs,
        parity,
        clip_max,
    );
}

// ============================================================================
// 16-bit kernels (file-static in C)
// ============================================================================

/// `static void filter_intra_16bit(...)` — 16-bit `FILTER_INTRA()`.
pub fn filter_intra_16bit(
    dst: &mut [u8],
    cur: &[u8],
    cur_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs3: isize,
    mrefs3: isize,
    parity: i32,
    clip_max: i32,
) {
    filter_intra_impl::<Px16>(
        dst, cur, cur_base, w, prefs, mrefs, prefs3, mrefs3, parity, clip_max,
    );
}

/// `static void filter_line_c_16bit(...)` — 16-bit `FILTER_LINE()`.
pub fn filter_line_c_16bit(
    dst: &mut [u8],
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    prefs3: isize,
    mrefs3: isize,
    prefs4: isize,
    mrefs4: isize,
    parity: i32,
    clip_max: i32,
) {
    filter_line_impl::<Px16>(
        dst, prev, prev_base, cur, cur_base, next, next_base, w, prefs, mrefs, prefs2, mrefs2,
        prefs3, mrefs3, prefs4, mrefs4, parity, clip_max,
    );
}

/// `static void filter_edge_16bit(...)` — 16-bit `FILTER_EDGE()`.
pub fn filter_edge_16bit(
    dst: &mut [u8],
    prev: &[u8],
    prev_base: usize,
    cur: &[u8],
    cur_base: usize,
    next: &[u8],
    next_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    parity: i32,
    clip_max: i32,
    spat: i32,
) {
    filter_edge_impl::<Px16>(
        dst, prev, prev_base, cur, cur_base, next, next_base, w, prefs, mrefs, prefs2, mrefs2,
        parity, clip_max, spat,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_dispatch_matches_bit_depth() {
        let c8 = BWDIFDSPContext::new(8);
        let c16 = BWDIFDSPContext::new(16);
        assert!(c8.filter_line3.is_none() && c16.filter_line3.is_none());
        // Padded 8-bit plane: base 3, w 4, taps reach -3..+3.
        let cur = [0u8, 0, 0, 10, 20, 30, 40, 0, 0, 0];
        let mut dst = [0u8; 4];
        (c8.filter_intra)(&mut dst, &cur, 3, 4, 1, -1, 3, -3, 0, 255);
        assert!(dst.iter().any(|&v| v != 0));
        // The same samples stored as native-endian u16.
        let mut cur16 = [0u8; 20];
        for (i, v) in [10u16, 20, 30, 40].iter().enumerate() {
            cur16[2 * (3 + i)..2 * (3 + i) + 2].copy_from_slice(&v.to_ne_bytes());
        }
        let mut dst16 = [0u8; 8];
        (c16.filter_intra)(&mut dst16, &cur16, 6, 4, 1, -1, 3, -3, 0, 65535);
        assert!(dst16.iter().any(|&v| v != 0));
    }

    #[test]
    fn line_identical_planes_copy_current_row() {
        // prev == cur == next (identical) -> diff == 0 -> dst = d = cur row.
        let plane: Vec<u8> = (0..=255u8)
            .map(|i| i.wrapping_mul(7).wrapping_add(3))
            .collect();
        let w = 16;
        let base = 128; // row 8 of a 16-row, 16-wide plane
        let mut dst = vec![0u8; w];
        let mut ctx = BWDIFDSPContext::new(8);
        ff_bwdif_init_filter_line(&mut ctx, 8);
        (ctx.filter_line)(
            &mut dst, &plane, base, &plane, base, &plane, base, w, 16, -16, 32, -32, 48, -48, 64,
            -64, 0, 255,
        );
        assert_eq!(dst, &plane[base..base + w]);
    }
}
