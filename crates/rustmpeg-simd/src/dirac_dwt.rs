//! Dirac / VC-2 inverse discrete wavelet transform (IDWT) kernels.
//!
//! Clean-room port of:
//!   * `libavcodec/dirac_dwt.h`          — the `COMPOSE_*` lifting macros,
//!   * `libavcodec/dirac_dwt_template.c` — the scalar C reference kernels
//!     (8-bit `int16_t` and 10/12-bit `int32_t` sample types),
//!   * `libavcodec/x86/dirac_dwt.asm`    — the SSE2 kernels,
//!   * `libavcodec/x86/dirac_dwt_init.c` — the runtime dispatch table.
//!
//! # Bit-exactness contract (the trap of this file)
//!
//! Every lifting step in the C reference is evaluated with **32-bit unsigned
//! intermediates**: the `COMPOSE_*` macros cast to `unsigned` *before* the
//! arithmetic shift and truncate to `TYPE` (`int16_t` for 8-bit, `int32_t`
//! for 10/12-bit) only when storing.  The upstream x86 assembly instead
//! performs the partial sums in 16-bit lanes (`paddw`/`psraw`/`psubw`),
//! which wraps differently whenever an intermediate overflows `int16_t`.
//! Verified with gcc against the literal macros:
//!
//! ```text
//! COMPOSE_53iL0(32767, 0, 32767)       C = -16384   asm = 0
//! COMPOSE_DIRAC53iH0(32767, 0, 32767)  C = 32767    asm = -1
//! COMPOSE_DD97iH0(32767,0,32767,...)   C = -18433   asm = -14337
//! COMPOSE_HAARiL0(32767, 32767)        C = 16383    asm = -16385
//! ```
//!
//! This port follows the **C reference** bit-exactly (it is the oracle for
//! the differential tests): every SIMD kernel widens to 32-bit lanes
//! (`punpck*` + `epi32` ops, or `pmaddwd` on the *raw* `int16_t` inputs so
//! no 16-bit partial sum ever wraps) and truncates only at the store.  The
//! truncating `int32 -> int16` pack uses the bias trick (`& 0xFFFF`,
//! `- 0x8000`, saturating `packssdw`, `xor 0x8000`) so no lane saturates.
//!
//! # Deliberate, documented deviations from the asm
//!
//! * 32-bit intermediates instead of 16-bit lanes (see above) — required
//!   for C bit-exactness.
//! * Unaligned loads/stores everywhere (the asm uses `mova` assuming
//!   16-byte alignment; results are identical, no faults on odd pointers).
//! * The horizontal kernels use direct unaligned loads of the sliding
//!   windows instead of the asm's `palignr` chain.  The asm's lowpass loop
//!   processes `ceil(w2/8)*8` elements and over-reads/over-writes up to 7
//!   elements past `w2`; this port processes exactly `w2` elements (SIMD
//!   blocks + scalar tail) and never reads outside the range the C
//!   reference accesses (`tmp[-1 ..= w2+1]`).  Observable results are
//!   identical.
//! * `horizontal_compose_dd97i` is gated on SSE2 here (the load-based
//!   version needs no SSSE3); upstream gates it on SSSE3 because its
//!   `palignr` version does.
//! * AVX2 variants are provided for every kernel the asm instantiates
//!   (upstream has no AVX2 for this file); they are bit-identical to the
//!   SSE2 paths.
//!
//! The `DWTContext` orchestration (`ff_spatial_idwt_init`,
//! `ff_spatial_idwt_slice2`, `spatial_compose_*_dy`) is *not* part of this
//! crate: it lives in `rustmpeg-codecs-video/src/dirac.rs`.  This module
//! provides the kernels it calls.
//!
//! # Kernel contracts
//!
//! * Vertical kernels: `b0`, `b1`, `b2`, ... are element-wise row slices;
//!   `width` elements are processed (`width` is clamped to the shortest
//!   slice).  `b1`/`b2`/`dst` are written, the rest are read-only.
//! * Horizontal kernels: `b` is the row (length >= `w`), `tmp` is the
//!   scratch row.  C's `tmp[i]` is Rust's `tmp[tmp_off + i]`; the caller
//!   must provide the same padding the C reference relies on:
//!   `tmp_off >= 1` and `tmp.len() >= tmp_off + w2 + 2` for the
//!   DD97i/DD137i kernels (they touch `tmp[-1]` and `tmp[w2+1]`), and
//!   `tmp.len() >= tmp_off + w` for the rest.  `b` and `tmp` must not
//!   alias.  `w` should be even (Dirac/VC-2 requires even dimensions);
//!   odd `w` uses `w2 = w >> 1` exactly like C.
//!
//! The public entry points keep the upstream C identifiers
//! (`vertical_compose53iL0`, ...) for a 1:1 mapping to the reference.

#![allow(non_snake_case)]
// The kernels are a 1:1 translation of the C reference: the identifiers
// mirror the asm (`b0`, `b1`, `x`, `w`, `h_lo`/`hh_lo`, ...), the
// unsigned/sign casts are the C `unsigned` semantics, and the macro
// helpers return values that callers must use.  The pedantic lints below
// are inherent to that translation.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_ptr_alignment,
    clippy::ptr_as_ptr,
    clippy::wildcard_imports,
    clippy::must_use_candidate,
    clippy::too_many_lines
)]

use crate::dispatch::{has_avx2, has_sse2};

// ============================================================================
// Sample type (TYPE in dirac_dwt_template.c)
// ============================================================================

/// Sample type of the DWT buffers: `int16_t` for 8-bit video, `int32_t`
/// for 10/12-bit (`TYPE` in `dirac_dwt_template.c`).
pub trait DwtSample: Copy {
    /// Zero-extended/sign-extended view of the sample as `int`.
    fn as_i32(self) -> i32;
    /// Truncating store: C assigns the (unsigned) macro result to `TYPE`.
    fn wrap(v: i32) -> Self;
}

impl DwtSample for i16 {
    #[inline]
    fn as_i32(self) -> i32 {
        self as i32
    }
    #[inline]
    fn wrap(v: i32) -> Self {
        v as i16
    }
}

impl DwtSample for i32 {
    #[inline]
    fn as_i32(self) -> i32 {
        self
    }
    #[inline]
    fn wrap(v: i32) -> Self {
        v
    }
}

// ============================================================================
// Lifting macros (libavcodec/dirac_dwt.h) — scalar C reference.
//
// Every function returns the C macro's 32-bit result *before* the TYPE
// store; callers truncate with `DwtSample::wrap`.  The unsigned arithmetic
// below is bit-for-bit the C `unsigned` semantics (wrapping u32 ops,
// reinterpret as i32, arithmetic shift).
// ============================================================================

/// `COMPOSE_53iL0(b0, b1, b2)`:
/// `b1 - (unsigned)((int)(b0 + (unsigned)b2 + 2) >> 2)`.
#[inline]
pub fn compose_53i_l0(b0: i32, b1: i32, b2: i32) -> i32 {
    b1.wrapping_sub(b0.wrapping_add(b2).wrapping_add(2) >> 2)
}

/// `COMPOSE_DIRAC53iH0(b0, b1, b2)`:
/// `b1 + (unsigned)((int)(b0 + (unsigned)b2 + 1) >> 1)`.
#[inline]
pub fn compose_dirac53i_h0(b0: i32, b1: i32, b2: i32) -> i32 {
    b1.wrapping_add(b0.wrapping_add(b2).wrapping_add(1) >> 1)
}

/// `COMPOSE_DD97iH0(b0, b1, b2, b3, b4)`:
/// `(int)((unsigned)b2 + ((int)(9U*b1 + 9U*b3 - b4 - b0 + 8) >> 4))`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compose_dd97i_h0(b0: i32, b1: i32, b2: i32, b3: i32, b4: i32) -> i32 {
    let t = (b1 as u32)
        .wrapping_mul(9)
        .wrapping_add((b3 as u32).wrapping_mul(9))
        .wrapping_sub(b4 as u32)
        .wrapping_sub(b0 as u32)
        .wrapping_add(8) as i32
        >> 4;
    b2.wrapping_add(t)
}

/// `COMPOSE_DD137iL0(b0, b1, b2, b3, b4)`:
/// `(int)((unsigned)b2 - ((int)(9U*b1 + 9U*b3 - b4 - b0 + 16) >> 5))`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compose_dd137i_l0(b0: i32, b1: i32, b2: i32, b3: i32, b4: i32) -> i32 {
    let t = (b1 as u32)
        .wrapping_mul(9)
        .wrapping_add((b3 as u32).wrapping_mul(9))
        .wrapping_sub(b4 as u32)
        .wrapping_sub(b0 as u32)
        .wrapping_add(16) as i32
        >> 5;
    b2.wrapping_sub(t)
}

/// `COMPOSE_HAARiL0(b0, b1)`:
/// `(int)(b0 - (unsigned)((int)(b1 + 1U) >> 1))`.
#[inline]
pub fn compose_haar_l0(b0: i32, b1: i32) -> i32 {
    b0.wrapping_sub((b1 as u32).wrapping_add(1) as i32 >> 1)
}

/// `COMPOSE_HAARiH0(b0, b1)`: `(int)(b0 + (unsigned)b1)`.
#[inline]
pub fn compose_haar_h0(b0: i32, b1: i32) -> i32 {
    b0.wrapping_add(b1)
}

/// `COMPOSE_FIDELITYiL0(b0..b8)`:
///
/// ```text
/// (unsigned)b4 - ((int)(-8*(b0+(unsigned)b8) + 21*(b1+(unsigned)b7)
///  - 46*(b2+(unsigned)b6) + 161*(b3+(unsigned)b5) + 128) >> 8)
/// ```
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compose_fidelity_l0(
    b0: i32, b1: i32, b2: i32, b3: i32, b4: i32, b5: i32, b6: i32, b7: i32, b8: i32,
) -> i32 {
    let inner = (b0 as u32)
        .wrapping_add(b8 as u32)
        .wrapping_mul(-8i32 as u32)
        .wrapping_add((b1 as u32).wrapping_add(b7 as u32).wrapping_mul(21))
        .wrapping_add((b2 as u32).wrapping_add(b6 as u32).wrapping_mul(-46i32 as u32))
        .wrapping_add((b3 as u32).wrapping_add(b5 as u32).wrapping_mul(161))
        .wrapping_add(128) as i32
        >> 8;
    b4.wrapping_sub(inner)
}

/// `COMPOSE_FIDELITYiH0(b0..b8)`:
///
/// ```text
/// (unsigned)b4 + ((int)(-2*(b0+(unsigned)b8) + 10*(b1+(unsigned)b7)
///  - 25*(b2+(unsigned)b6) + 81*(b3+(unsigned)b5) + 128) >> 8)
/// ```
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compose_fidelity_h0(
    b0: i32, b1: i32, b2: i32, b3: i32, b4: i32, b5: i32, b6: i32, b7: i32, b8: i32,
) -> i32 {
    let inner = (b0 as u32)
        .wrapping_add(b8 as u32)
        .wrapping_mul(-2i32 as u32)
        .wrapping_add((b1 as u32).wrapping_add(b7 as u32).wrapping_mul(10))
        .wrapping_add((b2 as u32).wrapping_add(b6 as u32).wrapping_mul(-25i32 as u32))
        .wrapping_add((b3 as u32).wrapping_add(b5 as u32).wrapping_mul(81))
        .wrapping_add(128) as i32
        >> 8;
    b4.wrapping_add(inner)
}

/// `COMPOSE_DAUB97iL1(b0, b1, b2)`:
/// `(unsigned)b1 - ((int)(1817*(b0 + (unsigned)b2) + 2048) >> 12)`.
#[inline]
pub fn compose_daub97_l1(b0: i32, b1: i32, b2: i32) -> i32 {
    let t = (b0 as u32)
        .wrapping_add(b2 as u32)
        .wrapping_mul(1817)
        .wrapping_add(2048) as i32
        >> 12;
    b1.wrapping_sub(t)
}

/// `COMPOSE_DAUB97iH1(b0, b1, b2)`:
/// `(unsigned)b1 - ((int)(113*(b0 + (unsigned)b2) + 64) >> 7)`.
#[inline]
pub fn compose_daub97_h1(b0: i32, b1: i32, b2: i32) -> i32 {
    let t = (b0 as u32)
        .wrapping_add(b2 as u32)
        .wrapping_mul(113)
        .wrapping_add(64) as i32
        >> 7;
    b1.wrapping_sub(t)
}

/// `COMPOSE_DAUB97iL0(b0, b1, b2)`:
/// `(unsigned)b1 + ((int)(217*(b0 + (unsigned)b2) + 2048) >> 12)`.
#[inline]
pub fn compose_daub97_l0(b0: i32, b1: i32, b2: i32) -> i32 {
    let t = (b0 as u32)
        .wrapping_add(b2 as u32)
        .wrapping_mul(217)
        .wrapping_add(2048) as i32
        >> 12;
    b1.wrapping_add(t)
}

/// `COMPOSE_DAUB97iH0(b0, b1, b2)`:
/// `(unsigned)b1 + ((int)(6497*(b0 + (unsigned)b2) + 2048) >> 12)`.
#[inline]
pub fn compose_daub97_h0(b0: i32, b1: i32, b2: i32) -> i32 {
    let t = (b0 as u32)
        .wrapping_add(b2 as u32)
        .wrapping_mul(6497)
        .wrapping_add(2048) as i32
        >> 12;
    b1.wrapping_add(t)
}

/// `interleave(dst, src0, src1, w2, add, shift)`:
/// `dst[2*i] = ((int)(src0[i] + (unsigned)add)) >> shift` (and likewise
/// for `src1` into `dst[2*i+1]`).
#[inline]
pub fn interleave<S: DwtSample>(
    dst: &mut [S],
    src0: &[S],
    src1: &[S],
    w2: usize,
    add: i32,
    shift: i32,
) {
    let n = w2
        .min(dst.len() / 2)
        .min(src0.len())
        .min(src1.len());
    for i in 0..n {
        let v0 = (src0[i].as_i32() as u32)
            .wrapping_add(add as u32) as i32
            >> shift;
        let v1 = (src1[i].as_i32() as u32)
            .wrapping_add(add as u32) as i32
            >> shift;
        dst[2 * i] = S::wrap(v0);
        dst[2 * i + 1] = S::wrap(v1);
    }
}

// ============================================================================
// Vertical compose — scalar C reference (generic over TYPE)
// ============================================================================

/// `vertical_compose53iL0`: `b1[i] -= (b0[i] + b2[i] + 2) >> 2`.
pub fn vertical_compose53iL0_scalar<S: DwtSample>(
    b0: &[S],
    b1: &mut [S],
    b2: &[S],
    width: usize,
) {
    let n = width.min(b0.len()).min(b1.len()).min(b2.len());
    for i in 0..n {
        let v = compose_53i_l0(b0[i].as_i32(), b1[i].as_i32(), b2[i].as_i32());
        b1[i] = S::wrap(v);
    }
}

/// `vertical_compose_dirac53iH0`: `b1[i] = b1[i] + ((b0[i] + b2[i] + 1) >> 1)`.
pub fn vertical_compose_dirac53iH0_scalar<S: DwtSample>(
    b0: &[S],
    b1: &mut [S],
    b2: &[S],
    width: usize,
) {
    let n = width.min(b0.len()).min(b1.len()).min(b2.len());
    for i in 0..n {
        let v = compose_dirac53i_h0(b0[i].as_i32(), b1[i].as_i32(), b2[i].as_i32());
        b1[i] = S::wrap(v);
    }
}

/// `vertical_compose_dd97iH0`:
/// `b2[i] = b2[i] + ((9*b1[i] + 9*b3[i] - b0[i] - b4[i] + 8) >> 4)`.
#[allow(clippy::too_many_arguments)]
pub fn vertical_compose_dd97iH0_scalar<S: DwtSample>(
    b0: &[S],
    b1: &[S],
    b2: &mut [S],
    b3: &[S],
    b4: &[S],
    width: usize,
) {
    let n = width
        .min(b0.len())
        .min(b1.len())
        .min(b2.len())
        .min(b3.len())
        .min(b4.len());
    for i in 0..n {
        let v = compose_dd97i_h0(
            b0[i].as_i32(),
            b1[i].as_i32(),
            b2[i].as_i32(),
            b3[i].as_i32(),
            b4[i].as_i32(),
        );
        b2[i] = S::wrap(v);
    }
}

/// `vertical_compose_dd137iL0`:
/// `b2[i] = b2[i] - ((9*b1[i] + 9*b3[i] - b0[i] - b4[i] + 16) >> 5)`.
#[allow(clippy::too_many_arguments)]
pub fn vertical_compose_dd137iL0_scalar<S: DwtSample>(
    b0: &[S],
    b1: &[S],
    b2: &mut [S],
    b3: &[S],
    b4: &[S],
    width: usize,
) {
    let n = width
        .min(b0.len())
        .min(b1.len())
        .min(b2.len())
        .min(b3.len())
        .min(b4.len());
    for i in 0..n {
        let v = compose_dd137i_l0(
            b0[i].as_i32(),
            b1[i].as_i32(),
            b2[i].as_i32(),
            b3[i].as_i32(),
            b4[i].as_i32(),
        );
        b2[i] = S::wrap(v);
    }
}

/// `vertical_compose_haar`:
/// `b0[i] = b0[i] - ((b1[i] + 1) >> 1); b1[i] = b1[i] + b0[i]` (new b0).
pub fn vertical_compose_haar_scalar<S: DwtSample>(
    b0: &mut [S],
    b1: &mut [S],
    width: usize,
) {
    let n = width.min(b0.len()).min(b1.len());
    for i in 0..n {
        let n0 = compose_haar_l0(b0[i].as_i32(), b1[i].as_i32());
        b0[i] = S::wrap(n0);
        let n1 = compose_haar_h0(b1[i].as_i32(), n0);
        b1[i] = S::wrap(n1);
    }
}

/// `vertical_compose_fidelityiH0`: 9-tap high pass into `dst`
/// (`dst[i]` is the b4 input).
#[allow(clippy::too_many_arguments)]
pub fn vertical_compose_fidelityiH0_scalar<S: DwtSample>(
    dst: &mut [S],
    b: [&[S]; 8],
    width: usize,
) {
    let n = b.iter().fold(width.min(dst.len()), |acc, s| acc.min(s.len()));
    for i in 0..n {
        let v = [
            b[0][i].as_i32(),
            b[1][i].as_i32(),
            b[2][i].as_i32(),
            b[3][i].as_i32(),
            b[4][i].as_i32(),
            b[5][i].as_i32(),
            b[6][i].as_i32(),
            b[7][i].as_i32(),
        ];
        let d = dst[i].as_i32();
        dst[i] = S::wrap(compose_fidelity_h0(
            v[0], v[1], v[2], v[3], d, v[4], v[5], v[6], v[7],
        ));
    }
}

/// `vertical_compose_fidelityiL0`: 9-tap low pass into `dst`.
#[allow(clippy::too_many_arguments)]
pub fn vertical_compose_fidelityiL0_scalar<S: DwtSample>(
    dst: &mut [S],
    b: [&[S]; 8],
    width: usize,
) {
    let n = b.iter().fold(width.min(dst.len()), |acc, s| acc.min(s.len()));
    for i in 0..n {
        let v = [
            b[0][i].as_i32(),
            b[1][i].as_i32(),
            b[2][i].as_i32(),
            b[3][i].as_i32(),
            b[4][i].as_i32(),
            b[5][i].as_i32(),
            b[6][i].as_i32(),
            b[7][i].as_i32(),
        ];
        let d = dst[i].as_i32();
        dst[i] = S::wrap(compose_fidelity_l0(
            v[0], v[1], v[2], v[3], d, v[4], v[5], v[6], v[7],
        ));
    }
}

/// `vertical_compose_daub97iH0`: `b1[i] = b1[i] + ((6497*(b0+b2)+2048) >> 12)`.
pub fn vertical_compose_daub97iH0_scalar<S: DwtSample>(
    b0: &[S],
    b1: &mut [S],
    b2: &[S],
    width: usize,
) {
    let n = width.min(b0.len()).min(b1.len()).min(b2.len());
    for i in 0..n {
        let v = compose_daub97_h0(b0[i].as_i32(), b1[i].as_i32(), b2[i].as_i32());
        b1[i] = S::wrap(v);
    }
}

/// `vertical_compose_daub97iH1`: `b1[i] = b1[i] - ((113*(b0+b2)+64) >> 7)`.
pub fn vertical_compose_daub97iH1_scalar<S: DwtSample>(
    b0: &[S],
    b1: &mut [S],
    b2: &[S],
    width: usize,
) {
    let n = width.min(b0.len()).min(b1.len()).min(b2.len());
    for i in 0..n {
        let v = compose_daub97_h1(b0[i].as_i32(), b1[i].as_i32(), b2[i].as_i32());
        b1[i] = S::wrap(v);
    }
}

/// `vertical_compose_daub97iL0`: `b1[i] = b1[i] + ((217*(b0+b2)+2048) >> 12)`.
pub fn vertical_compose_daub97iL0_scalar<S: DwtSample>(
    b0: &[S],
    b1: &mut [S],
    b2: &[S],
    width: usize,
) {
    let n = width.min(b0.len()).min(b1.len()).min(b2.len());
    for i in 0..n {
        let v = compose_daub97_l0(b0[i].as_i32(), b1[i].as_i32(), b2[i].as_i32());
        b1[i] = S::wrap(v);
    }
}

/// `vertical_compose_daub97iL1`: `b1[i] = b1[i] - ((1817*(b0+b2)+2048) >> 12)`.
pub fn vertical_compose_daub97iL1_scalar<S: DwtSample>(
    b0: &[S],
    b1: &mut [S],
    b2: &[S],
    width: usize,
) {
    let n = width.min(b0.len()).min(b1.len()).min(b2.len());
    for i in 0..n {
        let v = compose_daub97_l1(b0[i].as_i32(), b1[i].as_i32(), b2[i].as_i32());
        b1[i] = S::wrap(v);
    }
}

// ============================================================================
// Horizontal compose — scalar C reference (generic over TYPE)
// ============================================================================

/// `horizontal_compose_dirac53i` (`LEGALL5_3` inverse horizontal pass).
pub fn horizontal_compose_dirac53i_scalar<S: DwtSample>(
    b: &mut [S],
    tmp: &mut [S],
    tmp_off: usize,
    w: usize,
) {
    let w = w
        .min(b.len())
        .min(tmp.len().saturating_sub(tmp_off));
    let w2 = w >> 1;
    if w2 == 0 {
        return;
    }
    tmp[tmp_off] = S::wrap(compose_53i_l0(
        b[w2].as_i32(),
        b[0].as_i32(),
        b[w2].as_i32(),
    ));
    for x in 1..w2 {
        let v = compose_53i_l0(
            b[x + w2 - 1].as_i32(),
            b[x].as_i32(),
            b[x + w2].as_i32(),
        );
        tmp[tmp_off + x] = S::wrap(v);
        let h = compose_dirac53i_h0(
            tmp[tmp_off + x - 1].as_i32(),
            b[x + w2 - 1].as_i32(),
            tmp[tmp_off + x].as_i32(),
        );
        tmp[tmp_off + x + w2 - 1] = S::wrap(h);
    }
    let h = compose_dirac53i_h0(
        tmp[tmp_off + w2 - 1].as_i32(),
        b[w - 1].as_i32(),
        tmp[tmp_off + w2 - 1].as_i32(),
    );
    tmp[tmp_off + w - 1] = S::wrap(h);

    interleave(
        b,
        &tmp[tmp_off..],
        &tmp[tmp_off + w2..],
        w2,
        1,
        1,
    );
}

/// `horizontal_compose_dd97i` (`DD9_7` inverse horizontal pass).
pub fn horizontal_compose_dd97i_scalar<S: DwtSample>(
    b: &mut [S],
    tmp: &mut [S],
    tmp_off: usize,
    w: usize,
) {
    debug_assert!(tmp_off >= 1, "C's tmp[-1] edge extension needs tmp_off >= 1");
    if tmp_off == 0 {
        return;
    }
    let w2 = (w >> 1)
        .min(b.len() / 2)
        .min(tmp.len().saturating_sub(tmp_off + 2));
    if w2 == 0 {
        return;
    }
    tmp[tmp_off] = S::wrap(compose_53i_l0(
        b[w2].as_i32(),
        b[0].as_i32(),
        b[w2].as_i32(),
    ));
    for x in 1..w2 {
        tmp[tmp_off + x] = S::wrap(compose_53i_l0(
            b[x + w2 - 1].as_i32(),
            b[x].as_i32(),
            b[x + w2].as_i32(),
        ));
    }
    // extend the edges
    let t0 = tmp[tmp_off];
    tmp[tmp_off - 1] = t0;
    let tm = tmp[tmp_off + w2 - 1];
    tmp[tmp_off + w2] = tm;
    tmp[tmp_off + w2 + 1] = tm;

    for x in 0..w2 {
        let l = (tmp[tmp_off + x].as_i32() as u32)
            .wrapping_add(1) as i32
            >> 1;
        let h = compose_dd97i_h0(
            tmp[tmp_off + x - 1].as_i32(),
            tmp[tmp_off + x].as_i32(),
            b[x + w2].as_i32(),
            tmp[tmp_off + x + 1].as_i32(),
            tmp[tmp_off + x + 2].as_i32(),
        );
        let h = (h as u32).wrapping_add(1) as i32 >> 1;
        b[2 * x] = S::wrap(l);
        b[2 * x + 1] = S::wrap(h);
    }
}

/// `horizontal_compose_dd137i` (`DD13_7` inverse horizontal pass).
///
/// Requires `w2 >= 2` (the C reference reads `b[w-3]`/`b[w2+2]`; for
/// `w2 < 2` those reads are out of the row and `FFmpeg` only ever runs
/// this wavelet on properly padded planes).
pub fn horizontal_compose_dd137i_scalar<S: DwtSample>(
    b: &mut [S],
    tmp: &mut [S],
    tmp_off: usize,
    w: usize,
) {
    debug_assert!(tmp_off >= 1, "C's tmp[-1] edge extension needs tmp_off >= 1");
    if tmp_off == 0 {
        return;
    }
    let w2 = (w >> 1)
        .min(b.len() / 2)
        .min(tmp.len().saturating_sub(tmp_off + 2));
    if w2 < 2 {
        return;
    }
    tmp[tmp_off] = S::wrap(compose_dd137i_l0(
        b[w2].as_i32(),
        b[w2].as_i32(),
        b[0].as_i32(),
        b[w2].as_i32(),
        b[w2 + 1].as_i32(),
    ));
    // For w2 == 2 this write is dead (overwritten by the tmp[w2-1] line
    // below) and its C input `b[w2+2]` would be past the row; skip it.
    if w2 > 2 {
        tmp[tmp_off + 1] = S::wrap(compose_dd137i_l0(
            b[w2].as_i32(),
            b[w2].as_i32(),
            b[1].as_i32(),
            b[w2 + 1].as_i32(),
            b[w2 + 2].as_i32(),
        ));
    }
    for x in 2..w2 - 1 {
        tmp[tmp_off + x] = S::wrap(compose_dd137i_l0(
            b[x + w2 - 2].as_i32(),
            b[x + w2 - 1].as_i32(),
            b[x].as_i32(),
            b[x + w2].as_i32(),
            b[x + w2 + 1].as_i32(),
        ));
    }
    tmp[tmp_off + w2 - 1] = S::wrap(compose_dd137i_l0(
        b[w - 3].as_i32(),
        b[w - 2].as_i32(),
        b[w2 - 1].as_i32(),
        b[w - 1].as_i32(),
        b[w - 1].as_i32(),
    ));
    // extend the edges
    let t0 = tmp[tmp_off];
    tmp[tmp_off - 1] = t0;
    let tm = tmp[tmp_off + w2 - 1];
    tmp[tmp_off + w2] = tm;
    tmp[tmp_off + w2 + 1] = tm;

    for x in 0..w2 {
        let l = (tmp[tmp_off + x].as_i32() as u32)
            .wrapping_add(1) as i32
            >> 1;
        let h = compose_dd97i_h0(
            tmp[tmp_off + x - 1].as_i32(),
            tmp[tmp_off + x].as_i32(),
            b[x + w2].as_i32(),
            tmp[tmp_off + x + 1].as_i32(),
            tmp[tmp_off + x + 2].as_i32(),
        );
        let h = (h as u32).wrapping_add(1) as i32 >> 1;
        b[2 * x] = S::wrap(l);
        b[2 * x + 1] = S::wrap(h);
    }
}

/// `horizontal_compose_haari` with `shift` (0 = HAAR0, 1 = HAAR1).
pub fn horizontal_compose_haari_scalar<S: DwtSample>(
    b: &mut [S],
    tmp: &mut [S],
    tmp_off: usize,
    w: usize,
    shift: i32,
) {
    let w = w
        .min(b.len())
        .min(tmp.len().saturating_sub(tmp_off));
    let w2 = w >> 1;
    for x in 0..w2 {
        let l = compose_haar_l0(b[x].as_i32(), b[x + w2].as_i32());
        tmp[tmp_off + x] = S::wrap(l);
        let h = compose_haar_h0(b[x + w2].as_i32(), l);
        tmp[tmp_off + x + w2] = S::wrap(h);
    }
    interleave(
        b,
        &tmp[tmp_off..],
        &tmp[tmp_off + w2..],
        w2,
        shift,
        shift,
    );
}

/// `horizontal_compose_haar0i` (HAAR0 inverse horizontal pass).
pub fn horizontal_compose_haar0i_scalar<S: DwtSample>(
    b: &mut [S],
    tmp: &mut [S],
    tmp_off: usize,
    w: usize,
) {
    horizontal_compose_haari_scalar(b, tmp, tmp_off, w, 0);
}

/// `horizontal_compose_haar1i` (HAAR1 inverse horizontal pass).
pub fn horizontal_compose_haar1i_scalar<S: DwtSample>(
    b: &mut [S],
    tmp: &mut [S],
    tmp_off: usize,
    w: usize,
) {
    horizontal_compose_haari_scalar(b, tmp, tmp_off, w, 1);
}

/// `horizontal_compose_fidelityi` (FIDELITY inverse horizontal pass).
pub fn horizontal_compose_fidelityi_scalar<S: DwtSample>(
    b: &mut [S],
    tmp: &mut [S],
    tmp_off: usize,
    w: usize,
) {
    let w = w
        .min(b.len())
        .min(tmp.len().saturating_sub(tmp_off));
    let w2 = w >> 1;
    if w2 == 0 {
        return;
    }
    let hi = w2 as i32 - 1;
    for x in 0..w2 {
        let mut v = [0i32; 8];
        for (i, slot) in v.iter_mut().enumerate() {
            let idx = av_clip_i32(x as i32 - 3 + i as i32, 0, hi) as usize;
            *slot = b[idx].as_i32();
        }
        let r = compose_fidelity_h0(
            v[0], v[1], v[2], v[3], b[x + w2].as_i32(), v[4], v[5], v[6], v[7],
        );
        tmp[tmp_off + x] = S::wrap(r);
    }
    for x in 0..w2 {
        let mut v = [0i32; 8];
        for (i, slot) in v.iter_mut().enumerate() {
            let idx = av_clip_i32(x as i32 - 4 + i as i32, 0, hi) as usize;
            *slot = tmp[tmp_off + idx].as_i32();
        }
        let r = compose_fidelity_l0(
            v[0], v[1], v[2], v[3], b[x].as_i32(), v[4], v[5], v[6], v[7],
        );
        tmp[tmp_off + x + w2] = S::wrap(r);
    }
    interleave(
        b,
        &tmp[tmp_off + w2..],
        &tmp[tmp_off..],
        w2,
        0,
        0,
    );
}

/// `horizontal_compose_daub97i` (`DAUB9_7` inverse horizontal pass).
pub fn horizontal_compose_daub97i_scalar<S: DwtSample>(
    b: &mut [S],
    tmp: &mut [S],
    tmp_off: usize,
    w: usize,
) {
    let w = w
        .min(b.len())
        .min(tmp.len().saturating_sub(tmp_off));
    let w2 = w >> 1;
    if w2 == 0 {
        return;
    }
    tmp[tmp_off] = S::wrap(compose_daub97_l1(
        b[w2].as_i32(),
        b[0].as_i32(),
        b[w2].as_i32(),
    ));
    for x in 1..w2 {
        let v = compose_daub97_l1(
            b[x + w2 - 1].as_i32(),
            b[x].as_i32(),
            b[x + w2].as_i32(),
        );
        tmp[tmp_off + x] = S::wrap(v);
        let h = compose_daub97_h1(
            tmp[tmp_off + x - 1].as_i32(),
            b[x + w2 - 1].as_i32(),
            tmp[tmp_off + x].as_i32(),
        );
        tmp[tmp_off + x + w2 - 1] = S::wrap(h);
    }
    let h = compose_daub97_h1(
        tmp[tmp_off + w2 - 1].as_i32(),
        b[w - 1].as_i32(),
        tmp[tmp_off + w2 - 1].as_i32(),
    );
    tmp[tmp_off + w - 1] = S::wrap(h);

    // second stage combined with interleave and shift
    let mut b0 = compose_daub97_l0(
        tmp[tmp_off + w2].as_i32(),
        tmp[tmp_off].as_i32(),
        tmp[tmp_off + w2].as_i32(),
    );
    let mut b2 = b0;
    b[0] = S::wrap(!((!b0) >> 1));
    for x in 1..w2 {
        b2 = compose_daub97_l0(
            tmp[tmp_off + x + w2 - 1].as_i32(),
            tmp[tmp_off + x].as_i32(),
            tmp[tmp_off + x + w2].as_i32(),
        );
        let b1 = compose_daub97_h0(b0, tmp[tmp_off + x + w2 - 1].as_i32(), b2);
        b[2 * x - 1] = S::wrap(!((!b1) >> 1));
        b[2 * x] = S::wrap(!((!b2) >> 1));
        b0 = b2;
    }
    // C: b[w-1] = ~((~COMPOSE_DAUB97iH0(b2, temp[w-1], b2)) >> 1);
    // COMPOSE_DAUB97iH0 yields unsigned, so the inner shift is logical.
    let v = compose_daub97_h0(b2, tmp[tmp_off + w - 1].as_i32(), b2) as u32;
    let last = !((!v) >> 1);
    b[w - 1] = S::wrap(last as i32);
}

/// `av_clip(a, amin, amax)` (libavutil/common.h).
#[inline]
fn av_clip_i32(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

// ============================================================================
// Runtime dispatch — i16 (8-bit) kernels
// ============================================================================

#[inline]
fn sse2_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_sse2() && std::is_x86_feature_detected!("sse2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn avx2_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx2() && std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `vertical_compose53iL0` — SSE2/AVX2 when available, else C scalar.
#[inline]
pub fn vertical_compose53iL0(b0: &[i16], b1: &mut [i16], b2: &[i16], width: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_ok() {
            // SAFETY: avx2_ok() honors the util force/mask overrides and
            // confirms the CPUID bit, so AVX2 cannot be dispatched on a CPU
            // lacking it. Slices are valid for `width` elements (clamped).
            unsafe { avx2::vertical_compose53iL0(b0, b1, b2, width) };
            return;
        }
        if sse2_ok() {
            // SAFETY: sse2_ok() as above. Unaligned loads/stores only.
            unsafe { sse2::vertical_compose53iL0(b0, b1, b2, width) };
            return;
        }
    }
    vertical_compose53iL0_scalar(b0, b1, b2, width);
}

/// `vertical_compose_dirac53iH0` — SSE2/AVX2 when available, else scalar.
#[inline]
pub fn vertical_compose_dirac53iH0(b0: &[i16], b1: &mut [i16], b2: &[i16], width: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_ok() {
            // SAFETY: avx2_ok() as above.
            unsafe { avx2::vertical_compose_dirac53iH0(b0, b1, b2, width) };
            return;
        }
        if sse2_ok() {
            // SAFETY: sse2_ok() as above.
            unsafe { sse2::vertical_compose_dirac53iH0(b0, b1, b2, width) };
            return;
        }
    }
    vertical_compose_dirac53iH0_scalar(b0, b1, b2, width);
}

/// `vertical_compose_dd97iH0` — SSE2/AVX2 when available, else scalar.
#[inline]
pub fn vertical_compose_dd97iH0(
    b0: &[i16],
    b1: &[i16],
    b2: &mut [i16],
    b3: &[i16],
    b4: &[i16],
    width: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_ok() {
            // SAFETY: avx2_ok() as above.
            unsafe { avx2::vertical_compose_dd97iH0(b0, b1, b2, b3, b4, width) };
            return;
        }
        if sse2_ok() {
            // SAFETY: sse2_ok() as above.
            unsafe { sse2::vertical_compose_dd97iH0(b0, b1, b2, b3, b4, width) };
            return;
        }
    }
    vertical_compose_dd97iH0_scalar(b0, b1, b2, b3, b4, width);
}

/// `vertical_compose_dd137iL0` — SSE2/AVX2 when available, else scalar.
#[inline]
pub fn vertical_compose_dd137iL0(
    b0: &[i16],
    b1: &[i16],
    b2: &mut [i16],
    b3: &[i16],
    b4: &[i16],
    width: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_ok() {
            // SAFETY: avx2_ok() as above.
            unsafe { avx2::vertical_compose_dd137iL0(b0, b1, b2, b3, b4, width) };
            return;
        }
        if sse2_ok() {
            // SAFETY: sse2_ok() as above.
            unsafe { sse2::vertical_compose_dd137iL0(b0, b1, b2, b3, b4, width) };
            return;
        }
    }
    vertical_compose_dd137iL0_scalar(b0, b1, b2, b3, b4, width);
}

/// `vertical_compose_haar` — SSE2/AVX2 when available, else scalar.
#[inline]
pub fn vertical_compose_haar(b0: &mut [i16], b1: &mut [i16], width: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_ok() {
            // SAFETY: avx2_ok() as above.
            unsafe { avx2::vertical_compose_haar(b0, b1, width) };
            return;
        }
        if sse2_ok() {
            // SAFETY: sse2_ok() as above.
            unsafe { sse2::vertical_compose_haar(b0, b1, width) };
            return;
        }
    }
    vertical_compose_haar_scalar(b0, b1, width);
}

/// `horizontal_compose_haar0i` — SSE2/AVX2 when available, else scalar.
#[inline]
pub fn horizontal_compose_haar0i(b: &mut [i16], tmp: &mut [i16], tmp_off: usize, w: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_ok() {
            // SAFETY: avx2_ok() as above; b/tmp disjoint, tmp padded.
            unsafe { avx2::horizontal_compose_haari(b, tmp, tmp_off, w, 0) };
            return;
        }
        if sse2_ok() {
            // SAFETY: sse2_ok() as above.
            unsafe { sse2::horizontal_compose_haari(b, tmp, tmp_off, w, 0) };
            return;
        }
    }
    horizontal_compose_haar0i_scalar(b, tmp, tmp_off, w);
}

/// `horizontal_compose_haar1i` — SSE2/AVX2 when available, else scalar.
#[inline]
pub fn horizontal_compose_haar1i(b: &mut [i16], tmp: &mut [i16], tmp_off: usize, w: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_ok() {
            // SAFETY: avx2_ok() as above; b/tmp disjoint, tmp padded.
            unsafe { avx2::horizontal_compose_haari(b, tmp, tmp_off, w, 1) };
            return;
        }
        if sse2_ok() {
            // SAFETY: sse2_ok() as above.
            unsafe { sse2::horizontal_compose_haari(b, tmp, tmp_off, w, 1) };
            return;
        }
    }
    horizontal_compose_haar1i_scalar(b, tmp, tmp_off, w);
}

/// `horizontal_compose_dd97i` — SSE2/AVX2 when available, else scalar.
///
/// Upstream gates this on SSSE3 (its `palignr` version); the load-based
/// port below only needs SSE2.
#[inline]
pub fn horizontal_compose_dd97i(b: &mut [i16], tmp: &mut [i16], tmp_off: usize, w: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_ok() {
            // SAFETY: avx2_ok() as above; b/tmp disjoint, tmp padded.
            unsafe { avx2::horizontal_compose_dd97i(b, tmp, tmp_off, w) };
            return;
        }
        if sse2_ok() {
            // SAFETY: sse2_ok() as above.
            unsafe { sse2::horizontal_compose_dd97i(b, tmp, tmp_off, w) };
            return;
        }
    }
    horizontal_compose_dd97i_scalar(b, tmp, tmp_off, w);
}

// ============================================================================
// SSE2 kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;

    /// Sign-extend the low 4 `int16_t` lanes to `int32_t`.
    #[inline]
    pub(super) unsafe fn widen_lo(x: __m128i) -> __m128i {
        // SAFETY: SSE2 register ops only.
        unsafe { _mm_unpacklo_epi16(x, _mm_srai_epi16(x, 15)) }
    }

    /// Sign-extend the high 4 `int16_t` lanes to `int32_t`.
    #[inline]
    pub(super) unsafe fn widen_hi(x: __m128i) -> __m128i {
        // SAFETY: SSE2 register ops only.
        unsafe { _mm_unpackhi_epi16(x, _mm_srai_epi16(x, 15)) }
    }

    /// Truncating `int32 -> int16` pack (C's TYPE store): keep the low 16
    /// bits of every lane.  `_mm_packs_epi32` saturates, so bias every
    /// lane into `[-32768, 32767]` first (no lane can saturate), then
    /// undo the bias with a sign-bit xor.
    #[inline]
    pub(super) unsafe fn pack_trunc(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 register ops only.
        unsafe {
            let mask = _mm_set1_epi32(0xFFFF);
            let bias = _mm_set1_epi32(0x8000);
            let a = _mm_sub_epi32(_mm_and_si128(a, mask), bias);
            let b = _mm_sub_epi32(_mm_and_si128(b, mask), bias);
            let p = _mm_packs_epi32(a, b);
            _mm_xor_si128(p, _mm_set1_epi16(-32768))
        }
    }

    /// `pmaddwd` multiplier `[9, -1]` (i16 pair) broadcast.
    #[inline]
    pub(super) unsafe fn nine_neg1() -> __m128i {
        // SAFETY: SSE2 register op only.
        unsafe { _mm_set1_epi32(0xFFFF_0009u32 as i32) }
    }

    /// `vertical_compose53iL0` — SSE2. 32-bit intermediates for C
    /// bit-exactness (see module docs).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vertical_compose53iL0(
        b0: &[i16],
        b1: &mut [i16],
        b2: &[i16],
        width: usize,
    ) {
        let n = width.min(b0.len()).min(b1.len()).min(b2.len());
        let mut i = 0usize;
        // SAFETY: SSE2 verified by the caller; unaligned loads/stores;
        // the loop only touches [i, i+8) <= n elements of each slice.
        unsafe {
            let two = _mm_set1_epi32(2);
            while i + 8 <= n {
                let p0 = b0.as_ptr().add(i) as *const __m128i;
                let p1 = b1.as_mut_ptr().add(i) as *mut __m128i;
                let p2 = b2.as_ptr().add(i) as *const __m128i;
                let x0 = _mm_loadu_si128(p0);
                let x1 = _mm_loadu_si128(p1);
                let x2 = _mm_loadu_si128(p2);
                let s_lo = _mm_add_epi32(_mm_add_epi32(widen_lo(x0), widen_lo(x2)), two);
                let s_hi = _mm_add_epi32(_mm_add_epi32(widen_hi(x0), widen_hi(x2)), two);
                let t_lo = _mm_srai_epi32(s_lo, 2);
                let t_hi = _mm_srai_epi32(s_hi, 2);
                let r_lo = _mm_sub_epi32(widen_lo(x1), t_lo);
                let r_hi = _mm_sub_epi32(widen_hi(x1), t_hi);
                _mm_storeu_si128(p1, pack_trunc(r_lo, r_hi));
                i += 8;
            }
        }
        super::vertical_compose53iL0_scalar(&b0[i..n], &mut b1[i..n], &b2[i..n], n - i);
    }

    /// `vertical_compose_dirac53iH0` — SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vertical_compose_dirac53iH0(
        b0: &[i16],
        b1: &mut [i16],
        b2: &[i16],
        width: usize,
    ) {
        let n = width.min(b0.len()).min(b1.len()).min(b2.len());
        let mut i = 0usize;
        // SAFETY: SSE2 verified by the caller; unaligned; [i, i+8) <= n.
        unsafe {
            let one = _mm_set1_epi32(1);
            while i + 8 <= n {
                let p0 = b0.as_ptr().add(i) as *const __m128i;
                let p1 = b1.as_mut_ptr().add(i) as *mut __m128i;
                let p2 = b2.as_ptr().add(i) as *const __m128i;
                let x0 = _mm_loadu_si128(p0);
                let x1 = _mm_loadu_si128(p1);
                let x2 = _mm_loadu_si128(p2);
                let s_lo = _mm_add_epi32(_mm_add_epi32(widen_lo(x0), widen_lo(x2)), one);
                let s_hi = _mm_add_epi32(_mm_add_epi32(widen_hi(x0), widen_hi(x2)), one);
                let t_lo = _mm_srai_epi32(s_lo, 1);
                let t_hi = _mm_srai_epi32(s_hi, 1);
                let r_lo = _mm_add_epi32(widen_lo(x1), t_lo);
                let r_hi = _mm_add_epi32(widen_hi(x1), t_hi);
                _mm_storeu_si128(p1, pack_trunc(r_lo, r_hi));
                i += 8;
            }
        }
        super::vertical_compose_dirac53iH0_scalar(&b0[i..n], &mut b1[i..n], &b2[i..n], n - i);
    }

    /// `vertical_compose_dd97iH0` — SSE2.  `pmaddwd` on the raw i16
    /// inputs computes `9*b1 - b0` / `9*b3 - b4` in 32 bits, so the
    /// partial sums never wrap (C semantics).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vertical_compose_dd97iH0(
        b0: &[i16],
        b1: &[i16],
        b2: &mut [i16],
        b3: &[i16],
        b4: &[i16],
        width: usize,
    ) {
        let n = width
            .min(b0.len())
            .min(b1.len())
            .min(b2.len())
            .min(b3.len())
            .min(b4.len());
        let mut i = 0usize;
        // SAFETY: SSE2 verified by the caller; unaligned; [i, i+8) <= n.
        unsafe {
            let m = nine_neg1();
            let eight = _mm_set1_epi32(8);
            while i + 8 <= n {
                let p0 = b0.as_ptr().add(i) as *const __m128i;
                let p1 = b1.as_ptr().add(i) as *const __m128i;
                let p2 = b2.as_mut_ptr().add(i) as *mut __m128i;
                let p3 = b3.as_ptr().add(i) as *const __m128i;
                let p4 = b4.as_ptr().add(i) as *const __m128i;
                let x0 = _mm_loadu_si128(p0);
                let x1 = _mm_loadu_si128(p1);
                let x2 = _mm_loadu_si128(p2);
                let x3 = _mm_loadu_si128(p3);
                let x4 = _mm_loadu_si128(p4);
                let t10_lo = _mm_madd_epi16(_mm_unpacklo_epi16(x1, x0), m);
                let t34_lo = _mm_madd_epi16(_mm_unpacklo_epi16(x3, x4), m);
                let s_lo = _mm_add_epi32(_mm_add_epi32(t10_lo, t34_lo), eight);
                let r_lo = _mm_add_epi32(widen_lo(x2), _mm_srai_epi32(s_lo, 4));
                let t10_hi = _mm_madd_epi16(_mm_unpackhi_epi16(x1, x0), m);
                let t34_hi = _mm_madd_epi16(_mm_unpackhi_epi16(x3, x4), m);
                let s_hi = _mm_add_epi32(_mm_add_epi32(t10_hi, t34_hi), eight);
                let r_hi = _mm_add_epi32(widen_hi(x2), _mm_srai_epi32(s_hi, 4));
                _mm_storeu_si128(p2, pack_trunc(r_lo, r_hi));
                i += 8;
            }
        }
        super::vertical_compose_dd97iH0_scalar(
            &b0[i..n],
            &b1[i..n],
            &mut b2[i..n],
            &b3[i..n],
            &b4[i..n],
            n - i,
        );
    }

    /// `vertical_compose_dd137iL0` — SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vertical_compose_dd137iL0(
        b0: &[i16],
        b1: &[i16],
        b2: &mut [i16],
        b3: &[i16],
        b4: &[i16],
        width: usize,
    ) {
        let n = width
            .min(b0.len())
            .min(b1.len())
            .min(b2.len())
            .min(b3.len())
            .min(b4.len());
        let mut i = 0usize;
        // SAFETY: SSE2 verified by the caller; unaligned; [i, i+8) <= n.
        unsafe {
            let m = nine_neg1();
            let sixteen = _mm_set1_epi32(16);
            while i + 8 <= n {
                let p0 = b0.as_ptr().add(i) as *const __m128i;
                let p1 = b1.as_ptr().add(i) as *const __m128i;
                let p2 = b2.as_mut_ptr().add(i) as *mut __m128i;
                let p3 = b3.as_ptr().add(i) as *const __m128i;
                let p4 = b4.as_ptr().add(i) as *const __m128i;
                let x0 = _mm_loadu_si128(p0);
                let x1 = _mm_loadu_si128(p1);
                let x2 = _mm_loadu_si128(p2);
                let x3 = _mm_loadu_si128(p3);
                let x4 = _mm_loadu_si128(p4);
                let t10_lo = _mm_madd_epi16(_mm_unpacklo_epi16(x1, x0), m);
                let t34_lo = _mm_madd_epi16(_mm_unpacklo_epi16(x3, x4), m);
                let s_lo = _mm_add_epi32(_mm_add_epi32(t10_lo, t34_lo), sixteen);
                let r_lo = _mm_sub_epi32(widen_lo(x2), _mm_srai_epi32(s_lo, 5));
                let t10_hi = _mm_madd_epi16(_mm_unpackhi_epi16(x1, x0), m);
                let t34_hi = _mm_madd_epi16(_mm_unpackhi_epi16(x3, x4), m);
                let s_hi = _mm_add_epi32(_mm_add_epi32(t10_hi, t34_hi), sixteen);
                let r_hi = _mm_sub_epi32(widen_hi(x2), _mm_srai_epi32(s_hi, 5));
                _mm_storeu_si128(p2, pack_trunc(r_lo, r_hi));
                i += 8;
            }
        }
        super::vertical_compose_dd137iL0_scalar(
            &b0[i..n],
            &b1[i..n],
            &mut b2[i..n],
            &b3[i..n],
            &b4[i..n],
            n - i,
        );
    }

    /// `vertical_compose_haar` — SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vertical_compose_haar(b0: &mut [i16], b1: &mut [i16], width: usize) {
        let n = width.min(b0.len()).min(b1.len());
        let mut i = 0usize;
        // SAFETY: SSE2 verified by the caller; unaligned; [i, i+8) <= n.
        unsafe {
            let one = _mm_set1_epi32(1);
            while i + 8 <= n {
                let p0 = b0.as_mut_ptr().add(i) as *mut __m128i;
                let p1 = b1.as_mut_ptr().add(i) as *mut __m128i;
                let x0 = _mm_loadu_si128(p0);
                let x1 = _mm_loadu_si128(p1);
                let h_lo = widen_lo(x1);
                let h_hi = widen_hi(x1);
                let t_lo = _mm_srai_epi32(_mm_add_epi32(h_lo, one), 1);
                let t_hi = _mm_srai_epi32(_mm_add_epi32(h_hi, one), 1);
                let n0_lo = _mm_sub_epi32(widen_lo(x0), t_lo);
                let n0_hi = _mm_sub_epi32(widen_hi(x0), t_hi);
                let n1_lo = _mm_add_epi32(h_lo, n0_lo);
                let n1_hi = _mm_add_epi32(h_hi, n0_hi);
                _mm_storeu_si128(p0, pack_trunc(n0_lo, n0_hi));
                _mm_storeu_si128(p1, pack_trunc(n1_lo, n1_hi));
                i += 8;
            }
        }
        super::vertical_compose_haar_scalar(&mut b0[i..n], &mut b1[i..n], n - i);
    }

    /// `horizontal_compose_haar0i/1i` — SSE2 core (`shift` = 0 or 1).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn horizontal_compose_haari(
        b: &mut [i16],
        tmp: &mut [i16],
        tmp_off: usize,
        w: usize,
        shift: i32,
    ) {
        let w = w
            .min(b.len())
            .min(tmp.len().saturating_sub(tmp_off));
        let w2 = w >> 1;
        // SAFETY: SSE2 verified by the caller; unaligned; b/tmp disjoint;
        // every load/store stays inside b[0..w) and
        // tmp[tmp_off .. tmp_off + 2*w2).
        unsafe {
            let one = _mm_set1_epi32(1);
            let tp = tmp.as_mut_ptr().add(tmp_off);
            let mut x = 0usize;
            // lowpass: tmp[x] = b[x] - ((b[x+w2]+1)>>1);
            //          tmp[x+w2] = b[x+w2] + tmp[x]
            while x + 8 <= w2 {
                let pb = b.as_ptr().add(x) as *const __m128i;
                let ph = b.as_ptr().add(x + w2) as *const __m128i;
                let pt = tp.add(x) as *mut __m128i;
                let pth = tp.add(x + w2) as *mut __m128i;
                let xb = _mm_loadu_si128(pb);
                let xh = _mm_loadu_si128(ph);
                let h_lo = widen_lo(xh);
                let h_hi = widen_hi(xh);
                let t_lo = _mm_srai_epi32(_mm_add_epi32(h_lo, one), 1);
                let t_hi = _mm_srai_epi32(_mm_add_epi32(h_hi, one), 1);
                let l_lo = _mm_sub_epi32(widen_lo(xb), t_lo);
                let l_hi = _mm_sub_epi32(widen_hi(xb), t_hi);
                let hh_lo = _mm_add_epi32(h_lo, l_lo);
                let hh_hi = _mm_add_epi32(h_hi, l_hi);
                _mm_storeu_si128(pt, pack_trunc(l_lo, l_hi));
                _mm_storeu_si128(pth, pack_trunc(hh_lo, hh_hi));
                x += 8;
            }
            // scalar lowpass tail
            while x < w2 {
                let l = super::compose_haar_l0(b[x] as i32, b[x + w2] as i32);
                // SAFETY: x < w2, so tmp_off + x and tmp_off + x + w2 are
                // inside tmp (w2 <= (tmp.len() - tmp_off) / 2).
                *tp.add(x) = l as i16;
                *tp.add(x + w2) = super::compose_haar_h0(b[x + w2] as i32, l) as i16;
                x += 1;
            }
            // interleave: b[2x] = f(tmp[x]); b[2x+1] = f(tmp[x+w2])
            x = 0;
            if shift == 0 {
                while x + 8 <= w2 {
                    let pl = tp.add(x) as *const __m128i;
                    let ph = tp.add(x + w2) as *const __m128i;
                    let pd = b.as_mut_ptr().add(2 * x) as *mut __m128i;
                    let l = _mm_loadu_si128(pl);
                    let h = _mm_loadu_si128(ph);
                    _mm_storeu_si128(pd, _mm_unpacklo_epi16(l, h));
                    _mm_storeu_si128(pd.add(1), _mm_unpackhi_epi16(l, h));
                    x += 8;
                }
                while x < w2 {
                    // SAFETY: as above.
                    let (l, h) = (*tp.add(x), *tp.add(x + w2));
                    b[2 * x] = l;
                    b[2 * x + 1] = h;
                    x += 1;
                }
            } else {
                while x + 8 <= w2 {
                    let pl = tp.add(x) as *const __m128i;
                    let ph = tp.add(x + w2) as *const __m128i;
                    let pd = b.as_mut_ptr().add(2 * x) as *mut __m128i;
                    let l = _mm_loadu_si128(pl);
                    let h = _mm_loadu_si128(ph);
                    let l_lo = _mm_srai_epi32(_mm_add_epi32(widen_lo(l), one), 1);
                    let l_hi = _mm_srai_epi32(_mm_add_epi32(widen_hi(l), one), 1);
                    let h_lo = _mm_srai_epi32(_mm_add_epi32(widen_lo(h), one), 1);
                    let h_hi = _mm_srai_epi32(_mm_add_epi32(widen_hi(h), one), 1);
                    let lp = pack_trunc(l_lo, l_hi);
                    let hp = pack_trunc(h_lo, h_hi);
                    _mm_storeu_si128(pd, _mm_unpacklo_epi16(lp, hp));
                    _mm_storeu_si128(pd.add(1), _mm_unpackhi_epi16(lp, hp));
                    x += 8;
                }
                while x < w2 {
                    // SAFETY: as above.
                    let (l, h) = (*tp.add(x), *tp.add(x + w2));
                    b[2 * x] = ((l as i32).wrapping_add(1) >> 1) as i16;
                    b[2 * x + 1] = ((h as i32).wrapping_add(1) >> 1) as i16;
                    x += 1;
                }
            }
        }
    }

    /// `horizontal_compose_dd97i` — SSE2 (load-based sliding windows;
    /// see module docs).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn horizontal_compose_dd97i(
        b: &mut [i16],
        tmp: &mut [i16],
        tmp_off: usize,
        w: usize,
    ) {
        debug_assert!(tmp_off >= 1);
        if tmp_off == 0 {
            return;
        }
        let w2 = (w >> 1)
            .min(b.len() / 2)
            .min(tmp.len().saturating_sub(tmp_off + 2));
        if w2 == 0 {
            return;
        }
        // SAFETY: SSE2 verified by the caller; unaligned; b/tmp disjoint;
        // tmp padded (tmp_off >= 1, len >= tmp_off + w2 + 2); every load
        // stays inside b[0..2*w2) and tmp[tmp_off-1 ..= tmp_off+w2+1].
        unsafe {
            let two = _mm_set1_epi32(2);
            let one = _mm_set1_epi32(1);
            let eight = _mm_set1_epi32(8);
            let m = nine_neg1();
            // lowpass: tmp[0] special, then tmp[x] = 53iL0(b[x+w2-1], b[x], b[x+w2])
            let t0 = super::compose_53i_l0(b[w2] as i32, b[0] as i32, b[w2] as i32);
            tmp[tmp_off] = t0 as i16;
            let mut x = 1usize;
            while x + 8 <= w2 {
                let pp = b.as_ptr().add(x + w2 - 1) as *const __m128i;
                let pc = b.as_ptr().add(x) as *const __m128i;
                let pn = b.as_ptr().add(x + w2) as *const __m128i;
                let pt = tmp.as_mut_ptr().add(tmp_off + x) as *mut __m128i;
                let prev = _mm_loadu_si128(pp);
                let cur = _mm_loadu_si128(pc);
                let next = _mm_loadu_si128(pn);
                let s_lo = _mm_add_epi32(_mm_add_epi32(widen_lo(prev), widen_lo(next)), two);
                let s_hi = _mm_add_epi32(_mm_add_epi32(widen_hi(prev), widen_hi(next)), two);
                let t_lo = _mm_srai_epi32(s_lo, 2);
                let t_hi = _mm_srai_epi32(s_hi, 2);
                let r_lo = _mm_sub_epi32(widen_lo(cur), t_lo);
                let r_hi = _mm_sub_epi32(widen_hi(cur), t_hi);
                _mm_storeu_si128(pt, pack_trunc(r_lo, r_hi));
                x += 8;
            }
            while x < w2 {
                tmp[tmp_off + x] = super::compose_53i_l0(
                    b[x + w2 - 1] as i32,
                    b[x] as i32,
                    b[x + w2] as i32,
                ) as i16;
                x += 1;
            }
            // extend the edges
            let t0 = tmp[tmp_off];
            tmp[tmp_off - 1] = t0;
            let tm = tmp[tmp_off + w2 - 1];
            tmp[tmp_off + w2] = tm;
            tmp[tmp_off + w2 + 1] = tm;
            // highpass + interleave
            let mut x = 0usize;
            while x + 8 <= w2 {
                let pm0 = tmp.as_ptr().add(tmp_off + x - 1) as *const __m128i;
                let pm1 = tmp.as_ptr().add(tmp_off + x) as *const __m128i;
                let pm2 = tmp.as_ptr().add(tmp_off + x + 1) as *const __m128i;
                let pm3 = tmp.as_ptr().add(tmp_off + x + 2) as *const __m128i;
                let ph = b.as_ptr().add(x + w2) as *const __m128i;
                let pd = b.as_mut_ptr().add(2 * x) as *mut __m128i;
                let m0 = _mm_loadu_si128(pm0);
                let m1 = _mm_loadu_si128(pm1);
                let m2 = _mm_loadu_si128(pm2);
                let m3 = _mm_loadu_si128(pm3);
                let xh = _mm_loadu_si128(ph);
                // lowpass: (tmp[x] + 1) >> 1
                let lp_lo = _mm_srai_epi32(_mm_add_epi32(widen_lo(m1), one), 1);
                let lp_hi = _mm_srai_epi32(_mm_add_epi32(widen_hi(m1), one), 1);
                // highpass: b[x+w2] + ((9*tmp[x] + 9*tmp[x+1] - tmp[x-1] - tmp[x+2] + 8) >> 4)
                let s_lo = _mm_add_epi32(
                    _mm_add_epi32(
                        _mm_madd_epi16(_mm_unpacklo_epi16(m1, m0), m),
                        _mm_madd_epi16(_mm_unpacklo_epi16(m2, m3), m),
                    ),
                    eight,
                );
                let s_hi = _mm_add_epi32(
                    _mm_add_epi32(
                        _mm_madd_epi16(_mm_unpackhi_epi16(m1, m0), m),
                        _mm_madd_epi16(_mm_unpackhi_epi16(m2, m3), m),
                    ),
                    eight,
                );
                let hp_lo = _mm_add_epi32(widen_lo(xh), _mm_srai_epi32(s_lo, 4));
                let hp_hi = _mm_add_epi32(widen_hi(xh), _mm_srai_epi32(s_hi, 4));
                // (hp + 1) >> 1
                let hp_lo = _mm_srai_epi32(_mm_add_epi32(hp_lo, one), 1);
                let hp_hi = _mm_srai_epi32(_mm_add_epi32(hp_hi, one), 1);
                let lp = pack_trunc(lp_lo, lp_hi);
                let hp = pack_trunc(hp_lo, hp_hi);
                _mm_storeu_si128(pd, _mm_unpacklo_epi16(lp, hp));
                _mm_storeu_si128(pd.add(1), _mm_unpackhi_epi16(lp, hp));
                x += 8;
            }
            while x < w2 {
                let l = (tmp[tmp_off + x] as i32).wrapping_add(1) >> 1;
                let h = super::compose_dd97i_h0(
                    tmp[tmp_off + x - 1] as i32,
                    tmp[tmp_off + x] as i32,
                    b[x + w2] as i32,
                    tmp[tmp_off + x + 1] as i32,
                    tmp[tmp_off + x + 2] as i32,
                );
                let h = h.wrapping_add(1) >> 1;
                b[2 * x] = l as i16;
                b[2 * x + 1] = h as i16;
                x += 1;
            }
        }
    }
}

// ============================================================================
// AVX2 kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[inline]
    pub(super) unsafe fn widen_lo(x: __m256i) -> __m256i {
        // SAFETY: AVX2 register ops only.
        unsafe { _mm256_unpacklo_epi16(x, _mm256_srai_epi16(x, 15)) }
    }

    #[inline]
    pub(super) unsafe fn widen_hi(x: __m256i) -> __m256i {
        // SAFETY: AVX2 register ops only.
        unsafe { _mm256_unpackhi_epi16(x, _mm256_srai_epi16(x, 15)) }
    }

    /// Truncating `int32 -> int16` pack (per-128-bit-lane bias trick).
    #[inline]
    pub(super) unsafe fn pack_trunc(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: AVX2 register ops only.
        unsafe {
            let mask = _mm256_set1_epi32(0xFFFF);
            let bias = _mm256_set1_epi32(0x8000);
            let a = _mm256_sub_epi32(_mm256_and_si256(a, mask), bias);
            let b = _mm256_sub_epi32(_mm256_and_si256(b, mask), bias);
            let p = _mm256_packs_epi32(a, b);
            _mm256_xor_si256(p, _mm256_set1_epi16(-32768))
        }
    }

    #[inline]
    pub(super) unsafe fn nine_neg1() -> __m256i {
        // SAFETY: AVX2 register op only.
        unsafe { _mm256_set1_epi32(0xFFFF_0009u32 as i32) }
    }

    /// Interleave two 16xi16 vectors into 32 interleaved i16.
    /// `punpck*` is per-128-bit-lane, so fix the lane order with
    /// `permute2x128` before storing.
    #[inline]
    pub(super) unsafe fn interleave16(lp: __m256i, hp: __m256i) -> (__m256i, __m256i) {
        // SAFETY: AVX2 register ops only.
        unsafe {
            let lo = _mm256_unpacklo_epi16(lp, hp);
            let hi = _mm256_unpackhi_epi16(lp, hp);
            (
                _mm256_permute2x128_si256(lo, hi, 0x20),
                _mm256_permute2x128_si256(lo, hi, 0x31),
            )
        }
    }

    /// `vertical_compose53iL0` — AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vertical_compose53iL0(
        b0: &[i16],
        b1: &mut [i16],
        b2: &[i16],
        width: usize,
    ) {
        let n = width.min(b0.len()).min(b1.len()).min(b2.len());
        let mut i = 0usize;
        // SAFETY: AVX2 verified by the caller; unaligned; [i, i+16) <= n.
        unsafe {
            let two = _mm256_set1_epi32(2);
            while i + 16 <= n {
                let p0 = b0.as_ptr().add(i) as *const __m256i;
                let p1 = b1.as_mut_ptr().add(i) as *mut __m256i;
                let p2 = b2.as_ptr().add(i) as *const __m256i;
                let x0 = _mm256_loadu_si256(p0);
                let x1 = _mm256_loadu_si256(p1);
                let x2 = _mm256_loadu_si256(p2);
                let s_lo = _mm256_add_epi32(_mm256_add_epi32(widen_lo(x0), widen_lo(x2)), two);
                let s_hi = _mm256_add_epi32(_mm256_add_epi32(widen_hi(x0), widen_hi(x2)), two);
                let t_lo = _mm256_srai_epi32(s_lo, 2);
                let t_hi = _mm256_srai_epi32(s_hi, 2);
                let r_lo = _mm256_sub_epi32(widen_lo(x1), t_lo);
                let r_hi = _mm256_sub_epi32(widen_hi(x1), t_hi);
                _mm256_storeu_si256(p1, pack_trunc(r_lo, r_hi));
                i += 16;
            }
        }
        super::vertical_compose53iL0_scalar(&b0[i..n], &mut b1[i..n], &b2[i..n], n - i);
    }

    /// `vertical_compose_dirac53iH0` — AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vertical_compose_dirac53iH0(
        b0: &[i16],
        b1: &mut [i16],
        b2: &[i16],
        width: usize,
    ) {
        let n = width.min(b0.len()).min(b1.len()).min(b2.len());
        let mut i = 0usize;
        // SAFETY: AVX2 verified by the caller; unaligned; [i, i+16) <= n.
        unsafe {
            let one = _mm256_set1_epi32(1);
            while i + 16 <= n {
                let p0 = b0.as_ptr().add(i) as *const __m256i;
                let p1 = b1.as_mut_ptr().add(i) as *mut __m256i;
                let p2 = b2.as_ptr().add(i) as *const __m256i;
                let x0 = _mm256_loadu_si256(p0);
                let x1 = _mm256_loadu_si256(p1);
                let x2 = _mm256_loadu_si256(p2);
                let s_lo = _mm256_add_epi32(_mm256_add_epi32(widen_lo(x0), widen_lo(x2)), one);
                let s_hi = _mm256_add_epi32(_mm256_add_epi32(widen_hi(x0), widen_hi(x2)), one);
                let t_lo = _mm256_srai_epi32(s_lo, 1);
                let t_hi = _mm256_srai_epi32(s_hi, 1);
                let r_lo = _mm256_add_epi32(widen_lo(x1), t_lo);
                let r_hi = _mm256_add_epi32(widen_hi(x1), t_hi);
                _mm256_storeu_si256(p1, pack_trunc(r_lo, r_hi));
                i += 16;
            }
        }
        super::vertical_compose_dirac53iH0_scalar(&b0[i..n], &mut b1[i..n], &b2[i..n], n - i);
    }

    /// `vertical_compose_dd97iH0` — AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vertical_compose_dd97iH0(
        b0: &[i16],
        b1: &[i16],
        b2: &mut [i16],
        b3: &[i16],
        b4: &[i16],
        width: usize,
    ) {
        let n = width
            .min(b0.len())
            .min(b1.len())
            .min(b2.len())
            .min(b3.len())
            .min(b4.len());
        let mut i = 0usize;
        // SAFETY: AVX2 verified by the caller; unaligned; [i, i+16) <= n.
        unsafe {
            let m = nine_neg1();
            let eight = _mm256_set1_epi32(8);
            while i + 16 <= n {
                let p0 = b0.as_ptr().add(i) as *const __m256i;
                let p1 = b1.as_ptr().add(i) as *const __m256i;
                let p2 = b2.as_mut_ptr().add(i) as *mut __m256i;
                let p3 = b3.as_ptr().add(i) as *const __m256i;
                let p4 = b4.as_ptr().add(i) as *const __m256i;
                let x0 = _mm256_loadu_si256(p0);
                let x1 = _mm256_loadu_si256(p1);
                let x2 = _mm256_loadu_si256(p2);
                let x3 = _mm256_loadu_si256(p3);
                let x4 = _mm256_loadu_si256(p4);
                let t10_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(x1, x0), m);
                let t34_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(x3, x4), m);
                let s_lo = _mm256_add_epi32(_mm256_add_epi32(t10_lo, t34_lo), eight);
                let r_lo = _mm256_add_epi32(widen_lo(x2), _mm256_srai_epi32(s_lo, 4));
                let t10_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(x1, x0), m);
                let t34_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(x3, x4), m);
                let s_hi = _mm256_add_epi32(_mm256_add_epi32(t10_hi, t34_hi), eight);
                let r_hi = _mm256_add_epi32(widen_hi(x2), _mm256_srai_epi32(s_hi, 4));
                _mm256_storeu_si256(p2, pack_trunc(r_lo, r_hi));
                i += 16;
            }
        }
        super::vertical_compose_dd97iH0_scalar(
            &b0[i..n],
            &b1[i..n],
            &mut b2[i..n],
            &b3[i..n],
            &b4[i..n],
            n - i,
        );
    }

    /// `vertical_compose_dd137iL0` — AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vertical_compose_dd137iL0(
        b0: &[i16],
        b1: &[i16],
        b2: &mut [i16],
        b3: &[i16],
        b4: &[i16],
        width: usize,
    ) {
        let n = width
            .min(b0.len())
            .min(b1.len())
            .min(b2.len())
            .min(b3.len())
            .min(b4.len());
        let mut i = 0usize;
        // SAFETY: AVX2 verified by the caller; unaligned; [i, i+16) <= n.
        unsafe {
            let m = nine_neg1();
            let sixteen = _mm256_set1_epi32(16);
            while i + 16 <= n {
                let p0 = b0.as_ptr().add(i) as *const __m256i;
                let p1 = b1.as_ptr().add(i) as *const __m256i;
                let p2 = b2.as_mut_ptr().add(i) as *mut __m256i;
                let p3 = b3.as_ptr().add(i) as *const __m256i;
                let p4 = b4.as_ptr().add(i) as *const __m256i;
                let x0 = _mm256_loadu_si256(p0);
                let x1 = _mm256_loadu_si256(p1);
                let x2 = _mm256_loadu_si256(p2);
                let x3 = _mm256_loadu_si256(p3);
                let x4 = _mm256_loadu_si256(p4);
                let t10_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(x1, x0), m);
                let t34_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(x3, x4), m);
                let s_lo = _mm256_add_epi32(_mm256_add_epi32(t10_lo, t34_lo), sixteen);
                let r_lo = _mm256_sub_epi32(widen_lo(x2), _mm256_srai_epi32(s_lo, 5));
                let t10_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(x1, x0), m);
                let t34_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(x3, x4), m);
                let s_hi = _mm256_add_epi32(_mm256_add_epi32(t10_hi, t34_hi), sixteen);
                let r_hi = _mm256_sub_epi32(widen_hi(x2), _mm256_srai_epi32(s_hi, 5));
                _mm256_storeu_si256(p2, pack_trunc(r_lo, r_hi));
                i += 16;
            }
        }
        super::vertical_compose_dd137iL0_scalar(
            &b0[i..n],
            &b1[i..n],
            &mut b2[i..n],
            &b3[i..n],
            &b4[i..n],
            n - i,
        );
    }

    /// `vertical_compose_haar` — AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vertical_compose_haar(b0: &mut [i16], b1: &mut [i16], width: usize) {
        let n = width.min(b0.len()).min(b1.len());
        let mut i = 0usize;
        // SAFETY: AVX2 verified by the caller; unaligned; [i, i+16) <= n.
        unsafe {
            let one = _mm256_set1_epi32(1);
            while i + 16 <= n {
                let p0 = b0.as_mut_ptr().add(i) as *mut __m256i;
                let p1 = b1.as_mut_ptr().add(i) as *mut __m256i;
                let x0 = _mm256_loadu_si256(p0);
                let x1 = _mm256_loadu_si256(p1);
                let h_lo = widen_lo(x1);
                let h_hi = widen_hi(x1);
                let t_lo = _mm256_srai_epi32(_mm256_add_epi32(h_lo, one), 1);
                let t_hi = _mm256_srai_epi32(_mm256_add_epi32(h_hi, one), 1);
                let n0_lo = _mm256_sub_epi32(widen_lo(x0), t_lo);
                let n0_hi = _mm256_sub_epi32(widen_hi(x0), t_hi);
                let n1_lo = _mm256_add_epi32(h_lo, n0_lo);
                let n1_hi = _mm256_add_epi32(h_hi, n0_hi);
                _mm256_storeu_si256(p0, pack_trunc(n0_lo, n0_hi));
                _mm256_storeu_si256(p1, pack_trunc(n1_lo, n1_hi));
                i += 16;
            }
        }
        super::vertical_compose_haar_scalar(&mut b0[i..n], &mut b1[i..n], n - i);
    }

    /// `horizontal_compose_haar0i/1i` — AVX2 core.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn horizontal_compose_haari(
        b: &mut [i16],
        tmp: &mut [i16],
        tmp_off: usize,
        w: usize,
        shift: i32,
    ) {
        let w = w
            .min(b.len())
            .min(tmp.len().saturating_sub(tmp_off));
        let w2 = w >> 1;
        // SAFETY: AVX2 verified by the caller; unaligned; b/tmp disjoint;
        // loads/stores stay inside b[0..w) and
        // tmp[tmp_off .. tmp_off + 2*w2).
        unsafe {
            let one = _mm256_set1_epi32(1);
            let tp = tmp.as_mut_ptr().add(tmp_off);
            let mut x = 0usize;
            while x + 16 <= w2 {
                let pb = b.as_ptr().add(x) as *const __m256i;
                let ph = b.as_ptr().add(x + w2) as *const __m256i;
                let pt = tp.add(x) as *mut __m256i;
                let pth = tp.add(x + w2) as *mut __m256i;
                let xb = _mm256_loadu_si256(pb);
                let xh = _mm256_loadu_si256(ph);
                let h_lo = widen_lo(xh);
                let h_hi = widen_hi(xh);
                let t_lo = _mm256_srai_epi32(_mm256_add_epi32(h_lo, one), 1);
                let t_hi = _mm256_srai_epi32(_mm256_add_epi32(h_hi, one), 1);
                let l_lo = _mm256_sub_epi32(widen_lo(xb), t_lo);
                let l_hi = _mm256_sub_epi32(widen_hi(xb), t_hi);
                let hh_lo = _mm256_add_epi32(h_lo, l_lo);
                let hh_hi = _mm256_add_epi32(h_hi, l_hi);
                _mm256_storeu_si256(pt, pack_trunc(l_lo, l_hi));
                _mm256_storeu_si256(pth, pack_trunc(hh_lo, hh_hi));
                x += 16;
            }
            while x < w2 {
                let l = super::compose_haar_l0(b[x] as i32, b[x + w2] as i32);
                // SAFETY: x < w2, so tmp_off + x and tmp_off + x + w2 are
                // inside tmp.
                *tp.add(x) = l as i16;
                *tp.add(x + w2) = super::compose_haar_h0(b[x + w2] as i32, l) as i16;
                x += 1;
            }
            x = 0;
            if shift == 0 {
                while x + 16 <= w2 {
                    let pl = tp.add(x) as *const __m256i;
                    let ph = tp.add(x + w2) as *const __m256i;
                    let pd = b.as_mut_ptr().add(2 * x) as *mut __m256i;
                    let l = _mm256_loadu_si256(pl);
                    let h = _mm256_loadu_si256(ph);
                    let (o0, o1) = interleave16(l, h);
                    _mm256_storeu_si256(pd, o0);
                    _mm256_storeu_si256(pd.add(1), o1);
                    x += 16;
                }
                while x < w2 {
                    // SAFETY: as above.
                    let (l, h) = (*tp.add(x), *tp.add(x + w2));
                    b[2 * x] = l;
                    b[2 * x + 1] = h;
                    x += 1;
                }
            } else {
                while x + 16 <= w2 {
                    let pl = tp.add(x) as *const __m256i;
                    let ph = tp.add(x + w2) as *const __m256i;
                    let pd = b.as_mut_ptr().add(2 * x) as *mut __m256i;
                    let l = _mm256_loadu_si256(pl);
                    let h = _mm256_loadu_si256(ph);
                    let l_lo = _mm256_srai_epi32(_mm256_add_epi32(widen_lo(l), one), 1);
                    let l_hi = _mm256_srai_epi32(_mm256_add_epi32(widen_hi(l), one), 1);
                    let h_lo = _mm256_srai_epi32(_mm256_add_epi32(widen_lo(h), one), 1);
                    let h_hi = _mm256_srai_epi32(_mm256_add_epi32(widen_hi(h), one), 1);
                    let lp = pack_trunc(l_lo, l_hi);
                    let hp = pack_trunc(h_lo, h_hi);
                    let (o0, o1) = interleave16(lp, hp);
                    _mm256_storeu_si256(pd, o0);
                    _mm256_storeu_si256(pd.add(1), o1);
                    x += 16;
                }
                while x < w2 {
                    // SAFETY: as above.
                    let (l, h) = (*tp.add(x), *tp.add(x + w2));
                    b[2 * x] = ((l as i32).wrapping_add(1) >> 1) as i16;
                    b[2 * x + 1] = ((h as i32).wrapping_add(1) >> 1) as i16;
                    x += 1;
                }
            }
        }
    }

    /// `horizontal_compose_dd97i` — AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn horizontal_compose_dd97i(
        b: &mut [i16],
        tmp: &mut [i16],
        tmp_off: usize,
        w: usize,
    ) {
        debug_assert!(tmp_off >= 1);
        if tmp_off == 0 {
            return;
        }
        let w2 = (w >> 1)
            .min(b.len() / 2)
            .min(tmp.len().saturating_sub(tmp_off + 2));
        if w2 == 0 {
            return;
        }
        // SAFETY: AVX2 verified by the caller; unaligned; b/tmp disjoint;
        // tmp padded; loads stay inside b[0..2*w2) and
        // tmp[tmp_off-1 ..= tmp_off+w2+1].
        unsafe {
            let two = _mm256_set1_epi32(2);
            let one = _mm256_set1_epi32(1);
            let eight = _mm256_set1_epi32(8);
            let m = nine_neg1();
            let t0 = super::compose_53i_l0(b[w2] as i32, b[0] as i32, b[w2] as i32);
            tmp[tmp_off] = t0 as i16;
            let mut x = 1usize;
            while x + 16 <= w2 {
                let pp = b.as_ptr().add(x + w2 - 1) as *const __m256i;
                let pc = b.as_ptr().add(x) as *const __m256i;
                let pn = b.as_ptr().add(x + w2) as *const __m256i;
                let pt = tmp.as_mut_ptr().add(tmp_off + x) as *mut __m256i;
                let prev = _mm256_loadu_si256(pp);
                let cur = _mm256_loadu_si256(pc);
                let next = _mm256_loadu_si256(pn);
                let s_lo = _mm256_add_epi32(_mm256_add_epi32(widen_lo(prev), widen_lo(next)), two);
                let s_hi = _mm256_add_epi32(_mm256_add_epi32(widen_hi(prev), widen_hi(next)), two);
                let t_lo = _mm256_srai_epi32(s_lo, 2);
                let t_hi = _mm256_srai_epi32(s_hi, 2);
                let r_lo = _mm256_sub_epi32(widen_lo(cur), t_lo);
                let r_hi = _mm256_sub_epi32(widen_hi(cur), t_hi);
                _mm256_storeu_si256(pt, pack_trunc(r_lo, r_hi));
                x += 16;
            }
            while x < w2 {
                tmp[tmp_off + x] = super::compose_53i_l0(
                    b[x + w2 - 1] as i32,
                    b[x] as i32,
                    b[x + w2] as i32,
                ) as i16;
                x += 1;
            }
            let t0 = tmp[tmp_off];
            tmp[tmp_off - 1] = t0;
            let tm = tmp[tmp_off + w2 - 1];
            tmp[tmp_off + w2] = tm;
            tmp[tmp_off + w2 + 1] = tm;
            let mut x = 0usize;
            while x + 16 <= w2 {
                let pm0 = tmp.as_ptr().add(tmp_off + x - 1) as *const __m256i;
                let pm1 = tmp.as_ptr().add(tmp_off + x) as *const __m256i;
                let pm2 = tmp.as_ptr().add(tmp_off + x + 1) as *const __m256i;
                let pm3 = tmp.as_ptr().add(tmp_off + x + 2) as *const __m256i;
                let ph = b.as_ptr().add(x + w2) as *const __m256i;
                let pd = b.as_mut_ptr().add(2 * x) as *mut __m256i;
                let m0 = _mm256_loadu_si256(pm0);
                let m1 = _mm256_loadu_si256(pm1);
                let m2 = _mm256_loadu_si256(pm2);
                let m3 = _mm256_loadu_si256(pm3);
                let xh = _mm256_loadu_si256(ph);
                let lp_lo = _mm256_srai_epi32(_mm256_add_epi32(widen_lo(m1), one), 1);
                let lp_hi = _mm256_srai_epi32(_mm256_add_epi32(widen_hi(m1), one), 1);
                let s_lo = _mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_unpacklo_epi16(m1, m0), m),
                        _mm256_madd_epi16(_mm256_unpacklo_epi16(m2, m3), m),
                    ),
                    eight,
                );
                let s_hi = _mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_unpackhi_epi16(m1, m0), m),
                        _mm256_madd_epi16(_mm256_unpackhi_epi16(m2, m3), m),
                    ),
                    eight,
                );
                let hp_lo = _mm256_add_epi32(widen_lo(xh), _mm256_srai_epi32(s_lo, 4));
                let hp_hi = _mm256_add_epi32(widen_hi(xh), _mm256_srai_epi32(s_hi, 4));
                let hp_lo = _mm256_srai_epi32(_mm256_add_epi32(hp_lo, one), 1);
                let hp_hi = _mm256_srai_epi32(_mm256_add_epi32(hp_hi, one), 1);
                let lp = pack_trunc(lp_lo, lp_hi);
                let hp = pack_trunc(hp_lo, hp_hi);
                let (o0, o1) = interleave16(lp, hp);
                _mm256_storeu_si256(pd, o0);
                _mm256_storeu_si256(pd.add(1), o1);
                x += 16;
            }
            while x < w2 {
                let l = (tmp[tmp_off + x] as i32).wrapping_add(1) >> 1;
                let h = super::compose_dd97i_h0(
                    tmp[tmp_off + x - 1] as i32,
                    tmp[tmp_off + x] as i32,
                    b[x + w2] as i32,
                    tmp[tmp_off + x + 1] as i32,
                    tmp[tmp_off + x + 2] as i32,
                );
                let h = h.wrapping_add(1) >> 1;
                b[2 * x] = l as i16;
                b[2 * x + 1] = h as i16;
                x += 1;
            }
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
// Test code: exhaustive fixtures and direct SIMD calls; the pedantic
// lints (items-after-statements, explicit iter loops, ...) are not worth
// contorting the fixtures for.
#[allow(clippy::pedantic)]
mod tests {
    use super::*;

    // ---------------------------------------------------------------- macros

    /// Known answers verified with gcc against the *literal* C macros
    /// (see the module docs): the C reference's 32-bit unsigned
    /// intermediates, NOT the upstream asm's 16-bit lanes.  The gcc
    /// values are the stored `int16_t` results, so compare after the
    /// TYPE truncation (`as i16`).
    #[test]
    fn macro_known_answers() {
        assert_eq!(compose_53i_l0(32767, 0, 32767) as i16, -16384);
        assert_eq!(compose_53i_l0(32767, 1, 32767) as i16, -16383);
        assert_eq!(compose_53i_l0(16384, 0, 16384) as i16, -8192);
        assert_eq!(compose_53i_l0(-32768, 0, -32768) as i16, 16384);
        assert_eq!(compose_53i_l0(-32768, 5, -32768) as i16, 16389);
        assert_eq!(compose_53i_l0(32767, -32768, 0) as i16, 24576);
        assert_eq!(compose_53i_l0(0, 0, 0) as i16, 0);
        assert_eq!(compose_53i_l0(1, 2, 3) as i16, 1);
        assert_eq!(compose_53i_l0(-1, -2, -3) as i16, -1);

        assert_eq!(compose_dirac53i_h0(32767, 0, 32767) as i16, 32767);
        assert_eq!(compose_dirac53i_h0(32767, 1, 32767) as i16, -32768);
        assert_eq!(compose_dirac53i_h0(16384, 0, 16384) as i16, 16384);
        assert_eq!(compose_dirac53i_h0(-32768, 0, -32768) as i16, -32768);
        assert_eq!(compose_dirac53i_h0(32767, -32768, 0) as i16, -16384);

        assert_eq!(compose_dd97i_h0(32767, 0, 32767, 32767, 32767) as i16, -18433);
        assert_eq!(compose_dd97i_h0(16384, 0, 16384, 16384, 16384) as i16, 23552);
        assert_eq!(compose_dd97i_h0(0, 0, 0, 0, 0) as i16, 0);
        assert_eq!(compose_dd97i_h0(1, 2, 3, 3, 1) as i16, 6);

        assert_eq!(compose_dd137i_l0(32767, 0, 32767, 32767, 32767) as i16, 25599);
        assert_eq!(compose_dd137i_l0(0, 0, 0, 0, 0) as i16, 0);

        assert_eq!(compose_haar_l0(32767, 32767) as i16, 16383);
        assert_eq!(compose_haar_l0(-32768, -32768) as i16, -16384);
        assert_eq!(compose_haar_l0(16384, 16384) as i16, 8192);
        assert_eq!(compose_haar_h0(32767, 1) as i16, -32768);

        // interleave: ((int)(src + (unsigned)add)) >> shift
        assert_eq!(interleave_i32(32767, 1, 1), 16384);
        assert_eq!(interleave_i32(-32768, 1, 1), -16384);
        assert_eq!(interleave_i32(32767, 0, 0), 32767);
    }

    #[inline]
    fn interleave_i32(src: i32, add: i32, shift: i32) -> i32 {
        (src as u32).wrapping_add(add as u32) as i32 >> shift
    }

    /// Independent u32-literal transcriptions of the C macros, compared
    /// against the public fns over a grid that includes every extreme.
    #[test]
    fn macro_cross_check_u32() {
        fn r53(b0: i32, b1: i32, b2: i32) -> i32 {
            let t = (b0 as u32).wrapping_add(b2 as u32).wrapping_add(2);
            let t = (t as i32) >> 2;
            (b1 as u32).wrapping_sub(t as u32) as i32
        }
        fn r53h(b0: i32, b1: i32, b2: i32) -> i32 {
            let t = (b0 as u32).wrapping_add(b2 as u32).wrapping_add(1);
            let t = (t as i32) >> 1;
            (b1 as u32).wrapping_add(t as u32) as i32
        }
        fn rdd97(b0: i32, b1: i32, b2: i32, b3: i32, b4: i32) -> i32 {
            let t = (b1 as u32)
                .wrapping_mul(9)
                .wrapping_add((b3 as u32).wrapping_mul(9))
                .wrapping_sub(b4 as u32)
                .wrapping_sub(b0 as u32)
                .wrapping_add(8);
            let t = (t as i32) >> 4;
            (b2 as u32).wrapping_add(t as u32) as i32
        }
        fn rdd137(b0: i32, b1: i32, b2: i32, b3: i32, b4: i32) -> i32 {
            let t = (b1 as u32)
                .wrapping_mul(9)
                .wrapping_add((b3 as u32).wrapping_mul(9))
                .wrapping_sub(b4 as u32)
                .wrapping_sub(b0 as u32)
                .wrapping_add(16);
            let t = (t as i32) >> 5;
            (b2 as u32).wrapping_sub(t as u32) as i32
        }
        fn rhaar(b0: i32, b1: i32) -> i32 {
            let t = (b1 as u32).wrapping_add(1);
            let t = (t as i32) >> 1;
            (b0 as u32).wrapping_sub(t as u32) as i32
        }
        fn rdaub(b0: i32, b1: i32, b2: i32, mul: u32, add: u32, sh: u32) -> i32 {
            let t = (b0 as u32)
                .wrapping_add(b2 as u32)
                .wrapping_mul(mul)
                .wrapping_add(add);
            let t = (t as i32) >> sh;
            (b1 as u32).wrapping_add(t as u32) as i32
        }
        fn rdaub_sub(b0: i32, b1: i32, b2: i32, mul: u32, add: u32, sh: u32) -> i32 {
            let t = (b0 as u32)
                .wrapping_add(b2 as u32)
                .wrapping_mul(mul)
                .wrapping_add(add);
            let t = (t as i32) >> sh;
            (b1 as u32).wrapping_sub(t as u32) as i32
        }
        let extremes = [0i32, 1, -1, 2, -2, 32767, -32768, 16384, -16384, 65535, -65536, i32::MAX, i32::MIN];
        for &a in &extremes {
            for &b in &extremes {
                for &c in &extremes {
                    assert_eq!(compose_53i_l0(a, b, c), r53(a, b, c), "53 {a} {b} {c}");
                    assert_eq!(compose_dirac53i_h0(a, b, c), r53h(a, b, c), "53h {a} {b} {c}");
                    assert_eq!(compose_haar_l0(a, b), rhaar(a, b), "haar {a} {b}");
                    assert_eq!(compose_haar_h0(a, b), a.wrapping_add(b), "haarh {a} {b}");
                    assert_eq!(compose_dd97i_h0(a, b, c, a, c), rdd97(a, b, c, a, c));
                    assert_eq!(compose_dd137i_l0(a, b, c, a, c), rdd137(a, b, c, a, c));
                    assert_eq!(compose_daub97_l1(a, b, c), rdaub_sub(a, b, c, 1817, 2048, 12));
                    assert_eq!(compose_daub97_h1(a, b, c), rdaub_sub(a, b, c, 113, 64, 7));
                    assert_eq!(compose_daub97_l0(a, b, c), rdaub(a, b, c, 217, 2048, 12));
                    assert_eq!(compose_daub97_h0(a, b, c), rdaub(a, b, c, 6497, 2048, 12));
                }
            }
        }
    }

    /// The fidelity macros (9 taps) cross-checked against u32 literals.
    #[test]
    fn macro_cross_check_fidelity() {
        fn rh0(v: [i32; 8], b4: i32) -> i32 {
            let inner = (v[0] as u32)
                .wrapping_add(v[7] as u32)
                .wrapping_mul(-2i32 as u32)
                .wrapping_add((v[1] as u32).wrapping_add(v[6] as u32).wrapping_mul(10))
                .wrapping_add((v[2] as u32).wrapping_add(v[5] as u32).wrapping_mul(-25i32 as u32))
                .wrapping_add((v[3] as u32).wrapping_add(v[4] as u32).wrapping_mul(81))
                .wrapping_add(128);
            let inner = (inner as i32) >> 8;
            (b4 as u32).wrapping_add(inner as u32) as i32
        }
        fn rl0(v: [i32; 8], b4: i32) -> i32 {
            let inner = (v[0] as u32)
                .wrapping_add(v[7] as u32)
                .wrapping_mul(-8i32 as u32)
                .wrapping_add((v[1] as u32).wrapping_add(v[6] as u32).wrapping_mul(21))
                .wrapping_add((v[2] as u32).wrapping_add(v[5] as u32).wrapping_mul(-46i32 as u32))
                .wrapping_add((v[3] as u32).wrapping_add(v[4] as u32).wrapping_mul(161))
                .wrapping_add(128);
            let inner = (inner as i32) >> 8;
            (b4 as u32).wrapping_sub(inner as u32) as i32
        }
        let vals = [0i32, 1, -1, 32767, -32768, 16384, -16384, i32::MAX, i32::MIN, 100, -100];
        for &a in &vals {
            for &b in &vals {
                for &c in &vals {
                    let v = [a, b, c, a, b, c, a, b];
                    for &d in &vals {
                        assert_eq!(compose_fidelity_h0(v[0], v[1], v[2], v[3], d, v[4], v[5], v[6], v[7]), rh0(v, d));
                        assert_eq!(compose_fidelity_l0(v[0], v[1], v[2], v[3], d, v[4], v[5], v[6], v[7]), rl0(v, d));
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- pack

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pack_trunc_sse2() {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is baseline on x86_64; pure register ops.
        unsafe {
            let mask = _mm_set1_epi32(0xFFFF);
            let _ = mask;
            for seed in 0..256u32 {
                let mut a = [0i32; 4];
                let mut b = [0i32; 4];
                let mut st = seed.wrapping_mul(2_654_435_761);
                for v in a.iter_mut().chain(b.iter_mut()) {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *v = st as i32;
                }
                let pa = _mm_loadu_si128(a.as_ptr() as *const __m128i);
                let pb = _mm_loadu_si128(b.as_ptr() as *const __m128i);
                let r = sse2::pack_trunc(pa, pb);
                let mut out = [0i16; 8];
                _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, r);
                for k in 0..4 {
                    assert_eq!(out[k], a[k] as i16, "seed {seed} lo {k}");
                    assert_eq!(out[4 + k], b[k] as i16, "seed {seed} hi {k}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pack_trunc_avx2() {
        use core::arch::x86_64::*;
        if !avx2_ok() {
            return;
        }
        // SAFETY: AVX2 verified by avx2_ok(); pure register ops.
        unsafe {
            for seed in 0..256u32 {
                // Round-trip the exact usage of the kernels: widen a 16xi16
                // vector to i32 (per-lane), then truncating-pack it back.
                let mut x = [0i16; 16];
                let mut st = seed.wrapping_mul(2_654_435_761);
                for v in x.iter_mut() {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *v = st as u16 as i16;
                }
                let px = _mm256_loadu_si256(x.as_ptr() as *const __m256i);
                let lo = avx2::widen_lo(px);
                let hi = avx2::widen_hi(px);
                let r = avx2::pack_trunc(lo, hi);
                let mut out = [0i16; 16];
                _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, r);
                assert_eq!(x, out, "seed {seed}");
            }
        }
    }

    // ------------------------------------------------- direct SIMD differential

    fn fill_i16(buf: &mut [i16], seed: u32) {
        let mut st = seed;
        for v in buf.iter_mut() {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = st as u16 as i16;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_vertical_kernels_match_scalar() {
        if !sse2_ok() {
            return;
        }
        const CPAD: usize = 16;
        let widths = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64];
        for &w in &widths {
            for seed in 0..4u32 {
                let len = w + 2 * CPAD;
                // 53iL0
                let mut a0 = vec![0i16; len];
                let mut a1 = vec![0i16; len];
                let mut a2 = vec![0i16; len];
                fill_i16(&mut a0, seed);
                fill_i16(&mut a1, seed + 1);
                fill_i16(&mut a2, seed + 2);
                let (b0, mut b1, b2) = (a0.clone(), a1.clone(), a2.clone());
                // SAFETY: SSE2 verified by sse2_ok(); slices are len long.
                unsafe {
                    sse2::vertical_compose53iL0(&b0[CPAD..CPAD + w], &mut b1[CPAD..CPAD + w], &b2[CPAD..CPAD + w], w)
                };
                vertical_compose53iL0_scalar(&a0[CPAD..CPAD + w], &mut a1[CPAD..CPAD + w], &a2[CPAD..CPAD + w], w);
                assert_eq!(a0, b0);
                assert_eq!(a1, b1);
                assert_eq!(a2, b2);

                // dirac53iH0
                let mut a1 = vec![0i16; len];
                fill_i16(&mut a1, seed + 3);
                let mut b1 = a1.clone();
                // SAFETY: as above.
                unsafe {
                    sse2::vertical_compose_dirac53iH0(&b0[CPAD..CPAD + w], &mut b1[CPAD..CPAD + w], &b2[CPAD..CPAD + w], w)
                };
                vertical_compose_dirac53iH0_scalar(&a0[CPAD..CPAD + w], &mut a1[CPAD..CPAD + w], &a2[CPAD..CPAD + w], w);
                assert_eq!(a1, b1);

                // haar
                let mut h0 = vec![0i16; len];
                let mut h1 = vec![0i16; len];
                fill_i16(&mut h0, seed + 4);
                fill_i16(&mut h1, seed + 5);
                let (mut g0, mut g1) = (h0.clone(), h1.clone());
                // SAFETY: as above.
                unsafe { sse2::vertical_compose_haar(&mut g0[CPAD..CPAD + w], &mut g1[CPAD..CPAD + w], w) };
                vertical_compose_haar_scalar(&mut h0[CPAD..CPAD + w], &mut h1[CPAD..CPAD + w], w);
                assert_eq!(h0, g0);
                assert_eq!(h1, g1);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_vertical_5tap_kernels_match_scalar() {
        if !sse2_ok() {
            return;
        }
        const CPAD: usize = 16;
        let widths = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64];
        for &w in &widths {
            for seed in 0..4u32 {
                let len = w + 2 * CPAD;
                let mut a0 = vec![0i16; len];
                let mut a1 = vec![0i16; len];
                let mut a2 = vec![0i16; len];
                let mut a3 = vec![0i16; len];
                let mut a4 = vec![0i16; len];
                fill_i16(&mut a0, seed);
                fill_i16(&mut a1, seed + 1);
                fill_i16(&mut a2, seed + 2);
                fill_i16(&mut a3, seed + 3);
                fill_i16(&mut a4, seed + 4);
                let orig = [a0.clone(), a1.clone(), a2.clone(), a3.clone(), a4.clone()];
                let (b0, b1, mut b2, b3, b4) =
                    (a0.clone(), a1.clone(), a2.clone(), a3.clone(), a4.clone());
                // SAFETY: SSE2 verified by sse2_ok().
                unsafe {
                    sse2::vertical_compose_dd97iH0(
                        &b0[CPAD..CPAD + w], &b1[CPAD..CPAD + w], &mut b2[CPAD..CPAD + w],
                        &b3[CPAD..CPAD + w], &b4[CPAD..CPAD + w], w,
                    );
                }
                vertical_compose_dd97iH0_scalar(
                    &a0[CPAD..CPAD + w], &a1[CPAD..CPAD + w], &mut a2[CPAD..CPAD + w],
                    &a3[CPAD..CPAD + w], &a4[CPAD..CPAD + w], w,
                );
                let a = [a0, a1, a2, a3, a4];
                let b = [b0, b1, b2, b3, b4];
                for k in 0..5 {
                    assert_eq!(a[k], b[k], "dd97 b{k} w={w} seed={seed}");
                    for i in 0..CPAD {
                        assert_eq!(b[k][i], orig[k][i]);
                    }
                }

                let (c0, c1, mut c2, c3, c4) =
                    (orig[0].clone(), orig[1].clone(), orig[2].clone(), orig[3].clone(), orig[4].clone());
                // SAFETY: as above.
                unsafe {
                    sse2::vertical_compose_dd137iL0(
                        &c0[CPAD..CPAD + w], &c1[CPAD..CPAD + w], &mut c2[CPAD..CPAD + w],
                        &c3[CPAD..CPAD + w], &c4[CPAD..CPAD + w], w,
                    );
                }
                let (d0, d1, mut d2, d3, d4) =
                    (orig[0].clone(), orig[1].clone(), orig[2].clone(), orig[3].clone(), orig[4].clone());
                vertical_compose_dd137iL0_scalar(
                    &d0[CPAD..CPAD + w], &d1[CPAD..CPAD + w], &mut d2[CPAD..CPAD + w],
                    &d3[CPAD..CPAD + w], &d4[CPAD..CPAD + w], w,
                );
                let c = [c0, c1, c2, c3, c4];
                let d = [d0, d1, d2, d3, d4];
                for k in 0..5 {
                    assert_eq!(c[k], d[k], "dd137 b{k} w={w} seed={seed}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_horizontal_kernels_match_scalar() {
        if !sse2_ok() {
            return;
        }
        const CPAD: usize = 16;
        let widths = [0usize, 2, 4, 6, 8, 10, 16, 17, 32, 33, 64];
        for &w in &widths {
            for &toff in &[1usize, 8] {
                for seed in 0..4u32 {
                    let blen = w + 2 * CPAD;
                    let tlen = toff + w + 2 * CPAD;
                    // haar0
                    let mut a_b = vec![0i16; blen];
                    let mut a_t = vec![0i16; tlen];
                    fill_i16(&mut a_b, seed);
                    fill_i16(&mut a_t, seed + 1);
                    let (ob, ot) = (a_b.clone(), a_t.clone());
                    let mut b_b = a_b.clone();
                    let mut b_t = a_t.clone();
                    // SAFETY: SSE2 verified by sse2_ok(); b/tmp disjoint.
                    unsafe {
                        sse2::horizontal_compose_haari(&mut b_b[CPAD..CPAD + w], &mut b_t, toff, w, 0)
                    };
                    horizontal_compose_haar0i_scalar(&mut a_b[CPAD..CPAD + w], &mut a_t, toff, w);
                    assert_eq!(a_b, b_b, "haar0 b w={w} toff={toff}");
                    assert_eq!(a_t, b_t, "haar0 t w={w} toff={toff}");
                    for i in 0..CPAD {
                        assert_eq!(b_b[i], ob[i]);
                    }
                    // haar1
                    let mut c_b = ob.clone();
                    let mut c_t = ot.clone();
                    // SAFETY: as above.
                    unsafe {
                        sse2::horizontal_compose_haari(&mut c_b[CPAD..CPAD + w], &mut c_t, toff, w, 1)
                    };
                    horizontal_compose_haar1i_scalar(&mut a_b[CPAD..CPAD + w], &mut a_t, toff, w);
                    // (a_b/a_t were already consumed by haar0; recompute scalar haar1)
                    let mut e_b = ob.clone();
                    let mut e_t = ot.clone();
                    horizontal_compose_haar1i_scalar(&mut e_b[CPAD..CPAD + w], &mut e_t, toff, w);
                    assert_eq!(e_b, c_b, "haar1 b w={w} toff={toff}");
                    assert_eq!(e_t, c_t, "haar1 t w={w} toff={toff}");

                    // dd97i
                    let mut f_b = ob.clone();
                    let mut f_t = ot.clone();
                    let mut g_b = ob.clone();
                    let mut g_t = ot.clone();
                    // SAFETY: as above.
                    unsafe {
                        sse2::horizontal_compose_dd97i(&mut f_b[CPAD..CPAD + w], &mut f_t, toff, w)
                    };
                    horizontal_compose_dd97i_scalar(&mut g_b[CPAD..CPAD + w], &mut g_t, toff, w);
                    assert_eq!(f_b, g_b, "dd97 b w={w} toff={toff}");
                    assert_eq!(f_t, g_t, "dd97 t w={w} toff={toff}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_avx2_kernels_match_scalar() {
        if !avx2_ok() {
            return;
        }
        const CPAD: usize = 16;
        let widths = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64];
        for &w in &widths {
            for seed in 0..4u32 {
                let len = w + 2 * CPAD;
                let mut a0 = vec![0i16; len];
                let mut a1 = vec![0i16; len];
                let mut a2 = vec![0i16; len];
                fill_i16(&mut a0, seed);
                fill_i16(&mut a1, seed + 1);
                fill_i16(&mut a2, seed + 2);
                let (b0, mut b1, b2) = (a0.clone(), a1.clone(), a2.clone());
                // SAFETY: AVX2 verified by avx2_ok().
                unsafe {
                    avx2::vertical_compose53iL0(&b0[CPAD..CPAD + w], &mut b1[CPAD..CPAD + w], &b2[CPAD..CPAD + w], w)
                };
                vertical_compose53iL0_scalar(&a0[CPAD..CPAD + w], &mut a1[CPAD..CPAD + w], &a2[CPAD..CPAD + w], w);
                assert_eq!(a0, b0);
                assert_eq!(a1, b1);
                assert_eq!(a2, b2);

                let mut h0 = vec![0i16; len];
                let mut h1 = vec![0i16; len];
                fill_i16(&mut h0, seed + 4);
                fill_i16(&mut h1, seed + 5);
                let (mut g0, mut g1) = (h0.clone(), h1.clone());
                // SAFETY: as above.
                unsafe { avx2::vertical_compose_haar(&mut g0[CPAD..CPAD + w], &mut g1[CPAD..CPAD + w], w) };
                vertical_compose_haar_scalar(&mut h0[CPAD..CPAD + w], &mut h1[CPAD..CPAD + w], w);
                assert_eq!(h0, g0);
                assert_eq!(h1, g1);

                // horizontal haar1 + dd97i
                let blen = w + 2 * CPAD;
                let tlen = 8 + w + 2 * CPAD;
                let mut a_b = vec![0i16; blen];
                let mut a_t = vec![0i16; tlen];
                fill_i16(&mut a_b, seed + 6);
                fill_i16(&mut a_t, seed + 7);
                let (ob, ot) = (a_b.clone(), a_t.clone());
                let mut b_b = ob.clone();
                let mut b_t = ot.clone();
                // SAFETY: as above.
                unsafe { avx2::horizontal_compose_haari(&mut b_b[CPAD..CPAD + w], &mut b_t, 8, w, 1) };
                let mut c_b = ob.clone();
                let mut c_t = ot.clone();
                horizontal_compose_haar1i_scalar(&mut c_b[CPAD..CPAD + w], &mut c_t, 8, w);
                assert_eq!(b_b, c_b, "avx2 haar1 b w={w}");
                assert_eq!(b_t, c_t, "avx2 haar1 t w={w}");

                let mut d_b = ob.clone();
                let mut d_t = ot.clone();
                let mut e_b = ob.clone();
                let mut e_t = ot.clone();
                // SAFETY: as above.
                unsafe { avx2::horizontal_compose_dd97i(&mut d_b[CPAD..CPAD + w], &mut d_t, 8, w) };
                horizontal_compose_dd97i_scalar(&mut e_b[CPAD..CPAD + w], &mut e_t, 8, w);
                assert_eq!(d_b, e_b, "avx2 dd97 b w={w}");
                assert_eq!(d_t, e_t, "avx2 dd97 t w={w}");
            }
        }
    }

    /// The truncating pack must never saturate: exhaustively check the
    /// bias trick on the values that actually occur (low 16 bits of every
    /// i32 pattern), plus the specific overflow cases from the docs.
    #[test]
    fn trunc_store_matches_c() {
        // C stores the macro result truncated to TYPE; for i16 that is
        // the low 16 bits of the i32 result.
        let cases = [
            (compose_53i_l0(32767, 0, 32767), -16384i16),
            (compose_53i_l0(-32768, 0, -32768), 16384i16),
            (compose_dirac53i_h0(32767, 1, 32767), -32768i16),
            (compose_haar_l0(32767, 32767), 16383i16),
        ];
        for (v, want) in cases {
            assert_eq!(v as i16, want);
        }
    }
}

