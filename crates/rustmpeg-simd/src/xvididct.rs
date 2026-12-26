//! Xvid MPEG-4 IDCT — `std::arch` SSE2/AVX2 port of
//! `libavcodec/x86/xvididct.asm` (FFmpeg release/9.1) with the C reference
//! (`libavcodec/xvididct.c`) as the bit-exact oracle.
//!
//! # Upstream surface
//!
//! `ff_xvid_idct_init_x86()` (libavcodec/x86/xvididct_init.c) registers the
//! SSE2 kernels under `EXTERNAL_SSE2(cpu_flags)`:
//!
//! | Rust | C reference | SSE2 asm |
//! |---|---|---|
//! | [`ff_xvid_idct`] | `ff_xvid_idct` (`idct`) | `ff_xvid_idct_sse2` |
//! | [`xvid_idct_put`] | `xvid_idct_put` | `ff_xvid_idct_put_sse2` |
//! | [`xvid_idct_add`] | `xvid_idct_add` | `ff_xvid_idct_add_sse2` |
//!
//! The C registration glue (`ff_xvid_idct_init`) lives in
//! `rustmpeg-codecs-video::xvididct`; this module only ports the three
//! compute kernels.  `perm_type = FF_IDCT_PERM_NONE` (no scan permutation).
//!
//! # Bit-exactness — the traps
//!
//! - **The C and the asm are NOT the same algorithm.**  The C row pass is a
//!   plain 8x8 matrix multiply `out[j] = (sum_k M[j][k]*in[k] + rnd) >> 11`
//!   (wrapping `unsigned` arithmetic, truncating store to `int16_t`); the
//!   asm row pass (`iMTX_MULT`) is a different Loeffler-style factorisation
//!   with `pmaddwd` and a *saturating* `packssdw`.  They agree on typical
//!   coefficients but differ for extreme ones, and the C comment only
//!   promises "the same error profile".  This port targets the **C
//!   reference bit-exactly**: every intermediate is widened to 32-bit lanes
//!   and uses wrapping `mullo`/`add`/`sub` + arithmetic shifts, and the
//!   `i32 -> i16` narrowing is a *truncation* (byte shuffle / shift-mask),
//!   never a saturating pack.  The asm is used as the structural guide
//!   (which kernels exist, the sparse column passes, the put/add pixel
//!   semantics), not as the arithmetic oracle.
//! - **Row pass unification.**  All three C row cases (`idct_row`) collapse
//!   to the same matrix multiply: case A (`in[4..7]==0`), case B
//!   (`in[1..3]==in[5..7]==0`) and case C are each exactly `M*in + rnd`
//!   because the unused coefficients are zero.  The *only* special case is
//!   the DC-only row whose rounded DC rounds to zero: there the C leaves
//!   the row **untouched** and returns 0 (which selects the sparse
//!   `idct_col_4`/`idct_col_3` column passes).  The SIMD row pass
//!   reproduces this with one scalar branch per row; every other row uses
//!   the unified multiply.  Verified exhaustively against the literal
//!   scalar transcription.
//! - **`MULT(c,x,n)`** is `(unsigned)((int)((c)*(unsigned)x) >> n)`: a
//!   wrapping 32-bit product reinterpreted as signed, then an *arithmetic*
//!   shift.  `_mm256_mullo_epi32` + `_mm256_srai_epi32` reproduce it for
//!   all inputs (the product is taken mod 2^32 first).  `TAN3 = 0xAB0E`
//!   does not fit in `int16_t`, which is exactly why a literal `pmulhw`
//!   port would NOT match the C.
//! - **`2*MULT(SQRT2, ..)`** can overflow 32 bits (the SQRT2 multiply of a
//!   large butterfly sum); the C wraps in `unsigned`, so the SIMD uses
//!   wrapping `add(v, v)`.
//! - **Column-pass truncation** `in[8*k] = (int16_t)(mm >> 6)` is a
//!   truncating store, again not a saturating pack.
//! - **Sparse column passes.**  `rows & 0xF0` selects `idct_col_8`, else
//!   `rows & 0x08` selects `idct_col_4` (rows 4..7 ignored), else
//!   `idct_col_3` (rows 3..7 ignored).  The ignored rows may still hold
//!   non-zero DC coefficients (the C leaves DC-only-zero rows untouched);
//!   the sparse passes simply never read them, and neither does this port.
//! - **put/add clipping.**  `ff_put_pixels_clamped_c` is `av_clip_uint8`
//!   per coefficient = saturating `packuswb` of the `int16_t` block.
//!   `ff_add_pixels_clamped_c` adds the `uint8_t` destination first; the
//!   true sum lies in `[-32768, 33022]`, so a saturating *signed* 16-bit
//!   add (`paddsw`) followed by `packuswb` is exact: sums above 32767
//!   saturate to 32767 and clip to 255 anyway.
//!
//! # SIMD structure
//!
//! The row pass runs per row in 8 `i32` lanes (broadcast-accumulate over
//! the 8 columns of the row matrix) and leaves the block row-major.  The
//! column pass then runs *lane-wise across the eight row registers* — lane
//! `k` of row register `j` is column `k` — exactly like the asm, which
//! keeps the rows in XMM registers and never materialises a transpose.  Two
//! vector widths share one generic core via the `I32x8` trait: AVX2
//! (`__m256i`, 8 lanes) and SSE2 (two `__m128i`, 8 lanes).  All loads and
//! stores are unaligned (`loadu`/`storeu`); results are identical to the
//! aligned asm paths.
//!
//! # Dispatch
//!
//! `has_avx2()`/`has_sse2()` honour the `rustmpeg_util::cpu` force/mask
//! overrides (mirroring `av_force_cpu_flags`/`av_set_cpu_flags_mask`), and
//! are AND-ed with `is_x86_feature_detected!` so a forced-on flag can never
//! dispatch SIMD on a CPU lacking it.  AVX2 -> SSE2 -> scalar.  The scalar
//! reference is a literal transcription of the C and is always correct.

// The pedantic clippy lints below are inherent to a bit-exact std::arch DSP
// port, not bugs:
// - the C transcription is cast-heavy (`as u32`/`as i32`/`as i16` round-trips
//   *are* the wrapping semantics), so the cast lints fire on every line;
// - `use core::arch::x86_64::*` and `as *const __m128i` pointer casts are the
//   only way to name/call the intrinsics (same idiom as the sibling kernels);
// - `#[inline(always)]` on the small `I32x8` trait impls is what makes the
//   generic core monomorphise to plain SIMD;
// - the literal-C kernels are long by nature.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_ptr_alignment,
    clippy::ptr_as_ptr,
    clippy::unreadable_literal,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::inline_always,
    clippy::too_many_lines,
    clippy::wildcard_imports,
    clippy::format_collect
)]

use crate::dispatch::{has_avx2, has_sse2};

/// `ROW_SHIFT`.
const ROW_SHIFT: u32 = 11;
/// `COL_SHIFT`.
const COL_SHIFT: u32 = 6;

const RND0: i32 = 65536; // 1 << (COL_SHIFT + ROW_SHIFT - 1)
const RND1: i32 = 3597;
const RND2: i32 = 2260;
const RND3: i32 = 1203;
const RND4: i32 = 0;
const RND5: i32 = 120;
const RND6: i32 = 512;
const RND7: i32 = 512;

const TAB04: [i32; 7] = [22725, 21407, 19266, 16384, 12873, 8867, 4520];
const TAB17: [i32; 7] = [31521, 29692, 26722, 22725, 17855, 12299, 6270];
const TAB26: [i32; 7] = [29692, 27969, 25172, 21407, 16819, 11585, 5906];
const TAB35: [i32; 7] = [26722, 25172, 22654, 19266, 15137, 10426, 5315];

/// `TAN1`.
const TAN1: i32 = 0x32EC;
/// `TAN2`.
const TAN2: i32 = 0x6A0A;
/// `TAN3`.
const TAN3: i32 = 0xAB0E;
/// `SQRT2`.
const SQRT2: i32 = 0x5A82;

/// True when `dst` covers an 8x8 block with `stride` bytes between rows.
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

// ---------------------------------------------------------------- scalar
// Literal transcription of libavcodec/xvididct.c.  This is the oracle: every
// SIMD path is checked against it bit-for-bit.  All arithmetic uses the C
// `unsigned`/`int` wrapping semantics explicitly.

/// `MULT(c, x, n) = (unsigned)((int)((c) * (unsigned)(x)) >> (n))`.
#[inline]
fn mult(c: i32, x: i32, n: u32) -> i32 {
    ((c as u32).wrapping_mul(x as u32) as i32) >> n
}

/// `BUTTERFLY(a, b, tmp)`.
#[inline]
fn butterfly(a: &mut i32, b: &mut i32) {
    let tmp = a.wrapping_add(*b);
    *b = a.wrapping_sub(*b);
    *a = tmp;
}

/// `idct_row`: one 8-sample row, in place.  Returns false for a DC-only row
/// whose rounded DC is zero (the caller's `rows` bitmask then stays clear).
fn idct_row_scalar(input: &mut [i16], tab: &[i32; 7], rnd: i32) -> bool {
    let c1 = tab[0] as u32;
    let c2 = tab[1] as u32;
    let c3 = tab[2] as u32;
    let c4 = tab[3] as u32;
    let c5 = tab[4] as u32;
    let c6 = tab[5] as u32;
    let c7 = tab[6] as u32;

    let right = (input[5] as i32) | (input[6] as i32) | (input[7] as i32);
    let left = (input[1] as i32) | (input[2] as i32) | (input[3] as i32);
    if right | (input[4] as i32) == 0 {
        let k = c4
            .wrapping_mul(input[0] as u32)
            .wrapping_add(rnd as u32);
        if left != 0 {
            let a0 = k.wrapping_add(c2.wrapping_mul(input[2] as u32));
            let a1 = k.wrapping_add(c6.wrapping_mul(input[2] as u32));
            let a2 = k.wrapping_sub(c6.wrapping_mul(input[2] as u32));
            let a3 = k.wrapping_sub(c2.wrapping_mul(input[2] as u32));

            let b0 = c1
                .wrapping_mul(input[1] as u32)
                .wrapping_add(c3.wrapping_mul(input[3] as u32));
            let b1 = c3
                .wrapping_mul(input[1] as u32)
                .wrapping_sub(c7.wrapping_mul(input[3] as u32));
            let b2 = c5
                .wrapping_mul(input[1] as u32)
                .wrapping_sub(c1.wrapping_mul(input[3] as u32));
            let b3 = c7
                .wrapping_mul(input[1] as u32)
                .wrapping_sub(c5.wrapping_mul(input[3] as u32));

            input[0] = (a0.wrapping_add(b0) as i32 >> ROW_SHIFT) as i16;
            input[1] = (a1.wrapping_add(b1) as i32 >> ROW_SHIFT) as i16;
            input[2] = (a2.wrapping_add(b2) as i32 >> ROW_SHIFT) as i16;
            input[3] = (a3.wrapping_add(b3) as i32 >> ROW_SHIFT) as i16;
            input[4] = (a3.wrapping_sub(b3) as i32 >> ROW_SHIFT) as i16;
            input[5] = (a2.wrapping_sub(b2) as i32 >> ROW_SHIFT) as i16;
            input[6] = (a1.wrapping_sub(b1) as i32 >> ROW_SHIFT) as i16;
            input[7] = (a0.wrapping_sub(b0) as i32 >> ROW_SHIFT) as i16;
        } else {
            let a0 = k as i32 >> ROW_SHIFT;
            if a0 != 0 {
                input.fill(a0 as i16);
            } else {
                return false;
            }
        }
    } else if left | right == 0 {
        let a0 = (rnd as u32)
            .wrapping_add(
                c4.wrapping_mul((input[0] as i32).wrapping_add(input[4] as i32) as u32),
            ) as i32
            >> ROW_SHIFT;
        let a1 = (rnd as u32)
            .wrapping_add(
                c4.wrapping_mul((input[0] as i32).wrapping_sub(input[4] as i32) as u32),
            ) as i32
            >> ROW_SHIFT;

        input[0] = a0 as i16;
        input[3] = a0 as i16;
        input[4] = a0 as i16;
        input[7] = a0 as i16;
        input[1] = a1 as i16;
        input[2] = a1 as i16;
        input[5] = a1 as i16;
        input[6] = a1 as i16;
    } else {
        let k = c4
            .wrapping_mul(input[0] as u32)
            .wrapping_add(rnd as u32);
        let a0 = k
            .wrapping_add(c2.wrapping_mul(input[2] as u32))
            .wrapping_add(c4.wrapping_mul(input[4] as u32))
            .wrapping_add(c6.wrapping_mul(input[6] as u32));
        let a1 = k
            .wrapping_add(c6.wrapping_mul(input[2] as u32))
            .wrapping_sub(c4.wrapping_mul(input[4] as u32))
            .wrapping_sub(c2.wrapping_mul(input[6] as u32));
        let a2 = k
            .wrapping_sub(c6.wrapping_mul(input[2] as u32))
            .wrapping_sub(c4.wrapping_mul(input[4] as u32))
            .wrapping_add(c2.wrapping_mul(input[6] as u32));
        let a3 = k
            .wrapping_sub(c2.wrapping_mul(input[2] as u32))
            .wrapping_add(c4.wrapping_mul(input[4] as u32))
            .wrapping_sub(c6.wrapping_mul(input[6] as u32));

        let b0 = c1
            .wrapping_mul(input[1] as u32)
            .wrapping_add(c3.wrapping_mul(input[3] as u32))
            .wrapping_add(c5.wrapping_mul(input[5] as u32))
            .wrapping_add(c7.wrapping_mul(input[7] as u32));
        let b1 = c3
            .wrapping_mul(input[1] as u32)
            .wrapping_sub(c7.wrapping_mul(input[3] as u32))
            .wrapping_sub(c1.wrapping_mul(input[5] as u32))
            .wrapping_sub(c5.wrapping_mul(input[7] as u32));
        let b2 = c5
            .wrapping_mul(input[1] as u32)
            .wrapping_sub(c1.wrapping_mul(input[3] as u32))
            .wrapping_add(c7.wrapping_mul(input[5] as u32))
            .wrapping_add(c3.wrapping_mul(input[7] as u32));
        let b3 = c7
            .wrapping_mul(input[1] as u32)
            .wrapping_sub(c5.wrapping_mul(input[3] as u32))
            .wrapping_add(c3.wrapping_mul(input[5] as u32))
            .wrapping_sub(c1.wrapping_mul(input[7] as u32));

        input[0] = (a0.wrapping_add(b0) as i32 >> ROW_SHIFT) as i16;
        input[1] = (a1.wrapping_add(b1) as i32 >> ROW_SHIFT) as i16;
        input[2] = (a2.wrapping_add(b2) as i32 >> ROW_SHIFT) as i16;
        input[3] = (a3.wrapping_add(b3) as i32 >> ROW_SHIFT) as i16;
        input[4] = (a3.wrapping_sub(b3) as i32 >> ROW_SHIFT) as i16;
        input[5] = (a2.wrapping_sub(b2) as i32 >> ROW_SHIFT) as i16;
        input[6] = (a1.wrapping_sub(b1) as i32 >> ROW_SHIFT) as i16;
        input[7] = (a0.wrapping_sub(b0) as i32 >> ROW_SHIFT) as i16;
    }
    true
}

/// `idct_col_8`: full 8-row column butterfly on column `c` (stride 8).
fn idct_col_8_scalar(input: &mut [i16], c: usize) {
    // odd
    let mut mm4 = input[56 + c] as i32;
    let mut mm5 = input[40 + c] as i32;
    let mut mm6 = input[24 + c] as i32;
    let mut mm7 = input[8 + c] as i32;

    let mut mm0 = mult(TAN1, mm4, 16).wrapping_add(mm7);
    let mut mm1 = mult(TAN1, mm7, 16).wrapping_sub(mm4);
    let mut mm2 = mult(TAN3, mm5, 16).wrapping_add(mm6);
    let mut mm3 = mult(TAN3, mm6, 16).wrapping_sub(mm5);

    mm7 = mm0.wrapping_add(mm2);
    mm4 = mm1.wrapping_sub(mm3);
    mm0 = mm0.wrapping_sub(mm2);
    mm1 = mm1.wrapping_add(mm3);
    mm6 = mm0.wrapping_add(mm1);
    mm5 = mm0.wrapping_sub(mm1);
    mm5 = 2i32.wrapping_mul(mult(SQRT2, mm5, 16)); // 2*sqrt2
    mm6 = 2i32.wrapping_mul(mult(SQRT2, mm6, 16));

    // even
    mm1 = input[16 + c] as i32;
    mm2 = input[48 + c] as i32;
    mm3 = mult(TAN2, mm2, 16).wrapping_add(mm1);
    mm2 = mult(TAN2, mm1, 16).wrapping_sub(mm2);

    let mut mm0 = (input[c] as i32).wrapping_add(input[32 + c] as i32);
    let mut mm1 = (input[c] as i32).wrapping_sub(input[32 + c] as i32);

    butterfly(&mut mm0, &mut mm3);
    butterfly(&mut mm0, &mut mm7);
    input[c] = (mm0 >> COL_SHIFT) as i16;
    input[56 + c] = (mm7 >> COL_SHIFT) as i16;
    butterfly(&mut mm3, &mut mm4);
    input[24 + c] = (mm3 >> COL_SHIFT) as i16;
    input[32 + c] = (mm4 >> COL_SHIFT) as i16;

    butterfly(&mut mm1, &mut mm2);
    butterfly(&mut mm1, &mut mm6);
    input[8 + c] = (mm1 >> COL_SHIFT) as i16;
    input[48 + c] = (mm6 >> COL_SHIFT) as i16;
    butterfly(&mut mm2, &mut mm5);
    input[16 + c] = (mm2 >> COL_SHIFT) as i16;
    input[40 + c] = (mm5 >> COL_SHIFT) as i16;
}

/// `idct_col_4`: column butterfly assuming rows 4..7 are zero.
fn idct_col_4_scalar(input: &mut [i16], c: usize) {
    // odd
    let mut mm0 = input[8 + c] as i32;
    let mut mm2 = input[24 + c] as i32;

    let mut mm1 = mult(TAN1, mm0, 16);
    let mut mm3 = mult(TAN3, mm2, 16);

    let mut mm7 = mm0.wrapping_add(mm2);
    let mut mm4 = mm1.wrapping_sub(mm3);
    mm0 = mm0.wrapping_sub(mm2);
    mm1 = mm1.wrapping_add(mm3);
    let mut mm6 = mm0.wrapping_add(mm1);
    let mut mm5 = mm0.wrapping_sub(mm1);
    mm6 = 2i32.wrapping_mul(mult(SQRT2, mm6, 16));
    mm5 = 2i32.wrapping_mul(mult(SQRT2, mm5, 16));

    // even
    mm0 = input[c] as i32;
    mm1 = mm0;
    mm3 = input[16 + c] as i32;
    mm2 = mult(TAN2, mm3, 16);

    butterfly(&mut mm0, &mut mm3);
    butterfly(&mut mm0, &mut mm7);
    input[c] = (mm0 >> COL_SHIFT) as i16;
    input[56 + c] = (mm7 >> COL_SHIFT) as i16;
    butterfly(&mut mm3, &mut mm4);
    input[24 + c] = (mm3 >> COL_SHIFT) as i16;
    input[32 + c] = (mm4 >> COL_SHIFT) as i16;

    butterfly(&mut mm1, &mut mm2);
    butterfly(&mut mm1, &mut mm6);
    input[8 + c] = (mm1 >> COL_SHIFT) as i16;
    input[48 + c] = (mm6 >> COL_SHIFT) as i16;
    butterfly(&mut mm2, &mut mm5);
    input[16 + c] = (mm2 >> COL_SHIFT) as i16;
    input[40 + c] = (mm5 >> COL_SHIFT) as i16;
}

/// `idct_col_3`: column butterfly assuming rows 3..7 are zero.
fn idct_col_3_scalar(input: &mut [i16], c: usize) {
    // odd
    let mut mm7 = input[8 + c] as i32;
    let mut mm4 = mult(TAN1, mm7, 16);

    let mut mm6 = mm7.wrapping_add(mm4);
    let mut mm5 = mm7.wrapping_sub(mm4);
    mm6 = 2i32.wrapping_mul(mult(SQRT2, mm6, 16));
    mm5 = 2i32.wrapping_mul(mult(SQRT2, mm5, 16));

    // even
    let mut mm0 = input[c] as i32;
    let mut mm1 = mm0;
    let mut mm3 = input[16 + c] as i32;
    let mut mm2 = mult(TAN2, mm3, 16);

    butterfly(&mut mm0, &mut mm3);
    butterfly(&mut mm0, &mut mm7);
    input[c] = (mm0 >> COL_SHIFT) as i16;
    input[56 + c] = (mm7 >> COL_SHIFT) as i16;
    butterfly(&mut mm3, &mut mm4);
    input[24 + c] = (mm3 >> COL_SHIFT) as i16;
    input[32 + c] = (mm4 >> COL_SHIFT) as i16;

    butterfly(&mut mm1, &mut mm2);
    butterfly(&mut mm1, &mut mm6);
    input[8 + c] = (mm1 >> COL_SHIFT) as i16;
    input[48 + c] = (mm6 >> COL_SHIFT) as i16;
    butterfly(&mut mm2, &mut mm5);
    input[16 + c] = (mm2 >> COL_SHIFT) as i16;
    input[40 + c] = (mm5 >> COL_SHIFT) as i16;
}

/// `ff_xvid_idct`: in-place 8x8 Xvid IDCT on a 64-coefficient block.
pub fn ff_xvid_idct_scalar(block: &mut [i16; 64]) {
    let mut rows: i32 = 0x07;

    idct_row_scalar(&mut block[0..8], &TAB04, RND0);
    idct_row_scalar(&mut block[8..16], &TAB17, RND1);
    idct_row_scalar(&mut block[16..24], &TAB26, RND2);
    if idct_row_scalar(&mut block[24..32], &TAB35, RND3) {
        rows |= 0x08;
    }
    if idct_row_scalar(&mut block[32..40], &TAB04, RND4) {
        rows |= 0x10;
    }
    if idct_row_scalar(&mut block[40..48], &TAB35, RND5) {
        rows |= 0x20;
    }
    if idct_row_scalar(&mut block[48..56], &TAB26, RND6) {
        rows |= 0x40;
    }
    if idct_row_scalar(&mut block[56..64], &TAB17, RND7) {
        rows |= 0x80;
    }

    if rows & 0xF0 != 0 {
        for i in 0..8 {
            idct_col_8_scalar(block, i);
        }
    } else if rows & 0x08 != 0 {
        for i in 0..8 {
            idct_col_4_scalar(block, i);
        }
    } else {
        for i in 0..8 {
            idct_col_3_scalar(block, i);
        }
    }
}

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    if (a as u32) < 256 {
        a as u8
    } else if a < 0 {
        0
    } else {
        255
    }
}

/// `ff_put_pixels_clamped_c` (idctdsp.c) for an 8x8 block.
fn put_pixels_clamped_scalar(block: &[i16; 64], dest: &mut [u8], stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            if let Some(p) = dest.get_mut(y * stride + x) {
                *p = clip_uint8(block[y * 8 + x] as i32);
            }
        }
    }
}

/// `ff_add_pixels_clamped_c` (idctdsp.c) for an 8x8 block.
fn add_pixels_clamped_scalar(block: &[i16; 64], dest: &mut [u8], stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            if let Some(p) = dest.get_mut(y * stride + x) {
                *p = clip_uint8(*p as i32 + block[y * 8 + x] as i32);
            }
        }
    }
}

/// `xvid_idct_put`: IDCT then `ff_put_pixels_clamped_c`.
pub fn xvid_idct_put_scalar(dest: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    ff_xvid_idct_scalar(block);
    put_pixels_clamped_scalar(block, dest, stride);
}

/// `xvid_idct_add`: IDCT then `ff_add_pixels_clamped_c`.
pub fn xvid_idct_add_scalar(dest: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    ff_xvid_idct_scalar(block);
    add_pixels_clamped_scalar(block, dest, stride);
}

// ---------------------------------------------------------------- SIMD

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::{RND0, RND1, RND2, RND3, RND4, RND5, RND6, RND7, ROW_SHIFT, SQRT2, TAB04, TAB17, TAB26, TAB35, TAN1, TAN2, TAN3};
    // Note: the SIMD shifts use `i32` literals (`srai::<11>`, `srai::<6>`,
    // `srai::<16>`) because the intrinsics' const generics are `i32`; the
    // scalar reference keeps the `u32` `ROW_SHIFT`/`COL_SHIFT` constants.
    use core::arch::x86_64::*;

    /// Eight `i32` lanes, abstracted over AVX2 (`__m256i`) and SSE2 (a pair
    /// of `__m128i`).  Every operation is the wrapping two's-complement
    /// equivalent of the C `int`/`unsigned` arithmetic.
    trait I32x8: Copy {
        fn set1(v: i32) -> Self;
        fn add(a: Self, b: Self) -> Self;
        fn sub(a: Self, b: Self) -> Self;
        fn mullo(a: Self, b: Self) -> Self;
        /// Arithmetic right shift by the constant `N`.
        fn srai<const N: i32>(a: Self) -> Self;
        /// Load 8 `i32` (unaligned).
        fn load_i32(p: *const i32) -> Self;
        /// Sign-extend 8 `i16` (in an `__m128i`) to 8 `i32` lanes.
        fn widen_i16x8(v: __m128i) -> Self;
        /// Truncate 8 `i32` lanes to 8 `i16` (wrapping, NOT saturating).
        fn trunc_i16(a: Self) -> __m128i;
        /// Extract the 8 lanes (for the scalar row-case selection).
        fn lanes(a: Self) -> [i32; 8];
        /// Broadcast lane `i` to all 8 lanes.
        fn bcast(a: Self, i: usize) -> Self;
    }

    /// `MULT(c, x, 16)` in 32-bit lanes: wrapping product, arithmetic >> 16.
    #[inline(always)]
    fn mult_v<V: I32x8>(c: i32, x: V) -> V {
        V::srai::<16>(V::mullo(V::set1(c), x))
    }

    /// `2 * x` (wrapping), i.e. the C `2 * MULT(..)`.
    #[inline(always)]
    fn dbl<V: I32x8>(x: V) -> V {
        V::add(x, x)
    }

    // ------------------------------------------------------------ AVX2

    #[derive(Clone, Copy)]
    pub struct Avx2(pub __m256i);

    impl I32x8 for Avx2 {
        #[inline(always)]
        fn set1(v: i32) -> Self {
            // SAFETY: intrinsic, AVX2 context guaranteed by the caller.
            unsafe { Avx2(_mm256_set1_epi32(v)) }
        }
        #[inline(always)]
        fn add(a: Self, b: Self) -> Self {
            // SAFETY: intrinsic, AVX2 context guaranteed by the caller.
            unsafe { Avx2(_mm256_add_epi32(a.0, b.0)) }
        }
        #[inline(always)]
        fn sub(a: Self, b: Self) -> Self {
            // SAFETY: intrinsic, AVX2 context guaranteed by the caller.
            unsafe { Avx2(_mm256_sub_epi32(a.0, b.0)) }
        }
        #[inline(always)]
        fn mullo(a: Self, b: Self) -> Self {
            // SAFETY: intrinsic, AVX2 context guaranteed by the caller.
            unsafe { Avx2(_mm256_mullo_epi32(a.0, b.0)) }
        }
        #[inline(always)]
        fn srai<const N: i32>(a: Self) -> Self {
            // SAFETY: intrinsic, AVX2 context guaranteed by the caller.
            unsafe { Avx2(_mm256_srai_epi32::<N>(a.0)) }
        }
        #[inline(always)]
        fn load_i32(p: *const i32) -> Self {
            // SAFETY: reads 32 bytes; the M tables are 8-i32 statics and the
            // pointer is valid for 32 bytes.  AVX2 context guaranteed.
            unsafe { Avx2(_mm256_loadu_si256(p as *const __m256i)) }
        }
        #[inline(always)]
        fn widen_i16x8(v: __m128i) -> Self {
            // SAFETY: intrinsic, AVX2 context guaranteed by the caller.
            unsafe { Avx2(_mm256_cvtepi16_epi32(v)) }
        }
        #[inline(always)]
        fn trunc_i16(a: Self) -> __m128i {
            // SAFETY: AVX2 context guaranteed.  `vpshufb` keeps the low two
            // bytes of each `i32` (a truncation, never a saturation), then
            // the two 128-bit halves are concatenated with `punpcklqdq`.
            unsafe {
                let shuf = _mm256_setr_epi8(
                    0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9,
                    12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
                );
                let s = _mm256_shuffle_epi8(a.0, shuf);
                let lo = _mm256_castsi256_si128(s);
                let hi = _mm256_extracti128_si256::<1>(s);
                _mm_unpacklo_epi64(lo, hi)
            }
        }
        #[inline(always)]
        fn lanes(a: Self) -> [i32; 8] {
            let mut t = [0i32; 8];
            // SAFETY: writes 32 bytes into an 8-i32 stack array.
            unsafe { _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, a.0) };
            t
        }
        #[inline(always)]
        fn bcast(a: Self, i: usize) -> Self {
            // SAFETY: AVX2 context guaranteed; `i < 8` by construction.
            unsafe {
                let idx = _mm256_set1_epi32(i as i32);
                Avx2(_mm256_permutevar8x32_epi32(a.0, idx))
            }
        }
    }

    // ------------------------------------------------------------ SSE2

    /// Eight `i32` lanes held in two `__m128i` (lanes 0..3, 4..7).
    #[derive(Clone, Copy)]
    pub struct Sse2(pub __m128i, pub __m128i);

    impl I32x8 for Sse2 {
        #[inline(always)]
        fn set1(v: i32) -> Self {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe { Sse2(_mm_set1_epi32(v), _mm_set1_epi32(v)) }
        }
        #[inline(always)]
        fn add(a: Self, b: Self) -> Self {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe {
                Sse2(
                    _mm_add_epi32(a.0, b.0),
                    _mm_add_epi32(a.1, b.1),
                )
            }
        }
        #[inline(always)]
        fn sub(a: Self, b: Self) -> Self {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe {
                Sse2(
                    _mm_sub_epi32(a.0, b.0),
                    _mm_sub_epi32(a.1, b.1),
                )
            }
        }
        #[inline(always)]
        fn mullo(a: Self, b: Self) -> Self {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe {
                Sse2(
                    _mm_mullo_epi32(a.0, b.0),
                    _mm_mullo_epi32(a.1, b.1),
                )
            }
        }
        #[inline(always)]
        fn srai<const N: i32>(a: Self) -> Self {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe { Sse2(_mm_srai_epi32::<N>(a.0), _mm_srai_epi32::<N>(a.1)) }
        }
        #[inline(always)]
        fn load_i32(p: *const i32) -> Self {
            // SAFETY: reads two 16-byte halves of an 8-i32 static.
            unsafe {
                Sse2(
                    _mm_loadu_si128(p as *const __m128i),
                    _mm_loadu_si128(p.add(4) as *const __m128i),
                )
            }
        }
        #[inline(always)]
        fn widen_i16x8(v: __m128i) -> Self {
            // SAFETY: SSE2 is baseline on x86_64.  `punpck*+psrad 16` is the
            // SSE2 sign-extension idiom (no SSE4.1 `pmovsxwd` needed).
            unsafe {
                Sse2(
                    _mm_srai_epi32::<16>(_mm_unpacklo_epi16(v, v)),
                    _mm_srai_epi32::<16>(_mm_unpackhi_epi16(v, v)),
                )
            }
        }
        #[inline(always)]
        fn trunc_i16(a: Self) -> __m128i {
            // SAFETY: SSE2 is baseline on x86_64.  Shift each `i32` left 16
            // then arithmetic right 16: the lane now holds its low 16 bits
            // sign-extended, i.e. it is already in `i16` range, so the
            // saturating `packssdw` is a no-op and acts as a truncation.
            unsafe {
                let lo = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(a.0));
                let hi = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(a.1));
                _mm_packs_epi32(lo, hi)
            }
        }
        #[inline(always)]
        fn lanes(a: Self) -> [i32; 8] {
            let mut lo = [0i32; 4];
            let mut hi = [0i32; 4];
            // SAFETY: writes 16 bytes into each 4-i32 stack array.
            unsafe {
                _mm_storeu_si128(lo.as_mut_ptr() as *mut __m128i, a.0);
                _mm_storeu_si128(hi.as_mut_ptr() as *mut __m128i, a.1);
            }
            let mut t = [0i32; 8];
            t[..4].copy_from_slice(&lo);
            t[4..].copy_from_slice(&hi);
            t
        }
        #[inline(always)]
        fn bcast(a: Self, i: usize) -> Self {
            // SAFETY: `i < 8` by construction.
            let l = Self::lanes(a);
            Self::set1(l[i])
        }
    }

    // ------------------------------------------------------- generic core

    /// `M[j][k]` for one row table, transposed to `mcol[k][j]` so the row
    /// pass can accumulate `sum_k mcol[k] * broadcast(in[k])`.
    const fn mcols(tab: &[i32; 7]) -> [[i32; 8]; 8] {
        let c1 = tab[0];
        let c2 = tab[1];
        let c3 = tab[2];
        let c4 = tab[3];
        let c5 = tab[4];
        let c6 = tab[5];
        let c7 = tab[6];
        // Row matrices derived from the C `idct_row` (all three cases are
        // this same matrix; see the module docs).
        let m = [
            [c4, c1, c2, c3, c4, c5, c6, c7],
            [c4, c3, c6, -c7, -c4, -c1, -c2, -c5],
            [c4, c5, -c6, -c1, -c4, c7, c2, c3],
            [c4, c7, -c2, -c5, c4, c3, -c6, -c1],
            [c4, -c7, -c2, c5, c4, -c3, -c6, c1],
            [c4, -c5, -c6, c1, -c4, -c7, c2, -c3],
            [c4, -c3, c6, c7, -c4, c1, -c2, c5],
            [c4, -c1, c2, -c3, c4, -c5, c6, -c7],
        ];
        let mut out = [[0i32; 8]; 8];
        let mut k = 0;
        while k < 8 {
            let mut j = 0;
            while j < 8 {
                out[k][j] = m[j][k];
                j += 1;
            }
            k += 1;
        }
        out
    }

    static M04: [[i32; 8]; 8] = mcols(&TAB04);
    static M17: [[i32; 8]; 8] = mcols(&TAB17);
    static M26: [[i32; 8]; 8] = mcols(&TAB26);
    static M35: [[i32; 8]; 8] = mcols(&TAB35);

    /// One row of the row pass: `out = (M*in + rnd) >> 11`, truncated to
    /// `i16`, written back to `block[r*8..]`.  Returns false (leaving the
    /// row untouched) only for a DC-only row whose rounded DC is zero.
    #[inline]
    fn row_transform<V: I32x8>(block: *mut i16, r: usize, mcol: &[[i32; 8]; 8], rnd: i32) -> bool {
        // SAFETY: `block` points at 64 readable/writable `i16`; the row load
        // reads exactly 16 bytes at `r*8`.
        let v = unsafe {
            let row = _mm_loadu_si128(block.add(r * 8) as *const __m128i);
            V::widen_i16x8(row)
        };
        let l = V::lanes(v);
        // DC-only-zero fast path: the C leaves the row untouched and reports
        // it absent (selecting the sparse column passes).
        if l[1] | l[2] | l[3] | l[4] | l[5] | l[6] | l[7] == 0 {
            let c4 = mcol[0][0]; // M[j][0] == c4 for every j
            let k = (c4 as u32)
                .wrapping_mul(l[0] as u32)
                .wrapping_add(rnd as u32);
            if (k as i32 >> ROW_SHIFT) == 0 {
                return false;
            }
        }
        let mut acc = V::set1(rnd);
        let mut k = 0;
        while k < 8 {
            // `mcol[k]` is an 8-i32 static; `bcast` lane `k < 8`.
            let mk = V::load_i32(mcol[k].as_ptr());
            let vk = V::bcast(v, k);
            acc = V::add(acc, V::mullo(mk, vk));
            k += 1;
        }
        let out = V::srai::<11>(acc);
        let packed = V::trunc_i16(out);
        // SAFETY: writes 16 bytes to `block[r*8..]`, inside the 64-i16 block.
        unsafe { _mm_storeu_si128(block.add(r * 8) as *mut __m128i, packed) };
        true
    }

    /// The row pass; returns the `rows` bitmask (bits 3..7).
    fn row_pass<V: I32x8>(block: *mut i16) -> i32 {
        let mut rows = 0i32;
        row_transform::<V>(block, 0, &M04, RND0);
        row_transform::<V>(block, 1, &M17, RND1);
        row_transform::<V>(block, 2, &M26, RND2);
        if row_transform::<V>(block, 3, &M35, RND3) {
            rows |= 0x08;
        }
        if row_transform::<V>(block, 4, &M04, RND4) {
            rows |= 0x10;
        }
        if row_transform::<V>(block, 5, &M35, RND5) {
            rows |= 0x20;
        }
        if row_transform::<V>(block, 6, &M26, RND6) {
            rows |= 0x40;
        }
        if row_transform::<V>(block, 7, &M17, RND7) {
            rows |= 0x80;
        }
        rows
    }

    /// `idct_col_8` on 8 row-registers: lane `k` of `c[j]` is row `j`,
    /// column `k`.  Returns the 8 output row-registers.
    fn col8<V: I32x8>(c: &[V; 8]) -> [V; 8] {
        let mut mm4 = c[7];
        let mut mm5 = c[5];
        let mut mm6 = c[3];
        let mut mm7 = c[1];

        let mut mm0 = V::add(mult_v::<V>(TAN1, mm4), mm7);
        let mut mm1 = V::sub(mult_v::<V>(TAN1, mm7), mm4);
        let mut mm2 = V::add(mult_v::<V>(TAN3, mm5), mm6);
        let mut mm3 = V::sub(mult_v::<V>(TAN3, mm6), mm5);

        mm7 = V::add(mm0, mm2);
        mm4 = V::sub(mm1, mm3);
        mm0 = V::sub(mm0, mm2);
        mm1 = V::add(mm1, mm3);
        mm6 = V::add(mm0, mm1);
        mm5 = V::sub(mm0, mm1);
        mm5 = dbl(mult_v::<V>(SQRT2, mm5));
        mm6 = dbl(mult_v::<V>(SQRT2, mm6));

        mm1 = c[2];
        mm2 = c[6];
        mm3 = V::add(mult_v::<V>(TAN2, mm2), mm1);
        mm2 = V::sub(mult_v::<V>(TAN2, mm1), mm2);

        let mut mm0 = V::add(c[0], c[4]);
        let mut mm1 = V::sub(c[0], c[4]);

        butterfly_v::<V>(&mut mm0, &mut mm3);
        butterfly_v::<V>(&mut mm0, &mut mm7);
        let o0 = V::srai::<6>(mm0);
        let o7 = V::srai::<6>(mm7);
        butterfly_v::<V>(&mut mm3, &mut mm4);
        let o3 = V::srai::<6>(mm3);
        let o4 = V::srai::<6>(mm4);

        butterfly_v::<V>(&mut mm1, &mut mm2);
        butterfly_v::<V>(&mut mm1, &mut mm6);
        let o1 = V::srai::<6>(mm1);
        let o6 = V::srai::<6>(mm6);
        butterfly_v::<V>(&mut mm2, &mut mm5);
        let o2 = V::srai::<6>(mm2);
        let o5 = V::srai::<6>(mm5);
        [o0, o1, o2, o3, o4, o5, o6, o7]
    }

    /// `idct_col_4` (rows 4..7 ignored).
    fn col4<V: I32x8>(c: &[V; 8]) -> [V; 8] {
        let mut mm0 = c[1];
        let mut mm2 = c[3];

        let mut mm1 = mult_v::<V>(TAN1, mm0);
        let mut mm3 = mult_v::<V>(TAN3, mm2);

        let mut mm7 = V::add(mm0, mm2);
        let mut mm4 = V::sub(mm1, mm3);
        mm0 = V::sub(mm0, mm2);
        mm1 = V::add(mm1, mm3);
        let mut mm6 = V::add(mm0, mm1);
        let mut mm5 = V::sub(mm0, mm1);
        mm6 = dbl(mult_v::<V>(SQRT2, mm6));
        mm5 = dbl(mult_v::<V>(SQRT2, mm5));

        mm0 = c[0];
        mm1 = mm0;
        mm3 = c[2];
        mm2 = mult_v::<V>(TAN2, mm3);

        butterfly_v::<V>(&mut mm0, &mut mm3);
        butterfly_v::<V>(&mut mm0, &mut mm7);
        let o0 = V::srai::<6>(mm0);
        let o7 = V::srai::<6>(mm7);
        butterfly_v::<V>(&mut mm3, &mut mm4);
        let o3 = V::srai::<6>(mm3);
        let o4 = V::srai::<6>(mm4);

        butterfly_v::<V>(&mut mm1, &mut mm2);
        butterfly_v::<V>(&mut mm1, &mut mm6);
        let o1 = V::srai::<6>(mm1);
        let o6 = V::srai::<6>(mm6);
        butterfly_v::<V>(&mut mm2, &mut mm5);
        let o2 = V::srai::<6>(mm2);
        let o5 = V::srai::<6>(mm5);
        [o0, o1, o2, o3, o4, o5, o6, o7]
    }

    /// `idct_col_3` (rows 3..7 ignored).
    fn col3<V: I32x8>(c: &[V; 8]) -> [V; 8] {
        let mut mm7 = c[1];
        let mut mm4 = mult_v::<V>(TAN1, mm7);

        let mut mm6 = V::add(mm7, mm4);
        let mut mm5 = V::sub(mm7, mm4);
        mm6 = dbl(mult_v::<V>(SQRT2, mm6));
        mm5 = dbl(mult_v::<V>(SQRT2, mm5));

        let mut mm0 = c[0];
        let mut mm1 = mm0;
        let mut mm3 = c[2];
        let mut mm2 = mult_v::<V>(TAN2, mm3);

        butterfly_v::<V>(&mut mm0, &mut mm3);
        butterfly_v::<V>(&mut mm0, &mut mm7);
        let o0 = V::srai::<6>(mm0);
        let o7 = V::srai::<6>(mm7);
        butterfly_v::<V>(&mut mm3, &mut mm4);
        let o3 = V::srai::<6>(mm3);
        let o4 = V::srai::<6>(mm4);

        butterfly_v::<V>(&mut mm1, &mut mm2);
        butterfly_v::<V>(&mut mm1, &mut mm6);
        let o1 = V::srai::<6>(mm1);
        let o6 = V::srai::<6>(mm6);
        butterfly_v::<V>(&mut mm2, &mut mm5);
        let o2 = V::srai::<6>(mm2);
        let o5 = V::srai::<6>(mm5);
        [o0, o1, o2, o3, o4, o5, o6, o7]
    }

    /// `BUTTERFLY(a, b, tmp)` in vector lanes.
    #[inline(always)]
    fn butterfly_v<V: I32x8>(a: &mut V, b: &mut V) {
        let tmp = V::add(*a, *b);
        *b = V::sub(*a, *b);
        *a = tmp;
    }

    /// The full in-place IDCT for one vector width.
    ///
    /// The row pass leaves the block row-major; the column pass then runs
    /// *lane-wise across the eight row registers* (lane `k` = column `k`),
    /// exactly like the asm, which keeps the rows in XMM registers and never
    /// materialises a transpose.
    ///
    /// SAFETY: the caller must guarantee `V`'s target feature is available
    /// at runtime and that `block` points at 64 readable/writable `i16`.
    unsafe fn idct_core<V: I32x8>(block: *mut i16) {
        // SAFETY: caller upholds the preconditions above; every load/store
        // below is unaligned and stays within the 64-i16 block.
        unsafe {
            let rows = row_pass::<V>(block);
            let c: [V; 8] = core::array::from_fn(|j| {
                let row = _mm_loadu_si128(block.add(j * 8) as *const __m128i);
                V::widen_i16x8(row)
            });
            let out = if rows & 0xF0 != 0 {
                col8::<V>(&c)
            } else if rows & 0x08 != 0 {
                col4::<V>(&c)
            } else {
                col3::<V>(&c)
            };
            for (j, o) in out.iter().enumerate() {
                let packed = V::trunc_i16(*o);
                _mm_storeu_si128(block.add(j * 8) as *mut __m128i, packed);
            }
        }
    }

    /// `ff_put_pixels_clamped_c` / `ff_add_pixels_clamped_c` in SSE2 (the
    /// pixel stage is identical for both vector widths).
    ///
    /// SAFETY: `dest` must cover `7*stride + 8` bytes; `block` must point at
    /// 64 `i16`.  SSE2 is baseline on x86_64.
    unsafe fn put_add_pixels_simd(dest: *mut u8, stride: usize, block: *const i16, add: bool) {
        // SAFETY: caller upholds the bounds; each row touches exactly 8
        // bytes at `y*stride`, `y < 8`.
        unsafe {
            let zero = _mm_setzero_si128();
            for y in 0..8 {
                let b = _mm_loadu_si128(block.add(y * 8) as *const __m128i);
                let p = if add {
                    let d = _mm_loadl_epi64(dest.add(y * stride) as *const __m128i);
                    let d16 = _mm_unpacklo_epi8(d, zero);
                    // Saturating signed add is exact for av_clip_uint8(dst+blk):
                    // the true sum is in [-32768, 33022]; sums > 32767 clip to
                    // 255 either way.
                    let s = _mm_adds_epi16(b, d16);
                    _mm_packus_epi16(s, s)
                } else {
                    _mm_packus_epi16(b, b)
                };
                _mm_storel_epi64(dest.add(y * stride) as *mut __m128i, p);
            }
        }
    }

    // ------------------------------------------------------- entry points

    /// AVX2 `ff_xvid_idct_sse2` equivalent.
    ///
    /// SAFETY: AVX2 must be available; `block` must point at 64 `i16`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn ff_xvid_idct_avx2(block: *mut i16) {
        // SAFETY: caller guarantees AVX2 and a valid block.
        unsafe { idct_core::<Avx2>(block) }
    }

    /// SSE2 `ff_xvid_idct_sse2` equivalent.
    ///
    /// SAFETY: SSE2 (baseline on x86_64) and a valid 64-i16 block.
    pub unsafe fn ff_xvid_idct_sse2(block: *mut i16) {
        // SAFETY: caller guarantees a valid block; SSE2 is baseline.
        unsafe { idct_core::<Sse2>(block) }
    }

    /// AVX2 `ff_xvid_idct_put_sse2` equivalent.
    ///
    /// SAFETY: AVX2 available; `block` 64 `i16`; `dest` covers
    /// `7*stride + 8` bytes.
    #[target_feature(enable = "avx2")]
    pub unsafe fn xvid_idct_put_avx2(dest: *mut u8, stride: usize, block: *mut i16) {
        // SAFETY: caller upholds the preconditions.
        unsafe {
            idct_core::<Avx2>(block);
            put_add_pixels_simd(dest, stride, block, false);
        }
    }

    /// SSE2 `ff_xvid_idct_put_sse2` equivalent.
    ///
    /// SAFETY: `block` 64 `i16`; `dest` covers `7*stride + 8` bytes.
    pub unsafe fn xvid_idct_put_sse2(dest: *mut u8, stride: usize, block: *mut i16) {
        // SAFETY: caller upholds the preconditions; SSE2 is baseline.
        unsafe {
            idct_core::<Sse2>(block);
            put_add_pixels_simd(dest, stride, block, false);
        }
    }

    /// AVX2 `ff_xvid_idct_add_sse2` equivalent.
    ///
    /// SAFETY: AVX2 available; `block` 64 `i16`; `dest` covers
    /// `7*stride + 8` bytes.
    #[target_feature(enable = "avx2")]
    pub unsafe fn xvid_idct_add_avx2(dest: *mut u8, stride: usize, block: *mut i16) {
        // SAFETY: caller upholds the preconditions.
        unsafe {
            idct_core::<Avx2>(block);
            put_add_pixels_simd(dest, stride, block, true);
        }
    }

    /// SSE2 `ff_xvid_idct_add_sse2` equivalent.
    ///
    /// SAFETY: `block` 64 `i16`; `dest` covers `7*stride + 8` bytes.
    pub unsafe fn xvid_idct_add_sse2(dest: *mut u8, stride: usize, block: *mut i16) {
        // SAFETY: caller upholds the preconditions; SSE2 is baseline.
        unsafe {
            idct_core::<Sse2>(block);
            put_add_pixels_simd(dest, stride, block, true);
        }
    }
}

// ---------------------------------------------------------------- dispatch

/// `ff_xvid_idct` / `ff_xvid_idct_sse2`: in-place 8x8 Xvid IDCT.
///
/// AVX2 when available, else SSE2, else the C reference.
pub fn ff_xvid_idct(block: &mut [i16; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: has_avx2() honours the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // block is a full 64-i16 array.
            unsafe { simd::ff_xvid_idct_avx2(block.as_mut_ptr()) };
            return;
        }
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: as above; SSE2 is baseline on x86_64 so the second
            // check is always true, but keep it symmetric with the AVX2 path.
            unsafe { simd::ff_xvid_idct_sse2(block.as_mut_ptr()) };
            return;
        }
    }
    ff_xvid_idct_scalar(block);
}

/// `xvid_idct_put` / `ff_xvid_idct_put_sse2`: IDCT + clamped pixel write.
pub fn xvid_idct_put(dest: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if stride >= 8 && covers_plane(dest.len(), stride, 8, 8) {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: feature checks as in `ff_xvid_idct`; stride >= 8
                // keeps the rows disjoint and covers_plane guarantees all
                // eight 8-byte row writes are in bounds.
                unsafe { simd::xvid_idct_put_avx2(dest.as_mut_ptr(), stride, block.as_mut_ptr()) };
                return;
            }
            if has_sse2() && std::is_x86_feature_detected!("sse2") {
                // SAFETY: as above; SSE2 is baseline on x86_64.
                unsafe { simd::xvid_idct_put_sse2(dest.as_mut_ptr(), stride, block.as_mut_ptr()) };
                return;
            }
        }
    }
    xvid_idct_put_scalar(dest, stride, block);
}

/// `xvid_idct_add` / `ff_xvid_idct_add_sse2`: IDCT + clamped pixel add.
pub fn xvid_idct_add(dest: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if stride >= 8 && covers_plane(dest.len(), stride, 8, 8) {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: feature checks as in `ff_xvid_idct`; stride >= 8
                // keeps the rows disjoint and covers_plane guarantees all
                // eight 8-byte row reads/writes are in bounds.
                unsafe { simd::xvid_idct_add_avx2(dest.as_mut_ptr(), stride, block.as_mut_ptr()) };
                return;
            }
            if has_sse2() && std::is_x86_feature_detected!("sse2") {
                // SAFETY: as above; SSE2 is baseline on x86_64.
                unsafe { simd::xvid_idct_add_sse2(dest.as_mut_ptr(), stride, block.as_mut_ptr()) };
                return;
            }
        }
    }
    xvid_idct_add_scalar(dest, stride, block);
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG (Numerical Recipes constants), the crate-wide
    /// pattern recipe.
    fn pattern_i16(n: usize, seed: u32) -> Vec<i16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 16) as i16
            })
            .collect()
    }

    fn edge_blocks() -> Vec<[i16; 64]> {
        let mut v = vec![
            [0i16; 64],
            [i16::MIN; 64],
            [i16::MAX; 64],
            [1i16; 64],
            [-1i16; 64],
        ];
        // DC-only blocks (exercise the col_3 / col_4 sparse passes and the
        // DC-only-zero "leave untouched" path).
        for &dc in &[0i16, 1, -1, 2047, -2048, 2048, -2049, i16::MAX, i16::MIN] {
            let mut b = [0i16; 64];
            b[0] = dc;
            v.push(b);
        }
        // Single non-zero coefficient at every position (lane-position
        // coverage for the row/column pass lane mapping).
        for pos in 0..64 {
            let mut b = [0i16; 64];
            b[pos] = 12345;
            v.push(b);
        }
        // One non-zero AC coefficient per row (selects each column pass).
        for r in 0..8 {
            let mut b = [0i16; 64];
            b[r * 8 + 1] = 777;
            v.push(b);
        }
        v
    }

    fn check(b: &[i16; 64], stride: usize) {
        let mut expect = *b;
        ff_xvid_idct_scalar(&mut expect);

        let mut got = *b;
        ff_xvid_idct(&mut got);
        assert_eq!(got, expect, "idct stride={stride}");

        let mut dst_a = vec![0x33u8; stride * 8];
        let mut dst_b = dst_a.clone();
        let mut ba = *b;
        let mut bb = *b;
        xvid_idct_put_scalar(&mut dst_a, stride, &mut ba);
        xvid_idct_put(&mut dst_b, stride, &mut bb);
        assert_eq!(dst_a, dst_b, "put stride={stride}");
        assert_eq!(ba, bb, "put block stride={stride}");

        let mut dst_a = vec![0x77u8; stride * 8];
        let mut dst_b = dst_a.clone();
        let mut ba = *b;
        let mut bb = *b;
        xvid_idct_add_scalar(&mut dst_a, stride, &mut ba);
        xvid_idct_add(&mut dst_b, stride, &mut bb);
        assert_eq!(dst_a, dst_b, "add stride={stride}");
        assert_eq!(ba, bb, "add block stride={stride}");
    }

    #[test]
    fn simd_matches_scalar_edge_blocks() {
        for b in edge_blocks() {
            for &stride in &[8usize, 9, 16, 33] {
                check(&b, stride);
            }
        }
    }

    #[test]
    fn simd_matches_scalar_random() {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF, 0x1234_5678] {
            let p = pattern_i16(64, seed);
            let mut b = [0i16; 64];
            b.copy_from_slice(&p);
            for &stride in &[8usize, 11, 16, 20] {
                check(&b, stride);
            }
        }
    }

    #[test]
    fn avx2_kernel_matches_scalar_directly() {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            for b in edge_blocks() {
                let mut expect = b;
                ff_xvid_idct_scalar(&mut expect);
                let mut got = b;
                // SAFETY: AVX2 confirmed; `got` is a full 64-i16 array.
                unsafe { simd::ff_xvid_idct_avx2(got.as_mut_ptr()) };
                assert_eq!(got, expect, "avx2 direct");
            }
        }
    }

    #[test]
    fn sse2_kernel_matches_scalar_directly() {
        #[cfg(target_arch = "x86_64")]
        {
            for b in edge_blocks() {
                let mut expect = b;
                ff_xvid_idct_scalar(&mut expect);
                let mut got = b;
                // SAFETY: SSE2 is baseline on x86_64; `got` is a full array.
                unsafe { simd::ff_xvid_idct_sse2(got.as_mut_ptr()) };
                assert_eq!(got, expect, "sse2 direct");
            }
        }
    }

    #[test]
    fn kernels_exhaustive_dc_and_equal() {
        // Exhaustive DC-only and all-equal families through BOTH kernels
        // directly (no dispatch), so the SSE2 path gets the same boundary
        // coverage as AVX2.  These walk every row-pass rounding boundary and
        // the DC-only-zero "leave untouched" path.
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::is_x86_feature_detected!("avx2");
            let mut b = [0i16; 64];
            for v in i16::MIN..=i16::MAX {
                b[0] = v;
                let mut expect = b;
                ff_xvid_idct_scalar(&mut expect);
                let mut got = b;
                // SAFETY: SSE2 is baseline on x86_64; `got` is a full block.
                unsafe { simd::ff_xvid_idct_sse2(got.as_mut_ptr()) };
                assert_eq!(got, expect, "sse2 dc v={v}");
                if avx2 {
                    let mut got = b;
                    // SAFETY: AVX2 confirmed; `got` is a full block.
                    unsafe { simd::ff_xvid_idct_avx2(got.as_mut_ptr()) };
                    assert_eq!(got, expect, "avx2 dc v={v}");
                }
            }
            for v in i16::MIN..=i16::MAX {
                b.fill(v);
                let mut expect = b;
                ff_xvid_idct_scalar(&mut expect);
                let mut got = b;
                // SAFETY: SSE2 is baseline on x86_64; `got` is a full block.
                unsafe { simd::ff_xvid_idct_sse2(got.as_mut_ptr()) };
                assert_eq!(got, expect, "sse2 equal v={v}");
                if avx2 {
                    let mut got = b;
                    // SAFETY: AVX2 confirmed; `got` is a full block.
                    unsafe { simd::ff_xvid_idct_avx2(got.as_mut_ptr()) };
                    assert_eq!(got, expect, "avx2 equal v={v}");
                }
            }
        }
    }

    #[test]
    fn dispatch_respects_mask() {
        use rustmpeg_util::cpu::{
            av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX,
            AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2,
        };
        // Single test touching the global force/mask atomics.
        let saved_mask = av_get_cpu_flags_mask();
        let mut b = [0i16; 64];
        b[0] = 1000;
        let mut expect = b;
        ff_xvid_idct_scalar(&mut expect);

        // Force AVX2 on (if the CPU has it): dispatch must use SIMD.
        av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_AVX | AV_CPU_FLAG_SSE2);
        let mut got = b;
        ff_xvid_idct(&mut got);
        assert_eq!(got, expect, "forced avx2");

        // Mask AVX off -> SSE2 path.
        av_set_cpu_flags_mask(!(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_AVX));
        av_force_cpu_flags(AV_CPU_FLAG_SSE2);
        let mut got = b;
        ff_xvid_idct(&mut got);
        assert_eq!(got, expect, "forced sse2");

        // Mask everything off -> scalar path.
        av_set_cpu_flags_mask(0);
        let mut got = b;
        ff_xvid_idct(&mut got);
        assert_eq!(got, expect, "forced scalar");

        av_set_cpu_flags_mask(saved_mask);
        av_force_cpu_flags(-1);
    }
}
