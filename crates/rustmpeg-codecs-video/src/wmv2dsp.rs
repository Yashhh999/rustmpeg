//! WMV2 IDCT DSP — literal port of `libavcodec/wmv2dsp.c` +
//! `libavcodec/wmv2dsp.h` (FFmpeg release/9.1), with the
//! `IDCTDSPContext` / scantable-permutation glue from
//! `libavcodec/idctdsp.{c,h}`.
//!
//! # Coverage
//!
//! * [`wmv2_idct_row`] — `wmv2_idct_row(short *b)`: in-place 1-D IDCT of
//!   8 consecutive `int16_t` coefficients (one row of the 8x8 block).
//! * [`wmv2_idct_col`] — `wmv2_idct_col(short *b)`: in-place 1-D IDCT of
//!   8 coefficients at stride 8 (one column).
//! * [`wmv2_idct_add_c`] — `wmv2_idct_add_c(uint8_t *dest, ptrdiff_t
//!   line_size, int16_t *block)`: row IDCT, column IDCT, then
//!   `dest[i] = av_clip_uint8(dest[i] + block[i])`.
//! * [`wmv2_idct_put_c`] — `wmv2_idct_put_c(...)`: same but
//!   `dest[i] = av_clip_uint8(block[i])`.
//! * [`ff_wmv2dsp_init`] — installs the two C kernels into an
//!   [`IDCTDSPContext`], sets `perm_type = FF_IDCT_PERM_NONE` and the
//!   identity `idct_permutation` (via `ff_init_scantable_permutation`).
//!
//! # Mapping onto the local model
//!
//! C passes raw `short *` / `uint8_t *` pointers and a `ptrdiff_t`
//! line size. The Rust kernels take `&mut [i16]` + a row/column offset
//! (mirroring C's `block + i` pointer arithmetic) and `&mut [u8]`
//! slices; `line_size: isize` matches the `IdctPutFn` / `IdctAddFn`
//! aliases in [`rustmpeg_codec_core::idctdsp`]. Row `r`, column `c` of
//! the destination is byte `r * line_size + c`. Both kernels read and
//! write exactly the 8x8 block; the coefficient block is mutated in
//! place (the C code transforms `block` through, it is not `const`).
//!
//! All integer math is 32-bit two's-complement **wrapping** (`wrapping_*`),
//! matching the C `int` expressions compiled with `-fwrapv` (the oracle
//! harness is built that way). The only unsigned operation is the
//! `181U` multiply in [`mul181`] (see #Traps).
//!
//! # Traps
//!
//! * **The `181U` unsigned multiply.** `s1`/`s2` are
//!   `(int)(181U * (a1 - a5 ± a7 ∓ a3) + 128) >> 8`. The `181U` makes
//!   the multiply *and* the `+128` unsigned 32-bit; the cast back to
//!   `int` is bit-preserving and `>> 8` is arithmetic. The argument
//!   reaches ~±486e6, so `181 * x` overflows 32 bits and the unsigned
//!   wrap is essential — a signed multiply (or `i64`) gives different
//!   results. [`mul181`] reproduces it exactly.
//! * **Column extended precision.** [`wmv2_idct_col`] step 1 pre-shifts
//!   every product sum by `>> 3` *before* the butterfly, while
//!   [`wmv2_idct_row`] has no pre-shift. The `+4` rounding is added to
//!   `a1, a7, a5, a3, a2, a6` but **not** to `a0` / `a4` (the C source
//!   has no `+4` on those two lines).
//! * **Different shifts.** Row outputs are `(sum + (1 << 7)) >> 8`;
//!   column outputs are `(sum + (1 << 13)) >> 14` on the pre-reduced
//!   values. A column of small coefficients can round to all zeros
//!   (see the `wmv2dsp_col_ramp_rounds_to_zero` unit test) — that is
//!   correct, not a bug.
//! * **`W4 == W0`.** Both are 2048; the C `#define`s both names, so the
//!   port keeps both constants.
//! * **In-place mutation.** `wmv2_idct_add_c` / `wmv2_idct_put_c`
//!   transform `block` in place (rows then columns) and then read the
//!   transformed coefficients for the pixel pass. Calling them twice on
//!   the same block is *not* idempotent.
//! * **`av_clip_uint8(dest + block)`.** `uint8_t + int16_t` promotes to
//!   `int`; the sum is clipped to `[0, 255]` (`av_clip_uint8`), not
//!   wrapped.
//! * **`ff_wmv2dsp_init` sets `c->idct = NULL`.** The local
//!   [`IDCTDSPContext`] models the slot as a non-optional `fn` pointer,
//!   so the port installs a panicking placeholder instead (see
//!   [`null_idct`]). `wmv2dec.c` only ever calls `idct_add` / `idct_put`
//!   (`wmv2_add_block`), never `idct`, so this is unobservable in
//!   practice.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_wmv2dsp_init_mips` override is not
//!   ported (SIMD kernels belong to `rustmpeg-simd`). [`ff_wmv2dsp_init`]
//!   installs the C reference kernels, which are bit-exact with the asm
//!   kernels for all valid inputs.
//! * C takes `ptrdiff_t line_size` and supports negative strides when the
//!   caller points at the last row of a larger buffer. A safe Rust slice
//!   cannot address memory before its start, so only non-negative strides
//!   are supported; a negative stride panics with a clear message.
//! * C does not bounds-check the coefficient/pixel buffers; Rust panics
//!   if `block` / `dest` is too short for the 8x8 access (and the
//!   `off + 8` / `off + 8 * 7` span for the row/column helpers).
//! * `line_size` must be `>= 8` for the 8-wide pixel pass to stay inside
//!   a contiguous `dest` (the C code has the same requirement); the port
//!   does not special-case smaller strides.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    // The C source spells the column butterflies `b[8 * 0]`, `b[8 * 1]`,
    // ... literally; keep that structure instead of "simplifying" it.
    clippy::identity_op,
    clippy::erasing_op
)]

use rustmpeg_codec_core::idctdsp::{
    ff_init_scantable_permutation, IDCTDSPContext, FfIdctPermNone,
};
use rustmpeg_util::char::av_clip_uint8;

const W0: i32 = 2048;
const W1: i32 = 2841; /* 2048*sqrt (2)*cos (1*pi/16) */
const W2: i32 = 2676; /* 2048*sqrt (2)*cos (2*pi/16) */
const W3: i32 = 2408; /* 2048*sqrt (2)*cos (3*pi/16) */
/// `2048*sqrt (2)*cos (4*pi/16)`. Defined by the C `#define` but never
/// referenced (the C source uses `W0` for the `a0`/`a4` butterflies);
/// kept for literalness.
#[allow(dead_code)]
const W4: i32 = 2048;
const W5: i32 = 1609; /* 2048*sqrt (2)*cos (5*pi/16) */
const W6: i32 = 1108; /* 2048*sqrt (2)*cos (6*pi/16) */
const W7: i32 = 565; /* 2048*sqrt (2)*cos (7*pi/16) */

/// C `(int)(181U * x + 128) >> 8`: the multiply and the `+ 128` are
/// **unsigned** 32-bit (`181U`), the cast back to `int` is bit-preserving
/// and the shift is arithmetic. `x` can be large enough that `181 * x`
/// overflows 32 bits (|x| reaches ~486e6), so the unsigned wrap is
/// essential — a signed multiply would differ.
#[inline]
fn mul181(x: i32) -> i32 {
    ((181u32.wrapping_mul(x as u32).wrapping_add(128)) as i32) >> 8
}

/// `wmv2_idct_row(short *b)` — in-place 1-D IDCT of the 8 consecutive
/// coefficients `b[off .. off + 8]`.
pub fn wmv2_idct_row(b: &mut [i16], off: usize) {
    let b0 = i32::from(b[off]);
    let b1 = i32::from(b[off + 1]);
    let b2 = i32::from(b[off + 2]);
    let b3 = i32::from(b[off + 3]);
    let b4 = i32::from(b[off + 4]);
    let b5 = i32::from(b[off + 5]);
    let b6 = i32::from(b[off + 6]);
    let b7 = i32::from(b[off + 7]);

    /* step 1 */
    let a1 = W1.wrapping_mul(b1).wrapping_add(W7.wrapping_mul(b7));
    let a7 = W7.wrapping_mul(b1).wrapping_sub(W1.wrapping_mul(b7));
    let a5 = W5.wrapping_mul(b5).wrapping_add(W3.wrapping_mul(b3));
    let a3 = W3.wrapping_mul(b5).wrapping_sub(W5.wrapping_mul(b3));
    let a2 = W2.wrapping_mul(b2).wrapping_add(W6.wrapping_mul(b6));
    let a6 = W6.wrapping_mul(b2).wrapping_sub(W2.wrapping_mul(b6));
    let a0 = W0.wrapping_mul(b0).wrapping_add(W0.wrapping_mul(b4));
    let a4 = W0.wrapping_mul(b0).wrapping_sub(W0.wrapping_mul(b4));

    /* step 2 */
    let s1 = mul181(a1.wrapping_sub(a5).wrapping_add(a7).wrapping_sub(a3));
    let s2 = mul181(a1.wrapping_sub(a5).wrapping_sub(a7).wrapping_add(a3));

    /* step 3 */
    b[off] = (a0
        .wrapping_add(a2)
        .wrapping_add(a1)
        .wrapping_add(a5)
        .wrapping_add(1 << 7)
        >> 8) as i16;
    b[off + 1] = (a4
        .wrapping_add(a6)
        .wrapping_add(s1)
        .wrapping_add(1 << 7)
        >> 8) as i16;
    b[off + 2] = (a4
        .wrapping_sub(a6)
        .wrapping_add(s2)
        .wrapping_add(1 << 7)
        >> 8) as i16;
    b[off + 3] = (a0
        .wrapping_sub(a2)
        .wrapping_add(a7)
        .wrapping_add(a3)
        .wrapping_add(1 << 7)
        >> 8) as i16;
    b[off + 4] = (a0
        .wrapping_sub(a2)
        .wrapping_sub(a7)
        .wrapping_sub(a3)
        .wrapping_add(1 << 7)
        >> 8) as i16;
    b[off + 5] = (a4
        .wrapping_sub(a6)
        .wrapping_sub(s2)
        .wrapping_add(1 << 7)
        >> 8) as i16;
    b[off + 6] = (a4
        .wrapping_add(a6)
        .wrapping_sub(s1)
        .wrapping_add(1 << 7)
        >> 8) as i16;
    b[off + 7] = (a0
        .wrapping_add(a2)
        .wrapping_sub(a1)
        .wrapping_sub(a5)
        .wrapping_add(1 << 7)
        >> 8) as i16;
}

/// `wmv2_idct_col(short *b)` — in-place 1-D IDCT of the 8 coefficients
/// `b[off], b[off + 8], .., b[off + 56]` (column `off` of a row-major
/// 8x8 block). Step 1 uses extended precision (`>> 3` pre-shift).
pub fn wmv2_idct_col(b: &mut [i16], off: usize) {
    let b0 = i32::from(b[off + 8 * 0]);
    let b1 = i32::from(b[off + 8 * 1]);
    let b2 = i32::from(b[off + 8 * 2]);
    let b3 = i32::from(b[off + 8 * 3]);
    let b4 = i32::from(b[off + 8 * 4]);
    let b5 = i32::from(b[off + 8 * 5]);
    let b6 = i32::from(b[off + 8 * 6]);
    let b7 = i32::from(b[off + 8 * 7]);

    /* step 1, with extended precision */
    let a1 = W1
        .wrapping_mul(b1)
        .wrapping_add(W7.wrapping_mul(b7))
        .wrapping_add(4)
        >> 3;
    let a7 = W7
        .wrapping_mul(b1)
        .wrapping_sub(W1.wrapping_mul(b7))
        .wrapping_add(4)
        >> 3;
    let a5 = W5
        .wrapping_mul(b5)
        .wrapping_add(W3.wrapping_mul(b3))
        .wrapping_add(4)
        >> 3;
    let a3 = W3
        .wrapping_mul(b5)
        .wrapping_sub(W5.wrapping_mul(b3))
        .wrapping_add(4)
        >> 3;
    let a2 = W2
        .wrapping_mul(b2)
        .wrapping_add(W6.wrapping_mul(b6))
        .wrapping_add(4)
        >> 3;
    let a6 = W6
        .wrapping_mul(b2)
        .wrapping_sub(W2.wrapping_mul(b6))
        .wrapping_add(4)
        >> 3;
    let a0 = W0
        .wrapping_mul(b0)
        .wrapping_add(W0.wrapping_mul(b4))
        >> 3;
    let a4 = W0
        .wrapping_mul(b0)
        .wrapping_sub(W0.wrapping_mul(b4))
        >> 3;

    /* step 2 */
    let s1 = mul181(a1.wrapping_sub(a5).wrapping_add(a7).wrapping_sub(a3));
    let s2 = mul181(a1.wrapping_sub(a5).wrapping_sub(a7).wrapping_add(a3));

    /* step 3 */
    b[off + 8 * 0] = (a0
        .wrapping_add(a2)
        .wrapping_add(a1)
        .wrapping_add(a5)
        .wrapping_add(1 << 13)
        >> 14) as i16;
    b[off + 8 * 1] = (a4
        .wrapping_add(a6)
        .wrapping_add(s1)
        .wrapping_add(1 << 13)
        >> 14) as i16;
    b[off + 8 * 2] = (a4
        .wrapping_sub(a6)
        .wrapping_add(s2)
        .wrapping_add(1 << 13)
        >> 14) as i16;
    b[off + 8 * 3] = (a0
        .wrapping_sub(a2)
        .wrapping_add(a7)
        .wrapping_add(a3)
        .wrapping_add(1 << 13)
        >> 14) as i16;
    b[off + 8 * 4] = (a0
        .wrapping_sub(a2)
        .wrapping_sub(a7)
        .wrapping_sub(a3)
        .wrapping_add(1 << 13)
        >> 14) as i16;
    b[off + 8 * 5] = (a4
        .wrapping_sub(a6)
        .wrapping_sub(s2)
        .wrapping_add(1 << 13)
        >> 14) as i16;
    b[off + 8 * 6] = (a4
        .wrapping_add(a6)
        .wrapping_sub(s1)
        .wrapping_add(1 << 13)
        >> 14) as i16;
    b[off + 8 * 7] = (a0
        .wrapping_add(a2)
        .wrapping_sub(a1)
        .wrapping_sub(a5)
        .wrapping_add(1 << 13)
        >> 14) as i16;
}

/// Assert a non-negative stride and widen it. Private so the public
/// kernels do not trip `clippy::missing_panics_doc`.
#[inline]
fn nonneg_stride(stride: isize) -> usize {
    assert!(
        stride >= 0,
        "negative stride {stride} cannot be addressed by a Rust slice"
    );
    stride as usize
}

/// `wmv2_idct_add_c(uint8_t *dest, ptrdiff_t line_size, int16_t *block)`:
/// IDCT the block in place, then `dest[i] = av_clip_uint8(dest[i] + block[i])`.
pub fn wmv2_idct_add_c(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    for i in (0..64).step_by(8) {
        wmv2_idct_row(&mut block[..], i);
    }
    for i in 0..8 {
        wmv2_idct_col(&mut block[..], i);
    }

    let ls = nonneg_stride(line_size);
    for y in 0..8 {
        let o = y * ls;
        for x in 0..8 {
            dest[o + x] = av_clip_uint8(i32::from(dest[o + x]) + i32::from(block[y * 8 + x]));
        }
    }
}

/// `wmv2_idct_put_c(uint8_t *dest, ptrdiff_t line_size, int16_t *block)`:
/// IDCT the block in place, then `dest[i] = av_clip_uint8(block[i])`.
pub fn wmv2_idct_put_c(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    for i in (0..64).step_by(8) {
        wmv2_idct_row(&mut block[..], i);
    }
    for i in 0..8 {
        wmv2_idct_col(&mut block[..], i);
    }

    let ls = nonneg_stride(line_size);
    for y in 0..8 {
        let o = y * ls;
        for x in 0..8 {
            dest[o + x] = av_clip_uint8(i32::from(block[y * 8 + x]));
        }
    }
}

/// Placeholder for the C `c->idct = NULL` in [`ff_wmv2dsp_init`]. The
/// local [`IDCTDSPContext`] models the slot as a non-optional `fn`
/// pointer, so a call panics instead of dereferencing NULL. `wmv2dec.c`
/// only ever calls `idct_add` / `idct_put` (`wmv2_add_block`), never
/// `idct`, so this is unobservable in practice.
fn null_idct(_block: &mut [i16; 64]) {
    panic!("IDCTDSPContext::idct is NULL after ff_wmv2dsp_init (C sets it to NULL)");
}

/// `av_cold void ff_wmv2dsp_init(IDCTDSPContext *c)` — installs the WMV2
/// C IDCT kernels and the `FF_IDCT_PERM_NONE` identity permutation.
pub fn ff_wmv2dsp_init(c: &mut IDCTDSPContext) {
    c.idct_add = wmv2_idct_add_c;
    c.idct_put = wmv2_idct_put_c;
    c.idct = null_idct;
    c.perm_type = FfIdctPermNone;

    ff_init_scantable_permutation(&mut c.idct_permutation, c.perm_type);
}

// ============================================================================
// Unit tests (known-answer vectors from the gcc-compiled verbatim-C oracle,
// see tests/oracle_video_wmv2dsp.rs for the full 682-case transcript).
// ============================================================================

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]

    use super::*;

    fn unhex_i16(s: &str) -> Vec<i16> {
        (0..s.len())
            .step_by(4)
            .map(|i| {
                let lo = u8::from_str_radix(&s[i..i + 2], 16).unwrap();
                let hi = u8::from_str_radix(&s[i + 2..i + 4], 16).unwrap();
                i16::from_le_bytes([lo, hi])
            })
            .collect()
    }

    fn unhex_u8(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// `wmv2_idct_row` on the ramp [1, 2, .., 8] (C oracle `ROW_RAMP`).
    #[test]
    fn wmv2dsp_row_ramp_known_answer() {
        let mut b = [0i16; 64];
        for (i, v) in b.iter_mut().take(8).enumerate() {
            *v = i as i16 + 1;
        }
        wmv2_idct_row(&mut b, 0);
        assert_eq!(&b[..8], &[225, -199, 85, -67, 39, -29, 15, -6]);
    }

    /// `wmv2_idct_row` on a single AC coefficient k=3, v=-32768
    /// (C oracle `ROW_AC`).
    #[test]
    fn wmv2dsp_row_ac_known_answer() {
        let mut b = [0i16; 64];
        b[3] = -32768;
        wmv2_idct_row(&mut b, 0);
        assert_eq!(
            &b[..8],
            &[19456, 6774, -29677, 9344, -9344, 29678, -6773, -19456]
        );
    }

    /// `wmv2_idct_row` on DC 2048 (C oracle `ROW_DC`).
    #[test]
    fn wmv2dsp_row_dc_known_answer() {
        let mut b = [0i16; 64];
        b[0] = 2048;
        wmv2_idct_row(&mut b, 0);
        assert_eq!(&b[..8], &[16384; 8]);
    }

    /// `wmv2_idct_col` on a small ramp rounds to all zeros (the column
    /// pass has the `>> 3` pre-shift and `>> 14` final shift) — C oracle
    /// `COL_RAMP`.
    #[test]
    fn wmv2dsp_col_ramp_rounds_to_zero() {
        let mut b = [0i16; 64];
        for i in 0..8 {
            b[8 * i] = i as i16 + 1;
        }
        wmv2_idct_col(&mut b, 0);
        assert_eq!(&b[..], &[0i16; 64]);
    }

    /// `wmv2_idct_col` on the large ramp (i+1)*8192 (C oracle
    /// `COL_LRAMP`). Only column 0 is non-zero.
    #[test]
    fn wmv2dsp_col_large_ramp_known_answer() {
        let mut b = [0i16; 64];
        for i in 0..8 {
            b[8 * i] = ((i + 1) * 8192) as i16;
        }
        wmv2_idct_col(&mut b, 0);
        let want: [i16; 64] = [
            -271, 0, 0, 0, 0, 0, 0, 0, 660, 0, 0, 0, 0, 0, 0, 0, -46, 0, 0, 0, 0, 0, 0, 0, -517,
            0, 0, 0, 0, 0, 0, 0, -860, 0, 0, 0, 0, 0, 0, 0, 320, 0, 0, 0, 0, 0, 0, 0, 1114, 0,
            0, 0, 0, 0, 0, 0, 625, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert_eq!(&b[..], &want[..]);
    }

    /// `wmv2_idct_col` on DC 2048 (C oracle `COL_DC`).
    #[test]
    fn wmv2dsp_col_dc_known_answer() {
        let mut b = [0i16; 64];
        b[0] = 2048;
        wmv2_idct_col(&mut b, 0);
        let mut want = [0i16; 64];
        for i in 0..8 {
            want[8 * i] = 32;
        }
        assert_eq!(&b[..], &want[..]);
    }

    /// `wmv2_idct_put_c` DC 2048, dest 0 (C oracle `PUT_DC`): the IDCT
    /// output is 512, clipped to 255.
    #[test]
    fn wmv2dsp_put_dc_known_answer() {
        let mut b = [0i16; 64];
        b[0] = 2048;
        let mut dest = [0u8; 64];
        wmv2_idct_put_c(&mut dest, 8, &mut b);
        assert_eq!(&dest[..], &[255u8; 64]);
    }

    /// `wmv2_idct_add_c` DC 2048, dest 0x80 (C oracle `ADD_DC`):
    /// 0x80 + 512 = 640, clipped to 255.
    #[test]
    fn wmv2dsp_add_dc_known_answer() {
        let mut b = [0i16; 64];
        b[0] = 2048;
        let mut dest = [0x80u8; 64];
        wmv2_idct_add_c(&mut dest, 8, &mut b);
        assert_eq!(&dest[..], &[255u8; 64]);
    }

    /// `wmv2_idct_put_c` on the extreme alternating block, dest 0xff,
    /// stride 9 (C oracle `PUT_ALT`).
    #[test]
    fn wmv2dsp_put_alt_known_answer() {
        const WANT: &str = concat!(
            "ff00ff00ff00ffff",
            "ff00390007000000",
            "00ffb100ff00ff00",
            "fcb9ff001000ff00",
            "ff0000ff6000ff00",
            "f6008864ff000200",
            "2b00280000ff3800",
            "b0ff8fff4f3aff18",
        );
        let mut b = [0i16; 64];
        for (i, v) in b.iter_mut().enumerate() {
            *v = if i & 1 != 0 { 32767 } else { -32768 };
        }
        let mut dest = [0xffu8; 80];
        wmv2_idct_put_c(&mut dest, 9, &mut b);
        // The oracle printed the first 64 bytes; with stride 9 the last
        // row starts at byte 63 and writes 63..=70, so only bytes 72..80
        // are guaranteed untouched 0xff.
        let want = unhex_u8(WANT);
        assert_eq!(&dest[..64], &want[..]);
        assert_eq!(&dest[72..], &[0xffu8; 8]);
    }

    /// `ff_wmv2dsp_init` installs the C kernels, the identity permutation
    /// and `FF_IDCT_PERM_NONE`, and leaves the other context fields alone.
    #[test]
    fn wmv2dsp_init_installs_c_paths() {
        let mut c = IDCTDSPContext::default();
        let pp = c.put_pixels_clamped as usize;
        let pps = c.put_signed_pixels_clamped as usize;
        let ap = c.add_pixels_clamped as usize;
        let mpeg4 = c.mpeg4_studio_profile;

        ff_wmv2dsp_init(&mut c);

        assert_eq!(c.perm_type, FfIdctPermNone);
        assert_eq!(c.idct_permutation, core::array::from_fn(|i| i as u8));
        assert_eq!(
            c.idct_add as usize,
            wmv2_idct_add_c as *const () as usize
        );
        assert_eq!(
            c.idct_put as usize,
            wmv2_idct_put_c as *const () as usize
        );
        assert_eq!(c.put_pixels_clamped as usize, pp);
        assert_eq!(c.put_signed_pixels_clamped as usize, pps);
        assert_eq!(c.add_pixels_clamped as usize, ap);
        assert_eq!(c.mpeg4_studio_profile, mpeg4);

        // The installed kernels behave like the direct functions.
        let mut b = [0i16; 64];
        b[0] = 2048;
        let mut a = [0u8; 64];
        let mut d = [0u8; 64];
        (c.idct_put)(&mut a, 8, &mut b);
        let mut b2 = [0i16; 64];
        b2[0] = 2048;
        wmv2_idct_put_c(&mut d, 8, &mut b2);
        assert_eq!(a, d);

        // C sets c->idct = NULL; the port's placeholder must panic.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut blk = [0i16; 64];
            (c.idct)(&mut blk);
        }));
        assert!(r.is_err(), "idct placeholder must panic");
    }

    /// Negative stride and short slices panic (C would be UB).
    #[test]
    fn wmv2dsp_edge_cases() {
        let mut b = [0i16; 64];
        let mut dest = [0u8; 64];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wmv2_idct_put_c(&mut dest, -8, &mut b);
        }));
        assert!(r.is_err(), "negative stride must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wmv2_idct_add_c(&mut dest, -8, &mut b);
        }));
        assert!(r.is_err(), "negative stride must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut short = [0u8; 4];
            wmv2_idct_put_c(&mut short, 8, &mut b);
        }));
        assert!(r.is_err(), "short dest must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut short = [0i16; 8];
            wmv2_idct_row(&mut short, 1);
        }));
        assert!(r.is_err(), "short row block must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut short = [0i16; 8];
            wmv2_idct_col(&mut short, 0);
        }));
        assert!(r.is_err(), "short col block must panic");
    }

    /// The full 64-coefficient row/column transform on a random block
    /// matches the C oracle raw fixtures (raw row c=0 / col c=2).
    #[test]
    fn wmv2dsp_row_col_raw_fixtures() {
        const ROW_BLOCK: &str = "77276a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c88887953a5551637c44abd50eef15ab70010fa6225c192da433b3ea76305d6d188f97c70a40e12fcc07bba0de9ea578c0d11f1af2a0a98bf460c31746daedec6869a7bdda1e71601cdfcb6fae8235ea10f62fd2c25939ce4422d3c816387d90b817";
        const ROW_DST: &str = "5a4604449320400a650b5b468e704166ff75528b89b2549aa341a63acd11c88887953a5551637c44abd50eef15ab70010fa6225c192da433b3ea76305d6d188f97c70a40e12fcc07bba0de9ea578c0d11f1af2a0a98bf460c31746daedec6869a7bdda1e71601cdfcb6fae8235ea10f62fd2c25939ce4422d3c816387d90b817";
        const COL_BLOCK: &str = "77276a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c88887953a5551637c44abd50eef15ab70010fa6225c192da433b3ea76305d6d188f97c70a40e12fcc07bba0de9ea578c0d11f1af2a0a98bf460c31746daedec6869a7bdda1e71601cdfcb6fae8235ea10f62fd2c25939ce4422d3c816387d90b817";
        const COL_DST: &str = "07fe6a5ec1fa2c959b0e3e73858120858100528b89b2549aa341a63acd11c888b6ff3a5551637c44abd50eef15ab70018e05225c192da433b3ea76305d6d188f62ff0a40e12fcc07bba0de9ea578c0d16002f2a0a98bf460c31746daedec68696703da1e71601cdfcb6fae8235ea10f6f9fbc25939ce4422d3c816387d90b817";
        let row_block = unhex_i16(ROW_BLOCK);
        let row_dst = unhex_i16(ROW_DST);
        let col_block = unhex_i16(COL_BLOCK);
        let col_dst = unhex_i16(COL_DST);
        assert_eq!(row_block.len(), 64);
        assert_eq!(row_dst.len(), 64);
        assert_eq!(col_block.len(), 64);
        assert_eq!(col_dst.len(), 64);

        let mut b: [i16; 64] = row_block.try_into().unwrap();
        wmv2_idct_row(&mut b, 0);
        assert_eq!(&b[..], &row_dst[..]);

        let mut b: [i16; 64] = col_block.try_into().unwrap();
        wmv2_idct_col(&mut b, 0);
        assert_eq!(&b[..], &col_dst[..]);
    }
}
