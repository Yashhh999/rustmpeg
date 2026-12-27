//! RV30/40 decoder common DSP - literal port of `libavcodec/rv34dsp.c` +
//! `libavcodec/rv34dsp.h` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`rv34_idct_add_c`] - 4x4 inverse transform + sample reconstruction
//!   with rounding, installed in [`Rv34DspContext::rv34_idct_add`].
//! * [`rv34_inv_transform_noround_c`] - full 4x4 inverse transform, no
//!   rounding (1.5x scaled), installed in
//!   [`Rv34DspContext::rv34_inv_transform`].
//! * [`rv34_idct_dc_add_c`] - rounded DC-only reconstruction, installed in
//!   [`Rv34DspContext::rv34_idct_dc_add`].
//! * [`rv34_inv_transform_dc_noround_c`] - DC-only inverse transform, no
//!   rounding, installed in [`Rv34DspContext::rv34_inv_transform_dc`].
//! * [`Rv34DspContext`] - the full `RV34DSPContext` of `rv34dsp.h` - and
//!   [`ff_rv34dsp_init`].
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *` / `int16_t *` pointers and a `ptrdiff_t stride`
//! in bytes. The Rust kernels take `dst: &mut [u8]` (block at row 0,
//! column 0), `block: &mut [i16]` (at least 16 coefficients) and
//! `stride: isize`. Row `r`, column `c` is byte `r * stride + c`. The
//! header's alignment contract is a SIMD-only concern: the scalar C kernels
//! (and therefore this port) only perform byte / 16-bit accesses.
//!
//! All arithmetic is 32-bit two's-complement. For `int16_t` block inputs
//! every transform intermediate fits `i32` (largest `|temp|` ~ 1.64e6,
//! largest second-pass value ~ 1.3e8), so the butterflies use plain `i32`
//! math; only the DC scalings (`13*13*dc`, `13*13*3*block[0]`) use
//! `wrapping_mul` to match the two's-complement `imul` of the C/x86 build
//! for arbitrary `i32` DC values (the oracle harness is compiled with
//! `-fwrapv`).
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_rv34dsp_init_{x86,arm,riscv}` overrides
//!   are not ported (SIMD kernels belong to `rustmpeg-simd`, whose
//!   `rv34dsp` module dispatches them). [`ff_rv34dsp_init`] installs the C
//!   reference functions. Note: the upstream x86 asm is *not* bit-exact
//!   with this C reference for arbitrary `int16_t` blocks / `int` DC
//!   values (it uses 16-bit saturating adds and wrapping multiplies); the
//!   SIMD kernels in `rustmpeg-simd` are widened to 32-bit lanes so they
//!   reproduce this C reference exactly.
//! * C supports negative strides when the caller points at the last row of
//!   a larger buffer. A safe Rust slice cannot address memory before its
//!   start, so only non-negative strides are supported; a negative stride
//!   panics with a clear message.
//! * C does not bounds-check the pixel / block buffers; Rust panics if
//!   `block.len() < 16` or `dst.len() < 3*stride + 4`.
//! * [`Rv34DspContext`] is plain data with no constructor, exactly like
//!   the C struct: [`ff_rv34dsp_init`] installs only the four transform
//!   slots. The `put_pixels_tab` / `avg_pixels_tab` / chroma / weight /
//!   loop-filter slots are owned by `ff_rv30dsp_init` / `ff_rv40dsp_init`
//!   (`libavcodec/rv30dsp.c` / `libavcodec/rv40dsp.c`) and must be filled
//!   by those ports before use.
//!
//! # Traps
//!
//! * [`rv34_idct_add_c`] zeroes all 16 coefficients (`memset(block, 0,
//!   16*sizeof(int16_t))`) after the row transform; the other kernels do
//!   not zero the block.
//! * The `+0x200` rounding of [`rv34_idct_add_c`] is added to `z0`/`z1`
//!   *before* the second-pass butterflies, so it propagates through the
//!   `z0+z3` / `z1+z2` sums; it is not a single rounding of the final
//!   result.
//! * [`rv34_inv_transform_noround_c`] stores with a plain C `int16_t`
//!   assignment, i.e. **truncation** (mod 2^16), not saturation.
//! * [`rv34_inv_transform_dc_noround_c`] computes
//!   `(int16_t)((13*13*3*block[0]) >> 11)`: the shift is on `int`, the
//!   truncation to `int16_t` happens *after* the shift, and the result is
//!   then splatted to all 16 coefficients.
//! * [`rv34_idct_dc_add_c`] rounds the DC with `(13*13*dc + 0x200) >> 10`
//!   in `int` (wrapping multiply for large `dc`), then adds it to every
//!   pixel of the 4x4 block and clips.
//! * `>> 10` (idct_add) vs `>> 11` (inv_transform_noround): the latter
//!   uses the 39/21/51 coefficient set (3x the 13/7/17 set) and one extra
//!   shift bit, i.e. a 1.5x scale with no rounding.
//! * The row transform writes `temp[4*i + k]` (column `i`, butterfly
//!   output `k`); the column pass reads `temp[4*row + i]`. Getting the
//!   transposed indexing wrong is the classic bug.
//! * `av_clip_uint8` is the upstream `av_clip_uint8_c`
//!   (`if a & ~0xFF != 0 { (!a >> 31) as u8 } else { a as u8 }`), used
//!   verbatim from `rustmpeg_util::char`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use rustmpeg_codec_core::h264chroma::H264ChromaMcFunc;
use rustmpeg_codec_core::qpeldsp::QpelMcFunc;
use rustmpeg_util::char::av_clip_uint8;

/// `13 * 13 * 3`, the DC scaling of `rv34_inv_transform_dc_noround_c`.
const DC_NOROUND_MUL: i32 = 13 * 13 * 3; // 507
/// `13 * 13`, the DC scaling of `rv34_idct_dc_add_c`.
const DC_ADD_MUL: i32 = 13 * 13; // 169

/// `rv40_weight_func`: `void (*)(uint8_t *dst, uint8_t *src1, uint8_t *src2,
/// int w1, int w2, ptrdiff_t stride)`.
pub type Rv40WeightFunc = fn(&mut [u8], &[u8], &[u8], i32, i32, isize);

/// `rv34_inv_transform_func`: `void (*)(int16_t *block)`.
pub type Rv34InvTransformFunc = fn(&mut [i16]);

/// `rv34_idct_add_func`: `void (*)(uint8_t *dst, ptrdiff_t stride,
/// int16_t *block)`.
pub type Rv34IdctAddFunc = fn(&mut [u8], isize, &mut [i16]);

/// `rv34_idct_dc_add_func`: `void (*)(uint8_t *dst, ptrdiff_t stride,
/// int dc)`.
pub type Rv34IdctDcAddFunc = fn(&mut [u8], isize, i32);

/// `rv40_weak_loop_filter_func`: `void (*)(uint8_t *src, ptrdiff_t stride,
/// int filter_p1, int filter_q1, int alpha, int beta, int lims, int lim_q1,
/// int lim_p1)`.
pub type Rv40WeakLoopFilterFunc =
    fn(&mut [u8], isize, i32, i32, i32, i32, i32, i32, i32);

/// `rv40_strong_loop_filter_func`: `void (*)(uint8_t *src, ptrdiff_t stride,
/// int alpha, int lims, int dmode, int chroma)`.
pub type Rv40StrongLoopFilterFunc = fn(&mut [u8], isize, i32, i32, i32, i32);

/// `rv40_loop_filter_strength_func`: `int (*)(uint8_t *src, ptrdiff_t stride,
/// int beta, int beta2, int edge, int *p1, int *q1)`.
pub type Rv40LoopFilterStrengthFunc =
    fn(&mut [u8], isize, i32, i32, i32, &mut i32, &mut i32) -> i32;

/// `RV34DSPContext` (`rv34dsp.h`).
///
/// Plain data with no constructor, exactly like the C struct:
/// [`ff_rv34dsp_init`] installs the four `rv34dsp.c` transform slots; the
/// motion-compensation / chroma / weight / loop-filter slots are set by
/// `ff_rv30dsp_init` / `ff_rv40dsp_init` (`libavcodec/rv30dsp.c` /
/// `libavcodec/rv40dsp.c`).
#[derive(Clone, Copy)]
pub struct Rv34DspContext {
    /// `put_pixels_tab[2][16]`; `[0]` = 16-wide, `[1]` = 8-wide.
    pub put_pixels_tab: [[QpelMcFunc; 16]; 2],
    /// `avg_pixels_tab[2][16]`.
    pub avg_pixels_tab: [[QpelMcFunc; 16]; 2],
    /// `put_chroma_pixels_tab[2]`.
    pub put_chroma_pixels_tab: [H264ChromaMcFunc; 2],
    /// `avg_chroma_pixels_tab[2]`.
    pub avg_chroma_pixels_tab: [H264ChromaMcFunc; 2],
    /// `rv40_weight_pixels_tab[2][2]`; first index = transform size
    /// (16/8), second = whether the weight is prescaled by 1/512 to skip
    /// the intermediate shifting.
    pub rv40_weight_pixels_tab: [[Rv40WeightFunc; 2]; 2],
    /// `rv34_inv_transform`.
    pub rv34_inv_transform: Rv34InvTransformFunc,
    /// `rv34_inv_transform_dc`.
    pub rv34_inv_transform_dc: Rv34InvTransformFunc,
    /// `rv34_idct_add`.
    pub rv34_idct_add: Rv34IdctAddFunc,
    /// `rv34_idct_dc_add`.
    pub rv34_idct_dc_add: Rv34IdctDcAddFunc,
    /// `rv40_weak_loop_filter[2]`; `[0]` = horizontal, `[1]` = vertical.
    pub rv40_weak_loop_filter: [Rv40WeakLoopFilterFunc; 2],
    /// `rv40_strong_loop_filter[2]`; `[0]` = horizontal, `[1]` = vertical.
    pub rv40_strong_loop_filter: [Rv40StrongLoopFilterFunc; 2],
    /// `rv40_loop_filter_strength[2]`; `[0]` = horizontal, `[1]` = vertical.
    pub rv40_loop_filter_strength: [Rv40LoopFilterStrengthFunc; 2],
}

/// `ff_rv34dsp_init` (C paths only).
pub fn ff_rv34dsp_init(c: &mut Rv34DspContext) {
    c.rv34_inv_transform = rv34_inv_transform_noround_c;
    c.rv34_inv_transform_dc = rv34_inv_transform_dc_noround_c;
    c.rv34_idct_add = rv34_idct_add_c;
    c.rv34_idct_dc_add = rv34_idct_dc_add_c;
}

/// Assert a non-negative stride and widen it. Private so the public kernels
/// do not trip `clippy::missing_panics_doc`.
#[inline]
fn nonneg_stride(stride: isize) -> usize {
    assert!(
        stride >= 0,
        "negative stride {stride} cannot be addressed by a Rust slice"
    );
    stride as usize
}

/// `rv34_row_transform` (static `av_always_inline` in C).
///
/// For each column `i` the four rows are combined with the 13/7/17
/// coefficients; `temp[4*i + k]` receives the `k`-th butterfly output.
/// All intermediates are `int` (no overflow for `int16_t` inputs: the
/// largest `|temp|` is ~1.64e6).
#[inline]
fn rv34_row_transform(temp: &mut [i32; 16], block: &[i16]) {
    for i in 0..4 {
        let z0 = 13 * (i32::from(block[i]) + i32::from(block[i + 8]));
        let z1 = 13 * (i32::from(block[i]) - i32::from(block[i + 8]));
        let z2 = 7 * i32::from(block[i + 4]) - 17 * i32::from(block[i + 12]);
        let z3 = 17 * i32::from(block[i + 4]) + 7 * i32::from(block[i + 12]);

        temp[4 * i] = z0 + z3;
        temp[4 * i + 1] = z1 + z2;
        temp[4 * i + 2] = z1 - z2;
        temp[4 * i + 3] = z0 - z3;
    }
}

/// `rv34_idct_add_c`: 4x4 inverse transform added to the destination, with
/// rounding, then all 16 coefficients are zeroed.
///
/// Slice contract: `block.len() >= 16`, `dst.len() >= 3*stride + 4`.
pub fn rv34_idct_add_c(dst: &mut [u8], stride: isize, block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    let mut temp = [0i32; 16];
    rv34_row_transform(&mut temp, block);
    // C: memset(block, 0, 16*sizeof(int16_t)).
    block[..16].fill(0);
    let stride = nonneg_stride(stride);
    debug_assert!(dst.len() >= 3 * stride + 4);
    for i in 0..4 {
        // C: temp[4*0+i] / temp[4*2+i] / temp[4*1+i] / temp[4*3+i] - the
        // transposed (column-pass) reads of the row-transform output.
        let z0 = 13 * (temp[i] + temp[8 + i]) + 0x200;
        let z1 = 13 * (temp[i] - temp[8 + i]) + 0x200;
        let z2 = 7 * temp[4 + i] - 17 * temp[12 + i];
        let z3 = 17 * temp[4 + i] + 7 * temp[12 + i];

        let row = i * stride;
        dst[row] = av_clip_uint8(i32::from(dst[row]) + ((z0 + z3) >> 10));
        dst[row + 1] = av_clip_uint8(i32::from(dst[row + 1]) + ((z1 + z2) >> 10));
        dst[row + 2] = av_clip_uint8(i32::from(dst[row + 2]) + ((z1 - z2) >> 10));
        dst[row + 3] = av_clip_uint8(i32::from(dst[row + 3]) + ((z0 - z3) >> 10));
    }
}

/// `rv34_inv_transform_noround_c`: full 4x4 inverse transform, no rounding.
///
/// The second pass uses the 39/21/51 coefficients (3x the 13/7/17 set) and
/// a `>> 11`, and stores with `int16_t` **truncation**. The block is not
/// zeroed.
///
/// Slice contract: `block.len() >= 16`.
pub fn rv34_inv_transform_noround_c(block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    let mut temp = [0i32; 16];
    rv34_row_transform(&mut temp, block);
    for i in 0..4 {
        // C: temp[4*0+i] / temp[4*2+i] / temp[4*1+i] / temp[4*3+i].
        let z0 = 39 * (temp[i] + temp[8 + i]);
        let z1 = 39 * (temp[i] - temp[8 + i]);
        let z2 = 21 * temp[4 + i] - 51 * temp[12 + i];
        let z3 = 51 * temp[4 + i] + 21 * temp[12 + i];

        block[i * 4] = ((z0 + z3) >> 11) as i16;
        block[i * 4 + 1] = ((z1 + z2) >> 11) as i16;
        block[i * 4 + 2] = ((z1 - z2) >> 11) as i16;
        block[i * 4 + 3] = ((z0 - z3) >> 11) as i16;
    }
}

/// `rv34_idct_dc_add_c`: add a rounded DC term to a 4x4 block.
///
/// Slice contract: `dst.len() >= 3*stride + 4`.
pub fn rv34_idct_dc_add_c(dst: &mut [u8], stride: isize, dc: i32) {
    // C: `dc = (13*13*dc + 0x200) >> 10;` in `int`. Wrapping multiply
    // matches the two's-complement `imul` of the C/x86 build (-fwrapv).
    let dc = DC_ADD_MUL.wrapping_mul(dc).wrapping_add(0x200) >> 10;
    let stride = nonneg_stride(stride);
    debug_assert!(dst.len() >= 3 * stride + 4);
    for i in 0..4 {
        for j in 0..4 {
            let v = i32::from(dst[i * stride + j]) + dc;
            dst[i * stride + j] = av_clip_uint8(v);
        }
    }
}

/// `rv34_inv_transform_dc_noround_c`: DC-only inverse transform, no
/// rounding.
///
/// Slice contract: `block.len() >= 16`.
pub fn rv34_inv_transform_dc_noround_c(block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    // C: `int16_t dc = (13 * 13 * 3 * block[0]) >> 11;` - shift on int,
    // then truncation to int16_t, then splat.
    let dc = (DC_NOROUND_MUL.wrapping_mul(i32::from(block[0])) >> 11) as i16;
    block[..16].fill(dc);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kat_inv_transform_dc_noround() {
        // dc = (507 * block[0]) >> 11, truncated to i16 and splatted.
        let mut b = [0i16; 16];
        rv34_inv_transform_dc_noround_c(&mut b);
        assert_eq!(b, [0i16; 16]);

        let mut b = [7i16; 16];
        b[0] = 5;
        rv34_inv_transform_dc_noround_c(&mut b);
        assert_eq!(b, [1i16; 16]); // 2535 >> 11 = 1

        let mut b = [0i16; 16];
        b[0] = 10;
        rv34_inv_transform_dc_noround_c(&mut b);
        assert_eq!(b, [2i16; 16]); // 5070 >> 11 = 2

        let mut b = [0i16; 16];
        b[0] = -5;
        rv34_inv_transform_dc_noround_c(&mut b);
        assert_eq!(b, [-2i16; 16]); // -2535 >> 11 = -2 (floor)

        let mut b = [0i16; 16];
        b[0] = i16::MAX;
        rv34_inv_transform_dc_noround_c(&mut b);
        assert_eq!(b, [8111i16; 16]); // 16612869 >> 11 = 8111

        let mut b = [0i16; 16];
        b[0] = i16::MIN;
        rv34_inv_transform_dc_noround_c(&mut b);
        assert_eq!(b, [-8112i16; 16]); // -16612869 >> 11 = -8112
    }

    #[test]
    fn kat_idct_dc_add() {
        // stride 4: the 4x4 block fills the 16-byte buffer contiguously.
        let mut d = [100u8; 16];
        rv34_idct_dc_add_c(&mut d, 4, 0);
        assert_eq!(d, [100u8; 16]); // (0 + 0x200) >> 10 = 0

        let mut d = [100u8; 16];
        rv34_idct_dc_add_c(&mut d, 4, 10);
        assert_eq!(d, [102u8; 16]); // (1690 + 512) >> 10 = 2

        let mut d = [100u8; 16];
        rv34_idct_dc_add_c(&mut d, 4, -10);
        assert_eq!(d, [98u8; 16]); // (-1690 + 512) >> 10 = -2

        let mut d = [0u8; 16];
        rv34_idct_dc_add_c(&mut d, 4, 100_000);
        assert_eq!(d, [255u8; 16]); // clips high

        let mut d = [255u8; 16];
        rv34_idct_dc_add_c(&mut d, 4, -100_000);
        assert_eq!(d, [0u8; 16]); // clips low

        // i32::MIN: 169 * i32::MIN wraps to i32::MIN (-fwrapv), +0x200,
        // >> 10 = -2097152, clips to 0.
        let mut d = [200u8; 16];
        rv34_idct_dc_add_c(&mut d, 4, i32::MIN);
        assert_eq!(d, [0u8; 16]);
    }

    #[test]
    fn kat_idct_add() {
        // Zero block: no pixel change, block zeroed.
        let mut d = [42u8; 16];
        let mut b = [0i16; 16];
        rv34_idct_add_c(&mut d, 4, &mut b);
        assert_eq!(d, [42u8; 16]);
        assert_eq!(b, [0i16; 16]);

        // block[0] = 100: every pixel += 17 (13*1300 + 0x200 = 17412,
        // 17412 >> 10 = 17), block zeroed.
        let mut d = [0u8; 16];
        let mut b = [0i16; 16];
        b[0] = 100;
        rv34_idct_add_c(&mut d, 4, &mut b);
        assert_eq!(d, [17u8; 16]);
        assert_eq!(b, [0i16; 16]);

        // Negative result clips to 0.
        let mut d = [0u8; 16];
        let mut b = [0i16; 16];
        b[0] = -100;
        rv34_idct_add_c(&mut d, 4, &mut b);
        assert_eq!(d, [0u8; 16]);
    }

    #[test]
    fn kat_inv_transform_noround() {
        // block[0] = 100: every coefficient = 24 (39*1300 = 50700,
        // 50700 >> 11 = 24).
        let mut b = [0i16; 16];
        b[0] = 100;
        rv34_inv_transform_noround_c(&mut b);
        assert_eq!(b, [24i16; 16]);

        // Zero block stays zero.
        let mut b = [0i16; 16];
        rv34_inv_transform_noround_c(&mut b);
        assert_eq!(b, [0i16; 16]);
    }

    #[test]
    fn kat_inv_transform_noround_truncates() {
        // Independent i64 reference: same butterflies with 64-bit
        // intermediates and a C `int16_t` assignment (truncation, NOT
        // saturation). Also reports whether any pre-truncation value left
        // the i16 range, so the all-MAX / all-MIN fills provably exercise
        // the truncating store.
        fn reference(block: &[i16; 16]) -> ([i16; 16], bool) {
            let mut temp = [0i64; 16];
            for i in 0..4 {
                let z0 = 13 * (i64::from(block[i]) + i64::from(block[i + 8]));
                let z1 = 13 * (i64::from(block[i]) - i64::from(block[i + 8]));
                let z2 = 7 * i64::from(block[i + 4]) - 17 * i64::from(block[i + 12]);
                let z3 = 17 * i64::from(block[i + 4]) + 7 * i64::from(block[i + 12]);
                temp[4 * i] = z0 + z3;
                temp[4 * i + 1] = z1 + z2;
                temp[4 * i + 2] = z1 - z2;
                temp[4 * i + 3] = z0 - z3;
            }
            let mut out = [0i16; 16];
            let mut overflowed = false;
            for i in 0..4 {
                let z0 = 39 * (temp[i] + temp[8 + i]);
                let z1 = 39 * (temp[i] - temp[8 + i]);
                let z2 = 21 * temp[4 + i] - 51 * temp[12 + i];
                let z3 = 51 * temp[4 + i] + 21 * temp[12 + i];
                let v = [
                    (z0 + z3) >> 11,
                    (z1 + z2) >> 11,
                    (z1 - z2) >> 11,
                    (z0 - z3) >> 11,
                ];
                for (k, &x) in v.iter().enumerate() {
                    overflowed |= x > i64::from(i16::MAX) || x < i64::from(i16::MIN);
                    out[i * 4 + k] = x as i16;
                }
            }
            (out, overflowed)
        }

        for &fill in &[i16::MAX, i16::MIN, 30000, -30000, 12345, -12345] {
            let mut b = [fill; 16];
            let (want, overflowed) = reference(&b);
            rv34_inv_transform_noround_c(&mut b);
            assert_eq!(b, want, "fill={fill}");
            // The extreme fills must actually leave the i16 range before
            // the truncating store (a saturating store would differ).
            if fill == i16::MAX || fill == i16::MIN {
                assert!(overflowed, "fill={fill} did not overflow i16");
            }
        }
    }

    #[test]
    fn context_installs_c_paths() {
        let mut c = Rv34DspContext {
            put_pixels_tab: [[dummy_qpel; 16]; 2],
            avg_pixels_tab: [[dummy_qpel; 16]; 2],
            put_chroma_pixels_tab: [dummy_chroma; 2],
            avg_chroma_pixels_tab: [dummy_chroma; 2],
            rv40_weight_pixels_tab: [[dummy_weight; 2]; 2],
            rv34_inv_transform: dummy_inv_transform,
            rv34_inv_transform_dc: dummy_inv_transform,
            rv34_idct_add: dummy_idct_add,
            rv34_idct_dc_add: dummy_idct_dc_add,
            rv40_weak_loop_filter: [dummy_weak; 2],
            rv40_strong_loop_filter: [dummy_strong; 2],
            rv40_loop_filter_strength: [dummy_strength; 2],
        };
        ff_rv34dsp_init(&mut c);
        let inv_transform: Rv34InvTransformFunc = rv34_inv_transform_noround_c;
        let inv_transform_dc: Rv34InvTransformFunc = rv34_inv_transform_dc_noround_c;
        let idct_add: Rv34IdctAddFunc = rv34_idct_add_c;
        let idct_dc_add: Rv34IdctDcAddFunc = rv34_idct_dc_add_c;
        assert!(std::ptr::fn_addr_eq(c.rv34_inv_transform, inv_transform));
        assert!(std::ptr::fn_addr_eq(c.rv34_inv_transform_dc, inv_transform_dc));
        assert!(std::ptr::fn_addr_eq(c.rv34_idct_add, idct_add));
        assert!(std::ptr::fn_addr_eq(c.rv34_idct_dc_add, idct_dc_add));
    }

    fn dummy_qpel(_: &mut [u8], _: &[u8], _: isize) {}
    fn dummy_chroma(_: &mut [u8], _: &[u8], _: isize, _: i32, _: i32, _: i32) {}
    fn dummy_weight(_: &mut [u8], _: &[u8], _: &[u8], _: i32, _: i32, _: isize) {}
    fn dummy_inv_transform(_: &mut [i16]) {}
    fn dummy_idct_add(_: &mut [u8], _: isize, _: &mut [i16]) {}
    fn dummy_idct_dc_add(_: &mut [u8], _: isize, _: i32) {}
    fn dummy_weak(
        _: &mut [u8],
        _: isize,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) {
    }
    fn dummy_strong(_: &mut [u8], _: isize, _: i32, _: i32, _: i32, _: i32) {}
    fn dummy_strength(
        _: &mut [u8],
        _: isize,
        _: i32,
        _: i32,
        _: i32,
        _: &mut i32,
        _: &mut i32,
    ) -> i32 {
        0
    }
}
