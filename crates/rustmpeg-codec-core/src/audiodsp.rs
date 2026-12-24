//! `libavcodec/audiodsp.c` + `libavcodec/audiodsp.h` - literal port of the
//! FFmpeg release/9.1 audio DSP context and its pure-C fallbacks.
//!
//! # Coverage
//!
//! * [`AudioDSPContext`] with the three C callbacks
//!   (`scalarproduct_int16`, `vector_clip_int32`, `vector_clipf`).
//! * [`ff_audiodsp_init`] initialising them to the C reference functions.
//! * [`scalarproduct_int16_c`], [`vector_clip_int32_c`] and
//!   [`vector_clipf_c`].
//!
//! # Mapping onto the local model
//!
//! The C `AudioDSPContext` stores function pointers; the Rust struct stores
//! the same three `fn` pointers. C passes raw pointers for the arrays; the
//! Rust functions take mutable/shared slices, with the same element access
//! order as C.
//!
//! `av_clipf` is not present in `rustmpeg-util`; its C definition
//! (`FFMIN(FFMAX(a, amin), amax)` from `libavutil/common.h`) is implemented
//! as [`av_clipf_c`] with the exact same NaN/infinity behaviour.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_audiodsp_init_{arm,ppc,riscv,x86}`
//!   overrides are not ported (x86 asm kernels belong to `rustmpeg-simd` /
//!   the SIMD layer). `ff_audiodsp_init` installs the C reference functions,
//!   which are bit-exact with the asm kernels for all valid inputs.
//! * C's `av_assert0(amin <= amax)` in `av_clipf` is only enabled at
//!   `ASSERT_LEVEL >= 2`; it is not reproduced, so inverted bounds follow
//!   the C branch order (see traps).
//! * `av_clip` comes from `rustmpeg_util::char::av_clip` (the exact
//!   `av_clip_c` implementation).
//!
//! # Traps
//!
//! * `scalarproduct_int16_c` accumulates in an `unsigned int` (`u32`) and
//!   returns it as `int32_t`: overflow wraps modulo 2^32 and the final value is
//!   reinterpreted as a signed `i32` (e.g. `8 * 32767 * 32767` returns
//!   `-524280`, `4 * (-32768) * (-32768)` returns `0`). The argument `len`
//!   (`order`) must be non-negative; C's `while (order--)` is undefined for
//!   negative lengths.
//! * `vector_clipf_c` processes a full group of 8 floats even when `len` is
//!   not a multiple of 8 (the header requires a multiple of 16): C reads and
//!   writes up to `((len + 7) & ~7)` elements. A NaN value maps to `min`
//!   because `FFMAX(NaN, amin)` selects `amin`; a NaN `min` maps every
//!   element to NaN, while a NaN `max` leaves the already-clamped value
//!   unchanged (`FFMIN(x, NaN) == x`).
//! * `vector_clip_int32_c` is a `do { ... } while (len > 0)` loop over an
//!   *unsigned* `len`, decrementing by 8. `len == 0` therefore wraps to
//!   `0xFFFFFFF8` and does not stop after one block, and a non-multiple of 8
//!   never reaches zero; the documented constraint is a positive multiple of
//!   32. The port keeps the exact do-while structure, so invalid lengths
//!   panic on slice bounds instead of corrupting memory.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_util::char::av_clip;

/// `AudioDSPContext` (`audiodsp.h`).
#[derive(Clone, Copy)]
pub struct AudioDSPContext {
    /// `scalarproduct_int16(const int16_t *v1, const int16_t *v2, int len)`.
    pub scalarproduct_int16: fn(&[i16], &[i16], i32) -> i32,
    /// `vector_clip_int32(int32_t *dst, const int32_t *src, int32_t min,
    /// int32_t max, unsigned int len)`.
    pub vector_clip_int32: fn(&mut [i32], &[i32], i32, i32, u32),
    /// `vector_clipf(float *dst, const float *src, int len, float min,
    /// float max)`.
    pub vector_clipf: fn(&mut [f32], &[f32], i32, f32, f32),
}

impl Default for AudioDSPContext {
    fn default() -> Self {
        Self {
            scalarproduct_int16: scalarproduct_int16_c,
            vector_clip_int32: vector_clip_int32_c,
            vector_clipf: vector_clipf_c,
        }
    }
}

/// `av_clipf_c()` (`libavutil/common.h`): `FFMIN(FFMAX(a, amin), amax)`.
#[must_use]
pub fn av_clipf_c(a: f32, amin: f32, amax: f32) -> f32 {
    let max = if a > amin { a } else { amin };
    if max > amax { amax } else { max }
}

/// `static void vector_clipf_c(float *dst, const float *src, int len,
/// float min, float max)`.
pub fn vector_clipf_c(dst: &mut [f32], src: &[f32], len: i32, min: f32, max: f32) {
    let mut i: i32 = 0;
    while i < len {
        let mut tmp = [0.0f32; 8];
        for (j, t) in tmp.iter_mut().enumerate() {
            *t = av_clipf_c(src[(i + j as i32) as usize], min, max);
        }
        for (j, &t) in tmp.iter().enumerate() {
            dst[(i + j as i32) as usize] = t;
        }
        i += 8;
    }
}

/// `static int32_t scalarproduct_int16_c(const int16_t *v1,
/// const int16_t *v2, int order)`.
pub fn scalarproduct_int16_c(v1: &[i16], v2: &[i16], order: i32) -> i32 {
    let mut res: u32 = 0;
    let mut idx = 0usize;
    let mut remaining = order;
    while remaining != 0 {
        remaining -= 1;
        res = res.wrapping_add((i32::from(v1[idx]) * i32::from(v2[idx])) as u32);
        idx += 1;
    }
    res as i32
}

/// `static void vector_clip_int32_c(int32_t *dst, const int32_t *src,
/// int32_t min, int32_t max, unsigned int len)`.
pub fn vector_clip_int32_c(
    dst: &mut [i32],
    src: &[i32],
    min: i32,
    max: i32,
    len: u32,
) {
    let mut dst_pos = 0usize;
    let mut src_pos = 0usize;
    let mut remaining = len;
    loop {
        for _ in 0..8 {
            dst[dst_pos] = av_clip(src[src_pos], min, max);
            dst_pos += 1;
            src_pos += 1;
        }
        remaining = remaining.wrapping_sub(8);
        if remaining == 0 {
            break;
        }
    }
}

/// `av_cold void ff_audiodsp_init(AudioDSPContext *c)`.
pub fn ff_audiodsp_init(c: &mut AudioDSPContext) {
    c.scalarproduct_int16 = scalarproduct_int16_c;
    c.vector_clip_int32 = vector_clip_int32_c;
    c.vector_clipf = vector_clipf_c;
}
