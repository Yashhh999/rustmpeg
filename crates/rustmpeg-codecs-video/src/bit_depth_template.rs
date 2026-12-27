//! Literal port of `libavcodec/bit_depth_template.c` (FFmpeg release/9.1,
//! SHA256 `EE4C785EA16E93F7E66CA26DD738A52FCC5CD282A153BABA2848CC851B215D98`).
//!
//! # What this file is
//!
//! Upstream this is **not a .c file with functions** — it is a pure
//! preprocessor template.  It `#include`s `mathops.h`, `rnd_avg.h` and
//! `libavutil/intreadwrite.h`, then `#define`s the bit-depth-dependent
//! vocabulary (`pixel`, `pixel2`, `pixel4`, `dctcoef`, `idctin`,
//! `PIXELSIZE`, `rnd_avg_pixel4`, `no_rnd_avg_pixel4`, `AV_RN2P`…
//! `AV_WN4PA`, `CLIP`, `av_clip_pixel`, `PIXEL_SPLAT_X4`) plus the
//! `FUNC`/`FUNCC`/`FUNCC2`/`FUNC4`/`FUNC5`/`FUNC6` identifier-pasting
//! macros.  Codecs `#include` it — directly or through `pel_template.c`,
//! `hpel_template.c`, `h264chroma_template.c`, `h264pred_template.c`,
//! `h264dsp_template.c`, `h264idct_template.c`, `h264qpel_template.c`,
//! `h264addpx_template.c`, `simple_idct_template.c`, `videodsp_template.c`,
//! `vp9dsp_template.c`, `jfdctint_template.c` or `aom_film_grain_template.c`
//! — once per bit depth in the same translation unit.
//!
//! Rust has no preprocessor, so the two `#if BIT_DEPTH > 8` branches are
//! instantiated as two submodules: [`b8`] (`BIT_DEPTH == 8`, the `#else`
//! branch) and [`b16`] (`BIT_DEPTH > 8`, `pixel = u16`).  The C
//! `AVCODEC_BIT_DEPTH_TEMPLATE_C` include-guard / `#undef` block (which
//! makes the file re-includable with a different `BIT_DEPTH`) has no Rust
//! counterpart: each submodule is an independent instantiation, so there is
//! no macro state to clean up.  The `FUNC`-family token pasting is ported as
//! string builders (Rust cannot synthesise identifiers at runtime), see
//! [`func`].
//!
//! # Instantiation map (release/9.1)
//!
//! | includer | `BIT_DEPTH` values |
//! |---|---|
//! | `hpeldsp.c` (`hpel_template.c` + `pel_template.c`), `qpeldsp.c`, `tpeldsp.c`, `jfdctint.c`, `snow.c` | 8 |
//! | `videodsp.c`, `h264chroma.c`, `aom_film_grain.c` | 8, 16 |
//! | `h264dsp.c` | 8, 9, 10, 12, 14, 16 |
//! | `h264idct.c`, `h264pred.c`, `h264qpel.c` | 8, 9, 10, 12, 14 |
//! | `simple_idct.c` (`simple_idct_template.c`) | 8, 10, 12 (`IN_IDCT_DEPTH 16`), 10 (`IN_IDCT_DEPTH 32`) |
//! | `proresdsp.c` | 10, 12 (`IN_IDCT_DEPTH 16`), 16 (`IN_IDCT_DEPTH 32`) |
//! | `vp9dsp_8bpp.c` / `vp9dsp_10bpp.c` / `vp9dsp_12bpp.c` | 8 / 10 / 12 |
//!
//! `BIT_DEPTH` defaults to 8 when the includer does not define it (the
//! `#ifndef BIT_DEPTH` block).  `IN_IDCT_DEPTH` is only consulted by the
//! `BIT_DEPTH > 8` branch.
//!
//! # C → Rust mapping
//!
//! | C | Rust |
//! |---|---|
//! | `#define BIT_DEPTH 8` (default) | [`DEFAULT_BIT_DEPTH`] |
//! | `pixel`, `pixel2`, `pixel4`, `dctcoef`, `idctin`, `PIXELSIZE` | [`b8::Pixel`]…[`b8::PIXELSIZE`] / [`b16::Pixel`]…[`b16::PIXELSIZE`] |
//! | `rnd_avg32`, `no_rnd_avg32`, `rnd_avg64`, `no_rnd_avg64` (`rnd_avg.h`) | [`rnd_avg32`], [`no_rnd_avg32`], [`rnd_avg64`], [`no_rnd_avg64`] |
//! | `BYTE_VEC32`, `BYTE_VEC64` (`rnd_avg.h`) | [`byte_vec32`], [`byte_vec64`] |
//! | `av_clip_uintp2` (`libavutil/common.h`) | [`av_clip_uintp2`] |
//! | `av_clip_uint8` (`libavutil/common.h`) | [`rustmpeg_util::char::av_clip_uint8`] (called by [`b8::av_clip_pixel`]) |
//! | `AV_RN16`/`AV_RN32`/`AV_RN64`, `AV_WN16`/`AV_WN32`/`AV_WN64` (`intreadwrite.h`) | [`rustmpeg_util::intreadwrite::av_rn16`]… (wrapped by the `av_rn*p` / `av_wn*p` items below) |
//! | `AV_RN32A`, `AV_RN64A`, `AV_WN32A`, `AV_WN64A` | [`av_rn32a`], [`av_rn64a`], [`av_wn32a`], [`av_wn64a`] |
//! | `AV_RN2P`…`AV_WN4PA` | [`b8::av_rn2p`]… / [`b16::av_rn2p`]… |
//! | `PIXEL_SPLAT_X4(x)` | [`b8::pixel_splat_x4`] / [`b16::pixel_splat_x4`] |
//! | `CLIP(a)`, `av_clip_pixel(a)` | [`b8::clip`] / [`b16::clip`], [`b8::av_clip_pixel`] / [`b16::av_clip_pixel`] |
//! | `FUNC3`, `FUNC2`, `FUNC`, `FUNCC`, `FUNCC2`, `FUNC4`, `FUNC5`, `FUNC6` | [`func3`], [`func2`], [`func`], [`funcc`], [`funcc2`], [`func4`], [`func5`], [`func6`] |
//!
//! # Traps
//!
//! * **`FUNC` pastes with an underscore**: `FUNC(put_pixels)` expands to
//!   `put_pixels_8` (not `put_pixels8`), `FUNCC(put_pixels)` to
//!   `put_pixels_8_c`, and `FUNCC2` uses `PIXELSIZE`, *not* `BIT_DEPTH`
//!   (`FUNCC2(put_pixels2)` is `put_pixels2_16_c` at `BIT_DEPTH 10`).
//!   `FUNCC` and `FUNCC2` therefore collide at `BIT_DEPTH 8` (both
//!   `name_8_c`); upstream includers never define both for the same base
//!   name in one TU.
//! * [`b8::pixel_splat_x4`] / [`b16::pixel_splat_x4`] are **wrapping
//!   multiplies, not shifts**: they only broadcast when `x <= 0xFF`
//!   (8-bit) / `x <= 0xFFFF` (>8).  `splat8(0x100) == 0x01010100`,
//!   `splat8(0xFFFFFFFF) == 0xFEFEFEFF`.
//! * [`rnd_avg32`]/[`rnd_avg64`] are **bytewise**: the `~BYTE_VEC32(1)`
//!   mask (`0xFEFEFEFE` / `0xFEFEFEFEFEFEFEFE`) clears each byte's LSB so
//!   the `>> 1` never carries across bytes; the outer `-` / `+` wraps per
//!   byte.  Equivalent to per-byte `(a + b + 1) >> 1` / `(a + b) >> 1`.
//! * [`av_clip_uintp2`]'s sign trick: `(~a) >> 31 & mask` yields `mask` for
//!   out-of-range `a >= 0` and `0` for `a < 0`; the result is `a` clipped
//!   to `[0, 2^p - 1]`.
//! * `av_clip_pixel` return types differ between branches: `u8` in [`b8`]
//!   (`av_clip_uint8`) vs `u32` in [`b16`] (`av_clip_uintp2` returns
//!   `unsigned`).
//! * `idctin` depends on `IN_IDCT_DEPTH`: `i16` unless
//!   `IN_IDCT_DEPTH == 32` → `i32` (only the >8 branch checks it).
//! * `AV_RN*P` / `AV_WN*P` are **native-endian**; the `A` variants require
//!   natural alignment in C (not enforced in Rust — values are identical).
//! * The template `#include`s `mathops.h` but uses nothing from it
//!   (vestigial include).
//! * `BYTE_VEC32`'s `UL` suffix makes the C intermediate 64-bit on LP64
//!   hosts; the low 32 bits (and hence every `uint32_t` result) are
//!   identical to the 32-bit computation.  The Rust port computes in `u32`
//!   directly.
//!
//! # Documented limits
//!
//! * C does not bounds-check: the Rust `av_rn*p` / `av_wn*p` items take
//!   `&[u8]` / `&mut [u8]` slices and **panic** on short buffers (C would
//!   read/write out of bounds).
//! * [`av_clip_uintp2`]'s `p` must be `0..=31` (C: `1U << p` is undefined
//!   for `p >= 32`; Rust debug builds panic on the shift overflow, release
//!   builds mask the shift count).  Upstream only ever instantiates
//!   `p = BIT_DEPTH ∈ {9, 10, 12, 14, 16}`.
//! * The `A`-variant alignment precondition is not enforced: Rust slices
//!   carry no per-access alignment contract, and unaligned access is safe
//!   and produces identical values on every Rust-supported platform.
//! * [`b16::av_clip_pixel`] / [`b16::clip`] are const-generic over `BD`
//!   because C's `BIT_DEPTH` is a compile-time constant; `BD` must be
//!   `> 8` to match the branch (the underlying clip itself is defined for
//!   any `0..=31`).
//! * Endianness: native-endian reads/writes match C on the same platform;
//!   on a big-endian target the byte order would differ exactly as C would.

// Literal port of C preprocessor macro expansions and C identifier spelling,
// so the pedantic lints below are inherent here (same convention as
// g728_template.rs / mpeg4videodsp.rs).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::similar_names
)]

use rustmpeg_util::char::av_clip_uint8;
use rustmpeg_util::intreadwrite::{av_rn16, av_rn32, av_rn64, av_wn16, av_wn32, av_wn64};

/// `#ifndef BIT_DEPTH / #define BIT_DEPTH 8` — the default instantiation
/// when an includer does not define `BIT_DEPTH`.
pub const DEFAULT_BIT_DEPTH: u32 = 8;

// ---------------------------------------------------------------------------
// FUNC3 / FUNC2 / FUNC / FUNCC / FUNCC2 / FUNC4 / FUNC5 / FUNC6
// (identifier-pasting macros, ported as string builders: Rust cannot
// synthesise identifiers at runtime).
// ---------------------------------------------------------------------------

/// `FUNC3(a, b, c)` = `a ## _ ## b ## c`.
#[must_use]
#[inline]
pub fn func3(a: &str, b: &str, c: &str) -> String {
    format!("{a}_{b}{c}")
}

/// `FUNC2(a, b, c)` = `FUNC3(a, b, c)`.
#[must_use]
#[inline]
pub fn func2(a: &str, b: &str, c: &str) -> String {
    func3(a, b, c)
}

/// `FUNC(a)` = `FUNC2(a, BIT_DEPTH,)` → `a_BIT_DEPTH`.
#[must_use]
#[inline]
pub fn func(a: &str, bit_depth: u32) -> String {
    func2(a, &bit_depth.to_string(), "")
}

/// `FUNCC(a)` = `FUNC2(a, BIT_DEPTH, _c)` → `a_BIT_DEPTH_c`.
#[must_use]
#[inline]
pub fn funcc(a: &str, bit_depth: u32) -> String {
    func2(a, &bit_depth.to_string(), "_c")
}

/// `FUNCC2(a)` = `FUNC2(a, PIXELSIZE, _c)` → `a_PIXELSIZE_c` (uses
/// `PIXELSIZE`, not `BIT_DEPTH`).
#[must_use]
#[inline]
pub fn funcc2(a: &str, pixel_size: u32) -> String {
    func2(a, &pixel_size.to_string(), "_c")
}

/// `FUNC4(a, b, c)` = `a ## _int ## b ## _ ## c ## bit` → `a_intb_cbit`.
#[must_use]
#[inline]
pub fn func4(a: &str, b: u32, c: u32) -> String {
    format!("{a}_int{b}_{c}bit")
}

/// `FUNC5(a, b, c)` = `FUNC4(a, b, c)`.
#[must_use]
#[inline]
pub fn func5(a: &str, b: u32, c: u32) -> String {
    func4(a, b, c)
}

/// `FUNC6(a)` = `FUNC5(a, IN_IDCT_DEPTH, BIT_DEPTH)` →
/// `a_intIN_IDCT_DEPTH_BIT_DEPTHbit`.
#[must_use]
#[inline]
pub fn func6(a: &str, in_idct_depth: u32, bit_depth: u32) -> String {
    func5(a, in_idct_depth, bit_depth)
}

// ---------------------------------------------------------------------------
// rnd_avg.h (included by the template)
// ---------------------------------------------------------------------------

/// `BYTE_VEC32(c)` = `(c) * 0x01010101UL` (wrapping, as C unsigned
/// arithmetic).
#[must_use]
#[inline]
pub const fn byte_vec32(c: u32) -> u32 {
    c.wrapping_mul(0x0101_0101)
}

/// `BYTE_VEC64(c)` = `(c) * 0x0001000100010001UL` (wrapping).
#[must_use]
#[inline]
pub const fn byte_vec64(c: u64) -> u64 {
    c.wrapping_mul(0x0001_0001_0001_0001)
}

/// `static inline uint32_t rnd_avg32(uint32_t a, uint32_t b)` (`rnd_avg.h`):
/// bytewise `(a + b + 1) >> 1`.
#[must_use]
#[inline]
pub const fn rnd_avg32(a: u32, b: u32) -> u32 {
    (a | b).wrapping_sub(((a ^ b) & !byte_vec32(1)) >> 1)
}

/// `static inline uint32_t no_rnd_avg32(uint32_t a, uint32_t b)`
/// (`rnd_avg.h`): bytewise `(a + b) >> 1`.
#[must_use]
#[inline]
pub const fn no_rnd_avg32(a: u32, b: u32) -> u32 {
    (a & b).wrapping_add(((a ^ b) & !byte_vec32(1)) >> 1)
}

/// `static inline uint64_t rnd_avg64(uint64_t a, uint64_t b)` (`rnd_avg.h`):
/// bytewise `(a + b + 1) >> 1`.
#[must_use]
#[inline]
pub const fn rnd_avg64(a: u64, b: u64) -> u64 {
    (a | b).wrapping_sub(((a ^ b) & !byte_vec64(1)) >> 1)
}

/// `static inline uint64_t no_rnd_avg64(uint64_t a, uint64_t b)`
/// (`rnd_avg.h`): bytewise `(a + b) >> 1`.
#[must_use]
#[inline]
pub const fn no_rnd_avg64(a: u64, b: u64) -> u64 {
    (a & b).wrapping_add(((a ^ b) & !byte_vec64(1)) >> 1)
}

// ---------------------------------------------------------------------------
// libavutil/common.h clip helper used by the BIT_DEPTH > 8 branch
// ---------------------------------------------------------------------------

/// `static av_always_inline av_const unsigned av_clip_uintp2_c(int a, int p)`
/// (`libavutil/common.h`): clip `a` to `[0, 2^p - 1]`.
///
/// The C parameter is `int p`; Rust takes `u32` (bit depths are unsigned).
/// `p` must be `0..=31` — C's `1U << p` is undefined for `p >= 32`.
///
/// # Panics
///
/// Panics if `p >= 32` in debug builds (`1u32 << p` is a shift overflow).
/// Release builds mask the shift count (`1u32 << (p & 31)`, x86 `shl`
/// semantics), matching the C UB-to-defined fallback convention.
#[must_use]
#[inline]
pub const fn av_clip_uintp2(a: i32, p: u32) -> u32 {
    let mask = (1u32 << p) - 1;
    if (a as u32) & !mask != 0 {
        ((!a) >> 31) as u32 & mask
    } else {
        a as u32
    }
}

// ---------------------------------------------------------------------------
// libavutil/intreadwrite.h aligned variants (AV_RN32A / AV_RN64A /
// AV_WN32A / AV_WN64A).  C requires natural alignment; Rust slices do not
// enforce it — the values are identical either way.
// ---------------------------------------------------------------------------

/// `AV_RN32A(p)` — native-endian unaligned-safe read of a `u32`
/// (C's aligned variant; alignment not enforced, see module docs).
#[must_use]
#[inline]
pub const fn av_rn32a(p: &[u8]) -> u32 {
    av_rn32(p)
}

/// `AV_RN64A(p)` — native-endian read of a `u64`.
#[must_use]
#[inline]
pub const fn av_rn64a(p: &[u8]) -> u64 {
    av_rn64(p)
}

/// `AV_WN32A(p, v)` — native-endian write of a `u32`.
#[inline]
pub const fn av_wn32a(p: &mut [u8], v: u32) {
    av_wn32(p, v);
}

/// `AV_WN64A(p, v)` — native-endian write of a `u64`.
#[inline]
pub const fn av_wn64a(p: &mut [u8], v: u64) {
    av_wn64(p, v);
}

// ---------------------------------------------------------------------------
// #else branch: BIT_DEPTH == 8
// ---------------------------------------------------------------------------

pub mod b8 {
    //! The `#else` branch of `#if BIT_DEPTH > 8` — the `BIT_DEPTH == 8`
    //! instantiation (`pixel = u8`, `PIXELSIZE 8`).

    /// `PIXELSIZE` = 8.
    pub const PIXELSIZE: usize = 8;
    /// `pixel` = `uint8_t`.
    pub type Pixel = u8;
    /// `pixel2` = `uint16_t`.
    pub type Pixel2 = u16;
    /// `pixel4` = `uint32_t`.
    pub type Pixel4 = u32;
    /// `dctcoef` = `int16_t`.
    pub type DctCoef = i16;
    /// `idctin` = `int16_t` (unconditional in the 8-bit branch).
    pub type IdctIn = i16;

    /// `no_rnd_avg_pixel4` = `no_rnd_avg32`.
    #[must_use]
    #[inline]
    pub const fn no_rnd_avg_pixel4(a: u32, b: u32) -> u32 {
        super::no_rnd_avg32(a, b)
    }

    /// `rnd_avg_pixel4` = `rnd_avg32`.
    #[must_use]
    #[inline]
    pub const fn rnd_avg_pixel4(a: u32, b: u32) -> u32 {
        super::rnd_avg32(a, b)
    }

    /// `AV_RN2P` = `AV_RN16`.
    #[must_use]
    #[inline]
    pub const fn av_rn2p(p: &[u8]) -> u16 {
        super::av_rn16(p)
    }

    /// `AV_RN4P` = `AV_RN32`.
    #[must_use]
    #[inline]
    pub const fn av_rn4p(p: &[u8]) -> u32 {
        super::av_rn32(p)
    }

    /// `AV_RN4PA` = `AV_RN32A`.
    #[must_use]
    #[inline]
    pub const fn av_rn4pa(p: &[u8]) -> u32 {
        super::av_rn32a(p)
    }

    /// `AV_WN2P` = `AV_WN16`.
    #[inline]
    pub const fn av_wn2p(p: &mut [u8], v: u16) {
        super::av_wn16(p, v);
    }

    /// `AV_WN4P` = `AV_WN32`.
    #[inline]
    pub const fn av_wn4p(p: &mut [u8], v: u32) {
        super::av_wn32(p, v);
    }

    /// `AV_WN4PA` = `AV_WN32A`.
    #[inline]
    pub const fn av_wn4pa(p: &mut [u8], v: u32) {
        super::av_wn32a(p, v);
    }

    /// `PIXEL_SPLAT_X4(x)` = `((x) * 0x01010101U)` (wrapping multiply).
    #[must_use]
    #[inline]
    pub const fn pixel_splat_x4(x: u32) -> u32 {
        x.wrapping_mul(0x0101_0101)
    }

    /// `av_clip_pixel(a)` = `av_clip_uint8(a)` (returns `uint8_t`).
    #[must_use]
    #[inline]
    pub const fn av_clip_pixel(a: i32) -> u8 {
        super::av_clip_uint8(a)
    }

    /// `CLIP(a)` = `av_clip_uint8(a)` (returns `uint8_t`).
    #[must_use]
    #[inline]
    pub const fn clip(a: i32) -> u8 {
        super::av_clip_uint8(a)
    }
}

// ---------------------------------------------------------------------------
// #if BIT_DEPTH > 8 branch
// ---------------------------------------------------------------------------

pub mod b16 {
    //! The `#if BIT_DEPTH > 8` branch — the high-bit-depth instantiation
    //! (`pixel = u16`, `PIXELSIZE 16`).  The types are identical for every
    //! `BIT_DEPTH > 8`; only `av_clip_pixel` / `CLIP` depend on the depth
    //! value (const-generic `BD`, the literal translation of C's
    //! compile-time `BIT_DEPTH` macro).

    /// `PIXELSIZE` = 16.
    pub const PIXELSIZE: usize = 16;
    /// `pixel` = `uint16_t`.
    pub type Pixel = u16;
    /// `pixel2` = `uint32_t`.
    pub type Pixel2 = u32;
    /// `pixel4` = `uint64_t`.
    pub type Pixel4 = u64;
    /// `dctcoef` = `int32_t`.
    pub type DctCoef = i32;
    /// `idctin` = `int16_t` (default, and any `IN_IDCT_DEPTH != 32`).
    pub type IdctIn = i16;
    /// `idctin` = `int32_t` when `IN_IDCT_DEPTH == 32`.
    pub type IdctIn32 = i32;

    /// `no_rnd_avg_pixel4` = `no_rnd_avg64`.
    #[must_use]
    #[inline]
    pub const fn no_rnd_avg_pixel4(a: u64, b: u64) -> u64 {
        super::no_rnd_avg64(a, b)
    }

    /// `rnd_avg_pixel4` = `rnd_avg64`.
    #[must_use]
    #[inline]
    pub const fn rnd_avg_pixel4(a: u64, b: u64) -> u64 {
        super::rnd_avg64(a, b)
    }

    /// `AV_RN2P` = `AV_RN32`.
    #[must_use]
    #[inline]
    pub const fn av_rn2p(p: &[u8]) -> u32 {
        super::av_rn32(p)
    }

    /// `AV_RN4P` = `AV_RN64`.
    #[must_use]
    #[inline]
    pub const fn av_rn4p(p: &[u8]) -> u64 {
        super::av_rn64(p)
    }

    /// `AV_RN4PA` = `AV_RN64A`.
    #[must_use]
    #[inline]
    pub const fn av_rn4pa(p: &[u8]) -> u64 {
        super::av_rn64a(p)
    }

    /// `AV_WN2P` = `AV_WN32`.
    #[inline]
    pub const fn av_wn2p(p: &mut [u8], v: u32) {
        super::av_wn32(p, v);
    }

    /// `AV_WN4P` = `AV_WN64`.
    #[inline]
    pub const fn av_wn4p(p: &mut [u8], v: u64) {
        super::av_wn64(p, v);
    }

    /// `AV_WN4PA` = `AV_WN64A`.
    #[inline]
    pub const fn av_wn4pa(p: &mut [u8], v: u64) {
        super::av_wn64a(p, v);
    }

    /// `PIXEL_SPLAT_X4(x)` = `((x) * 0x0001000100010001ULL)` (wrapping
    /// multiply).
    #[must_use]
    #[inline]
    pub const fn pixel_splat_x4(x: u64) -> u64 {
        x.wrapping_mul(0x0001_0001_0001_0001)
    }

    /// `av_clip_pixel(a)` = `av_clip_uintp2(a, BIT_DEPTH)` (returns
    /// `unsigned`).  `BD` is C's compile-time `BIT_DEPTH` (`> 8` upstream).
    #[must_use]
    #[inline]
    pub const fn av_clip_pixel<const BD: u32>(a: i32) -> u32 {
        super::av_clip_uintp2(a, BD)
    }

    /// `CLIP(a)` = `av_clip_uintp2(a, BIT_DEPTH)` (returns `unsigned`).
    #[must_use]
    #[inline]
    pub const fn clip<const BD: u32>(a: i32) -> u32 {
        super::av_clip_uintp2(a, BD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known answers from the gcc-compiled C oracle
    /// (`tests/oracle_video_bit_depth_template.rs`, which `#include`s the
    /// verbatim release/9.1 sources).
    #[test]
    fn rnd_avg_known_answers() {
        assert_eq!(rnd_avg32(0xDEAD_BEEF, 0xCAFE_BABE), 0xD4D6_BCD7);
        assert_eq!(no_rnd_avg32(0xDEAD_BEEF, 0xCAFE_BABE), 0xD4D5_BCD6);
        assert_eq!(rnd_avg32(0xAAAA_AAAA, 0x5555_5555), 0x8080_8080);
        assert_eq!(no_rnd_avg32(0xAAAA_AAAA, 0x5555_5555), 0x7F7F_7F7F);
        assert_eq!(rnd_avg32(0, 0), 0);
        assert_eq!(rnd_avg32(u32::MAX, u32::MAX), u32::MAX);
        assert_eq!(rnd_avg32(0, u32::MAX), 0x8080_8080);
        assert_eq!(no_rnd_avg32(0, u32::MAX), 0x7F7F_7F7F);
        assert_eq!(
            rnd_avg64(0xDEAD_BEEF_DEAD_BEEF, 0xCAFE_BABE_CAFE_BABE),
            0xD4D6_BCD7_D4D6_BCD7
        );
        assert_eq!(
            no_rnd_avg64(0xDEAD_BEEF_DEAD_BEEF, 0xCAFE_BABE_CAFE_BABE),
            0xD4D5_BCD6_D4D5_BCD6
        );
        assert_eq!(
            rnd_avg64(0x0001_0001_0001_0001, 0xFEFE_FEFE_FEFE_FEFE),
            0x7F80_7F80_7F80_7F80
        );
        assert_eq!(
            no_rnd_avg64(0x0001_0001_0001_0001, 0xFEFE_FEFE_FEFE_FEFE),
            0x7F7F_7F7F_7F7F_7F7F
        );
        assert_eq!(rnd_avg64(u64::MAX, u64::MAX), u64::MAX);
        assert_eq!(rnd_avg64(u64::MAX, 0), 0x8000_8000_8000_8000);
    }

    #[test]
    fn byte_vec_and_splat() {
        assert_eq!(byte_vec32(1), 0x0101_0101);
        assert_eq!(byte_vec64(1), 0x0001_0001_0001_0001);
        assert_eq!(byte_vec32(u32::MAX), 0xFEFE_FEFF);
        // PIXEL_SPLAT_X4 is a wrapping multiply, not a shift: it only
        // broadcasts when x <= 0xFF (8-bit) / x <= 0xFFFF (>8).
        assert_eq!(b8::pixel_splat_x4(1), 0x0101_0101);
        assert_eq!(b8::pixel_splat_x4(0x100), 0x0101_0100);
        assert_eq!(b8::pixel_splat_x4(u32::MAX), 0xFEFE_FEFF);
        assert_eq!(b16::pixel_splat_x4(1), 0x0001_0001_0001_0001);
        assert_eq!(b16::pixel_splat_x4(0x1_0000), 0x0001_0001_0001_0000);
    }

    #[test]
    fn clip_known_answers() {
        assert_eq!(av_clip_uintp2(-1, 10), 0);
        assert_eq!(av_clip_uintp2(0x400, 10), 0x3FF);
        assert_eq!(av_clip_uintp2(0x3FF, 10), 0x3FF);
        assert_eq!(av_clip_uintp2(0, 10), 0);
        assert_eq!(av_clip_uintp2(i32::MAX, 16), 0xFFFF);
        assert_eq!(av_clip_uintp2(i32::MIN, 16), 0);
        assert_eq!(av_clip_uintp2(5, 0), 0);
        assert_eq!(av_clip_uintp2(i32::MAX, 31), 0x7FFF_FFFF);
        assert_eq!(av_clip_uintp2(-1, 31), 0);
        assert_eq!(b8::av_clip_pixel(-1), 0);
        assert_eq!(b8::av_clip_pixel(256), 255);
        assert_eq!(b8::av_clip_pixel(0x7F), 0x7F);
        assert_eq!(b8::clip(-129), 0);
        assert_eq!(b8::clip(0x100), 255);
        assert_eq!(b16::av_clip_pixel::<9>(0x200), 0x1FF);
        assert_eq!(b16::av_clip_pixel::<10>(0x400), 0x3FF);
        assert_eq!(b16::av_clip_pixel::<12>(0x1000), 0xFFF);
        assert_eq!(b16::av_clip_pixel::<14>(0x4000), 0x3FFF);
        assert_eq!(b16::av_clip_pixel::<16>(0x1_0000), 0xFFFF);
        assert_eq!(b16::av_clip_pixel::<10>(-1), 0);
        assert_eq!(b16::clip::<10>(0x3FF), 0x3FF);
        assert_eq!(b16::clip::<16>(i32::MAX), 0xFFFF);
    }

    #[test]
    fn rn_wn_round_trips() {
        let mut buf = [0xAAu8; 16];
        b8::av_wn2p(&mut buf, 0x0102);
        assert_eq!(&buf[..2], &[0x02, 0x01]);
        assert_eq!(b8::av_rn2p(&buf), 0x0102);
        b8::av_wn4p(&mut buf, 0x0102_0304);
        assert_eq!(&buf[..4], &[0x04, 0x03, 0x02, 0x01]);
        assert_eq!(b8::av_rn4p(&buf), 0x0102_0304);
        b8::av_wn4pa(&mut buf, 0x0102_0304);
        assert_eq!(b8::av_rn4pa(&buf), 0x0102_0304);
        // AV_WN2P at BIT_DEPTH > 8 is AV_WN32: 2 *pixels* = 4 bytes.
        b16::av_wn2p(&mut buf, 0x0102);
        assert_eq!(&buf[..4], &[0x02, 0x01, 0x00, 0x00]);
        assert_eq!(b16::av_rn2p(&buf), 0x0102);
        b16::av_wn4p(&mut buf, 0x0102_0304_0506_0708);
        assert_eq!(
            &buf[..8],
            &[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]
        );
        assert_eq!(b16::av_rn4p(&buf), 0x0102_0304_0506_0708);
        b16::av_wn4pa(&mut buf, 0x0102_0304_0506_0708);
        assert_eq!(b16::av_rn4pa(&buf), 0x0102_0304_0506_0708);
        av_wn32a(&mut buf, 0x0102_0304);
        assert_eq!(av_rn32a(&buf), 0x0102_0304);
        av_wn64a(&mut buf, 0x0102_0304_0506_0708);
        assert_eq!(av_rn64a(&buf), 0x0102_0304_0506_0708);
    }

    #[test]
    fn naming_macros() {
        assert_eq!(func("put_pixels", 8), "put_pixels_8");
        assert_eq!(func("put_pixels", 10), "put_pixels_10");
        assert_eq!(funcc("put_pixels", 8), "put_pixels_8_c");
        assert_eq!(funcc2("put_pixels", 8), "put_pixels_8_c");
        assert_eq!(funcc2("put_pixels", 16), "put_pixels_16_c");
        assert_eq!(func4("put_pixels", 16, 8), "put_pixels_int16_8bit");
        assert_eq!(func5("put_pixels", 16, 10), "put_pixels_int16_10bit");
        assert_eq!(func6("idct", 16, 8), "idct_int16_8bit");
        assert_eq!(func6("idct", 32, 10), "idct_int32_10bit");
        assert_eq!(func3("a", "b", "c"), "a_bc");
        assert_eq!(func2("a", "b", "c"), "a_bc");
    }

    #[test]
    fn type_sizes() {
        assert_eq!(std::mem::size_of::<b8::Pixel>(), 1);
        assert_eq!(std::mem::size_of::<b8::Pixel2>(), 2);
        assert_eq!(std::mem::size_of::<b8::Pixel4>(), 4);
        assert_eq!(std::mem::size_of::<b8::DctCoef>(), 2);
        assert_eq!(std::mem::size_of::<b8::IdctIn>(), 2);
        assert_eq!(b8::PIXELSIZE, 8);
        assert_eq!(std::mem::size_of::<b16::Pixel>(), 2);
        assert_eq!(std::mem::size_of::<b16::Pixel2>(), 4);
        assert_eq!(std::mem::size_of::<b16::Pixel4>(), 8);
        assert_eq!(std::mem::size_of::<b16::DctCoef>(), 4);
        assert_eq!(std::mem::size_of::<b16::IdctIn>(), 2);
        assert_eq!(std::mem::size_of::<b16::IdctIn32>(), 4);
        assert_eq!(b16::PIXELSIZE, 16);
        assert_eq!(DEFAULT_BIT_DEPTH, 8);
    }

    /// C reads/writes out of bounds and shifts by >= 32 (UB); Rust panics.
    #[test]
    fn panic_on_short_slices() {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let buf = [0u8; 1];
            let _ = b8::av_rn2p(&buf);
        }));
        assert!(r.is_err(), "av_rn2p on a 1-byte slice must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut buf = [0u8; 1];
            b8::av_wn4p(&mut buf, 0);
        }));
        assert!(r.is_err(), "av_wn4p on a 1-byte slice must panic");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = av_clip_uintp2(5, 32);
        }));
        assert!(r.is_err(), "av_clip_uintp2 p=32 must panic in debug");
    }
}
