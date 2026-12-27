//! VP9 DSP kernels - literal port of FFmpeg release/9.1
//! `libavcodec/vp9dsp_template.c` (plus its `bit_depth_template.c` /
//! `rnd_avg.h` / `vp9dsp.c` dependencies).
//!
//! # Coverage
//!
//! The C file is a preprocessor template: `libavcodec/vp9dsp_8bpp.c`,
//! `vp9dsp_10bpp.c` and `vp9dsp_12bpp.c` each `#define BIT_DEPTH` (and
//! `dctint`) and `#include "vp9dsp_template.c"`.  This Rust module is the
//! single generic instantiation: every kernel is generic over [`Pixel`],
//! which carries the bit depth as the associated constant [`Pixel::BD`]
//! (8, 10 or 12) together with the C `dctcoef` / `dctint` widths.  The
//! per-bit-depth function-pointer tables (`ff_vp9dsp_init_8/10/12`) live in
//! the sibling `vp9dsp_8bpp` / `vp9dsp_10bpp` / `vp9dsp_12bpp` modules and
//! are out of scope here (see *Documented limits*).
//!
//! Instantiated families (all bit-exact with the C `_c` scalar kernels):
//!
//! * Intra prediction: `vert`, `hor`, `tm`, `dc`, `dc_left`, `dc_top`,
//!   `dc_128`, `dc_127`, `dc_129`, `diag_downleft`, `diag_downright`,
//!   `vert_right`, `hor_down`, `vert_left`, `hor_up` for 4x4/8x8/16x16/32x32.
//! * Inverse transforms: `idct4_1d`/`iadst4_1d`, `idct8_1d`/`iadst8_1d`,
//!   `idct16_1d`/`iadst16_1d`, `idct32_1d`, `iwht4_1d` and the 17
//!   `itxfm_wrapper` add-kernels (`idct_idct_4x4_add_c`, ...).
//! * Loop filter: the generic `loop_filter` plus `loop_filter_{h,v}_*_8_c`,
//!   `loop_filter_{h,v}_16_16_c` and the `loop_filter_{h,v}_{44,48,84,88}_16_c`
//!   mixed-width kernels.
//! * Motion compensation: `copy_c`/`avg_c` (+ the 10 `copy/avg{64..4}_c`
//!   full-pel wrappers), the 8-tap `do_8tap_1d_c`/`do_8tap_2d_c`, the
//!   bilinear `do_bilin_1d_c`/`do_bilin_2d_c`, the scaled
//!   `do_scaled_8tap_c`/`do_scaled_bilin_c`, and the C-named
//!   `{put,avg}_{8tap,bilin,scaled}_*` adapter wrappers.
//!
//! # Mapping onto safe Rust
//!
//! The crate is `#![forbid(unsafe_code)]`, so the C pointer soup is expressed
//! with slices while keeping the C semantics exactly:
//!
//! * `uint8_t *dst` / `const uint8_t *left` / `const uint8_t *top` become
//!   `&mut [P]` / `&[P]` / `&[P]` where `P: Pixel` is `u8` (8-bit), `u16`
//!   (10-bit) or [`P12`] (12-bit).  `ptrdiff_t stride` stays a **byte**
//!   stride (as in C) and is divided by `P::BYTES` internally.
//! * The C `top` pointer points one past the above-left pixel so that
//!   `top[-1]` is the above-left corner.  Here the `top` slice starts one
//!   element earlier: **`top[0]` is the C `top[-1]` (above-left) and
//!   `top[1 + i]` is the C `top[i]`**.  The helper [`ctop`] reads the C
//!   `top[i]`.  `left[i]` is the C `left[i]` directly.
//! * MC source buffers keep the C overhang contract: the 8-tap/bilinear
//!   kernels read `src[-3*stride .. src+w+4]`.  Because negative slice
//!   indices are not expressible in safe Rust, every MC kernel takes an
//!   extra `src_off: isize` (a **pixel** offset of the block's `(0,0)` from
//!   the start of the `src` slice); the caller allocates the overhang and
//!   passes `src_off = 3*stride_px + 3` (or whatever covers the reads).
//!   This is the only signature deviation from C.
//! * The C stack scratch arrays (`pixel tmp[64*71]`, `ve[]`, `vo[]`, ...)
//!   become `Vec<P>` / fixed arrays; the values are identical.
//! * The C `AV_RN4PA`/`AV_WN4PA`/`PIXEL_SPLAT_X4` 4-pixel pack tricks and
//!   the manual per-size unrolling are expressed as plain loops; they are
//!   bit-identical (the packs only copy/splat whole pixels).
//!
//! # Bit exactness
//!
//! All integer math mirrors the C source: two's-complement `wrapping_*`
//! where C wraps, arithmetic `>>` where C shifts signed values, and the exact
//! rounding constants (`+64 >> 7` for the 8-tap, `+8 >> 4` for bilinear,
//! `+4/+8/+16/+32 >> 3/4/5/6` for DC, ...).  The inverse transforms
//! accumulate in [`Pixel::Dct`] = `i32` for 8-bit (the C `dctint = int`) and
//! `i64` for 10/12-bit (the C `dctint = int64_t`), reproducing the C wrapping
//! even for out-of-range coefficients.  Transform outputs are truncated to
//! the C `dctcoef` width (`i16` for 8-bit, `i32` for 10/12-bit).
//!
//! # Documented limits
//!
//! * **C `#if BIT_DEPTH != 12` guards.**  The C template only instantiates
//!   `vert`/`hor`/`dc`/`dc_left`/`dc_top`/`diag_*`/`vert_right`/`hor_down`/
//!   `vert_left`/`hor_up`, the full-pel `copy`/`avg`, and the bilinear MC for
//!   `BIT_DEPTH != 12`.  For 12-bit only `tm`, `dc_128`, `dc_127`, `dc_129`,
//!   the transforms, the loop filter and the 8-tap/scaled MC exist (the 12-bit
//!   `ff_vp9dsp_init` delegates MC to the 10-bit init).  This Rust module
//!   provides all kernels generically (a superset); the oracle only checks
//!   the C-instantiated subset per bit depth.
//! * **No function-pointer context.**  `ff_vp9dsp_init` / `vp9dsp_itxfm_init`
//!   / `vp9dsp_loopfilter_init` / `ff_vp9dsp_mc_init` /
//!   `ff_vp9dsp_scaled_mc_init` fill `VP9DSPContext` tables with the C
//!   function addresses.  The Rust adapters are provided as ordinary generic
//!   functions; assembling the per-bpp `VP9DSPContext` is the job of the
//!   sibling `vp9dsp_{8,10,12}bpp` modules.
//! * **Strides must be non-negative** and large enough that every
//!   `(size-1)*stride + size` write stays inside the `dst` slice (the C
//!   relies on the caller's frame padding; Rust bounds-checks instead).
//!   `src_off` plus every tap offset must land inside the `src` slice.
//! * Scalar C reference only; no SIMD dispatch (the SIMD kernels must match
//!   these bit-for-bit).
//!
//! # Traps
//!
//! * **`rnd_avg` is `(a+b+1)>>1` per byte, not the naive `(a+b)>>1`.**  The
//!   C `rnd_avg32`/`rnd_avg64` bit-tricks (`(a|b) - (((a^b) & ~0x01..) >> 1)`)
//!   round up; [`Pixel::avg`] reproduces them exactly.
//! * **The 8-tap accumulation is `i32` for every bit depth.**  `FILTER_8TAP`
//!   promotes the pixel to `int` even for 10/12-bit, so the products and the
//!   `+64 >> 7` never overflow `i32` (max |sum| ~ 200 * 4095).  Using `i64`
//!   here would be wrong only for inputs no valid stream produces, but the
//!   port uses `i32` to match the C type exactly.
//! * **The ADST second pass mixes signed and unsigned arithmetic.**  The C
//!   `15137U * t4` / `(1U << 13) + t4a + t6a` are unsigned (wrapping) adds
//!   and multiplies, but the following `>> 14` is an *arithmetic* shift on
//!   the value cast back to `dctint`.  [`DctInt`]'s `wrapping_*` + arithmetic
//!   `shr` reproduce the bit pattern exactly for both `i32` and `i64`.
//! * **`iwht4_1d` uses plain `int`, not `dctint`.**  Its `IN(x) >> 2` is
//!   computed in `dctint` and then truncated to `int`; the rest is 32-bit
//!   wrapping arithmetic for every bit depth.
//! * **The DC predictors round with `(sum + N) >> log2`**, where the rounding
//!   constant is `size` (full DC), `size/2` (left/top DC) - not a fixed
//!   power of two.
//! * **`av_clip_uint8` returns the C `int` `-1` (not 255) on a high clamp.**
//!   This only matters where the clip result is consumed by *arithmetic*
//!   rather than stored: the 8-tap *avg* path computes
//!   `(dst + av_clip_pixel(...) + 1) >> 1`, so for 8-bit a saturating filter
//!   feeds `-1` into the average (e.g. `(170 + (-1) + 1) >> 1 == 85`, not
//!   `(170 + 255 + 1) >> 1 == 213`).  The *put* path stores `-1` into a
//!   `uint8_t` (yielding 255), so it looks correct either way.  For
//!   `BIT_DEPTH > 8`, `av_clip_uintp2` returns `0..max` (non-negative), so the
//!   trap is 8-bit-only.  [`clip_pixel_i32`] / [`filter_8tap`] reproduce the
//!   signed C `int`; the oracle pins it (`tap_avg_uses_signed_clip`).
//! * **`diag_downleft_4x4` reads 8 top pixels** (`top[0..7]`) while the
//!   generic 8/16/32 path only reads `top[0..size-1]`; the 4x4 special case
//!   must not be merged with the generic loop.
//! * **`hor_up` fills the bottom-right triangle with `left[size-1]`** and the
//!   `vert_left` rows with `top[size-1]` via `memset_bpc`; the fill length is
//!   `j+1` / `2 + j*2 - size` respectively.

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unnecessary_cast,
    clippy::unnecessary_wraps,
    clippy::unreadable_literal
)]

use std::fmt::Debug;

// ============================================================================
// bit_depth_template.c / mathops.h / common.h helpers
// ============================================================================

/// The C `dctint` transform intermediate: `int` for 8-bit, `int64_t` for
/// 10/12-bit.  All operations wrap two's-complement exactly like the C
/// signed/unsigned arithmetic they mirror (see the module *Traps*).
pub trait DctInt: Copy + Clone + Debug {
    fn from_i32(v: i32) -> Self;
    fn from_i64(v: i64) -> Self;
    fn to_i64(self) -> i64;
    fn wrapping_add(self, rhs: Self) -> Self;
    fn wrapping_sub(self, rhs: Self) -> Self;
    fn wrapping_mul(self, rhs: Self) -> Self;
    fn wrapping_neg(self) -> Self;
    /// Arithmetic right shift (the C `>>` on a signed `dctint`).
    fn shr(self, rhs: u32) -> Self;
}

impl DctInt for i32 {
    #[inline]
    fn from_i32(v: i32) -> Self {
        v
    }
    #[inline]
    fn from_i64(v: i64) -> Self {
        v as i32
    }
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn wrapping_add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[inline]
    fn wrapping_sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
    #[inline]
    fn wrapping_mul(self, rhs: Self) -> Self {
        self.wrapping_mul(rhs)
    }
    #[inline]
    fn wrapping_neg(self) -> Self {
        self.wrapping_neg()
    }
    #[inline]
    fn shr(self, rhs: u32) -> Self {
        self >> rhs
    }
}

impl DctInt for i64 {
    #[inline]
    fn from_i32(v: i32) -> Self {
        i64::from(v)
    }
    #[inline]
    fn from_i64(v: i64) -> Self {
        v
    }
    #[inline]
    fn to_i64(self) -> i64 {
        self
    }
    #[inline]
    fn wrapping_add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[inline]
    fn wrapping_sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
    #[inline]
    fn wrapping_mul(self, rhs: Self) -> Self {
        self.wrapping_mul(rhs)
    }
    #[inline]
    fn wrapping_neg(self) -> Self {
        self.wrapping_neg()
    }
    #[inline]
    fn shr(self, rhs: u32) -> Self {
        self >> rhs
    }
}

/// A VP9 pixel.  The C `bit_depth_template.c` instantiates `pixel` as
/// `uint8_t` (`BIT_DEPTH == 8`) or `uint16_t` (`BIT_DEPTH > 8`).  Here
/// `u8` is 8-bit, `u16` is 10-bit and [`P12`] is 12-bit.
pub trait Pixel: Copy + Clone + Default + PartialEq + Eq + Debug {
    /// `BIT_DEPTH` (8, 10 or 12).
    const BD: u32;
    /// `sizeof(pixel)` (1 or 2).
    const BYTES: usize;
    /// The C `dctint` intermediate (`int` / `int64_t`).
    type Dct: DctInt;
    /// The C `dctcoef` coefficient type (`int16_t` / `int32_t`).
    type Coef: Copy + Clone + Debug;
    /// `av_clip_pixel()` / `av_clip_uintp2(a, BIT_DEPTH)`.
    fn clip(a: i32) -> Self;
    fn from_i32(v: i32) -> Self;
    fn to_i32(self) -> i32;
    /// `rnd_avg_pixel4` / `(a + b + 1) >> 1` (per pixel).
    fn avg(a: Self, b: Self) -> Self;
    /// Sign-extend a coefficient to `i64`.
    fn coef_to_i64(c: Self::Coef) -> i64;
    /// Truncate an `i64` to the coefficient width (C store semantics).
    fn coef_from_i64(v: i64) -> Self::Coef;
    /// Truncate an intermediate to the C `dctcoef` width.
    fn coef_trunc(v: i64) -> i64;
}

impl Pixel for u8 {
    const BD: u32 = 8;
    const BYTES: usize = 1;
    type Dct = i32;
    type Coef = i16;

    #[inline]
    fn clip(a: i32) -> Self {
        // av_clip_uint8
        if a & !255 != 0 {
            ((-a) >> 31) as u8
        } else {
            a as u8
        }
    }
    #[inline]
    fn from_i32(v: i32) -> Self {
        v as u8
    }
    #[inline]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }
    #[inline]
    fn avg(a: Self, b: Self) -> Self {
        ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
    }
    #[inline]
    fn coef_to_i64(c: Self::Coef) -> i64 {
        i64::from(c)
    }
    #[inline]
    fn coef_from_i64(v: i64) -> Self::Coef {
        v as i16
    }
    #[inline]
    fn coef_trunc(v: i64) -> i64 {
        i64::from(v as i16)
    }
}

impl Pixel for u16 {
    const BD: u32 = 10;
    const BYTES: usize = 2;
    type Dct = i64;
    type Coef = i32;

    #[inline]
    fn clip(a: i32) -> Self {
        // av_clip_uintp2(a, 10)
        let max = (1 << 10) - 1;
        if a & !max != 0 {
            (((-a) >> 31) as u32 & max as u32) as u16
        } else {
            a as u16
        }
    }
    #[inline]
    fn from_i32(v: i32) -> Self {
        v as u16
    }
    #[inline]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }
    #[inline]
    fn avg(a: Self, b: Self) -> Self {
        ((u32::from(a) + u32::from(b) + 1) >> 1) as u16
    }
    #[inline]
    fn coef_to_i64(c: Self::Coef) -> i64 {
        i64::from(c)
    }
    #[inline]
    fn coef_from_i64(v: i64) -> Self::Coef {
        v as i32
    }
    #[inline]
    fn coef_trunc(v: i64) -> i64 {
        i64::from(v as i32)
    }
}

/// 12-bit pixel (`uint16_t` with `BIT_DEPTH == 12`).  The C template uses the
/// same `uint16_t` storage as 10-bit but a different clip range / rounding
/// constants; this newtype carries the `BD == 12` distinction.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct P12(pub u16);

impl Pixel for P12 {
    const BD: u32 = 12;
    const BYTES: usize = 2;
    type Dct = i64;
    type Coef = i32;

    #[inline]
    fn clip(a: i32) -> Self {
        // av_clip_uintp2(a, 12)
        let max = (1 << 12) - 1;
        Self(if a & !max != 0 {
            (((-a) >> 31) as u32 & max as u32) as u16
        } else {
            a as u16
        })
    }
    #[inline]
    fn from_i32(v: i32) -> Self {
        Self(v as u16)
    }
    #[inline]
    fn to_i32(self) -> i32 {
        i32::from(self.0)
    }
    #[inline]
    fn avg(a: Self, b: Self) -> Self {
        Self(((u32::from(a.0) + u32::from(b.0) + 1) >> 1) as u16)
    }
    #[inline]
    fn coef_to_i64(c: Self::Coef) -> i64 {
        i64::from(c)
    }
    #[inline]
    fn coef_from_i64(v: i64) -> Self::Coef {
        v as i32
    }
    #[inline]
    fn coef_trunc(v: i64) -> i64 {
        i64::from(v as i32)
    }
}

impl From<u16> for P12 {
    #[inline]
    fn from(v: u16) -> Self {
        Self(v)
    }
}

/// `av_clip_uintp2(a, p)` for the generic case (used by the loop filter's
/// `av_clip_intp2` companion and by tests).
#[inline]
pub fn clip_uintp2(a: i32, p: u32) -> i32 {
    let max = (1 << p) - 1;
    if a & !max != 0 {
        (-a) >> 31 & max
    } else {
        a
    }
}

/// `av_clip_intp2(a, p)` (libavutil/common.h): clips to `[-2^p, 2^p - 1]`.
#[inline]
pub fn clip_intp2(a: i32, p: u32) -> i32 {
    if (a.wrapping_add(1 << p)) & !((2 << p) - 1) != 0 {
        (a >> 31) ^ ((1 << p) - 1)
    } else {
        a
    }
}

/// `av_clip_pixel()` returning the C `int` (not the pixel type).  This matters
/// for the 8-tap *avg* path: for `BIT_DEPTH == 8`, `av_clip_uint8` returns the
/// **int** `-1` on a high clamp (not 255), and the C avg arithmetic
/// `(dst + clip + 1) >> 1` uses that signed value before any pixel store.
/// For `BIT_DEPTH > 8`, `av_clip_uintp2` returns `0..max` (non-negative).
#[inline]
pub fn clip_pixel_i32<const BD: u32>(a: i32) -> i32 {
    if BD == 8 {
        // av_clip_uint8
        if a & !255 != 0 {
            (-a) >> 31
        } else {
            a
        }
    } else {
        // av_clip_uintp2(a, BD)
        let max = (1 << BD) - 1;
        if a & !max != 0 {
            ((-a) >> 31) & max
        } else {
            a
        }
    }
}

/// Read the C `top[i]` from a Rust `top` slice whose `top[0]` is the C
/// `top[-1]` (above-left).  See the module docs.
#[inline]
pub fn ctop<P: Pixel>(top: &[P], i: usize) -> P {
    top[i + 1]
}

/// `ff_vp9_subpel_filters[3][16][8]` (vp9dsp.c), 8-tap kernels, indexed
/// `[FILTER_8TAP_{SMOOTH,REGULAR,SHARP}][phase]`.
pub const SUBPEL_FILTERS: [[[i16; 8]; 16]; 3] = [
    // FILTER_8TAP_SMOOTH
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-3, -1, 32, 64, 38, 1, -3, 0],
        [-2, -2, 29, 63, 41, 2, -3, 0],
        [-2, -2, 26, 63, 43, 4, -4, 0],
        [-2, -3, 24, 62, 46, 5, -4, 0],
        [-2, -3, 21, 60, 49, 7, -4, 0],
        [-1, -4, 18, 59, 51, 9, -4, 0],
        [-1, -4, 16, 57, 53, 12, -4, -1],
        [-1, -4, 14, 55, 55, 14, -4, -1],
        [-1, -4, 12, 53, 57, 16, -4, -1],
        [0, -4, 9, 51, 59, 18, -4, -1],
        [0, -4, 7, 49, 60, 21, -3, -2],
        [0, -4, 5, 46, 62, 24, -3, -2],
        [0, -4, 4, 43, 63, 26, -2, -2],
        [0, -3, 2, 41, 63, 29, -2, -2],
        [0, -3, 1, 38, 64, 32, -1, -3],
    ],
    // FILTER_8TAP_REGULAR
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 1, -5, 126, 8, -3, 1, 0],
        [-1, 3, -10, 122, 18, -6, 2, 0],
        [-1, 4, -13, 118, 27, -9, 3, -1],
        [-1, 4, -16, 112, 37, -11, 4, -1],
        [-1, 5, -18, 105, 48, -14, 4, -1],
        [-1, 5, -19, 97, 58, -16, 5, -1],
        [-1, 6, -19, 88, 68, -18, 5, -1],
        [-1, 6, -19, 78, 78, -19, 6, -1],
        [-1, 5, -18, 68, 88, -19, 6, -1],
        [-1, 5, -16, 58, 97, -19, 5, -1],
        [-1, 4, -14, 48, 105, -18, 5, -1],
        [-1, 4, -11, 37, 112, -16, 4, -1],
        [-1, 3, -9, 27, 118, -13, 4, -1],
        [0, 2, -6, 18, 122, -10, 3, -1],
        [0, 1, -3, 8, 126, -5, 1, 0],
    ],
    // FILTER_8TAP_SHARP
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-1, 3, -7, 127, 8, -3, 1, 0],
        [-2, 5, -13, 125, 17, -6, 3, -1],
        [-3, 7, -17, 121, 27, -10, 5, -2],
        [-4, 9, -20, 115, 37, -13, 6, -2],
        [-4, 10, -23, 108, 48, -16, 8, -3],
        [-4, 10, -24, 100, 59, -19, 9, -3],
        [-4, 11, -24, 90, 70, -21, 10, -4],
        [-4, 11, -23, 80, 80, -23, 11, -4],
        [-4, 10, -21, 70, 90, -24, 11, -4],
        [-3, 9, -19, 59, 100, -24, 10, -4],
        [-3, 8, -16, 48, 108, -23, 10, -4],
        [-2, 6, -13, 37, 115, -20, 9, -4],
        [-2, 5, -10, 27, 121, -17, 7, -3],
        [-1, 3, -6, 17, 125, -13, 5, -2],
        [0, 1, -3, 8, 127, -7, 3, -1],
    ],
];

// ============================================================================
// Intra prediction (vp9dsp_template.c)
//
// `top[0]` is the C `top[-1]` (above-left); `ctop(top, i)` is the C `top[i]`.
// `left[i]` is the C `left[i]`.  The C `AV_RN4PA`/`PIXEL_SPLAT_X4` pack
// tricks are expressed as loops (bit-identical).
// ============================================================================

#[inline]
fn sp<P: Pixel>(stride: isize) -> isize {
    stride / P::BYTES as isize
}

#[inline]
fn dix<P: Pixel>(stride: isize, x: usize, y: usize) -> usize {
    (y as isize * sp::<P>(stride) + x as isize) as usize
}

// ---- vert / hor / tm / dc (generic over size) ----

fn vert_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, top: &[P]) {
    for y in 0..size {
        for x in 0..size {
            dst[dix::<P>(stride, x, y)] = ctop(top, x);
        }
    }
}

fn hor_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, left: &[P]) {
    for y in 0..size {
        let v = left[size - 1 - y];
        for x in 0..size {
            dst[dix::<P>(stride, x, y)] = v;
        }
    }
}

fn tm_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    let tl = top[0].to_i32();
    for y in 0..size {
        let l_m_tl = left[size - 1 - y].to_i32() - tl;
        for x in 0..size {
            dst[dix::<P>(stride, x, y)] = P::clip(ctop(top, x).to_i32() + l_m_tl);
        }
    }
}

fn dc_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    let mut sum = 0i32;
    for i in 0..size {
        sum += left[i].to_i32() + ctop(top, i).to_i32();
    }
    let dc = P::from_i32((sum + size as i32) >> (size.trailing_zeros() + 1));
    for y in 0..size {
        for x in 0..size {
            dst[dix::<P>(stride, x, y)] = dc;
        }
    }
}

fn dc_left_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, left: &[P]) {
    let mut sum = 0i32;
    for i in 0..size {
        sum += left[i].to_i32();
    }
    let dc = P::from_i32((sum + (size as i32 / 2)) >> size.trailing_zeros());
    for y in 0..size {
        for x in 0..size {
            dst[dix::<P>(stride, x, y)] = dc;
        }
    }
}

fn dc_top_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, top: &[P]) {
    let mut sum = 0i32;
    for i in 0..size {
        sum += ctop(top, i).to_i32();
    }
    let dc = P::from_i32((sum + (size as i32 / 2)) >> size.trailing_zeros());
    for y in 0..size {
        for x in 0..size {
            dst[dix::<P>(stride, x, y)] = dc;
        }
    }
}

fn dc_val_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, val: i32) {
    let v = P::from_i32(val);
    for y in 0..size {
        for x in 0..size {
            dst[dix::<P>(stride, x, y)] = v;
        }
    }
}

// ---- diag_downleft ----

fn diag_downleft_4x4_impl<P: Pixel>(dst: &mut [P], stride: isize, top: &[P]) {
    let t = |i: usize| ctop(top, i).to_i32();
    let (a0, a1, a2, a3, a4, a5, a6, a7) = (t(0), t(1), t(2), t(3), t(4), t(5), t(6), t(7));
    let mut put = |x: usize, y: usize, v: i32| {
        dst[dix::<P>(stride, x, y)] = P::from_i32(v);
    };
    put(0, 0, (a0 + a1 * 2 + a2 + 2) >> 2);
    let v = (a1 + a2 * 2 + a3 + 2) >> 2;
    put(1, 0, v);
    put(0, 1, v);
    let v = (a2 + a3 * 2 + a4 + 2) >> 2;
    put(2, 0, v);
    put(1, 1, v);
    put(0, 2, v);
    let v = (a3 + a4 * 2 + a5 + 2) >> 2;
    put(3, 0, v);
    put(2, 1, v);
    put(1, 2, v);
    put(0, 3, v);
    let v = (a4 + a5 * 2 + a6 + 2) >> 2;
    put(3, 1, v);
    put(2, 2, v);
    put(1, 3, v);
    let v = (a5 + a6 * 2 + a7 + 2) >> 2;
    put(3, 2, v);
    put(2, 3, v);
    put(3, 3, a7); // note: this is different from vp8 and such
}

fn diag_downleft_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, top: &[P]) {
    let t = |i: usize| ctop(top, i).to_i32();
    let mut v = vec![0i32; size - 1];
    for i in 0..size - 2 {
        v[i] = (t(i) + t(i + 1) * 2 + t(i + 2) + 2) >> 2;
    }
    v[size - 2] = (t(size - 2) + t(size - 1) * 3 + 2) >> 2;
    for j in 0..size {
        for i in 0..size - 1 - j {
            dst[dix::<P>(stride, i, j)] = P::from_i32(v[j + i]);
        }
        let fill = P::from_i32(t(size - 1));
        for i in size - 1 - j..size {
            dst[dix::<P>(stride, i, j)] = fill;
        }
    }
}

// ---- diag_downright ----

fn diag_downright_4x4_impl<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    let tl = top[0].to_i32();
    let t = |i: usize| ctop(top, i).to_i32();
    let l = |i: usize| left[i].to_i32();
    let (a0, a1, a2, a3) = (t(0), t(1), t(2), t(3));
    let (l0, l1, l2, l3) = (l(3), l(2), l(1), l(0));
    let mut put = |x: usize, y: usize, v: i32| {
        dst[dix::<P>(stride, x, y)] = P::from_i32(v);
    };
    put(0, 3, (l1 + l2 * 2 + l3 + 2) >> 2);
    let v = (l0 + l1 * 2 + l2 + 2) >> 2;
    put(0, 2, v);
    put(1, 3, v);
    let v = (tl + l0 * 2 + l1 + 2) >> 2;
    put(0, 1, v);
    put(1, 2, v);
    put(2, 3, v);
    let v = (l0 + tl * 2 + a0 + 2) >> 2;
    put(0, 0, v);
    put(1, 1, v);
    put(2, 2, v);
    put(3, 3, v);
    let v = (tl + a0 * 2 + a1 + 2) >> 2;
    put(1, 0, v);
    put(2, 1, v);
    put(3, 2, v);
    let v = (a0 + a1 * 2 + a2 + 2) >> 2;
    put(2, 0, v);
    put(3, 1, v);
    put(3, 0, (a1 + a2 * 2 + a3 + 2) >> 2);
}

fn diag_downright_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    let tl = top[0].to_i32();
    let t = |i: usize| ctop(top, i).to_i32();
    let l = |i: usize| left[i].to_i32();
    let mut v = vec![0i32; size + size - 1];
    for i in 0..size - 2 {
        v[i] = (l(i) + l(i + 1) * 2 + l(i + 2) + 2) >> 2;
        v[size + 1 + i] = (t(i) + t(i + 1) * 2 + t(i + 2) + 2) >> 2;
    }
    v[size - 2] = (l(size - 2) + l(size - 1) * 2 + tl + 2) >> 2;
    v[size - 1] = (l(size - 1) + tl * 2 + t(0) + 2) >> 2;
    v[size] = (tl + t(0) * 2 + t(1) + 2) >> 2;
    for j in 0..size {
        for i in 0..size {
            dst[dix::<P>(stride, i, j)] = P::from_i32(v[size - 1 - j + i]);
        }
    }
}

// ---- vert_right ----

fn vert_right_4x4_impl<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    let tl = top[0].to_i32();
    let t = |i: usize| ctop(top, i).to_i32();
    let l = |i: usize| left[i].to_i32();
    let (a0, a1, a2, a3) = (t(0), t(1), t(2), t(3));
    let (l0, l1, l2) = (l(3), l(2), l(1));
    let mut put = |x: usize, y: usize, v: i32| {
        dst[dix::<P>(stride, x, y)] = P::from_i32(v);
    };
    put(0, 3, (l0 + l1 * 2 + l2 + 2) >> 2);
    put(0, 2, (tl + l0 * 2 + l1 + 2) >> 2);
    let v = (tl + a0 + 1) >> 1;
    put(0, 0, v);
    put(1, 2, v);
    let v = (l0 + tl * 2 + a0 + 2) >> 2;
    put(0, 1, v);
    put(1, 3, v);
    let v = (a0 + a1 + 1) >> 1;
    put(1, 0, v);
    put(2, 2, v);
    let v = (tl + a0 * 2 + a1 + 2) >> 2;
    put(1, 1, v);
    put(2, 3, v);
    let v = (a1 + a2 + 1) >> 1;
    put(2, 0, v);
    put(3, 2, v);
    let v = (a0 + a1 * 2 + a2 + 2) >> 2;
    put(2, 1, v);
    put(3, 3, v);
    put(3, 0, (a2 + a3 + 1) >> 1);
    put(3, 1, (a1 + a2 * 2 + a3 + 2) >> 2);
}

fn vert_right_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    let tl = top[0].to_i32();
    let t = |i: usize| ctop(top, i).to_i32();
    let l = |i: usize| left[i].to_i32();
    let n = size + size / 2 - 1;
    let mut ve = vec![0i32; n];
    let mut vo = vec![0i32; n];
    for i in 0..size / 2 - 2 {
        vo[i] = (l(i * 2 + 3) + l(i * 2 + 2) * 2 + l(i * 2 + 1) + 2) >> 2;
        ve[i] = (l(i * 2 + 4) + l(i * 2 + 3) * 2 + l(i * 2 + 2) + 2) >> 2;
    }
    vo[size / 2 - 2] = (l(size - 1) + l(size - 2) * 2 + l(size - 3) + 2) >> 2;
    ve[size / 2 - 2] = (tl + l(size - 1) * 2 + l(size - 2) + 2) >> 2;
    ve[size / 2 - 1] = (tl + t(0) + 1) >> 1;
    vo[size / 2 - 1] = (l(size - 1) + tl * 2 + t(0) + 2) >> 2;
    for i in 0..size - 1 {
        ve[size / 2 + i] = (t(i) + t(i + 1) + 1) >> 1;
        vo[size / 2 + i] = (top[i].to_i32() + t(i) * 2 + t(i + 1) + 2) >> 2;
    }
    for j in 0..size / 2 {
        for i in 0..size {
            dst[dix::<P>(stride, i, j * 2)] = P::from_i32(ve[size / 2 - 1 - j + i]);
        }
        for i in 0..size {
            dst[dix::<P>(stride, i, j * 2 + 1)] = P::from_i32(vo[size / 2 - 1 - j + i]);
        }
    }
}

// ---- hor_down ----

fn hor_down_4x4_impl<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    let tl = top[0].to_i32();
    let t = |i: usize| ctop(top, i).to_i32();
    let l = |i: usize| left[i].to_i32();
    let (l0, l1, l2, l3) = (l(3), l(2), l(1), l(0));
    let (a0, a1, a2) = (t(0), t(1), t(2));
    let mut put = |x: usize, y: usize, v: i32| {
        dst[dix::<P>(stride, x, y)] = P::from_i32(v);
    };
    put(2, 0, (tl + a0 * 2 + a1 + 2) >> 2);
    put(3, 0, (a0 + a1 * 2 + a2 + 2) >> 2);
    let v = (tl + l0 + 1) >> 1;
    put(0, 0, v);
    put(2, 1, v);
    let v = (a0 + tl * 2 + l0 + 2) >> 2;
    put(1, 0, v);
    put(3, 1, v);
    let v = (l0 + l1 + 1) >> 1;
    put(0, 1, v);
    put(2, 2, v);
    let v = (tl + l0 * 2 + l1 + 2) >> 2;
    put(1, 1, v);
    put(3, 2, v);
    let v = (l1 + l2 + 1) >> 1;
    put(0, 2, v);
    put(2, 3, v);
    let v = (l0 + l1 * 2 + l2 + 2) >> 2;
    put(1, 2, v);
    put(3, 3, v);
    put(0, 3, (l2 + l3 + 1) >> 1);
    put(1, 3, (l1 + l2 * 2 + l3 + 2) >> 2);
}

fn hor_down_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    let tl = top[0].to_i32();
    let t = |i: usize| ctop(top, i).to_i32();
    let l = |i: usize| left[i].to_i32();
    let mut v = vec![0i32; size * 3 - 2];
    for i in 0..size - 2 {
        v[i * 2] = (l(i + 1) + l(i) + 1) >> 1;
        v[i * 2 + 1] = (l(i + 2) + l(i + 1) * 2 + l(i) + 2) >> 2;
        v[size * 2 + i] = (top[i].to_i32() + t(i) * 2 + t(i + 1) + 2) >> 2;
    }
    v[size * 2 - 2] = (tl + l(size - 1) + 1) >> 1;
    v[size * 2 - 4] = (l(size - 1) + l(size - 2) + 1) >> 1;
    v[size * 2 - 1] = (t(0) + tl * 2 + l(size - 1) + 2) >> 2;
    v[size * 2 - 3] = (tl + l(size - 1) * 2 + l(size - 2) + 2) >> 2;
    for j in 0..size {
        for i in 0..size {
            dst[dix::<P>(stride, i, j)] = P::from_i32(v[size * 2 - 2 - j * 2 + i]);
        }
    }
}

// ---- vert_left ----

fn vert_left_4x4_impl<P: Pixel>(dst: &mut [P], stride: isize, top: &[P]) {
    let t = |i: usize| ctop(top, i).to_i32();
    let (a0, a1, a2, a3, a4, a5, a6) = (t(0), t(1), t(2), t(3), t(4), t(5), t(6));
    let mut put = |x: usize, y: usize, v: i32| {
        dst[dix::<P>(stride, x, y)] = P::from_i32(v);
    };
    put(0, 0, (a0 + a1 + 1) >> 1);
    put(0, 1, (a0 + a1 * 2 + a2 + 2) >> 2);
    let v = (a1 + a2 + 1) >> 1;
    put(1, 0, v);
    put(0, 2, v);
    let v = (a1 + a2 * 2 + a3 + 2) >> 2;
    put(1, 1, v);
    put(0, 3, v);
    let v = (a2 + a3 + 1) >> 1;
    put(2, 0, v);
    put(1, 2, v);
    let v = (a2 + a3 * 2 + a4 + 2) >> 2;
    put(2, 1, v);
    put(1, 3, v);
    let v = (a3 + a4 + 1) >> 1;
    put(3, 0, v);
    put(2, 2, v);
    let v = (a3 + a4 * 2 + a5 + 2) >> 2;
    put(3, 1, v);
    put(2, 3, v);
    put(3, 2, (a4 + a5 + 1) >> 1);
    put(3, 3, (a4 + a5 * 2 + a6 + 2) >> 2);
}

fn vert_left_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, top: &[P]) {
    let t = |i: usize| ctop(top, i).to_i32();
    let mut ve = vec![0i32; size - 1];
    let mut vo = vec![0i32; size - 1];
    for i in 0..size - 2 {
        ve[i] = (t(i) + t(i + 1) + 1) >> 1;
        vo[i] = (t(i) + t(i + 1) * 2 + t(i + 2) + 2) >> 2;
    }
    ve[size - 2] = (t(size - 2) + t(size - 1) + 1) >> 1;
    vo[size - 2] = (t(size - 2) + t(size - 1) * 3 + 2) >> 2;
    for j in 0..size / 2 {
        for i in 0..size - j - 1 {
            dst[dix::<P>(stride, i, j * 2)] = P::from_i32(ve[j + i]);
        }
        let fill = P::from_i32(t(size - 1));
        for i in size - j - 1..size {
            dst[dix::<P>(stride, i, j * 2)] = fill;
        }
        for i in 0..size - j - 1 {
            dst[dix::<P>(stride, i, j * 2 + 1)] = P::from_i32(vo[j + i]);
        }
        for i in size - j - 1..size {
            dst[dix::<P>(stride, i, j * 2 + 1)] = fill;
        }
    }
}

// ---- hor_up ----

fn hor_up_4x4_impl<P: Pixel>(dst: &mut [P], stride: isize, left: &[P]) {
    let l = |i: usize| left[i].to_i32();
    let (l0, l1, l2, l3) = (l(0), l(1), l(2), l(3));
    let mut put = |x: usize, y: usize, v: i32| {
        dst[dix::<P>(stride, x, y)] = P::from_i32(v);
    };
    put(0, 0, (l0 + l1 + 1) >> 1);
    put(1, 0, (l0 + l1 * 2 + l2 + 2) >> 2);
    let v = (l1 + l2 + 1) >> 1;
    put(0, 1, v);
    put(2, 0, v);
    let v = (l1 + l2 * 2 + l3 + 2) >> 2;
    put(1, 1, v);
    put(3, 0, v);
    let v = (l2 + l3 + 1) >> 1;
    put(0, 2, v);
    put(2, 1, v);
    let v = (l2 + l3 * 3 + 2) >> 2;
    put(1, 2, v);
    put(3, 1, v);
    put(0, 3, l3);
    put(1, 3, l3);
    put(2, 2, l3);
    put(2, 3, l3);
    put(3, 2, l3);
    put(3, 3, l3);
}

fn hor_up_impl<P: Pixel>(size: usize, dst: &mut [P], stride: isize, left: &[P]) {
    let l = |i: usize| left[i].to_i32();
    let mut v = vec![0i32; size * 2 - 2];
    for i in 0..size - 2 {
        v[i * 2] = (l(i) + l(i + 1) + 1) >> 1;
        v[i * 2 + 1] = (l(i) + l(i + 1) * 2 + l(i + 2) + 2) >> 2;
    }
    v[size * 2 - 4] = (l(size - 2) + l(size - 1) + 1) >> 1;
    v[size * 2 - 3] = (l(size - 2) + l(size - 1) * 3 + 2) >> 2;
    for j in 0..size / 2 {
        for i in 0..size {
            dst[dix::<P>(stride, i, j)] = P::from_i32(v[j * 2 + i]);
        }
    }
    for j in size / 2..size {
        let n = size * 2 - 2 - j * 2;
        for i in 0..n {
            dst[dix::<P>(stride, i, j)] = P::from_i32(v[j * 2 + i]);
        }
        let fill = P::from_i32(l(size - 1));
        for i in n..size {
            dst[dix::<P>(stride, i, j)] = fill;
        }
    }
}

// ---- C-named intra-predictor entry points ----

macro_rules! intra_vert {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, _left: &[P], top: &[P]) {
            vert_impl::<P>($sz, dst, stride, top);
        }
    };
}
macro_rules! intra_hor {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], _top: &[P]) {
            hor_impl::<P>($sz, dst, stride, left);
        }
    };
}
macro_rules! intra_tm {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
            tm_impl::<P>($sz, dst, stride, left, top);
        }
    };
}
macro_rules! intra_dc {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
            dc_impl::<P>($sz, dst, stride, left, top);
        }
    };
}
macro_rules! intra_dc_left {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], _top: &[P]) {
            dc_left_impl::<P>($sz, dst, stride, left);
        }
    };
}
macro_rules! intra_dc_top {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, _left: &[P], top: &[P]) {
            dc_top_impl::<P>($sz, dst, stride, top);
        }
    };
}
// dc_128 / dc_127 / dc_129  (128 << (BIT_DEPTH - 8) [+- 1])
macro_rules! intra_diag_downleft {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, _left: &[P], top: &[P]) {
            diag_downleft_impl::<P>($sz, dst, stride, top);
        }
    };
}
macro_rules! intra_diag_downright {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
            diag_downright_impl::<P>($sz, dst, stride, left, top);
        }
    };
}
macro_rules! intra_vert_right {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
            vert_right_impl::<P>($sz, dst, stride, left, top);
        }
    };
}
macro_rules! intra_hor_down {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
            hor_down_impl::<P>($sz, dst, stride, left, top);
        }
    };
}
macro_rules! intra_vert_left {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, _left: &[P], top: &[P]) {
            vert_left_impl::<P>($sz, dst, stride, top);
        }
    };
}
macro_rules! intra_hor_up {
    ($name:ident, $sz:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], _top: &[P]) {
            hor_up_impl::<P>($sz, dst, stride, left);
        }
    };
}

// vert
intra_vert!(vert_4x4_c, 4);
intra_vert!(vert_8x8_c, 8);
intra_vert!(vert_16x16_c, 16);
intra_vert!(vert_32x32_c, 32);
// hor
intra_hor!(hor_4x4_c, 4);
intra_hor!(hor_8x8_c, 8);
intra_hor!(hor_16x16_c, 16);
intra_hor!(hor_32x32_c, 32);
// tm
intra_tm!(tm_4x4_c, 4);
intra_tm!(tm_8x8_c, 8);
intra_tm!(tm_16x16_c, 16);
intra_tm!(tm_32x32_c, 32);
// dc
intra_dc!(dc_4x4_c, 4);
intra_dc!(dc_8x8_c, 8);
intra_dc!(dc_16x16_c, 16);
intra_dc!(dc_32x32_c, 32);
// dc_left
intra_dc_left!(dc_left_4x4_c, 4);
intra_dc_left!(dc_left_8x8_c, 8);
intra_dc_left!(dc_left_16x16_c, 16);
intra_dc_left!(dc_left_32x32_c, 32);
// dc_top
intra_dc_top!(dc_top_4x4_c, 4);
intra_dc_top!(dc_top_8x8_c, 8);
intra_dc_top!(dc_top_16x16_c, 16);
intra_dc_top!(dc_top_32x32_c, 32);
// dc_128 / dc_127 / dc_129  (128 << (BIT_DEPTH - 8) [+- 1])
macro_rules! intra_dc_shift {
    ($name:ident, $sz:expr, $off:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, _left: &[P], _top: &[P]) {
            dc_val_impl::<P>($sz, dst, stride, (128 << (P::BD - 8)) + $off);
        }
    };
}
intra_dc_shift!(dc_128_4x4_c, 4, 0);
intra_dc_shift!(dc_128_8x8_c, 8, 0);
intra_dc_shift!(dc_128_16x16_c, 16, 0);
intra_dc_shift!(dc_128_32x32_c, 32, 0);
intra_dc_shift!(dc_127_4x4_c, 4, -1);
intra_dc_shift!(dc_127_8x8_c, 8, -1);
intra_dc_shift!(dc_127_16x16_c, 16, -1);
intra_dc_shift!(dc_127_32x32_c, 32, -1);
intra_dc_shift!(dc_129_4x4_c, 4, 1);
intra_dc_shift!(dc_129_8x8_c, 8, 1);
intra_dc_shift!(dc_129_16x16_c, 16, 1);
intra_dc_shift!(dc_129_32x32_c, 32, 1);
// diag_downleft (4x4 is a distinct unrolled kernel in C)
pub fn diag_downleft_4x4_c<P: Pixel>(dst: &mut [P], stride: isize, _left: &[P], top: &[P]) {
    diag_downleft_4x4_impl::<P>(dst, stride, top);
}
intra_diag_downleft!(diag_downleft_8x8_c, 8);
intra_diag_downleft!(diag_downleft_16x16_c, 16);
intra_diag_downleft!(diag_downleft_32x32_c, 32);
// diag_downright
pub fn diag_downright_4x4_c<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    diag_downright_4x4_impl::<P>(dst, stride, left, top);
}
intra_diag_downright!(diag_downright_8x8_c, 8);
intra_diag_downright!(diag_downright_16x16_c, 16);
intra_diag_downright!(diag_downright_32x32_c, 32);
// vert_right
pub fn vert_right_4x4_c<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    vert_right_4x4_impl::<P>(dst, stride, left, top);
}
intra_vert_right!(vert_right_8x8_c, 8);
intra_vert_right!(vert_right_16x16_c, 16);
intra_vert_right!(vert_right_32x32_c, 32);
// hor_down
pub fn hor_down_4x4_c<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], top: &[P]) {
    hor_down_4x4_impl::<P>(dst, stride, left, top);
}
intra_hor_down!(hor_down_8x8_c, 8);
intra_hor_down!(hor_down_16x16_c, 16);
intra_hor_down!(hor_down_32x32_c, 32);
// vert_left
pub fn vert_left_4x4_c<P: Pixel>(dst: &mut [P], stride: isize, _left: &[P], top: &[P]) {
    vert_left_4x4_impl::<P>(dst, stride, top);
}
intra_vert_left!(vert_left_8x8_c, 8);
intra_vert_left!(vert_left_16x16_c, 16);
intra_vert_left!(vert_left_32x32_c, 32);
// hor_up
pub fn hor_up_4x4_c<P: Pixel>(dst: &mut [P], stride: isize, left: &[P], _top: &[P]) {
    hor_up_4x4_impl::<P>(dst, stride, left);
}
intra_hor_up!(hor_up_8x8_c, 8);
intra_hor_up!(hor_up_16x16_c, 16);
intra_hor_up!(hor_up_32x32_c, 32);

// ============================================================================
// Inverse transforms (vp9dsp_template.c)
//
// The 1-D kernels are generic over `P::Dct` (i32 for 8-bit, i64 for 10/12-bit)
// so the C wrapping semantics are reproduced exactly.  `IN(x)` is the C
// `(dctint) in[x * stride]`; outputs are truncated to the C `dctcoef` width.
// ============================================================================

fn idct4_1d<P: Pixel>(inp: &[P::Coef], stride: usize, out: &mut [P::Coef], _pass: i32) {
    let d = |x: usize| P::Dct::from_i64(P::coef_to_i64(inp[x * stride]));
    let c = P::Dct::from_i32;
    let t0 = d(0).wrapping_add(d(2)).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let t1 = d(0).wrapping_sub(d(2)).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let t2 = d(1)
        .wrapping_mul(c(6270))
        .wrapping_sub(d(3).wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t3 = d(1)
        .wrapping_mul(c(15137))
        .wrapping_add(d(3).wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    out[0] = P::coef_from_i64(P::coef_trunc(t0.wrapping_add(t3).to_i64()));
    out[1] = P::coef_from_i64(P::coef_trunc(t1.wrapping_add(t2).to_i64()));
    out[2] = P::coef_from_i64(P::coef_trunc(t1.wrapping_sub(t2).to_i64()));
    out[3] = P::coef_from_i64(P::coef_trunc(t0.wrapping_sub(t3).to_i64()));
}

fn iadst4_1d<P: Pixel>(inp: &[P::Coef], stride: usize, out: &mut [P::Coef], _pass: i32) {
    let d = |x: usize| P::Dct::from_i64(P::coef_to_i64(inp[x * stride]));
    let c = P::Dct::from_i32;
    let t0 = c(5283)
        .wrapping_mul(d(0))
        .wrapping_add(c(15212).wrapping_mul(d(2)))
        .wrapping_add(c(9929).wrapping_mul(d(3)));
    let t1 = c(9929)
        .wrapping_mul(d(0))
        .wrapping_sub(c(5283).wrapping_mul(d(2)))
        .wrapping_sub(c(15212).wrapping_mul(d(3)));
    let t2 = c(13377).wrapping_mul(d(0).wrapping_sub(d(2)).wrapping_add(d(3)));
    let t3 = c(13377).wrapping_mul(d(1));
    out[0] = P::coef_from_i64(P::coef_trunc(t0.wrapping_add(t3).wrapping_add(c(1 << 13)).shr(14).to_i64()));
    out[1] = P::coef_from_i64(P::coef_trunc(t1.wrapping_add(t3).wrapping_add(c(1 << 13)).shr(14).to_i64()));
    out[2] = P::coef_from_i64(P::coef_trunc(t2.wrapping_add(c(1 << 13)).shr(14).to_i64()));
    out[3] = P::coef_from_i64(P::coef_trunc(
        t0.wrapping_add(t1).wrapping_sub(t3).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
}

fn idct8_1d<P: Pixel>(inp: &[P::Coef], stride: usize, out: &mut [P::Coef], _pass: i32) {
    let d = |x: usize| P::Dct::from_i64(P::coef_to_i64(inp[x * stride]));
    let c = P::Dct::from_i32;
    let t0a = d(0).wrapping_add(d(4)).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let t1a = d(0).wrapping_sub(d(4)).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let t2a = d(2).wrapping_mul(c(6270)).wrapping_sub(d(6).wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    let t3a = d(2).wrapping_mul(c(15137)).wrapping_add(d(6).wrapping_mul(c(6270))).wrapping_add(c(1 << 13)).shr(14);
    let t4a = d(1).wrapping_mul(c(3196)).wrapping_sub(d(7).wrapping_mul(c(16069))).wrapping_add(c(1 << 13)).shr(14);
    let t5a = d(5).wrapping_mul(c(13623)).wrapping_sub(d(3).wrapping_mul(c(9102))).wrapping_add(c(1 << 13)).shr(14);
    let t6a = d(5).wrapping_mul(c(9102)).wrapping_add(d(3).wrapping_mul(c(13623))).wrapping_add(c(1 << 13)).shr(14);
    let t7a = d(1).wrapping_mul(c(16069)).wrapping_add(d(7).wrapping_mul(c(3196))).wrapping_add(c(1 << 13)).shr(14);

    let t0 = t0a.wrapping_add(t3a);
    let t1 = t1a.wrapping_add(t2a);
    let t2 = t1a.wrapping_sub(t2a);
    let t3 = t0a.wrapping_sub(t3a);
    let t4 = t4a.wrapping_add(t5a);
    let t5a = t4a.wrapping_sub(t5a);
    let t7 = t7a.wrapping_add(t6a);
    let t6a = t7a.wrapping_sub(t6a);

    let t5 = t6a.wrapping_sub(t5a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let t6 = t6a.wrapping_add(t5a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);

    out[0] = P::coef_from_i64(P::coef_trunc(t0.wrapping_add(t7).to_i64()));
    out[1] = P::coef_from_i64(P::coef_trunc(t1.wrapping_add(t6).to_i64()));
    out[2] = P::coef_from_i64(P::coef_trunc(t2.wrapping_add(t5).to_i64()));
    out[3] = P::coef_from_i64(P::coef_trunc(t3.wrapping_add(t4).to_i64()));
    out[4] = P::coef_from_i64(P::coef_trunc(t3.wrapping_sub(t4).to_i64()));
    out[5] = P::coef_from_i64(P::coef_trunc(t2.wrapping_sub(t5).to_i64()));
    out[6] = P::coef_from_i64(P::coef_trunc(t1.wrapping_sub(t6).to_i64()));
    out[7] = P::coef_from_i64(P::coef_trunc(t0.wrapping_sub(t7).to_i64()));
}

fn iadst8_1d<P: Pixel>(inp: &[P::Coef], stride: usize, out: &mut [P::Coef], _pass: i32) {
    let d = |x: usize| P::Dct::from_i64(P::coef_to_i64(inp[x * stride]));
    let c = P::Dct::from_i32;
    let t0a = c(16305).wrapping_mul(d(7)).wrapping_add(c(1606).wrapping_mul(d(0)));
    let t1a = c(1606).wrapping_mul(d(7)).wrapping_sub(c(16305).wrapping_mul(d(0)));
    let t2a = c(14449).wrapping_mul(d(5)).wrapping_add(c(7723).wrapping_mul(d(2)));
    let t3a = c(7723).wrapping_mul(d(5)).wrapping_sub(c(14449).wrapping_mul(d(2)));
    let t4a = c(10394).wrapping_mul(d(3)).wrapping_add(c(12665).wrapping_mul(d(4)));
    let t5a = c(12665).wrapping_mul(d(3)).wrapping_sub(c(10394).wrapping_mul(d(4)));
    let t6a = c(4756).wrapping_mul(d(1)).wrapping_add(c(15679).wrapping_mul(d(6)));
    let t7a = c(15679).wrapping_mul(d(1)).wrapping_sub(c(4756).wrapping_mul(d(6)));

    let t0 = t0a.wrapping_add(t4a).wrapping_add(c(1 << 13)).shr(14);
    let t1 = t1a.wrapping_add(t5a).wrapping_add(c(1 << 13)).shr(14);
    let t2 = t2a.wrapping_add(t6a).wrapping_add(c(1 << 13)).shr(14);
    let t3 = t3a.wrapping_add(t7a).wrapping_add(c(1 << 13)).shr(14);
    let t4 = t0a.wrapping_sub(t4a).wrapping_add(c(1 << 13)).shr(14);
    let t5 = t1a.wrapping_sub(t5a).wrapping_add(c(1 << 13)).shr(14);
    let t6 = t2a.wrapping_sub(t6a).wrapping_add(c(1 << 13)).shr(14);
    let t7 = t3a.wrapping_sub(t7a).wrapping_add(c(1 << 13)).shr(14);

    let t4a = c(15137).wrapping_mul(t4).wrapping_add(c(6270).wrapping_mul(t5));
    let t5a = c(6270).wrapping_mul(t4).wrapping_sub(c(15137).wrapping_mul(t5));
    let t6a = c(15137).wrapping_mul(t7).wrapping_sub(c(6270).wrapping_mul(t6));
    let t7a = c(6270).wrapping_mul(t7).wrapping_add(c(15137).wrapping_mul(t6));

    out[0] = P::coef_from_i64(P::coef_trunc(t0.wrapping_add(t2).to_i64()));
    out[7] = P::coef_from_i64(P::coef_trunc(t1.wrapping_add(t3).wrapping_neg().to_i64()));
    let t2 = t0.wrapping_sub(t2);
    let t3 = t1.wrapping_sub(t3);

    out[1] = P::coef_from_i64(P::coef_trunc(
        c(1 << 13).wrapping_add(t4a).wrapping_add(t6a).shr(14).wrapping_neg().to_i64(),
    ));
    out[6] = P::coef_from_i64(P::coef_trunc(
        c(1 << 13).wrapping_add(t5a).wrapping_add(t7a).shr(14).to_i64(),
    ));
    let t6 = c(1 << 13).wrapping_add(t4a).wrapping_sub(t6a).shr(14);
    let t7 = c(1 << 13).wrapping_add(t5a).wrapping_sub(t7a).shr(14);

    out[3] = P::coef_from_i64(P::coef_trunc(
        t2.wrapping_add(t3).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).wrapping_neg().to_i64(),
    ));
    out[4] = P::coef_from_i64(P::coef_trunc(
        t2.wrapping_sub(t3).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[2] = P::coef_from_i64(P::coef_trunc(
        t6.wrapping_add(t7).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[5] = P::coef_from_i64(P::coef_trunc(
        t6.wrapping_sub(t7).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).wrapping_neg().to_i64(),
    ));
}

fn idct16_1d<P: Pixel>(inp: &[P::Coef], stride: usize, out: &mut [P::Coef], _pass: i32) {
    let d = |x: usize| P::Dct::from_i64(P::coef_to_i64(inp[x * stride]));
    let c = P::Dct::from_i32;
    let mut t0a = d(0).wrapping_add(d(8)).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let mut t1a = d(0).wrapping_sub(d(8)).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let mut t2a = d(4).wrapping_mul(c(6270)).wrapping_sub(d(12).wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    let mut t3a = d(4).wrapping_mul(c(15137)).wrapping_add(d(12).wrapping_mul(c(6270))).wrapping_add(c(1 << 13)).shr(14);
    let t4a = d(2).wrapping_mul(c(3196)).wrapping_sub(d(14).wrapping_mul(c(16069))).wrapping_add(c(1 << 13)).shr(14);
    let t7a = d(2).wrapping_mul(c(16069)).wrapping_add(d(14).wrapping_mul(c(3196))).wrapping_add(c(1 << 13)).shr(14);
    let mut t5a = d(10).wrapping_mul(c(13623)).wrapping_sub(d(6).wrapping_mul(c(9102))).wrapping_add(c(1 << 13)).shr(14);
    let mut t6a = d(10).wrapping_mul(c(9102)).wrapping_add(d(6).wrapping_mul(c(13623))).wrapping_add(c(1 << 13)).shr(14);
    let mut t8a = d(1).wrapping_mul(c(1606)).wrapping_sub(d(15).wrapping_mul(c(16305))).wrapping_add(c(1 << 13)).shr(14);
    let mut t15a = d(1).wrapping_mul(c(16305)).wrapping_add(d(15).wrapping_mul(c(1606))).wrapping_add(c(1 << 13)).shr(14);
    let mut t9a = d(9).wrapping_mul(c(12665)).wrapping_sub(d(7).wrapping_mul(c(10394))).wrapping_add(c(1 << 13)).shr(14);
    let mut t14a = d(9).wrapping_mul(c(10394)).wrapping_add(d(7).wrapping_mul(c(12665))).wrapping_add(c(1 << 13)).shr(14);
    let mut t10a = d(5).wrapping_mul(c(7723)).wrapping_sub(d(11).wrapping_mul(c(14449))).wrapping_add(c(1 << 13)).shr(14);
    let mut t13a = d(5).wrapping_mul(c(14449)).wrapping_add(d(11).wrapping_mul(c(7723))).wrapping_add(c(1 << 13)).shr(14);
    let mut t11a = d(13).wrapping_mul(c(15679)).wrapping_sub(d(3).wrapping_mul(c(4756))).wrapping_add(c(1 << 13)).shr(14);
    let mut t12a = d(13).wrapping_mul(c(4756)).wrapping_add(d(3).wrapping_mul(c(15679))).wrapping_add(c(1 << 13)).shr(14);

    let t0 = t0a.wrapping_add(t3a);
    let t1 = t1a.wrapping_add(t2a);
    let t2 = t1a.wrapping_sub(t2a);
    let t3 = t0a.wrapping_sub(t3a);
    let mut t4 = t4a.wrapping_add(t5a);
    let mut t5 = t4a.wrapping_sub(t5a);
    let mut t6 = t7a.wrapping_sub(t6a);
    let mut t7 = t7a.wrapping_add(t6a);
    let t8 = t8a.wrapping_add(t9a);
    let mut t9 = t8a.wrapping_sub(t9a);
    let mut t10 = t11a.wrapping_sub(t10a);
    let mut t11 = t11a.wrapping_add(t10a);
    let mut t12 = t12a.wrapping_add(t13a);
    let mut t13 = t12a.wrapping_sub(t13a);
    let mut t14 = t15a.wrapping_sub(t14a);
    let t15 = t15a.wrapping_add(t14a);

    t5a = t6.wrapping_sub(t5).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t6a = t6.wrapping_add(t5).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t9a = t14.wrapping_mul(c(6270)).wrapping_sub(t9.wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    t14a = t14.wrapping_mul(c(15137)).wrapping_add(t9.wrapping_mul(c(6270))).wrapping_add(c(1 << 13)).shr(14);
    t10a = t13.wrapping_mul(c(15137)).wrapping_add(t10.wrapping_mul(c(6270))).wrapping_neg().wrapping_add(c(1 << 13)).shr(14);
    t13a = t13.wrapping_mul(c(6270)).wrapping_sub(t10.wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);

    t0a = t0.wrapping_add(t7);
    t1a = t1.wrapping_add(t6a);
    t2a = t2.wrapping_add(t5a);
    t3a = t3.wrapping_add(t4);
    t4 = t3.wrapping_sub(t4);
    t5 = t2.wrapping_sub(t5a);
    t6 = t1.wrapping_sub(t6a);
    t7 = t0.wrapping_sub(t7);
    t8a = t8.wrapping_add(t11);
    t9 = t9a.wrapping_add(t10a);
    t10 = t9a.wrapping_sub(t10a);
    t11a = t8.wrapping_sub(t11);
    t12a = t15.wrapping_sub(t12);
    t13 = t14a.wrapping_sub(t13a);
    t14 = t14a.wrapping_add(t13a);
    t15a = t15.wrapping_add(t12);

    t10a = t13.wrapping_sub(t10).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t13a = t13.wrapping_add(t10).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t11 = t12a.wrapping_sub(t11a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t12 = t12a.wrapping_add(t11a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);

    out[0] = P::coef_from_i64(P::coef_trunc(t0a.wrapping_add(t15a).to_i64()));
    out[1] = P::coef_from_i64(P::coef_trunc(t1a.wrapping_add(t14).to_i64()));
    out[2] = P::coef_from_i64(P::coef_trunc(t2a.wrapping_add(t13a).to_i64()));
    out[3] = P::coef_from_i64(P::coef_trunc(t3a.wrapping_add(t12).to_i64()));
    out[4] = P::coef_from_i64(P::coef_trunc(t4.wrapping_add(t11).to_i64()));
    out[5] = P::coef_from_i64(P::coef_trunc(t5.wrapping_add(t10a).to_i64()));
    out[6] = P::coef_from_i64(P::coef_trunc(t6.wrapping_add(t9).to_i64()));
    out[7] = P::coef_from_i64(P::coef_trunc(t7.wrapping_add(t8a).to_i64()));
    out[8] = P::coef_from_i64(P::coef_trunc(t7.wrapping_sub(t8a).to_i64()));
    out[9] = P::coef_from_i64(P::coef_trunc(t6.wrapping_sub(t9).to_i64()));
    out[10] = P::coef_from_i64(P::coef_trunc(t5.wrapping_sub(t10a).to_i64()));
    out[11] = P::coef_from_i64(P::coef_trunc(t4.wrapping_sub(t11).to_i64()));
    out[12] = P::coef_from_i64(P::coef_trunc(t3a.wrapping_sub(t12).to_i64()));
    out[13] = P::coef_from_i64(P::coef_trunc(t2a.wrapping_sub(t13a).to_i64()));
    out[14] = P::coef_from_i64(P::coef_trunc(t1a.wrapping_sub(t14).to_i64()));
    out[15] = P::coef_from_i64(P::coef_trunc(t0a.wrapping_sub(t15a).to_i64()));
}

fn iadst16_1d<P: Pixel>(inp: &[P::Coef], stride: usize, out: &mut [P::Coef], _pass: i32) {
    let d = |x: usize| P::Dct::from_i64(P::coef_to_i64(inp[x * stride]));
    let c = P::Dct::from_i32;
    let mut t0 = d(15).wrapping_mul(c(16364)).wrapping_add(d(0).wrapping_mul(c(804)));
    let mut t1 = d(15).wrapping_mul(c(804)).wrapping_sub(d(0).wrapping_mul(c(16364)));
    let mut t2 = d(13).wrapping_mul(c(15893)).wrapping_add(d(2).wrapping_mul(c(3981)));
    let mut t3 = d(13).wrapping_mul(c(3981)).wrapping_sub(d(2).wrapping_mul(c(15893)));
    let mut t4 = d(11).wrapping_mul(c(14811)).wrapping_add(d(4).wrapping_mul(c(7005)));
    let mut t5 = d(11).wrapping_mul(c(7005)).wrapping_sub(d(4).wrapping_mul(c(14811)));
    let mut t6 = d(9).wrapping_mul(c(13160)).wrapping_add(d(6).wrapping_mul(c(9760)));
    let mut t7 = d(9).wrapping_mul(c(9760)).wrapping_sub(d(6).wrapping_mul(c(13160)));
    let mut t8 = d(7).wrapping_mul(c(11003)).wrapping_add(d(8).wrapping_mul(c(12140)));
    let mut t9 = d(7).wrapping_mul(c(12140)).wrapping_sub(d(8).wrapping_mul(c(11003)));
    let mut t10 = d(5).wrapping_mul(c(8423)).wrapping_add(d(10).wrapping_mul(c(14053)));
    let mut t11 = d(5).wrapping_mul(c(14053)).wrapping_sub(d(10).wrapping_mul(c(8423)));
    let mut t12 = d(3).wrapping_mul(c(5520)).wrapping_add(d(12).wrapping_mul(c(15426)));
    let mut t13 = d(3).wrapping_mul(c(15426)).wrapping_sub(d(12).wrapping_mul(c(5520)));
    let mut t14 = d(1).wrapping_mul(c(2404)).wrapping_add(d(14).wrapping_mul(c(16207)));
    let mut t15 = d(1).wrapping_mul(c(16207)).wrapping_sub(d(14).wrapping_mul(c(2404)));

    let t0a = c(1 << 13).wrapping_add(t0).wrapping_add(t8).shr(14);
    let t1a = c(1 << 13).wrapping_add(t1).wrapping_add(t9).shr(14);
    let t2a = c(1 << 13).wrapping_add(t2).wrapping_add(t10).shr(14);
    let t3a = c(1 << 13).wrapping_add(t3).wrapping_add(t11).shr(14);
    let mut t4a = c(1 << 13).wrapping_add(t4).wrapping_add(t12).shr(14);
    let mut t5a = c(1 << 13).wrapping_add(t5).wrapping_add(t13).shr(14);
    let mut t6a = c(1 << 13).wrapping_add(t6).wrapping_add(t14).shr(14);
    let mut t7a = c(1 << 13).wrapping_add(t7).wrapping_add(t15).shr(14);
    let mut t8a = c(1 << 13).wrapping_add(t0).wrapping_sub(t8).shr(14);
    let mut t9a = c(1 << 13).wrapping_add(t1).wrapping_sub(t9).shr(14);
    let mut t10a = c(1 << 13).wrapping_add(t2).wrapping_sub(t10).shr(14);
    let mut t11a = c(1 << 13).wrapping_add(t3).wrapping_sub(t11).shr(14);
    let mut t12a = c(1 << 13).wrapping_add(t4).wrapping_sub(t12).shr(14);
    let mut t13a = c(1 << 13).wrapping_add(t5).wrapping_sub(t13).shr(14);
    let mut t14a = c(1 << 13).wrapping_add(t6).wrapping_sub(t14).shr(14);
    let mut t15a = c(1 << 13).wrapping_add(t7).wrapping_sub(t15).shr(14);

    t8 = t8a.wrapping_mul(c(16069)).wrapping_add(t9a.wrapping_mul(c(3196)));
    t9 = t8a.wrapping_mul(c(3196)).wrapping_sub(t9a.wrapping_mul(c(16069)));
    t10 = t10a.wrapping_mul(c(9102)).wrapping_add(t11a.wrapping_mul(c(13623)));
    t11 = t10a.wrapping_mul(c(13623)).wrapping_sub(t11a.wrapping_mul(c(9102)));
    t12 = t13a.wrapping_mul(c(16069)).wrapping_sub(t12a.wrapping_mul(c(3196)));
    t13 = t13a.wrapping_mul(c(3196)).wrapping_add(t12a.wrapping_mul(c(16069)));
    t14 = t15a.wrapping_mul(c(9102)).wrapping_sub(t14a.wrapping_mul(c(13623)));
    t15 = t15a.wrapping_mul(c(13623)).wrapping_add(t14a.wrapping_mul(c(9102)));

    t0 = t0a.wrapping_add(t4a);
    t1 = t1a.wrapping_add(t5a);
    t2 = t2a.wrapping_add(t6a);
    t3 = t3a.wrapping_add(t7a);
    t4 = t0a.wrapping_sub(t4a);
    t5 = t1a.wrapping_sub(t5a);
    t6 = t2a.wrapping_sub(t6a);
    t7 = t3a.wrapping_sub(t7a);
    t8a = c(1 << 13).wrapping_add(t8).wrapping_add(t12).shr(14);
    t9a = c(1 << 13).wrapping_add(t9).wrapping_add(t13).shr(14);
    t10a = c(1 << 13).wrapping_add(t10).wrapping_add(t14).shr(14);
    t11a = c(1 << 13).wrapping_add(t11).wrapping_add(t15).shr(14);
    t12a = c(1 << 13).wrapping_add(t8).wrapping_sub(t12).shr(14);
    t13a = c(1 << 13).wrapping_add(t9).wrapping_sub(t13).shr(14);
    t14a = c(1 << 13).wrapping_add(t10).wrapping_sub(t14).shr(14);
    t15a = c(1 << 13).wrapping_add(t11).wrapping_sub(t15).shr(14);

    t4a = t4.wrapping_mul(c(15137)).wrapping_add(t5.wrapping_mul(c(6270)));
    t5a = t4.wrapping_mul(c(6270)).wrapping_sub(t5.wrapping_mul(c(15137)));
    t6a = t7.wrapping_mul(c(15137)).wrapping_sub(t6.wrapping_mul(c(6270)));
    t7a = t7.wrapping_mul(c(6270)).wrapping_add(t6.wrapping_mul(c(15137)));
    t12 = t12a.wrapping_mul(c(15137)).wrapping_add(t13a.wrapping_mul(c(6270)));
    t13 = t12a.wrapping_mul(c(6270)).wrapping_sub(t13a.wrapping_mul(c(15137)));
    t14 = t15a.wrapping_mul(c(15137)).wrapping_sub(t14a.wrapping_mul(c(6270)));
    t15 = t15a.wrapping_mul(c(6270)).wrapping_add(t14a.wrapping_mul(c(15137)));

    out[0] = P::coef_from_i64(P::coef_trunc(t0.wrapping_add(t2).to_i64()));
    out[15] = P::coef_from_i64(P::coef_trunc(t1.wrapping_add(t3).wrapping_neg().to_i64()));
    let t2a = t0.wrapping_sub(t2);
    let t3a = t1.wrapping_sub(t3);
    out[3] = P::coef_from_i64(P::coef_trunc(
        c(1 << 13).wrapping_add(t4a).wrapping_add(t6a).shr(14).wrapping_neg().to_i64(),
    ));
    out[12] = P::coef_from_i64(P::coef_trunc(
        c(1 << 13).wrapping_add(t5a).wrapping_add(t7a).shr(14).to_i64(),
    ));
    let t6 = c(1 << 13).wrapping_add(t4a).wrapping_sub(t6a).shr(14);
    let t7 = c(1 << 13).wrapping_add(t5a).wrapping_sub(t7a).shr(14);
    out[1] = P::coef_from_i64(P::coef_trunc(t8a.wrapping_add(t10a).wrapping_neg().to_i64()));
    out[14] = P::coef_from_i64(P::coef_trunc(t9a.wrapping_add(t11a).to_i64()));
    let t10 = t8a.wrapping_sub(t10a);
    let t11 = t9a.wrapping_sub(t11a);
    out[2] = P::coef_from_i64(P::coef_trunc(
        c(1 << 13).wrapping_add(t12).wrapping_add(t14).shr(14).to_i64(),
    ));
    out[13] = P::coef_from_i64(P::coef_trunc(
        c(1 << 13).wrapping_add(t13).wrapping_add(t15).shr(14).wrapping_neg().to_i64(),
    ));
    let t14a = c(1 << 13).wrapping_add(t12).wrapping_sub(t14).shr(14);
    let t15a = c(1 << 13).wrapping_add(t13).wrapping_sub(t15).shr(14);

    out[7] = P::coef_from_i64(P::coef_trunc(
        t2a.wrapping_add(t3a).wrapping_mul(c(11585)).wrapping_neg().wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[8] = P::coef_from_i64(P::coef_trunc(
        t2a.wrapping_sub(t3a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[4] = P::coef_from_i64(P::coef_trunc(
        t7.wrapping_add(t6).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[11] = P::coef_from_i64(P::coef_trunc(
        t7.wrapping_sub(t6).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[6] = P::coef_from_i64(P::coef_trunc(
        t11.wrapping_add(t10).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[9] = P::coef_from_i64(P::coef_trunc(
        t11.wrapping_sub(t10).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[5] = P::coef_from_i64(P::coef_trunc(
        t14a.wrapping_add(t15a).wrapping_mul(c(11585)).wrapping_neg().wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
    out[10] = P::coef_from_i64(P::coef_trunc(
        t14a.wrapping_sub(t15a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14).to_i64(),
    ));
}

fn idct32_1d<P: Pixel>(inp: &[P::Coef], stride: usize, out: &mut [P::Coef], _pass: i32) {
    let d = |x: usize| P::Dct::from_i64(P::coef_to_i64(inp[x * stride]));
    let c = P::Dct::from_i32;
    let mut t0a = d(0).wrapping_add(d(16)).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let mut t1a = d(0).wrapping_sub(d(16)).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let mut t2a = d(8).wrapping_mul(c(6270)).wrapping_sub(d(24).wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    let mut t3a = d(8).wrapping_mul(c(15137)).wrapping_add(d(24).wrapping_mul(c(6270))).wrapping_add(c(1 << 13)).shr(14);
    let mut t4a = d(4).wrapping_mul(c(3196)).wrapping_sub(d(28).wrapping_mul(c(16069))).wrapping_add(c(1 << 13)).shr(14);
    let mut t7a = d(4).wrapping_mul(c(16069)).wrapping_add(d(28).wrapping_mul(c(3196))).wrapping_add(c(1 << 13)).shr(14);
    let mut t5a = d(20).wrapping_mul(c(13623)).wrapping_sub(d(12).wrapping_mul(c(9102))).wrapping_add(c(1 << 13)).shr(14);
    let mut t6a = d(20).wrapping_mul(c(9102)).wrapping_add(d(12).wrapping_mul(c(13623))).wrapping_add(c(1 << 13)).shr(14);
    let mut t8a = d(2).wrapping_mul(c(1606)).wrapping_sub(d(30).wrapping_mul(c(16305))).wrapping_add(c(1 << 13)).shr(14);
    let mut t15a = d(2).wrapping_mul(c(16305)).wrapping_add(d(30).wrapping_mul(c(1606))).wrapping_add(c(1 << 13)).shr(14);
    let mut t9a = d(18).wrapping_mul(c(12665)).wrapping_sub(d(14).wrapping_mul(c(10394))).wrapping_add(c(1 << 13)).shr(14);
    let mut t14a = d(18).wrapping_mul(c(10394)).wrapping_add(d(14).wrapping_mul(c(12665))).wrapping_add(c(1 << 13)).shr(14);
    let mut t10a = d(10).wrapping_mul(c(7723)).wrapping_sub(d(22).wrapping_mul(c(14449))).wrapping_add(c(1 << 13)).shr(14);
    let mut t13a = d(10).wrapping_mul(c(14449)).wrapping_add(d(22).wrapping_mul(c(7723))).wrapping_add(c(1 << 13)).shr(14);
    let mut t11a = d(26).wrapping_mul(c(15679)).wrapping_sub(d(6).wrapping_mul(c(4756))).wrapping_add(c(1 << 13)).shr(14);
    let mut t12a = d(26).wrapping_mul(c(4756)).wrapping_add(d(6).wrapping_mul(c(15679))).wrapping_add(c(1 << 13)).shr(14);
    let mut t16a = d(1).wrapping_mul(c(804)).wrapping_sub(d(31).wrapping_mul(c(16364))).wrapping_add(c(1 << 13)).shr(14);
    let mut t31a = d(1).wrapping_mul(c(16364)).wrapping_add(d(31).wrapping_mul(c(804))).wrapping_add(c(1 << 13)).shr(14);
    let mut t17a = d(17).wrapping_mul(c(12140)).wrapping_sub(d(15).wrapping_mul(c(11003))).wrapping_add(c(1 << 13)).shr(14);
    let mut t30a = d(17).wrapping_mul(c(11003)).wrapping_add(d(15).wrapping_mul(c(12140))).wrapping_add(c(1 << 13)).shr(14);
    let mut t18a = d(9).wrapping_mul(c(7005)).wrapping_sub(d(23).wrapping_mul(c(14811))).wrapping_add(c(1 << 13)).shr(14);
    let mut t29a = d(9).wrapping_mul(c(14811)).wrapping_add(d(23).wrapping_mul(c(7005))).wrapping_add(c(1 << 13)).shr(14);
    let mut t19a = d(25).wrapping_mul(c(15426)).wrapping_sub(d(7).wrapping_mul(c(5520))).wrapping_add(c(1 << 13)).shr(14);
    let mut t28a = d(25).wrapping_mul(c(5520)).wrapping_add(d(7).wrapping_mul(c(15426))).wrapping_add(c(1 << 13)).shr(14);
    let mut t20a = d(5).wrapping_mul(c(3981)).wrapping_sub(d(27).wrapping_mul(c(15893))).wrapping_add(c(1 << 13)).shr(14);
    let mut t27a = d(5).wrapping_mul(c(15893)).wrapping_add(d(27).wrapping_mul(c(3981))).wrapping_add(c(1 << 13)).shr(14);
    let mut t21a = d(21).wrapping_mul(c(14053)).wrapping_sub(d(11).wrapping_mul(c(8423))).wrapping_add(c(1 << 13)).shr(14);
    let mut t26a = d(21).wrapping_mul(c(8423)).wrapping_add(d(11).wrapping_mul(c(14053))).wrapping_add(c(1 << 13)).shr(14);
    let mut t22a = d(13).wrapping_mul(c(9760)).wrapping_sub(d(19).wrapping_mul(c(13160))).wrapping_add(c(1 << 13)).shr(14);
    let mut t25a = d(13).wrapping_mul(c(13160)).wrapping_add(d(19).wrapping_mul(c(9760))).wrapping_add(c(1 << 13)).shr(14);
    let mut t23a = d(29).wrapping_mul(c(16207)).wrapping_sub(d(3).wrapping_mul(c(2404))).wrapping_add(c(1 << 13)).shr(14);
    let mut t24a = d(29).wrapping_mul(c(2404)).wrapping_add(d(3).wrapping_mul(c(16207))).wrapping_add(c(1 << 13)).shr(14);

    let mut t0 = t0a.wrapping_add(t3a);
    let mut t1 = t1a.wrapping_add(t2a);
    let mut t2 = t1a.wrapping_sub(t2a);
    let mut t3 = t0a.wrapping_sub(t3a);
    let mut t4 = t4a.wrapping_add(t5a);
    let mut t5 = t4a.wrapping_sub(t5a);
    let mut t6 = t7a.wrapping_sub(t6a);
    let mut t7 = t7a.wrapping_add(t6a);
    let mut t8 = t8a.wrapping_add(t9a);
    let mut t9 = t8a.wrapping_sub(t9a);
    let mut t10 = t11a.wrapping_sub(t10a);
    let mut t11 = t11a.wrapping_add(t10a);
    let mut t12 = t12a.wrapping_add(t13a);
    let mut t13 = t12a.wrapping_sub(t13a);
    let mut t14 = t15a.wrapping_sub(t14a);
    let mut t15 = t15a.wrapping_add(t14a);
    let mut t16 = t16a.wrapping_add(t17a);
    let mut t17 = t16a.wrapping_sub(t17a);
    let mut t18 = t19a.wrapping_sub(t18a);
    let mut t19 = t19a.wrapping_add(t18a);
    let mut t20 = t20a.wrapping_add(t21a);
    let mut t21 = t20a.wrapping_sub(t21a);
    let mut t22 = t23a.wrapping_sub(t22a);
    let mut t23 = t23a.wrapping_add(t22a);
    let mut t24 = t24a.wrapping_add(t25a);
    let mut t25 = t24a.wrapping_sub(t25a);
    let mut t26 = t27a.wrapping_sub(t26a);
    let mut t27 = t27a.wrapping_add(t26a);
    let mut t28 = t28a.wrapping_add(t29a);
    let mut t29 = t28a.wrapping_sub(t29a);
    let mut t30 = t31a.wrapping_sub(t30a);
    let mut t31 = t31a.wrapping_add(t30a);

    t5a = t6.wrapping_sub(t5).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t6a = t6.wrapping_add(t5).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t9a = t14.wrapping_mul(c(6270)).wrapping_sub(t9.wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    t14a = t14.wrapping_mul(c(15137)).wrapping_add(t9.wrapping_mul(c(6270))).wrapping_add(c(1 << 13)).shr(14);
    t10a = t13.wrapping_mul(c(15137)).wrapping_add(t10.wrapping_mul(c(6270))).wrapping_neg().wrapping_add(c(1 << 13)).shr(14);
    t13a = t13.wrapping_mul(c(6270)).wrapping_sub(t10.wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    t17a = t30.wrapping_mul(c(3196)).wrapping_sub(t17.wrapping_mul(c(16069))).wrapping_add(c(1 << 13)).shr(14);
    t30a = t30.wrapping_mul(c(16069)).wrapping_add(t17.wrapping_mul(c(3196))).wrapping_add(c(1 << 13)).shr(14);
    t18a = t29.wrapping_mul(c(16069)).wrapping_add(t18.wrapping_mul(c(3196))).wrapping_neg().wrapping_add(c(1 << 13)).shr(14);
    t29a = t29.wrapping_mul(c(3196)).wrapping_sub(t18.wrapping_mul(c(16069))).wrapping_add(c(1 << 13)).shr(14);
    t21a = t26.wrapping_mul(c(13623)).wrapping_sub(t21.wrapping_mul(c(9102))).wrapping_add(c(1 << 13)).shr(14);
    t26a = t26.wrapping_mul(c(9102)).wrapping_add(t21.wrapping_mul(c(13623))).wrapping_add(c(1 << 13)).shr(14);
    t22a = t25.wrapping_mul(c(9102)).wrapping_add(t22.wrapping_mul(c(13623))).wrapping_neg().wrapping_add(c(1 << 13)).shr(14);
    t25a = t25.wrapping_mul(c(13623)).wrapping_sub(t22.wrapping_mul(c(9102))).wrapping_add(c(1 << 13)).shr(14);

    t0a = t0.wrapping_add(t7);
    t1a = t1.wrapping_add(t6a);
    t2a = t2.wrapping_add(t5a);
    t3a = t3.wrapping_add(t4);
    t4a = t3.wrapping_sub(t4);
    t5 = t2.wrapping_sub(t5a);
    t6 = t1.wrapping_sub(t6a);
    t7a = t0.wrapping_sub(t7);
    t8a = t8.wrapping_add(t11);
    t9 = t9a.wrapping_add(t10a);
    t10 = t9a.wrapping_sub(t10a);
    t11a = t8.wrapping_sub(t11);
    t12a = t15.wrapping_sub(t12);
    t13 = t14a.wrapping_sub(t13a);
    t14 = t14a.wrapping_add(t13a);
    t15a = t15.wrapping_add(t12);
    t16a = t16.wrapping_add(t19);
    t17 = t17a.wrapping_add(t18a);
    t18 = t17a.wrapping_sub(t18a);
    t19a = t16.wrapping_sub(t19);
    t20a = t23.wrapping_sub(t20);
    t21 = t22a.wrapping_sub(t21a);
    t22 = t22a.wrapping_add(t21a);
    t23a = t23.wrapping_add(t20);
    t24a = t24.wrapping_add(t27);
    t25 = t25a.wrapping_add(t26a);
    t26 = t25a.wrapping_sub(t26a);
    t27a = t24.wrapping_sub(t27);
    t28a = t31.wrapping_sub(t28);
    t29 = t30a.wrapping_sub(t29a);
    t30 = t30a.wrapping_add(t29a);
    t31a = t31.wrapping_add(t28);

    t10a = t13.wrapping_sub(t10).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t13a = t13.wrapping_add(t10).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t11 = t12a.wrapping_sub(t11a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t12 = t12a.wrapping_add(t11a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t18a = t29.wrapping_mul(c(6270)).wrapping_sub(t18.wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    t29a = t29.wrapping_mul(c(15137)).wrapping_add(t18.wrapping_mul(c(6270))).wrapping_add(c(1 << 13)).shr(14);
    t19 = t28a.wrapping_mul(c(6270)).wrapping_sub(t19a.wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    t28 = t28a.wrapping_mul(c(15137)).wrapping_add(t19a.wrapping_mul(c(6270))).wrapping_add(c(1 << 13)).shr(14);
    t20 = t27a.wrapping_mul(c(15137)).wrapping_add(t20a.wrapping_mul(c(6270))).wrapping_neg().wrapping_add(c(1 << 13)).shr(14);
    t27 = t27a.wrapping_mul(c(6270)).wrapping_sub(t20a.wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);
    t21a = t26.wrapping_mul(c(15137)).wrapping_add(t21.wrapping_mul(c(6270))).wrapping_neg().wrapping_add(c(1 << 13)).shr(14);
    t26a = t26.wrapping_mul(c(6270)).wrapping_sub(t21.wrapping_mul(c(15137))).wrapping_add(c(1 << 13)).shr(14);

    t0 = t0a.wrapping_add(t15a);
    t1 = t1a.wrapping_add(t14);
    t2 = t2a.wrapping_add(t13a);
    t3 = t3a.wrapping_add(t12);
    t4 = t4a.wrapping_add(t11);
    t5a = t5.wrapping_add(t10a);
    t6a = t6.wrapping_add(t9);
    t7 = t7a.wrapping_add(t8a);
    t8 = t7a.wrapping_sub(t8a);
    t9a = t6.wrapping_sub(t9);
    t10 = t5.wrapping_sub(t10a);
    t11a = t4a.wrapping_sub(t11);
    t12a = t3a.wrapping_sub(t12);
    t13 = t2a.wrapping_sub(t13a);
    t14a = t1a.wrapping_sub(t14);
    t15 = t0a.wrapping_sub(t15a);
    t16 = t16a.wrapping_add(t23a);
    t17a = t17.wrapping_add(t22);
    t18 = t18a.wrapping_add(t21a);
    t19a = t19.wrapping_add(t20);
    t20a = t19.wrapping_sub(t20);
    t21 = t18a.wrapping_sub(t21a);
    t22a = t17.wrapping_sub(t22);
    t23 = t16a.wrapping_sub(t23a);
    t24 = t31a.wrapping_sub(t24a);
    t25a = t30.wrapping_sub(t25);
    t26 = t29a.wrapping_sub(t26a);
    t27a = t28.wrapping_sub(t27);
    t28a = t28.wrapping_add(t27);
    t29 = t29a.wrapping_add(t26a);
    t30a = t30.wrapping_add(t25);
    t31 = t31a.wrapping_add(t24a);

    t20 = t27a.wrapping_sub(t20a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t27 = t27a.wrapping_add(t20a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t21a = t26.wrapping_sub(t21).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t26a = t26.wrapping_add(t21).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t22 = t25a.wrapping_sub(t22a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t25 = t25a.wrapping_add(t22a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t23a = t24.wrapping_sub(t23).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    t24a = t24.wrapping_add(t23).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);

    out[0] = P::coef_from_i64(P::coef_trunc(t0.wrapping_add(t31).to_i64()));
    out[1] = P::coef_from_i64(P::coef_trunc(t1.wrapping_add(t30a).to_i64()));
    out[2] = P::coef_from_i64(P::coef_trunc(t2.wrapping_add(t29).to_i64()));
    out[3] = P::coef_from_i64(P::coef_trunc(t3.wrapping_add(t28a).to_i64()));
    out[4] = P::coef_from_i64(P::coef_trunc(t4.wrapping_add(t27).to_i64()));
    out[5] = P::coef_from_i64(P::coef_trunc(t5a.wrapping_add(t26a).to_i64()));
    out[6] = P::coef_from_i64(P::coef_trunc(t6a.wrapping_add(t25).to_i64()));
    out[7] = P::coef_from_i64(P::coef_trunc(t7.wrapping_add(t24a).to_i64()));
    out[8] = P::coef_from_i64(P::coef_trunc(t8.wrapping_add(t23a).to_i64()));
    out[9] = P::coef_from_i64(P::coef_trunc(t9a.wrapping_add(t22).to_i64()));
    out[10] = P::coef_from_i64(P::coef_trunc(t10.wrapping_add(t21a).to_i64()));
    out[11] = P::coef_from_i64(P::coef_trunc(t11a.wrapping_add(t20).to_i64()));
    out[12] = P::coef_from_i64(P::coef_trunc(t12a.wrapping_add(t19a).to_i64()));
    out[13] = P::coef_from_i64(P::coef_trunc(t13.wrapping_add(t18).to_i64()));
    out[14] = P::coef_from_i64(P::coef_trunc(t14a.wrapping_add(t17a).to_i64()));
    out[15] = P::coef_from_i64(P::coef_trunc(t15.wrapping_add(t16).to_i64()));
    out[16] = P::coef_from_i64(P::coef_trunc(t15.wrapping_sub(t16).to_i64()));
    out[17] = P::coef_from_i64(P::coef_trunc(t14a.wrapping_sub(t17a).to_i64()));
    out[18] = P::coef_from_i64(P::coef_trunc(t13.wrapping_sub(t18).to_i64()));
    out[19] = P::coef_from_i64(P::coef_trunc(t12a.wrapping_sub(t19a).to_i64()));
    out[20] = P::coef_from_i64(P::coef_trunc(t11a.wrapping_sub(t20).to_i64()));
    out[21] = P::coef_from_i64(P::coef_trunc(t10.wrapping_sub(t21a).to_i64()));
    out[22] = P::coef_from_i64(P::coef_trunc(t9a.wrapping_sub(t22).to_i64()));
    out[23] = P::coef_from_i64(P::coef_trunc(t8.wrapping_sub(t23a).to_i64()));
    out[24] = P::coef_from_i64(P::coef_trunc(t7.wrapping_sub(t24a).to_i64()));
    out[25] = P::coef_from_i64(P::coef_trunc(t6a.wrapping_sub(t25).to_i64()));
    out[26] = P::coef_from_i64(P::coef_trunc(t5a.wrapping_sub(t26a).to_i64()));
    out[27] = P::coef_from_i64(P::coef_trunc(t4.wrapping_sub(t27).to_i64()));
    out[28] = P::coef_from_i64(P::coef_trunc(t3.wrapping_sub(t28a).to_i64()));
    out[29] = P::coef_from_i64(P::coef_trunc(t2.wrapping_sub(t29).to_i64()));
    out[30] = P::coef_from_i64(P::coef_trunc(t1.wrapping_sub(t30a).to_i64()));
    out[31] = P::coef_from_i64(P::coef_trunc(t0.wrapping_sub(t31).to_i64()));
}

fn iwht4_1d<P: Pixel>(inp: &[P::Coef], stride: usize, out: &mut [P::Coef], pass: i32) {
    // The C uses plain `int` (not `dctint`) for the intermediates; `IN(x) >> 2`
    // is computed in `dctint` and then truncated to `int`.
    let rd = |x: usize| P::Dct::from_i64(P::coef_to_i64(inp[x * stride]));
    let (mut t0, mut t1, mut t2, mut t3);
    if pass == 0 {
        t0 = rd(0).shr(2).to_i64() as i32;
        t1 = rd(3).shr(2).to_i64() as i32;
        t2 = rd(1).shr(2).to_i64() as i32;
        t3 = rd(2).shr(2).to_i64() as i32;
    } else {
        t0 = rd(0).to_i64() as i32;
        t1 = rd(3).to_i64() as i32;
        t2 = rd(1).to_i64() as i32;
        t3 = rd(2).to_i64() as i32;
    }
    t0 = t0.wrapping_add(t2);
    t3 = t3.wrapping_sub(t1);
    let t4 = t0.wrapping_sub(t3) >> 1;
    t1 = t4.wrapping_sub(t1);
    t2 = t4.wrapping_sub(t2);
    t0 = t0.wrapping_sub(t1);
    t3 = t3.wrapping_add(t2);
    out[0] = P::coef_from_i64(i64::from(t0));
    out[1] = P::coef_from_i64(i64::from(t1));
    out[2] = P::coef_from_i64(i64::from(t2));
    out[3] = P::coef_from_i64(i64::from(t3));
}

/// `itxfm_wrapper(type_a, type_b, sz, bits, has_dconly)`.
#[allow(clippy::too_many_arguments)]
fn itxfm_add<P: Pixel>(
    dst: &mut [P],
    stride: isize,
    block: &mut [P::Coef],
    eob: i32,
    sz: usize,
    bits: u32,
    has_dconly: bool,
    ta: fn(&[P::Coef], usize, &mut [P::Coef], i32),
    tb: fn(&[P::Coef], usize, &mut [P::Coef], i32),
) {
    if has_dconly && eob == 1 {
        let b0 = P::Dct::from_i64(P::coef_to_i64(block[0]));
        let t = b0
            .wrapping_mul(P::Dct::from_i32(11585))
            .wrapping_add(P::Dct::from_i32(1 << 13))
            .shr(14)
            .wrapping_mul(P::Dct::from_i32(11585))
            .wrapping_add(P::Dct::from_i32(1 << 13))
            .shr(14);
        block[0] = P::coef_from_i64(0);
        for i in 0..sz {
            for j in 0..sz {
                let add = if bits != 0 {
                    t.wrapping_add(P::Dct::from_i32(1 << (bits - 1)))
                        .to_i64() as i32
                        >> bits
                } else {
                    t.to_i64() as i32
                };
                let off = dix::<P>(stride, i, j);
                dst[off] = P::clip(dst[off].to_i32().wrapping_add(add));
            }
        }
        return;
    }

    let mut tmp = vec![P::coef_from_i64(0); sz * sz];
    let mut out = vec![P::coef_from_i64(0); sz];
    for i in 0..sz {
        ta(&block[i..], sz, &mut tmp[i * sz..i * sz + sz], 0);
    }
    for c in block.iter_mut() {
        *c = P::coef_from_i64(0);
    }
    for i in 0..sz {
        tb(&tmp[i..], sz, &mut out, 1);
        for j in 0..sz {
            let oj = P::coef_to_i64(out[j]) as i32;
            let add = if bits != 0 {
                oj.wrapping_add(1 << (bits - 1)) >> bits
            } else {
                oj
            };
            let off = dix::<P>(stride, i, j);
            dst[off] = P::clip(dst[off].to_i32().wrapping_add(add));
        }
    }
}

// ---- C-named itxfm add-kernels (itxfm_wrap / itxfm_wrapper) ----

macro_rules! itxfm {
    ($name:ident, $sz:expr, $bits:expr, $dconly:expr, $ta:ident, $tb:ident) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, block: &mut [P::Coef], eob: i32) {
            itxfm_add::<P>(dst, stride, block, eob, $sz, $bits, $dconly, $ta::<P>, $tb::<P>);
        }
    };
}

itxfm!(idct_idct_4x4_add_c, 4, 4, true, idct4_1d, idct4_1d);
itxfm!(iadst_idct_4x4_add_c, 4, 4, false, iadst4_1d, idct4_1d);
itxfm!(idct_iadst_4x4_add_c, 4, 4, false, idct4_1d, iadst4_1d);
itxfm!(iadst_iadst_4x4_add_c, 4, 4, false, iadst4_1d, iadst4_1d);
itxfm!(idct_idct_8x8_add_c, 8, 5, true, idct8_1d, idct8_1d);
itxfm!(iadst_idct_8x8_add_c, 8, 5, false, iadst8_1d, idct8_1d);
itxfm!(idct_iadst_8x8_add_c, 8, 5, false, idct8_1d, iadst8_1d);
itxfm!(iadst_iadst_8x8_add_c, 8, 5, false, iadst8_1d, iadst8_1d);
itxfm!(idct_idct_16x16_add_c, 16, 6, true, idct16_1d, idct16_1d);
itxfm!(iadst_idct_16x16_add_c, 16, 6, false, iadst16_1d, idct16_1d);
itxfm!(idct_iadst_16x16_add_c, 16, 6, false, idct16_1d, iadst16_1d);
itxfm!(iadst_iadst_16x16_add_c, 16, 6, false, iadst16_1d, iadst16_1d);
itxfm!(idct_idct_32x32_add_c, 32, 6, true, idct32_1d, idct32_1d);
itxfm!(iwht_iwht_4x4_add_c, 4, 0, false, iwht4_1d, iwht4_1d);

// ============================================================================
// Loop filter (vp9dsp_template.c)
//
// The C `loop_filter(dst, E, I, H, stridea, strideb, wd)` takes a `pixel *dst`
// pointing at the edge's `q0` and reads `dst[strideb * -4 .. +7]`.  Here the
// public kernels take a `base: isize` = the **pixel** offset of `q0` in the
// `dst` slice (the slice must include the left/above context), mirroring the
// crate's `vp9lpf` module.  `stridea`/`strideb` are pixel strides.
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn loop_filter<P: Pixel>(
    dst: &mut [P],
    base: isize,
    e: i32,
    i: i32,
    h: i32,
    stridea: isize,
    strideb: isize,
    wd: usize,
) {
    let f = 1 << (P::BD - 8);
    let e = e << (P::BD - 8);
    let i = i << (P::BD - 8);
    let h = h << (P::BD - 8);
    for n in 0..8 {
        let o = base + n as isize * stridea;
        let ld = |k: isize| -> i32 {
            let idx = o + k * strideb;
            debug_assert!(idx >= 0);
            dst[idx as usize].to_i32()
        };
        let p3 = ld(-4);
        let p2 = ld(-3);
        let p1 = ld(-2);
        let p0 = ld(-1);
        let q0 = ld(0);
        let q1 = ld(1);
        let q2 = ld(2);
        let q3 = ld(3);

        let fm = (p3 - p2).abs() <= i
            && (p2 - p1).abs() <= i
            && (p1 - p0).abs() <= i
            && (q1 - q0).abs() <= i
            && (q2 - q1).abs() <= i
            && (q3 - q2).abs() <= i
            && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= e;
        if !fm {
            continue;
        }

        let mut flat8out = false;
        let mut flat8in = false;
        let mut p4 = 0;
        let mut p5 = 0;
        let mut p6 = 0;
        let mut p7 = 0;
        let mut q4 = 0;
        let mut q5 = 0;
        let mut q6 = 0;
        let mut q7 = 0;

        if wd >= 16 {
            p7 = ld(-8);
            p6 = ld(-7);
            p5 = ld(-6);
            p4 = ld(-5);
            q4 = ld(4);
            q5 = ld(5);
            q6 = ld(6);
            q7 = ld(7);
            flat8out = (p7 - p0).abs() <= f
                && (p6 - p0).abs() <= f
                && (p5 - p0).abs() <= f
                && (p4 - p0).abs() <= f
                && (q4 - q0).abs() <= f
                && (q5 - q0).abs() <= f
                && (q6 - q0).abs() <= f
                && (q7 - q0).abs() <= f;
        }
        if wd >= 8 {
            flat8in = (p3 - p0).abs() <= f
                && (p2 - p0).abs() <= f
                && (p1 - p0).abs() <= f
                && (q1 - q0).abs() <= f
                && (q2 - q0).abs() <= f
                && (q3 - q0).abs() <= f;
        }

        let mut st = |k: isize, v: i32| {
            let idx = o + k * strideb;
            debug_assert!(idx >= 0);
            dst[idx as usize] = P::clip(v);
        };

        if wd >= 16 && flat8out && flat8in {
            st(-7, (p7 + p7 + p7 + p7 + p7 + p7 + p7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0 + 8) >> 4);
            st(-6, (p7 + p7 + p7 + p7 + p7 + p7 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0 + q1 + 8) >> 4);
            st(-5, (p7 + p7 + p7 + p7 + p7 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4);
            st(-4, (p7 + p7 + p7 + p7 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + q2 + q3 + 8) >> 4);
            st(-3, (p7 + p7 + p7 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 + 8) >> 4);
            st(-2, (p7 + p7 + p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + q4 + q5 + 8) >> 4);
            st(-1, (p7 + p6 + p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + q5 + q6 + 8) >> 4);
            st(0, (p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + q6 + q7 + 8) >> 4);
            st(1, (p5 + p4 + p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + q7 + q7 + 8) >> 4);
            st(2, (p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 + q7 + q7 + 8) >> 4);
            st(3, (p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 + q7 + q7 + q7 + 8) >> 4);
            st(4, (p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 + q7 + q7 + q7 + q7 + 8) >> 4);
            st(5, (p1 + p0 + q0 + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4);
            st(6, (p0 + q0 + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4);
        } else if wd >= 8 && flat8in {
            st(-3, (p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
            st(-2, (p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
            st(-1, (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
            st(0, (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
            st(1, (p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3);
            st(2, (p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3);
        } else {
            let hev = (p1 - p0).abs() > h || (q1 - q0).abs() > h;
            if hev {
                let mut fv = clip_intp2(p1 - q1, P::BD - 1);
                fv = clip_intp2(3 * (q0 - p0) + fv, P::BD - 1);
                let f1 = fv.wrapping_add(4).min((1 << (P::BD - 1)) - 1) >> 3;
                let f2 = fv.wrapping_add(3).min((1 << (P::BD - 1)) - 1) >> 3;
                st(-1, p0 + f2);
                st(0, q0 - f1);
            } else {
                let fv = clip_intp2(3 * (q0 - p0), P::BD - 1);
                let f1 = fv.wrapping_add(4).min((1 << (P::BD - 1)) - 1) >> 3;
                let f2 = fv.wrapping_add(3).min((1 << (P::BD - 1)) - 1) >> 3;
                st(-1, p0 + f2);
                st(0, q0 - f1);
                let f = (f1 + 1) >> 1;
                st(-2, p1 + f);
                st(1, q1 - f);
            }
        }
    }
}

macro_rules! lf_8 {
    ($name:ident, $wd:expr, $vert:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, base: isize, e: i32, i: i32, h: i32) {
            let sp = stride / P::BYTES as isize;
            let (stridea, strideb) = if $vert { (1, sp) } else { (sp, 1) };
            loop_filter::<P>(dst, base, e, i, h, stridea, strideb, $wd);
        }
    };
}

lf_8!(loop_filter_h_4_8_c, 4, false);
lf_8!(loop_filter_v_4_8_c, 4, true);
lf_8!(loop_filter_h_8_8_c, 8, false);
lf_8!(loop_filter_v_8_8_c, 8, true);
lf_8!(loop_filter_h_16_8_c, 16, false);
lf_8!(loop_filter_v_16_8_c, 16, true);

macro_rules! lf_16 {
    ($name:ident, $inner:ident, $vert:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, base: isize, e: i32, i: i32, h: i32) {
            let sp = stride / P::BYTES as isize;
            let off = if $vert { 8 } else { 8 * sp };
            $inner::<P>(dst, stride, base, e, i, h);
            $inner::<P>(dst, stride, base + off, e, i, h);
        }
    };
}
lf_16!(loop_filter_h_16_16_c, loop_filter_h_16_8_c, false);
lf_16!(loop_filter_v_16_16_c, loop_filter_v_16_8_c, true);

macro_rules! lf_mix {
    ($name:ident, $f1:ident, $f2:ident, $vert:expr) => {
        pub fn $name<P: Pixel>(dst: &mut [P], stride: isize, base: isize, e: i32, i: i32, h: i32) {
            let sp = stride / P::BYTES as isize;
            let off = if $vert { 8 } else { 8 * sp };
            $f1::<P>(dst, stride, base, e & 0xff, i & 0xff, h & 0xff);
            $f2::<P>(dst, stride, base + off, e >> 8, i >> 8, h >> 8);
        }
    };
}
lf_mix!(loop_filter_h_44_16_c, loop_filter_h_4_8_c, loop_filter_h_4_8_c, false);
lf_mix!(loop_filter_v_44_16_c, loop_filter_v_4_8_c, loop_filter_v_4_8_c, true);
lf_mix!(loop_filter_h_48_16_c, loop_filter_h_4_8_c, loop_filter_h_8_8_c, false);
lf_mix!(loop_filter_v_48_16_c, loop_filter_v_4_8_c, loop_filter_v_8_8_c, true);
lf_mix!(loop_filter_h_84_16_c, loop_filter_h_8_8_c, loop_filter_h_4_8_c, false);
lf_mix!(loop_filter_v_84_16_c, loop_filter_v_8_8_c, loop_filter_v_4_8_c, true);
lf_mix!(loop_filter_h_88_16_c, loop_filter_h_8_8_c, loop_filter_h_8_8_c, false);
lf_mix!(loop_filter_v_88_16_c, loop_filter_v_8_8_c, loop_filter_v_8_8_c, true);

// ============================================================================
// Full-pel copy / average (vp9dsp_template.c)
// ============================================================================

/// `copy_c()`: copy `w` pixels x `h` rows.  Strides are in bytes.
pub fn copy_c<P: Pixel>(
    dst: &mut [P],
    dst_stride: isize,
    src: &[P],
    src_stride: isize,
    src_off: isize,
    w: i32,
    h: i32,
) {
    let dsp = dst_stride / P::BYTES as isize;
    let ssp = src_stride / P::BYTES as isize;
    let w = w as usize;
    let mut drow = 0usize;
    let mut srow = src_off;
    for _ in 0..h {
        for x in 0..w {
            dst[drow + x] = src[(srow + x as isize) as usize];
        }
        drow += dsp as usize;
        srow += ssp;
    }
}

/// `avg_c()`: `dst = (dst + src + 1) >> 1` per pixel, `w` x `h`.
pub fn avg_c<P: Pixel>(
    dst: &mut [P],
    dst_stride: isize,
    src: &[P],
    src_stride: isize,
    src_off: isize,
    w: i32,
    h: i32,
) {
    let dsp = dst_stride / P::BYTES as isize;
    let ssp = src_stride / P::BYTES as isize;
    let w = w as usize;
    let mut drow = 0usize;
    let mut srow = src_off;
    for _ in 0..h {
        for x in 0..w {
            let s = src[(srow + x as isize) as usize];
            let off = drow + x;
            dst[off] = P::avg(dst[off], s);
        }
        drow += dsp as usize;
        srow += ssp;
    }
}

macro_rules! fpel {
    ($name:ident, $sz:expr, $avg:ident) => {
        pub fn $name<P: Pixel>(
            dst: &mut [P],
            dst_stride: isize,
            src: &[P],
            src_stride: isize,
            src_off: isize,
            h: i32,
            _mx: i32,
            _my: i32,
        ) {
            $avg::<P>(dst, dst_stride, src, src_stride, src_off, $sz, h);
        }
    };
}
fpel!(copy_64_c, 64, copy_c);
fpel!(copy_32_c, 32, copy_c);
fpel!(copy_16_c, 16, copy_c);
fpel!(copy_8_c, 8, copy_c);
fpel!(copy_4_c, 4, copy_c);
fpel!(avg_64_c, 64, avg_c);
fpel!(avg_32_c, 32, avg_c);
fpel!(avg_16_c, 16, avg_c);
fpel!(avg_8_c, 8, avg_c);
fpel!(avg_4_c, 4, avg_c);

// ============================================================================
// Motion compensation (vp9dsp_template.c)
//
// `FILTER_8TAP` / `FILTER_BILIN` accumulate in `i32` (the C promotes the pixel
// to `int` for every bit depth).  `src_off` is the pixel offset of the
// block's `(0,0)` in `src`; the caller provides the overhang.
// ============================================================================

#[inline]
fn filter_8tap<P: Pixel>(src: &[P], x: isize, f: &[i16; 8], stride: isize) -> i32 {
    let mut sum = 0i32;
    for k in 0..8 {
        let idx = x + (k as isize - 3) * stride;
        sum += i32::from(f[k]) * src[idx as usize].to_i32();
    }
    // av_clip_pixel() returning the C `int` (see clip_pixel_i32): the 8-tap avg
    // path relies on the signed -1 high-clamp for 8-bit.  Inlined because a
    // generic parameter's associated const cannot be a const-generic argument.
    let a = (sum + 64) >> 7;
    if P::BD == 8 {
        if a & !255 != 0 {
            (-a) >> 31
        } else {
            a
        }
    } else {
        let max = (1 << P::BD) - 1;
        if a & !max != 0 {
            ((-a) >> 31) & max
        } else {
            a
        }
    }
}

#[inline]
fn filter_bilin<P: Pixel>(src: &[P], x: isize, mxy: i32, stride: isize) -> P {
    let a = src[x as usize].to_i32();
    let b = src[(x + stride) as usize].to_i32();
    P::from_i32(a + ((mxy * (b - a) + 8) >> 4))
}

/// `do_8tap_1d_c()`.  `ds` is the pixel distance between adjacent taps.
#[allow(clippy::too_many_arguments)]
pub fn do_8tap_1d_c<P: Pixel>(
    dst: &mut [P],
    dst_stride: isize,
    src: &[P],
    src_stride: isize,
    src_off: isize,
    w: i32,
    h: i32,
    ds: isize,
    filter: &[i16; 8],
    avg: bool,
) {
    let dsp = dst_stride / P::BYTES as isize;
    let ssp = src_stride / P::BYTES as isize;
    let w = w as usize;
    let mut drow = 0usize;
    let mut srow = src_off;
    for _ in 0..h {
        for x in 0..w {
            let v = filter_8tap::<P>(src, srow + x as isize, filter, ds);
            let off = drow + x;
            // The C avg uses the signed `int` clip value (av_clip_uint8 returns
            // -1 on a high clamp for 8-bit); store through P::from_i32.
            dst[off] = if avg {
                P::from_i32((dst[off].to_i32() + v + 1) >> 1)
            } else {
                P::from_i32(v)
            };
        }
        drow += dsp as usize;
        srow += ssp;
    }
}

/// `do_8tap_2d_c()`.
#[allow(clippy::too_many_arguments)]
pub fn do_8tap_2d_c<P: Pixel>(
    dst: &mut [P],
    dst_stride: isize,
    src: &[P],
    src_stride: isize,
    src_off: isize,
    w: i32,
    h: i32,
    filterx: &[i16; 8],
    filtery: &[i16; 8],
    avg: bool,
) {
    let dsp = dst_stride / P::BYTES as isize;
    let ssp = src_stride / P::BYTES as isize;
    let tmp_h = (h + 7) as usize;
    let mut tmp = vec![P::default(); 64 * 71];
    let w = w as usize;
    let mut srow = src_off - 3 * ssp;
    for n in 0..tmp_h {
        for x in 0..w {
            tmp[n * 64 + x] = P::from_i32(filter_8tap::<P>(src, srow + x as isize, filterx, 1));
        }
        srow += ssp;
    }
    let mut drow = 0usize;
    let mut trow = 3isize * 64;
    for _ in 0..h {
        for x in 0..w {
            let v = filter_8tap::<P>(&tmp, trow + x as isize, filtery, 64);
            let off = drow + x;
            dst[off] = if avg {
                P::from_i32((dst[off].to_i32() + v + 1) >> 1)
            } else {
                P::from_i32(v)
            };
        }
        trow += 64;
        drow += dsp as usize;
    }
}

/// `do_bilin_1d_c()`.
#[allow(clippy::too_many_arguments)]
pub fn do_bilin_1d_c<P: Pixel>(
    dst: &mut [P],
    dst_stride: isize,
    src: &[P],
    src_stride: isize,
    src_off: isize,
    w: i32,
    h: i32,
    ds: isize,
    mxy: i32,
    avg: bool,
) {
    let dsp = dst_stride / P::BYTES as isize;
    let ssp = src_stride / P::BYTES as isize;
    let w = w as usize;
    let mut drow = 0usize;
    let mut srow = src_off;
    for _ in 0..h {
        for x in 0..w {
            let v = filter_bilin::<P>(src, srow + x as isize, mxy, ds);
            let off = drow + x;
            dst[off] = if avg { P::avg(dst[off], v) } else { v };
        }
        drow += dsp as usize;
        srow += ssp;
    }
}

/// `do_bilin_2d_c()`.
#[allow(clippy::too_many_arguments)]
pub fn do_bilin_2d_c<P: Pixel>(
    dst: &mut [P],
    dst_stride: isize,
    src: &[P],
    src_stride: isize,
    src_off: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    avg: bool,
) {
    let dsp = dst_stride / P::BYTES as isize;
    let ssp = src_stride / P::BYTES as isize;
    let mut tmp = vec![P::default(); 64 * 65];
    let tmp_h = (h + 1) as usize;
    let w = w as usize;
    let mut srow = src_off;
    for n in 0..tmp_h {
        for x in 0..w {
            tmp[n * 64 + x] = filter_bilin::<P>(src, srow + x as isize, mx, 1);
        }
        srow += ssp;
    }
    let mut drow = 0usize;
    for n in 0..h {
        for x in 0..w {
            let v = filter_bilin::<P>(&tmp, n as isize * 64 + x as isize, my, 64);
            let off = drow + x;
            dst[off] = if avg { P::avg(dst[off], v) } else { v };
        }
        drow += dsp as usize;
    }
}

/// `do_scaled_8tap_c()`.  `filters` is `ff_vp9_subpel_filters[type]` (16 phases).
#[allow(clippy::too_many_arguments)]
pub fn do_scaled_8tap_c<P: Pixel>(
    dst: &mut [P],
    dst_stride: isize,
    src: &[P],
    src_stride: isize,
    src_off: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    avg: bool,
    filters: &[[i16; 8]; 16],
) {
    let dsp = dst_stride / P::BYTES as isize;
    let ssp = src_stride / P::BYTES as isize;
    let tmp_h = ((((h - 1) * dy + my) >> 4) + 8) as usize;
    let mut tmp = vec![P::default(); 64 * 135];
    let w = w as usize;
    let mut srow = src_off - 3 * ssp;
    for n in 0..tmp_h {
        let mut imx = mx;
        let mut ioff = 0isize;
        for x in 0..w {
            tmp[n * 64 + x] = P::from_i32(filter_8tap::<P>(src, srow + ioff, &filters[imx as usize], 1));
            imx += dx;
            ioff += (imx >> 4) as isize;
            imx &= 0xf;
        }
        srow += ssp;
    }
    let mut drow = 0usize;
    let mut my = my;
    let mut trow = 3isize * 64;
    for _ in 0..h {
        let filter = &filters[my as usize];
        for x in 0..w {
            let v = filter_8tap::<P>(&tmp, trow + x as isize, filter, 64);
            let off = drow + x;
            dst[off] = if avg {
                P::from_i32((dst[off].to_i32() + v + 1) >> 1)
            } else {
                P::from_i32(v)
            };
        }
        my += dy;
        trow += (my >> 4) as isize * 64;
        my &= 0xf;
        drow += dsp as usize;
    }
}

/// `do_scaled_bilin_c()`.
#[allow(clippy::too_many_arguments)]
pub fn do_scaled_bilin_c<P: Pixel>(
    dst: &mut [P],
    dst_stride: isize,
    src: &[P],
    src_stride: isize,
    src_off: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    avg: bool,
) {
    let dsp = dst_stride / P::BYTES as isize;
    let ssp = src_stride / P::BYTES as isize;
    let mut tmp = vec![P::default(); 64 * 129];
    let tmp_h = ((((h - 1) * dy + my) >> 4) + 2) as usize;
    let w = w as usize;
    let mut srow = src_off;
    for n in 0..tmp_h {
        let mut imx = mx;
        let mut ioff = 0isize;
        for x in 0..w {
            tmp[n * 64 + x] = filter_bilin::<P>(src, srow + ioff, imx, 1);
            imx += dx;
            ioff += (imx >> 4) as isize;
            imx &= 0xf;
        }
        srow += ssp;
    }
    let mut drow = 0usize;
    let mut my = my;
    let mut trow = 0isize;
    for _ in 0..h {
        for x in 0..w {
            let v = filter_bilin::<P>(&tmp, trow + x as isize, my, 64);
            let off = drow + x;
            dst[off] = if avg { P::avg(dst[off], v) } else { v };
        }
        my += dy;
        trow += (my >> 4) as isize * 64;
        my &= 0xf;
        drow += dsp as usize;
    }
}

// ============================================================================
// C-named MC adapter wrappers (filter_fn / bilinf_fn / scaled_filter_fn)
//
// These bind the block size, filter type and put/avg op into the generic
// `do_*` kernels, exactly like the C macros.  The extra `src_off` parameter
// (vs C) carries the safe-Rust overhang offset (see module docs).
// ============================================================================

pub const FILTER_8TAP_SMOOTH: usize = 0;
pub const FILTER_8TAP_REGULAR: usize = 1;
pub const FILTER_8TAP_SHARP: usize = 2;
pub const FILTER_BILINEAR: usize = 3;

macro_rules! mc_8tap_1d {
    ($name:ident, $avg:expr, $sz:expr, $vert:expr, $tidx:expr) => {
        pub fn $name<P: Pixel>(
            dst: &mut [P],
            dst_stride: isize,
            src: &[P],
            src_stride: isize,
            src_off: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            let ds = if $vert { src_stride / P::BYTES as isize } else { 1 };
            let ph = if $vert { my } else { mx };
            let f = &SUBPEL_FILTERS[$tidx][ph as usize];
            do_8tap_1d_c::<P>(dst, dst_stride, src, src_stride, src_off, $sz, h, ds, f, $avg);
        }
    };
}
macro_rules! mc_8tap_2d {
    ($name:ident, $avg:expr, $sz:expr, $tidx:expr) => {
        pub fn $name<P: Pixel>(
            dst: &mut [P],
            dst_stride: isize,
            src: &[P],
            src_stride: isize,
            src_off: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            do_8tap_2d_c::<P>(
                dst,
                dst_stride,
                src,
                src_stride,
                src_off,
                $sz,
                h,
                &SUBPEL_FILTERS[$tidx][mx as usize],
                &SUBPEL_FILTERS[$tidx][my as usize],
                $avg,
            );
        }
    };
}
macro_rules! mc_bilin_1d {
    ($name:ident, $avg:expr, $sz:expr, $vert:expr) => {
        pub fn $name<P: Pixel>(
            dst: &mut [P],
            dst_stride: isize,
            src: &[P],
            src_stride: isize,
            src_off: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            let ds = if $vert { src_stride / P::BYTES as isize } else { 1 };
            let mxy = if $vert { my } else { mx };
            do_bilin_1d_c::<P>(dst, dst_stride, src, src_stride, src_off, $sz, h, ds, mxy, $avg);
        }
    };
}
macro_rules! mc_bilin_2d {
    ($name:ident, $avg:expr, $sz:expr) => {
        pub fn $name<P: Pixel>(
            dst: &mut [P],
            dst_stride: isize,
            src: &[P],
            src_stride: isize,
            src_off: isize,
            h: i32,
            mx: i32,
            my: i32,
        ) {
            do_bilin_2d_c::<P>(dst, dst_stride, src, src_stride, src_off, $sz, h, mx, my, $avg);
        }
    };
}
macro_rules! mc_scaled_8tap {
    ($name:ident, $avg:expr, $sz:expr, $tidx:expr) => {
        pub fn $name<P: Pixel>(
            dst: &mut [P],
            dst_stride: isize,
            src: &[P],
            src_stride: isize,
            src_off: isize,
            h: i32,
            mx: i32,
            my: i32,
            dx: i32,
            dy: i32,
        ) {
            do_scaled_8tap_c::<P>(
                dst,
                dst_stride,
                src,
                src_stride,
                src_off,
                $sz,
                h,
                mx,
                my,
                dx,
                dy,
                $avg,
                &SUBPEL_FILTERS[$tidx],
            );
        }
    };
}
macro_rules! mc_scaled_bilin {
    ($name:ident, $avg:expr, $sz:expr) => {
        pub fn $name<P: Pixel>(
            dst: &mut [P],
            dst_stride: isize,
            src: &[P],
            src_stride: isize,
            src_off: isize,
            h: i32,
            mx: i32,
            my: i32,
            dx: i32,
            dy: i32,
        ) {
            do_scaled_bilin_c::<P>(
                dst,
                dst_stride,
                src,
                src_stride,
                src_off,
                $sz,
                h,
                mx,
                my,
                dx,
                dy,
                $avg,
            );
        }
    };
}

// ---- 8-tap 1-D: put/avg x {regular,smooth,sharp} x {64,32,16,8,4} x {h,v} ----
mc_8tap_1d!(put_8tap_regular_64h_c, false, 64, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_64v_c, false, 64, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_32h_c, false, 32, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_32v_c, false, 32, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_16h_c, false, 16, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_16v_c, false, 16, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_8h_c, false, 8, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_8v_c, false, 8, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_4h_c, false, 4, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_regular_4v_c, false, 4, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(put_8tap_smooth_64h_c, false, 64, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_64v_c, false, 64, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_32h_c, false, 32, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_32v_c, false, 32, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_16h_c, false, 16, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_16v_c, false, 16, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_8h_c, false, 8, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_8v_c, false, 8, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_4h_c, false, 4, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_smooth_4v_c, false, 4, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(put_8tap_sharp_64h_c, false, 64, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_64v_c, false, 64, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_32h_c, false, 32, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_32v_c, false, 32, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_16h_c, false, 16, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_16v_c, false, 16, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_8h_c, false, 8, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_8v_c, false, 8, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_4h_c, false, 4, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(put_8tap_sharp_4v_c, false, 4, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_regular_64h_c, true, 64, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_64v_c, true, 64, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_32h_c, true, 32, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_32v_c, true, 32, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_16h_c, true, 16, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_16v_c, true, 16, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_8h_c, true, 8, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_8v_c, true, 8, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_4h_c, true, 4, false, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_regular_4v_c, true, 4, true, FILTER_8TAP_REGULAR);
mc_8tap_1d!(avg_8tap_smooth_64h_c, true, 64, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_64v_c, true, 64, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_32h_c, true, 32, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_32v_c, true, 32, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_16h_c, true, 16, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_16v_c, true, 16, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_8h_c, true, 8, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_8v_c, true, 8, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_4h_c, true, 4, false, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_smooth_4v_c, true, 4, true, FILTER_8TAP_SMOOTH);
mc_8tap_1d!(avg_8tap_sharp_64h_c, true, 64, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_64v_c, true, 64, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_32h_c, true, 32, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_32v_c, true, 32, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_16h_c, true, 16, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_16v_c, true, 16, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_8h_c, true, 8, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_8v_c, true, 8, true, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_4h_c, true, 4, false, FILTER_8TAP_SHARP);
mc_8tap_1d!(avg_8tap_sharp_4v_c, true, 4, true, FILTER_8TAP_SHARP);

// ---- 8-tap 2-D: put/avg x {regular,smooth,sharp} x {64,32,16,8,4} ----
mc_8tap_2d!(put_8tap_regular_64hv_c, false, 64, FILTER_8TAP_REGULAR);
mc_8tap_2d!(put_8tap_regular_32hv_c, false, 32, FILTER_8TAP_REGULAR);
mc_8tap_2d!(put_8tap_regular_16hv_c, false, 16, FILTER_8TAP_REGULAR);
mc_8tap_2d!(put_8tap_regular_8hv_c, false, 8, FILTER_8TAP_REGULAR);
mc_8tap_2d!(put_8tap_regular_4hv_c, false, 4, FILTER_8TAP_REGULAR);
mc_8tap_2d!(put_8tap_smooth_64hv_c, false, 64, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(put_8tap_smooth_32hv_c, false, 32, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(put_8tap_smooth_16hv_c, false, 16, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(put_8tap_smooth_8hv_c, false, 8, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(put_8tap_smooth_4hv_c, false, 4, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(put_8tap_sharp_64hv_c, false, 64, FILTER_8TAP_SHARP);
mc_8tap_2d!(put_8tap_sharp_32hv_c, false, 32, FILTER_8TAP_SHARP);
mc_8tap_2d!(put_8tap_sharp_16hv_c, false, 16, FILTER_8TAP_SHARP);
mc_8tap_2d!(put_8tap_sharp_8hv_c, false, 8, FILTER_8TAP_SHARP);
mc_8tap_2d!(put_8tap_sharp_4hv_c, false, 4, FILTER_8TAP_SHARP);
mc_8tap_2d!(avg_8tap_regular_64hv_c, true, 64, FILTER_8TAP_REGULAR);
mc_8tap_2d!(avg_8tap_regular_32hv_c, true, 32, FILTER_8TAP_REGULAR);
mc_8tap_2d!(avg_8tap_regular_16hv_c, true, 16, FILTER_8TAP_REGULAR);
mc_8tap_2d!(avg_8tap_regular_8hv_c, true, 8, FILTER_8TAP_REGULAR);
mc_8tap_2d!(avg_8tap_regular_4hv_c, true, 4, FILTER_8TAP_REGULAR);
mc_8tap_2d!(avg_8tap_smooth_64hv_c, true, 64, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(avg_8tap_smooth_32hv_c, true, 32, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(avg_8tap_smooth_16hv_c, true, 16, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(avg_8tap_smooth_8hv_c, true, 8, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(avg_8tap_smooth_4hv_c, true, 4, FILTER_8TAP_SMOOTH);
mc_8tap_2d!(avg_8tap_sharp_64hv_c, true, 64, FILTER_8TAP_SHARP);
mc_8tap_2d!(avg_8tap_sharp_32hv_c, true, 32, FILTER_8TAP_SHARP);
mc_8tap_2d!(avg_8tap_sharp_16hv_c, true, 16, FILTER_8TAP_SHARP);
mc_8tap_2d!(avg_8tap_sharp_8hv_c, true, 8, FILTER_8TAP_SHARP);
mc_8tap_2d!(avg_8tap_sharp_4hv_c, true, 4, FILTER_8TAP_SHARP);

// ---- bilinear 1-D: put/avg x {64,32,16,8,4} x {h,v} ----
mc_bilin_1d!(put_bilin_64h_c, false, 64, false);
mc_bilin_1d!(put_bilin_64v_c, false, 64, true);
mc_bilin_1d!(put_bilin_32h_c, false, 32, false);
mc_bilin_1d!(put_bilin_32v_c, false, 32, true);
mc_bilin_1d!(put_bilin_16h_c, false, 16, false);
mc_bilin_1d!(put_bilin_16v_c, false, 16, true);
mc_bilin_1d!(put_bilin_8h_c, false, 8, false);
mc_bilin_1d!(put_bilin_8v_c, false, 8, true);
mc_bilin_1d!(put_bilin_4h_c, false, 4, false);
mc_bilin_1d!(put_bilin_4v_c, false, 4, true);
mc_bilin_1d!(avg_bilin_64h_c, true, 64, false);
mc_bilin_1d!(avg_bilin_64v_c, true, 64, true);
mc_bilin_1d!(avg_bilin_32h_c, true, 32, false);
mc_bilin_1d!(avg_bilin_32v_c, true, 32, true);
mc_bilin_1d!(avg_bilin_16h_c, true, 16, false);
mc_bilin_1d!(avg_bilin_16v_c, true, 16, true);
mc_bilin_1d!(avg_bilin_8h_c, true, 8, false);
mc_bilin_1d!(avg_bilin_8v_c, true, 8, true);
mc_bilin_1d!(avg_bilin_4h_c, true, 4, false);
mc_bilin_1d!(avg_bilin_4v_c, true, 4, true);

// ---- bilinear 2-D: put/avg x {64,32,16,8,4} ----
mc_bilin_2d!(put_bilin_64hv_c, false, 64);
mc_bilin_2d!(put_bilin_32hv_c, false, 32);
mc_bilin_2d!(put_bilin_16hv_c, false, 16);
mc_bilin_2d!(put_bilin_8hv_c, false, 8);
mc_bilin_2d!(put_bilin_4hv_c, false, 4);
mc_bilin_2d!(avg_bilin_64hv_c, true, 64);
mc_bilin_2d!(avg_bilin_32hv_c, true, 32);
mc_bilin_2d!(avg_bilin_16hv_c, true, 16);
mc_bilin_2d!(avg_bilin_8hv_c, true, 8);
mc_bilin_2d!(avg_bilin_4hv_c, true, 4);

// ---- scaled 8-tap: put/avg x {regular,smooth,sharp} x {64,32,16,8,4} ----
mc_scaled_8tap!(put_scaled_regular_64_c, false, 64, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(put_scaled_regular_32_c, false, 32, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(put_scaled_regular_16_c, false, 16, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(put_scaled_regular_8_c, false, 8, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(put_scaled_regular_4_c, false, 4, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(put_scaled_smooth_64_c, false, 64, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(put_scaled_smooth_32_c, false, 32, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(put_scaled_smooth_16_c, false, 16, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(put_scaled_smooth_8_c, false, 8, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(put_scaled_smooth_4_c, false, 4, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(put_scaled_sharp_64_c, false, 64, FILTER_8TAP_SHARP);
mc_scaled_8tap!(put_scaled_sharp_32_c, false, 32, FILTER_8TAP_SHARP);
mc_scaled_8tap!(put_scaled_sharp_16_c, false, 16, FILTER_8TAP_SHARP);
mc_scaled_8tap!(put_scaled_sharp_8_c, false, 8, FILTER_8TAP_SHARP);
mc_scaled_8tap!(put_scaled_sharp_4_c, false, 4, FILTER_8TAP_SHARP);
mc_scaled_8tap!(avg_scaled_regular_64_c, true, 64, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(avg_scaled_regular_32_c, true, 32, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(avg_scaled_regular_16_c, true, 16, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(avg_scaled_regular_8_c, true, 8, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(avg_scaled_regular_4_c, true, 4, FILTER_8TAP_REGULAR);
mc_scaled_8tap!(avg_scaled_smooth_64_c, true, 64, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(avg_scaled_smooth_32_c, true, 32, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(avg_scaled_smooth_16_c, true, 16, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(avg_scaled_smooth_8_c, true, 8, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(avg_scaled_smooth_4_c, true, 4, FILTER_8TAP_SMOOTH);
mc_scaled_8tap!(avg_scaled_sharp_64_c, true, 64, FILTER_8TAP_SHARP);
mc_scaled_8tap!(avg_scaled_sharp_32_c, true, 32, FILTER_8TAP_SHARP);
mc_scaled_8tap!(avg_scaled_sharp_16_c, true, 16, FILTER_8TAP_SHARP);
mc_scaled_8tap!(avg_scaled_sharp_8_c, true, 8, FILTER_8TAP_SHARP);
mc_scaled_8tap!(avg_scaled_sharp_4_c, true, 4, FILTER_8TAP_SHARP);

// ---- scaled bilinear: put/avg x {64,32,16,8,4} ----
mc_scaled_bilin!(put_scaled_bilin_64_c, false, 64);
mc_scaled_bilin!(put_scaled_bilin_32_c, false, 32);
mc_scaled_bilin!(put_scaled_bilin_16_c, false, 16);
mc_scaled_bilin!(put_scaled_bilin_8_c, false, 8);
mc_scaled_bilin!(put_scaled_bilin_4_c, false, 4);
mc_scaled_bilin!(avg_scaled_bilin_64_c, true, 64);
mc_scaled_bilin!(avg_scaled_bilin_32_c, true, 32);
mc_scaled_bilin!(avg_scaled_bilin_16_c, true, 16);
mc_scaled_bilin!(avg_scaled_bilin_8_c, true, 8);
mc_scaled_bilin!(avg_scaled_bilin_4_c, true, 4);

// ============================================================================
// Unit tests (scalar sanity + the bit-exactness traps).  The comprehensive
// bit-exact oracle lives in tests/oracle_video_vp9dsp_template.rs.
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_helpers() {
        assert_eq!(clip_uintp2(0, 8), 0);
        assert_eq!(clip_uintp2(255, 8), 255);
        assert_eq!(clip_uintp2(256, 8), 255);
        assert_eq!(clip_uintp2(-1, 8), 0);
        assert_eq!(clip_intp2(127, 7), 127);
        assert_eq!(clip_intp2(128, 7), 127);
        assert_eq!(clip_intp2(-128, 7), -128);
        assert_eq!(clip_intp2(-129, 7), -128);
        // av_clip_uint8 returns the C int -1 on a high clamp (not 255).
        assert_eq!(clip_pixel_i32::<8>(255), 255);
        assert_eq!(clip_pixel_i32::<8>(256), -1);
        assert_eq!(clip_pixel_i32::<8>(-1), 0);
        // av_clip_uintp2 returns max on a high clamp (BD > 8).
        assert_eq!(clip_pixel_i32::<10>(1023), 1023);
        assert_eq!(clip_pixel_i32::<10>(1024), 1023);
        assert_eq!(clip_pixel_i32::<12>(4095), 4095);
        assert_eq!(clip_pixel_i32::<12>(4096), 4095);
    }

    #[test]
    fn intra_basic_4x4() {
        // top[0] = above-left; top[1..] = above row.
        let top = [5u8, 10, 20, 30, 40, 50, 60, 70];
        let left = [1u8, 2, 3, 4];
        let mut dst = vec![0u8; 64 * 64];

        vert_4x4_c::<u8>(&mut dst, 64, &left, &top);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 64 + x], top[1 + x]);
            }
        }

        hor_4x4_c::<u8>(&mut dst, 64, &left, &top);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 64 + x], left[3 - y]);
            }
        }

        tm_4x4_c::<u8>(&mut dst, 64, &left, &top);
        for y in 0..4 {
            for x in 0..4 {
                let v = top[1 + x] as i32 + left[3 - y] as i32 - top[0] as i32;
                assert_eq!(dst[y * 64 + x], v.clamp(0, 255) as u8);
            }
        }

        dc_128_4x4_c::<u8>(&mut dst, 64, &left, &top);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 64 + x], 128);
            }
        }
        dc_127_4x4_c::<u8>(&mut dst, 64, &left, &top);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 64 + x], 127);
            }
        }
        dc_129_4x4_c::<u8>(&mut dst, 64, &left, &top);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 64 + x], 129);
            }
        }
    }

    #[test]
    fn diag_downleft_4x4_known() {
        let top = [0u8, 10, 20, 30, 40, 50, 60, 70, 80];
        let left = [0u8; 4];
        let mut dst = vec![0u8; 64 * 64];
        diag_downleft_4x4_c::<u8>(&mut dst, 64, &left, &top);
        // a0..a7 = 10,20,30,40,50,60,70,80
        assert_eq!(dst[0], (10 + 2 * 20 + 30 + 2) >> 2); // 20
        assert_eq!(dst[3 * 64 + 3], 80); // a7 (differs from vp8)
        assert_eq!(dst[1], (20 + 2 * 30 + 40 + 2) >> 2);
    }

    #[test]
    fn idct4_dc_flat() {
        let mut block = [0i16; 16];
        block[0] = 1000;
        let mut dst = vec![0u8; 64 * 64];
        idct_idct_4x4_add_c::<u8>(&mut dst, 64, &mut block, 16);
        // DC-only 4x4 IDCT is flat; value pinned by the C oracle (201 - 170).
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 64 + x], 31);
            }
        }
    }

    #[test]
    fn itxfm_dconly() {
        let mut block = [0i16; 16];
        block[0] = 1000;
        let mut dst = vec![0u8; 64 * 64];
        idct_idct_4x4_add_c::<u8>(&mut dst, 64, &mut block, 1); // eob == 1
        assert!(block.iter().all(|&c| c == 0)); // block zeroed
        let v = dst[0];
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 64 + x], v);
            }
        }
    }

    #[test]
    fn loop_filter_noop_when_not_flat() {
        // Random-ish edge that fails the fm test -> unchanged.
        let mut dst = vec![0u8; 64 * 64];
        for (i, v) in dst.iter_mut().enumerate() {
            *v = (i * 37 + 11) as u8;
        }
        let before = dst.clone();
        loop_filter_h_4_8_c::<u8>(&mut dst, 64, 8 * 64 + 8, 0, 0, 0);
        assert_eq!(dst, before);
    }

    #[test]
    fn copy_avg_fullpel() {
        let src = vec![7u8; 64];
        let mut dst = vec![0u8; 64];
        copy_c::<u8>(&mut dst, 8, &src, 8, 0, 8, 8);
        assert!(dst.iter().all(|&v| v == 7));
        let mut dst2 = vec![9u8; 64];
        avg_c::<u8>(&mut dst2, 8, &src, 8, 0, 8, 8);
        // (9 + 7 + 1) >> 1 = 8
        assert!(dst2.iter().all(|&v| v == 8));
    }

    #[test]
    fn tap_mx0_is_copy() {
        // FILTER_8TAP with the identity filter (phase 0) is a copy.
        let src = vec![3u8; 128];
        let mut dst = vec![0u8; 64];
        do_8tap_1d_c::<u8>(&mut dst, 8, &src, 8, 3, 8, 4, 1, &SUBPEL_FILTERS[1][0], false);
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(dst[y * 8 + x], 3);
            }
        }
        let mut dst2 = vec![0u8; 64];
        do_bilin_1d_c::<u8>(&mut dst2, 8, &src, 8, 3, 8, 4, 1, 0, false);
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(dst2[y * 8 + x], 3);
            }
        }
    }

    #[test]
    fn tap_avg_uses_signed_clip() {
        // The 8-tap avg feeds the C int clip into (dst + clip + 1) >> 1.  For
        // 8-bit a high clamp is the int -1 (not 255): a saturating filter must
        // yield (170 + (-1) + 1) >> 1 = 85, not (170 + 255 + 1) >> 1 = 213.
        let src = vec![255u8; 64];
        let mut dst = vec![170u8; 64];
        let f = [0i16, 0, 0, 200, 0, 0, 0, 0];
        do_8tap_1d_c::<u8>(&mut dst, 8, &src, 8, 3, 4, 4, 1, &f, true);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 8 + x], 85);
            }
        }
        // The put path stores -1 -> 255.
        let mut dst2 = vec![0u8; 64];
        do_8tap_1d_c::<u8>(&mut dst2, 8, &src, 8, 3, 4, 4, 1, &f, false);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst2[y * 8 + x], 255);
            }
        }
    }

    #[test]
    fn scaled_unit_is_copy() {
        // dx = dy = 16, mx = my = 0 -> identity scaled MC.
        let src = vec![5u8; 8 * 64];
        let mut dst = vec![0u8; 64];
        do_scaled_8tap_c::<u8>(&mut dst, 8, &src, 8, 27, 4, 4, 0, 0, 16, 16, false, &SUBPEL_FILTERS[1]);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 8 + x], 5);
            }
        }
        let mut dst2 = vec![0u8; 64];
        do_scaled_bilin_c::<u8>(&mut dst2, 8, &src, 8, 27, 4, 4, 0, 0, 16, 16, false);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst2[y * 8 + x], 5);
            }
        }
    }

    #[test]
    fn high_bit_depth() {
        // 10-bit: dc_128 = 128 << 2 = 512, dc_127 = 511, dc_129 = 513.
        let top = [0u16, 100, 200, 300, 400, 500, 600, 700];
        let left = [0u16; 4];
        let mut dst = vec![0u16; 64 * 64];
        dc_128_4x4_c::<u16>(&mut dst, 128, &left, &top);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst[y * 64 + x], 512);
            }
        }
        // 12-bit via P12: dc_128 = 128 << 4 = 2048.
        let top12 = [P12(0), P12(100), P12(200), P12(300), P12(400), P12(500), P12(600), P12(700)];
        let left12 = [P12(0); 4];
        let mut dst12 = vec![P12(0); 64 * 64];
        dc_128_4x4_c::<P12>(&mut dst12, 128, &left12, &top12);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst12[y * 64 + x].0, 2048);
            }
        }
        // 10-bit tm clips to 1023.
        let mut dst10 = vec![0u16; 64 * 64];
        let topbig = [0u16, 1000, 1000, 1000, 1000, 0, 0, 0];
        let leftbig = [1000u16; 4];
        tm_4x4_c::<u16>(&mut dst10, 128, &leftbig, &topbig);
        // top + left - tl = 1000 + 1000 - 0 = 2000 -> clip 1023
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dst10[y * 64 + x], 1023);
            }
        }
    }

    #[test]
    fn loop_filter_flat16() {
        // A perfectly flat edge triggers the wd>=16 flat path; result stays flat.
        let mut dst = vec![100u8; 64 * 64];
        loop_filter_h_16_16_c::<u8>(&mut dst, 64, 8 * 64 + 8, 255, 255, 255);
        assert!(dst.iter().all(|&v| v == 100));
    }
}
