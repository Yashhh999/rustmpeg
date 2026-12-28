//! `libavfilter/colorspacedsp.c` + `colorspacedsp.h` +
//! `colorspacedsp_template.c` + `colorspacedsp_yuv2yuv_template.c`
//! (FFmpeg release/9.1) — literal port of the scalar C colour-space DSP
//! kernels.
//!
//! # Coverage
//!
//! * [`ColorSpaceDSPContext`] with the four dispatch tables
//!   (`yuv2rgb[NB_BPP][NB_SS]`, `rgb2yuv[NB_BPP][NB_SS]`,
//!   `rgb2yuv_fsb[NB_BPP][NB_SS]`, `yuv2yuv[NB_BPP][NB_BPP][NB_SS]`) and
//!   `multiply3x3`, filled by [`ff_colorspacedsp_init`] exactly as the
//!   scalar C init does (the x86/aarch64 SIMD overrides are not ported).
//! * All 9 `yuv2rgb_*_c`, 9 `rgb2yuv_*_c`, 9 `rgb2yuv_fsb_*_c` and 27
//!   `yuv2yuv_*_c` instantiations (bit depths 8/10/12 × subsampling
//!   444/422/420) plus [`multiply3x3_c`].
//!
//! # Mapping onto the local model
//!
//! C passes `uint8_t *yuv[3]` / `int16_t *rgb[3]` (arrays of three plane
//! pointers) and indexes them with **element** offsets; the yuv planes are
//! `uint8_t` (8-bit) or `uint16_t` (10/12-bit, native-endian) and the rgb
//! planes are always native-endian `int16_t` (the internal 15bpp format).
//! Rust has no pointer arithmetic, so:
//!
//! * Every yuv plane is a `&[u8]` / `&mut [u8]` of raw native-endian bytes;
//!   the `Pixel` trait (`Px8` / `Px10` / `Px12`) abstracts the sample size
//!   and the depth-dependent `av_clip_pixel` (`av_clip_uint8` vs
//!   `av_clip_uintp2(x, depth)`).
//! * Every rgb plane is a `&[i16]` / `&mut [i16]`.
//! * `rgb_stride` is in **i16 elements**; `yuv_stride` / `dst_stride` /
//!   `src_stride` are in **bytes** — exactly as in C (`vf_colorspace.c`
//!   computes `rgb_stride = FFALIGN(width * sizeof(int16_t), 32) /
//!   sizeof(int16_t)` and passes the frame linesizes for yuv).
//! * The per-iteration pointer advances
//!   `yuv0 += (yuv_stride[0] * (1 << SS_H)) / sizeof(pixel)` are reproduced
//!   as precomputed element strides (the division is on the product, as in
//!   C, so odd byte strides truncate identically).
//! * `rgb2yuv_fsb`'s `int *rnd_scratch[3][2]` is a
//!   `&mut [[&mut [i32]; 2]; 3]`; each row slice is the **full base
//!   allocation** including the one-element left pad (`vf_colorspace.c`
//!   allocates `width + 4` ints and passes `&base[1]`), so C index `i`
//!   (which ranges over `-1 ..= w+1`) maps to `slice[i + 1]`.
//!
//! # Traps
//!
//! * All multiply-add chains use `wrapping_*`: the C is compiled with
//!   `-fwrapv` and e.g. `r00 * cry + g00 * cgy + b00 * cby` with 15bpp rgb
//!   and 14-bit coefficients overflows `i32` (3 × 2^30 > 2^31-1).
//! * `>>` is an arithmetic shift on signed `int` everywhere (Rust `>>` on
//!   `i32` matches).
//! * `yuv2rgb` / `rgb2yuv` / `yuv2yuv` read/write one luma row past `h`
//!   for odd `h` with 4:2:0 (`2 * ceil(h/2) - 1 == h`); callers must pad
//!   the planes (the oracle harness allocates `h + 2` rows).
//! * `rgb2yuv_fsb` initialises the luma scratch with the **original** `w`
//!   before the `AV_CEIL_RSHIFT`, and the chroma scratch after it.
//! * `rgb2yuv_fsb`'s `diff = (y00 & mask) - rnd` is an unsigned-AND in C
//!   (`mask` is `unsigned`); the low `sh` bits are identical under Rust's
//!   signed `&`, and the result always fits `i32`.
//! * The luma dither row is `y & !SS_H` (C **logical** not: 444/422 →
//!   `y & 1`, 420 → `0`); the chroma dither row is always `y & 1`.
//! * `multiply3x3` reads all three inputs before writing (in-place safe).
//! * The `av_assert2` invariants (e.g. `yuv2rgb_coeffs[0][1][0] == 0`,
//!   `rgb2yuv_coeffs[1][2][0] == rgb2yuv_coeffs[2][0][0]`,
//!   `yuv2yuv_coeffs[1][0][0] == 0`) are documented but not enforced —
//!   they are no-ops in the C release build (`ASSERT_LEVEL` unset).
//!
//! # Documented limits
//!
//! * The architecture SIMD overrides (`ff_colorspacedsp_x86_init` /
//!   `_aarch64`) are not ported (they belong to `rustmpeg-simd`); the
//!   scalar C reference is bit-exact with them for all valid inputs.
//! * `w` / `h` are `usize` (non-negative) and strides are non-negative
//!   (`usize`), as in every upstream caller.
//! * The coefficient arrays are `[[[i16; 8]; 3]; 3]`; only the `[0]` entry
//!   of each `[8]` is read (the C kernels ignore the other 7).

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

use rustmpeg_util::char::{av_clip_int16, av_clip_uint8};

/// `BPP_8` (`colorspacedsp.h`): bit-depth index for 8-bit.
pub const BPP_8: usize = 0;
/// `BPP_10`: bit-depth index for 10-bit.
pub const BPP_10: usize = 1;
/// `BPP_12`: bit-depth index for 12-bit.
pub const BPP_12: usize = 2;
/// `NB_BPP`: number of bit-depth indices.
pub const NB_BPP: usize = 3;
/// `SS_444` (`colorspacedsp.h`): chroma-subsampling index for 4:4:4.
pub const SS_444: usize = 0;
/// `SS_422`: chroma-subsampling index for 4:2:2.
pub const SS_422: usize = 1;
/// `SS_420`: chroma-subsampling index for 4:2:0.
pub const SS_420: usize = 2;
/// `NB_SS`: number of chroma-subsampling indices.
pub const NB_SS: usize = 3;

// ---------------------------------------------------------------------------
// scalar helpers (libavutil/common.h, intmath.h)
// ---------------------------------------------------------------------------

/// `av_clip_uintp2_c(a, p)` — clip to `[0, 2^p - 1]` (unsigned semantics).
#[inline]
fn av_clip_uintp2(a: i32, p: u32) -> u32 {
    let mask = (1u32 << p) - 1;
    if (a as u32) & !mask != 0 {
        ((!a) >> 31) as u32 & mask
    } else {
        a as u32
    }
}

/// `AV_CEIL_RSHIFT(a, sh)` for non-negative `a`.
#[inline]
fn ceil_rshift(a: usize, sh: u32) -> usize {
    if sh == 0 {
        a
    } else {
        (a + (1usize << sh) - 1) >> sh
    }
}

// ---------------------------------------------------------------------------
// pixel abstraction (8-bit vs 10/12-bit yuv planes)
// ---------------------------------------------------------------------------

/// Sample access for the yuv planes (`uint8_t` for 8-bit, native-endian
/// `uint16_t` for 10/12-bit). `elem` is an **element** index; the trait
/// multiplies by the sample size internally.
trait Pixel {
    /// `BIT_DEPTH`.
    const DEPTH: i32;
    /// `sizeof(pixel)`.
    const SIZE: usize;
    /// Read one sample (zero-extended) as `i32`.
    fn read(buf: &[u8], elem: usize) -> i32;
    /// Write one sample, clipping with `av_clip_pixel`.
    fn write(buf: &mut [u8], elem: usize, val: i32);
}

/// 8-bit samples (`uint8_t`, `av_clip_uint8`).
struct Px8;

impl Pixel for Px8 {
    const DEPTH: i32 = 8;
    const SIZE: usize = 1;
    #[inline]
    fn read(buf: &[u8], elem: usize) -> i32 {
        buf[elem] as i32
    }
    #[inline]
    fn write(buf: &mut [u8], elem: usize, val: i32) {
        buf[elem] = av_clip_uint8(val);
    }
}

/// 10-bit samples (`uint16_t`, `av_clip_uintp2(x, 10)`).
struct Px10;

impl Pixel for Px10 {
    const DEPTH: i32 = 10;
    const SIZE: usize = 2;
    #[inline]
    fn read(buf: &[u8], elem: usize) -> i32 {
        let b = 2 * elem;
        i32::from(u16::from_ne_bytes([buf[b], buf[b + 1]]))
    }
    #[inline]
    fn write(buf: &mut [u8], elem: usize, val: i32) {
        let v = av_clip_uintp2(val, 10) as u16;
        let b = 2 * elem;
        buf[b..b + 2].copy_from_slice(&v.to_ne_bytes());
    }
}

/// 12-bit samples (`uint16_t`, `av_clip_uintp2(x, 12)`).
struct Px12;

impl Pixel for Px12 {
    const DEPTH: i32 = 12;
    const SIZE: usize = 2;
    #[inline]
    fn read(buf: &[u8], elem: usize) -> i32 {
        let b = 2 * elem;
        i32::from(u16::from_ne_bytes([buf[b], buf[b + 1]]))
    }
    #[inline]
    fn write(buf: &mut [u8], elem: usize, val: i32) {
        let v = av_clip_uintp2(val, 12) as u16;
        let b = 2 * elem;
        buf[b..b + 2].copy_from_slice(&v.to_ne_bytes());
    }
}

/// Chroma subsampling (`SS_W` / `SS_H` and the `avg` macro).
trait Subsampling {
    /// `SS_W` (log2_chroma_w).
    const SS_W: u32;
    /// `SS_H` (log2_chroma_h).
    const SS_H: u32;
    /// `avg(a, b, c, d)` from `colorspacedsp_template.c`.
    fn avg(a: i32, b: i32, c: i32, d: i32) -> i32;
}

/// 4:4:4 (`avg(a,b,c,d) == a`).
struct Ss444;

impl Subsampling for Ss444 {
    const SS_W: u32 = 0;
    const SS_H: u32 = 0;
    #[inline]
    fn avg(a: i32, _b: i32, _c: i32, _d: i32) -> i32 {
        a
    }
}

/// 4:2:2 (`avg(a,b,c,d) == ((a)+(b)+1) >> 1`).
struct Ss422;

impl Subsampling for Ss422 {
    const SS_W: u32 = 1;
    const SS_H: u32 = 0;
    #[inline]
    fn avg(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
        (a + b + 1) >> 1
    }
}

/// 4:2:0 (`avg(a,b,c,d) == ((a)+(b)+(c)+(d)+2) >> 2`).
struct Ss420;

impl Subsampling for Ss420 {
    const SS_W: u32 = 1;
    const SS_H: u32 = 1;
    #[inline]
    fn avg(a: i32, b: i32, c: i32, d: i32) -> i32 {
        (a + b + c + d + 2) >> 2
    }
}

// ---------------------------------------------------------------------------
// callback types (colorspacedsp.h)
// ---------------------------------------------------------------------------

/// `yuv2rgb_fn` (`colorspacedsp.h`).
pub type Yuv2RgbFunc = fn(
    rgb0: &mut [i16],
    rgb1: &mut [i16],
    rgb2: &mut [i16],
    rgb_stride: usize,
    yuv0: &[u8],
    yuv1: &[u8],
    yuv2: &[u8],
    yuv_stride: [usize; 3],
    w: usize,
    h: usize,
    yuv2rgb_coeffs: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
);

/// `rgb2yuv_fn` (`colorspacedsp.h`).
pub type Rgb2YuvFunc = fn(
    yuv0: &mut [u8],
    yuv1: &mut [u8],
    yuv2: &mut [u8],
    yuv_stride: [usize; 3],
    rgb0: &[i16],
    rgb1: &[i16],
    rgb2: &[i16],
    rgb_stride: usize,
    w: usize,
    h: usize,
    rgb2yuv_coeffs: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
);

/// `rgb2yuv_fsb_fn` (`colorspacedsp.h`). `rnd_scratch` rows are full base
/// allocations with a one-element left pad (see module docs).
pub type Rgb2YuvFsbFunc = fn(
    yuv0: &mut [u8],
    yuv1: &mut [u8],
    yuv2: &mut [u8],
    yuv_stride: [usize; 3],
    rgb0: &[i16],
    rgb1: &[i16],
    rgb2: &[i16],
    rgb_stride: usize,
    w: usize,
    h: usize,
    rgb2yuv_coeffs: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
    rnd_scratch: &mut [[&mut [i32]; 2]; 3],
);

/// `yuv2yuv_fn` (`colorspacedsp.h`).
pub type Yuv2YuvFunc = fn(
    dst0: &mut [u8],
    dst1: &mut [u8],
    dst2: &mut [u8],
    dst_stride: [usize; 3],
    src0: &[u8],
    src1: &[u8],
    src2: &[u8],
    src_stride: [usize; 3],
    w: usize,
    h: usize,
    yuv2yuv_coeffs: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[[i16; 8]; 2],
);

/// `multiply3x3` callback (`colorspacedsp.h`).
pub type Multiply3x3Func = fn(
    buf0: &mut [i16],
    buf1: &mut [i16],
    buf2: &mut [i16],
    stride: usize,
    w: usize,
    h: usize,
    m: &[[[i16; 8]; 3]; 3],
);

// ---------------------------------------------------------------------------
// context (colorspacedsp.h)
// ---------------------------------------------------------------------------

/// `ColorSpaceDSPContext` (`colorspacedsp.h`): the kernel dispatch tables.
///
/// Construct with [`ColorSpaceDSPContext::new`] or
/// [`ff_colorspacedsp_init`].
#[derive(Clone, Copy)]
pub struct ColorSpaceDSPContext {
    /// `yuv2rgb[NB_BPP][NB_SS]`.
    pub yuv2rgb: [[Yuv2RgbFunc; NB_SS]; NB_BPP],
    /// `rgb2yuv[NB_BPP][NB_SS]`.
    pub rgb2yuv: [[Rgb2YuvFunc; NB_SS]; NB_BPP],
    /// `rgb2yuv_fsb[NB_BPP][NB_SS]`.
    pub rgb2yuv_fsb: [[Rgb2YuvFsbFunc; NB_SS]; NB_BPP],
    /// `yuv2yuv[NB_BPP /* in */][NB_BPP /* out */][NB_SS]`.
    pub yuv2yuv: [[[Yuv2YuvFunc; NB_SS]; NB_BPP]; NB_BPP],
    /// `multiply3x3`.
    pub multiply3x3: Multiply3x3Func,
}

impl ColorSpaceDSPContext {
    /// Zero-equivalent constructor: run [`ff_colorspacedsp_init`] (the
    /// scalar C init fills every entry).
    pub fn new() -> Self {
        let mut s = Self {
            yuv2rgb: [[yuv2rgb_444p8_c; NB_SS]; NB_BPP],
            rgb2yuv: [[rgb2yuv_444p8_c; NB_SS]; NB_BPP],
            rgb2yuv_fsb: [[rgb2yuv_fsb_444p8_c; NB_SS]; NB_BPP],
            yuv2yuv: [[[yuv2yuv_444p8to8_c; NB_SS]; NB_BPP]; NB_BPP],
            multiply3x3: multiply3x3_c,
        };
        ff_colorspacedsp_init(&mut s);
        s
    }
}

impl Default for ColorSpaceDSPContext {
    fn default() -> Self {
        Self::new()
    }
}

/// `av_cold void ff_colorspacedsp_init(ColorSpaceDSPContext *dsp)` — the
/// scalar C init (no SIMD overrides).
pub fn ff_colorspacedsp_init(dsp: &mut ColorSpaceDSPContext) {
    macro_rules! init_yuv2rgb_fn {
        ($bpp:expr, $f444:path, $f422:path, $f420:path) => {{
            dsp.yuv2rgb[$bpp][SS_444] = $f444;
            dsp.yuv2rgb[$bpp][SS_422] = $f422;
            dsp.yuv2rgb[$bpp][SS_420] = $f420;
        }};
    }
    macro_rules! init_rgb2yuv_fn {
        ($bpp:expr, $f444:path, $f422:path, $f420:path) => {{
            dsp.rgb2yuv[$bpp][SS_444] = $f444;
            dsp.rgb2yuv[$bpp][SS_422] = $f422;
            dsp.rgb2yuv[$bpp][SS_420] = $f420;
        }};
    }
    macro_rules! init_rgb2yuv_fsb_fn {
        ($bpp:expr, $f444:path, $f422:path, $f420:path) => {{
            dsp.rgb2yuv_fsb[$bpp][SS_444] = $f444;
            dsp.rgb2yuv_fsb[$bpp][SS_422] = $f422;
            dsp.rgb2yuv_fsb[$bpp][SS_420] = $f420;
        }};
    }
    macro_rules! init_yuv2yuv_fn {
        ($bpp_in:expr, $bpp_out:expr, $f444:path, $f422:path, $f420:path) => {{
            dsp.yuv2yuv[$bpp_in][$bpp_out][SS_444] = $f444;
            dsp.yuv2yuv[$bpp_in][$bpp_out][SS_422] = $f422;
            dsp.yuv2yuv[$bpp_in][$bpp_out][SS_420] = $f420;
        }};
    }

    init_yuv2rgb_fn!(BPP_8, yuv2rgb_444p8_c, yuv2rgb_422p8_c, yuv2rgb_420p8_c);
    init_yuv2rgb_fn!(BPP_10, yuv2rgb_444p10_c, yuv2rgb_422p10_c, yuv2rgb_420p10_c);
    init_yuv2rgb_fn!(BPP_12, yuv2rgb_444p12_c, yuv2rgb_422p12_c, yuv2rgb_420p12_c);

    init_rgb2yuv_fn!(BPP_8, rgb2yuv_444p8_c, rgb2yuv_422p8_c, rgb2yuv_420p8_c);
    init_rgb2yuv_fn!(BPP_10, rgb2yuv_444p10_c, rgb2yuv_422p10_c, rgb2yuv_420p10_c);
    init_rgb2yuv_fn!(BPP_12, rgb2yuv_444p12_c, rgb2yuv_422p12_c, rgb2yuv_420p12_c);

    init_rgb2yuv_fsb_fn!(BPP_8, rgb2yuv_fsb_444p8_c, rgb2yuv_fsb_422p8_c, rgb2yuv_fsb_420p8_c);
    init_rgb2yuv_fsb_fn!(BPP_10, rgb2yuv_fsb_444p10_c, rgb2yuv_fsb_422p10_c, rgb2yuv_fsb_420p10_c);
    init_rgb2yuv_fsb_fn!(BPP_12, rgb2yuv_fsb_444p12_c, rgb2yuv_fsb_422p12_c, rgb2yuv_fsb_420p12_c);

    init_yuv2yuv_fn!(BPP_8, BPP_8, yuv2yuv_444p8to8_c, yuv2yuv_422p8to8_c, yuv2yuv_420p8to8_c);
    init_yuv2yuv_fn!(BPP_8, BPP_10, yuv2yuv_444p8to10_c, yuv2yuv_422p8to10_c, yuv2yuv_420p8to10_c);
    init_yuv2yuv_fn!(BPP_8, BPP_12, yuv2yuv_444p8to12_c, yuv2yuv_422p8to12_c, yuv2yuv_420p8to12_c);
    init_yuv2yuv_fn!(BPP_10, BPP_8, yuv2yuv_444p10to8_c, yuv2yuv_422p10to8_c, yuv2yuv_420p10to8_c);
    init_yuv2yuv_fn!(BPP_10, BPP_10, yuv2yuv_444p10to10_c, yuv2yuv_422p10to10_c, yuv2yuv_420p10to10_c);
    init_yuv2yuv_fn!(BPP_10, BPP_12, yuv2yuv_444p10to12_c, yuv2yuv_422p10to12_c, yuv2yuv_420p10to12_c);
    init_yuv2yuv_fn!(BPP_12, BPP_8, yuv2yuv_444p12to8_c, yuv2yuv_422p12to8_c, yuv2yuv_420p12to8_c);
    init_yuv2yuv_fn!(BPP_12, BPP_10, yuv2yuv_444p12to10_c, yuv2yuv_422p12to10_c, yuv2yuv_420p12to10_c);
    init_yuv2yuv_fn!(BPP_12, BPP_12, yuv2yuv_444p12to12_c, yuv2yuv_422p12to12_c, yuv2yuv_420p12to12_c);

    dsp.multiply3x3 = multiply3x3_c;
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// Read the four luma samples (`y00`, `y01`, `y10`, `y11`) for one
/// iteration; unused entries (per `SS_W` / `SS_H`) are left 0, matching the
/// C `#if` structure. `base` is the element offset of row `y`, `row1` is
/// `yuv_stride[0] / sizeof(pixel)`.
#[inline]
fn read_luma4<P: Pixel, S: Subsampling>(
    src: &[u8],
    base: usize,
    x: usize,
    row1: usize,
    off: i32,
) -> [i32; 4] {
    let mut o = [0i32; 4];
    o[0] = P::read(src, base + (x << S::SS_W)) - off;
    if S::SS_W == 1 {
        o[1] = P::read(src, base + 2 * x + 1) - off;
        if S::SS_H == 1 {
            o[2] = P::read(src, base + row1 + 2 * x) - off;
            o[3] = P::read(src, base + row1 + 2 * x + 1) - off;
        }
    }
    o
}

/// Read the twelve rgb samples (`r00..b11`) for one iteration; unused
/// entries are left 0. `base` is the element offset of row `y`
/// (`y * rgb_stride * (1 << SS_H)`), `stride` is `rgb_stride` (the second
/// row of a 4:2:0 pair is at `base + stride`).
#[inline]
fn read_rgb12<S: Subsampling>(
    rgb0: &[i16],
    rgb1: &[i16],
    rgb2: &[i16],
    base: usize,
    stride: usize,
    x: usize,
) -> ([i32; 4], [i32; 4], [i32; 4]) {
    let mut r = [0i32; 4];
    let mut g = [0i32; 4];
    let mut b = [0i32; 4];
    r[0] = rgb0[base + (x << S::SS_W)] as i32;
    g[0] = rgb1[base + (x << S::SS_W)] as i32;
    b[0] = rgb2[base + (x << S::SS_W)] as i32;
    if S::SS_W == 1 {
        r[1] = rgb0[base + 2 * x + 1] as i32;
        g[1] = rgb1[base + 2 * x + 1] as i32;
        b[1] = rgb2[base + 2 * x + 1] as i32;
        if S::SS_H == 1 {
            r[2] = rgb0[base + stride + 2 * x] as i32;
            g[2] = rgb1[base + stride + 2 * x] as i32;
            b[2] = rgb2[base + stride + 2 * x] as i32;
            r[3] = rgb0[base + stride + 2 * x + 1] as i32;
            g[3] = rgb1[base + stride + 2 * x + 1] as i32;
            b[3] = rgb2[base + stride + 2 * x + 1] as i32;
        }
    }
    (r, g, b)
}

/// Store four values to an `i16` plane at the `SS_W`/`SS_H`-expanded
/// positions (row `y` base + `stride` for the second row of a 4:2:0 pair).
#[inline]
fn store4<T: Copy>(
    plane: &mut [T],
    base: usize,
    stride: usize,
    x: usize,
    ss_w: u32,
    ss_h: u32,
    v: [T; 4],
) {
    plane[base + (x << ss_w)] = v[0];
    if ss_w == 1 {
        plane[base + 2 * x + 1] = v[1];
        if ss_h == 1 {
            plane[base + stride + 2 * x] = v[2];
            plane[base + stride + 2 * x + 1] = v[3];
        }
    }
}

/// Store four values to a yuv plane (clipping with `av_clip_pixel`).
#[inline]
fn store4_px<P: Pixel>(
    plane: &mut [u8],
    base: usize,
    stride: usize,
    x: usize,
    ss_w: u32,
    ss_h: u32,
    v: [i32; 4],
) {
    P::write(plane, base + (x << ss_w), v[0]);
    if ss_w == 1 {
        P::write(plane, base + 2 * x + 1, v[1]);
        if ss_h == 1 {
            P::write(plane, base + stride + 2 * x, v[2]);
            P::write(plane, base + stride + 2 * x + 1, v[3]);
        }
    }
}

/// `av_clip_int16((y * c0 + c1 * s + rnd) >> sh)` — the one-chroma-term
/// planes (R, B) of `yuv2rgb`.
#[inline]
fn clip1(y: i32, c0: i32, c1: i32, s: i32, rnd: i32, sh: i32) -> i16 {
    av_clip_int16(
        y.wrapping_mul(c0)
            .wrapping_add(c1.wrapping_mul(s))
            .wrapping_add(rnd)
            >> sh,
    )
}

/// `av_clip_int16((y * c0 + c1 * s1 + c2 * s2 + rnd) >> sh)` — the
/// two-chroma-term plane (G) of `yuv2rgb`.
#[inline]
fn clip2(y: i32, c0: i32, c1: i32, s1: i32, c2: i32, s2: i32, rnd: i32, sh: i32) -> i16 {
    av_clip_int16(
        y.wrapping_mul(c0)
            .wrapping_add(c1.wrapping_mul(s1))
            .wrapping_add(c2.wrapping_mul(s2))
            .wrapping_add(rnd)
            >> sh,
    )
}

/// `yuv_offset[0] + ((r * cry + g * cgy + b * cby + rnd) >> sh)`.
#[inline]
fn yval(r: i32, g: i32, b: i32, cry: i32, cgy: i32, cby: i32, rnd: i32, sh: i32, y_off: i32) -> i32 {
    y_off.wrapping_add(
        r.wrapping_mul(cry)
            .wrapping_add(g.wrapping_mul(cgy))
            .wrapping_add(b.wrapping_mul(cby))
            .wrapping_add(rnd)
            >> sh,
    )
}

/// `uv_offset + ((ar * c0 + ag * c1 + ab * c2 + rnd) >> sh)`.
#[inline]
fn uvval(ar: i32, ag: i32, ab: i32, c0: i32, c1: i32, c2: i32, rnd: i32, sh: i32, uv_off: i32) -> i32 {
    uv_off.wrapping_add(
        ar.wrapping_mul(c0)
            .wrapping_add(ag.wrapping_mul(c1))
            .wrapping_add(ab.wrapping_mul(c2))
            .wrapping_add(rnd)
            >> sh,
    )
}

/// `rnd_scratch[row][idx] += (diff * k + 8) >> 4` (one plane's two rows).
#[inline]
fn dither_add(scratch: &mut [&mut [i32]; 2], diff: i32, row: usize, idx: usize, k: i32) {
    scratch[row][idx] = scratch[row][idx].wrapping_add((diff.wrapping_mul(k).wrapping_add(8)) >> 4);
}

/// C `y & !SS_H` (logical not): 444/422 → `y & 1`, 420 → `0`.
#[inline]
fn fsb_row(y: usize, ss_h: u32) -> usize {
    if ss_h == 0 {
        y & 1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// yuv2rgb (colorspacedsp_template.c)
// ---------------------------------------------------------------------------

fn yuv2rgb_impl<P: Pixel, S: Subsampling>(
    rgb0: &mut [i16],
    rgb1: &mut [i16],
    rgb2: &mut [i16],
    rgb_stride: usize,
    yuv0: &[u8],
    yuv1: &[u8],
    yuv2: &[u8],
    yuv_stride: [usize; 3],
    w: usize,
    h: usize,
    yuv2rgb_coeffs: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
) {
    let cy = yuv2rgb_coeffs[0][0][0] as i32;
    let crv = yuv2rgb_coeffs[0][2][0] as i32;
    let cgu = yuv2rgb_coeffs[1][1][0] as i32;
    let cgv = yuv2rgb_coeffs[1][2][0] as i32;
    let cbu = yuv2rgb_coeffs[2][1][0] as i32;
    let sh = P::DEPTH - 1;
    let rnd = 1i32 << (sh - 1);
    let uv_offset = 128i32 << (P::DEPTH - 8);
    let y_off = yuv_offset[0] as i32;
    let w = ceil_rshift(w, S::SS_W);
    let h = ceil_rshift(h, S::SS_H);
    let y0_adv = (yuv_stride[0] * (1usize << S::SS_H)) / P::SIZE;
    let y1_adv = yuv_stride[1] / P::SIZE;
    let y2_adv = yuv_stride[2] / P::SIZE;
    let rgb_adv = rgb_stride * (1usize << S::SS_H);
    let row1 = yuv_stride[0] / P::SIZE;

    for y in 0..h {
        let y0_base = y * y0_adv;
        let y1_base = y * y1_adv;
        let y2_base = y * y2_adv;
        let rgb_base = y * rgb_adv;
        for x in 0..w {
            let [y00, y01, y10, y11] = read_luma4::<P, S>(yuv0, y0_base, x, row1, y_off);
            let u = P::read(yuv1, y1_base + x) - uv_offset;
            let v = P::read(yuv2, y2_base + x) - uv_offset;

            let r = [
                clip1(y00, cy, crv, v, rnd, sh),
                clip1(y01, cy, crv, v, rnd, sh),
                clip1(y10, cy, crv, v, rnd, sh),
                clip1(y11, cy, crv, v, rnd, sh),
            ];
            store4(rgb0, rgb_base, rgb_stride, x, S::SS_W, S::SS_H, r);

            let g = [
                clip2(y00, cy, cgu, u, cgv, v, rnd, sh),
                clip2(y01, cy, cgu, u, cgv, v, rnd, sh),
                clip2(y10, cy, cgu, u, cgv, v, rnd, sh),
                clip2(y11, cy, cgu, u, cgv, v, rnd, sh),
            ];
            store4(rgb1, rgb_base, rgb_stride, x, S::SS_W, S::SS_H, g);

            let b = [
                clip1(y00, cy, cbu, u, rnd, sh),
                clip1(y01, cy, cbu, u, rnd, sh),
                clip1(y10, cy, cbu, u, rnd, sh),
                clip1(y11, cy, cbu, u, rnd, sh),
            ];
            store4(rgb2, rgb_base, rgb_stride, x, S::SS_W, S::SS_H, b);
        }
    }
}

// ---------------------------------------------------------------------------
// rgb2yuv (colorspacedsp_template.c)
// ---------------------------------------------------------------------------

fn rgb2yuv_impl<P: Pixel, S: Subsampling>(
    yuv0: &mut [u8],
    yuv1: &mut [u8],
    yuv2: &mut [u8],
    yuv_stride: [usize; 3],
    rgb0: &[i16],
    rgb1: &[i16],
    rgb2: &[i16],
    rgb_stride: usize,
    w: usize,
    h: usize,
    rgb2yuv_coeffs: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
) {
    let sh = 29 - P::DEPTH;
    let rnd = 1i32 << (sh - 1);
    let cry = rgb2yuv_coeffs[0][0][0] as i32;
    let cgy = rgb2yuv_coeffs[0][1][0] as i32;
    let cby = rgb2yuv_coeffs[0][2][0] as i32;
    let cru = rgb2yuv_coeffs[1][0][0] as i32;
    let cgu = rgb2yuv_coeffs[1][1][0] as i32;
    let cburv = rgb2yuv_coeffs[1][2][0] as i32;
    let cgv = rgb2yuv_coeffs[2][1][0] as i32;
    let cbv = rgb2yuv_coeffs[2][2][0] as i32;
    let s0 = yuv_stride[0] / P::SIZE;
    let s1 = yuv_stride[1] / P::SIZE;
    let s2 = yuv_stride[2] / P::SIZE;
    let uv_offset = 128i32 << (P::DEPTH - 8);
    let y_off = yuv_offset[0] as i32;
    let w = ceil_rshift(w, S::SS_W);
    let h = ceil_rshift(h, S::SS_H);
    let rgb_adv = rgb_stride * (1usize << S::SS_H);

    for y in 0..h {
        let rgb_base = y * rgb_adv;
        let y0_base = y * s0 * (1usize << S::SS_H);
        let y1_base = y * s1;
        let y2_base = y * s2;
        for x in 0..w {
            let (r, g, b) = read_rgb12::<S>(rgb0, rgb1, rgb2, rgb_base, rgb_stride, x);

            let yv = [
                yval(r[0], g[0], b[0], cry, cgy, cby, rnd, sh, y_off),
                yval(r[1], g[1], b[1], cry, cgy, cby, rnd, sh, y_off),
                yval(r[2], g[2], b[2], cry, cgy, cby, rnd, sh, y_off),
                yval(r[3], g[3], b[3], cry, cgy, cby, rnd, sh, y_off),
            ];
            store4_px::<P>(yuv0, y0_base, s0, x, S::SS_W, S::SS_H, yv);

            let ar = S::avg(r[0], r[1], r[2], r[3]);
            let ag = S::avg(g[0], g[1], g[2], g[3]);
            let ab = S::avg(b[0], b[1], b[2], b[3]);
            let u = uvval(ar, ag, ab, cru, cgu, cburv, rnd, sh, uv_offset);
            P::write(yuv1, y1_base + x, u);
            let v = uvval(ar, ag, ab, cburv, cgv, cbv, rnd, sh, uv_offset);
            P::write(yuv2, y2_base + x, v);
        }
    }
}

// ---------------------------------------------------------------------------
// rgb2yuv_fsb (colorspacedsp_template.c) — Floyd–Steinberg dithering
// ---------------------------------------------------------------------------

fn rgb2yuv_fsb_impl<P: Pixel, S: Subsampling>(
    yuv0: &mut [u8],
    yuv1: &mut [u8],
    yuv2: &mut [u8],
    yuv_stride: [usize; 3],
    rgb0: &[i16],
    rgb1: &[i16],
    rgb2: &[i16],
    rgb_stride: usize,
    w: usize,
    h: usize,
    rgb2yuv_coeffs: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
    rnd_scratch: &mut [[&mut [i32]; 2]; 3],
) {
    let sh = 29 - P::DEPTH;
    let rnd = 1i32 << (sh - 1);
    let cry = rgb2yuv_coeffs[0][0][0] as i32;
    let cgy = rgb2yuv_coeffs[0][1][0] as i32;
    let cby = rgb2yuv_coeffs[0][2][0] as i32;
    let cru = rgb2yuv_coeffs[1][0][0] as i32;
    let cgu = rgb2yuv_coeffs[1][1][0] as i32;
    let cburv = rgb2yuv_coeffs[1][2][0] as i32;
    let cgv = rgb2yuv_coeffs[2][1][0] as i32;
    let cbv = rgb2yuv_coeffs[2][2][0] as i32;
    let s0 = yuv_stride[0] / P::SIZE;
    let s1 = yuv_stride[1] / P::SIZE;
    let s2 = yuv_stride[2] / P::SIZE;
    let uv_offset = 128i32 << (P::DEPTH - 8);
    let y_off = yuv_offset[0] as i32;
    let mask = (1i32 << sh) - 1;

    // The luma scratch is initialised with the ORIGINAL w (before the
    // AV_CEIL_RSHIFT), the chroma scratch after it (C order).
    for x in 0..w {
        rnd_scratch[0][0][x + 1] = rnd;
        rnd_scratch[0][1][x + 1] = rnd;
    }
    let w = ceil_rshift(w, S::SS_W);
    let h = ceil_rshift(h, S::SS_H);
    for x in 0..w {
        rnd_scratch[1][0][x + 1] = rnd;
        rnd_scratch[1][1][x + 1] = rnd;
        rnd_scratch[2][0][x + 1] = rnd;
        rnd_scratch[2][1][x + 1] = rnd;
    }

    let rgb_adv = rgb_stride * (1usize << S::SS_H);
    for y in 0..h {
        let rgb_base = y * rgb_adv;
        let y0_base = y * s0 * (1usize << S::SS_H);
        let y1_base = y * s1;
        let y2_base = y * s2;
        for x in 0..w {
            let (r, g, b) = read_rgb12::<S>(rgb0, rgb1, rgb2, rgb_base, rgb_stride, x);
            let row = fsb_row(y, S::SS_H);
            let other = 1 - row;

            // Y00
            let idx = x << S::SS_W;
            let y00 = r[0]
                .wrapping_mul(cry)
                .wrapping_add(g[0].wrapping_mul(cgy))
                .wrapping_add(b[0].wrapping_mul(cby))
                .wrapping_add(rnd_scratch[0][row][idx + 1]);
            let diff = (y00 & mask) - rnd;
            P::write(yuv0, y0_base + idx, y_off.wrapping_add(y00 >> sh));
            dither_add(&mut rnd_scratch[0], diff, row, idx + 2, 7);
            dither_add(&mut rnd_scratch[0], diff, other, idx, 3);
            dither_add(&mut rnd_scratch[0], diff, other, idx + 1, 5);
            dither_add(&mut rnd_scratch[0], diff, other, idx + 2, 1);
            rnd_scratch[0][row][idx + 1] = rnd;

            if S::SS_W == 1 {
                // Y01
                let idx = 2 * x + 1;
                let y01 = r[1]
                    .wrapping_mul(cry)
                    .wrapping_add(g[1].wrapping_mul(cgy))
                    .wrapping_add(b[1].wrapping_mul(cby))
                    .wrapping_add(rnd_scratch[0][row][idx + 1]);
                let diff = (y01 & mask) - rnd;
                P::write(yuv0, y0_base + idx, y_off.wrapping_add(y01 >> sh));
                dither_add(&mut rnd_scratch[0], diff, row, idx + 2, 7);
                dither_add(&mut rnd_scratch[0], diff, other, idx, 3);
                dither_add(&mut rnd_scratch[0], diff, other, idx + 1, 5);
                dither_add(&mut rnd_scratch[0], diff, other, idx + 2, 1);
                rnd_scratch[0][row][idx + 1] = rnd;

                if S::SS_H == 1 {
                    // Y10 (scratch rows hardcoded [1] / [0] in C)
                    let idx = 2 * x;
                    let y10 = r[2]
                        .wrapping_mul(cry)
                        .wrapping_add(g[2].wrapping_mul(cgy))
                        .wrapping_add(b[2].wrapping_mul(cby))
                        .wrapping_add(rnd_scratch[0][1][idx + 1]);
                    let diff = (y10 & mask) - rnd;
                    P::write(yuv0, y0_base + s0 + idx, y_off.wrapping_add(y10 >> sh));
                    dither_add(&mut rnd_scratch[0], diff, 1, idx + 2, 7);
                    dither_add(&mut rnd_scratch[0], diff, 0, idx, 3);
                    dither_add(&mut rnd_scratch[0], diff, 0, idx + 1, 5);
                    dither_add(&mut rnd_scratch[0], diff, 0, idx + 2, 1);
                    rnd_scratch[0][1][idx + 1] = rnd;

                    // Y11
                    let idx = 2 * x + 1;
                    let y11 = r[3]
                        .wrapping_mul(cry)
                        .wrapping_add(g[3].wrapping_mul(cgy))
                        .wrapping_add(b[3].wrapping_mul(cby))
                        .wrapping_add(rnd_scratch[0][1][idx + 1]);
                    let diff = (y11 & mask) - rnd;
                    P::write(yuv0, y0_base + s0 + idx, y_off.wrapping_add(y11 >> sh));
                    dither_add(&mut rnd_scratch[0], diff, 1, idx + 2, 7);
                    dither_add(&mut rnd_scratch[0], diff, 0, idx, 3);
                    dither_add(&mut rnd_scratch[0], diff, 0, idx + 1, 5);
                    dither_add(&mut rnd_scratch[0], diff, 0, idx + 2, 1);
                    rnd_scratch[0][1][idx + 1] = rnd;
                }
            }

            // U
            let ar = S::avg(r[0], r[1], r[2], r[3]);
            let ag = S::avg(g[0], g[1], g[2], g[3]);
            let ab = S::avg(b[0], b[1], b[2], b[3]);
            let uv_row = y & 1;
            let uv_other = 1 - uv_row;
            let u = ar
                .wrapping_mul(cru)
                .wrapping_add(ag.wrapping_mul(cgu))
                .wrapping_add(ab.wrapping_mul(cburv))
                .wrapping_add(rnd_scratch[1][uv_row][x + 1]);
            let diff = (u & mask) - rnd;
            P::write(yuv1, y1_base + x, uv_offset.wrapping_add(u >> sh));
            dither_add(&mut rnd_scratch[1], diff, uv_row, x + 2, 7);
            dither_add(&mut rnd_scratch[1], diff, uv_other, x, 3);
            dither_add(&mut rnd_scratch[1], diff, uv_other, x + 1, 5);
            dither_add(&mut rnd_scratch[1], diff, uv_other, x + 2, 1);
            rnd_scratch[1][uv_row][x + 1] = rnd;

            // V
            let v = ar
                .wrapping_mul(cburv)
                .wrapping_add(ag.wrapping_mul(cgv))
                .wrapping_add(ab.wrapping_mul(cbv))
                .wrapping_add(rnd_scratch[2][uv_row][x + 1]);
            let diff = (v & mask) - rnd;
            P::write(yuv2, y2_base + x, uv_offset.wrapping_add(v >> sh));
            dither_add(&mut rnd_scratch[2], diff, uv_row, x + 2, 7);
            dither_add(&mut rnd_scratch[2], diff, uv_other, x, 3);
            dither_add(&mut rnd_scratch[2], diff, uv_other, x + 1, 5);
            dither_add(&mut rnd_scratch[2], diff, uv_other, x + 2, 1);
            rnd_scratch[2][uv_row][x + 1] = rnd;
        }
    }
}

// ---------------------------------------------------------------------------
// yuv2yuv (colorspacedsp_yuv2yuv_template.c)
// ---------------------------------------------------------------------------

fn yuv2yuv_impl<PIn: Pixel, POut: Pixel, S: Subsampling>(
    dst0: &mut [u8],
    dst1: &mut [u8],
    dst2: &mut [u8],
    dst_stride: [usize; 3],
    src0: &[u8],
    src1: &[u8],
    src2: &[u8],
    src_stride: [usize; 3],
    w: usize,
    h: usize,
    c: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[[i16; 8]; 2],
) {
    let sh = 14 + PIn::DEPTH - POut::DEPTH;
    let rnd = 1i32 << (sh - 1);
    let y_off_in = yuv_offset[0][0] as i32;
    let y_off_out = (yuv_offset[1][0] as i32) << sh;
    let uv_off_in = 128i32 << (PIn::DEPTH - 8);
    let uv_off_out = rnd.wrapping_add(128i32 << ((POut::DEPTH - 8 + sh) as u32));
    let cyy = c[0][0][0] as i32;
    let cyu = c[0][1][0] as i32;
    let cyv = c[0][2][0] as i32;
    let cuu = c[1][1][0] as i32;
    let cuv = c[1][2][0] as i32;
    let cvu = c[2][1][0] as i32;
    let cvv = c[2][2][0] as i32;
    let ds0 = dst_stride[0] / POut::SIZE;
    let ds1 = dst_stride[1] / POut::SIZE;
    let ds2 = dst_stride[2] / POut::SIZE;
    let ss0 = src_stride[0] / PIn::SIZE;
    let ss1 = src_stride[1] / PIn::SIZE;
    let ss2 = src_stride[2] / PIn::SIZE;
    // C advances the luma pointers by `(stride * (1 << SS_H)) / sizeof(pixel)`
    // (division on the PRODUCT, unlike the chroma pointers' `stride /
    // sizeof(pixel)`); reproduce that literally so odd byte strides truncate
    // identically.
    let ds0_adv = (dst_stride[0] * (1usize << S::SS_H)) / POut::SIZE;
    let ss0_adv = (src_stride[0] * (1usize << S::SS_H)) / PIn::SIZE;
    let w = ceil_rshift(w, S::SS_W);
    let h = ceil_rshift(h, S::SS_H);

    for y in 0..h {
        let dst0_base = y * ds0_adv;
        let dst1_base = y * ds1;
        let dst2_base = y * ds2;
        let src0_base = y * ss0_adv;
        let src1_base = y * ss1;
        let src2_base = y * ss2;
        for x in 0..w {
            let [y00, y01, y10, y11] = read_luma4::<PIn, S>(src0, src0_base, x, ss0, y_off_in);
            let u = PIn::read(src1, src1_base + x) - uv_off_in;
            let v = PIn::read(src2, src2_base + x) - uv_off_in;
            let uv_val = cyu
                .wrapping_mul(u)
                .wrapping_add(cyv.wrapping_mul(v))
                .wrapping_add(rnd)
                .wrapping_add(y_off_out);

            let d0 = [
                (cyy.wrapping_mul(y00).wrapping_add(uv_val)) >> sh,
                (cyy.wrapping_mul(y01).wrapping_add(uv_val)) >> sh,
                (cyy.wrapping_mul(y10).wrapping_add(uv_val)) >> sh,
                (cyy.wrapping_mul(y11).wrapping_add(uv_val)) >> sh,
            ];
            store4_px::<POut>(dst0, dst0_base, ds0, x, S::SS_W, S::SS_H, d0);

            let d1 = (u.wrapping_mul(cuu).wrapping_add(v.wrapping_mul(cuv)).wrapping_add(uv_off_out)) >> sh;
            POut::write(dst1, dst1_base + x, d1);
            let d2 = (u.wrapping_mul(cvu).wrapping_add(v.wrapping_mul(cvv)).wrapping_add(uv_off_out)) >> sh;
            POut::write(dst2, dst2_base + x, d2);
        }
    }
}

// ---------------------------------------------------------------------------
// multiply3x3 (colorspacedsp.c)
// ---------------------------------------------------------------------------

/// `static void multiply3x3_c(int16_t *buf[3], ptrdiff_t stride, int w,
/// int h, const int16_t m[3][3][8])` — in-place 3x3 matrix multiplication
/// on the internal 15bpp RGB data.
pub fn multiply3x3_c(
    buf0: &mut [i16],
    buf1: &mut [i16],
    buf2: &mut [i16],
    stride: usize,
    w: usize,
    h: usize,
    m: &[[[i16; 8]; 3]; 3],
) {
    let m00 = m[0][0][0] as i32;
    let m01 = m[0][1][0] as i32;
    let m02 = m[0][2][0] as i32;
    let m10 = m[1][0][0] as i32;
    let m11 = m[1][1][0] as i32;
    let m12 = m[1][2][0] as i32;
    let m20 = m[2][0][0] as i32;
    let m21 = m[2][1][0] as i32;
    let m22 = m[2][2][0] as i32;
    for y in 0..h {
        let row = y * stride;
        for x in 0..w {
            let v0 = buf0[row + x] as i32;
            let v1 = buf1[row + x] as i32;
            let v2 = buf2[row + x] as i32;
            buf0[row + x] = av_clip_int16(
                m00.wrapping_mul(v0)
                    .wrapping_add(m01.wrapping_mul(v1))
                    .wrapping_add(m02.wrapping_mul(v2))
                    .wrapping_add(8192)
                    >> 14,
            );
            buf1[row + x] = av_clip_int16(
                m10.wrapping_mul(v0)
                    .wrapping_add(m11.wrapping_mul(v1))
                    .wrapping_add(m12.wrapping_mul(v2))
                    .wrapping_add(8192)
                    >> 14,
            );
            buf2[row + x] = av_clip_int16(
                m20.wrapping_mul(v0)
                    .wrapping_add(m21.wrapping_mul(v1))
                    .wrapping_add(m22.wrapping_mul(v2))
                    .wrapping_add(8192)
                    >> 14,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// public instantiations (macro-generated, one per C kernel)
// ---------------------------------------------------------------------------

macro_rules! def_yuv2rgb {
    ($(($px:ty, $ss:ty, $name:ident, $cname:literal)),* $(,)?) => {$(
        #[doc = concat!("Port of `", $cname, "` (static in `colorspacedsp_template.c`).")]
        pub fn $name(
            rgb0: &mut [i16],
            rgb1: &mut [i16],
            rgb2: &mut [i16],
            rgb_stride: usize,
            yuv0: &[u8],
            yuv1: &[u8],
            yuv2: &[u8],
            yuv_stride: [usize; 3],
            w: usize,
            h: usize,
            yuv2rgb_coeffs: &[[[i16; 8]; 3]; 3],
            yuv_offset: &[i16; 8],
        ) {
            yuv2rgb_impl::<$px, $ss>(
                rgb0, rgb1, rgb2, rgb_stride, yuv0, yuv1, yuv2, yuv_stride, w, h,
                yuv2rgb_coeffs, yuv_offset,
            )
        }
    )*};
}

macro_rules! def_rgb2yuv {
    ($(($px:ty, $ss:ty, $name:ident, $cname:literal)),* $(,)?) => {$(
        #[doc = concat!("Port of `", $cname, "` (static in `colorspacedsp_template.c`).")]
        pub fn $name(
            yuv0: &mut [u8],
            yuv1: &mut [u8],
            yuv2: &mut [u8],
            yuv_stride: [usize; 3],
            rgb0: &[i16],
            rgb1: &[i16],
            rgb2: &[i16],
            rgb_stride: usize,
            w: usize,
            h: usize,
            rgb2yuv_coeffs: &[[[i16; 8]; 3]; 3],
            yuv_offset: &[i16; 8],
        ) {
            rgb2yuv_impl::<$px, $ss>(
                yuv0, yuv1, yuv2, yuv_stride, rgb0, rgb1, rgb2, rgb_stride, w, h,
                rgb2yuv_coeffs, yuv_offset,
            )
        }
    )*};
}

macro_rules! def_rgb2yuv_fsb {
    ($(($px:ty, $ss:ty, $name:ident, $cname:literal)),* $(,)?) => {$(
        #[doc = concat!("Port of `", $cname, "` (static in `colorspacedsp_template.c`).")]
        pub fn $name(
            yuv0: &mut [u8],
            yuv1: &mut [u8],
            yuv2: &mut [u8],
            yuv_stride: [usize; 3],
            rgb0: &[i16],
            rgb1: &[i16],
            rgb2: &[i16],
            rgb_stride: usize,
            w: usize,
            h: usize,
            rgb2yuv_coeffs: &[[[i16; 8]; 3]; 3],
            yuv_offset: &[i16; 8],
            rnd_scratch: &mut [[&mut [i32]; 2]; 3],
        ) {
            rgb2yuv_fsb_impl::<$px, $ss>(
                yuv0, yuv1, yuv2, yuv_stride, rgb0, rgb1, rgb2, rgb_stride, w, h,
                rgb2yuv_coeffs, yuv_offset, rnd_scratch,
            )
        }
    )*};
}

macro_rules! def_yuv2yuv {
    ($(($pin:ty, $pout:ty, $ss:ty, $name:ident, $cname:literal)),* $(,)?) => {$(
        #[doc = concat!("Port of `", $cname, "` (static in `colorspacedsp_yuv2yuv_template.c`).")]
        pub fn $name(
            dst0: &mut [u8],
            dst1: &mut [u8],
            dst2: &mut [u8],
            dst_stride: [usize; 3],
            src0: &[u8],
            src1: &[u8],
            src2: &[u8],
            src_stride: [usize; 3],
            w: usize,
            h: usize,
            yuv2yuv_coeffs: &[[[i16; 8]; 3]; 3],
            yuv_offset: &[[i16; 8]; 2],
        ) {
            yuv2yuv_impl::<$pin, $pout, $ss>(
                dst0, dst1, dst2, dst_stride, src0, src1, src2, src_stride, w, h,
                yuv2yuv_coeffs, yuv_offset,
            )
        }
    )*};
}

def_yuv2rgb!(
    (Px8, Ss444, yuv2rgb_444p8_c, "yuv2rgb_444p8_c"),
    (Px8, Ss422, yuv2rgb_422p8_c, "yuv2rgb_422p8_c"),
    (Px8, Ss420, yuv2rgb_420p8_c, "yuv2rgb_420p8_c"),
    (Px10, Ss444, yuv2rgb_444p10_c, "yuv2rgb_444p10_c"),
    (Px10, Ss422, yuv2rgb_422p10_c, "yuv2rgb_422p10_c"),
    (Px10, Ss420, yuv2rgb_420p10_c, "yuv2rgb_420p10_c"),
    (Px12, Ss444, yuv2rgb_444p12_c, "yuv2rgb_444p12_c"),
    (Px12, Ss422, yuv2rgb_422p12_c, "yuv2rgb_422p12_c"),
    (Px12, Ss420, yuv2rgb_420p12_c, "yuv2rgb_420p12_c"),
);

def_rgb2yuv!(
    (Px8, Ss444, rgb2yuv_444p8_c, "rgb2yuv_444p8_c"),
    (Px8, Ss422, rgb2yuv_422p8_c, "rgb2yuv_422p8_c"),
    (Px8, Ss420, rgb2yuv_420p8_c, "rgb2yuv_420p8_c"),
    (Px10, Ss444, rgb2yuv_444p10_c, "rgb2yuv_444p10_c"),
    (Px10, Ss422, rgb2yuv_422p10_c, "rgb2yuv_422p10_c"),
    (Px10, Ss420, rgb2yuv_420p10_c, "rgb2yuv_420p10_c"),
    (Px12, Ss444, rgb2yuv_444p12_c, "rgb2yuv_444p12_c"),
    (Px12, Ss422, rgb2yuv_422p12_c, "rgb2yuv_422p12_c"),
    (Px12, Ss420, rgb2yuv_420p12_c, "rgb2yuv_420p12_c"),
);

def_rgb2yuv_fsb!(
    (Px8, Ss444, rgb2yuv_fsb_444p8_c, "rgb2yuv_fsb_444p8_c"),
    (Px8, Ss422, rgb2yuv_fsb_422p8_c, "rgb2yuv_fsb_422p8_c"),
    (Px8, Ss420, rgb2yuv_fsb_420p8_c, "rgb2yuv_fsb_420p8_c"),
    (Px10, Ss444, rgb2yuv_fsb_444p10_c, "rgb2yuv_fsb_444p10_c"),
    (Px10, Ss422, rgb2yuv_fsb_422p10_c, "rgb2yuv_fsb_422p10_c"),
    (Px10, Ss420, rgb2yuv_fsb_420p10_c, "rgb2yuv_fsb_420p10_c"),
    (Px12, Ss444, rgb2yuv_fsb_444p12_c, "rgb2yuv_fsb_444p12_c"),
    (Px12, Ss422, rgb2yuv_fsb_422p12_c, "rgb2yuv_fsb_422p12_c"),
    (Px12, Ss420, rgb2yuv_fsb_420p12_c, "rgb2yuv_fsb_420p12_c"),
);

def_yuv2yuv!(
    (Px8, Px8, Ss444, yuv2yuv_444p8to8_c, "yuv2yuv_444p8to8_c"),
    (Px8, Px8, Ss422, yuv2yuv_422p8to8_c, "yuv2yuv_422p8to8_c"),
    (Px8, Px8, Ss420, yuv2yuv_420p8to8_c, "yuv2yuv_420p8to8_c"),
    (Px8, Px10, Ss444, yuv2yuv_444p8to10_c, "yuv2yuv_444p8to10_c"),
    (Px8, Px10, Ss422, yuv2yuv_422p8to10_c, "yuv2yuv_422p8to10_c"),
    (Px8, Px10, Ss420, yuv2yuv_420p8to10_c, "yuv2yuv_420p8to10_c"),
    (Px8, Px12, Ss444, yuv2yuv_444p8to12_c, "yuv2yuv_444p8to12_c"),
    (Px8, Px12, Ss422, yuv2yuv_422p8to12_c, "yuv2yuv_422p8to12_c"),
    (Px8, Px12, Ss420, yuv2yuv_420p8to12_c, "yuv2yuv_420p8to12_c"),
    (Px10, Px8, Ss444, yuv2yuv_444p10to8_c, "yuv2yuv_444p10to8_c"),
    (Px10, Px8, Ss422, yuv2yuv_422p10to8_c, "yuv2yuv_422p10to8_c"),
    (Px10, Px8, Ss420, yuv2yuv_420p10to8_c, "yuv2yuv_420p10to8_c"),
    (Px10, Px10, Ss444, yuv2yuv_444p10to10_c, "yuv2yuv_444p10to10_c"),
    (Px10, Px10, Ss422, yuv2yuv_422p10to10_c, "yuv2yuv_422p10to10_c"),
    (Px10, Px10, Ss420, yuv2yuv_420p10to10_c, "yuv2yuv_420p10to10_c"),
    (Px10, Px12, Ss444, yuv2yuv_444p10to12_c, "yuv2yuv_444p10to12_c"),
    (Px10, Px12, Ss422, yuv2yuv_422p10to12_c, "yuv2yuv_422p10to12_c"),
    (Px10, Px12, Ss420, yuv2yuv_420p10to12_c, "yuv2yuv_420p10to12_c"),
    (Px12, Px8, Ss444, yuv2yuv_444p12to8_c, "yuv2yuv_444p12to8_c"),
    (Px12, Px8, Ss422, yuv2yuv_422p12to8_c, "yuv2yuv_422p12to8_c"),
    (Px12, Px8, Ss420, yuv2yuv_420p12to8_c, "yuv2yuv_420p12to8_c"),
    (Px12, Px10, Ss444, yuv2yuv_444p12to10_c, "yuv2yuv_444p12to10_c"),
    (Px12, Px10, Ss422, yuv2yuv_422p12to10_c, "yuv2yuv_422p12to10_c"),
    (Px12, Px10, Ss420, yuv2yuv_420p12to10_c, "yuv2yuv_420p12to10_c"),
    (Px12, Px12, Ss444, yuv2yuv_444p12to12_c, "yuv2yuv_444p12to12_c"),
    (Px12, Px12, Ss422, yuv2yuv_422p12to12_c, "yuv2yuv_422p12to12_c"),
    (Px12, Px12, Ss420, yuv2yuv_420p12to12_c, "yuv2yuv_420p12to12_c"),
);
