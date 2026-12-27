//! VP9 loop filter — port of `libavcodec/vp9lpf.c` (C reference paths).
//!
//! Clean-room 1:1 Rust port of FFmpeg release/9.1:
//!   * `libavcodec/vp9lpf.c` — `filter_plane_cols`, `filter_plane_rows`,
//!     `ff_vp9_loopfilter_sb` (the per-superblock loop-filter driver).
//!   * `libavcodec/vp9dsp_template.c` — the scalar `loop_filter` kernels the
//!     driver dispatches through `VP9DSPContext` (`BIT_DEPTH == 8`), since
//!     `vp9lpf.c` calls them via `s->dsp.loop_filter_*`.
//!
//! The C file works on raw `uint8_t *` into an `AVFrame` plane.  Rust has no
//! pointer arithmetic, so a plane is represented by [`Plane`]: a `Vec<u8>`
//! with a guard margin on every side (mirroring the padding FFmpeg's frame
//! buffers provide) and the visible origin at [`Plane::origin`].  Every kernel
//! takes the whole plane buffer plus the *byte index* of the edge's `q0`
//! pixel; all reads/writes go through bounds-checked [`lf_ld`]/[`lf_st`]
//! helpers, which is a safety net only — for valid inputs the guard margin
//! makes every access in-bounds.
//!
//! All arithmetic is the exact 8-bit integer math of the C reference
//! (`av_clip_intp2`, `av_clip_pixel`, wrapping two's-complement shifts).
//!
//! Limits (matching the crate's VP9 decoder):
//!   * only 8-bit (`bytesperpixel == 1`) is supported; high bit depth is out
//!     of scope.
//!   * scalar C reference only; no SIMD kernels are ported.
//!   * the C `av_assert2` consistency checks are debug-only and do not affect
//!     output, so they are intentionally not reproduced.

#![allow(clippy::all, clippy::pedantic)]

// ============================================================================
// vp9dec.h types
// ============================================================================

/// `VP9Filter` (libavcodec/vp9dec.h).
#[derive(Clone, Copy)]
pub struct Vp9Filter {
    pub level: [u8; 8 * 8],
    /// `mask[0=y, 1=uv][0=col, 1=row][8 rows][4: 0=16, 1=8, 2=4, 3=inner4]`
    pub mask: [[[[u8; 4]; 8]; 2]; 2],
}

impl Default for Vp9Filter {
    fn default() -> Self {
        Self {
            level: [0; 8 * 8],
            mask: [[[[0; 4]; 8]; 2]; 2],
        }
    }
}

/// `VP9Context.filter_lut` (libavcodec/vp9dec.h).
#[derive(Clone, Copy)]
pub struct FilterLut {
    pub lim_lut: [u8; 64],
    pub mblim_lut: [u8; 64],
}

impl Default for FilterLut {
    fn default() -> Self {
        Self {
            lim_lut: [0; 64],
            mblim_lut: [0; 64],
        }
    }
}

/// The subset of `VP9Context` (libavcodec/vp9dec.h) that `vp9lpf.c` reads.
#[derive(Clone, Copy)]
pub struct Vp9LpfContext {
    pub bytesperpixel: u8,
    pub ss_h: u8,
    pub ss_v: u8,
    pub filter_lut: FilterLut,
    pub dsp: Vp9Dsp,
}

impl Default for Vp9LpfContext {
    fn default() -> Self {
        Self {
            bytesperpixel: 1,
            ss_h: 0,
            ss_v: 0,
            filter_lut: FilterLut::default(),
            dsp: Vp9Dsp::default(),
        }
    }
}

// ============================================================================
// vp9dsp_template.c loop-filter kernels (BIT_DEPTH == 8)
// ============================================================================

/// Kernel signature, mirroring the C
/// `void (*)(uint8_t *dst, ptrdiff_t stride, int mb_lim, int lim, int hev_thr)`:
/// `(plane buffer, byte index of q0, line stride in bytes, mb_lim, lim, hev_thr)`.
pub type LfFn = fn(&mut [u8], isize, isize, i32, i32, i32);

/// `VP9DSPContext` loop-filter subset (libavcodec/vp9dsp.h).
#[derive(Clone, Copy)]
pub struct Vp9Dsp {
    /// `[width 0=4, 1=8, 2=16][0=col-edge(h), 1=row-edge(v)]`
    pub loop_filter_8: [[LfFn; 2]; 3],
    /// `[0=col-edge(h), 1=row-edge(v)]`
    pub loop_filter_16: [LfFn; 2],
    /// `[width1 0=4, 1=8][width2 0=4, 1=8][0=col-edge(h), 1=row-edge(v)]`
    pub loop_filter_mix2: [[[LfFn; 2]; 2]; 2],
}

impl Default for Vp9Dsp {
    fn default() -> Self {
        // vp9dsp_loopfilter_init()
        Self {
            loop_filter_8: [
                [loop_filter_h_4_8, loop_filter_v_4_8],
                [loop_filter_h_8_8, loop_filter_v_8_8],
                [loop_filter_h_16_8, loop_filter_v_16_8],
            ],
            loop_filter_16: [loop_filter_h_16_16, loop_filter_v_16_16],
            loop_filter_mix2: [
                [
                    [loop_filter_h_44_16, loop_filter_v_44_16],
                    [loop_filter_h_48_16, loop_filter_v_48_16],
                ],
                [
                    [loop_filter_h_84_16, loop_filter_v_84_16],
                    [loop_filter_h_88_16, loop_filter_v_88_16],
                ],
            ],
        }
    }
}

/// Bounds-checked plane read (safety net; valid inputs never hit the fallback).
#[inline]
fn lf_ld(buf: &[u8], i: isize) -> u8 {
    if i < 0 {
        return 0;
    }
    buf.get(i as usize).copied().unwrap_or(0)
}

/// Bounds-checked plane write (safety net; valid inputs never hit the fallback).
#[inline]
fn lf_st(buf: &mut [u8], i: isize, v: u8) {
    if i >= 0 {
        if let Some(p) = buf.get_mut(i as usize) {
            *p = v;
        }
    }
}

/// `av_clip_pixel` (libavutil/common.h) for 8-bit.
#[inline]
fn clip_pixel(a: i32) -> u8 {
    if a & !255 != 0 {
        ((-a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clip_intp2` (libavutil/common.h) for `p == 7`.
#[inline]
fn clip_intp2(a: i32) -> i32 {
    if ((a as u32).wrapping_add(128) & !255) != 0 {
        (a >> 31) ^ 127
    } else {
        a
    }
}

/// `!!(byte & x)` as a 0/1 index.
#[inline]
fn bit(v: u8, x: u32) -> usize {
    usize::from(u32::from(v) & x != 0)
}

/// `loop_filter()` from vp9dsp_template.c (BIT_DEPTH == 8).
///
/// `base` is the byte index of `q0`; `stridea` advances one filtered line
/// (or pixel) per iteration, `strideb` steps across the edge.
#[allow(clippy::too_many_arguments)]
fn loop_filter(
    dst: &mut [u8],
    base: isize,
    e: i32,
    i: i32,
    h: i32,
    stridea: isize,
    strideb: isize,
    wd: usize,
) {
    // F = 1 << (BIT_DEPTH - 8) = 1; E/I/H are not shifted for 8-bit.
    for n in 0..8 {
        let o = base + n as isize * stridea;
        let p3 = i32::from(lf_ld(dst, o - 4 * strideb));
        let p2 = i32::from(lf_ld(dst, o - 3 * strideb));
        let p1 = i32::from(lf_ld(dst, o - 2 * strideb));
        let p0 = i32::from(lf_ld(dst, o - strideb));
        let q0 = i32::from(lf_ld(dst, o));
        let q1 = i32::from(lf_ld(dst, o + strideb));
        let q2 = i32::from(lf_ld(dst, o + 2 * strideb));
        let q3 = i32::from(lf_ld(dst, o + 3 * strideb));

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
            p7 = i32::from(lf_ld(dst, o - 8 * strideb));
            p6 = i32::from(lf_ld(dst, o - 7 * strideb));
            p5 = i32::from(lf_ld(dst, o - 6 * strideb));
            p4 = i32::from(lf_ld(dst, o - 5 * strideb));
            q4 = i32::from(lf_ld(dst, o + 4 * strideb));
            q5 = i32::from(lf_ld(dst, o + 5 * strideb));
            q6 = i32::from(lf_ld(dst, o + 6 * strideb));
            q7 = i32::from(lf_ld(dst, o + 7 * strideb));

            flat8out = (p7 - p0).abs() <= 1
                && (p6 - p0).abs() <= 1
                && (p5 - p0).abs() <= 1
                && (p4 - p0).abs() <= 1
                && (q4 - q0).abs() <= 1
                && (q5 - q0).abs() <= 1
                && (q6 - q0).abs() <= 1
                && (q7 - q0).abs() <= 1;
        }

        if wd >= 8 {
            flat8in = (p3 - p0).abs() <= 1
                && (p2 - p0).abs() <= 1
                && (p1 - p0).abs() <= 1
                && (q1 - q0).abs() <= 1
                && (q2 - q0).abs() <= 1
                && (q3 - q0).abs() <= 1;
        }

        if wd >= 16 && flat8out && flat8in {
            lf_st(
                dst,
                o - 7 * strideb,
                ((p7 + p7 + p7 + p7 + p7 + p7 + p7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o - 6 * strideb,
                ((p7 + p7 + p7 + p7 + p7 + p7 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0 + q1
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o - 5 * strideb,
                ((p7 + p7 + p7 + p7 + p7 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + q1 + q2
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o - 4 * strideb,
                ((p7 + p7 + p7 + p7 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + q2 + q3
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o - 3 * strideb,
                ((p7 + p7 + p7 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + q3 + q4
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o - 2 * strideb,
                ((p7 + p7 + p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + q4 + q5
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o - strideb,
                ((p7 + p6 + p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + q5 + q6
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o,
                ((p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + q6 + q7
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o + strideb,
                ((p5 + p4 + p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + q7 + q7
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o + 2 * strideb,
                ((p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 + q7 + q7
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o + 3 * strideb,
                ((p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 + q7 + q7 + q7
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o + 4 * strideb,
                ((p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 + q7 + q7 + q7 + q7
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o + 5 * strideb,
                ((p1 + p0 + q0 + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 + q7 + q7 + q7 + q7 + q7
                    + 8)
                    >> 4) as u8,
            );
            lf_st(
                dst,
                o + 6 * strideb,
                ((p0 + q0 + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 + q7 + q7 + q7 + q7 + q7 + q7
                    + 8)
                    >> 4) as u8,
            );
        } else if wd >= 8 && flat8in {
            lf_st(
                dst,
                o - 3 * strideb,
                ((p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3) as u8,
            );
            lf_st(
                dst,
                o - 2 * strideb,
                ((p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3) as u8,
            );
            lf_st(
                dst,
                o - strideb,
                ((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3) as u8,
            );
            lf_st(
                dst,
                o,
                ((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3) as u8,
            );
            lf_st(
                dst,
                o + strideb,
                ((p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3) as u8,
            );
            lf_st(
                dst,
                o + 2 * strideb,
                ((p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3) as u8,
            );
        } else {
            let hev = (p1 - p0).abs() > h || (q1 - q0).abs() > h;
            if hev {
                let f = clip_intp2(p1 - q1);
                let f = clip_intp2(3 * (q0 - p0) + f);
                let f1 = (f + 4).min(127) >> 3;
                let f2 = (f + 3).min(127) >> 3;
                lf_st(dst, o - strideb, clip_pixel(p0 + f2));
                lf_st(dst, o, clip_pixel(q0 - f1));
            } else {
                let f = clip_intp2(3 * (q0 - p0));
                let f1 = (f + 4).min(127) >> 3;
                let f2 = (f + 3).min(127) >> 3;
                lf_st(dst, o - strideb, clip_pixel(p0 + f2));
                lf_st(dst, o, clip_pixel(q0 - f1));
                let f = (f1 + 1) >> 1;
                lf_st(dst, o - 2 * strideb, clip_pixel(p1 + f));
                lf_st(dst, o + strideb, clip_pixel(q1 - f));
            }
        }
    }
}

// ---- loop_filter_[hv]_[4816]_8_c ----

// `stride /= sizeof(pixel)` in C is a no-op for BIT_DEPTH == 8.
macro_rules! lf_8_fn {
    ($name:ident, $wd:expr, h) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            loop_filter(dst, base, e, i, h, stride, 1, $wd);
        }
    };
    ($name:ident, $wd:expr, v) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            loop_filter(dst, base, e, i, h, 1, stride, $wd);
        }
    };
}

lf_8_fn!(loop_filter_h_4_8, 4, h);
lf_8_fn!(loop_filter_v_4_8, 4, v);
lf_8_fn!(loop_filter_h_8_8, 8, h);
lf_8_fn!(loop_filter_v_8_8, 8, v);
lf_8_fn!(loop_filter_h_16_8, 16, h);
lf_8_fn!(loop_filter_v_16_8, 16, v);

// ---- loop_filter_[hv]_16_16_c ----

macro_rules! lf_16_fn {
    ($name:ident, $inner:ident, h) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            $inner(dst, base, stride, e, i, h);
            $inner(dst, base + 8 * stride, stride, e, i, h);
        }
    };
    ($name:ident, $inner:ident, v) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            $inner(dst, base, stride, e, i, h);
            $inner(dst, base + 8, stride, e, i, h);
        }
    };
}

lf_16_fn!(loop_filter_h_16_16, loop_filter_h_16_8, h);
lf_16_fn!(loop_filter_v_16_16, loop_filter_v_16_8, v);

// ---- loop_filter_[hv]_[4488]_16_c ----

macro_rules! lf_mix_fn {
    ($name:ident, $w1:ident, $w2:ident, h) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            $w1(dst, base, stride, e & 0xff, i & 0xff, h & 0xff);
            $w2(dst, base + 8 * stride, stride, e >> 8, i >> 8, h >> 8);
        }
    };
    ($name:ident, $w1:ident, $w2:ident, v) => {
        pub fn $name(dst: &mut [u8], base: isize, stride: isize, e: i32, i: i32, h: i32) {
            $w1(dst, base, stride, e & 0xff, i & 0xff, h & 0xff);
            $w2(dst, base + 8, stride, e >> 8, i >> 8, h >> 8);
        }
    };
}

lf_mix_fn!(loop_filter_h_44_16, loop_filter_h_4_8, loop_filter_h_4_8, h);
lf_mix_fn!(loop_filter_v_44_16, loop_filter_v_4_8, loop_filter_v_4_8, v);
lf_mix_fn!(loop_filter_h_48_16, loop_filter_h_4_8, loop_filter_h_8_8, h);
lf_mix_fn!(loop_filter_v_48_16, loop_filter_v_4_8, loop_filter_v_8_8, v);
lf_mix_fn!(loop_filter_h_84_16, loop_filter_h_8_8, loop_filter_h_4_8, h);
lf_mix_fn!(loop_filter_v_84_16, loop_filter_v_8_8, loop_filter_v_4_8, v);
lf_mix_fn!(loop_filter_h_88_16, loop_filter_h_8_8, loop_filter_h_8_8, h);
lf_mix_fn!(loop_filter_v_88_16, loop_filter_v_8_8, loop_filter_v_8_8, v);

// ============================================================================
// vp9lpf.c
// ============================================================================

/// `filter_plane_cols` (vp9lpf.c): filter vertical edges between columns.
///
/// `dst_base` is the byte index of the superblock's top-left pixel in `dst`
/// (C: `uint8_t *dst` already offset by `yoff`); `lvl` is `lflvl->level` and
/// `mask` is `lflvl->mask[0][0]` (C: `uint8_t (*mask)[4]`).
#[allow(clippy::too_many_arguments)]
fn filter_plane_cols(
    ctx: &Vp9LpfContext,
    col: usize,
    ss_h: usize,
    ss_v: usize,
    lvl: &[u8; 64],
    mask: &[[u8; 4]; 8],
    dst: &mut [u8],
    dst_base: isize,
    ls: isize,
) {
    let bytesperpixel = isize::from(ctx.bytesperpixel);
    let mut dst_row = dst_base;
    let mut lvl_off = 0usize;

    // filter edges between columns (e.g. block1 | block2)
    let mut y = 0usize;
    while y < 8 {
        let mut ptr = dst_row;
        let mut l = lvl_off;
        let hmask1 = &mask[y];
        let hmask2 = &mask[y + 1 + ss_v];
        let hm1 = u32::from(hmask1[0]) | u32::from(hmask1[1]) | u32::from(hmask1[2]);
        let hm13 = u32::from(hmask1[3]);
        let hm2 = u32::from(hmask2[1]) | u32::from(hmask2[2]);
        let hm23 = u32::from(hmask2[3]);
        let hm = hm1 | hm2 | hm13 | hm23;

        let mut x = 1u32;
        while hm & !(x - 1) != 0 {
            if col != 0 || x > 1 {
                if hm1 & x != 0 {
                    let mut l_l = lvl[l];
                    let mut hh = i32::from(l_l >> 4);
                    let mut e = i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]);
                    let mut ii = i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]);

                    if u32::from(hmask1[0]) & x != 0 {
                        if u32::from(hmask2[0]) & x != 0 {
                            // av_assert2(l[8 << ss_v] == L) in C: a debug-only
                            // consistency check that does not affect output (the
                            // 16-wide kernel uses L either way).  Not reproduced.
                            (ctx.dsp.loop_filter_16[0])(dst, ptr, ls, e, ii, hh);
                        } else {
                            (ctx.dsp.loop_filter_8[2][0])(dst, ptr, ls, e, ii, hh);
                        }
                    } else if hm2 & x != 0 {
                        l_l = lvl[l + (8 << ss_v)];
                        hh |= i32::from(l_l >> 4) << 8;
                        e |= i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]) << 8;
                        ii |= i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]) << 8;
                        (ctx.dsp.loop_filter_mix2[bit(hmask1[1], x)][bit(hmask2[1], x)][0])(
                            dst, ptr, ls, e, ii, hh,
                        );
                    } else {
                        (ctx.dsp.loop_filter_8[bit(hmask1[1], x)][0])(dst, ptr, ls, e, ii, hh);
                    }
                } else if hm2 & x != 0 {
                    let l_l = lvl[l + (8 << ss_v)];
                    let hh = i32::from(l_l >> 4);
                    let e = i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]);
                    let ii = i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]);
                    (ctx.dsp.loop_filter_8[bit(hmask2[1], x)][0])(
                        dst,
                        ptr + 8 * ls,
                        ls,
                        e,
                        ii,
                        hh,
                    );
                }
            }
            if ss_h != 0 {
                if x & 0xAA != 0 {
                    l += 2;
                }
            } else {
                if hm13 & x != 0 {
                    let l_l = lvl[l];
                    let hh = i32::from(l_l >> 4);
                    let e = i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]);
                    let ii = i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]);

                    if hm23 & x != 0 {
                        let l2 = lvl[l + (8 << ss_v)];
                        let hh2 = hh | (i32::from(l2 >> 4) << 8);
                        let e2 = e | (i32::from(ctx.filter_lut.mblim_lut[usize::from(l2)]) << 8);
                        let ii2 = ii | (i32::from(ctx.filter_lut.lim_lut[usize::from(l2)]) << 8);
                        (ctx.dsp.loop_filter_mix2[0][0][0])(
                            dst,
                            ptr + 4 * bytesperpixel,
                            ls,
                            e2,
                            ii2,
                            hh2,
                        );
                    } else {
                        (ctx.dsp.loop_filter_8[0][0])(
                            dst,
                            ptr + 4 * bytesperpixel,
                            ls,
                            e,
                            ii,
                            hh,
                        );
                    }
                } else if hm23 & x != 0 {
                    let l_l = lvl[l + (8 << ss_v)];
                    let hh = i32::from(l_l >> 4);
                    let e = i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]);
                    let ii = i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]);
                    (ctx.dsp.loop_filter_8[0][0])(
                        dst,
                        ptr + 8 * ls + 4 * bytesperpixel,
                        ls,
                        e,
                        ii,
                        hh,
                    );
                }
                l += 1;
            }
            x <<= 1;
            ptr += (8 * bytesperpixel) >> ss_h;
        }
        y += 2 << ss_v;
        dst_row += 16 * ls;
        lvl_off += 16 << ss_v;
    }
}

/// `filter_plane_rows` (vp9lpf.c): filter horizontal edges between rows.
#[allow(clippy::too_many_arguments)]
fn filter_plane_rows(
    ctx: &Vp9LpfContext,
    row: usize,
    ss_h: usize,
    ss_v: usize,
    lvl: &[u8; 64],
    mask: &[[u8; 4]; 8],
    dst: &mut [u8],
    dst_base: isize,
    ls: isize,
) {
    let bytesperpixel = isize::from(ctx.bytesperpixel);
    let mut dst_row = dst_base;
    let mut lvl_off = 0usize;

    //                                 block1
    // filter edges between rows (e.g. ------)
    //                                 block2
    for y in 0..8 {
        let mut ptr = dst_row;
        let mut l = lvl_off;
        let vmask = &mask[y];
        let vm = u32::from(vmask[0]) | u32::from(vmask[1]) | u32::from(vmask[2]);
        let vm3 = u32::from(vmask[3]);

        let mut x = 1u32;
        while vm & !(x - 1) != 0 {
            if row != 0 || y != 0 {
                if vm & x != 0 {
                    let l_l = lvl[l];
                    let mut hh = i32::from(l_l >> 4);
                    let mut e = i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]);
                    let mut ii = i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]);

                    if u32::from(vmask[0]) & x != 0 {
                        if u32::from(vmask[0]) & (x << (1 + ss_h)) != 0 {
                            // av_assert2(l[1 + ss_h] == L) in C: debug-only,
                            // no effect on output.  Not reproduced.
                            (ctx.dsp.loop_filter_16[1])(dst, ptr, ls, e, ii, hh);
                        } else {
                            (ctx.dsp.loop_filter_8[2][1])(dst, ptr, ls, e, ii, hh);
                        }
                    } else if vm & (x << (1 + ss_h)) != 0 {
                        let l2 = lvl[l + 1 + ss_h];
                        hh |= i32::from(l2 >> 4) << 8;
                        e |= i32::from(ctx.filter_lut.mblim_lut[usize::from(l2)]) << 8;
                        ii |= i32::from(ctx.filter_lut.lim_lut[usize::from(l2)]) << 8;
                        (ctx.dsp.loop_filter_mix2
                            [bit(vmask[1], x)]
                            [bit(vmask[1], x << (1 + ss_h))]
                            [1])(dst, ptr, ls, e, ii, hh);
                    } else {
                        (ctx.dsp.loop_filter_8[bit(vmask[1], x)][1])(dst, ptr, ls, e, ii, hh);
                    }
                } else if vm & (x << (1 + ss_h)) != 0 {
                    let l_l = lvl[l + 1 + ss_h];
                    let hh = i32::from(l_l >> 4);
                    let e = i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]);
                    let ii = i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]);
                    (ctx.dsp.loop_filter_8[bit(vmask[1], x << (1 + ss_h))][1])(
                        dst,
                        ptr + 8 * bytesperpixel,
                        ls,
                        e,
                        ii,
                        hh,
                    );
                }
            }
            if ss_v == 0 {
                if vm3 & x != 0 {
                    let l_l = lvl[l];
                    let hh = i32::from(l_l >> 4);
                    let e = i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]);
                    let ii = i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]);

                    if vm3 & (x << (1 + ss_h)) != 0 {
                        let l2 = lvl[l + 1 + ss_h];
                        let hh2 = hh | (i32::from(l2 >> 4) << 8);
                        let e2 = e | (i32::from(ctx.filter_lut.mblim_lut[usize::from(l2)]) << 8);
                        let ii2 = ii | (i32::from(ctx.filter_lut.lim_lut[usize::from(l2)]) << 8);
                        (ctx.dsp.loop_filter_mix2[0][0][1])(
                            dst,
                            ptr + ls * 4,
                            ls,
                            e2,
                            ii2,
                            hh2,
                        );
                    } else {
                        (ctx.dsp.loop_filter_8[0][1])(dst, ptr + ls * 4, ls, e, ii, hh);
                    }
                } else if vm3 & (x << (1 + ss_h)) != 0 {
                    let l_l = lvl[l + 1 + ss_h];
                    let hh = i32::from(l_l >> 4);
                    let e = i32::from(ctx.filter_lut.mblim_lut[usize::from(l_l)]);
                    let ii = i32::from(ctx.filter_lut.lim_lut[usize::from(l_l)]);
                    (ctx.dsp.loop_filter_8[0][1])(
                        dst,
                        ptr + ls * 4 + 8 * bytesperpixel,
                        ls,
                        e,
                        ii,
                        hh,
                    );
                }
            }
            x <<= 2 << ss_h;
            ptr += 16 * bytesperpixel;
            l += 2 << ss_h;
        }
        if ss_v != 0 {
            if y & 1 != 0 {
                lvl_off += 16;
            }
        } else {
            lvl_off += 8;
        }
        dst_row += (8 * ls) >> ss_v;
    }
}

/// `ff_vp9_loopfilter_sb` (vp9lpf.c).
///
/// `yoff`/`uvoff` are byte offsets from the visible origin of the luma/chroma
/// planes (C: `f->data[0] + yoff`), i.e. `row * 8 * linesize` and
/// `(row * 8 >> ss_v) * linesize_uv` as computed by vp9.c's `loopfilter_row`.
#[allow(clippy::too_many_arguments)]
pub fn ff_vp9_loopfilter_sb(
    ctx: &Vp9LpfContext,
    frame: &mut LpfFrame,
    lflvl: &Vp9Filter,
    row: usize,
    col: usize,
    yoff: isize,
    uvoff: isize,
) {
    let ls_y = frame.y.stride as isize;
    let ls_uv = frame.u.stride as isize;
    let uv_masks = &lflvl.mask[ctx.ss_h as usize | ctx.ss_v as usize];

    let y_base = frame.y.origin() as isize + yoff;
    {
        let data = &mut frame.y.data;
        filter_plane_cols(
            ctx,
            col,
            0,
            0,
            &lflvl.level,
            &lflvl.mask[0][0],
            data,
            y_base,
            ls_y,
        );
        filter_plane_rows(
            ctx,
            row,
            0,
            0,
            &lflvl.level,
            &lflvl.mask[0][1],
            data,
            y_base,
            ls_y,
        );
    }
    for plane in [&mut frame.u, &mut frame.v] {
        let base = plane.origin() as isize + uvoff;
        let data = &mut plane.data;
        filter_plane_cols(
            ctx,
            col,
            ctx.ss_h as usize,
            ctx.ss_v as usize,
            &lflvl.level,
            &uv_masks[0],
            data,
            base,
            ls_uv,
        );
        filter_plane_rows(
            ctx,
            row,
            ctx.ss_h as usize,
            ctx.ss_v as usize,
            &lflvl.level,
            &uv_masks[1],
            data,
            base,
            ls_uv,
        );
    }
}

// ============================================================================
// Plane / frame
// ============================================================================

/// Guard pixels around every plane.  The loop filter reads up to 8 pixels
/// past an edge and the 16-wide kernels reach 15 pixels along the edge; the
/// guard keeps every access in bounds (and deterministic).
pub const PIXEL_MARGIN: usize = 16;

/// A single image plane with a guard margin on every side.  The visible
/// origin `(0, 0)` is at [`Plane::origin`]; `data` is the full buffer.
pub struct Plane {
    pub data: Vec<u8>,
    pub stride: usize,
    pub w: usize,
    pub h: usize,
    pub margin: usize,
}

impl Plane {
    pub fn new(w: usize, h: usize) -> Self {
        let margin = PIXEL_MARGIN;
        let stride = w + 2 * margin;
        Self {
            data: vec![0; stride * (h + 2 * margin)],
            stride,
            w,
            h,
            margin,
        }
    }

    /// Byte index of the visible `(0, 0)` pixel in `data`.
    pub fn origin(&self) -> usize {
        self.margin * self.stride + self.margin
    }

    /// Visible pixel `(x, y)`; `x`/`y` may be negative down to `-margin`.
    pub fn get(&self, x: isize, y: isize) -> u8 {
        let i = (y + self.margin as isize) * self.stride as isize + x + self.margin as isize;
        self.data[i as usize]
    }

    /// Visible pixel `(x, y)`; `x`/`y` may be negative down to `-margin`.
    pub fn set(&mut self, x: isize, y: isize, v: u8) {
        let i = (y + self.margin as isize) * self.stride as isize + x + self.margin as isize;
        self.data[i as usize] = v;
    }
}

/// The three planes of a YUV frame (`AVFrame` with `data[0..2]`).
pub struct LpfFrame {
    pub y: Plane,
    pub u: Plane,
    pub v: Plane,
}

impl LpfFrame {
    /// Allocate a frame of visible size `w` x `h` with chroma subsampling
    /// `ss_h`/`ss_v` (0 = full, 1 = half).
    pub fn new(w: usize, h: usize, ss_h: usize, ss_v: usize) -> Self {
        let uw = (w + (1 << ss_h) - 1) >> ss_h;
        let uh = (h + (1 << ss_v) - 1) >> ss_v;
        Self {
            y: Plane::new(w, h),
            u: Plane::new(uw, uh),
            v: Plane::new(uw, uh),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_helpers_match_c() {
        // av_clip_pixel
        assert_eq!(clip_pixel(-1000), 0);
        assert_eq!(clip_pixel(-1), 0);
        assert_eq!(clip_pixel(0), 0);
        assert_eq!(clip_pixel(127), 127);
        assert_eq!(clip_pixel(128), 128);
        assert_eq!(clip_pixel(255), 255);
        assert_eq!(clip_pixel(256), 255);
        assert_eq!(clip_pixel(1000), 255);
        // av_clip_intp2(a, 7)
        assert_eq!(clip_intp2(-1000), -128);
        assert_eq!(clip_intp2(-129), -128);
        assert_eq!(clip_intp2(-128), -128);
        assert_eq!(clip_intp2(-1), -1);
        assert_eq!(clip_intp2(0), 0);
        assert_eq!(clip_intp2(127), 127);
        assert_eq!(clip_intp2(128), 127);
        assert_eq!(clip_intp2(1000), 127);
    }

    #[test]
    fn bit_helper() {
        assert_eq!(bit(0x00, 1), 0);
        assert_eq!(bit(0x01, 1), 1);
        assert_eq!(bit(0x80, 0x80), 1);
        assert_eq!(bit(0x80, 0x40), 0);
        assert_eq!(bit(0xAA, 0xAA), 1);
        assert_eq!(bit(0x55, 0xAA), 0);
    }

    #[test]
    fn plane_roundtrip() {
        let mut p = Plane::new(64, 48);
        assert_eq!(p.margin, PIXEL_MARGIN);
        assert_eq!(p.stride, 64 + 2 * PIXEL_MARGIN);
        assert_eq!(p.origin(), PIXEL_MARGIN * p.stride + PIXEL_MARGIN);
        p.set(0, 0, 0x11);
        p.set(63, 47, 0x22);
        p.set(-1, -1, 0x33);
        assert_eq!(p.get(0, 0), 0x11);
        assert_eq!(p.get(63, 47), 0x22);
        assert_eq!(p.get(-1, -1), 0x33);
        assert_eq!(p.get(-(PIXEL_MARGIN as isize), 0), 0);
    }

    #[test]
    fn frame_chroma_dims() {
        let f = LpfFrame::new(96, 64, 1, 1);
        assert_eq!((f.y.w, f.y.h), (96, 64));
        assert_eq!((f.u.w, f.u.h), (48, 32));
        let f = LpfFrame::new(96, 64, 0, 0);
        assert_eq!((f.u.w, f.u.h), (96, 64));
    }

    /// Every DSP kernel is wired and leaves a flat plane untouched.
    #[test]
    fn dsp_kernels_flat_noop() {
        let dsp = Vp9Dsp::default();
        let mut kernels: Vec<LfFn> = Vec::new();
        for w in 0..3 {
            for d in 0..2 {
                kernels.push(dsp.loop_filter_8[w][d]);
            }
        }
        for d in 0..2 {
            kernels.push(dsp.loop_filter_16[d]);
        }
        for w1 in 0..2 {
            for w2 in 0..2 {
                for d in 0..2 {
                    kernels.push(dsp.loop_filter_mix2[w1][w2][d]);
                }
            }
        }
        assert_eq!(kernels.len(), 16);
        for (i, k) in kernels.iter().enumerate() {
            let mut p = Plane::new(64, 64);
            p.data.fill(128);
            let base = p.origin() as isize;
            let ls = p.stride as isize;
            k(&mut p.data, base + 8, ls, 63, 63, 63);
            assert!(
                p.data.iter().all(|&v| v == 128),
                "kernel {i} changed a flat plane"
            );
        }
    }

    /// A moderate step is smoothed by the normal (non-flat) path.
    #[test]
    fn loop_filter_smooths_step() {
        let mut p = Plane::new(64, 64);
        // Left half 100, right half 116 (difference 16 passes the fm check).
        for y in 0..p.h {
            for x in 0..p.w {
                p.set(x as isize, y as isize, if x < 32 { 100 } else { 116 });
            }
        }
        let before = p.data.clone();
        let base = p.origin() as isize;
        let ls = p.stride as isize;
        // Vertical edge at x = 32, 8-wide h kernel, max strength.
        loop_filter_h_8_8(&mut p.data, base + 32, ls, 63, 63, 63);
        assert_ne!(p.data, before, "step was not filtered");
        let o = p.origin();
        let ls = p.stride;
        for y in 0..8 {
            let l = p.data[o + y * ls + 31];
            let r = p.data[o + y * ls + 32];
            assert!(l > 100, "left edge pixel not raised: {l}");
            assert!(r < 116, "right edge pixel not lowered: {r}");
        }
    }

    /// Driver on a flat frame with every mask bit set is a no-op.
    #[test]
    fn driver_flat_noop() {
        let mut frame = LpfFrame::new(64, 64, 1, 1);
        frame.y.data.fill(128);
        frame.u.data.fill(128);
        frame.v.data.fill(128);
        let mut lflvl = Vp9Filter::default();
        lflvl.level = [63; 64];
        lflvl.mask = [[[[0xFF; 4]; 8]; 2]; 2];
        let ctx = Vp9LpfContext::default();
        let before = (
            frame.y.data.clone(),
            frame.u.data.clone(),
            frame.v.data.clone(),
        );
        ff_vp9_loopfilter_sb(&ctx, &mut frame, &lflvl, 0, 0, 0, 0);
        assert_eq!(frame.y.data, before.0);
        assert_eq!(frame.u.data, before.1);
        assert_eq!(frame.v.data, before.2);
    }
}
