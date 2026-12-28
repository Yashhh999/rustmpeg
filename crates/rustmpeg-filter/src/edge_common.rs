//! `libavfilter/edge_common.c` + `libavfilter/edge_template.c` +
//! `libavfilter/edge_common.h` (FFmpeg release/9.1) — common edge-detection
//! DSP helpers shared by `vf_edgedetect`, `vf_blurdetect` and
//! `vf_cropdetect`.
//!
//! # Coverage
//!
//! * The `enum AVRoundedDirection` constants [`DIRECTION_45UP`],
//!   [`DIRECTION_45DOWN`], [`DIRECTION_HORIZONTAL`], [`DIRECTION_VERTICAL`].
//! * The file-static `get_rounded_direction()` helper ([`get_rounded_direction`],
//!   exposed `pub` like `bwdifdsp`'s file-static 16-bit kernels so the
//!   oracle can replay the direct gradient sweep).
//! * The `edge_template.c` instantiations, via the `sobel!` /
//!   `gaussian_blur!` macro pairs mirroring the C `DEPTH` template:
//!   [`ff_sobel_8`], [`ff_sobel_16`], [`ff_gaussian_blur_8`],
//!   [`ff_gaussian_blur_16`].
//! * [`ff_non_maximum_suppression`] (Canny non-maximum suppression).
//! * [`ff_double_threshold`] (Canny double threshold / hysteresis).
//!
//! # Mapping onto the local model
//!
//! C passes raw pointers that it casts to `uint8_t *` (8-bit) or
//! `uint16_t *` (16-bit) and indexes with **element** offsets. The Rust
//! ports keep the C signatures: every plane is a `&[u8]` / `&mut [u8]` of
//! raw native-endian bytes (one byte per sample for 8-bit, two for 16-bit)
//! except where the C type is genuinely `uint16_t *` / `int8_t *`
//! ([`ff_non_maximum_suppression`]'s `src` / `dir`, and the sobel `dst` /
//! `dir`). The 16-bit sobel / gaussian-blur `src` (and gaussian-blur
//! `dst`) are `uint8_t *` in the C prototype and reinterpreted as
//! native-endian `u16` inside, exactly like the C `(pixel *)src` cast —
//! the same convention as [`crate::bbox`]'s 16-bit dispatch.
//!
//! `w`, `h`, `linesize` and `stride` stay `i32` to match the C `int`.
//! Linesizes/strides must be non-negative: the crate forbids `unsafe`, so a
//! negative stride cannot be expressed as a slice view (the C callers —
//! `vf_edgedetect`/`vf_blurdetect`/`vf_cropdetect` — always pass
//! non-negative frame linesizes). Out-of-range indices panic, the safe
//! equivalent of the C out-of-bounds access.
//!
//! # Traps
//!
//! * **`get_rounded_direction()` overflows `int` for 16-bit gradients.**
//!   `gx`/`gy` reach ±262140 (4×65535) for full-range 16-bit input, so
//!   `gy *= (1 << 16)` (≤ 1.7e10) and `158218 * gx` (≤ 4.1e10) wrap
//!   modulo 2^32. The reference build is `-fwrapv`, so the ports use
//!   `wrapping_mul` / `wrapping_neg` everywhere in the helper — plain
//!   Rust arithmetic would panic in debug builds. The 8-bit range
//!   (±1020) never overflows.
//! * **Stride division is inside the template.** The 16-bit
//!   instantiations divide `src_stride`, `src_linesize` *and*
//!   `dst_linesize` by `sizeof(pixel)` = 2 (C integer truncation toward
//!   zero); `dir_linesize` is *not* divided. The 8-bit sobel's `dst` is
//!   `uint16_t *` but `dst_linesize` is divided by 1, i.e. it is already
//!   in u16 samples. Odd byte linesizes therefore truncate (17 → 8
//!   samples).
//! * **`dst[i] = FFABS(gx) + FFABS(gy)` truncates to `uint16_t`.** For
//!   16-bit input the magnitude sum reaches 524280 and wraps modulo 65536
//!   on assignment; the ports replicate with `as u16`.
//! * **`gaussian_blur` row copies ignore `src_stride`.** The first
//!   `FFMIN(h, 2)` and last rows use `memcpy(dstp, srcp, w*sizeof(pixel))`
//!   — a raw run of `w` consecutive samples — while the middle rows index
//!   `srcp[i*src_stride]`. The left/right `FFMIN(w, 2)` edge columns are
//!   copied sample-wise. The 5×5 sigma=1.4 mask sums to 159 and the C
//!   `/ 159` truncates toward zero (the sum is non-negative, so floor).
//! * **`ff_non_maximum_suppression` uses strict `>`.** A plateau (equal
//!   neighbours) is *not* a maximum. `dir` values outside 0..=3 match no
//!   `switch` case and leave `dst` untouched. The C contract expects a
//!   zeroed `dst`; only maxima are written (rows 0/h-1 and columns
//!   0/w-1 are never touched).
//! * **`ff_double_threshold` short-circuits.** The 8-neighbour hysteresis
//!   read only happens for interior pixels (`!(i==0 || i==w-1 || j==0 ||
//!   j==h-1)`) with `src[i] > low`; the neighbour probes run in the exact
//!   C order (top row left→right, then left/right, then bottom row) and
//!   stop at the first `> high`. Border pixels are kept only when
//!   `> high`. All comparisons are strict.
//! * **Index arithmetic wraps.** Every C `int` index expression
//!   (`(i-1)*src_stride`, `-2*src_linesize + (i-2)*src_stride`,
//!   `ay*src_linesize + i + ax`, ...) is computed with `wrapping_*` ops;
//!   the per-row pointer advance accumulates in 64-bit (`j * linesize`),
//!   matching C pointer arithmetic.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use rustmpeg_util::char::{av_clip_uint8, ff_abs, ff_min_i32};

/// `DIRECTION_45UP` — gradient angle in (π/8, 3π/8) measured from vertical.
pub const DIRECTION_45UP: i32 = 0;
/// `DIRECTION_45DOWN` — gradient angle in (-3π/8, -π/8).
pub const DIRECTION_45DOWN: i32 = 1;
/// `DIRECTION_HORIZONTAL` — gradient angle in (-π/8, π/8).
pub const DIRECTION_HORIZONTAL: i32 = 2;
/// `DIRECTION_VERTICAL` — everything else (including `gx == 0`).
pub const DIRECTION_VERTICAL: i32 = 3;

/// `static int get_rounded_direction(int gx, int gy)` from `edge_common.c`.
///
/// Rounds the Sobel gradient direction to one of the four
/// [`AVRoundedDirection`] buckets by comparing `gy` against the exact
/// fixed-point tangents `round((sqrt(2)-1) * 2^16) = 27146` and
/// `round((sqrt(2)+1) * 2^16) = 158218` scaled by `gx`. All arithmetic is
/// wrapping `i32` (C `int` under `-fwrapv`): the 16-bit gradient range
/// makes `gy * (1 << 16)` and `158218 * gx` overflow on purpose.
///
/// File-static in C; exposed `pub` (like `bwdifdsp`'s file-static 16-bit
/// kernels) so the gcc-harness oracle can replay the direct sweep.
pub fn get_rounded_direction(gx: i32, gy: i32) -> i32 {
    // C: if (gx) { ... } return DIRECTION_VERTICAL;
    if gx != 0 {
        let mut gx = gx;
        let mut gy = gy;
        // C: if (gx < 0) gx = -gx, gy = -gy;   (comma operator: both)
        if gx < 0 {
            gx = gx.wrapping_neg();
            gy = gy.wrapping_neg();
        }
        // C: gy *= (1 << 16);
        gy = gy.wrapping_mul(1 << 16);
        // C: tanpi8gx = 27146 * gx; tan3pi8gx = 158218 * gx;
        let tanpi8gx = 27146i32.wrapping_mul(gx);
        let tan3pi8gx = 158218i32.wrapping_mul(gx);
        // C: if (gy > -tan3pi8gx && gy < -tanpi8gx)  return DIRECTION_45UP;
        if gy > tan3pi8gx.wrapping_neg() && gy < tanpi8gx.wrapping_neg() {
            return DIRECTION_45UP;
        }
        // C: if (gy > -tanpi8gx  && gy <  tanpi8gx)  return DIRECTION_HORIZONTAL;
        if gy > tanpi8gx.wrapping_neg() && gy < tanpi8gx {
            return DIRECTION_HORIZONTAL;
        }
        // C: if (gy >  tanpi8gx  && gy <  tan3pi8gx) return DIRECTION_45DOWN;
        if gy > tanpi8gx && gy < tan3pi8gx {
            return DIRECTION_45DOWN;
        }
    }
    DIRECTION_VERTICAL
}

/// Shared body of the `edge_template.c` `fn(sobel)` instantiations.
///
/// `read` is the C `pixel *srcp` view: it returns the promoted sample at a
/// flat **sample** index (rows already accumulated by `src_linesize`).
/// `src_linesize` / `src_stride` must already be divided by
/// `sizeof(pixel)`; `dst_linesize` likewise. The loop skeleton is the
/// literal C translation: rows `j` in `1 .. h-1`, columns `i` in
/// `1 .. w-1`, with the row pointers advanced once per `j`.
fn sobel_core<F>(
    w: i32,
    h: i32,
    dst: &mut [u16],
    dst_linesize: i32,
    dir: &mut [i8],
    dir_linesize: i32,
    read: F,
    src_linesize: i32,
    src_stride: i32,
)
where
    F: Fn(i64) -> i32,
{
    let mut j: i32 = 1;
    // C: for (int j = 1; j < h - 1; j++) { dst += dst_linesize; ... }
    while j < h.wrapping_sub(1) {
        // C advances the three pointers by one linesize per row; the
        // accumulated offset is j * linesize in 64-bit (C ptrdiff_t).
        let dst_row = j as i64 * dst_linesize as i64;
        let dir_row = j as i64 * dir_linesize as i64;
        let src_row = j as i64 * src_linesize as i64;
        let mut i: i32 = 1;
        // C: for (int i = 1; i < w - 1; i++) { ... }
        while i < w.wrapping_sub(1) {
            let sl = src_linesize;
            let ss = src_stride;
            let im1 = i.wrapping_sub(1);
            let ip1 = i.wrapping_add(1);
            // C: srcp[off + col*src_stride] — int index arithmetic wraps.
            let px = |off: i32, col: i32| -> i32 {
                let idx = off.wrapping_add(col.wrapping_mul(ss));
                read(src_row + idx as i64)
            };
            // C: const int gx = -1*srcp[-sl + (i-1)*ss] + 1*srcp[-sl + (i+1)*ss]
            //                    -2*srcp[        (i-1)*ss] + 2*srcp[        (i+1)*ss]
            //                    -1*srcp[ sl + (i-1)*ss] + 1*srcp[ sl + (i+1)*ss];
            let gx = -px(sl.wrapping_neg(), im1)
                + px(sl.wrapping_neg(), ip1)
                - 2 * px(0, im1)
                + 2 * px(0, ip1)
                - px(sl, im1)
                + px(sl, ip1);
            // C: const int gy = -1*srcp[-sl + (i-1)*ss] + 1*srcp[ sl + (i-1)*ss]
            //                    -2*srcp[-sl + (i  )*ss] + 2*srcp[ sl + (i  )*ss]
            //                    -1*srcp[-sl + (i+1)*ss] + 1*srcp[ sl + (i+1)*ss];
            let gy = -px(sl.wrapping_neg(), im1)
                + px(sl, im1)
                - 2 * px(sl.wrapping_neg(), i)
                + 2 * px(sl, i)
                - px(sl.wrapping_neg(), ip1)
                + px(sl, ip1);
            // C: dst[i] = FFABS(gx) + FFABS(gy);  (uint16_t truncation)
            dst[(dst_row + i as i64) as usize] =
                ff_abs(gx).wrapping_add(ff_abs(gy)) as u16;
            // C: dir[i] = get_rounded_direction(gx, gy);  (int8_t)
            dir[(dir_row + i as i64) as usize] = get_rounded_direction(gx, gy) as i8;
            i = i.wrapping_add(1);
        }
        j = j.wrapping_add(1);
    }
}

/// `ff_sobel_8()` — 8-bit Sobel (`DEPTH 8` instantiation).
///
/// `src` is one byte per sample; `src_linesize` / `src_stride` are byte
/// strides (divided by `sizeof(uint8_t)` = 1 inside the C). `dst` is
/// `uint16_t *` with `dst_linesize` already in u16 samples; `dir` is
/// `int8_t *` with `dir_linesize` in bytes.
pub fn ff_sobel_8(
    w: i32,
    h: i32,
    dst: &mut [u16],
    dst_linesize: i32,
    dir: &mut [i8],
    dir_linesize: i32,
    src: &[u8],
    src_linesize: i32,
    src_stride: i32,
) {
    // C: pixel = uint8_t; srcp = (uint8_t *)src; no stride division.
    let read = |idx: i64| -> i32 { src[idx as usize] as i32 };
    sobel_core(
        w, h, dst, dst_linesize, dir, dir_linesize, read, src_linesize, src_stride,
    );
}

/// `ff_sobel_16()` — 16-bit Sobel (`DEPTH 16` instantiation).
///
/// `src` is raw native-endian `u16` samples (the C casts `uint8_t *` to
/// `uint16_t *`); `src_linesize` / `src_stride` / `dst_linesize` are
/// **byte** strides and are divided by `sizeof(uint16_t)` = 2 inside the
/// C (truncating toward zero). `dir_linesize` is not divided.
pub fn ff_sobel_16(
    w: i32,
    h: i32,
    dst: &mut [u16],
    dst_linesize: i32,
    dir: &mut [i8],
    dir_linesize: i32,
    src: &[u8],
    src_linesize: i32,
    src_stride: i32,
) {
    // C: pixel = uint16_t; srcp = (uint16_t *)src;
    //    src_stride /= 2; src_linesize /= 2; dst_linesize /= 2;
    let read = |idx: i64| -> i32 {
        let i = idx as usize;
        i32::from(u16::from_ne_bytes([src[2 * i], src[2 * i + 1]]))
    };
    sobel_core(
        w,
        h,
        dst,
        dst_linesize / 2,
        dir,
        dir_linesize,
        read,
        src_linesize / 2,
        src_stride / 2,
    );
}

// ---------------------------------------------------------------------------
// gaussian_blur — the edge_template.c fn(gaussian_blur) instantiations.
//
// The C body is identical for both depths apart from sizeof(pixel); the
// macro mirrors the template's structure literally, including the two
// memcpy edge loops and the FFMIN(w, 2) / FFMIN(h, 2) clamps.
// ---------------------------------------------------------------------------

#[inline]
fn load_u8(s: &[u8], i: i64) -> i32 {
    s[i as usize] as i32
}

/// Native-endian `u16` sample load from a raw byte plane (C `(uint16_t *)s`).
#[inline]
fn load_u16(s: &[u8], i: i64) -> i32 {
    let i = i as usize;
    i32::from(u16::from_ne_bytes([s[2 * i], s[2 * i + 1]]))
}

#[inline]
fn store_u8(d: &mut [u8], i: i64, v: i32) {
    d[i as usize] = v as u8;
}

/// Native-endian `u16` sample store into a raw byte plane (C `(uint16_t *)d`).
#[inline]
fn store_u16(d: &mut [u8], i: i64, v: i32) {
    let i = i as usize;
    let b = (v as u16).to_ne_bytes();
    d[2 * i..2 * i + 2].copy_from_slice(&b);
}

/// C `memcpy(dstp, srcp, w*sizeof(pixel))` for 8-bit pixels: `n` bytes.
#[inline]
fn copy_row_u8(dst: &mut [u8], d: i64, src: &[u8], s: i64, n: i64) {
    let (d, s, n) = (d as usize, s as usize, n as usize);
    dst[d..d + n].copy_from_slice(&src[s..s + n]);
}

/// C `memcpy(dstp, srcp, w*sizeof(pixel))` for 16-bit pixels: `2*n` bytes.
#[inline]
fn copy_row_u16(dst: &mut [u8], d: i64, src: &[u8], s: i64, n: i64) {
    let (d, s, n) = (2 * d as usize, 2 * s as usize, 2 * n as usize);
    dst[d..d + n].copy_from_slice(&src[s..s + n]);
}

macro_rules! gaussian_blur {
    ($name:ident, $pixsz:expr, $load:ident, $store:ident, $copy:ident) => {
        pub fn $name(
            w: i32,
            h: i32,
            dst: &mut [u8],
            dst_linesize: i32,
            src: &[u8],
            src_linesize: i32,
            src_stride: i32,
        ) {
            // C: pixel *srcp = (pixel *)src; pixel *dstp = (pixel *)dst;
            //    src_stride /= sizeof(pixel); src_linesize /= sizeof(pixel);
            //    dst_linesize /= sizeof(pixel);
            let src_stride = src_stride / $pixsz;
            let src_linesize = src_linesize / $pixsz;
            let dst_linesize = dst_linesize / $pixsz;

            let mut j: i32 = 0;
            // C: for (j = 0; j < FFMIN(h, 2); j++) { memcpy(dstp, srcp, w*sizeof(pixel)); ... }
            while j < ff_min_i32(h, 2) {
                $copy(
                    dst,
                    j as i64 * dst_linesize as i64,
                    src,
                    j as i64 * src_linesize as i64,
                    w as i64,
                );
                j = j.wrapping_add(1);
            }
            // C: for (; j < h - 2; j++) { ... }
            while j < h.wrapping_sub(2) {
                let src_row = j as i64 * src_linesize as i64;
                let dst_row = j as i64 * dst_linesize as i64;
                let mut i: i32 = 0;
                // C: for (i = 0; i < FFMIN(w, 2); i++) dstp[i] = srcp[i*src_stride];
                while i < ff_min_i32(w, 2) {
                    let v = $load(src, src_row + i.wrapping_mul(src_stride) as i64);
                    $store(dst, dst_row + i as i64, v);
                    i = i.wrapping_add(1);
                }
                // C: for (; i < w - 2; i++) { dstp[i] = (...5x5 mask...) / 159; }
                while i < w.wrapping_sub(2) {
                    let sl = src_linesize;
                    let ss = src_stride;
                    // C: -2*src_linesize / -src_linesize / src_linesize / 2*src_linesize
                    let m2sl = (-2i32).wrapping_mul(sl);
                    let m1sl = (-1i32).wrapping_mul(sl);
                    let p2sl = 2i32.wrapping_mul(sl);
                    // C: srcp[off + (i+col)*src_stride] — int index arithmetic wraps.
                    let px = |i: i32, off: i32, col: i32| -> i32 {
                        let idx = off.wrapping_add(i.wrapping_add(col).wrapping_mul(ss));
                        $load(src, src_row + idx as i64)
                    };
                    // C: ((row-2 + row+2)*2 + (row-2 + row+2)*4 + ... ) / 159
                    let v = (px(i, m2sl, -2) + px(i, p2sl, -2)) * 2
                        + (px(i, m2sl, -1) + px(i, p2sl, -1)) * 4
                        + (px(i, m2sl, 0) + px(i, p2sl, 0)) * 5
                        + (px(i, m2sl, 1) + px(i, p2sl, 1)) * 4
                        + (px(i, m2sl, 2) + px(i, p2sl, 2)) * 2
                        + (px(i, m1sl, -2) + px(i, sl, -2)) * 4
                        + (px(i, m1sl, -1) + px(i, sl, -1)) * 9
                        + (px(i, m1sl, 0) + px(i, sl, 0)) * 12
                        + (px(i, m1sl, 1) + px(i, sl, 1)) * 9
                        + (px(i, m1sl, 2) + px(i, sl, 2)) * 4
                        + px(i, 0, -2) * 5
                        + px(i, 0, -1) * 12
                        + px(i, 0, 0) * 15
                        + px(i, 0, 1) * 12
                        + px(i, 0, 2) * 5;
                    $store(dst, dst_row + i as i64, v / 159);
                    i = i.wrapping_add(1);
                }
                // C: for (; i < w; i++) dstp[i] = srcp[i*src_stride];
                while i < w {
                    let v = $load(src, src_row + i.wrapping_mul(src_stride) as i64);
                    $store(dst, dst_row + i as i64, v);
                    i = i.wrapping_add(1);
                }
                j = j.wrapping_add(1);
            }
            // C: for (; j < h; j++) { memcpy(dstp, srcp, w*sizeof(pixel)); ... }
            while j < h {
                $copy(
                    dst,
                    j as i64 * dst_linesize as i64,
                    src,
                    j as i64 * src_linesize as i64,
                    w as i64,
                );
                j = j.wrapping_add(1);
            }
        }
    };
}

gaussian_blur!(ff_gaussian_blur_8, 1, load_u8, store_u8, copy_row_u8);
gaussian_blur!(ff_gaussian_blur_16, 2, load_u16, store_u16, copy_row_u16);

/// `ff_non_maximum_suppression()` from `edge_common.c`.
///
/// Filters the rounded gradients to drop all non-maxima. Expects
/// gradients generated by the sobel ports and a zeroed `dst` (only
/// maxima are written; everything else keeps its previous content).
/// `src` is `uint16_t *` with `src_linesize` in u16 samples; `dir` is
/// `int8_t *` and `dst` is `uint8_t *` with byte linesizes.
///
/// # Caller contract (traps)
///
/// * The zeroed `dst` is **not** defensive: `vf_edgedetect` memsets
///   `tmpbuf` before this call because the *following*
///   [`ff_double_threshold`] reads the whole buffer — including the
///   border rows/columns this function never writes.
/// * The sobel ports only write `dst[1..w-1]` of rows `1..h-1`; the
///   gradient buffer's borders are read by this function's 8-neighbour
///   probes (`src[(ay)*src_linesize + i + ax]`, `ay/ax = ±1`). Callers
///   must zero-initialise the gradient buffer (`av_calloc` in
///   `vf_edgedetect`/`vf_blurdetect`), exactly like the C.
pub fn ff_non_maximum_suppression(
    w: i32,
    h: i32,
    dst: &mut [u8],
    dst_linesize: i32,
    dir: &[i8],
    dir_linesize: i32,
    src: &[u16],
    src_linesize: i32,
) {
    let mut j: i32 = 1;
    // C: for (j = 1; j < h - 1; j++) { dst += dst_linesize; ... }
    while j < h.wrapping_sub(1) {
        let dst_row = j as i64 * dst_linesize as i64;
        let dir_row = j as i64 * dir_linesize as i64;
        let src_row = j as i64 * src_linesize as i64;
        let mut i: i32 = 1;
        // C: for (i = 1; i < w - 1; i++) { switch (dir[i]) { ... } }
        while i < w.wrapping_sub(1) {
            let s = src[(src_row + i as i64) as usize];
            // C: src[(ay)*src_linesize + i+(ax)] — int index arithmetic wraps.
            let sidx = |ay: i32, ax: i32| -> i64 {
                src_row
                    + ay.wrapping_mul(src_linesize)
                        .wrapping_add(i)
                        .wrapping_add(ax) as i64
            };
            let d = (dst_row + i as i64) as usize;
            // C: switch (dir[i]) — int8_t promoted to int; values outside
            // 0..=3 match no case and write nothing.
            match i32::from(dir[(dir_row + i as i64) as usize]) {
                DIRECTION_45UP => {
                    // C: COPY_MAXIMA( 1, -1, -1,  1)
                    if s > src[sidx(1, -1) as usize] && s > src[sidx(-1, 1) as usize] {
                        dst[d] = av_clip_uint8(i32::from(s));
                    }
                }
                DIRECTION_45DOWN => {
                    // C: COPY_MAXIMA(-1, -1,  1,  1)
                    if s > src[sidx(-1, -1) as usize] && s > src[sidx(1, 1) as usize] {
                        dst[d] = av_clip_uint8(i32::from(s));
                    }
                }
                DIRECTION_HORIZONTAL => {
                    // C: COPY_MAXIMA( 0, -1,  0,  1)
                    if s > src[sidx(0, -1) as usize] && s > src[sidx(0, 1) as usize] {
                        dst[d] = av_clip_uint8(i32::from(s));
                    }
                }
                DIRECTION_VERTICAL => {
                    // C: COPY_MAXIMA(-1,  0,  1,  0)
                    if s > src[sidx(-1, 0) as usize] && s > src[sidx(1, 0) as usize] {
                        dst[d] = av_clip_uint8(i32::from(s));
                    }
                }
                _ => {}
            }
            i = i.wrapping_add(1);
        }
        j = j.wrapping_add(1);
    }
}

/// `ff_double_threshold()` from `edge_common.c`.
///
/// Keeps all pixels `> high`, and all pixels `> low` where at least one of
/// the 8 surrounding pixels is `> high` (Canny hysteresis). Border pixels
/// are kept only when `> high`. Everything else is zeroed.
pub fn ff_double_threshold(
    low: i32,
    high: i32,
    w: i32,
    h: i32,
    dst: &mut [u8],
    dst_linesize: i32,
    src: &[u8],
    src_linesize: i32,
) {
    let mut j: i32 = 0;
    // C: for (j = 0; j < h; j++) { ... dst += dst_linesize; src += src_linesize; }
    while j < h {
        let dst_row = j as i64 * dst_linesize as i64;
        let src_row = j as i64 * src_linesize as i64;
        let mut i: i32 = 0;
        // C: for (i = 0; i < w; i++) { ... }
        while i < w {
            let s = src[(src_row + i as i64) as usize];
            let d = (dst_row + i as i64) as usize;
            // C: if (src[i] > high) { dst[i] = src[i]; continue; }
            if i32::from(s) > high {
                dst[d] = s;
            } else {
                // C: !(!i || i == w - 1 || !j || j == h - 1) && src[i] > low
                //    && (8 neighbours > high, short-circuit order)
                let interior = !(i == 0
                    || i == w.wrapping_sub(1)
                    || j == 0
                    || j == h.wrapping_sub(1));
                let keep = interior
                    && i32::from(s) > low
                    && {
                        // C: src[dy*src_linesize + i+dx] > high
                        let n = |dy: i32, dx: i32| -> bool {
                            let off = dy
                                .wrapping_mul(src_linesize)
                                .wrapping_add(i)
                                .wrapping_add(dx);
                            i32::from(src[(src_row + off as i64) as usize]) > high
                        };
                        n(-1, -1)
                            || n(-1, 0)
                            || n(-1, 1)
                            || n(0, -1)
                            || n(0, 1)
                            || n(1, -1)
                            || n(1, 0)
                            || n(1, 1)
                    };
                // C: dst[i] = src[i]; else dst[i] = 0;
                dst[d] = if keep { s } else { 0 };
            }
            i = i.wrapping_add(1);
        }
        j = j.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `get_rounded_direction` spot checks against the fixed-point tangents.
    /// Every expected value below was replayed from the gcc `-O2 -fwrapv`
    /// build of the verbatim C (see tests/oracle_filter_edge_common.rs).
    #[test]
    fn rounded_direction_buckets() {
        // gx == 0 is always vertical, for any gy.
        assert_eq!(get_rounded_direction(0, 0), DIRECTION_VERTICAL);
        assert_eq!(get_rounded_direction(0, 1020), DIRECTION_VERTICAL);
        assert_eq!(get_rounded_direction(0, -1020), DIRECTION_VERTICAL);
        // gy == 0, gx > 0 -> horizontal (|gy| < tan(pi/8)*gx).
        assert_eq!(get_rounded_direction(100, 0), DIRECTION_HORIZONTAL);
        // gy = 20: 20*65536 = 1310720 < 27146*100 = 2714600 -> horizontal.
        assert_eq!(get_rounded_direction(100, 20), DIRECTION_HORIZONTAL);
        // gy = 30: 30*65536 = 1966080 < 2714600 -> horizontal.
        assert_eq!(get_rounded_direction(100, 30), DIRECTION_HORIZONTAL);
        // gy = 42: 42*65536 = 2752512 > 2714600 and < 15821800 -> 45down.
        assert_eq!(get_rounded_direction(100, 42), DIRECTION_45DOWN);
        // gy = 242: 242*65536 = 15859712 > 15821800 -> vertical.
        assert_eq!(get_rounded_direction(100, 242), DIRECTION_VERTICAL);
        // negative gy mirrors: -42 -> 45up.
        assert_eq!(get_rounded_direction(100, -42), DIRECTION_45UP);
        // gx < 0 flips both signs: (-100, 42) == (100, -42) -> 45up.
        assert_eq!(get_rounded_direction(-100, 42), DIRECTION_45UP);
        // gx = 1000 boundaries: tan(pi/8)*1000 = 27146000 -> gy 414/415;
        // tan(3pi/8)*1000 = 158218000 -> gy 2414/2415.
        assert_eq!(get_rounded_direction(1000, 414), DIRECTION_HORIZONTAL);
        assert_eq!(get_rounded_direction(1000, 415), DIRECTION_45DOWN);
        assert_eq!(get_rounded_direction(1000, 2414), DIRECTION_45DOWN);
        assert_eq!(get_rounded_direction(1000, 2415), DIRECTION_VERTICAL);
    }

    /// 16-bit-range gradients wrap exactly like the -fwrapv C build.
    ///
    /// Trap: for `gx` a multiple of 32768, `158218*gx` wraps onto
    /// `27146*gx` (158218 = 27146 + 2^17), so the 45DOWN bucket becomes
    /// empty and even `gy == 0` can round to VERTICAL. The expected values
    /// were replayed from the gcc `-O2 -fwrapv` C build.
    #[test]
    fn rounded_direction_16bit_wrap() {
        assert_eq!(get_rounded_direction(32768, 13572), DIRECTION_HORIZONTAL);
        assert_eq!(get_rounded_direction(32768, 13573), DIRECTION_VERTICAL);
        assert_eq!(get_rounded_direction(32768, 13574), DIRECTION_VERTICAL);
        assert_eq!(get_rounded_direction(32768, 79108), DIRECTION_HORIZONTAL);
        assert_eq!(get_rounded_direction(32768, 79109), DIRECTION_VERTICAL);
        // gx = 262140 (max 16-bit gradient): both tangents wrap negative.
        assert_eq!(get_rounded_direction(262140, 0), DIRECTION_VERTICAL);
        assert_eq!(get_rounded_direction(262140, 262140), DIRECTION_VERTICAL);
        assert_eq!(get_rounded_direction(-262140, -262140), DIRECTION_VERTICAL);
        assert_eq!(get_rounded_direction(65536, 65536), DIRECTION_HORIZONTAL);
        assert_eq!(get_rounded_direction(2147483647, 0), DIRECTION_VERTICAL);
    }

    /// `ff_sobel_8` on a 4x4 ramp: hand-computed gradients.
    #[test]
    fn sobel_8_ramp() {
        // 4x4, linesize 4, src_stride 1; src[i] = 16*i.
        let src: Vec<u8> = (0..16).map(|i| i * 16).collect();
        let mut dst = vec![0u16; 16];
        let mut dir = vec![0i8; 16];
        ff_sobel_8(4, 4, &mut dst, 4, &mut dir, 4, &src, 4, 1);
        // Every interior pixel of this affine ramp has gx = 128, gy = 512
        // (e.g. at (1,1): -0+32 -2*64+2*96 -128+160 = 128 and
        // -0+128 -2*16+2*144 -32+160 = 512), so magnitude 640 and
        // get_rounded_direction(128, 512) = DIRECTION_VERTICAL.
        for (y, x) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
            assert_eq!(dst[y * 4 + x], 640, "dst ({x},{y})");
            assert_eq!(dir[y * 4 + x], DIRECTION_VERTICAL as i8, "dir ({x},{y})");
        }
        // Borders untouched.
        assert_eq!(dst[0], 0);
        assert_eq!(dir[0], 0);
        assert_eq!(dst[15], 0);
        assert_eq!(dir[15], 0);
    }

    /// `ff_sobel_8` border pixels are never written.
    #[test]
    fn sobel_8_borders_untouched() {
        let src = [0u8; 36];
        let mut dst = vec![0xA5u16; 36];
        let mut dir = vec![0xA5u8 as i8; 36];
        ff_sobel_8(6, 6, &mut dst, 6, &mut dir, 6, &src, 6, 1);
        for y in 0..6 {
            for x in 0..6 {
                if x == 0 || y == 0 || x == 5 || y == 5 {
                    assert_eq!(dst[y * 6 + x], 0xA5, "dst border ({x},{y})");
                    assert_eq!(dir[y * 6 + x], 0xA5u8 as i8, "dir border ({x},{y})");
                } else {
                    assert_eq!(dst[y * 6 + x], 0, "dst interior ({x},{y})");
                    assert_eq!(dir[y * 6 + x], DIRECTION_VERTICAL as i8, "dir interior ({x},{y})");
                }
            }
        }
    }

    /// `ff_gaussian_blur_8` with h <= 4 is a pure row copy (the middle
    /// blur loop only runs for `j` in `min(h,2) .. h-2`).
    #[test]
    fn gblur_8_tiny_rows_copy() {
        let src: Vec<u8> = (0..12).map(|i: u8| i.wrapping_mul(13)).collect();
        // 4x3 image, linesize 4: top loop copies rows 0..1, bottom row 2.
        let mut dst = vec![0u8; 12];
        ff_gaussian_blur_8(4, 3, &mut dst, 4, &src, 4, 1);
        assert_eq!(dst, src);
        // A constant plane survives the blur unchanged (mask sums to 159).
        let src = [77u8; 64];
        let mut dst = vec![0u8; 64];
        ff_gaussian_blur_8(8, 8, &mut dst, 8, &src, 8, 1);
        assert_eq!(dst, src);
    }

    /// `ff_non_maximum_suppression` strict `>`: plateaus are dropped.
    #[test]
    fn nms_strict_maximum() {
        // 3x3, all directions horizontal, src = [1 2 1; 2 2 2; 1 2 1].
        let src: Vec<u16> = vec![
            1, 2, 1, //
            2, 2, 2, //
            1, 2, 1, //
        ];
        let dir = [DIRECTION_HORIZONTAL as i8; 9];
        let mut dst = vec![0u8; 9];
        ff_non_maximum_suppression(3, 3, &mut dst, 3, &dir, 3, &src, 3);
        // Centre (1,1) = 2 is NOT > the left/right neighbours (2) -> dropped.
        assert_eq!(dst[4], 0);
        // Only interior pixel is (1,1); borders untouched (zeroed here).
        assert_eq!(dst, vec![0u8; 9]);
    }

    /// `ff_double_threshold` hysteresis: a low pixel survives next to a high one.
    #[test]
    fn dthresh_hysteresis() {
        // 3x3: centre 100 (> low 50), one neighbour 200 (> high 150).
        let src = [
            0u8, 0, 0, //
            0, 100, 200, //
            0, 0, 0, //
        ];
        let mut dst = vec![0u8; 9];
        ff_double_threshold(50, 150, 3, 3, &mut dst, 3, &src, 3);
        assert_eq!(dst[4], 100); // kept via hysteresis
        assert_eq!(dst[5], 200); // kept via > high
        assert_eq!(dst[0], 0); // border, not > high
    }
}
