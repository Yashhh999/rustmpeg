//! H.264/AVC quarter-pel luma motion compensation - literal port of
//! `libavcodec/h264qpel.c` + `libavcodec/h264qpel.h` +
//! `libavcodec/h264qpel_template.c` + `libavcodec/bit_depth_template.c` +
//! `libavcodec/hpel_template.c` + `libavcodec/pel_template.c` +
//! `libavcodec/pixels.h` + `libavcodec/rnd_avg.h` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`H264QpelContext`] with the two C tables
//!   `put_h264_qpel_pixels_tab[3][16]` / `avg_h264_qpel_pixels_tab[3][16]`
//!   and the [`QpelMcFunc`] callback type.
//! * [`ff_h264qpel_init`]: installs every C reference kernel exactly where
//!   the C macro `SET_QPEL` / `dspfunc2` / `FPEL` does, for bit depths
//!   8 / 9 / 10 / 12 / 14 plus the `default` (8-bit) and `<= 8` / `> 8`
//!   dispatch quirks (see #Traps).
//! * All 462 `{put,avg}_h264_qpel{4,8,16}_mc{00..33}_{8,9,10,12,14,16}_c`
//!   kernels emitted by the `H264_MC` / `H264_FPEL` / `H264_LOWPASS`
//!   templates: the 6-tap horizontal / vertical / combined lowpass filters
//!   (`*_h_lowpass`, `*_v_lowpass`, `*_hv_lowpass`), the `copy_block{2,4,8,16}`
//!   helpers, the `pixels{2,4,8,16}_l2` / `pixels{2,4,8,16}` pixel combiners
//!   and the 16 quarter-pel positions `mc00` .. `mc33`.
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *dst` / `const uint8_t *src` pointers and a
//! `ptrdiff_t stride` in bytes; the pixel type (`uint8_t` for `BIT_DEPTH 8`,
//! `uint16_t` above) is baked into each template instantiation.  The Rust
//! callbacks keep the exact C shape
//!
//! ```text
//! fn(dst: &mut [u8], src: &[u8], stride: isize)
//! ```
//!
//! with `stride` in **bytes**, but use a *shifted origin* for the source so
//! the 6-tap filter's negative taps can be addressed without `unsafe`:
//!
//! * `dst` points at the **block top-left**; every write is at a
//!   non-negative offset (`dst[0]`, `dst[stride]`, `dst[8*sizeof(pixel)]`,
//!   ...).
//! * `src` points **exactly 2 rows and 2 pixels before the block top-left**
//!   (the maximum negative tap of the H.264 6-tap filter: `src[-2*stride]`
//!   and `src[-2]`).  The block therefore sits at pixel index
//!   `2 * (stride >> (sizeof(pixel)-1)) + 2` inside the slice, and every
//!   read the C code performs (including the `src - 2*srcStride` copies and
//!   the `src[-1]` / `src[-2]` taps) lands on a non-negative pixel index.
//!   This is exactly the 2-row + 2-column margin a frame buffer already
//!   carries (cf. `h264.rs`'s `soff = 2 + 2*mb_ls`).
//!
//! Row `r`, column `c` of the block is byte `r * stride + c * sizeof(pixel)`
//! relative to the block origin.  `sizeof(pixel)` is 1 for `BIT_DEPTH 8` and
//! 2 above; the C `stride >>= sizeof(pixel)-1` conversion is reproduced
//! literally (a shift, so an odd byte stride above 8 bits floors to
//! `(stride-1)/2` pixel columns - see #Documented limits).
//!
//! The C template is instantiated once per bit depth; the Rust core is
//! generic over a private `Pixel` trait (associated `BD`, `PIXELSIZE`,
//! `pixeltmp` type, pixel load/store, clip) and monomorphised for
//! `BD = 8, 9, 10, 12, 14` exactly like the five `#include
//! "h264qpel_template.c"` blocks.  `pixeltmp` is `i16` for 8/9/10 and `i32`
//! for 12/14 (the `*_hv_lowpass` scratch buffer), reproducing the C
//! truncation on store.
//!
//! All filter arithmetic is 32-bit two's-complement wrapping (`wrapping_*`),
//! matching the C `int` expressions compiled with `-fwrapv`.  The
//! `rnd_avg_pixel4` SWAR helper is used in its mathematically identical
//! per-pixel form `(a + b + 1) >> 1` (it operates independently on each
//! 8-bit / 16-bit lane with no cross-lane carries, see `rnd_avg.h`).
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_h264qpel_init_{aarch64,arm,ppc,riscv,x86,
//!   mips,loongarch}` overrides are not ported (SIMD kernels belong to
//!   `rustmpeg-simd`).  [`ff_h264qpel_init`] installs the C reference
//!   functions, which are bit-exact with the asm kernels for all valid
//!   inputs.
//! * C takes `ptrdiff_t stride` and supports negative strides when the
//!   caller points at the last row of a larger buffer.  A safe Rust slice
//!   cannot address memory before its start, so only non-negative strides
//!   are supported; a negative stride panics with a clear message.
//! * C does not bounds-check the pixel buffers; Rust panics if `dst` / `src`
//!   is too short for the written block plus its half-pel taps (the C code
//!   would read/write out of bounds).  `src` must start exactly 2 rows +
//!   2 pixels before the block (see #Mapping onto the local model); passing
//!   the block origin itself makes the negative taps panic.
//! * Above 8 bits the byte stride must be **even** (a multiple of
//!   `sizeof(pixel)`), which is a hard invariant of every FFmpeg frame
//!   allocation (`av_frame_get_buffer` aligns linesizes to 32/64 bytes).
//!   The C `stride >>= 1` conversion already floors odd strides, and the
//!   shifted-origin block position `2*(stride>>1)+2` only matches the true
//!   block offset for even strides; odd >8-bit strides are therefore
//!   rejected by construction (they would misaddress the block).
//! * `bit_depth` outside 8/9/10/12/14 follows the C `switch` `default`:
//!   the 8-bit kernels are installed for `mc10..mc33`, while `mc00` follows
//!   the `bit_depth <= 8` vs `> 8` split (16-bit pixel copy).  `bit_depth`
//!   11 and 13 are rejected by the H.264 SPS parser upstream, so only the
//!   dispatch is exercised for them (oracle cases).
//!
//! # Traps
//!
//! * `mc00` is **not** instantiated per bit depth: `H264_FPEL` is only
//!   expanded for `BIT_DEPTH == 8 || BIT_DEPTH == 9`, so the only `mc00`
//!   kernels are `put/avg_h264_qpel{4,8,16}_mc00_8_c` (8-bit pixel) and
//!   `..._mc00_16_c` (16-bit pixel, emitted by the `BIT_DEPTH 9`
//!   instantiation).  For `bit_depth > 8` the table's `[..][0]` slot points
//!   at the `_16_c` copy regardless of the actual depth.
//! * The `switch (bit_depth)` `default` arm installs the **8-bit** kernels
//!   for `mc10..mc33` for *any* depth not in {9,10,12,14} - including
//!   `bit_depth > 8` such as 11, 13, 16.  So a 16-bit context uses 16-bit
//!   `mc00` but 8-bit `mc10..mc33`.
//! * The intermediate `halfH` / `halfV` / `halfHV` / `half` buffers are
//!   **always** produced with the `put_` lowpass (clip `(b+16)>>5` /
//!   `(b+512)>>10`), even in `avg_` mode; only the final `l2` combiner and
//!   the direct `mc02` / `mc20` / `mc22` / `mc00` paths use the `avg_`
//!   operation (`(dst + c + 1) >> 1`).
//! * `mc11` / `mc31` / `mc13` / `mc33` / `mc12` / `mc32` combine a `put_`
//!   horizontal half (`halfH`) with a `put_` vertical half (`halfV`) via
//!   `pixelsN_l2`; `mc21` / `mc23` / `mc12` / `mc32` combine `halfH` /
//!   `halfV` with the `put_` *combined* `hv` half (`halfHV`).  The two
//!   families are not interchangeable.
//! * `mc22` calls the `OPNAME` (put **or** avg) `hv_lowpass` directly into
//!   `dst`; `mc02` the `OPNAME` `v_lowpass`; `mc20` the `OPNAME`
//!   `h_lowpass`.  All other positions route through `put_` intermediates.
//! * `*_hv_lowpass` is the only kernel with the `BIT_DEPTH == 10` pad
//!   (`-10 * ((1<<10)-1) = -10230`): the horizontal pass stores
//!   `tap + pad` into the `i16` scratch (keeping it in range) and the
//!   vertical pass subtracts `pad` from every tap before the second 6-tap
//!   pass.  The pad is added/subtracted per tap, not once.
//! * `pixelsN_l2` for `avg` averages **twice**: `dst = rnd_avg(dst,
//!   rnd_avg(src1, src2))` (the `op_avg` macro wraps the already-averaged
//!   `rnd_avg_pixel4(a,b)` result).  `put` stores `rnd_avg(src1, src2)`
//!   directly.
//! * `mc00` `avg` is a single average `dst = rnd_avg(dst, src)` (the
//!   `pel_template.c` `op_avg`), *not* the double average of `pixelsN_l2`.
//! * The 16-wide `h`/`v`/`hv` lowpass and the 16-wide `pixels16_l2` /
//!   `pixels16` are two 8-wide passes (`dst+8*sizeof(pixel)`,
//!   `src+8*sizeof(pixel)`, `src += 8*srcStride`, `dst += 8*dstStride`),
//!   exactly as the C `FUNC(OPNAME h264_qpel16_*)` wrappers do it.
//! * `copy_blockN` (used for the `full` scratch of the vertical positions)
//!   copies `SIZE+5` rows; the vertical lowpass then reads rows `-2..SIZE+2`
//!   of `full_mid = full + SIZE*2*sizeof(pixel)`, i.e. `full[0..]`.
//!
//! # Regenerating the oracle
//!
//! The embedded fixtures (`tests/h264qpel/h264qpel_cases.hex`,
//! `h264qpel_raw.hex`) were produced by a gcc-compiled C harness that
//! `#include`s the **verbatim** release/9.1 `libavcodec/h264qpel.c` with
//! only generated-header shims (`config.h`, `libavutil/avconfig.h`) and
//! every `ARCH_*` macro zeroed, built with `gcc -O2 -fwrapv`.  See
//! `tests/oracle_video_h264qpel.rs` for the replay.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use rustmpeg_util::char::av_clip_uint8;

/// `pixeltmp` (`h264qpel.c`): `int16_t` for `BIT_DEPTH` 8/9/10, `int32_t`
/// for 12/14.  The `*_hv_lowpass` scratch buffer element type.
trait PixTmp: Copy {
    /// C assignment `pixeltmp = int` (truncating two's-complement wrap).
    fn from_i32(v: i32) -> Self;
    /// C promotion `pixeltmp` -> `int` (sign extend).
    fn as_i32(self) -> i32;
}

impl PixTmp for i16 {
    #[inline]
    fn from_i32(v: i32) -> Self {
        v as i16
    }
    #[inline]
    fn as_i32(self) -> i32 {
        i32::from(self)
    }
}

impl PixTmp for i32 {
    #[inline]
    fn from_i32(v: i32) -> Self {
        v
    }
    #[inline]
    fn as_i32(self) -> i32 {
        self
    }
}

/// `pixel` typedef + `FUNC`/`FUNCC` depth instantiation (`bit_depth_template.c`).
///
/// Each implementation is one `#include "h264qpel_template.c"` block.
trait Pixel: Copy {
    /// `BIT_DEPTH`.
    const BD: u32;
    /// `sizeof(pixel)` in bytes: 1 for `BIT_DEPTH 8`, 2 above.
    const PIXELSIZE: usize;
    /// `pixeltmp`.
    type Tmp: PixTmp;
    /// Read one pixel at *pixel* index `i` (byte offset `i * PIXELSIZE`).
    fn rd(buf: &[u8], i: usize) -> i32;
    /// Write one pixel at *pixel* index `i` (C `pixel` assignment, truncating).
    fn wr(buf: &mut [u8], i: usize, v: i32);
    /// `CLIP` / `av_clip_pixel`: `av_clip_uint8` for 8, `av_clip_uintp2(BD)`
    /// above.
    fn clip(v: i32) -> i32;
}

/// `BIT_DEPTH 8` instantiation (`pixel = uint8_t`, `pixeltmp = int16_t`).
#[derive(Clone, Copy)]
struct Px8;
impl Pixel for Px8 {
    const BD: u32 = 8;
    const PIXELSIZE: usize = 1;
    type Tmp = i16;
    #[inline]
    fn rd(buf: &[u8], i: usize) -> i32 {
        i32::from(buf[i])
    }
    #[inline]
    fn wr(buf: &mut [u8], i: usize, v: i32) {
        buf[i] = v as u8;
    }
    #[inline]
    fn clip(v: i32) -> i32 {
        i32::from(av_clip_uint8(v))
    }
}

macro_rules! def_px16 {
    ($name:ident, $bd:literal, $tmp:ty) => {
        /// `BIT_DEPTH $bd` instantiation (`pixel = uint16_t`).
        #[derive(Clone, Copy)]
        struct $name;
        impl Pixel for $name {
            const BD: u32 = $bd;
            const PIXELSIZE: usize = 2;
            type Tmp = $tmp;
            #[inline]
            fn rd(buf: &[u8], i: usize) -> i32 {
                let b = &buf[2 * i..2 * i + 2];
                i32::from(u16::from_ne_bytes([b[0], b[1]]))
            }
            #[inline]
            fn wr(buf: &mut [u8], i: usize, v: i32) {
                let b = v as u16;
                let bytes = b.to_ne_bytes();
                buf[2 * i] = bytes[0];
                buf[2 * i + 1] = bytes[1];
            }
            #[inline]
            fn clip(v: i32) -> i32 {
                av_clip_uintp2(v, $bd)
            }
        }
    };
}

def_px16!(Px9, 9, i16);
def_px16!(Px10, 10, i16);
def_px16!(Px12, 12, i32);
def_px16!(Px14, 14, i32);
// `PIXELSIZE 16` marker for the `mc00_16_c` kernels (16-bit pixel copy /
// average; emitted by the `BIT_DEPTH 9` template block).  `BD` is only
// used by `clip`, which the copy/average path never calls.
def_px16!(Px16, 16, i32);

/// `av_clip_uintp2_c` (`libavutil/common.h`): clamp into `[0, (1<<p)-1]`.
/// The C bit-trick `(~a) >> 31 & ((1<<p)-1)` is exactly this clamp.
#[inline]
fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    let max = (1i32 << p) - 1;
    if a < 0 {
        0
    } else if a > max {
        max
    } else {
        a
    }
}

/// `base + delta` as a non-negative `usize` pixel index.  `debug_assert`
/// documents the margin contract; a violated contract wraps to a huge index
/// and panics in the slice access either way.
#[inline]
fn pix_idx(base: isize, delta: isize) -> usize {
    let i = base + delta;
    debug_assert!(i >= 0, "h264qpel: negative pixel index {i}");
    i as usize
}

/// Per-pixel equivalent of `rnd_avg_pixel4` / `rnd_avg32` / `rnd_avg64`
/// (`rnd_avg.h`): `(a + b + 1) >> 1`.  The SWAR form operates on each
/// 8-bit / 16-bit lane independently with no cross-lane carry.
#[inline]
fn rnd_avg(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

/// One H.264 6-tap filter output, `(s0+s1)*20 - (sm1+s2)*5 + (sm2+s3)`,
/// in wrapping `i32` (C `int`, `-fwrapv`).
#[inline]
fn tap6(sm2: i32, sm1: i32, s0: i32, s1: i32, s2: i32, s3: i32) -> i32 {
    s0.wrapping_add(s1)
        .wrapping_mul(20)
        .wrapping_sub(sm1.wrapping_add(s2).wrapping_mul(5))
        .wrapping_add(sm2.wrapping_add(s3))
}

/// `OPNAME` of the `H264_LOWPASS` / `H264_MC` templates.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `put_`: store `CLIP((b+16)>>5)` (or `CLIP((b+512)>>10)`).
    Put,
    /// `avg_`: store `(dst + CLIP(...) + 1) >> 1`.
    Avg,
}

/// `op_put` / `op_avg` (`h264qpel_template.c`): store the 8-bit/16-bit
/// lowpass result `(b + 16) >> 5`.
#[inline]
fn lowpass_store<P: Pixel>(dst: &mut [u8], i: usize, b: i32, op: Op) {
    let c = P::clip((b + 16) >> 5);
    if op == Op::Avg {
        let a = P::rd(dst, i);
        P::wr(dst, i, (a + c + 1) >> 1);
    } else {
        P::wr(dst, i, c);
    }
}

/// `op2_put` / `op2_avg` (`h264qpel_template.c`): store the combined
/// lowpass result `(b + 512) >> 10`.
#[inline]
fn hv_store<P: Pixel>(dst: &mut [u8], i: usize, b: i32, op: Op) {
    let c = P::clip((b + 512) >> 10);
    if op == Op::Avg {
        let a = P::rd(dst, i);
        P::wr(dst, i, (a + c + 1) >> 1);
    } else {
        P::wr(dst, i, c);
    }
}

/// `FUNC(copy_block2/4/8/16)` (`h264qpel_template.c`): copy `N` pixels per
/// row, `h` rows.  Byte strides are converted with the C
/// `>>= sizeof(pixel)-1` shift.  `base_d` / `base_s` are pixel offsets.
fn copy_block<P: Pixel, const N: usize>(
    dst: &mut [u8],
    src: &[u8],
    dst_stride: isize,
    src_stride: isize,
    h: isize,
    base_d: isize,
    base_s: isize,
) {
    let ds = dst_stride >> (P::PIXELSIZE - 1);
    let ss = src_stride >> (P::PIXELSIZE - 1);
    for i in 0..h {
        let d = base_d + i * ds;
        let s = base_s + i * ss;
        for x in 0..N {
            let v = P::rd(src, pix_idx(s, x as isize));
            P::wr(dst, pix_idx(d, x as isize), v);
        }
    }
}

/// `FUNC(OPNAME _pixelsN_l2)` (`hpel_template.c`): combine two sources.
///
/// `put`: `dst = rnd_avg(src1, src2)`.  `avg`: the `op_avg` macro averages
/// *twice*, `dst = rnd_avg(dst, rnd_avg(src1, src2))`.  Byte strides are
/// converted with the C `>>= sizeof(pixel)-1` shift (the C reads are
/// `pixel4` at `i * src_stride` byte offsets).
fn pixels_l2<P: Pixel, const N: usize>(
    op: Op,
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: isize,
    base_d: isize,
    base_s1: isize,
    base_s2: isize,
) {
    let ds = dst_stride >> (P::PIXELSIZE - 1);
    let s1 = src_stride1 >> (P::PIXELSIZE - 1);
    let s2 = src_stride2 >> (P::PIXELSIZE - 1);
    for i in 0..h {
        let d = base_d + i * ds;
        let a = base_s1 + i * s1;
        let b = base_s2 + i * s2;
        for x in 0..N {
            let v = rnd_avg(
                P::rd(src1, pix_idx(a, x as isize)),
                P::rd(src2, pix_idx(b, x as isize)),
            );
            if op == Op::Avg {
                let dv = P::rd(dst, pix_idx(d, x as isize));
                P::wr(dst, pix_idx(d, x as isize), rnd_avg(dv, v));
            } else {
                P::wr(dst, pix_idx(d, x as isize), v);
            }
        }
    }
}

/// `FUNCC(OPNAME _pixelsN)` (`pel_template.c`), the `mc00` kernel: `put`
/// copies `N`x`N`, `avg` is a *single* average `dst = rnd_avg(dst, src)`.
fn pixels_n<P: Pixel, const N: usize>(
    op: Op,
    dst: &mut [u8],
    src: &[u8],
    stride: isize,
    base_d: isize,
    base_s: isize,
) {
    let s = stride >> (P::PIXELSIZE - 1);
    for y in 0..N {
        let d = base_d + y as isize * s;
        let ss = base_s + y as isize * s;
        for x in 0..N {
            let v = P::rd(src, pix_idx(ss, x as isize));
            if op == Op::Avg {
                let dv = P::rd(dst, pix_idx(d, x as isize));
                P::wr(dst, pix_idx(d, x as isize), rnd_avg(dv, v));
            } else {
                P::wr(dst, pix_idx(d, x as isize), v);
            }
        }
    }
}

/// `FUNC(OPNAME h264_qpelN_h_lowpass)` (`H264_LOWPASS`): horizontal 6-tap
/// filter, `N` rows of `N` outputs.  Reads `src[-2..N+2]` per row.
fn h_lowpass<P: Pixel, const N: usize>(
    op: Op,
    dst: &mut [u8],
    src: &[u8],
    dst_stride: isize,
    src_stride: isize,
    base_d: isize,
    base_s: isize,
) {
    let ds = dst_stride >> (P::PIXELSIZE - 1);
    let ss = src_stride >> (P::PIXELSIZE - 1);
    for y in 0..N {
        let d = base_d + y as isize * ds;
        let s = base_s + y as isize * ss;
        for x in 0..N {
            let v = tap6(
                P::rd(src, pix_idx(s, x as isize - 2)),
                P::rd(src, pix_idx(s, x as isize - 1)),
                P::rd(src, pix_idx(s, x as isize)),
                P::rd(src, pix_idx(s, x as isize + 1)),
                P::rd(src, pix_idx(s, x as isize + 2)),
                P::rd(src, pix_idx(s, x as isize + 3)),
            );
            lowpass_store::<P>(dst, pix_idx(d, x as isize), v, op);
        }
    }
}

/// `FUNC(OPNAME h264_qpelN_v_lowpass)` (`H264_LOWPASS`): vertical 6-tap
/// filter, `N` columns of `N` outputs.  Reads rows `-2..N+2`.
fn v_lowpass<P: Pixel, const N: usize>(
    op: Op,
    dst: &mut [u8],
    src: &[u8],
    dst_stride: isize,
    src_stride: isize,
    base_d: isize,
    base_s: isize,
) {
    let ds = dst_stride >> (P::PIXELSIZE - 1);
    let ss = src_stride >> (P::PIXELSIZE - 1);
    for x in 0..N {
        for y in 0..N {
            let s = base_s + (y as isize - 2) * ss + x as isize;
            let v = tap6(
                P::rd(src, pix_idx(s, 0)),
                P::rd(src, pix_idx(s, ss)),
                P::rd(src, pix_idx(s, 2 * ss)),
                P::rd(src, pix_idx(s, 3 * ss)),
                P::rd(src, pix_idx(s, 4 * ss)),
                P::rd(src, pix_idx(s, 5 * ss)),
            );
            lowpass_store::<P>(dst, pix_idx(base_d, y as isize * ds + x as isize), v, op);
        }
    }
}

/// `FUNC(OPNAME h264_qpelN_hv_lowpass)` (`H264_LOWPASS`): combined
/// horizontal + vertical 6-tap filter.  The horizontal pass stores
/// `tap + pad` into the `pixeltmp` scratch (rows `-2..N+2`), the vertical
/// pass subtracts `pad` from every tap and runs the second 6-tap pass.
/// `tmp_stride` is in `pixeltmp` elements (`N * sizeof(pixel)` in C).
fn hv_lowpass<P: Pixel, const N: usize>(
    op: Op,
    dst: &mut [u8],
    src: &[u8],
    dst_stride: isize,
    tmp_stride: isize,
    src_stride: isize,
    base_d: isize,
    base_s: isize,
) {
    let ds = dst_stride >> (P::PIXELSIZE - 1);
    let ss = src_stride >> (P::PIXELSIZE - 1);
    let ts = tmp_stride;
    // `const int pad = (BIT_DEPTH == 10) ? (-10 * ((1<<BIT_DEPTH)-1)) : 0;`
    let pad = if P::BD == 10 {
        -10 * ((1i32 << 10) - 1)
    } else {
        0
    };
    // `pixeltmp tmp[SIZE*(SIZE+5)*sizeof(pixel)]` (max 16*21*2 = 672).
    let mut tmp = [P::Tmp::from_i32(0); 672];
    // Horizontal pass: `src -= 2*srcStride`, then N+5 rows.
    for i in 0..(N as isize + 5) {
        let srow = base_s + (i - 2) * ss;
        for x in 0..N {
            let s = srow + x as isize;
            let v = tap6(
                P::rd(src, pix_idx(s, -2)),
                P::rd(src, pix_idx(s, -1)),
                P::rd(src, pix_idx(s, 0)),
                P::rd(src, pix_idx(s, 1)),
                P::rd(src, pix_idx(s, 2)),
                P::rd(src, pix_idx(s, 3)),
            )
            .wrapping_add(pad);
            tmp[(i * ts + x as isize) as usize] = P::Tmp::from_i32(v);
        }
    }
    // `tmp -= tmpStride*(h+5-2)` -> row 2 == block row 0.
    let tbase = 2 * ts;
    for x in 0..N {
        for y in 0..N {
            let t = tbase + (y as isize - 2) * ts + x as isize;
            let v = tap6(
                P::Tmp::as_i32(tmp[t as usize]).wrapping_sub(pad),
                P::Tmp::as_i32(tmp[(t + ts) as usize]).wrapping_sub(pad),
                P::Tmp::as_i32(tmp[(t + 2 * ts) as usize]).wrapping_sub(pad),
                P::Tmp::as_i32(tmp[(t + 3 * ts) as usize]).wrapping_sub(pad),
                P::Tmp::as_i32(tmp[(t + 4 * ts) as usize]).wrapping_sub(pad),
                P::Tmp::as_i32(tmp[(t + 5 * ts) as usize]).wrapping_sub(pad),
            );
            hv_store::<P>(dst, pix_idx(base_d, y as isize * ds + x as isize), v, op);
        }
    }
}

/// `H264_MC` / `H264_FPEL` body: one `{put,avg}_h264_qpelN_mc{xy}` kernel.
/// `mc` is the table slot (0..=15).  `base` is the block's pixel offset in
/// the shifted-origin `src` slice (`2*(stride>>1)+2`).
fn qpel_mc<P: Pixel, const N: usize>(
    op: Op,
    mc: usize,
    dst: &mut [u8],
    src: &[u8],
    stride: isize,
) {
    let ss = stride >> (P::PIXELSIZE - 1);
    let base = 2 * ss + 2;
    // `SIZE*sizeof(pixel)` byte stride of the N*N half / scratch buffers.
    let sp = (N * P::PIXELSIZE) as isize;
    // `uint8_t half[SIZE*SIZE*sizeof(pixel)]` (max 512) and
    // `uint8_t full[SIZE*(SIZE+5)*sizeof(pixel)]` (max 672).
    let mut half = [0u8; 672];
    let mut full = [0u8; 672];
    let mut half_h = [0u8; 672];
    let mut half_v = [0u8; 672];
    let mut half_hv = [0u8; 672];
    // `full_mid = full + SIZE*2*sizeof(pixel)` -> pixel offset 2*N.
    let full_mid = 2 * (N as isize);
    let n5 = N as isize + 5;

    match mc {
        0 => {
            // H264_FPEL: FUNCC(OPNAME pixels SIZE)(dst, src, stride, SIZE)
            pixels_n::<P, N>(op, dst, src, stride, 0, base);
        }
        1 => {
            // mc10
            h_lowpass::<P, N>(Op::Put, &mut half, src, sp, stride, 0, base);
            pixels_l2::<P, N>(op, dst, src, &half, stride, stride, sp, N as isize, 0, base, 0);
        }
        2 => {
            // mc20
            h_lowpass::<P, N>(op, dst, src, stride, stride, 0, base);
        }
        3 => {
            // mc30: l2 with src+sizeof(pixel) (one pixel to the right)
            h_lowpass::<P, N>(Op::Put, &mut half, src, sp, stride, 0, base);
            pixels_l2::<P, N>(op, dst, src, &half, stride, stride, sp, N as isize, 0, base + 1, 0);
        }
        4 => {
            // mc01
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss);
            v_lowpass::<P, N>(Op::Put, &mut half, &full, sp, sp, 0, full_mid);
            pixels_l2::<P, N>(op, dst, &full, &half, stride, sp, sp, N as isize, 0, full_mid, 0);
        }
        5 => {
            // mc11
            h_lowpass::<P, N>(Op::Put, &mut half_h, src, sp, stride, 0, base);
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss);
            v_lowpass::<P, N>(Op::Put, &mut half_v, &full, sp, sp, 0, full_mid);
            pixels_l2::<P, N>(op, dst, &half_h, &half_v, stride, sp, sp, N as isize, 0, 0, 0);
        }
        6 => {
            // mc21
            h_lowpass::<P, N>(Op::Put, &mut half_h, src, sp, stride, 0, base);
            hv_lowpass::<P, N>(Op::Put, &mut half_hv, src, sp, sp, stride, 0, base);
            pixels_l2::<P, N>(op, dst, &half_h, &half_hv, stride, sp, sp, N as isize, 0, 0, 0);
        }
        7 => {
            // mc31: copy from src - 2*stride + sizeof(pixel) (one pixel right)
            h_lowpass::<P, N>(Op::Put, &mut half_h, src, sp, stride, 0, base);
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss + 1);
            v_lowpass::<P, N>(Op::Put, &mut half_v, &full, sp, sp, 0, full_mid);
            pixels_l2::<P, N>(op, dst, &half_h, &half_v, stride, sp, sp, N as isize, 0, 0, 0);
        }
        8 => {
            // mc02
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss);
            v_lowpass::<P, N>(op, dst, &full, stride, sp, 0, full_mid);
        }
        9 => {
            // mc12
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss);
            v_lowpass::<P, N>(Op::Put, &mut half_v, &full, sp, sp, 0, full_mid);
            hv_lowpass::<P, N>(Op::Put, &mut half_hv, src, sp, sp, stride, 0, base);
            pixels_l2::<P, N>(op, dst, &half_v, &half_hv, stride, sp, sp, N as isize, 0, 0, 0);
        }
        10 => {
            // mc22
            hv_lowpass::<P, N>(op, dst, src, stride, sp, stride, 0, base);
        }
        11 => {
            // mc32: copy from src - 2*stride + sizeof(pixel) (one pixel right)
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss + 1);
            v_lowpass::<P, N>(Op::Put, &mut half_v, &full, sp, sp, 0, full_mid);
            hv_lowpass::<P, N>(Op::Put, &mut half_hv, src, sp, sp, stride, 0, base);
            pixels_l2::<P, N>(op, dst, &half_v, &half_hv, stride, sp, sp, N as isize, 0, 0, 0);
        }
        12 => {
            // mc03: l2 with full_mid + SIZE*sizeof(pixel)
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss);
            v_lowpass::<P, N>(Op::Put, &mut half, &full, sp, sp, 0, full_mid);
            pixels_l2::<P, N>(op, dst, &full, &half, stride, sp, sp, N as isize, 0, full_mid + N as isize, 0);
        }
        13 => {
            // mc13: h_lowpass from src + stride
            h_lowpass::<P, N>(Op::Put, &mut half_h, src, sp, stride, 0, base + ss);
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss);
            v_lowpass::<P, N>(Op::Put, &mut half_v, &full, sp, sp, 0, full_mid);
            pixels_l2::<P, N>(op, dst, &half_h, &half_v, stride, sp, sp, N as isize, 0, 0, 0);
        }
        14 => {
            // mc23: h_lowpass from src + stride
            h_lowpass::<P, N>(Op::Put, &mut half_h, src, sp, stride, 0, base + ss);
            hv_lowpass::<P, N>(Op::Put, &mut half_hv, src, sp, sp, stride, 0, base);
            pixels_l2::<P, N>(op, dst, &half_h, &half_hv, stride, sp, sp, N as isize, 0, 0, 0);
        }
        _ => {
            // mc33: h_lowpass from src + stride, copy from src - 2*stride
            // + sizeof(pixel) (one pixel right)
            h_lowpass::<P, N>(Op::Put, &mut half_h, src, sp, stride, 0, base + ss);
            copy_block::<P, N>(&mut full, src, sp, stride, n5, 0, base - 2 * ss + 1);
            v_lowpass::<P, N>(Op::Put, &mut half_v, &full, sp, sp, 0, full_mid);
            pixels_l2::<P, N>(op, dst, &half_h, &half_v, stride, sp, sp, N as isize, 0, 0, 0);
        }
    }
}

/// `qpel_mc_func` (`qpeldsp.h`): `void (*)(uint8_t *dst, const uint8_t *src,
/// ptrdiff_t stride)`.
///
/// # Margin contract
///
/// `dst` points at the block top-left.  `src` points **exactly 2 rows and 2
/// pixels before** the block top-left (the maximum negative 6-tap tap), so
/// the block sits at pixel index `2*(stride>>1)+2` in the slice.  `stride`
/// is in bytes and must be non-negative (and even above 8 bits).  See the
/// module documentation for the full mapping.
pub type QpelMcFunc = fn(&mut [u8], &[u8], isize);

/// `H264QpelContext` (`h264qpel.h`).
///
/// `[0]` = 16-wide, `[1]` = 8-wide, `[2]` = 4-wide; slot index is
/// `xhalfpel + 2*yhalfpel` (`mc00`..`mc33`).
#[derive(Clone, Copy)]
pub struct H264QpelContext {
    /// `qpel_mc_func put_h264_qpel_pixels_tab[3][16]`.
    pub put_h264_qpel_pixels_tab: [[QpelMcFunc; 16]; 3],
    /// `qpel_mc_func avg_h264_qpel_pixels_tab[3][16]`.
    pub avg_h264_qpel_pixels_tab: [[QpelMcFunc; 16]; 3],
}

impl Default for H264QpelContext {
    fn default() -> Self {
        let mut c = Self {
            put_h264_qpel_pixels_tab: [[put_h264_qpel16_mc00_8_c; 16]; 3],
            avg_h264_qpel_pixels_tab: [[avg_h264_qpel16_mc00_8_c; 16]; 3],
        };
        ff_h264qpel_init(&mut c, 8);
        c
    }
}

/// One `{put,avg}_h264_qpel{4,8,16}_mc{xy}_{depth}_c` kernel: the C
/// `H264_MC` / `H264_FPEL` template instantiation for one
/// `(OPNAME, SIZE, BIT_DEPTH)` triple.
macro_rules! def_mc {
    ($name:ident, $px:ty, $op:expr, $n:literal, $mc:expr) => {
        pub fn $name(dst: &mut [u8], src: &[u8], stride: isize) {
            qpel_mc::<$px, $n>($op, $mc, dst, src, stride);
        }
    };
}

def_mc!(put_h264_qpel16_mc00_8_c, Px8, Op::Put, 16, 0);
def_mc!(put_h264_qpel16_mc00_16_c, Px16, Op::Put, 16, 0);
def_mc!(put_h264_qpel8_mc00_8_c, Px8, Op::Put, 8, 0);
def_mc!(put_h264_qpel8_mc00_16_c, Px16, Op::Put, 8, 0);
def_mc!(put_h264_qpel4_mc00_8_c, Px8, Op::Put, 4, 0);
def_mc!(put_h264_qpel4_mc00_16_c, Px16, Op::Put, 4, 0);
def_mc!(avg_h264_qpel16_mc00_8_c, Px8, Op::Avg, 16, 0);
def_mc!(avg_h264_qpel16_mc00_16_c, Px16, Op::Avg, 16, 0);
def_mc!(avg_h264_qpel8_mc00_8_c, Px8, Op::Avg, 8, 0);
def_mc!(avg_h264_qpel8_mc00_16_c, Px16, Op::Avg, 8, 0);
def_mc!(avg_h264_qpel4_mc00_8_c, Px8, Op::Avg, 4, 0);
def_mc!(avg_h264_qpel4_mc00_16_c, Px16, Op::Avg, 4, 0);

def_mc!(put_h264_qpel16_mc10_8_c, Px8, Op::Put, 16, 1);
def_mc!(put_h264_qpel16_mc20_8_c, Px8, Op::Put, 16, 2);
def_mc!(put_h264_qpel16_mc30_8_c, Px8, Op::Put, 16, 3);
def_mc!(put_h264_qpel16_mc01_8_c, Px8, Op::Put, 16, 4);
def_mc!(put_h264_qpel16_mc11_8_c, Px8, Op::Put, 16, 5);
def_mc!(put_h264_qpel16_mc21_8_c, Px8, Op::Put, 16, 6);
def_mc!(put_h264_qpel16_mc31_8_c, Px8, Op::Put, 16, 7);
def_mc!(put_h264_qpel16_mc02_8_c, Px8, Op::Put, 16, 8);
def_mc!(put_h264_qpel16_mc12_8_c, Px8, Op::Put, 16, 9);
def_mc!(put_h264_qpel16_mc22_8_c, Px8, Op::Put, 16, 10);
def_mc!(put_h264_qpel16_mc32_8_c, Px8, Op::Put, 16, 11);
def_mc!(put_h264_qpel16_mc03_8_c, Px8, Op::Put, 16, 12);
def_mc!(put_h264_qpel16_mc13_8_c, Px8, Op::Put, 16, 13);
def_mc!(put_h264_qpel16_mc23_8_c, Px8, Op::Put, 16, 14);
def_mc!(put_h264_qpel16_mc33_8_c, Px8, Op::Put, 16, 15);
def_mc!(put_h264_qpel16_mc10_9_c, Px9, Op::Put, 16, 1);
def_mc!(put_h264_qpel16_mc20_9_c, Px9, Op::Put, 16, 2);
def_mc!(put_h264_qpel16_mc30_9_c, Px9, Op::Put, 16, 3);
def_mc!(put_h264_qpel16_mc01_9_c, Px9, Op::Put, 16, 4);
def_mc!(put_h264_qpel16_mc11_9_c, Px9, Op::Put, 16, 5);
def_mc!(put_h264_qpel16_mc21_9_c, Px9, Op::Put, 16, 6);
def_mc!(put_h264_qpel16_mc31_9_c, Px9, Op::Put, 16, 7);
def_mc!(put_h264_qpel16_mc02_9_c, Px9, Op::Put, 16, 8);
def_mc!(put_h264_qpel16_mc12_9_c, Px9, Op::Put, 16, 9);
def_mc!(put_h264_qpel16_mc22_9_c, Px9, Op::Put, 16, 10);
def_mc!(put_h264_qpel16_mc32_9_c, Px9, Op::Put, 16, 11);
def_mc!(put_h264_qpel16_mc03_9_c, Px9, Op::Put, 16, 12);
def_mc!(put_h264_qpel16_mc13_9_c, Px9, Op::Put, 16, 13);
def_mc!(put_h264_qpel16_mc23_9_c, Px9, Op::Put, 16, 14);
def_mc!(put_h264_qpel16_mc33_9_c, Px9, Op::Put, 16, 15);
def_mc!(put_h264_qpel16_mc10_10_c, Px10, Op::Put, 16, 1);
def_mc!(put_h264_qpel16_mc20_10_c, Px10, Op::Put, 16, 2);
def_mc!(put_h264_qpel16_mc30_10_c, Px10, Op::Put, 16, 3);
def_mc!(put_h264_qpel16_mc01_10_c, Px10, Op::Put, 16, 4);
def_mc!(put_h264_qpel16_mc11_10_c, Px10, Op::Put, 16, 5);
def_mc!(put_h264_qpel16_mc21_10_c, Px10, Op::Put, 16, 6);
def_mc!(put_h264_qpel16_mc31_10_c, Px10, Op::Put, 16, 7);
def_mc!(put_h264_qpel16_mc02_10_c, Px10, Op::Put, 16, 8);
def_mc!(put_h264_qpel16_mc12_10_c, Px10, Op::Put, 16, 9);
def_mc!(put_h264_qpel16_mc22_10_c, Px10, Op::Put, 16, 10);
def_mc!(put_h264_qpel16_mc32_10_c, Px10, Op::Put, 16, 11);
def_mc!(put_h264_qpel16_mc03_10_c, Px10, Op::Put, 16, 12);
def_mc!(put_h264_qpel16_mc13_10_c, Px10, Op::Put, 16, 13);
def_mc!(put_h264_qpel16_mc23_10_c, Px10, Op::Put, 16, 14);
def_mc!(put_h264_qpel16_mc33_10_c, Px10, Op::Put, 16, 15);
def_mc!(put_h264_qpel16_mc10_12_c, Px12, Op::Put, 16, 1);
def_mc!(put_h264_qpel16_mc20_12_c, Px12, Op::Put, 16, 2);
def_mc!(put_h264_qpel16_mc30_12_c, Px12, Op::Put, 16, 3);
def_mc!(put_h264_qpel16_mc01_12_c, Px12, Op::Put, 16, 4);
def_mc!(put_h264_qpel16_mc11_12_c, Px12, Op::Put, 16, 5);
def_mc!(put_h264_qpel16_mc21_12_c, Px12, Op::Put, 16, 6);
def_mc!(put_h264_qpel16_mc31_12_c, Px12, Op::Put, 16, 7);
def_mc!(put_h264_qpel16_mc02_12_c, Px12, Op::Put, 16, 8);
def_mc!(put_h264_qpel16_mc12_12_c, Px12, Op::Put, 16, 9);
def_mc!(put_h264_qpel16_mc22_12_c, Px12, Op::Put, 16, 10);
def_mc!(put_h264_qpel16_mc32_12_c, Px12, Op::Put, 16, 11);
def_mc!(put_h264_qpel16_mc03_12_c, Px12, Op::Put, 16, 12);
def_mc!(put_h264_qpel16_mc13_12_c, Px12, Op::Put, 16, 13);
def_mc!(put_h264_qpel16_mc23_12_c, Px12, Op::Put, 16, 14);
def_mc!(put_h264_qpel16_mc33_12_c, Px12, Op::Put, 16, 15);
def_mc!(put_h264_qpel16_mc10_14_c, Px14, Op::Put, 16, 1);
def_mc!(put_h264_qpel16_mc20_14_c, Px14, Op::Put, 16, 2);
def_mc!(put_h264_qpel16_mc30_14_c, Px14, Op::Put, 16, 3);
def_mc!(put_h264_qpel16_mc01_14_c, Px14, Op::Put, 16, 4);
def_mc!(put_h264_qpel16_mc11_14_c, Px14, Op::Put, 16, 5);
def_mc!(put_h264_qpel16_mc21_14_c, Px14, Op::Put, 16, 6);
def_mc!(put_h264_qpel16_mc31_14_c, Px14, Op::Put, 16, 7);
def_mc!(put_h264_qpel16_mc02_14_c, Px14, Op::Put, 16, 8);
def_mc!(put_h264_qpel16_mc12_14_c, Px14, Op::Put, 16, 9);
def_mc!(put_h264_qpel16_mc22_14_c, Px14, Op::Put, 16, 10);
def_mc!(put_h264_qpel16_mc32_14_c, Px14, Op::Put, 16, 11);
def_mc!(put_h264_qpel16_mc03_14_c, Px14, Op::Put, 16, 12);
def_mc!(put_h264_qpel16_mc13_14_c, Px14, Op::Put, 16, 13);
def_mc!(put_h264_qpel16_mc23_14_c, Px14, Op::Put, 16, 14);
def_mc!(put_h264_qpel16_mc33_14_c, Px14, Op::Put, 16, 15);
def_mc!(put_h264_qpel8_mc10_8_c, Px8, Op::Put, 8, 1);
def_mc!(put_h264_qpel8_mc20_8_c, Px8, Op::Put, 8, 2);
def_mc!(put_h264_qpel8_mc30_8_c, Px8, Op::Put, 8, 3);
def_mc!(put_h264_qpel8_mc01_8_c, Px8, Op::Put, 8, 4);
def_mc!(put_h264_qpel8_mc11_8_c, Px8, Op::Put, 8, 5);
def_mc!(put_h264_qpel8_mc21_8_c, Px8, Op::Put, 8, 6);
def_mc!(put_h264_qpel8_mc31_8_c, Px8, Op::Put, 8, 7);
def_mc!(put_h264_qpel8_mc02_8_c, Px8, Op::Put, 8, 8);
def_mc!(put_h264_qpel8_mc12_8_c, Px8, Op::Put, 8, 9);
def_mc!(put_h264_qpel8_mc22_8_c, Px8, Op::Put, 8, 10);
def_mc!(put_h264_qpel8_mc32_8_c, Px8, Op::Put, 8, 11);
def_mc!(put_h264_qpel8_mc03_8_c, Px8, Op::Put, 8, 12);
def_mc!(put_h264_qpel8_mc13_8_c, Px8, Op::Put, 8, 13);
def_mc!(put_h264_qpel8_mc23_8_c, Px8, Op::Put, 8, 14);
def_mc!(put_h264_qpel8_mc33_8_c, Px8, Op::Put, 8, 15);
def_mc!(put_h264_qpel8_mc10_9_c, Px9, Op::Put, 8, 1);
def_mc!(put_h264_qpel8_mc20_9_c, Px9, Op::Put, 8, 2);
def_mc!(put_h264_qpel8_mc30_9_c, Px9, Op::Put, 8, 3);
def_mc!(put_h264_qpel8_mc01_9_c, Px9, Op::Put, 8, 4);
def_mc!(put_h264_qpel8_mc11_9_c, Px9, Op::Put, 8, 5);
def_mc!(put_h264_qpel8_mc21_9_c, Px9, Op::Put, 8, 6);
def_mc!(put_h264_qpel8_mc31_9_c, Px9, Op::Put, 8, 7);
def_mc!(put_h264_qpel8_mc02_9_c, Px9, Op::Put, 8, 8);
def_mc!(put_h264_qpel8_mc12_9_c, Px9, Op::Put, 8, 9);
def_mc!(put_h264_qpel8_mc22_9_c, Px9, Op::Put, 8, 10);
def_mc!(put_h264_qpel8_mc32_9_c, Px9, Op::Put, 8, 11);
def_mc!(put_h264_qpel8_mc03_9_c, Px9, Op::Put, 8, 12);
def_mc!(put_h264_qpel8_mc13_9_c, Px9, Op::Put, 8, 13);
def_mc!(put_h264_qpel8_mc23_9_c, Px9, Op::Put, 8, 14);
def_mc!(put_h264_qpel8_mc33_9_c, Px9, Op::Put, 8, 15);
def_mc!(put_h264_qpel8_mc10_10_c, Px10, Op::Put, 8, 1);
def_mc!(put_h264_qpel8_mc20_10_c, Px10, Op::Put, 8, 2);
def_mc!(put_h264_qpel8_mc30_10_c, Px10, Op::Put, 8, 3);
def_mc!(put_h264_qpel8_mc01_10_c, Px10, Op::Put, 8, 4);
def_mc!(put_h264_qpel8_mc11_10_c, Px10, Op::Put, 8, 5);
def_mc!(put_h264_qpel8_mc21_10_c, Px10, Op::Put, 8, 6);
def_mc!(put_h264_qpel8_mc31_10_c, Px10, Op::Put, 8, 7);
def_mc!(put_h264_qpel8_mc02_10_c, Px10, Op::Put, 8, 8);
def_mc!(put_h264_qpel8_mc12_10_c, Px10, Op::Put, 8, 9);
def_mc!(put_h264_qpel8_mc22_10_c, Px10, Op::Put, 8, 10);
def_mc!(put_h264_qpel8_mc32_10_c, Px10, Op::Put, 8, 11);
def_mc!(put_h264_qpel8_mc03_10_c, Px10, Op::Put, 8, 12);
def_mc!(put_h264_qpel8_mc13_10_c, Px10, Op::Put, 8, 13);
def_mc!(put_h264_qpel8_mc23_10_c, Px10, Op::Put, 8, 14);
def_mc!(put_h264_qpel8_mc33_10_c, Px10, Op::Put, 8, 15);
def_mc!(put_h264_qpel8_mc10_12_c, Px12, Op::Put, 8, 1);
def_mc!(put_h264_qpel8_mc20_12_c, Px12, Op::Put, 8, 2);
def_mc!(put_h264_qpel8_mc30_12_c, Px12, Op::Put, 8, 3);
def_mc!(put_h264_qpel8_mc01_12_c, Px12, Op::Put, 8, 4);
def_mc!(put_h264_qpel8_mc11_12_c, Px12, Op::Put, 8, 5);
def_mc!(put_h264_qpel8_mc21_12_c, Px12, Op::Put, 8, 6);
def_mc!(put_h264_qpel8_mc31_12_c, Px12, Op::Put, 8, 7);
def_mc!(put_h264_qpel8_mc02_12_c, Px12, Op::Put, 8, 8);
def_mc!(put_h264_qpel8_mc12_12_c, Px12, Op::Put, 8, 9);
def_mc!(put_h264_qpel8_mc22_12_c, Px12, Op::Put, 8, 10);
def_mc!(put_h264_qpel8_mc32_12_c, Px12, Op::Put, 8, 11);
def_mc!(put_h264_qpel8_mc03_12_c, Px12, Op::Put, 8, 12);
def_mc!(put_h264_qpel8_mc13_12_c, Px12, Op::Put, 8, 13);
def_mc!(put_h264_qpel8_mc23_12_c, Px12, Op::Put, 8, 14);
def_mc!(put_h264_qpel8_mc33_12_c, Px12, Op::Put, 8, 15);
def_mc!(put_h264_qpel8_mc10_14_c, Px14, Op::Put, 8, 1);
def_mc!(put_h264_qpel8_mc20_14_c, Px14, Op::Put, 8, 2);
def_mc!(put_h264_qpel8_mc30_14_c, Px14, Op::Put, 8, 3);
def_mc!(put_h264_qpel8_mc01_14_c, Px14, Op::Put, 8, 4);
def_mc!(put_h264_qpel8_mc11_14_c, Px14, Op::Put, 8, 5);
def_mc!(put_h264_qpel8_mc21_14_c, Px14, Op::Put, 8, 6);
def_mc!(put_h264_qpel8_mc31_14_c, Px14, Op::Put, 8, 7);
def_mc!(put_h264_qpel8_mc02_14_c, Px14, Op::Put, 8, 8);
def_mc!(put_h264_qpel8_mc12_14_c, Px14, Op::Put, 8, 9);
def_mc!(put_h264_qpel8_mc22_14_c, Px14, Op::Put, 8, 10);
def_mc!(put_h264_qpel8_mc32_14_c, Px14, Op::Put, 8, 11);
def_mc!(put_h264_qpel8_mc03_14_c, Px14, Op::Put, 8, 12);
def_mc!(put_h264_qpel8_mc13_14_c, Px14, Op::Put, 8, 13);
def_mc!(put_h264_qpel8_mc23_14_c, Px14, Op::Put, 8, 14);
def_mc!(put_h264_qpel8_mc33_14_c, Px14, Op::Put, 8, 15);
def_mc!(put_h264_qpel4_mc10_8_c, Px8, Op::Put, 4, 1);
def_mc!(put_h264_qpel4_mc20_8_c, Px8, Op::Put, 4, 2);
def_mc!(put_h264_qpel4_mc30_8_c, Px8, Op::Put, 4, 3);
def_mc!(put_h264_qpel4_mc01_8_c, Px8, Op::Put, 4, 4);
def_mc!(put_h264_qpel4_mc11_8_c, Px8, Op::Put, 4, 5);
def_mc!(put_h264_qpel4_mc21_8_c, Px8, Op::Put, 4, 6);
def_mc!(put_h264_qpel4_mc31_8_c, Px8, Op::Put, 4, 7);
def_mc!(put_h264_qpel4_mc02_8_c, Px8, Op::Put, 4, 8);
def_mc!(put_h264_qpel4_mc12_8_c, Px8, Op::Put, 4, 9);
def_mc!(put_h264_qpel4_mc22_8_c, Px8, Op::Put, 4, 10);
def_mc!(put_h264_qpel4_mc32_8_c, Px8, Op::Put, 4, 11);
def_mc!(put_h264_qpel4_mc03_8_c, Px8, Op::Put, 4, 12);
def_mc!(put_h264_qpel4_mc13_8_c, Px8, Op::Put, 4, 13);
def_mc!(put_h264_qpel4_mc23_8_c, Px8, Op::Put, 4, 14);
def_mc!(put_h264_qpel4_mc33_8_c, Px8, Op::Put, 4, 15);
def_mc!(put_h264_qpel4_mc10_9_c, Px9, Op::Put, 4, 1);
def_mc!(put_h264_qpel4_mc20_9_c, Px9, Op::Put, 4, 2);
def_mc!(put_h264_qpel4_mc30_9_c, Px9, Op::Put, 4, 3);
def_mc!(put_h264_qpel4_mc01_9_c, Px9, Op::Put, 4, 4);
def_mc!(put_h264_qpel4_mc11_9_c, Px9, Op::Put, 4, 5);
def_mc!(put_h264_qpel4_mc21_9_c, Px9, Op::Put, 4, 6);
def_mc!(put_h264_qpel4_mc31_9_c, Px9, Op::Put, 4, 7);
def_mc!(put_h264_qpel4_mc02_9_c, Px9, Op::Put, 4, 8);
def_mc!(put_h264_qpel4_mc12_9_c, Px9, Op::Put, 4, 9);
def_mc!(put_h264_qpel4_mc22_9_c, Px9, Op::Put, 4, 10);
def_mc!(put_h264_qpel4_mc32_9_c, Px9, Op::Put, 4, 11);
def_mc!(put_h264_qpel4_mc03_9_c, Px9, Op::Put, 4, 12);
def_mc!(put_h264_qpel4_mc13_9_c, Px9, Op::Put, 4, 13);
def_mc!(put_h264_qpel4_mc23_9_c, Px9, Op::Put, 4, 14);
def_mc!(put_h264_qpel4_mc33_9_c, Px9, Op::Put, 4, 15);
def_mc!(put_h264_qpel4_mc10_10_c, Px10, Op::Put, 4, 1);
def_mc!(put_h264_qpel4_mc20_10_c, Px10, Op::Put, 4, 2);
def_mc!(put_h264_qpel4_mc30_10_c, Px10, Op::Put, 4, 3);
def_mc!(put_h264_qpel4_mc01_10_c, Px10, Op::Put, 4, 4);
def_mc!(put_h264_qpel4_mc11_10_c, Px10, Op::Put, 4, 5);
def_mc!(put_h264_qpel4_mc21_10_c, Px10, Op::Put, 4, 6);
def_mc!(put_h264_qpel4_mc31_10_c, Px10, Op::Put, 4, 7);
def_mc!(put_h264_qpel4_mc02_10_c, Px10, Op::Put, 4, 8);
def_mc!(put_h264_qpel4_mc12_10_c, Px10, Op::Put, 4, 9);
def_mc!(put_h264_qpel4_mc22_10_c, Px10, Op::Put, 4, 10);
def_mc!(put_h264_qpel4_mc32_10_c, Px10, Op::Put, 4, 11);
def_mc!(put_h264_qpel4_mc03_10_c, Px10, Op::Put, 4, 12);
def_mc!(put_h264_qpel4_mc13_10_c, Px10, Op::Put, 4, 13);
def_mc!(put_h264_qpel4_mc23_10_c, Px10, Op::Put, 4, 14);
def_mc!(put_h264_qpel4_mc33_10_c, Px10, Op::Put, 4, 15);
def_mc!(put_h264_qpel4_mc10_12_c, Px12, Op::Put, 4, 1);
def_mc!(put_h264_qpel4_mc20_12_c, Px12, Op::Put, 4, 2);
def_mc!(put_h264_qpel4_mc30_12_c, Px12, Op::Put, 4, 3);
def_mc!(put_h264_qpel4_mc01_12_c, Px12, Op::Put, 4, 4);
def_mc!(put_h264_qpel4_mc11_12_c, Px12, Op::Put, 4, 5);
def_mc!(put_h264_qpel4_mc21_12_c, Px12, Op::Put, 4, 6);
def_mc!(put_h264_qpel4_mc31_12_c, Px12, Op::Put, 4, 7);
def_mc!(put_h264_qpel4_mc02_12_c, Px12, Op::Put, 4, 8);
def_mc!(put_h264_qpel4_mc12_12_c, Px12, Op::Put, 4, 9);
def_mc!(put_h264_qpel4_mc22_12_c, Px12, Op::Put, 4, 10);
def_mc!(put_h264_qpel4_mc32_12_c, Px12, Op::Put, 4, 11);
def_mc!(put_h264_qpel4_mc03_12_c, Px12, Op::Put, 4, 12);
def_mc!(put_h264_qpel4_mc13_12_c, Px12, Op::Put, 4, 13);
def_mc!(put_h264_qpel4_mc23_12_c, Px12, Op::Put, 4, 14);
def_mc!(put_h264_qpel4_mc33_12_c, Px12, Op::Put, 4, 15);
def_mc!(put_h264_qpel4_mc10_14_c, Px14, Op::Put, 4, 1);
def_mc!(put_h264_qpel4_mc20_14_c, Px14, Op::Put, 4, 2);
def_mc!(put_h264_qpel4_mc30_14_c, Px14, Op::Put, 4, 3);
def_mc!(put_h264_qpel4_mc01_14_c, Px14, Op::Put, 4, 4);
def_mc!(put_h264_qpel4_mc11_14_c, Px14, Op::Put, 4, 5);
def_mc!(put_h264_qpel4_mc21_14_c, Px14, Op::Put, 4, 6);
def_mc!(put_h264_qpel4_mc31_14_c, Px14, Op::Put, 4, 7);
def_mc!(put_h264_qpel4_mc02_14_c, Px14, Op::Put, 4, 8);
def_mc!(put_h264_qpel4_mc12_14_c, Px14, Op::Put, 4, 9);
def_mc!(put_h264_qpel4_mc22_14_c, Px14, Op::Put, 4, 10);
def_mc!(put_h264_qpel4_mc32_14_c, Px14, Op::Put, 4, 11);
def_mc!(put_h264_qpel4_mc03_14_c, Px14, Op::Put, 4, 12);
def_mc!(put_h264_qpel4_mc13_14_c, Px14, Op::Put, 4, 13);
def_mc!(put_h264_qpel4_mc23_14_c, Px14, Op::Put, 4, 14);
def_mc!(put_h264_qpel4_mc33_14_c, Px14, Op::Put, 4, 15);
def_mc!(avg_h264_qpel16_mc10_8_c, Px8, Op::Avg, 16, 1);
def_mc!(avg_h264_qpel16_mc20_8_c, Px8, Op::Avg, 16, 2);
def_mc!(avg_h264_qpel16_mc30_8_c, Px8, Op::Avg, 16, 3);
def_mc!(avg_h264_qpel16_mc01_8_c, Px8, Op::Avg, 16, 4);
def_mc!(avg_h264_qpel16_mc11_8_c, Px8, Op::Avg, 16, 5);
def_mc!(avg_h264_qpel16_mc21_8_c, Px8, Op::Avg, 16, 6);
def_mc!(avg_h264_qpel16_mc31_8_c, Px8, Op::Avg, 16, 7);
def_mc!(avg_h264_qpel16_mc02_8_c, Px8, Op::Avg, 16, 8);
def_mc!(avg_h264_qpel16_mc12_8_c, Px8, Op::Avg, 16, 9);
def_mc!(avg_h264_qpel16_mc22_8_c, Px8, Op::Avg, 16, 10);
def_mc!(avg_h264_qpel16_mc32_8_c, Px8, Op::Avg, 16, 11);
def_mc!(avg_h264_qpel16_mc03_8_c, Px8, Op::Avg, 16, 12);
def_mc!(avg_h264_qpel16_mc13_8_c, Px8, Op::Avg, 16, 13);
def_mc!(avg_h264_qpel16_mc23_8_c, Px8, Op::Avg, 16, 14);
def_mc!(avg_h264_qpel16_mc33_8_c, Px8, Op::Avg, 16, 15);
def_mc!(avg_h264_qpel16_mc10_9_c, Px9, Op::Avg, 16, 1);
def_mc!(avg_h264_qpel16_mc20_9_c, Px9, Op::Avg, 16, 2);
def_mc!(avg_h264_qpel16_mc30_9_c, Px9, Op::Avg, 16, 3);
def_mc!(avg_h264_qpel16_mc01_9_c, Px9, Op::Avg, 16, 4);
def_mc!(avg_h264_qpel16_mc11_9_c, Px9, Op::Avg, 16, 5);
def_mc!(avg_h264_qpel16_mc21_9_c, Px9, Op::Avg, 16, 6);
def_mc!(avg_h264_qpel16_mc31_9_c, Px9, Op::Avg, 16, 7);
def_mc!(avg_h264_qpel16_mc02_9_c, Px9, Op::Avg, 16, 8);
def_mc!(avg_h264_qpel16_mc12_9_c, Px9, Op::Avg, 16, 9);
def_mc!(avg_h264_qpel16_mc22_9_c, Px9, Op::Avg, 16, 10);
def_mc!(avg_h264_qpel16_mc32_9_c, Px9, Op::Avg, 16, 11);
def_mc!(avg_h264_qpel16_mc03_9_c, Px9, Op::Avg, 16, 12);
def_mc!(avg_h264_qpel16_mc13_9_c, Px9, Op::Avg, 16, 13);
def_mc!(avg_h264_qpel16_mc23_9_c, Px9, Op::Avg, 16, 14);
def_mc!(avg_h264_qpel16_mc33_9_c, Px9, Op::Avg, 16, 15);
def_mc!(avg_h264_qpel16_mc10_10_c, Px10, Op::Avg, 16, 1);
def_mc!(avg_h264_qpel16_mc20_10_c, Px10, Op::Avg, 16, 2);
def_mc!(avg_h264_qpel16_mc30_10_c, Px10, Op::Avg, 16, 3);
def_mc!(avg_h264_qpel16_mc01_10_c, Px10, Op::Avg, 16, 4);
def_mc!(avg_h264_qpel16_mc11_10_c, Px10, Op::Avg, 16, 5);
def_mc!(avg_h264_qpel16_mc21_10_c, Px10, Op::Avg, 16, 6);
def_mc!(avg_h264_qpel16_mc31_10_c, Px10, Op::Avg, 16, 7);
def_mc!(avg_h264_qpel16_mc02_10_c, Px10, Op::Avg, 16, 8);
def_mc!(avg_h264_qpel16_mc12_10_c, Px10, Op::Avg, 16, 9);
def_mc!(avg_h264_qpel16_mc22_10_c, Px10, Op::Avg, 16, 10);
def_mc!(avg_h264_qpel16_mc32_10_c, Px10, Op::Avg, 16, 11);
def_mc!(avg_h264_qpel16_mc03_10_c, Px10, Op::Avg, 16, 12);
def_mc!(avg_h264_qpel16_mc13_10_c, Px10, Op::Avg, 16, 13);
def_mc!(avg_h264_qpel16_mc23_10_c, Px10, Op::Avg, 16, 14);
def_mc!(avg_h264_qpel16_mc33_10_c, Px10, Op::Avg, 16, 15);
def_mc!(avg_h264_qpel16_mc10_12_c, Px12, Op::Avg, 16, 1);
def_mc!(avg_h264_qpel16_mc20_12_c, Px12, Op::Avg, 16, 2);
def_mc!(avg_h264_qpel16_mc30_12_c, Px12, Op::Avg, 16, 3);
def_mc!(avg_h264_qpel16_mc01_12_c, Px12, Op::Avg, 16, 4);
def_mc!(avg_h264_qpel16_mc11_12_c, Px12, Op::Avg, 16, 5);
def_mc!(avg_h264_qpel16_mc21_12_c, Px12, Op::Avg, 16, 6);
def_mc!(avg_h264_qpel16_mc31_12_c, Px12, Op::Avg, 16, 7);
def_mc!(avg_h264_qpel16_mc02_12_c, Px12, Op::Avg, 16, 8);
def_mc!(avg_h264_qpel16_mc12_12_c, Px12, Op::Avg, 16, 9);
def_mc!(avg_h264_qpel16_mc22_12_c, Px12, Op::Avg, 16, 10);
def_mc!(avg_h264_qpel16_mc32_12_c, Px12, Op::Avg, 16, 11);
def_mc!(avg_h264_qpel16_mc03_12_c, Px12, Op::Avg, 16, 12);
def_mc!(avg_h264_qpel16_mc13_12_c, Px12, Op::Avg, 16, 13);
def_mc!(avg_h264_qpel16_mc23_12_c, Px12, Op::Avg, 16, 14);
def_mc!(avg_h264_qpel16_mc33_12_c, Px12, Op::Avg, 16, 15);
def_mc!(avg_h264_qpel16_mc10_14_c, Px14, Op::Avg, 16, 1);
def_mc!(avg_h264_qpel16_mc20_14_c, Px14, Op::Avg, 16, 2);
def_mc!(avg_h264_qpel16_mc30_14_c, Px14, Op::Avg, 16, 3);
def_mc!(avg_h264_qpel16_mc01_14_c, Px14, Op::Avg, 16, 4);
def_mc!(avg_h264_qpel16_mc11_14_c, Px14, Op::Avg, 16, 5);
def_mc!(avg_h264_qpel16_mc21_14_c, Px14, Op::Avg, 16, 6);
def_mc!(avg_h264_qpel16_mc31_14_c, Px14, Op::Avg, 16, 7);
def_mc!(avg_h264_qpel16_mc02_14_c, Px14, Op::Avg, 16, 8);
def_mc!(avg_h264_qpel16_mc12_14_c, Px14, Op::Avg, 16, 9);
def_mc!(avg_h264_qpel16_mc22_14_c, Px14, Op::Avg, 16, 10);
def_mc!(avg_h264_qpel16_mc32_14_c, Px14, Op::Avg, 16, 11);
def_mc!(avg_h264_qpel16_mc03_14_c, Px14, Op::Avg, 16, 12);
def_mc!(avg_h264_qpel16_mc13_14_c, Px14, Op::Avg, 16, 13);
def_mc!(avg_h264_qpel16_mc23_14_c, Px14, Op::Avg, 16, 14);
def_mc!(avg_h264_qpel16_mc33_14_c, Px14, Op::Avg, 16, 15);
def_mc!(avg_h264_qpel8_mc10_8_c, Px8, Op::Avg, 8, 1);
def_mc!(avg_h264_qpel8_mc20_8_c, Px8, Op::Avg, 8, 2);
def_mc!(avg_h264_qpel8_mc30_8_c, Px8, Op::Avg, 8, 3);
def_mc!(avg_h264_qpel8_mc01_8_c, Px8, Op::Avg, 8, 4);
def_mc!(avg_h264_qpel8_mc11_8_c, Px8, Op::Avg, 8, 5);
def_mc!(avg_h264_qpel8_mc21_8_c, Px8, Op::Avg, 8, 6);
def_mc!(avg_h264_qpel8_mc31_8_c, Px8, Op::Avg, 8, 7);
def_mc!(avg_h264_qpel8_mc02_8_c, Px8, Op::Avg, 8, 8);
def_mc!(avg_h264_qpel8_mc12_8_c, Px8, Op::Avg, 8, 9);
def_mc!(avg_h264_qpel8_mc22_8_c, Px8, Op::Avg, 8, 10);
def_mc!(avg_h264_qpel8_mc32_8_c, Px8, Op::Avg, 8, 11);
def_mc!(avg_h264_qpel8_mc03_8_c, Px8, Op::Avg, 8, 12);
def_mc!(avg_h264_qpel8_mc13_8_c, Px8, Op::Avg, 8, 13);
def_mc!(avg_h264_qpel8_mc23_8_c, Px8, Op::Avg, 8, 14);
def_mc!(avg_h264_qpel8_mc33_8_c, Px8, Op::Avg, 8, 15);
def_mc!(avg_h264_qpel8_mc10_9_c, Px9, Op::Avg, 8, 1);
def_mc!(avg_h264_qpel8_mc20_9_c, Px9, Op::Avg, 8, 2);
def_mc!(avg_h264_qpel8_mc30_9_c, Px9, Op::Avg, 8, 3);
def_mc!(avg_h264_qpel8_mc01_9_c, Px9, Op::Avg, 8, 4);
def_mc!(avg_h264_qpel8_mc11_9_c, Px9, Op::Avg, 8, 5);
def_mc!(avg_h264_qpel8_mc21_9_c, Px9, Op::Avg, 8, 6);
def_mc!(avg_h264_qpel8_mc31_9_c, Px9, Op::Avg, 8, 7);
def_mc!(avg_h264_qpel8_mc02_9_c, Px9, Op::Avg, 8, 8);
def_mc!(avg_h264_qpel8_mc12_9_c, Px9, Op::Avg, 8, 9);
def_mc!(avg_h264_qpel8_mc22_9_c, Px9, Op::Avg, 8, 10);
def_mc!(avg_h264_qpel8_mc32_9_c, Px9, Op::Avg, 8, 11);
def_mc!(avg_h264_qpel8_mc03_9_c, Px9, Op::Avg, 8, 12);
def_mc!(avg_h264_qpel8_mc13_9_c, Px9, Op::Avg, 8, 13);
def_mc!(avg_h264_qpel8_mc23_9_c, Px9, Op::Avg, 8, 14);
def_mc!(avg_h264_qpel8_mc33_9_c, Px9, Op::Avg, 8, 15);
def_mc!(avg_h264_qpel8_mc10_10_c, Px10, Op::Avg, 8, 1);
def_mc!(avg_h264_qpel8_mc20_10_c, Px10, Op::Avg, 8, 2);
def_mc!(avg_h264_qpel8_mc30_10_c, Px10, Op::Avg, 8, 3);
def_mc!(avg_h264_qpel8_mc01_10_c, Px10, Op::Avg, 8, 4);
def_mc!(avg_h264_qpel8_mc11_10_c, Px10, Op::Avg, 8, 5);
def_mc!(avg_h264_qpel8_mc21_10_c, Px10, Op::Avg, 8, 6);
def_mc!(avg_h264_qpel8_mc31_10_c, Px10, Op::Avg, 8, 7);
def_mc!(avg_h264_qpel8_mc02_10_c, Px10, Op::Avg, 8, 8);
def_mc!(avg_h264_qpel8_mc12_10_c, Px10, Op::Avg, 8, 9);
def_mc!(avg_h264_qpel8_mc22_10_c, Px10, Op::Avg, 8, 10);
def_mc!(avg_h264_qpel8_mc32_10_c, Px10, Op::Avg, 8, 11);
def_mc!(avg_h264_qpel8_mc03_10_c, Px10, Op::Avg, 8, 12);
def_mc!(avg_h264_qpel8_mc13_10_c, Px10, Op::Avg, 8, 13);
def_mc!(avg_h264_qpel8_mc23_10_c, Px10, Op::Avg, 8, 14);
def_mc!(avg_h264_qpel8_mc33_10_c, Px10, Op::Avg, 8, 15);
def_mc!(avg_h264_qpel8_mc10_12_c, Px12, Op::Avg, 8, 1);
def_mc!(avg_h264_qpel8_mc20_12_c, Px12, Op::Avg, 8, 2);
def_mc!(avg_h264_qpel8_mc30_12_c, Px12, Op::Avg, 8, 3);
def_mc!(avg_h264_qpel8_mc01_12_c, Px12, Op::Avg, 8, 4);
def_mc!(avg_h264_qpel8_mc11_12_c, Px12, Op::Avg, 8, 5);
def_mc!(avg_h264_qpel8_mc21_12_c, Px12, Op::Avg, 8, 6);
def_mc!(avg_h264_qpel8_mc31_12_c, Px12, Op::Avg, 8, 7);
def_mc!(avg_h264_qpel8_mc02_12_c, Px12, Op::Avg, 8, 8);
def_mc!(avg_h264_qpel8_mc12_12_c, Px12, Op::Avg, 8, 9);
def_mc!(avg_h264_qpel8_mc22_12_c, Px12, Op::Avg, 8, 10);
def_mc!(avg_h264_qpel8_mc32_12_c, Px12, Op::Avg, 8, 11);
def_mc!(avg_h264_qpel8_mc03_12_c, Px12, Op::Avg, 8, 12);
def_mc!(avg_h264_qpel8_mc13_12_c, Px12, Op::Avg, 8, 13);
def_mc!(avg_h264_qpel8_mc23_12_c, Px12, Op::Avg, 8, 14);
def_mc!(avg_h264_qpel8_mc33_12_c, Px12, Op::Avg, 8, 15);
def_mc!(avg_h264_qpel8_mc10_14_c, Px14, Op::Avg, 8, 1);
def_mc!(avg_h264_qpel8_mc20_14_c, Px14, Op::Avg, 8, 2);
def_mc!(avg_h264_qpel8_mc30_14_c, Px14, Op::Avg, 8, 3);
def_mc!(avg_h264_qpel8_mc01_14_c, Px14, Op::Avg, 8, 4);
def_mc!(avg_h264_qpel8_mc11_14_c, Px14, Op::Avg, 8, 5);
def_mc!(avg_h264_qpel8_mc21_14_c, Px14, Op::Avg, 8, 6);
def_mc!(avg_h264_qpel8_mc31_14_c, Px14, Op::Avg, 8, 7);
def_mc!(avg_h264_qpel8_mc02_14_c, Px14, Op::Avg, 8, 8);
def_mc!(avg_h264_qpel8_mc12_14_c, Px14, Op::Avg, 8, 9);
def_mc!(avg_h264_qpel8_mc22_14_c, Px14, Op::Avg, 8, 10);
def_mc!(avg_h264_qpel8_mc32_14_c, Px14, Op::Avg, 8, 11);
def_mc!(avg_h264_qpel8_mc03_14_c, Px14, Op::Avg, 8, 12);
def_mc!(avg_h264_qpel8_mc13_14_c, Px14, Op::Avg, 8, 13);
def_mc!(avg_h264_qpel8_mc23_14_c, Px14, Op::Avg, 8, 14);
def_mc!(avg_h264_qpel8_mc33_14_c, Px14, Op::Avg, 8, 15);
def_mc!(avg_h264_qpel4_mc10_8_c, Px8, Op::Avg, 4, 1);
def_mc!(avg_h264_qpel4_mc20_8_c, Px8, Op::Avg, 4, 2);
def_mc!(avg_h264_qpel4_mc30_8_c, Px8, Op::Avg, 4, 3);
def_mc!(avg_h264_qpel4_mc01_8_c, Px8, Op::Avg, 4, 4);
def_mc!(avg_h264_qpel4_mc11_8_c, Px8, Op::Avg, 4, 5);
def_mc!(avg_h264_qpel4_mc21_8_c, Px8, Op::Avg, 4, 6);
def_mc!(avg_h264_qpel4_mc31_8_c, Px8, Op::Avg, 4, 7);
def_mc!(avg_h264_qpel4_mc02_8_c, Px8, Op::Avg, 4, 8);
def_mc!(avg_h264_qpel4_mc12_8_c, Px8, Op::Avg, 4, 9);
def_mc!(avg_h264_qpel4_mc22_8_c, Px8, Op::Avg, 4, 10);
def_mc!(avg_h264_qpel4_mc32_8_c, Px8, Op::Avg, 4, 11);
def_mc!(avg_h264_qpel4_mc03_8_c, Px8, Op::Avg, 4, 12);
def_mc!(avg_h264_qpel4_mc13_8_c, Px8, Op::Avg, 4, 13);
def_mc!(avg_h264_qpel4_mc23_8_c, Px8, Op::Avg, 4, 14);
def_mc!(avg_h264_qpel4_mc33_8_c, Px8, Op::Avg, 4, 15);
def_mc!(avg_h264_qpel4_mc10_9_c, Px9, Op::Avg, 4, 1);
def_mc!(avg_h264_qpel4_mc20_9_c, Px9, Op::Avg, 4, 2);
def_mc!(avg_h264_qpel4_mc30_9_c, Px9, Op::Avg, 4, 3);
def_mc!(avg_h264_qpel4_mc01_9_c, Px9, Op::Avg, 4, 4);
def_mc!(avg_h264_qpel4_mc11_9_c, Px9, Op::Avg, 4, 5);
def_mc!(avg_h264_qpel4_mc21_9_c, Px9, Op::Avg, 4, 6);
def_mc!(avg_h264_qpel4_mc31_9_c, Px9, Op::Avg, 4, 7);
def_mc!(avg_h264_qpel4_mc02_9_c, Px9, Op::Avg, 4, 8);
def_mc!(avg_h264_qpel4_mc12_9_c, Px9, Op::Avg, 4, 9);
def_mc!(avg_h264_qpel4_mc22_9_c, Px9, Op::Avg, 4, 10);
def_mc!(avg_h264_qpel4_mc32_9_c, Px9, Op::Avg, 4, 11);
def_mc!(avg_h264_qpel4_mc03_9_c, Px9, Op::Avg, 4, 12);
def_mc!(avg_h264_qpel4_mc13_9_c, Px9, Op::Avg, 4, 13);
def_mc!(avg_h264_qpel4_mc23_9_c, Px9, Op::Avg, 4, 14);
def_mc!(avg_h264_qpel4_mc33_9_c, Px9, Op::Avg, 4, 15);
def_mc!(avg_h264_qpel4_mc10_10_c, Px10, Op::Avg, 4, 1);
def_mc!(avg_h264_qpel4_mc20_10_c, Px10, Op::Avg, 4, 2);
def_mc!(avg_h264_qpel4_mc30_10_c, Px10, Op::Avg, 4, 3);
def_mc!(avg_h264_qpel4_mc01_10_c, Px10, Op::Avg, 4, 4);
def_mc!(avg_h264_qpel4_mc11_10_c, Px10, Op::Avg, 4, 5);
def_mc!(avg_h264_qpel4_mc21_10_c, Px10, Op::Avg, 4, 6);
def_mc!(avg_h264_qpel4_mc31_10_c, Px10, Op::Avg, 4, 7);
def_mc!(avg_h264_qpel4_mc02_10_c, Px10, Op::Avg, 4, 8);
def_mc!(avg_h264_qpel4_mc12_10_c, Px10, Op::Avg, 4, 9);
def_mc!(avg_h264_qpel4_mc22_10_c, Px10, Op::Avg, 4, 10);
def_mc!(avg_h264_qpel4_mc32_10_c, Px10, Op::Avg, 4, 11);
def_mc!(avg_h264_qpel4_mc03_10_c, Px10, Op::Avg, 4, 12);
def_mc!(avg_h264_qpel4_mc13_10_c, Px10, Op::Avg, 4, 13);
def_mc!(avg_h264_qpel4_mc23_10_c, Px10, Op::Avg, 4, 14);
def_mc!(avg_h264_qpel4_mc33_10_c, Px10, Op::Avg, 4, 15);
def_mc!(avg_h264_qpel4_mc10_12_c, Px12, Op::Avg, 4, 1);
def_mc!(avg_h264_qpel4_mc20_12_c, Px12, Op::Avg, 4, 2);
def_mc!(avg_h264_qpel4_mc30_12_c, Px12, Op::Avg, 4, 3);
def_mc!(avg_h264_qpel4_mc01_12_c, Px12, Op::Avg, 4, 4);
def_mc!(avg_h264_qpel4_mc11_12_c, Px12, Op::Avg, 4, 5);
def_mc!(avg_h264_qpel4_mc21_12_c, Px12, Op::Avg, 4, 6);
def_mc!(avg_h264_qpel4_mc31_12_c, Px12, Op::Avg, 4, 7);
def_mc!(avg_h264_qpel4_mc02_12_c, Px12, Op::Avg, 4, 8);
def_mc!(avg_h264_qpel4_mc12_12_c, Px12, Op::Avg, 4, 9);
def_mc!(avg_h264_qpel4_mc22_12_c, Px12, Op::Avg, 4, 10);
def_mc!(avg_h264_qpel4_mc32_12_c, Px12, Op::Avg, 4, 11);
def_mc!(avg_h264_qpel4_mc03_12_c, Px12, Op::Avg, 4, 12);
def_mc!(avg_h264_qpel4_mc13_12_c, Px12, Op::Avg, 4, 13);
def_mc!(avg_h264_qpel4_mc23_12_c, Px12, Op::Avg, 4, 14);
def_mc!(avg_h264_qpel4_mc33_12_c, Px12, Op::Avg, 4, 15);
def_mc!(avg_h264_qpel4_mc10_14_c, Px14, Op::Avg, 4, 1);
def_mc!(avg_h264_qpel4_mc20_14_c, Px14, Op::Avg, 4, 2);
def_mc!(avg_h264_qpel4_mc30_14_c, Px14, Op::Avg, 4, 3);
def_mc!(avg_h264_qpel4_mc01_14_c, Px14, Op::Avg, 4, 4);
def_mc!(avg_h264_qpel4_mc11_14_c, Px14, Op::Avg, 4, 5);
def_mc!(avg_h264_qpel4_mc21_14_c, Px14, Op::Avg, 4, 6);
def_mc!(avg_h264_qpel4_mc31_14_c, Px14, Op::Avg, 4, 7);
def_mc!(avg_h264_qpel4_mc02_14_c, Px14, Op::Avg, 4, 8);
def_mc!(avg_h264_qpel4_mc12_14_c, Px14, Op::Avg, 4, 9);
def_mc!(avg_h264_qpel4_mc22_14_c, Px14, Op::Avg, 4, 10);
def_mc!(avg_h264_qpel4_mc32_14_c, Px14, Op::Avg, 4, 11);
def_mc!(avg_h264_qpel4_mc03_14_c, Px14, Op::Avg, 4, 12);
def_mc!(avg_h264_qpel4_mc13_14_c, Px14, Op::Avg, 4, 13);
def_mc!(avg_h264_qpel4_mc23_14_c, Px14, Op::Avg, 4, 14);
def_mc!(avg_h264_qpel4_mc33_14_c, Px14, Op::Avg, 4, 15);


/// `mc10..mc33` rows (`dspfunc2`) per `(OPNAME, SIZE, BIT_DEPTH)`.
/// Slot 0 (`mc00`) is installed separately by `ff_h264qpel_init`.
const PUT16_MC_8: [QpelMcFunc; 15] = [put_h264_qpel16_mc10_8_c, put_h264_qpel16_mc20_8_c, put_h264_qpel16_mc30_8_c, put_h264_qpel16_mc01_8_c, put_h264_qpel16_mc11_8_c, put_h264_qpel16_mc21_8_c, put_h264_qpel16_mc31_8_c, put_h264_qpel16_mc02_8_c, put_h264_qpel16_mc12_8_c, put_h264_qpel16_mc22_8_c, put_h264_qpel16_mc32_8_c, put_h264_qpel16_mc03_8_c, put_h264_qpel16_mc13_8_c, put_h264_qpel16_mc23_8_c, put_h264_qpel16_mc33_8_c];
const PUT16_MC_9: [QpelMcFunc; 15] = [put_h264_qpel16_mc10_9_c, put_h264_qpel16_mc20_9_c, put_h264_qpel16_mc30_9_c, put_h264_qpel16_mc01_9_c, put_h264_qpel16_mc11_9_c, put_h264_qpel16_mc21_9_c, put_h264_qpel16_mc31_9_c, put_h264_qpel16_mc02_9_c, put_h264_qpel16_mc12_9_c, put_h264_qpel16_mc22_9_c, put_h264_qpel16_mc32_9_c, put_h264_qpel16_mc03_9_c, put_h264_qpel16_mc13_9_c, put_h264_qpel16_mc23_9_c, put_h264_qpel16_mc33_9_c];
const PUT16_MC_10: [QpelMcFunc; 15] = [put_h264_qpel16_mc10_10_c, put_h264_qpel16_mc20_10_c, put_h264_qpel16_mc30_10_c, put_h264_qpel16_mc01_10_c, put_h264_qpel16_mc11_10_c, put_h264_qpel16_mc21_10_c, put_h264_qpel16_mc31_10_c, put_h264_qpel16_mc02_10_c, put_h264_qpel16_mc12_10_c, put_h264_qpel16_mc22_10_c, put_h264_qpel16_mc32_10_c, put_h264_qpel16_mc03_10_c, put_h264_qpel16_mc13_10_c, put_h264_qpel16_mc23_10_c, put_h264_qpel16_mc33_10_c];
const PUT16_MC_12: [QpelMcFunc; 15] = [put_h264_qpel16_mc10_12_c, put_h264_qpel16_mc20_12_c, put_h264_qpel16_mc30_12_c, put_h264_qpel16_mc01_12_c, put_h264_qpel16_mc11_12_c, put_h264_qpel16_mc21_12_c, put_h264_qpel16_mc31_12_c, put_h264_qpel16_mc02_12_c, put_h264_qpel16_mc12_12_c, put_h264_qpel16_mc22_12_c, put_h264_qpel16_mc32_12_c, put_h264_qpel16_mc03_12_c, put_h264_qpel16_mc13_12_c, put_h264_qpel16_mc23_12_c, put_h264_qpel16_mc33_12_c];
const PUT16_MC_14: [QpelMcFunc; 15] = [put_h264_qpel16_mc10_14_c, put_h264_qpel16_mc20_14_c, put_h264_qpel16_mc30_14_c, put_h264_qpel16_mc01_14_c, put_h264_qpel16_mc11_14_c, put_h264_qpel16_mc21_14_c, put_h264_qpel16_mc31_14_c, put_h264_qpel16_mc02_14_c, put_h264_qpel16_mc12_14_c, put_h264_qpel16_mc22_14_c, put_h264_qpel16_mc32_14_c, put_h264_qpel16_mc03_14_c, put_h264_qpel16_mc13_14_c, put_h264_qpel16_mc23_14_c, put_h264_qpel16_mc33_14_c];
const PUT8_MC_8: [QpelMcFunc; 15] = [put_h264_qpel8_mc10_8_c, put_h264_qpel8_mc20_8_c, put_h264_qpel8_mc30_8_c, put_h264_qpel8_mc01_8_c, put_h264_qpel8_mc11_8_c, put_h264_qpel8_mc21_8_c, put_h264_qpel8_mc31_8_c, put_h264_qpel8_mc02_8_c, put_h264_qpel8_mc12_8_c, put_h264_qpel8_mc22_8_c, put_h264_qpel8_mc32_8_c, put_h264_qpel8_mc03_8_c, put_h264_qpel8_mc13_8_c, put_h264_qpel8_mc23_8_c, put_h264_qpel8_mc33_8_c];
const PUT8_MC_9: [QpelMcFunc; 15] = [put_h264_qpel8_mc10_9_c, put_h264_qpel8_mc20_9_c, put_h264_qpel8_mc30_9_c, put_h264_qpel8_mc01_9_c, put_h264_qpel8_mc11_9_c, put_h264_qpel8_mc21_9_c, put_h264_qpel8_mc31_9_c, put_h264_qpel8_mc02_9_c, put_h264_qpel8_mc12_9_c, put_h264_qpel8_mc22_9_c, put_h264_qpel8_mc32_9_c, put_h264_qpel8_mc03_9_c, put_h264_qpel8_mc13_9_c, put_h264_qpel8_mc23_9_c, put_h264_qpel8_mc33_9_c];
const PUT8_MC_10: [QpelMcFunc; 15] = [put_h264_qpel8_mc10_10_c, put_h264_qpel8_mc20_10_c, put_h264_qpel8_mc30_10_c, put_h264_qpel8_mc01_10_c, put_h264_qpel8_mc11_10_c, put_h264_qpel8_mc21_10_c, put_h264_qpel8_mc31_10_c, put_h264_qpel8_mc02_10_c, put_h264_qpel8_mc12_10_c, put_h264_qpel8_mc22_10_c, put_h264_qpel8_mc32_10_c, put_h264_qpel8_mc03_10_c, put_h264_qpel8_mc13_10_c, put_h264_qpel8_mc23_10_c, put_h264_qpel8_mc33_10_c];
const PUT8_MC_12: [QpelMcFunc; 15] = [put_h264_qpel8_mc10_12_c, put_h264_qpel8_mc20_12_c, put_h264_qpel8_mc30_12_c, put_h264_qpel8_mc01_12_c, put_h264_qpel8_mc11_12_c, put_h264_qpel8_mc21_12_c, put_h264_qpel8_mc31_12_c, put_h264_qpel8_mc02_12_c, put_h264_qpel8_mc12_12_c, put_h264_qpel8_mc22_12_c, put_h264_qpel8_mc32_12_c, put_h264_qpel8_mc03_12_c, put_h264_qpel8_mc13_12_c, put_h264_qpel8_mc23_12_c, put_h264_qpel8_mc33_12_c];
const PUT8_MC_14: [QpelMcFunc; 15] = [put_h264_qpel8_mc10_14_c, put_h264_qpel8_mc20_14_c, put_h264_qpel8_mc30_14_c, put_h264_qpel8_mc01_14_c, put_h264_qpel8_mc11_14_c, put_h264_qpel8_mc21_14_c, put_h264_qpel8_mc31_14_c, put_h264_qpel8_mc02_14_c, put_h264_qpel8_mc12_14_c, put_h264_qpel8_mc22_14_c, put_h264_qpel8_mc32_14_c, put_h264_qpel8_mc03_14_c, put_h264_qpel8_mc13_14_c, put_h264_qpel8_mc23_14_c, put_h264_qpel8_mc33_14_c];
const PUT4_MC_8: [QpelMcFunc; 15] = [put_h264_qpel4_mc10_8_c, put_h264_qpel4_mc20_8_c, put_h264_qpel4_mc30_8_c, put_h264_qpel4_mc01_8_c, put_h264_qpel4_mc11_8_c, put_h264_qpel4_mc21_8_c, put_h264_qpel4_mc31_8_c, put_h264_qpel4_mc02_8_c, put_h264_qpel4_mc12_8_c, put_h264_qpel4_mc22_8_c, put_h264_qpel4_mc32_8_c, put_h264_qpel4_mc03_8_c, put_h264_qpel4_mc13_8_c, put_h264_qpel4_mc23_8_c, put_h264_qpel4_mc33_8_c];
const PUT4_MC_9: [QpelMcFunc; 15] = [put_h264_qpel4_mc10_9_c, put_h264_qpel4_mc20_9_c, put_h264_qpel4_mc30_9_c, put_h264_qpel4_mc01_9_c, put_h264_qpel4_mc11_9_c, put_h264_qpel4_mc21_9_c, put_h264_qpel4_mc31_9_c, put_h264_qpel4_mc02_9_c, put_h264_qpel4_mc12_9_c, put_h264_qpel4_mc22_9_c, put_h264_qpel4_mc32_9_c, put_h264_qpel4_mc03_9_c, put_h264_qpel4_mc13_9_c, put_h264_qpel4_mc23_9_c, put_h264_qpel4_mc33_9_c];
const PUT4_MC_10: [QpelMcFunc; 15] = [put_h264_qpel4_mc10_10_c, put_h264_qpel4_mc20_10_c, put_h264_qpel4_mc30_10_c, put_h264_qpel4_mc01_10_c, put_h264_qpel4_mc11_10_c, put_h264_qpel4_mc21_10_c, put_h264_qpel4_mc31_10_c, put_h264_qpel4_mc02_10_c, put_h264_qpel4_mc12_10_c, put_h264_qpel4_mc22_10_c, put_h264_qpel4_mc32_10_c, put_h264_qpel4_mc03_10_c, put_h264_qpel4_mc13_10_c, put_h264_qpel4_mc23_10_c, put_h264_qpel4_mc33_10_c];
const PUT4_MC_12: [QpelMcFunc; 15] = [put_h264_qpel4_mc10_12_c, put_h264_qpel4_mc20_12_c, put_h264_qpel4_mc30_12_c, put_h264_qpel4_mc01_12_c, put_h264_qpel4_mc11_12_c, put_h264_qpel4_mc21_12_c, put_h264_qpel4_mc31_12_c, put_h264_qpel4_mc02_12_c, put_h264_qpel4_mc12_12_c, put_h264_qpel4_mc22_12_c, put_h264_qpel4_mc32_12_c, put_h264_qpel4_mc03_12_c, put_h264_qpel4_mc13_12_c, put_h264_qpel4_mc23_12_c, put_h264_qpel4_mc33_12_c];
const PUT4_MC_14: [QpelMcFunc; 15] = [put_h264_qpel4_mc10_14_c, put_h264_qpel4_mc20_14_c, put_h264_qpel4_mc30_14_c, put_h264_qpel4_mc01_14_c, put_h264_qpel4_mc11_14_c, put_h264_qpel4_mc21_14_c, put_h264_qpel4_mc31_14_c, put_h264_qpel4_mc02_14_c, put_h264_qpel4_mc12_14_c, put_h264_qpel4_mc22_14_c, put_h264_qpel4_mc32_14_c, put_h264_qpel4_mc03_14_c, put_h264_qpel4_mc13_14_c, put_h264_qpel4_mc23_14_c, put_h264_qpel4_mc33_14_c];
const AVG16_MC_8: [QpelMcFunc; 15] = [avg_h264_qpel16_mc10_8_c, avg_h264_qpel16_mc20_8_c, avg_h264_qpel16_mc30_8_c, avg_h264_qpel16_mc01_8_c, avg_h264_qpel16_mc11_8_c, avg_h264_qpel16_mc21_8_c, avg_h264_qpel16_mc31_8_c, avg_h264_qpel16_mc02_8_c, avg_h264_qpel16_mc12_8_c, avg_h264_qpel16_mc22_8_c, avg_h264_qpel16_mc32_8_c, avg_h264_qpel16_mc03_8_c, avg_h264_qpel16_mc13_8_c, avg_h264_qpel16_mc23_8_c, avg_h264_qpel16_mc33_8_c];
const AVG16_MC_9: [QpelMcFunc; 15] = [avg_h264_qpel16_mc10_9_c, avg_h264_qpel16_mc20_9_c, avg_h264_qpel16_mc30_9_c, avg_h264_qpel16_mc01_9_c, avg_h264_qpel16_mc11_9_c, avg_h264_qpel16_mc21_9_c, avg_h264_qpel16_mc31_9_c, avg_h264_qpel16_mc02_9_c, avg_h264_qpel16_mc12_9_c, avg_h264_qpel16_mc22_9_c, avg_h264_qpel16_mc32_9_c, avg_h264_qpel16_mc03_9_c, avg_h264_qpel16_mc13_9_c, avg_h264_qpel16_mc23_9_c, avg_h264_qpel16_mc33_9_c];
const AVG16_MC_10: [QpelMcFunc; 15] = [avg_h264_qpel16_mc10_10_c, avg_h264_qpel16_mc20_10_c, avg_h264_qpel16_mc30_10_c, avg_h264_qpel16_mc01_10_c, avg_h264_qpel16_mc11_10_c, avg_h264_qpel16_mc21_10_c, avg_h264_qpel16_mc31_10_c, avg_h264_qpel16_mc02_10_c, avg_h264_qpel16_mc12_10_c, avg_h264_qpel16_mc22_10_c, avg_h264_qpel16_mc32_10_c, avg_h264_qpel16_mc03_10_c, avg_h264_qpel16_mc13_10_c, avg_h264_qpel16_mc23_10_c, avg_h264_qpel16_mc33_10_c];
const AVG16_MC_12: [QpelMcFunc; 15] = [avg_h264_qpel16_mc10_12_c, avg_h264_qpel16_mc20_12_c, avg_h264_qpel16_mc30_12_c, avg_h264_qpel16_mc01_12_c, avg_h264_qpel16_mc11_12_c, avg_h264_qpel16_mc21_12_c, avg_h264_qpel16_mc31_12_c, avg_h264_qpel16_mc02_12_c, avg_h264_qpel16_mc12_12_c, avg_h264_qpel16_mc22_12_c, avg_h264_qpel16_mc32_12_c, avg_h264_qpel16_mc03_12_c, avg_h264_qpel16_mc13_12_c, avg_h264_qpel16_mc23_12_c, avg_h264_qpel16_mc33_12_c];
const AVG16_MC_14: [QpelMcFunc; 15] = [avg_h264_qpel16_mc10_14_c, avg_h264_qpel16_mc20_14_c, avg_h264_qpel16_mc30_14_c, avg_h264_qpel16_mc01_14_c, avg_h264_qpel16_mc11_14_c, avg_h264_qpel16_mc21_14_c, avg_h264_qpel16_mc31_14_c, avg_h264_qpel16_mc02_14_c, avg_h264_qpel16_mc12_14_c, avg_h264_qpel16_mc22_14_c, avg_h264_qpel16_mc32_14_c, avg_h264_qpel16_mc03_14_c, avg_h264_qpel16_mc13_14_c, avg_h264_qpel16_mc23_14_c, avg_h264_qpel16_mc33_14_c];
const AVG8_MC_8: [QpelMcFunc; 15] = [avg_h264_qpel8_mc10_8_c, avg_h264_qpel8_mc20_8_c, avg_h264_qpel8_mc30_8_c, avg_h264_qpel8_mc01_8_c, avg_h264_qpel8_mc11_8_c, avg_h264_qpel8_mc21_8_c, avg_h264_qpel8_mc31_8_c, avg_h264_qpel8_mc02_8_c, avg_h264_qpel8_mc12_8_c, avg_h264_qpel8_mc22_8_c, avg_h264_qpel8_mc32_8_c, avg_h264_qpel8_mc03_8_c, avg_h264_qpel8_mc13_8_c, avg_h264_qpel8_mc23_8_c, avg_h264_qpel8_mc33_8_c];
const AVG8_MC_9: [QpelMcFunc; 15] = [avg_h264_qpel8_mc10_9_c, avg_h264_qpel8_mc20_9_c, avg_h264_qpel8_mc30_9_c, avg_h264_qpel8_mc01_9_c, avg_h264_qpel8_mc11_9_c, avg_h264_qpel8_mc21_9_c, avg_h264_qpel8_mc31_9_c, avg_h264_qpel8_mc02_9_c, avg_h264_qpel8_mc12_9_c, avg_h264_qpel8_mc22_9_c, avg_h264_qpel8_mc32_9_c, avg_h264_qpel8_mc03_9_c, avg_h264_qpel8_mc13_9_c, avg_h264_qpel8_mc23_9_c, avg_h264_qpel8_mc33_9_c];
const AVG8_MC_10: [QpelMcFunc; 15] = [avg_h264_qpel8_mc10_10_c, avg_h264_qpel8_mc20_10_c, avg_h264_qpel8_mc30_10_c, avg_h264_qpel8_mc01_10_c, avg_h264_qpel8_mc11_10_c, avg_h264_qpel8_mc21_10_c, avg_h264_qpel8_mc31_10_c, avg_h264_qpel8_mc02_10_c, avg_h264_qpel8_mc12_10_c, avg_h264_qpel8_mc22_10_c, avg_h264_qpel8_mc32_10_c, avg_h264_qpel8_mc03_10_c, avg_h264_qpel8_mc13_10_c, avg_h264_qpel8_mc23_10_c, avg_h264_qpel8_mc33_10_c];
const AVG8_MC_12: [QpelMcFunc; 15] = [avg_h264_qpel8_mc10_12_c, avg_h264_qpel8_mc20_12_c, avg_h264_qpel8_mc30_12_c, avg_h264_qpel8_mc01_12_c, avg_h264_qpel8_mc11_12_c, avg_h264_qpel8_mc21_12_c, avg_h264_qpel8_mc31_12_c, avg_h264_qpel8_mc02_12_c, avg_h264_qpel8_mc12_12_c, avg_h264_qpel8_mc22_12_c, avg_h264_qpel8_mc32_12_c, avg_h264_qpel8_mc03_12_c, avg_h264_qpel8_mc13_12_c, avg_h264_qpel8_mc23_12_c, avg_h264_qpel8_mc33_12_c];
const AVG8_MC_14: [QpelMcFunc; 15] = [avg_h264_qpel8_mc10_14_c, avg_h264_qpel8_mc20_14_c, avg_h264_qpel8_mc30_14_c, avg_h264_qpel8_mc01_14_c, avg_h264_qpel8_mc11_14_c, avg_h264_qpel8_mc21_14_c, avg_h264_qpel8_mc31_14_c, avg_h264_qpel8_mc02_14_c, avg_h264_qpel8_mc12_14_c, avg_h264_qpel8_mc22_14_c, avg_h264_qpel8_mc32_14_c, avg_h264_qpel8_mc03_14_c, avg_h264_qpel8_mc13_14_c, avg_h264_qpel8_mc23_14_c, avg_h264_qpel8_mc33_14_c];
const AVG4_MC_8: [QpelMcFunc; 15] = [avg_h264_qpel4_mc10_8_c, avg_h264_qpel4_mc20_8_c, avg_h264_qpel4_mc30_8_c, avg_h264_qpel4_mc01_8_c, avg_h264_qpel4_mc11_8_c, avg_h264_qpel4_mc21_8_c, avg_h264_qpel4_mc31_8_c, avg_h264_qpel4_mc02_8_c, avg_h264_qpel4_mc12_8_c, avg_h264_qpel4_mc22_8_c, avg_h264_qpel4_mc32_8_c, avg_h264_qpel4_mc03_8_c, avg_h264_qpel4_mc13_8_c, avg_h264_qpel4_mc23_8_c, avg_h264_qpel4_mc33_8_c];
const AVG4_MC_9: [QpelMcFunc; 15] = [avg_h264_qpel4_mc10_9_c, avg_h264_qpel4_mc20_9_c, avg_h264_qpel4_mc30_9_c, avg_h264_qpel4_mc01_9_c, avg_h264_qpel4_mc11_9_c, avg_h264_qpel4_mc21_9_c, avg_h264_qpel4_mc31_9_c, avg_h264_qpel4_mc02_9_c, avg_h264_qpel4_mc12_9_c, avg_h264_qpel4_mc22_9_c, avg_h264_qpel4_mc32_9_c, avg_h264_qpel4_mc03_9_c, avg_h264_qpel4_mc13_9_c, avg_h264_qpel4_mc23_9_c, avg_h264_qpel4_mc33_9_c];
const AVG4_MC_10: [QpelMcFunc; 15] = [avg_h264_qpel4_mc10_10_c, avg_h264_qpel4_mc20_10_c, avg_h264_qpel4_mc30_10_c, avg_h264_qpel4_mc01_10_c, avg_h264_qpel4_mc11_10_c, avg_h264_qpel4_mc21_10_c, avg_h264_qpel4_mc31_10_c, avg_h264_qpel4_mc02_10_c, avg_h264_qpel4_mc12_10_c, avg_h264_qpel4_mc22_10_c, avg_h264_qpel4_mc32_10_c, avg_h264_qpel4_mc03_10_c, avg_h264_qpel4_mc13_10_c, avg_h264_qpel4_mc23_10_c, avg_h264_qpel4_mc33_10_c];
const AVG4_MC_12: [QpelMcFunc; 15] = [avg_h264_qpel4_mc10_12_c, avg_h264_qpel4_mc20_12_c, avg_h264_qpel4_mc30_12_c, avg_h264_qpel4_mc01_12_c, avg_h264_qpel4_mc11_12_c, avg_h264_qpel4_mc21_12_c, avg_h264_qpel4_mc31_12_c, avg_h264_qpel4_mc02_12_c, avg_h264_qpel4_mc12_12_c, avg_h264_qpel4_mc22_12_c, avg_h264_qpel4_mc32_12_c, avg_h264_qpel4_mc03_12_c, avg_h264_qpel4_mc13_12_c, avg_h264_qpel4_mc23_12_c, avg_h264_qpel4_mc33_12_c];
const AVG4_MC_14: [QpelMcFunc; 15] = [avg_h264_qpel4_mc10_14_c, avg_h264_qpel4_mc20_14_c, avg_h264_qpel4_mc30_14_c, avg_h264_qpel4_mc01_14_c, avg_h264_qpel4_mc11_14_c, avg_h264_qpel4_mc21_14_c, avg_h264_qpel4_mc31_14_c, avg_h264_qpel4_mc02_14_c, avg_h264_qpel4_mc12_14_c, avg_h264_qpel4_mc22_14_c, avg_h264_qpel4_mc32_14_c, avg_h264_qpel4_mc03_14_c, avg_h264_qpel4_mc13_14_c, avg_h264_qpel4_mc23_14_c, avg_h264_qpel4_mc33_14_c];

/// `av_cold void ff_h264qpel_init(H264QpelContext *c, int bit_depth)`.
pub fn ff_h264qpel_init(c: &mut H264QpelContext, bit_depth: i32) {
    // FPEL: c->PFX_pixels_tab[IDX][0] = FUNCC(PFX NUM _mc00, depth)
    // (bit_depth <= 8 -> PIXELSIZE 8, else PIXELSIZE 16).
    let (p00_16, p00_8, p00_4, a00_16, a00_8, a00_4): (
        QpelMcFunc,
        QpelMcFunc,
        QpelMcFunc,
        QpelMcFunc,
        QpelMcFunc,
        QpelMcFunc,
    ) = if bit_depth <= 8 {
        (
            put_h264_qpel16_mc00_8_c, put_h264_qpel8_mc00_8_c, put_h264_qpel4_mc00_8_c,
            avg_h264_qpel16_mc00_8_c, avg_h264_qpel8_mc00_8_c, avg_h264_qpel4_mc00_8_c,
        )
    } else {
        (
            put_h264_qpel16_mc00_16_c, put_h264_qpel8_mc00_16_c, put_h264_qpel4_mc00_16_c,
            avg_h264_qpel16_mc00_16_c, avg_h264_qpel8_mc00_16_c, avg_h264_qpel4_mc00_16_c,
        )
    };
    c.put_h264_qpel_pixels_tab[0][0] = p00_16;
    c.put_h264_qpel_pixels_tab[1][0] = p00_8;
    c.put_h264_qpel_pixels_tab[2][0] = p00_4;
    c.avg_h264_qpel_pixels_tab[0][0] = a00_16;
    c.avg_h264_qpel_pixels_tab[1][0] = a00_8;
    c.avg_h264_qpel_pixels_tab[2][0] = a00_4;

    // dspfunc2: c->PFX_pixels_tab[IDX][1..15] = FUNCC(PFX NUM _mc10..33, depth)
    // (switch default -> 8-bit kernels; bit_depth 8 has no case arm and
    // falls through to default, exactly like the C switch).
    let (p16, p8, p4, a16, a8, a4) = match bit_depth {
        9 => (&PUT16_MC_9, &PUT8_MC_9, &PUT4_MC_9, &AVG16_MC_9, &AVG8_MC_9, &AVG4_MC_9),
        10 => (&PUT16_MC_10, &PUT8_MC_10, &PUT4_MC_10, &AVG16_MC_10, &AVG8_MC_10, &AVG4_MC_10),
        12 => (&PUT16_MC_12, &PUT8_MC_12, &PUT4_MC_12, &AVG16_MC_12, &AVG8_MC_12, &AVG4_MC_12),
        14 => (&PUT16_MC_14, &PUT8_MC_14, &PUT4_MC_14, &AVG16_MC_14, &AVG8_MC_14, &AVG4_MC_14),
        _ => (&PUT16_MC_8, &PUT8_MC_8, &PUT4_MC_8, &AVG16_MC_8, &AVG8_MC_8, &AVG4_MC_8),
    };
    c.put_h264_qpel_pixels_tab[0][1..].copy_from_slice(p16);
    c.put_h264_qpel_pixels_tab[1][1..].copy_from_slice(p8);
    c.put_h264_qpel_pixels_tab[2][1..].copy_from_slice(p4);
    c.avg_h264_qpel_pixels_tab[0][1..].copy_from_slice(a16);
    c.avg_h264_qpel_pixels_tab[1][1..].copy_from_slice(a8);
    c.avg_h264_qpel_pixels_tab[2][1..].copy_from_slice(a4);
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Unhex a fixture string.
    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// The C oracle harness's 32-bit LCG buffer fill (`fill` in harness.c).
    fn fill(p: &mut [u8], seed: u32) {
        let mut s = seed;
        for b in p.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (s >> 24) as u8;
        }
    }

    /// `case_seed` from harness.c.
    fn case_seed(depth: i32, size_idx: i32, mc: i32, op: i32, stride: i32, which: i32) -> u32 {
        let mut x = (depth as u32)
            .wrapping_mul(0x10001)
            ^ (size_idx as u32).wrapping_mul(0x101)
            ^ (mc as u32).wrapping_mul(0x11)
            ^ (op as u32).wrapping_mul(0x07)
            ^ (stride as u32).wrapping_mul(0x10001)
            ^ (which as u32).wrapping_mul(0x1000003)
            ^ 0x9E37_79B9;
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x
    }

    /// Replay one transcript/raw case through the context table and return
    /// the full post-call src/dst buffers.
    fn replay(
        depth: i32,
        size_idx: usize,
        mc: usize,
        op: usize,
        stride: isize,
        src: &[u8],
        dst: &mut [u8],
    ) {
        let mut ctx = H264QpelContext::default();
        ff_h264qpel_init(&mut ctx, depth);
        let f = if op == 0 {
            ctx.put_h264_qpel_pixels_tab[size_idx][mc]
        } else {
            ctx.avg_h264_qpel_pixels_tab[size_idx][mc]
        };
        let ps = if depth <= 8 { 1 } else { 2 };
        let block_byte = 8 * stride + 8 * ps as isize;
        // The shifted origin follows the *kernel's* pixel size (probe
        // depths dispatch to a different pixel size than psize(depth)).
        let kernel_ps: isize = if mc == 0 {
            if depth <= 8 { 1 } else { 2 }
        } else if matches!(depth, 9 | 10 | 12 | 14) {
            2
        } else {
            1
        };
        let shift = 2 * stride + 2 * kernel_ps;
        let src_slice = &src[(block_byte - shift) as usize..];
        f(dst, src_slice, stride);
    }

    #[test]
    fn dispatch_installs_c_kernels() {
        // Every (depth, op, size, slot) must point at the named C kernel,
        // including the `default` (8-bit) and `<= 8` / `> 8` dispatch
        // quirks for the probe depths.
        let depths = [8i32, 9, 10, 12, 14, 0, 7, 11, 16];
        for &depth in &depths {
            let mut ctx = H264QpelContext::default();
            ff_h264qpel_init(&mut ctx, depth);
            // FPEL: mc00 follows the <=8 / >8 (PIXELSIZE) split.
            let (p00, a00): ([QpelMcFunc; 3], [QpelMcFunc; 3]) = if depth <= 8 {
                (
                    [
                        put_h264_qpel16_mc00_8_c,
                        put_h264_qpel8_mc00_8_c,
                        put_h264_qpel4_mc00_8_c,
                    ],
                    [
                        avg_h264_qpel16_mc00_8_c,
                        avg_h264_qpel8_mc00_8_c,
                        avg_h264_qpel4_mc00_8_c,
                    ],
                )
            } else {
                (
                    [
                        put_h264_qpel16_mc00_16_c,
                        put_h264_qpel8_mc00_16_c,
                        put_h264_qpel4_mc00_16_c,
                    ],
                    [
                        avg_h264_qpel16_mc00_16_c,
                        avg_h264_qpel8_mc00_16_c,
                        avg_h264_qpel4_mc00_16_c,
                    ],
                )
            };
            for size_idx in 0..3 {
                assert_eq!(
                    ctx.put_h264_qpel_pixels_tab[size_idx][0] as usize,
                    p00[size_idx] as usize,
                    "depth {depth} size {size_idx} put mc00"
                );
                assert_eq!(
                    ctx.avg_h264_qpel_pixels_tab[size_idx][0] as usize,
                    a00[size_idx] as usize,
                    "depth {depth} size {size_idx} avg mc00"
                );
            }
            // dspfunc2: mc10..33 follow the switch (default -> 8-bit).
            let (p16, p8, p4, a16, a8, a4) = match depth {
                9 => (
                    &PUT16_MC_9, &PUT8_MC_9, &PUT4_MC_9, &AVG16_MC_9, &AVG8_MC_9, &AVG4_MC_9,
                ),
                10 => (
                    &PUT16_MC_10, &PUT8_MC_10, &PUT4_MC_10, &AVG16_MC_10, &AVG8_MC_10, &AVG4_MC_10,
                ),
                12 => (
                    &PUT16_MC_12, &PUT8_MC_12, &PUT4_MC_12, &AVG16_MC_12, &AVG8_MC_12, &AVG4_MC_12,
                ),
                14 => (
                    &PUT16_MC_14, &PUT8_MC_14, &PUT4_MC_14, &AVG16_MC_14, &AVG8_MC_14, &AVG4_MC_14,
                ),
                _ => (
                    &PUT16_MC_8, &PUT8_MC_8, &PUT4_MC_8, &AVG16_MC_8, &AVG8_MC_8, &AVG4_MC_8,
                ),
            };
            for size_idx in 0..3 {
                let (p, a) = match size_idx {
                    0 => (p16, a16),
                    1 => (p8, a8),
                    _ => (p4, a4),
                };
                for slot in 1..16 {
                    assert_eq!(
                        ctx.put_h264_qpel_pixels_tab[size_idx][slot] as usize,
                        p[slot - 1] as usize,
                        "depth {depth} size {size_idx} put slot {slot}"
                    );
                    assert_eq!(
                        ctx.avg_h264_qpel_pixels_tab[size_idx][slot] as usize,
                        a[slot - 1] as usize,
                        "depth {depth} size {size_idx} avg slot {slot}"
                    );
                }
            }
        }
    }

    #[test]
    fn known_answer_put_mc11_8bit() {
        // Raw oracle case (8, size 0, mc 5, put, stride 17).
        const RAW: &str = include_str!("../tests/h264qpel/h264qpel_raw.hex");
        let line = RAW
            .lines()
            .find(|l| l.starts_with("R 8 0 5 0 "))
            .expect("raw case 8/0/5/0");
        let f: Vec<&str> = line.split_whitespace().collect();
        let stride: isize = f[5].parse().unwrap();
        let src = unhex(f[6]);
        let want = unhex(f[7]);
        // dst starts as the C harness's LCG fill (the margin is untouched).
        let mut dst = vec![0u8; want.len()];
        fill(&mut dst, case_seed(8, 0, 5, 0, stride as i32, 1));
        replay(8, 0, 5, 0, stride, &src, &mut dst);
        assert_eq!(dst, want);
        // src must be untouched.
        let src2 = src.clone();
        replay(8, 0, 5, 0, stride, &src2, &mut dst);
        assert_eq!(src2, src);
    }

    #[test]
    fn known_answer_avg_mc22_8bit() {
        // Raw oracle case (8, size 1, mc 10, avg, stride 33): 8-wide mc22
        // with the double-average final l2.
        const RAW: &str = include_str!("../tests/h264qpel/h264qpel_raw.hex");
        let line = RAW
            .lines()
            .find(|l| l.starts_with("R 8 1 10 1 "))
            .expect("raw case 8/1/10/1");
        let f: Vec<&str> = line.split_whitespace().collect();
        let stride: isize = f[5].parse().unwrap();
        let src = unhex(f[6]);
        let want = unhex(f[7]);
        let mut dst = vec![0u8; want.len()];
        // dst starts as the C harness's LCG fill, not zero: regenerate it.
        let seed = case_seed(8, 1, 10, 1, stride as i32, 1);
        fill(&mut dst, seed);
        replay(8, 1, 10, 1, stride, &src, &mut dst);
        assert_eq!(dst, want);
    }

    #[test]
    fn mc00_copy_and_avg() {
        let mut src = [0u8; 64 * 64];
        fill(&mut src, 0x1234_5678);
        let mut a = [0u8; 64 * 64];
        let mut b = [0u8; 64 * 64];
        fill(&mut a, 0x9ABC_DEF0);
        b.copy_from_slice(&a);
        let stride = 64isize;
        let shift = 2 * stride + 2;
        let block_byte = 8 * stride + 8;
        let slice = &src[(block_byte - shift) as usize..];
        put_h264_qpel16_mc00_8_c(&mut a, slice, stride);
        // put mc00 == plain copy of the 16x16 block.
        for y in 0..16usize {
            for x in 0..16usize {
                let ai = (y as isize * stride) as usize + x;
                let si = (8 + y) * 64 + 8 + x;
                assert_eq!(a[ai], src[si]);
            }
        }
        let b_pre = b;
        avg_h264_qpel16_mc00_8_c(&mut b, slice, stride);
        for y in 0..16usize {
            for x in 0..16usize {
                let bi = (y as isize * stride) as usize + x;
                let si = (8 + y) * 64 + 8 + x;
                let d = b[bi] as u32;
                let pre = b_pre[bi] as u32;
                let s = src[si] as u32;
                assert_eq!(d, (pre + s + 1) >> 1);
            }
        }
    }

    #[test]
    fn negative_stride_panics() {
        let src = [0u8; 4096];
        let mut dst = [0u8; 4096];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            put_h264_qpel16_mc11_8_c(&mut dst, &src, -64);
        }));
        assert!(r.is_err());
    }
}
