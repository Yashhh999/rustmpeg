//! H.264/AVC quarter-pixel luma motion compensation - literal port of
//! `libavcodec/h264qpel_template.c` (FFmpeg release/9.1) together with the
//! templates it `#include`s: `bit_depth_template.c`, `hpel_template.c`,
//! `pel_template.c` (and `rnd_avg.h`, `pixels.h`).
//!
//! # Coverage
//!
//! `libavcodec/h264qpel.c` `#include`s the template five times
//! (`BIT_DEPTH` 8/9/10/12/14, `pixeltmp` `int16_t` for <=10 and `int32_t`
//! for 12/14).  This module reproduces that full expansion - 652 functions:
//!
//! | family | C macro | count | names |
//! |---|---|---|---|
//! | block copy | `FUNC(copy_block{2,4,8,16})` | 20 | [`copy_block2_8`] .. [`copy_block16_14`] |
//! | 6-tap lowpass | `H264_LOWPASS(put_/avg_, op_put/op_avg, op2_put/op2_avg)` | 90 | [`put_h264_qpel4_h_lowpass_8`] .. [`avg_h264_qpel16_hv_lowpass_14`] |
//! | qpel MC | `H264_MC(put_/avg_, h264, {4,8,16})` | 450 | [`put_h264_qpel4_mc10_8_c`] .. [`avg_h264_qpel16_mc33_14_c`] |
//! | full-pel MC | `H264_FPEL` (`FUNCC2`, `PIXELSIZE` suffix) | 12 | [`put_h264_qpel4_mc00_8_c`], [`put_h264_qpel4_mc00_16_c`] .. |
//! | pixel copy/avg | `DEF_PEL` (`pel_template.c`) | 40 | [`put_pixels2_8_c`] .. [`avg_pixels16_14_c`] |
//! | pixel l2 | `DEF_HPEL` (`hpel_template.c`) | 40 | [`put_pixels2_l2_8`] .. [`avg_pixels16_l2_14`] |
//!
//! plus [`H264QpelContext`] / [`ff_h264qpel_init`], the public C ABI from
//! `h264qpel.h` / `h264qpel.c` (`qpel_mc_func put/avg_h264_qpel_pixels_tab[3][16]`).
//!
//! # The C template model
//!
//! ```c
//! #if BIT_DEPTH > 8
//! #   define PIXELSIZE 16          /* pixel size in *bits* */
//! #   define pixel  uint16_t
//! #   define pixeltmp int16_t      /* int32_t for BIT_DEPTH 12/14 */
//! #   define AV_RN2P  AV_RN32
//! #   define AV_RN4P  AV_RN64
//! #   define rnd_avg_pixel4 rnd_avg64
//! #   define CLIP(a)  av_clip_uintp2(a, BIT_DEPTH)
//! #else
//! #   define PIXELSIZE 8
//! #   define pixel  uint8_t
//! #   define pixeltmp int16_t
//! #   define AV_RN2P  AV_RN16
//! #   define AV_RN4P  AV_RN32
//! #   define rnd_avg_pixel4 rnd_avg32
//! #   define CLIP(a)  av_clip_uint8(a)
//! #endif
//! #define FUNC(a)   a ## _ ## BIT_DEPTH
//! #define FUNCC(a)  a ## _ ## BIT_DEPTH ## _c
//! #define FUNCC2(a) a ## _ ## PIXELSIZE ## _c
//! ```
//!
//! `H264_MC` emits the 15 fractional-pel modes (`mc10`..`mc33`);
//! `H264_FPEL` emits `mc00` with the `PIXELSIZE` suffix, so the full-pel
//! kernels are named `..._mc00_8_c` (8-bit) and `..._mc00_16_c` (shared by
//! every 9/10/12/14-bit depth - `ff_h264qpel_init` installs the `_16_c`
//! variants for all `bit_depth > 8`).
//!
//! # Mapping onto the local model
//!
//! The crate is `#![forbid(unsafe_code)]`, so the C pointer soup is expressed
//! with slices while keeping the C semantics exactly:
//!
//! * Every kernel takes `dst: &mut [u8]`, `src: &[u8]` (the C `uint8_t *`
//!   planes) plus a block-origin byte offset (`dst_off` / `src_off`) and an
//!   `isize` stride in **bytes** (the C `ptrdiff_t`).  The C pointer
//!   `dst`/`src` is `&dst[dst_off]` / `&src[src_off]`; reads before the
//!   origin (`src - 2*stride`, `src - 2*sizeof(pixel)`, ...) are plain
//!   negative relative offsets and must lie inside the slice (panics
//!   otherwise, where C would read garbage).
//! * For `BIT_DEPTH > 8` the bytes are native-endian `u16` pixels
//!   (`u16::from_ne_bytes` / `to_ne_bytes`, exactly the C `AV_RN16` /
//!   `AV_WN16` on the same target).  The stride stays in bytes; the C
//!   `dstStride >>= sizeof(pixel)-1` pixel conversion is folded into the
//!   offset arithmetic (`x * ps`).
//! * The C `pixeltmp *tmp` scratch of the `*_hv_lowpass` kernels is
//!   widened to `&mut [i32]` for **all** depths (the C type is `int16_t`
//!   for <=10 and `int32_t` for 12/14).  The logical layout is unchanged:
//!   one slot per C `pixeltmp` element, `tmp_stride` in elements, and the
//!   first-pass store truncates to `i16` exactly like the C `int16_t`
//!   store for `BIT_DEPTH <= 10` (see [`hv_lowpass_core`]).
//! * All arithmetic is the C `int` (i32) two's-complement arithmetic with
//!   the C evaluation order; the oracle harness is compiled with
//!   `-fwrapv`.  Rust `>>` on `i32` is arithmetic, matching gcc.
//!
//! # Documented limits
//!
//! * Strides are `isize` and may be negative (the C `ptrdiff_t` contract);
//!   every touched byte must lie inside the slice or the kernel panics
//!   (C has no bounds check).  The block origin offset must be large
//!   enough that the pre-origin reads (`-2*stride - 2*ps` for the 2-D
//!   filters) stay in bounds.
//! * `BIT_DEPTH` is fixed per function (8/9/10/12/14).  The C template is
//!   only instantiated for those five depths; `ff_h264qpel_init` maps any
//!   other `bit_depth` to the 8-bit `dspfunc2` table (C `default:` case)
//!   and to the `_16_c` full-pel table for `bit_depth > 8`, exactly like
//!   upstream.
//! * The `*_hv_lowpass` kernels require `tmp.len() >= tmp_off + (size+5) *
//!   tmp_stride` (the C stack array `pixeltmp tmp[SIZE*(SIZE+5)*sizeof(pixel)]`);
//!   the `mc22` wrappers allocate it internally.
//! * The architecture-specific `ff_h264qpel_init_{x86,aarch64,...}` SIMD
//!   overrides are not ported (they live in `rustmpeg-simd`); this module
//!   is the scalar C reference, which is bit-exact with the SIMD kernels
//!   for every valid input.
//!
//! # Traps
//!
//! * **The `op_avg` / `op2_avg` rounding is `(a + CLIP((b+16)>>5) + 1) >> 1`
//!   / `(a + CLIP((b+512)>>10) + 1) >> 1`** - the `+1` is *inside* the
//!   outer shift, and `a` is the *current destination pixel* (read before
//!   the write).  `op_put` / `op2_put` are plain `CLIP((b+16)>>5)` /
//!   `CLIP((b+512)>>10)`.  The `avg` flavours are the only ones that read
//!   `dst`.
//! * **The 2-D (`hv`) filter is horizontal-first.**  The first pass writes
//!   `size+5` rows of `pixeltmp` (no rounding), starting two source rows
//!   *above* the block (`src -= 2*srcStride`); the second pass reads
//!   `tmp[-2*tmpStride] .. tmp[6*tmpStride]` (size 4) / `tmp[10*tmpStride]`
//!   (size 8/16) and applies `op2` (`+512 >> 10`).  The `pad` term is
//!   non-zero **only for `BIT_DEPTH == 10`**: `pad = -10 * ((1<<10)-1) =
//!   -10230`, added in the first pass and subtracted in the second, which
//!   keeps the `int16_t` temp in range for 10-bit input.
//! * **`pixeltmp` truncation.**  For `BIT_DEPTH <= 10` the first-pass store
//!   is an `int16_t` store: out-of-spec `u16` input (e.g. 0xFFFF at 10-bit)
//!   makes the raw 6-tap sum overflow `int16_t` and the C truncates
//!   (two's-complement wrap).  The port reproduces the truncation with
//!   `as i16`; the second pass then reads the wrapped value back.
//! * **`mc00` uses the `PIXELSIZE` suffix, not `BIT_DEPTH`.**  `put_h264_qpel16_mc00_16_c`
//!   is generated once (in the `BIT_DEPTH == 9` instantiation) and shared
//!   by 9/10/12/14-bit; it is a pure copy / `rnd_avg64` (no `CLIP`), so the
//!   depth only selects `sizeof(pixel) == 2`.
//! * **`pixels16` is two `pixels8` calls** (`CALL_2X_PIXELS(..., 8*sizeof(pixel))`),
//!   and `pixels8` is two `pixel4` word ops at `+4*sizeof(pixel)`.  The
//!   `pixel4` word is `u32` (8-bit) / `u64` (high bit depth); `rnd_avg32` /
//!   `rnd_avg64` are the SWAR per-byte / per-`u16` rounded averages of
//!   `rnd_avg.h`.
//! * **`mc30` / `mc31` / `mc33` / `mc32` shift the source by one pixel**
//!   (`src + sizeof(pixel)` for the horizontal tap, `src - 2*stride +
//!   sizeof(pixel)` for the copy), while `mc13` / `mc23` / `mc33` shift it
//!   by one *row* (`src + stride`).  `mc33` does both.
//! * **`mc01` / `mc02` / `mc03` / `mc12` / `mc32` copy `size+5` rows**
//!   (`copy_blockSIZE(full, src - stride*2, ...)`) before the vertical
//!   filter; `full_mid = full + size*2*sizeof(pixel)`.
//! * The `h`/`v` lowpass loops are transposed: `h` iterates rows then
//!   columns, `v` iterates columns then rows (each column reads 7/11
//!   consecutive rows).  The results are identical but the read pattern
//!   (and therefore the required padding) differs.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::unreadable_literal
)]

/// `sizeof(pixel)`: 1 for 8-bit, 2 for 9/10/12/14-bit.
#[inline]
const fn pixel_size(depth: u32) -> usize {
    if depth > 8 { 2 } else { 1 }
}

/// Read one pixel (native-endian for `BIT_DEPTH > 8`), zero-extended to `i32`.
/// C: `src[i]` with `pixel` = `uint8_t` / `uint16_t`, promoted to `int`.
#[inline]
fn rd<const D: u32>(b: &[u8], i: isize) -> i32 {
    let i = i as usize;
    if D > 8 {
        i32::from(u16::from_ne_bytes([b[i], b[i + 1]]))
    } else {
        i32::from(b[i])
    }
}

/// Write one already-clipped pixel (native-endian for `BIT_DEPTH > 8`).
#[inline]
fn wr<const D: u32>(b: &mut [u8], i: isize, v: i32) {
    let i = i as usize;
    if D > 8 {
        let bytes = (v as u16).to_ne_bytes();
        b[i] = bytes[0];
        b[i + 1] = bytes[1];
    } else {
        b[i] = v as u8;
    }
}

/// `CLIP(a)` / `av_clip_pixel`: `av_clip_uintp2(a, BIT_DEPTH)` (== `av_clip_uint8`
/// for `BIT_DEPTH == 8`).
#[inline]
fn clip<const D: u32>(v: i32) -> i32 {
    v.clamp(0, (1 << D) - 1)
}

/// `rnd_avg32` (`rnd_avg.h`): per-byte rounded average `(a + b + 1) >> 1`.
#[inline]
fn rnd_avg32(a: u32, b: u32) -> u32 {
    (a | b) - (((a ^ b) & !0x0101_0101u32) >> 1)
}

/// `rnd_avg64` (`rnd_avg.h`): per-`u16` rounded average `(a + b + 1) >> 1`.
#[inline]
fn rnd_avg64(a: u64, b: u64) -> u64 {
    (a | b) - (((a ^ b) & !0x0001_0001_0001_0001u64) >> 1)
}

/// `rnd_avg_pixel4` on zero-extended words (32-bit for 8-bit, 64-bit else).
#[inline]
fn rnd_avg<const D: u32>(a: u64, b: u64) -> u64 {
    if D > 8 {
        rnd_avg64(a, b)
    } else {
        u64::from(rnd_avg32(a as u32, b as u32))
    }
}

/// `AV_RN2P` zero-extended to `u64` (2 pixels).
#[inline]
fn rn2<const D: u32>(b: &[u8], i: isize) -> u64 {
    let i = i as usize;
    if D > 8 {
        u64::from(u32::from_ne_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]))
    } else {
        u64::from(u16::from_ne_bytes([b[i], b[i + 1]]))
    }
}

/// `AV_RN4P` zero-extended to `u64` (4 pixels).
#[inline]
fn rn4<const D: u32>(b: &[u8], i: isize) -> u64 {
    let i = i as usize;
    if D > 8 {
        u64::from_ne_bytes([b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7]])
    } else {
        u64::from(u32::from_ne_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]))
    }
}

/// `AV_WN2P` of a zero-extended word (2 pixels).
#[inline]
fn wn2<const D: u32>(b: &mut [u8], i: isize, v: u64) {
    let i = i as usize;
    if D > 8 {
        let x = v as u32;
        b[i..i + 4].copy_from_slice(&x.to_ne_bytes());
    } else {
        let x = v as u16;
        b[i..i + 2].copy_from_slice(&x.to_ne_bytes());
    }
}

/// `AV_WN4P` of a zero-extended word (4 pixels).
#[inline]
fn wn4<const D: u32>(b: &mut [u8], i: isize, v: u64) {
    let i = i as usize;
    if D > 8 {
        b[i..i + 8].copy_from_slice(&v.to_ne_bytes());
    } else {
        let x = v as u32;
        b[i..i + 4].copy_from_slice(&x.to_ne_bytes());
    }
}

// ----------------------------------------------------------------------
// Cores.  One generic implementation per C macro family, parameterised by
// the bit depth (`const D`) and, where the C bakes it in, the block size.
// ----------------------------------------------------------------------

/// `FUNC(copy_blockN)(dst, src, dstStride, srcStride, h)`: copy `w` pixels
/// (`w * sizeof(pixel)` bytes) per row for `h` rows.
#[inline]
fn copy_block_core<const D: u32>(
    dst: &mut [u8],
    dst_off: isize,
    src: &[u8],
    src_off: isize,
    dst_stride: isize,
    src_stride: isize,
    h: usize,
    w: usize,
) {
    let n = w * pixel_size(D);
    for i in 0..h {
        let d = (dst_off + i as isize * dst_stride) as usize;
        let s = (src_off + i as isize * src_stride) as usize;
        dst[d..d + n].copy_from_slice(&src[s..s + n]);
    }
}

/// `FUNC(OPNAME ## h264_qpelSIZE_h_lowpass)`: horizontal 6-tap, `op_put` /
/// `op_avg`.  Reads columns `-2 ..= size+2` of each of the `size` rows.
#[inline]
fn h_lowpass_core<const D: u32>(
    dst: &mut [u8],
    dst_off: isize,
    src: &[u8],
    src_off: isize,
    dst_stride: isize,
    src_stride: isize,
    size: usize,
    avg: bool,
) {
    let ps = pixel_size(D) as isize;
    for y in 0..size {
        let drow = dst_off + y as isize * dst_stride;
        let srow = src_off + y as isize * src_stride;
        for x in 0..size {
            let s = srow + x as isize * ps;
            let v = (rd::<D>(src, s) + rd::<D>(src, s + ps)) * 20
                - (rd::<D>(src, s - ps) + rd::<D>(src, s + 2 * ps)) * 5
                + (rd::<D>(src, s - 2 * ps) + rd::<D>(src, s + 3 * ps));
            let d = drow + x as isize * ps;
            let n = clip::<D>((v + 16) >> 5);
            let n = if avg { (rd::<D>(dst, d) + n + 1) >> 1 } else { n };
            wr::<D>(dst, d, n);
        }
    }
}

/// `FUNC(OPNAME ## h264_qpelSIZE_v_lowpass)`: vertical 6-tap, `op_put` /
/// `op_avg`.  Iterates columns; each column reads rows `-2 ..= size+2`.
#[inline]
fn v_lowpass_core<const D: u32>(
    dst: &mut [u8],
    dst_off: isize,
    src: &[u8],
    src_off: isize,
    dst_stride: isize,
    src_stride: isize,
    size: usize,
    avg: bool,
) {
    let ps = pixel_size(D) as isize;
    for x in 0..size {
        let sbase = src_off + x as isize * ps;
        let dbase = dst_off + x as isize * ps;
        for y in 0..size {
            let y = y as isize;
            let t = |r: isize| rd::<D>(src, sbase + r * src_stride);
            let v = (t(y) + t(y + 1)) * 20
                - (t(y - 1) + t(y + 2)) * 5
                + (t(y - 2) + t(y + 3));
            let d = dbase + y * dst_stride;
            let n = clip::<D>((v + 16) >> 5);
            let n = if avg { (rd::<D>(dst, d) + n + 1) >> 1 } else { n };
            wr::<D>(dst, d, n);
        }
    }
}

/// `FUNC(OPNAME ## h264_qpelSIZE_hv_lowpass)`: horizontal-first 2-D 6-tap
/// into the `pixeltmp` scratch, then vertical with `op2_put` / `op2_avg`.
///
/// `tmp` holds one `i32` per C `pixeltmp` element (the C type is `int16_t`
/// for `BIT_DEPTH <= 10`, `int32_t` for 12/14); `tmp_stride` is in those
/// elements and equals `SIZE * sizeof(pixel)` at every C call site.  The
/// first-pass store truncates to `i16` for `BIT_DEPTH <= 10` exactly like
/// the C `int16_t` store (two's-complement wrap for out-of-spec input).
#[inline]
fn hv_lowpass_core<const D: u32>(
    dst: &mut [u8],
    dst_off: isize,
    tmp: &mut [i32],
    tmp_off: isize,
    src: &[u8],
    src_off: isize,
    dst_stride: isize,
    tmp_stride: isize,
    src_stride: isize,
    size: usize,
    avg: bool,
) {
    let ps = pixel_size(D) as isize;
    let pad: i32 = if D == 10 { -10 * ((1 << D) - 1) } else { 0 };
    // First pass: size+5 rows, starting two source rows above the block.
    for r in 0..size + 5 {
        let srow = src_off + (r as isize - 2) * src_stride;
        let trow = tmp_off + r as isize * tmp_stride;
        for x in 0..size {
            let s = srow + x as isize * ps;
            let v = (rd::<D>(src, s) + rd::<D>(src, s + ps)) * 20
                - (rd::<D>(src, s - ps) + rd::<D>(src, s + 2 * ps)) * 5
                + (rd::<D>(src, s - 2 * ps) + rd::<D>(src, s + 3 * ps))
                + pad;
            tmp[(trow + x as isize) as usize] = if D <= 10 { (v as i16) as i32 } else { v };
        }
    }
    // Second pass: output row y reads scratch rows y ..= y+5.
    for x in 0..size {
        let tbase = tmp_off + x as isize;
        let dbase = dst_off + x as isize * ps;
        for y in 0..size {
            let y = y as isize;
            let t = |r: isize| tmp[(tbase + r * tmp_stride) as usize] - pad;
            let v = (t(y + 2) + t(y + 3)) * 20
                - (t(y + 1) + t(y + 4)) * 5
                + (t(y) + t(y + 5));
            let d = dbase + y * dst_stride;
            let n = clip::<D>((v + 512) >> 10);
            let n = if avg { (rd::<D>(dst, d) + n + 1) >> 1 } else { n };
            wr::<D>(dst, d, n);
        }
    }
}

/// `FUNCC(OPNAME ## _pixelsN)(block, pixels, line_size, h)` (`pel_template.c`):
/// full-pel copy (`put`) or per-pixel rounded average (`avg`), `h` rows of
/// `N` pixels.
#[inline]
fn pixels_core<const D: u32, const W: usize>(
    dst: &mut [u8],
    dst_off: isize,
    src: &[u8],
    src_off: isize,
    stride: isize,
    h: usize,
    avg: bool,
) {
    let ps = pixel_size(D) as isize;
    match W {
        2 => {
            for i in 0..h {
                let d = dst_off + i as isize * stride;
                let s = src_off + i as isize * stride;
                let a = rn2::<D>(dst, d);
                let b = rn2::<D>(src, s);
                let r = if avg { rnd_avg::<D>(a, b) } else { b };
                wn2::<D>(dst, d, r);
            }
        }
        4 => {
            for i in 0..h {
                let d = dst_off + i as isize * stride;
                let s = src_off + i as isize * stride;
                let a = rn4::<D>(dst, d);
                let b = rn4::<D>(src, s);
                let r = if avg { rnd_avg::<D>(a, b) } else { b };
                wn4::<D>(dst, d, r);
            }
        }
        8 => {
            for i in 0..h {
                let d = dst_off + i as isize * stride;
                let s = src_off + i as isize * stride;
                for k in 0..2 {
                    let dd = d + k as isize * 4 * ps;
                    let ss = s + k as isize * 4 * ps;
                    let a = rn4::<D>(dst, dd);
                    let b = rn4::<D>(src, ss);
                    let r = if avg { rnd_avg::<D>(a, b) } else { b };
                    wn4::<D>(dst, dd, r);
                }
            }
        }
        16 => {
            for i in 0..h {
                let d = dst_off + i as isize * stride;
                let s = src_off + i as isize * stride;
                for k in 0..4 {
                    let dd = d + k as isize * 4 * ps;
                    let ss = s + k as isize * 4 * ps;
                    let a = rn4::<D>(dst, dd);
                    let b = rn4::<D>(src, ss);
                    let r = if avg { rnd_avg::<D>(a, b) } else { b };
                    wn4::<D>(dst, dd, r);
                }
            }
        }
        _ => unreachable!("pixels_core: W must be 2/4/8/16"),
    }
}

/// `FUNC(OPNAME ## _pixelsN_l2)(dst, src1, src2, dst_stride, src_stride1,
/// src_stride2, h)` (`hpel_template.c`): `put` = `rnd_avg(src1, src2)`,
/// `avg` = `rnd_avg(dst, rnd_avg(src1, src2))`.
#[inline]
fn l2_core<const D: u32, const W: usize>(
    dst: &mut [u8],
    dst_off: isize,
    src1: &[u8],
    s1off: isize,
    src2: &[u8],
    s2off: isize,
    ds: isize,
    s1s: isize,
    s2s: isize,
    h: usize,
    avg: bool,
) {
    let ps = pixel_size(D) as isize;
    match W {
        2 => {
            for i in 0..h {
                let d = dst_off + i as isize * ds;
                let a = rn2::<D>(src1, s1off + i as isize * s1s);
                let b = rn2::<D>(src2, s2off + i as isize * s2s);
                let r = rnd_avg::<D>(a, b);
                let r = if avg { let cur = rn2::<D>(dst, d); rnd_avg::<D>(cur, r) } else { r };
                wn2::<D>(dst, d, r);
            }
        }
        4 => {
            for i in 0..h {
                let d = dst_off + i as isize * ds;
                let a = rn4::<D>(src1, s1off + i as isize * s1s);
                let b = rn4::<D>(src2, s2off + i as isize * s2s);
                let r = rnd_avg::<D>(a, b);
                let r = if avg { let cur = rn4::<D>(dst, d); rnd_avg::<D>(cur, r) } else { r };
                wn4::<D>(dst, d, r);
            }
        }
        8 => {
            for i in 0..h {
                let d = dst_off + i as isize * ds;
                for k in 0..2 {
                    let dd = d + k as isize * 4 * ps;
                    let a = rn4::<D>(src1, s1off + i as isize * s1s + k as isize * 4 * ps);
                    let b = rn4::<D>(src2, s2off + i as isize * s2s + k as isize * 4 * ps);
                    let r = rnd_avg::<D>(a, b);
                    let r = if avg { let cur = rn4::<D>(dst, dd); rnd_avg::<D>(cur, r) } else { r };
                    wn4::<D>(dst, dd, r);
                }
            }
        }
        16 => {
            for i in 0..h {
                let d = dst_off + i as isize * ds;
                for k in 0..4 {
                    let dd = d + k as isize * 4 * ps;
                    let a = rn4::<D>(src1, s1off + i as isize * s1s + k as isize * 4 * ps);
                    let b = rn4::<D>(src2, s2off + i as isize * s2s + k as isize * 4 * ps);
                    let r = rnd_avg::<D>(a, b);
                    let r = if avg { let cur = rn4::<D>(dst, dd); rnd_avg::<D>(cur, r) } else { r };
                    wn4::<D>(dst, dd, r);
                }
            }
        }
        _ => unreachable!("l2_core: W must be 2/4/8/16"),
    }
}

/// `H264_MC(OPNAME, NAME, SIZE)` / `H264_FPEL`: the 16 qpel modes for one
/// block size.  `MODE` is the `pixels_tab` index `mx + 4*my`
/// (`mc00`=0, `mc10`=1, ..., `mc33`=15).
///
/// The stack scratch mirrors the C locals: `half`/`halfH`/`halfV`/`halfHV`
/// are `SIZE*SIZE*sizeof(pixel)` bytes, `full` is `SIZE*(SIZE+5)*sizeof(pixel)`
/// bytes with `full_mid = full + SIZE*2*sizeof(pixel)`, and `tmp` is
/// `SIZE*(SIZE+5)*sizeof(pixel)` `pixeltmp` elements (widened to `i32`).
#[inline]
fn mc_core<const D: u32, const SIZE: usize, const MODE: usize>(
    dst: &mut [u8],
    dst_off: isize,
    src: &[u8],
    src_off: isize,
    stride: isize,
    avg: bool,
) {
    let ps = pixel_size(D);
    let sps = (SIZE * ps) as isize;
    let mut half = [0u8; 16 * 16 * 2];
    let mut half2 = [0u8; 16 * 16 * 2];
    let mut full = [0u8; 16 * 21 * 2];
    let mut tmp = [0i32; 16 * 21 * 2];
    let half = &mut half[..SIZE * SIZE * ps];
    let half2 = &mut half2[..SIZE * SIZE * ps];
    let full = &mut full[..SIZE * (SIZE + 5) * ps];
    let tmp = &mut tmp[..SIZE * (SIZE + 5) * ps];
    let full_mid = (SIZE * 2 * ps) as isize;
    let pix = ps as isize;
    match MODE {
        0 => pixels_core::<D, SIZE>(dst, dst_off, src, src_off, stride, SIZE, avg),
        1 => {
            // mc10
            h_lowpass_core::<D>(half, 0, src, src_off, sps, stride, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, src, src_off, half, 0, stride, stride, sps, SIZE, avg);
        }
        2 => {
            // mc20
            h_lowpass_core::<D>(dst, dst_off, src, src_off, stride, stride, SIZE, avg);
        }
        3 => {
            // mc30
            h_lowpass_core::<D>(half, 0, src, src_off, sps, stride, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, src, src_off + pix, half, 0, stride, stride, sps, SIZE, avg);
        }
        4 => {
            // mc01
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(half, 0, full, full_mid, sps, sps, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, full, full_mid, half, 0, stride, sps, sps, SIZE, avg);
        }
        5 => {
            // mc11
            h_lowpass_core::<D>(half, 0, src, src_off, sps, stride, SIZE, false);
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(half2, 0, full, full_mid, sps, sps, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, half, 0, half2, 0, stride, sps, sps, SIZE, avg);
        }
        6 => {
            // mc21
            h_lowpass_core::<D>(half, 0, src, src_off, sps, stride, SIZE, false);
            hv_lowpass_core::<D>(half2, 0, tmp, 0, src, src_off, sps, sps, stride, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, half, 0, half2, 0, stride, sps, sps, SIZE, avg);
        }
        7 => {
            // mc31
            h_lowpass_core::<D>(half, 0, src, src_off, sps, stride, SIZE, false);
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride + pix, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(half2, 0, full, full_mid, sps, sps, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, half, 0, half2, 0, stride, sps, sps, SIZE, avg);
        }
        8 => {
            // mc02
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(dst, dst_off, full, full_mid, stride, sps, SIZE, avg);
        }
        9 => {
            // mc12
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(half, 0, full, full_mid, sps, sps, SIZE, false);
            hv_lowpass_core::<D>(half2, 0, tmp, 0, src, src_off, sps, sps, stride, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, half, 0, half2, 0, stride, sps, sps, SIZE, avg);
        }
        10 => {
            // mc22
            hv_lowpass_core::<D>(dst, dst_off, tmp, 0, src, src_off, stride, sps, stride, SIZE, avg);
        }
        11 => {
            // mc32
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride + pix, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(half, 0, full, full_mid, sps, sps, SIZE, false);
            hv_lowpass_core::<D>(half2, 0, tmp, 0, src, src_off, sps, sps, stride, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, half, 0, half2, 0, stride, sps, sps, SIZE, avg);
        }
        12 => {
            // mc03
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(half, 0, full, full_mid, sps, sps, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, full, full_mid + sps, half, 0, stride, sps, sps, SIZE, avg);
        }
        13 => {
            // mc13
            h_lowpass_core::<D>(half, 0, src, src_off + stride, sps, stride, SIZE, false);
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(half2, 0, full, full_mid, sps, sps, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, half, 0, half2, 0, stride, sps, sps, SIZE, avg);
        }
        14 => {
            // mc23
            h_lowpass_core::<D>(half, 0, src, src_off + stride, sps, stride, SIZE, false);
            hv_lowpass_core::<D>(half2, 0, tmp, 0, src, src_off, sps, sps, stride, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, half, 0, half2, 0, stride, sps, sps, SIZE, avg);
        }
        15 => {
            // mc33
            h_lowpass_core::<D>(half, 0, src, src_off + stride, sps, stride, SIZE, false);
            copy_block_core::<D>(full, 0, src, src_off - 2 * stride + pix, sps, stride, SIZE + 5, SIZE);
            v_lowpass_core::<D>(half2, 0, full, full_mid, sps, sps, SIZE, false);
            l2_core::<D, SIZE>(dst, dst_off, half, 0, half2, 0, stride, sps, sps, SIZE, avg);
        }
        _ => unreachable!("mc_core: MODE must be 0..=15"),
    }
}

// ----------------------------------------------------------------------
// Public per-depth functions (the C template's macro expansion).
// ----------------------------------------------------------------------

/// `FUNC(copy_blockN)`: `pub fn copy_blockN_D(dst, src, dstStride, srcStride, h)`.
macro_rules! def_copy_block {
    ($name:ident, $d:literal, $w:literal) => {
        #[doc = concat!(
            "C `copy_block", stringify!($w), "_", stringify!($d),
            "` (`FUNC(copy_block", stringify!($w), "`)`: copy ", stringify!($w),
            " pixels x `h` rows. BIT_DEPTH ", stringify!($d), "."
        )]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            src: &[u8],
            src_off: usize,
            dst_stride: isize,
            src_stride: isize,
            h: usize,
        ) {
            copy_block_core::<$d>(
                dst, dst_off as isize, src, src_off as isize, dst_stride, src_stride, h, $w,
            );
        }
    };
}

/// `FUNC(OPNAME ## h264_qpelSIZE_h_lowpass)` / `..._v_lowpass`.
macro_rules! def_lowpass {
    ($name:ident, $d:literal, $size:literal, $core:ident, $avg:expr) => {
        #[doc = concat!(
            "C `", stringify!($name), "` (`H264_LOWPASS`, BIT_DEPTH ",
            stringify!($d), ", size ", stringify!($size), ")."
        )]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            src: &[u8],
            src_off: usize,
            dst_stride: isize,
            src_stride: isize,
        ) {
            $core::<$d>(
                dst, dst_off as isize, src, src_off as isize, dst_stride, src_stride, $size, $avg,
            );
        }
    };
}

/// `FUNC(OPNAME ## h264_qpelSIZE_hv_lowpass)`.  `tmp` is `&mut [i32]`
/// (one slot per C `pixeltmp` element; `tmp_stride` in elements).
macro_rules! def_hv_lowpass {
    ($name:ident, $d:literal, $size:literal, $avg:expr) => {
        #[doc = concat!(
            "C `", stringify!($name), "` (`H264_LOWPASS`, hv 6-tap, BIT_DEPTH ",
            stringify!($d), ", size ", stringify!($size), ").  `tmp` holds one `i32` per C `pixeltmp` element."
        )]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            tmp: &mut [i32],
            tmp_off: usize,
            src: &[u8],
            src_off: usize,
            dst_stride: isize,
            tmp_stride: isize,
            src_stride: isize,
        ) {
            hv_lowpass_core::<$d>(
                dst, dst_off as isize, tmp, tmp_off as isize, src, src_off as isize,
                dst_stride, tmp_stride, src_stride, $size, $avg,
            );
        }
    };
}

/// `FUNCC(OPNAME ## NAME ## _qpel ## SIZE ## _mcXY)`.
macro_rules! def_mc {
    ($name:ident, $d:literal, $size:literal, $mode:literal, $avg:expr) => {
        #[doc = concat!(
            "C `", stringify!($name), "` (`H264_MC`, mode ", stringify!($mode),
            ", BIT_DEPTH ", stringify!($d), ", size ", stringify!($size), ")."
        )]
        pub fn $name(dst: &mut [u8], dst_off: usize, src: &[u8], src_off: usize, stride: isize) {
            mc_core::<$d, $size, $mode>(dst, dst_off as isize, src, src_off as isize, stride, $avg);
        }
    };
}

/// `FUNCC(OPNAME ## _pixelsN)` (`pel_template.c`).
macro_rules! def_pel {
    ($name:ident, $d:literal, $w:literal, $avg:expr) => {
        #[doc = concat!(
            "C `", stringify!($name), "` (`DEF_PEL`, ", stringify!($w),
            " pixels, BIT_DEPTH ", stringify!($d), ")."
        )]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            src: &[u8],
            src_off: usize,
            stride: isize,
            h: usize,
        ) {
            pixels_core::<$d, $w>(dst, dst_off as isize, src, src_off as isize, stride, h, $avg);
        }
    };
}

/// `FUNC(OPNAME ## _pixelsN_l2)` (`hpel_template.c`).
macro_rules! def_l2 {
    ($name:ident, $d:literal, $w:literal, $avg:expr) => {
        #[doc = concat!(
            "C `", stringify!($name), "` (`DEF_HPEL`, ", stringify!($w),
            " pixels, BIT_DEPTH ", stringify!($d), ")."
        )]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            src1: &[u8],
            s1off: usize,
            src2: &[u8],
            s2off: usize,
            ds: isize,
            s1s: isize,
            s2s: isize,
            h: usize,
        ) {
            l2_core::<$d, $w>(
                dst, dst_off as isize, src1, s1off as isize, src2, s2off as isize,
                ds, s1s, s2s, h, $avg,
            );
        }
    };
}

def_copy_block!(copy_block2_8, 8, 2);
def_copy_block!(copy_block4_8, 8, 4);
def_copy_block!(copy_block8_8, 8, 8);
def_copy_block!(copy_block16_8, 8, 16);
def_lowpass!(put_h264_qpel4_h_lowpass_8, 8, 4, h_lowpass_core, false);
def_lowpass!(put_h264_qpel8_h_lowpass_8, 8, 8, h_lowpass_core, false);
def_lowpass!(put_h264_qpel16_h_lowpass_8, 8, 16, h_lowpass_core, false);
def_lowpass!(put_h264_qpel4_v_lowpass_8, 8, 4, v_lowpass_core, false);
def_lowpass!(put_h264_qpel8_v_lowpass_8, 8, 8, v_lowpass_core, false);
def_lowpass!(put_h264_qpel16_v_lowpass_8, 8, 16, v_lowpass_core, false);
def_hv_lowpass!(put_h264_qpel4_hv_lowpass_8, 8, 4, false);
def_hv_lowpass!(put_h264_qpel8_hv_lowpass_8, 8, 8, false);
def_hv_lowpass!(put_h264_qpel16_hv_lowpass_8, 8, 16, false);
def_lowpass!(avg_h264_qpel4_h_lowpass_8, 8, 4, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_h_lowpass_8, 8, 8, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_h_lowpass_8, 8, 16, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel4_v_lowpass_8, 8, 4, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_v_lowpass_8, 8, 8, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_v_lowpass_8, 8, 16, v_lowpass_core, true);
def_hv_lowpass!(avg_h264_qpel4_hv_lowpass_8, 8, 4, true);
def_hv_lowpass!(avg_h264_qpel8_hv_lowpass_8, 8, 8, true);
def_hv_lowpass!(avg_h264_qpel16_hv_lowpass_8, 8, 16, true);
def_mc!(put_h264_qpel4_mc10_8_c, 8, 4, 1, false);
def_mc!(put_h264_qpel4_mc20_8_c, 8, 4, 2, false);
def_mc!(put_h264_qpel4_mc30_8_c, 8, 4, 3, false);
def_mc!(put_h264_qpel4_mc01_8_c, 8, 4, 4, false);
def_mc!(put_h264_qpel4_mc11_8_c, 8, 4, 5, false);
def_mc!(put_h264_qpel4_mc21_8_c, 8, 4, 6, false);
def_mc!(put_h264_qpel4_mc31_8_c, 8, 4, 7, false);
def_mc!(put_h264_qpel4_mc02_8_c, 8, 4, 8, false);
def_mc!(put_h264_qpel4_mc12_8_c, 8, 4, 9, false);
def_mc!(put_h264_qpel4_mc22_8_c, 8, 4, 10, false);
def_mc!(put_h264_qpel4_mc32_8_c, 8, 4, 11, false);
def_mc!(put_h264_qpel4_mc03_8_c, 8, 4, 12, false);
def_mc!(put_h264_qpel4_mc13_8_c, 8, 4, 13, false);
def_mc!(put_h264_qpel4_mc23_8_c, 8, 4, 14, false);
def_mc!(put_h264_qpel4_mc33_8_c, 8, 4, 15, false);
def_mc!(put_h264_qpel8_mc10_8_c, 8, 8, 1, false);
def_mc!(put_h264_qpel8_mc20_8_c, 8, 8, 2, false);
def_mc!(put_h264_qpel8_mc30_8_c, 8, 8, 3, false);
def_mc!(put_h264_qpel8_mc01_8_c, 8, 8, 4, false);
def_mc!(put_h264_qpel8_mc11_8_c, 8, 8, 5, false);
def_mc!(put_h264_qpel8_mc21_8_c, 8, 8, 6, false);
def_mc!(put_h264_qpel8_mc31_8_c, 8, 8, 7, false);
def_mc!(put_h264_qpel8_mc02_8_c, 8, 8, 8, false);
def_mc!(put_h264_qpel8_mc12_8_c, 8, 8, 9, false);
def_mc!(put_h264_qpel8_mc22_8_c, 8, 8, 10, false);
def_mc!(put_h264_qpel8_mc32_8_c, 8, 8, 11, false);
def_mc!(put_h264_qpel8_mc03_8_c, 8, 8, 12, false);
def_mc!(put_h264_qpel8_mc13_8_c, 8, 8, 13, false);
def_mc!(put_h264_qpel8_mc23_8_c, 8, 8, 14, false);
def_mc!(put_h264_qpel8_mc33_8_c, 8, 8, 15, false);
def_mc!(put_h264_qpel16_mc10_8_c, 8, 16, 1, false);
def_mc!(put_h264_qpel16_mc20_8_c, 8, 16, 2, false);
def_mc!(put_h264_qpel16_mc30_8_c, 8, 16, 3, false);
def_mc!(put_h264_qpel16_mc01_8_c, 8, 16, 4, false);
def_mc!(put_h264_qpel16_mc11_8_c, 8, 16, 5, false);
def_mc!(put_h264_qpel16_mc21_8_c, 8, 16, 6, false);
def_mc!(put_h264_qpel16_mc31_8_c, 8, 16, 7, false);
def_mc!(put_h264_qpel16_mc02_8_c, 8, 16, 8, false);
def_mc!(put_h264_qpel16_mc12_8_c, 8, 16, 9, false);
def_mc!(put_h264_qpel16_mc22_8_c, 8, 16, 10, false);
def_mc!(put_h264_qpel16_mc32_8_c, 8, 16, 11, false);
def_mc!(put_h264_qpel16_mc03_8_c, 8, 16, 12, false);
def_mc!(put_h264_qpel16_mc13_8_c, 8, 16, 13, false);
def_mc!(put_h264_qpel16_mc23_8_c, 8, 16, 14, false);
def_mc!(put_h264_qpel16_mc33_8_c, 8, 16, 15, false);
def_mc!(avg_h264_qpel4_mc10_8_c, 8, 4, 1, true);
def_mc!(avg_h264_qpel4_mc20_8_c, 8, 4, 2, true);
def_mc!(avg_h264_qpel4_mc30_8_c, 8, 4, 3, true);
def_mc!(avg_h264_qpel4_mc01_8_c, 8, 4, 4, true);
def_mc!(avg_h264_qpel4_mc11_8_c, 8, 4, 5, true);
def_mc!(avg_h264_qpel4_mc21_8_c, 8, 4, 6, true);
def_mc!(avg_h264_qpel4_mc31_8_c, 8, 4, 7, true);
def_mc!(avg_h264_qpel4_mc02_8_c, 8, 4, 8, true);
def_mc!(avg_h264_qpel4_mc12_8_c, 8, 4, 9, true);
def_mc!(avg_h264_qpel4_mc22_8_c, 8, 4, 10, true);
def_mc!(avg_h264_qpel4_mc32_8_c, 8, 4, 11, true);
def_mc!(avg_h264_qpel4_mc03_8_c, 8, 4, 12, true);
def_mc!(avg_h264_qpel4_mc13_8_c, 8, 4, 13, true);
def_mc!(avg_h264_qpel4_mc23_8_c, 8, 4, 14, true);
def_mc!(avg_h264_qpel4_mc33_8_c, 8, 4, 15, true);
def_mc!(avg_h264_qpel8_mc10_8_c, 8, 8, 1, true);
def_mc!(avg_h264_qpel8_mc20_8_c, 8, 8, 2, true);
def_mc!(avg_h264_qpel8_mc30_8_c, 8, 8, 3, true);
def_mc!(avg_h264_qpel8_mc01_8_c, 8, 8, 4, true);
def_mc!(avg_h264_qpel8_mc11_8_c, 8, 8, 5, true);
def_mc!(avg_h264_qpel8_mc21_8_c, 8, 8, 6, true);
def_mc!(avg_h264_qpel8_mc31_8_c, 8, 8, 7, true);
def_mc!(avg_h264_qpel8_mc02_8_c, 8, 8, 8, true);
def_mc!(avg_h264_qpel8_mc12_8_c, 8, 8, 9, true);
def_mc!(avg_h264_qpel8_mc22_8_c, 8, 8, 10, true);
def_mc!(avg_h264_qpel8_mc32_8_c, 8, 8, 11, true);
def_mc!(avg_h264_qpel8_mc03_8_c, 8, 8, 12, true);
def_mc!(avg_h264_qpel8_mc13_8_c, 8, 8, 13, true);
def_mc!(avg_h264_qpel8_mc23_8_c, 8, 8, 14, true);
def_mc!(avg_h264_qpel8_mc33_8_c, 8, 8, 15, true);
def_mc!(avg_h264_qpel16_mc10_8_c, 8, 16, 1, true);
def_mc!(avg_h264_qpel16_mc20_8_c, 8, 16, 2, true);
def_mc!(avg_h264_qpel16_mc30_8_c, 8, 16, 3, true);
def_mc!(avg_h264_qpel16_mc01_8_c, 8, 16, 4, true);
def_mc!(avg_h264_qpel16_mc11_8_c, 8, 16, 5, true);
def_mc!(avg_h264_qpel16_mc21_8_c, 8, 16, 6, true);
def_mc!(avg_h264_qpel16_mc31_8_c, 8, 16, 7, true);
def_mc!(avg_h264_qpel16_mc02_8_c, 8, 16, 8, true);
def_mc!(avg_h264_qpel16_mc12_8_c, 8, 16, 9, true);
def_mc!(avg_h264_qpel16_mc22_8_c, 8, 16, 10, true);
def_mc!(avg_h264_qpel16_mc32_8_c, 8, 16, 11, true);
def_mc!(avg_h264_qpel16_mc03_8_c, 8, 16, 12, true);
def_mc!(avg_h264_qpel16_mc13_8_c, 8, 16, 13, true);
def_mc!(avg_h264_qpel16_mc23_8_c, 8, 16, 14, true);
def_mc!(avg_h264_qpel16_mc33_8_c, 8, 16, 15, true);
def_pel!(put_pixels2_8_c, 8, 2, false);
def_l2!(put_pixels2_l2_8, 8, 2, false);
def_pel!(put_pixels4_8_c, 8, 4, false);
def_l2!(put_pixels4_l2_8, 8, 4, false);
def_pel!(put_pixels8_8_c, 8, 8, false);
def_l2!(put_pixels8_l2_8, 8, 8, false);
def_pel!(put_pixels16_8_c, 8, 16, false);
def_l2!(put_pixels16_l2_8, 8, 16, false);
def_pel!(avg_pixels2_8_c, 8, 2, true);
def_l2!(avg_pixels2_l2_8, 8, 2, true);
def_pel!(avg_pixels4_8_c, 8, 4, true);
def_l2!(avg_pixels4_l2_8, 8, 4, true);
def_pel!(avg_pixels8_8_c, 8, 8, true);
def_l2!(avg_pixels8_l2_8, 8, 8, true);
def_pel!(avg_pixels16_8_c, 8, 16, true);
def_l2!(avg_pixels16_l2_8, 8, 16, true);
def_copy_block!(copy_block2_9, 9, 2);
def_copy_block!(copy_block4_9, 9, 4);
def_copy_block!(copy_block8_9, 9, 8);
def_copy_block!(copy_block16_9, 9, 16);
def_lowpass!(put_h264_qpel4_h_lowpass_9, 9, 4, h_lowpass_core, false);
def_lowpass!(put_h264_qpel8_h_lowpass_9, 9, 8, h_lowpass_core, false);
def_lowpass!(put_h264_qpel16_h_lowpass_9, 9, 16, h_lowpass_core, false);
def_lowpass!(put_h264_qpel4_v_lowpass_9, 9, 4, v_lowpass_core, false);
def_lowpass!(put_h264_qpel8_v_lowpass_9, 9, 8, v_lowpass_core, false);
def_lowpass!(put_h264_qpel16_v_lowpass_9, 9, 16, v_lowpass_core, false);
def_hv_lowpass!(put_h264_qpel4_hv_lowpass_9, 9, 4, false);
def_hv_lowpass!(put_h264_qpel8_hv_lowpass_9, 9, 8, false);
def_hv_lowpass!(put_h264_qpel16_hv_lowpass_9, 9, 16, false);
def_lowpass!(avg_h264_qpel4_h_lowpass_9, 9, 4, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_h_lowpass_9, 9, 8, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_h_lowpass_9, 9, 16, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel4_v_lowpass_9, 9, 4, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_v_lowpass_9, 9, 8, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_v_lowpass_9, 9, 16, v_lowpass_core, true);
def_hv_lowpass!(avg_h264_qpel4_hv_lowpass_9, 9, 4, true);
def_hv_lowpass!(avg_h264_qpel8_hv_lowpass_9, 9, 8, true);
def_hv_lowpass!(avg_h264_qpel16_hv_lowpass_9, 9, 16, true);
def_mc!(put_h264_qpel4_mc10_9_c, 9, 4, 1, false);
def_mc!(put_h264_qpel4_mc20_9_c, 9, 4, 2, false);
def_mc!(put_h264_qpel4_mc30_9_c, 9, 4, 3, false);
def_mc!(put_h264_qpel4_mc01_9_c, 9, 4, 4, false);
def_mc!(put_h264_qpel4_mc11_9_c, 9, 4, 5, false);
def_mc!(put_h264_qpel4_mc21_9_c, 9, 4, 6, false);
def_mc!(put_h264_qpel4_mc31_9_c, 9, 4, 7, false);
def_mc!(put_h264_qpel4_mc02_9_c, 9, 4, 8, false);
def_mc!(put_h264_qpel4_mc12_9_c, 9, 4, 9, false);
def_mc!(put_h264_qpel4_mc22_9_c, 9, 4, 10, false);
def_mc!(put_h264_qpel4_mc32_9_c, 9, 4, 11, false);
def_mc!(put_h264_qpel4_mc03_9_c, 9, 4, 12, false);
def_mc!(put_h264_qpel4_mc13_9_c, 9, 4, 13, false);
def_mc!(put_h264_qpel4_mc23_9_c, 9, 4, 14, false);
def_mc!(put_h264_qpel4_mc33_9_c, 9, 4, 15, false);
def_mc!(put_h264_qpel8_mc10_9_c, 9, 8, 1, false);
def_mc!(put_h264_qpel8_mc20_9_c, 9, 8, 2, false);
def_mc!(put_h264_qpel8_mc30_9_c, 9, 8, 3, false);
def_mc!(put_h264_qpel8_mc01_9_c, 9, 8, 4, false);
def_mc!(put_h264_qpel8_mc11_9_c, 9, 8, 5, false);
def_mc!(put_h264_qpel8_mc21_9_c, 9, 8, 6, false);
def_mc!(put_h264_qpel8_mc31_9_c, 9, 8, 7, false);
def_mc!(put_h264_qpel8_mc02_9_c, 9, 8, 8, false);
def_mc!(put_h264_qpel8_mc12_9_c, 9, 8, 9, false);
def_mc!(put_h264_qpel8_mc22_9_c, 9, 8, 10, false);
def_mc!(put_h264_qpel8_mc32_9_c, 9, 8, 11, false);
def_mc!(put_h264_qpel8_mc03_9_c, 9, 8, 12, false);
def_mc!(put_h264_qpel8_mc13_9_c, 9, 8, 13, false);
def_mc!(put_h264_qpel8_mc23_9_c, 9, 8, 14, false);
def_mc!(put_h264_qpel8_mc33_9_c, 9, 8, 15, false);
def_mc!(put_h264_qpel16_mc10_9_c, 9, 16, 1, false);
def_mc!(put_h264_qpel16_mc20_9_c, 9, 16, 2, false);
def_mc!(put_h264_qpel16_mc30_9_c, 9, 16, 3, false);
def_mc!(put_h264_qpel16_mc01_9_c, 9, 16, 4, false);
def_mc!(put_h264_qpel16_mc11_9_c, 9, 16, 5, false);
def_mc!(put_h264_qpel16_mc21_9_c, 9, 16, 6, false);
def_mc!(put_h264_qpel16_mc31_9_c, 9, 16, 7, false);
def_mc!(put_h264_qpel16_mc02_9_c, 9, 16, 8, false);
def_mc!(put_h264_qpel16_mc12_9_c, 9, 16, 9, false);
def_mc!(put_h264_qpel16_mc22_9_c, 9, 16, 10, false);
def_mc!(put_h264_qpel16_mc32_9_c, 9, 16, 11, false);
def_mc!(put_h264_qpel16_mc03_9_c, 9, 16, 12, false);
def_mc!(put_h264_qpel16_mc13_9_c, 9, 16, 13, false);
def_mc!(put_h264_qpel16_mc23_9_c, 9, 16, 14, false);
def_mc!(put_h264_qpel16_mc33_9_c, 9, 16, 15, false);
def_mc!(avg_h264_qpel4_mc10_9_c, 9, 4, 1, true);
def_mc!(avg_h264_qpel4_mc20_9_c, 9, 4, 2, true);
def_mc!(avg_h264_qpel4_mc30_9_c, 9, 4, 3, true);
def_mc!(avg_h264_qpel4_mc01_9_c, 9, 4, 4, true);
def_mc!(avg_h264_qpel4_mc11_9_c, 9, 4, 5, true);
def_mc!(avg_h264_qpel4_mc21_9_c, 9, 4, 6, true);
def_mc!(avg_h264_qpel4_mc31_9_c, 9, 4, 7, true);
def_mc!(avg_h264_qpel4_mc02_9_c, 9, 4, 8, true);
def_mc!(avg_h264_qpel4_mc12_9_c, 9, 4, 9, true);
def_mc!(avg_h264_qpel4_mc22_9_c, 9, 4, 10, true);
def_mc!(avg_h264_qpel4_mc32_9_c, 9, 4, 11, true);
def_mc!(avg_h264_qpel4_mc03_9_c, 9, 4, 12, true);
def_mc!(avg_h264_qpel4_mc13_9_c, 9, 4, 13, true);
def_mc!(avg_h264_qpel4_mc23_9_c, 9, 4, 14, true);
def_mc!(avg_h264_qpel4_mc33_9_c, 9, 4, 15, true);
def_mc!(avg_h264_qpel8_mc10_9_c, 9, 8, 1, true);
def_mc!(avg_h264_qpel8_mc20_9_c, 9, 8, 2, true);
def_mc!(avg_h264_qpel8_mc30_9_c, 9, 8, 3, true);
def_mc!(avg_h264_qpel8_mc01_9_c, 9, 8, 4, true);
def_mc!(avg_h264_qpel8_mc11_9_c, 9, 8, 5, true);
def_mc!(avg_h264_qpel8_mc21_9_c, 9, 8, 6, true);
def_mc!(avg_h264_qpel8_mc31_9_c, 9, 8, 7, true);
def_mc!(avg_h264_qpel8_mc02_9_c, 9, 8, 8, true);
def_mc!(avg_h264_qpel8_mc12_9_c, 9, 8, 9, true);
def_mc!(avg_h264_qpel8_mc22_9_c, 9, 8, 10, true);
def_mc!(avg_h264_qpel8_mc32_9_c, 9, 8, 11, true);
def_mc!(avg_h264_qpel8_mc03_9_c, 9, 8, 12, true);
def_mc!(avg_h264_qpel8_mc13_9_c, 9, 8, 13, true);
def_mc!(avg_h264_qpel8_mc23_9_c, 9, 8, 14, true);
def_mc!(avg_h264_qpel8_mc33_9_c, 9, 8, 15, true);
def_mc!(avg_h264_qpel16_mc10_9_c, 9, 16, 1, true);
def_mc!(avg_h264_qpel16_mc20_9_c, 9, 16, 2, true);
def_mc!(avg_h264_qpel16_mc30_9_c, 9, 16, 3, true);
def_mc!(avg_h264_qpel16_mc01_9_c, 9, 16, 4, true);
def_mc!(avg_h264_qpel16_mc11_9_c, 9, 16, 5, true);
def_mc!(avg_h264_qpel16_mc21_9_c, 9, 16, 6, true);
def_mc!(avg_h264_qpel16_mc31_9_c, 9, 16, 7, true);
def_mc!(avg_h264_qpel16_mc02_9_c, 9, 16, 8, true);
def_mc!(avg_h264_qpel16_mc12_9_c, 9, 16, 9, true);
def_mc!(avg_h264_qpel16_mc22_9_c, 9, 16, 10, true);
def_mc!(avg_h264_qpel16_mc32_9_c, 9, 16, 11, true);
def_mc!(avg_h264_qpel16_mc03_9_c, 9, 16, 12, true);
def_mc!(avg_h264_qpel16_mc13_9_c, 9, 16, 13, true);
def_mc!(avg_h264_qpel16_mc23_9_c, 9, 16, 14, true);
def_mc!(avg_h264_qpel16_mc33_9_c, 9, 16, 15, true);
def_pel!(put_pixels2_9_c, 9, 2, false);
def_l2!(put_pixels2_l2_9, 9, 2, false);
def_pel!(put_pixels4_9_c, 9, 4, false);
def_l2!(put_pixels4_l2_9, 9, 4, false);
def_pel!(put_pixels8_9_c, 9, 8, false);
def_l2!(put_pixels8_l2_9, 9, 8, false);
def_pel!(put_pixels16_9_c, 9, 16, false);
def_l2!(put_pixels16_l2_9, 9, 16, false);
def_pel!(avg_pixels2_9_c, 9, 2, true);
def_l2!(avg_pixels2_l2_9, 9, 2, true);
def_pel!(avg_pixels4_9_c, 9, 4, true);
def_l2!(avg_pixels4_l2_9, 9, 4, true);
def_pel!(avg_pixels8_9_c, 9, 8, true);
def_l2!(avg_pixels8_l2_9, 9, 8, true);
def_pel!(avg_pixels16_9_c, 9, 16, true);
def_l2!(avg_pixels16_l2_9, 9, 16, true);
def_copy_block!(copy_block2_10, 10, 2);
def_copy_block!(copy_block4_10, 10, 4);
def_copy_block!(copy_block8_10, 10, 8);
def_copy_block!(copy_block16_10, 10, 16);
def_lowpass!(put_h264_qpel4_h_lowpass_10, 10, 4, h_lowpass_core, false);
def_lowpass!(put_h264_qpel8_h_lowpass_10, 10, 8, h_lowpass_core, false);
def_lowpass!(put_h264_qpel16_h_lowpass_10, 10, 16, h_lowpass_core, false);
def_lowpass!(put_h264_qpel4_v_lowpass_10, 10, 4, v_lowpass_core, false);
def_lowpass!(put_h264_qpel8_v_lowpass_10, 10, 8, v_lowpass_core, false);
def_lowpass!(put_h264_qpel16_v_lowpass_10, 10, 16, v_lowpass_core, false);
def_hv_lowpass!(put_h264_qpel4_hv_lowpass_10, 10, 4, false);
def_hv_lowpass!(put_h264_qpel8_hv_lowpass_10, 10, 8, false);
def_hv_lowpass!(put_h264_qpel16_hv_lowpass_10, 10, 16, false);
def_lowpass!(avg_h264_qpel4_h_lowpass_10, 10, 4, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_h_lowpass_10, 10, 8, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_h_lowpass_10, 10, 16, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel4_v_lowpass_10, 10, 4, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_v_lowpass_10, 10, 8, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_v_lowpass_10, 10, 16, v_lowpass_core, true);
def_hv_lowpass!(avg_h264_qpel4_hv_lowpass_10, 10, 4, true);
def_hv_lowpass!(avg_h264_qpel8_hv_lowpass_10, 10, 8, true);
def_hv_lowpass!(avg_h264_qpel16_hv_lowpass_10, 10, 16, true);
def_mc!(put_h264_qpel4_mc10_10_c, 10, 4, 1, false);
def_mc!(put_h264_qpel4_mc20_10_c, 10, 4, 2, false);
def_mc!(put_h264_qpel4_mc30_10_c, 10, 4, 3, false);
def_mc!(put_h264_qpel4_mc01_10_c, 10, 4, 4, false);
def_mc!(put_h264_qpel4_mc11_10_c, 10, 4, 5, false);
def_mc!(put_h264_qpel4_mc21_10_c, 10, 4, 6, false);
def_mc!(put_h264_qpel4_mc31_10_c, 10, 4, 7, false);
def_mc!(put_h264_qpel4_mc02_10_c, 10, 4, 8, false);
def_mc!(put_h264_qpel4_mc12_10_c, 10, 4, 9, false);
def_mc!(put_h264_qpel4_mc22_10_c, 10, 4, 10, false);
def_mc!(put_h264_qpel4_mc32_10_c, 10, 4, 11, false);
def_mc!(put_h264_qpel4_mc03_10_c, 10, 4, 12, false);
def_mc!(put_h264_qpel4_mc13_10_c, 10, 4, 13, false);
def_mc!(put_h264_qpel4_mc23_10_c, 10, 4, 14, false);
def_mc!(put_h264_qpel4_mc33_10_c, 10, 4, 15, false);
def_mc!(put_h264_qpel8_mc10_10_c, 10, 8, 1, false);
def_mc!(put_h264_qpel8_mc20_10_c, 10, 8, 2, false);
def_mc!(put_h264_qpel8_mc30_10_c, 10, 8, 3, false);
def_mc!(put_h264_qpel8_mc01_10_c, 10, 8, 4, false);
def_mc!(put_h264_qpel8_mc11_10_c, 10, 8, 5, false);
def_mc!(put_h264_qpel8_mc21_10_c, 10, 8, 6, false);
def_mc!(put_h264_qpel8_mc31_10_c, 10, 8, 7, false);
def_mc!(put_h264_qpel8_mc02_10_c, 10, 8, 8, false);
def_mc!(put_h264_qpel8_mc12_10_c, 10, 8, 9, false);
def_mc!(put_h264_qpel8_mc22_10_c, 10, 8, 10, false);
def_mc!(put_h264_qpel8_mc32_10_c, 10, 8, 11, false);
def_mc!(put_h264_qpel8_mc03_10_c, 10, 8, 12, false);
def_mc!(put_h264_qpel8_mc13_10_c, 10, 8, 13, false);
def_mc!(put_h264_qpel8_mc23_10_c, 10, 8, 14, false);
def_mc!(put_h264_qpel8_mc33_10_c, 10, 8, 15, false);
def_mc!(put_h264_qpel16_mc10_10_c, 10, 16, 1, false);
def_mc!(put_h264_qpel16_mc20_10_c, 10, 16, 2, false);
def_mc!(put_h264_qpel16_mc30_10_c, 10, 16, 3, false);
def_mc!(put_h264_qpel16_mc01_10_c, 10, 16, 4, false);
def_mc!(put_h264_qpel16_mc11_10_c, 10, 16, 5, false);
def_mc!(put_h264_qpel16_mc21_10_c, 10, 16, 6, false);
def_mc!(put_h264_qpel16_mc31_10_c, 10, 16, 7, false);
def_mc!(put_h264_qpel16_mc02_10_c, 10, 16, 8, false);
def_mc!(put_h264_qpel16_mc12_10_c, 10, 16, 9, false);
def_mc!(put_h264_qpel16_mc22_10_c, 10, 16, 10, false);
def_mc!(put_h264_qpel16_mc32_10_c, 10, 16, 11, false);
def_mc!(put_h264_qpel16_mc03_10_c, 10, 16, 12, false);
def_mc!(put_h264_qpel16_mc13_10_c, 10, 16, 13, false);
def_mc!(put_h264_qpel16_mc23_10_c, 10, 16, 14, false);
def_mc!(put_h264_qpel16_mc33_10_c, 10, 16, 15, false);
def_mc!(avg_h264_qpel4_mc10_10_c, 10, 4, 1, true);
def_mc!(avg_h264_qpel4_mc20_10_c, 10, 4, 2, true);
def_mc!(avg_h264_qpel4_mc30_10_c, 10, 4, 3, true);
def_mc!(avg_h264_qpel4_mc01_10_c, 10, 4, 4, true);
def_mc!(avg_h264_qpel4_mc11_10_c, 10, 4, 5, true);
def_mc!(avg_h264_qpel4_mc21_10_c, 10, 4, 6, true);
def_mc!(avg_h264_qpel4_mc31_10_c, 10, 4, 7, true);
def_mc!(avg_h264_qpel4_mc02_10_c, 10, 4, 8, true);
def_mc!(avg_h264_qpel4_mc12_10_c, 10, 4, 9, true);
def_mc!(avg_h264_qpel4_mc22_10_c, 10, 4, 10, true);
def_mc!(avg_h264_qpel4_mc32_10_c, 10, 4, 11, true);
def_mc!(avg_h264_qpel4_mc03_10_c, 10, 4, 12, true);
def_mc!(avg_h264_qpel4_mc13_10_c, 10, 4, 13, true);
def_mc!(avg_h264_qpel4_mc23_10_c, 10, 4, 14, true);
def_mc!(avg_h264_qpel4_mc33_10_c, 10, 4, 15, true);
def_mc!(avg_h264_qpel8_mc10_10_c, 10, 8, 1, true);
def_mc!(avg_h264_qpel8_mc20_10_c, 10, 8, 2, true);
def_mc!(avg_h264_qpel8_mc30_10_c, 10, 8, 3, true);
def_mc!(avg_h264_qpel8_mc01_10_c, 10, 8, 4, true);
def_mc!(avg_h264_qpel8_mc11_10_c, 10, 8, 5, true);
def_mc!(avg_h264_qpel8_mc21_10_c, 10, 8, 6, true);
def_mc!(avg_h264_qpel8_mc31_10_c, 10, 8, 7, true);
def_mc!(avg_h264_qpel8_mc02_10_c, 10, 8, 8, true);
def_mc!(avg_h264_qpel8_mc12_10_c, 10, 8, 9, true);
def_mc!(avg_h264_qpel8_mc22_10_c, 10, 8, 10, true);
def_mc!(avg_h264_qpel8_mc32_10_c, 10, 8, 11, true);
def_mc!(avg_h264_qpel8_mc03_10_c, 10, 8, 12, true);
def_mc!(avg_h264_qpel8_mc13_10_c, 10, 8, 13, true);
def_mc!(avg_h264_qpel8_mc23_10_c, 10, 8, 14, true);
def_mc!(avg_h264_qpel8_mc33_10_c, 10, 8, 15, true);
def_mc!(avg_h264_qpel16_mc10_10_c, 10, 16, 1, true);
def_mc!(avg_h264_qpel16_mc20_10_c, 10, 16, 2, true);
def_mc!(avg_h264_qpel16_mc30_10_c, 10, 16, 3, true);
def_mc!(avg_h264_qpel16_mc01_10_c, 10, 16, 4, true);
def_mc!(avg_h264_qpel16_mc11_10_c, 10, 16, 5, true);
def_mc!(avg_h264_qpel16_mc21_10_c, 10, 16, 6, true);
def_mc!(avg_h264_qpel16_mc31_10_c, 10, 16, 7, true);
def_mc!(avg_h264_qpel16_mc02_10_c, 10, 16, 8, true);
def_mc!(avg_h264_qpel16_mc12_10_c, 10, 16, 9, true);
def_mc!(avg_h264_qpel16_mc22_10_c, 10, 16, 10, true);
def_mc!(avg_h264_qpel16_mc32_10_c, 10, 16, 11, true);
def_mc!(avg_h264_qpel16_mc03_10_c, 10, 16, 12, true);
def_mc!(avg_h264_qpel16_mc13_10_c, 10, 16, 13, true);
def_mc!(avg_h264_qpel16_mc23_10_c, 10, 16, 14, true);
def_mc!(avg_h264_qpel16_mc33_10_c, 10, 16, 15, true);
def_pel!(put_pixels2_10_c, 10, 2, false);
def_l2!(put_pixels2_l2_10, 10, 2, false);
def_pel!(put_pixels4_10_c, 10, 4, false);
def_l2!(put_pixels4_l2_10, 10, 4, false);
def_pel!(put_pixels8_10_c, 10, 8, false);
def_l2!(put_pixels8_l2_10, 10, 8, false);
def_pel!(put_pixels16_10_c, 10, 16, false);
def_l2!(put_pixels16_l2_10, 10, 16, false);
def_pel!(avg_pixels2_10_c, 10, 2, true);
def_l2!(avg_pixels2_l2_10, 10, 2, true);
def_pel!(avg_pixels4_10_c, 10, 4, true);
def_l2!(avg_pixels4_l2_10, 10, 4, true);
def_pel!(avg_pixels8_10_c, 10, 8, true);
def_l2!(avg_pixels8_l2_10, 10, 8, true);
def_pel!(avg_pixels16_10_c, 10, 16, true);
def_l2!(avg_pixels16_l2_10, 10, 16, true);
def_copy_block!(copy_block2_12, 12, 2);
def_copy_block!(copy_block4_12, 12, 4);
def_copy_block!(copy_block8_12, 12, 8);
def_copy_block!(copy_block16_12, 12, 16);
def_lowpass!(put_h264_qpel4_h_lowpass_12, 12, 4, h_lowpass_core, false);
def_lowpass!(put_h264_qpel8_h_lowpass_12, 12, 8, h_lowpass_core, false);
def_lowpass!(put_h264_qpel16_h_lowpass_12, 12, 16, h_lowpass_core, false);
def_lowpass!(put_h264_qpel4_v_lowpass_12, 12, 4, v_lowpass_core, false);
def_lowpass!(put_h264_qpel8_v_lowpass_12, 12, 8, v_lowpass_core, false);
def_lowpass!(put_h264_qpel16_v_lowpass_12, 12, 16, v_lowpass_core, false);
def_hv_lowpass!(put_h264_qpel4_hv_lowpass_12, 12, 4, false);
def_hv_lowpass!(put_h264_qpel8_hv_lowpass_12, 12, 8, false);
def_hv_lowpass!(put_h264_qpel16_hv_lowpass_12, 12, 16, false);
def_lowpass!(avg_h264_qpel4_h_lowpass_12, 12, 4, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_h_lowpass_12, 12, 8, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_h_lowpass_12, 12, 16, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel4_v_lowpass_12, 12, 4, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_v_lowpass_12, 12, 8, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_v_lowpass_12, 12, 16, v_lowpass_core, true);
def_hv_lowpass!(avg_h264_qpel4_hv_lowpass_12, 12, 4, true);
def_hv_lowpass!(avg_h264_qpel8_hv_lowpass_12, 12, 8, true);
def_hv_lowpass!(avg_h264_qpel16_hv_lowpass_12, 12, 16, true);
def_mc!(put_h264_qpel4_mc10_12_c, 12, 4, 1, false);
def_mc!(put_h264_qpel4_mc20_12_c, 12, 4, 2, false);
def_mc!(put_h264_qpel4_mc30_12_c, 12, 4, 3, false);
def_mc!(put_h264_qpel4_mc01_12_c, 12, 4, 4, false);
def_mc!(put_h264_qpel4_mc11_12_c, 12, 4, 5, false);
def_mc!(put_h264_qpel4_mc21_12_c, 12, 4, 6, false);
def_mc!(put_h264_qpel4_mc31_12_c, 12, 4, 7, false);
def_mc!(put_h264_qpel4_mc02_12_c, 12, 4, 8, false);
def_mc!(put_h264_qpel4_mc12_12_c, 12, 4, 9, false);
def_mc!(put_h264_qpel4_mc22_12_c, 12, 4, 10, false);
def_mc!(put_h264_qpel4_mc32_12_c, 12, 4, 11, false);
def_mc!(put_h264_qpel4_mc03_12_c, 12, 4, 12, false);
def_mc!(put_h264_qpel4_mc13_12_c, 12, 4, 13, false);
def_mc!(put_h264_qpel4_mc23_12_c, 12, 4, 14, false);
def_mc!(put_h264_qpel4_mc33_12_c, 12, 4, 15, false);
def_mc!(put_h264_qpel8_mc10_12_c, 12, 8, 1, false);
def_mc!(put_h264_qpel8_mc20_12_c, 12, 8, 2, false);
def_mc!(put_h264_qpel8_mc30_12_c, 12, 8, 3, false);
def_mc!(put_h264_qpel8_mc01_12_c, 12, 8, 4, false);
def_mc!(put_h264_qpel8_mc11_12_c, 12, 8, 5, false);
def_mc!(put_h264_qpel8_mc21_12_c, 12, 8, 6, false);
def_mc!(put_h264_qpel8_mc31_12_c, 12, 8, 7, false);
def_mc!(put_h264_qpel8_mc02_12_c, 12, 8, 8, false);
def_mc!(put_h264_qpel8_mc12_12_c, 12, 8, 9, false);
def_mc!(put_h264_qpel8_mc22_12_c, 12, 8, 10, false);
def_mc!(put_h264_qpel8_mc32_12_c, 12, 8, 11, false);
def_mc!(put_h264_qpel8_mc03_12_c, 12, 8, 12, false);
def_mc!(put_h264_qpel8_mc13_12_c, 12, 8, 13, false);
def_mc!(put_h264_qpel8_mc23_12_c, 12, 8, 14, false);
def_mc!(put_h264_qpel8_mc33_12_c, 12, 8, 15, false);
def_mc!(put_h264_qpel16_mc10_12_c, 12, 16, 1, false);
def_mc!(put_h264_qpel16_mc20_12_c, 12, 16, 2, false);
def_mc!(put_h264_qpel16_mc30_12_c, 12, 16, 3, false);
def_mc!(put_h264_qpel16_mc01_12_c, 12, 16, 4, false);
def_mc!(put_h264_qpel16_mc11_12_c, 12, 16, 5, false);
def_mc!(put_h264_qpel16_mc21_12_c, 12, 16, 6, false);
def_mc!(put_h264_qpel16_mc31_12_c, 12, 16, 7, false);
def_mc!(put_h264_qpel16_mc02_12_c, 12, 16, 8, false);
def_mc!(put_h264_qpel16_mc12_12_c, 12, 16, 9, false);
def_mc!(put_h264_qpel16_mc22_12_c, 12, 16, 10, false);
def_mc!(put_h264_qpel16_mc32_12_c, 12, 16, 11, false);
def_mc!(put_h264_qpel16_mc03_12_c, 12, 16, 12, false);
def_mc!(put_h264_qpel16_mc13_12_c, 12, 16, 13, false);
def_mc!(put_h264_qpel16_mc23_12_c, 12, 16, 14, false);
def_mc!(put_h264_qpel16_mc33_12_c, 12, 16, 15, false);
def_mc!(avg_h264_qpel4_mc10_12_c, 12, 4, 1, true);
def_mc!(avg_h264_qpel4_mc20_12_c, 12, 4, 2, true);
def_mc!(avg_h264_qpel4_mc30_12_c, 12, 4, 3, true);
def_mc!(avg_h264_qpel4_mc01_12_c, 12, 4, 4, true);
def_mc!(avg_h264_qpel4_mc11_12_c, 12, 4, 5, true);
def_mc!(avg_h264_qpel4_mc21_12_c, 12, 4, 6, true);
def_mc!(avg_h264_qpel4_mc31_12_c, 12, 4, 7, true);
def_mc!(avg_h264_qpel4_mc02_12_c, 12, 4, 8, true);
def_mc!(avg_h264_qpel4_mc12_12_c, 12, 4, 9, true);
def_mc!(avg_h264_qpel4_mc22_12_c, 12, 4, 10, true);
def_mc!(avg_h264_qpel4_mc32_12_c, 12, 4, 11, true);
def_mc!(avg_h264_qpel4_mc03_12_c, 12, 4, 12, true);
def_mc!(avg_h264_qpel4_mc13_12_c, 12, 4, 13, true);
def_mc!(avg_h264_qpel4_mc23_12_c, 12, 4, 14, true);
def_mc!(avg_h264_qpel4_mc33_12_c, 12, 4, 15, true);
def_mc!(avg_h264_qpel8_mc10_12_c, 12, 8, 1, true);
def_mc!(avg_h264_qpel8_mc20_12_c, 12, 8, 2, true);
def_mc!(avg_h264_qpel8_mc30_12_c, 12, 8, 3, true);
def_mc!(avg_h264_qpel8_mc01_12_c, 12, 8, 4, true);
def_mc!(avg_h264_qpel8_mc11_12_c, 12, 8, 5, true);
def_mc!(avg_h264_qpel8_mc21_12_c, 12, 8, 6, true);
def_mc!(avg_h264_qpel8_mc31_12_c, 12, 8, 7, true);
def_mc!(avg_h264_qpel8_mc02_12_c, 12, 8, 8, true);
def_mc!(avg_h264_qpel8_mc12_12_c, 12, 8, 9, true);
def_mc!(avg_h264_qpel8_mc22_12_c, 12, 8, 10, true);
def_mc!(avg_h264_qpel8_mc32_12_c, 12, 8, 11, true);
def_mc!(avg_h264_qpel8_mc03_12_c, 12, 8, 12, true);
def_mc!(avg_h264_qpel8_mc13_12_c, 12, 8, 13, true);
def_mc!(avg_h264_qpel8_mc23_12_c, 12, 8, 14, true);
def_mc!(avg_h264_qpel8_mc33_12_c, 12, 8, 15, true);
def_mc!(avg_h264_qpel16_mc10_12_c, 12, 16, 1, true);
def_mc!(avg_h264_qpel16_mc20_12_c, 12, 16, 2, true);
def_mc!(avg_h264_qpel16_mc30_12_c, 12, 16, 3, true);
def_mc!(avg_h264_qpel16_mc01_12_c, 12, 16, 4, true);
def_mc!(avg_h264_qpel16_mc11_12_c, 12, 16, 5, true);
def_mc!(avg_h264_qpel16_mc21_12_c, 12, 16, 6, true);
def_mc!(avg_h264_qpel16_mc31_12_c, 12, 16, 7, true);
def_mc!(avg_h264_qpel16_mc02_12_c, 12, 16, 8, true);
def_mc!(avg_h264_qpel16_mc12_12_c, 12, 16, 9, true);
def_mc!(avg_h264_qpel16_mc22_12_c, 12, 16, 10, true);
def_mc!(avg_h264_qpel16_mc32_12_c, 12, 16, 11, true);
def_mc!(avg_h264_qpel16_mc03_12_c, 12, 16, 12, true);
def_mc!(avg_h264_qpel16_mc13_12_c, 12, 16, 13, true);
def_mc!(avg_h264_qpel16_mc23_12_c, 12, 16, 14, true);
def_mc!(avg_h264_qpel16_mc33_12_c, 12, 16, 15, true);
def_pel!(put_pixels2_12_c, 12, 2, false);
def_l2!(put_pixels2_l2_12, 12, 2, false);
def_pel!(put_pixels4_12_c, 12, 4, false);
def_l2!(put_pixels4_l2_12, 12, 4, false);
def_pel!(put_pixels8_12_c, 12, 8, false);
def_l2!(put_pixels8_l2_12, 12, 8, false);
def_pel!(put_pixels16_12_c, 12, 16, false);
def_l2!(put_pixels16_l2_12, 12, 16, false);
def_pel!(avg_pixels2_12_c, 12, 2, true);
def_l2!(avg_pixels2_l2_12, 12, 2, true);
def_pel!(avg_pixels4_12_c, 12, 4, true);
def_l2!(avg_pixels4_l2_12, 12, 4, true);
def_pel!(avg_pixels8_12_c, 12, 8, true);
def_l2!(avg_pixels8_l2_12, 12, 8, true);
def_pel!(avg_pixels16_12_c, 12, 16, true);
def_l2!(avg_pixels16_l2_12, 12, 16, true);
def_copy_block!(copy_block2_14, 14, 2);
def_copy_block!(copy_block4_14, 14, 4);
def_copy_block!(copy_block8_14, 14, 8);
def_copy_block!(copy_block16_14, 14, 16);
def_lowpass!(put_h264_qpel4_h_lowpass_14, 14, 4, h_lowpass_core, false);
def_lowpass!(put_h264_qpel8_h_lowpass_14, 14, 8, h_lowpass_core, false);
def_lowpass!(put_h264_qpel16_h_lowpass_14, 14, 16, h_lowpass_core, false);
def_lowpass!(put_h264_qpel4_v_lowpass_14, 14, 4, v_lowpass_core, false);
def_lowpass!(put_h264_qpel8_v_lowpass_14, 14, 8, v_lowpass_core, false);
def_lowpass!(put_h264_qpel16_v_lowpass_14, 14, 16, v_lowpass_core, false);
def_hv_lowpass!(put_h264_qpel4_hv_lowpass_14, 14, 4, false);
def_hv_lowpass!(put_h264_qpel8_hv_lowpass_14, 14, 8, false);
def_hv_lowpass!(put_h264_qpel16_hv_lowpass_14, 14, 16, false);
def_lowpass!(avg_h264_qpel4_h_lowpass_14, 14, 4, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_h_lowpass_14, 14, 8, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_h_lowpass_14, 14, 16, h_lowpass_core, true);
def_lowpass!(avg_h264_qpel4_v_lowpass_14, 14, 4, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel8_v_lowpass_14, 14, 8, v_lowpass_core, true);
def_lowpass!(avg_h264_qpel16_v_lowpass_14, 14, 16, v_lowpass_core, true);
def_hv_lowpass!(avg_h264_qpel4_hv_lowpass_14, 14, 4, true);
def_hv_lowpass!(avg_h264_qpel8_hv_lowpass_14, 14, 8, true);
def_hv_lowpass!(avg_h264_qpel16_hv_lowpass_14, 14, 16, true);
def_mc!(put_h264_qpel4_mc10_14_c, 14, 4, 1, false);
def_mc!(put_h264_qpel4_mc20_14_c, 14, 4, 2, false);
def_mc!(put_h264_qpel4_mc30_14_c, 14, 4, 3, false);
def_mc!(put_h264_qpel4_mc01_14_c, 14, 4, 4, false);
def_mc!(put_h264_qpel4_mc11_14_c, 14, 4, 5, false);
def_mc!(put_h264_qpel4_mc21_14_c, 14, 4, 6, false);
def_mc!(put_h264_qpel4_mc31_14_c, 14, 4, 7, false);
def_mc!(put_h264_qpel4_mc02_14_c, 14, 4, 8, false);
def_mc!(put_h264_qpel4_mc12_14_c, 14, 4, 9, false);
def_mc!(put_h264_qpel4_mc22_14_c, 14, 4, 10, false);
def_mc!(put_h264_qpel4_mc32_14_c, 14, 4, 11, false);
def_mc!(put_h264_qpel4_mc03_14_c, 14, 4, 12, false);
def_mc!(put_h264_qpel4_mc13_14_c, 14, 4, 13, false);
def_mc!(put_h264_qpel4_mc23_14_c, 14, 4, 14, false);
def_mc!(put_h264_qpel4_mc33_14_c, 14, 4, 15, false);
def_mc!(put_h264_qpel8_mc10_14_c, 14, 8, 1, false);
def_mc!(put_h264_qpel8_mc20_14_c, 14, 8, 2, false);
def_mc!(put_h264_qpel8_mc30_14_c, 14, 8, 3, false);
def_mc!(put_h264_qpel8_mc01_14_c, 14, 8, 4, false);
def_mc!(put_h264_qpel8_mc11_14_c, 14, 8, 5, false);
def_mc!(put_h264_qpel8_mc21_14_c, 14, 8, 6, false);
def_mc!(put_h264_qpel8_mc31_14_c, 14, 8, 7, false);
def_mc!(put_h264_qpel8_mc02_14_c, 14, 8, 8, false);
def_mc!(put_h264_qpel8_mc12_14_c, 14, 8, 9, false);
def_mc!(put_h264_qpel8_mc22_14_c, 14, 8, 10, false);
def_mc!(put_h264_qpel8_mc32_14_c, 14, 8, 11, false);
def_mc!(put_h264_qpel8_mc03_14_c, 14, 8, 12, false);
def_mc!(put_h264_qpel8_mc13_14_c, 14, 8, 13, false);
def_mc!(put_h264_qpel8_mc23_14_c, 14, 8, 14, false);
def_mc!(put_h264_qpel8_mc33_14_c, 14, 8, 15, false);
def_mc!(put_h264_qpel16_mc10_14_c, 14, 16, 1, false);
def_mc!(put_h264_qpel16_mc20_14_c, 14, 16, 2, false);
def_mc!(put_h264_qpel16_mc30_14_c, 14, 16, 3, false);
def_mc!(put_h264_qpel16_mc01_14_c, 14, 16, 4, false);
def_mc!(put_h264_qpel16_mc11_14_c, 14, 16, 5, false);
def_mc!(put_h264_qpel16_mc21_14_c, 14, 16, 6, false);
def_mc!(put_h264_qpel16_mc31_14_c, 14, 16, 7, false);
def_mc!(put_h264_qpel16_mc02_14_c, 14, 16, 8, false);
def_mc!(put_h264_qpel16_mc12_14_c, 14, 16, 9, false);
def_mc!(put_h264_qpel16_mc22_14_c, 14, 16, 10, false);
def_mc!(put_h264_qpel16_mc32_14_c, 14, 16, 11, false);
def_mc!(put_h264_qpel16_mc03_14_c, 14, 16, 12, false);
def_mc!(put_h264_qpel16_mc13_14_c, 14, 16, 13, false);
def_mc!(put_h264_qpel16_mc23_14_c, 14, 16, 14, false);
def_mc!(put_h264_qpel16_mc33_14_c, 14, 16, 15, false);
def_mc!(avg_h264_qpel4_mc10_14_c, 14, 4, 1, true);
def_mc!(avg_h264_qpel4_mc20_14_c, 14, 4, 2, true);
def_mc!(avg_h264_qpel4_mc30_14_c, 14, 4, 3, true);
def_mc!(avg_h264_qpel4_mc01_14_c, 14, 4, 4, true);
def_mc!(avg_h264_qpel4_mc11_14_c, 14, 4, 5, true);
def_mc!(avg_h264_qpel4_mc21_14_c, 14, 4, 6, true);
def_mc!(avg_h264_qpel4_mc31_14_c, 14, 4, 7, true);
def_mc!(avg_h264_qpel4_mc02_14_c, 14, 4, 8, true);
def_mc!(avg_h264_qpel4_mc12_14_c, 14, 4, 9, true);
def_mc!(avg_h264_qpel4_mc22_14_c, 14, 4, 10, true);
def_mc!(avg_h264_qpel4_mc32_14_c, 14, 4, 11, true);
def_mc!(avg_h264_qpel4_mc03_14_c, 14, 4, 12, true);
def_mc!(avg_h264_qpel4_mc13_14_c, 14, 4, 13, true);
def_mc!(avg_h264_qpel4_mc23_14_c, 14, 4, 14, true);
def_mc!(avg_h264_qpel4_mc33_14_c, 14, 4, 15, true);
def_mc!(avg_h264_qpel8_mc10_14_c, 14, 8, 1, true);
def_mc!(avg_h264_qpel8_mc20_14_c, 14, 8, 2, true);
def_mc!(avg_h264_qpel8_mc30_14_c, 14, 8, 3, true);
def_mc!(avg_h264_qpel8_mc01_14_c, 14, 8, 4, true);
def_mc!(avg_h264_qpel8_mc11_14_c, 14, 8, 5, true);
def_mc!(avg_h264_qpel8_mc21_14_c, 14, 8, 6, true);
def_mc!(avg_h264_qpel8_mc31_14_c, 14, 8, 7, true);
def_mc!(avg_h264_qpel8_mc02_14_c, 14, 8, 8, true);
def_mc!(avg_h264_qpel8_mc12_14_c, 14, 8, 9, true);
def_mc!(avg_h264_qpel8_mc22_14_c, 14, 8, 10, true);
def_mc!(avg_h264_qpel8_mc32_14_c, 14, 8, 11, true);
def_mc!(avg_h264_qpel8_mc03_14_c, 14, 8, 12, true);
def_mc!(avg_h264_qpel8_mc13_14_c, 14, 8, 13, true);
def_mc!(avg_h264_qpel8_mc23_14_c, 14, 8, 14, true);
def_mc!(avg_h264_qpel8_mc33_14_c, 14, 8, 15, true);
def_mc!(avg_h264_qpel16_mc10_14_c, 14, 16, 1, true);
def_mc!(avg_h264_qpel16_mc20_14_c, 14, 16, 2, true);
def_mc!(avg_h264_qpel16_mc30_14_c, 14, 16, 3, true);
def_mc!(avg_h264_qpel16_mc01_14_c, 14, 16, 4, true);
def_mc!(avg_h264_qpel16_mc11_14_c, 14, 16, 5, true);
def_mc!(avg_h264_qpel16_mc21_14_c, 14, 16, 6, true);
def_mc!(avg_h264_qpel16_mc31_14_c, 14, 16, 7, true);
def_mc!(avg_h264_qpel16_mc02_14_c, 14, 16, 8, true);
def_mc!(avg_h264_qpel16_mc12_14_c, 14, 16, 9, true);
def_mc!(avg_h264_qpel16_mc22_14_c, 14, 16, 10, true);
def_mc!(avg_h264_qpel16_mc32_14_c, 14, 16, 11, true);
def_mc!(avg_h264_qpel16_mc03_14_c, 14, 16, 12, true);
def_mc!(avg_h264_qpel16_mc13_14_c, 14, 16, 13, true);
def_mc!(avg_h264_qpel16_mc23_14_c, 14, 16, 14, true);
def_mc!(avg_h264_qpel16_mc33_14_c, 14, 16, 15, true);
def_pel!(put_pixels2_14_c, 14, 2, false);
def_l2!(put_pixels2_l2_14, 14, 2, false);
def_pel!(put_pixels4_14_c, 14, 4, false);
def_l2!(put_pixels4_l2_14, 14, 4, false);
def_pel!(put_pixels8_14_c, 14, 8, false);
def_l2!(put_pixels8_l2_14, 14, 8, false);
def_pel!(put_pixels16_14_c, 14, 16, false);
def_l2!(put_pixels16_l2_14, 14, 16, false);
def_pel!(avg_pixels2_14_c, 14, 2, true);
def_l2!(avg_pixels2_l2_14, 14, 2, true);
def_pel!(avg_pixels4_14_c, 14, 4, true);
def_l2!(avg_pixels4_l2_14, 14, 4, true);
def_pel!(avg_pixels8_14_c, 14, 8, true);
def_l2!(avg_pixels8_l2_14, 14, 8, true);
def_pel!(avg_pixels16_14_c, 14, 16, true);
def_l2!(avg_pixels16_l2_14, 14, 16, true);
def_mc!(put_h264_qpel4_mc00_8_c, 8, 4, 0, false);
def_mc!(put_h264_qpel4_mc00_16_c, 9, 4, 0, false);
def_mc!(put_h264_qpel8_mc00_8_c, 8, 8, 0, false);
def_mc!(put_h264_qpel8_mc00_16_c, 9, 8, 0, false);
def_mc!(put_h264_qpel16_mc00_8_c, 8, 16, 0, false);
def_mc!(put_h264_qpel16_mc00_16_c, 9, 16, 0, false);
def_mc!(avg_h264_qpel4_mc00_8_c, 8, 4, 0, true);
def_mc!(avg_h264_qpel4_mc00_16_c, 9, 4, 0, true);
def_mc!(avg_h264_qpel8_mc00_8_c, 8, 8, 0, true);
def_mc!(avg_h264_qpel8_mc00_16_c, 9, 8, 0, true);
def_mc!(avg_h264_qpel16_mc00_8_c, 8, 16, 0, true);
def_mc!(avg_h264_qpel16_mc00_16_c, 9, 16, 0, true);


// ----------------------------------------------------------------------
// Public C ABI: H264QpelContext / ff_h264qpel_init (h264qpel.h/.c).
// ----------------------------------------------------------------------

/// `qpel_mc_func` (`qpeldsp.h`):
/// `void (*)(uint8_t *dst, const uint8_t *src, ptrdiff_t stride)`.
/// The Rust form carries the block-origin byte offsets of the slice model.
pub type QpelMcFunc = fn(&mut [u8], usize, &[u8], usize, isize);

/// `H264QpelContext` (`h264qpel.h`):
/// `qpel_mc_func put_h264_qpel_pixels_tab[3][16]` / `avg_...`.
///
/// Index `[size][mode]`: `size` 0 = 16x16, 1 = 8x8, 2 = 4x4; `mode`
/// `mx + 4*my` (`mc00` = 0, `mc10` = 1, ..., `mc33` = 15).
#[derive(Clone, Copy)]
pub struct H264QpelContext {
    pub put_h264_qpel_pixels_tab: [[QpelMcFunc; 16]; 3],
    pub avg_h264_qpel_pixels_tab: [[QpelMcFunc; 16]; 3],
}

/// `ff_h264qpel_init` (`h264qpel.c`): install the C reference kernels.
///
/// Mirrors the upstream table fill exactly: the full-pel (`mc00`) row uses
/// the `_8_c` kernels for `bit_depth <= 8` and the shared `_16_c` kernels
/// otherwise; the fractional-pel rows switch on `bit_depth`
/// (8/9/10/12/14) with the C `default:` case installing the 8-bit table.
pub fn ff_h264qpel_init(c: &mut H264QpelContext, bit_depth: i32) {
    let mut put_tab: [[QpelMcFunc; 16]; 3] = [
        [
            put_h264_qpel16_mc00_8_c,
            put_h264_qpel16_mc10_8_c,
            put_h264_qpel16_mc20_8_c,
            put_h264_qpel16_mc30_8_c,
            put_h264_qpel16_mc01_8_c,
            put_h264_qpel16_mc11_8_c,
            put_h264_qpel16_mc21_8_c,
            put_h264_qpel16_mc31_8_c,
            put_h264_qpel16_mc02_8_c,
            put_h264_qpel16_mc12_8_c,
            put_h264_qpel16_mc22_8_c,
            put_h264_qpel16_mc32_8_c,
            put_h264_qpel16_mc03_8_c,
            put_h264_qpel16_mc13_8_c,
            put_h264_qpel16_mc23_8_c,
            put_h264_qpel16_mc33_8_c,
        ],
        [
            put_h264_qpel8_mc00_8_c,
            put_h264_qpel8_mc10_8_c,
            put_h264_qpel8_mc20_8_c,
            put_h264_qpel8_mc30_8_c,
            put_h264_qpel8_mc01_8_c,
            put_h264_qpel8_mc11_8_c,
            put_h264_qpel8_mc21_8_c,
            put_h264_qpel8_mc31_8_c,
            put_h264_qpel8_mc02_8_c,
            put_h264_qpel8_mc12_8_c,
            put_h264_qpel8_mc22_8_c,
            put_h264_qpel8_mc32_8_c,
            put_h264_qpel8_mc03_8_c,
            put_h264_qpel8_mc13_8_c,
            put_h264_qpel8_mc23_8_c,
            put_h264_qpel8_mc33_8_c,
        ],
        [
            put_h264_qpel4_mc00_8_c,
            put_h264_qpel4_mc10_8_c,
            put_h264_qpel4_mc20_8_c,
            put_h264_qpel4_mc30_8_c,
            put_h264_qpel4_mc01_8_c,
            put_h264_qpel4_mc11_8_c,
            put_h264_qpel4_mc21_8_c,
            put_h264_qpel4_mc31_8_c,
            put_h264_qpel4_mc02_8_c,
            put_h264_qpel4_mc12_8_c,
            put_h264_qpel4_mc22_8_c,
            put_h264_qpel4_mc32_8_c,
            put_h264_qpel4_mc03_8_c,
            put_h264_qpel4_mc13_8_c,
            put_h264_qpel4_mc23_8_c,
            put_h264_qpel4_mc33_8_c,
        ],
    ];
    let mut avg_tab: [[QpelMcFunc; 16]; 3] = [
        [
            avg_h264_qpel16_mc00_8_c,
            avg_h264_qpel16_mc10_8_c,
            avg_h264_qpel16_mc20_8_c,
            avg_h264_qpel16_mc30_8_c,
            avg_h264_qpel16_mc01_8_c,
            avg_h264_qpel16_mc11_8_c,
            avg_h264_qpel16_mc21_8_c,
            avg_h264_qpel16_mc31_8_c,
            avg_h264_qpel16_mc02_8_c,
            avg_h264_qpel16_mc12_8_c,
            avg_h264_qpel16_mc22_8_c,
            avg_h264_qpel16_mc32_8_c,
            avg_h264_qpel16_mc03_8_c,
            avg_h264_qpel16_mc13_8_c,
            avg_h264_qpel16_mc23_8_c,
            avg_h264_qpel16_mc33_8_c,
        ],
        [
            avg_h264_qpel8_mc00_8_c,
            avg_h264_qpel8_mc10_8_c,
            avg_h264_qpel8_mc20_8_c,
            avg_h264_qpel8_mc30_8_c,
            avg_h264_qpel8_mc01_8_c,
            avg_h264_qpel8_mc11_8_c,
            avg_h264_qpel8_mc21_8_c,
            avg_h264_qpel8_mc31_8_c,
            avg_h264_qpel8_mc02_8_c,
            avg_h264_qpel8_mc12_8_c,
            avg_h264_qpel8_mc22_8_c,
            avg_h264_qpel8_mc32_8_c,
            avg_h264_qpel8_mc03_8_c,
            avg_h264_qpel8_mc13_8_c,
            avg_h264_qpel8_mc23_8_c,
            avg_h264_qpel8_mc33_8_c,
        ],
        [
            avg_h264_qpel4_mc00_8_c,
            avg_h264_qpel4_mc10_8_c,
            avg_h264_qpel4_mc20_8_c,
            avg_h264_qpel4_mc30_8_c,
            avg_h264_qpel4_mc01_8_c,
            avg_h264_qpel4_mc11_8_c,
            avg_h264_qpel4_mc21_8_c,
            avg_h264_qpel4_mc31_8_c,
            avg_h264_qpel4_mc02_8_c,
            avg_h264_qpel4_mc12_8_c,
            avg_h264_qpel4_mc22_8_c,
            avg_h264_qpel4_mc32_8_c,
            avg_h264_qpel4_mc03_8_c,
            avg_h264_qpel4_mc13_8_c,
            avg_h264_qpel4_mc23_8_c,
            avg_h264_qpel4_mc33_8_c,
        ],
    ];
    // FPEL: bit_depth > 8 installs the shared _16_c full-pel kernels.
    if bit_depth > 8 {
        put_tab[0][0] = put_h264_qpel16_mc00_16_c;
        put_tab[1][0] = put_h264_qpel8_mc00_16_c;
        put_tab[2][0] = put_h264_qpel4_mc00_16_c;
        avg_tab[0][0] = avg_h264_qpel16_mc00_16_c;
        avg_tab[1][0] = avg_h264_qpel8_mc00_16_c;
        avg_tab[2][0] = avg_h264_qpel4_mc00_16_c;
    }
    // dspfunc2: fractional-pel rows switch on bit_depth (default: 8-bit).
    match bit_depth {
        9 => {
            put_tab[0][1] = put_h264_qpel16_mc10_9_c;
            put_tab[0][2] = put_h264_qpel16_mc20_9_c;
            put_tab[0][3] = put_h264_qpel16_mc30_9_c;
            put_tab[0][4] = put_h264_qpel16_mc01_9_c;
            put_tab[0][5] = put_h264_qpel16_mc11_9_c;
            put_tab[0][6] = put_h264_qpel16_mc21_9_c;
            put_tab[0][7] = put_h264_qpel16_mc31_9_c;
            put_tab[0][8] = put_h264_qpel16_mc02_9_c;
            put_tab[0][9] = put_h264_qpel16_mc12_9_c;
            put_tab[0][10] = put_h264_qpel16_mc22_9_c;
            put_tab[0][11] = put_h264_qpel16_mc32_9_c;
            put_tab[0][12] = put_h264_qpel16_mc03_9_c;
            put_tab[0][13] = put_h264_qpel16_mc13_9_c;
            put_tab[0][14] = put_h264_qpel16_mc23_9_c;
            put_tab[0][15] = put_h264_qpel16_mc33_9_c;
            put_tab[1][1] = put_h264_qpel8_mc10_9_c;
            put_tab[1][2] = put_h264_qpel8_mc20_9_c;
            put_tab[1][3] = put_h264_qpel8_mc30_9_c;
            put_tab[1][4] = put_h264_qpel8_mc01_9_c;
            put_tab[1][5] = put_h264_qpel8_mc11_9_c;
            put_tab[1][6] = put_h264_qpel8_mc21_9_c;
            put_tab[1][7] = put_h264_qpel8_mc31_9_c;
            put_tab[1][8] = put_h264_qpel8_mc02_9_c;
            put_tab[1][9] = put_h264_qpel8_mc12_9_c;
            put_tab[1][10] = put_h264_qpel8_mc22_9_c;
            put_tab[1][11] = put_h264_qpel8_mc32_9_c;
            put_tab[1][12] = put_h264_qpel8_mc03_9_c;
            put_tab[1][13] = put_h264_qpel8_mc13_9_c;
            put_tab[1][14] = put_h264_qpel8_mc23_9_c;
            put_tab[1][15] = put_h264_qpel8_mc33_9_c;
            put_tab[2][1] = put_h264_qpel4_mc10_9_c;
            put_tab[2][2] = put_h264_qpel4_mc20_9_c;
            put_tab[2][3] = put_h264_qpel4_mc30_9_c;
            put_tab[2][4] = put_h264_qpel4_mc01_9_c;
            put_tab[2][5] = put_h264_qpel4_mc11_9_c;
            put_tab[2][6] = put_h264_qpel4_mc21_9_c;
            put_tab[2][7] = put_h264_qpel4_mc31_9_c;
            put_tab[2][8] = put_h264_qpel4_mc02_9_c;
            put_tab[2][9] = put_h264_qpel4_mc12_9_c;
            put_tab[2][10] = put_h264_qpel4_mc22_9_c;
            put_tab[2][11] = put_h264_qpel4_mc32_9_c;
            put_tab[2][12] = put_h264_qpel4_mc03_9_c;
            put_tab[2][13] = put_h264_qpel4_mc13_9_c;
            put_tab[2][14] = put_h264_qpel4_mc23_9_c;
            put_tab[2][15] = put_h264_qpel4_mc33_9_c;
            avg_tab[0][1] = avg_h264_qpel16_mc10_9_c;
            avg_tab[0][2] = avg_h264_qpel16_mc20_9_c;
            avg_tab[0][3] = avg_h264_qpel16_mc30_9_c;
            avg_tab[0][4] = avg_h264_qpel16_mc01_9_c;
            avg_tab[0][5] = avg_h264_qpel16_mc11_9_c;
            avg_tab[0][6] = avg_h264_qpel16_mc21_9_c;
            avg_tab[0][7] = avg_h264_qpel16_mc31_9_c;
            avg_tab[0][8] = avg_h264_qpel16_mc02_9_c;
            avg_tab[0][9] = avg_h264_qpel16_mc12_9_c;
            avg_tab[0][10] = avg_h264_qpel16_mc22_9_c;
            avg_tab[0][11] = avg_h264_qpel16_mc32_9_c;
            avg_tab[0][12] = avg_h264_qpel16_mc03_9_c;
            avg_tab[0][13] = avg_h264_qpel16_mc13_9_c;
            avg_tab[0][14] = avg_h264_qpel16_mc23_9_c;
            avg_tab[0][15] = avg_h264_qpel16_mc33_9_c;
            avg_tab[1][1] = avg_h264_qpel8_mc10_9_c;
            avg_tab[1][2] = avg_h264_qpel8_mc20_9_c;
            avg_tab[1][3] = avg_h264_qpel8_mc30_9_c;
            avg_tab[1][4] = avg_h264_qpel8_mc01_9_c;
            avg_tab[1][5] = avg_h264_qpel8_mc11_9_c;
            avg_tab[1][6] = avg_h264_qpel8_mc21_9_c;
            avg_tab[1][7] = avg_h264_qpel8_mc31_9_c;
            avg_tab[1][8] = avg_h264_qpel8_mc02_9_c;
            avg_tab[1][9] = avg_h264_qpel8_mc12_9_c;
            avg_tab[1][10] = avg_h264_qpel8_mc22_9_c;
            avg_tab[1][11] = avg_h264_qpel8_mc32_9_c;
            avg_tab[1][12] = avg_h264_qpel8_mc03_9_c;
            avg_tab[1][13] = avg_h264_qpel8_mc13_9_c;
            avg_tab[1][14] = avg_h264_qpel8_mc23_9_c;
            avg_tab[1][15] = avg_h264_qpel8_mc33_9_c;
            avg_tab[2][1] = avg_h264_qpel4_mc10_9_c;
            avg_tab[2][2] = avg_h264_qpel4_mc20_9_c;
            avg_tab[2][3] = avg_h264_qpel4_mc30_9_c;
            avg_tab[2][4] = avg_h264_qpel4_mc01_9_c;
            avg_tab[2][5] = avg_h264_qpel4_mc11_9_c;
            avg_tab[2][6] = avg_h264_qpel4_mc21_9_c;
            avg_tab[2][7] = avg_h264_qpel4_mc31_9_c;
            avg_tab[2][8] = avg_h264_qpel4_mc02_9_c;
            avg_tab[2][9] = avg_h264_qpel4_mc12_9_c;
            avg_tab[2][10] = avg_h264_qpel4_mc22_9_c;
            avg_tab[2][11] = avg_h264_qpel4_mc32_9_c;
            avg_tab[2][12] = avg_h264_qpel4_mc03_9_c;
            avg_tab[2][13] = avg_h264_qpel4_mc13_9_c;
            avg_tab[2][14] = avg_h264_qpel4_mc23_9_c;
            avg_tab[2][15] = avg_h264_qpel4_mc33_9_c;
        }
        10 => {
            put_tab[0][1] = put_h264_qpel16_mc10_10_c;
            put_tab[0][2] = put_h264_qpel16_mc20_10_c;
            put_tab[0][3] = put_h264_qpel16_mc30_10_c;
            put_tab[0][4] = put_h264_qpel16_mc01_10_c;
            put_tab[0][5] = put_h264_qpel16_mc11_10_c;
            put_tab[0][6] = put_h264_qpel16_mc21_10_c;
            put_tab[0][7] = put_h264_qpel16_mc31_10_c;
            put_tab[0][8] = put_h264_qpel16_mc02_10_c;
            put_tab[0][9] = put_h264_qpel16_mc12_10_c;
            put_tab[0][10] = put_h264_qpel16_mc22_10_c;
            put_tab[0][11] = put_h264_qpel16_mc32_10_c;
            put_tab[0][12] = put_h264_qpel16_mc03_10_c;
            put_tab[0][13] = put_h264_qpel16_mc13_10_c;
            put_tab[0][14] = put_h264_qpel16_mc23_10_c;
            put_tab[0][15] = put_h264_qpel16_mc33_10_c;
            put_tab[1][1] = put_h264_qpel8_mc10_10_c;
            put_tab[1][2] = put_h264_qpel8_mc20_10_c;
            put_tab[1][3] = put_h264_qpel8_mc30_10_c;
            put_tab[1][4] = put_h264_qpel8_mc01_10_c;
            put_tab[1][5] = put_h264_qpel8_mc11_10_c;
            put_tab[1][6] = put_h264_qpel8_mc21_10_c;
            put_tab[1][7] = put_h264_qpel8_mc31_10_c;
            put_tab[1][8] = put_h264_qpel8_mc02_10_c;
            put_tab[1][9] = put_h264_qpel8_mc12_10_c;
            put_tab[1][10] = put_h264_qpel8_mc22_10_c;
            put_tab[1][11] = put_h264_qpel8_mc32_10_c;
            put_tab[1][12] = put_h264_qpel8_mc03_10_c;
            put_tab[1][13] = put_h264_qpel8_mc13_10_c;
            put_tab[1][14] = put_h264_qpel8_mc23_10_c;
            put_tab[1][15] = put_h264_qpel8_mc33_10_c;
            put_tab[2][1] = put_h264_qpel4_mc10_10_c;
            put_tab[2][2] = put_h264_qpel4_mc20_10_c;
            put_tab[2][3] = put_h264_qpel4_mc30_10_c;
            put_tab[2][4] = put_h264_qpel4_mc01_10_c;
            put_tab[2][5] = put_h264_qpel4_mc11_10_c;
            put_tab[2][6] = put_h264_qpel4_mc21_10_c;
            put_tab[2][7] = put_h264_qpel4_mc31_10_c;
            put_tab[2][8] = put_h264_qpel4_mc02_10_c;
            put_tab[2][9] = put_h264_qpel4_mc12_10_c;
            put_tab[2][10] = put_h264_qpel4_mc22_10_c;
            put_tab[2][11] = put_h264_qpel4_mc32_10_c;
            put_tab[2][12] = put_h264_qpel4_mc03_10_c;
            put_tab[2][13] = put_h264_qpel4_mc13_10_c;
            put_tab[2][14] = put_h264_qpel4_mc23_10_c;
            put_tab[2][15] = put_h264_qpel4_mc33_10_c;
            avg_tab[0][1] = avg_h264_qpel16_mc10_10_c;
            avg_tab[0][2] = avg_h264_qpel16_mc20_10_c;
            avg_tab[0][3] = avg_h264_qpel16_mc30_10_c;
            avg_tab[0][4] = avg_h264_qpel16_mc01_10_c;
            avg_tab[0][5] = avg_h264_qpel16_mc11_10_c;
            avg_tab[0][6] = avg_h264_qpel16_mc21_10_c;
            avg_tab[0][7] = avg_h264_qpel16_mc31_10_c;
            avg_tab[0][8] = avg_h264_qpel16_mc02_10_c;
            avg_tab[0][9] = avg_h264_qpel16_mc12_10_c;
            avg_tab[0][10] = avg_h264_qpel16_mc22_10_c;
            avg_tab[0][11] = avg_h264_qpel16_mc32_10_c;
            avg_tab[0][12] = avg_h264_qpel16_mc03_10_c;
            avg_tab[0][13] = avg_h264_qpel16_mc13_10_c;
            avg_tab[0][14] = avg_h264_qpel16_mc23_10_c;
            avg_tab[0][15] = avg_h264_qpel16_mc33_10_c;
            avg_tab[1][1] = avg_h264_qpel8_mc10_10_c;
            avg_tab[1][2] = avg_h264_qpel8_mc20_10_c;
            avg_tab[1][3] = avg_h264_qpel8_mc30_10_c;
            avg_tab[1][4] = avg_h264_qpel8_mc01_10_c;
            avg_tab[1][5] = avg_h264_qpel8_mc11_10_c;
            avg_tab[1][6] = avg_h264_qpel8_mc21_10_c;
            avg_tab[1][7] = avg_h264_qpel8_mc31_10_c;
            avg_tab[1][8] = avg_h264_qpel8_mc02_10_c;
            avg_tab[1][9] = avg_h264_qpel8_mc12_10_c;
            avg_tab[1][10] = avg_h264_qpel8_mc22_10_c;
            avg_tab[1][11] = avg_h264_qpel8_mc32_10_c;
            avg_tab[1][12] = avg_h264_qpel8_mc03_10_c;
            avg_tab[1][13] = avg_h264_qpel8_mc13_10_c;
            avg_tab[1][14] = avg_h264_qpel8_mc23_10_c;
            avg_tab[1][15] = avg_h264_qpel8_mc33_10_c;
            avg_tab[2][1] = avg_h264_qpel4_mc10_10_c;
            avg_tab[2][2] = avg_h264_qpel4_mc20_10_c;
            avg_tab[2][3] = avg_h264_qpel4_mc30_10_c;
            avg_tab[2][4] = avg_h264_qpel4_mc01_10_c;
            avg_tab[2][5] = avg_h264_qpel4_mc11_10_c;
            avg_tab[2][6] = avg_h264_qpel4_mc21_10_c;
            avg_tab[2][7] = avg_h264_qpel4_mc31_10_c;
            avg_tab[2][8] = avg_h264_qpel4_mc02_10_c;
            avg_tab[2][9] = avg_h264_qpel4_mc12_10_c;
            avg_tab[2][10] = avg_h264_qpel4_mc22_10_c;
            avg_tab[2][11] = avg_h264_qpel4_mc32_10_c;
            avg_tab[2][12] = avg_h264_qpel4_mc03_10_c;
            avg_tab[2][13] = avg_h264_qpel4_mc13_10_c;
            avg_tab[2][14] = avg_h264_qpel4_mc23_10_c;
            avg_tab[2][15] = avg_h264_qpel4_mc33_10_c;
        }
        12 => {
            put_tab[0][1] = put_h264_qpel16_mc10_12_c;
            put_tab[0][2] = put_h264_qpel16_mc20_12_c;
            put_tab[0][3] = put_h264_qpel16_mc30_12_c;
            put_tab[0][4] = put_h264_qpel16_mc01_12_c;
            put_tab[0][5] = put_h264_qpel16_mc11_12_c;
            put_tab[0][6] = put_h264_qpel16_mc21_12_c;
            put_tab[0][7] = put_h264_qpel16_mc31_12_c;
            put_tab[0][8] = put_h264_qpel16_mc02_12_c;
            put_tab[0][9] = put_h264_qpel16_mc12_12_c;
            put_tab[0][10] = put_h264_qpel16_mc22_12_c;
            put_tab[0][11] = put_h264_qpel16_mc32_12_c;
            put_tab[0][12] = put_h264_qpel16_mc03_12_c;
            put_tab[0][13] = put_h264_qpel16_mc13_12_c;
            put_tab[0][14] = put_h264_qpel16_mc23_12_c;
            put_tab[0][15] = put_h264_qpel16_mc33_12_c;
            put_tab[1][1] = put_h264_qpel8_mc10_12_c;
            put_tab[1][2] = put_h264_qpel8_mc20_12_c;
            put_tab[1][3] = put_h264_qpel8_mc30_12_c;
            put_tab[1][4] = put_h264_qpel8_mc01_12_c;
            put_tab[1][5] = put_h264_qpel8_mc11_12_c;
            put_tab[1][6] = put_h264_qpel8_mc21_12_c;
            put_tab[1][7] = put_h264_qpel8_mc31_12_c;
            put_tab[1][8] = put_h264_qpel8_mc02_12_c;
            put_tab[1][9] = put_h264_qpel8_mc12_12_c;
            put_tab[1][10] = put_h264_qpel8_mc22_12_c;
            put_tab[1][11] = put_h264_qpel8_mc32_12_c;
            put_tab[1][12] = put_h264_qpel8_mc03_12_c;
            put_tab[1][13] = put_h264_qpel8_mc13_12_c;
            put_tab[1][14] = put_h264_qpel8_mc23_12_c;
            put_tab[1][15] = put_h264_qpel8_mc33_12_c;
            put_tab[2][1] = put_h264_qpel4_mc10_12_c;
            put_tab[2][2] = put_h264_qpel4_mc20_12_c;
            put_tab[2][3] = put_h264_qpel4_mc30_12_c;
            put_tab[2][4] = put_h264_qpel4_mc01_12_c;
            put_tab[2][5] = put_h264_qpel4_mc11_12_c;
            put_tab[2][6] = put_h264_qpel4_mc21_12_c;
            put_tab[2][7] = put_h264_qpel4_mc31_12_c;
            put_tab[2][8] = put_h264_qpel4_mc02_12_c;
            put_tab[2][9] = put_h264_qpel4_mc12_12_c;
            put_tab[2][10] = put_h264_qpel4_mc22_12_c;
            put_tab[2][11] = put_h264_qpel4_mc32_12_c;
            put_tab[2][12] = put_h264_qpel4_mc03_12_c;
            put_tab[2][13] = put_h264_qpel4_mc13_12_c;
            put_tab[2][14] = put_h264_qpel4_mc23_12_c;
            put_tab[2][15] = put_h264_qpel4_mc33_12_c;
            avg_tab[0][1] = avg_h264_qpel16_mc10_12_c;
            avg_tab[0][2] = avg_h264_qpel16_mc20_12_c;
            avg_tab[0][3] = avg_h264_qpel16_mc30_12_c;
            avg_tab[0][4] = avg_h264_qpel16_mc01_12_c;
            avg_tab[0][5] = avg_h264_qpel16_mc11_12_c;
            avg_tab[0][6] = avg_h264_qpel16_mc21_12_c;
            avg_tab[0][7] = avg_h264_qpel16_mc31_12_c;
            avg_tab[0][8] = avg_h264_qpel16_mc02_12_c;
            avg_tab[0][9] = avg_h264_qpel16_mc12_12_c;
            avg_tab[0][10] = avg_h264_qpel16_mc22_12_c;
            avg_tab[0][11] = avg_h264_qpel16_mc32_12_c;
            avg_tab[0][12] = avg_h264_qpel16_mc03_12_c;
            avg_tab[0][13] = avg_h264_qpel16_mc13_12_c;
            avg_tab[0][14] = avg_h264_qpel16_mc23_12_c;
            avg_tab[0][15] = avg_h264_qpel16_mc33_12_c;
            avg_tab[1][1] = avg_h264_qpel8_mc10_12_c;
            avg_tab[1][2] = avg_h264_qpel8_mc20_12_c;
            avg_tab[1][3] = avg_h264_qpel8_mc30_12_c;
            avg_tab[1][4] = avg_h264_qpel8_mc01_12_c;
            avg_tab[1][5] = avg_h264_qpel8_mc11_12_c;
            avg_tab[1][6] = avg_h264_qpel8_mc21_12_c;
            avg_tab[1][7] = avg_h264_qpel8_mc31_12_c;
            avg_tab[1][8] = avg_h264_qpel8_mc02_12_c;
            avg_tab[1][9] = avg_h264_qpel8_mc12_12_c;
            avg_tab[1][10] = avg_h264_qpel8_mc22_12_c;
            avg_tab[1][11] = avg_h264_qpel8_mc32_12_c;
            avg_tab[1][12] = avg_h264_qpel8_mc03_12_c;
            avg_tab[1][13] = avg_h264_qpel8_mc13_12_c;
            avg_tab[1][14] = avg_h264_qpel8_mc23_12_c;
            avg_tab[1][15] = avg_h264_qpel8_mc33_12_c;
            avg_tab[2][1] = avg_h264_qpel4_mc10_12_c;
            avg_tab[2][2] = avg_h264_qpel4_mc20_12_c;
            avg_tab[2][3] = avg_h264_qpel4_mc30_12_c;
            avg_tab[2][4] = avg_h264_qpel4_mc01_12_c;
            avg_tab[2][5] = avg_h264_qpel4_mc11_12_c;
            avg_tab[2][6] = avg_h264_qpel4_mc21_12_c;
            avg_tab[2][7] = avg_h264_qpel4_mc31_12_c;
            avg_tab[2][8] = avg_h264_qpel4_mc02_12_c;
            avg_tab[2][9] = avg_h264_qpel4_mc12_12_c;
            avg_tab[2][10] = avg_h264_qpel4_mc22_12_c;
            avg_tab[2][11] = avg_h264_qpel4_mc32_12_c;
            avg_tab[2][12] = avg_h264_qpel4_mc03_12_c;
            avg_tab[2][13] = avg_h264_qpel4_mc13_12_c;
            avg_tab[2][14] = avg_h264_qpel4_mc23_12_c;
            avg_tab[2][15] = avg_h264_qpel4_mc33_12_c;
        }
        14 => {
            put_tab[0][1] = put_h264_qpel16_mc10_14_c;
            put_tab[0][2] = put_h264_qpel16_mc20_14_c;
            put_tab[0][3] = put_h264_qpel16_mc30_14_c;
            put_tab[0][4] = put_h264_qpel16_mc01_14_c;
            put_tab[0][5] = put_h264_qpel16_mc11_14_c;
            put_tab[0][6] = put_h264_qpel16_mc21_14_c;
            put_tab[0][7] = put_h264_qpel16_mc31_14_c;
            put_tab[0][8] = put_h264_qpel16_mc02_14_c;
            put_tab[0][9] = put_h264_qpel16_mc12_14_c;
            put_tab[0][10] = put_h264_qpel16_mc22_14_c;
            put_tab[0][11] = put_h264_qpel16_mc32_14_c;
            put_tab[0][12] = put_h264_qpel16_mc03_14_c;
            put_tab[0][13] = put_h264_qpel16_mc13_14_c;
            put_tab[0][14] = put_h264_qpel16_mc23_14_c;
            put_tab[0][15] = put_h264_qpel16_mc33_14_c;
            put_tab[1][1] = put_h264_qpel8_mc10_14_c;
            put_tab[1][2] = put_h264_qpel8_mc20_14_c;
            put_tab[1][3] = put_h264_qpel8_mc30_14_c;
            put_tab[1][4] = put_h264_qpel8_mc01_14_c;
            put_tab[1][5] = put_h264_qpel8_mc11_14_c;
            put_tab[1][6] = put_h264_qpel8_mc21_14_c;
            put_tab[1][7] = put_h264_qpel8_mc31_14_c;
            put_tab[1][8] = put_h264_qpel8_mc02_14_c;
            put_tab[1][9] = put_h264_qpel8_mc12_14_c;
            put_tab[1][10] = put_h264_qpel8_mc22_14_c;
            put_tab[1][11] = put_h264_qpel8_mc32_14_c;
            put_tab[1][12] = put_h264_qpel8_mc03_14_c;
            put_tab[1][13] = put_h264_qpel8_mc13_14_c;
            put_tab[1][14] = put_h264_qpel8_mc23_14_c;
            put_tab[1][15] = put_h264_qpel8_mc33_14_c;
            put_tab[2][1] = put_h264_qpel4_mc10_14_c;
            put_tab[2][2] = put_h264_qpel4_mc20_14_c;
            put_tab[2][3] = put_h264_qpel4_mc30_14_c;
            put_tab[2][4] = put_h264_qpel4_mc01_14_c;
            put_tab[2][5] = put_h264_qpel4_mc11_14_c;
            put_tab[2][6] = put_h264_qpel4_mc21_14_c;
            put_tab[2][7] = put_h264_qpel4_mc31_14_c;
            put_tab[2][8] = put_h264_qpel4_mc02_14_c;
            put_tab[2][9] = put_h264_qpel4_mc12_14_c;
            put_tab[2][10] = put_h264_qpel4_mc22_14_c;
            put_tab[2][11] = put_h264_qpel4_mc32_14_c;
            put_tab[2][12] = put_h264_qpel4_mc03_14_c;
            put_tab[2][13] = put_h264_qpel4_mc13_14_c;
            put_tab[2][14] = put_h264_qpel4_mc23_14_c;
            put_tab[2][15] = put_h264_qpel4_mc33_14_c;
            avg_tab[0][1] = avg_h264_qpel16_mc10_14_c;
            avg_tab[0][2] = avg_h264_qpel16_mc20_14_c;
            avg_tab[0][3] = avg_h264_qpel16_mc30_14_c;
            avg_tab[0][4] = avg_h264_qpel16_mc01_14_c;
            avg_tab[0][5] = avg_h264_qpel16_mc11_14_c;
            avg_tab[0][6] = avg_h264_qpel16_mc21_14_c;
            avg_tab[0][7] = avg_h264_qpel16_mc31_14_c;
            avg_tab[0][8] = avg_h264_qpel16_mc02_14_c;
            avg_tab[0][9] = avg_h264_qpel16_mc12_14_c;
            avg_tab[0][10] = avg_h264_qpel16_mc22_14_c;
            avg_tab[0][11] = avg_h264_qpel16_mc32_14_c;
            avg_tab[0][12] = avg_h264_qpel16_mc03_14_c;
            avg_tab[0][13] = avg_h264_qpel16_mc13_14_c;
            avg_tab[0][14] = avg_h264_qpel16_mc23_14_c;
            avg_tab[0][15] = avg_h264_qpel16_mc33_14_c;
            avg_tab[1][1] = avg_h264_qpel8_mc10_14_c;
            avg_tab[1][2] = avg_h264_qpel8_mc20_14_c;
            avg_tab[1][3] = avg_h264_qpel8_mc30_14_c;
            avg_tab[1][4] = avg_h264_qpel8_mc01_14_c;
            avg_tab[1][5] = avg_h264_qpel8_mc11_14_c;
            avg_tab[1][6] = avg_h264_qpel8_mc21_14_c;
            avg_tab[1][7] = avg_h264_qpel8_mc31_14_c;
            avg_tab[1][8] = avg_h264_qpel8_mc02_14_c;
            avg_tab[1][9] = avg_h264_qpel8_mc12_14_c;
            avg_tab[1][10] = avg_h264_qpel8_mc22_14_c;
            avg_tab[1][11] = avg_h264_qpel8_mc32_14_c;
            avg_tab[1][12] = avg_h264_qpel8_mc03_14_c;
            avg_tab[1][13] = avg_h264_qpel8_mc13_14_c;
            avg_tab[1][14] = avg_h264_qpel8_mc23_14_c;
            avg_tab[1][15] = avg_h264_qpel8_mc33_14_c;
            avg_tab[2][1] = avg_h264_qpel4_mc10_14_c;
            avg_tab[2][2] = avg_h264_qpel4_mc20_14_c;
            avg_tab[2][3] = avg_h264_qpel4_mc30_14_c;
            avg_tab[2][4] = avg_h264_qpel4_mc01_14_c;
            avg_tab[2][5] = avg_h264_qpel4_mc11_14_c;
            avg_tab[2][6] = avg_h264_qpel4_mc21_14_c;
            avg_tab[2][7] = avg_h264_qpel4_mc31_14_c;
            avg_tab[2][8] = avg_h264_qpel4_mc02_14_c;
            avg_tab[2][9] = avg_h264_qpel4_mc12_14_c;
            avg_tab[2][10] = avg_h264_qpel4_mc22_14_c;
            avg_tab[2][11] = avg_h264_qpel4_mc32_14_c;
            avg_tab[2][12] = avg_h264_qpel4_mc03_14_c;
            avg_tab[2][13] = avg_h264_qpel4_mc13_14_c;
            avg_tab[2][14] = avg_h264_qpel4_mc23_14_c;
            avg_tab[2][15] = avg_h264_qpel4_mc33_14_c;
        }
        _ => {}
    }
    c.put_h264_qpel_pixels_tab = put_tab;
    c.avg_h264_qpel_pixels_tab = avg_tab;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fill `buf` with a deterministic LCG (the oracle harness's LCG).
    fn fill(buf: &mut [u8], seed: u32) {
        let mut s = seed;
        for b in buf.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (s >> 24) as u8;
        }
    }

    /// A padded buffer: `BUF` bytes, block origin at `ORIGIN`.
    const BUF: usize = 4096;
    const ORIGIN: usize = 1024;

    fn src_buf(seed: u32) -> Vec<u8> {
        let mut v = vec![0u8; BUF];
        fill(&mut v, seed);
        v
    }

    fn dst_buf() -> Vec<u8> {
        vec![0xA5u8; BUF]
    }

    #[test]
    fn rnd_avg_swar_matches_per_lane() {
        // rnd_avg32: per-byte (a+b+1)>>1
        for a in 0..=255u32 {
            for b in 0..=255u32 {
                let word_a = a | (a << 8) | (a << 16) | (a << 24);
                let word_b = b | (b << 8) | (b << 16) | (b << 24);
                let r = rnd_avg32(word_a, word_b);
                let want = ((a as u16 + b as u16 + 1) >> 1) as u32;
                let want = want | (want << 8) | (want << 16) | (want << 24);
                assert_eq!(r, want, "rnd_avg32({a},{b})");
            }
        }
        // rnd_avg64: per-u16 (a+b+1)>>1
        for a in [0u16, 1, 2, 255, 256, 1023, 16383, 32767, 65535] {
            for b in [0u16, 1, 2, 255, 256, 1023, 16383, 32767, 65535] {
                let word_a = (a as u64) | ((a as u64) << 16) | ((a as u64) << 32) | ((a as u64) << 48);
                let word_b = (b as u64) | ((b as u64) << 16) | ((b as u64) << 32) | ((b as u64) << 48);
                let r = rnd_avg64(word_a, word_b);
                let want = ((a as u32 + b as u32 + 1) >> 1) as u64;
                let want = want | (want << 16) | (want << 32) | (want << 48);
                assert_eq!(r, want, "rnd_avg64({a},{b})");
            }
        }
    }

    #[test]
    fn copy_block_exact() {
        let src = src_buf(1);
        for (name, w) in [("copy_block2_8", 2), ("copy_block4_8", 4), ("copy_block8_8", 8), ("copy_block16_8", 16)] {
            let _ = name;
            let mut dst = dst_buf();
            let h = 7;
            let ds = 64isize;
            let ss = 48isize;
            match w {
                2 => copy_block2_8(&mut dst, ORIGIN, &src, ORIGIN, ds, ss, h),
                4 => copy_block4_8(&mut dst, ORIGIN, &src, ORIGIN, ds, ss, h),
                8 => copy_block8_8(&mut dst, ORIGIN, &src, ORIGIN, ds, ss, h),
                _ => copy_block16_8(&mut dst, ORIGIN, &src, ORIGIN, ds, ss, h),
            }
            for y in 0..h {
                let d = ORIGIN + y * ds as usize;
                let s = ORIGIN + y * ss as usize;
                assert_eq!(&dst[d..d + w], &src[s..s + w], "row {y}");
            }
            // sentinel untouched elsewhere
            assert_eq!(dst[0], 0xA5);
        }
    }

    #[test]
    fn mc00_matches_pixels() {
        // mc00 put/avg must equal the corresponding pixels put/avg kernel.
        for depth in [8u32, 14] {
            let src = src_buf(0x1234 + depth);
            let mut d1 = dst_buf();
            let mut d2 = dst_buf();
            let stride = 64isize;
            match depth {
                8 => {
                    put_h264_qpel8_mc00_8_c(&mut d1, ORIGIN, &src, ORIGIN, stride);
                    put_pixels8_8_c(&mut d2, ORIGIN, &src, ORIGIN, stride, 8);
                }
                _ => {
                    put_h264_qpel8_mc00_16_c(&mut d1, ORIGIN, &src, ORIGIN, stride);
                    put_pixels8_14_c(&mut d2, ORIGIN, &src, ORIGIN, stride, 8);
                }
            }
            assert_eq!(d1, d2, "mc00 put depth {depth}");
            let mut d1 = dst_buf();
            let mut d2 = dst_buf();
            match depth {
                8 => {
                    avg_h264_qpel8_mc00_8_c(&mut d1, ORIGIN, &src, ORIGIN, stride);
                    avg_pixels8_8_c(&mut d2, ORIGIN, &src, ORIGIN, stride, 8);
                }
                _ => {
                    avg_h264_qpel8_mc00_16_c(&mut d1, ORIGIN, &src, ORIGIN, stride);
                    avg_pixels8_14_c(&mut d2, ORIGIN, &src, ORIGIN, stride, 8);
                }
            }
            assert_eq!(d1, d2, "mc00 avg depth {depth}");
        }
    }

    #[test]
    fn h_lowpass_known_value() {
        // 8-bit, size 4: horizontal 6-tap with a single impulse at column 3.
        // v(x) = (s[x]+s[x+1])*20 - (s[x-1]+s[x+2])*5 + (s[x-2]+s[x+3])
        //   x=0: 1 -> CLIP(17>>5)=0   x=1: -5 -> CLIP(11>>5)=0
        //   x=2: 20 -> CLIP(36>>5)=1  x=3: 20 -> CLIP(36>>5)=1
        //   x=4: -5 -> 0
        let mut src = vec![0u8; 256];
        let origin = 32usize;
        let stride = 32isize;
        src[origin + 3] = 1;
        let mut dst = vec![0u8; 256];
        put_h264_qpel4_h_lowpass_8(&mut dst, origin, &src, origin, stride, stride);
        assert_eq!(dst[origin], 0, "x=0");
        assert_eq!(dst[origin + 1], 0, "x=1");
        assert_eq!(dst[origin + 2], 1, "x=2");
        assert_eq!(dst[origin + 3], 1, "x=3");
        // rows 1..3 read zero source rows -> all zero
        for y in 1..4 {
            for x in 0..4 {
                assert_eq!(dst[origin + y * stride as usize + x], 0, "({x},{y})");
            }
        }
    }

    #[test]
    fn hv_pad_depth10() {
        // The depth-10 pad must make the hv filter agree with the depth-14
        // filter on the same (10-bit-range) input, because both compute the
        // same 36-tap sum and only the intermediate storage width differs.
        let mut src = vec![0u8; 1024];
        fill(&mut src, 0xBEBE);
        // clamp to 10-bit range
        for p in src.as_chunks_mut::<2>().0 {
            let v = u16::from_ne_bytes([p[0], p[1]]) & 0x3FF;
            let b = v.to_ne_bytes();
            p[0] = b[0];
            p[1] = b[1];
        }
        let mut d10 = vec![0u8; 1024];
        let mut d14 = vec![0u8; 1024];
        let mut t10 = vec![0i32; 16 * 21 * 2];
        let mut t14 = vec![0i32; 16 * 21 * 2];
        // hv reads rows -2..=10, cols -2..=10 -> need 2*stride + 2*ps of
        // pre-origin padding.
        let origin = 160usize;
        let stride = 64isize;
        put_h264_qpel8_hv_lowpass_10(&mut d10, origin, &mut t10, 0, &src, origin, stride, 16, stride);
        put_h264_qpel8_hv_lowpass_14(&mut d14, origin, &mut t14, 0, &src, origin, stride, 16, stride);
        // 10-bit output is the 14-bit output clipped to 0..=1023 (same sum).
        for y in 0..8 {
            for x in 0..8 {
                let o = origin + y * stride as usize + x * 2;
                let v14 = u16::from_ne_bytes([d14[o], d14[o + 1]]);
                let v10 = u16::from_ne_bytes([d10[o], d10[o + 1]]);
                assert_eq!(v10, v14.min(1023), "({x},{y})");
            }
        }
    }

    #[test]
    fn stride_invariance() {
        // mc11 reads rows -2..=18, cols -2..=17 of the source.  Build a
        // canonical 21x20 grid and place it at each stride so the block
        // content is identical; the 16x16 output must then be identical.
        let mut grid = vec![0u8; 21 * 20];
        fill(&mut grid, 0x7777);
        let mut reference: Option<Vec<u8>> = None;
        for stride in [48isize, 64, 96] {
            let bufsz = 4096usize;
            let mut src = vec![0u8; bufsz];
            let o = 2 * stride as usize + 4; // block origin (>= 2 rows + 2 cols padding)
            for r in -2..=18 {
                for c in -2..=17 {
                    let idx = (o as isize + r * stride + c) as usize;
                    src[idx] = grid[((r + 2) * 20 + (c + 2)) as usize];
                }
            }
            let mut dst = vec![0xA5u8; bufsz];
            put_h264_qpel16_mc11_8_c(&mut dst, o, &src, o, stride);
            let mut got = Vec::with_capacity(16 * 16);
            for y in 0..16 {
                let oo = o + y * stride as usize;
                got.extend_from_slice(&dst[oo..oo + 16]);
            }
            match &reference {
                None => reference = Some(got),
                Some(r) => assert_eq!(&got, r, "stride {stride}"),
            }
        }
    }

    #[test]
    fn context_init_tables() {
        let mut c = H264QpelContext {
            put_h264_qpel_pixels_tab: [[put_h264_qpel16_mc00_8_c; 16]; 3],
            avg_h264_qpel_pixels_tab: [[avg_h264_qpel16_mc00_8_c; 16]; 3],
        };
        ff_h264qpel_init(&mut c, 8);
        // spot-check: [0][1] is mc10 16x16 8-bit, [2][15] is mc33 4x4 8-bit.
        let src = src_buf(0x5151);
        let mut d1 = dst_buf();
        let mut d2 = dst_buf();
        (c.put_h264_qpel_pixels_tab[0][1])(&mut d1, ORIGIN, &src, ORIGIN, 64);
        put_h264_qpel16_mc10_8_c(&mut d2, ORIGIN, &src, ORIGIN, 64);
        assert_eq!(d1, d2);
        let mut d1 = dst_buf();
        let mut d2 = dst_buf();
        (c.put_h264_qpel_pixels_tab[2][15])(&mut d1, ORIGIN, &src, ORIGIN, 64);
        put_h264_qpel4_mc33_8_c(&mut d2, ORIGIN, &src, ORIGIN, 64);
        assert_eq!(d1, d2);
        // bit_depth 10 installs the _10_c fractional kernels and _16_c mc00.
        ff_h264qpel_init(&mut c, 10);
        let mut d1 = dst_buf();
        let mut d2 = dst_buf();
        (c.put_h264_qpel_pixels_tab[0][0])(&mut d1, ORIGIN, &src, ORIGIN, 64);
        put_h264_qpel16_mc00_16_c(&mut d2, ORIGIN, &src, ORIGIN, 64);
        assert_eq!(d1, d2);
        let mut d1 = dst_buf();
        let mut d2 = dst_buf();
        (c.put_h264_qpel_pixels_tab[1][1])(&mut d1, ORIGIN, &src, ORIGIN, 64);
        put_h264_qpel8_mc10_10_c(&mut d2, ORIGIN, &src, ORIGIN, 64);
        assert_eq!(d1, d2);
        // unknown depth -> C default: 8-bit fractional table.
        ff_h264qpel_init(&mut c, 11);
        let mut d1 = dst_buf();
        let mut d2 = dst_buf();
        (c.put_h264_qpel_pixels_tab[1][1])(&mut d1, ORIGIN, &src, ORIGIN, 64);
        put_h264_qpel8_mc10_8_c(&mut d2, ORIGIN, &src, ORIGIN, 64);
        assert_eq!(d1, d2);
    }

    #[test]
    fn edge_cases_no_panic() {
        // h=0 / size-0 paths and zero strides are no-ops where the C loops
        // do not execute; exercise the public entry points once each.
        let src = src_buf(0xCAFE);
        let mut dst = dst_buf();
        copy_block2_8(&mut dst, ORIGIN, &src, ORIGIN, 64, 64, 0);
        put_pixels2_8_c(&mut dst, ORIGIN, &src, ORIGIN, 64, 0);
        put_pixels2_l2_8(&mut dst, ORIGIN, &src, ORIGIN, &src, ORIGIN, 64, 64, 64, 0);
        // 1-row copies
        copy_block16_14(&mut dst, ORIGIN, &src, ORIGIN, 64, 64, 1);
        put_pixels16_14_c(&mut dst, ORIGIN, &src, ORIGIN, 64, 1);
        // negative stride (origin near the end of the buffer)
        let mut dst2 = vec![0u8; BUF];
        put_h264_qpel4_mc00_8_c(&mut dst2, BUF - 64, &src, ORIGIN, -64);
        assert_eq!(dst2[BUF - 64], src[ORIGIN]);
        assert_eq!(dst2[BUF - 64 - 64], src[ORIGIN - 64]);
    }

    #[test]
    fn hv_tmp_offset() {
        // The public hv_lowpass takes tmp_off; a non-zero offset must not
        // change the output vs tmp_off = 0, and must leave the tmp prefix
        // untouched.
        let mut src = vec![0u8; 1024];
        fill(&mut src, 0x1111);
        let origin = 160usize;
        let stride = 64isize;
        let mut d0 = vec![0u8; 1024];
        let mut d1 = vec![0u8; 1024];
        let mut t0 = vec![0i32; 16 * 21 * 2];
        let mut t1 = vec![0i32; 16 * 21 * 2 + 32];
        put_h264_qpel8_hv_lowpass_8(&mut d0, origin, &mut t0, 0, &src, origin, stride, 16, stride);
        put_h264_qpel8_hv_lowpass_8(&mut d1, origin, &mut t1, 32, &src, origin, stride, 16, stride);
        assert_eq!(d0, d1, "hv output with tmp_off != 0");
        assert!(t1[..32].iter().all(|&v| v == 0), "tmp prefix written");
    }

    #[test]
    fn context_init_all_depths() {
        // ff_h264qpel_init for every depth (and the C default case): the
        // mc00 row uses _8_c for depth <= 8 and the shared _16_c otherwise;
        // the fractional rows switch on 8/9/10/12/14 with default = 8.
        let mut c = H264QpelContext {
            put_h264_qpel_pixels_tab: [[put_h264_qpel16_mc00_8_c; 16]; 3],
            avg_h264_qpel_pixels_tab: [[avg_h264_qpel16_mc00_8_c; 16]; 3],
        };
        let src = src_buf(0x2222);
        for depth in [8i32, 9, 10, 12, 14, 11, 0, -1] {
            ff_h264qpel_init(&mut c, depth);
            let mut d1 = dst_buf();
            let mut d2 = dst_buf();
            (c.put_h264_qpel_pixels_tab[0][0])(&mut d1, ORIGIN, &src, ORIGIN, 64);
            if depth <= 8 {
                put_h264_qpel16_mc00_8_c(&mut d2, ORIGIN, &src, ORIGIN, 64);
            } else {
                put_h264_qpel16_mc00_16_c(&mut d2, ORIGIN, &src, ORIGIN, 64);
            }
            assert_eq!(d1, d2, "mc00 depth {depth}");
            let mut d1 = dst_buf();
            let mut d2 = dst_buf();
            (c.put_h264_qpel_pixels_tab[1][1])(&mut d1, ORIGIN, &src, ORIGIN, 64);
            let expected: QpelMcFunc = match depth {
                9 => put_h264_qpel8_mc10_9_c,
                10 => put_h264_qpel8_mc10_10_c,
                12 => put_h264_qpel8_mc10_12_c,
                14 => put_h264_qpel8_mc10_14_c,
                _ => put_h264_qpel8_mc10_8_c,
            };
            expected(&mut d2, ORIGIN, &src, ORIGIN, 64);
            assert_eq!(d1, d2, "mc10 depth {depth}");
        }
    }
}
