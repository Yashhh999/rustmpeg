//! VP8 DSP kernels from `libavcodec/x86/vp8dsp.asm` (FFmpeg release/9.1)
//! and the C reference in `libavcodec/vp8dsp.c` / `libavcodec/x86/vp8dsp_init.c`.
//!
//! ## Kernels
//!
//! ### Motion compensation (`put_vp8_epel_*`, `put_vp8_bilinear_*`, `put_vp8_pixels*`)
//!
//! | C reference | x86 asm | SIMD port |
//! | --- | --- | --- |
//! | `put_vp8_pixels{4,8,16}_c` | `ff_put_vp8_pixels8_sse2`, `ff_put_vp8_pixels16_sse` | `put_vp8_pixels{4,8,16}` |
//! | `put_vp8_epel{4,8}_h4_c` | `ff_put_vp8_epel{4,8}_h4_ssse3` | `put_vp8_epel{4,8}_h4` |
//! | `put_vp8_epel{4,8}_h6_c` | `ff_put_vp8_epel{4,8}_h6_ssse3` | `put_vp8_epel{4,8}_h6` |
//! | `put_vp8_epel{4,8}_v4_c` | `ff_put_vp8_epel{4,8}_v4_ssse3` | `put_vp8_epel{4,8}_v4` |
//! | `put_vp8_epel{4,8}_v6_c` | `ff_put_vp8_epel{4,8}_v6_ssse3` | `put_vp8_epel{4,8}_v6` |
//! | `put_vp8_epel8_{h4,h6,v4,v6}_c` | `ff_put_vp8_epel8_{h4,h6,v4,v6}_sse2` | SSE2 variants |
//! | `put_vp8_epel16_{h6,v6}_c` | `TAP_W16` (two 8-wide calls) | two 8-wide calls |
//! | `put_vp8_epel{4,8}_{h4v4,h4v6,h6v4,h6v6}_c`, `put_vp8_epel16_h6v6_c` | `HVTAP` wrappers | h-pass + v-pass |
//! | `put_vp8_bilinear{4,8,16}_{h,v,hv}_c` | `FILTER_BILINEAR` / `HVBILIN` | `put_vp8_bilinear*` |
//!
//! The subpel filters are the 7-entry `subpel_filters[7][6]` table from
//! `vp8dsp.c`.  Odd `mx`/`my` use the 4-tap filter, even ones the 6-tap
//! filter (VP8's subpel structure); the asm tables only contain the rows
//! that are actually reachable, which is why the 4-wide `h4`/`h6` kernels
//! index `fourtap_filter4_b_m` / `sixtap_filter4_hb_m` with `8*mx-8` /
//! `16*mx-32` (the negative offsets for `mx=1` / `mx=2` read the tail of
//! the preceding table — a deliberate overlap).
//!
//! ### Inverse transform / WHT (`vp8_idct_*`, `vp8_luma_dc_wht*`)
//!
//! | C reference | x86 asm | SIMD port |
//! | --- | --- | --- |
//! | `vp8_idct_add_c` | `ff_vp8_idct_add_sse` | `vp8_idct_add` (SSE2, 32-bit lanes) |
//! | `vp8_idct_dc_add_c` | `ff_vp8_idct_dc_add_{sse2,sse4}` | `vp8_idct_dc_add` |
//! | `vp8_idct_dc_add4y_c` | `ff_vp8_idct_dc_add4y_sse2` | `vp8_idct_dc_add4y` |
//! | `vp8_idct_dc_add4uv_c` | `ff_vp8_idct_dc_add4uv_sse2` | `vp8_idct_dc_add4uv` |
//! | `vp8_luma_dc_wht_c` | `ff_vp8_luma_dc_wht_sse2` | `vp8_luma_dc_wht` |
//! | `vp8_luma_dc_wht_dc_c` | (C only) | `vp8_luma_dc_wht_dc` |
//!
//! ## Bit-exactness notes / traps
//!
//! * **The scalar `*_scalar` functions are the oracle.**  They are literal
//!   transcriptions of the C reference, using `i32` intermediates exactly
//!   where C uses `int` and truncating to `i16` exactly where C stores into
//!   an `int16_t` array.
//! * **The upstream 16-bit asm is NOT bit-exact with C for extreme
//!   coefficients.**  `MUL_20091(a) = ((a*20091)>>16) + a` overflows `i16`
//!   for `|a| > ~16000`, and the second IDCT pass shifts an `i32` sum whose
//!   16-bit wrap changes the result.  The SIMD IDCT/WHT kernels therefore
//!   widen to 32-bit lanes (`_mm_mul_epi32`-based `mullo_epi32`, sign
//!   extension with `punpck`+`psraw`) and truncate with
//!   `psrai(pslli(x,16),16)` + `packssdw`, which reproduces C for *every*
//!   `i16` input.  The first IDCT pass is congruent modulo 65536 either
//!   way, but the second pass is not.
//! * **`pmaddubsw` pair sums never saturate** for the VP8 subpel filter
//!   coefficients: every coefficient pair has at most one non-zero sign
//!   (or both small), so `|a*x + b*y| <= max(|a|,|b|)*255 < 32767`.
//!   The final 16-bit sum can exceed 32767 (e.g. filter 3: 160*255 =
//!   40800); the asm's `paddsw` saturates to 32767, and both the saturated
//!   `(32767+64)>>7 = 256 -> packuswb 255` and C's `(40800+64)>>7 = 319 ->
//!   clip 255` agree.  This port reproduces the same `paddw` + `paddsw`
//!   sequence.
//! * **`pmulhrsw(x, 256)` is exactly `(x + 64) >> 7`** for every `i16`
//!   `x` (the `+0x4000` rounding of `pmulhrsw` is the `+64` before the
//!   `>>7`).  The bilinear kernels use the asm's `psraw 2` + `pavgw 0`
//!   trick, which equals `(a*x + b*y + 4) >> 3` for all `x,y` (proven by
//!   `v = 8q + r`: `((v>>2)+1)>>1 = q + (r>=4)`).
//! * **The SSE2-only epel h4/h6 fallbacks also use 32-bit lanes.**  The
//!   upstream SSE2 asm multiplies with `pmullw` and accumulates with
//!   wrapping `paddw`, so the 6-tap sum (up to 40800) wraps `i16` and
//!   disagrees with C for extreme pixels.  The port widens each tap to
//!   `i32` (`punpck` sign extension) and sums in 32-bit lanes, matching C
//!   for every `u8` input (proven by the forced-SSE2 exhaustive test).
//! * **Unaligned loads only.**  The asm uses `mova` on table data but
//!   `movu`/`movq`/`movd`/`movh` on pixels; this port uses `loadu`/`storeu`
//!   everywhere, so any frame pointer works.
//! * **Loop filters are NOT in this module.**  `vp8_v/h_loop_filter*` live
//!   in `libavcodec/x86/vp8_loopfilter.asm` (a different translation unit)
//!   and are out of scope for the `vp8dsp.asm` port.
//! * **VP7 kernels are NOT in this module.**  `vp8dsp.c` also contains the
//!   `vp7_*` family (`vp7_luma_dc_wht`, `vp7_idct_add`, ...) under
//!   `CONFIG_VP7_DECODER`; they are a different codec and are out of scope.
//!
//! ## API contract
//!
//! Every MC kernel takes the destination plane plus `dst_off` (the byte
//! index of C's `dst[0]`), the destination stride, the source plane plus
//! `src_off` (the byte index of C's `src[0]`, i.e. the top-left pixel of
//! the *output* block), the source stride, the output height `h`, and the
//! subpel offsets `mx`/`my` (1..=7 for the filtered kernels; ignored by
//! the copy kernels).  The source slice must cover the whole filter
//! neighbourhood (e.g. `[src_off - 2, src_off + (h-1)*src_stride + size + 3)`
//! for a 6-tap horizontal kernel) plus enough padding for the SIMD loads
//! (the tests use 64-byte padding).  The destination slice must cover
//! `[dst_off, dst_off + (h-1)*dst_stride + size)`.  `h == 0` is a no-op.
//! Strides are `usize` (non-negative); FFmpeg's decoder always uses
//! positive strides.
//!
//! The IDCT/WHT kernels take `dst_off`/`stride` for the pixel plane and a
//! `&mut [i16]` coefficient block.  `vp8_luma_dc_wht` uses the C layout
//! `block[4][4][16]`: the 16 written DCs are at `block[i*64 + j*16]`
//! (`i` = 4x4 block, `j` = row), and `block` must have at least 256
//! elements.  `dc` is 16 `i16` and is zeroed by the function.
//!
//! The separable 2-D (`h{htaps}v{vtaps}`) kernels use a fixed-size stack
//! scratch buffer exactly like the C reference's VLA
//! `tmp_array[(2*SIZE + VTAPS - 1) * SIZE]`, so `h` must not exceed the
//! block height (`8` for the 4-wide chroma kernels, `16` for the 8/16-wide
//! kernels).  FFmpeg's decoder always satisfies this.
//!
//! `vp8_idct_dc_add4y` writes 16 contiguous bytes per row (four 4x4
//! blocks), so its stride must be `>= 16`; `vp8_idct_dc_add4uv` writes 8
//! bytes per row (two 4x4 blocks), so its stride must be `>= 8`.  Smaller
//! strides would make the C reference's sequential 4-byte block writes
//! overlap the next row, which the vector kernels (like the asm) do not
//! reproduce.

use crate::dispatch::{has_sse2, has_ssse3};

/// `subpel_filters[7][6]` from `libavcodec/vp8dsp.c`.
pub const SUBPEL_FILTERS: [[i32; 6]; 7] = [
    [0, 6, 123, 12, 1, 0],
    [2, 11, 108, 36, 8, 1],
    [0, 9, 93, 50, 6, 0],
    [3, 16, 77, 77, 16, 3],
    [0, 6, 50, 93, 9, 0],
    [1, 8, 36, 108, 11, 2],
    [0, 1, 12, 123, 6, 0],
];

/// C `av_clip_uint8`.
#[inline]
fn clip_uint8(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// `subpel_filters[mx - 1]`, clamped (C has UB for out-of-range `mx`).
#[inline]
fn subpel(mx: i32) -> [i32; 6] {
    SUBPEL_FILTERS[(mx - 1).clamp(0, 6) as usize]
}

/// C `MUL_20091(a) = (((a) * 20091) >> 16) + (a)`.
#[inline]
fn mul_20091(a: i32) -> i32 {
    ((a * 20091) >> 16) + a
}

/// C `MUL_35468(a) = (((a) * 35468) >> 16)`.
#[inline]
fn mul_35468(a: i32) -> i32 {
    (a * 35468) >> 16
}

/// True when `buf` covers `[start, end)`.
#[inline]
fn covers(buf: &[u8], start: usize, end: usize) -> bool {
    start <= end && end <= buf.len()
}

/// Source coverage for a horizontal MC kernel of `size` pixels and `taps`
/// (4 or 6) over `h` rows: `[src_off - (taps-1)/2, src_off + (h-1)*stride + size + taps/2)`.
#[inline]
fn h_src_ok(src: &[u8], src_off: usize, stride: usize, h: usize, size: usize, taps: usize) -> bool {
    if h == 0 {
        return true;
    }
    let left = (taps - 1) / 2;
    let right = taps / 2;
    let start = src_off.checked_sub(left).unwrap_or(usize::MAX);
    let end = (h - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(src_off))
        .and_then(|n| n.checked_add(size))
        .and_then(|n| n.checked_add(right));
    matches!(end, Some(end) if covers(src, start, end))
}

/// Source coverage for a vertical MC kernel of `size` pixels and `taps`
/// (4 or 6) over `h` rows: `[src_off - (taps-1)/2*stride, src_off + (h-1+taps/2)*stride + size)`.
#[inline]
fn v_src_ok(src: &[u8], src_off: usize, stride: usize, h: usize, size: usize, taps: usize) -> bool {
    if h == 0 {
        return true;
    }
    let back = ((taps - 1) / 2) as isize;
    let fwd = (taps / 2) as isize;
    let start = (src_off as isize - back * stride as isize) as usize;
    let end = (src_off as isize + (h as isize - 1 + fwd) * stride as isize + size as isize) as usize;
    covers(src, start, end)
}

/// Destination coverage for an MC kernel of `size` pixels over `h` rows.
#[inline]
fn dst_ok(dst: &[u8], dst_off: usize, stride: usize, h: usize, size: usize) -> bool {
    if h == 0 {
        return true;
    }
    let end = (h - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(dst_off))
        .and_then(|n| n.checked_add(size));
    matches!(end, Some(end) if covers(dst, dst_off, end))
}

// ---------------------------------------------------------------------------
// Scalar motion compensation
// ---------------------------------------------------------------------------

/// `put_vp8_pixels{size}_c`: full-pel copy.
macro_rules! scalar_put_pixels {
    ($name:ident, $size:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            _mx: i32,
            _my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            debug_assert!(h_src_ok(src, src_off, src_stride, h, $size, 2));
            for y in 0..h {
                let d = dst_off + y * dst_stride;
                let s = src_off + y * src_stride;
                dst[d..d + $size].copy_from_slice(&src[s..s + $size]);
            }
        }
    };
}

scalar_put_pixels!(put_vp8_pixels4_scalar, 4);
scalar_put_pixels!(put_vp8_pixels8_scalar, 8);
scalar_put_pixels!(put_vp8_pixels16_scalar, 16);

/// `put_vp8_epel{size}_h{taps}_c`: horizontal subpel filter.
macro_rules! scalar_epel_h {
    ($name:ident, $size:expr, $taps:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            _my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            debug_assert!(h_src_ok(src, src_off, src_stride, h, $size, $taps));
            let f = subpel(mx);
            for y in 0..h {
                for x in 0..$size {
                    let s = src_off + y * src_stride + x;
                    let v = if $taps == 4 {
                        f[2] * src[s] as i32
                            - f[1] * src[s - 1] as i32
                            + f[3] * src[s + 1] as i32
                            - f[4] * src[s + 2] as i32
                            + 64
                    } else {
                        f[2] * src[s] as i32
                            - f[1] * src[s - 1] as i32
                            + f[0] * src[s - 2] as i32
                            + f[3] * src[s + 1] as i32
                            - f[4] * src[s + 2] as i32
                            + f[5] * src[s + 3] as i32
                            + 64
                    };
                    dst[dst_off + y * dst_stride + x] = clip_uint8(v >> 7);
                }
            }
        }
    };
}

scalar_epel_h!(put_vp8_epel4_h4_scalar, 4, 4);
scalar_epel_h!(put_vp8_epel4_h6_scalar, 4, 6);
scalar_epel_h!(put_vp8_epel8_h4_scalar, 8, 4);
scalar_epel_h!(put_vp8_epel8_h6_scalar, 8, 6);
scalar_epel_h!(put_vp8_epel16_h6_scalar, 16, 6);

/// `put_vp8_epel{size}_v{taps}_c`: vertical subpel filter.
macro_rules! scalar_epel_v {
    ($name:ident, $size:expr, $taps:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            _mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            debug_assert!(v_src_ok(src, src_off, src_stride, h, $size, $taps));
            let f = subpel(my);
            for y in 0..h {
                for x in 0..$size {
                    let s = src_off + y * src_stride + x;
                    let v = if $taps == 4 {
                        f[2] * src[s] as i32
                            - f[1] * src[s - src_stride] as i32
                            + f[3] * src[s + src_stride] as i32
                            - f[4] * src[s + 2 * src_stride] as i32
                            + 64
                    } else {
                        f[2] * src[s] as i32
                            - f[1] * src[s - src_stride] as i32
                            + f[0] * src[s - 2 * src_stride] as i32
                            + f[3] * src[s + src_stride] as i32
                            - f[4] * src[s + 2 * src_stride] as i32
                            + f[5] * src[s + 3 * src_stride] as i32
                            + 64
                    };
                    dst[dst_off + y * dst_stride + x] = clip_uint8(v >> 7);
                }
            }
        }
    };
}

scalar_epel_v!(put_vp8_epel4_v4_scalar, 4, 4);
scalar_epel_v!(put_vp8_epel4_v6_scalar, 4, 6);
scalar_epel_v!(put_vp8_epel8_v4_scalar, 8, 4);
scalar_epel_v!(put_vp8_epel8_v6_scalar, 8, 6);
scalar_epel_v!(put_vp8_epel16_v6_scalar, 16, 6);

/// `put_vp8_epel{size}_h{htaps}v{vtaps}_c`: separable 2-D subpel filter.
///
/// The C reference runs the horizontal filter into a scratch buffer for
/// `h + vtaps - 1` rows (starting `2 - (vtaps == 4)` rows above `src`),
/// then the vertical filter from `tmp + (2 - (vtaps == 4)) * size`.
macro_rules! scalar_epel_hv {
    ($name:ident, $size:expr, $htaps:expr, $vtaps:expr, $maxh:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            let back = if $vtaps == 4 { 1 } else { 2 };
            debug_assert!(h_src_ok(
                src,
                src_off - back * src_stride,
                src_stride,
                h + $vtaps - 1,
                $size,
                $htaps
            ));
            let mut tmp = [0u8; $size * ($maxh + $vtaps - 1)];
            let fh = subpel(mx);
            // Horizontal pass: h + vtaps - 1 rows.
            for y in 0..h + $vtaps - 1 {
                for x in 0..$size {
                    let s = (src_off as isize + (y as isize - back as isize) * src_stride as isize)
                        as usize
                        + x;
                    let v = if $htaps == 4 {
                        fh[2] * src[s] as i32
                            - fh[1] * src[s - 1] as i32
                            + fh[3] * src[s + 1] as i32
                            - fh[4] * src[s + 2] as i32
                            + 64
                    } else {
                        fh[2] * src[s] as i32
                            - fh[1] * src[s - 1] as i32
                            + fh[0] * src[s - 2] as i32
                            + fh[3] * src[s + 1] as i32
                            - fh[4] * src[s + 2] as i32
                            + fh[5] * src[s + 3] as i32
                            + 64
                    };
                    tmp[y * $size + x] = clip_uint8(v >> 7);
                }
            }
            // Vertical pass: h rows, starting at tmp + back * size.
            let fv = subpel(my);
            let tbase = back * $size;
            for y in 0..h {
                for x in 0..$size {
                    let t = tbase + y * $size + x;
                    let v = if $vtaps == 4 {
                        fv[2] * tmp[t] as i32
                            - fv[1] * tmp[t - $size] as i32
                            + fv[3] * tmp[t + $size] as i32
                            - fv[4] * tmp[t + 2 * $size] as i32
                            + 64
                    } else {
                        fv[2] * tmp[t] as i32
                            - fv[1] * tmp[t - $size] as i32
                            + fv[0] * tmp[t - 2 * $size] as i32
                            + fv[3] * tmp[t + $size] as i32
                            - fv[4] * tmp[t + 2 * $size] as i32
                            + fv[5] * tmp[t + 3 * $size] as i32
                            + 64
                    };
                    dst[dst_off + y * dst_stride + x] = clip_uint8(v >> 7);
                }
            }
        }
    };
}

scalar_epel_hv!(put_vp8_epel4_h4v4_scalar, 4, 4, 4, 8);
scalar_epel_hv!(put_vp8_epel4_h4v6_scalar, 4, 4, 6, 8);
scalar_epel_hv!(put_vp8_epel4_h6v4_scalar, 4, 6, 4, 8);
scalar_epel_hv!(put_vp8_epel4_h6v6_scalar, 4, 6, 6, 8);
scalar_epel_hv!(put_vp8_epel8_h4v4_scalar, 8, 4, 4, 16);
scalar_epel_hv!(put_vp8_epel8_h4v6_scalar, 8, 4, 6, 16);
scalar_epel_hv!(put_vp8_epel8_h6v4_scalar, 8, 6, 4, 16);
scalar_epel_hv!(put_vp8_epel8_h6v6_scalar, 8, 6, 6, 16);
scalar_epel_hv!(put_vp8_epel16_h6v6_scalar, 16, 6, 6, 16);

/// `put_vp8_bilinear{size}_h_c`: `dst[x] = (a*src[x] + b*src[x+1] + 4) >> 3`.
macro_rules! scalar_bilinear_h {
    ($name:ident, $size:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            _my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            debug_assert!(h_src_ok(src, src_off, src_stride, h, $size, 2));
            let a = 8 - mx;
            let b = mx;
            for y in 0..h {
                for x in 0..$size {
                    let s = src_off + y * src_stride + x;
                    dst[dst_off + y * dst_stride + x] =
                        ((a * src[s] as i32 + b * src[s + 1] as i32 + 4) >> 3) as u8;
                }
            }
        }
    };
}

scalar_bilinear_h!(put_vp8_bilinear4_h_scalar, 4);
scalar_bilinear_h!(put_vp8_bilinear8_h_scalar, 8);
scalar_bilinear_h!(put_vp8_bilinear16_h_scalar, 16);

/// `put_vp8_bilinear{size}_v_c`: `dst[x] = (c*src[x] + d*src[x+stride] + 4) >> 3`.
macro_rules! scalar_bilinear_v {
    ($name:ident, $size:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            _mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            debug_assert!(v_src_ok(src, src_off, src_stride, h, $size, 2));
            let c = 8 - my;
            let d = my;
            for y in 0..h {
                for x in 0..$size {
                    let s = src_off + y * src_stride + x;
                    dst[dst_off + y * dst_stride + x] =
                        ((c * src[s] as i32 + d * src[s + src_stride] as i32 + 4) >> 3) as u8;
                }
            }
        }
    };
}

scalar_bilinear_v!(put_vp8_bilinear4_v_scalar, 4);
scalar_bilinear_v!(put_vp8_bilinear8_v_scalar, 8);
scalar_bilinear_v!(put_vp8_bilinear16_v_scalar, 16);

/// `put_vp8_bilinear{size}_hv_c`: horizontal pass into `h + 1` scratch rows,
/// then vertical pass.
macro_rules! scalar_bilinear_hv {
    ($name:ident, $size:expr, $maxh:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            debug_assert!(h_src_ok(src, src_off, src_stride, h + 1, $size, 2));
            let a = 8 - mx;
            let b = mx;
            let c = 8 - my;
            let d = my;
            let mut tmp = [0u8; $size * ($maxh + 1)];
            for y in 0..h + 1 {
                for x in 0..$size {
                    let s = src_off + y * src_stride + x;
                    tmp[y * $size + x] =
                        ((a * src[s] as i32 + b * src[s + 1] as i32 + 4) >> 3) as u8;
                }
            }
            for y in 0..h {
                for x in 0..$size {
                    let t = y * $size + x;
                    dst[dst_off + y * dst_stride + x] = ((c * tmp[t] as i32
                        + d * tmp[t + $size] as i32
                        + 4)
                        >> 3) as u8;
                }
            }
        }
    };
}

scalar_bilinear_hv!(put_vp8_bilinear4_hv_scalar, 4, 8);
scalar_bilinear_hv!(put_vp8_bilinear8_hv_scalar, 8, 16);
scalar_bilinear_hv!(put_vp8_bilinear16_hv_scalar, 16, 16);

// ---------------------------------------------------------------------------
// Scalar inverse transform / WHT
// ---------------------------------------------------------------------------

/// `vp8_idct_add_c`: 4x4 inverse DCT added to the destination, zeroing the
/// 16 coefficients.
pub fn vp8_idct_add_scalar(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst_ok(dst, dst_off, stride, 4, 4));
    let mut tmp = [0i16; 16];
    for i in 0..4 {
        let b0 = block[i] as i32;
        let b1 = block[4 + i] as i32;
        let b2 = block[8 + i] as i32;
        let b3 = block[12 + i] as i32;
        let t0 = b0 + b2;
        let t1 = b0 - b2;
        let t2 = mul_35468(b1) - mul_20091(b3);
        let t3 = mul_20091(b1) + mul_35468(b3);
        block[i] = 0;
        block[4 + i] = 0;
        block[8 + i] = 0;
        block[12 + i] = 0;
        tmp[i * 4 + 0] = (t0 + t3) as i16;
        tmp[i * 4 + 1] = (t1 + t2) as i16;
        tmp[i * 4 + 2] = (t1 - t2) as i16;
        tmp[i * 4 + 3] = (t0 - t3) as i16;
    }
    for i in 0..4 {
        let t0 = tmp[i] as i32 + tmp[8 + i] as i32;
        let t1 = tmp[i] as i32 - tmp[8 + i] as i32;
        let t2 = mul_35468(tmp[4 + i] as i32) - mul_20091(tmp[12 + i] as i32);
        let t3 = mul_20091(tmp[4 + i] as i32) + mul_35468(tmp[12 + i] as i32);
        let o = dst_off + i * stride;
        dst[o] = clip_uint8(dst[o] as i32 + ((t0 + t3 + 4) >> 3));
        dst[o + 1] = clip_uint8(dst[o + 1] as i32 + ((t1 + t2 + 4) >> 3));
        dst[o + 2] = clip_uint8(dst[o + 2] as i32 + ((t1 - t2 + 4) >> 3));
        dst[o + 3] = clip_uint8(dst[o + 3] as i32 + ((t0 - t3 + 4) >> 3));
    }
}

/// `vp8_idct_dc_add_c`: add the DC term to a 4x4 block, zero `block[0]`.
pub fn vp8_idct_dc_add_scalar(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst_ok(dst, dst_off, stride, 4, 4));
    let dc = (block[0] as i32 + 4) >> 3;
    block[0] = 0;
    for i in 0..4 {
        let o = dst_off + i * stride;
        for k in 0..4 {
            dst[o + k] = clip_uint8(dst[o + k] as i32 + dc);
        }
    }
}

/// `vp8_idct_dc_add4y_c`: four 4x4 DC blocks side by side.
pub fn vp8_idct_dc_add4y_scalar(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    block: &mut [[i16; 16]; 4],
) {
    debug_assert!(stride >= 16, "vp8_idct_dc_add4y stride must be >= 16");
    for (i, b) in block.iter_mut().enumerate() {
        vp8_idct_dc_add_scalar(dst, dst_off + i * 4, stride, b);
    }
}

/// `vp8_idct_dc_add4uv_c`: four 4x4 DC blocks in a 2x2 arrangement.
pub fn vp8_idct_dc_add4uv_scalar(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    block: &mut [[i16; 16]; 4],
) {
    debug_assert!(stride >= 8, "vp8_idct_dc_add4uv stride must be >= 8");
    vp8_idct_dc_add_scalar(dst, dst_off, stride, &mut block[0]);
    vp8_idct_dc_add_scalar(dst, dst_off + 4, stride, &mut block[1]);
    vp8_idct_dc_add_scalar(dst, dst_off + 4 * stride, stride, &mut block[2]);
    vp8_idct_dc_add_scalar(dst, dst_off + 4 * stride + 4, stride, &mut block[3]);
}

/// `vp8_luma_dc_wht_c`: 4x4 Hadamard transform of the 16 luma DCs.
///
/// `block` uses the C `int16_t block[4][4][16]` layout: the 16 written DCs
/// are at `block[i*64 + j*16]` (`i` = 4x4 block, `j` = row).  `dc` is
/// zeroed.
pub fn vp8_luma_dc_wht_scalar(block: &mut [i16], dc: &mut [i16; 16]) {
    debug_assert!(block.len() >= 256);
    for i in 0..4 {
        let d0 = dc[i] as i32;
        let d1 = dc[4 + i] as i32;
        let d2 = dc[8 + i] as i32;
        let d3 = dc[12 + i] as i32;
        let t0 = d0 + d3;
        let t1 = d1 + d2;
        let t2 = d1 - d2;
        let t3 = d0 - d3;
        dc[i] = (t0 + t1) as i16;
        dc[4 + i] = (t3 + t2) as i16;
        dc[8 + i] = (t0 - t1) as i16;
        dc[12 + i] = (t3 - t2) as i16;
    }
    for i in 0..4 {
        let t0 = dc[i * 4] as i32 + dc[i * 4 + 3] as i32 + 3;
        let t1 = dc[i * 4 + 1] as i32 + dc[i * 4 + 2] as i32;
        let t2 = dc[i * 4 + 1] as i32 - dc[i * 4 + 2] as i32;
        let t3 = dc[i * 4] as i32 - dc[i * 4 + 3] as i32 + 3;
        dc[i * 4] = 0;
        dc[i * 4 + 1] = 0;
        dc[i * 4 + 2] = 0;
        dc[i * 4 + 3] = 0;
        block[i * 64 + 0 * 16] = ((t0 + t1) >> 3) as i16;
        block[i * 64 + 1 * 16] = ((t3 + t2) >> 3) as i16;
        block[i * 64 + 2 * 16] = ((t0 - t1) >> 3) as i16;
        block[i * 64 + 3 * 16] = ((t3 - t2) >> 3) as i16;
    }
}

/// `vp8_luma_dc_wht_dc_c`: the DC-only fast path of the WHT.
pub fn vp8_luma_dc_wht_dc_scalar(block: &mut [i16], dc: &mut [i16; 16]) {
    debug_assert!(block.len() >= 256);
    let val = (dc[0] as i32 + 3) >> 3;
    dc[0] = 0;
    for i in 0..4 {
        for j in 0..4 {
            block[i * 64 + j * 16] = val as i16;
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD motion compensation (x86_64)
// ---------------------------------------------------------------------------

/// Build a 16-byte vector of 8 signed byte pairs `(a, b)` for `pmaddubsw`
/// (low byte = first operand, high byte = second operand).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn pair_vec(a: i32, b: i32) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::_mm_set1_epi16;
    // SAFETY: SSE2 is enabled; `_mm_set1_epi16` is a register-only intrinsic.
    let a = a as u8;
    let b = b as i8;
    _mm_set1_epi16((a as i16) | ((b as i16) << 8))
}

/// `filter4_h4_shuf` from the asm: pairs `(s[x-1], s[x])` then
/// `(s[x+1], s[x+2])` for 4 outputs, from an 8-byte load at `s-1`.
#[cfg(target_arch = "x86_64")]
static SHUF_H4_4: [u8; 16] = [0, 1, 1, 2, 2, 3, 3, 4, 2, 3, 3, 4, 4, 5, 5, 6];
/// `filter4_h6_shuf`: pairs for the 4-wide 6-tap kernel.
#[cfg(target_arch = "x86_64")]
static SHUF_H6_4: [u8; 16] = [1, 3, 2, 4, 3, 5, 4, 6, 2, 4, 3, 5, 4, 6, 5, 7];
/// `filter_h4_shuf1`: pairs `(s[x-1], s[x+1])` for 8 outputs.
#[cfg(target_arch = "x86_64")]
static SHUF_H4_8A: [u8; 16] = [0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9];
/// `filter_h4_shuf2`: pairs `(s[x], s[x+2])` for 8 outputs.
#[cfg(target_arch = "x86_64")]
static SHUF_H4_8B: [u8; 16] = [1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10];
/// `filter_h6_shuf1`: pairs `(s[x-2], s[x+1])` for 8 outputs.
#[cfg(target_arch = "x86_64")]
static SHUF_H6_8A: [u8; 16] = [0, 3, 1, 4, 2, 5, 3, 6, 4, 7, 5, 8, 6, 9, 7, 10];
/// `filter_h6_shuf2`: pairs `(s[x-1], s[x+2])` for 8 outputs.
#[cfg(target_arch = "x86_64")]
static SHUF_H6_8B: [u8; 16] = [1, 4, 2, 5, 3, 6, 4, 7, 5, 8, 6, 9, 7, 10, 8, 11];
/// `filter_h6_shuf3`: pairs `(s[x], s[x+3])` for 8 outputs.
#[cfg(target_arch = "x86_64")]
static SHUF_H6_8C: [u8; 16] = [2, 5, 3, 6, 4, 7, 5, 8, 6, 9, 7, 10, 8, 11, 9, 12];
/// `filter_h2_shuf`: pairs `(s[x], s[x+1])` for 8 outputs.
#[cfg(target_arch = "x86_64")]
static SHUF_H2_8: [u8; 16] = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8];

/// `ff_put_vp8_pixels8_sse2`: 8-byte copy, two rows per iteration.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn put_vp8_pixels8_sse2(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `dst`/`src` valid for the rows
    // written/read (8 bytes each); unaligned loads/stores only.
    unsafe {
        let mut y = 0;
        while y + 2 <= h {
            let s = src.add(y * src_stride);
            let v0 = _mm_loadl_epi64(s as *const __m128i);
            let v1 = _mm_loadl_epi64(s.add(src_stride) as *const __m128i);
            let d = dst.add(y * dst_stride);
            _mm_storel_epi64(d as *mut __m128i, v0);
            _mm_storel_epi64(d.add(dst_stride) as *mut __m128i, v1);
            y += 2;
        }
        while y < h {
            let v = _mm_loadl_epi64(src.add(y * src_stride) as *const __m128i);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, v);
            y += 1;
        }
    }
}

/// `ff_put_vp8_pixels16_sse`: 16-byte copy, two rows per iteration.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
unsafe fn put_vp8_pixels16_sse(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE enabled by the caller; `dst`/`src` valid for the rows
    // written/read (16 bytes each); unaligned loads/stores only.
    unsafe {
        let mut y = 0;
        while y + 2 <= h {
            let s = src.add(y * src_stride);
            let v0 = _mm_loadu_si128(s as *const __m128i);
            let v1 = _mm_loadu_si128(s.add(src_stride) as *const __m128i);
            let d = dst.add(y * dst_stride);
            _mm_storeu_si128(d as *mut __m128i, v0);
            _mm_storeu_si128(d.add(dst_stride) as *mut __m128i, v1);
            y += 2;
        }
        while y < h {
            let v = _mm_loadu_si128(src.add(y * src_stride) as *const __m128i);
            _mm_storeu_si128(dst.add(y * dst_stride) as *mut __m128i, v);
            y += 1;
        }
    }
}

/// `ff_put_vp8_epel8_h6_ssse3`: 8-wide 6-tap horizontal subpel filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_epel8_h6_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 16-byte loads at
    // `src + y*stride - 2`; `dst` valid for 8-byte stores.
    unsafe {
        let f = subpel(mx);
        let c1 = pair_vec(f[0], f[3]);
        let c2 = pair_vec(-f[1], -f[4]);
        let c3 = pair_vec(f[2], f[5]);
        let shuf1 = _mm_loadu_si128(SHUF_H6_8A.as_ptr() as *const __m128i);
        let shuf2 = _mm_loadu_si128(SHUF_H6_8B.as_ptr() as *const __m128i);
        let shuf3 = _mm_loadu_si128(SHUF_H6_8C.as_ptr() as *const __m128i);
        let round = _mm_set1_epi16(256);
        for y in 0..h {
            let s = src.add(y * src_stride);
            let v = _mm_loadu_si128(s.sub(2) as *const __m128i);
            let a = _mm_maddubs_epi16(_mm_shuffle_epi8(v, shuf1), c1);
            let b = _mm_maddubs_epi16(_mm_shuffle_epi8(v, shuf2), c2);
            let c = _mm_maddubs_epi16(_mm_shuffle_epi8(v, shuf3), c3);
            let r = _mm_add_epi16(a, b);
            let r = _mm_adds_epi16(r, c);
            let r = _mm_mulhrs_epi16(r, round);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

/// `ff_put_vp8_epel8_h4_ssse3`: 8-wide 4-tap horizontal subpel filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_epel8_h4_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 16-byte loads at
    // `src + y*stride - 1`; `dst` valid for 8-byte stores.
    unsafe {
        let f = subpel(mx);
        let c1 = pair_vec(-f[1], f[3]);
        let c2 = pair_vec(f[2], -f[4]);
        let shuf1 = _mm_loadu_si128(SHUF_H4_8A.as_ptr() as *const __m128i);
        let shuf2 = _mm_loadu_si128(SHUF_H4_8B.as_ptr() as *const __m128i);
        let round = _mm_set1_epi16(256);
        for y in 0..h {
            let s = src.add(y * src_stride);
            let v = _mm_loadu_si128(s.sub(1) as *const __m128i);
            let a = _mm_maddubs_epi16(_mm_shuffle_epi8(v, shuf1), c1);
            let b = _mm_maddubs_epi16(_mm_shuffle_epi8(v, shuf2), c2);
            let r = _mm_adds_epi16(a, b);
            let r = _mm_mulhrs_epi16(r, round);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

/// Load 8 `u8` at `p` and sign-extend them to two 4-lane `i32` vectors.
///
/// The upstream SSE2 epel asm accumulates the tap sum in wrapping 16-bit
/// lanes (`pmullw`/`paddw`), which overflows for extreme pixels (the 6-tap
/// sum reaches 40800 > i16::MAX).  This port keeps the sum in 32-bit lanes
/// so it matches the C `int` arithmetic for every input.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load_u8x8_i32(
    p: *const u8,
    zero: core::arch::x86_64::__m128i,
) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `p` valid for 8 bytes.
    unsafe {
        let v = _mm_loadl_epi64(p as *const __m128i);
        let lo = _mm_unpacklo_epi8(v, zero);
        let sign = _mm_cmpgt_epi16(zero, lo);
        let a = _mm_unpacklo_epi16(lo, sign);
        let b = _mm_unpackhi_epi16(lo, sign);
        (a, b)
    }
}

/// `ff_put_vp8_epel8_h6_sse2`: 8-wide 6-tap horizontal, SSE2, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn put_vp8_epel8_h6_sse2(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `src` valid for 8-byte loads at
    // `src + y*stride - 2 .. +3`; `dst` valid for 8-byte stores.
    unsafe {
        let f = subpel(mx);
        let zero = _mm_setzero_si128();
        let round = _mm_set1_epi32(64);
        let c0 = _mm_set1_epi32(f[0]);
        let c1 = _mm_set1_epi32(f[1]);
        let c2 = _mm_set1_epi32(f[2]);
        let c3 = _mm_set1_epi32(f[3]);
        let c4 = _mm_set1_epi32(f[4]);
        let c5 = _mm_set1_epi32(f[5]);
        macro_rules! sum6 {
            ($s0:expr, $s1:expr, $s2:expr, $s3:expr, $s4:expr, $s5:expr) => {{
                // C: F2*s2 - F1*s1 + F0*s0 + F3*s3 - F4*s4 + F5*s5 + 64.
                let r = _mm_add_epi32(round, mullo_epi32_sse2($s2, c2));
                let r = _mm_sub_epi32(r, mullo_epi32_sse2($s1, c1));
                let r = _mm_add_epi32(r, mullo_epi32_sse2($s0, c0));
                let r = _mm_add_epi32(r, mullo_epi32_sse2($s3, c3));
                let r = _mm_sub_epi32(r, mullo_epi32_sse2($s4, c4));
                let r = _mm_add_epi32(r, mullo_epi32_sse2($s5, c5));
                _mm_srai_epi32(r, 7)
            }};
        }
        for y in 0..h {
            let s = src.add(y * src_stride);
            let (s0a, s0b) = load_u8x8_i32(s.sub(2), zero);
            let (s1a, s1b) = load_u8x8_i32(s.sub(1), zero);
            let (s2a, s2b) = load_u8x8_i32(s, zero);
            let (s3a, s3b) = load_u8x8_i32(s.add(1), zero);
            let (s4a, s4b) = load_u8x8_i32(s.add(2), zero);
            let (s5a, s5b) = load_u8x8_i32(s.add(3), zero);
            let ra = sum6!(s0a, s1a, s2a, s3a, s4a, s5a);
            let rb = sum6!(s0b, s1b, s2b, s3b, s4b, s5b);
            let r = _mm_packs_epi32(ra, rb);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

/// `ff_put_vp8_epel8_h4_sse2`: 8-wide 4-tap horizontal, SSE2, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn put_vp8_epel8_h4_sse2(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `src` valid for 8-byte loads at
    // `src + y*stride - 1 .. +2`; `dst` valid for 8-byte stores.
    unsafe {
        let f = subpel(mx);
        let zero = _mm_setzero_si128();
        let round = _mm_set1_epi32(64);
        let c1 = _mm_set1_epi32(f[1]);
        let c2 = _mm_set1_epi32(f[2]);
        let c3 = _mm_set1_epi32(f[3]);
        let c4 = _mm_set1_epi32(f[4]);
        macro_rules! sum4 {
            ($s0:expr, $s1:expr, $s2:expr, $s3:expr) => {{
                // C: F2*s1 - F1*s0 + F3*s2 - F4*s3 + 64.
                let r = _mm_add_epi32(round, mullo_epi32_sse2($s1, c2));
                let r = _mm_sub_epi32(r, mullo_epi32_sse2($s0, c1));
                let r = _mm_add_epi32(r, mullo_epi32_sse2($s2, c3));
                let r = _mm_sub_epi32(r, mullo_epi32_sse2($s3, c4));
                _mm_srai_epi32(r, 7)
            }};
        }
        for y in 0..h {
            let s = src.add(y * src_stride);
            let (s0a, s0b) = load_u8x8_i32(s.sub(1), zero);
            let (s1a, s1b) = load_u8x8_i32(s, zero);
            let (s2a, s2b) = load_u8x8_i32(s.add(1), zero);
            let (s3a, s3b) = load_u8x8_i32(s.add(2), zero);
            let ra = sum4!(s0a, s1a, s2a, s3a);
            let rb = sum4!(s0b, s1b, s2b, s3b);
            let r = _mm_packs_epi32(ra, rb);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

/// `ff_put_vp8_epel4_h4_ssse3`: 4-wide 4-tap horizontal subpel filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_epel4_h4_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for an 8-byte load at
    // `src + y*stride - 1`; `dst` valid for a 4-byte store.
    unsafe {
        let f = subpel(mx);
        let shuf = _mm_loadu_si128(SHUF_H4_4.as_ptr() as *const __m128i);
        let c = _mm_setr_epi8(
            -f[1] as i8, f[2] as i8, -f[1] as i8, f[2] as i8, -f[1] as i8, f[2] as i8, -f[1] as i8,
            f[2] as i8, f[3] as i8, -f[4] as i8, f[3] as i8, -f[4] as i8, f[3] as i8, -f[4] as i8,
            f[3] as i8, -f[4] as i8,
        );
        let round = _mm_set1_epi16(256);
        for y in 0..h {
            let s = src.add(y * src_stride);
            let v = _mm_loadl_epi64(s.sub(1) as *const __m128i);
            let a = _mm_maddubs_epi16(_mm_shuffle_epi8(v, shuf), c);
            let b = _mm_unpackhi_epi64(a, a);
            let r = _mm_adds_epi16(a, b);
            let r = _mm_mulhrs_epi16(r, round);
            let r = _mm_packus_epi16(r, r);
            let r = _mm_cvtsi128_si32(r);
            std::ptr::write_unaligned(dst.add(y * dst_stride) as *mut i32, r);
        }
    }
}

/// `ff_put_vp8_epel4_h6_ssse3`: 4-wide 6-tap horizontal subpel filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_epel4_h6_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 8-byte loads at
    // `src + y*stride - 2 .. +1`; `dst` valid for a 4-byte store.
    unsafe {
        let f = subpel(mx);
        let shuf = _mm_loadu_si128(SHUF_H6_4.as_ptr() as *const __m128i);
        let c4 = pair_vec(f[0], -f[1]);
        let c5 = _mm_setr_epi8(
            f[2] as i8, -f[4] as i8, f[2] as i8, -f[4] as i8, f[2] as i8, -f[4] as i8, f[2] as i8,
            -f[4] as i8, f[3] as i8, f[5] as i8, f[3] as i8, f[5] as i8, f[3] as i8, f[5] as i8,
            f[3] as i8, f[5] as i8,
        );
        let round = _mm_set1_epi16(256);
        for y in 0..h {
            let s = src.add(y * src_stride);
            let v0 = _mm_loadl_epi64(s.sub(2) as *const __m128i);
            let v1 = _mm_loadl_epi64(s.sub(1) as *const __m128i);
            let m0 = _mm_unpacklo_epi8(v0, v1);
            let m1 = _mm_shuffle_epi8(v1, shuf);
            let a = _mm_maddubs_epi16(m0, c4);
            let b = _mm_maddubs_epi16(m1, c5);
            let high = _mm_unpackhi_epi64(b, b);
            let r = _mm_add_epi16(a, b);
            let r = _mm_adds_epi16(r, high);
            let r = _mm_mulhrs_epi16(r, round);
            let r = _mm_packus_epi16(r, r);
            let r = _mm_cvtsi128_si32(r);
            std::ptr::write_unaligned(dst.add(y * dst_stride) as *mut i32, r);
        }
    }
}

/// `ff_put_vp8_epel8_v4_ssse3`: 8-wide 4-tap vertical subpel filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_epel8_v4_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    my: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 8-byte loads on
    // rows `y-1 .. y+2`; `dst` valid for 8-byte stores.
    unsafe {
        let f = subpel(my);
        let c1 = pair_vec(-f[1], f[3]);
        let c2 = pair_vec(f[2], -f[4]);
        let round = _mm_set1_epi16(256);
        let base = src.sub(src_stride);
        for y in 0..h {
            let p = base.add(y * src_stride);
            let a = _mm_loadl_epi64(p as *const __m128i);
            let b = _mm_loadl_epi64(p.add(2 * src_stride) as *const __m128i);
            let ab = _mm_unpacklo_epi8(a, b);
            let c = _mm_loadl_epi64(p.add(src_stride) as *const __m128i);
            let d = _mm_loadl_epi64(p.add(3 * src_stride) as *const __m128i);
            let cd = _mm_unpacklo_epi8(c, d);
            let r = _mm_maddubs_epi16(ab, c1);
            let r2 = _mm_maddubs_epi16(cd, c2);
            let r = _mm_adds_epi16(r, r2);
            let r = _mm_mulhrs_epi16(r, round);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

/// `ff_put_vp8_epel8_v6_ssse3`: 8-wide 6-tap vertical subpel filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_epel8_v6_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    my: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 8-byte loads on
    // rows `y-2 .. y+3`; `dst` valid for 8-byte stores.
    unsafe {
        let f = subpel(my);
        let c1 = pair_vec(f[0], f[3]);
        let c2 = pair_vec(-f[1], -f[4]);
        let c3 = pair_vec(f[2], f[5]);
        let round = _mm_set1_epi16(256);
        let base = src.sub(2 * src_stride);
        for y in 0..h {
            let p = base.add(y * src_stride);
            let a = _mm_loadl_epi64(p as *const __m128i);
            let b = _mm_loadl_epi64(p.add(3 * src_stride) as *const __m128i);
            let ab = _mm_unpacklo_epi8(a, b);
            let c = _mm_loadl_epi64(p.add(src_stride) as *const __m128i);
            let d = _mm_loadl_epi64(p.add(4 * src_stride) as *const __m128i);
            let cd = _mm_unpacklo_epi8(c, d);
            let e = _mm_loadl_epi64(p.add(2 * src_stride) as *const __m128i);
            let g = _mm_loadl_epi64(p.add(5 * src_stride) as *const __m128i);
            let eg = _mm_unpacklo_epi8(e, g);
            let r = _mm_maddubs_epi16(ab, c1);
            let r2 = _mm_maddubs_epi16(cd, c2);
            let r3 = _mm_maddubs_epi16(eg, c3);
            let r = _mm_add_epi16(r, r2);
            let r = _mm_adds_epi16(r, r3);
            let r = _mm_mulhrs_epi16(r, round);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

/// `ff_put_vp8_epel4_v4_ssse3`: 4-wide 4-tap vertical subpel filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_epel4_v4_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    my: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 4-byte loads on
    // rows `y-1 .. y+2`; `dst` valid for a 4-byte store.
    unsafe {
        let f = subpel(my);
        let c1 = pair_vec(-f[1], f[3]);
        let c2 = pair_vec(f[2], -f[4]);
        let round = _mm_set1_epi16(256);
        let base = src.sub(src_stride);
        for y in 0..h {
            let p = base.add(y * src_stride);
            let a = _mm_cvtsi32_si128(std::ptr::read_unaligned(p as *const i32));
            let b = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                p.add(2 * src_stride) as *const i32,
            ));
            let ab = _mm_unpacklo_epi8(a, b);
            let c = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                p.add(src_stride) as *const i32,
            ));
            let d = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                p.add(3 * src_stride) as *const i32,
            ));
            let cd = _mm_unpacklo_epi8(c, d);
            let r = _mm_maddubs_epi16(ab, c1);
            let r2 = _mm_maddubs_epi16(cd, c2);
            let r = _mm_adds_epi16(r, r2);
            let r = _mm_mulhrs_epi16(r, round);
            let r = _mm_packus_epi16(r, r);
            let r = _mm_cvtsi128_si32(r);
            std::ptr::write_unaligned(dst.add(y * dst_stride) as *mut i32, r);
        }
    }
}

/// `ff_put_vp8_epel4_v6_ssse3`: 4-wide 6-tap vertical subpel filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_epel4_v6_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    my: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 4-byte loads on
    // rows `y-2 .. y+3`; `dst` valid for a 4-byte store.
    unsafe {
        let f = subpel(my);
        let c1 = pair_vec(f[0], f[3]);
        let c2 = pair_vec(-f[1], -f[4]);
        let c3 = pair_vec(f[2], f[5]);
        let round = _mm_set1_epi16(256);
        let base = src.sub(2 * src_stride);
        for y in 0..h {
            let p = base.add(y * src_stride);
            let a = _mm_cvtsi32_si128(std::ptr::read_unaligned(p as *const i32));
            let b = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                p.add(3 * src_stride) as *const i32,
            ));
            let ab = _mm_unpacklo_epi8(a, b);
            let c = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                p.add(src_stride) as *const i32,
            ));
            let d = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                p.add(4 * src_stride) as *const i32,
            ));
            let cd = _mm_unpacklo_epi8(c, d);
            let e = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                p.add(2 * src_stride) as *const i32,
            ));
            let g = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                p.add(5 * src_stride) as *const i32,
            ));
            let eg = _mm_unpacklo_epi8(e, g);
            let r = _mm_maddubs_epi16(ab, c1);
            let r2 = _mm_maddubs_epi16(cd, c2);
            let r3 = _mm_maddubs_epi16(eg, c3);
            let r = _mm_add_epi16(r, r2);
            let r = _mm_adds_epi16(r, r3);
            let r = _mm_mulhrs_epi16(r, round);
            let r = _mm_packus_epi16(r, r);
            let r = _mm_cvtsi128_si32(r);
            std::ptr::write_unaligned(dst.add(y * dst_stride) as *mut i32, r);
        }
    }
}

/// `ff_put_vp8_bilinear8_h_ssse3`: 8-wide horizontal bilinear.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_bilinear8_h_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 16-byte loads at
    // `src + y*stride`; `dst` valid for 8-byte stores.
    unsafe {
        let c = pair_vec(8 - mx, mx);
        let shuf = _mm_loadu_si128(SHUF_H2_8.as_ptr() as *const __m128i);
        let zero = _mm_setzero_si128();
        for y in 0..h {
            let s = src.add(y * src_stride);
            let v = _mm_loadu_si128(s as *const __m128i);
            let a = _mm_maddubs_epi16(_mm_shuffle_epi8(v, shuf), c);
            let a = _mm_srai_epi16(a, 2);
            let a = _mm_avg_epu16(a, zero);
            let a = _mm_packus_epi16(a, a);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, a);
        }
    }
}

/// `ff_put_vp8_bilinear8_v_ssse3`: 8-wide vertical bilinear.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_bilinear8_v_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    my: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 8-byte loads on
    // rows `y .. y+1`; `dst` valid for 8-byte stores.
    unsafe {
        let c = pair_vec(8 - my, my);
        let zero = _mm_setzero_si128();
        for y in 0..h {
            let s = src.add(y * src_stride);
            let a = _mm_loadl_epi64(s as *const __m128i);
            let b = _mm_loadl_epi64(s.add(src_stride) as *const __m128i);
            let ab = _mm_unpacklo_epi8(a, b);
            let r = _mm_maddubs_epi16(ab, c);
            let r = _mm_srai_epi16(r, 2);
            let r = _mm_avg_epu16(r, zero);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

/// `ff_put_vp8_bilinear4_h_ssse3`: 4-wide horizontal bilinear.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_bilinear4_h_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 8-byte loads at
    // `src + y*stride`; `dst` valid for a 4-byte store.
    unsafe {
        let c = pair_vec(8 - mx, mx);
        let zero = _mm_setzero_si128();
        for y in 0..h {
            let s = src.add(y * src_stride);
            let a = _mm_loadl_epi64(s as *const __m128i);
            let b = _mm_loadl_epi64(s.add(1) as *const __m128i);
            let ab = _mm_unpacklo_epi8(a, b);
            let r = _mm_maddubs_epi16(ab, c);
            let r = _mm_srai_epi16(r, 2);
            let r = _mm_avg_epu16(r, zero);
            let r = _mm_packus_epi16(r, r);
            let r = _mm_cvtsi128_si32(r);
            std::ptr::write_unaligned(dst.add(y * dst_stride) as *mut i32, r);
        }
    }
}

/// `ff_put_vp8_bilinear4_v_ssse3`: 4-wide vertical bilinear.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn put_vp8_bilinear4_v_ssse3(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    my: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 enabled by the caller; `src` valid for 4-byte loads on
    // rows `y .. y+1`; `dst` valid for a 4-byte store.
    unsafe {
        let c = pair_vec(8 - my, my);
        let zero = _mm_setzero_si128();
        for y in 0..h {
            let s = src.add(y * src_stride);
            let a = _mm_cvtsi32_si128(std::ptr::read_unaligned(s as *const i32));
            let b = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                s.add(src_stride) as *const i32,
            ));
            let ab = _mm_unpacklo_epi8(a, b);
            let r = _mm_maddubs_epi16(ab, c);
            let r = _mm_srai_epi16(r, 2);
            let r = _mm_avg_epu16(r, zero);
            let r = _mm_packus_epi16(r, r);
            let r = _mm_cvtsi128_si32(r);
            std::ptr::write_unaligned(dst.add(y * dst_stride) as *mut i32, r);
        }
    }
}

/// `ff_put_vp8_bilinear8_h_sse2`: 8-wide horizontal bilinear, SSE2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn put_vp8_bilinear8_h_sse2(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    mx: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `src` valid for 8-byte loads at
    // `src + y*stride`; `dst` valid for 8-byte stores.
    unsafe {
        let zero = _mm_setzero_si128();
        let a = _mm_set1_epi16((8 - mx) as i16);
        let b = _mm_set1_epi16(mx as i16);
        let four = _mm_set1_epi16(4);
        for y in 0..h {
            let s = src.add(y * src_stride);
            let v = _mm_loadl_epi64(s as *const __m128i);
            let v0 = _mm_unpacklo_epi8(v, zero);
            let v1 = _mm_unpacklo_epi8(_mm_loadl_epi64(s.add(1) as *const __m128i), zero);
            let r = _mm_add_epi16(_mm_mullo_epi16(v0, a), _mm_mullo_epi16(v1, b));
            let r = _mm_add_epi16(r, four);
            let r = _mm_srai_epi16(r, 3);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

/// `ff_put_vp8_bilinear8_v_sse2`: 8-wide vertical bilinear, SSE2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn put_vp8_bilinear8_v_sse2(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    h: usize,
    my: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `src` valid for 8-byte loads on
    // rows `y .. y+1`; `dst` valid for 8-byte stores.
    unsafe {
        let zero = _mm_setzero_si128();
        let c = _mm_set1_epi16((8 - my) as i16);
        let d = _mm_set1_epi16(my as i16);
        let four = _mm_set1_epi16(4);
        for y in 0..h {
            let s = src.add(y * src_stride);
            let v0 = _mm_unpacklo_epi8(_mm_loadl_epi64(s as *const __m128i), zero);
            let v1 = _mm_unpacklo_epi8(
                _mm_loadl_epi64(s.add(src_stride) as *const __m128i),
                zero,
            );
            let r = _mm_add_epi16(_mm_mullo_epi16(v0, c), _mm_mullo_epi16(v1, d));
            let r = _mm_add_epi16(r, four);
            let r = _mm_srai_epi16(r, 3);
            let r = _mm_packus_epi16(r, r);
            _mm_storel_epi64(dst.add(y * dst_stride) as *mut __m128i, r);
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD inverse transform / WHT (x86_64, SSE2, 32-bit lanes)
// ---------------------------------------------------------------------------

/// Sign-extend the low 4 `i16` of `p` to 4 `i32`.
///
/// `punpcklbw(x, psraw(x,15))` interleaves each word with its sign mask,
/// which is the standard SSE2 `cvtepi16_epi32` idiom.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load_i16x4_i32(p: *const i16) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `p` valid for 4 `i16` (8 bytes).
    unsafe {
        let x = _mm_loadl_epi64(p as *const __m128i);
        let sign = _mm_srai_epi16(x, 15);
        _mm_unpacklo_epi16(x, sign)
    }
}

/// Sign-extend the low 4 `i16` of a register to 4 `i32`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn sign_extend_i16x4(x: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    let sign = _mm_srai_epi16(x, 15);
    _mm_unpacklo_epi16(x, sign)
}

/// Truncate 4 `i32` lanes to 4 `i16` (two's-complement wrap, like C's
/// `int16_t` store), returning them in the low 4 words with the high 4
/// words zeroed.
///
/// `psrai(pslli(x,16),16)` sign-extends the low 16 bits of each lane, so
/// the following `packssdw` never saturates.  The high half is zeroed so
/// the `unpackhi`-based 4x4 transpose only sees the 4 valid lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn trunc_i32_i16(x: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    let y = _mm_srai_epi32(_mm_slli_epi32(x, 16), 16);
    let p = _mm_packs_epi32(y, y);
    _mm_unpacklo_epi64(p, _mm_setzero_si128())
}

/// 4x4 transpose of `i16` vectors whose 4 elements live in the low 64
/// bits (the high 64 bits are ignored).
///
/// `unpacklo_epi16` interleaves all four elements of each operand; the
/// two `unpack*_epi32` results then hold rows 0/1 and 2/3 in their low
/// and high 64-bit halves, which are split with `unpack*_epi64`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose4x4_i16(
    a: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
    c: core::arch::x86_64::__m128i,
    d: core::arch::x86_64::__m128i,
) -> (
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    let t0 = _mm_unpacklo_epi16(a, b);
    let t1 = _mm_unpacklo_epi16(c, d);
    let u0 = _mm_unpacklo_epi32(t0, t1);
    let u1 = _mm_unpackhi_epi32(t0, t1);
    let r0 = _mm_unpacklo_epi64(u0, u0);
    let r1 = _mm_unpackhi_epi64(u0, u0);
    let r2 = _mm_unpacklo_epi64(u1, u1);
    let r3 = _mm_unpackhi_epi64(u1, u1);
    (r0, r1, r2, r3)
}

/// 4x4 transpose of `i32` vectors.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose4x4_i32(
    a: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
    c: core::arch::x86_64::__m128i,
    d: core::arch::x86_64::__m128i,
) -> (
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    let t0 = _mm_unpacklo_epi32(a, b);
    let t1 = _mm_unpacklo_epi32(c, d);
    let r0 = _mm_unpacklo_epi64(t0, t1);
    let r1 = _mm_unpackhi_epi64(t0, t1);
    let t2 = _mm_unpackhi_epi32(a, b);
    let t3 = _mm_unpackhi_epi32(c, d);
    let r2 = _mm_unpacklo_epi64(t2, t3);
    let r3 = _mm_unpackhi_epi64(t2, t3);
    (r0, r1, r2, r3)
}

/// SSE2 `_mm_mullo_epi32` (the intrinsic is SSE4.1): the low 32 bits of
/// each 32-bit product, via two `pmuludq` (even lanes) + shuffles.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn mullo_epi32_sse2(
    a: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    unsafe {
        let even = _mm_mul_epi32(a, b);
        let a_odd = _mm_shuffle_epi32(a, 0xF5);
        let odd = _mm_mul_epi32(a_odd, b);
        let even_lo = _mm_shuffle_epi32(even, 0x08);
        let odd_lo = _mm_shuffle_epi32(odd, 0x08);
        _mm_unpacklo_epi32(even_lo, odd_lo)
    }
}

/// Vector `MUL_20091(a) = ((a*20091)>>16) + a` on 4 `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn mul_20091_v(x: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    unsafe {
        let p = mullo_epi32_sse2(x, _mm_set1_epi32(20091));
        let s = _mm_srai_epi32(p, 16);
        _mm_add_epi32(s, x)
    }
}

/// Vector `MUL_35468(a) = (a*35468)>>16` on 4 `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn mul_35468_v(x: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    unsafe {
        let p = mullo_epi32_sse2(x, _mm_set1_epi32(35468));
        _mm_srai_epi32(p, 16)
    }
}

/// `ff_vp8_idct_add_sse`: 4x4 inverse DCT added to the destination,
/// zeroing the 16 coefficients.  32-bit lanes reproduce C for every `i16`
/// input (see the module docs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vp8_idct_add_sse2(dst: *mut u8, dst_stride: usize, block: *mut i16) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `block` valid for 16 `i16`
    // (read+write); `dst` valid for 4 rows of 4 bytes.
    unsafe {
        let b0 = load_i16x4_i32(block);
        let b1 = load_i16x4_i32(block.add(4));
        let b2 = load_i16x4_i32(block.add(8));
        let b3 = load_i16x4_i32(block.add(12));
        _mm_storeu_si128(block as *mut __m128i, _mm_setzero_si128());
        _mm_storeu_si128(block.add(8) as *mut __m128i, _mm_setzero_si128());

        let t0 = _mm_add_epi32(b0, b2);
        let t1 = _mm_sub_epi32(b0, b2);
        let t2 = _mm_sub_epi32(mul_35468_v(b1), mul_20091_v(b3));
        let t3 = _mm_add_epi32(mul_20091_v(b1), mul_35468_v(b3));
        let r0 = trunc_i32_i16(_mm_add_epi32(t0, t3));
        let r1 = trunc_i32_i16(_mm_add_epi32(t1, t2));
        let r2 = trunc_i32_i16(_mm_sub_epi32(t1, t2));
        let r3 = trunc_i32_i16(_mm_sub_epi32(t0, t3));
        let (t0, t1, t2, t3) = transpose4x4_i16(r0, r1, r2, r3);

        let b0 = sign_extend_i16x4(t0);
        let b1 = sign_extend_i16x4(t1);
        let b2 = sign_extend_i16x4(t2);
        let b3 = sign_extend_i16x4(t3);
        let t0 = _mm_add_epi32(b0, b2);
        let t1 = _mm_sub_epi32(b0, b2);
        let t2 = _mm_sub_epi32(mul_35468_v(b1), mul_20091_v(b3));
        let t3 = _mm_add_epi32(mul_20091_v(b1), mul_35468_v(b3));
        let four = _mm_set1_epi32(4);
        let s0 = trunc_i32_i16(_mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(t0, t3), four), 3));
        let s1 = trunc_i32_i16(_mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(t1, t2), four), 3));
        let s2 = trunc_i32_i16(_mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(t1, t2), four), 3));
        let s3 = trunc_i32_i16(_mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(t0, t3), four), 3));
        let (s0, s1, s2, s3) = transpose4x4_i16(s0, s1, s2, s3);
        let rows = [s0, s1, s2, s3];
        let zero = _mm_setzero_si128();
        for i in 0..4 {
            let d = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                dst.add(i * dst_stride) as *const i32,
            ));
            let d = _mm_unpacklo_epi8(d, zero);
            let d = _mm_add_epi16(d, rows[i]);
            let d = _mm_packus_epi16(d, d);
            std::ptr::write_unaligned(
                dst.add(i * dst_stride) as *mut i32,
                _mm_cvtsi128_si32(d),
            );
        }
    }
}

/// `ff_vp8_idct_dc_add_sse2` / `ff_vp8_idct_dc_add_sse4`: add the DC term
/// to a 4x4 block, zero `block[0]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vp8_idct_dc_add_sse2(dst: *mut u8, dst_stride: usize, block: *mut i16) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `block` valid for 1 `i16`
    // (read+write); `dst` valid for 4 rows of 4 bytes.
    unsafe {
        let dc = (*block as i32 + 4) >> 3;
        *block = 0;
        let dc = _mm_set1_epi16(dc as i16);
        let zero = _mm_setzero_si128();
        for i in 0..4 {
            let d = _mm_cvtsi32_si128(std::ptr::read_unaligned(
                dst.add(i * dst_stride) as *const i32,
            ));
            let d = _mm_unpacklo_epi8(d, zero);
            let d = _mm_add_epi16(d, dc);
            let d = _mm_packus_epi16(d, d);
            std::ptr::write_unaligned(
                dst.add(i * dst_stride) as *mut i32,
                _mm_cvtsi128_si32(d),
            );
        }
    }
}

/// `ff_vp8_idct_dc_add4y_sse2`: four 4x4 DC blocks side by side.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vp8_idct_dc_add4y_sse2(dst: *mut u8, dst_stride: usize, block: *mut i16) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `block` valid for 4*16 `i16`
    // (read+write of the four DCs); `dst` valid for 4 rows of 16 bytes.
    unsafe {
        let d0 = (*block as i32 + 4) >> 3;
        let d1 = (*block.add(16) as i32 + 4) >> 3;
        let d2 = (*block.add(32) as i32 + 4) >> 3;
        let d3 = (*block.add(48) as i32 + 4) >> 3;
        // C only zeroes each block's DC element.
        *block = 0;
        *block.add(16) = 0;
        *block.add(32) = 0;
        *block.add(48) = 0;
        let dc = _mm_setr_epi16(
            d0 as i16, d0 as i16, d0 as i16, d0 as i16, d1 as i16, d1 as i16, d1 as i16, d1 as i16,
        );
        let dc2 = _mm_setr_epi16(
            d2 as i16, d2 as i16, d2 as i16, d2 as i16, d3 as i16, d3 as i16, d3 as i16, d3 as i16,
        );
        let zero = _mm_setzero_si128();
        for i in 0..4 {
            let p = dst.add(i * dst_stride);
            let v = _mm_loadu_si128(p as *const __m128i);
            let lo = _mm_unpacklo_epi8(v, zero);
            let hi = _mm_unpackhi_epi8(v, zero);
            let lo = _mm_add_epi16(lo, dc);
            let hi = _mm_add_epi16(hi, dc2);
            let r = _mm_packus_epi16(lo, hi);
            _mm_storeu_si128(p as *mut __m128i, r);
        }
    }
}

/// `ff_vp8_idct_dc_add4uv_sse2`: four 4x4 DC blocks in a 2x2 arrangement.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vp8_idct_dc_add4uv_sse2(dst: *mut u8, dst_stride: usize, block: *mut i16) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `block` valid for 4*16 `i16`
    // (read+write of the four DCs); `dst` valid for 8 rows of 8 bytes.
    unsafe {
        let d0 = (*block as i32 + 4) >> 3;
        let d1 = (*block.add(16) as i32 + 4) >> 3;
        let d2 = (*block.add(32) as i32 + 4) >> 3;
        let d3 = (*block.add(48) as i32 + 4) >> 3;
        // C only zeroes each block's DC element.
        *block = 0;
        *block.add(16) = 0;
        *block.add(32) = 0;
        *block.add(48) = 0;
        let dc01 = _mm_setr_epi16(
            d0 as i16, d0 as i16, d0 as i16, d0 as i16, d1 as i16, d1 as i16, d1 as i16, d1 as i16,
        );
        let dc23 = _mm_setr_epi16(
            d2 as i16, d2 as i16, d2 as i16, d2 as i16, d3 as i16, d3 as i16, d3 as i16, d3 as i16,
        );
        let zero = _mm_setzero_si128();
        for i in 0..4 {
            let p = dst.add(i * dst_stride);
            let q = dst.add((i + 4) * dst_stride);
            let v = _mm_loadl_epi64(p as *const __m128i);
            let lo = _mm_unpacklo_epi8(v, zero);
            let lo = _mm_add_epi16(lo, dc01);
            let r = _mm_packus_epi16(lo, lo);
            _mm_storel_epi64(p as *mut __m128i, r);
            let v = _mm_loadl_epi64(q as *const __m128i);
            let lo = _mm_unpacklo_epi8(v, zero);
            let lo = _mm_add_epi16(lo, dc23);
            let r = _mm_packus_epi16(lo, lo);
            _mm_storel_epi64(q as *mut __m128i, r);
        }
    }
}

/// `ff_vp8_luma_dc_wht_sse2`: 4x4 Hadamard transform of the 16 luma DCs.
///
/// `block` uses the C `int16_t block[4][4][16]` layout (the 16 written
/// DCs are at `block[i*64 + j*16]`); `dc` is zeroed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vp8_luma_dc_wht_sse2(block: *mut i16, dc: *mut i16) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; `block` valid for 256 `i16`
    // (write-only at the 16 strided DCs); `dc` valid for 16 `i16`
    // (read+write).
    unsafe {
        // First pass: column-wise butterfly on the 4x4 dc matrix.
        let b0 = load_i16x4_i32(dc);
        let b1 = load_i16x4_i32(dc.add(4));
        let b2 = load_i16x4_i32(dc.add(8));
        let b3 = load_i16x4_i32(dc.add(12));
        let t0 = _mm_add_epi32(b0, b3);
        let t1 = _mm_add_epi32(b1, b2);
        let t2 = _mm_sub_epi32(b1, b2);
        let t3 = _mm_sub_epi32(b0, b3);
        let r0 = trunc_i32_i16(_mm_add_epi32(t0, t1));
        let r1 = trunc_i32_i16(_mm_add_epi32(t3, t2));
        let r2 = trunc_i32_i16(_mm_sub_epi32(t0, t1));
        let r3 = trunc_i32_i16(_mm_sub_epi32(t3, t2));
        _mm_storel_epi64(dc as *mut __m128i, r0);
        _mm_storel_epi64(dc.add(4) as *mut __m128i, r1);
        _mm_storel_epi64(dc.add(8) as *mut __m128i, r2);
        _mm_storel_epi64(dc.add(12) as *mut __m128i, r3);

        // Second pass: row-wise butterfly, then store the 16 DCs.
        let b0 = load_i16x4_i32(dc);
        let b1 = load_i16x4_i32(dc.add(4));
        let b2 = load_i16x4_i32(dc.add(8));
        let b3 = load_i16x4_i32(dc.add(12));
        let (a, b, c, d) = transpose4x4_i32(b0, b1, b2, b3);
        let three = _mm_set1_epi32(3);
        let t0 = _mm_add_epi32(_mm_add_epi32(a, d), three);
        let t1 = _mm_add_epi32(b, c);
        let t2 = _mm_sub_epi32(b, c);
        let t3 = _mm_add_epi32(_mm_sub_epi32(a, d), three);
        let o0 = trunc_i32_i16(_mm_srai_epi32(_mm_add_epi32(t0, t1), 3));
        let o1 = trunc_i32_i16(_mm_srai_epi32(_mm_add_epi32(t3, t2), 3));
        let o2 = trunc_i32_i16(_mm_srai_epi32(_mm_sub_epi32(t0, t1), 3));
        let o3 = trunc_i32_i16(_mm_srai_epi32(_mm_sub_epi32(t3, t2), 3));
        // Zero dc.
        _mm_storeu_si128(dc as *mut __m128i, _mm_setzero_si128());
        _mm_storeu_si128(dc.add(8) as *mut __m128i, _mm_setzero_si128());
        // o0..o3 are the columns of the output; transpose to rows.
        let (o0, o1, o2, o3) = transpose4x4_i16(o0, o1, o2, o3);
        let rows = [o0, o1, o2, o3];
        for i in 0..4 {
            let r = rows[i];
            let p = block.add(i * 64);
            let v = _mm_cvtsi128_si32(r);
            std::ptr::write_unaligned(p as *mut i16, v as i16);
            std::ptr::write_unaligned(p.add(16) as *mut i16, (v >> 16) as i16);
            std::ptr::write_unaligned(p.add(32) as *mut i16, _mm_extract_epi16(r, 2) as i16);
            std::ptr::write_unaligned(p.add(48) as *mut i16, _mm_extract_epi16(r, 3) as i16);
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime dispatch
// ---------------------------------------------------------------------------

/// Full-pel copy (`ff_put_vp8_pixels{8,16}_*`): SSE2/SSE when available,
/// else scalar.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_pixels4(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    mx: i32,
    my: i32,
) {
    put_vp8_pixels4_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
}

/// Full-pel copy (`ff_put_vp8_pixels8_sse2`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_pixels8(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    mx: i32,
    my: i32,
) {
    debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 8));
    debug_assert!(h_src_ok(src, src_off, src_stride, h, 8, 2));
    #[cfg(target_arch = "x86_64")]
    if h > 0 && has_sse2() {
        // SAFETY: SSE2 verified by `has_sse2()` (honors the util force/mask
        // overrides); `dst`/`src` cover the rows written/read (8 bytes each).
        unsafe {
            put_vp8_pixels8_sse2(
                dst.as_mut_ptr().add(dst_off),
                dst_stride,
                src.as_ptr().add(src_off),
                src_stride,
                h,
            );
        }
        return;
    }
    put_vp8_pixels8_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
}

/// Full-pel copy (`ff_put_vp8_pixels16_sse`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_pixels16(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    mx: i32,
    my: i32,
) {
    debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 16));
    debug_assert!(h_src_ok(src, src_off, src_stride, h, 16, 2));
    #[cfg(target_arch = "x86_64")]
    if h > 0 && has_sse2() {
        // SAFETY: SSE2 verified by `has_sse2()`; `dst`/`src` cover the rows
        // written/read (16 bytes each).
        unsafe {
            put_vp8_pixels16_sse(
                dst.as_mut_ptr().add(dst_off),
                dst_stride,
                src.as_ptr().add(src_off),
                src_stride,
                h,
            );
        }
        return;
    }
    put_vp8_pixels16_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
}

/// Dispatch an 8-wide horizontal epel kernel: SSSE3 first, then the SSE2
/// variant (which the asm registers for `ff_put_vp8_epel8_*`), else scalar.
macro_rules! dispatch_epel8_h {
    ($name:ident, $taps:expr, $ssse3:ident, $sse2:ident, $scalar:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 8));
            debug_assert!(h_src_ok(src, src_off, src_stride, h, 8, $taps));
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_ssse3() {
                // SAFETY: SSSE3 verified by `has_ssse3()`; `src` covers the
                // 16-byte SIMD loads (documented contract); `dst` 8 bytes/row.
                unsafe {
                    $ssse3(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        mx,
                    );
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_sse2() {
                // SAFETY: SSE2 verified by `has_sse2()`; `src` covers the
                // 8-byte loads; `dst` 8 bytes/row.
                unsafe {
                    $sse2(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        mx,
                    );
                }
                return;
            }
            $scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
        }
    };
}

dispatch_epel8_h!(
    put_vp8_epel8_h4,
    4,
    put_vp8_epel8_h4_ssse3,
    put_vp8_epel8_h4_sse2,
    put_vp8_epel8_h4_scalar
);
dispatch_epel8_h!(
    put_vp8_epel8_h6,
    6,
    put_vp8_epel8_h6_ssse3,
    put_vp8_epel8_h6_sse2,
    put_vp8_epel8_h6_scalar
);

/// Dispatch a 4-wide horizontal epel kernel: SSSE3, else scalar.
macro_rules! dispatch_epel4_h {
    ($name:ident, $taps:expr, $ssse3:ident, $scalar:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 4));
            debug_assert!(h_src_ok(src, src_off, src_stride, h, 4, $taps));
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_ssse3() {
                // SAFETY: SSSE3 verified by `has_ssse3()`; `src` covers the
                // 8-byte SIMD loads; `dst` 4 bytes/row.
                unsafe {
                    $ssse3(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        mx,
                    );
                }
                return;
            }
            $scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
        }
    };
}

dispatch_epel4_h!(
    put_vp8_epel4_h4,
    4,
    put_vp8_epel4_h4_ssse3,
    put_vp8_epel4_h4_scalar
);
dispatch_epel4_h!(
    put_vp8_epel4_h6,
    6,
    put_vp8_epel4_h6_ssse3,
    put_vp8_epel4_h6_scalar
);

/// Dispatch an 8-wide vertical epel kernel: SSSE3, else scalar.
macro_rules! dispatch_epel8_v {
    ($name:ident, $taps:expr, $ssse3:ident, $scalar:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 8));
            debug_assert!(v_src_ok(src, src_off, src_stride, h, 8, $taps));
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_ssse3() {
                // SAFETY: SSSE3 verified by `has_ssse3()`; `src` covers the
                // 8-byte loads on the filter rows; `dst` 8 bytes/row.
                unsafe {
                    $ssse3(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        my,
                    );
                }
                return;
            }
            $scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
        }
    };
}

dispatch_epel8_v!(
    put_vp8_epel8_v4,
    4,
    put_vp8_epel8_v4_ssse3,
    put_vp8_epel8_v4_scalar
);
dispatch_epel8_v!(
    put_vp8_epel8_v6,
    6,
    put_vp8_epel8_v6_ssse3,
    put_vp8_epel8_v6_scalar
);

/// Dispatch a 4-wide vertical epel kernel: SSSE3, else scalar.
macro_rules! dispatch_epel4_v {
    ($name:ident, $taps:expr, $ssse3:ident, $scalar:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 4));
            debug_assert!(v_src_ok(src, src_off, src_stride, h, 4, $taps));
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_ssse3() {
                // SAFETY: SSSE3 verified by `has_ssse3()`; `src` covers the
                // 4-byte loads on the filter rows; `dst` 4 bytes/row.
                unsafe {
                    $ssse3(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        my,
                    );
                }
                return;
            }
            $scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
        }
    };
}

dispatch_epel4_v!(
    put_vp8_epel4_v4,
    4,
    put_vp8_epel4_v4_ssse3,
    put_vp8_epel4_v4_scalar
);
dispatch_epel4_v!(
    put_vp8_epel4_v6,
    6,
    put_vp8_epel4_v6_ssse3,
    put_vp8_epel4_v6_scalar
);

/// `TAP_W16`: 16-wide kernels are two 8-wide calls (`dst+8`, `src+8`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_epel16_h6(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    mx: i32,
    my: i32,
) {
    put_vp8_epel8_h6(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
    put_vp8_epel8_h6(dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, h, mx, my);
}

/// `TAP_W16`: 16-wide vertical 6-tap.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_epel16_v6(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    mx: i32,
    my: i32,
) {
    put_vp8_epel8_v6(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
    put_vp8_epel8_v6(dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, h, mx, my);
}

/// `HVTAP`: separable 2-D epel.  The horizontal pass runs into a stack
/// scratch buffer for `h + vtaps - 1` rows, then the vertical pass.
macro_rules! dispatch_epel_hv {
    ($name:ident, $size:expr, $htaps:expr, $vtaps:expr, $maxh:expr, $h:ident, $v:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            let back = if $vtaps == 4 { 1 } else { 2 };
            let mut tmp = [0u8; $size * ($maxh + $vtaps - 1)];
            $h(
                &mut tmp,
                0,
                $size,
                src,
                src_off - back * src_stride,
                src_stride,
                h + $vtaps - 1,
                mx,
                my,
            );
            $v(
                dst,
                dst_off,
                dst_stride,
                &tmp,
                back * $size,
                $size,
                h,
                mx,
                my,
            );
        }
    };
}

dispatch_epel_hv!(
    put_vp8_epel4_h4v4,
    4,
    4,
    4,
    8,
    put_vp8_epel4_h4,
    put_vp8_epel4_v4
);
dispatch_epel_hv!(
    put_vp8_epel4_h4v6,
    4,
    4,
    6,
    8,
    put_vp8_epel4_h4,
    put_vp8_epel4_v6
);
dispatch_epel_hv!(
    put_vp8_epel4_h6v4,
    4,
    6,
    4,
    8,
    put_vp8_epel4_h6,
    put_vp8_epel4_v4
);
dispatch_epel_hv!(
    put_vp8_epel4_h6v6,
    4,
    6,
    6,
    8,
    put_vp8_epel4_h6,
    put_vp8_epel4_v6
);
dispatch_epel_hv!(
    put_vp8_epel8_h4v4,
    8,
    4,
    4,
    16,
    put_vp8_epel8_h4,
    put_vp8_epel8_v4
);
dispatch_epel_hv!(
    put_vp8_epel8_h4v6,
    8,
    4,
    6,
    16,
    put_vp8_epel8_h4,
    put_vp8_epel8_v6
);
dispatch_epel_hv!(
    put_vp8_epel8_h6v4,
    8,
    6,
    4,
    16,
    put_vp8_epel8_h6,
    put_vp8_epel8_v4
);
dispatch_epel_hv!(
    put_vp8_epel8_h6v6,
    8,
    6,
    6,
    16,
    put_vp8_epel8_h6,
    put_vp8_epel8_v6
);
dispatch_epel_hv!(
    put_vp8_epel16_h6v6,
    16,
    6,
    6,
    16,
    put_vp8_epel16_h6,
    put_vp8_epel16_v6
);

/// Dispatch an 8-wide horizontal bilinear kernel: SSSE3, then SSE2, else
/// scalar.
macro_rules! dispatch_bilinear8_h {
    ($name:ident, $ssse3:ident, $sse2:ident, $scalar:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 8));
            debug_assert!(h_src_ok(src, src_off, src_stride, h, 8, 2));
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_ssse3() {
                // SAFETY: SSSE3 verified by `has_ssse3()`; `src` covers the
                // 16-byte load; `dst` 8 bytes/row.
                unsafe {
                    $ssse3(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        mx,
                    );
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_sse2() {
                // SAFETY: SSE2 verified by `has_sse2()`; `src` covers the
                // 8-byte loads; `dst` 8 bytes/row.
                unsafe {
                    $sse2(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        mx,
                    );
                }
                return;
            }
            $scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
        }
    };
}

dispatch_bilinear8_h!(
    put_vp8_bilinear8_h,
    put_vp8_bilinear8_h_ssse3,
    put_vp8_bilinear8_h_sse2,
    put_vp8_bilinear8_h_scalar
);

/// Dispatch an 8-wide vertical bilinear kernel: SSSE3, then SSE2, else
/// scalar.
macro_rules! dispatch_bilinear8_v {
    ($name:ident, $ssse3:ident, $sse2:ident, $scalar:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 8));
            debug_assert!(v_src_ok(src, src_off, src_stride, h, 8, 2));
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_ssse3() {
                // SAFETY: SSSE3 verified by `has_ssse3()`; `src` covers the
                // 8-byte loads on rows y..y+1; `dst` 8 bytes/row.
                unsafe {
                    $ssse3(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        my,
                    );
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_sse2() {
                // SAFETY: SSE2 verified by `has_sse2()`; `src` covers the
                // 8-byte loads; `dst` 8 bytes/row.
                unsafe {
                    $sse2(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        my,
                    );
                }
                return;
            }
            $scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
        }
    };
}

dispatch_bilinear8_v!(
    put_vp8_bilinear8_v,
    put_vp8_bilinear8_v_ssse3,
    put_vp8_bilinear8_v_sse2,
    put_vp8_bilinear8_v_scalar
);

/// Dispatch a 4-wide horizontal bilinear kernel: SSSE3, else scalar.
macro_rules! dispatch_bilinear4_h {
    ($name:ident, $ssse3:ident, $scalar:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 4));
            debug_assert!(h_src_ok(src, src_off, src_stride, h, 4, 2));
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_ssse3() {
                // SAFETY: SSSE3 verified by `has_ssse3()`; `src` covers the
                // 8-byte loads; `dst` 4 bytes/row.
                unsafe {
                    $ssse3(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        mx,
                    );
                }
                return;
            }
            $scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
        }
    };
}

dispatch_bilinear4_h!(
    put_vp8_bilinear4_h,
    put_vp8_bilinear4_h_ssse3,
    put_vp8_bilinear4_h_scalar
);

/// Dispatch a 4-wide vertical bilinear kernel: SSSE3, else scalar.
macro_rules! dispatch_bilinear4_v {
    ($name:ident, $ssse3:ident, $scalar:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, 4));
            debug_assert!(v_src_ok(src, src_off, src_stride, h, 4, 2));
            #[cfg(target_arch = "x86_64")]
            if h > 0 && has_ssse3() {
                // SAFETY: SSSE3 verified by `has_ssse3()`; `src` covers the
                // 4-byte loads on rows y..y+1; `dst` 4 bytes/row.
                unsafe {
                    $ssse3(
                        dst.as_mut_ptr().add(dst_off),
                        dst_stride,
                        src.as_ptr().add(src_off),
                        src_stride,
                        h,
                        my,
                    );
                }
                return;
            }
            $scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
        }
    };
}

dispatch_bilinear4_v!(
    put_vp8_bilinear4_v,
    put_vp8_bilinear4_v_ssse3,
    put_vp8_bilinear4_v_scalar
);

/// `TAP_W16`: 16-wide horizontal bilinear.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_bilinear16_h(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    mx: i32,
    my: i32,
) {
    put_vp8_bilinear8_h(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
    put_vp8_bilinear8_h(dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, h, mx, my);
}

/// `TAP_W16`: 16-wide vertical bilinear.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_bilinear16_v(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    mx: i32,
    my: i32,
) {
    put_vp8_bilinear8_v(dst, dst_off, dst_stride, src, src_off, src_stride, h, mx, my);
    put_vp8_bilinear8_v(dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, h, mx, my);
}

/// `HVBILIN`: separable 2-D bilinear.
macro_rules! dispatch_bilinear_hv {
    ($name:ident, $size:expr, $maxh:expr, $h:ident, $v:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: usize,
            src: &[u8],
            src_off: usize,
            src_stride: usize,
            h: usize,
            mx: i32,
            my: i32,
        ) {
            debug_assert!(dst_ok(dst, dst_off, dst_stride, h, $size));
            let mut tmp = [0u8; $size * ($maxh + 1)];
            $h(
                &mut tmp,
                0,
                $size,
                src,
                src_off,
                src_stride,
                h + 1,
                mx,
                my,
            );
            $v(
                dst,
                dst_off,
                dst_stride,
                &tmp,
                0,
                $size,
                h,
                mx,
                my,
            );
        }
    };
}

dispatch_bilinear_hv!(
    put_vp8_bilinear4_hv,
    4,
    8,
    put_vp8_bilinear4_h,
    put_vp8_bilinear4_v
);
dispatch_bilinear_hv!(
    put_vp8_bilinear8_hv,
    8,
    16,
    put_vp8_bilinear8_h,
    put_vp8_bilinear8_v
);
dispatch_bilinear_hv!(
    put_vp8_bilinear16_hv,
    16,
    16,
    put_vp8_bilinear16_h,
    put_vp8_bilinear16_v
);

/// `ff_vp8_idct_add_sse`: SSE2, else scalar.
#[inline]
pub fn vp8_idct_add(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst_ok(dst, dst_off, stride, 4, 4));
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE2 verified by `has_sse2()`; `block` has >= 16 `i16`;
        // `dst` covers 4 rows of 4 bytes.
        unsafe {
            vp8_idct_add_sse2(
                dst.as_mut_ptr().add(dst_off),
                stride,
                block.as_mut_ptr(),
            );
        }
        return;
    }
    vp8_idct_add_scalar(dst, dst_off, stride, block);
}

/// `ff_vp8_idct_dc_add_{sse2,sse4}`: SSE2, else scalar.
#[inline]
pub fn vp8_idct_dc_add(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst_ok(dst, dst_off, stride, 4, 4));
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE2 verified by `has_sse2()`; `block` has >= 16 `i16`;
        // `dst` covers 4 rows of 4 bytes.
        unsafe {
            vp8_idct_dc_add_sse2(
                dst.as_mut_ptr().add(dst_off),
                stride,
                block.as_mut_ptr(),
            );
        }
        return;
    }
    vp8_idct_dc_add_scalar(dst, dst_off, stride, block);
}

/// `ff_vp8_idct_dc_add4y_sse2`: SSE2, else scalar.
#[inline]
pub fn vp8_idct_dc_add4y(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [[i16; 16]; 4]) {
    debug_assert!(stride >= 16, "vp8_idct_dc_add4y stride must be >= 16");
    debug_assert!(dst.len() >= dst_off + 3 * stride + 16);
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE2 verified by `has_sse2()`; `block` has 4*16 `i16`;
        // `dst` covers 4 rows of 16 bytes.
        unsafe {
            vp8_idct_dc_add4y_sse2(
                dst.as_mut_ptr().add(dst_off),
                stride,
                block.as_mut_ptr() as *mut i16,
            );
        }
        return;
    }
    vp8_idct_dc_add4y_scalar(dst, dst_off, stride, block);
}

/// `ff_vp8_idct_dc_add4uv_sse2`: SSE2, else scalar.
#[inline]
pub fn vp8_idct_dc_add4uv(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [[i16; 16]; 4]) {
    debug_assert!(stride >= 8, "vp8_idct_dc_add4uv stride must be >= 8");
    debug_assert!(dst.len() >= dst_off + 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE2 verified by `has_sse2()`; `block` has 4*16 `i16`;
        // `dst` covers 8 rows of 8 bytes.
        unsafe {
            vp8_idct_dc_add4uv_sse2(
                dst.as_mut_ptr().add(dst_off),
                stride,
                block.as_mut_ptr() as *mut i16,
            );
        }
        return;
    }
    vp8_idct_dc_add4uv_scalar(dst, dst_off, stride, block);
}

/// `ff_vp8_luma_dc_wht_sse2`: SSE2, else scalar.
#[inline]
pub fn vp8_luma_dc_wht(block: &mut [i16], dc: &mut [i16; 16]) {
    debug_assert!(block.len() >= 256);
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE2 verified by `has_sse2()`; `block` has >= 256 `i16`;
        // `dc` has 16 `i16`.
        unsafe {
            vp8_luma_dc_wht_sse2(block.as_mut_ptr(), dc.as_mut_ptr());
        }
        return;
    }
    vp8_luma_dc_wht_scalar(block, dc);
}

/// `vp8_luma_dc_wht_dc_c`: C only (no x86 SIMD), scalar.
#[inline]
pub fn vp8_luma_dc_wht_dc(block: &mut [i16], dc: &mut [i16; 16]) {
    debug_assert!(block.len() >= 256);
    vp8_luma_dc_wht_dc_scalar(block, dc);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subpel_filters_match_c() {
        assert_eq!(
            SUBPEL_FILTERS,
            [
                [0, 6, 123, 12, 1, 0],
                [2, 11, 108, 36, 8, 1],
                [0, 9, 93, 50, 6, 0],
                [3, 16, 77, 77, 16, 3],
                [0, 6, 50, 93, 9, 0],
                [1, 8, 36, 108, 11, 2],
                [0, 1, 12, 123, 6, 0],
            ]
        );
    }

    #[test]
    fn mul_helpers_match_c() {
        for a in i16::MIN..=i16::MAX {
            let a = a as i32;
            assert_eq!(mul_20091(a), ((a * 20091) >> 16) + a);
            assert_eq!(mul_35468(a), (a * 35468) >> 16);
        }
    }

    /// Direct C transcription of `FILTER_6TAP` / `FILTER_4TAP` used as an
    /// independent oracle for the scalar epel kernels.
    fn c_filter6(src: &[u8], x: usize, stride: usize, f: &[i32; 6]) -> u8 {
        let v = f[2] * src[x] as i32
            - f[1] * src[x - stride] as i32
            + f[0] * src[x - 2 * stride] as i32
            + f[3] * src[x + stride] as i32
            - f[4] * src[x + 2 * stride] as i32
            + f[5] * src[x + 3 * stride] as i32
            + 64;
        (v >> 7).clamp(0, 255) as u8
    }

    fn c_filter4(src: &[u8], x: usize, stride: usize, f: &[i32; 6]) -> u8 {
        let v = f[2] * src[x] as i32
            - f[1] * src[x - stride] as i32
            + f[3] * src[x + stride] as i32
            - f[4] * src[x + 2 * stride] as i32
            + 64;
        (v >> 7).clamp(0, 255) as u8
    }

    #[test]
    fn scalar_epel_matches_c() {
        let mut src = [0u8; 64];
        let mut s = 0x1234_5678u32;
        for v in src.iter_mut() {
            *v = (s >> 16) as u8;
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        }
        for mx in 1..=7 {
            let f = subpel(mx);
            for taps in [4usize, 6] {
                let mut dst = [0u8; 16];
                let mut db = [0u8; 16];
                for x in 0..4 {
                    dst[x] = if taps == 4 {
                        c_filter4(&src, x + 2, 1, &f)
                    } else {
                        c_filter6(&src, x + 2, 1, &f)
                    };
                }
                if taps == 4 {
                    put_vp8_epel4_h4_scalar(&mut db, 0, 4, &src, 2, 1, 1, mx, 0);
                } else {
                    put_vp8_epel4_h6_scalar(&mut db, 0, 4, &src, 2, 1, 1, mx, 0);
                }
                assert_eq!(dst[..4], db[..4], "scalar epel4 h{taps} mx={mx}");
            }
        }
    }

    #[test]
    fn scalar_idct_matches_c() {
        // Direct C transcription of vp8_idct_add_c.
        fn c_idct(dst: &mut [u8], stride: usize, block: &mut [i16]) {
            let mut tmp = [0i16; 16];
            for i in 0..4 {
                let t0 = block[i] as i32 + block[8 + i] as i32;
                let t1 = block[i] as i32 - block[8 + i] as i32;
                let t2 = mul_35468(block[4 + i] as i32) - mul_20091(block[12 + i] as i32);
                let t3 = mul_20091(block[4 + i] as i32) + mul_35468(block[12 + i] as i32);
                block[i] = 0;
                block[4 + i] = 0;
                block[8 + i] = 0;
                block[12 + i] = 0;
                tmp[i * 4] = (t0 + t3) as i16;
                tmp[i * 4 + 1] = (t1 + t2) as i16;
                tmp[i * 4 + 2] = (t1 - t2) as i16;
                tmp[i * 4 + 3] = (t0 - t3) as i16;
            }
            for i in 0..4 {
                let t0 = tmp[i] as i32 + tmp[8 + i] as i32;
                let t1 = tmp[i] as i32 - tmp[8 + i] as i32;
                let t2 = mul_35468(tmp[4 + i] as i32) - mul_20091(tmp[12 + i] as i32);
                let t3 = mul_20091(tmp[4 + i] as i32) + mul_35468(tmp[12 + i] as i32);
                let o = i * stride;
                dst[o] = clip_uint8(dst[o] as i32 + ((t0 + t3 + 4) >> 3));
                dst[o + 1] = clip_uint8(dst[o + 1] as i32 + ((t1 + t2 + 4) >> 3));
                dst[o + 2] = clip_uint8(dst[o + 2] as i32 + ((t1 - t2 + 4) >> 3));
                dst[o + 3] = clip_uint8(dst[o + 3] as i32 + ((t0 - t3 + 4) >> 3));
            }
        }
        let mut s = 0xdead_beefu32;
        for _ in 0..500 {
            let mut block = [0i16; 16];
            for v in block.iter_mut() {
                *v = (s >> 16) as i16;
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            }
            let mut a = block;
            let mut b = block;
            let mut da = [0u8; 32];
            let mut db = [0u8; 32];
            c_idct(&mut da, 8, &mut a);
            vp8_idct_add_scalar(&mut db, 0, 8, &mut b);
            assert_eq!(da, db);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn scalar_wht_matches_c() {
        // Direct C transcription of vp8_luma_dc_wht_c.
        fn c_wht(block: &mut [i16], dc: &mut [i16; 16]) {
            for i in 0..4 {
                let t0 = dc[i] as i32 + dc[12 + i] as i32;
                let t1 = dc[4 + i] as i32 + dc[8 + i] as i32;
                let t2 = dc[4 + i] as i32 - dc[8 + i] as i32;
                let t3 = dc[i] as i32 - dc[12 + i] as i32;
                dc[i] = (t0 + t1) as i16;
                dc[4 + i] = (t3 + t2) as i16;
                dc[8 + i] = (t0 - t1) as i16;
                dc[12 + i] = (t3 - t2) as i16;
            }
            for i in 0..4 {
                let t0 = dc[i * 4] as i32 + dc[i * 4 + 3] as i32 + 3;
                let t1 = dc[i * 4 + 1] as i32 + dc[i * 4 + 2] as i32;
                let t2 = dc[i * 4 + 1] as i32 - dc[i * 4 + 2] as i32;
                let t3 = dc[i * 4] as i32 - dc[i * 4 + 3] as i32 + 3;
                dc[i * 4] = 0;
                dc[i * 4 + 1] = 0;
                dc[i * 4 + 2] = 0;
                dc[i * 4 + 3] = 0;
                block[i * 64] = ((t0 + t1) >> 3) as i16;
                block[i * 64 + 16] = ((t3 + t2) >> 3) as i16;
                block[i * 64 + 32] = ((t0 - t1) >> 3) as i16;
                block[i * 64 + 48] = ((t3 - t2) >> 3) as i16;
            }
        }
        let mut s = 0xcafe_babeu32;
        for _ in 0..500 {
            let mut dc = [0i16; 16];
            for v in dc.iter_mut() {
                *v = (s >> 16) as i16;
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            }
            let mut a = vec![0i16; 256];
            let mut b = vec![0i16; 256];
            let mut dca = dc;
            let mut dcb = dc;
            c_wht(&mut a, &mut dca);
            vp8_luma_dc_wht_scalar(&mut b, &mut dcb);
            assert_eq!(a, b);
            assert_eq!(dca, dcb);
        }
    }

    #[test]
    fn scalar_zero_height_is_noop() {
        let mut dst = [7u8; 16];
        let src = [3u8; 16];
        let before = dst;
        put_vp8_epel8_h6_scalar(&mut dst, 0, 8, &src, 0, 8, 0, 1, 0);
        assert_eq!(dst, before);
        put_vp8_epel4_h4_scalar(&mut dst, 0, 4, &src, 0, 4, 0, 1, 0);
        assert_eq!(dst, before);
        put_vp8_bilinear8_v_scalar(&mut dst, 0, 8, &src, 0, 8, 0, 0, 1);
        assert_eq!(dst, before);
    }
}
