//! VC-1 / WMV3 motion compensation — `libavcodec/x86/vc1dsp_mc.asm` (plus the
//! MMX two-pass quarter-pel of `libavcodec/x86/vc1dsp_mmx.c`, the full-pel
//! aliases of `libavcodec/x86/fpel.asm` and the chroma SSSE3 kernels of
//! `libavcodec/x86/h264_chromamc.asm`) translated to `std::arch` intrinsics.
//!
//! The C reference (`libavcodec/vc1dsp.c`) is the bit-exact oracle:
//!
//! - `vc1_mspel_filter`, `vc1_mspel_ver_filter_16bits`,
//!   `vc1_mspel_hor_filter_16bits` and the `VC1_MSPEL_MC` macro
//!   (`put_/avg_vc1_mspel_mc`, `put_/avg_vc1_mspel_mc_16`) →
//!   [`mspel_mc_scalar`] and the `put_/avg_vc1_mspel_mc{8,16}` family.
//! - `put_/avg_no_rnd_vc1_chroma_mc{4,8}_c` → the
//!   `put_/avg_no_rnd_vc1_chroma_mc{4,8}` family.
//! - `sprite_h_c` / `sprite_v_single_c` / `sprite_v_double_{noscale,onescale,twoscale}_c`
//!   → the sprite family (C only upstream; no x86 SIMD exists).
//!
//! # Upstream kernel map
//!
//! | C table entry | x86 kernel | Rust kernel |
//! |---|---|---|
//! | `[0][0]` (hmode=vmode=0) | `ff_vc1_{put,avg}_mspel_mc00_{8,16}_sse2` = `ff_{put,avg}_pixels{8,16}_sse2` (`fpel.asm`) | `fpel_sse2` |
//! | `[h][0]`, h=1..3 | `ff_vc1_{put,avg}_mspel_mc{h}0_{8,16}_ssse3` (`HOR_8B`) | `hor_ssse3` |
//! | `[0][v]`, v=1..3 | `ff_vc1_{put,avg}_mspel_mc0{v}_{8,16}_ssse3` (`VER_8B`) | `ver_ssse3` |
//! | `[h][v]`, h,v=1..3 | MMX two-pass (`vc1dsp_mmx.c` + `ff_vc1_{put,avg}_ver/hor_16b_shift2_mmx`) | `two_pass_sse2` / `two_pass_avx2` |
//! | chroma 8-wide | `ff_{put,avg}_vc1_chroma_mc8_nornd_ssse3` | `chroma8_ssse3` |
//! | chroma 4-wide | C only | scalar |
//! | sprite | C only | scalar |
//!
//! # Semantics (C reference)
//!
//! * Axial horizontal (`vmode == 0`, `hmode != 0`):
//!   `dst[i] = clip_u8((N + 32 - rnd) >> 6)` for hmode 1/3 with
//!   `N = -4*s[i-1] + 53*s[i] + 18*s[i+1] - 3*s[i+2]` (hmode 1) or
//!   `-3*s[i-1] + 18*s[i] + 53*s[i+1] - 4*s[i+2]` (hmode 3);
//!   `dst[i] = clip_u8((H + 8 - rnd) >> 4)` with
//!   `H = -s[i-1] + 9*s[i] + 9*s[i+1] - s[i+2]` (hmode 2).
//! * Axial vertical (`hmode == 0`, `vmode != 0`): same filters along rows
//!   with `r = 1 - rnd` substituted into the C rounding constant, i.e.
//!   `(N + 31 + rnd) >> 6` (vmode 1/3) and `(H + 7 + rnd) >> 4` (vmode 2).
//! * Two-pass (`hmode != 0 && vmode != 0`): with
//!   `shift_value = [0, 5, 1, 5]`, `shift = (shift_value[hmode] +
//!   shift_value[vmode]) >> 1`, the vertical pass writes
//!   `tmp[j][i] = (ver16(src, j, i-1, vmode) + ((1 << (shift-1)) + rnd - 1)) >> shift`
//!   for `i` in `0..w+3` (C reads columns `-1..=w+1` because it does
//!   `src -= 1` first), then the horizontal pass writes
//!   `dst[j][i] = clip_u8((hor16(tmp[j], i) + (64 - rnd)) >> 7)`.
//! * `avg` variants round-average the clipped result into the destination:
//!   `dst = (dst + clip_u8(v) + 1) >> 1` (`pavgb`).
//! * Full-pel (`hmode == vmode == 0`): plain copy / `pavgb`; `rnd` ignored.
//! * Chroma: bilinear `(A*s[i] + B*s[i+1] + C*s[stride+i] + D*s[stride+i+1] + 28) >> 6`
//!   with `A=(8-x)(8-y)`, `B=x(8-y)`, `C=(8-x)y`, `D=x*y`; `avg` uses
//!   `(dst + mc + 1) >> 1`.
//! * Sprite: 16.16 fixed-point interpolation; the vertical variants assign
//!   the `int` result to `uint8_t`, i.e. **truncation mod 256**, not clipping
//!   (only reachable with out-of-range `offset`/`alpha`, which the decoder
//!   never produces).
//!
//! # API convention
//!
//! All kernels take `src`/`dst` slices plus a byte offset of the C function's
//! pointer into the slice and a non-negative row stride (the repo-wide
//! plane convention, see `rustmpeg-codecs-video/src/vc1.rs`). Negative
//! strides are not supported (VC-1 frames never use them). Every scalar
//! index is bounds-checked; the SIMD dispatch additionally runtime-checks
//! the buffer contract and falls back to the scalar path when it cannot be
//! proven, so the public API never performs an out-of-bounds access.
//!
//! MSPEL buffer contract (`w` = 8 or 16), per case:
//! * full-pel: rows `0..w`, columns `0..w` readable.
//! * horizontal (`vmode == 0`): `src_off >= 1`, rows `0..w-1`, columns
//!   `-1..=w+1` readable.
//! * vertical (`hmode == 0`): `src_off >= src_stride`, rows `-1..=w+1`,
//!   columns `0..w-1` readable.
//! * two-pass: `src_off >= src_stride + 1`, rows `-1..=w+1`, columns
//!   `-1..=w+1` readable.
//! * destination: `dst.len() >= dst_off + (w-1)*dst_stride + w`.
//!
//! The two-pass SIMD paths read one byte past the C contract (the 4-byte
//! tail load of the vertical pass); the dispatch checks for it.
//!
//! # Runtime dispatch
//!
//! Mirrors `ff_vc1dsp_init_x86` + `ff_vc1dsp_init_mmx/mmxext`: SSE2 full-pel,
//! SSSE3 axial + chroma, SSE2/AVX2 two-pass. Every SIMD path is gated on
//! `crate::dispatch::has_*()` (which honors `av_force_cpu_flags` /
//! `av_set_cpu_flags_mask`) **and** `std::is_x86_feature_detected!`, so a
//! forced flag can never dispatch an instruction the CPU lacks.
//!
//! The 16-bit SIMD intermediates are exact only while the rounding constant
//! cannot overflow them; the dispatch therefore uses the SIMD paths only for
//! `rnd` in `-14000..=14000` (`FFmpeg`'s decoder passes `0` or `1`; the C
//! reference accepts any `i32` and the scalar path handles all of it with
//! wrapping arithmetic, matching two's-complement C).
//!
//! # Documented limits / deliberate deviations from the asm
//!
//! * The upstream MMX two-pass horizontal pass accumulates
//!   `9*(t[i+1]+t[i+2]) - ...` in 16-bit `pmullw`, which *wraps* for
//!   adversarial inputs (e.g. `pmullw` by 53 of a 2271 intermediate). The C
//!   reference computes in `int` and does not wrap, so the SIMD horizontal
//!   pass here accumulates in 32-bit (`pmaddwd`/`mullo_epi32`) and matches
//!   C bit-exactly for every input, not just decoder-valid ones.
//! * The chroma SSSE3 asm special-cases `x == 0` / `y == 0`; those are
//!   semantically identical to the general bilinear formula (proven by
//!   `(8*S + 28) >> 6 == (S + 3) >> 3`), so the SIMD kernel always uses the
//!   general formula.
//! * AVX2 is used only for the 16-wide two-pass (the only kernel where a
//!   256-bit register fits a whole row); everything else is SSE2/SSSE3.
//! * Chroma 4-wide and the sprite functions have no upstream x86 SIMD and
//!   are scalar ports.
//! * `tmp` scratch rows are padded to 16/32 `i16` (C uses 11/19); the extra
//!   columns are computed from readable source and never influence the
//!   output columns `0..w`.

// Bit-exact DSP port: the C reference's integer widths (u8/i16/i32), the
// single-letter tap names and the C-faithful `src1a`/`src1b` parameters are
// inherent to the translation (same convention as `dirac_dwt.rs`). The
// pointer-cast / wildcard-import / semicolon lints fire on the std::arch
// idiom shared by every kernel in this crate (`ptr as *const __m128i`,
// `use core::arch::x86_64::*`, `unsafe { .. }; return;` dispatch tails).
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_ptr_alignment,
    clippy::ptr_as_ptr,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::semicolon_if_nothing_returned,
    clippy::wildcard_imports,
    clippy::collapsible_if,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::explicit_counter_loop
)]

use crate::dispatch::{has_avx2, has_sse2, has_ssse3};

// ---------------------------------------------------------------- shared

/// `av_clip_uint8`: clamp to `[0, 255]`.
#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `op_put` / `op_avg` from `vc1dsp.c`: clip, then optionally round-average
/// into the destination byte.
#[inline]
fn op_byte(dst: &mut u8, v: i32, avg: bool) {
    let c = clip_u8(v);
    *dst = if avg {
        ((*dst as u32 + c as u32 + 1) >> 1) as u8
    } else {
        c
    };
}

/// The SIMD 16-bit intermediates are exact only while the rounding constant
/// cannot overflow them (see the module docs for the range derivation).
#[inline]
fn simd_rnd_ok(rnd: i32) -> bool {
    (-14000..=14000).contains(&rnd)
}

/// `shift_value[]` from `vc1dsp.c`.
const SHIFT_VALUE: [i32; 4] = [0, 5, 1, 5];

/// Buffer contract of the SIMD MSPEL paths, per case:
/// 0 = full-pel, 1 = horizontal, 2 = vertical, 3 = two-pass (the +1 tail
/// byte of the vertical SIMD pass is included).
#[inline]
fn mspel_simd_src_ok(src: &[u8], src_off: usize, src_stride: usize, w: usize, case: u8) -> bool {
    match case {
        0 => src_off + (w - 1) * src_stride + w <= src.len(),
        1 => src_off >= 1 && src_off + (w - 1) * src_stride + w + 2 <= src.len(),
        2 => src_off >= src_stride && src_off + (w + 1) * src_stride + w <= src.len(),
        _ => src_off > src_stride && src_off + (w + 1) * src_stride + w + 3 <= src.len(),
    }
}

/// Destination contract shared by all MSPEL cases.
#[inline]
fn mspel_dst_ok(dst: &[u8], dst_off: usize, dst_stride: usize, w: usize) -> bool {
    dst_off + (w - 1) * dst_stride + w <= dst.len()
}

// ---------------------------------------------------------------- scalar MSPEL

/// `vc1_mspel_filter` (8-bit source, arbitrary stride). The rounding
/// constant is folded with wrapping arithmetic: the C reference's
/// `+ 32 - r` is signed-overflow UB for extreme `r`, and two's-complement
/// C wraps (the scalar path must stay bit-exact for every `i32` `rnd`).
#[inline]
fn mspel_filter(src: &[u8], off: usize, stride: usize, mode: u8, r: i32) -> i32 {
    match mode {
        0 => src[off] as i32,
        1 => {
            let n = -4 * src[off - stride] as i32
                + 53 * src[off] as i32
                + 18 * src[off + stride] as i32
                - 3 * src[off + 2 * stride] as i32;
            n.wrapping_add(32).wrapping_sub(r) >> 6
        }
        2 => {
            let n = -(src[off - stride] as i32)
                + 9 * src[off] as i32
                + 9 * src[off + stride] as i32
                - (src[off + 2 * stride] as i32);
            n.wrapping_add(8).wrapping_sub(r) >> 4
        }
        _ => {
            let n = -3 * src[off - stride] as i32
                + 18 * src[off] as i32
                + 53 * src[off + stride] as i32
                - 4 * src[off + 2 * stride] as i32;
            n.wrapping_add(32).wrapping_sub(r) >> 6
        }
    }
}

/// `vc1_mspel_ver_filter_16bits`: unshifted 4-tap vertical sum.
#[inline]
fn ver_filter_16(src: &[u8], off: usize, stride: usize, mode: u8) -> i32 {
    let a = src[off - stride] as i32;
    let b = src[off] as i32;
    let c = src[off + stride] as i32;
    let d = src[off + 2 * stride] as i32;
    match mode {
        1 => -4 * a + 53 * b + 18 * c - 3 * d,
        2 => -a + 9 * b + 9 * c - d,
        _ => -3 * a + 18 * b + 53 * c - 4 * d,
    }
}

/// `vc1_mspel_hor_filter_16bits`: unshifted 4-tap horizontal sum on the
/// `i16` intermediate (stride 1).
#[inline]
fn hor_filter_16(t: &[i16], off: usize, mode: u8) -> i32 {
    let a = t[off - 1] as i32;
    let b = t[off] as i32;
    let c = t[off + 1] as i32;
    let d = t[off + 2] as i32;
    match mode {
        1 => -4 * a + 53 * b + 18 * c - 3 * d,
        2 => -a + 9 * b + 9 * c - d,
        _ => -3 * a + 18 * b + 53 * c - 4 * d,
    }
}

/// Literal translation of the `VC1_MSPEL_MC` macro (`put_/avg_vc1_mspel_mc`
/// and the `_16` variant) for a `w x w` block, `w` = 8 or 16.
///
/// Buffer contract: see the module docs.
#[allow(clippy::too_many_arguments)]
pub fn mspel_mc_scalar<const W: usize>(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    debug_assert!(W == 8 || W == 16);
    debug_assert!(hmode <= 3 && vmode <= 3);
    debug_assert!(mspel_dst_ok(dst, dst_off, dst_stride, W));

    if vmode != 0 {
        if hmode != 0 {
            // Two-pass quarter-pel (C: tmp[11*8] / tmp[19*16]).
            debug_assert!(src_off > src_stride);
            debug_assert!(src_off + (W + 1) * src_stride + W + 2 <= src.len());
            let shift = (SHIFT_VALUE[hmode as usize] + SHIFT_VALUE[vmode as usize]) >> 1;
            let r = (1i32 << (shift - 1)).wrapping_add(rnd).wrapping_sub(1);
            // C: tmp[11*8] / tmp[19*16]; 304 = 19*16 is the max for W=16.
            let mut tmp = [0i16; 304];
            // C does `src -= 1` before the vertical pass: column i-1.
            for j in 0..W {
                let row = src_off + j * src_stride;
                for i in 0..W + 3 {
                    let v = ver_filter_16(src, row + i - 1, src_stride, vmode);
                    tmp[j * (W + 3) + i] = v.wrapping_add(r).wrapping_shr(shift as u32) as i16;
                }
            }
            let r = 64i32.wrapping_sub(rnd);
            for j in 0..W {
                let d = dst_off + j * dst_stride;
                let trow = j * (W + 3);
                for i in 0..W {
                    // C: tptr = tmp + 1, hor_filter_16bits(tptr + i, 1, hmode)
                    let v = hor_filter_16(&tmp, trow + 1 + i, hmode);
                    op_byte(&mut dst[d + i], v.wrapping_add(r).wrapping_shr(7), avg);
                }
            }
        } else {
            // Vertical only: C substitutes r = 1 - rnd.
            debug_assert!(src_off >= src_stride);
            debug_assert!(src_off + (W + 1) * src_stride + W <= src.len());
            let r = 1i32.wrapping_sub(rnd);
            for j in 0..W {
                let d = dst_off + j * dst_stride;
                let row = src_off + j * src_stride;
                for i in 0..W {
                    let v = mspel_filter(src, row + i, src_stride, vmode, r);
                    op_byte(&mut dst[d + i], v, avg);
                }
            }
        }
    } else if hmode != 0 {
        // Horizontal only.
        debug_assert!(src_off >= 1);
        debug_assert!(src_off + (W - 1) * src_stride + W + 2 <= src.len());
        for j in 0..W {
            let d = dst_off + j * dst_stride;
            let row = src_off + j * src_stride;
            for i in 0..W {
                let v = mspel_filter(src, row + i, 1, hmode, rnd);
                op_byte(&mut dst[d + i], v, avg);
            }
        }
    } else {
        // Full pel: put_pixels{8,16}_c / avg_pixels{8,16}_c (rnd unused).
        debug_assert!(src_off + (W - 1) * src_stride + W <= src.len());
        for j in 0..W {
            let d = dst_off + j * dst_stride;
            let row = src_off + j * src_stride;
            for i in 0..W {
                op_byte(&mut dst[d + i], src[row + i] as i32, avg);
            }
        }
    }
}

/// `put_vc1_mspel_mc{1,2,3}{0,1,2,3}_c` / `put_vc1_mspel_mc{...}_16_c`
/// (8x8), scalar C reference.
#[allow(clippy::too_many_arguments)]
pub fn put_vc1_mspel_mc8_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    mspel_mc_scalar::<8>(
        false, dst, dst_off, dst_stride, src, src_off, src_stride, hmode, vmode, rnd,
    );
}

/// `avg_vc1_mspel_mc{...}_c` (8x8), scalar C reference.
#[allow(clippy::too_many_arguments)]
pub fn avg_vc1_mspel_mc8_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    mspel_mc_scalar::<8>(
        true, dst, dst_off, dst_stride, src, src_off, src_stride, hmode, vmode, rnd,
    );
}

/// `put_vc1_mspel_mc{...}_16_c` (16x16), scalar C reference.
#[allow(clippy::too_many_arguments)]
pub fn put_vc1_mspel_mc16_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    mspel_mc_scalar::<16>(
        false, dst, dst_off, dst_stride, src, src_off, src_stride, hmode, vmode, rnd,
    )
}

/// `avg_vc1_mspel_mc{...}_16_c` (16x16), scalar C reference.
#[allow(clippy::too_many_arguments)]
pub fn avg_vc1_mspel_mc16_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    mspel_mc_scalar::<16>(
        true, dst, dst_off, dst_stride, src, src_off, src_stride, hmode, vmode, rnd,
    )
}

// ---------------------------------------------------------------- scalar chroma

/// `put_/avg_no_rnd_vc1_chroma_mc{4,8}_c`: bilinear chroma interpolation.
/// `w` = 4 or 8, `x`/`y` in `0..=7`, `h` rows.
#[allow(clippy::too_many_arguments)]
pub fn chroma_mc_scalar(
    avg: bool,
    w: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    debug_assert!(w == 4 || w == 8);
    debug_assert!((0..8).contains(&x) && (0..8).contains(&y));
    debug_assert!(src_off + h * src_stride + w < src.len());
    debug_assert!(dst_off + h.saturating_sub(1) * dst_stride + w <= dst.len());
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    for j in 0..h {
        let s = src_off + j * src_stride;
        let dd = dst_off + j * dst_stride;
        for i in 0..w {
            // chroma_mc(i) = (A*src[i] + B*src[i+1] + C*src[stride+i]
            //                 + D*src[stride+i+1] + 32 - 4) >> 6
            let v = (a * src[s + i] as i32
                + b * src[s + i + 1] as i32
                + c * src[s + src_stride + i] as i32
                + d * src[s + src_stride + i + 1] as i32
                + 28)
                >> 6;
            op_byte(&mut dst[dd + i], v, avg);
        }
    }
}

/// `put_no_rnd_vc1_chroma_mc8_c`, scalar C reference.
#[allow(clippy::too_many_arguments)]
pub fn put_no_rnd_vc1_chroma_mc8_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    chroma_mc_scalar(
        false, 8, dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y,
    )
}

/// `avg_no_rnd_vc1_chroma_mc8_c`, scalar C reference.
#[allow(clippy::too_many_arguments)]
pub fn avg_no_rnd_vc1_chroma_mc8_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    chroma_mc_scalar(true, 8, dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y)
}

/// `put_no_rnd_vc1_chroma_mc4_c`, scalar C reference.
#[allow(clippy::too_many_arguments)]
pub fn put_no_rnd_vc1_chroma_mc4_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    chroma_mc_scalar(false, 4, dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y)
}

/// `avg_no_rnd_vc1_chroma_mc4_c`, scalar C reference.
#[allow(clippy::too_many_arguments)]
pub fn avg_no_rnd_vc1_chroma_mc4_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    chroma_mc_scalar(true, 4, dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y)
}

// ---------------------------------------------------------------- scalar sprite

/// `sprite_h_c`: horizontal 16.16 fixed-point interpolation.
/// `offset`/`advance` are the C `int` parameters (`offset >= 0`,
/// `src_off + (offset >> 16) + 1` readable for every step).
#[allow(clippy::too_many_arguments)]
pub fn sprite_h_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    offset: i32,
    advance: i32,
    count: i32,
) {
    debug_assert!(offset >= 0);
    let mut off = offset;
    let mut d = dst_off;
    for _ in 0..count {
        let i = src_off + (off >> 16) as usize;
        let a = src[i] as i32;
        let b = src[i + 1] as i32;
        // a + ((b - a) * (offset & 0xFFFF) >> 16) — always in [0, 255].
        dst[d] = (a + (((b - a) * (off & 0xFFFF)) >> 16)) as u8;
        d += 1;
        off = off.wrapping_add(advance);
    }
}

/// `sprite_v_single_c` (`scaled = 1`, one sprite).
#[allow(clippy::too_many_arguments)]
pub fn sprite_v_single_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src1b: &[u8],
    src1b_off: usize,
    offset: i32,
    width: usize,
) {
    for i in 0..width {
        let a = src1a[src1a_off + i] as i32;
        let b = src1b[src1b_off + i] as i32;
        // *dst++ = a1 — C assigns the int to uint8_t: truncation, not clip.
        // Wrapping mul/add: the C product is signed-overflow UB for extreme
        // offsets and two's-complement C wraps.
        let t = (b - a).wrapping_mul(offset) >> 16;
        dst[dst_off + i] = a.wrapping_add(t) as u8;
    }
}

/// `sprite_v_double_noscale_c` (`scaled = 0`, two sprites, alpha blend).
#[allow(clippy::too_many_arguments)]
pub fn sprite_v_double_noscale_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src2a: &[u8],
    src2a_off: usize,
    alpha: i32,
    width: usize,
) {
    for i in 0..width {
        let a1 = src1a[src1a_off + i] as i32;
        let a2 = src2a[src2a_off + i] as i32;
        let t = (a2 - a1).wrapping_mul(alpha) >> 16;
        dst[dst_off + i] = a1.wrapping_add(t) as u8;
    }
}

/// `sprite_v_double_onescale_c` (`scaled = 1`, two sprites).
#[allow(clippy::too_many_arguments)]
pub fn sprite_v_double_onescale_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src1b: &[u8],
    src1b_off: usize,
    offset1: i32,
    src2a: &[u8],
    src2a_off: usize,
    alpha: i32,
    width: usize,
) {
    for i in 0..width {
        let a = src1a[src1a_off + i] as i32;
        let b = src1b[src1b_off + i] as i32;
        let a1 = a.wrapping_add((b - a).wrapping_mul(offset1) >> 16);
        let a2 = src2a[src2a_off + i] as i32;
        let t = (a2 - a1).wrapping_mul(alpha) >> 16;
        dst[dst_off + i] = a1.wrapping_add(t) as u8;
    }
}

/// `sprite_v_double_twoscale_c` (`scaled = 2`, two sprites, both scaled).
#[allow(clippy::too_many_arguments)]
pub fn sprite_v_double_twoscale_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src1b: &[u8],
    src1b_off: usize,
    offset1: i32,
    src2a: &[u8],
    src2a_off: usize,
    src2b: &[u8],
    src2b_off: usize,
    offset2: i32,
    alpha: i32,
    width: usize,
) {
    for i in 0..width {
        let a = src1a[src1a_off + i] as i32;
        let b = src1b[src1b_off + i] as i32;
        let a1 = a.wrapping_add((b - a).wrapping_mul(offset1) >> 16);
        let a = src2a[src2a_off + i] as i32;
        let b = src2b[src2b_off + i] as i32;
        let a2 = a.wrapping_add((b - a).wrapping_mul(offset2) >> 16);
        let t = (a2 - a1).wrapping_mul(alpha) >> 16;
        dst[dst_off + i] = a1.wrapping_add(t) as u8;
    }
}

// ---------------------------------------------------------------- SIMD helpers

/// Splat a signed byte pair `(c0, c1)` into an `i16` for `pmaddubsw`
/// (low byte = first operand).
#[inline]
fn bpair(c0: i8, c1: i8) -> i16 {
    (((c1 as u8 as u16) << 8) | c0 as u8 as u16) as i16
}

/// Splat a signed word pair `(c0, c1)` into an `i32` for `pmaddwd`.
#[inline]
fn ipair(c0: i16, c1: i16) -> i32 {
    (((c1 as u16 as u32) << 16) | c0 as u16 as u32) as i32
}

/// The four bicubic tap coefficients per mode (C `vc1_mspel_*_filter_16bits`).
#[inline]
fn taps(mode: u8) -> (i16, i16, i16, i16) {
    match mode {
        1 => (-4, 53, 18, -3),
        2 => (-1, 9, 9, -1),
        _ => (-3, 18, 53, -4),
    }
}

// ---------------------------------------------------------------- SIMD: full pel

/// `ff_vc1_{put,avg}_mspel_mc00_{8,16}_sse2` (== `ff_{put,avg}_pixels{8,16}_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fpel_sse2<const W: usize>(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2 and the full-pel buffer contract;
    // every load/store below stays inside src/dst (rows 0..W, 8/16 bytes).
    unsafe {
        for j in 0..W {
            let s = src_off + j * src_stride;
            let d = dst_off + j * dst_stride;
            if W == 8 {
                let v = _mm_loadl_epi64(src.as_ptr().add(s) as *const __m128i);
                if avg {
                    let o = _mm_loadl_epi64(dst.as_ptr().add(d) as *const __m128i);
                    _mm_storel_epi64(
                        dst.as_mut_ptr().add(d) as *mut __m128i,
                        _mm_avg_epu8(v, o),
                    );
                } else {
                    _mm_storel_epi64(dst.as_mut_ptr().add(d) as *mut __m128i, v);
                }
            } else {
                let v = _mm_loadu_si128(src.as_ptr().add(s) as *const __m128i);
                if avg {
                    let o = _mm_loadu_si128(dst.as_ptr().add(d) as *const __m128i);
                    _mm_storeu_si128(
                        dst.as_mut_ptr().add(d) as *mut __m128i,
                        _mm_avg_epu8(v, o),
                    );
                } else {
                    _mm_storeu_si128(dst.as_mut_ptr().add(d) as *mut __m128i, v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- SIMD: axial horizontal

/// `ff_vc1_{put,avg}_mspel_mc{h}0_{8,16}_ssse3` (`HOR_8B` macro).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
unsafe fn hor_ssse3<const W: usize>(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    rnd: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, simd_rnd_ok(rnd) and the horizontal
    // buffer contract; the loads at src-1..src+2 read exactly the columns
    // -1..=w+1 the C reference reads (8/16 bytes per row).
    unsafe {
        let (c0, c1, c2, c3) = taps(hmode);
        // (src-1, src) takes (c0, c1); (src+2, src+1) takes (c3, c2).
        let m1 = _mm_set1_epi16(bpair(c0 as i8, c1 as i8));
        let m2 = _mm_set1_epi16(bpair(c3 as i8, c2 as i8));
        let round = if hmode == 2 { 8 - rnd } else { 32 - rnd };
        let shift = if hmode == 2 { 4 } else { 6 };
        let sh = _mm_cvtsi32_si128(shift);
        let rndv = _mm_set1_epi16(round as i16);
        for j in 0..W {
            let row = src_off + j * src_stride;
            let d = dst_off + j * dst_stride;
            if W == 8 {
                let a = _mm_loadl_epi64(src.as_ptr().add(row - 1) as *const __m128i);
                let b = _mm_loadl_epi64(src.as_ptr().add(row) as *const __m128i);
                let c = _mm_loadl_epi64(src.as_ptr().add(row + 1) as *const __m128i);
                let e = _mm_loadl_epi64(src.as_ptr().add(row + 2) as *const __m128i);
                let ab = _mm_unpacklo_epi8(a, b);
                let ec = _mm_unpacklo_epi8(e, c);
                let n = _mm_add_epi16(
                    _mm_maddubs_epi16(ab, m1),
                    _mm_maddubs_epi16(ec, m2),
                );
                let n = _mm_sra_epi16(_mm_add_epi16(n, rndv), sh);
                let p = _mm_packus_epi16(n, n);
                if avg {
                    let o = _mm_loadl_epi64(dst.as_ptr().add(d) as *const __m128i);
                    _mm_storel_epi64(
                        dst.as_mut_ptr().add(d) as *mut __m128i,
                        _mm_avg_epu8(p, o),
                    );
                } else {
                    _mm_storel_epi64(dst.as_mut_ptr().add(d) as *mut __m128i, p);
                }
            } else {
                let a = _mm_loadu_si128(src.as_ptr().add(row - 1) as *const __m128i);
                let b = _mm_loadu_si128(src.as_ptr().add(row) as *const __m128i);
                let c = _mm_loadu_si128(src.as_ptr().add(row + 1) as *const __m128i);
                let e = _mm_loadu_si128(src.as_ptr().add(row + 2) as *const __m128i);
                let ab_lo = _mm_unpacklo_epi8(a, b);
                let ab_hi = _mm_unpackhi_epi8(a, b);
                let ec_lo = _mm_unpacklo_epi8(e, c);
                let ec_hi = _mm_unpackhi_epi8(e, c);
                let n_lo = _mm_add_epi16(
                    _mm_maddubs_epi16(ab_lo, m1),
                    _mm_maddubs_epi16(ec_lo, m2),
                );
                let n_hi = _mm_add_epi16(
                    _mm_maddubs_epi16(ab_hi, m1),
                    _mm_maddubs_epi16(ec_hi, m2),
                );
                let n_lo = _mm_sra_epi16(_mm_add_epi16(n_lo, rndv), sh);
                let n_hi = _mm_sra_epi16(_mm_add_epi16(n_hi, rndv), sh);
                let p = _mm_packus_epi16(n_lo, n_hi);
                if avg {
                    let o = _mm_loadu_si128(dst.as_ptr().add(d) as *const __m128i);
                    _mm_storeu_si128(
                        dst.as_mut_ptr().add(d) as *mut __m128i,
                        _mm_avg_epu8(p, o),
                    );
                } else {
                    _mm_storeu_si128(dst.as_mut_ptr().add(d) as *mut __m128i, p);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- SIMD: axial vertical

/// `ff_vc1_{put,avg}_mspel_mc0{v}_{8,16}_ssse3` (`VER_8B` macro).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
unsafe fn ver_ssse3<const W: usize>(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    vmode: u8,
    rnd: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, simd_rnd_ok(rnd) and the vertical
    // buffer contract; loads read rows -1..=w+1, columns 0..=w-1 exactly.
    unsafe {
        let (c0, c1, c2, c3) = taps(vmode);
        // (row-1, row+1) and (row0, row+2) byte pairs.
        let m1 = _mm_set1_epi16(bpair(c0 as i8, c2 as i8));
        let m2 = _mm_set1_epi16(bpair(c1 as i8, c3 as i8));
        let round = if vmode == 2 { 7 + rnd } else { 31 + rnd };
        let shift = if vmode == 2 { 4 } else { 6 };
        let sh = _mm_cvtsi32_si128(shift);
        let rndv = _mm_set1_epi16(round as i16);
        for j in 0..W {
            let r0 = src_off + j * src_stride;
            let d = dst_off + j * dst_stride;
            if W == 8 {
                let rm1 = _mm_loadl_epi64(src.as_ptr().add(r0 - src_stride) as *const __m128i);
                let r0v = _mm_loadl_epi64(src.as_ptr().add(r0) as *const __m128i);
                let rp1 = _mm_loadl_epi64(src.as_ptr().add(r0 + src_stride) as *const __m128i);
                let rp2 = _mm_loadl_epi64(src.as_ptr().add(r0 + 2 * src_stride) as *const __m128i);
                let p1 = _mm_unpacklo_epi8(rm1, rp1);
                let p2 = _mm_unpacklo_epi8(r0v, rp2);
                let n = _mm_add_epi16(
                    _mm_maddubs_epi16(p1, m1),
                    _mm_maddubs_epi16(p2, m2),
                );
                let n = _mm_sra_epi16(_mm_add_epi16(n, rndv), sh);
                let p = _mm_packus_epi16(n, n);
                if avg {
                    let o = _mm_loadl_epi64(dst.as_ptr().add(d) as *const __m128i);
                    _mm_storel_epi64(
                        dst.as_mut_ptr().add(d) as *mut __m128i,
                        _mm_avg_epu8(p, o),
                    );
                } else {
                    _mm_storel_epi64(dst.as_mut_ptr().add(d) as *mut __m128i, p);
                }
            } else {
                let rm1 = _mm_loadu_si128(src.as_ptr().add(r0 - src_stride) as *const __m128i);
                let r0v = _mm_loadu_si128(src.as_ptr().add(r0) as *const __m128i);
                let rp1 = _mm_loadu_si128(src.as_ptr().add(r0 + src_stride) as *const __m128i);
                let rp2 = _mm_loadu_si128(src.as_ptr().add(r0 + 2 * src_stride) as *const __m128i);
                let p1_lo = _mm_unpacklo_epi8(rm1, rp1);
                let p1_hi = _mm_unpackhi_epi8(rm1, rp1);
                let p2_lo = _mm_unpacklo_epi8(r0v, rp2);
                let p2_hi = _mm_unpackhi_epi8(r0v, rp2);
                let n_lo = _mm_add_epi16(
                    _mm_maddubs_epi16(p1_lo, m1),
                    _mm_maddubs_epi16(p2_lo, m2),
                );
                let n_hi = _mm_add_epi16(
                    _mm_maddubs_epi16(p1_hi, m1),
                    _mm_maddubs_epi16(p2_hi, m2),
                );
                let n_lo = _mm_sra_epi16(_mm_add_epi16(n_lo, rndv), sh);
                let n_hi = _mm_sra_epi16(_mm_add_epi16(n_hi, rndv), sh);
                let p = _mm_packus_epi16(n_lo, n_hi);
                if avg {
                    let o = _mm_loadu_si128(dst.as_ptr().add(d) as *const __m128i);
                    _mm_storeu_si128(
                        dst.as_mut_ptr().add(d) as *mut __m128i,
                        _mm_avg_epu8(p, o),
                    );
                } else {
                    _mm_storeu_si128(dst.as_mut_ptr().add(d) as *mut __m128i, p);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- SIMD: two-pass

/// MMX two-pass quarter-pel (`vc1dsp_mmx.c` `VC1_MSPEL_MC` + the `shift2`
/// asm kernels), SSE2 vertical (`pmullw`) + SSE2 horizontal (`pmaddwd`,
/// 32-bit accumulate — see module docs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn two_pass_sse2<const W: usize>(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, simd_rnd_ok(rnd) and the two-pass
    // buffer contract including the one extra readable source byte (the
    // 4-byte tail loads). All tmp accesses are inside the local array.
    unsafe {
        let shift = (SHIFT_VALUE[hmode as usize] + SHIFT_VALUE[vmode as usize]) >> 1;
        let r_v = (1i32 << (shift - 1)).wrapping_add(rnd).wrapping_sub(1);
        let r_h = 64i32.wrapping_sub(rnd);
        let (v0, v1, v2, v3) = taps(vmode);
        let (h0, h1, h2, h3) = taps(hmode);
        let cv = [
            _mm_set1_epi16(v0),
            _mm_set1_epi16(v1),
            _mm_set1_epi16(v2),
            _mm_set1_epi16(v3),
        ];
        let rv = _mm_set1_epi16(r_v as i16);
        let sh = _mm_cvtsi32_si128(shift);
        let zero = _mm_setzero_si128();
        // Padded tmp row stride: 16 i16 (w=8) / 32 i16 (w=16).
        let tstride = if W == 8 { 16 } else { 32 };
        let mut tmp = [0i16; 32 * 16];
        let tp = tmp.as_mut_ptr();
        // C does `src -= 1`: column -1 of row 0.
        let base = src_off - 1;
        let om1 = base - src_stride;
        let o0 = base;
        let op1 = base + src_stride;
        let op2 = base + 2 * src_stride;

        // ---- vertical pass: tmp[j][i] = (ver16 + r_v) >> shift ----
        for j in 0..W {
            let a = om1 + j * src_stride;
            let b = o0 + j * src_stride;
            let c = op1 + j * src_stride;
            let d = op2 + j * src_stride;
            if W == 8 {
                // columns -1..=6 (8 bytes)
                let va = _mm_unpacklo_epi8(
                    _mm_loadl_epi64(src.as_ptr().add(a) as *const __m128i),
                    zero,
                );
                let vb = _mm_unpacklo_epi8(
                    _mm_loadl_epi64(src.as_ptr().add(b) as *const __m128i),
                    zero,
                );
                let vc = _mm_unpacklo_epi8(
                    _mm_loadl_epi64(src.as_ptr().add(c) as *const __m128i),
                    zero,
                );
                let vd = _mm_unpacklo_epi8(
                    _mm_loadl_epi64(src.as_ptr().add(d) as *const __m128i),
                    zero,
                );
                let n = _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(va, cv[0]), _mm_mullo_epi16(vb, cv[1])),
                    _mm_add_epi16(_mm_mullo_epi16(vc, cv[2]), _mm_mullo_epi16(vd, cv[3])),
                );
                let n = _mm_sra_epi16(_mm_add_epi16(n, rv), sh);
                _mm_storeu_si128(tp.add(j * tstride) as *mut __m128i, n);
                // columns 7..=10 (4 bytes at column 7)
                let va = _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((src.as_ptr().add(a + 8) as *const i32).read_unaligned()),
                    zero,
                );
                let vb = _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((src.as_ptr().add(b + 8) as *const i32).read_unaligned()),
                    zero,
                );
                let vc = _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((src.as_ptr().add(c + 8) as *const i32).read_unaligned()),
                    zero,
                );
                let vd = _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((src.as_ptr().add(d + 8) as *const i32).read_unaligned()),
                    zero,
                );
                let n = _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(va, cv[0]), _mm_mullo_epi16(vb, cv[1])),
                    _mm_add_epi16(_mm_mullo_epi16(vc, cv[2]), _mm_mullo_epi16(vd, cv[3])),
                );
                let n = _mm_sra_epi16(_mm_add_epi16(n, rv), sh);
                _mm_storel_epi64(tp.add(j * tstride + 8) as *mut __m128i, n);
            } else {
                // columns -1..=14 (16 bytes, two 8-wide halves)
                let ra = _mm_loadu_si128(src.as_ptr().add(a) as *const __m128i);
                let rb = _mm_loadu_si128(src.as_ptr().add(b) as *const __m128i);
                let rc = _mm_loadu_si128(src.as_ptr().add(c) as *const __m128i);
                let rd = _mm_loadu_si128(src.as_ptr().add(d) as *const __m128i);
                let va_lo = _mm_unpacklo_epi8(ra, zero);
                let va_hi = _mm_unpackhi_epi8(ra, zero);
                let vb_lo = _mm_unpacklo_epi8(rb, zero);
                let vb_hi = _mm_unpackhi_epi8(rb, zero);
                let vc_lo = _mm_unpacklo_epi8(rc, zero);
                let vc_hi = _mm_unpackhi_epi8(rc, zero);
                let vd_lo = _mm_unpacklo_epi8(rd, zero);
                let vd_hi = _mm_unpackhi_epi8(rd, zero);
                let n_lo = _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(va_lo, cv[0]), _mm_mullo_epi16(vb_lo, cv[1])),
                    _mm_add_epi16(_mm_mullo_epi16(vc_lo, cv[2]), _mm_mullo_epi16(vd_lo, cv[3])),
                );
                let n_hi = _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(va_hi, cv[0]), _mm_mullo_epi16(vb_hi, cv[1])),
                    _mm_add_epi16(_mm_mullo_epi16(vc_hi, cv[2]), _mm_mullo_epi16(vd_hi, cv[3])),
                );
                let n_lo = _mm_sra_epi16(_mm_add_epi16(n_lo, rv), sh);
                let n_hi = _mm_sra_epi16(_mm_add_epi16(n_hi, rv), sh);
                _mm_storeu_si128(tp.add(j * tstride) as *mut __m128i, n_lo);
                _mm_storeu_si128(tp.add(j * tstride + 8) as *mut __m128i, n_hi);
                // columns 15..=18 (4 bytes at column 15)
                let va = _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((src.as_ptr().add(a + 16) as *const i32).read_unaligned()),
                    zero,
                );
                let vb = _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((src.as_ptr().add(b + 16) as *const i32).read_unaligned()),
                    zero,
                );
                let vc = _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((src.as_ptr().add(c + 16) as *const i32).read_unaligned()),
                    zero,
                );
                let vd = _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((src.as_ptr().add(d + 16) as *const i32).read_unaligned()),
                    zero,
                );
                let n = _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(va, cv[0]), _mm_mullo_epi16(vb, cv[1])),
                    _mm_add_epi16(_mm_mullo_epi16(vc, cv[2]), _mm_mullo_epi16(vd, cv[3])),
                );
                let n = _mm_sra_epi16(_mm_add_epi16(n, rv), sh);
                _mm_storel_epi64(tp.add(j * tstride + 16) as *mut __m128i, n);
            }
        }

        // ---- horizontal pass: dst[j][i] = clip((hor16 + r_h) >> 7) ----
        let c01 = _mm_set1_epi32(ipair(h0, h1));
        let c23 = _mm_set1_epi32(ipair(h2, h3));
        let rh = _mm_set1_epi32(r_h);
        for j in 0..W {
            let trow = tp.add(j * tstride);
            let d = dst_off + j * dst_stride;
            let mut i = 0usize;
            while i < W {
                // 8 outputs from tmp[i..=i+10]
                let t0 = _mm_loadu_si128(trow.add(i) as *const __m128i);
                let t1 = _mm_loadu_si128(trow.add(i + 1) as *const __m128i);
                let t2 = _mm_loadu_si128(trow.add(i + 2) as *const __m128i);
                let t3 = _mm_loadu_si128(trow.add(i + 3) as *const __m128i);
                let s01_lo = _mm_madd_epi16(_mm_unpacklo_epi16(t0, t1), c01);
                let s01_hi = _mm_madd_epi16(_mm_unpackhi_epi16(t0, t1), c01);
                let s23_lo = _mm_madd_epi16(_mm_unpacklo_epi16(t2, t3), c23);
                let s23_hi = _mm_madd_epi16(_mm_unpackhi_epi16(t2, t3), c23);
                let r_lo =
                    _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(s01_lo, s23_lo), rh), 7);
                let r_hi =
                    _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(s01_hi, s23_hi), rh), 7);
                let p16 = _mm_packs_epi32(r_lo, r_hi);
                let p8 = _mm_packus_epi16(p16, p16);
                if avg {
                    let o = _mm_loadl_epi64(dst.as_ptr().add(d + i) as *const __m128i);
                    _mm_storel_epi64(
                        dst.as_mut_ptr().add(d + i) as *mut __m128i,
                        _mm_avg_epu8(p8, o),
                    );
                } else {
                    _mm_storel_epi64(dst.as_mut_ptr().add(d + i) as *mut __m128i, p8);
                }
                i += 8;
            }
        }
    }
}

/// AVX2 16-wide two-pass (the only kernel where a 256-bit register fits a
/// whole row). Same semantics as [`two_pass_sse2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn two_pass_avx2(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, simd_rnd_ok(rnd) and the two-pass
    // buffer contract including the one extra readable source byte.
    unsafe {
        const W: usize = 16;
        let shift = (SHIFT_VALUE[hmode as usize] + SHIFT_VALUE[vmode as usize]) >> 1;
        let r_v = (1i32 << (shift - 1)).wrapping_add(rnd).wrapping_sub(1);
        let r_h = 64i32.wrapping_sub(rnd);
        let (v0, v1, v2, v3) = taps(vmode);
        let (h0, h1, h2, h3) = taps(hmode);
        let cv = [
            _mm256_set1_epi16(v0),
            _mm256_set1_epi16(v1),
            _mm256_set1_epi16(v2),
            _mm256_set1_epi16(v3),
        ];
        let cv128 = [
            _mm_set1_epi16(v0),
            _mm_set1_epi16(v1),
            _mm_set1_epi16(v2),
            _mm_set1_epi16(v3),
        ];
        let rv = _mm256_set1_epi16(r_v as i16);
        let rv128 = _mm_set1_epi16(r_v as i16);
        let sh = _mm_cvtsi32_si128(shift);
        let zero = _mm_setzero_si128();
        let tstride = 32usize;
        let mut tmp = [0i16; 32 * 16];
        let tp = tmp.as_mut_ptr();
        let base = src_off - 1;
        let om1 = base - src_stride;
        let o0 = base;
        let op1 = base + src_stride;
        let op2 = base + 2 * src_stride;

        // ---- vertical pass ----
        for j in 0..W {
            let a = om1 + j * src_stride;
            let b = o0 + j * src_stride;
            let c = op1 + j * src_stride;
            let d = op2 + j * src_stride;
            let va = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().add(a) as *const __m128i));
            let vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().add(b) as *const __m128i));
            let vc = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().add(c) as *const __m128i));
            let vd = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().add(d) as *const __m128i));
            let n = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_mullo_epi16(va, cv[0]),
                    _mm256_mullo_epi16(vb, cv[1]),
                ),
                _mm256_add_epi16(
                    _mm256_mullo_epi16(vc, cv[2]),
                    _mm256_mullo_epi16(vd, cv[3]),
                ),
            );
            let n = _mm256_sra_epi16(_mm256_add_epi16(n, rv), sh);
            _mm256_storeu_si256(tp.add(j * tstride) as *mut __m256i, n);
            // columns 15..=18 (4 bytes at column 15)
            let va = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128((src.as_ptr().add(a + 16) as *const i32).read_unaligned()),
                zero,
            );
            let vb = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128((src.as_ptr().add(b + 16) as *const i32).read_unaligned()),
                zero,
            );
            let vc = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128((src.as_ptr().add(c + 16) as *const i32).read_unaligned()),
                zero,
            );
            let vd = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128((src.as_ptr().add(d + 16) as *const i32).read_unaligned()),
                zero,
            );
            let n = _mm_add_epi16(
                _mm_add_epi16(
                    _mm_mullo_epi16(va, cv128[0]),
                    _mm_mullo_epi16(vb, cv128[1]),
                ),
                _mm_add_epi16(
                    _mm_mullo_epi16(vc, cv128[2]),
                    _mm_mullo_epi16(vd, cv128[3]),
                ),
            );
            let n = _mm_sra_epi16(_mm_add_epi16(n, rv128), sh);
            _mm_storel_epi64(tp.add(j * tstride + 16) as *mut __m128i, n);
        }

        // ---- horizontal pass (16 outputs at once) ----
        let c01 = _mm256_set1_epi32(ipair(h0, h1));
        let c23 = _mm256_set1_epi32(ipair(h2, h3));
        let rh = _mm256_set1_epi32(r_h);
        for j in 0..W {
            let trow = tp.add(j * tstride);
            let d = dst_off + j * dst_stride;
            let t0 = _mm256_loadu_si256(trow as *const __m256i);
            let t1 = _mm256_loadu_si256(trow.add(1) as *const __m256i);
            let t2 = _mm256_loadu_si256(trow.add(2) as *const __m256i);
            let t3 = _mm256_loadu_si256(trow.add(3) as *const __m256i);
            let s01_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(t0, t1), c01);
            let s01_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(t0, t1), c01);
            let s23_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(t2, t3), c23);
            let s23_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(t2, t3), c23);
            let r_lo = _mm256_srai_epi32(
                _mm256_add_epi32(_mm256_add_epi32(s01_lo, s23_lo), rh),
                7,
            );
            let r_hi = _mm256_srai_epi32(
                _mm256_add_epi32(_mm256_add_epi32(s01_hi, s23_hi), rh),
                7,
            );
            // lane0 = outputs 0..7, lane1 = outputs 8..15
            let p16 = _mm256_packs_epi32(r_lo, r_hi);
            let p8 = _mm256_packus_epi16(p16, p16);
            let lo = _mm256_castsi256_si128(p8);
            let hi = _mm256_extracti128_si256(p8, 1);
            let res = _mm_unpacklo_epi64(lo, hi);
            if avg {
                let o = _mm_loadu_si128(dst.as_ptr().add(d) as *const __m128i);
                _mm_storeu_si128(
                    dst.as_mut_ptr().add(d) as *mut __m128i,
                    _mm_avg_epu8(res, o),
                );
            } else {
                _mm_storeu_si128(dst.as_mut_ptr().add(d) as *mut __m128i, res);
            }
        }
    }
}

// ---------------------------------------------------------------- SIMD: chroma 8

/// `ff_{put,avg}_vc1_chroma_mc8_nornd_ssse3` (general bilinear formula;
/// the asm's x==0/y==0 special cases are semantically identical).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
unsafe fn chroma8_ssse3(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3 and the chroma buffer contract; the
    // 8-byte loads read columns 0..=8 of rows 0..=h exactly.
    unsafe {
        let a = (8 - x) * (8 - y);
        let b = x * (8 - y);
        let c = (8 - x) * y;
        let d = x * y;
        let ab = _mm_set1_epi16(bpair(a as i8, b as i8));
        let cd = _mm_set1_epi16(bpair(c as i8, d as i8));
        let bias = _mm_set1_epi16(28);
        for j in 0..h {
            let s = src_off + j * src_stride;
            let dd = dst_off + j * dst_stride;
            let top = _mm_loadl_epi64(src.as_ptr().add(s) as *const __m128i);
            let top1 = _mm_loadl_epi64(src.as_ptr().add(s + 1) as *const __m128i);
            let bot = _mm_loadl_epi64(src.as_ptr().add(s + src_stride) as *const __m128i);
            let bot1 = _mm_loadl_epi64(src.as_ptr().add(s + src_stride + 1) as *const __m128i);
            let pt = _mm_unpacklo_epi8(top, top1);
            let pb = _mm_unpacklo_epi8(bot, bot1);
            let n = _mm_add_epi16(_mm_maddubs_epi16(pt, ab), _mm_maddubs_epi16(pb, cd));
            let n = _mm_add_epi16(n, bias);
            let n = _mm_srli_epi16(n, 6);
            let p = _mm_packus_epi16(n, n);
            if avg {
                let o = _mm_loadl_epi64(dst.as_ptr().add(dd) as *const __m128i);
                _mm_storel_epi64(
                    dst.as_mut_ptr().add(dd) as *mut __m128i,
                    _mm_avg_epu8(p, o),
                );
            } else {
                _mm_storel_epi64(dst.as_mut_ptr().add(dd) as *mut __m128i, p);
            }
        }
    }
}

// ---------------------------------------------------------------- dispatch

/// `put_vc1_mspel_mc{...}_c` 8x8 with runtime dispatch (SSE2/SSSE3,
/// mask-aware; scalar C fallback).
#[allow(clippy::too_many_arguments)]
pub fn put_vc1_mspel_mc8(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    debug_assert!(hmode <= 3 && vmode <= 3);
    #[cfg(target_arch = "x86_64")]
    {
        if simd_rnd_ok(rnd) && mspel_dst_ok(dst, dst_off, dst_stride, 8) {
            if has_sse2() && std::is_x86_feature_detected!("sse2") {
                if hmode == 0 && vmode == 0 {
                    if mspel_simd_src_ok(src, src_off, src_stride, 8, 0) {
                        // SAFETY: SSE2 confirmed and the full-pel contract
                        // holds; fpel reads exactly rows 0..7, cols 0..7.
                        unsafe {
                            fpel_sse2::<8>(
                                false, dst, dst_off, dst_stride, src, src_off, src_stride,
                            )
                        };
                        return;
                    }
                } else if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                    if vmode == 0 && mspel_simd_src_ok(src, src_off, src_stride, 8, 1) {
                        // SAFETY: SSSE3 confirmed; hor reads exactly the C
                        // columns -1..=7 of rows 0..7.
                        unsafe {
                            hor_ssse3::<8>(
                                false, dst, dst_off, dst_stride, src, src_off, src_stride,
                                hmode, rnd,
                            )
                        };
                        return;
                    }
                    if hmode == 0 && mspel_simd_src_ok(src, src_off, src_stride, 8, 2) {
                        // SAFETY: SSSE3 confirmed; ver reads exactly rows
                        // -1..=9, cols 0..=7.
                        unsafe {
                            ver_ssse3::<8>(
                                false, dst, dst_off, dst_stride, src, src_off, src_stride,
                                vmode, rnd,
                            )
                        };
                        return;
                    }
                    if hmode != 0
                        && vmode != 0
                        && mspel_simd_src_ok(src, src_off, src_stride, 8, 3)
                    {
                        // SAFETY: SSSE3 confirmed (SSE2 subset); the extra
                        // tail byte is available per the case-3 contract.
                        unsafe {
                            two_pass_sse2::<8>(
                                false, dst, dst_off, dst_stride, src, src_off, src_stride,
                                hmode, vmode, rnd,
                            )
                        };
                        return;
                    }
                }
            }
        }
    }
    put_vc1_mspel_mc8_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, hmode, vmode, rnd,
    )
}

/// `avg_vc1_mspel_mc{...}_c` 8x8 with runtime dispatch.
#[allow(clippy::too_many_arguments)]
pub fn avg_vc1_mspel_mc8(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    debug_assert!(hmode <= 3 && vmode <= 3);
    #[cfg(target_arch = "x86_64")]
    {
        if simd_rnd_ok(rnd) && mspel_dst_ok(dst, dst_off, dst_stride, 8) {
            if has_sse2() && std::is_x86_feature_detected!("sse2") {
                if hmode == 0 && vmode == 0 {
                    if mspel_simd_src_ok(src, src_off, src_stride, 8, 0) {
                        // SAFETY: as in put_vc1_mspel_mc8.
                        unsafe {
                            fpel_sse2::<8>(
                                true, dst, dst_off, dst_stride, src, src_off, src_stride,
                            )
                        };
                        return;
                    }
                } else if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                    if vmode == 0 && mspel_simd_src_ok(src, src_off, src_stride, 8, 1) {
                        // SAFETY: as in put_vc1_mspel_mc8.
                        unsafe {
                            hor_ssse3::<8>(
                                true, dst, dst_off, dst_stride, src, src_off, src_stride,
                                hmode, rnd,
                            )
                        };
                        return;
                    }
                    if hmode == 0 && mspel_simd_src_ok(src, src_off, src_stride, 8, 2) {
                        // SAFETY: as in put_vc1_mspel_mc8.
                        unsafe {
                            ver_ssse3::<8>(
                                true, dst, dst_off, dst_stride, src, src_off, src_stride,
                                vmode, rnd,
                            )
                        };
                        return;
                    }
                    if hmode != 0
                        && vmode != 0
                        && mspel_simd_src_ok(src, src_off, src_stride, 8, 3)
                    {
                        // SAFETY: as in put_vc1_mspel_mc8.
                        unsafe {
                            two_pass_sse2::<8>(
                                true, dst, dst_off, dst_stride, src, src_off, src_stride,
                                hmode, vmode, rnd,
                            )
                        };
                        return;
                    }
                }
            }
        }
    }
    avg_vc1_mspel_mc8_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, hmode, vmode, rnd,
    )
}

/// `put_vc1_mspel_mc{...}_16_c` 16x16 with runtime dispatch (AVX2 two-pass
/// when available).
#[allow(clippy::too_many_arguments)]
pub fn put_vc1_mspel_mc16(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    debug_assert!(hmode <= 3 && vmode <= 3);
    #[cfg(target_arch = "x86_64")]
    {
        if simd_rnd_ok(rnd) && mspel_dst_ok(dst, dst_off, dst_stride, 16) {
            if has_sse2() && std::is_x86_feature_detected!("sse2") {
                if hmode == 0 && vmode == 0 {
                    if mspel_simd_src_ok(src, src_off, src_stride, 16, 0) {
                        // SAFETY: as in put_vc1_mspel_mc8 (16-wide fpel).
                        unsafe {
                            fpel_sse2::<16>(
                                false, dst, dst_off, dst_stride, src, src_off, src_stride,
                            )
                        };
                        return;
                    }
                } else if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                    if vmode == 0 && mspel_simd_src_ok(src, src_off, src_stride, 16, 1) {
                        // SAFETY: SSSE3 confirmed; hor reads exactly the C
                        // columns -1..=17 of rows 0..15.
                        unsafe {
                            hor_ssse3::<16>(
                                false, dst, dst_off, dst_stride, src, src_off, src_stride,
                                hmode, rnd,
                            )
                        };
                        return;
                    }
                    if hmode == 0 && mspel_simd_src_ok(src, src_off, src_stride, 16, 2) {
                        // SAFETY: SSSE3 confirmed; ver reads exactly rows
                        // -1..=17, cols 0..=15.
                        unsafe {
                            ver_ssse3::<16>(
                                false, dst, dst_off, dst_stride, src, src_off, src_stride,
                                vmode, rnd,
                            )
                        };
                        return;
                    }
                    if hmode != 0
                        && vmode != 0
                        && mspel_simd_src_ok(src, src_off, src_stride, 16, 3)
                    {
                        if has_avx2() && std::is_x86_feature_detected!("avx2") {
                            // SAFETY: AVX2 confirmed; the extra tail byte is
                            // available per the case-3 contract.
                            unsafe {
                                two_pass_avx2(
                                    false, dst, dst_off, dst_stride, src, src_off, src_stride,
                                    hmode, vmode, rnd,
                                )
                            };
                            return;
                        }
                        // SAFETY: SSSE3 confirmed (SSE2 subset).
                        unsafe {
                            two_pass_sse2::<16>(
                                false, dst, dst_off, dst_stride, src, src_off, src_stride,
                                hmode, vmode, rnd,
                            )
                        };
                        return;
                    }
                }
            }
        }
    }
    put_vc1_mspel_mc16_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, hmode, vmode, rnd,
    )
}

/// `avg_vc1_mspel_mc{...}_16_c` 16x16 with runtime dispatch.
#[allow(clippy::too_many_arguments)]
pub fn avg_vc1_mspel_mc16(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    hmode: u8,
    vmode: u8,
    rnd: i32,
) {
    debug_assert!(hmode <= 3 && vmode <= 3);
    #[cfg(target_arch = "x86_64")]
    {
        if simd_rnd_ok(rnd) && mspel_dst_ok(dst, dst_off, dst_stride, 16) {
            if has_sse2() && std::is_x86_feature_detected!("sse2") {
                if hmode == 0 && vmode == 0 {
                    if mspel_simd_src_ok(src, src_off, src_stride, 16, 0) {
                        // SAFETY: as in put_vc1_mspel_mc16.
                        unsafe {
                            fpel_sse2::<16>(
                                true, dst, dst_off, dst_stride, src, src_off, src_stride,
                            )
                        };
                        return;
                    }
                } else if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                    if vmode == 0 && mspel_simd_src_ok(src, src_off, src_stride, 16, 1) {
                        // SAFETY: as in put_vc1_mspel_mc16.
                        unsafe {
                            hor_ssse3::<16>(
                                true, dst, dst_off, dst_stride, src, src_off, src_stride,
                                hmode, rnd,
                            )
                        };
                        return;
                    }
                    if hmode == 0 && mspel_simd_src_ok(src, src_off, src_stride, 16, 2) {
                        // SAFETY: as in put_vc1_mspel_mc16.
                        unsafe {
                            ver_ssse3::<16>(
                                true, dst, dst_off, dst_stride, src, src_off, src_stride,
                                vmode, rnd,
                            )
                        };
                        return;
                    }
                    if hmode != 0
                        && vmode != 0
                        && mspel_simd_src_ok(src, src_off, src_stride, 16, 3)
                    {
                        if has_avx2() && std::is_x86_feature_detected!("avx2") {
                            // SAFETY: AVX2 confirmed.
                            unsafe {
                                two_pass_avx2(
                                    true, dst, dst_off, dst_stride, src, src_off, src_stride,
                                    hmode, vmode, rnd,
                                )
                            };
                            return;
                        }
                        // SAFETY: SSSE3 confirmed (SSE2 subset).
                        unsafe {
                            two_pass_sse2::<16>(
                                true, dst, dst_off, dst_stride, src, src_off, src_stride,
                                hmode, vmode, rnd,
                            )
                        };
                        return;
                    }
                }
            }
        }
    }
    avg_vc1_mspel_mc16_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, hmode, vmode, rnd,
    )
}

/// `put_no_rnd_vc1_chroma_mc8_c` with runtime dispatch (SSSE3 8-wide).
#[allow(clippy::too_many_arguments)]
pub fn put_no_rnd_vc1_chroma_mc8(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    debug_assert!((0..8).contains(&x) && (0..8).contains(&y));
    #[cfg(target_arch = "x86_64")]
    {
        if has_ssse3()
            && std::is_x86_feature_detected!("ssse3")
            && src_off + h * src_stride + 9 <= src.len()
            && dst_off + h.saturating_sub(1) * dst_stride + 8 <= dst.len()
        {
            // SAFETY: SSSE3 confirmed and the chroma contract holds; the
            // 8-byte loads read columns 0..=8 of rows 0..=h exactly.
            unsafe {
                chroma8_ssse3(
                    false, dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y,
                )
            };
            return;
        }
    }
    put_no_rnd_vc1_chroma_mc8_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y,
    )
}

/// `avg_no_rnd_vc1_chroma_mc8_c` with runtime dispatch.
#[allow(clippy::too_many_arguments)]
pub fn avg_no_rnd_vc1_chroma_mc8(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    debug_assert!((0..8).contains(&x) && (0..8).contains(&y));
    #[cfg(target_arch = "x86_64")]
    {
        if has_ssse3()
            && std::is_x86_feature_detected!("ssse3")
            && src_off + h * src_stride + 9 <= src.len()
            && dst_off + h.saturating_sub(1) * dst_stride + 8 <= dst.len()
        {
            // SAFETY: as in put_no_rnd_vc1_chroma_mc8.
            unsafe {
                chroma8_ssse3(
                    true, dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y,
                )
            };
            return;
        }
    }
    avg_no_rnd_vc1_chroma_mc8_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y,
    )
}

/// `put_no_rnd_vc1_chroma_mc4_c` (no upstream x86 SIMD; scalar C path).
#[allow(clippy::too_many_arguments)]
pub fn put_no_rnd_vc1_chroma_mc4(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    put_no_rnd_vc1_chroma_mc4_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y,
    )
}

/// `avg_no_rnd_vc1_chroma_mc4_c` (no upstream x86 SIMD; scalar C path).
#[allow(clippy::too_many_arguments)]
pub fn avg_no_rnd_vc1_chroma_mc4(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    avg_no_rnd_vc1_chroma_mc4_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, h, x, y,
    )
}

/// `sprite_h_c` (no upstream x86 SIMD; scalar C path).
pub fn sprite_h(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    offset: i32,
    advance: i32,
    count: i32,
) {
    sprite_h_scalar(dst, dst_off, src, src_off, offset, advance, count)
}

/// `sprite_v_single_c` (no upstream x86 SIMD; scalar C path).
#[allow(clippy::too_many_arguments)]
pub fn sprite_v_single(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src1b: &[u8],
    src1b_off: usize,
    offset: i32,
    width: usize,
) {
    sprite_v_single_scalar(
        dst, dst_off, src1a, src1a_off, src1b, src1b_off, offset, width,
    )
}

/// `sprite_v_double_noscale_c` (no upstream x86 SIMD; scalar C path).
#[allow(clippy::too_many_arguments)]
pub fn sprite_v_double_noscale(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src2a: &[u8],
    src2a_off: usize,
    alpha: i32,
    width: usize,
) {
    sprite_v_double_noscale_scalar(
        dst, dst_off, src1a, src1a_off, src2a, src2a_off, alpha, width,
    )
}

/// `sprite_v_double_onescale_c` (no upstream x86 SIMD; scalar C path).
#[allow(clippy::too_many_arguments)]
pub fn sprite_v_double_onescale(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src1b: &[u8],
    src1b_off: usize,
    offset1: i32,
    src2a: &[u8],
    src2a_off: usize,
    alpha: i32,
    width: usize,
) {
    sprite_v_double_onescale_scalar(
        dst, dst_off, src1a, src1a_off, src1b, src1b_off, offset1, src2a, src2a_off, alpha,
        width,
    )
}

/// `sprite_v_double_twoscale_c` (no upstream x86 SIMD; scalar C path).
#[allow(clippy::too_many_arguments)]
pub fn sprite_v_double_twoscale(
    dst: &mut [u8],
    dst_off: usize,
    src1a: &[u8],
    src1a_off: usize,
    src1b: &[u8],
    src1b_off: usize,
    offset1: i32,
    src2a: &[u8],
    src2a_off: usize,
    src2b: &[u8],
    src2b_off: usize,
    offset2: i32,
    alpha: i32,
    width: usize,
) {
    sprite_v_double_twoscale_scalar(
        dst, dst_off, src1a, src1a_off, src1b, src1b_off, offset1, src2a, src2a_off, src2b,
        src2b_off, offset2, alpha, width,
    )
}

// ---------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG (Numerical Recipes constants).
    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    /// Buffers satisfying the strictest (two-pass) contract, with slack.
    fn make_case(w: usize, stride: usize, seed: u32) -> (Vec<u8>, usize, Vec<u8>, usize) {
        let so = stride + 1;
        let slen = so + (w + 1) * stride + w + 8;
        let src = pattern(slen, seed);
        let do_ = stride;
        let dlen = do_ + (w - 1) * stride + w + 8;
        (src, so, vec![0u8; dlen], do_)
    }

    #[test]
    fn scalar_core_matches_public_all_modes() {
        for &w in &[8usize, 16] {
            for hmode in 0..=3u8 {
                for vmode in 0..=3u8 {
                    for &rnd in &[0i32, 1, 64] {
                        for &avg in &[false, true] {
                            let stride = w + 5;
                            let (src, so, mut d0, do_) =
                                make_case(w, stride, 0x1234 ^ (w as u32));
                            let mut d1 = d0.clone();
                            match (w, avg) {
                                (8, false) => {
                                    mspel_mc_scalar::<8>(avg, &mut d0, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                    put_vc1_mspel_mc8_scalar(&mut d1, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                }
                                (8, true) => {
                                    mspel_mc_scalar::<8>(avg, &mut d0, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                    avg_vc1_mspel_mc8_scalar(&mut d1, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                }
                                (_, false) => {
                                    mspel_mc_scalar::<16>(avg, &mut d0, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                    put_vc1_mspel_mc16_scalar(&mut d1, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                }
                                (_, true) => {
                                    mspel_mc_scalar::<16>(avg, &mut d0, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                    avg_vc1_mspel_mc16_scalar(&mut d1, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                }
                            }
                            assert_eq!(d0, d1, "w={w} h={hmode} v={vmode} rnd={rnd} avg={avg}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_mspel_matches_scalar() {
        if !has_sse2() || !std::is_x86_feature_detected!("sse2") {
            return;
        }
        for &w in &[8usize, 16] {
            for hmode in 0..=3u8 {
                for vmode in 0..=3u8 {
                    for &rnd in &[0i32, 1] {
                        for &avg in &[false, true] {
                            let stride = w + 3;
                            let (src, so, mut d0, do_) =
                                make_case(w, stride, 0xBEEF ^ (w as u32));
                            let mut d1 = d0.clone();
                            match (w, avg) {
                                (8, false) => {
                                    put_vc1_mspel_mc8_scalar(&mut d0, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                    put_vc1_mspel_mc8(&mut d1, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                }
                                (8, true) => {
                                    avg_vc1_mspel_mc8_scalar(&mut d0, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                    avg_vc1_mspel_mc8(&mut d1, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                }
                                (_, false) => {
                                    put_vc1_mspel_mc16_scalar(&mut d0, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                    put_vc1_mspel_mc16(&mut d1, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                }
                                (_, true) => {
                                    avg_vc1_mspel_mc16_scalar(&mut d0, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                    avg_vc1_mspel_mc16(&mut d1, do_, stride, &src, so, stride, hmode, vmode, rnd);
                                }
                            }
                            assert_eq!(d0, d1, "w={w} h={hmode} v={vmode} rnd={rnd} avg={avg}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_chroma_matches_scalar() {
        if !has_ssse3() || !std::is_x86_feature_detected!("ssse3") {
            return;
        }
        for x in 0..8i32 {
            for y in 0..8i32 {
                for &h in &[1usize, 2, 7, 8, 9] {
                    let stride = 11;
                    let src = pattern(12 + 10 * stride, 0x5555);
                    let mut d0 = vec![0u8; 12 + 10 * stride];
                    let mut d1 = d0.clone();
                    put_no_rnd_vc1_chroma_mc8_scalar(&mut d0, stride, stride, &src, stride, stride, h, x, y);
                    put_no_rnd_vc1_chroma_mc8(&mut d1, stride, stride, &src, stride, stride, h, x, y);
                    assert_eq!(d0, d1, "put x={x} y={y} h={h}");
                    let mut d2 = vec![0u8; 12 + 10 * stride];
                    let mut d3 = d2.clone();
                    avg_no_rnd_vc1_chroma_mc8_scalar(&mut d2, stride, stride, &src, stride, stride, h, x, y);
                    avg_no_rnd_vc1_chroma_mc8(&mut d3, stride, stride, &src, stride, stride, h, x, y);
                    assert_eq!(d2, d3, "avg x={x} y={y} h={h}");
                }
            }
        }
    }
}
