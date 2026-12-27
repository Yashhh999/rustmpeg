//! H.264/AVC quarter-pixel luma motion compensation.
//!
//! Ported from `libavcodec/x86/h264_qpel_8bit.asm` (FFmpeg release/9.1) and
//! the C reference `libavcodec/h264qpel.c` -> `h264qpel_template.c`
//! (with `hpel_template.c`, `pel_template.c`, `rnd_avg.h`).  The module
//! implements the full 16-entry qpel table for the 4/8/16 luma block sizes,
//! for both `put` (overwrite) and `avg` (rounded-average into the
//! destination) flavours.
//!
//! # Bit-exactness notes / traps
//!
//! * **The C reference is the oracle.**  Every kernel is differential-tested
//!   against a literal transcription of `h264qpel_template.c`
//!   ([`h264qpel_c`]).  The scalar fallbacks are *not* stubs: they are the
//!   same transcription and are what the dispatch falls back to.
//! * **16-bit lanes are exact for the first pass.**  The horizontal/vertical
//!   6-tap filters `20*(a+b) - 5*(c+d) + (e+f)` on `u8` input range over
//!   `[-2550, 10710]`, well inside `i16`, so the asm's `pmullw`/`paddw`/
//!   `psubw` 16-bit lanes reproduce the C `int` arithmetic bit-for-bit.
//!   The rounding `+16` and the `>>5` are applied exactly as in C.
//! * **The 2-D (`hv`) filter is widened to 32-bit lanes.**  The second pass
//!   combines `int16` temps with coefficients up to 20, reaching ~`4.7e5`,
//!   which does *not* fit `i16`.  The asm hides this with a shift
//!   decomposition + `paddsw`; the Rust kernels instead sign-extend the
//!   temps to `i32` (`pmaddwd`) and shift right by 10, which is the C
//!   `int` arithmetic exactly.  See [`hv_lowpass_second_scalar`].
//! * **Rounding of the 2-D filter.**  C does horizontal-first into an
//!   `int16` temp (no rounding) then vertical with `+512 >> 10` (`op2`).
//!   The asm instead does vertical-first into an `int16` temp *with*
//!   `+16`, then horizontal with *no* extra bias: the six `+16`s contribute
//!   `16 * (20+20-5-5+1+1) = 512`, reproducing the C `+512` exactly.  This
//!   port's fused [`hv_lowpass`] follows the C horizontal-first
//!   decomposition; the standalone [`hv_vertical_first`] +
//!   [`pixels_l2_shift5`] pair reproduces the asm's vertical-first
//!   decomposition.  Both yield the identical 36-tap sum; the differential
//!   tests verify this.
//! * **`pavgb` == `rnd_avg_pixel4`.**  `rnd_avg32(a,b) = (a|b) -
//!   (((a^b) & ~0x01010101) >> 1)` is the per-byte rounded average
//!   `(a+b+1)>>1`, i.e. `pavgb`.  `op_avg` is therefore a `pavgb`.
//! * **`packuswb` == `av_clip_uint8`.**  After the shift the values lie in
//!   `[-80, 335]` (first pass) or `[-208, 465]` (2-D); signed-saturating
//!   pack to `u8` equals `av_clip_uint8` over that whole range.
//! * **`int16` temp truncation.**  For 8-bit input the `pixeltmp` (`int16_t`)
//!   temp never overflows (see above), so no wrapping subtleties arise
//!   (unlike CAVS).  The `pad` term in the C `hv_lowpass` is 0 for
//!   `BIT_DEPTH == 8`.
//! * **Alignment.**  All loads/stores are unaligned (`movu`/`loadu`); the
//!   asm's `mova` (`movdqa`) paths are replaced by unaligned accesses with
//!   identical results.
//!
//! # Buffer contract
//!
//! All safe entry points take `(dst, dst_off, src, src_off, stride)` where
//! `dst[dst_off]` / `src[src_off]` is the **block top-left** pixel and
//! `stride` is the row stride in bytes (`>= 1`, may be negative only for
//! the `pub unsafe` raw-pointer kernels).  The source region must cover the
//! C reference's read rectangle relative to the block origin:
//!
//! * horizontal filters (`mc10/20/30`, `h_lowpass*`): rows `0..h-1`,
//!   cols `-2..=w+2`;
//! * vertical filters (`mc01/02/03`, `v_lowpass*`): rows `-2..=h+2`,
//!   cols `0..=w-1`;
//! * 2-D filters (all other modes, `hv_lowpass*`): rows `-2..=h+2`,
//!   cols `-2..=w+2`.
//!
//! The destination must cover rows `0..h-1`, cols `0..=w-1` (for `avg`
//! those bytes are also read).  Violations panic (never over-read/write).
//! The `pub unsafe` SIMD kernels take raw pointers + `isize` strides; their
//! `// SAFETY:` notes state the same contract.
//!
//! # Dispatch
//!
//! Every public entry point is runtime-dispatched: AVX2 (16-wide) ->
//! SSSE3/SSE2 (4/8-wide, 16-wide via two 8-wide calls) -> scalar C
//! reference.  Dispatch honours the `rustmpeg_util::cpu` force/mask
//! overrides (`av_force_cpu_flags` / `av_set_cpu_flags_mask`), mirroring
//! `av_get_cpu_flags`; tests force the scalar path by masking the flags.
//!
//! # Upstream correspondence
//!
//! | Rust | FFmpeg x86 asm | C reference |
//! |------|----------------|-------------|
//! | `put/avg_pixels{4,8,16}` | `ff_{put,avg}_pixels{4,8,16}_*` (`fpel.asm`) | `put/avg_pixels{4,8,16}_c` |
//! | `put/avg_pixels{4,8,16}_l2` | `ff_{put,avg}_pixels{4,8,16}_l2_*` (`qpel.asm`) | `put/avg_pixels{4,8,16}_l2` (`hpel_template.c`) |
//! | `put/avg_pixels4` | `ff_avg_pixels4_mmxext` | `avg_pixels4_c` |
//! | `put/avg_pixels4x4_l2` | `ff_{put,avg}_pixels4x4_l2_mmxext` | `put/avg_pixels4_l2` |
//! | `h264_qpel{4,8,16}_h_lowpass` | `ff_*_h264_qpel{4,8,16}_h_lowpass_*` | `*_h_lowpass` |
//! | `h264_qpel{4,8,16}_v_lowpass` | `ff_*_h264_qpel{4,8,16}_v_lowpass_*` | `*_v_lowpass` |
//! | `h264_qpel{4,8,16}_hv_lowpass` | `ff_*_h264_qpel{4,8,16}_hv_lowpass_*` | `*_hv_lowpass` |
//! | `h264_qpel{4,8,16}_h_lowpass_l2` | `ff_*_h264_qpel{4,8,16}_h_lowpass_l2_*` | (fused) |
//! | `pixels{4,8,16}_l2_shift5` | `ff_{put,avg}_pixels{4,8,16}_l2_shift5_*` | (fused) |
//! | `h264_qpel{4,8,16}_hv_lowpass_first/second` | `ff_*_hv_lowpass_v/h` (4) / `hv1/hv2` (8,16) | `*_hv_lowpass` (split) |
//! | `h264qpel` / `put/avg_h264_qpel*_mc*` | `ff_h264qpel_init_x86` table | `H264_MC` macros |
//!
//! The asm's internal `hv` temp uses a fixed 24-`int16` row stride and a
//! 2-column pre-offset; this port uses the C-compatible layout (row stride
//! = block width, no pre-offset).  The two are bit-identical (both equal
//! the C reference); the layout is an internal detail.

// The kernels are a 1:1 translation of the x86 asm / C reference: the
// identifiers mirror the asm registers, the unsigned/sign casts are the C
// semantics, and the raw-pointer casts are the unaligned `movu` loads.
// The pedantic lints below are inherent to that translation.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_ptr_alignment,
    clippy::ptr_as_ptr,
    clippy::wildcard_imports,
    clippy::must_use_candidate,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::doc_markdown,
    clippy::semicolon_if_nothing_returned,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]

#[cfg(target_arch = "x86_64")]
use crate::dispatch::{has_avx2, has_sse2, has_ssse3};

// ---------------------------------------------------------------- constants

/// `pw_5` / the 6-tap filter's outer coefficient.
const C5: i32 = 5;
/// `pw_16` / the first-pass rounding bias.
const C16: i32 = 16;
/// The 6-tap filter's centre coefficient.
const C20: i32 = 20;
/// `op2` rounding bias (`512 = 16 << 5`).
const C512: i32 = 512;

// ---------------------------------------------------------------- helpers

/// `av_clip_uint8` (`ff_crop_tab + MAX_NEG_CROP`).
#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `pavgb` / `rnd_avg_pixel4`: rounded average `(a + b + 1) >> 1` on `u8`.
#[inline]
fn pavgb(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

/// C `op_put` / `op_avg` (first pass): `a = CLIP((b + 16) >> 5)`, optionally
/// rounded-averaged into the destination.
#[inline]
fn op_put(cur: u8, b: i32, avg: bool) -> u8 {
    let n = clip_u8((b + C16) >> 5);
    if avg {
        pavgb(n, cur)
    } else {
        n
    }
}

/// Assert that the source rectangle `[row_lo..=row_hi] x [col_lo..=col_hi]`
/// (relative to the block origin at `src[src_off]`) is inside `src`.
#[inline]
fn validate_range(
    src: &[u8],
    src_off: usize,
    stride: usize,
    row_lo: isize,
    row_hi: isize,
    col_lo: isize,
    col_hi: isize,
) {
    assert!(stride >= 1, "h264qpel: stride must be >= 1");
    let st = stride as isize;
    let base = src_off as isize;
    let lo = base + row_lo * st + col_lo;
    let hi = base + row_hi * st + col_hi;
    assert!(lo >= 0, "h264qpel: src read before buffer (offset {lo})");
    assert!(
        hi < src.len() as isize,
        "h264qpel: src read past buffer (offset {hi}, len {})",
        src.len()
    );
}

/// Assert that an `h x w` destination block at `dst[dst_off]` is inside
/// `dst` (rows `0..h-1`, cols `0..w-1`).
#[inline]
fn validate_dst(dst: &[u8], dst_off: usize, stride: usize, h: usize, w: usize) {
    assert!(stride >= 1, "h264qpel: stride must be >= 1");
    if h > 0 && w > 0 {
        let hi = dst_off as isize + (h - 1) as isize * stride as isize + (w - 1) as isize;
        assert!(
            hi < dst.len() as isize,
            "h264qpel: dst write past buffer (offset {hi}, len {})",
            dst.len()
        );
    }
}

/// Validate the C read/write rectangle for a `size x size` block in `mode`.
#[inline]
fn validate_mode(
    dst: &[u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    mode: usize,
) {
    let h = size as isize;
    let w = size as isize;
    let (row_lo, row_hi, col_lo, col_hi) = match mode {
        0 => (0, h - 1, 0, w - 1),
        1..=3 => (0, h - 1, -2, w + 2),
        4 | 8 | 12 => (-2, h + 2, 0, w - 1),
        _ => (-2, h + 2, -2, w + 2),
    };
    validate_range(src, src_off, stride, row_lo, row_hi, col_lo, col_hi);
    validate_dst(dst, dst_off, stride, size, size);
}

// ================================================================ scalar C
//
// Literal transcriptions of libavcodec/h264qpel_template.c (+ hpel_template.c
// + pel_template.c).  These are the differential oracle and the dispatch
// fallback.  `avg` selects the C `op_avg`/`op2_avg` variants.

/// `copy_block_scalar{2,4,8,16}`: copy `w` bytes per row, `h` rows.
#[inline]
pub fn copy_block_scalar(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    ds: usize,
    ss: usize,
    h: usize,
    w: usize,
) {
    for y in 0..h {
        let d = doff + y * ds;
        let s = soff + y * ss;
        dst[d..d + w].copy_from_slice(&src[s..s + w]);
    }
}

/// `put/avg_pixels{2,4,8,16}` (`pel_template.c`): full-pel copy / rounded
/// average, `h` rows of `w` pixels_scalar, shared stride.
#[inline]
pub fn pixels_scalar(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    stride: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    for y in 0..h {
        for x in 0..w {
            let d = doff + y * stride + x;
            let s = src[soff + y * stride + x];
            dst[d] = if avg { pavgb(s, dst[d]) } else { s };
        }
    }
}

/// `put/avg_pixels{4,8,16}_l2` (`hpel_template.c`): `dst = op(rnd_avg(a,b))`.
#[inline]
pub fn pixels_l2_scalar(
    dst: &mut [u8],
    doff: usize,
    src1: &[u8],
    s1off: usize,
    src2: &[u8],
    s2off: usize,
    ds: usize,
    s1s: usize,
    s2s: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    for y in 0..h {
        for x in 0..w {
            let d = doff + y * ds + x;
            let a = src1[s1off + y * s1s + x];
            let b = src2[s2off + y * s2s + x];
            let v = pavgb(a, b);
            dst[d] = if avg { pavgb(v, dst[d]) } else { v };
        }
    }
}

/// `put/avg_h264_qpel{4,8,16}_h_lowpass` (`H264_LOWPASS`): horizontal 6-tap.
#[inline]
pub fn h_lowpass_scalar(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    ds: usize,
    ss: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    for y in 0..h {
        for x in 0..w {
            let base = soff + y * ss;
            let s = |i: isize| src[(base as isize + x as isize + i) as usize] as i32;
            let v = (s(0) + s(1)) * C20 - (s(-1) + s(2)) * C5 + (s(-2) + s(3));
            let d = doff + y * ds + x;
            dst[d] = op_put(dst[d], v, avg);
        }
    }
}

/// `put/avg_h264_qpel{4,8,16}_v_lowpass` (`H264_LOWPASS`): vertical 6-tap.
#[inline]
pub fn v_lowpass_scalar(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    ds: usize,
    ss: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    for x in 0..w {
        for y in 0..h {
            let s = |i: isize| {
                src[(soff as isize + (y as isize + i) * ss as isize + x as isize) as usize]
                    as i32
            };
            let v = (s(0) + s(1)) * C20 - (s(-1) + s(2)) * C5 + (s(-2) + s(3));
            let d = doff + y * ds + x;
            dst[d] = op_put(dst[d], v, avg);
        }
    }
}

/// First pass of `*_hv_lowpass` (C `H264_LOWPASS`): horizontal 6-tap into
/// an `int16` temp, no bias (`pad == 0` for 8-bit).  The temp has `h+5`
/// rows: `tmp[toff + r*ts + x] = H_raw(S[r-2])[x]` for `r` in `0..h+5`,
/// `ts == w`.  Reads source rows `-2..=h+2`, cols `-2..=w+2`.
#[inline]
pub fn hv_lowpass_first_scalar(
    src: &[u8],
    soff: usize,
    ss: usize,
    tmp: &mut [i16],
    toff: usize,
    ts: usize,
    h: usize,
    w: usize,
) {
    for r in 0..h + 5 {
        let base = soff as isize + (r as isize - 2) * ss as isize;
        for x in 0..w {
            let s = |i: isize| src[(base + x as isize + i) as usize] as i32;
            let v = (s(0) + s(1)) * C20 - (s(-1) + s(2)) * C5 + (s(-2) + s(3));
            tmp[toff + r * ts + x] = v as i16;
        }
    }
}

/// Second pass of `*_hv_lowpass` (C `H264_LOWPASS`): vertical 6-tap over
/// the `int16` temp with the C `+512 >> 10` rounding (`op2`).  Output
/// row `y` reads temp rows `y..=y+5`:
/// `20*(t[y+2]+t[y+3]) - 5*(t[y+1]+t[y+4]) + (t[y]+t[y+5])`.
#[inline]
pub fn hv_lowpass_second_scalar(
    tmp: &[i16],
    toff: usize,
    ts: usize,
    dst: &mut [u8],
    doff: usize,
    ds: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    for y in 0..h {
        for x in 0..w {
            let base = toff as isize + y as isize * ts as isize + x as isize;
            let t = |i: isize| tmp[(base + i * ts as isize) as usize] as i32;
            let v = (t(2) + t(3)) * C20 - (t(1) + t(4)) * C5 + (t(0) + t(5));
            let n = clip_u8((v + C512) >> 10);
            let d = doff + y * ds + x;
            dst[d] = if avg { pavgb(n, dst[d]) } else { n };
        }
    }
}

/// Fused `put/avg_h264_qpel{4,8,16}_hv_lowpass` (`H264_LOWPASS`): horizontal
/// first pass into a stack temp, then the vertical second pass.
#[inline]
pub fn hv_lowpass_scalar(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    ds: usize,
    ss: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    let mut tmp = [0i16; 16 * 21];
    hv_lowpass_first_scalar(src, soff, ss, &mut tmp, 0, w, h, w);
    hv_lowpass_second_scalar(&tmp, 0, w, dst, doff, ds, h, w, avg);
}

/// The asm's transposed vertical first pass (`hv1` / `FILT_HV`): writes
/// `tmp[toff + r*ts + c] = V_raw(S)[r][c-2] + 16` for `c` in `0..w+5`
/// (a 2-column left margin).  This is the temp consumed by
/// [`pixels_l2_shift5`] (the asm's `mc12`/`mc32` path); the dispatch itself
/// uses the C-layout [`hv_lowpass`] above, which is bit-identical.
#[inline]
pub fn hv_vertical_first_scalar(
    src: &[u8],
    soff: usize,
    ss: usize,
    tmp: &mut [i16],
    toff: usize,
    ts: usize,
    h: usize,
    w: usize,
) {
    for y in 0..h {
        for c in 0..w + 5 {
            let x = c as isize - 2;
            let s = |i: isize| {
                src[(soff as isize + (y as isize + i) * ss as isize + x) as usize] as i32
            };
            let v = (s(0) + s(1)) * C20 - (s(-1) + s(2)) * C5 + (s(-2) + s(3));
            tmp[toff + y * ts + c] = (v + C16) as i16;
        }
    }
}

/// `put/avg_h264_qpel{4,8,16}_h_lowpass_l2`: horizontal 6-tap of `src`
/// (put variant) rounded-averaged with `src2`.  The asm's fused kernel.
#[inline]
pub fn h_lowpass_l2_scalar(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    src2: &[u8],
    s2off: usize,
    ds: usize,
    s2s: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    for y in 0..h {
        for x in 0..w {
            let base = soff + y * ds;
            let s = |i: isize| src[(base as isize + x as isize + i) as usize] as i32;
            let v = (s(0) + s(1)) * C20 - (s(-1) + s(2)) * C5 + (s(-2) + s(3));
            let hl = clip_u8((v + C16) >> 5);
            let b = src2[s2off + y * s2s + x];
            let v = pavgb(hl, b);
            let d = doff + y * ds + x;
            dst[d] = if avg { pavgb(v, dst[d]) } else { v };
        }
    }
}

/// `put/avg_pixels{4,8,16}_l2_shift5`: `(src16 >> 5)` packed to `u8`
/// (saturating) rounded-averaged with `src8`.  The asm's fused kernel used
/// by `mc12`/`mc32`; `src16` is the vertical first-pass temp
/// (`hv_lowpass_first_scalar`, row stride `ts`) and `o16` is the column base
/// (2 for `mc12`, 3 for `mc32`, matching the asm's `halfV+2` / `halfV+3`).
/// `s8s` is the `src8` row stride (the block width, as in the asm) and `ds`
/// the destination stride.
#[inline]
pub fn pixels_l2_shift5_scalar(
    dst: &mut [u8],
    doff: usize,
    src16: &[i16],
    o16: usize,
    src8: &[u8],
    o8: usize,
    s8s: usize,
    ds: usize,
    ts: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    for y in 0..h {
        for x in 0..w {
            let v = clip_u8((src16[o16 + y * ts + x] as i32) >> 5);
            let b = src8[o8 + y * s8s + x];
            let v = pavgb(v, b);
            let d = doff + y * ds + x;
            dst[d] = if avg { pavgb(v, dst[d]) } else { v };
        }
    }
}

/// `put/avg_pixels4x4_l2_mmxext`: 4x4 `pixels4_l2` (shared stride).
#[inline]
pub fn pixels4x4_l2_scalar(
    dst: &mut [u8],
    doff: usize,
    src1: &[u8],
    s1off: usize,
    src2: &[u8],
    s2off: usize,
    stride: usize,
    avg: bool,
) {
    pixels_l2_scalar(dst, doff, src1, s1off, src2, s2off, stride, stride, stride, 4, 4, avg);
}

// ---------------------------------------------------------------- oracle

/// The full C reference (`libavcodec/h264qpel_template.c`, `H264_MC`
/// macros): every one of the 16 qpel modes for `size` 4/8/16, put or avg.
///
/// `mode = (mx & 3) + 4 * (my & 3)`.  This is the differential oracle and
/// the scalar fallback for every dispatch path.
///
/// # Panics
///
/// Panics if `size` is not 4/8/16, `mode >= 16`, or the source/destination
/// rectangles (see the module docs) are out of bounds.
pub fn h264qpel_c(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    avg: bool,
    mode: usize,
) {
    assert!(matches!(size, 4 | 8 | 16), "h264qpel_c: size must be 4/8/16");
    assert!(mode < 16, "h264qpel_c: mode must be < 16");
    validate_mode(dst, dst_off, src, src_off, stride, size, mode);
    let s = size;
    let mut half = [0u8; 16 * 16];
    let mut full = [0u8; 16 * 21];
    let half = &mut half[..s * s];
    let full = &mut full[..s * (s + 5)];
    let fm = 2 * s; // full_mid offset (rows of s)
    match mode {
        0 => pixels_scalar(dst, dst_off, src, src_off, stride, s, s, avg),
        1 => {
            // mc10: h_lowpass_scalar(half, src); l2(dst, src, half)
            h_lowpass_scalar(half, 0, src, src_off, s, stride, s, s, false);
            pixels_l2_scalar(dst, dst_off, src, src_off, half, 0, stride, stride, s, s, s, avg);
        }
        2 => h_lowpass_scalar(dst, dst_off, src, src_off, stride, stride, s, s, avg),
        3 => {
            // mc30: h_lowpass_scalar(half, src); l2(dst, src+1, half)
            h_lowpass_scalar(half, 0, src, src_off, s, stride, s, s, false);
            pixels_l2_scalar(dst, dst_off, src, src_off + 1, half, 0, stride, stride, s, s, s, avg);
        }
        4 => {
            // mc01: copy_block_scalar(full, src-2s); v_lowpass_scalar(half, full_mid); l2(dst, full_mid, half)
            copy_block_scalar(full, 0, src, src_off - 2 * stride, s, stride, s + 5, s);
            v_lowpass_scalar(half, 0, full, fm, s, s, s, s, false);
            pixels_l2_scalar(dst, dst_off, full, fm, half, 0, stride, s, s, s, s, avg);
        }
        8 => {
            // mc02: copy_block_scalar(full, src-2s); v_lowpass_scalar(dst, full_mid)
            copy_block_scalar(full, 0, src, src_off - 2 * stride, s, stride, s + 5, s);
            v_lowpass_scalar(dst, dst_off, full, fm, stride, s, s, s, avg);
        }
        12 => {
            // mc03: copy_block_scalar(full, src-2s); v_lowpass_scalar(half, full_mid); l2(dst, full_mid+s, half)
            copy_block_scalar(full, 0, src, src_off - 2 * stride, s, stride, s + 5, s);
            v_lowpass_scalar(half, 0, full, fm, s, s, s, s, false);
            pixels_l2_scalar(dst, dst_off, full, fm + s, half, 0, stride, s, s, s, s, avg);
        }
        5 => {
            // mc11: h_lowpass_scalar(halfH, src); copy_block_scalar(full, src-2s); v_lowpass_scalar(halfV, full_mid); l2(dst, halfH, halfV)
            h_lowpass_scalar(half, 0, src, src_off, s, stride, s, s, false);
            copy_block_scalar(full, 0, src, src_off - 2 * stride, s, stride, s + 5, s);
            let mut halfv = [0u8; 16 * 16];
            v_lowpass_scalar(&mut halfv, 0, full, fm, s, s, s, s, false);
            pixels_l2_scalar(dst, dst_off, half, 0, &halfv, 0, stride, s, s, s, s, avg);
        }
        7 => {
            // mc31: h_lowpass_scalar(halfH, src); copy_block_scalar(full, src-2s+1); v_lowpass_scalar(halfV, full_mid); l2
            h_lowpass_scalar(half, 0, src, src_off, s, stride, s, s, false);
            copy_block_scalar(full, 0, src, src_off - 2 * stride + 1, s, stride, s + 5, s);
            let mut halfv = [0u8; 16 * 16];
            v_lowpass_scalar(&mut halfv, 0, full, fm, s, s, s, s, false);
            pixels_l2_scalar(dst, dst_off, half, 0, &halfv, 0, stride, s, s, s, s, avg);
        }
        13 => {
            // mc13: h_lowpass_scalar(halfH, src+s); copy_block_scalar(full, src-2s); v_lowpass_scalar(halfV, full_mid); l2
            h_lowpass_scalar(half, 0, src, src_off + stride, s, stride, s, s, false);
            copy_block_scalar(full, 0, src, src_off - 2 * stride, s, stride, s + 5, s);
            let mut halfv = [0u8; 16 * 16];
            v_lowpass_scalar(&mut halfv, 0, full, fm, s, s, s, s, false);
            pixels_l2_scalar(dst, dst_off, half, 0, &halfv, 0, stride, s, s, s, s, avg);
        }
        15 => {
            // mc33: h_lowpass_scalar(halfH, src+s); copy_block_scalar(full, src-2s+1); v_lowpass_scalar(halfV, full_mid); l2
            h_lowpass_scalar(half, 0, src, src_off + stride, s, stride, s, s, false);
            copy_block_scalar(full, 0, src, src_off - 2 * stride + 1, s, stride, s + 5, s);
            let mut halfv = [0u8; 16 * 16];
            v_lowpass_scalar(&mut halfv, 0, full, fm, s, s, s, s, false);
            pixels_l2_scalar(dst, dst_off, half, 0, &halfv, 0, stride, s, s, s, s, avg);
        }
        10 => {
            // mc22: hv_lowpass_scalar(dst, tmp, src)
            hv_lowpass_scalar(dst, dst_off, src, src_off, stride, stride, s, s, avg);
        }
        6 => {
            // mc21: h_lowpass_scalar(halfH, src); hv_lowpass_scalar(halfHV, tmp, src); l2(dst, halfH, halfHV)
            h_lowpass_scalar(half, 0, src, src_off, s, stride, s, s, false);
            let mut halfhv = [0u8; 16 * 16];
            hv_lowpass_scalar(&mut halfhv, 0, src, src_off, s, stride, s, s, false);
            pixels_l2_scalar(dst, dst_off, half, 0, &halfhv, 0, stride, s, s, s, s, avg);
        }
        14 => {
            // mc23: h_lowpass_scalar(halfH, src+s); hv_lowpass_scalar(halfHV, tmp, src); l2(dst, halfH, halfHV)
            h_lowpass_scalar(half, 0, src, src_off + stride, s, stride, s, s, false);
            let mut halfhv = [0u8; 16 * 16];
            hv_lowpass_scalar(&mut halfhv, 0, src, src_off, s, stride, s, s, false);
            pixels_l2_scalar(dst, dst_off, half, 0, &halfhv, 0, stride, s, s, s, s, avg);
        }
        9 => {
            // mc12: copy_block_scalar(full, src-2s); v_lowpass_scalar(halfV, full_mid); hv_lowpass_scalar(halfHV, tmp, src); l2(dst, halfV, halfHV)
            copy_block_scalar(full, 0, src, src_off - 2 * stride, s, stride, s + 5, s);
            let mut halfv = [0u8; 16 * 16];
            v_lowpass_scalar(&mut halfv, 0, full, fm, s, s, s, s, false);
            let mut halfhv = [0u8; 16 * 16];
            hv_lowpass_scalar(&mut halfhv, 0, src, src_off, s, stride, s, s, false);
            pixels_l2_scalar(dst, dst_off, &halfv, 0, &halfhv, 0, stride, s, s, s, s, avg);
        }
        11 => {
            // mc32: copy_block_scalar(full, src-2s+1); v_lowpass_scalar(halfV, full_mid); hv_lowpass_scalar(halfHV, tmp, src); l2(dst, halfV, halfHV)
            copy_block_scalar(full, 0, src, src_off - 2 * stride + 1, s, stride, s + 5, s);
            let mut halfv = [0u8; 16 * 16];
            v_lowpass_scalar(&mut halfv, 0, full, fm, s, s, s, s, false);
            let mut halfhv = [0u8; 16 * 16];
            hv_lowpass_scalar(&mut halfhv, 0, src, src_off, s, stride, s, s, false);
            pixels_l2_scalar(dst, dst_off, &halfv, 0, &halfhv, 0, stride, s, s, s, s, avg);
        }
        _ => unreachable!(),
    }
}

// ================================================================ dispatch
//
// The public entry points mirror `ff_h264qpel_init_x86`'s table: the
// compositions below use the fused `h_lowpass_l2` / `hv_lowpass` primitives
// (and the C `v_lowpass` + `hv_lowpass` + `pixels_l2` composition for
// `mc12`/`mc32`), all bit-exact with the C `H264_MC` macros used by
// [`h264qpel_c`].  Every path is runtime-dispatched AVX2 -> SSSE3/SSE2 ->
// scalar; the scalar path is the same composition over the scalar kernels.

/// Fused (x86-init) composition of all 16 qpel modes, calling the
/// SIMD-aware primitive wrappers (which fall back to the scalar C
/// reference).  Bit-exact with the C `H264_MC` macros used by
/// [`h264qpel_c`].
fn h264qpel_fused(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    avg: bool,
    mode: usize,
) {
    let s = size;
    let mut temp = [0u8; 16 * 16];
    match mode {
        0 => pixels(dst, dst_off, src, src_off, stride, s, s, avg),
        1 => h_lowpass_l2(dst, dst_off, src, src_off, src, src_off, stride, stride, s, s, avg),
        2 => h_lowpass(dst, dst_off, src, src_off, stride, stride, s, s, avg),
        3 => h_lowpass_l2(dst, dst_off, src, src_off, src, src_off + 1, stride, stride, s, s, avg),
        4 => {
            v_lowpass(&mut temp, 0, src, src_off, s, stride, s, s, false);
            pixels_l2(dst, dst_off, src, src_off, &temp, 0, stride, stride, s, s, s, avg);
        }
        8 => v_lowpass(dst, dst_off, src, src_off, stride, stride, s, s, avg),
        12 => {
            v_lowpass(&mut temp, 0, src, src_off, s, stride, s, s, false);
            pixels_l2(dst, dst_off, src, src_off + stride, &temp, 0, stride, stride, s, s, s, avg);
        }
        5 => {
            v_lowpass(&mut temp, 0, src, src_off, s, stride, s, s, false);
            h_lowpass_l2(dst, dst_off, src, src_off, &temp, 0, stride, s, s, s, avg);
        }
        7 => {
            v_lowpass(&mut temp, 0, src, src_off + 1, s, stride, s, s, false);
            h_lowpass_l2(dst, dst_off, src, src_off, &temp, 0, stride, s, s, s, avg);
        }
        13 => {
            v_lowpass(&mut temp, 0, src, src_off, s, stride, s, s, false);
            h_lowpass_l2(dst, dst_off, src, src_off + stride, &temp, 0, stride, s, s, s, avg);
        }
        15 => {
            v_lowpass(&mut temp, 0, src, src_off + 1, s, stride, s, s, false);
            h_lowpass_l2(dst, dst_off, src, src_off + stride, &temp, 0, stride, s, s, s, avg);
        }
        10 => hv_lowpass(dst, dst_off, src, src_off, stride, stride, s, s, avg),
        6 => {
            hv_lowpass(&mut temp, 0, src, src_off, s, stride, s, s, false);
            h_lowpass_l2(dst, dst_off, src, src_off, &temp, 0, stride, s, s, s, avg);
        }
        14 => {
            hv_lowpass(&mut temp, 0, src, src_off, s, stride, s, s, false);
            h_lowpass_l2(dst, dst_off, src, src_off + stride, &temp, 0, stride, s, s, s, avg);
        }
        9 => {
            // mc12: v_lowpass(halfV, src); hv_lowpass(halfHV, src); l2(dst, halfV, halfHV)
            v_lowpass(&mut temp, 0, src, src_off, s, stride, s, s, false);
            let mut temp2 = [0u8; 16 * 16];
            hv_lowpass(&mut temp2, 0, src, src_off, s, stride, s, s, false);
            pixels_l2(dst, dst_off, &temp, 0, &temp2, 0, stride, s, s, s, s, avg);
        }
        11 => {
            // mc32: v_lowpass(halfV, src+1); hv_lowpass(halfHV, src); l2(dst, halfV, halfHV)
            v_lowpass(&mut temp, 0, src, src_off + 1, s, stride, s, s, false);
            let mut temp2 = [0u8; 16 * 16];
            hv_lowpass(&mut temp2, 0, src, src_off, s, stride, s, s, false);
            pixels_l2(dst, dst_off, &temp, 0, &temp2, 0, stride, s, s, s, s, avg);
        }
        _ => unreachable!(),
    }
}

/// Runtime-dispatched H.264 qpel motion compensation, mirroring
/// `put/avg_h264_qpel_pixels_tab[size][mode]` (`ff_h264qpel_init_x86`).
///
/// AVX2 (16-wide) -> SSSE3/SSE2 (4/8-wide) -> scalar C reference.  Honours
/// the `rustmpeg_util::cpu` force/mask overrides.
///
/// # Panics
///
/// Panics if `size` is not 4/8/16, `mode >= 16`, or the source/destination
/// rectangles (see the module docs) are out of bounds.
pub fn h264qpel(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    avg: bool,
    mode: usize,
) {
    assert!(matches!(size, 4 | 8 | 16), "h264qpel: size must be 4/8/16");
    assert!(mode < 16, "h264qpel: mode must be < 16");
    validate_mode(dst, dst_off, src, src_off, stride, size, mode);
    h264qpel_fused(dst, dst_off, src, src_off, stride, size, avg, mode);
}

/// Generate the FFmpeg-named fixed-size dispatch wrappers.
macro_rules! mc_fns {
    ($put:ident, $avg:ident, $size:expr, $mode:expr) => {
        /// `put_h264_qpel{size}_mc{mode}` (full-pel table entry).
        pub fn $put(dst: &mut [u8], dst_off: usize, src: &[u8], src_off: usize, stride: usize) {
            h264qpel(dst, dst_off, src, src_off, stride, $size, false, $mode);
        }
        /// `avg_h264_qpel{size}_mc{mode}` (full-pel table entry).
        pub fn $avg(dst: &mut [u8], dst_off: usize, src: &[u8], src_off: usize, stride: usize) {
            h264qpel(dst, dst_off, src, src_off, stride, $size, true, $mode);
        }
    };
}

mc_fns!(put_h264_qpel4_mc00, avg_h264_qpel4_mc00, 4, 0);
mc_fns!(put_h264_qpel4_mc10, avg_h264_qpel4_mc10, 4, 1);
mc_fns!(put_h264_qpel4_mc20, avg_h264_qpel4_mc20, 4, 2);
mc_fns!(put_h264_qpel4_mc30, avg_h264_qpel4_mc30, 4, 3);
mc_fns!(put_h264_qpel4_mc01, avg_h264_qpel4_mc01, 4, 4);
mc_fns!(put_h264_qpel4_mc11, avg_h264_qpel4_mc11, 4, 5);
mc_fns!(put_h264_qpel4_mc21, avg_h264_qpel4_mc21, 4, 6);
mc_fns!(put_h264_qpel4_mc31, avg_h264_qpel4_mc31, 4, 7);
mc_fns!(put_h264_qpel4_mc02, avg_h264_qpel4_mc02, 4, 8);
mc_fns!(put_h264_qpel4_mc12, avg_h264_qpel4_mc12, 4, 9);
mc_fns!(put_h264_qpel4_mc22, avg_h264_qpel4_mc22, 4, 10);
mc_fns!(put_h264_qpel4_mc32, avg_h264_qpel4_mc32, 4, 11);
mc_fns!(put_h264_qpel4_mc03, avg_h264_qpel4_mc03, 4, 12);
mc_fns!(put_h264_qpel4_mc13, avg_h264_qpel4_mc13, 4, 13);
mc_fns!(put_h264_qpel4_mc23, avg_h264_qpel4_mc23, 4, 14);
mc_fns!(put_h264_qpel4_mc33, avg_h264_qpel4_mc33, 4, 15);
mc_fns!(put_h264_qpel8_mc00, avg_h264_qpel8_mc00, 8, 0);
mc_fns!(put_h264_qpel8_mc10, avg_h264_qpel8_mc10, 8, 1);
mc_fns!(put_h264_qpel8_mc20, avg_h264_qpel8_mc20, 8, 2);
mc_fns!(put_h264_qpel8_mc30, avg_h264_qpel8_mc30, 8, 3);
mc_fns!(put_h264_qpel8_mc01, avg_h264_qpel8_mc01, 8, 4);
mc_fns!(put_h264_qpel8_mc11, avg_h264_qpel8_mc11, 8, 5);
mc_fns!(put_h264_qpel8_mc21, avg_h264_qpel8_mc21, 8, 6);
mc_fns!(put_h264_qpel8_mc31, avg_h264_qpel8_mc31, 8, 7);
mc_fns!(put_h264_qpel8_mc02, avg_h264_qpel8_mc02, 8, 8);
mc_fns!(put_h264_qpel8_mc12, avg_h264_qpel8_mc12, 8, 9);
mc_fns!(put_h264_qpel8_mc22, avg_h264_qpel8_mc22, 8, 10);
mc_fns!(put_h264_qpel8_mc32, avg_h264_qpel8_mc32, 8, 11);
mc_fns!(put_h264_qpel8_mc03, avg_h264_qpel8_mc03, 8, 12);
mc_fns!(put_h264_qpel8_mc13, avg_h264_qpel8_mc13, 8, 13);
mc_fns!(put_h264_qpel8_mc23, avg_h264_qpel8_mc23, 8, 14);
mc_fns!(put_h264_qpel8_mc33, avg_h264_qpel8_mc33, 8, 15);
mc_fns!(put_h264_qpel16_mc00, avg_h264_qpel16_mc00, 16, 0);
mc_fns!(put_h264_qpel16_mc10, avg_h264_qpel16_mc10, 16, 1);
mc_fns!(put_h264_qpel16_mc20, avg_h264_qpel16_mc20, 16, 2);
mc_fns!(put_h264_qpel16_mc30, avg_h264_qpel16_mc30, 16, 3);
mc_fns!(put_h264_qpel16_mc01, avg_h264_qpel16_mc01, 16, 4);
mc_fns!(put_h264_qpel16_mc11, avg_h264_qpel16_mc11, 16, 5);
mc_fns!(put_h264_qpel16_mc21, avg_h264_qpel16_mc21, 16, 6);
mc_fns!(put_h264_qpel16_mc31, avg_h264_qpel16_mc31, 16, 7);
mc_fns!(put_h264_qpel16_mc02, avg_h264_qpel16_mc02, 16, 8);
mc_fns!(put_h264_qpel16_mc12, avg_h264_qpel16_mc12, 16, 9);
mc_fns!(put_h264_qpel16_mc22, avg_h264_qpel16_mc22, 16, 10);
mc_fns!(put_h264_qpel16_mc32, avg_h264_qpel16_mc32, 16, 11);
mc_fns!(put_h264_qpel16_mc03, avg_h264_qpel16_mc03, 16, 12);
mc_fns!(put_h264_qpel16_mc13, avg_h264_qpel16_mc13, 16, 13);
mc_fns!(put_h264_qpel16_mc23, avg_h264_qpel16_mc23, 16, 14);
mc_fns!(put_h264_qpel16_mc33, avg_h264_qpel16_mc33, 16, 15);

// ================================================================ SIMD x86
//
// `std::arch` translations of the x86 asm kernels.  Every kernel is a
// `pub unsafe fn` with `#[target_feature]`; the safe dispatch wrappers
// below validate the buffer contract and check the runtime features.  All
// loads/stores are unaligned.  The 16-wide paths use AVX2 when available
// and otherwise two 8-wide SSE2 calls (the asm's `QPEL_H264_H16` /
// `QPEL_H264_V_XMM` structure).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `op_puth` / `op_avgh` for 4 bytes (`movh` = `movd` in the MMX asm).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn op_store4<const AVG: bool>(d: *mut u8, v: __m128i) {
    // SAFETY: 4 writable bytes at `d`; `AVG` additionally reads them.
    unsafe {
        if AVG {
            let cur = _mm_loadu_si32(d);
            _mm_storeu_si32(d, _mm_avg_epu8(v, cur));
        } else {
            _mm_storeu_si32(d, v);
        }
    }
}

/// `op_puth` / `op_avgh` for 8 bytes (`movh` = `movq` in the XMM asm).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn op_store8<const AVG: bool>(d: *mut u8, v: __m128i) {
    // SAFETY: 8 writable bytes at `d`; `AVG` additionally reads them.
    unsafe {
        if AVG {
            let cur = _mm_loadl_epi64(d as *const __m128i);
            _mm_storel_epi64(d as *mut __m128i, _mm_avg_epu8(v, cur));
        } else {
            _mm_storel_epi64(d as *mut __m128i, v);
        }
    }
}

/// `op_put` / `op_avg` for 16 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn op_store16<const AVG: bool>(d: *mut u8, v: __m128i) {
    // SAFETY: 16 writable bytes at `d`; `AVG` additionally reads them.
    unsafe {
        if AVG {
            let cur = _mm_loadu_si128(d as *const __m128i);
            _mm_storeu_si128(d as *mut __m128i, _mm_avg_epu8(v, cur));
        } else {
            _mm_storeu_si128(d as *mut __m128i, v);
        }
    }
}

/// Zero-extend 8 `u8` to 8 `i16` (`punpcklbw` with zero).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn zx8(p: *const u8) -> __m128i {
    // SAFETY: 8 readable bytes at `p`.
    unsafe { _mm_unpacklo_epi8(_mm_loadl_epi64(p as *const __m128i), _mm_setzero_si128()) }
}

/// Zero-extend 4 `u8` to 4 `i16`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn zx4(p: *const u8) -> __m128i {
    // SAFETY: 4 readable bytes at `p`.
    unsafe { _mm_unpacklo_epi8(_mm_loadu_si32(p), _mm_setzero_si128()) }
}

/// The horizontal 6-tap core on 8 `i16` lanes: `20*(c+d) - 5*(b+e)
/// + (a+f) + 16`, then `>>5` (arithmetic) and `packuswb`.  `a..f` are the
/// zero-extended samples at offsets `-2..3`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn h6_sse2(a: __m128i, b: __m128i, c: __m128i, d: __m128i, e: __m128i, f: __m128i) -> __m128i {
    // SAFETY: SSE2 is available (caller checked); all inputs are `i16`
    // lanes whose sums stay within `i16` (see the module docs).  The body
    // is pure arithmetic (no memory ops), so no inner `unsafe` is needed.
    let c5 = _mm_set1_epi16(C5 as i16);
    let c16 = _mm_set1_epi16(C16 as i16);
    let c20 = _mm_set1_epi16(C20 as i16);
    let cd = _mm_add_epi16(c, d);
    let be = _mm_add_epi16(b, e);
    let af = _mm_add_epi16(a, f);
    let r = _mm_sub_epi16(_mm_mullo_epi16(cd, c20), _mm_mullo_epi16(be, c5));
    let r = _mm_add_epi16(_mm_add_epi16(r, af), c16);
    let r = _mm_srai_epi16(r, 5);
    _mm_packus_epi16(r, r)
}

/// The vertical 6-tap core on 8 `i16` lanes (rows `m0..m5` = output row
/// `-2..3`): `20*(m2+m3) - 5*(m1+m4) + (m0+m5) + 16`, `>>5`, `packuswb`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn v6_sse2(m0: __m128i, m1: __m128i, m2: __m128i, m3: __m128i, m4: __m128i, m5: __m128i) -> __m128i {
    // SAFETY: SSE2 is available; sums stay within `i16`.  Pure arithmetic,
    // no inner `unsafe` needed.
    let c5 = _mm_set1_epi16(C5 as i16);
    let c16 = _mm_set1_epi16(C16 as i16);
    let c20 = _mm_set1_epi16(C20 as i16);
    let cd = _mm_add_epi16(m2, m3);
    let be = _mm_add_epi16(m1, m4);
    let af = _mm_add_epi16(m0, m5);
    let r = _mm_sub_epi16(_mm_mullo_epi16(cd, c20), _mm_mullo_epi16(be, c5));
    let r = _mm_add_epi16(_mm_add_epi16(r, af), c16);
    let r = _mm_srai_epi16(r, 5);
    _mm_packus_epi16(r, r)
}

// ---------------------------------------------------------------- SSE2 4-wide

/// `ff_put/avg_h264_qpel4_h_lowpass_mmxext`: 4 rows of 4 pixels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel4_h_lowpass_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    ds: isize,
    ss: isize,
) {
    // SAFETY: caller guarantees SSE2 and the read/write rectangle (rows
    // `0..3`, cols `-2..=6` read, `0..=3` written).  4-byte loads stay in
    // bounds; the tail is nonexistent (fixed 4x4).
    unsafe {
        let mut d = dst;
        let mut s = src;
        for _ in 0..4 {
            let a = zx4(s.sub(2));
            let b = zx4(s.sub(1));
            let c = zx4(s);
            let dd = zx4(s.add(1));
            let e = zx4(s.add(2));
            let f = zx4(s.add(3));
            let r = h6_sse2(a, b, c, dd, e, f);
            op_store4::<AVG>(d, r);
            d = d.offset(ds);
            s = s.offset(ss);
        }
    }
}

/// `ff_put/avg_h264_qpel4_v_lowpass_mmxext`: 4 rows of 4 pixels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel4_v_lowpass_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    ds: isize,
    ss: isize,
) {
    // SAFETY: caller guarantees SSE2 and the read/write rectangle (rows
    // `-2..=6`, cols `0..=3` read; rows `0..=3` written).
    unsafe {
        let mut d = dst;
        for y in 0..4 {
            let m0 = zx4(src.offset((y as isize - 2) * ss));
            let m1 = zx4(src.offset((y as isize - 1) * ss));
            let m2 = zx4(src.offset(y as isize * ss));
            let m3 = zx4(src.offset((y as isize + 1) * ss));
            let m4 = zx4(src.offset((y as isize + 2) * ss));
            let m5 = zx4(src.offset((y as isize + 3) * ss));
            let r = v6_sse2(m0, m1, m2, m3, m4, m5);
            op_store4::<AVG>(d, r);
            d = d.offset(ds);
        }
    }
}

/// `ff_put/avg_h264_qpel4_h_lowpass_l2_mmxext`: horizontal 6-tap of `src`
/// rounded-averaged with `src2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel4_h_lowpass_l2_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    src2: *const u8,
    ds: isize,
    s2s: isize,
) {
    // SAFETY: caller guarantees SSE2 and the read/write rectangle.
    unsafe {
        let mut d = dst;
        let mut s = src;
        let mut s2 = src2;
        for _ in 0..4 {
            let a = zx4(s.sub(2));
            let b = zx4(s.sub(1));
            let c = zx4(s);
            let dd = zx4(s.add(1));
            let e = zx4(s.add(2));
            let f = zx4(s.add(3));
            let r = h6_sse2(a, b, c, dd, e, f);
            let b2 = _mm_loadu_si32(s2);
            let v = _mm_avg_epu8(r, b2);
            op_store4::<AVG>(d, v);
            d = d.offset(ds);
            s = s.offset(ds);
            s2 = s2.offset(s2s);
        }
    }
}

/// `ff_put_h264_qpel4_hv_lowpass_v_mmxext`: vertical first pass into the
/// C-layout `int16` temp (4 columns, `h+5` rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel4_hv_lowpass_first_sse2(
    src: *const u8,
    tmp: *mut i16,
    ss: isize,
    ts: isize,
) {
    // SAFETY: caller guarantees SSE2; `tmp` has `4*(h+5)` writable `i16`;
    // `src` reads rows `-2..=h+2`, cols `-2..=6`.
    unsafe {
        for r in 0..9 {
            let base = src.offset((r as isize - 2) * ss);
            let a = zx4(base.sub(2));
            let b = zx4(base.sub(1));
            let c = zx4(base);
            let dd = zx4(base.add(1));
            let e = zx4(base.add(2));
            let f = zx4(base.add(3));
            let c5 = _mm_set1_epi16(C5 as i16);
            let c20 = _mm_set1_epi16(C20 as i16);
            let cd = _mm_add_epi16(c, dd);
            let be = _mm_add_epi16(b, e);
            let af = _mm_add_epi16(a, f);
            let v = _mm_sub_epi16(_mm_mullo_epi16(cd, c20), _mm_mullo_epi16(be, c5));
            let v = _mm_add_epi16(v, af);
            // 4 `i16` = 8 bytes (the temp row is `w == 4` wide).
            _mm_storel_epi64(tmp.offset(r as isize * ts) as *mut __m128i, v);
        }
    }
}

/// `ff_put/avg_h264_qpel4_hv_lowpass_h_mmxext`: vertical second pass over
/// the C-layout temp (4 columns, 4 output rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel4_hv_lowpass_second_sse2<const AVG: bool>(
    tmp: *const i16,
    dst: *mut u8,
    ds: isize,
    ts: isize,
) {
    // SAFETY: caller guarantees SSE2; `tmp` has `4*(h+5)` readable `i16`.
    unsafe {
        let c5 = _mm_set1_epi16(C5 as i16);
        let c20 = _mm_set1_epi16(C20 as i16);
        let c1 = _mm_set1_epi16(1);
        let c512 = _mm_set1_epi32(C512);
        let mut d = dst;
        for y in 0..4 {
            let t0 = _mm_loadl_epi64(tmp.offset(y as isize * ts) as *const __m128i);
            let t1 = _mm_loadl_epi64(tmp.offset((y as isize + 1) * ts) as *const __m128i);
            let t2 = _mm_loadl_epi64(tmp.offset((y as isize + 2) * ts) as *const __m128i);
            let t3 = _mm_loadl_epi64(tmp.offset((y as isize + 3) * ts) as *const __m128i);
            let t4 = _mm_loadl_epi64(tmp.offset((y as isize + 4) * ts) as *const __m128i);
            let t5 = _mm_loadl_epi64(tmp.offset((y as isize + 5) * ts) as *const __m128i);
            let r = v6_i32_sse2(t0, t1, t2, t3, t4, t5, c5, c20, c1, c512);
            op_store4::<AVG>(d, r);
            d = d.offset(ds);
        }
    }
}

/// The vertical 6-tap core widened to `i32` (`pmaddwd`): the C `op2`
/// `+512 >> 10` rounding.  `t0..t5` are the temp rows `y..y+5`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn v6_i32_sse2(
    t0: __m128i,
    t1: __m128i,
    t2: __m128i,
    t3: __m128i,
    t4: __m128i,
    t5: __m128i,
    c5: __m128i,
    c20: __m128i,
    c1: __m128i,
    c512: __m128i,
) -> __m128i {
    // SAFETY: SSE2 is available; the `i32` sums fit (see the module docs).
    // Pure arithmetic, no inner `unsafe` needed.
    let a_lo = _mm_madd_epi16(_mm_unpacklo_epi16(t2, t3), c20);
    let b_lo = _mm_madd_epi16(_mm_unpacklo_epi16(t1, t4), c5);
    let c_lo = _mm_madd_epi16(_mm_unpacklo_epi16(t0, t5), c1);
    let r_lo = _mm_add_epi32(_mm_sub_epi32(_mm_add_epi32(a_lo, c_lo), b_lo), c512);
    let r_lo = _mm_srai_epi32(r_lo, 10);
    let a_hi = _mm_madd_epi16(_mm_unpackhi_epi16(t2, t3), c20);
    let b_hi = _mm_madd_epi16(_mm_unpackhi_epi16(t1, t4), c5);
    let c_hi = _mm_madd_epi16(_mm_unpackhi_epi16(t0, t5), c1);
    let r_hi = _mm_add_epi32(_mm_sub_epi32(_mm_add_epi32(a_hi, c_hi), b_hi), c512);
    let r_hi = _mm_srai_epi32(r_hi, 10);
    let r16 = _mm_packs_epi32(r_lo, r_hi);
    _mm_packus_epi16(r16, r16)
}

/// `ff_avg_pixels4_mmxext`: 4 rows of `pavgb(src, dst)`, 4 bytes each.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn avg_pixels4_sse2(dst: *mut u8, src: *const u8, stride: isize) {
    // SAFETY: caller guarantees SSE2 and 4 readable + 4 writable bytes per
    // row for 4 rows.
    unsafe {
        let mut d = dst;
        let mut s = src;
        for _ in 0..4 {
            let v = _mm_loadu_si32(s);
            let cur = _mm_loadu_si32(d);
            _mm_storeu_si32(d, _mm_avg_epu8(v, cur));
            d = d.offset(stride);
            s = s.offset(stride);
        }
    }
}

/// `ff_put/avg_pixels4x4_l2_mmxext`: 4x4 rounded average of two sources.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels4x4_l2_sse2<const AVG: bool>(
    dst: *mut u8,
    src1: *const u8,
    src2: *const u8,
    stride: isize,
) {
    // SAFETY: caller guarantees SSE2 and 4 readable bytes per row in both
    // sources and 4 writable (and for `AVG` readable) in `dst`, 4 rows.
    unsafe {
        let mut d = dst;
        let mut s1 = src1;
        let mut s2 = src2;
        for _ in 0..4 {
            let a = _mm_loadu_si32(s1);
            let b = _mm_loadu_si32(s2);
            let v = _mm_avg_epu8(a, b);
            op_store4::<AVG>(d, v);
            d = d.offset(stride);
            s1 = s1.offset(stride);
            s2 = s2.offset(stride);
        }
    }
}

// ---------------------------------------------------------------- SSE2 8-wide

/// `ff_put/avg_h264_qpel8_h_lowpass_ssse3` (SSE2 unpack form, bit-identical
/// to the asm's `palignr` form): 8 rows of 8 pixels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel8_h_lowpass_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    ds: isize,
    ss: isize,
) {
    // SAFETY: caller guarantees SSE2 and the read/write rectangle (rows
    // `0..7`, cols `-2..=9` read, `0..=7` written).  8-byte loads stay in
    // bounds.
    unsafe {
        let mut d = dst;
        let mut s = src;
        for _ in 0..8 {
            let a = zx8(s.sub(2));
            let b = zx8(s.sub(1));
            let c = zx8(s);
            let dd = zx8(s.add(1));
            let e = zx8(s.add(2));
            let f = zx8(s.add(3));
            let r = h6_sse2(a, b, c, dd, e, f);
            op_store8::<AVG>(d, r);
            d = d.offset(ds);
            s = s.offset(ss);
        }
    }
}

/// `ff_put/avg_h264_qpel8_h_lowpass_ssse3`: the asm's `palignr` form.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn h264_qpel8_h_lowpass_ssse3<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    ds: isize,
    ss: isize,
) {
    // SAFETY: caller guarantees SSSE3 and the read/write rectangle.  The
    // 16-byte load at `s-2` reads cols `-2..=13`, within the `-2..=9`
    // contract plus the asm's own over-read (the asm does the same
    // `movu m1, [r1-2]`).
    unsafe {
        let zero = _mm_setzero_si128();
        let c5 = _mm_set1_epi16(C5 as i16);
        let c16 = _mm_set1_epi16(C16 as i16);
        let mut d = dst;
        let mut s = src;
        for _ in 0..8 {
            let m1 = _mm_loadu_si128(s.sub(2) as *const __m128i);
            let m0 = _mm_unpacklo_epi8(m1, zero);
            let m1h = _mm_unpackhi_epi8(m1, zero);
            let m4 = _mm_alignr_epi8(m1h, m0, 2);
            let m3 = _mm_alignr_epi8(m1h, m0, 4);
            let m2 = _mm_alignr_epi8(m1h, m0, 6);
            let m1_ = _mm_alignr_epi8(m1h, m0, 8);
            let m5 = _mm_alignr_epi8(m1h, m0, 10);
            let m0 = _mm_add_epi16(m0, m5);
            let m2 = _mm_add_epi16(m2, m3);
            let m1_ = _mm_add_epi16(m1_, m4);
            let m2 = _mm_slli_epi16(m2, 2);
            let m2 = _mm_sub_epi16(m2, m1_);
            let m0 = _mm_add_epi16(m0, c16);
            let m2 = _mm_mullo_epi16(m2, c5);
            let m2 = _mm_add_epi16(m2, m0);
            let m2 = _mm_srai_epi16(m2, 5);
            let m2 = _mm_packus_epi16(m2, m2);
            op_store8::<AVG>(d, m2);
            d = d.offset(ds);
            s = s.offset(ss);
        }
    }
}

/// `ff_put/avg_h264_qpel8or16_v_lowpass_sse2`: vertical 6-tap, `h` rows of
/// 8 pixels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel8or16_v_lowpass_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    ds: isize,
    ss: isize,
    h: usize,
) {
    // SAFETY: caller guarantees SSE2 and the read/write rectangle (rows
    // `-2..=h+2`, cols `0..=7` read; rows `0..h-1` written).
    unsafe {
        let mut d = dst;
        for y in 0..h {
            let m0 = zx8(src.offset((y as isize - 2) * ss));
            let m1 = zx8(src.offset((y as isize - 1) * ss));
            let m2 = zx8(src.offset(y as isize * ss));
            let m3 = zx8(src.offset((y as isize + 1) * ss));
            let m4 = zx8(src.offset((y as isize + 2) * ss));
            let m5 = zx8(src.offset((y as isize + 3) * ss));
            let r = v6_sse2(m0, m1, m2, m3, m4, m5);
            op_store8::<AVG>(d, r);
            d = d.offset(ds);
        }
    }
}

/// `ff_put_h264_qpel8or16_hv1_lowpass_op_sse2`: horizontal first pass into
/// the C-layout `int16` temp (8 columns, `h+5` rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel8_hv_lowpass_first_sse2(
    src: *const u8,
    tmp: *mut i16,
    ss: isize,
    ts: isize,
    h: usize,
) {
    // SAFETY: caller guarantees SSE2; `tmp` has `8*(h+5)` writable `i16`;
    // `src` reads rows `-2..=h+2`, cols `-2..=9`.
    unsafe {
        let c5 = _mm_set1_epi16(C5 as i16);
        let c20 = _mm_set1_epi16(C20 as i16);
        for r in 0..h + 5 {
            let base = src.offset((r as isize - 2) * ss);
            let a = zx8(base.sub(2));
            let b = zx8(base.sub(1));
            let c = zx8(base);
            let dd = zx8(base.add(1));
            let e = zx8(base.add(2));
            let f = zx8(base.add(3));
            let cd = _mm_add_epi16(c, dd);
            let be = _mm_add_epi16(b, e);
            let af = _mm_add_epi16(a, f);
            let v = _mm_sub_epi16(_mm_mullo_epi16(cd, c20), _mm_mullo_epi16(be, c5));
            let v = _mm_add_epi16(v, af);
            _mm_storeu_si128(tmp.offset(r as isize * ts) as *mut __m128i, v);
        }
    }
}

/// `ff_put/avg_h264_qpel8_hv2_lowpass_sse2`: vertical second pass over the
/// C-layout temp (8 columns, `h` output rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel8_hv_lowpass_second_sse2<const AVG: bool>(
    tmp: *const i16,
    dst: *mut u8,
    ds: isize,
    ts: isize,
    h: usize,
) {
    // SAFETY: caller guarantees SSE2; `tmp` has `8*(h+5)` readable `i16`.
    unsafe {
        let c5 = _mm_set1_epi16(C5 as i16);
        let c20 = _mm_set1_epi16(C20 as i16);
        let c1 = _mm_set1_epi16(1);
        let c512 = _mm_set1_epi32(C512);
        let mut d = dst;
        for y in 0..h {
            let t0 = _mm_loadu_si128(tmp.offset((y as isize + 0) * ts) as *const __m128i);
            let t1 = _mm_loadu_si128(tmp.offset((y as isize + 1) * ts) as *const __m128i);
            let t2 = _mm_loadu_si128(tmp.offset((y as isize + 2) * ts) as *const __m128i);
            let t3 = _mm_loadu_si128(tmp.offset((y as isize + 3) * ts) as *const __m128i);
            let t4 = _mm_loadu_si128(tmp.offset((y as isize + 4) * ts) as *const __m128i);
            let t5 = _mm_loadu_si128(tmp.offset((y as isize + 5) * ts) as *const __m128i);
            let r = v6_i32_sse2(t0, t1, t2, t3, t4, t5, c5, c20, c1, c512);
            op_store8::<AVG>(d, r);
            d = d.offset(ds);
        }
    }
}

/// `ff_put/avg_h264_qpel8_h_lowpass_l2_sse2`: horizontal 6-tap of `src`
/// rounded-averaged with `src2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h264_qpel8_h_lowpass_l2_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    src2: *const u8,
    ds: isize,
    s2s: isize,
) {
    // SAFETY: caller guarantees SSE2 and the read/write rectangle.
    unsafe {
        let mut d = dst;
        let mut s = src;
        let mut s2 = src2;
        for _ in 0..8 {
            let a = zx8(s.sub(2));
            let b = zx8(s.sub(1));
            let c = zx8(s);
            let dd = zx8(s.add(1));
            let e = zx8(s.add(2));
            let f = zx8(s.add(3));
            let r = h6_sse2(a, b, c, dd, e, f);
            let b2 = _mm_loadl_epi64(s2 as *const __m128i);
            let v = _mm_avg_epu8(r, b2);
            op_store8::<AVG>(d, v);
            d = d.offset(ds);
            s = s.offset(ds);
            s2 = s2.offset(s2s);
        }
    }
}

/// `ff_put/avg_pixels8_l2_shift5_sse2`: `(src16 >> 5)` packed, averaged
/// with `src8`.  `s8s` is the `src8` row stride (the block width), `ds` the
/// destination stride.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels8_l2_shift5_sse2<const AVG: bool>(
    dst: *mut u8,
    src16: *const i16,
    src8: *const u8,
    s8s: isize,
    ds: isize,
    ts: isize,
    h: usize,
) {
    // SAFETY: caller guarantees SSE2; `src16` has `8*h` readable `i16`,
    // `src8`/`dst` 8 bytes per row for `h` rows.
    unsafe {
        let mut d = dst;
        let mut s16 = src16;
        let mut s8 = src8;
        for _ in 0..h {
            let v = _mm_loadu_si128(s16 as *const __m128i);
            let v = _mm_srai_epi16(v, 5);
            let v = _mm_packus_epi16(v, v);
            let b = _mm_loadl_epi64(s8 as *const __m128i);
            let v = _mm_avg_epu8(v, b);
            op_store8::<AVG>(d, v);
            d = d.offset(ds);
            s16 = s16.offset(ts);
            s8 = s8.offset(s8s);
        }
    }
}

/// `ff_put/avg_pixels8_l2_sse2`: 8-wide rounded average of two sources.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels8_l2_sse2<const AVG: bool>(
    dst: *mut u8,
    src1: *const u8,
    src2: *const u8,
    ds: isize,
    s1s: isize,
    s2s: isize,
    h: usize,
) {
    // SAFETY: caller guarantees SSE2 and 8 readable bytes per row in both
    // sources and 8 writable (and for `AVG` readable) in `dst`.
    unsafe {
        let mut d = dst;
        let mut s1 = src1;
        let mut s2 = src2;
        for _ in 0..h {
            let a = _mm_loadl_epi64(s1 as *const __m128i);
            let b = _mm_loadl_epi64(s2 as *const __m128i);
            let v = _mm_avg_epu8(a, b);
            op_store8::<AVG>(d, v);
            d = d.offset(ds);
            s1 = s1.offset(s1s);
            s2 = s2.offset(s2s);
        }
    }
}

/// `ff_put/avg_pixels8_sse2`: 8-wide full-pel copy / average.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels8_sse2<const AVG: bool>(dst: *mut u8, src: *const u8, stride: isize, h: usize) {
    // SAFETY: caller guarantees SSE2 and 8 readable/writable bytes per row.
    unsafe {
        let mut d = dst;
        let mut s = src;
        for _ in 0..h {
            let v = _mm_loadl_epi64(s as *const __m128i);
            op_store8::<AVG>(d, v);
            d = d.offset(stride);
            s = s.offset(stride);
        }
    }
}

// ---------------------------------------------------------------- AVX2 16-wide

/// Pack 16 `i16` lanes (each `0..=255` after saturation) into 16 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn packus16(v: __m256i) -> __m128i {
    // SAFETY: AVX2 is available.  `packus_epi16(v, v)` duplicates the two
    // 128-bit lanes; `permute4x64_epi64(.., 0x08)` compacts them to
    // `[lane0 bytes, lane1 bytes]`.  Pure arithmetic, no inner `unsafe`.
    let p = _mm256_packus_epi16(v, v);
    let q = _mm256_permute4x64_epi64(p, 0x08);
    _mm256_castsi256_si128(q)
}

/// The horizontal 6-tap core on 16 `i16` lanes (AVX2).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn h6_avx2(a: __m256i, b: __m256i, c: __m256i, d: __m256i, e: __m256i, f: __m256i) -> __m128i {
    // SAFETY: AVX2 is available; sums stay within `i16`.
    unsafe {
        let c5 = _mm256_set1_epi16(C5 as i16);
        let c16 = _mm256_set1_epi16(C16 as i16);
        let c20 = _mm256_set1_epi16(C20 as i16);
        let cd = _mm256_add_epi16(c, d);
        let be = _mm256_add_epi16(b, e);
        let af = _mm256_add_epi16(a, f);
        let r = _mm256_sub_epi16(_mm256_mullo_epi16(cd, c20), _mm256_mullo_epi16(be, c5));
        let r = _mm256_add_epi16(_mm256_add_epi16(r, af), c16);
        let r = _mm256_srai_epi16(r, 5);
        packus16(r)
    }
}

/// Zero-extend 16 `u8` to 16 `i16`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn zx16(p: *const u8) -> __m256i {
    // SAFETY: 16 readable bytes at `p`.
    unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(p as *const __m128i)) }
}

/// `ff_put/avg_h264_qpel16_h_lowpass` (AVX2 16-wide): 16 rows of 16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h264_qpel16_h_lowpass_avx2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    ds: isize,
    ss: isize,
) {
    // SAFETY: caller guarantees AVX2 and the read/write rectangle (rows
    // `0..15`, cols `-2..=17` read, `0..=15` written).
    unsafe {
        let mut d = dst;
        let mut s = src;
        for _ in 0..16 {
            let a = zx16(s.sub(2));
            let b = zx16(s.sub(1));
            let c = zx16(s);
            let dd = zx16(s.add(1));
            let e = zx16(s.add(2));
            let f = zx16(s.add(3));
            let r = h6_avx2(a, b, c, dd, e, f);
            op_store16::<AVG>(d, r);
            d = d.offset(ds);
            s = s.offset(ss);
        }
    }
}

/// `ff_put/avg_h264_qpel16_v_lowpass` (AVX2 16-wide): 16 rows of 16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h264_qpel16_v_lowpass_avx2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    ds: isize,
    ss: isize,
) {
    // SAFETY: caller guarantees AVX2 and the read/write rectangle (rows
    // `-2..=17`, cols `0..=15` read; rows `0..=15` written).
    unsafe {
        let c5 = _mm256_set1_epi16(C5 as i16);
        let c16 = _mm256_set1_epi16(C16 as i16);
        let c20 = _mm256_set1_epi16(C20 as i16);
        let mut d = dst;
        for y in 0..16 {
            let m0 = zx16(src.offset((y as isize - 2) * ss));
            let m1 = zx16(src.offset((y as isize - 1) * ss));
            let m2 = zx16(src.offset(y as isize * ss));
            let m3 = zx16(src.offset((y as isize + 1) * ss));
            let m4 = zx16(src.offset((y as isize + 2) * ss));
            let m5 = zx16(src.offset((y as isize + 3) * ss));
            let cd = _mm256_add_epi16(m2, m3);
            let be = _mm256_add_epi16(m1, m4);
            let af = _mm256_add_epi16(m0, m5);
            let r = _mm256_sub_epi16(_mm256_mullo_epi16(cd, c20), _mm256_mullo_epi16(be, c5));
            let r = _mm256_add_epi16(_mm256_add_epi16(r, af), c16);
            let r = _mm256_srai_epi16(r, 5);
            let r = packus16(r);
            op_store16::<AVG>(d, r);
            d = d.offset(ds);
        }
    }
}

/// `ff_put_h264_qpel16_hv1_lowpass_op` (AVX2): horizontal first pass into
/// the C-layout `int16` temp (16 columns, `h+5` rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h264_qpel16_hv_lowpass_first_avx2(
    src: *const u8,
    tmp: *mut i16,
    ss: isize,
    ts: isize,
    h: usize,
) {
    // SAFETY: caller guarantees AVX2; `tmp` has `16*(h+5)` writable `i16`;
    // `src` reads rows `-2..=h+2`, cols `-2..=17`.
    unsafe {
        let c5 = _mm256_set1_epi16(C5 as i16);
        let c20 = _mm256_set1_epi16(C20 as i16);
        for r in 0..h + 5 {
            let base = src.offset((r as isize - 2) * ss);
            let a = zx16(base.sub(2));
            let b = zx16(base.sub(1));
            let c = zx16(base);
            let dd = zx16(base.add(1));
            let e = zx16(base.add(2));
            let f = zx16(base.add(3));
            let cd = _mm256_add_epi16(c, dd);
            let be = _mm256_add_epi16(b, e);
            let af = _mm256_add_epi16(a, f);
            let v = _mm256_sub_epi16(_mm256_mullo_epi16(cd, c20), _mm256_mullo_epi16(be, c5));
            let v = _mm256_add_epi16(v, af);
            _mm256_storeu_si256(tmp.offset(r as isize * ts) as *mut __m256i, v);
        }
    }
}

/// `ff_put/avg_h264_qpel16_hv2_lowpass` (AVX2): vertical second pass over
/// the C-layout temp (16 columns, `h` output rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h264_qpel16_hv_lowpass_second_avx2<const AVG: bool>(
    tmp: *const i16,
    dst: *mut u8,
    ds: isize,
    ts: isize,
    h: usize,
) {
    // SAFETY: caller guarantees AVX2; `tmp` has `16*(h+5)` readable `i16`.
    unsafe {
        let c5 = _mm256_set1_epi16(C5 as i16);
        let c20 = _mm256_set1_epi16(C20 as i16);
        let c1 = _mm256_set1_epi16(1);
        let c512 = _mm256_set1_epi32(C512);
        let mut d = dst;
        for y in 0..h {
            let t0 = _mm256_loadu_si256(tmp.offset((y as isize + 0) * ts) as *const __m256i);
            let t1 = _mm256_loadu_si256(tmp.offset((y as isize + 1) * ts) as *const __m256i);
            let t2 = _mm256_loadu_si256(tmp.offset((y as isize + 2) * ts) as *const __m256i);
            let t3 = _mm256_loadu_si256(tmp.offset((y as isize + 3) * ts) as *const __m256i);
            let t4 = _mm256_loadu_si256(tmp.offset((y as isize + 4) * ts) as *const __m256i);
            let t5 = _mm256_loadu_si256(tmp.offset((y as isize + 5) * ts) as *const __m256i);
            let a_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(t2, t3), c20);
            let b_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(t1, t4), c5);
            let c_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(t0, t5), c1);
            let r_lo = _mm256_add_epi32(_mm256_sub_epi32(_mm256_add_epi32(a_lo, c_lo), b_lo), c512);
            let r_lo = _mm256_srai_epi32(r_lo, 10);
            let a_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(t2, t3), c20);
            let b_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(t1, t4), c5);
            let c_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(t0, t5), c1);
            let r_hi = _mm256_add_epi32(_mm256_sub_epi32(_mm256_add_epi32(a_hi, c_hi), b_hi), c512);
            let r_hi = _mm256_srai_epi32(r_hi, 10);
            let r16 = _mm256_packs_epi32(r_lo, r_hi);
            let r8 = packus16(r16);
            op_store16::<AVG>(d, r8);
            d = d.offset(ds);
        }
    }
}

/// `ff_put/avg_h264_qpel16_h_lowpass_l2` (AVX2): horizontal 6-tap of `src`
/// rounded-averaged with `src2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h264_qpel16_h_lowpass_l2_avx2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    src2: *const u8,
    ds: isize,
    s2s: isize,
) {
    // SAFETY: caller guarantees AVX2 and the read/write rectangle.
    unsafe {
        let mut d = dst;
        let mut s = src;
        let mut s2 = src2;
        for _ in 0..16 {
            let a = zx16(s.sub(2));
            let b = zx16(s.sub(1));
            let c = zx16(s);
            let dd = zx16(s.add(1));
            let e = zx16(s.add(2));
            let f = zx16(s.add(3));
            let r = h6_avx2(a, b, c, dd, e, f);
            let b2 = _mm_loadu_si128(s2 as *const __m128i);
            let v = _mm_avg_epu8(r, b2);
            op_store16::<AVG>(d, v);
            d = d.offset(ds);
            s = s.offset(ds);
            s2 = s2.offset(s2s);
        }
    }
}

/// `ff_put/avg_pixels16_l2_shift5` (AVX2): `(src16 >> 5)` packed,
/// averaged with `src8`.  `s8s` is the `src8` row stride (the block width),
/// `ds` the destination stride.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn pixels16_l2_shift5_avx2<const AVG: bool>(
    dst: *mut u8,
    src16: *const i16,
    src8: *const u8,
    s8s: isize,
    ds: isize,
    ts: isize,
    h: usize,
) {
    // SAFETY: caller guarantees AVX2; `src16` has `16*h` readable `i16`.
    unsafe {
        let mut d = dst;
        let mut s16 = src16;
        let mut s8 = src8;
        for _ in 0..h {
            let v = _mm256_loadu_si256(s16 as *const __m256i);
            let v = _mm256_srai_epi16(v, 5);
            let v = packus16(v);
            let b = _mm_loadu_si128(s8 as *const __m128i);
            let v = _mm_avg_epu8(v, b);
            op_store16::<AVG>(d, v);
            d = d.offset(ds);
            s16 = s16.offset(ts);
            s8 = s8.offset(s8s);
        }
    }
}

/// `ff_put/avg_pixels16_l2` (AVX2): 16-wide rounded average of two sources.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn pixels16_l2_avx2<const AVG: bool>(
    dst: *mut u8,
    src1: *const u8,
    src2: *const u8,
    ds: isize,
    s1s: isize,
    s2s: isize,
    h: usize,
) {
    // SAFETY: caller guarantees AVX2 and 16 readable bytes per row in both
    // sources and 16 writable (and for `AVG` readable) in `dst`.
    unsafe {
        let mut d = dst;
        let mut s1 = src1;
        let mut s2 = src2;
        for _ in 0..h {
            let a = _mm_loadu_si128(s1 as *const __m128i);
            let b = _mm_loadu_si128(s2 as *const __m128i);
            let v = _mm_avg_epu8(a, b);
            op_store16::<AVG>(d, v);
            d = d.offset(ds);
            s1 = s1.offset(s1s);
            s2 = s2.offset(s2s);
        }
    }
}

/// `ff_put/avg_pixels16` (AVX2): 16-wide full-pel copy / average.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn pixels16_avx2<const AVG: bool>(dst: *mut u8, src: *const u8, stride: isize, h: usize) {
    // SAFETY: caller guarantees AVX2 and 16 readable/writable bytes per row.
    unsafe {
        let mut d = dst;
        let mut s = src;
        for _ in 0..h {
            let v = _mm_loadu_si128(s as *const __m128i);
            op_store16::<AVG>(d, v);
            d = d.offset(stride);
            s = s.offset(stride);
        }
    }
}

/// `ff_put/avg_pixels4_l2_shift5` (4-wide): `(src16 >> 5)` packed,
/// averaged with `src8`.  `s8s` is the `src8` row stride (the block width,
/// as in the asm), `ds` the destination stride.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels4_l2_shift5_sse2<const AVG: bool>(
    dst: *mut u8,
    src16: *const i16,
    src8: *const u8,
    s8s: isize,
    ds: isize,
    ts: isize,
    h: usize,
) {
    // SAFETY: caller guarantees SSE2; `src16` has `4*h` readable `i16`.
    unsafe {
        let mut d = dst;
        let mut s16 = src16;
        let mut s8 = src8;
        for _ in 0..h {
            // 4 `i16` = 8 bytes (the temp row is `w == 4` wide).
            let v = _mm_loadl_epi64(s16 as *const __m128i);
            let v = _mm_srai_epi16(v, 5);
            let v = _mm_packus_epi16(v, v);
            let b = _mm_loadu_si32(s8);
            let v = _mm_avg_epu8(v, b);
            op_store4::<AVG>(d, v);
            d = d.offset(ds);
            s16 = s16.offset(ts);
            s8 = s8.offset(s8s);
        }
    }
}

/// `ff_put/avg_pixels4_sse2`: 4-wide full-pel copy / average.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels4_sse2<const AVG: bool>(dst: *mut u8, src: *const u8, stride: isize, h: usize) {
    // SAFETY: caller guarantees SSE2 and 4 readable/writable bytes per row.
    unsafe {
        let mut d = dst;
        let mut s = src;
        for _ in 0..h {
            let v = _mm_loadu_si32(s);
            op_store4::<AVG>(d, v);
            d = d.offset(stride);
            s = s.offset(stride);
        }
    }
}

/// `ff_put/avg_pixels16_sse2`: 16-wide full-pel copy / average (two 8-wide
/// halves; used when AVX2 is unavailable).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels16_sse2<const AVG: bool>(dst: *mut u8, src: *const u8, stride: isize, h: usize) {
    // SAFETY: caller guarantees SSE2 and 16 readable/writable bytes per row.
    unsafe {
        let mut d = dst;
        let mut s = src;
        for _ in 0..h {
            let v = _mm_loadu_si128(s as *const __m128i);
            op_store16::<AVG>(d, v);
            d = d.offset(stride);
            s = s.offset(stride);
        }
    }
}

/// `ff_put/avg_pixels16_l2_sse2`: 16-wide rounded average of two sources.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels16_l2_sse2<const AVG: bool>(
    dst: *mut u8,
    src1: *const u8,
    src2: *const u8,
    ds: isize,
    s1s: isize,
    s2s: isize,
    h: usize,
) {
    // SAFETY: caller guarantees SSE2 and 16 readable bytes per row in both
    // sources and 16 writable (and for `AVG` readable) in `dst`.
    unsafe {
        let mut d = dst;
        let mut s1 = src1;
        let mut s2 = src2;
        for _ in 0..h {
            let a = _mm_loadu_si128(s1 as *const __m128i);
            let b = _mm_loadu_si128(s2 as *const __m128i);
            let v = _mm_avg_epu8(a, b);
            op_store16::<AVG>(d, v);
            d = d.offset(ds);
            s1 = s1.offset(s1s);
            s2 = s2.offset(s2s);
        }
    }
}

/// `ff_put/avg_pixels4_l2_sse2`: 4-wide rounded average of two sources.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn pixels4_l2_sse2<const AVG: bool>(
    dst: *mut u8,
    src1: *const u8,
    src2: *const u8,
    ds: isize,
    s1s: isize,
    s2s: isize,
    h: usize,
) {
    // SAFETY: caller guarantees SSE2 and 4 readable bytes per row in both
    // sources and 4 writable (and for `AVG` readable) in `dst`.
    unsafe {
        let mut d = dst;
        let mut s1 = src1;
        let mut s2 = src2;
        for _ in 0..h {
            let a = _mm_loadu_si32(s1);
            let b = _mm_loadu_si32(s2);
            let v = _mm_avg_epu8(a, b);
            op_store4::<AVG>(d, v);
            d = d.offset(ds);
            s1 = s1.offset(s1s);
            s2 = s2.offset(s2s);
        }
    }
}

// ================================================================ dispatch
//
// Safe wrappers: validate the C read/write rectangle, then dispatch
// AVX2 -> SSSE3/SSE2 -> scalar.  Honours the `rustmpeg_util::cpu`
// force/mask overrides via `crate::dispatch`.

/// Feature gate helper: SSE2 available (util flags AND CPUID).
#[cfg(target_arch = "x86_64")]
#[inline]
fn sse2_ok() -> bool {
    has_sse2() && std::is_x86_feature_detected!("sse2")
}

/// Feature gate helper: SSSE3 available.
#[cfg(target_arch = "x86_64")]
#[inline]
fn ssse3_ok() -> bool {
    has_ssse3() && std::is_x86_feature_detected!("ssse3")
}

/// Feature gate helper: AVX2 available.
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_ok() -> bool {
    has_avx2() && std::is_x86_feature_detected!("avx2")
}

/// `put/avg_pixels{4,8,16}` (`pel_template.c`): full-pel copy / rounded
/// average, `h` rows of `w` pixels, shared stride.
pub fn pixels(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    stride: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    if h == 0 || w == 0 {
        return;
    }
    validate_range(src, soff, stride, 0, h as isize - 1, 0, w as isize - 1);
    validate_dst(dst, doff, stride, h, w);
    #[cfg(target_arch = "x86_64")]
    {
        let st = stride as isize;
        // SAFETY: validated above; the feature gates confirm the ISA.
        unsafe {
            match (h, w) {
                (4, 4) if sse2_ok() => {
                    let f = |d: *mut u8, s: *const u8| {
                        if avg {
                            pixels4_sse2::<true>(d, s, st, h)
                        } else {
                            pixels4_sse2::<false>(d, s, st, h)
                        }
                    };
                    f(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff));
                    return;
                }
                (8, 8) if sse2_ok() => {
                    if avg {
                        pixels8_sse2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, h)
                    } else {
                        pixels8_sse2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, h)
                    }
                    return;
                }
                (16, 16) if avx2_ok() => {
                    if avg {
                        pixels16_avx2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, h)
                    } else {
                        pixels16_avx2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, h)
                    }
                    return;
                }
                (16, 16) if sse2_ok() => {
                    if avg {
                        pixels16_sse2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, h)
                    } else {
                        pixels16_sse2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), st, h)
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    pixels_scalar(dst, doff, src, soff, stride, h, w, avg);
}

/// `put/avg_pixels{4,8,16}_l2` (`hpel_template.c`): rounded average of two
/// sources.
#[allow(clippy::too_many_arguments)]
pub fn pixels_l2(
    dst: &mut [u8],
    doff: usize,
    src1: &[u8],
    s1off: usize,
    src2: &[u8],
    s2off: usize,
    ds: usize,
    s1s: usize,
    s2s: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    if h == 0 || w == 0 {
        return;
    }
    validate_range(src1, s1off, s1s, 0, h as isize - 1, 0, w as isize - 1);
    validate_range(src2, s2off, s2s, 0, h as isize - 1, 0, w as isize - 1);
    validate_dst(dst, doff, ds, h, w);
    #[cfg(target_arch = "x86_64")]
    {
        let dss = ds as isize;
        let s1ss = s1s as isize;
        let s2ss = s2s as isize;
        // SAFETY: validated above; the feature gates confirm the ISA.
        unsafe {
            match (h, w) {
                (4, 4) if sse2_ok() => {
                    if avg {
                        pixels4_l2_sse2::<true>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), dss, s1ss, s2ss, h)
                    } else {
                        pixels4_l2_sse2::<false>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), dss, s1ss, s2ss, h)
                    }
                    return;
                }
                (8, 8) if sse2_ok() => {
                    if avg {
                        pixels8_l2_sse2::<true>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), dss, s1ss, s2ss, h)
                    } else {
                        pixels8_l2_sse2::<false>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), dss, s1ss, s2ss, h)
                    }
                    return;
                }
                (16, 16) if avx2_ok() => {
                    if avg {
                        pixels16_l2_avx2::<true>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), dss, s1ss, s2ss, h)
                    } else {
                        pixels16_l2_avx2::<false>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), dss, s1ss, s2ss, h)
                    }
                    return;
                }
                (16, 16) if sse2_ok() => {
                    if avg {
                        pixels16_l2_sse2::<true>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), dss, s1ss, s2ss, h)
                    } else {
                        pixels16_l2_sse2::<false>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), dss, s1ss, s2ss, h)
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    pixels_l2_scalar(dst, doff, src1, s1off, src2, s2off, ds, s1s, s2s, h, w, avg);
}

/// `put/avg_h264_qpel{4,8,16}_h_lowpass`: horizontal 6-tap.
pub fn h_lowpass(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    ds: usize,
    ss: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    if h == 0 || w == 0 {
        return;
    }
    validate_range(src, soff, ss, 0, h as isize - 1, -2, w as isize + 2);
    validate_dst(dst, doff, ds, h, w);
    #[cfg(target_arch = "x86_64")]
    {
        let dss = ds as isize;
        let sss = ss as isize;
        // SAFETY: validated above; the feature gates confirm the ISA.
        unsafe {
            match (h, w) {
                (4, 4) if sse2_ok() => {
                    if avg {
                        h264_qpel4_h_lowpass_sse2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    } else {
                        h264_qpel4_h_lowpass_sse2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    }
                    return;
                }
                (8, 8) if ssse3_ok() => {
                    if avg {
                        h264_qpel8_h_lowpass_ssse3::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    } else {
                        h264_qpel8_h_lowpass_ssse3::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    }
                    return;
                }
                (8, 8) if sse2_ok() => {
                    if avg {
                        h264_qpel8_h_lowpass_sse2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    } else {
                        h264_qpel8_h_lowpass_sse2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    }
                    return;
                }
                (16, 16) if avx2_ok() => {
                    if avg {
                        h264_qpel16_h_lowpass_avx2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    } else {
                        h264_qpel16_h_lowpass_avx2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    }
                    return;
                }
                (16, 16) if sse2_ok() => {
                    // QPEL_H264_H16: two 8-wide calls per row half, two row
                    // halves (the 8-wide kernel is fixed at 8 rows).
                    let d = dst.as_mut_ptr().add(doff);
                    let s = src.as_ptr().add(soff);
                    let d2 = d.offset(8 * dss);
                    let s2 = s.offset(8 * sss);
                    if avg {
                        h264_qpel8_h_lowpass_sse2::<true>(d, s, dss, sss);
                        h264_qpel8_h_lowpass_sse2::<true>(d.add(8), s.add(8), dss, sss);
                        h264_qpel8_h_lowpass_sse2::<true>(d2, s2, dss, sss);
                        h264_qpel8_h_lowpass_sse2::<true>(d2.add(8), s2.add(8), dss, sss);
                    } else {
                        h264_qpel8_h_lowpass_sse2::<false>(d, s, dss, sss);
                        h264_qpel8_h_lowpass_sse2::<false>(d.add(8), s.add(8), dss, sss);
                        h264_qpel8_h_lowpass_sse2::<false>(d2, s2, dss, sss);
                        h264_qpel8_h_lowpass_sse2::<false>(d2.add(8), s2.add(8), dss, sss);
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    h_lowpass_scalar(dst, doff, src, soff, ds, ss, h, w, avg);
}

/// `put/avg_h264_qpel{4,8,16}_v_lowpass`: vertical 6-tap.
pub fn v_lowpass(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    ds: usize,
    ss: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    if h == 0 || w == 0 {
        return;
    }
    validate_range(src, soff, ss, -2, h as isize + 2, 0, w as isize - 1);
    validate_dst(dst, doff, ds, h, w);
    #[cfg(target_arch = "x86_64")]
    {
        let dss = ds as isize;
        let sss = ss as isize;
        // SAFETY: validated above; the feature gates confirm the ISA.
        unsafe {
            match (h, w) {
                (4, 4) if sse2_ok() => {
                    if avg {
                        h264_qpel4_v_lowpass_sse2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    } else {
                        h264_qpel4_v_lowpass_sse2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    }
                    return;
                }
                (8, 8) if sse2_ok() => {
                    if avg {
                        h264_qpel8or16_v_lowpass_sse2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss, h)
                    } else {
                        h264_qpel8or16_v_lowpass_sse2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss, h)
                    }
                    return;
                }
                (16, 16) if avx2_ok() => {
                    if avg {
                        h264_qpel16_v_lowpass_avx2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    } else {
                        h264_qpel16_v_lowpass_avx2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), dss, sss)
                    }
                    return;
                }
                (16, 16) if sse2_ok() => {
                    let d = dst.as_mut_ptr().add(doff);
                    let s = src.as_ptr().add(soff);
                    if avg {
                        h264_qpel8or16_v_lowpass_sse2::<true>(d, s, dss, sss, h);
                        h264_qpel8or16_v_lowpass_sse2::<true>(d.add(8), s.add(8), dss, sss, h);
                    } else {
                        h264_qpel8or16_v_lowpass_sse2::<false>(d, s, dss, sss, h);
                        h264_qpel8or16_v_lowpass_sse2::<false>(d.add(8), s.add(8), dss, sss, h);
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    v_lowpass_scalar(dst, doff, src, soff, ds, ss, h, w, avg);
}

/// First pass of `*_hv_lowpass` (C layout): horizontal 6-tap into the
/// `int16` temp (`h+5` rows of `w`, `ts == w`).
pub fn hv_lowpass_first(
    src: &[u8],
    soff: usize,
    ss: usize,
    tmp: &mut [i16],
    toff: usize,
    ts: usize,
    h: usize,
    w: usize,
) {
    if h == 0 || w == 0 {
        return;
    }
    validate_range(src, soff, ss, -2, h as isize + 2, -2, w as isize + 2);
    assert!(
        tmp.len() >= toff + (h + 5) * ts,
        "h264qpel: hv temp too small"
    );
    #[cfg(target_arch = "x86_64")]
    {
        let sss = ss as isize;
        let tss = ts as isize;
        // SAFETY: validated above; the feature gates confirm the ISA.
        unsafe {
            match (h, w) {
                (4, 4) if sse2_ok() => {
                    h264_qpel4_hv_lowpass_first_sse2(src.as_ptr().add(soff), tmp.as_mut_ptr().add(toff), sss, tss);
                    return;
                }
                (8, 8) if sse2_ok() => {
                    h264_qpel8_hv_lowpass_first_sse2(src.as_ptr().add(soff), tmp.as_mut_ptr().add(toff), sss, tss, h);
                    return;
                }
                (16, 16) if avx2_ok() => {
                    h264_qpel16_hv_lowpass_first_avx2(src.as_ptr().add(soff), tmp.as_mut_ptr().add(toff), sss, tss, h);
                    return;
                }
                (16, 16) if sse2_ok() => {
                    let s = src.as_ptr().add(soff);
                    let t = tmp.as_mut_ptr().add(toff);
                    h264_qpel8_hv_lowpass_first_sse2(s, t, sss, tss, h);
                    h264_qpel8_hv_lowpass_first_sse2(s.add(8), t.add(8), sss, tss, h);
                    return;
                }
                _ => {}
            }
        }
    }
    hv_lowpass_first_scalar(src, soff, ss, tmp, toff, ts, h, w);
}

/// Second pass of `*_hv_lowpass` (C layout): vertical 6-tap over the temp.
pub fn hv_lowpass_second(
    tmp: &[i16],
    toff: usize,
    ts: usize,
    dst: &mut [u8],
    doff: usize,
    ds: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    if h == 0 || w == 0 {
        return;
    }
    assert!(
        tmp.len() >= toff + (h + 5) * ts,
        "h264qpel: hv temp too small"
    );
    validate_dst(dst, doff, ds, h, w);
    #[cfg(target_arch = "x86_64")]
    {
        let dss = ds as isize;
        let tss = ts as isize;
        // SAFETY: validated above; the feature gates confirm the ISA.
        unsafe {
            match (h, w) {
                (4, 4) if sse2_ok() => {
                    if avg {
                        h264_qpel4_hv_lowpass_second_sse2::<true>(tmp.as_ptr().add(toff), dst.as_mut_ptr().add(doff), dss, tss)
                    } else {
                        h264_qpel4_hv_lowpass_second_sse2::<false>(tmp.as_ptr().add(toff), dst.as_mut_ptr().add(doff), dss, tss)
                    }
                    return;
                }
                (8, 8) if sse2_ok() => {
                    if avg {
                        h264_qpel8_hv_lowpass_second_sse2::<true>(tmp.as_ptr().add(toff), dst.as_mut_ptr().add(doff), dss, tss, h)
                    } else {
                        h264_qpel8_hv_lowpass_second_sse2::<false>(tmp.as_ptr().add(toff), dst.as_mut_ptr().add(doff), dss, tss, h)
                    }
                    return;
                }
                (16, 16) if avx2_ok() => {
                    if avg {
                        h264_qpel16_hv_lowpass_second_avx2::<true>(tmp.as_ptr().add(toff), dst.as_mut_ptr().add(doff), dss, tss, h)
                    } else {
                        h264_qpel16_hv_lowpass_second_avx2::<false>(tmp.as_ptr().add(toff), dst.as_mut_ptr().add(doff), dss, tss, h)
                    }
                    return;
                }
                (16, 16) if sse2_ok() => {
                    let t = tmp.as_ptr().add(toff);
                    let d = dst.as_mut_ptr().add(doff);
                    if avg {
                        h264_qpel8_hv_lowpass_second_sse2::<true>(t, d, dss, tss, h);
                        h264_qpel8_hv_lowpass_second_sse2::<true>(t.add(8), d.add(8), dss, tss, h);
                    } else {
                        h264_qpel8_hv_lowpass_second_sse2::<false>(t, d, dss, tss, h);
                        h264_qpel8_hv_lowpass_second_sse2::<false>(t.add(8), d.add(8), dss, tss, h);
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    hv_lowpass_second_scalar(tmp, toff, ts, dst, doff, ds, h, w, avg);
}

/// Fused `put/avg_h264_qpel{4,8,16}_hv_lowpass` (C layout).
pub fn hv_lowpass(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    ds: usize,
    ss: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    if h == 0 || w == 0 {
        return;
    }
    let mut tmp = [0i16; 16 * 21];
    hv_lowpass_first(src, soff, ss, &mut tmp, 0, w, h, w);
    hv_lowpass_second(&tmp, 0, w, dst, doff, ds, h, w, avg);
}

/// `put/avg_h264_qpel{4,8,16}_h_lowpass_l2`: horizontal 6-tap of `src`
/// rounded-averaged with `src2`.
pub fn h_lowpass_l2(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: usize,
    src2: &[u8],
    s2off: usize,
    ds: usize,
    s2s: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    if h == 0 || w == 0 {
        return;
    }
    validate_range(src, soff, ds, 0, h as isize - 1, -2, w as isize + 2);
    validate_range(src2, s2off, s2s, 0, h as isize - 1, 0, w as isize - 1);
    validate_dst(dst, doff, ds, h, w);
    #[cfg(target_arch = "x86_64")]
    {
        let dss = ds as isize;
        let s2ss = s2s as isize;
        // SAFETY: validated above; the feature gates confirm the ISA.
        unsafe {
            match (h, w) {
                (4, 4) if sse2_ok() => {
                    if avg {
                        h264_qpel4_h_lowpass_l2_sse2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), src2.as_ptr().add(s2off), dss, s2ss)
                    } else {
                        h264_qpel4_h_lowpass_l2_sse2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), src2.as_ptr().add(s2off), dss, s2ss)
                    }
                    return;
                }
                (8, 8) if sse2_ok() => {
                    if avg {
                        h264_qpel8_h_lowpass_l2_sse2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), src2.as_ptr().add(s2off), dss, s2ss)
                    } else {
                        h264_qpel8_h_lowpass_l2_sse2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), src2.as_ptr().add(s2off), dss, s2ss)
                    }
                    return;
                }
                (16, 16) if avx2_ok() => {
                    if avg {
                        h264_qpel16_h_lowpass_l2_avx2::<true>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), src2.as_ptr().add(s2off), dss, s2ss)
                    } else {
                        h264_qpel16_h_lowpass_l2_avx2::<false>(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), src2.as_ptr().add(s2off), dss, s2ss)
                    }
                    return;
                }
                (16, 16) if sse2_ok() => {
                    // QPEL_H264_H16: two 8-wide calls per row half, two row
                    // halves (the 8-wide kernel is fixed at 8 rows).
                    let d = dst.as_mut_ptr().add(doff);
                    let s = src.as_ptr().add(soff);
                    let s2 = src2.as_ptr().add(s2off);
                    let d2 = d.offset(8 * dss);
                    let s2b = s.offset(8 * dss);
                    let s2c = s2.offset(8 * s2ss);
                    if avg {
                        h264_qpel8_h_lowpass_l2_sse2::<true>(d, s, s2, dss, s2ss);
                        h264_qpel8_h_lowpass_l2_sse2::<true>(d.add(8), s.add(8), s2.add(8), dss, s2ss);
                        h264_qpel8_h_lowpass_l2_sse2::<true>(d2, s2b, s2c, dss, s2ss);
                        h264_qpel8_h_lowpass_l2_sse2::<true>(d2.add(8), s2b.add(8), s2c.add(8), dss, s2ss);
                    } else {
                        h264_qpel8_h_lowpass_l2_sse2::<false>(d, s, s2, dss, s2ss);
                        h264_qpel8_h_lowpass_l2_sse2::<false>(d.add(8), s.add(8), s2.add(8), dss, s2ss);
                        h264_qpel8_h_lowpass_l2_sse2::<false>(d2, s2b, s2c, dss, s2ss);
                        h264_qpel8_h_lowpass_l2_sse2::<false>(d2.add(8), s2b.add(8), s2c.add(8), dss, s2ss);
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    h_lowpass_l2_scalar(dst, doff, src, soff, src2, s2off, ds, s2s, h, w, avg);
}

/// `put/avg_pixels{4,8,16}_l2_shift5`: `(src16 >> 5)` packed, averaged
/// with `src8`.  `src16` is the transposed vertical temp (row stride `ts`),
/// `o16` the column base (2 for `mc12`, 3 for `mc32`).
#[allow(clippy::too_many_arguments)]
pub fn pixels_l2_shift5(
    dst: &mut [u8],
    doff: usize,
    src16: &[i16],
    o16: usize,
    src8: &[u8],
    o8: usize,
    s8s: usize,
    ds: usize,
    ts: usize,
    h: usize,
    w: usize,
    avg: bool,
) {
    if h == 0 || w == 0 {
        return;
    }
    assert!(
        src16.len() >= o16 + (h - 1) * ts + w,
        "h264qpel: l2_shift5 temp too small"
    );
    validate_range(src8, o8, s8s, 0, h as isize - 1, 0, w as isize - 1);
    validate_dst(dst, doff, ds, h, w);
    #[cfg(target_arch = "x86_64")]
    {
        let dss = ds as isize;
        let tss = ts as isize;
        let s8ss = s8s as isize;
        // SAFETY: validated above; the feature gates confirm the ISA.
        unsafe {
            match (h, w) {
                (4, 4) if sse2_ok() => {
                    if avg {
                        pixels4_l2_shift5_sse2::<true>(dst.as_mut_ptr().add(doff), src16.as_ptr().add(o16), src8.as_ptr().add(o8), s8ss, dss, tss, h)
                    } else {
                        pixels4_l2_shift5_sse2::<false>(dst.as_mut_ptr().add(doff), src16.as_ptr().add(o16), src8.as_ptr().add(o8), s8ss, dss, tss, h)
                    }
                    return;
                }
                (8, 8) if sse2_ok() => {
                    if avg {
                        pixels8_l2_shift5_sse2::<true>(dst.as_mut_ptr().add(doff), src16.as_ptr().add(o16), src8.as_ptr().add(o8), s8ss, dss, tss, h)
                    } else {
                        pixels8_l2_shift5_sse2::<false>(dst.as_mut_ptr().add(doff), src16.as_ptr().add(o16), src8.as_ptr().add(o8), s8ss, dss, tss, h)
                    }
                    return;
                }
                (16, 16) if avx2_ok() => {
                    if avg {
                        pixels16_l2_shift5_avx2::<true>(dst.as_mut_ptr().add(doff), src16.as_ptr().add(o16), src8.as_ptr().add(o8), s8ss, dss, tss, h)
                    } else {
                        pixels16_l2_shift5_avx2::<false>(dst.as_mut_ptr().add(doff), src16.as_ptr().add(o16), src8.as_ptr().add(o8), s8ss, dss, tss, h)
                    }
                    return;
                }
                (16, 16) if sse2_ok() => {
                    let d = dst.as_mut_ptr().add(doff);
                    let t = src16.as_ptr().add(o16);
                    let s8 = src8.as_ptr().add(o8);
                    if avg {
                        pixels8_l2_shift5_sse2::<true>(d, t, s8, s8ss, dss, tss, h);
                        pixels8_l2_shift5_sse2::<true>(d.add(8), t.add(8), s8.add(8), s8ss, dss, tss, h);
                    } else {
                        pixels8_l2_shift5_sse2::<false>(d, t, s8, s8ss, dss, tss, h);
                        pixels8_l2_shift5_sse2::<false>(d.add(8), t.add(8), s8.add(8), s8ss, dss, tss, h);
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    pixels_l2_shift5_scalar(dst, doff, src16, o16, src8, o8, s8s, ds, ts, h, w, avg);
}

/// `put/avg_pixels4x4_l2_mmxext`: 4x4 rounded average of two sources.
pub fn pixels4x4_l2(
    dst: &mut [u8],
    doff: usize,
    src1: &[u8],
    s1off: usize,
    src2: &[u8],
    s2off: usize,
    stride: usize,
    avg: bool,
) {
    validate_range(src1, s1off, stride, 0, 3, 0, 3);
    validate_range(src2, s2off, stride, 0, 3, 0, 3);
    validate_dst(dst, doff, stride, 4, 4);
    #[cfg(target_arch = "x86_64")]
    if sse2_ok() {
        // SAFETY: validated above; SSE2 is available.
        unsafe {
            if avg {
                pixels4x4_l2_sse2::<true>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), stride as isize)
            } else {
                pixels4x4_l2_sse2::<false>(dst.as_mut_ptr().add(doff), src1.as_ptr().add(s1off), src2.as_ptr().add(s2off), stride as isize)
            }
        }
        return;
    }
    pixels4x4_l2_scalar(dst, doff, src1, s1off, src2, s2off, stride, avg);
}

/// `ff_avg_pixels4_mmxext`: 4 rows of `pavgb(src, dst)`, 4 bytes each.
pub fn avg_pixels4(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, stride: usize) {
    validate_range(src, soff, stride, 0, 3, 0, 3);
    validate_dst(dst, doff, stride, 4, 4);
    #[cfg(target_arch = "x86_64")]
    if sse2_ok() {
        // SAFETY: validated above; SSE2 is available.
        unsafe { avg_pixels4_sse2(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), stride as isize) };
        return;
    }
    for y in 0..4 {
        for x in 0..4 {
            let d = doff + y * stride + x;
            let s = src[soff + y * stride + x];
            dst[d] = pavgb(s, dst[d]);
        }
    }
}

/// The asm's transposed vertical first pass (`hv1`), producing the temp
/// consumed by [`pixels_l2_shift5`].
pub fn hv_vertical_first(
    src: &[u8],
    soff: usize,
    ss: usize,
    tmp: &mut [i16],
    toff: usize,
    ts: usize,
    h: usize,
    w: usize,
) {
    if h == 0 || w == 0 {
        return;
    }
    validate_range(src, soff, ss, -2, h as isize + 2, -2, w as isize + 2);
    assert!(tmp.len() >= toff + h * ts, "h264qpel: hv temp too small");
    hv_vertical_first_scalar(src, soff, ss, tmp, toff, ts, h, w);
}
