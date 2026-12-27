//! RV40 decoder DSP — `libavcodec/x86/rv40dsp.asm`,
//! `libavcodec/x86/rv34dsp.asm` (the RV34 IDCT helpers are out of scope
//! here; the RV40 chroma MC lives in `libavcodec/x86/h264_chromamc.asm`)
//! and the C reference `libavcodec/rv40dsp.c` (FFmpeg release/9.1).
//!
//! # Kernels
//!
//! | C reference (`rv40dsp.c`) | x86 asm | Rust |
//! |---|---|---|
//! | `RV40_LOWPASS(put_/avg_, ...)` `rv40_qpel{8,16}_{h,v}_lowpass` | `ff_{put,avg}_rv40_qpel_{h,v}_{sse2,ssse3}` | `*_qpel{8,16}_{h,v}_lowpass*` |
//! | `RV40_MC(...)` `rv40_qpel{8,16}_mc{10,30,01,11,21,31,12,22,32,03,13,23}` | `ff_{put,avg}_rv40_qpel{8,16}_mc{...}_{sse2,ssse3}` | `put/avg_rv40_qpel{8,16}_mc*` |
//! | `put/avg_rv40_qpel{8,16}_mc33` (`PIXOP2` `pixels{8,16}_xy2_8_c`) | `ff_{put,avg}_pixels{8,16}_xy2_{sse2,ssse3}` | `put/avg_rv40_qpel{8,16}_mc33`, `put/avg_pixels{8,16}_xy2` |
//! | `RV40_CHROMA_MC` `rv40_chroma_mc{4,8}` | `ff_rv40_{put,avg}_chroma_mc{4,8}_ssse3` (in `h264_chromamc.asm`) | `put/avg_rv40_chroma_mc{4,8}` |
//! | `RV40_WEIGHT_FUNC` `rv40_weight_func_{rnd,nornd}_{8,16}` | `ff_rv40_weight_func_{rnd,nornd}_{8,16}_{sse2,ssse3}` | `rv40_weight_func_*` |
//! | `rv40_{h,v}_{weak,strong}_loop_filter`, `rv40_{h,v}_loop_filter_strength` | C only (no x86 asm upstream) | `rv40_{h,v}_*` |
//!
//! The C reference is the bit-exact oracle for every kernel.  The SIMD
//! paths reproduce the C integer expressions exactly; where the upstream
//! asm uses a different (but provably equivalent) formulation the
//! equivalence is noted below.
//!
//! # Buffer contract
//!
//! Following the crate convention (see `vc1dsp_mc`, `h263_loopfilter`),
//! every kernel takes the whole plane (`dst`/`src`) plus a byte offset of
//! the block inside it (`dst_off`/`src_off`) and a stride.  All
//! loads/stores are unaligned.  `debug_assert!`s validate the documented
//! read/write windows in debug builds; release builds trust the caller
//! (same as the C raw-pointer API).
//!
//! # Documented limits
//!
//! * **Weight functions**: the upstream SSE2/SSSE3 asm uses signed 16-bit
//!   multiplies (`pmulhw`/`pmaddubsw`) and a saturating `packuswb`, which
//!   match the C `(unsigned)w * s` expression (truncating `u8` store) only
//!   when the weighted sum never exceeds 255: `rnd` requires
//!   `w1, w2 >= 0 && w1 + w2 <= 16384` (the decoder's FP0.14 range, where
//!   `mv_weight1 + mv_weight2 = 16384`), `nornd` requires
//!   `w1, w2 >= 0 && w1 + w2 <= 32` (the decoder's 5-bit prescaled range,
//!   `mv_weight >> 9`).  The scalar path is total for every `i32` weight
//!   (it uses the exact C `u32` wrapping arithmetic and truncating store).
//!   Out-of-range weights therefore diverge between scalar and SIMD (the
//!   SIMD saturates where C truncates); the differential tests compare the
//!   dispatched path only inside the documented ranges and the scalar path
//!   everywhere.
//! * **Strong loop filter dither index**: the C reads
//!   `rv40_dither_l[dmode + i]` / `rv40_dither_r[dmode + i]` for `i` in
//!   `0..4` from 16-byte tables.  The decoder passes `dmode` in `0..=15`
//!   (`dither = j ? i + j : i * 4` in `rv40.c`), so `dmode > 12` makes the
//!   C read up to 3 bytes past the table (undefined behaviour upstream).
//!   This port wraps the index modulo 16 to stay total; for every
//!   in-bounds index (`dmode <= 12`) it is bit-identical to C.
//! * **Loop filters**: the SIMD paths process the four filtered
//!   rows/columns in four lanes and therefore require the C's sequential
//!   read-modify-write to have no cross-iteration dependency:
//!   `|stride| >= 4` for the horizontal filters, `|stride| >= 5` for
//!   `rv40_v_weak_loop_filter`, `|stride| >= 7` for
//!   `rv40_v_strong_loop_filter` (iteration `i` writes row/column window
//!   `W`, iteration `j` reads window `R`, and `i*S + W` must not intersect
//!   `j*S + R` for any `i != j` in `0..4`).  The strength kernels are
//!   read-only and safe for any stride.  The scalar paths are literal C
//!   transcriptions and handle every stride.  The decoder always uses
//!   `stride >= 8`.
//! * **Two-pass qpel MC** (`mc11`..`mc23`): the C reads `src - 2*stride`
//!   (two rows above the block) and rows up to `src + (SIZE+2)*stride + 10`;
//!   `src_off` must be at least `2*stride + 2` and the source plane must
//!   cover the full window.
//! * **xy2**: the C reads one row past the `h` output rows (row `h`) and
//!   the second 4-pixel group; `src` must cover `h*stride + 9` bytes
//!   (8-wide) / `h*stride + 17` (16-wide) from `src_off`, `dst` the
//!   matching output window.  `h == 0` writes nothing.  The SSE2 path
//!   requires **even** `h`: for odd `h` the C `PIXOP2` writes a
//!   per-4-column "staircase" (row 0 columns 0..4, row 1 all columns,
//!   row 2 columns 4..8) that the row-pair SIMD does not reproduce, so
//!   odd `h` falls back to the literal scalar transcription.  The decoder
//!   only ever calls `mc33`/`xy2` with `h` in {8, 16}.
//! * **Chroma MC**: `x`, `y` in `0..=7` (the decoder only produces even
//!   values `0,2,4,6`).  The SIMD path evaluates the uniform 2-D bilinear
//!   formula even when `D == 0` (the C takes a 1-D shortcut); the results
//!   are provably identical, the SIMD simply reads one extra column.
//!
//! # Traps
//!
//! * The lowpass result is **clipped** to `[0,255]` (`cm[]` / `packuswb`)
//!   before the `avg` rounding — it is not a wrapping store.
//! * `avg` lowpass/chroma/xy2 use the per-byte rounded average
//!   `(a + b + 1) >> 1` (`pavgb`); C `rnd_avg32` is the carry-free
//!   `(a|b) - (((a^b) & 0xFEFEFEFE) >> 1)` which is exactly `pavgb` per
//!   byte.
//! * The qpel coefficient sets are fixed: position 1 = `(52,20,shift 6)`,
//!   position 2 = `(20,20,shift 5)`, position 3 = `(20,52,shift 6)`.  The
//!   SSE2 asm encodes position 2 doubled (`(2,-10,40,40)`, shift 6) to
//!   reuse the shift-6 path; this port uses the C parameters directly.
//! * The xy2 C bit-trick (`l0/h0` split) is provably `(r0[i] + r0[i+1] +
//!   r1[i] + r1[i+1] + 2) >> 2`; the scalar oracle transcribes the bit-trick
//!   literally and the SIMD uses the simple form (differential-tested).
//! * `rv40_weak_loop_filter`'s `t *= 4` and the `>> 3` / `>> 1` shifts are
//!   arithmetic (C `int`); the `CLIP_SYMM` clips are symmetric.
//! * The strong filter's `p1`/`q1` use the **new** `p0`/`q0`, and the
//!   `!chroma` tail uses the **new** `p0/p1/q0/q1` — a sequential
//!   dependency the SIMD reproduces per lane.
//! * `rv40_loop_filter_strength` writes `*p1`/`*q1` even when it returns 0
//!   and short-circuits before the second sum loop when `!edge`.

use crate::dispatch::{has_avx2, has_sse2};

// ---------------------------------------------------------------- constants

/// `ff_rv40_bias[4][4]` (`libavcodec/rv40dsp.c`): chroma MC rounding bias
/// indexed by `[y >> 1][x >> 1]`.
pub const RV40_BIAS: [[i32; 4]; 4] = [
    [0, 16, 32, 16],
    [32, 28, 32, 28],
    [0, 32, 16, 32],
    [32, 28, 32, 28],
];

/// `rv40_dither_l[16]`: strong loop filter left/top dither values.
pub const RV40_DITHER_L: [u8; 16] = [
    0x40, 0x50, 0x20, 0x60, 0x30, 0x50, 0x40, 0x30, 0x50, 0x40, 0x50, 0x30, 0x60, 0x20, 0x50,
    0x40,
];

/// `rv40_dither_r[16]`: strong loop filter right/bottom dither values.
pub const RV40_DITHER_R: [u8; 16] = [
    0x40, 0x30, 0x60, 0x20, 0x50, 0x30, 0x30, 0x40, 0x40, 0x40, 0x50, 0x30, 0x20, 0x60, 0x30,
    0x40,
];

// ---------------------------------------------------------------- helpers

/// `av_clip_uint8` / `cm[]` (`ff_crop_tab + MAX_NEG_CROP`).
#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `CLIP_SYMM(a, b)` = `av_clip(a, -b, b)`.
#[inline]
fn clip_symm(a: i32, b: i32) -> i32 {
    a.clamp(-b, b)
}

/// `FFABS`.
#[inline]
fn abs_i32(v: i32) -> i32 {
    v.abs()
}

/// Unaligned `u32` read (C `AV_RN32`).
///
/// # Safety
///
/// The caller must guarantee `off + 4 <= buf.len()`.
#[inline]
unsafe fn rd32(buf: &[u8], off: usize) -> u32 {
    // SAFETY: caller-guaranteed bounds; `read_unaligned` matches `AV_RN32`.
    unsafe { (buf.as_ptr().add(off) as *const u32).read_unaligned() }
}

/// Unaligned `u32` write.
///
/// # Safety
///
/// The caller must guarantee `off + 4 <= buf.len()`.
#[inline]
unsafe fn wr32(buf: &mut [u8], off: usize, v: u32) {
    // SAFETY: caller-guaranteed bounds; `write_unaligned` matches the C
    // `*((uint32_t *) block) = ...` store.
    unsafe {
        (buf.as_mut_ptr().add(off) as *mut u32).write_unaligned(v);
    }
}

// ---------------------------------------------------------------- scalar lowpass

/// Scalar `put/avg rv40_qpel8_h_lowpass` (C `RV40_LOWPASS` horizontal).
///
/// `dst[0]` is the first output pixel of the first row; `src[0]` is the
/// pixel at offset `-2` of the first input row (i.e. the caller passes
/// `src_off` pointing two bytes past the start of the readable window).
/// Reads `src[src_off + y*src_stride - 2 .. + 11]` per row.
#[allow(clippy::too_many_arguments)]
fn qpel8_h_lowpass_scalar_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    debug_assert!(shift >= 1 && shift <= 16);
    debug_assert!(src_off >= 2);
    for y in 0..h {
        let d = dst_off + y * dst_stride;
        let s = src_off + y * src_stride;
        for x in 0..8 {
            let v = (src[s - 2 + x] as i32
                + src[s + 3 + x] as i32
                - 5 * (src[s - 1 + x] as i32 + src[s + 2 + x] as i32)
                + src[s + x] as i32 * c1
                + src[s + 1 + x] as i32 * c2
                + (1 << (shift - 1)))
                >> shift;
            let v = clip_u8(v) as i32;
            if avg {
                let a = dst[d + x] as i32;
                dst[d + x] = ((a + v + 1) >> 1) as u8;
            } else {
                dst[d + x] = v as u8;
            }
        }
    }
}

/// Scalar `put/avg rv40_qpel8_v_lowpass` (C `RV40_LOWPASS` vertical).
///
/// Output row `k` reads input rows `k-2 ..= k+3`; `src[0]` is the first
/// pixel of input row 0.
#[allow(clippy::too_many_arguments)]
fn qpel8_v_lowpass_scalar_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    debug_assert!(shift >= 1 && shift <= 16);
    for y in 0..h {
        let d = dst_off + y * dst_stride;
        let s = src_off + y * src_stride;
        for x in 0..8 {
            let v = (src[s - 2 * src_stride + x] as i32
                + src[s + 3 * src_stride + x] as i32
                - 5 * (src[s - src_stride + x] as i32 + src[s + 2 * src_stride + x] as i32)
                + src[s + x] as i32 * c1
                + src[s + src_stride + x] as i32 * c2
                + (1 << (shift - 1)))
                >> shift;
            let v = clip_u8(v) as i32;
            if avg {
                let a = dst[d + x] as i32;
                dst[d + x] = ((a + v + 1) >> 1) as u8;
            } else {
                dst[d + x] = v as u8;
            }
        }
    }
}

/// `put_rv40_qpel8_h_lowpass` (C reference), 8x`h`.
#[allow(clippy::too_many_arguments)]
pub fn put_rv40_qpel8_h_lowpass_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    qpel8_h_lowpass_scalar_impl(false, dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `avg_rv40_qpel8_h_lowpass` (C reference), 8x`h`.
#[allow(clippy::too_many_arguments)]
pub fn avg_rv40_qpel8_h_lowpass_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    qpel8_h_lowpass_scalar_impl(true, dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `put_rv40_qpel8_v_lowpass` (C reference), 8x`h`.
#[allow(clippy::too_many_arguments)]
pub fn put_rv40_qpel8_v_lowpass_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    qpel8_v_lowpass_scalar_impl(false, dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `avg_rv40_qpel8_v_lowpass` (C reference), 8x`h`.
#[allow(clippy::too_many_arguments)]
pub fn avg_rv40_qpel8_v_lowpass_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    qpel8_v_lowpass_scalar_impl(true, dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `put_rv40_qpel16_h_lowpass` (C reference): two 8-wide calls, then the
/// second half of the rows (exactly the C `rv40_qpel16_h_lowpass`).
#[allow(clippy::too_many_arguments)]
pub fn put_rv40_qpel16_h_lowpass_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    qpel8_h_lowpass_scalar_impl(false, dst, dst_off, dst_stride, src, src_off, src_stride, 8.min(h), c1, c2, shift);
    qpel8_h_lowpass_scalar_impl(false, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, 8.min(h), c1, c2, shift);
    if h > 8 {
        let rem = h - 8;
        qpel8_h_lowpass_scalar_impl(false, dst, dst_off + 8 * dst_stride, dst_stride, src, src_off + 8 * src_stride, src_stride, rem, c1, c2, shift);
        qpel8_h_lowpass_scalar_impl(false, dst, dst_off + 8 * dst_stride + 8, dst_stride, src, src_off + 8 * src_stride + 8, src_stride, rem, c1, c2, shift);
    }
}

/// `avg_rv40_qpel16_h_lowpass` (C reference).
#[allow(clippy::too_many_arguments)]
pub fn avg_rv40_qpel16_h_lowpass_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    qpel8_h_lowpass_scalar_impl(true, dst, dst_off, dst_stride, src, src_off, src_stride, 8.min(h), c1, c2, shift);
    qpel8_h_lowpass_scalar_impl(true, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, 8.min(h), c1, c2, shift);
    if h > 8 {
        let rem = h - 8;
        qpel8_h_lowpass_scalar_impl(true, dst, dst_off + 8 * dst_stride, dst_stride, src, src_off + 8 * src_stride, src_stride, rem, c1, c2, shift);
        qpel8_h_lowpass_scalar_impl(true, dst, dst_off + 8 * dst_stride + 8, dst_stride, src, src_off + 8 * src_stride + 8, src_stride, rem, c1, c2, shift);
    }
}

/// `put_rv40_qpel16_v_lowpass` (C reference): two 8-wide column calls for
/// the first 8 rows, then the second half of the rows.
#[allow(clippy::too_many_arguments)]
pub fn put_rv40_qpel16_v_lowpass_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    qpel8_v_lowpass_scalar_impl(false, dst, dst_off, dst_stride, src, src_off, src_stride, 8.min(h), c1, c2, shift);
    qpel8_v_lowpass_scalar_impl(false, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, 8.min(h), c1, c2, shift);
    if h > 8 {
        let rem = h - 8;
        qpel8_v_lowpass_scalar_impl(false, dst, dst_off + 8 * dst_stride, dst_stride, src, src_off + 8 * src_stride, src_stride, rem, c1, c2, shift);
        qpel8_v_lowpass_scalar_impl(false, dst, dst_off + 8 * dst_stride + 8, dst_stride, src, src_off + 8 * src_stride + 8, src_stride, rem, c1, c2, shift);
    }
}

/// `avg_rv40_qpel16_v_lowpass` (C reference).
#[allow(clippy::too_many_arguments)]
pub fn avg_rv40_qpel16_v_lowpass_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    qpel8_v_lowpass_scalar_impl(true, dst, dst_off, dst_stride, src, src_off, src_stride, 8.min(h), c1, c2, shift);
    qpel8_v_lowpass_scalar_impl(true, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, 8.min(h), c1, c2, shift);
    if h > 8 {
        let rem = h - 8;
        qpel8_v_lowpass_scalar_impl(true, dst, dst_off + 8 * dst_stride, dst_stride, src, src_off + 8 * src_stride, src_stride, rem, c1, c2, shift);
        qpel8_v_lowpass_scalar_impl(true, dst, dst_off + 8 * dst_stride + 8, dst_stride, src, src_off + 8 * src_stride + 8, src_stride, rem, c1, c2, shift);
    }
}

// ---------------------------------------------------------------- scalar xy2

/// Scalar `put_pixels8_xy2_8_c` (C `PIXOP2`), literal transcription of the
/// `l0/h0` bit-trick.  `h == 0` writes nothing.
pub fn put_pixels8_xy2_scalar(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize) {
    if h == 0 {
        return;
    }
    debug_assert!(src.len() >= src_off + (h + 1) * stride + 9);
    debug_assert!(dst.len() >= dst_off + (h + 1) * stride + 8);
    let ls = stride as i64;
    let mut p = src_off as i64;
    let mut b = dst_off as i64;
    for _j in 0..2 {
        // SAFETY: the debug_assert window covers every read below.
        let a = unsafe { rd32(src, p as usize) };
        // SAFETY: same window.
        let bb = unsafe { rd32(src, (p + 1) as usize) };
        let mut l0 = (a & 0x03030303) + (bb & 0x03030303) + 0x02020202;
        let mut h0 = ((a & 0xFCFCFCFC) >> 2) + ((bb & 0xFCFCFCFC) >> 2);
        p += ls;
        let mut i = 0;
        while i < h {
            // SAFETY: window covers rows 0..=h plus the +1 column overlap.
            let a = unsafe { rd32(src, p as usize) };
            // SAFETY: same.
            let bb = unsafe { rd32(src, (p + 1) as usize) };
            let l1 = (a & 0x03030303) + (bb & 0x03030303);
            let h1 = ((a & 0xFCFCFCFC) >> 2) + ((bb & 0xFCFCFCFC) >> 2);
            // SAFETY: window covers the destination rows.
            unsafe { wr32(dst, b as usize, h0 + h1 + (((l0 + l1) >> 2) & 0x0F0F0F0F)) };
            p += ls;
            b += ls;
            // SAFETY: window covers rows 0..=h.
            let a = unsafe { rd32(src, p as usize) };
            // SAFETY: same.
            let bb = unsafe { rd32(src, (p + 1) as usize) };
            l0 = (a & 0x03030303) + (bb & 0x03030303) + 0x02020202;
            h0 = ((a & 0xFCFCFCFC) >> 2) + ((bb & 0xFCFCFCFC) >> 2);
            // SAFETY: window covers the destination rows.
            unsafe { wr32(dst, b as usize, h0 + h1 + (((l0 + l1) >> 2) & 0x0F0F0F0F)) };
            p += ls;
            b += ls;
            i += 2;
        }
        p += 4 - ls * (h as i64 + 1);
        b += 4 - ls * h as i64;
    }
}

/// Scalar `avg_pixels8_xy2_8_c` (C `PIXOP2` with `rnd_avg32`).
pub fn avg_pixels8_xy2_scalar(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize) {
    if h == 0 {
        return;
    }
    debug_assert!(src.len() >= src_off + (h + 1) * stride + 9);
    debug_assert!(dst.len() >= dst_off + (h + 1) * stride + 8);
    let ls = stride as i64;
    let mut p = src_off as i64;
    let mut b = dst_off as i64;
    for _j in 0..2 {
        // SAFETY: window covers the reads.
        let a = unsafe { rd32(src, p as usize) };
        // SAFETY: same.
        let bb = unsafe { rd32(src, (p + 1) as usize) };
        let mut l0 = (a & 0x03030303) + (bb & 0x03030303) + 0x02020202;
        let mut h0 = ((a & 0xFCFCFCFC) >> 2) + ((bb & 0xFCFCFCFC) >> 2);
        p += ls;
        let mut i = 0;
        while i < h {
            // SAFETY: window covers the reads.
            let a = unsafe { rd32(src, p as usize) };
            // SAFETY: same.
            let bb = unsafe { rd32(src, (p + 1) as usize) };
            let l1 = (a & 0x03030303) + (bb & 0x03030303);
            let h1 = ((a & 0xFCFCFCFC) >> 2) + ((bb & 0xFCFCFCFC) >> 2);
            let v = h0 + h1 + (((l0 + l1) >> 2) & 0x0F0F0F0F);
            // SAFETY: window covers the destination; `rnd_avg32` is the
            // carry-free per-byte rounded average.
            unsafe {
                let old = rd32(dst, b as usize);
                wr32(dst, b as usize, rnd_avg32(old, v));
            }
            p += ls;
            b += ls;
            // SAFETY: window covers the reads.
            let a = unsafe { rd32(src, p as usize) };
            // SAFETY: same.
            let bb = unsafe { rd32(src, (p + 1) as usize) };
            l0 = (a & 0x03030303) + (bb & 0x03030303) + 0x02020202;
            h0 = ((a & 0xFCFCFCFC) >> 2) + ((bb & 0xFCFCFCFC) >> 2);
            let v = h0 + h1 + (((l0 + l1) >> 2) & 0x0F0F0F0F);
            // SAFETY: window covers the destination.
            unsafe {
                let old = rd32(dst, b as usize);
                wr32(dst, b as usize, rnd_avg32(old, v));
            }
            p += ls;
            b += ls;
            i += 2;
        }
        p += 4 - ls * (h as i64 + 1);
        b += 4 - ls * h as i64;
    }
}

/// C `rnd_avg32(a, b)` = `(a | b) - (((a ^ b) & 0xFEFEFEFE) >> 1)` —
/// the carry-free per-byte rounded average `(a + b + 1) >> 1`.
#[inline]
fn rnd_avg32(a: u32, b: u32) -> u32 {
    (a | b) - (((a ^ b) & 0xFEFE_FEFE) >> 1)
}

/// Scalar `put_pixels16_xy2_8_c` (`CALL_2X_PIXELS`): two 8-wide calls.
pub fn put_pixels16_xy2_scalar(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize) {
    put_pixels8_xy2_scalar(dst, dst_off, stride, src, src_off, h);
    put_pixels8_xy2_scalar(dst, dst_off + 8, stride, src, src_off + 8, h);
}

/// Scalar `avg_pixels16_xy2_8_c`.
pub fn avg_pixels16_xy2_scalar(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize) {
    avg_pixels8_xy2_scalar(dst, dst_off, stride, src, src_off, h);
    avg_pixels8_xy2_scalar(dst, dst_off + 8, stride, src, src_off + 8, h);
}

// ---------------------------------------------------------------- scalar chroma

/// Scalar `put/avg rv40_chroma_mc{4,8}_c` (C `RV40_CHROMA_MC`), literal
/// transcription including the `D == 0` 1-D shortcut.
#[allow(clippy::too_many_arguments)]
fn chroma_mc_scalar_impl(
    avg: bool,
    w: usize,
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
    h: usize,
    x: i32,
    y: i32,
) {
    debug_assert!(w == 4 || w == 8);
    debug_assert!((0..8).contains(&x) && (0..8).contains(&y));
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    let bias = RV40_BIAS[(y >> 1) as usize][(x >> 1) as usize];
    let op = |sum: i32, old: u8| -> u8 {
        if avg {
            (((old as i32) + (sum >> 6) + 1) >> 1) as u8
        } else {
            (sum >> 6) as u8
        }
    };
    if d != 0 {
        for row in 0..h {
            let dd = dst_off + row * stride;
            let ss = src_off + row * stride;
            for i in 0..w {
                let sum = a * src[ss + i] as i32
                    + b * src[ss + 1 + i] as i32
                    + c * src[ss + stride + i] as i32
                    + d * src[ss + stride + 1 + i] as i32
                    + bias;
                dst[dd + i] = op(sum, dst[dd + i]);
            }
        }
    } else {
        let e = b + c;
        let step = if c != 0 { stride } else { 1 };
        for row in 0..h {
            let dd = dst_off + row * stride;
            let ss = src_off + row * stride;
            for i in 0..w {
                let sum = a * src[ss + i] as i32 + e * src[ss + step + i] as i32 + bias;
                dst[dd + i] = op(sum, dst[dd + i]);
            }
        }
    }
}

/// `put_rv40_chroma_mc4_c` (C reference).
pub fn put_rv40_chroma_mc4_scalar(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize, x: i32, y: i32) {
    chroma_mc_scalar_impl(false, 4, dst, dst_off, stride, src, src_off, h, x, y)
}

/// `avg_rv40_chroma_mc4_c` (C reference).
pub fn avg_rv40_chroma_mc4_scalar(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize, x: i32, y: i32) {
    chroma_mc_scalar_impl(true, 4, dst, dst_off, stride, src, src_off, h, x, y)
}

/// `put_rv40_chroma_mc8_c` (C reference).
pub fn put_rv40_chroma_mc8_scalar(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize, x: i32, y: i32) {
    chroma_mc_scalar_impl(false, 8, dst, dst_off, stride, src, src_off, h, x, y)
}

/// `avg_rv40_chroma_mc8_c` (C reference).
pub fn avg_rv40_chroma_mc8_scalar(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize, x: i32, y: i32) {
    chroma_mc_scalar_impl(true, 8, dst, dst_off, stride, src, src_off, h, x, y)
}

// ---------------------------------------------------------------- scalar weight

/// Scalar `rv40_weight_func_rnd_16` (C reference, exact `u32` arithmetic).
pub fn rv40_weight_func_rnd_16_scalar(dst: &mut [u8], dst_off: usize, src1: &[u8], src1_off: usize, src2: &[u8], src2_off: usize, w1: i32, w2: i32, stride: usize) {
    weight_scalar_impl(true, 16, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride)
}

/// Scalar `rv40_weight_func_rnd_8`.
pub fn rv40_weight_func_rnd_8_scalar(dst: &mut [u8], dst_off: usize, src1: &[u8], src1_off: usize, src2: &[u8], src2_off: usize, w1: i32, w2: i32, stride: usize) {
    weight_scalar_impl(true, 8, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride)
}

/// Scalar `rv40_weight_func_nornd_16`.
pub fn rv40_weight_func_nornd_16_scalar(dst: &mut [u8], dst_off: usize, src1: &[u8], src1_off: usize, src2: &[u8], src2_off: usize, w1: i32, w2: i32, stride: usize) {
    weight_scalar_impl(false, 16, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride)
}

/// Scalar `rv40_weight_func_nornd_8`.
pub fn rv40_weight_func_nornd_8_scalar(dst: &mut [u8], dst_off: usize, src1: &[u8], src1_off: usize, src2: &[u8], src2_off: usize, w1: i32, w2: i32, stride: usize) {
    weight_scalar_impl(false, 8, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride)
}

#[allow(clippy::too_many_arguments)]
fn weight_scalar_impl(
    rnd: bool,
    size: usize,
    dst: &mut [u8],
    dst_off: usize,
    src1: &[u8],
    src1_off: usize,
    src2: &[u8],
    src2_off: usize,
    w1: i32,
    w2: i32,
    stride: usize,
) {
    for j in 0..size {
        let d = dst_off + j * stride;
        let s1 = src1_off + j * stride;
        let s2 = src2_off + j * stride;
        for i in 0..size {
            let v = if rnd {
                (((w2 as u32).wrapping_mul(src1[s1 + i] as u32) >> 9)
                    + ((w1 as u32).wrapping_mul(src2[s2 + i] as u32) >> 9)
                    + 0x10)
                    >> 5
            } else {
                (w2 as u32)
                    .wrapping_mul(src1[s1 + i] as u32)
                    .wrapping_add((w1 as u32).wrapping_mul(src2[s2 + i] as u32))
                    .wrapping_add(0x10)
                    >> 5
            };
            dst[d + i] = v as u8;
        }
    }
}

// ---------------------------------------------------------------- scalar mc

/// Coefficient set for qpel position `p` (1, 2 or 3); `(0,0,0)` means "no
/// filter on this axis".
#[inline]
fn qpel_coeffs(p: u8) -> (i32, i32, u32) {
    match p {
        1 => (52, 20, 6),
        2 => (20, 20, 5),
        3 => (20, 52, 6),
        _ => (0, 0, 0),
    }
}

/// Scalar `RV40_MC` macro: the 12 two-pass/axial qpel MC kernels.
#[allow(clippy::too_many_arguments)]
fn rv40_mc_scalar_impl<const SIZE: usize>(
    avg: bool,
    ph: u8,
    pv: u8,
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
) {
    let (h_c1, h_c2, h_shift) = qpel_coeffs(ph);
    let (v_c1, v_c2, v_shift) = qpel_coeffs(pv);
    debug_assert!(SIZE == 8 || SIZE == 16);
    if SIZE == 8 {
        // C `rv40_qpel8_*_lowpass(dst, src, stride, stride, 8, ...)`: a
        // single 8-wide call (no column/row split).
        if ph == 0 {
            qpel8_v_lowpass_scalar_impl(
                avg, dst, dst_off, stride, src, src_off, stride, 8, v_c1, v_c2, v_shift,
            );
        } else if pv == 0 {
            qpel8_h_lowpass_scalar_impl(
                avg, dst, dst_off, stride, src, src_off, stride, 8, h_c1, h_c2, h_shift,
            );
        } else {
            // `uint8_t full[8 * 13]`; put_h_lowpass(full, src - 2*stride, 8,
            // stride, 13, ...); v_lowpass(dst, full + 16, stride, 8, 8, ...).
            let mut full = [0u8; 8 * 13];
            debug_assert!(src_off >= 2 * stride + 2);
            qpel8_h_lowpass_scalar_impl(
                false, &mut full, 0, 8, src, src_off - 2 * stride, stride, 13, h_c1, h_c2, h_shift,
            );
            qpel8_v_lowpass_scalar_impl(
                avg, dst, dst_off, stride, &full, 16, 8, 8, v_c1, v_c2, v_shift,
            );
        }
    } else {
        // SIZE == 16: the C 16-wide wrappers process the first 8 rows/
        // columns and then the remainder.
        let first = 8.min(SIZE);
        let rem = SIZE - first;
        if ph == 0 {
            // OPNAME rv40_qpel16_v_lowpass(dst, src, stride, stride, 16, ...).
            qpel8_v_lowpass_scalar_impl(
                avg, dst, dst_off, stride, src, src_off, stride, first, v_c1, v_c2, v_shift,
            );
            qpel8_v_lowpass_scalar_impl(
                avg, dst, dst_off + 8, stride, src, src_off + 8, stride, first, v_c1, v_c2, v_shift,
            );
            if rem != 0 {
                qpel8_v_lowpass_scalar_impl(
                    avg, dst, dst_off + 8 * stride, stride, src, src_off + 8 * stride, stride, rem, v_c1, v_c2, v_shift,
                );
                qpel8_v_lowpass_scalar_impl(
                    avg, dst, dst_off + 8 * stride + 8, stride, src, src_off + 8 * stride + 8, stride, rem, v_c1, v_c2, v_shift,
                );
            }
        } else if pv == 0 {
            // OPNAME rv40_qpel16_h_lowpass(dst, src, stride, stride, 16, ...).
            qpel8_h_lowpass_scalar_impl(
                avg, dst, dst_off, stride, src, src_off, stride, first, h_c1, h_c2, h_shift,
            );
            qpel8_h_lowpass_scalar_impl(
                avg, dst, dst_off + 8, stride, src, src_off + 8, stride, first, h_c1, h_c2, h_shift,
            );
            if rem != 0 {
                qpel8_h_lowpass_scalar_impl(
                    avg, dst, dst_off + 8 * stride, stride, src, src_off + 8 * stride, stride, rem, h_c1, h_c2, h_shift,
                );
                qpel8_h_lowpass_scalar_impl(
                    avg, dst, dst_off + 8 * stride + 8, stride, src, src_off + 8 * stride + 8, stride, rem, h_c1, h_c2, h_shift,
                );
            }
        } else {
            // Two-pass: put_rv40_qpel16_h_lowpass(full, src - 2*stride, 16,
            // stride, 21, ...) then v_lowpass(dst, full + 32, stride, 16, 16, ...).
            // C: `uint8_t full[16 * 21]` (336 bytes).
            let mut full = [0u8; 16 * 21];
            debug_assert!(src_off >= 2 * stride + 2);
            let h_off = src_off - 2 * stride;
            let hrows = 21;
            let hfirst = 8.min(hrows);
            let hrem = hrows - hfirst;
            qpel8_h_lowpass_scalar_impl(
                false, &mut full, 0, 16, src, h_off, stride, hfirst, h_c1, h_c2, h_shift,
            );
            qpel8_h_lowpass_scalar_impl(
                false, &mut full, 8, 16, src, h_off + 8, stride, hfirst, h_c1, h_c2, h_shift,
            );
            if hrem != 0 {
                qpel8_h_lowpass_scalar_impl(
                    false, &mut full, 8 * 16, 16, src, h_off + 8 * stride, stride, hrem, h_c1, h_c2, h_shift,
                );
                qpel8_h_lowpass_scalar_impl(
                    false, &mut full, 8 * 16 + 8, 16, src, h_off + 8 * stride + 8, stride, hrem, h_c1, h_c2, h_shift,
                );
            }
            let mid = 32;
            qpel8_v_lowpass_scalar_impl(
                avg, dst, dst_off, stride, &full, mid, 16, first, v_c1, v_c2, v_shift,
            );
            qpel8_v_lowpass_scalar_impl(
                avg, dst, dst_off + 8, stride, &full, mid + 8, 16, first, v_c1, v_c2, v_shift,
            );
            if rem != 0 {
                qpel8_v_lowpass_scalar_impl(
                    avg, dst, dst_off + 8 * stride, stride, &full, mid + 8 * 16, 16, rem, v_c1, v_c2, v_shift,
                );
                qpel8_v_lowpass_scalar_impl(
                    avg, dst, dst_off + 8 * stride + 8, stride, &full, mid + 8 * 16 + 8, 16, rem, v_c1, v_c2, v_shift,
                );
            }
        }
    }
}

// ---------------------------------------------------------------- scalar loop filters

/// Scalar `rv40_weak_loop_filter` (C reference), `step`/`stride` as in C.
///
/// `buf[src]` is the filter position; the four iterations walk `src +
/// i*stride`.  Reads/writes columns `src + i*stride - 3 .. + 2`.
#[allow(clippy::too_many_arguments)]
fn weak_loop_filter_scalar_impl(
    buf: &mut [u8],
    src: isize,
    step: isize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    let both = filter_p1 != 0 && filter_q1 != 0;
    for i in 0..4 {
        let p = src + i * stride;
        let s2 = p - 2 * step;
        let s1 = p - step;
        let s0 = p;
        let q1 = p + step;
        let q2 = p + 2 * step;
        let p3 = p - 3 * step;
        let diff_p1p0 = buf[s2 as usize] as i32 - buf[s1 as usize] as i32;
        let diff_q1q0 = buf[q1 as usize] as i32 - buf[s0 as usize] as i32;
        let diff_p1p2 = buf[s2 as usize] as i32 - buf[p3 as usize] as i32;
        let diff_q1q2 = buf[q1 as usize] as i32 - buf[q2 as usize] as i32;

        let mut t = buf[s0 as usize] as i32 - buf[s1 as usize] as i32;
        if t == 0 {
            continue;
        }

        let u = (alpha * abs_i32(t)) >> 7;
        if u > 3 - i32::from(both) {
            continue;
        }

        t *= 1 << 2;
        if both {
            t += buf[s2 as usize] as i32 - buf[q1 as usize] as i32;
        }

        let diff = clip_symm((t + 4) >> 3, lim_p0q0);
        buf[s1 as usize] = clip_u8(buf[s1 as usize] as i32 + diff);
        buf[s0 as usize] = clip_u8(buf[s0 as usize] as i32 - diff);

        if filter_p1 != 0 && abs_i32(diff_p1p2) <= beta {
            let t2 = (diff_p1p0 + diff_p1p2 - diff) >> 1;
            buf[s2 as usize] = clip_u8(buf[s2 as usize] as i32 - clip_symm(t2, lim_p1));
        }

        if filter_q1 != 0 && abs_i32(diff_q1q2) <= beta {
            let t2 = (diff_q1q0 + diff_q1q2 + diff) >> 1;
            buf[q1 as usize] = clip_u8(buf[q1 as usize] as i32 - clip_symm(t2, lim_q1));
        }
    }
}

/// Scalar `rv40_strong_loop_filter` (C reference).
#[allow(clippy::too_many_arguments)]
fn strong_loop_filter_scalar_impl(
    buf: &mut [u8],
    src: isize,
    step: isize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    for i in 0..4 {
        let p = src + i * stride;
        let s4 = p - 4 * step;
        let s3 = p - 3 * step;
        let s2 = p - 2 * step;
        let s1 = p - step;
        let s0 = p;
        let q1 = p + step;
        let q2 = p + 2 * step;
        let q3 = p + 3 * step;

        let t = buf[s0 as usize] as i32 - buf[s1 as usize] as i32;
        if t == 0 {
            continue;
        }

        let sflag = (alpha * abs_i32(t)) >> 7;
        if sflag > 1 {
            continue;
        }

        let dl = RV40_DITHER_L[((dmode + i as i32) & 15) as usize] as i32;
        let dr = RV40_DITHER_R[((dmode + i as i32) & 15) as usize] as i32;

        let mut p0 = (25 * buf[s3 as usize] as i32
            + 26 * buf[s2 as usize] as i32
            + 26 * buf[s1 as usize] as i32
            + 26 * buf[s0 as usize] as i32
            + 25 * buf[q1 as usize] as i32
            + dl)
            >> 7;
        let mut q0 = (25 * buf[s2 as usize] as i32
            + 26 * buf[s1 as usize] as i32
            + 26 * buf[s0 as usize] as i32
            + 26 * buf[q1 as usize] as i32
            + 25 * buf[q2 as usize] as i32
            + dr)
            >> 7;

        if sflag != 0 {
            p0 = p0.clamp(buf[s1 as usize] as i32 - lims, buf[s1 as usize] as i32 + lims);
            q0 = q0.clamp(buf[s0 as usize] as i32 - lims, buf[s0 as usize] as i32 + lims);
        }

        let mut p1 = (25 * buf[s4 as usize] as i32
            + 26 * buf[s3 as usize] as i32
            + 26 * buf[s2 as usize] as i32
            + 26 * p0
            + 25 * buf[s0 as usize] as i32
            + dl)
            >> 7;
        let mut q1v = (25 * buf[s1 as usize] as i32
            + 26 * q0
            + 26 * buf[q1 as usize] as i32
            + 26 * buf[q2 as usize] as i32
            + 25 * buf[q3 as usize] as i32
            + dr)
            >> 7;

        if sflag != 0 {
            p1 = p1.clamp(buf[s2 as usize] as i32 - lims, buf[s2 as usize] as i32 + lims);
            q1v = q1v.clamp(buf[q1 as usize] as i32 - lims, buf[q1 as usize] as i32 + lims);
        }

        buf[s2 as usize] = p1 as u8;
        buf[s1 as usize] = p0 as u8;
        buf[s0 as usize] = q0 as u8;
        buf[q1 as usize] = q1v as u8;

        if chroma == 0 {
            buf[s3 as usize] = ((25 * buf[s1 as usize] as i32
                + 26 * buf[s2 as usize] as i32
                + 51 * buf[s3 as usize] as i32
                + 26 * buf[s4 as usize] as i32
                + 64)
                >> 7) as u8;
            buf[q2 as usize] = ((25 * buf[s0 as usize] as i32
                + 26 * buf[q1 as usize] as i32
                + 51 * buf[q2 as usize] as i32
                + 26 * buf[q3 as usize] as i32
                + 64)
                >> 7) as u8;
        }
    }
}

/// Scalar `rv40_loop_filter_strength` (C reference).
#[allow(clippy::too_many_arguments)]
fn loop_filter_strength_scalar_impl(
    buf: &[u8],
    src: isize,
    step: isize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    let mut sum_p1p0 = 0i32;
    let mut sum_q1q0 = 0i32;
    let mut sum_p1p2 = 0i32;
    let mut sum_q1q2 = 0i32;

    for i in 0..4 {
        let p = src + i * stride;
        sum_p1p0 += buf[(p - 2 * step) as usize] as i32 - buf[(p - step) as usize] as i32;
        sum_q1q0 += buf[(p + step) as usize] as i32 - buf[p as usize] as i32;
    }

    *p1 = i32::from(abs_i32(sum_p1p0) < (beta << 2));
    *q1 = i32::from(abs_i32(sum_q1q0) < (beta << 2));

    if *p1 == 0 && *q1 == 0 {
        return 0;
    }

    if edge == 0 {
        return 0;
    }

    for i in 0..4 {
        let p = src + i * stride;
        sum_p1p2 += buf[(p - 2 * step) as usize] as i32 - buf[(p - 3 * step) as usize] as i32;
        sum_q1q2 += buf[(p + step) as usize] as i32 - buf[(p + 2 * step) as usize] as i32;
    }

    let strong0 = *p1 != 0 && abs_i32(sum_p1p2) < beta2;
    let strong1 = *q1 != 0 && abs_i32(sum_q1q2) < beta2;
    i32::from(strong0 && strong1)
}

/// `rv40_h_weak_loop_filter_c` (C reference): `step = stride`, `stride = 1`.
#[allow(clippy::too_many_arguments)]
pub fn rv40_h_weak_loop_filter_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    weak_loop_filter_scalar_impl(
        buf, src as isize, stride, 1, filter_p1, filter_q1, alpha, beta, lim_p0q0, lim_q1, lim_p1,
    )
}

/// `rv40_v_weak_loop_filter_c` (C reference): `step = 1`, `stride = stride`.
#[allow(clippy::too_many_arguments)]
pub fn rv40_v_weak_loop_filter_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    weak_loop_filter_scalar_impl(
        buf, src as isize, 1, stride, filter_p1, filter_q1, alpha, beta, lim_p0q0, lim_q1, lim_p1,
    )
}

/// `rv40_h_strong_loop_filter_c` (C reference).
pub fn rv40_h_strong_loop_filter_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    strong_loop_filter_scalar_impl(buf, src as isize, stride, 1, alpha, lims, dmode, chroma)
}

/// `rv40_v_strong_loop_filter_c` (C reference).
pub fn rv40_v_strong_loop_filter_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    strong_loop_filter_scalar_impl(buf, src as isize, 1, stride, alpha, lims, dmode, chroma)
}

/// `rv40_h_loop_filter_strength_c` (C reference).
pub fn rv40_h_loop_filter_strength_scalar(
    buf: &[u8],
    src: usize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    loop_filter_strength_scalar_impl(buf, src as isize, stride, 1, beta, beta2, edge, p1, q1)
}

/// `rv40_v_loop_filter_strength_c` (C reference).
pub fn rv40_v_loop_filter_strength_scalar(
    buf: &[u8],
    src: usize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    loop_filter_strength_scalar_impl(buf, src as isize, 1, stride, beta, beta2, edge, p1, q1)
}

// ---------------------------------------------------------------- SIMD qpel

/// Map a `(c1, c2, shift)` triple to the qpel coefficient position
/// (1/2/3); `None` for any other triple (scalar-only).
#[inline]
fn qpel_pos(c1: i32, c2: i32, shift: u32) -> Option<u8> {
    match (c1, c2, shift) {
        (52, 20, 6) => Some(1),
        (20, 20, 5) => Some(2),
        (20, 52, 6) => Some(3),
        _ => None,
    }
}

/// SSE2 8-wide horizontal 6-tap qpel lowpass (`ff_put/avg_rv40_qpel_h_sse2`).
///
/// `pos` selects the coefficient set (1/2/3).  The upstream SSE2 asm
/// encodes position 2 doubled with shift 6; this kernel uses the C
/// parameters directly (provably identical).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn qpel_h_sse2(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    height: usize,
    pos: u8,
    avg: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2 and the documented window: six 8-byte
    // loads per row at `src_off + y*src_stride - 2 .. + 11` and 8 writable
    // bytes at `dst_off + y*dst_stride`.
    unsafe {
        let (c1, c2, shift) = qpel_coeffs(pos);
        let zero = _mm_setzero_si128();
        let vc1 = _mm_set1_epi16(c1 as i16);
        let vc2 = _mm_set1_epi16(c2 as i16);
        let vm5 = _mm_set1_epi16(-5);
        let vrnd = _mm_set1_epi16(1i16 << (shift - 1));
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        for y in 0..height {
            let row = src_off + y * src_stride;
            // SAFETY: window covers row-2 ..= row+10.
            let v_m2 = _mm_loadl_epi64(s.add(row - 2) as *const __m128i);
            let v_m1 = _mm_loadl_epi64(s.add(row - 1) as *const __m128i);
            let v_0 = _mm_loadl_epi64(s.add(row) as *const __m128i);
            let v_1 = _mm_loadl_epi64(s.add(row + 1) as *const __m128i);
            let v_2 = _mm_loadl_epi64(s.add(row + 2) as *const __m128i);
            let v_3 = _mm_loadl_epi64(s.add(row + 3) as *const __m128i);
            let w_m2 = _mm_unpacklo_epi8(v_m2, zero);
            let w_m1 = _mm_unpacklo_epi8(v_m1, zero);
            let w_0 = _mm_unpacklo_epi8(v_0, zero);
            let w_1 = _mm_unpacklo_epi8(v_1, zero);
            let w_2 = _mm_unpacklo_epi8(v_2, zero);
            let w_3 = _mm_unpacklo_epi8(v_3, zero);
            let sum = _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(w_m2, w_3),
                    _mm_mullo_epi16(_mm_add_epi16(w_m1, w_2), vm5),
                ),
                _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(w_0, vc1), _mm_mullo_epi16(w_1, vc2)),
                    vrnd,
                ),
            );
            // SAFETY: `shift` is 5 or 6 (from `qpel_coeffs`).
            let r = if shift == 5 {
                _mm_srai_epi16(sum, 5)
            } else {
                _mm_srai_epi16(sum, 6)
            };
            let packed = _mm_packus_epi16(r, r);
            let out = d.add(dst_off + y * dst_stride);
            // SAFETY: 8 writable bytes at `out`.
            if avg {
                let old = _mm_loadl_epi64(out as *const __m128i);
                _mm_storel_epi64(out as *mut __m128i, _mm_avg_epu8(packed, old));
            } else {
                _mm_storel_epi64(out as *mut __m128i, packed);
            }
        }
    }
}

/// SSE2 8-wide vertical 6-tap qpel lowpass (`ff_put/avg_rv40_qpel_v_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn qpel_v_sse2(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    height: usize,
    pos: u8,
    avg: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2 and the documented window: six 8-byte
    // loads per output row at rows `y-2 ..= y+3` and 8 writable bytes.
    unsafe {
        let (c1, c2, shift) = qpel_coeffs(pos);
        let zero = _mm_setzero_si128();
        let vc1 = _mm_set1_epi16(c1 as i16);
        let vc2 = _mm_set1_epi16(c2 as i16);
        let vm5 = _mm_set1_epi16(-5);
        let vrnd = _mm_set1_epi16(1i16 << (shift - 1));
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        for y in 0..height {
            let row = src_off + y * src_stride;
            // SAFETY: window covers rows y-2 ..= y+3 (8 bytes each).
            let v_m2 = _mm_loadl_epi64(s.add(row - 2 * src_stride) as *const __m128i);
            let v_m1 = _mm_loadl_epi64(s.add(row - src_stride) as *const __m128i);
            let v_0 = _mm_loadl_epi64(s.add(row) as *const __m128i);
            let v_1 = _mm_loadl_epi64(s.add(row + src_stride) as *const __m128i);
            let v_2 = _mm_loadl_epi64(s.add(row + 2 * src_stride) as *const __m128i);
            let v_3 = _mm_loadl_epi64(s.add(row + 3 * src_stride) as *const __m128i);
            let w_m2 = _mm_unpacklo_epi8(v_m2, zero);
            let w_m1 = _mm_unpacklo_epi8(v_m1, zero);
            let w_0 = _mm_unpacklo_epi8(v_0, zero);
            let w_1 = _mm_unpacklo_epi8(v_1, zero);
            let w_2 = _mm_unpacklo_epi8(v_2, zero);
            let w_3 = _mm_unpacklo_epi8(v_3, zero);
            let sum = _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(w_m2, w_3),
                    _mm_mullo_epi16(_mm_add_epi16(w_m1, w_2), vm5),
                ),
                _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(w_0, vc1), _mm_mullo_epi16(w_1, vc2)),
                    vrnd,
                ),
            );
            // SAFETY: `shift` is 5 or 6.
            let r = if shift == 5 {
                _mm_srai_epi16(sum, 5)
            } else {
                _mm_srai_epi16(sum, 6)
            };
            let packed = _mm_packus_epi16(r, r);
            let out = d.add(dst_off + y * dst_stride);
            // SAFETY: 8 writable bytes at `out`.
            if avg {
                let old = _mm_loadl_epi64(out as *const __m128i);
                _mm_storel_epi64(out as *mut __m128i, _mm_avg_epu8(packed, old));
            } else {
                _mm_storel_epi64(out as *mut __m128i, packed);
            }
        }
    }
}

/// AVX2 16-wide horizontal 6-tap qpel lowpass (natural 16-pixel extension
/// of the SSE2 kernel; the upstream asm stays 8-wide).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn qpel_h_avx2(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    height: usize,
    pos: u8,
    avg: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and the documented window: six 16-byte
    // loads per row at `src_off + y*src_stride - 2 .. + 18` and 16
    // writable bytes at `dst_off + y*dst_stride`.
    unsafe {
        let (c1, c2, shift) = qpel_coeffs(pos);
        let vc1 = _mm256_set1_epi16(c1 as i16);
        let vc2 = _mm256_set1_epi16(c2 as i16);
        let vm5 = _mm256_set1_epi16(-5);
        let vrnd = _mm256_set1_epi16(1i16 << (shift - 1));
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        for y in 0..height {
            let row = src_off + y * src_stride;
            // SAFETY: window covers row-2 ..= row+18.
            let v_m2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row - 2) as *const __m128i));
            let v_m1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row - 1) as *const __m128i));
            let v_0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row) as *const __m128i));
            let v_1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row + 1) as *const __m128i));
            let v_2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row + 2) as *const __m128i));
            let v_3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row + 3) as *const __m128i));
            let sum = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(v_m2, v_3),
                    _mm256_mullo_epi16(_mm256_add_epi16(v_m1, v_2), vm5),
                ),
                _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_mullo_epi16(v_0, vc1), _mm256_mullo_epi16(v_1, vc2)),
                    vrnd,
                ),
            );
            // SAFETY: `shift` is 5 or 6.
            let r = if shift == 5 {
                _mm256_srai_epi16(sum, 5)
            } else {
                _mm256_srai_epi16(sum, 6)
            };
            let packed = _mm256_packus_epi16(r, r);
            let lo = _mm256_castsi256_si128(packed);
            let hi = _mm256_extracti128_si256::<1>(packed);
            let out16 = _mm_unpacklo_epi64(lo, hi);
            let out = d.add(dst_off + y * dst_stride);
            // SAFETY: 16 writable bytes at `out`.
            if avg {
                let old = _mm_loadu_si128(out as *const __m128i);
                _mm_storeu_si128(out as *mut __m128i, _mm_avg_epu8(out16, old));
            } else {
                _mm_storeu_si128(out as *mut __m128i, out16);
            }
        }
    }
}

/// AVX2 16-wide vertical 6-tap qpel lowpass.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn qpel_v_avx2(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    height: usize,
    pos: u8,
    avg: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and the documented window: six 16-byte
    // loads per output row at rows `y-2 ..= y+3` and 16 writable bytes.
    unsafe {
        let (c1, c2, shift) = qpel_coeffs(pos);
        let vc1 = _mm256_set1_epi16(c1 as i16);
        let vc2 = _mm256_set1_epi16(c2 as i16);
        let vm5 = _mm256_set1_epi16(-5);
        let vrnd = _mm256_set1_epi16(1i16 << (shift - 1));
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        for y in 0..height {
            let row = src_off + y * src_stride;
            // SAFETY: window covers rows y-2 ..= y+3 (16 bytes each).
            let v_m2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row - 2 * src_stride) as *const __m128i));
            let v_m1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row - src_stride) as *const __m128i));
            let v_0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row) as *const __m128i));
            let v_1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row + src_stride) as *const __m128i));
            let v_2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row + 2 * src_stride) as *const __m128i));
            let v_3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(row + 3 * src_stride) as *const __m128i));
            let sum = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(v_m2, v_3),
                    _mm256_mullo_epi16(_mm256_add_epi16(v_m1, v_2), vm5),
                ),
                _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_mullo_epi16(v_0, vc1), _mm256_mullo_epi16(v_1, vc2)),
                    vrnd,
                ),
            );
            // SAFETY: `shift` is 5 or 6.
            let r = if shift == 5 {
                _mm256_srai_epi16(sum, 5)
            } else {
                _mm256_srai_epi16(sum, 6)
            };
            let packed = _mm256_packus_epi16(r, r);
            let lo = _mm256_castsi256_si128(packed);
            let hi = _mm256_extracti128_si256::<1>(packed);
            let out16 = _mm_unpacklo_epi64(lo, hi);
            let out = d.add(dst_off + y * dst_stride);
            // SAFETY: 16 writable bytes at `out`.
            if avg {
                let old = _mm_loadu_si128(out as *const __m128i);
                _mm_storeu_si128(out as *mut __m128i, _mm_avg_epu8(out16, old));
            } else {
                _mm_storeu_si128(out as *mut __m128i, out16);
            }
        }
    }
}

// ---------------------------------------------------------------- SIMD xy2

/// Load the `(a, b)` = `(row, row + 1)` `u32`-lane pairs for `W` pixels.
///
/// # Safety
///
/// The caller guarantees the documented read window at `p`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn xy2_load<const W: usize>(p: *const u8) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: caller-guaranteed window; unaligned loads.
    unsafe {
        if W == 16 {
            (
                _mm_loadu_si128(p as *const __m128i),
                _mm_loadu_si128(p.add(1) as *const __m128i),
            )
        } else {
            (
                _mm_loadl_epi64(p as *const __m128i),
                _mm_loadl_epi64(p.add(1) as *const __m128i),
            )
        }
    }
}

/// Store `W` pixels of `v` at `dptr`, optionally `rnd_avg32`-averaged into
/// the destination.
///
/// # Safety
///
/// The caller guarantees `W` writable bytes at `dptr`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn xy2_store<const W: usize>(
    dptr: *mut u8,
    v: core::arch::x86_64::__m128i,
    avg: bool,
    mfe: core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller-guaranteed window; unaligned loads/stores.
    unsafe {
        let r = if avg {
            let old = if W == 16 {
                _mm_loadu_si128(dptr as *const __m128i)
            } else {
                _mm_loadl_epi64(dptr as *const __m128i)
            };
            // C rnd_avg32: (a | b) - (((a ^ b) & 0xFEFEFEFE) >> 1)
            _mm_sub_epi32(
                _mm_or_si128(old, v),
                _mm_srli_epi32(_mm_and_si128(_mm_xor_si128(old, v), mfe), 1),
            )
        } else {
            v
        };
        if W == 16 {
            _mm_storeu_si128(dptr as *mut __m128i, r);
        } else {
            _mm_storel_epi64(dptr as *mut __m128i, r);
        }
    }
}

/// SSE2 `put/avg_pixels{8,16}_xy2` — the C `PIXOP2` bit-trick evaluated in
/// four `u32` lanes (literal transcription, no algebraic shortcut).
///
/// `W` is 8 or 16 pixels.  Processes two output rows per iteration exactly
/// like the C (including the one-past-the-end row read and the odd-`h`
/// extra row write).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn xy2_sse2<const W: usize>(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
    h: usize,
    avg: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, `W` in {8,16}, the documented
    // read/write window, and that `h >= 1`.
    unsafe {
        let m03 = _mm_set1_epi32(0x0303_0303);
        let mfc = _mm_set1_epi32(i32::from_le_bytes([0xFC; 4]));
        let m0f = _mm_set1_epi32(0x0F0F_0F0F);
        let mfe = _mm_set1_epi32(i32::from_le_bytes([0xFE; 4]));
        let bias = _mm_set1_epi32(0x0202_0202);
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        let ls = stride;
        // SAFETY: window covers row 0 and row 0 + 1.
        let (a, b) = xy2_load::<W>(s.add(src_off));
        let mut l0 = _mm_add_epi32(_mm_add_epi32(_mm_and_si128(a, m03), _mm_and_si128(b, m03)), bias);
        let mut h0 = _mm_add_epi32(
            _mm_srli_epi32(_mm_and_si128(a, mfc), 2),
            _mm_srli_epi32(_mm_and_si128(b, mfc), 2),
        );
        let mut p = src_off + ls;
        let mut bb = dst_off;
        let mut i = 0usize;
        while i < h {
            // SAFETY: window covers rows i+1 and i+2.
            let (a, b) = xy2_load::<W>(s.add(p));
            let l1 = _mm_add_epi32(_mm_and_si128(a, m03), _mm_and_si128(b, m03));
            let h1 = _mm_add_epi32(
                _mm_srli_epi32(_mm_and_si128(a, mfc), 2),
                _mm_srli_epi32(_mm_and_si128(b, mfc), 2),
            );
            let v = _mm_add_epi32(
                _mm_add_epi32(h0, h1),
                _mm_and_si128(_mm_srli_epi32(_mm_add_epi32(l0, l1), 2), m0f),
            );
            // SAFETY: window covers the destination row.
            xy2_store::<W>(d.add(bb), v, avg, mfe);
            p += ls;
            bb += ls;
            // SAFETY: window covers rows i+2 and i+3.
            let (a, b) = xy2_load::<W>(s.add(p));
            l0 = _mm_add_epi32(_mm_add_epi32(_mm_and_si128(a, m03), _mm_and_si128(b, m03)), bias);
            h0 = _mm_add_epi32(
                _mm_srli_epi32(_mm_and_si128(a, mfc), 2),
                _mm_srli_epi32(_mm_and_si128(b, mfc), 2),
            );
            let v = _mm_add_epi32(
                _mm_add_epi32(h0, h1),
                _mm_and_si128(_mm_srli_epi32(_mm_add_epi32(l0, l1), 2), m0f),
            );
            // SAFETY: window covers the destination row.
            xy2_store::<W>(d.add(bb), v, avg, mfe);
            p += ls;
            bb += ls;
            i += 2;
        }
    }
}

// ---------------------------------------------------------------- SIMD chroma

/// SSE2 `put/avg_rv40_chroma_mc{4,8}` — the uniform 2-D bilinear formula
/// (provably identical to the C `D == 0` 1-D shortcut; reads one extra
/// column when `D == 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn chroma_sse2<const W: usize>(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
    h: usize,
    x: i32,
    y: i32,
    avg: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, `W` in {4,8}, `x`/`y` in 0..=7 and
    // the documented window (src covers W+1 bytes per row and the row
    // below; dst covers W bytes per row).
    unsafe {
        let a = (8 - x) * (8 - y);
        let b = x * (8 - y);
        let c = (8 - x) * y;
        let d = x * y;
        let bias = RV40_BIAS[(y >> 1) as usize][(x >> 1) as usize];
        let va = _mm_set1_epi16(a as i16);
        let vb = _mm_set1_epi16(b as i16);
        let vc = _mm_set1_epi16(c as i16);
        let vd = _mm_set1_epi16(d as i16);
        let vbias = _mm_set1_epi16(bias as i16);
        let zero = _mm_setzero_si128();
        let s = src.as_ptr();
        let dp = dst.as_mut_ptr();
        for row in 0..h {
            let ss = src_off + row * stride;
            // SAFETY: window covers ss ..= ss+W and ss+stride ..= ss+stride+W.
            let (v0, v1, v2, v3) = if W == 8 {
                (
                    _mm_unpacklo_epi8(_mm_loadl_epi64(s.add(ss) as *const __m128i), zero),
                    _mm_unpacklo_epi8(_mm_loadl_epi64(s.add(ss + 1) as *const __m128i), zero),
                    _mm_unpacklo_epi8(_mm_loadl_epi64(s.add(ss + stride) as *const __m128i), zero),
                    _mm_unpacklo_epi8(_mm_loadl_epi64(s.add(ss + stride + 1) as *const __m128i), zero),
                )
            } else {
                (
                    _mm_unpacklo_epi8(_mm_cvtsi32_si128((s.add(ss) as *const i32).read_unaligned()), zero),
                    _mm_unpacklo_epi8(_mm_cvtsi32_si128((s.add(ss + 1) as *const i32).read_unaligned()), zero),
                    _mm_unpacklo_epi8(_mm_cvtsi32_si128((s.add(ss + stride) as *const i32).read_unaligned()), zero),
                    _mm_unpacklo_epi8(_mm_cvtsi32_si128((s.add(ss + stride + 1) as *const i32).read_unaligned()), zero),
                )
            };
            let sum = _mm_add_epi16(
                _mm_add_epi16(_mm_mullo_epi16(v0, va), _mm_mullo_epi16(v1, vb)),
                _mm_add_epi16(_mm_mullo_epi16(v2, vc), _mm_mullo_epi16(v3, vd)),
            );
            let sum = _mm_add_epi16(sum, vbias);
            let r = _mm_srli_epi16(sum, 6);
            let packed = _mm_packus_epi16(r, r);
            let out = dp.add(dst_off + row * stride);
            // SAFETY: W writable bytes at `out`.
            if avg {
                let old = if W == 8 {
                    _mm_loadl_epi64(out as *const __m128i)
                } else {
                    _mm_cvtsi32_si128((out as *const i32).read_unaligned())
                };
                let r = _mm_avg_epu8(packed, old);
                if W == 8 {
                    _mm_storel_epi64(out as *mut __m128i, r);
                } else {
                    _mm_storeu_si32(out as *mut u8, r);
                }
            } else if W == 8 {
                _mm_storel_epi64(out as *mut __m128i, packed);
            } else {
                _mm_storeu_si32(out as *mut u8, packed);
            }
        }
    }
}

// ---------------------------------------------------------------- SIMD weight

/// One 8-lane weight computation (SSE2, `a`/`b` are `u16`-widened bytes).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn weight_lanes_sse2(
    rnd: bool,
    a: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
    vw1: core::arch::x86_64::__m128i,
    vw2: core::arch::x86_64::__m128i,
    vrnd: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic.
    if rnd {
        // (s*128*w) >> 16 == (s*w) >> 9 for non-negative w <= 32767
        let p1 = _mm_mulhi_epi16(_mm_slli_epi16(a, 7), vw2);
        let p2 = _mm_mulhi_epi16(_mm_slli_epi16(b, 7), vw1);
        let sum = _mm_add_epi16(p1, p2);
        _mm_srli_epi16(_mm_add_epi16(sum, vrnd), 5)
    } else {
        // non-negative w <= 127: products fit int16
        let p1 = _mm_mullo_epi16(a, vw2);
        let p2 = _mm_mullo_epi16(b, vw1);
        let sum = _mm_add_epi16(_mm_add_epi16(p1, p2), vrnd);
        _mm_srli_epi16(sum, 5)
    }
}

/// SSE2 `rv40_weight_func_{rnd,nornd}_{8,16}`.  Valid for the documented
/// weight ranges (see module docs).  `SIZE == 16` processes both 8-byte
/// halves (`unpacklo` + `unpackhi`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn weight_sse2<const SIZE: usize>(
    rnd: bool,
    dst: &mut [u8],
    dst_off: usize,
    src1: &[u8],
    src1_off: usize,
    src2: &[u8],
    src2_off: usize,
    w1: i32,
    w2: i32,
    stride: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, `SIZE` in {8,16}, the documented
    // weight ranges and the `SIZE`x`SIZE` read/write window.
    unsafe {
        let zero = _mm_setzero_si128();
        let vw1 = _mm_set1_epi16(w1 as i16);
        let vw2 = _mm_set1_epi16(w2 as i16);
        let vrnd = _mm_set1_epi16(16);
        let s1 = src1.as_ptr();
        let s2 = src2.as_ptr();
        let d = dst.as_mut_ptr();
        for j in 0..SIZE {
            let row = j * stride;
            let out = d.add(dst_off + row);
            // SAFETY: window covers SIZE bytes at each of the three rows.
            if SIZE == 16 {
                let la = _mm_loadu_si128(s1.add(src1_off + row) as *const __m128i);
                let lb = _mm_loadu_si128(s2.add(src2_off + row) as *const __m128i);
                let r_lo = weight_lanes_sse2(rnd, _mm_unpacklo_epi8(la, zero), _mm_unpacklo_epi8(lb, zero), vw1, vw2, vrnd);
                let r_hi = weight_lanes_sse2(rnd, _mm_unpackhi_epi8(la, zero), _mm_unpackhi_epi8(lb, zero), vw1, vw2, vrnd);
                let packed = _mm_packus_epi16(r_lo, r_hi);
                // SAFETY: 16 writable bytes at `out`.
                _mm_storeu_si128(out as *mut __m128i, packed);
            } else {
                let la = _mm_loadl_epi64(s1.add(src1_off + row) as *const __m128i);
                let lb = _mm_loadl_epi64(s2.add(src2_off + row) as *const __m128i);
                let r = weight_lanes_sse2(rnd, _mm_unpacklo_epi8(la, zero), _mm_unpacklo_epi8(lb, zero), vw1, vw2, vrnd);
                let packed = _mm_packus_epi16(r, r);
                // SAFETY: 8 writable bytes at `out`.
                _mm_storel_epi64(out as *mut __m128i, packed);
            }
        }
    }
}

/// AVX2 16-wide `rv40_weight_func_{rnd,nornd}_16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weight_avx2(
    rnd: bool,
    dst: &mut [u8],
    dst_off: usize,
    src1: &[u8],
    src1_off: usize,
    src2: &[u8],
    src2_off: usize,
    w1: i32,
    w2: i32,
    stride: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, the documented weight ranges and the
    // 16x16 read/write window.
    unsafe {
        let vw1 = _mm256_set1_epi16(w1 as i16);
        let vw2 = _mm256_set1_epi16(w2 as i16);
        let vrnd = _mm256_set1_epi16(16);
        let s1 = src1.as_ptr();
        let s2 = src2.as_ptr();
        let d = dst.as_mut_ptr();
        for j in 0..16 {
            let row = j * stride;
            // SAFETY: window covers 16 bytes at each of the three rows.
            let a = _mm256_cvtepu8_epi16(_mm_loadu_si128(s1.add(src1_off + row) as *const __m128i));
            let b = _mm256_cvtepu8_epi16(_mm_loadu_si128(s2.add(src2_off + row) as *const __m128i));
            let r = if rnd {
                let p1 = _mm256_mulhi_epi16(_mm256_slli_epi16(a, 7), vw2);
                let p2 = _mm256_mulhi_epi16(_mm256_slli_epi16(b, 7), vw1);
                let sum = _mm256_add_epi16(p1, p2);
                // pmulhrsw 1024 == (sum + 16) >> 5
                _mm256_mulhrs_epi16(sum, _mm256_set1_epi16(1024))
            } else {
                let p1 = _mm256_mullo_epi16(a, vw2);
                let p2 = _mm256_mullo_epi16(b, vw1);
                let sum = _mm256_add_epi16(_mm256_add_epi16(p1, p2), vrnd);
                _mm256_srli_epi16(sum, 5)
            };
            let packed = _mm256_packus_epi16(r, r);
            let lo = _mm256_castsi256_si128(packed);
            let hi = _mm256_extracti128_si256::<1>(packed);
            let out16 = _mm_unpacklo_epi64(lo, hi);
            // SAFETY: 16 writable bytes.
            _mm_storeu_si128(d.add(dst_off + row) as *mut __m128i, out16);
        }
    }
}

// ---------------------------------------------------------------- SIMD loop filters

/// Load 4 bytes at `p + off` and widen to four `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load4_i32(p: *const u8, off: isize) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 4 readable bytes at `p + off`.
    unsafe {
        let v = _mm_cvtsi32_si128((p.wrapping_offset(off) as *const i32).read_unaligned());
        let z = _mm_setzero_si128();
        _mm_unpacklo_epi16(_mm_unpacklo_epi8(v, z), z)
    }
}

/// Load 4 bytes from each of 4 rows (`p + i*stride`) and return the 4x4
/// byte transpose: role `k` = column `k` across the four rows, widened to
/// four `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn transpose4_roles(
    p: *const u8,
    stride: isize,
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 4 readable bytes at each of the 4 rows.
    unsafe {
        let a0 = _mm_cvtsi32_si128((p as *const i32).read_unaligned());
        let a1 = _mm_cvtsi32_si128((p.wrapping_offset(stride) as *const i32).read_unaligned());
        let a2 = _mm_cvtsi32_si128((p.wrapping_offset(2 * stride) as *const i32).read_unaligned());
        let a3 = _mm_cvtsi32_si128((p.wrapping_offset(3 * stride) as *const i32).read_unaligned());
        let t0 = _mm_unpacklo_epi8(a0, a1);
        let t1 = _mm_unpacklo_epi8(a2, a3);
        let t = _mm_unpacklo_epi16(t0, t1);
        let z = _mm_setzero_si128();
        [
            _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(t, 0x00), z), z),
            _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(t, 0x55), z), z),
            _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(t, 0xAA), z), z),
            _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(t, 0xFF), z), z),
        ]
    }
}

/// Store four 4-lane role vectors (one column across the 4 rows each) as
/// the four rows of 4 bytes at `p + i*stride` (inverse transpose).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn store4_roles(p: *mut u8, stride: isize, r: [core::arch::x86_64::__m128i; 4]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 4 writable bytes at each of the 4 rows.
    unsafe {
        let p01 = _mm_packs_epi32(r[0], r[1]);
        let p23 = _mm_packs_epi32(r[2], r[3]);
        let bytes = _mm_packus_epi16(p01, p23);
        let c0 = _mm_shuffle_epi32(bytes, 0x00);
        let c1 = _mm_shuffle_epi32(bytes, 0x55);
        let c2 = _mm_shuffle_epi32(bytes, 0xAA);
        let c3 = _mm_shuffle_epi32(bytes, 0xFF);
        let t0 = _mm_unpacklo_epi8(c0, c1);
        let t1 = _mm_unpacklo_epi8(c2, c3);
        let rows = _mm_unpacklo_epi16(t0, t1);
        _mm_storeu_si32(p as *mut u8, rows);
        _mm_storeu_si32(p.wrapping_offset(stride) as *mut u8, _mm_shuffle_epi32(rows, 0x55));
        _mm_storeu_si32(p.wrapping_offset(2 * stride) as *mut u8, _mm_shuffle_epi32(rows, 0xAA));
        _mm_storeu_si32(p.wrapping_offset(3 * stride) as *mut u8, _mm_shuffle_epi32(rows, 0xFF));
    }
}

/// `|v|` in four `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn abs32(v: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic (no memory access).
    let z = _mm_setzero_si128();
    let sign = _mm_cmpgt_epi32(z, v);
    _mm_sub_epi32(_mm_xor_si128(v, sign), sign)
}

/// Per-lane blend: `mask ? new : old` (mask lanes are all-ones/all-zeros).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn blend32(
    mask: core::arch::x86_64::__m128i,
    new: core::arch::x86_64::__m128i,
    old: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic (no memory access).
    _mm_or_si128(_mm_and_si128(mask, new), _mm_andnot_si128(mask, old))
}

/// Clip four `i32` lanes to `[0,255]`, returned as four `i32` lanes (the
/// i16 saturation only kicks in where the u8 clamp would return 0/255
/// anyway).  Callers either store the low 4 bytes or re-pack the lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn clip_u8_32(v: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic (no memory access).
    let z = _mm_setzero_si128();
    let v16 = _mm_packs_epi32(v, v);
    let v16 = _mm_max_epi16(v16, z);
    let v16 = _mm_min_epi16(v16, _mm_set1_epi16(255));
    _mm_unpacklo_epi16(v16, z)
}

/// Clamp four `i32` lanes to `[lo, hi]` (SSE2 compare/blend, exact).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn clamp32(
    v: core::arch::x86_64::__m128i,
    lo: core::arch::x86_64::__m128i,
    hi: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic (no memory access); `blend32` is a
    // same-target-feature helper.
    unsafe {
        let v = blend32(_mm_cmpgt_epi32(v, lo), v, lo);
        blend32(_mm_cmpgt_epi32(hi, v), v, hi)
    }
}

/// Horizontal sum of four `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn hsum32(v: core::arch::x86_64::__m128i) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic (no memory access).
    let t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    let t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
    _mm_cvtsi128_si32(t)
}

/// Shared per-lane body of `rv40_weak_loop_filter` (four lanes = the four
/// C iterations).  Returns the four updated role vectors
/// `[p2, p1, p0, q1]` (already blended with the originals for inactive
/// lanes).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn weak_lanes(
    p3: core::arch::x86_64::__m128i,
    p2: core::arch::x86_64::__m128i,
    p1: core::arch::x86_64::__m128i,
    p0: core::arch::x86_64::__m128i,
    q1: core::arch::x86_64::__m128i,
    q2: core::arch::x86_64::__m128i,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic.
    unsafe {
        let z = _mm_setzero_si128();
        let both = filter_p1 != 0 && filter_q1 != 0;
        let diff_p1p0 = _mm_sub_epi32(p2, p1);
        let diff_q1q0 = _mm_sub_epi32(q1, p0);
        let diff_p1p2 = _mm_sub_epi32(p2, p3);
        let diff_q1q2 = _mm_sub_epi32(q1, q2);

        let t = _mm_sub_epi32(p0, p1);
        let t_zero = _mm_cmpeq_epi32(t, z);
        let u = _mm_srai_epi32(_mm_mullo_epi32(_mm_set1_epi32(alpha), abs32(t)), 7);
        let threshold = _mm_set1_epi32(3 - i32::from(both));
        let skip = _mm_or_si128(t_zero, _mm_cmpgt_epi32(u, threshold));

        let mut t4 = _mm_slli_epi32(t, 2);
        if both {
            t4 = _mm_add_epi32(t4, _mm_sub_epi32(p2, q1));
        }
        let diff = clamp32(
            _mm_srai_epi32(_mm_add_epi32(t4, _mm_set1_epi32(4)), 3),
            _mm_set1_epi32(-lim_p0q0),
            _mm_set1_epi32(lim_p0q0),
        );
        let p1_new = clip_u8_32(_mm_add_epi32(p1, diff));
        let p0_new = clip_u8_32(_mm_sub_epi32(p0, diff));

        let t2 = _mm_srai_epi32(
            _mm_sub_epi32(_mm_add_epi32(diff_p1p0, diff_p1p2), diff),
            1,
        );
        let p2_new = clip_u8_32(_mm_sub_epi32(
            p2,
            clamp32(t2, _mm_set1_epi32(-lim_p1), _mm_set1_epi32(lim_p1)),
        ));
        let t3 = _mm_srai_epi32(
            _mm_add_epi32(_mm_add_epi32(diff_q1q0, diff_q1q2), diff),
            1,
        );
        let q1_new = clip_u8_32(_mm_sub_epi32(
            q1,
            clamp32(t3, _mm_set1_epi32(-lim_q1), _mm_set1_epi32(lim_q1)),
        ));

        let active = _mm_andnot_si128(skip, _mm_set1_epi32(-1));
        // `|x| <= beta` == `beta > |x| || beta == |x|` (C uses `<=`).
        let vb = _mm_set1_epi32(beta);
        let a_p1p2 = abs32(diff_p1p2);
        let le_p1p2 = _mm_or_si128(_mm_cmpgt_epi32(vb, a_p1p2), _mm_cmpeq_epi32(a_p1p2, vb));
        let a_q1q2 = abs32(diff_q1q2);
        let le_q1q2 = _mm_or_si128(_mm_cmpgt_epi32(vb, a_q1q2), _mm_cmpeq_epi32(a_q1q2, vb));
        // filter_p1 != 0 && |diff_p1p2| <= beta
        let p2_mask = _mm_andnot_si128(
            _mm_cmpeq_epi32(_mm_set1_epi32(filter_p1), _mm_set1_epi32(0)),
            _mm_and_si128(active, le_p1p2),
        );
        let p2_out = blend32(p2_mask, p2_new, p2);
        let q1_mask = _mm_andnot_si128(
            _mm_cmpeq_epi32(_mm_set1_epi32(filter_q1), _mm_set1_epi32(0)),
            _mm_and_si128(active, le_q1q2),
        );
        let q1_out = blend32(q1_mask, q1_new, q1);
        let p1_out = blend32(active, p1_new, p1);
        let p0_out = blend32(active, p0_new, p0);
        [p2_out, p1_out, p0_out, q1_out]
    }
}

/// Shared per-lane body of `rv40_strong_loop_filter`.  Returns the six
/// updated role vectors `[p3, p2, p1, p0, q1, q2]` (`p3`/`q2` are the
/// originals when `chroma != 0`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn strong_lanes(
    p4: core::arch::x86_64::__m128i,
    p3: core::arch::x86_64::__m128i,
    p2: core::arch::x86_64::__m128i,
    p1: core::arch::x86_64::__m128i,
    p0: core::arch::x86_64::__m128i,
    q1: core::arch::x86_64::__m128i,
    q2: core::arch::x86_64::__m128i,
    q3: core::arch::x86_64::__m128i,
    alpha: i32,
    lims: i32,
    dl: core::arch::x86_64::__m128i,
    dr: core::arch::x86_64::__m128i,
    chroma: i32,
) -> [core::arch::x86_64::__m128i; 6] {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic.
    unsafe {
        let t = _mm_sub_epi32(p0, p1);
        let t_zero = _mm_cmpeq_epi32(t, _mm_setzero_si128());
        let sflag = _mm_srai_epi32(_mm_mullo_epi32(_mm_set1_epi32(alpha), abs32(t)), 7);
        let skip = _mm_or_si128(t_zero, _mm_cmpgt_epi32(sflag, _mm_set1_epi32(1)));
        let active = _mm_andnot_si128(skip, _mm_set1_epi32(-1));

        let c25 = _mm_set1_epi32(25);
        let c26 = _mm_set1_epi32(26);
        let c51 = _mm_set1_epi32(51);
        let c64 = _mm_set1_epi32(64);

        let p0_raw = _mm_srai_epi32(
            _mm_add_epi32(
                _mm_add_epi32(
                    _mm_add_epi32(_mm_mullo_epi32(c25, p3), _mm_mullo_epi32(c26, p2)),
                    _mm_add_epi32(_mm_mullo_epi32(c26, p1), _mm_mullo_epi32(c26, p0)),
                ),
                _mm_add_epi32(_mm_mullo_epi32(c25, q1), dl),
            ),
            7,
        );
        let q0_raw = _mm_srai_epi32(
            _mm_add_epi32(
                _mm_add_epi32(
                    _mm_add_epi32(_mm_mullo_epi32(c25, p2), _mm_mullo_epi32(c26, p1)),
                    _mm_add_epi32(_mm_mullo_epi32(c26, p0), _mm_mullo_epi32(c26, q1)),
                ),
                _mm_add_epi32(_mm_mullo_epi32(c25, q2), dr),
            ),
            7,
        );
        let sflag_nz = _mm_andnot_si128(_mm_cmpeq_epi32(sflag, _mm_setzero_si128()), _mm_set1_epi32(-1));
        // NOTE: the C clips q0 to the *original* `src[0]` (the p0 role) and
        // p1 uses `25*src[0]` (original) plus `26*p0` (new); the parameter
        // names are kept for the original roles, the new values are suffixed.
        let p0_new = blend32(
            sflag_nz,
            clamp32(p0_raw, _mm_sub_epi32(p1, _mm_set1_epi32(lims)), _mm_add_epi32(p1, _mm_set1_epi32(lims))),
            p0_raw,
        );
        let q0_new = blend32(
            sflag_nz,
            clamp32(q0_raw, _mm_sub_epi32(p0, _mm_set1_epi32(lims)), _mm_add_epi32(p0, _mm_set1_epi32(lims))),
            q0_raw,
        );

        let p1_raw = _mm_srai_epi32(
            _mm_add_epi32(
                _mm_add_epi32(
                    _mm_add_epi32(_mm_mullo_epi32(c25, p4), _mm_mullo_epi32(c26, p3)),
                    _mm_add_epi32(_mm_mullo_epi32(c26, p2), _mm_mullo_epi32(c26, p0_new)),
                ),
                _mm_add_epi32(_mm_mullo_epi32(c25, p0), dl),
            ),
            7,
        );
        let q1_raw = _mm_srai_epi32(
            _mm_add_epi32(
                _mm_add_epi32(
                    _mm_add_epi32(_mm_mullo_epi32(c25, p1), _mm_mullo_epi32(c26, q0_new)),
                    _mm_add_epi32(_mm_mullo_epi32(c26, q1), _mm_mullo_epi32(c26, q2)),
                ),
                _mm_add_epi32(_mm_mullo_epi32(c25, q3), dr),
            ),
            7,
        );
        let p1_new = blend32(
            sflag_nz,
            clamp32(p1_raw, _mm_sub_epi32(p2, _mm_set1_epi32(lims)), _mm_add_epi32(p2, _mm_set1_epi32(lims))),
            p1_raw,
        );
        let q1_new = blend32(
            sflag_nz,
            clamp32(q1_raw, _mm_sub_epi32(q1, _mm_set1_epi32(lims)), _mm_add_epi32(q1, _mm_set1_epi32(lims))),
            q1_raw,
        );

        let p3_new = _mm_srai_epi32(
            _mm_add_epi32(
                _mm_add_epi32(
                    _mm_add_epi32(_mm_mullo_epi32(c25, p0_new), _mm_mullo_epi32(c26, p1_new)),
                    _mm_add_epi32(_mm_mullo_epi32(c51, p3), _mm_mullo_epi32(c26, p4)),
                ),
                c64,
            ),
            7,
        );
        let q2_new = _mm_srai_epi32(
            _mm_add_epi32(
                _mm_add_epi32(
                    _mm_add_epi32(_mm_mullo_epi32(c25, q0_new), _mm_mullo_epi32(c26, q1_new)),
                    _mm_add_epi32(_mm_mullo_epi32(c51, q2), _mm_mullo_epi32(c26, q3)),
                ),
                c64,
            ),
            7,
        );
        // `!chroma` writes the new values; `chroma` keeps the originals.
        // The chroma tail is inside the C's `for` loop after the `continue`s,
        // so skipped columns keep their originals too.
        let chroma_zero = _mm_cmpeq_epi32(_mm_set1_epi32(chroma), _mm_set1_epi32(0));
        let tail_mask = _mm_and_si128(chroma_zero, active);
        let p3_out = blend32(tail_mask, p3_new, p3);
        let q2_out = blend32(tail_mask, q2_new, q2);

        let p2_out = blend32(active, p1_new, p2);
        let p1_out = blend32(active, p0_new, p1);
        let p0_out = blend32(active, q0_new, p0);
        let q1_out = blend32(active, q1_new, q1);
        [p3_out, p2_out, p1_out, p0_out, q1_out, q2_out]
    }
}

/// SSE2 `rv40_h_weak_loop_filter` (step = stride, stride = 1): the four
/// lanes are four consecutive columns; the six role vectors are direct
/// 4-byte row loads.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn weak_h_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    // SAFETY: caller guarantees SSE2 and that every byte in
    // `src + k*stride - 3 .. src + k*stride + 4` (k = 0..3) is inside
    // `buf`; the four filtered columns are disjoint for any stride.
    unsafe {
        let p = buf.as_mut_ptr();
        let s = src as isize;
        let p3 = load4_i32(p, s - 3 * stride);
        let p2 = load4_i32(p, s - 2 * stride);
        let p1 = load4_i32(p, s - stride);
        let p0 = load4_i32(p, s);
        let q1 = load4_i32(p, s + stride);
        let q2 = load4_i32(p, s + 2 * stride);
        let [o2, o1, o0, oq1] = weak_lanes(
            p3, p2, p1, p0, q1, q2, filter_p1, filter_q1, alpha, beta, lim_p0q0, lim_q1, lim_p1,
        );
        // SAFETY: 4 writable bytes at each store address.
        store4_i32(p, s - 2 * stride, o2);
        store4_i32(p, s - stride, o1);
        store4_i32(p, s, o0);
        store4_i32(p, s + stride, oq1);
    }
}

/// Store four `i32` lanes (each clamped to 0..=255) as 4 bytes at `p + off`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store4_i32(p: *mut u8, off: isize, v: core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 4 writable bytes at `p + off`.
    unsafe {
        let b = clip_u8_32(v);
        let p16 = _mm_packs_epi32(b, b);
        let p8 = _mm_packus_epi16(p16, p16);
        _mm_storeu_si32(p.wrapping_offset(off) as *mut u8, p8);
    }
}

/// SSE2 `rv40_v_weak_loop_filter` (step = 1, stride = stride): the four
/// lanes are four consecutive rows (requires `|stride| >= 4`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn weak_v_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    // SAFETY: caller guarantees SSE2, `|stride| >= 4` and that every byte
    // in `src + i*stride - 3 .. src + i*stride + 3` (i = 0..3) is inside
    // `buf`.
    unsafe {
        let p = buf.as_mut_ptr();
        let s = src as isize;
        let roles_a = transpose4_roles(p.wrapping_offset(s - 3), stride);
        let roles_b = transpose4_roles(p.wrapping_offset(s + 1), stride);
        let [o2, o1, o0, oq1] = weak_lanes(
            roles_a[0], roles_a[1], roles_a[2], roles_a[3], roles_b[0], roles_b[1],
            filter_p1, filter_q1, alpha, beta, lim_p0q0, lim_q1, lim_p1,
        );
        // SAFETY: 4 writable bytes at each row.
        store4_roles(p.wrapping_offset(s - 2), stride, [o2, o1, o0, oq1]);
    }
}

/// SSE2 `rv40_h_strong_loop_filter`: eight direct 4-byte row loads.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn strong_h_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    // SAFETY: caller guarantees SSE2 and that every byte in
    // `src + k*stride - 4 .. src + k*stride + 4` (k = 0..3) is inside
    // `buf`.
    unsafe {
        let p = buf.as_mut_ptr();
        let s = src as isize;
        let p4 = load4_i32(p, s - 4 * stride);
        let p3 = load4_i32(p, s - 3 * stride);
        let p2 = load4_i32(p, s - 2 * stride);
        let p1 = load4_i32(p, s - stride);
        let p0 = load4_i32(p, s);
        let q1 = load4_i32(p, s + stride);
        let q2 = load4_i32(p, s + 2 * stride);
        let q3 = load4_i32(p, s + 3 * stride);
        let (dl, dr) = dither_vectors(dmode);
        let [o3, o2, o1, o0, oq1, oq2] = strong_lanes(
            p4, p3, p2, p1, p0, q1, q2, q3, alpha, lims, dl, dr, chroma,
        );
        // SAFETY: 4 writable bytes at each store address.
        store4_i32(p, s - 3 * stride, o3);
        store4_i32(p, s - 2 * stride, o2);
        store4_i32(p, s - stride, o1);
        store4_i32(p, s, o0);
        store4_i32(p, s + stride, oq1);
        store4_i32(p, s + 2 * stride, oq2);
    }
}

/// The two per-lane dither vectors `[dither_l[dmode+i]]` /
/// `[dither_r[dmode+i]]` for i = 0..3 (index wrapped modulo 16, see the
/// module docs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn dither_vectors(
    dmode: i32,
) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic.
    unsafe {
        let dl = [
            RV40_DITHER_L[((dmode) & 15) as usize] as i32,
            RV40_DITHER_L[((dmode + 1) & 15) as usize] as i32,
            RV40_DITHER_L[((dmode + 2) & 15) as usize] as i32,
            RV40_DITHER_L[((dmode + 3) & 15) as usize] as i32,
        ];
        let dr = [
            RV40_DITHER_R[((dmode) & 15) as usize] as i32,
            RV40_DITHER_R[((dmode + 1) & 15) as usize] as i32,
            RV40_DITHER_R[((dmode + 2) & 15) as usize] as i32,
            RV40_DITHER_R[((dmode + 3) & 15) as usize] as i32,
        ];
        (
            _mm_loadu_si128(dl.as_ptr() as *const __m128i),
            _mm_loadu_si128(dr.as_ptr() as *const __m128i),
        )
    }
}

/// SSE2 `rv40_v_strong_loop_filter`: two 4x4 transposes (requires
/// `|stride| >= 4`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn strong_v_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, `|stride| >= 4` and that every byte
    // in `src + i*stride - 4 .. src + i*stride + 4` (i = 0..3) is inside
    // `buf`.
    unsafe {
        let p = buf.as_mut_ptr();
        let s = src as isize;
        let ra = transpose4_roles(p.wrapping_offset(s - 4), stride);
        let rb = transpose4_roles(p.wrapping_offset(s), stride);
        let (dl, dr) = dither_vectors(dmode);
        let [o3, o2, o1, o0, oq1, oq2] = strong_lanes(
            ra[0], ra[1], ra[2], ra[3], rb[0], rb[1], rb[2], rb[3], alpha, lims, dl, dr, chroma,
        );
        // SAFETY: 4 writable bytes at columns -3..0 and 2 at columns 1..2.
        store4_roles(p.wrapping_offset(s - 3), stride, [o3, o2, o1, o0]);
        // Store [q1, q2] (2 bytes) per row at column 1: interleave the two
        // role vectors into [q1[0] q2[0] q1[1] q2[1] ...] and store the
        // low 16 bits of each 2-byte stride.
        let p01 = _mm_packs_epi32(oq1, oq2);
        let bytes = _mm_packus_epi16(p01, p01);
        let c0 = _mm_shuffle_epi32(bytes, 0x00);
        let c1 = _mm_shuffle_epi32(bytes, 0x55);
        let t0 = _mm_unpacklo_epi8(c0, c1);
        _mm_storeu_si16(p.wrapping_offset(s + 1) as *mut u8, t0);
        _mm_storeu_si16(p.wrapping_offset(s + 1 + stride) as *mut u8, _mm_srli_si128(t0, 2));
        _mm_storeu_si16(p.wrapping_offset(s + 1 + 2 * stride) as *mut u8, _mm_srli_si128(t0, 4));
        _mm_storeu_si16(p.wrapping_offset(s + 1 + 3 * stride) as *mut u8, _mm_srli_si128(t0, 6));
    }
}

/// SSE2 `rv40_h_loop_filter_strength`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn strength_h_sse2(
    buf: &[u8],
    src: usize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    // SAFETY: caller guarantees SSE2 and that every byte in
    // `src + k*stride - 3 .. src + k*stride + 3` (k = 0..3) is inside
    // `buf`.
    unsafe {
        let p = buf.as_ptr();
        let s = src as isize;
        let p3 = load4_i32(p, s - 3 * stride);
        let p2 = load4_i32(p, s - 2 * stride);
        let p1v = load4_i32(p, s - stride);
        let p0 = load4_i32(p, s);
        let q1v = load4_i32(p, s + stride);
        let q2 = load4_i32(p, s + 2 * stride);
        strength_lanes(p3, p2, p1v, p0, q1v, q2, beta, beta2, edge, p1, q1)
    }
}

/// SSE2 `rv40_v_loop_filter_strength` (requires `|stride| >= 4`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn strength_v_sse2(
    buf: &[u8],
    src: usize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    // SAFETY: caller guarantees SSE2, `|stride| >= 4` and that every byte
    // in `src + i*stride - 3 .. src + i*stride + 3` (i = 0..3) is inside
    // `buf`.
    unsafe {
        let p = buf.as_ptr();
        let s = src as isize;
        let ra = transpose4_roles(p.wrapping_offset(s - 3), stride);
        let rb = transpose4_roles(p.wrapping_offset(s + 1), stride);
        strength_lanes(ra[0], ra[1], ra[2], ra[3], rb[0], rb[1], beta, beta2, edge, p1, q1)
    }
}

/// Shared strength computation (four lanes = the four C iterations).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
unsafe fn strength_lanes(
    p3: core::arch::x86_64::__m128i,
    p2: core::arch::x86_64::__m128i,
    p1v: core::arch::x86_64::__m128i,
    p0: core::arch::x86_64::__m128i,
    q1v: core::arch::x86_64::__m128i,
    q2: core::arch::x86_64::__m128i,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic.
    unsafe {
        let sum_p1p0 = hsum32(_mm_sub_epi32(p2, p1v));
        let sum_q1q0 = hsum32(_mm_sub_epi32(q1v, p0));
        let p1v_out = i32::from(abs_i32(sum_p1p0) < (beta << 2));
        let q1v_out = i32::from(abs_i32(sum_q1q0) < (beta << 2));
        *p1 = p1v_out;
        *q1 = q1v_out;
        if p1v_out == 0 && q1v_out == 0 {
            return 0;
        }
        if edge == 0 {
            return 0;
        }
        let sum_p1p2 = hsum32(_mm_sub_epi32(p2, p3));
        let sum_q1q2 = hsum32(_mm_sub_epi32(q1v, q2));
        let strong0 = p1v_out != 0 && abs_i32(sum_p1p2) < beta2;
        let strong1 = q1v_out != 0 && abs_i32(sum_q1q2) < beta2;
        i32::from(strong0 && strong1)
    }
}

// ---------------------------------------------------------------- dispatch

/// `put_rv40_qpel8_h_lowpass`: SSE2 for the three known coefficient sets,
/// else the C reference.
#[allow(clippy::too_many_arguments)]
pub fn put_rv40_qpel8_h_lowpass(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            if let Some(pos) = qpel_pos(c1, c2, shift) {
                // SAFETY: SSE2 detected (baseline on x86_64) and the
                // caller-validated window.
                unsafe { qpel_h_sse2(dst, dst_off, dst_stride, src, src_off, src_stride, h, pos, false) };
                return;
            }
        }
    }
    put_rv40_qpel8_h_lowpass_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `avg_rv40_qpel8_h_lowpass`: SSE2 for the three known coefficient sets.
#[allow(clippy::too_many_arguments)]
pub fn avg_rv40_qpel8_h_lowpass(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            if let Some(pos) = qpel_pos(c1, c2, shift) {
                // SAFETY: as in `put_rv40_qpel8_h_lowpass`.
                unsafe { qpel_h_sse2(dst, dst_off, dst_stride, src, src_off, src_stride, h, pos, true) };
                return;
            }
        }
    }
    avg_rv40_qpel8_h_lowpass_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `put_rv40_qpel8_v_lowpass`: SSE2 for the three known coefficient sets.
#[allow(clippy::too_many_arguments)]
pub fn put_rv40_qpel8_v_lowpass(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            if let Some(pos) = qpel_pos(c1, c2, shift) {
                // SAFETY: as in `put_rv40_qpel8_h_lowpass`.
                unsafe { qpel_v_sse2(dst, dst_off, dst_stride, src, src_off, src_stride, h, pos, false) };
                return;
            }
        }
    }
    put_rv40_qpel8_v_lowpass_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `avg_rv40_qpel8_v_lowpass`: SSE2 for the three known coefficient sets.
#[allow(clippy::too_many_arguments)]
pub fn avg_rv40_qpel8_v_lowpass(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            if let Some(pos) = qpel_pos(c1, c2, shift) {
                // SAFETY: as in `put_rv40_qpel8_h_lowpass`.
                unsafe { qpel_v_sse2(dst, dst_off, dst_stride, src, src_off, src_stride, h, pos, true) };
                return;
            }
        }
    }
    avg_rv40_qpel8_v_lowpass_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `put_rv40_qpel16_h_lowpass`: AVX2 (16-wide) > SSE2 (two 8-wide) > C.
#[allow(clippy::too_many_arguments)]
pub fn put_rv40_qpel16_h_lowpass(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(pos) = qpel_pos(c1, c2, shift) {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected and the caller-validated window.
                unsafe { qpel_h_avx2(dst, dst_off, dst_stride, src, src_off, src_stride, h, pos, false) };
                return;
            }
            if has_sse2() {
                let first = 8.min(h);
                // SAFETY: SSE2 detected; window as in the scalar path.
                unsafe {
                    qpel_h_sse2(dst, dst_off, dst_stride, src, src_off, src_stride, first, pos, false);
                    qpel_h_sse2(dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, first, pos, false);
                    if h > 8 {
                        let rem = h - 8;
                        qpel_h_sse2(dst, dst_off + 8 * dst_stride, dst_stride, src, src_off + 8 * src_stride, src_stride, rem, pos, false);
                        qpel_h_sse2(dst, dst_off + 8 * dst_stride + 8, dst_stride, src, src_off + 8 * src_stride + 8, src_stride, rem, pos, false);
                    }
                }
                return;
            }
        }
    }
    put_rv40_qpel16_h_lowpass_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `avg_rv40_qpel16_h_lowpass`: AVX2 > SSE2 > C.
#[allow(clippy::too_many_arguments)]
pub fn avg_rv40_qpel16_h_lowpass(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(pos) = qpel_pos(c1, c2, shift) {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected and the caller-validated window.
                unsafe { qpel_h_avx2(dst, dst_off, dst_stride, src, src_off, src_stride, h, pos, true) };
                return;
            }
            if has_sse2() {
                let first = 8.min(h);
                // SAFETY: as in `put_rv40_qpel16_h_lowpass`.
                unsafe {
                    qpel_h_sse2(dst, dst_off, dst_stride, src, src_off, src_stride, first, pos, true);
                    qpel_h_sse2(dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, first, pos, true);
                    if h > 8 {
                        let rem = h - 8;
                        qpel_h_sse2(dst, dst_off + 8 * dst_stride, dst_stride, src, src_off + 8 * src_stride, src_stride, rem, pos, true);
                        qpel_h_sse2(dst, dst_off + 8 * dst_stride + 8, dst_stride, src, src_off + 8 * src_stride + 8, src_stride, rem, pos, true);
                    }
                }
                return;
            }
        }
    }
    avg_rv40_qpel16_h_lowpass_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `put_rv40_qpel16_v_lowpass`: AVX2 > SSE2 > C.
#[allow(clippy::too_many_arguments)]
pub fn put_rv40_qpel16_v_lowpass(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(pos) = qpel_pos(c1, c2, shift) {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected and the caller-validated window.
                unsafe { qpel_v_avx2(dst, dst_off, dst_stride, src, src_off, src_stride, h, pos, false) };
                return;
            }
            if has_sse2() {
                let first = 8.min(h);
                // SAFETY: as in `put_rv40_qpel16_h_lowpass`.
                unsafe {
                    qpel_v_sse2(dst, dst_off, dst_stride, src, src_off, src_stride, first, pos, false);
                    qpel_v_sse2(dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, first, pos, false);
                    if h > 8 {
                        let rem = h - 8;
                        qpel_v_sse2(dst, dst_off + 8 * dst_stride, dst_stride, src, src_off + 8 * src_stride, src_stride, rem, pos, false);
                        qpel_v_sse2(dst, dst_off + 8 * dst_stride + 8, dst_stride, src, src_off + 8 * src_stride + 8, src_stride, rem, pos, false);
                    }
                }
                return;
            }
        }
    }
    put_rv40_qpel16_v_lowpass_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// `avg_rv40_qpel16_v_lowpass`: AVX2 > SSE2 > C.
#[allow(clippy::too_many_arguments)]
pub fn avg_rv40_qpel16_v_lowpass(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: usize,
    c1: i32,
    c2: i32,
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(pos) = qpel_pos(c1, c2, shift) {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected and the caller-validated window.
                unsafe { qpel_v_avx2(dst, dst_off, dst_stride, src, src_off, src_stride, h, pos, true) };
                return;
            }
            if has_sse2() {
                let first = 8.min(h);
                // SAFETY: as in `put_rv40_qpel16_h_lowpass`.
                unsafe {
                    qpel_v_sse2(dst, dst_off, dst_stride, src, src_off, src_stride, first, pos, true);
                    qpel_v_sse2(dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, first, pos, true);
                    if h > 8 {
                        let rem = h - 8;
                        qpel_v_sse2(dst, dst_off + 8 * dst_stride, dst_stride, src, src_off + 8 * src_stride, src_stride, rem, pos, true);
                        qpel_v_sse2(dst, dst_off + 8 * dst_stride + 8, dst_stride, src, src_off + 8 * src_stride + 8, src_stride, rem, pos, true);
                    }
                }
                return;
            }
        }
    }
    avg_rv40_qpel16_v_lowpass_scalar(dst, dst_off, dst_stride, src, src_off, src_stride, h, c1, c2, shift)
}

/// Scalar/AVX2/SSE2 dispatch for the `RV44_MC` kernels.
#[allow(clippy::too_many_arguments)]
fn rv40_mc_dispatch<const SIZE: usize>(
    avg: bool,
    ph: u8,
    pv: u8,
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if SIZE == 16 && has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; window as in the scalar path.
            unsafe { rv40_mc_avx2::<SIZE>(avg, ph, pv, dst, dst_off, stride, src, src_off) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { rv40_mc_sse2::<SIZE>(avg, ph, pv, dst, dst_off, stride, src, src_off) };
            return;
        }
    }
    rv40_mc_scalar_impl::<SIZE>(avg, ph, pv, dst, dst_off, stride, src, src_off)
}

/// SSE2 `RV40_MC` kernel (8-wide building blocks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn rv40_mc_sse2<const SIZE: usize>(
    avg: bool,
    ph: u8,
    pv: u8,
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
) {
    // SAFETY: caller guarantees SSE2 and the documented window.
    unsafe {
        if SIZE == 8 {
            if ph == 0 {
                qpel_v_sse2(dst, dst_off, stride, src, src_off, stride, 8, pv, avg);
            } else if pv == 0 {
                qpel_h_sse2(dst, dst_off, stride, src, src_off, stride, 8, ph, avg);
            } else {
                let mut full = [0u8; 8 * 13];
                qpel_h_sse2(&mut full, 0, 8, src, src_off - 2 * stride, stride, 13, ph, false);
                qpel_v_sse2(dst, dst_off, stride, &full, 16, 8, 8, pv, avg);
            }
        } else {
            let first = 8.min(SIZE);
            let rem = SIZE - first;
            if ph == 0 {
                qpel_v_sse2(dst, dst_off, stride, src, src_off, stride, first, pv, avg);
                qpel_v_sse2(dst, dst_off + 8, stride, src, src_off + 8, stride, first, pv, avg);
                if rem != 0 {
                    qpel_v_sse2(dst, dst_off + 8 * stride, stride, src, src_off + 8 * stride, stride, rem, pv, avg);
                    qpel_v_sse2(dst, dst_off + 8 * stride + 8, stride, src, src_off + 8 * stride + 8, stride, rem, pv, avg);
                }
            } else if pv == 0 {
                qpel_h_sse2(dst, dst_off, stride, src, src_off, stride, first, ph, avg);
                qpel_h_sse2(dst, dst_off + 8, stride, src, src_off + 8, stride, first, ph, avg);
                if rem != 0 {
                    qpel_h_sse2(dst, dst_off + 8 * stride, stride, src, src_off + 8 * stride, stride, rem, ph, avg);
                    qpel_h_sse2(dst, dst_off + 8 * stride + 8, stride, src, src_off + 8 * stride + 8, stride, rem, ph, avg);
                }
            } else {
                let mut full = [0u8; 16 * 21];
                let h_off = src_off - 2 * stride;
                let hfirst = 8.min(21);
                let hrem = 21 - hfirst;
                qpel_h_sse2(&mut full, 0, 16, src, h_off, stride, hfirst, ph, false);
                qpel_h_sse2(&mut full, 8, 16, src, h_off + 8, stride, hfirst, ph, false);
                if hrem != 0 {
                    qpel_h_sse2(&mut full, 8 * 16, 16, src, h_off + 8 * stride, stride, hrem, ph, false);
                    qpel_h_sse2(&mut full, 8 * 16 + 8, 16, src, h_off + 8 * stride + 8, stride, hrem, ph, false);
                }
                let mid = 32;
                qpel_v_sse2(dst, dst_off, stride, &full, mid, 16, first, pv, avg);
                qpel_v_sse2(dst, dst_off + 8, stride, &full, mid + 8, 16, first, pv, avg);
                if rem != 0 {
                    qpel_v_sse2(dst, dst_off + 8 * stride, stride, &full, mid + 8 * 16, 16, rem, pv, avg);
                    qpel_v_sse2(dst, dst_off + 8 * stride + 8, stride, &full, mid + 8 * 16 + 8, 16, rem, pv, avg);
                }
            }
        }
    }
}

/// AVX2 `RV40_MC` kernel (16-wide building blocks, `SIZE == 16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rv40_mc_avx2<const SIZE: usize>(
    avg: bool,
    ph: u8,
    pv: u8,
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
) {
    // SAFETY: caller guarantees AVX2, `SIZE == 16` and the documented
    // window.
    unsafe {
        debug_assert!(SIZE == 16);
        if ph == 0 {
            qpel_v_avx2(dst, dst_off, stride, src, src_off, stride, 16, pv, avg);
        } else if pv == 0 {
            qpel_h_avx2(dst, dst_off, stride, src, src_off, stride, 16, ph, avg);
        } else {
            let mut full = [0u8; 16 * 21];
            let h_off = src_off - 2 * stride;
            qpel_h_avx2(&mut full, 0, 16, src, h_off, stride, 21, ph, false);
            qpel_v_avx2(dst, dst_off, stride, &full, 32, 16, 16, pv, avg);
        }
    }
}

// ---------------------------------------------------------------- mc public

macro_rules! def_rv40_qpel_mc {
    ($($put8:ident, $avg8:ident, $put16:ident, $avg16:ident, $ph:literal, $pv:literal);* $(;)?) => {
        $(
            /// `put_rv40_qpel8_mc{..}_c` (C `RV40_MC`), dispatched.
            pub fn $put8(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
                rv40_mc_dispatch::<8>(false, $ph, $pv, dst, dst_off, stride, src, src_off)
            }
            /// `avg_rv40_qpel8_mc{..}_c` (C `RV40_MC`), dispatched.
            pub fn $avg8(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
                rv40_mc_dispatch::<8>(true, $ph, $pv, dst, dst_off, stride, src, src_off)
            }
            /// `put_rv40_qpel16_mc{..}_c` (C `RV40_MC`), dispatched.
            pub fn $put16(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
                rv40_mc_dispatch::<16>(false, $ph, $pv, dst, dst_off, stride, src, src_off)
            }
            /// `avg_rv40_qpel16_mc{..}_c` (C `RV40_MC`), dispatched.
            pub fn $avg16(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
                rv40_mc_dispatch::<16>(true, $ph, $pv, dst, dst_off, stride, src, src_off)
            }
        )*
    };
}

def_rv40_qpel_mc! {
    put_rv40_qpel8_mc10, avg_rv40_qpel8_mc10, put_rv40_qpel16_mc10, avg_rv40_qpel16_mc10, 1, 0;
    put_rv40_qpel8_mc30, avg_rv40_qpel8_mc30, put_rv40_qpel16_mc30, avg_rv40_qpel16_mc30, 3, 0;
    put_rv40_qpel8_mc01, avg_rv40_qpel8_mc01, put_rv40_qpel16_mc01, avg_rv40_qpel16_mc01, 0, 1;
    put_rv40_qpel8_mc11, avg_rv40_qpel8_mc11, put_rv40_qpel16_mc11, avg_rv40_qpel16_mc11, 1, 1;
    put_rv40_qpel8_mc21, avg_rv40_qpel8_mc21, put_rv40_qpel16_mc21, avg_rv40_qpel16_mc21, 2, 1;
    put_rv40_qpel8_mc31, avg_rv40_qpel8_mc31, put_rv40_qpel16_mc31, avg_rv40_qpel16_mc31, 3, 1;
    put_rv40_qpel8_mc12, avg_rv40_qpel8_mc12, put_rv40_qpel16_mc12, avg_rv40_qpel16_mc12, 1, 2;
    put_rv40_qpel8_mc22, avg_rv40_qpel8_mc22, put_rv40_qpel16_mc22, avg_rv40_qpel16_mc22, 2, 2;
    put_rv40_qpel8_mc32, avg_rv40_qpel8_mc32, put_rv40_qpel16_mc32, avg_rv40_qpel16_mc32, 3, 2;
    put_rv40_qpel8_mc03, avg_rv40_qpel8_mc03, put_rv40_qpel16_mc03, avg_rv40_qpel16_mc03, 0, 3;
    put_rv40_qpel8_mc13, avg_rv40_qpel8_mc13, put_rv40_qpel16_mc13, avg_rv40_qpel16_mc13, 1, 3;
    put_rv40_qpel8_mc23, avg_rv40_qpel8_mc23, put_rv40_qpel16_mc23, avg_rv40_qpel16_mc23, 2, 3;
}

/// `put_rv40_qpel8_mc33_c` = `put_pixels8_xy2_8_c(dst, src, stride, 8)`.
pub fn put_rv40_qpel8_mc33(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
    put_pixels8_xy2(dst, dst_off, stride, src, src_off, 8)
}

/// `avg_rv40_qpel8_mc33_c`.
pub fn avg_rv40_qpel8_mc33(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
    avg_pixels8_xy2(dst, dst_off, stride, src, src_off, 8)
}

/// `put_rv40_qpel16_mc33_c` = `put_pixels16_xy2_8_c(dst, src, stride, 16)`.
pub fn put_rv40_qpel16_mc33(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
    put_pixels16_xy2(dst, dst_off, stride, src, src_off, 16)
}

/// `avg_rv40_qpel16_mc33_c`.
pub fn avg_rv40_qpel16_mc33(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
    avg_pixels16_xy2(dst, dst_off, stride, src, src_off, 16)
}

// ---------------------------------------------------------------- xy2 public

/// `put_pixels8_xy2_8_c`: SSE2 (literal C bit-trick in `u32` lanes) > C.
///
/// The SSE2 path requires **even** `h`: for odd `h` the C `PIXOP2` writes a
/// per-4-column "staircase" (row 0 columns 0..4, row 1 all, row 2 columns
/// 4..8) that the row-pair SIMD does not reproduce; odd `h` uses the
/// literal scalar transcription.  The decoder only ever calls this with
/// `h` in {8, 16}.
pub fn put_pixels8_xy2(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && h % 2 == 0 {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { xy2_sse2::<8>(dst, dst_off, stride, src, src_off, h, false) };
            return;
        }
    }
    put_pixels8_xy2_scalar(dst, dst_off, stride, src, src_off, h)
}

/// `avg_pixels8_xy2_8_c`: SSE2 (even `h`) > C.
pub fn avg_pixels8_xy2(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && h % 2 == 0 {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { xy2_sse2::<8>(dst, dst_off, stride, src, src_off, h, true) };
            return;
        }
    }
    avg_pixels8_xy2_scalar(dst, dst_off, stride, src, src_off, h)
}

/// `put_pixels16_xy2_8_c`: SSE2 (even `h`) > C.
pub fn put_pixels16_xy2(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && h % 2 == 0 {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { xy2_sse2::<16>(dst, dst_off, stride, src, src_off, h, false) };
            return;
        }
    }
    put_pixels16_xy2_scalar(dst, dst_off, stride, src, src_off, h)
}

/// `avg_pixels16_xy2_8_c`: SSE2 (even `h`) > C.
pub fn avg_pixels16_xy2(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && h % 2 == 0 {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { xy2_sse2::<16>(dst, dst_off, stride, src, src_off, h, true) };
            return;
        }
    }
    avg_pixels16_xy2_scalar(dst, dst_off, stride, src, src_off, h)
}

// ---------------------------------------------------------------- chroma public

/// `put_rv40_chroma_mc4_c`: SSE2 > C.
pub fn put_rv40_chroma_mc4(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize, x: i32, y: i32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { chroma_sse2::<4>(dst, dst_off, stride, src, src_off, h, x, y, false) };
            return;
        }
    }
    put_rv40_chroma_mc4_scalar(dst, dst_off, stride, src, src_off, h, x, y)
}

/// `avg_rv40_chroma_mc4_c`: SSE2 > C.
pub fn avg_rv40_chroma_mc4(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize, x: i32, y: i32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { chroma_sse2::<4>(dst, dst_off, stride, src, src_off, h, x, y, true) };
            return;
        }
    }
    avg_rv40_chroma_mc4_scalar(dst, dst_off, stride, src, src_off, h, x, y)
}

/// `put_rv40_chroma_mc8_c`: SSE2 > C.
pub fn put_rv40_chroma_mc8(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize, x: i32, y: i32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { chroma_sse2::<8>(dst, dst_off, stride, src, src_off, h, x, y, false) };
            return;
        }
    }
    put_rv40_chroma_mc8_scalar(dst, dst_off, stride, src, src_off, h, x, y)
}

/// `avg_rv40_chroma_mc8_c`: SSE2 > C.
pub fn avg_rv40_chroma_mc8(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize, h: usize, x: i32, y: i32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 detected; window as in the scalar path.
            unsafe { chroma_sse2::<8>(dst, dst_off, stride, src, src_off, h, x, y, true) };
            return;
        }
    }
    avg_rv40_chroma_mc8_scalar(dst, dst_off, stride, src, src_off, h, x, y)
}

// ---------------------------------------------------------------- weight public

/// `rv40_weight_func_rnd_16`: AVX2 > SSE2 > C.
pub fn rv40_weight_func_rnd_16(dst: &mut [u8], dst_off: usize, src1: &[u8], src1_off: usize, src2: &[u8], src2_off: usize, w1: i32, w2: i32, stride: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; documented weight range and window.
            unsafe { weight_avx2(true, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 detected; documented weight range and window.
            unsafe { weight_sse2::<16>(true, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride) };
            return;
        }
    }
    rv40_weight_func_rnd_16_scalar(dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride)
}

/// `rv40_weight_func_rnd_8`: SSE2 > C.
pub fn rv40_weight_func_rnd_8(dst: &mut [u8], dst_off: usize, src1: &[u8], src1_off: usize, src2: &[u8], src2_off: usize, w1: i32, w2: i32, stride: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 detected; documented weight range and window.
            unsafe { weight_sse2::<8>(true, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride) };
            return;
        }
    }
    rv40_weight_func_rnd_8_scalar(dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride)
}

/// `rv40_weight_func_nornd_16`: AVX2 > SSE2 > C.
pub fn rv40_weight_func_nornd_16(dst: &mut [u8], dst_off: usize, src1: &[u8], src1_off: usize, src2: &[u8], src2_off: usize, w1: i32, w2: i32, stride: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; documented weight range and window.
            unsafe { weight_avx2(false, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 detected; documented weight range and window.
            unsafe { weight_sse2::<16>(false, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride) };
            return;
        }
    }
    rv40_weight_func_nornd_16_scalar(dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride)
}

/// `rv40_weight_func_nornd_8`: SSE2 > C.
pub fn rv40_weight_func_nornd_8(dst: &mut [u8], dst_off: usize, src1: &[u8], src1_off: usize, src2: &[u8], src2_off: usize, w1: i32, w2: i32, stride: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 detected; documented weight range and window.
            unsafe { weight_sse2::<8>(false, dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride) };
            return;
        }
    }
    rv40_weight_func_nornd_8_scalar(dst, dst_off, src1, src1_off, src2, src2_off, w1, w2, stride)
}

// ---------------------------------------------------------------- loop filter public

/// `rv40_h_weak_loop_filter_c`: SSE2 (|stride| >= 4) > C.
#[allow(clippy::too_many_arguments)]
pub fn rv40_h_weak_loop_filter(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && stride.abs() >= 4 {
            // SAFETY: SSE2 detected, |stride| >= 4 keeps the four filtered
            // columns' row windows disjoint; window as in the scalar path.
            unsafe { weak_h_sse2(buf, src, stride, filter_p1, filter_q1, alpha, beta, lim_p0q0, lim_q1, lim_p1) };
            return;
        }
    }
    rv40_h_weak_loop_filter_scalar(buf, src, stride, filter_p1, filter_q1, alpha, beta, lim_p0q0, lim_q1, lim_p1)
}

/// `rv40_v_weak_loop_filter_c`: SSE2 (|stride| >= 5) > C.
#[allow(clippy::too_many_arguments)]
pub fn rv40_v_weak_loop_filter(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && stride.abs() >= 5 {
            // SAFETY: SSE2 detected, |stride| >= 5 keeps the four filtered
            // rows' read/write windows disjoint (the C's sequential
            // read-modify-write has no cross-row dependency); window as in
            // the scalar path.
            unsafe { weak_v_sse2(buf, src, stride, filter_p1, filter_q1, alpha, beta, lim_p0q0, lim_q1, lim_p1) };
            return;
        }
    }
    rv40_v_weak_loop_filter_scalar(buf, src, stride, filter_p1, filter_q1, alpha, beta, lim_p0q0, lim_q1, lim_p1)
}

/// `rv40_h_strong_loop_filter_c`: SSE2 (|stride| >= 4) > C.
pub fn rv40_h_strong_loop_filter(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && stride.abs() >= 4 {
            // SAFETY: SSE2 detected, |stride| >= 4 keeps the four filtered
            // columns' row windows disjoint; window as in the scalar path.
            unsafe { strong_h_sse2(buf, src, stride, alpha, lims, dmode, chroma) };
            return;
        }
    }
    rv40_h_strong_loop_filter_scalar(buf, src, stride, alpha, lims, dmode, chroma)
}

/// `rv40_v_strong_loop_filter_c`: SSE2 (|stride| >= 7) > C.
pub fn rv40_v_strong_loop_filter(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() && stride.abs() >= 7 {
            // SAFETY: SSE2 detected, |stride| >= 7 keeps the four filtered
            // rows' read/write windows disjoint (the C's sequential
            // read-modify-write has no cross-row dependency); window as in
            // the scalar path.
            unsafe { strong_v_sse2(buf, src, stride, alpha, lims, dmode, chroma) };
            return;
        }
    }
    rv40_v_strong_loop_filter_scalar(buf, src, stride, alpha, lims, dmode, chroma)
}

/// `rv40_h_loop_filter_strength_c`: SSE2 > C (read-only: any stride).
pub fn rv40_h_loop_filter_strength(
    buf: &[u8],
    src: usize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 detected; the strength kernel is read-only, so
            // overlapping rows cannot change the result; window as in the
            // scalar path.
            return unsafe { strength_h_sse2(buf, src, stride, beta, beta2, edge, p1, q1) };
        }
    }
    rv40_h_loop_filter_strength_scalar(buf, src, stride, beta, beta2, edge, p1, q1)
}

/// `rv40_v_loop_filter_strength_c`: SSE2 > C (read-only: any stride).
pub fn rv40_v_loop_filter_strength(
    buf: &[u8],
    src: usize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 detected; read-only, any stride; window as in
            // the scalar path.
            return unsafe { strength_v_sse2(buf, src, stride, beta, beta2, edge, p1, q1) };
        }
    }
    rv40_v_loop_filter_strength_scalar(buf, src, stride, beta, beta2, edge, p1, q1)
}
