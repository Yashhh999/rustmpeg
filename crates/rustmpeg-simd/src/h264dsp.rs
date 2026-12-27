//! H.264/AVC DSP kernels from `libavcodec/x86/h264dsp.asm` and the C
//! reference (`libavcodec/h264dsp.c`, `FFmpeg` release/9.1).
//!
//! # Upstream layout note
//!
//! In release/9.1 the historical single `libavcodec/x86/h264dsp.asm` has been
//! split into three files (see `libavcodec/x86/Makefile` and
//! `libavcodec/x86/h264dsp_init.c`):
//!
//! * `libavcodec/x86/h264_idct.asm` (+ `h264_idct_10bit.asm`) — the IDCT
//!   family, `luma_dc_dequant_idct` and the `idct_add*` composites;
//! * `libavcodec/x86/h264_weight.asm` (+ `h264_weight_10bit.asm`) —
//!   `weight_pixels_tab` / `biweight_pixels_tab`;
//! * `libavcodec/x86/h264_deblock.asm` (+ `h264_deblock_10bit.asm`) — the
//!   loop filters and `ff_h264_loop_filter_strength_mmxext`.
//!
//! This module ports all of them plus the C references
//! `libavcodec/h264dsp.c` (which instantiates `h264dsp_template.c`,
//! `h264addpx_template.c` and `h264idct.c` for bit depths 8, 9, 10, 12, 14),
//! `libavcodec/h264idct_template.c`, `libavcodec/h264addpx_template.c` and
//! `libavcodec/startcode.c` (`ff_startcode_find_candidate_c`, installed by
//! `ff_h264dsp_init` as `startcode_find_candidate`).
//!
//! # Bit-exactness contract
//!
//! The scalar `*_scalar` functions are literal transcriptions of the C
//! reference and are the differential oracle.  The SIMD paths are *not*
//! instruction-for-instruction copies of the asm: wherever the asm computes
//! in 16-bit lanes (`paddw`/`psubw`/`pmullw`/`paddsw`/...) but the C
//! reference computes in `int`/`unsigned` (32-bit), the SIMD path widens to
//! 32-bit lanes so the result is bit-exact with C for *every* input, not
//! just the decoder's bounded coefficient ranges.  This matters for
//! out-of-range `i16` coefficients (the asm's 16-bit wraparound differs
//! from the C's 32-bit wraparound + `i16` store truncation) and for
//! out-of-spec `weight`/`offset`/`qmul` values.
//!
//! # Buffer contract
//!
//! The C API takes raw pointers; the Rust API takes slices.  Every kernel
//! documents the exact byte range it reads/writes.  `stride` is the byte
//! stride of the plane (C `ptrdiff_t`, always non-negative here — the
//! decoder never uses negative strides for these kernels).  `debug_assert`
//! checks the slice lengths in debug builds; the safe dispatch entry points
//! additionally validate that every touched byte lies inside the slice and
//! panic otherwise.
//!
//! # Documented limits
//!
//! * Bit depths 9/12/14 use the scalar C reference only (upstream x86 asm
//!   exists only for 8 and 10 bits; `ff_h264dsp_init_x86` leaves the C
//!   function installed for every other depth).  10-bit has full SIMD.
//! * `log2_denom` is assumed `0..=31` (the H.264 spec bound is 7); larger
//!   values are UB in C and wrapping in Rust.
//! * `qmul` (dequant) is any `i32`; the C reference wraps in 32 bits and the
//!   SIMD paths reproduce that exactly.
//! * `tc0` values are `i8`; the C reference skips a 4-lane group when
//!   `tc_orig < 0` (luma) / `tc <= 0` (chroma).  The asm only tests
//!   `tc == -1`; this module follows the C reference (see traps).
//! * Negative strides are not representable (slices start at row 0).
//!
//! # Traps
//!
//! * The C IDCT uses `unsigned` (32-bit) arithmetic with an `i16` store
//!   truncation between the two passes; the asm keeps everything in `i16`
//!   lanes.  For arbitrary `i16` coefficients these differ; the SIMD paths
//!   here widen to 32-bit lanes and truncate exactly like the C stores.
//! * `av_clip_pixel` saturates; the asm's `packuswb`/`paddusb`/`psubusb`
//!   saturate too, but only because the H.264 formulas provably land in
//!   `[0,255]` (or `[0,2^bd)`).  The SIMD paths saturate identically.
//! * The chroma non-intra filter computes `tc = ((tc0[i] - 1U) << (bd-8)) + 1`
//!   in *unsigned* arithmetic, so `tc0[i] <= 0` skips the group (luma only
//!   skips `tc0[i] < 0`).
//! * `ff_h264_loop_filter_strength` is "simd only" upstream: the C version
//!   is inlined in `h264_loopfilter.c` (`check_mv` / `filter_mb_dir`).  The
//!   scalar oracle here is a literal transcription of that inlined C logic
//!   (including the `bidir` same-list AND cross-list rule and the
//!   `mask_mv0`/`mask_mv1` re-check skipping), which is what the mmxext asm
//!   computes for all decoder-reachable inputs.
//! * `ff_startcode_find_candidate_c` relies on `AV_INPUT_BUFFER_PADDING_SIZE`
//!   (64) readable bytes past `size`; the Rust API requires `buf.len() >=
//!   size` and only reads inside `buf` (the 8-byte lookahead is clamped).
//! * The horizontal loop filters transpose 8 bytes per row (asm `movq`),
//!   i.e. they read 4 bytes left / 3 bytes right of the 4-pixel edge
//!   window; callers must provide that padding (the tests do).

use crate::dispatch::{has_avx2, has_sse2, has_sse41, has_ssse3};

// ------------------------------------------------------------------ helpers

/// `scan8` used by the IDCT family (`libavcodec/h264_parse.h`, also
/// `scan8_mem` in `libavcodec/x86/h264_idct.asm` for the first 16 entries):
/// block index -> offset into the `nnzc` cache.  The full table has
/// `16*3 + 3` entries; `idct_add8`/`idct_add8_422` index up to 119.
pub const H264_SCAN8: [u8; 51] = [
    12, 13, 20, 21, 14, 15, 22, 23, 28, 29, 36, 37, 30, 31, 38, 39, 52, 53, 60, 61, 54, 55, 62,
    63, 68, 69, 76, 77, 70, 71, 78, 79, 92, 93, 100, 101, 94, 95, 102, 103, 108, 109, 116, 117,
    110, 111, 118, 119, 0, 40, 80,
];

/// `av_clip_uint8` / `av_clip_pixel` (8-bit).
#[inline]
#[must_use]
fn clip_u8(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// `av_clip_uintp2(a, bit_depth)`.
#[inline]
#[must_use]
fn clip_uhd(x: i32, bit_depth: u32) -> u16 {
    let max = (1i32 << bit_depth) - 1;
    x.clamp(0, max) as u16
}

/// `av_clip(a, amin, amax)`.
#[inline]
#[must_use]
fn clip_i32(x: i32, lo: i32, hi: i32) -> i32 {
    x.clamp(lo, hi)
}

// ================================================================ scalar 8

// ---------------------------------------------------------------- IDCT 4x4

/// `ff_h264_idct_add_8_c` (`libavcodec/h264idct_template.c`).
///
/// `block` holds 16 `i16` coefficients (zeroed on return); `dst` covers
/// `3*stride + 4` bytes.
pub fn idct_add_scalar(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    block[0] = block[0].wrapping_add(1 << 5);
    for i in 0..4 {
        // SUINT = unsigned: every op wraps in 32 bits, the store truncates
        // to i16 (the C assigns back into the int16_t block).
        let z0 = (block[i] as i32).wrapping_add(block[i + 8] as i32) as u32;
        let z1 = (block[i] as i32).wrapping_sub(block[i + 8] as i32) as u32;
        let z2 = (block[i + 4] as i32 >> 1).wrapping_sub(block[i + 12] as i32) as u32;
        let z3 = (block[i + 4] as i32)
            .wrapping_add(block[i + 12] as i32 >> 1) as u32;
        block[i] = (z0.wrapping_add(z3) as u16) as i16;
        block[i + 4] = (z1.wrapping_add(z2) as u16) as i16;
        block[i + 8] = (z1.wrapping_sub(z2) as u16) as i16;
        block[i + 12] = (z0.wrapping_sub(z3) as u16) as i16;
    }
    for i in 0..4 {
        let z0 = (block[4 * i] as i32).wrapping_add(block[4 * i + 2] as i32) as u32;
        let z1 = (block[4 * i] as i32).wrapping_sub(block[4 * i + 2] as i32) as u32;
        let z2 = (block[4 * i + 1] as i32 >> 1).wrapping_sub(block[4 * i + 3] as i32) as u32;
        let z3 = (block[4 * i + 1] as i32)
            .wrapping_add(block[4 * i + 3] as i32 >> 1) as u32;
        dst[i] = clip_u8(dst[i] as i32 + ((z0.wrapping_add(z3) as i32) >> 6));
        dst[i + stride] = clip_u8(dst[i + stride] as i32 + ((z1.wrapping_add(z2) as i32) >> 6));
        dst[i + 2 * stride] =
            clip_u8(dst[i + 2 * stride] as i32 + ((z1.wrapping_sub(z2) as i32) >> 6));
        dst[i + 3 * stride] =
            clip_u8(dst[i + 3 * stride] as i32 + ((z0.wrapping_sub(z3) as i32) >> 6));
    }
    block[..16].fill(0);
}

/// `ff_h264_idct8_add_8_c`.
///
/// `block` holds 64 `i16` coefficients (zeroed on return); `dst` covers
/// `7*stride + 8` bytes.
pub fn idct8_add_scalar(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    block[0] = block[0].wrapping_add(32);
    for i in 0..8 {
        let a0 = (block[i] as i32).wrapping_add(block[i + 32] as i32) as u32;
        let a2 = (block[i] as i32).wrapping_sub(block[i + 32] as i32) as u32;
        let a4 = (block[i + 16] as i32 >> 1).wrapping_sub(block[i + 48] as i32) as u32;
        let a6 = (block[i + 48] as i32 >> 1).wrapping_add(block[i + 16] as i32) as u32;
        let b0 = a0.wrapping_add(a6);
        let b2 = a2.wrapping_add(a4);
        let b4 = a2.wrapping_sub(a4);
        let b6 = a0.wrapping_sub(a6);
        let a1 = (0u32)
            .wrapping_sub(block[i + 24] as i32 as u32)
            .wrapping_add(block[i + 40] as i32 as u32)
            .wrapping_sub(block[i + 56] as i32 as u32)
            .wrapping_sub((block[i + 56] as i32 >> 1) as u32);
        let a3 = (block[i + 8] as i32 as u32)
            .wrapping_add(block[i + 56] as i32 as u32)
            .wrapping_sub(block[i + 24] as i32 as u32)
            .wrapping_sub((block[i + 24] as i32 >> 1) as u32);
        let a5 = (0u32)
            .wrapping_sub(block[i + 8] as i32 as u32)
            .wrapping_add(block[i + 56] as i32 as u32)
            .wrapping_add(block[i + 40] as i32 as u32)
            .wrapping_add((block[i + 40] as i32 >> 1) as u32);
        let a7 = (block[i + 24] as i32 as u32)
            .wrapping_add(block[i + 40] as i32 as u32)
            .wrapping_add(block[i + 8] as i32 as u32)
            .wrapping_add((block[i + 8] as i32 >> 1) as u32);
        let b1 = ((a7 as i32 >> 2) as u32).wrapping_add(a1);
        let b3 = a3.wrapping_add((a5 as i32 >> 2) as u32);
        let b5 = ((a3 as i32 >> 2) as u32).wrapping_sub(a5);
        let b7 = a7.wrapping_sub((a1 as i32 >> 2) as u32);
        block[i] = (b0.wrapping_add(b7) as u16) as i16;
        block[i + 56] = (b0.wrapping_sub(b7) as u16) as i16;
        block[i + 8] = (b2.wrapping_add(b5) as u16) as i16;
        block[i + 48] = (b2.wrapping_sub(b5) as u16) as i16;
        block[i + 16] = (b4.wrapping_add(b3) as u16) as i16;
        block[i + 40] = (b4.wrapping_sub(b3) as u16) as i16;
        block[i + 24] = (b6.wrapping_add(b1) as u16) as i16;
        block[i + 32] = (b6.wrapping_sub(b1) as u16) as i16;
    }
    for i in 0..8 {
        let a0 = (block[i * 8] as i32).wrapping_add(block[i * 8 + 4] as i32) as u32;
        let a2 = (block[i * 8] as i32).wrapping_sub(block[i * 8 + 4] as i32) as u32;
        let a4 = (block[i * 8 + 2] as i32 >> 1).wrapping_sub(block[i * 8 + 6] as i32) as u32;
        let a6 = (block[i * 8 + 6] as i32 >> 1).wrapping_add(block[i * 8 + 2] as i32) as u32;
        let b0 = a0.wrapping_add(a6);
        let b2 = a2.wrapping_add(a4);
        let b4 = a2.wrapping_sub(a4);
        let b6 = a0.wrapping_sub(a6);
        let a1 = (0u32)
            .wrapping_sub(block[i * 8 + 3] as i32 as u32)
            .wrapping_add(block[i * 8 + 5] as i32 as u32)
            .wrapping_sub(block[i * 8 + 7] as i32 as u32)
            .wrapping_sub((block[i * 8 + 7] as i32 >> 1) as u32);
        let a3 = (block[i * 8 + 1] as i32 as u32)
            .wrapping_add(block[i * 8 + 7] as i32 as u32)
            .wrapping_sub(block[i * 8 + 3] as i32 as u32)
            .wrapping_sub((block[i * 8 + 3] as i32 >> 1) as u32);
        let a5 = (0u32)
            .wrapping_sub(block[i * 8 + 1] as i32 as u32)
            .wrapping_add(block[i * 8 + 7] as i32 as u32)
            .wrapping_add(block[i * 8 + 5] as i32 as u32)
            .wrapping_add((block[i * 8 + 5] as i32 >> 1) as u32);
        let a7 = (block[i * 8 + 3] as i32 as u32)
            .wrapping_add(block[i * 8 + 5] as i32 as u32)
            .wrapping_add(block[i * 8 + 1] as i32 as u32)
            .wrapping_add((block[i * 8 + 1] as i32 >> 1) as u32);
        let b1 = ((a7 as i32 >> 2) as u32).wrapping_add(a1);
        let b3 = a3.wrapping_add((a5 as i32 >> 2) as u32);
        let b5 = ((a3 as i32 >> 2) as u32).wrapping_sub(a5);
        let b7 = a7.wrapping_sub((a1 as i32 >> 2) as u32);
        dst[i] = clip_u8(dst[i] as i32 + ((b0.wrapping_add(b7) as i32) >> 6));
        dst[i + stride] = clip_u8(dst[i + stride] as i32 + ((b2.wrapping_add(b5) as i32) >> 6));
        dst[i + 2 * stride] =
            clip_u8(dst[i + 2 * stride] as i32 + ((b4.wrapping_add(b3) as i32) >> 6));
        dst[i + 3 * stride] =
            clip_u8(dst[i + 3 * stride] as i32 + ((b6.wrapping_add(b1) as i32) >> 6));
        dst[i + 4 * stride] =
            clip_u8(dst[i + 4 * stride] as i32 + ((b6.wrapping_sub(b1) as i32) >> 6));
        dst[i + 5 * stride] =
            clip_u8(dst[i + 5 * stride] as i32 + ((b4.wrapping_sub(b3) as i32) >> 6));
        dst[i + 6 * stride] =
            clip_u8(dst[i + 6 * stride] as i32 + ((b2.wrapping_sub(b5) as i32) >> 6));
        dst[i + 7 * stride] =
            clip_u8(dst[i + 7 * stride] as i32 + ((b0.wrapping_sub(b7) as i32) >> 6));
    }
    block[..64].fill(0);
}

/// `ff_h264_idct_dc_add_8_c` (all AC coefficients zero).
pub fn idct_dc_add_scalar(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    let dc = (block[0] as i32 + 32) >> 6;
    block[0] = 0;
    for row in 0..4 {
        for i in 0..4 {
            dst[row * stride + i] = clip_u8(dst[row * stride + i] as i32 + dc);
        }
    }
}

/// `ff_h264_idct8_dc_add_8_c` (all AC coefficients zero).
pub fn idct8_dc_add_scalar(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    let dc = (block[0] as i32 + 32) >> 6;
    block[0] = 0;
    for row in 0..8 {
        for i in 0..8 {
            dst[row * stride + i] = clip_u8(dst[row * stride + i] as i32 + dc);
        }
    }
}

/// `ff_h264_idct_add16_8_c`.
pub fn idct_add16_scalar(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [i16],
    stride: usize,
    nnzc: &[u8],
) {
    debug_assert!(block.len() >= 256);
    debug_assert!(block_offset.len() >= 16);
    debug_assert!(nnzc.len() >= 40);
    for i in 0..16 {
        let nnz = nnzc[H264_SCAN8[i] as usize];
        if nnz != 0 {
            let off = block_offset[i] as usize;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = &mut dst[off..];
            if nnz == 1 && b[0] != 0 {
                idct_dc_add_scalar(d, b, stride);
            } else {
                idct_add_scalar(d, b, stride);
            }
        }
    }
}

/// `ff_h264_idct_add16intra_8_c`.
pub fn idct_add16intra_scalar(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [i16],
    stride: usize,
    nnzc: &[u8],
) {
    debug_assert!(block.len() >= 256);
    debug_assert!(block_offset.len() >= 16);
    debug_assert!(nnzc.len() >= 40);
    for i in 0..16 {
        let off = block_offset[i] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        let d = &mut dst[off..];
        if nnzc[H264_SCAN8[i] as usize] != 0 {
            idct_add_scalar(d, b, stride);
        } else if b[0] != 0 {
            idct_dc_add_scalar(d, b, stride);
        }
    }
}

/// `ff_h264_idct8_add4_8_c`.
pub fn idct8_add4_scalar(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [i16],
    stride: usize,
    nnzc: &[u8],
) {
    debug_assert!(block.len() >= 256);
    debug_assert!(block_offset.len() >= 16);
    debug_assert!(nnzc.len() >= 40);
    for i in (0..16).step_by(4) {
        let nnz = nnzc[H264_SCAN8[i] as usize];
        if nnz != 0 {
            let off = block_offset[i] as usize;
            let b = &mut block[i * 16..i * 16 + 64];
            let d = &mut dst[off..];
            if nnz == 1 && b[0] != 0 {
                idct8_dc_add_scalar(d, b, stride);
            } else {
                idct8_add_scalar(d, b, stride);
            }
        }
    }
}

/// `ff_h264_idct_add8_8_c`.
///
/// C takes `uint8_t **dest`; here the two planes are passed separately
/// (`dest[0]` = `dest0`, `dest[1]` = `dest1`).
pub fn idct_add8_scalar(
    dest0: &mut [u8],
    dest1: &mut [u8],
    block_offset: &[i32],
    block: &mut [i16],
    stride: usize,
    nnzc: &[u8],
) {
    debug_assert!(block.len() >= 576);
    debug_assert!(block_offset.len() >= 36);
    debug_assert!(nnzc.len() >= 120);
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let off = block_offset[i] as usize;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = if j == 1 {
                &mut dest0[off..]
            } else {
                &mut dest1[off..]
            };
            if nnzc[H264_SCAN8[i] as usize] != 0 {
                idct_add_scalar(d, b, stride);
            } else if b[0] != 0 {
                idct_dc_add_scalar(d, b, stride);
            }
        }
    }
}

/// `ff_h264_idct_add8_422_8_c`.
pub fn idct_add8_422_scalar(
    dest0: &mut [u8],
    dest1: &mut [u8],
    block_offset: &[i32],
    block: &mut [i16],
    stride: usize,
    nnzc: &[u8],
) {
    debug_assert!(block.len() >= 640);
    debug_assert!(block_offset.len() >= 44);
    debug_assert!(nnzc.len() >= 120);
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let off = block_offset[i] as usize;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = if j == 1 {
                &mut dest0[off..]
            } else {
                &mut dest1[off..]
            };
            if nnzc[H264_SCAN8[i] as usize] != 0 {
                idct_add_scalar(d, b, stride);
            } else if b[0] != 0 {
                idct_dc_add_scalar(d, b, stride);
            }
        }
    }
    // Second half: nnzc[scan8[i+4]] and block_offset[i+4] but the
    // coefficient block at i*16 (the C reference's asymmetric indexing).
    for j in 1..3 {
        for i in j * 16 + 4..j * 16 + 8 {
            let off = block_offset[i + 4] as usize;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = if j == 1 {
                &mut dest0[off..]
            } else {
                &mut dest1[off..]
            };
            if nnzc[H264_SCAN8[i + 4] as usize] != 0 {
                idct_add_scalar(d, b, stride);
            } else if b[0] != 0 {
                idct_dc_add_scalar(d, b, stride);
            }
        }
    }
}

/// `ff_h264_luma_dc_dequant_idct_8_c` (also the 9-bit instantiation).
pub fn luma_dc_dequant_idct_scalar(output: &mut [i16], input: &[i16], qmul: i32) {
    // `output` is the full 16x16 i16 block; the 16 dequantized DC values are
    // written at {0,32,128,160} + {0,16,64,80} (max index 240).
    debug_assert!(output.len() >= 256);
    debug_assert!(input.len() >= 16);
    let mut temp = [0i32; 16];
    for i in 0..4 {
        let z0 = input[4 * i] as i32 + input[4 * i + 1] as i32;
        let z1 = input[4 * i] as i32 - input[4 * i + 1] as i32;
        let z2 = input[4 * i + 2] as i32 - input[4 * i + 3] as i32;
        let z3 = input[4 * i + 2] as i32 + input[4 * i + 3] as i32;
        temp[4 * i] = z0 + z3;
        temp[4 * i + 1] = z0 - z3;
        temp[4 * i + 2] = z1 - z2;
        temp[4 * i + 3] = z1 + z2;
    }
    const X_OFFSET: [usize; 4] = [0, 32, 128, 160];
    for i in 0..4 {
        let off = X_OFFSET[i];
        let z0 = (temp[i] as u32).wrapping_add(temp[8 + i] as u32);
        let z1 = (temp[i] as u32).wrapping_sub(temp[8 + i] as u32);
        let z2 = (temp[4 + i] as u32).wrapping_sub(temp[12 + i] as u32);
        let z3 = (temp[4 + i] as u32).wrapping_add(temp[12 + i] as u32);
        output[off] = ((z0.wrapping_add(z3))
            .wrapping_mul(qmul as u32)
            .wrapping_add(128) as i32
            >> 8) as i16;
        output[16 + off] = ((z1.wrapping_add(z2))
            .wrapping_mul(qmul as u32)
            .wrapping_add(128) as i32
            >> 8) as i16;
        output[64 + off] = ((z1.wrapping_sub(z2))
            .wrapping_mul(qmul as u32)
            .wrapping_add(128) as i32
            >> 8) as i16;
        output[80 + off] = ((z0.wrapping_sub(z3))
            .wrapping_mul(qmul as u32)
            .wrapping_add(128) as i32
            >> 8) as i16;
    }
}

/// `ff_h264_chroma_dc_dequant_idct_8_c` (C only — no x86 asm).
pub fn chroma_dc_dequant_idct_scalar(block: &mut [i16], qmul: i32) {
    debug_assert!(block.len() >= 49);
    let a = block[0] as i32 as u32;
    let b = block[16] as i32 as u32;
    let c = block[32] as i32 as u32;
    let d = block[48] as i32 as u32;
    let e = a.wrapping_sub(b);
    let a = a.wrapping_add(b);
    let b = c.wrapping_sub(d);
    let c = c.wrapping_add(d);
    block[0] = ((a.wrapping_add(c)).wrapping_mul(qmul as u32) as i32 >> 7) as i16;
    block[16] = ((e.wrapping_add(b)).wrapping_mul(qmul as u32) as i32 >> 7) as i16;
    block[32] = ((a.wrapping_sub(c)).wrapping_mul(qmul as u32) as i32 >> 7) as i16;
    block[48] = ((e.wrapping_sub(b)).wrapping_mul(qmul as u32) as i32 >> 7) as i16;
}

/// `ff_h264_chroma422_dc_dequant_idct_8_c` (C only — no x86 asm).
pub fn chroma422_dc_dequant_idct_scalar(block: &mut [i16], qmul: i32) {
    debug_assert!(block.len() >= 113);
    let mut temp = [0u32; 8];
    for i in 0..4 {
        let a = block[32 * i] as i32 as u32;
        let b = block[32 * i + 16] as i32 as u32;
        temp[2 * i] = a.wrapping_add(b);
        temp[2 * i + 1] = a.wrapping_sub(b);
    }
    for i in 0..2 {
        let off = 16 * i;
        let z0 = temp[i].wrapping_add(temp[4 + i]);
        let z1 = temp[i].wrapping_sub(temp[4 + i]);
        let z2 = temp[2 + i].wrapping_sub(temp[6 + i]);
        let z3 = temp[2 + i].wrapping_add(temp[6 + i]);
        block[off] = ((z0.wrapping_add(z3)).wrapping_mul(qmul as u32).wrapping_add(128) as i32 >> 8) as i16;
        block[32 + off] = ((z1.wrapping_add(z2)).wrapping_mul(qmul as u32).wrapping_add(128) as i32 >> 8) as i16;
        block[64 + off] = ((z1.wrapping_sub(z2)).wrapping_mul(qmul as u32).wrapping_add(128) as i32 >> 8) as i16;
        block[96 + off] = ((z0.wrapping_sub(z3)).wrapping_mul(qmul as u32).wrapping_add(128) as i32 >> 8) as i16;
    }
}

// ---------------------------------------------------------------- addpx

/// `ff_h264_add_pixels4_8_c` (`libavcodec/h264addpx_template.c`).
pub fn add_pixels4_clear_scalar(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    for row in 0..4 {
        for i in 0..4 {
            dst[row * stride + i] = dst[row * stride + i].wrapping_add(block[row * 4 + i] as u8);
        }
    }
    block[..16].fill(0);
}

/// `ff_h264_add_pixels8_8_c`.
pub fn add_pixels8_clear_scalar(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    for row in 0..8 {
        for i in 0..8 {
            dst[row * stride + i] = dst[row * stride + i].wrapping_add(block[row * 8 + i] as u8);
        }
    }
    block[..64].fill(0);
}

// ---------------------------------------------------------------- weight

/// `weight_h264_pixels16_8_c` (and the 8/4/2 instantiations share the body).
pub fn weight_pixels16_scalar(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 16);
    let mut off = (offset as u32).wrapping_shl(log2_denom as u32) as i32;
    if log2_denom != 0 {
        off = off.wrapping_add(1 << (log2_denom - 1));
    }
    for row in 0..height {
        for x in 0..16 {
            let v = (dst[row * stride + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off)
                >> log2_denom;
            dst[row * stride + x] = clip_u8(v);
        }
    }
}

/// `weight_h264_pixels8_8_c`.
pub fn weight_pixels8_scalar(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 8);
    let mut off = (offset as u32).wrapping_shl(log2_denom as u32) as i32;
    if log2_denom != 0 {
        off = off.wrapping_add(1 << (log2_denom - 1));
    }
    for row in 0..height {
        for x in 0..8 {
            let v = (dst[row * stride + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off)
                >> log2_denom;
            dst[row * stride + x] = clip_u8(v);
        }
    }
}

/// `weight_h264_pixels4_8_c`.
pub fn weight_pixels4_scalar(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 4);
    let mut off = (offset as u32).wrapping_shl(log2_denom as u32) as i32;
    if log2_denom != 0 {
        off = off.wrapping_add(1 << (log2_denom - 1));
    }
    for row in 0..height {
        for x in 0..4 {
            let v = (dst[row * stride + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off)
                >> log2_denom;
            dst[row * stride + x] = clip_u8(v);
        }
    }
}

/// `weight_h264_pixels2_8_c`.
pub fn weight_pixels2_scalar(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 2);
    let mut off = (offset as u32).wrapping_shl(log2_denom as u32) as i32;
    if log2_denom != 0 {
        off = off.wrapping_add(1 << (log2_denom - 1));
    }
    for row in 0..height {
        for x in 0..2 {
            let v = (dst[row * stride + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off)
                >> log2_denom;
            dst[row * stride + x] = clip_u8(v);
        }
    }
}

/// `biweight_h264_pixels16_8_c`.
pub fn biweight_pixels16_scalar(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 16);
    debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + 16);
    let off = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl(log2_denom as u32) as i32;
    for row in 0..height {
        for x in 0..16 {
            let v = (src[row * stride + x] as i32)
                .wrapping_mul(weights)
                .wrapping_add((dst[row * stride + x] as i32).wrapping_mul(weightd))
                .wrapping_add(off)
                >> (log2_denom + 1);
            dst[row * stride + x] = clip_u8(v);
        }
    }
}

/// `biweight_h264_pixels8_8_c`.
pub fn biweight_pixels8_scalar(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 8);
    debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + 8);
    let off = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl(log2_denom as u32) as i32;
    for row in 0..height {
        for x in 0..8 {
            let v = (src[row * stride + x] as i32)
                .wrapping_mul(weights)
                .wrapping_add((dst[row * stride + x] as i32).wrapping_mul(weightd))
                .wrapping_add(off)
                >> (log2_denom + 1);
            dst[row * stride + x] = clip_u8(v);
        }
    }
}

/// `biweight_h264_pixels4_8_c`.
pub fn biweight_pixels4_scalar(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 4);
    debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + 4);
    let off = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl(log2_denom as u32) as i32;
    for row in 0..height {
        for x in 0..4 {
            let v = (src[row * stride + x] as i32)
                .wrapping_mul(weights)
                .wrapping_add((dst[row * stride + x] as i32).wrapping_mul(weightd))
                .wrapping_add(off)
                >> (log2_denom + 1);
            dst[row * stride + x] = clip_u8(v);
        }
    }
}

/// `biweight_h264_pixels2_8_c`.
pub fn biweight_pixels2_scalar(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 2);
    debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + 2);
    let off = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl(log2_denom as u32) as i32;
    for row in 0..height {
        for x in 0..2 {
            let v = (src[row * stride + x] as i32)
                .wrapping_mul(weights)
                .wrapping_add((dst[row * stride + x] as i32).wrapping_mul(weightd))
                .wrapping_add(off)
                >> (log2_denom + 1);
            dst[row * stride + x] = clip_u8(v);
        }
    }
}

// ---------------------------------------------------------------- deblock

/// `h264_loop_filter_luma` (`libavcodec/h264dsp_template.c`), the shared
/// body of `ff_h264_v_loop_filter_luma_8_c`, `ff_h264_h_loop_filter_luma_8_c`
/// and `ff_h264_h_loop_filter_luma_mbaff_8_c`.
///
/// `base` is the byte offset of `pix` (the `q0` pixel); `xstride` is the
/// horizontal step (1 for the horizontal filter, `stride` for the vertical
/// one) and `ystride` the step between the 4 filtered lines.
fn luma_filter_scalar(
    pix: &mut [u8],
    base: usize,
    xstride: usize,
    ystride: usize,
    inner_iters: usize,
    alpha: i32,
    beta: i32,
    tc0: &[i8],
) {
    debug_assert!(tc0.len() >= 4);
    let mut b = base;
    for i in 0..4 {
        let tc_orig = tc0[i] as i32;
        if tc_orig < 0 {
            b += inner_iters * ystride;
            continue;
        }
        for _d in 0..inner_iters {
            let p0 = pix[b - xstride] as i32;
            let p1 = pix[b - 2 * xstride] as i32;
            let p2 = pix[b - 3 * xstride] as i32;
            let q0 = pix[b] as i32;
            let q1 = pix[b + xstride] as i32;
            let q2 = pix[b + 2 * xstride] as i32;
            if (p0 - q0).abs() < alpha
                && (p1 - p0).abs() < beta
                && (q1 - q0).abs() < beta
            {
                let mut tc = tc_orig;
                if (p2 - p0).abs() < beta {
                    if tc_orig != 0 {
                        let avg = (p0 + q0 + 1) >> 1;
                        let y = ((p2 + avg) >> 1) - p1;
                        pix[b - 2 * xstride] = (p1 + clip_i32(y, -tc_orig, tc_orig)) as u8;
                    }
                    tc += 1;
                }
                if (q2 - q0).abs() < beta {
                    if tc_orig != 0 {
                        let avg = (p0 + q0 + 1) >> 1;
                        let y = ((q2 + avg) >> 1) - q1;
                        pix[b + xstride] = (q1 + clip_i32(y, -tc_orig, tc_orig)) as u8;
                    }
                    tc += 1;
                }
                let i_delta = clip_i32((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
                pix[b - xstride] = clip_u8(p0 + i_delta);
                pix[b] = clip_u8(q0 - i_delta);
            }
            b += ystride;
        }
    }
}

/// `h264_loop_filter_luma_intra`, shared body of the intra luma filters.
fn luma_intra_filter_scalar(
    pix: &mut [u8],
    base: usize,
    xstride: usize,
    ystride: usize,
    inner_iters: usize,
    alpha: i32,
    beta: i32,
) {
    let mut b = base;
    for _d in 0..4 * inner_iters {
        let p2 = pix[b - 3 * xstride] as i32;
        let p1 = pix[b - 2 * xstride] as i32;
        let p0 = pix[b - xstride] as i32;
        let q0 = pix[b] as i32;
        let q1 = pix[b + xstride] as i32;
        let q2 = pix[b + 2 * xstride] as i32;
        if (p0 - q0).abs() < alpha
            && (p1 - p0).abs() < beta
            && (q1 - q0).abs() < beta
        {
            if (p0 - q0).abs() < ((alpha >> 2) + 2) {
                if (p2 - p0).abs() < beta {
                    let p3 = pix[b - 4 * xstride] as i32;
                    pix[b - xstride] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
                    pix[b - 2 * xstride] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
                    pix[b - 3 * xstride] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
                } else {
                    pix[b - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                }
                if (q2 - q0).abs() < beta {
                    let q3 = pix[b + 3 * xstride] as i32;
                    pix[b] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
                    pix[b + xstride] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
                    pix[b + 2 * xstride] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
                } else {
                    pix[b] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
                }
            } else {
                pix[b - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                pix[b] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
        }
        b += ystride;
    }
}

/// `h264_loop_filter_chroma`, shared body of the chroma filters.
fn chroma_filter_scalar(
    pix: &mut [u8],
    base: usize,
    xstride: usize,
    ystride: usize,
    inner_iters: usize,
    alpha: i32,
    beta: i32,
    tc0: &[i8],
) {
    debug_assert!(tc0.len() >= 4);
    let mut b = base;
    for i in 0..4 {
        let tc = ((tc0[i] as u32).wrapping_sub(1)).wrapping_add(1) as i32;
        if tc <= 0 {
            b += inner_iters * ystride;
            continue;
        }
        for _d in 0..inner_iters {
            let p0 = pix[b - xstride] as i32;
            let p1 = pix[b - 2 * xstride] as i32;
            let q0 = pix[b] as i32;
            let q1 = pix[b + xstride] as i32;
            if (p0 - q0).abs() < alpha
                && (p1 - p0).abs() < beta
                && (q1 - q0).abs() < beta
            {
                let delta = clip_i32((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
                pix[b - xstride] = clip_u8(p0 + delta);
                pix[b] = clip_u8(q0 - delta);
            }
            b += ystride;
        }
    }
}

/// `h264_loop_filter_chroma_intra`, shared body of the chroma intra filters.
fn chroma_intra_filter_scalar(
    pix: &mut [u8],
    base: usize,
    xstride: usize,
    ystride: usize,
    inner_iters: usize,
    alpha: i32,
    beta: i32,
) {
    let mut b = base;
    for _d in 0..4 * inner_iters {
        let p0 = pix[b - xstride] as i32;
        let p1 = pix[b - 2 * xstride] as i32;
        let q0 = pix[b] as i32;
        let q1 = pix[b + xstride] as i32;
        if (p0 - q0).abs() < alpha
            && (p1 - p0).abs() < beta
            && (q1 - q0).abs() < beta
        {
            pix[b - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            pix[b] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
        b += ystride;
    }
}

// ---------------------------------------------------------------- strength

/// `ff_h264_loop_filter_strength` — scalar transcription of the inlined C
/// (`check_mv` / `filter_mb_dir` in `libavcodec/h264_loopfilter.c`), which
/// is what `ff_h264_loop_filter_strength_mmxext` computes.
///
/// `bs[dir][edge][i]` is written for `dir` in 0..2, `edge` in 0..4,
/// `i` in 0..4 (64 `i16` total).
pub fn loop_filter_strength_scalar(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    ref_: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: i32,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: i32,
) {
    let ly: i32 = if field != 0 { 2 } else { 4 };
    let bidir = bidir != 0;
    // mv-difference flag: |dx| >= 4 || |dy| >= ly  (the C unsigned trick
    // `dx + 3 >= 7U` is exactly |dx| >= 4).
    let mv_diff = |a: [i16; 2], b: [i16; 2]| -> u8 {
        (((a[0] as i32 - b[0] as i32).abs() >= 4) | ((a[1] as i32 - b[1] as i32).abs() >= ly))
            as u8
    };
    // Per-block "refs/mvs differ" flag for the 4 blocks of one group.
    let group_mask = |b_idx: i32, d_idx: i32| -> [u8; 4] {
        let mut out = [0u8; 4];
        for i in 0..4usize {
            let b = (b_idx + 12 + i as i32) as usize;
            let bn = (b_idx + 12 + d_idx + i as i32) as usize;
            let same = ((ref_[0][b] != ref_[0][bn]) as u8)
                | mv_diff(mv[0][b], mv[0][bn])
                | if bidir {
                    ((ref_[1][b] != ref_[1][bn]) as u8) | mv_diff(mv[1][b], mv[1][bn])
                } else {
                    0
                };
            out[i] = if bidir {
                let cross = ((ref_[0][b] != ref_[1][bn]) as u8)
                    | ((ref_[1][b] != ref_[0][bn]) as u8)
                    | mv_diff(mv[0][b], mv[1][bn])
                    | mv_diff(mv[1][b], mv[0][bn]);
                same & cross
            } else {
                same
            };
        }
        out
    };
    for dir in [1usize, 0usize] {
        let edges_d = if dir == 1 { edges * 8 } else { 32 };
        let step_d = step * 8;
        let mask_mv = if dir == 1 { mask_mv1 * 8 } else { mask_mv0 * 8 };
        let d_idx = if dir == 1 { -8 } else { -1 };
        let mut prev = [0u8; 4];
        let mut b_idx = 0i32;
        while b_idx < edges_d {
            let m0 = if dir == 0 && (b_idx & mask_mv) != 0 {
                // mmxext reuses the previous group's mask (mask_dir != 0)
                prev
            } else if dir == 1 && (b_idx & mask_mv) != 0 {
                // mask_dir == 0: m0 is zeroed every iteration
                [0u8; 4]
            } else {
                prev = group_mask(b_idx, d_idx);
                prev
            };
            for i in 0..4usize {
                let nb = (b_idx + 12 + i as i32) as usize;
                let nbn = (b_idx + 12 + d_idx + i as i32) as usize;
                let nnz_or = (nnz[nb] | nnz[nbn]).min(1) << 1;
                bs[dir][(b_idx / 8) as usize][i] = nnz_or.max(m0[i].min(1)) as i16;
            }
            b_idx += step_d;
        }
    }
    // TRANSPOSE4x4W on each 4x4 i16 plane.
    for dir in 0..2 {
        let mut t = [[0i16; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                t[i][j] = bs[dir][j][i];
            }
        }
        bs[dir] = t;
    }
}

// ---------------------------------------------------------------- startcode

/// `ff_startcode_find_candidate_c` (`libavcodec/startcode.c`).
///
/// Returns the index of the first zero byte in `buf[..size]`, or `size` if
/// none.  The C version reads 8 bytes at a time past `size` (relying on
/// `AV_INPUT_BUFFER_PADDING_SIZE`); this port clamps the lookahead to the
/// slice, which is equivalent for the returned value.
pub fn startcode_find_candidate_scalar(buf: &[u8], size: i32) -> i32 {
    let size = size.max(0) as usize;
    let n = size.min(buf.len());
    // Literal C transcription.  The upstream 64-bit lookahead
    // `(~AV_RN64(buf+i) & (AV_RN64(buf+i) - 0x0101..)) & 0x8080..` only
    // accelerates the search for the first zero byte; the scalar loop below
    // returns the same index and is the oracle.
    let mut i = 0usize;
    while i < n {
        if buf[i] == 0 {
            break;
        }
        i += 1;
    }
    i as i32
}

// ================================================================ scalar HD

// ---------------------------------------------------------------- IDCT HD

/// `ff_h264_idct_add_9/10/12/14_c` (dctcoef = i32, pixel = u16).
pub fn idct_add_scalar_hd(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    block[0] = block[0].wrapping_add(1 << 5);
    for i in 0..4 {
        let z0 = block[i].wrapping_add(block[i + 8]) as u32;
        let z1 = block[i].wrapping_sub(block[i + 8]) as u32;
        let z2 = (block[i + 4] >> 1).wrapping_sub(block[i + 12]) as u32;
        let z3 = block[i + 4].wrapping_add(block[i + 12] >> 1) as u32;
        block[i] = z0.wrapping_add(z3) as i32;
        block[i + 4] = z1.wrapping_add(z2) as i32;
        block[i + 8] = z1.wrapping_sub(z2) as i32;
        block[i + 12] = z0.wrapping_sub(z3) as i32;
    }
    for i in 0..4 {
        let z0 = block[4 * i].wrapping_add(block[4 * i + 2]) as u32;
        let z1 = block[4 * i].wrapping_sub(block[4 * i + 2]) as u32;
        let z2 = (block[4 * i + 1] >> 1).wrapping_sub(block[4 * i + 3]) as u32;
        let z3 = block[4 * i + 1].wrapping_add(block[4 * i + 3] >> 1) as u32;
        dst[i] = clip_uhd(dst[i] as i32 + ((z0.wrapping_add(z3) as i32) >> 6), bit_depth);
        dst[i + stride] =
            clip_uhd(dst[i + stride] as i32 + ((z1.wrapping_add(z2) as i32) >> 6), bit_depth);
        dst[i + 2 * stride] =
            clip_uhd(dst[i + 2 * stride] as i32 + ((z1.wrapping_sub(z2) as i32) >> 6), bit_depth);
        dst[i + 3 * stride] =
            clip_uhd(dst[i + 3 * stride] as i32 + ((z0.wrapping_sub(z3) as i32) >> 6), bit_depth);
    }
    block[..16].fill(0);
}

/// `ff_h264_idct8_add_9/10/12/14_c`.
pub fn idct8_add_scalar_hd(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    block[0] = block[0].wrapping_add(32);
    for i in 0..8 {
        let a0 = block[i].wrapping_add(block[i + 32]) as u32;
        let a2 = block[i].wrapping_sub(block[i + 32]) as u32;
        let a4 = (block[i + 16] >> 1).wrapping_sub(block[i + 48]) as u32;
        let a6 = (block[i + 48] >> 1).wrapping_add(block[i + 16]) as u32;
        let b0 = a0.wrapping_add(a6);
        let b2 = a2.wrapping_add(a4);
        let b4 = a2.wrapping_sub(a4);
        let b6 = a0.wrapping_sub(a6);
        let a1 = (0u32)
            .wrapping_sub(block[i + 24] as u32)
            .wrapping_add(block[i + 40] as u32)
            .wrapping_sub(block[i + 56] as u32)
            .wrapping_sub((block[i + 56] >> 1) as u32);
        let a3 = (block[i + 8] as u32)
            .wrapping_add(block[i + 56] as u32)
            .wrapping_sub(block[i + 24] as u32)
            .wrapping_sub((block[i + 24] >> 1) as u32);
        let a5 = (0u32)
            .wrapping_sub(block[i + 8] as u32)
            .wrapping_add(block[i + 56] as u32)
            .wrapping_add(block[i + 40] as u32)
            .wrapping_add((block[i + 40] >> 1) as u32);
        let a7 = (block[i + 24] as u32)
            .wrapping_add(block[i + 40] as u32)
            .wrapping_add(block[i + 8] as u32)
            .wrapping_add((block[i + 8] >> 1) as u32);
        let b1 = ((a7 as i32 >> 2) as u32).wrapping_add(a1);
        let b3 = a3.wrapping_add((a5 as i32 >> 2) as u32);
        let b5 = ((a3 as i32 >> 2) as u32).wrapping_sub(a5);
        let b7 = a7.wrapping_sub((a1 as i32 >> 2) as u32);
        block[i] = b0.wrapping_add(b7) as i32;
        block[i + 56] = b0.wrapping_sub(b7) as i32;
        block[i + 8] = b2.wrapping_add(b5) as i32;
        block[i + 48] = b2.wrapping_sub(b5) as i32;
        block[i + 16] = b4.wrapping_add(b3) as i32;
        block[i + 40] = b4.wrapping_sub(b3) as i32;
        block[i + 24] = b6.wrapping_add(b1) as i32;
        block[i + 32] = b6.wrapping_sub(b1) as i32;
    }
    for i in 0..8 {
        let a0 = block[i * 8].wrapping_add(block[i * 8 + 4]) as u32;
        let a2 = block[i * 8].wrapping_sub(block[i * 8 + 4]) as u32;
        let a4 = (block[i * 8 + 2] >> 1).wrapping_sub(block[i * 8 + 6]) as u32;
        let a6 = (block[i * 8 + 6] >> 1).wrapping_add(block[i * 8 + 2]) as u32;
        let b0 = a0.wrapping_add(a6);
        let b2 = a2.wrapping_add(a4);
        let b4 = a2.wrapping_sub(a4);
        let b6 = a0.wrapping_sub(a6);
        let a1 = (0u32)
            .wrapping_sub(block[i * 8 + 3] as u32)
            .wrapping_add(block[i * 8 + 5] as u32)
            .wrapping_sub(block[i * 8 + 7] as u32)
            .wrapping_sub((block[i * 8 + 7] >> 1) as u32);
        let a3 = (block[i * 8 + 1] as u32)
            .wrapping_add(block[i * 8 + 7] as u32)
            .wrapping_sub(block[i * 8 + 3] as u32)
            .wrapping_sub((block[i * 8 + 3] >> 1) as u32);
        let a5 = (0u32)
            .wrapping_sub(block[i * 8 + 1] as u32)
            .wrapping_add(block[i * 8 + 7] as u32)
            .wrapping_add(block[i * 8 + 5] as u32)
            .wrapping_add((block[i * 8 + 5] >> 1) as u32);
        let a7 = (block[i * 8 + 3] as u32)
            .wrapping_add(block[i * 8 + 5] as u32)
            .wrapping_add(block[i * 8 + 1] as u32)
            .wrapping_add((block[i * 8 + 1] >> 1) as u32);
        let b1 = ((a7 as i32 >> 2) as u32).wrapping_add(a1);
        let b3 = a3.wrapping_add((a5 as i32 >> 2) as u32);
        let b5 = ((a3 as i32 >> 2) as u32).wrapping_sub(a5);
        let b7 = a7.wrapping_sub((a1 as i32 >> 2) as u32);
        dst[i] = clip_uhd(dst[i] as i32 + ((b0.wrapping_add(b7) as i32) >> 6), bit_depth);
        dst[i + stride] =
            clip_uhd(dst[i + stride] as i32 + ((b2.wrapping_add(b5) as i32) >> 6), bit_depth);
        dst[i + 2 * stride] =
            clip_uhd(dst[i + 2 * stride] as i32 + ((b4.wrapping_add(b3) as i32) >> 6), bit_depth);
        dst[i + 3 * stride] =
            clip_uhd(dst[i + 3 * stride] as i32 + ((b6.wrapping_add(b1) as i32) >> 6), bit_depth);
        dst[i + 4 * stride] =
            clip_uhd(dst[i + 4 * stride] as i32 + ((b6.wrapping_sub(b1) as i32) >> 6), bit_depth);
        dst[i + 5 * stride] =
            clip_uhd(dst[i + 5 * stride] as i32 + ((b4.wrapping_sub(b3) as i32) >> 6), bit_depth);
        dst[i + 6 * stride] =
            clip_uhd(dst[i + 6 * stride] as i32 + ((b2.wrapping_sub(b5) as i32) >> 6), bit_depth);
        dst[i + 7 * stride] =
            clip_uhd(dst[i + 7 * stride] as i32 + ((b0.wrapping_sub(b7) as i32) >> 6), bit_depth);
    }
    block[..64].fill(0);
}

/// `ff_h264_idct_dc_add_9/10/12/14_c`.
pub fn idct_dc_add_scalar_hd(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    let dc = (block[0].wrapping_add(32)) >> 6;
    block[0] = 0;
    for row in 0..4 {
        for i in 0..4 {
            dst[row * stride + i] = clip_uhd(dst[row * stride + i] as i32 + dc, bit_depth);
        }
    }
}

/// `ff_h264_idct8_dc_add_9/10/12/14_c`.
pub fn idct8_dc_add_scalar_hd(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    let dc = (block[0].wrapping_add(32)) >> 6;
    block[0] = 0;
    for row in 0..8 {
        for i in 0..8 {
            dst[row * stride + i] = clip_uhd(dst[row * stride + i] as i32 + dc, bit_depth);
        }
    }
}

/// `ff_h264_idct_add16_9/10/12/14_c`.
pub fn idct_add16_scalar_hd(
    dst: &mut [u16],
    block_offset: &[i32],
    block: &mut [i32],
    stride: usize,
    nnzc: &[u8],
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 256);
    debug_assert!(block_offset.len() >= 16);
    debug_assert!(nnzc.len() >= 40);
    for i in 0..16 {
        let nnz = nnzc[H264_SCAN8[i] as usize];
        if nnz != 0 {
            let off = block_offset[i] as usize;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = &mut dst[off..];
            if nnz == 1 && b[0] != 0 {
                idct_dc_add_scalar_hd(d, b, stride, bit_depth);
            } else {
                idct_add_scalar_hd(d, b, stride, bit_depth);
            }
        }
    }
}

/// `ff_h264_idct_add16intra_9/10/12/14_c`.
pub fn idct_add16intra_scalar_hd(
    dst: &mut [u16],
    block_offset: &[i32],
    block: &mut [i32],
    stride: usize,
    nnzc: &[u8],
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 256);
    debug_assert!(block_offset.len() >= 16);
    debug_assert!(nnzc.len() >= 40);
    for i in 0..16 {
        let off = block_offset[i] as usize;
        let b = &mut block[i * 16..i * 16 + 16];
        let d = &mut dst[off..];
        if nnzc[H264_SCAN8[i] as usize] != 0 {
            idct_add_scalar_hd(d, b, stride, bit_depth);
        } else if b[0] != 0 {
            idct_dc_add_scalar_hd(d, b, stride, bit_depth);
        }
    }
}

/// `ff_h264_idct8_add4_9/10/12/14_c`.
pub fn idct8_add4_scalar_hd(
    dst: &mut [u16],
    block_offset: &[i32],
    block: &mut [i32],
    stride: usize,
    nnzc: &[u8],
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 256);
    debug_assert!(block_offset.len() >= 16);
    debug_assert!(nnzc.len() >= 40);
    for i in (0..16).step_by(4) {
        let nnz = nnzc[H264_SCAN8[i] as usize];
        if nnz != 0 {
            let off = block_offset[i] as usize;
            let b = &mut block[i * 16..i * 16 + 64];
            let d = &mut dst[off..];
            if nnz == 1 && b[0] != 0 {
                idct8_dc_add_scalar_hd(d, b, stride, bit_depth);
            } else {
                idct8_add_scalar_hd(d, b, stride, bit_depth);
            }
        }
    }
}

/// `ff_h264_idct_add8_9/10/12/14_c`.
pub fn idct_add8_scalar_hd(
    dest0: &mut [u16],
    dest1: &mut [u16],
    block_offset: &[i32],
    block: &mut [i32],
    stride: usize,
    nnzc: &[u8],
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 576);
    debug_assert!(block_offset.len() >= 36);
    debug_assert!(nnzc.len() >= 120);
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let off = block_offset[i] as usize;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = if j == 1 {
                &mut dest0[off..]
            } else {
                &mut dest1[off..]
            };
            if nnzc[H264_SCAN8[i] as usize] != 0 {
                idct_add_scalar_hd(d, b, stride, bit_depth);
            } else if b[0] != 0 {
                idct_dc_add_scalar_hd(d, b, stride, bit_depth);
            }
        }
    }
}

/// `ff_h264_idct_add8_422_9/10/12/14_c`.
pub fn idct_add8_422_scalar_hd(
    dest0: &mut [u16],
    dest1: &mut [u16],
    block_offset: &[i32],
    block: &mut [i32],
    stride: usize,
    nnzc: &[u8],
    bit_depth: u32,
) {
    debug_assert!(block.len() >= 640);
    debug_assert!(block_offset.len() >= 44);
    debug_assert!(nnzc.len() >= 120);
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let off = block_offset[i] as usize;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = if j == 1 {
                &mut dest0[off..]
            } else {
                &mut dest1[off..]
            };
            if nnzc[H264_SCAN8[i] as usize] != 0 {
                idct_add_scalar_hd(d, b, stride, bit_depth);
            } else if b[0] != 0 {
                idct_dc_add_scalar_hd(d, b, stride, bit_depth);
            }
        }
    }
    for j in 1..3 {
        for i in j * 16 + 4..j * 16 + 8 {
            let off = block_offset[i + 4] as usize;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = if j == 1 {
                &mut dest0[off..]
            } else {
                &mut dest1[off..]
            };
            if nnzc[H264_SCAN8[i + 4] as usize] != 0 {
                idct_add_scalar_hd(d, b, stride, bit_depth);
            } else if b[0] != 0 {
                idct_dc_add_scalar_hd(d, b, stride, bit_depth);
            }
        }
    }
}

/// `ff_h264_luma_dc_dequant_idct_9/10/12/14_c`.
pub fn luma_dc_dequant_idct_scalar_hd(output: &mut [i16], input: &[i16], qmul: i32) {
    // Identical body to the 8-bit version: the template is shared, only the
    // FUNCC2 suffix (PIXELSIZE) differs.
    luma_dc_dequant_idct_scalar(output, input, qmul)
}

/// `ff_h264_chroma_dc_dequant_idct_9/10/12/14_c`.
pub fn chroma_dc_dequant_idct_scalar_hd(block: &mut [i16], qmul: i32) {
    chroma_dc_dequant_idct_scalar(block, qmul)
}

/// `ff_h264_chroma422_dc_dequant_idct_9/10/12/14_c`.
pub fn chroma422_dc_dequant_idct_scalar_hd(block: &mut [i16], qmul: i32) {
    chroma422_dc_dequant_idct_scalar(block, qmul)
}

// ---------------------------------------------------------------- addpx HD

/// `ff_h264_add_pixels4_16_c` (BIT_DEPTH 9..16, dctcoef = i32).
pub fn add_pixels4_clear_scalar_hd(dst: &mut [u16], block: &mut [i32], stride: usize) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    for row in 0..4 {
        for i in 0..4 {
            let v = (dst[row * stride + i] as u32).wrapping_add(block[row * 4 + i] as u32);
            dst[row * stride + i] = v as u16;
        }
    }
    block[..16].fill(0);
}

/// `ff_h264_add_pixels8_16_c`.
pub fn add_pixels8_clear_scalar_hd(dst: &mut [u16], block: &mut [i32], stride: usize) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    for row in 0..8 {
        for i in 0..8 {
            let v = (dst[row * stride + i] as u32).wrapping_add(block[row * 8 + i] as u32);
            dst[row * stride + i] = v as u16;
        }
    }
    block[..64].fill(0);
}

// ---------------------------------------------------------------- weight HD

/// `weight_h264_pixels16_16_c` (BIT_DEPTH 9..16).
pub fn weight_pixels16_scalar_hd(
    dst: &mut [u16],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
    bit_depth: u32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 16);
    let mut off =
        (offset as u32).wrapping_shl((log2_denom + bit_depth as i32 - 8) as u32) as i32;
    if log2_denom != 0 {
        off = off.wrapping_add(1 << (log2_denom - 1));
    }
    let max = (1i32 << bit_depth) - 1;
    for row in 0..height {
        for x in 0..16 {
            let v = (dst[row * stride + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off)
                >> log2_denom;
            dst[row * stride + x] = v.clamp(0, max) as u16;
        }
    }
}

/// `weight_h264_pixels8_16_c`.
pub fn weight_pixels8_scalar_hd(
    dst: &mut [u16],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
    bit_depth: u32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 8);
    let mut off =
        (offset as u32).wrapping_shl((log2_denom + bit_depth as i32 - 8) as u32) as i32;
    if log2_denom != 0 {
        off = off.wrapping_add(1 << (log2_denom - 1));
    }
    let max = (1i32 << bit_depth) - 1;
    for row in 0..height {
        for x in 0..8 {
            let v = (dst[row * stride + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off)
                >> log2_denom;
            dst[row * stride + x] = v.clamp(0, max) as u16;
        }
    }
}

/// `weight_h264_pixels4_16_c`.
pub fn weight_pixels4_scalar_hd(
    dst: &mut [u16],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
    bit_depth: u32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 4);
    let mut off =
        (offset as u32).wrapping_shl((log2_denom + bit_depth as i32 - 8) as u32) as i32;
    if log2_denom != 0 {
        off = off.wrapping_add(1 << (log2_denom - 1));
    }
    let max = (1i32 << bit_depth) - 1;
    for row in 0..height {
        for x in 0..4 {
            let v = (dst[row * stride + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off)
                >> log2_denom;
            dst[row * stride + x] = v.clamp(0, max) as u16;
        }
    }
}

/// `weight_h264_pixels2_16_c`.
pub fn weight_pixels2_scalar_hd(
    dst: &mut [u16],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
    bit_depth: u32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 2);
    let mut off =
        (offset as u32).wrapping_shl((log2_denom + bit_depth as i32 - 8) as u32) as i32;
    if log2_denom != 0 {
        off = off.wrapping_add(1 << (log2_denom - 1));
    }
    let max = (1i32 << bit_depth) - 1;
    for row in 0..height {
        for x in 0..2 {
            let v = (dst[row * stride + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off)
                >> log2_denom;
            dst[row * stride + x] = v.clamp(0, max) as u16;
        }
    }
}

/// `biweight_h264_pixels16_16_c`.
pub fn biweight_pixels16_scalar_hd(
    dst: &mut [u16],
    src: &[u16],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
    bit_depth: u32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 16);
    debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + 16);
    let off = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl((log2_denom + bit_depth as i32 - 8) as u32) as i32;
    let max = (1i32 << bit_depth) - 1;
    for row in 0..height {
        for x in 0..16 {
            let v = (src[row * stride + x] as i32)
                .wrapping_mul(weights)
                .wrapping_add((dst[row * stride + x] as i32).wrapping_mul(weightd))
                .wrapping_add(off)
                >> (log2_denom + 1);
            dst[row * stride + x] = v.clamp(0, max) as u16;
        }
    }
}

/// `biweight_h264_pixels8_16_c`.
pub fn biweight_pixels8_scalar_hd(
    dst: &mut [u16],
    src: &[u16],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
    bit_depth: u32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 8);
    debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + 8);
    let off = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl((log2_denom + bit_depth as i32 - 8) as u32) as i32;
    let max = (1i32 << bit_depth) - 1;
    for row in 0..height {
        for x in 0..8 {
            let v = (src[row * stride + x] as i32)
                .wrapping_mul(weights)
                .wrapping_add((dst[row * stride + x] as i32).wrapping_mul(weightd))
                .wrapping_add(off)
                >> (log2_denom + 1);
            dst[row * stride + x] = v.clamp(0, max) as u16;
        }
    }
}

/// `biweight_h264_pixels4_16_c`.
pub fn biweight_pixels4_scalar_hd(
    dst: &mut [u16],
    src: &[u16],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
    bit_depth: u32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 4);
    debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + 4);
    let off = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl((log2_denom + bit_depth as i32 - 8) as u32) as i32;
    let max = (1i32 << bit_depth) - 1;
    for row in 0..height {
        for x in 0..4 {
            let v = (src[row * stride + x] as i32)
                .wrapping_mul(weights)
                .wrapping_add((dst[row * stride + x] as i32).wrapping_mul(weightd))
                .wrapping_add(off)
                >> (log2_denom + 1);
            dst[row * stride + x] = v.clamp(0, max) as u16;
        }
    }
}

/// `biweight_h264_pixels2_16_c`.
pub fn biweight_pixels2_scalar_hd(
    dst: &mut [u16],
    src: &[u16],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
    bit_depth: u32,
) {
    debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + 2);
    debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + 2);
    let off = (((offset.wrapping_add(1)) | 1) as u32)
        .wrapping_shl((log2_denom + bit_depth as i32 - 8) as u32) as i32;
    let max = (1i32 << bit_depth) - 1;
    for row in 0..height {
        for x in 0..2 {
            let v = (src[row * stride + x] as i32)
                .wrapping_mul(weights)
                .wrapping_add((dst[row * stride + x] as i32).wrapping_mul(weightd))
                .wrapping_add(off)
                >> (log2_denom + 1);
            dst[row * stride + x] = v.clamp(0, max) as u16;
        }
    }
}

// ---------------------------------------------------------------- deblock HD

/// `h264_loop_filter_luma` for BIT_DEPTH > 8 (pixel = u16, alpha/beta/tc0
/// shifted by `bit_depth - 8`).
fn luma_filter_scalar_hd(
    pix: &mut [u16],
    base: usize,
    xstride: usize,
    ystride: usize,
    inner_iters: usize,
    alpha: i32,
    beta: i32,
    tc0: &[i8],
    bit_depth: u32,
) {
    debug_assert!(tc0.len() >= 4);
    let shift = bit_depth as i32 - 8;
    let alpha = alpha << shift;
    let beta = beta << shift;
    let max = (1i32 << bit_depth) - 1;
    let clip = |x: i32| x.clamp(0, max) as u16;
    let mut b = base;
    for i in 0..4 {
        let tc_orig = (tc0[i] as i32) << shift;
        if tc_orig < 0 {
            b += inner_iters * ystride;
            continue;
        }
        for _d in 0..inner_iters {
            let p0 = pix[b - xstride] as i32;
            let p1 = pix[b - 2 * xstride] as i32;
            let p2 = pix[b - 3 * xstride] as i32;
            let q0 = pix[b] as i32;
            let q1 = pix[b + xstride] as i32;
            let q2 = pix[b + 2 * xstride] as i32;
            if (p0 - q0).abs() < alpha
                && (p1 - p0).abs() < beta
                && (q1 - q0).abs() < beta
            {
                let mut tc = tc_orig;
                if (p2 - p0).abs() < beta {
                    if tc_orig != 0 {
                        let avg = (p0 + q0 + 1) >> 1;
                        let y = ((p2 + avg) >> 1) - p1;
                        pix[b - 2 * xstride] = (p1 + clip_i32(y, -tc_orig, tc_orig)) as u16;
                    }
                    tc += 1;
                }
                if (q2 - q0).abs() < beta {
                    if tc_orig != 0 {
                        let avg = (p0 + q0 + 1) >> 1;
                        let y = ((q2 + avg) >> 1) - q1;
                        pix[b + xstride] = (q1 + clip_i32(y, -tc_orig, tc_orig)) as u16;
                    }
                    tc += 1;
                }
                let i_delta = clip_i32((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
                pix[b - xstride] = clip(p0 + i_delta);
                pix[b] = clip(q0 - i_delta);
            }
            b += ystride;
        }
    }
}

/// `h264_loop_filter_luma_intra` for BIT_DEPTH > 8.
fn luma_intra_filter_scalar_hd(
    pix: &mut [u16],
    base: usize,
    xstride: usize,
    ystride: usize,
    inner_iters: usize,
    alpha: i32,
    beta: i32,
    bit_depth: u32,
) {
    let shift = bit_depth as i32 - 8;
    let alpha = alpha << shift;
    let beta = beta << shift;
    let mut b = base;
    for _d in 0..4 * inner_iters {
        let p2 = pix[b - 3 * xstride] as i32;
        let p1 = pix[b - 2 * xstride] as i32;
        let p0 = pix[b - xstride] as i32;
        let q0 = pix[b] as i32;
        let q1 = pix[b + xstride] as i32;
        let q2 = pix[b + 2 * xstride] as i32;
        if (p0 - q0).abs() < alpha
            && (p1 - p0).abs() < beta
            && (q1 - q0).abs() < beta
        {
            if (p0 - q0).abs() < ((alpha >> 2) + 2) {
                if (p2 - p0).abs() < beta {
                    let p3 = pix[b - 4 * xstride] as i32;
                    pix[b - xstride] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u16;
                    pix[b - 2 * xstride] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u16;
                    pix[b - 3 * xstride] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u16;
                } else {
                    pix[b - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16;
                }
                if (q2 - q0).abs() < beta {
                    let q3 = pix[b + 3 * xstride] as i32;
                    pix[b] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u16;
                    pix[b + xstride] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u16;
                    pix[b + 2 * xstride] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u16;
                } else {
                    pix[b] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16;
                }
            } else {
                pix[b - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16;
                pix[b] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16;
            }
        }
        b += ystride;
    }
}

/// `h264_loop_filter_chroma` for BIT_DEPTH > 8.
fn chroma_filter_scalar_hd(
    pix: &mut [u16],
    base: usize,
    xstride: usize,
    ystride: usize,
    inner_iters: usize,
    alpha: i32,
    beta: i32,
    tc0: &[i8],
    bit_depth: u32,
) {
    debug_assert!(tc0.len() >= 4);
    let shift = bit_depth as i32 - 8;
    let alpha = alpha << shift;
    let beta = beta << shift;
    let max = (1i32 << bit_depth) - 1;
    let clip = |x: i32| x.clamp(0, max) as u16;
    let mut b = base;
    for i in 0..4 {
        let tc = (((tc0[i] as u32).wrapping_sub(1)) << shift).wrapping_add(1) as i32;
        if tc <= 0 {
            b += inner_iters * ystride;
            continue;
        }
        for _d in 0..inner_iters {
            let p0 = pix[b - xstride] as i32;
            let p1 = pix[b - 2 * xstride] as i32;
            let q0 = pix[b] as i32;
            let q1 = pix[b + xstride] as i32;
            if (p0 - q0).abs() < alpha
                && (p1 - p0).abs() < beta
                && (q1 - q0).abs() < beta
            {
                let delta = clip_i32((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
                pix[b - xstride] = clip(p0 + delta);
                pix[b] = clip(q0 - delta);
            }
            b += ystride;
        }
    }
}

/// `h264_loop_filter_chroma_intra` for BIT_DEPTH > 8.
fn chroma_intra_filter_scalar_hd(
    pix: &mut [u16],
    base: usize,
    xstride: usize,
    ystride: usize,
    inner_iters: usize,
    alpha: i32,
    beta: i32,
    bit_depth: u32,
) {
    let shift = bit_depth as i32 - 8;
    let alpha = alpha << shift;
    let beta = beta << shift;
    let max = (1i32 << bit_depth) - 1;
    let mut b = base;
    for _d in 0..4 * inner_iters {
        let p0 = pix[b - xstride] as i32;
        let p1 = pix[b - 2 * xstride] as i32;
        let q0 = pix[b] as i32;
        let q1 = pix[b + xstride] as i32;
        if (p0 - q0).abs() < alpha
            && (p1 - p0).abs() < beta
            && (q1 - q0).abs() < beta
        {
            pix[b - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2).clamp(0, max) as u16;
            pix[b] = ((2 * q1 + q0 + p1 + 2) >> 2).clamp(0, max) as u16;
        }
        b += ystride;
    }
}

// ================================================================ SIMD placeholder
// SIMD kernels and dispatch are appended below.

// ================================================================ SIMD helpers

/// Extract the low 16 bits of each of the 4 `i32` lanes (exact `i32` ->
/// `i16` truncation, unlike the saturating `packssdw`).  Result in the low
/// 64 bits.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn pack_i32_to_i16_lo(v: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 is available (target_feature).
    unsafe {
        let mask = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
        _mm_shuffle_epi8(v, mask)
    }
}

/// Sign-extend 4 `i16` lanes (low 64 bits) to 4 `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn sext_i16_to_i32(v: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available.
    unsafe {
        let sign = _mm_srai_epi16(v, 15);
        _mm_unpacklo_epi16(v, sign)
    }
}

/// Sign-extend 8 `i16` lanes to two 4-`i32`-lane registers (lo/hi).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn sext_i16x8_to_i32(
    v: core::arch::x86_64::__m128i,
) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available.
    unsafe {
        let sign = _mm_srai_epi16(v, 15);
        (_mm_unpacklo_epi16(v, sign), _mm_unpackhi_epi16(v, sign))
    }
}

/// 4x4 `i32` transpose: returns the columns `[a0 b0 c0 d0], [a1 b1 c1 d1],
/// ...`.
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
    // SAFETY: SSE2 is available (target_feature).
    unsafe {
        let t0 = _mm_unpacklo_epi32(a, b);
        let t1 = _mm_unpacklo_epi32(c, d);
        let t2 = _mm_unpackhi_epi32(a, b);
        let t3 = _mm_unpackhi_epi32(c, d);
        (
            _mm_unpacklo_epi64(t0, t1),
            _mm_unpackhi_epi64(t0, t1),
            _mm_unpacklo_epi64(t2, t3),
            _mm_unpackhi_epi64(t2, t3),
        )
    }
}

/// Load 4 bytes as 4 zero-extended `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load4_u8_as_i32(p: *const u8) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 4 readable bytes.
    unsafe {
        let x = _mm_cvtsi32_si128((p as *const i32).read_unaligned());
        let z = _mm_setzero_si128();
        let w = _mm_unpacklo_epi8(x, z);
        _mm_unpacklo_epi16(w, z)
    }
}

/// Load 8 bytes as 8 zero-extended `i32` lanes (two registers).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load8_u8_as_i32(
    p: *const u8,
) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 8 readable bytes.
    unsafe {
        let x = _mm_loadl_epi64(p as *const __m128i);
        let z = _mm_setzero_si128();
        let w = _mm_unpacklo_epi8(x, z);
        (_mm_unpacklo_epi16(w, z), _mm_unpackhi_epi16(w, z))
    }
}

/// Clip 4 `i32` lanes to `[0,255]` and store the low 4 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store4_clip_u8(p: *mut u8, v: core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 4 writable bytes; the packs saturate exactly
    // like `av_clip_pixel` (the intermediate range fits `i16`).
    unsafe {
        let w = _mm_packs_epi32(v, v);
        let b = _mm_packus_epi16(w, w);
        _mm_storeu_si32(p, b);
    }
}

/// Variable arithmetic shift right of 4 `i32` lanes (SSE2 `psrad` with an
/// xmm count).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn srai32_var(v: core::arch::x86_64::__m128i, sh: i32) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 is available; the count is taken modulo 32 by hardware
    // (the C reference is UB for counts >= 32; `log2_denom <= 31`).
    unsafe {
        let c = _mm_cvtsi32_si128(sh);
        _mm_sra_epi32(v, c)
    }
}

// ================================================================ SSE2 (8-bit)

/// `ff_h264_idct_add_8_sse2` (widened to 32-bit lanes; see module docs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn idct_add_sse2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, 16 coefficients and a dst covering
    // 3*stride+4 bytes.  The widened 32-bit lanes reproduce the C reference's
    // `unsigned` arithmetic and the `i16` store truncation between passes.
    unsafe {
        let b = block.as_mut_ptr();
        let z = _mm_setzero_si128();
        // Sign-extend the i16 coefficients: the C reads them as signed, and
        // the `>>1` in the butterfly is an arithmetic shift (zero-extension
        // would shift the wrong value for negative coefficients).
        let a = sext_i16_to_i32(_mm_loadl_epi64(b as *const __m128i));
        let r1 = sext_i16_to_i32(_mm_loadl_epi64(b.add(4) as *const __m128i));
        let c = sext_i16_to_i32(_mm_loadl_epi64(b.add(8) as *const __m128i));
        let d = sext_i16_to_i32(_mm_loadl_epi64(b.add(12) as *const __m128i));
        let _ = z;
        // C: block[0] += 1 << 5 (DC rounding) before the transform.
        let a = _mm_add_epi32(a, _mm_setr_epi32(32, 0, 0, 0));
        // pass 1 (columns)
        let z0 = _mm_add_epi32(a, c);
        let z1 = _mm_sub_epi32(a, c);
        let z2 = _mm_sub_epi32(_mm_srai_epi32(r1, 1), d);
        let z3 = _mm_add_epi32(r1, _mm_srai_epi32(d, 1));
        let o0 = _mm_add_epi32(z0, z3);
        let o1 = _mm_add_epi32(z1, z2);
        let o2 = _mm_sub_epi32(z1, z2);
        let o3 = _mm_sub_epi32(z0, z3);
        // C stores back into the i16 block: truncate exactly.
        let o0 = sext_i16_to_i32(pack_i32_to_i16_lo(o0));
        let o1 = sext_i16_to_i32(pack_i32_to_i16_lo(o1));
        let o2 = sext_i16_to_i32(pack_i32_to_i16_lo(o2));
        let o3 = sext_i16_to_i32(pack_i32_to_i16_lo(o3));
        // transpose, pass 2 (rows)
        let (t0, t1, t2, t3) = transpose4x4_i32(o0, o1, o2, o3);
        let z0 = _mm_add_epi32(t0, t2);
        let z1 = _mm_sub_epi32(t0, t2);
        let z2 = _mm_sub_epi32(_mm_srai_epi32(t1, 1), t3);
        let z3 = _mm_add_epi32(t1, _mm_srai_epi32(t3, 1));
        let o0 = _mm_srai_epi32(_mm_add_epi32(z0, z3), 6);
        let o1 = _mm_srai_epi32(_mm_add_epi32(z1, z2), 6);
        let o2 = _mm_srai_epi32(_mm_sub_epi32(z1, z2), 6);
        let o3 = _mm_srai_epi32(_mm_sub_epi32(z0, z3), 6);
        // pass 2 already yields the output rows (the inter-pass transpose
        // plus the two butterflies is the separable 2D IDCT); store directly.
        let p = dst.as_mut_ptr();
        for (row, v) in [(0usize, o0), (1, o1), (2, o2), (3, o3)] {
            let q = p.add(row * stride);
            let dv = load4_u8_as_i32(q);
            store4_clip_u8(q, _mm_add_epi32(dv, v));
        }
        _mm_storeu_si128(b as *mut __m128i, z);
        _mm_storeu_si128(b.add(8) as *mut __m128i, z);
    }
}

/// `ff_h264_idct_add_8_avx2`.
///
/// The 4x4 IDCT has only 4 lanes of parallelism, so AVX2 cannot widen it;
/// this path delegates to the SSSE3 kernel (AVX2 implies SSSE3).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn idct_add_avx2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    // SAFETY: AVX2 implies SSSE3; the caller guarantees 16 coefficients and
    // a dst covering 3*stride+4 bytes (see `idct_add_sse2`).
    unsafe { idct_add_sse2(dst, block, stride) }
}

/// 8-point 1D H.264 IDCT butterfly on 8 registers of 4 `i32` lanes (SSE2).
///
/// The transform is element-wise across lanes, so the 8 inputs may be any
/// 4-lane grouping (columns for pass 1, rows for pass 2).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn butterfly8_sse2(
    r: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; pure register arithmetic.
    unsafe {
        let (r0, r1, r2, r3, r4, r5, r6, r7) =
            (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        let a0 = _mm_add_epi32(r0, r4);
        let a2 = _mm_sub_epi32(r0, r4);
        let a4 = _mm_sub_epi32(_mm_srai_epi32(r2, 1), r6);
        let a6 = _mm_add_epi32(_mm_srai_epi32(r6, 1), r2);
        let b0 = _mm_add_epi32(a0, a6);
        let b2 = _mm_add_epi32(a2, a4);
        let b4 = _mm_sub_epi32(a2, a4);
        let b6 = _mm_sub_epi32(a0, a6);
        let a1 = _mm_sub_epi32(_mm_sub_epi32(_mm_sub_epi32(r5, r3), r7), _mm_srai_epi32(r7, 1));
        let a3 = _mm_sub_epi32(_mm_sub_epi32(_mm_add_epi32(r1, r7), r3), _mm_srai_epi32(r3, 1));
        let a5 = _mm_add_epi32(_mm_add_epi32(_mm_sub_epi32(r7, r1), r5), _mm_srai_epi32(r5, 1));
        let a7 = _mm_add_epi32(_mm_add_epi32(_mm_add_epi32(r3, r5), r1), _mm_srai_epi32(r1, 1));
        let b1 = _mm_add_epi32(_mm_srai_epi32(a7, 2), a1);
        let b3 = _mm_add_epi32(a3, _mm_srai_epi32(a5, 2));
        let b5 = _mm_sub_epi32(_mm_srai_epi32(a3, 2), a5);
        let b7 = _mm_sub_epi32(a7, _mm_srai_epi32(a1, 2));
        [
            _mm_add_epi32(b0, b7),
            _mm_add_epi32(b2, b5),
            _mm_add_epi32(b4, b3),
            _mm_add_epi32(b6, b1),
            _mm_sub_epi32(b6, b1),
            _mm_sub_epi32(b4, b3),
            _mm_sub_epi32(b2, b5),
            _mm_sub_epi32(b0, b7),
        ]
    }
}

/// Transpose an 8x8 `i32` matrix held as 16 registers (row `k` =
/// `r[2k]`/`r[2k+1]`, low/high 4 lanes).  Returns
/// `[col0_lo, col0_hi, col1_lo, col1_hi, ..., col7_lo, col7_hi]` where
/// `colc_lo` = rows 0..3 and `colc_hi` = rows 4..7.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x8_i32_16(
    r: [core::arch::x86_64::__m128i; 16],
) -> [core::arch::x86_64::__m128i; 16] {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; pure register arithmetic.
    unsafe {
        let mut out = [_mm_setzero_si128(); 16];
        for half in 0..2 {
            // L[k] = row k of this 4-column half (r[2k] = lo, r[2k+1] = hi)
            let l = [
                r[half],
                r[2 + half],
                r[4 + half],
                r[6 + half],
                r[8 + half],
                r[10 + half],
                r[12 + half],
                r[14 + half],
            ];
            let t0 = _mm_unpacklo_epi32(l[0], l[1]);
            let t1 = _mm_unpackhi_epi32(l[0], l[1]);
            let t2 = _mm_unpacklo_epi32(l[2], l[3]);
            let t3 = _mm_unpackhi_epi32(l[2], l[3]);
            let t4 = _mm_unpacklo_epi32(l[4], l[5]);
            let t5 = _mm_unpackhi_epi32(l[4], l[5]);
            let t6 = _mm_unpacklo_epi32(l[6], l[7]);
            let t7 = _mm_unpackhi_epi32(l[6], l[7]);
            // u[c] = col c rows 0..3, u[4+c] = col c rows 4..7 (c = 0..3)
            let u = [
                _mm_unpacklo_epi64(t0, t2),
                _mm_unpackhi_epi64(t0, t2),
                _mm_unpacklo_epi64(t1, t3),
                _mm_unpackhi_epi64(t1, t3),
                _mm_unpacklo_epi64(t4, t6),
                _mm_unpackhi_epi64(t4, t6),
                _mm_unpacklo_epi64(t5, t7),
                _mm_unpackhi_epi64(t5, t7),
            ];
            for c in 0..4 {
                out[2 * (half * 4 + c)] = u[c];
                out[2 * (half * 4 + c) + 1] = u[4 + c];
            }
        }
        out
    }
}

/// `ff_h264_idct8_add_8_sse2` (widened to 32-bit lanes; 16-register 8x8
/// transposes between the two passes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn idct8_add_sse2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, 64 coefficients and a dst covering
    // 7*stride+8 bytes.
    unsafe {
        let b = block.as_mut_ptr();
        let z = _mm_setzero_si128();
        // load 8 rows x 8 i16 -> 16 registers (row k = r[2k]/r[2k+1]);
        // sign-extend (the C reads signed i16 and the butterfly shifts
        // arithmetically).
        let mut r = [_mm_setzero_si128(); 16];
        for row in 0..8 {
            let v = _mm_loadu_si128(b.add(row * 8) as *const __m128i);
            let (lo, hi) = sext_i16x8_to_i32(v);
            r[2 * row] = lo;
            r[2 * row + 1] = hi;
        }
        // C: block[0] += 32 (DC rounding).
        r[0] = _mm_add_epi32(r[0], _mm_setr_epi32(32, 0, 0, 0));
        let _ = z;
        // pass 1 (columns): butterfly on the low halves (cols 0..3) and the
        // high halves (cols 4..7)
        let mut lo = [_mm_setzero_si128(); 8];
        let mut hi = [_mm_setzero_si128(); 8];
        for k in 0..8 {
            lo[k] = r[2 * k];
            hi[k] = r[2 * k + 1];
        }
        let lo = butterfly8_sse2(lo);
        let hi = butterfly8_sse2(hi);
        for k in 0..8 {
            r[2 * k] = sext_i16_to_i32(pack_i32_to_i16_lo(lo[k]));
            r[2 * k + 1] = sext_i16_to_i32(pack_i32_to_i16_lo(hi[k]));
        }
        // transpose, pass 2 (rows): butterfly on rows 0..3 / 4..7.
        // t = [col0_lo, col0_hi, col1_lo, col1_hi, ..., col7_lo, col7_hi];
        // the rows-0..3 butterfly inputs are the *_lo registers, rows 4..7
        // the *_hi registers.
        let t = transpose8x8_i32_16(r);
        let mut r0 = [_mm_setzero_si128(); 8];
        let mut r1 = [_mm_setzero_si128(); 8];
        for k in 0..8 {
            r0[k] = t[2 * k];
            r1[k] = t[2 * k + 1];
        }
        let r0 = butterfly8_sse2(r0);
        let r1 = butterfly8_sse2(r1);
        // pass 2 yields the output rows directly (r0[k] = row k cols 0..3,
        // r1[k] = row k cols 4..7); see idct_add_sse2 for the separable
        // argument.  The C applies `>> 6` at the store; do the same.
        let p = dst.as_mut_ptr();
        for k in 0..8 {
            let q = p.add(k * stride);
            let dv = load4_u8_as_i32(q);
            store4_clip_u8(q, _mm_add_epi32(dv, _mm_srai_epi32(r0[k], 6)));
            let dv = load4_u8_as_i32(q.add(4));
            store4_clip_u8(q.add(4), _mm_add_epi32(dv, _mm_srai_epi32(r1[k], 6)));
        }
        for k in 0..8 {
            _mm_storeu_si128(b.add(k * 8) as *mut __m128i, z);
        }
    }
}

/// `ff_h264_idct8_add_8_avx2` (native 8-lane 32-bit).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn idct8_add_avx2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    // SAFETY: AVX2 implies SSSE3; caller guarantees 64 coefficients and a
    // dst covering 7*stride+8 bytes.
    unsafe { idct8_add_sse2(dst, block, stride) }
}

/// `ff_h264_idct_dc_add_8_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn idct_dc_add_sse2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, 16 coefficients and a dst covering
    // 3*stride+4 bytes.
    unsafe {
        let dc = (block[0] as i32 + 32) >> 6;
        block[0] = 0;
        let v = _mm_set1_epi32(dc);
        let p = dst.as_mut_ptr();
        for row in 0..4 {
            let q = p.add(row * stride);
            let dv = load4_u8_as_i32(q);
            store4_clip_u8(q, _mm_add_epi32(dv, v));
        }
    }
}

/// `ff_h264_idct_dc_add_8_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn idct_dc_add_avx2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, 16 coefficients and a dst covering
    // 3*stride+4 bytes.
    unsafe {
        let dc = (block[0] as i32 + 32) >> 6;
        block[0] = 0;
        let v = _mm256_set1_epi32(dc);
        let p = dst.as_mut_ptr();
        for row in 0..4 {
            let q = p.add(row * stride);
            let dv = _mm256_cvtepu8_epi32(_mm_cvtsi32_si128((q as *const i32).read_unaligned()));
            let s = _mm256_add_epi32(dv, v);
            let w = _mm256_packs_epi32(s, s);
            let w = _mm256_permute4x64_epi64(w, 0x08);
            let bb = _mm256_packus_epi16(w, w);
            let bb = _mm256_permute4x64_epi64(bb, 0x08);
            _mm_storeu_si32(q, _mm256_castsi256_si128(bb));
        }
    }
}

/// `ff_h264_idct8_dc_add_8_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn idct8_dc_add_sse2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, 64 coefficients and a dst covering
    // 7*stride+8 bytes.
    unsafe {
        let dc = (block[0] as i32 + 32) >> 6;
        block[0] = 0;
        let v = _mm_set1_epi32(dc);
        let p = dst.as_mut_ptr();
        for row in 0..8 {
            let q = p.add(row * stride);
            let (lo, hi) = load8_u8_as_i32(q);
            store4_clip_u8(q, _mm_add_epi32(lo, v));
            store4_clip_u8(q.add(4), _mm_add_epi32(hi, v));
        }
    }
}

/// `ff_h264_idct8_dc_add_8_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn idct8_dc_add_avx2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, 64 coefficients and a dst covering
    // 7*stride+8 bytes.
    unsafe {
        let dc = (block[0] as i32 + 32) >> 6;
        block[0] = 0;
        let v = _mm256_set1_epi32(dc);
        let p = dst.as_mut_ptr();
        for row in 0..8 {
            let q = p.add(row * stride);
            let dv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q as *const __m128i));
            let s = _mm256_add_epi32(dv, v);
            let w = _mm256_packs_epi32(s, s);
            let w = _mm256_permute4x64_epi64(w, 0x08);
            let bb = _mm256_packus_epi16(w, w);
            let bb = _mm256_permute4x64_epi64(bb, 0x08);
            _mm_storel_epi64(q as *mut __m128i, _mm256_castsi256_si128(bb));
        }
    }
}

// ---------------------------------------------------------------- SSE2 addpx

/// `ff_h264_add_pixels4_8_sse2` (exact `i16` -> `u8` truncation via pshufb).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn add_pixels4_clear_sse2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, 16 coefficients and a dst covering
    // 3*stride+4 bytes.  `paddb` wraps modulo 256 like the C
    // `dst += (unsigned)src` truncation.
    unsafe {
        let b = block.as_mut_ptr();
        let p = dst.as_mut_ptr();
        let mask = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
        for row in 0..4 {
            let q = p.add(row * stride);
            let s = _mm_loadl_epi64(b.add(row * 4) as *const __m128i);
            let sb = _mm_shuffle_epi8(s, mask);
            let d = _mm_cvtsi32_si128((q as *const i32).read_unaligned());
            let sum = _mm_add_epi8(sb, d);
            _mm_storeu_si32(q, sum);
        }
        let z = _mm_setzero_si128();
        _mm_storeu_si128(b as *mut __m128i, z);
        _mm_storeu_si128(b.add(8) as *mut __m128i, z);
    }
}

/// `ff_h264_add_pixels8_8_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn add_pixels8_clear_sse2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, 64 coefficients and a dst covering
    // 7*stride+8 bytes.
    unsafe {
        let b = block.as_mut_ptr();
        let p = dst.as_mut_ptr();
        let mask = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
        for row in 0..8 {
            let q = p.add(row * stride);
            let s = _mm_loadu_si128(b.add(row * 8) as *const __m128i);
            let sb = _mm_shuffle_epi8(s, mask);
            let d = _mm_loadl_epi64(q as *const __m128i);
            let sum = _mm_add_epi8(sb, d);
            _mm_storel_epi64(q as *mut __m128i, sum);
        }
        let z = _mm_setzero_si128();
        for k in 0..8 {
            _mm_storeu_si128(b.add(k * 8) as *mut __m128i, z);
        }
    }
}

/// `ff_h264_add_pixels4_8_avx2`.
///
/// A 4-pixel row has no AVX2-wide parallelism; delegates to the SSSE3 path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn add_pixels4_clear_avx2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    // SAFETY: AVX2 implies SSSE3; caller guarantees 16 coefficients and a
    // dst covering 3*stride+4 bytes.
    unsafe { add_pixels4_clear_sse2(dst, block, stride) }
}

/// `ff_h264_add_pixels8_8_avx2`.
///
/// An 8-pixel row is 128 bits; delegates to the SSSE3 path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn add_pixels8_clear_avx2(dst: &mut [u8], block: &mut [i16], stride: usize) {
    // SAFETY: AVX2 implies SSSE3; caller guarantees 64 coefficients and a
    // dst covering 7*stride+8 bytes.
    unsafe { add_pixels8_clear_sse2(dst, block, stride) }
}

// ---------------------------------------------------------------- SSE2 weight

/// `weight_h264_pixels16_8_sse2` (32-bit lanes, exact C semantics).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn weight_pixels16_sse2(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1 and a dst covering (height-1)*stride+16.
    unsafe {
        let mut off = (offset as u32).wrapping_shl(log2_denom as u32) as i32;
        if log2_denom != 0 {
            off = off.wrapping_add(1 << (log2_denom - 1));
        }
        let w = _mm_set1_epi32(weight);
        let o = _mm_set1_epi32(off);
        let p = dst.as_mut_ptr();
        for row in 0..height {
            let q = p.add(row * stride);
            let (lo0, hi0) = load8_u8_as_i32(q);
            let (lo1, hi1) = load8_u8_as_i32(q.add(8));
            let lo0 = srai32_var(_mm_add_epi32(_mm_mullo_epi32(lo0, w), o), log2_denom);
            let hi0 = srai32_var(_mm_add_epi32(_mm_mullo_epi32(hi0, w), o), log2_denom);
            let lo1 = srai32_var(_mm_add_epi32(_mm_mullo_epi32(lo1, w), o), log2_denom);
            let hi1 = srai32_var(_mm_add_epi32(_mm_mullo_epi32(hi1, w), o), log2_denom);
            store4_clip_u8(q, lo0);
            store4_clip_u8(q.add(4), hi0);
            store4_clip_u8(q.add(8), lo1);
            store4_clip_u8(q.add(12), hi1);
        }
    }
}

/// `weight_h264_pixels8_8_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn weight_pixels8_sse2(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1 and a dst covering (height-1)*stride+8.
    unsafe {
        let mut off = (offset as u32).wrapping_shl(log2_denom as u32) as i32;
        if log2_denom != 0 {
            off = off.wrapping_add(1 << (log2_denom - 1));
        }
        let w = _mm_set1_epi32(weight);
        let o = _mm_set1_epi32(off);
        let p = dst.as_mut_ptr();
        for row in 0..height {
            let q = p.add(row * stride);
            let (lo, hi) = load8_u8_as_i32(q);
            let lo = srai32_var(_mm_add_epi32(_mm_mullo_epi32(lo, w), o), log2_denom);
            let hi = srai32_var(_mm_add_epi32(_mm_mullo_epi32(hi, w), o), log2_denom);
            store4_clip_u8(q, lo);
            store4_clip_u8(q.add(4), hi);
        }
    }
}

/// `weight_h264_pixels4_8_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn weight_pixels4_sse2(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1 and a dst covering (height-1)*stride+4.
    unsafe {
        let mut off = (offset as u32).wrapping_shl(log2_denom as u32) as i32;
        if log2_denom != 0 {
            off = off.wrapping_add(1 << (log2_denom - 1));
        }
        let w = _mm_set1_epi32(weight);
        let o = _mm_set1_epi32(off);
        let p = dst.as_mut_ptr();
        for row in 0..height {
            let q = p.add(row * stride);
            let lo = load4_u8_as_i32(q);
            let lo = srai32_var(_mm_add_epi32(_mm_mullo_epi32(lo, w), o), log2_denom);
            store4_clip_u8(q, lo);
        }
    }
}

/// `weight_h264_pixels2_8_sse2` (stores exactly 2 bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn weight_pixels2_sse2(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1 and a dst covering (height-1)*stride+2.
    unsafe {
        let mut off = (offset as u32).wrapping_shl(log2_denom as u32) as i32;
        if log2_denom != 0 {
            off = off.wrapping_add(1 << (log2_denom - 1));
        }
        let w = _mm_set1_epi32(weight);
        let o = _mm_set1_epi32(off);
        let p = dst.as_mut_ptr();
        for row in 0..height {
            let q = p.add(row * stride);
            let lo = load4_u8_as_i32(q);
            let lo = srai32_var(_mm_add_epi32(_mm_mullo_epi32(lo, w), o), log2_denom);
            let ww = _mm_packs_epi32(lo, lo);
            let bb = _mm_packus_epi16(ww, ww);
            let v = _mm_cvtsi128_si32(bb) as u16;
            (q as *mut u16).write_unaligned(v);
        }
    }
}

/// `weight_h264_pixels16_8_avx2`.
///
/// `_mm256_cvtepu8_epi32` widens only 8 bytes, so a 16-pixel row is two
/// 8-pixel halves; delegates to the SSSE3 kernel which processes both.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn weight_pixels16_avx2(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    // SAFETY: AVX2 implies SSSE3; caller guarantees a dst covering
    // (height-1)*stride+16.
    unsafe { weight_pixels16_sse2(dst, stride, height, log2_denom, weight, offset) }
}

/// `weight_h264_pixels8_8_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn weight_pixels8_avx2(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    // SAFETY: AVX2 implies SSE4.1; caller guarantees a dst covering
    // (height-1)*stride+8.
    unsafe { weight_pixels8_sse2(dst, stride, height, log2_denom, weight, offset) }
}

/// `weight_h264_pixels4_8_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn weight_pixels4_avx2(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    // SAFETY: AVX2 implies SSE4.1; caller guarantees a dst covering
    // (height-1)*stride+4.
    unsafe { weight_pixels4_sse2(dst, stride, height, log2_denom, weight, offset) }
}

/// `weight_h264_pixels2_8_avx2` (stores exactly 2 bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn weight_pixels2_avx2(
    dst: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    // SAFETY: AVX2 implies SSE4.1; caller guarantees a dst covering
    // (height-1)*stride+2.
    unsafe { weight_pixels2_sse2(dst, stride, height, log2_denom, weight, offset) }
}

// ---------------------------------------------------------------- biweight

/// `biweight_h264_pixels16_8_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn biweight_pixels16_sse2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1, dst/src covering (height-1)*stride+16.
    unsafe {
        let off = (((offset.wrapping_add(1)) | 1) as u32).wrapping_shl(log2_denom as u32) as i32;
        let wd = _mm_set1_epi32(weightd);
        let ws = _mm_set1_epi32(weights);
        let o = _mm_set1_epi32(off);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        for row in 0..height {
            let q = dp.add(row * stride);
            let s = sp.add(row * stride);
            let (dlo0, dhi0) = load8_u8_as_i32(q);
            let (slo0, shi0) = load8_u8_as_i32(s);
            let (dlo1, dhi1) = load8_u8_as_i32(q.add(8));
            let (slo1, shi1) = load8_u8_as_i32(s.add(8));
            let lo0 = _mm_add_epi32(_mm_mullo_epi32(slo0, ws), _mm_mullo_epi32(dlo0, wd));
            let hi0 = _mm_add_epi32(_mm_mullo_epi32(shi0, ws), _mm_mullo_epi32(dhi0, wd));
            let lo1 = _mm_add_epi32(_mm_mullo_epi32(slo1, ws), _mm_mullo_epi32(dlo1, wd));
            let hi1 = _mm_add_epi32(_mm_mullo_epi32(shi1, ws), _mm_mullo_epi32(dhi1, wd));
            let lo0 = srai32_var(_mm_add_epi32(lo0, o), log2_denom + 1);
            let hi0 = srai32_var(_mm_add_epi32(hi0, o), log2_denom + 1);
            let lo1 = srai32_var(_mm_add_epi32(lo1, o), log2_denom + 1);
            let hi1 = srai32_var(_mm_add_epi32(hi1, o), log2_denom + 1);
            store4_clip_u8(q, lo0);
            store4_clip_u8(q.add(4), hi0);
            store4_clip_u8(q.add(8), lo1);
            store4_clip_u8(q.add(12), hi1);
        }
    }
}

/// `biweight_h264_pixels8_8_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn biweight_pixels8_sse2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1, dst/src covering (height-1)*stride+8.
    unsafe {
        let off = (((offset.wrapping_add(1)) | 1) as u32).wrapping_shl(log2_denom as u32) as i32;
        let wd = _mm_set1_epi32(weightd);
        let ws = _mm_set1_epi32(weights);
        let o = _mm_set1_epi32(off);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        for row in 0..height {
            let q = dp.add(row * stride);
            let s = sp.add(row * stride);
            let (dlo, dhi) = load8_u8_as_i32(q);
            let (slo, shi) = load8_u8_as_i32(s);
            let lo = _mm_add_epi32(_mm_mullo_epi32(slo, ws), _mm_mullo_epi32(dlo, wd));
            let hi = _mm_add_epi32(_mm_mullo_epi32(shi, ws), _mm_mullo_epi32(dhi, wd));
            let lo = srai32_var(_mm_add_epi32(lo, o), log2_denom + 1);
            let hi = srai32_var(_mm_add_epi32(hi, o), log2_denom + 1);
            store4_clip_u8(q, lo);
            store4_clip_u8(q.add(4), hi);
        }
    }
}

/// `biweight_h264_pixels4_8_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn biweight_pixels4_sse2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1, dst/src covering (height-1)*stride+4.
    unsafe {
        let off = (((offset.wrapping_add(1)) | 1) as u32).wrapping_shl(log2_denom as u32) as i32;
        let wd = _mm_set1_epi32(weightd);
        let ws = _mm_set1_epi32(weights);
        let o = _mm_set1_epi32(off);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        for row in 0..height {
            let q = dp.add(row * stride);
            let s = sp.add(row * stride);
            let d = load4_u8_as_i32(q);
            let sv = load4_u8_as_i32(s);
            let lo = _mm_add_epi32(_mm_mullo_epi32(sv, ws), _mm_mullo_epi32(d, wd));
            let lo = srai32_var(_mm_add_epi32(lo, o), log2_denom + 1);
            store4_clip_u8(q, lo);
        }
    }
}

/// `biweight_h264_pixels2_8_sse2` (stores exactly 2 bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn biweight_pixels2_sse2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1, dst/src covering (height-1)*stride+2.
    unsafe {
        let off = (((offset.wrapping_add(1)) | 1) as u32).wrapping_shl(log2_denom as u32) as i32;
        let wd = _mm_set1_epi32(weightd);
        let ws = _mm_set1_epi32(weights);
        let o = _mm_set1_epi32(off);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        for row in 0..height {
            let q = dp.add(row * stride);
            let s = sp.add(row * stride);
            let d = load4_u8_as_i32(q);
            let sv = load4_u8_as_i32(s);
            let lo = _mm_add_epi32(_mm_mullo_epi32(sv, ws), _mm_mullo_epi32(d, wd));
            let lo = srai32_var(_mm_add_epi32(lo, o), log2_denom + 1);
            let ww = _mm_packs_epi32(lo, lo);
            let bb = _mm_packus_epi16(ww, ww);
            let v = _mm_cvtsi128_si32(bb) as u16;
            (q as *mut u16).write_unaligned(v);
        }
    }
}

/// `biweight_h264_pixels16_8_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn biweight_pixels16_avx2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    // SAFETY: AVX2 implies SSSE3; caller guarantees dst/src covering
    // (height-1)*stride+16.  `_mm256_cvtepu8_epi32` widens only 8 bytes, so
    // a 16-pixel row is two 8-pixel halves; delegates to the SSSE3 kernel.
    unsafe { biweight_pixels16_sse2(dst, src, stride, height, log2_denom, weightd, weights, offset) }
}

/// `biweight_h264_pixels8_8_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn biweight_pixels8_avx2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    // SAFETY: AVX2 implies SSE4.1; caller guarantees dst/src covering
    // (height-1)*stride+8.
    unsafe { biweight_pixels8_sse2(dst, src, stride, height, log2_denom, weightd, weights, offset) }
}

/// `biweight_h264_pixels4_8_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn biweight_pixels4_avx2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    // SAFETY: AVX2 implies SSE4.1; caller guarantees dst/src covering
    // (height-1)*stride+4.
    unsafe { biweight_pixels4_sse2(dst, src, stride, height, log2_denom, weightd, weights, offset) }
}

/// `biweight_h264_pixels2_8_avx2` (stores exactly 2 bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn biweight_pixels2_avx2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    // SAFETY: AVX2 implies SSE4.1; caller guarantees dst/src covering
    // (height-1)*stride+2.
    unsafe { biweight_pixels2_sse2(dst, src, stride, height, log2_denom, weightd, weights, offset) }
}

// ---------------------------------------------------------------- dequant

/// `ff_h264_luma_dc_dequant_idct_sse2` (32-bit lanes, exact truncation).
///
/// The 4x4 Walsh butterfly is done in 32-bit lanes (the C reference uses
/// `int32_t` / `uint32_t`); the dequant multiply needs SSE4.1 `pmulld`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn luma_dc_dequant_idct_sse2(output: &mut [i16], input: &[i16], qmul: i32) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1, 16 input and 16 output coefficients.
    unsafe {
        let ip = input.as_ptr();
        let op = output.as_mut_ptr();
        // Sign-extend the 4 input rows to 32-bit lanes (the butterfly is
        // signed; the C reference reads `int16_t` as `int32_t`).
        let r0 = sext_i16_to_i32(_mm_loadl_epi64(ip as *const __m128i));
        let r1 = sext_i16_to_i32(_mm_loadl_epi64(ip.add(4) as *const __m128i));
        let r2 = sext_i16_to_i32(_mm_loadl_epi64(ip.add(8) as *const __m128i));
        let r3 = sext_i16_to_i32(_mm_loadl_epi64(ip.add(12) as *const __m128i));
        // Pass 1 (horizontal): transpose so each register is a column, then
        // the within-row butterfly becomes an across-register butterfly.
        let (c0, c1, c2, c3) = transpose4x4_i32(r0, r1, r2, r3);
        let z0 = _mm_add_epi32(c0, c1);
        let z1 = _mm_sub_epi32(c0, c1);
        let z2 = _mm_sub_epi32(c2, c3);
        let z3 = _mm_add_epi32(c2, c3);
        let t0 = _mm_add_epi32(z0, z3);
        let t1 = _mm_sub_epi32(z0, z3);
        let t2 = _mm_sub_epi32(z1, z2);
        let t3 = _mm_add_epi32(z1, z2);
        // Transpose back to rows for the vertical pass.
        let (r0, r1, r2, r3) = transpose4x4_i32(t0, t1, t2, t3);
        // Pass 2 (vertical): across-register butterfly, then dequant + >> 8.
        // The C does the add/sub/mul in `uint32_t` and an arithmetic `>> 8`;
        // two's-complement add/sub/mullo give identical bit patterns.
        let z0 = _mm_add_epi32(r0, r2);
        let z1 = _mm_sub_epi32(r0, r2);
        let z2 = _mm_sub_epi32(r1, r3);
        let z3 = _mm_add_epi32(r1, r3);
        let q = _mm_set1_epi32(qmul);
        let c128 = _mm_set1_epi32(128);
        let o0 = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_add_epi32(z0, z3), q), c128), 8);
        let o1 = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_add_epi32(z1, z2), q), c128), 8);
        let o2 = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_sub_epi32(z1, z2), q), c128), 8);
        let o3 = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_sub_epi32(z0, z3), q), c128), 8);
        // Scatter into the H.264 DC zigzag layout: the 16 dequantized DCs go to
        // output[X_OFFSET[c] + ROW_OFFSET[r]] (max index 240), matching the C
        // reference's `output[off] / [16+off] / [64+off] / [80+off]`.
        const X_OFFSET: [usize; 4] = [0, 32, 128, 160];
        const ROW_OFFSET: [usize; 4] = [0, 16, 64, 80];
        let mut tmp = [0i32; 4];
        for (r, v) in [(0usize, o0), (1, o1), (2, o2), (3, o3)] {
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, v);
            for c in 0..4 {
                *op.add(X_OFFSET[c] + ROW_OFFSET[r]) = tmp[c] as i16;
            }
        }
    }
}

/// `ff_h264_luma_dc_dequant_idct_avx2`.
///
/// Only 16 coefficients; delegates to the SSE4.1 kernel (AVX2 implies it).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn luma_dc_dequant_idct_avx2(output: &mut [i16], input: &[i16], qmul: i32) {
    // SAFETY: AVX2 implies SSE4.1; caller guarantees 16 input/output coeffs.
    unsafe { luma_dc_dequant_idct_sse2(output, input, qmul) }
}

// ---------------------------------------------------------------- startcode

/// `ff_startcode_find_candidate_sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn startcode_find_candidate_sse2(buf: &[u8], size: i32) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2 and buf.len() >= size (the kernel only
    // reads inside buf).
    unsafe {
        let size = size.max(0) as usize;
        let n = size.min(buf.len());
        let p = buf.as_ptr();
        let mut i = 0usize;
        let zeros = _mm_setzero_si128();
        while i + 16 <= n {
            let v = _mm_loadu_si128(p.add(i) as *const __m128i);
            let eq = _mm_cmpeq_epi8(v, zeros);
            let mask = _mm_movemask_epi8(eq) as u32;
            if mask != 0 {
                return (i + mask.trailing_zeros() as usize) as i32;
            }
            i += 16;
        }
        while i < n {
            if buf[i] == 0 {
                return i as i32;
            }
            i += 1;
        }
        n as i32
    }
}

// ================================================================ SIMD placeholder 2
// Deblock, loop_filter_strength, AVX2/HD dispatch and tests follow.

// ================================================================ SSE2 deblock

/// Load 8 bytes as 8 zero-extended `i16` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load8_u8_as_i16(p: *const u8) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 8 readable bytes.
    unsafe {
        let x = _mm_loadl_epi64(p as *const __m128i);
        _mm_unpacklo_epi8(x, _mm_setzero_si128())
    }
}

/// Pack 8 `i16` lanes (each `0..=255`) into 8 bytes and store them.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store8_u8_from_i16(p: *mut u8, v: core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 8 writable bytes; values are in `0..=255`.
    unsafe {
        let b = _mm_packus_epi16(v, v);
        _mm_storel_epi64(p as *mut __m128i, b);
    }
}

/// Vertical luma non-intra body, 8 `i16` lanes (8 columns).  Returns the
/// updated `(p2, p1, p0, q0, q1, q2)`; `p2`/`q2` are unchanged.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn v_luma_body_sse2(
    p2: core::arch::x86_64::__m128i,
    p1: core::arch::x86_64::__m128i,
    p0: core::arch::x86_64::__m128i,
    q0: core::arch::x86_64::__m128i,
    q1: core::arch::x86_64::__m128i,
    q2: core::arch::x86_64::__m128i,
    alpha: i32,
    beta: i32,
    tc: core::arch::x86_64::__m128i,
) -> (
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; all lanes are pixel values in `0..=255`.
    unsafe {
        let zero = _mm_setzero_si128();
        let one = _mm_set1_epi16(1);
        let abs = |d: __m128i| _mm_max_epi16(d, _mm_sub_epi16(zero, d));
        let a_v = _mm_set1_epi16(alpha.clamp(0, 32767) as i16);
        let b_v = _mm_set1_epi16(beta.clamp(0, 32767) as i16);
        let m0 = _mm_cmpgt_epi16(a_v, abs(_mm_sub_epi16(p0, q0)));
        let m1 = _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(p1, p0)));
        let m2 = _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(q1, q0)));
        let base = _mm_and_si128(_mm_and_si128(m0, m1), m2);
        let tc_nonneg = _mm_cmpgt_epi16(tc, _mm_set1_epi16(-1));
        let active = _mm_and_si128(base, tc_nonneg);
        let c_p2 = _mm_and_si128(active, _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(p2, p0))));
        let c_q2 = _mm_and_si128(active, _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(q2, q0))));
        let tc_final = _mm_add_epi16(
            tc,
            _mm_add_epi16(_mm_and_si128(c_p2, one), _mm_and_si128(c_q2, one)),
        );
        let tc_ne0 = _mm_cmpgt_epi16(tc, zero);
        let p1_mask = _mm_and_si128(c_p2, tc_ne0);
        let q1_mask = _mm_and_si128(c_q2, tc_ne0);
        let avg = _mm_avg_epu16(p0, q0);
        let tc_neg = _mm_sub_epi16(zero, tc);
        let y_p1 = _mm_sub_epi16(_mm_srai_epi16(_mm_add_epi16(p2, avg), 1), p1);
        let p1_new = _mm_add_epi16(p1, _mm_min_epi16(_mm_max_epi16(y_p1, tc_neg), tc));
        let p1_out =
            _mm_or_si128(_mm_and_si128(p1_new, p1_mask), _mm_andnot_si128(p1_mask, p1));
        let y_q1 = _mm_sub_epi16(_mm_srai_epi16(_mm_add_epi16(q2, avg), 1), q1);
        let q1_new = _mm_add_epi16(q1, _mm_min_epi16(_mm_max_epi16(y_q1, tc_neg), tc));
        let q1_out =
            _mm_or_si128(_mm_and_si128(q1_new, q1_mask), _mm_andnot_si128(q1_mask, q1));
        let diff4 = _mm_slli_epi16(_mm_sub_epi16(q0, p0), 2);
        let num = _mm_add_epi16(
            _mm_add_epi16(diff4, _mm_sub_epi16(p1, q1)),
            _mm_set1_epi16(4),
        );
        let id = _mm_srai_epi16(num, 3);
        let tcf_neg = _mm_sub_epi16(zero, tc_final);
        let id = _mm_min_epi16(_mm_max_epi16(id, tcf_neg), tc_final);
        let p0_sum = _mm_add_epi16(p0, id);
        let q0_sum = _mm_sub_epi16(q0, id);
        let p0_new = _mm_min_epi16(_mm_max_epi16(p0_sum, zero), _mm_set1_epi16(255));
        let q0_new = _mm_min_epi16(_mm_max_epi16(q0_sum, zero), _mm_set1_epi16(255));
        let p0_out =
            _mm_or_si128(_mm_and_si128(p0_new, active), _mm_andnot_si128(active, p0));
        let q0_out =
            _mm_or_si128(_mm_and_si128(q0_new, active), _mm_andnot_si128(active, q0));
        (p2, p1_out, p0_out, q0_out, q1_out, q2)
    }
}

/// Vertical chroma non-intra body, 8 `i16` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn v_chroma_body_sse2(
    p1: core::arch::x86_64::__m128i,
    p0: core::arch::x86_64::__m128i,
    q0: core::arch::x86_64::__m128i,
    q1: core::arch::x86_64::__m128i,
    alpha: i32,
    beta: i32,
    tc: core::arch::x86_64::__m128i,
) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; lanes are pixel values in `0..=255`.
    unsafe {
        let zero = _mm_setzero_si128();
        let abs = |d: __m128i| _mm_max_epi16(d, _mm_sub_epi16(zero, d));
        let a_v = _mm_set1_epi16(alpha.clamp(0, 32767) as i16);
        let b_v = _mm_set1_epi16(beta.clamp(0, 32767) as i16);
        let m0 = _mm_cmpgt_epi16(a_v, abs(_mm_sub_epi16(p0, q0)));
        let m1 = _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(p1, p0)));
        let m2 = _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(q1, q0)));
        let base = _mm_and_si128(_mm_and_si128(m0, m1), m2);
        let tc_pos = _mm_cmpgt_epi16(tc, zero);
        let active = _mm_and_si128(base, tc_pos);
        let diff4 = _mm_slli_epi16(_mm_sub_epi16(q0, p0), 2);
        let num = _mm_add_epi16(
            _mm_add_epi16(diff4, _mm_sub_epi16(p1, q1)),
            _mm_set1_epi16(4),
        );
        let id = _mm_srai_epi16(num, 3);
        let tc_neg = _mm_sub_epi16(zero, tc);
        let id = _mm_min_epi16(_mm_max_epi16(id, tc_neg), tc);
        let p0_new = _mm_min_epi16(
            _mm_max_epi16(_mm_add_epi16(p0, id), zero),
            _mm_set1_epi16(255),
        );
        let q0_new = _mm_min_epi16(
            _mm_max_epi16(_mm_sub_epi16(q0, id), zero),
            _mm_set1_epi16(255),
        );
        let p0_out =
            _mm_or_si128(_mm_and_si128(p0_new, active), _mm_andnot_si128(active, p0));
        let q0_out =
            _mm_or_si128(_mm_and_si128(q0_new, active), _mm_andnot_si128(active, q0));
        (p0_out, q0_out)
    }
}

/// Vertical luma intra body, 8 `i16` lanes.  Takes all 8 pixels
/// `(p3, p2, p1, p0, q0, q1, q2, q3)`; returns them with `p0/p1/p2/q0/q1/q2`
/// updated (`p3`/`q3` unchanged).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn v_luma_intra_body_sse2(
    p3: core::arch::x86_64::__m128i,
    p2: core::arch::x86_64::__m128i,
    p1: core::arch::x86_64::__m128i,
    p0: core::arch::x86_64::__m128i,
    q0: core::arch::x86_64::__m128i,
    q1: core::arch::x86_64::__m128i,
    q2: core::arch::x86_64::__m128i,
    q3: core::arch::x86_64::__m128i,
    alpha: i32,
    beta: i32,
) -> (
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; lanes are pixel values in `0..=255`.
    unsafe {
        let zero = _mm_setzero_si128();
        let two = _mm_set1_epi16(2);
        let four = _mm_set1_epi16(4);
        let abs = |d: __m128i| _mm_max_epi16(d, _mm_sub_epi16(zero, d));
        let a_v = _mm_set1_epi16(alpha.clamp(0, 32767) as i16);
        let b_v = _mm_set1_epi16(beta.clamp(0, 32767) as i16);
        let m0 = _mm_cmpgt_epi16(a_v, abs(_mm_sub_epi16(p0, q0)));
        let m1 = _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(p1, p0)));
        let m2 = _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(q1, q0)));
        let base = _mm_and_si128(_mm_and_si128(m0, m1), m2);
        let a2 = _mm_add_epi16(_mm_srli_epi16(_mm_set1_epi16(alpha as i16), 2), two);
        let strong = _mm_and_si128(base, _mm_cmpgt_epi16(a2, abs(_mm_sub_epi16(p0, q0))));
        let c_p2 = _mm_and_si128(base, _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(p2, p0))));
        let c_q2 = _mm_and_si128(base, _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(q2, q0))));
        // weak p0' = (2*p1 + p0 + q1 + 2) >> 2
        let weak_p = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(p1, 1), p0),
                _mm_add_epi16(q1, two),
            ),
            2,
        );
        // strong p0' = (p2 + 2*p1 + 2*p0 + 2*q0 + q1 + 4) >> 3
        let strong_p = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(p2, _mm_slli_epi16(p1, 1)),
                    _mm_add_epi16(_mm_slli_epi16(p0, 1), _mm_slli_epi16(q0, 1)),
                ),
                _mm_add_epi16(q1, four),
            ),
            3,
        );
        // strong p1' = (p2 + p1 + p0 + q0 + 2) >> 2
        let p1_strong = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_add_epi16(p2, p1), _mm_add_epi16(p0, q0)),
                two,
            ),
            2,
        );
        // strong p2' = (2*p3 + 3*p2 + p1 + p0 + q0 + 4) >> 3
        let p2_strong = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(_mm_slli_epi16(p3, 1), _mm_add_epi16(_mm_slli_epi16(p2, 1), p2)),
                    _mm_add_epi16(_mm_add_epi16(p1, p0), q0),
                ),
                four,
            ),
            3,
        );
        // weak q0' = (2*q1 + q0 + p1 + 2) >> 2
        let weak_q = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(q1, 1), q0),
                _mm_add_epi16(p1, two),
            ),
            2,
        );
        // strong q0' = (p1 + 2*p0 + 2*q0 + 2*q1 + q2 + 4) >> 3
        let strong_q = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(q2, _mm_slli_epi16(q1, 1)),
                    _mm_add_epi16(_mm_slli_epi16(q0, 1), _mm_slli_epi16(p0, 1)),
                ),
                _mm_add_epi16(p1, four),
            ),
            3,
        );
        // strong q1' = (p0 + q0 + q1 + q2 + 2) >> 2
        let q1_strong = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_add_epi16(q2, q1), _mm_add_epi16(q0, p0)),
                two,
            ),
            2,
        );
        // strong q2' = (2*q3 + 3*q2 + q1 + q0 + p0 + 4) >> 3
        let q2_strong = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(_mm_slli_epi16(q3, 1), _mm_add_epi16(_mm_slli_epi16(q2, 1), q2)),
                    _mm_add_epi16(_mm_add_epi16(q1, q0), p0),
                ),
                four,
            ),
            3,
        );
        // p0' / q0' : strong_p/strong_q only when strong AND c_p2/c_q2;
        // otherwise weak_p/weak_q (the C reference's strong branch falls
        // back to the weak formula when the inner condition is false).
        let p0_sel = _mm_and_si128(strong, c_p2);
        let p0_new = _mm_or_si128(
            _mm_and_si128(strong_p, p0_sel),
            _mm_andnot_si128(p0_sel, weak_p),
        );
        let q0_sel = _mm_and_si128(strong, c_q2);
        let q0_new = _mm_or_si128(
            _mm_and_si128(strong_q, q0_sel),
            _mm_andnot_si128(q0_sel, weak_q),
        );
        let p0_out = _mm_or_si128(_mm_and_si128(p0_new, base), _mm_andnot_si128(base, p0));
        let q0_out = _mm_or_si128(_mm_and_si128(q0_new, base), _mm_andnot_si128(base, q0));
        // p1'/q1'/p2'/q2' are updated ONLY when strong AND c_p2/c_q2 (the C
        // reference has no "weak p1'" update; outside the strong branch the
        // inner pixels are left untouched).
        let p1_mask = _mm_and_si128(strong, c_p2);
        let p1_out = _mm_or_si128(_mm_and_si128(p1_strong, p1_mask), _mm_andnot_si128(p1_mask, p1));
        let q1_mask = _mm_and_si128(strong, c_q2);
        let q1_out = _mm_or_si128(_mm_and_si128(q1_strong, q1_mask), _mm_andnot_si128(q1_mask, q1));
        let p2_out = _mm_or_si128(_mm_and_si128(p2_strong, p1_mask), _mm_andnot_si128(p1_mask, p2));
        let q2_out = _mm_or_si128(_mm_and_si128(q2_strong, q1_mask), _mm_andnot_si128(q1_mask, q2));
        (p3, p2_out, p1_out, p0_out, q0_out, q1_out, q2_out, q3)
    }
}

/// Vertical chroma intra body, 8 `i16` lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn v_chroma_intra_body_sse2(
    p1: core::arch::x86_64::__m128i,
    p0: core::arch::x86_64::__m128i,
    q0: core::arch::x86_64::__m128i,
    q1: core::arch::x86_64::__m128i,
    alpha: i32,
    beta: i32,
) -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; lanes are pixel values in `0..=255`.
    unsafe {
        let zero = _mm_setzero_si128();
        let two = _mm_set1_epi16(2);
        let abs = |d: __m128i| _mm_max_epi16(d, _mm_sub_epi16(zero, d));
        let a_v = _mm_set1_epi16(alpha.clamp(0, 32767) as i16);
        let b_v = _mm_set1_epi16(beta.clamp(0, 32767) as i16);
        let m0 = _mm_cmpgt_epi16(a_v, abs(_mm_sub_epi16(p0, q0)));
        let m1 = _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(p1, p0)));
        let m2 = _mm_cmpgt_epi16(b_v, abs(_mm_sub_epi16(q1, q0)));
        let base = _mm_and_si128(_mm_and_si128(m0, m1), m2);
        let p0_new = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(p1, 1), p0),
                _mm_add_epi16(q1, two),
            ),
            2,
        );
        let q0_new = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(q1, 1), q0),
                _mm_add_epi16(p1, two),
            ),
            2,
        );
        let p0_out = _mm_or_si128(_mm_and_si128(p0_new, base), _mm_andnot_si128(base, p0));
        let q0_out = _mm_or_si128(_mm_and_si128(q0_new, base), _mm_andnot_si128(base, q0));
        (p0_out, q0_out)
    }
}

// ---------------------------------------------------------------- transposes

/// The 8x8 byte transpose sequence (an involution): 8 row vectors of 8
/// bytes -> 8 column vectors of 8 bytes (low 64 bits).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x8_u8_seq(
    r: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available.
    unsafe {
        let t0 = _mm_unpacklo_epi8(r[0], r[1]);
        let t1 = _mm_unpacklo_epi8(r[2], r[3]);
        let t2 = _mm_unpacklo_epi8(r[4], r[5]);
        let t3 = _mm_unpacklo_epi8(r[6], r[7]);
        let u0 = _mm_unpacklo_epi16(t0, t1);
        let u1 = _mm_unpacklo_epi16(t2, t3);
        let u2 = _mm_unpackhi_epi16(t0, t1);
        let u3 = _mm_unpackhi_epi16(t2, t3);
        let v0 = _mm_unpacklo_epi32(u0, u1);
        let v1 = _mm_unpackhi_epi32(u0, u1);
        let v2 = _mm_unpacklo_epi32(u2, u3);
        let v3 = _mm_unpackhi_epi32(u2, u3);
        [
            v0,
            _mm_unpackhi_epi64(v0, v0),
            v1,
            _mm_unpackhi_epi64(v1, v1),
            v2,
            _mm_unpackhi_epi64(v2, v2),
            v3,
            _mm_unpackhi_epi64(v3, v3),
        ]
    }
}

/// Transpose 8 rows x 8 bytes into 8 column vectors (8 bytes in the low
/// 64 bits each).  `p` points at column -4 of row 0.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x8_u8_load(
    p: *const u8,
    stride: isize,
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 8 readable bytes at p + k*stride (k = 0..7).
    unsafe {
        let mut r = [_mm_setzero_si128(); 8];
        for k in 0..8 {
            r[k] = _mm_loadl_epi64(p.wrapping_offset(k as isize * stride) as *const __m128i);
        }
        transpose8x8_u8_seq(r)
    }
}

/// Inverse of [`transpose8x8_u8_load`] (the sequence is an involution).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x8_u8_store(
    p: *mut u8,
    stride: isize,
    c: [core::arch::x86_64::__m128i; 8],
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 8 writable bytes at p + k*stride (k = 0..7).
    unsafe {
        let r = transpose8x8_u8_seq(c);
        for k in 0..8 {
            _mm_storel_epi64(
                p.wrapping_offset(k as isize * stride) as *mut __m128i,
                r[k],
            );
        }
    }
}

/// Build the 8-lane `tc` vector for a vertical luma filter half:
/// `[tc0[2h] x4, tc0[2h+1] x4]` (sign-extended).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn tc_vec_luma(tc0: &[i8], half: usize) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; tc0 has 4 entries.
    unsafe {
        let t0 = tc0[2 * half] as i16;
        let t1 = tc0[2 * half + 1] as i16;
        _mm_setr_epi16(t0, t0, t0, t0, t1, t1, t1, t1)
    }
}

/// Build the 8-lane `tc` vector for a vertical chroma filter:
/// `[tc0[2h] x2, tc0[2h+1] x2, ...]`-style per the inner_iters.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn tc_vec_chroma(tc0: &[i8], inner: usize) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; tc0 has 4 entries.
    unsafe {
        // 8 lanes = 4 groups x (8/4) lanes; group i covers lanes 2i..2i+2
        // for inner=2 (chroma), or 4 lanes for inner=4 (chroma422).
        let mut v = [0i16; 8];
        for i in 0..4 {
            let n = 8 / 4;
            for k in 0..n {
                v[i * n + k] = tc0[i] as i16;
            }
        }
        let _ = inner;
        _mm_setr_epi16(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
    }
}

// ---------------------------------------------------------------- vertical

/// `ff_h264_v_loop_filter_luma_8_sse2` (16 columns).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn v_loop_filter_luma_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: caller guarantees SSE2 and that every byte the filter touches
    // is inside buf (see the module buffer contract).
    unsafe {
        let p = buf.as_mut_ptr().add(src);
        let st = stride;
        for half in 0..2 {
            let col = half * 8;
            let o = col as isize;
            let p2 = load8_u8_as_i16(p.wrapping_offset(-3 * st + o) as *const u8);
            let p1 = load8_u8_as_i16(p.wrapping_offset(-2 * st + o) as *const u8);
            let p0 = load8_u8_as_i16(p.wrapping_offset(-st + o) as *const u8);
            let q0 = load8_u8_as_i16(p.wrapping_offset(o) as *const u8);
            let q1 = load8_u8_as_i16(p.wrapping_offset(st + o) as *const u8);
            let q2 = load8_u8_as_i16(p.wrapping_offset(2 * st + o) as *const u8);
            let tc = tc_vec_luma(tc0, half);
            let (_p2, p1, p0, q0, q1, _q2) =
                v_luma_body_sse2(p2, p1, p0, q0, q1, q2, alpha, beta, tc);
            store8_u8_from_i16(p.wrapping_offset(-2 * st + o) as *mut u8, p1);
            store8_u8_from_i16(p.wrapping_offset(-st + o) as *mut u8, p0);
            store8_u8_from_i16(p.wrapping_offset(o) as *mut u8, q0);
            store8_u8_from_i16(p.wrapping_offset(st + o) as *mut u8, q1);
        }
    }
}

/// `ff_h264_v_loop_filter_chroma_8_sse2` (8 columns).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn v_loop_filter_chroma_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe {
        let p = buf.as_mut_ptr().add(src);
        let st = stride;
        let p1 = load8_u8_as_i16(p.wrapping_offset(-2 * st) as *const u8);
        let p0 = load8_u8_as_i16(p.wrapping_offset(-st) as *const u8);
        let q0 = load8_u8_as_i16(p.wrapping_offset(0) as *const u8);
        let q1 = load8_u8_as_i16(p.wrapping_offset(st) as *const u8);
        let tc = tc_vec_chroma(tc0, 2);
        let (p0, q0) = v_chroma_body_sse2(p1, p0, q0, q1, alpha, beta, tc);
        store8_u8_from_i16(p.wrapping_offset(-st) as *mut u8, p0);
        store8_u8_from_i16(p.wrapping_offset(0) as *mut u8, q0);
    }
}

/// `ff_deblock_v_luma_intra_8_sse2` (16 columns).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn v_loop_filter_luma_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract (reads 4 rows
    // on each side).
    unsafe {
        let p = buf.as_mut_ptr().add(src);
        let st = stride;
        for half in 0..2 {
            let o = (half * 8) as isize;
            let p3 = load8_u8_as_i16(p.wrapping_offset(-4 * st + o) as *const u8);
            let p2 = load8_u8_as_i16(p.wrapping_offset(-3 * st + o) as *const u8);
            let p1 = load8_u8_as_i16(p.wrapping_offset(-2 * st + o) as *const u8);
            let p0 = load8_u8_as_i16(p.wrapping_offset(-st + o) as *const u8);
            let q0 = load8_u8_as_i16(p.wrapping_offset(o) as *const u8);
            let q1 = load8_u8_as_i16(p.wrapping_offset(st + o) as *const u8);
            let q2 = load8_u8_as_i16(p.wrapping_offset(2 * st + o) as *const u8);
            let q3 = load8_u8_as_i16(p.wrapping_offset(3 * st + o) as *const u8);
            let (_p3, p2, p1, p0, q0, q1, q2, _q3) = v_luma_intra_body_sse2(
                p3, p2, p1, p0, q0, q1, q2, q3, alpha, beta,
            );
            store8_u8_from_i16(p.wrapping_offset(-3 * st + o) as *mut u8, p2);
            store8_u8_from_i16(p.wrapping_offset(-2 * st + o) as *mut u8, p1);
            store8_u8_from_i16(p.wrapping_offset(-st + o) as *mut u8, p0);
            store8_u8_from_i16(p.wrapping_offset(o) as *mut u8, q0);
            store8_u8_from_i16(p.wrapping_offset(st + o) as *mut u8, q1);
            store8_u8_from_i16(p.wrapping_offset(2 * st + o) as *mut u8, q2);
        }
    }
}

/// `ff_deblock_v_chroma_intra_8_sse2` (8 columns).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn v_loop_filter_chroma_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe {
        let p = buf.as_mut_ptr().add(src);
        let st = stride;
        let p1 = load8_u8_as_i16(p.wrapping_offset(-2 * st) as *const u8);
        let p0 = load8_u8_as_i16(p.wrapping_offset(-st) as *const u8);
        let q0 = load8_u8_as_i16(p.wrapping_offset(0) as *const u8);
        let q1 = load8_u8_as_i16(p.wrapping_offset(st) as *const u8);
        let (p0, q0) = v_chroma_intra_body_sse2(p1, p0, q0, q1, alpha, beta);
        store8_u8_from_i16(p.wrapping_offset(-st) as *mut u8, p0);
        store8_u8_from_i16(p.wrapping_offset(0) as *mut u8, q0);
    }
}


// ---------------------------------------------------------------- horizontal (generic)

/// Build the 8-lane `tc` vector for a horizontal filter chunk: lane `l`
/// (row `chunk*8 + l`) uses `tc0[(chunk*8 + l) / inner]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn tc_vec_h(
    tc0: &[i8],
    inner: usize,
    chunk: usize,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 available; tc0 has 4 entries.
    unsafe {
        let mut v = [0i16; 8];
        for lane in 0..8 {
            let g = (chunk * 8 + lane) / inner;
            v[lane] = if g < 4 { tc0[g] as i16 } else { 0 };
        }
        _mm_setr_epi16(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
    }
}

/// Horizontal luma body over `chunks` 8-row chunks (16 rows = 2 chunks,
/// 8 rows = 1 chunk).  `intra` selects the intra filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn h_luma_generic(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: Option<&[i8; 4]>,
    chunks: usize,
    inner: usize,
    intra: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, the buffer contract (8 readable bytes
    // per row at src-4) and disjoint 8-byte row windows.
    unsafe {
        let p = buf.as_mut_ptr();
        for chunk in 0..chunks {
            let base = p.wrapping_offset(src as isize + (chunk * 8) as isize * stride - 4);
            let mut cols = transpose8x8_u8_load(base as *const u8, stride);
            let z = _mm_setzero_si128();
            let p3 = _mm_unpacklo_epi8(cols[0], z);
            let p2 = _mm_unpacklo_epi8(cols[1], z);
            let p1 = _mm_unpacklo_epi8(cols[2], z);
            let p0 = _mm_unpacklo_epi8(cols[3], z);
            let q0 = _mm_unpacklo_epi8(cols[4], z);
            let q1 = _mm_unpacklo_epi8(cols[5], z);
            let q2 = _mm_unpacklo_epi8(cols[6], z);
            let q3 = _mm_unpacklo_epi8(cols[7], z);
            if intra {
                let (_p3, p2, p1, p0, q0, q1, q2, _q3) =
                    v_luma_intra_body_sse2(p3, p2, p1, p0, q0, q1, q2, q3, alpha, beta);
                cols[1] = _mm_packus_epi16(p2, p2);
                cols[2] = _mm_packus_epi16(p1, p1);
                cols[3] = _mm_packus_epi16(p0, p0);
                cols[4] = _mm_packus_epi16(q0, q0);
                cols[5] = _mm_packus_epi16(q1, q1);
                cols[6] = _mm_packus_epi16(q2, q2);
            } else {
                let tc = tc_vec_h(tc0.unwrap(), inner, chunk);
                let (_p3, p1, p0, q0, q1, _q2) =
                    v_luma_body_sse2(p2, p1, p0, q0, q1, q2, alpha, beta, tc);
                cols[2] = _mm_packus_epi16(p1, p1);
                cols[3] = _mm_packus_epi16(p0, p0);
                cols[4] = _mm_packus_epi16(q0, q0);
                cols[5] = _mm_packus_epi16(q1, q1);
            }
            transpose8x8_u8_store(base as *mut u8, stride, cols);
        }
    }
}

/// Horizontal chroma body over `chunks` 8-row chunks.  `inner` is the
/// number of rows per tc0 group (1, 2 or 4).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn h_chroma_generic(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: Option<&[i8; 4]>,
    chunks: usize,
    inner: usize,
    intra: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, the buffer contract and disjoint rows.
    unsafe {
        let p = buf.as_mut_ptr();
        for chunk in 0..chunks {
            let base = p.wrapping_offset(src as isize + (chunk * 8) as isize * stride - 4);
            let mut cols = transpose8x8_u8_load(base as *const u8, stride);
            let z = _mm_setzero_si128();
            let p1 = _mm_unpacklo_epi8(cols[2], z);
            let p0 = _mm_unpacklo_epi8(cols[3], z);
            let q0 = _mm_unpacklo_epi8(cols[4], z);
            let q1 = _mm_unpacklo_epi8(cols[5], z);
            if intra {
                let (p0, q0) = v_chroma_intra_body_sse2(p1, p0, q0, q1, alpha, beta);
                cols[3] = _mm_packus_epi16(p0, p0);
                cols[4] = _mm_packus_epi16(q0, q0);
                // inner == 1 (MBAFF chroma): only 4 rows exist.  The body
                // computed 8 lanes; restore lanes 4..7 (bytes 4..7) from the
                // original so the extra rows are untouched.
                if inner == 1 {
                    let orig = transpose8x8_u8_load(base as *const u8, stride);
                    let low = _mm_setr_epi32(-1, 0, 0, 0);
                    let high = _mm_setr_epi32(0, -1, 0, 0);
                    cols[3] = _mm_or_si128(
                        _mm_and_si128(cols[3], low),
                        _mm_and_si128(orig[3], high),
                    );
                    cols[4] = _mm_or_si128(
                        _mm_and_si128(cols[4], low),
                        _mm_and_si128(orig[4], high),
                    );
                }
            } else {
                let tc = tc_vec_h(tc0.unwrap(), inner, chunk);
                let (p0, q0) = v_chroma_body_sse2(p1, p0, q0, q1, alpha, beta, tc);
                cols[3] = _mm_packus_epi16(p0, p0);
                cols[4] = _mm_packus_epi16(q0, q0);
            }
            transpose8x8_u8_store(base as *mut u8, stride, cols);
        }
    }
}

/// `ff_h264_h_loop_filter_luma_8_sse2` (16 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_luma_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_luma_generic(buf, src, stride, alpha, beta, Some(tc0), 2, 4, false) }
}

/// `ff_deblock_h_luma_mbaff_8_sse2` (8 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_luma_mbaff_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_luma_generic(buf, src, stride, alpha, beta, Some(tc0), 1, 2, false) }
}

/// `ff_deblock_h_luma_intra_8_sse2` (16 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_luma_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_luma_generic(buf, src, stride, alpha, beta, None, 2, 4, true) }
}

/// `ff_deblock_h_luma_mbaff_intra_8_sse2` (8 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_luma_mbaff_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_luma_generic(buf, src, stride, alpha, beta, None, 1, 2, true) }
}

/// `ff_deblock_h_chroma_8_sse2` (8 rows, inner=2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_chroma_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_chroma_generic(buf, src, stride, alpha, beta, Some(tc0), 1, 2, false) }
}

/// `ff_deblock_h_chroma_mbaff_8_sse2` (4 rows, inner=1).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_chroma_mbaff_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.  Only 4 rows
    // exist; the 8-lane chunk reads rows 4..7 as zero (discarded).
    unsafe { h_chroma_generic(buf, src, stride, alpha, beta, Some(tc0), 1, 1, false) }
}

/// `ff_deblock_h_chroma422_8_sse2` (16 rows, inner=4).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_chroma422_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_chroma_generic(buf, src, stride, alpha, beta, Some(tc0), 2, 4, false) }
}

/// `ff_deblock_h_chroma422_mbaff_8_sse2` (8 rows, inner=2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_chroma422_mbaff_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_chroma_generic(buf, src, stride, alpha, beta, Some(tc0), 1, 2, false) }
}

/// `ff_deblock_h_chroma_intra_8_sse2` (8 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_chroma_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_chroma_generic(buf, src, stride, alpha, beta, None, 1, 2, true) }
}

/// `ff_deblock_h_chroma_mbaff_intra_8_sse2` (4 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_chroma_mbaff_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_chroma_generic(buf, src, stride, alpha, beta, None, 1, 1, true) }
}

/// `ff_deblock_h_chroma422_intra_8_sse2` (16 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_chroma422_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_chroma_generic(buf, src, stride, alpha, beta, None, 2, 4, true) }
}

/// `ff_deblock_h_chroma422_mbaff_intra_8_sse2` (8 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h_loop_filter_chroma422_mbaff_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: caller guarantees SSE2 and the buffer contract.
    unsafe { h_chroma_generic(buf, src, stride, alpha, beta, None, 1, 2, true) }
}

// ================================================================ SIMD placeholder 4
// loop_filter_strength, AVX2/HD kernels and dispatch follow.

// ---------------------------------------------------------------- strength

/// SSE2 helper: the 4-block "refs/mvs differ" mask for one group.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn lfs_mv_flags_sse2(
    a: *const i16,
    b: *const i16,
    ly: i32,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 8 readable i16 at both pointers.
    unsafe {
        let zero = _mm_setzero_si128();
        let da = _mm_loadu_si128(a as *const __m128i);
        let db = _mm_loadu_si128(b as *const __m128i);
        let d = _mm_sub_epi16(da, db);
        let abs = _mm_max_epi16(d, _mm_sub_epi16(zero, d));
        let thresh = _mm_setr_epi16(
            3,
            (ly - 1) as i16,
            3,
            (ly - 1) as i16,
            3,
            (ly - 1) as i16,
            3,
            (ly - 1) as i16,
        );
        let gt = _mm_cmpgt_epi16(abs, thresh);
        let ones = _mm_set1_epi16(1);
        let sum = _mm_madd_epi16(gt, ones);
        let nz = _mm_and_si128(_mm_cmpgt_epi32(sum, zero), _mm_set1_epi32(0xFF));
        // low 4 bytes = the 4 block flags (0xFF / 0)
        let p = _mm_packs_epi32(nz, nz);
        _mm_packus_epi16(p, p)
    }
}

/// SSE2 helper: 4-byte "ref differs" mask (`0xFF` where `a[i] != b[i]`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn lfs_ref_flags_sse2(
    a: *const i8,
    b: *const i8,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 4 readable i8 at both pointers.
    unsafe {
        let av = _mm_cvtsi32_si128((a as *const i32).read_unaligned());
        let bv = _mm_cvtsi32_si128((b as *const i32).read_unaligned());
        _mm_andnot_si128(_mm_cmpeq_epi8(av, bv), _mm_set1_epi8(-1))
    }
}

/// `ff_h264_loop_filter_strength_mmxext` (SSE2 port of the 4-block group
/// mask; the nnz combine / transpose is scalar).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn loop_filter_strength_sse2(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    ref_: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: i32,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2.
    unsafe {
        let ly: i32 = if field != 0 { 2 } else { 4 };
        let bidir = bidir != 0;
        let group_mask = |b_idx: i32, d_idx: i32| -> [u8; 4] {
            let b = (b_idx + 12) as usize;
            let bn = (b_idx + 12 + d_idx) as usize;
            let rp0 = ref_[0].as_ptr();
            let rp1 = ref_[1].as_ptr();
            let mp0 = mv[0].as_ptr() as *const i16;
            let mp1 = mv[1].as_ptr() as *const i16;
            let same = lfs_ref_flags_sse2(rp0.add(b), rp0.add(bn));
            let same = _mm_or_si128(same, lfs_mv_flags_sse2(mp0.add(b), mp0.add(bn), ly));
            let mut mask = same;
            if bidir {
                let same1 = lfs_ref_flags_sse2(rp1.add(b), rp1.add(bn));
                let same = _mm_or_si128(same, same1);
                let same = _mm_or_si128(same, lfs_mv_flags_sse2(mp1.add(b), mp1.add(bn), ly));
                let cross = lfs_ref_flags_sse2(rp0.add(b), rp1.add(bn));
                let cross = _mm_or_si128(cross, lfs_ref_flags_sse2(rp1.add(b), rp0.add(bn)));
                let cross =
                    _mm_or_si128(cross, lfs_mv_flags_sse2(mp0.add(b), mp1.add(bn), ly));
                let cross =
                    _mm_or_si128(cross, lfs_mv_flags_sse2(mp1.add(b), mp0.add(bn), ly));
                mask = _mm_and_si128(same, cross);
            }
            let mut out = [0u8; 4];
            _mm_storeu_si32(out.as_mut_ptr(), mask);
            out
        };
        for dir in [1usize, 0usize] {
            let edges_d = if dir == 1 { edges * 8 } else { 32 };
            let step_d = step * 8;
            let mask_mv = if dir == 1 { mask_mv1 * 8 } else { mask_mv0 * 8 };
            let d_idx = if dir == 1 { -8 } else { -1 };
            let mut prev = [0u8; 4];
            let mut b_idx = 0i32;
            while b_idx < edges_d {
                let m0 = if dir == 0 && (b_idx & mask_mv) != 0 {
                    prev
                } else if dir == 1 && (b_idx & mask_mv) != 0 {
                    [0u8; 4]
                } else {
                    prev = group_mask(b_idx, d_idx);
                    prev
                };
                for i in 0..4usize {
                    let nb = (b_idx + 12 + i as i32) as usize;
                    let nbn = (b_idx + 12 + d_idx + i as i32) as usize;
                    let nnz_or = (nnz[nb] | nnz[nbn]).min(1) << 1;
                    bs[dir][(b_idx / 8) as usize][i] = nnz_or.max(m0[i].min(1)) as i16;
                }
                b_idx += step_d;
            }
        }
        for dir in 0..2 {
            let mut t = [[0i16; 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    t[i][j] = bs[dir][j][i];
                }
            }
            bs[dir] = t;
        }
    }
}

// ---------------------------------------------------------------- AVX2 deblock
// The deblock bodies are 8-lane SSE2; AVX2 delegates (documented limit).

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn v_loop_filter_luma_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: AVX2 implies SSE2; buffer contract as in the SSE2 kernel.
    unsafe { v_loop_filter_luma_sse2(buf, src, stride, alpha, beta, tc0) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn v_loop_filter_chroma_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { v_loop_filter_chroma_sse2(buf, src, stride, alpha, beta, tc0) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn v_loop_filter_luma_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { v_loop_filter_luma_intra_sse2(buf, src, stride, alpha, beta) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn v_loop_filter_chroma_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { v_loop_filter_chroma_intra_sse2(buf, src, stride, alpha, beta) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_luma_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_luma_sse2(buf, src, stride, alpha, beta, tc0) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_luma_mbaff_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_luma_mbaff_sse2(buf, src, stride, alpha, beta, tc0) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_luma_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_luma_intra_sse2(buf, src, stride, alpha, beta) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_luma_mbaff_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_luma_mbaff_intra_sse2(buf, src, stride, alpha, beta) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_chroma_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_chroma_sse2(buf, src, stride, alpha, beta, tc0) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_chroma_mbaff_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_chroma_mbaff_sse2(buf, src, stride, alpha, beta, tc0) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_chroma422_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_chroma422_sse2(buf, src, stride, alpha, beta, tc0) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_chroma422_mbaff_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_chroma422_mbaff_sse2(buf, src, stride, alpha, beta, tc0) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_chroma_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_chroma_intra_sse2(buf, src, stride, alpha, beta) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_chroma_mbaff_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_chroma_mbaff_intra_sse2(buf, src, stride, alpha, beta) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_chroma422_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_chroma422_intra_sse2(buf, src, stride, alpha, beta) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h_loop_filter_chroma422_mbaff_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { h_loop_filter_chroma422_mbaff_intra_sse2(buf, src, stride, alpha, beta) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn loop_filter_strength_avx2(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    ref_: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: i32,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: i32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe {
        loop_filter_strength_sse2(bs, nnz, ref_, mv, bidir, edges, step, mask_mv0, mask_mv1, field)
    }
}

// ================================================================ HD SIMD
// High-bit-depth kernels: the IDCT/addpx/weight/dequant families are ported
// natively (u16 pixels, i32 coefficients); the deblock family delegates to
// the scalar C reference (documented limit).

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn idct_add_hd_sse2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, 16 i32 coefficients and a dst
    // covering 3*stride+4 u16.
    unsafe {
        let b = block.as_mut_ptr();
        let z = _mm_setzero_si128();
        let a = _mm_loadu_si128(b as *const __m128i);
        let r1 = _mm_loadu_si128(b.add(4) as *const __m128i);
        let c = _mm_loadu_si128(b.add(8) as *const __m128i);
        let d = _mm_loadu_si128(b.add(12) as *const __m128i);
        // C: block[0] += 1 << 5 (DC rounding).
        let a = _mm_add_epi32(a, _mm_setr_epi32(32, 0, 0, 0));
        let z0 = _mm_add_epi32(a, c);
        let z1 = _mm_sub_epi32(a, c);
        let z2 = _mm_sub_epi32(_mm_srai_epi32(r1, 1), d);
        let z3 = _mm_add_epi32(r1, _mm_srai_epi32(d, 1));
        let o0 = _mm_add_epi32(z0, z3);
        let o1 = _mm_add_epi32(z1, z2);
        let o2 = _mm_sub_epi32(z1, z2);
        let o3 = _mm_sub_epi32(z0, z3);
        let (t0, t1, t2, t3) = transpose4x4_i32(o0, o1, o2, o3);
        let z0 = _mm_add_epi32(t0, t2);
        let z1 = _mm_sub_epi32(t0, t2);
        let z2 = _mm_sub_epi32(_mm_srai_epi32(t1, 1), t3);
        let z3 = _mm_add_epi32(t1, _mm_srai_epi32(t3, 1));
        let o0 = _mm_srai_epi32(_mm_add_epi32(z0, z3), 6);
        let o1 = _mm_srai_epi32(_mm_add_epi32(z1, z2), 6);
        let o2 = _mm_srai_epi32(_mm_sub_epi32(z1, z2), 6);
        let o3 = _mm_srai_epi32(_mm_sub_epi32(z0, z3), 6);
        // pass 2 yields the output rows directly (see idct_add_sse2).
        let max = _mm_set1_epi32((1i32 << bit_depth) - 1);
        let p = dst.as_mut_ptr();
        for (row, v) in [(0usize, o0), (1, o1), (2, o2), (3, o3)] {
            let q = p.add(row * stride);
            let dv = _mm_cvtepu16_epi32(_mm_loadl_epi64(q as *const __m128i));
            let s = _mm_add_epi32(dv, v);
            let s = _mm_max_epi32(s, z);
            let s = _mm_min_epi32(s, max);
            let w = _mm_packus_epi32(s, s);
            _mm_storel_epi64(q as *mut __m128i, w);
        }
        _mm_storeu_si128(b as *mut __m128i, z);
        _mm_storeu_si128(b.add(4) as *mut __m128i, z);
        _mm_storeu_si128(b.add(8) as *mut __m128i, z);
        _mm_storeu_si128(b.add(12) as *mut __m128i, z);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn idct_add_hd_avx2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    // SAFETY: AVX2 implies SSSE3.
    unsafe { idct_add_hd_sse2(dst, block, stride, bit_depth) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn idct_dc_add_hd_sse2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, 16 i32 coefficients, dst 3*stride+4.
    unsafe {
        let dc = (block[0].wrapping_add(32)) >> 6;
        block[0] = 0;
        let v = _mm_set1_epi32(dc);
        let max = _mm_set1_epi32((1i32 << bit_depth) - 1);
        let z = _mm_setzero_si128();
        let p = dst.as_mut_ptr();
        for row in 0..4 {
            let q = p.add(row * stride);
            let dv = _mm_cvtepu16_epi32(_mm_loadl_epi64(q as *const __m128i));
            let s = _mm_add_epi32(dv, v);
            let s = _mm_min_epi32(_mm_max_epi32(s, z), max);
            let w = _mm_packus_epi32(s, s);
            _mm_storel_epi64(q as *mut __m128i, w);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn idct_dc_add_hd_avx2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { idct_dc_add_hd_sse2(dst, block, stride, bit_depth) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn idct8_dc_add_hd_sse2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2, 64 i32 coefficients, dst 7*stride+8.
    unsafe {
        let dc = (block[0].wrapping_add(32)) >> 6;
        block[0] = 0;
        let v = _mm_set1_epi32(dc);
        let max = _mm_set1_epi32((1i32 << bit_depth) - 1);
        let z = _mm_setzero_si128();
        let p = dst.as_mut_ptr();
        for row in 0..8 {
            let q = p.add(row * stride);
            let d = _mm_loadu_si128(q as *const __m128i);
            let lo = _mm_cvtepu16_epi32(d);
            let hi = _mm_cvtepu16_epi32(_mm_srli_si128(d, 8));
            let lo = _mm_add_epi32(lo, v);
            let hi = _mm_add_epi32(hi, v);
            let lo = _mm_min_epi32(_mm_max_epi32(lo, z), max);
            let hi = _mm_min_epi32(_mm_max_epi32(hi, z), max);
            let w = _mm_unpacklo_epi64(
                _mm_packus_epi32(lo, lo),
                _mm_packus_epi32(hi, hi),
            );
            _mm_storeu_si128(q as *mut __m128i, w);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn idct8_dc_add_hd_avx2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
    bit_depth: u32,
) {
    // SAFETY: AVX2 implies SSE2.
    unsafe { idct8_dc_add_hd_sse2(dst, block, stride, bit_depth) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn add_pixels4_clear_hd_sse2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, 16 i32 coefficients, dst 3*stride+4.
    unsafe {
        let b = block.as_mut_ptr();
        let p = dst.as_mut_ptr();
        for row in 0..4 {
            let q = p.add(row * stride);
            let s = _mm_loadu_si128(b.add(row * 4) as *const __m128i);
            let d = _mm_cvtepu16_epi32(_mm_loadl_epi64(q as *const __m128i));
            let sum = _mm_add_epi32(s, d);
            // C truncates the u32 sum to u16 (mod 2^16), not saturates.
            let w = pack_i32_to_i16_lo(sum);
            _mm_storel_epi64(q as *mut __m128i, w);
        }
        let z = _mm_setzero_si128();
        for k in 0..4 {
            _mm_storeu_si128(b.add(k * 4) as *mut __m128i, z);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn add_pixels4_clear_hd_avx2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
) {
    // SAFETY: AVX2 implies SSSE3.
    unsafe { add_pixels4_clear_hd_sse2(dst, block, stride) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn add_pixels8_clear_hd_sse2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, 64 i32 coefficients, dst 7*stride+8.
    unsafe {
        let b = block.as_mut_ptr();
        let p = dst.as_mut_ptr();
        for row in 0..8 {
            let q = p.add(row * stride);
            let d = _mm_loadu_si128(q as *const __m128i);
            let dlo = _mm_cvtepu16_epi32(d);
            let dhi = _mm_cvtepu16_epi32(_mm_srli_si128(d, 8));
            let slo = _mm_loadu_si128(b.add(row * 8) as *const __m128i);
            let shi = _mm_loadu_si128(b.add(row * 8 + 4) as *const __m128i);
            let wlo = pack_i32_to_i16_lo(_mm_add_epi32(slo, dlo));
            let whi = pack_i32_to_i16_lo(_mm_add_epi32(shi, dhi));
            let w = _mm_unpacklo_epi64(wlo, whi);
            _mm_storeu_si128(q as *mut __m128i, w);
        }
        let z = _mm_setzero_si128();
        for k in 0..16 {
            _mm_storeu_si128(b.add(k * 4) as *mut __m128i, z);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn add_pixels8_clear_hd_avx2(
    dst: &mut [u16],
    block: &mut [i32],
    stride: usize,
) {
    // SAFETY: AVX2 implies SSSE3.
    unsafe { add_pixels8_clear_hd_sse2(dst, block, stride) }
}

// ================================================================ DISPATCH

/// Validate that `[lo, hi]` lies inside a buffer of `len` bytes.
#[inline]
fn check_range(len: usize, lo: i64, hi: i64, what: &str) {
    assert!(lo >= 0, "{what}: access below buffer (offset {lo})");
    assert!(
        hi < i64::try_from(len).unwrap_or(i64::MAX),
        "{what}: access past buffer (offset {hi}, len {len})"
    );
}

/// `ff_h264_idct_add_8` (runtime dispatch).
pub fn idct_add(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    check_range(dst.len(), 0, (3 * stride + 4) as i64 - 1, "idct_add");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked above.
            unsafe { idct_add_avx2(dst, block, stride) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 available; bounds checked above.
            unsafe { idct_add_sse2(dst, block, stride) };
            return;
        }
    }
    idct_add_scalar(dst, block, stride);
}

/// `ff_h264_idct8_add_8`.
pub fn idct8_add(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    check_range(dst.len(), 0, (7 * stride + 8) as i64 - 1, "idct8_add");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked above.
            unsafe { idct8_add_avx2(dst, block, stride) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 available; bounds checked above.
            unsafe { idct8_add_sse2(dst, block, stride) };
            return;
        }
    }
    idct8_add_scalar(dst, block, stride);
}

/// `ff_h264_idct_dc_add_8`.
pub fn idct_dc_add(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    check_range(dst.len(), 0, (3 * stride + 4) as i64 - 1, "idct_dc_add");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked above.
            unsafe { idct_dc_add_avx2(dst, block, stride) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked above.
            unsafe { idct_dc_add_sse2(dst, block, stride) };
            return;
        }
    }
    idct_dc_add_scalar(dst, block, stride);
}

/// `ff_h264_idct8_dc_add_8`.
pub fn idct8_dc_add(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    check_range(dst.len(), 0, (7 * stride + 8) as i64 - 1, "idct8_dc_add");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked above.
            unsafe { idct8_dc_add_avx2(dst, block, stride) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked above.
            unsafe { idct8_dc_add_sse2(dst, block, stride) };
            return;
        }
    }
    idct8_dc_add_scalar(dst, block, stride);
}

/// `ff_h264_idct_add16_8`.
pub fn idct_add16(dst: &mut [u8], block_offset: &[i32], block: &mut [i16], stride: usize, nnzc: &[u8]) {
    debug_assert!(block.len() >= 256);
    idct_add16_scalar(dst, block_offset, block, stride, nnzc);
}

/// `ff_h264_idct_add16intra_8`.
pub fn idct_add16intra(dst: &mut [u8], block_offset: &[i32], block: &mut [i16], stride: usize, nnzc: &[u8]) {
    debug_assert!(block.len() >= 256);
    idct_add16intra_scalar(dst, block_offset, block, stride, nnzc);
}

/// `ff_h264_idct8_add4_8`.
pub fn idct8_add4(dst: &mut [u8], block_offset: &[i32], block: &mut [i16], stride: usize, nnzc: &[u8]) {
    debug_assert!(block.len() >= 256);
    idct8_add4_scalar(dst, block_offset, block, stride, nnzc);
}

/// `ff_h264_idct_add8_8`.
pub fn idct_add8(dest0: &mut [u8], dest1: &mut [u8], block_offset: &[i32], block: &mut [i16], stride: usize, nnzc: &[u8]) {
    debug_assert!(block.len() >= 576);
    idct_add8_scalar(dest0, dest1, block_offset, block, stride, nnzc);
}

/// `ff_h264_idct_add8_422_8`.
pub fn idct_add8_422(dest0: &mut [u8], dest1: &mut [u8], block_offset: &[i32], block: &mut [i16], stride: usize, nnzc: &[u8]) {
    debug_assert!(block.len() >= 640);
    idct_add8_422_scalar(dest0, dest1, block_offset, block, stride, nnzc);
}

/// `ff_h264_luma_dc_dequant_idct_8`.
pub fn luma_dc_dequant_idct(output: &mut [i16], input: &[i16], qmul: i32) {
    debug_assert!(output.len() >= 256);
    debug_assert!(input.len() >= 16);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; 16 coefficients each.
            unsafe { luma_dc_dequant_idct_avx2(output, input, qmul) };
            return;
        }
        if has_sse41() && std::is_x86_feature_detected!("sse4.1") {
            // SAFETY: SSE4.1 available; 16 coefficients each.
            unsafe { luma_dc_dequant_idct_sse2(output, input, qmul) };
            return;
        }
    }
    luma_dc_dequant_idct_scalar(output, input, qmul);
}

/// `ff_h264_chroma_dc_dequant_idct_8` (C only upstream).
pub fn chroma_dc_dequant_idct(block: &mut [i16], qmul: i32) {
    chroma_dc_dequant_idct_scalar(block, qmul)
}

/// `ff_h264_chroma422_dc_dequant_idct_8` (C only upstream).
pub fn chroma422_dc_dequant_idct(block: &mut [i16], qmul: i32) {
    chroma422_dc_dequant_idct_scalar(block, qmul)
}

/// `ff_h264_add_pixels4_8`.
pub fn add_pixels4_clear(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    check_range(dst.len(), 0, (3 * stride + 4) as i64 - 1, "add_pixels4_clear");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked above.
            unsafe { add_pixels4_clear_avx2(dst, block, stride) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 available; bounds checked above.
            unsafe { add_pixels4_clear_sse2(dst, block, stride) };
            return;
        }
    }
    add_pixels4_clear_scalar(dst, block, stride);
}

/// `ff_h264_add_pixels8_8`.
pub fn add_pixels8_clear(dst: &mut [u8], block: &mut [i16], stride: usize) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    check_range(dst.len(), 0, (7 * stride + 8) as i64 - 1, "add_pixels8_clear");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked above.
            unsafe { add_pixels8_clear_avx2(dst, block, stride) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 available; bounds checked above.
            unsafe { add_pixels8_clear_sse2(dst, block, stride) };
            return;
        }
    }
    add_pixels8_clear_scalar(dst, block, stride);
}

macro_rules! dispatch_weight {
    ($name:ident, $scalar:ident, $sse2:ident, $avx2:ident, $w:expr) => {
        pub fn $name(
            dst: &mut [u8],
            stride: usize,
            height: usize,
            log2_denom: i32,
            weight: i32,
            offset: i32,
        ) {
            debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + $w);
            check_range(
                dst.len(),
                0,
                ((height.saturating_sub(1)) * stride + $w) as i64 - 1,
                stringify!($name),
            );
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 available; bounds checked above.
                    unsafe { $avx2(dst, stride, height, log2_denom, weight, offset) };
                    return;
                }
                if has_sse41() && std::is_x86_feature_detected!("sse4.1") {
                    // SAFETY: SSE4.1 available; bounds checked above.
                    unsafe { $sse2(dst, stride, height, log2_denom, weight, offset) };
                    return;
                }
            }
            $scalar(dst, stride, height, log2_denom, weight, offset);
        }
    };
}

dispatch_weight!(weight_pixels16, weight_pixels16_scalar, weight_pixels16_sse2, weight_pixels16_avx2, 16);
dispatch_weight!(weight_pixels8, weight_pixels8_scalar, weight_pixels8_sse2, weight_pixels8_avx2, 8);
dispatch_weight!(weight_pixels4, weight_pixels4_scalar, weight_pixels4_sse2, weight_pixels4_avx2, 4);
dispatch_weight!(weight_pixels2, weight_pixels2_scalar, weight_pixels2_sse2, weight_pixels2_avx2, 2);

macro_rules! dispatch_biweight {
    ($name:ident, $scalar:ident, $sse2:ident, $avx2:ident, $w:expr) => {
        pub fn $name(
            dst: &mut [u8],
            src: &[u8],
            stride: usize,
            height: usize,
            log2_denom: i32,
            weightd: i32,
            weights: i32,
            offset: i32,
        ) {
            let need = (height.saturating_sub(1)) * stride + $w;
            debug_assert!(dst.len() >= need);
            debug_assert!(src.len() >= need);
            check_range(dst.len(), 0, need as i64 - 1, stringify!($name));
            check_range(src.len(), 0, need as i64 - 1, stringify!($name));
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 available; bounds checked above.
                    unsafe { $avx2(dst, src, stride, height, log2_denom, weightd, weights, offset) };
                    return;
                }
                if has_sse41() && std::is_x86_feature_detected!("sse4.1") {
                    // SAFETY: SSE4.1 available; bounds checked above.
                    unsafe { $sse2(dst, src, stride, height, log2_denom, weightd, weights, offset) };
                    return;
                }
            }
            $scalar(dst, src, stride, height, log2_denom, weightd, weights, offset);
        }
    };
}

dispatch_biweight!(biweight_pixels16, biweight_pixels16_scalar, biweight_pixels16_sse2, biweight_pixels16_avx2, 16);
dispatch_biweight!(biweight_pixels8, biweight_pixels8_scalar, biweight_pixels8_sse2, biweight_pixels8_avx2, 8);
dispatch_biweight!(biweight_pixels4, biweight_pixels4_scalar, biweight_pixels4_sse2, biweight_pixels4_avx2, 4);
dispatch_biweight!(biweight_pixels2, biweight_pixels2_scalar, biweight_pixels2_sse2, biweight_pixels2_avx2, 2);

// ---------------------------------------------------------------- deblock dispatch

/// Vertical luma loop filter (16 columns, 6 rows).
pub fn v_loop_filter_luma(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    let (lo, hi) = v_luma_range(src, stride);
    check_range(buf.len(), lo, hi, "v_loop_filter_luma");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { v_loop_filter_luma_avx2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { v_loop_filter_luma_sse2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
    }
    luma_filter_scalar(buf, src, stride as usize, 1, 4, alpha, beta, tc0);
}

/// Horizontal luma loop filter (16 rows, 6 columns).
pub fn h_loop_filter_luma(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    let (lo, hi) = h_luma_range(src, stride, 16);
    check_range(buf.len(), lo, hi, "h_loop_filter_luma");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_luma_avx2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_luma_sse2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
    }
    luma_filter_scalar(buf, src, 1, stride as usize, 4, alpha, beta, tc0);
}

/// Horizontal luma MBAFF loop filter (8 rows).
pub fn h_loop_filter_luma_mbaff(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    let (lo, hi) = h_luma_range(src, stride, 8);
    check_range(buf.len(), lo, hi, "h_loop_filter_luma_mbaff");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_luma_mbaff_avx2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_luma_mbaff_sse2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
    }
    luma_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta, tc0);
}

/// Vertical luma intra loop filter.
pub fn v_loop_filter_luma_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    let (lo, hi) = v_luma_intra_range(src, stride);
    check_range(buf.len(), lo, hi, "v_loop_filter_luma_intra");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { v_loop_filter_luma_intra_avx2(buf, src, stride, alpha, beta) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { v_loop_filter_luma_intra_sse2(buf, src, stride, alpha, beta) };
            return;
        }
    }
    luma_intra_filter_scalar(buf, src, stride as usize, 1, 4, alpha, beta);
}

/// Horizontal luma intra loop filter.
pub fn h_loop_filter_luma_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    let (lo, hi) = h_luma_range(src, stride, 16);
    check_range(buf.len(), lo, hi, "h_loop_filter_luma_intra");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_luma_intra_avx2(buf, src, stride, alpha, beta) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_luma_intra_sse2(buf, src, stride, alpha, beta) };
            return;
        }
    }
    luma_intra_filter_scalar(buf, src, 1, stride as usize, 4, alpha, beta);
}

/// Horizontal luma MBAFF intra loop filter (8 rows).
pub fn h_loop_filter_luma_mbaff_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    let (lo, hi) = h_luma_range(src, stride, 8);
    check_range(buf.len(), lo, hi, "h_loop_filter_luma_mbaff_intra");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_luma_mbaff_intra_avx2(buf, src, stride, alpha, beta) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_luma_mbaff_intra_sse2(buf, src, stride, alpha, beta) };
            return;
        }
    }
    luma_intra_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta);
}

/// Vertical chroma loop filter (8 columns, 4 rows).
pub fn v_loop_filter_chroma(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    let (lo, hi) = v_chroma_range(src, stride);
    check_range(buf.len(), lo, hi, "v_loop_filter_chroma");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { v_loop_filter_chroma_avx2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { v_loop_filter_chroma_sse2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
    }
    chroma_filter_scalar(buf, src, stride as usize, 1, 2, alpha, beta, tc0);
}

// The chroma horizontal dispatch needs both intra (no tc0) and inter forms;
// write them explicitly to keep the tc0 Option ergonomic.

pub fn h_loop_filter_chroma(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    let (lo, hi) = h_chroma_range(src, stride, 8);
    check_range(buf.len(), lo, hi, "h_loop_filter_chroma");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_chroma_avx2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_chroma_sse2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
    }
    chroma_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta, tc0);
}

pub fn h_loop_filter_chroma_mbaff(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    let (lo, hi) = h_chroma_range(src, stride, 4);
    check_range(buf.len(), lo, hi, "h_loop_filter_chroma_mbaff");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_chroma_mbaff_avx2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_chroma_mbaff_sse2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
    }
    chroma_filter_scalar(buf, src, 1, stride as usize, 1, alpha, beta, tc0);
}

pub fn h_loop_filter_chroma422(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    let (lo, hi) = h_chroma_range(src, stride, 16);
    check_range(buf.len(), lo, hi, "h_loop_filter_chroma422");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_chroma422_avx2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_chroma422_sse2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
    }
    chroma_filter_scalar(buf, src, 1, stride as usize, 4, alpha, beta, tc0);
}

pub fn h_loop_filter_chroma422_mbaff(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    let (lo, hi) = h_chroma_range(src, stride, 8);
    check_range(buf.len(), lo, hi, "h_loop_filter_chroma422_mbaff");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_chroma422_mbaff_avx2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_chroma422_mbaff_sse2(buf, src, stride, alpha, beta, tc0) };
            return;
        }
    }
    chroma_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta, tc0);
}

pub fn v_loop_filter_chroma_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    let (lo, hi) = v_chroma_range(src, stride);
    check_range(buf.len(), lo, hi, "v_loop_filter_chroma_intra");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { v_loop_filter_chroma_intra_avx2(buf, src, stride, alpha, beta) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { v_loop_filter_chroma_intra_sse2(buf, src, stride, alpha, beta) };
            return;
        }
    }
    chroma_intra_filter_scalar(buf, src, stride as usize, 1, 2, alpha, beta);
}

pub fn h_loop_filter_chroma_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    let (lo, hi) = h_chroma_range(src, stride, 8);
    check_range(buf.len(), lo, hi, "h_loop_filter_chroma_intra");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_chroma_intra_avx2(buf, src, stride, alpha, beta) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_chroma_intra_sse2(buf, src, stride, alpha, beta) };
            return;
        }
    }
    chroma_intra_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta);
}

pub fn h_loop_filter_chroma_mbaff_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    let (lo, hi) = h_chroma_range(src, stride, 4);
    check_range(buf.len(), lo, hi, "h_loop_filter_chroma_mbaff_intra");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_chroma_mbaff_intra_avx2(buf, src, stride, alpha, beta) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_chroma_mbaff_intra_sse2(buf, src, stride, alpha, beta) };
            return;
        }
    }
    chroma_intra_filter_scalar(buf, src, 1, stride as usize, 1, alpha, beta);
}

pub fn h_loop_filter_chroma422_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    let (lo, hi) = h_chroma_range(src, stride, 16);
    check_range(buf.len(), lo, hi, "h_loop_filter_chroma422_intra");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_chroma422_intra_avx2(buf, src, stride, alpha, beta) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_chroma422_intra_sse2(buf, src, stride, alpha, beta) };
            return;
        }
    }
    chroma_intra_filter_scalar(buf, src, 1, stride as usize, 4, alpha, beta);
}

pub fn h_loop_filter_chroma422_mbaff_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    let (lo, hi) = h_chroma_range(src, stride, 8);
    check_range(buf.len(), lo, hi, "h_loop_filter_chroma422_mbaff_intra");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { h_loop_filter_chroma422_mbaff_intra_avx2(buf, src, stride, alpha, beta) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available; bounds checked.
            unsafe { h_loop_filter_chroma422_mbaff_intra_sse2(buf, src, stride, alpha, beta) };
            return;
        }
    }
    chroma_intra_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta);
}

/// `ff_h264_loop_filter_strength` (runtime dispatch).
pub fn loop_filter_strength(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    ref_: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: i32,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available.
            unsafe {
                loop_filter_strength_avx2(bs, nnz, ref_, mv, bidir, edges, step, mask_mv0, mask_mv1, field)
            };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 available.
            unsafe {
                loop_filter_strength_sse2(bs, nnz, ref_, mv, bidir, edges, step, mask_mv0, mask_mv1, field)
            };
            return;
        }
    }
    loop_filter_strength_scalar(bs, nnz, ref_, mv, bidir, edges, step, mask_mv0, mask_mv1, field);
}

/// `ff_startcode_find_candidate_c`.
pub fn startcode_find_candidate(buf: &[u8], size: i32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 available; the kernel only reads inside buf.
            return unsafe { startcode_find_candidate_sse2(buf, size) };
        }
    }
    startcode_find_candidate_scalar(buf, size)
}

// ---------------------------------------------------------------- HD dispatch

/// `ff_h264_idct_add_10` (high bit depth, runtime dispatch).
pub fn idct_add_hd(dst: &mut [u16], block: &mut [i32], stride: usize, bit_depth: u32) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    check_range(dst.len(), 0, (3 * stride + 4) as i64 - 1, "idct_add_hd");
    #[cfg(target_arch = "x86_64")]
    {
        if bit_depth == 10 {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 available; bounds checked.
                unsafe { idct_add_hd_avx2(dst, block, stride, bit_depth) };
                return;
            }
            if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                // SAFETY: SSSE3 available; bounds checked.
                unsafe { idct_add_hd_sse2(dst, block, stride, bit_depth) };
                return;
            }
        }
    }
    idct_add_scalar_hd(dst, block, stride, bit_depth);
}

/// `ff_h264_idct_dc_add_10`.
pub fn idct_dc_add_hd(dst: &mut [u16], block: &mut [i32], stride: usize, bit_depth: u32) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    check_range(dst.len(), 0, (3 * stride + 4) as i64 - 1, "idct_dc_add_hd");
    #[cfg(target_arch = "x86_64")]
    {
        if bit_depth == 10 {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 available; bounds checked.
                unsafe { idct_dc_add_hd_avx2(dst, block, stride, bit_depth) };
                return;
            }
            if has_sse2() {
                // SAFETY: SSE2 available; bounds checked.
                unsafe { idct_dc_add_hd_sse2(dst, block, stride, bit_depth) };
                return;
            }
        }
    }
    idct_dc_add_scalar_hd(dst, block, stride, bit_depth);
}

/// `ff_h264_idct8_dc_add_10`.
pub fn idct8_dc_add_hd(dst: &mut [u16], block: &mut [i32], stride: usize, bit_depth: u32) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    check_range(dst.len(), 0, (7 * stride + 8) as i64 - 1, "idct8_dc_add_hd");
    #[cfg(target_arch = "x86_64")]
    {
        if bit_depth == 10 {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 available; bounds checked.
                unsafe { idct8_dc_add_hd_avx2(dst, block, stride, bit_depth) };
                return;
            }
            if has_sse2() {
                // SAFETY: SSE2 available; bounds checked.
                unsafe { idct8_dc_add_hd_sse2(dst, block, stride, bit_depth) };
                return;
            }
        }
    }
    idct8_dc_add_scalar_hd(dst, block, stride, bit_depth);
}

/// `ff_h264_add_pixels4_16`.
pub fn add_pixels4_clear_hd(dst: &mut [u16], block: &mut [i32], stride: usize) {
    debug_assert!(block.len() >= 16);
    debug_assert!(dst.len() >= 3 * stride + 4);
    check_range(dst.len(), 0, (3 * stride + 4) as i64 - 1, "add_pixels4_clear_hd");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { add_pixels4_clear_hd_avx2(dst, block, stride) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 available; bounds checked.
            unsafe { add_pixels4_clear_hd_sse2(dst, block, stride) };
            return;
        }
    }
    add_pixels4_clear_scalar_hd(dst, block, stride);
}

/// `ff_h264_add_pixels8_16`.
pub fn add_pixels8_clear_hd(dst: &mut [u16], block: &mut [i32], stride: usize) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * stride + 8);
    check_range(dst.len(), 0, (7 * stride + 8) as i64 - 1, "add_pixels8_clear_hd");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 available; bounds checked.
            unsafe { add_pixels8_clear_hd_avx2(dst, block, stride) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 available; bounds checked.
            unsafe { add_pixels8_clear_hd_sse2(dst, block, stride) };
            return;
        }
    }
    add_pixels8_clear_scalar_hd(dst, block, stride);
}

// HD composites + weight + deblock: scalar dispatch (documented limit).

pub fn idct8_add_hd(dst: &mut [u16], block: &mut [i32], stride: usize, bit_depth: u32) {
    idct8_add_scalar_hd(dst, block, stride, bit_depth)
}
pub fn idct_add16_hd(dst: &mut [u16], block_offset: &[i32], block: &mut [i32], stride: usize, nnzc: &[u8], bit_depth: u32) {
    idct_add16_scalar_hd(dst, block_offset, block, stride, nnzc, bit_depth)
}
pub fn idct_add16intra_hd(dst: &mut [u16], block_offset: &[i32], block: &mut [i32], stride: usize, nnzc: &[u8], bit_depth: u32) {
    idct_add16intra_scalar_hd(dst, block_offset, block, stride, nnzc, bit_depth)
}
pub fn idct8_add4_hd(dst: &mut [u16], block_offset: &[i32], block: &mut [i32], stride: usize, nnzc: &[u8], bit_depth: u32) {
    idct8_add4_scalar_hd(dst, block_offset, block, stride, nnzc, bit_depth)
}
pub fn idct_add8_hd(dest0: &mut [u16], dest1: &mut [u16], block_offset: &[i32], block: &mut [i32], stride: usize, nnzc: &[u8], bit_depth: u32) {
    idct_add8_scalar_hd(dest0, dest1, block_offset, block, stride, nnzc, bit_depth)
}
pub fn idct_add8_422_hd(dest0: &mut [u16], dest1: &mut [u16], block_offset: &[i32], block: &mut [i32], stride: usize, nnzc: &[u8], bit_depth: u32) {
    idct_add8_422_scalar_hd(dest0, dest1, block_offset, block, stride, nnzc, bit_depth)
}
pub fn luma_dc_dequant_idct_hd(output: &mut [i16], input: &[i16], qmul: i32) {
    luma_dc_dequant_idct_scalar_hd(output, input, qmul)
}
pub fn chroma_dc_dequant_idct_hd(block: &mut [i16], qmul: i32) {
    chroma_dc_dequant_idct_scalar_hd(block, qmul)
}
pub fn chroma422_dc_dequant_idct_hd(block: &mut [i16], qmul: i32) {
    chroma422_dc_dequant_idct_scalar_hd(block, qmul)
}

macro_rules! dispatch_weight_hd {
    ($name:ident, $scalar:ident, $w:expr) => {
        pub fn $name(
            dst: &mut [u16],
            stride: usize,
            height: usize,
            log2_denom: i32,
            weight: i32,
            offset: i32,
            bit_depth: u32,
        ) {
            debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + $w);
            $scalar(dst, stride, height, log2_denom, weight, offset, bit_depth);
        }
    };
}
dispatch_weight_hd!(weight_pixels16_hd, weight_pixels16_scalar_hd, 16);
dispatch_weight_hd!(weight_pixels8_hd, weight_pixels8_scalar_hd, 8);
dispatch_weight_hd!(weight_pixels4_hd, weight_pixels4_scalar_hd, 4);
dispatch_weight_hd!(weight_pixels2_hd, weight_pixels2_scalar_hd, 2);

macro_rules! dispatch_biweight_hd {
    ($name:ident, $scalar:ident, $w:expr) => {
        pub fn $name(
            dst: &mut [u16],
            src: &[u16],
            stride: usize,
            height: usize,
            log2_denom: i32,
            weightd: i32,
            weights: i32,
            offset: i32,
            bit_depth: u32,
        ) {
            debug_assert!(dst.len() >= (height.saturating_sub(1)) * stride + $w);
            debug_assert!(src.len() >= (height.saturating_sub(1)) * stride + $w);
            $scalar(dst, src, stride, height, log2_denom, weightd, weights, offset, bit_depth);
        }
    };
}
dispatch_biweight_hd!(biweight_pixels16_hd, biweight_pixels16_scalar_hd, 16);
dispatch_biweight_hd!(biweight_pixels8_hd, biweight_pixels8_scalar_hd, 8);
dispatch_biweight_hd!(biweight_pixels4_hd, biweight_pixels4_scalar_hd, 4);
dispatch_biweight_hd!(biweight_pixels2_hd, biweight_pixels2_scalar_hd, 2);

pub fn v_loop_filter_luma_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    luma_filter_scalar_hd(buf, src, stride as usize, 1, 4, alpha, beta, tc0, bit_depth)
}
pub fn v_loop_filter_luma_hd_scalar(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    luma_filter_scalar_hd(buf, src, stride as usize, 1, 4, alpha, beta, tc0, bit_depth)
}
pub fn h_loop_filter_luma_hd_scalar(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    luma_filter_scalar_hd(buf, src, 1, stride as usize, 4, alpha, beta, tc0, bit_depth)
}
pub fn v_loop_filter_chroma_hd_scalar(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    chroma_filter_scalar_hd(buf, src, stride as usize, 1, 2, alpha, beta, tc0, bit_depth)
}
pub fn h_loop_filter_luma_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    luma_filter_scalar_hd(buf, src, 1, stride as usize, 4, alpha, beta, tc0, bit_depth)
}
pub fn h_loop_filter_luma_mbaff_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    luma_filter_scalar_hd(buf, src, 1, stride as usize, 2, alpha, beta, tc0, bit_depth)
}
pub fn v_loop_filter_luma_intra_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, bit_depth: u32) {
    luma_intra_filter_scalar_hd(buf, src, stride as usize, 1, 4, alpha, beta, bit_depth)
}
pub fn h_loop_filter_luma_intra_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, bit_depth: u32) {
    luma_intra_filter_scalar_hd(buf, src, 1, stride as usize, 4, alpha, beta, bit_depth)
}
pub fn h_loop_filter_luma_mbaff_intra_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, bit_depth: u32) {
    luma_intra_filter_scalar_hd(buf, src, 1, stride as usize, 2, alpha, beta, bit_depth)
}
pub fn v_loop_filter_chroma_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    chroma_filter_scalar_hd(buf, src, stride as usize, 1, 2, alpha, beta, tc0, bit_depth)
}
pub fn h_loop_filter_chroma_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    chroma_filter_scalar_hd(buf, src, 1, stride as usize, 2, alpha, beta, tc0, bit_depth)
}
pub fn h_loop_filter_chroma_mbaff_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    chroma_filter_scalar_hd(buf, src, 1, stride as usize, 1, alpha, beta, tc0, bit_depth)
}
pub fn h_loop_filter_chroma422_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    chroma_filter_scalar_hd(buf, src, 1, stride as usize, 4, alpha, beta, tc0, bit_depth)
}
pub fn h_loop_filter_chroma422_mbaff_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4], bit_depth: u32) {
    chroma_filter_scalar_hd(buf, src, 1, stride as usize, 2, alpha, beta, tc0, bit_depth)
}
pub fn v_loop_filter_chroma_intra_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, bit_depth: u32) {
    chroma_intra_filter_scalar_hd(buf, src, stride as usize, 1, 2, alpha, beta, bit_depth)
}
pub fn h_loop_filter_chroma_intra_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, bit_depth: u32) {
    chroma_intra_filter_scalar_hd(buf, src, 1, stride as usize, 2, alpha, beta, bit_depth)
}
pub fn h_loop_filter_chroma_mbaff_intra_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, bit_depth: u32) {
    chroma_intra_filter_scalar_hd(buf, src, 1, stride as usize, 1, alpha, beta, bit_depth)
}
pub fn h_loop_filter_chroma422_intra_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, bit_depth: u32) {
    chroma_intra_filter_scalar_hd(buf, src, 1, stride as usize, 4, alpha, beta, bit_depth)
}
pub fn h_loop_filter_chroma422_mbaff_intra_hd(buf: &mut [u16], src: usize, stride: isize, alpha: i32, beta: i32, bit_depth: u32) {
    chroma_intra_filter_scalar_hd(buf, src, 1, stride as usize, 2, alpha, beta, bit_depth)
}

// ---------------------------------------------------------------- deblock scalar (public)
//
// Public scalar entry points mirroring the dispatch signatures (the oracle
// the differential tests call directly).

pub fn v_loop_filter_luma_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    luma_filter_scalar(buf, src, stride as usize, 1, 4, alpha, beta, tc0)
}
pub fn h_loop_filter_luma_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    luma_filter_scalar(buf, src, 1, stride as usize, 4, alpha, beta, tc0)
}
pub fn h_loop_filter_luma_mbaff_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    luma_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta, tc0)
}
pub fn v_loop_filter_luma_intra_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    luma_intra_filter_scalar(buf, src, stride as usize, 1, 4, alpha, beta)
}
pub fn h_loop_filter_luma_intra_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    luma_intra_filter_scalar(buf, src, 1, stride as usize, 4, alpha, beta)
}
pub fn h_loop_filter_luma_mbaff_intra_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    luma_intra_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta)
}
pub fn v_loop_filter_chroma_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    chroma_filter_scalar(buf, src, stride as usize, 1, 2, alpha, beta, tc0)
}
pub fn h_loop_filter_chroma_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    chroma_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta, tc0)
}
pub fn h_loop_filter_chroma_mbaff_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    chroma_filter_scalar(buf, src, 1, stride as usize, 1, alpha, beta, tc0)
}
pub fn h_loop_filter_chroma422_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    chroma_filter_scalar(buf, src, 1, stride as usize, 4, alpha, beta, tc0)
}
pub fn h_loop_filter_chroma422_mbaff_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32, tc0: &[i8; 4]) {
    chroma_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta, tc0)
}
pub fn v_loop_filter_chroma_intra_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    chroma_intra_filter_scalar(buf, src, stride as usize, 1, 2, alpha, beta)
}
pub fn h_loop_filter_chroma_intra_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    chroma_intra_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta)
}
pub fn h_loop_filter_chroma_mbaff_intra_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    chroma_intra_filter_scalar(buf, src, 1, stride as usize, 1, alpha, beta)
}
pub fn h_loop_filter_chroma422_intra_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    chroma_intra_filter_scalar(buf, src, 1, stride as usize, 4, alpha, beta)
}
pub fn h_loop_filter_chroma422_mbaff_intra_scalar(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    chroma_intra_filter_scalar(buf, src, 1, stride as usize, 2, alpha, beta)
}

// ---------------------------------------------------------------- range helpers

/// Byte range touched by the vertical luma filter (16 cols x 6 rows).
#[inline]
#[must_use]
fn v_luma_range(src: usize, stride: isize) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let mut lo = base - 3 * st;
    let mut hi = base + 2 * st + 15;
    if lo > hi {
        std::mem::swap(&mut lo, &mut hi);
    }
    (lo, hi)
}

/// Byte range touched by the vertical luma intra filter (4 rows each side).
#[inline]
#[must_use]
fn v_luma_intra_range(src: usize, stride: isize) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let mut lo = base - 4 * st;
    let mut hi = base + 3 * st + 15;
    if lo > hi {
        std::mem::swap(&mut lo, &mut hi);
    }
    (lo, hi)
}

/// Byte range touched by the vertical chroma filter (8 cols x 4 rows).
#[inline]
#[must_use]
fn v_chroma_range(src: usize, stride: isize) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let mut lo = base - 2 * st;
    let mut hi = base + st + 7;
    if lo > hi {
        std::mem::swap(&mut lo, &mut hi);
    }
    (lo, hi)
}

/// Byte range touched by a horizontal filter (`rows` rows, 8-byte window
/// at src-4).
#[inline]
#[must_use]
fn h_luma_range(src: usize, stride: isize, rows: usize) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let last = (rows as i64 - 1) * st;
    let (lo_row, hi_row) = if st >= 0 { (0, last) } else { (last, 0) };
    (
        base + lo_row - 4,
        base + hi_row + 3,
    )
}

/// Byte range touched by a horizontal chroma filter.
#[inline]
#[must_use]
fn h_chroma_range(src: usize, stride: isize, rows: usize) -> (i64, i64) {
    h_luma_range(src, stride, rows)
}

// ================================================================ SIMD placeholder 5
// Tests follow.

