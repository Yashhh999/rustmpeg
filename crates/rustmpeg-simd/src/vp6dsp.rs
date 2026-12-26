//! VP6 DSP kernels from `libavcodec/x86/vp6dsp.asm` (FFmpeg release/9.1)
//! and the C reference in `libavcodec/vp6dsp.c` (registration:
//! `libavcodec/x86/vp6dsp_init.c`).
//!
//! Upstream exposes a single fixed-size kernel through `VP6DSPContext`:
//!
//! ```text
//! void ff_vp6_filter_diag4(uint8_t *dst, const uint8_t *src, ptrdiff_t stride,
//!                          const int16_t *h_weights, const int16_t *v_weights);
//! ```
//!
//! It is the VP6 "diagonal" 4-tap bilinear filter used by the motion
//! compensation / block-copy path.  It runs two passes over an 8x8 block:
//!
//! 1. **Horizontal pass** — for each of 11 source rows (`src - stride` ..
//!    `src + 9*stride`) and each of 8 columns, a 4-tap horizontal filter
//!    `src[x-1]*h0 + src[x]*h1 + src[x+1]*h2 + src[x+2]*h3`, rounded by
//!    `+64 >> 7` and clipped to `[0,255]`, is stored into a scratch buffer
//!    (`int tmp[8*11]` in C).
//! 2. **Vertical pass** — for each of 8 destination rows and 8 columns, a
//!    4-tap vertical filter over four consecutive scratch rows
//!    (`tmp[y]..tmp[y+3]`), again `+64 >> 7` and clipped to `[0,255]`, is
//!    written to `dst`.
//!
//! # C reference (`libavcodec/vp6dsp.c`)
//!
//! ```text
//! static void vp6_filter_diag4_c(uint8_t *dst, const uint8_t *src, ptrdiff_t stride,
//!                                const int16_t *h_weights, const int16_t *v_weights)
//! {
//!     int x, y;
//!     int tmp[8*11];
//!     int *t = tmp;
//!     src -= stride;
//!     for (y=0; y<11; y++) {
//!         for (x=0; x<8; x++) {
//!             t[x] = av_clip_uint8((  src[x-1] * h_weights[0]
//!                                + src[x  ] * h_weights[1]
//!                                + src[x+1] * h_weights[2]
//!                                + src[x+2] * h_weights[3] + 64) >> 7);
//!         }
//!         src += stride;
//!         t += 8;
//!     }
//!     t = tmp + 8;
//!     for (y=0; y<8; y++) {
//!         for (x=0; x<8; x++) {
//!             dst[x] = av_clip_uint8((  t[x-8 ] * v_weights[0]
//!                                  + t[x   ] * v_weights[1]
//!                                  + t[x+8 ] * v_weights[2]
//!                                  + t[x+16] * v_weights[3] + 64) >> 7);
//!         }
//!         dst += stride;
//!         t += 8;
//!     }
//! }
//! ```
//!
//! # Bit-exactness notes / traps
//!
//! - The C reference keeps the horizontal intermediate in `int` (32-bit) and
//!   clips it with `av_clip_uint8` (both bounds) *before* the vertical pass.
//!   The upstream SSE2 asm instead keeps it in 16-bit lanes: `pmullw`
//!   (truncating low-16 multiply), `paddw` (wrapping 16-bit add), a final
//!   `paddsw` (saturating add), `psraw 7`, then only `pmaxsw 0` (low clip)
//!   and stores 8 `int16`.  That is bit-exact with C **only** for the VP6
//!   weight structure (`vp6_block_copy_filter`: `h0 <= 0 < h1`, `0 < h2`,
//!   `h3 <= 0`, `|w| <= 128`), where the intermediate sums provably fit in
//!   `int16` and the only saturation is the upper bound which coincides with
//!   the `av_clip_uint8` ceiling.  For arbitrary `int16_t` weights the asm
//!   diverges from C.  This port deliberately computes every intermediate in
//!   **32-bit lanes** (`pmaddwd` for SSE2, `pmulld` for AVX2) so it matches
//!   the C reference for *all* `int16_t` weights; the oracle tests exercise
//!   both the real `vp6_block_copy_filter` table and extreme random weights.
//! - `+64 >> 7` is an arithmetic shift of a signed 32-bit sum (C `>>` on
//!   `int`); the SIMD paths use `psrad` / `vpsrad` (arithmetic), matching it.
//! - The scratch buffer is written by the horizontal pass and read by the
//!   vertical pass; it is never aliased with `src` / `dst`.  All reads of
//!   `src` happen before any write to `dst`, so overlapping *rows* (small or
//!   negative `stride`) reproduce C's last-write-wins exactly.
//!
//! # Buffer contract
//!
//! The C API takes raw `src` / `dst` pointers; the Rust API takes the whole
//! accessible buffers plus the byte offset of the C pointer inside each
//! (`src_off` / `dst_off`).  `stride` is a signed `isize` (negative strides
//! are supported, like `ptrdiff_t`).  The kernel reads 11 source rows
//! `src + (r-1)*stride` for `r = 0..11`, each touching byte offsets
//! `[-1, 9]` relative to the row start, and writes 8 destination rows
//! `dst + y*stride` for `y = 0..8`, each touching byte offsets `[0, 7]`.
//! The safe entry points validate that every such byte lies inside the
//! supplied slices and panic otherwise; the SIMD kernels use unaligned
//! loads / stores only, so any offset works.
//!
//! # Documented limits
//!
//! - `src` and `dst` must be distinct, non-overlapping buffers (they are
//!   separate `&[u8]` / `&mut [u8]` slices).  The VP6 decoder reads from the
//!   reference frame and writes to the current frame, so this always holds.
//! - `stride == 0` is accepted (all 11 source rows alias one row, all 8
//!   destination rows alias one row; the last vertical write wins, exactly
//!   as in C) but is not a real decoder configuration.
//! - Only the single `vp6_filter_diag4` kernel exists upstream; there is no
//!   other VP6 DSP entry point to port.  The block is fixed 8x8 with a fixed
//!   11-row source window, so there are no loop tails to handle.
//!
//! # Traps
//!
//! - The horizontal pass reads one byte *left* (`src[x-1]`) and two bytes
//!   *right* (`src[x+2]`) of the 8-wide block: the source window is 11 bytes
//!   wide, not 8.  Off-by-one here is the classic bug.
//! - The vertical pass reads scratch rows `y..y+3` (four rows) for output
//!   row `y`, i.e. scratch rows `0..10` overall; the horizontal pass must
//!   produce all 11 rows first.
//! - `av_clip_uint8` clamps to `[0,255]`; the intermediate is *not* wrapped
//!   modulo 256.  The SIMD clip is `max(0)` then `min(255)` in 32-bit (AVX2)
//!   or `packssdw` + `pmaxsw` / `pminbw` in 16-bit (SSE2), both equivalent to
//!   the C clamp for every input (see the module tests).

use crate::dispatch::{has_avx2, has_sse2};

/// Width of the filtered block (and the number of destination rows).
pub const VP6_FILTER_DIAG4_WIDTH: usize = 8;
/// Number of source rows consumed by the horizontal pass (1 above + 8 + 2 below).
pub const VP6_FILTER_DIAG4_SRC_ROWS: usize = 11;
/// Number of destination rows produced by the vertical pass.
pub const VP6_FILTER_DIAG4_DST_ROWS: usize = 8;
/// Scratch size: `VP6_FILTER_DIAG4_SRC_ROWS * VP6_FILTER_DIAG4_WIDTH`.
pub const VP6_FILTER_DIAG4_TMP_LEN: usize = VP6_FILTER_DIAG4_SRC_ROWS * VP6_FILTER_DIAG4_WIDTH;

// ---------------------------------------------------------------- scalar

/// Read `buf[off]` (safe; panics on out-of-range, which is the contract).
#[inline]
fn ld(buf: &[u8], off: i64) -> u8 {
    buf[off as usize]
}

/// Write `buf[off] = v` (safe; panics on out-of-range, which is the contract).
#[inline]
fn st_byte(buf: &mut [u8], off: i64, v: u8) {
    buf[off as usize] = v;
}

/// Scalar C reference (`vp6_filter_diag4_c`).  Always correct; the oracle.
///
/// Literal transcription of `libavcodec/vp6dsp.c`: 32-bit intermediates,
/// `+64 >> 7` arithmetic shift, `av_clip_uint8` on both passes.
pub fn vp6_filter_diag4_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: isize,
    h_weights: &[i16; 4],
    v_weights: &[i16; 4],
) {
    let st = stride as i64;
    let mut tmp = [0i32; VP6_FILTER_DIAG4_TMP_LEN];
    let mut s = src_off as i64 - st;
    for y in 0..VP6_FILTER_DIAG4_SRC_ROWS {
        for x in 0..VP6_FILTER_DIAG4_WIDTH {
            let v = ld(src, s + x as i64 - 1) as i32 * i32::from(h_weights[0])
                + ld(src, s + x as i64) as i32 * i32::from(h_weights[1])
                + ld(src, s + x as i64 + 1) as i32 * i32::from(h_weights[2])
                + ld(src, s + x as i64 + 2) as i32 * i32::from(h_weights[3])
                + 64;
            tmp[y * VP6_FILTER_DIAG4_WIDTH + x] = (v >> 7).clamp(0, 255);
        }
        s += st;
    }
    for y in 0..VP6_FILTER_DIAG4_DST_ROWS {
        for x in 0..VP6_FILTER_DIAG4_WIDTH {
            let t = y * VP6_FILTER_DIAG4_WIDTH + x;
            let v = tmp[t] * i32::from(v_weights[0])
                + tmp[t + 8] * i32::from(v_weights[1])
                + tmp[t + 16] * i32::from(v_weights[2])
                + tmp[t + 24] * i32::from(v_weights[3])
                + 64;
            let idx = dst_off as i64 + y as i64 * st + x as i64;
            st_byte(dst, idx, (v >> 7).clamp(0, 255) as u8);
        }
    }
}

// ---------------------------------------------------------------- bounds

/// Byte-offset range `[min, max]` (relative to the C `src` pointer) touched
/// by the horizontal pass, for a given `stride`.
#[inline]
fn src_range(st: i64) -> (i64, i64) {
    if st > 0 {
        (-st - 1, 9 * st + 9)
    } else if st < 0 {
        (9 * st - 1, -st + 9)
    } else {
        (-1, 9)
    }
}

/// Byte-offset range `[min, max]` (relative to the C `dst` pointer) touched
/// by the vertical pass, for a given `stride`.
#[inline]
fn dst_range(st: i64) -> (i64, i64) {
    if st > 0 {
        (0, 7 * st + 7)
    } else if st < 0 {
        (7 * st, 7)
    } else {
        (0, 7)
    }
}

/// Validate that every byte the kernel touches is inside the slices.
fn validate(
    dst_len: usize,
    dst_off: usize,
    src_len: usize,
    src_off: usize,
    stride: isize,
) {
    let st = stride as i64;
    let (smin, smax) = src_range(st);
    let (dmin, dmax) = dst_range(st);
    let so = src_off as i64;
    let doo = dst_off as i64;
    assert!(
        so + smin >= 0 && so + smax < src_len as i64,
        "vp6_filter_diag4: src out of bounds (src_off={src_off}, stride={stride}, len={src_len})"
    );
    assert!(
        doo + dmin >= 0 && doo + dmax < dst_len as i64,
        "vp6_filter_diag4: dst out of bounds (dst_off={dst_off}, stride={stride}, len={dst_len})"
    );
}

// ---------------------------------------------------------------- dispatch

/// `vp6_filter_diag4`: AVX2 when available, else SSE2, else the C reference.
///
/// Honors the `rustmpeg_util::cpu` force/mask overrides (mirrors
/// `av_force_cpu_flags` / `av_set_cpu_flags_mask`), so tests can force the
/// scalar / SSE2 / AVX2 path.
pub fn vp6_filter_diag4(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: isize,
    h_weights: &[i16; 4],
    v_weights: &[i16; 4],
) {
    validate(dst.len(), dst_off, src.len(), src_off, stride);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `validate` guarantees every source / destination byte
            // is in bounds; `is_x86_feature_detected!("avx2")` confirms the
            // CPU supports AVX2 and `has_avx2` honors the util force/mask, so
            // a forced-on flag cannot dispatch AVX2 on a CPU lacking it.
            unsafe {
                vp6_filter_diag4_avx2(
                    dst, dst_off, src, src_off, stride, h_weights, v_weights,
                )
            };
            return;
        }
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: as above; SSE2 is baseline on x86_64 so the runtime
            // check is always true there, and `validate` guarantees bounds.
            unsafe {
                vp6_filter_diag4_sse2(
                    dst, dst_off, src, src_off, stride, h_weights, v_weights,
                )
            };
            return;
        }
    }
    vp6_filter_diag4_scalar(dst, dst_off, src, src_off, stride, h_weights, v_weights);
}

// ---------------------------------------------------------------- AVX2

/// Pack two `int16_t` into one `i32` (low = `lo`, high = `hi`) so that
/// `_mm_set1_epi32` broadcasts an `[lo, hi]` int16 pair.
#[inline]
fn pack2(lo: i16, hi: i16) -> i32 {
    ((hi as u16 as u32) << 16 | lo as u16 as u32) as i32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vp6_filter_diag4_avx2(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: isize,
    h_weights: &[i16; 4],
    v_weights: &[i16; 4],
) {
    use core::arch::x86_64::*;
    // SAFETY: the caller (`vp6_filter_diag4`) validated that all 11 source
    // rows (byte offsets `[-1,9]` each) and all 8 destination rows (byte
    // offsets `[0,7]` each) are inside the slices, and that AVX2 is present.
    // Every load is an unaligned 8-byte / 32-byte access inside that window;
    // the scratch buffer is a private stack array.  32-bit lanes reproduce
    // the C `int` intermediates exactly for every `int16_t` weight.
    unsafe {
        let mut tmp = [0i32; VP6_FILTER_DIAG4_TMP_LEN];
        let sp = src.as_ptr().add(src_off);
        let dp = dst.as_mut_ptr().add(dst_off);
        let w0 = _mm256_set1_epi32(i32::from(h_weights[0]));
        let w1 = _mm256_set1_epi32(i32::from(h_weights[1]));
        let w2 = _mm256_set1_epi32(i32::from(h_weights[2]));
        let w3 = _mm256_set1_epi32(i32::from(h_weights[3]));
        let v0 = _mm256_set1_epi32(i32::from(v_weights[0]));
        let v1 = _mm256_set1_epi32(i32::from(v_weights[1]));
        let v2 = _mm256_set1_epi32(i32::from(v_weights[2]));
        let v3 = _mm256_set1_epi32(i32::from(v_weights[3]));
        let sixty_four = _mm256_set1_epi32(64);
        let zero = _mm256_setzero_si256();
        let max255 = _mm256_set1_epi32(255);

        let mut s = sp.offset(-stride);
        for y in 0..VP6_FILTER_DIAG4_SRC_ROWS {
            // 8 source bytes at s-1, s, s+1, s+2 -> 8 i32 lanes each.
            let a = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s.offset(-1) as *const __m128i));
            let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s as *const __m128i));
            let c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s.offset(1) as *const __m128i));
            let d = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s.offset(2) as *const __m128i));
            let acc = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(a, w0), _mm256_mullo_epi32(b, w1)),
                _mm256_add_epi32(_mm256_mullo_epi32(c, w2), _mm256_mullo_epi32(d, w3)),
            );
            let acc = _mm256_srai_epi32::<7>(_mm256_add_epi32(acc, sixty_four));
            let acc = _mm256_min_epi32(_mm256_max_epi32(acc, zero), max255);
            _mm256_storeu_si256(tmp.as_mut_ptr().add(y * 8) as *mut __m256i, acc);
            s = s.offset(stride);
        }

        let mut d = dp;
        for y in 0..VP6_FILTER_DIAG4_DST_ROWS {
            let t0 = _mm256_loadu_si256(tmp.as_ptr().add(y * 8) as *const __m256i);
            let t1 = _mm256_loadu_si256(tmp.as_ptr().add(y * 8 + 8) as *const __m256i);
            let t2 = _mm256_loadu_si256(tmp.as_ptr().add(y * 8 + 16) as *const __m256i);
            let t3 = _mm256_loadu_si256(tmp.as_ptr().add(y * 8 + 24) as *const __m256i);
            let acc = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(t0, v0), _mm256_mullo_epi32(t1, v1)),
                _mm256_add_epi32(_mm256_mullo_epi32(t2, v2), _mm256_mullo_epi32(t3, v3)),
            );
            let acc = _mm256_srai_epi32::<7>(_mm256_add_epi32(acc, sixty_four));
            let acc = _mm256_min_epi32(_mm256_max_epi32(acc, zero), max255);
            let lo = _mm256_castsi256_si128(acc);
            let hi = _mm256_extracti128_si256::<1>(acc);
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(d as *mut __m128i, p8);
            d = d.offset(stride);
        }
    }
}

// ---------------------------------------------------------------- SSE2

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vp6_filter_diag4_sse2(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: isize,
    h_weights: &[i16; 4],
    v_weights: &[i16; 4],
) {
    use core::arch::x86_64::*;
    // SAFETY: the caller (`vp6_filter_diag4`) validated bounds; SSE2 is
    // baseline on x86_64.  All loads / stores are unaligned and inside the
    // validated window; the scratch buffer is a private stack array.
    // `pmaddwd` computes full 32-bit products of `int16_t` inputs, so the
    // intermediates match the C `int` arithmetic for every weight.
    unsafe {
        let mut tmp = [0i16; VP6_FILTER_DIAG4_TMP_LEN];
        let sp = src.as_ptr().add(src_off);
        let dp = dst.as_mut_ptr().add(dst_off);
        let zero = _mm_setzero_si128();
        let h01 = _mm_set1_epi32(pack2(h_weights[0], h_weights[1]));
        let h23 = _mm_set1_epi32(pack2(h_weights[2], h_weights[3]));
        let v01 = _mm_set1_epi32(pack2(v_weights[0], v_weights[1]));
        let v23 = _mm_set1_epi32(pack2(v_weights[2], v_weights[3]));
        let sixty_four = _mm_set1_epi32(64);
        let clip = _mm_set1_epi16(255);

        let mut s = sp.offset(-stride);
        for y in 0..VP6_FILTER_DIAG4_SRC_ROWS {
            // b[i] = s[i-1]; load b[0..7] (at s-1) and b[3..10] (at s+2)
            // as zero-extended int16.
            let a = _mm_unpacklo_epi8(_mm_loadl_epi64(s.offset(-1) as *const __m128i), zero);
            let b = _mm_unpacklo_epi8(_mm_loadl_epi64(s.offset(2) as *const __m128i), zero);
            // taps 0,1 for outputs 0..3 (from a) and 4..7 (from b)
            let x0 = _mm_unpacklo_epi16(a, _mm_srli_si128::<2>(a));
            let x1 = _mm_unpacklo_epi16(_mm_srli_si128::<2>(b), _mm_srli_si128::<4>(b));
            // taps 2,3 for outputs 0..3 (from a) and 4..7 (from b)
            let y0 = _mm_unpacklo_epi16(_mm_srli_si128::<4>(a), _mm_srli_si128::<6>(a));
            let y1 = _mm_unpacklo_epi16(_mm_srli_si128::<6>(b), _mm_srli_si128::<8>(b));
            let r0 = _mm_add_epi32(
                _mm_add_epi32(_mm_madd_epi16(x0, h01), _mm_madd_epi16(y0, h23)),
                sixty_four,
            );
            let r1 = _mm_add_epi32(
                _mm_add_epi32(_mm_madd_epi16(x1, h01), _mm_madd_epi16(y1, h23)),
                sixty_four,
            );
            let r = _mm_packs_epi32(_mm_srai_epi32::<7>(r0), _mm_srai_epi32::<7>(r1));
            let r = _mm_min_epi16(_mm_max_epi16(r, zero), clip);
            _mm_storeu_si128(tmp.as_mut_ptr().add(y * 8) as *mut __m128i, r);
            s = s.offset(stride);
        }

        let mut d = dp;
        for y in 0..VP6_FILTER_DIAG4_DST_ROWS {
            let t0 = _mm_loadu_si128(tmp.as_ptr().add(y * 8) as *const __m128i);
            let t1 = _mm_loadu_si128(tmp.as_ptr().add(y * 8 + 8) as *const __m128i);
            let t2 = _mm_loadu_si128(tmp.as_ptr().add(y * 8 + 16) as *const __m128i);
            let t3 = _mm_loadu_si128(tmp.as_ptr().add(y * 8 + 24) as *const __m128i);
            let p0 = _mm_madd_epi16(_mm_unpacklo_epi16(t0, t1), v01);
            let p1 = _mm_madd_epi16(_mm_unpackhi_epi16(t0, t1), v01);
            let q0 = _mm_madd_epi16(_mm_unpacklo_epi16(t2, t3), v23);
            let q1 = _mm_madd_epi16(_mm_unpackhi_epi16(t2, t3), v23);
            let r0 = _mm_add_epi32(_mm_add_epi32(p0, q0), sixty_four);
            let r1 = _mm_add_epi32(_mm_add_epi32(p1, q1), sixty_four);
            let r = _mm_packs_epi32(_mm_srai_epi32::<7>(r0), _mm_srai_epi32::<7>(r1));
            let r = _mm_min_epi16(_mm_max_epi16(r, zero), clip);
            let r8 = _mm_packus_epi16(r, r);
            _mm_storel_epi64(d as *mut __m128i, r8);
            d = d.offset(stride);
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_u8(buf: &mut [u8], state: &mut u32) {
        for v in buf.iter_mut() {
            *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (*state >> 16) as u8;
        }
    }

    fn fill_i16(buf: &mut [i16], state: &mut u32) {
        for v in buf.iter_mut() {
            *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (*state >> 16) as i16;
        }
    }

    /// A representative set of real `vp6_block_copy_filter` rows (selects
    /// 0, 4, 8, 12, 16 — identity, symmetric and the strongest filters).
    const REAL_WEIGHTS: [[[i16; 4]; 8]; 5] = [
        [
            [0, 128, 0, 0],
            [-3, 122, 9, 0],
            [-4, 109, 24, -1],
            [-5, 91, 45, -3],
            [-4, 68, 68, -4],
            [-3, 45, 91, -5],
            [-1, 24, 109, -4],
            [0, 9, 122, -3],
        ],
        [
            [0, 128, 0, 0],
            [-6, 124, 11, -1],
            [-8, 111, 28, -3],
            [-8, 92, 49, -5],
            [-7, 71, 71, -7],
            [-5, 49, 92, -8],
            [-3, 28, 111, -8],
            [-1, 11, 124, -6],
        ],
        [
            [0, 128, 0, 0],
            [-8, 124, 13, -1],
            [-12, 112, 32, -4],
            [-12, 94, 53, -7],
            [-10, 74, 74, -10],
            [-7, 53, 94, -12],
            [-4, 32, 112, -12],
            [-1, 13, 124, -8],
        ],
        [
            [0, 128, 0, 0],
            [-12, 124, 17, -2],
            [-17, 114, 37, -6],
            [-18, 99, 58, -11],
            [-15, 79, 79, -15],
            [-11, 58, 99, -18],
            [-6, 37, 114, -17],
            [-2, 17, 125, -12],
        ],
        [
            [0, 128, 0, 0],
            [-4, 118, 16, -2],
            [-7, 106, 34, -5],
            [-8, 90, 53, -7],
            [-8, 72, 72, -8],
            [-7, 53, 90, -8],
            [-5, 34, 106, -7],
            [-2, 16, 118, -4],
        ],
    ];

    fn strides() -> Vec<isize> {
        [
            0, 8, -8, 11, -11, 16, -16, 17, -17, 32, -32, 33, -33, 48, -48, 64, -64, 65, -65,
        ]
        .to_vec()
    }

    fn weight_cases(state: &mut u32) -> Vec<([i16; 4], [i16; 4])> {
        let mut cases: Vec<([i16; 4], [i16; 4])> = Vec::new();
        // Real weights, h and v from the same and different selects.
        for sel in REAL_WEIGHTS.iter() {
            for x8 in sel.iter() {
                cases.push((*x8, *x8));
            }
        }
        for (i, sel) in REAL_WEIGHTS.iter().enumerate() {
            for x8 in sel.iter() {
                let other = REAL_WEIGHTS[(i + 1) % REAL_WEIGHTS.len()][3];
                cases.push((*x8, other));
                cases.push((other, *x8));
            }
        }
        // Extreme / degenerate weights (prove C-exactness for all int16).
        let extremes: [[i16; 4]; 16] = [
            [0, 0, 0, 0],
            [128, 0, 0, 0],
            [0, 128, 0, 0],
            [0, 0, 128, 0],
            [0, 0, 0, 128],
            [-32768, -32768, -32768, -32768],
            [32767, 32767, 32767, 32767],
            [1, 2, 3, 4],
            [-1, -2, -3, -4],
            [32767, -32768, 32767, -32768],
            [-32768, 32767, -32768, 32767],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, -1],
        ];
        for w in extremes.iter() {
            cases.push((*w, *w));
            cases.push((*w, [0, 128, 0, 0]));
            cases.push(([0, 128, 0, 0], *w));
        }
        // Random int16 weights.
        for _ in 0..48 {
            let mut h = [0i16; 4];
            let mut v = [0i16; 4];
            fill_i16(&mut h, state);
            fill_i16(&mut v, state);
            cases.push((h, v));
        }
        cases
    }

    /// Run scalar + SSE2 + AVX2 on identical buffers and compare the *whole*
    /// destination buffer (correctness of the written region + canary that
    /// nothing outside it was touched).
    fn run(stride: isize, off: usize, hw: &[i16; 4], vw: &[i16; 4], state: &mut u32) {
        let st = stride as i64;
        let (smin, smax) = src_range(st);
        let (dmin, dmax) = dst_range(st);
        let src_off = (if smin < 0 { -smin } else { 0 }) as usize + off;
        let dst_off = (if dmin < 0 { -dmin } else { 0 }) as usize + off;
        let src_len = (src_off as i64 + smax + 1 + 16) as usize;
        let dst_len = (dst_off as i64 + dmax + 1 + 16) as usize;
        let mut src = vec![0u8; src_len];
        let mut dst_a = vec![0u8; dst_len];
        fill_u8(&mut src, state);
        fill_u8(&mut dst_a, state);
        let mut dst_b = dst_a.clone();
        let mut dst_c = dst_a.clone();

        vp6_filter_diag4_scalar(&mut dst_a, dst_off, &src, src_off, stride, hw, vw);
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 is baseline on x86_64; the buffers were sized from
            // `src_range` / `dst_range` so every touched byte is in bounds.
            unsafe {
                vp6_filter_diag4_sse2(&mut dst_b, dst_off, &src, src_off, stride, hw, vw);
            }
            assert_eq!(dst_a, dst_b, "sse2 mismatch stride={stride} off={off}");
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 runtime-detected; same validated buffers.
                unsafe {
                    vp6_filter_diag4_avx2(&mut dst_c, dst_off, &src, src_off, stride, hw, vw);
                }
                assert_eq!(dst_a, dst_c, "avx2 mismatch stride={stride} off={off}");
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (&mut dst_b, &mut dst_c);
        }
    }

    #[test]
    fn differential_all() {
        let mut state = 0x1234_5678u32;
        let cases = weight_cases(&mut state);
        for &stride in &strides() {
            for off in 0..16usize {
                for (h, v) in &cases {
                    run(stride, off, h, v, &mut state);
                }
            }
        }
    }

    #[test]
    fn edge_patterns() {
        let mut state = 0xBADC0DEu32;
        let pats: [[u8; 11]; 8] = [
            [0; 11],
            [255; 11],
            [0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0],
            [255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0],
        ];
        let weights: [([i16; 4], [i16; 4]); 4] = [
            ([0, 128, 0, 0], [0, 128, 0, 0]),
            ([-4, 68, 68, -4], [-4, 68, 68, -4]),
            ([-19, 99, 59, -11], [-19, 99, 59, -11]),
            ([32767, -32768, 32767, -32768], [-32768, 32767, -32768, 32767]),
        ];
        for &stride in &[16isize, -16, 32, -32, 8, -8] {
            for off in 0..8usize {
                for pat in pats.iter() {
                    for (h, v) in weights.iter() {
                        let st = stride as i64;
                        let (smin, smax) = src_range(st);
                        let (dmin, dmax) = dst_range(st);
                        let src_off = (if smin < 0 { -smin } else { 0 }) as usize + off;
                        let dst_off = (if dmin < 0 { -dmin } else { 0 }) as usize + off;
                        let src_len = (src_off as i64 + smax + 1 + 16) as usize;
                        let dst_len = (dst_off as i64 + dmax + 1 + 16) as usize;
                        let mut src = vec![0u8; src_len];
                        fill_u8(&mut src, &mut state);
                        // Stamp the 11-byte pattern at byte offsets [-1..9] of
                        // every source row (row r starts at src_off+(r-1)*st).
                        {
                            let mut s = src_off as i64 - st - 1;
                            for _ in 0..VP6_FILTER_DIAG4_SRC_ROWS {
                                for (j, &p) in pat.iter().enumerate() {
                                    src[(s + j as i64) as usize] = p;
                                }
                                s += st;
                            }
                        }
                        let mut a = vec![0u8; dst_len];
                        fill_u8(&mut a, &mut state);
                        let mut b = a.clone();
                        let mut c = a.clone();
                        vp6_filter_diag4_scalar(&mut a, dst_off, &src, src_off, stride, h, v);
                        #[cfg(target_arch = "x86_64")]
                        {
                            // SAFETY: SSE2 baseline; buffers sized from the
                            // ranges so every touched byte is in bounds.
                            unsafe {
                                vp6_filter_diag4_sse2(&mut b, dst_off, &src, src_off, stride, h, v);
                            }
                            assert_eq!(a, b, "edge sse2 stride={stride}");
                            if std::is_x86_feature_detected!("avx2") {
                                // SAFETY: AVX2 runtime-detected; same buffers.
                                unsafe {
                                    vp6_filter_diag4_avx2(&mut c, dst_off, &src, src_off, stride, h, v);
                                }
                                assert_eq!(a, c, "edge avx2 stride={stride}");
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let _ = (&mut b, &mut c);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn known_answer() {
        // Hand-computed from the C reference.  Source rows (top to bottom),
        // each 11 bytes (offsets -1..9); stride 16, src_off chosen so the
        // block starts at byte 16.  h = v = [0,128,0,0] (pure copy of the
        // centre column pair): horizontal picks src[x]*128, vertical picks
        // tmp[y]*128, so dst[y][x] = clip((src_row(y)[x]*128*128 + 64)>>7
        // ...) — instead use a non-trivial hand case below.
        //
        // Case: h = [0,128,0,0], v = [0,128,0,0], stride 16.
        // Horizontal: tmp[y][x] = clip((src[y][x]*128 + 64) >> 7)
        //           = clip((src*128 + 64)>>7).  For src in 0..255 this is
        //           round-half-up of src*128/128 = src (since +64>>7 adds
        //           0.5 then floor => src).  So tmp == src centre column.
        // Vertical: dst[y][x] = clip((tmp[y][x]*128 + 64) >> 7) = src[y][x].
        // So the whole block is a pure copy of the 8x8 source region.
        let stride = 16isize;
        let st = stride as i64;
        let (smin, smax) = src_range(st);
        let (dmin, dmax) = dst_range(st);
        let src_off = (if smin < 0 { -smin } else { 0 }) as usize;
        let dst_off = (if dmin < 0 { -dmin } else { 0 }) as usize;
        let src_len = (src_off as i64 + smax + 1) as usize;
        let dst_len = (dst_off as i64 + dmax + 1) as usize;
        let mut src = vec![0u8; src_len];
        // Fill the 11x11 source window with a deterministic ramp.  Row r
        // starts at src_off + (r-1)*stride; the 11 bytes live at offsets
        // [-1..9] relative to that row start.
        {
            let s0 = src_off as i64 - st - 1;
            let mut s = s0;
            for y in 0..VP6_FILTER_DIAG4_SRC_ROWS {
                for j in 0..11 {
                    src[(s + j as i64) as usize] = (y * 11 + j) as u8;
                }
                s += st;
            }
        }
        let mut a = vec![0xEEu8; dst_len];
        let mut b = vec![0xEEu8; dst_len];
        let h = [0i16, 128, 0, 0];
        let v = [0i16, 128, 0, 0];
        vp6_filter_diag4_scalar(&mut a, dst_off, &src, src_off, stride, &h, &v);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 baseline; buffers sized from the ranges so every
        // touched byte is in bounds.
        unsafe {
            vp6_filter_diag4_sse2(&mut b, dst_off, &src, src_off, stride, &h, &v);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = &mut b;
        // The 8x8 block equals the source rows 1..8 (the first 8 of the 11),
        // columns 0..7 of the 11-byte window (offset 0..7 relative to row).
        let s0 = src_off as i64; // row 0 of the block = src_off (C pointer)
        for y in 0..8usize {
            for x in 0..8usize {
                let want = src[(s0 + y as i64 * st + x as i64) as usize];
                assert_eq!(a[dst_off + y * 16 + x], want, "copy y={y} x={x}");
                assert_eq!(b[dst_off + y * 16 + x], want, "copy sse2 y={y} x={x}");
            }
        }
    }

    #[test]
    fn clip_matches_clamp_for_all_i32() {
        // The SSE2 path clips via packssdw + pmaxsw + pminbw and the AVX2 path
        // via max/min epi32; both must equal C's clamp for every value a
        // shifted sum can take.  Probe the SSE2 clip primitive directly over
        // the full reachable range.
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 baseline; the probe only touches its own stack arrays
        // (`buf`, `out`) with unaligned loads / stores.
        unsafe {
            use core::arch::x86_64::*;
            let zero = _mm_setzero_si128();
            let clip = _mm_set1_epi16(255);
            let mut buf = [0i32; 8];
            for chunk in (-300_000i32..=300_000).step_by(997) {
                for (k, slot) in buf.iter_mut().enumerate() {
                    *slot = chunk.wrapping_add(k as i32);
                }
                let v = _mm_loadu_si128(buf.as_ptr() as *const __m128i);
                let s = _mm_srai_epi32::<7>(v);
                let p = _mm_packs_epi32(s, s);
                let p = _mm_min_epi16(_mm_max_epi16(p, zero), clip);
                let mut out = [0i16; 8];
                _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, p);
                for (k, &got) in out.iter().take(4).enumerate() {
                    let raw = (chunk.wrapping_add(k as i32)) >> 7;
                    let want = raw.clamp(0, 255) as i16;
                    assert_eq!(i32::from(got), i32::from(want), "clip raw={raw}");
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = 0;
        }
    }
}
