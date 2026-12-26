//! H.263 loop filter kernels from `libavcodec/x86/h263_loopfilter.asm`
//! (`FFmpeg` release/9.1) and the C reference in `libavcodec/h263dsp.c`.
//!
//! Upstream exposes two fixed-size kernels through `H263DSPContext`:
//!
//! ```text
//! void ff_h263_v_loop_filter(uint8_t *src, ptrdiff_t stride, int qscale);
//! void ff_h263_h_loop_filter(uint8_t *src, ptrdiff_t stride, int qscale);
//! ```
//!
//! * the vertical filter walks 8 columns (`x = 0..7`) and the four rows
//!   `src - 2*stride`, `src - stride`, `src`, `src + stride`;
//! * the horizontal filter walks 8 rows (`y = 0..7`) and the four columns
//!   `src - 2`, `src - 1`, `src`, `src + 1` of every row.
//!
//! Both use the same per-lane arithmetic (`h263_v_loop_filter_c` /
//! `h263_h_loop_filter_c` in `libavcodec/h263dsp.c`):
//!
//! ```text
//! strength = ff_h263_loop_filter_strength[qscale]
//! d  = (p0 - p3 + 4 * (p2 - p1)) / 8        (C truncation toward zero)
//! d1 = 0                 if d < -2*strength
//!    = -2*strength - d   if d < -strength
//!    = d                 if d < strength
//!    = 2*strength - d    if d < 2*strength
//!    = 0                 otherwise
//! p1 += d1; p2 -= d1;                       (clamped to [0,255])
//! ad1 = |d1| >> 1
//! d2  = clip((p0 - p3) / 4, -ad1, ad1)      (C truncation toward zero)
//! p0 -= d2; p3 += d2;                       (wrapping uint8_t)
//! ```
//!
//! The SSE2 kernels below are a direct translation of the `H263_LOOP_FILTER`
//! macro (vertical) and the `TRANSPOSE4X4` + store sequence (horizontal) of
//! `libavcodec/x86/h263_loopfilter.asm`.  The AVX2 kernels are a 16-lane
//! generalization of the same arithmetic: the vertical filter processes 16
//! columns per iteration and the horizontal filter 16 rows per iteration,
//! with an SSE2 8-lane chunk and a scalar tail.  Every lane computes exactly
//! the C expression above, so all paths are bit-exact with the scalar
//! reference.
//!
//! # Buffer contract
//!
//! The C API takes a raw `src` pointer; the Rust API takes the whole plane
//! (`buf`) plus the byte offset of `src` inside it (`src`).  `stride` is a
//! signed `isize` (negative strides are supported, like `ptrdiff_t`).
//! `width`/`height` generalize the upstream loop bounds (8); the fixed-size
//! wrappers [`h263_v_loop_filter`] / [`h263_h_loop_filter`] use the upstream
//! constants.
//!
//! Every byte read or written must lie inside `buf`; the safe entry points
//! validate this and panic otherwise.  The SIMD kernels additionally assume
//! that the four filtered rows are disjoint:
//!
//! * vertical: `|stride| >= width` (the row window is `width` bytes wide),
//!   or `stride == 0`.  With `stride == 0` all four rows alias the same
//!   `width` bytes, but every column is independent (`p0 == p1 == p2 ==
//!   p3` gives `n == 0`, a no-op), so the vector kernel matches the C
//!   reference.
//! * horizontal: `|stride| >= 4` (the row window is 4 bytes wide).
//!   `stride == 0` is **not** supported: all rows alias the same 4 bytes and
//!   the C reference's sequential in-place passes are not idempotent, so the
//!   vector kernel (like the upstream asm) cannot reproduce them.
//!
//! For smaller non-zero strides the C reference has cross-column / cross-row
//! read-modify-write dependencies that the vector kernels (like the upstream
//! asm) do not reproduce.  The safe dispatch entry points detect those cases
//! and fall back to the scalar reference, so they are always bit-exact with
//! C; only the `unsafe` SIMD kernels require the disjoint-row contract.
//!
//! # Documented limits
//!
//! * `qscale` is masked to 5 bits (`qscale & 31`); the H.263 decoder always
//!   produces 0..=31, and the C reference has UB for out-of-range values.
//! * `width`/`height` are generalized loop bounds; upstream hardcodes 8.
//! * Overlapping rows (`0 < |stride| < width` vertical, `0 < |stride| < 4`
//!   horizontal, and horizontal `stride == 0`) are outside the contract (see
//!   above).
//! * No alignment requirements: all loads/stores are unaligned, so any
//!   `src` offset works.
//!
//! # Traps
//!
//! * C `/` truncates toward zero; the asm takes `|n| >> 3` and re-applies the
//!   sign.  Both agree for every `n` (the magnitude is `|n| / 8` rounded
//!   down), but a naive arithmetic shift would not.
//! * `p1`/`p2` are clamped to `[0,255]` (the C `if (p & 256)` trick, the asm
//!   `paddusb`/`psubusb`), while `p0`/`p3` wrap modulo 256 (asm `paddb`/
//!   `psubb`).  Mixing the two is a classic bug.
//! * The asm computes `p0 - p3` in 16-bit words and saturates to a signed
//!   byte (`packsswb`) before taking the absolute value.  Values above 127
//!   saturate, but the result is then masked with `2*|d1| <= 48`, so the
//!   saturation never changes the final `d2`; the AVX2 path computes the
//!   same `d2` directly in 16-bit lanes.
//! * The horizontal asm transposes two 4x4 blocks into 8 column vectors,
//!   runs the vertical macro on a 32-byte stack scratch buffer, and
//!   transposes the results back.  The scratch layout is
//!   `[col-2 rows0-3, col-2 rows4-7, col-1 rows0-3, ...]`.
//! * `ff_h263_loop_filter_strength` is indexed by the raw qscale; the table
//!   has 32 entries.

use crate::dispatch::{has_avx2, has_sse2};

/// `ff_h263_loop_filter_strength` (`libavcodec/h263dsp.c`).
pub const H263_LOOP_FILTER_STRENGTH: [u8; 32] = [
    0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11,
    12, 12, 12,
];

/// Columns filtered by the upstream C/asm vertical kernel.
pub const H263_V_LOOP_FILTER_WIDTH: usize = 8;
/// Rows filtered by the upstream C/asm horizontal kernel.
pub const H263_H_LOOP_FILTER_HEIGHT: usize = 8;

/// `ff_h263_loop_filter_strength[qscale]`.
///
/// The decoder guarantees `qscale` in `0..=31`; masking keeps the port total
/// for out-of-range callers (the C reference would read out of bounds).
#[inline]
#[must_use]
fn strength(qscale: i32) -> i32 {
    H263_LOOP_FILTER_STRENGTH[(qscale & 31) as usize] as i32
}

// ---------------------------------------------------------------- scalar

/// Scalar C reference for the vertical filter, columns `x0..x1`.
///
/// Literal transcription of `h263_v_loop_filter_c`: truncating division,
/// `p1`/`p2` clamped to `[0,255]`, `p0`/`p3` wrapping modulo 256.
fn v_scalar_range(buf: &mut [u8], src: usize, stride: isize, s: i32, x0: usize, x1: usize) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in x0..x1 {
        let base = base0 + x as i64;
        let p0 = buf[(base - 2 * st) as usize] as i32;
        let mut p1 = buf[(base - st) as usize] as i32;
        let mut p2 = buf[base as usize] as i32;
        let p3 = buf[(base + st) as usize] as i32;
        let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
        let d1 = if d < -2 * s {
            0
        } else if d < -s {
            -2 * s - d
        } else if d < s {
            d
        } else if d < 2 * s {
            2 * s - d
        } else {
            0
        };
        p1 += d1;
        p2 -= d1;
        if p1 & 256 != 0 {
            p1 = !(p1 >> 31);
        }
        if p2 & 256 != 0 {
            p2 = !(p2 >> 31);
        }
        buf[(base - st) as usize] = p1 as u8;
        buf[base as usize] = p2 as u8;
        let ad1 = d1.abs() >> 1;
        let d2 = ((p0 - p3) / 4).clamp(-ad1, ad1);
        buf[(base - 2 * st) as usize] = (p0 - d2) as u8;
        buf[(base + st) as usize] = (p3 + d2) as u8;
    }
}

/// Scalar C reference for the horizontal filter, rows `y0..y1`.
///
/// Literal transcription of `h263_h_loop_filter_c`.
fn h_scalar_range(buf: &mut [u8], src: usize, stride: isize, s: i32, y0: usize, y1: usize) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in y0..y1 {
        let base = base0 + y as i64 * st;
        let p0 = buf[(base - 2) as usize] as i32;
        let mut p1 = buf[(base - 1) as usize] as i32;
        let mut p2 = buf[base as usize] as i32;
        let p3 = buf[(base + 1) as usize] as i32;
        let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
        let d1 = if d < -2 * s {
            0
        } else if d < -s {
            -2 * s - d
        } else if d < s {
            d
        } else if d < 2 * s {
            2 * s - d
        } else {
            0
        };
        p1 += d1;
        p2 -= d1;
        if p1 & 256 != 0 {
            p1 = !(p1 >> 31);
        }
        if p2 & 256 != 0 {
            p2 = !(p2 >> 31);
        }
        buf[(base - 1) as usize] = p1 as u8;
        buf[base as usize] = p2 as u8;
        let ad1 = d1.abs() >> 1;
        let d2 = ((p0 - p3) / 4).clamp(-ad1, ad1);
        buf[(base - 2) as usize] = (p0 - d2) as u8;
        buf[(base + 1) as usize] = (p3 + d2) as u8;
    }
}

/// Scalar C reference, generalized to `width` columns.
///
/// Upstream `h263_v_loop_filter_c` hardcodes `width = 8`.
pub fn h263_v_loop_filter_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    qscale: i32,
    width: usize,
) {
    v_scalar_range(buf, src, stride, strength(qscale), 0, width);
}

/// Scalar C reference, generalized to `height` rows.
///
/// Upstream `h263_h_loop_filter_c` hardcodes `height = 8`.
pub fn h263_h_loop_filter_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    qscale: i32,
    height: usize,
) {
    h_scalar_range(buf, src, stride, strength(qscale), 0, height);
}

// ---------------------------------------------------------------- validation

/// Lowest/highest byte offset touched by the vertical filter.
#[inline]
#[must_use]
fn v_range(src: usize, stride: isize, width: usize) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let w = i64::try_from(width).unwrap_or(i64::MAX);
    let mut lo = base;
    let mut hi = base.saturating_add(w).saturating_sub(1);
    for k in [-2i64, -1, 0, 1] {
        let d = k.saturating_mul(st);
        lo = lo.min(base.saturating_add(d));
        hi = hi.max(base.saturating_add(d).saturating_add(w).saturating_sub(1));
    }
    (lo, hi)
}

/// Lowest/highest byte offset touched by the horizontal filter.
#[inline]
#[must_use]
fn h_range(src: usize, stride: isize, height: usize) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let h = i64::try_from(height).unwrap_or(i64::MAX);
    let last = h.saturating_sub(1).saturating_mul(st);
    let (lo_row, hi_row) = if st >= 0 { (0, last) } else { (last, 0) };
    (
        base.saturating_add(lo_row).saturating_sub(2),
        base.saturating_add(hi_row).saturating_add(1),
    )
}

/// Check that the vertical filter's accesses all lie inside `buf`.
fn validate_v(len: usize, src: usize, stride: isize, width: usize) {
    if width == 0 {
        return;
    }
    let (lo, hi) = v_range(src, stride, width);
    assert!(
        lo >= 0,
        "h263 v loop filter: access below buffer (offset {lo})"
    );
    assert!(
        hi < i64::try_from(len).unwrap_or(i64::MAX),
        "h263 v loop filter: access past buffer (offset {hi}, len {len})"
    );
}

/// Check that the horizontal filter's accesses all lie inside `buf`.
fn validate_h(len: usize, src: usize, stride: isize, height: usize) {
    if height == 0 {
        return;
    }
    let (lo, hi) = h_range(src, stride, height);
    assert!(
        lo >= 0,
        "h263 h loop filter: access below buffer (offset {lo})"
    );
    assert!(
        hi < i64::try_from(len).unwrap_or(i64::MAX),
        "h263 h loop filter: access past buffer (offset {hi}, len {len})"
    );
}

// ---------------------------------------------------------------- dispatch

/// Runtime-dispatched vertical H.263 loop filter, `width` columns.
///
/// AVX2 processes 16 columns per iteration, SSE2 8, and the scalar C
/// reference handles the tail.  Falls back to the scalar reference when the
/// effective CPU flags (see [`crate::dispatch`]) do not advertise the feature
/// or when the rows overlap (`0 < |stride| < width`), where the C reference's
/// cross-column read-modify-write dependencies require the sequential path.
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn h263_v_loop_filter_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    qscale: i32,
    width: usize,
) {
    validate_v(buf.len(), src, stride, width);
    // Overlapping rows: only the sequential scalar reference reproduces the
    // C read-modify-write order.  stride == 0 is a per-column no-op and stays
    // on the vector path.
    if stride != 0 && width > stride.unsigned_abs() {
        h263_v_loop_filter_scalar(buf, src, stride, qscale, width);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and `validate_v` proved that every
            // byte the kernel touches is inside `buf`.
            unsafe { h263_v_loop_filter_avx2(buf, src, stride, qscale, width) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and `validate_v` proved that every
            // byte the kernel touches is inside `buf`.
            unsafe { h263_v_loop_filter_sse2(buf, src, stride, qscale, width) };
            return;
        }
    }
    h263_v_loop_filter_scalar(buf, src, stride, qscale, width);
}

/// Runtime-dispatched horizontal H.263 loop filter, `height` rows.
///
/// AVX2 processes 16 rows per iteration, SSE2 8, and the scalar C reference
/// handles the tail.  Falls back to the scalar reference when the effective
/// CPU flags (see [`crate::dispatch`]) do not advertise the feature or when
/// the 4-byte row windows overlap (`stride == 0` or `0 < |stride| < 4`),
/// where the C reference's sequential in-place passes require the scalar
/// path.
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn h263_h_loop_filter_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    qscale: i32,
    height: usize,
) {
    validate_h(buf.len(), src, stride, height);
    // Overlapping row windows: only the sequential scalar reference
    // reproduces the C read-modify-write order.
    if stride == 0 || stride.unsigned_abs() < 4 {
        h263_h_loop_filter_scalar(buf, src, stride, qscale, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and `validate_h` proved that every
            // byte the kernel touches is inside `buf`.
            unsafe { h263_h_loop_filter_avx2(buf, src, stride, qscale, height) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and `validate_h` proved that every
            // byte the kernel touches is inside `buf`.
            unsafe { h263_h_loop_filter_sse2(buf, src, stride, qscale, height) };
            return;
        }
    }
    h263_h_loop_filter_scalar(buf, src, stride, qscale, height);
}

/// Upstream-sized vertical filter: exactly [`H263_V_LOOP_FILTER_WIDTH`] (8)
/// columns, dispatched.
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn h263_v_loop_filter(buf: &mut [u8], src: usize, stride: isize, qscale: i32) {
    h263_v_loop_filter_wide(
        buf,
        src,
        stride,
        qscale,
        H263_V_LOOP_FILTER_WIDTH,
    );
}

/// Upstream-sized horizontal filter: exactly [`H263_H_LOOP_FILTER_HEIGHT`]
/// (8) rows, dispatched.
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn h263_h_loop_filter(buf: &mut [u8], src: usize, stride: isize, qscale: i32) {
    h263_h_loop_filter_wide(
        buf,
        src,
        stride,
        qscale,
        H263_H_LOOP_FILTER_HEIGHT,
    );
}

// ---------------------------------------------------------------- SSE2

/// One 8-column chunk of the `H263_LOOP_FILTER` asm macro.
///
/// `p0`/`p1`/`p2`/`p3` point at the four filtered rows (8 readable and
/// writable bytes each).  Faithful SSE2 translation of the macro body:
/// `movq`/`punpcklbw` zero-extension, `psubw`/`paddw`/`psllw` for `n`,
/// `pcmpgtw` sign mask, `psrlw 3` magnitude, `packuswb`/`packsswb`,
/// `psubusb`/`paddusb` clamping and `psubb`/`paddb` wrapping stores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn v_sse2_chunk(p0: *mut u8, p1: *mut u8, p2: *mut u8, p3: *mut u8, s: i32) {
    use core::arch::x86_64::*;
    // SAFETY: the caller guarantees SSE2 and eight readable/writable bytes
    // at each of p0..p3 (the four rows are disjoint or stride == 0).  All
    // loads/stores are unaligned (`movq`/`movd` semantics).
    unsafe {
        let zero = _mm_setzero_si128();
        // movq m0, [%1] / movq m6, [%4]
        let m0 = _mm_loadl_epi64(p0 as *const __m128i);
        let m6 = _mm_loadl_epi64(p3 as *const __m128i);
        // mova m5, m0
        let m5 = m0;
        // punpcklbw m0, m7 / punpcklbw m6, m7
        let m0 = _mm_unpacklo_epi8(m0, zero);
        let m6 = _mm_unpacklo_epi8(m6, zero);
        // psubw m0, m6
        let m0 = _mm_sub_epi16(m0, m6); // p0 - p3
        // movq m2, [%2] / movq m1, [%3]
        let m2 = _mm_loadl_epi64(p1 as *const __m128i);
        let m1 = _mm_loadl_epi64(p2 as *const __m128i);
        // mova m3, m2 / mova m4, m1
        let m3 = m2;
        let m4 = m1;
        // punpcklbw m2, m7 / punpcklbw m1, m7
        let m2 = _mm_unpacklo_epi8(m2, zero);
        let m1 = _mm_unpacklo_epi8(m1, zero);
        // psubw m1, m2 / psllw m1, 2
        let m1 = _mm_slli_epi16(_mm_sub_epi16(m1, m2), 2); // 4*(p2 - p1)
        // movd m2, %5
        let m2 = _mm_cvtsi32_si128(s);
        // paddw m1, m0
        let m1 = _mm_add_epi16(m1, m0); // n
        // pxor m6, m6 / pcmpgtw m6, m1
        let m6 = _mm_cmpgt_epi16(zero, m1); // sign mask
        // punpcklbw m2, m2
        let m2 = _mm_unpacklo_epi8(m2, m2); // strength word
        // pxor m1, m6 / psubw m1, m6
        let m1 = _mm_sub_epi16(_mm_xor_si128(m1, m6), m6); // |n|
        // psrlw m1, 3
        let m1 = _mm_srli_epi16(m1, 3); // u = |n| >> 3
        // packuswb m1, m7
        let m1 = _mm_packus_epi16(m1, zero); // u bytes
        // pshuflw m2, m2, 0
        let m2 = _mm_shufflelo_epi16(m2, 0); // s, s, s, s
        // packsswb m6, m7
        let m6 = _mm_packs_epi16(m6, zero); // sign bytes
        // psubusb m2, m1
        let m2 = _mm_subs_epu8(m2, m1); // t = max(s - u, 0)
        // mova m7, m2 / psubusb m7, m1
        let m7 = _mm_subs_epu8(m2, m1); // max(s - 2u, 0)
        // psubb m2, m7
        let m2 = _mm_sub_epi8(m2, m7); // |d1|
        // pxor m3, m6 / pxor m4, m6
        let m3 = _mm_xor_si128(m3, m6);
        let m4 = _mm_xor_si128(m4, m6);
        // paddusb m3, m2 / psubusb m4, m2
        let m3 = _mm_adds_epu8(m3, m2);
        let m4 = _mm_subs_epu8(m4, m2);
        // pxor m7, m7
        let m7 = zero;
        // pxor m3, m6 / pxor m4, m6
        let m3 = _mm_xor_si128(m3, m6);
        let m4 = _mm_xor_si128(m4, m6);
        // paddusb m2, m2
        let m2 = _mm_adds_epu8(m2, m2); // 2*|d1|
        // packsswb m0, m7
        let m0 = _mm_packs_epi16(m0, zero); // saturating p0 - p3 bytes
        // pcmpgtb m7, m0
        let m7 = _mm_cmpgt_epi8(m7, m0); // sign(p0 - p3)
        // pxor m0, m7 / psubb m0, m7
        let m0 = _mm_sub_epi8(_mm_xor_si128(m0, m7), m7); // |p0 - p3|
        // mova m1, m0
        let m1 = m0;
        // psubusb m0, m2
        let m0 = _mm_subs_epu8(m0, m2); // max(|p0-p3| - 2|d1|, 0)
        // psubb m1, m0
        let m1 = _mm_sub_epi8(m1, m0); // min(|p0-p3|, 2|d1|)
        // pand m1, [pb_FC]
        let m1 = _mm_and_si128(m1, _mm_set1_epi8(-4)); // pb_FC = 0xFC
        // psrlw m1, 2
        let m1 = _mm_srli_epi16(m1, 2); // |d2|
        // pxor m1, m7 / psubb m1, m7
        let m1 = _mm_sub_epi8(_mm_xor_si128(m1, m7), m7); // d2
        // movq m6, [%4]
        let m6 = _mm_loadl_epi64(p3 as *const __m128i);
        // psubb m5, m1 / paddb m6, m1
        let m5 = _mm_sub_epi8(m5, m1);
        let m6 = _mm_add_epi8(m6, m1);
        // movq [r3], m3 / movq [r0], m4 / movq [r4], m5 / movq [r0+r1], m6
        _mm_storel_epi64(p1 as *mut __m128i, m3);
        _mm_storel_epi64(p2 as *mut __m128i, m4);
        _mm_storel_epi64(p0 as *mut __m128i, m5);
        _mm_storel_epi64(p3 as *mut __m128i, m6);
    }
}

/// `TRANSPOSE4X4` asm macro: load 4 bytes from each of 4 rows and transpose
/// the 4x4 byte block into the low 4 dwords (one column per dword).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose4x4(p: *mut u8, stride: isize) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: the caller guarantees 4 readable bytes at p, p+stride,
    // p+2*stride and p+3*stride.  `read_unaligned` matches the asm `movd`.
    unsafe {
        let a0 = _mm_cvtsi32_si128((p as *const i32).read_unaligned());
        let a1 = _mm_cvtsi32_si128((p.wrapping_offset(stride) as *const i32).read_unaligned());
        let a2 = _mm_cvtsi32_si128((p.wrapping_offset(2 * stride) as *const i32).read_unaligned());
        let a3 = _mm_cvtsi32_si128((p.wrapping_offset(3 * stride) as *const i32).read_unaligned());
        let t0 = _mm_unpacklo_epi8(a0, a1);
        let t1 = _mm_unpacklo_epi8(a2, a3);
        _mm_unpacklo_epi16(t0, t1)
    }
}

/// Store the low dword of `v` at `base + delta` (asm `movd`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store_row(base: *mut u8, delta: isize, v: core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: the caller guarantees 4 writable bytes at base + delta.
    unsafe {
        _mm_storeu_si32(base.wrapping_offset(delta), v);
    }
}

/// One 8-row chunk of the horizontal asm: two `TRANSPOSE4X4` blocks, the
/// 32-byte stack scratch layout, the shared 8-lane macro and the inverse
/// transpose + `movd` stores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn h_sse2_chunk(base: *mut u8, stride: isize, s: i32) {
    use core::arch::x86_64::*;
    // SAFETY: the caller guarantees 8 readable/writable rows of 4 bytes at
    // base + y*stride (y = 0..7) and that the rows are disjoint (|stride|
    // >= 4).  `base` is the asm's `r0 = src - 2` (the
    // src-2 .. src+1 column window).  The 32-byte scratch buffer is on the
    // stack.
    unsafe {
        let r0 = base;
        let r4 = base.wrapping_offset(4 * stride);
        let m0 = transpose4x4(r0, stride);
        let m1 = transpose4x4(r4, stride);
        // punpckldq / punpckhdq: stack layout
        //   [col-2 rows0-3, col-2 rows4-7, col-1 rows0-3, col-1 rows4-7,
        //    col0 rows0-3, col0 rows4-7, col+1 rows0-3, col+1 rows4-7]
        let lo = _mm_unpacklo_epi32(m0, m1);
        let hi = _mm_unpackhi_epi32(m0, m1);
        let mut stack = [0u8; 32];
        let sp = stack.as_mut_ptr();
        _mm_storeu_si128(sp as *mut __m128i, lo);
        _mm_storeu_si128(sp.add(16) as *mut __m128i, hi);
        // H263_LOOP_FILTER rsp, rsp+8, rsp+16, rsp+24, r2d
        v_sse2_chunk(sp, sp.add(8), sp.add(16), sp.add(24), s);
        // Reload the four filtered column vectors.
        let m5 = _mm_loadl_epi64(sp as *const __m128i);
        let m3 = _mm_loadl_epi64(sp.add(8) as *const __m128i);
        let m4 = _mm_loadl_epi64(sp.add(16) as *const __m128i);
        let m6 = _mm_loadl_epi64(sp.add(24) as *const __m128i);
        // punpcklbw m5, m3 / punpcklbw m4, m6
        let a = _mm_unpacklo_epi8(m5, m3);
        let b = _mm_unpacklo_epi8(m4, m6);
        // punpcklwd / punpckhwd: rows 0..3 / rows 4..7, 4 bytes each
        let lo_rows = _mm_unpacklo_epi16(a, b);
        let hi_rows = _mm_unpackhi_epi16(a, b);
        // movd stores (the asm uses pshufd/punpckhdq to reach each dword).
        store_row(r0, 0, lo_rows);
        store_row(r4, 0, hi_rows);
        store_row(r0, stride, _mm_shuffle_epi32(lo_rows, 1));
        store_row(r4, stride, _mm_shuffle_epi32(hi_rows, 1));
        store_row(r0, 2 * stride, _mm_shuffle_epi32(lo_rows, 2));
        store_row(r4, 2 * stride, _mm_shuffle_epi32(hi_rows, 2));
        store_row(r0, 3 * stride, _mm_shuffle_epi32(lo_rows, 3));
        store_row(r4, 3 * stride, _mm_shuffle_epi32(hi_rows, 3));
    }
}

/// SSE2 vertical H.263 loop filter, `width` columns.
///
/// # Safety
///
/// The caller must guarantee that every byte accessed by the filter (see the\r\n/// module-level buffer contract) lies inside `buf`, that the four filtered rows are disjoint
/// (`|stride| >= width` or `stride == 0`) and that SSE2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h263_v_loop_filter_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    qscale: i32,
    width: usize,
) {
    // The asm macro receives 2*strength (`shl r2d, 1`); the scalar C
    // reference uses the raw table value and doubles it in the d1 bounds.
    let strength = strength(qscale);
    let s = 2 * strength;
    let base = buf.as_mut_ptr();
    let mut x = 0usize;
    while x + 8 <= width {
        let p = base.wrapping_offset(src as isize + x as isize);
        // SAFETY: the caller validated the whole [x, width) range and the
        // row-disjointness contract; the chunk touches exactly columns
        // x..x+7 of the four rows.
        unsafe {
            v_sse2_chunk(
                p.wrapping_offset(-2 * stride),
                p.wrapping_offset(-stride),
                p,
                p.wrapping_offset(stride),
                s,
            );
        }
        x += 8;
    }
    v_scalar_range(buf, src, stride, strength, x, width);
}

/// SSE2 horizontal H.263 loop filter, `height` rows.
///
/// # Safety
///
/// The caller must guarantee that every byte accessed by the filter (see the\r\n/// module-level buffer contract) lies inside `buf`, that the 4-byte row ranges are disjoint
/// (`|stride| >= 4`) and that SSE2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn h263_h_loop_filter_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    qscale: i32,
    height: usize,
) {
    // The asm macro receives 2*strength (`shl r2d, 1`); the scalar C
    // reference uses the raw table value and doubles it in the d1 bounds.
    let strength = strength(qscale);
    let s = 2 * strength;
    let base = buf.as_mut_ptr();
    let mut y = 0usize;
    while y + 8 <= height {
        // The asm's r0 = src - 2: the transpose loads columns src-2..src+1.
        let p = base.wrapping_offset(src as isize + y as isize * stride - 2);
        // SAFETY: the caller validated the whole [y, height) range and the
        // row-disjointness contract; the chunk touches exactly rows y..y+7.
        unsafe {
            h_sse2_chunk(p, stride, s);
        }
        y += 8;
    }
    h_scalar_range(buf, src, stride, strength, y, height);
}

// ---------------------------------------------------------------- AVX2

/// Pack 16 unsigned 16-bit lanes (each in `0..=255`) into 16 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn packus16(v: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 is available.  `packus_epi16(v, v)` duplicates the two
    // 128-bit lanes; `permute4x64_epi64(.., 0x08)` compacts them to
    // [lane0 bytes, lane1 bytes].
    let p = _mm256_packus_epi16(v, v);
    let q = _mm256_permute4x64_epi64(p, 0x08);
    _mm256_castsi256_si128(q)
}

/// Pack 16 signed 16-bit lanes into 16 signed bytes (sign masks become
/// `0xFF`, `d2` stays in `-12..=12`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn packss16(v: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 is available.  Same lane compaction as `packus16`, with
    // signed saturation (`packss_epi16`).
    let p = _mm256_packs_epi16(v, v);
    let q = _mm256_permute4x64_epi64(p, 0x08);
    _mm256_castsi256_si128(q)
}

/// The 16-lane AVX2 generalization of the `H263_LOOP_FILTER` macro.
///
/// Inputs are 16 zero-extended byte lanes per row; outputs are the four
/// filtered 16-byte column vectors.  The 16-bit stage computes `n`, `|d1|`
/// and `d2` exactly as the SSE2 macro; the byte stage reproduces the
/// `paddusb`/`psubusb` clamping and the wrapping `paddb`/`psubb` stores.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn h263_lane16_avx2(
    p0w: core::arch::x86_64::__m256i,
    p1w: core::arch::x86_64::__m256i,
    p2w: core::arch::x86_64::__m256i,
    p3w: core::arch::x86_64::__m256i,
    s: i32,
) -> (
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 is available; all lanes are independent and the
    // arithmetic is the same as the scalar C reference.
    unsafe {
        let zero = _mm256_setzero_si256();
        // n = p0 - p3 + 4*(p2 - p1)
        let diff = _mm256_sub_epi16(p0w, p3w);
        let n = _mm256_add_epi16(_mm256_slli_epi16(_mm256_sub_epi16(p2w, p1w), 2), diff);
        // sign mask, |n| and u = |n| >> 3
        let sign = _mm256_cmpgt_epi16(zero, n);
        let absn = _mm256_sub_epi16(_mm256_xor_si256(n, sign), sign);
        let u = _mm256_srli_epi16(absn, 3);
        // |d1| = min(u, max(2s - u, 0))
        let s16 = _mm256_set1_epi16(s as i16);
        let t = _mm256_subs_epu16(s16, u);
        let m7 = _mm256_subs_epu16(t, u);
        let d1mag = _mm256_sub_epi16(t, m7);
        // Byte stage.
        let signb = packss16(sign);
        let d1magb = packus16(d1mag);
        let p0b = packus16(p0w);
        let p1b = packus16(p1w);
        let p2b = packus16(p2w);
        let p3b = packus16(p3w);
        // p1' = ((p1 ^ sign) + |d1|) ^ sign  (saturating)
        let r1 = _mm_xor_si128(
            _mm_adds_epu8(_mm_xor_si128(p1b, signb), d1magb),
            signb,
        );
        // p2' = ((p2 ^ sign) - |d1|) ^ sign  (saturating)
        let r2 = _mm_xor_si128(
            _mm_subs_epu8(_mm_xor_si128(p2b, signb), d1magb),
            signb,
        );
        // d2 = sign(p0 - p3) * min(|p0 - p3|, 2|d1|) & 0xFC >> 2
        let sign_d = _mm256_cmpgt_epi16(zero, diff);
        let abs_d = _mm256_sub_epi16(_mm256_xor_si256(diff, sign_d), sign_d);
        let two_d1 = _mm256_slli_epi16(d1mag, 1);
        let m = _mm256_min_epi16(abs_d, two_d1);
        let d2mag = _mm256_srli_epi16(_mm256_and_si256(m, _mm256_set1_epi16(0xFC)), 2);
        let d2 = _mm256_sub_epi16(_mm256_xor_si256(d2mag, sign_d), sign_d);
        let d2b = packss16(d2);
        // p0' = p0 - d2, p3' = p3 + d2 (wrapping bytes)
        let r0 = _mm_sub_epi8(p0b, d2b);
        let r3 = _mm_add_epi8(p3b, d2b);
        (r0, r1, r2, r3)
    }
}

/// Load 4 bytes at `p` into the low dword (asm `movd`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load4(p: *mut u8) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: the caller guarantees 4 readable bytes at p.
    unsafe { _mm_cvtsi32_si128((p as *const i32).read_unaligned()) }
}

/// Transpose 16 rows x 4 columns into the four column vectors (16 bytes
/// each).  Inverse of the store-side transpose below.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose16x4(
    base: *mut u8,
    stride: isize,
) -> (
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: the caller guarantees 4 readable bytes at base + y*stride for
    // y = 0..15.
    unsafe {
        let r0 = load4(base);
        let r1 = load4(base.wrapping_offset(stride));
        let r2 = load4(base.wrapping_offset(2 * stride));
        let r3 = load4(base.wrapping_offset(3 * stride));
        let r4 = load4(base.wrapping_offset(4 * stride));
        let r5 = load4(base.wrapping_offset(5 * stride));
        let r6 = load4(base.wrapping_offset(6 * stride));
        let r7 = load4(base.wrapping_offset(7 * stride));
        let r8 = load4(base.wrapping_offset(8 * stride));
        let r9 = load4(base.wrapping_offset(9 * stride));
        let r10 = load4(base.wrapping_offset(10 * stride));
        let r11 = load4(base.wrapping_offset(11 * stride));
        let r12 = load4(base.wrapping_offset(12 * stride));
        let r13 = load4(base.wrapping_offset(13 * stride));
        let r14 = load4(base.wrapping_offset(14 * stride));
        let r15 = load4(base.wrapping_offset(15 * stride));
        // Stage 1: byte-pair interleave.
        let t0 = _mm_unpacklo_epi8(r0, r1);
        let t1 = _mm_unpacklo_epi8(r2, r3);
        let t2 = _mm_unpacklo_epi8(r4, r5);
        let t3 = _mm_unpacklo_epi8(r6, r7);
        let t4 = _mm_unpacklo_epi8(r8, r9);
        let t5 = _mm_unpacklo_epi8(r10, r11);
        let t6 = _mm_unpacklo_epi8(r12, r13);
        let t7 = _mm_unpacklo_epi8(r14, r15);
        // Stage 2: word interleave (columns 0..3 of 4-row groups).
        let u0 = _mm_unpacklo_epi16(t0, t1);
        let u1 = _mm_unpacklo_epi16(t2, t3);
        let u2 = _mm_unpacklo_epi16(t4, t5);
        let u3 = _mm_unpacklo_epi16(t6, t7);
        // Stage 3: dword interleave.
        let v0 = _mm_unpacklo_epi32(u0, u1);
        let v1 = _mm_unpacklo_epi32(u2, u3);
        let v2 = _mm_unpackhi_epi32(u0, u1);
        let v3 = _mm_unpackhi_epi32(u2, u3);
        // Stage 4: qword interleave -> one column per register.
        let w0 = _mm_unpacklo_epi64(v0, v1);
        let w1 = _mm_unpackhi_epi64(v0, v1);
        let w2 = _mm_unpacklo_epi64(v2, v3);
        let w3 = _mm_unpackhi_epi64(v2, v3);
        (w0, w1, w2, w3)
    }
}

/// Store four 16-byte column vectors back as 16 rows of 4 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store16x4(
    base: *mut u8,
    stride: isize,
    r0: core::arch::x86_64::__m128i,
    r1: core::arch::x86_64::__m128i,
    r2: core::arch::x86_64::__m128i,
    r3: core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;
    // SAFETY: the caller guarantees 4 writable bytes at base + y*stride for
    // y = 0..15.
    unsafe {
        // Inverse transpose: rows 0..3 / 4..7 / 8..11 / 12..15, 4 bytes each.
        let t0 = _mm_unpacklo_epi8(r0, r1);
        let t1 = _mm_unpacklo_epi8(r2, r3);
        let u0 = _mm_unpacklo_epi16(t0, t1);
        let u1 = _mm_unpackhi_epi16(t0, t1);
        let t2 = _mm_unpackhi_epi8(r0, r1);
        let t3 = _mm_unpackhi_epi8(r2, r3);
        let u2 = _mm_unpacklo_epi16(t2, t3);
        let u3 = _mm_unpackhi_epi16(t2, t3);
        store_row(base, 0, u0);
        store_row(base, stride, _mm_shuffle_epi32(u0, 1));
        store_row(base, 2 * stride, _mm_shuffle_epi32(u0, 2));
        store_row(base, 3 * stride, _mm_shuffle_epi32(u0, 3));
        store_row(base, 4 * stride, u1);
        store_row(base, 5 * stride, _mm_shuffle_epi32(u1, 1));
        store_row(base, 6 * stride, _mm_shuffle_epi32(u1, 2));
        store_row(base, 7 * stride, _mm_shuffle_epi32(u1, 3));
        store_row(base, 8 * stride, u2);
        store_row(base, 9 * stride, _mm_shuffle_epi32(u2, 1));
        store_row(base, 10 * stride, _mm_shuffle_epi32(u2, 2));
        store_row(base, 11 * stride, _mm_shuffle_epi32(u2, 3));
        store_row(base, 12 * stride, u3);
        store_row(base, 13 * stride, _mm_shuffle_epi32(u3, 1));
        store_row(base, 14 * stride, _mm_shuffle_epi32(u3, 2));
        store_row(base, 15 * stride, _mm_shuffle_epi32(u3, 3));
    }
}

/// AVX2 vertical H.263 loop filter, `width` columns.
///
/// # Safety
///
/// The caller must guarantee that every byte accessed by the filter (see the\r\n/// module-level buffer contract) lies inside `buf`, that the four filtered rows are disjoint
/// (`|stride| >= width` or `stride == 0`) and that AVX2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h263_v_loop_filter_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    qscale: i32,
    width: usize,
) {
    use core::arch::x86_64::*;
    // The asm macro receives 2*strength (`shl r2d, 1`); the scalar C
    // reference uses the raw table value and doubles it in the d1 bounds.
    let strength = strength(qscale);
    let s = 2 * strength;
    let base = buf.as_mut_ptr();
    let mut x = 0usize;
    while x + 16 <= width {
        let p = base.wrapping_offset(src as isize + x as isize);
        // SAFETY: the caller validated the whole [x, width) range and the
        // row-disjointness contract; the chunk touches exactly columns
        // x..x+15 of the four rows.
        unsafe {
            let p0 = p.wrapping_offset(-2 * stride);
            let p1 = p.wrapping_offset(-stride);
            let p2 = p;
            let p3 = p.wrapping_offset(stride);
            let p0w = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0 as *const __m128i));
            let p1w = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1 as *const __m128i));
            let p2w = _mm256_cvtepu8_epi16(_mm_loadu_si128(p2 as *const __m128i));
            let p3w = _mm256_cvtepu8_epi16(_mm_loadu_si128(p3 as *const __m128i));
            let (r0, r1, r2, r3) = h263_lane16_avx2(p0w, p1w, p2w, p3w, s);
            _mm_storeu_si128(p0 as *mut __m128i, r0);
            _mm_storeu_si128(p1 as *mut __m128i, r1);
            _mm_storeu_si128(p2 as *mut __m128i, r2);
            _mm_storeu_si128(p3 as *mut __m128i, r3);
        }
        x += 16;
    }
    while x + 8 <= width {
        let p = base.wrapping_offset(src as isize + x as isize);
        // SAFETY: same contract as above; the SSE2 chunk handles the
        // remaining 8-column block.
        unsafe {
            v_sse2_chunk(
                p.wrapping_offset(-2 * stride),
                p.wrapping_offset(-stride),
                p,
                p.wrapping_offset(stride),
                s,
            );
        }
        x += 8;
    }
    v_scalar_range(buf, src, stride, strength, x, width);
}

/// AVX2 horizontal H.263 loop filter, `height` rows.
///
/// # Safety
///
/// The caller must guarantee that every byte accessed by the filter (see the\r\n/// module-level buffer contract) lies inside `buf`, that the 4-byte row ranges are disjoint
/// (`|stride| >= 4`) and that AVX2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn h263_h_loop_filter_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    qscale: i32,
    height: usize,
) {
    use core::arch::x86_64::*;
    // The asm macro receives 2*strength (`shl r2d, 1`); the scalar C
    // reference uses the raw table value and doubles it in the d1 bounds.
    let strength = strength(qscale);
    let s = 2 * strength;
    let base = buf.as_mut_ptr();
    let mut y = 0usize;
    while y + 16 <= height {
        // The asm's r0 = src - 2: the transpose loads columns src-2..src+1.
        let p = base.wrapping_offset(src as isize + y as isize * stride - 2);
        // SAFETY: the caller validated the whole [y, height) range and the
        // row-disjointness contract; the chunk touches exactly rows y..y+15.
        unsafe {
            let (w0, w1, w2, w3) = transpose16x4(p, stride);
            let p0w = _mm256_cvtepu8_epi16(w0);
            let p1w = _mm256_cvtepu8_epi16(w1);
            let p2w = _mm256_cvtepu8_epi16(w2);
            let p3w = _mm256_cvtepu8_epi16(w3);
            let (r0, r1, r2, r3) = h263_lane16_avx2(p0w, p1w, p2w, p3w, s);
            store16x4(p, stride, r0, r1, r2, r3);
        }
        y += 16;
    }
    while y + 8 <= height {
        let p = base.wrapping_offset(src as isize + y as isize * stride - 2);
        // SAFETY: same contract as above; the SSE2 chunk handles the
        // remaining 8-row block.
        unsafe {
            h_sse2_chunk(p, stride, s);
        }
        y += 8;
    }
    h_scalar_range(buf, src, stride, strength, y, height);
}



