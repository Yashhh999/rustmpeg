//! VC-1 in-loop deblocking filter — port of `libavcodec/vc1dsp.c` (C
//! reference) and `libavcodec/x86/vc1dsp_loopfilter.asm` (SSE2 / SSSE3 /
//! SSE4.1), FFmpeg release/9.1.
//!
//! ## Kernels
//!
//! | C reference (`vc1dsp.c`) | x86 asm (`vc1dsp_loopfilter.asm`) | SIMD port |
//! | --- | --- | --- |
//! | `vc1_v_loop_filter8_c` | `ff_vc1_v_loop_filter8_sse2`, `ff_vc1_v_loop_filter8_ssse3` | `vc1_v_loop_filter8_{sse2,ssse3}_inner` |
//! | `vc1_h_loop_filter8_c` | `ff_vc1_h_loop_filter8_sse2`, `ff_vc1_h_loop_filter8_ssse3`, `ff_vc1_h_loop_filter8_sse4` | `vc1_h_loop_filter8_{sse2,ssse3,sse4}_inner` |
//! | `vc1_v_loop_filter4_c` | `ff_vc1_v_loop_filter4_ssse3` | `vc1_v_loop_filter4_ssse3_inner` |
//! | `vc1_h_loop_filter4_c` | `ff_vc1_h_loop_filter4_ssse3` | `vc1_h_loop_filter4_ssse3_inner` |
//! | `vc1_v_loop_filter16_c` | `vc1_v_loop_filter16_{sse2,ssse3}` (two 8-wide calls) | two `vc1_v_loop_filter8_*_inner` calls |
//! | `vc1_h_loop_filter16_c` | `vc1_h_loop_filter16_{sse2,ssse3,sse4}` (two 8-wide calls) | two `vc1_h_loop_filter8_*_inner` calls |
//!
//! There is no AVX2 (or MMX) kernel in this asm file, so dispatch tops out
//! at SSE4.1.  `ff_vc1dsp_init_x86` assigns SSE2 -> SSSE3 -> SSE4.1 in that
//! order (later levels overwrite earlier ones); the dispatch below mirrors
//! that precedence.
//!
//! ## API contract
//!
//! Every function takes the plane slice plus `origin`, the byte index of the
//! C function's `src[0]` — the first pixel of the bottom block (vertical
//! filters) or of the right block (horizontal filters).  The plane must
//! cover the whole 8-tap neighbourhood:
//!
//! * `vc1_v_*`: bytes `[origin - 4*stride, origin + 3*stride + width)`,
//!   `width` = 4 / 8 / 16.
//! * `vc1_h_*`: bytes `[origin - 4, origin + (height-1)*stride + 4)`,
//!   `height` = 4 / 8 / 16.
//!
//! ## Bit-exactness notes / traps
//!
//! * The scalar port of `vc1_filter_line` is the differential oracle.  The
//!   SIMD paths reproduce the asm arithmetic exactly: wrapping 16-bit
//!   `pmullw`/`paddw`/`psubw`, arithmetic `psraw`, saturating `packuswb`.
//! * `pq` is splatted with `movd`+`pshuflw` in the asm, i.e. truncated to
//!   its low 16 bits (`pq as i16`); the C reference compares in `int`.
//!   Valid VC-1 quantizers (0..=127) are unaffected — this documents the
//!   same i16 limitation the asm has.
//! * SSSE3 sign path: the asm's `psubb`/`psraw 8`/`psignw` trick relies on
//!   `a0` and `clip` fitting in [-255, 255] (|a0| <= 223, |clip| <= 255).
//!   The SSE2 path uses the equivalent `psraw 15`/`pxor`/`psubw` mask
//!   sequence.  Both are bit-identical to the C reference.
//! * "Each set of 4 pixels is not filtered if the 3rd is not": the group
//!   gate is `pshuflw`/`pshufhw` with imm 0xAA, broadcasting lane 2 (lane 6
//!   for the upper half of the 8-wide kernels).
//! * All loads/stores are unaligned (`movq`/`movd` in the asm are unaligned
//!   too); no alignment assumptions are made.
//! * The 16-wide C functions are one `vc1_loop_filter(..., len=16)` pass;
//!   the asm wrappers call the 8-wide kernel twice (`src` and `src+8` /
//!   `src+8*stride`).  The group-of-4 gating makes both decompositions
//!   equivalent; the differential tests verify it.
//! * The C reference walks columns/rows *sequentially* (`vc1_loop_filter`),
//!   so the scalar oracle and the parallel SIMD agree only when no row
//!   overlaps another: `stride >= width` for `vc1_v_loop_filter4`,
//!   `stride >= 8` for the 8/16-wide vertical kernels (the two *sequential*
//!   8-wide calls of the 16-wide wrapper capture the cross-half
//!   dependencies, so v16 also only needs `stride >= 8`) and `stride >= 8`
//!   for the horizontal kernels.  FFmpeg's decoder always satisfies this
//!   (frame linesize >= 16); the differential tests stay inside this domain.

use crate::dispatch::{has_sse2, has_sse41, has_ssse3};

// ---------------------------------------------------------------- scalar

/// C `av_clip_uint8`.
#[inline]
fn clip_uint8(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// C `vc1_filter_line`: one line of the VC-1 deblocking decision.
///
/// `line_stride` is the distance between consecutive pixels along the line
/// (the row stride for vertical filters, 1 for horizontal ones); `p` is the
/// byte index of C's `src[0]`.  Returns C's `filt3` (1 = the other three
/// pixels of the group should be filtered).
fn filter_line(plane: &mut [u8], line_stride: usize, p: usize, pq: i32) -> i32 {
    let s = line_stride as isize;
    let pi = p as isize;
    let idx = |k: isize| (pi + k * s) as usize;
    let m4 = plane[idx(-4)] as i32;
    let m3 = plane[idx(-3)] as i32;
    let m2 = plane[idx(-2)] as i32;
    let m1 = plane[idx(-1)] as i32;
    let q0 = plane[idx(0)] as i32;
    let q1 = plane[idx(1)] as i32;
    let q2 = plane[idx(2)] as i32;
    let q3 = plane[idx(3)] as i32;

    let a0 = (2 * (m2 - q1) - 5 * (m1 - q0) + 4) >> 3;
    let a0_sign = a0 >> 31; /* store sign */
    let a0 = (a0 ^ a0_sign) - a0_sign; /* a0 = FFABS(a0) */
    if a0 < pq {
        let a1 = ((2 * (m4 - m1) - 5 * (m3 - m2) + 4) >> 3).abs();
        let a2 = ((2 * (q0 - q3) - 5 * (q1 - q2) + 4) >> 3).abs();
        if a1 < a0 || a2 < a0 {
            let clip = m1 - q0;
            let clip_sign = clip >> 31;
            let clip = ((clip ^ clip_sign) - clip_sign) >> 1;
            if clip != 0 {
                let a3 = a1.min(a2);
                let mut d = (5 * (a0 - a3)) >> 3;
                if a0_sign ^ clip_sign != 0 {
                    d = d.min(clip);
                    d = (d ^ clip_sign) - clip_sign; /* restore sign */
                    plane[idx(-1)] = clip_uint8(m1 - d);
                    plane[pi as usize] = clip_uint8(q0 + d);
                }
                return 1;
            }
        }
    }
    0
}

/// C `vc1_loop_filter`: `step` is the pixel step along the edge,
/// `line_stride` the distance between pixels of one filtered line.
fn vc1_loop_filter_scalar(
    plane: &mut [u8],
    step: usize,
    line_stride: usize,
    len: usize,
    origin: usize,
    pq: i32,
) {
    let mut i = 0;
    while i < len {
        let filt3 = filter_line(plane, line_stride, origin + (i + 2) * step, pq);
        if filt3 != 0 {
            filter_line(plane, line_stride, origin + (i + 0) * step, pq);
            filter_line(plane, line_stride, origin + (i + 1) * step, pq);
            filter_line(plane, line_stride, origin + (i + 3) * step, pq);
        }
        i += 4;
    }
}

/// True when `plane` covers the vertical filter's 8-tap region
/// `[origin - 4*stride, origin + 3*stride + width)`.
#[inline]
fn v_region_ok(len: usize, stride: usize, origin: usize, width: usize) -> bool {
    let Some(head) = 4usize.checked_mul(stride) else {
        return false;
    };
    let Some(tail) = 3usize
        .checked_mul(stride)
        .and_then(|t| origin.checked_add(t))
        .and_then(|t| t.checked_add(width))
    else {
        return false;
    };
    origin >= head && len >= tail
}

/// True when `plane` covers the horizontal filter's 8-tap region
/// `[origin - 4, origin + (height-1)*stride + 4)`.
#[inline]
fn h_region_ok(len: usize, stride: usize, origin: usize, height: usize) -> bool {
    let Some(tail) = (height - 1)
        .checked_mul(stride)
        .and_then(|t| origin.checked_add(t))
        .and_then(|t| t.checked_add(4))
    else {
        return false;
    };
    origin >= 4 && len >= tail
}

/// `vc1_v_loop_filter4_c`: 4-column vertical edge.
pub fn vc1_v_loop_filter4_scalar(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(v_region_ok(plane.len(), stride, origin, 4));
    vc1_loop_filter_scalar(plane, 1, stride, 4, origin, pq);
}

/// `vc1_h_loop_filter4_c`: 4-row horizontal edge.
pub fn vc1_h_loop_filter4_scalar(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(h_region_ok(plane.len(), stride, origin, 4));
    vc1_loop_filter_scalar(plane, stride, 1, 4, origin, pq);
}

/// `vc1_v_loop_filter8_c`: 8-column vertical edge.
pub fn vc1_v_loop_filter8_scalar(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(v_region_ok(plane.len(), stride, origin, 8));
    vc1_loop_filter_scalar(plane, 1, stride, 8, origin, pq);
}

/// `vc1_h_loop_filter8_c`: 8-row horizontal edge.
pub fn vc1_h_loop_filter8_scalar(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(h_region_ok(plane.len(), stride, origin, 8));
    vc1_loop_filter_scalar(plane, stride, 1, 8, origin, pq);
}

/// `vc1_v_loop_filter16_c`: 16-column vertical edge.
pub fn vc1_v_loop_filter16_scalar(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(v_region_ok(plane.len(), stride, origin, 16));
    vc1_loop_filter_scalar(plane, 1, stride, 16, origin, pq);
}

/// `vc1_h_loop_filter16_c`: 16-row horizontal edge.
pub fn vc1_h_loop_filter16_scalar(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(h_region_ok(plane.len(), stride, origin, 16));
    vc1_loop_filter_scalar(plane, stride, 1, 16, origin, pq);
}

// ---------------------------------------------------------------- x86 SIMD

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;

    /// `VC1_LOOP_FILTER_A0`: `(2*(x1 - x4) - 5*(x2 - x3) + 4) >> 3`.
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vc1_a0(x1: __m128i, x2: __m128i, x3: __m128i, x4: __m128i) -> __m128i {
        // SAFETY: SSE2-only register arithmetic, no memory access; the
        // caller must guarantee SSE2 (the `target_feature` contract).
        let t1 = _mm_sub_epi16(x1, x4);
        let t2 = _mm_sub_epi16(x2, x3);
        let sum = _mm_sub_epi16(
            _mm_add_epi16(_mm_slli_epi16(t1, 1), _mm_set1_epi16(4)),
            _mm_mullo_epi16(t2, _mm_set1_epi16(5)),
        );
        _mm_srai_epi16(sum, 3)
    }

    /// SSE2 `PABSW` emulation: per-i16-lane absolute value.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn vc1_abs16_sse2(v: __m128i) -> __m128i {
        // SAFETY: SSE2-only register arithmetic, no memory access; the
        // caller must guarantee SSE2 (the `target_feature` contract).
        let sign = _mm_srai_epi16(v, 15);
        _mm_sub_epi16(_mm_xor_si128(v, sign), sign)
    }

    /// Broadcast lane 2 of `filt3` over lanes 0..3 and lane 6 over lanes
    /// 4..7 (`pshuflw`/`pshufhw` imm 0xAA): "each set of 4 pixels is not
    /// filtered if the 3rd is not".
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn vc1_group_mask(filt3: __m128i) -> __m128i {
        // SAFETY: SSE2-only register arithmetic, no memory access; the
        // caller must guarantee SSE2 (the `target_feature` contract).
        let g = _mm_shufflelo_epi16(filt3, 0xAA);
        _mm_shufflehi_epi16(g, 0xAA)
    }

    /// `VC1_FILTER` with the SSE2 sign path (`psraw 15` / `pxor` /
    /// `psubw`).  Returns the filtered p0'/q0' as packed bytes (low half).
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vc1_filter_core_sse2(
        a1: __m128i,
        a0: __m128i,
        a2: __m128i,
        p0: __m128i,
        q0: __m128i,
        pq: i32,
    ) -> (__m128i, __m128i) {
        // SAFETY: SSE2-only register arithmetic, no memory access.
        unsafe {
            let zero = _mm_setzero_si128();
            let abs_a1 = vc1_abs16_sse2(a1);
            let abs_a2 = vc1_abs16_sse2(a2);
            let abs_a0 = vc1_abs16_sse2(a0);
            let a3 = _mm_min_epi16(abs_a1, abs_a2);
            let cond_a = _mm_cmpgt_epi16(abs_a0, a3); /* |a0| > min(|a1|,|a2|) */
            let cond_b = _mm_cmpgt_epi16(_mm_set1_epi16(pq as i16), abs_a0); /* pq > |a0| */
            let clip_raw = _mm_sub_epi16(p0, q0);
            let clip = _mm_srai_epi16(vc1_abs16_sse2(clip_raw), 1);
            let clip_pos = _mm_cmpgt_epi16(clip, zero);
            let filt3 = _mm_and_si128(_mm_and_si128(cond_a, cond_b), clip_pos);
            let group = vc1_group_mask(filt3);
            let d = _mm_srai_epi16(
                _mm_mullo_epi16(_mm_sub_epi16(abs_a0, a3), _mm_set1_epi16(5)),
                3,
            );
            let d = _mm_min_epi16(d, clip);
            let d = _mm_and_si128(d, filt3);
            // a0_sign ^ clip_sign as a 0 / -1 mask
            let clip_sign = _mm_srai_epi16(clip_raw, 15);
            let apply = _mm_srai_epi16(_mm_xor_si128(a0, clip_sign), 15);
            let d_signed = _mm_sub_epi16(_mm_xor_si128(d, clip_sign), clip_sign);
            let d_final = _mm_and_si128(_mm_and_si128(d_signed, group), apply);
            let p0 = _mm_sub_epi16(p0, d_final);
            let q0 = _mm_add_epi16(q0, d_final);
            (_mm_packus_epi16(p0, p0), _mm_packus_epi16(q0, q0))
        }
    }

    /// `VC1_FILTER` with the SSSE3 sign path (`psubb` / `psraw 8` /
    /// `psignw`).  Returns the filtered p0'/q0' as packed bytes (low half).
    #[inline]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn vc1_filter_core_ssse3(
        a1: __m128i,
        a0: __m128i,
        a2: __m128i,
        p0: __m128i,
        q0: __m128i,
        pq: i32,
    ) -> (__m128i, __m128i) {
        // SAFETY: SSSE3-only register arithmetic, no memory access.
        unsafe {
            let zero = _mm_setzero_si128();
            let abs_a1 = _mm_abs_epi16(a1);
            let abs_a2 = _mm_abs_epi16(a2);
            let abs_a0 = _mm_abs_epi16(a0);
            let a3 = _mm_min_epi16(abs_a1, abs_a2);
            let cond_a = _mm_cmpgt_epi16(abs_a0, a3);
            let cond_b = _mm_cmpgt_epi16(_mm_set1_epi16(pq as i16), abs_a0);
            let clip_raw = _mm_sub_epi16(p0, q0);
            let clip = _mm_srai_epi16(_mm_abs_epi16(clip_raw), 1);
            let clip_pos = _mm_cmpgt_epi16(clip, zero);
            let filt3 = _mm_and_si128(_mm_and_si128(cond_a, cond_b), clip_pos);
            let group = vc1_group_mask(filt3);
            let d = _mm_srai_epi16(
                _mm_mullo_epi16(_mm_sub_epi16(abs_a0, a3), _mm_set1_epi16(5)),
                3,
            );
            let d = _mm_min_epi16(d, clip);
            let d = _mm_and_si128(d, filt3);
            // SSSE3 sign trick: psubb of two [-255,255] values leaves
            // 0 / 1 / -1 in the high byte; psraw 8 broadcasts it and
            // psignw applies it (0 = same sign = no update).
            let sign_info = _mm_srai_epi16(_mm_sub_epi8(clip_raw, a0), 8);
            let d_signed = _mm_sign_epi16(d, sign_info);
            let d_final = _mm_and_si128(d_signed, group);
            let p0 = _mm_sub_epi16(p0, d_final);
            let q0 = _mm_add_epi16(q0, d_final);
            (_mm_packus_epi16(p0, p0), _mm_packus_epi16(q0, q0))
        }
    }

    /// Zero-extended 8-byte load (`movq` + `punpcklbw` with zero).
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn vc1_load8_zero(src: *const u8, off: isize) -> __m128i {
        // SAFETY: caller guarantees [src+off, src+off+8) is readable.
        unsafe {
            let zero = _mm_setzero_si128();
            _mm_unpacklo_epi8(_mm_loadl_epi64(src.offset(off) as *const __m128i), zero)
        }
    }

    /// Zero-extended 4-byte load (`movd` + `punpcklbw` with zero).
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn vc1_load4_zero(src: *const u8, off: isize) -> __m128i {
        // SAFETY: caller guarantees [src+off, src+off+4) is readable.
        unsafe {
            let zero = _mm_setzero_si128();
            let v = _mm_cvtsi32_si128((src.offset(off) as *const i32).read_unaligned());
            _mm_unpacklo_epi8(v, zero)
        }
    }

    /// Store the 16-byte `[p0'r0,q0'r0, p0'r1,q0'r1, ...]` vector as one
    /// 16-bit word (two bytes) per row at `src + r*stride - 1` (rows 0..8).
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn vc1_store_h8(src: *mut u8, s: isize, v: __m128i) {
        // SAFETY: caller guarantees [src-1, src+7*stride+1) is writable.
        unsafe {
            let w0 = _mm_extract_epi16(v, 0) as u16;
            let w1 = _mm_extract_epi16(v, 1) as u16;
            let w2 = _mm_extract_epi16(v, 2) as u16;
            let w3 = _mm_extract_epi16(v, 3) as u16;
            let w4 = _mm_extract_epi16(v, 4) as u16;
            let w5 = _mm_extract_epi16(v, 5) as u16;
            let w6 = _mm_extract_epi16(v, 6) as u16;
            let w7 = _mm_extract_epi16(v, 7) as u16;
            (src.offset(-1) as *mut u16).write_unaligned(w0);
            (src.offset(s - 1) as *mut u16).write_unaligned(w1);
            (src.offset(2 * s - 1) as *mut u16).write_unaligned(w2);
            (src.offset(3 * s - 1) as *mut u16).write_unaligned(w3);
            (src.offset(4 * s - 1) as *mut u16).write_unaligned(w4);
            (src.offset(5 * s - 1) as *mut u16).write_unaligned(w5);
            (src.offset(6 * s - 1) as *mut u16).write_unaligned(w6);
            (src.offset(7 * s - 1) as *mut u16).write_unaligned(w7);
        }
    }

    /// `ff_vc1_v_loop_filter8_sse2`: 8 columns x 8 rows.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vc1_v_loop_filter8_sse2_inner(src: *mut u8, stride: usize, pq: i32) {
        // SAFETY: caller guarantees SSE2 and that
        // [src - 4*stride, src + 3*stride + 8) is readable/writable.
        unsafe {
            let s = stride as isize;
            let r_m4 = vc1_load8_zero(src, -4 * s);
            let r_m3 = vc1_load8_zero(src, -3 * s);
            let r_m2 = vc1_load8_zero(src, -2 * s);
            let r_m1 = vc1_load8_zero(src, -1 * s);
            let r_0 = vc1_load8_zero(src, 0);
            let r_1 = vc1_load8_zero(src, s);
            let r_2 = vc1_load8_zero(src, 2 * s);
            let r_3 = vc1_load8_zero(src, 3 * s);
            let a1 = vc1_a0(r_m4, r_m3, r_m2, r_m1);
            let a0 = vc1_a0(r_m2, r_m1, r_0, r_1);
            let a2 = vc1_a0(r_0, r_1, r_2, r_3);
            let (p0, q0) = vc1_filter_core_sse2(a1, a0, a2, r_m1, r_0, pq);
            _mm_storel_epi64(src.offset(-s) as *mut __m128i, p0);
            _mm_storel_epi64(src.offset(0) as *mut __m128i, q0);
        }
    }

    /// `ff_vc1_v_loop_filter8_ssse3`: 8 columns x 8 rows.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn vc1_v_loop_filter8_ssse3_inner(src: *mut u8, stride: usize, pq: i32) {
        // SAFETY: caller guarantees SSSE3 and that
        // [src - 4*stride, src + 3*stride + 8) is readable/writable.
        unsafe {
            let s = stride as isize;
            let r_m4 = vc1_load8_zero(src, -4 * s);
            let r_m3 = vc1_load8_zero(src, -3 * s);
            let r_m2 = vc1_load8_zero(src, -2 * s);
            let r_m1 = vc1_load8_zero(src, -1 * s);
            let r_0 = vc1_load8_zero(src, 0);
            let r_1 = vc1_load8_zero(src, s);
            let r_2 = vc1_load8_zero(src, 2 * s);
            let r_3 = vc1_load8_zero(src, 3 * s);
            let a1 = vc1_a0(r_m4, r_m3, r_m2, r_m1);
            let a0 = vc1_a0(r_m2, r_m1, r_0, r_1);
            let a2 = vc1_a0(r_0, r_1, r_2, r_3);
            let (p0, q0) = vc1_filter_core_ssse3(a1, a0, a2, r_m1, r_0, pq);
            _mm_storel_epi64(src.offset(-s) as *mut __m128i, p0);
            _mm_storel_epi64(src.offset(0) as *mut __m128i, q0);
        }
    }

    /// `ff_vc1_v_loop_filter4_ssse3`: 4 columns x 8 rows.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn vc1_v_loop_filter4_ssse3_inner(src: *mut u8, stride: usize, pq: i32) {
        // SAFETY: caller guarantees SSSE3 and that
        // [src - 4*stride, src + 3*stride + 4) is readable/writable.
        unsafe {
            let s = stride as isize;
            let r_m4 = vc1_load4_zero(src, -4 * s);
            let r_m3 = vc1_load4_zero(src, -3 * s);
            let r_m2 = vc1_load4_zero(src, -2 * s);
            let r_m1 = vc1_load4_zero(src, -1 * s);
            let r_0 = vc1_load4_zero(src, 0);
            let r_1 = vc1_load4_zero(src, s);
            let r_2 = vc1_load4_zero(src, 2 * s);
            let r_3 = vc1_load4_zero(src, 3 * s);
            let a1 = vc1_a0(r_m4, r_m3, r_m2, r_m1);
            let a0 = vc1_a0(r_m2, r_m1, r_0, r_1);
            let a2 = vc1_a0(r_0, r_1, r_2, r_3);
            let (p0, q0) = vc1_filter_core_ssse3(a1, a0, a2, r_m1, r_0, pq);
            // movd store of the low 4 bytes (rows -1 and 0, 4 columns).
            (src.offset(-s) as *mut u32).write_unaligned(_mm_cvtsi128_si32(p0) as u32);
            (src.offset(0) as *mut u32).write_unaligned(_mm_cvtsi128_si32(q0) as u32);
        }
    }

    /// `ff_vc1_h_loop_filter8_sse2`: 8 rows x 8 bytes.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vc1_h_loop_filter8_sse2_inner(src: *mut u8, stride: usize, pq: i32) {
        // SAFETY: caller guarantees SSE2 and that
        // [src - 4, src + 7*stride + 4) is readable/writable.
        unsafe {
            let s = stride as isize;
            let r0 = _mm_loadl_epi64(src.offset(-4) as *const __m128i);
            let r1 = _mm_loadl_epi64(src.offset(s - 4) as *const __m128i);
            let r2 = _mm_loadl_epi64(src.offset(2 * s - 4) as *const __m128i);
            let r3 = _mm_loadl_epi64(src.offset(3 * s - 4) as *const __m128i);
            let r4 = _mm_loadl_epi64(src.offset(4 * s - 4) as *const __m128i);
            let r5 = _mm_loadl_epi64(src.offset(5 * s - 4) as *const __m128i);
            let r6 = _mm_loadl_epi64(src.offset(6 * s - 4) as *const __m128i);
            let r7 = _mm_loadl_epi64(src.offset(7 * s - 4) as *const __m128i);
            // punpcklbw row pairs, then TRANSPOSE4x4W 0, 1, 2, 3, 4
            let m0 = _mm_unpacklo_epi8(r0, r1);
            let m1 = _mm_unpacklo_epi8(r2, r3);
            let m2 = _mm_unpacklo_epi8(r4, r5);
            let m3 = _mm_unpacklo_epi8(r6, r7);
            // SBUTTERFLY wd, 0, 1, 4
            let t = m0;
            let m0 = _mm_unpacklo_epi16(m0, m1);
            let m1 = _mm_unpackhi_epi16(t, m1);
            // SBUTTERFLY wd, 2, 3, 4
            let t = m2;
            let m2 = _mm_unpacklo_epi16(m2, m3);
            let m3 = _mm_unpackhi_epi16(t, m3);
            // SBUTTERFLY dq, 0, 2, 4
            let t = m0;
            let m0 = _mm_unpacklo_epi32(m0, m2);
            let m2 = _mm_unpackhi_epi32(t, m2);
            // SBUTTERFLY dq, 1, 3, 4
            let t = m1;
            let m1 = _mm_unpacklo_epi32(m1, m3);
            let m3 = _mm_unpackhi_epi32(t, m3);
            // SWAP 1, 2
            let t = m1;
            let m1 = m2;
            let m2 = t;
            // m0=[c-4,c-3] m1=[c-2,c-1] m2=[c0,c1] m3=[c2,c3]
            let zero = _mm_setzero_si128();
            let c_m4 = _mm_unpacklo_epi8(m0, zero);
            let c_m3 = _mm_unpackhi_epi8(m0, zero);
            let c_m2 = _mm_unpacklo_epi8(m1, zero);
            let c_m1 = _mm_unpackhi_epi8(m1, zero);
            let c_0 = _mm_unpacklo_epi8(m2, zero);
            let c_1 = _mm_unpackhi_epi8(m2, zero);
            let c_2 = _mm_unpacklo_epi8(m3, zero);
            let c_3 = _mm_unpackhi_epi8(m3, zero);
            let a1 = vc1_a0(c_m4, c_m3, c_m2, c_m1);
            let a0 = vc1_a0(c_m2, c_m1, c_0, c_1);
            let a2 = vc1_a0(c_0, c_1, c_2, c_3);
            let (p0, q0) = vc1_filter_core_sse2(a1, a0, a2, c_m1, c_0, pq);
            let pqv = _mm_unpacklo_epi8(p0, q0);
            vc1_store_h8(src, s, pqv);
        }
    }

    /// `ff_vc1_h_loop_filter8_ssse3`: 8 rows x 8 bytes.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn vc1_h_loop_filter8_ssse3_inner(src: *mut u8, stride: usize, pq: i32) {
        // SAFETY: caller guarantees SSSE3 and that
        // [src - 4, src + 7*stride + 4) is readable/writable.
        unsafe {
            let s = stride as isize;
            let r0 = _mm_loadl_epi64(src.offset(-4) as *const __m128i);
            let r1 = _mm_loadl_epi64(src.offset(s - 4) as *const __m128i);
            let r2 = _mm_loadl_epi64(src.offset(2 * s - 4) as *const __m128i);
            let r3 = _mm_loadl_epi64(src.offset(3 * s - 4) as *const __m128i);
            let r4 = _mm_loadl_epi64(src.offset(4 * s - 4) as *const __m128i);
            let r5 = _mm_loadl_epi64(src.offset(5 * s - 4) as *const __m128i);
            let r6 = _mm_loadl_epi64(src.offset(6 * s - 4) as *const __m128i);
            let r7 = _mm_loadl_epi64(src.offset(7 * s - 4) as *const __m128i);
            let m0 = _mm_unpacklo_epi8(r0, r1);
            let m1 = _mm_unpacklo_epi8(r2, r3);
            let m2 = _mm_unpacklo_epi8(r4, r5);
            let m3 = _mm_unpacklo_epi8(r6, r7);
            let t = m0;
            let m0 = _mm_unpacklo_epi16(m0, m1);
            let m1 = _mm_unpackhi_epi16(t, m1);
            let t = m2;
            let m2 = _mm_unpacklo_epi16(m2, m3);
            let m3 = _mm_unpackhi_epi16(t, m3);
            let t = m0;
            let m0 = _mm_unpacklo_epi32(m0, m2);
            let m2 = _mm_unpackhi_epi32(t, m2);
            let t = m1;
            let m1 = _mm_unpacklo_epi32(m1, m3);
            let m3 = _mm_unpackhi_epi32(t, m3);
            let t = m1;
            let m1 = m2;
            let m2 = t;
            let zero = _mm_setzero_si128();
            let c_m4 = _mm_unpacklo_epi8(m0, zero);
            let c_m3 = _mm_unpackhi_epi8(m0, zero);
            let c_m2 = _mm_unpacklo_epi8(m1, zero);
            let c_m1 = _mm_unpackhi_epi8(m1, zero);
            let c_0 = _mm_unpacklo_epi8(m2, zero);
            let c_1 = _mm_unpackhi_epi8(m2, zero);
            let c_2 = _mm_unpacklo_epi8(m3, zero);
            let c_3 = _mm_unpackhi_epi8(m3, zero);
            let a1 = vc1_a0(c_m4, c_m3, c_m2, c_m1);
            let a0 = vc1_a0(c_m2, c_m1, c_0, c_1);
            let a2 = vc1_a0(c_0, c_1, c_2, c_3);
            let (p0, q0) = vc1_filter_core_ssse3(a1, a0, a2, c_m1, c_0, pq);
            let pqv = _mm_unpacklo_epi8(p0, q0);
            vc1_store_h8(src, s, pqv);
        }
    }

    /// `ff_vc1_h_loop_filter8_sse4`: the SSE4.1 asm differs from the SSSE3
    /// one only in `STORE_4_WORDS` (`pextrw` vs `movd`/`psrldq`); this port
    /// uses `_mm_extract_epi16` (pextrw) on every path, so the kernel is the
    /// SSSE3 one.  Kept as a separate entry point to mirror
    /// `ff_vc1dsp_init_x86`.
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn vc1_h_loop_filter8_sse4_inner(src: *mut u8, stride: usize, pq: i32) {
        // SAFETY: caller guarantees SSE4.1 (hence SSSE3) and the h8 region.
        unsafe {
            vc1_h_loop_filter8_ssse3_inner(src, stride, pq)
        }
    }

    /// `ff_vc1_h_loop_filter4_ssse3`: 4 rows x 8 bytes.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn vc1_h_loop_filter4_ssse3_inner(src: *mut u8, stride: usize, pq: i32) {
        // SAFETY: caller guarantees SSSE3 and that
        // [src - 4, src + 3*stride + 4) is readable/writable.
        unsafe {
            let s = stride as isize;
            let r0 = _mm_loadl_epi64(src.offset(-4) as *const __m128i);
            let r1 = _mm_loadl_epi64(src.offset(s - 4) as *const __m128i);
            let r2 = _mm_loadl_epi64(src.offset(2 * s - 4) as *const __m128i);
            let r3 = _mm_loadl_epi64(src.offset(3 * s - 4) as *const __m128i);
            let m0 = _mm_unpacklo_epi8(r0, r1);
            let m2 = _mm_unpacklo_epi8(r2, r3);
            // SBUTTERFLY wd, 0, 2, 1
            let t = m0;
            let m0 = _mm_unpacklo_epi16(m0, m2);
            let m2 = _mm_unpackhi_epi16(t, m2);
            // SBUTTERFLY dq, 0, 2, 1
            let t = m0;
            let m0 = _mm_unpacklo_epi32(m0, m2);
            let m2 = _mm_unpackhi_epi32(t, m2);
            // m0=[c-4,c0,c-3,c1] m2=[c-2,c2,c-1,c3]
            let zero = _mm_setzero_si128();
            let c_m4 = _mm_unpacklo_epi8(m0, zero); /* [c-4, c0] */
            let m0 = _mm_unpackhi_epi8(m0, zero); /* [c-3, c1] */
            let c_m2 = _mm_unpacklo_epi8(m2, zero); /* [c-2, c2] */
            let m2 = _mm_unpackhi_epi8(m2, zero); /* [c-1, c3] */
            let c_1 = _mm_unpackhi_epi64(m0, zero); /* [c1, 0] */
            let c_0 = _mm_unpackhi_epi64(c_m4, zero); /* [c0, 0] */
            let a1a2 = vc1_a0(c_m4, m0, c_m2, m2); /* [a1, a2] */
            let a0_junk = vc1_a0(c_m2, m2, c_0, c_1); /* [a0, junk] */
            let a2_vec = _mm_unpackhi_epi64(a1a2, zero); /* [a2, 0] */
            let (p0, q0) = vc1_filter_core_ssse3(a1a2, a0_junk, a2_vec, m2, c_0, pq);
            let pqv = _mm_unpacklo_epi8(p0, q0);
            // store 4 rows (words 0..4 of pqv)
            let w0 = _mm_extract_epi16(pqv, 0) as u16;
            let w1 = _mm_extract_epi16(pqv, 1) as u16;
            let w2 = _mm_extract_epi16(pqv, 2) as u16;
            let w3 = _mm_extract_epi16(pqv, 3) as u16;
            (src.offset(-1) as *mut u16).write_unaligned(w0);
            (src.offset(s - 1) as *mut u16).write_unaligned(w1);
            (src.offset(2 * s - 1) as *mut u16).write_unaligned(w2);
            (src.offset(3 * s - 1) as *mut u16).write_unaligned(w3);
        }
    }
}

// ---------------------------------------------------------------- dispatch

/// `vc1_v_loop_filter4_c`: SSSE3 when available, else scalar.
pub fn vc1_v_loop_filter4(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(v_region_ok(plane.len(), stride, origin, 4));
    #[cfg(target_arch = "x86_64")]
    {
        if has_ssse3()
            && std::is_x86_feature_detected!("ssse3")
            && v_region_ok(plane.len(), stride, origin, 4)
        {
            // SAFETY: SSSE3 is present (CPUID + util flags) and the plane
            // covers the full 8-tap region, so every load/store of the
            // kernel stays in bounds.
            unsafe {
                x86::vc1_v_loop_filter4_ssse3_inner(plane.as_mut_ptr().add(origin), stride, pq);
            }
            return;
        }
    }
    vc1_v_loop_filter4_scalar(plane, stride, origin, pq);
}

/// `vc1_h_loop_filter4_c`: SSSE3 when available, else scalar.
pub fn vc1_h_loop_filter4(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(h_region_ok(plane.len(), stride, origin, 4));
    #[cfg(target_arch = "x86_64")]
    {
        if has_ssse3()
            && std::is_x86_feature_detected!("ssse3")
            && h_region_ok(plane.len(), stride, origin, 4)
        {
            // SAFETY: SSSE3 is present (CPUID + util flags) and the plane
            // covers the full 8-tap region, so every load/store of the
            // kernel stays in bounds.
            unsafe {
                x86::vc1_h_loop_filter4_ssse3_inner(plane.as_mut_ptr().add(origin), stride, pq);
            }
            return;
        }
    }
    vc1_h_loop_filter4_scalar(plane, stride, origin, pq);
}

/// `vc1_v_loop_filter8_c`: SSSE3 > SSE2 > scalar.
pub fn vc1_v_loop_filter8(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(v_region_ok(plane.len(), stride, origin, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_ssse3()
            && std::is_x86_feature_detected!("ssse3")
            && v_region_ok(plane.len(), stride, origin, 8)
        {
            // SAFETY: SSSE3 is present (CPUID + util flags) and the plane
            // covers the full 8-tap region, so every load/store of the
            // kernel stays in bounds.
            unsafe {
                x86::vc1_v_loop_filter8_ssse3_inner(plane.as_mut_ptr().add(origin), stride, pq);
            }
            return;
        }
        if has_sse2()
            && std::is_x86_feature_detected!("sse2")
            && v_region_ok(plane.len(), stride, origin, 8)
        {
            // SAFETY: SSE2 is present (CPUID + util flags) and the plane
            // covers the full 8-tap region, so every load/store of the
            // kernel stays in bounds.
            unsafe {
                x86::vc1_v_loop_filter8_sse2_inner(plane.as_mut_ptr().add(origin), stride, pq);
            }
            return;
        }
    }
    vc1_v_loop_filter8_scalar(plane, stride, origin, pq);
}

/// `vc1_h_loop_filter8_c`: SSE4.1 > SSSE3 > SSE2 > scalar.
pub fn vc1_h_loop_filter8(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(h_region_ok(plane.len(), stride, origin, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse41()
            && std::is_x86_feature_detected!("sse4.1")
            && h_region_ok(plane.len(), stride, origin, 8)
        {
            // SAFETY: SSE4.1 is present (CPUID + util flags) and the plane
            // covers the full 8-tap region, so every load/store of the
            // kernel stays in bounds.
            unsafe {
                x86::vc1_h_loop_filter8_sse4_inner(plane.as_mut_ptr().add(origin), stride, pq);
            }
            return;
        }
        if has_ssse3()
            && std::is_x86_feature_detected!("ssse3")
            && h_region_ok(plane.len(), stride, origin, 8)
        {
            // SAFETY: SSSE3 is present (CPUID + util flags) and the plane
            // covers the full 8-tap region, so every load/store of the
            // kernel stays in bounds.
            unsafe {
                x86::vc1_h_loop_filter8_ssse3_inner(plane.as_mut_ptr().add(origin), stride, pq);
            }
            return;
        }
        if has_sse2()
            && std::is_x86_feature_detected!("sse2")
            && h_region_ok(plane.len(), stride, origin, 8)
        {
            // SAFETY: SSE2 is present (CPUID + util flags) and the plane
            // covers the full 8-tap region, so every load/store of the
            // kernel stays in bounds.
            unsafe {
                x86::vc1_h_loop_filter8_sse2_inner(plane.as_mut_ptr().add(origin), stride, pq);
            }
            return;
        }
    }
    vc1_h_loop_filter8_scalar(plane, stride, origin, pq);
}

/// `vc1_v_loop_filter16_c`: two 8-wide calls (SSSE3 > SSE2 > scalar).
pub fn vc1_v_loop_filter16(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(v_region_ok(plane.len(), stride, origin, 16));
    #[cfg(target_arch = "x86_64")]
    {
        if has_ssse3()
            && std::is_x86_feature_detected!("ssse3")
            && v_region_ok(plane.len(), stride, origin, 16)
        {
            // SAFETY: SSSE3 is present (CPUID + util flags) and the plane
            // covers the full 16-wide 8-tap region; the two 8-wide kernels
            // touch [origin-4*stride, origin+3*stride+8) and
            // [origin+8-4*stride, origin+8+3*stride+8).
            unsafe {
                let p = plane.as_mut_ptr().add(origin);
                x86::vc1_v_loop_filter8_ssse3_inner(p, stride, pq);
                x86::vc1_v_loop_filter8_ssse3_inner(p.add(8), stride, pq);
            }
            return;
        }
        if has_sse2()
            && std::is_x86_feature_detected!("sse2")
            && v_region_ok(plane.len(), stride, origin, 16)
        {
            // SAFETY: SSE2 is present (CPUID + util flags) and the plane
            // covers the full 16-wide 8-tap region.
            unsafe {
                let p = plane.as_mut_ptr().add(origin);
                x86::vc1_v_loop_filter8_sse2_inner(p, stride, pq);
                x86::vc1_v_loop_filter8_sse2_inner(p.add(8), stride, pq);
            }
            return;
        }
    }
    vc1_v_loop_filter16_scalar(plane, stride, origin, pq);
}

/// `vc1_h_loop_filter16_c`: two 8-wide calls (SSE4.1 > SSSE3 > SSE2 > scalar).
pub fn vc1_h_loop_filter16(plane: &mut [u8], stride: usize, origin: usize, pq: i32) {
    debug_assert!(h_region_ok(plane.len(), stride, origin, 16));
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse41()
            && std::is_x86_feature_detected!("sse4.1")
            && h_region_ok(plane.len(), stride, origin, 16)
        {
            // SAFETY: SSE4.1 is present (CPUID + util flags) and the plane
            // covers the full 16-wide 8-tap region; the two 8-wide kernels
            // touch [origin-4, origin+7*stride+4) and
            // [origin+8*stride-4, origin+15*stride+4).
            unsafe {
                let p = plane.as_mut_ptr().add(origin);
                x86::vc1_h_loop_filter8_sse4_inner(p, stride, pq);
                x86::vc1_h_loop_filter8_sse4_inner(p.add(8 * stride), stride, pq);
            }
            return;
        }
        if has_ssse3()
            && std::is_x86_feature_detected!("ssse3")
            && h_region_ok(plane.len(), stride, origin, 16)
        {
            // SAFETY: SSSE3 is present (CPUID + util flags) and the plane
            // covers the full 16-wide 8-tap region.
            unsafe {
                let p = plane.as_mut_ptr().add(origin);
                x86::vc1_h_loop_filter8_ssse3_inner(p, stride, pq);
                x86::vc1_h_loop_filter8_ssse3_inner(p.add(8 * stride), stride, pq);
            }
            return;
        }
        if has_sse2()
            && std::is_x86_feature_detected!("sse2")
            && h_region_ok(plane.len(), stride, origin, 16)
        {
            // SAFETY: SSE2 is present (CPUID + util flags) and the plane
            // covers the full 16-wide 8-tap region.
            unsafe {
                let p = plane.as_mut_ptr().add(origin);
                x86::vc1_h_loop_filter8_sse2_inner(p, stride, pq);
                x86::vc1_h_loop_filter8_sse2_inner(p.add(8 * stride), stride, pq);
            }
            return;
        }
    }
    vc1_h_loop_filter16_scalar(plane, stride, origin, pq);
}
