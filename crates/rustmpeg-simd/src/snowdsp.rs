//! Snow OBMC block blending (`ff_snow_inner_add_yblock`) from
//! `libavcodec/x86/snowdsp.asm` (release/9.1) and the C reference
//! `ff_snow_inner_add_yblock_c` (release/9.1 `libavcodec/snow.c`).
//!
//! Upstream layout: `libavcodec/snowdsp.c` no longer exists (the function
//! moved into `snow.c`); `libavcodec/x86/snowdsp.asm` holds the single
//! `INIT_XMM ssse3` kernel and `libavcodec/x86/snowdsp_init.c` registers
//! `ff_snow_inner_add_yblock_ssse3` as `SnowDSPContext::inner_add_yblock`
//! under `EXTERNAL_SSSE3`.  The asm specialises `b_w == 16` (any
//! `obmc_stride`, hardcoded as 32) and `b_w == 8` (`obmc_stride == 16`),
//! and tail-calls the C function for everything else.
//!
//! # Per-pixel semantics (C reference, `FRAC_BITS = 4`, `LOG2_OBMC_MAX = 6`)
//!
//! ```text
//! for y in 0..b_h:
//!     obmc1 = obmc + y*obmc_stride
//!     obmc2 = obmc1 + (obmc_stride >> 1)
//!     obmc3 = obmc1 + obmc_stride * (obmc_stride >> 1)
//!     obmc4 = obmc3 + (obmc_stride >> 1)
//!     for x in 0..b_w:
//!         v = obmc1[x] * block[3][x + y*src_stride]
//!           + obmc2[x] * block[2][x + y*src_stride]
//!           + obmc3[x] * block[1][x + y*src_stride]
//!           + obmc4[x] * block[0][x + y*src_stride]
//!         v >>= LOG2_OBMC_MAX - FRAC_BITS          // >> 2, v >= 0
//!         if add != 0:
//!             v += lines[y][x + src_x]             // IDWTELEM = i16
//!             v = (v + (1 << (FRAC_BITS-1))) >> FRAC_BITS   // (v + 8) >> 4
//!             if v & ~255 != 0 { v = !(v >> 31) }  // <0 -> 0, >255 -> -1 (=255 as u8)
//!             dst8[x + y*src_stride] = v as u8
//!         else:
//!             lines[y][x + src_x] -= v as i16      // wrapping
//! ```
//!
//! `block[0..3]` are the caller's four neighbour predictions (top-left,
//! top-right, bottom-left, bottom-right in `add_yblock`'s layout) and
//! `obmc1..4` the four quadrants of the weight table (top-left, top-right,
//! bottom-left, bottom-right of the `obmc_stride/2`-per-quadrant table);
//! the quadrants weight the blocks diagonally flipped (`obmc1` weights
//! `block[3]`, ...).  Upstream the per-pixel quadrant weights sum to
//! `OBMC_MAX = 64` (`ff_obmc_tab`).
//!
//! # Bit-exactness notes (the traps of this kernel)
//!
//! * **The upstream asm is only exact on the decoder's weight domain.**
//!   `ff_snow_inner_add_yblock_ssse3` uses `pmaddubsw`, which reads the OBMC
//!   weights as *signed* bytes and saturates every pair sum to `i16`.  That
//!   equals the C reference only while all weights are `<= 127` and the
//!   4-product sum stays `<= 32767` — guaranteed by `ff_obmc_tab` (weights
//!   `<= 64`, quadrant sum 64) but *not* for arbitrary `u8` weights.  This
//!   port implements the exact unsigned arithmetic instead: SSE2 `pmullw`
//!   with a corrected `pmaddwd` pair sum, AVX2 `vpmovzxbd` + `vpmulld`.
//!   It matches the C reference for **all** `u8` inputs: weights `>= 128`
//!   and sums up to `4 * 255 * 255 = 260100` included.
//! * **Rounding.** The asm's `psubw m0` with `m0 = 0xFFF8` is `+8`
//!   (`1 << (FRAC_BITS-1)`) in two's complement; `psrlw 2` is `v >>= 2`
//!   (v is non-negative); `psraw 4` is the arithmetic `(v + 8) >> 4`.
//!   `packuswb` saturation equals C's `if (v & ~255) v = ~(v >> 31)`.
//! * **`obmc_stride` is an "ugly misuse"**: the quadrant offsets are
//!   `obmc_stride >> 1` and `obmc_stride * (obmc_stride >> 1)`, not a plain
//!   row stride.  The asm hardcodes 16/32; this port derives the offsets
//!   from `obmc_stride` like C, so it is exact for any stride, odd values
//!   (`>> 1` truncation) and overlapping quadrants included.
//! * **`dst8` is pre-offset by the caller** (`dst8 += src_x + src_y*src_stride`
//!   in `add_yblock`), hence the inner index `dst8[x + y*src_stride]`;
//!   `lines[y]` is *not* offset (`dst[x + src_x]`).
//! * **`add == 0`** takes the C `else` branch (subtract `v >> 2` from the
//!   i16 line, wrapping).  The asm has no such path and neither do the SIMD
//!   kernels here — dispatch requires `add != 0`.
//! * Unaligned loads/stores only (the asm's `mova` alignment assumptions are
//!   dropped; results are identical).  `b_w` other than 8/16 falls back to
//!   the scalar C path, like the asm's tail call.
//!
//! # Slice contract (all kernels)
//!
//! * `obmc` covers `(b_h-1)*obmc_stride + obmc_stride*(obmc_stride>>1)
//!   + (obmc_stride>>1) + b_w` bytes,
//! * each `blocks[i]` covers `(b_h-1)*src_stride + b_w` bytes,
//! * `lines.len() >= b_h`, `lines[y]` covers `src_x + b_w` `i16`s,
//! * `dst8` covers `(b_h-1)*src_stride + b_w` bytes,
//!
//! (all zero when `b_h == 0 || b_w == 0`; checked arithmetic).  `src_x`,
//! the strides and `obmc_stride` are non-negative (the decoder clamps them
//! in `add_yblock`); `src_stride == 0` / `obmc_stride == 0` (overlapping
//! rows/quadrants) is well-defined and matches C.  The scalar and dispatch
//! entry points take `lines: &mut [&mut [i16]]` because the `add == 0` path
//! subtracts from the rows in place (Rust cannot reborrow `&mut` pointees
//! through a shared outer slice); the SIMD kernels only read the rows and
//! take `&[&mut [i16]]`.

use crate::dispatch::{has_avx2, has_sse2};

/// `FRAC_BITS` (snow.h, snowdsp.asm).
const FRAC_BITS: u32 = 4;
/// `LOG2_OBMC_MAX` (snow.h, snowdsp.asm).
const LOG2_OBMC_MAX: u32 = 6;

/// Full slice-contract check for every kernel (see the module docs).
///
/// Checked arithmetic throughout: an overflowing request can never be
/// covered.  `b_h == 0 || b_w == 0` needs nothing (both loops are empty).
#[allow(clippy::too_many_arguments)]
fn covers(
    obmc: &[u8],
    obmc_stride: usize,
    blocks: [&[u8]; 4],
    b_w: usize,
    b_h: usize,
    src_x: usize,
    src_stride: usize,
    lines: &[&mut [i16]],
    dst8: &[u8],
) -> bool {
    if b_w == 0 || b_h == 0 {
        return true;
    }
    let half = obmc_stride >> 1;
    // obmc: (b_h-1)*obmc_stride + obmc_stride*half + half + b_w
    let Some(obmc_need) = (b_h - 1)
        .checked_mul(obmc_stride)
        .and_then(|n| n.checked_add(obmc_stride.checked_mul(half)?))
        .and_then(|n| n.checked_add(half))
        .and_then(|n| n.checked_add(b_w))
    else {
        return false;
    };
    if obmc.len() < obmc_need {
        return false;
    }
    // blocks[i] and dst8: (b_h-1)*src_stride + b_w
    let Some(plane_need) = (b_h - 1)
        .checked_mul(src_stride)
        .and_then(|n| n.checked_add(b_w))
    else {
        return false;
    };
    if blocks.iter().any(|b| b.len() < plane_need) || dst8.len() < plane_need {
        return false;
    }
    // lines: b_h rows of src_x + b_w
    let Some(line_need) = src_x.checked_add(b_w) else {
        return false;
    };
    lines.len() >= b_h && lines.iter().take(b_h).all(|l| l.len() >= line_need)
}

// ---------------------------------------------------------------- scalar

/// Literal `ff_snow_inner_add_yblock_c` — the differential oracle.
///
/// See the module docs for the semantics and the slice contract.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn snow_inner_add_yblock_scalar(
    obmc: &[u8],
    obmc_stride: usize,
    blocks: [&[u8]; 4],
    b_w: usize,
    b_h: usize,
    src_x: usize,
    src_stride: usize,
    lines: &mut [&mut [i16]],
    add: i32,
    dst8: &mut [u8],
) {
    debug_assert!(covers(
        obmc,
        obmc_stride,
        blocks,
        b_w,
        b_h,
        src_x,
        src_stride,
        lines,
        dst8
    ));
    if b_w == 0 || b_h == 0 {
        return;
    }
    let half = obmc_stride >> 1;
    let quad = obmc_stride * half;
    for y in 0..b_h {
        let row = y * src_stride;
        let o1 = y * obmc_stride;
        let o2 = o1 + half;
        let o3 = o1 + quad;
        let o4 = o3 + half;
        let line = &mut *lines[y];
        for x in 0..b_w {
            let v = (obmc[o1 + x] as i32) * (blocks[3][row + x] as i32)
                + (obmc[o2 + x] as i32) * (blocks[2][row + x] as i32)
                + (obmc[o3 + x] as i32) * (blocks[1][row + x] as i32)
                + (obmc[o4 + x] as i32) * (blocks[0][row + x] as i32);
            // C: v >>= LOG2_OBMC_MAX - FRAC_BITS (arithmetic; v >= 0).
            let v = v >> (LOG2_OBMC_MAX - FRAC_BITS);
            if add != 0 {
                let v = v + line[src_x + x] as i32;
                let v = (v + (1 << (FRAC_BITS - 1))) >> FRAC_BITS;
                // C: if (v & ~255) v = ~(v >> 31);  (negative -> 0,
                // positive overflow -> -1, which truncates to 255 as u8).
                let v = if v & !255 != 0 { !(v >> 31) } else { v };
                dst8[row + x] = v as u8;
            } else {
                // C: dst[x + src_x] -= v;  (int subtraction narrowed to i16).
                line[src_x + x] = line[src_x + x].wrapping_sub(v as i16);
            }
        }
    }
}

// ---------------------------------------------------------------- public dispatch

/// `ff_snow_inner_add_yblock`: AVX2 (`ff_snow_inner_add_yblock_avx2`) when
/// available, else SSE2 (`ff_snow_inner_add_yblock_sse2`), else the C scalar
/// path.
///
/// The SIMD paths cover `b_w == 8` and `b_w == 16` with `add != 0` (the
/// asm's width guard plus the only `add` path it implements); everything
/// else — including `add == 0` and any other `b_w` — takes the scalar C
/// path.  See the module docs for the semantics and the slice contract.
#[allow(clippy::too_many_arguments)]
pub fn snow_inner_add_yblock(
    obmc: &[u8],
    obmc_stride: usize,
    blocks: [&[u8]; 4],
    b_w: usize,
    b_h: usize,
    src_x: usize,
    src_stride: usize,
    lines: &mut [&mut [i16]],
    add: i32,
    dst8: &mut [u8],
) {
    debug_assert!(covers(
        obmc,
        obmc_stride,
        blocks,
        b_w,
        b_h,
        src_x,
        src_stride,
        lines,
        dst8
    ));
    #[cfg(target_arch = "x86_64")]
    {
        if add != 0
            && (b_w == 8 || b_w == 16)
            && covers(
                obmc,
                obmc_stride,
                blocks,
                b_w,
                b_h,
                src_x,
                src_stride,
                lines,
                dst8,
            )
        {
            if has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: has_avx2() honors the util force/mask overrides and
                // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
                // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
                // covers() guarantees every load/store below stays in bounds
                // (and b_h == 0 makes the row loop empty).
                unsafe {
                    snow_inner_add_yblock_avx2(
                        obmc,
                        obmc_stride,
                        blocks,
                        b_w,
                        b_h,
                        src_x,
                        src_stride,
                        lines,
                        dst8,
                    );
                }
                return;
            }
            if has_sse2() && std::is_x86_feature_detected!("sse2") {
                // SAFETY: feature checks as in the AVX2 branch above;
                // covers() guarantees every load/store stays in bounds.
                unsafe {
                    snow_inner_add_yblock_sse2(
                        obmc,
                        obmc_stride,
                        blocks,
                        b_w,
                        b_h,
                        src_x,
                        src_stride,
                        lines,
                        dst8,
                    );
                }
                return;
            }
        }
    }
    snow_inner_add_yblock_scalar(
        obmc,
        obmc_stride,
        blocks,
        b_w,
        b_h,
        src_x,
        src_stride,
        lines,
        add,
        dst8,
    );
}

// ---------------------------------------------------------------- SSE2

/// Exact sum of adjacent `u16` lanes (each `<= 65025`) into `i32` lanes.
///
/// `pmaddwd(x, ones)` reads the lanes as *signed* `i16`, so a lane
/// `p >= 32768` contributes `p - 65536`.  A second `pmaddwd` on the top
/// bits counts how many lanes of each pair are `>= 32768`; adding
/// `65536 * count` restores the exact unsigned pair sum.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn pair_sum_sse2(x: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; pure register arithmetic, no memory.
    unsafe {
        let ones = _mm_set1_epi16(1);
        let a = _mm_madd_epi16(x, ones);
        let k = _mm_madd_epi16(_mm_srli_epi16(x, 15), ones);
        _mm_add_epi32(a, _mm_slli_epi32(k, 16))
    }
}

/// Blend 8 pixels given the four block rows and four weight rows widened to
/// `u16` lanes (8 pixels each) and the 8 `i16` destination-line values.
/// Returns the 8 result bytes in the low 64 bits.
///
/// Exact for all `u8` inputs: `pmullw` products are exact (`<= 65025`),
/// `pair_sum_sse2` sums them without saturation, and
/// `packus_epi16(packs_epi32(..))` is C's clip to `[0, 255]`
/// (`packs_epi32` is a no-op here: the range `[-2048, 6112]` fits `i16`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn blend8_sse2(
    b3: core::arch::x86_64::__m128i,
    b2: core::arch::x86_64::__m128i,
    b1: core::arch::x86_64::__m128i,
    b0: core::arch::x86_64::__m128i,
    w1: core::arch::x86_64::__m128i,
    w2: core::arch::x86_64::__m128i,
    w3: core::arch::x86_64::__m128i,
    w4: core::arch::x86_64::__m128i,
    d: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; pure register arithmetic, no memory.
    unsafe {
        let eight = _mm_set1_epi32(8);
        // Exact u16 products (<= 255*255 = 65025, no overflow).
        let p1 = _mm_mullo_epi16(b3, w1);
        let p2 = _mm_mullo_epi16(b2, w2);
        let p3 = _mm_mullo_epi16(b1, w3);
        let p4 = _mm_mullo_epi16(b0, w4);
        // Per-pixel pair sums (p1+p2, p3+p4) in exact i32.
        let s12_lo = pair_sum_sse2(_mm_unpacklo_epi16(p1, p2));
        let s12_hi = pair_sum_sse2(_mm_unpackhi_epi16(p1, p2));
        let s34_lo = pair_sum_sse2(_mm_unpacklo_epi16(p3, p4));
        let s34_hi = pair_sum_sse2(_mm_unpackhi_epi16(p3, p4));
        let v_lo = _mm_srai_epi32(_mm_add_epi32(s12_lo, s34_lo), 2);
        let v_hi = _mm_srai_epi32(_mm_add_epi32(s12_hi, s34_hi), 2);
        // Sign-extend the i16 line values to i32 (unpack with self + srai).
        let d_lo = _mm_srai_epi32(_mm_unpacklo_epi16(d, d), 16);
        let d_hi = _mm_srai_epi32(_mm_unpackhi_epi16(d, d), 16);
        let v_lo = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(v_lo, d_lo), eight), 4);
        let v_hi = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(v_hi, d_hi), eight), 4);
        let p16 = _mm_packs_epi32(v_lo, v_hi);
        _mm_packus_epi16(p16, p16)
    }
}

/// `ff_snow_inner_add_yblock_ssse3` (exact port): SSE2 arithmetic.
///
/// The upstream asm's `pmaddubsw` is replaced by exact unsigned products
/// (`pmullw`) and a corrected `pmaddwd` pair sum — see the module docs.
/// Handles `b_w == 8` and `b_w == 16`, any `obmc_stride`, `add != 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn snow_inner_add_yblock_sse2(
    obmc: &[u8],
    obmc_stride: usize,
    blocks: [&[u8]; 4],
    b_w: usize,
    b_h: usize,
    src_x: usize,
    src_stride: usize,
    lines: &[&mut [i16]],
    dst8: &mut [u8],
) {
    use core::arch::x86_64::*;
    // SAFETY: caller (the dispatch wrapper) guarantees SSE2, add != 0,
    // b_w == 8 || b_w == 16, and the full slice contract (covers()); every
    // load/store below is bounds-checked by that contract.  Unaligned loads
    // only, so arbitrary frame alignment is fine.
    unsafe {
        debug_assert!(covers(
            obmc,
            obmc_stride,
            blocks,
            b_w,
            b_h,
            src_x,
            src_stride,
            lines,
            dst8
        ));
        let half = obmc_stride >> 1;
        let quad = obmc_stride * half;
        let op = obmc.as_ptr();
        let bp: [*const u8; 4] = [
            blocks[0].as_ptr(),
            blocks[1].as_ptr(),
            blocks[2].as_ptr(),
            blocks[3].as_ptr(),
        ];
        let dp = dst8.as_mut_ptr();
        let zero = _mm_setzero_si128();
        for y in 0..b_h {
            let row = y * src_stride;
            let o1 = op.add(y * obmc_stride);
            let o2 = o1.add(half);
            let o3 = o1.add(quad);
            let o4 = o3.add(half);
            let line = lines[y].as_ptr().add(src_x);
            let d8 = dp.add(row);
            if b_w == 8 {
                // 8 pixels: 8-byte block/weight loads, one blend8_sse2 call.
                let b3 = _mm_unpacklo_epi8(_mm_loadl_epi64(bp[3].add(row) as *const __m128i), zero);
                let b2 = _mm_unpacklo_epi8(_mm_loadl_epi64(bp[2].add(row) as *const __m128i), zero);
                let b1 = _mm_unpacklo_epi8(_mm_loadl_epi64(bp[1].add(row) as *const __m128i), zero);
                let b0 = _mm_unpacklo_epi8(_mm_loadl_epi64(bp[0].add(row) as *const __m128i), zero);
                let w1 = _mm_unpacklo_epi8(_mm_loadl_epi64(o1 as *const __m128i), zero);
                let w2 = _mm_unpacklo_epi8(_mm_loadl_epi64(o2 as *const __m128i), zero);
                let w3 = _mm_unpacklo_epi8(_mm_loadl_epi64(o3 as *const __m128i), zero);
                let w4 = _mm_unpacklo_epi8(_mm_loadl_epi64(o4 as *const __m128i), zero);
                let d = _mm_loadu_si128(line as *const __m128i);
                let r = blend8_sse2(b3, b2, b1, b0, w1, w2, w3, w4, d);
                _mm_storel_epi64(d8 as *mut __m128i, r);
            } else {
                // 16 pixels: two blend8_sse2 calls (low / high half).
                let b3 = _mm_loadu_si128(bp[3].add(row) as *const __m128i);
                let b2 = _mm_loadu_si128(bp[2].add(row) as *const __m128i);
                let b1 = _mm_loadu_si128(bp[1].add(row) as *const __m128i);
                let b0 = _mm_loadu_si128(bp[0].add(row) as *const __m128i);
                let w1 = _mm_loadu_si128(o1 as *const __m128i);
                let w2 = _mm_loadu_si128(o2 as *const __m128i);
                let w3 = _mm_loadu_si128(o3 as *const __m128i);
                let w4 = _mm_loadu_si128(o4 as *const __m128i);
                let d0 = _mm_loadu_si128(line as *const __m128i);
                let d1 = _mm_loadu_si128(line.add(8) as *const __m128i);
                let r_lo = blend8_sse2(
                    _mm_unpacklo_epi8(b3, zero),
                    _mm_unpacklo_epi8(b2, zero),
                    _mm_unpacklo_epi8(b1, zero),
                    _mm_unpacklo_epi8(b0, zero),
                    _mm_unpacklo_epi8(w1, zero),
                    _mm_unpacklo_epi8(w2, zero),
                    _mm_unpacklo_epi8(w3, zero),
                    _mm_unpacklo_epi8(w4, zero),
                    d0,
                );
                let r_hi = blend8_sse2(
                    _mm_unpackhi_epi8(b3, zero),
                    _mm_unpackhi_epi8(b2, zero),
                    _mm_unpackhi_epi8(b1, zero),
                    _mm_unpackhi_epi8(b0, zero),
                    _mm_unpackhi_epi8(w1, zero),
                    _mm_unpackhi_epi8(w2, zero),
                    _mm_unpackhi_epi8(w3, zero),
                    _mm_unpackhi_epi8(w4, zero),
                    d1,
                );
                _mm_storeu_si128(d8 as *mut __m128i, _mm_unpacklo_epi64(r_lo, r_hi));
            }
        }
    }
}

// ---------------------------------------------------------------- AVX2

/// Load 8 bytes from each of four rows at `off`, zero-extended to 8 `i32`
/// lanes (one row per element).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load4x8_avx2(p: [*const u8; 4], off: usize) -> [core::arch::x86_64::__m256i; 4] {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and that every row p[i] covers
    // [off, off + 8).
    unsafe {
        let mut out = [_mm256_setzero_si256(); 4];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p[i].add(off) as *const __m128i));
        }
        out
    }
}

/// Blend 8 pixels given the four block rows and four weight rows as 8-lane
/// `i32` vectors (zero-extended bytes) and the 8 destination-line values.
/// Returns the 8 result bytes in the low 64 bits of a `__m128i`.
///
/// Exact for all `u8` inputs: `vpmulld` products are exact (`<= 65025`) and
/// their sum (`<= 260100`) cannot overflow `i32`; `packus_epi32` +
/// `packus_epi16` is C's clip to `[0, 255]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn blend8_avx2(
    b3: core::arch::x86_64::__m256i,
    b2: core::arch::x86_64::__m256i,
    b1: core::arch::x86_64::__m256i,
    b0: core::arch::x86_64::__m256i,
    w1: core::arch::x86_64::__m256i,
    w2: core::arch::x86_64::__m256i,
    w3: core::arch::x86_64::__m256i,
    w4: core::arch::x86_64::__m256i,
    d: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; pure register arithmetic, no memory.
    unsafe {
        let eight = _mm256_set1_epi32(8);
        let v = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(b3, w1), _mm256_mullo_epi32(b2, w2)),
            _mm256_add_epi32(_mm256_mullo_epi32(b1, w3), _mm256_mullo_epi32(b0, w4)),
        );
        let v = _mm256_srai_epi32(v, 2);
        let v = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(v, d), eight), 4);
        // packus_epi32 saturates i32 -> u16 (negative -> 0), packus_epi16
        // saturates u16 -> u8 (> 255 -> 255): exactly C's clip.
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let p16 = _mm_packus_epi32(lo, hi);
        _mm_packus_epi16(p16, p16)
    }
}

/// `ff_snow_inner_add_yblock_ssse3` (exact port): AVX2 arithmetic.
///
/// Same contract as [`snow_inner_add_yblock_sse2`]; the 8-pixel blend runs
/// in `i32` lanes (`vpmovzxbd` + `vpmulld`), `b_w == 16` as two groups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn snow_inner_add_yblock_avx2(
    obmc: &[u8],
    obmc_stride: usize,
    blocks: [&[u8]; 4],
    b_w: usize,
    b_h: usize,
    src_x: usize,
    src_stride: usize,
    lines: &[&mut [i16]],
    dst8: &mut [u8],
) {
    use core::arch::x86_64::*;
    // SAFETY: caller (the dispatch wrapper) guarantees AVX2, add != 0,
    // b_w == 8 || b_w == 16, and the full slice contract (covers()); every
    // load/store below is bounds-checked by that contract.  Unaligned loads
    // only, so arbitrary frame alignment is fine.
    unsafe {
        debug_assert!(covers(
            obmc,
            obmc_stride,
            blocks,
            b_w,
            b_h,
            src_x,
            src_stride,
            lines,
            dst8
        ));
        let half = obmc_stride >> 1;
        let quad = obmc_stride * half;
        let op = obmc.as_ptr();
        let bp: [*const u8; 4] = [
            blocks[0].as_ptr(),
            blocks[1].as_ptr(),
            blocks[2].as_ptr(),
            blocks[3].as_ptr(),
        ];
        let dp = dst8.as_mut_ptr();
        for y in 0..b_h {
            let row = y * src_stride;
            let o1 = op.add(y * obmc_stride);
            let o2 = o1.add(half);
            let o3 = o1.add(quad);
            let o4 = o3.add(half);
            let line = lines[y].as_ptr().add(src_x);
            let d8 = dp.add(row);
            if b_w == 8 {
                // 8 pixels: one 8-lane i32 blend.
                let b = load4x8_avx2(bp, row);
                let w = load4x8_avx2([o1, o2, o3, o4], 0);
                let d = _mm256_cvtepi16_epi32(_mm_loadu_si128(line as *const __m128i));
                let r = blend8_avx2(b[3], b[2], b[1], b[0], w[0], w[1], w[2], w[3], d);
                _mm_storel_epi64(d8 as *mut __m128i, r);
            } else {
                // 16 pixels: two 8-lane i32 blends.
                let b_lo = load4x8_avx2(bp, row);
                let b_hi = load4x8_avx2(bp, row + 8);
                let w_lo = load4x8_avx2([o1, o2, o3, o4], 0);
                let w_hi = load4x8_avx2([o1, o2, o3, o4], 8);
                let d0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(line as *const __m128i));
                let d1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(line.add(8) as *const __m128i));
                let r_lo = blend8_avx2(
                    b_lo[3], b_lo[2], b_lo[1], b_lo[0], w_lo[0], w_lo[1], w_lo[2], w_lo[3], d0,
                );
                let r_hi = blend8_avx2(
                    b_hi[3], b_hi[2], b_hi[1], b_hi[0], w_hi[0], w_hi[1], w_hi[2], w_hi[3], d1,
                );
                _mm_storeu_si128(d8 as *mut __m128i, _mm_unpacklo_epi64(r_lo, r_hi));
            }
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    fn pattern_i16(n: usize, seed: u32) -> Vec<i16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 16) as i16
            })
            .collect()
    }

    /// Differential scalar-vs-dispatch on one case; full-buffer compare
    /// (the oversized dst canary catches any out-of-contract write).
    #[allow(clippy::too_many_arguments)]
    fn diff(
        b_w: usize,
        b_h: usize,
        obmc_stride: usize,
        src_stride: usize,
        src_x: usize,
        add: i32,
        seed: u32,
    ) {
        let half = obmc_stride >> 1;
        let olen = if b_h == 0 || b_w == 0 {
            0
        } else {
            (b_h - 1) * obmc_stride + obmc_stride * half + half + b_w
        };
        let plen = if b_h == 0 || b_w == 0 {
            0
        } else {
            (b_h - 1) * src_stride + b_w
        };
        let llen = src_x + b_w;
        let obmc = pattern(olen, seed);
        let block_vec: Vec<Vec<u8>> = (0..4)
            .map(|i| pattern(plen, seed ^ (i as u32 + 1)))
            .collect();
        let blocks: [&[u8]; 4] = [&block_vec[0], &block_vec[1], &block_vec[2], &block_vec[3]];
        let mut lines_a: Vec<Vec<i16>> = (0..b_h)
            .map(|y| pattern_i16(llen, seed ^ (y as u32 + 0x100)))
            .collect();
        let mut lines_b = lines_a.clone();
        let mut la: Vec<&mut [i16]> = lines_a.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut lb: Vec<&mut [i16]> = lines_b.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut a = pattern(plen + 16, seed ^ 0xAA);
        let mut b = a.clone();
        snow_inner_add_yblock_scalar(
            &obmc,
            obmc_stride,
            blocks,
            b_w,
            b_h,
            src_x,
            src_stride,
            &mut la,
            add,
            &mut a[..plen],
        );
        snow_inner_add_yblock(
            &obmc,
            obmc_stride,
            blocks,
            b_w,
            b_h,
            src_x,
            src_stride,
            &mut lb,
            add,
            &mut b[..plen],
        );
        assert_eq!(
            a, b,
            "b_w={b_w} b_h={b_h} obmc_stride={obmc_stride} src_stride={src_stride} src_x={src_x} add={add} seed={seed}"
        );
        assert_eq!(lines_a, lines_b, "lines changed (add={add})");
    }

    /// Uniform-fill differential (edge patterns).
    #[allow(clippy::too_many_arguments)]
    fn diff_uniform(
        b_w: usize,
        b_h: usize,
        obmc_stride: usize,
        src_stride: usize,
        src_x: usize,
        add: i32,
        fill: u8,
        line_fill: i16,
    ) {
        let half = obmc_stride >> 1;
        let olen = if b_h == 0 || b_w == 0 {
            0
        } else {
            (b_h - 1) * obmc_stride + obmc_stride * half + half + b_w
        };
        let plen = if b_h == 0 || b_w == 0 {
            0
        } else {
            (b_h - 1) * src_stride + b_w
        };
        let llen = src_x + b_w;
        let obmc = vec![fill; olen];
        let b0 = vec![fill; plen];
        let b1 = vec![fill; plen];
        let b2 = vec![fill; plen];
        let b3 = vec![fill; plen];
        let blocks: [&[u8]; 4] = [&b0, &b1, &b2, &b3];
        let mut la_v: Vec<Vec<i16>> = (0..b_h).map(|_| vec![line_fill; llen]).collect();
        let mut lb_v = la_v.clone();
        let mut la: Vec<&mut [i16]> = la_v.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut lb: Vec<&mut [i16]> = lb_v.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut a = vec![0u8; plen];
        let mut b = vec![0u8; plen];
        snow_inner_add_yblock_scalar(
            &obmc,
            obmc_stride,
            blocks,
            b_w,
            b_h,
            src_x,
            src_stride,
            &mut la,
            add,
            &mut a,
        );
        snow_inner_add_yblock(
            &obmc,
            obmc_stride,
            blocks,
            b_w,
            b_h,
            src_x,
            src_stride,
            &mut lb,
            add,
            &mut b,
        );
        assert_eq!(
            a, b,
            "uniform b_w={b_w} b_h={b_h} obmc_stride={obmc_stride} src_stride={src_stride} src_x={src_x} add={add} fill={fill} line={line_fill}"
        );
        assert_eq!(la_v, lb_v, "lines changed (add={add})");
    }

    #[test]
    fn snow_inner_add_yblock_matches() {
        for &b_w in &[8usize, 16, 4, 12, 17] {
            for &b_h in &[1usize, 2, 3, 8, 16] {
                for &obmc_stride in &[2 * b_w, 2 * b_w + 1, b_w, 1, 0] {
                    for &src_stride in &[b_w, b_w + 1, 33] {
                        for &src_x in &[0usize, 1, 7, 15] {
                            for &add in &[0i32, 1] {
                                diff(
                                    b_w,
                                    b_h,
                                    obmc_stride,
                                    src_stride,
                                    src_x,
                                    add,
                                    0x1234 + b_w as u32 * 131 + b_h as u32,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn snow_inner_add_yblock_extremes() {
        // Uniform fills spanning the u8 domain (incl. the pmaddubsw
        // signed-weight boundary 127/128) and the i16 line domain.
        for &b_w in &[8usize, 16] {
            for &b_h in &[1usize, 3] {
                for &obmc_stride in &[2 * b_w, 2 * b_w + 1] {
                    for &src_stride in &[b_w, 33] {
                        for &src_x in &[0usize, 3] {
                            for &add in &[0i32, 1] {
                                for &fill in &[0u8, 1, 63, 64, 127, 128, 200, 255] {
                                    for &line_fill in &[i16::MIN, -1i16, 0, 1, i16::MAX] {
                                        diff_uniform(
                                            b_w,
                                            b_h,
                                            obmc_stride,
                                            src_stride,
                                            src_x,
                                            add,
                                            fill,
                                            line_fill,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Single-row case builder: obmc_stride = 16 (o1 @0, o2 @8, o3 @128,
    /// o4 @136), b_w = 8, src_stride = 8, src_x = 0.  `o = [o1, o2, o3,
    /// o4]`, `b = [b3, b2, b1, b0]`.  Returns (dst8, line) after the runs.
    #[allow(clippy::too_many_arguments)]
    fn check_row(tag: &str, o: [u8; 4], b: [u8; 4], line: i16, add: i32) -> (Vec<u8>, Vec<i16>) {
        let mut obmc = vec![0u8; 144];
        obmc[0..8].fill(o[0]);
        obmc[8..16].fill(o[1]);
        obmc[128..136].fill(o[2]);
        obmc[136..144].fill(o[3]);
        let b3 = vec![b[0]; 8];
        let b2 = vec![b[1]; 8];
        let b1 = vec![b[2]; 8];
        let b0 = vec![b[3]; 8];
        let blocks: [&[u8]; 4] = [&b0, &b1, &b2, &b3];
        let mut la_v = vec![vec![line; 8]];
        let mut lb_v = vec![vec![line; 8]];
        let mut la = vec![la_v[0].as_mut_slice()];
        let mut lb = vec![lb_v[0].as_mut_slice()];
        let mut da = vec![0u8; 8];
        let mut db = vec![0u8; 8];
        snow_inner_add_yblock_scalar(&obmc, 16, blocks, 8, 1, 0, 8, &mut la, add, &mut da);
        snow_inner_add_yblock(&obmc, 16, blocks, 8, 1, 0, 8, &mut lb, add, &mut db);
        assert_eq!(da, db, "{tag} o={o:?} b={b:?} line={line} add={add}");
        assert_eq!(
            la_v, lb_v,
            "{tag} lines o={o:?} b={b:?} line={line} add={add}"
        );
        (da, la_v[0].clone())
    }

    #[test]
    fn snow_inner_add_yblock_known_answer() {
        // Hand-computed from the C reference (see the module docs):
        //   v = o1*b3 + o2*b2 + o3*b1 + o4*b0; v >>= 2;
        //   add: (v + line + 8) >> 4 clipped to [0, 255];  add == 0: line -= v.
        //
        // weights 16, blocks 100/200/50/25: v = 16*375 = 6000 >> 2 = 1500,
        // (1500 + 0 + 8) >> 4 = 94.
        let (dst, _) = check_row("ka1", [16, 16, 16, 16], [100, 200, 50, 25], 0, 1);
        assert_eq!(dst, vec![94u8; 8], "ka1");
        // Rounding boundaries: v = 64 -> v>>2 = 16; 16-8+8 = 16 -> 1,
        // 16-9+8 = 15 -> 0, 16+7+8 = 31 -> 1, 16+8+8 = 32 -> 2.
        for (line, want) in [(-8i16, 1u8), (-9, 0), (7, 1), (8, 2)] {
            let (dst, _) = check_row("ka-round", [64, 0, 0, 0], [1, 0, 0, 0], line, 1);
            assert_eq!(dst, vec![want; 8], "ka-round line={line}");
        }
        // Negative clip: v = 0, line = -100 -> (-92) >> 4 = -6 -> 0.
        let (dst, _) = check_row("ka-neg", [0, 0, 0, 0], [0, 0, 0, 0], -100, 1);
        assert_eq!(dst, vec![0u8; 8], "ka-neg");
        // Positive clip: v = 260100 >> 2 = 65025, line = i16::MAX
        // -> 97800 >> 4 = 6112 -> 255.
        let (dst, _) = check_row(
            "ka-pos",
            [255, 255, 255, 255],
            [255, 255, 255, 255],
            i16::MAX,
            1,
        );
        assert_eq!(dst, vec![255u8; 8], "ka-pos");
        // Signed-weight boundary (the pmaddubsw trap): 128 must act as
        // +128: 128*255 = 32640 >> 2 = 8160 -> 510 -> 255.
        let (dst, _) = check_row("ka-w128", [128, 0, 0, 0], [255, 0, 0, 0], 0, 1);
        assert_eq!(dst, vec![255u8; 8], "ka-w128");
        let (dst, _) = check_row("ka-w127", [127, 0, 0, 0], [255, 0, 0, 0], 0, 1);
        assert_eq!(dst, vec![255u8; 8], "ka-w127");
        // Max sum without clipping: 4*64*255 = 65280 >> 2 = 16320,
        // 16320 - 16000 + 8 = 328 >> 4 = 20.
        let (dst, _) = check_row("ka-max", [64, 64, 64, 64], [255, 255, 255, 255], -16000, 1);
        assert_eq!(dst, vec![20u8; 8], "ka-max");
        // add == 0: line -= v >> 2 (wrapping i16), dst8 untouched.
        let (dst, line) = check_row("ka-sub", [64, 0, 0, 0], [1, 0, 0, 0], 100, 0);
        assert_eq!(dst, vec![0u8; 8], "ka-sub dst8 untouched");
        assert_eq!(line, vec![84i16; 8], "ka-sub");
        // Wrapping: 0 - 65025 mod 65536 = 511; i16::MIN - 65025 = -32257.
        let (dst, line) = check_row("ka-wrap", [255, 255, 255, 255], [255, 255, 255, 255], 0, 0);
        assert_eq!(dst, vec![0u8; 8], "ka-wrap dst8 untouched");
        assert_eq!(line, vec![511i16; 8], "ka-wrap");
        let (dst, line) = check_row(
            "ka-wrap2",
            [255, 255, 255, 255],
            [255, 255, 255, 255],
            i16::MIN,
            0,
        );
        assert_eq!(dst, vec![0u8; 8], "ka-wrap2 dst8 untouched");
        assert_eq!(line, vec![-32257i16; 8], "ka-wrap2");
    }

    #[test]
    fn snow_inner_add_yblock_zero_sizes() {
        // b_h = 0 or b_w = 0: no reads, no writes (C loops are empty).
        for &b_w in &[0usize, 8, 16] {
            for &b_h in &[0usize, 1, 4] {
                for &obmc_stride in &[0usize, 16, 32] {
                    for &src_stride in &[0usize, 8, 33] {
                        for &src_x in &[0usize, 5] {
                            for &add in &[0i32, 1] {
                                diff(b_w, b_h, obmc_stride, src_stride, src_x, add, 0x0DDC0DE);
                            }
                        }
                    }
                }
            }
        }
    }
}
