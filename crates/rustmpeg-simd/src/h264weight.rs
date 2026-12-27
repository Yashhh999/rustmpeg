//! H.264 weighted prediction (`weight_h264_pixels*` / `biweight_h264_pixels*`)
//! — clean-room port of `libavcodec/x86/h264_weight.asm` (FFmpeg release/9.1;
//! the 8-bit kernel file is named `h264_weight.asm` there, historically
//! `h264_weight_8bit.asm`) and the C reference `H264_WEIGHT` macro in
//! `libavcodec/h264dsp_template.c` (`weight_h264_pixels{16,8,4,2}_8_c` /
//! `biweight_h264_pixels{16,8,4,2}_8_c`; the former standalone
//! `libavcodec/h264weight.c` was folded into that template). The x86 init
//! (`libavcodec/x86/h264dsp_init.c`) installs the SSE2 kernels for
//! `weight_pixels_tab[0..2]` / `biweight_pixels_tab[0..2]`, the SSSE3
//! `pmaddubsw` biweight kernels on top, and leaves index 3 (2-pixel blocks)
//! as C.
//!
//! # C reference math (BIT_DEPTH = 8, `op_scale1` / `op_scale2`)
//!
//! ```text
//! weight_h264_pixels{W}_8_c(block, stride, height, d, weight, offset):
//!     offset' = (u32)offset << d;  if (d) offset' += 1 << (d-1);   // wrapping
//!     block[x] = av_clip_uint8((block[x]*weight + offset') >> d)   // per row
//!
//! biweight_h264_pixels{W}_8_c(dst, src, stride, height, d, weightd, weights, offset):
//!     offset' = (u32)(((u32)offset + 1) | 1) << d;                 // wrapping
//!     dst[x] = av_clip_uint8((src[x]*weights + dst[x]*weightd + offset') >> (d+1))
//! ```
//!
//! All arithmetic is C `int` (32-bit, wrapping in practice); `>>` is
//! arithmetic. `av_clip_uint8` clamps to `[0, 255]`.
//!
//! # Kernels (upstream name → port name)
//!
//! - `ff_h264_weight_16_sse2` (`WEIGHT_FUNC_MM 16`) →
//!   [`weight_h264_pixels16`]: 16 px/row.
//! - `ff_h264_weight_8_sse2` / `ff_h264_weight_4_sse2`
//!   (`WEIGHT_FUNC_HALF_MM 8/4`, two rows interleaved per iteration,
//!   `sar height,1` — even height only upstream) →
//!   [`weight_h264_pixels8`] / [`weight_h264_pixels4`].
//! - `ff_h264_biweight_16_sse2` (`BIWEIGHT_FUNC_MM 16`) →
//!   [`biweight_h264_pixels16`]. The asm's `BIWEIGHT_SETUP` halves
//!   `weightd`/`weights`/`offset'` (and shifts by `d` instead of `d+1`)
//!   when either weight is 128, keeping the 16-bit lanes exact; the result
//!   is identical to the C formula above.
//! - `ff_h264_biweight_8_sse2` / `ff_h264_biweight_4_sse2`
//!   (`BIWEIGHT_FUNC_HALF_MM 8/4`) + the SSSE3 `pmaddubsw` siblings
//!   (`h264_biweight_16_ssse3`, `h264_biweight_8_ssse3`,
//!   `h264_biweight_4_ssse3`) → [`biweight_h264_pixels8`] /
//!   [`biweight_h264_pixels4`].
//! - 2-pixel blocks (`weight_h264_pixels2`, `biweight_h264_pixels2`): no
//!   upstream SIMD exists (`weight_pixels_tab[3]` stays C); scalar only.
//!
//! # Deviations from the asm (documented limits)
//!
//! - **32-bit lanes.** The asm multiplies/adds in 16-bit lanes
//!   (`pmullw`/`paddsw`/`psraw`/`packuswb`), which is bit-exact vs the C
//!   `int` arithmetic only while the products and `offset'` fit in `i16`
//!   (the H.264 legal range and the checkasm range: weights/offsets
//!   ∈ [-128, 127], `log2_denom <= 7`). Outside it the asm saturates or
//!   wraps and diverges from C. This port widens to 32-bit lanes
//!   (`pmulld`/`paddd`/`psrad`; `packssdw` + `packuswb` is an exact
//!   `clip8` for any `i32`), so the SIMD kernels match the C reference for
//!   the FULL input domain (any `i32` weight/offset, wrapping like C
//!   `int`). Same policy as `diracdsp::add_rect_clamped`.
//! - **Any height.** The asm's half (2-row) variants require even height
//!   (`sar height, 1` drops the last row for odd heights); this port
//!   processes one row per iteration and matches the C reference for every
//!   height (including odd and 0).
//! - **Unaligned.** The asm uses `mova` (aligned) stores; this port uses
//!   unaligned loads/stores only (identical results, no alignment
//!   requirements — repo contract, see `.rustmpeg/contexts/ctx_simd_asm.md`).
//! - **SSSE3 tier subsumed.** The upstream SSSE3 `pmaddubsw` biweight
//!   kernels compute the same values as the SSE2 ones; the 32-bit-lane
//!   SSE2/AVX2 kernels here already cover them.
//! - **Write set.** Exactly `W` bytes per row, `(height-1)*stride + W`
//!   bytes total — the C write set (the asm writes the same set).
//!
//! # Runtime dispatch
//!
//! AVX2 → SSE2 → scalar, honoring `rustmpeg_util::cpu` force/mask overrides
//! (`av_force_cpu_flags` / `av_set_cpu_flags_mask`) via
//! `crate::dispatch::{has_avx2, has_sse2}` + `is_x86_feature_detected!`.
//!
//! # Slice contracts (strides in BYTES)
//!
//! - `weight_h264_pixels{W}`: `block` covers `(height-1)*stride + W` bytes
//!   (read+write); `stride` any value; `height` any value (0 = no-op).
//! - `biweight_h264_pixels{W}`: `dst` covers `(height-1)*stride + W` bytes
//!   (read+write), `src` the same (read-only). The slices must be disjoint
//!   (the C reference additionally allows `src == dst`; that is not
//!   expressible through the safe Rust API — an in-place caller using raw
//!   pointers would still get correct results, since each output pixel
//!   depends only on the same-index inputs and the kernels load a row
//!   before storing it). Partial overlap of distinct buffers is outside the
//!   contract.
//! - `log2_denom ∈ [0, 31]` for weight, `[0, 30]` for biweight (the C shift
//!   domains; wider is UB in C and debug-asserted here).

// Bit-exact C/asm transcription: the pedantic lints below fire on every
// SIMD kernel in this crate (see the same pattern in `proresdsp`,
// `vorbisdsp`, `opusdsp`). The casts are the C `int`/`unsigned` semantics
// themselves; single-char names mirror the asm register naming; `weightd` /
// `weights` are the upstream parameter names.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_ptr_alignment,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::ptr_as_ptr,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::unreadable_literal,
    clippy::wildcard_imports
)]

#[cfg(target_arch = "x86_64")]
use crate::dispatch::{has_avx2, has_sse2};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__m128i, __m256i};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// `av_clip_uint8_c(int a)`: clamp to `[0, 255]`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// True when `len` covers `rows` rows of `w` bytes/columns at `stride`
/// (`len >= (rows-1)*stride + w`), checked arithmetic.
#[inline]
fn covers(len: usize, stride: usize, w: usize, rows: usize) -> bool {
    if rows == 0 {
        return true;
    }
    match (rows - 1).checked_mul(stride).and_then(|n| n.checked_add(w)) {
        Some(need) => len >= need,
        None => false,
    }
}

/// C `offset = (unsigned)offset << log2_denom; if (log2_denom) offset += 1 << (log2_denom-1);`
/// (wrapping `u32` shift + wrapping `i32` add; `log2_denom <= 31`).
#[inline]
fn weight_offset(offset: i32, log2_denom: u32) -> i32 {
    let o = (offset as u32).wrapping_shl(log2_denom) as i32;
    if log2_denom != 0 {
        o.wrapping_add(1i32 << (log2_denom - 1))
    } else {
        o
    }
}

/// C `offset = (unsigned)((offset + 1) | 1) << log2_denom;`
/// (wrapping `u32` arithmetic; `log2_denom <= 31`).
#[inline]
fn biweight_offset(offset: i32, log2_denom: u32) -> i32 {
    ((offset as u32).wrapping_add(1) | 1)
        .wrapping_shl(log2_denom) as i32
}

// ---------------------------------------------------------------------------
// scalar reference (the C oracle)
// ---------------------------------------------------------------------------

/// `weight_h264_pixels{W}_8_c` inner (C `H264_WEIGHT` / `op_scale1`).
#[inline]
fn weight_scalar<const W: usize>(
    block: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weight: i32,
    offset: i32,
) {
    debug_assert!(covers(block.len(), stride, W, height));
    debug_assert!(log2_denom <= 31);
    let off = weight_offset(offset, log2_denom);
    for y in 0..height {
        let row = y * stride;
        for x in 0..W {
            let v = (block[row + x] as i32)
                .wrapping_mul(weight)
                .wrapping_add(off);
            block[row + x] = clip_uint8(v >> log2_denom);
        }
    }
}

/// `biweight_h264_pixels{W}_8_c` inner (C `H264_WEIGHT` / `op_scale2`).
#[inline]
fn biweight_scalar<const W: usize>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    debug_assert!(covers(dst.len(), stride, W, height));
    debug_assert!(covers(src.len(), stride, W, height));
    debug_assert!(log2_denom <= 30);
    let off = biweight_offset(offset, log2_denom);
    let sh = log2_denom + 1;
    for y in 0..height {
        let row = y * stride;
        for x in 0..W {
            let d = dst[row + x] as i32;
            let s = src[row + x] as i32;
            let v = s
                .wrapping_mul(weights)
                .wrapping_add(d.wrapping_mul(weightd))
                .wrapping_add(off);
            dst[row + x] = clip_uint8(v >> sh);
        }
    }
}

// ---------------------------------------------------------------------------
// SSE2 kernels (the asm's baseline tier, `INIT_XMM sse2`)
// ---------------------------------------------------------------------------

/// SSE2 `_mm_mullo_epi32` (the intrinsic is SSE4.1): the low 32 bits of each
/// 32-bit product via two `pmuludq` + shuffles. General (both operands
/// arbitrary); the broadcast-only variant in `vp8dsp` is a special case.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn mullo_epi32_sse2(a: __m128i, b: __m128i) -> __m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    unsafe {
        let even = _mm_mul_epi32(a, b);
        let a_odd = _mm_shuffle_epi32(a, 0xF5);
        let b_odd = _mm_shuffle_epi32(b, 0xF5);
        let odd = _mm_mul_epi32(a_odd, b_odd);
        let even_lo = _mm_shuffle_epi32(even, 0x08);
        let odd_lo = _mm_shuffle_epi32(odd, 0x08);
        _mm_unpacklo_epi32(even_lo, odd_lo)
    }
}

/// `(v * w + off) >> sh` on 4 `i32` lanes (wrapping mul/add, arithmetic
/// shift) — the C `op_scale1` inner math in vector form.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn scale_i32x4(v: __m128i, w: __m128i, off: __m128i, sh: __m128i) -> __m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    unsafe {
        let p = _mm_add_epi32(mullo_epi32_sse2(v, w), off);
        _mm_sra_epi32(p, sh)
    }
}

/// `(s * ws + d * wd + off) >> sh` on 4 `i32` lanes — the C `op_scale2`
/// inner math in vector form.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn biweight_i32x4(
    s: __m128i,
    d: __m128i,
    ws: __m128i,
    wd: __m128i,
    off: __m128i,
    sh: __m128i,
) -> __m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled by the caller; register-only.
    unsafe {
        let p = _mm_add_epi32(mullo_epi32_sse2(s, ws), mullo_epi32_sse2(d, wd));
        _mm_sra_epi32(_mm_add_epi32(p, off), sh)
    }
}

/// `ff_h264_weight_16_sse2` (SSE2 tier): 16 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn weight16_sse2(
    block: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; block covers (height-1)*stride + 16
    // bytes (debug-asserted by the dispatcher); log2_denom <= 31.
    unsafe {
        let w = _mm_set1_epi32(weight);
        let off = _mm_set1_epi32(weight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128(log2_denom as i32);
        let zero = _mm_setzero_si128();
        let mut p = block.as_mut_ptr();
        for _ in 0..height {
            let x = _mm_loadu_si128(p as *const __m128i);
            let lo = _mm_unpacklo_epi8(x, zero);
            let hi = _mm_unpackhi_epi8(x, zero);
            let a0 = scale_i32x4(_mm_unpacklo_epi16(lo, zero), w, off, sh);
            let a1 = scale_i32x4(_mm_unpackhi_epi16(lo, zero), w, off, sh);
            let b0 = scale_i32x4(_mm_unpacklo_epi16(hi, zero), w, off, sh);
            let b1 = scale_i32x4(_mm_unpackhi_epi16(hi, zero), w, off, sh);
            let t0 = _mm_packs_epi32(a0, a1);
            let t1 = _mm_packs_epi32(b0, b1);
            let bytes = _mm_packus_epi16(t0, t1);
            _mm_storeu_si128(p as *mut __m128i, bytes);
            p = p.add(stride);
        }
    }
}

/// `ff_h264_weight_8_sse2` (SSE2 tier): 8 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn weight8_sse2(
    block: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; block covers (height-1)*stride + 8
    // bytes; log2_denom <= 31.
    unsafe {
        let w = _mm_set1_epi32(weight);
        let off = _mm_set1_epi32(weight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128(log2_denom as i32);
        let zero = _mm_setzero_si128();
        let mut p = block.as_mut_ptr();
        for _ in 0..height {
            let x = _mm_loadl_epi64(p as *const __m128i);
            let lo = _mm_unpacklo_epi8(x, zero);
            let a0 = scale_i32x4(_mm_unpacklo_epi16(lo, zero), w, off, sh);
            let a1 = scale_i32x4(_mm_unpackhi_epi16(lo, zero), w, off, sh);
            let t = _mm_packs_epi32(a0, a1);
            let bytes = _mm_packus_epi16(t, t);
            _mm_storel_epi64(p as *mut __m128i, bytes);
            p = p.add(stride);
        }
    }
}

/// `ff_h264_weight_4_sse2` (SSE2 tier): 4 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn weight4_sse2(
    block: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; block covers (height-1)*stride + 4
    // bytes; log2_denom <= 31.
    unsafe {
        let w = _mm_set1_epi32(weight);
        let off = _mm_set1_epi32(weight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128(log2_denom as i32);
        let zero = _mm_setzero_si128();
        let mut p = block.as_mut_ptr();
        for _ in 0..height {
            let x = _mm_cvtsi32_si128(core::ptr::read_unaligned(p as *const u32) as i32);
            let lo = _mm_unpacklo_epi8(x, zero);
            let a0 = scale_i32x4(_mm_unpacklo_epi16(lo, zero), w, off, sh);
            let a1 = scale_i32x4(_mm_unpackhi_epi16(lo, zero), w, off, sh);
            let t = _mm_packs_epi32(a0, a1);
            let bytes = _mm_packus_epi16(t, t);
            core::ptr::write_unaligned(p as *mut u32, _mm_cvtsi128_si32(bytes) as u32);
            p = p.add(stride);
        }
    }
}

/// `ff_h264_biweight_16_sse2` (SSE2 tier): 16 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn biweight16_sse2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; dst/src cover (height-1)*stride + 16
    // bytes; log2_denom <= 30.
    unsafe {
        let ws = _mm_set1_epi32(weights);
        let wd = _mm_set1_epi32(weightd);
        let off = _mm_set1_epi32(biweight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128((log2_denom + 1) as i32);
        let zero = _mm_setzero_si128();
        let mut dp = dst.as_mut_ptr();
        let mut sp = src.as_ptr();
        for _ in 0..height {
            let s = _mm_loadu_si128(sp as *const __m128i);
            let d = _mm_loadu_si128(dp as *const __m128i);
            let slo = _mm_unpacklo_epi8(s, zero);
            let shi = _mm_unpackhi_epi8(s, zero);
            let dlo = _mm_unpacklo_epi8(d, zero);
            let dhi = _mm_unpackhi_epi8(d, zero);
            let va0 = biweight_i32x4(
                _mm_unpacklo_epi16(slo, zero),
                _mm_unpacklo_epi16(dlo, zero),
                ws,
                wd,
                off,
                sh,
            );
            let va1 = biweight_i32x4(
                _mm_unpackhi_epi16(slo, zero),
                _mm_unpackhi_epi16(dlo, zero),
                ws,
                wd,
                off,
                sh,
            );
            let vb0 = biweight_i32x4(
                _mm_unpacklo_epi16(shi, zero),
                _mm_unpacklo_epi16(dhi, zero),
                ws,
                wd,
                off,
                sh,
            );
            let vb1 = biweight_i32x4(
                _mm_unpackhi_epi16(shi, zero),
                _mm_unpackhi_epi16(dhi, zero),
                ws,
                wd,
                off,
                sh,
            );
            let t0 = _mm_packs_epi32(va0, va1);
            let t1 = _mm_packs_epi32(vb0, vb1);
            let bytes = _mm_packus_epi16(t0, t1);
            _mm_storeu_si128(dp as *mut __m128i, bytes);
            dp = dp.add(stride);
            sp = sp.add(stride);
        }
    }
}

/// `ff_h264_biweight_8_sse2` (SSE2 tier): 8 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn biweight8_sse2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; dst/src cover (height-1)*stride + 8
    // bytes; log2_denom <= 30.
    unsafe {
        let ws = _mm_set1_epi32(weights);
        let wd = _mm_set1_epi32(weightd);
        let off = _mm_set1_epi32(biweight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128((log2_denom + 1) as i32);
        let zero = _mm_setzero_si128();
        let mut dp = dst.as_mut_ptr();
        let mut sp = src.as_ptr();
        for _ in 0..height {
            let s = _mm_loadl_epi64(sp as *const __m128i);
            let d = _mm_loadl_epi64(dp as *const __m128i);
            let slo = _mm_unpacklo_epi8(s, zero);
            let dlo = _mm_unpacklo_epi8(d, zero);
            let va0 = biweight_i32x4(
                _mm_unpacklo_epi16(slo, zero),
                _mm_unpacklo_epi16(dlo, zero),
                ws,
                wd,
                off,
                sh,
            );
            let va1 = biweight_i32x4(
                _mm_unpackhi_epi16(slo, zero),
                _mm_unpackhi_epi16(dlo, zero),
                ws,
                wd,
                off,
                sh,
            );
            let t = _mm_packs_epi32(va0, va1);
            let bytes = _mm_packus_epi16(t, t);
            _mm_storel_epi64(dp as *mut __m128i, bytes);
            dp = dp.add(stride);
            sp = sp.add(stride);
        }
    }
}

/// `ff_h264_biweight_4_sse2` (SSE2 tier): 4 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn biweight4_sse2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; dst/src cover (height-1)*stride + 4
    // bytes; log2_denom <= 30.
    unsafe {
        let ws = _mm_set1_epi32(weights);
        let wd = _mm_set1_epi32(weightd);
        let off = _mm_set1_epi32(biweight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128((log2_denom + 1) as i32);
        let zero = _mm_setzero_si128();
        let mut dp = dst.as_mut_ptr();
        let mut sp = src.as_ptr();
        for _ in 0..height {
            let s = _mm_cvtsi32_si128(core::ptr::read_unaligned(sp as *const u32) as i32);
            let d = _mm_cvtsi32_si128(core::ptr::read_unaligned(dp as *const u32) as i32);
            let slo = _mm_unpacklo_epi8(s, zero);
            let dlo = _mm_unpacklo_epi8(d, zero);
            let v0 = biweight_i32x4(
                _mm_unpacklo_epi16(slo, zero),
                _mm_unpacklo_epi16(dlo, zero),
                ws,
                wd,
                off,
                sh,
            );
            let v1 = biweight_i32x4(
                _mm_unpackhi_epi16(slo, zero),
                _mm_unpackhi_epi16(dlo, zero),
                ws,
                wd,
                off,
                sh,
            );
            let t = _mm_packs_epi32(v0, v1);
            let bytes = _mm_packus_epi16(t, t);
            core::ptr::write_unaligned(dp as *mut u32, _mm_cvtsi128_si32(bytes) as u32);
            dp = dp.add(stride);
            sp = sp.add(stride);
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 kernels
// ---------------------------------------------------------------------------

/// `(v * w + off) >> sh` on 8 `i32` lanes (wrapping mul/add, arithmetic
/// shift) — the C `op_scale1` inner math in vector form.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unused_unsafe)] // newer rustc: intrinsics are safe under the matching target_feature
unsafe fn scale_i32x8(v: __m256i, w: __m256i, off: __m256i, sh: __m128i) -> __m256i {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 enabled by the caller; register-only.
    unsafe {
        let p = _mm256_add_epi32(_mm256_mullo_epi32(v, w), off);
        _mm256_sra_epi32(p, sh)
    }
}

/// `(s * ws + d * wd + off) >> sh` on 8 `i32` lanes — the C `op_scale2`
/// inner math in vector form.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unused_unsafe)] // newer rustc: intrinsics are safe under the matching target_feature
unsafe fn biweight_i32x8(
    s: __m256i,
    d: __m256i,
    ws: __m256i,
    wd: __m256i,
    off: __m256i,
    sh: __m128i,
) -> __m256i {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 enabled by the caller; register-only.
    unsafe {
        let p = _mm256_add_epi32(
            _mm256_mullo_epi32(s, ws),
            _mm256_mullo_epi32(d, wd),
        );
        _mm256_sra_epi32(_mm256_add_epi32(p, off), sh)
    }
}

/// Pack two `i32x8` vectors (pixels 0..7 and 8..15) to 16 `u8` via
/// `packssdw` + `packuswb` (an exact `clip8` for any `i32`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unused_unsafe)] // newer rustc: intrinsics are safe under the matching target_feature
unsafe fn pack_i32x8x2_to_u8x16(a: __m256i, b: __m256i) -> __m128i {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 enabled by the caller; register-only.
    unsafe {
        let t = _mm256_packs_epi32(a, b);
        let t = _mm256_permute4x64_epi64(t, 0xD8);
        _mm_packus_epi16(
            _mm256_castsi256_si128(t),
            _mm256_extracti128_si256(t, 1),
        )
    }
}

/// `ff_h264_weight_16_sse2` AVX2 sibling: 16 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weight16_avx2(
    block: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; block covers (height-1)*stride + 16
    // bytes; log2_denom <= 31.
    unsafe {
        let w = _mm256_set1_epi32(weight);
        let off = _mm256_set1_epi32(weight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128(log2_denom as i32);
        let mut p = block.as_mut_ptr();
        for _ in 0..height {
            let x = _mm_loadu_si128(p as *const __m128i);
            let a = scale_i32x8(_mm256_cvtepu8_epi32(x), w, off, sh);
            let b = scale_i32x8(_mm256_cvtepu8_epi32(_mm_srli_si128(x, 8)), w, off, sh);
            let bytes = pack_i32x8x2_to_u8x16(a, b);
            _mm_storeu_si128(p as *mut __m128i, bytes);
            p = p.add(stride);
        }
    }
}

/// `ff_h264_weight_8_sse2` AVX2 sibling: 8 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weight8_avx2(
    block: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; block covers (height-1)*stride + 8
    // bytes; log2_denom <= 31.
    unsafe {
        let w = _mm256_set1_epi32(weight);
        let off = _mm256_set1_epi32(weight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128(log2_denom as i32);
        let mut p = block.as_mut_ptr();
        for _ in 0..height {
            let x = _mm_loadl_epi64(p as *const __m128i);
            let a = scale_i32x8(_mm256_cvtepu8_epi32(x), w, off, sh);
            let t = _mm_packs_epi32(
                _mm256_castsi256_si128(a),
                _mm256_extracti128_si256(a, 1),
            );
            let bytes = _mm_packus_epi16(t, t);
            _mm_storel_epi64(p as *mut __m128i, bytes);
            p = p.add(stride);
        }
    }
}

/// `ff_h264_weight_4_sse2` AVX2 sibling: 4 px/row (128-bit; SSE4.1
/// `pmulld`/`pmovzxbd` are available under AVX2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weight4_avx2(
    block: &mut [u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weight: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; block covers (height-1)*stride + 4
    // bytes; log2_denom <= 31.
    unsafe {
        let w = _mm_set1_epi32(weight);
        let off = _mm_set1_epi32(weight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128(log2_denom as i32);
        let mut p = block.as_mut_ptr();
        for _ in 0..height {
            let x = _mm_cvtsi32_si128(core::ptr::read_unaligned(p as *const u32) as i32);
            let a = _mm_cvtepu8_epi32(x);
            let a = _mm_sra_epi32(_mm_add_epi32(_mm_mullo_epi32(a, w), off), sh);
            let t = _mm_packs_epi32(a, a);
            let bytes = _mm_packus_epi16(t, t);
            core::ptr::write_unaligned(p as *mut u32, _mm_cvtsi128_si32(bytes) as u32);
            p = p.add(stride);
        }
    }
}

/// `ff_h264_biweight_16_sse2` AVX2 sibling: 16 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn biweight16_avx2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; dst/src cover (height-1)*stride + 16
    // bytes; log2_denom <= 30.
    unsafe {
        let ws = _mm256_set1_epi32(weights);
        let wd = _mm256_set1_epi32(weightd);
        let off = _mm256_set1_epi32(biweight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128((log2_denom + 1) as i32);
        let mut dp = dst.as_mut_ptr();
        let mut sp = src.as_ptr();
        for _ in 0..height {
            let s = _mm_loadu_si128(sp as *const __m128i);
            let d = _mm_loadu_si128(dp as *const __m128i);
            let va = biweight_i32x8(
                _mm256_cvtepu8_epi32(s),
                _mm256_cvtepu8_epi32(d),
                ws,
                wd,
                off,
                sh,
            );
            let vb = biweight_i32x8(
                _mm256_cvtepu8_epi32(_mm_srli_si128(s, 8)),
                _mm256_cvtepu8_epi32(_mm_srli_si128(d, 8)),
                ws,
                wd,
                off,
                sh,
            );
            let bytes = pack_i32x8x2_to_u8x16(va, vb);
            _mm_storeu_si128(dp as *mut __m128i, bytes);
            dp = dp.add(stride);
            sp = sp.add(stride);
        }
    }
}

/// `ff_h264_biweight_8_sse2` AVX2 sibling: 8 px/row, 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn biweight8_avx2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; dst/src cover (height-1)*stride + 8
    // bytes; log2_denom <= 30.
    unsafe {
        let ws = _mm256_set1_epi32(weights);
        let wd = _mm256_set1_epi32(weightd);
        let off = _mm256_set1_epi32(biweight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128((log2_denom + 1) as i32);
        let mut dp = dst.as_mut_ptr();
        let mut sp = src.as_ptr();
        for _ in 0..height {
            let s = _mm_loadl_epi64(sp as *const __m128i);
            let d = _mm_loadl_epi64(dp as *const __m128i);
            let v = biweight_i32x8(
                _mm256_cvtepu8_epi32(s),
                _mm256_cvtepu8_epi32(d),
                ws,
                wd,
                off,
                sh,
            );
            let t = _mm_packs_epi32(
                _mm256_castsi256_si128(v),
                _mm256_extracti128_si256(v, 1),
            );
            let bytes = _mm_packus_epi16(t, t);
            _mm_storel_epi64(dp as *mut __m128i, bytes);
            dp = dp.add(stride);
            sp = sp.add(stride);
        }
    }
}

/// `ff_h264_biweight_4_sse2` AVX2 sibling: 4 px/row (128-bit).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn biweight4_avx2(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    height: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; dst/src cover (height-1)*stride + 4
    // bytes; log2_denom <= 30.
    unsafe {
        let ws = _mm_set1_epi32(weights);
        let wd = _mm_set1_epi32(weightd);
        let off = _mm_set1_epi32(biweight_offset(offset, log2_denom));
        let sh = _mm_cvtsi32_si128((log2_denom + 1) as i32);
        let mut dp = dst.as_mut_ptr();
        let mut sp = src.as_ptr();
        for _ in 0..height {
            let s = _mm_cvtsi32_si128(core::ptr::read_unaligned(sp as *const u32) as i32);
            let d = _mm_cvtsi32_si128(core::ptr::read_unaligned(dp as *const u32) as i32);
            let v = _mm_sra_epi32(
                _mm_add_epi32(
                    _mm_add_epi32(
                        _mm_mullo_epi32(_mm_cvtepu8_epi32(s), ws),
                        _mm_mullo_epi32(_mm_cvtepu8_epi32(d), wd),
                    ),
                    off,
                ),
                sh,
            );
            let t = _mm_packs_epi32(v, v);
            let bytes = _mm_packus_epi16(t, t);
            core::ptr::write_unaligned(dp as *mut u32, _mm_cvtsi128_si32(bytes) as u32);
            dp = dp.add(stride);
            sp = sp.add(stride);
        }
    }
}

// ---------------------------------------------------------------------------
// runtime dispatch
// ---------------------------------------------------------------------------

macro_rules! gen_weight {
    ($disp:ident, $scal:ident, $W:literal, $sse2:ident, $avx2:ident, $doc:expr) => {
        #[doc = $doc]
        pub fn $scal(
            block: &mut [u8],
            stride: usize,
            height: usize,
            log2_denom: u32,
            weight: i32,
            offset: i32,
        ) {
            weight_scalar::<$W>(block, stride, height, log2_denom, weight, offset);
        }

        #[doc = $doc]
        pub fn $disp(
            block: &mut [u8],
            stride: usize,
            height: usize,
            log2_denom: u32,
            weight: i32,
            offset: i32,
        ) {
            debug_assert!(covers(block.len(), stride, $W, height));
            debug_assert!(log2_denom <= 31);
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 verified; block covers (height-1)*stride + W
                    // bytes and log2_denom <= 31 (debug-asserted above).
                    unsafe { $avx2(block, stride, height, log2_denom, weight, offset) };
                    return;
                }
                if has_sse2() && std::is_x86_feature_detected!("sse2") {
                    // SAFETY: SSE2 verified (x86-64 baseline); same buffer
                    // contract as the AVX2 branch.
                    unsafe { $sse2(block, stride, height, log2_denom, weight, offset) };
                    return;
                }
            }
            weight_scalar::<$W>(block, stride, height, log2_denom, weight, offset);
        }
    };
}

macro_rules! gen_biweight {
    ($disp:ident, $scal:ident, $W:literal, $sse2:ident, $avx2:ident, $doc:expr) => {
        #[doc = $doc]
        pub fn $scal(
            dst: &mut [u8],
            src: &[u8],
            stride: usize,
            height: usize,
            log2_denom: u32,
            weightd: i32,
            weights: i32,
            offset: i32,
        ) {
            biweight_scalar::<$W>(dst, src, stride, height, log2_denom, weightd, weights, offset);
        }

        #[doc = $doc]
        pub fn $disp(
            dst: &mut [u8],
            src: &[u8],
            stride: usize,
            height: usize,
            log2_denom: u32,
            weightd: i32,
            weights: i32,
            offset: i32,
        ) {
            debug_assert!(covers(dst.len(), stride, $W, height));
            debug_assert!(covers(src.len(), stride, $W, height));
            debug_assert!(log2_denom <= 30);
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 verified; dst/src cover (height-1)*stride + W
                    // bytes and log2_denom <= 30 (debug-asserted above).
                    unsafe {
                        $avx2(dst, src, stride, height, log2_denom, weightd, weights, offset)
                    };
                    return;
                }
                if has_sse2() && std::is_x86_feature_detected!("sse2") {
                    // SAFETY: SSE2 verified (x86-64 baseline); same buffer
                    // contract as the AVX2 branch.
                    unsafe {
                        $sse2(dst, src, stride, height, log2_denom, weightd, weights, offset)
                    };
                    return;
                }
            }
            biweight_scalar::<$W>(dst, src, stride, height, log2_denom, weightd, weights, offset);
        }
    };
}

/// Scalar-only dispatch for the 2-pixel blocks: no upstream SIMD exists
/// (`weight_pixels_tab[3]` / `biweight_pixels_tab[3]` stay C in
/// `x86/h264dsp_init.c`), so the C reference is the kernel.
macro_rules! gen_weight_scalar_only {
    ($disp:ident, $scal:ident, $W:literal, $doc:expr) => {
        #[doc = $doc]
        pub fn $scal(
            block: &mut [u8],
            stride: usize,
            height: usize,
            log2_denom: u32,
            weight: i32,
            offset: i32,
        ) {
            weight_scalar::<$W>(block, stride, height, log2_denom, weight, offset);
        }

        #[doc = $doc]
        pub fn $disp(
            block: &mut [u8],
            stride: usize,
            height: usize,
            log2_denom: u32,
            weight: i32,
            offset: i32,
        ) {
            debug_assert!(covers(block.len(), stride, $W, height));
            debug_assert!(log2_denom <= 31);
            weight_scalar::<$W>(block, stride, height, log2_denom, weight, offset);
        }
    };
}

macro_rules! gen_biweight_scalar_only {
    ($disp:ident, $scal:ident, $W:literal, $doc:expr) => {
        #[doc = $doc]
        pub fn $scal(
            dst: &mut [u8],
            src: &[u8],
            stride: usize,
            height: usize,
            log2_denom: u32,
            weightd: i32,
            weights: i32,
            offset: i32,
        ) {
            biweight_scalar::<$W>(dst, src, stride, height, log2_denom, weightd, weights, offset);
        }

        #[doc = $doc]
        pub fn $disp(
            dst: &mut [u8],
            src: &[u8],
            stride: usize,
            height: usize,
            log2_denom: u32,
            weightd: i32,
            weights: i32,
            offset: i32,
        ) {
            debug_assert!(covers(dst.len(), stride, $W, height));
            debug_assert!(covers(src.len(), stride, $W, height));
            debug_assert!(log2_denom <= 30);
            biweight_scalar::<$W>(dst, src, stride, height, log2_denom, weightd, weights, offset);
        }
    };
}

gen_weight!(
    weight_h264_pixels16,
    weight_h264_pixels16_scalar,
    16,
    weight16_sse2,
    weight16_avx2,
    "`weight_h264_pixels16_8_c` / `ff_h264_weight_16_sse2` (16-pixel blocks); \
     AVX2 → SSE2 → scalar."
);
gen_weight!(
    weight_h264_pixels8,
    weight_h264_pixels8_scalar,
    8,
    weight8_sse2,
    weight8_avx2,
    "`weight_h264_pixels8_8_c` / `ff_h264_weight_8_sse2` (8-pixel blocks); \
     AVX2 → SSE2 → scalar."
);
gen_weight!(
    weight_h264_pixels4,
    weight_h264_pixels4_scalar,
    4,
    weight4_sse2,
    weight4_avx2,
    "`weight_h264_pixels4_8_c` / `ff_h264_weight_4_sse2` (4-pixel blocks); \
     AVX2 → SSE2 → scalar."
);
gen_weight_scalar_only!(
    weight_h264_pixels2,
    weight_h264_pixels2_scalar,
    2,
    "`weight_h264_pixels2_8_c` (2-pixel blocks; no upstream SIMD — scalar C only)."
);

gen_biweight!(
    biweight_h264_pixels16,
    biweight_h264_pixels16_scalar,
    16,
    biweight16_sse2,
    biweight16_avx2,
    "`biweight_h264_pixels16_8_c` / `ff_h264_biweight_16_sse2` (16-pixel blocks); \
     AVX2 → SSE2 → scalar."
);
gen_biweight!(
    biweight_h264_pixels8,
    biweight_h264_pixels8_scalar,
    8,
    biweight8_sse2,
    biweight8_avx2,
    "`biweight_h264_pixels8_8_c` / `ff_h264_biweight_8_sse2` (8-pixel blocks); \
     AVX2 → SSE2 → scalar."
);
gen_biweight!(
    biweight_h264_pixels4,
    biweight_h264_pixels4_scalar,
    4,
    biweight4_sse2,
    biweight4_avx2,
    "`biweight_h264_pixels4_8_c` / `ff_h264_biweight_4_sse2` (4-pixel blocks); \
     AVX2 → SSE2 → scalar."
);
gen_biweight_scalar_only!(
    biweight_h264_pixels2,
    biweight_h264_pixels2_scalar,
    2,
    "`biweight_h264_pixels2_8_c` (2-pixel blocks; no upstream SIMD — scalar C only)."
);

// ---------------------------------------------------------------------------
// unit tests (known-answer vectors hand-computed from the C reference)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }

    fn fill_u8(buf: &mut [u8], state: &mut u32) {
        for v in buf.iter_mut() {
            *v = (lcg_next(state) & 0xFF) as u8;
        }
    }

    #[test]
    fn weight_known() {
        // d=2, weight=3, offset=1: offset' = (1<<2) + (1<<1) = 6,
        // out = clip8((v*3 + 6) >> 2).
        let mut block = [0u8; 16];
        for (i, v) in block.iter_mut().enumerate() {
            *v = (i * 16) as u8; // 0, 16, 32, ..., 240
        }
        weight_h264_pixels16_scalar(&mut block, 16, 1, 2, 3, 1);
        let expect: [u8; 16] = core::array::from_fn(|i| {
            let v = (i * 16) as i32;
            clip_uint8((v * 3 + 6) >> 2)
        });
        assert_eq!(block, expect);
        // spot checks: v=0 -> 1, v=16 -> 13, v=240 -> 181
        assert_eq!(block[0], 1);
        assert_eq!(block[1], 13);
        assert_eq!(block[15], 181);

        // d=1, weight=1, offset=-1: offset' = (u32)(-1) << 1 = -2, +1 = -1,
        // out = clip8((v - 1) >> 1).
        let mut block = [0u8; 8];
        block.copy_from_slice(&[0, 1, 2, 3, 4, 5, 254, 255]);
        weight_h264_pixels8_scalar(&mut block, 8, 1, 1, 1, -1);
        assert_eq!(block, [0, 0, 0, 1, 1, 2, 126, 127]);

        // d=3, weight=1, offset=-8: offset' = -64 + 4 = -60,
        // out = clip8((v - 60) >> 3): v=67 -> 0, v=68 -> 1.
        let mut block = [67u8, 68, 0, 0];
        weight_h264_pixels4_scalar(&mut block, 4, 1, 3, 1, -8);
        assert_eq!(block, [0, 1, 0, 0]);

        // d=0, weight=1, offset=0: identity.
        let mut block = [7u8; 2];
        weight_h264_pixels2_scalar(&mut block, 2, 1, 0, 1, 0);
        assert_eq!(block, [7, 7]);

        // wrapping: d=0, weight=i32::MAX, offset=i32::MAX, v=2:
        // 2*i32::MAX = -2 (wrap), -2 + i32::MAX = 0x7FFFFFFD -> clip 255.
        let mut block = [2u8; 2];
        weight_h264_pixels2_scalar(&mut block, 2, 1, 0, i32::MAX, i32::MAX);
        assert_eq!(block, [255, 255]);

        // dispatched == scalar on the same cases.
        let mut b2 = [0u8; 16];
        for (i, v) in b2.iter_mut().enumerate() {
            *v = (i * 16) as u8;
        }
        weight_h264_pixels16(&mut b2, 16, 1, 2, 3, 1);
        assert_eq!(b2, expect);
    }

    #[test]
    fn biweight_known() {
        // d=0, weightd=1, weights=1, offset=0: offset' = ((0+1)|1) << 0 = 1,
        // out = (s + d + 1) >> 1 (rounded average).
        let mut dst = [100u8, 100, 0, 0, 255, 255, 1, 0];
        let src = [100u8, 101, 0, 1, 255, 255, 0, 0];
        biweight_h264_pixels8_scalar(&mut dst, &src, 8, 1, 0, 1, 1, 0);
        // (s + d + 1) >> 1: 100,101,0,1,255,255, (0+1+1)>>1=1, (0+0+1)>>1=0
        assert_eq!(dst, [100, 101, 0, 1, 255, 255, 1, 0]);

        // d=2, weightd=3, weights=5, offset=7:
        // offset' = ((7+1)|1) << 2 = 36, out = clip8((s*5 + d*3 + 36) >> 3).
        let mut dst = [0u8, 1, 255, 10];
        let src = [0u8, 1, 255, 20];
        biweight_h264_pixels4_scalar(&mut dst, &src, 4, 1, 2, 3, 5, 7);
        // (0+0+36)>>3=4; (5+3+36)>>3=5; (1275+765+36)>>3=259->255;
        // (100+30+36)>>3=166>>3=20
        assert_eq!(dst, [4, 5, 255, 20]);

        // d=1, weightd=1, weights=1, offset=2: offset' = 3 << 1 = 6,
        // out = (s + d + 6) >> 2: s=d=0 -> 1; s=2,d=0 -> 2.
        let mut dst = [0u8, 0];
        let src = [0u8, 2];
        biweight_h264_pixels2_scalar(&mut dst, &src, 2, 1, 1, 1, 1, 2);
        assert_eq!(dst, [1, 2]);

        // wrapping: d=0, weightd=weights=i32::MAX, offset=i32::MAX, s=d=2:
        // 2*MAX + 2*MAX + MAX = 5*MAX mod 2^32 = 0x7FFFFFFB -> clip 255.
        let mut dst = [2u8; 2];
        let src = [2u8; 2];
        biweight_h264_pixels2_scalar(&mut dst, &src, 2, 1, 0, i32::MAX, i32::MAX, i32::MAX);
        assert_eq!(dst, [255, 255]);

        // dispatched == scalar.
        let mut dst2 = [0u8, 1, 255, 10];
        let src2 = [0u8, 1, 255, 20];
        biweight_h264_pixels4(&mut dst2, &src2, 4, 1, 2, 3, 5, 7);
        assert_eq!(dst2, [4, 5, 255, 20]);
    }

    #[test]
    fn weight_biweight_random_matches_scalar() {
        let mut state = 0x9abc_ef01u32;
        let widths = [16usize, 8, 4, 2];
        let params: [i32; 10] = [
            0,
            1,
            -1,
            127,
            -128,
            32767,
            -32768,
            65535,
            i32::MAX,
            i32::MIN,
        ];
        for &w in &widths {
            for &h in &[1usize, 2, 3, 5] {
                for &pad in &[0usize, 1, 3, 7] {
                    let stride = w + pad;
                    let len = (h - 1) * stride + w + 8;
                    for _ in 0..8 {
                        let d = lcg_next(&mut state) % 8;
                        let weight = params[(lcg_next(&mut state) % 10) as usize];
                        let offset = params[(lcg_next(&mut state) % 10) as usize];
                        let mut b1 = vec![0u8; len];
                        fill_u8(&mut b1, &mut state);
                        let mut b2 = b1.clone();
                        let mut b3 = b1.clone();
                        match w {
                            16 => {
                                weight_h264_pixels16_scalar(&mut b2, stride, h, d, weight, offset);
                                weight_h264_pixels16(&mut b3, stride, h, d, weight, offset);
                            }
                            8 => {
                                weight_h264_pixels8_scalar(&mut b2, stride, h, d, weight, offset);
                                weight_h264_pixels8(&mut b3, stride, h, d, weight, offset);
                            }
                            4 => {
                                weight_h264_pixels4_scalar(&mut b2, stride, h, d, weight, offset);
                                weight_h264_pixels4(&mut b3, stride, h, d, weight, offset);
                            }
                            _ => {
                                weight_h264_pixels2_scalar(&mut b2, stride, h, d, weight, offset);
                                weight_h264_pixels2(&mut b3, stride, h, d, weight, offset);
                            }
                        }
                        assert_eq!(b2, b3, "weight w={w} h={h} d={d} wt={weight} off={offset}");

                        let wd = params[(lcg_next(&mut state) % 10) as usize];
                        let ws = params[(lcg_next(&mut state) % 10) as usize];
                        let mut s1 = vec![0u8; len];
                        fill_u8(&mut s1, &mut state);
                        let mut d1 = b1.clone();
                        let mut d2 = b1.clone();
                        match w {
                            16 => {
                                biweight_h264_pixels16_scalar(&mut d1, &s1, stride, h, d, wd, ws, offset);
                                biweight_h264_pixels16(&mut d2, &s1, stride, h, d, wd, ws, offset);
                            }
                            8 => {
                                biweight_h264_pixels8_scalar(&mut d1, &s1, stride, h, d, wd, ws, offset);
                                biweight_h264_pixels8(&mut d2, &s1, stride, h, d, wd, ws, offset);
                            }
                            4 => {
                                biweight_h264_pixels4_scalar(&mut d1, &s1, stride, h, d, wd, ws, offset);
                                biweight_h264_pixels4(&mut d2, &s1, stride, h, d, wd, ws, offset);
                            }
                            _ => {
                                biweight_h264_pixels2_scalar(&mut d1, &s1, stride, h, d, wd, ws, offset);
                                biweight_h264_pixels2(&mut d2, &s1, stride, h, d, wd, ws, offset);
                            }
                        }
                        assert_eq!(d1, d2, "biweight w={w} h={h} d={d} wd={wd} ws={ws}");
                    }
                }
            }
        }
    }
}
