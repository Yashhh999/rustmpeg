//! VC3/DNxHD encoder DSP from `libavcodec/x86/dnxhdenc.asm` (release/9.1)
//! and the C reference `libavcodec/dnxhdenc.c`.
//!
//! ## Upstream SIMD
//!
//! The whole of `dnxhdenc.asm` is a single kernel, registered by
//! `ff_dnxhdenc_init_x86` (`libavcodec/x86/dnxhdenc_init.c`) only when
//! `EXTERNAL_SSE2(av_get_cpu_flags())` **and** the profile's `bit_depth == 8`:
//!
//! - `ff_get_pixels_8x4_sym_sse2` ← [`get_pixels_8x4_sym_sse2`]: load four
//!   8-byte rows, zero-extend each to eight `i16` (`movq` + `punpcklbw`
//!   against zero) and store the symmetric 8x8 block
//!   `[r0, r1, r2, r3, r3, r2, r1, r0]`.  The C reference is
//!   `dnxhd_8bit_get_pixels_8x4_sym` ([`get_pixels_8x4_sym_scalar`]).
//!
//! The encoder uses the symmetric block for the bottom field of 1080-line
//! interlaced frames (`dnxhd_get_blocks`: `mb_y + 1 == mb_height &&
//! height == 1080 && interlaced`), where only four of the eight block rows
//! are real and VC-3 mirrors them.
//!
//! ## C-only kernels (no upstream SIMD)
//!
//! Ported from `dnxhdenc.c` for completeness; the SSE2/AVX2 versions here
//! are new bit-exact extensions, not upstream translations:
//!
//! - `dnxhd_10bit_get_pixels_8x4_sym` ← [`get_pixels_8x4_sym_10bit_scalar`]:
//!   the same symmetric block for 10-bit planes.  Upstream types `pixels`
//!   as `const uint8_t *` but it points at 16-bit samples, so each row is a
//!   raw 16-byte `memcpy` (native-endian, no byte swap).
//! - `dnxhd_ssd_block` ← [`dnxhd_ssd_block_scalar`]: sum of squared
//!   differences of two `i16` blocks, accumulated in C `int` (wrapping).
//!   The difference is computed in `int` (range -65535..=65535), so the
//!   SIMD paths sign-extend to 32 bits *before* subtracting; a 16-bit
//!   `psubw` would wrap for `|d| > 32767` and diverge from C.
//!
//! ## Slice contract
//!
//! `block` holds exactly [`BLOCK_LEN`] (64) `i16`.  `pixels` is the plane
//! buffer and `src` the byte offset of the first source row; the four rows
//! sit at `src + i * line_size` for `i` in `0..4`.  `line_size` is the C
//! `ptrdiff_t` (signed - negative strides are supported, like the C
//! reference).  Every path is bit-exact with the C reference and uses
//! unaligned loads/stores only (the asm `mova` stores become `storeu`;
//! results are identical and arbitrary block pointers cannot fault).
//!
//! Out of scope (encoder bookkeeping, not DSP): the VLC/bitstream writers,
//! `dnxhd_10bit_dct_quantize*` (needs the FDCT + quantization matrices),
//! `dnxhd_unquantize_c` (needs the permutated scan + CID weight tables),
//! rate control and the radix sort.

use crate::dispatch::{has_avx2, has_sse2};

/// Number of `i16` coefficients in one DCT block (`8 * sizeof(*block)`).
pub const BLOCK_LEN: usize = 64;

/// Number of real source rows loaded by the symmetric 8x4 block; the other
/// four block rows mirror them (`dnxhd_get_blocks` 1080p interlaced path).
pub const SYM_ROWS: usize = 4;

/// Bytes per source row of the 8-bit symmetric block (8 samples).
pub const SYM_ROW_BYTES_8: usize = 8;

/// Bytes per source row of the 10-bit symmetric block (8 x `u16`).
pub const SYM_ROW_BYTES_10: usize = 16;

// ---------------------------------------------------------------- validation

/// Lowest/highest byte offset touched by the four source rows
/// (inclusive `lo`, exclusive `hi`).  Saturating, so absurd strides can
/// never wrap the range check.
#[inline]
fn sym_row_range(src: usize, line_size: isize, row_bytes: usize) -> (i64, i64) {
    let s = src as i64;
    let ls = line_size as i64;
    let rb = i64::try_from(row_bytes).unwrap_or(i64::MAX);
    let mut lo = s;
    let mut hi = s.saturating_add(rb);
    for i in 1..SYM_ROWS {
        let r = s.saturating_add((i as i64).saturating_mul(ls));
        lo = lo.min(r);
        hi = hi.max(r.saturating_add(rb));
    }
    (lo, hi)
}

/// Check that the four source rows lie inside `pixels` and `block` is a
/// full DCT block.
fn validate_sym(
    block_len: usize,
    pixels_len: usize,
    src: usize,
    line_size: isize,
    row_bytes: usize,
) {
    assert_eq!(
        block_len, BLOCK_LEN,
        "dnxhd get_pixels_8x4_sym: block must hold {BLOCK_LEN} i16"
    );
    let (lo, hi) = sym_row_range(src, line_size, row_bytes);
    assert!(
        lo >= 0,
        "dnxhd get_pixels_8x4_sym: access below buffer (offset {lo})"
    );
    assert!(
        hi <= pixels_len as i64,
        "dnxhd get_pixels_8x4_sym: access past buffer (offset {hi}, len {pixels_len})"
    );
}

/// `p + off` for a possibly negative byte offset, without the
/// `usize`-as-`isize` cast that `clippy::ptr_offset_with_cast` flags on
/// `wrapping_offset`.  The caller has validated the result is in bounds.
#[cfg(target_arch = "x86_64")]
#[inline]
fn ptr_at(p: *const u8, off: isize) -> *const u8 {
    let abs = off.unsigned_abs();
    if off.is_negative() {
        p.wrapping_sub(abs)
    } else {
        p.wrapping_add(abs)
    }
}

// ---------------------------------------------------------------- scalar (8-bit)

/// `dnxhd_8bit_get_pixels_8x4_sym` (libavcodec/dnxhdenc.c): literal
/// transcription.  Four rows of eight bytes are zero-extended into `i16`
/// and the block is completed by four `memcpy`s mirroring rows 3, 2, 1, 0
/// into rows 4, 5, 6, 7.
#[inline]
pub fn get_pixels_8x4_sym_scalar(
    block: &mut [i16],
    pixels: &[u8],
    src: usize,
    line_size: isize,
) {
    validate_sym(
        block.len(),
        pixels.len(),
        src,
        line_size,
        SYM_ROW_BYTES_8,
    );
    for i in 0..SYM_ROWS {
        let base = src as i64 + (i as i64) * (line_size as i64);
        for x in 0..8 {
            block[i * 8 + x] = pixels[(base + x as i64) as usize] as i16;
        }
    }
    // memcpy(block, block - 8, sizeof(*block) * 8) with block = row 4
    // (copy_within = memmove; the regions are disjoint, so identical).
    block.copy_within(24..32, 32);
    block.copy_within(16..24, 40);
    block.copy_within(8..16, 48);
    block.copy_within(0..8, 56);
}

// ---------------------------------------------------------------- scalar (10-bit)

/// `dnxhd_10bit_get_pixels_8x4_sym` (libavcodec/dnxhdenc.c): literal
/// transcription.  Each of the four source rows is an unaligned 16-byte
/// `memcpy` of eight `u16` samples (native-endian, no byte swap) written to
/// both mirror positions `i` and `7 - i`.
#[inline]
pub fn get_pixels_8x4_sym_10bit_scalar(
    block: &mut [i16],
    pixels: &[u8],
    src: usize,
    line_size: isize,
) {
    validate_sym(
        block.len(),
        pixels.len(),
        src,
        line_size,
        SYM_ROW_BYTES_10,
    );
    for i in 0..SYM_ROWS {
        let base = src as i64 + (i as i64) * (line_size as i64);
        for x in 0..8 {
            let lo = pixels[(base + 2 * x as i64) as usize];
            let hi = pixels[(base + 2 * x as i64 + 1) as usize];
            let v = i16::from_ne_bytes([lo, hi]);
            block[i * 8 + x] = v;
            block[(SYM_ROWS * 2 - 1 - i) * 8 + x] = v;
        }
    }
}

// ---------------------------------------------------------------- scalar (ssd)

/// `dnxhd_ssd_block` (libavcodec/dnxhdenc.c): literal transcription.
/// `score += (block[i] - qblock[i]) * (block[i] - qblock[i])` in C `int`
/// (wrapping two's-complement, like the scalar refs everywhere else in
/// this crate).
#[inline]
pub fn dnxhd_ssd_block_scalar(qblock: &[i16], block: &[i16]) -> i32 {
    debug_assert_eq!(qblock.len(), BLOCK_LEN);
    debug_assert_eq!(block.len(), BLOCK_LEN);
    let mut score = 0i32;
    for i in 0..BLOCK_LEN {
        let d = block[i] as i32 - qblock[i] as i32;
        score = score.wrapping_add(d.wrapping_mul(d));
    }
    score
}

// ---------------------------------------------------------------- dispatch (8-bit)

/// Runtime-dispatched 8-bit symmetric 8x4 block loader
/// (`ff_get_pixels_8x4_sym_sse2`).
///
/// AVX2 pairs the four zero-extended rows into 256-bit stores (a bit-exact
/// extension; upstream only ships SSE2), SSE2 is the literal asm translation,
/// and the scalar C reference handles CPUs without SSE2 (or when the
/// effective CPU flags - see [`crate::dispatch`] - mask it off, mirroring
/// `ff_dnxhdenc_init_x86`'s `EXTERNAL_SSE2` gate).
///
/// # Panics
///
/// Panics if `block` is not [`BLOCK_LEN`] `i16` or any of the four source
/// rows lies outside `pixels`.
#[inline]
pub fn get_pixels_8x4_sym(
    block: &mut [i16],
    pixels: &[u8],
    src: usize,
    line_size: isize,
) {
    validate_sym(
        block.len(),
        pixels.len(),
        src,
        line_size,
        SYM_ROW_BYTES_8,
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // validate_sym proved every row load is in bounds and block
            // holds 64 i16.
            unsafe { get_pixels_8x4_sym_avx2(block, pixels, src, line_size) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is baseline on x86-64 and has_sse2() honored the
            // force/mask overrides; validate_sym proved every row load is in
            // bounds and block holds 64 i16.
            unsafe { get_pixels_8x4_sym_sse2(block, pixels, src, line_size) };
            return;
        }
    }
    get_pixels_8x4_sym_scalar(block, pixels, src, line_size);
}

// ---------------------------------------------------------------- dispatch (10-bit)

/// Runtime-dispatched 10-bit symmetric 8x4 block loader
/// (`dnxhd_10bit_get_pixels_8x4_sym`; upstream has no SIMD for it, the
/// SSE2/AVX2 paths are bit-exact extensions).
///
/// # Panics
///
/// Panics if `block` is not [`BLOCK_LEN`] `i16` or any of the four source
/// rows lies outside `pixels`.
#[inline]
pub fn get_pixels_8x4_sym_10bit(
    block: &mut [i16],
    pixels: &[u8],
    src: usize,
    line_size: isize,
) {
    validate_sym(
        block.len(),
        pixels.len(),
        src,
        line_size,
        SYM_ROW_BYTES_10,
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: feature checks as in `get_pixels_8x4_sym`; validate_sym
            // proved every 16-byte row load is in bounds and block holds
            // 64 i16.
            unsafe { get_pixels_8x4_sym_10bit_avx2(block, pixels, src, line_size) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is baseline on x86-64 and has_sse2() honored the
            // force/mask overrides; validate_sym proved every row load is in
            // bounds and block holds 64 i16.
            unsafe { get_pixels_8x4_sym_10bit_sse2(block, pixels, src, line_size) };
            return;
        }
    }
    get_pixels_8x4_sym_10bit_scalar(block, pixels, src, line_size);
}

// ---------------------------------------------------------------- dispatch (ssd)

/// Runtime-dispatched `dnxhd_ssd_block`: AVX2 `pmulld`, SSE2 `pmuludq`
/// (both full 32-bit precision, bit-exact with the C `int` accumulation),
/// scalar fallback.
///
/// # Panics
///
/// Panics if either slice is not [`BLOCK_LEN`] `i16` (debug builds).
#[inline]
pub fn dnxhd_ssd_block(qblock: &[i16], block: &[i16]) -> i32 {
    debug_assert_eq!(qblock.len(), BLOCK_LEN);
    debug_assert_eq!(block.len(), BLOCK_LEN);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit; both
            // slices hold 64 i16 (debug_assert above, caller contract in
            // release).
            return unsafe { dnxhd_ssd_block_avx2(qblock, block) };
        }
        if has_sse2() {
            // SAFETY: SSE2 is baseline on x86-64 and has_sse2() honored the
            // force/mask overrides; both slices hold 64 i16.
            return unsafe { dnxhd_ssd_block_sse2(qblock, block) };
        }
    }
    dnxhd_ssd_block_scalar(qblock, block)
}

// ---------------------------------------------------------------- SSE2 (8-bit)

/// `ff_get_pixels_8x4_sym_sse2` (libavcodec/x86/dnxhdenc.asm): literal
/// translation of the whole asm kernel (the file's only function).
///
/// asm → intrinsics:
/// - `pxor m4, m4` → `_mm_setzero_si128()`
/// - `movq m0, [pixelsq]` → `_mm_loadl_epi64` (zeroes the upper 64 bits)
/// - `punpcklbw m0, m4` → `_mm_unpacklo_epi8(v, zero)`
/// - `mova [blockq+16*k], mX` → `_mm_storeu_si128` (unaligned; identical
///   results, no alignment fault on arbitrary block pointers)
///
/// # Safety
///
/// SSE2 must be available (the caller checks [`crate::dispatch::has_sse2`]
/// or `is_x86_feature_detected!("sse2")`).  `block` must hold exactly
/// [`BLOCK_LEN`] `i16`; the four 8-byte rows at `src + i * line_size`
/// (`i` in `0..4`) must be readable inside `pixels` (negative
/// `line_size` is honored, like the C `ptrdiff_t`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn get_pixels_8x4_sym_sse2(
    block: &mut [i16],
    pixels: &[u8],
    src: usize,
    line_size: isize,
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(block.len(), BLOCK_LEN);
    // SAFETY: caller guarantees SSE2, that the four 8-byte rows at
    // src + i*line_size (i < 4) are readable and that block holds 64 i16.
    unsafe {
        let p = pixels.as_ptr();
        let b = block.as_mut_ptr();
        let ls = line_size;
        let zero = _mm_setzero_si128();
        let r0 = _mm_unpacklo_epi8(
            _mm_loadl_epi64(ptr_at(p, src as isize) as *const __m128i),
            zero,
        );
        let r1 = _mm_unpacklo_epi8(
            _mm_loadl_epi64(ptr_at(p, src as isize + ls) as *const __m128i),
            zero,
        );
        let r2 = _mm_unpacklo_epi8(
            _mm_loadl_epi64(ptr_at(p, src as isize + 2 * ls) as *const __m128i),
            zero,
        );
        let r3 = _mm_unpacklo_epi8(
            _mm_loadl_epi64(ptr_at(p, src as isize + 3 * ls) as *const __m128i),
            zero,
        );
        _mm_storeu_si128(b as *mut __m128i, r0);
        _mm_storeu_si128(b.add(8) as *mut __m128i, r1);
        _mm_storeu_si128(b.add(16) as *mut __m128i, r2);
        _mm_storeu_si128(b.add(24) as *mut __m128i, r3);
        _mm_storeu_si128(b.add(32) as *mut __m128i, r3);
        _mm_storeu_si128(b.add(40) as *mut __m128i, r2);
        _mm_storeu_si128(b.add(48) as *mut __m128i, r1);
        _mm_storeu_si128(b.add(56) as *mut __m128i, r0);
    }
}

// ---------------------------------------------------------------- SSE2 (10-bit)

/// `dnxhd_10bit_get_pixels_8x4_sym`, SSE2 extension (no upstream SIMD):
/// four unaligned 16-byte row loads (`movdqu`) stored raw to both mirror
/// positions - byte-identical to the C `memcpy`s.
///
/// # Safety
///
/// SSE2 must be available (the caller checks [`crate::dispatch::has_sse2`]
/// or `is_x86_feature_detected!("sse2")`).  `block` must hold exactly
/// [`BLOCK_LEN`] `i16`; the four 16-byte rows at `src + i * line_size`
/// (`i` in `0..4`) must be readable inside `pixels` (negative
/// `line_size` is honored, like the C `ptrdiff_t`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn get_pixels_8x4_sym_10bit_sse2(
    block: &mut [i16],
    pixels: &[u8],
    src: usize,
    line_size: isize,
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(block.len(), BLOCK_LEN);
    // SAFETY: caller guarantees SSE2, that the four 16-byte rows at
    // src + i*line_size (i < 4) are readable and that block holds 64 i16.
    unsafe {
        let p = pixels.as_ptr();
        let b = block.as_mut_ptr();
        let ls = line_size;
        let r0 = _mm_loadu_si128(ptr_at(p, src as isize) as *const __m128i);
        let r1 = _mm_loadu_si128(ptr_at(p, src as isize + ls) as *const __m128i);
        let r2 = _mm_loadu_si128(ptr_at(p, src as isize + 2 * ls) as *const __m128i);
        let r3 = _mm_loadu_si128(ptr_at(p, src as isize + 3 * ls) as *const __m128i);
        _mm_storeu_si128(b as *mut __m128i, r0);
        _mm_storeu_si128(b.add(8) as *mut __m128i, r1);
        _mm_storeu_si128(b.add(16) as *mut __m128i, r2);
        _mm_storeu_si128(b.add(24) as *mut __m128i, r3);
        _mm_storeu_si128(b.add(32) as *mut __m128i, r3);
        _mm_storeu_si128(b.add(40) as *mut __m128i, r2);
        _mm_storeu_si128(b.add(48) as *mut __m128i, r1);
        _mm_storeu_si128(b.add(56) as *mut __m128i, r0);
    }
}

// ---------------------------------------------------------------- SSE2 (ssd)

/// `d * d` per `i32` lane for `|d| <= 65535` (so every square fits `u32`),
/// SSE2 without `pmulld`: `|d|` via sign mask, then `pmuludq` on the even
/// and odd lanes and a re-interleave.  The low 32 bits are exact, matching
/// C's wrapping `int` multiply.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn ssd_square_sse2(d: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: the caller guarantees SSE2; the body is pure register
    // operations (all safe intrinsics), no memory access.
    let sign = _mm_srai_epi32::<31>(d);
    let abs_d = _mm_sub_epi32(_mm_xor_si128(d, sign), sign); // |d|
    let even = _mm_mul_epu32(abs_d, abs_d); // [a0^2, 0, a2^2, 0]
    let odd_src = _mm_srli_epi64::<32>(abs_d); // [a1, 0, a3, 0]
    let odd = _mm_mul_epu32(odd_src, odd_src); // [a1^2, 0, a3^2, 0]
    let lo = _mm_unpacklo_epi32(even, odd); // [a0^2, a1^2, 0, 0]
    let hi = _mm_unpackhi_epi32(even, odd); // [a2^2, a3^2, 0, 0]
    _mm_unpacklo_epi64(lo, hi) // [a0^2, a1^2, a2^2, a3^2]
}

/// `dnxhd_ssd_block`, SSE2 extension (no upstream SIMD).  Both blocks are
/// sign-extended to `i32` *before* the subtraction so the full
/// `-65535..=65535` difference range is exact (a 16-bit `psubw` would wrap
/// for `|d| > 32767` and diverge from C); squares and the accumulator wrap
/// in 32 bits exactly like the C `int` arithmetic.
///
/// # Safety
///
/// SSE2 must be available (the caller checks [`crate::dispatch::has_sse2`]
/// or `is_x86_feature_detected!("sse2")`).  Both slices must hold exactly
/// [`BLOCK_LEN`] `i16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn dnxhd_ssd_block_sse2(qblock: &[i16], block: &[i16]) -> i32 {
    use core::arch::x86_64::*;
    debug_assert_eq!(qblock.len(), BLOCK_LEN);
    debug_assert_eq!(block.len(), BLOCK_LEN);
    // SAFETY: caller guarantees SSE2 and two 64-i16 blocks.
    unsafe {
        let q = qblock.as_ptr();
        let b = block.as_ptr();
        let mut acc = _mm_setzero_si128();
        let mut i = 0usize;
        while i < BLOCK_LEN {
            let qv = _mm_loadu_si128(q.add(i) as *const __m128i);
            let bv = _mm_loadu_si128(b.add(i) as *const __m128i);
            // punpck with self + psrad 16: sign-extend 8 x i16 -> 8 x i32.
            let q0 = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(qv, qv));
            let q1 = _mm_srai_epi32::<16>(_mm_unpackhi_epi16(qv, qv));
            let b0 = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(bv, bv));
            let b1 = _mm_srai_epi32::<16>(_mm_unpackhi_epi16(bv, bv));
            let d0 = _mm_sub_epi32(b0, q0);
            let d1 = _mm_sub_epi32(b1, q1);
            acc = _mm_add_epi32(acc, ssd_square_sse2(d0));
            acc = _mm_add_epi32(acc, ssd_square_sse2(d1));
            i += 8;
        }
        // Horizontal sum of the four wrapping i32 lanes.
        let s = _mm_add_epi32(acc, _mm_shuffle_epi32::<0x4E>(acc));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
        _mm_cvtsi128_si32(s)
    }
}

// ---------------------------------------------------------------- AVX2 (8-bit)

/// `ff_get_pixels_8x4_sym_sse2`, AVX2 extension (no upstream AVX2 for
/// dnxhdenc): the four rows are zero-extended exactly like the SSE2 kernel
/// (`movq` + `punpcklbw`), then paired into 256-bit stores
/// `[r0|r1]`, `[r2|r3]`, `[r3|r2]`, `[r1|r0]`, halving the store count.
/// Bit-identical to the SSE2 path.
///
/// # Safety
///
/// AVX2 must be available (the caller checks
/// [`crate::dispatch::has_avx2`] and `is_x86_feature_detected!("avx2")`).
/// `block` must hold exactly [`BLOCK_LEN`] `i16`; the four 8-byte rows at
/// `src + i * line_size` (`i` in `0..4`) must be readable inside `pixels`
/// (negative `line_size` is honored, like the C `ptrdiff_t`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn get_pixels_8x4_sym_avx2(
    block: &mut [i16],
    pixels: &[u8],
    src: usize,
    line_size: isize,
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(block.len(), BLOCK_LEN);
    // SAFETY: caller guarantees AVX2, that the four 8-byte rows at
    // src + i*line_size (i < 4) are readable and that block holds 64 i16.
    unsafe {
        let p = pixels.as_ptr();
        let b = block.as_mut_ptr();
        let ls = line_size;
        let zero = _mm_setzero_si128();
        let r0 = _mm_unpacklo_epi8(
            _mm_loadl_epi64(ptr_at(p, src as isize) as *const __m128i),
            zero,
        );
        let r1 = _mm_unpacklo_epi8(
            _mm_loadl_epi64(ptr_at(p, src as isize + ls) as *const __m128i),
            zero,
        );
        let r2 = _mm_unpacklo_epi8(
            _mm_loadl_epi64(ptr_at(p, src as isize + 2 * ls) as *const __m128i),
            zero,
        );
        let r3 = _mm_unpacklo_epi8(
            _mm_loadl_epi64(ptr_at(p, src as isize + 3 * ls) as *const __m128i),
            zero,
        );
        _mm256_storeu_si256(b as *mut __m256i, _mm256_set_m128i(r1, r0));
        _mm256_storeu_si256(b.add(16) as *mut __m256i, _mm256_set_m128i(r3, r2));
        _mm256_storeu_si256(b.add(32) as *mut __m256i, _mm256_set_m128i(r2, r3));
        _mm256_storeu_si256(b.add(48) as *mut __m256i, _mm256_set_m128i(r0, r1));
    }
}

// ---------------------------------------------------------------- AVX2 (10-bit)

/// `dnxhd_10bit_get_pixels_8x4_sym`, AVX2 extension (no upstream SIMD):
/// four unaligned 16-byte row loads paired into 256-bit stores
/// `[r0|r1]`, `[r2|r3]`, `[r3|r2]`, `[r1|r0]` - byte-identical to the C
/// `memcpy`s and to the SSE2 path.
///
/// # Safety
///
/// AVX2 must be available (the caller checks
/// [`crate::dispatch::has_avx2`] and `is_x86_feature_detected!("avx2")`).
/// `block` must hold exactly [`BLOCK_LEN`] `i16`; the four 16-byte rows at
/// `src + i * line_size` (`i` in `0..4`) must be readable inside `pixels`
/// (negative `line_size` is honored, like the C `ptrdiff_t`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn get_pixels_8x4_sym_10bit_avx2(
    block: &mut [i16],
    pixels: &[u8],
    src: usize,
    line_size: isize,
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(block.len(), BLOCK_LEN);
    // SAFETY: caller guarantees AVX2, that the four 16-byte rows at
    // src + i*line_size (i < 4) are readable and that block holds 64 i16.
    unsafe {
        let p = pixels.as_ptr();
        let b = block.as_mut_ptr();
        let ls = line_size;
        let r0 = _mm_loadu_si128(ptr_at(p, src as isize) as *const __m128i);
        let r1 = _mm_loadu_si128(ptr_at(p, src as isize + ls) as *const __m128i);
        let r2 = _mm_loadu_si128(ptr_at(p, src as isize + 2 * ls) as *const __m128i);
        let r3 = _mm_loadu_si128(ptr_at(p, src as isize + 3 * ls) as *const __m128i);
        _mm256_storeu_si256(b as *mut __m256i, _mm256_set_m128i(r1, r0));
        _mm256_storeu_si256(b.add(16) as *mut __m256i, _mm256_set_m128i(r3, r2));
        _mm256_storeu_si256(b.add(32) as *mut __m256i, _mm256_set_m128i(r2, r3));
        _mm256_storeu_si256(b.add(48) as *mut __m256i, _mm256_set_m128i(r0, r1));
    }
}

// ---------------------------------------------------------------- AVX2 (ssd)

/// `dnxhd_ssd_block`, AVX2 extension (no upstream SIMD): sign-extend to
/// `i32`, `vpsubd`, `vpmulld` (low 32 bits, wrapping like C `int`) and a
/// wrapping horizontal sum.  Bit-exact with the C reference for the whole
/// `i16` input range.
///
/// # Safety
///
/// AVX2 must be available (the caller checks
/// [`crate::dispatch::has_avx2`] and `is_x86_feature_detected!("avx2")`).
/// Both slices must hold exactly [`BLOCK_LEN`] `i16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dnxhd_ssd_block_avx2(qblock: &[i16], block: &[i16]) -> i32 {
    use core::arch::x86_64::*;
    debug_assert_eq!(qblock.len(), BLOCK_LEN);
    debug_assert_eq!(block.len(), BLOCK_LEN);
    // SAFETY: caller guarantees AVX2 and two 64-i16 blocks.
    unsafe {
        let q = qblock.as_ptr();
        let b = block.as_ptr();
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < BLOCK_LEN {
            let qv = _mm256_loadu_si256(q.add(i) as *const __m256i);
            let bv = _mm256_loadu_si256(b.add(i) as *const __m256i);
            let q0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(qv));
            let q1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(qv));
            let b0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(bv));
            let b1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(bv));
            let d0 = _mm256_sub_epi32(b0, q0);
            let d1 = _mm256_sub_epi32(b1, q1);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(d0, d0));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(d1, d1));
            i += 16;
        }
        // Horizontal sum of the eight wrapping i32 lanes.
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
        _mm_cvtsi128_si32(s)
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }

    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = lcg_next(&mut s);
                (s >> 24) as u8
            })
            .collect()
    }

    fn i16_pattern(n: usize, seed: u32) -> Vec<i16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = lcg_next(&mut s);
                (s >> 16) as i16
            })
            .collect()
    }

    /// Hand-computed 8-bit known-answer vector: rows 0..7, 8..15, 16..23,
    /// 24..31 mirrored into the symmetric block.
    #[test]
    fn known_answer_8bit() {
        let mut pixels = [0u8; 3 * 8 + 8];
        for (i, p) in pixels.iter_mut().enumerate() {
            *p = i as u8;
        }
        let mut block = [0i16; BLOCK_LEN];
        get_pixels_8x4_sym_scalar(&mut block, &pixels, 0, 8);
        for r in 0..8 {
            let src_row = if r < 4 { r } else { 7 - r };
            for x in 0..8 {
                assert_eq!(
                    block[r * 8 + x],
                    (src_row * 8 + x) as i16,
                    "r={r} x={x}"
                );
            }
        }
    }

    /// Hand-computed 10-bit known-answer vector (raw u16 little-endian).
    #[test]
    fn known_answer_10bit() {
        let rows: [[u16; 8]; 4] = [
            [0x0000, 0x0001, 0x0002, 0x0003, 0x0004, 0x0005, 0x0006, 0x0007],
            [0x0100, 0x0101, 0x0102, 0x0103, 0x0104, 0x0105, 0x0106, 0x0107],
            [0x03FF, 0x0400, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF, 0x1234, 0xABCD],
            [0x0010, 0x0020, 0x0030, 0x0040, 0x0050, 0x0060, 0x0070, 0x0080],
        ];
        let mut pixels = vec![0u8; 3 * 32 + 16];
        for r in 0..4 {
            for x in 0..8 {
                let v = rows[r][x].to_ne_bytes();
                pixels[r * 32 + 2 * x] = v[0];
                pixels[r * 32 + 2 * x + 1] = v[1];
            }
        }
        let mut block = [0i16; BLOCK_LEN];
        get_pixels_8x4_sym_10bit_scalar(&mut block, &pixels, 0, 32);
        for r in 0..8 {
            let src_row = if r < 4 { r } else { 7 - r };
            for x in 0..8 {
                assert_eq!(
                    block[r * 8 + x],
                    rows[src_row][x] as i16,
                    "r={r} x={x}"
                );
            }
        }
    }

    /// Big enough for every stride below with `BASE` in the middle; the
    /// base offset keeps negative strides inside the buffer.
    const UNIT_BUF: usize = 4096;
    const UNIT_BASE: usize = 2048;

    #[test]
    fn scalar_sse2_avx2_dispatch_agree() {
        let strides = [8isize, 16, 24, 32, 64, -8, -16, -32, 0];
        let mut seed = 0x1234_5678u32;
        for &stride in &strides {
            for off in 0..16usize {
                seed = seed.wrapping_add(1);
                let pixels = pattern(UNIT_BUF, seed);
                let src = UNIT_BASE + off;
                let mut a = [0i16; BLOCK_LEN];
                let mut b = [0i16; BLOCK_LEN];
                let mut c = [0i16; BLOCK_LEN];
                let mut d = [0i16; BLOCK_LEN];
                get_pixels_8x4_sym_scalar(&mut a, &pixels, src, stride);
                get_pixels_8x4_sym(&mut b, &pixels, src, stride);
                assert_eq!(a, b, "dispatch 8bit stride={stride} off={off}");
                #[cfg(target_arch = "x86_64")]
                {
                    if has_sse2() {
                        // SAFETY: SSE2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_sse2(&mut c, &pixels, src, stride) };
                        assert_eq!(a, c, "sse2 8bit stride={stride} off={off}");
                    }
                    if has_avx2() && std::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_avx2(&mut d, &pixels, src, stride) };
                        assert_eq!(a, d, "avx2 8bit stride={stride} off={off}");
                    }
                }
            }
        }
    }

    #[test]
    fn scalar_sse2_avx2_dispatch_agree_10bit() {
        let strides = [16isize, 32, 48, 64, -16, -32, 0];
        let mut seed = 0x9ABC_DEF0u32;
        for &stride in &strides {
            for off in 0..16usize {
                seed = seed.wrapping_add(1);
                let pixels = pattern(UNIT_BUF, seed);
                let src = UNIT_BASE + off;
                let mut a = [0i16; BLOCK_LEN];
                let mut b = [0i16; BLOCK_LEN];
                let mut c = [0i16; BLOCK_LEN];
                let mut d = [0i16; BLOCK_LEN];
                get_pixels_8x4_sym_10bit_scalar(&mut a, &pixels, src, stride);
                get_pixels_8x4_sym_10bit(&mut b, &pixels, src, stride);
                assert_eq!(a, b, "dispatch 10bit stride={stride} off={off}");
                #[cfg(target_arch = "x86_64")]
                {
                    if has_sse2() {
                        // SAFETY: SSE2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_10bit_sse2(&mut c, &pixels, src, stride) };
                        assert_eq!(a, c, "sse2 10bit stride={stride} off={off}");
                    }
                    if has_avx2() && std::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_10bit_avx2(&mut d, &pixels, src, stride) };
                        assert_eq!(a, d, "avx2 10bit stride={stride} off={off}");
                    }
                }
            }
        }
    }

    #[test]
    fn ssd_block_basic_and_extremes() {
        let q = [0i16; BLOCK_LEN];
        let b = [1i16; BLOCK_LEN];
        assert_eq!(dnxhd_ssd_block_scalar(&q, &b), 64);
        // The i16-wrap trap: d = 32767 - (-32768) = 65535, d^2 = 4294836225.
        let mut q = [0i16; BLOCK_LEN];
        let mut b = [0i16; BLOCK_LEN];
        q[0] = -32768;
        b[0] = 32767;
        assert_eq!(dnxhd_ssd_block_scalar(&q, &b), 4294836225u32 as i32);
        // 64 such lanes: 64 * 4294836225 wraps in i32.
        for i in 0..BLOCK_LEN {
            q[i] = -32768;
            b[i] = 32767;
        }
        let mut want = 0i32;
        for _ in 0..BLOCK_LEN {
            want = want.wrapping_add(65535i32.wrapping_mul(65535i32));
        }
        assert_eq!(dnxhd_ssd_block_scalar(&q, &b), want);
    }

    #[test]
    fn ssd_block_simd_agrees() {
        let mut seed = 0xDEAD_BEEFu32;
        for _ in 0..256 {
            let q = i16_pattern(BLOCK_LEN, seed);
            let b = i16_pattern(BLOCK_LEN, seed ^ 0x55AA_55AA);
            seed = seed.wrapping_add(0x9E37_79B9);
            let want = dnxhd_ssd_block_scalar(&q, &b);
            assert_eq!(dnxhd_ssd_block(&q, &b), want, "dispatch");
            #[cfg(target_arch = "x86_64")]
            {
                if has_sse2() {
                    // SAFETY: SSE2 available; slices are 64 i16.
                    unsafe {
                        assert_eq!(dnxhd_ssd_block_sse2(&q, &b), want, "sse2");
                    }
                }
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 available; slices are 64 i16.
                    unsafe {
                        assert_eq!(dnxhd_ssd_block_avx2(&q, &b), want, "avx2");
                    }
                }
            }
        }
        // Extreme lanes at every position (the psubw-wrap trap).
        for i in 0..BLOCK_LEN {
            let mut q = [0i16; BLOCK_LEN];
            let mut b = [0i16; BLOCK_LEN];
            q[i] = -32768;
            b[i] = 32767;
            let want = dnxhd_ssd_block_scalar(&q, &b);
            assert_eq!(dnxhd_ssd_block(&q, &b), want, "dispatch lane {i}");
            #[cfg(target_arch = "x86_64")]
            {
                if has_sse2() {
                    // SAFETY: SSE2 available; slices are 64 i16.
                    unsafe {
                        assert_eq!(dnxhd_ssd_block_sse2(&q, &b), want, "sse2 lane {i}");
                    }
                }
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 available; slices are 64 i16.
                    unsafe {
                        assert_eq!(dnxhd_ssd_block_avx2(&q, &b), want, "avx2 lane {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn canary_and_mirror() {
        const CANARY: u8 = 0xA5;
        let stride = 32isize;
        let mut base = vec![CANARY; 3 * 32 + 16];
        let mut st = 0xCAFE_BABEu32;
        for v in base.iter_mut() {
            *v = (lcg_next(&mut st) >> 24) as u8;
        }
        let snapshot = base.clone();
        let mut block = [0i16; BLOCK_LEN];
        get_pixels_8x4_sym(&mut block, &base, 4, stride);
        // Mirror symmetry: block row r == block row 7-r.
        for r in 0..4 {
            assert_eq!(&block[r * 8..r * 8 + 8], &block[(7 - r) * 8..(7 - r) * 8 + 8]);
        }
        // Source untouched (the kernels only read it).
        assert_eq!(base, snapshot, "source modified");
        // Block canary: only the first 64 i16 of a larger buffer are written.
        let mut big = [0x1234i16; BLOCK_LEN + 8];
        let (head, tail) = big.split_at_mut(BLOCK_LEN);
        get_pixels_8x4_sym(head, &base, 4, stride);
        assert!(tail.iter().all(|&v| v == 0x1234), "block canary clobbered");
    }

    // NOTE: the force/mask dispatch-fallback test lives in
    // `tests/oracle_simd_dnxhdenc.rs` (a separate test binary).  Mutating the
    // global CPU flags from this lib-test binary would race with
    // `dispatch::dispatch_respects_mask`, which asserts specific flag states.
}
