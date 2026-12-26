//! V210 encoder SIMD pack kernels.
//!
//! Clean-room port of FFmpeg release/9.1:
//!
//! * `libavcodec/x86/v210enc.asm` — `v210_planar_pack_10` (SSSE3 / AVX2)
//!   and `v210_planar_pack_8` (SSSE3 / AVX / AVX2; the AVX512 / AVX512ICL
//!   variants are out of scope, see below).
//! * `libavcodec/v210enc.c` + `libavcodec/v210_template.c` +
//!   `libavcodec/v210enc_init.h` — the C reference: `v210_planar_pack_10_c`,
//!   `v210_planar_pack_8_c`, the `v210_enc_10` / `v210_enc_8` row drivers
//!   and `ff_v210enc_init` / `ff_v210enc_init_x86` (runtime dispatch and
//!   sample factors).
//!
//! # Sample layout
//!
//! Each little-endian 32-bit word holds three samples at bits 0-9, 10-19
//! and 20-29.  Six 4:2:2 pixels (6 Y + 3 U + 3 V) occupy four words:
//!
//! ```text
//! w0 = u0 | y0<<10 | v0<<20     w1 = y1 | u1<<10 | y2<<20
//! w2 = v1 | y3<<10 | u2<<20     w3 = y4 | v2<<10 | y5<<20
//! ```
//!
//! which is exactly what `WRITE_PIXELS(u,y,v) WRITE_PIXELS(y,u,y)
//! WRITE_PIXELS(v,y,u) WRITE_PIXELS(y,v,y)` produces.  The 8-bit path
//! shifts the same layout by 2 / 12 / 22 bits (`10-depth`, `20-depth`,
//! `30-depth` with `depth = 8`).
//!
//! # The CLIP trap (studio range, not full range)
//!
//! `CLIP(v, depth)` is `av_clip(v, 1<<(depth-8), (1<<depth)-(1<<(depth-8))-1)`:
//!
//! * 10-bit: `[4, 1019]` (`v210_enc_min_10 = pw_4`,
//!   `v210_enc_max_10 = 0x3fb`), **not** `[0, 1023]`.
//! * 8-bit: `[1, 254]` (`v210_enc_min_8 = pb_1`,
//!   `v210_enc_max_8 = pb_FE`), **not** `[0, 255]`.
//!
//! The scalar reference uses `av_clip` on the zero-extended `uint16_t` /
//! `uint8_t`, i.e. an **unsigned** clamp.  The asm's `CLIPUB`
//! (`pmaxub`/`pminub`) is unsigned too, but its `CLIPW`
//! (`pmaxsw`/`pminsw`) is **signed**: for 10-bit inputs with the high bit
//! set (`> 32767`) the asm clamps to the studio minimum while the C
//! clamps to the studio maximum.  Valid YUV422P10 input is `0..=1023`,
//! where both agree; this port matches the **C reference bit-exactly for
//! the full `u16` domain** (the differential oracle), so the 10-bit SIMD
//! kernels clamp unsigned: AVX2 uses `pmaxuw`/`pminuw`, SSSE3 uses the
//! `0x8000`-XOR order-preserving sign flip around the signed
//! `pmaxsw`/`pminsw`.  This is a deliberate, documented deviation from
//! the asm's signed `CLIPW` (which is only equivalent for in-range
//! input).
//!
//! # Kernels
//!
//! | C reference | x86 asm | Rust port |
//! |---|---|---|
//! | `v210_planar_pack_10_c` | `ff_v210_planar_pack_10_ssse3` | [`v210_planar_pack_10_ssse3`] |
//! | | `ff_v210_planar_pack_10_avx2` | [`v210_planar_pack_10_avx2`] |
//! | `v210_planar_pack_8_c` | `ff_v210_planar_pack_8_ssse3` | [`v210_planar_pack_8_ssse3`] |
//! | | `ff_v210_planar_pack_8_avx` | (identical to SSSE3, VEX encoding only) |
//! | | `ff_v210_planar_pack_8_avx2` | [`v210_planar_pack_8_avx2`] |
//! | `v210_enc_10` / `v210_enc_8` | (row driver, scalar C) | [`v210_enc_10`] / [`v210_enc_8`] |
//! | `ff_v210enc_init_x86` | | [`v210_planar_pack_10`] / [`v210_planar_pack_8`] / [`v210_sample_factor_10`] |
//!
//! ## Out of scope (documented limits)
//!
//! * **AVX512 / AVX512ICL** (`v210_planar_pack_10_new`,
//!   `v210_planar_pack_8_new` with `avx512icl`): not ported.  Upstream
//!   selects them for `AV_CPU_FLAG_AVX512` / `AVX512ICL` and uses
//!   `sample_factor = 2` / `4`; this port never selects them and falls
//!   back to the AVX2 kernel (which is bit-exact).  The AVX512ICL
//!   `sample_factor = 4` is therefore not reproducible here.
//! * **AVX 8-bit** (`INIT_XMM avx`): the macro body is identical to the
//!   SSSE3 one (only VEX encoding differs), so one kernel serves both.
//! * The asm kernels **over-read / over-write whole vectors** (they rely
//!   on FFmpeg's `linesize` padding).  This port instead processes only
//!   full C blocks (`width/6` for 10-bit, `width/12` for 8-bit, exactly
//!   like the C reference) and finishes the last block(s) that would
//!   over-read with the scalar C block writer.  The output bytes are
//!   bit-identical to the C reference for **every** width, no padding is
//!   required, and no write ever leaves `[0, floor(width/block)*block)`
//!   pixels / bytes.
//!
//! # Runtime dispatch (mirrors `ff_v210enc_init_x86`)
//!
//! * generic `ff_v210enc_init`: `pack_line_8 = pack_8_c`,
//!   `pack_line_10 = pack_10_c`, `sample_factor_8 = 2`,
//!   `sample_factor_10 = 1`.
//! * `SSSE3`: both pack lines -> SSSE3 kernels (sample factors unchanged).
//! * `AVX`: `pack_line_8` -> AVX (≡ SSSE3).
//! * `AVX2`: both pack lines -> AVX2 kernels, `sample_factor_8 = 2`,
//!   `sample_factor_10 = 2`.
//! * `AVX512` / `AVX512ICL`: not ported (see above).
//!
//! The dispatch honors `rustmpeg_util::cpu` force/mask overrides (see
//! [`crate::dispatch`]), mirroring `av_force_cpu_flags` /
//! `av_set_cpu_flags_mask`.
//!
//! # Safety
//!
//! All SIMD kernels use unaligned loads/stores only (`movu` semantics),
//! so arbitrary frame pointers are safe.  `unsafe` is confined to the
//! `#[target_feature]` kernels and each block carries a `// SAFETY:` note.

// Lints inherent to a literal transcription of the C API (11-argument row
// drivers, long function-pointer types) and to `std::arch` intrinsics
// (wildcard imports, pointer casts to `__m128i`/`__m256i`, widening
// casts).  The same allowances appear in the sibling SIMD modules.
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::too_many_lines,
    clippy::wildcard_imports,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_ptr_alignment,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::must_use_candidate,
    clippy::missing_const_for_fn,
    clippy::unnecessary_wraps,
    clippy::items_after_statements,
    clippy::needless_pass_by_value,
    clippy::return_self_not_must_use,
    clippy::struct_excessive_bools,
    clippy::implicit_hasher,
    clippy::default_trait_access,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::unreadable_literal,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::single_element_loop
)]

use crate::dispatch::{has_avx2, has_ssse3};

/// Pack-line function pointer type (10-bit), mirroring
/// `V210EncContext::pack_line_10`.
type Pack10Fn = fn(&[u16], &[u16], &[u16], &mut [u8], usize);
/// Pack-line function pointer type (8-bit), mirroring
/// `V210EncContext::pack_line_8`.
type Pack8Fn = fn(&[u8], &[u8], &[u8], &mut [u8], usize);

// ---------------------------------------------------------------- constants

/// `v210_enc_min_10` (`pw_4`): 10-bit studio-range lower clip.
pub const MIN_10: u16 = 4;
/// `v210_enc_max_10` (`0x3fb` = 1019): 10-bit studio-range upper clip.
pub const MAX_10: u16 = 0x3FB;
/// `v210_enc_min_8` (`pb_1`): 8-bit studio-range lower clip.
pub const MIN_8: u8 = 1;
/// `v210_enc_max_8` (`pb_FE` = 254): 8-bit studio-range upper clip.
pub const MAX_8: u8 = 0xFE;

/// Pixels per 10-bit C block (one `WRITE_PIXELS` quadruple = 4 words).
pub const BLOCK_10: usize = 6;
/// Bytes written by one 10-bit C block.
pub const BLOCK_10_BYTES: usize = 16;
/// Pixels per 8-bit C block (two `WRITE_PIXELS` quadruples = 8 words).
pub const BLOCK_8: usize = 12;
/// Bytes written by one 8-bit C block.
pub const BLOCK_8_BYTES: usize = 32;

// 10-bit asm tables (the low 16 bytes of each `times 2` table).
const LUMA_MULT_10: [i16; 8] = [4, 1, 16, 4, 1, 16, 0, 0];
const LUMA_SHUF_10: [u8; 16] = [
    0xFF, 0, 1, 0xFF, 2, 3, 4, 5, 0xFF, 6, 7, 0xFF, 8, 9, 10, 11,
];
const CHROMA_MULT_10: [i16; 8] = [1, 4, 16, 0, 16, 1, 4, 0];
const CHROMA_SHUF_10: [u8; 16] = [
    0, 1, 8, 9, 0xFF, 2, 3, 0xFF, 10, 11, 4, 5, 0xFF, 12, 13, 0xFF,
];

// 8-bit asm tables.
const LUMA_MULT_8: [i16; 8] = [16, 4, 64, 16, 4, 64, 0, 0];
const LUMA_SHUF_8: [u8; 16] = [
    6, 0xFF, 7, 0xFF, 8, 0xFF, 9, 0xFF, 10, 0xFF, 11, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
];
const CHROMA_MULT_8: [i16; 8] = [4, 16, 64, 0, 64, 4, 16, 0];
const CHROMA_SHUF1_8: [u8; 16] = [
    0, 0xFF, 1, 0xFF, 2, 0xFF, 3, 0xFF, 8, 0xFF, 9, 0xFF, 10, 0xFF, 11, 0xFF,
];
const CHROMA_SHUF2_8: [u8; 16] = [
    3, 0xFF, 4, 0xFF, 5, 0xFF, 7, 0xFF, 11, 0xFF, 12, 0xFF, 13, 0xFF, 15, 0xFF,
];
// AVX2 8-bit tables (`v210enc_8_permd`, `v210enc_8_shufb`,
// `v210enc_8_mult`, `v210enc_8_mask`).
const PERMD_8: [i32; 8] = [0, 1, 4, 5, 1, 2, 5, 6];
const SHUFB_8: [u8; 32] = [
    0, 8, 1, 0xFF, 9, 2, 10, 0xFF, 3, 11, 4, 0xFF, 12, 5, 13, 0xFF, 2, 10, 3, 0xFF, 11, 4, 12, 0xFF,
    5, 13, 6, 0xFF, 14, 7, 15, 0xFF,
];
/// `v210enc_8_mult` (`db 4,0,64,0`) broadcast as a dword.
const MULT_8: i32 = 0x0040_0004;
/// `v210enc_8_mask` (`dd 255<<12`) broadcast as a dword.
const MASK_8: i32 = 255 << 12;

// ---------------------------------------------------------------- scalar helpers

/// `CLIP(v, 10)` = `av_clip(v, 4, 1019)`.
#[inline]
fn clip10(v: u16) -> u32 {
    u32::from(v.clamp(MIN_10, MAX_10))
}

/// `CLIP(v, 8)` = `av_clip(v, 1, 254)`.
#[inline]
fn clip8(v: u8) -> u32 {
    u32::from(v.clamp(MIN_8, MAX_8))
}

/// One `WRITE_PIXELS(a, b, c, depth)`: `CLIP(a)<<(10-depth) |
/// CLIP(b)<<(20-depth) | CLIP(c)<<(30-depth)` stored little-endian.
#[inline]
fn write_word(dst: &mut [u8], off: usize, a: u32, b: u32, c: u32, depth: u32) {
    let val = (a << (10 - depth)) | (b << (20 - depth)) | (c << (30 - depth));
    dst[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

/// One 10-bit C block: 6 pixels -> 4 words (16 bytes).
///
/// Literal unrolling of the four `WRITE_PIXELS` of
/// `v210_planar_pack_10_c`.
#[inline]
fn pack_10_block(y: &[u16], u: &[u16], v: &[u16], dst: &mut [u8], i: usize, d: usize) {
    let ui = i / 2;
    let vi = i / 2;
    // WRITE_PIXELS(u, y, v, 10)
    write_word(
        dst,
        d,
        clip10(u[ui]),
        clip10(y[i]),
        clip10(v[vi]),
        10,
    );
    // WRITE_PIXELS(y, u, y, 10)
    write_word(
        dst,
        d + 4,
        clip10(y[i + 1]),
        clip10(u[ui + 1]),
        clip10(y[i + 2]),
        10,
    );
    // WRITE_PIXELS(v, y, u, 10)
    write_word(
        dst,
        d + 8,
        clip10(v[vi + 1]),
        clip10(y[i + 3]),
        clip10(u[ui + 2]),
        10,
    );
    // WRITE_PIXELS(y, v, y, 10)
    write_word(
        dst,
        d + 12,
        clip10(y[i + 4]),
        clip10(v[vi + 2]),
        clip10(y[i + 5]),
        10,
    );
}

/// One 8-bit C block: 12 pixels -> 8 words (32 bytes).
///
/// Literal unrolling of the eight `WRITE_PIXELS` of
/// `v210_planar_pack_8_c`.
#[inline]
fn pack_8_block(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], i: usize, d: usize) {
    let ui = i / 2;
    let vi = i / 2;
    // WRITE_PIXELS(u, y, v, 8)
    write_word(dst, d, clip8(u[ui]), clip8(y[i]), clip8(v[vi]), 8);
    // WRITE_PIXELS(y, u, y, 8)
    write_word(
        dst,
        d + 4,
        clip8(y[i + 1]),
        clip8(u[ui + 1]),
        clip8(y[i + 2]),
        8,
    );
    // WRITE_PIXELS(v, y, u, 8)
    write_word(
        dst,
        d + 8,
        clip8(v[vi + 1]),
        clip8(y[i + 3]),
        clip8(u[ui + 2]),
        8,
    );
    // WRITE_PIXELS(y, v, y, 8)
    write_word(
        dst,
        d + 12,
        clip8(y[i + 4]),
        clip8(v[vi + 2]),
        clip8(y[i + 5]),
        8,
    );
    // WRITE_PIXELS(u, y, v, 8)
    write_word(
        dst,
        d + 16,
        clip8(u[ui + 3]),
        clip8(y[i + 6]),
        clip8(v[vi + 3]),
        8,
    );
    // WRITE_PIXELS(y, u, y, 8)
    write_word(
        dst,
        d + 20,
        clip8(y[i + 7]),
        clip8(u[ui + 4]),
        clip8(y[i + 8]),
        8,
    );
    // WRITE_PIXELS(v, y, u, 8)
    write_word(
        dst,
        d + 24,
        clip8(v[vi + 4]),
        clip8(y[i + 9]),
        clip8(u[ui + 5]),
        8,
    );
    // WRITE_PIXELS(y, v, y, 8)
    write_word(
        dst,
        d + 28,
        clip8(y[i + 10]),
        clip8(v[vi + 5]),
        clip8(y[i + 11]),
        8,
    );
}

// ---------------------------------------------------------------- scalar C reference

/// `v210_planar_pack_10_c` (libavcodec/v210enc_init.h): literal
/// transcription.  Packs `width / 6` blocks of 6 pixels (4 words each)
/// into `dst`; the remaining `width % 6` pixels are left to the caller
/// (the C row driver's tail).
///
/// `y` must hold at least `width` samples, `u`/`v` at least `width / 2`,
/// `dst` at least `(width / 6) * 16` bytes.
#[inline]
pub fn v210_planar_pack_10_c(y: &[u16], u: &[u16], v: &[u16], dst: &mut [u8], width: usize) {
    debug_assert!(y.len() >= width);
    debug_assert!(u.len() >= width / 2);
    debug_assert!(v.len() >= width / 2);
    debug_assert!(dst.len() >= (width / BLOCK_10) * BLOCK_10_BYTES);
    let nblocks = width / BLOCK_10;
    for b in 0..nblocks {
        pack_10_block(y, u, v, dst, b * BLOCK_10, b * BLOCK_10_BYTES);
    }
}

/// `v210_planar_pack_8_c` (libavcodec/v210enc_init.h): literal
/// transcription.  Packs `width / 12` blocks of 12 pixels (8 words each)
/// into `dst`.
///
/// `y` must hold at least `width` bytes, `u`/`v` at least `width / 2`,
/// `dst` at least `(width / 12) * 32` bytes.
#[inline]
pub fn v210_planar_pack_8_c(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], width: usize) {
    debug_assert!(y.len() >= width);
    debug_assert!(u.len() >= width / 2);
    debug_assert!(v.len() >= width / 2);
    debug_assert!(dst.len() >= (width / BLOCK_8) * BLOCK_8_BYTES);
    let nblocks = width / BLOCK_8;
    for b in 0..nblocks {
        pack_8_block(y, u, v, dst, b * BLOCK_8, b * BLOCK_8_BYTES);
    }
}

// ---------------------------------------------------------------- SSSE3 (10-bit)

/// `ff_v210_planar_pack_10_ssse3` (libavcodec/x86/v210enc.asm,
/// `INIT_XMM ssse3`): literal translation of the 16-byte kernel.
///
/// asm -> intrinsics:
/// - `movu xm0, [yq+2*widthq]` -> `_mm_loadu_si128` (8 y samples; the
///   shuffle only consumes the first 6)
/// - `movq xm1, [uq+widthq]` / `movhps xm1, [vq+widthq]` ->
///   `_mm_loadl_epi64` + `_mm_unpacklo_epi64`
/// - `CLIPW m0, m2, m3` -> `_mm_min_epi16(_mm_max_epi16(v, min), max)`
/// - `pmullw` -> `_mm_mullo_epi16`, `pshufb` -> `_mm_shuffle_epi8`,
///   `por` -> `_mm_or_si128`, `movu [dstq], m0` -> `_mm_storeu_si128`
///
/// The loop runs while the 8-sample y / 4-sample chroma load window is
/// in bounds; the final block(s) that would over-read are written by the
/// scalar C block writer, so the result is bit-exact with
/// [`v210_planar_pack_10_c`] for every width.
///
/// # Safety
///
/// Caller must guarantee SSSE3 (see [`v210_planar_pack_10`]), that
/// `y`/`u`/`v`/`dst` satisfy the [`v210_planar_pack_10_c`] contract.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn v210_planar_pack_10_ssse3(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3 and the slice contracts of
    // v210_planar_pack_10_c; every load below is guarded by
    // `i + 8 <= width` (y) and `i/2 + 4 <= width/2` (u/v), every store
    // writes a full 16-byte block inside `dst`.
    unsafe {
        debug_assert!(y.len() >= width);
        debug_assert!(u.len() >= width / 2);
        debug_assert!(v.len() >= width / 2);
        debug_assert!(dst.len() >= (width / BLOCK_10) * BLOCK_10_BYTES);

        // Unsigned clamp to [MIN_10, MAX_10] (the C `av_clip` semantics).
        // The asm's CLIPW is signed; XOR with 0x8000 maps u16 to i16
        // preserving order, so signed min/max on the flipped values is an
        // unsigned clamp (see the module docs).
        let sign = _mm_set1_epi16(-32768);
        let min = _mm_set1_epi16((MIN_10 as i32 ^ 0x8000) as i16);
        let max = _mm_set1_epi16((MAX_10 as i32 ^ 0x8000) as i16);
        let luma_mult = _mm_loadu_si128(LUMA_MULT_10.as_ptr() as *const __m128i);
        let luma_shuf = _mm_loadu_si128(LUMA_SHUF_10.as_ptr() as *const __m128i);
        let chroma_mult = _mm_loadu_si128(CHROMA_MULT_10.as_ptr() as *const __m128i);
        let chroma_shuf = _mm_loadu_si128(CHROMA_SHUF_10.as_ptr() as *const __m128i);

        let yp = y.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();
        let dp = dst.as_mut_ptr();

        let mut i = 0usize;
        let mut d = 0usize;
        // 8 y samples / 4 chroma samples per iteration; the shuffle
        // consumes 6 y / 3 chroma.
        while i + 8 <= width {
            let yv = _mm_loadu_si128(yp.add(i) as *const __m128i);
            let yv = _mm_xor_si128(yv, sign);
            let yv = _mm_min_epi16(_mm_max_epi16(yv, min), max);
            let yv = _mm_xor_si128(yv, sign);
            let uu = _mm_loadl_epi64(up.add(i / 2) as *const __m128i);
            let vv = _mm_loadl_epi64(vp.add(i / 2) as *const __m128i);
            let cv = _mm_unpacklo_epi64(uu, vv);
            let cv = _mm_xor_si128(cv, sign);
            let cv = _mm_min_epi16(_mm_max_epi16(cv, min), max);
            let cv = _mm_xor_si128(cv, sign);

            let yv = _mm_mullo_epi16(yv, luma_mult);
            let yv = _mm_shuffle_epi8(yv, luma_shuf);
            let cv = _mm_mullo_epi16(cv, chroma_mult);
            let cv = _mm_shuffle_epi8(cv, chroma_shuf);
            let out = _mm_or_si128(yv, cv);
            _mm_storeu_si128(dp.add(d) as *mut __m128i, out);

            i += BLOCK_10;
            d += BLOCK_10_BYTES;
        }
        // Scalar finish for the last block(s) that would over-read.
        while i + BLOCK_10 <= width {
            pack_10_block(y, u, v, dst, i, d);
            i += BLOCK_10;
            d += BLOCK_10_BYTES;
        }
    }
}

// ---------------------------------------------------------------- AVX2 (10-bit)

/// `ff_v210_planar_pack_10_avx2` (libavcodec/x86/v210enc.asm,
/// `INIT_YMM avx2`): literal translation of the 32-byte kernel.
///
/// asm -> intrinsics:
/// - `movu xm0, [yq+2*widthq]` + `vinserti128 m0, m0, [yq+widthq*2+12], 1`
///   -> `_mm_loadu_si128` x2 + `_mm256_inserti128_si256`
/// - `movq/movhps` x2 + `vinserti128` -> `_mm_loadl_epi64` x4 +
///   `_mm_unpacklo_epi64` x2 + `_mm256_inserti128_si256`
/// - `CLIPW` -> `_mm256_min_epi16(_mm256_max_epi16(..))`
/// - `pmullw`/`pshufb`/`por` -> `_mm256_mullo_epi16` /
///   `_mm256_shuffle_epi8` / `_mm256_or_si256` (per-128-bit-lane)
/// - `movu [dstq], m0` -> `_mm256_storeu_si256`
///
/// 12 pixels per iteration; the final block(s) that would over-read are
/// written by the scalar C block writer.
///
/// # Safety
///
/// Caller must guarantee AVX2 (see [`v210_planar_pack_10`]) and the slice
/// contracts of [`v210_planar_pack_10_c`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn v210_planar_pack_10_avx2(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and the slice contracts of
    // v210_planar_pack_10_c; every load is guarded by `i + 14 <= width`
    // (y: y[i..i+8] and y[i+6..i+14]; chroma: u/v[i/2..i/2+4] and
    // [i/2+3..i/2+7]), every store writes a full 32-byte block inside
    // `dst`.
    unsafe {
        debug_assert!(y.len() >= width);
        debug_assert!(u.len() >= width / 2);
        debug_assert!(v.len() >= width / 2);
        debug_assert!(dst.len() >= (width / BLOCK_10) * BLOCK_10_BYTES);

        // Unsigned clamp to [MIN_10, MAX_10] (the C `av_clip` semantics);
        // AVX2 has pmaxuw/pminuw (the asm's signed CLIPW is only
        // equivalent for in-range input, see the module docs).
        let min = _mm256_set1_epi16(MIN_10 as i16);
        let max = _mm256_set1_epi16(MAX_10 as i16);
        let luma_mult = _mm256_setr_epi16(4, 1, 16, 4, 1, 16, 0, 0, 4, 1, 16, 4, 1, 16, 0, 0);
        let luma_shuf = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            LUMA_SHUF_10.as_ptr() as *const __m128i,
        ));
        let chroma_mult =
            _mm256_setr_epi16(1, 4, 16, 0, 16, 1, 4, 0, 1, 4, 16, 0, 16, 1, 4, 0);
        let chroma_shuf = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            CHROMA_SHUF_10.as_ptr() as *const __m128i,
        ));

        let yp = y.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();
        let dp = dst.as_mut_ptr();

        let mut i = 0usize;
        let mut d = 0usize;
        // 12 pixels per iteration; the y load window is y[i..i+14] and
        // the chroma window u/v[i/2..i/2+7].
        while i + 14 <= width {
            let ylo = _mm_loadu_si128(yp.add(i) as *const __m128i);
            let yhi = _mm_loadu_si128(yp.add(i + 6) as *const __m128i);
            let yv = _mm256_inserti128_si256(_mm256_castsi128_si256(ylo), yhi, 1);
            let yv = _mm256_min_epu16(_mm256_max_epu16(yv, min), max);

            let ulo = _mm_loadl_epi64(up.add(i / 2) as *const __m128i);
            let vlo = _mm_loadl_epi64(vp.add(i / 2) as *const __m128i);
            let lo = _mm_unpacklo_epi64(ulo, vlo);
            let uhi = _mm_loadl_epi64(up.add(i / 2 + 3) as *const __m128i);
            let vhi = _mm_loadl_epi64(vp.add(i / 2 + 3) as *const __m128i);
            let hi = _mm_unpacklo_epi64(uhi, vhi);
            let cv = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            let cv = _mm256_min_epu16(_mm256_max_epu16(cv, min), max);

            let yv = _mm256_mullo_epi16(yv, luma_mult);
            let yv = _mm256_shuffle_epi8(yv, luma_shuf);
            let cv = _mm256_mullo_epi16(cv, chroma_mult);
            let cv = _mm256_shuffle_epi8(cv, chroma_shuf);
            let out = _mm256_or_si256(yv, cv);
            _mm256_storeu_si256(dp.add(d) as *mut __m256i, out);

            i += 2 * BLOCK_10;
            d += 2 * BLOCK_10_BYTES;
        }
        // Scalar finish for the last block(s) that would over-read.
        while i + BLOCK_10 <= width {
            pack_10_block(y, u, v, dst, i, d);
            i += BLOCK_10;
            d += BLOCK_10_BYTES;
        }
    }
}

// ---------------------------------------------------------------- SSSE3 (8-bit)

/// `ff_v210_planar_pack_8_ssse3` (libavcodec/x86/v210enc.asm,
/// `INIT_XMM ssse3`; the `INIT_XMM avx` instantiation is behaviourally
/// identical, VEX encoding only): literal translation of the 32-byte
/// kernel (two 16-byte stores).
///
/// asm -> intrinsics:
/// - `movu xm1, [yq+widthq*2]` -> `_mm_loadu_si128` (16 y bytes)
/// - `CLIPUB` -> `_mm_min_epu8(_mm_max_epu8(v, min), max)`
/// - `punpcklbw m0, m1, m6` -> `_mm_unpacklo_epi8(yv, zero)`
/// - `pshufb`/`pmullw`/`por` -> `_mm_shuffle_epi8` / `_mm_mullo_epi16` /
///   `_mm_or_si128`
/// - `movq xm3, [uq+widthq]` / `movhps xm3, [vq+widthq]` ->
///   `_mm_loadl_epi64` x2 + `_mm_unpacklo_epi64`
/// - `movu [dstq], xm0` / `movu [dstq+16], xm1` -> two
///   `_mm_storeu_si128`
///
/// 12 pixels per iteration; the final block(s) that would over-read are
/// written by the scalar C block writer.
///
/// # Safety
///
/// Caller must guarantee SSSE3 (see [`v210_planar_pack_8`]) and the slice
/// contracts of [`v210_planar_pack_8_c`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn v210_planar_pack_8_ssse3(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3 and the slice contracts of
    // v210_planar_pack_8_c; every load is guarded by `i + 16 <= width`
    // (y: y[i..i+16]; chroma: u/v[i/2..i/2+8]), every store writes two
    // full 16-byte blocks inside `dst`.
    unsafe {
        debug_assert!(y.len() >= width);
        debug_assert!(u.len() >= width / 2);
        debug_assert!(v.len() >= width / 2);
        debug_assert!(dst.len() >= (width / BLOCK_8) * BLOCK_8_BYTES);

        let min = _mm_set1_epi8(MIN_8 as i8);
        let max = _mm_set1_epi8(MAX_8 as i8);
        let zero = _mm_setzero_si128();
        let luma_mult = _mm_loadu_si128(LUMA_MULT_8.as_ptr() as *const __m128i);
        let luma_shuf_8 = _mm_loadu_si128(LUMA_SHUF_8.as_ptr() as *const __m128i);
        let luma_shuf_10 = _mm_loadu_si128(LUMA_SHUF_10.as_ptr() as *const __m128i);
        let chroma_mult = _mm_loadu_si128(CHROMA_MULT_8.as_ptr() as *const __m128i);
        let chroma_shuf1 = _mm_loadu_si128(CHROMA_SHUF1_8.as_ptr() as *const __m128i);
        let chroma_shuf2 = _mm_loadu_si128(CHROMA_SHUF2_8.as_ptr() as *const __m128i);
        let chroma_shuf_10 = _mm_loadu_si128(CHROMA_SHUF_10.as_ptr() as *const __m128i);

        let yp = y.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();
        let dp = dst.as_mut_ptr();

        let mut i = 0usize;
        let mut d = 0usize;
        // 12 pixels per iteration; the load window is y[i..i+16] and
        // u/v[i/2..i/2+8].
        while i + 16 <= width {
            let yv = _mm_loadu_si128(yp.add(i) as *const __m128i);
            let yv = _mm_min_epu8(_mm_max_epu8(yv, min), max);

            let mut m0 = _mm_unpacklo_epi8(yv, zero);
            let mut m1 = _mm_shuffle_epi8(yv, luma_shuf_8);
            m0 = _mm_mullo_epi16(m0, luma_mult);
            m1 = _mm_mullo_epi16(m1, luma_mult);
            m0 = _mm_shuffle_epi8(m0, luma_shuf_10);
            m1 = _mm_shuffle_epi8(m1, luma_shuf_10);

            let uu = _mm_loadl_epi64(up.add(i / 2) as *const __m128i);
            let vv = _mm_loadl_epi64(vp.add(i / 2) as *const __m128i);
            let cv = _mm_unpacklo_epi64(uu, vv);
            let cv = _mm_min_epu8(_mm_max_epu8(cv, min), max);

            let mut c0 = _mm_shuffle_epi8(cv, chroma_shuf1);
            let mut c1 = _mm_shuffle_epi8(cv, chroma_shuf2);
            c0 = _mm_mullo_epi16(c0, chroma_mult);
            c1 = _mm_mullo_epi16(c1, chroma_mult);
            c0 = _mm_shuffle_epi8(c0, chroma_shuf_10);
            c1 = _mm_shuffle_epi8(c1, chroma_shuf_10);

            let out0 = _mm_or_si128(m0, c0);
            let out1 = _mm_or_si128(m1, c1);
            _mm_storeu_si128(dp.add(d) as *mut __m128i, out0);
            _mm_storeu_si128(dp.add(d + 16) as *mut __m128i, out1);

            i += BLOCK_8;
            d += BLOCK_8_BYTES;
        }
        // Scalar finish for the last block(s) that would over-read.
        while i + BLOCK_8 <= width {
            pack_8_block(y, u, v, dst, i, d);
            i += BLOCK_8;
            d += BLOCK_8_BYTES;
        }
    }
}

// ---------------------------------------------------------------- AVX2 (8-bit)

/// `ff_v210_planar_pack_8_avx2` (libavcodec/x86/v210enc.asm,
/// `INIT_YMM avx2`, `v210_planar_pack_8_new`): literal translation of the
/// 32-byte kernel.
///
/// asm -> intrinsics:
/// - `movq xm0, [uq+widthq]` / `movq xm1, [vq+widthq]` ->
///   `_mm_loadl_epi64` x2
/// - `punpcklbw xm1, xm0, xm1` -> `_mm_unpacklo_epi8(uu, vv)`
/// - `vinserti128 m1, m1, [yq+2*widthq], 1` -> `_mm_loadu_si128` +
///   `_mm256_inserti128_si256`
/// - `vpermd m1, m2, m1` -> `_mm256_permutevar8x32_epi32`
/// - `pshufb m1, m7` -> `_mm256_shuffle_epi8`
/// - `CLIPUB` -> `_mm256_min_epu8(_mm256_max_epu8(..))`
/// - `pmaddubsw m0, m1, m3` -> `_mm256_maddubs_epi16`
/// - `pslld m1, 4` -> `_mm256_slli_epi32`, `pand m1, m6, m1` ->
///   `_mm256_and_si256`, `por` -> `_mm256_or_si256`
/// - `movu [dstq], m0` -> `_mm256_storeu_si256`
///
/// 12 pixels per iteration; the final block(s) that would over-read are
/// written by the scalar C block writer.
///
/// # Safety
///
/// Caller must guarantee AVX2 (see [`v210_planar_pack_8`]) and the slice
/// contracts of [`v210_planar_pack_8_c`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn v210_planar_pack_8_avx2(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and the slice contracts of
    // v210_planar_pack_8_c; every load is guarded by `i + 16 <= width`
    // (y: y[i..i+16]; chroma: u/v[i/2..i/2+8]), every store writes a
    // full 32-byte block inside `dst`.
    unsafe {
        debug_assert!(y.len() >= width);
        debug_assert!(u.len() >= width / 2);
        debug_assert!(v.len() >= width / 2);
        debug_assert!(dst.len() >= (width / BLOCK_8) * BLOCK_8_BYTES);

        let min = _mm256_set1_epi8(MIN_8 as i8);
        let max = _mm256_set1_epi8(MAX_8 as i8);
        let permd = _mm256_loadu_si256(PERMD_8.as_ptr() as *const __m256i);
        let mult = _mm256_set1_epi32(MULT_8);
        let mask = _mm256_set1_epi32(MASK_8);
        let shufb = _mm256_loadu_si256(SHUFB_8.as_ptr() as *const __m256i);

        let yp = y.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();
        let dp = dst.as_mut_ptr();

        let mut i = 0usize;
        let mut d = 0usize;
        // 12 pixels per iteration; the load window is y[i..i+16] and
        // u/v[i/2..i/2+8].
        while i + 16 <= width {
            let uu = _mm_loadl_epi64(up.add(i / 2) as *const __m128i);
            let vv = _mm_loadl_epi64(vp.add(i / 2) as *const __m128i);
            let uv = _mm_unpacklo_epi8(uu, vv);
            let yv = _mm_loadu_si128(yp.add(i) as *const __m128i);
            let m1 = _mm256_inserti128_si256(_mm256_castsi128_si256(uv), yv, 1);
            let m1 = _mm256_permutevar8x32_epi32(m1, permd);
            let m1 = _mm256_shuffle_epi8(m1, shufb);
            let m1 = _mm256_min_epu8(_mm256_max_epu8(m1, min), max);

            let m0 = _mm256_maddubs_epi16(m1, mult);
            let m1 = _mm256_slli_epi32(m1, 4);
            let m1 = _mm256_and_si256(m1, mask);
            let m0 = _mm256_or_si256(m0, m1);
            _mm256_storeu_si256(dp.add(d) as *mut __m256i, m0);

            i += BLOCK_8;
            d += BLOCK_8_BYTES;
        }
        // Scalar finish for the last block(s) that would over-read.
        while i + BLOCK_8 <= width {
            pack_8_block(y, u, v, dst, i, d);
            i += BLOCK_8;
            d += BLOCK_8_BYTES;
        }
    }
}

// ---------------------------------------------------------------- runtime dispatch

/// Runtime-dispatched `v210_planar_pack_10` (mirrors
/// `ff_v210enc_init_x86`'s `pack_line_10` selection): AVX2 -> SSSE3 ->
/// scalar C.  Bit-exact with [`v210_planar_pack_10_c`] for every width.
///
/// # Panics
///
/// Panics (debug builds) if the slice contracts of
/// [`v210_planar_pack_10_c`] are violated.
#[inline]
pub fn v210_planar_pack_10(y: &[u16], u: &[u16], v: &[u16], dst: &mut [u8], width: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // slice contracts are debug-asserted in the kernel.
            unsafe { v210_planar_pack_10_avx2(y, u, v, dst, width) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: has_ssse3() honors the util force/mask overrides and
            // is_x86_feature_detected!("ssse3") confirms the CPUID bit; the
            // slice contracts are debug-asserted in the kernel.
            unsafe { v210_planar_pack_10_ssse3(y, u, v, dst, width) };
            return;
        }
    }
    v210_planar_pack_10_c(y, u, v, dst, width);
}

/// Runtime-dispatched `v210_planar_pack_8` (mirrors
/// `ff_v210enc_init_x86`'s `pack_line_8` selection): AVX2 -> SSSE3 (the
/// AVX instantiation is behaviourally identical) -> scalar C.  Bit-exact
/// with [`v210_planar_pack_8_c`] for every width.
///
/// # Panics
///
/// Panics (debug builds) if the slice contracts of
/// [`v210_planar_pack_8_c`] are violated.
#[inline]
pub fn v210_planar_pack_8(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], width: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: as in v210_planar_pack_10.
            unsafe { v210_planar_pack_8_avx2(y, u, v, dst, width) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: as in v210_planar_pack_10.
            unsafe { v210_planar_pack_8_ssse3(y, u, v, dst, width) };
            return;
        }
    }
    v210_planar_pack_8_c(y, u, v, dst, width);
}

/// `s->sample_factor_10` after `ff_v210enc_init` + `ff_v210enc_init_x86`:
/// 2 with AVX2 (AVX512 would also give 2, AVX512ICL 4 — not ported),
/// 1 otherwise.
#[inline]
pub fn v210_sample_factor_10() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            return 2;
        }
    }
    1
}

/// `s->sample_factor_8` after `ff_v210enc_init` + `ff_v210enc_init_x86`:
/// 2 in every ported configuration (generic C, SSSE3, AVX, AVX2;
/// AVX512ICL would give 4 — not ported).
#[inline]
pub fn v210_sample_factor_8() -> usize {
    2
}

// ---------------------------------------------------------------- frame-level C reference

/// `aligned_width` / `stride` / `line_padding` of the C row driver
/// (`v210_template.c`): returns `(stride, line_padding)` in bytes.
///
/// ```text
/// aligned_width = ((width + 47) / 48) * 48
/// stride        = aligned_width * 8 / 3
/// line_padding  = stride - ((width * 8 + 11) / 12) * 4
/// ```
#[inline]
#[allow(clippy::manual_div_ceil)] // literal C transcription
pub fn v210_enc_strides(width: usize) -> (usize, usize) {
    let aligned_width = ((width + 47) / 48) * 48;
    let stride = aligned_width * 8 / 3;
    let line_padding = stride - ((width * 8 + 11) / 12) * 4;
    (stride, line_padding)
}

/// `v210_enc_10` (libavcodec/v210_template.c, `DEPTH 10`) with an
/// injected pack-line function: the full per-row driver including the
/// 6-pixel tail loop, the 2- and 4-pixel tails, the zero line padding and
/// the plane stride adjustments.  Returns the row `stride` in bytes.
///
/// `y`/`u`/`v` are the plane buffers, `y_stride`/`u_stride`/`v_stride`
/// are element strides (the C `linesize / BYTES_PER_PIXEL`), `dst` must
/// hold at least `stride * height` bytes.  `sample_factor` is
/// `s->sample_factor_10` (1 or 2).
fn v210_enc_10_impl(
    pack: Pack10Fn,
    y: &[u16],
    u: &[u16],
    v: &[u16],
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    sample_factor: usize,
) -> usize {
    let (stride, line_padding) = v210_enc_strides(width);
    let sample_size = 6 * sample_factor;
    let sample_w = width / sample_size;
    debug_assert!(y_stride >= width);
    debug_assert!(u_stride >= width / 2);
    debug_assert!(v_stride >= width / 2);
    debug_assert!(dst.len() >= stride * height);

    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut di = 0usize;
    for _ in 0..height {
        let w = sample_w * sample_size;
        pack(
            &y[yi..yi + w],
            &u[ui..ui + (w >> 1)],
            &v[vi..vi + (w >> 1)],
            &mut dst[di..],
            w,
        );
        yi += w;
        ui += w >> 1;
        vi += w >> 1;
        di += sample_w * 16 * sample_factor;

        let mut ww = w;
        let mut val: u32 = 0;
        // for (; w < width - 5; w += 6) { 4 x WRITE_PIXELS }
        while ww + 5 < width {
            // WRITE_PIXELS(u, y, v, 10)
            write_word(
                dst,
                di,
                clip10(u[ui]),
                clip10(y[yi]),
                clip10(v[vi]),
                10,
            );
            ui += 1;
            yi += 1;
            vi += 1;
            di += 4;
            // WRITE_PIXELS(y, u, y, 10)
            write_word(
                dst,
                di,
                clip10(y[yi]),
                clip10(u[ui]),
                clip10(y[yi + 1]),
                10,
            );
            yi += 2;
            ui += 1;
            di += 4;
            // WRITE_PIXELS(v, y, u, 10)
            write_word(
                dst,
                di,
                clip10(v[vi]),
                clip10(y[yi]),
                clip10(u[ui]),
                10,
            );
            vi += 1;
            yi += 1;
            ui += 1;
            di += 4;
            // WRITE_PIXELS(y, v, y, 10)
            write_word(
                dst,
                di,
                clip10(y[yi]),
                clip10(v[vi]),
                clip10(y[yi + 1]),
                10,
            );
            yi += 2;
            vi += 1;
            di += 4;
            ww += 6;
        }
        // if (w < width - 1) { WRITE_PIXELS(u,y,v); val = CLIP(*y++); if (w == width-2) store }
        if ww + 1 < width {
            write_word(
                dst,
                di,
                clip10(u[ui]),
                clip10(y[yi]),
                clip10(v[vi]),
                10,
            );
            ui += 1;
            yi += 1;
            vi += 1;
            di += 4;
            val = clip10(y[yi]);
            yi += 1;
            if ww + 2 == width {
                dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
                di += 4;
            }
        }
        // if (w < width - 3) { val |= ...; store; val = ...; store }
        if ww + 3 < width {
            val |= (clip10(u[ui]) << 10) | (clip10(y[yi]) << 20);
            ui += 1;
            yi += 1;
            dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
            di += 4;
            val = clip10(v[vi]) | (clip10(y[yi]) << 10);
            vi += 1;
            yi += 1;
            dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
            di += 4;
        }

        dst[di..di + line_padding].fill(0);
        di += line_padding;
        yi += y_stride - width;
        ui += u_stride - width / 2;
        vi += v_stride - width / 2;
    }
    stride
}

/// `v210_enc_8` (libavcodec/v210_template.c, `DEPTH 8`) with an injected
/// pack-line function.  See [`v210_enc_10_impl`].
fn v210_enc_8_impl(
    pack: Pack8Fn,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    sample_factor: usize,
) -> usize {
    let (stride, line_padding) = v210_enc_strides(width);
    let sample_size = 6 * sample_factor;
    let sample_w = width / sample_size;
    debug_assert!(y_stride >= width);
    debug_assert!(u_stride >= width / 2);
    debug_assert!(v_stride >= width / 2);
    debug_assert!(dst.len() >= stride * height);

    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut di = 0usize;
    for _ in 0..height {
        let w = sample_w * sample_size;
        pack(
            &y[yi..yi + w],
            &u[ui..ui + (w >> 1)],
            &v[vi..vi + (w >> 1)],
            &mut dst[di..],
            w,
        );
        yi += w;
        ui += w >> 1;
        vi += w >> 1;
        di += sample_w * 16 * sample_factor;

        let mut ww = w;
        let mut val: u32 = 0;
        // for (; w < width - 5; w += 6) { 4 x WRITE_PIXELS }
        while ww + 5 < width {
            // WRITE_PIXELS(u, y, v, 8)
            write_word(
                dst,
                di,
                clip8(u[ui]),
                clip8(y[yi]),
                clip8(v[vi]),
                8,
            );
            ui += 1;
            yi += 1;
            vi += 1;
            di += 4;
            // WRITE_PIXELS(y, u, y, 8)
            write_word(
                dst,
                di,
                clip8(y[yi]),
                clip8(u[ui]),
                clip8(y[yi + 1]),
                8,
            );
            yi += 2;
            ui += 1;
            di += 4;
            // WRITE_PIXELS(v, y, u, 8)
            write_word(
                dst,
                di,
                clip8(v[vi]),
                clip8(y[yi]),
                clip8(u[ui]),
                8,
            );
            vi += 1;
            yi += 1;
            ui += 1;
            di += 4;
            // WRITE_PIXELS(y, v, y, 8)
            write_word(
                dst,
                di,
                clip8(y[yi]),
                clip8(v[vi]),
                clip8(y[yi + 1]),
                8,
            );
            yi += 2;
            vi += 1;
            di += 4;
            ww += 6;
        }
        if ww + 1 < width {
            write_word(
                dst,
                di,
                clip8(u[ui]),
                clip8(y[yi]),
                clip8(v[vi]),
                8,
            );
            ui += 1;
            yi += 1;
            vi += 1;
            di += 4;
            val = clip8(y[yi]);
            yi += 1;
            if ww + 2 == width {
                dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
                di += 4;
            }
        }
        if ww + 3 < width {
            val |= (clip8(u[ui]) << 10) | (clip8(y[yi]) << 20);
            ui += 1;
            yi += 1;
            dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
            di += 4;
            val = clip8(v[vi]) | (clip8(y[yi]) << 10);
            vi += 1;
            yi += 1;
            dst[di..di + 4].copy_from_slice(&val.to_le_bytes());
            di += 4;
        }

        dst[di..di + line_padding].fill(0);
        di += line_padding;
        yi += y_stride - width;
        ui += u_stride - width / 2;
        vi += v_stride - width / 2;
    }
    stride
}

/// `v210_enc_10` with the scalar C pack line (the reference oracle).
#[inline]
pub fn v210_enc_10_scalar(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    sample_factor: usize,
) -> usize {
    v210_enc_10_impl(
        v210_planar_pack_10_c,
        y,
        u,
        v,
        y_stride,
        u_stride,
        v_stride,
        dst,
        width,
        height,
        sample_factor,
    )
}

/// `v210_enc_8` with the scalar C pack line (the reference oracle).
#[inline]
pub fn v210_enc_8_scalar(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    sample_factor: usize,
) -> usize {
    v210_enc_8_impl(
        v210_planar_pack_8_c,
        y,
        u,
        v,
        y_stride,
        u_stride,
        v_stride,
        dst,
        width,
        height,
        sample_factor,
    )
}

/// `v210_enc_10` with the runtime-dispatched pack line (what the encoder
/// uses).  Bit-exact with [`v210_enc_10_scalar`].
#[inline]
pub fn v210_enc_10(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    sample_factor: usize,
) -> usize {
    v210_enc_10_impl(
        v210_planar_pack_10,
        y,
        u,
        v,
        y_stride,
        u_stride,
        v_stride,
        dst,
        width,
        height,
        sample_factor,
    )
}

/// `v210_enc_8` with the runtime-dispatched pack line.  Bit-exact with
/// [`v210_enc_8_scalar`].
#[inline]
pub fn v210_enc_8(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    dst: &mut [u8],
    width: usize,
    height: usize,
    sample_factor: usize,
) -> usize {
    v210_enc_8_impl(
        v210_planar_pack_8,
        y,
        u,
        v,
        y_stride,
        u_stride,
        v_stride,
        dst,
        width,
        height,
        sample_factor,
    )
}

// ---------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        *state
    }

    fn u16_pattern(n: usize, seed: u32) -> Vec<u16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = lcg_next(&mut s);
                (s >> 16) as u16
            })
            .collect()
    }

    fn u8_pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = lcg_next(&mut s);
                (s >> 24) as u8
            })
            .collect()
    }

    /// Hand-computed 10-bit known-answer for the studio-range clip:
    /// all-zero inputs clip to the minimum 4 (`0x00401004` per word),
    /// all-`0xFFFF` inputs clip to the maximum 1019 (`0x3FBF_EFFB`).
    /// Exercises the unsigned clamp (the C `av_clip` semantics) at both
    /// boundaries across every kernel.
    #[test]
    fn known_answer_10bit_clip() {
        for &(fill, want) in &[
            (0u16, 4u32 | (4u32 << 10) | (4u32 << 20)),
            (
                0xFFFFu16,
                1019u32 | (1019u32 << 10) | (1019u32 << 20),
            ),
        ] {
            let y = [fill; 6];
            let u = [fill; 3];
            let v = [fill; 3];
            let mut dst = [0u8; 16];
            v210_planar_pack_10_c(&y, &u, &v, &mut dst, 6);
            for w in 0..4 {
                assert_eq!(
                    u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
                    want,
                    "scalar fill={fill:#x} word {w}"
                );
            }
            let mut dst = [0u8; 16];
            v210_planar_pack_10(&y, &u, &v, &mut dst, 6);
            for w in 0..4 {
                assert_eq!(
                    u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
                    want,
                    "dispatch fill={fill:#x} word {w}"
                );
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                    // SAFETY: SSSE3 available; slices satisfy the contract.
                    unsafe { v210_planar_pack_10_ssse3(&y, &u, &v, &mut dst, 6) };
                    for w in 0..4 {
                        assert_eq!(
                            u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
                            want,
                            "ssse3 fill={fill:#x} word {w}"
                        );
                    }
                }
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 available; slices satisfy the contract.
                    unsafe { v210_planar_pack_10_avx2(&y, &u, &v, &mut dst, 6) };
                    for w in 0..4 {
                        assert_eq!(
                            u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
                            want,
                            "avx2 fill={fill:#x} word {w}"
                        );
                    }
                }
            }
        }
    }

    /// Hand-computed 10-bit known-answer with in-range values:
    /// `y = [10,20,30,40,50,60]`, `u = [70,80,90]`, `v = [100,110,120]`.
    #[test]
    fn known_answer_10bit_values() {
        let y = [10u16, 20, 30, 40, 50, 60];
        let u = [70u16, 80, 90];
        let v = [100u16, 110, 120];
        let mut dst = [0u8; 16];
        v210_planar_pack_10_c(&y, &u, &v, &mut dst, 6);
        let w0 = 70u32 | (10u32 << 10) | (100u32 << 20);
        let w1 = 20u32 | (80u32 << 10) | (30u32 << 20);
        let w2 = 110u32 | (40u32 << 10) | (90u32 << 20);
        let w3 = 50u32 | (120u32 << 10) | (60u32 << 20);
        for (w, want) in [w0, w1, w2, w3].into_iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
                want,
                "word {w}"
            );
        }
    }

    /// Hand-computed 8-bit known-answer: 12 pixels
    /// `y = 0..12`, `u = [12,13,14,15,16,17]`, `v = [18,19,20,21,22,23]`
    /// (all below the studio minimum 1 except y[0]=0 which clips to 1).
    #[test]
    fn known_answer_8bit() {
        let y: [u8; 12] = core::array::from_fn(|i| i as u8);
        let u = [12u8, 13, 14, 15, 16, 17];
        let v = [18u8, 19, 20, 21, 22, 23];
        let mut dst = [0u8; 32];
        v210_planar_pack_8_c(&y, &u, &v, &mut dst, 12);
        let c = |x: u8| x.clamp(MIN_8, MAX_8) as u32;
        let want = [
            (c(u[0]) << 2) | (c(y[0]) << 12) | (c(v[0]) << 22),
            (c(y[1]) << 2) | (c(u[1]) << 12) | (c(y[2]) << 22),
            (c(v[1]) << 2) | (c(y[3]) << 12) | (c(u[2]) << 22),
            (c(y[4]) << 2) | (c(v[2]) << 12) | (c(y[5]) << 22),
            (c(u[3]) << 2) | (c(y[6]) << 12) | (c(v[3]) << 22),
            (c(y[7]) << 2) | (c(u[4]) << 12) | (c(y[8]) << 22),
            (c(v[4]) << 2) | (c(y[9]) << 12) | (c(u[5]) << 22),
            (c(y[10]) << 2) | (c(v[5]) << 12) | (c(y[11]) << 22),
        ];
        for (w, want) in want.into_iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(dst[w * 4..w * 4 + 4].try_into().unwrap()),
                want,
                "word {w}"
            );
        }
    }

    #[test]
    fn scalar_dispatch_simd_agree_10bit() {
        let mut seed = 0x1234_5678u32;
        for width in 0..=128usize {
            seed = seed.wrapping_add(1);
            let y = u16_pattern(width + 8, seed);
            let u = u16_pattern(width / 2 + 8, seed ^ 0x55AA_55AA);
            let v = u16_pattern(width / 2 + 8, seed ^ 0xAAAA_5555);
            let mut a = vec![0u8; (width / BLOCK_10) * BLOCK_10_BYTES + 64];
            let mut b = vec![0u8; a.len()];
            let mut c = vec![0u8; a.len()];
            let mut d = vec![0u8; a.len()];
            v210_planar_pack_10_c(&y, &u, &v, &mut a, width);
            v210_planar_pack_10(&y, &u, &v, &mut b, width);
            assert_eq!(a, b, "dispatch 10bit width={width}");
            #[cfg(target_arch = "x86_64")]
            {
                if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                    // SAFETY: SSSE3 available; buffers are padded.
                    unsafe { v210_planar_pack_10_ssse3(&y, &u, &v, &mut c, width) };
                    assert_eq!(a, c, "ssse3 10bit width={width}");
                }
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 available; buffers are padded.
                    unsafe { v210_planar_pack_10_avx2(&y, &u, &v, &mut d, width) };
                    assert_eq!(a, d, "avx2 10bit width={width}");
                }
            }
        }
    }

    #[test]
    fn scalar_dispatch_simd_agree_8bit() {
        let mut seed = 0x9ABC_DEF0u32;
        for width in 0..=128usize {
            seed = seed.wrapping_add(1);
            let y = u8_pattern(width + 16, seed);
            let u = u8_pattern(width / 2 + 16, seed ^ 0x55AA_55AA);
            let v = u8_pattern(width / 2 + 16, seed ^ 0xAAAA_5555);
            let mut a = vec![0u8; (width / BLOCK_8) * BLOCK_8_BYTES + 64];
            let mut b = vec![0u8; a.len()];
            let mut c = vec![0u8; a.len()];
            let mut d = vec![0u8; a.len()];
            v210_planar_pack_8_c(&y, &u, &v, &mut a, width);
            v210_planar_pack_8(&y, &u, &v, &mut b, width);
            assert_eq!(a, b, "dispatch 8bit width={width}");
            #[cfg(target_arch = "x86_64")]
            {
                if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                    // SAFETY: SSSE3 available; buffers are padded.
                    unsafe { v210_planar_pack_8_ssse3(&y, &u, &v, &mut c, width) };
                    assert_eq!(a, c, "ssse3 8bit width={width}");
                }
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 available; buffers are padded.
                    unsafe { v210_planar_pack_8_avx2(&y, &u, &v, &mut d, width) };
                    assert_eq!(a, d, "avx2 8bit width={width}");
                }
            }
        }
    }

    #[test]
    fn frame_scalar_dispatch_agree() {
        let mut seed = 0xCAFE_BABEu32;
        for &(width, height) in &[
            (2usize, 1usize),
            (6, 1),
            (12, 2),
            (48, 3),
            (50, 2),
            (52, 4),
            (1920, 2),
            (1922, 3),
        ] {
            for &sf10 in &[1usize, 2] {
                let sf8 = 2usize;
                {
                    seed = seed.wrapping_add(1);
                    let ys = width + 32;
                    let us = width / 2 + 16;
                    let y = u16_pattern(ys * height, seed);
                    let u = u16_pattern(us * height, seed ^ 0x1111_1111);
                    let v = u16_pattern(us * height, seed ^ 0x2222_2222);
                    let (stride, _) = v210_enc_strides(width);
                    let mut a = vec![0u8; stride * height];
                    let mut b = vec![0u8; stride * height];
                    let sa = v210_enc_10_scalar(
                        &y, &u, &v, ys, us, us, &mut a, width, height, sf10,
                    );
                    let sb =
                        v210_enc_10(&y, &u, &v, ys, us, us, &mut b, width, height, sf10);
                    assert_eq!(sa, sb, "10bit stride width={width}");
                    assert_eq!(a, b, "10bit frame width={width} h={height} sf={sf10}");

                    let y8 = u8_pattern(ys * height, seed);
                    let u8 = u8_pattern(us * height, seed ^ 0x3333_3333);
                    let v8 = u8_pattern(us * height, seed ^ 0x4444_4444);
                    let mut a = vec![0u8; stride * height];
                    let mut b = vec![0u8; stride * height];
                    let sa = v210_enc_8_scalar(
                        &y8, &u8, &v8, ys, us, us, &mut a, width, height, sf8,
                    );
                    let sb =
                        v210_enc_8(&y8, &u8, &v8, ys, us, us, &mut b, width, height, sf8);
                    assert_eq!(sa, sb, "8bit stride width={width}");
                    assert_eq!(a, b, "8bit frame width={width} h={height}");
                }
            }
        }
    }

    #[test]
    fn dispatch_mask_fallback() {
        use rustmpeg_util::cpu::{
            av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask,
            AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSSE3,
        };
        let saved_mask = av_get_cpu_flags_mask();
        let width = 96usize;
        let y = u16_pattern(width + 8, 0x1111_2222);
        let u = u16_pattern(width / 2 + 8, 0x3333_4444);
        let v = u16_pattern(width / 2 + 8, 0x5555_6666);
        let mut want = vec![0u8; (width / BLOCK_10) * BLOCK_10_BYTES];
        v210_planar_pack_10_c(&y, &u, &v, &mut want, width);
        let y8 = u8_pattern(width + 16, 0x7777_8888);
        let u8 = u8_pattern(width / 2 + 16, 0x9999_AAAA);
        let v8 = u8_pattern(width / 2 + 16, 0xBBBB_CCCC);
        let mut want8 = vec![0u8; (width / BLOCK_8) * BLOCK_8_BYTES];
        v210_planar_pack_8_c(&y8, &u8, &v8, &mut want8, width);

        av_set_cpu_flags_mask(0);
        let mut got = vec![0u8; want.len()];
        v210_planar_pack_10(&y, &u, &v, &mut got, width);
        assert_eq!(want, got, "masked dispatch 10bit");
        let mut got8 = vec![0u8; want8.len()];
        v210_planar_pack_8(&y8, &u8, &v8, &mut got8, width);
        assert_eq!(want8, got8, "masked dispatch 8bit");

        av_set_cpu_flags_mask(i32::MAX);
        av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSSE3);
        let mut got = vec![0u8; want.len()];
        v210_planar_pack_10(&y, &u, &v, &mut got, width);
        assert_eq!(want, got, "forced dispatch 10bit");
        let mut got8 = vec![0u8; want8.len()];
        v210_planar_pack_8(&y8, &u8, &v8, &mut got8, width);
        assert_eq!(want8, got8, "forced dispatch 8bit");

        av_set_cpu_flags_mask(saved_mask);
        av_force_cpu_flags(-1);
    }
}
