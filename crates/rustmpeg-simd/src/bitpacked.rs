//! Bitpacked 10-bit YUV 4:2:2 unpacking — port of `libavcodec/x86/bitpacked.asm`
//! (release/9.1) and the C reference `bitpacked_unpack_yuv422p10_c` from
//! `libavcodec/bitpacked_dec_init.h`.
//!
//! # Format
//!
//! The bitpacked decoder stores 10-bit YUV 4:2:2 as 20 bits per two pixels:
//! five bytes per pixel pair, packed MSB-first as four 10-bit fields
//! `u[9:0], y0[9:0], v[9:0], y1[9:0]` (see `libavcodec/bitpacked_dec.h`:
//! "width must be a positive multiple of 8; src contains width * 5 / 2
//! bytes").  Per 5-byte group `s0..s4` the C reference computes:
//!
//! ```text
//! u  =  (s0 << 2) | (s1 >> 6)            // no mask: <= 0x3ff naturally
//! v  = ((s2 << 6) | (s3 >> 2)) & 0x3ff
//! y0 = ((s1 << 4) | (s2 >> 4)) & 0x3ff
//! y1 = ((s3 << 8) |  s4     ) & 0x3ff
//! ```
//!
//! # Translation
//!
//! The asm forms four big-endian 16-bit windows per five input bytes
//! (`unpack_shuf`) and multiplies them by 1, 4, 16, 64 (`unpack_mult`) so a
//! common six-bit right shift (`psrlw 6`) aligns all four samples.  The
//! 16-bit wrap-around of `pmullw` truncates exactly the bits the C `& 0x3ff`
//! masks off, so the asm is bit-exact with C for every input byte value.
//!
//! Three SIMD kernels are ported, mirroring `ff_bitpacked_init_x86()`'s
//! priority (AVX512ICL > AVX2 > SSSE3 > C):
//!
//! * `unpack_yuv422p10_ssse3`  ← `INIT_XMM ssse3` — 8 pixels / 20 src bytes
//!   per iteration, `pshufb` + `pmullw` + `psrlw`, then `punpcklqdq` (y) and
//!   `punpckldq` (u/v) to de-interleave.
//! * `unpack_yuv422p10_avx2`   ← `INIT_YMM avx2` — 16 pixels / 40 src bytes
//!   per iteration (`unpack_16` macro) plus an 8-pixel tail block; the
//!   signed 32-bit `sub wd,16 / jl / add wd,16` width bookkeeping is
//!   reproduced exactly.
//! * `unpack_yuv422p10_avx512icl` ← `INIT_ZMM avx512icl` — masked 40-byte
//!   (`k1`) / 20-byte (`k2`) loads, `vpermb` gather + `pmullw`/`psrlw`,
//!   then three `vpermb` de-interleaves (y/u/v); 8-pixel tail first when
//!   `width & 8`, then 16-pixel main loop.
//!
//! # Bit-exactness traps (see also the oracle tests)
//!
//! * **Little-endian word assembly.**  A `pshufb`/`vpermb` mask emits the
//!   *first* output byte as the *low* byte of each 16-bit word: mask
//!   `{1,0,...}` yields word `(s0<<8)|s1`, not `(s1<<8)|s0`.  Reversing this
//!   swaps adjacent source bytes and silently breaks bit-exactness.
//! * **`punpckldq`/`punpcklqdq` interleave 32/64-bit units**, each packing
//!   2/4 `u16` samples.  The asm's `punpckldq` + `vpermq 0xd8` (AVX2 u/v)
//!   and `punpckldq` (SSSE3 u/v) look like they scramble the sample order
//!   but are correct precisely because of this packing.
//! * **`pmullw` wraps at 16 bits.**  The multiply-by-{1,4,16,64} trick relies
//!   on the low-16-bit product; Rust's `*_mullo_epi16` is the same wrapping
//!   low-16-bit multiply and `*_srli_epi16` is a logical shift, so the
//!   intrinsics reproduce the asm bit-for-bit.  The scalar reference must
//!   therefore *not* mask `u` (C doesn't) and must mask `v`/`y0`/`y1` with
//!   `0x3ff`.
//! * **No overread.**  SSSE3 reads exactly 20 bytes per 8-pixel iteration
//!   (`movq`+`pinsrw` twice), AVX2 exactly 40 per 16-pixel iteration, and
//!   AVX512 uses masked loads (`k1`=40 bits, `k2`=20 bits) so the last
//!   iteration never touches a byte past `width * 5 / 2`.
//! * **Alignment.**  The asm loads constants with `mova` (aligned rodata)
//!   and data with `movu`/`movq`; every load/store in this port is
//!   unaligned, which is result-identical and safe for any byte offset.
//!
//! # Limits / contract
//!
//! * The SIMD kernels require `width > 0` and `width % 8 == 0` (FFmpeg's
//!   `BitpackedContext::unpack_yuv422p10` contract).  The public
//!   [`unpack_yuv422p10`] reproduces the decoder's
//!   `bulk = width & ~7` + C-tail decomposition (`bitpacked_decode_yuv422p10`)
//!   and is therefore correct for *every even width*; `width` must be even
//!   (the decoder rejects odd widths with `AVERROR_PATCHWELCOME`).
//! * AVX512 dispatch: FFmpeg gates on `AV_CPU_FLAG_AVX512ICL`, but
//!   `rustmpeg-util` only reports `AV_CPU_FLAG_AVX512` from CPUID.  This port
//!   gates on `has_avx512()` (mask/force respecting) *and* concrete
//!   `avx512f`/`avx512bw`/`avx512vbmi` detection, which never executes an
//!   unsupported instruction and honors `av_force_cpu_flags` /
//!   `av_set_cpu_flags_mask`.
//! * No NEON port here (the task is the x86 asm); non-x86 targets fall back
//!   to the scalar C reference.

// Integer narrowing is the point of this module (10-bit samples in u16,
// signed width bookkeeping mirroring the asm's 32-bit registers).
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::dispatch::{has_avx2, has_avx512, has_ssse3};

/// Byte length consumed by `width` pixels: `width * 5 / 2` (exact for even
/// `width`).
#[inline]
fn src_len(width: usize) -> usize {
    width / 2 * 5
}

// ---------------------------------------------------------------- scalar

/// C reference `bitpacked_unpack_yuv422p10_c`
/// (`libavcodec/bitpacked_dec_init.h`): unpack `width` pixels of 10-bit
/// YUV422 from the 5-bytes-per-pixel-pair packed stream.
///
/// `src` must cover at least `width * 5 / 2` bytes, `y` at least `width`
/// `u16`s, `u`/`v` at least `width / 2`.  `width` must be even (the decoder
/// rejects odd widths).  `src` is never modified.
#[inline]
pub fn unpack_yuv422p10_scalar(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    debug_assert_eq!(width % 2, 0, "width must be even (decoder contract)");
    debug_assert!(src.len() >= src_len(width));
    debug_assert!(y.len() >= width);
    debug_assert!(u.len() >= width / 2);
    debug_assert!(v.len() >= width / 2);
    let mut si = 0usize;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    // C: for (int i = 0; i < width; i += 2) { ... src += 5; }
    for _ in (0..width).step_by(2) {
        let s0 = src[si] as u32;
        let s1 = src[si + 1] as u32;
        let s2 = src[si + 2] as u32;
        let s3 = src[si + 3] as u32;
        let s4 = src[si + 4] as u32;
        u[ui] = ((s0 << 2) | (s1 >> 6)) as u16;
        v[vi] = (((s2 << 6) | (s3 >> 2)) & 0x3ff) as u16;
        y[yi] = (((s1 << 4) | (s2 >> 4)) & 0x3ff) as u16;
        y[yi + 1] = (((s3 << 8) | s4) & 0x3ff) as u16;
        si += 5;
        yi += 2;
        ui += 1;
        vi += 1;
    }
}

// ---------------------------------------------------------------- dispatch

/// Runtime-dispatched `unpack_yuv422p10`: AVX512ICL > AVX2 > SSSE3 > C.
///
/// Mirrors `bitpacked_decode_yuv422p10()`: the multiple-of-8 bulk
/// (`width & !7`) goes through the best available SIMD kernel and the
/// remaining even tail (< 8 pixels) through the C scalar reference, so the
/// result is bit-exact with [`unpack_yuv422p10_scalar`] for every even
/// `width`.  See the module docs for the SIMD width contract.
#[inline]
pub fn unpack_yuv422p10(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    debug_assert_eq!(width % 2, 0, "width must be even (decoder contract)");
    debug_assert!(src.len() >= src_len(width));
    debug_assert!(y.len() >= width);
    debug_assert!(u.len() >= width / 2);
    debug_assert!(v.len() >= width / 2);
    if width == 0 {
        return;
    }
    let bulk = width & !7usize;
    if bulk == 0 {
        // width < 8: the decoder skips the SIMD call (`if (bulk)`) and runs C
        // for the whole row.
        unpack_yuv422p10_scalar(src, y, u, v, width);
        return;
    }
    let (src_head, src_tail) = src.split_at(src_len(bulk));
    let (y_head, y_tail) = y.split_at_mut(bulk);
    let (u_head, u_tail) = u.split_at_mut(bulk / 2);
    let (v_head, v_tail) = v.split_at_mut(bulk / 2);

    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: each branch verifies the CPU feature at runtime (and the
        // concrete instruction-set features for AVX512) before entering the
        // corresponding `#[target_feature]` kernel; the head slices are
        // exactly `bulk` pixels wide with `bulk` a positive multiple of 8,
        // satisfying every kernel's contract.  The kernels only touch the
        // head slices, so the tail slices stay valid for the scalar pass.
        unsafe {
            if has_avx512()
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vbmi")
            {
                unpack_yuv422p10_avx512icl(src_head, y_head, u_head, v_head, bulk);
            } else if has_avx2() && std::is_x86_feature_detected!("avx2") {
                unpack_yuv422p10_avx2(src_head, y_head, u_head, v_head, bulk);
            } else if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
                unpack_yuv422p10_ssse3(src_head, y_head, u_head, v_head, bulk);
            } else {
                unpack_yuv422p10_scalar(src_head, y_head, u_head, v_head, bulk);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        unpack_yuv422p10_scalar(src_head, y_head, u_head, v_head, bulk);
    }

    if width > bulk {
        unpack_yuv422p10_scalar(src_tail, y_tail, u_tail, v_tail, width - bulk);
    }
}

// ---------------------------------------------------------------- shared masks

/// `unpack_shuf` / `unpack_shuf_avx2` low lane: form the four big-endian
/// 16-bit windows per 10-byte (two-group) span.
#[cfg(target_arch = "x86_64")]
const UNPACK_SHUF: [u8; 16] = [
    1, 0, 2, 1, 3, 2, 4, 3, 6, 5, 7, 6, 8, 7, 9, 8,
];
/// AVX2 second lane: same windows for the *next* two groups (bytes 20..29
/// of the 40-byte span), hence the shifted indices.
#[cfg(target_arch = "x86_64")]
const UNPACK_SHUF_AVX2: [u8; 32] = [
    1, 0, 2, 1, 3, 2, 4, 3, 6, 5, 7, 6, 8, 7, 9, 8, 5, 4, 6, 5, 7, 6, 8, 7, 10, 9, 11, 10, 12, 11,
    13, 12,
];
/// `unpack_mult`: `pmullw` factors aligning u/y/v/y1 for the common >>6.
#[cfg(target_arch = "x86_64")]
const UNPACK_MULT: [u16; 8] = [1, 4, 16, 64, 1, 4, 16, 64];
/// `y_shuf`: pick the y words (1,3,5,7) out of the interleaved windows.
#[cfg(target_arch = "x86_64")]
const Y_SHUF: [u8; 16] = [
    2, 3, 6, 7, 10, 11, 14, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];
/// `u_shuf`: pick the u words (0,4).
#[cfg(target_arch = "x86_64")]
const U_SHUF: [u8; 16] = [
    0, 1, 8, 9, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];
/// `v_shuf`: pick the v words (2,6).
#[cfg(target_arch = "x86_64")]
const V_SHUF: [u8; 16] = [
    4, 5, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];

/// AVX512 `unpack_shuf_avx512icl`: 8 groups (16 pixels) per 64-byte permute.
#[cfg(target_arch = "x86_64")]
const UNPACK_SHUF_AVX512: [u8; 64] = [
    1, 0, 2, 1, 3, 2, 4, 3, 6, 5, 7, 6, 8, 7, 9, 8, 11, 10, 12, 11, 13, 12, 14, 13, 16, 15, 17,
    16, 18, 17, 19, 18, 21, 20, 22, 21, 23, 22, 24, 23, 26, 25, 27, 26, 28, 27, 29, 28, 31, 30,
    32, 31, 33, 32, 34, 33, 36, 35, 37, 36, 38, 37, 39, 38,
];
/// AVX512 `y_shuf_avx512icl`: gather all 16 y words (odd words).
#[cfg(target_arch = "x86_64")]
const Y_SHUF_AVX512: [u8; 64] = [
    2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47,
    50, 51, 54, 55, 58, 59, 62, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
/// AVX512 `u_shuf_avx512icl`: gather all 8 u words (0,4,8,...).
#[cfg(target_arch = "x86_64")]
const U_SHUF_AVX512: [u8; 64] = [
    0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
];
/// AVX512 `v_shuf_avx512icl`: gather all 8 v words (2,6,10,...).
#[cfg(target_arch = "x86_64")]
const V_SHUF_AVX512: [u8; 64] = [
    4, 5, 12, 13, 20, 21, 28, 29, 36, 37, 44, 45, 52, 53, 60, 61, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
];

// ---------------------------------------------------------------- SSSE3

/// `ff_bitpacked_unpack_yuv422p10_ssse3` (`INIT_XMM ssse3`): 8 pixels per
/// iteration.  `width` must be a positive multiple of 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn unpack_yuv422p10_ssse3(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3, `width > 0 && width % 8 == 0`, and
    // slices covering `width * 5 / 2` src bytes, `width` y, `width / 2` u/v.
    // Every iteration reads exactly 20 src bytes and writes 16 y / 8 u / 8 v
    // bytes, all unaligned, so the accesses stay inside the slices.
    unsafe {
        let shuf = _mm_loadu_si128(UNPACK_SHUF.as_ptr() as *const __m128i);
        let mult = _mm_loadu_si128(UNPACK_MULT.as_ptr() as *const __m128i);
        let ysh = _mm_loadu_si128(Y_SHUF.as_ptr() as *const __m128i);
        let ush = _mm_loadu_si128(U_SHUF.as_ptr() as *const __m128i);
        let vsh = _mm_loadu_si128(V_SHUF.as_ptr() as *const __m128i);

        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let up = u.as_mut_ptr();
        let vp = v.as_mut_ptr();

        let mut si = 0usize;
        let mut yi = 0usize;
        let mut ui = 0usize;
        let mut vi = 0usize;
        let mut i = 0usize;
        while i < width {
            // movq m0,[src] + pinsrw m0,[src+8],4 ; movq m1,[src+10] +
            // pinsrw m1,[src+18],4  (two 10-byte groups, 20 bytes total)
            let mut m0 = _mm_loadl_epi64(sp.add(si) as *const __m128i);
            m0 = _mm_insert_epi16(m0, (sp.add(si + 8) as *const i16).read_unaligned() as i32, 4);
            let mut m1 = _mm_loadl_epi64(sp.add(si + 10) as *const __m128i);
            m1 = _mm_insert_epi16(m1, (sp.add(si + 18) as *const i16).read_unaligned() as i32, 4);

            m0 = _mm_shuffle_epi8(m0, shuf);
            m1 = _mm_shuffle_epi8(m1, shuf);
            m0 = _mm_mullo_epi16(m0, mult);
            m1 = _mm_mullo_epi16(m1, mult);
            m0 = _mm_srli_epi16(m0, 6);
            m1 = _mm_srli_epi16(m1, 6);

            // y: punpcklqdq of the two y_shuf results -> 8 pixels in order.
            let y0 = _mm_shuffle_epi8(m0, ysh);
            let y1 = _mm_shuffle_epi8(m1, ysh);
            _mm_storeu_si128(yp.add(yi) as *mut __m128i, _mm_unpacklo_epi64(y0, y1));

            // u: punpckldq packs (u0,u1) and (u2,u3) dwords -> 4 u in order.
            let u0 = _mm_shuffle_epi8(m0, ush);
            let u1 = _mm_shuffle_epi8(m1, ush);
            _mm_storel_epi64(up.add(ui) as *mut __m128i, _mm_unpacklo_epi32(u0, u1));

            // v: same with v_shuf.
            let v0 = _mm_shuffle_epi8(m0, vsh);
            let v1 = _mm_shuffle_epi8(m1, vsh);
            _mm_storel_epi64(vp.add(vi) as *mut __m128i, _mm_unpacklo_epi32(v0, v1));

            si += 20;
            yi += 8;
            ui += 4;
            vi += 4;
            i += 8;
        }
    }
}

// ---------------------------------------------------------------- AVX2

/// `ff_bitpacked_unpack_yuv422p10_avx2` (`INIT_YMM avx2`): 16 pixels per
/// main-loop iteration plus an 8-pixel tail.  `width` must be a positive
/// multiple of 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_yuv422p10_avx2(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, `width > 0 && width % 8 == 0`, and
    // slices covering `width * 5 / 2` src bytes, `width` y, `width / 2` u/v.
    // The main loop reads exactly 40 src bytes / writes 32 y / 16 u / 16 v
    // bytes per iteration; the tail reads exactly 20 / writes 16 / 8 / 8.
    // All accesses are unaligned and stay inside the slices.
    unsafe {
        let shuf256 = _mm256_loadu_si256(UNPACK_SHUF_AVX2.as_ptr() as *const __m256i);
        let shuf =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(UNPACK_SHUF.as_ptr() as *const __m128i));
        let mult =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(UNPACK_MULT.as_ptr() as *const __m128i));
        let ysh = _mm256_broadcastsi128_si256(_mm_loadu_si128(Y_SHUF.as_ptr() as *const __m128i));
        let ush = _mm256_broadcastsi128_si256(_mm_loadu_si128(U_SHUF.as_ptr() as *const __m128i));
        let vsh = _mm256_broadcastsi128_si256(_mm_loadu_si128(V_SHUF.as_ptr() as *const __m128i));

        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let up = u.as_mut_ptr();
        let vp = v.as_mut_ptr();

        // Exact reproduction of the asm's signed 32-bit width bookkeeping:
        //   sub wd,16 ; jl .tail ; .loop: unpack_16 ; sub wd,16 ; jge .loop
        //   .tail: add wd,16 ; jz .ret ; <8-pixel tail>
        let mut rem = width as isize - 16;
        let mut si = 0usize;
        let mut yi = 0usize;
        while rem >= 0 {
            // unpack_16: m0 = 32 bytes (groups 0,1 / 4,5), m1 = two 10-byte
            // spans at +10 and +30 (groups 2,3 / 6,7).
            let m0 = _mm256_loadu_si256(sp.add(si) as *const __m256i);
            let mut xm1 = _mm_loadl_epi64(sp.add(si + 10) as *const __m128i);
            xm1 = _mm_insert_epi16(xm1, (sp.add(si + 18) as *const i16).read_unaligned() as i32, 4);
            let mut xm2 = _mm_loadl_epi64(sp.add(si + 30) as *const __m128i);
            xm2 = _mm_insert_epi16(xm2, (sp.add(si + 38) as *const i16).read_unaligned() as i32, 4);
            let m1 = _mm256_inserti128_si256(_mm256_castsi128_si256(xm1), xm2, 1);

            let mut a = _mm256_shuffle_epi8(m0, shuf256);
            let mut b = _mm256_shuffle_epi8(m1, shuf);
            a = _mm256_mullo_epi16(a, mult);
            b = _mm256_mullo_epi16(b, mult);
            a = _mm256_srli_epi16(a, 6);
            b = _mm256_srli_epi16(b, 6);

            // y: punpcklqdq per lane -> 16 pixels in order.
            let ya = _mm256_shuffle_epi8(a, ysh);
            let yb = _mm256_shuffle_epi8(b, ysh);
            _mm256_storeu_si256(yp.add(yi) as *mut __m256i, _mm256_unpacklo_epi64(ya, yb));

            // u: punpckldq per lane then vpermq 0xd8 -> 8 u in order.
            let ua = _mm256_shuffle_epi8(a, ush);
            let ub = _mm256_shuffle_epi8(b, ush);
            let uv = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(ua, ub), 0xd8);
            _mm_storeu_si128(
                up.add(yi / 2) as *mut __m128i,
                _mm256_castsi256_si128(uv),
            );

            // v: same with v_shuf.
            let va = _mm256_shuffle_epi8(a, vsh);
            let vb = _mm256_shuffle_epi8(b, vsh);
            let vv = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(va, vb), 0xd8);
            _mm_storeu_si128(
                vp.add(yi / 2) as *mut __m128i,
                _mm256_castsi256_si128(vv),
            );

            si += 40;
            yi += 16;
            rem -= 16;
        }

        rem += 16;
        if rem != 0 {
            // 8-pixel tail: two 10-byte groups joined into one ymm.
            let mut xm0 = _mm_loadl_epi64(sp.add(si) as *const __m128i);
            xm0 = _mm_insert_epi16(xm0, (sp.add(si + 8) as *const i16).read_unaligned() as i32, 4);
            let mut xm1 = _mm_loadl_epi64(sp.add(si + 10) as *const __m128i);
            xm1 = _mm_insert_epi16(xm1, (sp.add(si + 18) as *const i16).read_unaligned() as i32, 4);
            let m0 = _mm256_inserti128_si256(_mm256_castsi128_si256(xm0), xm1, 1);

            let mut a = _mm256_shuffle_epi8(m0, shuf);
            a = _mm256_mullo_epi16(a, mult);
            a = _mm256_srli_epi16(a, 6);

            let ya = _mm256_shuffle_epi8(a, ysh);
            let lo = _mm256_castsi256_si128(ya);
            let hi = _mm256_extracti128_si256(ya, 1);
            _mm_storeu_si128(yp.add(yi) as *mut __m128i, _mm_unpacklo_epi64(lo, hi));

            let ua = _mm256_shuffle_epi8(a, ush);
            let lo = _mm256_castsi256_si128(ua);
            let hi = _mm256_extracti128_si256(ua, 1);
            _mm_storel_epi64(up.add(yi / 2) as *mut __m128i, _mm_unpacklo_epi32(lo, hi));

            let va = _mm256_shuffle_epi8(a, vsh);
            let lo = _mm256_castsi256_si128(va);
            let hi = _mm256_extracti128_si256(va, 1);
            _mm_storel_epi64(vp.add(yi / 2) as *mut __m128i, _mm_unpacklo_epi32(lo, hi));
        }
    }
}

// ---------------------------------------------------------------- AVX512ICL

/// `ff_bitpacked_unpack_yuv422p10_avx512icl` (`INIT_ZMM avx512icl`): masked
/// 40-byte (`k1`) / 20-byte (`k2`) loads, `vpermb` gather, then three
/// `vpermb` de-interleaves; 8-pixel tail first when `width & 8`, then a
/// 16-pixel main loop.  `width` must be a positive multiple of 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx2")]
unsafe fn unpack_yuv422p10_avx512icl(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX512F+BW+VBMI (and AVX2 for the 256/128-bit
    // stores), `width > 0 && width % 8 == 0`, and slices covering
    // `width * 5 / 2` src bytes, `width` y, `width / 2` u/v.  The masked
    // loads read exactly 40 (k1) / 20 (k2) bytes and the stores write
    // 32/16/16 (main) or 16/8/8 (tail) bytes, all unaligned, so accesses
    // stay inside the slices.
    unsafe {
        let shuf = _mm512_loadu_si512(UNPACK_SHUF_AVX512.as_ptr() as *const __m512i);
        let ysh = _mm512_loadu_si512(Y_SHUF_AVX512.as_ptr() as *const __m512i);
        let ush = _mm512_loadu_si512(U_SHUF_AVX512.as_ptr() as *const __m512i);
        let vsh = _mm512_loadu_si512(V_SHUF_AVX512.as_ptr() as *const __m512i);
        let mult = _mm512_broadcast_i32x4(_mm_loadu_si128(
            UNPACK_MULT.as_ptr() as *const __m128i,
        ));
        // input_mask_avx512icl = 40 bits (8 groups); tail_mask = 20 bits.
        let k1: __mmask64 = 0x0000_00ff_ffff_ffff;
        let k2: __mmask64 = 0x0000_0000_000f_ffff;

        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let up = u.as_mut_ptr();
        let vp = v.as_mut_ptr();

        let mut si = 0usize;
        let mut yi = 0usize;
        let mut rem = width;
        // test wd,8 -> 8-pixel tail block first.
        if rem & 8 != 0 {
            let m0 = _mm512_maskz_loadu_epi8(k2, sp as *const i8);
            let m0 = _mm512_permutexvar_epi8(shuf, m0);
            let m0 = _mm512_mullo_epi16(m0, mult);
            let m0 = _mm512_srli_epi16(m0, 6);

            let yy = _mm512_permutexvar_epi8(ysh, m0);
            _mm_storeu_si128(yp as *mut __m128i, _mm512_castsi512_si128(yy));
            let uu = _mm512_permutexvar_epi8(ush, m0);
            _mm_storel_epi64(up as *mut __m128i, _mm512_castsi512_si128(uu));
            let vv = _mm512_permutexvar_epi8(vsh, m0);
            _mm_storel_epi64(vp as *mut __m128i, _mm512_castsi512_si128(vv));

            si += 20;
            yi += 8;
            rem -= 8;
            if rem == 0 {
                return;
            }
        }
        // Main loop: 16 pixels / 40 src bytes per iteration.
        let mut w = -(rem as isize);
        while w < 0 {
            let m0 = _mm512_maskz_loadu_epi8(k1, sp.add(si) as *const i8);
            let m0 = _mm512_permutexvar_epi8(shuf, m0);
            let m0 = _mm512_mullo_epi16(m0, mult);
            let m0 = _mm512_srli_epi16(m0, 6);

            let yy = _mm512_permutexvar_epi8(ysh, m0);
            _mm256_storeu_si256(yp.add(yi) as *mut __m256i, _mm512_castsi512_si256(yy));
            let uu = _mm512_permutexvar_epi8(ush, m0);
            _mm_storeu_si128(
                up.add(yi / 2) as *mut __m128i,
                _mm512_castsi512_si128(uu),
            );
            let vv = _mm512_permutexvar_epi8(vsh, m0);
            _mm_storeu_si128(
                vp.add(yi / 2) as *mut __m128i,
                _mm512_castsi512_si128(vv),
            );

            si += 40;
            yi += 16;
            w += 16;
        }
    }
}

// ---------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-computed known-answer vector for one 5-byte group.
    fn kat_group(s: [u8; 5]) -> (u16, u16, u16, u16) {
        let s0 = s[0] as u32;
        let s1 = s[1] as u32;
        let s2 = s[2] as u32;
        let s3 = s[3] as u32;
        let s4 = s[4] as u32;
        (
            ((s0 << 2) | (s1 >> 6)) as u16,
            (((s2 << 6) | (s3 >> 2)) & 0x3ff) as u16,
            (((s1 << 4) | (s2 >> 4)) & 0x3ff) as u16,
            (((s3 << 8) | s4) & 0x3ff) as u16,
        )
    }

    #[test]
    fn scalar_known_answer_vectors() {
        // {0x12,0x34,0x56,0x78,0x9A}: u=0x48 v=0x19E y0=0x345 y1=0x09A.
        let groups = [
            ([0x12, 0x34, 0x56, 0x78, 0x9A], (0x48, 0x19E, 0x345, 0x09A)),
            ([0x00, 0x00, 0x00, 0x00, 0x00], (0, 0, 0, 0)),
            ([0xFF, 0xFF, 0xFF, 0xFF, 0xFF], (0x3FF, 0x3FF, 0x3FF, 0x3FF)),
            ([0xFF, 0x00, 0xFF, 0x00, 0xFF], (0x3FC, 0x3C0, 0x00F, 0x0FF)),
            ([0x00, 0xFF, 0x00, 0xFF, 0x00], (0x003, 0x03F, 0x3F0, 0x300)),
            ([0xAA, 0x55, 0xAA, 0x55, 0xAA], (0x2A9, 0x295, 0x15A, 0x1AA)),
            ([0x80, 0x80, 0x80, 0x80, 0x80], (0x202, 0x020, 0x008, 0x080)),
        ];
        for (bytes, want) in groups {
            assert_eq!(kat_group(bytes), want, "KAT {bytes:?}");
            let mut src = Vec::new();
            src.extend_from_slice(&bytes);
            src.extend_from_slice(&bytes); // width 4
            let mut y = vec![0u16; 4];
            let mut u = vec![0u16; 2];
            let mut v = vec![0u16; 2];
            unpack_yuv422p10_scalar(&src, &mut y, &mut u, &mut v, 4);
            assert_eq!(u, [want.0, want.0]);
            assert_eq!(v, [want.1, want.1]);
            assert_eq!(y, [want.2, want.3, want.2, want.3]);
        }
    }

    #[test]
    fn scalar_matches_dispatch_all_even_widths() {
        let mut src = Vec::new();
        let mut st = 0x1234_5678u32;
        for _ in 0..(400 / 2 * 5) {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            src.push((st >> 24) as u8);
        }
        for width in (0..=400usize).step_by(2) {
            let mut y0 = vec![0xA5A5u16; width];
            let mut u0 = vec![0xA5A5u16; width / 2];
            let mut v0 = vec![0xA5A5u16; width / 2];
            let mut y1 = vec![0x5A5Au16; width];
            let mut u1 = vec![0x5A5Au16; width / 2];
            let mut v1 = vec![0x5A5Au16; width / 2];
            unpack_yuv422p10_scalar(&src, &mut y0, &mut u0, &mut v0, width);
            unpack_yuv422p10(&src, &mut y1, &mut u1, &mut v1, width);
            assert_eq!(y0, y1, "y width={width}");
            assert_eq!(u0, u1, "u width={width}");
            assert_eq!(v0, v1, "v width={width}");
        }
    }

    #[test]
    fn zero_width_is_noop() {
        let src = [0u8; 0];
        let mut y = [0u16; 0];
        let mut u = [0u16; 0];
        let mut v = [0u16; 0];
        unpack_yuv422p10(&src, &mut y, &mut u, &mut v, 0);
        unpack_yuv422p10_scalar(&src, &mut y, &mut u, &mut v, 0);
    }
}
