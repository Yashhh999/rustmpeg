//! Byte-swap DSP kernel from `libavcodec/x86/bswapdsp.asm` (release/9.1).
//!
//! Ported kernel (registered by `ff_bswapdsp_init_x86()` in
//! `libavcodec/x86/bswapdsp_init.c`):
//!
//! - `bswap_buf` ← `ff_bswap32_buf_avx2` (`BSWAP_LOOPS` with `INIT_YMM avx2`
//!   and `pshufb`): byte-reverses `w` 32-bit words in place (from `src` to
//!   `dst`).  C reference `bswap_buf` in `libavcodec/bswapdsp.c`:
//!   `dst[i] = av_bswap32(src[i])` for `i < w`.
//!
//! Bit-exactness notes / traps:
//! - The asm's AVX2 path decomposes `w` as `16*w/16` plus tail bits
//!   `8, 4, 2, 1` (32, 16, 8, 4 bytes respectively).  The 8- and 4-word
//!   tails use the `pshufb` mask in the low 128-bit lane; the final 1-word
//!   tail uses `bswap r32d`.  This port reproduces that exact decomposition
//!   (`w >> 4` iterations of 16 words, then `w & 8`, `w & 4`, `w & 2`,
//!   `w & 1`).
//! - `pb_bswap32` = `{3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12}` is broadcast
//!   to both 128-bit lanes with `vbroadcasti128` so `vpshufb` reverses each
//!   32-bit word independently in every lane.
//! - The asm loads/stores with `movu` (`BSWAP_LOOPS u`) for the AVX2 path;
//!   all this port's 32/16/8-byte vector loads and stores are unaligned
//!   (`_mm256_loadu_si256`, `_mm_loadu_si128`, `_mm_loadl_epi64`), so any
//!   byte offset is safe.
//! - `bswap16_buf` from `bswapdsp.c` has no x86 assembly implementation and
//!   is therefore not part of this module.

use crate::dispatch::has_avx2;

// ---------------------------------------------------------------- scalar

/// `bswap_buf`: copy `w` byte-swapped 32-bit words from `src` to `dst`.
///
/// `dst` and `src` are byte slices covering at least `w * 4` bytes; they may
/// start at any byte offset.  `src` is never modified.
pub fn bswap_buf_scalar(dst: &mut [u8], src: &[u8], w: usize) {
    debug_assert!(dst.len() >= w.saturating_mul(4));
    debug_assert!(src.len() >= w.saturating_mul(4));
    for i in 0..w {
        let s = i * 4;
        let a = src[s];
        let b = src[s + 1];
        let c = src[s + 2];
        let d = src[s + 3];
        dst[s] = d;
        dst[s + 1] = c;
        dst[s + 2] = b;
        dst[s + 3] = a;
    }
}

// ---------------------------------------------------------------- public dispatch

/// `bswap_buf`: AVX2 `pshufb` path when available, else C scalar.
pub fn bswap_buf(dst: &mut [u8], src: &[u8], w: usize) {
    debug_assert!(dst.len() >= w.saturating_mul(4));
    debug_assert!(src.len() >= w.saturating_mul(4));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && w > 0
            && w.checked_mul(4)
                .is_some_and(|need| dst.len() >= need && src.len() >= need)
        {
            // SAFETY: the feature checks guard AVX2 execution; the length
            // checks guarantee every load/store for `w` words stays in
            // bounds, and the asm bit-decomposition covers exactly `w`
            // words (16-word loop, then 8/4/2/1-word tails).  All vector
            // accesses are unaligned.
            unsafe { bswap_buf_avx2(dst, src, w) };
            return;
        }
    }
    bswap_buf_scalar(dst, src, w);
}

// ---------------------------------------------------------------- AVX2

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bswap_buf_avx2(dst: &mut [u8], src: &[u8], w: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, w > 0 and that dst/src cover w*4
    // bytes.  The index `word` advances by the exact chunk sizes consumed
    // (16 then 8/4/2/1 words), so every access lies inside [0, w*4).
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mask128 = _mm_setr_epi8(
            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        );
        let mask256 = _mm256_broadcastsi128_si256(mask128);

        let mut word = 0usize;
        let blocks = w >> 4;
        for _ in 0..blocks {
            let byte = word * 4;
            let a = _mm256_loadu_si256(sp.add(byte) as *const __m256i);
            let b = _mm256_loadu_si256(sp.add(byte + 32) as *const __m256i);
            let ra = _mm256_shuffle_epi8(a, mask256);
            let rb = _mm256_shuffle_epi8(b, mask256);
            _mm256_storeu_si256(dp.add(byte) as *mut __m256i, ra);
            _mm256_storeu_si256(dp.add(byte + 32) as *mut __m256i, rb);
            word += 16;
        }
        if w & 8 != 0 {
            let byte = word * 4;
            let a = _mm256_loadu_si256(sp.add(byte) as *const __m256i);
            let r = _mm256_shuffle_epi8(a, mask256);
            _mm256_storeu_si256(dp.add(byte) as *mut __m256i, r);
            word += 8;
        }
        if w & 4 != 0 {
            let byte = word * 4;
            let a = _mm_loadu_si128(sp.add(byte) as *const __m128i);
            let r = _mm_shuffle_epi8(a, mask128);
            _mm_storeu_si128(dp.add(byte) as *mut __m128i, r);
            word += 4;
        }
        if w & 2 != 0 {
            let byte = word * 4;
            let a = _mm_loadl_epi64(sp.add(byte) as *const __m128i);
            let r = _mm_shuffle_epi8(a, mask128);
            _mm_storel_epi64(dp.add(byte) as *mut __m128i, r);
            word += 2;
        }
        if w & 1 != 0 {
            let byte = word * 4;
            let v = (sp.add(byte) as *const u32).read_unaligned().swap_bytes();
            (dp.add(byte) as *mut u32).write_unaligned(v);
        }
    }
}
