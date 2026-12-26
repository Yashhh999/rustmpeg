//! Block clearing / filling DSP kernels from `libavcodec/x86/blockdsp.asm`
//! (release/9.1).
//!
//! Ported kernels (registered by `ff_blockdsp_init_x86()` in
//! `libavcodec/x86/blockdsp_init.c`):
//!
//! - `clear_block` ← `ff_clear_block_avx` (`CLEAR_BLOCK` with `INIT_YMM avx`):
//!   zeros 64 `int16_t` (128 bytes).  C reference `clear_block_c`
//!   (`memset(block, 0, sizeof(int16_t) * 64)`).
//! - `clear_blocks` ← `ff_clear_blocks_avx` (`CLEAR_BLOCKS`): zeros 6 * 64
//!   `int16_t` (768 bytes).  C reference `clear_blocks_c`.
//! - `fill_block_tab_8` / `fill_block_tab_16` ←
//!   `ff_fill_block_tab_{8,16}_avx2` (`FILL_BLOCK_TAB` with `vpbroadcastb`):
//!   fill `h` rows of 8 (or 16) bytes with `value`, advancing by
//!   `line_size` bytes.  C references `fill_block8_c` / `fill_block16_c`
//!   (the asm always writes groups of 4 rows, so the AVX2 path is only used
//!   when `h % 4 == 0`; any other `h` takes the exact scalar row loop).
//!
//! Bit-exactness notes:
//! - `clear_block`/`clear_blocks` store exactly 128 / 768 bytes and never
//!   touch the canary bytes after the block(s), matching both C and asm.
//! - They use unaligned 256-bit stores (`_mm256_storeu_si256`) so the Rust
//!   slice may start at any 2-byte alignment; the asm's `movdqa` would fault
//!   on unaligned pointers, but the observed bytes are identical.
//! - `fill_block_tab_*` only writes `h` rows on the scalar path and exactly
//!   `h/4` groups of four rows on the AVX2 path; all stores are unaligned
//!   (`_mm_storel_epi64` / `_mm_storeu_si128` match the asm `movq` / `mova`
//!   after the AVX2 broadcast).  Negative `line_size` is not representable
//!   with a slice starting at row 0, so the API takes `usize` and returns
//!   the same rows as C for non-negative strides.

use crate::dispatch::has_avx2;

#[inline]
fn covers_plane(len: usize, stride: usize, w: usize, h: usize) -> bool {
    if h == 0 {
        return true;
    }
    (h - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(w))
        .is_some_and(|need| len >= need)
}

// ---------------------------------------------------------------- scalar

/// `clear_block_c`: `memset(block, 0, sizeof(int16_t) * 64)`.
pub fn clear_block_scalar(block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    block[..64].fill(0);
}

/// `clear_blocks_c`: `memset(blocks, 0, sizeof(int16_t) * 6 * 64)`.
pub fn clear_blocks_scalar(blocks: &mut [i16]) {
    debug_assert!(blocks.len() >= 6 * 64);
    blocks[..6 * 64].fill(0);
}

/// `fill_block8_c`: fill `h` rows of 8 bytes with `value`.
pub fn fill_block_tab_8_scalar(block: &mut [u8], value: u8, line_size: usize, h: usize) {
    debug_assert!(covers_plane(block.len(), line_size, 8, h));
    for row in 0..h {
        let base = row * line_size;
        block[base..base + 8].fill(value);
    }
}

/// `fill_block16_c`: fill `h` rows of 16 bytes with `value`.
pub fn fill_block_tab_16_scalar(block: &mut [u8], value: u8, line_size: usize, h: usize) {
    debug_assert!(covers_plane(block.len(), line_size, 16, h));
    for row in 0..h {
        let base = row * line_size;
        block[base..base + 16].fill(value);
    }
}

// ---------------------------------------------------------------- public dispatch

/// `clear_block`: AVX2 zeroing when available, else C scalar.
pub fn clear_block(block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature checks guard AVX2 execution; the caller
            // contract (debug_assert) guarantees 64 int16 values, and the
            // kernel stores exactly 128 bytes with unaligned stores.
            unsafe { clear_block_avx2(block) };
            return;
        }
    }
    clear_block_scalar(block);
}

/// `clear_blocks`: AVX2 zeroing when available, else C scalar.
pub fn clear_blocks(blocks: &mut [i16]) {
    debug_assert!(blocks.len() >= 6 * 64);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature checks guard AVX2 execution; the caller
            // contract guarantees 6 * 64 int16 values and the kernel stores
            // exactly 768 bytes with unaligned stores.
            unsafe { clear_blocks_avx2(blocks) };
            return;
        }
    }
    clear_blocks_scalar(blocks);
}

/// `fill_block_tab_8`: AVX2 broadcast when available and `h % 4 == 0`, else
/// C scalar.
pub fn fill_block_tab_8(block: &mut [u8], value: u8, line_size: usize, h: usize) {
    debug_assert!(covers_plane(block.len(), line_size, 8, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && h % 4 == 0
            && covers_plane(block.len(), line_size, 8, h)
        {
            // SAFETY: the feature checks guard AVX2 execution; h % 4 == 0
            // means the 4-row store loop runs exactly h/4 times and writes
            // rows 0..h, and covers_plane guarantees row (h-1) has 8 valid
            // bytes inside the slice.  All stores are unaligned.
            unsafe { fill_block_tab_8_avx2(block, value, line_size, h) };
            return;
        }
    }
    fill_block_tab_8_scalar(block, value, line_size, h);
}

/// `fill_block_tab_16`: AVX2 broadcast when available and `h % 4 == 0`, else
/// C scalar.
pub fn fill_block_tab_16(block: &mut [u8], value: u8, line_size: usize, h: usize) {
    debug_assert!(covers_plane(block.len(), line_size, 16, h));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && h % 4 == 0
            && covers_plane(block.len(), line_size, 16, h)
        {
            // SAFETY: the feature checks guard AVX2 execution; h % 4 == 0
            // means the 4-row store loop runs exactly h/4 times and writes
            // rows 0..h, and covers_plane guarantees row (h-1) has 16 valid
            // bytes inside the slice.  All stores are unaligned.
            unsafe { fill_block_tab_16_avx2(block, value, line_size, h) };
            return;
        }
    }
    fill_block_tab_16_scalar(block, value, line_size, h);
}

// ---------------------------------------------------------------- AVX2

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clear_block_avx2(block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and 64 int16 values; four 32-byte
    // unaligned stores cover exactly those 128 bytes.
    unsafe {
        let p = block.as_mut_ptr() as *mut u8;
        let z = _mm256_setzero_si256();
        _mm256_storeu_si256(p as *mut __m256i, z);
        _mm256_storeu_si256(p.add(32) as *mut __m256i, z);
        _mm256_storeu_si256(p.add(64) as *mut __m256i, z);
        _mm256_storeu_si256(p.add(96) as *mut __m256i, z);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clear_blocks_avx2(blocks: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and 6 * 64 int16 values; 24 unaligned
    // 32-byte stores cover exactly 768 bytes.
    unsafe {
        let p = blocks.as_mut_ptr() as *mut u8;
        let z = _mm256_setzero_si256();
        let mut off = 0usize;
        while off < 768 {
            _mm256_storeu_si256(p.add(off) as *mut __m256i, z);
            off += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_block_tab_8_avx2(block: &mut [u8], value: u8, line_size: usize, h: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, h % 4 == 0 and that block covers
    // (h-1)*line_size + 8 bytes.  Each 4-row group writes 8 bytes at
    // row*line_size for row < h.
    unsafe {
        let v = _mm256_set1_epi8(value as i8);
        let lo = _mm256_castsi256_si128(v);
        let p = block.as_mut_ptr();
        let mut y = 0usize;
        while y < h {
            for k in 0..4 {
                let dst = p.add((y + k) * line_size);
                _mm_storel_epi64(dst as *mut __m128i, lo);
            }
            y += 4;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_block_tab_16_avx2(block: &mut [u8], value: u8, line_size: usize, h: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, h % 4 == 0 and that block covers
    // (h-1)*line_size + 16 bytes.  Each 4-row group writes 16 bytes at
    // row*line_size for row < h.
    unsafe {
        let v = _mm256_set1_epi8(value as i8);
        let lo = _mm256_castsi256_si128(v);
        let p = block.as_mut_ptr();
        let mut y = 0usize;
        while y < h {
            for k in 0..4 {
                let dst = p.add((y + k) * line_size);
                _mm_storeu_si128(dst as *mut __m128i, lo);
            }
            y += 4;
        }
    }
}
