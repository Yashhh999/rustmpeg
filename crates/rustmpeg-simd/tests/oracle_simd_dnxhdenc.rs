//! Exhaustive differential oracle for `rustmpeg_simd::dnxhdenc`.
//!
//! Oracle: independent literal transcriptions of the C reference
//! (`libavcodec/dnxhdenc.c`, FFmpeg release/9.1):
//!
//! - `dnxhd_8bit_get_pixels_8x4_sym`  -> `c_get_pixels_8x4_sym`
//! - `dnxhd_10bit_get_pixels_8x4_sym` -> `c_get_pixels_8x4_sym_10bit`
//! - `dnxhd_ssd_block`                -> `c_dnxhd_ssd_block`
//!
//! Every SIMD path (SSE2 = the literal `libavcodec/x86/dnxhdenc.asm`
//! translation, AVX2 = bit-exact extension), the runtime-dispatched entry
//! points and the scalar fallbacks are compared against those oracles over:
//!
//! - every stride around the row size plus large, negative, zero and
//!   byte-overlapping strides (the kernels are fixed-size - 4 rows x 8
//!   samples - so "tails" are covered by overlapping/odd strides and
//!   unaligned offsets rather than length tails),
//! - every source offset 0..=15 (unaligned loads) and odd block alignments,
//! - lane-position checks: one distinctive sample planted at every
//!   (row, column) and every (row, column) of the mirror,
//! - exhaustive small domains: all 256 byte values at every 8-bit position,
//!   all 65536 `u16` values at every 10-bit row,
//! - edge patterns (all-zero, all-ones, ramps, checkerboards, random),
//! - canary bytes around the source plane and around the destination block,
//!   proving no write leaves the requested range and the source is never
//!   modified,
//! - the `dnxhd_ssd_block` i16-wrap trap: `d = 32767 - (-32768) = 65535`
//!   whose square exceeds `i32::MAX`, plus accumulation wrapping,
//! - the util CPU-flag mask forcing the scalar C path (dispatch parity).

// Byte-exact DSP tests inherently cast between u8/i16/i32/u64 and drive index
// loops; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::similar_names
)]

use rustmpeg_simd::dispatch::{has_avx2, has_sse2};
use rustmpeg_simd::dnxhdenc::{
    dnxhd_ssd_block, dnxhd_ssd_block_scalar, get_pixels_8x4_sym, get_pixels_8x4_sym_10bit,
    get_pixels_8x4_sym_10bit_scalar, get_pixels_8x4_sym_scalar, BLOCK_LEN, SYM_ROW_BYTES_10,
    SYM_ROW_BYTES_8, SYM_ROWS,
};

#[cfg(target_arch = "x86_64")]
use rustmpeg_simd::dnxhdenc::{
    dnxhd_ssd_block_avx2, dnxhd_ssd_block_sse2, get_pixels_8x4_sym_10bit_avx2,
    get_pixels_8x4_sym_10bit_sse2, get_pixels_8x4_sym_avx2, get_pixels_8x4_sym_sse2,
};

/// Large enough for every stride/offset combination exercised below with
/// `SRC` in the middle (see [`row_range`]).
const BUF_LEN: usize = 1 << 13;
const SRC: usize = 4096;
const CANARY: u8 = 0xA5;
const CANARY_I16: i16 = 0x1234;

// ---------------------------------------------------------------- oracles

/// Literal `dnxhd_8bit_get_pixels_8x4_sym` (libavcodec/dnxhdenc.c),
/// transcribed independently of the module: a byte pointer walks the four
/// rows and each gathered row is written to both mirror positions.
fn c_get_pixels_8x4_sym(block: &mut [i16], pixels: &[u8], src: usize, line_size: isize) {
    let mut rows = [[0i16; 8]; SYM_ROWS];
    let mut p = src as i64;
    for row in rows.iter_mut() {
        for v in row.iter_mut() {
            *v = pixels[p as usize] as i16;
            p += 1;
        }
        p += line_size as i64 - 8;
    }
    for (i, row) in rows.iter().enumerate() {
        block[i * 8..i * 8 + 8].copy_from_slice(row);
        block[(2 * SYM_ROWS - 1 - i) * 8..(2 * SYM_ROWS - 1 - i) * 8 + 8].copy_from_slice(row);
    }
}

/// Literal `dnxhd_10bit_get_pixels_8x4_sym` (libavcodec/dnxhdenc.c):
/// byte-by-byte walk, native-endian `u16` gathers, both mirror positions.
fn c_get_pixels_8x4_sym_10bit(block: &mut [i16], pixels: &[u8], src: usize, line_size: isize) {
    let mut p = src as i64;
    for i in 0..SYM_ROWS {
        for x in 0..8 {
            let v = i16::from_ne_bytes([pixels[p as usize], pixels[p as usize + 1]]);
            block[i * 8 + x] = v;
            block[(2 * SYM_ROWS - 1 - i) * 8 + x] = v;
            p += 2;
        }
        p += line_size as i64 - 16;
    }
}

/// Literal `dnxhd_ssd_block` (libavcodec/dnxhdenc.c): C `int` accumulation
/// with wrapping two's-complement semantics.
fn c_dnxhd_ssd_block(qblock: &[i16], block: &[i16]) -> i32 {
    let mut score = 0i32;
    for i in 0..BLOCK_LEN {
        let d = i32::from(block[i]) - i32::from(qblock[i]);
        score = score.wrapping_add(d.wrapping_mul(d));
    }
    score
}

// ---------------------------------------------------------------- helpers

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

/// Lowest/highest byte offset touched by the four source rows.
fn row_range(src: usize, line_size: isize, row_bytes: usize) -> (i64, i64) {
    let s = src as i64;
    let ls = line_size as i64;
    let rb = row_bytes as i64;
    let mut lo = s;
    let mut hi = s + rb;
    for i in 1..SYM_ROWS {
        let r = s + i as i64 * ls;
        lo = lo.min(r);
        hi = hi.max(r + rb);
    }
    (lo, hi)
}

fn avx2_ok() -> bool {
    has_avx2() && std::is_x86_feature_detected!("avx2")
}

/// All strides exercised: around the row size, large, negative, zero and
/// byte-overlapping (the fixed-size kernels have no length tail; these are
/// the "all tails" edge cases).
const STRIDES_8: [isize; 19] = [
    8, 16, 24, 32, 48, 64, 100, -8, -16, -24, -32, -48, -64, 0, 1, 2, 7, 9, 15,
];
const STRIDES_10: [isize; 17] = [
    16, 32, 48, 64, 100, -16, -32, -48, -64, 0, 1, 2, 15, 17, 31, 33, 63,
];

/// Every source offset probed for unaligned loads.
const OFFSETS: [usize; 18] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 31,
];

/// Edge patterns for the 8-bit plane (see `fill_edge`).
const EDGE_PATTERNS: usize = 8;

fn fill_edge(buf: &mut [u8], pattern: usize, seed: u32) {
    let mut s = seed;
    for (i, v) in buf.iter_mut().enumerate() {
        *v = match pattern {
            0 => 0,
            1 => 0xFF,
            2 => 0x80,
            3 => (i & 0xFF) as u8,
            4 => if i % 2 == 0 { 0 } else { 0xFF },
            5 => if i % 3 == 0 { 0xFF } else { 0 },
            6 => if i % 5 == 0 { 1 } else { 0 },
            _ => {
                s = lcg_next(&mut s);
                (s >> 24) as u8
            }
        };
    }
}

fn fill_edge_10(buf: &mut [u8], pattern: usize, seed: u32) {
    let mut s = seed;
    for i in 0..buf.len() / 2 {
        let v: u16 = match pattern {
            0 => 0,
            1 => 0xFFFF,
            2 => 0x03FF,
            3 => 0x8000,
            4 => (i & 0x3FF) as u16,
            5 => if i % 2 == 0 { 0 } else { 0xFFFF },
            6 => if i % 3 == 0 { 0x03FF } else { 0x8000 },
            _ => {
                s = lcg_next(&mut s);
                (s >> 16) as u16
            }
        };
        buf[2 * i] = (v & 0xFF) as u8;
        buf[2 * i + 1] = (v >> 8) as u8;
    }
}

/// Run every 8-bit kernel on the same input and compare against the
/// independent C oracle.
fn check_8bit(pixels: &[u8], src: usize, stride: isize) {
    let mut want = [0i16; BLOCK_LEN];
    c_get_pixels_8x4_sym(&mut want, pixels, src, stride);

    let mut scalar = [0i16; BLOCK_LEN];
    get_pixels_8x4_sym_scalar(&mut scalar, pixels, src, stride);
    assert_eq!(want, scalar, "scalar 8bit stride={stride} src={src}");

    let mut disp = [0i16; BLOCK_LEN];
    get_pixels_8x4_sym(&mut disp, pixels, src, stride);
    assert_eq!(want, disp, "dispatch 8bit stride={stride} src={src}");

    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            let mut sse2 = [0i16; BLOCK_LEN];
            // SAFETY: SSE2 is available; `pixels` covers every row.
            unsafe { get_pixels_8x4_sym_sse2(&mut sse2, pixels, src, stride) };
            assert_eq!(want, sse2, "sse2 8bit stride={stride} src={src}");
        }
        if avx2_ok() {
            let mut avx2 = [0i16; BLOCK_LEN];
            // SAFETY: AVX2 is available; `pixels` covers every row.
            unsafe { get_pixels_8x4_sym_avx2(&mut avx2, pixels, src, stride) };
            assert_eq!(want, avx2, "avx2 8bit stride={stride} src={src}");
        }
    }
}

/// Run every 10-bit kernel on the same input and compare against the
/// independent C oracle.
fn check_10bit(pixels: &[u8], src: usize, stride: isize) {
    let mut want = [0i16; BLOCK_LEN];
    c_get_pixels_8x4_sym_10bit(&mut want, pixels, src, stride);

    let mut scalar = [0i16; BLOCK_LEN];
    get_pixels_8x4_sym_10bit_scalar(&mut scalar, pixels, src, stride);
    assert_eq!(want, scalar, "scalar 10bit stride={stride} src={src}");

    let mut disp = [0i16; BLOCK_LEN];
    get_pixels_8x4_sym_10bit(&mut disp, pixels, src, stride);
    assert_eq!(want, disp, "dispatch 10bit stride={stride} src={src}");

    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            let mut sse2 = [0i16; BLOCK_LEN];
            // SAFETY: SSE2 is available; `pixels` covers every row.
            unsafe { get_pixels_8x4_sym_10bit_sse2(&mut sse2, pixels, src, stride) };
            assert_eq!(want, sse2, "sse2 10bit stride={stride} src={src}");
        }
        if avx2_ok() {
            let mut avx2 = [0i16; BLOCK_LEN];
            // SAFETY: AVX2 is available; `pixels` covers every row.
            unsafe { get_pixels_8x4_sym_10bit_avx2(&mut avx2, pixels, src, stride) };
            assert_eq!(want, avx2, "avx2 10bit stride={stride} src={src}");
        }
    }
}

/// Run every `dnxhd_ssd_block` kernel and compare against the C oracle.
fn check_ssd(qblock: &[i16], block: &[i16], tag: &str) {
    let want = c_dnxhd_ssd_block(qblock, block);
    assert_eq!(
        want,
        dnxhd_ssd_block_scalar(qblock, block),
        "scalar {tag}"
    );
    assert_eq!(want, dnxhd_ssd_block(qblock, block), "dispatch {tag}");
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is available; both slices are 64 i16.
            unsafe {
                assert_eq!(want, dnxhd_ssd_block_sse2(qblock, block), "sse2 {tag}");
            }
        }
        if avx2_ok() {
            // SAFETY: AVX2 is available; both slices are 64 i16.
            unsafe {
                assert_eq!(want, dnxhd_ssd_block_avx2(qblock, block), "avx2 {tag}");
            }
        }
    }
}

// ---------------------------------------------------------------- tests

#[test]
fn constants_match_upstream() {
    assert_eq!(BLOCK_LEN, 64);
    assert_eq!(SYM_ROWS, 4);
    assert_eq!(SYM_ROW_BYTES_8, 8);
    assert_eq!(SYM_ROW_BYTES_10, 16);
}

#[test]
fn known_answer_8bit() {
    // Rows 0..7, 8..15, 16..23, 24..31 mirrored into the symmetric block.
    let mut pixels = vec![0u8; 3 * 8 + 8];
    for i in 0..32 {
        pixels[i] = i as u8;
    }
    let mut block = [0i16; BLOCK_LEN];
    c_get_pixels_8x4_sym(&mut block, &pixels, 0, 8);
    for r in 0..8 {
        let src_row = if r < 4 { r } else { 7 - r };
        for x in 0..8 {
            assert_eq!(block[r * 8 + x], (src_row * 8 + x) as i16, "r={r} x={x}");
        }
    }
}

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
    c_get_pixels_8x4_sym_10bit(&mut block, &pixels, 0, 32);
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

#[test]
fn get_pixels_8bit_scalar_matches_c() {
    let mut seed = 0x1234_5678u32;
    for &stride in &STRIDES_8 {
        for &off in &OFFSETS {
            seed = seed.wrapping_add(1);
            let mut base = vec![0u8; BUF_LEN];
            fill_edge(&mut base, 7, seed);
            check_8bit(&base, SRC + off, stride);
        }
    }
}

#[test]
fn get_pixels_10bit_scalar_matches_c() {
    let mut seed = 0x9ABC_DEF0u32;
    for &stride in &STRIDES_10 {
        for &off in &OFFSETS {
            seed = seed.wrapping_add(1);
            let mut base = vec![0u8; BUF_LEN];
            fill_edge_10(&mut base, 7, seed);
            check_10bit(&base, SRC + off, stride);
        }
    }
}

#[test]
fn get_pixels_8bit_edge_patterns() {
    let mut seed = 0x0FED_CBA9u32;
    for &stride in &STRIDES_8 {
        for pat in 0..EDGE_PATTERNS {
            seed = seed.wrapping_add(0x9E37_79B9);
            let mut base = vec![CANARY; BUF_LEN];
            let (lo, hi) = row_range(SRC, stride, SYM_ROW_BYTES_8);
            fill_edge(&mut base[lo as usize..hi as usize], pat, seed);
            check_8bit(&base, SRC, stride);
        }
    }
}

#[test]
fn get_pixels_10bit_edge_patterns() {
    let mut seed = 0xCAFE_BABEu32;
    for &stride in &STRIDES_10 {
        for pat in 0..EDGE_PATTERNS {
            seed = seed.wrapping_add(0x85EB_CA6B);
            let mut base = vec![CANARY; BUF_LEN];
            let (lo, hi) = row_range(SRC, stride, SYM_ROW_BYTES_10);
            fill_edge_10(&mut base[lo as usize..hi as usize], pat, seed);
            check_10bit(&base, SRC, stride);
        }
    }
}

#[test]
fn get_pixels_8bit_lane_positions() {
    // Plant one distinctive sample at every (row, column); everything else
    // zero.  Verifies the exact lane mapping and the mirror.
    for r in 0..SYM_ROWS {
        for c in 0..8 {
            for &v in &[0u8, 1, 0x7F, 0x80, 0xFE, 0xFF] {
                let mut pixels = vec![0u8; 3 * 8 + 8];
                pixels[r * 8 + c] = v;
                let mut want = [0i16; BLOCK_LEN];
                c_get_pixels_8x4_sym(&mut want, &pixels, 0, 8);
                for r2 in 0..8 {
                    for x in 0..8 {
                        let expect = if (r2 == r || r2 == 7 - r) && x == c {
                            v as i16
                        } else {
                            0
                        };
                        assert_eq!(want[r2 * 8 + x], expect, "r={r} c={c} v={v}");
                    }
                }
                let mut got = [0i16; BLOCK_LEN];
                get_pixels_8x4_sym(&mut got, &pixels, 0, 8);
                assert_eq!(want, got, "dispatch r={r} c={c} v={v}");
                #[cfg(target_arch = "x86_64")]
                {
                    if has_sse2() {
                        let mut sse2 = [0i16; BLOCK_LEN];
                        // SAFETY: SSE2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_sse2(&mut sse2, &pixels, 0, 8) };
                        assert_eq!(want, sse2, "sse2 r={r} c={c} v={v}");
                    }
                    if avx2_ok() {
                        let mut avx2 = [0i16; BLOCK_LEN];
                        // SAFETY: AVX2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_avx2(&mut avx2, &pixels, 0, 8) };
                        assert_eq!(want, avx2, "avx2 r={r} c={c} v={v}");
                    }
                }
            }
        }
    }
}

#[test]
fn get_pixels_10bit_lane_positions() {
    for r in 0..SYM_ROWS {
        for c in 0..8 {
            for &v in &[0u16, 1, 0x3FF, 0x400, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF] {
                let mut pixels = vec![0u8; 3 * 16 + 16];
                let b = v.to_ne_bytes();
                pixels[r * 16 + 2 * c] = b[0];
                pixels[r * 16 + 2 * c + 1] = b[1];
                let mut want = [0i16; BLOCK_LEN];
                c_get_pixels_8x4_sym_10bit(&mut want, &pixels, 0, 16);
                for r2 in 0..8 {
                    for x in 0..8 {
                        let expect = if (r2 == r || r2 == 7 - r) && x == c {
                            v as i16
                        } else {
                            0
                        };
                        assert_eq!(want[r2 * 8 + x], expect, "r={r} c={c} v={v}");
                    }
                }
                let mut got = [0i16; BLOCK_LEN];
                get_pixels_8x4_sym_10bit(&mut got, &pixels, 0, 16);
                assert_eq!(want, got, "dispatch r={r} c={c} v={v}");
                #[cfg(target_arch = "x86_64")]
                {
                    if has_sse2() {
                        let mut sse2 = [0i16; BLOCK_LEN];
                        // SAFETY: SSE2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_10bit_sse2(&mut sse2, &pixels, 0, 16) };
                        assert_eq!(want, sse2, "sse2 r={r} c={c} v={v}");
                    }
                    if avx2_ok() {
                        let mut avx2 = [0i16; BLOCK_LEN];
                        // SAFETY: AVX2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_10bit_avx2(&mut avx2, &pixels, 0, 16) };
                        assert_eq!(want, avx2, "avx2 r={r} c={c} v={v}");
                    }
                }
            }
        }
    }
}

#[test]
fn get_pixels_8bit_exhaustive_byte_values() {
    // All 256 byte values at every one of the 32 (row, column) positions.
    let mut pixels = vec![0u8; 3 * 8 + 8];
    for v in 0..=255u16 {
        for r in 0..SYM_ROWS {
            for c in 0..8 {
                pixels.iter_mut().for_each(|x| *x = 0);
                pixels[r * 8 + c] = v as u8;
                let mut want = [0i16; BLOCK_LEN];
                c_get_pixels_8x4_sym(&mut want, &pixels, 0, 8);
                let mut scalar = [0i16; BLOCK_LEN];
                get_pixels_8x4_sym_scalar(&mut scalar, &pixels, 0, 8);
                assert_eq!(want, scalar, "scalar v={v} r={r} c={c}");
                let mut disp = [0i16; BLOCK_LEN];
                get_pixels_8x4_sym(&mut disp, &pixels, 0, 8);
                assert_eq!(want, disp, "dispatch v={v} r={r} c={c}");
                #[cfg(target_arch = "x86_64")]
                {
                    if has_sse2() {
                        let mut sse2 = [0i16; BLOCK_LEN];
                        // SAFETY: SSE2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_sse2(&mut sse2, &pixels, 0, 8) };
                        assert_eq!(want, sse2, "sse2 v={v} r={r} c={c}");
                    }
                    if avx2_ok() {
                        let mut avx2 = [0i16; BLOCK_LEN];
                        // SAFETY: AVX2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_avx2(&mut avx2, &pixels, 0, 8) };
                        assert_eq!(want, avx2, "avx2 v={v} r={r} c={c}");
                    }
                }
            }
        }
    }
}

#[test]
fn get_pixels_10bit_exhaustive_u16_values() {
    // All 65536 u16 values at every row (column 0), checking the full block
    // (planted lane, its mirror, and every other lane must be zero).
    let mut pixels = vec![0u8; 3 * 16 + 16];
    for v in 0..=65535u32 {
        for r in 0..SYM_ROWS {
            pixels.iter_mut().for_each(|x| *x = 0);
            let b = (v as u16).to_ne_bytes();
            pixels[r * 16] = b[0];
            pixels[r * 16 + 1] = b[1];
            let mut want = [0i16; BLOCK_LEN];
            c_get_pixels_8x4_sym_10bit(&mut want, &pixels, 0, 16);
            let mut scalar = [0i16; BLOCK_LEN];
            get_pixels_8x4_sym_10bit_scalar(&mut scalar, &pixels, 0, 16);
            assert_eq!(want, scalar, "scalar v={v} r={r}");
            let mut disp = [0i16; BLOCK_LEN];
            get_pixels_8x4_sym_10bit(&mut disp, &pixels, 0, 16);
            assert_eq!(want, disp, "dispatch v={v} r={r}");
            #[cfg(target_arch = "x86_64")]
            {
                if has_sse2() {
                    let mut sse2 = [0i16; BLOCK_LEN];
                    // SAFETY: SSE2 available; buffer covers the rows.
                    unsafe { get_pixels_8x4_sym_10bit_sse2(&mut sse2, &pixels, 0, 16) };
                    assert_eq!(want, sse2, "sse2 v={v} r={r}");
                }
                if avx2_ok() {
                    let mut avx2 = [0i16; BLOCK_LEN];
                    // SAFETY: AVX2 available; buffer covers the rows.
                    unsafe { get_pixels_8x4_sym_10bit_avx2(&mut avx2, &pixels, 0, 16) };
                    assert_eq!(want, avx2, "avx2 v={v} r={r}");
                }
            }
        }
    }
}

#[test]
fn get_pixels_10bit_boundary_values_all_positions() {
    let boundary: [u16; 13] = [
        0, 1, 2, 0x3FF, 0x400, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF, 0x1234, 0xABCD, 0x5555, 0xAAAA,
    ];
    let mut pixels = vec![0u8; 3 * 16 + 16];
    for &v in &boundary {
        for r in 0..SYM_ROWS {
            for c in 0..8 {
                pixels.iter_mut().for_each(|x| *x = 0);
                let b = v.to_ne_bytes();
                pixels[r * 16 + 2 * c] = b[0];
                pixels[r * 16 + 2 * c + 1] = b[1];
                let mut want = [0i16; BLOCK_LEN];
                c_get_pixels_8x4_sym_10bit(&mut want, &pixels, 0, 16);
                let mut disp = [0i16; BLOCK_LEN];
                get_pixels_8x4_sym_10bit(&mut disp, &pixels, 0, 16);
                assert_eq!(want, disp, "dispatch v={v} r={r} c={c}");
                #[cfg(target_arch = "x86_64")]
                {
                    if has_sse2() {
                        let mut sse2 = [0i16; BLOCK_LEN];
                        // SAFETY: SSE2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_10bit_sse2(&mut sse2, &pixels, 0, 16) };
                        assert_eq!(want, sse2, "sse2 v={v} r={r} c={c}");
                    }
                    if avx2_ok() {
                        let mut avx2 = [0i16; BLOCK_LEN];
                        // SAFETY: AVX2 available; buffer covers the rows.
                        unsafe { get_pixels_8x4_sym_10bit_avx2(&mut avx2, &pixels, 0, 16) };
                        assert_eq!(want, avx2, "avx2 v={v} r={r} c={c}");
                    }
                }
            }
        }
    }
}

#[test]
fn get_pixels_canary() {
    // Source canary: the kernels only read the four rows; every other byte
    // of the plane must be untouched.  Block canary: only the first 64 i16
    // of a larger destination buffer may be written.
    for &stride in &[8isize, 16, 32, -8, -16, -32, 0] {
        for &off in &[0usize, 1, 3, 7, 15] {
            let mut base = vec![CANARY; BUF_LEN];
            let mut st = 0x55AA_55AAu32 ^ (stride as u32) ^ (off as u32);
            let (lo, hi) = row_range(SRC + off, stride, SYM_ROW_BYTES_8);
            for i in lo..hi {
                base[i as usize] = (lcg_next(&mut st) >> 24) as u8;
            }
            let snapshot = base.clone();
            let mut big = [CANARY_I16; BLOCK_LEN + 8];
            let (head, tail) = big.split_at_mut(BLOCK_LEN);
            get_pixels_8x4_sym(head, &base, SRC + off, stride);
            assert_eq!(base, snapshot, "source modified stride={stride} off={off}");
            assert!(
                tail.iter().all(|&v| v == CANARY_I16),
                "block canary clobbered stride={stride} off={off}"
            );
            // 10-bit
            let mut base10 = vec![CANARY; BUF_LEN];
            let mut st = 0x33CC_33CCu32 ^ (stride as u32) ^ (off as u32);
            let (lo, hi) = row_range(SRC + off, stride, SYM_ROW_BYTES_10);
            for i in lo..hi {
                base10[i as usize] = (lcg_next(&mut st) >> 24) as u8;
            }
            let snapshot = base10.clone();
            let mut big = [CANARY_I16; BLOCK_LEN + 8];
            let (head, tail) = big.split_at_mut(BLOCK_LEN);
            get_pixels_8x4_sym_10bit(head, &base10, SRC + off, stride);
            assert_eq!(base10, snapshot, "source10 modified stride={stride} off={off}");
            assert!(
                tail.iter().all(|&v| v == CANARY_I16),
                "block10 canary clobbered stride={stride} off={off}"
            );
        }
    }
}

#[test]
fn get_pixels_unaligned_block() {
    // The destination block at every i16 offset (2-byte misalignment) and
    // every byte offset of the source; the kernels use unaligned stores.
    // `SRC` keeps negative strides inside the plane.
    for &stride in &[8isize, 16, 32, -16] {
        for block_off in 0..8usize {
            for src_off in 0..16usize {
                let base = pattern(BUF_LEN, 0xABCD_1234 ^ block_off as u32 ^ src_off as u32);
                let mut big = vec![CANARY_I16; BLOCK_LEN + block_off + 8];
                let (head, tail) = big.split_at_mut(block_off + BLOCK_LEN);
                get_pixels_8x4_sym(&mut head[block_off..], &base, SRC + src_off, stride);
                assert!(
                    tail.iter().all(|&v| v == CANARY_I16),
                    "block canary clobbered stride={stride} boff={block_off} soff={src_off}"
                );
                // The first block_off i16 (before the block) must be intact.
                assert!(
                    head[..block_off].iter().all(|&v| v == CANARY_I16),
                    "pre-block canary clobbered stride={stride} boff={block_off}"
                );
                let mut want = [0i16; BLOCK_LEN];
                c_get_pixels_8x4_sym(&mut want, &base, SRC + src_off, stride);
                assert_eq!(
                    want, head[block_off..],
                    "unaligned stride={stride} boff={block_off} soff={src_off}"
                );
            }
        }
    }
}

#[test]
fn get_pixels_mirror_symmetry() {
    // For random inputs the block must satisfy block[r] == block[7 - r].
    let mut seed = 0xF00D_BABEu32;
    for &stride in &STRIDES_8 {
        seed = seed.wrapping_add(1);
        let mut base = vec![0u8; BUF_LEN];
        fill_edge(&mut base, 7, seed);
        let mut block = [0i16; BLOCK_LEN];
        get_pixels_8x4_sym(&mut block, &base, SRC, stride);
        for r in 0..SYM_ROWS {
            assert_eq!(
                &block[r * 8..r * 8 + 8],
                &block[(7 - r) * 8..(7 - r) * 8 + 8],
                "8bit mirror stride={stride}"
            );
        }
    }
    let mut seed = 0xDEAD_C0DEu32;
    for &stride in &STRIDES_10 {
        seed = seed.wrapping_add(1);
        let mut base = vec![0u8; BUF_LEN];
        fill_edge_10(&mut base, 7, seed);
        let mut block = [0i16; BLOCK_LEN];
        get_pixels_8x4_sym_10bit(&mut block, &base, SRC, stride);
        for r in 0..SYM_ROWS {
            assert_eq!(
                &block[r * 8..r * 8 + 8],
                &block[(7 - r) * 8..(7 - r) * 8 + 8],
                "10bit mirror stride={stride}"
            );
        }
    }
}

#[test]
fn ssd_block_random_matches_c() {
    let mut seed = 0x1234_ABCDu32;
    for _ in 0..512 {
        let q = i16_pattern(BLOCK_LEN, seed);
        let b = i16_pattern(BLOCK_LEN, seed ^ 0x55AA_55AA);
        seed = seed.wrapping_add(0x9E37_79B9);
        check_ssd(&q, &b, "random");
    }
}

#[test]
fn ssd_block_extremes_match_c() {
    let extremes: [(i16, i16); 12] = [
        (0, 0),
        (0, 1),
        (0, -1),
        (0, 32767),
        (0, -32768),
        (-32768, 32767),
        (32767, -32768),
        (-1, 1),
        (1, -1),
        (0, 255),
        (0, -255),
        (100, -100),
    ];
    for &(q, b) in &extremes {
        let qblock = [q; BLOCK_LEN];
        let block = [b; BLOCK_LEN];
        check_ssd(&qblock, &block, "extreme constant");
    }
    // Alternating extremes.
    let mut q = [0i16; BLOCK_LEN];
    let mut b = [0i16; BLOCK_LEN];
    for i in 0..BLOCK_LEN {
        q[i] = if i % 2 == 0 { -32768 } else { 32767 };
        b[i] = if i % 2 == 0 { 32767 } else { -32768 };
    }
    check_ssd(&q, &b, "alternating extremes");
    // The i16-wrap trap: a single lane with d = 65535 (square > i32::MAX).
    // A 16-bit psubw would compute (-1)^2 = 1 instead of 4294836225.
    for i in 0..BLOCK_LEN {
        let mut q = [0i16; BLOCK_LEN];
        let mut b = [0i16; BLOCK_LEN];
        q[i] = -32768;
        b[i] = 32767;
        check_ssd(&q, &b, "wrap trap");
        q[i] = 32767;
        b[i] = -32768;
        check_ssd(&q, &b, "wrap trap neg");
    }
}

#[test]
fn ssd_block_lane_positions() {
    // One differing sample at every position, every magnitude.
    let magnitudes: [(i16, i16); 12] = [
        (0, 1),
        (0, -1),
        (0, 127),
        (0, -128),
        (0, 255),
        (0, -255),
        (0, 32767),
        (0, -32768),
        (-32768, 32767),
        (32767, -32768),
        (100, -100),
        (-100, 100),
    ];
    for i in 0..BLOCK_LEN {
        for &(q, b) in &magnitudes {
            let mut qblock = [0i16; BLOCK_LEN];
            let mut block = [0i16; BLOCK_LEN];
            qblock[i] = q;
            block[i] = b;
            check_ssd(&qblock, &block, "lane");
        }
    }
}

#[test]
fn ssd_block_accumulation_wrap() {
    // 64 lanes of the maximum square: the C int accumulator wraps.
    let q = [-32768i16; BLOCK_LEN];
    let b = [32767i16; BLOCK_LEN];
    check_ssd(&q, &b, "max accumulation");
    // Mixed magnitudes crossing i32::MAX several times.
    let mut q = [0i16; BLOCK_LEN];
    let mut b = [0i16; BLOCK_LEN];
    for i in 0..BLOCK_LEN {
        q[i] = if i % 3 == 0 { -32768 } else { 0 };
        b[i] = if i % 3 == 0 { 32767 } else { (i as i16).wrapping_mul(37) };
    }
    check_ssd(&q, &b, "mixed wrap");
    // Two max lanes: 2 * 4294836225 mod 2^32.
    let mut q = [0i16; BLOCK_LEN];
    let mut b = [0i16; BLOCK_LEN];
    q[0] = -32768;
    b[0] = 32767;
    q[63] = -32768;
    b[63] = 32767;
    check_ssd(&q, &b, "two max lanes");
}

#[test]
fn dispatch_mask_fallback() {
    // The dispatch must honor the util CPU-flag mask (the test hook for
    // forcing the C path).  This is the only flag-mutating test in this
    // test binary; every other test only asserts bit-exact equality, which
    // holds no matter which path the dispatch picks, so the global mutation
    // cannot make them fail.
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
        AV_CPU_FLAG_SSE2,
    };
    let saved_mask = av_get_cpu_flags_mask();
    let pixels = pattern(BUF_LEN, 0x1111_2222);
    let mut want = [0i16; BLOCK_LEN];
    c_get_pixels_8x4_sym(&mut want, &pixels, SRC, 32);
    let mut want10 = [0i16; BLOCK_LEN];
    c_get_pixels_8x4_sym_10bit(&mut want10, &pixels, SRC, 32);

    // Mask everything off: the dispatch must fall back to the scalar C path.
    av_set_cpu_flags_mask(0);
    let mut got = [0i16; BLOCK_LEN];
    get_pixels_8x4_sym(&mut got, &pixels, SRC, 32);
    assert_eq!(want, got, "masked dispatch 8bit");
    let mut got10 = [0i16; BLOCK_LEN];
    get_pixels_8x4_sym_10bit(&mut got10, &pixels, SRC, 32);
    assert_eq!(want10, got10, "masked dispatch 10bit");
    let q = i16_pattern(BLOCK_LEN, 0x2222_3333);
    let b = i16_pattern(BLOCK_LEN, 0x4444_5555);
    assert_eq!(
        c_dnxhd_ssd_block(&q, &b),
        dnxhd_ssd_block(&q, &b),
        "masked dispatch ssd"
    );

    // Force AVX2|SSE2 on: the dispatch must still be bit-exact (the flags
    // are a hint; the kernels are pure integer data movement).
    av_set_cpu_flags_mask(i32::MAX);
    av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2);
    let mut got = [0i16; BLOCK_LEN];
    get_pixels_8x4_sym(&mut got, &pixels, SRC, 32);
    assert_eq!(want, got, "forced dispatch 8bit");
    let mut got10 = [0i16; BLOCK_LEN];
    get_pixels_8x4_sym_10bit(&mut got10, &pixels, SRC, 32);
    assert_eq!(want10, got10, "forced dispatch 10bit");
    assert_eq!(
        c_dnxhd_ssd_block(&q, &b),
        dnxhd_ssd_block(&q, &b),
        "forced dispatch ssd"
    );

    av_set_cpu_flags_mask(saved_mask);
    av_force_cpu_flags(-1);
    // Restoration sanity (SSE2 is baseline on x86-64).
    #[cfg(target_arch = "x86_64")]
    assert!(has_sse2());
}
