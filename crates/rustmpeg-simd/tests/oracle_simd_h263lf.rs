//! Exhaustive differential oracle for `rustmpeg_simd::h263_loopfilter`.
//!
//! Oracle: a literal transcription of the C reference
//! (`libavcodec/h263dsp.c`, `FFmpeg` release/9.1).  Every SIMD path (SSE2,
//! AVX2), the runtime-dispatched entry points and the scalar fallback are
//! compared against it over lane positions, canaries, unaligned offsets,
//! negative strides, edge patterns and all 32 qscale values.
//!
//! The upstream asm (`libavcodec/x86/h263_loopfilter.asm`) and the C
//! reference process fixed 8-column / 8-row blocks; the Rust API
//! generalizes the loop bounds (`width` / `height`) so the vector kernels
//! can be exercised at every tail length.

use rustmpeg_simd::dispatch::{has_avx2, has_sse2};
use rustmpeg_simd::h263_loopfilter::{
    h263_h_loop_filter, h263_h_loop_filter_avx2, h263_h_loop_filter_scalar,
    h263_h_loop_filter_sse2, h263_h_loop_filter_wide, h263_v_loop_filter,
    h263_v_loop_filter_avx2, h263_v_loop_filter_scalar, h263_v_loop_filter_sse2,
    h263_v_loop_filter_wide, H263_H_LOOP_FILTER_HEIGHT, H263_LOOP_FILTER_STRENGTH,
    H263_V_LOOP_FILTER_WIDTH,
};

/// `ff_h263_loop_filter_strength` (libavcodec/h263dsp.c).
const C_STRENGTH: [i32; 32] = [
    0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11,
    12, 12, 12,
];

/// Large enough for every stride/width/height combination exercised below
/// with `SRC` in the middle (see [`v_range`] / [`h_range`]).
const BUF_LEN: usize = 1 << 14;
const SRC: usize = 8192;
const CANARY: u8 = 0xA5;

// ---------------------------------------------------------------- oracle

/// Literal `h263_v_loop_filter_c` (libavcodec/h263dsp.c), generalized to
/// `width` columns.  Truncating division, `p1`/`p2` clamped, `p0`/`p3`
/// wrapping.
fn c_v_filter(buf: &mut [u8], src: usize, stride: isize, qscale: i32, width: usize) {
    let strength = C_STRENGTH[(qscale & 31) as usize];
    let st = stride as i64;
    let base0 = src as i64;
    for x in 0..width {
        let base = base0 + x as i64;
        let p0 = buf[(base - 2 * st) as usize] as i32;
        let mut p1 = buf[(base - st) as usize] as i32;
        let mut p2 = buf[base as usize] as i32;
        let p3 = buf[(base + st) as usize] as i32;
        let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
        let d1 = if d < -2 * strength {
            0
        } else if d < -strength {
            -2 * strength - d
        } else if d < strength {
            d
        } else if d < 2 * strength {
            2 * strength - d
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

/// Literal `h263_h_loop_filter_c` (libavcodec/h263dsp.c), generalized to
/// `height` rows.
fn c_h_filter(buf: &mut [u8], src: usize, stride: isize, qscale: i32, height: usize) {
    let strength = C_STRENGTH[(qscale & 31) as usize];
    let st = stride as i64;
    let base0 = src as i64;
    for y in 0..height {
        let base = base0 + y as i64 * st;
        let p0 = buf[(base - 2) as usize] as i32;
        let mut p1 = buf[(base - 1) as usize] as i32;
        let mut p2 = buf[base as usize] as i32;
        let p3 = buf[(base + 1) as usize] as i32;
        let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
        let d1 = if d < -2 * strength {
            0
        } else if d < -strength {
            -2 * strength - d
        } else if d < strength {
            d
        } else if d < 2 * strength {
            2 * strength - d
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

// ---------------------------------------------------------------- helpers

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn fill(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 24) as u8;
    }
}

/// Lowest/highest byte offset touched by the vertical filter.
fn v_range(src: usize, stride: isize, width: usize) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let w = width as i64;
    let mut lo = base;
    let mut hi = base + w - 1;
    for k in [-2i64, -1, 0, 1] {
        let d = k * st;
        lo = lo.min(base + d);
        hi = hi.max(base + d + w - 1);
    }
    (lo, hi)
}

/// Lowest/highest byte offset touched by the horizontal filter.
fn h_range(src: usize, stride: isize, height: usize) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let h = height as i64;
    let last = (h - 1) * st;
    let (lo_row, hi_row) = if st >= 0 { (0, last) } else { (last, 0) };
    (base + lo_row - 2, base + hi_row + 1)
}

fn avx2_ok() -> bool {
    has_avx2() && std::is_x86_feature_detected!("avx2")
}

/// Run every vertical kernel on the same input and compare against the
/// literal C reference.
fn check_v(width: usize, stride: isize, qscale: i32, seed: u32) {
    // The vector kernels load all lanes before writing; overlapping rows
    // (|stride| < width) have C read-modify-write dependencies they cannot
    // reproduce.  stride == 0 is a per-column no-op and stays valid.
    if stride != 0 && width > stride.unsigned_abs() {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_v_filter(&mut want, SRC, stride, qscale, width);

    let mut scalar = base.clone();
    h263_v_loop_filter_scalar(&mut scalar, SRC, stride, qscale, width);
    assert_eq!(
        want, scalar,
        "scalar v width={width} stride={stride} q={qscale}"
    );

    let mut wide = base.clone();
    h263_v_loop_filter_wide(&mut wide, SRC, stride, qscale, width);
    assert_eq!(
        want, wide,
        "wide v width={width} stride={stride} q={qscale}"
    );

    if has_sse2() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 is available; the buffer covers the whole range.
        unsafe { h263_v_loop_filter_sse2(&mut sse2, SRC, stride, qscale, width) };
        assert_eq!(
            want, sse2,
            "sse2 v width={width} stride={stride} q={qscale}"
        );
    }

    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 is available; the buffer covers the whole range.
        unsafe { h263_v_loop_filter_avx2(&mut avx2, SRC, stride, qscale, width) };
        assert_eq!(
            want, avx2,
            "avx2 v width={width} stride={stride} q={qscale}"
        );
    }
}

/// Run every horizontal kernel on the same input and compare against the
/// literal C reference.
fn check_h(height: usize, stride: isize, qscale: i32, seed: u32) {
    // stride == 0 aliases every row onto the same 4 bytes; the C reference's
    // sequential in-place passes are not idempotent, so the vector kernels
    // (like the upstream asm) cannot reproduce them.
    if stride == 0 {
        return;
    }
    let mut base = vec![0u8; BUF_LEN];
    let mut st = seed;
    fill(&mut base, &mut st);
    let mut want = base.clone();
    c_h_filter(&mut want, SRC, stride, qscale, height);

    let mut scalar = base.clone();
    h263_h_loop_filter_scalar(&mut scalar, SRC, stride, qscale, height);
    assert_eq!(
        want, scalar,
        "scalar h height={height} stride={stride} q={qscale}"
    );

    let mut wide = base.clone();
    h263_h_loop_filter_wide(&mut wide, SRC, stride, qscale, height);
    assert_eq!(
        want, wide,
        "wide h height={height} stride={stride} q={qscale}"
    );

    if has_sse2() {
        let mut sse2 = base.clone();
        // SAFETY: SSE2 is available; the buffer covers the whole range.
        unsafe { h263_h_loop_filter_sse2(&mut sse2, SRC, stride, qscale, height) };
        assert_eq!(
            want, sse2,
            "sse2 h height={height} stride={stride} q={qscale}"
        );
    }

    if avx2_ok() {
        let mut avx2 = base.clone();
        // SAFETY: AVX2 is available; the buffer covers the whole range.
        unsafe { h263_h_loop_filter_avx2(&mut avx2, SRC, stride, qscale, height) };
        assert_eq!(
            want, avx2,
            "avx2 h height={height} stride={stride} q={qscale}"
        );
    }
}

// ---------------------------------------------------------------- tests

#[test]
fn strength_table_matches_ffmpeg() {
    assert_eq!(H263_LOOP_FILTER_STRENGTH.len(), 32);
    assert_eq!(H263_LOOP_FILTER_STRENGTH, C_STRENGTH.map(|v| v as u8));
    assert_eq!(H263_V_LOOP_FILTER_WIDTH, 8);
    assert_eq!(H263_H_LOOP_FILTER_HEIGHT, 8);
}

#[test]
fn v_scalar_matches_c_reference() {
    let strides = [8isize, 16, 32, 64, -8, -16, -32, -64, 0];
    let mut seed = 0x1234_5678u32;
    for width in 0..=40usize {
        for qscale in 0..32i32 {
            for &stride in &strides {
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut got = base.clone();
                c_v_filter(&mut want, SRC, stride, qscale, width);
                h263_v_loop_filter_scalar(&mut got, SRC, stride, qscale, width);
                assert_eq!(
                    want, got,
                    "scalar v width={width} stride={stride} q={qscale}"
                );
            }
        }
    }
}

#[test]
fn h_scalar_matches_c_reference() {
    let strides = [4isize, 8, 16, 32, 64, -4, -8, -16, -32, -64, 0];
    let mut seed = 0x9ABC_DEF0u32;
    for height in 0..=40usize {
        for qscale in 0..32i32 {
            for &stride in &strides {
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut got = base.clone();
                c_h_filter(&mut want, SRC, stride, qscale, height);
                h263_h_loop_filter_scalar(&mut got, SRC, stride, qscale, height);
                assert_eq!(
                    want, got,
                    "scalar h height={height} stride={stride} q={qscale}"
                );
            }
        }
    }
}

#[test]
fn v_simd_matches_c_reference() {
    let strides = [8isize, 16, 32, -8, -16, -32, 0];
    let mut seed = 0x0FED_CBA9u32;
    for width in 0..=40usize {
        for qscale in 0..32i32 {
            for &stride in &strides {
                seed = seed.wrapping_add(0x9E37_79B9);
                check_v(width, stride, qscale, seed);
            }
        }
    }
}

#[test]
fn h_simd_matches_c_reference() {
    let strides = [4isize, 8, 16, 32, -4, -8, -16, -32];
    let mut seed = 0xDEAD_BEEFu32;
    for height in 0..=40usize {
        for qscale in 0..32i32 {
            for &stride in &strides {
                seed = seed.wrapping_add(0x85EB_CA6B);
                check_h(height, stride, qscale, seed);
            }
        }
    }
}

#[test]
fn v_fixed_size_matches_c_reference() {
    let strides = [8isize, 16, 32, 64, -8, -16, -32, -64, 0];
    let mut seed = 0xCAFE_BABEu32;
    for qscale in 0..32i32 {
        for &stride in &strides {
            seed = seed.wrapping_add(1);
            let mut base = vec![0u8; BUF_LEN];
            let mut st = seed;
            fill(&mut base, &mut st);
            let mut want = base.clone();
            let mut got = base.clone();
            c_v_filter(&mut want, SRC, stride, qscale, H263_V_LOOP_FILTER_WIDTH);
            h263_v_loop_filter(&mut got, SRC, stride, qscale);
            assert_eq!(
                want, got,
                "fixed v stride={stride} q={qscale}"
            );
        }
    }
}

#[test]
fn h_fixed_size_matches_c_reference() {
    let strides = [4isize, 8, 16, 32, 64, -4, -8, -16, -32, -64];
    let mut seed = 0xF00D_BABEu32;
    for qscale in 0..32i32 {
        for &stride in &strides {
            seed = seed.wrapping_add(1);
            let mut base = vec![0u8; BUF_LEN];
            let mut st = seed;
            fill(&mut base, &mut st);
            let mut want = base.clone();
            let mut got = base.clone();
            c_h_filter(&mut want, SRC, stride, qscale, H263_H_LOOP_FILTER_HEIGHT);
            h263_h_loop_filter(&mut got, SRC, stride, qscale);
            assert_eq!(
                want, got,
                "fixed h stride={stride} q={qscale}"
            );
        }
    }
}

#[test]
fn v_lane_positions() {
    // width = 8: drive each column through extreme patterns so every d1
    // branch (d < -2s, -2s..-s, -s..s, s..2s, >= 2s) and every d2 clip is
    // hit at every lane position.
    let patterns = [
        (0, 0, 0, 0),
        (255, 255, 255, 255),
        (0, 255, 0, 255),
        (255, 0, 255, 0),
        (0, 0, 255, 255),
        (255, 255, 0, 0),
        (0, 128, 255, 127),
        (128, 0, 255, 1),
        (1, 254, 2, 253),
        (254, 1, 253, 2),
    ];
    for qscale in 0..32i32 {
        for lane in 0..8usize {
            for (pi, &(p0, p1, p2, p3)) in patterns.iter().enumerate() {
                let mut base = vec![CANARY; BUF_LEN];
                let mut st = 0x55AA_55AAu32
                    ^ (qscale as u32)
                    ^ (lane as u32)
                    ^ (pi as u32);
                for k in [-2i64, -1, 0, 1] {
                    for x in 0..8usize {
                        base[(SRC as i64 + k * 32 + x as i64) as usize] =
                            (lcg_next(&mut st) >> 24) as u8;
                    }
                }
                for (k, v) in [(-2i64, p0), (-1, p1), (0, p2), (1, p3)] {
                    base[(SRC as i64 + k * 32 + lane as i64) as usize] = v;
                }
                let mut want = base.clone();
                let mut scalar = base.clone();
                let mut wide = base.clone();
                c_v_filter(&mut want, SRC, 32, qscale, 8);
                h263_v_loop_filter_scalar(&mut scalar, SRC, 32, qscale, 8);
                h263_v_loop_filter_wide(&mut wide, SRC, 32, qscale, 8);
                assert_eq!(want, scalar, "lane v q={qscale} lane={lane} p={pi}");
                assert_eq!(want, wide, "lane v q={qscale} lane={lane} p={pi}");
                if has_sse2() {
                    let mut sse2 = base.clone();
                    // SAFETY: SSE2 available; range covered.
                    unsafe { h263_v_loop_filter_sse2(&mut sse2, SRC, 32, qscale, 8) };
                    assert_eq!(want, sse2, "lane v sse2 q={qscale} lane={lane} p={pi}");
                }
                if avx2_ok() {
                    let mut avx2 = base.clone();
                    // SAFETY: AVX2 available; range covered.
                    unsafe { h263_v_loop_filter_avx2(&mut avx2, SRC, 32, qscale, 8) };
                    assert_eq!(want, avx2, "lane v avx2 q={qscale} lane={lane} p={pi}");
                }
            }
        }
    }
}

#[test]
fn h_lane_positions() {
    let patterns = [
        (0, 0, 0, 0),
        (255, 255, 255, 255),
        (0, 255, 0, 255),
        (255, 0, 255, 0),
        (0, 0, 255, 255),
        (255, 255, 0, 0),
        (0, 128, 255, 127),
        (128, 0, 255, 1),
        (1, 254, 2, 253),
        (254, 1, 253, 2),
    ];
    for qscale in 0..32i32 {
        for lane in 0..8usize {
            for (pi, &(p0, p1, p2, p3)) in patterns.iter().enumerate() {
                let mut base = vec![CANARY; BUF_LEN];
                let mut st = 0x33CC_33CCu32
                    ^ (qscale as u32)
                    ^ (lane as u32)
                    ^ (pi as u32);
                for y in 0..8usize {
                    for c in -2..=1i64 {
                        base[(SRC as i64 + y as i64 * 32 + c) as usize] =
                            (lcg_next(&mut st) >> 24) as u8;
                    }
                }
                for (c, v) in [(-2i64, p0), (-1, p1), (0, p2), (1, p3)] {
                    base[(SRC as i64 + lane as i64 * 32 + c) as usize] = v;
                }
                let mut want = base.clone();
                let mut scalar = base.clone();
                let mut wide = base.clone();
                c_h_filter(&mut want, SRC, 32, qscale, 8);
                h263_h_loop_filter_scalar(&mut scalar, SRC, 32, qscale, 8);
                h263_h_loop_filter_wide(&mut wide, SRC, 32, qscale, 8);
                assert_eq!(want, scalar, "lane h q={qscale} lane={lane} p={pi}");
                assert_eq!(want, wide, "lane h q={qscale} lane={lane} p={pi}");
                if has_sse2() {
                    let mut sse2 = base.clone();
                    // SAFETY: SSE2 available; range covered.
                    unsafe { h263_h_loop_filter_sse2(&mut sse2, SRC, 32, qscale, 8) };
                    assert_eq!(want, sse2, "lane h sse2 q={qscale} lane={lane} p={pi}");
                }
                if avx2_ok() {
                    let mut avx2 = base.clone();
                    // SAFETY: AVX2 available; range covered.
                    unsafe { h263_h_loop_filter_avx2(&mut avx2, SRC, 32, qscale, 8) };
                    assert_eq!(want, avx2, "lane h avx2 q={qscale} lane={lane} p={pi}");
                }
            }
        }
    }
}

#[test]
fn v_edge_patterns() {
    let strides = [8isize, 16, 32, -8, -16, -32, 0];
    let mut seed = 0x1111_2222u32;
    for &stride in &strides {
        for qscale in 0..32i32 {
            // All-zero, all-255, alternating, gradient and random blocks.
            for pattern in 0..5usize {
                let mut base = vec![CANARY; BUF_LEN];
                let (lo, hi) = v_range(SRC, stride, 8);
                let mut st = seed.wrapping_add(pattern as u32);
                for i in lo..=hi {
                    let idx = i as usize;
                    base[idx] = match pattern {
                        0 => 0,
                        1 => 255,
                        2 => ((i & 1) * 255) as u8,
                        3 => (i % 256) as u8,
                        _ => (lcg_next(&mut st) >> 24) as u8,
                    };
                }
                let mut want = base.clone();
                let mut scalar = base.clone();
                let mut wide = base.clone();
                c_v_filter(&mut want, SRC, stride, qscale, 8);
                h263_v_loop_filter_scalar(&mut scalar, SRC, stride, qscale, 8);
                h263_v_loop_filter_wide(&mut wide, SRC, stride, qscale, 8);
                assert_eq!(want, scalar, "edge v pattern={pattern} stride={stride} q={qscale}");
                assert_eq!(want, wide, "edge v pattern={pattern} stride={stride} q={qscale}");
                if has_sse2() {
                    let mut sse2 = base.clone();
                    // SAFETY: SSE2 available; range covered.
                    unsafe { h263_v_loop_filter_sse2(&mut sse2, SRC, stride, qscale, 8) };
                    assert_eq!(want, sse2, "edge v sse2 pattern={pattern} stride={stride} q={qscale}");
                }
                if avx2_ok() {
                    let mut avx2 = base.clone();
                    // SAFETY: AVX2 available; range covered.
                    unsafe { h263_v_loop_filter_avx2(&mut avx2, SRC, stride, qscale, 8) };
                    assert_eq!(want, avx2, "edge v avx2 pattern={pattern} stride={stride} q={qscale}");
                }
            }
            seed = seed.wrapping_add(1);
        }
    }
}

#[test]
fn h_edge_patterns() {
    let strides = [4isize, 8, 16, 32, -4, -8, -16, -32];
    let mut seed = 0x3333_4444u32;
    for &stride in &strides {
        for qscale in 0..32i32 {
            for pattern in 0..5usize {
                let mut base = vec![CANARY; BUF_LEN];
                let (lo, hi) = h_range(SRC, stride, 8);
                let mut st = seed.wrapping_add(pattern as u32);
                for i in lo..=hi {
                    let idx = i as usize;
                    base[idx] = match pattern {
                        0 => 0,
                        1 => 255,
                        2 => ((i & 1) * 255) as u8,
                        3 => (i % 256) as u8,
                        _ => (lcg_next(&mut st) >> 24) as u8,
                    };
                }
                let mut want = base.clone();
                let mut scalar = base.clone();
                let mut wide = base.clone();
                c_h_filter(&mut want, SRC, stride, qscale, 8);
                h263_h_loop_filter_scalar(&mut scalar, SRC, stride, qscale, 8);
                h263_h_loop_filter_wide(&mut wide, SRC, stride, qscale, 8);
                assert_eq!(want, scalar, "edge h pattern={pattern} stride={stride} q={qscale}");
                assert_eq!(want, wide, "edge h pattern={pattern} stride={stride} q={qscale}");
                if has_sse2() {
                    let mut sse2 = base.clone();
                    // SAFETY: SSE2 available; range covered.
                    unsafe { h263_h_loop_filter_sse2(&mut sse2, SRC, stride, qscale, 8) };
                    assert_eq!(want, sse2, "edge h sse2 pattern={pattern} stride={stride} q={qscale}");
                }
                if avx2_ok() {
                    let mut avx2 = base.clone();
                    // SAFETY: AVX2 available; range covered.
                    unsafe { h263_h_loop_filter_avx2(&mut avx2, SRC, stride, qscale, 8) };
                    assert_eq!(want, avx2, "edge h avx2 pattern={pattern} stride={stride} q={qscale}");
                }
            }
            seed = seed.wrapping_add(1);
        }
    }
}

#[test]
fn v_canary_unaligned() {
    // Unaligned `src` offsets (1, 3, 7, 15) and canary bytes around the
    // accessed range must survive every kernel untouched.
    let strides = [8isize, 16, 32, -8, -16, -32];
    let widths = [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33];
    let offsets = [0usize, 1, 3, 7, 15];
    let mut seed = 0x7777_8888u32;
    for &stride in &strides {
        for &width in &widths {
            if stride != 0 && width > stride.unsigned_abs() {
                continue;
            }
            for &off in &offsets {
                for qscale in [0i32, 1, 7, 15, 31] {
                    seed = seed.wrapping_add(1);
                    let src = SRC + off;
                    let (lo, hi) = v_range(src, stride, width);
                    let mut base = vec![CANARY; BUF_LEN];
                    let mut st = seed;
                    for i in lo..=hi {
                        base[i as usize] = (lcg_next(&mut st) >> 24) as u8;
                    }
                    let mut want = base.clone();
                    let mut wide = base.clone();
                    c_v_filter(&mut want, src, stride, qscale, width);
                    h263_v_loop_filter_wide(&mut wide, src, stride, qscale, width);
                    assert_eq!(want, wide, "canary v width={width} stride={stride} off={off}");
                    // Explicit canary checks around the range.
                    for i in [0usize, 1, (lo as usize).saturating_sub(1)] {
                        assert_eq!(wide[i], CANARY, "canary v before i={i}");
                    }
                    for i in [(hi as usize + 1).min(BUF_LEN - 1), BUF_LEN - 1] {
                        assert_eq!(wide[i], CANARY, "canary v after i={i}");
                    }
                }
            }
        }
    }
}

#[test]
fn h_canary_unaligned() {
    let strides = [4isize, 8, 16, 32, -4, -8, -16, -32];
    let heights = [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33];
    let offsets = [0usize, 1, 3, 7, 15];
    let mut seed = 0x9999_AAAAu32;
    for &stride in &strides {
        for &height in &heights {
            for &off in &offsets {
                for qscale in [0i32, 1, 7, 15, 31] {
                    seed = seed.wrapping_add(1);
                    let src = SRC + off;
                    let (lo, hi) = h_range(src, stride, height);
                    let mut base = vec![CANARY; BUF_LEN];
                    let mut st = seed;
                    for i in lo..=hi {
                        base[i as usize] = (lcg_next(&mut st) >> 24) as u8;
                    }
                    let mut want = base.clone();
                    let mut wide = base.clone();
                    c_h_filter(&mut want, src, stride, qscale, height);
                    h263_h_loop_filter_wide(&mut wide, src, stride, qscale, height);
                    assert_eq!(want, wide, "canary h height={height} stride={stride} off={off}");
                    for i in [0usize, 1, (lo as usize).saturating_sub(1)] {
                        assert_eq!(wide[i], CANARY, "canary h before i={i}");
                    }
                    for i in [(hi as usize + 1).min(BUF_LEN - 1), BUF_LEN - 1] {
                        assert_eq!(wide[i], CANARY, "canary h after i={i}");
                    }
                }
            }
        }
    }
}

#[test]
fn v_negative_stride() {
    // Dedicated negative-stride sweep: the C reference and every kernel
    // must agree when rows grow downwards in memory.
    let mut seed = 0xBBBB_CCCCu32;
    for stride in [-4isize, -8, -12, -16, -24, -32, -48, -64] {
        for width in [1usize, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33] {
            if width > stride.unsigned_abs() {
                continue;
            }
            for qscale in [0i32, 3, 7, 12, 16, 24, 31] {
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut scalar = base.clone();
                let mut wide = base.clone();
                c_v_filter(&mut want, SRC, stride, qscale, width);
                h263_v_loop_filter_scalar(&mut scalar, SRC, stride, qscale, width);
                h263_v_loop_filter_wide(&mut wide, SRC, stride, qscale, width);
                assert_eq!(want, scalar, "neg v stride={stride} width={width} q={qscale}");
                assert_eq!(want, wide, "neg v stride={stride} width={width} q={qscale}");
                if has_sse2() {
                    let mut sse2 = base.clone();
                    // SAFETY: SSE2 available; range covered.
                    unsafe { h263_v_loop_filter_sse2(&mut sse2, SRC, stride, qscale, width) };
                    assert_eq!(want, sse2, "neg v sse2 stride={stride} width={width} q={qscale}");
                }
                if avx2_ok() {
                    let mut avx2 = base.clone();
                    // SAFETY: AVX2 available; range covered.
                    unsafe { h263_v_loop_filter_avx2(&mut avx2, SRC, stride, qscale, width) };
                    assert_eq!(want, avx2, "neg v avx2 stride={stride} width={width} q={qscale}");
                }
            }
        }
    }
}

#[test]
fn h_negative_stride() {
    let mut seed = 0xDDDD_EEEFu32;
    for stride in [-4isize, -8, -12, -16, -24, -32, -48, -64] {
        for height in [1usize, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33] {
            for qscale in [0i32, 3, 7, 12, 16, 24, 31] {
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut scalar = base.clone();
                let mut wide = base.clone();
                c_h_filter(&mut want, SRC, stride, qscale, height);
                h263_h_loop_filter_scalar(&mut scalar, SRC, stride, qscale, height);
                h263_h_loop_filter_wide(&mut wide, SRC, stride, qscale, height);
                assert_eq!(want, scalar, "neg h stride={stride} height={height} q={qscale}");
                assert_eq!(want, wide, "neg h stride={stride} height={height} q={qscale}");
                if has_sse2() {
                    let mut sse2 = base.clone();
                    // SAFETY: SSE2 available; range covered.
                    unsafe { h263_h_loop_filter_sse2(&mut sse2, SRC, stride, qscale, height) };
                    assert_eq!(want, sse2, "neg h sse2 stride={stride} height={height} q={qscale}");
                }
                if avx2_ok() {
                    let mut avx2 = base.clone();
                    // SAFETY: AVX2 available; range covered.
                    unsafe { h263_h_loop_filter_avx2(&mut avx2, SRC, stride, qscale, height) };
                    assert_eq!(want, avx2, "neg h avx2 stride={stride} height={height} q={qscale}");
                }
            }
        }
    }
}

#[test]
fn v_stride_zero() {
    // stride == 0 collapses all four rows onto one; the C reference's
    // last-write-wins order (p3 + d2) must be reproduced.
    let mut seed = 0x1010_2020u32;
    for width in [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        for qscale in 0..32i32 {
            seed = seed.wrapping_add(1);
            let mut base = vec![0u8; BUF_LEN];
            let mut st = seed;
            fill(&mut base, &mut st);
            let mut want = base.clone();
            let mut scalar = base.clone();
            let mut wide = base.clone();
            c_v_filter(&mut want, SRC, 0, qscale, width);
            h263_v_loop_filter_scalar(&mut scalar, SRC, 0, qscale, width);
            h263_v_loop_filter_wide(&mut wide, SRC, 0, qscale, width);
            assert_eq!(want, scalar, "zero v width={width} q={qscale}");
            assert_eq!(want, wide, "zero v width={width} q={qscale}");
            if has_sse2() {
                let mut sse2 = base.clone();
                // SAFETY: SSE2 available; range covered.
                unsafe { h263_v_loop_filter_sse2(&mut sse2, SRC, 0, qscale, width) };
                assert_eq!(want, sse2, "zero v sse2 width={width} q={qscale}");
            }
            if avx2_ok() {
                let mut avx2 = base.clone();
                // SAFETY: AVX2 available; range covered.
                unsafe { h263_v_loop_filter_avx2(&mut avx2, SRC, 0, qscale, width) };
                assert_eq!(want, avx2, "zero v avx2 width={width} q={qscale}");
            }
        }
    }
}

#[test]
fn h_stride_zero_scalar_only() {
    // stride == 0 aliases every row onto the same 4 bytes; the C reference's
    // sequential in-place passes are not idempotent, so only the scalar path
    // (which reproduces them) is tested here.  The SIMD kernels require
    // |stride| >= 4 (documented limit).
    let mut seed = 0x3030_4040u32;
    for height in [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        for qscale in 0..32i32 {
            seed = seed.wrapping_add(1);
            let mut base = vec![0u8; BUF_LEN];
            let mut st = seed;
            fill(&mut base, &mut st);
            let mut want = base.clone();
            let mut scalar = base.clone();
            c_h_filter(&mut want, SRC, 0, qscale, height);
            h263_h_loop_filter_scalar(&mut scalar, SRC, 0, qscale, height);
            assert_eq!(want, scalar, "zero h scalar height={height} q={qscale}");
        }
    }
}

#[test]
fn v_overlapping_rows_wide_falls_back_to_scalar() {
    // The safe dispatch must be bit-exact even when the row windows overlap
    // (0 < |stride| < width): it uses the sequential scalar reference, which
    // reproduces the C read-modify-write order.
    let mut seed = 0x1357_9BDFu32;
    for width in 1..=24usize {
        for qscale in [0i32, 5, 12, 31] {
            for &stride in &[1isize, 2, 3, 4, 7, -1, -2, -3, -4, -7] {
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut got = base.clone();
                c_v_filter(&mut want, SRC, stride, qscale, width);
                h263_v_loop_filter_wide(&mut got, SRC, stride, qscale, width);
                assert_eq!(
                    want, got,
                    "overlap v width={width} stride={stride} q={qscale}"
                );
            }
        }
    }
}

#[test]
fn h_overlapping_rows_wide_falls_back_to_scalar() {
    // stride == 0 and 0 < |stride| < 4 overlap the 4-byte row windows; the
    // safe dispatch uses the sequential scalar reference.
    let mut seed = 0x2468_ACE0u32;
    for height in 1..=24usize {
        for qscale in [0i32, 5, 12, 31] {
            for &stride in &[0isize, 1, 2, 3, -1, -2, -3] {
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut got = base.clone();
                c_h_filter(&mut want, SRC, stride, qscale, height);
                h263_h_loop_filter_wide(&mut got, SRC, stride, qscale, height);
                assert_eq!(
                    want, got,
                    "overlap h height={height} stride={stride} q={qscale}"
                );
            }
        }
    }
}

#[test]
fn v_zero_width_noop() {
    let mut base = vec![0u8; BUF_LEN];
    let mut st = 0x5151_5151u32;
    fill(&mut base, &mut st);
    let mut got = base.clone();
    h263_v_loop_filter_scalar(&mut got, SRC, 32, 5, 0);
    assert_eq!(base, got);
    let mut got = base.clone();
    h263_v_loop_filter_wide(&mut got, SRC, 32, 5, 0);
    assert_eq!(base, got);
    if has_sse2() {
        let mut got = base.clone();
        // SAFETY: SSE2 available; zero width touches nothing.
        unsafe { h263_v_loop_filter_sse2(&mut got, SRC, 32, 5, 0) };
        assert_eq!(base, got);
    }
    if avx2_ok() {
        let mut got = base.clone();
        // SAFETY: AVX2 available; zero width touches nothing.
        unsafe { h263_v_loop_filter_avx2(&mut got, SRC, 32, 5, 0) };
        assert_eq!(base, got);
    }
}

#[test]
fn h_zero_height_noop() {
    let mut base = vec![0u8; BUF_LEN];
    let mut st = 0x6161_6161u32;
    fill(&mut base, &mut st);
    let mut got = base.clone();
    h263_h_loop_filter_scalar(&mut got, SRC, 32, 5, 0);
    assert_eq!(base, got);
    let mut got = base.clone();
    h263_h_loop_filter_wide(&mut got, SRC, 32, 5, 0);
    assert_eq!(base, got);
    if has_sse2() {
        let mut got = base.clone();
        // SAFETY: SSE2 available; zero height touches nothing.
        unsafe { h263_h_loop_filter_sse2(&mut got, SRC, 32, 5, 0) };
        assert_eq!(base, got);
    }
    if avx2_ok() {
        let mut got = base.clone();
        // SAFETY: AVX2 available; zero height touches nothing.
        unsafe { h263_h_loop_filter_avx2(&mut got, SRC, 32, 5, 0) };
        assert_eq!(base, got);
    }
}

#[test]
fn sse2_and_avx2_agree() {
    // Direct SSE2 vs AVX2 comparison for every tail length.
    if !has_sse2() || !avx2_ok() {
        return;
    }
    let mut seed = 0x7777_1234u32;
    for width in 0..=40usize {
        for qscale in [0i32, 5, 12, 31] {
            for &stride in &[8isize, 16, 32, -8, -16, -32, 0] {
                if stride != 0 && width > stride.unsigned_abs() {
                    continue;
                }
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut sse2 = base.clone();
                let mut avx2 = base.clone();
                // SAFETY: both features are available; range covered.
                unsafe {
                    h263_v_loop_filter_sse2(&mut sse2, SRC, stride, qscale, width);
                    h263_v_loop_filter_avx2(&mut avx2, SRC, stride, qscale, width);
                }
                assert_eq!(sse2, avx2, "sse2/avx2 v width={width} stride={stride} q={qscale}");
            }
        }
    }
    for height in 0..=40usize {
        for qscale in [0i32, 5, 12, 31] {
            for &stride in &[4isize, 8, 16, 32, -4, -8, -16, -32] {
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut sse2 = base.clone();
                let mut avx2 = base.clone();
                // SAFETY: both features are available; range covered.
                unsafe {
                    h263_h_loop_filter_sse2(&mut sse2, SRC, stride, qscale, height);
                    h263_h_loop_filter_avx2(&mut avx2, SRC, stride, qscale, height);
                }
                assert_eq!(sse2, avx2, "sse2/avx2 h height={height} stride={stride} q={qscale}");
            }
        }
    }
}

#[test]
fn dispatch_matches_scalar() {
    // The runtime-dispatched fixed-size entry points must match the scalar
    // C reference for every qscale and a spread of strides.
    let mut seed = 0x8888_9999u32;
    for qscale in 0..32i32 {
        for &stride in &[8isize, 16, 32, 64, -8, -16, -32, -64] {
            seed = seed.wrapping_add(1);
            let mut base = vec![0u8; BUF_LEN];
            let mut st = seed;
            fill(&mut base, &mut st);
            let mut want = base.clone();
            let mut got_v = base.clone();
            let mut got_h = base.clone();
            c_v_filter(&mut want, SRC, stride, qscale, H263_V_LOOP_FILTER_WIDTH);
            h263_v_loop_filter(&mut got_v, SRC, stride, qscale);
            assert_eq!(want, got_v, "dispatch v stride={stride} q={qscale}");
            let mut want_h = base.clone();
            c_h_filter(&mut want_h, SRC, stride, qscale, H263_H_LOOP_FILTER_HEIGHT);
            h263_h_loop_filter(&mut got_h, SRC, stride, qscale);
            assert_eq!(want_h, got_h, "dispatch h stride={stride} q={qscale}");
        }
    }
}

#[test]
fn wide_dispatch_matches_scalar() {
    let mut seed = 0xAAAA_BBBBu32;
    for width in 0..=40usize {
        for qscale in [0i32, 1, 7, 15, 23, 31] {
            for &stride in &[8isize, 16, 32, -8, -16, -32, 0] {
                if stride != 0 && width > stride.unsigned_abs() {
                    continue;
                }
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut got = base.clone();
                c_v_filter(&mut want, SRC, stride, qscale, width);
                h263_v_loop_filter_wide(&mut got, SRC, stride, qscale, width);
                assert_eq!(want, got, "wide dispatch v width={width} stride={stride} q={qscale}");
            }
        }
    }
    for height in 0..=40usize {
        for qscale in [0i32, 1, 7, 15, 23, 31] {
            for &stride in &[4isize, 8, 16, 32, -4, -8, -16, -32] {
                seed = seed.wrapping_add(1);
                let mut base = vec![0u8; BUF_LEN];
                let mut st = seed;
                fill(&mut base, &mut st);
                let mut want = base.clone();
                let mut got = base.clone();
                c_h_filter(&mut want, SRC, stride, qscale, height);
                h263_h_loop_filter_wide(&mut got, SRC, stride, qscale, height);
                assert_eq!(want, got, "wide dispatch h height={height} stride={stride} q={qscale}");
            }
        }
    }
}

#[test]
#[should_panic(expected = "h263 v loop filter")]
fn v_out_of_bounds_panics() {
    let mut buf = vec![0u8; 64];
    // src = 0, stride = 8, width = 8 reads src - 2*stride = -16.
    h263_v_loop_filter_wide(&mut buf, 0, 8, 5, 8);
}

#[test]
#[should_panic(expected = "h263 h loop filter")]
fn h_out_of_bounds_panics() {
    let mut buf = vec![0u8; 64];
    // src = 0, stride = 8, height = 8 reads src - 2 = -2.
    h263_h_loop_filter_wide(&mut buf, 0, 8, 5, 8);
}

#[test]
fn qscale_mask_is_total() {
    // Out-of-range qscale values are masked to 5 bits (documented limit);
    // the result must equal the masked qscale.
    let mut seed = 0xCCCC_DDDDu32;
    for qscale in [-1i32, 32, 33, 63, 64, -31, i32::MIN, i32::MAX] {
        seed = seed.wrapping_add(1);
        let mut base = vec![0u8; BUF_LEN];
        let mut st = seed;
        fill(&mut base, &mut st);
        let mut want = base.clone();
        let mut got = base.clone();
        c_v_filter(&mut want, SRC, 32, qscale & 31, 8);
        h263_v_loop_filter_scalar(&mut got, SRC, 32, qscale, 8);
        assert_eq!(want, got, "qscale mask v q={qscale}");
    }
}

#[test]
fn v_fuzz_random() {
    // Randomized differential fuzz: arbitrary widths, qscales, strides and
    // unaligned offsets, compared against the literal C reference.
    let mut state = 0xF00D_F00Du32;
    for iter in 0..4096usize {
        let width = (lcg_next(&mut state) % 41) as usize;
        let qscale = (lcg_next(&mut state) % 32) as i32;
        let stride = match lcg_next(&mut state) % 9 {
            0 => 0,
            1 => 8,
            2 => 16,
            3 => 32,
            4 => 64,
            5 => -8,
            6 => -16,
            7 => -32,
            _ => -64,
        };
        let off = (lcg_next(&mut state) % 16) as usize;
        let src = SRC + off;
        let mut base = vec![0u8; BUF_LEN];
        for b in base.iter_mut() {
            *b = (lcg_next(&mut state) >> 24) as u8;
        }
        let mut want = base.clone();
        c_v_filter(&mut want, src, stride, qscale, width);
        let mut got = base.clone();
        h263_v_loop_filter_wide(&mut got, src, stride, qscale, width);
        assert_eq!(
            want, got,
            "fuzz v iter={iter} width={width} stride={stride} q={qscale} off={off}"
        );
        if stride == 0 || width <= stride.unsigned_abs() {
            if has_sse2() {
                let mut sse = base.clone();
                // SAFETY: SSE2 available; disjoint rows; range covered.
                unsafe { h263_v_loop_filter_sse2(&mut sse, src, stride, qscale, width) };
                assert_eq!(
                    want, sse,
                    "fuzz v sse2 iter={iter} width={width} stride={stride} q={qscale} off={off}"
                );
            }
            if avx2_ok() {
                let mut avx = base.clone();
                // SAFETY: AVX2 available; disjoint rows; range covered.
                unsafe { h263_v_loop_filter_avx2(&mut avx, src, stride, qscale, width) };
                assert_eq!(
                    want, avx,
                    "fuzz v avx2 iter={iter} width={width} stride={stride} q={qscale} off={off}"
                );
            }
        }
    }
}

#[test]
fn h_fuzz_random() {
    let mut state = 0xBEEF_BEEFu32;
    for iter in 0..4096usize {
        let height = (lcg_next(&mut state) % 41) as usize;
        let qscale = (lcg_next(&mut state) % 32) as i32;
        let stride = match lcg_next(&mut state) % 9 {
            0 => 4,
            1 => 8,
            2 => 16,
            3 => 32,
            4 => 64,
            5 => -4,
            6 => -8,
            7 => -16,
            _ => -32,
        };
        let off = (lcg_next(&mut state) % 16) as usize;
        let src = SRC + off;
        let mut base = vec![0u8; BUF_LEN];
        for b in base.iter_mut() {
            *b = (lcg_next(&mut state) >> 24) as u8;
        }
        let mut want = base.clone();
        c_h_filter(&mut want, src, stride, qscale, height);
        let mut got = base.clone();
        h263_h_loop_filter_wide(&mut got, src, stride, qscale, height);
        assert_eq!(
            want, got,
            "fuzz h iter={iter} height={height} stride={stride} q={qscale} off={off}"
        );
        if has_sse2() {
            let mut sse = base.clone();
            // SAFETY: SSE2 available; disjoint rows; range covered.
            unsafe { h263_h_loop_filter_sse2(&mut sse, src, stride, qscale, height) };
            assert_eq!(
                want, sse,
                "fuzz h sse2 iter={iter} height={height} stride={stride} q={qscale} off={off}"
            );
        }
        if avx2_ok() {
            let mut avx = base.clone();
            // SAFETY: AVX2 available; disjoint rows; range covered.
            unsafe { h263_h_loop_filter_avx2(&mut avx, src, stride, qscale, height) };
            assert_eq!(
                want, avx,
                "fuzz h avx2 iter={iter} height={height} stride={stride} q={qscale} off={off}"
            );
        }
    }
}

