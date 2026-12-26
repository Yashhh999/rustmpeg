//! Exhaustive differential oracle for `rustmpeg_simd::vp6dsp`.
//!
//! Ported from `libavcodec/x86/vp6dsp.asm` + `libavcodec/vp6dsp.c`
//! (FFmpeg release/9.1); registration `libavcodec/x86/vp6dsp_init.c`.
//! Upstream exposes a single kernel, `ff_vp6_filter_diag4` (the VP6
//! diagonal 4-tap bilinear filter), registered as SSE2 only.
//!
//! The oracle is an **independent** literal transcription of
//! `vp6_filter_diag4_c` (no code shared with the module under test).  Every
//! dispatched entry point is compared for exact equality with that oracle
//! *and* with the module's scalar reference, over:
//!
//! - the complete `vp6_block_copy_filter` weight table (17 selects x 8
//!   positions, used as both horizontal and vertical weights), plus extreme
//!   `int16_t` weights (`-32768`, `32767`, mixed signs, random) that prove
//!   the 32-bit-lane SIMD matches C for *all* weights (the upstream asm's
//!   16-bit intermediates only do so for the real VP6 weight structure);
//! - strides `0`, `+/-8, +/-11, +/-16, +/-17, +/-32, +/-33, +/-48, +/-64,
//!   +/-65` (positive, negative and degenerate; the C reference is
//!   sequential so any stride is in contract),
//! - origin offsets `0..31` (unaligned loads / stores),
//! - edge patterns (all-0, all-255, alternating, ramps, spikes),
//! - canary bytes: the *whole* destination buffer is compared, so any byte
//!   written outside the 8x8 block is caught,
//! - the forced CPU-flag matrix (scalar / SSE2 / AVX2) via
//!   `rustmpeg_util::cpu` force/mask.
//!
//! The block is a fixed 8x8 with a fixed 11-row source window, so there are
//! no loop tails; "all tails" reduces to exercising every lane position and
//! every source-row / destination-row combination, which the full-buffer
//! random + edge sweeps do.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::identity_op,
    clippy::erasing_op
)]

use rustmpeg_simd::vp6dsp::{
    vp6_filter_diag4, vp6_filter_diag4_scalar, VP6_FILTER_DIAG4_DST_ROWS,
    VP6_FILTER_DIAG4_SRC_ROWS, VP6_FILTER_DIAG4_WIDTH,
};

// ---------------------------------------------------------------------------
// Independent oracle: literal transcription of libavcodec/vp6dsp.c.  No code
// is shared with the module under test.
// ---------------------------------------------------------------------------

fn oracle_filter_diag4(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: isize,
    h_weights: &[i16; 4],
    v_weights: &[i16; 4],
) {
    let mut tmp = [0i32; 8 * 11];
    let st = stride as i64;
    // src -= stride
    let mut s = src_off as i64 - st;
    for y in 0..11 {
        for x in 0..8 {
            let xo = x as i64;
            let v = i32::from(src[(s + xo - 1) as usize]) * i32::from(h_weights[0])
                + i32::from(src[(s + xo) as usize]) * i32::from(h_weights[1])
                + i32::from(src[(s + xo + 1) as usize]) * i32::from(h_weights[2])
                + i32::from(src[(s + xo + 2) as usize]) * i32::from(h_weights[3])
                + 64;
            tmp[y * 8 + x] = (v >> 7).clamp(0, 255);
        }
        s += st;
    }
    // t = tmp + 8
    for y in 0..8 {
        for x in 0..8 {
            let t = y * 8 + x;
            let v = tmp[t] * i32::from(v_weights[0])
                + tmp[t + 8] * i32::from(v_weights[1])
                + tmp[t + 16] * i32::from(v_weights[2])
                + tmp[t + 24] * i32::from(v_weights[3])
                + 64;
            let d = dst_off as i64 + y as i64 * st + x as i64;
            dst[d as usize] = (v >> 7).clamp(0, 255) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// Full upstream weight table (libavcodec/vp6data.h).
// ---------------------------------------------------------------------------

const VP6_BLOCK_COPY_FILTER: [[[i16; 4]; 8]; 17] = [
    [
        [0, 128, 0, 0],
        [-3, 122, 9, 0],
        [-4, 109, 24, -1],
        [-5, 91, 45, -3],
        [-4, 68, 68, -4],
        [-3, 45, 91, -5],
        [-1, 24, 109, -4],
        [0, 9, 122, -3],
    ],
    [
        [0, 128, 0, 0],
        [-4, 124, 9, -1],
        [-5, 110, 25, -2],
        [-6, 91, 46, -3],
        [-5, 69, 69, -5],
        [-3, 46, 91, -6],
        [-2, 25, 110, -5],
        [-1, 9, 124, -4],
    ],
    [
        [0, 128, 0, 0],
        [-4, 123, 10, -1],
        [-6, 110, 26, -2],
        [-7, 92, 47, -4],
        [-6, 70, 70, -6],
        [-4, 47, 92, -7],
        [-2, 26, 110, -6],
        [-1, 10, 123, -4],
    ],
    [
        [0, 128, 0, 0],
        [-5, 124, 10, -1],
        [-7, 110, 27, -2],
        [-7, 91, 48, -4],
        [-6, 70, 70, -6],
        [-4, 48, 92, -8],
        [-2, 27, 110, -7],
        [-1, 10, 124, -5],
    ],
    [
        [0, 128, 0, 0],
        [-6, 124, 11, -1],
        [-8, 111, 28, -3],
        [-8, 92, 49, -5],
        [-7, 71, 71, -7],
        [-5, 49, 92, -8],
        [-3, 28, 111, -8],
        [-1, 11, 124, -6],
    ],
    [
        [0, 128, 0, 0],
        [-6, 123, 12, -1],
        [-9, 111, 29, -3],
        [-9, 93, 50, -6],
        [-8, 72, 72, -8],
        [-6, 50, 93, -9],
        [-3, 29, 111, -9],
        [-1, 12, 123, -6],
    ],
    [
        [0, 128, 0, 0],
        [-7, 124, 12, -1],
        [-10, 111, 30, -3],
        [-10, 93, 51, -6],
        [-9, 73, 73, -9],
        [-6, 51, 93, -10],
        [-3, 30, 111, -10],
        [-1, 12, 124, -7],
    ],
    [
        [0, 128, 0, 0],
        [-7, 123, 13, -1],
        [-11, 112, 31, -4],
        [-11, 94, 52, -7],
        [-10, 74, 74, -10],
        [-7, 52, 94, -11],
        [-4, 31, 112, -11],
        [-1, 13, 123, -7],
    ],
    [
        [0, 128, 0, 0],
        [-8, 124, 13, -1],
        [-12, 112, 32, -4],
        [-12, 94, 53, -7],
        [-10, 74, 74, -10],
        [-7, 53, 94, -12],
        [-4, 32, 112, -12],
        [-1, 13, 124, -8],
    ],
    [
        [0, 128, 0, 0],
        [-9, 124, 14, -1],
        [-13, 112, 33, -4],
        [-13, 95, 54, -8],
        [-11, 75, 75, -11],
        [-8, 54, 95, -13],
        [-4, 33, 112, -13],
        [-1, 14, 124, -9],
    ],
    [
        [0, 128, 0, 0],
        [-9, 123, 15, -1],
        [-14, 113, 34, -5],
        [-14, 95, 55, -8],
        [-12, 76, 76, -12],
        [-8, 55, 95, -14],
        [-5, 34, 112, -13],
        [-1, 15, 123, -9],
    ],
    [
        [0, 128, 0, 0],
        [-10, 124, 15, -1],
        [-14, 113, 34, -5],
        [-15, 96, 56, -9],
        [-13, 77, 77, -13],
        [-9, 56, 96, -15],
        [-5, 34, 113, -14],
        [-1, 15, 124, -10],
    ],
    [
        [0, 128, 0, 0],
        [-10, 123, 16, -1],
        [-15, 113, 35, -5],
        [-16, 98, 56, -10],
        [-14, 78, 78, -14],
        [-10, 56, 98, -16],
        [-5, 35, 113, -15],
        [-1, 16, 123, -10],
    ],
    [
        [0, 128, 0, 0],
        [-11, 124, 17, -2],
        [-16, 113, 36, -5],
        [-17, 98, 57, -10],
        [-14, 78, 78, -14],
        [-10, 57, 98, -17],
        [-5, 36, 113, -16],
        [-2, 17, 124, -11],
    ],
    [
        [0, 128, 0, 0],
        [-12, 125, 17, -2],
        [-17, 114, 37, -6],
        [-18, 99, 58, -11],
        [-15, 79, 79, -15],
        [-11, 58, 99, -18],
        [-6, 37, 114, -17],
        [-2, 17, 125, -12],
    ],
    [
        [0, 128, 0, 0],
        [-12, 124, 18, -2],
        [-18, 114, 38, -6],
        [-19, 99, 59, -11],
        [-16, 80, 80, -16],
        [-11, 59, 99, -19],
        [-6, 38, 114, -18],
        [-2, 18, 124, -12],
    ],
    [
        [0, 128, 0, 0],
        [-4, 118, 16, -2],
        [-7, 106, 34, -5],
        [-8, 90, 53, -7],
        [-8, 72, 72, -8],
        [-7, 53, 90, -8],
        [-5, 34, 106, -7],
        [-2, 16, 118, -4],
    ],
];

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as u8;
    }
}

fn fill_i16(buf: &mut [i16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as i16;
    }
}

/// Byte-offset range `[min, max]` (relative to the C pointer) the kernel
/// touches, recomputed independently from the C loop bounds.
fn src_range(st: i64) -> (i64, i64) {
    // rows r-1 for r in 0..11, columns -1..=9
    if st > 0 {
        (-st - 1, 9 * st + 9)
    } else if st < 0 {
        (9 * st - 1, -st + 9)
    } else {
        (-1, 9)
    }
}

fn dst_range(st: i64) -> (i64, i64) {
    // rows y for y in 0..8, columns 0..=7
    if st > 0 {
        (0, 7 * st + 7)
    } else if st < 0 {
        (7 * st, 7)
    } else {
        (0, 7)
    }
}

/// Allocate the source / destination buffers for a given stride + origin
/// misalignment `off`, fill them with random data, and return them together
/// with the chosen offsets.
fn make_buffers(
    stride: isize,
    off: usize,
    state: &mut u32,
) -> (Vec<u8>, Vec<u8>, usize, usize) {
    let st = stride as i64;
    let (smin, smax) = src_range(st);
    let (dmin, dmax) = dst_range(st);
    let src_off = (if smin < 0 { -smin } else { 0 }) as usize + off;
    let dst_off = (if dmin < 0 { -dmin } else { 0 }) as usize + off;
    // +32 canary bytes on both sides of the touched window.
    let src_len = (src_off as i64 + smax + 1 + 32) as usize;
    let dst_len = (dst_off as i64 + dmax + 1 + 32) as usize;
    let mut src = vec![0u8; src_len];
    let mut dst = vec![0u8; dst_len];
    fill_u8(&mut src, state);
    fill_u8(&mut dst, state);
    (src, dst, src_off, dst_off)
}

/// Differential check: independent oracle vs module scalar vs module dispatch,
/// comparing the *whole* destination buffer (canary) and asserting the source
/// is never modified.
fn diff(
    name: &str,
    stride: isize,
    off: usize,
    h: &[i16; 4],
    v: &[i16; 4],
    state: &mut u32,
) {
    let (src, dst, src_off, dst_off) = make_buffers(stride, off, state);
    let src_snapshot = src.clone();
    let mut a = dst.clone();
    let mut b = dst.clone();
    let mut c = dst.clone();
    oracle_filter_diag4(&mut a, dst_off, &src, src_off, stride, h, v);
    vp6_filter_diag4_scalar(&mut b, dst_off, &src, src_off, stride, h, v);
    vp6_filter_diag4(&mut c, dst_off, &src, src_off, stride, h, v);
    assert_eq!(a, b, "{name}: scalar != oracle stride={stride} off={off}");
    assert_eq!(a, c, "{name}: dispatch != oracle stride={stride} off={off}");
    assert_eq!(b, c, "{name}: dispatch != scalar stride={stride} off={off}");
    assert_eq!(src, src_snapshot, "{name}: src modified");
}

fn all_strides() -> Vec<isize> {
    [
        0, 8, -8, 11, -11, 16, -16, 17, -17, 32, -32, 33, -33, 48, -48, 64, -64, 65, -65,
    ]
    .to_vec()
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn oracle_real_weight_table() {
    // The complete vp6_block_copy_filter table, h and v from the same select
    // and position (the checkasm usage), over all strides and offsets.
    let mut state = 0x1234_5678u32;
    for &stride in &all_strides() {
        for off in 0..8usize {
            for sel in VP6_BLOCK_COPY_FILTER.iter() {
                for x8 in sel.iter() {
                    diff("real", stride, off, x8, x8, &mut state);
                }
            }
        }
    }
}

#[test]
fn oracle_real_weight_cross() {
    // h and v from different selects / positions.
    let mut state = 0x8765_4321u32;
    for &stride in &[16isize, -16, 32, -32] {
        for off in 0..4usize {
            for (i, sel) in VP6_BLOCK_COPY_FILTER.iter().enumerate() {
                for (j, x8) in sel.iter().enumerate() {
                    let other = VP6_BLOCK_COPY_FILTER[(i + 1) % 17][(j + 3) % 8];
                    diff("cross", stride, off, x8, &other, &mut state);
                    diff("cross", stride, off, &other, x8, &mut state);
                }
            }
        }
    }
}

#[test]
fn oracle_extreme_weights() {
    // Arbitrary int16 weights: the SIMD must match C for *all* of them (the
    // upstream asm's 16-bit intermediates only do so for the real table).
    let mut state = 0xFEED_FACEu32;
    let extremes: [[i16; 4]; 20] = [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, -1],
        [128, 0, 0, 0],
        [0, 128, 0, 0],
        [0, 0, 128, 0],
        [0, 0, 0, 128],
        [-32768, -32768, -32768, -32768],
        [32767, 32767, 32767, 32767],
        [1, 2, 3, 4],
        [-1, -2, -3, -4],
        [32767, -32768, 32767, -32768],
        [-32768, 32767, -32768, 32767],
        [255, 255, 255, 255],
        [-255, 255, -255, 255],
        [16384, 16384, 16384, 16384],
        [-16384, -16384, -16384, -16384],
    ];
    for &stride in &all_strides() {
        for off in 0..8usize {
            for w in extremes.iter() {
                diff("extreme", stride, off, w, w, &mut state);
                diff("extreme", stride, off, w, &[0, 128, 0, 0], &mut state);
                diff("extreme", stride, off, &[0, 128, 0, 0], w, &mut state);
            }
            // Random int16 weights.
            for _ in 0..6 {
                let mut h = [0i16; 4];
                let mut v = [0i16; 4];
                fill_i16(&mut h, &mut state);
                fill_i16(&mut v, &mut state);
                diff("random", stride, off, &h, &v, &mut state);
            }
        }
    }
}

#[test]
fn oracle_unaligned() {
    // Every origin offset 0..31 (unaligned loads / stores).
    let mut state = 0xAAAA_5555u32;
    let weights: [([i16; 4], [i16; 4]); 3] = [
        ([0, 128, 0, 0], [0, 128, 0, 0]),
        ([-8, 90, 53, -7], [-8, 90, 53, -7]),
        ([32767, -32768, 32767, -32768], [-32768, 32767, -32768, 32767]),
    ];
    for &stride in &[16isize, -16, 32, -32, 8, -8] {
        for off in 0..32usize {
            for (h, v) in weights.iter() {
                diff("unalign", stride, off, h, v, &mut state);
            }
        }
    }
}

#[test]
fn oracle_edge_patterns() {
    let mut state = 0xBADC0DEu32;
    let pats: [[u8; 11]; 8] = [
        [0; 11],
        [255; 11],
        [0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0],
        [255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
        [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        [0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0],
    ];
    let weights: [([i16; 4], [i16; 4]); 3] = [
        ([0, 128, 0, 0], [0, 128, 0, 0]),
        ([-4, 68, 68, -4], [-4, 68, 68, -4]),
        ([-19, 99, 59, -11], [-19, 99, 59, -11]),
    ];
    for &stride in &[16isize, -16, 32, -32, 8, -8] {
        for off in 0..8usize {
            for pat in pats.iter() {
                for (h, v) in weights.iter() {
                    let st = stride as i64;
                    let (smin, smax) = src_range(st);
                    let (dmin, dmax) = dst_range(st);
                    let src_off = (if smin < 0 { -smin } else { 0 }) as usize + off;
                    let dst_off = (if dmin < 0 { -dmin } else { 0 }) as usize + off;
                    let src_len = (src_off as i64 + smax + 1 + 32) as usize;
                    let dst_len = (dst_off as i64 + dmax + 1 + 32) as usize;
                    let mut src = vec![0u8; src_len];
                    fill_u8(&mut src, &mut state);
                    // Stamp the 11-byte pattern at offsets [-1..9] of every
                    // source row.
                    {
                        let mut s = src_off as i64 - st - 1;
                        for _ in 0..VP6_FILTER_DIAG4_SRC_ROWS {
                            for (j, &p) in pat.iter().enumerate() {
                                src[(s + j as i64) as usize] = p;
                            }
                            s += st;
                        }
                    }
                    let mut base = vec![0u8; dst_len];
                    fill_u8(&mut base, &mut state);
                    let mut a = base.clone();
                    let mut b = base.clone();
                    let mut c = base.clone();
                    oracle_filter_diag4(&mut a, dst_off, &src, src_off, stride, h, v);
                    vp6_filter_diag4_scalar(&mut b, dst_off, &src, src_off, stride, h, v);
                    vp6_filter_diag4(&mut c, dst_off, &src, src_off, stride, h, v);
                    assert_eq!(a, b, "edge scalar stride={stride}");
                    assert_eq!(a, c, "edge dispatch stride={stride}");
                }
            }
        }
    }
}

#[test]
fn oracle_canary_sentinel() {
    // Sentinel canaries: bytes outside the written 8x8 block must be intact
    // after the dispatch.  The written region is dst_off + y*stride + 0..8
    // for y in 0..8; everything else must keep the sentinel.
    let mut state = 0xCAFE_D00Du32;
    let weights: [([i16; 4], [i16; 4]); 2] = [
        ([0, 128, 0, 0], [0, 128, 0, 0]),
        ([-19, 99, 59, -11], [-19, 99, 59, -11]),
    ];
    for &stride in &[16isize, -16, 32, -32] {
        for &off in &[0usize, 3, 7] {
            for (h, v) in weights.iter() {
                let st = stride as i64;
                let (dmin, dmax) = dst_range(st);
                let dst_off = (if dmin < 0 { -dmin } else { 0 }) as usize + off;
                let dst_len = (dst_off as i64 + dmax + 1 + 32) as usize;
                let mut dst = vec![0xA5u8; dst_len];
                // Randomise only the would-be written region so the sentinel
                // check outside it is meaningful.
                {
                    let mut s = dst_off as i64;
                    for _ in 0..VP6_FILTER_DIAG4_DST_ROWS {
                        for j in 0..VP6_FILTER_DIAG4_WIDTH {
                            dst[(s + j as i64) as usize] = (lcg_next(&mut state) >> 16) as u8;
                        }
                        s += st;
                    }
                }
                let snapshot = dst.clone();
                let (src, _, src_off, _) = make_buffers(stride, off, &mut state);
                vp6_filter_diag4(&mut dst, dst_off, &src, src_off, stride, h, v);
                // Build the set of written indices.
                let mut written = vec![false; dst_len];
                {
                    let mut s = dst_off as i64;
                    for _ in 0..VP6_FILTER_DIAG4_DST_ROWS {
                        for j in 0..VP6_FILTER_DIAG4_WIDTH {
                            written[(s + j as i64) as usize] = true;
                        }
                        s += st;
                    }
                }
                for i in 0..dst_len {
                    if !written[i] {
                        assert_eq!(dst[i], snapshot[i], "canary i={i} stride={stride}");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// forced CPU-flag matrix
// ---------------------------------------------------------------------------

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn oracle_forced_flags() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX,
        AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2,
    };
    // Serial in spirit: this test mutates the global force/mask.  Other tests
    // in this binary only *read* the flags through dispatch, and every path
    // (scalar / SSE2 / AVX2) is bit-exact, so a concurrent forced level can
    // only route them through a different still-correct path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 4] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX, "avx"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2, "avx2"),
    ];
    let mut state = 0xF00D_u32;
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        for &stride in &[16isize, -16, 32, -32, 8, -8, 0] {
            for off in 0..8usize {
                for sel in VP6_BLOCK_COPY_FILTER.iter() {
                    for x8 in sel.iter() {
                        diff(name, stride, off, x8, x8, &mut state);
                    }
                }
                // Extreme weights under each forced level too.
                let w = [32767i16, -32768, 32767, -32768];
                diff(name, stride, off, &w, &w, &mut state);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// known-answer (hand-computed from the C reference)
// ---------------------------------------------------------------------------

#[test]
fn oracle_known_answer() {
    // h = v = [0,128,0,0], stride 16: the filter is a pure copy of the 8x8
    // source block (rows 0..7, columns 0..7 of the C pointer), because
    // (v*128 + 64) >> 7 == v for v in 0..=255.
    let stride = 16isize;
    let st = stride as i64;
    let (smin, smax) = src_range(st);
    let (dmin, dmax) = dst_range(st);
    let src_off = (if smin < 0 { -smin } else { 0 }) as usize;
    let dst_off = (if dmin < 0 { -dmin } else { 0 }) as usize;
    let src_len = (src_off as i64 + smax + 1) as usize;
    let dst_len = (dst_off as i64 + dmax + 1) as usize;
    let mut src = vec![0u8; src_len];
    // Ramp over the 11x11 window (row r at src_off+(r-1)*st, cols -1..9).
    {
        let mut s = src_off as i64 - st - 1;
        for y in 0..VP6_FILTER_DIAG4_SRC_ROWS {
            for j in 0..11 {
                src[(s + j as i64) as usize] = (y * 11 + j) as u8;
            }
            s += st;
        }
    }
    let mut a = vec![0xEEu8; dst_len];
    let mut b = vec![0xEEu8; dst_len];
    let h = [0i16, 128, 0, 0];
    let v = [0i16, 128, 0, 0];
    oracle_filter_diag4(&mut a, dst_off, &src, src_off, stride, &h, &v);
    vp6_filter_diag4(&mut b, dst_off, &src, src_off, stride, &h, &v);
    assert_eq!(a, b, "known-answer dispatch");
    // dst[y][x] == src[src_off + y*st + x] (pure copy of rows 0..7).
    for y in 0..VP6_FILTER_DIAG4_DST_ROWS {
        for x in 0..VP6_FILTER_DIAG4_WIDTH {
            let want = src[(src_off as i64 + y as i64 * st + x as i64) as usize];
            assert_eq!(b[dst_off + y * 16 + x], want, "copy y={y} x={x}");
        }
    }

    // Identity-ish: h = [0,128,0,0], v = [0,128,0,0] but stride -16 (flip).
    let stride = -16isize;
    let st = stride as i64;
    let (smin, smax) = src_range(st);
    let (dmin, dmax) = dst_range(st);
    let src_off = (if smin < 0 { -smin } else { 0 }) as usize;
    let dst_off = (if dmin < 0 { -dmin } else { 0 }) as usize;
    let src_len = (src_off as i64 + smax + 1) as usize;
    let dst_len = (dst_off as i64 + dmax + 1) as usize;
    let mut src = vec![0u8; src_len];
    {
        let mut s = src_off as i64 - st - 1;
        for y in 0..VP6_FILTER_DIAG4_SRC_ROWS {
            for j in 0..11 {
                src[(s + j as i64) as usize] = (y * 11 + j) as u8;
            }
            s += st;
        }
    }
    let mut a = vec![0xEEu8; dst_len];
    let mut b = vec![0xEEu8; dst_len];
    oracle_filter_diag4(&mut a, dst_off, &src, src_off, stride, &h, &v);
    vp6_filter_diag4(&mut b, dst_off, &src, src_off, stride, &h, &v);
    assert_eq!(a, b, "known-answer flip dispatch");
    for y in 0..VP6_FILTER_DIAG4_DST_ROWS {
        for x in 0..VP6_FILTER_DIAG4_WIDTH {
            let want = src[(src_off as i64 + y as i64 * st + x as i64) as usize];
            assert_eq!(b[(dst_off as i64 + y as i64 * st + x as i64) as usize], want);
        }
    }
}

#[test]
fn oracle_bounds_rejected() {
    // The safe entry point must panic when the slices do not cover the
    // touched window (positive and negative stride).
    let h = [0i16, 128, 0, 0];
    let v = [0i16, 128, 0, 0];
    // stride 16 needs src[-17 .. 153] and dst[0 .. 119] relative to the
    // C pointer; a too-small buffer must panic.
    let src = vec![0u8; 8];
    let mut dst = vec![0u8; 8];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        vp6_filter_diag4(&mut dst, 0, &src, 0, 16, &h, &v);
    }));
    assert!(r.is_err(), "expected src bounds panic");
    let src = vec![0u8; 200];
    let mut dst = vec![0u8; 8];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        vp6_filter_diag4(&mut dst, 0, &src, 17, 16, &h, &v);
    }));
    assert!(r.is_err(), "expected dst bounds panic");
    // A correctly sized buffer must NOT panic.
    let src = vec![0u8; 200];
    let mut dst = vec![0u8; 200];
    vp6_filter_diag4(&mut dst, 40, &src, 17, 16, &h, &v);
}
