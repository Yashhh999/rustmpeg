//! Differential oracle tests for the ProRes DSP kernels (`proresdsp`).
//!
//! Port of `libavcodec/proresdsp.c` (C reference) + `libavcodec/x86/
//! proresdsp.asm` (SSE2 / AVX / AVX2), release/9.1.  Every SIMD-dispatched
//! entry point is compared for exact equality with its scalar reference
//! (the literal C translation) over:
//! - exhaustive DC-only sweeps (all 65536 coefficient values, both
//!   bit depths) — the DC-only shortcut is the classic trap;
//! - a lane-position sweep (each of the 64 coefficient positions with
//!   edge values);
//! - random full-range blocks/qmat, odd strides, unaligned offsets and
//!   canary bytes around every destination;
//! - edge patterns (all-zero / all-min / all-max / checkerboard / ramp,
//!   extreme qmat, 10/12-bit-range data);
//! - the ProRes RAW (bayer) linearization-curve kernel;
//! - forced CPU-flag levels (scalar / SSE2 / AVX2) to prove the runtime
//!   dispatch stays bit-identical no matter which path is selected.
//!
//! Curated vectors additionally compare against closed forms derived by
//! hand from the C macros, so a shared scalar/SIMD mistake cannot hide
//! behind self-consistency.

// Byte-exact DSP tests inherently cast between u8/u16/u32/u64 and slice
// offsets; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::range_plus_one,
    clippy::unreadable_literal
)]

use rustmpeg_simd::proresdsp::{
    FF_IDCT_PERM_LIBMPEG2, FF_IDCT_PERM_NONE, FF_IDCT_PERM_PARTTRANS, FF_IDCT_PERM_TRANSPOSE,
    ff_init_scantable_permutation, ff_permute_scantable, ff_proresdsp_init, prores_idct_10,
    prores_idct_12, prores_idct_bayer_16, prores_idct_put_10, prores_idct_put_10_avx2,
    prores_idct_put_10_scalar, prores_idct_put_10_sse2, prores_idct_put_12,
    prores_idct_put_12_avx2, prores_idct_put_12_scalar, prores_idct_put_bayer_12,
    prores_idct_put_bayer_12_scalar, put_pixel_bayer_lin_curve_12, put_pixels_10, put_pixels_12,
};

/// Deterministic LCG (Numerical Recipes constants), same recipe as the
/// pattern helpers in the crate's unit tests.
fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_i16(buf: &mut [i16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as i16;
    }
}

fn fill_i16_bits(buf: &mut [i16], state: &mut u32, bits: u32) {
    let mask = (1u32 << bits) - 1;
    for v in buf.iter_mut() {
        *v = ((lcg_next(state) >> 16) & mask) as i16;
    }
}

fn fill_i32(buf: &mut [i32], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = lcg_next(state) as i32;
    }
}

const CANARY: u16 = 0xA5A5;

fn check_canary(buf: &[u16], start: usize, end: usize, ctx: &str) {
    for (i, &v) in buf[..start].iter().enumerate() {
        assert_eq!(v, CANARY, "{ctx}: canary before idx {i}");
    }
    for (i, &v) in buf[end..].iter().enumerate() {
        assert_eq!(v, CANARY, "{ctx}: canary after idx {}", end + i);
    }
}

/// Compare the 8 written elements of each of the 8 rows.
fn assert_rows_eq(a: &[u16], b: &[u16], stride: usize, off: usize, ctx: &str) {
    for r in 0..8 {
        let base = off + r * stride;
        assert_eq!(&a[base..base + 8], &b[base..base + 8], "{ctx}: row {r}");
    }
}

// ---------------------------------------------------------------------------
// 10-bit differential
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
fn compare_put10(block: &[i16], qmat: &[i16], stride: usize, off: usize, ctx: &str) {
    // Capture the feature bits once: another test may be mutating the
    // global force/mask concurrently (the forced-flags test), and the
    // direct SIMD call and its comparison must agree on the path.
    let sse2 = rustmpeg_simd::dispatch::has_sse2();
    let avx2 = rustmpeg_simd::dispatch::has_avx2();
    let linesize = (stride as isize) * 2;
    let len = off + 7 * stride + 8 + off;
    let mut e = vec![CANARY; len];
    let mut d = vec![CANARY; len];
    let mut s = vec![CANARY; len];
    let mut a = vec![CANARY; len];
    let mut be = block.to_vec();
    let mut bd = block.to_vec();
    let mut bs = block.to_vec();
    let mut ba = block.to_vec();
    prores_idct_put_10_scalar(&mut e[off..], linesize, &mut be, qmat);
    prores_idct_put_10(&mut d[off..], linesize, &mut bd, qmat);
    if sse2 {
        // SAFETY: SSE2 verified by the runtime check.
        unsafe { prores_idct_put_10_sse2(&mut s[off..], linesize, &mut bs, qmat) };
    }
    if avx2 {
        // SAFETY: AVX2 verified by the runtime check.
        unsafe { prores_idct_put_10_avx2(&mut a[off..], linesize, &mut ba, qmat) };
    }
    let end = off + 7 * stride + 8;
    check_canary(&e, off, end, ctx);
    check_canary(&d, off, end, ctx);
    assert_rows_eq(&e, &d, stride, off, &format!("{ctx} dispatch"));
    if sse2 {
        check_canary(&s, off, end, ctx);
        assert_rows_eq(&e, &s, stride, off, &format!("{ctx} sse2"));
    }
    if avx2 {
        check_canary(&a, off, end, ctx);
        assert_rows_eq(&e, &a, stride, off, &format!("{ctx} avx2"));
    }
}

/// Exhaustive over all 65536 DC values (tight stride, unaligned by 1).
#[test]
fn oracle_prores_put10_dc_exhaustive() {
    let qmat = [1i16; 64];
    let stride = 8usize;
    let off = 1usize;
    let len = off + 64 + off;
    let linesize = (stride as isize) * 2;
    #[cfg(target_arch = "x86_64")]
    let (sse2, avx2) = (
        rustmpeg_simd::dispatch::has_sse2(),
        rustmpeg_simd::dispatch::has_avx2(),
    );
    let mut e = vec![CANARY; len];
    let mut d = vec![CANARY; len];
    let mut s = vec![CANARY; len];
    let mut a = vec![CANARY; len];
    for c in 0..=0xFFFFu32 {
        let c = c as i16;
        let mut be = [0i16; 64];
        be[0] = c;
        let mut bd = be;
        let mut bs = be;
        let mut ba = be;
        prores_idct_put_10_scalar(&mut e[off..], linesize, &mut be, &qmat);
        prores_idct_put_10(&mut d[off..], linesize, &mut bd, &qmat);
        #[cfg(target_arch = "x86_64")]
        {
            if sse2 {
                // SAFETY: SSE2 verified by the runtime check.
                unsafe { prores_idct_put_10_sse2(&mut s[off..], linesize, &mut bs, &qmat) };
            }
            if avx2 {
                // SAFETY: AVX2 verified by the runtime check.
                unsafe { prores_idct_put_10_avx2(&mut a[off..], linesize, &mut ba, &qmat) };
            }
        }
        assert_eq!(&e[off..off + 64], &d[off..off + 64], "dispatch c={c}");
        #[cfg(target_arch = "x86_64")]
        {
            if sse2 {
                assert_eq!(&e[off..off + 64], &s[off..off + 64], "sse2 c={c}");
            }
            if avx2 {
                assert_eq!(&e[off..off + 64], &a[off..off + 64], "avx2 c={c}");
            }
        }
    }
    check_canary(&e, off, off + 64, "10b dc exhaustive scalar");
    check_canary(&d, off, off + 64, "10b dc exhaustive dispatch");
}

/// Lane-position sweep: every one of the 64 coefficient positions with
/// edge values.
#[test]
fn oracle_prores_put10_single_coefficient_positions() {
    let qmat = [1i16; 64];
    let values: [i16; 21] = [
        i16::MIN,
        i16::MIN + 1,
        -32767,
        -24576,
        -16384,
        -1024,
        -1,
        0,
        1,
        2,
        1023,
        1024,
        16383,
        16384,
        24575,
        24576,
        24577,
        32766,
        32767,
        12345,
        -12345,
    ];
    for pos in 0..64 {
        for &v in &values {
            let mut block = [0i16; 64];
            block[pos] = v;
            compare_put10(&block, &qmat, 8, 1, &format!("single pos={pos} v={v}"));
        }
    }
}

/// Random full-range blocks/qmat, odd strides, unaligned offsets.
#[test]
fn oracle_prores_put10_random_matches_scalar() {
    let mut state = 0x10F00u32;
    let strides = [8usize, 9, 15, 16, 17, 31, 64, 100];
    for iter in 0..768 {
        let mut block = [0i16; 64];
        let mut qmat = [0i16; 64];
        fill_i16(&mut block, &mut state);
        fill_i16(&mut qmat, &mut state);
        let stride = strides[iter % strides.len()];
        let off = [0usize, 1, 3][iter % 3];
        compare_put10(&block, &qmat, stride, off, &format!("random iter={iter}"));
    }
}

// ---------------------------------------------------------------------------
// 12-bit differential
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
fn compare_put12(block: &[i16], qmat: &[i16], stride: usize, off: usize, ctx: &str) {
    let avx2 = rustmpeg_simd::dispatch::has_avx2();
    let linesize = (stride as isize) * 2;
    let len = off + 7 * stride + 8 + off;
    let mut e = vec![CANARY; len];
    let mut d = vec![CANARY; len];
    let mut a = vec![CANARY; len];
    let mut be = block.to_vec();
    let mut bd = block.to_vec();
    let mut ba = block.to_vec();
    prores_idct_put_12_scalar(&mut e[off..], linesize, &mut be, qmat);
    prores_idct_put_12(&mut d[off..], linesize, &mut bd, qmat);
    if avx2 {
        // SAFETY: AVX2 verified by the runtime check.
        unsafe { prores_idct_put_12_avx2(&mut a[off..], linesize, &mut ba, qmat) };
    }
    let end = off + 7 * stride + 8;
    check_canary(&e, off, end, ctx);
    check_canary(&d, off, end, ctx);
    assert_rows_eq(&e, &d, stride, off, &format!("{ctx} dispatch"));
    if avx2 {
        check_canary(&a, off, end, ctx);
        assert_rows_eq(&e, &a, stride, off, &format!("{ctx} avx2"));
    }
}

/// Exhaustive over all 65536 DC values (12-bit, tight stride, unaligned).
#[test]
fn oracle_prores_put12_dc_exhaustive() {
    let qmat = [1i16; 64];
    let stride = 8usize;
    let off = 1usize;
    let len = off + 64 + off;
    let linesize = (stride as isize) * 2;
    #[cfg(target_arch = "x86_64")]
    let avx2 = rustmpeg_simd::dispatch::has_avx2();
    let mut e = vec![CANARY; len];
    let mut d = vec![CANARY; len];
    let mut a = vec![CANARY; len];
    for c in 0..=0xFFFFu32 {
        let c = c as i16;
        let mut be = [0i16; 64];
        be[0] = c;
        let mut bd = be;
        let mut ba = be;
        prores_idct_put_12_scalar(&mut e[off..], linesize, &mut be, &qmat);
        prores_idct_put_12(&mut d[off..], linesize, &mut bd, &qmat);
        #[cfg(target_arch = "x86_64")]
        {
            if avx2 {
                // SAFETY: AVX2 verified by the runtime check.
                unsafe { prores_idct_put_12_avx2(&mut a[off..], linesize, &mut ba, &qmat) };
            }
        }
        assert_eq!(&e[off..off + 64], &d[off..off + 64], "dispatch c={c}");
        #[cfg(target_arch = "x86_64")]
        {
            if avx2 {
                assert_eq!(&e[off..off + 64], &a[off..off + 64], "avx2 c={c}");
            }
        }
    }
    check_canary(&e, off, off + 64, "12b dc exhaustive scalar");
    check_canary(&d, off, off + 64, "12b dc exhaustive dispatch");
}

#[test]
fn oracle_prores_put12_single_coefficient_positions() {
    let qmat = [1i16; 64];
    let values: [i16; 21] = [
        i16::MIN,
        i16::MIN + 1,
        -32767,
        -24576,
        -16384,
        -1024,
        -1,
        0,
        1,
        2,
        1023,
        1024,
        16383,
        16384,
        24575,
        24576,
        24577,
        32766,
        32767,
        12345,
        -12345,
    ];
    for pos in 0..64 {
        for &v in &values {
            let mut block = [0i16; 64];
            block[pos] = v;
            compare_put12(&block, &qmat, 8, 1, &format!("single pos={pos} v={v}"));
        }
    }
}

#[test]
fn oracle_prores_put12_random_matches_scalar() {
    let mut state = 0x12F00u32;
    let strides = [8usize, 9, 15, 16, 17, 31, 64, 100];
    for iter in 0..768 {
        let mut block = [0i16; 64];
        let mut qmat = [0i16; 64];
        fill_i16(&mut block, &mut state);
        fill_i16(&mut qmat, &mut state);
        let stride = strides[iter % strides.len()];
        let off = [0usize, 1, 3][iter % 3];
        compare_put12(&block, &qmat, stride, off, &format!("random iter={iter}"));
    }
}

// ---------------------------------------------------------------------------
// Edge patterns + realistic ranges
// ---------------------------------------------------------------------------

#[test]
fn oracle_prores_edge_patterns() {
    let mut state = 0xED6E10u32;
    let mut patterns: Vec<([i16; 64], &'static str)> = Vec::with_capacity(8);
    patterns.push(([0; 64], "zero"));
    patterns.push(([-1; 64], "all-min"));
    patterns.push(([i16::MAX; 64], "all-max"));
    patterns.push(([i16::MIN; 64], "all-min32768"));
    let mut dc = [0i16; 64];
    dc[0] = 32767;
    patterns.push((dc, "dc-max"));
    let mut dc2 = [0i16; 64];
    dc2[0] = -32768;
    patterns.push((dc2, "dc-min"));
    let mut checker = [0i16; 64];
    for (i, v) in checker.iter_mut().enumerate() {
        *v = if i % 2 == 0 { i16::MAX } else { i16::MIN };
    }
    patterns.push((checker, "checkerboard"));
    let mut ramp = [0i16; 64];
    for (i, v) in ramp.iter_mut().enumerate() {
        *v = (i as i16).wrapping_mul(1021);
    }
    patterns.push((ramp, "ramp"));
    let qmat_extremes: [[i16; 64]; 4] = [[1; 64], [i16::MAX; 64], [i16::MIN; 64], {
        let mut q = [0i16; 64];
        fill_i16(&mut q, &mut state);
        q
    }];
    for (block, name) in &patterns {
        for (qi, qmat) in qmat_extremes.iter().enumerate() {
            compare_put10(block, qmat, 8, 1, &format!("edge {name} qmat{qi}"));
            compare_put12(block, qmat, 8, 1, &format!("edge12 {name} qmat{qi}"));
        }
    }
    // 10-bit / 12-bit range random data (the realistic case).
    for bits in [10u32, 12] {
        for iter in 0..64 {
            let mut block = [0i16; 64];
            let mut qmat = [4i16; 64];
            fill_i16_bits(&mut block, &mut state, bits);
            fill_i16_bits(&mut qmat, &mut state, 8);
            compare_put10(&block, &qmat, 16, 0, &format!("range{bits} iter={iter}"));
            compare_put12(&block, &qmat, 16, 0, &format!("range12_{bits} iter={iter}"));
        }
    }
}

// ---------------------------------------------------------------------------
// ProRes RAW (bayer) linearization curve
// ---------------------------------------------------------------------------

#[test]
fn oracle_prores_bayer12_matches_pipeline() {
    let mut state = 0xBA7E12u32;
    // The bayer kernel advances rows by 2*linesize elements, so only even
    // strides are expressible through the C API.
    let strides = [8usize, 16, 32, 64];
    for iter in 0..256 {
        let mut block = [0i32; 64];
        let mut qmat = [0i16; 64];
        let mut curve = [0u16; 8];
        fill_i32(&mut block, &mut state);
        fill_i16(&mut qmat, &mut state);
        for v in curve.iter_mut() {
            *v = lcg_next(&mut state) as u16;
        }
        let stride = strides[iter % strides.len()];
        let off = [0usize, 1, 3][iter % 3];
        let linesize = stride as isize / 2;
        let len = off + 7 * stride + 16 + off;
        let mut e = vec![CANARY; len];
        let mut d = vec![CANARY; len];
        let mut be = block;
        let mut bd = block;
        prores_idct_put_bayer_12_scalar(&mut e[off..], linesize, &mut be, &qmat, &curve);
        prores_idct_put_bayer_12(&mut d[off..], linesize, &mut bd, &qmat, &curve);
        let end = off + 7 * stride + 16;
        check_canary(&e, off, end, &format!("bayer iter={iter}"));
        check_canary(&d, off, end, &format!("bayer iter={iter}"));
        for r in 0..8 {
            let base = off + r * stride;
            for x in 0..8 {
                assert_eq!(
                    e[base + x * 2],
                    d[base + x * 2],
                    "bayer iter={iter} r={r} x={x}"
                );
                // odd columns must be untouched
                assert_eq!(
                    d[base + x * 2 + 1],
                    CANARY,
                    "bayer odd iter={iter} r={r} x={x}"
                );
            }
        }
    }
    // Extreme curves: all-zero, all-65535, monotonic extremes.
    let mut block = [0i32; 64];
    fill_i32(&mut block, &mut state);
    for curve in [
        [0u16; 8],
        [65535u16; 8],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [65535, 32768, 16384, 8192, 4096, 2048, 1024, 512],
    ] {
        let qmat = [1i16; 64];
        let stride = 16usize;
        let len = 7 * stride + 16 + 2;
        let mut e = vec![CANARY; len];
        let mut d = vec![CANARY; len];
        let mut be = block;
        let mut bd = block;
        prores_idct_put_bayer_12_scalar(&mut e[1..], 8, &mut be, &qmat, &curve);
        prores_idct_put_bayer_12(&mut d[1..], 8, &mut bd, &qmat, &curve);
        assert_eq!(e, d, "bayer extreme curve");
    }
}

/// `put_pixel_bayer_lin_curve_12` in isolation: closed-form spot checks.
#[test]
fn oracle_prores_bayer_put_pixel_closed_form() {
    let curve: [u16; 8] = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768];
    // in = 0 -> u = 32768, seg 4, frac 0, cp0 4096, cp1 8192:
    // o = (4096*8192 + 4096*0 + 4096) >> 13 = 4096.
    let mut dst = vec![CANARY; 128];
    let block = [0i32; 64];
    put_pixel_bayer_lin_curve_12(&mut dst, 16, &block, &curve);
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(dst[y * 16 + x * 2], 4096, "zero y={y} x={x}");
        }
    }
    // in = 32767 -> u = 65535, seg 7, frac 8191, cp0 32768, cp1 0:
    // o = (32768*8192 + 32768*8191 + 4096) >> 13 = 65532.
    let mut block = [0i32; 64];
    block[0] = 32767;
    let mut dst = vec![CANARY; 128];
    put_pixel_bayer_lin_curve_12(&mut dst, 16, &block, &curve);
    assert_eq!(dst[0], 65532, "dc");
    // in = -32768 -> u = 0, seg 0, frac 0, cp0 0, cp1 512: o = 0.
    let mut block = [0i32; 64];
    block[0] = -32768;
    let mut dst = vec![CANARY; 128];
    put_pixel_bayer_lin_curve_12(&mut dst, 16, &block, &curve);
    assert_eq!(dst[0], 0, "min");
    // in = i32::MAX -> the C `in + 32768` overflows int32 (UB; wraps in
    // practice) to a negative value -> av_clip_uint16 clamps to 0 -> o = 0.
    let mut block = [0i32; 64];
    block[0] = i32::MAX;
    let mut dst = vec![CANARY; 128];
    put_pixel_bayer_lin_curve_12(&mut dst, 16, &block, &curve);
    assert_eq!(dst[0], 0, "i32max");
}

// ---------------------------------------------------------------------------
// Known answers (closed forms independent of the implementation)
// ---------------------------------------------------------------------------

/// Hand-computed DC-only closed forms: with `qmat = 1` and only
/// `block[0] = c` non-zero, the row pass splats `t = ((c + 1) >> 1) &
/// 0xffff` (as `i16`) across all of row 0, so after the `+8192` column
/// bias *every* column is the DC-only column `(t + 8192, 0, ..)`: the
/// whole 8x8 output is `clip((t + 8200) >> 4)` for 10-bit and
/// `clip(32767*(t + 8194) >> 17)` for 12-bit.
#[test]
fn oracle_prores_known_answers_dc_only() {
    let qmat = [1i16; 64];
    let stride = 8usize;
    let off = 1usize;
    let len = off + 64 + off;
    for &c in &[
        0i16,
        1,
        -1,
        2,
        -2,
        1023,
        1024,
        -1024,
        16383,
        16384,
        -16384,
        24575,
        24576,
        24577,
        32766,
        32767,
        i16::MIN,
        i16::MIN + 1,
        -32767,
        12345,
        -12345,
    ] {
        let t = (((c as i32 + 1) >> 1) & 0xffff) as u16 as i16;
        let mut block = [0i16; 64];
        block[0] = c;
        let mut out = vec![CANARY; len];
        prores_idct_put_10_scalar(&mut out[off..], (stride * 2) as isize, &mut block, &qmat);
        let want = ((t as i32 + 8200) >> 4).clamp(4, 1019) as u16;
        for i in 0..64 {
            assert_eq!(out[off + i], want, "10b c={c} i={i}");
        }
        let mut block = [0i16; 64];
        block[0] = c;
        let mut out = vec![CANARY; len];
        prores_idct_put_12_scalar(&mut out[off..], (stride * 2) as isize, &mut block, &qmat);
        let a0 = (32767u32).wrapping_mul((t as i32 + 8194) as u32);
        let want = ((a0 as i32) >> 17).clamp(4, 4091) as u16;
        for i in 0..64 {
            assert_eq!(out[off + i], want, "12b c={c} i={i}");
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline composition (C reference building blocks)
// ---------------------------------------------------------------------------

#[test]
fn oracle_prores_pipeline_composition() {
    let mut state = 0xC0FFEE01u32;
    for iter in 0..64 {
        let mut block = [0i16; 64];
        let mut qmat = [0i16; 64];
        fill_i16(&mut block, &mut state);
        fill_i16(&mut qmat, &mut state);
        let stride = 8usize;
        let mut e = vec![CANARY; 64 + 2];
        let mut b1 = block;
        prores_idct_put_10_scalar(&mut e[1..], (stride * 2) as isize, &mut b1, &qmat);
        let mut b2 = block;
        prores_idct_10(&mut b2, &qmat);
        let mut e2 = vec![CANARY; 64 + 2];
        put_pixels_10(&mut e2[1..], stride, &b2);
        assert_eq!(e, e2, "compose 10 iter={iter}");

        let mut b3 = block;
        prores_idct_put_12_scalar(&mut e[1..], (stride * 2) as isize, &mut b3, &qmat);
        let mut b4 = block;
        prores_idct_12(&mut b4, &qmat);
        let mut e3 = vec![CANARY; 64 + 2];
        put_pixels_12(&mut e3[1..], stride, &b4);
        assert_eq!(e, e3, "compose 12 iter={iter}");

        // bayer: prores_idct_bayer_16 + put_pixel_bayer_lin_curve_12
        let mut block32 = [0i32; 64];
        fill_i32(&mut block32, &mut state);
        let mut curve = [0u16; 8];
        for v in curve.iter_mut() {
            *v = lcg_next(&mut state) as u16;
        }
        let stride = 16usize;
        let len = 7 * stride + 16 + 2;
        let mut e = vec![CANARY; len];
        let mut b1 = block32;
        prores_idct_put_bayer_12_scalar(&mut e[1..], 8, &mut b1, &qmat, &curve);
        let mut b2 = block32;
        prores_idct_bayer_16(&mut b2, &qmat);
        let mut e2 = vec![CANARY; len];
        put_pixel_bayer_lin_curve_12(&mut e2[1..], stride, &b2, &curve);
        assert_eq!(e, e2, "compose bayer iter={iter}");
    }
}

// ---------------------------------------------------------------------------
// Init / permutation tables
// ---------------------------------------------------------------------------

#[test]
fn oracle_prores_permutation_tables() {
    let mut p = [0u8; 64];
    ff_init_scantable_permutation(&mut p, FF_IDCT_PERM_NONE);
    for (i, &v) in p.iter().enumerate() {
        assert_eq!(v, i as u8, "none {i}");
    }
    ff_init_scantable_permutation(&mut p, FF_IDCT_PERM_TRANSPOSE);
    for (i, &v) in p.iter().enumerate() {
        assert_eq!(v, (((i & 7) << 3) | (i >> 3)) as u8, "transpose {i}");
    }
    ff_init_scantable_permutation(&mut p, FF_IDCT_PERM_LIBMPEG2);
    for (i, &v) in p.iter().enumerate() {
        assert_eq!(
            v,
            ((i & 0x38) | ((i & 6) >> 1) | ((i & 1) << 2)) as u8,
            "libmpeg2 {i}"
        );
    }
    ff_init_scantable_permutation(&mut p, FF_IDCT_PERM_PARTTRANS);
    for (i, &v) in p.iter().enumerate() {
        assert_eq!(
            v,
            ((i & 0x24) | ((i & 3) << 3) | ((i >> 3) & 3)) as u8,
            "parttrans {i}"
        );
    }
    // Unknown type: table unchanged.
    let before = p;
    ff_init_scantable_permutation(&mut p, 99);
    assert_eq!(p, before, "unknown perm type must not touch the table");

    // ff_permute_scantable: dst[i] = permutation[src[i]]
    let mut src = [0u8; 64];
    for (i, v) in src.iter_mut().enumerate() {
        *v = (63 - i) as u8;
    }
    let perm: [u8; 64] = std::array::from_fn(|i| (((i & 7) << 3) | (i >> 3)) as u8);
    let mut dst = [0u8; 64];
    ff_permute_scantable(&mut dst, &src, &perm);
    for i in 0..64 {
        assert_eq!(dst[i], perm[src[i] as usize], "permute {i}");
    }
}

#[test]
fn oracle_prores_init_context() {
    for bits in [10i32, 12] {
        let ctx = ff_proresdsp_init(bits);
        // This port's kernels take normal-order blocks, so the permutation
        // is always NONE (upstream x86 reports TRANSPOSE).
        assert_eq!(ctx.idct_permutation_type, FF_IDCT_PERM_NONE);
        for (i, &v) in ctx.idct_permutation.iter().enumerate() {
            assert_eq!(v, i as u8, "bits={bits} {i}");
        }
    }
}

// ---------------------------------------------------------------------------
// Forced CPU flags — dispatch must respect av_force_cpu_flags / mask and
// stay bit-identical no matter which path is selected.
// ---------------------------------------------------------------------------

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn oracle_prores_dispatch_forced_flags() {
    use rustmpeg_util::cpu::{
        AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2, av_force_cpu_flags,
        av_get_cpu_flags_mask, av_set_cpu_flags_mask,
    };
    // Serial: this test mutates the global CPU-flag force/mask.  Other tests
    // in this binary only *read* the flags (via dispatch), so a concurrent
    // forced level can only route them through a different (still correct)
    // path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let mut state = 0xFEED_FACEu32;
    let strides = [8usize, 16, 9, 64];
    let levels: [(i32, &str); 4] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX, "avx"),
        (
            AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2,
            "avx2",
        ),
    ];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        for iter in 0..96 {
            let mut block = [0i16; 64];
            let mut qmat = [0i16; 64];
            fill_i16(&mut block, &mut state);
            fill_i16(&mut qmat, &mut state);
            let stride = strides[iter % strides.len()];
            let off = [0usize, 1, 3][iter % 3];
            let linesize = (stride as isize) * 2;
            let len = off + 7 * stride + 8 + off;
            let mut e = vec![CANARY; len];
            let mut d = vec![CANARY; len];
            let mut be = block;
            let mut bd = block;
            prores_idct_put_10_scalar(&mut e[off..], linesize, &mut be, &qmat);
            prores_idct_put_10(&mut d[off..], linesize, &mut bd, &qmat);
            let end = off + 7 * stride + 8;
            check_canary(&d, off, end, &format!("forced10 {name} iter={iter}"));
            assert_rows_eq(&e, &d, stride, off, &format!("forced10 {name} iter={iter}"));

            let mut e = vec![CANARY; len];
            let mut d = vec![CANARY; len];
            let mut be = block;
            let mut bd = block;
            prores_idct_put_12_scalar(&mut e[off..], linesize, &mut be, &qmat);
            prores_idct_put_12(&mut d[off..], linesize, &mut bd, &qmat);
            check_canary(&d, off, end, &format!("forced12 {name} iter={iter}"));
            assert_rows_eq(&e, &d, stride, off, &format!("forced12 {name} iter={iter}"));
        }
    }
}
