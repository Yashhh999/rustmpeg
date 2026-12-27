//! Exhaustive differential oracle tests for `rustmpeg_simd::h264weight`
//! (clean-room port of `libavcodec/x86/h264_weight.asm` + the C reference
//! `H264_WEIGHT` macro in `libavcodec/h264dsp_template.c`, FFmpeg
//! release/9.1; the 8-bit kernel file is named `h264_weight.asm` there,
//! historically `h264_weight_8bit.asm`).
//!
//! Oracle = the scalar C-reference ports (`*_scalar`). Every
//! runtime-dispatched kernel is compared bit-for-bit against the scalar
//! reference over:
//! - all four block widths (16/8/4/2), heights 0..=17 (zero/odd/even,
//!   every tail) plus large heights, row strides with 0..=17 bytes of
//!   padding (unaligned rows) and unaligned slice starts (offset 1..=3),
//! - random / ramp / checkerboard / all-zero / all-max patterns,
//! - `log2_denom` 0..=7 (the checkasm/FATE domain) plus the shift extremes
//!   31 (weight) / 30 (biweight) and a random fuzz over the full C shift
//!   domain,
//! - boundary weight/offset/weightd/weights values: 0, ±1, ±2, ±127,
//!   ±128, ±32767/32768, ±65535/65536, i32::MIN/MAX — the upstream asm's
//!   16-bit lanes wrap/saturate outside the H.264 legal range; this port's
//!   32-bit lanes must match the C `int` arithmetic exactly there,
//! - the biweight `weightd`/`weights == 128` special case (the asm halves
//!   the weights and the offset and shifts by `d` instead of `d+1`),
//! - exhaustive small domains: all 256 byte values through the 2-pixel
//!   weight kernel for a grid of (d, weight, offset), and all 65536
//!   (src, dst) byte pairs through the 2-pixel biweight kernel,
//! - lane-position probes: a single differing sample planted at every
//!   position of the source,
//! - canary bytes around every destination / mutable buffer (and a
//!   read-only check of the biweight `src`), proving the SIMD paths write
//!   exactly the C write set — `W` bytes per row, `(height-1)*stride + W`
//!   total — and nothing more,
//! - `stride == 0` (every row aliases row 0) and large-height edge cases,
//! - CPU-flag forcing (AVX2 / SSE2 / SSE4.1 / mask-0) with each dispatched
//!   path compared to the scalar reference.
//!
//! Documented limits: the upstream asm's 16-bit lanes are only exact for
//! the H.264 legal range (weights/offsets in [-128, 127], `log2_denom <= 7`)
//! and its half-width (2-row) variants require even height; this port
//! matches the *C* reference for the full input domain and any height (see
//! the module docs). The asm's SSSE3 `pmaddubsw` tier is subsumed by the
//! 32-bit-lane SSE2/AVX2 kernels. 2-pixel blocks have no upstream SIMD.

// Byte-exact DSP tests inherently cast between u8/i32 and drive index
// loops; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::too_many_arguments
)]

use rustmpeg_simd::h264weight::{
    biweight_h264_pixels16, biweight_h264_pixels16_scalar, biweight_h264_pixels2,
    biweight_h264_pixels2_scalar, biweight_h264_pixels4, biweight_h264_pixels4_scalar,
    biweight_h264_pixels8, biweight_h264_pixels8_scalar, weight_h264_pixels16,
    weight_h264_pixels16_scalar, weight_h264_pixels2, weight_h264_pixels2_scalar,
    weight_h264_pixels4, weight_h264_pixels4_scalar, weight_h264_pixels8,
    weight_h264_pixels8_scalar,
};

/// Deterministic LCG (Numerical Recipes constants), same recipe as the
/// pattern helpers in the crate's unit tests.
fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) & 0xFF) as u8;
    }
}

/// Ramp / checkerboard / zero / max / boundary patterns by `kind`.
fn pattern_u8(buf: &mut [u8], kind: u32) {
    for (i, v) in buf.iter_mut().enumerate() {
        *v = match kind {
            0 => (i * 37 + 11) as u8,
            1 => if i & 1 == 0 { 0 } else { 255 },
            2 => 0,
            3 => 255,
            4 => (i % 5) as u8,
            _ => (i.wrapping_mul(31).wrapping_add(7)) as u8,
        };
    }
}

const WIDTHS: [usize; 4] = [16, 8, 4, 2];
const HEIGHTS: [usize; 9] = [0, 1, 2, 3, 5, 7, 8, 16, 17];
const PADS: [usize; 5] = [0, 1, 3, 7, 17];
const STARTS: [usize; 3] = [0, 1, 3];

/// Boundary parameter values (the asm's 16-bit lanes diverge from C here;
/// this port must not).
const WEIGHTS: [i32; 12] = [
    0,
    1,
    -1,
    2,
    127,
    -128,
    32767,
    -32768,
    65535,
    -65536,
    i32::MAX,
    i32::MIN,
];
const OFFSETS: [i32; 8] = [0, 1, -1, 2, 127, -128, i32::MAX, i32::MIN];
/// `weightd`/`weights` pairs, including the asm's `== 128` halving special
/// case, both signs, and wrapping extremes.
const BI_PAIRS: [(i32, i32); 14] = [
    (1, 1),
    (0, 0),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (127, 127),
    (-128, -128),
    (128, 128),
    (128, -128),
    (-128, 128),
    (32767, -32768),
    (-32768, 32767),
    (i32::MAX, i32::MIN),
    (i32::MIN, i32::MAX),
];

/// Dispatch one `weight_h264_pixels{W}` call (`scalar` selects the oracle).
#[inline]
fn weight_call(
    w: usize,
    scalar: bool,
    block: &mut [u8],
    stride: usize,
    h: usize,
    d: u32,
    weight: i32,
    offset: i32,
) {
    match (w, scalar) {
        (16, true) => weight_h264_pixels16_scalar(block, stride, h, d, weight, offset),
        (16, false) => weight_h264_pixels16(block, stride, h, d, weight, offset),
        (8, true) => weight_h264_pixels8_scalar(block, stride, h, d, weight, offset),
        (8, false) => weight_h264_pixels8(block, stride, h, d, weight, offset),
        (4, true) => weight_h264_pixels4_scalar(block, stride, h, d, weight, offset),
        (4, false) => weight_h264_pixels4(block, stride, h, d, weight, offset),
        (2, true) => weight_h264_pixels2_scalar(block, stride, h, d, weight, offset),
        (2, false) => weight_h264_pixels2(block, stride, h, d, weight, offset),
        _ => unreachable!("weight_call width {w}"),
    }
}

/// Dispatch one `biweight_h264_pixels{W}` call (`scalar` selects the oracle).
#[inline]
fn biweight_call(
    w: usize,
    scalar: bool,
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    h: usize,
    d: u32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    match (w, scalar) {
        (16, true) => biweight_h264_pixels16_scalar(dst, src, stride, h, d, weightd, weights, offset),
        (16, false) => biweight_h264_pixels16(dst, src, stride, h, d, weightd, weights, offset),
        (8, true) => biweight_h264_pixels8_scalar(dst, src, stride, h, d, weightd, weights, offset),
        (8, false) => biweight_h264_pixels8(dst, src, stride, h, d, weightd, weights, offset),
        (4, true) => biweight_h264_pixels4_scalar(dst, src, stride, h, d, weightd, weights, offset),
        (4, false) => biweight_h264_pixels4(dst, src, stride, h, d, weightd, weights, offset),
        (2, true) => biweight_h264_pixels2_scalar(dst, src, stride, h, d, weightd, weights, offset),
        (2, false) => biweight_h264_pixels2(dst, src, stride, h, d, weightd, weights, offset),
        _ => unreachable!("biweight_call width {w}"),
    }
}

// ---------------------------------------------------------------------------
// weight: full layout x parameter grid
// ---------------------------------------------------------------------------

#[test]
fn weight_all_shapes_match_scalar() {
    let mut state = 0x57E14748u32;
    for &w in &WIDTHS {
        for &h in &HEIGHTS {
            for &pad in &PADS {
                let stride = w + pad;
                let need = h.saturating_sub(1) * stride + w;
                for &start in &STARTS {
                    let len = need + 32;
                    for kind in 0..4u32 {
                        let mut base = vec![0u8; start + len];
                        pattern_u8(&mut base[start..], kind);
                        fill_u8(&mut base[start..start + len / 2], &mut state);
                        for &d in &[0u32, 1, 2, 3, 7, 31] {
                            for &weight in &WEIGHTS {
                                for &offset in &OFFSETS {
                                    let mut b1 = base.clone();
                                    let mut b2 = base.clone();
                                    weight_call(
                                        w,
                                        true,
                                        &mut b1[start..],
                                        stride,
                                        h,
                                        d,
                                        weight,
                                        offset,
                                    );
                                    weight_call(
                                        w,
                                        false,
                                        &mut b2[start..],
                                        stride,
                                        h,
                                        d,
                                        weight,
                                        offset,
                                    );
                                    assert_eq!(
                                        b1, b2,
                                        "weight w={w} h={h} pad={pad} start={start} kind={kind} \
                                         d={d} wt={weight} off={offset}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// biweight: full layout x parameter grid
// ---------------------------------------------------------------------------

#[test]
fn biweight_all_shapes_match_scalar() {
    let mut state = 0x57E14749u32;
    for &w in &WIDTHS {
        for &h in &HEIGHTS {
            for &pad in &PADS {
                let stride = w + pad;
                let need = h.saturating_sub(1) * stride + w;
                for &start in &STARTS {
                    let len = need + 32;
                    for kind in 0..4u32 {
                        let mut base = vec![0u8; start + len];
                        pattern_u8(&mut base[start..], kind);
                        fill_u8(&mut base[start..start + len / 2], &mut state);
                        for &d in &[0u32, 1, 2, 3, 7, 30] {
                            for &(weightd, weights) in &BI_PAIRS {
                                for &offset in &OFFSETS {
                                    let mut d1 = base.clone();
                                    let mut d2 = base.clone();
                                    biweight_call(
                                        w,
                                        true,
                                        &mut d1[start..],
                                        &base[start..],
                                        stride,
                                        h,
                                        d,
                                        weightd,
                                        weights,
                                        offset,
                                    );
                                    biweight_call(
                                        w,
                                        false,
                                        &mut d2[start..],
                                        &base[start..],
                                        stride,
                                        h,
                                        d,
                                        weightd,
                                        weights,
                                        offset,
                                    );
                                    assert_eq!(
                                        d1, d2,
                                        "biweight w={w} h={h} pad={pad} start={start} kind={kind} \
                                         d={d} wd={weightd} ws={weights} off={offset}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// random fuzz over the full C shift domain and full i32 parameter domain
// ---------------------------------------------------------------------------

#[test]
fn weight_biweight_random_fuzz() {
    let mut state = 0xF00D_5EEDu32;
    for &w in &WIDTHS {
        for _ in 0..4096 {
            let h = (lcg_next(&mut state) % 20) as usize;
            let pad = (lcg_next(&mut state) % 18) as usize;
            let stride = w + pad;
            let start = (lcg_next(&mut state) % 4) as usize;
            let need = h.saturating_sub(1) * stride + w;
            let len = need + 16;
            let kind = lcg_next(&mut state) % 6;
            let mut base = vec![0u8; start + len];
            pattern_u8(&mut base[start..], kind);
            fill_u8(&mut base[start..], &mut state);
            // weight: full shift domain 0..=31, full i32 weights/offsets
            let d = lcg_next(&mut state) % 32;
            let weight = lcg_next(&mut state) as i32;
            let offset = lcg_next(&mut state) as i32;
            let mut b1 = base.clone();
            let mut b2 = base.clone();
            weight_call(w, true, &mut b1[start..], stride, h, d, weight, offset);
            weight_call(w, false, &mut b2[start..], stride, h, d, weight, offset);
            assert_eq!(
                b1, b2,
                "fuzz weight w={w} h={h} pad={pad} start={start} kind={kind} d={d} \
                 wt={weight} off={offset}"
            );
            // biweight: full shift domain 0..=30, full i32 weightd/weights
            let d = lcg_next(&mut state) % 31;
            let weightd = lcg_next(&mut state) as i32;
            let weights = lcg_next(&mut state) as i32;
            let offset = lcg_next(&mut state) as i32;
            let mut d1 = base.clone();
            let mut d2 = base.clone();
            biweight_call(
                w,
                true,
                &mut d1[start..],
                &base[start..],
                stride,
                h,
                d,
                weightd,
                weights,
                offset,
            );
            biweight_call(
                w,
                false,
                &mut d2[start..],
                &base[start..],
                stride,
                h,
                d,
                weightd,
                weights,
                offset,
            );
            assert_eq!(
                d1, d2,
                "fuzz biweight w={w} h={h} pad={pad} start={start} kind={kind} d={d} \
                 wd={weightd} ws={weights} off={offset}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// lane-position probes: one differing sample at every position
// ---------------------------------------------------------------------------

#[test]
fn weight_lane_position_probes() {
    for &w in &WIDTHS {
        for &h in &[1usize, 2, 3] {
            for &pad in &[0usize, 5] {
                let stride = w + pad;
                let need = (h - 1) * stride + w;
                let len = need + 16;
                for y in 0..h {
                    for x in 0..w {
                        let mut base = vec![0u8; len];
                        base[y * stride + x] = 0xFF;
                        let mut b1 = base.clone();
                        let mut b2 = base.clone();
                        weight_call(w, true, &mut b1, stride, h, 3, 5, 7);
                        weight_call(w, false, &mut b2, stride, h, 3, 5, 7);
                        assert_eq!(
                            b1, b2,
                            "weight probe w={w} h={h} pad={pad} y={y} x={x}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn biweight_lane_position_probes() {
    for &w in &WIDTHS {
        for &h in &[1usize, 2, 3] {
            for &pad in &[0usize, 5] {
                let stride = w + pad;
                let need = (h - 1) * stride + w;
                let len = need + 16;
                for y in 0..h {
                    for x in 0..w {
                        // plant in src only, then in dst only
                        for plant_dst in [false, true] {
                            let mut base = vec![0u8; len];
                            let mut src = vec![0u8; len];
                            if plant_dst {
                                base[y * stride + x] = 0xFF;
                            } else {
                                src[y * stride + x] = 0xFF;
                            }
                            let mut d1 = base.clone();
                            let mut d2 = base.clone();
                            biweight_call(w, true, &mut d1, &src, stride, h, 2, 3, 5, 7);
                            biweight_call(w, false, &mut d2, &src, stride, h, 2, 3, 5, 7);
                            assert_eq!(
                                d1, d2,
                                "biweight probe w={w} h={h} pad={pad} y={y} x={x} dst={plant_dst}"
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// canary bytes: exact C write set, nothing more
// ---------------------------------------------------------------------------

#[test]
fn weight_canaries() {
    const SENT: u8 = 0xC3;
    let mut state = 0xCA1107u32;
    for &w in &WIDTHS {
        for &h in &[1usize, 2, 3, 5] {
            for &pad in &[0usize, 1, 7] {
                let stride = w + pad;
                let body = (h - 1) * stride + w;
                for &start in &STARTS {
                    let len = body + 32;
                    let mut b1 = vec![SENT; start + len];
                    for y in 0..h {
                        let row = start + y * stride;
                        fill_u8(&mut b1[row..row + w], &mut state);
                    }
                    let mut b2 = b1.clone();
                    weight_call(w, true, &mut b1[start..], stride, h, 2, 3, 1);
                    weight_call(w, false, &mut b2[start..], stride, h, 2, 3, 1);
                    assert_eq!(b1, b2, "weight canary eq w={w} h={h} pad={pad} start={start}");
                    // head canary (unaligned start)
                    for &v in &b2[..start] {
                        assert_eq!(v, SENT, "weight head canary w={w} start={start}");
                    }
                    // inter-row gaps
                    for y in 0..h {
                        let row = y * stride;
                        for &v in &b2[start + row + w..start + row + stride] {
                            assert_eq!(v, SENT, "weight gap canary w={w} y={y} pad={pad}");
                        }
                    }
                    // tail
                    for &v in &b2[start + body..] {
                        assert_eq!(v, SENT, "weight tail canary w={w} h={h}");
                    }
                }
            }
        }
    }
}

#[test]
fn biweight_canaries() {
    const SENT: u8 = 0xC3;
    let mut state = 0xCA1108u32;
    for &w in &WIDTHS {
        for &h in &[1usize, 2, 3, 5] {
            for &pad in &[0usize, 1, 7] {
                let stride = w + pad;
                let body = (h - 1) * stride + w;
                for &start in &STARTS {
                    let len = body + 32;
                    let mut s1 = vec![SENT; start + len];
                    let mut d1 = vec![SENT; start + len];
                    for y in 0..h {
                        let row = start + y * stride;
                        fill_u8(&mut s1[row..row + w], &mut state);
                        fill_u8(&mut d1[row..row + w], &mut state);
                    }
                    let src_snapshot = s1.clone();
                    let mut d2 = d1.clone();
                    biweight_call(w, true, &mut d1[start..], &s1[start..], stride, h, 2, 3, 5, 7);
                    biweight_call(w, false, &mut d2[start..], &s1[start..], stride, h, 2, 3, 5, 7);
                    assert_eq!(d1, d2, "biweight canary eq w={w} h={h} pad={pad} start={start}");
                    // src is read-only
                    assert_eq!(s1, src_snapshot, "biweight src modified w={w}");
                    for &v in &d2[..start] {
                        assert_eq!(v, SENT, "biweight head canary w={w} start={start}");
                    }
                    for y in 0..h {
                        let row = y * stride;
                        for &v in &d2[start + row + w..start + row + stride] {
                            assert_eq!(v, SENT, "biweight gap canary w={w} y={y} pad={pad}");
                        }
                    }
                    for &v in &d2[start + body..] {
                        assert_eq!(v, SENT, "biweight tail canary w={w} h={h}");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// exhaustive small domains
// ---------------------------------------------------------------------------

#[test]
fn weight_exhaustive_256() {
    // All 256 byte values through the 2-pixel weight kernel for a grid of
    // (d, weight, offset); scalar vs dispatched must agree everywhere.
    for &w in &[2usize, 4, 8, 16] {
        for &d in &[0u32, 1, 2, 3, 7] {
            for &weight in &[1i32, -1, 3, -128, 127] {
                for &offset in &[0i32, 1, -1, -128, 127] {
                    for v in 0..=255u32 {
                        let mut a = [v as u8; 16];
                        let mut b = [v as u8; 16];
                        weight_call(w, true, &mut a, w, 1, d, weight, offset);
                        weight_call(w, false, &mut b, w, 1, d, weight, offset);
                        assert_eq!(
                            a, b,
                            "exhaustive weight w={w} d={d} wt={weight} off={offset} v={v}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn biweight_exhaustive_65536() {
    // All 65536 (src, dst) byte pairs through the 2-pixel biweight kernel
    // with d=0, weightd=weights=1, offset=0: out = (s + d + 1) >> 1.
    for &w in &[2usize, 4, 8, 16] {
        for s in 0..=255u32 {
            for d in 0..=255u32 {
                let mut src = [0u8; 16];
                let mut dst = [0u8; 16];
                for (i, v) in dst.iter_mut().enumerate() {
                    *v = (d + i as u32) as u8;
                }
                for (i, v) in src.iter_mut().enumerate() {
                    *v = (s + i as u32) as u8;
                }
                let mut a = dst;
                let mut b = dst;
                biweight_call(w, true, &mut a, &src, w, 1, 0, 1, 1, 0);
                biweight_call(w, false, &mut b, &src, w, 1, 0, 1, 1, 0);
                assert_eq!(a, b, "exhaustive biweight w={w} s={s} d={d}");
                // independent hand formula on the first pixel
                let expect = ((s + d + 1) >> 1) as u8;
                assert_eq!(a[0], expect, "biweight formula w={w} s={s} d={d}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// edge cases: zero stride, large heights
// ---------------------------------------------------------------------------

#[test]
fn weight_biweight_stride_zero() {
    // stride 0: every row aliases row 0; the C processes it `height` times
    // sequentially. Both kernels must do the same.
    let mut state = 0x5711D3u32;
    for &w in &WIDTHS {
        for &h in &[1usize, 2, 3, 5] {
            for _ in 0..8 {
                let d = lcg_next(&mut state) % 8;
                let weight = (lcg_next(&mut state) % 256) as i32 - 128;
                let offset = (lcg_next(&mut state) % 256) as i32 - 128;
                let mut base = vec![0u8; w + 8];
                fill_u8(&mut base, &mut state);
                let mut a = base.clone();
                let mut b = base.clone();
                weight_call(w, true, &mut a, 0, h, d, weight, offset);
                weight_call(w, false, &mut b, 0, h, d, weight, offset);
                assert_eq!(a, b, "stride0 weight w={w} h={h} d={d}");
                let wd = (lcg_next(&mut state) % 256) as i32 - 128;
                let ws = (lcg_next(&mut state) % 256) as i32 - 128;
                let mut a = base.clone();
                let mut b = base.clone();
                biweight_call(w, true, &mut a, &base, 0, h, d, wd, ws, offset);
                biweight_call(w, false, &mut b, &base, 0, h, d, wd, ws, offset);
                assert_eq!(a, b, "stride0 biweight w={w} h={h} d={d}");
            }
        }
    }
}

#[test]
fn weight_biweight_large_heights() {
    let mut state = 0xB167u32;
    for &w in &WIDTHS {
        for &h in &[31usize, 32, 33, 64, 65] {
            let stride = w + 3;
            let need = (h - 1) * stride + w;
            let len = need + 16;
            let mut base = vec![0u8; len];
            fill_u8(&mut base, &mut state);
            let mut a = base.clone();
            let mut b = base.clone();
            weight_call(w, true, &mut a, stride, h, 4, 7, -3);
            weight_call(w, false, &mut b, stride, h, 4, 7, -3);
            assert_eq!(a, b, "large weight w={w} h={h}");
            let mut a = base.clone();
            let mut b = base.clone();
            biweight_call(w, true, &mut a, &base, stride, h, 4, 7, -3, -3);
            biweight_call(w, false, &mut b, &base, stride, h, 4, 7, -3, -3);
            assert_eq!(a, b, "large biweight w={w} h={h}");
        }
    }
}

// ---------------------------------------------------------------------------
// known-answer vectors (hand-computed from the C reference)
// ---------------------------------------------------------------------------

#[test]
fn known_answer_vectors() {
    // weight: d=2, weight=3, offset=1 -> offset' = 4 + 2 = 6,
    // out = clip8((v*3 + 6) >> 2): v=0 -> 1, v=16 -> 13, v=240 -> 181.
    let mut block = [0u8; 16];
    for (i, v) in block.iter_mut().enumerate() {
        *v = (i * 16) as u8;
    }
    let mut ref_block = block;
    weight_h264_pixels16_scalar(&mut ref_block, 16, 1, 2, 3, 1);
    assert_eq!(ref_block[0], 1);
    assert_eq!(ref_block[1], 13);
    assert_eq!(ref_block[15], 181);
    let mut simd_block = block;
    weight_h264_pixels16(&mut simd_block, 16, 1, 2, 3, 1);
    assert_eq!(simd_block, ref_block);

    // weight: d=1, weight=1, offset=-1 -> offset' = -2 + 1 = -1,
    // out = clip8((v - 1) >> 1).
    let mut block = [0u8, 1, 2, 3, 4, 5, 254, 255];
    weight_h264_pixels8_scalar(&mut block, 8, 1, 1, 1, -1);
    assert_eq!(block, [0, 0, 0, 1, 1, 2, 126, 127]);

    // weight: d=3, weight=1, offset=-8 -> offset' = -64 + 4 = -60,
    // out = clip8((v - 60) >> 3): v=67 -> 0, v=68 -> 1.
    let mut block = [67u8, 68, 0, 0];
    weight_h264_pixels4_scalar(&mut block, 4, 1, 3, 1, -8);
    assert_eq!(block, [0, 1, 0, 0]);

    // weight: d=0 identity.
    let mut block = [7u8, 9];
    weight_h264_pixels2_scalar(&mut block, 2, 1, 0, 1, 0);
    assert_eq!(block, [7, 9]);

    // weight: wrapping d=0, weight=offset=i32::MAX, v=2:
    // 2*i32::MAX = -2 (wrap), -2 + i32::MAX = 0x7FFFFFFD -> clip 255.
    let mut block = [2u8, 2];
    weight_h264_pixels2_scalar(&mut block, 2, 1, 0, i32::MAX, i32::MAX);
    assert_eq!(block, [255, 255]);

    // biweight: d=0, weightd=weights=1, offset=0 -> offset' = 1,
    // out = (s + d + 1) >> 1 (rounded average).
    let mut dst = [100u8, 100, 0, 0, 255, 255, 1, 0];
    let src = [100u8, 101, 0, 1, 255, 255, 0, 0];
    biweight_h264_pixels8_scalar(&mut dst, &src, 8, 1, 0, 1, 1, 0);
    assert_eq!(dst, [100, 101, 0, 1, 255, 255, 1, 0]);

    // biweight: d=2, weightd=3, weights=5, offset=7 ->
    // offset' = ((7+1)|1) << 2 = 36, out = clip8((s*5 + d*3 + 36) >> 3).
    let mut dst = [0u8, 1, 255, 10];
    let src = [0u8, 1, 255, 20];
    biweight_h264_pixels4_scalar(&mut dst, &src, 4, 1, 2, 3, 5, 7);
    assert_eq!(dst, [4, 5, 255, 20]);

    // biweight: d=1, weightd=weights=1, offset=2 -> offset' = 3 << 1 = 6,
    // out = (s + d + 6) >> 2: s=d=0 -> 1; s=2,d=0 -> 2.
    let mut dst = [0u8, 0];
    let src = [0u8, 2];
    biweight_h264_pixels2_scalar(&mut dst, &src, 2, 1, 1, 1, 1, 2);
    assert_eq!(dst, [1, 2]);

    // biweight: wrapping d=0, weightd=weights=offset=i32::MAX, s=d=2:
    // 5*i32::MAX mod 2^32 = 0x7FFFFFFB -> clip 255.
    let mut dst = [2u8, 2];
    let src = [2u8, 2];
    biweight_h264_pixels2_scalar(&mut dst, &src, 2, 1, 0, i32::MAX, i32::MAX, i32::MAX);
    assert_eq!(dst, [255, 255]);
}

// ---------------------------------------------------------------------------
// CPU-flag forcing: every dispatched path must equal the scalar reference.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
struct FlagGuard {
    mask: i32,
}

#[cfg(target_arch = "x86_64")]
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.mask);
    }
}

/// One representative case of every kernel, scalar vs dispatched. Used by
/// the flag-forcing test.
#[cfg(target_arch = "x86_64")]
fn check_all_kernels(state: &mut u32, tag: &str) {
    for &w in &WIDTHS {
        let h = 3usize;
        let stride = w + 5;
        let len = (h - 1) * stride + w + 16;
        let mut base = vec![0u8; len];
        fill_u8(&mut base, state);
        let mut b1 = base.clone();
        let mut b2 = base.clone();
        weight_call(w, true, &mut b1, stride, h, 3, -7, 11);
        weight_call(w, false, &mut b2, stride, h, 3, -7, 11);
        assert_eq!(b1, b2, "{tag} weight w={w}");
        let mut d1 = base.clone();
        let mut d2 = base.clone();
        biweight_call(w, true, &mut d1, &base, stride, h, 3, -7, 9, 11);
        biweight_call(w, false, &mut d2, &base, stride, h, 3, -7, 9, 11);
        assert_eq!(d1, d2, "{tag} biweight w={w}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn dispatch_masks_match_scalar() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
        AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSE4, AV_CPU_FLAG_SSSE3,
    };
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap();
    let saved_mask = av_get_cpu_flags_mask();
    let guard = FlagGuard { mask: saved_mask };
    let mut state = 0xD15F4A7Cu32;
    let combos: [(i32, i32); 7] = [
        (-1, i32::MAX),                                          // natural
        (AV_CPU_FLAG_AVX2, i32::MAX),                            // force avx2 (cpuid still guards)
        (AV_CPU_FLAG_SSE2, i32::MAX),                            // sse2 only
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_SSE4, i32::MAX), // sse4.1
        (AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2, i32::MAX),         // avx2+sse2
        (AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSE2),                    // mask out everything else
        (-1, 0),                                                 // mask all off -> scalar
    ];
    for &(force, mask) in &combos {
        av_force_cpu_flags(force);
        av_set_cpu_flags_mask(mask);
        check_all_kernels(&mut state, &format!("force={force:#x} mask={mask:#x}"));
    }
    drop(guard);
}

/// Report whether the AVX2 dispatch path is what the tests above exercise on
/// this host (the scalar fallback is always tested too).
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_dispatch_status() {
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    eprintln!("rustmpeg-simd: h264weight AVX2 dispatch active = {avx2}");
    assert!(
        rustmpeg_simd::dispatch::has_sse2(),
        "SSE2 is the x86-64 baseline"
    );
}
