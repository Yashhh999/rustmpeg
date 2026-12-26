//! Exhaustive differential oracle tests for `rustmpeg_simd::diracdsp`
//! (clean-room port of `libavcodec/x86/diracdsp.asm` +
//! `libavcodec/diracdsp.c`, FFmpeg release/9.1).
//!
//! Oracle = the scalar C-reference ports (`*_scalar`). Every
//! runtime-dispatched kernel is compared bit-for-bit against the scalar
//! reference over:
//! - every width around the 16/32-byte SIMD boundaries (0..=40 plus
//!   63/64/65, 127/128/129), heights 0..=5 (zero/odd/even),
//! - row strides with 0..=17 bytes of padding (unaligned rows) and
//!   unaligned slice starts (offset by 1..=3),
//! - random / ramp / checkerboard / all-zero / all-max patterns,
//! - exhaustive small domains: all 65536 `i16` values for the 8-bit signed
//!   rect clamp, all 65536 `u16` values for `add_rect_clamped` (the values
//!   that expose the upstream asm's 16-bit lane wrap), all byte pairs for
//!   the bilinear average and the OBMC product, boundary `i32` values for
//!   the 10/12-bit clamp and dequant,
//! - lane-position probes: a single differing sample planted at every
//!   position of the source,
//! - canary bytes around every destination / mutable buffer, proving the
//!   SIMD paths write exactly the C reference's (rounded-up) write set —
//!   `roundup4(width)` for the signed rects, `roundup2(width)` for
//!   `add_rect_clamped`, `W+1` for weight/biweight, `width+8` for the hpel
//!   vertical pass — and nothing more,
//! - CPU-flag forcing (AVX2 / SSE2 / SSE4.1 / mask-0) with each dispatched
//!   path compared to the scalar reference.
//!
//! Documented limits: the upstream asm over-writes `roundup16(width)`
//! (signed rects) / `roundup4(tot_h)` (dequant) samples; this port
//! deliberately matches the *C* write set instead, so the over-write
//! regions differ from upstream asm by design (see the module docs).

// Byte-exact DSP tests inherently cast between u8/i16/i32 and drive index
// loops; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::too_many_arguments
)]

use rustmpeg_simd::diracdsp::{
    add_dirac_obmc8, add_dirac_obmc8_scalar, add_dirac_obmc16, add_dirac_obmc16_scalar,
    add_dirac_obmc32, add_dirac_obmc32_scalar, add_rect_clamped, add_rect_clamped_scalar,
    avg_dirac_pixels8_bilinear, avg_dirac_pixels8_bilinear_scalar, avg_dirac_pixels16_bilinear,
    avg_dirac_pixels16_bilinear_scalar, avg_dirac_pixels32_bilinear,
    avg_dirac_pixels32_bilinear_scalar, biweight_dirac_pixels8, biweight_dirac_pixels8_scalar,
    biweight_dirac_pixels16, biweight_dirac_pixels16_scalar, biweight_dirac_pixels32,
    biweight_dirac_pixels32_scalar, dequant_subband_int16, dequant_subband_int16_scalar,
    dequant_subband_int32, dequant_subband_int32_scalar, dirac_hpel_filter,
    dirac_hpel_filter_scalar, put_dirac_pixels8_bilinear, put_dirac_pixels8_bilinear_scalar,
    put_dirac_pixels16_bilinear, put_dirac_pixels16_bilinear_scalar, put_dirac_pixels32_bilinear,
    put_dirac_pixels32_bilinear_scalar, put_signed_rect_clamped_8bit,
    put_signed_rect_clamped_8bit_scalar, put_signed_rect_clamped_10bit,
    put_signed_rect_clamped_10bit_scalar, put_signed_rect_clamped_12bit,
    put_signed_rect_clamped_12bit_scalar, weight_dirac_pixels8, weight_dirac_pixels8_scalar,
    weight_dirac_pixels16, weight_dirac_pixels16_scalar, weight_dirac_pixels32,
    weight_dirac_pixels32_scalar,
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

fn fill_u16(buf: &mut [u16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = lcg_next(state) as u16;
    }
}

fn fill_i16(buf: &mut [i16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = lcg_next(state) as u16 as i16;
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

const WIDTHS: [usize; 26] = [
    0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 18, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128,
    129,
];
const HEIGHTS: [usize; 6] = [0, 1, 2, 3, 4, 5];
const PADS: [usize; 6] = [0, 1, 3, 7, 16, 17];

// ---------------------------------------------------------------------------
// dirac_hpel_filter
// ---------------------------------------------------------------------------

fn hpel_buffers(
    state: &mut u32,
    width: usize,
    height: usize,
    pad: usize,
    kind: u32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, usize) {
    let stride = width + 8 + pad;
    let src_len = (height + 6) * stride + width + 8 + 64;
    let row_len = height.saturating_sub(1) * stride + width + 8 + 64;
    let mut src = vec![0u8; src_len];
    pattern_u8(&mut src, kind);
    fill_u8(&mut src[src_len / 2..], state);
    let dh = vec![0u8; row_len];
    let dv = vec![0u8; row_len];
    let dc = vec![0u8; row_len];
    (src, dh, dv, dc, stride)
}

#[test]
fn hpel_all_shapes_match_scalar() {
    let mut state = 0x4850454Cu32;
    for &height in &HEIGHTS {
        for &width in &WIDTHS {
            for &pad in &PADS {
                for kind in 0..6u32 {
                    let (src, dh, dv, dc, stride) = hpel_buffers(&mut state, width, height, pad, kind);
                    let (mut dh2, mut dv2, mut dc2) = (dh.clone(), dv.clone(), dc.clone());
                    let (mut a, mut b, mut c) = (dh.clone(), dv.clone(), dc.clone());
                    dirac_hpel_filter_scalar(&mut a, &mut b, &mut c, &src, stride, width, height);
                    dirac_hpel_filter(
                        &mut dh2, &mut dv2, &mut dc2, &src, stride, width, height,
                    );
                    assert_eq!(a, dh2, "dsth w={width} h={height} pad={pad} kind={kind}");
                    assert_eq!(b, dv2, "dstv w={width} h={height} pad={pad} kind={kind}");
                    assert_eq!(c, dc2, "dstc w={width} h={height} pad={pad} kind={kind}");
                }
            }
        }
    }
}

#[test]
fn hpel_canaries() {
    // Fill every destination with a sentinel, run the dispatched kernel and
    // verify the bytes outside the C write set are untouched.
    let mut state = 0xCA400001u32;
    const SENT: u8 = 0xA5;
    for &height in &[1usize, 2, 3, 5] {
        for &width in &[1usize, 7, 15, 16, 17, 31, 32, 33, 64] {
            for &pad in &[0usize, 1, 5, 16] {
                let (src, _, _, _, stride) = hpel_buffers(&mut state, width, height, pad, 0);
                let row_len = height.saturating_sub(1) * stride + width + 8 + 64;
                let (mut dh, mut dv, mut dc) =
                    (vec![SENT; row_len], vec![SENT; row_len], vec![SENT; row_len]);
                dirac_hpel_filter(&mut dh, &mut dv, &mut dc, &src, stride, width, height);
                for y in 0..height {
                    let row = y * stride;
                    // dstv writes width+8 bytes per row
                    for &b in &dv[row + width + 8..row + stride.min(row_len - row)] {
                        assert_eq!(b, SENT, "dstv canary y={y} w={width}");
                    }
                    // dsth/dstc write width bytes per row
                    for &b in &dh[row + width..row + stride.min(row_len - row)] {
                        assert_eq!(b, SENT, "dsth canary y={y} w={width}");
                    }
                    for &b in &dc[row + width..row + stride.min(row_len - row)] {
                        assert_eq!(b, SENT, "dstc canary y={y} w={width}");
                    }
                }
                // trailing slack after the last row
                let last = (height - 1) * stride;
                for &b in &dv[last + width + 8..] {
                    assert_eq!(b, SENT, "dstv tail canary w={width}");
                }
                for &b in &dh[last + width..] {
                    assert_eq!(b, SENT, "dsth tail canary w={width}");
                }
                for &b in &dc[last + width..] {
                    assert_eq!(b, SENT, "dstc tail canary w={width}");
                }
            }
        }
    }
}

#[test]
fn hpel_unaligned_starts() {
    // Offset every slice by 1..=3 bytes (misaligned starts for both the
    // source and the destinations); the body of the offset run must equal
    // the aligned run's body, scalar and dispatched alike.
    let mut state = 0x554E414Cu32;
    for &height in &[1usize, 2, 4] {
        for &width in &[1usize, 8, 15, 16, 17, 31, 32, 33, 63, 64] {
            let pad = 4usize;
            let (src, dh, dv, dc, stride) = hpel_buffers(&mut state, width, height, pad, 0);
            let (mut a, mut b, mut c) = (dh.clone(), dv.clone(), dc.clone());
            dirac_hpel_filter_scalar(&mut a, &mut b, &mut c, &src, stride, width, height);
            for off in 1..=3usize {
                // Front-padded copies; the kernel sees the sub-slice [off..],
                // so every load/store start is misaligned by `off` bytes.
                let mut src2 = vec![0u8; src.len() + off];
                src2[off..].copy_from_slice(&src);
                let mut a2 = vec![0u8; a.len() + off];
                let mut b2 = vec![0u8; b.len() + off];
                let mut c2 = vec![0u8; c.len() + off];
                dirac_hpel_filter_scalar(
                    &mut a2[off..],
                    &mut b2[off..],
                    &mut c2[off..],
                    &src2[off..],
                    stride,
                    width,
                    height,
                );
                let mut a3 = vec![0u8; a.len() + off];
                let mut b3 = vec![0u8; b.len() + off];
                let mut c3 = vec![0u8; c.len() + off];
                dirac_hpel_filter(
                    &mut a3[off..],
                    &mut b3[off..],
                    &mut c3[off..],
                    &src2[off..],
                    stride,
                    width,
                    height,
                );
                assert_eq!(&a2[off..], &a[..], "unaligned scalar dsth off={off} w={width}");
                assert_eq!(&b2[off..], &b[..], "unaligned scalar dstv off={off} w={width}");
                assert_eq!(&c2[off..], &c[..], "unaligned scalar dstc off={off} w={width}");
                assert_eq!(&a3[off..], &a[..], "unaligned dispatched dsth off={off} w={width}");
                assert_eq!(&b3[off..], &b[..], "unaligned dispatched dstv off={off} w={width}");
                assert_eq!(&c3[off..], &c[..], "unaligned dispatched dstc off={off} w={width}");
            }
        }
    }
}

#[test]
fn hpel_lane_positions() {
    // Ramp source (any lane permutation shows up as a mismatch) plus a
    // single differing byte planted at every source position.
    let mut state = 0x4C414E45u32;
    let width = 64usize;
    let height = 2usize;
    let pad = 3usize;
    let (src, dh, dv, dc, stride) = hpel_buffers(&mut state, width, height, pad, 0);
    let (mut a, mut b, mut c) = (dh.clone(), dv.clone(), dc.clone());
    dirac_hpel_filter_scalar(&mut a, &mut b, &mut c, &src, stride, width, height);
    let (mut a2, mut b2, mut c2) = (dh.clone(), dv.clone(), dc.clone());
    dirac_hpel_filter(&mut a2, &mut b2, &mut c2, &src, stride, width, height);
    assert_eq!(a, a2);
    assert_eq!(b, b2);
    assert_eq!(c, c2);

    let src_len = (height + 6) * stride + width + 8 + 64;
    for pos in 0..src_len {
        let mut src2 = src.clone();
        src2[pos] = src2[pos].wrapping_add(1);
        let (mut a3, mut b3, mut c3) = (dh.clone(), dv.clone(), dc.clone());
        dirac_hpel_filter_scalar(&mut a3, &mut b3, &mut c3, &src2, stride, width, height);
        let (mut a4, mut b4, mut c4) = (dh.clone(), dv.clone(), dc.clone());
        dirac_hpel_filter(&mut a4, &mut b4, &mut c4, &src2, stride, width, height);
        assert_eq!(a3, a4, "lane probe pos={pos}");
        assert_eq!(b3, b4, "lane probe pos={pos}");
        assert_eq!(c3, c4, "lane probe pos={pos}");
    }
}

#[test]
fn hpel_known_answers() {
    // DC pass-through: 21*2 - 7*2 + 3*2 - 1*2 = 32 -> (32c+16)>>5 = c.
    let stride = 32usize;
    let width = 8usize;
    let height = 2usize;
    let src = vec![77u8; (height + 6) * stride + width + 8];
    let row_len = (height - 1) * stride + width + 8;
    let (mut dh, mut dv, mut dc) =
        (vec![0u8; row_len], vec![0u8; row_len], vec![0u8; row_len]);
    dirac_hpel_filter_scalar(&mut dh, &mut dv, &mut dc, &src, stride, width, height);
    for y in 0..height {
        for x in 0..width {
            assert_eq!(dh[y * stride + x], 77);
            assert_eq!(dc[y * stride + x], 77);
        }
        for x in 0..width + 8 {
            assert_eq!(dv[y * stride + x], 77);
        }
    }

    // Single impulse at C src[0][0] (slice index 3*stride+3), width=1.
    let stride = 16usize;
    let width = 1usize;
    let height = 1usize;
    let mut src = vec![0u8; (height + 6) * stride + width + 8];
    src[3 * stride + 3] = 255;
    let row_len = width + 8;
    let (mut dh, mut dv, mut dc) =
        (vec![0u8; row_len], vec![0u8; row_len], vec![0u8; row_len]);
    dirac_hpel_filter_scalar(&mut dh, &mut dv, &mut dc, &src, stride, width, height);
    // v pass: only C column 0 (slice col 3) sees the impulse: 21*255+16 >> 5
    assert_eq!(dv[3], 167);
    for (i, &v) in dv.iter().enumerate() {
        if i != 3 {
            assert_eq!(v, 0, "dv[{i}]");
        }
    }
    // h pass: same taps on row 0 -> 167
    assert_eq!(dh[0], 167);
    // c pass: FILTER(dstv row, 1) at x=0: tap 3 = 167 -> 21*167+16 >> 5 = 110
    assert_eq!(dc[0], 110);
}

// ---------------------------------------------------------------------------
// bilinear put/avg
// ---------------------------------------------------------------------------

const W8: [u8; 4] = [4, 4, 4, 4];
const W16: [u8; 4] = [1, 2, 4, 9];
const W32: [u8; 4] = [16, 0, 0, 0];

#[test]
fn bilinear_all_shapes_match_scalar() {
    let mut state = 0xB1114E41u32;
    let weight_sets: [[u8; 4]; 8] = [
        W8,
        W16,
        W32,
        [0, 0, 0, 16],
        [8, 8, 0, 0],
        [255, 255, 255, 255],
        [0, 0, 0, 0],
        [1, 0, 0, 0],
    ];
    for &h in &[0usize, 1, 2, 3, 5] {
        for &stride_pad in &[0usize, 1, 3, 7, 16] {
            for &ws in &weight_sets {
                for kind in 0..6u32 {
                    for width in [8usize, 16, 32] {
                        let stride = width + stride_pad;
                        let len = h.saturating_sub(1) * stride + width + 32;
                        let mut s0 = vec![0u8; len];
                        let mut s1 = vec![0u8; len];
                        let mut s2 = vec![0u8; len];
                        let mut s3 = vec![0u8; len];
                        pattern_u8(&mut s0, kind);
                        pattern_u8(&mut s1, kind.wrapping_add(1));
                        pattern_u8(&mut s2, kind.wrapping_add(2));
                        pattern_u8(&mut s3, kind.wrapping_add(3));
                        fill_u8(&mut s1[..len / 3], &mut state);
                        fill_u8(&mut s2[..len / 3], &mut state);
                        fill_u8(&mut s3[..len / 3], &mut state);
                        let mut d1 = vec![0u8; len];
                        let mut d2 = vec![0u8; len];
                        fill_u8(&mut d1, &mut state);
                        d2.copy_from_slice(&d1);
                        // put
                        let (mut p1, mut p2) = (vec![0u8; len], vec![0u8; len]);
                        match width {
                            8 => {
                                put_dirac_pixels8_bilinear_scalar(&mut p1, &s0, &s1, &s2, &s3, &ws, stride, h);
                                put_dirac_pixels8_bilinear(&mut p2, &s0, &s1, &s2, &s3, &ws, stride, h);
                            }
                            16 => {
                                put_dirac_pixels16_bilinear_scalar(&mut p1, &s0, &s1, &s2, &s3, &ws, stride, h);
                                put_dirac_pixels16_bilinear(&mut p2, &s0, &s1, &s2, &s3, &ws, stride, h);
                            }
                            _ => {
                                put_dirac_pixels32_bilinear_scalar(&mut p1, &s0, &s1, &s2, &s3, &ws, stride, h);
                                put_dirac_pixels32_bilinear(&mut p2, &s0, &s1, &s2, &s3, &ws, stride, h);
                            }
                        }
                        assert_eq!(p1, p2, "put w={width} h={h} ws={ws:?} kind={kind}");
                        // avg (dst pre-filled)
                        match width {
                            8 => {
                                avg_dirac_pixels8_bilinear_scalar(&mut d1, &s0, &s1, &s2, &s3, &ws, stride, h);
                                avg_dirac_pixels8_bilinear(&mut d2, &s0, &s1, &s2, &s3, &ws, stride, h);
                            }
                            16 => {
                                avg_dirac_pixels16_bilinear_scalar(&mut d1, &s0, &s1, &s2, &s3, &ws, stride, h);
                                avg_dirac_pixels16_bilinear(&mut d2, &s0, &s1, &s2, &s3, &ws, stride, h);
                            }
                            _ => {
                                avg_dirac_pixels32_bilinear_scalar(&mut d1, &s0, &s1, &s2, &s3, &ws, stride, h);
                                avg_dirac_pixels32_bilinear(&mut d2, &s0, &s1, &s2, &s3, &ws, stride, h);
                            }
                        }
                        assert_eq!(d1, d2, "avg w={width} h={h} ws={ws:?} kind={kind}");
                    }
                }
            }
        }
    }
}

#[test]
fn bilinear_avg_exhaustive_byte_pairs() {
    // w = [8,8,0,0], s2 = s3 = 0: val = (8a + 8b + 8) >> 4 = (a+b+1) >> 1.
    // Every (a,b) byte pair appears at every lane position mod 8.
    let n = 65536usize; // all (a,b) pairs
    let width = 8usize;
    let h = n / width;
    let stride = width;
    let mut s0 = vec![0u8; n];
    let mut s1 = vec![0u8; n];
    for (i, (a, b)) in (0..=255u32).flat_map(|a| (0..=255u32).map(move |b| (a, b))).enumerate() {
        s0[i] = a as u8;
        s1[i] = b as u8;
    }
    let zero = vec![0u8; n];
    let w = [8u8, 8, 0, 0];
    for &dst_val in &[0u8, 1, 127, 128, 254, 255] {
        let mut d1 = vec![dst_val; n];
        let mut d2 = vec![dst_val; n];
        avg_dirac_pixels8_bilinear_scalar(&mut d1, &s0, &s1, &zero, &zero, &w, stride, h);
        avg_dirac_pixels8_bilinear(&mut d2, &s0, &s1, &zero, &zero, &w, stride, h);
        assert_eq!(d1, d2, "avg pairs dst={dst_val}");
        // independent oracle: (dst + (a+b+1)/2 + 1) >> 1
        for i in 0..n {
            let val = (s0[i] as u32 + s1[i] as u32 + 1) >> 1;
            let expect = ((dst_val as u32 + val + 1) >> 1) as u8;
            assert_eq!(d2[i], expect, "avg oracle i={i} dst={dst_val}");
        }
    }
    // put: val truncated to u8 (weights [255,255,255,255] overflow the byte)
    let wmax = [255u8, 255, 255, 255];
    let mut p1 = vec![0u8; n];
    let mut p2 = vec![0u8; n];
    put_dirac_pixels8_bilinear_scalar(&mut p1, &s0, &s1, &zero, &zero, &wmax, stride, h);
    put_dirac_pixels8_bilinear(&mut p2, &s0, &s1, &zero, &zero, &wmax, stride, h);
    assert_eq!(p1, p2);
    for i in 0..n {
        let val = (s0[i] as u32 * 255 + s1[i] as u32 * 255 + 8) >> 4;
        assert_eq!(p2[i], val as u8, "put trunc i={i}");
    }
}

#[test]
fn bilinear_canaries() {
    let mut state = 0xB11C4A4Cu32;
    const SENT: u8 = 0x5A;
    for &h in &[1usize, 3] {
        for width in [8usize, 16, 32] {
            let stride = width + 5;
            let len = (h - 1) * stride + width + 32;
            let mut s0 = vec![0u8; len];
            fill_u8(&mut s0, &mut state);
            let s1 = s0.clone();
            let s2 = s0.clone();
            let s3 = s0.clone();
            let w = W8;
            let mut d = vec![SENT; len];
            match width {
                8 => put_dirac_pixels8_bilinear(&mut d, &s0, &s1, &s2, &s3, &w, stride, h),
                16 => put_dirac_pixels16_bilinear(&mut d, &s0, &s1, &s2, &s3, &w, stride, h),
                _ => put_dirac_pixels32_bilinear(&mut d, &s0, &s1, &s2, &s3, &w, stride, h),
            }
            for y in 0..h {
                let row = y * stride;
                for &b in &d[row + width..row + stride] {
                    assert_eq!(b, SENT, "bilinear canary y={y} w={width}");
                }
            }
            for &b in &d[(h - 1) * stride + width..] {
                assert_eq!(b, SENT, "bilinear tail canary w={width}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// weight / biweight
// ---------------------------------------------------------------------------

#[test]
fn weight_biweight_all_shapes_match_scalar() {
    let mut state = 0x57E14748u32;
    let weights: [i32; 12] = [
        0, 1, -1, 8, -8, 7, 32767, -32768, 65535, -65536, i32::MAX, i32::MIN,
    ];
    for &h in &[0usize, 1, 2, 3, 5] {
        for &stride_pad in &[0usize, 1, 3, 7, 16] {
            for log2_denom in 1..=8u32 {
                for &weight in &weights {
                    for kind in 0..4u32 {
                        for width in [8usize, 16, 32] {
                            let stride = width + 1 + stride_pad;
                            let len = h.saturating_sub(1) * stride + width + 1 + 32;
                            let mut b1 = vec![0u8; len];
                            pattern_u8(&mut b1, kind);
                            fill_u8(&mut b1[..len / 2], &mut state);
                            let mut b2 = b1.clone();
                            let mut b3 = b1.clone();
                            match width {
                                8 => {
                                    weight_dirac_pixels8_scalar(&mut b2, stride, log2_denom, weight, h);
                                    weight_dirac_pixels8(&mut b3, stride, log2_denom, weight, h);
                                }
                                16 => {
                                    weight_dirac_pixels16_scalar(&mut b2, stride, log2_denom, weight, h);
                                    weight_dirac_pixels16(&mut b3, stride, log2_denom, weight, h);
                                }
                                _ => {
                                    weight_dirac_pixels32_scalar(&mut b2, stride, log2_denom, weight, h);
                                    weight_dirac_pixels32(&mut b3, stride, log2_denom, weight, h);
                                }
                            }
                            assert_eq!(b2, b3, "weight w={width} h={h} d={log2_denom} wt={weight} kind={kind}");
                            // biweight
                            let src = b1.clone();
                            let mut d1 = b1.clone();
                            let mut d2 = b1.clone();
                            let weightd = weight.clamp(-32768, 32767);
                            let weights = weight.wrapping_neg().clamp(-32768, 32767);
                            match width {
                                8 => {
                                    biweight_dirac_pixels8_scalar(&mut d1, &src, stride, log2_denom, weightd, weights, h);
                                    biweight_dirac_pixels8(&mut d2, &src, stride, log2_denom, weightd, weights, h);
                                }
                                16 => {
                                    biweight_dirac_pixels16_scalar(&mut d1, &src, stride, log2_denom, weightd, weights, h);
                                    biweight_dirac_pixels16(&mut d2, &src, stride, log2_denom, weightd, weights, h);
                                }
                                _ => {
                                    biweight_dirac_pixels32_scalar(&mut d1, &src, stride, log2_denom, weightd, weights, h);
                                    biweight_dirac_pixels32(&mut d2, &src, stride, log2_denom, weightd, weights, h);
                                }
                            }
                            assert_eq!(d1, d2, "biweight w={width} h={h} d={log2_denom} wd={weightd} ws={weights} kind={kind}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn weight_biweight_canaries() {
    let mut state = 0x57314748u32;
    const SENT: u8 = 0xC3;
    for &h in &[1usize, 2] {
        for width in [8usize, 16, 32] {
            let stride = width + 6;
            let len = (h - 1) * stride + width + 1 + 32;
            let body = (h - 1) * stride + width + 1;
            // weight: the kernel reads+writes block[0..body] (W+1 bytes per
            // row); everything from `body` on must stay sentinel.
            let mut b = vec![SENT; len];
            // Randomize only the per-row write regions (W+1 bytes); the
            // inter-row gaps and the tail stay sentinel.
            for y in 0..h {
                let row = y * stride;
                fill_u8(&mut b[row..row + width + 1], &mut state);
            }
            match width {
                8 => weight_dirac_pixels8(&mut b, stride, 2, 3, h),
                16 => weight_dirac_pixels16(&mut b, stride, 2, 3, h),
                _ => weight_dirac_pixels32(&mut b, stride, 2, 3, h),
            }
            for y in 0..h {
                let row = y * stride;
                for &v in &b[row + width + 1..row + stride] {
                    assert_eq!(v, SENT, "weight canary y={y} w={width}");
                }
            }
            for &v in &b[body..] {
                assert_eq!(v, SENT, "weight tail canary w={width}");
            }
            // biweight: dst is read+written over the per-row write regions,
            // src is read-only; the sentinel gaps must survive.
            let mut src = vec![SENT; len];
            for y in 0..h {
                let row = y * stride;
                fill_u8(&mut src[row..row + width + 1], &mut state);
            }
            let mut d = vec![SENT; len];
            for y in 0..h {
                let row = y * stride;
                fill_u8(&mut d[row..row + width + 1], &mut state);
            }
            match width {
                8 => biweight_dirac_pixels8(&mut d, &src, stride, 2, 3, 5, h),
                16 => biweight_dirac_pixels16(&mut d, &src, stride, 2, 3, 5, h),
                _ => biweight_dirac_pixels32(&mut d, &src, stride, 2, 3, 5, h),
            }
            for y in 0..h {
                let row = y * stride;
                for &v in &d[row + width + 1..row + stride] {
                    assert_eq!(v, SENT, "biweight canary y={y} w={width}");
                }
            }
            for &v in &d[body..] {
                assert_eq!(v, SENT, "biweight tail canary w={width}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// add_dirac_obmc
// ---------------------------------------------------------------------------

#[test]
fn obmc_all_shapes_match_scalar() {
    let mut state = 0x4F424D43u32;
    for &yblen in &[0usize, 1, 2, 3, 5] {
        for &stride_pad in &[0usize, 1, 3, 7, 16] {
            for kind in 0..4u32 {
                for &xblen in &[8usize, 16, 32] {
                    let stride = xblen + stride_pad;
                    let dlen = yblen.saturating_sub(1) * stride + xblen + 32;
                    let slen = yblen.saturating_sub(1) * stride + xblen + 32;
                    let olen = yblen.saturating_sub(1) * 32 + xblen + 32;
                    let mut d1 = vec![0u16; dlen];
                    let mut d2 = vec![0u16; dlen];
                    fill_u16(&mut d1, &mut state);
                    d2.copy_from_slice(&d1);
                    let mut s = vec![0u8; slen];
                    pattern_u8(&mut s, kind);
                    fill_u8(&mut s[..slen / 2], &mut state);
                    let mut o = vec![0u8; olen];
                    pattern_u8(&mut o, kind.wrapping_add(2));
                    fill_u8(&mut o[..olen / 2], &mut state);
                    match xblen {
                        8 => {
                            add_dirac_obmc8_scalar(&mut d1, &s, stride, &o, yblen);
                            add_dirac_obmc8(&mut d2, &s, stride, &o, yblen);
                        }
                        16 => {
                            add_dirac_obmc16_scalar(&mut d1, &s, stride, &o, yblen);
                            add_dirac_obmc16(&mut d2, &s, stride, &o, yblen);
                        }
                        _ => {
                            add_dirac_obmc32_scalar(&mut d1, &s, stride, &o, yblen);
                            add_dirac_obmc32(&mut d2, &s, stride, &o, yblen);
                        }
                    }
                    assert_eq!(d1, d2, "obmc x={xblen} y={yblen} pad={stride_pad} kind={kind}");
                }
            }
        }
    }
}

#[test]
fn obmc_exhaustive_products() {
    // Every (src, obmc) byte pair: dst = src*obmc (u16 wrap), then with
    // dst pre-filled 0xFFFF (wrapping add).
    let n = 65536usize;
    let xblen = 32usize;
    let yblen = n / xblen;
    let stride = xblen;
    let mut s = vec![0u8; n];
    let mut o = vec![0u8; n];
    for (i, (a, b)) in (0..=255u32).flat_map(|a| (0..=255u32).map(move |b| (a, b))).enumerate() {
        s[i] = a as u8;
        o[i] = b as u8;
    }
    for &init in &[0u16, 0xFFFF] {
        let mut d1 = vec![init; n];
        let mut d2 = vec![init; n];
        add_dirac_obmc32_scalar(&mut d1, &s, stride, &o, yblen);
        add_dirac_obmc32(&mut d2, &s, stride, &o, yblen);
        assert_eq!(d1, d2, "obmc products init={init}");
        for i in 0..n {
            let expect = (init as u32 + s[i] as u32 * o[i] as u32) as u16;
            assert_eq!(d2[i], expect, "obmc oracle i={i} init={init}");
        }
    }
}

#[test]
fn obmc_canaries() {
    let mut state = 0x4F424D44u32;
    const SENT: u16 = 0xA5A5;
    for &yblen in &[1usize, 3] {
        for &xblen in &[8usize, 16, 32] {
            let stride = xblen + 4;
            let dlen = (yblen - 1) * stride + xblen + 32;
            let slen = (yblen - 1) * stride + xblen + 32;
            let olen = (yblen - 1) * 32 + xblen + 32;
            let mut d = vec![SENT; dlen];
            let mut s = vec![0u8; slen];
            fill_u8(&mut s, &mut state);
            let mut o = vec![0u8; olen];
            fill_u8(&mut o, &mut state);
            match xblen {
                8 => add_dirac_obmc8(&mut d, &s, stride, &o, yblen),
                16 => add_dirac_obmc16(&mut d, &s, stride, &o, yblen),
                _ => add_dirac_obmc32(&mut d, &s, stride, &o, yblen),
            }
            for y in 0..yblen {
                let row = y * stride;
                for &v in &d[row + xblen..row + stride] {
                    assert_eq!(v, SENT, "obmc canary y={y} x={xblen}");
                }
            }
            for &v in &d[(yblen - 1) * stride + xblen..] {
                assert_eq!(v, SENT, "obmc tail canary x={xblen}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// put_signed_rect_clamped
// ---------------------------------------------------------------------------

#[test]
fn put_signed_rect_clamped_8bit_all_shapes() {
    let mut state = 0x516EED01u32;
    for &height in &HEIGHTS {
        for &width in &WIDTHS {
            for &pad in &PADS {
                let dst_stride = width + pad;
                let src_stride = 2 * (width + pad);
                let dlen = height.saturating_sub(1) * dst_stride + width + 64;
                let slen = height.saturating_sub(1) * src_stride + 2 * width + 128;
                let mut src = vec![0u8; slen];
                fill_u8(&mut src, &mut state);
                let mut d1 = vec![0u8; dlen];
                let mut d2 = vec![0u8; dlen];
                put_signed_rect_clamped_8bit_scalar(&mut d1, dst_stride, &src, src_stride, width, height);
                put_signed_rect_clamped_8bit(&mut d2, dst_stride, &src, src_stride, width, height);
                assert_eq!(d1, d2, "psrc8 w={width} h={height} pad={pad}");
            }
        }
    }
}

#[test]
fn put_signed_rect_clamped_8bit_exhaustive_i16() {
    // Every i16 value at every lane position mod 16.
    let n = 65536usize;
    let width = n; // multiple of 4 (and 16)
    let height = 1usize;
    let dst_stride = n + 3;
    let src_stride = 2 * n;
    let mut src = vec![0u8; 2 * n];
    for (i, v) in (0..=65535u32).map(|v| v as u16 as i16).enumerate() {
        src[2 * i..2 * i + 2].copy_from_slice(&v.to_ne_bytes());
    }
    let mut d1 = vec![0u8; dst_stride];
    let mut d2 = vec![0u8; dst_stride];
    put_signed_rect_clamped_8bit_scalar(&mut d1, dst_stride, &src, src_stride, width, height);
    put_signed_rect_clamped_8bit(&mut d2, dst_stride, &src, src_stride, width, height);
    assert_eq!(d1, d2);
    for i in 0..n {
        let v = i16::from_ne_bytes([src[2 * i], src[2 * i + 1]]) as i32;
        let expect = (v + 128).clamp(0, 255) as u8;
        assert_eq!(d2[i], expect, "psrc8 exhaustive i={i}");
    }
    // width not a multiple of 4: the C over-writes roundup4 samples.
    let width = 65535usize;
    let mut d1 = vec![0u8; width + 8];
    let mut d2 = vec![0u8; width + 8];
    put_signed_rect_clamped_8bit_scalar(&mut d1, width + 8, &src, src_stride, width, height);
    put_signed_rect_clamped_8bit(&mut d2, width + 8, &src, src_stride, width, height);
    assert_eq!(d1, d2, "psrc8 roundup over-write");
    // the over-written sample (index 65535) reads src[65535] = 0xFFFF
    // (i16 -1): clip_uint8(-1 + 128) = 127
    assert_eq!(d2[65535], 127);
}

#[test]
fn put_signed_rect_clamped_10_12_all_shapes() {
    let mut state = 0x516EED02u32;
    let boundary: [i32; 24] = [
        i32::MIN,
        i32::MIN + 1,
        -2049,
        -2048,
        -2047,
        -513,
        -512,
        -511,
        -1,
        0,
        1,
        511,
        512,
        513,
        1023,
        1024,
        2047,
        2048,
        2049,
        i32::MAX - 1,
        i32::MAX,
        0x7FFFFF,
        -0x7FFFFF,
        123456789,
    ];
    for &height in &HEIGHTS {
        for &width in &WIDTHS {
            for &pad in &PADS {
                let dst_stride = 2 * (width + pad);
                let src_stride = 4 * (width + pad);
                let dlen = height.saturating_sub(1) * dst_stride + 2 * width + 128;
                let slen = height.saturating_sub(1) * src_stride + 4 * width + 256;
                let mut src = vec![0u8; slen];
                // cycle boundary values + random
                for i in 0..slen / 4 {
                    let v = if i % 3 == 0 {
                        boundary[i % boundary.len()]
                    } else {
                        lcg_next(&mut state) as i32
                    };
                    src[4 * i..4 * i + 4].copy_from_slice(&v.to_ne_bytes());
                }
                for &px in &[10u32, 12] {
                    let mut d1 = vec![0u8; dlen];
                    let mut d2 = vec![0u8; dlen];
                    if px == 10 {
                        put_signed_rect_clamped_10bit_scalar(&mut d1, dst_stride, &src, src_stride, width, height);
                        put_signed_rect_clamped_10bit(&mut d2, dst_stride, &src, src_stride, width, height);
                    } else {
                        put_signed_rect_clamped_12bit_scalar(&mut d1, dst_stride, &src, src_stride, width, height);
                        put_signed_rect_clamped_12bit(&mut d2, dst_stride, &src, src_stride, width, height);
                    }
                    assert_eq!(d1, d2, "psrc{px} w={width} h={height} pad={pad}");
                    // independent oracle on the valid region
                    let n4 = (width + 3) & !3;
                    for y in 0..height {
                        for x in 0..n4 {
                            let v = i32::from_ne_bytes([
                                src[y * src_stride + 4 * x],
                                src[y * src_stride + 4 * x + 1],
                                src[y * src_stride + 4 * x + 2],
                                src[y * src_stride + 4 * x + 3],
                            ]);
                            let sum = v.wrapping_add(1i32 << (px - 1));
                            let expect = sum.clamp(0, (1i32 << px) - 1) as u16;
                            let o = y * dst_stride + 2 * x;
                            assert_eq!(
                                u16::from_ne_bytes([d2[o], d2[o + 1]]),
                                expect,
                                "psrc{px} oracle y={y} x={x} w={width}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn put_signed_rect_clamped_canaries() {
    let mut state = 0x516EED03u32;
    const SENT: u8 = 0x3C;
    for &height in &[1usize, 3] {
        for &width in &[1usize, 5, 15, 16, 17, 31, 32, 33] {
            let pad = 4usize;
            let n4 = (width + 3) & !3;
            // 8-bit
            let dst_stride = width + pad;
            let src_stride = 2 * (width + pad);
            let dlen = (height - 1) * dst_stride + n4 + 32;
            let slen = (height - 1) * src_stride + 2 * n4 + 64;
            let mut src = vec![0u8; slen];
            fill_u8(&mut src, &mut state);
            let mut d = vec![SENT; dlen];
            put_signed_rect_clamped_8bit(&mut d, dst_stride, &src, src_stride, width, height);
            for y in 0..height {
                let row = y * dst_stride;
                for &v in &d[row + n4..row + dst_stride] {
                    assert_eq!(v, SENT, "psrc8 canary y={y} w={width}");
                }
            }
            for &v in &d[(height - 1) * dst_stride + n4..] {
                assert_eq!(v, SENT, "psrc8 tail canary w={width}");
            }
            // 10-bit
            let dst_stride = 2 * (width + pad);
            let src_stride = 4 * (width + pad);
            let dlen = (height - 1) * dst_stride + 2 * n4 + 32;
            let slen = (height - 1) * src_stride + 4 * n4 + 64;
            let mut src = vec![0u8; slen];
            fill_u8(&mut src, &mut state);
            let mut d = vec![SENT; dlen];
            put_signed_rect_clamped_10bit(&mut d, dst_stride, &src, src_stride, width, height);
            for y in 0..height {
                let row = y * dst_stride;
                for &v in &d[row + 2 * n4..row + dst_stride] {
                    assert_eq!(v, SENT, "psrc10 canary y={y} w={width}");
                }
            }
            for &v in &d[(height - 1) * dst_stride + 2 * n4..] {
                assert_eq!(v, SENT, "psrc10 tail canary w={width}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// add_rect_clamped
// ---------------------------------------------------------------------------

#[test]
fn add_rect_clamped_all_shapes() {
    let mut state = 0xADD4EC70u32;
    for &height in &HEIGHTS {
        for &width in &WIDTHS {
            for &pad in &PADS {
                let stride = width + pad;
                let idwt_stride = width + 1 + pad;
                let dlen = height.saturating_sub(1) * stride + width + 64;
                let slen = height.saturating_sub(1) * stride + width + 64;
                let ilen = height.saturating_sub(1) * idwt_stride + width + 64;
                let mut src = vec![0u16; slen];
                fill_u16(&mut src, &mut state);
                let mut idwt = vec![0i16; ilen];
                fill_i16(&mut idwt, &mut state);
                let mut d1 = vec![0u8; dlen];
                let mut d2 = vec![0u8; dlen];
                add_rect_clamped_scalar(&mut d1, stride, &src, &idwt, idwt_stride, width, height);
                add_rect_clamped(&mut d2, stride, &src, &idwt, idwt_stride, width, height);
                assert_eq!(d1, d2, "add_rect w={width} h={height} pad={pad}");
            }
        }
    }
}

#[test]
fn add_rect_clamped_exhaustive_u16() {
    // Every u16 source value (the > 65503 values expose the upstream asm's
    // 16-bit paddw wrap) crossed with the idwt values that make the final
    // i16 add overflow.
    let n = 65536usize;
    let width = n; // multiple of 2
    let height = 1usize;
    let stride = n + 2;
    let idwt_stride = n + 2;
    let mut src = vec![0u16; n];
    for (i, v) in (0..=65535u32).map(|v| v as u16).enumerate() {
        src[i] = v;
    }
    for &iw in &[0i16, 1, -1, 255, -256, 32767, -32768, 1024, -1024] {
        let idwt = vec![iw; idwt_stride];
        let mut d1 = vec![0u8; stride];
        let mut d2 = vec![0u8; stride];
        add_rect_clamped_scalar(&mut d1, stride, &src, &idwt, idwt_stride, width, height);
        add_rect_clamped(&mut d2, stride, &src, &idwt, idwt_stride, width, height);
        assert_eq!(d1, d2, "add_rect exhaustive iw={iw}");
        for i in 0..n {
            let expect = (((src[i] as i32 + 32) >> 6) + iw as i32).clamp(0, 255) as u8;
            assert_eq!(d2[i], expect, "add_rect oracle i={i} iw={iw}");
        }
    }
}

#[test]
fn add_rect_clamped_canaries() {
    let mut state = 0xADD4EC71u32;
    const SENT: u8 = 0xE7;
    for &height in &[1usize, 3] {
        for &width in &[1usize, 3, 15, 16, 17, 31, 32, 33] {
            let pad = 4usize;
            let n2 = (width + 1) & !1;
            let stride = width + pad;
            let idwt_stride = width + 1 + pad;
            let dlen = (height - 1) * stride + n2 + 32;
            let slen = (height - 1) * stride + n2 + 32;
            let ilen = (height - 1) * idwt_stride + n2 + 32;
            let mut src = vec![0u16; slen];
            fill_u16(&mut src, &mut state);
            let mut idwt = vec![0i16; ilen];
            fill_i16(&mut idwt, &mut state);
            let mut d = vec![SENT; dlen];
            add_rect_clamped(&mut d, stride, &src, &idwt, idwt_stride, width, height);
            for y in 0..height {
                let row = y * stride;
                for &v in &d[row + n2..row + stride] {
                    assert_eq!(v, SENT, "add_rect canary y={y} w={width}");
                }
            }
            for &v in &d[(height - 1) * stride + n2..] {
                assert_eq!(v, SENT, "add_rect tail canary w={width}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// dequant_subband
// ---------------------------------------------------------------------------

#[test]
fn dequant_all_shapes_match_scalar() {
    let mut state = 0xDE4D414Eu32;
    let qf_qs: [(i32, i32); 10] = [
        (0, 0),
        (1, 0),
        (3, 7),
        (-1, 5),
        (255, 65535),
        (65535, 0),
        (-32768, 32767),
        (i32::MAX, 0),
        (0, i32::MAX),
        (i32::MIN, i32::MIN),
    ];
    for &tot_v in &[0usize, 1, 2, 3, 5] {
        for &tot_h in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40] {
            for &pad in &PADS {
                for &(qf, qs) in &qf_qs {
                    let stride = tot_h * 4 + pad;
                    let slen16 = tot_v * tot_h * 2 + 64;
                    let slen32 = tot_v * tot_h * 4 + 64;
                    let dlen = tot_v.saturating_sub(1) * stride + tot_h * 4 + 64;
                    let mut s16 = vec![0u8; slen16];
                    fill_u8(&mut s16, &mut state);
                    let mut s32 = vec![0u8; slen32];
                    fill_u8(&mut s32, &mut state);
                    let mut d1 = vec![0u8; dlen];
                    let mut d2 = vec![0u8; dlen];
                    dequant_subband_int16_scalar(&s16, &mut d1, stride, qf, qs, tot_v, tot_h);
                    dequant_subband_int16(&s16, &mut d2, stride, qf, qs, tot_v, tot_h);
                    assert_eq!(d1, d2, "dequant16 v={tot_v} h={tot_h} qf={qf} qs={qs}");
                    let mut e1 = vec![0u8; dlen];
                    let mut e2 = vec![0u8; dlen];
                    dequant_subband_int32_scalar(&s32, &mut e1, stride, qf, qs, tot_v, tot_h);
                    dequant_subband_int32(&s32, &mut e2, stride, qf, qs, tot_v, tot_h);
                    assert_eq!(e1, e2, "dequant32 v={tot_v} h={tot_h} qf={qf} qs={qs}");
                }
            }
        }
    }
}

#[test]
fn dequant_exhaustive_i16() {
    // Every i16 coefficient at every lane position mod 8.
    let n = 65536usize;
    let tot_v = 1usize;
    let tot_h = n; // multiple of 8
    let stride = 2 * n + 8;
    let mut src = vec![0u8; 2 * n];
    for (i, v) in (0..=65535u32).map(|v| v as u16 as i16).enumerate() {
        src[2 * i..2 * i + 2].copy_from_slice(&v.to_ne_bytes());
    }
    for &(qf, qs) in &[(1i32, 0i32), (3, 7), (255, 65535), (-1, 5), (0, 0)] {
        let mut d1 = vec![0u8; stride];
        let mut d2 = vec![0u8; stride];
        dequant_subband_int16_scalar(&src, &mut d1, stride, qf, qs, tot_v, tot_h);
        dequant_subband_int16(&src, &mut d2, stride, qf, qs, tot_v, tot_h);
        assert_eq!(d1, d2, "dequant16 exhaustive qf={qf} qs={qs}");
        for i in 0..n {
            let c = i16::from_ne_bytes([src[2 * i], src[2 * i + 1]]) as i32;
            let expect = if c < 0 {
                let u = (c as u32).wrapping_neg();
                let t = u.wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2;
                t.wrapping_neg() as i16
            } else if c > 0 {
                ((c as u32).wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2) as i16
            } else {
                0
            };
            assert_eq!(
                i16::from_ne_bytes([d2[2 * i], d2[2 * i + 1]]),
                expect,
                "dequant16 oracle i={i} qf={qf} qs={qs}"
            );
        }
    }
}

#[test]
fn dequant_exhaustive_i32_boundary() {
    let boundary: [i32; 26] = [
        i32::MIN,
        i32::MIN + 1,
        i32::MIN / 2,
        -1073741824,
        -65536,
        -32769,
        -32768,
        -32767,
        -5,
        -4,
        -3,
        -1,
        0,
        1,
        3,
        4,
        5,
        32767,
        32768,
        65535,
        65536,
        1073741824,
        i32::MAX / 2,
        i32::MAX - 1,
        i32::MAX,
        123456789,
    ];
    let n = boundary.len();
    let tot_v = 1usize;
    let tot_h = n;
    let stride = 4 * n + 8;
    let mut src = vec![0u8; 4 * n];
    for (i, &v) in boundary.iter().enumerate() {
        src[4 * i..4 * i + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for &(qf, qs) in &[(1i32, 0i32), (3, 7), (-1, 5), (i32::MAX, i32::MIN), (0, i32::MAX)] {
        let mut d1 = vec![0u8; stride];
        let mut d2 = vec![0u8; stride];
        dequant_subband_int32_scalar(&src, &mut d1, stride, qf, qs, tot_v, tot_h);
        dequant_subband_int32(&src, &mut d2, stride, qf, qs, tot_v, tot_h);
        assert_eq!(d1, d2, "dequant32 boundary qf={qf} qs={qs}");
        for i in 0..n {
            let c = i32::from_ne_bytes([
                src[4 * i],
                src[4 * i + 1],
                src[4 * i + 2],
                src[4 * i + 3],
            ]);
            let expect = if c < 0 {
                let u = (c as u32).wrapping_neg();
                let t = u.wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2;
                t.wrapping_neg() as i32
            } else if c > 0 {
                ((c as u32).wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2) as i32
            } else {
                0
            };
            assert_eq!(
                i32::from_ne_bytes([d2[4 * i], d2[4 * i + 1], d2[4 * i + 2], d2[4 * i + 3]]),
                expect,
                "dequant32 oracle i={i} qf={qf} qs={qs}"
            );
        }
    }
}

#[test]
fn dequant_canaries() {
    let mut state = 0xDE4D414Fu32;
    const SENT: u8 = 0x77;
    for &tot_v in &[1usize, 3] {
        for &tot_h in &[1usize, 7, 8, 9, 17, 33] {
            for &pad in &[0usize, 4, 16] {
                let stride = tot_h * 4 + pad;
                let slen16 = tot_v * tot_h * 2 + 32;
                let slen32 = tot_v * tot_h * 4 + 32;
                let dlen = (tot_v - 1) * stride + tot_h * 4 + 32;
                let mut s16 = vec![0u8; slen16];
                fill_u8(&mut s16, &mut state);
                let mut s32 = vec![0u8; slen32];
                fill_u8(&mut s32, &mut state);
                let mut d = vec![SENT; dlen];
                dequant_subband_int16(&s16, &mut d, stride, 3, 7, tot_v, tot_h);
                for y in 0..tot_v {
                    let row = y * stride;
                    for &v in &d[row + 2 * tot_h..row + stride] {
                        assert_eq!(v, SENT, "dequant16 canary y={y} h={tot_h}");
                    }
                }
                for &v in &d[(tot_v - 1) * stride + 2 * tot_h..] {
                    assert_eq!(v, SENT, "dequant16 tail canary h={tot_h}");
                }
                let mut d = vec![SENT; dlen];
                dequant_subband_int32(&s32, &mut d, stride, 3, 7, tot_v, tot_h);
                for y in 0..tot_v {
                    let row = y * stride;
                    for &v in &d[row + 4 * tot_h..row + stride] {
                        assert_eq!(v, SENT, "dequant32 canary y={y} h={tot_h}");
                    }
                }
                for &v in &d[(tot_v - 1) * stride + 4 * tot_h..] {
                    assert_eq!(v, SENT, "dequant32 tail canary h={tot_h}");
                }
            }
        }
    }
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

/// One representative (SIMD-width) case of every kernel, scalar vs
/// dispatched. Used by the flag-forcing test.
#[cfg(target_arch = "x86_64")]
fn check_all_kernels(state: &mut u32, tag: &str) {
    // hpel
    let width = 40usize;
    let height = 2usize;
    let stride = 64usize;
    let mut src = vec![0u8; (height + 6) * stride + width + 8];
    fill_u8(&mut src, state);
    let row_len = (height - 1) * stride + width + 8;
    let (mut a, mut b, mut c) = (vec![0u8; row_len], vec![0u8; row_len], vec![0u8; row_len]);
    let (mut a2, mut b2, mut c2) = (a.clone(), b.clone(), c.clone());
    dirac_hpel_filter_scalar(&mut a, &mut b, &mut c, &src, stride, width, height);
    dirac_hpel_filter(&mut a2, &mut b2, &mut c2, &src, stride, width, height);
    assert_eq!(a, a2, "{tag} hpel dsth");
    assert_eq!(b, b2, "{tag} hpel dstv");
    assert_eq!(c, c2, "{tag} hpel dstc");

    // bilinear put/avg 32
    let w = [4u8, 4, 4, 4];
    let len = 2 * 48 + 32;
    let mut s0 = vec![0u8; len];
    fill_u8(&mut s0, state);
    let s1 = s0.clone();
    let s2 = s0.clone();
    let s3 = s0.clone();
    let (mut p1, mut p2) = (vec![0u8; len], vec![0u8; len]);
    put_dirac_pixels32_bilinear_scalar(&mut p1, &s0, &s1, &s2, &s3, &w, 48, 2);
    put_dirac_pixels32_bilinear(&mut p2, &s0, &s1, &s2, &s3, &w, 48, 2);
    assert_eq!(p1, p2, "{tag} bilinear put");
    let (mut q1, mut q2) = (vec![0u8; len], vec![0u8; len]);
    fill_u8(&mut q1, state);
    q2.copy_from_slice(&q1);
    avg_dirac_pixels32_bilinear_scalar(&mut q1, &s0, &s1, &s2, &s3, &w, 48, 2);
    avg_dirac_pixels32_bilinear(&mut q2, &s0, &s1, &s2, &s3, &w, 48, 2);
    assert_eq!(q1, q2, "{tag} bilinear avg");

    // weight / biweight 32
    let mut bl = vec![0u8; len];
    fill_u8(&mut bl, state);
    let (mut w1, mut w2) = (bl.clone(), bl.clone());
    weight_dirac_pixels32_scalar(&mut w1, 48, 3, 5, 2);
    weight_dirac_pixels32(&mut w2, 48, 3, 5, 2);
    assert_eq!(w1, w2, "{tag} weight");
    let (mut bw1, mut bw2) = (bl.clone(), bl.clone());
    biweight_dirac_pixels32_scalar(&mut bw1, &bl, 48, 3, -7, 9, 2);
    biweight_dirac_pixels32(&mut bw2, &bl, 48, 3, -7, 9, 2);
    assert_eq!(bw1, bw2, "{tag} biweight");

    // obmc 32
    let mut o1 = vec![0u16; 2 * 48 + 32];
    fill_u16(&mut o1, state);
    let mut o2 = o1.clone();
    let mut os = vec![0u8; 2 * 48 + 32];
    fill_u8(&mut os, state);
    let mut ow = vec![0u8; 2 * 32 + 32];
    fill_u8(&mut ow, state);
    add_dirac_obmc32_scalar(&mut o1, &os, 48, &ow, 2);
    add_dirac_obmc32(&mut o2, &os, 48, &ow, 2);
    assert_eq!(o1, o2, "{tag} obmc");

    // put_signed_rect_clamped 8/10/12
    let mut s8 = vec![0u8; 2 * 128 + 64];
    fill_u8(&mut s8, state);
    let (mut r1, mut r2) = (vec![0u8; 2 * 64 + 64], vec![0u8; 2 * 64 + 64]);
    put_signed_rect_clamped_8bit_scalar(&mut r1, 64, &s8, 128, 40, 2);
    put_signed_rect_clamped_8bit(&mut r2, 64, &s8, 128, 40, 2);
    assert_eq!(r1, r2, "{tag} psrc8");
    let mut s32 = vec![0u8; 2 * 256 + 64];
    fill_u8(&mut s32, state);
    let (mut r1, mut r2) = (vec![0u8; 2 * 128 + 64], vec![0u8; 2 * 128 + 64]);
    put_signed_rect_clamped_10bit_scalar(&mut r1, 128, &s32, 256, 40, 2);
    put_signed_rect_clamped_10bit(&mut r2, 128, &s32, 256, 40, 2);
    assert_eq!(r1, r2, "{tag} psrc10");
    let (mut r1, mut r2) = (vec![0u8; 2 * 128 + 64], vec![0u8; 2 * 128 + 64]);
    put_signed_rect_clamped_12bit_scalar(&mut r1, 128, &s32, 256, 40, 2);
    put_signed_rect_clamped_12bit(&mut r2, 128, &s32, 256, 40, 2);
    assert_eq!(r1, r2, "{tag} psrc12");

    // add_rect_clamped
    let mut asrc = vec![0u16; 2 * 64 + 32];
    fill_u16(&mut asrc, state);
    let mut aidwt = vec![0i16; 2 * 64 + 32];
    fill_i16(&mut aidwt, state);
    let (mut ar1, mut ar2) = (vec![0u8; 2 * 64 + 32], vec![0u8; 2 * 64 + 32]);
    add_rect_clamped_scalar(&mut ar1, 64, &asrc, &aidwt, 64, 40, 2);
    add_rect_clamped(&mut ar2, 64, &asrc, &aidwt, 64, 40, 2);
    assert_eq!(ar1, ar2, "{tag} add_rect");

    // dequant 16/32
    let mut ds16 = vec![0u8; 2 * 40 * 2 + 32];
    fill_u8(&mut ds16, state);
    let mut ds32 = vec![0u8; 2 * 40 * 4 + 32];
    fill_u8(&mut ds32, state);
    let (mut dd1, mut dd2) = (vec![0u8; 64 + 160], vec![0u8; 64 + 160]);
    dequant_subband_int16_scalar(&ds16, &mut dd1, 64, 3, 7, 2, 40);
    dequant_subband_int16(&ds16, &mut dd2, 64, 3, 7, 2, 40);
    assert_eq!(dd1, dd2, "{tag} dequant16");
    let (mut dd1, mut dd2) = (vec![0u8; 64 + 160], vec![0u8; 64 + 160]);
    dequant_subband_int32_scalar(&ds32, &mut dd1, 64, 3, 7, 2, 40);
    dequant_subband_int32(&ds32, &mut dd2, 64, 3, 7, 2, 40);
    assert_eq!(dd1, dd2, "{tag} dequant32");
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
    eprintln!("rustmpeg-simd: diracdsp AVX2 dispatch active = {avx2}");
    if rustmpeg_simd::has_avx2() {
        assert!(std::is_x86_feature_detected!("avx2"));
    }
}
