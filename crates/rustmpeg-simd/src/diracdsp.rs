//! Dirac DSP kernels — clean-room port of `libavcodec/x86/diracdsp.asm` and
//! the C reference `libavcodec/diracdsp.c` (`FFmpeg` release/9.1).
//!
//! Kernels (upstream name → port name):
//! - `dirac_hpel_filter` (C) + `ff_dirac_hpel_filter_{v,h}_sse2` (asm):
//!   the 21/-7/3/-1 8-tap half-pel filter producing the H, V and C (diagonal)
//!   planes. The C reference writes `dstv[-3..width+5)` per row (the vertical
//!   pass needs the 3-column left / 5-column right overhang); the asm v/h
//!   helpers are the per-row building blocks of the x86 wrapper
//!   `dirac_hpel_filter_sse2` (`HPEL_FILTER` macro in `x86/diracdsp_init.c`).
//! - `ff_{put,avg}_dirac_pixels{8,16,32}_bilinear_c` (C `PIXOP_BILINEAR`):
//!   1/16-pel epel blend of four hpel planes with weights `w[0..4]`,
//!   `(s0*w0 + s1*w1 + s2*w2 + s3*w3 + 8) >> 4`. The x86 init only replaces
//!   the full-pel `[0]` entries (from `fpel.asm`, already in `hpeldsp`); the
//!   bilinear `[3]` entries stay C, so this port keeps them scalar + AVX2.
//! - `weight_dirac_pixels{8,16,32}_c` / `biweight_dirac_pixels{8,16,32}_c`
//!   (C `DIRAC_WEIGHT`): reference-picture weighting
//!   `(block*weight + (1<<(log2_denom-1))) >> log2_denom` and the bi-predictive
//!   variant. NOTE: the C pair-loop `for (x = 0; x < W; x++) { op(x); op(x+1); }`
//!   writes `W+1` bytes per row (index `W` is the first pixel of the next
//!   block in `FFmpeg`'s scratch buffer); this port reproduces that write set
//!   exactly. No upstream SIMD exists for these.
//! - `add_obmc{8,16,32}_c` (C `ADD_OBMC`) + `ff_add_dirac_obmc{8,16,32}_sse2`:
//!   `dst[x] += src[x] * obmc_weight[x]` on `u16` (wrapping), obmc rows are
//!   32 bytes apart.
//! - `put_signed_rect_clamped_8bit_c` + `ff_put_signed_rect_clamped_sse2`:
//!   `dst[x] = av_clip_uint8(src_i16[x] + 128)`; the C writes
//!   `roundup4(width)` bytes per row (x += 4 loop). The asm writes
//!   `roundup16`; this port matches the C write set.
//! - `put_signed_rect_clamped_{10,12}bit_c` + `ff_put_signed_rect_clamped_10_sse4`:
//!   `dst_u16[x] = av_clip_uintp2(src_i32[x] + (1<<(px-1)), px)`,
//!   `roundup4(width)` u16 per row. Upstream only SIMD-fies the 10-bit
//!   variant; this port shares the kernel for 12-bit too.
//! - `add_rect_clamped_c` + `ff_add_rect_clamped_sse2`:
//!   `dst[x] = av_clip_uint8(((src_u16[x] + 32) >> 6) + idwt_i16[x])`,
//!   `roundup2(width)` bytes per row. The asm accumulates in 16-bit lanes
//!   (`paddw`/`psraw`/`paddw`), which wraps for `src > 65503` or sums
//!   `> 32767`; this port computes the `(src+32)>>6` and the final add in
//!   32-bit lanes so it matches the C reference for the full input domain.
//! - `dequant_subband_int16_t_c` / `dequant_subband_int32_t_c` +
//!   `ff_dequant_subband_32_sse4`: `c = sign(c) * ((|c|*qf + qs) >> 2)` in
//!   wrapping 32-bit unsigned arithmetic (the C `-(unsigned)c*qf + qs`
//!   idiom), result truncated to the element width. Upstream SIMD exists only
//!   for int32; this port adds AVX2 for both widths.
//!
//! Slice contracts (all strides are in BYTES unless noted; every kernel
//! `debug_assert`s them):
//! - `dirac_hpel_filter*`: `src` starts at C `src - 3*stride - 3` and must
//!   cover `(height+6)*stride + width + 8` bytes; `dstv` starts at C
//!   `dstv - 3`, row `y` at `y*stride`, `width+8` bytes written per row;
//!   `dsth`/`dstc` start at the C pointers, `width` bytes per row.
//! - `*_bilinear*`: the four planes and `dst` cover `(h-1)*stride + W`
//!   bytes; `w` is the 4-byte epel weight array (`src[4]` upstream).
//! - `weight*` / `biweight*`: `block`/`dst`/`src` cover
//!   `(h-1)*stride + W + 1` bytes (the C overhang).
//! - `add_dirac_obmc*`: `dst` is `&mut [u16]` with ELEMENT stride `stride`
//!   (upstream `dst += stride` on a `uint16_t*`), `src`/`obmc_weight` are
//!   byte strides; `obmc_weight` rows are 32 bytes apart.
//! - `put_signed_rect_clamped*`: `dst_stride`/`src_stride` in bytes; `src`
//!   holds i16 (8-bit) or i32 (10/12-bit) samples; `roundup4(width)`
//!   samples written per row.
//! - `add_rect_clamped`: `dst` byte stride `stride`; `src` is `&[u16]` with
//!   ELEMENT stride `stride`; `idwt` is `&[i16]` with element stride
//!   `idwt_stride`.
//! - `dequant_subband*`: `src` advances `tot_h` elements per row (NOT
//!   `stride`), `dst` advances `stride` bytes per row.
//!
//! Runtime dispatch honors `rustmpeg_util::cpu` force/mask overrides
//! (`av_force_cpu_flags` / `av_set_cpu_flags_mask`) exactly like the other
//! modules: AVX2 → SSE4.1/SSSE3 → SSE2 → scalar. Every SIMD kernel uses
//! unaligned loads/stores only and reproduces the scalar (C) write set —
//! including the rounded-up over-write regions — so the differential oracle
//! in `tests/oracle_simd_diracdsp.rs` can compare whole buffers.

use crate::dispatch::{has_avx2, has_sse2, has_sse41, has_ssse3};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__m128i, __m256i};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// `av_clip_uint8_c(int a)`: clamp to `[0, 255]`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// `av_clip_uintp2_c(int a, int p)`: clamp to `[0, 2^p - 1]`.
#[inline]
fn clip_uintp2(a: i32, p: u32) -> u16 {
    let mask = (1u32 << p) - 1;
    a.clamp(0, mask as i32) as u16
}

/// True when `len` covers `rows` rows of `w` bytes/columns at `stride`
/// (`len >= (rows-1)*stride + w`), checked arithmetic.
#[inline]
fn covers(len: usize, stride: usize, w: usize, rows: usize) -> bool {
    if rows == 0 {
        return true;
    }
    match (rows - 1).checked_mul(stride).and_then(|n| n.checked_add(w)) {
        Some(need) => len >= need,
        None => false,
    }
}

/// `FILTER(src, stride)` of diracdsp.c with tap `k` at C offset `k-3`:
/// `(21*(s3+s4) - 7*(s2+s5) + 3*(s1+s6) - (s0+s7) + 16) >> 5`.
///
/// The x86 asm computes the same value as
/// `3*(7*(s3+s4) + s1+s6) - 7*(s2+s5) - (s0+s7) + 16` (the `pmullw pw_3`
/// multiplies the accumulated `pw_7` sum); all intermediates fit in i16 for
/// u8 inputs (max 12256, min -4064), so the 16-bit asm arithmetic is exact.
#[inline]
#[allow(clippy::too_many_arguments)]
fn hpel_filter_taps(s0: i32, s1: i32, s2: i32, s3: i32, s4: i32, s5: i32, s6: i32, s7: i32) -> i32 {
    (21 * (s3 + s4) - 7 * (s2 + s5) + 3 * (s1 + s6) - (s0 + s7) + 16) >> 5
}

/// One vertical-filter output column: taps `k = 0..7` are `src[base + k*stride]`
/// (C rows `-3..+4` of the current output row).
#[inline]
fn hpel_col(src: &[u8], base: usize, stride: usize) -> u8 {
    clip_uint8(hpel_filter_taps(
        src[base] as i32,
        src[base + stride] as i32,
        src[base + 2 * stride] as i32,
        src[base + 3 * stride] as i32,
        src[base + 4 * stride] as i32,
        src[base + 5 * stride] as i32,
        src[base + 6 * stride] as i32,
        src[base + 7 * stride] as i32,
    ))
}

/// One horizontal-filter output column: taps `k = 0..7` are `src[base + k]`
/// (C columns `-3..+4`, stride 1).
#[inline]
fn hpel_row(src: &[u8], base: usize) -> u8 {
    clip_uint8(hpel_filter_taps(
        src[base] as i32,
        src[base + 1] as i32,
        src[base + 2] as i32,
        src[base + 3] as i32,
        src[base + 4] as i32,
        src[base + 5] as i32,
        src[base + 6] as i32,
        src[base + 7] as i32,
    ))
}

// ---------------------------------------------------------------------------
// scalar C reference (the differential oracle)
// ---------------------------------------------------------------------------

/// `dirac_hpel_filter` (diracdsp.c): horizontal, vertical and diagonal
/// half-pel planes from the full-pel source. See the module docs for the
/// slice contract.
pub fn dirac_hpel_filter_scalar(
    dsth: &mut [u8],
    dstv: &mut [u8],
    dstc: &mut [u8],
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) {
    debug_assert!(covers(dsth.len(), stride, width, height));
    debug_assert!(covers(dstv.len(), stride, width + 8, height));
    debug_assert!(covers(dstc.len(), stride, width, height));
    debug_assert!(covers(src.len(), stride, width + 8, height + 7));

    for y in 0..height {
        let vrow = y * stride;
        // vertical: dstv slice columns 0..width+8 (C dstv[-3..width+5))
        for x in 0..width + 8 {
            dstv[vrow + x] = hpel_col(src, vrow + x, stride);
        }
        // diagonal: dstc[x] = FILTER(dstv_row, 1)
        for x in 0..width {
            dstc[vrow + x] = hpel_row(dstv, vrow + x);
        }
        // horizontal: dsth[x] = FILTER(src_row, 1); src slice row y+3
        let hrow = (y + 3) * stride;
        for x in 0..width {
            dsth[vrow + x] = hpel_row(src, hrow + x);
        }
    }
}

/// `PIXOP_BILINEAR` inner: `(s0*w0 + s1*w1 + s2*w2 + s3*w3 + 8) >> 4`,
/// either stored (`OP_PUT`, u8 truncation like the C assignment) or
/// rounded-averaged into the destination (`OP_AVG`). The average is computed
/// on the untruncated `>>4` value exactly like the C macro.
#[inline]
fn bilinear_scalar<const W: usize>(
    dst: &mut [u8],
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    w: &[u8; 4],
    stride: usize,
    h: usize,
    avg: bool,
) {
    debug_assert!(covers(dst.len(), stride, W, h));
    debug_assert!(covers(s0.len(), stride, W, h));
    debug_assert!(covers(s1.len(), stride, W, h));
    debug_assert!(covers(s2.len(), stride, W, h));
    debug_assert!(covers(s3.len(), stride, W, h));
    for y in 0..h {
        let row = y * stride;
        for x in 0..W {
            let v = (s0[row + x] as i32 * w[0] as i32
                + s1[row + x] as i32 * w[1] as i32
                + s2[row + x] as i32 * w[2] as i32
                + s3[row + x] as i32 * w[3] as i32
                + 8)
                >> 4;
            if avg {
                dst[row + x] = ((dst[row + x] as i32 + v + 1) >> 1) as u8;
            } else {
                dst[row + x] = v as u8;
            }
        }
    }
}

/// `weight_dirac_pixels{W}_c` inner: writes `W+1` bytes per row (C pair
/// loop). `log2_denom` is the REFS_WT_PRECISION (1..=8 in the decoder,
/// must be 1..=31 for the shifts to be defined).
#[inline]
fn weight_scalar<const W: usize>(
    block: &mut [u8],
    stride: usize,
    log2_denom: u32,
    weight: i32,
    h: usize,
) {
    debug_assert!(covers(block.len(), stride, W + 1, h));
    debug_assert!((1..=31).contains(&log2_denom));
    let n = W + 1;
    let bias = 1i32 << (log2_denom - 1);
    for y in 0..h {
        let row = y * stride;
        for x in 0..n {
            let v = block[row + x] as i32;
            block[row + x] =
                clip_uint8(v.wrapping_mul(weight).wrapping_add(bias) >> log2_denom);
        }
    }
}

/// `biweight_dirac_pixels{W}_c` inner: writes `W+1` bytes per row.
#[inline]
fn biweight_scalar<const W: usize>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    h: usize,
) {
    debug_assert!(covers(dst.len(), stride, W + 1, h));
    debug_assert!(covers(src.len(), stride, W + 1, h));
    debug_assert!((1..=31).contains(&log2_denom));
    let n = W + 1;
    let bias = 1i32 << (log2_denom - 1);
    for y in 0..h {
        let row = y * stride;
        for x in 0..n {
            let d = dst[row + x] as i32;
            let s = src[row + x] as i32;
            let sum = s
                .wrapping_mul(weights)
                .wrapping_add(d.wrapping_mul(weightd))
                .wrapping_add(bias);
            dst[row + x] = clip_uint8(sum >> log2_denom);
        }
    }
}

/// `add_obmc{xblen}_c` inner: `dst[x] += src[x] * obmc_weight[x]` (u16
/// wrapping), `dst` ELEMENT stride, obmc rows 32 bytes apart.
#[inline]
fn add_obmc_scalar<const XBLEN: usize>(
    dst: &mut [u16],
    src: &[u8],
    stride: usize,
    obmc_weight: &[u8],
    yblen: usize,
) {
    debug_assert!(covers(dst.len(), stride, XBLEN, yblen));
    debug_assert!(covers(src.len(), stride, XBLEN, yblen));
    debug_assert!(covers(obmc_weight.len(), 32, XBLEN, yblen));
    for y in 0..yblen {
        let drow = y * stride;
        let srow = y * stride;
        let orow = y * 32;
        for x in 0..XBLEN {
            dst[drow + x] = dst[drow + x].wrapping_add(
                (src[srow + x] as u16).wrapping_mul(obmc_weight[orow + x] as u16),
            );
        }
    }
}

/// `put_signed_rect_clamped_{8,10,12}bit_c` inner (`px` = bit depth).
/// Writes `roundup4(width)` samples per row (the C `x += 4` loop).
fn put_signed_rect_clamped_px_scalar(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    px: u32,
) {
    let n4 = (width + 3) & !3;
    let bias = (1u32 << (px - 1)) as i32;
    debug_assert!(covers(dst.len(), dst_stride, n4, height));
    debug_assert!(covers(
        src.len(),
        src_stride,
        n4 * if px == 8 { 2 } else { 4 },
        height
    ));
    for y in 0..height {
        let drow = y * dst_stride;
        let srow = y * src_stride;
        for x in 0..n4 {
            if px == 8 {
                let v = i16::from_ne_bytes([src[srow + 2 * x], src[srow + 2 * x + 1]]) as i32;
                dst[drow + x] = clip_uint8(v + 128);
            } else {
                let v = i32::from_ne_bytes([
                    src[srow + 4 * x],
                    src[srow + 4 * x + 1],
                    src[srow + 4 * x + 2],
                    src[srow + 4 * x + 3],
                ]);
                let out = clip_uintp2(v.wrapping_add(bias), px);
                dst[drow + 2 * x..drow + 2 * x + 2].copy_from_slice(&out.to_ne_bytes());
            }
        }
    }
}

/// `add_rect_clamped_c`: `dst[x] = av_clip_uint8(((src_u16[x]+32)>>6) + idwt_i16[x])`,
/// writes `roundup2(width)` bytes per row. Computed in i32 (the asm's 16-bit
/// lanes wrap for `src > 65503`; the C does not).
pub fn add_rect_clamped_scalar(
    dst: &mut [u8],
    stride: usize,
    src: &[u16],
    idwt: &[i16],
    idwt_stride: usize,
    width: usize,
    height: usize,
) {
    let n2 = (width + 1) & !1;
    debug_assert!(covers(dst.len(), stride, n2, height));
    debug_assert!(covers(src.len(), stride, n2, height));
    debug_assert!(covers(idwt.len(), idwt_stride, n2, height));
    for y in 0..height {
        let drow = y * stride;
        let srow = y * stride;
        let irow = y * idwt_stride;
        for x in 0..n2 {
            let s = src[srow + x] as i32;
            let w = idwt[irow + x] as i32;
            dst[drow + x] = clip_uint8(((s + 32) >> 6) + w);
        }
    }
}

/// One `dequant_subband` sample, int16 output (C truncation to i16).
#[inline]
fn dequant_one_i16(c: i32, qf: i32, qs: i32) -> i16 {
    if c < 0 {
        let u = (c as u32).wrapping_neg();
        let t = u.wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2;
        t.wrapping_neg() as i16
    } else if c > 0 {
        ((c as u32)
            .wrapping_mul(qf as u32)
            .wrapping_add(qs as u32)
            >> 2) as i16
    } else {
        0
    }
}

/// One `dequant_subband` sample, int32 output.
#[inline]
fn dequant_one_i32(c: i32, qf: i32, qs: i32) -> i32 {
    if c < 0 {
        let u = (c as u32).wrapping_neg();
        let t = u.wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2;
        t.wrapping_neg() as i32
    } else if c > 0 {
        ((c as u32)
            .wrapping_mul(qf as u32)
            .wrapping_add(qs as u32)
            >> 2) as i32
    } else {
        0
    }
}

/// `dequant_subband_int16_t_c`: `src` advances `tot_h` i16 per row, `dst`
/// advances `stride` bytes per row.
pub fn dequant_subband_int16_scalar(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    qf: i32,
    qs: i32,
    tot_v: usize,
    tot_h: usize,
) {
    debug_assert!(src.len() >= tot_v * tot_h * 2);
    debug_assert!(covers(dst.len(), stride, tot_h * 2, tot_v));
    for y in 0..tot_v {
        let srow = y * tot_h * 2;
        let drow = y * stride;
        for i in 0..tot_h {
            let c = i16::from_ne_bytes([src[srow + 2 * i], src[srow + 2 * i + 1]]) as i32;
            let out = dequant_one_i16(c, qf, qs);
            dst[drow + 2 * i..drow + 2 * i + 2].copy_from_slice(&out.to_ne_bytes());
        }
    }
}

/// `dequant_subband_int32_t_c`: `src` advances `tot_h` i32 per row, `dst`
/// advances `stride` bytes per row.
pub fn dequant_subband_int32_scalar(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    qf: i32,
    qs: i32,
    tot_v: usize,
    tot_h: usize,
) {
    debug_assert!(src.len() >= tot_v * tot_h * 4);
    debug_assert!(covers(dst.len(), stride, tot_h * 4, tot_v));
    for y in 0..tot_v {
        let srow = y * tot_h * 4;
        let drow = y * stride;
        for i in 0..tot_h {
            let c = i32::from_ne_bytes([
                src[srow + 4 * i],
                src[srow + 4 * i + 1],
                src[srow + 4 * i + 2],
                src[srow + 4 * i + 3],
            ]);
            let out = dequant_one_i32(c, qf, qs);
            dst[drow + 4 * i..drow + 4 * i + 4].copy_from_slice(&out.to_ne_bytes());
        }
    }
}

// ---------------------------------------------------------------------------
// public runtime dispatch
// ---------------------------------------------------------------------------

/// `dirac_hpel_filter`: AVX2 when available, else SSE2, else scalar.
pub fn dirac_hpel_filter(
    dsth: &mut [u8],
    dstv: &mut [u8],
    dstc: &mut [u8],
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // slice contracts are checked by the scalar reference.
            unsafe { dirac_hpel_filter_avx2(dsth, dstv, dstc, src, stride, width, height) };
            return;
        }
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: as in the AVX2 branch; SSE2 is the x86-64 baseline.
            unsafe { dirac_hpel_filter_sse2(dsth, dstv, dstc, src, stride, width, height) };
            return;
        }
    }
    dirac_hpel_filter_scalar(dsth, dstv, dstc, src, stride, width, height);
}

macro_rules! gen_bilinear {
    ($disp:ident, $scal:ident, $W:literal, $avg:expr, $doc:expr) => {
        #[doc = $doc]
        pub fn $scal(
            dst: &mut [u8],
            s0: &[u8],
            s1: &[u8],
            s2: &[u8],
            s3: &[u8],
            w: &[u8; 4],
            stride: usize,
            h: usize,
        ) {
            bilinear_scalar::<$W>(dst, s0, s1, s2, s3, w, stride, h, $avg);
        }

        #[doc = $doc]
        pub fn $disp(
            dst: &mut [u8],
            s0: &[u8],
            s1: &[u8],
            s2: &[u8],
            s3: &[u8],
            w: &[u8; 4],
            stride: usize,
            h: usize,
        ) {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: feature checks as in `dirac_hpel_filter`; the
                    // planes and destination cover (h-1)*stride + W bytes.
                    unsafe { bilinear_avx2::<$W>(dst, s0, s1, s2, s3, w, stride, h, $avg) };
                    return;
                }
            }
            bilinear_scalar::<$W>(dst, s0, s1, s2, s3, w, stride, h, $avg);
        }
    };
}

gen_bilinear!(
    put_dirac_pixels8_bilinear,
    put_dirac_pixels8_bilinear_scalar,
    8,
    false,
    "`ff_put_dirac_pixels8_bilinear_c` (C `PIXOP_BILINEAR(put, OP_PUT, 8)`)."
);
gen_bilinear!(
    put_dirac_pixels16_bilinear,
    put_dirac_pixels16_bilinear_scalar,
    16,
    false,
    "`ff_put_dirac_pixels16_bilinear_c` (C `PIXOP_BILINEAR(put, OP_PUT, 16)`)."
);
gen_bilinear!(
    put_dirac_pixels32_bilinear,
    put_dirac_pixels32_bilinear_scalar,
    32,
    false,
    "`ff_put_dirac_pixels32_bilinear_c` (C `PIXOP_BILINEAR(put, OP_PUT, 32)`)."
);
gen_bilinear!(
    avg_dirac_pixels8_bilinear,
    avg_dirac_pixels8_bilinear_scalar,
    8,
    true,
    "`ff_avg_dirac_pixels8_bilinear_c` (C `PIXOP_BILINEAR(avg, OP_AVG, 8)`)."
);
gen_bilinear!(
    avg_dirac_pixels16_bilinear,
    avg_dirac_pixels16_bilinear_scalar,
    16,
    true,
    "`ff_avg_dirac_pixels16_bilinear_c` (C `PIXOP_BILINEAR(avg, OP_AVG, 16)`)."
);
gen_bilinear!(
    avg_dirac_pixels32_bilinear,
    avg_dirac_pixels32_bilinear_scalar,
    32,
    true,
    "`ff_avg_dirac_pixels32_bilinear_c` (C `PIXOP_BILINEAR(avg, OP_AVG, 32)`)."
);

macro_rules! gen_weight {
    ($disp:ident, $scal:ident, $W:literal, $doc:expr) => {
        #[doc = $doc]
        pub fn $scal(
            block: &mut [u8],
            stride: usize,
            log2_denom: u32,
            weight: i32,
            h: usize,
        ) {
            weight_scalar::<$W>(block, stride, log2_denom, weight, h);
        }

        #[doc = $doc]
        pub fn $disp(
            block: &mut [u8],
            stride: usize,
            log2_denom: u32,
            weight: i32,
            h: usize,
        ) {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: feature checks as in `dirac_hpel_filter`; block
                    // covers (h-1)*stride + W + 1 bytes (C overhang).
                    unsafe { weight_avx2::<$W>(block, stride, log2_denom, weight, h) };
                    return;
                }
            }
            weight_scalar::<$W>(block, stride, log2_denom, weight, h);
        }
    };
}

gen_weight!(
    weight_dirac_pixels8,
    weight_dirac_pixels8_scalar,
    8,
    "`weight_dirac_pixels8_c` (C `DIRAC_WEIGHT(8)`); writes 9 bytes/row."
);
gen_weight!(
    weight_dirac_pixels16,
    weight_dirac_pixels16_scalar,
    16,
    "`weight_dirac_pixels16_c` (C `DIRAC_WEIGHT(16)`); writes 17 bytes/row."
);
gen_weight!(
    weight_dirac_pixels32,
    weight_dirac_pixels32_scalar,
    32,
    "`weight_dirac_pixels32_c` (C `DIRAC_WEIGHT(32)`); writes 33 bytes/row."
);

macro_rules! gen_biweight {
    ($disp:ident, $scal:ident, $W:literal, $doc:expr) => {
        #[doc = $doc]
        pub fn $scal(
            dst: &mut [u8],
            src: &[u8],
            stride: usize,
            log2_denom: u32,
            weightd: i32,
            weights: i32,
            h: usize,
        ) {
            biweight_scalar::<$W>(dst, src, stride, log2_denom, weightd, weights, h);
        }

        #[doc = $doc]
        pub fn $disp(
            dst: &mut [u8],
            src: &[u8],
            stride: usize,
            log2_denom: u32,
            weightd: i32,
            weights: i32,
            h: usize,
        ) {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: feature checks as in `dirac_hpel_filter`; dst/src
                    // cover (h-1)*stride + W + 1 bytes (C overhang).
                    unsafe { biweight_avx2::<$W>(dst, src, stride, log2_denom, weightd, weights, h) };
                    return;
                }
            }
            biweight_scalar::<$W>(dst, src, stride, log2_denom, weightd, weights, h);
        }
    };
}

gen_biweight!(
    biweight_dirac_pixels8,
    biweight_dirac_pixels8_scalar,
    8,
    "`biweight_dirac_pixels8_c` (C `DIRAC_WEIGHT(8)`); writes 9 bytes/row."
);
gen_biweight!(
    biweight_dirac_pixels16,
    biweight_dirac_pixels16_scalar,
    16,
    "`biweight_dirac_pixels16_c` (C `DIRAC_WEIGHT(16)`); writes 17 bytes/row."
);
gen_biweight!(
    biweight_dirac_pixels32,
    biweight_dirac_pixels32_scalar,
    32,
    "`biweight_dirac_pixels32_c` (C `DIRAC_WEIGHT(32)`); writes 33 bytes/row."
);

macro_rules! gen_obmc {
    ($disp:ident, $scal:ident, $XBLEN:literal, $sse2:ident, $avx2:ident, $doc:expr) => {
        #[doc = $doc]
        pub fn $scal(
            dst: &mut [u16],
            src: &[u8],
            stride: usize,
            obmc_weight: &[u8],
            yblen: usize,
        ) {
            add_obmc_scalar::<$XBLEN>(dst, src, stride, obmc_weight, yblen);
        }

        #[doc = $doc]
        pub fn $disp(
            dst: &mut [u16],
            src: &[u8],
            stride: usize,
            obmc_weight: &[u8],
            yblen: usize,
        ) {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: feature checks as in `dirac_hpel_filter`; dst
                    // covers (yblen-1)*stride + XBLEN u16 elements.
                    unsafe { $avx2(dst, src, stride, obmc_weight, yblen) };
                    return;
                }
                if has_sse2() && std::is_x86_feature_detected!("sse2") {
                    // SAFETY: as in the AVX2 branch; SSE2 is the x86-64 baseline.
                    unsafe { $sse2(dst, src, stride, obmc_weight, yblen) };
                    return;
                }
            }
            add_obmc_scalar::<$XBLEN>(dst, src, stride, obmc_weight, yblen);
        }
    };
}

// 8-pixel blocks are only 128 bits of u16 destination, so the SSE2 kernel
// is used for both the AVX2 and SSE2 dispatch tiers (SSE2 is a subset of
// AVX2; no wider kernel exists for a single 8-pixel block).
gen_obmc!(
    add_dirac_obmc8,
    add_dirac_obmc8_scalar,
    8,
    add_dirac_obmc8_sse2,
    add_dirac_obmc8_sse2,
    "`add_obmc8_c` / `ff_add_dirac_obmc8_sse2` (8-pixel blocks)."
);
gen_obmc!(
    add_dirac_obmc16,
    add_dirac_obmc16_scalar,
    16,
    add_dirac_obmc16_sse2,
    add_dirac_obmc16_avx2,
    "`add_obmc16_c` / `ff_add_dirac_obmc16_sse2` (16-pixel blocks)."
);
gen_obmc!(
    add_dirac_obmc32,
    add_dirac_obmc32_scalar,
    32,
    add_dirac_obmc32_sse2,
    add_dirac_obmc32_avx2,
    "`add_obmc32_c` / `ff_add_dirac_obmc32_sse2` (32-pixel blocks)."
);

/// `put_signed_rect_clamped_8bit_c` / `ff_put_signed_rect_clamped_sse2`:
/// `dst[x] = av_clip_uint8(src_i16[x] + 128)`, `roundup4(width)` bytes/row.
pub fn put_signed_rect_clamped_8bit_scalar(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    put_signed_rect_clamped_px_scalar(dst, dst_stride, src, src_stride, width, height, 8);
}

/// `put_signed_rect_clamped_8bit`: AVX2 when available, else SSE2, else
/// scalar.
pub fn put_signed_rect_clamped_8bit(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: feature checks as in `dirac_hpel_filter`; see the
            // scalar reference for the buffer contracts.
            unsafe { put_signed_rect_clamped_8bit_avx2(dst, dst_stride, src, src_stride, width, height) };
            return;
        }
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: as in the AVX2 branch; SSE2 is the x86-64 baseline.
            unsafe { put_signed_rect_clamped_8bit_sse2(dst, dst_stride, src, src_stride, width, height) };
            return;
        }
    }
    put_signed_rect_clamped_px_scalar(dst, dst_stride, src, src_stride, width, height, 8);
}

/// `put_signed_rect_clamped_10bit_c` / `ff_put_signed_rect_clamped_10_sse4`:
/// `dst_u16[x] = av_clip_uintp2(src_i32[x] + 512, 10)`, `roundup4(width)`
/// u16/row.
pub fn put_signed_rect_clamped_10bit_scalar(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    put_signed_rect_clamped_px_scalar(dst, dst_stride, src, src_stride, width, height, 10);
}

/// `put_signed_rect_clamped_10bit`: AVX2 when available, else SSE4.1, else
/// scalar.
pub fn put_signed_rect_clamped_10bit(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    put_signed_rect_clamped_px(dst, dst_stride, src, src_stride, width, height, 10);
}

/// `put_signed_rect_clamped_12bit_c`: `dst_u16[x] =
/// av_clip_uintp2(src_i32[x] + 2048, 12)`, `roundup4(width)` u16/row.
pub fn put_signed_rect_clamped_12bit_scalar(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    put_signed_rect_clamped_px_scalar(dst, dst_stride, src, src_stride, width, height, 12);
}

/// `put_signed_rect_clamped_12bit`: AVX2 when available, else SSE4.1, else
/// scalar. (Upstream has no 12-bit SIMD; the 10-bit kernel is shared.)
pub fn put_signed_rect_clamped_12bit(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    put_signed_rect_clamped_px(dst, dst_stride, src, src_stride, width, height, 12);
}

/// Shared dispatcher for the 10/12-bit signed-rect kernels.
fn put_signed_rect_clamped_px(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    px: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: feature checks as in `dirac_hpel_filter`.
            unsafe { put_signed_rect_clamped_px_avx2(dst, dst_stride, src, src_stride, width, height, px) };
            return;
        }
        if has_sse41() && std::is_x86_feature_detected!("sse4.1") {
            // SAFETY: SSE4.1 verified by runtime check (the kernel uses only
            // SSE2 + SSE4.1 instructions).
            unsafe { put_signed_rect_clamped_px_sse4(dst, dst_stride, src, src_stride, width, height, px) };
            return;
        }
    }
    put_signed_rect_clamped_px_scalar(dst, dst_stride, src, src_stride, width, height, px);
}

/// `add_rect_clamped_c` / `ff_add_rect_clamped_sse2`: AVX2 when available,
/// else SSE2, else scalar. See the module docs for the stride contract.
pub fn add_rect_clamped(
    dst: &mut [u8],
    stride: usize,
    src: &[u16],
    idwt: &[i16],
    idwt_stride: usize,
    width: usize,
    height: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: feature checks as in `dirac_hpel_filter`; see the
            // scalar reference for the buffer contracts.
            unsafe { add_rect_clamped_avx2(dst, stride, src, idwt, idwt_stride, width, height) };
            return;
        }
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            // SAFETY: as in the AVX2 branch; SSE2 is the x86-64 baseline.
            unsafe { add_rect_clamped_sse2(dst, stride, src, idwt, idwt_stride, width, height) };
            return;
        }
    }
    add_rect_clamped_scalar(dst, stride, src, idwt, idwt_stride, width, height);
}

/// `dequant_subband_int16_t_c`: AVX2 when available, else scalar (upstream
/// has no int16 SIMD).
pub fn dequant_subband_int16(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    qf: i32,
    qs: i32,
    tot_v: usize,
    tot_h: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: feature checks as in `dirac_hpel_filter`; see the
            // scalar reference for the buffer contracts.
            unsafe { dequant_subband_int16_avx2(src, dst, stride, qf, qs, tot_v, tot_h) };
            return;
        }
    }
    dequant_subband_int16_scalar(src, dst, stride, qf, qs, tot_v, tot_h);
}

/// `dequant_subband_int32_t_c` / `ff_dequant_subband_32_sse4`: AVX2 when
/// available, else SSE4.1+SSSE3, else scalar.
pub fn dequant_subband_int32(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    qf: i32,
    qs: i32,
    tot_v: usize,
    tot_h: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: feature checks as in `dirac_hpel_filter`.
            unsafe { dequant_subband_int32_avx2(src, dst, stride, qf, qs, tot_v, tot_h) };
            return;
        }
        if has_sse41() && has_ssse3()
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: SSE4.1+SSSE3 verified by runtime checks (pabsd/psignd
            // are SSSE3, pmulld is SSE4.1).
            unsafe { dequant_subband_int32_sse4(src, dst, stride, qf, qs, tot_v, tot_h) };
            return;
        }
    }
    dequant_subband_int32_scalar(src, dst, stride, qf, qs, tot_v, tot_h);
}

// ---------------------------------------------------------------------------
// SSE2 kernels (translation of the INIT_XMM sse2 asm)
// ---------------------------------------------------------------------------

/// The 8-tap core on 16 unpacked u16 lanes (lo or hi half of a 16-byte
/// block). Mirrors the asm's `7*(s0+s1)` → `3*(... + s-2+s3)` →
/// `- 7*(s-1+s2)` → `- (s-3+s4)` → `+16 >>5` sequence.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hpel_core_sse2(
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
    v4: __m128i,
    v5: __m128i,
    v6: __m128i,
    v7: __m128i,
) -> __m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2; pure register operations.
    unsafe {
        let seven = _mm_set1_epi16(7);
        let three = _mm_set1_epi16(3);
        let mut a = _mm_add_epi16(v3, v4);
        a = _mm_mullo_epi16(a, seven);
        a = _mm_add_epi16(a, _mm_add_epi16(v1, v6));
        a = _mm_mullo_epi16(a, three);
        a = _mm_sub_epi16(a, _mm_mullo_epi16(_mm_add_epi16(v2, v5), seven));
        a = _mm_sub_epi16(a, _mm_add_epi16(v0, v7));
        _mm_srai_epi16::<5>(_mm_add_epi16(a, _mm_set1_epi16(16)))
    }
}

/// `ff_dirac_hpel_filter_v_sse2` + `ff_dirac_hpel_filter_h_sse2` wired
/// together exactly like the HPEL_FILTER wrapper in `x86/diracdsp_init.c`
/// (per row: v pass, then h pass on dstv → dstc, then h pass on src → dsth).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn dirac_hpel_filter_sse2(
    dsth: &mut [u8],
    dstv: &mut [u8],
    dstc: &mut [u8],
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2 (runtime check). All loads/stores are
    // unaligned; the slice contracts match the scalar reference and every
    // 16-byte access is guarded by `i + 16 <= n`.
    unsafe {
        let zero = _mm_setzero_si128();
        for y in 0..height {
            let vrow = y * stride;
            // vertical pass: width+8 output columns
            let n = width + 8;
            let mut i = 0usize;
            while i + 16 <= n {
                let v0 = _mm_loadu_si128(src.as_ptr().add(vrow + i) as *const __m128i);
                let v1 = _mm_loadu_si128(src.as_ptr().add(vrow + stride + i) as *const __m128i);
                let v2 = _mm_loadu_si128(src.as_ptr().add(vrow + 2 * stride + i) as *const __m128i);
                let v3 = _mm_loadu_si128(src.as_ptr().add(vrow + 3 * stride + i) as *const __m128i);
                let v4 = _mm_loadu_si128(src.as_ptr().add(vrow + 4 * stride + i) as *const __m128i);
                let v5 = _mm_loadu_si128(src.as_ptr().add(vrow + 5 * stride + i) as *const __m128i);
                let v6 = _mm_loadu_si128(src.as_ptr().add(vrow + 6 * stride + i) as *const __m128i);
                let v7 = _mm_loadu_si128(src.as_ptr().add(vrow + 7 * stride + i) as *const __m128i);
                let lo = hpel_core_sse2(
                    _mm_unpacklo_epi8(v0, zero),
                    _mm_unpacklo_epi8(v1, zero),
                    _mm_unpacklo_epi8(v2, zero),
                    _mm_unpacklo_epi8(v3, zero),
                    _mm_unpacklo_epi8(v4, zero),
                    _mm_unpacklo_epi8(v5, zero),
                    _mm_unpacklo_epi8(v6, zero),
                    _mm_unpacklo_epi8(v7, zero),
                );
                let hi = hpel_core_sse2(
                    _mm_unpackhi_epi8(v0, zero),
                    _mm_unpackhi_epi8(v1, zero),
                    _mm_unpackhi_epi8(v2, zero),
                    _mm_unpackhi_epi8(v3, zero),
                    _mm_unpackhi_epi8(v4, zero),
                    _mm_unpackhi_epi8(v5, zero),
                    _mm_unpackhi_epi8(v6, zero),
                    _mm_unpackhi_epi8(v7, zero),
                );
                let p = _mm_packus_epi16(lo, hi);
                _mm_storeu_si128(dstv.as_mut_ptr().add(vrow + i) as *mut __m128i, p);
                i += 16;
            }
            while i < n {
                dstv[vrow + i] = hpel_col(src, vrow + i, stride);
                i += 1;
            }
            // diagonal pass: dstc[x] = FILTER(dstv_row, 1)
            let mut i = 0usize;
            while i + 16 <= width {
                let v0 = _mm_loadu_si128(dstv.as_ptr().add(vrow + i) as *const __m128i);
                let v1 = _mm_loadu_si128(dstv.as_ptr().add(vrow + i + 1) as *const __m128i);
                let v2 = _mm_loadu_si128(dstv.as_ptr().add(vrow + i + 2) as *const __m128i);
                let v3 = _mm_loadu_si128(dstv.as_ptr().add(vrow + i + 3) as *const __m128i);
                let v4 = _mm_loadu_si128(dstv.as_ptr().add(vrow + i + 4) as *const __m128i);
                let v5 = _mm_loadu_si128(dstv.as_ptr().add(vrow + i + 5) as *const __m128i);
                let v6 = _mm_loadu_si128(dstv.as_ptr().add(vrow + i + 6) as *const __m128i);
                let v7 = _mm_loadu_si128(dstv.as_ptr().add(vrow + i + 7) as *const __m128i);
                let lo = hpel_core_sse2(
                    _mm_unpacklo_epi8(v0, zero),
                    _mm_unpacklo_epi8(v1, zero),
                    _mm_unpacklo_epi8(v2, zero),
                    _mm_unpacklo_epi8(v3, zero),
                    _mm_unpacklo_epi8(v4, zero),
                    _mm_unpacklo_epi8(v5, zero),
                    _mm_unpacklo_epi8(v6, zero),
                    _mm_unpacklo_epi8(v7, zero),
                );
                let hi = hpel_core_sse2(
                    _mm_unpackhi_epi8(v0, zero),
                    _mm_unpackhi_epi8(v1, zero),
                    _mm_unpackhi_epi8(v2, zero),
                    _mm_unpackhi_epi8(v3, zero),
                    _mm_unpackhi_epi8(v4, zero),
                    _mm_unpackhi_epi8(v5, zero),
                    _mm_unpackhi_epi8(v6, zero),
                    _mm_unpackhi_epi8(v7, zero),
                );
                let p = _mm_packus_epi16(lo, hi);
                _mm_storeu_si128(dstc.as_mut_ptr().add(vrow + i) as *mut __m128i, p);
                i += 16;
            }
            while i < width {
                dstc[vrow + i] = hpel_row(dstv, vrow + i);
                i += 1;
            }
            // horizontal pass: dsth[x] = FILTER(src_row, 1)
            let hrow = (y + 3) * stride;
            let mut i = 0usize;
            while i + 16 <= width {
                let v0 = _mm_loadu_si128(src.as_ptr().add(hrow + i) as *const __m128i);
                let v1 = _mm_loadu_si128(src.as_ptr().add(hrow + i + 1) as *const __m128i);
                let v2 = _mm_loadu_si128(src.as_ptr().add(hrow + i + 2) as *const __m128i);
                let v3 = _mm_loadu_si128(src.as_ptr().add(hrow + i + 3) as *const __m128i);
                let v4 = _mm_loadu_si128(src.as_ptr().add(hrow + i + 4) as *const __m128i);
                let v5 = _mm_loadu_si128(src.as_ptr().add(hrow + i + 5) as *const __m128i);
                let v6 = _mm_loadu_si128(src.as_ptr().add(hrow + i + 6) as *const __m128i);
                let v7 = _mm_loadu_si128(src.as_ptr().add(hrow + i + 7) as *const __m128i);
                let lo = hpel_core_sse2(
                    _mm_unpacklo_epi8(v0, zero),
                    _mm_unpacklo_epi8(v1, zero),
                    _mm_unpacklo_epi8(v2, zero),
                    _mm_unpacklo_epi8(v3, zero),
                    _mm_unpacklo_epi8(v4, zero),
                    _mm_unpacklo_epi8(v5, zero),
                    _mm_unpacklo_epi8(v6, zero),
                    _mm_unpacklo_epi8(v7, zero),
                );
                let hi = hpel_core_sse2(
                    _mm_unpackhi_epi8(v0, zero),
                    _mm_unpackhi_epi8(v1, zero),
                    _mm_unpackhi_epi8(v2, zero),
                    _mm_unpackhi_epi8(v3, zero),
                    _mm_unpackhi_epi8(v4, zero),
                    _mm_unpackhi_epi8(v5, zero),
                    _mm_unpackhi_epi8(v6, zero),
                    _mm_unpackhi_epi8(v7, zero),
                );
                let p = _mm_packus_epi16(lo, hi);
                _mm_storeu_si128(dsth.as_mut_ptr().add(vrow + i) as *mut __m128i, p);
                i += 16;
            }
            while i < width {
                dsth[vrow + i] = hpel_row(src, hrow + i);
                i += 1;
            }
        }
    }
}

/// `ff_add_dirac_obmc8_sse2` (8 pixels: `movh` + `punpcklbw` + `pmullw` +
/// `paddw`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_dirac_obmc8_sse2(
    dst: &mut [u16],
    src: &[u8],
    stride: usize,
    obmc_weight: &[u8],
    yblen: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2. dst covers (yblen-1)*stride + 8 u16
    // elements, src the same in bytes, obmc (yblen-1)*32 + 8 bytes.
    unsafe {
        let zero = _mm_setzero_si128();
        for y in 0..yblen {
            let drow = y * stride;
            let srow = y * stride;
            let orow = y * 32;
            let s = _mm_loadl_epi64(src.as_ptr().add(srow) as *const __m128i);
            let s = _mm_unpacklo_epi8(s, zero);
            let w = _mm_loadl_epi64(obmc_weight.as_ptr().add(orow) as *const __m128i);
            let w = _mm_unpacklo_epi8(w, zero);
            let p = _mm_mullo_epi16(s, w);
            let d = _mm_loadu_si128(dst.as_ptr().add(drow) as *const __m128i);
            let r = _mm_add_epi16(p, d);
            _mm_storeu_si128(dst.as_mut_ptr().add(drow) as *mut __m128i, r);
        }
    }
}

/// `ff_add_dirac_obmc16_sse2` (16 pixels, two 8-lane halves).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_dirac_obmc16_sse2(
    dst: &mut [u16],
    src: &[u8],
    stride: usize,
    obmc_weight: &[u8],
    yblen: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2. Buffer contracts as in
    // `add_dirac_obmc8_sse2` with 16 elements/bytes.
    unsafe {
        let zero = _mm_setzero_si128();
        for y in 0..yblen {
            let drow = y * stride;
            let srow = y * stride;
            let orow = y * 32;
            let s = _mm_loadu_si128(src.as_ptr().add(srow) as *const __m128i);
            let w = _mm_loadu_si128(obmc_weight.as_ptr().add(orow) as *const __m128i);
            let s_lo = _mm_unpacklo_epi8(s, zero);
            let s_hi = _mm_unpackhi_epi8(s, zero);
            let w_lo = _mm_unpacklo_epi8(w, zero);
            let w_hi = _mm_unpackhi_epi8(w, zero);
            let p_lo = _mm_mullo_epi16(s_lo, w_lo);
            let p_hi = _mm_mullo_epi16(s_hi, w_hi);
            let d_lo = _mm_loadu_si128(dst.as_ptr().add(drow) as *const __m128i);
            let d_hi = _mm_loadu_si128(dst.as_ptr().add(drow + 8) as *const __m128i);
            let r_lo = _mm_add_epi16(p_lo, d_lo);
            let r_hi = _mm_add_epi16(p_hi, d_hi);
            _mm_storeu_si128(dst.as_mut_ptr().add(drow) as *mut __m128i, r_lo);
            _mm_storeu_si128(dst.as_mut_ptr().add(drow + 8) as *mut __m128i, r_hi);
        }
    }
}

/// `ff_add_dirac_obmc32_sse2` (32 pixels, two 16-pixel rows of the 16-wide
/// kernel).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_dirac_obmc32_sse2(
    dst: &mut [u16],
    src: &[u8],
    stride: usize,
    obmc_weight: &[u8],
    yblen: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2. Buffer contracts as in
    // `add_dirac_obmc8_sse2` with 32 elements/bytes.
    unsafe {
        let zero = _mm_setzero_si128();
        for y in 0..yblen {
            let drow = y * stride;
            let srow = y * stride;
            let orow = y * 32;
            for x in (0..32).step_by(16) {
                let s = _mm_loadu_si128(src.as_ptr().add(srow + x) as *const __m128i);
                let w = _mm_loadu_si128(obmc_weight.as_ptr().add(orow + x) as *const __m128i);
                let s_lo = _mm_unpacklo_epi8(s, zero);
                let s_hi = _mm_unpackhi_epi8(s, zero);
                let w_lo = _mm_unpacklo_epi8(w, zero);
                let w_hi = _mm_unpackhi_epi8(w, zero);
                let p_lo = _mm_mullo_epi16(s_lo, w_lo);
                let p_hi = _mm_mullo_epi16(s_hi, w_hi);
                let d_lo = _mm_loadu_si128(dst.as_ptr().add(drow + x) as *const __m128i);
                let d_hi = _mm_loadu_si128(dst.as_ptr().add(drow + x + 8) as *const __m128i);
                let r_lo = _mm_add_epi16(p_lo, d_lo);
                let r_hi = _mm_add_epi16(p_hi, d_hi);
                _mm_storeu_si128(dst.as_mut_ptr().add(drow + x) as *mut __m128i, r_lo);
                _mm_storeu_si128(dst.as_mut_ptr().add(drow + x + 8) as *mut __m128i, r_hi);
            }
        }
    }
}

/// `ff_put_signed_rect_clamped_sse2` (8-bit): 16 i16 per iteration via
/// `packsswb` (saturate i16 -> i8) then `paddb 0x80`, exactly like the asm.
/// The `packsswb`-first order matters: `paddw 128` + `packuswb` would wrap
/// in i16 for `src >= 32640` (src+128 > i16::MAX) and diverge from the C
/// `av_clip_uint8(src + 128)` (int arithmetic). Writes only the C
/// reference's `roundup4(width)` bytes (the asm's `roundup16` over-write is
/// intentionally not reproduced).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn put_signed_rect_clamped_8bit_sse2(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2. dst covers (height-1)*dst_stride +
    // roundup4(width) bytes, src the same in i16 samples (2 bytes each).
    unsafe {
        let n4 = (width + 3) & !3;
        let bias = _mm_set1_epi8(0x80u8 as i8);
        for y in 0..height {
            let drow = y * dst_stride;
            let srow = y * src_stride;
            let mut i = 0usize;
            while i + 16 <= n4 {
                let a = _mm_loadu_si128(src.as_ptr().add(srow + 2 * i) as *const __m128i);
                let b = _mm_loadu_si128(src.as_ptr().add(srow + 2 * i + 16) as *const __m128i);
                let p = _mm_packs_epi16(a, b);
                let p = _mm_add_epi8(p, bias);
                _mm_storeu_si128(dst.as_mut_ptr().add(drow + i) as *mut __m128i, p);
                i += 16;
            }
            while i < n4 {
                let v = i16::from_ne_bytes([src[srow + 2 * i], src[srow + 2 * i + 1]]) as i32;
                dst[drow + i] = clip_uint8(v + 128);
                i += 1;
            }
        }
    }
}

/// `ff_add_rect_clamped_sse2`: 8 pixels per iteration. The `(src+32)>>6`
/// and the final add run in 32-bit lanes so the full u16/i16 input domain
/// matches the C reference (the asm's 16-bit lanes wrap).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_rect_clamped_sse2(
    dst: &mut [u8],
    stride: usize,
    src: &[u16],
    idwt: &[i16],
    idwt_stride: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2. dst covers (height-1)*stride +
    // roundup2(width) bytes; src/idwt the same in u16/i16 elements.
    unsafe {
        let n2 = (width + 1) & !1;
        let zero = _mm_setzero_si128();
        let c32 = _mm_set1_epi32(32);
        for y in 0..height {
            let drow = y * stride;
            let srow = y * stride;
            let irow = y * idwt_stride;
            let mut i = 0usize;
            while i + 8 <= n2 {
                let s = _mm_loadu_si128(src.as_ptr().add(srow + i) as *const __m128i);
                let w = _mm_loadu_si128(idwt.as_ptr().add(irow + i) as *const __m128i);
                let s_lo = _mm_unpacklo_epi16(s, zero);
                let s_hi = _mm_unpackhi_epi16(s, zero);
                let s_lo = _mm_srli_epi32::<6>(_mm_add_epi32(s_lo, c32));
                let s_hi = _mm_srli_epi32::<6>(_mm_add_epi32(s_hi, c32));
                let w_lo = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(w, w));
                let w_hi = _mm_srai_epi32::<16>(_mm_unpackhi_epi16(w, w));
                let r_lo = _mm_add_epi32(s_lo, w_lo);
                let r_hi = _mm_add_epi32(s_hi, w_hi);
                let p = _mm_packs_epi32(r_lo, r_hi);
                let b = _mm_packus_epi16(p, p);
                _mm_storel_epi64(dst.as_mut_ptr().add(drow + i) as *mut __m128i, b);
                i += 8;
            }
            while i < n2 {
                let s = src[srow + i] as i32;
                let w = idwt[irow + i] as i32;
                dst[drow + i] = clip_uint8(((s + 32) >> 6) + w);
                i += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SSE4.1 (+SSSE3) kernels
// ---------------------------------------------------------------------------

/// `ff_dequant_subband_32_sse4`: 4 i32 per iteration
/// (`pabsd`/`pmulld`/`paddd`/`psrld 2`/`psignd`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3,sse4.1")]
unsafe fn dequant_subband_int32_sse4(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    qf: i32,
    qs: i32,
    tot_v: usize,
    tot_h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1+SSSE3. src covers tot_v*tot_h i32,
    // dst (tot_v-1)*stride + tot_h*4 bytes.
    unsafe {
        let cqf = _mm_set1_epi32(qf);
        let cqs = _mm_set1_epi32(qs);
        for y in 0..tot_v {
            let srow = y * tot_h * 4;
            let drow = y * stride;
            let mut i = 0usize;
            while i + 4 <= tot_h {
                let c = _mm_loadu_si128(src.as_ptr().add(srow + 4 * i) as *const __m128i);
                let a = _mm_abs_epi32(c);
                let m = _mm_mullo_epi32(a, cqf);
                let m = _mm_add_epi32(m, cqs);
                let m = _mm_srli_epi32::<2>(m);
                let r = _mm_sign_epi32(m, c);
                _mm_storeu_si128(dst.as_mut_ptr().add(drow + 4 * i) as *mut __m128i, r);
                i += 4;
            }
            while i < tot_h {
                let c = i32::from_ne_bytes([
                    src[srow + 4 * i],
                    src[srow + 4 * i + 1],
                    src[srow + 4 * i + 2],
                    src[srow + 4 * i + 3],
                ]);
                let out = dequant_one_i32(c, qf, qs);
                dst[drow + 4 * i..drow + 4 * i + 4].copy_from_slice(&out.to_ne_bytes());
                i += 1;
            }
        }
    }
}

/// `ff_put_signed_rect_clamped_10_sse4` generalized to `px` = 10/12:
/// 8 i32 per iteration (`paddd bias`/`packusdw`/`pminuw`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn put_signed_rect_clamped_px_sse4(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    px: u32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1. Buffer contracts as in the scalar
    // reference (roundup4(width) samples per row).
    unsafe {
        let n4 = (width + 3) & !3;
        let bias = _mm_set1_epi32((1u32 << (px - 1)) as i32);
        let clip = _mm_set1_epi16(((1u32 << px) - 1) as i16);
        for y in 0..height {
            let drow = y * dst_stride;
            let srow = y * src_stride;
            let mut i = 0usize;
            while i + 8 <= n4 {
                let a = _mm_loadu_si128(src.as_ptr().add(srow + 4 * i) as *const __m128i);
                let b = _mm_loadu_si128(src.as_ptr().add(srow + 4 * i + 16) as *const __m128i);
                let a = _mm_add_epi32(a, bias);
                let b = _mm_add_epi32(b, bias);
                let p = _mm_packus_epi32(a, b);
                let p = _mm_min_epu16(p, clip);
                _mm_storeu_si128(dst.as_mut_ptr().add(drow + 2 * i) as *mut __m128i, p);
                i += 8;
            }
            while i < n4 {
                let v = i32::from_ne_bytes([
                    src[srow + 4 * i],
                    src[srow + 4 * i + 1],
                    src[srow + 4 * i + 2],
                    src[srow + 4 * i + 3],
                ]);
                let out = clip_uintp2(v.wrapping_add((1u32 << (px - 1)) as i32), px);
                dst[drow + 2 * i..drow + 2 * i + 2].copy_from_slice(&out.to_ne_bytes());
                i += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 kernels
// ---------------------------------------------------------------------------

/// The 8-tap core on 16 unpacked u16 lanes (per-128-bit-lane halves of a
/// 32-byte block). Same algebra as `hpel_core_sse2`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hpel_core_avx2(
    v0: __m256i,
    v1: __m256i,
    v2: __m256i,
    v3: __m256i,
    v4: __m256i,
    v5: __m256i,
    v6: __m256i,
    v7: __m256i,
) -> __m256i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; pure register operations.
    unsafe {
        let seven = _mm256_set1_epi16(7);
        let three = _mm256_set1_epi16(3);
        let mut a = _mm256_add_epi16(v3, v4);
        a = _mm256_mullo_epi16(a, seven);
        a = _mm256_add_epi16(a, _mm256_add_epi16(v1, v6));
        a = _mm256_mullo_epi16(a, three);
        a = _mm256_sub_epi16(a, _mm256_mullo_epi16(_mm256_add_epi16(v2, v5), seven));
        a = _mm256_sub_epi16(a, _mm256_add_epi16(v0, v7));
        _mm256_srai_epi16::<5>(_mm256_add_epi16(a, _mm256_set1_epi16(16)))
    }
}

/// AVX2 hpel filter: 32 columns per iteration. `_mm256_unpack{lo,hi}__epi8`
/// split each 32-byte block into pixels [0..8,16..24] / [8..16,24..32] and
/// `_mm256_packus_epi16` recombines them in order, so the stored bytes are
/// already in pixel order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dirac_hpel_filter_avx2(
    dsth: &mut [u8],
    dstv: &mut [u8],
    dstc: &mut [u8],
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 (runtime check). All loads/stores are
    // unaligned; every 32-byte access is guarded by `i + 32 <= n` and the
    // slice contracts match the scalar reference.
    unsafe {
        let zero = _mm256_setzero_si256();
        for y in 0..height {
            let vrow = y * stride;
            // vertical pass: width+8 output columns
            let n = width + 8;
            let mut i = 0usize;
            while i + 32 <= n {
                let v0 = _mm256_loadu_si256(src.as_ptr().add(vrow + i) as *const __m256i);
                let v1 = _mm256_loadu_si256(src.as_ptr().add(vrow + stride + i) as *const __m256i);
                let v2 = _mm256_loadu_si256(src.as_ptr().add(vrow + 2 * stride + i) as *const __m256i);
                let v3 = _mm256_loadu_si256(src.as_ptr().add(vrow + 3 * stride + i) as *const __m256i);
                let v4 = _mm256_loadu_si256(src.as_ptr().add(vrow + 4 * stride + i) as *const __m256i);
                let v5 = _mm256_loadu_si256(src.as_ptr().add(vrow + 5 * stride + i) as *const __m256i);
                let v6 = _mm256_loadu_si256(src.as_ptr().add(vrow + 6 * stride + i) as *const __m256i);
                let v7 = _mm256_loadu_si256(src.as_ptr().add(vrow + 7 * stride + i) as *const __m256i);
                let lo = hpel_core_avx2(
                    _mm256_unpacklo_epi8(v0, zero),
                    _mm256_unpacklo_epi8(v1, zero),
                    _mm256_unpacklo_epi8(v2, zero),
                    _mm256_unpacklo_epi8(v3, zero),
                    _mm256_unpacklo_epi8(v4, zero),
                    _mm256_unpacklo_epi8(v5, zero),
                    _mm256_unpacklo_epi8(v6, zero),
                    _mm256_unpacklo_epi8(v7, zero),
                );
                let hi = hpel_core_avx2(
                    _mm256_unpackhi_epi8(v0, zero),
                    _mm256_unpackhi_epi8(v1, zero),
                    _mm256_unpackhi_epi8(v2, zero),
                    _mm256_unpackhi_epi8(v3, zero),
                    _mm256_unpackhi_epi8(v4, zero),
                    _mm256_unpackhi_epi8(v5, zero),
                    _mm256_unpackhi_epi8(v6, zero),
                    _mm256_unpackhi_epi8(v7, zero),
                );
                let p = _mm256_packus_epi16(lo, hi);
                _mm256_storeu_si256(dstv.as_mut_ptr().add(vrow + i) as *mut __m256i, p);
                i += 32;
            }
            while i < n {
                dstv[vrow + i] = hpel_col(src, vrow + i, stride);
                i += 1;
            }
            // diagonal pass
            let mut i = 0usize;
            while i + 32 <= width {
                let v0 = _mm256_loadu_si256(dstv.as_ptr().add(vrow + i) as *const __m256i);
                let v1 = _mm256_loadu_si256(dstv.as_ptr().add(vrow + i + 1) as *const __m256i);
                let v2 = _mm256_loadu_si256(dstv.as_ptr().add(vrow + i + 2) as *const __m256i);
                let v3 = _mm256_loadu_si256(dstv.as_ptr().add(vrow + i + 3) as *const __m256i);
                let v4 = _mm256_loadu_si256(dstv.as_ptr().add(vrow + i + 4) as *const __m256i);
                let v5 = _mm256_loadu_si256(dstv.as_ptr().add(vrow + i + 5) as *const __m256i);
                let v6 = _mm256_loadu_si256(dstv.as_ptr().add(vrow + i + 6) as *const __m256i);
                let v7 = _mm256_loadu_si256(dstv.as_ptr().add(vrow + i + 7) as *const __m256i);
                let lo = hpel_core_avx2(
                    _mm256_unpacklo_epi8(v0, zero),
                    _mm256_unpacklo_epi8(v1, zero),
                    _mm256_unpacklo_epi8(v2, zero),
                    _mm256_unpacklo_epi8(v3, zero),
                    _mm256_unpacklo_epi8(v4, zero),
                    _mm256_unpacklo_epi8(v5, zero),
                    _mm256_unpacklo_epi8(v6, zero),
                    _mm256_unpacklo_epi8(v7, zero),
                );
                let hi = hpel_core_avx2(
                    _mm256_unpackhi_epi8(v0, zero),
                    _mm256_unpackhi_epi8(v1, zero),
                    _mm256_unpackhi_epi8(v2, zero),
                    _mm256_unpackhi_epi8(v3, zero),
                    _mm256_unpackhi_epi8(v4, zero),
                    _mm256_unpackhi_epi8(v5, zero),
                    _mm256_unpackhi_epi8(v6, zero),
                    _mm256_unpackhi_epi8(v7, zero),
                );
                let p = _mm256_packus_epi16(lo, hi);
                _mm256_storeu_si256(dstc.as_mut_ptr().add(vrow + i) as *mut __m256i, p);
                i += 32;
            }
            while i < width {
                dstc[vrow + i] = hpel_row(dstv, vrow + i);
                i += 1;
            }
            // horizontal pass
            let hrow = (y + 3) * stride;
            let mut i = 0usize;
            while i + 32 <= width {
                let v0 = _mm256_loadu_si256(src.as_ptr().add(hrow + i) as *const __m256i);
                let v1 = _mm256_loadu_si256(src.as_ptr().add(hrow + i + 1) as *const __m256i);
                let v2 = _mm256_loadu_si256(src.as_ptr().add(hrow + i + 2) as *const __m256i);
                let v3 = _mm256_loadu_si256(src.as_ptr().add(hrow + i + 3) as *const __m256i);
                let v4 = _mm256_loadu_si256(src.as_ptr().add(hrow + i + 4) as *const __m256i);
                let v5 = _mm256_loadu_si256(src.as_ptr().add(hrow + i + 5) as *const __m256i);
                let v6 = _mm256_loadu_si256(src.as_ptr().add(hrow + i + 6) as *const __m256i);
                let v7 = _mm256_loadu_si256(src.as_ptr().add(hrow + i + 7) as *const __m256i);
                let lo = hpel_core_avx2(
                    _mm256_unpacklo_epi8(v0, zero),
                    _mm256_unpacklo_epi8(v1, zero),
                    _mm256_unpacklo_epi8(v2, zero),
                    _mm256_unpacklo_epi8(v3, zero),
                    _mm256_unpacklo_epi8(v4, zero),
                    _mm256_unpacklo_epi8(v5, zero),
                    _mm256_unpacklo_epi8(v6, zero),
                    _mm256_unpacklo_epi8(v7, zero),
                );
                let hi = hpel_core_avx2(
                    _mm256_unpackhi_epi8(v0, zero),
                    _mm256_unpackhi_epi8(v1, zero),
                    _mm256_unpackhi_epi8(v2, zero),
                    _mm256_unpackhi_epi8(v3, zero),
                    _mm256_unpackhi_epi8(v4, zero),
                    _mm256_unpackhi_epi8(v5, zero),
                    _mm256_unpackhi_epi8(v6, zero),
                    _mm256_unpackhi_epi8(v7, zero),
                );
                let p = _mm256_packus_epi16(lo, hi);
                _mm256_storeu_si256(dsth.as_mut_ptr().add(vrow + i) as *mut __m256i, p);
                i += 32;
            }
            while i < width {
                dsth[vrow + i] = hpel_row(src, hrow + i);
                i += 1;
            }
        }
    }
}

/// Pack 8 i32 lanes (each already in `[0, 255]`) into the low 8 bytes of a
/// `__m128i`, in lane order.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn pack_u8x8(v: __m256i) -> __m128i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and values in [0,255]; the
    // packus saturating steps are then exact.
    unsafe {
        let p = _mm256_packus_epi32(v, v);
        let p = _mm256_permute4x64_epi64::<0xD8>(p);
        let lo = _mm256_castsi256_si128(p);
        let hi = _mm256_extracti128_si256::<1>(p);
        _mm_packus_epi16(lo, hi)
    }
}

/// AVX2 `PIXOP_BILINEAR` inner: 8 pixels per iteration, i32 lanes (the
/// products need 17+ bits). The average is computed on the untruncated
/// `>>4` value like the C `OP_AVG` macro, then truncated to u8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bilinear_avx2<const W: usize>(
    dst: &mut [u8],
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    w: &[u8; 4],
    stride: usize,
    h: usize,
    avg: bool,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; the planes and destination cover
    // (h-1)*stride + W bytes. All 8-byte loads are guarded by i + 8 <= W.
    unsafe {
        let w0 = _mm256_set1_epi32(w[0] as i32);
        let w1 = _mm256_set1_epi32(w[1] as i32);
        let w2 = _mm256_set1_epi32(w[2] as i32);
        let w3 = _mm256_set1_epi32(w[3] as i32);
        let eight = _mm256_set1_epi32(8);
        let one = _mm256_set1_epi32(1);
        let mask = _mm256_set1_epi32(0xFF);
        for y in 0..h {
            let row = y * stride;
            let mut i = 0usize;
            while i + 8 <= W {
                let a = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s0.as_ptr().add(row + i) as *const __m128i));
                let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s1.as_ptr().add(row + i) as *const __m128i));
                let c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s2.as_ptr().add(row + i) as *const __m128i));
                let d = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s3.as_ptr().add(row + i) as *const __m128i));
                let v = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(a, w0), _mm256_mullo_epi32(b, w1)),
                    _mm256_add_epi32(_mm256_mullo_epi32(c, w2), _mm256_mullo_epi32(d, w3)),
                );
                let v = _mm256_srai_epi32::<4>(_mm256_add_epi32(v, eight));
                let v = if avg {
                    let dd = _mm256_cvtepu8_epi32(_mm_loadl_epi64(dst.as_ptr().add(row + i) as *const __m128i));
                    _mm256_srai_epi32::<1>(_mm256_add_epi32(_mm256_add_epi32(v, dd), one))
                } else {
                    v
                };
                let v = _mm256_and_si256(v, mask);
                let bytes = pack_u8x8(v);
                _mm_storel_epi64(dst.as_mut_ptr().add(row + i) as *mut __m128i, bytes);
                i += 8;
            }
            while i < W {
                let v = (s0[row + i] as i32 * w[0] as i32
                    + s1[row + i] as i32 * w[1] as i32
                    + s2[row + i] as i32 * w[2] as i32
                    + s3[row + i] as i32 * w[3] as i32
                    + 8)
                    >> 4;
                if avg {
                    dst[row + i] = ((dst[row + i] as i32 + v + 1) >> 1) as u8;
                } else {
                    dst[row + i] = v as u8;
                }
                i += 1;
            }
        }
    }
}

/// AVX2 `weight_dirac_pixels{W}_c` inner: 8 pixels per iteration, i32
/// lanes (block*weight needs more than 16 bits). Writes `W+1` bytes/row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weight_avx2<const W: usize>(
    block: &mut [u8],
    stride: usize,
    log2_denom: u32,
    weight: i32,
    h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; block covers (h-1)*stride + W + 1
    // bytes. log2_denom is 1..=31 (shift counts defined).
    unsafe {
        let n = W + 1;
        let w = _mm256_set1_epi32(weight);
        let bias = _mm256_set1_epi32(1i32 << (log2_denom - 1));
        let shift = _mm_cvtsi32_si128(log2_denom as i32);
        let c255 = _mm256_set1_epi32(255);
        let zero = _mm256_setzero_si256();
        for y in 0..h {
            let row = y * stride;
            let mut i = 0usize;
            while i + 8 <= n {
                let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(block.as_ptr().add(row + i) as *const __m128i));
                let v = _mm256_mullo_epi32(b, w);
                let v = _mm256_add_epi32(v, bias);
                let v = _mm256_sra_epi32(v, shift);
                let v = _mm256_max_epi32(_mm256_min_epi32(v, c255), zero);
                let bytes = pack_u8x8(v);
                _mm_storel_epi64(block.as_mut_ptr().add(row + i) as *mut __m128i, bytes);
                i += 8;
            }
            while i < n {
                let v = block[row + i] as i32;
                block[row + i] =
                    clip_uint8(v.wrapping_mul(weight).wrapping_add(1i32 << (log2_denom - 1)) >> log2_denom);
                i += 1;
            }
        }
    }
}

/// AVX2 `biweight_dirac_pixels{W}_c` inner: 8 pixels per iteration, i32
/// lanes. Writes `W+1` bytes/row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn biweight_avx2<const W: usize>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    log2_denom: u32,
    weightd: i32,
    weights: i32,
    h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; dst/src cover (h-1)*stride + W + 1
    // bytes. log2_denom is 1..=31.
    unsafe {
        let n = W + 1;
        let w_s = _mm256_set1_epi32(weights);
        let w_d = _mm256_set1_epi32(weightd);
        let bias = _mm256_set1_epi32(1i32 << (log2_denom - 1));
        let shift = _mm_cvtsi32_si128(log2_denom as i32);
        let c255 = _mm256_set1_epi32(255);
        let zero = _mm256_setzero_si256();
        for y in 0..h {
            let row = y * stride;
            let mut i = 0usize;
            while i + 8 <= n {
                let s = _mm256_cvtepu8_epi32(_mm_loadl_epi64(src.as_ptr().add(row + i) as *const __m128i));
                let d = _mm256_cvtepu8_epi32(_mm_loadl_epi64(dst.as_ptr().add(row + i) as *const __m128i));
                let v = _mm256_add_epi32(_mm256_mullo_epi32(s, w_s), _mm256_mullo_epi32(d, w_d));
                let v = _mm256_add_epi32(v, bias);
                let v = _mm256_sra_epi32(v, shift);
                let v = _mm256_max_epi32(_mm256_min_epi32(v, c255), zero);
                let bytes = pack_u8x8(v);
                _mm_storel_epi64(dst.as_mut_ptr().add(row + i) as *mut __m128i, bytes);
                i += 8;
            }
            while i < n {
                let d = dst[row + i] as i32;
                let s = src[row + i] as i32;
                let sum = s
                    .wrapping_mul(weights)
                    .wrapping_add(d.wrapping_mul(weightd))
                    .wrapping_add(1i32 << (log2_denom - 1));
                dst[row + i] = clip_uint8(sum >> log2_denom);
                i += 1;
            }
        }
    }
}

/// `ff_add_dirac_obmc16_sse2` AVX2 sibling: 16 pixels = one ymm of u16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_dirac_obmc16_avx2(
    dst: &mut [u16],
    src: &[u8],
    stride: usize,
    obmc_weight: &[u8],
    yblen: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. dst covers (yblen-1)*stride + 16 u16
    // elements, src the same in bytes, obmc (yblen-1)*32 + 16 bytes.
    unsafe {
        for y in 0..yblen {
            let drow = y * stride;
            let srow = y * stride;
            let orow = y * 32;
            let s = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().add(srow) as *const __m128i));
            let w = _mm256_cvtepu8_epi16(_mm_loadu_si128(obmc_weight.as_ptr().add(orow) as *const __m128i));
            let p = _mm256_mullo_epi16(s, w);
            let d = _mm256_loadu_si256(dst.as_ptr().add(drow) as *const __m256i);
            let r = _mm256_add_epi16(p, d);
            _mm256_storeu_si256(dst.as_mut_ptr().add(drow) as *mut __m256i, r);
        }
    }
}

/// `ff_add_dirac_obmc32_sse2` AVX2 sibling: 32 pixels = two ymm of u16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_dirac_obmc32_avx2(
    dst: &mut [u16],
    src: &[u8],
    stride: usize,
    obmc_weight: &[u8],
    yblen: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. dst covers (yblen-1)*stride + 32 u16
    // elements, src the same in bytes, obmc (yblen-1)*32 + 32 bytes.
    unsafe {
        for y in 0..yblen {
            let drow = y * stride;
            let srow = y * stride;
            let orow = y * 32;
            for x in (0..32).step_by(16) {
                let s = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().add(srow + x) as *const __m128i));
                let w = _mm256_cvtepu8_epi16(_mm_loadu_si128(obmc_weight.as_ptr().add(orow + x) as *const __m128i));
                let p = _mm256_mullo_epi16(s, w);
                let d = _mm256_loadu_si256(dst.as_ptr().add(drow + x) as *const __m256i);
                let r = _mm256_add_epi16(p, d);
                _mm256_storeu_si256(dst.as_mut_ptr().add(drow + x) as *mut __m256i, r);
            }
        }
    }
}

/// `ff_put_signed_rect_clamped_sse2` AVX2 sibling: 32 i16 per iteration,
/// `packsswb` + `paddb 0x80` (see the SSE2 kernel for why the saturate-
/// first order is required).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_signed_rect_clamped_8bit_avx2(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. Buffer contracts as in the SSE2
    // kernel; every 64-byte load is guarded by i + 32 <= n4.
    unsafe {
        let n4 = (width + 3) & !3;
        let bias = _mm256_set1_epi8(0x80u8 as i8);
        for y in 0..height {
            let drow = y * dst_stride;
            let srow = y * src_stride;
            let mut i = 0usize;
            while i + 32 <= n4 {
                let a = _mm256_loadu_si256(src.as_ptr().add(srow + 2 * i) as *const __m256i);
                let b = _mm256_loadu_si256(src.as_ptr().add(srow + 2 * i + 32) as *const __m256i);
                let p = _mm256_packs_epi16(a, b);
                let p = _mm256_permute4x64_epi64::<0xD8>(p);
                let p = _mm256_add_epi8(p, bias);
                _mm256_storeu_si256(dst.as_mut_ptr().add(drow + i) as *mut __m256i, p);
                i += 32;
            }
            while i < n4 {
                let v = i16::from_ne_bytes([src[srow + 2 * i], src[srow + 2 * i + 1]]) as i32;
                dst[drow + i] = clip_uint8(v + 128);
                i += 1;
            }
        }
    }
}

/// `ff_put_signed_rect_clamped_10_sse4` AVX2 sibling: 16 i32 per
/// iteration (`packusdw` + `permute4x64` + `pminuw`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_signed_rect_clamped_px_avx2(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    px: u32,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. Buffer contracts as in the scalar
    // reference; every 64-byte load is guarded by i + 16 <= n4.
    unsafe {
        let n4 = (width + 3) & !3;
        let bias = _mm256_set1_epi32((1u32 << (px - 1)) as i32);
        let clip = _mm256_set1_epi16(((1u32 << px) - 1) as i16);
        for y in 0..height {
            let drow = y * dst_stride;
            let srow = y * src_stride;
            let mut i = 0usize;
            while i + 16 <= n4 {
                let a = _mm256_loadu_si256(src.as_ptr().add(srow + 4 * i) as *const __m256i);
                let b = _mm256_loadu_si256(src.as_ptr().add(srow + 4 * i + 32) as *const __m256i);
                let a = _mm256_add_epi32(a, bias);
                let b = _mm256_add_epi32(b, bias);
                let p = _mm256_packus_epi32(a, b);
                let p = _mm256_permute4x64_epi64::<0xD8>(p);
                let p = _mm256_min_epu16(p, clip);
                _mm256_storeu_si256(dst.as_mut_ptr().add(drow + 2 * i) as *mut __m256i, p);
                i += 16;
            }
            while i < n4 {
                let v = i32::from_ne_bytes([
                    src[srow + 4 * i],
                    src[srow + 4 * i + 1],
                    src[srow + 4 * i + 2],
                    src[srow + 4 * i + 3],
                ]);
                let out = clip_uintp2(v.wrapping_add((1u32 << (px - 1)) as i32), px);
                dst[drow + 2 * i..drow + 2 * i + 2].copy_from_slice(&out.to_ne_bytes());
                i += 1;
            }
        }
    }
}

/// `ff_add_rect_clamped_sse2` AVX2 sibling: 16 pixels per iteration, all
/// arithmetic in i32 lanes (matches the C for the full input domain).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_rect_clamped_avx2(
    dst: &mut [u8],
    stride: usize,
    src: &[u16],
    idwt: &[i16],
    idwt_stride: usize,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. Buffer contracts as in the scalar
    // reference; every 32-byte load is guarded by i + 16 <= n2.
    unsafe {
        let n2 = (width + 1) & !1;
        let c32 = _mm256_set1_epi32(32);
        for y in 0..height {
            let drow = y * stride;
            let srow = y * stride;
            let irow = y * idwt_stride;
            let mut i = 0usize;
            while i + 16 <= n2 {
                let s = _mm256_loadu_si256(src.as_ptr().add(srow + i) as *const __m256i);
                let w = _mm256_loadu_si256(idwt.as_ptr().add(irow + i) as *const __m256i);
                let s_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(s));
                let s_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(s));
                let s_lo = _mm256_srli_epi32::<6>(_mm256_add_epi32(s_lo, c32));
                let s_hi = _mm256_srli_epi32::<6>(_mm256_add_epi32(s_hi, c32));
                let w_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w));
                let w_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(w));
                let r_lo = _mm256_add_epi32(s_lo, w_lo);
                let r_hi = _mm256_add_epi32(s_hi, w_hi);
                // packusdw gives u16 in [0, 65535]; a value >= 32768 would
                // read back as NEGATIVE i16 in the following packuswb and
                // saturate to 0 instead of 255, so clamp to 255 with an
                // UNSIGNED min first (matches av_clip_uint8 for the full
                // input domain).
                let p = _mm256_packus_epi32(r_lo, r_hi);
                let p = _mm256_permute4x64_epi64::<0xD8>(p);
                let p = _mm256_min_epu16(p, _mm256_set1_epi16(255));
                let lo = _mm256_castsi256_si128(p);
                let hi = _mm256_extracti128_si256::<1>(p);
                let b = _mm_packus_epi16(lo, hi);
                _mm_storeu_si128(dst.as_mut_ptr().add(drow + i) as *mut __m128i, b);
                i += 16;
            }
            while i < n2 {
                let s = src[srow + i] as i32;
                let w = idwt[irow + i] as i32;
                dst[drow + i] = clip_uint8(((s + 32) >> 6) + w);
                i += 1;
            }
        }
    }
}

/// `dequant_subband_int16_t_c` AVX2 sibling: 8 i16 per iteration, computed
/// in i32 lanes and truncated back with a `0xFFFF` mask + `packusdw` (the
/// C assigns the 32-bit result to `int16_t`, i.e. truncation, not
/// saturation).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequant_subband_int16_avx2(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    qf: i32,
    qs: i32,
    tot_v: usize,
    tot_h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. src covers tot_v*tot_h i16, dst
    // (tot_v-1)*stride + tot_h*2 bytes.
    unsafe {
        let cqf = _mm256_set1_epi32(qf);
        let cqs = _mm256_set1_epi32(qs);
        let mask16 = _mm256_set1_epi32(0xFFFF);
        for y in 0..tot_v {
            let srow = y * tot_h * 2;
            let drow = y * stride;
            let mut i = 0usize;
            while i + 8 <= tot_h {
                let c = _mm_loadu_si128(src.as_ptr().add(srow + 2 * i) as *const __m128i);
                let c32 = _mm256_cvtepi16_epi32(c);
                let a = _mm256_abs_epi32(c32);
                let m = _mm256_mullo_epi32(a, cqf);
                let m = _mm256_add_epi32(m, cqs);
                let m = _mm256_srli_epi32::<2>(m);
                let r = _mm256_sign_epi32(m, c32);
                let r = _mm256_and_si256(r, mask16);
                let p = _mm256_packus_epi32(r, r);
                let lo = _mm256_castsi256_si128(p);
                let hi = _mm256_extracti128_si256::<1>(p);
                let o = _mm_unpacklo_epi64(lo, hi);
                _mm_storeu_si128(dst.as_mut_ptr().add(drow + 2 * i) as *mut __m128i, o);
                i += 8;
            }
            while i < tot_h {
                let c = i16::from_ne_bytes([src[srow + 2 * i], src[srow + 2 * i + 1]]) as i32;
                let out = dequant_one_i16(c, qf, qs);
                dst[drow + 2 * i..drow + 2 * i + 2].copy_from_slice(&out.to_ne_bytes());
                i += 1;
            }
        }
    }
}

/// `ff_dequant_subband_32_sse4` AVX2 sibling: 8 i32 per iteration.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequant_subband_int32_avx2(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    qf: i32,
    qs: i32,
    tot_v: usize,
    tot_h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2. src covers tot_v*tot_h i32, dst
    // (tot_v-1)*stride + tot_h*4 bytes.
    unsafe {
        let cqf = _mm256_set1_epi32(qf);
        let cqs = _mm256_set1_epi32(qs);
        for y in 0..tot_v {
            let srow = y * tot_h * 4;
            let drow = y * stride;
            let mut i = 0usize;
            while i + 8 <= tot_h {
                let c = _mm256_loadu_si256(src.as_ptr().add(srow + 4 * i) as *const __m256i);
                let a = _mm256_abs_epi32(c);
                let m = _mm256_mullo_epi32(a, cqf);
                let m = _mm256_add_epi32(m, cqs);
                let m = _mm256_srli_epi32::<2>(m);
                let r = _mm256_sign_epi32(m, c);
                _mm256_storeu_si256(dst.as_mut_ptr().add(drow + 4 * i) as *mut __m256i, r);
                i += 8;
            }
            while i < tot_h {
                let c = i32::from_ne_bytes([
                    src[srow + 4 * i],
                    src[srow + 4 * i + 1],
                    src[srow + 4 * i + 2],
                    src[srow + 4 * i + 3],
                ]);
                let out = dequant_one_i32(c, qf, qs);
                dst[drow + 4 * i..drow + 4 * i + 4].copy_from_slice(&out.to_ne_bytes());
                i += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// unit tests (known answers; the exhaustive differential oracle lives in
// tests/oracle_simd_diracdsp.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }

    fn fill_u8(buf: &mut [u8], state: &mut u32) {
        for v in buf.iter_mut() {
            *v = (lcg_next(state) & 0xFF) as u8;
        }
    }

    #[test]
    fn hpel_dc_passthrough() {
        // 21*2 - 7*2 + 3*2 - 1*2 = 32 -> (32*c + 16) >> 5 = c for any c.
        let stride = 48usize;
        let width = 17usize;
        let height = 3usize;
        let src = vec![100u8; (height + 6) * stride + width + 8];
        let mut dsth = vec![0u8; (height - 1) * stride + width + 8];
        let mut dstv = vec![0u8; (height - 1) * stride + width + 8];
        let mut dstc = vec![0u8; (height - 1) * stride + width + 8];
        dirac_hpel_filter_scalar(&mut dsth, &mut dstv, &mut dstc, &src, stride, width, height);
        for y in 0..height {
            for x in 0..width {
                assert_eq!(dsth[y * stride + x], 100);
                assert_eq!(dstc[y * stride + x], 100);
            }
            for x in 0..width + 8 {
                assert_eq!(dstv[y * stride + x], 100);
            }
        }
        // dispatched must agree
        let mut dsth2 = vec![0u8; dsth.len()];
        let mut dstv2 = vec![0u8; dstv.len()];
        let mut dstc2 = vec![0u8; dstc.len()];
        dirac_hpel_filter(&mut dsth2, &mut dstv2, &mut dstc2, &src, stride, width, height);
        assert_eq!(dsth, dsth2);
        assert_eq!(dstv, dstv2);
        assert_eq!(dstc, dstc2);
    }

    #[test]
    fn hpel_random_matches_scalar() {
        let mut state = 0xDEADBEEFu32;
        for &width in &[1usize, 7, 8, 15, 16, 17, 31, 32, 33, 64] {
            for &height in &[1usize, 2, 3] {
                let stride = width + 13;
                let mut src = vec![0u8; (height + 6) * stride + width + 8];
                fill_u8(&mut src, &mut state);
                let mut a = (
                    vec![0u8; (height - 1) * stride + width + 8],
                    vec![0u8; (height - 1) * stride + width + 8],
                    vec![0u8; (height - 1) * stride + width + 8],
                );
                let mut b = (
                    vec![0u8; a.0.len()],
                    vec![0u8; a.1.len()],
                    vec![0u8; a.2.len()],
                );
                dirac_hpel_filter_scalar(&mut a.0, &mut a.1, &mut a.2, &src, stride, width, height);
                dirac_hpel_filter(&mut b.0, &mut b.1, &mut b.2, &src, stride, width, height);
                assert_eq!(a.0, b.0, "dsth w={width} h={height}");
                assert_eq!(a.1, b.1, "dstv w={width} h={height}");
                assert_eq!(a.2, b.2, "dstc w={width} h={height}");
            }
        }
    }

    #[test]
    fn put_signed_rect_clamped_8bit_known() {
        // The C x += 4 loop writes roundup4(10) = 12 samples, so 12 i16
        // inputs are required (the last two are over-writes).
        let src_i16: [i16; 12] = [-32768, -129, -128, -1, 0, 127, 128, 255, 256, 32767, 0, -128];
        let expect: [u8; 12] = [0, 0, 0, 127, 128, 255, 255, 255, 255, 255, 128, 0];
        let mut src = Vec::new();
        for v in src_i16 {
            src.extend_from_slice(&v.to_ne_bytes());
        }
        let mut dst = vec![0u8; 16];
        put_signed_rect_clamped_8bit_scalar(&mut dst, 16, &src, 24, 10, 1);
        assert_eq!(&dst[..12], &expect);
        let mut dst2 = vec![0u8; 16];
        put_signed_rect_clamped_8bit(&mut dst2, 16, &src, 24, 10, 1);
        assert_eq!(dst, dst2);
    }

    #[test]
    fn put_signed_rect_clamped_10bit_known() {
        // clip_uintp2(v + 512, 10); the add is unsigned 32-bit (C), so
        // i32::MAX wraps into the sign bit and clips to 0.
        let cases: [(i32, u16); 8] = [
            (i32::MIN, 0),
            (-513, 0),
            (-512, 0),
            (-511, 1),
            (0, 512),
            (511, 1023),
            (512, 1023),
            (i32::MAX, 0),
        ];
        let mut src = Vec::new();
        for (v, _) in cases {
            src.extend_from_slice(&v.to_ne_bytes());
        }
        let mut dst = vec![0u8; 32];
        put_signed_rect_clamped_10bit_scalar(&mut dst, 32, &src, 32, 8, 1);
        for (i, (_, e)) in cases.iter().enumerate() {
            assert_eq!(u16::from_ne_bytes([dst[2 * i], dst[2 * i + 1]]), *e);
        }
        let mut dst2 = vec![0u8; 32];
        put_signed_rect_clamped_10bit(&mut dst2, 32, &src, 32, 8, 1);
        assert_eq!(dst, dst2);
    }

    #[test]
    fn add_rect_clamped_known() {
        let src: [u16; 4] = [0, 4096, 65535, 65504];
        let idwt: [i16; 4] = [0, 10, -32768, 32767];
        // ((0+32)>>6)+0 = 0; ((4096+32)>>6)+10 = 64+10 = 74;
        // ((65535+32)>>6)-32768 = 1024-32768 <0 -> 0;
        // ((65504+32)>>6)+32767 = 1024+32767 -> 255.
        let expect: [u8; 4] = [0, 74, 0, 255];
        let mut dst = vec![0u8; 8];
        add_rect_clamped_scalar(&mut dst, 8, &src, &idwt, 4, 4, 1);
        assert_eq!(&dst[..4], &expect);
        let mut dst2 = vec![0u8; 8];
        add_rect_clamped(&mut dst2, 8, &src, &idwt, 4, 4, 1);
        assert_eq!(dst, dst2);
    }

    #[test]
    fn dequant_known() {
        // (|c|*qf + qs) >> 2, sign applied, truncated to the element width.
        assert_eq!(dequant_one_i16(0, 1, 0), 0);
        assert_eq!(dequant_one_i16(4, 1, 0), 1);
        assert_eq!(dequant_one_i16(-4, 1, 0), -1);
        assert_eq!(dequant_one_i16(3, 1, 0), 0);
        assert_eq!(dequant_one_i16(5, 3, 7), 5);
        assert_eq!(dequant_one_i16(-5, 3, 7), -5);
        assert_eq!(dequant_one_i32(i32::MIN, 1, 0), i32::MIN / 4);
        assert_eq!(dequant_one_i32(i32::MAX, 1, 0), i32::MAX / 4);
        // int16 truncation (C assigns the 32-bit result to int16_t):
        // 0x12345 >> 2 = 0x48D1 (fits), 0x40000 >> 2 = 0x10000 -> 0.
        assert_eq!(dequant_one_i16(0x12345, 1, 0), 0x48D1);
        assert_eq!(dequant_one_i16(0x40000, 1, 0), 0);
    }

    #[test]
    fn dequant_buffers_match() {
        let mut state = 0x12345678u32;
        for &(tot_v, tot_h) in &[(1usize, 1usize), (2, 3), (3, 8), (3, 9), (5, 17)] {
            for qf_qs in [(1i32, 0i32), (3, 7), (0, 0), (-1, 5)] {
                let mut src16 = vec![0u8; tot_v * tot_h * 2];
                fill_u8(&mut src16, &mut state);
                let mut src32 = vec![0u8; tot_v * tot_h * 4];
                fill_u8(&mut src32, &mut state);
                let mut d1 = vec![0u8; (tot_v - 1) * 64 + tot_h * 2];
                let mut d2 = vec![0u8; d1.len()];
                dequant_subband_int16_scalar(&src16, &mut d1, 64, qf_qs.0, qf_qs.1, tot_v, tot_h);
                dequant_subband_int16(&src16, &mut d2, 64, qf_qs.0, qf_qs.1, tot_v, tot_h);
                assert_eq!(d1, d2, "i16 v={tot_v} h={tot_h}");
                let mut e1 = vec![0u8; (tot_v - 1) * 64 + tot_h * 4];
                let mut e2 = vec![0u8; e1.len()];
                dequant_subband_int32_scalar(&src32, &mut e1, 64, qf_qs.0, qf_qs.1, tot_v, tot_h);
                dequant_subband_int32(&src32, &mut e2, 64, qf_qs.0, qf_qs.1, tot_v, tot_h);
                assert_eq!(e1, e2, "i32 v={tot_v} h={tot_h}");
            }
        }
    }

    #[test]
    fn obmc_known() {
        let mut dst = [0u16; 8];
        let src = [255u8; 8];
        let obmc = [255u8; 32];
        add_dirac_obmc8_scalar(&mut dst, &src, 8, &obmc, 1);
        assert_eq!(dst, [65025u16; 8]);
        let mut dst2 = [0u16; 8];
        add_dirac_obmc8(&mut dst2, &src, 8, &obmc, 1);
        assert_eq!(dst, dst2);
        // wrapping: 65535 + 65025 = 130560 mod 65536 = 65024
        let mut dst3 = [65535u16; 8];
        add_dirac_obmc8_scalar(&mut dst3, &src, 8, &obmc, 1);
        assert_eq!(dst3, [65024u16; 8]);
    }

    #[test]
    fn weight_biweight_known() {
        let mut block = [200u8; 9];
        weight_dirac_pixels8_scalar(&mut block, 9, 1, 1, 1);
        assert_eq!(block, [100u8; 9]); // (200*1 + 1) >> 1
        let mut block2 = [200u8; 9];
        weight_dirac_pixels8(&mut block2, 9, 1, 1, 1);
        assert_eq!(block, block2);
        let mut block3 = [200u8; 17];
        weight_dirac_pixels16_scalar(&mut block3, 17, 2, 3, 1);
        assert_eq!(block3, [150u8; 17]); // (600 + 2) >> 2
        let mut dst = [100u8; 9];
        let src = [100u8; 9];
        biweight_dirac_pixels8_scalar(&mut dst, &src, 9, 1, 1, 1, 1);
        assert_eq!(dst, [100u8; 9]); // (100 + 100 + 1) >> 1
        let mut dst2 = [100u8; 9];
        biweight_dirac_pixels8(&mut dst2, &src, 9, 1, 1, 1, 1);
        assert_eq!(dst, dst2);
    }

    #[test]
    fn bilinear_known() {
        let s = [100u8; 8];
        let w = [4u8, 4, 4, 4];
        let mut dst = [0u8; 8];
        put_dirac_pixels8_bilinear_scalar(&mut dst, &s, &s, &s, &s, &w, 8, 1);
        assert_eq!(dst, [100u8; 8]); // (400*4 + 8) >> 4
        let mut dst2 = [0u8; 8];
        put_dirac_pixels8_bilinear(&mut dst2, &s, &s, &s, &s, &w, 8, 1);
        assert_eq!(dst, dst2);
        let mut dst3 = [50u8; 8];
        avg_dirac_pixels8_bilinear_scalar(&mut dst3, &s, &s, &s, &s, &w, 8, 1);
        assert_eq!(dst3, [75u8; 8]); // (50 + 100 + 1) >> 1
        let mut dst4 = [50u8; 8];
        avg_dirac_pixels8_bilinear(&mut dst4, &s, &s, &s, &s, &w, 8, 1);
        assert_eq!(dst3, dst4);
    }
}
