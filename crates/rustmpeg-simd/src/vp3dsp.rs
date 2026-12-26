//! VP3 DSP kernels from `libavcodec/x86/vp3dsp.asm` (release/9.1).
//!
//! Ported kernels (upstream SSE2 symbols registered by
//! `ff_vp3dsp_init_x86()` in `libavcodec/x86/vp3dsp_init.c`):
//!
//! - `put_no_rnd_pixels_l2` ← `ff_vp3_put_no_rnd_pixels8_l2_sse2`:
//!   `dst[y][x] = (src1[y][x] + src2[y][x]) >> 1` for 8x`h` pixels.
//!   The asm implements floor averaging as complement → `pavgb` → complement
//!   (`PAVGB_NO_RND`); this port uses the same identity with `_mm256_avg_epu8`.
//!   C reference: `put_no_rnd_pixels_l2` in `libavcodec/vp3dsp.c` using
//!   `no_rnd_avg32`.
//! - `idct_dc_add` ← `ff_vp3_idct_dc_add_sse2`: `dc = (block[0] + 15) >> 5`,
//!   add `dc` clipped to `[0,255]` to the 8x8 destination block, zero
//!   `block[0]`.  C reference: `vp3_idct_dc_add_c`.
//! - `idct_put` ← `ff_vp3_idct_put_sse2`, C reference `vp3_idct_put_c` /
//!   `idct(..., type = 1)`: 8x8 integer IDCT writing the clipped block and
//!   zeroing all 64 coefficients.
//! - `idct_add` ← `ff_vp3_idct_add_sse2`, C reference `vp3_idct_add_c` /
//!   `idct(..., type = 2)`: the same transform added to the destination with
//!   clipping and zeroing the block.
//!
//! Bit-exactness notes (the traps of these kernels):
//! - The C IDCT macro `M(a,b)` is `((int)((unsigned)a * (b)) >> 16)`:
//!   the 32-bit product is taken modulo 2^32 *before* the arithmetic shift.
//!   The SSE2 asm instead uses `pmulhw` with signed 16-bit constants (the
//!   comments in the asm explicitly compensate for the `c - 65536` signed
//!   representation) and 16-bit saturating adds.  With out-of-range
//!   coefficients those 16-bit operations can saturate while C's `int`
//!   intermediates do not.  This port widens every intermediate to 32-bit
//!   lanes and uses `_mm256_mullo_epi32` + arithmetic shift by 16, which
//!   reproduces the C expression exactly for *all* `int16_t` inputs.  The
//!   first-pass results are truncated to `int16_t` between passes exactly
//!   like C's stores into `int16_t *ip`.
//! - The C IDCT has a fast path for zero AC rows/columns.  The port computes
//!   the same value branchlessly: for a zero AC vector the transform
//!   degenerates to the DC term, and the `+8` rounding plus `+16*128` type-1
//!   bias in the second pass equals the C fast path
//!   `128 + ((46341*ip[0] + (8<<16)) >> 20)` because `2048 = 128 << 4`.
//! - `idct_put`/`idct_add` zero all 64 coefficients like both C and the asm.
//! - `idct_dc_add` computes `dc` in 32 bits before clipping; the asm's
//!   `packuswb` exactly matches `av_clip_uint8` for every `int16_t block[0]`
//!   (verified exhaustively in the oracle tests).
//! - Strides must be `>= 8` for the AVX2 path (otherwise the scalar C
//!   path is used, since overlapping rows would be read out of C order).
//!   All loads/stores are unaligned.

use crate::dispatch::has_avx2;

// C constants from libavcodec/vp3dsp.c.
const XC1S7: i32 = 64277;
const XC2S6: i32 = 60547;
const XC3S5: i32 = 54491;
const XC4S4: i32 = 46341;
const XC5S3: i32 = 36410;
const XC6S2: i32 = 25080;
const XC7S1: i32 = 12785;

/// True when a plane of `len` bytes covers a `w`x`h` block with `stride`
/// bytes between rows.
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

/// `put_no_rnd_pixels_l2` (C reference using `no_rnd_avg32`).
///
/// All three planes are read/written with the same `stride`; each of the
/// `h` rows is 8 pixels wide.  Slices must cover `(h - 1) * stride + 8`
/// bytes when `h > 0`.
pub fn put_no_rnd_pixels_l2_scalar(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    stride: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    let need = (h - 1) * stride + 8;
    debug_assert!(dst.len() >= need);
    debug_assert!(src1.len() >= need);
    debug_assert!(src2.len() >= need);
    for y in 0..h {
        let base = y * stride;
        for x in 0..8 {
            let a = src1[base + x] as u16;
            let b = src2[base + x] as u16;
            dst[base + x] = ((a + b) >> 1) as u8;
        }
    }
}

/// `vp3_idct_dc_add_c`: add the DC term to an 8x8 block.
pub fn idct_dc_add_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));
    let dc = (block[0] as i32 + 15) >> 5;
    for y in 0..8 {
        for x in 0..8 {
            let v = dst[y * stride + x] as i32 + dc;
            dst[y * stride + x] = v.clamp(0, 255) as u8;
        }
    }
    block[0] = 0;
}

/// C `M(a, b)` = `((int)((unsigned)a * (b)) >> 16)`.
#[inline]
fn m_c(a: i32, b: i32) -> i32 {
    ((a as u32).wrapping_mul(b as u32) as i32) >> 16
}

/// Literal transcription of `idct()` from `libavcodec/vp3dsp.c` (type 1 =
/// put, type 2 = add).  `block` is the 64-coefficient block; it is zeroed
/// afterwards as in `vp3_idct_put_c` / `vp3_idct_add_c`.
fn idct_scalar(dst: &mut [u8], stride: usize, block: &mut [i16], type_: i32) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));

    // Inverse DCT on the columns (C: first loop, ip[k * 8], ip = input + i).
    for i in 0..8 {
        let nz = (block[0 * 8 + i] as i32)
            | (block[1 * 8 + i] as i32)
            | (block[2 * 8 + i] as i32)
            | (block[3 * 8 + i] as i32)
            | (block[4 * 8 + i] as i32)
            | (block[5 * 8 + i] as i32)
            | (block[6 * 8 + i] as i32)
            | (block[7 * 8 + i] as i32);
        if nz != 0 {
            let i1 = block[1 * 8 + i] as i32;
            let i3 = block[3 * 8 + i] as i32;
            let i5 = block[5 * 8 + i] as i32;
            let i7 = block[7 * 8 + i] as i32;

            let a = m_c(XC1S7, i1) + m_c(XC7S1, i7);
            let b = m_c(XC7S1, i1) - m_c(XC1S7, i7);
            let c = m_c(XC3S5, i3) + m_c(XC5S3, i5);
            let d = m_c(XC3S5, i5) - m_c(XC5S3, i3);

            let ad = m_c(XC4S4, a - c);
            let bd = m_c(XC4S4, b - d);

            let cd = a + c;
            let dd = b + d;

            let e = m_c(XC4S4, block[0 * 8 + i] as i32 + block[4 * 8 + i] as i32);
            let f = m_c(XC4S4, block[0 * 8 + i] as i32 - block[4 * 8 + i] as i32);

            let g = m_c(XC2S6, block[2 * 8 + i] as i32) + m_c(XC6S2, block[6 * 8 + i] as i32);
            let h = m_c(XC6S2, block[2 * 8 + i] as i32) - m_c(XC2S6, block[6 * 8 + i] as i32);

            let ed = e - g;
            let gd = e + g;

            let add = f + ad;
            let bdd = bd - h;

            let fd = f - ad;
            let hd = bd + h;

            block[0 * 8 + i] = (gd + cd) as i16;
            block[7 * 8 + i] = (gd - cd) as i16;
            block[1 * 8 + i] = (add + hd) as i16;
            block[2 * 8 + i] = (add - hd) as i16;
            block[3 * 8 + i] = (ed + dd) as i16;
            block[4 * 8 + i] = (ed - dd) as i16;
            block[5 * 8 + i] = (fd + bdd) as i16;
            block[6 * 8 + i] = (fd - bdd) as i16;
        }
    }

    // Inverse DCT on the rows (C: second loop, ip = input + 8 * i).
    for i in 0..8 {
        let base = i * 8;
        let nz = (block[base + 1] as i32)
            | (block[base + 2] as i32)
            | (block[base + 3] as i32)
            | (block[base + 4] as i32)
            | (block[base + 5] as i32)
            | (block[base + 6] as i32)
            | (block[base + 7] as i32);
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;
        let mut s4 = 0i32;
        let mut s5 = 0i32;
        let mut s6 = 0i32;
        let mut s7 = 0i32;
        let mut nonzero = true;
        if nz != 0 {
            let i1 = block[base + 1] as i32;
            let i3 = block[base + 3] as i32;
            let i5 = block[base + 5] as i32;
            let i7 = block[base + 7] as i32;

            let a = m_c(XC1S7, i1) + m_c(XC7S1, i7);
            let b = m_c(XC7S1, i1) - m_c(XC1S7, i7);
            let c = m_c(XC3S5, i3) + m_c(XC5S3, i5);
            let d = m_c(XC3S5, i5) - m_c(XC5S3, i3);

            let ad = m_c(XC4S4, a - c);
            let bd = m_c(XC4S4, b - d);

            let cd = a + c;
            let dd = b + d;

            let mut e = m_c(XC4S4, block[base] as i32 + block[base + 4] as i32) + 8;
            let mut f = m_c(XC4S4, block[base] as i32 - block[base + 4] as i32) + 8;

            if type_ == 1 {
                // HACK in C: E += 16 * 128; F += 16 * 128;
                e += 16 * 128;
                f += 16 * 128;
            }

            let g = m_c(XC2S6, block[base + 2] as i32) + m_c(XC6S2, block[base + 6] as i32);
            let h = m_c(XC6S2, block[base + 2] as i32) - m_c(XC2S6, block[base + 6] as i32);

            let ed = e - g;
            let gd = e + g;

            let add = f + ad;
            let bdd = bd - h;

            let fd = f - ad;
            let hd = bd + h;

            s0 = gd + cd;
            s7 = gd - cd;
            s1 = add + hd;
            s2 = add - hd;
            s3 = ed + dd;
            s4 = ed - dd;
            s5 = fd + bdd;
            s6 = fd - bdd;
        } else {
            nonzero = false;
        }

        if nonzero {
            if type_ == 1 {
                dst[0 * stride + i] = (s0 >> 4).clamp(0, 255) as u8;
                dst[7 * stride + i] = (s7 >> 4).clamp(0, 255) as u8;
                dst[1 * stride + i] = (s1 >> 4).clamp(0, 255) as u8;
                dst[2 * stride + i] = (s2 >> 4).clamp(0, 255) as u8;
                dst[3 * stride + i] = (s3 >> 4).clamp(0, 255) as u8;
                dst[4 * stride + i] = (s4 >> 4).clamp(0, 255) as u8;
                dst[5 * stride + i] = (s5 >> 4).clamp(0, 255) as u8;
                dst[6 * stride + i] = (s6 >> 4).clamp(0, 255) as u8;
            } else {
                dst[0 * stride + i] =
                    (dst[0 * stride + i] as i32 + (s0 >> 4)).clamp(0, 255) as u8;
                dst[7 * stride + i] =
                    (dst[7 * stride + i] as i32 + (s7 >> 4)).clamp(0, 255) as u8;
                dst[1 * stride + i] =
                    (dst[1 * stride + i] as i32 + (s1 >> 4)).clamp(0, 255) as u8;
                dst[2 * stride + i] =
                    (dst[2 * stride + i] as i32 + (s2 >> 4)).clamp(0, 255) as u8;
                dst[3 * stride + i] =
                    (dst[3 * stride + i] as i32 + (s3 >> 4)).clamp(0, 255) as u8;
                dst[4 * stride + i] =
                    (dst[4 * stride + i] as i32 + (s4 >> 4)).clamp(0, 255) as u8;
                dst[5 * stride + i] =
                    (dst[5 * stride + i] as i32 + (s5 >> 4)).clamp(0, 255) as u8;
                dst[6 * stride + i] =
                    (dst[6 * stride + i] as i32 + (s6 >> 4)).clamp(0, 255) as u8;
            }
        } else if type_ == 1 {
            let val = (128 + ((XC4S4 * block[base] as i32 + (8 << 16)) >> 20)).clamp(0, 255) as u8;
            for k in 0..8 {
                dst[k * stride + i] = val;
            }
        } else if block[base] != 0 {
            let v = (XC4S4 * block[base] as i32 + (8 << 16)) >> 20;
            for k in 0..8 {
                dst[k * stride + i] =
                    (dst[k * stride + i] as i32 + v).clamp(0, 255) as u8;
            }
        }
    }

    // vp3_idct_put_c / vp3_idct_add_c finish with memset(block, 0, 128).
    block[..64].fill(0);
}

/// `vp3_idct_put_c`: literal C IDCT (type 1), writing an 8x8 clipped block
/// and zeroing all 64 coefficients.
pub fn idct_put_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    idct_scalar(dst, stride, block, 1);
}

/// `vp3_idct_add_c`: literal C IDCT (type 2), adding to the destination and
/// zeroing all 64 coefficients.
pub fn idct_add_scalar(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    idct_scalar(dst, stride, block, 2);
}

// ---------------------------------------------------------------- public dispatch

/// `put_no_rnd_pixels_l2`: AVX2 when available, else the C reference.
pub fn put_no_rnd_pixels_l2(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    stride: usize,
    h: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && h >= 4
            && covers_plane(dst.len(), stride, 8, h)
            && covers_plane(src1.len(), stride, 8, h)
            && covers_plane(src2.len(), stride, 8, h)
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // covers_plane checks guarantee each 8-byte row access stays in
            // bounds.
            unsafe { put_no_rnd_pixels_l2_avx2(dst, src1, src2, stride, h) };
            return;
        }
    }
    put_no_rnd_pixels_l2_scalar(dst, src1, src2, stride, h);
}

/// `vp3_idct_dc_add_c`: AVX2 when available, else the C reference.
pub fn idct_dc_add(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && stride >= 8
            && covers_plane(dst.len(), stride, 8, 8)
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // covers_plane check guarantees all eight rows of 8 bytes are in
            // bounds and stride >= 8 means the rows do not overlap.
            unsafe { idct_dc_add_avx2(dst, stride, block) };
            return;
        }
    }
    idct_dc_add_scalar(dst, stride, block);
}

/// `vp3_idct_put_c`: AVX2 when available, else the C reference.
pub fn idct_put(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && stride >= 8
            && covers_plane(dst.len(), stride, 8, 8)
        {
            // SAFETY: feature checks as in `idct_dc_add`; the block has 64
            // coefficients and the destination covers an 8x8 block.
            unsafe { idct_put_avx2(dst, stride, block) };
            return;
        }
    }
    idct_put_scalar(dst, stride, block);
}

/// `vp3_idct_add_c`: AVX2 when available, else the C reference.
pub fn idct_add(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(covers_plane(dst.len(), stride, 8, 8));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && stride >= 8
            && covers_plane(dst.len(), stride, 8, 8)
        {
            // SAFETY: feature checks as in `idct_dc_add`; the block has 64
            // coefficients and the destination covers an 8x8 block.
            unsafe { idct_add_avx2(dst, stride, block) };
            return;
        }
    }
    idct_add_scalar(dst, stride, block);
}

// ---------------------------------------------------------------- AVX2

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn put_no_rnd_pixels_l2_avx2(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    stride: usize,
    h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller checked that each plane covers (h-1)*stride + 8 bytes.
    // Each read/write is exactly 8 bytes on rows y..y+3, guarded by y+4 <= h;
    // the scalar tail only touches rows < h.
    unsafe {
        let ones = _mm256_set1_epi8(-1);
        let s1 = src1.as_ptr();
        let s2 = src2.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut y = 0usize;
        while y + 4 <= h {
            let a = _mm256_set_epi64x(
                (s1.add((y + 3) * stride) as *const u64).read_unaligned() as i64,
                (s1.add((y + 2) * stride) as *const u64).read_unaligned() as i64,
                (s1.add((y + 1) * stride) as *const u64).read_unaligned() as i64,
                (s1.add(y * stride) as *const u64).read_unaligned() as i64,
            );
            let b = _mm256_set_epi64x(
                (s2.add((y + 3) * stride) as *const u64).read_unaligned() as i64,
                (s2.add((y + 2) * stride) as *const u64).read_unaligned() as i64,
                (s2.add((y + 1) * stride) as *const u64).read_unaligned() as i64,
                (s2.add(y * stride) as *const u64).read_unaligned() as i64,
            );
            // PAVGB_NO_RND: complement, pavgb, complement = floor average.
            let r = _mm256_xor_si256(
                _mm256_avg_epu8(_mm256_xor_si256(a, ones), _mm256_xor_si256(b, ones)),
                ones,
            );
            let mut lanes = [0u64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, r);
            for (k, &lane) in lanes.iter().enumerate() {
                (dp.add((y + k) * stride) as *mut u64).write_unaligned(lane);
            }
            y += 4;
        }
        while y < h {
            let base = y * stride;
            for x in 0..8 {
                let a = *s1.add(base + x) as u16;
                let b = *s2.add(base + x) as u16;
                *dp.add(base + x) = ((a + b) >> 1) as u8;
            }
            y += 1;
        }
    }
}

/// C `M(a, b)` in 8 i32 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn m32(
    v: core::arch::x86_64::__m256i,
    c: i32,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; pure register arithmetic, no memory.
    let p = _mm256_mullo_epi32(v, _mm256_set1_epi32(c));
    _mm256_srai_epi32(p, 16)
}

/// One 1-D 8-point pass of the C IDCT applied across eight `__m256i`
/// vectors (each lane is an independent transform).
///
/// `second` adds the `+8` rounding of the C second pass; `type1` adds the
/// `16 * 128` bias used by `idct(..., 1)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct_pass_avx2(
    r: [core::arch::x86_64::__m256i; 8],
    second: bool,
    type1: bool,
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: pure register arithmetic.
    unsafe {
        let [i0, i1, i2, i3, i4, i5, i6, i7] = r;

        let a = _mm256_add_epi32(m32(i1, XC1S7), m32(i7, XC7S1));
        let b = _mm256_sub_epi32(m32(i1, XC7S1), m32(i7, XC1S7));
        let c = _mm256_add_epi32(m32(i3, XC3S5), m32(i5, XC5S3));
        let d = _mm256_sub_epi32(m32(i5, XC3S5), m32(i3, XC5S3));

        let ad = m32(_mm256_sub_epi32(a, c), XC4S4);
        let bd = m32(_mm256_sub_epi32(b, d), XC4S4);

        let cd = _mm256_add_epi32(a, c);
        let dd = _mm256_add_epi32(b, d);

        let mut e = m32(_mm256_add_epi32(i0, i4), XC4S4);
        let mut f = m32(_mm256_sub_epi32(i0, i4), XC4S4);
        if second {
            let eight = _mm256_set1_epi32(8);
            e = _mm256_add_epi32(e, eight);
            f = _mm256_add_epi32(f, eight);
        }
        if second && type1 {
            let bias = _mm256_set1_epi32(16 * 128);
            e = _mm256_add_epi32(e, bias);
            f = _mm256_add_epi32(f, bias);
        }

        let g = _mm256_add_epi32(m32(i2, XC2S6), m32(i6, XC6S2));
        let h = _mm256_sub_epi32(m32(i2, XC6S2), m32(i6, XC2S6));

        let ed = _mm256_sub_epi32(e, g);
        let gd = _mm256_add_epi32(e, g);

        let add = _mm256_add_epi32(f, ad);
        let bdd = _mm256_sub_epi32(bd, h);

        let fd = _mm256_sub_epi32(f, ad);
        let hd = _mm256_add_epi32(bd, h);

        [
            _mm256_add_epi32(gd, cd),
            _mm256_add_epi32(add, hd),
            _mm256_sub_epi32(add, hd),
            _mm256_add_epi32(ed, dd),
            _mm256_sub_epi32(ed, dd),
            _mm256_add_epi32(fd, bdd),
            _mm256_sub_epi32(fd, bdd),
            _mm256_sub_epi32(gd, cd),
        ]
    }
}

/// 8x8 transpose of 32-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose8x8_epi32(
    r: [core::arch::x86_64::__m256i; 8],
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2; pure register arithmetic, no memory.
    let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
    let t0 = _mm256_unpacklo_epi32(r0, r1);
    let t1 = _mm256_unpackhi_epi32(r0, r1);
    let t2 = _mm256_unpacklo_epi32(r2, r3);
    let t3 = _mm256_unpackhi_epi32(r2, r3);
    let t4 = _mm256_unpacklo_epi32(r4, r5);
    let t5 = _mm256_unpackhi_epi32(r4, r5);
    let t6 = _mm256_unpacklo_epi32(r6, r7);
    let t7 = _mm256_unpackhi_epi32(r6, r7);

    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);

    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

/// Core AVX2 IDCT used by `idct_put` (type 1) and `idct_add` (type 2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct_avx2(dst: &mut [u8], stride: usize, block: &mut [i16], type_: i32) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, block.len() >= 64, stride >= 8 and that
    // dst covers an 8x8 block.  Every 16-byte block load is at row*8 with
    // row < 8; every 8-byte destination load/store is at k*stride + i with
    // k < 8, inside the checked block.
    unsafe {
        let bp = block.as_ptr();
        let mut rows = [_mm256_setzero_si256(); 8];
        for (r, slot) in rows.iter_mut().enumerate() {
            let v = _mm_loadu_si128(bp.add(r * 8) as *const __m128i);
            *slot = _mm256_cvtepi16_epi32(v);
        }
        let o = idct_pass_avx2(rows, false, false);

        // Truncate to int16_t exactly like C's first-pass stores into
        // `int16_t *ip`, then sign-extend back to 32-bit lanes.
        let mut trunc = [_mm256_setzero_si256(); 8];
        for (slot, &v) in trunc.iter_mut().zip(o.iter()) {
            *slot = _mm256_srai_epi32(_mm256_slli_epi32(v, 16), 16);
        }

        let t = transpose8x8_epi32(trunc);
        let u = idct_pass_avx2(t, true, type_ == 1);

        let dp = dst.as_mut_ptr();
        for row in 0..8 {
            let shifted = _mm256_srai_epi32(u[row], 4);
            let v = if type_ == 1 {
                shifted
            } else {
                let d8 = _mm_loadl_epi64(dp.add(row * stride) as *const __m128i);
                let d32 = _mm256_cvtepu8_epi32(d8);
                _mm256_add_epi32(shifted, d32)
            };
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256::<1>(v);
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(dp.add(row * stride) as *mut __m128i, p8);
        }

        // vp3_idct_put_c / vp3_idct_add_c: memset(block, 0, 128).
        core::ptr::write_bytes(block.as_mut_ptr(), 0, 64);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct_put_avx2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    // SAFETY: caller guarantees the AVX2 preconditions; see `idct_avx2`.
    unsafe { idct_avx2(dst, stride, block, 1) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct_add_avx2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    // SAFETY: caller guarantees the AVX2 preconditions; see `idct_avx2`.
    unsafe { idct_avx2(dst, stride, block, 2) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct_dc_add_avx2(dst: &mut [u8], stride: usize, block: &mut [i16]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2, stride >= 8 and that dst covers an
    // 8x8 block.  Each group reads/writes exactly 8 bytes of four rows.
    unsafe {
        let dc = (block[0] as i32 + 15) >> 5;
        let mag = dc.unsigned_abs().min(255) as u8;
        let splat = _mm256_set1_epi8(mag as i8);
        let dp = dst.as_mut_ptr();
        for group in 0..2 {
            let y = group * 4;
            let v = _mm256_set_epi64x(
                (dp.add((y + 3) * stride) as *const u64).read_unaligned() as i64,
                (dp.add((y + 2) * stride) as *const u64).read_unaligned() as i64,
                (dp.add((y + 1) * stride) as *const u64).read_unaligned() as i64,
                (dp.add(y * stride) as *const u64).read_unaligned() as i64,
            );
            // Saturating add/sub by min(|dc|,255) is exactly
            // clamp(dst + dc, 0, 255) for every i16 block[0].
            let r = if dc >= 0 {
                _mm256_adds_epu8(v, splat)
            } else {
                _mm256_subs_epu8(v, splat)
            };
            let mut lanes = [0u64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, r);
            for (k, &lane) in lanes.iter().enumerate() {
                (dp.add((y + k) * stride) as *mut u64).write_unaligned(lane);
            }
        }
        block[0] = 0;
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn dc_add_matches_scalar() {
        for stride in [8usize, 12, 16, 33] {
            for &dc in &[-32768i16, -1000, -33, -1, 0, 1, 33, 1000, 32767] {
                let mut dst_a = pattern(7 * stride + 8, 5);
                let mut dst_b = dst_a.clone();
                let mut ba = [0i16; 64];
                let mut bb = [0i16; 64];
                ba[0] = dc;
                bb[0] = dc;
                idct_dc_add_scalar(&mut dst_a, stride, &mut ba);
                idct_dc_add(&mut dst_b, stride, &mut bb);
                assert_eq!(dst_a, dst_b, "stride={stride} dc={dc}");
                assert_eq!(ba[0], bb[0]);
            }
        }
    }

    #[test]
    fn l2_matches_scalar() {
        for stride in [8usize, 11, 16, 32] {
            for h in [0usize, 1, 4, 5, 8] {
                let n = if h == 0 { 0 } else { (h - 1) * stride + 8 };
                let s1 = pattern(n, 3);
                let s2 = pattern(n, 7);
                let mut a = vec![0xAAu8; n];
                let mut b = vec![0xAAu8; n];
                put_no_rnd_pixels_l2_scalar(&mut a, &s1, &s2, stride, h);
                put_no_rnd_pixels_l2(&mut b, &s1, &s2, stride, h);
                assert_eq!(a, b, "stride={stride} h={h}");
            }
        }
    }
}
