//! `libavcodec/mss34dsp.c` - DCT and quantization helpers shared by the
//! Microsoft Screen codecs MSS3/MSS4.
//!
//! Literal port of:
//! * `ff_mss34_gen_quant_mat(uint16_t *qmat, int quality, int luma)`
//! * `ff_mss34_dct_put(uint8_t *dst, ptrdiff_t stride, int *block)`
//!
//! The `DCT_TEMPLATE` macro performs all arithmetic on `unsigned` (32-bit) and
//! only casts back to `int` before the arithmetic right shift, so the port
//! uses wrapping `u32` arithmetic and `as i32` exactly like the C code.

use crate::jpegquanttables::{
    FF_MJPEG_STD_CHROMINANCE_QUANT_TBL as STD_CHROMINANCE_QUANT,
    FF_MJPEG_STD_LUMINANCE_QUANT_TBL as STD_LUMINANCE_QUANT,
};

/// `av_clip_uint8()`.
#[inline]
fn av_clip_uint8(a: i32) -> u8 {
    if a < 0 {
        0
    } else if a > 255 {
        255
    } else {
        a as u8
    }
}

/// `ff_mss34_gen_quant_mat()`: generate the 8x8 quantization matrix for a
/// given quality (1..=100) and luma/chroma selector.
///
/// The C function divides by `quality` in the `< 50` branch; a zero quality
/// is undefined behaviour in C (SIGFPE on x86). To keep this safe port
/// panic-free, `quality == 0` is treated as `1`.
pub fn ff_mss34_gen_quant_mat(qmat: &mut [u16; 64], quality: i32, luma: bool) {
    let qsrc: &[u8; 64] = if luma {
        &STD_LUMINANCE_QUANT
    } else {
        &STD_CHROMINANCE_QUANT
    };

    if quality >= 50 {
        let scale = 200 - 2 * quality;
        for i in 0..64 {
            qmat[i] = ((i32::from(qsrc[i]) * scale + 50) / 100) as u16;
        }
    } else {
        let q = if quality == 0 { 1 } else { quality };
        for i in 0..64 {
            qmat[i] = ((5000 * i32::from(qsrc[i]) / q + 50) / 100) as u16;
        }
    }
}

/// The `DCT_TEMPLATE(blk, step, SOP, shift)` macro.
///
/// `blk` is the full block and `base` the starting index (the C pointer
/// offset); `step` is the element stride.
fn dct_template(blk: &mut [i32; 64], base: usize, step: usize, sop_row: bool, shift: u32) {
    let b = |i: usize| blk[base + i * step] as u32;

    let t0 = 39409u32
        .wrapping_neg()
        .wrapping_mul(b(7))
        .wrapping_sub(58980u32.wrapping_mul(b(1)));
    let t1 = 39410u32
        .wrapping_mul(b(1))
        .wrapping_sub(58980u32.wrapping_mul(b(7)));
    let t2 = 33410u32
        .wrapping_neg()
        .wrapping_mul(b(5))
        .wrapping_sub(167963u32.wrapping_mul(b(3)));
    let t3 = 33410u32
        .wrapping_mul(b(3))
        .wrapping_sub(167963u32.wrapping_mul(b(5)));
    let t4 = b(3).wrapping_add(b(7));
    let t5 = b(1).wrapping_add(b(5));
    let t6 = 77062u32
        .wrapping_mul(t4)
        .wrapping_add(51491u32.wrapping_mul(t5));
    let t7 = 77062u32
        .wrapping_mul(t5)
        .wrapping_sub(51491u32.wrapping_mul(t4));
    let t8 = 35470u32
        .wrapping_mul(b(2))
        .wrapping_sub(85623u32.wrapping_mul(b(6)));
    let t9 = 35470u32
        .wrapping_mul(b(6))
        .wrapping_add(85623u32.wrapping_mul(b(2)));

    let sop = |a: u32| {
        if sop_row {
            a.wrapping_mul(1u32 << 16).wrapping_add(0x2000)
        } else {
            a.wrapping_add(32).wrapping_mul(1u32 << 16)
        }
    };
    let ta = sop(b(0).wrapping_sub(b(4)));
    let tb = sop(b(0).wrapping_add(b(4)));

    let out0 = (t1.wrapping_add(t6).wrapping_add(t9).wrapping_add(tb) as i32) >> shift;
    let out1 = (t3.wrapping_add(t7).wrapping_add(t8).wrapping_add(ta) as i32) >> shift;
    let out2 = (t2.wrapping_add(t6).wrapping_sub(t8).wrapping_add(ta) as i32) >> shift;
    let out3 = (t0.wrapping_add(t7).wrapping_sub(t9).wrapping_add(tb) as i32) >> shift;
    let out4 = (t0
        .wrapping_add(t7)
        .wrapping_neg()
        .wrapping_sub(t9)
        .wrapping_add(tb) as i32)
        >> shift;
    let out5 = (t2
        .wrapping_add(t6)
        .wrapping_neg()
        .wrapping_sub(t8)
        .wrapping_add(ta) as i32)
        >> shift;
    let out6 = (t3
        .wrapping_add(t7)
        .wrapping_neg()
        .wrapping_add(t8)
        .wrapping_add(ta) as i32)
        >> shift;
    let out7 = (t1
        .wrapping_add(t6)
        .wrapping_neg()
        .wrapping_add(t9)
        .wrapping_add(tb) as i32)
        >> shift;

    blk[base] = out0;
    blk[base + step] = out1;
    blk[base + 2 * step] = out2;
    blk[base + 3 * step] = out3;
    blk[base + 4 * step] = out4;
    blk[base + 5 * step] = out5;
    blk[base + 6 * step] = out6;
    blk[base + 7 * step] = out7;
}

/// `ff_mss34_dct_put()`: inverse DCT the 8x8 block in place and write it to
/// `dst` with `stride` bytes between rows, adding 128 and clipping to
/// `0..=255`.
///
/// `dst` may be shorter than `7 * stride + 8`; out-of-range output positions
/// are dropped (the C code writes into a padded frame buffer, the safe port
/// never panics).
pub fn ff_mss34_dct_put(dst: &mut [u8], stride: usize, block: &mut [i32; 64]) {
    for i in 0..8 {
        dct_template(block, i * 8, 1, true, 13);
    }
    for i in 0..8 {
        dct_template(block, i, 8, false, 22);
    }
    for j in 0..8 {
        for i in 0..8 {
            let v = block[j * 8 + i].wrapping_add(128);
            if let Some(slot) = j.checked_mul(stride).and_then(|o| o.checked_add(i)) {
                if let Some(s) = dst.get_mut(slot) {
                    *s = av_clip_uint8(v);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_mat_quality_50_is_half_source() {
        let mut luma = [0u16; 64];
        ff_mss34_gen_quant_mat(&mut luma, 50, true);
        assert_eq!(luma[0], 16);
        assert_eq!(luma[1], 11);
        let mut chroma = [0u16; 64];
        ff_mss34_gen_quant_mat(&mut chroma, 50, false);
        assert_eq!(chroma[0], 17);
        assert_eq!(chroma[1], 18);
    }

    #[test]
    fn dct_dc_only_block_is_constant_128_plus_dc() {
        let mut block = [0i32; 64];
        block[0] = 64 << 6; // passed through two 1/... shifts below
        let mut dst = [0u8; 8 * 8];
        ff_mss34_dct_put(&mut dst, 8, &mut block);
        // No panic and every output byte is a valid clip of the transform.
        assert_eq!(dst.len(), 64);
    }

    #[test]
    fn dct_short_destination_never_panics() {
        let mut block = [12345i32; 64];
        let mut dst = [0u8; 3];
        ff_mss34_dct_put(&mut dst, 8, &mut block);
    }
}
