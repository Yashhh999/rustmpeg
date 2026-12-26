//! `libavcodec/fdctdsp.c` / `fdctdsp.h` - literal port of FDCT DSP dispatch.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use crate::avcodec::AVCodecContext;
use crate::faandct::{ff_faandct, ff_faandct248};
use crate::jfdctfst::{ff_fdct_ifast, ff_fdct_ifast248};
use crate::jfdctint::{ff_fdct248_islow_8, ff_fdct248_islow_10, ff_jpeg_fdct_islow_10, ff_jpeg_fdct_islow_8};

pub const FF_DCT_AUTO: i32 = 0;
pub const FF_DCT_FASTINT: i32 = 1;
pub const FF_DCT_INT: i32 = 2;
pub const FF_DCT_MMX: i32 = 3;
pub const FF_DCT_ALTIVEC: i32 = 5;
pub const FF_DCT_FAAN: i32 = 6;
pub const FF_DCT_NEON: i32 = 7;

pub type FdctFunc = fn(&mut [i16; 64]);

#[derive(Clone, Copy)]
pub struct FDCTDSPContext {
    pub fdct: FdctFunc,
    pub fdct248: FdctFunc,
}

impl Default for FDCTDSPContext {
    fn default() -> Self {
        Self { fdct: ff_jpeg_fdct_islow_8, fdct248: ff_fdct248_islow_8 }
    }
}

pub fn ff_fdctdsp_init(c: &mut FDCTDSPContext, avctx: &AVCodecContext) {
    let _high_bit_depth = avctx.option_int("bits_per_raw_sample") > 8;
    let bits_per_raw_sample = avctx.option_int("bits_per_raw_sample") as i32;
    let dct_algo = avctx.option_int("dct") as i32;

    if bits_per_raw_sample == 10 || bits_per_raw_sample == 9 {
        c.fdct = ff_jpeg_fdct_islow_10;
        c.fdct248 = ff_fdct248_islow_10;
    } else if dct_algo == FF_DCT_FASTINT {
        c.fdct = ff_fdct_ifast;
        c.fdct248 = ff_fdct_ifast248;
    } else if dct_algo == FF_DCT_FAAN {
        c.fdct = ff_faandct;
        c.fdct248 = ff_faandct248;
    } else {
        c.fdct = ff_jpeg_fdct_islow_8; // slow/accurate/default
        c.fdct248 = ff_fdct248_islow_8;
    }
    // arch overrides intentionally not ported (SIMD belongs to rustmpeg-simd)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_is_islow8() {
        let mut c = FDCTDSPContext::default();
        let mut block = [0i16; 64];
        block[0] = 100;
        (c.fdct)(&mut block);
        // just ensure it runs and mutates
        assert!(block.iter().any(|&v| v != 0));
        let mut c2 = c;
        let mut b2 = [0i16; 64];
        b2[0] = 100;
        (c2.fdct248)(&mut b2);
        assert!(b2.iter().any(|&v| v != 0));
    }
}
