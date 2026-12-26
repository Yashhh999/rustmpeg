//! `libavcodec/avdct.c` (portable surface).
//! C exposes AVDCT as an AVClass-backed option object that can init DSP pointers.
//! In Rust we provide a lightweight config holder; DSP wiring lives in idctdsp/fdctdsp/pixblockdsp.

use crate::fdctdsp::{ff_fdctdsp_init, FDCTDSPContext};
use crate::idctdsp::{ff_idctdsp_init, IDCTDSPContext};
use crate::pixblockdsp::{ff_pixblockdsp_init, PixblockDSPContext};
use crate::avcodec::AVCodecContext;

#[derive(Clone, Copy, Debug)]
pub struct AVDCT {
    pub dct_algo: i32,
    pub idct_algo: i32,
    pub bits_per_sample: i32,
}

impl Default for AVDCT {
    fn default() -> Self { Self { dct_algo: 0, idct_algo: 0, bits_per_sample: 8 } }
}

impl AVDCT {
    pub fn new() -> Self { Self::default() }

    /// Mirrors avcodec_dct_init: selects DSP functions based on configured algos.
    /// Caller provides an AVCodecContext carrying idct_algo/dct_algo/bits_per_raw_sample option.
    pub fn init_from_avctx(avctx: &AVCodecContext) -> (IDCTDSPContext, FDCTDSPContext, PixblockDSPContext) {
        let mut idsp = IDCTDSPContext::default();
        ff_idctdsp_init(&mut idsp, avctx);
        let mut fdsp = FDCTDSPContext::default();
        ff_fdctdsp_init(&mut fdsp, avctx);
        // PixblockDSPContext has no Default; initialize via ff_pixblockdsp_init on a seed struct.
        let mut pdsp = PixblockDSPContext {
            get_pixels: crate::pixblockdsp::get_pixels_16_c,
            get_pixels_unaligned: crate::pixblockdsp::get_pixels_unaligned_16_c,
            diff_pixels: crate::pixblockdsp::diff_pixels_c,
            diff_pixels_unaligned: crate::pixblockdsp::diff_pixels_c,
        };
        let bps = avctx.option_int("bits_per_raw_sample") as i32;
        ff_pixblockdsp_init(&mut pdsp, bps);
        (idsp, fdsp, pdsp)
    }
}

