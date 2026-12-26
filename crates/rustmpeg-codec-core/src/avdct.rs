//! `libavcodec/avdct.c` (portable surface).
//!
//! C exposes AVDCT as an AVClass-backed option object that can init DSP pointers.
//! In Rust we provide a lightweight config holder; DSP wiring lives in idctdsp/fdctdsp/pixblockdsp.
//!
//! Note: full AVOption/AVClass wiring is not replicated here because the
//! crate's option system is AVCodecContext-specific (see options.rs).
//! We expose the class name and the C option names/defaults as metadata.

use crate::avcodec::AVCodecContext;
use crate::fdctdsp::{ff_fdctdsp_init, FDCTDSPContext};
use crate::idctdsp::{ff_idctdsp_init, IDCTDSPContext};
use crate::pixblockdsp::{ff_pixblockdsp_init, PixblockDSPContext};

pub const AVDCT_CLASS_NAME: &str = "AVDCT";

/// Option metadata mirroring avdct_options[] in avdct.c.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AvdctOptionMeta {
    pub name: &'static str,
    pub help: &'static str,
    pub default_i64: i64,
    pub min: i64,
    pub max: i64,
    pub unit: Option<&'static str>,
}

pub const AVDCT_OPTIONS: &[AvdctOptionMeta] = &[
    AvdctOptionMeta { name: "dct", help: "DCT algorithm", default_i64: 0, min: 0, max: i32::MAX as i64, unit: Some("dct") },
    AvdctOptionMeta { name: "auto", help: "autoselect a good one", default_i64: 0, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("dct") },
    AvdctOptionMeta { name: "fastint", help: "fast integer (experimental / for debugging)", default_i64: 1, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("dct") },
    AvdctOptionMeta { name: "int", help: "accurate integer", default_i64: 2, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("dct") },
    AvdctOptionMeta { name: "mmx", help: "experimental / for debugging", default_i64: 3, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("dct") },
    AvdctOptionMeta { name: "altivec", help: "experimental / for debugging", default_i64: 5, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("dct") },
    AvdctOptionMeta { name: "faan", help: "floating point AAN DCT (experimental / for debugging)", default_i64: 6, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("dct") },
    AvdctOptionMeta { name: "idct", help: "select IDCT implementation", default_i64: 0, min: 0, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "auto", help: "autoselect a good one", default_i64: 0, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "int", help: "experimental / for debugging", default_i64: 1, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "simple", help: "experimental / for debugging", default_i64: 2, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "simplemmx", help: "experimental / for debugging", default_i64: 3, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "arm", help: "experimental / for debugging", default_i64: 7, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "altivec", help: "experimental / for debugging", default_i64: 8, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "simplearm", help: "experimental / for debugging", default_i64: 10, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "simplearmv5te", help: "experimental / for debugging", default_i64: 16, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "simplearmv6", help: "experimental / for debugging", default_i64: 17, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "simpleneon", help: "experimental / for debugging", default_i64: 22, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "xvid", help: "experimental / for debugging", default_i64: 14, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "xvidmmx", help: "experimental / for debugging", default_i64: 14, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "faani", help: "floating point AAN IDCT (experimental / for debugging)", default_i64: 20, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "simpleauto", help: "experimental / for debugging", default_i64: 128, min: i32::MIN as i64, max: i32::MAX as i64, unit: Some("idct") },
    AvdctOptionMeta { name: "bits_per_sample", help: "", default_i64: 8, min: 0, max: 14, unit: None },
];

pub fn avcodec_dct_get_class_name() -> &'static str { AVDCT_CLASS_NAME }

/// Minimal class descriptor (C returns `const AVClass*`; we expose metadata).
#[derive(Clone, Copy, Debug)]
pub struct AvdctClass {
    pub class_name: &'static str,
    pub options: &'static [AvdctOptionMeta],
}

pub const AVDCT_CLASS: AvdctClass = AvdctClass { class_name: AVDCT_CLASS_NAME, options: AVDCT_OPTIONS };

pub fn avcodec_dct_get_class() -> &'static AvdctClass { &AVDCT_CLASS }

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

    /// Mirrors `avcodec_dct_alloc()` defaults.
    pub fn alloc() -> Self { Self::default() }

    /// Mirrors `avcodec_dct_init()`: selects DSP functions based on configured algos.
    pub fn init(&self) -> (IDCTDSPContext, FDCTDSPContext, PixblockDSPContext) {
        let mut avctx = crate::avcodec::avcodec_alloc_context3(None);
        avctx.set_option_int("idct", i64::from(self.idct_algo));
        avctx.set_option_int("dct", i64::from(self.dct_algo));
        avctx.set_option_int("bits_per_raw_sample", i64::from(self.bits_per_sample));
        Self::init_from_avctx(&avctx)
    }

    /// Mirrors avcodec_dct_init: selects DSP functions based on configured algos.
    /// Caller provides an AVCodecContext carrying idct_algo/dct_algo/bits_per_raw_sample option.
    pub fn init_from_avctx(avctx: &AVCodecContext) -> (IDCTDSPContext, FDCTDSPContext, PixblockDSPContext) {
        let mut idsp = IDCTDSPContext::default();
        ff_idctdsp_init(&mut idsp, avctx);
        let mut fdsp = FDCTDSPContext::default();
        ff_fdctdsp_init(&mut fdsp, avctx);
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

pub fn avcodec_dct_alloc() -> AVDCT { AVDCT::alloc() }
pub fn avcodec_dct_init(dsp: &AVDCT) -> (IDCTDSPContext, FDCTDSPContext, PixblockDSPContext) { dsp.init() }

