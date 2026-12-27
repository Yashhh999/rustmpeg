//! `libavcodec/avdct.c` (FFmpeg release/9.1) — literal port.
//!
//! [`AVDCT`] is an `AVClass`-backed option object that owns a configured set
//! of DCT / IDCT / pixel-block DSP function pointers. The C file is small: it
//! declares the `avdct_options[]` AVOption table (the `dct` / `idct`
//! algorithm selectors with their named constants, plus `bits_per_sample`),
//! the `avdct_class` AVClass, and three functions:
//!
//! * [`avcodec_dct_get_class`] — returns `&avdct_class`.
//! * [`avcodec_dct_alloc`] — `av_mallocz(sizeof(AVDCT))`, sets `av_class`,
//!   then `av_opt_set_defaults` (`dct_algo = 0`, `idct_algo = 0`,
//!   `bits_per_sample = 8`).
//! * [`avcodec_dct_init`] — allocates a scratch `AVCodecContext`, copies
//!   `idct_algo` / `dct_algo` / `bits_per_sample` into it, runs
//!   `ff_idctdsp_init` / `ff_fdctdsp_init` / `ff_pixblockdsp_init`, and copies
//!   the resulting `idct`, `idct_permutation`, `fdct`, `get_pixels`,
//!   `get_pixels_unaligned` fields back into the [`AVDCT`] (the C `COPY`
//!   macros), then frees the scratch context. Returns `0` on success.
//!
//! # Modeling notes (clean-room, `#![forbid(unsafe_code)]` crate)
//!
//! * The C raw-pointer struct is modeled as a plain `repr(C)` Rust struct with
//!   the exact C field order; the option-table offsets are computed with
//!   [`offset_of!`] and equal the C `offsetof` values (x86-64: `dct_algo` 88,
//!   `idct_algo` 92, `bits_per_sample` 104, `sizeof(AVDCT)` 120). The oracle
//!   test asserts both the offsets and the full option table against a real
//!   FFmpeg n9.1 C build.
//! * C function pointers are `Option<fn>` so the `av_mallocz` NULL state
//!   before [`avcodec_dct_init`] is representable (C: "function pointers can
//!   be NULL if the specific features have been disabled at build time").
//! * `avcodec_dct_alloc`'s `av_mallocz` + `av_opt_set_defaults` is modeled by
//!   running the real [`rustmpeg_util::opt::av_opt_set_defaults`] over a
//!   [`rustmpeg_util::opt::OptObject`] of the same class and reading the three
//!   option fields back — the defaults machinery is literally the C one.
//! * `avcodec_dct_init`'s `avctx->idct_algo = dsp->idct_algo` (a direct C
//!   field write that bypasses option validation) is modeled with
//!   [`rustmpeg_codec_core::avcodec::AVCodecContext::set_option_int`]; for
//!   in-range values (the AVOption ranges are enforced) the result is
//!   identical. Out-of-range values are rejected by `av_opt_set_int` instead
//!   of being stored raw.
//! * C returns `AVERROR(ENOMEM)` when `avcodec_alloc_context3` fails; the
//!   local `avcodec_alloc_context3` is infallible, so [`avcodec_dct_init`]
//!   always returns `0`.
//! * The architecture-specific `*_init_x86` / `*_init_aarch64` / ... overrides
//!   are not ported (SIMD lives in `rustmpeg-simd`); the C reference paths are
//!   bit-exact with the asm kernels for all valid inputs.
//! * `IDCTDSPContext::default()` / `FDCTDSPContext::default()` stand in for
//!   the C `= {0}` / uninitialized stack contexts; `ff_*_init` overwrites
//!   every field that is copied back, so the initial value is unobservable.
//!
//! # Documented limits
//!
//! * `idct_algo = FF_IDCT_FAAN (20)`: `rustmpeg-codec-core`'s
//!   `ff_idctdsp_init` falls back to the simple 8-bit IDCT for this value
//!   (the floating-point FAAN IDCT is not wired there). The port inherits that
//!   fallback; a full C build with `CONFIG_FAANIDCT=1` wires `ff_faanidct`
//!   instead. See the oracle test for the exact deviation handling.
//! * `idct_algo = FF_IDCT_XVID (14)`: C wires `ff_xvid_idct_init` only under
//!   `CONFIG_MPEG4_DECODER`; the local dispatch (and the oracle build) leaves
//!   it on the default simple IDCT.
//! * `bits_per_sample` outside `0..=14` is rejected by `av_opt_set_int`
//!   (C's AVOption range); direct field writes are not range-checked, matching
//!   C's direct struct access.
//!
//! Source: <https://github.com/FFmpeg/FFmpeg/blob/release/9.1/libavcodec/avdct.c>

// The C code mixes signed/unsigned and int/double conversions; every cast
// below reproduces those exact semantics.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss, clippy::cast_precision_loss)]

use core::mem::offset_of;
use std::sync::{Arc, OnceLock};

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, avcodec_free_context};
use rustmpeg_codec_core::fdctdsp::{
    ff_fdctdsp_init, FDCTDSPContext, FdctFunc, FF_DCT_ALTIVEC, FF_DCT_AUTO, FF_DCT_FAAN,
    FF_DCT_FASTINT, FF_DCT_INT, FF_DCT_MMX,
};
use rustmpeg_codec_core::idctdsp::{
    ff_idctdsp_init, IDCTDSPContext, IdctFunc, FF_IDCT_ALTIVEC, FF_IDCT_ARM, FF_IDCT_AUTO,
    FF_IDCT_FAAN, FF_IDCT_INT, FF_IDCT_SIMPLE, FF_IDCT_SIMPLEARM, FF_IDCT_SIMPLEARMV5TE,
    FF_IDCT_SIMPLEARMV6, FF_IDCT_SIMPLEAUTO, FF_IDCT_SIMPLEMMX, FF_IDCT_SIMPLENEON, FF_IDCT_XVID,
};
use rustmpeg_codec_core::pixblockdsp::{
    diff_pixels_c, ff_pixblockdsp_init, get_pixels_16_c, GetPixelsFn, PixblockDSPContext,
};
use rustmpeg_util::opt::{
    av_opt_get_int, av_opt_set_defaults, AVClass, AVOption, AVOptionType, OptDefaultValue,
    OptObject, AV_OPT_FLAG_DECODING_PARAM, AV_OPT_FLAG_ENCODING_PARAM, AV_OPT_FLAG_VIDEO_PARAM,
};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

/// `AVDCT` (avdct.h). Field order matches the C struct exactly.
///
/// C function pointers are `Option<fn>`: `None` is the C `NULL` (the
/// `av_mallocz` state before [`avcodec_dct_init`]).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AVDCT {
    /// `const AVClass *av_class` (NULL until [`avcodec_dct_alloc`]).
    pub av_class: Option<&'static AVClass>,
    /// `void (*idct)(int16_t *block /* align 16 */)`.
    pub idct: Option<IdctFunc>,
    /// `uint8_t idct_permutation[64]`.
    pub idct_permutation: [u8; 64],
    /// `void (*fdct)(int16_t *block /* align 16 */)`.
    pub fdct: Option<FdctFunc>,
    /// `int dct_algo` (AVOption `dct`).
    pub dct_algo: i32,
    /// `int idct_algo` (AVOption `idct`).
    pub idct_algo: i32,
    /// `void (*get_pixels)(int16_t *block, const uint8_t *pixels, ptrdiff_t line_size)`.
    pub get_pixels: Option<GetPixelsFn>,
    /// `int bits_per_sample` (AVOption `bits_per_sample`).
    pub bits_per_sample: i32,
    /// `void (*get_pixels_unaligned)(int16_t *block, const uint8_t *pixels, ptrdiff_t line_size)`.
    pub get_pixels_unaligned: Option<GetPixelsFn>,
}

/// `avdct_class` (avdct.c): `class_name = "AVDCT"`, `option = avdct_options`,
/// `version = LIBAVUTIL_VERSION_INT`, everything else zero.
static AVDCT_CLASS: OnceLock<Arc<AVClass>> = OnceLock::new();

fn avdct_class_arc() -> &'static Arc<AVClass> {
    AVDCT_CLASS.get_or_init(|| {
        Arc::new(AVClass {
            class_name: "AVDCT",
            item_name: None,
            option: avdct_options(),
            version: LIBAVUTIL_VERSION_INT,
            log_level_offset_offset: 0,
            parent_log_context_offset: 0,
            category: rustmpeg_util::opt::class_category::NA,
            query_ranges: None,
            child_class_iterate: None,
            state_flags_offset: 0,
        })
    })
}

/// `av_cold const AVClass *avcodec_dct_get_class(void)`.
#[must_use]
pub fn avcodec_dct_get_class() -> &'static AVClass {
    avdct_class_arc()
}

/// `av_cold AVDCT *avcodec_dct_alloc(void)`.
///
/// C returns NULL on allocation failure; the local allocator is infallible so
/// the NULL case is unreachable.
#[must_use]
pub fn avcodec_dct_alloc() -> AVDCT {
    let class = avdct_class_arc();
    // C: AVDCT *dsp = av_mallocz(sizeof(AVDCT));
    //    if (!dsp) return NULL;
    //    dsp->av_class = &avdct_class;
    //    av_opt_set_defaults(dsp);
    //    return dsp;
    //
    // av_mallocz zero-fills the whole struct (idct_permutation = 0, all
    // function pointers NULL); av_opt_set_defaults then writes the three
    // option defaults. Run the real C defaults machinery over an OptObject of
    // the same class and read the fields back.
    let mut obj = OptObject::new(Arc::clone(class));
    av_opt_set_defaults(&mut obj);
    let dct_algo = av_opt_get_int(&obj, "dct", 0).unwrap_or(0) as i32;
    let idct_algo = av_opt_get_int(&obj, "idct", 0).unwrap_or(0) as i32;
    let bits_per_sample = av_opt_get_int(&obj, "bits_per_sample", 0).unwrap_or(0) as i32;
    AVDCT {
        av_class: Some(class.as_ref()),
        idct: None,
        idct_permutation: [0; 64],
        fdct: None,
        dct_algo,
        idct_algo,
        get_pixels: None,
        bits_per_sample,
        get_pixels_unaligned: None,
    }
}

/// `av_cold int avcodec_dct_init(AVDCT *dsp)`.
///
/// Returns `0` (the C `AVERROR(ENOMEM)` path is unreachable: the local
/// `avcodec_alloc_context3` is infallible).
pub fn avcodec_dct_init(dsp: &mut AVDCT) -> i32 {
    // C: AVCodecContext *avctx = avcodec_alloc_context3(NULL);
    //    if (!avctx) return AVERROR(ENOMEM);
    let mut avctx = avcodec_alloc_context3(None);

    // C: avctx->idct_algo = dsp->idct_algo;
    //    avctx->dct_algo  = dsp->dct_algo;
    //    avctx->bits_per_raw_sample = dsp->bits_per_sample;
    // (direct field writes in C; option-addressed fields in the local model)
    avctx.set_option_int("idct", i64::from(dsp.idct_algo));
    avctx.set_option_int("dct", i64::from(dsp.dct_algo));
    avctx.set_option_int("bits_per_raw_sample", i64::from(dsp.bits_per_sample));

    // C: #if CONFIG_IDCTDSP
    //    {
    //        IDCTDSPContext idsp = {0};
    //        ff_idctdsp_init(&idsp, avctx);
    //        COPY(idsp, idct);
    //        COPY(idsp, idct_permutation);
    //    }
    //    #endif
    {
        let mut idsp = IDCTDSPContext::default();
        ff_idctdsp_init(&mut idsp, &avctx);
        dsp.idct = Some(idsp.idct);
        dsp.idct_permutation = idsp.idct_permutation;
    }

    // C: #if CONFIG_FDCTDSP
    //    {
    //        FDCTDSPContext fdsp;
    //        ff_fdctdsp_init(&fdsp, avctx);
    //        COPY(fdsp, fdct);
    //    }
    //    #endif
    {
        let mut fdsp = FDCTDSPContext::default();
        ff_fdctdsp_init(&mut fdsp, &avctx);
        dsp.fdct = Some(fdsp.fdct);
    }

    // C: #if CONFIG_PIXBLOCKDSP
    //    {
    //        PixblockDSPContext pdsp;
    //        ff_pixblockdsp_init(&pdsp, dsp->bits_per_sample);
    //        COPY(pdsp, get_pixels);
    //        COPY(pdsp, get_pixels_unaligned);
    //    }
    //    #endif
    {
        // ff_pixblockdsp_init overwrites all four fields; the initial value is
        // unobservable (C leaves the stack context uninitialized).
        let mut pdsp = PixblockDSPContext {
            get_pixels: get_pixels_16_c,
            get_pixels_unaligned: get_pixels_16_c,
            diff_pixels: diff_pixels_c,
            diff_pixels_unaligned: diff_pixels_c,
        };
        ff_pixblockdsp_init(&mut pdsp, dsp.bits_per_sample);
        dsp.get_pixels = Some(pdsp.get_pixels);
        dsp.get_pixels_unaligned = Some(pdsp.get_pixels_unaligned);
    }

    // C: avcodec_free_context(&avctx);
    let mut avctx = Some(avctx);
    avcodec_free_context(&mut avctx);

    0
}

/// One `AVOption` of the `dct` / `idct` units (`AV_OPT_TYPE_INT`).
fn int_option(
    name: &str,
    help: &str,
    offset: usize,
    default: i64,
    min: f64,
    max: f64,
    flags: i32,
    unit: &str,
) -> AVOption {
    AVOption {
        name: name.into(),
        help: help.into(),
        offset,
        type_: AVOptionType::INT,
        default_val: OptDefaultValue::Int(default),
        min,
        max,
        flags,
        unit: Some(unit.into()),
    }
}

/// One named constant of the `dct` / `idct` units (`AV_OPT_TYPE_CONST`).
fn const_option(name: &str, help: &str, value: i64, flags: i32, unit: &str) -> AVOption {
    AVOption {
        name: name.into(),
        help: help.into(),
        offset: 0,
        type_: AVOptionType::CONST,
        default_val: OptDefaultValue::Int(value),
        min: i32::MIN as f64,
        max: i32::MAX as f64,
        flags,
        unit: Some(unit.into()),
    }
}

/// `avdct_options[]` (avdct.c), in the exact C order.
fn avdct_options() -> Vec<AVOption> {
    // #define V AV_OPT_FLAG_VIDEO_PARAM
    // #define A AV_OPT_FLAG_AUDIO_PARAM
    // #define E AV_OPT_FLAG_ENCODING_PARAM
    // #define D AV_OPT_FLAG_DECODING_PARAM
    let v = AV_OPT_FLAG_VIDEO_PARAM;
    let e = AV_OPT_FLAG_ENCODING_PARAM;
    let d = AV_OPT_FLAG_DECODING_PARAM;

    let mut o = Vec::with_capacity(23);
    // {"dct", "DCT algorithm", OFFSET(dct_algo), AV_OPT_TYPE_INT, {.i64 = DEFAULT }, 0, INT_MAX, V|E, .unit = "dct"},
    o.push(int_option(
        "dct",
        "DCT algorithm",
        offset_of!(AVDCT, dct_algo),
        0,
        0.0,
        i32::MAX as f64,
        v | e,
        "dct",
    ));
    o.push(const_option("auto", "autoselect a good one", FF_DCT_AUTO as i64, v | e, "dct"));
    o.push(const_option(
        "fastint",
        "fast integer (experimental / for debugging)",
        FF_DCT_FASTINT as i64,
        v | e,
        "dct",
    ));
    o.push(const_option("int", "accurate integer", FF_DCT_INT as i64, v | e, "dct"));
    o.push(const_option("mmx", "experimental / for debugging", FF_DCT_MMX as i64, v | e, "dct"));
    o.push(const_option(
        "altivec",
        "experimental / for debugging",
        FF_DCT_ALTIVEC as i64,
        v | e,
        "dct",
    ));
    o.push(const_option(
        "faan",
        "floating point AAN DCT (experimental / for debugging)",
        FF_DCT_FAAN as i64,
        v | e,
        "dct",
    ));

    // {"idct", "select IDCT implementation", OFFSET(idct_algo), AV_OPT_TYPE_INT, {.i64 = DEFAULT }, 0, INT_MAX, V|E|D, .unit = "idct"},
    o.push(int_option(
        "idct",
        "select IDCT implementation",
        offset_of!(AVDCT, idct_algo),
        0,
        0.0,
        i32::MAX as f64,
        v | e | d,
        "idct",
    ));
    o.push(const_option("auto", "autoselect a good one", FF_IDCT_AUTO as i64, v | e | d, "idct"));
    o.push(const_option(
        "int",
        "experimental / for debugging",
        FF_IDCT_INT as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option(
        "simple",
        "experimental / for debugging",
        FF_IDCT_SIMPLE as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option(
        "simplemmx",
        "experimental / for debugging",
        FF_IDCT_SIMPLEMMX as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option("arm", "experimental / for debugging", FF_IDCT_ARM as i64, v | e | d, "idct"));
    o.push(const_option(
        "altivec",
        "experimental / for debugging",
        FF_IDCT_ALTIVEC as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option(
        "simplearm",
        "experimental / for debugging",
        FF_IDCT_SIMPLEARM as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option(
        "simplearmv5te",
        "experimental / for debugging",
        FF_IDCT_SIMPLEARMV5TE as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option(
        "simplearmv6",
        "experimental / for debugging",
        FF_IDCT_SIMPLEARMV6 as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option(
        "simpleneon",
        "experimental / for debugging",
        FF_IDCT_SIMPLENEON as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option("xvid", "experimental / for debugging", FF_IDCT_XVID as i64, v | e | d, "idct"));
    // C: {"xvidmmx", ..., {.i64 = FF_IDCT_XVID }, ...} — deliberately the same value.
    o.push(const_option(
        "xvidmmx",
        "experimental / for debugging",
        FF_IDCT_XVID as i64,
        v | e | d,
        "idct",
    ));
    o.push(const_option(
        "faani",
        "floating point AAN IDCT (experimental / for debugging)",
        FF_IDCT_FAAN as i64,
        v | d | e,
        "idct",
    ));
    o.push(const_option(
        "simpleauto",
        "experimental / for debugging",
        FF_IDCT_SIMPLEAUTO as i64,
        v | e | d,
        "idct",
    ));

    // {"bits_per_sample", "", OFFSET(bits_per_sample), AV_OPT_TYPE_INT, {.i64 = 8 }, 0, 14, 0,},
    o.push(AVOption {
        name: "bits_per_sample".into(),
        help: String::new(),
        offset: offset_of!(AVDCT, bits_per_sample),
        type_: AVOptionType::INT,
        default_val: OptDefaultValue::Int(8),
        min: 0.0,
        max: 14.0,
        flags: 0,
        unit: None,
    });

    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::opt::av_opt_set_int;

    #[test]
    fn avdct_class_metadata() {
        let c = avcodec_dct_get_class();
        assert_eq!(c.class_name, "AVDCT");
        assert_eq!(c.version, LIBAVUTIL_VERSION_INT);
        assert_eq!(c.option.len(), 23);
        assert_eq!(c.category, rustmpeg_util::opt::class_category::NA);
        assert_eq!(c.log_level_offset_offset, 0);
        assert_eq!(c.parent_log_context_offset, 0);
    }

    #[test]
    fn avdct_layout_matches_c_x86_64() {
        // offsetof(AVDCT, ...) as compiled for x86-64 (avdct.h field order).
        assert_eq!(offset_of!(AVDCT, av_class), 0);
        assert_eq!(offset_of!(AVDCT, idct), 8);
        assert_eq!(offset_of!(AVDCT, idct_permutation), 16);
        assert_eq!(offset_of!(AVDCT, fdct), 80);
        assert_eq!(offset_of!(AVDCT, dct_algo), 88);
        assert_eq!(offset_of!(AVDCT, idct_algo), 92);
        assert_eq!(offset_of!(AVDCT, get_pixels), 96);
        assert_eq!(offset_of!(AVDCT, bits_per_sample), 104);
        assert_eq!(offset_of!(AVDCT, get_pixels_unaligned), 112);
        assert_eq!(size_of::<AVDCT>(), 120);
    }

    #[test]
    fn avdct_alloc_defaults() {
        let d = avcodec_dct_alloc();
        assert_eq!(d.dct_algo, 0);
        assert_eq!(d.idct_algo, 0);
        assert_eq!(d.bits_per_sample, 8);
        assert_eq!(d.idct_permutation, [0u8; 64]);
        assert!(d.idct.is_none());
        assert!(d.fdct.is_none());
        assert!(d.get_pixels.is_none());
        assert!(d.get_pixels_unaligned.is_none());
        assert!(d.av_class.is_some());
    }

    #[test]
    fn avdct_init_default_wires_dsp() {
        let mut d = avcodec_dct_alloc();
        assert_eq!(avcodec_dct_init(&mut d), 0);
        assert!(d.idct.is_some());
        assert!(d.fdct.is_some());
        assert!(d.get_pixels.is_some());
        assert!(d.get_pixels_unaligned.is_some());
        // default perm_type is FF_IDCT_PERM_NONE -> identity permutation
        let mut expect = [0u8; 64];
        for (i, slot) in expect.iter_mut().enumerate() {
            *slot = i as u8;
        }
        assert_eq!(d.idct_permutation, expect);
        // smoke: fdct of a DC block is non-zero
        let mut blk = [0i16; 64];
        blk[0] = 1000;
        d.fdct.unwrap()(&mut blk);
        assert!(blk.iter().any(|&v| v != 0));
    }

    #[test]
    fn avdct_init_int_permutation_is_libmpeg2() {
        let mut d = avcodec_dct_alloc();
        d.idct_algo = FF_IDCT_INT;
        assert_eq!(avcodec_dct_init(&mut d), 0);
        let mut expect = [0u8; 64];
        for i in 0..64 {
            expect[i] = ((i & 0x38) | ((i & 6) >> 1) | ((i & 1) << 2)) as u8;
        }
        assert_eq!(d.idct_permutation, expect);
    }

    #[test]
    fn avdct_option_offsets_roundtrip() {
        // av_opt_set_int over an OptObject of the AVDCT class must write the
        // fields at the same offsets as the AVDCT struct (C offsetof parity).
        let class = avcodec_dct_get_class();
        let mut obj = OptObject::new(Arc::new(class.clone()));
        av_opt_set_defaults(&mut obj);
        assert!(av_opt_set_int(&mut obj, "dct", 6, 0) >= 0);
        assert!(av_opt_set_int(&mut obj, "idct", 14, 0) >= 0);
        assert!(av_opt_set_int(&mut obj, "bits_per_sample", 10, 0) >= 0);
        let data = obj.data();
        assert_eq!(&data[offset_of!(AVDCT, dct_algo)..offset_of!(AVDCT, dct_algo) + 4], &6i32.to_le_bytes());
        assert_eq!(&data[offset_of!(AVDCT, idct_algo)..offset_of!(AVDCT, idct_algo) + 4], &14i32.to_le_bytes());
        assert_eq!(&data[offset_of!(AVDCT, bits_per_sample)..offset_of!(AVDCT, bits_per_sample) + 4], &10i32.to_le_bytes());
        assert_eq!(av_opt_get_int(&obj, "dct", 0).unwrap(), 6);
        assert_eq!(av_opt_get_int(&obj, "idct", 0).unwrap(), 14);
        assert_eq!(av_opt_get_int(&obj, "bits_per_sample", 0).unwrap(), 10);
    }

    #[test]
    fn avdct_option_table_spot_check() {
        let c = avcodec_dct_get_class();
        let dct = &c.option[0];
        assert_eq!(dct.name, "dct");
        assert_eq!(dct.type_, AVOptionType::INT);
        assert_eq!(dct.offset, offset_of!(AVDCT, dct_algo));
        assert_eq!(dct.default_val.as_i64(), 0);
        assert_eq!(dct.flags, AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(dct.unit.as_deref(), Some("dct"));
        let idct = &c.option[7];
        assert_eq!(idct.name, "idct");
        assert_eq!(idct.offset, offset_of!(AVDCT, idct_algo));
        assert_eq!(idct.flags, AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM | AV_OPT_FLAG_DECODING_PARAM);
        let bps = &c.option[22];
        assert_eq!(bps.name, "bits_per_sample");
        assert_eq!(bps.offset, offset_of!(AVDCT, bits_per_sample));
        assert_eq!(bps.default_val.as_i64(), 8);
        assert_eq!(bps.min, 0.0);
        assert_eq!(bps.max, 14.0);
        assert_eq!(bps.flags, 0);
        assert!(bps.unit.is_none());
        // xvidmmx is a deliberate alias of xvid (FF_IDCT_XVID)
        assert_eq!(c.option[18].default_val.as_i64(), FF_IDCT_XVID as i64);
        assert_eq!(c.option[19].default_val.as_i64(), FF_IDCT_XVID as i64);
    }
}
