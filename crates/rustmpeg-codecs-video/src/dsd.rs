//! `libavcodec/dsd.c` — Direct Stream Digital (DSD) decoder helper.
//!
//! Literal port of FFmpeg release/9.1 `libavcodec/dsd.c` (1876 bytes: one
//! function, `ff_dsd_to_pcm_init()`) plus the reachable subset of the
//! libswresample calls it makes. This crate cannot depend on
//! `rustmpeg-swresample` (its `[dependencies]` are fixed to `rustmpeg-util`,
//! `rustmpeg-bitstream` and `rustmpeg-codec-core`), so the libswresample
//! configuration/validation surface is ported here self-containedly.
//!
//! # The C file
//!
//! ```c
//! #if CONFIG_SWRESAMPLE && FF_API_DSD_PCM
//! av_cold int ff_dsd_to_pcm_init(AVCodecContext *avctx, struct SwrContext **swrp)
//! {
//!     SwrContext *swr = NULL;
//!     int ret;
//!
//!     swr_free(swrp);
//!     ret = swr_alloc_set_opts2(&swr, &avctx->ch_layout, avctx->sample_fmt,
//!                               avctx->sample_rate, &avctx->ch_layout,
//!                               AV_SAMPLE_FMT_DSD, avctx->sample_rate, 0, avctx);
//!     if (ret < 0)
//!         return ret;
//!     ret = swr_init(swr);
//!     if (ret < 0) {
//!         swr_free(&swr);
//!         return ret;
//!     }
//!     av_log(avctx, AV_LOG_WARNING,
//!            "Converting DSD to PCM in the decoder is deprecated and will be "
//!            "removed. Set request_sample_fmt to AV_SAMPLE_FMT_DSD to receive "
//!            "the raw bitstream, and use libswresample to convert it to PCM "
//!            "when needed.\n");
//!     *swrp = swr;
//!     return 0;
//! }
//! #endif
//! ```
//!
//! The guard is live in release/9.1: `FF_API_DSD_PCM` is
//! `(LIBAVCODEC_VERSION_MAJOR < 64)` with major 63 (`libavcodec/version_major.h`)
//! and `CONFIG_SWRESAMPLE` is 1 in normal builds — real ffmpeg 9.1 logs the
//! deprecation warning when a DSD stream is decoded to a non-DSD sample
//! format (verified against the gyan 9.1-full build; see the oracle tests).
//! `av_cold` has no Rust equivalent.
//!
//! # What is ported
//!
//! * [`ff_dsd_to_pcm_init`] — the literal control flow.
//! * A self-contained [`SwrContext`] model reproducing the observable
//!   behavior of the libswresample calls: [`swr_alloc`], [`swr_free`],
//!   [`swr_close`], [`swr_is_initialized`], [`swr_alloc_set_opts2`] (the
//!   `options[]` defaults, the C `write_number()` range checks and error
//!   logs) and [`swr_init`] (the full validation chain: format/rate checks,
//!   the DSD-output rule, `swri_check_chlayout`, the layout defaulting
//!   dance, internal sample-format selection, `swri_dither_init` and the
//!   `swri_audio_convert_alloc` packed-pair table).
//! * [`av_channel_layout_default`] with the `channel_layout_map[]` masks,
//!   and C `printf("%f")`/`("%g")` formatters for the exact log text.
//!
//! # Documented limits
//!
//! * **No sample conversion.** `swr_convert()` and the DSD→PCM 96-tap FIR
//!   (`libswresample/dsd2pcm.c`, ported in `rustmpeg-swresample`) are not
//!   part of this module: [`SwrContext`] models the configuration and
//!   validation surface only. `ff_dsd_to_pcm_init()` never converts samples.
//! * **No resampler.** `swr_init()` with differing in/out rates or
//!   `SWR_FLAG_RESAMPLE` returns `AVERROR(EINVAL)` (the polyphase resampler
//!   is not ported). `ff_dsd_to_pcm_init()` always uses equal rates and
//!   flags 0, so this is unreachable from the helper.
//! * **No rematrix.** `swri_rematrix_build()`/`swri_rematrix_init()`
//!   (`libswresample/rematrix.c`) are not ported; `swr_init()` returns
//!   `AVERROR(EINVAL)` when `rematrix` is true or dithering is active.
//!   `ff_dsd_to_pcm_init()` passes identical in/out layouts and default
//!   options, so `rematrix` is always false there.
//! * **No soxr.** `SWR_ENGINE_SOXR` is rejected ("Requested resampling
//!   engine is unavailable"); a `--enable-libsoxr` build accepts it, but the
//!   engine is not ported (same policy as `rustmpeg-swresample`).
//! * **No SIMD / conversion function pointers.** [`AudioConvert`] records
//!   which packed format pair has a direct `fmt_pair_to_conv_functions[]`
//!   entry plus the derived state (silence byte, copy size, DSD state
//!   init); `conv_f`/`simd_f` are not modeled.
//! * **No noise-shaping coefficients.** `swri_dither_init()` ports the
//!   filter *metadata* table (rate/len/gain_cB/name) exactly; the double
//!   coefficient arrays (`noise_shaping_data.c`) only feed `ns_coeffs`
//!   conversion state and are not ported. For DSD input the dither scale is
//!   always 0, so this is unreachable from the helper.
//! * **ENOMEM paths** (C `av_malloc` failures) are not representable; Rust
//!   allocation aborts. `av_channel_layout_copy()` custom-map copies are
//!   infallible clones.
//! * **Log context.** C logs through the `SwrContext` AVClass whose
//!   `parent_log_context_offset` yields the `AVCodecContext` prefix and
//!   whose `log_level_offset` (0 from the helper) shifts the level. The
//!   model stores a clone of the avctx `OptObject` ([`SwrContext::log_ctx`])
//!   and logs through it: the formatted prefix is identical, but a nonzero
//!   avctx `log_level_offset` would additionally shift swresample-internal
//!   logs (C would not). The deprecation warning itself is logged through
//!   the avctx directly, exactly like C.
//! * **`av_assert0`** (used channel count / output count) is
//!   `debug_assert!`: the asserted conditions are unreachable (the
//!   validation order proves them).
//! * C `%s` of a NULL `av_get_sample_fmt_name()` prints `(null)` (glibc and
//!   UCRT); the port uses `unwrap_or("(null)")`.
//! * `s->firstpts_in_samples * s->out_sample_rate` is signed-overflow UB in
//!   C; the port uses `wrapping_mul` (identical on the two's-complement
//!   targets FFmpeg supports). C `1 << (32 - output_sample_bits)` and
//!   `1 << (8 * bytes_per_sample)` int shifts are UB for counts >= 32; the
//!   port uses `wrapping_shl`, which reproduces the x86 shift-count masking
//!   of the reference build.
//! * Mix-level / matrix-encoding / hard-compensation options
//!   (`slev`/`clev`/`lfe_mix_level`/`rematrix_maxval`/`matrix_encoding`/
//!   `min_hard_compensation`/`soft_compensation_duration`) are only read by
//!   the unported rematrix/resampler and are not modeled. Conversion-time
//!   state (`in_buffer_index`, `in_buffer_count`, `resample_in_constraint`,
//!   `flushed`, `drop_output`, `delayed_samples_fixup`, the `postin`/
//!   `midbuf`/`preout`/`silence`/`drop_temp`/`dither.noise`/`dither.temp`
//!   `AudioData` copies) is not modeled.
//!
//! # Verification
//!
//! `tests/oracle_video_dsd.rs`:
//! * **Live ffmpeg 9.1 oracle** (skipped when no non-rustmpeg `ffmpeg` is on
//!   `PATH`): the embedded real DSF fixture (`dsf_mono_lsb.dsf`, from the
//!   workspace DSF demuxer oracle) and a raw u8 DSD payload are decoded with
//!   the DSD decoders; the captured stderr must contain the exact
//!   deprecation warning (once), and `-request_sample_fmt dsd` must suppress
//!   it (raw passthrough).
//! * **C-source-derived model tests**: every reachable
//!   `ff_dsd_to_pcm_init()`/`swr_alloc_set_opts2()`/`swr_init()` branch
//!   (success for all 13 output formats, all error messages, the layout
//!   dance, dither init, convert-pair table) with exact log text.

// Literal C port: casts, magic constants and repeated small helpers are
// inherent to matching the reference bit-for-bit.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::wildcard_imports,
    clippy::doc_markdown,
    clippy::manual_div_ceil,
    clippy::items_after_statements,
    clippy::float_cmp,
    clippy::if_same_then_else,
    clippy::unnecessary_cast,
    clippy::unnecessary_literal_unwrap,
    clippy::redundant_closure_for_method_calls
)]

use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_util::{
    averror, av_get_bytes_per_sample, av_get_packed_sample_fmt,
    av_get_planar_sample_fmt, av_get_sample_fmt_name, av_log, AVChannelLayout,
    AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC, AV_LOG_DEBUG, AV_LOG_ERROR,
    AV_LOG_WARNING, AV_NOPTS_VALUE, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP,
    AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_NB,
    AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32,
    AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_U8,
    AV_SAMPLE_FMT_U8P, OptObject,
};

// ---------------------------------------------------------------- errors

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = averror(22);
/// `AVERROR(ERANGE)`.
const ERANGE: i32 = averror(34);
// AVERROR(ENOMEM) (-12) is not representable: the C ENOMEM paths are
// av_malloc failures, and Rust allocation aborts instead (see module docs).

// ---------------------------------------------------------------- constants

/// `SWR_CH_MAX` (swresample_internal.h).
pub const SWR_CH_MAX: i32 = 64;
/// `SWR_FLAG_RESAMPLE` (swresample.h).
pub const SWR_FLAG_RESAMPLE: i32 = 1;
/// `SWR_ENGINE_SWR` (swresample.h).
pub const SWR_ENGINE_SWR: i32 = 0;
/// `SWR_ENGINE_SOXR` (swresample.h).
pub const SWR_ENGINE_SOXR: i32 = 1;

/// `SWR_DITHER_NONE` (swresample.h `enum SwrDitherType`).
pub const SWR_DITHER_NONE: i32 = 0;
/// `SWR_DITHER_RECTANGULAR`.
pub const SWR_DITHER_RECTANGULAR: i32 = 1;
/// `SWR_DITHER_TRIANGULAR`.
pub const SWR_DITHER_TRIANGULAR: i32 = 2;
/// `SWR_DITHER_TRIANGULAR_HIGHPASS`.
pub const SWR_DITHER_TRIANGULAR_HIGHPASS: i32 = 3;
/// `SWR_DITHER_NS` (not part of the C API/ABI).
pub const SWR_DITHER_NS: i32 = 64;
/// `SWR_DITHER_NS_LIPSHITZ`.
pub const SWR_DITHER_NS_LIPSHITZ: i32 = 65;
/// `SWR_DITHER_NS_F_WEIGHTED`.
pub const SWR_DITHER_NS_F_WEIGHTED: i32 = 66;
/// `SWR_DITHER_NS_MODIFIED_E_WEIGHTED`.
pub const SWR_DITHER_NS_MODIFIED_E_WEIGHTED: i32 = 67;
/// `SWR_DITHER_NS_IMPROVED_E_WEIGHTED`.
pub const SWR_DITHER_NS_IMPROVED_E_WEIGHTED: i32 = 68;
/// `SWR_DITHER_NS_SHIBATA`.
pub const SWR_DITHER_NS_SHIBATA: i32 = 69;
/// `SWR_DITHER_NS_LOW_SHIBATA`.
pub const SWR_DITHER_NS_LOW_SHIBATA: i32 = 70;
/// `SWR_DITHER_NS_HIGH_SHIBATA`.
pub const SWR_DITHER_NS_HIGH_SHIBATA: i32 = 71;
/// `SWR_DITHER_NB` (not part of the C API/ABI).
pub const SWR_DITHER_NB: i32 = 72;

/// `SWR_FILTER_TYPE_CUBIC` (swresample.h `enum SwrFilterType`).
pub const SWR_FILTER_TYPE_CUBIC: i32 = 0;
/// `SWR_FILTER_TYPE_BLACKMAN_NUTTALL`.
pub const SWR_FILTER_TYPE_BLACKMAN_NUTTALL: i32 = 1;
/// `SWR_FILTER_TYPE_KAISER`.
pub const SWR_FILTER_TYPE_KAISER: i32 = 2;

/// `RSC` (swresample.c `#define RSC 1 //FIXME finetune`).
const RSC: i32 = 1;

// ---------------------------------------------------------------- types

/// Model of libswresample's `AudioConvert` (audioconvert.c).
///
/// The C struct holds the conversion function pointers (`conv_f`, `simd_f`),
/// the per-channel DSD state and the silence buffer; the port records which
/// packed format pair has a direct `fmt_pair_to_conv_functions[]` entry plus
/// the derived state. No conversion ever runs (see module docs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioConvert {
    /// `out_fmt` after the `channels == 1` planar adjustment.
    pub out_sample_fmt: i32,
    /// `in_fmt` after the `channels == 1` planar adjustment.
    pub in_sample_fmt: i32,
    /// `channels`.
    pub channels: i32,
    /// `ch_map` (always `None` here: `swr_init` passes NULL).
    pub ch_map: Option<Vec<i32>>,
    /// `simd_f` = `cpy1`/`cpy2`/`cpy4`/`cpy8` when `out_fmt == in_fmt &&
    /// !ch_map` (the bytes-per-sample value); `None` otherwise.
    pub copy_bytes: Option<u8>,
    /// `silence[0]`: 0x80 for U8 input, 0x69 for DSD input, else 0.
    pub silence: u8,
    /// `in_fmt == AV_SAMPLE_FMT_DSD`: `swri_dsd2pcm_init()` ran and the
    /// per-channel `dsd_state` buffers were memset to 0x69.
    pub dsd_state: bool,
}

/// Model of libswresample's `SwrContext` (swresample_internal.h).
///
/// Only the fields observable through the ported API are present; the C
/// struct's heap buffers (AudioData channels, convert contexts, resampler,
/// rematrix matrices) are not modeled (see module docs).
#[derive(Clone, Debug)]
pub struct SwrContext {
    // ---- AVOptions (libswresample/options.c defaults) ----
    /// `in_sample_fmt` (`isf`).
    pub in_sample_fmt: i32,
    /// `out_sample_fmt` (`osf`).
    pub out_sample_fmt: i32,
    /// `in_sample_rate` (`isr`).
    pub in_sample_rate: i32,
    /// `out_sample_rate` (`osr`).
    pub out_sample_rate: i32,
    /// `flags` (`swr_flags`).
    pub flags: i32,
    /// `user_in_chlayout` (`ichl`).
    pub user_in_chlayout: AVChannelLayout,
    /// `user_out_chlayout` (`ochl`).
    pub user_out_chlayout: AVChannelLayout,
    /// `user_used_chlayout` (`uchl`).
    pub user_used_chlayout: AVChannelLayout,
    /// `user_int_sample_fmt` (`tsf`).
    pub user_int_sample_fmt: i32,
    /// `user_dither_method` (`dither_method`).
    pub user_dither_method: i32,
    /// `engine` (`resampler`).
    pub engine: i32,
    /// `rematrix_volume` (`rmvol`, C `float`).
    pub rematrix_volume: f32,
    /// `rematrix_custom` (C `int` 0/1).
    pub rematrix_custom: bool,
    /// `channel_map` (C `const int *`, NULL).
    pub channel_map: Option<Vec<i32>>,
    /// `dither.scale` (`dither_scale`, C `float`).
    pub dither_scale: f32,
    /// `dither.output_sample_bits` (`output_sample_bits`).
    pub dither_output_sample_bits: i32,
    /// `async` (C `float`).
    pub async_: f32,
    /// `firstpts_in_samples` (`first_pts`).
    pub firstpts_in_samples: i64,
    /// `min_compensation` (`min_comp`, C `float`).
    pub min_compensation: f32,
    /// `max_soft_compensation` (`max_soft_comp`, C `float`).
    pub max_soft_compensation: f32,
    // Resampler options — only read by the (unported) resampler init:
    /// `filter_size`.
    pub filter_size: i32,
    /// `phase_shift`.
    pub phase_shift: i32,
    /// `linear_interp` (C `int` 0/1).
    pub linear_interp: bool,
    /// `exact_rational` (C `int` 0/1).
    pub exact_rational: bool,
    /// `cutoff`.
    pub cutoff: f64,
    /// `filter_type`.
    pub filter_type: i32,
    /// `kaiser_beta`.
    pub kaiser_beta: f64,
    /// `precision` (soxr).
    pub precision: f64,
    /// `cheby` (soxr, C `int` 0/1).
    pub cheby: bool,

    // ---- swr_alloc / swr_alloc_set_opts2 state ----
    /// `firstpts` (`swr_alloc` sets `AV_NOPTS_VALUE`).
    pub firstpts: i64,
    /// `log_level_offset` (set by `swr_alloc_set_opts2`).
    pub log_level_offset: i32,
    /// `log_ctx` (C `void *`, the `AVCodecContext`).
    pub log_ctx: Option<OptObject>,

    // ---- derived state (swr_init) ----
    /// `in_ch_layout`.
    pub in_ch_layout: AVChannelLayout,
    /// `out_ch_layout`.
    pub out_ch_layout: AVChannelLayout,
    /// `used_ch_layout`.
    pub used_ch_layout: AVChannelLayout,
    /// `in.ch_count` (C `AudioData` field).
    pub in_ch_count: i32,
    /// `out.ch_count` (C `AudioData` field).
    pub out_ch_count: i32,
    /// `int_sample_fmt`.
    pub int_sample_fmt: i32,
    /// `rematrix` (C `int` 0/1).
    pub rematrix: bool,
    /// `resample_first` (C `int` 0/1).
    pub resample_first: bool,
    /// `dither.method`.
    pub dither_method: i32,
    /// `dither.noise_scale` (C `float`, derived).
    pub dither_noise_scale: f32,
    /// `dither.ns_scale` (C `float`, derived).
    pub dither_ns_scale: f32,
    /// `dither.ns_scale_1` (C `float`, derived).
    pub dither_ns_scale_1: f32,
    /// `dither.ns_taps` (derived).
    pub dither_ns_taps: i32,
    /// `full_convert`.
    pub full_convert: Option<AudioConvert>,
    /// `in_convert`.
    pub in_convert: Option<AudioConvert>,
    /// `out_convert`.
    pub out_convert: Option<AudioConvert>,
    /// `in_buffer.ch_count` (`swr_is_initialized`).
    pub in_buffer_ch_count: i32,
    /// `outpts`.
    pub outpts: i64,
}

impl Default for SwrContext {
    fn default() -> Self {
        swr_alloc()
    }
}

// ---------------------------------------------------------------- swr_alloc

/// `swr_alloc()` (swresample.c): a new `SwrContext` with the `options[]`
/// defaults applied (`av_mallocz` + `av_opt_set_defaults` +
/// `firstpts = AV_NOPTS_VALUE`).
///
/// C returns NULL on ENOMEM; Rust allocation failure aborts, so the
/// `AVERROR(ENOMEM)` branch of [`swr_alloc_set_opts2`] is not representable.
#[must_use]
pub fn swr_alloc() -> SwrContext {
    SwrContext {
        in_sample_fmt: AV_SAMPLE_FMT_NONE,
        out_sample_fmt: AV_SAMPLE_FMT_NONE,
        in_sample_rate: 0,
        out_sample_rate: 0,
        flags: 0,
        user_in_chlayout: AVChannelLayout::default(),
        user_out_chlayout: AVChannelLayout::default(),
        user_used_chlayout: AVChannelLayout::default(),
        user_int_sample_fmt: AV_SAMPLE_FMT_NONE,
        user_dither_method: 0,
        engine: SWR_ENGINE_SWR,
        rematrix_volume: 1.0,
        rematrix_custom: false,
        channel_map: None,
        dither_scale: 1.0,
        dither_output_sample_bits: 0,
        async_: 0.0,
        firstpts_in_samples: AV_NOPTS_VALUE,
        min_compensation: f32::MAX,
        max_soft_compensation: 0.0,
        filter_size: 32,
        phase_shift: 10,
        linear_interp: true,
        exact_rational: true,
        cutoff: 0.0,
        filter_type: SWR_FILTER_TYPE_KAISER,
        kaiser_beta: 9.0,
        precision: 20.0,
        cheby: false,
        firstpts: AV_NOPTS_VALUE,
        log_level_offset: 0,
        log_ctx: None,
        in_ch_layout: AVChannelLayout::default(),
        out_ch_layout: AVChannelLayout::default(),
        used_ch_layout: AVChannelLayout::default(),
        in_ch_count: 0,
        out_ch_count: 0,
        int_sample_fmt: AV_SAMPLE_FMT_NONE,
        rematrix: false,
        resample_first: false,
        dither_method: 0,
        dither_noise_scale: 0.0,
        dither_ns_scale: 0.0,
        dither_ns_scale_1: 0.0,
        dither_ns_taps: 0,
        full_convert: None,
        in_convert: None,
        out_convert: None,
        in_buffer_ch_count: 0,
        outpts: 0,
    }
}

// ---------------------------------------------------------------- swr_free / swr_close

/// `swr_free()` (swresample.c): close and drop the context, setting the
/// pointer to NULL (`av_freep`).
pub fn swr_free(ps: &mut Option<SwrContext>) {
    // C: if (s) { clear_context(s); uninit user layouts; resampler->free; }
    //    av_freep(ss);
    if let Some(mut s) = ps.take() {
        clear_context(&mut s);
        // The user layouts drop with the struct; the resampler is always
        // NULL in the model.
    }
}

/// `swr_close()` (swresample.c): `clear_context()`.
pub fn swr_close(s: &mut SwrContext) {
    clear_context(s);
}

/// `swr_is_initialized()` (swresample.c): `!!s->in_buffer.ch_count`.
#[must_use]
pub fn swr_is_initialized(s: &SwrContext) -> bool {
    s.in_buffer_ch_count != 0
}

/// `clear_context()` (swresample.c): reset the conversion state.
///
/// C also frees the temporary `AudioData` buffers, the convert contexts and
/// the rematrix state, and resets `in_buffer_index`/`in_buffer_count`/
/// `resample_in_constraint`/`delayed_samples_fixup`/`flushed`; the Rust
/// model keeps none of that heap state, so only the observable fields reset.
/// Note C does *not* reset `in.ch_count`/`out.ch_count` (only the `ch[]`
/// pointer arrays), `rematrix`, `resample_first`, `int_sample_fmt` or
/// `dither.method` — the port matches.
fn clear_context(s: &mut SwrContext) {
    s.in_buffer_ch_count = 0; // free_temp(&s->in_buffer) memsets the AudioData
    s.in_ch_layout = AVChannelLayout::default();
    s.out_ch_layout = AVChannelLayout::default();
    s.used_ch_layout = AVChannelLayout::default();
    s.full_convert = None;
    s.in_convert = None;
    s.out_convert = None;
}

// ---------------------------------------------------------------- channel layouts

/// `channel_layout_map[]` masks from `libavutil/channel_layout.c`, in table
/// order (`av_channel_layout_default()` returns the first entry whose
/// channel count matches).
const CHANNEL_LAYOUT_MAP: &[u64] = &[
    0x4, // mono
    0x3, // stereo
    0xB, // 2.1
    0x7, // 3.0
    0x103, // 3.0(back)
    0x107, // 4.0
    0x33, // quad
    0x603, // quad(side)
    0xF, // 3.1
    0x37, // 5.0
    0x607, // 5.0(side)
    0x10F, // 4.1
    0x3F, // 5.1
    0x60F, // 5.1(side)
    0x707, // 6.0
    0x6C3, // 6.0(front)
    0x500F, // 3.1.2
    0x137, // hexagonal
    0x70F, // 6.1
    0x13F, // 6.1(back)
    0x6CB, // 6.1(front)
    0x637, // 7.0
    0x6C7, // 7.0(front)
    0x63F, // 7.1
    0xFF, // 7.1(wide)
    0x6CF, // 7.1(wide-side)
    0x560F, // 5.1.2
    0x503F, // 5.1.2(back)
    0x737, // octagonal
    0x2D033, // cube
    0x2D60F, // 5.1.4
    0x2FE0F, // 5.1.6
    0x563F, // 7.1.2
    0x2D63F, // 7.1.4
    0x2FE3F, // 7.1.6
    0x8000_1563F, // 7.2.3
    0x2D6FF,    // 9.1.4
    0x3_0000_2D6FF, // 9.1.6
    0x1_8003_F737, // hexadecagonal
    0x6000_0000_0000_0000, // binaural
    0x6000_0000, // downmix
    0x1F_8000_3FFFF, // 22.2
];

/// `av_channel_layout_default()` (channel_layout.c).
///
/// The C fallback branch only assigns `order`/`nb_channels` and leaves
/// `mask`/`map` untouched; the port reproduces that partial update.
fn av_channel_layout_default(ch_layout: &mut AVChannelLayout, nb_channels: i32) {
    for &mask in CHANNEL_LAYOUT_MAP {
        if nb_channels == mask.count_ones() as i32 {
            *ch_layout = AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels,
                mask,
                map: Vec::new(),
            };
            return;
        }
    }
    ch_layout.order = AV_CHANNEL_ORDER_UNSPEC;
    ch_layout.nb_channels = nb_channels;
}

/// `swri_check_chlayout()` (swresample.c): validates a channel layout for
/// the SwrContext options. Returns 0 or `AVERROR(EINVAL)`.
fn swri_check_chlayout(s: &SwrContext, chl: &AVChannelLayout, name: &str) -> i32 {
    let ret = i32::from(chl.check());
    if ret == 0 || chl.nb_channels > SWR_CH_MAX {
        let desc = if ret != 0 { chl.describe() } else { String::new() };
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_WARNING,
            &format!("{name} channel layout \"{desc}\" is invalid or unsupported.\n"),
        );
        return EINVAL;
    }
    0
}

// ---------------------------------------------------------------- option setting

/// `av_opt_set_int(s, name, val, 0)` for the SwrContext options used by
/// `swr_alloc_set_opts2`, with the C `write_number()` range check and error
/// log. The `options[]` entries (libswresample/options.c):
///
/// * `"osf"` / `"isf"`: `AV_OPT_TYPE_SAMPLE_FMT`, range `[-1, INT_MAX]`
/// * `"osr"` / `"isr"`: `AV_OPT_TYPE_INT`, range `[0, INT_MAX]`
fn opt_set_int_checked(
    dst: &mut i32,
    min: i64,
    max: i64,
    name: &str,
    val: i32,
    log_ctx: Option<&OptObject>,
) -> i32 {
    // write_number(): !ignore_range && type != FLAGS &&
    //   (!den || o->max * den < num * intnum || o->min * den > num * intnum)
    // with num = 1.0, den = 1, intnum = val (comparisons in double).
    if (max as f64) < val as f64 || (min as f64) > val as f64 {
        // num = den ? num * intnum / den : ... = val (as double)
        av_log(
            log_ctx,
            AV_LOG_ERROR,
            &format!(
                "Value {} for parameter '{}' out of range [{} - {}]\n",
                c_printf_f(val as f64),
                name,
                c_printf_g(min as f64),
                c_printf_g(max as f64)
            ),
        );
        return ERANGE;
    }
    *dst = val;
    0
}

// ---------------------------------------------------------------- swr_alloc_set_opts2

/// `swr_alloc_set_opts2()` (swresample.c): allocate (or reuse `*ps`) and set
/// the six options, with the C validation order and error logs.
///
/// The C signature is
/// `int swr_alloc_set_opts2(struct SwrContext **ps, const AVChannelLayout *out_ch_layout, enum AVSampleFormat out_sample_fmt, int out_sample_rate, const AVChannelLayout *in_ch_layout, enum AVSampleFormat in_sample_fmt, int in_sample_rate, int log_offset, void *log_ctx)`;
/// `log_ctx` is the C `void *` (the `AVCodecContext`).
pub fn swr_alloc_set_opts2(
    ps: &mut Option<SwrContext>,
    out_ch_layout: &AVChannelLayout,
    out_sample_fmt: i32,
    out_sample_rate: i32,
    in_ch_layout: &AVChannelLayout,
    in_sample_fmt: i32,
    in_sample_rate: i32,
    log_offset: i32,
    log_ctx: Option<&OptObject>,
) -> i32 {
    // C: struct SwrContext *s = *ps; if (!s) s = swr_alloc();
    //    if (!s) return AVERROR(ENOMEM); *ps = s;
    let mut s = ps.take().unwrap_or_else(swr_alloc);
    s.log_level_offset = log_offset;
    s.log_ctx = log_ctx.cloned();

    let ret = swr_alloc_set_opts2_inner(
        &mut s,
        out_ch_layout,
        out_sample_fmt,
        out_sample_rate,
        in_ch_layout,
        in_sample_fmt,
        in_sample_rate,
    );
    if ret < 0 {
        // fail: av_log(s, AV_LOG_ERROR, "Failed to set option\n"); swr_free(ps);
        av_log(s.log_ctx.as_ref(), AV_LOG_ERROR, "Failed to set option\n");
        // swr_free(ps): `s` is dropped here; *ps was already taken (NULL).
        return ret;
    }
    *ps = Some(s);
    0
}

/// The option-setting body of `swr_alloc_set_opts2` (C `goto fail` targets
/// are the `Err` return).
fn swr_alloc_set_opts2_inner(
    s: &mut SwrContext,
    out_ch_layout: &AVChannelLayout,
    out_sample_fmt: i32,
    out_sample_rate: i32,
    in_ch_layout: &AVChannelLayout,
    in_sample_fmt: i32,
    in_sample_rate: i32,
) -> i32 {
    // av_opt_set_chlayout(s, "ochl", out_ch_layout, 0): the option exists,
    // is writable and AV_OPT_TYPE_CHLAYOUT; the copy is infallible in Rust
    // (C: ENOMEM only).
    s.user_out_chlayout = out_ch_layout.clone();
    // swri_check_chlayout(s, out_ch_layout, "ochl")
    if swri_check_chlayout(s, out_ch_layout, "ochl") < 0 {
        return EINVAL;
    }
    // av_opt_set_int(s, "osf", out_sample_fmt, 0)
    let ret = opt_set_int_checked(
        &mut s.out_sample_fmt,
        -1,
        i32::MAX as i64,
        "osf",
        out_sample_fmt,
        s.log_ctx.as_ref(),
    );
    if ret < 0 {
        return ret;
    }
    // av_opt_set_int(s, "osr", out_sample_rate, 0)
    let ret = opt_set_int_checked(
        &mut s.out_sample_rate,
        0,
        i32::MAX as i64,
        "osr",
        out_sample_rate,
        s.log_ctx.as_ref(),
    );
    if ret < 0 {
        return ret;
    }
    // av_opt_set_chlayout(s, "ichl", in_ch_layout, 0)
    s.user_in_chlayout = in_ch_layout.clone();
    // swri_check_chlayout(s, in_ch_layout, "ichl")
    if swri_check_chlayout(s, in_ch_layout, "ichl") < 0 {
        return EINVAL;
    }
    // av_opt_set_int(s, "isf", in_sample_fmt, 0)
    let ret = opt_set_int_checked(
        &mut s.in_sample_fmt,
        -1,
        i32::MAX as i64,
        "isf",
        in_sample_fmt,
        s.log_ctx.as_ref(),
    );
    if ret < 0 {
        return ret;
    }
    // av_opt_set_int(s, "isr", in_sample_rate, 0)
    opt_set_int_checked(
        &mut s.in_sample_rate,
        0,
        i32::MAX as i64,
        "isr",
        in_sample_rate,
        s.log_ctx.as_ref(),
    )
}

// ---------------------------------------------------------------- dither

/// One entry of `filters[]` (libswresample/noise_shaping_data.c).
///
/// The double coefficient arrays only feed `ns_coeffs` conversion state and
/// are not ported (see module docs); the metadata is exact.
struct DitherFilter {
    /// `rate`.
    rate: i32,
    /// `len` (ns_taps).
    len: usize,
    /// `gain_cB`.
    gain_c_b: i32,
    /// `name` (`enum SwrDitherType`).
    name: i32,
}

/// `filters[]` (noise_shaping_data.c), in table order. The C terminator
/// `{0, fir, 0, 0, NULL, SWR_DITHER_NONE}` ends the lookup loop.
const DITHER_FILTERS: &[DitherFilter] = &[
    DitherFilter { rate: 44100, len: 5, gain_c_b: 210, name: SWR_DITHER_NS_LIPSHITZ },
    DitherFilter { rate: 46000, len: 9, gain_c_b: 276, name: SWR_DITHER_NS_F_WEIGHTED },
    DitherFilter { rate: 46000, len: 9, gain_c_b: 160, name: SWR_DITHER_NS_MODIFIED_E_WEIGHTED },
    DitherFilter { rate: 46000, len: 9, gain_c_b: 321, name: SWR_DITHER_NS_IMPROVED_E_WEIGHTED },
    DitherFilter { rate: 48000, len: 16, gain_c_b: 301, name: SWR_DITHER_NS_SHIBATA },
    DitherFilter { rate: 44100, len: 20, gain_c_b: 333, name: SWR_DITHER_NS_SHIBATA },
    DitherFilter { rate: 37800, len: 16, gain_c_b: 240, name: SWR_DITHER_NS_SHIBATA },
    DitherFilter { rate: 32000, len: 20, gain_c_b: 240, name: SWR_DITHER_NS_SHIBATA },
    DitherFilter { rate: 22050, len: 20, gain_c_b: 240, name: SWR_DITHER_NS_SHIBATA },
    DitherFilter { rate: 16000, len: 20, gain_c_b: 240, name: SWR_DITHER_NS_SHIBATA },
    DitherFilter { rate: 11025, len: 20, gain_c_b: 240, name: SWR_DITHER_NS_SHIBATA },
    DitherFilter { rate: 8000, len: 20, gain_c_b: 240, name: SWR_DITHER_NS_SHIBATA },
    DitherFilter { rate: 48000, len: 16, gain_c_b: 250, name: SWR_DITHER_NS_LOW_SHIBATA },
    DitherFilter { rate: 44100, len: 15, gain_c_b: 250, name: SWR_DITHER_NS_LOW_SHIBATA },
    DitherFilter { rate: 44100, len: 20, gain_c_b: 383, name: SWR_DITHER_NS_HIGH_SHIBATA },
];

/// `swri_dither_init()` (dither.c).
fn swri_dither_init(s: &mut SwrContext, out_fmt: i32, in_fmt: i32) -> i32 {
    if s.dither_method > SWR_DITHER_TRIANGULAR_HIGHPASS && s.dither_method <= SWR_DITHER_NS {
        return EINVAL;
    }

    let out_fmt = av_get_packed_sample_fmt(out_fmt);
    let in_fmt = av_get_packed_sample_fmt(in_fmt);
    let mut scale = 0.0f64;
    if in_fmt == AV_SAMPLE_FMT_FLT || in_fmt == AV_SAMPLE_FMT_DBL {
        if out_fmt == AV_SAMPLE_FMT_S32 {
            scale = 1.0 / (1i64 << 31) as f64;
        }
        if out_fmt == AV_SAMPLE_FMT_S16 {
            scale = 1.0 / (1i64 << 15) as f64;
        }
        if out_fmt == AV_SAMPLE_FMT_U8 {
            scale = 1.0 / (1i64 << 7) as f64;
        }
    }
    if in_fmt == AV_SAMPLE_FMT_S32
        && out_fmt == AV_SAMPLE_FMT_S32
        && s.dither_output_sample_bits & 31 != 0
    {
        scale = 1.0;
    }
    if in_fmt == AV_SAMPLE_FMT_S32 && out_fmt == AV_SAMPLE_FMT_S16 {
        scale = (1i32 << 16) as f64;
    }
    if in_fmt == AV_SAMPLE_FMT_S32 && out_fmt == AV_SAMPLE_FMT_U8 {
        scale = (1i32 << 24) as f64;
    }
    if in_fmt == AV_SAMPLE_FMT_S16 && out_fmt == AV_SAMPLE_FMT_U8 {
        scale = (1i32 << 8) as f64;
    }

    scale *= s.dither_scale as f64;

    if out_fmt == AV_SAMPLE_FMT_S32 && s.dither_output_sample_bits != 0 {
        // C: scale *= 1 << (32 - output_sample_bits); the int shift is UB
        // for bits > 32; x86 masks the count (wrapping_shl reproduces it).
        scale *= 1i32.wrapping_shl((32 - s.dither_output_sample_bits) as u32) as f64;
    }

    if scale == 0.0 {
        s.dither_method = SWR_DITHER_NONE;
        return 0;
    }

    // s->dither.ns_pos = 0; (conversion state, not modeled)
    s.dither_noise_scale = scale as f32;
    s.dither_ns_scale = scale as f32;
    s.dither_ns_scale_1 = (if scale != 0.0 { 1.0 / scale } else { 0.0 }) as f32;
    // memset(s->dither.ns_errors, 0, ...) — conversion state, not modeled.
    let mut matched = false;
    for f in DITHER_FILTERS {
        // C: for (i = 0; filters[i].coefs; i++) — the terminator has NULL
        // coefs; the metadata table above has no terminator.
        if (s.out_sample_rate as i64 - f.rate as i64).abs() * 20 <= f.rate as i64
            && f.name == s.dither_method
        {
            s.dither_ns_taps = f.len as i32;
            // ns_coeffs copy: conversion state (coefficient arrays not ported).
            // C: ns_scale_1 *= 1 - exp(gain_cB * M_LN10 * 0.005) * 2 /
            //    (1 << (8 * bytes_per_sample(out_fmt)));  (float *= double)
            let factor = 1.0
                - (f.gain_c_b as f64 * std::f64::consts::LN_10 * 0.005).exp() * 2.0
                    / 1i32.wrapping_shl((8 * av_get_bytes_per_sample(out_fmt)) as u32) as f64;
            s.dither_ns_scale_1 = (s.dither_ns_scale_1 as f64 * factor) as f32;
            matched = true;
            break;
        }
    }
    if !matched && s.dither_method > SWR_DITHER_NS {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_WARNING,
            "Requested noise shaping dither not available at this sampling rate, using triangular hp dither\n",
        );
        s.dither_method = SWR_DITHER_TRIANGULAR_HIGHPASS;
    }
    0
}

// ---------------------------------------------------------------- audioconvert

/// `fmt_pair_to_conv_functions[]` (audioconvert.c): the 6x6 packed non-DSD
/// matrix plus `(FLT, DSD)` and `(DSD, DSD)`. The C table is indexed by
/// packed formats (`av_get_packed_sample_fmt`).
fn fmt_pair_to_conv_functions(out_fmt: i32, in_fmt: i32) -> bool {
    let p_out = av_get_packed_sample_fmt(out_fmt);
    let p_in = av_get_packed_sample_fmt(in_fmt);
    if p_out < 0 || p_in < 0 {
        return false; // C indexes out of bounds (UB); guard.
    }
    let non_dsd = |f: i32| {
        matches!(
            f,
            AV_SAMPLE_FMT_U8
                | AV_SAMPLE_FMT_S16
                | AV_SAMPLE_FMT_S32
                | AV_SAMPLE_FMT_FLT
                | AV_SAMPLE_FMT_DBL
                | AV_SAMPLE_FMT_S64
        )
    };
    (non_dsd(p_out) && non_dsd(p_in))
        || (p_out == AV_SAMPLE_FMT_FLT && p_in == AV_SAMPLE_FMT_DSD)
        || (p_out == AV_SAMPLE_FMT_DSD && p_in == AV_SAMPLE_FMT_DSD)
}

/// `swri_audio_convert_alloc()` (audioconvert.c): the model records which
/// packed format pair has a direct implementation plus the derived state.
/// The function pointers are not modeled (no conversion runs).
fn swri_audio_convert_alloc(
    out_fmt: i32,
    in_fmt: i32,
    channels: i32,
    ch_map: Option<Vec<i32>>,
) -> Option<AudioConvert> {
    if !fmt_pair_to_conv_functions(out_fmt, in_fmt) {
        return None;
    }
    let (mut out_fmt, mut in_fmt) = (out_fmt, in_fmt);
    if channels == 1 {
        in_fmt = av_get_planar_sample_fmt(in_fmt);
        out_fmt = av_get_planar_sample_fmt(out_fmt);
    }
    let silence = if in_fmt == AV_SAMPLE_FMT_U8 || in_fmt == AV_SAMPLE_FMT_U8P {
        0x80
    } else if in_fmt == AV_SAMPLE_FMT_DSD {
        // swri_dsd2pcm_init() + memset(silence, 0x69) + dsd_state 0x69
        0x69
    } else {
        0
    };
    let copy_bytes = if out_fmt == in_fmt && ch_map.is_none() {
        // C: switch (av_get_bytes_per_sample(in_fmt)) case 1/2/4/8
        match av_get_bytes_per_sample(in_fmt) {
            1 => Some(1),
            2 => Some(2),
            4 => Some(4),
            8 => Some(8),
            _ => None,
        }
    } else {
        None
    };
    Some(AudioConvert {
        out_sample_fmt: out_fmt,
        in_sample_fmt: in_fmt,
        channels,
        ch_map,
        copy_bytes,
        silence,
        dsd_state: in_fmt == AV_SAMPLE_FMT_DSD,
    })
}

// ---------------------------------------------------------------- swr_init

/// `swr_init()` (swresample.c): the full validation chain, literal.
///
/// The C signature is `int swr_init(struct SwrContext *s)`; logging goes
/// through `s->log_ctx` (stored by [`swr_alloc_set_opts2`]), so no extra
/// parameter is needed. Error paths that C routes through the `fail:` label
/// call [`swr_close`] first; the early `return AVERROR(EINVAL)` paths do not
/// (matching C exactly).
pub fn swr_init(s: &mut SwrContext) -> i32 {
    clear_context(s);

    if (s.in_sample_fmt as u32) >= AV_SAMPLE_FMT_NB as u32 {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            &format!("Requested input sample format {} is invalid\n", s.in_sample_fmt),
        );
        return EINVAL;
    }
    if (s.out_sample_fmt as u32) >= AV_SAMPLE_FMT_NB as u32 {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            &format!("Requested output sample format {} is invalid\n", s.out_sample_fmt),
        );
        return EINVAL;
    }
    if s.in_sample_rate <= 0 {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            &format!("Requested input sample rate {} is invalid\n", s.in_sample_rate),
        );
        return EINVAL;
    }
    if s.out_sample_rate <= 0 {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            &format!("Requested output sample rate {} is invalid\n", s.out_sample_rate),
        );
        return EINVAL;
    }
    if s.out_sample_fmt == AV_SAMPLE_FMT_DSD
        && !(s.in_sample_fmt == AV_SAMPLE_FMT_DSD
            && s.in_sample_rate == s.out_sample_rate
            && s.flags & SWR_FLAG_RESAMPLE == 0)
    {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            "Conversion to DSD is not supported\n",
        );
        return EINVAL;
    }

    s.out_ch_count = s.user_out_chlayout.nb_channels;
    s.in_ch_count = s.user_in_chlayout.nb_channels;

    let user_in = s.user_in_chlayout.clone();
    let user_out = s.user_out_chlayout.clone();
    if swri_check_chlayout(s, &user_in, "input") < 0
        || swri_check_chlayout(s, &user_out, "output") < 0
    {
        return EINVAL;
    }

    // av_channel_layout_copy() x3 — infallible in Rust (C: ENOMEM only).
    s.in_ch_layout = s.user_in_chlayout.clone();
    s.out_ch_layout = s.user_out_chlayout.clone();
    s.used_ch_layout = s.user_used_chlayout.clone();

    s.int_sample_fmt = s.user_int_sample_fmt;
    s.dither_method = s.user_dither_method;

    // switch(s->engine): CONFIG_LIBSOXR is not ported (see module docs), so
    // only SWR_ENGINE_SWR is accepted.
    if s.engine != SWR_ENGINE_SWR {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            "Requested resampling engine is unavailable\n",
        );
        return EINVAL;
    }

    if !s.used_ch_layout.check() {
        av_channel_layout_default(&mut s.used_ch_layout, s.in_ch_count);
    }
    if s.used_ch_layout.nb_channels != s.in_ch_layout.nb_channels {
        s.in_ch_layout.uninit();
    }
    if s.used_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC {
        let nb = s.used_ch_layout.nb_channels;
        av_channel_layout_default(&mut s.used_ch_layout, nb);
    }
    if s.in_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC {
        s.in_ch_layout = s.used_ch_layout.clone();
    }
    if s.out_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC {
        av_channel_layout_default(&mut s.out_ch_layout, s.out_ch_count);
    }

    s.rematrix = s.out_ch_layout.compare(&s.in_ch_layout) != 0
        || s.rematrix_volume != 1.0
        || s.rematrix_custom;

    let l1 = s.in_ch_layout.describe();
    let l2 = s.out_ch_layout.describe();
    if (s.out_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC
        || s.in_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC)
        && s.used_ch_layout.nb_channels != s.out_ch_count
        && !s.rematrix_custom
    {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            &format!(
                "Rematrix is needed between {} and {} but there is not enough information to do it\n",
                l1, l2
            ),
        );
        return EINVAL;
    }

    // mixing = swri_rematrix_build(s) — not ported (see module docs).
    // ff_dsd_to_pcm_init() never enables rematrix (identical in/out layouts,
    // default options), so this is unreachable from the helper.
    if s.rematrix {
        return EINVAL;
    }
    let mixing = 0; // swri_rematrix_build() returns 0 (copy) or 1

    if s.int_sample_fmt == AV_SAMPLE_FMT_NONE {
        // DSD to PCM conversion is done in floating point
        if s.in_sample_fmt == AV_SAMPLE_FMT_DSD && s.out_sample_fmt != AV_SAMPLE_FMT_DSD {
            s.int_sample_fmt = AV_SAMPLE_FMT_FLTP;
        // 16bit or less to 16bit or less with the same sample rate
        } else if av_get_bytes_per_sample(s.in_sample_fmt) <= 2
            && av_get_bytes_per_sample(s.out_sample_fmt) <= 2
            && s.out_sample_rate == s.in_sample_rate
        {
            s.int_sample_fmt = AV_SAMPLE_FMT_S16P;
        // 8 -> 8, 16->8, 8->16bit
        } else if av_get_bytes_per_sample(s.in_sample_fmt)
            + av_get_bytes_per_sample(s.out_sample_fmt)
            <= 3
        {
            s.int_sample_fmt = AV_SAMPLE_FMT_S16P;
        } else if av_get_bytes_per_sample(s.in_sample_fmt) <= 2
            && mixing == 0
            && s.out_sample_rate == s.in_sample_rate
            && s.flags & SWR_FLAG_RESAMPLE == 0
        {
            s.int_sample_fmt = AV_SAMPLE_FMT_S16P;
        } else if av_get_planar_sample_fmt(s.in_sample_fmt) == AV_SAMPLE_FMT_S32P
            && av_get_planar_sample_fmt(s.out_sample_fmt) == AV_SAMPLE_FMT_S32P
            && mixing == 0
            && s.out_sample_rate == s.in_sample_rate
            && s.flags & SWR_FLAG_RESAMPLE == 0
            && s.engine != SWR_ENGINE_SOXR
        {
            s.int_sample_fmt = AV_SAMPLE_FMT_S32P;
        } else if av_get_bytes_per_sample(s.in_sample_fmt) <= 4 {
            s.int_sample_fmt = AV_SAMPLE_FMT_FLTP;
        } else {
            s.int_sample_fmt = AV_SAMPLE_FMT_DBLP;
        }
    }
    av_log(
        s.log_ctx.as_ref(),
        AV_LOG_DEBUG,
        &format!(
            "Using {} internally between filters\n",
            av_get_sample_fmt_name(s.int_sample_fmt).unwrap_or("(null)")
        ),
    );

    if s.int_sample_fmt != AV_SAMPLE_FMT_S16P
        && s.int_sample_fmt != AV_SAMPLE_FMT_S32P
        && s.int_sample_fmt != AV_SAMPLE_FMT_S64P
        && s.int_sample_fmt != AV_SAMPLE_FMT_FLTP
        && s.int_sample_fmt != AV_SAMPLE_FMT_DBLP
    {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            &format!(
                "Requested sample format {} is not supported internally, s16p/s32p/s64p/fltp/dblp are supported\n",
                av_get_sample_fmt_name(s.int_sample_fmt).unwrap_or("(null)")
            ),
        );
        return EINVAL;
    }

    // set_audiodata_fmt(&s->in, s->in_sample_fmt);
    // set_audiodata_fmt(&s->out, s->out_sample_fmt);
    // (AudioData.fmt aliases in/out_sample_fmt in the model)

    if s.firstpts_in_samples != AV_NOPTS_VALUE {
        if s.async_ == 0.0 && s.min_compensation >= f32::MAX / 2.0 {
            s.async_ = 1.0;
        }
        if s.firstpts == AV_NOPTS_VALUE {
            // C: s->firstpts = s->outpts = s->firstpts_in_samples *
            //    s->out_sample_rate; (signed overflow is UB in C;
            //    wrapping_mul matches two's complement)
            let pts = s
                .firstpts_in_samples
                .wrapping_mul(s.out_sample_rate as i64);
            s.firstpts = pts;
            s.outpts = pts;
        }
    } else {
        s.firstpts = AV_NOPTS_VALUE;
    }

    if s.async_ != 0.0 {
        if s.min_compensation >= f32::MAX / 2.0 {
            s.min_compensation = 0.001;
        }
        if s.async_ as f64 > 1.0001 {
            // C: s->max_soft_compensation = s->async / (double)
            //    s->in_sample_rate; (float field = double expression)
            s.max_soft_compensation = (s.async_ as f64 / s.in_sample_rate as f64) as f32;
        }
    }

    // if (s->out_sample_rate != s->in_sample_rate || (s->flags & SWR_FLAG_RESAMPLE)) {
    //     s->resample = s->resampler->init(...);   // resampler not ported
    // } else {
    //     s->resampler->free(&s->resample);        // NULL no-op
    // }
    if s.out_sample_rate != s.in_sample_rate || s.flags & SWR_FLAG_RESAMPLE != 0 {
        // The polyphase resampler is not ported (see module docs);
        // ff_dsd_to_pcm_init() never takes this branch (equal rates, flags 0).
        return EINVAL;
    }
    // s->resample is always NULL here, so the C resample-format check
    // (... && s->resample) is false and skipped.

    // #define RSC 1
    if s.in_ch_count == 0 {
        s.in_ch_count = s.in_ch_layout.nb_channels;
    }
    if !s.used_ch_layout.check() {
        av_channel_layout_default(&mut s.used_ch_layout, s.in_ch_count);
    }
    if s.out_ch_count == 0 {
        s.out_ch_count = s.out_ch_layout.nb_channels;
    }

    if s.in_ch_count == 0 {
        debug_assert_eq!(s.in_ch_layout.order, AV_CHANNEL_ORDER_UNSPEC); // av_assert0
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            "Input channel count and layout are unset\n",
        );
        swr_close(s);
        return EINVAL;
    }
    if s.in_ch_layout.order != AV_CHANNEL_ORDER_UNSPEC
        && s.used_ch_layout.nb_channels != s.in_ch_layout.nb_channels
    {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            &format!(
                "Input channel layout {} mismatches specified channel count {}\n",
                l1, s.used_ch_layout.nb_channels
            ),
        );
        swr_close(s);
        return EINVAL;
    }
    debug_assert_ne!(s.used_ch_layout.nb_channels, 0); // av_assert0
    debug_assert_ne!(s.out_ch_count, 0); // av_assert0
    // C: RSC*s->out.ch_count/s->used_ch_layout.nb_channels - RSC <
    //    s->out_sample_rate/(float)s->in_sample_rate - 1.0
    // Left: integer division, then int -> double. Right: float division
    // (the (float) cast), promoted to double for the - 1.0.
    let resample_first_lhs = (s.out_ch_count / s.used_ch_layout.nb_channels - RSC) as f64;
    let resample_first_div = s.out_sample_rate as f32 / s.in_sample_rate as f32;
    let resample_first_rhs = resample_first_div as f64 - 1.0;
    s.resample_first = resample_first_lhs < resample_first_rhs;

    s.in_buffer_ch_count = s.in_ch_count; // s->in_buffer = s->in
    // s->silence = s->in; s->drop_temp = s->out; (conversion buffers, not modeled)

    let ret = swri_dither_init(s, s.out_sample_fmt, s.int_sample_fmt);
    if ret < 0 {
        swr_close(s);
        return ret;
    }

    // s->resample is NULL and s->channel_map is None:
    if !s.rematrix && s.channel_map.is_none() && s.dither_method == SWR_DITHER_NONE {
        s.full_convert = swri_audio_convert_alloc(
            s.out_sample_fmt,
            s.in_sample_fmt,
            s.in_ch_count,
            None,
        );
        // fall through to the generic path for conversions that have no
        // direct implementation (e.g. DSD input to non-float output)
        if s.full_convert.is_some() {
            return 0;
        }
    }

    s.in_convert = swri_audio_convert_alloc(
        s.int_sample_fmt,
        s.in_sample_fmt,
        s.used_ch_layout.nb_channels,
        s.channel_map.clone(),
    );
    s.out_convert = swri_audio_convert_alloc(
        s.out_sample_fmt,
        s.int_sample_fmt,
        s.out_ch_count,
        None,
    );

    if s.in_convert.is_none() || s.out_convert.is_none() {
        av_log(
            s.log_ctx.as_ref(),
            AV_LOG_ERROR,
            &format!(
                "Cannot convert {} sample format to {} sample format\n",
                av_get_sample_fmt_name(if s.in_convert.is_none() {
                    s.in_sample_fmt
                } else {
                    s.int_sample_fmt
                })
                .unwrap_or("(null)"),
                av_get_sample_fmt_name(if s.in_convert.is_none() {
                    s.int_sample_fmt
                } else {
                    s.out_sample_fmt
                })
                .unwrap_or("(null)")
            ),
        );
        swr_close(s);
        return EINVAL;
    }

    // postin/preout/midbuf: channel_map is None and resample is NULL, so the
    // C adjustments are no-ops; the AudioData copies and set_audiodata_fmt
    // calls only feed the conversion DSP (not modeled).
    //
    // s->dither.noise = s->preout; s->dither.temp = s->preout; and the
    // dither.method > SWR_DITHER_NS noise setup are conversion state.
    //
    // if (s->rematrix || s->dither.method) swri_rematrix_init(s) — rematrix
    // is false and swri_dither_init() leaves method 0 for DSD input; a
    // non-DSD input with active dithering hits the unported rematrix init.
    if s.rematrix || s.dither_method != SWR_DITHER_NONE {
        swr_close(s);
        return EINVAL;
    }

    0
}

// ---------------------------------------------------------------- dsd.c

/// `ff_dsd_to_pcm_init()` (libavcodec/dsd.c): (re)create a libswresample
/// context converting `AV_SAMPLE_FMT_DSD` to `avctx->sample_fmt` at the same
/// sample rate.
///
/// This is a transitional helper for the deprecated in-decoder DSD to PCM
/// conversion. Only available if `CONFIG_SWRESAMPLE && FF_API_DSD_PCM`
/// (both true in release/9.1; see module docs).
///
/// # Errors
///
/// Returns the C `int` result: 0 on success (the warning is logged and
/// `*swrp` receives the context), or the negative `swr_alloc_set_opts2()` /
/// `swr_init()` error code (with `*swrp` left NULL).
pub fn ff_dsd_to_pcm_init(avctx: &AVCodecContext, swrp: &mut Option<SwrContext>) -> i32 {
    let mut swr: Option<SwrContext> = None;

    swr_free(swrp);

    let ret = swr_alloc_set_opts2(
        &mut swr,
        &avctx.ch_layout(),
        avctx.sample_fmt,
        avctx.sample_rate(),
        &avctx.ch_layout(),
        AV_SAMPLE_FMT_DSD,
        avctx.sample_rate(),
        0,
        Some(&avctx.opts),
    );
    if ret < 0 {
        return ret;
    }

    let ret = swr_init(swr.as_mut().expect("swr_alloc_set_opts2 success"));
    if ret < 0 {
        swr_free(&mut swr);
        return ret;
    }

    av_log(
        Some(&avctx.opts),
        AV_LOG_WARNING,
        "Converting DSD to PCM in the decoder is deprecated and will be removed. Set request_sample_fmt to AV_SAMPLE_FMT_DSD to receive the raw bitstream, and use libswresample to convert it to PCM when needed.\n",
    );

    *swrp = swr;
    0
}

// ---------------------------------------------------------------- printf helpers

/// C `printf("%f", v)` (fixed 6 decimals) for the option-range error log.
fn c_printf_f(v: f64) -> String {
    format!("{v:.6}")
}

/// C `printf("%g", v)` (default precision 6) for the option-range error log.
///
/// Only the `options[]` range bounds reach this (`-1`, `0`, `INT_MAX`); the
/// general algorithm is implemented for completeness.
fn c_printf_g(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf".to_string() } else { "inf".to_string() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let neg = v < 0.0;
    let a = v.abs();
    // X = decimal exponent (C derives it from the binary exponent; the
    // shortest scientific form gives the same X for normal doubles).
    let e_str = format!("{a:e}");
    let x: i32 = e_str
        .split_once('e')
        .and_then(|(_, e)| e.parse().ok())
        .unwrap_or(0);
    let body = if x < -4 || x >= 6 {
        // %e with precision 5, trailing zeros stripped, exponent signed + 2 digits
        let mant = format!("{a:.5e}");
        let (m, e) = mant.split_once('e').unwrap_or((&mant, "0"));
        let exp: i32 = e.parse().unwrap_or(0);
        format!("{}e{:+03}", strip_trailing_zeros(m), exp)
    } else {
        // %f with precision 5 - X, trailing zeros stripped
        let prec = (5 - x).max(0) as usize;
        strip_trailing_zeros(&format!("{a:.prec$}"))
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

/// `%g`/`%f` trailing-zero stripping (C `%g` without the `#` flag).
fn strip_trailing_zeros(s: &str) -> String {
    if let Some(dot) = s.find('.') {
        let mut end = s.len();
        while end > dot + 1 && s.as_bytes()[end - 1] == b'0' {
            end -= 1;
        }
        let mut out = s[..end].to_string();
        if out.ends_with('.') {
            out.pop();
        }
        out
    } else {
        s.to_string()
    }
}

// ---------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printf_g_matches_c() {
        // Expected values verified with Python "%g" % v (C printf semantics).
        assert_eq!(c_printf_g(-1.0), "-1");
        assert_eq!(c_printf_g(0.0), "0");
        assert_eq!(c_printf_g(2147483647.0), "2.14748e+09");
        assert_eq!(c_printf_g(2.0), "2");
        assert_eq!(c_printf_g(1e-5), "1e-05");
        assert_eq!(c_printf_g(1000.0), "1000");
        assert_eq!(c_printf_g(0.0001), "0.0001");
        assert_eq!(c_printf_g(1234567.0), "1.23457e+06");
        assert_eq!(c_printf_g(1e7), "1e+07");
        assert_eq!(c_printf_g(-0.0), "-0");
        assert_eq!(c_printf_g(f64::NAN), "nan");
        assert_eq!(c_printf_g(f64::INFINITY), "inf");
    }

    #[test]
    fn printf_f_matches_c() {
        assert_eq!(c_printf_f(-2.0), "-2.000000");
        assert_eq!(c_printf_f(0.0), "0.000000");
        assert_eq!(c_printf_f(2147483647.0), "2147483647.000000");
    }

    #[test]
    fn channel_layout_default_first_match() {
        // Channel count -> first channel_layout_map[] match (popcounts
        // verified against the C table; e.g. hexagonal is 6 channels, 7.1.6
        // and 9.1.4 are both 14 with 7.1.6 first, and 9/11/13 have no
        // entry at all).
        let expected: &[(i32, u64)] = &[
            (1, 0x4),       // mono
            (2, 0x3),       // stereo
            (3, 0xB),       // 2.1
            (4, 0x107),     // 4.0
            (5, 0x37),      // 5.0
            (6, 0x3F),      // 5.1
            (7, 0x70F),     // 6.1
            (8, 0x63F),     // 7.1
            (10, 0x2D60F),  // 5.1.4
            (12, 0x2FE0F),  // 5.1.6
            (14, 0x2FE3F),  // 7.1.6
            (16, 0x3_0000_2D6FF), // 9.1.6
            (24, 0x1F_8000_3FFFF), // 22.2
        ];
        for &(n, mask) in expected {
            let mut l = AVChannelLayout::default();
            av_channel_layout_default(&mut l, n);
            assert_eq!(l.order, AV_CHANNEL_ORDER_NATIVE, "nb={n}");
            assert_eq!(l.mask, mask, "nb={n}");
            assert_eq!(l.nb_channels, n, "nb={n}");
        }
        // Not in the map: UNSPEC fallback, mask/map left untouched (C).
        for &n in &[0, 9, 11, 13, 15, 23, 25, 100] {
            let mut l = AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels: 7,
                mask: 0x7F,
                map: Vec::new(),
            };
            av_channel_layout_default(&mut l, n);
            assert_eq!(l.order, AV_CHANNEL_ORDER_UNSPEC, "nb={n}");
            assert_eq!(l.nb_channels, n, "nb={n}");
            assert_eq!(l.mask, 0x7F, "nb={n}");
        }
    }

    #[test]
    fn fmt_pair_table() {
        let non_dsd = [
            AV_SAMPLE_FMT_U8,
            AV_SAMPLE_FMT_S16,
            AV_SAMPLE_FMT_S32,
            AV_SAMPLE_FMT_FLT,
            AV_SAMPLE_FMT_DBL,
            AV_SAMPLE_FMT_S64,
        ];
        for &o in &non_dsd {
            for &i in &non_dsd {
                assert!(fmt_pair_to_conv_functions(o, i), "packed {o}<-{i}");
            }
        }
        // The only DSD-input pairs: (FLT, DSD) and (DSD, DSD), by packed fmt.
        assert!(fmt_pair_to_conv_functions(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_DSD));
        assert!(fmt_pair_to_conv_functions(AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DSD));
        assert!(fmt_pair_to_conv_functions(AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_DSD));
        assert!(!fmt_pair_to_conv_functions(AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DSD));
        assert!(!fmt_pair_to_conv_functions(AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_DSD));
        assert!(!fmt_pair_to_conv_functions(AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_FLT));
        assert!(!fmt_pair_to_conv_functions(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_DSD));
        assert!(!fmt_pair_to_conv_functions(AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_DSD));
        assert!(!fmt_pair_to_conv_functions(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_NONE));
    }

    #[test]
    fn swr_alloc_defaults() {
        let s = swr_alloc();
        assert_eq!(s.in_sample_fmt, AV_SAMPLE_FMT_NONE);
        assert_eq!(s.out_sample_fmt, AV_SAMPLE_FMT_NONE);
        assert_eq!(s.in_sample_rate, 0);
        assert_eq!(s.out_sample_rate, 0);
        assert_eq!(s.flags, 0);
        assert_eq!(s.user_int_sample_fmt, AV_SAMPLE_FMT_NONE);
        assert_eq!(s.user_dither_method, 0);
        assert_eq!(s.engine, SWR_ENGINE_SWR);
        assert_eq!(s.rematrix_volume, 1.0);
        assert!(!s.rematrix_custom);
        assert!(s.channel_map.is_none());
        assert_eq!(s.dither_scale, 1.0);
        assert_eq!(s.dither_output_sample_bits, 0);
        assert_eq!(s.async_, 0.0);
        assert_eq!(s.firstpts_in_samples, AV_NOPTS_VALUE);
        assert_eq!(s.min_compensation, f32::MAX);
        assert_eq!(s.max_soft_compensation, 0.0);
        assert_eq!(s.filter_size, 32);
        assert_eq!(s.phase_shift, 10);
        assert!(s.linear_interp);
        assert!(s.exact_rational);
        assert_eq!(s.cutoff, 0.0);
        assert_eq!(s.filter_type, SWR_FILTER_TYPE_KAISER);
        assert_eq!(s.kaiser_beta, 9.0);
        assert_eq!(s.precision, 20.0);
        assert!(!s.cheby);
        assert_eq!(s.firstpts, AV_NOPTS_VALUE);
        assert_eq!(s.log_level_offset, 0);
        assert!(s.log_ctx.is_none());
        assert!(!swr_is_initialized(&s));
    }

    #[test]
    fn swri_dither_init_dsd_input_scale_zero() {
        // For DSD input no scale condition matches: scale == 0, method 0.
        let mut s = swr_alloc();
        s.log_ctx = None;
        s.in_sample_rate = 44100;
        s.out_sample_rate = 44100;
        assert_eq!(swri_dither_init(&mut s, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DSD), 0);
        assert_eq!(s.dither_method, SWR_DITHER_NONE);
        // method range check: (TRIANGULAR_HIGHPASS, NS] -> EINVAL
        // (NS_LIPSHITZ = 65 is above NS = 64 and therefore allowed).
        let mut s = swr_alloc();
        s.dither_method = SWR_DITHER_NS;
        assert_eq!(swri_dither_init(&mut s, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16), EINVAL);
        s.dither_method = SWR_DITHER_TRIANGULAR_HIGHPASS;
        assert_eq!(swri_dither_init(&mut s, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16), 0);
        s.dither_method = SWR_DITHER_NS_LIPSHITZ;
        assert_eq!(swri_dither_init(&mut s, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16), 0);
    }

    #[test]
    fn swri_dither_init_ns_lookup() {
        // S16 -> U8 gives scale = 256 != 0; Lipshitz exists only at 44100.
        let mut s = swr_alloc();
        s.out_sample_rate = 44100;
        s.in_sample_rate = 44100;
        s.dither_method = SWR_DITHER_NS_LIPSHITZ;
        assert_eq!(swri_dither_init(&mut s, AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16), 0);
        assert_eq!(s.dither_method, SWR_DITHER_NS_LIPSHITZ);
        assert_eq!(s.dither_ns_taps, 5);
        assert!(s.dither_ns_scale_1 != 0.0);
        // 48000: no Lipshitz filter -> warning + triangular hp fallback.
        let mut s = swr_alloc();
        s.out_sample_rate = 48000;
        s.in_sample_rate = 48000;
        s.dither_method = SWR_DITHER_NS_LIPSHITZ;
        assert_eq!(swri_dither_init(&mut s, AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16), 0);
        assert_eq!(s.dither_method, SWR_DITHER_TRIANGULAR_HIGHPASS);
    }
}
