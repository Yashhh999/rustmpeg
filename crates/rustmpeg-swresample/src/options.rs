//! `SwrContext` AVOptions - literal port of `libswresample/options.c`
//! (release/9.1): the complete 66-entry option table (including named
//! constants), its `AVClass` (`swr_get_class`) and `swr_alloc`.
//!
//! Offsets are symbolic ([`SwrField`] slots, not C byte offsets): the Rust
//! `SwrContext` layout differs from the C one, so each C field gets a unique
//! 8-byte slot; aliases that share a C `offsetof` share the slot exactly like
//! in C (`isr`/`in_sample_rate`, `flags`/`swr_flags`, `cutoff`/
//! `resample_cutoff`, ...). The `AVClass` matches `options.c`'s `av_class`:
//! class name `SWResampler`, item name `SWR`, category
//! `AV_CLASS_CATEGORY_SWRESAMPLER`, version `LIBAVUTIL_VERSION_INT`, and the
//! `log_level_offset` / `log_ctx` offsets.
//!
//! The table is verified byte-for-byte against the `SWResampler AVOptions:`
//! block of `ffmpeg -hide_banner -h filter=aresample` (system FFmpeg 9.1)
//! in `tests/oracle_resample.rs`.
//!
//! Documented limits:
//! - Options whose fields only the unported soxr engine or the unported
//!   timestamp/async compensator use (`resampler`, `precision`, `cheby`,
//!   `min_comp`, `min_hard_comp`, `comp_duration`, `max_soft_comp`, `async`,
//!   `first_pts`) are accepted and range-checked exactly like C, but their
//!   values are not consumed by the Rust resampler.
//! - `SwrContext` stores the behaviour-bearing options directly; the
//!   [`swr_set_option`]/[`swr_get_option`] helpers bridge them through the
//!   `AVClass`/`OptObject` machinery so aliases, ranges and named constants
//!   behave like `av_opt_set`/`av_opt_get` on a C `SwrContext`.

use std::sync::{Arc, LazyLock};

use rustmpeg_util::opt::{
    av_opt_get, av_opt_get_chlayout, av_opt_get_double, av_opt_get_int, av_opt_set,
    av_opt_set_chlayout, av_opt_set_defaults, av_opt_set_double, av_opt_set_int, class_category,
    AVClass, AVOption, AVOptionType, OptDefaultValue, OptObject, AV_OPT_FLAG_AUDIO_PARAM,
};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;
use rustmpeg_util::{AVChannelCustom, AVChannelLayout as UtilChannelLayout};

use crate::channel_layout::AVChannelLayout;
use crate::context::SwrContext;
use crate::dither::{
    SWR_DITHER_NB, SWR_DITHER_NS_F_WEIGHTED, SWR_DITHER_NS_HIGH_SHIBATA,
    SWR_DITHER_NS_IMPROVED_E_WEIGHTED, SWR_DITHER_NS_LIPSHITZ, SWR_DITHER_NS_LOW_SHIBATA,
    SWR_DITHER_NS_MODIFIED_E_WEIGHTED, SWR_DITHER_NS_SHIBATA, SWR_DITHER_RECTANGULAR,
    SWR_DITHER_TRIANGULAR, SWR_DITHER_TRIANGULAR_HIGHPASS,
};
use crate::rematrix::{
    AV_MATRIX_ENCODING_DOLBY, AV_MATRIX_ENCODING_DPLII, AV_MATRIX_ENCODING_NONE,
};
use crate::resample::FilterType;

/// `SWR_ENGINE_SWR` (swresample.h).
pub const SWR_ENGINE_SWR: i32 = 0;
/// `SWR_ENGINE_SOXR` (swresample.h) - accepted by the option table only.
pub const SWR_ENGINE_SOXR: i32 = 1;
/// `SWR_ENGINE_NB`.
pub const SWR_ENGINE_NB: i32 = 2;

/// `SWR_FILTER_TYPE_CUBIC`.
pub const SWR_FILTER_TYPE_CUBIC: i32 = 0;
/// `SWR_FILTER_TYPE_BLACKMAN_NUTTALL`.
pub const SWR_FILTER_TYPE_BLACKMAN_NUTTALL: i32 = 1;
/// `SWR_FILTER_TYPE_KAISER`.
pub const SWR_FILTER_TYPE_KAISER: i32 = 2;

/// `AV_MATRIX_ENCODING_NB` (libavutil/channel_layout.h).
pub const AV_MATRIX_ENCODING_NB: i32 = 7;

/// `C_30DB` (`M_SQRT1_2`), the default center/surround mix level.
const C_30DB: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Identity of one C `SwrContext` field addressed by the option table.
///
/// Symbolic replacement for `offsetof(SwrContext, field)`: each distinct C
/// field gets a slot; aliases share it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum SwrField {
    LogLevelOffset,
    LogCtx,
    InSampleRate,
    OutSampleRate,
    InSampleFmt,
    OutSampleFmt,
    UserIntSampleFmt,
    UserInChlayout,
    UserOutChlayout,
    UserUsedChlayout,
    Clev,
    Slev,
    LfeMixLevel,
    RematrixVolume,
    RematrixMaxval,
    Flags,
    DitherScale,
    UserDitherMethod,
    FilterSize,
    PhaseShift,
    LinearInterp,
    ExactRational,
    Cutoff,
    Engine,
    Precision,
    Cheby,
    MinCompensation,
    MinHardCompensation,
    SoftCompensationDuration,
    MaxSoftCompensation,
    Async,
    FirstptsInSamples,
    MatrixEncoding,
    FilterType,
    KaiserBeta,
    OutputSampleBits,
}

impl SwrField {
    /// Storage slot in the option object (unique per field, aliases shared).
    #[must_use]
    pub const fn offset(self) -> usize {
        (self as usize + 1) * 8
    }
}

#[allow(clippy::too_many_arguments)]
fn opt(
    name: &str,
    help: &str,
    offset: usize,
    ty: AVOptionType,
    default: OptDefaultValue,
    min: f64,
    max: f64,
    flags: i32,
) -> AVOption {
    AVOption::new(name, help, offset, ty, default)
        .range(min, max)
        .flags_bits(flags)
}

const PARAM: i32 = AV_OPT_FLAG_AUDIO_PARAM;
const INT_MAX: f64 = i32::MAX as f64;
const INT_MIN: f64 = i32::MIN as f64;
const FLT_MAX: f64 = f32::MAX as f64;

fn const_opt(name: &str, help: &str, unit: &str, value: i64) -> AVOption {
    AVOption::new(
        name,
        help,
        0,
        AVOptionType::CONST,
        OptDefaultValue::Int(value),
    )
    .range(INT_MIN, INT_MAX)
    .flags_bits(PARAM)
    .unit(unit)
}

static SWR_OPTIONS: LazyLock<Vec<AVOption>> = LazyLock::new(|| {
    vec![
        opt("isr", "set input sample rate", SwrField::InSampleRate.offset(), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, INT_MAX, PARAM),
        opt("in_sample_rate", "set input sample rate", SwrField::InSampleRate.offset(), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, INT_MAX, PARAM),
        opt("osr", "set output sample rate", SwrField::OutSampleRate.offset(), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, INT_MAX, PARAM),
        opt("out_sample_rate", "set output sample rate", SwrField::OutSampleRate.offset(), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, INT_MAX, PARAM),
        opt("isf", "set input sample format", SwrField::InSampleFmt.offset(), AVOptionType::SAMPLE_FMT, OptDefaultValue::Int(-1), -1.0, INT_MAX, PARAM),
        opt("in_sample_fmt", "set input sample format", SwrField::InSampleFmt.offset(), AVOptionType::SAMPLE_FMT, OptDefaultValue::Int(-1), -1.0, INT_MAX, PARAM),
        opt("osf", "set output sample format", SwrField::OutSampleFmt.offset(), AVOptionType::SAMPLE_FMT, OptDefaultValue::Int(-1), -1.0, INT_MAX, PARAM),
        opt("out_sample_fmt", "set output sample format", SwrField::OutSampleFmt.offset(), AVOptionType::SAMPLE_FMT, OptDefaultValue::Int(-1), -1.0, INT_MAX, PARAM),
        opt("tsf", "set internal sample format", SwrField::UserIntSampleFmt.offset(), AVOptionType::SAMPLE_FMT, OptDefaultValue::Int(-1), -1.0, INT_MAX, PARAM),
        opt("internal_sample_fmt", "set internal sample format", SwrField::UserIntSampleFmt.offset(), AVOptionType::SAMPLE_FMT, OptDefaultValue::Int(-1), -1.0, INT_MAX, PARAM),
        opt("ichl", "set input channel layout", SwrField::UserInChlayout.offset(), AVOptionType::CHLAYOUT, OptDefaultValue::Str(None), 0.0, 0.0, PARAM).unit("chlayout"),
        opt("in_chlayout", "set input channel layout", SwrField::UserInChlayout.offset(), AVOptionType::CHLAYOUT, OptDefaultValue::Str(None), 0.0, 0.0, PARAM).unit("chlayout"),
        opt("ochl", "set output channel layout", SwrField::UserOutChlayout.offset(), AVOptionType::CHLAYOUT, OptDefaultValue::Str(None), 0.0, 0.0, PARAM).unit("chlayout"),
        opt("out_chlayout", "set output channel layout", SwrField::UserOutChlayout.offset(), AVOptionType::CHLAYOUT, OptDefaultValue::Str(None), 0.0, 0.0, PARAM).unit("chlayout"),
        opt("uchl", "set used channel layout", SwrField::UserUsedChlayout.offset(), AVOptionType::CHLAYOUT, OptDefaultValue::Str(None), 0.0, 0.0, PARAM).unit("chlayout"),
        opt("used_chlayout", "set used channel layout", SwrField::UserUsedChlayout.offset(), AVOptionType::CHLAYOUT, OptDefaultValue::Str(None), 0.0, 0.0, PARAM).unit("chlayout"),
        opt("clev", "set center mix level", SwrField::Clev.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(C_30DB), -32.0, 32.0, PARAM),
        opt("center_mix_level", "set center mix level", SwrField::Clev.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(C_30DB), -32.0, 32.0, PARAM),
        opt("slev", "set surround mix level", SwrField::Slev.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(C_30DB), -32.0, 32.0, PARAM),
        opt("surround_mix_level", "set surround mix Level", SwrField::Slev.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(C_30DB), -32.0, 32.0, PARAM),
        opt("lfe_mix_level", "set LFE mix level", SwrField::LfeMixLevel.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(0.0), -32.0, 32.0, PARAM),
        opt("rmvol", "set rematrix volume", SwrField::RematrixVolume.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(1.0), -1000.0, 1000.0, PARAM),
        opt("rematrix_volume", "set rematrix volume", SwrField::RematrixVolume.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(1.0), -1000.0, 1000.0, PARAM),
        opt("rematrix_maxval", "set rematrix maxval", SwrField::RematrixMaxval.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(0.0), 0.0, 1000.0, PARAM),
        opt("flags", "set flags", SwrField::Flags.offset(), AVOptionType::FLAGS, OptDefaultValue::Int(0), 0.0, u32::MAX as f64, PARAM).unit("flags"),
        opt("swr_flags", "set flags", SwrField::Flags.offset(), AVOptionType::FLAGS, OptDefaultValue::Int(0), 0.0, u32::MAX as f64, PARAM).unit("flags"),
        const_opt("res", "force resampling", "flags", 1),
        opt("dither_scale", "set dither scale", SwrField::DitherScale.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(1.0), 0.0, INT_MAX, PARAM),
        opt("dither_method", "set dither method", SwrField::UserDitherMethod.offset(), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, (SWR_DITHER_NB - 1) as f64, PARAM).unit("dither_method"),
        const_opt("rectangular", "select rectangular dither", "dither_method", SWR_DITHER_RECTANGULAR as i64),
        const_opt("triangular", "select triangular dither", "dither_method", SWR_DITHER_TRIANGULAR as i64),
        const_opt("triangular_hp", "select triangular dither with high pass", "dither_method", SWR_DITHER_TRIANGULAR_HIGHPASS as i64),
        const_opt("lipshitz", "select Lipshitz noise shaping dither", "dither_method", SWR_DITHER_NS_LIPSHITZ as i64),
        const_opt("shibata", "select Shibata noise shaping dither", "dither_method", SWR_DITHER_NS_SHIBATA as i64),
        const_opt("low_shibata", "select low Shibata noise shaping dither", "dither_method", SWR_DITHER_NS_LOW_SHIBATA as i64),
        const_opt("high_shibata", "select high Shibata noise shaping dither", "dither_method", SWR_DITHER_NS_HIGH_SHIBATA as i64),
        const_opt("f_weighted", "select f-weighted noise shaping dither", "dither_method", SWR_DITHER_NS_F_WEIGHTED as i64),
        const_opt("modified_e_weighted", "select modified-e-weighted noise shaping dither", "dither_method", SWR_DITHER_NS_MODIFIED_E_WEIGHTED as i64),
        const_opt("improved_e_weighted", "select improved-e-weighted noise shaping dither", "dither_method", SWR_DITHER_NS_IMPROVED_E_WEIGHTED as i64),
        opt("filter_size", "set swr resampling filter size", SwrField::FilterSize.offset(), AVOptionType::INT, OptDefaultValue::Int(32), 0.0, INT_MAX, PARAM),
        opt("phase_shift", "set swr resampling phase shift", SwrField::PhaseShift.offset(), AVOptionType::INT, OptDefaultValue::Int(10), 0.0, 24.0, PARAM),
        opt("linear_interp", "enable linear interpolation", SwrField::LinearInterp.offset(), AVOptionType::BOOL, OptDefaultValue::Int(1), 0.0, 1.0, PARAM),
        opt("exact_rational", "enable exact rational", SwrField::ExactRational.offset(), AVOptionType::BOOL, OptDefaultValue::Int(1), 0.0, 1.0, PARAM),
        opt("cutoff", "set cutoff frequency ratio", SwrField::Cutoff.offset(), AVOptionType::DOUBLE, OptDefaultValue::Double(0.0), 0.0, 1.0, PARAM),
        opt("resample_cutoff", "set cutoff frequency ratio", SwrField::Cutoff.offset(), AVOptionType::DOUBLE, OptDefaultValue::Double(0.0), 0.0, 1.0, PARAM),
        opt("resampler", "set resampling Engine", SwrField::Engine.offset(), AVOptionType::INT, OptDefaultValue::Int(SWR_ENGINE_SWR as i64), 0.0, (SWR_ENGINE_NB - 1) as f64, PARAM).unit("resampler"),
        const_opt("swr", "select SW Resampler", "resampler", SWR_ENGINE_SWR as i64),
        const_opt("soxr", "select SoX Resampler", "resampler", SWR_ENGINE_SOXR as i64),
        opt("precision", "set soxr resampling precision (in bits)", SwrField::Precision.offset(), AVOptionType::DOUBLE, OptDefaultValue::Double(20.0), 15.0, 33.0, PARAM),
        opt("cheby", "enable soxr Chebyshev passband & higher-precision irrational ratio approximation", SwrField::Cheby.offset(), AVOptionType::BOOL, OptDefaultValue::Int(0), 0.0, 1.0, PARAM),
        opt("min_comp", "set minimum difference between timestamps and audio data (in seconds) below which no timestamp compensation of either kind is applied", SwrField::MinCompensation.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(FLT_MAX), 0.0, FLT_MAX, PARAM),
        opt("min_hard_comp", "set minimum difference between timestamps and audio data (in seconds) to trigger padding/trimming the data.", SwrField::MinHardCompensation.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(0.1), 0.0, INT_MAX, PARAM),
        opt("comp_duration", "set duration (in seconds) over which data is stretched/squeezed to make it match the timestamps.", SwrField::SoftCompensationDuration.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(1.0), 0.0, INT_MAX, PARAM),
        opt("max_soft_comp", "set maximum factor by which data is stretched/squeezed to make it match the timestamps.", SwrField::MaxSoftCompensation.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(0.0), INT_MIN, INT_MAX, PARAM),
        opt("async", "simplified 1 parameter audio timestamp matching, 0(disabled), 1(filling and trimming), >1(maximum stretch/squeeze in samples per second)", SwrField::Async.offset(), AVOptionType::FLOAT, OptDefaultValue::Double(0.0), INT_MIN, INT_MAX, PARAM),
        opt("first_pts", "Assume the first pts should be this value (in samples).", SwrField::FirstptsInSamples.offset(), AVOptionType::INT64, OptDefaultValue::Int(i64::MIN), i64::MIN as f64, i64::MAX as f64, PARAM),
        opt("matrix_encoding", "set matrixed stereo encoding", SwrField::MatrixEncoding.offset(), AVOptionType::INT, OptDefaultValue::Int(AV_MATRIX_ENCODING_NONE as i64), AV_MATRIX_ENCODING_NONE as f64, (AV_MATRIX_ENCODING_NB - 1) as f64, PARAM).unit("matrix_encoding"),
        const_opt("none", "select none", "matrix_encoding", AV_MATRIX_ENCODING_NONE as i64),
        const_opt("dolby", "select Dolby", "matrix_encoding", AV_MATRIX_ENCODING_DOLBY as i64),
        const_opt("dplii", "select Dolby Pro Logic II", "matrix_encoding", AV_MATRIX_ENCODING_DPLII as i64),
        opt("filter_type", "select swr filter type", SwrField::FilterType.offset(), AVOptionType::INT, OptDefaultValue::Int(SWR_FILTER_TYPE_KAISER as i64), SWR_FILTER_TYPE_CUBIC as f64, SWR_FILTER_TYPE_KAISER as f64, PARAM).unit("filter_type"),
        const_opt("cubic", "select cubic", "filter_type", SWR_FILTER_TYPE_CUBIC as i64),
        const_opt("blackman_nuttall", "select Blackman Nuttall windowed sinc", "filter_type", SWR_FILTER_TYPE_BLACKMAN_NUTTALL as i64),
        const_opt("kaiser", "select Kaiser windowed sinc", "filter_type", SWR_FILTER_TYPE_KAISER as i64),
        opt("kaiser_beta", "set swr Kaiser window beta", SwrField::KaiserBeta.offset(), AVOptionType::DOUBLE, OptDefaultValue::Double(9.0), 2.0, 16.0, PARAM),
        opt("output_sample_bits", "set swr number of output sample bits", SwrField::OutputSampleBits.offset(), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, 64.0, PARAM),
    ]
});

/// `options[]` from `libswresample/options.c` (upstream source order).
#[must_use]
pub fn swr_options() -> &'static [AVOption] {
    &SWR_OPTIONS
}

fn context_to_name(_ptr: &OptObject) -> String {
    "SWR".to_string()
}

static SWR_CLASS: LazyLock<Arc<AVClass>> = LazyLock::new(|| {
    let mut class = AVClass::with_options("SWResampler", swr_options().to_vec());
    class.item_name = Some(context_to_name);
    class.version = LIBAVUTIL_VERSION_INT;
    class.log_level_offset_offset = SwrField::LogLevelOffset.offset();
    class.parent_log_context_offset = SwrField::LogCtx.offset();
    class.category = class_category::SWRESAMPLER;
    Arc::new(class)
});

/// `swr_get_class()`: the `SwrContext` `AVClass`.
#[must_use]
pub fn swr_get_class() -> &'static Arc<AVClass> {
    &SWR_CLASS
}

/// `swr_alloc()`: a new `SwrContext` with `av_opt_set_defaults` applied.
///
/// The defaults of the behaviour-bearing fields are already installed by
/// [`SwrContext::new`]; this function is the C-named constructor.
#[must_use]
pub fn swr_alloc() -> SwrContext {
    SwrContext::new()
}

/// Convert the crate's `AVChannelLayout` to the `rustmpeg-util` one used by
/// `OptObject` and `AVFrame`.
#[must_use]
pub fn to_util_chlayout(l: &AVChannelLayout) -> UtilChannelLayout {
    UtilChannelLayout {
        order: l.order,
        nb_channels: l.nb_channels,
        mask: l.mask,
        map: l
            .map
            .iter()
            .map(|&id| AVChannelCustom {
                id,
                name: String::new(),
            })
            .collect(),
    }
}

/// Convert a `rustmpeg-util` `AVChannelLayout` to the crate's one.
#[must_use]
pub fn from_util_chlayout(l: &UtilChannelLayout) -> AVChannelLayout {
    AVChannelLayout {
        order: l.order,
        nb_channels: l.nb_channels,
        mask: l.mask,
        map: l.map.iter().map(|c| c.id).collect(),
    }
}

fn set_layout(obj: &mut OptObject, name: &str, layout: &AVChannelLayout) {
    let ret = av_opt_set_chlayout(obj, name, &to_util_chlayout(layout), 0);
    debug_assert!(ret >= 0, "av_opt_set_chlayout({name}) failed: {ret}");
}

fn get_layout(obj: &OptObject, name: &str) -> AVChannelLayout {
    from_util_chlayout(&av_opt_get_chlayout(obj, name, 0).unwrap_or_default())
}

/// Copy the fields currently held by `s` into the option object (used before
/// applying a new option so direct field writes are not lost).
fn context_to_object(s: &SwrContext, obj: &mut OptObject) {
    use SwrField as F;
    let ints: &[(F, &str, i64)] = &[
        (F::InSampleRate, "in_sample_rate", i64::from(s.in_sample_rate)),
        (F::OutSampleRate, "out_sample_rate", i64::from(s.out_sample_rate)),
        (F::InSampleFmt, "in_sample_fmt", i64::from(s.in_sample_fmt)),
        (F::OutSampleFmt, "out_sample_fmt", i64::from(s.out_sample_fmt)),
        (F::UserIntSampleFmt, "internal_sample_fmt", i64::from(s.user_int_sample_fmt)),
        (F::Flags, "flags", i64::from(s.flags)),
        (F::UserDitherMethod, "dither_method", i64::from(s.user_dither_method)),
        (F::FilterSize, "filter_size", i64::from(s.filter_size)),
        (F::PhaseShift, "phase_shift", i64::from(s.phase_shift)),
        (F::LinearInterp, "linear_interp", i64::from(s.linear_interp)),
        (F::ExactRational, "exact_rational", i64::from(s.exact_rational)),
        (F::MatrixEncoding, "matrix_encoding", i64::from(s.matrix_encoding)),
        (F::FilterType, "filter_type", i64::from(s.filter_type.as_i32())),
        (F::OutputSampleBits, "output_sample_bits", i64::from(s.dither.output_sample_bits)),
    ];
    for &(_, name, value) in ints {
        let ret = av_opt_set_int(obj, name, value, 0);
        debug_assert!(ret >= 0, "av_opt_set_int({name}) failed: {ret}");
    }
    let doubles: &[(&str, f64)] = &[
        ("dither_scale", f64::from(s.dither.scale)),
        ("clev", f64::from(s.clev)),
        ("slev", f64::from(s.slev)),
        ("lfe_mix_level", f64::from(s.lfe_mix_level)),
        ("rematrix_volume", f64::from(s.rematrix_volume)),
        ("rematrix_maxval", f64::from(s.rematrix_maxval)),
        ("cutoff", s.cutoff),
        ("kaiser_beta", s.kaiser_beta),
    ];
    for &(name, value) in doubles {
        let ret = av_opt_set_double(obj, name, value, 0);
        debug_assert!(ret >= 0, "av_opt_set_double({name}) failed: {ret}");
    }
    set_layout(obj, "in_chlayout", &s.user_in_chlayout);
    set_layout(obj, "out_chlayout", &s.user_out_chlayout);
    set_layout(obj, "used_chlayout", &s.user_used_chlayout);
}

/// Copy the behaviour-bearing option values from the option object back into
/// `s`.
fn object_to_context(obj: &OptObject, s: &mut SwrContext) {
    let get_i = |name: &str| av_opt_get_int(obj, name, 0).unwrap_or(0);
    let get_d = |name: &str| av_opt_get_double(obj, name, 0).unwrap_or(0.0);
    s.in_sample_rate = get_i("in_sample_rate") as i32;
    s.out_sample_rate = get_i("out_sample_rate") as i32;
    s.in_sample_fmt = get_i("in_sample_fmt") as i32;
    s.out_sample_fmt = get_i("out_sample_fmt") as i32;
    s.user_int_sample_fmt = get_i("internal_sample_fmt") as i32;
    s.user_in_chlayout = get_layout(obj, "in_chlayout");
    s.user_out_chlayout = get_layout(obj, "out_chlayout");
    s.user_used_chlayout = get_layout(obj, "used_chlayout");
    s.clev = get_d("center_mix_level") as f32;
    s.slev = get_d("surround_mix_level") as f32;
    s.lfe_mix_level = get_d("lfe_mix_level") as f32;
    s.rematrix_volume = get_d("rematrix_volume") as f32;
    s.rematrix_maxval = get_d("rematrix_maxval") as f32;
    s.flags = get_i("flags") as i32;
    s.dither.scale = get_d("dither_scale") as f32;
    s.user_dither_method = get_i("dither_method") as i32;
    s.filter_size = get_i("filter_size") as i32;
    s.phase_shift = get_i("phase_shift") as i32;
    s.linear_interp = get_i("linear_interp") != 0;
    s.exact_rational = get_i("exact_rational") != 0;
    s.cutoff = get_d("cutoff");
    s.matrix_encoding = get_i("matrix_encoding") as i32;
    s.filter_type = FilterType::from_i32(get_i("filter_type") as i32);
    s.kaiser_beta = get_d("kaiser_beta");
    s.dither.output_sample_bits = get_i("output_sample_bits") as i32;
}

/// Build an `OptObject` from `s`'s current option values, with all defaults
/// applied first (the C `SwrContext` memory is the option object itself).
#[must_use]
pub fn swr_option_object(s: &SwrContext) -> OptObject {
    let mut obj = OptObject::new(Arc::clone(swr_get_class()));
    av_opt_set_defaults(&mut obj);
    context_to_object(s, &mut obj);
    obj
}

/// `av_opt_set()` on a `SwrContext` option. Accepts every alias and named
/// constant of `options.c`, performs C's range/type validation and updates
/// the fields the Rust `SwrContext` implements.
///
/// # Errors
///
/// Returns the exact `av_opt_set()` error (`AVERROR_OPTION_NOT_FOUND`,
/// `AVERROR(EINVAL)`, `AVERROR(ERANGE)` = -34, ...).
pub fn swr_set_option(s: &mut SwrContext, name: &str, value: Option<&str>) -> Result<(), i32> {
    let mut obj = swr_option_object(s);
    let ret = av_opt_set(&mut obj, name, value, 0);
    if ret < 0 {
        return Err(ret);
    }
    object_to_context(&obj, s);
    Ok(())
}

/// `av_opt_get()` on a `SwrContext` option as text.
///
/// # Errors
///
/// Returns the exact `av_opt_get()` error (e.g. `AVERROR_OPTION_NOT_FOUND`).
pub fn swr_get_option(s: &SwrContext, name: &str) -> Result<String, i32> {
    let obj = swr_option_object(s);
    let mut out = None;
    let ret = av_opt_get(&obj, name, 0, &mut out);
    if ret < 0 {
        return Err(ret);
    }
    Ok(out.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_shape_and_aliases() {
        let opts = swr_options();
        assert_eq!(opts.len(), 66);
        let names: Vec<&str> = opts.iter().map(|o| o.name.as_str()).collect();
        for required in [
            "isr", "in_sample_rate", "osf", "ochl", "clev", "swr_flags", "res",
            "dither_method", "lipshitz", "resampler", "soxr", "matrix_encoding",
            "dplii", "filter_type", "kaiser_beta", "output_sample_bits",
        ] {
            assert!(names.contains(&required), "missing {required}");
        }
        // Aliases share offsets.
        let find = |n: &str| opts.iter().find(|o| o.name == n).unwrap();
        assert_eq!(find("isr").offset, find("in_sample_rate").offset);
        assert_eq!(find("clev").offset, find("center_mix_level").offset);
        assert_eq!(find("cutoff").offset, find("resample_cutoff").offset);
        assert_eq!(find("flags").offset, find("swr_flags").offset);
        assert!(find("res").offset == 0);
        assert_eq!(swr_get_class().class_name, "SWResampler");
        assert_eq!(swr_get_class().category, class_category::SWRESAMPLER);
        assert_eq!(swr_get_class().version, LIBAVUTIL_VERSION_INT);
        assert_eq!(swr_get_class().log_level_offset_offset, SwrField::LogLevelOffset.offset());
        assert_eq!(swr_get_class().parent_log_context_offset, SwrField::LogCtx.offset());
        let mut obj = OptObject::new(Arc::clone(swr_get_class()));
        av_opt_set_defaults(&mut obj);
        assert_eq!((class_opt(&obj, "filter_size")), 32);
        assert_eq!((class_opt(&obj, "phase_shift")), 10);
        assert_eq!((class_opt(&obj, "dither_method")), 0);
        assert_eq!((class_opt(&obj, "matrix_encoding")), 0);
        assert_eq!((class_opt(&obj, "filter_type")), 2);
        assert_eq!((class_opt(&obj, "linear_interp")), 1);
        assert_eq!((class_opt(&obj, "exact_rational")), 1);
        assert_eq!((class_opt(&obj, "first_pts")), i64::MIN);
    }

    fn class_opt(obj: &OptObject, name: &str) -> i64 {
        av_opt_get_int(obj, name, 0).unwrap()
    }

    #[test]
    fn set_option_updates_context_fields() {
        let mut s = swr_alloc();
        swr_set_option(&mut s, "isr", Some("44100")).unwrap();
        swr_set_option(&mut s, "osr", Some("48000")).unwrap();
        swr_set_option(&mut s, "isf", Some("s16")).unwrap();
        swr_set_option(&mut s, "osf", Some("fltp")).unwrap();
        swr_set_option(&mut s, "ichl", Some("stereo")).unwrap();
        swr_set_option(&mut s, "ochl", Some("mono")).unwrap();
        swr_set_option(&mut s, "filter_type", Some("blackman_nuttall")).unwrap();
        swr_set_option(&mut s, "dither_method", Some("lipshitz")).unwrap();
        swr_set_option(&mut s, "flags", Some("res")).unwrap();
        swr_set_option(&mut s, "clev", Some("1.0")).unwrap();
        swr_set_option(&mut s, "kaiser_beta", Some("12")).unwrap();
        assert_eq!(s.in_sample_rate, 44100);
        assert_eq!(s.out_sample_rate, 48000);
        assert_eq!(s.in_sample_fmt, rustmpeg_util::AV_SAMPLE_FMT_S16);
        assert_eq!(s.out_sample_fmt, rustmpeg_util::AV_SAMPLE_FMT_FLTP);
        assert_eq!(s.user_in_chlayout.nb_channels, 2);
        assert_eq!(s.user_out_chlayout.nb_channels, 1);
        assert_eq!(s.filter_type, FilterType::BlackmanNuttall);
        assert_eq!(s.user_dither_method, 65);
        assert_eq!(s.flags & crate::context::SWR_FLAG_RESAMPLE, 1);
        assert_eq!(s.clev, 1.0);
        assert_eq!(s.kaiser_beta, 12.0);
        assert_eq!(swr_get_option(&s, "isr").unwrap(), "44100");
        // av_opt_get() renders INT options as their numeric value (the
        // named constant is only used when parsing / showing defaults).
        assert_eq!(swr_get_option(&s, "filter_type").unwrap(), "1");
        assert_eq!(swr_get_option(&s, "dither_method").unwrap(), "65");
        // Out-of-range / unknown option errors follow av_opt_set.
        assert_eq!(
            swr_set_option(&mut s, "phase_shift", Some("25")),
            Err(-34)
        );
        assert_eq!(
            swr_set_option(&mut s, "nope", Some("1")),
            Err(rustmpeg_util::error::AVERROR_OPTION_NOT_FOUND)
        );
        assert_eq!(s.phase_shift, 10);
    }
}
