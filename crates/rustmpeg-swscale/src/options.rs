/*
 * Port of libswscale/options.c (FFmpeg release/9.1).
 *
 * The upstream file defines the AVOption table for SwsContext. This Rust port
 * keeps the option metadata as plain data (name/default/range/unit) and the
 * enum/flag values that the options reference, so the public surface matches
 * the C header (`swscale.h`) and option names are available for callers that
 * configure the scaler by name.
 */

/// `SWS_PARAM_DEFAULT` (swscale.h): sentinel meaning "use the algorithm default".
pub const SWS_PARAM_DEFAULT: i32 = 123_456;

/// `SwsDither` (swscale.h / options.c `sws_dither`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum SwsDither {
    /// disable dithering
    None = 0,
    /// auto-select from preset
    #[default]
    Auto = 1,
    /// ordered dither matrix
    Bayer = 2,
    /// error diffusion
    Ed = 3,
    /// arithmetic addition
    ADither = 4,
    /// arithmetic xor
    XDither = 5,
    /// not part of the ABI
    Nb = 6,
}

impl SwsDither {
    #[must_use]
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Auto),
            2 => Some(Self::Bayer),
            3 => Some(Self::Ed),
            4 => Some(Self::ADither),
            5 => Some(Self::XDither),
            6 => Some(Self::Nb),
            _ => None,
        }
    }
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Auto => "auto",
            Self::Bayer => "bayer",
            Self::Ed => "ed",
            Self::ADither => "a_dither",
            Self::XDither => "x_dither",
            Self::Nb => "nb",
        }
    }
}

/// `SwsAlphaBlend` (swscale.h / options.c `alphablend`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum SwsAlphaBlend {
    #[default]
    None = 0,
    UniformColor = 1,
    Checkerboard = 2,
    /// not part of the ABI
    Nb = 3,
}

impl SwsAlphaBlend {
    #[must_use]
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::UniformColor),
            2 => Some(Self::Checkerboard),
            3 => Some(Self::Nb),
            _ => None,
        }
    }
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::UniformColor => "uniform_color",
            Self::Checkerboard => "checkerboard",
            Self::Nb => "nb",
        }
    }
}

/// `SwsIntent` (swscale.h / options.c `intent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum SwsIntent {
    /// Perceptual tone mapping
    Perceptual = 0,
    /// Relative colorimetric clipping
    #[default]
    RelativeColorimetric = 1,
    /// Saturation mapping
    Saturation = 2,
    /// Absolute colorimetric clipping
    AbsoluteColorimetric = 3,
    /// not part of the ABI
    Nb = 4,
}

impl SwsIntent {
    #[must_use]
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Perceptual),
            1 => Some(Self::RelativeColorimetric),
            2 => Some(Self::Saturation),
            3 => Some(Self::AbsoluteColorimetric),
            4 => Some(Self::Nb),
            _ => None,
        }
    }
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Perceptual => "perceptual",
            Self::RelativeColorimetric => "relative_colorimetric",
            Self::Saturation => "saturation",
            Self::AbsoluteColorimetric => "absolute_colorimetric",
            Self::Nb => "nb",
        }
    }
}

/// `SwsScaler` / `SWS_SCALE_*` (swscale.h / options.c `scaler`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum SwsScaler {
    #[default]
    Auto = 0,
    Bilinear = 1,
    Bicubic = 2,
    Point = 3,
    Area = 4,
    Gaussian = 5,
    Sinc = 6,
    Lanczos = 7,
    Spline = 8,
    /// not part of the ABI
    Nb = 9,
}

impl SwsScaler {
    #[must_use]
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::Bilinear),
            2 => Some(Self::Bicubic),
            3 => Some(Self::Point),
            4 => Some(Self::Area),
            5 => Some(Self::Gaussian),
            6 => Some(Self::Sinc),
            7 => Some(Self::Lanczos),
            8 => Some(Self::Spline),
            9 => Some(Self::Nb),
            _ => None,
        }
    }
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bilinear => "bilinear",
            Self::Bicubic => "bicubic",
            Self::Point => "point",
            Self::Area => "area",
            Self::Gaussian => "gaussian",
            Self::Sinc => "sinc",
            Self::Lanczos => "lanczos",
            Self::Spline => "spline",
            Self::Nb => "nb",
        }
    }
}

/// Backend bitmask values (swscale.h `SWS_BACKEND_*`).
pub const SWS_BACKEND_LEGACY: u32 = 1 << 0;
pub const SWS_BACKEND_C: u32 = 1 << 1;
pub const SWS_BACKEND_MEMCPY: u32 = 1 << 2;
pub const SWS_BACKEND_X86: u32 = 1 << 3;
pub const SWS_BACKEND_AARCH64: u32 = 1 << 4;
pub const SWS_BACKEND_SPIRV: u32 = 1 << 5;
pub const SWS_BACKEND_STABLE: u32 = SWS_BACKEND_LEGACY;
pub const SWS_BACKEND_UNSTABLE: u32 =
    SWS_BACKEND_C | SWS_BACKEND_MEMCPY | SWS_BACKEND_X86 | SWS_BACKEND_AARCH64 | SWS_BACKEND_SPIRV;
pub const SWS_BACKEND_ALL: u32 = SWS_BACKEND_STABLE | SWS_BACKEND_UNSTABLE;

/// Option value type (mirrors AVOptionType subset used by options.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwsOptionType {
    Flags,
    Int,
    Bool,
    Double,
    PixelFmt,
    Const,
}

/// One entry in the swscale option table (literal port of `swscale_options[]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwsOption {
    pub name: &'static str,
    pub help: &'static str,
    pub offset: &'static str,
    pub opt_type: SwsOptionType,
    pub default_i64: i64,
    pub min: i64,
    pub max: i64,
    pub unit: &'static str,
}

const I64_MIN: i64 = i64::MIN;
const I64_MAX: i64 = i64::MAX;
const U32_MAX_I64: i64 = u32::MAX as i64;

/// The option table from `libswscale/options.c` (FFmpeg release/9.1).
/// `offset` names the SwsContext field, matching the C `offsetof` target.
pub static SWSCALE_OPTIONS: &[SwsOption] = &[
    SwsOption { name: "sws_flags", help: "swscale flags", offset: "flags", opt_type: SwsOptionType::Flags, default_i64: crate::scale::SWS_BICUBIC as i64, min: I64_MIN, max: U32_MAX_I64, unit: "sws_flags" },
    SwsOption { name: "fast_bilinear", help: "fast bilinear", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_FAST_BILINEAR as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "bilinear", help: "bilinear", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_BILINEAR as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "bicubic", help: "bicubic", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_BICUBIC as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "experimental", help: "experimental", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_X as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "neighbor", help: "nearest neighbor", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_POINT as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "area", help: "averaging area", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_AREA as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "bicublin", help: "luma bicubic, chroma bilinear", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_BICUBLIN as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "gauss", help: "gaussian approximation", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_GAUSS as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "sinc", help: "sinc", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_SINC as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "lanczos", help: "lanczos (sinc/sinc)", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_LANCZOS as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "spline", help: "natural bicubic spline", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_SPLINE as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "print_info", help: "print info", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_PRINT_INFO as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "accurate_rnd", help: "accurate rounding", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_ACCURATE_RND as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "full_chroma_int", help: "full chroma interpolation", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_FULL_CHR_H_INT as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "full_chroma_inp", help: "full chroma input", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_FULL_CHR_H_INP as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "bitexact", help: "bit-exact mode", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_BITEXACT as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "error_diffusion", help: "error diffusion dither", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_ERROR_DIFFUSION as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "unstable", help: "allow experimental new code", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_UNSTABLE as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "strict", help: "require all metadata to be set", offset: "flags", opt_type: SwsOptionType::Const, default_i64: crate::scale::SWS_STRICT as i64, min: I64_MIN, max: I64_MAX, unit: "sws_flags" },
    SwsOption { name: "scaler", help: "set scaling algorithm", offset: "scaler", opt_type: SwsOptionType::Int, default_i64: SwsScaler::Auto as i64, min: I64_MIN, max: (SwsScaler::Nb as i64) - 1, unit: "sws_scaler" },
    SwsOption { name: "scaler_sub", help: "set subsampling algorithm", offset: "scaler_sub", opt_type: SwsOptionType::Int, default_i64: SwsScaler::Auto as i64, min: I64_MIN, max: (SwsScaler::Nb as i64) - 1, unit: "sws_scaler" },
    SwsOption { name: "auto", help: "automatic selection", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Auto as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "bilinear", help: "bilinear filtering", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Bilinear as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "bicubic", help: "2-tap cubic B-spline", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Bicubic as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "point", help: "point sampling", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Point as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "neighbor", help: "nearest neighbor", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Point as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "area", help: "area averaging", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Area as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "gaussian", help: "2-tap gaussian approximation", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Gaussian as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "sinc", help: "unwindowed sinc", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Sinc as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "lanczos", help: "3-tap sinc/sinc", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Lanczos as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "spline", help: "2-tap cubic BC spline", offset: "scaler", opt_type: SwsOptionType::Const, default_i64: SwsScaler::Spline as i64, min: I64_MIN, max: I64_MAX, unit: "sws_scaler" },
    SwsOption { name: "srcw", help: "source width", offset: "src_w", opt_type: SwsOptionType::Int, default_i64: 16, min: 1, max: i32::MAX as i64, unit: "" },
    SwsOption { name: "srch", help: "source height", offset: "src_h", opt_type: SwsOptionType::Int, default_i64: 16, min: 1, max: i32::MAX as i64, unit: "" },
    SwsOption { name: "dstw", help: "destination width", offset: "dst_w", opt_type: SwsOptionType::Int, default_i64: 16, min: 1, max: i32::MAX as i64, unit: "" },
    SwsOption { name: "dsth", help: "destination height", offset: "dst_h", opt_type: SwsOptionType::Int, default_i64: 16, min: 1, max: i32::MAX as i64, unit: "" },
    SwsOption { name: "src_format", help: "source format", offset: "src_format", opt_type: SwsOptionType::PixelFmt, default_i64: 0, min: 0, max: i32::MAX as i64, unit: "" },
    SwsOption { name: "dst_format", help: "destination format", offset: "dst_format", opt_type: SwsOptionType::PixelFmt, default_i64: 0, min: 0, max: i32::MAX as i64, unit: "" },
    SwsOption { name: "src_range", help: "source is full range", offset: "src_range", opt_type: SwsOptionType::Bool, default_i64: 0, min: 0, max: 1, unit: "" },
    SwsOption { name: "dst_range", help: "destination is full range", offset: "dst_range", opt_type: SwsOptionType::Bool, default_i64: 0, min: 0, max: 1, unit: "" },
    SwsOption { name: "gamma", help: "gamma correct scaling", offset: "gamma_flag", opt_type: SwsOptionType::Bool, default_i64: 0, min: 0, max: 1, unit: "" },
    SwsOption { name: "src_v_chr_pos", help: "source vertical chroma position in luma grid/256", offset: "src_v_chr_pos", opt_type: SwsOptionType::Int, default_i64: -513, min: -513, max: 1024, unit: "" },
    SwsOption { name: "src_h_chr_pos", help: "source horizontal chroma position in luma grid/256", offset: "src_h_chr_pos", opt_type: SwsOptionType::Int, default_i64: -513, min: -513, max: 1024, unit: "" },
    SwsOption { name: "dst_v_chr_pos", help: "destination vertical chroma position in luma grid/256", offset: "dst_v_chr_pos", opt_type: SwsOptionType::Int, default_i64: -513, min: -513, max: 1024, unit: "" },
    SwsOption { name: "dst_h_chr_pos", help: "destination horizontal chroma position in luma grid/256", offset: "dst_h_chr_pos", opt_type: SwsOptionType::Int, default_i64: -513, min: -513, max: 1024, unit: "" },
    SwsOption { name: "sws_dither", help: "set dithering algorithm", offset: "dither", opt_type: SwsOptionType::Int, default_i64: SwsDither::Auto as i64, min: I64_MIN, max: (SwsDither::Nb as i64) - 1, unit: "sws_dither" },
    SwsOption { name: "auto", help: "automatic selection", offset: "dither", opt_type: SwsOptionType::Const, default_i64: SwsDither::Auto as i64, min: I64_MIN, max: I64_MAX, unit: "sws_dither" },
    SwsOption { name: "none", help: "no dithering", offset: "dither", opt_type: SwsOptionType::Const, default_i64: SwsDither::None as i64, min: I64_MIN, max: I64_MAX, unit: "sws_dither" },
    SwsOption { name: "bayer", help: "ordered matrix dither", offset: "dither", opt_type: SwsOptionType::Const, default_i64: SwsDither::Bayer as i64, min: I64_MIN, max: I64_MAX, unit: "sws_dither" },
    SwsOption { name: "ed", help: "full error diffusion", offset: "dither", opt_type: SwsOptionType::Const, default_i64: SwsDither::Ed as i64, min: I64_MIN, max: I64_MAX, unit: "sws_dither" },
    SwsOption { name: "a_dither", help: "arithmetic addition dither", offset: "dither", opt_type: SwsOptionType::Const, default_i64: SwsDither::ADither as i64, min: I64_MIN, max: I64_MAX, unit: "sws_dither" },
    SwsOption { name: "x_dither", help: "arithmetic xor dither", offset: "dither", opt_type: SwsOptionType::Const, default_i64: SwsDither::XDither as i64, min: I64_MIN, max: I64_MAX, unit: "sws_dither" },
    SwsOption { name: "alphablend", help: "mode for alpha -> non alpha", offset: "alpha_blend", opt_type: SwsOptionType::Int, default_i64: SwsAlphaBlend::None as i64, min: I64_MIN, max: (SwsAlphaBlend::Nb as i64) - 1, unit: "alphablend" },
    SwsOption { name: "none", help: "ignore alpha", offset: "alpha_blend", opt_type: SwsOptionType::Const, default_i64: SwsAlphaBlend::None as i64, min: I64_MIN, max: I64_MAX, unit: "alphablend" },
    SwsOption { name: "uniform_color", help: "blend onto a uniform color", offset: "alpha_blend", opt_type: SwsOptionType::Const, default_i64: SwsAlphaBlend::UniformColor as i64, min: I64_MIN, max: I64_MAX, unit: "alphablend" },
    SwsOption { name: "checkerboard", help: "blend onto a checkerboard", offset: "alpha_blend", opt_type: SwsOptionType::Const, default_i64: SwsAlphaBlend::Checkerboard as i64, min: I64_MIN, max: I64_MAX, unit: "alphablend" },
    SwsOption { name: "threads", help: "number of threads", offset: "threads", opt_type: SwsOptionType::Int, default_i64: 1, min: I64_MIN, max: i32::MAX as i64, unit: "threads" },
    SwsOption { name: "auto", help: "automatic selection", offset: "threads", opt_type: SwsOptionType::Const, default_i64: 0, min: I64_MIN, max: I64_MAX, unit: "threads" },
    SwsOption { name: "intent", help: "color mapping intent", offset: "intent", opt_type: SwsOptionType::Int, default_i64: SwsIntent::RelativeColorimetric as i64, min: I64_MIN, max: (SwsIntent::Nb as i64) - 1, unit: "intent" },
    SwsOption { name: "perceptual", help: "perceptual tone mapping", offset: "intent", opt_type: SwsOptionType::Const, default_i64: SwsIntent::Perceptual as i64, min: I64_MIN, max: I64_MAX, unit: "intent" },
    SwsOption { name: "relative_colorimetric", help: "relative colorimetric clipping", offset: "intent", opt_type: SwsOptionType::Const, default_i64: SwsIntent::RelativeColorimetric as i64, min: I64_MIN, max: I64_MAX, unit: "intent" },
    SwsOption { name: "saturation", help: "saturation mapping", offset: "intent", opt_type: SwsOptionType::Const, default_i64: SwsIntent::Saturation as i64, min: I64_MIN, max: I64_MAX, unit: "intent" },
    SwsOption { name: "absolute_colorimetric", help: "absolute colorimetric clipping", offset: "intent", opt_type: SwsOptionType::Const, default_i64: SwsIntent::AbsoluteColorimetric as i64, min: I64_MIN, max: I64_MAX, unit: "intent" },
    SwsOption { name: "sws_backends", help: "set allowed swscale backends", offset: "backends", opt_type: SwsOptionType::Flags, default_i64: 0, min: I64_MIN, max: U32_MAX_I64, unit: "sws_backend" },
    SwsOption { name: "auto", help: "automatic selection", offset: "backends", opt_type: SwsOptionType::Const, default_i64: 0, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "stable", help: "All stable backends", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_STABLE as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "unstable", help: "All unstable backends", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_UNSTABLE as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "all", help: "All available backends", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_ALL as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "legacy", help: "legacy swscale code", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_LEGACY as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "c", help: "template-based reference code", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_C as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "memcpy", help: "fast path using libc memcpy", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_MEMCPY as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "x86", help: "x86 SIMD kernels", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_X86 as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "aarch64", help: "AArch64 NEON kernels", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_AARCH64 as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
    SwsOption { name: "spirv", help: "Vulkan SPIR-V backend", offset: "backends", opt_type: SwsOptionType::Const, default_i64: SWS_BACKEND_SPIRV as i64, min: I64_MIN, max: I64_MAX, unit: "sws_backend" },
];

/// `sws_context_to_name` / `ff_sws_context_class.class_name` equivalent.
#[must_use]
pub const fn sws_context_to_name() -> &'static str {
    "swscaler"
}

/// `sws_get_class()` equivalent: returns the option table metadata.
#[must_use]
pub const fn sws_get_class_name() -> &'static str {
    "SWScaler"
}

#[must_use]
pub fn sws_option_by_name(name: &str) -> Vec<&'static SwsOption> {
    SWSCALE_OPTIONS.iter().filter(|o| o.name == name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_table_contains_key_entries() {
        assert_eq!(sws_context_to_name(), "swscaler");
        assert_eq!(sws_get_class_name(), "SWScaler");
        assert!(SWSCALE_OPTIONS.iter().any(|o| o.name == "sws_flags"));
        assert!(SWSCALE_OPTIONS.iter().any(|o| o.name == "sws_dither"));
        assert!(SWSCALE_OPTIONS.iter().any(|o| o.name == "alphablend"));
        assert!(SWSCALE_OPTIONS.iter().any(|o| o.name == "intent"));
        assert!(SWSCALE_OPTIONS.iter().any(|o| o.name == "sws_backends"));
    }

    #[test]
    fn enum_values_match_swscale_h() {
        assert_eq!(SwsDither::None as i32, 0);
        assert_eq!(SwsDither::XDither as i32, 5);
        assert_eq!(SwsDither::Nb as i32, 6);
        assert_eq!(SwsAlphaBlend::Checkerboard as i32, 2);
        assert_eq!(SwsAlphaBlend::Nb as i32, 3);
        assert_eq!(SwsIntent::AbsoluteColorimetric as i32, 3);
        assert_eq!(SwsIntent::Nb as i32, 4);
        assert_eq!(SwsScaler::Spline as i32, 8);
        assert_eq!(SwsScaler::Nb as i32, 9);
    }

    #[test]
    fn backend_masks_match_swscale_h() {
        assert_eq!(SWS_BACKEND_LEGACY, 1);
        assert_eq!(SWS_BACKEND_STABLE, SWS_BACKEND_LEGACY);
        assert_eq!(SWS_BACKEND_C, 2);
        assert_eq!(SWS_BACKEND_MEMCPY, 4);
        assert_eq!(SWS_BACKEND_X86, 8);
        assert_eq!(SWS_BACKEND_AARCH64, 16);
        assert_eq!(SWS_BACKEND_SPIRV, 32);
        assert_eq!(SWS_BACKEND_UNSTABLE, 2 | 4 | 8 | 16 | 32);
        assert_eq!(SWS_BACKEND_ALL, SWS_BACKEND_STABLE | SWS_BACKEND_UNSTABLE);
    }

    #[test]
    fn option_lookup_returns_all_variants() {
        // 'auto' appears for scaler/scaler_sub, dither, threads, backends
        let autos = sws_option_by_name("auto");
        assert!(autos.len() >= 4);
    }
}
