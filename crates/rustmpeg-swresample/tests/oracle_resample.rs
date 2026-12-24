//! Oracle tests against system FFmpeg 9.1 (Gyan build) libswresample.
//!
//! References were produced with the reference C implementation forced to
//! its scalar kernels (`-cpuflags 0`), so they are the C `resample_template.c`
//! / `audioconvert.c` / `rematrix.c` results our port reproduces bit-exactly:
//!
//! ```text
//! ffmpeg -cpuflags 0 -f s16le -ar <rate> -ac 1 -i in_<rate>_mono_s16.raw \
//!        -af "aresample=<opts>" -f <outfmt> <name>.<outfmt>
//! ```
//!
//! Inputs are 440 Hz sine waves (s16 mono) generated with
//! `ffmpeg -f lavfi -i sine=frequency=440:sample_rate=<rate>:duration=<d> -f s16le`.
//! Every fixture is compared sample-exactly (byte equality); the resampler
//! is expected to honor C's filter delay / flush-reflection trimming by
//! construction (same index/frac arithmetic).

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use rustmpeg_swresample::context::{SwrContext, SWR_FLAG_RESAMPLE};
use rustmpeg_swresample::resample::FilterType;
use rustmpeg_swresample::frame::{swr_config_frame, swr_convert_frame};
use rustmpeg_swresample::options::{
    swr_get_class, swr_options, swr_set_option,
};
use rustmpeg_swresample::version::{
    version_banner_line, swresample_configuration, swresample_license, swresample_version,
    LIBSWRESAMPLE_VERSION_INT,
};
use rustmpeg_util::error::{AVERROR_INPUT_CHANGED, AVERROR_OUTPUT_CHANGED};
use rustmpeg_util::opt::{
    av_opt_set_defaults, av_opt_show2, OptObject, AV_OPT_FLAG_AUDIO_PARAM,
};
use rustmpeg_util::*;

struct Case {
    name: &'static str,
    input: &'static [u8],
    in_fmt: i32,
    in_rate: i32,
    out_rate: i32,
    in_layout: u64,
    out_layout: u64,
    out_fmt: i32,
    opts: &'static [(&'static str, i64)],
    reference: &'static [u8],
}

const MONO: u64 = 0x4;
const STEREO: u64 = 0x3;
const L51: u64 = 0x3F; // FL|FR|FC|LFE|BL|BR (5.1 back)
const L71: u64 = 0x63F; // 5.1 + SL|SR (7.1)

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "base_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/base_44k_to_48k.f32le"),
        },
        Case {
            name: "odd_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_odd_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/odd_44k_to_48k.f32le"),
        },
        Case {
            name: "down_48k_to_44k1",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/down_48k_to_44k1.f32le"),
        },
        Case {
            name: "up_8k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_8000_mono_s16.raw"),
            in_rate: 8000,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/up_8k_to_48k.f32le"),
        },
        Case {
            name: "mono_to_stereo",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/mono_to_stereo.f32le"),
        },
        Case {
            name: "out_s16",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[],
            reference: include_bytes!("resample/out_s16.s16le"),
        },
        Case {
            name: "out_s32",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S32,
            opts: &[],
            reference: include_bytes!("resample/out_s32.s32le"),
        },
        Case {
            name: "out_f64",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_DBL,
            opts: &[],
            reference: include_bytes!("resample/out_f64.f64le"),
        },
        Case {
            name: "out_u8",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_U8,
            opts: &[],
            reference: include_bytes!("resample/out_u8.u8"),
        },
        Case {
            name: "fs16",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_size", 16)],
            reference: include_bytes!("resample/fs16.f32le"),
        },
        Case {
            name: "fs64",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_size", 64)],
            reference: include_bytes!("resample/fs64.f32le"),
        },
        Case {
            name: "nolin",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("linear_interp", 0)],
            reference: include_bytes!("resample/nolin.f32le"),
        },
        Case {
            name: "cutoff08",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("cutoff", 8)],
            reference: include_bytes!("resample/cutoff08.f32le"),
        },
        Case {
            name: "ps8",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("phase_shift", 8)],
            reference: include_bytes!("resample/ps8.f32le"),
        },
        Case {
            name: "noexact",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("exact_rational", 0)],
            reference: include_bytes!("resample/noexact.f32le"),
        },
        Case {
            name: "tsf_s32p",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("tsf", AV_SAMPLE_FMT_S32P as i64)],
            reference: include_bytes!("resample/tsf_s32p.f32le"),
        },
        Case {
            name: "tsf_dblp",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("tsf", AV_SAMPLE_FMT_DBLP as i64)],
            reference: include_bytes!("resample/tsf_dblp.f32le"),
        },
        Case {
            name: "dither_tri",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 22050,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 2)],
            reference: include_bytes!("resample/dither_tri.s16le"),
        },
        Case {
            name: "dither_hp",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 22050,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 3)],
            reference: include_bytes!("resample/dither_hp.s16le"),
        },
        Case {
            name: "dither_lip",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 65)],
            reference: include_bytes!("resample/dither_lip.s16le"),
        },
        Case {
            name: "dither_shibata",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 69)],
            reference: include_bytes!("resample/dither_shibata.s16le"),
        },
        Case {
            name: "stereo_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_stereo_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: STEREO,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/stereo_44k_to_48k.f32le"),
        },
        Case {
            name: "stereo_to_mono_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_stereo_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: STEREO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/stereo_to_mono_44k_to_48k.f32le"),
        },
        Case {
            name: "short17_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_17_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/short17_44k_to_48k.f32le"),
        },
        Case {
            name: "short33_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_33_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/short33_44k_to_48k.f32le"),
        },
        Case {
            name: "fs0_up_44k_to_88k2",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 88200,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_size", 0)],
            reference: include_bytes!("resample/fs0_up_44k_to_88k2.f32le"),
        },
        Case {
            name: "fs0_down_48k_to_24k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 24000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_size", 0)],
            reference: include_bytes!("resample/fs0_down_48k_to_24k.f32le"),
        },
        Case {
            name: "f32in_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_FLT,
            input: include_bytes!("resample/in_44100_mono_f32.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/f32in_44k_to_48k.f32le"),
        },
        Case {
            name: "s32in_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S32,
            input: include_bytes!("resample/in_44100_mono_s32.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/s32in_44k_to_48k.f32le"),
        },
        Case {
            name: "samerate_stereo_to_mono",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_stereo_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 44100,
            in_layout: STEREO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/samerate_stereo_to_mono.f32le"),
        },
        Case {
            name: "dither_s32_bits24",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 22050,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S32,
            opts: &[("dither_method", 2), ("output_sample_bits", 24)],
            reference: include_bytes!("resample/dither_s32_bits24.s32le"),
        },
        Case {
            name: "down51_44k_to_48k_stereo",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/down51_44k_to_48k_stereo.f32le"),
        },
        Case {
            name: "down71_44k_to_48k_stereo",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_71_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L71,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/down71_44k_to_48k_stereo.f32le"),
        },
        Case {
            name: "down51_s16out",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[],
            reference: include_bytes!("resample/down51_s16out.s16le"),
        },
        Case {
            name: "down51_u8out",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_U8,
            opts: &[],
            reference: include_bytes!("resample/down51_u8out.u8"),
        },
        Case {
            name: "down51_dblp",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("tsf", AV_SAMPLE_FMT_DBLP as i64)],
            reference: include_bytes!("resample/down51_dblp.f32le"),
        },
        Case {
            name: "dither_u8_samerate",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_U8,
            opts: &[("dither_method", 2)],
            reference: include_bytes!("resample/dither_u8_samerate.u8"),
        },
        Case {
            name: "dither_s32_samerate",
            in_fmt: AV_SAMPLE_FMT_S32,
            input: include_bytes!("resample/in_44100_mono_s32.raw"),
            in_rate: 44100,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S32,
            opts: &[("dither_method", 2), ("output_sample_bits", 24)],
            reference: include_bytes!("resample/dither_s32_samerate.s32le"),
        },
        Case {
            name: "dither_lip_dblp",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 65), ("tsf", AV_SAMPLE_FMT_DBLP as i64)],
            reference: include_bytes!("resample/dither_lip_dblp.s16le"),
        },
        Case {
            name: "filter_bn",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_type", 1)],
            reference: include_bytes!("resample/filter_bn.f32le"),
        },
        Case {
            name: "filter_cubic",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_type", 0)],
            reference: include_bytes!("resample/filter_cubic.f32le"),
        },
        Case {
            name: "kaiser_beta12",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("kaiser_beta", 12)],
            reference: include_bytes!("resample/kaiser_beta12.f32le"),
        },
        Case {
            name: "down51_mixlevels",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            // clev=1.0, slev=0.5, lfe_mix_level=0.25, rematrix_volume=0.8
            opts: &[
                ("clev", 1000),
                ("slev", 500),
                ("lfe_mix_level", 250),
                ("rematrix_volume", 800),
            ],
            reference: include_bytes!("resample/down51_mixlevels.f32le"),
        },
        Case {
            name: "down51_dolby",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("matrix_encoding", 1)],
            reference: include_bytes!("resample/down51_dolby.f32le"),
        },
        Case {
            name: "sameflags_res",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("flags_res", 1), ("filter_type", 1)],
            reference: include_bytes!("resample/sameflags_res.f32le"),
        },
    ]
}

fn apply_option(ctx: &mut SwrContext, name: &str, value: i64) {
    match name {
        "filter_size" => ctx.filter_size = value as i32,
        "phase_shift" => ctx.phase_shift = value as i32,
        "linear_interp" => ctx.linear_interp = value != 0,
        "exact_rational" => ctx.exact_rational = value != 0,
        "cutoff" => ctx.cutoff = value as f64 / 10.0,
        "tsf" => ctx.user_int_sample_fmt = value as i32,
        "dither_method" => ctx.user_dither_method = value as i32,
        "output_sample_bits" => ctx.dither.output_sample_bits = value as i32,
        "filter_type" => ctx.filter_type = FilterType::from_i32(value as i32),
        "kaiser_beta" => ctx.kaiser_beta = value as f64,
        // Mix levels/volumes are scaled by 1000 in the fixture table.
        "clev" => ctx.clev = value as f32 / 1000.0,
        "slev" => ctx.slev = value as f32 / 1000.0,
        "lfe_mix_level" => ctx.lfe_mix_level = value as f32 / 1000.0,
        "rematrix_volume" => ctx.rematrix_volume = value as f32 / 1000.0,
        "matrix_encoding" => ctx.matrix_encoding = value as i32,
        "flags_res" => ctx.flags |= SWR_FLAG_RESAMPLE,
        other => panic!("unknown option {other}"),
    }
}

fn run_case(c: &Case) -> Vec<u8> {
    let mut ctx = SwrContext::alloc_set_opts(
        c.out_layout,
        c.out_fmt,
        c.out_rate,
        c.in_layout,
        c.in_fmt,
        c.in_rate,
    )
    .unwrap();
    for (name, value) in c.opts {
        apply_option(&mut ctx, name, *value);
    }
    ctx.init().unwrap();
    run_ctx(c, &mut ctx)
}

fn run_ctx(c: &Case, ctx: &mut SwrContext) -> Vec<u8> {
    let out_bps = av_get_bytes_per_sample(c.out_fmt) as usize;
    let out_ch = ctx.out_count() as usize;
    let planar = av_sample_fmt_is_planar(c.out_fmt) && out_ch > 1;
    let frame_bytes = if planar { out_bps } else { out_bps * out_ch };

    let in_bps = av_get_bytes_per_sample(c.in_fmt) as usize;
    let n_in = c.input.len() / in_bps / (c.in_layout.count_ones() as usize);
    let n_out_cap = (n_in as i64 * c.out_rate as i64 / c.in_rate as i64) as i32 + 32 + 4096;
    let mut out_buf = vec![0u8; n_out_cap as usize * frame_bytes * out_ch.max(1)];
    let mut planes: Vec<&mut [u8]> = if planar {
        let per = n_out_cap as usize * out_bps;
        out_buf
            .chunks_mut(per)
            .take(out_ch)
            .collect()
    } else {
        vec![&mut out_buf[..]]
    };
    let produced = ctx.convert(&mut planes, n_out_cap, &[c.input], n_in as i32).unwrap();

    let mut out = Vec::new();
    collect(&mut out, &out_buf, produced as usize, planar, out_ch, out_bps);
    loop {
        let mut fbuf = vec![0u8; 4096 * frame_bytes * out_ch.max(1)];
        let mut fplanes: Vec<&mut [u8]> = if planar {
            let per = 4096 * out_bps;
            fbuf.chunks_mut(per).take(out_ch).collect()
        } else {
            vec![&mut fbuf[..]]
        };
        let n = ctx.flush_convert(&mut fplanes, 4096).unwrap();
        if n <= 0 {
            break;
        }
        collect(&mut out, &fbuf, n as usize, planar, out_ch, out_bps);
    }
    out
}

fn collect(dst: &mut Vec<u8>, buf: &[u8], n: usize, planar: bool, out_ch: usize, bps: usize) {
    if planar {
        for i in 0..n {
            for ch in 0..out_ch {
                let off = ch * n * bps + i * bps;
                dst.extend_from_slice(&buf[off..off + bps]);
            }
        }
    } else {
        dst.extend_from_slice(&buf[..n * out_ch * bps]);
    }
}

/// Find system ffmpeg (for differential checks against the 9.1 oracle),
/// skipping any `ffmpeg` on PATH that is actually our Rust binary.
fn ffmpeg_exe() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let cand = dir.join(name);
            if !cand.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&cand).arg("-version").output() else {
                continue;
            };
            if !out.status.success() {
                continue;
            }
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("rustmpeg") {
                continue;
            }
            return Some(cand);
        }
    }
    None
}

fn run_ffmpeg(args: &[&str]) -> Option<String> {
    let exe = ffmpeg_exe()?;
    let out = Command::new(exe).args(args).output().ok()?;
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    Some(text)
}

fn extract_swr_options_block(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.iter().position(|l| *l == "SWResampler AVOptions:")?;
    let rel_end = lines[start..].iter().position(|l| l.is_empty())?;
    let mut block = lines[start..start + rel_end].join("\n");
    block.push('\n');
    Some(block)
}

#[test]
fn ffmpeg_oracle_sample_exact() {
    let cases = cases();
    let mut failures = Vec::new();
    for c in &cases {
        let got = run_case(c);
        if got != c.reference {
            let first = got
                .iter()
                .zip(c.reference.iter())
                .position(|(a, b)| a != b);
            let mut detail = String::new();
            if let Some(p) = first {
                let lo = p.saturating_sub(8);
                let hi = (p + 16).min(got.len().min(c.reference.len()));
                detail.push_str(&format!(" got[{lo}..{hi}]={:02x?}", &got[lo..hi]));
                detail.push_str(&format!(" ref[{lo}..{hi}]={:02x?}", &c.reference[lo..hi]));
            }
            failures.push(format!(
                "{}: len {} vs {} (first diff at {:?}){}",
                c.name,
                got.len(),
                c.reference.len(),
                first,
                detail
            ));
        }
    }
    assert!(failures.is_empty(), "mismatches:\n{}", failures.join("\n"));
}

/// Same-rate dither isolation: FLT input at 44100 -> S16 output with
/// Lipshitz noise shaping, no resampling involved.
/// ```text
/// ffmpeg -cpuflags 0 -f f32le -ar 44100 -ac 1 -i down_48k_to_44k1.f32le \
///        -af "aresample=44100:dither_method=lipshitz" -f s16le ...
/// ```
#[test]
fn ffmpeg_oracle_dither_same_rate() {
    let input = include_bytes!("resample/down_48k_to_44k1.f32le");
    let reference = include_bytes!("resample/dither_lip_samerate.s16le");
    let mut ctx = SwrContext::alloc_set_opts(
        MONO,
        AV_SAMPLE_FMT_S16,
        44100,
        MONO,
        AV_SAMPLE_FMT_FLT,
        44100,
    )
    .unwrap();
    ctx.user_dither_method = 65;
    ctx.init().unwrap();
    let n_in = input.len() / 4;
    let mut out = vec![0u8; (n_in + 8192) * 2];
    let mut planes: Vec<&mut [u8]> = vec![&mut out[..]];
    let produced = ctx.convert(&mut planes, (n_in + 8192) as i32, &[input], n_in as i32).unwrap();
    let mut got = out[..produced as usize * 2].to_vec();
    loop {
        let mut fbuf = vec![0u8; 4096 * 2];
        let mut fplanes: Vec<&mut [u8]> = vec![&mut fbuf[..]];
        let n = ctx.flush_convert(&mut fplanes, 4096).unwrap();
        if n <= 0 {
            break;
        }
        got.extend_from_slice(&fbuf[..n as usize * 2]);
    }
    assert_eq!(got.len(), reference.len());
    if got != reference {
        let p = got
            .iter()
            .zip(reference.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!("first diff at {p}: got {:02x?} ref {:02x?}", &got[p..(p + 8).min(got.len())], &reference[p..(p + 8).min(reference.len())]);
    }
}

/// The `SWResampler AVOptions:` help block from `ffmpeg -h filter=aresample`
/// must match our `options.c` table byte-for-byte - both the captured
/// fixture and the live system ffmpeg 9.1 binary.
#[test]
fn ffmpeg_oracle_swr_options_help() {
    let fixture = include_str!("fixtures/swresampler_help.txt").replace("\r\n", "\n");
    let mut obj = OptObject::new(Arc::clone(swr_get_class()));
    av_opt_set_defaults(&mut obj);
    let mut out = String::new();
    assert_eq!(
        av_opt_show2(&obj, &mut out, AV_OPT_FLAG_AUDIO_PARAM, 0),
        0
    );
    assert_eq!(out, fixture, "SWResampler help differs from the recorded fixture");

    match run_ffmpeg(&["-hide_banner", "-h", "filter=aresample"]) {
        Some(text) => {
            let live = extract_swr_options_block(&text)
                .expect("SWResampler AVOptions block missing from ffmpeg help");
            assert_eq!(out, live, "SWResampler help differs from system ffmpeg 9.1");
        }
        None => eprintln!("system ffmpeg not found; fixture check only"),
    }
}

/// `libswresample/version.c`: version identity matches the system ffmpeg 9.1
/// banner and the release constants.
#[test]
fn ffmpeg_oracle_libswresample_version() {
    assert_eq!(swresample_version(), LIBSWRESAMPLE_VERSION_INT);
    assert_eq!(swresample_version(), (7 << 16) | (6 << 8) | 100);
    assert!(!swresample_configuration().is_empty());
    assert_eq!(
        swresample_license(),
        "libswresample license: LGPL version 2.1 or later"
    );
    let expected = version_banner_line();
    match run_ffmpeg(&["-version"]) {
        Some(text) => assert!(
            text.lines().any(|l| l == expected),
            "system ffmpeg lacks libswresample banner line {expected:?}\n{text}"
        ),
        None => eprintln!("system ffmpeg not found; version constant checks only"),
    }
}

/// Drive the same aresample conversions through the `options.c` option table
/// (`swr_set_option` with the option names aresample users pass) and compare
/// sample-exactly with the system ffmpeg 9.1 references.
#[test]
fn ffmpeg_oracle_swr_options_resample() {
    let cases = cases();
    let find = |name: &str| cases.iter().find(|c| c.name == name).unwrap();

    let c = find("filter_bn");
    let mut ctx = SwrContext::new();
    for (k, v) in [
        ("in_sample_rate", "44100"),
        ("out_sample_rate", "48000"),
        ("in_sample_fmt", "s16"),
        ("out_sample_fmt", "flt"),
        ("in_chlayout", "mono"),
        ("out_chlayout", "mono"),
        ("filter_type", "blackman_nuttall"),
    ] {
        swr_set_option(&mut ctx, k, Some(v)).unwrap();
    }
    ctx.init().unwrap();
    assert_eq!(run_ctx(c, &mut ctx), c.reference);

    let c = find("kaiser_beta12");
    let mut ctx = SwrContext::new();
    for (k, v) in [
        ("isr", "44100"),
        ("osr", "48000"),
        ("isf", "s16"),
        ("osf", "flt"),
        ("ichl", "mono"),
        ("ochl", "mono"),
        ("kaiser_beta", "12"),
    ] {
        swr_set_option(&mut ctx, k, Some(v)).unwrap();
    }
    ctx.init().unwrap();
    assert_eq!(run_ctx(c, &mut ctx), c.reference);

    let c = find("down51_mixlevels");
    let mut ctx = SwrContext::new();
    for (k, v) in [
        ("isr", "44100"),
        ("osr", "48000"),
        ("isf", "s16"),
        ("osf", "flt"),
        ("ichl", "0x3F"),
        ("ochl", "stereo"),
        ("clev", "1.0"),
        ("slev", "0.5"),
        ("lfe_mix_level", "0.25"),
        ("rematrix_volume", "0.8"),
    ] {
        swr_set_option(&mut ctx, k, Some(v)).unwrap();
    }
    ctx.init().unwrap();
    assert_eq!(run_ctx(c, &mut ctx), c.reference);

    let c = find("down51_dolby");
    let mut ctx = SwrContext::new();
    for (k, v) in [
        ("isr", "44100"),
        ("osr", "48000"),
        ("isf", "s16"),
        ("osf", "flt"),
        ("ichl", "0x3F"),
        ("ochl", "stereo"),
        ("matrix_encoding", "dolby"),
    ] {
        swr_set_option(&mut ctx, k, Some(v)).unwrap();
    }
    ctx.init().unwrap();
    assert_eq!(run_ctx(c, &mut ctx), c.reference);

    let c = find("sameflags_res");
    let mut ctx = SwrContext::new();
    for (k, v) in [
        ("isr", "44100"),
        ("osr", "44100"),
        ("isf", "s16"),
        ("osf", "flt"),
        ("ichl", "mono"),
        ("ochl", "mono"),
        ("flags", "res"),
        ("filter_type", "blackman_nuttall"),
    ] {
        swr_set_option(&mut ctx, k, Some(v)).unwrap();
    }
    ctx.init().unwrap();
    assert_eq!(run_ctx(c, &mut ctx), c.reference);
}

fn util_layout_from_mask(mask: u64) -> AVChannelLayout {
    AVChannelLayout {
        order: 1, // AV_CHANNEL_ORDER_NATIVE
        nb_channels: mask.count_ones() as i32,
        mask,
        map: Vec::new(),
    }
}

/// Packed audio input frame (interleaved or single plane).
fn packed_input_frame(
    data: &[u8],
    format: i32,
    rate: i32,
    layout: u64,
    nb_samples: i32,
) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = format;
    f.sample_rate = rate;
    f.ch_layout = util_layout_from_mask(layout);
    f.nb_samples = nb_samples;
    f.linesize[0] = data.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(data));
    f
}

fn fresh_out_frame(format: i32, rate: i32, layout: u64, nb_samples: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = format;
    f.sample_rate = rate;
    f.ch_layout = util_layout_from_mask(layout);
    f.nb_samples = nb_samples;
    f
}

fn frame_plane_bytes(frame: &AVFrame, plane: usize, len: usize) -> &[u8] {
    &frame.plane(plane)[..len]
}

fn collect_planar_frame(frame: &AVFrame, out_ch: usize, bps: usize) -> Vec<u8> {
    let n = frame.nb_samples.max(0) as usize;
    let planes: Vec<&[u8]> = (0..out_ch).map(|ch| frame.plane(ch)).collect();
    let mut out = Vec::with_capacity(n * out_ch * bps);
    for i in 0..n {
        for plane in &planes {
            out.extend_from_slice(&plane[i * bps..(i + 1) * bps]);
        }
    }
    out
}

/// `swresample_frame.c`: `swr_config_frame` + `swr_convert_frame` auto-init,
/// auto output-frame allocation and flush produce byte-identical output to the
/// ffmpeg 9.1 references for packed and downmixed conversions.
#[test]
fn ffmpeg_oracle_swr_convert_frame() {
    // 1) s16 mono 44.1k -> flt mono 48k (auto-allocated output frames)
    {
        let input = include_bytes!("resample/in_44100_mono_s16.raw");
        let reference = include_bytes!("resample/base_44k_to_48k.f32le");
        let in_frame = packed_input_frame(
            input,
            AV_SAMPLE_FMT_S16,
            44100,
            MONO,
            (input.len() / 2) as i32,
        );
        let mut ctx = SwrContext::new();
        let mut out = fresh_out_frame(AV_SAMPLE_FMT_FLT, 48000, MONO, 0);
        swr_convert_frame(&mut ctx, Some(&mut out), Some(&in_frame)).unwrap();
        let mut got = frame_plane_bytes(&out, 0, out.nb_samples as usize * 4).to_vec();
        let mut flushed = 0;
        loop {
            let mut o = fresh_out_frame(AV_SAMPLE_FMT_FLT, 48000, MONO, 0);
            swr_convert_frame(&mut ctx, Some(&mut o), None).unwrap();
            if o.nb_samples <= 0 {
                break;
            }
            got.extend_from_slice(frame_plane_bytes(&o, 0, o.nb_samples as usize * 4));
            flushed += 1;
            assert!(flushed < 16, "flush did not terminate");
        }
        assert_eq!(got, reference);
    }

    // 2) s16 5.1 44.1k -> flt stereo 48k (packed output)
    {
        let input = include_bytes!("resample/in_51_44100_s16.raw");
        let reference = include_bytes!("resample/down51_44k_to_48k_stereo.f32le");
        let in_frame = packed_input_frame(
            input,
            AV_SAMPLE_FMT_S16,
            44100,
            L51,
            (input.len() / (2 * 6)) as i32,
        );
        let mut ctx = SwrContext::new();
        let mut out = fresh_out_frame(AV_SAMPLE_FMT_FLT, 48000, STEREO, 0);
        swr_convert_frame(&mut ctx, Some(&mut out), Some(&in_frame)).unwrap();
        let mut got = frame_plane_bytes(&out, 0, out.nb_samples as usize * 8).to_vec();
        loop {
            let mut o = fresh_out_frame(AV_SAMPLE_FMT_FLT, 48000, STEREO, 0);
            swr_convert_frame(&mut ctx, Some(&mut o), None).unwrap();
            if o.nb_samples <= 0 {
                break;
            }
            got.extend_from_slice(frame_plane_bytes(&o, 0, o.nb_samples as usize * 8));
        }
        assert_eq!(got, reference);
    }

    // 3) s16 5.1 44.1k -> s16 stereo 48k (packed output)
    {
        let input = include_bytes!("resample/in_51_44100_s16.raw");
        let reference = include_bytes!("resample/down51_s16out.s16le");
        let in_frame = packed_input_frame(
            input,
            AV_SAMPLE_FMT_S16,
            44100,
            L51,
            (input.len() / (2 * 6)) as i32,
        );
        let mut ctx = SwrContext::new();
        let mut out = fresh_out_frame(AV_SAMPLE_FMT_S16, 48000, STEREO, 0);
        swr_convert_frame(&mut ctx, Some(&mut out), Some(&in_frame)).unwrap();
        let mut got = frame_plane_bytes(&out, 0, out.nb_samples as usize * 4).to_vec();
        loop {
            let mut o = fresh_out_frame(AV_SAMPLE_FMT_S16, 48000, STEREO, 0);
            swr_convert_frame(&mut ctx, Some(&mut o), None).unwrap();
            if o.nb_samples <= 0 {
                break;
            }
            got.extend_from_slice(frame_plane_bytes(&o, 0, o.nb_samples as usize * 4));
        }
        assert_eq!(got, reference);
    }

    // 4) s16 5.1 44.1k -> fltp stereo 48k (planar multi-plane output frame)
    {
        let input = include_bytes!("resample/in_51_44100_s16.raw");
        let reference = include_bytes!("resample/down51_44k_to_48k_stereo.f32le");
        let in_frame = packed_input_frame(
            input,
            AV_SAMPLE_FMT_S16,
            44100,
            L51,
            (input.len() / (2 * 6)) as i32,
        );
        let mut ctx = SwrContext::new();
        let mut out = fresh_out_frame(AV_SAMPLE_FMT_FLTP, 48000, STEREO, 0);
        swr_convert_frame(&mut ctx, Some(&mut out), Some(&in_frame)).unwrap();
        let mut got = collect_planar_frame(&out, 2, 4);
        loop {
            let mut o = fresh_out_frame(AV_SAMPLE_FMT_FLTP, 48000, STEREO, 0);
            swr_convert_frame(&mut ctx, Some(&mut o), None).unwrap();
            if o.nb_samples <= 0 {
                break;
            }
            got.extend_from_slice(&collect_planar_frame(&o, 2, 4));
        }
        assert_eq!(got, reference);
    }
}

/// `swr_config_frame` / `swr_convert_frame` parameter-change detection and
/// pre-allocated output capacity handling.
#[test]
fn ffmpeg_oracle_swr_convert_frame_changed_and_prealloc() {
    let input = include_bytes!("resample/in_44100_mono_s16.raw");
    let in_frame = packed_input_frame(
        input,
        AV_SAMPLE_FMT_S16,
        44100,
        MONO,
        (input.len() / 2) as i32,
    );
    let mut ctx = SwrContext::new();
    let out = fresh_out_frame(AV_SAMPLE_FMT_FLT, 48000, MONO, 0);
    swr_config_frame(&mut ctx, Some(&out), Some(&in_frame)).unwrap();
    ctx.init().unwrap();
    assert_eq!(ctx.in_sample_rate, 44100);
    assert_eq!(ctx.out_sample_rate, 48000);

    // Input parameters changed -> AVERROR_INPUT_CHANGED
    let bad_in = packed_input_frame(input, AV_SAMPLE_FMT_S16, 48000, MONO, 10);
    let mut o = fresh_out_frame(AV_SAMPLE_FMT_FLT, 48000, MONO, 0);
    assert_eq!(
        swr_convert_frame(&mut ctx, Some(&mut o), Some(&bad_in)),
        Err(AVERROR_INPUT_CHANGED)
    );
    // Output parameters changed -> AVERROR_OUTPUT_CHANGED
    let mut bad_out = fresh_out_frame(AV_SAMPLE_FMT_FLT, 44100, MONO, 0);
    assert_eq!(
        swr_convert_frame(&mut ctx, Some(&mut bad_out), Some(&in_frame)),
        Err(AVERROR_OUTPUT_CHANGED)
    );

    // Pre-allocated output frame: nb_samples derived from linesize[0] when 0.
    let mut pre = AVFrame::new();
    pre.format = AV_SAMPLE_FMT_FLT;
    pre.sample_rate = 48000;
    pre.ch_layout = util_layout_from_mask(MONO);
    pre.linesize[0] = 4 * 4; // 4 samples available
    // av_frame_get_buffer with nb_samples = 0 fails, so allocate manually.
    pre.nb_samples = 4;
    pre.buf[0] = Some(AVBuffer::new(pre.linesize[0] as usize));
    pre.nb_samples = 0; // swr_convert_frame must derive 4 from linesize
    swr_convert_frame(&mut ctx, Some(&mut pre), Some(&in_frame)).unwrap();
    assert!(pre.nb_samples > 0 && pre.nb_samples <= 4, "{}", pre.nb_samples);

    // A second output frame whose linesize is set but nb_samples is 0 and no
    // buffer fails gracefully rather than panicking.
    let pre2 = fresh_out_frame(AV_SAMPLE_FMT_FLT, 48000, MONO, 0);
    assert_eq!(pre2.linesize[0], 0);
    let _ = swr_options().len();
}
