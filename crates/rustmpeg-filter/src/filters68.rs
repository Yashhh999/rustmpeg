//! Filter batch 68: the remaining bi-quad family — `bandpass`, `lowshelf`,
//! `highshelf`, `tiltshelf` and `biquad`.
//!
//! Clean-room ports of the shared implementation in
//! `libavfilter/af_biquads.c` (`CONFIG_BANDPASS_FILTER`,
//! `CONFIG_LOWSHELF_FILTER`, `CONFIG_HIGHSHELF_FILTER`,
//! `CONFIG_TILTSHELF_FILTER` and `CONFIG_BIQUAD_FILTER`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! `af_biquads.c` defines twelve filters: `biquad`, `equalizer`, `bass`,
//! `treble`, `bandpass`, `bandreject`, `allpass`, `highpass`, `lowpass`,
//! `lowshelf`, `highshelf` and `tiltshelf`. `highpass`/`lowpass` are ported in
//! `filters3.rs` and `equalizer`/`bass`/`treble`/`bandreject`/`allpass` in
//! `filters67.rs`; the five filters in this module are the complete remainder
//! of the family, so no other pending `libavfilter` entry is missing from it.
//! Checked against `.rustmpeg/PROGRESS.json` (stale for many files): the five
//! names are absent from every earlier module and are exposed by the system
//! ffmpeg 9.1 on PATH. All five are deterministic scalar C once `-cpuflags 0`
//! disables SIMD and `-filter_threads 1` forces a single job; none needs a GPU,
//! an external library, a neural-network backend or a codec. The source was
//! confirmed at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! af_biquads.c`.
//!
//! Rejected candidates from the same wave pool: the `vsrc_*` generators and
//! the other source/sink filters (this crate's graph is input -> output),
//! `aap`/`anlms`/`afir`/`arls`/`asdr`/`amerge`/`amix`/`amultiply`/`join`/
//! `axcorrelate`/`sidechaincompress` (multiple inputs), `acrossover`/
//! `channelsplit` (multiple outputs), `vibrato`/`flanger`/`chorus`
//! (uninitialized C heap state, per earlier batch notes), `adecorrelate`
//! (default `seed=-1` draws from `av_get_random_seed()`), `dynaudnorm`
//! (`erf()` last-bit differences), `apsyclip` (float FFT engine), `uspp`/
//! `mcdeint` (Snow codec-backed), `drawvg`/`iccdetect`/`iccgen`/
//! `zscale`/`lensfun`/`libopencv`/`libplacebo`/`libvmaf`/`opencolorio`/
//! `subtitles`/`vidstab*`/`frei0r`/`ladspa`/`lv2`/`rubberband`/`bs2b`
//! (external libraries), `arnndn`/`asr`/`sr`/`derain`/`nnedi`/`dnn_*`/
//! `whisper` (neural), the `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`/
//! `*_qsv`/`*_d3d12` wrappers (GPU), and the multi-output/control filters
//! `segment`/`asegment`/`streamselect`/`astreamselect`/`sendcmd`/`asendcmd`/
//! `zmq`/`azmq`. `loudnorm` (needs the unported `f_ebur128` core) and
//! `drawtext` (font/rendering stack) were left for dedicated batches.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! Common options and aliases, in upstream table order:
//! - `mix`/`m` (double, default 1, range 0..1).
//! - `channels`/`c` (string, default `"all"`).
//! - `normalize`/`n` (bool, default 0, range 0..1).
//! - `transform`/`a` (int, default `di`=0, range 0..6, unit
//!   `transform_type`): `di`=0, `dii`=1, `tdi`=2, `tdii`=3, `latt`=4,
//!   `svf`=5, `zdf`=6.
//! - `precision`/`r` (int, default `auto`=-1, range -1..3, unit `precision`):
//!   `auto`=-1, `s16`=0, `s32`=1, `f32`=2, `f64`=3.
//! - `blocksize`/`b` (int, default 0, range 0..32768).
//!
//! Common width options of the four frequency-domain filters (`bandpass`,
//! `lowshelf`, `highshelf`, `tiltshelf`):
//! - `frequency`/`f` (double, 0..999999).
//! - `width_type`/`t` (int, 1..5, unit `width_type`): `h`=1 (Hertz),
//!   `q`=3 (Q-Factor), `o`=2 (octave), `s`=4 (slope), `k`=5 (kHz). Internal
//!   `NONE`=0 is handled by the coefficient code like C, but is not an
//!   accepted option value (upstream range starts at HERTZ=1).
//! - `width`/`w` (double, 0..99999).
//!
//! Per filter:
//! * `bandpass`:
//!   - `frequency` default 3000; `width` default 0.5; `width_type` default `q`.
//!   - `csg` (bool, default 0, range 0..1): use constant skirt gain.
//!   - Positional: `frequency width_type width csg mix channels normalize
//!     transform precision blocksize`.
//! * `lowshelf`:
//!   - `frequency` default 100; `width` default 0.5; `width_type` default `q`.
//!   - `gain`/`g` (double, default 0, range -900..900).
//!   - `poles`/`p` (int, default 2, range 1..2).
//!   - Positional: `frequency width_type width gain poles mix channels
//!     normalize transform precision blocksize`.
//! * `highshelf`:
//!   - `frequency` default 3000; `width` default 0.5; `width_type` default `q`.
//!   - `gain`/`g` (double, default 0, range -900..900).
//!   - `poles`/`p` (int, default 2, range 1..2).
//!   - Positional: `frequency width_type width gain poles mix channels
//!     normalize transform precision blocksize`.
//! * `tiltshelf`:
//!   - `frequency` default 3000; `width` default 0.5; `width_type` default `q`.
//!   - `gain`/`g` (double, default 0, range -900..900).
//!   - `poles`/`p` (int, default 2, range 1..2).
//!   - Positional: `frequency width_type width gain poles mix channels
//!     normalize transform precision blocksize`.
//! * `biquad`:
//!   - `a0`/`a1`/`a2`/`b0`/`b1`/`b2` (double, defaults 1/0/0/0/0/0, range
//!     INT32_MIN..INT32_MAX).
//!   - No `frequency`, `width_type`, `width`, `gain` or `poles` options; the
//!     C struct is zero-initialized so `frequency=0`, `width=0`, `width_type`=
//!     `NONE` and `poles=0`, and the bypass/frequency check is explicitly
//!     skipped for `biquad`.
//!   - Positional: `a0 a1 a2 b0 b1 b2 mix channels normalize transform
//!     precision blocksize`.
//!
//! Options are parsed with the release/9.1 `libavutil/opt.c` semantics used
//! across this crate: doubles are range-checked, integer options parse a
//! double, range-check, then `llrint`; unit constants are matched by exact
//! name before the numeric form; bools accept the `av_opt_set` spellings.
//!
//! # Accepted formats
//!
//! Input and output are planar audio. `precision=auto` accepts
//! `AV_SAMPLE_FMT_S16P`, `AV_SAMPLE_FMT_S32P`, `AV_SAMPLE_FMT_FLTP` and
//! `AV_SAMPLE_FMT_DBLP` (in that order), while `s16`/`s32`/`f32`/`f64`
//! restrict the list to `AV_SAMPLE_FMT_S16P`/`S32P`/`FLTP`/`DBLP` exactly as
//! `query_formats()` does. Any channel count/layout is accepted; the
//! `channels` option parses an `AVChannelLayout` string with
//! `av_channel_layout_from_string` and leaves channels absent from it
//! untouched (an unparsable non-`all` string leaves no channels selected,
//! matching C's unchecked call after its zero-initialization).
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aresample`/`aformat`, which is the CLI's job in this crate
//! too).
//!
//! # Port notes / limits
//!
//! * Runtime `process_command` updates, slice threading and timeline
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time. `ctx->is_disabled` pass-through is not modelled either.
//! * All four scalar sample paths (`s16` uses `float` state/coefficients,
//!   `s32` uses `double`, `flt` uses `float`, `dbl` uses `double`) and all
//!   seven transforms (`DI`, `DII`, `TDI`, `TDII`, `LATT`, `SVF`, `ZDF`) are
//!   ported from `af_biquads.c`. `convert_dir2latt`, `convert_dir2svf` and
//!   `convert_dir2zdf` run after normalization, exactly like C.
//! * `tiltshelf` doubles `gain` before computing `A = ff_exp10(gain / 40)`
//!   (both for the coefficient blend and for the post-normalization
//!   `b_double[] /= A` step), but `convert_dir2zdf()` uses the original
//!   `s->gain` for its `A = ff_exp10(s->gain / 20)` and for
//!   `convert_width2qfactor()`, exactly like C.
//! * For `lowshelf`/`tiltshelf` with `poles=2` the `beta` term is
//!   `2*sqrt(A)` (unlike `bass`, which overwrites `beta` with
//!   `sqrt((A*A+1)-(A-1)*(A-1))` before falling through); `highshelf`
//!   likewise uses `2*sqrt(A)` (unlike `treble`). This is literal C.
//! * `biquad` never takes the bypass path and never rejects `w0`; its
//!   coefficients come from `a0..b2`, normalized by `a0` in the common
//!   denominator step unless `transform=zdf`, where `convert_dir2zdf()`
//!   copies the raw options into the coefficients.
//! * `blocksize` (`block_samples > 0`) reproduces C's drop-first-block and
//!   forward/reverse filtering. The buffering is driven by
//!   [`BiquadsEngine::drain`], because this crate's `FilterInstance` has no
//!   EOF callback; `drain()` must be called after the last frame to flush the
//!   final block like `activate()` does on `status_in`. Intermediate full
//!   blocks beyond the first returned frame are available through
//!   `take_pending()`.
//! * `bypass` (frequency/width outside range or width <= 0, except `biquad`)
//!   returns the input frame untouched; the upstream
//!   `Invalid frequency and/or width!` warning is collected in `logs` (see
//!   `take_logs()`), as are the per-channel clipping warnings. The
//!   `AV_LOG_VERBOSE` coefficient dump is not emitted; the coefficients are
//!   exposed via `coefficients()`.
//! * Sample data is stored little-endian (the x86 oracle's native order),
//!   like the rest of the crate.
//!
//! # Skipped template paths
//!
//! * `af_biquads.c` is scalar C with no `*_template.c` and no per-architecture
//!   DSP file.
//! * All five: `query_formats` negotiation plumbing (advertised as pad
//!   lists), `activate()`/`request_frame()` scheduling, `process_command`
//!   plumbing and `AVFILTER_FLAG_SUPPORT_TIMELINE_INTERNAL`/`ctx->is_disabled`
//!   handling.
//! * Slice threading over channels (`ff_filter_execute`); one job is
//!   byte-identical.
//!
#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::excessive_precision,
    clippy::too_many_arguments,
    clippy::manual_range_contains,
    clippy::similar_names,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::should_implement_trait,
    clippy::derive_partial_eq_without_eq
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S32P,
};
use rustmpeg_util::{
    AVBuffer, AVChannelLayout, AVFrame, AVRational, AV_CHANNEL_ORDER_NATIVE, AV_NOPTS_VALUE,
};
use std::collections::VecDeque;

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;
const M_LOG2_10: f64 = 3.32192809488736234787;
const M_PI: f64 = std::f64::consts::PI;
const M_PI_4: f64 = std::f64::consts::FRAC_PI_4;

// Width types (af_biquads.c enum WidthType).
pub const WIDTH_TYPE_NONE: i32 = 0;
pub const WIDTH_TYPE_HERTZ: i32 = 1;
pub const WIDTH_TYPE_OCTAVE: i32 = 2;
pub const WIDTH_TYPE_QFACTOR: i32 = 3;
pub const WIDTH_TYPE_SLOPE: i32 = 4;
pub const WIDTH_TYPE_KHERTZ: i32 = 5;
pub const NB_WTYPE: i32 = 6;

// Transform types (af_biquads.c enum TransformType).
pub const TRANSFORM_DI: i32 = 0;
pub const TRANSFORM_DII: i32 = 1;
pub const TRANSFORM_TDI: i32 = 2;
pub const TRANSFORM_TDII: i32 = 3;
pub const TRANSFORM_LATT: i32 = 4;
pub const TRANSFORM_SVF: i32 = 5;
pub const TRANSFORM_ZDF: i32 = 6;
pub const NB_TTYPE: i32 = 7;

// Precision constants (af_biquads.c PRECISION_OPTION).
pub const PRECISION_AUTO: i32 = -1;
pub const PRECISION_S16: i32 = 0;
pub const PRECISION_S32: i32 = 1;
pub const PRECISION_F32: i32 = 2;
pub const PRECISION_F64: i32 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BiquadKind {
    Biquad,
    BandPass,
    LowShelf,
    HighShelf,
    TiltShelf,
}

impl BiquadKind {
    fn name(self) -> &'static str {
        match self {
            Self::Biquad => "biquad",
            Self::BandPass => "bandpass",
            Self::LowShelf => "lowshelf",
            Self::HighShelf => "highshelf",
            Self::TiltShelf => "tiltshelf",
        }
    }

    fn default_frequency(self) -> f64 {
        match self {
            Self::Biquad => 0.0,
            Self::LowShelf => 100.0,
            Self::BandPass | Self::HighShelf | Self::TiltShelf => 3000.0,
        }
    }

    fn default_width(self) -> f64 {
        match self {
            Self::Biquad => 0.0,
            Self::BandPass | Self::LowShelf | Self::HighShelf | Self::TiltShelf => 0.5,
        }
    }

    fn default_width_type(self) -> i32 {
        match self {
            Self::Biquad => WIDTH_TYPE_NONE,
            _ => WIDTH_TYPE_QFACTOR,
        }
    }

    fn default_poles(self) -> i32 {
        match self {
            Self::Biquad => 0,
            _ => 2,
        }
    }

    fn has_frequency(self) -> bool {
        !matches!(self, Self::Biquad)
    }

    fn has_gain(self) -> bool {
        matches!(self, Self::LowShelf | Self::HighShelf | Self::TiltShelf)
    }

    fn has_poles(self) -> bool {
        matches!(self, Self::LowShelf | Self::HighShelf | Self::TiltShelf)
    }

    fn positional(self) -> &'static [&'static str] {
        match self {
            Self::BandPass => &[
                "frequency",
                "width_type",
                "width",
                "csg",
                "mix",
                "channels",
                "normalize",
                "transform",
                "precision",
                "blocksize",
            ],
            Self::LowShelf | Self::HighShelf | Self::TiltShelf => &[
                "frequency",
                "width_type",
                "width",
                "gain",
                "poles",
                "mix",
                "channels",
                "normalize",
                "transform",
                "precision",
                "blocksize",
            ],
            Self::Biquad => &[
                "a0", "a1", "a2", "b0", "b1", "b2", "mix", "channels", "normalize",
                "transform", "precision", "blocksize",
            ],
        }
    }
}

/// `ff_exp10()` (`libavutil/ffmath.h`): `exp2(M_LOG2_10 * x)`.
fn ff_exp10(x: f64) -> f64 {
    (M_LOG2_10 * x).exp2()
}

/// `FFSIGN()` from `libavutil/common.h`.
fn ffsign(n: f64) -> f64 {
    f64::from(i32::from(n > 0.0) - i32::from(n < 0.0))
}

// ------------------------------------------------------------------ args

fn split_segments(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for c in args.chars() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => {
                in_single = !in_single;
                cur.push(c);
            }
            '"' if !in_single => {
                in_double = !in_double;
                cur.push(c);
            }
            ':' if !in_single && !in_double => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() || !out.is_empty() {
        out.push(cur);
    }
    out
}

fn strip_quotes(s: &str) -> String {
    let mut t = s.trim();
    loop {
        let b = t.as_bytes();
        if b.len() >= 2
            && ((b[0] == b'\'' && b[b.len() - 1] == b'\'')
                || (b[0] == b'"' && b[b.len() - 1] == b'"'))
        {
            t = t[1..t.len() - 1].trim();
        } else {
            return t.to_string();
        }
    }
}

fn segment_kv(seg: &str) -> Option<(String, String)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, c) in seg.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '=' if !in_single && !in_double => {
                let key = seg[..i].trim();
                let valid = !key.is_empty()
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
                if valid {
                    return Some((key.to_string(), seg[i + 1..].to_string()));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn parse_f64(s: &str) -> Result<f64, i32> {
    strip_quotes(s).trim().parse::<f64>().map_err(|_| EINVAL)
}

fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

fn av_match_name(name: &str, names: &str) -> bool {
    names.split(',').any(|n| n.eq_ignore_ascii_case(name))
}

/// `AV_OPT_TYPE_BOOL` via `opt.c:set_string_bool` (release/9.1).
fn parse_bool(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    let n: i64 = if t == "auto" {
        -1
    } else if av_match_name(t, "true,y,yes,enable,enabled,on") {
        1
    } else if av_match_name(t, "false,n,no,disable,disabled,off") {
        0
    } else {
        let b = t.as_bytes();
        let mut i = 0usize;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let digits_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i != b.len() || i == digits_start {
            return Err(EINVAL);
        }
        t.parse::<i64>().map_err(|_| EINVAL)?
    };
    if !(0..=1).contains(&n) {
        return Err(EINVAL);
    }
    Ok(n != 0)
}

fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    let mut no_more_shorthand = false;
    for seg in split_segments(args.trim()) {
        if seg.trim().is_empty() {
            if !no_more_shorthand {
                pos += 1;
            }
            continue;
        }
        let (key, val) = if let Some((k, v)) = segment_kv(&seg) {
            no_more_shorthand = true;
            (k, v)
        } else {
            if no_more_shorthand {
                return Err(EINVAL);
            }
            let k = *positional.get(pos).ok_or(EINVAL)?;
            pos += 1;
            (k.to_string(), strip_quotes(&seg))
        };
        set(&key, &val)?;
    }
    Ok(())
}

// ------------------------------------------------------------- frame utils

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 {
        f.channels as usize
    } else if f.ch_layout.nb_channels > 0 {
        f.ch_layout.nb_channels as usize
    } else if link.channels > 0 {
        link.channels as usize
    } else if link.channel_layout != 0 {
        link.channel_layout.count_ones() as usize
    } else {
        0
    }
}

fn sample_rate_of(f: &AVFrame, link: &Link) -> i32 {
    if f.sample_rate > 0 {
        f.sample_rate
    } else {
        link.sample_rate
    }
}

fn tb_of(f: &AVFrame, link: &Link) -> AVRational {
    if f.time_base.den != 0 {
        f.time_base
    } else {
        link.time_base
    }
}

fn layout_from_link(link: &Link, channels: usize) -> AVChannelLayout {
    if link.channel_layout != 0 {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: link.channel_layout.count_ones() as i32,
            mask: link.channel_layout,
            map: Vec::new(),
        }
    } else {
        AVChannelLayout {
            order: 0,
            nb_channels: channels as i32,
            mask: 0,
            map: Vec::new(),
        }
    }
}

fn frame_layout(f: &AVFrame, link: &Link, channels: usize) -> AVChannelLayout {
    if f.ch_layout.nb_channels > 0 {
        f.ch_layout.clone()
    } else {
        layout_from_link(link, channels)
    }
}

fn alloc_audio_frame(
    format: i32,
    channels: usize,
    layout: &AVChannelLayout,
    sample_rate: i32,
    time_base: AVRational,
    nb_samples: usize,
) -> AVFrame {
    let bps = av_get_bytes_per_sample(format).max(0) as usize;
    let mut out = AVFrame::new();
    out.format = format;
    out.channels = channels as i32;
    out.ch_layout = layout.clone();
    out.channel_layout = if layout.order == AV_CHANNEL_ORDER_NATIVE {
        layout.mask
    } else {
        0
    };
    out.sample_rate = sample_rate;
    out.time_base = time_base;
    out.nb_samples = nb_samples as i32;
    for ch in 0..channels {
        let buf = vec![0u8; nb_samples * bps];
        if ch < 8 {
            out.linesize[ch] = buf.len() as i32;
            out.buf[ch] = Some(AVBuffer::from_bytes(&buf));
        } else {
            out.extended_buf.push(AVBuffer::from_bytes(&buf));
            out.extended_data_offset.push(0);
        }
    }
    out
}

fn copy_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.duration = src.duration;
    dst.pkt_duration = src.pkt_duration;
    dst.sample_rate = src.sample_rate;
    dst.ch_layout = src.ch_layout.clone();
    dst.channel_layout = src.channel_layout;
    dst.channels = src.channels;
    dst.time_base = src.time_base;
}

// ------------------------------------------------------------- sample I/O

fn load_plane_f32(fmt: i32, data: &[u8], ns: usize, out: &mut [f32]) {
    match fmt {
        AV_SAMPLE_FMT_S16P => {
            for i in 0..ns {
                out[i] = i16::from_le_bytes([data[i * 2], data[i * 2 + 1]]) as f32;
            }
        }
        AV_SAMPLE_FMT_FLTP => {
            for i in 0..ns {
                out[i] = f32::from_le_bytes([
                    data[i * 4],
                    data[i * 4 + 1],
                    data[i * 4 + 2],
                    data[i * 4 + 3],
                ]);
            }
        }
        _ => {}
    }
}

fn load_plane_f64(fmt: i32, data: &[u8], ns: usize, out: &mut [f64]) {
    match fmt {
        AV_SAMPLE_FMT_S32P => {
            for i in 0..ns {
                out[i] = i32::from_le_bytes([
                    data[i * 4],
                    data[i * 4 + 1],
                    data[i * 4 + 2],
                    data[i * 4 + 3],
                ]) as f64;
            }
        }
        AV_SAMPLE_FMT_DBLP => {
            for i in 0..ns {
                out[i] = f64::from_le_bytes([
                    data[i * 8],
                    data[i * 8 + 1],
                    data[i * 8 + 2],
                    data[i * 8 + 3],
                    data[i * 8 + 4],
                    data[i * 8 + 5],
                    data[i * 8 + 6],
                    data[i * 8 + 7],
                ]);
            }
        }
        _ => {}
    }
}

fn store_plane_f32(fmt: i32, out: &mut [u8], vals: &[f32], clip: &mut i32) {
    match fmt {
        AV_SAMPLE_FMT_S16P => {
            for (i, &v) in vals.iter().enumerate() {
                let s: i16 = if v < -32768.0 {
                    *clip += 1;
                    i16::MIN
                } else if v > 32767.0 {
                    *clip += 1;
                    i16::MAX
                } else {
                    v as i16
                };
                let b = s.to_le_bytes();
                out[i * 2] = b[0];
                out[i * 2 + 1] = b[1];
            }
        }
        AV_SAMPLE_FMT_FLTP => {
            for (i, &v) in vals.iter().enumerate() {
                let b = v.to_le_bytes();
                out[i * 4..i * 4 + 4].copy_from_slice(&b);
            }
        }
        _ => {}
    }
}

fn store_plane_f64(fmt: i32, out: &mut [u8], vals: &[f64], clip: &mut i32) {
    match fmt {
        AV_SAMPLE_FMT_S32P => {
            for (i, &v) in vals.iter().enumerate() {
                let s: i32 = if v < i32::MIN as f64 {
                    *clip += 1;
                    i32::MIN
                } else if v > i32::MAX as f64 {
                    *clip += 1;
                    i32::MAX
                } else {
                    v as i32
                };
                let b = s.to_le_bytes();
                out[i * 4..i * 4 + 4].copy_from_slice(&b);
            }
        }
        AV_SAMPLE_FMT_DBLP => {
            for (i, &v) in vals.iter().enumerate() {
                let b = v.to_le_bytes();
                out[i * 8..i * 8 + 8].copy_from_slice(&b);
            }
        }
        _ => {}
    }
}

fn reverse_samples_in_place(fmt: i32, data: &mut [u8]) {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    if bps == 0 {
        return;
    }
    let n = data.len() / bps;
    for i in 0..n / 2 {
        let j = n - 1 - i;
        for k in 0..bps {
            data.swap(i * bps + k, j * bps + k);
        }
    }
}

// ------------------------------------------------------------- ftype math

trait FType: Copy {
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn zero() -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn neg(self) -> Self;
}

impl FType for f32 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn zero() -> Self {
        0.0f32
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline]
    fn neg(self) -> Self {
        -self
    }
}

impl FType for f64 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn zero() -> Self {
        0.0f64
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline]
    fn neg(self) -> Self {
        -self
    }
}

/// One channel of the upstream `s->filter` function (all transforms).
/// `output` must have `input.len()` elements.
fn run_channel<F: FType>(
    transform: i32,
    a: [F; 3],
    b: [F; 3],
    mix: f64,
    input: &[F],
    output: &mut [F],
    cache: &mut [F; 4],
) {
    let len = input.len();
    let wet = F::from_f64(mix);
    // C: ftype dry = 1. - wet; (the literal is double, then converted to ftype)
    let dry = F::from_f64(1.0 - wet.to_f64());

    match transform {
        TRANSFORM_DI => {
            let a1 = a[1].neg();
            let a2 = a[2].neg();
            let b0 = b[0];
            let b1 = b[1];
            let b2 = b[2];
            let mut i1 = cache[0];
            let mut i2 = cache[1];
            let mut o1 = cache[2];
            let mut o2 = cache[3];
            let mut i = 0usize;
            while i + 1 < len {
                o2 = i2.mul(b2)
                    .add(i1.mul(b1))
                    .add(input[i].mul(b0))
                    .add(o2.mul(a2))
                    .add(o1.mul(a1));
                i2 = input[i];
                let out = o2.mul(wet).add(i2.mul(dry));
                output[i] = out;
                i += 1;

                o1 = i1.mul(b2)
                    .add(i2.mul(b1))
                    .add(input[i].mul(b0))
                    .add(o1.mul(a2))
                    .add(o2.mul(a1));
                i1 = input[i];
                let out = o1.mul(wet).add(i1.mul(dry));
                output[i] = out;
                i += 1;
            }
            if i < len {
                let o0 = input[i]
                    .mul(b0)
                    .add(i1.mul(b1))
                    .add(i2.mul(b2))
                    .add(o1.mul(a1))
                    .add(o2.mul(a2));
                i2 = i1;
                i1 = input[i];
                o2 = o1;
                o1 = o0;
                let out = o0.mul(wet).add(i1.mul(dry));
                output[i] = out;
            }
            cache[0] = i1;
            cache[1] = i2;
            cache[2] = o1;
            cache[3] = o2;
        }
        TRANSFORM_DII => {
            let a1 = a[1].neg();
            let a2 = a[2].neg();
            let b0 = b[0];
            let b1 = b[1];
            let b2 = b[2];
            let mut w1 = cache[0];
            let mut w2 = cache[1];
            for i in 0..len {
                let in_v = input[i];
                let w0 = in_v.add(a1.mul(w1)).add(a2.mul(w2));
                let mut out = b0.mul(w0).add(b1.mul(w1)).add(b2.mul(w2));
                w2 = w1;
                w1 = w0;
                out = out.mul(wet).add(in_v.mul(dry));
                output[i] = out;
            }
            cache[0] = w1;
            cache[1] = w2;
        }
        TRANSFORM_TDI => {
            let a1 = a[1].neg();
            let a2 = a[2].neg();
            let b0 = b[0];
            let b1 = b[1];
            let b2 = b[2];
            let mut s1 = cache[0];
            let mut s2 = cache[1];
            let mut s3 = cache[2];
            let mut s4 = cache[3];
            for i in 0..len {
                let in_v = input[i].add(s1);
                let t1 = in_v.mul(a1).add(s2);
                let t2 = in_v.mul(a2);
                let t3 = in_v.mul(b1).add(s4);
                let t4 = in_v.mul(b2);
                let mut out = b0.mul(in_v).add(s3);
                out = out.mul(wet).add(in_v.mul(dry));
                s1 = t1;
                s2 = t2;
                s3 = t3;
                s4 = t4;
                output[i] = out;
            }
            cache[0] = s1;
            cache[1] = s2;
            cache[2] = s3;
            cache[3] = s4;
        }
        TRANSFORM_TDII => {
            let a1 = a[1].neg();
            let a2 = a[2].neg();
            let b0 = b[0];
            let b1 = b[1];
            let b2 = b[2];
            let mut w1 = cache[0];
            let mut w2 = cache[1];
            for i in 0..len {
                let in_v = input[i];
                let mut out = b0.mul(in_v).add(w1);
                w1 = b1.mul(in_v).add(w2).add(a1.mul(out));
                w2 = b2.mul(in_v).add(a2.mul(out));
                out = out.mul(wet).add(in_v.mul(dry));
                output[i] = out;
            }
            cache[0] = w1;
            cache[1] = w2;
        }
        TRANSFORM_LATT => {
            let k0 = a[1];
            let k1 = a[2];
            let v0 = b[0];
            let v1 = b[1];
            let v2 = b[2];
            let mut s0 = cache[0];
            let mut s1 = cache[1];
            for i in 0..len {
                let in_v = input[i];
                let mut t0 = in_v.sub(k1.mul(s0));
                let mut t1 = t0.mul(k1).add(s0);
                let mut out = F::zero().add(t1.mul(v2));

                t0 = t0.sub(k0.mul(s1));
                t1 = t0.mul(k0).add(s1);
                out = out.add(t1.mul(v1));

                out = out.add(t0.mul(v0));
                s0 = t1;
                s1 = t0;

                out = out.mul(wet).add(in_v.mul(dry));
                output[i] = out;
            }
            cache[0] = s0;
            cache[1] = s1;
        }
        TRANSFORM_SVF => {
            let a1 = a[1];
            let a2 = a[2];
            let b0 = b[0];
            let b1 = b[1];
            let b2 = b[2];
            let mut s0 = cache[0];
            let mut s1 = cache[1];
            for i in 0..len {
                let in_v = input[i];
                let mut out = b2.mul(in_v).add(s0);
                let t0 = b0.mul(in_v).add(a1.mul(s0)).add(s1);
                let t1 = b1.mul(in_v).add(a2.mul(s0));
                s0 = t0;
                s1 = t1;

                out = out.mul(wet).add(in_v.mul(dry));
                output[i] = out;
            }
            cache[0] = s0;
            cache[1] = s1;
        }
        TRANSFORM_ZDF => {
            let m0 = b[0];
            let m1 = b[1];
            let m2 = b[2];
            let a0 = a[0];
            let a1 = a[1];
            let a2 = a[2];
            let mut z0 = cache[0];
            let mut z1 = cache[1];
            let two = F::from_f64(2.0);
            for i in 0..len {
                let in_v = input[i];
                let v0 = in_v;
                let v3 = v0.sub(z1);
                let v1 = a0.mul(z0).add(a1.mul(v3));
                let v2 = z1.add(a1.mul(z0)).add(a2.mul(v3));

                z0 = two.mul(v1).sub(z0);
                z1 = two.mul(v2).sub(z1);

                let mut out = m0.mul(v0).add(m1.mul(v1)).add(m2.mul(v2));
                out = out.mul(wet).add(in_v.mul(dry));
                output[i] = out;
            }
            cache[0] = z0;
            cache[1] = z1;
        }
        _ => {
            for i in 0..len {
                output[i] = input[i];
            }
        }
    }
}

// ------------------------------------------------------------- engine

/// Shared upstream `BiquadsContext` plus the Rust-side link/block state.
pub struct BiquadsEngine {
    kind: BiquadKind,
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,

    // AVOptions
    pub frequency: f64,
    pub width_type: i32,
    pub width: f64,
    pub gain: f64,
    pub poles: i32,
    pub mix: f64,
    pub ch_layout_str: String,
    pub normalize: bool,
    pub transform_type: i32,
    pub precision: i32,
    pub block_samples: i32,
    pub csg: bool,
    pub oa: [f64; 3],
    pub ob: [f64; 3],

    // config_filter() state
    a_double: [f64; 3],
    b_double: [f64; 3],
    a_float: [f32; 3],
    b_float: [f32; 3],
    bypass: bool,
    configured: bool,
    sample_rate: i32,
    channels: usize,
    format: i32,

    // per-channel filter state
    cache_f32: Vec<[f32; 4]>,
    cache_f64: Vec<[f64; 4]>,
    cache1_f32: Vec<[f32; 4]>,
    cache1_f64: Vec<[f64; 4]>,
    clip: Vec<i32>,

    // blocksize state
    block0: Vec<Vec<u8>>,
    block1: Vec<Vec<u8>>,
    block2: Vec<Vec<u8>>,
    s_pts: i64,
    s_nb_samples: i32,
    fifo: Vec<Vec<u8>>,
    fifo_samples: usize,
    segments: VecDeque<(i64, usize)>,
    frame_layout: AVChannelLayout,
    frame_time_base: AVRational,
    pending: VecDeque<AVFrame>,

    logs: Vec<String>,
}

impl BiquadsEngine {
    fn parse(kind: BiquadKind, args: &str) -> Result<Self, i32> {
        let mut s = Self {
            kind,
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            frequency: kind.default_frequency(),
            width_type: kind.default_width_type(),
            width: kind.default_width(),
            gain: 0.0,
            poles: kind.default_poles(),
            csg: false,
            oa: [1.0, 0.0, 0.0],
            ob: [0.0, 0.0, 0.0],
            mix: 1.0,
            ch_layout_str: "all".to_string(),
            normalize: false,
            transform_type: TRANSFORM_DI,
            precision: PRECISION_AUTO,
            block_samples: 0,
            a_double: [1.0, 0.0, 0.0],
            b_double: [0.0, 0.0, 0.0],
            a_float: [1.0, 0.0, 0.0],
            b_float: [0.0, 0.0, 0.0],
            bypass: false,
            configured: false,
            sample_rate: 0,
            channels: 0,
            format: -1,
            cache_f32: Vec::new(),
            cache_f64: Vec::new(),
            cache1_f32: Vec::new(),
            cache1_f64: Vec::new(),
            clip: Vec::new(),
            block0: Vec::new(),
            block1: Vec::new(),
            block2: Vec::new(),
            s_pts: AV_NOPTS_VALUE,
            s_nb_samples: 0,
            fifo: Vec::new(),
            fifo_samples: 0,
            segments: VecDeque::new(),
            frame_layout: AVChannelLayout::default(),
            frame_time_base: AVRational::new(1, 1),
            pending: VecDeque::new(),
            logs: Vec::new(),
        };

        walk_opts(args, kind.positional(), |key, val| match key {
            "frequency" | "f" if kind.has_frequency() => {
                s.frequency = parse_double_opt(val, 0.0, 999999.0)?;
                Ok(())
            }
            "width_type" | "t" if kind.has_frequency() => {
                s.width_type = parse_int_named(
                    val,
                    &[
                        ("h", i64::from(WIDTH_TYPE_HERTZ)),
                        ("q", i64::from(WIDTH_TYPE_QFACTOR)),
                        ("o", i64::from(WIDTH_TYPE_OCTAVE)),
                        ("s", i64::from(WIDTH_TYPE_SLOPE)),
                        ("k", i64::from(WIDTH_TYPE_KHERTZ)),
                    ],
                    f64::from(WIDTH_TYPE_HERTZ),
                    f64::from(NB_WTYPE - 1),
                )? as i32;
                Ok(())
            }
            "width" | "w" if kind.has_frequency() => {
                s.width = parse_double_opt(val, 0.0, 99999.0)?;
                Ok(())
            }
            "gain" | "g" if kind.has_gain() => {
                s.gain = parse_double_opt(val, -900.0, 900.0)?;
                Ok(())
            }
            "poles" | "p" if kind.has_poles() => {
                s.poles = parse_int_opt(val, 1.0, 2.0)? as i32;
                Ok(())
            }
            "csg" if kind == BiquadKind::BandPass => {
                s.csg = parse_bool(val)?;
                Ok(())
            }
            "mix" | "m" => {
                s.mix = parse_double_opt(val, 0.0, 1.0)?;
                Ok(())
            }
            "channels" | "c" => {
                s.ch_layout_str = strip_quotes(val);
                Ok(())
            }
            "normalize" | "n" => {
                s.normalize = parse_bool(val)?;
                Ok(())
            }
            "transform" | "a" => {
                s.transform_type = parse_int_named(
                    val,
                    &[
                        ("di", i64::from(TRANSFORM_DI)),
                        ("dii", i64::from(TRANSFORM_DII)),
                        ("tdi", i64::from(TRANSFORM_TDI)),
                        ("tdii", i64::from(TRANSFORM_TDII)),
                        ("latt", i64::from(TRANSFORM_LATT)),
                        ("svf", i64::from(TRANSFORM_SVF)),
                        ("zdf", i64::from(TRANSFORM_ZDF)),
                    ],
                    0.0,
                    f64::from(NB_TTYPE - 1),
                )? as i32;
                Ok(())
            }
            "precision" | "r" => {
                s.precision = parse_int_named(
                    val,
                    &[
                        ("auto", i64::from(PRECISION_AUTO)),
                        ("s16", i64::from(PRECISION_S16)),
                        ("s32", i64::from(PRECISION_S32)),
                        ("f32", i64::from(PRECISION_F32)),
                        ("f64", i64::from(PRECISION_F64)),
                    ],
                    f64::from(PRECISION_AUTO),
                    f64::from(PRECISION_F64),
                )? as i32;
                Ok(())
            }
            "blocksize" | "b" => {
                s.block_samples = parse_int_opt(val, 0.0, 32768.0)? as i32;
                Ok(())
            }
            "a0" if kind == BiquadKind::Biquad => {
                s.oa[0] = parse_double_opt(val, f64::from(i32::MIN), f64::from(i32::MAX))?;
                Ok(())
            }
            "a1" if kind == BiquadKind::Biquad => {
                s.oa[1] = parse_double_opt(val, f64::from(i32::MIN), f64::from(i32::MAX))?;
                Ok(())
            }
            "a2" if kind == BiquadKind::Biquad => {
                s.oa[2] = parse_double_opt(val, f64::from(i32::MIN), f64::from(i32::MAX))?;
                Ok(())
            }
            "b0" if kind == BiquadKind::Biquad => {
                s.ob[0] = parse_double_opt(val, f64::from(i32::MIN), f64::from(i32::MAX))?;
                Ok(())
            }
            "b1" if kind == BiquadKind::Biquad => {
                s.ob[1] = parse_double_opt(val, f64::from(i32::MIN), f64::from(i32::MAX))?;
                Ok(())
            }
            "b2" if kind == BiquadKind::Biquad => {
                s.ob[2] = parse_double_opt(val, f64::from(i32::MIN), f64::from(i32::MAX))?;
                Ok(())
            }
            _ => Err(EINVAL),
        })?;

        let fmts = s.accepted_formats();
        s.in_pads = vec![FilterPad::with_formats("default", MEDIA_AUDIO, &fmts)];
        s.out_pads = vec![FilterPad::with_formats("default", MEDIA_AUDIO, &fmts)];
        Ok(s)
    }

    pub fn kind(&self) -> BiquadKind {
        self.kind
    }

    pub fn filter_name(&self) -> &'static str {
        self.kind.name()
    }

    /// `query_formats()`'s sample format list for this precision.
    pub fn accepted_formats(&self) -> Vec<i32> {
        match self.precision {
            PRECISION_S16 => vec![AV_SAMPLE_FMT_S16P],
            PRECISION_S32 => vec![AV_SAMPLE_FMT_S32P],
            PRECISION_F32 => vec![AV_SAMPLE_FMT_FLTP],
            PRECISION_F64 => vec![AV_SAMPLE_FMT_DBLP],
            _ => vec![
                AV_SAMPLE_FMT_S16P,
                AV_SAMPLE_FMT_S32P,
                AV_SAMPLE_FMT_FLTP,
                AV_SAMPLE_FMT_DBLP,
            ],
        }
    }

    pub fn is_bypass(&self) -> bool {
        self.bypass
    }

    pub fn coefficients(&self) -> ([f64; 3], [f64; 3]) {
        (self.a_double, self.b_double)
    }

    pub fn take_logs(&mut self) -> Vec<String> {
        std::mem::take(&mut self.logs)
    }

    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.pending.drain(..).collect()
    }

    fn selected_channels(&self, layout: &AVChannelLayout, channels: usize) -> Vec<bool> {
        let sel = if self.ch_layout_str == "all" {
            layout.clone()
        } else {
            match AVChannelLayout::from_string(&self.ch_layout_str) {
                Ok(l) => l,
                // upstream ignores the return value; av_channel_layout_from_string
                // zeroes the layout before failing, selecting no channels.
                Err(_) => AVChannelLayout::default(),
            }
        };
        (0..channels)
            .map(|ch| {
                let channel = layout.channel_from_index(ch as u32);
                sel.index_from_channel(channel) >= 0
            })
            .collect()
    }

    fn reset_state(&mut self, channels: usize) {
        self.channels = channels;
        self.cache_f32 = vec![[0.0; 4]; channels];
        self.cache_f64 = vec![[0.0; 4]; channels];
        self.cache1_f32 = vec![[0.0; 4]; channels];
        self.cache1_f64 = vec![[0.0; 4]; channels];
        self.clip = vec![0; channels];
        self.fifo = vec![Vec::new(); channels];
        self.fifo_samples = 0;
        self.segments.clear();
        self.s_pts = AV_NOPTS_VALUE;
        self.s_nb_samples = 0;
        self.pending.clear();
        if self.block_samples > 0 {
            let bps = av_get_bytes_per_sample(self.format).max(0) as usize;
            let bytes = self.block_samples as usize * 2 * bps;
            self.block0 = vec![vec![0u8; bytes]; channels];
            self.block1 = vec![vec![0u8; bytes]; channels];
            self.block2 = vec![vec![0u8; bytes]; channels];
        } else {
            self.block0.clear();
            self.block1.clear();
            self.block2.clear();
        }
    }

    /// `config_filter(outlink, reset)` from `af_biquads.c`.
    fn config_filter(&mut self, sample_rate: i32, reset: bool) -> Result<(), i32> {
        if sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.sample_rate = sample_rate;
        // C: double gain = s->gain * ((s->filter_type == tiltshelf) + 1.);
        let gain = self.gain * if self.kind == BiquadKind::TiltShelf { 2.0 } else { 1.0 };
        let a = ff_exp10(gain / 40.0);
        let w0 = 2.0 * M_PI * self.frequency / f64::from(sample_rate);
        let is_biquad = self.kind == BiquadKind::Biquad;

        self.bypass = (((w0 > M_PI || w0 <= 0.0) && reset) || self.width <= 0.0) && !is_biquad;
        if self.bypass {
            self.logs.push("Invalid frequency and/or width!\n".to_string());
            return Ok(());
        }
        if (w0 > M_PI || w0 <= 0.0) && !is_biquad {
            return Err(EINVAL);
        }

        let alpha = match self.width_type {
            WIDTH_TYPE_NONE => 0.0,
            WIDTH_TYPE_HERTZ => (w0.sin()) / (2.0 * self.frequency / self.width),
            WIDTH_TYPE_KHERTZ => (w0.sin()) / (2.0 * self.frequency / (self.width * 1000.0)),
            WIDTH_TYPE_OCTAVE => {
                w0.sin() * ((2.0f64.ln() / 2.0 * self.width * w0) / w0.sin()).sinh()
            }
            WIDTH_TYPE_QFACTOR => (w0.sin()) / (2.0 * self.width),
            WIDTH_TYPE_SLOPE => {
                (w0.sin()) / 2.0
                    * ((a + 1.0 / a) * (1.0 / self.width - 1.0) + 2.0).sqrt()
            }
            _ => {
                return Err(EINVAL);
            }
        };

        let cos_w0 = w0.cos();
        let beta = 2.0 * a.sqrt();

        match self.kind {
            BiquadKind::Biquad => {
                self.a_double = self.oa;
                self.b_double = self.ob;
            }
            BiquadKind::LowShelf | BiquadKind::TiltShelf => {
                if self.poles == 1 {
                    let a1 = ff_exp10(gain / 20.0);
                    let ro = -(w0 / 2.0 - M_PI_4).sin() / (w0 / 2.0 + M_PI_4).sin();
                    let n = (a1 + 1.0) / (a1 - 1.0);
                    let alpha1 = if a1 == 1.0 {
                        0.0
                    } else {
                        n - ffsign(n) * (n * n - 1.0).sqrt()
                    };
                    let beta0 = ((1.0 + a1) + (1.0 - a1) * alpha1) * 0.5;
                    let beta1 = ((1.0 - a1) + (1.0 + a1) * alpha1) * 0.5;

                    self.a_double[0] = 1.0 + ro * alpha1;
                    self.a_double[1] = -ro - alpha1;
                    self.a_double[2] = 0.0;
                    self.b_double[0] = beta0 + ro * beta1;
                    self.b_double[1] = -beta1 - ro * beta0;
                    self.b_double[2] = 0.0;
                } else {
                    self.a_double[0] = (a + 1.0) + (a - 1.0) * cos_w0 + beta * alpha;
                    self.a_double[1] = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
                    self.a_double[2] = (a + 1.0) + (a - 1.0) * cos_w0 - beta * alpha;
                    self.b_double[0] = a * ((a + 1.0) - (a - 1.0) * cos_w0 + beta * alpha);
                    self.b_double[1] = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
                    self.b_double[2] = a * ((a + 1.0) - (a - 1.0) * cos_w0 - beta * alpha);
                }
            }
            BiquadKind::HighShelf => {
                if self.poles == 1 {
                    let a1 = ff_exp10(gain / 20.0);
                    let ro = (w0 / 2.0 - M_PI_4).sin() / (w0 / 2.0 + M_PI_4).sin();
                    let n = (a1 + 1.0) / (a1 - 1.0);
                    let alpha1 = if a1 == 1.0 {
                        0.0
                    } else {
                        n - ffsign(n) * (n * n - 1.0).sqrt()
                    };
                    let beta0 = ((1.0 + a1) + (1.0 - a1) * alpha1) * 0.5;
                    let beta1 = ((1.0 - a1) + (1.0 + a1) * alpha1) * 0.5;

                    self.a_double[0] = 1.0 + ro * alpha1;
                    self.a_double[1] = ro + alpha1;
                    self.a_double[2] = 0.0;
                    self.b_double[0] = beta0 + ro * beta1;
                    self.b_double[1] = beta1 + ro * beta0;
                    self.b_double[2] = 0.0;
                } else {
                    self.a_double[0] = (a + 1.0) - (a - 1.0) * cos_w0 + beta * alpha;
                    self.a_double[1] = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
                    self.a_double[2] = (a + 1.0) - (a - 1.0) * cos_w0 - beta * alpha;
                    self.b_double[0] = a * ((a + 1.0) + (a - 1.0) * cos_w0 + beta * alpha);
                    self.b_double[1] = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
                    self.b_double[2] = a * ((a + 1.0) + (a - 1.0) * cos_w0 - beta * alpha);
                }
            }
            BiquadKind::BandPass => {
                self.a_double[0] = 1.0 + alpha;
                self.a_double[1] = -2.0 * cos_w0;
                self.a_double[2] = 1.0 - alpha;
                if self.csg {
                    self.b_double[0] = w0.sin() / 2.0;
                    self.b_double[1] = 0.0;
                    self.b_double[2] = -w0.sin() / 2.0;
                } else {
                    self.b_double[0] = alpha;
                    self.b_double[1] = 0.0;
                    self.b_double[2] = -alpha;
                }
            }
        }

        // s->a_double[1] /= s->a_double[0]; ... s->a_double[0] /= s->a_double[0];
        self.a_double[1] /= self.a_double[0];
        self.a_double[2] /= self.a_double[0];
        self.b_double[0] /= self.a_double[0];
        self.b_double[1] /= self.a_double[0];
        self.b_double[2] /= self.a_double[0];
        self.a_double[0] /= self.a_double[0];

        if self.normalize && (self.b_double[0] + self.b_double[1] + self.b_double[2]).abs() > 1e-6 {
            let factor = (self.a_double[0] + self.a_double[1] + self.a_double[2])
                / (self.b_double[0] + self.b_double[1] + self.b_double[2]);
            self.b_double[0] *= factor;
            self.b_double[1] *= factor;
            self.b_double[2] *= factor;
        }

        if self.kind == BiquadKind::TiltShelf {
            self.b_double[0] /= a;
            self.b_double[1] /= a;
            self.b_double[2] /= a;
        }

        // convert_dir2latt / convert_dir2svf / convert_dir2zdf
        match self.transform_type {
            TRANSFORM_LATT => {
                let k1 = self.a_double[2];
                let k0 = self.a_double[1] / (1.0 + k1);
                let v2 = self.b_double[2];
                let v1 = self.b_double[1] - v2 * self.a_double[1];
                let v0 = self.b_double[0] - v1 * k0 - v2 * k1;
                self.a_double[1] = k0;
                self.a_double[2] = k1;
                self.b_double[0] = v0;
                self.b_double[1] = v1;
                self.b_double[2] = v2;
            }
            TRANSFORM_SVF => {
                let a0 = -self.a_double[1];
                let a1 = -self.a_double[2];
                let b0 = self.b_double[1] - self.a_double[1] * self.b_double[0];
                let b1 = self.b_double[2] - self.a_double[2] * self.b_double[0];
                let b2 = self.b_double[0];
                self.a_double[1] = a0;
                self.a_double[2] = a1;
                self.b_double[0] = b0;
                self.b_double[1] = b1;
                self.b_double[2] = b2;
            }
            TRANSFORM_ZDF => {
                self.convert_dir2zdf(sample_rate);
            }
            _ => {}
        }

        self.a_float[0] = self.a_double[0] as f32;
        self.a_float[1] = self.a_double[1] as f32;
        self.a_float[2] = self.a_double[2] as f32;
        self.b_float[0] = self.b_double[0] as f32;
        self.b_float[1] = self.b_double[1] as f32;
        self.b_float[2] = self.b_double[2] as f32;

        self.configured = true;
        Ok(())
    }

    fn convert_width2qfactor(
        &self,
        width: f64,
        frequency: f64,
        gain: f64,
        sample_rate: i32,
        width_type: i32,
    ) -> f64 {
        let w0 = 2.0 * M_PI * frequency / f64::from(sample_rate);
        let a = ff_exp10(gain / 40.0);
        match width_type {
            WIDTH_TYPE_NONE | WIDTH_TYPE_QFACTOR => width,
            WIDTH_TYPE_HERTZ => frequency / width,
            WIDTH_TYPE_KHERTZ => frequency / (width * 1000.0),
            WIDTH_TYPE_OCTAVE => 1.0 / (2.0 * (2.0f64.ln() / 2.0 * width * w0 / w0.sin()).sinh()),
            WIDTH_TYPE_SLOPE => 1.0 / ((a + 1.0 / a) * (1.0 / width - 1.0) + 2.0).sqrt(),
            _ => width,
        }
    }

    /// `convert_dir2zdf()` from `af_biquads.c`.
    fn convert_dir2zdf(&mut self, sample_rate: i32) {
        let q = self.convert_width2qfactor(
            self.width,
            self.frequency,
            self.gain,
            sample_rate,
            self.width_type,
        );
        let mut a = [0.0f64; 3];
        let mut m = [0.0f64; 3];
        match self.kind {
            BiquadKind::Biquad => {
                a = self.oa;
                m = self.ob;
            }
            BiquadKind::LowShelf => {
                let a_gain = ff_exp10(self.gain / 40.0);
                let g = (M_PI * self.frequency / f64::from(sample_rate)).tan() / a_gain.sqrt();
                let k = 1.0 / q;
                a[0] = 1.0 / (1.0 + g * (g + k));
                a[1] = g * a[0];
                a[2] = g * a[1];
                m[0] = 1.0;
                m[1] = k * (a_gain - 1.0);
                m[2] = a_gain * a_gain - 1.0;
            }
            BiquadKind::TiltShelf => {
                let a_gain = ff_exp10(self.gain / 20.0);
                let g = (M_PI * self.frequency / f64::from(sample_rate)).tan() / a_gain.sqrt();
                let k = 1.0 / q;
                a[0] = 1.0 / (1.0 + g * (g + k));
                a[1] = g * a[0];
                a[2] = g * a[1];
                m[0] = 1.0 / a_gain;
                m[1] = k * (a_gain - 1.0) / a_gain;
                m[2] = (a_gain * a_gain - 1.0) / a_gain;
            }
            BiquadKind::HighShelf => {
                let a_gain = ff_exp10(self.gain / 40.0);
                let g = (M_PI * self.frequency / f64::from(sample_rate)).tan() * a_gain.sqrt();
                let k = 1.0 / q;
                a[0] = 1.0 / (1.0 + g * (g + k));
                a[1] = g * a[0];
                a[2] = g * a[1];
                m[0] = a_gain * a_gain;
                m[1] = k * (1.0 - a_gain) * a_gain;
                m[2] = 1.0 - a_gain * a_gain;
            }
            BiquadKind::BandPass => {
                let g = (M_PI * self.frequency / f64::from(sample_rate)).tan();
                let k = 1.0 / q;
                a[0] = 1.0 / (1.0 + g * (g + k));
                a[1] = g * a[0];
                a[2] = g * a[1];
                m[0] = 0.0;
                m[1] = if self.csg { 1.0 } else { k };
                m[2] = 0.0;
            }
        }
        self.a_double = a;
        self.b_double = m;
    }

    fn filter_plane_f32(
        transform: i32,
        a: [f32; 3],
        b: [f32; 3],
        mix: f64,
        fmt: i32,
        input: &[u8],
        output: &mut [u8],
        ns: usize,
        cache: &mut [f32; 4],
        clip: &mut i32,
    ) {
        let mut in_vals = vec![0.0f32; ns];
        load_plane_f32(fmt, input, ns, &mut in_vals);
        let mut out_vals = vec![0.0f32; ns];
        run_channel::<f32>(transform, a, b, mix, &in_vals, &mut out_vals, cache);
        store_plane_f32(fmt, output, &out_vals, clip);
    }

    fn filter_plane_f64(
        transform: i32,
        a: [f64; 3],
        b: [f64; 3],
        mix: f64,
        fmt: i32,
        input: &[u8],
        output: &mut [u8],
        ns: usize,
        cache: &mut [f64; 4],
        clip: &mut i32,
    ) {
        let mut in_vals = vec![0.0f64; ns];
        load_plane_f64(fmt, input, ns, &mut in_vals);
        let mut out_vals = vec![0.0f64; ns];
        run_channel::<f64>(transform, a, b, mix, &in_vals, &mut out_vals, cache);
        store_plane_f64(fmt, output, &out_vals, clip);
    }

    fn flush_clip_logs(&mut self, channels: usize) {
        for ch in 0..channels.min(self.clip.len()) {
            if self.clip[ch] > 0 {
                self.logs.push(format!(
                    "Channel {ch} clipping {} times. Please reduce gain.\n",
                    self.clip[ch]
                ));
            }
            self.clip[ch] = 0;
        }
    }

    fn process_frame(&mut self, link: &Link, frame: AVFrame, channels: usize) -> Result<AVFrame, i32> {
        let fmt = frame.format;
        let ns = frame.nb_samples.max(0) as usize;
        let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
        if bps == 0 {
            return Err(EINVAL);
        }
        for ch in 0..channels {
            if frame.plane(ch).len() < ns * bps {
                return Err(EINVAL);
            }
        }
        let layout = frame_layout(&frame, link, channels);
        let selected = self.selected_channels(&layout, channels);
        let sample_rate = sample_rate_of(&frame, link);
        let time_base = tb_of(&frame, link);

        let mut out = alloc_audio_frame(fmt, channels, &layout, sample_rate, time_base, ns);
        copy_props(&mut out, &frame);
        out.ch_layout = layout.clone();
        out.channel_layout = if layout.order == AV_CHANNEL_ORDER_NATIVE {
            layout.mask
        } else {
            0
        };
        out.channels = channels as i32;
        out.sample_rate = sample_rate;
        out.time_base = time_base;

        let transform = self.transform_type;
        let mix = self.mix;
        match fmt {
            AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_FLTP => {
                if self.cache_f32.len() < channels {
                    self.cache_f32.resize(channels, [0.0; 4]);
                }
                let a = self.a_float;
                let b = self.b_float;
                for ch in 0..channels {
                    let src = frame.plane(ch);
                    let dst = out.plane_mut(ch);
                    if selected[ch] {
                        Self::filter_plane_f32(
                            transform,
                            a,
                            b,
                            mix,
                            fmt,
                            src,
                            dst,
                            ns,
                            &mut self.cache_f32[ch],
                            &mut self.clip[ch],
                        );
                    } else {
                        dst[..ns * bps].copy_from_slice(&src[..ns * bps]);
                    }
                }
            }
            AV_SAMPLE_FMT_S32P | AV_SAMPLE_FMT_DBLP => {
                if self.cache_f64.len() < channels {
                    self.cache_f64.resize(channels, [0.0; 4]);
                }
                let a = self.a_double;
                let b = self.b_double;
                for ch in 0..channels {
                    let src = frame.plane(ch);
                    let dst = out.plane_mut(ch);
                    if selected[ch] {
                        Self::filter_plane_f64(
                            transform,
                            a,
                            b,
                            mix,
                            fmt,
                            src,
                            dst,
                            ns,
                            &mut self.cache_f64[ch],
                            &mut self.clip[ch],
                        );
                    } else {
                        dst[..ns * bps].copy_from_slice(&src[..ns * bps]);
                    }
                }
            }
            _ => return Err(EINVAL),
        }
        self.flush_clip_logs(channels);
        Ok(out)
    }

    fn make_chunk_frame(
        &self,
        chunk: &[Vec<u8>],
        chunk_ns: usize,
        chunk_pts: i64,
        channels: usize,
    ) -> AVFrame {
        let layout = self.frame_layout.clone();
        let sample_rate = self.sample_rate;
        let time_base = self.frame_time_base;
        let bps = self.bps();
        let mut out = alloc_audio_frame(
            self.format,
            channels,
            &layout,
            sample_rate,
            time_base,
            chunk_ns,
        );
        out.pts = chunk_pts;
        for ch in 0..channels {
            let dst = out.plane_mut(ch);
            let n = (chunk_ns * bps).min(dst.len()).min(chunk[ch].len());
            dst[..n].copy_from_slice(&chunk[ch][..n]);
        }
        out
    }

    fn process_block_chunk(
        &mut self,
        link: &Link,
        chunk: &[Vec<u8>],
        chunk_ns: usize,
        chunk_pts: i64,
        channels: usize,
    ) -> Result<(), i32> {
        let bs = self.block_samples as usize;
        let bps = av_get_bytes_per_sample(self.format).max(0) as usize;
        let block_bytes = bs * bps;
        let total_bytes = block_bytes * 2;
        let layout = self.frame_layout.clone();
        let sample_rate = if link.sample_rate > 0 {
            link.sample_rate
        } else {
            self.sample_rate
        };
        let time_base = link.time_base;

        let selected = self.selected_channels(&layout, channels);
        let drop = self.s_pts == AV_NOPTS_VALUE;
        let mut out = alloc_audio_frame(self.format, channels, &layout, sample_rate, time_base, bs);

        let transform = self.transform_type;
        let mix = self.mix;
        let a_f = self.a_float;
        let b_f = self.b_float;
        let a_d = self.a_double;
        let b_d = self.b_double;

        for ch in 0..channels {
            let dst = out.plane_mut(ch);
            if !selected[ch] {
                let n = (chunk_ns * bps).min(dst.len());
                dst[..n].copy_from_slice(&chunk[ch][..n]);
                continue;
            }
            // block[0][block_samples..] = input chunk; zero-pad if short
            let copy_len = (chunk_ns * bps).min(block_bytes);
            let need_zero = bs.saturating_sub(chunk_ns) * bps;
            {
                let b0 = &mut self.block0[ch];
                b0[block_bytes..block_bytes + copy_len].copy_from_slice(&chunk[ch][..copy_len]);
                for byte in &mut b0[block_bytes + copy_len..block_bytes + copy_len + need_zero] {
                    *byte = 0;
                }
            }
            // forward pass over the first half with cache[0]
            {
                let input = self.block0[ch][..block_bytes].to_vec();
                let mut output = vec![0u8; block_bytes];
                if matches!(self.format, AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_FLTP) {
                    Self::filter_plane_f32(
                        transform,
                        a_f,
                        b_f,
                        mix,
                        self.format,
                        &input,
                        &mut output,
                        bs,
                        &mut self.cache_f32[ch],
                        &mut self.clip[ch],
                    );
                    // cache[1] = cache[0]
                    self.cache1_f32[ch] = self.cache_f32[ch];
                    self.block1[ch][..block_bytes].copy_from_slice(&output);
                } else {
                    Self::filter_plane_f64(
                        transform,
                        a_d,
                        b_d,
                        mix,
                        self.format,
                        &input,
                        &mut output,
                        bs,
                        &mut self.cache_f64[ch],
                        &mut self.clip[ch],
                    );
                    self.cache1_f64[ch] = self.cache_f64[ch];
                    self.block1[ch][..block_bytes].copy_from_slice(&output);
                }
            }
            // forward pass over the second half with cache[1]
            {
                let input = self.block0[ch][block_bytes..total_bytes].to_vec();
                let mut output = vec![0u8; block_bytes];
                if matches!(self.format, AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_FLTP) {
                    let mut cache = self.cache1_f32[ch];
                    Self::filter_plane_f32(
                        transform,
                        a_f,
                        b_f,
                        mix,
                        self.format,
                        &input,
                        &mut output,
                        bs,
                        &mut cache,
                        &mut self.clip[ch],
                    );
                    // C does not write cache[1] back here, but it is overwritten next call.
                    self.block1[ch][block_bytes..total_bytes].copy_from_slice(&output);
                } else {
                    let mut cache = self.cache1_f64[ch];
                    Self::filter_plane_f64(
                        transform,
                        a_d,
                        b_d,
                        mix,
                        self.format,
                        &input,
                        &mut output,
                        bs,
                        &mut cache,
                        &mut self.clip[ch],
                    );
                    self.block1[ch][block_bytes..total_bytes].copy_from_slice(&output);
                }
            }
            // reverse block[1] -> block[2]
            self.block2[ch].copy_from_slice(&self.block1[ch]);
            reverse_samples_in_place(self.format, &mut self.block2[ch]);
            // silence cache[1], then filter block[2] in place
            if matches!(self.format, AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_FLTP) {
                self.cache1_f32[ch] = [0.0; 4];
                let input = self.block2[ch].clone();
                let mut output = vec![0u8; total_bytes];
                Self::filter_plane_f32(
                    transform,
                    a_f,
                    b_f,
                    mix,
                    self.format,
                    &input,
                    &mut output,
                    2 * bs,
                    &mut self.cache1_f32[ch],
                    &mut self.clip[ch],
                );
                self.block2[ch] = output;
            } else {
                self.cache1_f64[ch] = [0.0; 4];
                let input = self.block2[ch].clone();
                let mut output = vec![0u8; total_bytes];
                Self::filter_plane_f64(
                    transform,
                    a_d,
                    b_d,
                    mix,
                    self.format,
                    &input,
                    &mut output,
                    2 * bs,
                    &mut self.cache1_f64[ch],
                    &mut self.clip[ch],
                );
                self.block2[ch] = output;
            }
            // reverse block[2] -> block[1]
            self.block1[ch].copy_from_slice(&self.block2[ch]);
            reverse_samples_in_place(self.format, &mut self.block1[ch]);
            // output first half
            dst[..block_bytes].copy_from_slice(&self.block1[ch][..block_bytes]);
            // memmove block[0] first half = second half
            let second = self.block0[ch][block_bytes..total_bytes].to_vec();
            self.block0[ch][..block_bytes].copy_from_slice(&second);
        }

        self.flush_clip_logs(channels);

        out.pts = self.s_pts;
        out.nb_samples = self.s_nb_samples;
        self.s_pts = chunk_pts;
        self.s_nb_samples = chunk_ns as i32;
        if !drop {
            self.pending.push_back(out);
        }
        Ok(())
    }

    fn append_to_fifo(&mut self, frame: &AVFrame, channels: usize, ns: usize) {
        let bps = av_get_bytes_per_sample(frame.format).max(0) as usize;
        for ch in 0..channels {
            let plane = frame.plane(ch);
            self.fifo[ch].extend_from_slice(&plane[..ns * bps]);
        }
        self.fifo_samples += ns;
        self.segments.push_back((frame.pts, ns));
    }

    fn pop_chunk(&mut self, channels: usize, n: usize) -> (Vec<Vec<u8>>, i64) {
        let bps = self.bps();
        let chunk_pts = self
            .segments
            .front()
            .map_or(AV_NOPTS_VALUE, |&(pts, _)| pts);
        let mut left = n;
        while left > 0 {
            if let Some(front) = self.segments.front_mut() {
                if front.1 > left {
                    front.0 = front.0.saturating_add(left as i64);
                    front.1 -= left;
                    left = 0;
                } else {
                    left -= front.1;
                    self.segments.pop_front();
                }
            } else {
                break;
            }
        }
        let mut chunk = Vec::with_capacity(channels);
        for ch in 0..channels {
            let bytes = n * bps;
            chunk.push(self.fifo[ch].drain(..bytes).collect());
        }
        self.fifo_samples -= n;
        (chunk, chunk_pts)
    }

    fn bps(&self) -> usize {
        av_get_bytes_per_sample(self.format).max(0) as usize
    }

    fn filter_frame_impl(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        if self.bypass {
            if self.block_samples == 0 {
                return Ok(frame);
            }
            // activate() still consumes block_samples chunks before filter_frame()
            // sees the bypass flag; filter_frame() itself passes each chunk through.
            let channels = channels_of(&frame, link);
            if channels == 0 {
                return Err(EINVAL);
            }
            let ns = frame.nb_samples.max(0) as usize;
            if ns == 0 {
                return Ok(frame);
            }
            if self.fifo.len() != channels {
                self.fifo = vec![Vec::new(); channels];
                self.fifo_samples = 0;
                self.segments.clear();
            }
            if self.frame_layout.nb_channels == 0 {
                self.frame_layout = frame_layout(&frame, link, channels);
            }
            if link.time_base.den != 0 {
                self.frame_time_base = link.time_base;
            }
            if self.sample_rate == 0 {
                self.sample_rate = sample_rate_of(&frame, link);
            }
            self.append_to_fifo(&frame, channels, ns);
            let bs = self.block_samples as usize;
            while self.fifo_samples >= bs {
                let (chunk, chunk_pts) = self.pop_chunk(channels, bs);
                let out = self.make_chunk_frame(&chunk, bs, chunk_pts, channels);
                self.pending.push_back(out);
            }
            return self.pending.pop_front().ok_or(EAGAIN);
        }
        if !self.configured {
            self.configure(link)?;
        }
        if !self.accepted_formats().contains(&frame.format) || frame.format != self.format {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels == 0 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        if ns == 0 {
            return Ok(frame);
        }
        if self.block_samples == 0 {
            return self.process_frame(link, frame, channels);
        }

        // block_samples > 0: buffer like ff_inlink_consume_samples()
        if self.fifo.len() != channels {
            self.fifo = vec![Vec::new(); channels];
            self.fifo_samples = 0;
            self.segments.clear();
        }
        if self.frame_layout.nb_channels == 0 {
            self.frame_layout = frame_layout(&frame, link, channels);
        }
        self.append_to_fifo(&frame, channels, ns);
        let bs = self.block_samples as usize;
        while self.fifo_samples >= bs {
            let (chunk, chunk_pts) = self.pop_chunk(channels, bs);
            self.process_block_chunk(link, &chunk, bs, chunk_pts, channels)?;
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }

    /// EOF flush for `blocksize > 0` (`activate()`'s status handling).
    pub fn drain(&mut self) -> Vec<AVFrame> {
        if self.block_samples == 0 {
            return self.take_pending();
        }
        if self.bypass {
            let channels = self.fifo.len();
            if channels > 0 {
                if self.fifo_samples > 0 {
                    let n = self.fifo_samples;
                    let (chunk, chunk_pts) = self.pop_chunk(channels, n);
                    let out = self.make_chunk_frame(&chunk, n, chunk_pts, channels);
                    self.pending.push_back(out);
                }
                let bs = self.block_samples as usize;
                let bps = self.bps().max(1);
                let zeros = vec![vec![0u8; bs * bps]; channels];
                let out = self.make_chunk_frame(&zeros, bs, AV_NOPTS_VALUE, channels);
                self.pending.push_back(out);
            }
            return self.take_pending();
        }
        if !self.configured {
            return self.take_pending();
        }
        let channels = self.channels;
        let bs = self.block_samples as usize;
        let bps = self.bps();
        if self.fifo_samples > 0 && self.fifo.len() == channels {
            let n = self.fifo_samples.min(bs);
            let (chunk, chunk_pts) = self.pop_chunk(channels, n);
            let mut link = Link::new(MEDIA_AUDIO);
            link.format = self.format;
            link.sample_rate = self.sample_rate;
            link.channels = channels as i32;
            link.channel_layout = if self.frame_layout.order == AV_CHANNEL_ORDER_NATIVE {
                self.frame_layout.mask
            } else {
                0
            };
            link.time_base = AVRational::new(1, self.sample_rate.max(1));
            let _ = self.process_block_chunk(&link, &chunk, n, chunk_pts, channels);
        }
        // EOF call: output the second half of block[1] for `s_nb_samples` samples.
        let drop = self.s_pts == AV_NOPTS_VALUE;
        if !drop && self.s_nb_samples > 0 {
            let n = self.s_nb_samples as usize;
            let layout = self.frame_layout.clone();
            let sample_rate = self.sample_rate;
            let mut out = alloc_audio_frame(
                self.format,
                channels,
                &layout,
                sample_rate,
                AVRational::new(1, sample_rate.max(1)),
                n,
            );
            out.pts = self.s_pts;
            out.nb_samples = self.s_nb_samples;
            let selected = self.selected_channels(&layout, channels);
            for ch in 0..channels {
                if selected[ch] {
                    let start = bs * bps;
                    let end = start + n.min(bs) * bps;
                    let src = &self.block1[ch][start..end];
                    let dst = out.plane_mut(ch);
                    let len = src.len().min(dst.len());
                    dst[..len].copy_from_slice(&src[..len]);
                }
            }
            self.pending.push_back(out);
        }
        self.s_pts = AV_NOPTS_VALUE;
        self.s_nb_samples = self.block_samples;
        self.take_pending()
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        if link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if link.format >= 0 && !self.accepted_formats().contains(&link.format) {
            return Err(EINVAL);
        }
        let channels = if link.channels > 0 {
            link.channels as usize
        } else if link.channel_layout != 0 {
            link.channel_layout.count_ones() as usize
        } else {
            0
        };
        if channels == 0 {
            return Err(EINVAL);
        }
        if link.format >= 0 {
            self.format = link.format;
        }
        self.config_filter(link.sample_rate, true)?;
        if !self.bypass {
            self.reset_state(channels);
        } else {
            self.fifo = Vec::new();
            self.fifo_samples = 0;
            self.segments.clear();
            self.pending.clear();
        }
        self.channels = channels;
        self.frame_layout = layout_from_link(link, channels);
        if link.time_base.den != 0 {
            self.frame_time_base = link.time_base;
        }
        Ok(())
    }
}

// ------------------------------------------------------------- public filters

macro_rules! define_biquad_filter {
    ($struct_name:ident, $kind:expr, $filtername:literal) => {
        #[doc = concat!("`", $filtername, "` filter (see module docs).")]
        pub struct $struct_name {
            inner: BiquadsEngine,
        }

        impl $struct_name {
            pub fn parse(args: &str) -> Result<Box<Self>, i32> {
                Ok(Box::new(Self {
                    inner: BiquadsEngine::parse($kind, args)?,
                }))
            }

            pub fn is_bypass(&self) -> bool {
                self.inner.is_bypass()
            }

            pub fn coefficients(&self) -> ([f64; 3], [f64; 3]) {
                self.inner.coefficients()
            }

            pub fn take_logs(&mut self) -> Vec<String> {
                self.inner.take_logs()
            }

            pub fn take_pending(&mut self) -> Vec<AVFrame> {
                self.inner.take_pending()
            }

            pub fn drain(&mut self) -> Vec<AVFrame> {
                self.inner.drain()
            }
        }

        impl std::ops::Deref for $struct_name {
            type Target = BiquadsEngine;
            fn deref(&self) -> &Self::Target {
                &self.inner
            }
        }

        impl FilterInstance for $struct_name {
            fn name(&self) -> &str {
                self.inner.filter_name()
            }
            fn inputs(&self) -> &[FilterPad] {
                &self.inner.in_pads
            }
            fn outputs(&self) -> &[FilterPad] {
                &self.inner.out_pads
            }
            fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
                self.inner.accepted_formats()
            }
            fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
                self.inner.configure(in_link)
            }
            fn filter_frame(&mut self, in_link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
                self.inner.filter_frame_impl(in_link, frame)
            }
        }
    };
}

define_biquad_filter!(BandPassFilter, BiquadKind::BandPass, "bandpass");
define_biquad_filter!(LowShelfFilter, BiquadKind::LowShelf, "lowshelf");
define_biquad_filter!(HighShelfFilter, BiquadKind::HighShelf, "highshelf");
define_biquad_filter!(TiltShelfFilter, BiquadKind::TiltShelf, "tiltshelf");
define_biquad_filter!(BiquadFilter, BiquadKind::Biquad, "biquad");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_upstream() {
        let bp = BandPassFilter::parse("").unwrap();
        assert_eq!(bp.frequency, 3000.0);
        assert_eq!(bp.width_type, WIDTH_TYPE_QFACTOR);
        assert_eq!(bp.width, 0.5);
        assert!(!bp.csg);
        assert_eq!(bp.mix, 1.0);
        assert_eq!(bp.precision, PRECISION_AUTO);
        assert_eq!(bp.block_samples, 0);
        assert_eq!(bp.name(), "bandpass");

        let ls = LowShelfFilter::parse("").unwrap();
        assert_eq!(ls.frequency, 100.0);
        assert_eq!(ls.width, 0.5);
        assert_eq!(ls.gain, 0.0);
        assert_eq!(ls.poles, 2);
        assert_eq!(ls.name(), "lowshelf");

        let hs = HighShelfFilter::parse("").unwrap();
        assert_eq!(hs.frequency, 3000.0);
        assert_eq!(hs.width, 0.5);
        assert_eq!(hs.gain, 0.0);
        assert_eq!(hs.poles, 2);
        assert_eq!(hs.name(), "highshelf");

        let ts = TiltShelfFilter::parse("").unwrap();
        assert_eq!(ts.frequency, 3000.0);
        assert_eq!(ts.width, 0.5);
        assert_eq!(ts.gain, 0.0);
        assert_eq!(ts.poles, 2);
        assert_eq!(ts.name(), "tiltshelf");

        let bq = BiquadFilter::parse("").unwrap();
        assert_eq!(bq.frequency, 0.0);
        assert_eq!(bq.width_type, WIDTH_TYPE_NONE);
        assert_eq!(bq.width, 0.0);
        assert_eq!(bq.poles, 0);
        assert_eq!(bq.oa, [1.0, 0.0, 0.0]);
        assert_eq!(bq.ob, [0.0, 0.0, 0.0]);
        assert_eq!(bq.mix, 1.0);
        assert!(!bq.normalize);
        assert_eq!(bq.transform_type, TRANSFORM_DI);
        assert_eq!(bq.precision, PRECISION_AUTO);
        assert_eq!(bq.block_samples, 0);
        assert_eq!(bq.name(), "biquad");
    }

    #[test]
    fn option_aliases_and_ranges() {
        let bp = BandPassFilter::parse(
            "f=1000:t=h:w=200:csg=1:m=0.5:c=FL:n=1:a=latt:r=s32:b=512",
        )
        .unwrap();
        assert_eq!(bp.frequency, 1000.0);
        assert_eq!(bp.width_type, WIDTH_TYPE_HERTZ);
        assert_eq!(bp.width, 200.0);
        assert!(bp.csg);
        assert_eq!(bp.mix, 0.5);
        assert_eq!(bp.ch_layout_str, "FL");
        assert!(bp.normalize);
        assert_eq!(bp.transform_type, TRANSFORM_LATT);
        assert_eq!(bp.precision, PRECISION_S32);
        assert_eq!(bp.block_samples, 512);

        let ls = LowShelfFilter::parse(
            "frequency=200:width_type=s:width=2:gain=-9:poles=1:mix=0.7:normalize=1",
        )
        .unwrap();
        assert_eq!(ls.frequency, 200.0);
        assert_eq!(ls.width_type, WIDTH_TYPE_SLOPE);
        assert_eq!(ls.gain, -9.0);
        assert_eq!(ls.poles, 1);
        assert!(ls.normalize);

        let hs = HighShelfFilter::parse("gain=6:poles=1:transform=zdf").unwrap();
        assert_eq!(hs.gain, 6.0);
        assert_eq!(hs.poles, 1);
        assert_eq!(hs.transform_type, TRANSFORM_ZDF);

        let ts = TiltShelfFilter::parse("frequency=4000:gain=6:width_type=o:width=2").unwrap();
        assert_eq!(ts.frequency, 4000.0);
        assert_eq!(ts.gain, 6.0);
        assert_eq!(ts.width_type, WIDTH_TYPE_OCTAVE);

        let bq = BiquadFilter::parse("a0=2:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:mix=0.8:n=1:r=f64")
            .unwrap();
        assert_eq!(bq.oa, [2.0, -0.5, 0.1]);
        assert_eq!(bq.ob, [0.25, 0.5, 0.25]);
        assert_eq!(bq.mix, 0.8);
        assert!(bq.normalize);
        assert_eq!(bq.precision, PRECISION_F64);

        assert!(BandPassFilter::parse("frequency=1000000").is_err());
        assert!(BandPassFilter::parse("frequency=-1").is_err());
        assert!(BandPassFilter::parse("width=0.0001").is_ok());
        assert!(BandPassFilter::parse("width=100000").is_err());
        assert!(BandPassFilter::parse("gain=6").is_err());
        assert!(BandPassFilter::parse("poles=1").is_err());
        assert!(BandPassFilter::parse("csg=2").is_err());
        assert!(BandPassFilter::parse("mix=1.5").is_err());
        assert!(BandPassFilter::parse("transform=7").is_err());
        assert!(BandPassFilter::parse("precision=4").is_err());
        assert!(BandPassFilter::parse("blocksize=32769").is_err());
        assert!(BandPassFilter::parse("width_type=none").is_err());
        assert!(LowShelfFilter::parse("csg=1").is_err());
        assert!(LowShelfFilter::parse("poles=0").is_err());
        assert!(HighShelfFilter::parse("poles=3").is_err());
        assert!(TiltShelfFilter::parse("gain=901").is_err());
        assert!(BiquadFilter::parse("frequency=1000").is_err());
        assert!(BiquadFilter::parse("width=1").is_err());
        assert!(BiquadFilter::parse("gain=1").is_err());
        assert!(BiquadFilter::parse("poles=1").is_err());
        assert!(BiquadFilter::parse("a0=2147483648").is_err());
        assert!(BiquadFilter::parse("a0=-2147483649").is_err());
        assert!(BiquadFilter::parse("a0=2147483647").is_ok());
        assert!(BiquadFilter::parse("b2=-2147483648").is_ok());
        assert!(BiquadFilter::parse("normalize=auto").is_err());
    }

    #[test]
    fn positional_shorthand() {
        let bp = BandPassFilter::parse("1000:h:200:1:0.8:all:0:dii:f32:512").unwrap();
        assert_eq!(bp.frequency, 1000.0);
        assert_eq!(bp.width_type, WIDTH_TYPE_HERTZ);
        assert_eq!(bp.width, 200.0);
        assert!(bp.csg);
        assert_eq!(bp.mix, 0.8);
        assert_eq!(bp.ch_layout_str, "all");
        assert!(!bp.normalize);
        assert_eq!(bp.transform_type, TRANSFORM_DII);
        assert_eq!(bp.precision, PRECISION_F32);
        assert_eq!(bp.block_samples, 512);

        let ls = LowShelfFilter::parse("150:q:2:6:1:0.5:FL:1:tdi:s16:256").unwrap();
        assert_eq!(ls.frequency, 150.0);
        assert_eq!(ls.gain, 6.0);
        assert_eq!(ls.poles, 1);
        assert_eq!(ls.mix, 0.5);
        assert_eq!(ls.ch_layout_str, "FL");
        assert!(ls.normalize);
        assert_eq!(ls.transform_type, TRANSFORM_TDI);
        assert_eq!(ls.precision, PRECISION_S16);
        assert_eq!(ls.block_samples, 256);

        let bq = BiquadFilter::parse("2:-0.5:0.1:0.25:0.5:0.25:0.8:all:1:latt:s32:128").unwrap();
        assert_eq!(bq.oa, [2.0, -0.5, 0.1]);
        assert_eq!(bq.ob, [0.25, 0.5, 0.25]);
        assert_eq!(bq.mix, 0.8);
        assert_eq!(bq.ch_layout_str, "all");
        assert!(bq.normalize);
        assert_eq!(bq.transform_type, TRANSFORM_LATT);
        assert_eq!(bq.precision, PRECISION_S32);
        assert_eq!(bq.block_samples, 128);
    }

    #[test]
    fn accepted_formats_follow_precision() {
        let auto = BandPassFilter::parse("").unwrap();
        assert_eq!(
            auto.query_formats(0),
            vec![
                AV_SAMPLE_FMT_S16P,
                AV_SAMPLE_FMT_S32P,
                AV_SAMPLE_FMT_FLTP,
                AV_SAMPLE_FMT_DBLP
            ]
        );
        let s16 = LowShelfFilter::parse("precision=s16").unwrap();
        assert_eq!(s16.query_formats(0), vec![AV_SAMPLE_FMT_S16P]);
        let s32 = HighShelfFilter::parse("precision=s32").unwrap();
        assert_eq!(s32.query_formats(0), vec![AV_SAMPLE_FMT_S32P]);
        let f32 = TiltShelfFilter::parse("precision=f32").unwrap();
        assert_eq!(f32.query_formats(0), vec![AV_SAMPLE_FMT_FLTP]);
        let f64 = BiquadFilter::parse("precision=f64").unwrap();
        assert_eq!(f64.query_formats(0), vec![AV_SAMPLE_FMT_DBLP]);
    }

    #[test]
    fn bypass_and_invalid_config() {
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_FLTP;
        link.sample_rate = 44100;
        link.channels = 2;
        link.channel_layout = 3;

        let mut f = BandPassFilter::parse("frequency=0").unwrap();
        f.configure(&link).unwrap();
        assert!(f.is_bypass());
        assert_eq!(f.take_logs(), vec!["Invalid frequency and/or width!\n"]);

        let mut f2 = LowShelfFilter::parse("width=0").unwrap();
        f2.configure(&link).unwrap();
        assert!(f2.is_bypass());

        let mut f3 = TiltShelfFilter::parse("frequency=3000:width=0.5").unwrap();
        f3.configure(&link).unwrap();
        assert!(!f3.is_bypass());

        // biquad ignores frequency/width bypass entirely.
        let mut f4 = BiquadFilter::parse("a0=1:b0=1").unwrap();
        f4.configure(&link).unwrap();
        assert!(!f4.is_bypass());
        assert!(f4.take_logs().is_empty());
    }

    #[test]
    fn tiltshelf_doubles_gain_and_scales_after_normalize() {
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_FLTP;
        link.sample_rate = 44100;
        link.channels = 2;
        link.channel_layout = 3;

        let mut f = TiltShelfFilter::parse("frequency=3000:width=0.5:gain=6").unwrap();
        f.configure(&link).unwrap();
        let (a, b) = f.coefficients();
        // Doubled gain => A = 10^(12/40) = 10^(6/20); the lowshelf blend has
        // dc gain A^2 and the post-normalization division by A leaves A.
        let ag = 10.0f64.powf(6.0 / 20.0);
        let ratio = (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2]);
        assert!((ratio - ag).abs() < 1e-12, "ratio={ratio}");
    }
}
