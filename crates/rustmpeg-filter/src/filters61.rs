//! Filter batch 61: channelmap, afreqshift/aphaseshift, superequalizer,
//! adynamicequalizer and adrc (wave-216).
//!
//! Clean-room ports of `libavfilter/af_channelmap.c`
//! (`CONFIG_CHANNELMAP_FILTER`), `libavfilter/af_afreqshift.c`
//! (`CONFIG_AFREQSHIFT_FILTER` + `CONFIG_APHASESHIFT_FILTER`),
//! `libavfilter/af_superequalizer.c` (`CONFIG_SUPEREQUALIZER_FILTER`),
//! `libavfilter/af_adynamicequalizer.c`
//! (`CONFIG_ADYNAMICEQUALIZER_FILTER`, together with
//! `adynamicequalizer_template.c`) and `libavfilter/af_adrc.c`
//! (`CONFIG_ADRC_FILTER`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: the five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS (the
//! locks directory is empty). The system ffmpeg 9.1 on PATH exposes
//! `channelmap`, `afreqshift`, `aphaseshift`, `superequalizer`,
//! `adynamicequalizer` and `adrc`. All are deterministic scalar C once
//! `-cpuflags 0` disables SIMD and `-filter_threads 1` forces a single job;
//! none needs a GPU, an external library, a neural-network backend or a
//! codec. Every source was confirmed at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Five upstream files are ported; `af_afreqshift.c` registers two filter
//! classes (`afreqshift` and `aphaseshift`), so the batch exposes six
//! filters.
//!
//! Rejected candidates from the same wave pool: `pan`
//! (libswresample rematrix engine, documented reject in filters59),
//! `aformat` (already ported as [`crate::filters::FormatFilter`]),
//! `vibrato`/`flanger`/`chorus`/`asoftclip`/`asupercut` (documented
//! uninitialized C heap state), the GPU wrappers
//! (`*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`/`*_qsv`/`*_d3d12`), the
//! external-library/neural filters (`ladspa`, `lv2`, `bs2b`, `rubberband`,
//! `whisper`, `sofalizer`, `arnndn`, `asr`, `sr`, `derain`, `nnedi`) and
//! the multi-input/multi-output filters (`aap`, `anlms`, `arls`, `amix`,
//! `amerge`, `join`, `axcorrelate`, `anequalizer`, `acrossover`, ...) which
//! this crate's single-input/single-output [`FilterInstance`] does not
//! model.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `channelmap`:
//!   - `map` (string, default unset): `in-out` channel pairs, or a bare
//!     input list, separated by `|`; channels are indices or names.
//!   - `channel_layout` (channel layout, default unset).
//!   - Positional: `map channel_layout`.
//! * `afreqshift`:
//!   - `shift` (double, default 0, range -INT_MAX..INT_MAX).
//!   - `level` (double, default 1, range 0..1).
//!   - `order` (int, default 8, range 1..16).
//!   - Positional: `shift level order`.
//! * `aphaseshift`: same fields, `shift` range -1..1.
//! * `superequalizer`: `1b`..`18b` (float, default 1, range 0..20), the
//!   18 octave-band gains; positional in that order.
//! * `adynamicequalizer`:
//!   - `threshold` (double, default 0, range 0..100).
//!   - `dfrequency` (double, default 1000, range 2..1000000).
//!   - `dqfactor` (double, default 1, range 0.001..1000).
//!   - `tfrequency` (double, default 1000, range 2..1000000).
//!   - `tqfactor` (double, default 1, range 0.001..1000).
//!   - `attack` (double, default 20, range 0.01..2000).
//!   - `release` (double, default 200, range 0.01..2000).
//!   - `ratio` (double, default 1, range 0..30).
//!   - `makeup` (double, default 0, range 0..1000).
//!   - `range` (double, default 50, range 1..2000).
//!   - `mode` (int, default `listen`=0, range -1..4, unit `mode`):
//!     `listen`=-1, `cutbelow`=0, `cutabove`=1, `boostbelow`=2,
//!     `boostabove`=3.
//!   - `dftype` (int, default `bandpass`=0, range 0..3, unit `dftype`):
//!     `bandpass`, `lowpass`, `highpass`, `peak`.
//!   - `tftype` (int, default `bell`=0, range 0..2, unit `tftype`):
//!     `bell`, `lowshelf`, `highshelf`.
//!   - `auto` (int, default `off`=2, range 1..4, unit `auto`):
//!     `disabled`=1, `off`=2, `on`=3, `adaptive`=4.
//!   - `precision` (int, default `auto`=0, range 0..2, unit `precision`):
//!     `auto`, `float`, `double`.
//!   - Positional: all of the above in declaration order.
//! * `adrc`:
//!   - `transfer` (string, default `p`).
//!   - `attack` (double, default 50, range 1..1000).
//!   - `release` (double, default 100, range 5..2000).
//!   - `channels` (string, default `all`).
//!   - Positional: `transfer attack release channels`.
//!
//! Numeric options are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: range checks on the parsed double, named unit constants before
//! the numeric form and `AV_OPT_TYPE_BOOL` through `set_string_bool`.
//!
//! # Accepted formats
//!
//! * `channelmap`: every planar sample format (`U8P`, `S16P`, `S32P`,
//!   `S64P`, `FLTP`, `DBLP`); the output layout is the configured one.
//! * `afreqshift`/`aphaseshift`: `FLTP` or `DBLP`, any layout.
//! * `superequalizer`: `FLTP` only, any layout.
//! * `adynamicequalizer`: `FLTP`/`DBLP` (auto picks by upstream scoring;
//!   `float` forces `FLTP`, `double` forces `DBLP`), any layout.
//! * `adrc`: `FLTP` only, any layout.
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aformat`/`aresample`, which is the CLI's job in this crate
//! too).
//!
//! # Port notes / limits
//!
//! * `channelmap` is a plane reordering: the output frame shares the input
//!   plane buffers (refcount bumps), like the C `extended_data` rewrite.
//! * `afreqshift`/`aphaseshift` port the shared allpass Hilbert pair: the
//!   elliptic-coefficient computation (`compute_transition_param`,
//!   `compute_acc_num/den`, `compute_coef`) and the per-sample recurrence.
//!   `afreqshift` rotates every sample by `shift`, `aphaseshift` rotates by
//!   the block-constant `shift*PI`.
//! * `superequalizer` ports the Kaiser-windowed FIR design (`izero`,
//!   `alpha`, `hn_lpf`, `hn_imp`, `hn`, `win`) and the overlap-add RDFT
//!   engine. The RDFT is the release/9.1 scalar float transform already
//!   ported in [`crate::filters48::RdftCtx`].
//! * `adynamicequalizer` is the two-instantiation template (float and
//!   double): the state-variable detection filter, the per-channel
//!   monotonic peak queue, the adaptive threshold estimator and the target
//!   biquad are ported with `ftype` = `f32`/`f64` exactly like the C
//!   macro expansions. All `f64`-only context fields (coefficients,
//!   thresholds, attack/release coefficients) stay `f64`.
//! * `adrc` is the RDFT dynamic range controller: energy/envelope/target
//!   gain per bin, the transfer expression via
//!   [`rustmpeg_util::eval::AVExpr`], channel-layout based bypass, and the
//!   scaled forward RDFT (`scale = 1/fft_size`) followed by an unscaled
//!   inverse. The scaled RDFT is a local copy of the tx formulas with the
//!   `av_tx_init` scale folded into the `fact[]` table exactly like C.
//! * Runtime `process_command` updates, slice threading, timeline handling
//!   and `ctx->is_disabled` pass-through are not modelled by this crate's
//!   filter API: options apply at configure time.
//!
//! # Skipped template paths
//!
//! * `af_adynamicequalizer.c`: `adynamicequalizer_template.c` is
//!   instantiated for `DEPTH 32` and `DEPTH 64`; both are ported inline.
//! * `af_channelmap.c`, `af_afreqshift.c`, `af_superequalizer.c`,
//!   `af_adrc.c`: no `*_template.c` and no per-architecture DSP file.
//! * All five: `query_formats` negotiation (advertised as pad lists), the
//!   `activate`/`ff_inlink_consume_*` scheduling (modelled by the internal
//!   FIFOs documented above), `process_command` plumbing and
//!   `AVFILTER_FLAG_SUPPORT_TIMELINE_*` / `ctx->is_disabled` handling.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::wildcard_imports,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::explicit_iter_loop,
    clippy::must_use_candidate,
    clippy::suboptimal_flops,
    clippy::comparison_chain,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::missing_panics_doc,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::eq_op,
    clippy::excessive_precision,
    clippy::semicolon_if_nothing_returned,
    clippy::redundant_clone,
    clippy::large_stack_arrays,
    clippy::neg_multiply,
    clippy::assign_op_pattern,
    clippy::manual_midpoint,
    clippy::unnecessary_literal_bound,
    clippy::manual_clamp,
    clippy::if_same_then_else
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P,
    AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_U8P, av_get_bytes_per_sample, av_sample_fmt_is_planar,
};
use rustmpeg_util::{
    AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC, AVChannelLayout, AVFrame, AVRational,
    av_channel_from_string,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

// ------------------------------------------------------------------ args
//
// Filter argument syntax: `key=value` pairs separated by ':' plus the
// positional shorthand of `ff_filter_opt_parse` (walks the AVOption table by
// unique offset).

/// Split a filter argument string on ':' outside quotes (graphparser-style).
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

/// `key=value`, split on the first '=' outside quotes.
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

/// `AV_OPT_TYPE_INT` value parsing: `opt.c` range-checks the parsed double
/// and then stores `llrint(value)`.
fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_DOUBLE`: range-check and store the double.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `AV_OPT_TYPE_FLOAT`: range-check the double and store it narrowed.
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    Ok(parse_double_opt(s, min, max)? as f32)
}

/// Named unit constant first, then the plain integer form.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:ff_filter_opt_parse`.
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

fn bps_of(fmt: i32) -> usize {
    av_get_bytes_per_sample(fmt).max(0) as usize
}

fn fmt_planar(fmt: i32) -> bool {
    av_sample_fmt_is_planar(fmt)
}

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 {
        f.channels as usize
    } else if f.ch_layout.nb_channels > 0 {
        f.ch_layout.nb_channels as usize
    } else if link.channels > 0 {
        link.channels as usize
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

/// `AVChannelLayout` of a link (native mask when known, UNSPEC otherwise).
fn link_layout(link: &Link, channels: usize) -> AVChannelLayout {
    if link.channel_layout != 0 {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: channels as i32,
            mask: link.channel_layout,
            map: Vec::new(),
        }
    } else {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: channels as i32,
            mask: 0,
            map: Vec::new(),
        }
    }
}

/// Link/format parameters an audio output frame is allocated with
/// (`ff_get_audio_buffer(outlink, nb_samples)`).
#[derive(Clone, Copy, Debug)]
struct AudioParams {
    format: i32,
    channels: usize,
    channel_layout: u64,
    sample_rate: i32,
    time_base: AVRational,
}

impl AudioParams {
    /// Allocate a zeroed audio frame of `ns` samples (the local
    /// `ff_get_audio_buffer`: `av_samples_set_silence` after allocation).
    fn alloc(&self, ns: usize) -> AVFrame {
        let bps = bps_of(self.format);
        let mut out = AVFrame::new();
        out.format = self.format;
        out.channels = self.channels as i32;
        out.channel_layout = self.channel_layout;
        out.sample_rate = self.sample_rate;
        out.time_base = self.time_base;
        out.nb_samples = ns as i32;
        if self.channel_layout != 0 {
            out.ch_layout = AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels: self.channels as i32,
                mask: self.channel_layout,
                map: Vec::new(),
            };
        }
        if fmt_planar(self.format) {
            for ch in 0..self.channels {
                let buf = vec![0u8; ns * bps];
                if ch < 8 {
                    out.linesize[ch] = buf.len() as i32;
                    out.buf[ch] = Some(rustmpeg_util::AVBuffer::from_bytes(&buf));
                } else {
                    out.extended_buf.push(rustmpeg_util::AVBuffer::from_bytes(&buf));
                    out.extended_data_offset.push(0);
                }
            }
        } else {
            let buf = vec![0u8; ns * self.channels * bps];
            out.linesize[0] = buf.len() as i32;
            out.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&buf));
        }
        out
    }
}

fn read_f32(s: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn write_f32(s: &mut [u8], i: usize, v: f32) {
    s[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn read_f64(s: &[u8], i: usize) -> f64 {
    f64::from_le_bytes([
        s[i * 8],
        s[i * 8 + 1],
        s[i * 8 + 2],
        s[i * 8 + 3],
        s[i * 8 + 4],
        s[i * 8 + 5],
        s[i * 8 + 6],
        s[i * 8 + 7],
    ])
}

fn write_f64(s: &mut [u8], i: usize, v: f64) {
    s[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
}

/// The six planar sample formats of `ff_planar_sample_fmts()`.
fn planar_sample_fmts() -> Vec<i32> {
    vec![
        AV_SAMPLE_FMT_U8P,
        AV_SAMPLE_FMT_S16P,
        AV_SAMPLE_FMT_S32P,
        AV_SAMPLE_FMT_S64P,
        AV_SAMPLE_FMT_FLTP,
        AV_SAMPLE_FMT_DBLP,
    ]
}

// ========================================================= adynamicequalizer
//
// libavfilter/af_adynamicequalizer.c + adynamicequalizer_template.c

const ADEQ_DET_UNSET: i32 = 0;
const ADEQ_DET_DISABLED: i32 = 1;
const ADEQ_DET_OFF: i32 = 2;
const ADEQ_DET_ON: i32 = 3;
const ADEQ_DET_ADAPTIVE: i32 = 4;

const ADEQ_LISTEN: i32 = -1;
const ADEQ_CUT_BELOW: i32 = 0;
const ADEQ_CUT_ABOVE: i32 = 1;
const ADEQ_BOOST_BELOW: i32 = 2;
const ADEQ_BOOST_ABOVE: i32 = 3;

/// `M_LOG2_10` (libavutil/mathematics.h).
const M_LOG2_10: f64 = 3.32192809488736234787;

/// The numeric interface of the two template instantiations: every
/// arithmetic operation stays in the template type, exactly like the C
/// `ftype` macro expansion.
trait AdeqFtype:
    Copy
    + PartialEq
    + PartialOrd
    + std::fmt::Debug
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn two() -> Self;
    fn eps() -> Self;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
    fn fsqrt(self) -> Self;
    fn fabs(self) -> Self;
    fn flog2(self) -> Self;
    fn flog10(self) -> Self;
    fn fexp2(self) -> Self;
    fn ftan(self) -> Self;
    fn fmax(self, o: Self) -> Self;
    fn fmin(self, o: Self) -> Self;

    /// `LIN2LOG(x) = 20.0 * FLOG10(x)` - the C literal is double, so the
    /// result is double for both instantiations.
    fn lin2log(self) -> f64 {
        20.0 * self.flog10().to_f64()
    }
    /// `LOG2LIN(x) = FEXP10(x / 20.0)`.
    fn log2lin(self) -> Self {
        Self::from_f64(M_LOG2_10 * (self.to_f64() / 20.0)).fexp2()
    }
    /// `av_clipf`/`av_clipd` = `FFMIN(FFMAX(a, amin), amax)`.
    fn clip(self, amin: Self, amax: Self) -> Self {
        let a = if self > amin { self } else { amin };
        if a > amax { amax } else { a }
    }
    /// `TAN(M_PI * arg)` - the argument is computed in double and narrowed
    /// for the float instantiation.
    fn tan_arg(x: f64) -> Self {
        Self::from_f64(x).ftan()
    }
}

impl AdeqFtype for f32 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn two() -> Self {
        2.0
    }
    fn eps() -> Self {
        1.0 / ((1u32 << 23) as f32)
    }
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn fsqrt(self) -> Self {
        f32::sqrt(self)
    }
    fn fabs(self) -> Self {
        f32::abs(self)
    }
    fn flog2(self) -> Self {
        f32::log2(self)
    }
    fn flog10(self) -> Self {
        f32::log10(self)
    }
    fn fexp2(self) -> Self {
        f32::exp2(self)
    }
    fn ftan(self) -> Self {
        f32::tan(self)
    }
    fn fmax(self, o: Self) -> Self {
        f32::max(self, o)
    }
    fn fmin(self, o: Self) -> Self {
        f32::min(self, o)
    }
}

impl AdeqFtype for f64 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn two() -> Self {
        2.0
    }
    fn eps() -> Self {
        1.0 / ((1i64 << 53) as f64)
    }
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn fsqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn fabs(self) -> Self {
        f64::abs(self)
    }
    fn flog2(self) -> Self {
        f64::log2(self)
    }
    fn flog10(self) -> Self {
        f64::log10(self)
    }
    fn fexp2(self) -> Self {
        f64::exp2(self)
    }
    fn ftan(self) -> Self {
        f64::tan(self)
    }
    fn fmax(self, o: Self) -> Self {
        f64::max(self, o)
    }
    fn fmin(self, o: Self) -> Self {
        f64::min(self, o)
    }
}

/// `get_svf()` - state variable filter.
fn adeq_get_svf<T: AdeqFtype>(input: T, m: &[T; 3], a: &[T; 3], b: &mut [T; 2]) -> T {
    let v0 = input;
    let v3 = v0 - b[1];
    let v1 = a[0] * b[0] + a[1] * v3;
    let v2 = b[1] + a[1] * b[0] + a[2] * v3;
    b[0] = T::two() * v1 - b[0];
    b[1] = T::two() * v2 - b[1];
    m[0] * v0 + m[1] * v1 + m[2] * v2
}

/// `get_coef()` (double, outside the template).
fn adeq_get_coef(x: f64, sr: f64) -> f64 {
    1.0 - (-1.0 / (0.001 * x * sr)).exp()
}

/// Per-channel template state (`ChannelContext`).
struct AdeqChannel<T> {
    fa: [T; 3],
    fm: [T; 3],
    dstate: [T; 2],
    fstate: [T; 2],
    tstate: [T; 2],
    lin_gain: T,
    detect: T,
    threshold_log: T,
    new_threshold_log: T,
    log_sum: T,
    sum: T,
    queue: Vec<T>,
    dqueue: Vec<T>,
    position: usize,
    size: usize,
    front: usize,
    back: usize,
    detection: i32,
    init: i32,
}

impl<T: AdeqFtype> AdeqChannel<T> {
    fn new(queue_len: usize) -> Self {
        Self {
            fa: [T::zero(); 3],
            fm: [T::zero(); 3],
            dstate: [T::zero(); 2],
            fstate: [T::zero(); 2],
            tstate: [T::zero(); 2],
            lin_gain: T::zero(),
            detect: T::zero(),
            threshold_log: T::zero(),
            new_threshold_log: T::zero(),
            log_sum: T::zero(),
            sum: T::zero(),
            queue: vec![T::zero(); queue_len.max(1)],
            dqueue: vec![T::zero(); queue_len.max(1)],
            position: 0,
            size: 0,
            front: 0,
            back: 0,
            detection: ADEQ_DET_UNSET,
            init: 0,
        }
    }
}

/// `PEAKS(ZERO, >, x, px)` - monotonic peak queue maintenance.
fn adeq_peaks<T: AdeqFtype>(
    ss: &mut [T],
    sample: T,
    psample: T,
    empty: &mut bool,
    front: &mut usize,
    back: &mut usize,
    n: usize,
) {
    let zero = T::zero();
    if !*empty && psample == ss[*front] {
        ss[*front] = zero;
        if *back != *front {
            *front = if *front == 0 { n - 1 } else { *front - 1 };
        }
        *empty = *front == *back;
    }
    if !*empty && sample > ss[*front] {
        loop {
            ss[*front] = zero;
            if *back == *front {
                *empty = true;
                break;
            }
            *front = if *front == 0 { n - 1 } else { *front - 1 };
        }
    }
    while !*empty && sample > ss[*back] {
        ss[*back] = zero;
        if *back == *front {
            *empty = true;
            break;
        }
        *back += 1;
        if *back >= n {
            *back = 0;
        }
    }
    if !*empty {
        *back = if *back == 0 { n - 1 } else { *back - 1 };
    }
}

/// `queue_sample()`.
fn adeq_queue_sample<T: AdeqFtype>(cc: &mut AdeqChannel<T>, x: T, nb_samples: usize) {
    let n_queue = nb_samples.max(1);
    let px = cc.queue[cc.position];
    cc.sum = cc.sum + x;
    cc.log_sum = cc.log_sum + x.flog2();
    if cc.size >= n_queue {
        cc.sum = cc.sum - px;
        cc.log_sum = cc.log_sum - px.flog2();
    }
    cc.queue[cc.position] = x;
    cc.position += 1;
    if cc.position >= n_queue {
        cc.position = 0;
    }
    if cc.size < n_queue {
        cc.size += 1;
    }
    let n = cc.size.max(1);
    let mut empty = cc.front == cc.back && cc.dqueue[cc.front] == T::zero();
    adeq_peaks(
        &mut cc.dqueue,
        x,
        px,
        &mut empty,
        &mut cc.front,
        &mut cc.back,
        n,
    );
    cc.dqueue[cc.back] = x;
}

/// `get_peak()`.
fn adeq_get_peak<T: AdeqFtype>(cc: &mut AdeqChannel<T>, score: &mut T) -> T {
    let size = T::from_f64(cc.size.max(1) as f64);
    let s = (cc.log_sum / size).fexp2() / (cc.sum / size);
    *score = T::from_f64(s.lin2log());
    cc.dqueue[cc.front]
}

/// The template context (`s->da`, `s->dm` and the per-channel array).
struct AdeqInner<T: AdeqFtype> {
    da: [T; 3],
    dm: [T; 3],
    chans: Vec<AdeqChannel<T>>,
}

enum AdeqState {
    F32(AdeqInner<f32>),
    F64(AdeqInner<f64>),
}

/// Parsed AVOptions of `adynamicequalizer`.
#[derive(Clone)]
pub struct AdeqOpts {
    pub threshold: f64,
    pub dfrequency: f64,
    pub dqfactor: f64,
    pub tfrequency: f64,
    pub tqfactor: f64,
    pub attack: f64,
    pub release: f64,
    pub ratio: f64,
    pub makeup: f64,
    pub range: f64,
    pub mode: i32,
    pub detection: i32,
    pub tftype: i32,
    pub dftype: i32,
    pub precision: i32,
}

/// `af_adynamicequalizer.c` - dynamic equalization of input audio.
pub struct AudioDynamicEqualizerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub opts: AdeqOpts,
    /// context-level double state shared by the template
    threshold_log: f64,
    dattack_coef: f64,
    drelease_coef: f64,
    gattack_coef: f64,
    grelease_coef: f64,
    state: Option<AdeqState>,
    channels: usize,
    format: i32,
    sample_rate: i32,
    channel_layout: u64,
    time_base: AVRational,
}

fn adeq_filter_prepare<T: AdeqFtype>(o: &AdeqOpts, inner: &mut AdeqInner<T>, sr: T) -> (f64, [f64; 4]) {
    let dfrequency = T::from_f64(o.dfrequency).fmin(sr * T::from_f64(0.5));
    let dg = T::tan_arg(std::f64::consts::PI * dfrequency.to_f64() / sr.to_f64());
    let dqfactor = T::from_f64(o.dqfactor);
    let dftype = o.dftype;

    let threshold_log = T::from_f64(o.threshold).lin2log();
    let dattack_coef = adeq_get_coef(o.attack, sr.to_f64());
    let drelease_coef = adeq_get_coef(o.release, sr.to_f64());
    let gattack_coef = dattack_coef * 0.25;
    let grelease_coef = drelease_coef * 0.25;

    let mut da = inner.da;
    let mut dm = inner.dm;
    match dftype {
        0 => {
            let k = T::one() / dqfactor;
            da[0] = T::one() / (T::one() + dg * (dg + k));
            da[1] = dg * da[0];
            da[2] = dg * da[1];
            dm[0] = T::zero();
            dm[1] = k;
            dm[2] = T::zero();
        }
        1 => {
            let k = T::one() / dqfactor;
            da[0] = T::one() / (T::one() + dg * (dg + k));
            da[1] = dg * da[0];
            da[2] = dg * da[1];
            dm[0] = T::zero();
            dm[1] = T::zero();
            dm[2] = T::one();
        }
        2 => {
            let k = T::one() / dqfactor;
            da[0] = T::one() / (T::one() + dg * (dg + k));
            da[1] = dg * da[0];
            da[2] = dg * da[1];
            dm[0] = T::zero();
            dm[1] = -k;
            dm[2] = -T::one();
        }
        _ => {
            let k = T::one() / dqfactor;
            da[0] = T::one() / (T::one() + dg * (dg + k));
            da[1] = dg * da[0];
            da[2] = dg * da[1];
            dm[0] = T::one();
            dm[1] = -k;
            dm[2] = -T::two();
        }
    }
    inner.da = da;
    inner.dm = dm;
    (
        threshold_log,
        [dattack_coef, drelease_coef, gattack_coef, grelease_coef],
    )
}

fn adeq_filter_channels<T: AdeqFtype>(
    o: &AdeqOpts,
    ctx_threshold_log: f64,
    coefs: [f64; 4],
    inner: &mut AdeqInner<T>,
    in_frame: &AVFrame,
    out: &mut AVFrame,
) {
    let sr = T::from_f64(f64::from(in_frame.sample_rate));
    let isample_rate = in_frame.sample_rate.max(1) as usize;
    let makeup = T::from_f64(o.makeup);
    let ratio = T::from_f64(o.ratio);
    let range = T::from_f64(o.range);
    let tfrequency = T::from_f64(o.tfrequency).fmin(sr * T::from_f64(0.5));
    let mode = o.mode;
    let power = if mode == ADEQ_CUT_BELOW || mode == ADEQ_CUT_ABOVE {
        -T::one()
    } else {
        T::one()
    };
    let grelease = T::from_f64(coefs[3]);
    let gattack = T::from_f64(coefs[2]);
    let drelease = T::from_f64(coefs[1]);
    let dattack = T::from_f64(coefs[0]);
    let tqfactor = T::from_f64(o.tqfactor);
    let itqfactor = T::one() / tqfactor;
    let fg = T::tan_arg(std::f64::consts::PI * tfrequency.to_f64() / sr.to_f64());
    let detection = o.detection;
    let tftype = o.tftype;
    let da = inner.da;
    let dm = inner.dm;
    let ns_in = in_frame.nb_samples.max(0) as usize;
    let ns_out = out.nb_samples.max(0) as usize;

    if detection == ADEQ_DET_ON {
        for (ch, cc) in inner.chans.iter_mut().enumerate() {
            let mut new_threshold = T::zero();
            if cc.detection != detection {
                cc.detection = detection;
                cc.new_threshold_log = T::from_f64(T::eps().lin2log());
            }
            for n in 0..ns_in {
                let x = T::from_f64(read_sample_norm(in_frame, ch, n));
                let detect = adeq_get_svf(x, &dm, &da, &mut cc.tstate).fabs();
                new_threshold = new_threshold.fmax(detect);
            }
            cc.new_threshold_log = cc
                .new_threshold_log
                .fmax(T::from_f64(new_threshold.lin2log()));
        }
    } else if detection == ADEQ_DET_ADAPTIVE {
        for (ch, cc) in inner.chans.iter_mut().enumerate() {
            let mut score = T::zero();
            for n in 0..ns_in {
                let x = T::from_f64(read_sample_norm(in_frame, ch, n));
                let detect = adeq_get_svf(x, &dm, &da, &mut cc.tstate)
                    .fabs()
                    .fmax(T::eps());
                adeq_queue_sample(cc, detect, isample_rate);
            }
            let peak = adeq_get_peak(cc, &mut score);
            if score.to_f64() >= -3.5 {
                cc.threshold_log = T::from_f64(peak.lin2log());
            } else if cc.detection == ADEQ_DET_UNSET {
                cc.threshold_log = T::from_f64(ctx_threshold_log);
            }
            cc.detection = detection;
        }
    } else if detection == ADEQ_DET_DISABLED {
        for cc in inner.chans.iter_mut() {
            cc.threshold_log = T::from_f64(ctx_threshold_log);
            cc.detection = detection;
        }
    } else if detection == ADEQ_DET_OFF {
        for cc in inner.chans.iter_mut() {
            if cc.detection == ADEQ_DET_ON {
                cc.threshold_log = cc.new_threshold_log;
            } else if cc.detection == ADEQ_DET_UNSET {
                cc.threshold_log = T::from_f64(ctx_threshold_log);
            }
            cc.detection = detection;
        }
    }

    for ch in 0..inner.chans.len() {
        let cc = &mut inner.chans[ch];
        let threshold_log = cc.threshold_log;
        let mut fa = cc.fa;
        let mut fm = cc.fm;
        let mut detect = cc.detect;
        let mut lin_gain = cc.lin_gain;
        let mut init = cc.init;

        for n in 0..ns_out {
            let x = T::from_f64(read_sample_norm(in_frame, ch, n));
            let mut new_lin_gain = T::one();
            let listen = adeq_get_svf(x, &dm, &da, &mut cc.dstate);
            if mode > ADEQ_LISTEN {
                let new_detect = listen.fabs();
                let f = if new_detect > detect {
                    dattack
                } else if new_detect <= detect {
                    drelease
                } else {
                    T::zero()
                };
                detect = f * new_detect + (T::one() - f) * detect;
            }
            match mode {
                ADEQ_LISTEN => {}
                ADEQ_CUT_BELOW | ADEQ_BOOST_BELOW => {
                    let ld = detect.lin2log();
                    let ld = T::from_f64(ld);
                    if ld < threshold_log {
                        let new_log_gain =
                            (makeup + (threshold_log - ld) * ratio).clip(T::zero(), range) * power;
                        new_lin_gain = new_log_gain.log2lin();
                    }
                }
                ADEQ_CUT_ABOVE | ADEQ_BOOST_ABOVE => {
                    let ld = T::from_f64(detect.lin2log());
                    if ld > threshold_log {
                        let new_log_gain =
                            (makeup + (ld - threshold_log) * ratio).clip(T::zero(), range) * power;
                        new_lin_gain = new_log_gain.log2lin();
                    }
                }
                _ => {}
            }

            let f = if new_lin_gain > lin_gain {
                gattack
            } else if new_lin_gain <= lin_gain {
                grelease
            } else {
                T::zero()
            };
            new_lin_gain = f * new_lin_gain + (T::one() - f) * lin_gain;

            if lin_gain != new_lin_gain || init == 0 {
                init = 1;
                lin_gain = new_lin_gain;
                match tftype {
                    0 => {
                        let k = itqfactor / lin_gain;
                        fa[0] = T::one() / (T::one() + fg * (fg + k));
                        fa[1] = fg * fa[0];
                        fa[2] = fg * fa[1];
                        fm[0] = T::one();
                        fm[1] = k * (lin_gain * lin_gain - T::one());
                        fm[2] = T::zero();
                    }
                    1 => {
                        let k = itqfactor;
                        let g = fg / lin_gain.fsqrt();
                        fa[0] = T::one() / (T::one() + g * (g + k));
                        fa[1] = g * fa[0];
                        fa[2] = g * fa[1];
                        fm[0] = T::one();
                        fm[1] = k * (lin_gain - T::one());
                        fm[2] = lin_gain * lin_gain - T::one();
                    }
                    _ => {
                        let k = itqfactor;
                        let g = fg * lin_gain.fsqrt();
                        fa[0] = T::one() / (T::one() + g * (g + k));
                        fa[1] = g * fa[0];
                        fa[2] = g * fa[1];
                        fm[0] = lin_gain * lin_gain;
                        fm[1] = k * (T::one() - lin_gain) * lin_gain;
                        fm[2] = T::one() - lin_gain * lin_gain;
                    }
                }
            }

            let mut v = adeq_get_svf(x, &fm, &fa, &mut cc.fstate);
            if mode == ADEQ_LISTEN {
                v = listen;
            }
            let ofmt = out.format;
            let bytes = out.plane_mut(ch);
            match ofmt {
                AV_SAMPLE_FMT_FLTP => {
                    write_f32(bytes, n, v.to_f64() as f32);
                }
                AV_SAMPLE_FMT_DBLP => {
                    write_f64(bytes, n, v.to_f64());
                }
                _ => {}
            }
        }
        cc.fa = fa;
        cc.fm = fm;
        cc.detect = detect;
        cc.lin_gain = lin_gain;
        cc.init = 1;
    }
}

/// Read sample `n` of channel `ch` of a planar frame as an f64 (the template
/// reads the sample through its `ftype *` pointer, so the caller narrows
/// when needed).
fn read_sample_norm(frame: &AVFrame, ch: usize, n: usize) -> f64 {
    match frame.format {
        AV_SAMPLE_FMT_FLTP => f64::from(read_f32(frame.plane(ch), n)),
        AV_SAMPLE_FMT_DBLP => read_f64(frame.plane(ch), n),
        _ => 0.0,
    }
}

impl AudioDynamicEqualizerFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut o = AdeqOpts {
            threshold: 0.0,
            dfrequency: 1000.0,
            dqfactor: 1.0,
            tfrequency: 1000.0,
            tqfactor: 1.0,
            attack: 20.0,
            release: 200.0,
            ratio: 1.0,
            makeup: 0.0,
            range: 50.0,
            mode: 0,
            detection: ADEQ_DET_OFF,
            tftype: 0,
            dftype: 0,
            precision: 0,
        };
        walk_opts(
            args,
            &[
                "threshold",
                "dfrequency",
                "dqfactor",
                "tfrequency",
                "tqfactor",
                "attack",
                "release",
                "ratio",
                "makeup",
                "range",
                "mode",
                "dftype",
                "tftype",
                "auto",
                "precision",
            ],
            |k, v| {
                match k {
                    "threshold" => o.threshold = parse_double_opt(v, 0.0, 100.0)?,
                    "dfrequency" => o.dfrequency = parse_double_opt(v, 2.0, 1_000_000.0)?,
                    "dqfactor" => o.dqfactor = parse_double_opt(v, 0.001, 1000.0)?,
                    "tfrequency" => o.tfrequency = parse_double_opt(v, 2.0, 1_000_000.0)?,
                    "tqfactor" => o.tqfactor = parse_double_opt(v, 0.001, 1000.0)?,
                    "attack" => o.attack = parse_double_opt(v, 0.01, 2000.0)?,
                    "release" => o.release = parse_double_opt(v, 0.01, 2000.0)?,
                    "ratio" => o.ratio = parse_double_opt(v, 0.0, 30.0)?,
                    "makeup" => o.makeup = parse_double_opt(v, 0.0, 1000.0)?,
                    "range" => o.range = parse_double_opt(v, 1.0, 2000.0)?,
                    "mode" => {
                        o.mode = parse_int_named(
                            v,
                            &[
                                ("listen", -1),
                                ("cutbelow", 0),
                                ("cutabove", 1),
                                ("boostbelow", 2),
                                ("boostabove", 3),
                            ],
                            -1.0,
                            4.0,
                        )? as i32
                    }
                    "dftype" => {
                        o.dftype = parse_int_named(
                            v,
                            &[("bandpass", 0), ("lowpass", 1), ("highpass", 2), ("peak", 3)],
                            0.0,
                            3.0,
                        )? as i32
                    }
                    "tftype" => {
                        o.tftype = parse_int_named(
                            v,
                            &[("bell", 0), ("lowshelf", 1), ("highshelf", 2)],
                            0.0,
                            2.0,
                        )? as i32
                    }
                    "auto" => {
                        o.detection = parse_int_named(
                            v,
                            &[
                                ("disabled", ADEQ_DET_DISABLED as i64),
                                ("off", ADEQ_DET_OFF as i64),
                                ("on", ADEQ_DET_ON as i64),
                                ("adaptive", ADEQ_DET_ADAPTIVE as i64),
                            ],
                            ADEQ_DET_DISABLED as f64,
                            (ADEQ_DET_ADAPTIVE) as f64,
                        )? as i32
                    }
                    "precision" => {
                        o.precision = parse_int_named(
                            v,
                            &[("auto", 0), ("float", 1), ("double", 2)],
                            0.0,
                            2.0,
                        )? as i32
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;

        let fmts: Vec<i32> = match o.precision {
            1 => vec![AV_SAMPLE_FMT_FLTP],
            2 => vec![AV_SAMPLE_FMT_DBLP],
            _ => vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
        };
        let mut in_pads = vec![FilterPad::with_formats("default", MEDIA_AUDIO, &fmts)];
        in_pads[0].channel_counts = (1..=64).collect();
        let mut out_pads = vec![FilterPad::new("default", MEDIA_AUDIO)];
        out_pads[0].formats = fmts;
        out_pads[0].channel_counts = (1..=64).collect();

        Ok(Box::new(Self {
            in_pads,
            out_pads,
            opts: o,
            threshold_log: 0.0,
            dattack_coef: 0.0,
            drelease_coef: 0.0,
            gattack_coef: 0.0,
            grelease_coef: 0.0,
            state: None,
            channels: 0,
            format: -1,
            sample_rate: 0,
            channel_layout: 0,
            time_base: AVRational::new(0, 1),
        }))
    }
}

impl FilterInstance for AudioDynamicEqualizerFilter {
    fn name(&self) -> &str {
        "adynamicequalizer"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        let fmt = link.format;
        let ok = match self.opts.precision {
            1 => fmt == AV_SAMPLE_FMT_FLTP,
            2 => fmt == AV_SAMPLE_FMT_DBLP,
            _ => fmt == AV_SAMPLE_FMT_FLTP || fmt == AV_SAMPLE_FMT_DBLP,
        };
        if !ok {
            return Err(EINVAL);
        }
        self.format = fmt;
        self.sample_rate = link.sample_rate;
        self.channels = link.channels.max(1) as usize;
        self.channel_layout = link.channel_layout;
        self.time_base = link.time_base;
        let sr = link.sample_rate;
        match fmt {
            AV_SAMPLE_FMT_FLTP => {
                let mut inner = AdeqInner::<f32> {
                    da: [0.0; 3],
                    dm: [0.0; 3],
                    chans: (0..self.channels)
                        .map(|_| AdeqChannel::new(sr.max(1) as usize))
                        .collect(),
                };
                let (tl, c) = adeq_filter_prepare(&self.opts, &mut inner, sr as f32);
                self.threshold_log = tl;
                self.dattack_coef = c[0];
                self.drelease_coef = c[1];
                self.gattack_coef = c[2];
                self.grelease_coef = c[3];
                self.state = Some(AdeqState::F32(inner));
            }
            AV_SAMPLE_FMT_DBLP => {
                let mut inner = AdeqInner::<f64> {
                    da: [0.0; 3],
                    dm: [0.0; 3],
                    chans: (0..self.channels)
                        .map(|_| AdeqChannel::new(sr.max(1) as usize))
                        .collect(),
                };
                let (tl, c) = adeq_filter_prepare(&self.opts, &mut inner, f64::from(sr));
                self.threshold_log = tl;
                self.dattack_coef = c[0];
                self.drelease_coef = c[1];
                self.gattack_coef = c[2];
                self.grelease_coef = c[3];
                self.state = Some(AdeqState::F64(inner));
            }
            _ => return Err(EINVAL),
        }
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || frame.format != self.format {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let mut out = AudioParams {
            format: frame.format,
            channels: self.channels,
            channel_layout: frame.channel_layout,
            sample_rate: sample_rate_of(&frame, link),
            time_base: tb_of(&frame, link),
        }
        .alloc(ns);
        out.pts = frame.pts;
        let coefs = [
            self.dattack_coef,
            self.drelease_coef,
            self.gattack_coef,
            self.grelease_coef,
        ];
        match &mut self.state {
            Some(AdeqState::F32(inner)) => {
                adeq_filter_channels(&self.opts, self.threshold_log, coefs, inner, &frame, &mut out);
            }
            Some(AdeqState::F64(inner)) => {
                adeq_filter_channels(&self.opts, self.threshold_log, coefs, inner, &frame, &mut out);
            }
            None => return Err(EINVAL),
        }
        Ok(out)
    }
}


//
// libavfilter/af_superequalizer.c

const SE_NBANDS: usize = 17;
const SE_M: usize = 15;

const SE_BANDS: [f32; SE_NBANDS] = [
    65.406392, 92.498606, 130.81278, 184.99721, 261.62557, 369.99442, 523.25113, 739.9884,
    1046.5023, 1479.9768, 2093.0045, 2959.9536, 4186.0091, 5919.9072, 8372.0181, 11839.814,
    16744.036,
];

#[derive(Clone, Copy, Default)]
struct EqParameter {
    lower: f32,
    upper: f32,
    gain: f32,
}

/// `af_superequalizer.c` - 18-band equalizer.
pub struct SuperEqualizerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub gains: [f32; SE_NBANDS + 1],
    params: [EqParameter; SE_NBANDS + 1],
    fact: [f32; SE_M + 1],
    aa: f32,
    iza: f32,
    irest: Vec<f32>,
    ires: Vec<f32>,
    fsamples: Vec<f32>,
    fsamples_out: Vec<f32>,
    pub winlen: usize,
    pub tabsize: usize,
    rdft: crate::filters48::RdftCtx,
    irdft: crate::filters48::RdftCtx,
    /// Persistent overlap-add state per channel (`s->out`).
    out_state: Vec<Vec<f32>>,
    /// Queued input samples per channel.
    fifo: Vec<Vec<f32>>,
    channels: usize,
    format: i32,
    sample_rate: i32,
    channel_layout: u64,
    time_base: AVRational,
}

fn se_izero(fact: &[f32; SE_M + 1], x: f32) -> f32 {
    let mut ret = 1.0f32;
    for m in 1..=SE_M {
        let t = ((f64::from(x) / 2.0).powf(m as f64) / f64::from(fact[m])) as f32;
        ret += t * t;
    }
    ret
}

fn se_hn_lpf(n: f32, f: f32, fs: f32) -> f32 {
    let t = 1.0f32 / fs;
    let omega = (2.0 * std::f64::consts::PI * f64::from(f)) as f32;
    let x = n * omega * t;
    if x == 0.0 {
        return 2.0 * f * t;
    }
    2.0 * f * t * x.sin() / x
}

fn se_hn_imp(n: i32) -> f32 {
    if n == 0 { 1.0 } else { 0.0 }
}

fn se_hn(n: i32, param: &[EqParameter; SE_NBANDS + 1], fs: f32) -> f32 {
    let nf = n as f32;
    let mut lhn = se_hn_lpf(nf, param[0].upper, fs);
    let mut ret = param[0].gain * lhn;
    let mut i = 1usize;
    while i < SE_NBANDS + 1 && param[i].upper < fs / 2.0 {
        let lhn2 = se_hn_lpf(nf, param[i].upper, fs);
        ret += param[i].gain * (lhn2 - lhn);
        lhn = lhn2;
        i += 1;
    }
    ret += param[i].gain * (se_hn_imp(n) - lhn);
    ret
}

fn se_alpha(a: f32) -> f32 {
    if a <= 21.0 {
        return 0.0;
    }
    if a <= 50.0 {
        let v = (f64::from(a) - 21.0).powf(0.4f32 as f64) * f64::from(0.5842f32)
            + f64::from(0.07886f32 * (a - 21.0));
        return v as f32;
    }
    0.1102f32 * (a - 8.7)
}

fn se_win(fact: &[f32; SE_M + 1], iza: f32, aa: f32, n: f32, nn: usize) -> f32 {
    let den = ((nn - 1) * (nn - 1)) as f32;
    let v = 4.0f32 * n * n / den;
    se_izero(fact, se_alpha(aa) * (1.0 - v).sqrt()) / iza
}

impl SuperEqualizerFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let names: Vec<String> = (1..=SE_NBANDS + 1).map(|i| format!("{i}b")).collect();
        let names_ref: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut gains = [1.0f32; SE_NBANDS + 1];
        walk_opts(args, &names_ref, |k, v| {
            let idx = names
                .iter()
                .position(|n| n == k)
                .ok_or(EINVAL)?;
            gains[idx] = parse_float_opt(v, 0.0, 20.0)?;
            Ok(())
        })?;

        // equ_init(s, 14)
        let tabsize = 1usize << 14;
        let winlen = (1usize << 13) - 1;
        let mut fact = [0.0f32; SE_M + 1];
        for i in 0..=SE_M {
            fact[i] = 1.0;
            for j in 1..=i {
                fact[i] *= j as f32;
            }
        }
        let aa = 96.0f32;
        let iza = se_izero(&fact, se_alpha(aa));

        let mut in_pads = vec![FilterPad::with_formats(
            "default",
            MEDIA_AUDIO,
            &[AV_SAMPLE_FMT_FLTP],
        )];
        in_pads[0].channel_counts = (1..=64).collect();
        let mut out_pads = vec![FilterPad::new("default", MEDIA_AUDIO)];
        out_pads[0].formats = vec![AV_SAMPLE_FMT_FLTP];
        out_pads[0].channel_counts = (1..=64).collect();

        Ok(Box::new(Self {
            in_pads,
            out_pads,
            gains,
            params: [EqParameter::default(); SE_NBANDS + 1],
            fact,
            aa,
            iza,
            irest: vec![0.0; tabsize],
            ires: vec![0.0; tabsize + 2],
            fsamples: vec![0.0; tabsize],
            fsamples_out: vec![0.0; tabsize + 2],
            winlen,
            tabsize,
            rdft: crate::filters48::RdftCtx::new(tabsize, false),
            irdft: crate::filters48::RdftCtx::new(tabsize, true),
            out_state: Vec::new(),
            fifo: Vec::new(),
            channels: 0,
            format: -1,
            sample_rate: 0,
            channel_layout: 0,
            time_base: AVRational::new(0, 1),
        }))
    }

    fn process_param(&mut self, fs: f32) {
        for i in 0..=SE_NBANDS {
            self.params[i].lower = if i == 0 { 0.0 } else { SE_BANDS[i - 1] };
            self.params[i].upper = if i == SE_NBANDS { fs } else { SE_BANDS[i] };
            self.params[i].gain = self.gains[i];
        }
    }

    fn make_fir(&mut self, fs: f32) {
        if fs <= 0.0 {
            return;
        }
        self.process_param(fs);
        for i in 0..self.winlen {
            let n = (i as i32 - self.winlen as i32 / 2) as f32;
            self.irest[i] = se_hn(i as i32 - self.winlen as i32 / 2, &self.params, fs)
                * se_win(&self.fact, self.iza, self.aa, n, self.winlen);
        }
        for i in self.winlen..self.tabsize {
            self.irest[i] = 0.0;
        }
        self.rdft.forward(&self.irest, &mut self.ires);
    }

    /// One block of up to `winlen` samples per channel; returns the produced
    /// samples per channel (`in_nb`).
    fn process_block(&mut self, in_nb: usize) -> Vec<Vec<f32>> {
        let tabsize = self.tabsize;
        let winlen = self.winlen;
        let mut result = Vec::with_capacity(self.channels);
        for ch in 0..self.channels {
            for i in 0..in_nb {
                self.fsamples[i] = self.fifo[ch][i];
            }
            for i in in_nb..tabsize {
                self.fsamples[i] = 0.0;
            }
            self.rdft.forward(&self.fsamples, &mut self.fsamples_out);
            for i in 0..=tabsize / 2 {
                let re = self.ires[i * 2] * self.fsamples_out[i * 2]
                    - self.ires[i * 2 + 1] * self.fsamples_out[i * 2 + 1];
                let im = self.ires[i * 2 + 1] * self.fsamples_out[i * 2]
                    + self.ires[i * 2] * self.fsamples_out[i * 2 + 1];
                self.fsamples_out[i * 2] = re;
                self.fsamples_out[i * 2 + 1] = im;
            }
            self.irdft.inverse(&self.fsamples_out, &mut self.fsamples);
            let dst = &mut self.out_state[ch];
            let scale = tabsize as f32;
            for i in 0..winlen {
                dst[i] += self.fsamples[i] / scale;
            }
            for i in winlen..tabsize {
                dst[i] = self.fsamples[i] / scale;
            }
            let prefix: Vec<f32> = dst[..in_nb].to_vec();
            dst.copy_within(winlen..winlen * 2, 0);
            self.fifo[ch].drain(..in_nb);
            result.push(prefix);
        }
        result
    }
}

impl FilterInstance for SuperEqualizerFilter {
    fn name(&self) -> &str {
        "superequalizer"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        self.channels = link.channels.max(1) as usize;
        self.format = link.format;
        self.sample_rate = link.sample_rate;
        self.channel_layout = link.channel_layout;
        self.time_base = link.time_base;
        self.out_state = vec![vec![0.0; self.tabsize]; self.channels];
        self.fifo = vec![Vec::new(); self.channels];
        self.make_fir(link.sample_rate as f32);
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        for ch in 0..self.channels {
            let plane = frame.plane(ch);
            for i in 0..ns {
                self.fifo[ch].push(read_f32(plane, i));
            }
        }
        let mut out_ch: Vec<Vec<f32>> = vec![Vec::new(); self.channels];
        while self.fifo[0].len() >= self.winlen {
            let blocks = self.process_block(self.winlen);
            for (ch, b) in blocks.into_iter().enumerate() {
                out_ch[ch].extend_from_slice(&b);
            }
        }
        let total = out_ch[0].len();
        if total == 0 {
            return Err(EAGAIN);
        }
        let mut out = AudioParams {
            format: frame.format,
            channels: self.channels,
            channel_layout: frame.channel_layout,
            sample_rate: sample_rate_of(&frame, link),
            time_base: tb_of(&frame, link),
        }
        .alloc(total);
        out.pts = frame.pts;
        for ch in 0..self.channels {
            write_f32_plane(&mut out, ch, &out_ch[ch]);
        }
        Ok(out)
    }
}

/// Flush the buffered tail of a fixed-block filter: the C `activate` path
/// consumes the remaining samples at EOF as one last (short) block.
impl SuperEqualizerFilter {
    pub fn drain(&mut self) -> Vec<AVFrame> {
        if self.fifo.is_empty() || self.fifo[0].is_empty() {
            return Vec::new();
        }
        let in_nb = self.fifo[0].len();
        let blocks = self.process_block(in_nb);
        let mut out = AudioParams {
            format: self.format,
            channels: self.channels,
            channel_layout: self.channel_layout,
            sample_rate: self.sample_rate,
            time_base: self.time_base,
        }
        .alloc(in_nb);
        for (ch, b) in blocks.into_iter().enumerate() {
            write_f32_plane(&mut out, ch, &b);
        }
        vec![out]
    }
}

// ======================================================= afreqshift / aphaseshift
//
// libavfilter/af_afreqshift.c - both filter classes share the code.

const MAX_NB_COEFFS: usize = 16;

/// `af_afreqshift.c` - frequency shifter (`afreqshift`) and phase shifter
/// (`aphaseshift`).
pub struct FreqShiftFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub shift: f64,
    pub level: f64,
    pub nb_coeffs: i32,
    old_nb_coeffs: i32,
    pub cd: [f64; MAX_NB_COEFFS * 2],
    pub cf: [f32; MAX_NB_COEFFS * 2],
    in_samples: i64,
    /// per channel allpass state: i1, o1, i2, o2
    state: Vec<[Vec<f64>; 4]>,
    state_f: Vec<[Vec<f32>; 4]>,
    phase_shift: bool,
    format: i32,
}

fn compute_transition_param(transition: f64) -> (f64, f64) {
    let mut k = ((1. - transition * 2.) * std::f64::consts::PI / 4.).tan();
    k *= k;
    let kksqrt = (1. - k * k).powf(0.25);
    let e = 0.5 * (1. - kksqrt) / (1. + kksqrt);
    let e2 = e * e;
    let e4 = e2 * e2;
    let q = e * (1. + e4 * (2. + e4 * (15. + 150. * e4)));
    (k, q)
}

fn ipowp(x: f64, n: i64) -> f64 {
    let mut z = 1.;
    let mut n = n;
    let mut x = x;
    while n != 0 {
        if n & 1 != 0 {
            z *= x;
        }
        n >>= 1;
        x *= x;
    }
    z
}

fn compute_acc_num(q: f64, order: i32, c: i32) -> f64 {
    let mut i: i64 = 0;
    let mut j: i32 = 1;
    let mut acc = 0.;
    loop {
        let mut q_ii1 = ipowp(q, i * (i + 1));
        q_ii1 *= (((i * 2 + 1) as f64) * f64::from(c) * std::f64::consts::PI / f64::from(order))
            .sin()
            * f64::from(j);
        acc += q_ii1;
        j = -j;
        i += 1;
        if q_ii1.abs() <= 1e-100 {
            break;
        }
    }
    acc
}

fn compute_acc_den(q: f64, order: i32, c: i32) -> f64 {
    let mut i: i64 = 1;
    let mut j: i32 = -1;
    let mut acc = 0.;
    loop {
        let mut q_i2 = ipowp(q, i * i);
        q_i2 *= (((i * 2) as f64) * f64::from(c) * std::f64::consts::PI / f64::from(order)).cos()
            * f64::from(j);
        acc += q_i2;
        j = -j;
        i += 1;
        if q_i2.abs() <= 1e-100 {
            break;
        }
    }
    acc
}

fn compute_coef(index: i32, k: f64, q: f64, order: i32) -> f64 {
    let c = index + 1;
    let num = compute_acc_num(q, order, c) * q.powf(0.25);
    let den = compute_acc_den(q, order, c) + 0.5;
    let ww = num / den;
    let wwsq = ww * ww;
    let x = (((1. - wwsq * k) * (1. - wwsq / k)).sqrt()) / (1. + wwsq);
    (1. - x) / (1. + x)
}

fn compute_coefs(
    coef_arrd: &mut [f64; MAX_NB_COEFFS * 2],
    coef_arrf: &mut [f32; MAX_NB_COEFFS * 2],
    nbr_coefs: usize,
    transition: f64,
) {
    let order = nbr_coefs as i32 * 2 + 1;
    let (k, q) = compute_transition_param(transition);
    for n in 0..nbr_coefs {
        let idx = (n / 2) + (n & 1) * nbr_coefs / 2;
        coef_arrd[idx] = compute_coef(n as i32, k, q, order);
        coef_arrf[idx] = coef_arrd[idx] as f32;
    }
}

impl FreqShiftFilter {
    fn parse_common(args: &str, phase_shift: bool) -> Result<Box<Self>, i32> {
        let mut shift = 0.0f64;
        let mut level = 1.0f64;
        let mut nb_coeffs = 8i32;
        let shift_max = if phase_shift {
            1.0
        } else {
            f64::from(i32::MAX)
        };
        let shift_min = if phase_shift {
            -1.0
        } else {
            -f64::from(i32::MAX)
        };
        walk_opts(args, &["shift", "level", "order"], |k, v| {
            match k {
                "shift" => shift = parse_double_opt(v, shift_min, shift_max)?,
                "level" => level = parse_double_opt(v, 0.0, 1.0)?,
                "order" => nb_coeffs = parse_int_opt(v, 1.0, MAX_NB_COEFFS as f64)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let mut in_pads = vec![FilterPad::with_formats(
            "default",
            MEDIA_AUDIO,
            &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
        )];
        in_pads[0].channel_counts = (1..=64).collect();
        let mut out_pads = vec![FilterPad::new("default", MEDIA_AUDIO)];
        out_pads[0].formats = vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP];
        out_pads[0].channel_counts = (1..=64).collect();
        Ok(Box::new(Self {
            in_pads,
            out_pads,
            shift,
            level,
            nb_coeffs,
            old_nb_coeffs: -1,
            cd: [0.0; MAX_NB_COEFFS * 2],
            cf: [0.0; MAX_NB_COEFFS * 2],
            in_samples: 0,
            state: Vec::new(),
            state_f: Vec::new(),
            phase_shift,
            format: -1,
        }))
    }

    pub fn parse_afreqshift(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_common(args, false)
    }

    pub fn parse_aphaseshift(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_common(args, true)
    }

    fn compute_if_needed(&mut self, sample_rate: i32) {
        if self.old_nb_coeffs != self.nb_coeffs {
            let n = self.nb_coeffs as usize * 2;
            compute_coefs(
                &mut self.cd,
                &mut self.cf,
                n,
                2. * 20. / f64::from(sample_rate),
            );
        }
        self.old_nb_coeffs = self.nb_coeffs;
    }
}

impl FilterInstance for FreqShiftFilter {
    fn name(&self) -> &str {
        if self.phase_shift {
            "aphaseshift"
        } else {
            "afreqshift"
        }
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO
            || (link.format != AV_SAMPLE_FMT_FLTP && link.format != AV_SAMPLE_FMT_DBLP)
        {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.compute_if_needed(link.sample_rate);
        let ch = link.channels.max(1) as usize;
        let n = MAX_NB_COEFFS * 2;
        self.state = vec![[vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]]; ch];
        self.state_f = vec![[vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]]; ch];
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO
            || (frame.format != AV_SAMPLE_FMT_FLTP && frame.format != AV_SAMPLE_FMT_DBLP)
        {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        let ns = frame.nb_samples.max(0) as usize;
        let flt = frame.format == AV_SAMPLE_FMT_FLTP;
        let mut out = AudioParams {
            format: frame.format,
            channels,
            channel_layout: frame.channel_layout,
            sample_rate: sample_rate_of(&frame, link),
            time_base: tb_of(&frame, link),
        }
        .alloc(ns);
        out.pts = frame.pts;
        let sr = f64::from(sample_rate_of(&frame, link));
        let nb = self.nb_coeffs as usize;

        for ch in 0..channels {
            if flt {
                let src = frame.plane(ch).to_vec();
                let st = &mut self.state_f[ch];
                let c = self.cf;
                let level = self.level as f32;
                let (cos_theta, sin_theta) = if self.phase_shift {
                    let shift = (self.shift * std::f64::consts::PI) as f32;
                    ((f64::from(shift)).cos() as f32, (f64::from(shift)).sin() as f32)
                } else {
                    (0.0f32, 0.0f32)
                };
                let mut dst = vec![0.0f32; ns];
                for n in 0..ns {
                    let mut xn1 = read_f32(&src, n);
                    let mut xn2 = xn1;
                    let mut ii = 0.0f32;
                    for j in 0..nb {
                        ii = c[j] * (xn1 + st[3][j]) - st[2][j];
                        st[2][j] = st[0][j];
                        st[0][j] = xn1;
                        st[3][j] = st[1][j];
                        st[1][j] = ii;
                        xn1 = ii;
                    }
                    for j in nb..nb * 2 {
                        let q = c[j] * (xn2 + st[3][j]) - st[2][j];
                        st[2][j] = st[0][j];
                        st[0][j] = xn2;
                        st[3][j] = st[1][j];
                        st[1][j] = q;
                        xn2 = q;
                    }
                    let q = st[3][nb * 2 - 1];
                    let (ct, s_t) = if self.phase_shift {
                        (cos_theta, sin_theta)
                    } else {
                        let ts = (1.0f64 / sr) as f32;
                        let th = (2.0
                            * std::f64::consts::PI
                            * f64::from(
                                (self.shift as f32 * ((self.in_samples + n as i64) as f32) * ts)
                                    % 1.0f32,
                            )) as f32;
                        (th.cos(), th.sin())
                    };
                    dst[n] = (ii * ct - q * s_t) * level;
                }
                write_f32_plane(&mut out, ch, &dst);
            } else {
                let src = frame.plane(ch).to_vec();
                let st = &mut self.state[ch];
                let c = self.cd;
                let level = self.level;
                let (cos_theta, sin_theta) = if self.phase_shift {
                    let shift = self.shift * std::f64::consts::PI;
                    (shift.cos(), shift.sin())
                } else {
                    (0.0f64, 0.0f64)
                };
                let mut dst = vec![0.0f64; ns];
                for n in 0..ns {
                    let mut xn1 = read_f64(&src, n);
                    let mut xn2 = xn1;
                    let mut ii = 0.0f64;
                    for j in 0..nb {
                        ii = c[j] * (xn1 + st[3][j]) - st[2][j];
                        st[2][j] = st[0][j];
                        st[0][j] = xn1;
                        st[3][j] = st[1][j];
                        st[1][j] = ii;
                        xn1 = ii;
                    }
                    for j in nb..nb * 2 {
                        let q = c[j] * (xn2 + st[3][j]) - st[2][j];
                        st[2][j] = st[0][j];
                        st[0][j] = xn2;
                        st[3][j] = st[1][j];
                        st[1][j] = q;
                        xn2 = q;
                    }
                    let q = st[3][nb * 2 - 1];
                    let (ct, s_t) = if self.phase_shift {
                        (cos_theta, sin_theta)
                    } else {
                        let ts = 1.0 / sr;
                        let th = 2.0
                            * std::f64::consts::PI
                            * ((self.shift * ((self.in_samples + n as i64) as f64) * ts) % 1.0);
                        (th.cos(), th.sin())
                    };
                    dst[n] = (ii * ct - q * s_t) * level;
                }
                write_f64_plane(&mut out, ch, &dst);
            }
        }
        self.in_samples += ns as i64;
        Ok(out)
    }
}

fn write_f32_plane(out: &mut AVFrame, ch: usize, data: &[f32]) {
    let bytes = out.plane_mut(ch);
    for (i, v) in data.iter().enumerate() {
        write_f32(bytes, i, *v);
    }
}

fn write_f64_plane(out: &mut AVFrame, ch: usize, data: &[f64]) {
    let bytes = out.plane_mut(ch);
    for (i, v) in data.iter().enumerate() {
        write_f64(bytes, i, *v);
    }
}

//
// libavfilter/af_channelmap.c

const MAX_CHANNELS: usize = 64;

#[derive(Clone, Copy, Debug)]
struct ChannelMap {
    in_channel: i32,
    out_channel: i32,
    in_channel_idx: i32,
    out_channel_idx: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MappingMode {
    None,
    OneInt,
    OneStr,
    PairIntInt,
    PairIntStr,
    PairStrInt,
    PairStrStr,
}

/// `af_channelmap.c` - remap audio channels.
pub struct ChannelMapFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub mapping_str: Option<String>,
    pub output_layout: AVChannelLayout,
    map: Vec<ChannelMap>,
    pub nch: usize,
    mode: MappingMode,
    /// Resolved input plane index per output channel (config_input).
    source_planes: Vec<usize>,
}

/// C `strtol`-ish integer field: optional sign + decimal digits, and the
/// whole token must be consumed (`sscanf("%d%n")` with `n == len`).
fn parse_channel_idx(tok: &str) -> Option<i32> {
    let t = tok.trim_start();
    let b = t.as_bytes();
    let mut i = 0usize;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if start == i || i != b.len() {
        return None;
    }
    let v: i64 = t.parse().ok()?;
    if !(0..=i64::from(i32::MAX)).contains(&v) {
        return None;
    }
    Some(v as i32)
}

impl ChannelMapFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut mapping_str: Option<String> = None;
        let mut output_layout = AVChannelLayout::default();
        walk_opts(args, &["map", "channel_layout"], |k, v| {
            match k {
                "map" => mapping_str = Some(v.to_string()),
                "channel_layout" => output_layout = AVChannelLayout::from_string(&v)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;

        let mapping = mapping_str.clone();
        let mode = match &mapping {
            None => MappingMode::None,
            Some(m) => {
                let first_digit = m
                    .chars()
                    .next()
                    .map(|c| c.is_ascii_digit())
                    .unwrap_or(false);
                match m.find('-') {
                    None => {
                        if first_digit {
                            MappingMode::OneInt
                        } else {
                            MappingMode::OneStr
                        }
                    }
                    Some(d) => {
                        let after = m.as_bytes().get(d + 1).copied().unwrap_or(0);
                        let after_digit = after.is_ascii_digit();
                        match (first_digit, after_digit) {
                            (true, true) => MappingMode::PairIntInt,
                            (true, false) => MappingMode::PairIntStr,
                            (false, true) => MappingMode::PairStrInt,
                            (false, false) => MappingMode::PairStrStr,
                        }
                    }
                }
            }
        };

        // map_entries: 1 + non-empty '|'-separated tails.
        let mut map_entries = 0usize;
        if let Some(m) = &mapping {
            map_entries = 1;
            let mut rest = m.as_str();
            while let Some(i) = rest.find('|') {
                rest = &rest[i + 1..];
                if !rest.is_empty() {
                    map_entries += 1;
                }
            }
        }

        let mut map = vec![
            ChannelMap {
                in_channel: -1,
                out_channel: -1,
                in_channel_idx: -1,
                out_channel_idx: -1,
            };
            map_entries
        ];

        let mut tokens: Vec<&str> = Vec::new();
        if let Some(m) = &mapping {
            tokens = m.split('|').collect();
            // A trailing separator is allowed and does not add an entry.
            while tokens.len() > map_entries {
                tokens.pop();
            }
        }

        let mut out_ch_mask: i64 = 0;
        for (i, tok) in tokens.iter().enumerate() {
            let mut it = tok.splitn(2, '-');
            let first = it.next().unwrap_or("");
            let second = it.next();
            match mode {
                MappingMode::OneInt => {
                    map[i].in_channel_idx = parse_channel_idx(first).ok_or(EINVAL)?;
                    map[i].out_channel_idx = i as i32;
                }
                MappingMode::OneStr => {
                    let ch = av_channel_from_string(first);
                    if ch < 0 {
                        return Err(EINVAL);
                    }
                    map[i].in_channel = ch;
                    map[i].out_channel_idx = i as i32;
                }
                MappingMode::PairIntInt => {
                    map[i].in_channel_idx = parse_channel_idx(first).ok_or(EINVAL)?;
                    map[i].out_channel_idx =
                        parse_channel_idx(second.ok_or(EINVAL)?).ok_or(EINVAL)?;
                }
                MappingMode::PairIntStr => {
                    map[i].in_channel_idx = parse_channel_idx(first).ok_or(EINVAL)?;
                    let ch = av_channel_from_string(second.ok_or(EINVAL)?);
                    if ch < 0 {
                        return Err(EINVAL);
                    }
                    map[i].out_channel = ch;
                    if ch < 63 {
                        out_ch_mask |= 1i64 << ch;
                    } else {
                        out_ch_mask = -1;
                    }
                }
                MappingMode::PairStrInt => {
                    let ch = av_channel_from_string(first);
                    if ch < 0 {
                        return Err(EINVAL);
                    }
                    map[i].in_channel = ch;
                    map[i].out_channel_idx =
                        parse_channel_idx(second.ok_or(EINVAL)?).ok_or(EINVAL)?;
                }
                MappingMode::PairStrStr => {
                    let ch = av_channel_from_string(first);
                    if ch < 0 {
                        return Err(EINVAL);
                    }
                    map[i].in_channel = ch;
                    let och = av_channel_from_string(second.ok_or(EINVAL)?);
                    if och < 0 {
                        return Err(EINVAL);
                    }
                    map[i].out_channel = och;
                    if och < 63 {
                        out_ch_mask |= 1i64 << och;
                    } else {
                        out_ch_mask = -1;
                    }
                }
                MappingMode::None => {}
            }
        }

        if output_layout.nb_channels == 0 {
            if out_ch_mask > 0 {
                output_layout = AVChannelLayout {
                    order: AV_CHANNEL_ORDER_NATIVE,
                    nb_channels: (out_ch_mask as u64).count_ones() as i32,
                    mask: out_ch_mask as u64,
                    map: Vec::new(),
                };
            } else if map_entries > 0 {
                output_layout = AVChannelLayout::default_for(map_entries as i32);
            }
        }

        let nch;
        if mode == MappingMode::None {
            nch = output_layout.nb_channels.max(0) as usize;
            map = vec![
                ChannelMap {
                    in_channel: -1,
                    out_channel: -1,
                    in_channel_idx: -1,
                    out_channel_idx: -1,
                };
                nch
            ];
            for i in 0..nch {
                map[i].in_channel_idx = i as i32;
                map[i].out_channel_idx = i as i32;
                map[i].out_channel = output_layout.channel_from_index(i as u32);
            }
        } else {
            nch = map_entries;
            if nch != output_layout.nb_channels.max(0) as usize {
                return Err(EINVAL);
            }
        }

        if output_layout.nb_channels == 0 {
            return Err(EINVAL);
        }

        if mode == MappingMode::PairIntStr || mode == MappingMode::PairStrStr {
            for m in &mut map {
                m.out_channel_idx = output_layout.index_from_channel(m.out_channel);
            }
        }

        // Presence check: one entry per output index.
        let mut presence = vec![false; nch];
        for m in &map {
            let out_idx = m.out_channel_idx;
            if out_idx < 0 || out_idx as usize >= output_layout.nb_channels.max(0) as usize {
                return Err(EINVAL);
            }
            if presence[out_idx as usize] {
                return Err(EINVAL);
            }
            presence[out_idx as usize] = true;
        }

        let mut in_pads = vec![FilterPad::with_formats(
            "default",
            MEDIA_AUDIO,
            &planar_sample_fmts(),
        )];
        in_pads[0].channel_counts = (1..=MAX_CHANNELS as i32).collect();
        let mut out_pads = vec![FilterPad::new("default", MEDIA_AUDIO)];
        out_pads[0].formats = planar_sample_fmts();
        out_pads[0].channel_counts = vec![output_layout.nb_channels];

        Ok(Box::new(Self {
            in_pads,
            out_pads,
            mapping_str,
            output_layout,
            map,
            nch,
            mode,
            source_planes: Vec::new(),
        }))
    }
}

impl FilterInstance for ChannelMapFilter {
    fn name(&self) -> &str {
        "channelmap"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || !fmt_planar(link.format) {
            return Err(EINVAL);
        }
        let in_layout = link_layout(link, link.channels.max(1) as usize);
        // config_input: resolve named input channels against the input layout.
        for i in 0..self.nch {
            let m = &mut self.map[i];
            if self.mode == MappingMode::PairStrInt
                || self.mode == MappingMode::PairStrStr
                || self.mode == MappingMode::OneStr
            {
                m.in_channel_idx = in_layout.index_from_channel(m.in_channel);
            }
            if m.in_channel_idx < 0 || m.in_channel_idx >= in_layout.nb_channels {
                return Err(EINVAL);
            }
        }
        self.source_planes = self
            .map
            .iter()
            .map(|m| m.in_channel_idx as usize)
            .collect();
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || !fmt_planar(frame.format) {
            return Err(EINVAL);
        }
        let nch_in = channels_of(&frame, link);
        if self.source_planes.iter().any(|&p| p >= nch_in) {
            return Err(EINVAL);
        }
        let mut out = AVFrame::new();
        out.format = frame.format;
        out.nb_samples = frame.nb_samples;
        out.sample_rate = frame.sample_rate;
        out.time_base = frame.time_base;
        out.pts = frame.pts;
        out.duration = frame.duration;
        out.channels = self.nch as i32;
        out.channel_layout = self.output_layout.mask;
        out.ch_layout = self.output_layout.clone();

        // channelmap_filter_frame: extended_data[out_idx] = source[in_idx].
        for (o, &src) in self.source_planes.iter().enumerate() {
            let target = self.map[o].out_channel_idx as usize;
            let (src_buf, src_off) = if src < 8 {
                (frame.buf[src].clone(), frame.data_offset[src])
            } else {
                (
                    frame.extended_buf.get(src - 8).cloned(),
                    frame
                        .extended_data_offset
                        .get(src - 8)
                        .copied()
                        .unwrap_or(0),
                )
            };
            let src_buf = src_buf.ok_or(EINVAL)?;
            if target < 8 {
                out.buf[target] = Some(src_buf);
                out.data_offset[target] = src_off;
                out.linesize[target] = if src < 8 {
                    frame.linesize[src]
                } else {
                    frame.linesize[0]
                };
            } else {
                while out.extended_buf.len() <= target - 8 {
                    out.extended_buf.push(rustmpeg_util::AVBuffer::new(0));
                    out.extended_data_offset.push(0);
                }
                out.extended_buf[target - 8] = src_buf;
                out.extended_data_offset[target - 8] = src_off;
            }
        }
        Ok(out)
    }
}

// =================================================================== adrc
//
// libavfilter/af_adrc.c

/// `AV_TX_FLOAT_RDFT` with the `av_tx_init` scale folded into `fact[]`
/// exactly like `libavutil/tx_template.c` (a local copy of the formulas that
/// [`crate::filters48::RdftCtx`] ports, parameterized by `scale`).
struct ScaledRdft {
    n: usize,
    inv: bool,
    fft: crate::filters48::FftCtx,
    fact: [f32; 8],
    tcos: Vec<f32>,
    tsin: Vec<f32>,
    len4: usize,
}

fn cpx_mul(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + b.0 * a.1)
}

use crate::filters48::Cpx;

impl ScaledRdft {
    fn new(n: usize, inv: bool, scale: f32) -> Self {
        let len4 = ((n + 3) & !3) / 4;
        let fft = crate::filters48::FftCtx::new(n >> 1, inv);
        let f = 2.0 * std::f64::consts::PI / n as f64;
        let m: f32 = if inv { 2.0 * scale } else { scale };
        let mut fact = [0f32; 8];
        fact[0] = (if inv { 0.5 } else { 1.0 }) * m;
        fact[1] = if inv { 0.5 * m } else { m };
        fact[2] = m;
        fact[3] = -m;
        fact[4] = 0.5 * m;
        fact[5] = -0.5 * m;
        fact[6] = (0.5 - f64::from(inv as i32)) as f32 * m;
        fact[7] = -((0.5 - f64::from(inv as i32)) as f32) * m;
        let mut tcos = Vec::with_capacity(len4);
        for i in 0..len4 {
            tcos.push((i as f64 * f).cos() as f32);
        }
        let mut tsin = Vec::with_capacity(len4);
        for i in 0..len4 {
            let v = (((n as f64 - i as f64 * 4.0) / 4.0) * f).cos() as f32;
            tsin.push(v * if inv { 1.0 } else { -1.0 });
        }
        Self {
            n,
            inv,
            fft,
            fact,
            tcos,
            tsin,
            len4,
        }
    }

    fn forward(&self, src: &[f32], dst: &mut [f32]) {
        debug_assert!(!self.inv);
        let n = self.n;
        let len2 = n >> 1;
        let len4 = self.len4;
        let half: Vec<Cpx> = src[..n]
            .chunks_exact(2)
            .map(|c| Cpx { re: c[0], im: c[1] })
            .collect();
        let mut data = vec![Cpx::default(); len2 + 1];
        self.fft.run(&half, &mut data);
        let fact = &self.fact;
        let t0 = data[0].re;
        data[0].re = t0 + data[0].im;
        data[0].im = t0 - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];
        for i in 1..len4 {
            let a = data[i];
            let b = data[len2 - i];
            let t0re = fact[4] * (a.re + b.re);
            let t0im = fact[5] * (a.im - b.im);
            let t1re = fact[6] * (a.im + b.im);
            let t1im = fact[7] * (a.re - b.re);
            let t2 = cpx_mul((t1re, t1im), (self.tcos[i], self.tsin[i]));
            data[i].re = t0re + t2.0;
            data[i].im = t2.1 - t0im;
            data[len2 - i].re = t0re - t2.0;
            data[len2 - i].im = t2.1 + t0im;
        }
        data[len2].re = data[0].im;
        data[0].im = 0.0;
        data[len2].im = 0.0;
        for i in 0..=len2 {
            dst[2 * i] = data[i].re;
            dst[2 * i + 1] = data[i].im;
        }
    }

    fn inverse(&self, src: &[f32], dst: &mut [f32]) {
        debug_assert!(self.inv);
        let n = self.n;
        let len2 = n >> 1;
        let len4 = self.len4;
        let mut data: Vec<Cpx> = (0..=len2)
            .map(|i| Cpx {
                re: src[2 * i],
                im: src[2 * i + 1],
            })
            .collect();
        data[0].im = data[len2].re;
        let fact = &self.fact;
        let t0 = data[0].re;
        data[0].re = t0 + data[0].im;
        data[0].im = t0 - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];
        for i in 1..len4 {
            let a = data[i];
            let b = data[len2 - i];
            let t0re = fact[4] * (a.re + b.re);
            let t0im = fact[5] * (a.im - b.im);
            let t1re = fact[6] * (a.im + b.im);
            let t1im = fact[7] * (a.re - b.re);
            let t2 = cpx_mul((t1re, t1im), (self.tcos[i], self.tsin[i]));
            data[i].re = t0re + t2.0;
            data[i].im = t2.1 - t0im;
            data[len2 - i].re = t0re - t2.0;
            data[len2 - i].im = t2.1 + t0im;
        }
        let mut out = vec![Cpx::default(); len2];
        self.fft.run(&data[..len2], &mut out);
        for i in 0..len2 {
            dst[2 * i] = out[i].re;
            dst[2 * i + 1] = out[i].im;
        }
    }
}

/// `ff_exp10f(x) = exp2f(M_LOG2_10 * x)`.
fn adrc_exp10f(x: f32) -> f32 {
    ((M_LOG2_10 * f64::from(x)) as f32).exp2()
}

/// Per-channel scratch of `adrc`.
struct AdrcCh {
    in_frame: Vec<f32>,
    out_dist_frame: Vec<f32>,
    windowed_frame: Vec<f32>,
    drc_frame: Vec<f32>,
    spectrum_buf: Vec<f32>,
    energy: Vec<f32>,
    target_gain: Vec<f32>,
    envelope: Vec<f32>,
    factors: Vec<f32>,
}

const ADRC_CH: usize = 0;
const ADRC_SN: usize = 1;
const ADRC_NB_CHANNELS: usize = 2;
const ADRC_T: usize = 3;
const ADRC_SR: usize = 4;
const ADRC_P: usize = 5;
const ADRC_F: usize = 6;
const ADRC_VARS_NB: usize = 7;

/// `af_adrc.c` - audio spectral dynamic range controller.
pub struct AdrcFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub expr_str: String,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub channels_to_filter: String,
    attack: f32,
    release: f32,
    fft_size: usize,
    overlap: usize,
    nb_coeffs: usize,
    fx: f32,
    window: Vec<f32>,
    var_values: [f64; ADRC_VARS_NB],
    expr: rustmpeg_util::eval::AVExpr,
    ch_layout: AVChannelLayout,
    in_layout: AVChannelLayout,
    tx: Option<ScaledRdft>,
    itx: Option<ScaledRdft>,
    chans: Vec<AdrcCh>,
    fifo: Vec<Vec<f32>>,
    channels: usize,
    format: i32,
    sample_rate: i32,
    channel_layout: u64,
    time_base: AVRational,
    sample_count: i64,
}

impl AdrcFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut expr_str = "p".to_string();
        let mut attack_ms = 50.0f64;
        let mut release_ms = 100.0f64;
        let mut channels_to_filter = "all".to_string();
        walk_opts(
            args,
            &["transfer", "attack", "release", "channels"],
            |k, v| {
                match k {
                    "transfer" => expr_str = v.to_string(),
                    "attack" => attack_ms = parse_double_opt(v, 1.0, 1000.0)?,
                    "release" => release_ms = parse_double_opt(v, 5.0, 2000.0)?,
                    "channels" => channels_to_filter = v.to_string(),
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        let var_names = ["ch", "sn", "nb_channels", "t", "sr", "p", "f"];
        let expr = rustmpeg_util::eval::av_expr_parse(&expr_str, &var_names, &[], &[], &[], &[])?;
        let mut in_pads = vec![FilterPad::with_formats(
            "default",
            MEDIA_AUDIO,
            &[AV_SAMPLE_FMT_FLTP],
        )];
        in_pads[0].channel_counts = (1..=64).collect();
        let mut out_pads = vec![FilterPad::new("default", MEDIA_AUDIO)];
        out_pads[0].formats = vec![AV_SAMPLE_FMT_FLTP];
        out_pads[0].channel_counts = (1..=64).collect();
        Ok(Box::new(Self {
            in_pads,
            out_pads,
            expr_str,
            attack_ms,
            release_ms,
            channels_to_filter,
            attack: 0.0,
            release: 0.0,
            fft_size: 256,
            overlap: 64,
            nb_coeffs: 129,
            fx: 0.0,
            window: Vec::new(),
            var_values: [0.0; ADRC_VARS_NB],
            expr,
            ch_layout: AVChannelLayout::default(),
            in_layout: AVChannelLayout::default(),
            tx: None,
            itx: None,
            chans: Vec::new(),
            fifo: Vec::new(),
            channels: 0,
            format: -1,
            sample_rate: 0,
            channel_layout: 0,
            time_base: AVRational::new(0, 1),
            sample_count: 0,
        }))
    }

    fn feed(&mut self, ch: usize, in_samples: &[f32], out_samples: &mut [f32], bypass: bool) {
        let fft_size = self.fft_size;
        let overlap = self.overlap;
        let nb_coeffs = self.nb_coeffs;
        let fx = self.fx;
        let attack = self.attack;
        let release = self.release;
        let mut var_values = self.var_values;
        var_values[ADRC_CH] = ch as f64;

        let window = &self.window;
        let chan = &mut self.chans[ch];
        chan.in_frame.copy_within(overlap..fft_size, 0);
        chan.out_dist_frame.copy_within(overlap..fft_size, 0);
        for i in 0..overlap {
            chan.in_frame[fft_size - overlap + i] = in_samples[i];
            chan.out_dist_frame[fft_size - overlap + i] = 0.0;
        }

        for i in 0..fft_size {
            chan.windowed_frame[i] = chan.in_frame[i] * window[i];
        }
        if let Some(tx) = &self.tx {
            tx.forward(&chan.windowed_frame, &mut chan.spectrum_buf);
        }

        // get_energy()
        for n in 0..nb_coeffs {
            let mut e = 10.0f32
                * (chan.spectrum_buf[2 * n] * chan.spectrum_buf[2 * n]
                    + chan.spectrum_buf[2 * n + 1] * chan.spectrum_buf[2 * n + 1])
                    .log10();
            if !e.is_normal() {
                e = -351.0;
            }
            chan.energy[n] = e;
        }

        // get_target_gain()
        if bypass {
            chan.target_gain[..nb_coeffs].copy_from_slice(&chan.energy[..nb_coeffs]);
        } else {
            let mut opaque = ();
            for n in 0..nb_coeffs {
                var_values[ADRC_P] = f64::from(chan.energy[n]);
                var_values[ADRC_F] = f64::from(n as f32 * fx);
                chan.target_gain[n] =
                    rustmpeg_util::eval::av_expr_eval(&mut self.expr, &var_values, &mut opaque)
                        as f32;
            }
        }

        // get_envelope()
        for n in 0..nb_coeffs {
            let bg = chan.target_gain[n] - chan.energy[n];
            let vg = chan.envelope[n];
            if bg > vg {
                chan.envelope[n] = attack * vg + (1.0 - attack) * bg;
            } else if bg <= vg {
                chan.envelope[n] = release * vg + (1.0 - release) * bg;
            } else {
                chan.envelope[n] = 0.0;
            }
        }

        // get_factors() + apply_factors()
        for n in 0..nb_coeffs {
            chan.factors[n] = adrc_exp10f(chan.envelope[n] / 10.0).sqrt();
            chan.spectrum_buf[2 * n] *= chan.factors[n];
            chan.spectrum_buf[2 * n + 1] *= chan.factors[n];
        }

        if let Some(itx) = &self.itx {
            itx.inverse(&chan.spectrum_buf, &mut chan.drc_frame);
        }
        for i in 0..fft_size {
            chan.out_dist_frame[i] += chan.drc_frame[i] * window[i];
        }
        for i in 0..overlap {
            out_samples[i] = chan.out_dist_frame[i] / 1.5;
        }
    }

    /// Process one block of `in_nb` (<= overlap) samples; returns the
    /// exposed output samples per channel.
    fn process_block(&mut self, in_nb: usize) -> Vec<Vec<f32>> {
        let overlap = self.overlap;
        let sr = self.sample_rate;
        self.var_values[ADRC_SN] = self.sample_count as f64;
        self.var_values[ADRC_T] = self.var_values[ADRC_SN] * 1.0 / f64::from(sr);
        let mut out: Vec<Vec<f32>> = vec![Vec::with_capacity(in_nb); self.channels];
        for ch in 0..self.channels {
            let channel_id = self.in_layout.channel_from_index(ch as u32);
            let bypass = self.ch_layout.index_from_channel(channel_id) < 0;
            let mut in_samples = vec![0.0f32; overlap];
            let take = in_nb.min(overlap);
            in_samples[..take].copy_from_slice(&self.fifo[ch][..take]);
            self.fifo[ch].drain(..take);
            let mut block_out = vec![0.0f32; overlap];
            self.feed(ch, &in_samples, &mut block_out, bypass);
            out[ch].extend_from_slice(&block_out[..in_nb]);
        }
        self.sample_count += in_nb as i64;
        out
    }
}

impl FilterInstance for AdrcFilter {
    fn name(&self) -> &str {
        "adrc"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.sample_rate = link.sample_rate;
        self.channels = link.channels.max(1) as usize;
        self.channel_layout = link.channel_layout;
        self.time_base = link.time_base;
        let sr = link.sample_rate;
        self.fft_size = if sr > 100_000 {
            1024
        } else if sr > 50_000 {
            512
        } else {
            256
        };
        self.overlap = self.fft_size / 4;
        self.nb_coeffs = self.fft_size / 2 + 1;
        self.fx = sr as f32 * 0.5 / self.nb_coeffs as f32;
        self.window = (0..self.fft_size)
            .map(|i| {
                0.5f32
                    * (1.0f32
                        - ((2.0f64 * std::f64::consts::PI * i as f64 / self.fft_size as f64) as f32)
                            .cos())
            })
            .collect();
        self.var_values[ADRC_SR] = f64::from(sr);
        self.var_values[ADRC_NB_CHANNELS] = self.channels as f64;
        self.in_layout = link_layout(link, self.channels);
        self.ch_layout = self.in_layout.clone();
        if self.channels_to_filter != "all" {
            self.ch_layout = AVChannelLayout::from_string(&self.channels_to_filter)?;
        }
        self.tx = Some(ScaledRdft::new(
            self.fft_size,
            false,
            1.0 / self.fft_size as f32,
        ));
        self.itx = Some(ScaledRdft::new(self.fft_size, true, 1.0));
        self.chans = (0..self.channels)
            .map(|_| AdrcCh {
                in_frame: vec![0.0; self.fft_size],
                out_dist_frame: vec![0.0; self.fft_size],
                windowed_frame: vec![0.0; self.fft_size],
                drc_frame: vec![0.0; self.fft_size],
                spectrum_buf: vec![0.0; self.fft_size * 2],
                energy: vec![0.0; self.nb_coeffs],
                target_gain: vec![0.0; self.nb_coeffs],
                envelope: vec![0.0; self.nb_coeffs],
                factors: vec![0.0; self.nb_coeffs],
            })
            .collect();
        self.fifo = vec![Vec::new(); self.channels];
        self.sample_count = 0;
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        for ch in 0..self.channels {
            let plane = frame.plane(ch);
            for i in 0..ns {
                self.fifo[ch].push(read_f32(plane, i));
            }
        }
        // activate(): attack/release are recomputed per input frame.
        let sr = f64::from(self.sample_rate);
        self.attack = (((-1.0f32) as f64 / (self.attack_ms * sr / 1000.0)) as f32).exp();
        self.release = (((-1.0f32) as f64 / (self.release_ms * sr / 1000.0)) as f32).exp();

        let mut out_ch: Vec<Vec<f32>> = vec![Vec::new(); self.channels];
        while self.fifo[0].len() >= self.overlap {
            let blocks = self.process_block(self.overlap);
            for (ch, b) in blocks.into_iter().enumerate() {
                out_ch[ch].extend_from_slice(&b);
            }
        }
        let total = out_ch[0].len();
        if total == 0 {
            return Err(EAGAIN);
        }
        let mut out = AudioParams {
            format: frame.format,
            channels: self.channels,
            channel_layout: frame.channel_layout,
            sample_rate: sample_rate_of(&frame, link),
            time_base: tb_of(&frame, link),
        }
        .alloc(total);
        out.pts = frame.pts;
        for ch in 0..self.channels {
            write_f32_plane(&mut out, ch, &out_ch[ch]);
        }
        Ok(out)
    }
}

impl AdrcFilter {
    pub fn drain(&mut self) -> Vec<AVFrame> {
        if self.fifo.is_empty() || self.fifo[0].is_empty() {
            return Vec::new();
        }
        let in_nb = self.fifo[0].len();
        let blocks = self.process_block(in_nb);
        let mut out = AudioParams {
            format: self.format,
            channels: self.channels,
            channel_layout: self.channel_layout,
            sample_rate: self.sample_rate,
            time_base: self.time_base,
        }
        .alloc(in_nb);
        for (ch, b) in blocks.into_iter().enumerate() {
            write_f32_plane(&mut out, ch, &b);
        }
        vec![out]
    }
}
