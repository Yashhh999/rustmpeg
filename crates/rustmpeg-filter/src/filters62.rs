//! Filter batch 62: aeval, detelecine, avectorscope, aiir and dialoguenhance
//! (wave-234).
//!
//! Clean-room ports of `libavfilter/aeval.c` (the `CONFIG_AEVAL_FILTER`
//! half), `libavfilter/vf_detelecine.c` (`CONFIG_DETELECINE_FILTER`),
//! `libavfilter/avf_avectorscope.c` (`CONFIG_AVECTORSCOPE_FILTER`),
//! `libavfilter/af_aiir.c` (`CONFIG_AIIR_FILTER`) and
//! `libavfilter/af_dialoguenhance.c` (`CONFIG_DIALOGUENHANCE_FILTER`,
//! together with `dialoguenhance_template.c`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: the five upstream files are
//! PENDING for `libavfilter` and none of them is IN_PROGRESS. Every one of
//! the five filter classes was checked against the modules already present in
//! this crate (the PROGRESS list is stale for several entries) and none is
//! implemented elsewhere. The system ffmpeg 9.1 on PATH exposes `aeval`,
//! `detelecine`, `avectorscope`, `aiir` and `dialoguenhance`. All are
//! deterministic scalar C once `-cpuflags 0` disables SIMD and
//! `-filter_threads 1` forces a single job; none needs a GPU, an external
//! library, a neural-network backend or a codec. Every source was confirmed
//! at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: `adecorrelate` (default
//! `seed=-1` draws from `av_get_random_seed()`, so the default run is not
//! reproducible), `apsyclip` (float FFT `AVTX` engine), `dynaudnorm` (`erf()`
//! last-bit differences), `uspp`/`mcdeint` (Snow codec-backed),
//! `vsrc_sierpinski.c`/`vsrc_life.c`/`vsrc_mandelbrot.c`/`vsrc_cellauto.c`
//! and the other source-only filters (this crate's graph is input -> output),
//! the `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`/`*_qsv`/`*_d3d12` wrappers
//! (GPU) and the external-library/neural filters (`ladspa`, `lv2`, `bs2b`,
//! `rubberband`, `whisper`, `sofalizer`, `arnndn`, `asr`, `sr`, `derain`,
//! `nnedi`).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `aeval`:
//!   - `exprs` (string, default unset): `|`-separated channel expressions
//!     over `ch`, `n`, `nb_in_channels`, `nb_out_channels`, `t`, `s`, with
//!     the `val(x)` input-channel function.
//!   - `channel_layout` (string, default unset): output layout; `same`
//!     copies the input layout. A `|`-list shorter than the layout repeats
//!     its last expression.
//!   - Positional: `exprs channel_layout`.
//! * `detelecine`:
//!   - `first_field` (int, default `top`=0, range 0..1, unit `field`):
//!     `top`/`t`=0, `bottom`/`b`=1.
//!   - `pattern` (string, default `23`).
//!   - `start_frame` (int, default 0, range 0..13).
//!   - Positional: `first_field pattern start_frame`.
//! * `avectorscope`:
//!   - `mode`/`m` (int, default `lissajous`=0, range 0..2, unit `mode`):
//!     `lissajous`, `lissajous_xy`, `polar`.
//!   - `rate`/`r` (video rate, default 25).
//!   - `size`/`s` (image size, default 400x400).
//!   - `rc`/`gc`/`bc`/`ac` (int, default 40/160/80/255, range 0..255):
//!     channel contrasts.
//!   - `rf`/`gf`/`bf`/`af` (int, default 15/10/5/5, range 0..255): fades.
//!   - `zoom` (double, default 1, range 0..10).
//!   - `draw` (int, default `dot`=0, range 0..2, unit `draw`): `dot`,
//!     `line`, `aaline`.
//!   - `scale` (int, default `lin`=0, range 0..3, unit `scale`): `lin`,
//!     `sqrt`, `cbrt`, `log`.
//!   - `swap` (bool, default 1).
//!   - `mirror` (int, default `none`=0, range 0..3, unit `mirror`): `none`,
//!     `x`, `y`, `xy`.
//!   - Positional: `mode rate size rc gc bc ac rf gf bf af zoom draw scale
//!     swap mirror`.
//! * `aiir`:
//!   - `zeros`/`z` (string, default `1+0i 1-0i`)
//!   - `poles`/`p` (string, default `1+0i 1-0i`)
//!   - `gains`/`k` (string, default `1|1`)
//!   - `dry`, `wet`, `mix` (double, default 1, range 0..1)
//!   - `format`/`f` (int, default `zp`=1, range -2..4, unit `format`):
//!     `ll`=-2, `sf`=-1, `tf`=0, `zp`=1, `pr`=2, `pd`=3, `sp`=4
//!   - `process`/`r` (int, default `serial`=1, range 0..2, unit `process`):
//!     `d`=0, `s`=1, `p`=2
//!   - `precision`/`e` (int, default `dbl`=0, range 0..3, unit `precision`):
//!     `dbl`, `flt`, `i32`, `i16`
//!   - `normalize`/`n` (bool, default 1)
//!   - `response` (bool, default 0), `channel` (int, default 0, 0..1024),
//!     `size` (image size, default hd720), `rate` (video rate, default 25)
//!   - Positional: `zeros poles gains dry wet format process precision
//!     normalize mix response channel size rate`.
//! * `dialoguenhance`:
//!   - `original` (double, default 1, range 0..1).
//!   - `enhance` (double, default 1, range 0..3).
//!   - `voice` (double, default 2, range 2..32).
//!   - Positional: `original enhance voice`.
//!
//! Numeric options are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: range checks on the parsed double, named unit constants before
//! the numeric form and `AV_OPT_TYPE_BOOL` through `set_string_bool`.
//!
//! # Accepted formats
//!
//! * `aeval`: `DBLP` only (upstream `FILTER_SINGLE_SAMPLEFMT`).
//! * `detelecine`: every pixel format except bitstream, palette and hwaccel
//!   (`ff_formats_pixdesc_filter(0, reject_flags)`); the local registry's set.
//! * `avectorscope`: input `S16` or `FLT` (packed) with a stereo layout;
//!   output `RGBA`.
//! * `aiir`: input/output `DBLP` (`precision=dbl`), `FLTP` (`flt`), `S32P`
//!   (`i32`) or `S16P` (`i16`).
//! * `dialoguenhance`: input `FLTP` stereo, output `FLTP` surround.
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aformat`/`aresample`/`scale`, which is the CLI's job in this
//! crate too).
//!
//! # Port notes / limits
//!
//! * `aeval` evaluates the upstream expression engine
//!   ([`rustmpeg_util::eval`]) with the filter's `val()` function as the
//!   opaque `func1` callback. The source half of `aeval.c`
//!   (`aevalsrc`) is a generator with no input pad and is not ported.
//! * `detelecine` is a pure frame-shuffling state machine (plane copies and
//!   field weaving); nothing is scaled or converted. Because this crate's
//!   [`Link`] carries no frame rate, `config_output` derives it as
//!   `av_inv_q(time_base)` - exact for the constant-frame-rate streams the
//!   filter requires anyway. A call can produce two output frames; the
//!   extras are queued and returned by [`DetelecineFilter::drain`].
//! * `avectorscope` keeps the persistent scope picture in a `Vec<u8>` and
//!   snapshots it per output frame (upstream clones the refcounted
//!   `outpicref` then makes the clone writable). The fixed-size sample
//!   chunks are modelled with an internal FIFO; `drain` processes the EOF
//!   remainder exactly like `ff_inlink_consume_samples` at EOF.
//! * `aiir` ports the coefficient readers (`av_sscanf` formats), every
//!   format conversion (`sf2tf`, `pr2zp`, `pd2zp`, `sp2zp`, `zp2tf`,
//!     `zp2biquads`, `serial2parallel`), the normalization and all four
//!     processing kinds (direct / serial / parallel / lattice) for all four
//!     precisions. The `response` video output pad is not modelled: this
//!     crate's [`FilterInstance`] is single-output, so `response`, `channel`,
//!     `size` and `rate` are parsed but produce no video (documented limit).
//! * `dialoguenhance` ports the `DEPTH 32` template instantiation (`FLTP`).
//!   The `DEPTH 64` (`DBLP`) instantiation needs a double-precision RDFT that
//!   this crate does not carry, so `DBLP` input is rejected with `EINVAL`
//!   (documented limit). The RDFT is the local `ScaledRdft` (the
//!   [`crate::filters48::RdftCtx`] formulas with the `av_tx_init` scale folded
//!   into `fact[]`, exactly like `adrc` in [`crate::filters61`]); the inverse
//!   scale `1/(fft_size*1.5)` is folded into the inverse transform. The filter
//!   consumes `fft_size/4` samples per call; an internal FIFO makes the
//!   output independent of the caller's frame size.
//!
//! # Skipped template paths
//!
//! * `dialoguenhance_template.c`: instantiated twice upstream (`DEPTH 32` and
//!   `DEPTH 64`); only the float instantiation is ported (see the limit
//!   above).
//! * `aeval.c`, `vf_detelecine.c`, `avf_avectorscope.c`, `af_aiir.c`: no
//!   `*_template.c` and no per-architecture DSP file in the ported paths.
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

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::av_rescale;
use rustmpeg_util::av_rescale_q;
use rustmpeg_util::eval::{AVExpr, ExprFunc1, av_expr_eval, av_expr_parse};
use rustmpeg_util::parseutils::{av_parse_video_rate, av_parse_video_size};
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16,
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P, av_get_bytes_per_sample, av_sample_fmt_is_planar,
};
use rustmpeg_util::{
    AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC, AVBuffer, AVChannelLayout, AVFrame,
    AVRational,
};

/// `av_inv_q()` (libavutil/rational.h).
fn av_inv_q(q: AVRational) -> AVRational {
    AVRational::new(q.den, q.num)
}

/// `av_mul_q()` (libavutil/rational.h).
fn av_mul_q(a: AVRational, b: AVRational) -> AVRational {
    rustmpeg_util::av_mul_q(a, b)
}

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

/// `AV_NOPTS_VALUE` (libavutil/avutil.h).
const AV_NOPTS_VALUE: i64 = i64::MIN;

/// `TS2T(ts, tb)` (libavfilter/filters.h).
fn ts2t(ts: i64, tb: AVRational) -> f64 {
    if ts == AV_NOPTS_VALUE {
        f64::NAN
    } else {
        ts as f64 * av_q2d(tb)
    }
}

/// `av_q2d()` (libavutil/rational.h).
fn av_q2d(q: AVRational) -> f64 {
    q.num as f64 / q.den as f64
}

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

/// `AV_OPT_TYPE_BOOL`: `opt.c:set_string_bool()`.
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    let n = if t == "auto" {
        -1
    } else if matches!(
        t,
        "true" | "y" | "yes" | "enable" | "enabled" | "on" | "1"
    ) {
        1
    } else if matches!(
        t,
        "false" | "n" | "no" | "disable" | "disabled" | "off" | "0"
    ) {
        0
    } else {
        // strtol: leading integer, whole string must be consumed.
        let bytes = t.as_bytes();
        let mut i = 0;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start || i != bytes.len() {
            return Err(EINVAL);
        }
        t.parse::<i64>().map_err(|_| EINVAL)? as i32
    };
    if !(0..=1).contains(&n) {
        return Err(EINVAL);
    }
    Ok(n != 0)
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

/// `av_strtok()` iteration: skip leading delimiters, then take up to the
/// next delimiter; empty tokens are never returned.
fn strtok_all<'a>(s: &'a str, delim: &[char]) -> Vec<&'a str> {
    s.split(delim).filter(|t| !t.is_empty()).collect()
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
                    out.buf[ch] = Some(AVBuffer::from_bytes(&buf));
                } else {
                    out.extended_buf.push(AVBuffer::from_bytes(&buf));
                    out.extended_data_offset.push(0);
                }
            }
        } else {
            let buf = vec![0u8; ns * self.channels * bps];
            out.linesize[0] = buf.len() as i32;
            out.buf[0] = Some(AVBuffer::from_bytes(&buf));
        }
        out
    }
}

/// `ff_get_video_buffer(outlink, w, h)` for the local pixel formats: one
/// per-plane buffer with the exact image linesizes.
fn alloc_video_frame(fmt: i32, w: i32, h: i32) -> Result<AVFrame, i32> {
    if w <= 0 || h <= 0 {
        return Err(EINVAL);
    }
    let desc = rustmpeg_util::av_pix_fmt_desc_get(fmt).ok_or(EINVAL)?;
    let nb_planes = rustmpeg_util::av_pix_fmt_count_planes(fmt).map_err(|e| e.0)?;
    if nb_planes <= 0 {
        return Err(EINVAL);
    }
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt, w).map_err(|e| e.0)?;
    let mut out = AVFrame::new();
    out.format = fmt;
    out.width = w;
    out.height = h;
    out.sample_aspect_ratio = AVRational::new(1, 1);
    for i in 0..nb_planes as usize {
        let shift = if i == 1 || i == 2 {
            desc.log2_chroma_h
        } else {
            0
        };
        let ph = (h + (1 << shift) - 1) >> shift;
        let size = (linesizes[i].max(0) as usize) * (ph.max(0) as usize);
        let buf = vec![0u8; size];
        if i < 8 {
            out.linesize[i] = linesizes[i];
            out.buf[i] = Some(AVBuffer::from_bytes(&buf));
        } else {
            out.extended_buf.push(AVBuffer::from_bytes(&buf));
            out.extended_data_offset.push(0);
        }
    }
    Ok(out)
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

// ===================================================================== aeval
//
// libavfilter/aeval.c (CONFIG_AEVAL_FILTER)

const AEVAL_VAR_CH: usize = 0;
const AEVAL_VAR_N: usize = 1;
const AEVAL_VAR_NB_IN_CHANNELS: usize = 2;
const AEVAL_VAR_NB_OUT_CHANNELS: usize = 3;
const AEVAL_VAR_T: usize = 4;
const AEVAL_VAR_S: usize = 5;

const AEVAL_VAR_NAMES: [&str; 6] = ["ch", "n", "nb_in_channels", "nb_out_channels", "t", "s"];

/// Opaque context of the `val()` expression function.
struct AevalVal {
    channel_values: Vec<f64>,
    nb_in_channels: i32,
}

/// `val()` from `aeval.c`.
fn aeval_val(priv_data: &mut (dyn std::any::Any + 'static), ch: f64) -> f64 {
    let p = priv_data
        .downcast_mut::<AevalVal>()
        .expect("aeval val context");
    let idx = ((ch as i32) as u32).min((p.nb_in_channels - 1) as u32) as usize;
    p.channel_values.get(idx).copied().unwrap_or(0.0)
}

/// `aeval.c` - filter audio signal according to a specified expression.
pub struct AevalFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    exprs_str: Option<String>,
    chlayout_str: Option<String>,
    same_chlayout: bool,
    pub chlayout: AVChannelLayout,
    pub exprs: Vec<AVExpr>,
    nb_in_channels: i32,
    nb_out_channels: i32,
    sample_rate: i32,
    n: u64,
    var_values: [f64; 6],
}

impl AevalFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBLP],
            )],
            exprs_str: None,
            chlayout_str: None,
            same_chlayout: false,
            chlayout: AVChannelLayout::default(),
            exprs: Vec::new(),
            nb_in_channels: 0,
            nb_out_channels: 0,
            sample_rate: 0,
            n: 0,
            var_values: [0.0; 6],
        };
        walk_opts(args, &["exprs", "channel_layout"], |key, val| match key {
            "exprs" => {
                s.exprs_str = Some(strip_quotes(val));
                Ok(())
            }
            "channel_layout" | "c" => {
                s.chlayout_str = Some(strip_quotes(val));
                Ok(())
            }
            _ => Err(EINVAL),
        })?;
        // init()
        if let Some(l) = s.chlayout_str.clone() {
            if l == "same" {
                s.same_chlayout = true;
            } else {
                s.chlayout = AVChannelLayout::from_string(&l)?;
                let n = s.chlayout.nb_channels;
                s.parse_channel_expressions(n)?;
            }
        } else {
            s.parse_channel_expressions(-1)?;
            let n = s.exprs.len() as i32;
            s.chlayout = AVChannelLayout::default_for(n);
            if n <= 0 {
                return Err(EINVAL);
            }
        }
        Ok(Box::new(s))
    }

    /// `parse_channel_expressions()`.
    fn parse_channel_expressions(&mut self, expected_nb_channels: i32) -> Result<(), i32> {
        let Some(text) = self.exprs_str.clone() else {
            return Err(EINVAL);
        };
        if text.is_empty() {
            return Err(EINVAL);
        }
        let mut parsed: Vec<AVExpr> = Vec::new();
        let mut last_expr: Option<String> = None;
        for tok in strtok_all(&text, &['|']) {
            let e = av_expr_parse(
                tok,
                &AEVAL_VAR_NAMES,
                &["val"],
                &[aeval_val as ExprFunc1],
                &[],
                &[],
            )?;
            parsed.push(e);
            last_expr = Some(tok.to_string());
        }
        if expected_nb_channels > parsed.len() as i32 {
            let last = last_expr.ok_or(EINVAL)?;
            while (parsed.len() as i32) < expected_nb_channels {
                parsed.push(av_expr_parse(
                    &last,
                    &AEVAL_VAR_NAMES,
                    &["val"],
                    &[aeval_val as ExprFunc1],
                    &[],
                    &[],
                )?);
            }
        }
        if expected_nb_channels > 0 && parsed.len() as i32 != expected_nb_channels {
            return Err(EINVAL);
        }
        self.exprs = parsed;
        Ok(())
    }

    fn out_params(&self, link: &Link) -> AudioParams {
        AudioParams {
            format: AV_SAMPLE_FMT_DBLP,
            channels: self.nb_out_channels.max(0) as usize,
            channel_layout: self.chlayout.mask,
            sample_rate: link.sample_rate,
            time_base: link.time_base,
        }
    }
}

impl FilterInstance for AevalFilter {
    fn name(&self) -> &str {
        "aeval"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_SAMPLE_FMT_DBLP]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        // aeval_config_output()
        if self.same_chlayout {
            self.chlayout = link_layout(link, link.channels.max(0) as usize);
            let n = link.channels;
            self.parse_channel_expressions(n)?;
        }
        self.n = 0;
        self.nb_in_channels = link.channels;
        self.var_values[AEVAL_VAR_NB_IN_CHANNELS] = f64::from(link.channels);
        self.var_values[AEVAL_VAR_NB_OUT_CHANNELS] = f64::from(self.chlayout.nb_channels);
        self.var_values[AEVAL_VAR_S] = f64::from(link.sample_rate);
        self.var_values[AEVAL_VAR_T] = f64::NAN;
        self.nb_out_channels = self.chlayout.nb_channels;
        self.sample_rate = link.sample_rate;
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let nb_samples = frame.nb_samples.max(0) as usize;
        let nb_in = self.nb_in_channels.max(0) as usize;
        let nb_out = self.nb_out_channels.max(0) as usize;
        if nb_in == 0 || nb_out == 0 || self.exprs.len() < nb_out {
            return Err(EINVAL);
        }
        let mut out = self.out_params(link).alloc(nb_samples);
        out.pts = frame.pts;
        out.pkt_duration = frame.pkt_duration;
        out.duration = frame.duration;
        let t0 = ts2t(frame.pts, link.time_base);
        let sr = self.sample_rate;
        let mut val_ctx = AevalVal {
            channel_values: vec![0.0; nb_in],
            nb_in_channels: self.nb_in_channels,
        };
        for i in 0..nb_samples {
            self.var_values[AEVAL_VAR_N] = self.n as f64;
            // C: t0 + i * (double)1 / inlink->sample_rate  (left to right).
            self.var_values[AEVAL_VAR_T] = t0 + i as f64 / f64::from(sr);
            for j in 0..nb_in {
                val_ctx.channel_values[j] = read_f64(frame.plane(j), i);
            }
            for j in 0..nb_out {
                self.var_values[AEVAL_VAR_CH] = j as f64;
                let v = av_expr_eval(&mut self.exprs[j], &self.var_values, &mut val_ctx);
                write_f64(out.plane_mut(j), i, v);
            }
            self.n += 1;
        }
        Ok(out)
    }
}

// ================================================================ detelecine
//
// libavfilter/vf_detelecine.c

/// `av_image_copy_plane()`.
fn copy_plane(
    dst: &mut [u8],
    dst_linesize: usize,
    src: &[u8],
    src_linesize: usize,
    bytewidth: usize,
    height: usize,
) {
    if bytewidth == 0 || height == 0 {
        return;
    }
    for y in 0..height {
        let d = y * dst_linesize;
        let s = y * src_linesize;
        dst[d..d + bytewidth].copy_from_slice(&src[s..s + bytewidth]);
    }
}

/// `vf_detelecine.c` - apply an inverse telecine pattern.
pub struct DetelecineFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub first_field: i32,
    pub pattern: String,
    pub start_frame: i32,
    init_len: i32,
    pattern_pos: usize,
    nskip_fields: i32,
    start_time: i64,
    pts: AVRational,
    ts_unit: AVRational,
    occupied: bool,
    out_count: i64,
    nb_planes: usize,
    planeheight: [i32; 4],
    stride: [i32; 4],
    temp: Vec<Vec<u8>>,
    bufs: [Vec<Vec<u8>>; 2],
    pending: std::collections::VecDeque<AVFrame>,
    fmt: i32,
    w: i32,
    h: i32,
}

impl DetelecineFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            first_field: 0,
            pattern: "23".to_string(),
            start_frame: 0,
            init_len: 0,
            pattern_pos: 0,
            nskip_fields: 0,
            start_time: AV_NOPTS_VALUE,
            pts: AVRational::new(0, 0),
            ts_unit: AVRational::new(0, 1),
            occupied: false,
            out_count: 0,
            nb_planes: 0,
            planeheight: [0; 4],
            stride: [0; 4],
            temp: Vec::new(),
            bufs: [Vec::new(), Vec::new()],
            pending: std::collections::VecDeque::new(),
            fmt: -1,
            w: 0,
            h: 0,
        };
        walk_opts(args, &["first_field", "pattern", "start_frame"], |key, val| {
            match key {
                "first_field" => {
                    s.first_field = parse_int_named(
                        val,
                        &[("top", 0), ("t", 0), ("bottom", 1), ("b", 1)],
                        0.0,
                        1.0,
                    )? as i32;
                    Ok(())
                }
                "pattern" => {
                    s.pattern = strip_quotes(val);
                    Ok(())
                }
                "start_frame" => {
                    s.start_frame = parse_int_opt(val, 0.0, 13.0)? as i32;
                    Ok(())
                }
                _ => Err(EINVAL),
            }
        })?;
        s.init()?;
        // Accepted pixel formats: ff_formats_pixdesc_filter(0, reject_flags).
        let mut fmts = Vec::new();
        for f in 0..rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
            if let Some(d) = rustmpeg_util::av_pix_fmt_desc_get(f) {
                let reject = rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_BITSTREAM
                    | rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_PALETTE
                    | rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_HWACCEL;
                if d.flags & reject == 0 {
                    fmts.push(f);
                }
            }
        }
        s.in_pads[0].formats = fmts.clone();
        s.out_pads[0].formats = fmts;
        Ok(Box::new(s))
    }

    /// `init()`.
    fn init(&mut self) -> Result<(), i32> {
        if self.pattern.is_empty() {
            return Err(rustmpeg_util::error::AVERROR_INVALIDDATA);
        }
        let mut sum = 0i32;
        self.pts = AVRational::new(0, 0);
        for c in self.pattern.bytes() {
            if !c.is_ascii_digit() {
                return Err(rustmpeg_util::error::AVERROR_INVALIDDATA);
            }
            let d = i32::from(c - b'0');
            sum += d;
            self.pts.num += d;
            self.pts.den += 2;
        }
        if self.start_frame >= sum {
            return Err(rustmpeg_util::error::AVERROR_INVALIDDATA);
        }
        self.nskip_fields = 0;
        self.pattern_pos = 0;
        self.start_time = AV_NOPTS_VALUE;
        self.init_len = 0;
        if self.start_frame != 0 {
            let mut nfields = 0i32;
            for c in self.pattern.bytes() {
                nfields += i32::from(c - b'0');
                self.pattern_pos += 1;
                if nfields >= 2 * self.start_frame {
                    self.init_len = nfields - 2 * self.start_frame;
                    break;
                }
            }
        }
        Ok(())
    }

    /// Next non-zero pattern digit (`while(!len && pattern[pos])` + wrap).
    fn next_len(&mut self) -> i32 {
        let p = self.pattern.as_bytes();
        let mut len = 0i32;
        while len == 0 && self.pattern_pos < p.len() {
            len = i32::from(p[self.pattern_pos] - b'0');
            self.pattern_pos += 1;
        }
        if self.pattern_pos >= p.len() {
            self.pattern_pos = 0;
        }
        len
    }

    fn snapshot(&self, i: usize, pts: i64, in_tb: AVRational) -> AVFrame {
        let mut out = AVFrame::new();
        out.format = self.fmt;
        out.width = self.w;
        out.height = self.h;
        out.sample_aspect_ratio = AVRational::new(1, 1);
        out.time_base = in_tb;
        out.pts = pts;
        for p in 0..self.nb_planes {
            let data = self.bufs[i][p].clone();
            out.linesize[p] = self.stride[p];
            out.buf[p] = Some(AVBuffer::from_bytes(&data));
        }
        out
    }
}

impl FilterInstance for DetelecineFilter {
    fn name(&self) -> &str {
        "detelecine"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_VIDEO {
            return Err(EINVAL);
        }
        self.fmt = link.format;
        self.w = link.w;
        self.h = link.h;
        let desc = rustmpeg_util::av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        self.nb_planes = rustmpeg_util::av_pix_fmt_count_planes(link.format).map_err(|e| e.0)? as usize;
        let lines = rustmpeg_util::av_image_fill_linesizes(link.format, link.w).map_err(|e| e.0)?;
        self.stride = lines;
        self.planeheight[1] = (link.h + (1 << desc.log2_chroma_h) - 1) >> desc.log2_chroma_h;
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        // config_input(): temp + two frame buffers.
        let alloc = |stride: &[i32; 4], ph: &[i32; 4], n: usize| -> Vec<Vec<u8>> {
            (0..n)
                .map(|i| vec![0u8; (stride[i].max(0) as usize) * (ph[i].max(0) as usize)])
                .collect()
        };
        self.temp = alloc(&self.stride, &self.planeheight, self.nb_planes);
        self.bufs[0] = alloc(&self.stride, &self.planeheight, self.nb_planes);
        self.bufs[1] = alloc(&self.stride, &self.planeheight, self.nb_planes);
        // config_output(): frame rate from the link time base.
        let mut fps = av_inv_q(link.time_base);
        if fps.num == 0 || fps.den == 0 {
            return Err(EINVAL);
        }
        fps = av_mul_q(fps, av_inv_q(self.pts));
        let out_tb = av_mul_q(link.time_base, self.pts);
        self.ts_unit = av_inv_q(av_mul_q(fps, out_tb));
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_VIDEO {
            return Err(EINVAL);
        }
        let in_linesize: Vec<usize> = (0..self.nb_planes)
            .map(|i| if frame.linesize[i] > 0 { frame.linesize[i] as usize } else { self.stride[i].max(0) as usize })
            .collect();
        let in_planes: Vec<Vec<u8>> = (0..self.nb_planes).map(|i| frame.plane(i).to_vec()).collect();
        if self.start_time == AV_NOPTS_VALUE {
            self.start_time = frame.pts;
        }
        if self.nskip_fields >= 2 {
            self.nskip_fields -= 2;
            return Err(EAGAIN);
        } else if self.nskip_fields >= 1 {
            for i in 0..self.nb_planes {
                copy_plane(
                    &mut self.temp[i],
                    self.stride[i].max(0) as usize,
                    &in_planes[i],
                    in_linesize[i],
                    self.stride[i].max(0) as usize,
                    self.planeheight[i].max(0) as usize,
                );
            }
            self.occupied = true;
            self.nskip_fields -= 1;
            return Err(EAGAIN);
        }
        let mut len = 0i32;
        let mut out = 0usize;
        if self.nskip_fields == 0 {
            len = self.init_len;
            self.init_len = 0;
            while len == 0 && self.pattern_pos < self.pattern.len() {
                len = i32::from(self.pattern.as_bytes()[self.pattern_pos] - b'0');
                self.pattern_pos += 1;
            }
            if self.pattern_pos >= self.pattern.len() {
                self.pattern_pos = 0;
            }
            if len == 0 {
                // entire pattern is zero
                return Err(EAGAIN);
            }
            if len == 1 && self.occupied {
                self.occupied = false;
                for i in 0..self.nb_planes {
                    copy_plane(
                        &mut self.bufs[out][i],
                        self.stride[i].max(0) as usize,
                        &self.temp[i],
                        self.stride[i].max(0) as usize,
                        self.stride[i].max(0) as usize,
                        self.planeheight[i].max(0) as usize,
                    );
                }
                len = self.next_len();
                self.occupied = false;
                out += 1;
            }
            if self.occupied {
                let ff = self.first_field.max(0) as usize;
                for i in 0..self.nb_planes {
                    let stride = self.stride[i].max(0) as usize;
                    let linesize = stride;
                    let ph = self.planeheight[i].max(0) as usize;
                    // EARLIER field from the new pic
                    let hgt = (ph + 1 - ff.min(ph)) / 2;
                    copy_plane(
                        &mut self.bufs[out][i][linesize * ff..],
                        linesize * 2,
                        &in_planes[i][in_linesize[i] * ff..],
                        in_linesize[i] * 2,
                        stride,
                        hgt,
                    );
                    // LATER field from the buffered pic
                    let nf = 1 - ff;
                    let hgt = (ph + 1 - nf.min(ph)) / 2;
                    copy_plane(
                        &mut self.bufs[out][i][linesize * nf..],
                        linesize * 2,
                        &self.temp[i][stride * nf..],
                        stride * 2,
                        stride,
                        hgt,
                    );
                }
                self.occupied = false;
                if len <= 2 {
                    for i in 0..self.nb_planes {
                        copy_plane(
                            &mut self.temp[i],
                            self.stride[i].max(0) as usize,
                            &in_planes[i],
                            in_linesize[i],
                            self.stride[i].max(0) as usize,
                            self.planeheight[i].max(0) as usize,
                        );
                    }
                    self.occupied = true;
                }
                out += 1;
                len = if len >= 3 { len - 3 } else { 0 };
            } else if len >= 2 {
                for i in 0..self.nb_planes {
                    copy_plane(
                        &mut self.bufs[out][i],
                        self.stride[i].max(0) as usize,
                        &in_planes[i],
                        in_linesize[i],
                        self.stride[i].max(0) as usize,
                        self.planeheight[i].max(0) as usize,
                    );
                }
                len -= 2;
                out += 1;
            } else if len == 1 {
                for i in 0..self.nb_planes {
                    copy_plane(
                        &mut self.bufs[out][i],
                        self.stride[i].max(0) as usize,
                        &in_planes[i],
                        in_linesize[i],
                        self.stride[i].max(0) as usize,
                        self.planeheight[i].max(0) as usize,
                    );
                }
                for i in 0..self.nb_planes {
                    copy_plane(
                        &mut self.temp[i],
                        self.stride[i].max(0) as usize,
                        &in_planes[i],
                        in_linesize[i],
                        self.stride[i].max(0) as usize,
                        self.planeheight[i].max(0) as usize,
                    );
                }
                self.occupied = true;
                len -= 1;
                out += 1;
            }
            if len == 1 && self.occupied {
                len -= 1;
                self.occupied = false;
            }
        }
        self.nskip_fields = len;
        for i in 0..out {
            let pts = if self.start_time == AV_NOPTS_VALUE {
                0
            } else {
                self.start_time
            } + av_rescale(self.out_count, i64::from(self.ts_unit.num), i64::from(self.ts_unit.den));
            self.out_count += 1;
            let fr = self.snapshot(i, pts, link.time_base);
            self.pending.push_back(fr);
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

impl DetelecineFilter {
    /// Extra frames produced by a `filter_frame` call (upstream can emit two).
    pub fn drain(&mut self) -> Vec<AVFrame> {
        self.pending.drain(..).collect()
    }
}

// ============================================================= avectorscope
//
// libavfilter/avf_avectorscope.c

const VS_MODE_LISSAJOUS: i32 = 0;
const VS_MODE_LISSAJOUS_XY: i32 = 1;
const VS_MODE_POLAR: i32 = 2;
const VS_DRAW_DOT: i32 = 0;
const VS_DRAW_LINE: i32 = 1;
const VS_DRAW_AALINE: i32 = 2;
const VS_SCALE_LIN: i32 = 0;
const VS_SCALE_SQRT: i32 = 1;
const VS_SCALE_CBRT: i32 = 2;
const VS_SCALE_LOG: i32 = 3;

/// `FFSIGN()` (libavutil/common.h): 1 for positive, -1 otherwise (so 0 is -1).
fn ffsign(a: f32) -> f32 {
    if a > 0.0 { 1.0 } else { -1.0 }
}

/// C's `double -> unsigned` conversion as compiled on x86-64 (`cvttsd2si` to
/// i64, then truncate). In-range values are exact; out-of-range values
/// follow the hardware instead of the C undefined behaviour.
fn to_u32(v: f64) -> u32 {
    (v as i64) as u32
}

/// One packed sample of `avectorscope`'s S16/FLT input.
fn vs_read_sample(format: i32, raw: &[u8], i: usize) -> f32 {
    if format == AV_SAMPLE_FMT_S16 {
        let v = i16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        f32::from(v) / f32::from(i16::MAX)
    } else {
        f32::from_le_bytes([
            raw[i * 4],
            raw[i * 4 + 1],
            raw[i * 4 + 2],
            raw[i * 4 + 3],
        ])
    }
}

/// `avf_avectorscope.c` - convert input audio to a vectorscope video output.
pub struct AudioVectorScopeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w: i32,
    pub h: i32,
    pub mode: i32,
    pub draw: i32,
    pub scale: i32,
    pub contrast: [i32; 4],
    pub fade: [i32; 4],
    pub zoom: f64,
    pub swap: bool,
    pub mirror: i32,
    pub frame_rate: AVRational,
    nb_samples: usize,
    prev_x: u32,
    prev_y: u32,
    hw: i32,
    hh: i32,
    /// Persistent scope picture (upstream `s->outpicref`).
    outpic: Option<Vec<u8>>,
    /// Buffered packed input samples.
    fifo: Vec<u8>,
    channels: usize,
    sample_format: i32,
    bps: usize,
    pending: std::collections::VecDeque<AVFrame>,
    time_base: AVRational,
    out_time_base: AVRational,
    sample_rate: i32,
    next_pts: i64,
    pts_init: bool,
}

impl AudioVectorScopeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLT],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_VIDEO,
                &[rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA],
            )],
            w: 400,
            h: 400,
            mode: VS_MODE_LISSAJOUS,
            draw: VS_DRAW_DOT,
            scale: VS_SCALE_LIN,
            contrast: [40, 160, 80, 255],
            fade: [15, 10, 5, 5],
            zoom: 1.0,
            swap: true,
            mirror: 0,
            frame_rate: AVRational::new(25, 1),
            nb_samples: 0,
            prev_x: 0,
            prev_y: 0,
            hw: 0,
            hh: 0,
            outpic: None,
            fifo: Vec::new(),
            channels: 0,
            sample_format: -1,
            bps: 0,
            pending: std::collections::VecDeque::new(),
            time_base: AVRational::new(0, 1),
            out_time_base: AVRational::new(1, 25),
            sample_rate: 0,
            next_pts: 0,
            pts_init: false,
        };
        walk_opts(
            args,
            &[
                "mode", "rate", "size", "rc", "gc", "bc", "ac", "rf", "gf", "bf", "af", "zoom",
                "draw", "scale", "swap", "mirror",
            ],
            |key, val| match key {
                "mode" | "m" => {
                    s.mode = parse_int_named(
                        val,
                        &[("lissajous", 0), ("lissajous_xy", 1), ("polar", 2)],
                        0.0,
                        2.0,
                    )? as i32;
                    Ok(())
                }
                "rate" | "r" => {
                    s.frame_rate = av_parse_video_rate(&strip_quotes(val))?;
                    Ok(())
                }
                "size" | "s" => {
                    let (w, h) = av_parse_video_size(&strip_quotes(val))?;
                    s.w = w;
                    s.h = h;
                    Ok(())
                }
                "rc" => {
                    s.contrast[0] = parse_int_opt(val, 0.0, 255.0)? as i32;
                    Ok(())
                }
                "gc" => {
                    s.contrast[1] = parse_int_opt(val, 0.0, 255.0)? as i32;
                    Ok(())
                }
                "bc" => {
                    s.contrast[2] = parse_int_opt(val, 0.0, 255.0)? as i32;
                    Ok(())
                }
                "ac" => {
                    s.contrast[3] = parse_int_opt(val, 0.0, 255.0)? as i32;
                    Ok(())
                }
                "rf" => {
                    s.fade[0] = parse_int_opt(val, 0.0, 255.0)? as i32;
                    Ok(())
                }
                "gf" => {
                    s.fade[1] = parse_int_opt(val, 0.0, 255.0)? as i32;
                    Ok(())
                }
                "bf" => {
                    s.fade[2] = parse_int_opt(val, 0.0, 255.0)? as i32;
                    Ok(())
                }
                "af" => {
                    s.fade[3] = parse_int_opt(val, 0.0, 255.0)? as i32;
                    Ok(())
                }
                "zoom" => {
                    s.zoom = parse_double_opt(val, 0.0, 10.0)?;
                    Ok(())
                }
                "draw" => {
                    s.draw = parse_int_named(
                        val,
                        &[("dot", 0), ("line", 1), ("aaline", 2)],
                        0.0,
                        2.0,
                    )? as i32;
                    Ok(())
                }
                "scale" => {
                    s.scale = parse_int_named(
                        val,
                        &[("lin", 0), ("sqrt", 1), ("cbrt", 2), ("log", 3)],
                        0.0,
                        3.0,
                    )? as i32;
                    Ok(())
                }
                "swap" => {
                    s.swap = parse_bool_opt(val)?;
                    Ok(())
                }
                "mirror" => {
                    s.mirror = parse_int_named(
                        val,
                        &[("none", 0), ("x", 1), ("y", 2), ("xy", 3)],
                        0.0,
                        3.0,
                    )? as i32;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(Box::new(s))
    }

    fn draw_dot(&mut self, x: u32, y: u32, value: i32) {
        let (x, y) = if self.zoom > 1.0 {
            if y >= self.h as u32 || x >= self.w as u32 {
                return;
            }
            (x, y)
        } else {
            (x.min((self.w - 1) as u32), y.min((self.h - 1) as u32))
        };
        let linesize = (self.w * 4) as usize;
        let pic = self.outpic.as_mut().unwrap();
        let o = y as usize * linesize + x as usize * 4;
        for k in 0..4 {
            let v = (i32::from(pic[o + k]) + self.contrast[k]).min(value);
            pic[o + k] = v as u8;
        }
    }

    fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let mut x0 = x0;
        let mut y0 = y0;
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = (y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = (if dx > dy { dx } else { -dy }) / 2;
        loop {
            self.draw_dot(x0 as u32, y0 as u32, 255);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = err;
            if e2 > -dx {
                err -= dy;
                x0 += sx;
            }
            if e2 < dy {
                err += dx;
                y0 += sy;
            }
        }
    }

    fn draw_aaline(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let mut x0 = x0;
        let mut y0 = y0;
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut dx = (x1 - x0).abs();
        let mut dy = (y1 - y0).abs();
        let mut err = dx * dx + dy * dy;
        let e2const = if err == 0 { 1 } else { 0xffffff / (dx + dy) };
        dx *= e2const;
        dy *= e2const;
        err = dx - dy;
        loop {
            self.draw_dot(x0 as u32, y0 as u32, 255 - ((err - dx + dy).abs() >> 16));
            let e2 = err;
            let x2 = x0;
            if 2 * e2 >= -dx {
                if x0 == x1 {
                    break;
                }
                if e2 + dy < 0xff0000 {
                    self.draw_dot(x0 as u32, (y0 + sy) as u32, 255 - ((e2 + dy) >> 16));
                }
                err -= dy;
                x0 += sx;
            }
            if 2 * e2 <= dy {
                if y0 == y1 {
                    break;
                }
                if dx - e2 < 0xff0000 {
                    self.draw_dot((x2 + sx) as u32, y0 as u32, 255 - ((dx - e2) >> 16));
                }
                err += dx;
                y0 += sy;
            }
        }
    }

    /// `fade()` from `avf_avectorscope.c` (slice count 1).
    fn fade_picture(&mut self) {
        let linesize = (self.w * 4) as usize;
        let h = self.h.max(0) as usize;
        let pic = self.outpic.as_mut().unwrap();
        if self.fade[0] == 255 && self.fade[1] == 255 && self.fade[2] == 255 {
            for i in 0..h {
                pic[i * linesize..i * linesize + linesize].fill(0);
            }
            return;
        }
        if self.fade[0] != 0 || self.fade[1] != 0 || self.fade[2] != 0 {
            for i in 0..h {
                let row = &mut pic[i * linesize..i * linesize + linesize];
                for j in (0..self.w.max(0) as usize * 4).step_by(4) {
                    for k in 0..4 {
                        if row[j + k] != 0 {
                            row[j + k] = (i32::from(row[j + k]) - self.fade[k]).max(0) as u8;
                        }
                    }
                }
            }
        }
    }

    /// Process one `nb_samples` block of packed samples.
    fn produce(&mut self, block: &[u8]) {
        if self.outpic.is_none() {
            self.outpic = Some(vec![0u8; (self.w * self.h * 4) as usize]);
        }
        self.fade_picture();
        let ns = self.nb_samples;
        let mut samples = Vec::with_capacity(ns * 2);
        for i in 0..ns * 2 {
            samples.push(vs_read_sample(self.sample_format, block, i));
        }
        let mut zoom = self.zoom;
        if zoom < 1.0 {
            let mut max = 0f32;
            for i in 0..ns * 2 {
                max = max.max(samples[i].abs());
            }
            match self.scale {
                VS_SCALE_SQRT => max = max.sqrt(),
                VS_SCALE_CBRT => max = max.cbrt(),
                VS_SCALE_LOG => max = (1.0 + max).ln() / 2f32.ln(),
                _ => {}
            }
            if max > 0.0 {
                zoom = 1.0 / f64::from(max);
            }
        }
        let hw = self.hw;
        let hh = self.hh;
        let mut prev_x = self.prev_x;
        let mut prev_y = self.prev_y;
        let (mut x, mut y) = (0u32, 0u32);
        for i in 0..ns {
            let mut src = [samples[i * 2], samples[i * 2 + 1]];
            match self.scale {
                VS_SCALE_SQRT => {
                    src[0] = ffsign(src[0]) * src[0].abs().sqrt();
                    src[1] = ffsign(src[1]) * src[1].abs().sqrt();
                }
                VS_SCALE_CBRT => {
                    src[0] = ffsign(src[0]) * src[0].abs().cbrt();
                    src[1] = ffsign(src[1]) * src[1].abs().cbrt();
                }
                VS_SCALE_LOG => {
                    src[0] = ffsign(src[0]) * (1.0 + src[0].abs()).ln() / 2f32.ln();
                    src[1] = ffsign(src[1]) * (1.0 + src[1].abs()).ln() / 2f32.ln();
                }
                _ => {}
            }
            if self.mirror & 1 != 0 {
                src[0] = -src[0];
            }
            if self.mirror & 2 != 0 {
                src[1] = -src[1];
            }
            if self.swap {
                src.swap(0, 1);
            }
            // The C coordinate expressions mix float sources with the double
            // `zoom`, so the arithmetic below reproduces the exact promotions.
            if self.mode == VS_MODE_LISSAJOUS {
                x = to_u32((f64::from(src[1] - src[0]) * zoom / 2.0 + 1.0) * f64::from(hw));
                y = to_u32((1.0 - f64::from(src[0] + src[1]) * zoom / 2.0) * f64::from(hh));
            } else if self.mode == VS_MODE_LISSAJOUS_XY {
                x = to_u32((f64::from(src[1]) * zoom + 1.0) * f64::from(hw));
                y = to_u32((f64::from(src[0]) * zoom + 1.0) * f64::from(hh));
            } else {
                let sx = (f64::from(src[1]) * zoom) as f32;
                let sy = (f64::from(src[0]) * zoom) as f32;
                let cx = sx * (1.0 - 0.5 * sy * sy).sqrt();
                let cy = sy * (1.0 - 0.5 * sx * sx).sqrt();
                let t = hw as f32 * ffsign(cx + cy) * (cx - cy);
                x = to_u32(f64::from(hw) + f64::from(t) * 0.7);
                y = to_u32(f64::from(self.h) - f64::from(self.h as f32 * (cx + cy).abs()) * 0.7);
            }
            if self.draw == VS_DRAW_DOT {
                self.draw_dot(x, y, 255);
            } else if self.draw == VS_DRAW_LINE {
                self.draw_line(x as i32, y as i32, prev_x as i32, prev_y as i32);
            } else {
                self.draw_aaline(x as i32, y as i32, prev_x as i32, prev_y as i32);
            }
            prev_x = x;
            prev_y = y;
        }
        self.prev_x = x;
        self.prev_y = y;

        let pic = self.outpic.as_ref().unwrap().clone();
        let mut out = AVFrame::new();
        out.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
        out.width = self.w;
        out.height = self.h;
        out.sample_aspect_ratio = AVRational::new(1, 1);
        out.linesize[0] = self.w * 4;
        out.buf[0] = Some(AVBuffer::from_bytes(&pic));
        out.pts = av_rescale_q(self.next_pts, self.time_base, self.out_time_base);
        out.duration = 1;
        self.next_pts += ns as i64;
        self.pending.push_back(out);
    }
}

impl FilterInstance for AudioVectorScopeFilter {
    fn name(&self) -> &str {
        "avectorscope"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        match link.format {
            AV_SAMPLE_FMT_S16 => {
                self.bps = 2;
            }
            AV_SAMPLE_FMT_FLT => {
                self.bps = 4;
            }
            _ => return Err(EINVAL),
        }
        self.sample_format = link.format;
        self.channels = link.channels.max(1) as usize;
        self.nb_samples = av_rescale(
            i64::from(link.sample_rate),
            i64::from(self.frame_rate.den),
            i64::from(self.frame_rate.num),
        )
        .max(1) as usize;
        self.time_base = link.time_base;
        self.sample_rate = link.sample_rate;
        self.out_time_base = av_inv_q(self.frame_rate);
        self.hw = self.w / 2;
        self.hh = if self.mode == VS_MODE_POLAR { self.h - 1 } else { self.h / 2 };
        self.prev_x = self.hw as u32;
        self.prev_y = self.hh as u32;
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || frame.format != self.sample_format {
            return Err(EINVAL);
        }
        if !self.pts_init {
            self.next_pts = frame.pts;
            self.pts_init = true;
        }
        let ns = frame.nb_samples.max(0) as usize;
        let plane = frame.plane(0);
        self.fifo
            .extend_from_slice(&plane[..ns * self.channels * self.bps]);
        let block = self.nb_samples * self.channels * self.bps;
        while self.fifo.len() >= block {
            let chunk: Vec<u8> = self.fifo.drain(..block).collect();
            self.produce(&chunk);
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

impl AudioVectorScopeFilter {
    /// EOF remainder: `ff_inlink_consume_samples` hands out the partial block.
    pub fn drain(&mut self) -> Vec<AVFrame> {
        let block = self.nb_samples * self.channels * self.bps;
        if !self.fifo.is_empty() && block > 0 {
            // Process the remainder with the block length clamped to what is
            // buffered (the C filter_frame uses in->nb_samples).
            let chunk: Vec<u8> = self.fifo.drain(..).collect();
            let ns = chunk.len() / (self.channels * self.bps).max(1);
            let saved = self.nb_samples;
            self.nb_samples = ns.max(1);
            self.produce(&chunk);
            self.nb_samples = saved;
        }
        self.pending.drain(..).collect()
    }
}

// ====================================================================== aiir
//
// libavfilter/af_aiir.c

/// `BiquadContext`.
#[derive(Clone, Copy, Default)]
struct Biquad {
    a: [f64; 3],
    b: [f64; 3],
    w1: f64,
    w2: f64,
}

/// `IIRChannel`.
struct IirChannel {
    nb_ab: [i32; 2],
    ab: [Vec<f64>; 2],
    g: f64,
    cache: [Vec<f64>; 2],
    fir: f64,
    biquads: Vec<Biquad>,
    clippings: i32,
}

impl Default for IirChannel {
    fn default() -> Self {
        Self {
            nb_ab: [0; 2],
            ab: [Vec::new(), Vec::new()],
            g: 0.0,
            cache: [Vec::new(), Vec::new()],
            fir: 0.0,
            biquads: Vec::new(),
            clippings: 0,
        }
    }
}

/// Sample kind of the processing template instantiation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Smp {
    Dbl,
    Flt,
    S32,
    S16,
}

impl Smp {
    fn read(self, s: &[u8], i: usize) -> f64 {
        match self {
            Smp::Dbl => read_f64(s, i),
            Smp::Flt => f64::from(read_f32(s, i)),
            Smp::S32 => f64::from(i32::from_le_bytes([
                s[i * 4],
                s[i * 4 + 1],
                s[i * 4 + 2],
                s[i * 4 + 3],
            ])),
            Smp::S16 => f64::from(i16::from_le_bytes([s[i * 2], s[i * 2 + 1]])),
        }
    }
    fn write(self, s: &mut [u8], i: usize, v: f64) {
        match self {
            Smp::Dbl => write_f64(s, i, v),
            Smp::Flt => write_f32(s, i, v as f32),
            Smp::S32 => s[i * 4..i * 4 + 4].copy_from_slice(&(v as i32).to_le_bytes()),
            Smp::S16 => s[i * 2..i * 2 + 2].copy_from_slice(&(v as i16).to_le_bytes()),
        }
    }
    /// The `min`/`max` clipping bounds of `IIR_CH` (`None` = no clipping).
    fn clip(self) -> Option<(f64, f64)> {
        match self {
            Smp::Dbl | Smp::Flt => None,
            Smp::S32 => Some((f64::from(i32::MIN), f64::from(i32::MAX))),
            Smp::S16 => Some((f64::from(i16::MIN), f64::from(i16::MAX))),
        }
    }
}

/// `af_aiir.c` options (the AVOption table of the `aiir` filter).
#[derive(Clone)]
pub struct IirOptions {
    pub a_str: String,
    pub b_str: String,
    pub g_str: String,
    pub dry_gain: f64,
    pub wet_gain: f64,
    pub format: i32,
    pub process: i32,
    pub precision: i32,
    pub normalize: bool,
    pub mix: f64,
    pub response: bool,
    pub ir_channel: i32,
    pub w: i32,
    pub h: i32,
    pub rate: AVRational,
}

impl Default for IirOptions {
    fn default() -> Self {
        Self {
            a_str: "1+0i 1-0i".to_string(),
            b_str: "1+0i 1-0i".to_string(),
            g_str: "1|1".to_string(),
            dry_gain: 1.0,
            wet_gain: 1.0,
            format: 1,
            process: 1,
            precision: 0,
            normalize: true,
            mix: 1.0,
            response: false,
            ir_channel: 0,
            w: 1280,
            h: 720,
            rate: AVRational::new(25, 1),
        }
    }
}

/// `af_aiir.c` - apply an IIR filter with supplied coefficients.
pub struct AudioIirFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub opts: IirOptions,
    sample_format: i32,
    smp: Smp,
    channels: Vec<IirChannel>,
}

impl AudioIirFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut o = IirOptions::default();
        walk_opts(
            args,
            &[
                "zeros", "poles", "gains", "dry", "wet", "format", "process", "precision",
                "normalize", "mix", "response", "channel", "size", "rate",
            ],
            |key, val| match key {
                "zeros" | "z" => {
                    o.b_str = strip_quotes(val);
                    Ok(())
                }
                "poles" | "p" => {
                    o.a_str = strip_quotes(val);
                    Ok(())
                }
                "gains" | "k" => {
                    o.g_str = strip_quotes(val);
                    Ok(())
                }
                "dry" => {
                    o.dry_gain = parse_double_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "wet" => {
                    o.wet_gain = parse_double_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "format" | "f" => {
                    o.format = parse_int_named(
                        val,
                        &[
                            ("ll", -2),
                            ("sf", -1),
                            ("tf", 0),
                            ("zp", 1),
                            ("pr", 2),
                            ("pd", 3),
                            ("sp", 4),
                        ],
                        -2.0,
                        4.0,
                    )? as i32;
                    Ok(())
                }
                "process" | "r" => {
                    o.process = parse_int_named(
                        val,
                        &[("d", 0), ("s", 1), ("p", 2)],
                        0.0,
                        2.0,
                    )? as i32;
                    Ok(())
                }
                "precision" | "e" => {
                    o.precision = parse_int_named(
                        val,
                        &[("dbl", 0), ("flt", 1), ("i32", 2), ("i16", 3)],
                        0.0,
                        3.0,
                    )? as i32;
                    Ok(())
                }
                "normalize" | "n" => {
                    o.normalize = parse_bool_opt(val)?;
                    Ok(())
                }
                "mix" => {
                    o.mix = parse_double_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "response" => {
                    o.response = parse_bool_opt(val)?;
                    Ok(())
                }
                "channel" => {
                    o.ir_channel = parse_int_opt(val, 0.0, 1024.0)? as i32;
                    Ok(())
                }
                "size" => {
                    let (w, h) = av_parse_video_size(&strip_quotes(val))?;
                    o.w = w;
                    o.h = h;
                    Ok(())
                }
                "rate" => {
                    o.rate = av_parse_video_rate(&strip_quotes(val))?;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        // init(): precision -> sample format.
        let (sample_format, smp) = match o.precision {
            0 => (AV_SAMPLE_FMT_DBLP, Smp::Dbl),
            1 => (AV_SAMPLE_FMT_FLTP, Smp::Flt),
            2 => (AV_SAMPLE_FMT_S32P, Smp::S32),
            3 => (AV_SAMPLE_FMT_S16P, Smp::S16),
            _ => return Err(rustmpeg_util::error::AVERROR_BUG),
        };
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[sample_format],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[sample_format],
            )],
            opts: o,
            sample_format,
            smp,
            channels: Vec::new(),
        }))
    }

    /// `config_output()`: coefficient setup. Runs once per configuration.
    pub fn configure_iir(&mut self, link: &Link) -> Result<(), i32> {
        let nch = link.channels.max(0) as usize;
        self.channels = (0..nch).map(|_| IirChannel::default()).collect();
        self.read_gains(&self.opts.g_str.clone(), nch)?;
        self.read_channels(nch, &self.opts.a_str.clone(), 0)?;
        self.read_channels(nch, &self.opts.b_str.clone(), 1)?;
        let mut format = self.opts.format;
        let process = self.opts.process;
        if format == -1 {
            self.convert_sf2tf(nch);
            format = 0;
        } else if format == 2 {
            self.convert_pr2zp(nch);
        } else if format == 3 {
            self.convert_pd2zp(nch);
        } else if format == 4 {
            self.convert_sp2zp(nch);
        }
        if format > 0 {
            self.check_stability(nch);
        }
        // response video pad: not modelled (documented limit).
        if format > 0 && process == 0 {
            self.convert_zp2tf(nch)?;
        } else if format == -2 && process > 0 {
            return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME);
        } else if format <= 0 && process == 1 {
            return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME);
        } else if format <= 0 && process == 2 {
            return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME);
        } else if format > 0 && process == 1 {
            self.decompose_zp2biquads(nch)?;
        } else if format > 0 && process == 2 {
            self.decompose_zp2biquads(nch)?;
            self.convert_serial2parallel(nch);
        }
        if format == -2 {
            for ch in 0..nch {
                if self.channels[ch].nb_ab[0] != self.channels[ch].nb_ab[1] + 1 {
                    return Err(EINVAL);
                }
            }
        }
        if format == 0 {
            let normalize = self.opts.normalize;
            for ch in 0..nch {
                let nb_a = self.channels[ch].nb_ab[0] as usize;
                let nb_b = self.channels[ch].nb_ab[1] as usize;
                for i in 1..nb_a {
                    self.channels[ch].ab[0][i] /= self.channels[ch].ab[0][0];
                }
                self.channels[ch].ab[0][0] = 1.0;
                for i in 0..nb_b {
                    self.channels[ch].ab[1][i] *= self.channels[ch].g;
                }
                normalize_coeffs(&mut self.channels[ch], normalize);
            }
        }
        self.opts.format = format;
        Ok(())
    }

    /// `read_gains()`.
    fn read_gains(&mut self, item_str: &str, nb_items: usize) -> Result<(), i32> {
        let toks = strtok_all(item_str, &['|']);
        let mut prev: Option<&str> = None;
        for i in 0..nb_items {
            let arg = toks.get(i).copied().or(prev).ok_or(EINVAL)?;
            let mut g = 0f64;
            if rustmpeg_util::avsscanf::av_sscanf(
                arg,
                "%lf",
                &mut [rustmpeg_util::avsscanf::SscanfDst::F64(&mut g)],
            ) != 1
                || !g.is_finite()
            {
                return Err(EINVAL);
            }
            self.channels[i].g = g;
            prev = Some(arg);
        }
        Ok(())
    }

    /// `read_channels()` for one of the two coefficient lists.
    fn read_channels(&mut self, channels: usize, item_str: &str, ab: usize) -> Result<(), i32> {
        let format = self.opts.format;
        let toks = strtok_all(item_str, &['|']);
        let mut prev: Option<String> = None;
        for i in 0..channels {
            let arg = toks
                .get(i)
                .map(|s| (*s).to_string())
                .or_else(|| prev.clone())
                .ok_or(EINVAL)?;
            let mut nb = 1i32;
            for c in arg.bytes() {
                if c == b'|' {
                    break;
                }
                if c == b' ' {
                    nb += 1;
                }
            }
            let iir = &mut self.channels[i];
            iir.nb_ab[ab] = nb;
            iir.cache[ab] = vec![0.0; (nb + 1) as usize];
            iir.ab[ab] = vec![0.0; nb as usize * (usize::from(format != 0) + 1)];
            if format > 0 {
                read_zp_coefficients(&arg, nb as usize, &mut iir.ab[ab], format)?;
            } else {
                read_tf_coefficients(&arg, nb as usize, &mut iir.ab[ab])?;
            }
            prev = Some(arg);
        }
        Ok(())
    }

    fn convert_zp2tf(&mut self, channels: usize) -> Result<(), i32> {
        let normalize = self.opts.normalize;
        for ch in 0..channels {
            let iir = &mut self.channels[ch];
            let nb0 = iir.nb_ab[0] as usize;
            let nb1 = iir.nb_ab[1] as usize;
            let mut topc = vec![0.0f64; (nb1 + 1) * 2];
            let mut botc = vec![0.0f64; (nb0 + 1) * 2];
            expand(&iir.ab[0], nb0, &mut botc)?;
            expand(&iir.ab[1], nb1, &mut topc)?;
            let mut j = 0usize;
            for i in (0..=nb1).rev() {
                iir.ab[1][j] = topc[2 * i];
                j += 1;
            }
            iir.nb_ab[1] += 1;
            let mut j = 0usize;
            for i in (0..=nb0).rev() {
                iir.ab[0][j] = botc[2 * i];
                j += 1;
            }
            iir.nb_ab[0] += 1;
            normalize_coeffs(iir, normalize);
        }
        Ok(())
    }

    fn decompose_zp2biquads(&mut self, channels: usize) -> Result<(), i32> {
        let normalize = self.opts.normalize;
        for ch in 0..channels {
            let iir = &mut self.channels[ch];
            let mut nb_biquads = (iir.nb_ab[0].max(iir.nb_ab[1]) + 1) / 2;
            iir.biquads = vec![Biquad::default(); nb_biquads.max(0) as usize];
            let mut current_biquad = 0usize;
            while nb_biquads > 0 {
                nb_biquads -= 1;
                let mut outmost_pole = (-1i32, -1i32);
                let mut nearest_zero = (-1i32, -1i32);
                let mut zeros = [0f64; 4];
                let mut poles = [0f64; 4];
                let mut b = [0f64; 6];
                let mut a = [0f64; 6];
                let mut min_distance = f64::MAX;
                let mut max_mag = 0f64;
                for i in 0..iir.nb_ab[0] as usize {
                    if iir.ab[0][2 * i].is_nan() || iir.ab[0][2 * i + 1].is_nan() {
                        continue;
                    }
                    let mag = iir.ab[0][2 * i].hypot(iir.ab[0][2 * i + 1]);
                    if mag > max_mag {
                        max_mag = mag;
                        outmost_pole.0 = i as i32;
                    }
                }
                for i in 0..iir.nb_ab[0] as usize {
                    if iir.ab[0][2 * i].is_nan() || iir.ab[0][2 * i + 1].is_nan() {
                        continue;
                    }
                    let oa = outmost_pole.0.max(0) as usize;
                    if iir.ab[0][2 * i] == iir.ab[0][2 * oa]
                        && iir.ab[0][2 * i + 1] == -iir.ab[0][2 * oa + 1]
                    {
                        outmost_pole.1 = i as i32;
                        break;
                    }
                }
                if outmost_pole.0 < 0 || outmost_pole.1 < 0 {
                    return Err(EINVAL);
                }
                for i in 0..iir.nb_ab[1] as usize {
                    if iir.ab[1][2 * i].is_nan() || iir.ab[1][2 * i + 1].is_nan() {
                        continue;
                    }
                    let oa = outmost_pole.0 as usize;
                    let distance = (iir.ab[0][2 * oa] - iir.ab[1][2 * i])
                        .hypot(iir.ab[0][2 * oa + 1] - iir.ab[1][2 * i + 1]);
                    if distance < min_distance {
                        min_distance = distance;
                        nearest_zero.0 = i as i32;
                    }
                }
                for i in 0..iir.nb_ab[1] as usize {
                    if iir.ab[1][2 * i].is_nan() || iir.ab[1][2 * i + 1].is_nan() {
                        continue;
                    }
                    let nz = nearest_zero.0.max(0) as usize;
                    if iir.ab[1][2 * i] == iir.ab[1][2 * nz]
                        && iir.ab[1][2 * i + 1] == -iir.ab[1][2 * nz + 1]
                    {
                        nearest_zero.1 = i as i32;
                        break;
                    }
                }
                if nearest_zero.0 < 0 || nearest_zero.1 < 0 {
                    return Err(EINVAL);
                }
                let opa = outmost_pole.0 as usize;
                let opb = outmost_pole.1 as usize;
                let nza = nearest_zero.0 as usize;
                let nzb = nearest_zero.1 as usize;
                poles[0] = iir.ab[0][2 * opa];
                poles[1] = iir.ab[0][2 * opa + 1];
                zeros[0] = iir.ab[1][2 * nza];
                zeros[1] = iir.ab[1][2 * nza + 1];
                if nza == nzb && opa == opb {
                    zeros[2] = 0.0;
                    zeros[3] = 0.0;
                    poles[2] = 0.0;
                    poles[3] = 0.0;
                } else {
                    poles[2] = iir.ab[0][2 * opb];
                    poles[3] = iir.ab[0][2 * opb + 1];
                    zeros[2] = iir.ab[1][2 * nzb];
                    zeros[3] = iir.ab[1][2 * nzb + 1];
                }
                expand(&zeros, 2, &mut b)?;
                expand(&poles, 2, &mut a)?;
                iir.ab[0][2 * opa] = f64::NAN;
                iir.ab[0][2 * opa + 1] = f64::NAN;
                iir.ab[0][2 * opb] = f64::NAN;
                iir.ab[0][2 * opb + 1] = f64::NAN;
                iir.ab[1][2 * nza] = f64::NAN;
                iir.ab[1][2 * nza + 1] = f64::NAN;
                iir.ab[1][2 * nzb] = f64::NAN;
                iir.ab[1][2 * nzb + 1] = f64::NAN;
                let biq = &mut iir.biquads[current_biquad];
                biq.a[0] = 1.0;
                biq.a[1] = a[2] / a[4];
                biq.a[2] = a[0] / a[4];
                biq.b[0] = b[4] / a[4];
                biq.b[1] = b[2] / a[4];
                biq.b[2] = b[0] / a[4];
                if normalize && (biq.b[0] + biq.b[1] + biq.b[2]).abs() > 1e-6 {
                    let factor = (biq.a[0] + biq.a[1] + biq.a[2])
                        / (biq.b[0] + biq.b[1] + biq.b[2]);
                    biq.b[0] *= factor;
                    biq.b[1] *= factor;
                    biq.b[2] *= factor;
                }
                let gg = if current_biquad != 0 { 1.0 } else { iir.g };
                biq.b[0] *= gg;
                biq.b[1] *= gg;
                biq.b[2] *= gg;
                current_biquad += 1;
            }
        }
        Ok(())
    }

    fn convert_serial2parallel(&mut self, channels: usize) {
        for ch in 0..channels {
            let iir = &mut self.channels[ch];
            let nb_biquads = (iir.nb_ab[0].max(iir.nb_ab[1]) + 1) / 2;
            let length = (nb_biquads * 2 + 1) as usize;
            let mut impulse = vec![0f64; length];
            let mut y = vec![0f64; length];
            let mut resp = vec![0f64; length];
            let mut m = vec![0f64; (length - 1) * nb_biquads.max(0) as usize * 2];
            impulse[0] = 1.0;
            for n in 0..nb_biquads as usize {
                let biq = iir.biquads[n];
                if n == 0 {
                    biquad_process(
                        &impulse,
                        &mut y,
                        length,
                        biq.b[0],
                        biq.b[1],
                        biq.b[2],
                        biq.a[1],
                        biq.a[2],
                    );
                } else {
                    biquad_process_inplace(
                        &mut y,
                        length,
                        biq.b[0],
                        biq.b[1],
                        biq.b[2],
                        biq.a[1],
                        biq.a[2],
                    );
                }
            }
            for n in 0..nb_biquads as usize {
                let biq = iir.biquads[n];
                biquad_process(
                    &impulse,
                    &mut resp,
                    length - 1,
                    1.0,
                    0.0,
                    0.0,
                    biq.a[1],
                    biq.a[2],
                );
                let w = n * 2 * (length - 1);
                m[w..w + (length - 1)].copy_from_slice(&resp[..length - 1]);
                let w2 = w + length;
                m[w2..w2 + (length - 2)].copy_from_slice(&resp[..length - 2]);
                resp.fill(0.0);
            }
            let vector = y[1..].to_vec();
            let mut sol_y = impulse[1..].to_vec();
            let mut sol_x = vec![0f64; length - 1];
            let mut lu = vec![0f64; (length - 1) * (length - 1)];
            solve(&m, &vector, length - 1, &mut sol_y, &mut sol_x, &mut lu);
            iir.fir = y[0];
            for n in 0..nb_biquads as usize {
                iir.biquads[n].b[0] = 0.0;
                iir.biquads[n].b[1] = sol_x[n * 2];
                iir.biquads[n].b[2] = sol_x[n * 2 + 1];
            }
        }
    }

    fn convert_pr2zp(&mut self, channels: usize) {
        for ch in 0..channels {
            let iir = &mut self.channels[ch];
            for ab in 0..2 {
                for n in 0..iir.nb_ab[ab] as usize {
                    let rr = iir.ab[ab][2 * n];
                    let angle = iir.ab[ab][2 * n + 1];
                    iir.ab[ab][2 * n] = rr * angle.cos();
                    iir.ab[ab][2 * n + 1] = rr * angle.sin();
                }
            }
        }
    }

    fn convert_pd2zp(&mut self, channels: usize) {
        for ch in 0..channels {
            let iir = &mut self.channels[ch];
            for ab in 0..2 {
                for n in 0..iir.nb_ab[ab] as usize {
                    let rr = iir.ab[ab][2 * n];
                    let angle = std::f64::consts::PI * iir.ab[ab][2 * n + 1] / 180.0;
                    iir.ab[ab][2 * n] = rr * angle.cos();
                    iir.ab[ab][2 * n + 1] = rr * angle.sin();
                }
            }
        }
    }

    fn convert_sp2zp(&mut self, channels: usize) {
        for ch in 0..channels {
            let iir = &mut self.channels[ch];
            for ab in 0..2 {
                for n in 0..iir.nb_ab[ab] as usize {
                    let sr = iir.ab[ab][2 * n];
                    let si = iir.ab[ab][2 * n + 1];
                    iir.ab[ab][2 * n] = sr.exp() * si.cos();
                    iir.ab[ab][2 * n + 1] = sr.exp() * si.sin();
                }
            }
        }
    }

    fn convert_sf2tf(&mut self, channels: usize) {
        for ch in 0..channels {
            let iir = &mut self.channels[ch];
            for ab in 0..2 {
                let nb = iir.nb_ab[ab] as usize;
                let temp = iir.ab[ab][..nb].to_vec();
                for n in 0..nb {
                    iir.ab[ab][n] = coef_sf2zf(&temp, nb as i32 - 1, n as i32);
                }
            }
        }
    }

    fn check_stability(&self, channels: usize) {
        for ch in 0..channels {
            let iir = &self.channels[ch];
            for n in 0..iir.nb_ab[0] as usize {
                let pr = iir.ab[0][2 * n].hypot(iir.ab[0][2 * n + 1]);
                if pr >= 1.0 {
                    // av_log warning
                    break;
                }
            }
        }
    }

    /// One template instantiation of the processing function.
    fn process_channel(&mut self, ch: usize, src: &[u8], dst: &mut [u8], ns: usize) {
        let smp = self.smp;
        let ig = self.opts.dry_gain;
        let og = self.opts.wet_gain;
        let mix = self.opts.mix;
        let imix = 1.0 - mix;
        let format = self.opts.format;
        let process = self.opts.process;
        let clip = smp.clip();
        let iir = &mut self.channels[ch];
        let g = iir.g;
        if format == -2 {
            // LATTICE_IIR_CH
            let nb_stages = iir.nb_ab[1] as usize;
            let v = iir.ab[0].clone();
            let k = iir.ab[1].clone();
            let x = &mut iir.cache[0];
            for n in 0..ns {
                let inp = smp.read(src, n) * ig;
                let mut out = 0.0;
                let mut n1 = inp;
                for i in (0..nb_stages).rev() {
                    let n0 = n1 - k[i] * x[i];
                    let p0 = n0 * k[i] + x[i];
                    out += p0 * v[i + 1];
                    x[i] = p0;
                    n1 = n0;
                }
                out += n1 * v[0];
                x.copy_within(0..nb_stages, 1);
                x[0] = n1;
                out *= og * g;
                out = out * mix + inp * (1.0 - mix);
                write_clipped(smp, dst, n, out, clip, &mut iir.clippings);
            }
            return;
        }
        match process {
            0 => {
                // IIR_CH
                let nb_a = iir.nb_ab[0] as usize;
                let nb_b = iir.nb_ab[1] as usize;
                let a = iir.ab[0].clone();
                let b = iir.ab[1].clone();
                let (oc_slice, ic_slice) = iir.cache.split_at_mut(1);
                let oc = &mut oc_slice[0];
                let ic = &mut ic_slice[0];
                for n in 0..ns {
                    let mut sample = 0.0;
                    ic.copy_within(0..nb_b.saturating_sub(1), 1);
                    oc.copy_within(0..nb_a.saturating_sub(1), 1);
                    ic[0] = smp.read(src, n) * ig;
                    for x in 0..nb_b {
                        sample += b[x] * ic[x];
                    }
                    for x in 1..nb_a {
                        sample -= a[x] * oc[x];
                    }
                    oc[0] = sample;
                    sample *= og * g;
                    sample = sample * mix + ic[0] * (1.0 - mix);
                    write_clipped(smp, dst, n, sample, clip, &mut iir.clippings);
                }
            }
            1 => {
                // SERIAL_IIR_CH
                let nb_biquads = (iir.nb_ab[0].max(iir.nb_ab[1]) + 1) / 2;
                for i in (0..nb_biquads.max(0) as usize).rev() {
                    let biq = iir.biquads[i];
                    let a1 = -biq.a[1];
                    let a2 = -biq.a[2];
                    let (b0, b1, b2) = (biq.b[0], biq.b[1], biq.b[2]);
                    let mut w1 = biq.w1;
                    let mut w2 = biq.w2;
                    for n in 0..ns {
                        let i0 = ig * if i != 0 { smp.read(dst, n) } else { smp.read(src, n) };
                        let mut o0 = i0 * b0 + w1;
                        w1 = b1 * i0 + w2 + a1 * o0;
                        w2 = b2 * i0 + a2 * o0;
                        o0 *= og * g;
                        o0 = o0 * mix + imix * i0;
                        write_clipped(smp, dst, n, o0, clip, &mut iir.clippings);
                    }
                    iir.biquads[i].w1 = w1;
                    iir.biquads[i].w2 = w2;
                }
            }
            2 => {
                // PARALLEL_IIR_CH
                let nb_biquads = (iir.nb_ab[0].max(iir.nb_ab[1]) + 1) / 2;
                let fir = iir.fir;
                for i in 0..nb_biquads.max(0) as usize {
                    let biq = iir.biquads[i];
                    let a1 = -biq.a[1];
                    let a2 = -biq.a[2];
                    let (b1, b2) = (biq.b[1], biq.b[2]);
                    let mut w1 = biq.w1;
                    let mut w2 = biq.w2;
                    for n in 0..ns {
                        let i0 = ig * smp.read(src, n);
                        let mut o0 = w1;
                        w1 = b1 * i0 + w2 + a1 * o0;
                        w2 = b2 * i0 + a2 * o0;
                        o0 *= og * g;
                        o0 += smp.read(dst, n);
                        write_clipped(smp, dst, n, o0, clip, &mut iir.clippings);
                    }
                    iir.biquads[i].w1 = w1;
                    iir.biquads[i].w2 = w2;
                }
                for n in 0..ns {
                    let v = smp.read(dst, n) + fir * smp.read(src, n);
                    smp.write(dst, n, v);
                    let v = smp.read(dst, n) * mix + imix * smp.read(src, n);
                    smp.write(dst, n, v);
                }
            }
            _ => {}
        }
    }
}

/// Shared tail of every `IIR_CH` macro: clip (when the instantiation does)
/// and store.
fn write_clipped(
    smp: Smp,
    dst: &mut [u8],
    n: usize,
    v: f64,
    clip: Option<(f64, f64)>,
    clippings: &mut i32,
) {
    if let Some((min, max)) = clip {
        if v < min {
            *clippings += 1;
            smp.write(dst, n, min);
            return;
        } else if v > max {
            *clippings += 1;
            smp.write(dst, n, max);
            return;
        }
    }
    smp.write(dst, n, v);
}

/// `expand()` from `af_aiir.c`.
fn expand(pz: &[f64], n: usize, coefs: &mut [f64]) -> Result<(), i32> {
    coefs[2 * n] = 1.0;
    for i in 1..=n {
        for j in n - i..n {
            let re = coefs[2 * (j + 1)] * pz[2 * (i - 1)] - coefs[2 * (j + 1) + 1] * pz[2 * (i - 1) + 1];
            let im = coefs[2 * (j + 1)] * pz[2 * (i - 1) + 1] + pz[2 * (i - 1)] * coefs[2 * (j + 1) + 1];
            coefs[2 * j] -= re;
            coefs[2 * j + 1] -= im;
        }
    }
    for i in 0..=n {
        if coefs[2 * i + 1].abs() > f64::from(f32::EPSILON) {
            return Err(EINVAL);
        }
    }
    Ok(())
}

/// `normalize_coeffs()`.
fn normalize_coeffs(iir: &mut IirChannel, normalize: bool) {
    if !normalize {
        return;
    }
    let mut sum_den = 0.0;
    for i in 0..iir.nb_ab[1] as usize {
        sum_den += iir.ab[1][i];
    }
    if sum_den > 1e-6 {
        let mut sum_num = 0.0;
        for i in 0..iir.nb_ab[0] as usize {
            sum_num += iir.ab[0][i];
        }
        let factor = sum_num / sum_den;
        for i in 0..iir.nb_ab[1] as usize {
            iir.ab[1][i] *= factor;
        }
    }
}

/// `biquad_process()`.
fn biquad_process(
    x: &[f64],
    y: &mut [f64],
    length: usize,
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
) {
    let mut w1 = 0.0;
    let mut w2 = 0.0;
    let a1 = -a1;
    let a2 = -a2;
    for n in 0..length {
        let inp = x[n];
        let out = inp * b0 + w1;
        y[n] = out;
        w1 = b1 * inp + w2 + a1 * out;
        w2 = b2 * inp + a2 * out;
    }
}

/// `biquad_process(x = y, y, ...)`: the C call aliases input and output.
fn biquad_process_inplace(y: &mut [f64], length: usize, b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) {
    let mut w1 = 0.0;
    let mut w2 = 0.0;
    let a1 = -a1;
    let a2 = -a2;
    for n in 0..length {
        let inp = y[n];
        let out = inp * b0 + w1;
        y[n] = out;
        w1 = b1 * inp + w2 + a1 * out;
        w2 = b2 * inp + a2 * out;
    }
}

/// `solve()`: LU decomposition and substitution (in place, `x` output).
fn solve(matrix: &[f64], vector: &[f64], n: usize, y: &mut [f64], x: &mut [f64], lu: &mut [f64]) {
    let mut sum;
    for i in 0..n {
        for j in i..n {
            sum = 0.0;
            for k in 0..i {
                sum += lu[i * n + k] * lu[k * n + j];
            }
            lu[i * n + j] = matrix[j * n + i] - sum;
        }
        for j in i + 1..n {
            sum = 0.0;
            for k in 0..i {
                sum += lu[j * n + k] * lu[k * n + i];
            }
            lu[j * n + i] = (1.0 / lu[i * n + i]) * (matrix[i * n + j] - sum);
        }
    }
    for i in 0..n {
        sum = 0.0;
        for k in 0..i {
            sum += lu[i * n + k] * y[k];
        }
        y[i] = vector[i] - sum;
    }
    for i in (0..n).rev() {
        sum = 0.0;
        for k in i + 1..n {
            sum += lu[i * n + k] * x[k];
        }
        x[i] = (1.0 / lu[i * n + i]) * (y[i] - sum);
    }
}

/// `fact()` from `af_aiir.c` (0 for i <= 0).
fn iir_fact(i: f64) -> f64 {
    if i <= 0.0 {
        return 1.0;
    }
    i * iir_fact(i - 1.0)
}

/// `coef_sf2zf()`.
fn coef_sf2zf(a: &[f64], n_max: i32, n: i32) -> f64 {
    let mut z = 0.0;
    for i in 0..=n_max {
        let mut acc = 0.0;
        let lo = (n - n_max + i).max(0);
        let hi = i.min(n);
        for k in lo..=hi {
            acc += ((iir_fact(f64::from(i)) * iir_fact(f64::from(n_max - i)))
                / (iir_fact(f64::from(k))
                    * iir_fact(f64::from(i - k))
                    * iir_fact(f64::from(n - k))
                    * iir_fact(f64::from(n_max - i - n + k))))
                * if k & 1 != 0 { -1.0 } else { 1.0 };
        }
        z += a[i as usize] * 2f64.powi(i) * acc;
    }
    z
}

/// `read_tf_coefficients()`.
fn read_tf_coefficients(item_str: &str, nb_items: usize, dst: &mut [f64]) -> Result<(), i32> {
    let toks = strtok_all(item_str, &[' ']);
    for i in 0..nb_items {
        let Some(arg) = toks.get(i) else {
            break;
        };
        if rustmpeg_util::avsscanf::av_sscanf(
            arg,
            "%lf",
            &mut [rustmpeg_util::avsscanf::SscanfDst::F64(&mut dst[i])],
        ) != 1
            || !dst[i].is_finite()
        {
            return Err(EINVAL);
        }
    }
    Ok(())
}

/// `read_zp_coefficients()`.
fn read_zp_coefficients(
    item_str: &str,
    nb_items: usize,
    dst: &mut [f64],
    format: i32,
) -> Result<(), i32> {
    let fmt = match format {
        1 => "%lf %lfi",
        2 => "%lf %lfr",
        3 => "%lf %lfd",
        4 => "%lf %lfi",
        _ => "%lf",
    };
    let toks = strtok_all(item_str, &[' ']);
    for i in 0..nb_items {
        let Some(arg) = toks.get(i) else {
            break;
        };
        let (mut re, mut im) = (0f64, 0f64);
        let n = if fmt == "%lf" {
            rustmpeg_util::avsscanf::av_sscanf(
                arg,
                "%lf",
                &mut [rustmpeg_util::avsscanf::SscanfDst::F64(&mut re)],
            )
        } else {
            rustmpeg_util::avsscanf::av_sscanf(
                arg,
                fmt,
                &mut [
                    rustmpeg_util::avsscanf::SscanfDst::F64(&mut re),
                    rustmpeg_util::avsscanf::SscanfDst::F64(&mut im),
                ],
            )
        };
        if n != if fmt == "%lf" { 1 } else { 2 } || !re.is_finite() || !im.is_finite() {
            return Err(EINVAL);
        }
        dst[i * 2] = re;
        dst[i * 2 + 1] = im;
    }
    Ok(())
}

impl FilterInstance for AudioIirFilter {
    fn name(&self) -> &str {
        "aiir"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![self.sample_format]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != self.sample_format {
            return Err(EINVAL);
        }
        self.configure_iir(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || frame.format != self.sample_format {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let ch = self.channels.len();
        let params = AudioParams {
            format: self.sample_format,
            channels: ch,
            channel_layout: link.channel_layout,
            sample_rate: link.sample_rate,
            time_base: link.time_base,
        };
        let mut out = params.alloc(ns);
        out.pts = frame.pts;
        out.pkt_duration = frame.pkt_duration;
        out.duration = frame.duration;
        for c in 0..ch {
            let src = frame.plane(c).to_vec();
            let mut dst = out.plane(c).to_vec();
            self.process_channel(c, &src, &mut dst, ns);
            out.plane_mut(c)[..dst.len()].copy_from_slice(&dst);
        }
        Ok(out)
    }
}

// ============================================================ dialoguenhance
//
// libavfilter/af_dialoguenhance.c + dialoguenhance_template.c (DEPTH 32)

/// `AV_TX_FLOAT_RDFT` with the `av_tx_init` scale folded into `fact[]`
/// exactly like `libavutil/tx_template.c` (same formulas as
/// [`crate::filters48::RdftCtx`], parameterized by `scale`).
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
        let half: Vec<crate::filters48::Cpx> = src[..n]
            .chunks_exact(2)
            .map(|c| crate::filters48::Cpx { re: c[0], im: c[1] })
            .collect();
        let mut data = vec![crate::filters48::Cpx::default(); len2 + 1];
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
        let mut data: Vec<crate::filters48::Cpx> = (0..=len2)
            .map(|i| crate::filters48::Cpx {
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
        let mut out = vec![crate::filters48::Cpx::default(); len2];
        self.fft.run(&data[..len2], &mut out);
        for i in 0..len2 {
            dst[2 * i] = out[i].re;
            dst[2 * i + 1] = out[i].im;
        }
    }
}

/// `av_clipf()`.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a > amin { a.min(amax) } else { amin }
}

/// `get_centere()` from the template.
fn de_get_centere(left: &[f32], right: &[f32], center: &mut [f32], n: usize) {
    let eps = f32::EPSILON;
    for i in 0..n {
        let l_re = left[2 * i];
        let l_im = left[2 * i + 1];
        let r_re = right[2 * i];
        let r_im = right[2 * i + 1];
        let a = 0.5
            * (1.0
                - (((l_re - r_re) * (l_re - r_re) + (l_im - r_im) * (l_im - r_im))
                    / ((l_re + r_re) * (l_re + r_re)
                        + (l_im + r_im) * (l_im + r_im)
                        + eps))
                    .sqrt());
        center[2 * i] = a * (l_re + r_re);
        center[2 * i + 1] = a * (l_im + r_im);
    }
}

/// `flux()` from the template.
fn de_flux(cur: &[f32], prev: &[f32], n: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..n {
        let c_re = cur[2 * i];
        let c_im = cur[2 * i + 1];
        let p_re = prev[2 * i];
        let p_im = prev[2 * i + 1];
        let d = c_re.hypot(c_im) - p_re.hypot(p_im);
        sum += d * d;
    }
    sum
}

/// `fluxlr()` from the template.
fn de_fluxlr(l: &[f32], lp: &[f32], r: &[f32], rp: &[f32], n: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..n {
        let c_re = l[2 * i] - r[2 * i];
        let c_im = l[2 * i + 1] - r[2 * i + 1];
        let p_re = lp[2 * i] - rp[2 * i];
        let p_im = lp[2 * i + 1] - rp[2 * i + 1];
        let d = c_re.hypot(c_im) - p_re.hypot(p_im);
        sum += d * d;
    }
    sum
}

/// `calc_vad()` from the template.
fn de_calc_vad(fc: f32, flr: f32, a: f32) -> f32 {
    av_clipf(a * (fc / (fc + flr) - 0.5), 0.0, 1.0)
}

/// `get_final()` from the template.
fn de_get_final(
    c: &mut [f32],
    l: &[f32],
    r: &[f32],
    vad: f32,
    n: usize,
    original: f32,
    enhance: f32,
) {
    let eps = f32::EPSILON;
    for i in 0..n {
        let cp = c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1];
        let lr = (l[2 * i] - r[2 * i]) * (l[2 * i] - r[2 * i])
            + (l[2 * i + 1] - r[2 * i + 1]) * (l[2 * i + 1] - r[2 * i + 1]);
        let g = cp / (cp + lr + eps);
        c[2 * i] *= original + vad * g * enhance;
        c[2 * i + 1] *= original + vad * g * enhance;
    }
}

/// `af_dialoguenhance.c` - audio dialogue enhancement (float instantiation).
pub struct DialogueEnhanceFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub original: f64,
    pub enhance: f64,
    pub voice: f64,
    pub fft_size: usize,
    pub overlap: usize,
    window: Vec<f32>,
    prev_vad: f32,
    tx: ScaledRdft,
    itx: ScaledRdft,
    left_in: Vec<f32>,
    right_in: Vec<f32>,
    left_out: Vec<f32>,
    right_out: Vec<f32>,
    windowed_left: Vec<f32>,
    windowed_right: Vec<f32>,
    windowed_oleft: Vec<f32>,
    windowed_oright: Vec<f32>,
    windowed_pleft: Vec<f32>,
    windowed_pright: Vec<f32>,
    center: Vec<f32>,
    center_prev: Vec<f32>,
    fifo_l: std::collections::VecDeque<f32>,
    fifo_r: std::collections::VecDeque<f32>,
    pending: std::collections::VecDeque<AVFrame>,
    out_params: AudioParams,
    time_base: AVRational,
}

impl DialogueEnhanceFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut original = 1.0f64;
        let mut enhance = 1.0f64;
        let mut voice = 2.0f64;
        walk_opts(args, &["original", "enhance", "voice"], |key, val| match key {
            "original" => {
                original = parse_double_opt(val, 0.0, 1.0)?;
                Ok(())
            }
            "enhance" => {
                enhance = parse_double_opt(val, 0.0, 3.0)?;
                Ok(())
            }
            "voice" => {
                voice = parse_double_opt(val, 2.0, 32.0)?;
                Ok(())
            }
            _ => Err(EINVAL),
        })?;
        Ok(Box::new(Self {
            in_pads: vec![{
                let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_FLTP]);
                p.channel_counts = vec![2];
                p
            }],
            out_pads: vec![{
                let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_FLTP]);
                p.channel_counts = vec![3];
                p
            }],
            original,
            enhance,
            voice,
            fft_size: 0,
            overlap: 0,
            window: Vec::new(),
            prev_vad: 0.0,
            tx: ScaledRdft::new(2, false, 1.0),
            itx: ScaledRdft::new(2, true, 1.0),
            left_in: Vec::new(),
            right_in: Vec::new(),
            left_out: Vec::new(),
            right_out: Vec::new(),
            windowed_left: Vec::new(),
            windowed_right: Vec::new(),
            windowed_oleft: Vec::new(),
            windowed_oright: Vec::new(),
            windowed_pleft: Vec::new(),
            windowed_pright: Vec::new(),
            center: Vec::new(),
            center_prev: Vec::new(),
            fifo_l: std::collections::VecDeque::new(),
            fifo_r: std::collections::VecDeque::new(),
            pending: std::collections::VecDeque::new(),
            out_params: AudioParams {
                format: AV_SAMPLE_FMT_FLTP,
                channels: 3,
                channel_layout: 7,
                sample_rate: 0,
                time_base: AVRational::new(0, 1),
            },
            time_base: AVRational::new(0, 1),
        }))
    }

    /// One `de_stereo_float()` call over `nb` new input samples (`nb` <=
    /// overlap; the buffers always advance by `overlap`).
    fn process_chunk(&mut self, nb: usize) {
        let fft_size = self.fft_size;
        let overlap = self.overlap;
        let offset = fft_size - overlap;
        self.left_in.copy_within(overlap..overlap + offset, 0);
        self.right_in.copy_within(overlap..overlap + offset, 0);
        self.left_out.copy_within(overlap..overlap + offset, 0);
        self.right_out.copy_within(overlap..overlap + offset, 0);
        for i in 0..nb {
            self.left_in[offset + i] = self.fifo_l.pop_front().unwrap_or(0.0);
            self.right_in[offset + i] = self.fifo_r.pop_front().unwrap_or(0.0);
        }
        self.left_out[offset..offset + overlap].fill(0.0);
        self.right_out[offset..offset + overlap].fill(0.0);

        for i in 0..fft_size {
            self.windowed_left[i] = self.left_in[i] * self.window[i];
            self.windowed_right[i] = self.right_in[i] * self.window[i];
        }
        self.tx.forward(&self.windowed_left, &mut self.windowed_oleft);
        self.tx
            .forward(&self.windowed_right, &mut self.windowed_oright);

        let n = fft_size / 2 + 1;
        de_get_centere(
            &self.windowed_oleft,
            &self.windowed_oright,
            &mut self.center,
            n,
        );

        let fc = de_flux(&self.center, &self.center_prev, n);
        let flr = de_fluxlr(
            &self.windowed_oleft,
            &self.windowed_pleft,
            &self.windowed_oright,
            &self.windowed_pright,
            n,
        );
        let mut vad = de_calc_vad(fc, flr, self.voice as f32);
        // C: vad = vad * 0.1 + 0.9 * prev_vad;  (double literals -> double
        // arithmetic, one rounding to float on assignment).
        vad = (f64::from(vad) * 0.1 + 0.9 * f64::from(self.prev_vad)) as f32;
        self.prev_vad = vad;

        self.center_prev[..fft_size].copy_from_slice(&self.center[..fft_size]);
        self.windowed_pleft[..fft_size].copy_from_slice(&self.windowed_oleft[..fft_size]);
        self.windowed_pright[..fft_size].copy_from_slice(&self.windowed_oright[..fft_size]);

        de_get_final(
            &mut self.center,
            &self.windowed_oleft,
            &self.windowed_oright,
            vad,
            n,
            self.original as f32,
            self.enhance as f32,
        );

        let mut inv = vec![0f32; fft_size];
        self.itx.inverse(&self.center, &mut inv);

        for i in 0..fft_size {
            self.left_out[i] += inv[i] * self.window[i];
        }

        let mut out = self.out_params.alloc(overlap);
        // ff_get_audio_buffer(outlink, s->overlap), then the caller sets
        // out->nb_samples = in->nb_samples.
        out.nb_samples = nb as i32;
        for i in 0..overlap {
            write_f32(out.plane_mut(0), i, self.left_in[i]);
            write_f32(out.plane_mut(1), i, self.right_in[i]);
            write_f32(out.plane_mut(2), i, self.left_out[i]);
        }
        self.pending.push_back(out);
    }
}

impl FilterInstance for DialogueEnhanceFilter {
    fn name(&self) -> &str {
        "dialoguenhance"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_SAMPLE_FMT_FLTP]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        if link.channels != 2 {
            return Err(EINVAL);
        }
        let sr = link.sample_rate;
        self.fft_size = if sr > 100000 {
            8192
        } else if sr > 50000 {
            4096
        } else {
            2048
        };
        self.overlap = self.fft_size / 4;
        let n = self.fft_size;
        self.window = (0..n)
            .map(|i| {
                // C: SIN(M_PI*n/(fft_size-1)) with SIN = sinf: the double
                // argument is narrowed to float before the call.
                let arg = (std::f64::consts::PI * i as f64 / (n - 1) as f64) as f32;
                arg.sin()
            })
            .collect();
        self.tx = ScaledRdft::new(n, false, 1.0);
        // iscale = ONE / (s->fft_size * 1.5f), folded into the inverse tx.
        self.itx = ScaledRdft::new(n, true, 1.0f32 / (n as f32 * 1.5));
        let big = n + 2;
        self.left_in = vec![0.0; big];
        self.right_in = vec![0.0; big];
        self.left_out = vec![0.0; big];
        self.right_out = vec![0.0; big];
        self.windowed_left = vec![0.0; big];
        self.windowed_right = vec![0.0; big];
        self.windowed_oleft = vec![0.0; big];
        self.windowed_oright = vec![0.0; big];
        self.windowed_pleft = vec![0.0; big];
        self.windowed_pright = vec![0.0; big];
        self.center = vec![0.0; big];
        self.center_prev = vec![0.0; big];
        self.time_base = link.time_base;
        self.out_params.sample_rate = sr;
        self.out_params.time_base = link.time_base;
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        if channels_of(&frame, link) != 2 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let l = frame.plane(0);
        let r = frame.plane(1);
        for i in 0..ns {
            self.fifo_l.push_back(read_f32(l, i));
            self.fifo_r.push_back(read_f32(r, i));
        }
        while self.fifo_l.len() >= self.overlap {
            self.process_chunk(self.overlap);
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

impl DialogueEnhanceFilter {
    /// EOF: process the remaining partial block (`ff_inlink_consume_samples`
    /// hands out the remainder once the input status is EOF).
    pub fn drain(&mut self) -> Vec<AVFrame> {
        let rem = self.fifo_l.len();
        if rem > 0 && self.overlap > 0 {
            self.process_chunk(rem.min(self.overlap));
        }
        self.pending.drain(..).collect()
    }
}
