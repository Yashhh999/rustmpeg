//! Filter batch 59: acopy, ashowinfo, replaygain, astats and anlmdn
//! (wave-190).
//!
//! Clean-room ports of `libavfilter/af_acopy.c` (`CONFIG_ACOPY_FILTER`),
//! `libavfilter/af_ashowinfo.c` (`CONFIG_ASHOWINFO_FILTER`),
//! `libavfilter/af_replaygain.c` (`CONFIG_REPLAYGAIN_FILTER`),
//! `libavfilter/af_astats.c` (`CONFIG_ASTATS_FILTER`) and
//! `libavfilter/af_anlmdn.c` (`CONFIG_ANLMDN_FILTER`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `acopy`, `ashowinfo`, `replaygain`,
//! `astats` and `anlmdn`. All are deterministic scalar C once `-cpuflags 0`
//! disables SIMD and `-filter_threads 1` forces a single job; none needs a
//! GPU, an external library, a neural-network backend or a codec. Every
//! source was confirmed at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: `aformat` (already ported as
//! [`crate::filters::FormatFilter`]), the GPU wrappers
//! (`*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`/`*_qsv`/`*_d3d12`) and the
//! external-library/neural filters (`ladspa`, `lv2`, `bs2b`, `rubberband`,
//! `whisper`, `sofalizer`, `arnndn`, `asr`, `sr`, `derain`, `nnedi`),
//! `vibrato`/`flanger`/`chorus`/`asoftclip`/`asupercut` (documented
//! uninitialized C heap state), `pan` (libswresample rematrix engine) and
//! the multi-input filters (`amix`, `amerge`, `join`, `axcorrelate`, ...)
//! which this crate's single-input [`FilterInstance`] does not model.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `acopy`: no options.
//! * `ashowinfo`: no options.
//! * `replaygain`:
//!   - `track_gain` (float, default 0, range -FLT_MAX..FLT_MAX, export,
//!     read-only): public field `track_gain`, set by [`ReplayGainFilter::finish`].
//!   - `track_peak` (float, default 0, range -FLT_MAX..FLT_MAX, export,
//!     read-only): public field `track_peak`.
//! * `astats`:
//!   - `length` (double, default 0.05, range 0..10): window length.
//!   - `metadata` (bool, default 0).
//!   - `reset` (int, default 0, range 0..INT_MAX).
//!   - `measure_perchannel` (flags, default `UINT_MAX`, range 0..UINT_MAX)
//!     with the `measure` unit constants `none`, `all`, `Bit_depth`,
//!     `Crest_factor`, `DC_offset`, `Dynamic_range`, `Entropy`,
//!     `Flat_factor`, `Max_difference`, `Max_level`, `Mean_difference`,
//!     `Min_difference`, `Min_level`, `Noise_floor`, `Noise_floor_count`,
//!     `Number_of_Infs`, `Number_of_NaNs`, `Number_of_denormals`,
//!     `Number_of_samples`, `Peak_count`, `Peak_level`, `RMS_difference`,
//!     `RMS_level`, `RMS_peak`, `RMS_trough`, `Zero_crossings`,
//!     `Zero_crossings_rate` and `Abs_Peak_count`.
//!   - `measure_overall` (flags, same unit and default).
//! * `anlmdn`:
//!   - `strength`/`s` (float, default 0.00001, range 0.00001..10000).
//!   - `patch`/`p` (duration, default 2000 us, range 1000..100000 us).
//!   - `research`/`r` (duration, default 6000 us, range 2000..300000 us).
//!   - `output`/`o` (int, default `o`=1, range 0..2, unit `mode`:
//!     `i`=0 input, `o`=1 output, `n`=2 noise).
//!   - `smooth`/`m` (float, default 11, range 1..1000).
//!
//! Numeric options are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: range checks on the parsed double, named unit constants
//! before the numeric form, `AV_OPT_TYPE_BOOL` through `set_string_bool`,
//! `AV_OPT_TYPE_DURATION` through `av_parse_time(..., duration=1)` and
//! `AV_OPT_TYPE_FLAGS` through the `+`/`-` composition of named constants.
//!
//! # Accepted formats
//!
//! * `acopy`: every audio sample format (the list is empty = any), any
//!   channel count.
//! * `ashowinfo`: every audio sample format, any channel count.
//! * `replaygain`: `AV_SAMPLE_FMT_FLT`, stereo channel layout and one of the
//!   20 sample rates of the upstream `freqinfos` table (8000, 11025, 12000,
//!   16000, 18900, 22050, 24000, 32000, 37800, 44100, 48000, 56000, 64000,
//!   88200, 96000, 112000, 128000, 144000, 176400, 192000).
//! * `astats`: `S16`, `S16P`, `S32`, `S32P`, `S64`, `S64P`, `FLT`, `FLTP`,
//!   `DBL` and `DBLP`, any channel count.
//! * `anlmdn`: `AV_SAMPLE_FMT_FLTP`, any channel count.
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aformat`/`aresample`, which is the CLI's job in this crate
//! too).
//!
//! # Port notes / limits
//!
//! * `acopy` allocates a fresh output frame and copies plane data plus the
//!   frame properties, like the C `ff_get_audio_buffer` + `av_frame_copy`
//!   (`av_frame_copy_props` + `av_frame_copy`).
//! * `ashowinfo` renders the upstream `av_log` line for each frame into
//!   [`AShowInfoFilter::report`], including the per-plane Adler-32
//!   checksums (`av_adler32_update` from `rustmpeg-util`). The side-data
//!   dumpers are ported for matrix encoding, downmix info, replaygain,
//!   audio service type and the unknown fallback; the downmix-matrix and
//!   IAMF parameter dumpers are skipped (they need side data no fixture in
//!   this crate carries).
//! * `replaygain` ports the whole 10th-order Yule + 2nd-order Butterworth
//!   stereo chain with the C `float` histories and `double` accumulators,
//!   the 12000-slot histogram and `calc_replaygain`'s wrapping `uint32_t`
//!   arithmetic. The `request_frame` EOF hook is the
//!   [`ReplayGainFilter::finish`] method; [`ReplayGainFilter::log_lines`]
//!   renders the two `av_log` lines with C `%+.2f`/`%.6f` formatting.
//! * `astats` ports the full per-channel state machine (window ring, sorted
//!   noise-floor deque, entropy histogram, bit-depth masks), the `%f`
//!   metadata dictionary and the `print_stats` log text. The `av_log`
//!   output is returned by [`AStatsFilter::print_lines`] instead of being
//!   written to a logger; metadata is attached to the frame dictionary like
//!   C.
//! * `anlmdn` ports the scalar C DSP (`compute_distance_ssd_c` and
//!   `compute_cache_c`) and the fixed `H`-sample consumption of the
//!   `activate()` pull loop: the filter buffers input internally, emits one
//!   output sample for every input sample (the final partial `H` block is
//!   processed at EOF, exactly like `ff_inlink_consume_samples` at EOF) and
//!   concatenates the produced blocks into one frame per input push. The
//!   weight LUT is built with `expf` exactly like C; an out-of-range LUT
//!   index (upstream UB, only reachable through float rounding at the
//!   `smooth` boundary) is clamped to the last entry.
//! * Runtime `process_command` updates, slice threading and timeline
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time. The `ctx->is_disabled` pass-through is not modelled
//!   either.
//! * The sample data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//!
//! # Skipped template paths
//!
//! * `af_acopy.c`, `af_ashowinfo.c`, `af_replaygain.c`, `af_astats.c`: pure
//!   scalar C, no `*_template.c` and no per-architecture DSP file.
//! * `af_anlmdn.c`: the DSP lives in `anlmdn_template.c` /
//!   `af_anlmdndsp.h` (scalar C instantiated for float; ported inline) and
//!   `x86/af_anlmdn.asm` + `x86/af_anlmdn_init.c` (SSE2/AVX2 variants,
//!   skipped: `-cpuflags 0` selects the C path, and the asm is a pure
//!   optimization of the same arithmetic).
//! * All five: `query_formats` negotiation (advertised as pad lists), the
//!   `activate`/`ff_inlink_consume_samples` scheduling (modelled by the
//!   buffering described above), `process_command` plumbing and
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
use rustmpeg_util::frame_side_data;
use rustmpeg_util::hashes::av_adler32_update;
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_get_sample_fmt_name, av_sample_fmt_is_planar, AV_SAMPLE_FMT_DBL,
    AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16,
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S64,
    AV_SAMPLE_FMT_S64P,
};
use rustmpeg_util::{
    av_dict_set, av_parse_time, av_rescale, AVChannelLayout, AVFrame,
    AVRational, AVBuffer, AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC, AV_NOPTS_VALUE,
};

const EINVAL: i32 = -22;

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

/// C `strtol(s, &end, 10)`: leading whitespace, optional sign, digits; the
/// rest of the string is ignored (only `end == s` is an error in `opt.c`).
fn strtol_base10(s: &str) -> Option<i64> {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut i = 0usize;
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut any = false;
    let mut v: i128 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        any = true;
        v = v.saturating_mul(10).saturating_add(i128::from(b[i] - b'0'));
        i += 1;
    }
    if !any {
        return None;
    }
    let v = if neg { -v } else { v };
    Some(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
}

/// `av_match_name()` for one name: case-insensitive exact match against a
/// comma-separated list.
fn av_match_name(name: &str, names: &str) -> bool {
    names.split(',').any(|n| n.eq_ignore_ascii_case(name))
}

/// `AV_OPT_TYPE_BOOL` via `opt.c:set_string_bool` (9.1): `auto`, the
/// true/false name sets, else a base-10 integer that must consume the whole
/// string, then the AVOption range check ([0,1] for every bool used here).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    let n: i64 = if t == "auto" {
        -1
    } else if av_match_name(t, "true,y,yes,enable,enabled,on") {
        1
    } else if av_match_name(t, "false,n,no,disable,disabled,off") {
        0
    } else {
        let mut i = 0usize;
        let b = t.as_bytes();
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
        strtol_base10(t).ok_or(EINVAL)?
    };
    if !(0..=1).contains(&n) {
        return Err(EINVAL);
    }
    Ok(n != 0)
}

/// `AV_OPT_TYPE_INT` with a unit's named constants.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// `AV_OPT_TYPE_DURATION`: `av_parse_time(value, duration = 1)` gives
/// microseconds, then the AVOption range check (in microseconds).
fn parse_duration_opt(s: &str, min: i64, max: i64) -> Result<i64, i32> {
    let mut v: i64 = 0;
    if av_parse_time(&mut v, &strip_quotes(s), true) < 0 {
        return Err(EINVAL);
    }
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// Parse one numeric option token the way `av_expr` does for the simple
/// literals used here: decimal/hex integer or float. (The full expression
/// grammar is not implemented - a documented crate-wide limit.)
fn parse_opt_number(tok: &str) -> Option<f64> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return i64::from_str_radix(hex, 16).ok().map(|v| v as f64);
    }
    t.parse::<f64>().ok()
}

/// `AV_OPT_TYPE_FLAGS` with the `+`/`-` composition of `opt.c`:
/// `[+-]name...` tokens, each an exact unit constant or a numeric literal.
fn parse_flags_opt(s: &str, names: &[(&str, u32)], default: u32) -> Result<u32, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    let mut value: u32 = 0;
    let mut rest = t;
    loop {
        let cmd = if let Some(r) = rest.strip_prefix('+') {
            rest = r;
            1i32
        } else if let Some(r) = rest.strip_prefix('-') {
            rest = r;
            -1i32
        } else {
            0
        };
        let end = rest
            .char_indices()
            .skip(1)
            .find(|(_, c)| *c == '+' || *c == '-')
            .map_or(rest.len(), |(i, _)| i);
        let tok = &rest[..end];
        let d = if let Some((_, v)) = names.iter().find(|(n, _)| *n == tok) {
            f64::from(*v)
        } else if tok == "default" {
            f64::from(default)
        } else if tok == "max" || tok == "all" {
            f64::from(u32::MAX)
        } else if tok == "min" || tok == "none" {
            0.0
        } else if let Some(v) = parse_opt_number(tok) {
            v
        } else {
            return Err(EINVAL);
        };
        // write_number()'s flags validation.
        if d < -1.5 || d > 4294967295.5 || ((d * 256.0).round_ties_even() as i64 & 255) != 0 {
            return Err(EINVAL);
        }
        let operand = d.round_ties_even() as u32;
        if cmd > 0 {
            value |= operand;
        } else if cmd < 0 {
            value &= !operand;
        } else {
            value = operand;
        }
        rest = &rest[end..];
        if rest.is_empty() {
            return Ok(value);
        }
    }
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

// -------------------------------------------------------------- audio IO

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
    fn from_frame(frame: &AVFrame, link: &Link) -> Self {
        Self {
            format: frame.format,
            channels: channels_of(frame, link),
            channel_layout: frame.channel_layout,
            sample_rate: sample_rate_of(frame, link),
            time_base: tb_of(frame, link),
        }
    }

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

/// `av_frame_copy_props` subset for audio frames (format, channels and
/// channel layout are *not* copied by C, so an output link property set by
/// `ff_get_audio_buffer` survives the props copy).
fn copy_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.pkt_dts = src.pkt_dts;
    dst.pkt_duration = src.pkt_duration;
    dst.duration = src.duration;
    dst.time_base = src.time_base;
    dst.flags = src.flags;
    dst.sample_rate = src.sample_rate;
    dst.metadata.clone_from(&src.metadata);
    dst.side_data.clone_from(&src.side_data);
    dst.ch_layout = src.ch_layout.clone();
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

fn read_i16(s: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([s[i * 2], s[i * 2 + 1]])
}

fn read_i32(s: &[u8], i: usize) -> i32 {
    i32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn read_i64(s: &[u8], i: usize) -> i64 {
    i64::from_le_bytes([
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

fn ffmin(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

fn ffmax(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// `av_clipd(a, amin, amax)` (NaN passes through, like C).
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip(a, amin, amax)` for ints.
fn av_clip(a: i64, amin: i64, amax: i64) -> i64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clipf(a, amin, amax)` (NaN passes through).
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `FFSIGN(a)`: `(a) > 0 ? 1 : -1`.
fn ffsign(a: f64) -> f64 {
    if a > 0.0 { 1.0 } else { -1.0 }
}

/// C `printf("%f", v)`: six decimals, `nan`/`inf` lowercase.
fn fmt_f(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    format!("{v:.6}")
}

/// C `printf("%g", v)` with the default precision 6.
fn fmt_g(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".to_string() } else { "0".to_string() };
    }
    let p = 6i32;
    let es = format!("{:.*e}", (p - 1) as usize, v);
    let (mant, exp) = es.split_once('e').unwrap();
    let x: i32 = exp.parse().unwrap();
    if x >= -4 && x < p {
        let mut s = format!("{:.*}", (p - 1 - x).max(0) as usize, v);
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    } else {
        let mut s = mant.to_string();
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        let sign = if x < 0 { '-' } else { '+' };
        let ax = x.abs();
        s.push('e');
        s.push(sign);
        if ax < 10 {
            s.push('0');
        }
        s.push_str(&ax.to_string());
        s
    }
}

// =================================================================== acopy
//
// libavfilter/af_acopy.c

/// `af_acopy.c` - copy the input audio unchanged to the output.
pub struct ACopyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl ACopyFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        walk_opts(args, &[], |_, _| Err(EINVAL))?;
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
        }))
    }
}

impl FilterInstance for ACopyFilter {
    fn name(&self) -> &str {
        "acopy"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let mut out = p.alloc(ns);
        copy_props(&mut out, &frame);
        if fmt_planar(frame.format) {
            let channels = channels_of(&frame, link);
            let bps = bps_of(frame.format);
            for ch in 0..channels {
                let src = frame.plane(ch);
                let dst = out.plane_mut(ch);
                let n = (ns * bps).min(src.len()).min(dst.len());
                dst[..n].copy_from_slice(&src[..n]);
            }
        } else {
            let src = frame.plane(0);
            let dst = out.plane_mut(0);
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
        }
        Ok(out)
    }
}

// =============================================================== ashowinfo
//
// libavfilter/af_ashowinfo.c

/// `enum AVMatrixEncoding`.
const AV_MATRIX_ENCODING_NONE: i32 = 0;

/// `enum AVAudioServiceType`.
const AV_AUDIO_SERVICE_TYPE_MAIN: i32 = 0;

/// `av_ts_make_string()`: decimal timestamp or `NOPTS`.
fn ts_str(ts: i64) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        ts.to_string()
    }
}

/// `av_ts_make_time_string()`: `%.6g` of `ts * time_base`.
fn ts_time_str(ts: i64, tb: AVRational) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        fmt_g(ts as f64 * tb.num as f64 / tb.den as f64)
    }
}

/// `af_ashowinfo.c` - show textual information for each audio frame.
pub struct AShowInfoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `AVFilterLink.frame_count_out` of the input link.
    pub frame_count_out: i64,
    report: Vec<String>,
}

impl AShowInfoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        walk_opts(args, &[], |_, _| Err(EINVAL))?;
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            frame_count_out: 0,
            report: Vec::new(),
        }))
    }

    /// Lines logged by the last `filter_frame()` call (without the ffmpeg
    /// log prefix).
    pub fn report(&self) -> &[String] {
        &self.report
    }

    fn print_gain(&mut self, str: &str, gain: i32) {
        let mut line = format!("{str} - ");
        if gain == i32::MIN {
            line.push_str("unknown");
        } else {
            line.push_str(&fmt_f(f64::from(gain as f32 / 100000.0f32)));
        }
        line.push_str(", ");
        self.append(&line);
    }

    fn print_peak(&mut self, str: &str, peak: u32) {
        let mut line = format!("{str} - ");
        if peak == 0 {
            line.push_str("unknown");
        } else {
            line.push_str(&fmt_f(f64::from(peak as f32 / 100000.0f32)));
        }
        line.push_str(", ");
        self.append(&line);
    }

    fn append(&mut self, s: &str) {
        if let Some(last) = self.report.last_mut() {
            last.push_str(s);
        } else {
            self.report.push(s.to_string());
        }
    }

    fn dump_side_data(&mut self, frame: &AVFrame) {
        for sd in &frame.side_data {
            let data = sd.data();
            self.report.push("  side data - ".to_string());
            match sd.type_ {
                frame_side_data::MATRIXENCODING => {
                    self.append("matrix encoding: ");
                    if data.len() < 4 {
                        self.append("invalid data");
                    } else {
                        let enc = read_i32(data, 0);
                        let name = match enc {
                            AV_MATRIX_ENCODING_NONE => "none",
                            1 => "Dolby Surround",
                            2 => "Dolby Pro Logic II",
                            3 => "Dolby Pro Logic IIx",
                            4 => "Dolby Pro Logic IIz",
                            5 => "Dolby EX",
                            6 => "Dolby Headphone",
                            _ => "unknown",
                        };
                        self.append(name);
                    }
                }
                frame_side_data::DOWNMIX_INFO => {
                    self.append("downmix: ");
                    if data.len() < 24 {
                        self.append("invalid data");
                    } else {
                        // AVDownmixInfo: preferred_downmix_type (int) then
                        // five doubles.
                        let kind = read_i32(data, 0);
                        self.append("preferred downmix type - ");
                        let name = match kind {
                            1 => "Lo/Ro",
                            2 => "Lt/Rt",
                            3 => "Dolby Pro Logic II",
                            _ => "unknown",
                        };
                        self.append(name);
                        self.append(&format!(
                            " Mix levels: center {} ({} ltrt) - surround {} ({} ltrt) - lfe {}",
                            fmt_f(read_f64(data, 1)),
                            fmt_f(read_f64(data, 2)),
                            fmt_f(read_f64(data, 3)),
                            fmt_f(read_f64(data, 4)),
                            fmt_f(read_f64(data, 5)),
                        ));
                    }
                }
                frame_side_data::REPLAYGAIN => {
                    self.append("replaygain: ");
                    // AVReplayGain: four int32 fields.
                    if data.len() < 16 {
                        self.append("invalid data");
                    } else {
                        let track_gain = read_i32(data, 0);
                        let track_peak = read_i32(data, 1) as u32;
                        let album_gain = read_i32(data, 2);
                        let album_peak = read_i32(data, 3) as u32;
                        self.print_gain("track gain", track_gain);
                        self.print_peak("track peak", track_peak);
                        self.print_gain("album gain", album_gain);
                        self.print_peak("album peak", album_peak);
                    }
                }
                frame_side_data::AUDIO_SERVICE_TYPE => {
                    self.append("audio service type: ");
                    if data.len() < 4 {
                        self.append("invalid data");
                    } else {
                        let ast = read_i32(data, 0);
                        let name = match ast {
                            AV_AUDIO_SERVICE_TYPE_MAIN => "Main Audio Service",
                            1 => "Effects",
                            2 => "Visually Impaired",
                            3 => "Hearing Impaired",
                            4 => "Dialogue",
                            5 => "Commentary",
                            6 => "Emergency",
                            7 => "Voice Over",
                            8 => "Karaoke",
                            _ => "unknown",
                        };
                        self.append(name);
                    }
                }
                t => {
                    self.append(&format!(
                        "unknown side data type: {}, size {} bytes",
                        t,
                        data.len()
                    ));
                }
            }
        }
    }
}

impl FilterInstance for AShowInfoFilter {
    fn name(&self) -> &str {
        "ashowinfo"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        let planar = fmt_planar(frame.format);
        let bps = bps_of(frame.format);
        let block_align = bps * if planar { 1 } else { channels };
        let data_size = frame.nb_samples.max(0) as usize * block_align;
        let planes = if planar { channels } else { 1 };

        let mut plane_checksums = vec![0u32; channels];
        let mut checksum: u32 = 0;
        for i in 0..planes {
            let data = frame.plane(i);
            let n = data_size.min(data.len());
            plane_checksums[i] = av_adler32_update(0, &data[..n]);
            checksum = if i > 0 {
                av_adler32_update(checksum, &data[..n])
            } else {
                plane_checksums[0]
            };
        }

        let layout = if frame.ch_layout.nb_channels > 0 {
            frame.ch_layout.clone()
        } else {
            link_layout(link, channels)
        };
        let chlayout_str = layout.describe();
        let fmt_name = av_get_sample_fmt_name(frame.format).unwrap_or("");
        let tb = link.time_base;
        let mut line = format!(
            "n:{} pts:{} pts_time:{} fmt:{} channels:{} chlayout:{} rate:{} nb_samples:{} checksum:{:08X} ",
            self.frame_count_out,
            ts_str(frame.pts),
            ts_time_str(frame.pts, tb),
            fmt_name,
            layout.nb_channels,
            chlayout_str,
            sample_rate_of(&frame, link),
            frame.nb_samples,
            checksum
        );
        line.push_str("plane_checksums: [ ");
        for i in 0..planes {
            line.push_str(&format!("{:08X} ", plane_checksums[i]));
        }
        line.push(']');
        self.report.clear();
        self.report.push(line);
        self.dump_side_data(&frame);
        self.frame_count_out += 1;
        Ok(frame)
    }
}

// ============================================================== replaygain
//
// libavfilter/af_replaygain.c

const HISTOGRAM_SLOTS: usize = 12000;
const YULE_ORDER: usize = 10;
const BUTTER_ORDER: usize = 2;

/// `ReplayGainFreqInfo`.
struct ReplayGainFreqInfo {
    sample_rate: i32,
    byule: [f64; YULE_ORDER + 1],
    ayule: [f64; YULE_ORDER + 1],
    bbutter: [f64; BUTTER_ORDER + 1],
    abutter: [f64; BUTTER_ORDER + 1],
}

const FREQINFOS: [ReplayGainFreqInfo; 20] = [
    ReplayGainFreqInfo {
        sample_rate: 192000,
        byule: [
            0.01184742123123,
            -0.04631092400086,
            0.06584226961238,
            -0.02165588522478,
            -0.05656260778952,
            0.08607493592760,
            -0.03375544339786,
            -0.04216579932754,
            0.06416711490648,
            -0.03444708260844,
            0.00697275872241,
        ],
        ayule: [
            1.00000000000000,
            -5.24727318348167,
            10.60821585192244,
            -8.74127665810413,
            -1.33906071371683,
            8.07972882096606,
            -5.46179918950847,
            0.54318070652536,
            0.87450969224280,
            -0.34656083539754,
            0.03034796843589,
        ],
        bbutter: [0.99653501465135, -1.99307002930271, 0.99653501465135],
        abutter: [1.00000000000000, -1.99305802314321, 0.99308203546221],
    },
    ReplayGainFreqInfo {
        sample_rate: 176400,
        byule: [
            0.00268568524529,
            -0.00852379426080,
            0.00852704191347,
            0.00146116310295,
            -0.00950855828762,
            0.00625449515499,
            0.00116183868722,
            -0.00362461417136,
            0.00203961000134,
            -0.00050664587933,
            0.00004327455427,
        ],
        ayule: [
            1.00000000000000,
            -5.57512782763045,
            12.44291056065794,
            -12.87462799681221,
            3.08554846961576,
            6.62493459880692,
            -7.07662766313248,
            2.51175542736441,
            0.06731510802735,
            -0.24567753819213,
            0.03961404162376,
        ],
        bbutter: [0.99622916581118, -1.99245833162236, 0.99622916581118],
        abutter: [1.00000000000000, -1.99244411238133, 0.99247255086339],
    },
    ReplayGainFreqInfo {
        sample_rate: 144000,
        byule: [
            0.00639682359450,
            -0.02556437970955,
            0.04230854400938,
            -0.03722462201267,
            0.01718514827295,
            0.00610592243009,
            -0.03065965747365,
            0.04345745003539,
            -0.03298592681309,
            0.01320937236809,
            -0.00220304127757,
        ],
        ayule: [
            1.00000000000000,
            -6.14814623523425,
            15.80002457141566,
            -20.78487587686937,
            11.98848552310315,
            3.36462015062606,
            -10.22419868359470,
            6.65599702146473,
            -1.67141861110485,
            -0.05417956536718,
            0.07374767867406,
        ],
        bbutter: [0.99538268958706, -1.99076537917413, 0.99538268958706],
        abutter: [1.00000000000000, -1.99074405950505, 0.99078669884321],
    },
    ReplayGainFreqInfo {
        sample_rate: 128000,
        byule: [
            0.00553120584305,
            -0.02112620545016,
            0.03549076243117,
            -0.03362498312306,
            0.01425867248183,
            0.01344686928787,
            -0.03392770787836,
            0.03464136459530,
            -0.02039116051549,
            0.00667420794705,
            -0.00093763762995,
        ],
        ayule: [
            1.00000000000000,
            -6.14581710839925,
            16.04785903675838,
            -22.19089131407749,
            15.24756471580286,
            -0.52001440400238,
            -8.00488641699940,
            6.60916094768855,
            -2.37856022810923,
            0.33106947986101,
            0.00459820832036,
        ],
        bbutter: [0.99480702681278, -1.98961405362557, 0.99480702681278],
        abutter: [1.00000000000000, -1.98958708647324, 0.98964102077790],
    },
    ReplayGainFreqInfo {
        sample_rate: 112000,
        byule: [
            0.00528778718259,
            -0.01893240907245,
            0.03185982561867,
            -0.02926260297838,
            0.00715743034072,
            0.01985743355827,
            -0.03222614850941,
            0.02565681978192,
            -0.01210662313473,
            0.00325436284541,
            -0.00044173593001,
        ],
        ayule: [
            1.00000000000000,
            -6.24932108456288,
            17.42344320538476,
            -27.86819709054896,
            26.79087344681326,
            -13.43711081485123,
            -0.66023612948173,
            6.03658091814935,
            -4.24926577030310,
            1.40829268709186,
            -0.19480852628112,
        ],
        bbutter: [0.99406737810867, -1.98813475621734, 0.99406737810867],
        abutter: [1.00000000000000, -1.98809955990514, 0.98816995252954],
    },
    ReplayGainFreqInfo {
        sample_rate: 96000,
        byule: [
            0.00588138296683,
            -0.01613559730421,
            0.02184798954216,
            -0.01742490405317,
            0.00464635643780,
            0.01117772513205,
            -0.02123865824368,
            0.01959354413350,
            -0.01079720643523,
            0.00352183686289,
            -0.00063124341421,
        ],
        ayule: [
            1.00000000000000,
            -5.97808823642008,
            16.21362507964068,
            -25.72923730652599,
            25.40470663139513,
            -14.66166287771134,
            2.81597484359752,
            2.51447125969733,
            -2.23575306985286,
            0.75788151036791,
            -0.10078025199029,
        ],
        bbutter: [0.99308203517541, -1.98616407035082, 0.99308203517541],
        abutter: [1.00000000000000, -1.98611621154089, 0.98621192916075],
    },
    ReplayGainFreqInfo {
        sample_rate: 88200,
        byule: [
            0.02667482047416,
            -0.11377479336097,
            0.23063167910965,
            -0.30726477945593,
            0.33188520686529,
            -0.33862680249063,
            0.31807161531340,
            -0.23730796929880,
            0.12273894790371,
            -0.03840017967282,
            0.00549673387936,
        ],
        ayule: [
            1.00000000000000,
            -6.31836451657302,
            18.31351310801799,
            -31.88210014815921,
            36.53792146976740,
            -28.23393036467559,
            14.24725258227189,
            -4.04670980012854,
            0.18865757280515,
            0.25420333563908,
            -0.06012333531065,
        ],
        bbutter: [0.99247255046129, -1.98494510092259, 0.99247255046129],
        abutter: [1.00000000000000, -1.98488843762335, 0.98500176422183],
    },
    ReplayGainFreqInfo {
        sample_rate: 64000,
        byule: [
            0.02613056568174,
            -0.08128786488109,
            0.14937282347325,
            -0.21695711675126,
            0.25010286673402,
            -0.23162283619278,
            0.17424041833052,
            -0.10299599216680,
            0.04258696481981,
            -0.00977952936493,
            0.00105325558889,
        ],
        ayule: [
            1.00000000000000,
            -5.73625477092119,
            16.15249794355035,
            -29.68654912464508,
            39.55706155674083,
            -39.82524556246253,
            30.50605345013009,
            -17.43051772821245,
            7.05154573908017,
            -1.80783839720514,
            0.22127840210813,
        ],
        bbutter: [0.98964101933472, -1.97928203866944, 0.98964101933472],
        abutter: [1.00000000000000, -1.97917472731009, 0.97938935002880],
    },
    ReplayGainFreqInfo {
        sample_rate: 56000,
        byule: [
            0.03144914734085,
            -0.06151729206963,
            0.08066788708145,
            -0.09737939921516,
            0.08943210803999,
            -0.06989984672010,
            0.04926972841044,
            -0.03161257848451,
            0.01456837493506,
            -0.00316015108496,
            0.00132807215875,
        ],
        ayule: [
            1.00000000000000,
            -4.87377313090032,
            12.03922160140209,
            -20.10151118381395,
            25.10388534415171,
            -24.29065560815903,
            18.27158469090663,
            -10.45249552560593,
            4.30319491872003,
            -1.13716992070185,
            0.14510733527035,
        ],
        bbutter: [0.98816995007392, -1.97633990014784, 0.98816995007392],
        abutter: [1.00000000000000, -1.97619994516973, 0.97647985512594],
    },
    ReplayGainFreqInfo {
        sample_rate: 48000,
        byule: [
            0.03857599435200,
            -0.02160367184185,
            -0.00123395316851,
            -0.00009291677959,
            -0.01655260341619,
            0.02161526843274,
            -0.02074045215285,
            0.00594298065125,
            0.00306428023191,
            0.00012025322027,
            0.00288463683916,
        ],
        ayule: [
            1.00000000000000,
            -3.84664617118067,
            7.81501653005538,
            -11.34170355132042,
            13.05504219327545,
            -12.28759895145294,
            9.48293806319790,
            -5.87257861775999,
            2.75465861874613,
            -0.86984376593551,
            0.13919314567432,
        ],
        bbutter: [0.98621192462708, -1.97242384925416, 0.98621192462708],
        abutter: [1.00000000000000, -1.97223372919527, 0.97261396931306],
    },
    ReplayGainFreqInfo {
        sample_rate: 44100,
        byule: [
            0.05418656406430,
            -0.02911007808948,
            -0.00848709379851,
            -0.00851165645469,
            -0.00834990904936,
            0.02245293253339,
            -0.02596338512915,
            0.01624864962975,
            -0.00240879051584,
            0.00674613682247,
            -0.00187763777362,
        ],
        ayule: [
            1.00000000000000,
            -3.47845948550071,
            6.36317777566148,
            -8.54751527471874,
            9.47693607801280,
            -8.81498681370155,
            6.85401540936998,
            -4.39470996079559,
            2.19611684890774,
            -0.75104302451432,
            0.13149317958808,
        ],
        bbutter: [0.98500175787242, -1.97000351574484, 0.98500175787242],
        abutter: [1.00000000000000, -1.96977855582618, 0.97022847566350],
    },
    ReplayGainFreqInfo {
        sample_rate: 37800,
        byule: [
            0.08717879977844,
            -0.01000374016172,
            -0.06265852122368,
            -0.01119328800950,
            -0.00114279372960,
            0.02081333954769,
            -0.01603261863207,
            0.01936763028546,
            0.00760044736442,
            -0.00303979112271,
            -0.00075088605788,
        ],
        ayule: [
            1.00000000000000,
            -2.62816311472146,
            3.53734535817992,
            -3.81003448678921,
            3.91291636730132,
            -3.53518605896288,
            2.71356866157873,
            -1.86723311846592,
            1.12075382367659,
            -0.48574086886890,
            0.11330544663849,
        ],
        bbutter: [0.98252400815195, -1.96504801630391, 0.98252400815195],
        abutter: [1.00000000000000, -1.96474258269041, 0.96535344991740],
    },
    ReplayGainFreqInfo {
        sample_rate: 32000,
        byule: [
            0.15457299681924,
            -0.09331049056315,
            -0.06247880153653,
            0.02163541888798,
            -0.05588393329856,
            0.04781476674921,
            0.00222312597743,
            0.03174092540049,
            -0.01390589421898,
            0.00651420667831,
            -0.00881362733839,
        ],
        ayule: [
            1.00000000000000,
            -2.37898834973084,
            2.84868151156327,
            -2.64577170229825,
            2.23697657451713,
            -1.67148153367602,
            1.00595954808547,
            -0.45953458054983,
            0.16378164858596,
            -0.05032077717131,
            0.02347897407020,
        ],
        bbutter: [0.97938932735214, -1.95877865470428, 0.97938932735214],
        abutter: [1.00000000000000, -1.95835380975398, 0.95920349965459],
    },
    ReplayGainFreqInfo {
        sample_rate: 24000,
        byule: [
            0.30296907319327,
            -0.22613988682123,
            -0.08587323730772,
            0.03282930172664,
            -0.00915702933434,
            -0.02364141202522,
            -0.00584456039913,
            0.06276101321749,
            -0.00000828086748,
            0.00205861885564,
            -0.02950134983287,
        ],
        ayule: [
            1.00000000000000,
            -1.61273165137247,
            1.07977492259970,
            -0.25656257754070,
            -0.16276719120440,
            -0.22638893773906,
            0.39120800788284,
            -0.22138138954925,
            0.04500235387352,
            0.02005851806501,
            0.00302439095741,
        ],
        bbutter: [0.97531843204928, -1.95063686409857, 0.97531843204928],
        abutter: [1.00000000000000, -1.95002759149878, 0.95124613669835],
    },
    ReplayGainFreqInfo {
        sample_rate: 22050,
        byule: [
            0.33642304856132,
            -0.25572241425570,
            -0.11828570177555,
            0.11921148675203,
            -0.07834489609479,
            -0.00469977914380,
            -0.00589500224440,
            0.05724228140351,
            0.00832043980773,
            -0.01635381384540,
            -0.01760176568150,
        ],
        ayule: [
            1.00000000000000,
            -1.49858979367799,
            0.87350271418188,
            0.12205022308084,
            -0.80774944671438,
            0.47854794562326,
            -0.12453458140019,
            -0.04067510197014,
            0.08333755284107,
            -0.04237348025746,
            0.02977207319925,
        ],
        bbutter: [0.97316523498161, -1.94633046996323, 0.97316523498161],
        abutter: [1.00000000000000, -1.94561023566527, 0.94705070426118],
    },
    ReplayGainFreqInfo {
        sample_rate: 18900,
        byule: [
            0.38524531015142,
            -0.27682212062067,
            -0.09980181488805,
            0.09951486755646,
            -0.08934020156622,
            -0.00322369330199,
            -0.00110329090689,
            0.03784509844682,
            0.01683906213303,
            -0.01147039862572,
            -0.01941767987192,
        ],
        ayule: [
            1.00000000000000,
            -1.29708918404534,
            0.90399339674203,
            -0.29613799017877,
            -0.42326645916207,
            0.37934887402200,
            -0.37919795944938,
            0.23410283284785,
            -0.03892971758879,
            0.00403009552351,
            0.03640166626278,
        ],
        bbutter: [0.96535326815829, -1.93070653631658, 0.96535326815829],
        abutter: [1.00000000000000, -1.92950577983524, 0.93190729279793],
    },
    ReplayGainFreqInfo {
        sample_rate: 16000,
        byule: [
            0.44915256608450,
            -0.14351757464547,
            -0.22784394429749,
            -0.01419140100551,
            0.04078262797139,
            -0.12398163381748,
            0.04097565135648,
            0.10478503600251,
            -0.01863887810927,
            -0.03193428438915,
            0.00541907748707,
        ],
        ayule: [
            1.00000000000000,
            -0.62820619233671,
            0.29661783706366,
            -0.37256372942400,
            0.00213767857124,
            -0.42029820170918,
            0.22199650564824,
            0.00613424350682,
            0.06747620744683,
            0.05784820375801,
            0.03222754072173,
        ],
        bbutter: [0.96454515552826, -1.92909031105652, 0.96454515552826],
        abutter: [1.00000000000000, -1.92783286977036, 0.93034775234268],
    },
    ReplayGainFreqInfo {
        sample_rate: 12000,
        byule: [
            0.56619470757641,
            -0.75464456939302,
            0.16242137742230,
            0.16744243493672,
            -0.18901604199609,
            0.30931782841830,
            -0.27562961986224,
            0.00647310677246,
            0.08647503780351,
            -0.03788984554840,
            -0.00588215443421,
        ],
        ayule: [
            1.00000000000000,
            -1.04800335126349,
            0.29156311971249,
            -0.26806001042947,
            0.00819999645858,
            0.45054734505008,
            -0.33032403314006,
            0.06739368333110,
            -0.04784254229033,
            0.01639907836189,
            0.01807364323573,
        ],
        bbutter: [0.96009142950541, -1.92018285901082, 0.96009142950541],
        abutter: [1.00000000000000, -1.91858953033784, 0.92177618768381],
    },
    ReplayGainFreqInfo {
        sample_rate: 11025,
        byule: [
            0.58100494960553,
            -0.53174909058578,
            -0.14289799034253,
            0.17520704835522,
            0.02377945217615,
            0.15558449135573,
            -0.25344790059353,
            0.01628462406333,
            0.06920467763959,
            -0.03721611395801,
            -0.00749618797172,
        ],
        ayule: [
            1.00000000000000,
            -0.51035327095184,
            -0.31863563325245,
            -0.20256413484477,
            0.14728154134330,
            0.38952639978999,
            -0.23313271880868,
            -0.05246019024463,
            -0.02505961724053,
            0.02442357316099,
            0.01818801111503,
        ],
        bbutter: [0.95856916599601, -1.91713833199203, 0.95856916599601],
        abutter: [1.00000000000000, -1.91542108074780, 0.91885558323625],
    },
    ReplayGainFreqInfo {
        sample_rate: 8000,
        byule: [
            0.53648789255105,
            -0.42163034350696,
            -0.00275953611929,
            0.04267842219415,
            -0.10214864179676,
            0.14590772289388,
            -0.02459864859345,
            -0.11202315195388,
            -0.04060034127000,
            0.04788665548180,
            -0.02217936801134,
        ],
        ayule: [
            1.00000000000000,
            -0.25049871956020,
            -0.43193942311114,
            -0.03424681017675,
            -0.04678328784242,
            0.26408300200955,
            0.15113130533216,
            -0.17556493366449,
            -0.18823009262115,
            0.05477720428674,
            0.04704409688120,
        ],
        bbutter: [0.94597685600279, -1.89195371200558, 0.94597685600279],
        abutter: [1.00000000000000, -1.88903307939452, 0.89487434461664],
    },
];

/// `af_replaygain.c` - ReplayGain scanner.
pub struct ReplayGainFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `track_gain` (float, default 0, exported read-only).
    pub track_gain: f32,
    /// `track_peak` (float, default 0, exported read-only).
    pub track_peak: f32,
    histogram: [u32; HISTOGRAM_SLOTS],
    peak: f32,
    gain: f32,
    yule_hist_i: usize,
    butter_hist_i: usize,
    yule_coeff_a: &'static [f64; YULE_ORDER + 1],
    yule_coeff_b: &'static [f64; YULE_ORDER + 1],
    butter_coeff_a: &'static [f64; BUTTER_ORDER + 1],
    butter_coeff_b: &'static [f64; BUTTER_ORDER + 1],
    yule_hist_a: [f32; 256],
    yule_hist_b: [f32; 256],
    butter_hist_a: [f32; 256],
    butter_hist_b: [f32; 256],
    /// `FilterLink.min_samples == max_samples == sample_rate / 20`: the
    /// framework repackages the input into frames of that size (a partial
    /// frame at EOF), modelled with this FIFO of packed FLT samples.
    pending: Vec<u8>,
    frame_size: usize,
    configured: bool,
    finished: bool,
}

impl ReplayGainFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLT],
            )],
            out_pads: Vec::new(),
            track_gain: 0.0,
            track_peak: 0.0,
            histogram: [0; HISTOGRAM_SLOTS],
            peak: 0.0,
            gain: 0.0,
            yule_hist_i: 20,
            butter_hist_i: 4,
            yule_coeff_a: &FREQINFOS[0].ayule,
            yule_coeff_b: &FREQINFOS[0].byule,
            butter_coeff_a: &FREQINFOS[0].abutter,
            butter_coeff_b: &FREQINFOS[0].bbutter,
            yule_hist_a: [0.0; 256],
            yule_hist_b: [0.0; 256],
            butter_hist_a: [0.0; 256],
            butter_hist_b: [0.0; 256],
            pending: Vec::new(),
            frame_size: 0,
            configured: false,
            finished: false,
        });
        walk_opts(args, &["track_gain", "track_peak"], |key, val| {
            match key {
                "track_gain" => f.track_gain = parse_float_opt(val, -(f32::MAX as f64), f32::MAX as f64)?,
                "track_peak" => f.track_peak = parse_float_opt(val, -(f32::MAX as f64), f32::MAX as f64)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        f.out_pads = vec![FilterPad::with_formats(
            "default",
            MEDIA_AUDIO,
            &[AV_SAMPLE_FMT_FLT],
        )];
        Ok(f)
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLT {
            return Err(EINVAL);
        }
        if link.channels != 2 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        let Some(info) = FREQINFOS.iter().find(|i| i.sample_rate == link.sample_rate) else {
            return Err(EINVAL);
        };
        self.yule_coeff_a = &info.ayule;
        self.yule_coeff_b = &info.byule;
        self.butter_coeff_a = &info.abutter;
        self.butter_coeff_b = &info.bbutter;
        self.yule_hist_i = 20;
        self.butter_hist_i = 4;
        // config_input(): l->min_samples = l->max_samples = sample_rate / 20.
        self.frame_size = (link.sample_rate / 20).max(1) as usize;
        self.configured = true;
        Ok(())
    }

    /// One repackaged frame of `ns` FLT stereo samples (`filter_frame`).
    fn process(&mut self, samples: &[u8], ns: usize) {
        let mut out = vec![0u8; ns * 2 * 4];
        Self::calc_stereo_peak(samples, ns, &mut self.peak);
        let inbuf = samples.to_vec();
        self.yule_filter_stereo_samples(&inbuf, &mut out, ns);
        self.butter_filter_stereo_samples(&mut out, ns);
        let level = (100.0 * Self::calc_stereo_rms(&out, ns)).floor();
        let level = av_clip64(level.round_ties_even() as i64, 0, HISTOGRAM_SLOTS as i64 - 1);
        self.histogram[level as usize] += 1;
    }

    /// `request_frame()` at EOF: flush the partial repackaged frame, then
    /// compute the exported gain/peak.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        let rem = self.pending.len() / 8;
        if rem > 0 {
            let chunk = std::mem::take(&mut self.pending);
            self.process(&chunk, rem);
        }
        self.gain = Self::calc_replaygain(&self.histogram);
        self.track_gain = self.gain;
        self.track_peak = self.peak;
        self.finished = true;
    }

    /// The loudness histogram (one entry per input sample).
    pub fn histogram(&self) -> &[u32; HISTOGRAM_SLOTS] {
        &self.histogram
    }

    /// The two `av_log` lines of `request_frame` (`%+.2f` and `%.6f`).
    pub fn log_lines(&self) -> Vec<String> {
        vec![
            format!("track_gain = {:+.2} dB", f64::from(self.gain)),
            format!("track_peak = {:.6}", f64::from(self.peak)),
        ]
    }

    /// `calc_replaygain()` - including the wrapping `uint32_t` arithmetic.
    fn calc_replaygain(histogram: &[u32; HISTOGRAM_SLOTS]) -> f32 {
        let mut loud_count: u32 = 0;
        let mut total_windows: u32 = 0;
        for i in 0..HISTOGRAM_SLOTS {
            total_windows = total_windows.wrapping_add(histogram[i]);
        }
        let mut i: i32 = HISTOGRAM_SLOTS as i32;
        loop {
            if i == 0 {
                i -= 1;
                break;
            }
            i -= 1;
            loud_count = loud_count.wrapping_add(histogram[i as usize]);
            if loud_count.wrapping_mul(20) >= total_windows {
                break;
            }
        }
        let gain = 64.54 - f64::from(i) / 100.0;
        av_clipf(gain as f32, -24.0, 64.0)
    }

    /// `calc_stereo_peak()`.
    fn calc_stereo_peak(samples: &[u8], nb_samples: usize, peak_p: &mut f32) {
        let mut peak = 0.0f32;
        for n in 0..nb_samples {
            let l = read_f32(samples, n * 2);
            let r = read_f32(samples, n * 2 + 1);
            if l > peak {
                peak = l;
            } else if -l > peak {
                peak = -l;
            }
            if r > peak {
                peak = r;
            } else if -r > peak {
                peak = -r;
            }
        }
        *peak_p = if peak > *peak_p { peak } else { *peak_p };
    }

    /// `calc_stereo_rms()`.
    fn calc_stereo_rms(samples: &[u8], nb_samples: usize) -> f64 {
        let mut sum = 1e-16f64;
        for n in 0..nb_samples {
            // C: `sum += samples[0] * samples[0] + samples[1] * samples[1]`
            // computes both products and their sum in float, then adds the
            // float result to the double accumulator.
            let l = read_f32(samples, n * 2);
            let r = read_f32(samples, n * 2 + 1);
            sum += f64::from(l * l + r * r);
        }
        10.0 * (sum / nb_samples as f64).log10() + 90.0 - 3.0
    }

    /// `butter_filter_stereo_samples()`.
    fn butter_filter_stereo_samples(&mut self, samples: &mut [u8], nb_samples: usize) {
        let coeff_a = self.butter_coeff_a;
        let coeff_b = self.butter_coeff_b;
        let mut i = self.butter_hist_i;

        // Clear tiny history to prevent denormals.
        let mut j: i32 = -4;
        while j < 0 {
            let idx = (i as i32 + j) as usize;
            if self.butter_hist_a[idx].abs() > 1e-10f32
                || self.butter_hist_b[idx].abs() > 1e-10f32
            {
                break;
            }
            j += 1;
        }
        if j == 0 {
            self.butter_hist_a = [0.0; 256];
            self.butter_hist_b = [0.0; 256];
        }

        for n in 0..nb_samples {
            let l = read_f32(samples, n * 2);
            let r = read_f32(samples, n * 2 + 1);
            self.butter_hist_b[i] = l;
            self.butter_hist_b[i + 1] = r;
            let mut left = f64::from(self.butter_hist_b[i]) * coeff_b[0];
            let mut right = f64::from(self.butter_hist_b[i + 1]) * coeff_b[0];
            left += f64::from(self.butter_hist_b[i - 2]) * coeff_b[1]
                - f64::from(self.butter_hist_a[i - 2]) * coeff_a[1];
            right += f64::from(self.butter_hist_b[i - 1]) * coeff_b[1]
                - f64::from(self.butter_hist_a[i - 1]) * coeff_a[1];
            left += f64::from(self.butter_hist_b[i - 4]) * coeff_b[2]
                - f64::from(self.butter_hist_a[i - 4]) * coeff_a[2];
            right += f64::from(self.butter_hist_b[i - 3]) * coeff_b[2]
                - f64::from(self.butter_hist_a[i - 3]) * coeff_a[2];
            self.butter_hist_a[i] = left as f32;
            self.butter_hist_a[i + 1] = right as f32;
            write_f32(samples, n * 2, self.butter_hist_a[i]);
            write_f32(samples, n * 2 + 1, self.butter_hist_a[i + 1]);
            i += 2;
            if i == 256 {
                self.butter_hist_a.copy_within(252..256, 0);
                self.butter_hist_b.copy_within(252..256, 0);
                i = 4;
            }
        }
        self.butter_hist_i = i;
    }

    /// `yule_filter_stereo_samples()`.
    fn yule_filter_stereo_samples(&mut self, src: &[u8], dst: &mut [u8], nb_samples: usize) {
        let coeff_a = self.yule_coeff_a;
        let coeff_b = self.yule_coeff_b;
        let mut i = self.yule_hist_i;

        let mut j: i32 = -20;
        while j < 0 {
            let idx = (i as i32 + j) as usize;
            if self.yule_hist_a[idx].abs() > 1e-10f32 || self.yule_hist_b[idx].abs() > 1e-10f32
            {
                break;
            }
            j += 1;
        }
        if j == 0 {
            self.yule_hist_a = [0.0; 256];
            self.yule_hist_b = [0.0; 256];
        }

        for n in 0..nb_samples {
            let l = read_f32(src, n * 2);
            let r = read_f32(src, n * 2 + 1);
            self.yule_hist_b[i] = l;
            self.yule_hist_b[i + 1] = r;
            let mut left = f64::from(self.yule_hist_b[i]) * coeff_b[0];
            let mut right = f64::from(self.yule_hist_b[i + 1]) * coeff_b[0];
            left += f64::from(self.yule_hist_b[i - 2]) * coeff_b[1]
                - f64::from(self.yule_hist_a[i - 2]) * coeff_a[1];
            right += f64::from(self.yule_hist_b[i - 1]) * coeff_b[1]
                - f64::from(self.yule_hist_a[i - 1]) * coeff_a[1];
            left += f64::from(self.yule_hist_b[i - 4]) * coeff_b[2]
                - f64::from(self.yule_hist_a[i - 4]) * coeff_a[2];
            right += f64::from(self.yule_hist_b[i - 3]) * coeff_b[2]
                - f64::from(self.yule_hist_a[i - 3]) * coeff_a[2];
            left += f64::from(self.yule_hist_b[i - 6]) * coeff_b[3]
                - f64::from(self.yule_hist_a[i - 6]) * coeff_a[3];
            right += f64::from(self.yule_hist_b[i - 5]) * coeff_b[3]
                - f64::from(self.yule_hist_a[i - 5]) * coeff_a[3];
            left += f64::from(self.yule_hist_b[i - 8]) * coeff_b[4]
                - f64::from(self.yule_hist_a[i - 8]) * coeff_a[4];
            right += f64::from(self.yule_hist_b[i - 7]) * coeff_b[4]
                - f64::from(self.yule_hist_a[i - 7]) * coeff_a[4];
            left += f64::from(self.yule_hist_b[i - 10]) * coeff_b[5]
                - f64::from(self.yule_hist_a[i - 10]) * coeff_a[5];
            right += f64::from(self.yule_hist_b[i - 9]) * coeff_b[5]
                - f64::from(self.yule_hist_a[i - 9]) * coeff_a[5];
            left += f64::from(self.yule_hist_b[i - 12]) * coeff_b[6]
                - f64::from(self.yule_hist_a[i - 12]) * coeff_a[6];
            right += f64::from(self.yule_hist_b[i - 11]) * coeff_b[6]
                - f64::from(self.yule_hist_a[i - 11]) * coeff_a[6];
            left += f64::from(self.yule_hist_b[i - 14]) * coeff_b[7]
                - f64::from(self.yule_hist_a[i - 14]) * coeff_a[7];
            right += f64::from(self.yule_hist_b[i - 13]) * coeff_b[7]
                - f64::from(self.yule_hist_a[i - 13]) * coeff_a[7];
            left += f64::from(self.yule_hist_b[i - 16]) * coeff_b[8]
                - f64::from(self.yule_hist_a[i - 16]) * coeff_a[8];
            right += f64::from(self.yule_hist_b[i - 15]) * coeff_b[8]
                - f64::from(self.yule_hist_a[i - 15]) * coeff_a[8];
            left += f64::from(self.yule_hist_b[i - 18]) * coeff_b[9]
                - f64::from(self.yule_hist_a[i - 18]) * coeff_a[9];
            right += f64::from(self.yule_hist_b[i - 17]) * coeff_b[9]
                - f64::from(self.yule_hist_a[i - 17]) * coeff_a[9];
            left += f64::from(self.yule_hist_b[i - 20]) * coeff_b[10]
                - f64::from(self.yule_hist_a[i - 20]) * coeff_a[10];
            right += f64::from(self.yule_hist_b[i - 19]) * coeff_b[10]
                - f64::from(self.yule_hist_a[i - 19]) * coeff_a[10];
            self.yule_hist_a[i] = left as f32;
            self.yule_hist_a[i + 1] = right as f32;
            write_f32(dst, n * 2, self.yule_hist_a[i]);
            write_f32(dst, n * 2 + 1, self.yule_hist_a[i + 1]);
            i += 2;
            if i == 256 {
                self.yule_hist_a.copy_within(236..256, 0);
                self.yule_hist_b.copy_within(236..256, 0);
                i = 20;
            }
        }
        self.yule_hist_i = i;
    }
}

impl FilterInstance for ReplayGainFilter {
    fn name(&self) -> &str {
        "replaygain"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_FLT {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let src = frame.plane(0);
        if src.len() < ns * 2 * 4 {
            return Err(EINVAL);
        }
        self.pending.extend_from_slice(&src[..ns * 2 * 4]);
        let fs = self.frame_size.max(1);
        while self.pending.len() >= fs * 8 {
            let chunk: Vec<u8> = self.pending.drain(..fs * 8).collect();
            self.process(&chunk, fs);
        }
        Ok(frame)
    }
    fn uninit(&mut self) {
        self.configured = false;
    }
}

// =================================================================== astats
//
// libavfilter/af_astats.c

const HISTOGRAM_SIZE: usize = 8192;
const HISTOGRAM_MAX: i64 = HISTOGRAM_SIZE as i64 - 1;

const MEASURE_ALL: u32 = u32::MAX;
const MEASURE_NONE: u32 = 0;

const MEASURE_DC_OFFSET: u32 = 1 << 0;
const MEASURE_MIN_LEVEL: u32 = 1 << 1;
const MEASURE_MAX_LEVEL: u32 = 1 << 2;
const MEASURE_MIN_DIFFERENCE: u32 = 1 << 3;
const MEASURE_MAX_DIFFERENCE: u32 = 1 << 4;
const MEASURE_MEAN_DIFFERENCE: u32 = 1 << 5;
const MEASURE_RMS_DIFFERENCE: u32 = 1 << 6;
const MEASURE_PEAK_LEVEL: u32 = 1 << 7;
const MEASURE_RMS_LEVEL: u32 = 1 << 8;
const MEASURE_RMS_PEAK: u32 = 1 << 9;
const MEASURE_RMS_TROUGH: u32 = 1 << 10;
const MEASURE_CREST_FACTOR: u32 = 1 << 11;
const MEASURE_FLAT_FACTOR: u32 = 1 << 12;
const MEASURE_PEAK_COUNT: u32 = 1 << 13;
const MEASURE_BIT_DEPTH: u32 = 1 << 14;
const MEASURE_DYNAMIC_RANGE: u32 = 1 << 15;
const MEASURE_ZERO_CROSSINGS: u32 = 1 << 16;
const MEASURE_ZERO_CROSSINGS_RATE: u32 = 1 << 17;
const MEASURE_NUMBER_OF_SAMPLES: u32 = 1 << 18;
const MEASURE_NUMBER_OF_NANS: u32 = 1 << 19;
const MEASURE_NUMBER_OF_INFS: u32 = 1 << 20;
const MEASURE_NUMBER_OF_DENORMALS: u32 = 1 << 21;
const MEASURE_NOISE_FLOOR: u32 = 1 << 22;
const MEASURE_NOISE_FLOOR_COUNT: u32 = 1 << 23;
const MEASURE_ENTROPY: u32 = 1 << 24;
const MEASURE_ABS_PEAK_COUNT: u32 = 1 << 25;

const MEASURE_MINMAXPEAK: u32 = MEASURE_MIN_LEVEL | MEASURE_MAX_LEVEL | MEASURE_PEAK_LEVEL;

/// The `measure` unit constants in upstream table order (prefix matching
/// walks this order).
const MEASURE_NAMES: &[(&str, u32)] = &[
    ("none", MEASURE_NONE),
    ("all", MEASURE_ALL),
    ("Bit_depth", MEASURE_BIT_DEPTH),
    ("Crest_factor", MEASURE_CREST_FACTOR),
    ("DC_offset", MEASURE_DC_OFFSET),
    ("Dynamic_range", MEASURE_DYNAMIC_RANGE),
    ("Entropy", MEASURE_ENTROPY),
    ("Flat_factor", MEASURE_FLAT_FACTOR),
    ("Max_difference", MEASURE_MAX_DIFFERENCE),
    ("Max_level", MEASURE_MAX_LEVEL),
    ("Mean_difference", MEASURE_MEAN_DIFFERENCE),
    ("Min_difference", MEASURE_MIN_DIFFERENCE),
    ("Min_level", MEASURE_MIN_LEVEL),
    ("Noise_floor", MEASURE_NOISE_FLOOR),
    ("Noise_floor_count", MEASURE_NOISE_FLOOR_COUNT),
    ("Number_of_Infs", MEASURE_NUMBER_OF_INFS),
    ("Number_of_NaNs", MEASURE_NUMBER_OF_NANS),
    ("Number_of_denormals", MEASURE_NUMBER_OF_DENORMALS),
    ("Number_of_samples", MEASURE_NUMBER_OF_SAMPLES),
    ("Peak_count", MEASURE_PEAK_COUNT),
    ("Peak_level", MEASURE_PEAK_LEVEL),
    ("RMS_difference", MEASURE_RMS_DIFFERENCE),
    ("RMS_level", MEASURE_RMS_LEVEL),
    ("RMS_peak", MEASURE_RMS_PEAK),
    ("RMS_trough", MEASURE_RMS_TROUGH),
    ("Zero_crossings", MEASURE_ZERO_CROSSINGS),
    ("Zero_crossings_rate", MEASURE_ZERO_CROSSINGS_RATE),
    ("Abs_Peak_count", MEASURE_ABS_PEAK_COUNT),
];

/// `ChannelStats`.
#[derive(Clone)]
struct ChannelStats {
    last: f64,
    last_non_zero: f64,
    min_non_zero: f64,
    sigma_x: f64,
    sigma_x2: f64,
    avg_sigma_x2: f64,
    min_sigma_x2: f64,
    max_sigma_x2: f64,
    min: f64,
    max: f64,
    nmin: f64,
    nmax: f64,
    min_run: f64,
    max_run: f64,
    min_runs: f64,
    max_runs: f64,
    min_diff: f64,
    max_diff: f64,
    diff1_sum: f64,
    diff1_sum_x2: f64,
    abs_peak: f64,
    mask: [u64; 4],
    min_count: u64,
    max_count: u64,
    abs_peak_count: u64,
    noise_floor_count: u64,
    zero_runs: u64,
    nb_samples: u64,
    nb_nans: u64,
    nb_infs: u64,
    nb_denormals: u64,
    win_samples: Vec<f64>,
    sorted_samples: Vec<f64>,
    ehistogram: Vec<u64>,
    lasti: i64,
    sorted_front: i32,
    sorted_back: i32,
    win_pos: i32,
    max_index: i32,
    noise_floor: f64,
    entropy: f64,
}

impl ChannelStats {
    fn new(tc_samples: usize) -> Self {
        Self {
            last: 0.0,
            last_non_zero: 0.0,
            min_non_zero: 0.0,
            sigma_x: 0.0,
            sigma_x2: 0.0,
            avg_sigma_x2: 0.0,
            min_sigma_x2: 0.0,
            max_sigma_x2: 0.0,
            min: 0.0,
            max: 0.0,
            nmin: 0.0,
            nmax: 0.0,
            min_run: 0.0,
            max_run: 0.0,
            min_runs: 0.0,
            max_runs: 0.0,
            min_diff: 0.0,
            max_diff: 0.0,
            diff1_sum: 0.0,
            diff1_sum_x2: 0.0,
            abs_peak: 0.0,
            mask: [0; 4],
            min_count: 0,
            max_count: 0,
            abs_peak_count: 0,
            noise_floor_count: 0,
            zero_runs: 0,
            nb_samples: 0,
            nb_nans: 0,
            nb_infs: 0,
            nb_denormals: 0,
            win_samples: vec![0.0; tc_samples],
            sorted_samples: vec![0.0; tc_samples],
            ehistogram: vec![0; HISTOGRAM_SIZE],
            lasti: 0,
            sorted_front: 0,
            sorted_back: 0,
            win_pos: 0,
            max_index: 0,
            noise_floor: 0.0,
            entropy: 0.0,
        }
    }
}

/// `llrint()` as the x86-64 `cvtsd2si` behaves: nearest-even, and the
/// indefinite integer (`INT64_MIN`) on overflow.
fn llrint_x86(v: f64) -> i64 {
    let r = v.round_ties_even();
    if r >= 9223372036854775808.0 {
        i64::MIN
    } else {
        r as i64
    }
}

/// `av_clip64()`.
fn av_clip64(a: i64, amin: i64, amax: i64) -> i64 {
    av_clip(a, amin, amax)
}

/// `calc_noise_floor()`.
fn calc_noise_floor(
    ss: &mut [f64],
    x: f64,
    px: f64,
    n: i32,
    ffront: &mut i32,
    bback: &mut i32,
) -> f64 {
    let ax = x.abs();
    let mut front = *ffront;
    let mut back = *bback;
    let mut empty = (front == back && ss[front as usize] == -1.0) as i32;

    if empty == 0 && px.abs() == ss[front as usize] {
        ss[front as usize] = -1.0;
        if back != front {
            front -= 1;
            if front < 0 {
                front = n - 1;
            }
        }
        empty = (front == back) as i32;
    }

    if empty == 0 && ax >= ss[front as usize] {
        loop {
            ss[front as usize] = -1.0;
            if back == front {
                empty = 1;
                break;
            }
            front -= 1;
            if front < 0 {
                front = n - 1;
            }
        }
    }

    while empty == 0 && ax >= ss[back as usize] {
        ss[back as usize] = -1.0;
        if back == front {
            empty = 1;
            break;
        }
        back += 1;
        if back >= n {
            back = 0;
        }
    }

    if empty == 0 {
        back -= 1;
        if back < 0 {
            back = n - 1;
        }
    }

    ss[back as usize] = ax;
    let r = ss[front as usize];

    *ffront = front;
    *bback = back;

    r
}

/// `update_minmax()`.
fn update_minmax(p: &mut ChannelStats, d: f64) {
    if d < p.min {
        p.min = d;
    }
    if d > p.max {
        p.max = d;
    }
}

/// `update_stat()`.
fn update_stat(mult: f64, tc_samples: usize, p: &mut ChannelStats, d: f64, nd: f64, i: i64) {
    let abs_d = d.abs();
    let drop;
    let noise_floor;
    let index;

    if p.abs_peak < abs_d {
        p.abs_peak = abs_d;
        p.abs_peak_count = 1;
    } else if p.abs_peak == abs_d {
        p.abs_peak_count += 1;
    }
    if d < p.min {
        p.min = d;
        p.nmin = nd;
        p.min_run = 1.0;
        p.min_runs = 0.0;
        p.min_count = 1;
    } else if d == p.min {
        p.min_count += 1;
        p.min_run = if d == p.last { p.min_run + 1.0 } else { 1.0 };
    } else if p.last == p.min {
        p.min_runs += p.min_run * p.min_run;
    }

    if d != 0.0 && d.abs() < p.min_non_zero {
        p.min_non_zero = d.abs();
    }

    if d > p.max {
        p.max = d;
        p.nmax = nd;
        p.max_run = 1.0;
        p.max_runs = 0.0;
        p.max_count = 1;
    } else if d == p.max {
        p.max_count += 1;
        p.max_run = if d == p.last { p.max_run + 1.0 } else { 1.0 };
    } else if p.last == p.max {
        p.max_runs += p.max_run * p.max_run;
    }

    if d != 0.0 {
        p.zero_runs += u64::from(ffsign(d) != ffsign(p.last_non_zero));
        p.last_non_zero = d;
    }

    p.sigma_x += nd;
    p.sigma_x2 += nd * nd;
    p.avg_sigma_x2 = p.avg_sigma_x2 * mult + (1.0 - mult) * nd * nd;
    if !p.last.is_nan() {
        p.min_diff = ffmin(p.min_diff, (d - p.last).abs());
        p.max_diff = ffmax(p.max_diff, (d - p.last).abs());
        p.diff1_sum += (d - p.last).abs();
        p.diff1_sum_x2 += (d - p.last) * (d - p.last);
    }
    p.mask[0] |= if i < 0 { (-i) as u64 } else { i as u64 };
    p.mask[1] |= i as u64;
    p.mask[2] &= i as u64;
    if !p.last.is_nan() {
        p.mask[3] |= (i ^ p.lasti) as u64;
    }
    p.lasti = i;
    p.last = d;

    drop = p.win_samples[p.win_pos as usize];
    p.win_samples[p.win_pos as usize] = nd;
    index = av_clip(
        llrint_x86(av_clipd(nd.abs(), 0.0, 1.0) * HISTOGRAM_MAX as f64),
        0,
        HISTOGRAM_MAX,
    );
    p.max_index = p.max_index.max(index as i32);
    p.ehistogram[index as usize] += 1;
    p.win_pos += 1;

    if p.win_pos as usize >= tc_samples {
        p.win_pos = 0;
    }

    if p.nb_samples >= tc_samples as u64 {
        p.max_sigma_x2 = ffmax(p.max_sigma_x2, p.avg_sigma_x2);
        p.min_sigma_x2 = ffmin(p.min_sigma_x2, p.avg_sigma_x2);
    }
    p.nb_samples += 1;

    noise_floor = calc_noise_floor(
        &mut p.sorted_samples,
        nd,
        drop,
        tc_samples as i32,
        &mut p.sorted_front,
        &mut p.sorted_back,
    );
    if p.nb_samples >= tc_samples as u64 {
        if p.noise_floor.is_nan() {
            p.noise_floor = noise_floor;
            p.noise_floor_count = 1;
        } else if noise_floor < p.noise_floor {
            p.noise_floor = noise_floor;
            p.noise_floor_count = 1;
        } else if noise_floor == p.noise_floor {
            p.noise_floor_count += 1;
        }
    }
}

/// `update_float_stat()` / `update_double_stat()` (same body).
fn update_fp_stat(p: &mut ChannelStats, d: f64, is_float: bool) {
    // fpclassify() on the sample as it was read.
    let cls = if is_float {
        classify_f32(d as f32)
    } else {
        classify_f64(d)
    };
    p.nb_nans += u64::from(cls == FpClass::Nan);
    p.nb_infs += u64::from(cls == FpClass::Infinite);
    p.nb_denormals += u64::from(cls == FpClass::Subnormal);
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum FpClass {
    Nan,
    Infinite,
    Zero,
    Subnormal,
    Normal,
}

fn classify_f64(d: f64) -> FpClass {
    if d.is_nan() {
        FpClass::Nan
    } else if d.is_infinite() {
        FpClass::Infinite
    } else if d == 0.0 {
        FpClass::Zero
    } else if d.abs() < f64::MIN_POSITIVE {
        FpClass::Subnormal
    } else {
        FpClass::Normal
    }
}

fn classify_f32(d: f32) -> FpClass {
    if d.is_nan() {
        FpClass::Nan
    } else if d.is_infinite() {
        FpClass::Infinite
    } else if d == 0.0 {
        FpClass::Zero
    } else if d.abs() < f32::MIN_POSITIVE {
        FpClass::Subnormal
    } else {
        FpClass::Normal
    }
}

/// `af_astats.c` - show time domain statistics about audio frames.
pub struct AStatsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `length` (double, default 0.05, 0..10).
    pub length: f64,
    /// `metadata` (bool, default 0).
    pub metadata: bool,
    /// `reset` (int, default 0, 0..INT_MAX).
    pub reset: i64,
    /// `measure_perchannel` (flags, default `all`).
    pub measure_perchannel: u32,
    /// `measure_overall` (flags, default `all`).
    pub measure_overall: u32,
    chstats: Vec<ChannelStats>,
    nb_channels: usize,
    tc_samples: u64,
    mult: f64,
    used: bool,
    nb_frames: i64,
    maxbitdepth: i64,
    is_float: bool,
    is_double: bool,
    configured: bool,
}

impl AStatsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[
                    AV_SAMPLE_FMT_S16,
                    AV_SAMPLE_FMT_S16P,
                    AV_SAMPLE_FMT_S32,
                    AV_SAMPLE_FMT_S32P,
                    AV_SAMPLE_FMT_S64,
                    AV_SAMPLE_FMT_S64P,
                    AV_SAMPLE_FMT_FLT,
                    AV_SAMPLE_FMT_FLTP,
                    AV_SAMPLE_FMT_DBL,
                    AV_SAMPLE_FMT_DBLP,
                ],
            )],
            out_pads: Vec::new(),
            length: 0.05,
            metadata: false,
            reset: 0,
            measure_perchannel: MEASURE_ALL,
            measure_overall: MEASURE_ALL,
            chstats: Vec::new(),
            nb_channels: 0,
            tc_samples: 0,
            mult: 0.0,
            used: false,
            nb_frames: 0,
            maxbitdepth: 0,
            is_float: false,
            is_double: false,
            configured: false,
        });
        walk_opts(
            args,
            &["length", "metadata", "reset", "measure_perchannel", "measure_overall"],
            |key, val| {
                match key {
                    "length" => f.length = parse_double_opt(val, 0.0, 10.0)?,
                    "metadata" => f.metadata = parse_bool_opt(val)?,
                    "reset" => f.reset = parse_int_opt(val, 0.0, f64::from(i32::MAX))?,
                    "measure_perchannel" => {
                        f.measure_perchannel =
                            parse_flags_opt(val, MEASURE_NAMES, MEASURE_ALL)?
                    }
                    "measure_overall" => {
                        f.measure_overall = parse_flags_opt(val, MEASURE_NAMES, MEASURE_ALL)?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(f)
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        if !self.in_pads[0].formats.contains(&link.format) {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        let channels = link.channels.max(0) as usize;
        if channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.nb_channels = channels;
        self.tc_samples = ffmax(self.length * f64::from(link.sample_rate) + 0.5, 1.0) as u64;
        let tc = self.tc_samples as usize;
        self.chstats = vec![ChannelStats::new(tc); channels];
        self.mult = (-1.0 / self.length / f64::from(link.sample_rate)).exp();
        self.nb_frames = 0;
        self.maxbitdepth = i64::from(av_get_bytes_per_sample(link.format)) * 8;
        self.is_double = link.format == AV_SAMPLE_FMT_DBL || link.format == AV_SAMPLE_FMT_DBLP;
        self.is_float = link.format == AV_SAMPLE_FMT_FLT || link.format == AV_SAMPLE_FMT_FLTP;
        self.reset_stats();
        self.configured = true;
        Ok(())
    }

    fn reset_stats(&mut self) {
        let tc = self.tc_samples as usize;
        for p in &mut self.chstats {
            p.min = f64::MAX;
            p.nmin = f64::MAX;
            p.min_sigma_x2 = f64::MAX;
            p.max = -f64::MAX;
            p.nmax = -f64::MAX;
            p.max_sigma_x2 = -f64::MAX;
            p.abs_peak = 0.0;
            p.min_non_zero = f64::MAX;
            p.min_diff = f64::MAX;
            p.max_diff = 0.0;
            p.sigma_x = 0.0;
            p.sigma_x2 = 0.0;
            p.avg_sigma_x2 = 0.0;
            p.min_run = 0.0;
            p.max_run = 0.0;
            p.min_runs = 0.0;
            p.max_runs = 0.0;
            p.diff1_sum = 0.0;
            p.diff1_sum_x2 = 0.0;
            p.mask[0] = 0;
            p.mask[1] = 0;
            p.mask[2] = !0;
            p.mask[3] = 0;
            p.min_count = 0;
            p.max_count = 0;
            p.abs_peak_count = 0;
            p.zero_runs = 0;
            p.nb_samples = 0;
            p.nb_nans = 0;
            p.nb_infs = 0;
            p.nb_denormals = 0;
            p.last = f64::NAN;
            p.noise_floor = f64::NAN;
            p.noise_floor_count = 0;
            p.entropy = 0.0;
            p.win_pos = 0;
            p.sorted_front = 0;
            p.sorted_back = 0;
            p.win_samples.iter_mut().for_each(|v| *v = 0.0);
            p.ehistogram.iter_mut().for_each(|v| *v = 0);
            for n in 0..tc {
                p.sorted_samples[n] = -1.0;
            }
        }
    }

    /// `bit_depth()`.
    fn bit_depth(maxbitdepth: i64, mask: &[u64; 4], depth: &mut [u32; 4]) {
        let result = maxbitdepth as u32;
        let mut amask = mask[1] & (!mask[2]);
        depth[0] = 0;
        for i in 0..result {
            depth[0] += u32::from((mask[0] & (1u64 << i)) != 0);
        }
        depth[1] = 0;
        for i in 0..result {
            depth[1] += u32::from((mask[1] & (1u64 << i)) != 0);
        }
        depth[2] = result;
        let mut i = 0u32;
        while i < result && (amask & 1) == 0 {
            depth[2] -= 1;
            amask >>= 1;
            i += 1;
        }
        depth[3] = 0;
        for i in 0..result {
            depth[3] += u32::from((mask[3] & (1u64 << i)) != 0);
        }
    }

    /// `calc_entropy()`.
    fn calc_entropy(p: &ChannelStats) -> f64 {
        let mut entropy = 0.0;
        for i in 0..HISTOGRAM_SIZE {
            let entry = p.ehistogram[i] as f64 / p.nb_samples as f64;
            if entry > 1e-8 {
                entropy += entry * entry.log2();
            }
        }
        -entropy / (HISTOGRAM_SIZE as f64).log2()
    }

    /// `set_meta()`.
    fn set_meta(metadata: &mut Option<rustmpeg_util::AVDictionary>, chan: i32, key: &str, val: f64) {
        let value = fmt_f(val);
        let key2 = if chan != 0 {
            format!("lavfi.astats.{chan}.{key}")
        } else {
            format!("lavfi.astats.{key}")
        };
        av_dict_set(metadata, Some(&key2), Some(&value), 0);
    }

    /// `set_metadata()` - injects the per-frame statistics into the frame
    /// dictionary.
    fn set_metadata(&mut self, metadata: &mut Option<rustmpeg_util::AVDictionary>) {
        let mut mask = [0u64; 4];
        let mut min_count = 0u64;
        let mut max_count = 0u64;
        let mut nb_samples = 0u64;
        let mut noise_floor_count = 0u64;
        let mut nb_nans = 0u64;
        let mut nb_infs = 0u64;
        let mut nb_denormals = 0u64;
        let mut abs_peak_count = 0u64;
        let mut min_runs = 0.0f64;
        let mut max_runs = 0.0f64;
        let mut min = f64::MAX;
        let mut max = -f64::MAX;
        let mut min_diff = f64::MAX;
        let mut max_diff = 0.0f64;
        let mut nmin = f64::MAX;
        let mut nmax = -f64::MAX;
        let mut max_sigma_x = 0.0f64;
        let mut diff1_sum = 0.0f64;
        let mut diff1_sum_x2 = 0.0f64;
        let mut sigma_x2 = 0.0f64;
        let mut noise_floor = 0.0f64;
        let mut entropy = 0.0f64;
        let mut min_sigma_x2 = f64::MAX;
        let mut max_sigma_x2 = -f64::MAX;
        let mut depth = [0u32; 4];

        mask[0] = 0;
        mask[1] = 0;
        mask[2] = !0;
        mask[3] = 0;

        for c in 0..self.nb_channels {
            let p = &mut self.chstats[c];
            if p.nb_samples < self.tc_samples {
                p.min_sigma_x2 = p.sigma_x2 / p.nb_samples as f64;
                p.max_sigma_x2 = p.min_sigma_x2;
            }
            min = ffmin(min, p.min);
            max = ffmax(max, p.max);
            nmin = ffmin(nmin, p.nmin);
            nmax = ffmax(nmax, p.nmax);
            min_diff = ffmin(min_diff, p.min_diff);
            max_diff = ffmax(max_diff, p.max_diff);
            diff1_sum += p.diff1_sum;
            diff1_sum_x2 += p.diff1_sum_x2;
            min_sigma_x2 = ffmin(min_sigma_x2, p.min_sigma_x2);
            max_sigma_x2 = ffmax(max_sigma_x2, p.max_sigma_x2);
            sigma_x2 += p.sigma_x2;
            noise_floor = ffmax(noise_floor, p.noise_floor);
            noise_floor_count += p.noise_floor_count;
            p.entropy = Self::calc_entropy(p);
            entropy += p.entropy;
            min_count += p.min_count;
            max_count += p.max_count;
            abs_peak_count += p.abs_peak_count;
            min_runs += p.min_runs;
            max_runs += p.max_runs;
            mask[0] |= p.mask[0];
            mask[1] |= p.mask[1];
            mask[2] &= p.mask[2];
            mask[3] |= p.mask[3];
            nb_samples += p.nb_samples;
            nb_nans += p.nb_nans;
            nb_infs += p.nb_infs;
            nb_denormals += p.nb_denormals;
            if p.sigma_x.abs() > max_sigma_x.abs() {
                max_sigma_x = p.sigma_x;
            }

            let chan = (c + 1) as i32;
            let mpc = self.measure_perchannel;
            if mpc & MEASURE_DC_OFFSET != 0 {
                Self::set_meta(metadata, chan, "DC_offset", p.sigma_x / p.nb_samples as f64);
            }
            if mpc & MEASURE_MIN_LEVEL != 0 {
                Self::set_meta(metadata, chan, "Min_level", p.min);
            }
            if mpc & MEASURE_MAX_LEVEL != 0 {
                Self::set_meta(metadata, chan, "Max_level", p.max);
            }
            if mpc & MEASURE_MIN_DIFFERENCE != 0 {
                Self::set_meta(metadata, chan, "Min_difference", p.min_diff);
            }
            if mpc & MEASURE_MAX_DIFFERENCE != 0 {
                Self::set_meta(metadata, chan, "Max_difference", p.max_diff);
            }
            if mpc & MEASURE_MEAN_DIFFERENCE != 0 {
                Self::set_meta(metadata, chan, "Mean_difference", p.diff1_sum / (p.nb_samples.wrapping_sub(1)) as f64);
            }
            if mpc & MEASURE_RMS_DIFFERENCE != 0 {
                Self::set_meta(metadata, chan, "RMS_difference", (p.diff1_sum_x2 / (p.nb_samples.wrapping_sub(1)) as f64).sqrt());
            }
            if mpc & MEASURE_PEAK_LEVEL != 0 {
                Self::set_meta(metadata, chan, "Peak_level", linear_to_db(ffmax(-p.nmin, p.nmax)));
            }
            if mpc & MEASURE_RMS_LEVEL != 0 {
                Self::set_meta(metadata, chan, "RMS_level", linear_to_db((p.sigma_x2 / p.nb_samples as f64).sqrt()));
            }
            if mpc & MEASURE_RMS_PEAK != 0 {
                Self::set_meta(metadata, chan, "RMS_peak", linear_to_db(p.max_sigma_x2.sqrt()));
            }
            if mpc & MEASURE_RMS_TROUGH != 0 {
                Self::set_meta(metadata, chan, "RMS_trough", linear_to_db(p.min_sigma_x2.sqrt()));
            }
            if mpc & MEASURE_CREST_FACTOR != 0 {
                Self::set_meta(metadata, chan, "Crest_factor", if p.sigma_x2 != 0.0 {
                    ffmax(-p.min, p.max) / (p.sigma_x2 / p.nb_samples as f64).sqrt()
                } else {
                    1.0
                });
            }
            if mpc & MEASURE_FLAT_FACTOR != 0 {
                Self::set_meta(metadata, chan, "Flat_factor", linear_to_db((p.min_runs + p.max_runs) / (p.min_count + p.max_count) as f64));
            }
            if mpc & MEASURE_PEAK_COUNT != 0 {
                Self::set_meta(metadata, chan, "Peak_count", (p.min_count + p.max_count) as f64);
            }
            if mpc & MEASURE_ABS_PEAK_COUNT != 0 {
                Self::set_meta(metadata, chan, "Peak_count", p.abs_peak_count as f64);
            }
            if mpc & MEASURE_NOISE_FLOOR != 0 {
                Self::set_meta(metadata, chan, "Noise_floor", linear_to_db(p.noise_floor));
            }
            if mpc & MEASURE_NOISE_FLOOR_COUNT != 0 {
                Self::set_meta(metadata, chan, "Noise_floor_count", p.noise_floor_count as f64);
            }
            if mpc & MEASURE_ENTROPY != 0 {
                Self::set_meta(metadata, chan, "Entropy", p.entropy);
            }
            if mpc & MEASURE_BIT_DEPTH != 0 {
                let pmask = p.mask;
                Self::bit_depth(self.maxbitdepth, &pmask, &mut depth);
                Self::set_meta(metadata, chan, "Bit_depth", f64::from(depth[0]));
                Self::set_meta(metadata, chan, "Bit_depth2", f64::from(depth[1]));
                Self::set_meta(metadata, chan, "Bit_depth3", f64::from(depth[2]));
                Self::set_meta(metadata, chan, "Bit_depth4", f64::from(depth[3]));
            }
            if mpc & MEASURE_DYNAMIC_RANGE != 0 {
                Self::set_meta(metadata, chan, "Dynamic_range", linear_to_db(2.0 * ffmax(p.min.abs(), p.max.abs()) / p.min_non_zero));
            }
            if mpc & MEASURE_ZERO_CROSSINGS != 0 {
                Self::set_meta(metadata, chan, "Zero_crossings", p.zero_runs as f64);
            }
            if mpc & MEASURE_ZERO_CROSSINGS_RATE != 0 {
                Self::set_meta(metadata, chan, "Zero_crossings_rate", p.zero_runs as f64 / p.nb_samples as f64);
            }
            if (self.is_float || self.is_double) && mpc & MEASURE_NUMBER_OF_NANS != 0 {
                Self::set_meta(metadata, chan, "Number of NaNs", p.nb_nans as f64);
            }
            if (self.is_float || self.is_double) && mpc & MEASURE_NUMBER_OF_INFS != 0 {
                Self::set_meta(metadata, chan, "Number of Infs", p.nb_infs as f64);
            }
            if (self.is_float || self.is_double) && mpc & MEASURE_NUMBER_OF_DENORMALS != 0 {
                Self::set_meta(metadata, chan, "Number of denormals", p.nb_denormals as f64);
            }
        }

        let mo = self.measure_overall;
        let nb_per_ch = nb_samples / self.nb_channels as u64;
        if mo & MEASURE_DC_OFFSET != 0 {
            Self::set_meta(metadata, 0, "Overall.DC_offset", max_sigma_x / (nb_per_ch as f64));
        }
        if mo & MEASURE_MIN_LEVEL != 0 {
            Self::set_meta(metadata, 0, "Overall.Min_level", min);
        }
        if mo & MEASURE_MAX_LEVEL != 0 {
            Self::set_meta(metadata, 0, "Overall.Max_level", max);
        }
        if mo & MEASURE_MIN_DIFFERENCE != 0 {
            Self::set_meta(metadata, 0, "Overall.Min_difference", min_diff);
        }
        if mo & MEASURE_MAX_DIFFERENCE != 0 {
            Self::set_meta(metadata, 0, "Overall.Max_difference", max_diff);
        }
        if mo & MEASURE_MEAN_DIFFERENCE != 0 {
            Self::set_meta(metadata, 0, "Overall.Mean_difference", diff1_sum / nb_samples.wrapping_sub(self.nb_channels as u64) as f64);
        }
        if mo & MEASURE_RMS_DIFFERENCE != 0 {
            Self::set_meta(metadata, 0, "Overall.RMS_difference", (diff1_sum_x2 / nb_samples.wrapping_sub(self.nb_channels as u64) as f64).sqrt());
        }
        if mo & MEASURE_PEAK_LEVEL != 0 {
            Self::set_meta(metadata, 0, "Overall.Peak_level", linear_to_db(ffmax(-nmin, nmax)));
        }
        if mo & MEASURE_RMS_LEVEL != 0 {
            Self::set_meta(metadata, 0, "Overall.RMS_level", linear_to_db((sigma_x2 / nb_samples as f64).sqrt()));
        }
        if mo & MEASURE_RMS_PEAK != 0 {
            Self::set_meta(metadata, 0, "Overall.RMS_peak", linear_to_db(max_sigma_x2.sqrt()));
        }
        if mo & MEASURE_RMS_TROUGH != 0 {
            Self::set_meta(metadata, 0, "Overall.RMS_trough", linear_to_db(min_sigma_x2.sqrt()));
        }
        if mo & MEASURE_FLAT_FACTOR != 0 {
            Self::set_meta(metadata, 0, "Overall.Flat_factor", linear_to_db((min_runs + max_runs) / (min_count + max_count) as f64));
        }
        if mo & MEASURE_PEAK_COUNT != 0 {
            Self::set_meta(metadata, 0, "Overall.Peak_count", f64::from((min_count + max_count) as f32) / self.nb_channels as f64);
        }
        if mo & MEASURE_ABS_PEAK_COUNT != 0 {
            Self::set_meta(metadata, 0, "Overall.Abs_Peak_count", f64::from(abs_peak_count as f32) / self.nb_channels as f64);
        }
        if mo & MEASURE_NOISE_FLOOR != 0 {
            Self::set_meta(metadata, 0, "Overall.Noise_floor", linear_to_db(noise_floor));
        }
        if mo & MEASURE_NOISE_FLOOR_COUNT != 0 {
            Self::set_meta(metadata, 0, "Overall.Noise_floor_count", noise_floor_count as f64 / self.nb_channels as f64);
        }
        if mo & MEASURE_ENTROPY != 0 {
            Self::set_meta(metadata, 0, "Overall.Entropy", entropy / self.nb_channels as f64);
        }
        if mo & MEASURE_BIT_DEPTH != 0 {
            Self::bit_depth(self.maxbitdepth, &mask, &mut depth);
            Self::set_meta(metadata, 0, "Overall.Bit_depth", f64::from(depth[0]));
            Self::set_meta(metadata, 0, "Overall.Bit_depth2", f64::from(depth[1]));
            Self::set_meta(metadata, 0, "Overall.Bit_depth3", f64::from(depth[2]));
            Self::set_meta(metadata, 0, "Overall.Bit_depth4", f64::from(depth[3]));
        }
        if mo & MEASURE_NUMBER_OF_SAMPLES != 0 {
            Self::set_meta(metadata, 0, "Overall.Number_of_samples", nb_per_ch as f64);
        }
        if (self.is_float || self.is_double) && mo & MEASURE_NUMBER_OF_NANS != 0 {
            Self::set_meta(metadata, 0, "Number of NaNs", f64::from(nb_nans as f32 / self.nb_channels as f32));
        }
        if (self.is_float || self.is_double) && mo & MEASURE_NUMBER_OF_INFS != 0 {
            Self::set_meta(metadata, 0, "Number of Infs", f64::from(nb_infs as f32 / self.nb_channels as f32));
        }
        if (self.is_float || self.is_double) && mo & MEASURE_NUMBER_OF_DENORMALS != 0 {
            Self::set_meta(metadata, 0, "Number of denormals", f64::from(nb_denormals as f32 / self.nb_channels as f32));
        }
    }

    /// `print_stats()`: the upstream `av_log` lines, in order.
    pub fn print_lines(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        let mut mask = [0u64; 4];
        let mut min_count = 0u64;
        let mut max_count = 0u64;
        let mut nb_samples = 0u64;
        let mut noise_floor_count = 0u64;
        let mut nb_nans = 0u64;
        let mut nb_infs = 0u64;
        let mut nb_denormals = 0u64;
        let mut abs_peak_count = 0u64;
        let mut min_runs = 0.0f64;
        let mut max_runs = 0.0f64;
        let mut min = f64::MAX;
        let mut max = -f64::MAX;
        let mut min_diff = f64::MAX;
        let mut max_diff = 0.0f64;
        let mut nmin = f64::MAX;
        let mut nmax = -f64::MAX;
        let mut max_sigma_x = 0.0f64;
        let mut diff1_sum_x2 = 0.0f64;
        let mut diff1_sum = 0.0f64;
        let mut sigma_x2 = 0.0f64;
        let mut noise_floor = 0.0f64;
        let mut entropy = 0.0f64;
        let mut min_sigma_x2 = f64::MAX;
        let mut max_sigma_x2 = -f64::MAX;
        let mut depth = [0u32; 4];

        mask[0] = 0;
        mask[1] = 0;
        mask[2] = !0;
        mask[3] = 0;

        for c in 0..self.nb_channels {
            let p = &mut self.chstats[c];
            if p.nb_samples == 0 && !self.used {
                continue;
            }
            if p.nb_samples < self.tc_samples {
                p.min_sigma_x2 = p.sigma_x2 / p.nb_samples as f64;
                p.max_sigma_x2 = p.min_sigma_x2;
            }
            min = ffmin(min, p.min);
            max = ffmax(max, p.max);
            nmin = ffmin(nmin, p.nmin);
            nmax = ffmax(nmax, p.nmax);
            min_diff = ffmin(min_diff, p.min_diff);
            max_diff = ffmax(max_diff, p.max_diff);
            diff1_sum_x2 += p.diff1_sum_x2;
            diff1_sum += p.diff1_sum;
            min_sigma_x2 = ffmin(min_sigma_x2, p.min_sigma_x2);
            max_sigma_x2 = ffmax(max_sigma_x2, p.max_sigma_x2);
            sigma_x2 += p.sigma_x2;
            noise_floor = ffmax(noise_floor, p.noise_floor);
            p.entropy = Self::calc_entropy(p);
            entropy += p.entropy;
            min_count += p.min_count;
            max_count += p.max_count;
            abs_peak_count += p.abs_peak_count;
            noise_floor_count += p.noise_floor_count;
            min_runs += p.min_runs;
            max_runs += p.max_runs;
            mask[0] |= p.mask[0];
            mask[1] |= p.mask[1];
            mask[2] &= p.mask[2];
            mask[3] |= p.mask[3];
            nb_samples += p.nb_samples;
            nb_nans += p.nb_nans;
            nb_infs += p.nb_infs;
            nb_denormals += p.nb_denormals;
            if p.sigma_x.abs() > max_sigma_x.abs() {
                max_sigma_x = p.sigma_x;
            }

            let mpc = self.measure_perchannel;
            if mpc != MEASURE_NONE {
                out.push(format!("Channel: {}", c + 1));
            }
            if mpc & MEASURE_DC_OFFSET != 0 {
                out.push(format!("DC offset: {}", fmt_f(p.sigma_x / p.nb_samples as f64)));
            }
            if mpc & MEASURE_MIN_LEVEL != 0 {
                out.push(format!("Min level: {}", fmt_f(p.min)));
            }
            if mpc & MEASURE_MAX_LEVEL != 0 {
                out.push(format!("Max level: {}", fmt_f(p.max)));
            }
            if mpc & MEASURE_MIN_DIFFERENCE != 0 {
                out.push(format!("Min difference: {}", fmt_f(p.min_diff)));
            }
            if mpc & MEASURE_MAX_DIFFERENCE != 0 {
                out.push(format!("Max difference: {}", fmt_f(p.max_diff)));
            }
            if mpc & MEASURE_MEAN_DIFFERENCE != 0 {
                out.push(format!("Mean difference: {}", fmt_f(p.diff1_sum / (p.nb_samples.wrapping_sub(1)) as f64)));
            }
            if mpc & MEASURE_RMS_DIFFERENCE != 0 {
                out.push(format!("RMS difference: {}", fmt_f((p.diff1_sum_x2 / (p.nb_samples.wrapping_sub(1)) as f64).sqrt())));
            }
            if mpc & MEASURE_PEAK_LEVEL != 0 {
                out.push(format!("Peak level dB: {}", fmt_f(linear_to_db(ffmax(-p.nmin, p.nmax)))));
            }
            if mpc & MEASURE_RMS_LEVEL != 0 {
                out.push(format!("RMS level dB: {}", fmt_f(linear_to_db((p.sigma_x2 / p.nb_samples as f64).sqrt()))));
            }
            if mpc & MEASURE_RMS_PEAK != 0 {
                out.push(format!("RMS peak dB: {}", fmt_f(linear_to_db(p.max_sigma_x2.sqrt()))));
            }
            if mpc & MEASURE_RMS_TROUGH != 0 && p.min_sigma_x2 != 1.0 {
                out.push(format!("RMS through dB: {}", fmt_f(linear_to_db(p.min_sigma_x2.sqrt()))));
            }
            if mpc & MEASURE_CREST_FACTOR != 0 {
                out.push(format!(
                    "Crest factor: {}",
                    fmt_f(if p.sigma_x2 != 0.0 {
                        ffmax(-p.nmin, p.nmax) / (p.sigma_x2 / p.nb_samples as f64).sqrt()
                    } else {
                        1.0
                    })
                ));
            }
            if mpc & MEASURE_FLAT_FACTOR != 0 {
                out.push(format!("Flat factor: {}", fmt_f(linear_to_db((p.min_runs + p.max_runs) / (p.min_count + p.max_count) as f64))));
            }
            if mpc & MEASURE_PEAK_COUNT != 0 {
                out.push(format!("Peak count: {}", (p.min_count + p.max_count) as i64));
            }
            if mpc & MEASURE_ABS_PEAK_COUNT != 0 {
                out.push(format!("Abs Peak count: {}", p.abs_peak_count as i64));
            }
            if mpc & MEASURE_NOISE_FLOOR != 0 {
                out.push(format!("Noise floor dB: {}", fmt_f(linear_to_db(p.noise_floor))));
            }
            if mpc & MEASURE_NOISE_FLOOR_COUNT != 0 {
                out.push(format!("Noise floor count: {}", p.noise_floor_count as i64));
            }
            if mpc & MEASURE_ENTROPY != 0 {
                out.push(format!("Entropy: {}", fmt_f(p.entropy)));
            }
            if mpc & MEASURE_BIT_DEPTH != 0 {
                let pmask = p.mask;
                Self::bit_depth(self.maxbitdepth, &pmask, &mut depth);
                out.push(format!("Bit depth: {}/{}/{}/{}", depth[0], depth[1], depth[2], depth[3]));
            }
            if mpc & MEASURE_DYNAMIC_RANGE != 0 {
                out.push(format!("Dynamic range: {}", fmt_f(linear_to_db(2.0 * ffmax(p.min.abs(), p.max.abs()) / p.min_non_zero))));
            }
            if mpc & MEASURE_ZERO_CROSSINGS != 0 {
                out.push(format!("Zero crossings: {}", p.zero_runs as i64));
            }
            if mpc & MEASURE_ZERO_CROSSINGS_RATE != 0 {
                out.push(format!("Zero crossings rate: {}", fmt_f(p.zero_runs as f64 / p.nb_samples as f64)));
            }
            if (self.is_float || self.is_double) && mpc & MEASURE_NUMBER_OF_NANS != 0 {
                out.push(format!("Number of NaNs: {}", p.nb_nans as i64));
            }
            if (self.is_float || self.is_double) && mpc & MEASURE_NUMBER_OF_INFS != 0 {
                out.push(format!("Number of Infs: {}", p.nb_infs as i64));
            }
            if (self.is_float || self.is_double) && mpc & MEASURE_NUMBER_OF_DENORMALS != 0 {
                out.push(format!("Number of denormals: {}", p.nb_denormals as i64));
            }
        }

        if nb_samples == 0 && !self.used {
            return out;
        }

        let mo = self.measure_overall;
        if mo != MEASURE_NONE {
            out.push("Overall".to_string());
        }
        let nb_per_ch = nb_samples / self.nb_channels as u64;
        if mo & MEASURE_DC_OFFSET != 0 {
            out.push(format!("DC offset: {}", fmt_f(max_sigma_x / nb_per_ch as f64)));
        }
        if mo & MEASURE_MIN_LEVEL != 0 {
            out.push(format!("Min level: {}", fmt_f(min)));
        }
        if mo & MEASURE_MAX_LEVEL != 0 {
            out.push(format!("Max level: {}", fmt_f(max)));
        }
        if mo & MEASURE_MIN_DIFFERENCE != 0 {
            out.push(format!("Min difference: {}", fmt_f(min_diff)));
        }
        if mo & MEASURE_MAX_DIFFERENCE != 0 {
            out.push(format!("Max difference: {}", fmt_f(max_diff)));
        }
        if mo & MEASURE_MEAN_DIFFERENCE != 0 {
            out.push(format!("Mean difference: {}", fmt_f(diff1_sum / nb_samples.wrapping_sub(self.nb_channels as u64) as f64)));
        }
        if mo & MEASURE_RMS_DIFFERENCE != 0 {
            out.push(format!("RMS difference: {}", fmt_f((diff1_sum_x2 / nb_samples.wrapping_sub(self.nb_channels as u64) as f64).sqrt())));
        }
        if mo & MEASURE_PEAK_LEVEL != 0 {
            out.push(format!("Peak level dB: {}", fmt_f(linear_to_db(ffmax(-nmin, nmax)))));
        }
        if mo & MEASURE_RMS_LEVEL != 0 {
            out.push(format!("RMS level dB: {}", fmt_f(linear_to_db((sigma_x2 / nb_samples as f64).sqrt()))));
        }
        if mo & MEASURE_RMS_PEAK != 0 {
            out.push(format!("RMS peak dB: {}", fmt_f(linear_to_db(max_sigma_x2.sqrt()))));
        }
        if mo & MEASURE_RMS_TROUGH != 0 && min_sigma_x2 != 1.0 {
            out.push(format!("RMS through dB: {}", fmt_f(linear_to_db(min_sigma_x2.sqrt()))));
        }
        if mo & MEASURE_FLAT_FACTOR != 0 {
            out.push(format!("Flat factor: {}", fmt_f(linear_to_db((min_runs + max_runs) / (min_count + max_count) as f64))));
        }
        if mo & MEASURE_PEAK_COUNT != 0 {
            out.push(format!("Peak count: {}", fmt_f((min_count + max_count) as f64 / self.nb_channels as f64)));
        }
        if mo & MEASURE_ABS_PEAK_COUNT != 0 {
            out.push(format!("Abs Peak count: {}", fmt_f(abs_peak_count as f64 / self.nb_channels as f64)));
        }
        if mo & MEASURE_NOISE_FLOOR != 0 {
            out.push(format!("Noise floor dB: {}", fmt_f(linear_to_db(noise_floor))));
        }
        if mo & MEASURE_NOISE_FLOOR_COUNT != 0 {
            out.push(format!("Noise floor count: {}", fmt_f(noise_floor_count as f64 / self.nb_channels as f64)));
        }
        if mo & MEASURE_ENTROPY != 0 {
            out.push(format!("Entropy: {}", fmt_f(entropy / self.nb_channels as f64)));
        }
        if mo & MEASURE_BIT_DEPTH != 0 {
            Self::bit_depth(self.maxbitdepth, &mask, &mut depth);
            out.push(format!("Bit depth: {}/{}/{}/{}", depth[0], depth[1], depth[2], depth[3]));
        }
        if mo & MEASURE_NUMBER_OF_SAMPLES != 0 {
            out.push(format!("Number of samples: {}", nb_per_ch as i64));
        }
        if (self.is_float || self.is_double) && mo & MEASURE_NUMBER_OF_NANS != 0 {
            out.push(format!("Number of NaNs: {}", fmt_f(f64::from(nb_nans as f32 / self.nb_channels as f32))));
        }
        if (self.is_float || self.is_double) && mo & MEASURE_NUMBER_OF_INFS != 0 {
            out.push(format!("Number of Infs: {}", fmt_f(f64::from(nb_infs as f32 / self.nb_channels as f32))));
        }
        if (self.is_float || self.is_double) && mo & MEASURE_NUMBER_OF_DENORMALS != 0 {
            out.push(format!("Number of denormals: {}", fmt_f(f64::from(nb_denormals as f32 / self.nb_channels as f32))));
        }
        out
    }
}

/// `LINEAR_TO_DB(x)`.
fn linear_to_db(x: f64) -> f64 {
    x.log10() * 20.0
}

impl FilterInstance for AStatsFilter {
    fn name(&self) -> &str {
        "astats"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        let format = frame.format;
        let channels = channels_of(&frame, link);
        let ns = frame.nb_samples.max(0) as usize;
        if channels != self.nb_channels {
            return Err(EINVAL);
        }

        if self.reset > 0 {
            if self.nb_frames >= self.reset {
                self.reset_stats();
                self.nb_frames = 0;
            }
            self.nb_frames += 1;
        }

        if !self.used {
            self.used = ns > 0;
        }

        let planar = fmt_planar(format);
        let mult = self.mult;
        let tc = self.tc_samples as usize;
        for c in 0..channels {
            let p = &mut self.chstats[c];
            for i in 0..ns {
                let (d, nd, iarg): (f64, f64, i64) = match format {
                    AV_SAMPLE_FMT_DBLP | AV_SAMPLE_FMT_DBL => {
                        let raw = if planar {
                            read_f64(frame.plane(c), i)
                        } else {
                            read_f64(frame.plane(0), i * channels + c)
                        };
                        (raw, raw, llrint_x86(raw * 9223372036854775808.0))
                    }
                    AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_FLT => {
                        let raw = if planar {
                            read_f32(frame.plane(c), i)
                        } else {
                            read_f32(frame.plane(0), i * channels + c)
                        };
                        (
                            f64::from(raw),
                            f64::from(raw),
                            llrint_x86(f64::from(raw * 2147483648.0f32)),
                        )
                    }
                    AV_SAMPLE_FMT_S64P | AV_SAMPLE_FMT_S64 => {
                        let raw = if planar {
                            read_i64(frame.plane(c), i)
                        } else {
                            read_i64(frame.plane(0), i * channels + c)
                        };
                        (raw as f64, raw as f64 / i64::MAX as f64, raw)
                    }
                    AV_SAMPLE_FMT_S32P | AV_SAMPLE_FMT_S32 => {
                        let raw = if planar {
                            read_i32(frame.plane(c), i)
                        } else {
                            read_i32(frame.plane(0), i * channels + c)
                        };
                        (f64::from(raw), f64::from(raw) / i32::MAX as f64, i64::from(raw))
                    }
                    AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_S16 => {
                        let raw = if planar {
                            read_i16(frame.plane(c), i)
                        } else {
                            read_i16(frame.plane(0), i * channels + c)
                        };
                        (f64::from(raw), f64::from(raw) / i16::MAX as f64, i64::from(raw))
                    }
                    _ => return Err(EINVAL),
                };
                if (self.measure_overall | self.measure_perchannel) & !MEASURE_MINMAXPEAK != 0 {
                    update_stat(mult, tc, p, d, nd, iarg);
                    if self.is_float {
                        update_fp_stat(p, d, true);
                    } else if self.is_double {
                        update_fp_stat(p, d, false);
                    }
                } else {
                    update_minmax(p, d);
                    p.nmin = p.min;
                    p.nmax = p.max;
                }
            }
        }

        if self.metadata {
            self.set_metadata(&mut frame.metadata);
        }
        Ok(frame)
    }
    fn uninit(&mut self) {
        self.chstats.clear();
        self.configured = false;
    }
}

// =================================================================== anlmdn
//
// libavfilter/af_anlmdn.c

const WEIGHT_LUT_NBITS: usize = 20;
const WEIGHT_LUT_SIZE: usize = 1 << WEIGHT_LUT_NBITS;

/// `output` unit constants (`enum OutModes`).
pub const ANLMDN_MODE_IN: i64 = 0;
pub const ANLMDN_MODE_OUT: i64 = 1;
pub const ANLMDN_MODE_NOISE: i64 = 2;

/// `sqrdiff()`.
fn sqrdiff(x: f32, y: f32) -> f32 {
    let diff = x - y;
    diff * diff
}

/// `compute_distance_ssd_c()`: `f1`/`f2` are `window` pointers offset by K.
fn compute_distance_ssd(window: &[f32], i: i32, j: i32, k: i32) -> f32 {
    let mut distance = 0.0f32;
    for d in -k..=k {
        // f1 = window + K + i, so f1[d] = window[K + i + d].
        let a = window[(k + i + d) as usize];
        let b = window[(k + j + d) as usize];
        distance += sqrdiff(a, b);
    }
    distance
}

/// `compute_cache_c()`.
fn compute_cache(cache: &mut [f32], window: &[f32], s: i32, k: i32, i: i32, jj: i32) {
    let mut v = 0usize;
    for j in jj..jj + s {
        cache[v] += -sqrdiff(window[(i - 1) as usize], window[(j - 1) as usize])
            + sqrdiff(window[(i + 2 * k) as usize], window[(j + 2 * k) as usize]);
        v += 1;
    }
}

/// `af_anlmdn.c` - reduce broadband noise using non-local means.
pub struct ANLMDNFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `strength` (float, default 0.00001, 0.00001..10000).
    pub strength: f32,
    /// `patch` (duration, default 2000 us, 1000..100000).
    pub patch: i64,
    /// `research` (duration, default 6000 us, 2000..300000).
    pub research: i64,
    /// `output` (int, default `o`=1, 0..2).
    pub out_mode: i64,
    /// `smooth` (float, default 11, 1..1000).
    pub smooth: f32,
    k: i32,
    s: i32,
    h: i32,
    n: i32,
    pdiff_lut_scale: f32,
    weight_lut: Vec<f32>,
    cache: Vec<Vec<f32>>,
    window: Vec<Vec<f32>>,
    pending: Vec<Vec<f32>>,
    channels: usize,
    sample_rate: i32,
    channel_layout: u64,
    last_pts: i64,
    last_tb: AVRational,
    configured: bool,
}

impl ANLMDNFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP],
            )],
            out_pads: Vec::new(),
            strength: 0.00001,
            patch: 2000,
            research: 6000,
            out_mode: ANLMDN_MODE_OUT,
            smooth: 11.0,
            k: 0,
            s: 0,
            h: 0,
            n: 0,
            pdiff_lut_scale: 0.0,
            weight_lut: Vec::new(),
            cache: Vec::new(),
            window: Vec::new(),
            pending: Vec::new(),
            channels: 0,
            sample_rate: 0,
            channel_layout: 0,
            last_pts: AV_NOPTS_VALUE,
            last_tb: AVRational::new(1, 1),
            configured: false,
        });
        walk_opts(
            args,
            &["strength", "patch", "research", "output", "smooth"],
            |key, val| {
                match key {
                    "strength" | "s" => f.strength = parse_float_opt(val, 0.00001, 10000.0)?,
                    "patch" | "p" => f.patch = parse_duration_opt(val, 1000, 100000)?,
                    "research" | "r" => {
                        f.research = parse_duration_opt(val, 2000, 300000)?
                    }
                    "output" | "o" => {
                        f.out_mode = parse_int_named(
                            val,
                            &[
                                ("i", ANLMDN_MODE_IN),
                                ("o", ANLMDN_MODE_OUT),
                                ("n", ANLMDN_MODE_NOISE),
                            ],
                            0.0,
                            2.0,
                        )?
                    }
                    "smooth" | "m" => f.smooth = parse_float_opt(val, 1.0, 1000.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(f)
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        if link.channels <= 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        // config_filter().
        let new_k = av_rescale(self.patch, i64::from(link.sample_rate), 1_000_000) as i32;
        let new_s = av_rescale(self.research, i64::from(link.sample_rate), 1_000_000) as i32;
        let new_h = new_k * 2 + 1;
        let new_n = new_h + (new_k + new_s) * 2;
        self.channels = link.channels as usize;
        self.sample_rate = link.sample_rate;
        self.channel_layout = link.channel_layout;
        self.k = new_k;
        self.s = new_s;
        self.h = new_h;
        self.n = new_n;
        self.pdiff_lut_scale = 1.0f32 / self.smooth * WEIGHT_LUT_SIZE as f32;
        self.weight_lut = (0..WEIGHT_LUT_SIZE)
            .map(|i| {
                let w = -(i as f32) / self.pdiff_lut_scale;
                w.exp()
            })
            .collect();
        self.cache = vec![vec![0.0f32; (2 * new_s) as usize]; self.channels];
        self.window = vec![vec![0.0f32; new_n as usize]; self.channels];
        self.pending = vec![Vec::new(); self.channels];
        self.configured = true;
        Ok(())
    }

    /// `filter_channel()`: process one block of `in_len` samples, appending
    /// the result to `acc`.
    fn process_block(&mut self, chunk: &[Vec<f32>], in_len: usize, acc: &mut [Vec<f32>]) {
        let k = self.k;
        let s = self.s;
        let h = self.h as usize;
        let n = self.n as usize;
        let om = self.out_mode;
        let sw = (65536.0f32 / (4 * k + 2) as f32) / self.strength.sqrt();
        let pdiff_lut_scale = self.pdiff_lut_scale;
        let smooth = self.smooth.min(WEIGHT_LUT_SIZE as f32 / pdiff_lut_scale);
        let offset = n - h;

        for c in 0..self.channels {
            // memmove(src, &src[H], offset) + memcpy + memset.
            let win = &mut self.window[c];
            win.copy_within(h..h + offset, 0);
            win[offset..offset + in_len].copy_from_slice(&chunk[c][..in_len]);
            for x in &mut win[offset + in_len..offset + h] {
                *x = 0.0;
            }
        }

        for c in 0..self.channels {
            let win = &self.window[c];
            let cache = &mut self.cache[c];
            let weight_lut = &self.weight_lut;
            let dst = &mut acc[c];
            for i in s..in_len as i32 + s {
                let mut p = 0.0f32;
                let mut q = 0.0f32;

                if i == s {
                    let mut v = 0usize;
                    for j in (i - s)..=(i + s) {
                        if i == j {
                            continue;
                        }
                        cache[v] = compute_distance_ssd(win, i, j, k);
                        v += 1;
                    }
                } else {
                    let (a, b) = cache.split_at_mut(s as usize);
                    compute_cache(a, win, s, k, i, i - s);
                    compute_cache(b, win, s, k, i, i + 1);
                }

                for j in 0..2 * s {
                    let mut distance = cache[j as usize];
                    if distance < 0.0 {
                        distance = 0.0;
                        cache[j as usize] = distance;
                    }
                    let w = distance * sw;
                    if w >= smooth {
                        continue;
                    }
                    // av_assert2(weight_lut_idx < WEIGHT_LUT_SIZE) holds for
                    // every in-range option; out-of-range float-to-unsigned
                    // conversion is UB in C, clamped here.
                    let idx = ((w * pdiff_lut_scale) as u32).min(WEIGHT_LUT_SIZE as u32 - 1);
                    let w = weight_lut[idx as usize];
                                        p += w * win[(k + i - s + j + i32::from(j >= s)) as usize];
                    q += w;
                }

                p += win[(k + i) as usize];
                q += 1.0;

                let v = win[(k + i) as usize];
                dst.push(match om {
                    ANLMDN_MODE_IN => v,
                    ANLMDN_MODE_OUT => p / q,
                    _ => v - p / q,
                });
            }
        }
    }

    /// Build an FLTP output frame from the accumulated channel data (which is
    /// consumed).
    fn make_frame(&self, acc: &mut [Vec<f32>], pts: i64, tb: AVRational) -> AVFrame {
        let ns = acc.first().map_or(0, Vec::len);
        let mut out = AVFrame::new();
        out.format = AV_SAMPLE_FMT_FLTP;
        out.channels = self.channels as i32;
        out.channel_layout = self.channel_layout;
        out.sample_rate = self.sample_rate;
        out.time_base = tb;
        out.pts = pts;
        out.nb_samples = ns as i32;
        for c in 0..self.channels {
            let mut buf = vec![0u8; ns * 4];
            for i in 0..ns {
                write_f32(&mut buf, i, acc[c][i]);
            }
            acc[c].clear();
            if c < 8 {
                out.linesize[c] = buf.len() as i32;
                out.buf[c] = Some(AVBuffer::from_bytes(&buf));
            } else {
                out.extended_buf.push(AVBuffer::from_bytes(&buf));
                out.extended_data_offset.push(0);
            }
        }
        out
    }

    /// Flush the final partial `H` block (the EOF path of
    /// `ff_inlink_consume_samples`) and return the last output frame.
    pub fn drain(&mut self) -> AVFrame {
        let mut acc = vec![Vec::new(); self.channels];
        if self.channels > 0 && !self.pending[0].is_empty() {
            let len = self.pending[0].len();
            let chunk: Vec<Vec<f32>> = self
                .pending
                .iter_mut()
                .map(std::mem::take)
                .collect();
            self.process_block(&chunk, len, &mut acc);
        }
        self.make_frame(&mut acc, self.last_pts, self.last_tb)
    }
}

impl FilterInstance for ANLMDNFilter {
    fn name(&self) -> &str {
        "anlmdn"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != self.channels {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        self.last_pts = frame.pts;
        self.last_tb = tb_of(&frame, link);
        for c in 0..channels {
            let plane = frame.plane(c);
            for i in 0..ns {
                self.pending[c].push(read_f32(plane, i));
            }
        }

        let mut acc = vec![Vec::new(); self.channels];
        let h = self.h as usize;
        while !self.pending.is_empty() && self.pending[0].len() >= h {
            let chunk: Vec<Vec<f32>> = self
                .pending
                .iter_mut()
                .map(|p| p.drain(..h).collect())
                .collect();
            self.process_block(&chunk, h, &mut acc);
        }
        Ok(self.make_frame(&mut acc, self.last_pts, self.last_tb))
    }
    fn uninit(&mut self) {
        self.pending.clear();
        self.window.clear();
        self.cache.clear();
        self.configured = false;
    }
}












#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let a = ACopyFilter::parse("").unwrap();
        assert_eq!(a.name(), "acopy");
        let s = AShowInfoFilter::parse("").unwrap();
        assert_eq!(s.name(), "ashowinfo");
        assert_eq!(s.frame_count_out, 0);

        let r = ReplayGainFilter::parse("").unwrap();
        assert_eq!(r.track_gain, 0.0);
        assert_eq!(r.track_peak, 0.0);

        let st = AStatsFilter::parse("").unwrap();
        assert_eq!(st.length, 0.05);
        assert!(!st.metadata);
        assert_eq!(st.reset, 0);
        assert_eq!(st.measure_perchannel, MEASURE_ALL);
        assert_eq!(st.measure_overall, MEASURE_ALL);

        let a = ANLMDNFilter::parse("").unwrap();
        assert_eq!(a.strength, 0.00001);
        assert_eq!(a.patch, 2000);
        assert_eq!(a.research, 6000);
        assert_eq!(a.out_mode, ANLMDN_MODE_OUT);
        assert_eq!(a.smooth, 11.0);
    }

    #[test]
    fn ranges() {
        assert!(ANLMDNFilter::parse("strength=0").is_err());
        assert!(ANLMDNFilter::parse("strength=10001").is_err());
        assert!(ANLMDNFilter::parse("patch=999").is_err());
        assert!(ANLMDNFilter::parse("patch=100001").is_err());
        assert!(ANLMDNFilter::parse("research=1999").is_err());
        assert!(ANLMDNFilter::parse("research=300001").is_err());
        assert!(ANLMDNFilter::parse("output=-1").is_err());
        assert!(ANLMDNFilter::parse("output=3").is_err());
        assert!(ANLMDNFilter::parse("smooth=0.5").is_err());
        assert!(ANLMDNFilter::parse("smooth=1001").is_err());

        assert!(AStatsFilter::parse("length=10.5").is_err());
        assert!(AStatsFilter::parse("reset=-1").is_err());
        assert!(AStatsFilter::parse("metadata=2").is_err());

        assert!(ReplayGainFilter::parse("track_gain=1e40").is_err());
    }

    #[test]
    fn duration_options() {
        let f = ANLMDNFilter::parse("patch=1ms").unwrap();
        assert_eq!(f.patch, 1000);
        let f = ANLMDNFilter::parse("patch=0.002").unwrap();
        assert_eq!(f.patch, 2000);
        let f = ANLMDNFilter::parse("research=0.01").unwrap();
        assert_eq!(f.research, 10000);
        let f = ANLMDNFilter::parse("p=3000us").unwrap();
        assert_eq!(f.patch, 3000);
        // Bare numbers are seconds (av_parse_time).
        assert!(ANLMDNFilter::parse("patch=10000").is_err());
    }

    #[test]
    fn named_constants_and_positional() {
        let f = ANLMDNFilter::parse("output=n").unwrap();
        assert_eq!(f.out_mode, ANLMDN_MODE_NOISE);
        let f = ANLMDNFilter::parse("o=i").unwrap();
        assert_eq!(f.out_mode, ANLMDN_MODE_IN);
        let f = ANLMDNFilter::parse("0.5:0.002:0.006:0:3").unwrap();
        assert_eq!(f.strength, 0.5);
        assert_eq!((f.patch, f.research), (2000, 6000));
        assert_eq!(f.out_mode, ANLMDN_MODE_IN);
        assert_eq!(f.smooth, 3.0);
        // Key=value turns off the shorthand for the rest of the string.
        assert!(ANLMDNFilter::parse("strength=1:5").is_err());
    }

    #[test]
    fn flags_parsing() {
        assert_eq!(parse_flags_opt("none", MEASURE_NAMES, MEASURE_ALL), Ok(0));
        assert_eq!(
            parse_flags_opt("all", MEASURE_NAMES, MEASURE_ALL),
            Ok(u32::MAX)
        );
        assert_eq!(
            parse_flags_opt("RMS_level+Peak_level", MEASURE_NAMES, MEASURE_ALL),
            Ok(MEASURE_RMS_LEVEL | MEASURE_PEAK_LEVEL)
        );
        assert_eq!(
            parse_flags_opt("all-Min_level", MEASURE_NAMES, MEASURE_ALL),
            Ok(u32::MAX & !MEASURE_MIN_LEVEL)
        );
        assert_eq!(
            parse_flags_opt("Bit_depth", MEASURE_NAMES, MEASURE_ALL),
            Ok(MEASURE_BIT_DEPTH)
        );
        assert_eq!(
            parse_flags_opt("0x100", MEASURE_NAMES, MEASURE_ALL),
            Ok(0x100)
        );
        assert!(parse_flags_opt("Bogus", MEASURE_NAMES, MEASURE_ALL).is_err());
        assert!(parse_flags_opt("1.5", MEASURE_NAMES, MEASURE_ALL).is_err());
    }

    #[test]
    fn printf_emulation() {
        assert_eq!(fmt_f(0.0), "0.000000");
        assert_eq!(fmt_f(-0.5), "-0.500000");
        assert_eq!(fmt_f(f64::NAN), "nan");
        assert_eq!(fmt_f(f64::INFINITY), "inf");
        assert_eq!(fmt_g(0.0), "0");
        assert_eq!(fmt_g(-0.0), "-0");
        assert_eq!(fmt_g(14.123456), "14.1235");
        assert_eq!(fmt_g(0.000123456), "0.000123456");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g(0.00001234567), "1.23457e-05");
    }

    #[test]
    fn timestamp_strings() {
        assert_eq!(ts_str(AV_NOPTS_VALUE), "NOPTS");
        assert_eq!(ts_str(1024), "1024");
        assert_eq!(ts_time_str(AV_NOPTS_VALUE, AVRational::new(1, 44100)), "NOPTS");
        assert_eq!(ts_time_str(1024, AVRational::new(1, 44100)), "0.02322");
        assert_eq!(ts_time_str(2048, AVRational::new(1, 44100)), "0.0464399");
    }

    #[test]
    fn ashowinfo_side_data() {
        use rustmpeg_util::av_frame_new_side_data_from_buf;
        let mut f = AShowInfoFilter::parse("").unwrap();
        let link = {
            let mut l = Link::new(MEDIA_AUDIO);
            l.format = AV_SAMPLE_FMT_FLT;
            l.channels = 2;
            l.channel_layout = 3;
            l.sample_rate = 44100;
            l.time_base = AVRational::new(1, 44100);
            l
        };
        let mut fr = AVFrame::new();
        fr.format = AV_SAMPLE_FMT_FLT;
        fr.channels = 2;
        fr.sample_rate = 44100;
        fr.nb_samples = 1;
        fr.linesize[0] = 8;
        fr.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 8]));
        // AVReplayGain payload: track_gain, track_peak, album_gain, album_peak.
        let mut rg = [0u8; 16];
        rg[0..4].copy_from_slice(&(-123456i32).to_le_bytes());
        rg[4..8].copy_from_slice(&500000u32.to_le_bytes());
        rg[8..12].copy_from_slice(&100000i32.to_le_bytes());
        rg[12..16].copy_from_slice(&0u32.to_le_bytes());
        av_frame_new_side_data_from_buf(&mut fr, frame_side_data::REPLAYGAIN, AVBuffer::from_bytes(&rg));
        // Matrix encoding (int).
        av_frame_new_side_data_from_buf(&mut fr, frame_side_data::MATRIXENCODING, AVBuffer::from_bytes(&2i32.to_le_bytes()));
        // Audio service type (int).
        av_frame_new_side_data_from_buf(&mut fr, frame_side_data::AUDIO_SERVICE_TYPE, AVBuffer::from_bytes(&1i32.to_le_bytes()));
        // Unknown type falls back to the generic dumper.
        av_frame_new_side_data_from_buf(&mut fr, 999, AVBuffer::from_bytes(&[1, 2, 3]));
        f.filter_frame(&link, fr).unwrap();
        let rep = f.report();
        assert_eq!(rep[0], "n:0 pts:NOPTS pts_time:NOPTS fmt:flt channels:2 chlayout:stereo rate:44100 nb_samples:1 checksum:00000000 plane_checksums: [ 00000000 ]");
        assert_eq!(rep[1], "  side data - replaygain: track gain - -1.234560, track peak - 5.000000, album gain - 1.000000, album peak - unknown, ");
        assert_eq!(rep[2], "  side data - matrix encoding: Dolby Pro Logic II");
        assert_eq!(rep[3], "  side data - audio service type: Effects");
        assert_eq!(rep[4], "  side data - unknown side data type: 999, size 3 bytes");
    }

    #[test]
    fn replaygain_empty_histogram() {
        let mut f = ReplayGainFilter::parse("").unwrap();
        f.finish();
        // total_windows == 0 makes the first `while (i--)` test true.
        assert_eq!(f.track_gain, -24.0);
        assert_eq!(f.track_peak, 0.0);
        assert_eq!(
            f.log_lines(),
            vec!["track_gain = -24.00 dB".to_string(), "track_peak = 0.000000".to_string()]
        );
    }

    #[test]
    fn replaygain_rates_present() {
        for info in &FREQINFOS {
            let mut f = ReplayGainFilter::parse("").unwrap();
            let link = {
                let mut l = Link::new(MEDIA_AUDIO);
                l.format = AV_SAMPLE_FMT_FLT;
                l.channels = 2;
                l.channel_layout = 3;
                l.sample_rate = info.sample_rate;
                l.time_base = AVRational::new(1, info.sample_rate);
                l
            };
            assert!(f.configure(&link).is_ok(), "rate {}", info.sample_rate);
        }
        assert_eq!(FREQINFOS.len(), 20);
    }
}









