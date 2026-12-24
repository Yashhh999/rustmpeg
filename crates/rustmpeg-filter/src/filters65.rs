//! Filter batch 65: pan, anequalizer, afftfilt, aspectralstats and showfreqs.
//!
//! Clean-room ports of `libavfilter/af_pan.c` (`CONFIG_PAN_FILTER`),
//! `libavfilter/af_anequalizer.c` (`CONFIG_ANEQUALIZER_FILTER`),
//! `libavfilter/af_afftfilt.c` (`CONFIG_AFFTFILT_FILTER`),
//! `libavfilter/af_aspectralstats.c` (`CONFIG_ASPECTRALSTATS_FILTER`) and
//! `libavfilter/avf_showfreqs.c` (`CONFIG_SHOWFREQS_FILTER`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter`, and no entry is IN_PROGRESS (the locks
//! directory is empty). Each filter class was also checked against every
//! module already present in this crate (the PROGRESS list is stale for
//! several entries) and none is implemented elsewhere. The system ffmpeg 9.1
//! on PATH exposes `pan`, `anequalizer`, `afftfilt`, `aspectralstats` and
//! `showfreqs`. All five are deterministic scalar C once `-cpuflags 0`
//! disables SIMD and `-filter_threads 1` forces a single job; none needs a
//! GPU, an external library, a neural-network backend or a codec. Every
//! source was confirmed at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: the `vsrc_*` generators and
//! the other source-only filters (this crate's graph is input -> output),
//! `asdr`/`asisdr`/`apsnr`, `amerge`/`amix`/`amultiply`/`join`/
//! `axcorrelate`/`sidechaincompress`/`aap`/`afir`/`anlms`/`arls` (multiple
//! inputs), `crossover`/`channelsplit`/`anequalizer`'s optional second output
//! is handled separately (see below), `chorus`/`flanger`/`vibrato` (read
//! uninitialized `av_malloc` delay buffers, so the first frames are not
//! reproducible), `adecorrelate` (default `seed=-1` draws from
//! `av_get_random_seed()`), `dynaudnorm` (`erf()` last-bit differences),
//! `bs2b` (links libbs2b, an external library), `uspp`/`mcdeint` (Snow
//! codec-backed), `loudnorm` (needs the unported `f_ebur128` core), the
//! `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`/`*_qsv`/`*_d3d12` wrappers (GPU)
//! and the external-library/neural filters (`ladspa`, `lv2`, `rubberband`,
//! `whisper`, `sofalizer`, `arnndn`, `asr`, `sr`, `derain`, `nnedi`,
//! `quirc`, `lensfun`, `zscale`, `libvmaf`, `libplacebo`, `libopencv`,
//! `opencolorio`, `subtitles`, `vidstab*`, `drawtext`, `drawvg`).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `pan`:
//!   - `args` (string, default NULL): layout specification followed by
//!     `|`-separated output channel definitions. Positional: `args`.
//! * `anequalizer`:
//!   - `params` (string, default `""`): `|`-separated
//!     `c%d f=%lf w=%lf g=%lf [t=%d]` descriptions.
//!   - `curves` (bool, default 0): draw frequency response curves (the
//!     optional RGBA `out1` image; available via
//!     [`ANEqualizerFilter::curves_frame`]).
//!   - `size` (image_size, default `hd720` = 1280x720).
//!   - `mgain` (double, default 60, range -900..900).
//!   - `fscale` (int, default `log`=1, range 0..1, unit `fscale`):
//!     `lin`=0, `log`=1.
//!   - `colors` (string, default
//!     `red|green|blue|yellow|orange|lime|pink|magenta|brown`).
//!   - Positional: `params curves size mgain fscale colors`.
//! * `afftfilt`:
//!   - `real` (string, default `"re"`): `|`-separated real expressions over
//!     `sr`, `b`, `nb`, `ch`, `chs`, `pts`, `re`, `im` with `real(x,ch)` and
//!     `imag(x,ch)` functions.
//!   - `imag` (string, default `"im"`): same for the imaginary part.
//!   - `win_size` (int, default 4096, range 16..131072).
//!   - `win_func` (int, default `hann`=1, range 0..20, unit `window`).
//!   - `overlap` (float, default 0.75, range 0..1).
//!   - Positional: `real imag win_size win_func overlap`.
//! * `aspectralstats`:
//!   - `win_size` (int, default 2048, range 32..65536).
//!   - `win_func` (int, default `hann`=1, range 0..20, unit `window`).
//!   - `overlap` (float, default 0.5, range 0..1).
//!   - `measure` (flags, default `all` = 0xffffffff): `none`=0, `all`=-1,
//!     `mean`=1<<0, `variance`=1<<1, `centroid`=1<<2, `spread`=1<<3,
//!     `skewness`=1<<4, `kurtosis`=1<<5, `entropy`=1<<6, `flatness`=1<<7,
//!     `crest`=1<<8, `flux`=1<<9, `slope`=1<<10, `decrease`=1<<11,
//!     `rolloff`=1<<12.
//!   - Positional: `win_size win_func overlap measure`.
//! * `showfreqs`:
//!   - `size`/`s` (image_size, default `1024x512`).
//!   - `rate`/`r` (video_rate, default `"25"`).
//!   - `mode` (int, default `bar`=1, range 0..2, unit `mode`): `line`=0,
//!     `bar`=1, `dot`=2.
//!   - `ascale` (int, default `log`=3, range 0..3, unit `ascale`):
//!     `lin`=0, `sqrt`=1, `cbrt`=2, `log`=3.
//!   - `fscale` (int, default `lin`=0, range 0..2, unit `fscale`):
//!     `lin`=0, `log`=1, `rlog`=2.
//!   - `win_size` (int, default 2048, range 16..65536).
//!   - `win_func` (int, default `hann`=1, range 0..20, unit `window`).
//!   - `overlap` (float, default 1.0, range 0..1; a value of 1 selects the
//!     window's default overlap).
//!   - `averaging` (int, default 1, range 0..INT32_MAX).
//!   - `colors` (string, default
//!     `red|green|blue|yellow|orange|lime|pink|magenta|brown`).
//!   - `cmode` (int, default `combined`=0, range 0..1, unit `cmode`):
//!     `combined`=0, `separate`=1.
//!   - `minamp` (float, default 1e-6, range FLT_MIN..1e-6).
//!   - `data` (int, default `magnitude`=0, range 0..2, unit `data`):
//!     `magnitude`=0, `phase`=1, `delay`=2.
//!   - `channels` (string, default `"all"`): channel layout / channel list
//!     parsed with `av_channel_layout_from_string`; channels not present in
//!     it are not drawn.
//!   - Positional: `size rate mode ascale fscale win_size win_func overlap
//!     averaging colors cmode minamp data channels`.
//!
//! Options are parsed with the release/9.1 `libavutil/opt.c` semantics used
//! across this crate (numeric options are range-checked as doubles before
//! `llrint`; unit constants are matched before the numeric form; bools go
//! through `set_string_bool`; flags go through `set_string_number`).
//!
//! # Accepted formats
//!
//! * `pan`: any sample format/rate/channel count accepted by libswresample
//!   for channel rematrixing (same format in and out); output layout is the
//!   layout named in `args`.
//! * `anequalizer`: input and output `AV_SAMPLE_FMT_DBLP`, any channel
//!   count; the optional curves output (`curves=1`) is `AV_PIX_FMT_RGBA`.
//! * `afftfilt`: input and output `AV_SAMPLE_FMT_FLTP`, any channel count.
//! * `aspectralstats`: input and output `AV_SAMPLE_FMT_FLTP`, any channel
//!   count; metadata keys `lavfi.aspectralstats.%d.<name>`.
//! * `showfreqs`: input `AV_SAMPLE_FMT_FLTP`, any channel count; output
//!   `AV_PIX_FMT_RGBA`.
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aformat`/`aresample`/`scale`, which is the CLI's job in
//! this crate too).
//!
//! # Port notes / limits
//!
//! * Runtime `process_command` updates, slice threading and timeline
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time. `ctx->is_disabled` pass-through is not modelled either.
//! * `pan`: uses this crate's libswresample port (`SwrContext`) with
//!   `swr_set_channel_mapping` for the pure-gain path and `swr_set_matrix`
//!   for the mixing path, exactly like `af_pan.c`. The `AVChannelLayout`
//!   map is converted to the swresample layout type; custom layouts from
//!   `AVFrame.ch_layout` are not modelled by [`Link`] (only channel count +
//!   native mask), so custom input layouts arrive as their native mask.
//!   Summary log lines are stored in
//!   [`PanFilter::summary`]/[`PanFilter::pure_mapping`] rather than written
//!   to a log.
//! * `anequalizer`: the audio path is the primary `out0`; the optional RGBA
//!   curves image (`curves=1`, upstream's dynamic `out1`) is drawn at
//!   configure time exactly like `config_video()` and can be fetched as an
//!   `AVFrame` with [`ANEqualizerFilter::curves_frame`]. The audio frame is
//!   processed in place (upstream pad requires writable frames).
//! * `afftfilt`: `real(x,ch)`/`imag(x,ch)` func2 callbacks are evaluated
//!   against the current `s->fft_out[ch]` state; like C, channel `ch`'s
//!   inverse transform overwrites `fft_out[ch]` before the next channel's
//!   expression runs, so cross-channel references to an already processed
//!   channel see the inverse-transform output. The `vals[VAR_*]` array is
//!   copied per channel just like `filter_channel`.
//! * `aspectralstats`: metadata is written into `AVFrame.metadata`
//!   (`lavfi.aspectralstats.%d.<name>`) with C `%g` formatting
//!   ([`rustmpeg_util::opt::format_g`]) in upstream order.
//! * `showfreqs`: `colors` entries are parsed with the crate's
//!   `av_parse_color` port. Like upstream, an invalid `channels` layout string
//!   is ignored after `av_channel_layout_from_string` fails, leaving no
//!   channels selected; valid layout names (`FL+FR`, `stereo`, ...) work as
//!   in C.
//! * The pull-model `activate()` loops are exposed as FIFO buffering inside
//!   [`FilterInstance::filter_frame`]: samples are accumulated per channel,
//!   every full `hop_size` block produces one output frame, and
//!   [`ANEqualizerFilter`] aside, the EOF remainder is emitted by
//!   [`Filter65::drain`]-style `drain()` methods (matching
//!   `ff_inlink_consume_samples`'s `status_in` behaviour, which accepts the
//!   remaining partial block at EOF).
//! * `aspectralstats`/`showfreqs`/`afftfilt` use the crate's
//!   `AV_TX_FLOAT_FFT` port ([`rustmpeg_util::tx::av_tx_init`]) with C's
//!   `AV_TX_FLOAT_FFT` type and `-cpuflags 0` scalar C arithmetic.
//! * Sample data is stored little-endian (the x86 oracle's native order),
//!   like the rest of the crate.
//!
//! # Skipped template paths
//!
//! * `af_pan.c`, `af_anequalizer.c`, `af_afftfilt.c`,
//!   `af_aspectralstats.c`, `avf_showfreqs.c`: scalar C, no `*_template.c`
//!   and no per-architecture DSP file.
//! * All five: `query_formats` negotiation plumbing (advertised as pad
//!   lists), the `activate()`/`request_frame()` scheduling (modelled by the
//!   buffering above), `process_command` plumbing and
//!   `AVFILTER_FLAG_SUPPORT_TIMELINE_*` / `ctx->is_disabled` handling.
//! * `af_anequalizer.c`: the dynamic second video output is not part of the
//!   single-output [`FilterInstance`] contract; its RGBA image is still
//!   computed and exposed through [`ANEqualizerFilter::curves_frame`].
//! * `af_afftfilt.c`: slice threading over channels (`tx_channel`/
//!   `filter_channel`) - one job is byte-identical, but the cross-channel
//!   `real()`/`imag()` observation is evaluated channel by channel in
//!   upstream order.
//! * `af_aspectralstats.c`: slice threading over channels - one job is
//!   byte-identical.
//! * `avf_showfreqs.c`: nothing else; the whole frame path is scalar.
//! * `af_anequalizer.c`: slice threading over channels - one job is
//!   byte-identical.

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
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::missing_panics_doc,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::excessive_precision,
    clippy::redundant_clone,
    clippy::assign_op_pattern,
    clippy::manual_clamp,
    clippy::manual_midpoint,
    clippy::unnecessary_literal_bound,
    clippy::if_same_then_else,
    clippy::struct_excessive_bools,
    clippy::large_stack_arrays
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use crate::filters48::{generate_window_func, Cpx, WFUNC_HANNING, WINDOW_NAMES};
use rustmpeg_util::eval::{av_expr_eval, av_expr_parse, AVExpr, ExprFunc2};
use rustmpeg_util::opt::{av_dict_set, format_g, format_g_prec};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::tx::{av_tx_init, TxHandle, TxKind};
use rustmpeg_util::{
    av_channel_from_string, av_clip, av_parse_color, av_parse_video_rate, av_parse_video_size,
    av_rescale_q, AVBuffer, AVFrame, AVRational, AVChannelLayout, AV_CHANNEL_ORDER_NATIVE,
    AV_CHANNEL_ORDER_UNSPEC,
};
use std::collections::VecDeque;
use rustmpeg_swresample::channel_layout::AVChannelLayout as SwrChannelLayout;
use rustmpeg_swresample::context::SwrContext;
use rustmpeg_swresample::rematrix::swr_set_matrix;

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;
const EPATCHWELCOME: i32 = rustmpeg_util::error::AVERROR_PATCHWELCOME;

// ------------------------------------------------------------------ args
//
// Filter argument syntax: `key=value` pairs separated by ':' plus the
// positional shorthand of `ff_filter_opt_parse` (walks the AVOption table by
// unique offset). This is the same parser used by filters63/64.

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

/// `AV_OPT_TYPE_FLOAT`: range-check the double, then store as float.
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    Ok(parse_double_opt(s, min, max)? as f32)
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

/// `av_match_name()` for one name: case-insensitive exact match against a
/// comma-separated list.
fn av_match_name(name: &str, names: &str) -> bool {
    names.split(',').any(|n| n.eq_ignore_ascii_case(name))
}

/// `AV_OPT_TYPE_BOOL` via `opt.c:set_string_bool` (release/9.1): `auto`, the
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

/// `AV_OPT_TYPE_FLAGS` value parsing (`opt.c:set_string_number`): each
/// `+`/`-`-prefixed operand is evaluated as an expression over the unit's
/// constant names plus `default max min none all`, validated as 32-bit
/// integer flags (the option min/max are not enforced for flags) and
/// OR'ed / AND-NOT'ed into the accumulator.
fn parse_flags_opt(
    s: &str,
    names: &[(&str, i64)],
    default: i64,
    min: i64,
    max: i64,
    current: i64,
) -> Result<i64, i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    let mut acc: i64 = current;
    let mut rest = text;
    if rest.is_empty() {
        return Err(EINVAL);
    }
    while !rest.is_empty() {
        let bytes = rest.as_bytes();
        let cmd = bytes[0];
        let cmd = if cmd == b'+' || cmd == b'-' {
            rest = &rest[1..];
            Some(cmd as char)
        } else {
            None
        };
        let end = rest.find(['+', '-']).unwrap_or(rest.len());
        let tok = &rest[..end];
        let mut cnames: Vec<&str> = names.iter().map(|(n, _)| *n).collect();
        let mut cvals: Vec<f64> = names.iter().map(|(_, v)| *v as f64).collect();
        cnames.extend_from_slice(&["default", "max", "min", "none", "all"]);
        cvals.extend_from_slice(&[default as f64, max as f64, min as f64, 0.0, -1.0]);
        let d = rustmpeg_util::eval::av_expr_parse_and_eval(
            tok,
            &cnames,
            &cvals,
            &[],
            &[],
            &[],
            &[],
            &mut (),
        )?;
        let scaled = (d * 256.0).round_ties_even() as i64;
        if d < -1.5 || d > 4294967295.5 || scaled & 255 != 0 {
            return Err(EINVAL);
        }
        let operand = d.round_ties_even() as i64 as i32 as u32;
        acc = match cmd {
            Some('+') => ((acc as i32 as u32) | operand) as i32 as i64,
            Some('-') => ((acc as i32 as u32) & !operand) as i32 as i64,
            _ => operand as i32 as i64,
        };
        rest = &rest[end..];
    }
    Ok(acc)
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

fn read_f32(s: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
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

/// `av_clipd()` (`FFMIN(FFMAX(a, amin), amax)`; NaN maps to amin).
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    let t = if a > amin { a } else { amin };
    if t > amax { amax } else { t }
}

/// `ff_get_audio_buffer()`: zeroed audio frame of `ns` samples.
fn alloc_audio_frame(
    format: i32,
    channels: usize,
    layout: u64,
    sample_rate: i32,
    time_base: AVRational,
    ns: usize,
) -> AVFrame {
    let bps = av_get_bytes_per_sample(format).max(0) as usize;
    let mut out = AVFrame::new();
    out.format = format;
    out.channels = channels as i32;
    out.channel_layout = layout;
    out.sample_rate = sample_rate;
    out.time_base = time_base;
    out.nb_samples = ns as i32;
    if layout != 0 {
        out.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: channels as i32,
            mask: layout,
            map: Vec::new(),
        };
    }
    if av_sample_fmt_is_planar(format) {
        for ch in 0..channels {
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
        let buf = vec![0u8; ns * channels * bps];
        out.linesize[0] = buf.len() as i32;
        out.buf[0] = Some(AVBuffer::from_bytes(&buf));
    }
    out
}

/// `av_frame_copy_props()` subset needed by the raw-stream comparison.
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

/// Build an 8-bit multi-plane video frame with tight strides.
fn video_frame_planes(
    fmt: i32,
    w: i32,
    h: i32,
    bytes_per_row: usize,
    planes: Vec<Vec<u8>>,
) -> AVFrame {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    for (p, data) in planes.into_iter().enumerate() {
        f.linesize[p] = bytes_per_row as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(&data));
    }
    f
}

/// `av_inv_q()`.
fn av_inv_q(q: AVRational) -> AVRational {
    AVRational {
        num: q.den,
        den: q.num,
    }
}

/// `AV_TX_FLOAT_FFT` wrapper over the crate's `libavutil/tx` port.
struct Fft {
    handle: TxHandle<f32>,
    len: usize,
}

impl Fft {
    fn new(len: usize, inv: bool) -> Result<Self, i32> {
        let handle = av_tx_init::<f32>(TxKind::Fft, inv, len as i32, Some(1.0), 0)?;
        Ok(Self { handle, len })
    }

    fn run(&mut self, src: &[Cpx], dst: &mut [Cpx]) {
        let n = self.len;
        let mut s = vec![0.0f32; n * 2];
        for i in 0..n {
            s[2 * i] = src[i].re;
            s[2 * i + 1] = src[i].im;
        }
        let mut d = vec![0.0f32; n * 2];
        // sizeof(AVComplexFloat) == 8
        self.handle.run(&mut d, &s, 8);
        for i in 0..n {
            dst[i] = Cpx {
                re: d[2 * i],
                im: d[2 * i + 1],
            };
        }
    }
}


// ================================================================ pan
//
// libavfilter/af_pan.c

/// Maximum number of channels supported by `pan` (`MAX_CHANNELS`).
pub const PAN_MAX_CHANNELS: usize = 64;

/// `PanContext` - audio panning filter.
pub struct PanFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `args` option (raw string, default `None`).
    pub args: Option<String>,
    /// Input layout, channel count and output layout after configure.
    pub nb_output_channels: i32,
    pub out_channel_layout: AVChannelLayout,
    /// `gain[out][in]` (public for tests).
    pub gain: [[f64; PAN_MAX_CHANNELS]; PAN_MAX_CHANNELS],
    /// `need_renorm` bitmask.
    pub need_renorm: i64,
    /// `need_renumber` flag.
    pub need_renumber: bool,
    /// `pure_gains` flag.
    pub pure_gains: bool,
    /// `channel_map` (pure-gain mapping).
    pub channel_map: [i32; PAN_MAX_CHANNELS],
    /// Summary lines (upstream `av_log` at VERBOSE, then INFO for pure).
    pub summary: Vec<String>,
    /// Whether the "Pure channel mapping detected" line is logged.
    pub pure_mapping: bool,
    swr: Option<SwrContext>,
    in_channels: usize,
    out_mask: u64,
}

impl PanFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            args: None,
            nb_output_channels: 0,
            out_channel_layout: AVChannelLayout::default(),
            gain: [[0.0; PAN_MAX_CHANNELS]; PAN_MAX_CHANNELS],
            need_renorm: 0,
            need_renumber: false,
            pure_gains: false,
            channel_map: [-1; PAN_MAX_CHANNELS],
            summary: Vec::new(),
            pure_mapping: false,
            swr: None,
            in_channels: 0,
            out_mask: 0,
        });
        walk_opts(args, &["args"], |key, val| match key {
            "args" => {
                s.args = Some(strip_quotes(val));
                Ok(())
            }
            _ => Err(EINVAL),
        })?;
        if s.args.as_deref().unwrap_or("").is_empty() {
            return Err(EINVAL);
        }
        s.parse_args()?;
        Ok(s)
    }

    fn skip_spaces(&self, b: &[u8], mut pos: usize) -> usize {
        while pos < b.len()
            && matches!(b[pos], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
        {
            pos += 1;
        }
        pos
    }

    /// `parse_channel_name()`: returns `(channel_id, named, new_pos)`.
    fn parse_channel_name(&self, s: &str, pos: usize) -> Result<(i32, bool, usize), i32> {
        let b = s.as_bytes();
        let mut p = self.skip_spaces(b, pos);
        // try to parse a channel name, e.g. "FL": "%7[A-Z]%n"
        if p < b.len() && b[p].is_ascii_uppercase() {
            let start = p;
            while p < b.len() && p - start < 7 && b[p].is_ascii_uppercase() {
                p += 1;
            }
            let name = &s[start..p];
            let ch = av_channel_from_string(name);
            if ch < 0 {
                return Err(EINVAL);
            }
            return Ok((ch, true, p));
        }
        // try to parse a channel number, e.g. "c2": "c%d%n"
        if p < b.len() && b[p] == b'c' {
            let mut q = p + 1;
            while q < b.len()
                && matches!(b[q], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
            {
                q += 1;
            }
            let sign_pos = q;
            let mut neg = false;
            if q < b.len() && (b[q] == b'+' || b[q] == b'-') {
                neg = b[q] == b'-';
                q += 1;
            }
            let digits_start = q;
            let mut v: i64 = 0;
            while q < b.len() && b[q].is_ascii_digit() {
                v = v.saturating_mul(10).saturating_add(i64::from(b[q] - b'0'));
                q += 1;
            }
            if q > digits_start {
                let ch = if neg { -v } else { v };
                if (0..PAN_MAX_CHANNELS as i64).contains(&ch) {
                    return Ok((ch as i32, false, q));
                }
            }
            let _ = sign_pos;
        }
        Err(EINVAL)
    }

    /// `sscanf("%lf%n *%n")` plus optional trailing `*`.
    fn parse_gain(&self, s: &str, pos: usize) -> Option<(f64, usize)> {
        let b = s.as_bytes();
        let mut p = self.skip_spaces(b, pos);
        let start = p;
        if p < b.len() && (b[p] == b'+' || b[p] == b'-') {
            p += 1;
        }
        let mut any_digit = false;
        while p < b.len() && b[p].is_ascii_digit() {
            any_digit = true;
            p += 1;
        }
        if p < b.len() && b[p] == b'.' {
            p += 1;
            while p < b.len() && b[p].is_ascii_digit() {
                any_digit = true;
                p += 1;
            }
        }
        if !any_digit {
            return None;
        }
        if p < b.len() && (b[p] == b'e' || b[p] == b'E') {
            let mut e = p + 1;
            if e < b.len() && (b[e] == b'+' || b[e] == b'-') {
                e += 1;
            }
            let ds = e;
            while e < b.len() && b[e].is_ascii_digit() {
                e += 1;
            }
            if e > ds {
                p = e;
            }
        }
        let num_str = &s[start..p];
        let gain: f64 = num_str.parse().ok()?;
        let mut end = p;
        let after_ws = self.skip_spaces(b, p);
        if after_ws < b.len() && b[after_ws] == b'*' {
            end = after_ws + 1;
        }
        Some((gain, end))
    }

    fn are_gains_pure(g: &[[f64; PAN_MAX_CHANNELS]; PAN_MAX_CHANNELS]) -> bool {
        for i in 0..PAN_MAX_CHANNELS {
            let mut nb_gain = 0;
            for j in 0..PAN_MAX_CHANNELS {
                let gain = g[i][j];
                if gain != 0. && gain != 1. {
                    return false;
                }
                if gain != 0. {
                    if nb_gain != 0 {
                        return false;
                    }
                    nb_gain += 1;
                }
            }
        }
        true
    }

    /// `init()` - parse `args` into the gain matrix.
    fn parse_args(&mut self) -> Result<(), i32> {
        let args = self.args.clone().ok_or(EINVAL)?;
        // av_strtok(args, "|", ...) skips empty tokens
        let tokens: Vec<&str> = args.split('|').filter(|t| !t.is_empty()).collect();
        let layout_tok = *tokens.first().ok_or(EINVAL)?;
        let layout = AVChannelLayout::from_string(layout_tok).map_err(|_| EINVAL)?;
        self.out_channel_layout = layout;
        self.nb_output_channels = self.out_channel_layout.nb_channels;
        if (self.nb_output_channels as usize) > PAN_MAX_CHANNELS {
            return Err(EPATCHWELCOME);
        }
        let mut nb_in_channels = [0i32; 2]; // [unnamed, named]
        let mut used_out_ch = [false; PAN_MAX_CHANNELS];

        for tok in tokens.iter().skip(1) {
            let mut pos = 0usize;
            let (mut out_ch_id, named, newpos) = self.parse_channel_name(tok, pos)?;
            pos = newpos;
            if named {
                out_ch_id = self.out_channel_layout.index_from_channel(out_ch_id);
                if out_ch_id < 0 {
                    return Err(EINVAL);
                }
            }
            if out_ch_id < 0 || out_ch_id >= self.nb_output_channels {
                return Err(EINVAL);
            }
            let oi = out_ch_id as usize;
            if used_out_ch[oi] {
                return Err(EINVAL);
            }
            used_out_ch[oi] = true;
            let b = tok.as_bytes();
            pos = self.skip_spaces(b, pos);
            if pos >= b.len() {
                return Err(EINVAL);
            }
            if b[pos] == b'=' {
                pos += 1;
            } else if b[pos] == b'<' {
                self.need_renorm |= (1i64) << out_ch_id;
                pos += 1;
            } else {
                return Err(EINVAL);
            }
            let mut used_in_ch = [false; PAN_MAX_CHANNELS];
            let mut sign: f64 = 1.0;
            loop {
                let mut gain = 1.0f64;
                if let Some((g, np)) = self.parse_gain(tok, pos) {
                    gain = g;
                    pos = np;
                }
                let (in_ch_id, named_in, np) = self.parse_channel_name(tok, pos)?;
                pos = np;
                let ni = usize::from(named_in);
                nb_in_channels[ni] += 1;
                if nb_in_channels[1 - ni] != 0 {
                    return Err(EINVAL);
                }
                if in_ch_id < 0 || in_ch_id >= PAN_MAX_CHANNELS as i32 {
                    return Err(EPATCHWELCOME);
                }
                let ii = in_ch_id as usize;
                if used_in_ch[ii] {
                    return Err(EINVAL);
                }
                used_in_ch[ii] = true;
                self.gain[oi][ii] = sign * gain;
                pos = self.skip_spaces(b, pos);
                if pos >= b.len() {
                    break;
                }
                if b[pos] == b'-' {
                    sign = -1.0;
                } else if b[pos] == b'+' {
                    sign = 1.0;
                } else {
                    return Err(EINVAL);
                }
                pos += 1;
                // like C: sscanf("%lf...") skips leading whitespace
            }
        }
        self.need_renumber = nb_in_channels[1] != 0;
        self.pure_gains = Self::are_gains_pure(&self.gain);
        self.channel_map = [-1; PAN_MAX_CHANNELS];
        Ok(())
    }

    fn to_swr_layout(l: &AVChannelLayout) -> SwrChannelLayout {
        SwrChannelLayout {
            order: l.order,
            nb_channels: l.nb_channels,
            mask: l.mask,
            map: l.map.iter().map(|c| c.id).collect(),
        }
    }

    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        let in_channels = if link.channels > 0 {
            link.channels as usize
        } else if link.channel_layout != 0 {
            link.channel_layout.count_ones() as usize
        } else {
            frames_channels(link)
        };
        if in_channels == 0 {
            return Err(EINVAL);
        }
        self.in_channels = in_channels;
        let in_layout = if link.channel_layout != 0 {
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels: link.channel_layout.count_ones() as i32,
                mask: link.channel_layout,
                map: Vec::new(),
            }
        } else {
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: in_channels as i32,
                mask: 0,
                map: Vec::new(),
            }
        };

        if self.need_renumber {
            // renumber named input channels
            let mut j = 0usize;
            for i in 0..PAN_MAX_CHANNELS {
                if in_layout.index_from_channel(i as i32) >= 0 {
                    for k in 0..self.nb_output_channels as usize {
                        self.gain[k][j] = self.gain[k][i];
                    }
                    j += 1;
                }
            }
        }

        if in_channels > PAN_MAX_CHANNELS
            || self.nb_output_channels < 0
            || self.nb_output_channels as usize > PAN_MAX_CHANNELS
        {
            return Err(EPATCHWELCOME);
        }

        let out_layout = self.out_channel_layout.clone();
        self.out_mask = out_layout.mask;

        let mut swr = SwrContext::new();
        swr.in_sample_fmt = link.format;
        swr.out_sample_fmt = link.format;
        swr.in_sample_rate = link.sample_rate;
        swr.out_sample_rate = link.sample_rate;
        swr.user_in_chlayout = Self::to_swr_layout(&in_layout);
        swr.user_out_chlayout = Self::to_swr_layout(&out_layout);

        if self.pure_gains {
            for i in 0..self.nb_output_channels as usize {
                let mut ch_id = -1i32;
                for j in 0..in_channels {
                    if self.gain[i][j] != 0.0 {
                        ch_id = j as i32;
                        break;
                    }
                }
                self.channel_map[i] = ch_id;
            }
            swr.user_used_chlayout = Self::to_swr_layout(&out_layout);
            swr.channel_map = Some(self.channel_map.to_vec());
        } else {
            // renormalize rows flagged with '<'
            for i in 0..self.nb_output_channels as usize {
                if (self.need_renorm >> i) & 1 == 0 {
                    continue;
                }
                let mut t = 0.0f64;
                for j in 0..in_channels {
                    t += self.gain[i][j].abs();
                }
                if t > -1E-5 && t < 1E-5 {
                    continue;
                }
                for j in 0..in_channels {
                    self.gain[i][j] /= t;
                }
            }
            let mut flat = vec![0.0f64; PAN_MAX_CHANNELS * PAN_MAX_CHANNELS];
            for i in 0..PAN_MAX_CHANNELS {
                for j in 0..PAN_MAX_CHANNELS {
                    flat[i * PAN_MAX_CHANNELS + j] = self.gain[i][j];
                }
            }
            let _ = swr_set_matrix(&mut swr, &flat, PAN_MAX_CHANNELS);
        }

        swr.init()?;
        self.swr = Some(swr);

        // summary
        self.summary.clear();
        for i in 0..self.nb_output_channels as usize {
            let mut line = String::new();
            for j in 0..in_channels {
                let part = format!(
                    "{}{} i{}",
                    if j > 0 { " + " } else { "" },
                    format_g_prec(self.gain[i][j], 3),
                    j
                );
                line.push_str(&part);
            }
            self.summary.push(line);
        }
        self.pure_mapping = self.pure_gains;
        Ok(())
    }

    fn filter_audio(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let ns = frame.nb_samples.max(0) as usize;
        if ns == 0 {
            return Ok(frame);
        }
        let swr = self.swr.as_mut().ok_or(EINVAL)?;
        let out_ch = self.nb_output_channels.max(0) as usize;
        let in_ch = self.in_channels;
        let bps = av_get_bytes_per_sample(link.format).max(0) as usize;
        let planar = av_sample_fmt_is_planar(link.format);

        let in_planes: Vec<&[u8]> = if planar {
            (0..in_ch).map(|c| frame.plane(c)).collect()
        } else {
            vec![frame.plane(0)]
        };
        let mut out_data: Vec<Vec<u8>> = if planar {
            (0..out_ch).map(|_| vec![0u8; ns * bps]).collect()
        } else {
            vec![vec![0u8; ns * out_ch * bps]]
        };
        {
            let mut out_refs: Vec<&mut [u8]> =
                out_data.iter_mut().map(|v| v.as_mut_slice()).collect();
            let r = swr
                .convert(&mut out_refs, ns as i32, &in_planes, ns as i32)
                .map_err(|e| e)?;
            if r < 0 {
                return Err(r);
            }
        }

        let mut out = alloc_audio_frame(
            link.format,
            out_ch,
            self.out_mask,
            sample_rate_of(&frame, link),
            frame.time_base,
            ns,
        );
        out.ch_layout = self.out_channel_layout.clone();
        copy_props(&mut out, &frame);
        out.ch_layout = self.out_channel_layout.clone();
        out.channel_layout = self.out_mask;
        out.channels = out_ch as i32;
        if planar {
            for c in 0..out_ch {
                let dst = out.plane_mut(c);
                let n = out_data[c].len().min(dst.len());
                dst[..n].copy_from_slice(&out_data[c][..n]);
            }
        } else {
            let dst = out.plane_mut(0);
            let n = out_data[0].len().min(dst.len());
            dst[..n].copy_from_slice(&out_data[0][..n]);
        }
        Ok(out)
    }
}

fn frames_channels(link: &Link) -> usize {
    if link.channels > 0 {
        link.channels as usize
    } else if link.channel_layout != 0 {
        link.channel_layout.count_ones() as usize
    } else {
        0
    }
}

impl FilterInstance for PanFilter {
    fn name(&self) -> &str {
        "pan"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        if self.swr.is_none() {
            self.config_input(link)?;
        }
        self.filter_audio(link, frame)
    }
}


// ================================================================ anequalizer
//
// libavfilter/af_anequalizer.c

pub const ANEQ_FILTER_ORDER: i32 = 4;
pub const ANEQ_BUTTERWORTH: i32 = 0;
pub const ANEQ_CHEBYSHEV1: i32 = 1;
pub const ANEQ_CHEBYSHEV2: i32 = 2;
pub const ANEQ_NB_TYPES: i32 = 3;

/// `FoSection` - fourth-order filter section.
#[derive(Clone, Copy, Default, Debug)]
pub struct FoSection {
    pub a0: f64,
    pub a1: f64,
    pub a2: f64,
    pub a3: f64,
    pub a4: f64,
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub b3: f64,
    pub b4: f64,
    pub num: [f64; 4],
    pub denum: [f64; 4],
}

/// `EqualizatorFilter`.
#[derive(Clone, Default, Debug)]
pub struct EqualizatorFilter {
    pub ignore: i32,
    pub channel: i32,
    pub filter_type: i32,
    pub freq: f64,
    pub gain: f64,
    pub width: f64,
    pub section: [FoSection; 2],
}

/// `M_LOG2_10` from `libavutil/mathematics.h`.
const M_LOG2_10: f64 = 3.32192809488736234787;

/// `ff_exp10()` (`libavutil/ffmath.h`): `exp2(M_LOG2_10 * x)`.
fn ff_exp10(x: f64) -> f64 {
    (M_LOG2_10 * x).exp2()
}

fn butterworth_fo_section(
    s: &mut FoSection,
    beta: f64,
    si: f64,
    g: f64,
    g0: f64,
    d: f64,
    c0: f64,
) {
    if c0 == 1.0 || c0 == -1.0 {
        s.b0 = (g * g * beta * beta + 2.0 * g * g0 * si * beta + g0 * g0) / d;
        s.b1 = 2.0 * c0 * (g * g * beta * beta - g0 * g0) / d;
        s.b2 = (g * g * beta * beta - 2.0 * g0 * g * beta * si + g0 * g0) / d;
        s.b3 = 0.0;
        s.b4 = 0.0;

        s.a0 = 1.0;
        s.a1 = 2.0 * c0 * (beta * beta - 1.0) / d;
        s.a2 = (beta * beta - 2.0 * beta * si + 1.0) / d;
        s.a3 = 0.0;
        s.a4 = 0.0;
    } else {
        s.b0 = (g * g * beta * beta + 2.0 * g * g0 * si * beta + g0 * g0) / d;
        s.b1 = -4.0 * c0 * (g0 * g0 + g * g0 * si * beta) / d;
        s.b2 = 2.0 * (g0 * g0 * (1.0 + 2.0 * c0 * c0) - g * g * beta * beta) / d;
        s.b3 = -4.0 * c0 * (g0 * g0 - g * g0 * si * beta) / d;
        s.b4 = (g * g * beta * beta - 2.0 * g * g0 * si * beta + g0 * g0) / d;

        s.a0 = 1.0;
        s.a1 = -4.0 * c0 * (1.0 + si * beta) / d;
        s.a2 = 2.0 * (1.0 + 2.0 * c0 * c0 - beta * beta) / d;
        s.a3 = -4.0 * c0 * (1.0 - si * beta) / d;
        s.a4 = (beta * beta - 2.0 * si * beta + 1.0) / d;
    }
}

fn butterworth_bp_filter(
    f: &mut EqualizatorFilter,
    n: i32,
    w0: f64,
    wb: f64,
    mut gain: f64,
    mut gb: f64,
    mut g0: f64,
) {
    let r = n % 2;
    let l = (n - r) / 2;

    if gain == 0.0 && g0 == 0.0 {
        f.section[0].a0 = 1.0;
        f.section[0].b0 = 1.0;
        f.section[1].a0 = 1.0;
        f.section[1].b0 = 1.0;
        return;
    }

    gain = ff_exp10(gain / 20.0);
    gb = ff_exp10(gb / 20.0);
    g0 = ff_exp10(g0 / 20.0);

    let epsilon = ((gain * gain - gb * gb) / (gb * gb - g0 * g0)).sqrt();
    let g = gain.powf(1.0 / f64::from(n));
    let g0p = g0.powf(1.0 / f64::from(n));
    let beta = epsilon.powf(-1.0 / f64::from(n)) * (wb / 2.0).tan();
    let c0 = w0.cos();

    for i in 1..=l {
        let ui = f64::from(2 * i - 1) / f64::from(n);
        let si = (std::f64::consts::PI * ui / 2.0).sin();
        let di = beta * beta + 2.0 * si * beta + 1.0;
        butterworth_fo_section(&mut f.section[(i - 1) as usize], beta, si, g, g0p, di, c0);
    }
}

fn chebyshev1_fo_section(
    s: &mut FoSection,
    a: f64,
    c: f64,
    tetta_b: f64,
    g0: f64,
    si: f64,
    b: f64,
    d: f64,
    c0: f64,
) {
    if c0 == 1.0 || c0 == -1.0 {
        s.b0 = (tetta_b * tetta_b * (b * b + g0 * g0 * c * c)
            + 2.0 * g0 * b * si * tetta_b * tetta_b
            + g0 * g0)
            / d;
        s.b1 = 2.0 * c0 * (tetta_b * tetta_b * (b * b + g0 * g0 * c * c) - g0 * g0) / d;
        s.b2 = (tetta_b * tetta_b * (b * b + g0 * g0 * c * c) - 2.0 * g0 * b * si * tetta_b + g0 * g0)
            / d;
        s.b3 = 0.0;
        s.b4 = 0.0;

        s.a0 = 1.0;
        s.a1 = 2.0 * c0 * (tetta_b * tetta_b * (a * a + c * c) - 1.0) / d;
        s.a2 = (tetta_b * tetta_b * (a * a + c * c) - 2.0 * a * si * tetta_b + 1.0) / d;
        s.a3 = 0.0;
        s.a4 = 0.0;
    } else {
        s.b0 = ((b * b + g0 * g0 * c * c) * tetta_b * tetta_b
            + 2.0 * g0 * b * si * tetta_b
            + g0 * g0)
            / d;
        s.b1 = -4.0 * c0 * (g0 * g0 + g0 * b * si * tetta_b) / d;
        s.b2 = 2.0
            * (g0 * g0 * (1.0 + 2.0 * c0 * c0) - (b * b + g0 * g0 * c * c) * tetta_b * tetta_b)
            / d;
        s.b3 = -4.0 * c0 * (g0 * g0 - g0 * b * si * tetta_b) / d;
        s.b4 = ((b * b + g0 * g0 * c * c) * tetta_b * tetta_b
            - 2.0 * g0 * b * si * tetta_b
            + g0 * g0)
            / d;

        s.a0 = 1.0;
        s.a1 = -4.0 * c0 * (1.0 + a * si * tetta_b) / d;
        s.a2 = 2.0 * (1.0 + 2.0 * c0 * c0 - (a * a + c * c) * tetta_b * tetta_b) / d;
        s.a3 = -4.0 * c0 * (1.0 - a * si * tetta_b) / d;
        s.a4 = ((a * a + c * c) * tetta_b * tetta_b - 2.0 * a * si * tetta_b + 1.0) / d;
    }
}

fn chebyshev1_bp_filter(
    f: &mut EqualizatorFilter,
    n: i32,
    w0: f64,
    wb: f64,
    mut gain: f64,
    mut gb: f64,
    mut g0: f64,
) {
    let r = n % 2;
    let l = (n - r) / 2;

    if gain == 0.0 && g0 == 0.0 {
        f.section[0].a0 = 1.0;
        f.section[0].b0 = 1.0;
        f.section[1].a0 = 1.0;
        f.section[1].b0 = 1.0;
        return;
    }

    gain = ff_exp10(gain / 20.0);
    gb = ff_exp10(gb / 20.0);
    g0 = ff_exp10(g0 / 20.0);

    let epsilon = ((gain * gain - gb * gb) / (gb * gb - g0 * g0)).sqrt();
    let g0p = g0.powf(1.0 / f64::from(n));
    let alfa = (1.0 / epsilon + (1.0 + 1.0 / (epsilon * epsilon)).sqrt()).powf(1.0 / f64::from(n));
    let beta =
        (gain / epsilon + gb * (1.0 + 1.0 / (epsilon * epsilon)).sqrt()).powf(1.0 / f64::from(n));
    let a = 0.5 * (alfa - 1.0 / alfa);
    let b = 0.5 * (beta - g0p * g0p * (1.0 / beta));
    let tetta_b = (wb / 2.0).tan();
    let c0 = w0.cos();

    for i in 1..=l {
        let ui = f64::from(2 * i - 1) / f64::from(n);
        let ci = (std::f64::consts::PI * ui / 2.0).cos();
        let si = (std::f64::consts::PI * ui / 2.0).sin();
        let di = (a * a + ci * ci) * tetta_b * tetta_b + 2.0 * a * si * tetta_b + 1.0;
        chebyshev1_fo_section(
            &mut f.section[(i - 1) as usize],
            a,
            ci,
            tetta_b,
            g0p,
            si,
            b,
            di,
            c0,
        );
    }
}

fn chebyshev2_fo_section(
    s: &mut FoSection,
    a: f64,
    c: f64,
    tetta_b: f64,
    g: f64,
    si: f64,
    b: f64,
    d: f64,
    c0: f64,
) {
    if c0 == 1.0 || c0 == -1.0 {
        s.b0 = (g * g * tetta_b * tetta_b + 2.0 * tetta_b * g * b * si + b * b + g * g * c * c) / d;
        s.b1 = 2.0 * c0 * (g * g * tetta_b * tetta_b - b * b - g * g * c * c) / d;
        s.b2 = (g * g * tetta_b * tetta_b - 2.0 * tetta_b * g * b * si + b * b + g * g * c * c) / d;
        s.b3 = 0.0;
        s.b4 = 0.0;

        s.a0 = 1.0;
        s.a1 = 2.0 * c0 * (tetta_b * tetta_b - a * a - c * c) / d;
        s.a2 = (tetta_b * tetta_b - 2.0 * tetta_b * a * si + a * a + c * c) / d;
        s.a3 = 0.0;
        s.a4 = 0.0;
    } else {
        s.b0 = (g * g * tetta_b * tetta_b + 2.0 * g * b * si * tetta_b + b * b + g * g * c * c) / d;
        s.b1 = -4.0 * c0 * (b * b + g * g * c * c + g * b * si * tetta_b) / d;
        s.b2 = 2.0 * ((b * b + g * g * c * c) * (1.0 + 2.0 * c0 * c0) - g * g * tetta_b * tetta_b)
            / d;
        s.b3 = -4.0 * c0 * (b * b + g * g * c * c - g * b * si * tetta_b) / d;
        s.b4 = (g * g * tetta_b * tetta_b - 2.0 * g * b * si * tetta_b + b * b + g * g * c * c) / d;

        s.a0 = 1.0;
        s.a1 = -4.0 * c0 * (a * a + c * c + a * si * tetta_b) / d;
        s.a2 = 2.0 * ((a * a + c * c) * (1.0 + 2.0 * c0 * c0) - tetta_b * tetta_b) / d;
        s.a3 = -4.0 * c0 * (a * a + c * c - a * si * tetta_b) / d;
        s.a4 = (tetta_b * tetta_b - 2.0 * a * si * tetta_b + a * a + c * c) / d;
    }
}

fn chebyshev2_bp_filter(
    f: &mut EqualizatorFilter,
    n: i32,
    w0: f64,
    wb: f64,
    mut gain: f64,
    mut gb: f64,
    mut g0: f64,
) {
    let r = n % 2;
    let l = (n - r) / 2;

    if gain == 0.0 && g0 == 0.0 {
        f.section[0].a0 = 1.0;
        f.section[0].b0 = 1.0;
        f.section[1].a0 = 1.0;
        f.section[1].b0 = 1.0;
        return;
    }

    gain = ff_exp10(gain / 20.0);
    gb = ff_exp10(gb / 20.0);
    g0 = ff_exp10(g0 / 20.0);

    let epsilon = ((gain * gain - gb * gb) / (gb * gb - g0 * g0)).sqrt();
    let g = gain.powf(1.0 / f64::from(n));
    let eu = (epsilon + (1.0 + epsilon * epsilon).sqrt()).powf(1.0 / f64::from(n));
    let ew = (g0 * epsilon + gb * (1.0 + epsilon * epsilon).sqrt()).powf(1.0 / f64::from(n));
    let a = (eu - 1.0 / eu) / 2.0;
    let b = (ew - g * g / ew) / 2.0;
    let tetta_b = (wb / 2.0).tan();
    let c0 = w0.cos();

    for i in 1..=l {
        let ui = f64::from(2 * i - 1) / f64::from(n);
        let ci = (std::f64::consts::PI * ui / 2.0).cos();
        let si = (std::f64::consts::PI * ui / 2.0).sin();
        let di = tetta_b * tetta_b + 2.0 * a * si * tetta_b + a * a + ci * ci;
        chebyshev2_fo_section(
            &mut f.section[(i - 1) as usize],
            a,
            ci,
            tetta_b,
            g,
            si,
            b,
            di,
            c0,
        );
    }
}

fn butterworth_compute_bw_gain_db(gain: f64) -> f64 {
    if gain <= -6.0 {
        gain + 3.0
    } else if gain > -6.0 && gain < 6.0 {
        gain * 0.5
    } else if gain >= 6.0 {
        gain - 3.0
    } else {
        0.0
    }
}

fn chebyshev1_compute_bw_gain_db(gain: f64) -> f64 {
    if gain <= -6.0 {
        gain + 1.0
    } else if gain > -6.0 && gain < 6.0 {
        gain * 0.9
    } else if gain >= 6.0 {
        gain - 1.0
    } else {
        0.0
    }
}

fn chebyshev2_compute_bw_gain_db(gain: f64) -> f64 {
    if gain <= -6.0 {
        -3.0
    } else if gain > -6.0 && gain < 6.0 {
        gain * 0.3
    } else if gain >= 6.0 {
        3.0
    } else {
        0.0
    }
}

fn hz_2_rad(x: f64, fs: f64) -> f64 {
    2.0 * std::f64::consts::PI * x / fs
}

fn equalizer_coeffs(f: &mut EqualizatorFilter, sample_rate: f64) {
    let w0 = hz_2_rad(f.freq, sample_rate);
    let wb = hz_2_rad(f.width, sample_rate);
    let bw_gain;
    match f.filter_type {
        ANEQ_BUTTERWORTH => {
            bw_gain = butterworth_compute_bw_gain_db(f.gain);
            butterworth_bp_filter(f, ANEQ_FILTER_ORDER, w0, wb, f.gain, bw_gain, 0.0);
        }
        ANEQ_CHEBYSHEV1 => {
            bw_gain = chebyshev1_compute_bw_gain_db(f.gain);
            chebyshev1_bp_filter(f, ANEQ_FILTER_ORDER, w0, wb, f.gain, bw_gain, 0.0);
        }
        ANEQ_CHEBYSHEV2 => {
            bw_gain = chebyshev2_compute_bw_gain_db(f.gain);
            chebyshev2_bp_filter(f, ANEQ_FILTER_ORDER, w0, wb, f.gain, bw_gain, 0.0);
        }
        _ => {}
    }
}

#[inline]
fn section_process(s: &mut FoSection, input: f64) -> f64 {
    let mut out = s.b0 * input;
    out += s.b1 * s.num[0] - s.denum[0] * s.a1;
    out += s.b2 * s.num[1] - s.denum[1] * s.a2;
    out += s.b3 * s.num[2] - s.denum[2] * s.a3;
    out += s.b4 * s.num[3] - s.denum[3] * s.a4;

    s.num[3] = s.num[2];
    s.num[2] = s.num[1];
    s.num[1] = s.num[0];
    s.num[0] = input;

    s.denum[3] = s.denum[2];
    s.denum[2] = s.denum[1];
    s.denum[1] = s.denum[0];
    s.denum[0] = out;
    out
}

fn process_sample(sections: &mut [FoSection; 2], input: f64) -> f64 {
    let mut p0 = input;
    let mut p1 = p0;
    for i in 0..(ANEQ_FILTER_ORDER / 2) as usize {
        p1 = section_process(&mut sections[i], p0);
        p0 = p1;
    }
    p1
}

/// `AudioNEqualizerContext` - high-order parametric multi-band equalizer.
pub struct ANEqualizerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `params` option (default `""`).
    pub params: String,
    /// `curves` option (default false).
    pub draw_curves: bool,
    /// `size` option (default hd720 = 1280x720).
    pub w: i32,
    pub h: i32,
    /// `mgain` option (default 60, -900..900).
    pub mag: f64,
    /// `fscale` option (default log=1, 0..1).
    pub fscale: i32,
    /// `colors` option.
    pub colors: String,
    /// Parsed filters.
    pub filters: Vec<EqualizatorFilter>,
    channels: usize,
    sample_rate: i32,
    curves_rgba: Vec<u8>,
    curves_w: i32,
    curves_h: i32,
    configured: bool,
}

const ANEQ_COLORS_DEFAULT: &str =
    "red|green|blue|yellow|orange|lime|pink|magenta|brown";

impl ANEqualizerFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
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
            params: String::new(),
            draw_curves: false,
            w: 1280,
            h: 720,
            mag: 60.0,
            fscale: 1,
            colors: ANEQ_COLORS_DEFAULT.to_string(),
            filters: Vec::new(),
            channels: 0,
            sample_rate: 0,
            curves_rgba: Vec::new(),
            curves_w: 0,
            curves_h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["params", "curves", "size", "mgain", "fscale", "colors"],
            |key, val| match key {
                "params" => {
                    s.params = strip_quotes(val);
                    Ok(())
                }
                "curves" => {
                    s.draw_curves = parse_bool_opt(val)?;
                    Ok(())
                }
                "size" => {
                    let (w, h) = av_parse_video_size(&strip_quotes(val))?;
                    s.w = w;
                    s.h = h;
                    Ok(())
                }
                "mgain" => {
                    s.mag = parse_double_opt(val, -900.0, 900.0)?;
                    Ok(())
                }
                "fscale" => {
                    s.fscale =
                        parse_int_named(val, &[("lin", 0), ("log", 1)], 0.0, 1.0)? as i32;
                    Ok(())
                }
                "colors" => {
                    s.colors = strip_quotes(val);
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(s)
    }

    /// Parse one `c%d f=%lf w=%lf g=%lf [t=%d]` description, matching the two
    /// `sscanf` calls of `config_input()`.
    fn parse_filter_param(s: &str, want_type: bool) -> Option<(i32, f64, f64, f64, i32)> {
        let b = s.as_bytes();
        let mut p = 0usize;
        let skip_ws = |p: &mut usize| {
            while *p < b.len()
                && matches!(b[*p], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
            {
                *p += 1;
            }
        };
        let scan_int = |p: &mut usize| -> Option<i32> {
            let save = *p;
            skip_ws(p);
            let start = *p;
            if *p < b.len() && (b[*p] == b'+' || b[*p] == b'-') {
                *p += 1;
            }
            let ds = *p;
            while *p < b.len() && b[*p].is_ascii_digit() {
                *p += 1;
            }
            if *p == ds {
                *p = save;
                return None;
            }
            let v: i64 = s[start..*p].parse().ok()?;
            Some(v as i32)
        };
        let scan_lf = |p: &mut usize| -> Option<f64> {
            let save = *p;
            skip_ws(p);
            let start = *p;
            if *p < b.len() && (b[*p] == b'+' || b[*p] == b'-') {
                *p += 1;
            }
            let mut any = false;
            while *p < b.len() && b[*p].is_ascii_digit() {
                any = true;
                *p += 1;
            }
            if *p < b.len() && b[*p] == b'.' {
                *p += 1;
                while *p < b.len() && b[*p].is_ascii_digit() {
                    any = true;
                    *p += 1;
                }
            }
            if any && *p < b.len() && (b[*p] == b'e' || b[*p] == b'E') {
                let mut e = *p + 1;
                if e < b.len() && (b[e] == b'+' || b[e] == b'-') {
                    e += 1;
                }
                let ds = e;
                while e < b.len() && b[e].is_ascii_digit() {
                    e += 1;
                }
                if e > ds {
                    *p = e;
                }
            }
            if !any {
                *p = save;
                return None;
            }
            s[start..*p].parse().ok()
        };
        let expect = |p: &mut usize, c: u8| -> bool {
            if *p < b.len() && b[*p] == c {
                *p += 1;
                true
            } else {
                false
            }
        };
        if !expect(&mut p, b'c') {
            return None;
        }
        let channel = scan_int(&mut p)?;
        skip_ws(&mut p);
        if !expect(&mut p, b'f') || !expect(&mut p, b'=') {
            return None;
        }
        let freq = scan_lf(&mut p)?;
        skip_ws(&mut p);
        if !expect(&mut p, b'w') || !expect(&mut p, b'=') {
            return None;
        }
        let width = scan_lf(&mut p)?;
        skip_ws(&mut p);
        if !expect(&mut p, b'g') || !expect(&mut p, b'=') {
            return None;
        }
        let gain = scan_lf(&mut p)?;
        let filter_type = if want_type {
            skip_ws(&mut p);
            if !expect(&mut p, b't') || !expect(&mut p, b'=') {
                return None;
            }
            scan_int(&mut p)?
        } else {
            0
        };
        Some((channel, freq, width, gain, filter_type))
    }

    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.sample_rate = link.sample_rate;
        self.filters.clear();
        let tokens: Vec<&str> = self.params.split('|').filter(|t| !t.is_empty()).collect();
        for tok in tokens {
            let mut parsed = Self::parse_filter_param(tok, true);
            if parsed.is_none() {
                parsed = Self::parse_filter_param(tok, false);
            }
            let (channel, freq, width, gain, filter_type) = parsed.ok_or(EINVAL)?;
            let mut f = EqualizatorFilter {
                ignore: 0,
                channel,
                filter_type,
                freq,
                gain,
                width,
                section: [FoSection::default(); 2],
            };
            if f.freq < 0.0 || f.freq > f64::from(link.sample_rate) / 2.0 {
                f.ignore = 1;
            }
            if f.channel < 0 || f.channel >= self.channels as i32 {
                f.ignore = 1;
            }
            f.filter_type = av_clip(f.filter_type, 0, ANEQ_NB_TYPES - 1);
            equalizer_coeffs(&mut f, f64::from(link.sample_rate));
            self.filters.push(f);
        }
        if self.draw_curves {
            self.draw_curves_image();
        }
        self.configured = true;
        Ok(())
    }

    /// `draw_curves()` from `af_anequalizer.c`.
    fn draw_curves_image(&mut self) {
        let w = self.w;
        let h = self.h;
        self.curves_w = w;
        self.curves_h = h;
        let mut pic = vec![0u8; (w.max(0) as usize) * (h.max(0) as usize) * 4];
        let color_tokens = strtok_all(&self.colors, " |");
        let mut tok_idx = 0usize;
        for ch in 0..self.channels {
            let mut fg: [u8; 4] = [0xff, 0xff, 0xff, 0xff];
            let color = color_tokens.get(tok_idx).copied();
            tok_idx += 1;
            if let Some(c) = color {
                if let Ok(rgba) = av_parse_color(c) {
                    fg = rgba;
                }
            }
            let mut prev_v: i32 = -1;
            let mut f = 0.0f64;
            while f < f64::from(w) {
                let omega = std::f64::consts::PI
                    * if self.fscale != 0 {
                        (f64::from(w - 1)).powf(f / f64::from(w))
                    } else {
                        f
                    }
                    / f64::from(w - 1);
                let zr = omega.cos();
                let zr2 = zr * zr;
                let zi = -omega.sin();
                let zi2 = zi * zi;
                let mut hmag = 1.0f64;
                for n in 0..self.filters.len() {
                    if self.filters[n].channel != ch as i32 || self.filters[n].ignore != 0 {
                        continue;
                    }
                    for i in 0..(ANEQ_FILTER_ORDER / 2) as usize {
                        let sect = &self.filters[n].section[i];
                        let mut hr = sect.b4 * (1.0 - 8.0 * zr2 * zi2)
                            + sect.b2 * (zr2 - zi2)
                            + zr * (sect.b1 + sect.b3 * (zr2 - 3.0 * zi2))
                            + sect.b0;
                        let mut hi = zi
                            * (sect.b3 * (3.0 * zr2 - zi2)
                                + sect.b1
                                + 2.0 * zr * (2.0 * sect.b4 * (zr2 - zi2) + sect.b2));
                        hmag *= hr.hypot(hi);
                        hr = sect.a4 * (1.0 - 8.0 * zr2 * zi2)
                            + sect.a2 * (zr2 - zi2)
                            + zr * (sect.a1 + sect.a3 * (zr2 - 3.0 * zi2))
                            + sect.a0;
                        hi = zi
                            * (sect.a3 * (3.0 * zr2 - zi2)
                                + sect.a1
                                + 2.0 * zr * (2.0 * sect.a4 * (zr2 - zi2) + sect.a2));
                        hmag /= hr.hypot(hi);
                    }
                }
                let vv = (1.0 + -20.0 * hmag.log10() / self.mag) * f64::from(h) / 2.0;
                let v = av_clip(vv as i32, 0, h - 1);
                let x = f.round_ties_even() as i32;
                if prev_v == -1 {
                    prev_v = v;
                }
                let (y0, y1) = if v <= prev_v {
                    (v, prev_v)
                } else {
                    (prev_v, v)
                };
                for y in y0..=y1 {
                    if x >= 0
                        && x < w
                        && y >= 0
                        && y < h
                    {
                        let o = (y as usize * w as usize + x as usize) * 4;
                        pic[o..o + 4].copy_from_slice(&fg);
                    }
                }
                prev_v = v;
                f += 1.0;
            }
        }
        self.curves_rgba = pic;
    }

    /// The optional `out1` RGBA curves frame (`curves=1`).
    pub fn curves_frame(&self) -> Option<AVFrame> {
        if !self.draw_curves {
            return None;
        }
        let mut f = video_frame_planes(
            rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA,
            self.curves_w,
            self.curves_h,
            self.curves_w as usize * 4,
            vec![self.curves_rgba.clone()],
        );
        f.sample_aspect_ratio = AVRational::new(1, 1);
        Some(f)
    }
}

/// `av_strtok` over a delimiter character set: skips runs of delimiters and
/// returns non-empty tokens.
fn strtok_all<'a>(s: &'a str, delims: &str) -> Vec<&'a str> {
    s.split(|c| delims.contains(c))
        .filter(|t| !t.is_empty())
        .collect()
}

impl FilterInstance for ANEqualizerFilter {
    fn name(&self) -> &str {
        "anequalizer"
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
        self.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_input(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != self.channels {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let mut out = frame;
        for fi in 0..self.filters.len() {
            let f = &self.filters[fi];
            if f.gain == 0.0 || f.ignore != 0 {
                continue;
            }
            let ch = f.channel;
            if ch < 0 || ch as usize >= channels {
                continue;
            }
            let ch = ch as usize;
            let mut plane = out.plane_mut(ch).to_vec();
            for n in 0..ns {
                let sample = read_f64(&plane, n);
                let out_s = process_sample(&mut self.filters[fi].section, sample);
                write_f64(&mut plane, n, out_s);
            }
            let dst = out.plane_mut(ch);
            let n = plane.len().min(dst.len());
            dst[..n].copy_from_slice(&plane[..n]);
        }
        Ok(out)
    }
}

// ================================================================ audio FIFO
//
// Models ff_inlink_consume_samples(inlink, hop, hop) for FLTP audio: samples
// accumulate per channel, every full hop block is processed, and at EOF
// (`status_in`) the remaining partial block is consumed (see avfilter.c
// ff_inlink_check_available_samples: `samples >= min || (status_in && samples)`).

struct FltpFifo {
    channels: usize,
    data: Vec<VecDeque<f32>>,
    queued: usize,
    cur_pts: i64,
    cur_tb: AVRational,
    sample_rate: i32,
    has_pts: bool,
}

impl FltpFifo {
    fn new(channels: usize) -> Self {
        Self {
            channels,
            data: (0..channels).map(|_| VecDeque::new()).collect(),
            queued: 0,
            cur_pts: i64::MIN,
            cur_tb: AVRational::new(1, 1),
            sample_rate: 0,
            has_pts: false,
        }
    }

    fn push(&mut self, frame: &AVFrame, link: &Link) {
        let ns = frame.nb_samples.max(0) as usize;
        if ns == 0 {
            return;
        }
        if !self.has_pts {
            self.cur_pts = frame.pts;
            self.cur_tb = if frame.time_base.den != 0 {
                frame.time_base
            } else {
                link.time_base
            };
            self.sample_rate = sample_rate_of(frame, link);
            self.has_pts = true;
        }
        for c in 0..self.channels {
            let p = frame.plane(c);
            for i in 0..ns {
                self.data[c].push_back(read_f32(p, i));
            }
        }
        self.queued += ns;
    }

    /// Pop exactly `n` samples per channel and return `(samples, pts)`.
    fn pop(&mut self, n: usize) -> (Vec<Vec<f32>>, i64) {
        let pts = self.cur_pts;
        let mut out = Vec::with_capacity(self.channels);
        for c in 0..self.channels {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(self.data[c].pop_front().unwrap_or(0.0));
            }
            out.push(v);
        }
        self.queued -= n;
        if self.has_pts
            && pts != i64::MIN
            && self.sample_rate > 0
            && self.cur_tb.den != 0
            && self.cur_tb.num != 0
        {
            self.cur_pts += av_rescale_q(
                n as i64,
                AVRational::new(1, self.sample_rate),
                self.cur_tb,
            );
        }
        if self.queued == 0 {
            self.has_pts = false;
        }
        (out, pts)
    }

}

fn channel_layout_from_link(link: &Link) -> AVChannelLayout {
    if link.channel_layout != 0 {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: link.channel_layout.count_ones() as i32,
            mask: link.channel_layout,
            map: Vec::new(),
        }
    } else {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: link.channels.max(0),
            mask: 0,
            map: Vec::new(),
        }
    }
}

fn fltp_frame_from_samples(
    samples: &[Vec<f32>],
    layout: &AVChannelLayout,
    sample_rate: i32,
    time_base: AVRational,
    pts: i64,
    nb_samples: usize,
) -> AVFrame {
    let channels = samples.len();
    let mut out = AVFrame::new();
    out.format = AV_SAMPLE_FMT_FLTP;
    out.channels = channels as i32;
    out.ch_layout = layout.clone();
    out.channel_layout = if layout.order == AV_CHANNEL_ORDER_NATIVE {
        layout.mask
    } else {
        0
    };
    out.sample_rate = sample_rate;
    out.time_base = time_base;
    out.pts = pts;
    out.nb_samples = nb_samples as i32;
    for c in 0..channels {
        let mut buf = Vec::with_capacity(samples[c].len() * 4);
        for &v in &samples[c] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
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

fn parse_window_func(val: &str) -> Result<i32, i32> {
    let t = strip_quotes(val);
    let t = t.trim();
    if let Some((_, v)) = WINDOW_NAMES.iter().find(|(n, _)| *n == t) {
        return Ok(*v as i32);
    }
    parse_int_opt(t, 0.0, 20.0).map(|v| v as i32)
}

// ============================================================ aspectralstats
//
// libavfilter/af_aspectralstats.c

pub const MEASURE_NONE: u32 = 0;
pub const MEASURE_ALL: u32 = u32::MAX;
pub const MEASURE_MEAN: u32 = 1 << 0;
pub const MEASURE_VARIANCE: u32 = 1 << 1;
pub const MEASURE_CENTROID: u32 = 1 << 2;
pub const MEASURE_SPREAD: u32 = 1 << 3;
pub const MEASURE_SKEWNESS: u32 = 1 << 4;
pub const MEASURE_KURTOSIS: u32 = 1 << 5;
pub const MEASURE_ENTROPY: u32 = 1 << 6;
pub const MEASURE_FLATNESS: u32 = 1 << 7;
pub const MEASURE_CREST: u32 = 1 << 8;
pub const MEASURE_FLUX: u32 = 1 << 9;
pub const MEASURE_SLOPE: u32 = 1 << 10;
pub const MEASURE_DECREASE: u32 = 1 << 11;
pub const MEASURE_ROLLOFF: u32 = 1 << 12;

pub const MEASURE_NAMES: &[(&str, i64)] = &[
    ("mean", MEASURE_MEAN as i64),
    ("variance", MEASURE_VARIANCE as i64),
    ("centroid", MEASURE_CENTROID as i64),
    ("spread", MEASURE_SPREAD as i64),
    ("skewness", MEASURE_SKEWNESS as i64),
    ("kurtosis", MEASURE_KURTOSIS as i64),
    ("entropy", MEASURE_ENTROPY as i64),
    ("flatness", MEASURE_FLATNESS as i64),
    ("crest", MEASURE_CREST as i64),
    ("flux", MEASURE_FLUX as i64),
    ("slope", MEASURE_SLOPE as i64),
    ("decrease", MEASURE_DECREASE as i64),
    ("rolloff", MEASURE_ROLLOFF as i64),
];

/// `ChannelSpectralStats`.
#[derive(Clone, Copy, Default, Debug)]
pub struct ChannelSpectralStats {
    pub mean: f32,
    pub variance: f32,
    pub centroid: f32,
    pub spread: f32,
    pub skewness: f32,
    pub kurtosis: f32,
    pub entropy: f32,
    pub flatness: f32,
    pub crest: f32,
    pub flux: f32,
    pub slope: f32,
    pub decrease: f32,
    pub rolloff: f32,
}

fn spectral_mean(spectral: &[f32], size: usize, _max_freq: i32) -> f32 {
    let mut sum = 0.0f32;
    for n in 0..size {
        sum += spectral[n];
    }
    sum / size as f32
}

#[inline]
fn sqrf(a: f32) -> f32 {
    a * a
}

#[inline]
fn cbrf(a: f32) -> f32 {
    a * a * a
}

fn spectral_variance(spectral: &[f32], size: usize, _max_freq: i32, mean: f32) -> f32 {
    let mut sum = 0.0f32;
    for n in 0..size {
        sum += sqrf(spectral[n] - mean);
    }
    sum / size as f32
}

fn spectral_centroid(spectral: &[f32], size: usize, max_freq: i32) -> f32 {
    let scale = max_freq as f32 / size as f32;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for n in 0..size {
        num += spectral[n] * n as f32 * scale;
        den += spectral[n];
    }
    if den <= f32::EPSILON {
        return 1.0;
    }
    num / den
}

fn spectral_spread(spectral: &[f32], size: usize, max_freq: i32, centroid: f32) -> f32 {
    let scale = max_freq as f32 / size as f32;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for n in 0..size {
        num += spectral[n] * sqrf(n as f32 * scale - centroid);
        den += spectral[n];
    }
    if den <= f32::EPSILON {
        return 1.0;
    }
    (num / den).sqrt()
}

fn spectral_skewness(
    spectral: &[f32],
    size: usize,
    max_freq: i32,
    centroid: f32,
    spread: f32,
) -> f32 {
    let scale = max_freq as f32 / size as f32;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for n in 0..size {
        num += spectral[n] * cbrf(n as f32 * scale - centroid);
        den += spectral[n];
    }
    den *= cbrf(spread);
    if den <= f32::EPSILON {
        return 1.0;
    }
    num / den
}

fn spectral_kurtosis(
    spectral: &[f32],
    size: usize,
    max_freq: i32,
    centroid: f32,
    spread: f32,
) -> f32 {
    let scale = max_freq as f32 / size as f32;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for n in 0..size {
        num += spectral[n] * sqrf(sqrf(n as f32 * scale - centroid));
        den += spectral[n];
    }
    den *= sqrf(sqrf(spread));
    if den <= f32::EPSILON {
        return 1.0;
    }
    num / den
}

fn spectral_entropy(spectral: &[f32], size: usize, _max_freq: i32) -> f32 {
    let mut num = 0.0f32;
    for n in 0..size {
        num += spectral[n] * (spectral[n] + f32::EPSILON).ln();
    }
    let den = (size as f32).ln();
    if den <= f32::EPSILON {
        return 1.0;
    }
    -num / den
}

fn spectral_flatness(spectral: &[f32], size: usize, _max_freq: i32) -> f32 {
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for n in 0..size {
        let v = f32::EPSILON + spectral[n];
        num += v.ln();
        den += v;
    }
    num /= size as f32;
    den /= size as f32;
    num = num.exp();
    if den <= f32::EPSILON {
        return 0.0;
    }
    num / den
}

fn spectral_crest(spectral: &[f32], size: usize, _max_freq: i32) -> f32 {
    let mut max = 0.0f32;
    let mut mean = 0.0f32;
    for n in 0..size {
        max = max.max(spectral[n]);
        mean += spectral[n];
    }
    mean /= size as f32;
    if mean <= f32::EPSILON {
        return 0.0;
    }
    max / mean
}

fn spectral_flux(
    spectral: &[f32],
    prev_spectral: &[f32],
    size: usize,
    _max_freq: i32,
) -> f32 {
    let mut sum = 0.0f32;
    for n in 0..size {
        sum += sqrf(spectral[n] - prev_spectral[n]);
    }
    sum.sqrt()
}

fn spectral_slope(spectral: &[f32], size: usize, _max_freq: i32) -> f32 {
    let mean_freq = size as f32 * 0.5f32;
    let mut mean_spectral = 0.0f32;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for n in 0..size {
        mean_spectral += spectral[n];
    }
    mean_spectral /= size as f32;
    for n in 0..size {
        num += ((n as f32 - mean_freq) / mean_freq) * (spectral[n] - mean_spectral);
        den += sqrf((n as f32 - mean_freq) / mean_freq);
    }
    if den.abs() <= f32::EPSILON {
        return 0.0;
    }
    num / den
}

fn spectral_decrease(spectral: &[f32], size: usize, _max_freq: i32) -> f32 {
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for n in 1..size {
        num += (spectral[n] - spectral[0]) / n as f32;
        den += spectral[n];
    }
    if den <= f32::EPSILON {
        return 0.0;
    }
    num / den
}

fn spectral_rolloff(spectral: &[f32], size: usize, max_freq: i32) -> f32 {
    let scale = max_freq as f32 / size as f32;
    let mut norm = 0.0f32;
    let mut sum = 0.0f32;
    let mut idx = 0i32;
    for n in 0..size {
        norm += spectral[n];
    }
    norm *= 0.85f32;
    for n in 0..size {
        sum += spectral[n];
        if sum >= norm {
            idx = n as i32;
            break;
        }
    }
    idx as f32 * scale
}

/// `af_aspectralstats.c` - spectral statistics metadata filter.
pub struct ASpectralStatsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `win_size` option (default 2048, range 32..65536).
    pub win_size: i32,
    /// `win_func` option (default hann=1, range 0..20).
    pub win_func: i32,
    /// `overlap` option (default 0.5, range 0..1).
    pub overlap: f32,
    /// `measure` flags (default all = 0xffffffff).
    pub measure: u32,
    /// Per-channel stats after the last processed frame.
    pub stats: Vec<ChannelSpectralStats>,
    channels: usize,
    sample_rate: i32,
    hop_size: i32,
    window_lut: Vec<f32>,
    fft: Vec<Fft>,
    fft_in: Vec<Vec<Cpx>>,
    fft_out: Vec<Vec<Cpx>>,
    magnitude: Vec<Vec<f32>>,
    prev_magnitude: Vec<Vec<f32>>,
    window: Vec<Vec<f32>>,
    fifo: FltpFifo,
    pending: VecDeque<AVFrame>,
    layout: AVChannelLayout,
    in_link: Link,
    configured: bool,
}

impl ASpectralStatsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP],
            )],
            win_size: 2048,
            win_func: WFUNC_HANNING,
            overlap: 0.5,
            measure: MEASURE_ALL,
            stats: Vec::new(),
            channels: 0,
            sample_rate: 0,
            hop_size: 0,
            window_lut: Vec::new(),
            fft: Vec::new(),
            fft_in: Vec::new(),
            fft_out: Vec::new(),
            magnitude: Vec::new(),
            prev_magnitude: Vec::new(),
            window: Vec::new(),
            fifo: FltpFifo::new(0),
            pending: VecDeque::new(),
            layout: AVChannelLayout::default(),
            in_link: Link::new(MEDIA_AUDIO),
            configured: false,
        });
        walk_opts(
            args,
            &["win_size", "win_func", "overlap", "measure"],
            |key, val| match key {
                "win_size" => {
                    s.win_size = parse_int_opt(val, 32.0, 65536.0)? as i32;
                    Ok(())
                }
                "win_func" => {
                    s.win_func = parse_window_func(val)?;
                    Ok(())
                }
                "overlap" => {
                    s.overlap = parse_float_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "measure" => {
                    let v = parse_flags_opt(
                        val,
                        MEASURE_NAMES,
                        MEASURE_ALL as i64,
                        0,
                        MEASURE_ALL as i64,
                        MEASURE_ALL as i64,
                    )?;
                    s.measure = v as i32 as u32;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(s)
    }

    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.sample_rate = link.sample_rate;
        self.in_link = link.clone();
        self.layout = channel_layout_from_link(link);
        let n = self.win_size as usize;
        self.window_lut = vec![0.0f32; n];
        let mut default_overlap = 0.0f32;
        generate_window_func(&mut self.window_lut, n, self.win_func, &mut default_overlap);
        if self.overlap == 1.0f32 {
            self.overlap = default_overlap;
        }
        self.hop_size = (self.win_size as f32 * (1.0f32 - self.overlap)) as i32;
        if self.hop_size <= 0 {
            return Err(EINVAL);
        }
        self.fft.clear();
        self.fft_out.clear();
        self.fft_in.clear();
        self.magnitude.clear();
        self.prev_magnitude.clear();
        self.window.clear();
        for _ in 0..self.channels {
            self.fft.push(Fft::new(n, false)?);
            self.fft_in.push(vec![Cpx::default(); n]);
            self.fft_out.push(vec![Cpx::default(); n]);
            self.magnitude.push(vec![0.0f32; n]);
            self.prev_magnitude.push(vec![0.0f32; n]);
            self.window.push(vec![0.0f32; n]);
        }
        self.stats = vec![ChannelSpectralStats::default(); self.channels];
        self.fifo = FltpFifo::new(self.channels);
        self.pending.clear();
        self.configured = true;
        Ok(())
    }

    fn filter_channel(&mut self, ch: usize) {
        let win_size = self.win_size as usize;
        let lut = self.window_lut.clone();
        // FFT input = window * lut
        let mut fft_in = vec![Cpx::default(); win_size];
        for i in 0..win_size {
            fft_in[i] = Cpx {
                re: self.window[ch][i] * lut[i],
                im: 0.0,
            };
        }
        let mut fft_out = vec![Cpx::default(); win_size];
        self.fft[ch].run(&fft_in, &mut fft_out);
        let scale = 1.0f32 / win_size as f32;
        for i in 0..win_size / 2 {
            fft_out[i].re *= scale;
            fft_out[i].im *= scale;
            self.magnitude[ch][i] = fft_out[i].re.hypot(fft_out[i].im);
        }
        self.fft_in[ch] = fft_in;
        self.fft_out[ch] = fft_out;
    }

    fn process_chunk(&mut self, samples: &[Vec<f32>], pts: i64) -> AVFrame {
        let ns = samples.first().map_or(0, Vec::len);
        let win_size = self.win_size as usize;
        let hop = self.hop_size as usize;
        let offset = win_size - hop;
        // shift window and insert the new samples, padding up to hop with zero
        for ch in 0..self.channels {
            let w = &mut self.window[ch];
            w.copy_within(hop..win_size, 0);
            for i in 0..ns {
                w[offset + i] = samples[ch][i];
            }
            for i in (offset + ns)..win_size {
                w[i] = 0.0;
            }
        }
        // compute magnitude/FFT per channel; stats for each channel use the
        // per-channel arrays exactly like filter_channel()
        for ch in 0..self.channels {
            self.filter_channel(ch);
        }
        let size = win_size / 2;
        let max_freq = self.sample_rate / 2;
        for ch in 0..self.channels {
            let mag = self.magnitude[ch].clone();
            let prev = self.prev_magnitude[ch].clone();
            let st = &mut self.stats[ch];
            if self.measure & (MEASURE_MEAN | MEASURE_VARIANCE) != 0 {
                st.mean = spectral_mean(&mag, size, max_freq);
            }
            if self.measure & MEASURE_VARIANCE != 0 {
                st.variance = spectral_variance(&mag, size, max_freq, st.mean);
            }
            if self.measure & (MEASURE_SPREAD | MEASURE_KURTOSIS | MEASURE_SKEWNESS | MEASURE_CENTROID)
                != 0
            {
                st.centroid = spectral_centroid(&mag, size, max_freq);
            }
            if self.measure & (MEASURE_SPREAD | MEASURE_KURTOSIS | MEASURE_SKEWNESS) != 0 {
                st.spread = spectral_spread(&mag, size, max_freq, st.centroid);
            }
            if self.measure & MEASURE_SKEWNESS != 0 {
                st.skewness = spectral_skewness(&mag, size, max_freq, st.centroid, st.spread);
            }
            if self.measure & MEASURE_KURTOSIS != 0 {
                st.kurtosis = spectral_kurtosis(&mag, size, max_freq, st.centroid, st.spread);
            }
            if self.measure & MEASURE_ENTROPY != 0 {
                st.entropy = spectral_entropy(&mag, size, max_freq);
            }
            if self.measure & MEASURE_FLATNESS != 0 {
                st.flatness = spectral_flatness(&mag, size, max_freq);
            }
            if self.measure & MEASURE_CREST != 0 {
                st.crest = spectral_crest(&mag, size, max_freq);
            }
            if self.measure & MEASURE_FLUX != 0 {
                st.flux = spectral_flux(&mag, &prev, size, max_freq);
            }
            if self.measure & MEASURE_SLOPE != 0 {
                st.slope = spectral_slope(&mag, size, max_freq);
            }
            if self.measure & MEASURE_DECREASE != 0 {
                st.decrease = spectral_decrease(&mag, size, max_freq);
            }
            if self.measure & MEASURE_ROLLOFF != 0 {
                st.rolloff = spectral_rolloff(&mag, size, max_freq);
            }
            for i in 0..win_size {
                self.prev_magnitude[ch][i] = self.magnitude[ch][i];
            }
        }
        let mut out = fltp_frame_from_samples(
            samples,
            &self.layout,
            self.sample_rate,
            self.in_link.time_base,
            pts,
            ns,
        );
        let mut keys: Vec<(String, String)> = Vec::new();
        for ch in 0..self.channels {
            let st = self.stats[ch];
            let mut push = |key: &str, v: f32| {
                keys.push((
                    format!("lavfi.aspectralstats.{}.{}", ch + 1, key),
                    format_g(f64::from(v)),
                ));
            };
            if self.measure & MEASURE_MEAN != 0 {
                push("mean", st.mean);
            }
            if self.measure & MEASURE_VARIANCE != 0 {
                push("variance", st.variance);
            }
            if self.measure & MEASURE_CENTROID != 0 {
                push("centroid", st.centroid);
            }
            if self.measure & MEASURE_SPREAD != 0 {
                push("spread", st.spread);
            }
            if self.measure & MEASURE_SKEWNESS != 0 {
                push("skewness", st.skewness);
            }
            if self.measure & MEASURE_KURTOSIS != 0 {
                push("kurtosis", st.kurtosis);
            }
            if self.measure & MEASURE_ENTROPY != 0 {
                push("entropy", st.entropy);
            }
            if self.measure & MEASURE_FLATNESS != 0 {
                push("flatness", st.flatness);
            }
            if self.measure & MEASURE_CREST != 0 {
                push("crest", st.crest);
            }
            if self.measure & MEASURE_FLUX != 0 {
                push("flux", st.flux);
            }
            if self.measure & MEASURE_SLOPE != 0 {
                push("slope", st.slope);
            }
            if self.measure & MEASURE_DECREASE != 0 {
                push("decrease", st.decrease);
            }
            if self.measure & MEASURE_ROLLOFF != 0 {
                push("rolloff", st.rolloff);
            }
        }
        for (k, v) in keys {
            av_dict_set(&mut out.metadata, Some(&k), Some(&v), 0);
        }
        out
    }

    /// Return complete output frames buffered behind the one returned by
    /// `filter_frame`.
    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.pending.drain(..).collect()
    }

    /// EOF: emit the remaining partial block like ff_inlink_consume_samples
    /// does once the input link has `status_in`.
    pub fn drain(&mut self) -> Vec<AVFrame> {
        if self.configured && self.fifo.queued > 0 {
            let n = self.fifo.queued.min(self.hop_size as usize);
            let (samples, pts) = self.fifo.pop(n);
            let out = self.process_chunk(&samples, pts);
            self.pending.push_back(out);
        }
        self.take_pending()
    }
}

impl FilterInstance for ASpectralStatsFilter {
    fn name(&self) -> &str {
        "aspectralstats"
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
        self.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_input(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != self.channels {
            return Err(EINVAL);
        }
        self.fifo.push(&frame, link);
        let hop = self.hop_size as usize;
        while self.fifo.queued >= hop {
            let (samples, pts) = self.fifo.pop(hop);
            let out = self.process_chunk(&samples, pts);
            self.pending.push_back(out);
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

// ================================================================ afftfilt
//
// libavfilter/af_afftfilt.c

pub const AFFT_VAR_SAMPLE_RATE: usize = 0;
pub const AFFT_VAR_BIN: usize = 1;
pub const AFFT_VAR_NBBINS: usize = 2;
pub const AFFT_VAR_CHANNEL: usize = 3;
pub const AFFT_VAR_CHANNELS: usize = 4;
pub const AFFT_VAR_PTS: usize = 5;
pub const AFFT_VAR_REAL: usize = 6;
pub const AFFT_VAR_IMAG: usize = 7;
pub const AFFT_VAR_NB: usize = 8;
pub const AFFT_VAR_NAMES: &[&str] = &["sr", "b", "nb", "ch", "chs", "pts", "re", "im"];
pub const AFFT_FUNC2_NAMES: &[&str] = &["real", "imag"];

struct AfftdEvalCtx {
    fft_out: Vec<Vec<Cpx>>,
    nb_exprs: usize,
    window_size: i32,
}

fn afft_realf(priv_: &mut (dyn std::any::Any + 'static), x: f64, ch: f64) -> f64 {
    let c = priv_
        .downcast_mut::<AfftdEvalCtx>()
        .expect("afftfilt eval context");
    let ich = av_clip(ch as i32, 0, c.nb_exprs as i32 - 1) as usize;
    let ix = av_clip(x as i32, 0, c.window_size / 2) as usize;
    f64::from(c.fft_out[ich][ix].re)
}

fn afft_imagf(priv_: &mut (dyn std::any::Any + 'static), x: f64, ch: f64) -> f64 {
    let c = priv_
        .downcast_mut::<AfftdEvalCtx>()
        .expect("afftfilt eval context");
    let ich = av_clip(ch as i32, 0, c.nb_exprs as i32 - 1) as usize;
    let ix = av_clip(x as i32, 0, c.window_size / 2) as usize;
    f64::from(c.fft_out[ich][ix].im)
}

/// `af_afftfilt.c` - arbitrary expressions in the frequency domain.
pub struct AFFTFiltFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `real` option (default "re").
    pub real_str: String,
    /// `imag` option (default "im").
    pub imag_str: String,
    /// `win_size` option (default 4096, range 16..131072).
    pub fft_size: i32,
    /// `win_func` option (default hann=1, range 0..20).
    pub win_func: i32,
    /// `overlap` option (default 0.75, range 0..1).
    pub overlap: f32,
    channels: usize,
    window_size: i32,
    hop_size: i32,
    window_lut: Vec<f32>,
    fft: Vec<Fft>,
    ifft: Vec<Fft>,
    fft_in: Vec<Vec<Cpx>>,
    fft_out: Vec<Vec<Cpx>>,
    fft_temp: Vec<Vec<Cpx>>,
    real: Vec<AVExpr>,
    imag: Vec<AVExpr>,
    nb_exprs: usize,
    window: Vec<Vec<f32>>,
    buffer: Vec<Vec<f32>>,
    fifo: FltpFifo,
    pending: VecDeque<AVFrame>,
    layout: AVChannelLayout,
    in_link: Link,
    configured: bool,
}

impl AFFTFiltFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP],
            )],
            real_str: "re".to_string(),
            imag_str: "im".to_string(),
            fft_size: 4096,
            win_func: WFUNC_HANNING,
            overlap: 0.75,
            channels: 0,
            window_size: 0,
            hop_size: 0,
            window_lut: Vec::new(),
            fft: Vec::new(),
            ifft: Vec::new(),
            fft_in: Vec::new(),
            fft_out: Vec::new(),
            fft_temp: Vec::new(),
            real: Vec::new(),
            imag: Vec::new(),
            nb_exprs: 0,
            window: Vec::new(),
            buffer: Vec::new(),
            fifo: FltpFifo::new(0),
            pending: VecDeque::new(),
            layout: AVChannelLayout::default(),
            in_link: Link::new(MEDIA_AUDIO),
            configured: false,
        });
        walk_opts(
            args,
            &["real", "imag", "win_size", "win_func", "overlap"],
            |key, val| match key {
                "real" => {
                    s.real_str = strip_quotes(val);
                    Ok(())
                }
                "imag" => {
                    s.imag_str = strip_quotes(val);
                    Ok(())
                }
                "win_size" => {
                    s.fft_size = parse_int_opt(val, 16.0, 131072.0)? as i32;
                    Ok(())
                }
                "win_func" => {
                    s.win_func = parse_window_func(val)?;
                    Ok(())
                }
                "overlap" => {
                    s.overlap = parse_float_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(s)
    }

    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.in_link = link.clone();
        self.layout = channel_layout_from_link(link);
        self.window_size = self.fft_size;
        let n = self.window_size as usize;
        self.fft.clear();
        self.ifft.clear();
        for _ in 0..self.channels {
            self.fft.push(Fft::new(n, false)?);
            self.ifft.push(Fft::new(n, true)?);
        }
        self.fft_in = vec![vec![Cpx::default(); n]; self.channels];
        self.fft_out = vec![vec![Cpx::default(); n]; self.channels];
        self.fft_temp = vec![vec![Cpx::default(); n]; self.channels];
        self.real.clear();
        self.imag.clear();
        self.nb_exprs = 0;

        let funcs2: [ExprFunc2; 2] = [afft_realf, afft_imagf];
        let real_tokens: Vec<&str> = self
            .real_str
            .split('|')
            .filter(|t| !t.is_empty())
            .collect();
        let mut last_expr = "1";
        for ch in 0..self.channels {
            let expr = match real_tokens.get(ch) {
                Some(t) => {
                    last_expr = *t;
                    *t
                }
                None => last_expr,
            };
            let e = av_expr_parse(expr, AFFT_VAR_NAMES, &[], &[], AFFT_FUNC2_NAMES, &funcs2)?;
            self.real.push(e);
            self.nb_exprs += 1;
        }
        let imag_tokens: Vec<&str> = self
            .imag_str
            .split('|')
            .filter(|t| !t.is_empty())
            .collect();
        let mut last_expr = "1";
        for ch in 0..self.channels {
            let expr = match imag_tokens.get(ch) {
                Some(t) => {
                    last_expr = *t;
                    *t
                }
                None => last_expr,
            };
            let e = av_expr_parse(expr, AFFT_VAR_NAMES, &[], &[], AFFT_FUNC2_NAMES, &funcs2)?;
            self.imag.push(e);
        }

        self.window_lut = vec![0.0f32; n];
        let mut default_overlap = 0.0f32;
        generate_window_func(&mut self.window_lut, n, self.win_func, &mut default_overlap);
        for i in 0..n {
            self.window_lut[i] = (self.window_lut[i] / n as f32).sqrt();
        }
        if self.overlap == 1.0f32 {
            self.overlap = default_overlap;
        }
        self.hop_size = (self.window_size as f32 * (1.0f32 - self.overlap)) as i32;
        if self.hop_size <= 0 {
            return Err(EINVAL);
        }
        self.window = vec![vec![0.0f32; n * 2]; self.channels];
        self.buffer = vec![vec![0.0f32; n * 2]; self.channels];
        self.fifo = FltpFifo::new(self.channels);
        self.pending.clear();
        self.configured = true;
        Ok(())
    }

    fn process_chunk(&mut self, samples: &[Vec<f32>], pts: i64) -> AVFrame {
        let ns = samples.first().map_or(0, Vec::len);
        let win_size = self.window_size as usize;
        let hop = self.hop_size as usize;
        let offset = win_size - hop;
        for ch in 0..self.channels {
            let w = &mut self.window[ch];
            w.copy_within(hop..hop + offset, 0);
            for i in 0..ns {
                w[offset + i] = samples[ch][i];
            }
            for i in (offset + ns)..(offset + hop) {
                w[i] = 0.0;
            }
            for i in 0..win_size {
                self.fft_in[ch][i] = Cpx {
                    re: self.window[ch][i] * self.window_lut[i],
                    im: 0.0,
                };
            }
        }
        // forward FFTs (tx_channel)
        for ch in 0..self.channels {
            let src = self.fft_in[ch].clone();
            let mut dst = vec![Cpx::default(); win_size];
            self.fft[ch].run(&src, &mut dst);
            self.fft_out[ch] = dst;
        }
        // filter_channel
        let mut values = [0.0f64; AFFT_VAR_NB];
        values[AFFT_VAR_PTS] = pts as f64;
        values[AFFT_VAR_SAMPLE_RATE] = f64::from(self.in_link.sample_rate);
        values[AFFT_VAR_NBBINS] = f64::from(self.window_size / 2);
        values[AFFT_VAR_CHANNELS] = self.channels as f64;
        let factor = (1.0f32 - self.overlap).sqrt();
        for ch in 0..self.channels {
            values[AFFT_VAR_CHANNEL] = ch as f64;
            let mut eval_ctx = AfftdEvalCtx {
                fft_out: self.fft_out.clone(),
                nb_exprs: self.nb_exprs,
                window_size: self.window_size,
            };
            let mut temp = vec![Cpx::default(); win_size];
            for n in 0..=(win_size / 2) {
                values[AFFT_VAR_BIN] = n as f64;
                values[AFFT_VAR_REAL] = f64::from(self.fft_out[ch][n].re);
                values[AFFT_VAR_IMAG] = f64::from(self.fft_out[ch][n].im);
                let fr = av_expr_eval(&mut self.real[ch], &values, &mut eval_ctx) as f32;
                let fi = av_expr_eval(&mut self.imag[ch], &values, &mut eval_ctx) as f32;
                temp[n] = Cpx { re: fr, im: fi };
            }
            let mut x = win_size / 2 - 1;
            for n in (win_size / 2 + 1)..win_size {
                temp[n] = Cpx {
                    re: temp[x].re,
                    im: -temp[x].im,
                };
                if x > 0 {
                    x -= 1;
                }
            }
            let mut inv_out = vec![Cpx::default(); win_size];
            self.ifft[ch].run(&temp, &mut inv_out);
            self.fft_out[ch] = inv_out;
            let buf = &mut self.buffer[ch];
            buf.copy_within(hop..hop + win_size, 0);
            for i in 0..win_size {
                buf[i] += self.fft_out[ch][i].re * self.window_lut[i] * factor;
            }
        }
        // out = ff_get_audio_buffer(outlink, hop_size) then nb_samples = in->nb_samples
        let mut out = AVFrame::new();
        out.format = AV_SAMPLE_FMT_FLTP;
        out.channels = self.channels as i32;
        out.ch_layout = self.layout.clone();
        out.channel_layout = if self.layout.order == AV_CHANNEL_ORDER_NATIVE {
            self.layout.mask
        } else {
            0
        };
        out.sample_rate = self.in_link.sample_rate;
        out.time_base = self.in_link.time_base;
        out.pts = pts;
        out.nb_samples = ns as i32;
        for ch in 0..self.channels {
            let mut buf = Vec::with_capacity(hop * 4);
            for i in 0..hop {
                buf.extend_from_slice(&self.buffer[ch][i].to_le_bytes());
            }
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

    /// Return complete output frames buffered behind the one returned by
    /// `filter_frame`.
    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.pending.drain(..).collect()
    }

    /// EOF remainder (partial block padded with zeros, output `nb_samples`
    /// equals the partial count, like `filter_frame()`'s `out->nb_samples =
    /// in->nb_samples`).
    pub fn drain(&mut self) -> Vec<AVFrame> {
        if self.configured && self.fifo.queued > 0 {
            let n = self.fifo.queued.min(self.hop_size as usize);
            let (samples, pts) = self.fifo.pop(n);
            let out = self.process_chunk(&samples, pts);
            self.pending.push_back(out);
        }
        self.take_pending()
    }
}

impl FilterInstance for AFFTFiltFilter {
    fn name(&self) -> &str {
        "afftfilt"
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
        self.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_input(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != self.channels {
            return Err(EINVAL);
        }
        self.fifo.push(&frame, link);
        let hop = self.hop_size as usize;
        while self.fifo.queued >= hop {
            let (samples, pts) = self.fifo.pop(hop);
            let out = self.process_chunk(&samples, pts);
            self.pending.push_back(out);
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

// ================================================================ showfreqs
//
// libavfilter/avf_showfreqs.c

pub const SF_MODE_LINE: i32 = 0;
pub const SF_MODE_BAR: i32 = 1;
pub const SF_MODE_DOT: i32 = 2;
pub const SF_ASCALE_LINEAR: i32 = 0;
pub const SF_ASCALE_SQRT: i32 = 1;
pub const SF_ASCALE_CBRT: i32 = 2;
pub const SF_ASCALE_LOG: i32 = 3;
pub const SF_FSCALE_LINEAR: i32 = 0;
pub const SF_FSCALE_LOG: i32 = 1;
pub const SF_FSCALE_RLOG: i32 = 2;
pub const SF_CMODE_COMBINED: i32 = 0;
pub const SF_CMODE_SEPARATE: i32 = 1;
pub const SF_DATA_MAGNITUDE: i32 = 0;
pub const SF_DATA_PHASE: i32 = 1;
pub const SF_DATA_DELAY: i32 = 2;

const SHOWFREQS_COLORS_DEFAULT: &str =
    "red|green|blue|yellow|orange|lime|pink|magenta|brown";

/// `avf_showfreqs.c` - convert input audio to a frequencies video output.
pub struct ShowFreqsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `size` option (default 1024x512).
    pub w: i32,
    pub h: i32,
    /// `rate` option (default 25/1).
    pub frame_rate: AVRational,
    /// `mode` option (default bar=1).
    pub mode: i32,
    /// `ascale` option (default log=3).
    pub ascale: i32,
    /// `fscale` option (default lin=0).
    pub fscale: i32,
    /// `win_size` option (default 2048).
    pub win_size: i32,
    /// `win_func` option (default hann=1).
    pub win_func: i32,
    /// `overlap` option (default 1.0; 1 selects the window default).
    pub overlap: f32,
    /// `averaging` option (default 1).
    pub averaging: i32,
    /// `colors` option.
    pub colors: String,
    /// `cmode` option (default combined=0).
    pub cmode: i32,
    /// `minamp` option (default 1e-6).
    pub minamp: f32,
    /// `data` option (default magnitude=0).
    pub data_mode: i32,
    /// `channels` option (default "all").
    pub channels_str: String,
    channels: usize,
    nb_draw_channels: i32,
    bypass: Vec<bool>,
    nb_freq: i32,
    window_lut: Vec<f32>,
    hop_size: i32,
    scale: f32,
    fft: Option<Fft>,
    fft_in: Vec<Vec<Cpx>>,
    fft_out: Vec<Vec<Cpx>>,
    avg_data: Vec<Vec<f32>>,
    window: Vec<Vec<f32>>,
    out_time_base: AVRational,
    in_time_base: AVRational,
    old_pts: i64,
    pts: i64,
    frame_count_in: i64,
    draw_layout: AVChannelLayout,
    fifo: FltpFifo,
    pending: VecDeque<AVFrame>,
    layout: AVChannelLayout,
    sample_rate: i32,
    configured: bool,
}

impl ShowFreqsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_VIDEO,
                &[rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA],
            )],
            w: 1024,
            h: 512,
            frame_rate: AVRational::new(25, 1),
            mode: SF_MODE_BAR,
            ascale: SF_ASCALE_LOG,
            fscale: SF_FSCALE_LINEAR,
            win_size: 2048,
            win_func: WFUNC_HANNING,
            overlap: 1.0,
            averaging: 1,
            colors: SHOWFREQS_COLORS_DEFAULT.to_string(),
            cmode: SF_CMODE_COMBINED,
            minamp: 1e-6f32,
            data_mode: SF_DATA_MAGNITUDE,
            channels_str: "all".to_string(),
            channels: 0,
            nb_draw_channels: 0,
            bypass: Vec::new(),
            nb_freq: 0,
            window_lut: Vec::new(),
            hop_size: 0,
            scale: 0.0,
            fft: None,
            fft_in: Vec::new(),
            fft_out: Vec::new(),
            avg_data: Vec::new(),
            window: Vec::new(),
            out_time_base: AVRational::new(1, 25),
            in_time_base: AVRational::new(1, 44100),
            old_pts: i64::MIN,
            pts: 0,
            frame_count_in: 0,
            draw_layout: AVChannelLayout::default(),
            fifo: FltpFifo::new(0),
            pending: VecDeque::new(),
            layout: AVChannelLayout::default(),
            sample_rate: 0,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "size", "rate", "mode", "ascale", "fscale", "win_size", "win_func", "overlap",
                "averaging", "colors", "cmode", "minamp", "data", "channels",
            ],
            |key, val| match key {
                "size" | "s" => {
                    let (w, h) = av_parse_video_size(&strip_quotes(val))?;
                    s.w = w;
                    s.h = h;
                    Ok(())
                }
                "rate" | "r" => {
                    s.frame_rate = av_parse_video_rate(&strip_quotes(val))?;
                    Ok(())
                }
                "mode" => {
                    s.mode = parse_int_named(
                        val,
                        &[
                            ("line", SF_MODE_LINE as i64),
                            ("bar", SF_MODE_BAR as i64),
                            ("dot", SF_MODE_DOT as i64),
                        ],
                        0.0,
                        2.0,
                    )? as i32;
                    Ok(())
                }
                "ascale" => {
                    s.ascale = parse_int_named(
                        val,
                        &[
                            ("lin", SF_ASCALE_LINEAR as i64),
                            ("sqrt", SF_ASCALE_SQRT as i64),
                            ("cbrt", SF_ASCALE_CBRT as i64),
                            ("log", SF_ASCALE_LOG as i64),
                        ],
                        0.0,
                        3.0,
                    )? as i32;
                    Ok(())
                }
                "fscale" => {
                    s.fscale = parse_int_named(
                        val,
                        &[
                            ("lin", SF_FSCALE_LINEAR as i64),
                            ("log", SF_FSCALE_LOG as i64),
                            ("rlog", SF_FSCALE_RLOG as i64),
                        ],
                        0.0,
                        2.0,
                    )? as i32;
                    Ok(())
                }
                "win_size" => {
                    s.win_size = parse_int_opt(val, 16.0, 65536.0)? as i32;
                    Ok(())
                }
                "win_func" => {
                    s.win_func = parse_window_func(val)?;
                    Ok(())
                }
                "overlap" => {
                    s.overlap = parse_float_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "averaging" => {
                    s.averaging = parse_int_opt(val, 0.0, i32::MAX as f64)? as i32;
                    Ok(())
                }
                "colors" => {
                    s.colors = strip_quotes(val);
                    Ok(())
                }
                "cmode" => {
                    s.cmode = parse_int_named(
                        val,
                        &[
                            ("combined", SF_CMODE_COMBINED as i64),
                            ("separate", SF_CMODE_SEPARATE as i64),
                        ],
                        0.0,
                        1.0,
                    )? as i32;
                    Ok(())
                }
                "minamp" => {
                    s.minamp =
                        parse_float_opt(val, f64::from(f32::MIN_POSITIVE), 1e-6)?;
                    Ok(())
                }
                "data" => {
                    s.data_mode = parse_int_named(
                        val,
                        &[
                            ("magnitude", SF_DATA_MAGNITUDE as i64),
                            ("phase", SF_DATA_PHASE as i64),
                            ("delay", SF_DATA_DELAY as i64),
                        ],
                        0.0,
                        2.0,
                    )? as i32;
                    Ok(())
                }
                "channels" => {
                    s.channels_str = strip_quotes(val);
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(s)
    }

    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.sample_rate = link.sample_rate;
        self.layout = channel_layout_from_link(link);
        self.in_time_base = link.time_base;
        self.out_time_base = av_inv_q(self.frame_rate);
        self.old_pts = i64::MIN;
        self.pts = 0;
        self.frame_count_in = 0;
        self.nb_freq = self.win_size / 2;
        let n = self.win_size as usize;
        self.fft = Some(Fft::new(n, false)?);
        self.fft_in = vec![vec![Cpx::default(); n]; self.channels];
        self.fft_out = vec![vec![Cpx::default(); n]; self.channels];
        self.avg_data = vec![vec![0.0f32; self.nb_freq as usize]; self.channels];
        self.window = vec![vec![0.0f32; n]; self.channels];
        self.bypass = vec![false; self.channels];
        self.nb_draw_channels = self.channels as i32;
        self.window_lut = vec![0.0f32; n];
        let mut default_overlap = 0.0f32;
        generate_window_func(&mut self.window_lut, n, self.win_func, &mut default_overlap);
        if self.overlap == 1.0f32 {
            self.overlap = default_overlap;
        }
        self.hop_size = ((1.0f64 - f64::from(self.overlap)) * f64::from(self.win_size)) as i32;
        if self.hop_size < 1 {
            return Err(EINVAL);
        }
        self.scale = 0.0f32;
        for i in 0..n {
            self.scale += self.window_lut[i] * self.window_lut[i];
        }
        self.draw_layout = self.layout.clone();
        if self.channels_str != "all" {
            let parsed = AVChannelLayout::from_string(&self.channels_str);
            match parsed {
                Ok(l) => {
                    let mut nb = 0i32;
                    for ch in 0..self.channels {
                        let channel = self.layout.channel_from_index(ch as u32);
                        let missing = l.index_from_channel(channel) < 0;
                        self.bypass[ch] = missing;
                        if !missing {
                            nb += 1;
                        }
                    }
                    self.nb_draw_channels = nb;
                    self.draw_layout = l;
                }
                Err(_) => {
                    for ch in 0..self.channels {
                        self.bypass[ch] = true;
                    }
                    self.nb_draw_channels = 0;
                    self.draw_layout = AVChannelLayout::default();
                }
            }
        }
        self.fifo = FltpFifo::new(self.channels);
        self.pending.clear();
        self.configured = true;
        Ok(())
    }

    fn get_sx(&self, f: i32) -> i32 {
        match self.fscale {
            SF_FSCALE_LINEAR => ((self.w as f32 / self.nb_freq as f32) * f as f32) as i32,
            SF_FSCALE_LOG => {
                (self.w as f64
                    - (self.w as f64).powf(
                        (self.nb_freq - f - 1) as f64 / (self.nb_freq - 1) as f64,
                    )) as i32
            }
            SF_FSCALE_RLOG => {
                (self.w as f64).powf(f as f64 / (self.nb_freq - 1) as f64) as i32
            }
            _ => 0,
        }
    }

    fn get_bsize(&self, f: i32) -> f32 {
        match self.fscale {
            SF_FSCALE_LINEAR => self.w as f32 / self.nb_freq as f32,
            SF_FSCALE_LOG => ((self.w as f64).powf(
                (self.nb_freq - f - 1) as f64 / (self.nb_freq - 1) as f64,
            ) - (self.w as f64).powf(
                (self.nb_freq - f - 2) as f64 / (self.nb_freq - 1) as f64,
            )) as f32,
            SF_FSCALE_RLOG => ((self.w as f64)
                .powf((f + 1) as f64 / (self.nb_freq - 1) as f64)
                - (self.w as f64).powf(f as f64 / (self.nb_freq - 1) as f64))
                as f32,
            _ => 1.0,
        }
    }

    fn draw_dot(pic: &mut [u8], w: i32, h: i32, x: i32, y: i32, fg: [u8; 4]) {
        if x < 0 || y < 0 || x >= w || y >= h {
            return;
        }
        let o = (y as usize * w as usize + x as usize) * 4;
        let existing = u32::from_le_bytes([pic[o], pic[o + 1], pic[o + 2], pic[o + 3]]);
        let f = u32::from_le_bytes(fg);
        let v = if existing & 0x00ff_ffff != 0 {
            f | existing
        } else {
            f
        };
        pic[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn plot_freq(
        &mut self,
        ch: usize,
        mut a: f64,
        f: i32,
        fg: [u8; 4],
        prev_y: &mut i32,
        pic: &mut [u8],
    ) {
        let w = self.w;
        let h = self.h;
        let min = f64::from(self.minamp);
        let avg = self.avg_data[ch][f as usize];
        let bsize = self.get_bsize(f);
        let sx = self.get_sx(f);
        let mut end = h;
        let mut y: i32;

        match self.ascale {
            SF_ASCALE_SQRT => a = 1.0 - a.sqrt(),
            SF_ASCALE_CBRT => a = 1.0 - a.cbrt(),
            SF_ASCALE_LOG => a = av_clipd(a, min, 1.0).ln() / min.ln(),
            SF_ASCALE_LINEAR => a = 1.0 - a,
            _ => {}
        }
        match self.cmode {
            SF_CMODE_COMBINED => {
                y = (a * f64::from(h) - 1.0) as i32;
            }
            SF_CMODE_SEPARATE => {
                end = (h / self.nb_draw_channels) * (ch as i32 + 1);
                let band = h / self.nb_draw_channels;
                y = (f64::from(band * ch as i32) + a * f64::from(band) - 1.0) as i32;
            }
            _ => y = -1,
        }
        if y < 0 {
            return;
        }
        match self.averaging {
            0 => {
                let v = if self.frame_count_in == 0 {
                    y as f32
                } else {
                    0i32.min(y) as f32
                };
                self.avg_data[ch][f as usize] = v;
                y = v as i32;
            }
            1 => {}
            _ => {
                let denom = (self.frame_count_in + 1).min(i64::from(self.averaging)) as f32
                    * y as f32;
                let v = avg + (y as f32) * (y as f32 - avg) / denom;
                self.avg_data[ch][f as usize] = v;
                y = av_clip(v as i32, 0, h - 1);
            }
        }
        match self.mode {
            SF_MODE_LINE => {
                if *prev_y == -1 {
                    *prev_y = y;
                }
                if y <= *prev_y {
                    let mut x = sx + 1;
                    while x < w && (x as f32) < (sx as f32 + bsize) {
                        Self::draw_dot(pic, w, h, x, y, fg);
                        x += 1;
                    }
                    for i in y..=*prev_y {
                        Self::draw_dot(pic, w, h, sx, i, fg);
                    }
                } else {
                    for i in *prev_y..=y {
                        Self::draw_dot(pic, w, h, sx, i, fg);
                    }
                    let mut x = sx + 1;
                    while x < w && (x as f32) < (sx as f32 + bsize) {
                        Self::draw_dot(pic, w, h, x, y, fg);
                        x += 1;
                    }
                }
                *prev_y = y;
            }
            SF_MODE_BAR => {
                let mut x = sx;
                while x < w && (x as f32) < (sx as f32 + bsize) {
                    for i in y..end {
                        Self::draw_dot(pic, w, h, x, i, fg);
                    }
                    x += 1;
                }
            }
            SF_MODE_DOT => {
                let mut x = sx;
                while x < w && (x as f32) < (sx as f32 + bsize) {
                    Self::draw_dot(pic, w, h, x, y, fg);
                    x += 1;
                }
            }
            _ => {}
        }
    }

    fn process_chunk(&mut self, samples: &[Vec<f32>], pts_in: i64) -> Option<AVFrame> {
        let ns = samples.first().map_or(0, Vec::len);
        let win_size = self.win_size as usize;
        let hop = self.hop_size as usize;
        let offset = win_size - hop;
        for ch in 0..self.channels {
            let dst = &mut self.window[ch];
            dst.copy_within(hop..win_size, 0);
            for i in 0..ns {
                dst[offset + i] = samples[ch][i];
            }
            for i in (offset + ns)..win_size {
                dst[i] = 0.0;
            }
        }
        // FFT for every non-bypassed channel
        for ch in 0..self.channels {
            if self.bypass[ch] {
                continue;
            }
            let mut src = vec![Cpx::default(); win_size];
            for i in 0..win_size {
                src[i] = Cpx {
                    re: self.window[ch][i] * self.window_lut[i],
                    im: 0.0,
                };
            }
            let mut dst = vec![Cpx::default(); win_size];
            if let Some(fft) = self.fft.as_mut() {
                fft.run(&src, &mut dst);
            }
            self.fft_out[ch] = dst;
        }
        let pts = av_rescale_q(pts_in, self.in_time_base, self.out_time_base);
        if self.old_pts >= pts {
            return None;
        }
        self.old_pts = pts;
        self.pts = pts;

        let mut pic = vec![0u8; (self.w.max(0) as usize) * (self.h.max(0) as usize) * 4];
        let colors = self.colors.clone();
        let color_tokens = strtok_all(&colors, " |");
        for ch in 0..self.channels {
            let mut fg: [u8; 4] = [0xff, 0xff, 0xff, 0xff];
            if let Some(color) = color_tokens.get(ch) {
                if let Ok(rgba) = av_parse_color(color) {
                    fg = rgba;
                }
            }
            if self.bypass[ch] {
                continue;
            }
            let mut prev_y: i32 = -1;
            match self.data_mode {
                SF_DATA_MAGNITUDE => {
                    for f in 0..self.nb_freq {
                        let re = self.fft_out[ch][f as usize].re;
                        let im = self.fft_out[ch][f as usize].im;
                        // M(a,b) = sqrt((float)a*a + (float)b*b): the
                        // products are float, the sqrt is double.
                        let mag2 = re * re + im * im;
                        let a = av_clipd(
                            f64::from(mag2).sqrt() / f64::from(self.scale),
                            0.0,
                            1.0,
                        );
                        self.plot_freq(ch, a, f, fg, &mut prev_y, &mut pic);
                    }
                }
                SF_DATA_PHASE => {
                    for f in 0..self.nb_freq {
                        let re = f64::from(self.fft_out[ch][f as usize].re);
                        let im = f64::from(self.fft_out[ch][f as usize].im);
                        let a = av_clipd(
                            (std::f64::consts::PI + im.atan2(re)) / (2.0 * std::f64::consts::PI),
                            0.0,
                            1.0,
                        );
                        self.plot_freq(ch, a, f, fg, &mut prev_y, &mut pic);
                    }
                }
                SF_DATA_DELAY => {
                    for f in 0..self.nb_freq {
                        let fi = f as usize;
                        let re = self.fft_out[ch][fi].re;
                        let im = self.fft_out[ch][fi].im;
                        // upstream accesses fft_data[ch][f-1] (index -1 at f=0);
                        // the port treats the out-of-bounds slot as zero.
                        let (re_m1, im_m1) = if fi > 0 {
                            (
                                self.fft_out[ch][fi - 1].re,
                                self.fft_out[ch][fi - 1].im,
                            )
                        } else {
                            (0.0f32, 0.0f32)
                        };
                        // P(IM*RE1 - IM1*RE, RE*RE1 + IM*IM1): the products
                        // and the subtraction/addition are float, then atan2
                        // promotes to double.
                        let num = im * re_m1 - im_m1 * re;
                        let den = re * re_m1 + im * im_m1;
                        let a = av_clipd(
                            (std::f64::consts::PI
                                - f64::from(num).atan2(f64::from(den)))
                                / (2.0 * std::f64::consts::PI),
                            0.0,
                            1.0,
                        );
                        self.plot_freq(ch, a, f, fg, &mut prev_y, &mut pic);
                    }
                }
                _ => {}
            }
        }
        self.frame_count_in += 1;
        let mut out = video_frame_planes(
            rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA,
            self.w,
            self.h,
            self.w as usize * 4,
            vec![pic],
        );
        out.pts = self.pts;
        out.duration = 1;
        out.sample_aspect_ratio = AVRational::new(1, 1);
        Some(out)
    }

    /// Return complete output frames buffered behind the one returned by
    /// `filter_frame`.
    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.pending.drain(..).collect()
    }

    /// EOF remainder (zero-padded window like `filter_frame()`'s `memset`).
    pub fn drain(&mut self) -> Vec<AVFrame> {
        if self.configured && self.fifo.queued > 0 {
            let n = self.fifo.queued.min(self.hop_size as usize);
            let (samples, pts) = self.fifo.pop(n);
            if let Some(out) = self.process_chunk(&samples, pts) {
                self.pending.push_back(out);
            }
        }
        self.take_pending()
    }
}

impl FilterInstance for ShowFreqsFilter {
    fn name(&self) -> &str {
        "showfreqs"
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
        self.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_input(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != self.channels {
            return Err(EINVAL);
        }
        self.fifo.push(&frame, link);
        let hop = self.hop_size as usize;
        while self.fifo.queued >= hop {
            let (samples, pts) = self.fifo.pop(hop);
            if let Some(out) = self.process_chunk(&samples, pts) {
                self.pending.push_back(out);
            }
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pan_defaults_and_errors() {
        let f = PanFilter::parse("stereo|FL=FL|FR=FR").unwrap();
        assert_eq!(f.nb_output_channels, 2);
        assert_eq!(f.args.as_deref(), Some("stereo|FL=FL|FR=FR"));
        assert!(PanFilter::parse("").is_err());
        assert!(PanFilter::parse("bogus").is_err());
        assert!(PanFilter::parse("stereo|FL=FL|FL=FR").is_err());
        assert!(PanFilter::parse("stereo|FL+FR").is_err());
        assert!(PanFilter::parse("stereo|FL=FL+FR|c0=FL").is_err());
    }

    #[test]
    fn pan_gain_matrix() {
        let f = PanFilter::parse("stereo|FL<FL+0.5*FR|FR=FR").unwrap();
        assert_eq!(f.need_renorm & 1, 1);
        assert_eq!(f.gain[0][0], 1.0);
        assert_eq!(f.gain[0][1], 0.5);
        assert!(!f.pure_gains);
        let p = PanFilter::parse("stereo|FL=FR|FR=FL").unwrap();
        assert!(p.pure_gains);
        assert_eq!(p.gain[0][1], 1.0);
        let n = PanFilter::parse("stereo|c0=c1|c1=c0").unwrap();
        assert!(n.pure_gains);
        assert!(!n.need_renumber);
        let named = PanFilter::parse("stereo|FL=FR|FR=FL").unwrap();
        assert!(named.need_renumber);
    }

    #[test]
    fn anequalizer_defaults_and_ranges() {
        let f = ANEqualizerFilter::parse("").unwrap();
        assert_eq!((f.w, f.h), (1280, 720));
        assert_eq!(f.mag, 60.0);
        assert_eq!(f.fscale, 1);
        assert_eq!(f.colors, ANEQ_COLORS_DEFAULT);
        assert!(!f.draw_curves);
        assert_eq!(f.params, "");
        assert!(ANEqualizerFilter::parse("mgain=-901").is_err());
        assert!(ANEqualizerFilter::parse("mgain=901").is_err());
        assert!(ANEqualizerFilter::parse("fscale=2").is_err());
        assert!(ANEqualizerFilter::parse("curves=2").is_err());
        assert!(ANEqualizerFilter::parse("bogus=1").is_err());
        let g = ANEqualizerFilter::parse("curves=1:size=64x32:mgain=30:fscale=lin:colors=red|blue").unwrap();
        assert!(g.draw_curves);
        assert_eq!((g.w, g.h), (64, 32));
        assert_eq!(g.mag, 30.0);
        assert_eq!(g.fscale, 0);
        assert_eq!(g.colors, "red|blue");
    }

    #[test]
    fn anequalizer_param_scan() {
        let p = ANEqualizerFilter::parse_filter_param("c0 f=440 w=200 g=6 t=1", true).unwrap();
        assert_eq!(p, (0, 440.0, 200.0, 6.0, 1));
        let p2 = ANEqualizerFilter::parse_filter_param("c1 f=1000 w=300 g=-3", true);
        assert!(p2.is_none());
        let p3 = ANEqualizerFilter::parse_filter_param("c1 f=1000 w=300 g=-3", false).unwrap();
        assert_eq!(p3, (1, 1000.0, 300.0, -3.0, 0));
    }

    #[test]
    fn anequalizer_configure_filters() {
        let mut f = ANEqualizerFilter::parse(
            "params=c0 f=440 w=200 g=6 t=0|c1 f=30000 w=300 g=3 t=2|c5 f=1000 w=100 g=1",
        )
        .unwrap();
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_DBLP;
        link.channels = 2;
        link.channel_layout = 3;
        link.sample_rate = 44100;
        f.configure(&link).unwrap();
        assert_eq!(f.filters.len(), 3);
        assert_eq!(f.filters[0].filter_type, ANEQ_BUTTERWORTH);
        assert_eq!(f.filters[1].ignore, 1);
        assert_eq!(f.filters[2].ignore, 1);
        assert_eq!(f.filters[1].filter_type, ANEQ_CHEBYSHEV2);
    }

    #[test]
    fn pan_key_option_and_gain_forms() {
        let f = PanFilter::parse("args=stereo|FL = 0.25*FR + FL|FR=FR").unwrap();
        assert_eq!(f.gain[0][1], 0.25);
        assert_eq!(f.gain[0][0], 1.0);
        assert_eq!(f.gain[1][1], 1.0);
        assert!(!f.pure_gains);
        // default gain 1 and negative sign
        let g = PanFilter::parse("stereo|FL=FL-FR|FR=FR").unwrap();
        assert_eq!(g.gain[0][1], -1.0);
        // '<' renormalizes the row in configure()
        let mut r = PanFilter::parse("stereo|FL<FL+FR|FR=FR").unwrap();
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_FLTP;
        link.channels = 2;
        link.channel_layout = 3;
        link.sample_rate = 44100;
        r.configure(&link).unwrap();
        assert_eq!(r.gain[0][0], 0.5);
        assert_eq!(r.gain[0][1], 0.5);
        // output channel not in layout
        assert!(PanFilter::parse("mono|FR=FL").is_err());
        // syntax errors
        assert!(PanFilter::parse("stereo|FL=FL FR").is_err());
        assert!(PanFilter::parse("stereo|FL=FL|FL=FR").is_err());
        assert!(PanFilter::parse("stereo|FL=FR+FL|FL=FL").is_err());
        // numeric cN parse
        let n = PanFilter::parse("stereo|c0=c1|c1=c0").unwrap();
        assert_eq!(n.gain[0][1], 1.0);
        assert_eq!(n.gain[1][0], 1.0);
    }

    #[test]
    fn pan_summary_format() {
        let mut f = PanFilter::parse("stereo|FL<FL+0.5*FR|FR=FR").unwrap();
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_FLTP;
        link.channels = 2;
        link.channel_layout = 3;
        link.sample_rate = 44100;
        f.configure(&link).unwrap();
        assert_eq!(f.summary.len(), 2);
        assert!(f.summary[0].starts_with("0.667 i0 + 0.333 i1"));
        assert_eq!(f.summary[1], "0 i0 + 1 i1");
        assert!(f.pure_mapping == false);
    }

    #[test]
    fn anequalizer_type_clip_and_errors() {
        let mut f = ANEqualizerFilter::parse("params=c0 f=1000 w=100 g=5 t=99").unwrap();
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_DBLP;
        link.channels = 2;
        link.channel_layout = 3;
        link.sample_rate = 44100;
        f.configure(&link).unwrap();
        assert_eq!(f.filters[0].filter_type, ANEQ_CHEBYSHEV2);
        // malformed params fail at configure time (C config_input), not parse
        let mut badparams = ANEqualizerFilter::parse("params=c0 f=1000 w=100").unwrap();
        assert!(badparams.configure(&link).is_err());
        let mut badparams2 =
            ANEqualizerFilter::parse("params=c0 f=1000 w=100 g=5 t=0|bogus").unwrap();
        assert!(badparams2.configure(&link).is_err());
        let mut bad = ANEqualizerFilter::parse("").unwrap();
        let mut fltp = Link::new(MEDIA_AUDIO);
        fltp.format = AV_SAMPLE_FMT_FLTP;
        fltp.channels = 2;
        fltp.sample_rate = 44100;
        assert!(bad.configure(&fltp).is_err());
        // curves image is RGBA size w*h*4
        let g = ANEqualizerFilter::parse(
            "params=c0 f=440 w=200 g=6:curves=1:size=32x16:colors=red|blue",
        )
        .unwrap();
        let mut c = g;
        c.configure(&link).unwrap();
        let img = c.curves_frame().unwrap();
        assert_eq!((img.width, img.height), (32, 16));
        assert_eq!(img.format, rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA);
        assert_eq!(img.plane(0).len(), 32 * 16 * 4);
        assert!(img.plane(0).iter().any(|&b| b != 0));
        // audio frame with wrong format is rejected
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = 2;
        frame.nb_samples = 4;
        assert!(c.filter_frame(&link, frame).is_err());
    }

    #[test]
    fn afftfilt_defaults_and_ranges() {
        let f = AFFTFiltFilter::parse("").unwrap();
        assert_eq!(f.real_str, "re");
        assert_eq!(f.imag_str, "im");
        assert_eq!(f.fft_size, 4096);
        assert_eq!(f.win_func, WFUNC_HANNING);
        assert_eq!(f.overlap, 0.75f32);
        let g = AFFTFiltFilter::parse(
            "re*0.5:im*0.5:1024:hamming:0.5",
        )
        .unwrap();
        assert_eq!(g.real_str, "re*0.5");
        assert_eq!(g.imag_str, "im*0.5");
        assert_eq!(g.fft_size, 1024);
        assert_eq!(g.win_func, crate::filters48::WFUNC_HAMMING);
        assert_eq!(g.overlap, 0.5f32);
        let h = AFFTFiltFilter::parse(
            "real=re:imag=im:win_size=16:win_func=rect:overlap=0",
        )
        .unwrap();
        assert_eq!((h.fft_size, h.win_func, h.overlap), (16, 0, 0.0f32));
        assert!(AFFTFiltFilter::parse("win_size=15").is_err());
        assert!(AFFTFiltFilter::parse("win_size=131073").is_err());
        assert!(AFFTFiltFilter::parse("win_func=21").is_err());
        assert!(AFFTFiltFilter::parse("overlap=-0.1").is_err());
        assert!(AFFTFiltFilter::parse("overlap=1.1").is_err());
        assert!(AFFTFiltFilter::parse("bogus=1").is_err());
        // invalid expression is reported at configure time
        let mut bad = AFFTFiltFilter::parse("real=(").unwrap();
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_FLTP;
        link.channels = 2;
        link.channel_layout = 3;
        link.sample_rate = 44100;
        assert!(bad.configure(&link).is_err());
        // hop size = window_size * (1 - overlap)
        let mut ok = AFFTFiltFilter::parse("win_size=1024:overlap=0.5").unwrap();
        ok.configure(&link).unwrap();
        assert_eq!(ok.hop_size, 512);
        assert_eq!(ok.window_lut.len(), 1024);
    }

    #[test]
    fn aspectralstats_defaults_and_ranges() {
        let f = ASpectralStatsFilter::parse("").unwrap();
        assert_eq!(f.win_size, 2048);
        assert_eq!(f.win_func, WFUNC_HANNING);
        assert_eq!(f.overlap, 0.5f32);
        assert_eq!(f.measure, MEASURE_ALL);
        let g = ASpectralStatsFilter::parse(
            "win_size=512:win_func=blackman:overlap=0.25:measure=mean+centroid+flatness",
        )
        .unwrap();
        assert_eq!(g.win_size, 512);
        assert_eq!(g.win_func, crate::filters48::WFUNC_BLACKMAN);
        assert_eq!(g.overlap, 0.25f32);
        assert_eq!(
            g.measure,
            MEASURE_MEAN | MEASURE_CENTROID | MEASURE_FLATNESS
        );
        assert_eq!(ASpectralStatsFilter::parse("measure=none").unwrap().measure, 0);
        assert_eq!(
            ASpectralStatsFilter::parse("measure=all").unwrap().measure,
            MEASURE_ALL
        );
        assert_eq!(
            ASpectralStatsFilter::parse("measure=variance+crest")
                .unwrap()
                .measure,
            MEASURE_VARIANCE | MEASURE_CREST
        );
        assert!(ASpectralStatsFilter::parse("win_size=31").is_err());
        assert!(ASpectralStatsFilter::parse("win_size=65537").is_err());
        assert!(ASpectralStatsFilter::parse("win_func=21").is_err());
        assert!(ASpectralStatsFilter::parse("overlap=-0.1").is_err());
        assert!(ASpectralStatsFilter::parse("overlap=1.1").is_err());
        assert!(ASpectralStatsFilter::parse("measure=bogus").is_err());
        assert!(ASpectralStatsFilter::parse("bogus=1").is_err());
        // configure: hop_size = win_size * (1 - overlap), single FLTP format
        let mut ok = ASpectralStatsFilter::parse("win_size=512:overlap=0.5").unwrap();
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_FLTP;
        link.channels = 2;
        link.channel_layout = 3;
        link.sample_rate = 44100;
        ok.configure(&link).unwrap();
        assert_eq!(ok.hop_size, 256);
        let mut bad = ASpectralStatsFilter::parse("").unwrap();
        let mut s16 = Link::new(MEDIA_AUDIO);
        s16.format = AV_SAMPLE_FMT_S16;
        s16.channels = 2;
        s16.sample_rate = 44100;
        assert!(bad.configure(&s16).is_err());
    }

    #[test]
    fn showfreqs_defaults_and_ranges() {
        let f = ShowFreqsFilter::parse("").unwrap();
        assert_eq!((f.w, f.h), (1024, 512));
        assert_eq!(f.frame_rate, AVRational::new(25, 1));
        assert_eq!(f.mode, SF_MODE_BAR);
        assert_eq!(f.ascale, SF_ASCALE_LOG);
        assert_eq!(f.fscale, SF_FSCALE_LINEAR);
        assert_eq!(f.win_size, 2048);
        assert_eq!(f.win_func, WFUNC_HANNING);
        assert_eq!(f.overlap, 1.0f32);
        assert_eq!(f.averaging, 1);
        assert_eq!(f.colors, SHOWFREQS_COLORS_DEFAULT);
        assert_eq!(f.cmode, SF_CMODE_COMBINED);
        assert_eq!(f.minamp, 1e-6f32);
        assert_eq!(f.data_mode, SF_DATA_MAGNITUDE);
        assert_eq!(f.channels_str, "all");

        let g = ShowFreqsFilter::parse(
            "48x24:30000/1001:line:sqrt:rlog:1024:blackman:0.5:4:red|green:separate:1e-7:phase:FL+FR",
        )
        .unwrap();
        assert_eq!((g.w, g.h), (48, 24));
        assert_eq!(g.frame_rate, AVRational::new(30000, 1001));
        assert_eq!(g.mode, SF_MODE_LINE);
        assert_eq!(g.ascale, SF_ASCALE_SQRT);
        assert_eq!(g.fscale, SF_FSCALE_RLOG);
        assert_eq!(g.win_size, 1024);
        assert_eq!(g.win_func, crate::filters48::WFUNC_BLACKMAN);
        assert_eq!(g.overlap, 0.5f32);
        assert_eq!(g.averaging, 4);
        assert_eq!(g.colors, "red|green");
        assert_eq!(g.cmode, SF_CMODE_SEPARATE);
        assert_eq!(g.minamp, 1e-7f32);
        assert_eq!(g.data_mode, SF_DATA_PHASE);
        assert_eq!(g.channels_str, "FL+FR");
        assert_eq!(
            ShowFreqsFilter::parse("mode=dot:ascale=lin:fscale=log:data=delay")
                .unwrap()
                .mode,
            SF_MODE_DOT
        );
        assert_eq!(
            ShowFreqsFilter::parse("mode=0:ascale=lin:fscale=log:data=delay")
                .unwrap()
                .data_mode,
            SF_DATA_DELAY
        );
        assert_eq!(
            ShowFreqsFilter::parse("cmode=combined").unwrap().cmode,
            SF_CMODE_COMBINED
        );
        // aliases
        let a = ShowFreqsFilter::parse("s=32x16:r=10").unwrap();
        assert_eq!((a.w, a.h), (32, 16));
        assert_eq!(a.frame_rate, AVRational::new(10, 1));
        // range errors
        assert!(ShowFreqsFilter::parse("mode=3").is_err());
        assert!(ShowFreqsFilter::parse("ascale=4").is_err());
        assert!(ShowFreqsFilter::parse("fscale=3").is_err());
        assert!(ShowFreqsFilter::parse("win_size=15").is_err());
        assert!(ShowFreqsFilter::parse("win_size=65537").is_err());
        assert!(ShowFreqsFilter::parse("win_func=21").is_err());
        assert!(ShowFreqsFilter::parse("overlap=-0.1").is_err());
        assert!(ShowFreqsFilter::parse("overlap=1.1").is_err());
        assert!(ShowFreqsFilter::parse("averaging=-1").is_err());
        assert!(ShowFreqsFilter::parse("cmode=2").is_err());
        assert!(ShowFreqsFilter::parse("minamp=0").is_err());
        assert!(ShowFreqsFilter::parse("minamp=1e-5").is_err());
        assert!(ShowFreqsFilter::parse("data=3").is_err());
        assert!(ShowFreqsFilter::parse("s=0x0").is_err());
        assert!(ShowFreqsFilter::parse("r=0").is_err());
        assert!(ShowFreqsFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn showfreqs_configure() {
        let mut f = ShowFreqsFilter::parse("s=32x16").unwrap();
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_FLTP;
        link.channels = 2;
        link.channel_layout = 3;
        link.sample_rate = 44100;
        link.time_base = AVRational::new(1, 44100);
        f.configure(&link).unwrap();
        assert_eq!(f.channels, 2);
        assert_eq!(f.nb_freq, 1024);
        // hann default overlap 0.5 -> hop 1024
        assert_eq!(f.hop_size, 1024);
        assert_eq!(f.nb_draw_channels, 2);
        assert!(!f.bypass[0] && !f.bypass[1]);
        // overlap=0 -> hop == win_size; channels=FL leaves FR bypassed
        let mut g = ShowFreqsFilter::parse("s=32x16:win_size=512:overlap=0:channels=FL").unwrap();
        g.configure(&link).unwrap();
        assert_eq!(g.hop_size, 512);
        assert!(!g.bypass[0]);
        assert!(g.bypass[1]);
        assert_eq!(g.nb_draw_channels, 1);
        // wrong input format rejected
        let mut bad = ShowFreqsFilter::parse("s=32x16").unwrap();
        let mut s16 = Link::new(MEDIA_AUDIO);
        s16.format = AV_SAMPLE_FMT_S16;
        s16.channels = 2;
        s16.sample_rate = 44100;
        assert!(bad.configure(&s16).is_err());
    }

    #[test]
    fn min_max_boundaries_configure() {
        let mut audio = Link::new(MEDIA_AUDIO);
        audio.format = AV_SAMPLE_FMT_FLTP;
        audio.channels = 2;
        audio.channel_layout = 3;
        audio.sample_rate = 44100;
        audio.time_base = AVRational::new(1, 44100);

        // afftfilt min win_size 16, large size and overlap bounds
        let mut a = AFFTFiltFilter::parse("win_size=16:overlap=0").unwrap();
        a.configure(&audio).unwrap();
        assert_eq!(a.hop_size, 16);
        let mut a2 = AFFTFiltFilter::parse("win_size=131072:overlap=0.999").unwrap();
        a2.configure(&audio).unwrap();
        assert!(a2.hop_size >= 1);
        let mut a3 = AFFTFiltFilter::parse("win_size=1024:win_func=tukey:overlap=1").unwrap();
        a3.configure(&audio).unwrap();
        assert_eq!(a3.win_func, crate::filters48::WFUNC_TUKEY);

        // aspectralstats min win_size 32 and max 65536
        let mut s = ASpectralStatsFilter::parse("win_size=32:overlap=0").unwrap();
        s.configure(&audio).unwrap();
        assert_eq!(s.hop_size, 32);
        let mut s2 = ASpectralStatsFilter::parse("win_size=65536").unwrap();
        s2.configure(&audio).unwrap();
        assert_eq!(s2.hop_size, 32768);
        // overlap=1 uses the window default overlap (rect -> 0)
        let mut s3 = ASpectralStatsFilter::parse("win_size=64:win_func=rect:overlap=1").unwrap();
        s3.configure(&audio).unwrap();
        assert_eq!(s3.hop_size, 64);

        // showfreqs min/max win_size and overlap=1 with rect (default overlap 0)
        let mut v = ShowFreqsFilter::parse("s=16x8:win_size=16:win_func=rect").unwrap();
        v.configure(&audio).unwrap();
        assert_eq!(v.hop_size, 16);
        let mut v2 = ShowFreqsFilter::parse("s=16x8:win_size=65536:overlap=0.999").unwrap();
        v2.configure(&audio).unwrap();
        assert!(v2.hop_size >= 1);
    }

    #[test]
    fn fft_wrapper_matches_filters48() {
        let n = 64usize;
        let input: Vec<Cpx> = (0..n)
            .map(|i| Cpx {
                re: ((i * 37) % 100) as f32 - 50.0,
                im: ((i * 11) % 41) as f32 - 20.0,
            })
            .collect();
        for inv in [false, true] {
            let mut a = Fft::new(n, inv).unwrap();
            let mut da = vec![Cpx::default(); n];
            a.run(&input, &mut da);
            let b = crate::filters48::FftCtx::new(n, inv);
            let mut db = vec![Cpx::default(); n];
            b.run(&input, &mut db);
            assert_eq!(da, db, "inv={inv}");
        }
    }
}
