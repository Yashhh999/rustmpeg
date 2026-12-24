//! Filter batch 66: adeclick/adeclip, aphasemeter, showspectrum and
//! showspectrumpic.
//!
//! Clean-room ports of `libavfilter/af_adeclick.c` (`CONFIG_ADECLICK_FILTER`
//! and `CONFIG_ADECLIP_FILTER`), `libavfilter/avf_aphasemeter.c`
//! (`CONFIG_APHASEMETER_FILTER`) and `libavfilter/avf_showspectrum.c`
//! (`CONFIG_SHOWSPECTRUM_FILTER` and `CONFIG_SHOWSPECTRUMPIC_FILTER`) against
//! FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: `af_adeclick.c`,
//! `avf_aphasemeter.c` and `avf_showspectrum.c` are PENDING for `libavfilter`
//! and no entry is IN_PROGRESS (the locks directory is empty). Every filter
//! name was also checked against every module already present in this crate
//! (the PROGRESS list is stale for several entries) and none of the five is
//! implemented elsewhere. The system ffmpeg 9.1 on PATH exposes `adeclick`,
//! `adeclip`, `aphasemeter`, `showspectrum` and `showspectrumpic`. All five
//! are deterministic scalar C once `-cpuflags 0` disables SIMD and
//! `-filter_threads 1` forces a single job; none needs a GPU, an external
//! library, a neural-network backend or a codec. Every source was confirmed
//! at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: the `vsrc_*` generators and
//! the other source/sink filters (this crate's graph is input -> output),
//! `aap`/`anlms`/`afir`/`arls`/`asdr`/`amerge`/`amix`/`amultiply`/`join`/
//! `axcorrelate`/`sidechaincompress` (multiple inputs), `acrossover`/
//! `channelsplit` (multiple outputs), `vibrato`/`flanger`/`chorus`/
//! `asoftclip`/`asupercut` (uninitialized C heap state, per earlier batch
//! notes), `adecorrelate` (default `seed=-1` draws from
//! `av_get_random_seed()`), `dynaudnorm` (`erf()` last-bit differences),
//! `apsyclip` (float FFT engine, rejected in filters58/62/65),
//! `uspp`/`mcdeint` (Snow codec-backed), `drawvg` (needs cairo), `iccdetect`/
//! `iccgen` (needs lcms2), `zscale`/`lensfun`/`libopencv`/`libplacebo`/
//! `libvmaf`/`opencolorio`/`subtitles`/`vidstab*`/`frei0r` (external
//! libraries), `arnndn`/`asr`/`sr`/`derain`/`nnedi`/`dnn_*` (neural), the
//! `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`/`*_qsv`/`*_d3d12` wrappers
//! (GPU), and the multi-output/control filters `segment`/`asegment`/
//! `streamselect`/`astreamselect`/`sendcmd`/`asendcmd`/`zmq`/`azmq`.
//! `af_headphone` has dynamic inputs; `f_ebur128`/`f_graphmonitor` are
//! multi-output/metadata framework filters left for a dedicated batch.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `adeclick`:
//!   - `window`/`w` (double, default 55, range 10..100).
//!   - `overlap`/`o` (double, default 75, range 50..95).
//!   - `arorder`/`a` (double, default 2, range 0..25).
//!   - `threshold`/`t` (double, default 2, range 1..100).
//!   - `burst`/`b` (double, default 2, range 0..10).
//!   - `method`/`m` (int, default `add`=0, range 0..1, unit `m`):
//!     `add`/`a`=0, `save`/`s`=1.
//!   - Positional: `window overlap arorder threshold burst method`.
//! * `adeclip`:
//!   - `window`/`w` (double, default 55, range 10..100).
//!   - `overlap`/`o` (double, default 75, range 50..95).
//!   - `arorder`/`a` (double, default 8, range 0..25).
//!   - `threshold`/`t` (double, default 10, range 1..100).
//!   - `hsize`/`n` (int, default 1000, range 100..9999).
//!   - `method`/`m` (int, default `add`=0, range 0..1, unit `m`):
//!     `add`/`a`=0, `save`/`s`=1.
//!   - Positional: `window overlap arorder threshold hsize method`.
//! * `aphasemeter`:
//!   - `rate`/`r` (video rate, default 25).
//!   - `size`/`s` (image size, default `800x400`).
//!   - `rc`/`gc`/`bc` (int, default 2/7/1, range 0..255).
//!   - `mpc` (string, default `none`; any other value is parsed with
//!     `av_parse_color` and a parse failure is `EINVAL`).
//!   - `video` (bool, default 1, range 0..1).
//!   - `phasing` (bool, default 0, range 0..1).
//!   - `tolerance`/`t` (float, default 0, range 0..1).
//!   - `angle`/`a` (float, default 170, range 90..180).
//!   - `duration`/`d` (duration, default 2000000 us, range 0..24h).
//!   - Positional: `rate size rc gc bc mpc video phasing tolerance angle
//!     duration`.
//! * `showspectrum`:
//!   - `size`/`s` (image size, default `640x512`).
//!   - `slide` (int, default `replace`=0, range 0..4): `replace`,
//!     `scroll`, `fullframe`, `rscroll`, `lreplace`.
//!   - `mode` (int, default `combined`=0, range 0..1): `combined`,
//!     `separate`.
//!   - `color` (int, default `channel`=0, range 0..14): `channel`,
//!     `intensity`, `rainbow`, `moreland`, `nebulae`, `fire`, `fiery`,
//!     `fruit`, `cool`, `magma`, `green`, `viridis`, `plasma`, `cividis`,
//!     `terrain`.
//!   - `scale` (int, default `sqrt`=1, range 0..5): `lin`, `sqrt`, `cbrt`,
//!     `log`, `4thrt`, `5thrt`.
//!   - `fscale` (int, default `lin`=0, range 0..1): `lin`, `log`.
//!   - `saturation` (float, default 1, range -10..10).
//!   - `win_func` (int, default `hann`=1, range 0..20, unit `window`).
//!   - `orientation` (int, default `vertical`=0, range 0..1): `vertical`,
//!     `horizontal`.
//!   - `overlap` (float, default 0, range 0..1).
//!   - `gain` (float, default 1, range 0..128).
//!   - `data` (int, default `magnitude`=0, range 0..2): `magnitude`,
//!     `phase`, `uphase`.
//!   - `rotation` (float, default 0, range -1..1).
//!   - `start` (int, default 0, range 0..INT32_MAX).
//!   - `stop` (int, default 0, range 0..INT32_MAX).
//!   - `fps` (string, default `auto`).
//!   - `legend` (bool, default 0, range 0..1).
//!   - `drange` (float, default 120, range 10..200).
//!   - `limit` (float, default 0, range -100..100).
//!   - `opacity` (float, default 1, range 0..10).
//!   - Positional: `size slide mode color scale fscale saturation win_func
//!     orientation overlap gain data rotation start stop fps legend drange
//!     limit opacity`.
//! * `showspectrumpic`:
//!   - `size`/`s` (image size, default `4096x2048`).
//!   - `mode` (int, default `combined`=0, range 0..1).
//!   - `color` (int, default `intensity`=1, range 0..14).
//!   - `scale` (int, default `log`=3, range 0..5).
//!   - `fscale` (int, default `lin`=0, range 0..1).
//!   - `saturation` (float, default 1, range -10..10).
//!   - `win_func` (int, default `hann`=1, range 0..20, unit `window`).
//!   - `orientation` (int, default `vertical`=0, range 0..1).
//!   - `gain` (float, default 1, range 0..128).
//!   - `legend` (bool, default 1, range 0..1).
//!   - `rotation` (float, default 0, range -1..1).
//!   - `start` (int, default 0, range 0..INT32_MAX).
//!   - `stop` (int, default 0, range 0..INT32_MAX).
//!   - `drange` (float, default 120, range 10..200).
//!   - `limit` (float, default 0, range -100..100).
//!   - `opacity` (float, default 1, range 0..10).
//!   - Positional: `size mode color scale fscale saturation win_func
//!     orientation gain legend rotation start stop drange limit opacity`.
//!
//! Options are parsed with the release/9.1 `libavutil/opt.c` semantics used
//! across this crate (numeric options are range-checked as doubles before
//! narrowing/rounding; unit constants are matched before the numeric form;
//! `AV_OPT_TYPE_BOOL` through `set_string_bool`; `AV_OPT_TYPE_DURATION`
//! through `av_parse_time(..., duration=1)`).
//!
//! # Accepted formats
//!
//! * `adeclick`/`adeclip`: input and output `AV_SAMPLE_FMT_DBLP` only
//!   (`FILTER_SINGLE_SAMPLEFMT(AV_SAMPLE_FMT_DBLP)`), any channel count.
//! * `aphasemeter`: input and audio output `AV_SAMPLE_FMT_FLT` (packed),
//!   stereo layout only (the C query list is `AV_CHANNEL_LAYOUT_STEREO`); the
//!   optional `out1` video output is `AV_PIX_FMT_RGBA`.
//! * `showspectrum`/`showspectrumpic`: input `AV_SAMPLE_FMT_FLTP`, any
//!   channel count/layout; output `AV_PIX_FMT_YUV444P`, `AV_PIX_FMT_YUVJ444P`
//!   or `AV_PIX_FMT_YUVA444P` (RGBA-like tight 8-bit planes).
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aformat`/`aresample`, which is the CLI's job in this crate
//! too).
//!
//! # Port notes / limits
//!
//! * Runtime `process_command` updates, slice threading and timeline
//!   `ctx->is_disabled` handling are not modelled by this crate's filter API:
//!   options apply at configure time.
//! * The audio/video data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//! * `adeclick`/`adeclip` share one port ([`AudioDeclickFilter`]) selected by
//!   `is_declip`, exactly like the C file defines two filters over one
//!   implementation. The final stats line (`Detected ...`) is exposed through
//!   [`AudioDeclickFilter::stats_line`] instead of `av_log`; it is identical
//!   character for character (including `%g` formatting). The partial-window
//!   peek at EOF reproduces C's `av_audio_fifo_peek` behaviour (it copies only
//!   the available samples and leaves the tail of the reused `s->in` window
//!   untouched).
//! * `aphasemeter`'s primary [`FilterInstance`] output is upstream `out0`
//!   (the audio passthrough); when `video` is enabled, the `out1` video frames
//!   are returned by [`APhaseMeterFilter::take_video`]. The `lavfi.aphasemeter.*`
//!   metadata keys are written into the returned audio frame's metadata
//!   dictionary, and `av_log` messages are exposed through
//!   [`APhaseMeterFilter::logs`].
//! * `showspectrum` emits at most one output frame per processed hop; extra
//!   output frames triggered by a large input frame are queued and returned by
//!   [`ShowSpectrumFilter::take_pending`]. `drain()` models EOF
//!   (`ff_inlink_consume_samples` partial chunk, FULLFRAME flush).
//!   `showspectrumpic` accumulates frames and produces its single picture on
//!   [`ShowSpectrumFilter::drain`].
//! * `showspectrum`/`showspectrumpic` release/9.1 vertical `legend` drawing
//!   writes past the bottom of the Y plane from `drawtext(..., "FREQUENCY
//!   (Hz)", 1)`; with the usual contiguous plane allocation this corrupts
//!   the U plane and makes the C output depend on heap layout (two repeated
//!   system-ffmpeg runs can differ in the U plane, and the vertical legend
//!   frame is therefore not oracle-stable). The port clamps every drawing
//!   access to the target plane (in-bounds pixels are unchanged); the legend
//!   oracle runs use `orientation=horizontal`, where release/9.1 is
//!   deterministic.
//! * `showspectrum` `stop` zoom sizing uses `av_cpu_max_align()` exactly like
//!   C (`buf_size = FFALIGN(win_size << 1, align)`); the oracle runs pass
//!   `-cpuflags 0` (align 8) and the Rust test harness forces the same CPU
//!   flags.
//! * `showspectrum` processes the EOF partial chunk before `s->eof` becomes
//!   true (C's `acknowledge_status` happens after `consume_samples`), so a
//!   partial last chunk does not force an extra throttled frame; this is
//!   reproduced in [`ShowSpectrumFilter::drain`].
//! * `adeclick`/`adeclip`: C's `filter_channel()` shifts `s->is` before
//!   `filter_frame()` counts `detected_errors`, and `method=save` primes only
//!   the audio FIFO (not the enabled FIFO) with `overlap_skip` zeros; both are
//!   reproduced.
//! * `showspectrum`'s `uphase` unwrap reads `x[FFMIN(i + 1, N)]`; upstream
//!   reads one element past the allocated `phases` array at `i == N - 1`.
//!   The port treats that out-of-range slot as zero (the calloc'ed neighbour
//!   in practice) and documents this as the one deviation.
//! * `showspectrum`'s `legend` code draws through the bundled
//!   `avpriv_cga_font_get()` table; alpha-plane writes are bounds-checked
//!   (the C writes through raw pointers).
//!
//! # Skipped template paths
//!
//! * `af_adeclick.c`: scalar C, no `*_template.c` and no per-architecture DSP
//!   file. Its window LUT uses `AV_TX_DOUBLE_RDFT`; the port calls
//!   [`rustmpeg_util::tx::av_tx_init`] with `TxKind::Rdft`.
//! * `avf_aphasemeter.c`: scalar C, no `*_template.c` and no per-architecture
//!   DSP file.
//! * `avf_showspectrum.c`: scalar C, no `*_template.c` and no per-architecture
//!   DSP file. Its FFTs call `AV_TX_FLOAT_FFT`; the port calls
//!   [`rustmpeg_util::tx::av_tx_init`] with `TxKind::Fft`.
//! * All five: `query_formats` negotiation (advertised as pad lists), the
//!   `activate`/`request_frame` scheduling, `process_command` plumbing and
//!   `AVFILTER_FLAG_SLICE_THREADS` execution (single-job output is identical).
//! * `showspectrum`/`showspectrumpic`: the `fps` auto-rate bookkeeping only
//!   affects pts/timebase, not raw pixels; the parsed frame rate and
//!   `auto_frame_rate` are still stored.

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
    clippy::if_same_then_else
)]

use crate::filters48::{generate_window_func, Cpx, WFUNC_HANNING, WINDOW_NAMES};
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::opt::{av_dict_set, format_f, format_g};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::tx::{av_tx_init, TxHandle, TxKind};
use rustmpeg_util::{
    av_clip, av_clip_uint8, av_parse_color, av_parse_time, av_parse_video_rate,
    av_parse_video_size, av_rescale, av_rescale_q, avpriv_cga_font_get, ff_clz, AVBuffer,
    AVChannelLayout, AVFrame, AVRational, AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC,
};
use std::collections::VecDeque;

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

/// `AV_OPT_TYPE_DURATION`: parse with `av_parse_time(duration=1)` and
/// range-check the result in microseconds.
fn parse_duration_opt(s: &str, min: i64, max: i64) -> Result<i64, i32> {
    let mut v = 0i64;
    if av_parse_time(&mut v, &strip_quotes(s), true) < 0 {
        return Err(EINVAL);
    }
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

fn av_match_name(name: &str, names: &str) -> bool {
    names.split(',').any(|n| n.eq_ignore_ascii_case(name))
}

/// `AV_OPT_TYPE_BOOL` via `opt.c:set_string_bool` (release/9.1).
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

// ------------------------------------------------------------- C helpers

fn av_clipf(a: f32, min: f32, max: f32) -> f32 {
    if a > max {
        max
    } else if a < min {
        min
    } else {
        a
    }
}

/// `lrintf()` under the default (nearest-even) rounding mode.
fn lrintf(v: f32) -> i32 {
    v.round_ties_even() as i32
}

fn av_inv_q(q: AVRational) -> AVRational {
    AVRational {
        num: q.den,
        den: q.num,
    }
}

fn av_make_q(num: i32, den: i32) -> AVRational {
    AVRational { num, den }
}

fn av_q2d(q: AVRational) -> f64 {
    f64::from(q.num) / f64::from(q.den)
}

fn ffmax_i(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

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

/// Build an FLTP frame from per-channel sample vectors.
/// Build a DBLP frame from per-channel sample vectors.
fn dblp_frame_from_samples(
    samples: &[Vec<f64>],
    layout: &AVChannelLayout,
    sample_rate: i32,
    time_base: AVRational,
    pts: i64,
) -> AVFrame {
    let channels = samples.len();
    let ns = samples.first().map_or(0, Vec::len);
    let mut out = AVFrame::new();
    out.format = AV_SAMPLE_FMT_DBLP;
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
    out.nb_samples = ns as i32;
    for c in 0..channels {
        let mut buf = Vec::with_capacity(ns * 8);
        for &v in &samples[c] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        out.linesize[c] = buf.len() as i32;
        out.buf[c] = Some(AVBuffer::from_bytes(&buf));
    }
    out
}

/// Build a packed FLT frame from interleaved little-endian bytes.
fn flt_frame_from_bytes(
    bytes: &[u8],
    nb_samples: usize,
    layout: &AVChannelLayout,
    sample_rate: i32,
    time_base: AVRational,
    pts: i64,
) -> AVFrame {
    let mut out = AVFrame::new();
    out.format = AV_SAMPLE_FMT_FLT;
    out.channels = 2;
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
    let buf = bytes.to_vec();
    out.linesize[0] = buf.len() as i32;
    out.buf[0] = Some(AVBuffer::from_bytes(&buf));
    out
}

/// FLTP sample FIFO with timestamps (`ff_inlink_consume_samples` model).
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

    /// Push a packed stereo FLT frame (`AV_SAMPLE_FMT_FLT`), used by
    /// `aphasemeter` (its input is packed stereo, not FLTP).
    fn push_packed_stereo(&mut self, frame: &AVFrame, link: &Link) {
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
        let p = frame.plane(0);
        for i in 0..ns {
            self.data[0].push_back(read_f32(p, i * 2));
            self.data[1].push_back(read_f32(p, i * 2 + 1));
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

/// `AV_TX_FLOAT_FFT` wrapper over the crate's `libavutil/tx` port (complex
/// pairs in interleaved float layout, `sizeof(AVComplexFloat)` stride = 8).
struct Fft32 {
    handle: TxHandle<f32>,
    len: usize,
}

impl Fft32 {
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
        self.handle.run(&mut d, &s, 8);
        for i in 0..n {
            dst[i] = Cpx {
                re: d[2 * i],
                im: d[2 * i + 1],
            };
        }
    }
}

// ================================================================ adeclick
//
// libavfilter/af_adeclick.c

pub const ADECLICK_ORDER_DEFAULT: f64 = 2.0;
pub const ADECLIP_ORDER_DEFAULT: f64 = 8.0;
pub const ADECLIP_THRESHOLD_DEFAULT: f64 = 10.0;
pub const ADECLICK_WINDOW_DEFAULT: f64 = 55.0;
pub const ADECLICK_OVERLAP_DEFAULT: f64 = 75.0;
pub const ADECLICK_THRESHOLD_DEFAULT: f64 = 2.0;
pub const ADECLICK_BURST_DEFAULT: f64 = 2.0;
pub const ADECLIP_HSIZE_DEFAULT: i32 = 1000;

#[derive(Clone, Default)]
struct DeclickChannel {
    detection: Vec<f64>,
    auxiliary: Vec<f64>,
    acoefficients: Vec<f64>,
    acorrelation: Vec<f64>,
    tmp: Vec<f64>,
    interpolated: Vec<f64>,
    click: Vec<u8>,
    index: Vec<i32>,
    histogram: Vec<u32>,
    y: Vec<f64>,
}

/// `af_adeclick.c` - remove impulsive noise from input audio. The same port
/// implements both `adeclick` and `adeclip` (selected by `is_declip`).
pub struct AudioDeclickFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub is_declip: bool,

    // options
    pub w: f64,
    pub overlap: f64,
    pub ar: f64,
    pub threshold: f64,
    pub burst: f64,
    pub method: i32,
    pub nb_hbins: i32,

    // derived configuration
    ar_order: i32,
    nb_burst_samples: i32,
    window_size: i32,
    hop_size: i32,
    overlap_skip: i32,

    chan: Vec<DeclickChannel>,
    window_func_lut: Vec<f64>,
    fifo: Vec<VecDeque<f64>>,
    queued: usize,
    enabled_fifo: VecDeque<f64>,
    enabled_frame: Vec<f64>,
    in_frame: Vec<Vec<f64>>,
    out_frame: Vec<Vec<f64>>,
    buffer: Vec<Vec<f64>>,
    is_frame: Vec<Vec<f64>>,

    pub detected_errors: u64,
    pub nb_samples: u64,
    samples_left: i32,
    eof: bool,
    pending: VecDeque<AVFrame>,
    channels: usize,
    layout: AVChannelLayout,
    sample_rate: i32,
    in_time_base: AVRational,
    pts: i64,
    configured: bool,
}

impl AudioDeclickFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_with(args, false)
    }

    pub fn parse_declip(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_with(args, true)
    }

    fn parse_with(args: &str, is_declip: bool) -> Result<Box<Self>, i32> {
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
            is_declip,
            w: ADECLICK_WINDOW_DEFAULT,
            overlap: ADECLICK_OVERLAP_DEFAULT,
            ar: if is_declip {
                ADECLIP_ORDER_DEFAULT
            } else {
                ADECLICK_ORDER_DEFAULT
            },
            threshold: if is_declip {
                ADECLIP_THRESHOLD_DEFAULT
            } else {
                ADECLICK_THRESHOLD_DEFAULT
            },
            burst: ADECLICK_BURST_DEFAULT,
            method: 0,
            nb_hbins: ADECLIP_HSIZE_DEFAULT,
            ar_order: 0,
            nb_burst_samples: 0,
            window_size: 0,
            hop_size: 0,
            overlap_skip: 0,
            chan: Vec::new(),
            window_func_lut: Vec::new(),
            fifo: Vec::new(),
            queued: 0,
            enabled_fifo: VecDeque::new(),
            enabled_frame: Vec::new(),
            in_frame: Vec::new(),
            out_frame: Vec::new(),
            buffer: Vec::new(),
            is_frame: Vec::new(),
            detected_errors: 0,
            nb_samples: 0,
            samples_left: 0,
            eof: false,
            pending: VecDeque::new(),
            channels: 0,
            layout: AVChannelLayout::default(),
            sample_rate: 0,
            in_time_base: AVRational::new(0, 1),
            pts: i64::MIN,
            configured: false,
        });
        let positional: Vec<&str> = if is_declip {
            vec![
                "window", "overlap", "arorder", "threshold", "hsize", "method",
            ]
        } else {
            vec![
                "window", "overlap", "arorder", "threshold", "burst", "method",
            ]
        };
        let method_names: &[(&str, i64)] = &[
            ("add", 0),
            ("a", 0),
            ("save", 1),
            ("s", 1),
        ];
        walk_opts(args, &positional, |key, val| match key {
            "window" | "w" => {
                s.w = parse_double_opt(val, 10.0, 100.0)?;
                Ok(())
            }
            "overlap" | "o" => {
                s.overlap = parse_double_opt(val, 50.0, 95.0)?;
                Ok(())
            }
            "arorder" | "a" => {
                s.ar = parse_double_opt(val, 0.0, 25.0)?;
                Ok(())
            }
            "threshold" | "t" => {
                s.threshold = parse_double_opt(val, 1.0, 100.0)?;
                Ok(())
            }
            "burst" | "b" if !is_declip => {
                s.burst = parse_double_opt(val, 0.0, 10.0)?;
                Ok(())
            }
            "hsize" | "n" if is_declip => {
                s.nb_hbins = parse_int_opt(val, 100.0, 9999.0)? as i32;
                Ok(())
            }
            "method" | "m" => {
                s.method = parse_int_named(val, method_names, 0.0, 1.0)? as i32;
                Ok(())
            }
            _ => Err(EINVAL),
        })?;
        Ok(s)
    }

    /// The exact `uninit()` av_log line (without the `[Parsed_...]` prefix).
    pub fn stats_line(&self) -> Option<String> {
        if self.nb_samples == 0 {
            return None;
        }
        let pct = 100.0 * self.detected_errors as f64 / self.nb_samples as f64;
        Some(format!(
            "Detected {} in {} of {} samples ({}%).",
            if self.is_declip { "clips" } else { "clicks" },
            self.detected_errors,
            self.nb_samples,
            format_g(pct)
        ))
    }

    fn autocorrelation(input: &[f64], order: usize, size: usize, output: &mut [f64], scale: f64) {
        for i in 0..=order {
            let mut value = 0.0;
            let mut j = i;
            while j < size {
                value += input[j] * input[j - i];
                j += 1;
            }
            output[i] = value * scale;
        }
    }

    fn autoregression(
        samples: &[f64],
        ar_order: usize,
        nb_samples: usize,
        k: &mut [f64],
        r: &mut [f64],
        a: &mut [f64],
    ) -> f64 {
        for v in a.iter_mut() {
            *v = 0.0;
        }
        Self::autocorrelation(samples, ar_order, nb_samples, r, 1.0 / nb_samples as f64);

        let k0 = -r[1] / r[0];
        a[0] = k0;
        k[0] = k0;
        let mut alpha = r[0] * (1.0 - k[0] * k[0]);
        for i in 1..ar_order {
            let mut epsilon = 0.0;
            for j in 0..i {
                epsilon += a[j] * r[i - j];
            }
            epsilon += r[i + 1];

            k[i] = -epsilon / alpha;
            alpha *= 1.0 - k[i] * k[i];
            let ki = k[i];
            for j in (0..i).rev() {
                k[j] = a[j] + ki * a[i - j - 1];
            }
            for j in 0..=i {
                a[j] = k[j];
            }
        }

        k[0] = 1.0;
        for i in 1..=ar_order {
            k[i] = a[i - 1];
        }
        alpha.sqrt()
    }

    fn isfinite_array(samples: &[f64], nb_samples: usize) -> bool {
        for i in 0..nb_samples {
            if !samples[i].is_finite() {
                return false;
            }
        }
        true
    }

    fn find_index(index: &[i32], value: i32, size: usize) -> bool {
        // Literal port of af_adeclick.c:find_index(), including the upstream
        // inverted convention (returns 1 when the value is NOT present).
        if size == 0
            || value < index[0]
            || value > index[size - 1]
        {
            return true;
        }
        let mut start = 0i32;
        let mut end = size as i32 - 1;
        while start <= end {
            let i = (end + start) / 2;
            let idx = index[i as usize];
            if idx == value {
                return false;
            }
            if value < idx {
                end = i - 1;
            }
            if value > idx {
                start = i + 1;
            }
        }
        true
    }

    fn factorization(matrix: &mut [f64], n: usize) -> i32 {
        for i in 0..n {
            let in_ = i * n;
            let mut value = matrix[in_ + i];
            for j in 0..i {
                value -= matrix[j * n + j] * matrix[in_ + j] * matrix[in_ + j];
            }
            if value == 0.0 {
                return -1;
            }
            matrix[in_ + i] = value;
            for j in i + 1..n {
                let jn = j * n;
                let mut x = matrix[jn + i];
                for k in 0..i {
                    x -= matrix[k * n + k] * matrix[in_ + k] * matrix[jn + k];
                }
                matrix[jn + i] = x / matrix[in_ + i];
            }
        }
        0
    }

    fn do_interpolation(
        y: &mut Vec<f64>,
        matrix: &mut [f64],
        vector: &[f64],
        n: usize,
        out: &mut [f64],
    ) -> Result<(), i32> {
        if Self::factorization(matrix, n) < 0 {
            return Err(EINVAL);
        }
        y.resize(n, 0.0);
        for i in 0..n {
            let in_ = i * n;
            let mut value = vector[i];
            for j in 0..i {
                value -= matrix[in_ + j] * y[j];
            }
            y[i] = value;
        }
        for i in (0..n).rev() {
            out[i] = y[i] / matrix[i * n + i];
            for j in i + 1..n {
                out[i] -= matrix[j * n + i] * out[j];
            }
        }
        Ok(())
    }

    fn detect_clips(
        threshold: f64,
        nb_hbins: i32,
        window_size: usize,
        ar_order: usize,
        c: &mut DeclickChannel,
        src: &[f64],
        dst: &mut [f64],
    ) -> usize {
        let mut max_amplitude = 0.0f64;

        c.histogram.clear();
        c.histogram.resize(nb_hbins as usize, 0);
        for i in 0..window_size {
            // C: const unsigned index = fmin(fabs(src[i]), 1) * (s->nb_hbins - 1);
            // fmin is double; the conversion to unsigned truncates.
            let index =
                (src[i].abs().min(1.0) * f64::from(nb_hbins - 1)) as usize;
            c.histogram[index] += 1;
            dst[i] = src[i];
            c.click[i] = 0;
        }

        let mut i = nb_hbins - 1;
        while i > 1 {
            if c.histogram[i as usize] != 0 {
                let denom = ffmax_i(c.histogram[(i - 1) as usize] as i32, 1) as f64;
                if c.histogram[i as usize] as f64 / denom > threshold {
                    max_amplitude = i as f64 / nb_hbins as f64;
                }
                break;
            }
            i -= 1;
        }

        if max_amplitude > 0.0 {
            for i in 0..window_size {
                c.click[i] = u8::from(src[i].abs() >= max_amplitude);
            }
        }
        for i in 0..ar_order {
            c.click[i] = 0;
            let j = window_size - 1 - i;
            c.click[j] = 0;
        }
        let mut nb_clips = 0usize;
        for i in ar_order..(window_size - ar_order) {
            if c.click[i] != 0 {
                c.index[nb_clips] = i as i32;
                nb_clips += 1;
            }
        }
        nb_clips
    }

    fn detect_clicks(
        threshold: f64,
        window_size: usize,
        ar_order: usize,
        nb_burst_samples: i32,
        c: &mut DeclickChannel,
        sigmae: f64,
        src: &[f64],
        dst: &mut [f64],
    ) -> usize {
        let mut prev: i32 = -1;
        for v in c.detection.iter_mut() {
            *v = 0.0;
        }
        for i in ar_order..window_size {
            let mut sum = 0.0;
            for j in 0..=ar_order {
                sum += c.acoefficients[j] * src[i - j];
            }
            c.detection[i] = sum;
        }
        for i in 0..window_size {
            c.click[i] = u8::from(c.detection[i].abs() > sigmae * threshold);
            dst[i] = src[i];
        }
        for i in 0..window_size {
            if c.click[i] == 0 {
                continue;
            }
            if prev >= 0
                && (i as i32 > prev + 1)
                && (i as i32 <= nb_burst_samples + prev)
            {
                for j in (prev + 1) as usize..i {
                    c.click[j] = 1;
                }
            }
            prev = i as i32;
        }
        for i in 0..ar_order {
            c.click[i] = 0;
            let j = window_size - 1 - i;
            c.click[j] = 0;
        }
        let mut nb_clicks = 0usize;
        for i in ar_order..(window_size - ar_order) {
            if c.click[i] != 0 {
                c.index[nb_clicks] = i as i32;
                nb_clicks += 1;
            }
        }
        nb_clicks
    }

    fn interpolation(
        &mut self,
        ch: usize,
        src: &[f64],
        nb_errors: usize,
    ) -> Result<Vec<f64>, i32> {
        let ar_order = self.ar_order as usize;
        // C check: nb_errors > INT_MAX / sizeof(*c->matrix) / nb_errors
        if nb_errors == 0
            || nb_errors
                > (i32::MAX as usize / std::mem::size_of::<f64>()) / nb_errors
        {
            return Err(-12);
        }
        let mut matrix = vec![0.0f64; nb_errors * nb_errors];
        let mut vector = vec![0.0f64; nb_errors];
        let mut auxiliary = vec![0.0f64; ar_order + 1];

        {
            let c = &self.chan[ch];
            Self::autocorrelation(
                &c.acoefficients,
                ar_order,
                ar_order + 1,
                &mut auxiliary,
                1.0,
            );
            let index = &c.index;
            for i in 0..nb_errors {
                let im = i * nb_errors;
                for j in i..nb_errors {
                    let d = (index[j] - index[i]).abs() as usize;
                    let v = if d <= ar_order { auxiliary[d] } else { 0.0 };
                    matrix[j * nb_errors + i] = v;
                    matrix[im + j] = v;
                }
            }
            for i in 0..nb_errors {
                let mut value = 0.0;
                for j in -(ar_order as i32)..=(ar_order as i32) {
                    if Self::find_index(index, index[i] - j, nb_errors) {
                        value -= src[(index[i] - j) as usize] * auxiliary[j.unsigned_abs() as usize];
                    }
                }
                vector[i] = value;
            }
        }
        let mut interpolated = vec![0.0f64; nb_errors];
        Self::do_interpolation(
            &mut self.chan[ch].y,
            &mut matrix,
            &vector,
            nb_errors,
            &mut interpolated,
        )?;
        Ok(interpolated)
    }

    fn process_window(&mut self, out_nb_samples: usize) -> Result<AVFrame, i32> {
        let ws = self.window_size as usize;
        let hop = self.hop_size as usize;
        let chs = self.channels;
        // Peek min(window_size, queued) samples into in_frame, leaving the
        // tail of the reused buffer untouched, exactly like
        // av_audio_fifo_peek + ff_get_audio_buffer in C.
        let avail = self.queued.min(ws);
        for c in 0..chs {
            for i in 0..avail {
                self.in_frame[c][i] = *self.fifo[c].get(i).unwrap_or(&0.0);
            }
        }
        let mut nb_errors_per_ch = vec![0usize; chs];
        let mut interpolated_per_ch: Vec<Vec<f64>> = vec![Vec::new(); chs];

        let threshold = self.threshold;
        let nb_hbins = self.nb_hbins;
        let window_size = ws;
        let ar_order = self.ar_order as usize;
        let nb_burst_samples = self.nb_burst_samples;
        let is_declip = self.is_declip;
        for ch in 0..chs {
            let src = self.in_frame[ch].clone();
            let mut dst = vec![0.0f64; ws];
            let c = &mut self.chan[ch];
            let sigmae = Self::autoregression(
                &src,
                ar_order,
                ws,
                &mut c.acoefficients,
                &mut c.acorrelation,
                &mut c.tmp,
            );
            if Self::isfinite_array(&c.acoefficients, ar_order + 1) {
                let nb_errors = if is_declip {
                    Self::detect_clips(threshold, nb_hbins, window_size, ar_order, c, &src, &mut dst)
                } else {
                    Self::detect_clicks(threshold, window_size, ar_order, nb_burst_samples, c, sigmae, &src, &mut dst)
                };
                nb_errors_per_ch[ch] = nb_errors;
                if nb_errors > 0 {
                    let v = self.interpolation(ch, &src, nb_errors)?;
                    interpolated_per_ch[ch] = v;
                }
            } else {
                dst.copy_from_slice(&src);
            }
            self.out_frame[ch] = dst;
        }

        // Peek the enabled flags only when errors were found, like C.
        if nb_errors_per_ch.iter().any(|&n| n > 0) {
            let n = self.enabled_fifo.len().min(ws);
            for i in 0..n {
                self.enabled_frame[i] = self.enabled_fifo[i];
            }
        }
        for ch in 0..chs {
            let nb_errors = nb_errors_per_ch[ch];
            if nb_errors > 0 {
                let index = self.chan[ch].index.clone();
                let interp = std::mem::take(&mut interpolated_per_ch[ch]);
                for j in 0..nb_errors {
                    let idx = index[j] as usize;
                    if self.enabled_frame[idx] != 0.0 {
                        self.out_frame[ch][idx] = interp[j];
                        self.is_frame[ch][idx] = 1.0;
                    }
                }
            }
        }

        let mut out_samples: Vec<Vec<f64>> = vec![Vec::new(); chs];
        for ch in 0..chs {
            if self.method == 0 {
                for j in 0..ws {
                    self.buffer[ch][j] += self.out_frame[ch][j] * self.window_func_lut[j];
                }
            } else {
                let skip = self.overlap_skip as usize;
                for j in 0..hop {
                    self.buffer[ch][j] = self.out_frame[ch][skip + j];
                }
            }
            out_samples[ch] = self.buffer[ch][..out_nb_samples.min(hop)].to_vec();
            let buf_len = self.buffer[ch].len();
            self.buffer[ch].copy_within(hop..buf_len, 0);
            for j in (buf_len - hop)..buf_len {
                self.buffer[ch][j] = 0.0;
            }
            let is_len = self.is_frame[ch].len();
            self.is_frame[ch].copy_within(hop..is_len, 0);
            for j in (is_len - hop)..is_len {
                self.is_frame[ch][j] = 0.0;
            }
        }

        // C counts s->is[j] (j < hop_size) AFTER filter_channel() has already
        // shifted the detection buffer, i.e. flags originally at hop..2*hop.
        for ch in 0..chs {
            for j in 0..hop {
                if self.is_frame[ch][j] != 0.0 {
                    self.detected_errors += 1;
                }
            }
        }

        // Drain hop samples (or what is available) from the FIFOs.
        let drain_n = self.queued.min(hop);
        if drain_n > 0 {
            for c in 0..chs {
                for _ in 0..drain_n {
                    self.fifo[c].pop_front();
                }
            }
            for _ in 0..drain_n {
                self.enabled_fifo.pop_front();
            }
            self.queued -= drain_n;
        }

        let frame = dblp_frame_from_samples(
            &out_samples,
            &self.layout,
            self.sample_rate,
            self.in_time_base,
            self.pts,
        );
        self.pts += av_rescale_q(
            i64::from(self.hop_size),
            AVRational::new(1, self.sample_rate),
            self.in_time_base,
        );
        Ok(frame)
    }

    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.pending.drain(..).collect()
    }

    pub fn drain(&mut self) -> Vec<AVFrame> {
        if !self.configured || self.eof {
            return self.take_pending();
        }
        self.eof = true;
        self.samples_left = self.queued as i32 - self.overlap_skip;
        while self.samples_left > 0 {
            let out_nb = (self.hop_size.min(self.samples_left)).max(0) as usize;
            let frame = match self.process_window(out_nb) {
                Ok(f) => f,
                Err(_) => break,
            };
            self.pending.push_back(frame);
            self.nb_samples += out_nb as u64 * self.channels as u64;
            self.samples_left -= self.hop_size;
            if self.samples_left <= 0 {
                // av_audio_fifo_drain(s->fifo, av_audio_fifo_size(s->fifo))
                let n = self.queued;
                for c in 0..self.channels {
                    for _ in 0..n {
                        self.fifo[c].pop_front();
                    }
                }
                self.queued -= n;
            }
        }
        self.take_pending()
    }

    fn filter_frame_impl(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_input(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let ch = channels_of(&frame, link);
        if ch != self.channels {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        if self.pts == i64::MIN {
            self.pts = frame.pts;
        }
        for c in 0..self.channels {
            let p = frame.plane(c);
            for i in 0..ns {
                self.fifo[c].push_back(read_f64(p, i));
                self.enabled_fifo.push_back(1.0);
            }
        }
        self.queued += ns;

        while self.queued >= self.window_size as usize {
            let out_nb = self.hop_size as usize;
            let out = self.process_window(out_nb)?;
            self.pending.push_back(out);
            self.nb_samples += out_nb as u64 * self.channels as u64;
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }

    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let channels = channels_of(&AVFrame::new(), link);
        if channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.channels = channels;
        self.layout = channel_layout_from_link(link);
        self.sample_rate = link.sample_rate;
        self.in_time_base = link.time_base;
        let sr = link.sample_rate;

        self.window_size = ffmax_i((sr as f64 * self.w / 1000.0) as i32, 100);
        self.ar_order = ((self.window_size as f64 * self.ar / 100.0) as i32).max(1);
        self.nb_burst_samples = (self.window_size as f64 * self.burst / 1000.0) as i32;
        self.hop_size = ((self.window_size as f64 * (1.0 - (self.overlap / 100.0))) as i32).max(1);
        self.overlap_skip = if self.method != 0 {
            (self.window_size - self.hop_size) / 2
        } else {
            0
        };

        // Window LUT: product of two double RDFTs, exactly like C.
        let tx_size = 1i32 << (32 - ff_clz(self.window_size as u32));
        let mut tx = av_tx_init::<f64>(TxKind::Rdft, false, tx_size, Some(1.0), 0)?;
        let mut itx = av_tx_init::<f64>(
            TxKind::Rdft,
            true,
            tx_size,
            Some(1.0 / f64::from(tx_size)),
            0,
        )?;
        let txs = tx_size as usize;
        let mut tx_in0 = vec![0.0f64; txs + 2];
        let mut tx_in1 = vec![0.0f64; txs + 2];
        let mut tx_out0 = vec![0.0f64; txs + 2];
        let mut tx_out1 = vec![0.0f64; txs + 2];
        for n in 0..(self.window_size - self.hop_size) as usize {
            tx_in0[n] = 1.0;
        }
        for n in 0..self.hop_size as usize {
            tx_in1[n] = 1.0;
        }
        tx.run(&mut tx_out0, &tx_in0, 8);
        tx.run(&mut tx_out1, &tx_in1, 8);
        for n in 0..=(tx_size / 2) as usize {
            let re0 = tx_out0[2 * n];
            let im0 = tx_out0[2 * n + 1];
            let re1 = tx_out1[2 * n];
            let im1 = tx_out1[2 * n + 1];
            tx_in0[2 * n] = re0 * re1 - im0 * im1;
            tx_in0[2 * n + 1] = re0 * im1 + re1 * im0;
        }
        let mut itx_out = vec![0.0f64; txs + 2];
        itx.run(&mut itx_out, &tx_in0, 16);
        let scale = 1.0 / (self.window_size - self.hop_size) as f64;
        self.window_func_lut = (0..self.window_size as usize)
            .map(|n| itx_out[n] * scale)
            .collect();

        self.fifo = (0..channels).map(|_| VecDeque::new()).collect();
        self.queued = 0;
        self.enabled_fifo = VecDeque::new();
        self.enabled_frame = vec![0.0f64; self.window_size as usize];
        self.in_frame = vec![vec![0.0f64; self.window_size as usize]; channels];
        self.out_frame = vec![vec![0.0f64; self.window_size as usize]; channels];
        self.buffer = vec![vec![0.0f64; self.window_size as usize * 2]; channels];
        self.is_frame = vec![vec![0.0f64; self.window_size as usize]; channels];
        self.chan = vec![DeclickChannel::default(); channels];
        for c in &mut self.chan {
            c.detection = vec![0.0; self.window_size as usize];
            c.click = vec![0; self.window_size as usize];
            c.index = vec![0; self.window_size as usize];
            c.interpolated = vec![0.0; self.window_size as usize];
            c.auxiliary = vec![0.0; self.ar_order as usize + 1];
            c.acoefficients = vec![0.0; self.ar_order as usize + 1];
            c.acorrelation = vec![0.0; self.ar_order as usize + 1];
            c.tmp = vec![0.0; self.ar_order as usize];
            c.histogram = vec![0; self.nb_hbins as usize];
        }
        if self.overlap_skip > 0 {
            // av_audio_fifo_write(s->fifo, s->in->extended_data, overlap_skip)
            // writes zero samples copied from the zeroed s->in frame into every
            // channel (the enabled fifo is not primed in C).
            for c in 0..channels {
                for _ in 0..self.overlap_skip {
                    self.fifo[c].push_back(0.0);
                }
            }
            self.queued += self.overlap_skip as usize;
        }
        self.pts = i64::MIN;
        self.configured = true;
        Ok(())
    }
}

// Wrappers for the two filter names sharing af_adeclick.c.
pub struct ADeclipFilter {
    pub inner: AudioDeclickFilter,
}

pub struct ADeclickFilter {
    pub inner: AudioDeclickFilter,
}

impl ADeclickFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Ok(Box::new(Self {
            inner: *AudioDeclickFilter::parse(args)?,
        }))
    }
}

impl ADeclipFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Ok(Box::new(Self {
            inner: *AudioDeclickFilter::parse_declip(args)?,
        }))
    }
    pub fn drain(&mut self) -> Vec<AVFrame> {
        self.inner.drain()
    }
    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.inner.take_pending()
    }
    pub fn stats_line(&self) -> Option<String> {
        self.inner.stats_line()
    }
}

impl ADeclickFilter {
    pub fn drain(&mut self) -> Vec<AVFrame> {
        self.inner.drain()
    }
    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.inner.take_pending()
    }
    pub fn stats_line(&self) -> Option<String> {
        self.inner.stats_line()
    }
}

impl FilterInstance for ADeclickFilter {
    fn name(&self) -> &str {
        "adeclick"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.inner.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.inner.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_SAMPLE_FMT_DBLP]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.inner.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.inner.filter_frame_impl(link, frame)
    }
}

impl FilterInstance for ADeclipFilter {
    fn name(&self) -> &str {
        "adeclip"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.inner.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.inner.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_SAMPLE_FMT_DBLP]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.inner.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.inner.filter_frame_impl(link, frame)
    }
}

// ================================================================ aphasemeter
//
// libavfilter/avf_aphasemeter.c

pub const APHASEMETER_MAX_DURATION: i64 = 24 * 60 * 60 * 1_000_000;
pub const APHASEMETER_DEFAULT_DURATION: i64 = 2_000_000;
pub const APHASEMETER_DEFAULT_ANGLE: f32 = 170.0;
pub const APHASEMETER_DEFAULT_RC: i32 = 2;
pub const APHASEMETER_DEFAULT_GC: i32 = 7;
pub const APHASEMETER_DEFAULT_BC: i32 = 1;

/// `avf_aphasemeter.c` - convert input audio to phase meter video output.
/// Output 0 (audio passthrough) is the [`FilterInstance`] output; the
/// optional `out1` video picture is available through
/// [`APhaseMeterFilter::take_video`].
pub struct APhaseMeterFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,

    // options
    pub frame_rate: AVRational,
    pub w: i32,
    pub h: i32,
    pub contrast: [i32; 3],
    pub mpc_str: String,
    pub do_video: bool,
    pub do_phasing_detection: bool,
    pub tolerance: f32,
    pub angle: f32,
    pub duration: i64,

    // derived / state
    duration_samples: i64,
    nb_samples: i32,
    mpc: [u8; 4],
    draw_median_phase: bool,
    out_pic: Vec<u8>,
    out_alloc: bool,
    last_pts: i64,
    pub phase: f32,
    pub is_mono: bool,
    pub is_out_phase: bool,
    start_mono_presence: bool,
    start_out_phase_presence: bool,
    time_base: AVRational,
    frame_end: i64,
    mono_idx: [i64; 2],
    out_phase_idx: [i64; 2],
    pending_video: VecDeque<AVFrame>,
    pub logs: Vec<String>,
    fifo: FltpFifo,
    pending_audio: VecDeque<AVFrame>,
    channels: usize,
    layout: AVChannelLayout,
    sample_rate: i32,
    in_time_base: AVRational,
    out_time_base: AVRational,
    configured: bool,
}

fn av_ts_make_time_string(ts: i64, tb: AVRational) -> String {
    if ts == i64::MIN {
        return "NOPTS".to_string();
    }
    let val = av_q2d(tb) * ts as f64;
    let log = if val == 0.0 {
        f64::NEG_INFINITY
    } else {
        val.abs().log10().floor()
    };
    let precision = if log.is_finite() && log < 0.0 {
        ((-log) + 5.0) as usize
    } else {
        6
    };
    let mut buf: Vec<u8> = format!("{val:.precision$}").into_bytes();
    let ret = buf.len();
    let mut last = ret.min(32 - 1) - 1;
    while last > 0 && buf[last] == b'0' {
        last -= 1;
    }
    while last > 0 && buf[last] != b'f' && (buf[last] < b'0' || buf[0] > b'9') {
        last -= 1;
    }
    buf.truncate(last + 1);
    String::from_utf8(buf).expect("timestamp is ASCII")
}

impl APhaseMeterFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLT],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLT],
            )],
            frame_rate: AVRational::new(25, 1),
            w: 800,
            h: 400,
            contrast: [APHASEMETER_DEFAULT_RC, APHASEMETER_DEFAULT_GC, APHASEMETER_DEFAULT_BC],
            mpc_str: "none".to_string(),
            do_video: true,
            do_phasing_detection: false,
            tolerance: 0.0,
            angle: APHASEMETER_DEFAULT_ANGLE,
            duration: APHASEMETER_DEFAULT_DURATION,
            duration_samples: 0,
            nb_samples: 0,
            mpc: [0; 4],
            draw_median_phase: false,
            out_pic: Vec::new(),
            out_alloc: false,
            last_pts: i64::MIN,
            phase: 0.0,
            is_mono: false,
            is_out_phase: false,
            start_mono_presence: false,
            start_out_phase_presence: false,
            time_base: AVRational::new(1, 1),
            frame_end: 0,
            mono_idx: [0, 0],
            out_phase_idx: [0, 0],
            pending_video: VecDeque::new(),
            logs: Vec::new(),
            fifo: FltpFifo::new(2),
            pending_audio: VecDeque::new(),
            channels: 0,
            layout: AVChannelLayout::default(),
            sample_rate: 0,
            in_time_base: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            configured: false,
        });
        walk_opts(
            args,
            &[
                "rate", "size", "rc", "gc", "bc", "mpc", "video", "phasing", "tolerance",
                "angle", "duration",
            ],
            |key, val| match key {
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
                "mpc" => {
                    s.mpc_str = strip_quotes(val);
                    Ok(())
                }
                "video" => {
                    s.do_video = parse_bool_opt(val)?;
                    Ok(())
                }
                "phasing" => {
                    s.do_phasing_detection = parse_bool_opt(val)?;
                    Ok(())
                }
                "tolerance" | "t" => {
                    s.tolerance = parse_float_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "angle" | "a" => {
                    s.angle = parse_float_opt(val, 90.0, 180.0)?;
                    Ok(())
                }
                "duration" | "d" => {
                    s.duration = parse_duration_opt(val, 0, APHASEMETER_MAX_DURATION)?;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(s)
    }

    pub fn take_video(&mut self) -> Vec<AVFrame> {
        self.pending_video.drain(..).collect()
    }

    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.pending_audio.drain(..).collect()
    }

    fn get_x(phase: f32, w: i32) -> i32 {
        ((phase + 1.0f32) / 2.0f32 * (w as f32 - 1.0f32)) as i32
    }

    fn add_metadata(frame: &mut AVFrame, key: &str, value: &str) {
        let full = format!("lavfi.aphasemeter.{key}");
        av_dict_set(&mut frame.metadata, Some(&full), Some(value), 0);
    }

    fn update_mono_detection(&mut self, mut frame: Option<&mut AVFrame>, mono_measurement: bool) {
        if !self.is_mono && mono_measurement {
            self.is_mono = true;
            self.start_mono_presence = true;
            self.mono_idx[0] = match &frame {
                Some(f) => f.pts,
                None => self.frame_end,
            };
        }
        if self.is_mono && mono_measurement && self.start_mono_presence {
            self.mono_idx[1] = self.frame_end;
            let mono_duration = self.mono_idx[1] - self.mono_idx[0];
            if mono_duration >= self.duration_samples {
                let ts = av_ts_make_time_string(self.mono_idx[0], self.time_base);
                if let Some(f) = frame.as_deref_mut() {
                    Self::add_metadata(f, "mono_start", &ts);
                }
                self.logs.push(format!("mono_start: {ts}"));
                self.start_mono_presence = false;
            }
        }
        if self.is_mono && !mono_measurement {
            self.mono_idx[1] = match &frame {
                Some(f) => f.pts,
                None => self.frame_end,
            };
            let mono_duration = self.mono_idx[1] - self.mono_idx[0];
            if mono_duration >= self.duration_samples {
                let ts1 = av_ts_make_time_string(self.mono_idx[1], self.time_base);
                let ts2 = av_ts_make_time_string(mono_duration, self.time_base);
                if let Some(f) = frame.as_deref_mut() {
                    Self::add_metadata(f, "mono_end", &ts1);
                    Self::add_metadata(f, "mono_duration", &ts2);
                }
                self.logs.push(format!("mono_end: {ts1} | mono_duration: {ts2}"));
            }
            self.is_mono = false;
        }
    }

    fn update_out_phase_detection(
        &mut self,
        mut frame: Option<&mut AVFrame>,
        out_phase_measurement: bool,
    ) {
        if !self.is_out_phase && out_phase_measurement {
            self.is_out_phase = true;
            self.start_out_phase_presence = true;
            self.out_phase_idx[0] = match &frame {
                Some(f) => f.pts,
                None => self.frame_end,
            };
        }
        if self.is_out_phase && out_phase_measurement && self.start_out_phase_presence {
            self.out_phase_idx[1] = self.frame_end;
            let dur = self.out_phase_idx[1] - self.out_phase_idx[0];
            if dur >= self.duration_samples {
                let ts = av_ts_make_time_string(self.out_phase_idx[0], self.time_base);
                if let Some(f) = frame.as_deref_mut() {
                    Self::add_metadata(f, "out_phase_start", &ts);
                }
                self.logs.push(format!("out_phase_start: {ts}"));
                self.start_out_phase_presence = false;
            }
        }
        if self.is_out_phase && !out_phase_measurement {
            self.out_phase_idx[1] = match &frame {
                Some(f) => f.pts,
                None => self.frame_end,
            };
            let dur = self.out_phase_idx[1] - self.out_phase_idx[0];
            if dur >= self.duration_samples {
                let ts1 = av_ts_make_time_string(self.out_phase_idx[1], self.time_base);
                let ts2 = av_ts_make_time_string(dur, self.time_base);
                if let Some(f) = frame.as_deref_mut() {
                    Self::add_metadata(f, "out_phase_end", &ts1);
                    Self::add_metadata(f, "out_phase_duration", &ts2);
                }
                self.logs.push(format!(
                    "out_phase_end: {ts1} | out_phase_duration: {ts2}"
                ));
            }
            self.is_out_phase = false;
        }
    }

    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLT {
            return Err(EINVAL);
        }
        let channels = channels_of(&AVFrame::new(), link);
        if channels != 2 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.channels = channels;
        self.layout = channel_layout_from_link(link);
        self.sample_rate = link.sample_rate;
        self.in_time_base = link.time_base;
        self.out_time_base = av_inv_q(self.frame_rate);
        self.duration_samples =
            av_rescale(self.duration, i64::from(link.sample_rate), 1_000_000);
        if self.do_video {
            self.nb_samples = av_rescale(
                i64::from(link.sample_rate),
                i64::from(self.frame_rate.den),
                i64::from(self.frame_rate.num),
            ) as i32;
            if self.nb_samples < 1 {
                self.nb_samples = 1;
            }
        }
        self.last_pts = i64::MIN;
        if self.mpc_str == "none" {
            self.draw_median_phase = false;
        } else {
            let c = av_parse_color(&self.mpc_str)?;
            self.mpc = c;
            self.draw_median_phase = true;
        }
        self.out_pic = Vec::new();
        self.out_alloc = false;
        self.fifo = FltpFifo::new(2);
        self.configured = true;
        Ok(())
    }

    fn process_chunk(
        &mut self,
        input_bytes: &[u8],
        input_nb_samples: usize,
        chunk_pts: i64,
        chunk_tb: AVRational,
        frame_in_ts: Option<&AVFrame>,
    ) -> AVFrame {
        let w = self.w;
        let h = self.h;
        let do_video = self.do_video;
        if do_video {
            if !self.out_alloc {
                // First frame: ff_get_video_buffer() gives a zeroed RGBA picture.
                self.out_pic = vec![0u8; (w.max(0) as usize) * (h.max(0) as usize) * 4];
                self.out_alloc = true;
            } else {
                // Scroll the persistent picture down by one row for all rows
                // >= 10, then clear row 0.
                let stride = w.max(0) as usize * 4;
                if stride > 0 {
                    for i in (10..h).rev() {
                        let dst = i as usize * stride;
                        let src = (i - 1) as usize * stride;
                        self.out_pic.copy_within(src..src + stride, dst);
                    }
                    for b in &mut self.out_pic[0..stride] {
                        *b = 0;
                    }
                }
            }
        }
        let mut fphase = 0.0f32;
        let rc = self.contrast[0];
        let gc = self.contrast[1];
        let bc = self.contrast[2];
        let ww = w;
        for i in 0..input_nb_samples {
            let src0 = read_f32(input_bytes, i * 2);
            let src1 = read_f32(input_bytes, i * 2 + 1);
            let f = (src0 * src1) / (src0 * src0 + src1 * src1) * 2.0f32;
            let phase = if f.is_nan() { 1.0f32 } else { f };
            if do_video {
                let x = Self::get_x(phase, ww);
                let o = x as usize * 4;
                if o + 4 <= self.out_pic.len() {
                    self.out_pic[o] = ((i32::from(self.out_pic[o]) + rc).min(255)) as u8;
                    self.out_pic[o + 1] =
                        ((i32::from(self.out_pic[o + 1]) + gc).min(255)) as u8;
                    self.out_pic[o + 2] =
                        ((i32::from(self.out_pic[o + 2]) + bc).min(255)) as u8;
                    self.out_pic[o + 3] = 255;
                }
            }
            fphase += phase;
        }
        fphase /= input_nb_samples as f32;
        self.phase = fphase;

        let mut frame_out = if let Some(fi) = frame_in_ts {
            // do_video=0: pass through the original frame (no chunk split).
            let mut f = fi.clone();
            f.pts = chunk_pts;
            f
        } else {
            flt_frame_from_bytes(
                input_bytes,
                input_nb_samples,
                &self.layout,
                self.sample_rate,
                chunk_tb,
                chunk_pts,
            )
        };

        if do_video {
            if self.draw_median_phase {
                let x = Self::get_x(fphase, ww);
                let o = x as usize * 4;
                if o + 4 <= self.out_pic.len() {
                    self.out_pic[o..o + 4].copy_from_slice(&self.mpc);
                }
            }
            for i in 1..10 {
                if i < h {
                    let stride = w.max(0) as usize * 4;
                    let src = 0usize;
                    let dst = i as usize * stride;
                    if stride > 0 && dst + stride <= self.out_pic.len() {
                        self.out_pic.copy_within(src..src + stride, dst);
                    }
                }
            }
        }

        let phase_str = format_f(f64::from(fphase));
        Self::add_metadata(&mut frame_out, "phase", &phase_str);

        if self.do_phasing_detection {
            self.time_base = self.in_time_base;
            self.frame_end = chunk_pts
                + av_rescale_q(
                    input_nb_samples as i64,
                    AVRational::new(1, self.sample_rate),
                    self.in_time_base,
                );
            let tolerance = 1.0f32 - self.tolerance;
            let angle = (self.angle / 180.0f32 * std::f32::consts::PI).cos();
            let mono_measurement = (tolerance - fphase) < f32::EPSILON;
            let out_phase_measurement = (angle - fphase) > f32::EPSILON;
            self.update_mono_detection(Some(&mut frame_out), mono_measurement);
            self.update_out_phase_detection(Some(&mut frame_out), out_phase_measurement);
        }

        if do_video {
            let new_pts = av_rescale_q(chunk_pts, self.in_time_base, self.out_time_base);
            if new_pts != self.last_pts {
                self.last_pts = new_pts;
                let mut vf = video_frame_planes(
                    rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA,
                    w,
                    h,
                    w.max(0) as usize * 4,
                    vec![self.out_pic.clone()],
                );
                vf.pts = new_pts;
                vf.duration = 1;
                vf.sample_aspect_ratio = AVRational::new(1, 1);
                self.pending_video.push_back(vf);
            }
        }
        frame_out
    }

    pub fn drain(&mut self) -> Vec<AVFrame> {
        if !self.configured {
            return Vec::new();
        }
        if self.do_video {
            let rem = self.fifo.queued;
            if rem > 0 {
                let (samples, pts) = self.fifo.pop(rem);
                // Re-pack to interleaved FLT bytes for process_chunk.
                let mut bytes = vec![0u8; rem * 8];
                for i in 0..rem {
                    bytes[i * 8..i * 8 + 4].copy_from_slice(&samples[0][i].to_le_bytes());
                    bytes[i * 8 + 4..i * 8 + 8].copy_from_slice(&samples[1][i].to_le_bytes());
                }
                let out = self.process_chunk(
                    &bytes,
                    rem,
                    pts,
                    self.in_time_base,
                    None,
                );
                self.pending_audio.push_back(out);
            }
        }
        self.pending_audio.drain(..).collect()
    }

    /// Finalize phasing detection (upstream `uninit()`).
    pub fn finish(&mut self) {
        if self.do_phasing_detection {
            self.update_mono_detection(None, false);
            self.update_out_phase_detection(None, false);
        }
    }
}

impl APhaseMeterFilter {
    fn filter_frame_impl(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_input(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_FLT {
            return Err(EINVAL);
        }
        let ch = channels_of(&frame, link);
        if ch != 2 {
            return Err(EINVAL);
        }
        if !self.do_video {
            let ns = frame.nb_samples.max(0) as usize;
            let bytes = frame.plane(0).to_vec();
            let pts = frame.pts;
            let tb = if frame.time_base.den != 0 {
                frame.time_base
            } else {
                link.time_base
            };
            let out = self.process_chunk(&bytes, ns, pts, tb, Some(&frame));
            return Ok(out);
        }
        self.fifo.push_packed_stereo(&frame, link);
        let n = self.nb_samples as usize;
        while self.fifo.queued >= n {
            let (samples, pts) = self.fifo.pop(n);
            let mut bytes = vec![0u8; n * 8];
            for i in 0..n {
                bytes[i * 8..i * 8 + 4].copy_from_slice(&samples[0][i].to_le_bytes());
                bytes[i * 8 + 4..i * 8 + 8].copy_from_slice(&samples[1][i].to_le_bytes());
            }
            let out = self.process_chunk(
                &bytes,
                n,
                pts,
                self.in_time_base,
                None,
            );
            self.pending_audio.push_back(out);
        }
        self.pending_audio.pop_front().ok_or(EAGAIN)
    }
}

impl FilterInstance for APhaseMeterFilter {
    fn name(&self) -> &str {
        "aphasemeter"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_SAMPLE_FMT_FLT]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter_frame_impl(link, frame)
    }
    fn uninit(&mut self) {
        self.finish();
    }
}

// ================================================================ showspectrum
//
// libavfilter/avf_showspectrum.c

pub const SHOWSPECTRUM_COMBINED: i32 = 0;
pub const SHOWSPECTRUM_SEPARATE: i32 = 1;

pub const SHOWSPECTRUM_DATA_MAGNITUDE: i32 = 0;
pub const SHOWSPECTRUM_DATA_PHASE: i32 = 1;
pub const SHOWSPECTRUM_DATA_UPHASE: i32 = 2;

pub const SHOWSPECTRUM_FSCALE_LIN: i32 = 0;
pub const SHOWSPECTRUM_FSCALE_LOG: i32 = 1;

pub const SHOWSPECTRUM_SCALE_LIN: i32 = 0;
pub const SHOWSPECTRUM_SCALE_SQRT: i32 = 1;
pub const SHOWSPECTRUM_SCALE_CBRT: i32 = 2;
pub const SHOWSPECTRUM_SCALE_LOG: i32 = 3;
pub const SHOWSPECTRUM_SCALE_FOURTHRT: i32 = 4;
pub const SHOWSPECTRUM_SCALE_FIFTHRT: i32 = 5;

pub const SHOWSPECTRUM_COLOR_CHANNEL: i32 = 0;
pub const SHOWSPECTRUM_COLOR_INTENSITY: i32 = 1;
pub const SHOWSPECTRUM_COLOR_RAINBOW: i32 = 2;
pub const SHOWSPECTRUM_COLOR_MORELAND: i32 = 3;
pub const SHOWSPECTRUM_COLOR_NEBULAE: i32 = 4;
pub const SHOWSPECTRUM_COLOR_FIRE: i32 = 5;
pub const SHOWSPECTRUM_COLOR_FIERY: i32 = 6;
pub const SHOWSPECTRUM_COLOR_FRUIT: i32 = 7;
pub const SHOWSPECTRUM_COLOR_COOL: i32 = 8;
pub const SHOWSPECTRUM_COLOR_MAGMA: i32 = 9;
pub const SHOWSPECTRUM_COLOR_GREEN: i32 = 10;
pub const SHOWSPECTRUM_COLOR_VIRIDIS: i32 = 11;
pub const SHOWSPECTRUM_COLOR_PLASMA: i32 = 12;
pub const SHOWSPECTRUM_COLOR_CIVIDIS: i32 = 13;
pub const SHOWSPECTRUM_COLOR_TERRAIN: i32 = 14;

pub const SHOWSPECTRUM_SLIDE_REPLACE: i32 = 0;
pub const SHOWSPECTRUM_SLIDE_SCROLL: i32 = 1;
pub const SHOWSPECTRUM_SLIDE_FULLFRAME: i32 = 2;
pub const SHOWSPECTRUM_SLIDE_RSCROLL: i32 = 3;
pub const SHOWSPECTRUM_SLIDE_LREPLACE: i32 = 4;

pub const SHOWSPECTRUM_ORIENT_VERTICAL: i32 = 0;
pub const SHOWSPECTRUM_ORIENT_HORIZONTAL: i32 = 1;

const SHOWSPECTRUM_DEFAULT_LENGTH: usize = 300;

const fn ct(a: f64, y: f64, u: f64, v: f64) -> (f32, f32, f32, f32) {
    (a as f32, y as f32, u as f32, v as f32)
}

/// `color_table[][8]` from `avf_showspectrum.c` (index 0 = CHANNEL unused).
const COLOR_TABLE: [[(f32, f32, f32, f32); 8]; 15] = [
    // CHANNEL (unused)
    [ct(0., 0., 0., 0.); 8],
    // INTENSITY
    [
        ct(0., 0., 0., 0.),
        ct(0.13, 0.03587126228984074, 0.1573300977624594, -0.02548747583751842),
        ct(0.30, 0.18572281794568020, 0.1772436246393981, 0.17475554840414750),
        ct(0.60, 0.28184980583656130, -0.1593064119945782, 0.47132074554608920),
        ct(0.73, 0.65830621175547810, -0.3716070802232764, 0.24352759331252930),
        ct(0.78, 0.76318535758242900, -0.4307467689263783, 0.16866496622310430),
        ct(0.91, 0.95336363636363640, -0.2045454545454546, 0.03313636363636363),
        ct(1., 1., 0., 0.),
    ],
    // RAINBOW
    [
        ct(0., 0., 0., 0.),
        ct(0.13, 44. / 256., (189. - 128.) / 256., (138. - 128.) / 256.),
        ct(0.25, 29. / 256., (186. - 128.) / 256., (119. - 128.) / 256.),
        ct(0.38, 119. / 256., (194. - 128.) / 256., (53. - 128.) / 256.),
        ct(0.60, 111. / 256., (73. - 128.) / 256., (59. - 128.) / 256.),
        ct(0.73, 205. / 256., (19. - 128.) / 256., (149. - 128.) / 256.),
        ct(0.86, 135. / 256., (83. - 128.) / 256., (200. - 128.) / 256.),
        ct(1., 73. / 256., (95. - 128.) / 256., (225. - 128.) / 256.),
    ],
    // MORELAND
    [
        ct(0., 44. / 256., (181. - 128.) / 256., (112. - 128.) / 256.),
        ct(0.13, 126. / 256., (177. - 128.) / 256., (106. - 128.) / 256.),
        ct(0.25, 164. / 256., (163. - 128.) / 256., (109. - 128.) / 256.),
        ct(0.38, 200. / 256., (140. - 128.) / 256., (120. - 128.) / 256.),
        ct(0.60, 201. / 256., (117. - 128.) / 256., (141. - 128.) / 256.),
        ct(0.73, 177. / 256., (103. - 128.) / 256., (165. - 128.) / 256.),
        ct(0.86, 136. / 256., (100. - 128.) / 256., (183. - 128.) / 256.),
        ct(1., 68. / 256., (117. - 128.) / 256., (203. - 128.) / 256.),
    ],
    // NEBULAE
    [
        ct(0., 10. / 256., (134. - 128.) / 256., (132. - 128.) / 256.),
        ct(0.23, 21. / 256., (137. - 128.) / 256., (130. - 128.) / 256.),
        ct(0.45, 35. / 256., (134. - 128.) / 256., (134. - 128.) / 256.),
        ct(0.57, 51. / 256., (130. - 128.) / 256., (139. - 128.) / 256.),
        ct(0.67, 104. / 256., (116. - 128.) / 256., (162. - 128.) / 256.),
        ct(0.77, 120. / 256., (105. - 128.) / 256., (188. - 128.) / 256.),
        ct(0.87, 140. / 256., (105. - 128.) / 256., (188. - 128.) / 256.),
        ct(1., 1., 0., 0.),
    ],
    // FIRE
    [
        ct(0., 0., 0., 0.),
        ct(0.23, 44. / 256., (132. - 128.) / 256., (127. - 128.) / 256.),
        ct(0.45, 62. / 256., (116. - 128.) / 256., (140. - 128.) / 256.),
        ct(0.57, 75. / 256., (105. - 128.) / 256., (152. - 128.) / 256.),
        ct(0.67, 95. / 256., (91. - 128.) / 256., (166. - 128.) / 256.),
        ct(0.77, 126. / 256., (74. - 128.) / 256., (172. - 128.) / 256.),
        ct(0.87, 164. / 256., (73. - 128.) / 256., (162. - 128.) / 256.),
        ct(1., 1., 0., 0.),
    ],
    // FIERY
    [
        ct(0., 0., 0., 0.),
        ct(0.23, 36. / 256., (116. - 128.) / 256., (163. - 128.) / 256.),
        ct(0.45, 52. / 256., (102. - 128.) / 256., (200. - 128.) / 256.),
        ct(0.57, 116. / 256., (84. - 128.) / 256., (196. - 128.) / 256.),
        ct(0.67, 157. / 256., (67. - 128.) / 256., (181. - 128.) / 256.),
        ct(0.77, 193. / 256., (40. - 128.) / 256., (155. - 128.) / 256.),
        ct(0.87, 221. / 256., (101. - 128.) / 256., (134. - 128.) / 256.),
        ct(1., 1., 0., 0.),
    ],
    // FRUIT
    [
        ct(0., 0., 0., 0.),
        ct(0.20, 29. / 256., (136. - 128.) / 256., (119. - 128.) / 256.),
        ct(0.30, 60. / 256., (119. - 128.) / 256., (90. - 128.) / 256.),
        ct(0.40, 85. / 256., (91. - 128.) / 256., (85. - 128.) / 256.),
        ct(0.50, 116. / 256., (70. - 128.) / 256., (105. - 128.) / 256.),
        ct(0.60, 151. / 256., (50. - 128.) / 256., (146. - 128.) / 256.),
        ct(0.70, 191. / 256., (63. - 128.) / 256., (178. - 128.) / 256.),
        ct(1., 98. / 256., (80. - 128.) / 256., (221. - 128.) / 256.),
    ],
    // COOL
    [
        ct(0., 0., 0., 0.),
        ct(0.15, 0., 0.5, -0.5),
        ct(1., 1., -0.5, 0.5),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
    ],
    // MAGMA
    [
        ct(0., 0., 0., 0.),
        ct(0.10, 23. / 256., (175. - 128.) / 256., (120. - 128.) / 256.),
        ct(0.23, 43. / 256., (158. - 128.) / 256., (144. - 128.) / 256.),
        ct(0.35, 85. / 256., (138. - 128.) / 256., (179. - 128.) / 256.),
        ct(0.48, 96. / 256., (128. - 128.) / 256., (189. - 128.) / 256.),
        ct(0.64, 128. / 256., (103. - 128.) / 256., (214. - 128.) / 256.),
        ct(0.92, 205. / 256., (80. - 128.) / 256., (152. - 128.) / 256.),
        ct(1., 1., 0., 0.),
    ],
    // GREEN
    [
        ct(0., 0., 0., 0.),
        ct(0.75, 0.5, 0., -0.5),
        ct(1., 1., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
    ],
    // VIRIDIS
    [
        ct(0., 0., 0., 0.),
        ct(0.10, 0x39 as f64 / 255., (0x9D - 128) as f64 / 255., (0x8F - 128) as f64 / 255.),
        ct(0.23, 0x5C as f64 / 255., (0x9A - 128) as f64 / 255., (0x68 - 128) as f64 / 255.),
        ct(0.35, 0x69 as f64 / 255., (0x93 - 128) as f64 / 255., (0x57 - 128) as f64 / 255.),
        ct(0.48, 0x76 as f64 / 255., (0x88 - 128) as f64 / 255., (0x4B - 128) as f64 / 255.),
        ct(0.64, 0x8A as f64 / 255., (0x72 - 128) as f64 / 255., (0x4F - 128) as f64 / 255.),
        ct(0.80, 0xA3 as f64 / 255., (0x50 - 128) as f64 / 255., (0x66 - 128) as f64 / 255.),
        ct(1., 0xCC as f64 / 255., (0x2F - 128) as f64 / 255., (0x87 - 128) as f64 / 255.),
    ],
    // PLASMA
    [
        ct(0., 0., 0., 0.),
        ct(0.10, 0x27 as f64 / 255., (0xC2 - 128) as f64 / 255., (0x82 - 128) as f64 / 255.),
        ct(0.58, 0x5B as f64 / 255., (0x9A - 128) as f64 / 255., (0xAE - 128) as f64 / 255.),
        ct(0.70, 0x89 as f64 / 255., (0x44 - 128) as f64 / 255., (0xAB - 128) as f64 / 255.),
        ct(0.80, 0xB4 as f64 / 255., (0x2B - 128) as f64 / 255., (0x9E - 128) as f64 / 255.),
        ct(0.91, 0xD2 as f64 / 255., (0x38 - 128) as f64 / 255., (0x92 - 128) as f64 / 255.),
        ct(1., 1., 0., 0.),
        ct(0., 0., 0., 0.),
    ],
    // CIVIDIS
    [
        ct(0., 0., 0., 0.),
        ct(0.20, 0x28 as f64 / 255., (0x98 - 128) as f64 / 255., (0x6F - 128) as f64 / 255.),
        ct(0.50, 0x48 as f64 / 255., (0x95 - 128) as f64 / 255., (0x74 - 128) as f64 / 255.),
        ct(0.63, 0x69 as f64 / 255., (0x84 - 128) as f64 / 255., (0x7F - 128) as f64 / 255.),
        ct(0.76, 0x89 as f64 / 255., (0x75 - 128) as f64 / 255., (0x84 - 128) as f64 / 255.),
        ct(0.90, 0xCE as f64 / 255., (0x35 - 128) as f64 / 255., (0x95 - 128) as f64 / 255.),
        ct(1., 1., 0., 0.),
        ct(0., 0., 0., 0.),
    ],
    // TERRAIN
    [
        ct(0., 0., 0., 0.),
        ct(0.15, 0., 0.5, 0.),
        ct(0.60, 1., -0.5, -0.5),
        ct(0.85, 1., -0.5, 0.5),
        ct(1., 1., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
        ct(0., 0., 0., 0.),
    ],
];

fn parse_window_func_opt(val: &str) -> Result<i32, i32> {
    let t = strip_quotes(val);
    let t = t.trim();
    let names: Vec<(&str, i64)> = WINDOW_NAMES
        .iter()
        .map(|&(n, v)| (n, v as i64))
        .collect();
    parse_int_named(t, &names, 0.0, 20.0).map(|v| v as i32)
}

/// `av_clip_uint8` for a C int argument.
fn clip_u8_i(a: i32) -> u8 {
    av_clip_uint8(a)
}

fn plane_set(plane: &mut [u8], w: usize, h: usize, x: i32, y: i32, val: u8) {
    if x < 0 || y < 0 {
        return;
    }
    let (xu, yu) = (x as usize, y as usize);
    if xu < w && yu < h {
        let o = yu * w + xu;
        if o < plane.len() {
            plane[o] = val;
        }
    }
}

fn plane_invert(plane: &mut [u8], w: usize, h: usize, x: i32, y: i32) {
    if x < 0 || y < 0 {
        return;
    }
    let (xu, yu) = (x as usize, y as usize);
    if xu < w && yu < h {
        let o = yu * w + xu;
        if o < plane.len() {
            plane[o] = !plane[o];
        }
    }
}

/// `avf_showspectrum.c` - convert input audio to a spectrum video output.
/// One port implements both `showspectrum` (`single_pic == false`) and
/// `showspectrumpic` (`single_pic == true`).
pub struct ShowSpectrumFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub single_pic: bool,
    pub out_format: Option<i32>,

    // options
    pub w: i32,
    pub h: i32,
    pub rate_str: String,
    pub sliding: i32,
    pub mode: i32,
    pub color_mode: i32,
    pub scale: i32,
    pub fscale: i32,
    pub saturation: f32,
    pub win_func: i32,
    pub orientation: i32,
    pub overlap: f32,
    pub gain: f32,
    pub data: i32,
    pub rotation: f32,
    pub start: i32,
    pub stop: i32,
    pub legend: bool,
    pub drange: f32,
    pub limit: f32,
    pub opacity_factor: f32,

    // runtime configuration / state
    pub sample_rate: i32,
    pub channels: usize,
    nb_display_channels: i32,
    layout: AVChannelLayout,
    in_time_base: AVRational,
    out_time_base: AVRational,
    pub auto_frame_rate: AVRational,
    pub frame_rate: AVRational,
    pub out_w: i32,
    pub out_h: i32,
    channel_width: i32,
    channel_height: i32,
    fft_size: i32,
    win_size: i32,
    buf_size: i32,
    hop_size: i32,
    win_scale: f64,
    fft: Vec<Fft32>,
    ifft: Vec<Fft32>,
    fft_in: Vec<Vec<Cpx>>,
    fft_data: Vec<Vec<Cpx>>,
    fft_scratch: Vec<Vec<Cpx>>,
    magnitudes: Vec<Vec<f32>>,
    phases: Vec<Vec<f32>>,
    color_buffer: Vec<Vec<f32>>,
    combine_buffer: Vec<f32>,
    window_func_lut: Vec<f32>,
    in_frame: Vec<Vec<f32>>,
    out_pic: Vec<Vec<u8>>,
    out_pic_pts: i64,
    old_pts: i64,
    pts: i64,
    in_pts: i64,
    old_len: i32,
    start_x: i32,
    start_y: i32,
    dmin: f32,
    dmax: f32,
    xpos: i32,
    eof: bool,
    fifo: FltpFifo,
    pending: VecDeque<AVFrame>,
    // showspectrumpic accumulation
    stored: Vec<Vec<Vec<f32>>>,
    pub samples: u64,
    pic_done: bool,
    configured: bool,
    pub logs: Vec<String>,
}

impl ShowSpectrumFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_impl(args, false)
    }

    pub fn parse_pic(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_impl(args, true)
    }

    fn parse_impl(args: &str, single_pic: bool) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_VIDEO,
                &[
                    rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P,
                    rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P,
                    rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P,
                ],
            )],
            single_pic,
            out_format: None,
            w: if single_pic { 4096 } else { 640 },
            h: if single_pic { 2048 } else { 512 },
            rate_str: "auto".to_string(),
            sliding: SHOWSPECTRUM_SLIDE_REPLACE,
            mode: SHOWSPECTRUM_COMBINED,
            color_mode: if single_pic {
                SHOWSPECTRUM_COLOR_INTENSITY
            } else {
                SHOWSPECTRUM_COLOR_CHANNEL
            },
            scale: if single_pic {
                SHOWSPECTRUM_SCALE_LOG
            } else {
                SHOWSPECTRUM_SCALE_SQRT
            },
            fscale: SHOWSPECTRUM_FSCALE_LIN,
            saturation: 1.0,
            win_func: WFUNC_HANNING,
            orientation: SHOWSPECTRUM_ORIENT_VERTICAL,
            overlap: 0.0,
            gain: 1.0,
            data: SHOWSPECTRUM_DATA_MAGNITUDE,
            rotation: 0.0,
            start: 0,
            stop: 0,
            legend: single_pic,
            drange: 120.0,
            limit: 0.0,
            opacity_factor: 1.0,
            sample_rate: 0,
            channels: 0,
            nb_display_channels: 0,
            layout: AVChannelLayout::default(),
            in_time_base: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            auto_frame_rate: AVRational::new(0, 1),
            frame_rate: AVRational::new(0, 1),
            out_w: 0,
            out_h: 0,
            channel_width: 0,
            channel_height: 0,
            fft_size: 0,
            win_size: 0,
            buf_size: 0,
            hop_size: 0,
            win_scale: 0.0,
            fft: Vec::new(),
            ifft: Vec::new(),
            fft_in: Vec::new(),
            fft_data: Vec::new(),
            fft_scratch: Vec::new(),
            magnitudes: Vec::new(),
            phases: Vec::new(),
            color_buffer: Vec::new(),
            combine_buffer: Vec::new(),
            window_func_lut: Vec::new(),
            in_frame: Vec::new(),
            out_pic: Vec::new(),
            out_pic_pts: i64::MIN,
            old_pts: i64::MIN,
            pts: 0,
            in_pts: 0,
            old_len: 0,
            start_x: 0,
            start_y: 0,
            dmin: 0.0,
            dmax: 0.0,
            xpos: 0,
            eof: false,
            fifo: FltpFifo::new(0),
            pending: VecDeque::new(),
            stored: Vec::with_capacity(SHOWSPECTRUM_DEFAULT_LENGTH),
            samples: 0,
            pic_done: false,
            configured: false,
            logs: Vec::new(),
        });
        let positional: Vec<&str> = if single_pic {
            vec![
                "size", "mode", "color", "scale", "fscale", "saturation", "win_func",
                "orientation", "gain", "legend", "rotation", "start", "stop", "drange",
                "limit", "opacity",
            ]
        } else {
            vec![
                "size", "slide", "mode", "color", "scale", "fscale", "saturation",
                "win_func", "orientation", "overlap", "gain", "data", "rotation", "start",
                "stop", "fps", "legend", "drange", "limit", "opacity",
            ]
        };
        let color_names: &[(&str, i64)] = &[
            ("channel", 0),
            ("intensity", 1),
            ("rainbow", 2),
            ("moreland", 3),
            ("nebulae", 4),
            ("fire", 5),
            ("fiery", 6),
            ("fruit", 7),
            ("cool", 8),
            ("magma", 9),
            ("green", 10),
            ("viridis", 11),
            ("plasma", 12),
            ("cividis", 13),
            ("terrain", 14),
        ];
        let scale_names: &[(&str, i64)] = &[
            ("lin", 0),
            ("sqrt", 1),
            ("cbrt", 2),
            ("log", 3),
            ("4thrt", 4),
            ("5thrt", 5),
        ];
        walk_opts(args, &positional, |key, val| match key {
            "size" | "s" => {
                let (w, h) = av_parse_video_size(&strip_quotes(val))?;
                s.w = w;
                s.h = h;
                Ok(())
            }
            "slide" if !single_pic => {
                s.sliding = parse_int_named(
                    val,
                    &[
                        ("replace", 0),
                        ("scroll", 1),
                        ("fullframe", 2),
                        ("rscroll", 3),
                        ("lreplace", 4),
                    ],
                    0.0,
                    4.0,
                )? as i32;
                Ok(())
            }
            "mode" => {
                s.mode = parse_int_named(
                    val,
                    &[("combined", 0), ("separate", 1)],
                    0.0,
                    1.0,
                )? as i32;
                Ok(())
            }
            "color" => {
                s.color_mode = parse_int_named(val, color_names, 0.0, 14.0)? as i32;
                Ok(())
            }
            "scale" => {
                s.scale = parse_int_named(val, scale_names, 0.0, 5.0)? as i32;
                Ok(())
            }
            "fscale" => {
                s.fscale = parse_int_named(
                    val,
                    &[("lin", 0), ("log", 1)],
                    0.0,
                    1.0,
                )? as i32;
                Ok(())
            }
            "saturation" => {
                s.saturation = parse_float_opt(val, -10.0, 10.0)?;
                Ok(())
            }
            "win_func" => {
                s.win_func = parse_window_func_opt(val)?;
                Ok(())
            }
            "orientation" => {
                s.orientation = parse_int_named(
                    val,
                    &[("vertical", 0), ("horizontal", 1)],
                    0.0,
                    1.0,
                )? as i32;
                Ok(())
            }
            "overlap" if !single_pic => {
                s.overlap = parse_float_opt(val, 0.0, 1.0)?;
                Ok(())
            }
            "gain" => {
                s.gain = parse_float_opt(val, 0.0, 128.0)?;
                Ok(())
            }
            "data" if !single_pic => {
                s.data = parse_int_named(
                    val,
                    &[("magnitude", 0), ("phase", 1), ("uphase", 2)],
                    0.0,
                    2.0,
                )? as i32;
                Ok(())
            }
            "rotation" => {
                s.rotation = parse_float_opt(val, -1.0, 1.0)?;
                Ok(())
            }
            "start" => {
                s.start = parse_int_opt(val, 0.0, f64::from(i32::MAX))? as i32;
                Ok(())
            }
            "stop" => {
                s.stop = parse_int_opt(val, 0.0, f64::from(i32::MAX))? as i32;
                Ok(())
            }
            "fps" if !single_pic => {
                s.rate_str = strip_quotes(val);
                Ok(())
            }
            "legend" => {
                s.legend = parse_bool_opt(val)?;
                Ok(())
            }
            "drange" => {
                s.drange = parse_float_opt(val, 10.0, 200.0)?;
                Ok(())
            }
            "limit" => {
                s.limit = parse_float_opt(val, -100.0, 100.0)?;
                Ok(())
            }
            "opacity" => {
                s.opacity_factor = parse_float_opt(val, 0.0, 10.0)?;
                Ok(())
            }
            _ => Err(EINVAL),
        })?;
        Ok(s)
    }

    fn effective_out_format(&self) -> i32 {
        self.out_format
            .unwrap_or(rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P)
    }

    fn has_alpha(&self) -> bool {
        self.effective_out_format() == rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P
    }

    fn get_time(seconds: f32, x: i32) -> String {
        if x == 0 {
            "0".to_string()
        } else if f64::from(seconds).log10() > 6.0 {
            format!("{:.2}h", seconds / (60.0f32 * 60.0f32))
        } else if f64::from(seconds).log10() > 3.0 {
            format!("{:.2}m", seconds / 60.0f32)
        } else {
            format!("{:.2}s", seconds)
        }
    }

    fn log_scale(bin: f32, bmin: f32, bmax: f32, min: f32, max: f32) -> f32 {
        (((bin - bmin) / (bmax - bmin)) * (max.log2() - min.log2()) + min.log2()).exp2()
    }

    fn get_hz(bin: f32, bmax: f32, min: f32, max: f32, fscale: i32) -> f32 {
        match fscale {
            SHOWSPECTRUM_FSCALE_LIN => min + (bin / bmax) * (max - min),
            SHOWSPECTRUM_FSCALE_LOG => min + Self::log_scale(bin, 0.0, bmax, 20.0, max - min),
            _ => 0.0,
        }
    }

    fn inv_log_scale(bin: f32, _bmin: f32, bmax: f32, min: f32, max: f32) -> f32 {
        (min * ((bin * (max.log2() - 20.0f32.log2())) / bmax).exp2() + min) * bmax / max
    }

    fn bin_pos(bin: i32, num_bins: i32, min: f32, max: f32) -> f32 {
        Self::inv_log_scale(bin as f32, 0.0, num_bins as f32, 20.0, max - min)
    }

    fn color_range(&self, ch: i32) -> (f32, f32, f32) {
        let (yf, mut uf, mut vf);
        if self.mode == SHOWSPECTRUM_COMBINED {
            yf = 256.0f32 / self.nb_display_channels as f32;
            match self.color_mode {
                SHOWSPECTRUM_COLOR_CHANNEL => {
                    uf = yf * std::f32::consts::PI;
                    vf = yf * std::f32::consts::PI;
                }
                _ => {
                    uf = yf;
                    vf = yf;
                }
            }
        } else {
            yf = 256.0f32;
            uf = 256.0f32;
            vf = 256.0f32;
        }

        if self.color_mode == SHOWSPECTRUM_COLOR_CHANNEL {
            if self.nb_display_channels > 1 {
                let arg = ((2.0 * std::f64::consts::PI * f64::from(ch))
                    / f64::from(self.nb_display_channels)
                    + std::f64::consts::PI * f64::from(self.rotation)) as f32;
                uf *= 0.5f32 * arg.sin();
                let arg2 = ((2.0 * std::f64::consts::PI * f64::from(ch))
                    / f64::from(self.nb_display_channels)
                    + std::f64::consts::PI * f64::from(self.rotation)) as f32;
                vf *= 0.5f32 * arg2.cos();
            } else {
                let arg = (std::f64::consts::PI * f64::from(self.rotation)) as f32;
                uf *= 0.5f32 * arg.sin();
                let arg2 = (std::f64::consts::PI * f64::from(self.rotation)
                    + std::f64::consts::FRAC_PI_2) as f32;
                vf *= 0.5f32 * arg2.cos();
            }
        } else {
            let arg = (std::f64::consts::PI * f64::from(self.rotation)) as f32;
            uf += uf * arg.sin();
            let arg2 = (std::f64::consts::PI * f64::from(self.rotation)
                + std::f64::consts::FRAC_PI_2) as f32;
            vf += vf * arg2.cos();
        }
        uf *= self.saturation;
        vf *= self.saturation;
        (yf, uf, vf)
    }

    fn pick_color(&self, yf: f32, uf: f32, vf: f32, a: f32, out: &mut [f32; 4]) {
        let af = self.opacity_factor * 255.0f32;
        if self.color_mode > SHOWSPECTRUM_COLOR_CHANNEL {
            let cm = self.color_mode as usize;
            let tbl = &COLOR_TABLE[cm];
            let mut i = 1usize;
            while i < 8 - 1 {
                if tbl[i].0 >= a {
                    break;
                }
                i += 1;
            }
            let (y, u, v) = if a <= tbl[i - 1].0 {
                (tbl[i - 1].1, tbl[i - 1].2, tbl[i - 1].3)
            } else if a >= tbl[i].0 {
                (tbl[i].1, tbl[i].2, tbl[i].3)
            } else {
                let start = tbl[i - 1].0;
                let end = tbl[i].0;
                let lerpfrac = (a - start) / (end - start);
                (
                    tbl[i - 1].1 * (1.0f32 - lerpfrac) + tbl[i].1 * lerpfrac,
                    tbl[i - 1].2 * (1.0f32 - lerpfrac) + tbl[i].2 * lerpfrac,
                    tbl[i - 1].3 * (1.0f32 - lerpfrac) + tbl[i].3 * lerpfrac,
                )
            };
            out[0] = y * yf;
            out[1] = u * uf;
            out[2] = v * vf;
            out[3] = a * af;
        } else {
            out[0] = a * yf;
            out[1] = a * uf;
            out[2] = a * vf;
            out[3] = a * af;
        }
    }

    fn get_scale(&self, scale: i32, a: f32) -> f32 {
        let dmin = self.dmin;
        let dmax = self.dmax;
        let mut a = av_clipf(a, dmin, dmax);
        if scale != SHOWSPECTRUM_SCALE_LOG {
            a = (a - dmin) / (dmax - dmin);
        }
        match scale {
            SHOWSPECTRUM_SCALE_LIN => a,
            SHOWSPECTRUM_SCALE_SQRT => a.sqrt(),
            SHOWSPECTRUM_SCALE_CBRT => a.cbrt(),
            SHOWSPECTRUM_SCALE_FOURTHRT => a.sqrt().sqrt(),
            SHOWSPECTRUM_SCALE_FIFTHRT => a.powf(0.2f32),
            SHOWSPECTRUM_SCALE_LOG => {
                (self.drange - self.limit + a.log10() * 20.0f32) / self.drange
            }
            _ => a,
        }
    }

    fn get_iscale(&self, scale: i32, a: f32) -> f32 {
        let dmin = self.dmin;
        let dmax = self.dmax;
        let mut a = a;
        match scale {
            SHOWSPECTRUM_SCALE_LIN => {}
            SHOWSPECTRUM_SCALE_SQRT => a = a * a,
            SHOWSPECTRUM_SCALE_CBRT => a = a * a * a,
            SHOWSPECTRUM_SCALE_FOURTHRT => a = a * a * a * a,
            SHOWSPECTRUM_SCALE_FIFTHRT => a = a * a * a * a * a,
            SHOWSPECTRUM_SCALE_LOG => {
                let inner = a * self.drange - self.drange + self.limit;
                let arg = (std::f64::consts::LN_10 * f64::from(inner) / 20.0) as f32;
                a = arg.exp();
            }
            _ => {}
        }
        if scale != SHOWSPECTRUM_SCALE_LOG {
            a = a * (dmax - dmin) + dmin;
        }
        a
    }

    fn get_value(&self, ch: usize, y: usize) -> f32 {
        let a = match self.data {
            SHOWSPECTRUM_DATA_MAGNITUDE => self.magnitudes[ch][y],
            SHOWSPECTRUM_DATA_PHASE | SHOWSPECTRUM_DATA_UPHASE => self.phases[ch][y],
            _ => 0.0,
        };
        av_clipf(self.get_scale(self.scale, a), 0.0, 1.0)
    }

    fn draw_text(&mut self, x: i32, y: i32, txt: &str, o: bool) {
        let w = self.out_w.max(0) as usize;
        let h = self.out_h.max(0) as usize;
        let alpha = self.has_alpha();
        let font = avpriv_cga_font_get();
        for (i, ch) in txt.bytes().enumerate() {
            let ch = ch as usize;
            if o {
                for char_y in (0..8).rev() {
                    let mut row = y + i as i32 * 10;
                    for mask_i in 0..8 {
                        let mask = 0x80u8 >> mask_i;
                        if font[ch * 8 + 7 - char_y] & mask != 0 {
                            plane_invert(&mut self.out_pic[0], w, h, x + char_y as i32, row);
                        }
                        row += 1;
                    }
                }
            } else {
                for char_y in 0..8 {
                    for mask_i in 0..8 {
                        let mask = 0x80u8 >> mask_i;
                        if font[ch * 8 + char_y] & mask != 0 {
                            let px = x + i as i32 * 8 + mask_i as i32;
                            plane_invert(&mut self.out_pic[0], w, h, px, y + char_y as i32);
                        }
                    }
                }
            }
        }
        if alpha {
            for (i, _ch) in txt.bytes().enumerate() {
                if o {
                    for _char_y in (0..8).rev() {
                        let mut row = y + i as i32 * 10;
                        for _mask_i in 0..8 {
                            for k in 0..8 {
                                plane_set(&mut self.out_pic[3], w, h, x + k, row, 255);
                            }
                            row += 1;
                        }
                    }
                } else {
                    for char_y in 0..8 {
                        for mask_i in 0..8 {
                            plane_set(
                                &mut self.out_pic[3],
                                w,
                                h,
                                x + i as i32 * 8 + mask_i as i32,
                                y + char_y as i32,
                                255,
                            );
                        }
                    }
                }
            }
        }
    }

    fn draw_legend(&mut self, samples: u64, layout: &AVChannelLayout) {
        let ow = self.out_w as usize;
        let oh = self.out_h as usize;
        let sz = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.w
        } else {
            self.h
        };
        let multi = self.mode == SHOWSPECTRUM_SEPARATE
            && self.color_mode == SHOWSPECTRUM_COLOR_CHANNEL;
        let spp = samples as f32 / sz as f32;
        let chlayout_str = layout.describe();
        let text = format!("{} Hz | {}", self.sample_rate, chlayout_str);
        self.draw_text(2, self.out_h - 10, "CREATED BY LIBAVFILTER", false);
        let tx = self.out_w - 2 - text.len() as i32 * 10;
        self.draw_text(tx, self.out_h - 10, &text, false);
        if self.stop != 0 {
            let text = format!("Zoom: {} Hz - {} Hz", self.start, self.stop);
            let tx = self.out_w - 2 - text.len() as i32 * 10;
            self.draw_text(tx, 3, &text, false);
        }

        for x in 0..self.w + 1 {
            plane_set(
                &mut self.out_pic[0],
                ow,
                oh,
                self.start_x - 1 + x,
                self.start_y - 1,
                200,
            );
        }
        for x in 0..self.w + 1 {
            plane_set(
                &mut self.out_pic[0],
                ow,
                oh,
                self.start_x - 1 + x,
                self.start_y + self.h,
                200,
            );
        }
        for y in 0..self.h + 2 {
            plane_set(
                &mut self.out_pic[0],
                ow,
                oh,
                self.start_x - 1,
                y + self.start_y - 1,
                200,
            );
            plane_set(
                &mut self.out_pic[0],
                ow,
                oh,
                self.start_x + self.w,
                y + self.start_y - 1,
                200,
            );
        }

        let mut x_var: i32 = 0;
        if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            let h = if self.mode == SHOWSPECTRUM_SEPARATE {
                self.h / self.nb_display_channels
            } else {
                self.h
            };
            let hh = if self.mode == SHOWSPECTRUM_SEPARATE {
                -(self.h % self.nb_display_channels) + 1
            } else {
                1
            };
            let nch = if self.mode == SHOWSPECTRUM_SEPARATE {
                self.nb_display_channels
            } else {
                1
            };
            for ch in 0..nch {
                let mut y = 0i32;
                while y < h {
                    let row = self.start_y + h * (ch + 1) - y - hh;
                    plane_set(&mut self.out_pic[0], ow, oh, self.start_x - 2, row, 200);
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + self.w + 1,
                        row,
                        200,
                    );
                    y += 20;
                }
                let mut y = 0i32;
                while y < h {
                    let row = self.start_y + h * (ch + 1) - y - hh;
                    plane_set(&mut self.out_pic[0], ow, oh, self.start_x - 3, row, 200);
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + self.w + 2,
                        row,
                        200,
                    );
                    y += 40;
                }
                let mut x = 0i32;
                while x < self.w {
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + x,
                        self.start_y - 2,
                        200,
                    );
                    x += 40;
                }
                let mut x = 0i32;
                while x < self.w {
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + x,
                        self.start_y - 3,
                        200,
                    );
                    x += 80;
                }
                let mut x = 0i32;
                while x < self.w {
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + x,
                        self.h + self.start_y + 1,
                        200,
                    );
                    x += 40;
                }
                let mut x = 0i32;
                while x < self.w {
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + x,
                        self.h + self.start_y + 2,
                        200,
                    );
                    x += 80;
                }
                let mut y = 0i32;
                while y < h {
                    let range = if self.stop != 0 {
                        (self.stop - self.start) as f32
                    } else {
                        (self.sample_rate / 2) as f32
                    };
                    let hertz = Self::get_hz(
                        y as f32,
                        h as f32,
                        self.start as f32,
                        self.start as f32 + range,
                        self.fscale,
                    );
                    let units = if hertz == 0.0 {
                        "DC".to_string()
                    } else {
                        format!("{hertz:.2}")
                    };
                    self.draw_text(
                        self.start_x - 8 * units.len() as i32 - 4,
                        h * (ch + 1) + self.start_y - y - 4 - hh,
                        &units,
                        false,
                    );
                    y += 40;
                }
            }
            if self.single_pic {
                let mut x = 0i32;
                while x < self.w {
                    let seconds = x as f32 * spp / self.sample_rate as f32;
                    let units = Self::get_time(seconds, x);
                    self.draw_text(
                        self.start_x + x - 4 * units.len() as i32,
                        self.h + self.start_y + 6,
                        &units,
                        false,
                    );
                    self.draw_text(
                        self.start_x + x - 4 * units.len() as i32,
                        self.start_y - 12,
                        &units,
                        false,
                    );
                    x += 80;
                }
            }
            self.draw_text(self.out_w / 2 - 4 * 4, self.out_h - self.start_y / 2, "TIME", false);
            self.draw_text(
                self.start_x / 7,
                self.out_h / 2 - 14 * 4,
                "FREQUENCY (Hz)",
                true,
            );
        } else {
            let w = if self.mode == SHOWSPECTRUM_SEPARATE {
                self.w / self.nb_display_channels
            } else {
                self.w
            };
            let mut y = 0i32;
            while y < self.h {
                plane_set(
                    &mut self.out_pic[0],
                    ow,
                    oh,
                    self.start_x - 2,
                    self.start_y + y,
                    200,
                );
                plane_set(
                    &mut self.out_pic[0],
                    ow,
                    oh,
                    self.start_x + self.w + 1,
                    self.start_y + y,
                    200,
                );
                y += 20;
            }
            let mut y = 0i32;
            while y < self.h {
                plane_set(
                    &mut self.out_pic[0],
                    ow,
                    oh,
                    self.start_x - 3,
                    self.start_y + y,
                    200,
                );
                plane_set(
                    &mut self.out_pic[0],
                    ow,
                    oh,
                    self.start_x + self.w + 2,
                    self.start_y + y,
                    200,
                );
                y += 40;
            }
            let nch = if self.mode == SHOWSPECTRUM_SEPARATE {
                self.nb_display_channels
            } else {
                1
            };
            for ch in 0..nch {
                let mut x = 0i32;
                while x < w {
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + x + w * ch,
                        self.start_y - 2,
                        200,
                    );
                    x += 40;
                }
                let mut x = 0i32;
                while x < w {
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + x + w * ch,
                        self.start_y - 3,
                        200,
                    );
                    x += 80;
                }
                let mut x = 0i32;
                while x < w {
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + x + w * ch,
                        self.h + self.start_y + 1,
                        200,
                    );
                    x += 40;
                }
                let mut x = 0i32;
                while x < w {
                    plane_set(
                        &mut self.out_pic[0],
                        ow,
                        oh,
                        self.start_x + x + w * ch,
                        self.h + self.start_y + 2,
                        200,
                    );
                    x += 80;
                }
                let mut x = 0i32;
                while x < w - 79 {
                    let range = if self.stop != 0 {
                        (self.stop - self.start) as f32
                    } else {
                        (self.sample_rate / 2) as f32
                    };
                    let hertz = Self::get_hz(
                        x as f32,
                        w as f32,
                        self.start as f32,
                        self.start as f32 + range,
                        self.fscale,
                    );
                    let units = if hertz == 0.0 {
                        "DC".to_string()
                    } else {
                        format!("{hertz:.2}")
                    };
                    self.draw_text(
                        self.start_x - 4 * units.len() as i32 + x + w * ch,
                        self.start_y - 12,
                        &units,
                        false,
                    );
                    self.draw_text(
                        self.start_x - 4 * units.len() as i32 + x + w * ch,
                        self.h + self.start_y + 6,
                        &units,
                        false,
                    );
                    x += 80;
                }
                x_var = x;
            }
            if self.single_pic {
                let mut y = 0i32;
                while y < self.h {
                    let seconds = y as f32 * spp / self.sample_rate as f32;
                    let units = Self::get_time(seconds, x_var);
                    self.draw_text(
                        self.start_x - 8 * units.len() as i32 - 4,
                        self.start_y + y - 4,
                        &units,
                        false,
                    );
                    y += 40;
                }
            }
            self.draw_text(
                self.start_x / 7,
                self.out_h / 2 - 4 * 4,
                "TIME",
                true,
            );
            self.draw_text(
                self.out_w / 2 - 14 * 4,
                self.out_h - self.start_y / 2,
                "FREQUENCY (Hz)",
                false,
            );
        }

        let nch = if multi {
            self.nb_display_channels
        } else {
            1
        };
        for ch in 0..nch {
            let h = if multi {
                self.h / self.nb_display_channels
            } else {
                self.h
            };
            for y in 0..h {
                let mut out = [0.0f32, 127.5, 127.5, 0.0];
                let nchn = if self.mode == SHOWSPECTRUM_SEPARATE {
                    1
                } else {
                    self.nb_display_channels
                };
                for chn in 0..nchn {
                    let channel = if multi {
                        self.nb_display_channels - ch - 1
                    } else {
                        chn
                    };
                    let (yf, uf, vf) = self.color_range(channel);
                    let mut lout = [0.0f32; 4];
                    self.pick_color(yf, uf, vf, y as f32 / h as f32, &mut lout);
                    out[0] += lout[0];
                    out[1] += lout[1];
                    out[2] += lout[2];
                    out[3] += lout[3];
                }
                let row = self.start_y + h * (ch + 1) - y - 1;
                let col = self.w + self.start_x + 20;
                for k in 0..10 {
                    plane_set(&mut self.out_pic[0], ow, oh, col + k, row, clip_u8_i(out[0] as i32));
                    plane_set(&mut self.out_pic[1], ow, oh, col + k, row, clip_u8_i(out[1] as i32));
                    plane_set(&mut self.out_pic[2], ow, oh, col + k, row, clip_u8_i(out[2] as i32));
                    if self.has_alpha() {
                        plane_set(&mut self.out_pic[3], ow, oh, col + k, row, clip_u8_i(out[3] as i32));
                    }
                }
            }
            if ch == 0 {
                let mut y = 0i32;
                while y < h + 5 {
                    let a = av_clipf(1.0f32 - y as f32 / (h as f32 - 1.0), 0.0, 1.0);
                    let value = if self.scale == SHOWSPECTRUM_SCALE_LOG {
                        self.get_iscale(self.scale, a).log10() * 20.0f32
                    } else {
                        self.get_iscale(self.scale, a)
                    };
                    let fmt = if self.scale == SHOWSPECTRUM_SCALE_LOG {
                        format!("{value:.0}")
                    } else {
                        format!("{value:.3}")
                    };
                    self.draw_text(self.w + self.start_x + 35, self.start_y + y - 3, &fmt, false);
                    y += 25;
                }
            }
        }
        if self.scale == SHOWSPECTRUM_SCALE_LOG {
            self.draw_text(
                self.w + self.start_x + 22,
                self.start_y + self.h + 20,
                "dBFS",
                false,
            );
        }
    }

    fn config_output(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let channels = channels_of(&AVFrame::new(), link);
        if channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.channels = channels;
        self.sample_rate = link.sample_rate;
        self.layout = channel_layout_from_link(link);
        self.in_time_base = link.time_base;

        let dmax_arg = f64::from(self.limit) * std::f64::consts::LN_10 / 20.0;
        self.dmax = (dmax_arg as f32).exp();
        let dmin_arg = f64::from(self.limit - self.drange) * std::f64::consts::LN_10 / 20.0;
        self.dmin = (dmin_arg as f32).exp();

        self.stop = self.stop.min(self.sample_rate / 2);
        if (self.stop != 0 || self.start != 0) && self.stop <= self.start {
            self.logs
                .push("Stop frequency should be greater than start.".to_string());
            return Err(EINVAL);
        }

        self.out_w = self.w;
        self.out_h = self.h;
        self.start_x = 0;
        self.start_y = 0;
        if self.legend {
            self.start_x =
                ((f64::from(self.sample_rate).log10() + 1.0) * 25.0) as i32;
            self.start_y = 64;
            self.out_w += self.start_x * 2;
            self.out_h += self.start_y * 2;
        }

        let h = if self.mode == SHOWSPECTRUM_COMBINED
            || self.orientation == SHOWSPECTRUM_ORIENT_HORIZONTAL
        {
            self.h
        } else {
            self.h / self.channels as i32
        };
        let w = if self.mode == SHOWSPECTRUM_COMBINED
            || self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL
        {
            self.w
        } else {
            self.w / self.channels as i32
        };
        self.channel_height = h;
        self.channel_width = w;

        let fft_size = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            h * 2
        } else {
            w * 2
        };
        self.win_size = fft_size;
        let align = rustmpeg_util::av_cpu_max_align().max(1) as i32;
        let raw_buf = self.win_size << usize::from(self.stop != 0);
        self.buf_size = (raw_buf + align - 1) / align * align;

        if fft_size != self.fft_size {
            self.fft_size = fft_size;
            self.nb_display_channels = self.channels as i32;
            let tx_len = fft_size << usize::from(self.stop != 0);
            self.fft.clear();
            self.ifft.clear();
            for _ in 0..self.nb_display_channels {
                self.fft.push(Fft32::new(tx_len as usize, false)?);
                if self.stop != 0 {
                    self.ifft.push(Fft32::new(tx_len as usize, true)?);
                }
            }
            let mlen = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
                self.h as usize
            } else {
                self.w as usize
            };
            self.magnitudes = vec![vec![0.0f32; mlen]; self.nb_display_channels as usize];
            self.phases = vec![vec![0.0f32; mlen]; self.nb_display_channels as usize];
            let clen = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
                self.h as usize * 4
            } else {
                self.w as usize * 4
            };
            self.color_buffer =
                vec![vec![0.0f32; clen]; self.nb_display_channels as usize];
            self.fft_in = vec![
                vec![Cpx::default(); self.buf_size as usize];
                self.nb_display_channels as usize
            ];
            self.fft_data = vec![
                vec![Cpx::default(); self.buf_size as usize];
                self.nb_display_channels as usize
            ];
            self.fft_scratch = vec![
                vec![Cpx::default(); self.buf_size as usize];
                self.nb_display_channels as usize
            ];
            self.window_func_lut = vec![0.0f32; self.win_size as usize];
            let mut overlap = 0.0f32;
            generate_window_func(
                &mut self.window_func_lut,
                self.win_size as usize,
                self.win_func,
                &mut overlap,
            );
            if self.overlap == 1.0 {
                self.overlap = overlap;
            }
            self.hop_size =
                ((1.0f32 - self.overlap) * self.win_size as f32) as i32;
            if self.hop_size < 1 {
                self.logs
                    .push(format!("overlap {} too big", format_f(f64::from(self.overlap))));
                return Err(EINVAL);
            }
            let mut ws = 0.0f64;
            for i in 0..self.win_size as usize {
                ws += (self.window_func_lut[i] * self.window_func_lut[i]) as f64;
            }
            self.win_scale = (1.0f32 / (ws as f32).sqrt()) as f64;

            let ow = self.out_w.max(0) as usize;
            let oh = self.out_h.max(0) as usize;
            let mut y_plane = vec![0u8; ow * oh];
            let u_plane = vec![128u8; ow * oh];
            let v_plane = vec![128u8; ow * oh];
            let a_plane = vec![0u8; ow * oh];
            if self.stop != 0 {
                // stop (zoom) keeps the same black background
                y_plane.fill(0);
            }
            self.out_pic = vec![y_plane, u_plane, v_plane, a_plane];
            if !self.single_pic && self.legend {
                let lay = self.layout.clone();
                self.draw_legend(0, &lay);
            }
        }

        if (self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL && self.xpos >= self.w)
            || (self.orientation == SHOWSPECTRUM_ORIENT_HORIZONTAL && self.xpos >= self.h)
        {
            self.xpos = 0;
        }
        if self.sliding == SHOWSPECTRUM_SLIDE_LREPLACE {
            if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
                self.xpos = self.w - 1;
            }
            if self.orientation == SHOWSPECTRUM_ORIENT_HORIZONTAL {
                self.xpos = self.h - 1;
            }
        }

        self.auto_frame_rate = av_make_q(self.sample_rate, self.hop_size);
        if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL
            && self.sliding == SHOWSPECTRUM_SLIDE_FULLFRAME
        {
            self.auto_frame_rate =
                rustmpeg_util::av_mul_q(self.auto_frame_rate, av_make_q(1, self.w));
        }
        if self.orientation == SHOWSPECTRUM_ORIENT_HORIZONTAL
            && self.sliding == SHOWSPECTRUM_SLIDE_FULLFRAME
        {
            self.auto_frame_rate =
                rustmpeg_util::av_mul_q(self.auto_frame_rate, av_make_q(1, self.h));
        }
        if !self.single_pic && self.rate_str != "auto" {
            self.frame_rate = av_parse_video_rate(&self.rate_str)?;
        } else if self.single_pic {
            self.frame_rate = av_make_q(1, 1);
        } else {
            self.frame_rate = self.auto_frame_rate;
        }
        self.out_time_base = av_inv_q(self.frame_rate);

        let cblen = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.h as usize * 4
        } else {
            self.w as usize * 4
        };
        self.combine_buffer = vec![0.0f32; cblen];
        self.in_frame = vec![vec![0.0f32; self.win_size as usize]; self.channels];
        self.fifo = FltpFifo::new(self.channels);
        self.old_pts = i64::MIN;
        self.pts = 0;
        self.in_pts = 0;
        self.old_len = 0;
        self.configured = true;
        Ok(())
    }

    fn run_channel_fft(&mut self, ch: usize, p: &[f32]) {
        let n = self.win_size as usize;
        let hop = self.hop_size as usize;
        self.in_frame[ch].copy_within(hop..n, 0);
        let ns = p.len().min(hop);
        for i in 0..ns {
            self.in_frame[ch][n - hop + i] = p[i];
        }
        for i in ns..hop {
            self.in_frame[ch][n - hop + i] = 0.0;
        }

        if self.stop != 0 {
            let mut f = std::mem::take(&mut self.fft_in[ch]);
            let mut g = std::mem::take(&mut self.fft_data[ch]);
            let mut h = std::mem::take(&mut self.fft_scratch[ch]);
            let l = self.buf_size as usize;
            let m = n / 2;
            for i in 0..n {
                g[i] = Cpx {
                    re: self.in_frame[ch][i] * self.window_func_lut[i],
                    im: 0.0,
                };
            }
            let phi = (2.0f64 * std::f64::consts::PI * f64::from(self.stop - self.start)
                / f64::from(self.sample_rate)
                / (m as f64 - 1.0)) as f32;
            let theta = (2.0f64 * std::f64::consts::PI * f64::from(self.start)
                / f64::from(self.sample_rate)) as f32;
            for i in 0..m {
                let k = (i * i) as f32 / 2.0f32 * phi;
                h[i] = Cpx {
                    re: k.cos(),
                    im: k.sin(),
                };
            }
            for i in m..l {
                h[i] = Cpx::default();
            }
            for i in (l - n)..l {
                let d = (l - i) as f32;
                let k = d * d / 2.0f32 * phi;
                h[i] = Cpx {
                    re: k.cos(),
                    im: k.sin(),
                };
            }
            for i in n..l {
                g[i] = Cpx::default();
            }
            for i in 0..n {
                let psi = i as f32 * theta + (i * i) as f32 / 2.0f32 * phi;
                let c = psi.cos();
                let ss = -psi.sin();
                let a = c * g[i].re - ss * g[i].im;
                let b = ss * g[i].re + c * g[i].im;
                g[i] = Cpx { re: a, im: b };
            }
            f.copy_from_slice(&h);
            {
                let fft = &mut self.fft[ch];
                let mut tmp = vec![Cpx::default(); l];
                fft.run(&f, &mut tmp);
                h = tmp;
            }
            f.copy_from_slice(&g);
            {
                let fft = &mut self.fft[ch];
                let mut tmp = vec![Cpx::default(); l];
                fft.run(&f, &mut tmp);
                g = tmp;
            }
            for i in 0..l {
                let c = g[i].re;
                let ss = g[i].im;
                let a = c * h[i].re - ss * h[i].im;
                let b = ss * h[i].re + c * h[i].im;
                g[i] = Cpx {
                    re: a / l as f32,
                    im: b / l as f32,
                };
            }
            f.copy_from_slice(&g);
            {
                let ifft = &mut self.ifft[ch];
                let mut tmp = vec![Cpx::default(); l];
                ifft.run(&f, &mut tmp);
                g = tmp;
            }
            for k in 0..m {
                let psi = (k * k) as f32 / 2.0f32 * phi;
                let c = psi.cos();
                let ss = -psi.sin();
                let a = c * g[k].re - ss * g[k].im;
                let b = ss * g[k].re + c * g[k].im;
                g[k] = Cpx { re: a, im: b };
            }
            self.fft_in[ch] = f;
            self.fft_data[ch] = g;
            self.fft_scratch[ch] = h;
        } else {
            let mut f = std::mem::take(&mut self.fft_in[ch]);
            let mut g = std::mem::take(&mut self.fft_data[ch]);
            for i in 0..n {
                f[i] = Cpx {
                    re: self.in_frame[ch][i] * self.window_func_lut[i],
                    im: 0.0,
                };
            }
            self.fft[ch].run(&f, &mut g);
            self.fft_in[ch] = f;
            self.fft_data[ch] = g;
        }
    }

    fn calc_channel_magnitudes(&mut self) {
        let w = self.win_scale
            * if self.scale == SHOWSPECTRUM_SCALE_LOG {
                self.win_scale
            } else {
                1.0
            };
        let f = (f64::from(self.gain) * w) as f32;
        let h = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.h as usize
        } else {
            self.w as usize
        };
        for ch in 0..self.nb_display_channels as usize {
            for y in 0..h {
                let re = self.fft_data[ch][y].re;
                let im = self.fft_data[ch][y].im;
                self.magnitudes[ch][y] = re.hypot(im) * f;
            }
        }
    }

    fn calc_channel_phases(&mut self) {
        let h = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.h as usize
        } else {
            self.w as usize
        };
        for ch in 0..self.nb_display_channels as usize {
            for y in 0..h {
                let re = self.fft_data[ch][y].re;
                let im = self.fft_data[ch][y].im;
                let ph = im.atan2(re) as f64;
                self.phases[ch][y] =
                    ((ph / std::f64::consts::PI + 1.0) / 2.0) as f32;
            }
        }
    }

    fn unwrap(phases: &mut [f32], n: usize, tol: f32) -> (f32, f32) {
        let rng = 2.0f32 * std::f32::consts::PI;
        let mut prev_p = 0.0f32;
        let mut max = -f32::MAX;
        let mut min = f32::MAX;
        for i in 0..n {
            let next = if i + 1 < n { phases[i + 1] } else { 0.0 };
            let d = next - phases[i];
            let a = if d < tol { 1.0f32 } else { 0.0f32 };
            let b = if d > -tol { 1.0f32 } else { 0.0f32 };
            let p = (d.abs() / rng).ceil() * rng * (a - b);
            phases[i] += p + prev_p;
            prev_p += p;
            max = phases[i].max(max);
            min = phases[i].min(min);
        }
        (min, max)
    }

    fn calc_channel_uphases(&mut self) {
        let h = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.h as usize
        } else {
            self.w as usize
        };
        for ch in 0..self.nb_display_channels as usize {
            for y in 0..h {
                let re = self.fft_data[ch][y].re;
                let im = self.fft_data[ch][y].im;
                self.phases[ch][y] = im.atan2(re);
            }
            let (min, max) = Self::unwrap(&mut self.phases[ch], h, std::f32::consts::PI);
            let scale = 1.0f32 / (max - min + f32::MIN_POSITIVE);
            for y in 0..h {
                self.phases[ch][y] = ((self.phases[ch][y] - min) * scale).abs();
            }
        }
    }

    fn acalc_magnitudes(&mut self) {
        let w = self.win_scale
            * if self.scale == SHOWSPECTRUM_SCALE_LOG {
                self.win_scale
            } else {
                1.0
            };
        let f = (f64::from(self.gain) * w) as f32;
        let h = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.h as usize
        } else {
            self.w as usize
        };
        for ch in 0..self.nb_display_channels as usize {
            for y in 0..h {
                let re = self.fft_data[ch][y].re;
                let im = self.fft_data[ch][y].im;
                self.magnitudes[ch][y] += re.hypot(im) * f;
            }
        }
    }

    fn scale_magnitudes(&mut self, scale: f32) {
        let h = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.h as usize
        } else {
            self.w as usize
        };
        for ch in 0..self.nb_display_channels as usize {
            for y in 0..h {
                self.magnitudes[ch][y] *= scale;
            }
        }
    }

    fn clear_combine_buffer(&mut self, size: usize) {
        for y in 0..size {
            self.combine_buffer[4 * y] = 0.0;
            self.combine_buffer[4 * y + 1] = 127.5;
            self.combine_buffer[4 * y + 2] = 127.5;
            self.combine_buffer[4 * y + 3] = 0.0;
        }
    }

    fn snapshot_out(&self, pts: i64) -> AVFrame {
        let fmt = self.effective_out_format();
        let ow = self.out_w;
        let oh = self.out_h;
        let mut planes = Vec::new();
        for p in 0..3 {
            planes.push(self.out_pic[p].clone());
        }
        if fmt == rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P {
            planes.push(self.out_pic[3].clone());
        }
        let mut f = video_frame_planes(fmt, ow, oh, ow.max(0) as usize, planes);
        f.pts = pts;
        f.duration = 1;
        f.sample_aspect_ratio = AVRational::new(1, 1);
        f.color_range = 2; // AVCOL_RANGE_JPEG
        f
    }

    fn plot_spectrum_column(&mut self, fin_pts: i64) -> Option<AVFrame> {
        let z = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.h as usize
        } else {
            self.w as usize
        };
        self.clear_combine_buffer(z);

        let h_ch = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.channel_height
        } else {
            self.channel_width
        } as usize;
        for ch in 0..self.nb_display_channels as usize {
            let (yf, uf, vf) = self.color_range(ch as i32);
            if self.fscale == SHOWSPECTRUM_FSCALE_LIN {
                for y in 0..h_ch {
                    let row = if self.mode == SHOWSPECTRUM_COMBINED {
                        y
                    } else {
                        ch * h_ch + y
                    };
                    let a = self.get_value(ch, y);
                    let mut out = [0.0f32; 4];
                    self.pick_color(yf, uf, vf, a, &mut out);
                    let o = 4 * row;
                    if o + 4 <= self.color_buffer[ch].len() {
                        self.color_buffer[ch][o..o + 4].copy_from_slice(&out);
                    }
                }
            } else {
                for yy in 0..h_ch {
                    let range = if self.stop != 0 {
                        (self.stop - self.start) as f32
                    } else {
                        (self.sample_rate / 2) as f32
                    };
                    let pos = Self::bin_pos(
                        yy as i32,
                        h_ch as i32,
                        self.start as f32,
                        self.start as f32 + range,
                    );
                    let delta = pos - pos.floor();
                    let i0 = av_clip(pos as i32, 0, h_ch as i32 - 1) as usize;
                    let i1 = av_clip((pos + 1.0) as i32, 0, h_ch as i32 - 1) as usize;
                    let a0 = self.get_value(ch, i0);
                    let a1 = self.get_value(ch, i1);
                    let a = delta * a1 + (1.0f32 - delta) * a0;
                    let row = if self.mode == SHOWSPECTRUM_COMBINED {
                        yy
                    } else {
                        ch * h_ch + yy
                    };
                    let mut out = [0.0f32; 4];
                    self.pick_color(yf, uf, vf, a, &mut out);
                    let o = 4 * row;
                    if o + 4 <= self.color_buffer[ch].len() {
                        self.color_buffer[ch][o..o + 4].copy_from_slice(&out);
                    }
                }
            }
        }

        for y in 0..z * 4 {
            for x in 0..self.nb_display_channels as usize {
                self.combine_buffer[y] += self.color_buffer[x][y];
            }
        }

        let alpha = self.has_alpha();
        let ow = self.out_w.max(0) as usize;
        let oh = self.out_h.max(0) as usize;
        let planes = if alpha { 4 } else { 3 };
        if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            if self.sliding == SHOWSPECTRUM_SLIDE_SCROLL {
                for plane in 0..planes {
                    for y in 0..self.h as usize {
                        let row = (y as i32 + self.start_y) as usize;
                        let base = row * ow + self.start_x as usize;
                        if self.w >= 2 && base + self.w as usize <= self.out_pic[plane].len() {
                            let src = base;
                            let dst = base;
                            self.out_pic[plane].copy_within(src + 1..src + self.w as usize, dst);
                        }
                    }
                }
                self.xpos = self.w - 1;
            } else if self.sliding == SHOWSPECTRUM_SLIDE_RSCROLL {
                for plane in 0..planes {
                    for y in 0..self.h as usize {
                        let row = (y as i32 + self.start_y) as usize;
                        let base = row * ow + self.start_x as usize;
                        if self.w >= 2 && base + self.w as usize <= self.out_pic[plane].len() {
                            self.out_pic[plane].copy_within(base..base + self.w as usize - 1, base + 1);
                        }
                    }
                }
                self.xpos = 0;
            }
            for plane in 0..3 {
                for y in 0..self.h as usize {
                    let px = self.start_x + self.xpos;
                    let py = self.out_h - 1 - self.start_y - y as i32;
                    if px >= 0 && py >= 0 && (px as usize) < ow && (py as usize) < oh {
                        let o = py as usize * ow + px as usize;
                        let v = lrintf(av_clipf(self.combine_buffer[4 * y + plane], 0.0, 255.0));
                        self.out_pic[plane][o] = v as u8;
                    }
                }
            }
            if alpha {
                for y in 0..self.h as usize {
                    let px = self.start_x + self.xpos;
                    let py = self.out_h - 1 - self.start_y - y as i32;
                    if px >= 0 && py >= 0 && (px as usize) < ow && (py as usize) < oh {
                        let o = py as usize * ow + px as usize;
                        let v = lrintf(av_clipf(self.combine_buffer[4 * y + 3], 0.0, 255.0));
                        self.out_pic[3][o] = v as u8;
                    }
                }
            }
        } else {
            if self.sliding == SHOWSPECTRUM_SLIDE_SCROLL {
                for plane in 0..planes {
                    for y in 1..self.h as usize {
                        let row = (y as i32 + self.start_y) as usize;
                        let prev = ((y - 1) as i32 + self.start_y) as usize;
                        let base = row * ow + self.start_x as usize;
                        let dst = prev * ow + self.start_x as usize;
                        if base + self.w as usize <= self.out_pic[plane].len()
                            && dst + self.w as usize <= self.out_pic[plane].len()
                        {
                            self.out_pic[plane].copy_within(base..base + self.w as usize, dst);
                        }
                    }
                }
                self.xpos = self.h - 1;
            } else if self.sliding == SHOWSPECTRUM_SLIDE_RSCROLL {
                for plane in 0..planes {
                    for y in (1..self.h as usize).rev() {
                        let row = (y as i32 + self.start_y) as usize;
                        let prev = ((y - 1) as i32 + self.start_y) as usize;
                        let base = row * ow + self.start_x as usize;
                        if prev + self.w as usize <= self.out_pic[plane].len()
                            && base + self.w as usize <= self.out_pic[plane].len()
                        {
                            let src = prev * ow + self.start_x as usize;
                            self.out_pic[plane].copy_within(src..src + self.w as usize, base);
                        }
                    }
                }
                self.xpos = 0;
            }
            for plane in 0..3 {
                for x in 0..self.w as usize {
                    let px = self.start_x + x as i32;
                    let py = self.xpos + self.start_y;
                    if px >= 0 && py >= 0 && (px as usize) < ow && (py as usize) < oh {
                        let o = py as usize * ow + px as usize;
                        let v = lrintf(av_clipf(self.combine_buffer[4 * x + plane], 0.0, 255.0));
                        self.out_pic[plane][o] = v as u8;
                    }
                }
            }
            if alpha {
                for x in 0..self.w as usize {
                    let px = self.start_x + x as i32;
                    let py = self.xpos + self.start_y;
                    if px >= 0 && py >= 0 && (px as usize) < ow && (py as usize) < oh {
                        let o = py as usize * ow + px as usize;
                        let v = lrintf(av_clipf(self.combine_buffer[4 * x + 3], 0.0, 255.0));
                        self.out_pic[3][o] = v as u8;
                    }
                }
            }
        }

        if self.sliding != SHOWSPECTRUM_SLIDE_FULLFRAME || self.xpos == 0 {
            self.pts = av_rescale_q(
                self.in_pts,
                self.in_time_base,
                self.out_time_base,
            );
            self.out_pic_pts = self.pts;
        }

        if self.sliding == SHOWSPECTRUM_SLIDE_LREPLACE {
            self.xpos -= 1;
            if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL && self.xpos < 0 {
                self.xpos = self.w - 1;
            }
            if self.orientation == SHOWSPECTRUM_ORIENT_HORIZONTAL && self.xpos < 0 {
                self.xpos = self.h - 1;
            }
        } else {
            self.xpos += 1;
            if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL && self.xpos >= self.w {
                self.xpos = 0;
            }
            if self.orientation == SHOWSPECTRUM_ORIENT_HORIZONTAL && self.xpos >= self.h {
                self.xpos = 0;
            }
        }

        if !self.single_pic
            && (self.sliding != SHOWSPECTRUM_SLIDE_FULLFRAME || self.xpos == 0)
        {
            if self.old_pts < self.out_pic_pts
                || self.sliding == SHOWSPECTRUM_SLIDE_FULLFRAME
                || (self.eof && self.fifo.queued <= self.hop_size as usize)
            {
                if self.legend {
                    let seconds = fin_pts as f32 / self.sample_rate as f32;
                    let units = Self::get_time(seconds, self.nb_display_channels);
                    if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
                        let y0 = self.out_h - self.start_y / 2 - 20;
                        for y in 0..10 {
                            let row = y0 + y;
                            if row >= 0 && (row as usize) < oh {
                                let base = (self.out_w / 2 - 4 * self.old_len) as isize
                                    + row as isize * ow as isize;
                                for px in 0..(10 * self.old_len) {
                                    let idx = base + px as isize;
                                    if idx >= 0 && (idx as usize) < self.out_pic[0].len() {
                                        self.out_pic[0][idx as usize] = 0;
                                    }
                                }
                            }
                        }
                        let tx = self.out_w / 2 - 4 * units.len() as i32;
                        let ty = self.out_h - self.start_y / 2 - 20;
                        self.draw_text(tx, ty, &units, false);
                    } else {
                        for y in 0..(10 * self.old_len) {
                            let row = self.out_h / 2 - 4 * self.old_len + y;
                            if row >= 0 && (row as usize) < oh {
                                let base = (self.start_x / 7 + 20) as isize
                                    + row as isize * ow as isize;
                                for px in 0..10 {
                                    let idx = base + px;
                                    if idx >= 0 && (idx as usize) < self.out_pic[0].len() {
                                        self.out_pic[0][idx as usize] = 0;
                                    }
                                }
                            }
                        }
                        let tx = self.start_x / 7 + 20;
                        let ty = self.out_h / 2 - 4 * units.len() as i32;
                        self.draw_text(tx, ty, &units, true);
                    }
                    self.old_len = units.len() as i32;
                }
                self.old_pts = self.out_pic_pts;
                return Some(self.snapshot_out(self.out_pic_pts));
            }
        }
        None
    }

    fn process_chunk(&mut self, samples: &[Vec<f32>], pts: i64) -> Option<AVFrame> {
        for ch in 0..self.channels {
            let p = samples[ch].clone();
            self.run_channel_fft(ch, &p);
        }
        match self.data {
            SHOWSPECTRUM_DATA_MAGNITUDE => self.calc_channel_magnitudes(),
            SHOWSPECTRUM_DATA_PHASE => self.calc_channel_phases(),
            SHOWSPECTRUM_DATA_UPHASE => self.calc_channel_uphases(),
            _ => {}
        }
        if self.sliding != SHOWSPECTRUM_SLIDE_FULLFRAME || self.xpos == 0 {
            self.in_pts = pts;
        }
        self.plot_spectrum_column(pts)
    }

    pub fn take_pending(&mut self) -> Vec<AVFrame> {
        self.pending.drain(..).collect()
    }

    pub fn drain(&mut self) -> Vec<AVFrame> {
        if !self.configured {
            return self.take_pending();
        }
        if self.single_pic {
            if self.pic_done {
                return Vec::new();
            }
            let out = self.build_pic();
            if let Some(f) = out {
                self.pending.push_back(f);
            }
            self.pic_done = true;
            return self.take_pending();
        }
        let rem = self.fifo.queued;
        if rem > 0 {
            let (samples, pts) = self.fifo.pop(rem);
            if let Some(out) = self.process_chunk(&samples, pts) {
                self.pending.push_back(out);
            }
        }
        self.eof = true;
        if self.sliding == SHOWSPECTRUM_SLIDE_FULLFRAME && self.xpos > 0 && !self.out_pic.is_empty() {
            // C flushes the partially filled persistent picture at EOF.
            let ow = self.out_w.max(0) as usize;
            let oh = self.out_h.max(0) as usize;
            if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
                for i in 0..oh {
                    for x in (self.xpos as usize)..ow {
                        self.out_pic[0][i * ow + x] = 0;
                        self.out_pic[1][i * ow + x] = 128;
                        self.out_pic[2][i * ow + x] = 128;
                        if self.has_alpha() {
                            self.out_pic[3][i * ow + x] = 0;
                        }
                    }
                }
            } else {
                for i in (self.xpos as usize)..oh {
                    for x in 0..ow {
                        self.out_pic[0][i * ow + x] = 0;
                        self.out_pic[1][i * ow + x] = 128;
                        self.out_pic[2][i * ow + x] = 128;
                        if self.has_alpha() {
                            self.out_pic[3][i * ow + x] = 0;
                        }
                    }
                }
            }
            let pts = av_rescale_q(self.in_pts, self.in_time_base, self.out_time_base);
            self.pending.push_back(self.snapshot_out(pts));
        }
        self.take_pending()
    }

    fn build_pic(&mut self) -> Option<AVFrame> {
        if self.samples == 0 || self.out_pic.is_empty() {
            return None;
        }
        let sz = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
            self.w
        } else {
            self.h
        };
        let win_size = self.win_size;
        let win_sz = (win_size * sz) as f32;
        let ceil_factor = (self.samples as f32 / win_sz).ceil() as f64;
        let denom = f64::from(win_size * sz) * ceil_factor;
        let spf_f = win_size as f64 * (self.samples as f64 / denom);
        let mut spf = spf_f as i32;
        spf = spf.max(1);
        self.hop_size = spf;
        let spb = ((self.samples / (spf as u64 * sz as u64)) * spf as u64) as i32;

        // Flatten stored frames into per-channel sample vectors.
        let mut flat: Vec<Vec<f32>> = vec![Vec::new(); self.channels];
        for fr in &self.stored {
            for ch in 0..self.channels {
                flat[ch].extend_from_slice(&fr[ch]);
            }
        }
        let total = flat.first().map_or(0, Vec::len);
        let mut src_offset = 0usize;
        let mut consumed = 0i32;
        let mut x = 0i32;
        while x < sz {
            let mut fin: Vec<Vec<f32>> = vec![vec![0.0f32; spf as usize]; self.channels];
            for ch in 0..self.channels {
                for i in 0..spf as usize {
                    if src_offset + i < total {
                        fin[ch][i] = flat[ch][src_offset + i];
                    }
                }
            }
            src_offset += spf as usize;
            for ch in 0..self.channels {
                self.run_channel_fft(ch, &fin[ch]);
            }
            self.acalc_magnitudes();
            consumed += spf;
            if consumed >= spb {
                self.scale_magnitudes(1.0f32 / (consumed / spf) as f32);
                let _ = self.plot_spectrum_column(0);
                consumed = 0;
                x += 1;
                for ch in 0..self.nb_display_channels as usize {
                    let hlen = if self.orientation == SHOWSPECTRUM_ORIENT_VERTICAL {
                        self.h as usize
                    } else {
                        self.w as usize
                    };
                    for y in 0..hlen {
                        self.magnitudes[ch][y] = 0.0;
                    }
                }
            }
        }
        self.out_pic_pts = 0;
        self.pts = 0;
        if self.legend {
            let lay = self.layout.clone();
            self.draw_legend(self.samples, &lay);
        }
        let mut f = self.snapshot_out(0);
        f.pts = 0;
        Some(f)
    }

    fn filter_frame_impl(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_output(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let ch = channels_of(&frame, link);
        if ch != self.channels {
            return Err(EINVAL);
        }
        if self.single_pic {
            let ns = frame.nb_samples.max(0) as usize;
            let mut fr = Vec::with_capacity(self.channels);
            for c in 0..self.channels {
                let p = frame.plane(c);
                let mut v = Vec::with_capacity(ns);
                for i in 0..ns {
                    v.push(read_f32(p, i));
                }
                fr.push(v);
            }
            self.stored.push(fr);
            self.samples += ns as u64;
            return Err(EAGAIN);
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

impl FilterInstance for ShowSpectrumFilter {
    fn name(&self) -> &str {
        if self.single_pic {
            "showspectrumpic"
        } else {
            "showspectrum"
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P,
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P,
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P,
        ]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config_output(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter_frame_impl(link, frame)
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::pixfmt::*;

    fn audio_link(fmt: i32, ch: i32, rate: i32) -> Link {
        let mut l = Link::new(MEDIA_AUDIO);
        l.format = fmt;
        l.channels = ch;
        l.sample_rate = rate;
        l.channel_layout = match ch {
            1 => 4,
            2 => 3,
            _ => 0,
        };
        l.time_base = AVRational::new(1, rate);
        l
    }

    #[test]
    fn adeclick_defaults_and_options() {
        let f = ADeclickFilter::parse("").unwrap();
        assert_eq!(f.inner.w, 55.0);
        assert_eq!(f.inner.overlap, 75.0);
        assert_eq!(f.inner.ar, 2.0);
        assert_eq!(f.inner.threshold, 2.0);
        assert_eq!(f.inner.burst, 2.0);
        assert_eq!(f.inner.method, 0);
        assert_eq!(f.name(), "adeclick");

        let g = ADeclickFilter::parse(
            "window=10:o=95:arorder=25:threshold=100:burst=10:method=save",
        )
        .unwrap();
        assert_eq!(g.inner.w, 10.0);
        assert_eq!(g.inner.overlap, 95.0);
        assert_eq!(g.inner.ar, 25.0);
        assert_eq!(g.inner.threshold, 100.0);
        assert_eq!(g.inner.burst, 10.0);
        assert_eq!(g.inner.method, 1);

        // positional shorthand: window overlap arorder threshold burst method
        let h = ADeclickFilter::parse("40:60:4:3:5:add").unwrap();
        assert_eq!(h.inner.w, 40.0);
        assert_eq!(h.inner.overlap, 60.0);
        assert_eq!(h.inner.ar, 4.0);
        assert_eq!(h.inner.threshold, 3.0);
        assert_eq!(h.inner.burst, 5.0);
        assert_eq!(h.inner.method, 0);

        // aliases
        let a = ADeclickFilter::parse("w=20:o=50:a=0:t=1:b=0:m=s").unwrap();
        assert_eq!(a.inner.method, 1);
        assert_eq!(a.inner.ar, 0.0);

        // range and unknown-option errors
        assert!(ADeclickFilter::parse("window=9.9").is_err());
        assert!(ADeclickFilter::parse("window=100.1").is_err());
        assert!(ADeclickFilter::parse("overlap=49").is_err());
        assert!(ADeclickFilter::parse("overlap=96").is_err());
        assert!(ADeclickFilter::parse("arorder=-1").is_err());
        assert!(ADeclickFilter::parse("arorder=26").is_err());
        assert!(ADeclickFilter::parse("threshold=0").is_err());
        assert!(ADeclickFilter::parse("threshold=101").is_err());
        assert!(ADeclickFilter::parse("burst=-0.1").is_err());
        assert!(ADeclickFilter::parse("burst=11").is_err());
        assert!(ADeclickFilter::parse("method=2").is_err());
        assert!(ADeclickFilter::parse("hsize=500").is_err());
        assert!(ADeclickFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn adeclick_configure_and_formats() {
        let mut f = ADeclickFilter::parse("").unwrap();
        let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, 44100);
        f.configure(&link).unwrap();
        assert_eq!(f.inner.window_size, (44100.0f64 * 55.0 / 1000.0) as i32);
        assert_eq!(f.inner.hop_size, (f.inner.window_size as f64 * 0.25) as i32);
        assert_eq!(f.inner.ar_order, 48);
        assert_eq!(f.inner.nb_burst_samples, 4);
        assert_eq!(f.inner.window_func_lut.len(), f.inner.window_size as usize);

        let mut bad = ADeclickFilter::parse("").unwrap();
        assert_eq!(
            bad.configure(&audio_link(AV_SAMPLE_FMT_FLTP, 2, 44100)),
            Err(EINVAL)
        );
        assert_eq!(
            bad.configure(&audio_link(AV_SAMPLE_FMT_DBLP, 0, 44100)),
            Err(EINVAL)
        );
        // A method=save parse computes overlap_skip at configure time.
        let mut sv = ADeclickFilter::parse("w=40:o=60:method=save").unwrap();
        sv.configure(&link).unwrap();
        assert_eq!(sv.inner.window_size, 1764);
        assert_eq!(sv.inner.hop_size, 705);
        assert_eq!(sv.inner.overlap_skip, (1764 - 705) / 2);
        assert_eq!(sv.inner.queued, sv.inner.overlap_skip as usize);
    }

    #[test]
    fn adeclip_defaults_and_ranges() {
        let f = ADeclipFilter::parse("").unwrap();
        assert_eq!(f.inner.w, 55.0);
        assert_eq!(f.inner.overlap, 75.0);
        assert_eq!(f.inner.ar, 8.0);
        assert_eq!(f.inner.threshold, 10.0);
        assert_eq!(f.inner.nb_hbins, 1000);
        assert_eq!(f.inner.method, 0);
        assert_eq!(f.name(), "adeclip");

        let g = ADeclipFilter::parse("w=45:o=80:a=4:t=5:n=9999:m=save").unwrap();
        assert_eq!(g.inner.nb_hbins, 9999);
        assert_eq!(g.inner.method, 1);
        assert_eq!(g.inner.ar, 4.0);
        assert_eq!(g.inner.threshold, 5.0);

        // positional: window overlap arorder threshold hsize method
        let h = ADeclipFilter::parse("45:80:4:5:500:save").unwrap();
        assert_eq!(h.inner.nb_hbins, 500);
        assert_eq!(h.inner.method, 1);

        // adeclip-only / ranges
        assert!(ADeclipFilter::parse("burst=2").is_err());
        assert!(ADeclipFilter::parse("hsize=99").is_err());
        assert!(ADeclipFilter::parse("hsize=10000").is_err());
        assert!(ADeclipFilter::parse("threshold=0.5").is_err());
        assert!(ADeclipFilter::parse("method=bogus").is_err());
        assert_eq!(
            ADeclipFilter::parse("").unwrap().inner.ar_order,
            0
        );
        let mut bad = ADeclipFilter::parse("").unwrap();
        assert_eq!(
            bad.configure(&audio_link(AV_SAMPLE_FMT_FLTP, 2, 44100)),
            Err(EINVAL)
        );
    }

    #[test]
    fn aphasemeter_defaults_and_options() {
        let f = APhaseMeterFilter::parse("").unwrap();
        assert_eq!(f.frame_rate, AVRational::new(25, 1));
        assert_eq!((f.w, f.h), (800, 400));
        assert_eq!(f.contrast, [2, 7, 1]);
        assert_eq!(f.mpc_str, "none");
        assert!(f.do_video);
        assert!(!f.do_phasing_detection);
        assert_eq!(f.tolerance, 0.0);
        assert_eq!(f.angle, 170.0);
        assert_eq!(f.duration, 2_000_000);
        assert_eq!(f.name(), "aphasemeter");
        assert_eq!(f.query_formats(AV_SAMPLE_FMT_FLT), vec![AV_SAMPLE_FMT_FLT]);

        let g = APhaseMeterFilter::parse(
            "rate=50:size=32x16:rc=255:gc=0:bc=128:mpc=red:video=no:phasing=yes:t=0.5:a=90:d=0.5",
        )
        .unwrap();
        assert_eq!(g.frame_rate, AVRational::new(50, 1));
        assert_eq!((g.w, g.h), (32, 16));
        assert_eq!(g.contrast, [255, 0, 128]);
        assert_eq!(g.mpc_str, "red");
        assert!(!g.do_video);
        assert!(g.do_phasing_detection);
        assert_eq!(g.tolerance, 0.5);
        assert_eq!(g.angle, 90.0);
        assert_eq!(g.duration, 500_000);

        // positional: rate size rc gc bc mpc video phasing tolerance angle duration
        let p = APhaseMeterFilter::parse(
            "25:16x8:5:9:2:blue:1:1:0.25:120:0.01",
        )
        .unwrap();
        assert_eq!((p.w, p.h), (16, 8));
        assert_eq!(p.contrast, [5, 9, 2]);
        assert_eq!(p.mpc_str, "blue");
        assert_eq!(p.angle, 120.0);
        assert_eq!(p.duration, 10_000);

        // ranges/errors
        assert!(APhaseMeterFilter::parse("tolerance=-0.01").is_err());
        assert!(APhaseMeterFilter::parse("tolerance=1.01").is_err());
        assert!(APhaseMeterFilter::parse("angle=89").is_err());
        assert!(APhaseMeterFilter::parse("angle=181").is_err());
        assert!(APhaseMeterFilter::parse("duration=-1").is_err());
        assert!(APhaseMeterFilter::parse("duration=86400000001").is_err());
        assert!(APhaseMeterFilter::parse("video=2").is_err());
        assert!(APhaseMeterFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn aphasemeter_configure_and_formats() {
        let mut f = APhaseMeterFilter::parse("s=16x8").unwrap();
        let link = audio_link(AV_SAMPLE_FMT_FLT, 2, 44100);
        f.configure(&link).unwrap();
        assert_eq!(f.nb_samples, 1764);
        assert_eq!(f.duration_samples, 88200);
        assert!(!f.out_alloc);
        assert!(f.out_pic.is_empty());
        assert!(!f.draw_median_phase);

        let mut g = APhaseMeterFilter::parse("s=16x8:mpc=#112233:video=0").unwrap();
        g.configure(&link).unwrap();
        assert_eq!(g.nb_samples, 0);
        assert_eq!(g.mpc, [0x11, 0x22, 0x33, 0xff]);
        assert!(g.draw_median_phase);

        let mut bad = APhaseMeterFilter::parse("s=16x8:mpc=notacolor").unwrap();
        assert!(bad.configure(&link).is_err());

        let mut badfmt = APhaseMeterFilter::parse("").unwrap();
        assert_eq!(
            badfmt.configure(&audio_link(AV_SAMPLE_FMT_FLTP, 2, 44100)),
            Err(EINVAL)
        );
        let mut badch = APhaseMeterFilter::parse("").unwrap();
        assert_eq!(
            badch.configure(&audio_link(AV_SAMPLE_FMT_FLT, 1, 44100)),
            Err(EINVAL)
        );
        assert!(APhaseMeterFilter::parse("rate=0").is_err());
    }

    #[test]
    fn showspectrum_defaults_and_options() {
        let f = ShowSpectrumFilter::parse("").unwrap();
        assert!(!f.single_pic);
        assert_eq!((f.w, f.h), (640, 512));
        assert_eq!(f.sliding, SHOWSPECTRUM_SLIDE_REPLACE);
        assert_eq!(f.mode, SHOWSPECTRUM_COMBINED);
        assert_eq!(f.color_mode, SHOWSPECTRUM_COLOR_CHANNEL);
        assert_eq!(f.scale, SHOWSPECTRUM_SCALE_SQRT);
        assert_eq!(f.fscale, SHOWSPECTRUM_FSCALE_LIN);
        assert_eq!(f.saturation, 1.0);
        assert_eq!(f.win_func, WFUNC_HANNING);
        assert_eq!(f.orientation, SHOWSPECTRUM_ORIENT_VERTICAL);
        assert_eq!(f.overlap, 0.0);
        assert_eq!(f.gain, 1.0);
        assert_eq!(f.data, SHOWSPECTRUM_DATA_MAGNITUDE);
        assert_eq!(f.rotation, 0.0);
        assert_eq!((f.start, f.stop), (0, 0));
        assert_eq!(f.rate_str, "auto");
        assert!(!f.legend);
        assert_eq!(f.drange, 120.0);
        assert_eq!(f.limit, 0.0);
        assert_eq!(f.opacity_factor, 1.0);
        assert_eq!(f.name(), "showspectrum");
        assert_eq!(
            f.query_formats(AV_SAMPLE_FMT_FLTP),
            vec![AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUVJ444P, AV_PIX_FMT_YUVA444P]
        );

        let g = ShowSpectrumFilter::parse(
            "size=32x16:slide=fullframe:mode=separate:color=terrain:scale=5thrt:fscale=log:saturation=-10:win_func=kaiser:orientation=horizontal:overlap=0.25:gain=128:data=uphase:rotation=-1:start=100:stop=8000:fps=30:legend=1:drange=10:limit=-100:opacity=10",
        )
        .unwrap();
        assert_eq!((g.w, g.h), (32, 16));
        assert_eq!(g.sliding, SHOWSPECTRUM_SLIDE_FULLFRAME);
        assert_eq!(g.mode, SHOWSPECTRUM_SEPARATE);
        assert_eq!(g.color_mode, SHOWSPECTRUM_COLOR_TERRAIN);
        assert_eq!(g.scale, SHOWSPECTRUM_SCALE_FIFTHRT);
        assert_eq!(g.fscale, SHOWSPECTRUM_FSCALE_LOG);
        assert_eq!(g.saturation, -10.0);
        assert_eq!(g.win_func, crate::filters48::WFUNC_KAISER);
        assert_eq!(g.orientation, SHOWSPECTRUM_ORIENT_HORIZONTAL);
        assert_eq!(g.overlap, 0.25);
        assert_eq!(g.gain, 128.0);
        assert_eq!(g.data, SHOWSPECTRUM_DATA_UPHASE);
        assert_eq!(g.rotation, -1.0);
        assert_eq!(g.rate_str, "30");
        assert!(g.legend);
        assert_eq!(g.drange, 10.0);
        assert_eq!(g.limit, -100.0);
        assert_eq!(g.opacity_factor, 10.0);

        // positional shorthand (20 entries)
        let p = ShowSpectrumFilter::parse(
            "16x8:scroll:separate:rainbow:log:log:0.5:hamming:horizontal:0.5:2:phase:0.25:1000:8000:25:0:80:-5:0.5",
        )
        .unwrap();
        assert_eq!((p.w, p.h), (16, 8));
        assert_eq!(p.sliding, SHOWSPECTRUM_SLIDE_SCROLL);
        assert_eq!(p.mode, SHOWSPECTRUM_SEPARATE);
        assert_eq!(p.color_mode, SHOWSPECTRUM_COLOR_RAINBOW);
        assert_eq!(p.scale, SHOWSPECTRUM_SCALE_LOG);
        assert_eq!(p.fscale, SHOWSPECTRUM_FSCALE_LOG);
        assert_eq!(p.overlap, 0.5);
        assert_eq!(p.win_func, crate::filters48::WFUNC_HAMMING);
        assert_eq!(p.orientation, SHOWSPECTRUM_ORIENT_HORIZONTAL);
        assert_eq!(p.gain, 2.0);
        assert_eq!(p.data, SHOWSPECTRUM_DATA_PHASE);
        assert_eq!(p.rotation, 0.25);
        assert_eq!((p.start, p.stop), (1000, 8000));
        assert_eq!(p.rate_str, "25");
        assert!(!p.legend);
        assert_eq!(p.drange, 80.0);
        assert_eq!(p.limit, -5.0);
        assert_eq!(p.opacity_factor, 0.5);

        // ranges / errors
        assert!(ShowSpectrumFilter::parse("slide=5").is_err());
        assert!(ShowSpectrumFilter::parse("mode=2").is_err());
        assert!(ShowSpectrumFilter::parse("color=15").is_err());
        assert!(ShowSpectrumFilter::parse("scale=6").is_err());
        assert!(ShowSpectrumFilter::parse("fscale=2").is_err());
        assert!(ShowSpectrumFilter::parse("saturation=-10.1").is_err());
        assert!(ShowSpectrumFilter::parse("saturation=10.1").is_err());
        assert!(ShowSpectrumFilter::parse("win_func=21").is_err());
        assert!(ShowSpectrumFilter::parse("orientation=2").is_err());
        assert!(ShowSpectrumFilter::parse("overlap=1.1").is_err());
        assert!(ShowSpectrumFilter::parse("gain=-1").is_err());
        assert!(ShowSpectrumFilter::parse("gain=129").is_err());
        assert!(ShowSpectrumFilter::parse("data=3").is_err());
        assert!(ShowSpectrumFilter::parse("rotation=1.1").is_err());
        assert!(ShowSpectrumFilter::parse("drange=9").is_err());
        assert!(ShowSpectrumFilter::parse("limit=101").is_err());
        assert!(ShowSpectrumFilter::parse("opacity=10.1").is_err());
        assert!(ShowSpectrumFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn showspectrumpic_defaults_and_options() {
        let f = ShowSpectrumFilter::parse_pic("").unwrap();
        assert!(f.single_pic);
        assert_eq!((f.w, f.h), (4096, 2048));
        assert_eq!(f.mode, SHOWSPECTRUM_COMBINED);
        assert_eq!(f.color_mode, SHOWSPECTRUM_COLOR_INTENSITY);
        assert_eq!(f.scale, SHOWSPECTRUM_SCALE_LOG);
        assert_eq!(f.fscale, SHOWSPECTRUM_FSCALE_LIN);
        assert_eq!(f.saturation, 1.0);
        assert_eq!(f.win_func, WFUNC_HANNING);
        assert_eq!(f.orientation, SHOWSPECTRUM_ORIENT_VERTICAL);
        assert_eq!(f.gain, 1.0);
        assert!(f.legend);
        assert_eq!(f.rotation, 0.0);
        assert_eq!((f.start, f.stop), (0, 0));
        assert_eq!(f.drange, 120.0);
        assert_eq!(f.limit, 0.0);
        assert_eq!(f.opacity_factor, 1.0);
        assert_eq!(f.name(), "showspectrumpic");

        let g = ShowSpectrumFilter::parse_pic(
            "s=32x16:mode=separate:color=channel:scale=lin:fscale=log:saturation=0.5:win_func=blackman:orientation=horizontal:gain=2:legend=0:rotation=-0.5:start=1000:stop=10000:drange=80:limit=-5:opacity=0.5",
        )
        .unwrap();
        assert_eq!((g.w, g.h), (32, 16));
        assert_eq!(g.mode, SHOWSPECTRUM_SEPARATE);
        assert_eq!(g.color_mode, SHOWSPECTRUM_COLOR_CHANNEL);
        assert_eq!(g.scale, SHOWSPECTRUM_SCALE_LIN);
        assert_eq!(g.fscale, SHOWSPECTRUM_FSCALE_LOG);
        assert_eq!(g.saturation, 0.5);
        assert_eq!(g.win_func, crate::filters48::WFUNC_BLACKMAN);
        assert_eq!(g.orientation, SHOWSPECTRUM_ORIENT_HORIZONTAL);
        assert_eq!(g.gain, 2.0);
        assert!(!g.legend);
        assert_eq!(g.rotation, -0.5);
        assert_eq!((g.start, g.stop), (1000, 10000));
        assert_eq!(g.drange, 80.0);
        assert_eq!(g.limit, -5.0);
        assert_eq!(g.opacity_factor, 0.5);

        // positional: size mode color scale fscale saturation win_func
        // orientation gain legend rotation start stop drange limit opacity
        let p = ShowSpectrumFilter::parse_pic(
            "16x8:separate:rainbow:sqrt:log:0.25:hamming:horizontal:3:1:0.1:100:5000:90:-2:1.5",
        )
        .unwrap();
        assert_eq!(p.mode, SHOWSPECTRUM_SEPARATE);
        assert_eq!(p.color_mode, SHOWSPECTRUM_COLOR_RAINBOW);
        assert_eq!(p.scale, SHOWSPECTRUM_SCALE_SQRT);
        assert_eq!(p.fscale, SHOWSPECTRUM_FSCALE_LOG);
        assert_eq!(p.saturation, 0.25);
        assert_eq!(p.orientation, SHOWSPECTRUM_ORIENT_HORIZONTAL);
        assert_eq!(p.gain, 3.0);
        assert!(p.legend);
        assert_eq!(p.rotation, 0.1);
        assert_eq!((p.start, p.stop), (100, 5000));
        assert_eq!(p.drange, 90.0);
        assert_eq!(p.limit, -2.0);
        assert_eq!(p.opacity_factor, 1.5);

        // showspectrum-only options rejected on showspectrumpic
        assert!(ShowSpectrumFilter::parse_pic("slide=scroll").is_err());
        assert!(ShowSpectrumFilter::parse_pic("data=phase").is_err());
        assert!(ShowSpectrumFilter::parse_pic("overlap=0.5").is_err());
        assert!(ShowSpectrumFilter::parse_pic("fps=25").is_err());
        assert!(ShowSpectrumFilter::parse_pic("bogus=1").is_err());
    }

    #[test]
    fn showspectrum_configure_and_formats() {
        let mut f = ShowSpectrumFilter::parse("s=8x16").unwrap();
        let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 44100);
        f.configure(&link).unwrap();
        assert_eq!(f.out_w, 8);
        assert_eq!(f.out_h, 16);
        assert_eq!(f.win_size, 32);
        assert_eq!(f.buf_size, 32);
        assert_eq!(f.hop_size, 32);
        assert_eq!(f.nb_display_channels, 2);
        assert_eq!(f.channel_width, 8);
        assert_eq!(f.channel_height, 16);
        assert_eq!(f.frame_rate, AVRational::new(44100, 32));
        assert_eq!(f.out_pic.len(), 4);
        assert_eq!(f.out_pic[0].len(), 8 * 16);

        // legend expands the picture like C.
        let mut g = ShowSpectrumFilter::parse("s=8x16:legend=1").unwrap();
        g.configure(&link).unwrap();
        // start_x = ((log10(44100)+1)*25) = 141, start_y = 64
        assert_eq!(g.start_x, 141);
        assert_eq!(g.start_y, 64);
        assert_eq!(g.out_w, 8 + 2 * 141);
        assert_eq!(g.out_h, 16 + 2 * 64);

        // overlap=1 selects the window's default overlap (hann -> 0.5).
        let mut o = ShowSpectrumFilter::parse("s=8x16:overlap=1").unwrap();
        o.configure(&link).unwrap();
        assert_eq!(o.overlap, 0.5);
        assert_eq!(o.hop_size, 16);

        // invalid stop/start pair is rejected at configure time.
        let mut bad = ShowSpectrumFilter::parse("s=8x16:start=20000:stop=10000").unwrap();
        assert_eq!(bad.configure(&link), Err(EINVAL));
        assert!(bad.logs.iter().any(|l| l == "Stop frequency should be greater than start."));

        // overlap > 1 is rejected at parse time.
        assert!(ShowSpectrumFilter::parse("s=8x16:overlap=1.01").is_err());

        // wrong sample format rejected.
        let mut bwf = ShowSpectrumFilter::parse("s=8x16").unwrap();
        assert_eq!(
            bwf.configure(&audio_link(AV_SAMPLE_FMT_FLT, 2, 44100)),
            Err(EINVAL)
        );

        // showspectrumpic forces frame_rate 1/1 and can select yuva444p.
        let mut p = ShowSpectrumFilter::parse_pic("s=8x8:orientation=horizontal").unwrap();
        p.out_format = Some(AV_PIX_FMT_YUVA444P);
        p.configure(&link).unwrap();
        assert_eq!(p.frame_rate, AVRational::new(1, 1));
        assert!(p.has_alpha());

        // showspectrum fps option overrides the auto rate.
        let mut r = ShowSpectrumFilter::parse("s=8x16:fps=25").unwrap();
        r.configure(&link).unwrap();
        assert_eq!(r.frame_rate, AVRational::new(25, 1));
    }
    #[test]
    fn showspectrum_all_named_values() {
        let slides = [
            ("replace", SHOWSPECTRUM_SLIDE_REPLACE),
            ("scroll", SHOWSPECTRUM_SLIDE_SCROLL),
            ("fullframe", SHOWSPECTRUM_SLIDE_FULLFRAME),
            ("rscroll", SHOWSPECTRUM_SLIDE_RSCROLL),
            ("lreplace", SHOWSPECTRUM_SLIDE_LREPLACE),
        ];
        for (n, v) in slides {
            assert_eq!(
                ShowSpectrumFilter::parse(&format!("slide={n}")).unwrap().sliding,
                v
            );
        }
        let colors = [
            "channel", "intensity", "rainbow", "moreland", "nebulae", "fire", "fiery",
            "fruit", "cool", "magma", "green", "viridis", "plasma", "cividis", "terrain",
        ];
        for (i, n) in colors.iter().enumerate() {
            assert_eq!(
                ShowSpectrumFilter::parse(&format!("color={n}")).unwrap().color_mode,
                i as i32
            );
        }
        let scales = ["lin", "sqrt", "cbrt", "log", "4thrt", "5thrt"];
        for (i, n) in scales.iter().enumerate() {
            assert_eq!(
                ShowSpectrumFilter::parse(&format!("scale={n}")).unwrap().scale,
                i as i32
            );
        }
        for (i, n) in ["lin", "log"].iter().enumerate() {
            assert_eq!(
                ShowSpectrumFilter::parse(&format!("fscale={n}")).unwrap().fscale,
                i as i32
            );
        }
        for (i, n) in ["magnitude", "phase", "uphase"].iter().enumerate() {
            assert_eq!(
                ShowSpectrumFilter::parse(&format!("data={n}")).unwrap().data,
                i as i32
            );
        }
        for (i, n) in ["combined", "separate"].iter().enumerate() {
            assert_eq!(
                ShowSpectrumFilter::parse(&format!("mode={n}")).unwrap().mode,
                i as i32
            );
        }
        for (i, n) in ["vertical", "horizontal"].iter().enumerate() {
            assert_eq!(
                ShowSpectrumFilter::parse(&format!("orientation={n}"))
                    .unwrap()
                    .orientation,
                i as i32
            );
        }
        for (n, v) in WINDOW_NAMES {
            let g = ShowSpectrumFilter::parse(&format!("win_func={n}")).unwrap();
            assert_eq!(g.win_func, *v as i32, "win_func {n}");
        }
    }

}
