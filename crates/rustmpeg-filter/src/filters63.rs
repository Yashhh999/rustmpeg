//! Filter batch 63: ahistogram, showspatial, showvolume, showwaves(pic) and
//! afwtdn (wave-263).
//!
//! Clean-room ports of `libavfilter/avf_ahistogram.c`
//! (`CONFIG_AHISTOGRAM_FILTER`), `libavfilter/avf_showspatial.c`
//! (`CONFIG_SHOWSPATIAL_FILTER`), `libavfilter/avf_showvolume.c`
//! (`CONFIG_SHOWVOLUME_FILTER`), `libavfilter/avf_showwaves.c`
//! (`CONFIG_SHOWWAVES_FILTER` and `CONFIG_SHOWWAVESPIC_FILTER`) and
//! `libavfilter/af_afwtdn.c` (`CONFIG_AFWTDN_FILTER`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: the five upstream files are
//! PENDING for `libavfilter` and no entry is IN_PROGRESS (the locks directory
//! is empty). Every filter class was also checked against the modules
//! already present in this crate (the PROGRESS list is stale for several
//! entries). The system ffmpeg 9.1 on PATH exposes `ahistogram`,
//! `showspatial`, `showvolume`, `showwaves`, `showwavespic` and `afwtdn`.
//! All are deterministic scalar C once `-cpuflags 0` disables SIMD and
//! `-filter_threads 1` forces a single job; none needs a GPU, an external
//! library, a neural-network backend or a codec. Every source was confirmed
//! at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: the `vsrc_*` generators and
//! the other source/sink filters (this crate's graph is input -> output),
//! `amerge`/`amix`/`amultiply`/`join`/`axcorrelate`/`sidechaincompress`
//! (multiple inputs), `channelsplit` (multiple outputs), `vibrato`/`flanger`/
//! `chorus` (uninitialized C heap state), `adecorrelate` (default `seed=-1`
//! draws from `av_get_random_seed()`), `dynaudnorm` (`erf()` last-bit
//! differences), `uspp`/`mcdeint` (Snow codec-backed), `drawvg` (needs
//! cairo), the `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`/`*_qsv`/`*_d3d12`
//! wrappers (GPU) and the external-library/neural filters (`ladspa`, `lv2`,
//! `bs2b`, `rubberband`, `whisper`, `sofalizer`, `arnndn`, `asr`, `sr`,
//! `derain`, `nnedi`, `quirc`, `lensfun`, `zscale`, `libvmaf`, `libplacebo`,
//! `libopencv`, `opencolorio`, `subtitles`, `vidstab*`).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `ahistogram`:
//!   - `dmode` (int, default `single`=0, range 0..1, unit `dmode`):
//!     `single`=0, `separate`=1.
//!   - `rate`/`r` (video rate, default 25).
//!   - `size`/`s` (image size, default `hd720` = 1280x720).
//!   - `scale` (int, default `log`=3, range 0..4, unit `scale`): `lin`=0,
//!     `sqrt`=1, `cbrt`=2, `log`=3, `rlog`=4.
//!   - `ascale` (int, default `log`=1, range 0..1, unit `ascale`): `lin`=0,
//!     `log`=1.
//!   - `acount` (int, default 1, range -1..100): frames to accumulate.
//!   - `rheight` (float, default 0.10, range 0..1): histogram share of the
//!     window height.
//!   - `slide` (int, default `replace`=0, range 0..1, unit `slide`):
//!     `replace`=0, `scroll`=1.
//!   - `hmode` (int, default `abs`=0, range 0..1, unit `hmode`): `abs`=0,
//!     `sign`=1.
//!   - Positional: `dmode rate size scale ascale acount rheight slide hmode`.
//! * `showspatial`:
//!   - `size`/`s` (image size, default 512x512).
//!   - `win_size` (int, default 4096, range 1024..65536).
//!   - `win_func` (int, default `hann`=1, range 0..20, unit `window`): the
//!     21 names of `window_func.h` (`rect`, `bartlett`, `hann`/`hanning`,
//!     `hamming`, `blackman`, `welch`, `flattop`, `bharris`, `bnuttall`,
//!     `bhann`, `sine`, `nuttall`, `lanczos`, `gauss`, `tukey`, `dolph`,
//!     `cauchy`, `parzen`, `poisson`, `bohman`, `kaiser`).
//!   - `rate`/`r` (video rate, default 25).
//!   - Positional: `size win_size win_func rate`.
//! * `showvolume`:
//!   - `rate`/`r` (video rate, default 25).
//!   - `b` (int, default 1, range 0..5): border width.
//!   - `w` (int, default 400, range 80..8192): channel width.
//!   - `h` (int, default 20, range 1..900): channel height.
//!   - `f` (double, default 0.95, range 0..1): fade.
//!   - `c` (string, default
//!     `PEAK*255+floor((1-PEAK)*255)*256+0xff000000`): volume colour
//!     expression over `VOLUME`, `CHANNEL`, `PEAK`.
//!   - `t` (bool, default 1): display channel names.
//!   - `v` (bool, default 1): display volume value.
//!   - `dm` (double, default 0, range 0..9000): duration of the max-value
//!     display.
//!   - `dmc` (color, default `orange`): colour of the max-value line.
//!   - `o` (int, default `h`=0, range 0..1, unit `orientation`): `h`=0,
//!     `v`=1.
//!   - `s` (int, default 0, range 0..5): step size.
//!   - `p` (float, default 0, range 0..1): background opacity.
//!   - `m` (int, default `p`=0, range 0..1, unit `mode`): `p`=0 (peak),
//!     `r`=1 (rms).
//!   - `ds` (int, default `lin`=0, range 0..1, unit `display_scale`):
//!     `lin`=0, `log`=1.
//!   - Positional: `rate b w h f c t v dm dmc o s p m ds`.
//! * `showwaves`:
//!   - `size`/`s` (image size, default 600x240).
//!   - `mode` (int, default `point`=0, range 0..3, unit `mode`): `point`,
//!     `line`, `p2p`, `cline`.
//!   - `n` (rational, default 0/1, range 0..INT_MAX): samples per point.
//!   - `rate`/`r` (video rate, default 25).
//!   - `split_channels` (bool, default 0).
//!   - `colors` (string, default
//!     `red|green|blue|yellow|orange|lime|pink|magenta|brown`).
//!   - `scale` (int, default `lin`=0, range 0..3, unit `scale`): `lin`,
//!     `log`, `sqrt`, `cbrt`.
//!   - `draw` (int, default `scale`=0, range 0..1, unit `draw`): `scale`,
//!     `full`.
//!   - Positional: `size mode n rate split_channels colors scale draw`.
//! * `showwavespic`:
//!   - `size`/`s` (image size, default 600x240).
//!   - `split_channels` (bool, default 0).
//!   - `colors` (string, default as above).
//!   - `scale` (int, default `lin`, range 0..3).
//!   - `draw` (int, default `scale`, range 0..1).
//!   - `filter` (int, default `average`=0, range 0..1, unit `filter`):
//!     `average`, `peak`.
//!   - Positional: `size split_channels colors scale draw filter`.
//! * `afwtdn`:
//!   - `sigma` (double, default 0, range 0..1).
//!   - `levels` (int, default 10, range 1..12).
//!   - `wavet` (int, default `sym10`=4, range 0..6, unit `wavet`): `sym2`,
//!     `sym4`, `rbior68`, `deb10`, `sym10`, `coif5`, `bl3`.
//!   - `percent` (double, default 85, range 0..100).
//!   - `profile` (bool, default 0).
//!   - `adaptive` (bool, default 0).
//!   - `samples` (int, default 8192, range 512..65536).
//!   - `softness` (double, default 1, range 0..10).
//!   - Positional: `sigma levels wavet percent profile adaptive samples
//!     softness`.
//!
//! Options are parsed with the release/9.1 `libavutil/opt.c` semantics used
//! across this crate (numeric options are range-checked as doubles before
//! `llrint`; unit constants are matched before the numeric form; bools go
//! through `set_string_bool`).
//!
//! # Accepted formats
//!
//! * `ahistogram`: input `AV_SAMPLE_FMT_FLTP`, any channel count; output
//!   `AV_PIX_FMT_YUVA444P`.
//! * `showspatial`: input `AV_SAMPLE_FMT_FLTP` and exactly 2 channels
//!   (stereo layout); output `AV_PIX_FMT_GBRP`.
//! * `showvolume`: input `AV_SAMPLE_FMT_FLTP`, any channel count; output
//!   `AV_PIX_FMT_RGBA`.
//! * `showwaves`/`showwavespic`: input `AV_SAMPLE_FMT_S16` (packed);
//!   output `AV_PIX_FMT_RGBA` (default/negotiated) or `AV_PIX_FMT_GRAY8`
//!   (selectable through [`ShowWavesFilter::out_format`]).
//! * `afwtdn`: input and output `AV_SAMPLE_FMT_DBLP`, any channel count.
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aformat`/`aresample` or a `format` filter, which is the
//! CLI's job in this crate too).
//!
//! # Port notes / limits
//!
//! * Runtime `process_command` updates, slice threading and timeline
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time. `ctx->is_disabled` pass-through is not modelled either.
//! * The pull-model `activate()` loops are exposed as buffering inside
//!   [`FilterInstance::filter_frame`] plus a `drain()` method that replays the
//!   EOF remainder exactly like `ff_inlink_consume_samples` does upstream
//!   (the remaining partial block is processed for `ahistogram`,
//!   `showvolume`, `showwaves` and `afwtdn`; `showspatial` only produces whole
//!   FFT windows).
//! * `showspatial` reuses this crate's `AV_TX_FLOAT_FFT` port
//!   ([`crate::filters48::FftCtx`], power-of-two lengths only) and its
//!   `generate_window_func`. A non-power-of-two `win_size` (upstream supports
//!   any length through compound transforms) is rejected with `EINVAL`.
//!   Like upstream, each produced window drains `min(hop_size, queued)`
//!   samples, so with `hop_size > win_size` the number of output frames
//!   depends on the input framing; the oracle pins `rate` so that
//!   `hop_size <= win_size` (framing invariant), and replay uses the
//!   documented 1024-sample input framing.
//! * `showvolume` needs `av_expr` for the colour LUT (provided by
//!   `rustmpeg-util`) and the `xga_font_data.c` CGA font for its text overlay
//!   (embedded here, same table as `filters46`). The fade/slide state of the
//!   persistent picture is kept across frames exactly like `s->out`; the
//!   output frame is a copy because upstream clones then makes it writable
//!   before drawing the text.
//! * `showwaves`/`showwavespic` handle both upstream filter classes of
//!   `avf_showwaves.c`; `showwavespic` queues its audio frames until EOF and
//!   emits the single picture from [`ShowWavesFilter::drain`].
//! * `afwtdn`: `subbands_to_free` pointer offsets are modelled explicitly
//!   ([`ChannelParams`]); upstream's `in[level-1] - add` reads before the
//!   allocated subband buffer on the first frame (an upstream out-of-bounds
//!   read of heap padding), this port clamps the index to 0. The oracle
//!   fixtures match byte-exactly. `conv_down`'s in-place call
//!   (`tempa` as both input and low output) is modelled with a copy, which is
//!   equivalent because the input cursor always stays ahead of the written
//!   index. The `samples` block size is fixed at configure time; the EOF
//!   overlap tail is produced by [`AFwtdnFilter::drain`].
//! * `showvolume`/`showwaves` text/coordinate writes are bounds-checked
//!   (upstream would write out of bounds for degenerate option combinations
//!   such as `h=1`); valid sizes behave identically.
//! * C `printf`-style text (`%.2f`) is rendered with Rust's formatter, which
//!   is correctly rounded like glibc/msvcrt for these values.
//! * The sample data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//!
//! # Skipped template paths
//!
//! * `avf_ahistogram.c`, `avf_showspatial.c`, `avf_showvolume.c`,
//!   `avf_showwaves.c`: scalar C, no `*_template.c` and no per-architecture
//!   DSP file.
//! * `af_afwtdn.c`: scalar C, no `*_template.c` and no per-architecture DSP
//!   file; `-cpuflags 0` changes nothing.
//! * All five: `query_formats` negotiation (advertised as pad lists), the
//!   `activate()`/`request_frame()` scheduling (modelled by the buffering
//!   above), `process_command` plumbing and
//!   `AVFILTER_FLAG_SUPPORT_TIMELINE_*` / `ctx->is_disabled` handling.
//! * `avf_showspatial.c`: slice threading (`ff_filter_execute` over the two
//!   channels) - one job per channel is byte-identical.
//! * `af_afwtdn.c`: slice threading over channels and the runtime
//!   `profile` re-arming in `process_command`.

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
    clippy::redundant_clone,
    clippy::large_stack_arrays,
    clippy::assign_op_pattern,
    clippy::manual_clamp,
    clippy::if_same_then_else
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_FLTP;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVRational, av_parse_video_rate, av_parse_video_size, av_rescale,
    av_rescale_q,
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

/// `AV_OPT_TYPE_FLOAT`: range-check the double and store it narrowed.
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

fn av_inv_q(q: AVRational) -> AVRational {
    AVRational {
        num: q.den,
        den: q.num,
    }
}

fn read_f32(s: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

/// `av_clipf` with the C macro's NaN behaviour (returns the input).
fn av_clipf(a: f32, min: f32, max: f32) -> f32 {
    if a > max {
        max
    } else if a < min {
        min
    } else {
        a
    }
}

/// `av_clip_uint8` (argument is an int in C).
fn av_clip_uint8(a: i32) -> u8 {
    if a < 0 {
        0
    } else if a > 255 {
        255
    } else {
        a as u8
    }
}

/// `lrintf()` under the default (nearest-even) rounding mode.
fn lrintf(v: f32) -> i32 {
    v.round_ties_even() as i32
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

// =============================================================== ahistogram
//
// libavfilter/avf_ahistogram.c

pub const AHIST_DMODE_SINGLE: i64 = 0;
pub const AHIST_DMODE_SEPARATE: i64 = 1;

pub const AHIST_SCALE_LINEAR: i64 = 0;
pub const AHIST_SCALE_SQRT: i64 = 1;
pub const AHIST_SCALE_CBRT: i64 = 2;
pub const AHIST_SCALE_LOG: i64 = 3;
pub const AHIST_SCALE_RLOG: i64 = 4;

pub const AHIST_ASCALE_LINEAR: i64 = 0;
pub const AHIST_ASCALE_LOG: i64 = 1;

pub const AHIST_SLIDE_REPLACE: i64 = 0;
pub const AHIST_SLIDE_SCROLL: i64 = 1;

pub const AHIST_HMODE_ABS: i64 = 0;
pub const AHIST_HMODE_SIGN: i64 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AHistBin {
    LinAbs,
    LinSign,
    LogAbs,
    LogSign,
}

/// `avf_ahistogram.c` - convert input audio to histogram video output.
pub struct AHistogramFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w: i32,
    pub h: i32,
    pub frame_rate: AVRational,
    pub dmode: i32,
    pub scale: i32,
    pub ascale: i32,
    pub acount: i32,
    pub rheight: f32,
    pub slide: i32,
    pub hmode: i32,
    achistogram: Vec<u64>,
    shistogram: Vec<u64>,
    histogram_h: i32,
    ypos: i32,
    dchannels: i32,
    count: i32,
    frame_count: i32,
    combine_buffer: Vec<f32>,
    /// `s->in[101]`: per-frame per-channel FLTP samples.
    history: Vec<Option<Vec<Vec<f32>>>>,
    first: usize,
    nb_samples: usize,
    /// Persistent YUVA444P picture (`s->out`).
    out_y: Vec<u8>,
    out_u: Vec<u8>,
    out_v: Vec<u8>,
    out_a: Vec<u8>,
    out_alloc: bool,
    get_bin: AHistBin,
    /// Sample FIFO per channel (`ff_inlink_consume_samples`).
    fifo: Vec<VecDeque<f32>>,
    channels: usize,
    pending: VecDeque<AVFrame>,
    time_base: AVRational,
    out_time_base: AVRational,
    sample_rate: i32,
    next_pts: i64,
    pts_init: bool,
}

impl AHistogramFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w: 1280,
            h: 720,
            frame_rate: AVRational::new(25, 1),
            dmode: AHIST_DMODE_SINGLE as i32,
            scale: AHIST_SCALE_LOG as i32,
            ascale: AHIST_ASCALE_LOG as i32,
            acount: 1,
            rheight: 0.10,
            slide: AHIST_SLIDE_REPLACE as i32,
            hmode: AHIST_HMODE_ABS as i32,
            achistogram: Vec::new(),
            shistogram: Vec::new(),
            histogram_h: 0,
            ypos: 0,
            dchannels: 0,
            count: 1,
            frame_count: 0,
            combine_buffer: Vec::new(),
            history: vec![None; 101],
            first: 0,
            nb_samples: 0,
            out_y: Vec::new(),
            out_u: Vec::new(),
            out_v: Vec::new(),
            out_a: Vec::new(),
            out_alloc: false,
            get_bin: AHistBin::LogAbs,
            fifo: Vec::new(),
            channels: 0,
            pending: VecDeque::new(),
            time_base: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            sample_rate: 0,
            next_pts: 0,
            pts_init: false,
        };
        walk_opts(
            args,
            &[
                "dmode", "rate", "size", "scale", "ascale", "acount", "rheight", "slide", "hmode",
            ],
            |key, val| match key {
                "dmode" => {
                    s.dmode = parse_int_named(
                        val,
                        &[
                            ("single", AHIST_DMODE_SINGLE),
                            ("separate", AHIST_DMODE_SEPARATE),
                        ],
                        0.0,
                        1.0,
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
                "scale" => {
                    s.scale = parse_int_named(
                        val,
                        &[
                            ("lin", AHIST_SCALE_LINEAR),
                            ("sqrt", AHIST_SCALE_SQRT),
                            ("cbrt", AHIST_SCALE_CBRT),
                            ("log", AHIST_SCALE_LOG),
                            ("rlog", AHIST_SCALE_RLOG),
                        ],
                        0.0,
                        4.0,
                    )? as i32;
                    Ok(())
                }
                "ascale" => {
                    s.ascale = parse_int_named(
                        val,
                        &[("lin", AHIST_ASCALE_LINEAR), ("log", AHIST_ASCALE_LOG)],
                        0.0,
                        1.0,
                    )? as i32;
                    Ok(())
                }
                "acount" => {
                    s.acount = parse_int_opt(val, -1.0, 100.0)? as i32;
                    Ok(())
                }
                "rheight" => {
                    s.rheight = parse_float_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "slide" => {
                    s.slide = parse_int_named(
                        val,
                        &[
                            ("replace", AHIST_SLIDE_REPLACE),
                            ("scroll", AHIST_SLIDE_SCROLL),
                        ],
                        0.0,
                        1.0,
                    )? as i32;
                    Ok(())
                }
                "hmode" => {
                    s.hmode = parse_int_named(
                        val,
                        &[("abs", AHIST_HMODE_ABS), ("sign", AHIST_HMODE_SIGN)],
                        0.0,
                        1.0,
                    )? as i32;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(Box::new(s))
    }

    fn config_input(&mut self, link: &Link) {
        self.nb_samples = (av_rescale(
            i64::from(link.sample_rate),
            i64::from(self.frame_rate.den),
            i64::from(self.frame_rate.num),
        )
        .max(1)) as usize;
        self.dchannels = if self.dmode as i64 == AHIST_DMODE_SINGLE {
            1
        } else {
            link.channels.max(0)
        };
        self.shistogram = vec![0u64; (self.w * self.dchannels) as usize];
        self.achistogram = vec![0u64; (self.w * self.dchannels) as usize];
    }

    fn config_output(&mut self, _link: &Link) {
        self.histogram_h = (self.h as f64 * self.rheight as f64) as i32;
        self.ypos = self.histogram_h;
        self.get_bin = match (self.ascale as i64, self.hmode as i64) {
            (AHIST_ASCALE_LINEAR, AHIST_HMODE_ABS) => AHistBin::LinAbs,
            (AHIST_ASCALE_LINEAR, AHIST_HMODE_SIGN) => AHistBin::LinSign,
            (AHIST_ASCALE_LOG, AHIST_HMODE_ABS) => AHistBin::LogAbs,
            (AHIST_ASCALE_LOG, AHIST_HMODE_SIGN) => AHistBin::LogSign,
            _ => AHistBin::LinAbs,
        };
        if self.dmode as i64 == AHIST_DMODE_SEPARATE {
            self.combine_buffer = vec![0.0f32; (self.w * 3) as usize];
        }
    }

    fn get_bin_value(&self, in_v: f32, w: i32) -> usize {
        let wf = w as f32;
        match self.get_bin {
            AHistBin::LinAbs => lrintf(av_clipf(in_v.abs(), 0.0, 1.0) * (wf - 1.0)) as usize,
            AHistBin::LinSign => {
                lrintf((1.0 + av_clipf(in_v, -1.0, 1.0)) * 0.5 * (wf - 1.0)) as usize
            }
            AHistBin::LogAbs => {
                lrintf(av_clipf(1.0 + in_v.abs().log10() / 6.0, 0.0, 1.0) * (wf - 1.0)) as usize
            }
            AHistBin::LogSign => {
                let sign = if in_v > 0.0 {
                    1
                } else if in_v < 0.0 {
                    -1
                } else {
                    0
                };
                (w / 2) as usize
                    + (sign
                        * lrintf(
                            av_clipf(1.0 + in_v.abs().log10() / 6.0, 0.0, 1.0) * (w as f32 / 2.0),
                        )) as usize
            }
        }
    }

    /// C `filter_frame()` after `ff_inlink_consume_samples` handed out a
    /// frame of `samples` (per channel, FLTP).
    fn process_block(&mut self, samples: Vec<Vec<f32>>, pts: i64, in_tb: AVRational) {
        let nb_samples = samples[0].len();
        let h_hist = self.histogram_h;
        let w = self.w as usize;
        let mut acmax: u64 = 1;

        if !self.out_alloc || self.out_y.len() != (self.w * self.h) as usize {
            let n = (self.w * self.h) as usize;
            self.out_y = vec![0u8; n];
            self.out_u = vec![0u8; n];
            self.out_v = vec![0u8; n];
            self.out_a = vec![0u8; n];
            for row in h_hist..self.h {
                let o = row as usize * w;
                for i in 0..w {
                    self.out_y[o + i] = 0;
                    self.out_u[o + i] = 127;
                    self.out_v[o + i] = 127;
                    self.out_a[o + i] = 0;
                }
            }
            self.out_alloc = true;
        }

        if self.dmode as i64 == AHIST_DMODE_SEPARATE {
            for y in 0..w {
                self.combine_buffer[3 * y] = 0.0;
                self.combine_buffer[3 * y + 1] = 127.5;
                self.combine_buffer[3 * y + 2] = 127.5;
            }
        }

        for row in 0..h_hist {
            let o = row as usize * w;
            for i in 0..w {
                self.out_y[o + i] = 0;
                self.out_u[o + i] = 127;
                self.out_v[o + i] = 127;
                self.out_a[o + i] = 0;
            }
        }

        self.first = self.frame_count as usize;

        for c in 0..self.channels {
            let base = if self.dmode as i64 == AHIST_DMODE_SINGLE {
                0
            } else {
                c
            } * w;
            let src = &samples[c];
            for n in 0..nb_samples {
                let bin = self.get_bin_value(src[n], self.w);
                self.achistogram[base + bin] = self.achistogram[base + bin].wrapping_add(1);
            }
            if self.count >= 0 {
                if let Some(old) = &self.history[self.first] {
                    let old_src = &old[c];
                    for n in 0..nb_samples {
                        let bin = self.get_bin_value(old_src[n], self.w);
                        self.shistogram[base + bin] = self.shistogram[base + bin].wrapping_add(1);
                    }
                }
            }
        }

        self.history[self.frame_count as usize] = Some(samples);
        self.frame_count += 1;
        if self.frame_count > self.count {
            self.frame_count = 0;
        }

        for n in 0..(w * self.dchannels as usize) {
            acmax = acmax.max(self.achistogram[n].wrapping_sub(self.shistogram[n]));
        }

        let h_total = self.h as usize;
        let has_bottom = self.h - h_hist > 0;
        let ypos = self.ypos as usize;
        for c in 0..self.dchannels as usize {
            let mut yf = 0.0f32;
            let mut uf = 0.0f32;
            let mut vf = 0.0f32;
            if self.dmode as i64 == AHIST_DMODE_SEPARATE {
                // C: float yf/uf/vf but the sin/cos argument and call are
                // double; each compound assignment rounds back to float.
                yf = 255.0 / self.dchannels as f32;
                uf = (f64::from(yf) * std::f64::consts::PI) as f32;
                vf = uf;
                let arg = (2.0 * std::f64::consts::PI * c as f64) / f64::from(self.dchannels);
                uf = (f64::from(uf) * 0.5 * arg.sin()) as f32;
                vf = (f64::from(vf) * 0.5 * arg.cos()) as f32;
            }
            for n in 0..w {
                let a = self.achistogram[c * w + n].wrapping_sub(self.shistogram[c * w + n]) as f64;
                let aa = match self.scale as i64 {
                    AHIST_SCALE_LINEAR => a / acmax as f64,
                    AHIST_SCALE_SQRT => a.sqrt() / (acmax as f64).sqrt(),
                    AHIST_SCALE_CBRT => a.cbrt() / (acmax as f64).cbrt(),
                    AHIST_SCALE_LOG => (a + 1.0).log2() / (acmax as f64 + 1.0).log2(),
                    AHIST_SCALE_RLOG => {
                        let mut v = 1.0 - (a + 1.0).log2() / (acmax as f64 + 1.0).log2();
                        if v == 1.0 {
                            v = 0.0;
                        }
                        v
                    }
                    _ => 0.0,
                };
                let mut h = (aa * f64::from(h_hist - 1)) as i32;

                if self.dmode as i64 == AHIST_DMODE_SINGLE {
                    let start = h_hist - h;
                    let end = h_hist;
                    for y in start..end {
                        if y < 0 || y >= self.h {
                            continue;
                        }
                        let o = y as usize * w + n;
                        self.out_y[o] = 255;
                        self.out_a[o] = 255;
                    }
                    if has_bottom {
                        h = (aa * 255.0) as i32;
                        let o = ypos * w + n;
                        self.out_y[o] = av_clip_uint8(h);
                        self.out_u[o] = 127;
                        self.out_v[o] = 127;
                        self.out_a[o] = 255;
                    }
                } else if self.dmode as i64 == AHIST_DMODE_SEPARATE {
                    let start = h_hist - h;
                    let end = h_hist;
                    if start >= 0 && end <= self.h {
                        let mut old = self.out_y[start as usize * w + n];
                        let mut y = start;
                        while y < end {
                            let o = y as usize * w + n;
                            if self.out_y[o] != old {
                                break;
                            }
                            old = self.out_y[o];
                            self.out_y[o] = av_clip_uint8(yf as i32);
                            self.out_u[o] = av_clip_uint8((128.0 + uf) as i32);
                            self.out_v[o] = av_clip_uint8((128.0 + vf) as i32);
                            self.out_a[o] = 255;
                            y += 1;
                        }
                    }
                    // C: float += double*float (accumulated in double, stored
                    // back as float each step).
                    self.combine_buffer[3 * n] =
                        (f64::from(self.combine_buffer[3 * n]) + aa * f64::from(yf)) as f32;
                    self.combine_buffer[3 * n + 1] =
                        (f64::from(self.combine_buffer[3 * n + 1]) + aa * f64::from(uf)) as f32;
                    self.combine_buffer[3 * n + 2] =
                        (f64::from(self.combine_buffer[3 * n + 2]) + aa * f64::from(vf)) as f32;
                }
            }
        }

        if has_bottom {
            if self.dmode as i64 == AHIST_DMODE_SEPARATE {
                for n in 0..w {
                    let o = ypos * w + n;
                    self.out_y[o] = self.combine_buffer[3 * n] as i32 as u8;
                    self.out_u[o] = self.combine_buffer[3 * n + 1] as i32 as u8;
                    self.out_v[o] = self.combine_buffer[3 * n + 2] as i32 as u8;
                    self.out_a[o] = 255;
                }
            }
            if self.slide as i64 == AHIST_SLIDE_SCROLL {
                for p in 0..4 {
                    let (plane, ls) = match p {
                        0 => (&mut self.out_y, w),
                        1 => (&mut self.out_u, w),
                        2 => (&mut self.out_v, w),
                        _ => (&mut self.out_a, w),
                    };
                    let _ = ls;
                    for y in (h_hist as usize + 1..h_total).rev() {
                        let (dst, src) = (y * w, (y - 1) * w);
                        plane.copy_within(src..src + w, dst);
                    }
                }
            }
            self.ypos += 1;
            if self.slide as i64 == AHIST_SLIDE_SCROLL || self.ypos >= self.h {
                self.ypos = h_hist;
            }
        }

        // pts bookkeeping (not part of the raw stream comparison)
        if !self.pts_init {
            self.next_pts = pts;
            self.pts_init = true;
        }
        let mut out = video_frame_planes(
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P,
            self.w,
            self.h,
            w,
            vec![
                self.out_y.clone(),
                self.out_u.clone(),
                self.out_v.clone(),
                self.out_a.clone(),
            ],
        );
        out.pts = av_rescale_q(self.next_pts, in_tb, self.out_time_base);
        out.duration = 1;
        self.next_pts += nb_samples as i64;
        self.pending.push_back(out);
    }
}

impl FilterInstance for AHistogramFilter {
    fn name(&self) -> &str {
        "ahistogram"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels == 0 {
            return Err(EINVAL);
        }
        self.time_base = link.time_base;
        self.out_time_base = av_inv_q(self.frame_rate);
        self.sample_rate = link.sample_rate;
        self.count = self.acount;
        self.fifo = (0..self.channels).map(|_| VecDeque::new()).collect();
        self.config_input(link);
        self.config_output(link);
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let ch = channels_of(&frame, link);
        if ch != self.channels {
            return Err(EINVAL);
        }
        for c in 0..ch {
            let p = frame.plane(c);
            for i in 0..ns {
                self.fifo[c].push_back(read_f32(p, i));
            }
        }
        while self.fifo.first().map_or(0, VecDeque::len) >= self.nb_samples {
            let mut block = Vec::with_capacity(self.channels);
            for c in 0..self.channels {
                let mut v = Vec::with_capacity(self.nb_samples);
                for _ in 0..self.nb_samples {
                    v.push(self.fifo[c].pop_front().unwrap_or(0.0));
                }
                block.push(v);
            }
            self.process_block(block, frame.pts, link.time_base);
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

impl AHistogramFilter {
    /// EOF: `ff_inlink_consume_samples` hands out the remaining partial block.
    pub fn drain(&mut self) -> Vec<AVFrame> {
        let rem = self.fifo.first().map_or(0, VecDeque::len);
        if rem > 0 {
            let mut block = Vec::with_capacity(self.channels);
            for c in 0..self.channels {
                let mut v = Vec::with_capacity(rem);
                for _ in 0..rem {
                    v.push(self.fifo[c].pop_front().unwrap_or(0.0));
                }
                block.push(v);
            }
            let (pts, tb) = (self.next_pts, self.time_base);
            self.process_block(block, pts, tb);
        }
        self.pending.drain(..).collect()
    }
}

// =============================================================== showspatial
//
// libavfilter/avf_showspatial.c

use crate::filters48::{Cpx, FftCtx, WFUNC_HANNING, generate_window_func};

/// `avf_showspatial.c` - convert input audio to a spatial video output.
pub struct ShowSpatialFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w: i32,
    pub h: i32,
    pub frame_rate: AVRational,
    pub win_size: i32,
    pub win_func: i32,
    fft: [Option<FftCtx>; 2],
    fft_data: [Vec<Cpx>; 2],
    fft_tdata: [Vec<Cpx>; 2],
    window: Vec<f32>,
    hop_size: i32,
    fifo: Vec<VecDeque<f32>>,
    consumed: i64,
    pts: i64,
    channels: usize,
    pending: VecDeque<AVFrame>,
    time_base: AVRational,
    out_time_base: AVRational,
    sample_rate: i32,
}

impl ShowSpatialFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w: 512,
            h: 512,
            frame_rate: AVRational::new(25, 1),
            win_size: 4096,
            win_func: WFUNC_HANNING,
            fft: [None, None],
            fft_data: [Vec::new(), Vec::new()],
            fft_tdata: [Vec::new(), Vec::new()],
            window: Vec::new(),
            hop_size: 0,
            fifo: Vec::new(),
            consumed: 0,
            pts: 0,
            channels: 0,
            pending: VecDeque::new(),
            time_base: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            sample_rate: 0,
        };
        walk_opts(
            args,
            &["size", "win_size", "win_func", "rate"],
            |key, val| match key {
                "size" | "s" => {
                    let (w, h) = av_parse_video_size(&strip_quotes(val))?;
                    s.w = w;
                    s.h = h;
                    Ok(())
                }
                "win_size" => {
                    s.win_size = parse_int_opt(val, 1024.0, 65536.0)? as i32;
                    Ok(())
                }
                "win_func" => {
                    let names: Vec<(&str, i64)> = crate::filters48::WINDOW_NAMES
                        .iter()
                        .map(|&(n, v)| (n, v as i64))
                        .collect();
                    s.win_func = parse_int_named(val, &names, 0.0, 20.0)? as i32;
                    Ok(())
                }
                "rate" | "r" => {
                    s.frame_rate = av_parse_video_rate(&strip_quotes(val))?;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(Box::new(s))
    }

    fn config_output(&mut self, link: &Link) -> Result<(), i32> {
        self.out_time_base = av_inv_q(self.frame_rate);
        // This crate's AV_TX port covers power-of-two FFT lengths only.
        if !(self.win_size as usize).is_power_of_two() {
            return Err(EINVAL);
        }
        for i in 0..2 {
            self.fft[i] = Some(FftCtx::new(self.win_size as usize, false));
            self.fft_tdata[i] = vec![Cpx::default(); self.win_size as usize];
            self.fft_data[i] = vec![Cpx::default(); self.win_size as usize];
        }
        let mut overlap = 0.0f32;
        self.window = vec![0.0f32; self.win_size as usize];
        generate_window_func(
            &mut self.window,
            self.win_size as usize,
            self.win_func,
            &mut overlap,
        );
        self.hop_size = (av_rescale(
            i64::from(link.sample_rate),
            i64::from(self.frame_rate.den),
            i64::from(self.frame_rate.num),
        ) as i32)
            .max(1);
        self.fifo = (0..self.channels).map(|_| VecDeque::new()).collect();
        Ok(())
    }

    fn run_channel_fft(&mut self, ch: usize, samples: &[Vec<f32>]) {
        let p = &samples[ch];
        for n in 0..p.len() {
            self.fft_tdata[ch][n] = Cpx {
                re: p[n] * self.window[n],
                im: 0.0,
            };
        }
        let fft = self.fft[ch].as_ref().unwrap();
        let mut dst = std::mem::take(&mut self.fft_data[ch]);
        fft.run(&self.fft_tdata[ch], &mut dst);
        self.fft_data[ch] = dst;
    }

    /// `draw_dot()`: writes `value` in a plus shape around `(x, y)`.
    fn draw_dot(plane: &mut [u8], linesize: usize, x: usize, y: usize, value: i32) {
        let v = value as u8;
        let o = y * linesize + x;
        // Upstream would write through the frame pointer; a degenerate
        // `size` can put the plus shape outside the plane, so skip instead
        // of panicking.
        if o < 1 || o + 1 >= plane.len() || o < linesize || o + linesize >= plane.len() {
            return;
        }
        plane[o] = v;
        plane[o + 1] = v;
        plane[o - 1] = v;
        plane[o + linesize] = v;
        plane[o - linesize] = v;
    }

    fn draw_spatial(&mut self) -> AVFrame {
        let h = self.h - 2;
        let w = self.w - 2;
        let z = (self.win_size / 2) as usize;
        let width = self.w as usize;
        let height = self.h as usize;
        let mut g = vec![0u8; width * height];
        let mut b = vec![0u8; width * height];
        let mut r = vec![0u8; width * height];
        let two_pi = 2.0f32 * std::f32::consts::PI;

        for j in 0..z {
            let idx = z - 1 - j;
            let l = self.fft_data[0][idx].re.hypot(self.fft_data[0][idx].im);
            let rr = self.fft_data[1][idx].re.hypot(self.fft_data[1][idx].im);
            let sum = l + rr;
            let lp = self.fft_data[0][idx].im.atan2(self.fft_data[0][idx].re);
            let rp = self.fft_data[1][idx].im.atan2(self.fft_data[1][idx].re);
            let diffp = ((rp - lp) / two_pi + 1.0) * 0.5;
            let diff = (if sum < 0.000001 { 0.0 } else { (rr - l) / sum }) * 0.5 + 0.5;
            let cr = av_clipf((l / sum).cbrt(), 0.0, 1.0) * 255.0;
            let cb = av_clipf((rr / sum).cbrt(), 0.0, 1.0) * 255.0;
            let cg = diffp * 255.0;
            let x = av_clip((w as f32 * diff) as i32, 0, w - 2) as usize + 1;
            let y = av_clip((h as f32 * diffp) as i32, 0, h - 2) as usize + 1;

            Self::draw_dot(&mut g, width, x, y, cg as i32);
            Self::draw_dot(&mut b, width, x, y, cb as i32);
            Self::draw_dot(&mut r, width, x, y, cr as i32);
        }

        let mut out = video_frame_planes(
            rustmpeg_util::pixfmt::AV_PIX_FMT_GBRP,
            self.w,
            self.h,
            width,
            vec![g, b, r],
        );
        out.sample_aspect_ratio = AVRational::new(1, 1);
        out.duration = 1;
        out
    }

    fn produce(&mut self) {
        let ns = self.win_size as usize;
        let mut samples: Vec<Vec<f32>> = Vec::with_capacity(self.channels);
        for ch in 0..self.channels {
            samples.push(self.fifo[ch].iter().take(ns).copied().collect());
        }
        for ch in 0..self.channels {
            self.run_channel_fft(ch, &samples);
        }
        let mut out = self.draw_spatial();
        out.pts = av_rescale_q(self.pts + self.consumed, self.time_base, self.out_time_base);
        self.consumed += i64::from(self.hop_size);
        for ch in 0..self.channels {
            for _ in 0..(self.hop_size as usize).min(self.fifo[ch].len()) {
                self.fifo[ch].pop_front();
            }
        }
        self.pending.push_back(out);
    }
}

fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

impl FilterInstance for ShowSpatialFilter {
    fn name(&self) -> &str {
        "showspatial"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![rustmpeg_util::pixfmt::AV_PIX_FMT_GBRP]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels != 2 {
            return Err(EINVAL);
        }
        self.time_base = link.time_base;
        self.sample_rate = link.sample_rate;
        self.config_output(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let ch = channels_of(&frame, link);
        if ch != self.channels {
            return Err(EINVAL);
        }
        self.pts = frame.pts;
        self.consumed = 0;
        for c in 0..ch {
            let p = frame.plane(c);
            for i in 0..ns {
                self.fifo[c].push_back(read_f32(p, i));
            }
        }
        while self.fifo.first().map_or(0, VecDeque::len) >= self.win_size as usize {
            self.produce();
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

impl ShowSpatialFilter {
    /// EOF: keep producing whole windows; the tail shorter than `win_size`
    /// is dropped (C never peeks an incomplete window).
    pub fn drain(&mut self) -> Vec<AVFrame> {
        while self.fifo.first().map_or(0, VecDeque::len) >= self.win_size as usize {
            self.produce();
        }
        self.pending.drain(..).collect()
    }
}

// =============================================================== showvolume
//
// libavfilter/avf_showvolume.c

use rustmpeg_util::{
    AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC, AVChannelLayout, AVExpr, av_expr_eval,
    av_expr_parse,
};

const VOL_VAR_VOLUME: usize = 0;
const VOL_VAR_CHANNEL: usize = 1;
const VOL_VAR_PEAK: usize = 2;
const VOL_VAR_VARS_NB: usize = 3;

pub const SHOWVOLUME_DISPLAY_LINEAR: i64 = 0;
pub const SHOWVOLUME_DISPLAY_LOG: i64 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum VolumeMeter {
    Peak,
    Rms,
}

/// `avf_showvolume.c` - convert input audio volume to video output.
pub struct ShowVolumeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w: i32,
    pub h: i32,
    pub b: i32,
    pub fade: f64,
    pub frame_rate: AVRational,
    pub color: String,
    pub orientation: i32,
    pub step: i32,
    pub bgopacity: f32,
    pub mode: i32,
    pub draw_text: bool,
    pub draw_volume: bool,
    pub draw_persistent_duration: f64,
    pub persistant_max_rgba: [u8; 4],
    pub display_scale: i32,
    nb_samples: usize,
    c_expr: Option<AVExpr>,
    values: Vec<f64>,
    color_lut: Vec<u32>,
    max: Vec<f32>,
    persistent_max_frames: i32,
    max_persistent: Vec<f32>,
    nb_frames_max_display: Vec<i32>,
    meter: VolumeMeter,
    out: Vec<u8>,
    out_w: i32,
    out_h: i32,
    fifo: Vec<VecDeque<f32>>,
    channels: usize,
    pending: VecDeque<AVFrame>,
    time_base: AVRational,
    out_time_base: AVRational,
    sample_rate: i32,
    channel_layout: AVChannelLayout,
}

impl ShowVolumeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w: 400,
            h: 20,
            b: 1,
            fade: 0.95,
            frame_rate: AVRational::new(25, 1),
            color: "PEAK*255+floor((1-PEAK)*255)*256+0xff000000".to_string(),
            orientation: 0,
            step: 0,
            bgopacity: 0.0,
            mode: 0,
            draw_text: true,
            draw_volume: true,
            draw_persistent_duration: 0.0,
            persistant_max_rgba: [255, 165, 0, 255],
            display_scale: SHOWVOLUME_DISPLAY_LINEAR as i32,
            nb_samples: 0,
            c_expr: None,
            values: Vec::new(),
            color_lut: Vec::new(),
            max: Vec::new(),
            persistent_max_frames: 0,
            max_persistent: Vec::new(),
            nb_frames_max_display: Vec::new(),
            meter: VolumeMeter::Peak,
            out: Vec::new(),
            out_w: 0,
            out_h: 0,
            fifo: Vec::new(),
            channels: 0,
            pending: VecDeque::new(),
            time_base: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            sample_rate: 0,
            channel_layout: AVChannelLayout {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: 0,
                mask: 0,
                map: Vec::new(),
            },
        };
        walk_opts(
            args,
            &[
                "rate", "b", "w", "h", "f", "c", "t", "v", "dm", "dmc", "o", "s", "p", "m", "ds",
            ],
            |key, val| match key {
                "rate" | "r" => {
                    s.frame_rate = av_parse_video_rate(&strip_quotes(val))?;
                    Ok(())
                }
                "b" => {
                    s.b = parse_int_opt(val, 0.0, 5.0)? as i32;
                    Ok(())
                }
                "w" => {
                    s.w = parse_int_opt(val, 80.0, 8192.0)? as i32;
                    Ok(())
                }
                "h" => {
                    s.h = parse_int_opt(val, 1.0, 900.0)? as i32;
                    Ok(())
                }
                "f" => {
                    s.fade = parse_double_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "c" => {
                    s.color = strip_quotes(val);
                    Ok(())
                }
                "t" => {
                    s.draw_text = parse_bool_opt(val)?;
                    Ok(())
                }
                "v" => {
                    s.draw_volume = parse_bool_opt(val)?;
                    Ok(())
                }
                "dm" => {
                    s.draw_persistent_duration = parse_double_opt(val, 0.0, 9000.0)?;
                    Ok(())
                }
                "dmc" => {
                    s.persistant_max_rgba = rustmpeg_util::av_parse_color(&strip_quotes(val))?;
                    Ok(())
                }
                "o" => {
                    s.orientation = parse_int_named(val, &[("h", 0), ("v", 1)], 0.0, 1.0)? as i32;
                    Ok(())
                }
                "s" => {
                    s.step = parse_int_opt(val, 0.0, 5.0)? as i32;
                    Ok(())
                }
                "p" => {
                    s.bgopacity = parse_float_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "m" => {
                    s.mode = parse_int_named(val, &[("p", 0), ("r", 1)], 0.0, 1.0)? as i32;
                    Ok(())
                }
                "ds" => {
                    s.display_scale = parse_int_named(
                        val,
                        &[
                            ("lin", SHOWVOLUME_DISPLAY_LINEAR),
                            ("log", SHOWVOLUME_DISPLAY_LOG),
                        ],
                        0.0,
                        1.0,
                    )? as i32;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(Box::new(s))
    }

    fn init_expr(&mut self) -> Result<(), i32> {
        self.c_expr = Some(av_expr_parse(
            &self.color,
            &["VOLUME", "CHANNEL", "PEAK"],
            &[],
            &[],
            &[],
            &[],
        )?);
        Ok(())
    }

    fn config_input(&mut self, link: &Link) {
        self.nb_samples = (av_rescale(
            i64::from(link.sample_rate),
            i64::from(self.frame_rate.den),
            i64::from(self.frame_rate.num),
        )
        .max(1)) as usize;
        self.values = vec![0.0; self.channels * VOL_VAR_VARS_NB];
        self.color_lut = vec![0u32; self.w as usize * self.channels];
        self.max = vec![0.0f32; self.channels];
        self.meter = if self.mode == 0 {
            VolumeMeter::Peak
        } else {
            VolumeMeter::Rms
        };
        if self.draw_persistent_duration > 0.0 {
            self.persistent_max_frames =
                ((self.frame_rate.q2d() * self.draw_persistent_duration).max(1.0)) as i32;
            self.max_persistent = vec![0.0f32; self.channels * self.persistent_max_frames as usize];
            self.nb_frames_max_display =
                vec![0i32; self.channels * self.persistent_max_frames as usize];
        }
    }

    fn config_output(&mut self) {
        if self.orientation != 0 {
            self.out_h = self.w;
            self.out_w = self.h * self.channels as i32 + (self.channels as i32 - 1) * self.b;
        } else {
            self.out_w = self.w;
            self.out_h = self.h * self.channels as i32 + (self.channels as i32 - 1) * self.b;
        }
        self.out_time_base = av_inv_q(self.frame_rate);
        let w = self.w as usize;
        let mut opaque = ();
        for ch in 0..self.channels {
            for i in 0..w {
                let max = i as f32 / (w - 1) as f32;
                self.values[ch * VOL_VAR_VARS_NB + VOL_VAR_PEAK] = f64::from(max);
                self.values[ch * VOL_VAR_VARS_NB + VOL_VAR_VOLUME] = 20.0 * f64::from(max).log10();
                self.values[ch * VOL_VAR_VARS_NB + VOL_VAR_CHANNEL] = ch as f64;
                let v = match &mut self.c_expr {
                    Some(e) => av_expr_eval(
                        e,
                        &self.values[ch * VOL_VAR_VARS_NB..ch * VOL_VAR_VARS_NB + VOL_VAR_VARS_NB],
                        &mut opaque,
                    ),
                    None => 0.0,
                };
                self.color_lut[ch * w + i] = v as u32;
            }
        }
    }

    fn clear_picture(&mut self) {
        let bg = ((self.bgopacity * 255.0) as u32) << 24;
        for px in self.out.chunks_exact_mut(4) {
            px.copy_from_slice(&bg.to_le_bytes());
        }
    }

    fn meter(mode: VolumeMeter, src: &[f32]) -> f32 {
        match mode {
            VolumeMeter::Peak => {
                let mut max = 0.0f32;
                for &v in src {
                    max = max.max(v.abs());
                }
                max
            }
            VolumeMeter::Rms => {
                let mut sum = 0.0f32;
                for &v in src {
                    sum += v * v;
                }
                (sum / src.len() as f32).sqrt()
            }
        }
    }

    fn calc_max_draw(&self, max: f32) -> i32 {
        let max_val = if self.display_scale as i64 == SHOWVOLUME_DISPLAY_LINEAR {
            max
        } else {
            let v = (0.21 * f64::from(max).log10() + 1.0) as f32;
            av_clipf(v, 0.0, 1.0)
        };
        if self.orientation != 0 {
            (self.out_h as f32 - self.out_h as f32 * max_val) as i32
        } else {
            (self.w as f32 * max_val) as i32
        }
    }

    fn calc_persistent_max(&mut self, max: f32, channel: usize) {
        if max >= self.max_persistent[channel]
            || self.nb_frames_max_display[channel] >= self.persistent_max_frames
        {
            self.max_persistent[channel] = max;
            self.nb_frames_max_display[channel] = 0;
        } else {
            self.nb_frames_max_display[channel] += 1;
        }
    }

    fn draw_max_line(&mut self, max_draw: i32, channel: usize) {
        let ls = self.out_w as usize * 4;
        if self.orientation != 0 {
            let base = max_draw as usize * ls + channel * (self.b + self.h) as usize * 4;
            for k in 0..self.h as usize {
                self.out[base + k * 4..base + k * 4 + 4].copy_from_slice(&self.persistant_max_rgba);
            }
        } else {
            for k in 0..self.h as usize {
                let base = (channel * self.h as usize + channel * self.b as usize + k) * ls
                    + max_draw as usize * 4;
                self.out[base..base + 4].copy_from_slice(&self.persistant_max_rgba);
            }
        }
    }

    /// Invert one RGBA pixel at a signed byte offset (out-of-picture
    /// positions are skipped instead of writing out of bounds like C).
    fn invert_px(pic: &mut [u8], pos: isize) {
        if pos < 0 {
            return;
        }
        let o = pos as usize;
        if o + 4 <= pic.len() {
            let v = u32::from_le_bytes([pic[o], pic[o + 1], pic[o + 2], pic[o + 3]]);
            pic[o..o + 4].copy_from_slice(&(!v).to_le_bytes());
        }
    }

    fn draw_text(&self, pic: &mut [u8], x: i32, y: i32, txt: &str, o: bool) {
        let font_height = 8usize;
        let linesize = self.out_w as usize * 4;
        for (i, ch) in txt.bytes().enumerate() {
            let glyph = ch as usize * font_height;
            if o {
                for char_y in (0..font_height).rev() {
                    let mut p = (y + i as i32 * 10) as isize * linesize as isize + x as isize * 4;
                    for mask_i in 0..8 {
                        let mask = 0x80u8 >> mask_i;
                        if CGA_FONT[glyph + font_height - 1 - char_y] & mask != 0 {
                            Self::invert_px(pic, p + char_y as isize * 4);
                        }
                        p += linesize as isize;
                    }
                }
            } else {
                let mut p = y as isize * linesize as isize + (x as isize + i as isize * 8) * 4;
                for char_y in 0..font_height {
                    for mask_i in 0..8 {
                        let mask = 0x80u8 >> mask_i;
                        if CGA_FONT[glyph + char_y] & mask != 0 {
                            Self::invert_px(pic, p);
                        }
                        p += 4;
                    }
                    p += linesize as isize - 8 * 4;
                }
            }
        }
    }

    fn process_block(&mut self, block: Vec<Vec<f32>>) {
        let f_fade = self.fade;
        let alpha = (self.bgopacity * 255.0) as u32;
        if f_fade < 1.0 && f_fade > 0.0 {
            for j in 0..self.out_h as usize {
                let base = j * self.out_w as usize * 4;
                for k in 0..self.out_w as usize {
                    let o = base + k * 4;
                    for c in 0..3 {
                        let v = f64::from(self.out[o + c]) * f_fade;
                        self.out[o + c] = v.max(0.0) as u8;
                    }
                    let v = f64::from(self.out[o + 3]) * f_fade;
                    self.out[o + 3] = v.max(f64::from(alpha)) as u8;
                }
            }
        } else if f_fade == 0.0 {
            self.clear_picture();
        }

        if self.orientation != 0 {
            for c in 0..self.channels {
                let lut_base = self.w as usize * c;
                self.max[c] = Self::meter(self.meter, &block[c]);
                let max = self.max[c];
                self.values[c * VOL_VAR_VARS_NB + VOL_VAR_VOLUME] = 20.0 * f64::from(max).log10();
                let max = av_clipf(max, 0.0, 1.0);
                let mut max_draw = self.calc_max_draw(max);
                let ls = self.out_w as usize * 4;
                let mut j = self.w - 1;
                while j >= max_draw {
                    let base = j as usize * ls + c * (self.b + self.h) as usize * 4;
                    for k in 0..self.h as usize {
                        self.out[base + k * 4..base + k * 4 + 4].copy_from_slice(
                            &self.color_lut[lut_base + (self.w - j - 1) as usize].to_le_bytes(),
                        );
                    }
                    if j & self.step != 0 {
                        j -= self.step;
                    }
                    j -= 1;
                }
                if self.draw_persistent_duration > 0.0 {
                    self.calc_persistent_max(max, c);
                    let pm = self.max_persistent[c];
                    max_draw = self.calc_max_draw(pm).max(0) - 1;
                    self.draw_max_line(max_draw.max(0), c);
                }
            }
        } else {
            for c in 0..self.channels {
                let lut_base = self.w as usize * c;
                self.max[c] = Self::meter(self.meter, &block[c]);
                let max = self.max[c];
                self.values[c * VOL_VAR_VARS_NB + VOL_VAR_VOLUME] = 20.0 * f64::from(max).log10();
                let max = av_clipf(max, 0.0, 1.0);
                let max_draw = self.calc_max_draw(max);
                let ls = self.out_w as usize * 4;
                for j in 0..self.h as usize {
                    let base = (c * self.h as usize + c * self.b as usize + j) * ls;
                    let mut k = 0i32;
                    while k < max_draw {
                        let o = base + k as usize * 4;
                        self.out[o..o + 4]
                            .copy_from_slice(&self.color_lut[lut_base + k as usize].to_le_bytes());
                        if k & self.step != 0 {
                            k += self.step;
                        }
                        k += 1;
                    }
                }
                if self.draw_persistent_duration > 0.0 {
                    self.calc_persistent_max(max, c);
                    let pm = self.max_persistent[c];
                    let md = (self.calc_max_draw(pm).max(0) - 1).max(0);
                    self.draw_max_line(md, c);
                }
            }
        }

        let mut pic = self.out.clone();
        if self.h >= 10 && self.draw_text {
            for c in 0..self.channels {
                let id = self.channel_layout.channel_from_index(c as u32);
                if id < 0 {
                    continue;
                }
                let name = AVChannelLayout::channel_name(id);
                if self.orientation != 0 {
                    let x = c as i32 * (self.h + self.b) + (self.h - 10) / 2;
                    self.draw_text(&mut pic, x, self.out_h - 35, &name, true);
                } else {
                    let y = c as i32 * (self.h + self.b) + (self.h - 8) / 2;
                    self.draw_text(&mut pic, 2, y, &name, false);
                }
            }
        }
        if self.h >= 8 && self.draw_volume {
            for c in 0..self.channels {
                let buf = format!("{:.2}", self.values[c * VOL_VAR_VARS_NB + VOL_VAR_VOLUME]);
                if self.orientation != 0 {
                    let x = c as i32 * (self.h + self.b) + (self.h - 8) / 2;
                    self.draw_text(&mut pic, x, 2, &buf, true);
                } else {
                    let x = (self.w - 8 * buf.len() as i32).max(0);
                    let y = c as i32 * (self.h + self.b) + (self.h - 8) / 2;
                    self.draw_text(&mut pic, x, y, &buf, false);
                }
            }
        }

        let mut out = video_frame_planes(
            rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA,
            self.out_w,
            self.out_h,
            self.out_w as usize * 4,
            vec![pic],
        );
        out.duration = 1;
        out.sample_aspect_ratio = AVRational::new(1, 1);
        self.pending.push_back(out);
    }
}

/// `av_match_name()` for one name: case-insensitive exact match against a
/// comma-separated list.
fn av_match_name(name: &str, names: &str) -> bool {
    names.split(',').any(|n| n.eq_ignore_ascii_case(name))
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

impl FilterInstance for ShowVolumeFilter {
    fn name(&self) -> &str {
        "showvolume"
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
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels == 0 {
            return Err(EINVAL);
        }
        self.channel_layout = if link.channel_layout != 0 {
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels: self.channels as i32,
                mask: link.channel_layout,
                map: Vec::new(),
            }
        } else {
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: self.channels as i32,
                mask: 0,
                map: Vec::new(),
            }
        };
        self.time_base = link.time_base;
        self.sample_rate = link.sample_rate;
        self.init_expr()?;
        self.config_input(link);
        self.config_output();
        self.fifo = (0..self.channels).map(|_| VecDeque::new()).collect();
        self.out = vec![0u8; (self.out_w * self.out_h * 4) as usize];
        self.clear_picture();
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let ch = channels_of(&frame, link);
        if ch != self.channels {
            return Err(EINVAL);
        }
        for c in 0..ch {
            let p = frame.plane(c);
            for i in 0..ns {
                self.fifo[c].push_back(read_f32(p, i));
            }
        }
        while self.fifo.first().map_or(0, VecDeque::len) >= self.nb_samples {
            let mut block = Vec::with_capacity(self.channels);
            for c in 0..self.channels {
                let mut v = Vec::with_capacity(self.nb_samples);
                for _ in 0..self.nb_samples {
                    v.push(self.fifo[c].pop_front().unwrap_or(0.0));
                }
                block.push(v);
            }
            self.process_block(block);
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

impl ShowVolumeFilter {
    /// EOF: the remaining partial block is processed like
    /// `ff_inlink_consume_samples` does upstream.
    pub fn drain(&mut self) -> Vec<AVFrame> {
        let rem = self.fifo.first().map_or(0, VecDeque::len);
        if rem > 0 {
            let mut block = Vec::with_capacity(self.channels);
            for c in 0..self.channels {
                let mut v = Vec::with_capacity(rem);
                for _ in 0..rem {
                    v.push(self.fifo[c].pop_front().unwrap_or(0.0));
                }
                block.push(v);
            }
            self.process_block(block);
        }
        self.pending.drain(..).collect()
    }
}

// =============================================================== showwaves
//
// libavfilter/avf_showwaves.c

pub const SHOWWAVES_MODE_POINT: i64 = 0;
pub const SHOWWAVES_MODE_LINE: i64 = 1;
pub const SHOWWAVES_MODE_P2P: i64 = 2;
pub const SHOWWAVES_MODE_CLINE: i64 = 3;

pub const SHOWWAVES_SCALE_LIN: i64 = 0;
pub const SHOWWAVES_SCALE_LOG: i64 = 1;
pub const SHOWWAVES_SCALE_SQRT: i64 = 2;
pub const SHOWWAVES_SCALE_CBRT: i64 = 3;

pub const SHOWWAVES_DRAW_SCALE: i64 = 0;
pub const SHOWWAVES_DRAW_FULL: i64 = 1;

pub const SHOWWAVES_FILTER_AVERAGE: i64 = 0;
pub const SHOWWAVES_FILTER_PEAK: i64 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaveGetH {
    Lin,
    Lin2,
    Log,
    Log2,
    Sqrt,
    Sqrt2,
    Cbrt,
    Cbrt2,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaveDrawKind {
    PointScale,
    PointFull,
    LineScale,
    LineFull,
    P2pScale,
    P2pFull,
    CLineScale,
    CLineFull,
    PointGray,
    LineGray,
    P2pGray,
    CLineGray,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaveFilterMode {
    Average,
    Peak,
}

fn ffsign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `avf_showwaves.c` - convert input audio to a video output.
pub struct ShowWavesFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w: i32,
    pub h: i32,
    pub rate: AVRational,
    pub colors: String,
    pub mode: i32,
    pub n: AVRational,
    pub split_channels: bool,
    pub scale: i32,
    pub draw_mode: i32,
    pub filter_mode: i32,
    /// Negotiated output pixel format (`None` = first advertised, RGBA).
    pub out_format: Option<i32>,
    single_pic: bool,
    buf_idx: i32,
    buf_idy: Vec<i16>,
    history: Vec<i16>,
    history_nb_samples: usize,
    history_index: usize,
    outpic: Vec<u8>,
    pic_alloc: bool,
    n_q: AVRational,
    q: AVRational,
    c: AVRational,
    pixstep: usize,
    fg: Vec<u8>,
    audio_frames: Vec<Vec<i16>>,
    total_samples: i64,
    sum: Vec<i64>,
    fifo: VecDeque<i16>,
    channels: usize,
    pending: VecDeque<AVFrame>,
    time_base: AVRational,
    out_time_base: AVRational,
    sample_rate: i32,
    get_h: WaveGetH,
    draw_kind: WaveDrawKind,
}

impl ShowWavesFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_common(args, false)
    }

    pub fn parse_pic(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_common(args, true)
    }

    fn parse_common(args: &str, single_pic: bool) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w: 600,
            h: 240,
            rate: AVRational::new(25, 1),
            colors: "red|green|blue|yellow|orange|lime|pink|magenta|brown".to_string(),
            mode: if single_pic {
                SHOWWAVES_MODE_CLINE as i32
            } else {
                SHOWWAVES_MODE_POINT as i32
            },
            n: AVRational::new(0, 1),
            split_channels: false,
            scale: 0,
            draw_mode: 0,
            filter_mode: 0,
            out_format: None,
            single_pic,
            buf_idx: 0,
            buf_idy: Vec::new(),
            history: Vec::new(),
            history_nb_samples: 0,
            history_index: 0,
            outpic: Vec::new(),
            pic_alloc: false,
            n_q: AVRational::new(0, 1),
            q: AVRational::new(0, 1),
            c: AVRational::new(0, 1),
            pixstep: 4,
            fg: Vec::new(),
            audio_frames: Vec::new(),
            total_samples: 0,
            sum: Vec::new(),
            fifo: VecDeque::new(),
            channels: 0,
            pending: VecDeque::new(),
            time_base: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            sample_rate: 0,
            get_h: WaveGetH::Lin,
            draw_kind: WaveDrawKind::PointScale,
        };
        let positional: &[&str] = if single_pic {
            &[
                "size",
                "split_channels",
                "colors",
                "scale",
                "draw",
                "filter",
            ]
        } else {
            &[
                "size",
                "mode",
                "n",
                "rate",
                "split_channels",
                "colors",
                "scale",
                "draw",
            ]
        };
        walk_opts(args, positional, |key, val| match key {
            "size" | "s" => {
                let (w, h) = av_parse_video_size(&strip_quotes(val))?;
                s.w = w;
                s.h = h;
                Ok(())
            }
            "mode" if !single_pic => {
                s.mode = parse_int_named(
                    val,
                    &[
                        ("point", SHOWWAVES_MODE_POINT),
                        ("line", SHOWWAVES_MODE_LINE),
                        ("p2p", SHOWWAVES_MODE_P2P),
                        ("cline", SHOWWAVES_MODE_CLINE),
                    ],
                    0.0,
                    3.0,
                )? as i32;
                Ok(())
            }
            "n" if !single_pic => {
                // AV_OPT_TYPE_RATIONAL: av_parse_ratio(value, INT_MAX).
                let q = rustmpeg_util::av_parse_ratio(&strip_quotes(val), i32::MAX)?;
                if q.num < 0 || q.den <= 0 {
                    return Err(EINVAL);
                }
                s.n = q;
                Ok(())
            }
            "rate" | "r" if !single_pic => {
                s.rate = av_parse_video_rate(&strip_quotes(val))?;
                Ok(())
            }
            "split_channels" => {
                s.split_channels = parse_bool_opt(val)?;
                Ok(())
            }
            "colors" => {
                s.colors = strip_quotes(val);
                Ok(())
            }
            "scale" => {
                s.scale = parse_int_named(
                    val,
                    &[
                        ("lin", SHOWWAVES_SCALE_LIN),
                        ("log", SHOWWAVES_SCALE_LOG),
                        ("sqrt", SHOWWAVES_SCALE_SQRT),
                        ("cbrt", SHOWWAVES_SCALE_CBRT),
                    ],
                    0.0,
                    3.0,
                )? as i32;
                Ok(())
            }
            "draw" => {
                s.draw_mode = parse_int_named(
                    val,
                    &[
                        ("scale", SHOWWAVES_DRAW_SCALE),
                        ("full", SHOWWAVES_DRAW_FULL),
                    ],
                    0.0,
                    1.0,
                )? as i32;
                Ok(())
            }
            "filter" if single_pic => {
                s.filter_mode = parse_int_named(
                    val,
                    &[
                        ("average", SHOWWAVES_FILTER_AVERAGE),
                        ("peak", SHOWWAVES_FILTER_PEAK),
                    ],
                    0.0,
                    1.0,
                )? as i32;
                Ok(())
            }
            _ => Err(EINVAL),
        })?;
        Ok(Box::new(s))
    }

    fn get_h_value(&self, sample: i16, height: i32) -> i32 {
        let s = f64::from(sample);
        let i16max = f64::from(i16::MAX);
        match self.get_h {
            WaveGetH::Lin => {
                height / 2
                    - av_rescale(
                        i64::from(sample),
                        i64::from(height / 2),
                        i64::from(i16::MAX),
                    ) as i32
            }
            WaveGetH::Lin2 => av_rescale(
                i64::from(sample).abs(),
                i64::from(height),
                i64::from(i16::MAX),
            ) as i32,
            WaveGetH::Log => {
                (height / 2) as f64
                    - ffsign(s)
                        * ((1.0 + s.abs()).log10() * f64::from(height / 2) / (1.0 + i16max).log10())
            }
            .trunc() as i32,
            WaveGetH::Log2 => {
                ((1.0 + s.abs()).log10() * f64::from(height) / (1.0 + i16max).log10()) as i32
            }
            WaveGetH::Sqrt => {
                (height / 2) as f64
                    - ffsign(s) * (s.abs().sqrt() * f64::from(height / 2) / i16max.sqrt())
            }
            .trunc() as i32,
            WaveGetH::Sqrt2 => (s.abs().sqrt() * f64::from(height) / i16max.sqrt()) as i32,
            WaveGetH::Cbrt => {
                (height / 2) as f64
                    - ffsign(s) * (s.abs().cbrt() * f64::from(height / 2) / i16max.cbrt())
            }
            .trunc() as i32,
            WaveGetH::Cbrt2 => (s.abs().cbrt() * f64::from(height) / i16max.cbrt()) as i32,
        }
    }

    fn config_output(&mut self, link: &Link) -> Result<(), i32> {
        self.q = AVRational::new(0, 1);
        self.c = AVRational::new(0, 1);
        let frame_rate;
        if self.single_pic {
            self.n_q = AVRational::new(1, 1);
            frame_rate = AVRational::new(1, 1);
        } else if self.n.num == 0 || self.n.den == 0 {
            self.n_q = rustmpeg_util::rational::av_mul_q(
                AVRational::new(link.sample_rate, self.w),
                av_inv_q(self.rate),
            );
            frame_rate = self.rate;
        } else {
            self.n_q = self.n;
            frame_rate = rustmpeg_util::rational::av_div_q(
                AVRational::new(link.sample_rate, self.w),
                self.n,
            );
        }
        self.out_time_base = av_inv_q(frame_rate);
        self.buf_idx = 0;
        self.buf_idy = vec![0i16; self.channels];
        self.history_nb_samples = av_rescale(
            i64::from(self.w * self.channels as i32 * 2),
            i64::from(self.n_q.num),
            i64::from(self.n_q.den),
        ) as usize;
        if self.history_nb_samples == 0 {
            return Err(EINVAL);
        }
        self.history = vec![0i16; self.history_nb_samples];

        let x: u8 = if self.draw_mode as i64 == SHOWWAVES_DRAW_SCALE {
            ((i64::from(self.n_q.den) * 255)
                / (if self.split_channels {
                    1
                } else {
                    self.channels as i64
                } * i64::from(self.n_q.num))) as u8
        } else {
            255
        };
        let tokens: Vec<&str> = self
            .colors
            .split(|c| c == ' ' || c == '|')
            .filter(|t| !t.is_empty())
            .collect();
        self.fg = vec![0u8; self.channels * 4];
        if self.pixstep == 4 {
            for ch in 0..self.channels {
                let mut fg = [0xffu8, 0xff, 0xff, 0xff];
                if let Some(color) = tokens.get(ch) {
                    if let Ok(c) = rustmpeg_util::av_parse_color(color) {
                        fg = c;
                    }
                }
                self.fg[4 * ch] = (f64::from(fg[0]) * f64::from(x) / 255.0) as u8;
                self.fg[4 * ch + 1] = (f64::from(fg[1]) * f64::from(x) / 255.0) as u8;
                self.fg[4 * ch + 2] = (f64::from(fg[2]) * f64::from(x) / 255.0) as u8;
                self.fg[4 * ch + 3] = (f64::from(fg[3]) * f64::from(x) / 255.0) as u8;
            }
        } else {
            for ch in 0..self.channels {
                self.fg[4 * ch] = x;
            }
        }

        self.draw_kind = if self.pixstep == 1 {
            match self.mode as i64 {
                SHOWWAVES_MODE_POINT => WaveDrawKind::PointGray,
                SHOWWAVES_MODE_LINE => WaveDrawKind::LineGray,
                SHOWWAVES_MODE_P2P => WaveDrawKind::P2pGray,
                _ => WaveDrawKind::CLineGray,
            }
        } else {
            match (self.mode as i64, self.draw_mode as i64) {
                (SHOWWAVES_MODE_POINT, SHOWWAVES_DRAW_SCALE) => WaveDrawKind::PointScale,
                (SHOWWAVES_MODE_POINT, _) => WaveDrawKind::PointFull,
                (SHOWWAVES_MODE_LINE, SHOWWAVES_DRAW_SCALE) => WaveDrawKind::LineScale,
                (SHOWWAVES_MODE_LINE, _) => WaveDrawKind::LineFull,
                (SHOWWAVES_MODE_P2P, SHOWWAVES_DRAW_SCALE) => WaveDrawKind::P2pScale,
                (SHOWWAVES_MODE_P2P, _) => WaveDrawKind::P2pFull,
                (_, SHOWWAVES_DRAW_SCALE) => WaveDrawKind::CLineScale,
                _ => WaveDrawKind::CLineFull,
            }
        };
        self.get_h = match self.scale as i64 {
            SHOWWAVES_SCALE_LIN => {
                if self.mode as i64 == SHOWWAVES_MODE_CLINE {
                    WaveGetH::Lin2
                } else {
                    WaveGetH::Lin
                }
            }
            SHOWWAVES_SCALE_LOG => {
                if self.mode as i64 == SHOWWAVES_MODE_CLINE {
                    WaveGetH::Log2
                } else {
                    WaveGetH::Log
                }
            }
            SHOWWAVES_SCALE_SQRT => {
                if self.mode as i64 == SHOWWAVES_MODE_CLINE {
                    WaveGetH::Sqrt2
                } else {
                    WaveGetH::Sqrt
                }
            }
            _ => {
                if self.mode as i64 == SHOWWAVES_MODE_CLINE {
                    WaveGetH::Cbrt2
                } else {
                    WaveGetH::Cbrt
                }
            }
        };
        Ok(())
    }

    fn alloc_out_frame(&mut self) {
        if !self.pic_alloc {
            self.outpic = vec![0u8; (self.w * self.h) as usize * self.pixstep];
            self.pic_alloc = true;
        }
    }

    fn push_frame(&mut self, i: i32, pts: i64, in_tb: AVRational) {
        let mut out = video_frame_planes(
            if self.pixstep == 1 {
                rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8
            } else {
                rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA
            },
            self.w,
            self.h,
            self.w as usize * self.pixstep,
            vec![std::mem::take(&mut self.outpic)],
        );
        out.duration = 1;
        out.pts = av_rescale_q(pts + i64::from(i), in_tb, self.out_time_base);
        self.pending.push_back(out);
        self.pic_alloc = false;
        self.buf_idx = 0;
        for y in &mut self.buf_idy {
            *y = 0;
        }
    }

    fn process_waves_block(&mut self, block: &[i16], ns: usize, pts: i64, in_tb: AVRational) {
        let channels = self.channels;
        let hist_n = self.history_nb_samples;
        for &v in block {
            self.history[self.history_index] = v;
            self.history_index += 1;
            if self.history_index >= hist_n {
                self.history_index = 0;
            }
        }
        let ch_height = if self.split_channels {
            self.h / channels as i32
        } else {
            self.h
        };
        let linesize = self.w as usize * self.pixstep;
        let i_n = av_inv_q(self.n_q);
        let mut idx = self.history_index;
        let mut buf_idx = self.buf_idx;
        let mut i = 0usize;
        while i < hist_n {
            for j in 0..channels {
                let h = self.get_h_value(self.history[idx], ch_height);
                idx += 1;
                if idx >= hist_n {
                    idx = 0;
                }
                let mut color = [0u8; 4];
                color.copy_from_slice(&self.fg[j * 4..j * 4 + 4]);
                let mut prev = self.buf_idy[j];
                let off = buf_idx as usize * self.pixstep
                    + if self.split_channels {
                        j * ch_height as usize * linesize
                    } else {
                        0
                    };
                draw_wave_sample(
                    self.draw_kind,
                    &mut self.outpic,
                    off,
                    ch_height,
                    linesize,
                    &mut prev,
                    &color,
                    h,
                );
                self.buf_idy[j] = prev;
            }
            self.c = rustmpeg_util::rational::av_add_q(self.c, i_n);
            if rustmpeg_util::rational::av_cmp_q(self.c, AVRational::new(1, 1)) >= 0 {
                self.c = AVRational::new(0, 1);
                buf_idx += 1;
            }
            if buf_idx == self.w {
                break;
            }
            i += 1;
        }
        self.buf_idx = buf_idx;
        let _ = ns;
        self.push_frame(hist_n as i32 - i as i32 - 1, pts, in_tb);
    }

    fn push_single_pic(&mut self) -> Result<(), i32> {
        let w = self.w as usize;
        let column_max_samples = self.total_samples / self.w as i64;
        let remaining_samples = self.total_samples - column_max_samples * self.w as i64;
        let last_column_samples = column_max_samples + remaining_samples;
        let channels = self.channels;
        let ch_height = if self.split_channels {
            self.h / channels as i32
        } else {
            self.h
        };
        let linesize = self.w as usize * self.pixstep;
        if column_max_samples == 0 {
            return Err(EINVAL);
        }
        self.sum = vec![0i64; channels];
        let filter_mode = if self.filter_mode as i64 == SHOWWAVES_FILTER_AVERAGE {
            WaveFilterMode::Average
        } else {
            WaveFilterMode::Peak
        };
        let mut col = 0usize;
        let mut n = 0i64;
        for frame in &self.audio_frames {
            let nb_samples = frame.len() / channels;
            for i in 0..nb_samples {
                let max_samples = if col == w - 1 {
                    last_column_samples
                } else {
                    column_max_samples
                };
                for ch in 0..channels {
                    let v = i64::from(frame[ch + i * channels]);
                    match filter_mode {
                        WaveFilterMode::Average => self.sum[ch] += v.abs(),
                        WaveFilterMode::Peak => self.sum[ch] = self.sum[ch].max(v.abs()),
                    }
                }
                n += 1;
                if n == max_samples {
                    for ch in 0..channels {
                        let sample = (self.sum[ch]
                            / if filter_mode == WaveFilterMode::Average {
                                max_samples
                            } else {
                                1
                            }) as i16;
                        let h = self.get_h_value(sample, ch_height);
                        let off = col * self.pixstep
                            + if self.split_channels {
                                ch * ch_height as usize * linesize
                            } else {
                                0
                            };
                        let mut color = [0u8; 4];
                        color.copy_from_slice(&self.fg[ch * 4..ch * 4 + 4]);
                        let mut prev = self.buf_idy[ch];
                        draw_wave_sample(
                            self.draw_kind,
                            &mut self.outpic,
                            off,
                            ch_height,
                            linesize,
                            &mut prev,
                            &color,
                            h,
                        );
                        self.buf_idy[ch] = prev;
                        self.sum[ch] = 0;
                    }
                    col += 1;
                    n = 0;
                }
            }
        }
        self.push_frame(0, 0, AVRational::new(1, 1));
        Ok(())
    }
}

fn draw_wave_sample(
    kind: WaveDrawKind,
    buf: &mut [u8],
    off: usize,
    height: i32,
    linesize: usize,
    prev_y: &mut i16,
    color: &[u8; 4],
    h: i32,
) {
    let clr = u32::from_le_bytes(*color);
    match kind {
        WaveDrawKind::PointScale => {
            if h >= 0 && h < height {
                let o = off + h as usize * linesize;
                buf[o] = buf[o].wrapping_add(color[0]);
                buf[o + 1] = buf[o + 1].wrapping_add(color[1]);
                buf[o + 2] = buf[o + 2].wrapping_add(color[2]);
                buf[o + 3] = buf[o + 3].wrapping_add(color[3]);
            }
        }
        WaveDrawKind::PointFull => {
            if h >= 0 && h < height {
                let o = off + h as usize * linesize;
                buf[o..o + 4].copy_from_slice(&clr.to_le_bytes());
            }
        }
        WaveDrawKind::LineScale => {
            let mut start = height / 2;
            let mut end = av_clip(h, 0, height - 1);
            if start > end {
                std::mem::swap(&mut start, &mut end);
            }
            let mut o = off + start as usize * linesize;
            for _k in start..end {
                buf[o] = buf[o].wrapping_add(color[0]);
                buf[o + 1] = buf[o + 1].wrapping_add(color[1]);
                buf[o + 2] = buf[o + 2].wrapping_add(color[2]);
                buf[o + 3] = buf[o + 3].wrapping_add(color[3]);
                o += linesize;
            }
        }
        WaveDrawKind::LineFull => {
            let mut start = height / 2;
            let mut end = av_clip(h, 0, height - 1);
            if start > end {
                std::mem::swap(&mut start, &mut end);
            }
            let mut o = off + start as usize * linesize;
            for _k in start..end {
                buf[o..o + 4].copy_from_slice(&clr.to_le_bytes());
                o += linesize;
            }
        }
        WaveDrawKind::P2pScale => {
            if h >= 0 && h < height {
                let o = off + h as usize * linesize;
                buf[o] = buf[o].wrapping_add(color[0]);
                buf[o + 1] = buf[o + 1].wrapping_add(color[1]);
                buf[o + 2] = buf[o + 2].wrapping_add(color[2]);
                buf[o + 3] = buf[o + 3].wrapping_add(color[3]);
                if *prev_y != 0 && h as i16 != *prev_y {
                    let mut start = *prev_y as i32;
                    let mut end = av_clip(h, 0, height - 1);
                    if start > end {
                        std::mem::swap(&mut start, &mut end);
                    }
                    let mut o = off + (start as usize + 1) * linesize;
                    for _k in start + 1..end {
                        buf[o] = buf[o].wrapping_add(color[0]);
                        buf[o + 1] = buf[o + 1].wrapping_add(color[1]);
                        buf[o + 2] = buf[o + 2].wrapping_add(color[2]);
                        buf[o + 3] = buf[o + 3].wrapping_add(color[3]);
                        o += linesize;
                    }
                }
            }
            *prev_y = h as i16;
        }
        WaveDrawKind::P2pFull => {
            if h >= 0 && h < height {
                let o = off + h as usize * linesize;
                buf[o..o + 4].copy_from_slice(&clr.to_le_bytes());
                if *prev_y != 0 && h as i16 != *prev_y {
                    let mut start = *prev_y as i32;
                    let mut end = av_clip(h, 0, height - 1);
                    if start > end {
                        std::mem::swap(&mut start, &mut end);
                    }
                    let mut o = off + (start as usize + 1) * linesize;
                    for _k in start + 1..end {
                        buf[o..o + 4].copy_from_slice(&clr.to_le_bytes());
                        o += linesize;
                    }
                }
            }
            *prev_y = h as i16;
        }
        WaveDrawKind::CLineScale => {
            let start = (height - h) / 2;
            let end = start + h;
            let mut o = off + start.max(0) as usize * linesize;
            for _k in start.max(0)..end.max(0) {
                buf[o] = buf[o].wrapping_add(color[0]);
                buf[o + 1] = buf[o + 1].wrapping_add(color[1]);
                buf[o + 2] = buf[o + 2].wrapping_add(color[2]);
                buf[o + 3] = buf[o + 3].wrapping_add(color[3]);
                o += linesize;
            }
        }
        WaveDrawKind::CLineFull => {
            let start = (height - h) / 2;
            let end = start + h;
            let mut o = off + start.max(0) as usize * linesize;
            for _k in start.max(0)..end.max(0) {
                buf[o..o + 4].copy_from_slice(&clr.to_le_bytes());
                o += linesize;
            }
        }
        WaveDrawKind::PointGray => {
            if h >= 0 && h < height {
                let o = off + h as usize * linesize;
                buf[o] = buf[o].wrapping_add(color[0]);
            }
        }
        WaveDrawKind::LineGray => {
            let mut start = height / 2;
            let mut end = av_clip(h, 0, height - 1);
            if start > end {
                std::mem::swap(&mut start, &mut end);
            }
            for k in start..end {
                buf[off + k as usize * linesize] =
                    buf[off + k as usize * linesize].wrapping_add(color[0]);
            }
        }
        WaveDrawKind::P2pGray => {
            if h >= 0 && h < height {
                let o = off + h as usize * linesize;
                buf[o] = buf[o].wrapping_add(color[0]);
                if *prev_y != 0 && h as i16 != *prev_y {
                    let mut start = *prev_y as i32;
                    let mut end = av_clip(h, 0, height - 1);
                    if start > end {
                        std::mem::swap(&mut start, &mut end);
                    }
                    for k in start + 1..end {
                        let o = off + k as usize * linesize;
                        buf[o] = buf[o].wrapping_add(color[0]);
                    }
                }
            }
            *prev_y = h as i16;
        }
        WaveDrawKind::CLineGray => {
            let start = (height - h) / 2;
            let end = start + h;
            for k in start.max(0)..end.max(0) {
                let o = off + k as usize * linesize;
                buf[o] = buf[o].wrapping_add(color[0]);
            }
        }
    }
}

impl FilterInstance for ShowWavesFilter {
    fn name(&self) -> &str {
        if self.single_pic {
            "showwavespic"
        } else {
            "showwaves"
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
            rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA,
            rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8,
        ]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO
            || link.format != rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16
        {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels == 0 {
            return Err(EINVAL);
        }
        self.time_base = link.time_base;
        self.sample_rate = link.sample_rate;
        // The oracle pins the output pixel format; the CLI picks the first
        // negotiated format (RGBA) when the graph does not force one.
        self.pixstep = if self.out_format == Some(rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8) {
            1
        } else {
            4
        };
        self.config_output(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO
            || link.format != rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16
        {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let ch = channels_of(&frame, link);
        if ch != self.channels {
            return Err(EINVAL);
        }
        let p = frame.plane(0);
        let n = ns * ch;
        if self.single_pic {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                v.push(i16::from_le_bytes([p[i * 2], p[i * 2 + 1]]));
            }
            self.alloc_out_frame();
            self.audio_frames.push(v);
            self.total_samples += ns as i64;
            return Err(EAGAIN);
        }
        for i in 0..n {
            self.fifo
                .push_back(i16::from_le_bytes([p[i * 2], p[i * 2 + 1]]));
        }
        loop {
            let q = rustmpeg_util::rational::av_add_q(
                self.q,
                rustmpeg_util::rational::av_mul_q(AVRational::new(self.w, 1), self.n_q),
            );
            let need = ((i64::from(q.num) + i64::from(q.den) / 2) / i64::from(q.den)) as usize;
            if need == 0 || self.fifo.len() < need * self.channels {
                break;
            }
            let block: Vec<i16> = self.fifo.drain(..need * self.channels).collect();
            self.q = rustmpeg_util::rational::av_sub_q(q, AVRational::new(need as i32, 1));
            self.alloc_out_frame();
            self.process_waves_block(&block, need, frame.pts, link.time_base);
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

impl ShowWavesFilter {
    /// EOF: the remaining samples are consumed as one short block
    /// (`ff_inlink_consume_samples` at EOF); for `showwavespic` the queued
    /// frames are rendered into the single picture.
    pub fn drain(&mut self) -> Vec<AVFrame> {
        if self.single_pic {
            if !self.audio_frames.is_empty() {
                let _ = self.push_single_pic();
            }
            return self.pending.drain(..).collect();
        }
        let rem = self.fifo.len() / self.channels.max(1);
        if rem > 0 {
            let block: Vec<i16> = self.fifo.drain(..rem * self.channels).collect();
            self.alloc_out_frame();
            self.process_waves_block(&block, rem, 0, self.time_base);
        }
        self.pending.drain(..).collect()
    }
}

const CGA_FONT: [u8; 2048] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7e, 0x81, 0xa5, 0x81, 0xbd, 0x99, 0x81, 0x7e,
    0x7e, 0xff, 0xdb, 0xff, 0xc3, 0xe7, 0xff, 0x7e, 0x6c, 0xfe, 0xfe, 0xfe, 0x7c, 0x38, 0x10, 0x00,
    0x10, 0x38, 0x7c, 0xfe, 0x7c, 0x38, 0x10, 0x00, 0x38, 0x7c, 0x38, 0xfe, 0xfe, 0x7c, 0x38, 0x7c,
    0x10, 0x10, 0x38, 0x7c, 0xfe, 0x7c, 0x38, 0x7c, 0x00, 0x00, 0x18, 0x3c, 0x3c, 0x18, 0x00, 0x00,
    0xff, 0xff, 0xe7, 0xc3, 0xc3, 0xe7, 0xff, 0xff, 0x00, 0x3c, 0x66, 0x42, 0x42, 0x66, 0x3c, 0x00,
    0xff, 0xc3, 0x99, 0xbd, 0xbd, 0x99, 0xc3, 0xff, 0x0f, 0x07, 0x0f, 0x7d, 0xcc, 0xcc, 0xcc, 0x78,
    0x3c, 0x66, 0x66, 0x66, 0x3c, 0x18, 0x7e, 0x18, 0x3f, 0x33, 0x3f, 0x30, 0x30, 0x70, 0xf0, 0xe0,
    0x7f, 0x63, 0x7f, 0x63, 0x63, 0x67, 0xe6, 0xc0, 0x99, 0x5a, 0x3c, 0xe7, 0xe7, 0x3c, 0x5a, 0x99,
    0x80, 0xe0, 0xf8, 0xfe, 0xf8, 0xe0, 0x80, 0x00, 0x02, 0x0e, 0x3e, 0xfe, 0x3e, 0x0e, 0x02, 0x00,
    0x18, 0x3c, 0x7e, 0x18, 0x18, 0x7e, 0x3c, 0x18, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x66, 0x00,
    0x7f, 0xdb, 0xdb, 0x7b, 0x1b, 0x1b, 0x1b, 0x00, 0x3e, 0x63, 0x38, 0x6c, 0x6c, 0x38, 0xcc, 0x78,
    0x00, 0x00, 0x00, 0x00, 0x7e, 0x7e, 0x7e, 0x00, 0x18, 0x3c, 0x7e, 0x18, 0x7e, 0x3c, 0x18, 0xff,
    0x18, 0x3c, 0x7e, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x18, 0x7e, 0x3c, 0x18, 0x00,
    0x00, 0x18, 0x0c, 0xfe, 0x0c, 0x18, 0x00, 0x00, 0x00, 0x30, 0x60, 0xfe, 0x60, 0x30, 0x00, 0x00,
    0x00, 0x00, 0xc0, 0xc0, 0xc0, 0xfe, 0x00, 0x00, 0x00, 0x24, 0x66, 0xff, 0x66, 0x24, 0x00, 0x00,
    0x00, 0x18, 0x3c, 0x7e, 0xff, 0xff, 0x00, 0x00, 0x00, 0xff, 0xff, 0x7e, 0x3c, 0x18, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x78, 0x78, 0x30, 0x30, 0x00, 0x30, 0x00,
    0x6c, 0x6c, 0x6c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6c, 0x6c, 0xfe, 0x6c, 0xfe, 0x6c, 0x6c, 0x00,
    0x30, 0x7c, 0xc0, 0x78, 0x0c, 0xf8, 0x30, 0x00, 0x00, 0xc6, 0xcc, 0x18, 0x30, 0x66, 0xc6, 0x00,
    0x38, 0x6c, 0x38, 0x76, 0xdc, 0xcc, 0x76, 0x00, 0x60, 0x60, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x18, 0x30, 0x60, 0x60, 0x60, 0x30, 0x18, 0x00, 0x60, 0x30, 0x18, 0x18, 0x18, 0x30, 0x60, 0x00,
    0x00, 0x66, 0x3c, 0xff, 0x3c, 0x66, 0x00, 0x00, 0x00, 0x30, 0x30, 0xfc, 0x30, 0x30, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x30, 0x60, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x30, 0x00, 0x06, 0x0c, 0x18, 0x30, 0x60, 0xc0, 0x80, 0x00,
    0x7c, 0xc6, 0xce, 0xde, 0xf6, 0xe6, 0x7c, 0x00, 0x30, 0x70, 0x30, 0x30, 0x30, 0x30, 0xfc, 0x00,
    0x78, 0xcc, 0x0c, 0x38, 0x60, 0xcc, 0xfc, 0x00, 0x78, 0xcc, 0x0c, 0x38, 0x0c, 0xcc, 0x78, 0x00,
    0x1c, 0x3c, 0x6c, 0xcc, 0xfe, 0x0c, 0x1e, 0x00, 0xfc, 0xc0, 0xf8, 0x0c, 0x0c, 0xcc, 0x78, 0x00,
    0x38, 0x60, 0xc0, 0xf8, 0xcc, 0xcc, 0x78, 0x00, 0xfc, 0xcc, 0x0c, 0x18, 0x30, 0x30, 0x30, 0x00,
    0x78, 0xcc, 0xcc, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x78, 0xcc, 0xcc, 0x7c, 0x0c, 0x18, 0x70, 0x00,
    0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x60,
    0x18, 0x30, 0x60, 0xc0, 0x60, 0x30, 0x18, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x00, 0xfc, 0x00, 0x00,
    0x60, 0x30, 0x18, 0x0c, 0x18, 0x30, 0x60, 0x00, 0x78, 0xcc, 0x0c, 0x18, 0x30, 0x00, 0x30, 0x00,
    0x7c, 0xc6, 0xde, 0xde, 0xde, 0xc0, 0x78, 0x00, 0x30, 0x78, 0xcc, 0xcc, 0xfc, 0xcc, 0xcc, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x66, 0x66, 0xfc, 0x00, 0x3c, 0x66, 0xc0, 0xc0, 0xc0, 0x66, 0x3c, 0x00,
    0xf8, 0x6c, 0x66, 0x66, 0x66, 0x6c, 0xf8, 0x00, 0xfe, 0x62, 0x68, 0x78, 0x68, 0x62, 0xfe, 0x00,
    0xfe, 0x62, 0x68, 0x78, 0x68, 0x60, 0xf0, 0x00, 0x3c, 0x66, 0xc0, 0xc0, 0xce, 0x66, 0x3e, 0x00,
    0xcc, 0xcc, 0xcc, 0xfc, 0xcc, 0xcc, 0xcc, 0x00, 0x78, 0x30, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x1e, 0x0c, 0x0c, 0x0c, 0xcc, 0xcc, 0x78, 0x00, 0xe6, 0x66, 0x6c, 0x78, 0x6c, 0x66, 0xe6, 0x00,
    0xf0, 0x60, 0x60, 0x60, 0x62, 0x66, 0xfe, 0x00, 0xc6, 0xee, 0xfe, 0xfe, 0xd6, 0xc6, 0xc6, 0x00,
    0xc6, 0xe6, 0xf6, 0xde, 0xce, 0xc6, 0xc6, 0x00, 0x38, 0x6c, 0xc6, 0xc6, 0xc6, 0x6c, 0x38, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x60, 0x60, 0xf0, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0xdc, 0x78, 0x1c, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x6c, 0x66, 0xe6, 0x00, 0x78, 0xcc, 0xe0, 0x70, 0x1c, 0xcc, 0x78, 0x00,
    0xfc, 0xb4, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xfc, 0x00,
    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x00, 0xc6, 0xc6, 0xc6, 0xd6, 0xfe, 0xee, 0xc6, 0x00,
    0xc6, 0xc6, 0x6c, 0x38, 0x38, 0x6c, 0xc6, 0x00, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x30, 0x78, 0x00,
    0xfe, 0xc6, 0x8c, 0x18, 0x32, 0x66, 0xfe, 0x00, 0x78, 0x60, 0x60, 0x60, 0x60, 0x60, 0x78, 0x00,
    0xc0, 0x60, 0x30, 0x18, 0x0c, 0x06, 0x02, 0x00, 0x78, 0x18, 0x18, 0x18, 0x18, 0x18, 0x78, 0x00,
    0x10, 0x38, 0x6c, 0xc6, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0x30, 0x30, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x76, 0x00,
    0xe0, 0x60, 0x60, 0x7c, 0x66, 0x66, 0xdc, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xc0, 0xcc, 0x78, 0x00,
    0x1c, 0x0c, 0x0c, 0x7c, 0xcc, 0xcc, 0x76, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00,
    0x38, 0x6c, 0x60, 0xf0, 0x60, 0x60, 0xf0, 0x00, 0x00, 0x00, 0x76, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8,
    0xe0, 0x60, 0x6c, 0x76, 0x66, 0x66, 0xe6, 0x00, 0x30, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x0c, 0x00, 0x0c, 0x0c, 0x0c, 0xcc, 0xcc, 0x78, 0xe0, 0x60, 0x66, 0x6c, 0x78, 0x6c, 0xe6, 0x00,
    0x70, 0x30, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00, 0x00, 0x00, 0xcc, 0xfe, 0xfe, 0xd6, 0xc6, 0x00,
    0x00, 0x00, 0xf8, 0xcc, 0xcc, 0xcc, 0xcc, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0x00, 0xdc, 0x66, 0x66, 0x7c, 0x60, 0xf0, 0x00, 0x00, 0x76, 0xcc, 0xcc, 0x7c, 0x0c, 0x1e,
    0x00, 0x00, 0xdc, 0x76, 0x66, 0x60, 0xf0, 0x00, 0x00, 0x00, 0x7c, 0xc0, 0x78, 0x0c, 0xf8, 0x00,
    0x10, 0x30, 0x7c, 0x30, 0x30, 0x34, 0x18, 0x00, 0x00, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0x76, 0x00,
    0x00, 0x00, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x00, 0x00, 0x00, 0xc6, 0xd6, 0xfe, 0xfe, 0x6c, 0x00,
    0x00, 0x00, 0xc6, 0x6c, 0x38, 0x6c, 0xc6, 0x00, 0x00, 0x00, 0xcc, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8,
    0x00, 0x00, 0xfc, 0x98, 0x30, 0x64, 0xfc, 0x00, 0x1c, 0x30, 0x30, 0xe0, 0x30, 0x30, 0x1c, 0x00,
    0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x00, 0xe0, 0x30, 0x30, 0x1c, 0x30, 0x30, 0xe0, 0x00,
    0x76, 0xdc, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x38, 0x6c, 0xc6, 0xc6, 0xfe, 0x00,
    0x78, 0xcc, 0xc0, 0xcc, 0x78, 0x18, 0x0c, 0x78, 0x00, 0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x1c, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00, 0x7e, 0xc3, 0x3c, 0x06, 0x3e, 0x66, 0x3f, 0x00,
    0xcc, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0xe0, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00,
    0x30, 0x30, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0x00, 0x00, 0x78, 0xc0, 0xc0, 0x78, 0x0c, 0x38,
    0x7e, 0xc3, 0x3c, 0x66, 0x7e, 0x60, 0x3c, 0x00, 0xcc, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00,
    0xe0, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00, 0xcc, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x7c, 0xc6, 0x38, 0x18, 0x18, 0x18, 0x3c, 0x00, 0xe0, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0xc6, 0x38, 0x6c, 0xc6, 0xfe, 0xc6, 0xc6, 0x00, 0x30, 0x30, 0x00, 0x78, 0xcc, 0xfc, 0xcc, 0x00,
    0x1c, 0x00, 0xfc, 0x60, 0x78, 0x60, 0xfc, 0x00, 0x00, 0x00, 0x7f, 0x0c, 0x7f, 0xcc, 0x7f, 0x00,
    0x3e, 0x6c, 0xcc, 0xfe, 0xcc, 0xcc, 0xce, 0x00, 0x78, 0xcc, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0xcc, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x00, 0xe0, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00,
    0x78, 0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00, 0x00, 0xe0, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x00, 0xcc, 0x00, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8, 0xc3, 0x18, 0x3c, 0x66, 0x66, 0x3c, 0x18, 0x00,
    0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0x78, 0x00, 0x18, 0x18, 0x7e, 0xc0, 0xc0, 0x7e, 0x18, 0x18,
    0x38, 0x6c, 0x64, 0xf0, 0x60, 0xe6, 0xfc, 0x00, 0xcc, 0xcc, 0x78, 0xfc, 0x30, 0xfc, 0x30, 0x30,
    0xf8, 0xcc, 0xcc, 0xfa, 0xc6, 0xcf, 0xc6, 0xc7, 0x0e, 0x1b, 0x18, 0x3c, 0x18, 0x18, 0xd8, 0x70,
    0x1c, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0x38, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x00, 0x1c, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x00, 0x1c, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x00, 0xf8, 0x00, 0xf8, 0xcc, 0xcc, 0xcc, 0x00, 0xfc, 0x00, 0xcc, 0xec, 0xfc, 0xdc, 0xcc, 0x00,
    0x3c, 0x6c, 0x6c, 0x3e, 0x00, 0x7e, 0x00, 0x00, 0x38, 0x6c, 0x6c, 0x38, 0x00, 0x7c, 0x00, 0x00,
    0x30, 0x00, 0x30, 0x60, 0xc0, 0xcc, 0x78, 0x00, 0x00, 0x00, 0x00, 0xfc, 0xc0, 0xc0, 0x00, 0x00,
    0x00, 0x00, 0x00, 0xfc, 0x0c, 0x0c, 0x00, 0x00, 0xc3, 0xc6, 0xcc, 0xde, 0x33, 0x66, 0xcc, 0x0f,
    0xc3, 0xc6, 0xcc, 0xdb, 0x37, 0x6f, 0xcf, 0x03, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x18, 0x00,
    0x00, 0x33, 0x66, 0xcc, 0x66, 0x33, 0x00, 0x00, 0x00, 0xcc, 0x66, 0x33, 0x66, 0xcc, 0x00, 0x00,
    0x22, 0x88, 0x22, 0x88, 0x22, 0x88, 0x22, 0x88, 0x55, 0xaa, 0x55, 0xaa, 0x55, 0xaa, 0x55, 0xaa,
    0xdb, 0x77, 0xdb, 0xee, 0xdb, 0x77, 0xdb, 0xee, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x18, 0x18, 0xf8, 0x18, 0x18, 0x18, 0x18, 0x18, 0xf8, 0x18, 0xf8, 0x18, 0x18, 0x18,
    0x36, 0x36, 0x36, 0x36, 0xf6, 0x36, 0x36, 0x36, 0x00, 0x00, 0x00, 0x00, 0xfe, 0x36, 0x36, 0x36,
    0x00, 0x00, 0xf8, 0x18, 0xf8, 0x18, 0x18, 0x18, 0x36, 0x36, 0xf6, 0x06, 0xf6, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x00, 0x00, 0xfe, 0x06, 0xf6, 0x36, 0x36, 0x36,
    0x36, 0x36, 0xf6, 0x06, 0xfe, 0x00, 0x00, 0x00, 0x36, 0x36, 0x36, 0x36, 0xfe, 0x00, 0x00, 0x00,
    0x18, 0x18, 0xf8, 0x18, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x18, 0x18, 0x1f, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x18, 0xff, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x1f, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x18, 0xff, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x1f, 0x18, 0x1f, 0x18, 0x18, 0x18, 0x36, 0x36, 0x36, 0x36, 0x37, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x37, 0x30, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x30, 0x37, 0x36, 0x36, 0x36,
    0x36, 0x36, 0xf7, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0xf7, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x37, 0x30, 0x37, 0x36, 0x36, 0x36, 0x00, 0x00, 0xff, 0x00, 0xff, 0x00, 0x00, 0x00,
    0x36, 0x36, 0xf7, 0x00, 0xf7, 0x36, 0x36, 0x36, 0x18, 0x18, 0xff, 0x00, 0xff, 0x00, 0x00, 0x00,
    0x36, 0x36, 0x36, 0x36, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0xff, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x3f, 0x00, 0x00, 0x00,
    0x18, 0x18, 0x1f, 0x18, 0x1f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f, 0x18, 0x1f, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0x3f, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0xff, 0x36, 0x36, 0x36,
    0x18, 0x18, 0xff, 0x18, 0xff, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0xf8, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x1f, 0x18, 0x18, 0x18, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0,
    0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x76, 0xdc, 0xc8, 0xdc, 0x76, 0x00, 0x00, 0x78, 0xcc, 0xf8, 0xcc, 0xf8, 0xc0, 0xc0,
    0x00, 0xfc, 0xcc, 0xc0, 0xc0, 0xc0, 0xc0, 0x00, 0x00, 0xfe, 0x6c, 0x6c, 0x6c, 0x6c, 0x6c, 0x00,
    0xfc, 0xcc, 0x60, 0x30, 0x60, 0xcc, 0xfc, 0x00, 0x00, 0x00, 0x7e, 0xd8, 0xd8, 0xd8, 0x70, 0x00,
    0x00, 0x66, 0x66, 0x66, 0x66, 0x7c, 0x60, 0xc0, 0x00, 0x76, 0xdc, 0x18, 0x18, 0x18, 0x18, 0x00,
    0xfc, 0x30, 0x78, 0xcc, 0xcc, 0x78, 0x30, 0xfc, 0x38, 0x6c, 0xc6, 0xfe, 0xc6, 0x6c, 0x38, 0x00,
    0x38, 0x6c, 0xc6, 0xc6, 0x6c, 0x6c, 0xee, 0x00, 0x1c, 0x30, 0x18, 0x7c, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0x00, 0x7e, 0xdb, 0xdb, 0x7e, 0x00, 0x00, 0x06, 0x0c, 0x7e, 0xdb, 0xdb, 0x7e, 0x60, 0xc0,
    0x38, 0x60, 0xc0, 0xf8, 0xc0, 0x60, 0x38, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x00,
    0x00, 0xfc, 0x00, 0xfc, 0x00, 0xfc, 0x00, 0x00, 0x30, 0x30, 0xfc, 0x30, 0x30, 0x00, 0xfc, 0x00,
    0x60, 0x30, 0x18, 0x30, 0x60, 0x00, 0xfc, 0x00, 0x18, 0x30, 0x60, 0x30, 0x18, 0x00, 0xfc, 0x00,
    0x0e, 0x1b, 0x1b, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0xd8, 0xd8, 0x70,
    0x30, 0x30, 0x00, 0xfc, 0x00, 0x30, 0x30, 0x00, 0x00, 0x76, 0xdc, 0x00, 0x76, 0xdc, 0x00, 0x00,
    0x38, 0x6c, 0x6c, 0x38, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x0f, 0x0c, 0x0c, 0x0c, 0xec, 0x6c, 0x3c, 0x1c,
    0x78, 0x6c, 0x6c, 0x6c, 0x6c, 0x00, 0x00, 0x00, 0x70, 0x18, 0x30, 0x60, 0x78, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x3c, 0x3c, 0x3c, 0x3c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

// =============================================================== afwtdn
//
// libavfilter/af_afwtdn.c

const BL3_LP: [f64; 42] = [
    0.000146098,
    -0.000232304,
    -0.000285414,
    0.000462093,
    0.000559952,
    -0.000927187,
    -0.001103748,
    0.00188212,
    0.002186714,
    -0.003882426,
    -0.00435384,
    0.008201477,
    0.008685294,
    -0.017982291,
    -0.017176331,
    0.042068328,
    0.032080869,
    -0.110036987,
    -0.050201753,
    0.433923147,
    0.766130398,
    0.433923147,
    -0.050201753,
    -0.110036987,
    0.032080869,
    0.042068328,
    -0.017176331,
    -0.017982291,
    0.008685294,
    0.008201477,
    -0.00435384,
    -0.003882426,
    0.002186714,
    0.00188212,
    -0.001103748,
    -0.000927187,
    0.000559952,
    0.000462093,
    -0.000285414,
    -0.000232304,
    0.000146098,
    0.0,
];
const BL3_HP: [f64; 42] = [
    0.0,
    0.000146098,
    0.000232304,
    -0.000285414,
    -0.000462093,
    0.000559952,
    0.000927187,
    -0.001103748,
    -0.00188212,
    0.002186714,
    0.003882426,
    -0.00435384,
    -0.008201477,
    0.008685294,
    0.017982291,
    -0.017176331,
    -0.042068328,
    0.032080869,
    0.110036987,
    -0.050201753,
    -0.433923147,
    0.766130398,
    -0.433923147,
    -0.050201753,
    0.110036987,
    0.032080869,
    -0.042068328,
    -0.017176331,
    0.017982291,
    0.008685294,
    -0.008201477,
    -0.00435384,
    0.003882426,
    0.002186714,
    -0.00188212,
    -0.001103748,
    0.000927187,
    0.000559952,
    -0.000462093,
    -0.000285414,
    0.000232304,
    0.000146098,
];
const BL3_ILP: [f64; 42] = [
    0.0,
    0.000146098,
    -0.000232304,
    -0.000285414,
    0.000462093,
    0.000559952,
    -0.000927187,
    -0.001103748,
    0.00188212,
    0.002186714,
    -0.003882426,
    -0.00435384,
    0.008201477,
    0.008685294,
    -0.017982291,
    -0.017176331,
    0.042068328,
    0.032080869,
    -0.110036987,
    -0.050201753,
    0.433923147,
    0.766130398,
    0.433923147,
    -0.050201753,
    -0.110036987,
    0.032080869,
    0.042068328,
    -0.017176331,
    -0.017982291,
    0.008685294,
    0.008201477,
    -0.00435384,
    -0.003882426,
    0.002186714,
    0.00188212,
    -0.001103748,
    -0.000927187,
    0.000559952,
    0.000462093,
    -0.000285414,
    -0.000232304,
    0.000146098,
];
const BL3_IHP: [f64; 42] = [
    0.000146098,
    0.000232304,
    -0.000285414,
    -0.000462093,
    0.000559952,
    0.000927187,
    -0.001103748,
    -0.00188212,
    0.002186714,
    0.003882426,
    -0.00435384,
    -0.008201477,
    0.008685294,
    0.017982291,
    -0.017176331,
    -0.042068328,
    0.032080869,
    0.110036987,
    -0.050201753,
    -0.433923147,
    0.766130398,
    -0.433923147,
    -0.050201753,
    0.110036987,
    0.032080869,
    -0.042068328,
    -0.017176331,
    0.017982291,
    0.008685294,
    -0.008201477,
    -0.00435384,
    0.003882426,
    0.002186714,
    -0.00188212,
    -0.001103748,
    0.000927187,
    0.000559952,
    -0.000462093,
    -0.000285414,
    0.000232304,
    0.000146098,
    0.0,
];
const SYM10_LP: [f64; 20] = [
    0.0007701598091144901,
    9.563267072289475e-05,
    -0.008641299277022422,
    -0.0014653825813050513,
    0.0459272392310922,
    0.011609893903711381,
    -0.15949427888491757,
    -0.07088053578324385,
    0.47169066693843925,
    0.7695100370211071,
    0.38382676106708546,
    -0.03553674047381755,
    -0.0319900568824278,
    0.04999497207737669,
    0.005764912033581909,
    -0.02035493981231129,
    -0.0008043589320165449,
    0.004593173585311828,
    5.7036083618494284e-05,
    -0.0004593294210046588,
];
const SYM10_HP: [f64; 20] = [
    0.0004593294210046588,
    5.7036083618494284e-05,
    -0.004593173585311828,
    -0.0008043589320165449,
    0.02035493981231129,
    0.005764912033581909,
    -0.04999497207737669,
    -0.0319900568824278,
    0.03553674047381755,
    0.38382676106708546,
    -0.7695100370211071,
    0.47169066693843925,
    0.07088053578324385,
    -0.15949427888491757,
    -0.011609893903711381,
    0.0459272392310922,
    0.0014653825813050513,
    -0.008641299277022422,
    -9.563267072289475e-05,
    0.0007701598091144901,
];
const SYM10_ILP: [f64; 20] = [
    -0.0004593294210046588,
    5.7036083618494284e-05,
    0.004593173585311828,
    -0.0008043589320165449,
    -0.02035493981231129,
    0.005764912033581909,
    0.04999497207737669,
    -0.0319900568824278,
    -0.03553674047381755,
    0.38382676106708546,
    0.7695100370211071,
    0.47169066693843925,
    -0.07088053578324385,
    -0.15949427888491757,
    0.011609893903711381,
    0.0459272392310922,
    -0.0014653825813050513,
    -0.008641299277022422,
    9.563267072289475e-05,
    0.0007701598091144901,
];
const SYM10_IHP: [f64; 20] = [
    0.0007701598091144901,
    -9.563267072289475e-05,
    -0.008641299277022422,
    0.0014653825813050513,
    0.0459272392310922,
    -0.011609893903711381,
    -0.15949427888491757,
    0.07088053578324385,
    0.47169066693843925,
    -0.7695100370211071,
    0.38382676106708546,
    0.03553674047381755,
    -0.0319900568824278,
    -0.04999497207737669,
    0.005764912033581909,
    0.02035493981231129,
    -0.0008043589320165449,
    -0.004593173585311828,
    5.7036083618494284e-05,
    0.0004593294210046588,
];
const RBIOR68_LP: [f64; 18] = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.014426282505624435,
    0.014467504896790148,
    -0.07872200106262882,
    -0.04036797903033992,
    0.41784910915027457,
    0.7589077294536541,
    0.41784910915027457,
    -0.04036797903033992,
    -0.07872200106262882,
    0.014467504896790148,
    0.014426282505624435,
    0.0,
    0.0,
    0.0,
];
const RBIOR68_HP: [f64; 18] = [
    -0.0019088317364812906,
    -0.0019142861290887667,
    0.016990639867602342,
    0.01193456527972926,
    -0.04973290349094079,
    -0.07726317316720414,
    0.09405920349573646,
    0.4207962846098268,
    -0.8259229974584023,
    0.4207962846098268,
    0.09405920349573646,
    -0.07726317316720414,
    -0.04973290349094079,
    0.01193456527972926,
    0.016990639867602342,
    -0.0019142861290887667,
    -0.0019088317364812906,
    0.0,
];
const RBIOR68_ILP: [f64; 18] = [
    0.0019088317364812906,
    -0.0019142861290887667,
    -0.016990639867602342,
    0.01193456527972926,
    0.04973290349094079,
    -0.07726317316720414,
    -0.09405920349573646,
    0.4207962846098268,
    0.8259229974584023,
    0.4207962846098268,
    -0.09405920349573646,
    -0.07726317316720414,
    0.04973290349094079,
    0.01193456527972926,
    -0.016990639867602342,
    -0.0019142861290887667,
    0.0019088317364812906,
    0.0,
];
const RBIOR68_IHP: [f64; 18] = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.014426282505624435,
    -0.014467504896790148,
    -0.07872200106262882,
    0.04036797903033992,
    0.41784910915027457,
    -0.7589077294536541,
    0.41784910915027457,
    0.04036797903033992,
    -0.07872200106262882,
    -0.014467504896790148,
    0.014426282505624435,
    0.0,
    0.0,
    0.0,
];
const COIF5_LP: [f64; 30] = [
    -9.517657273819165e-08,
    -1.6744288576823017e-07,
    2.0637618513646814e-06,
    3.7346551751414047e-06,
    -2.1315026809955787e-05,
    -4.134043227251251e-05,
    0.00014054114970203437,
    0.00030225958181306315,
    -0.0006381313430451114,
    -0.0016628637020130838,
    0.0024333732126576722,
    0.006764185448053083,
    -0.009164231162481846,
    -0.01976177894257264,
    0.03268357426711183,
    0.0412892087501817,
    -0.10557420870333893,
    -0.06203596396290357,
    0.4379916261718371,
    0.7742896036529562,
    0.4215662066908515,
    -0.05204316317624377,
    -0.09192001055969624,
    0.02816802897093635,
    0.023408156785839195,
    -0.010131117519849788,
    -0.004159358781386048,
    0.0021782363581090178,
    0.00035858968789573785,
    -0.00021208083980379827,
];
const COIF5_HP: [f64; 30] = [
    0.00021208083980379827,
    0.00035858968789573785,
    -0.0021782363581090178,
    -0.004159358781386048,
    0.010131117519849788,
    0.023408156785839195,
    -0.02816802897093635,
    -0.09192001055969624,
    0.05204316317624377,
    0.4215662066908515,
    -0.7742896036529562,
    0.4379916261718371,
    0.06203596396290357,
    -0.10557420870333893,
    -0.0412892087501817,
    0.03268357426711183,
    0.01976177894257264,
    -0.009164231162481846,
    -0.006764185448053083,
    0.0024333732126576722,
    0.0016628637020130838,
    -0.0006381313430451114,
    -0.00030225958181306315,
    0.00014054114970203437,
    4.134043227251251e-05,
    -2.1315026809955787e-05,
    -3.7346551751414047e-06,
    2.0637618513646814e-06,
    1.6744288576823017e-07,
    -9.517657273819165e-08,
];
const COIF5_ILP: [f64; 30] = [
    -0.00021208083980379827,
    0.00035858968789573785,
    0.0021782363581090178,
    -0.004159358781386048,
    -0.010131117519849788,
    0.023408156785839195,
    0.02816802897093635,
    -0.09192001055969624,
    -0.05204316317624377,
    0.4215662066908515,
    0.7742896036529562,
    0.4379916261718371,
    -0.06203596396290357,
    -0.10557420870333893,
    0.0412892087501817,
    0.03268357426711183,
    -0.01976177894257264,
    -0.009164231162481846,
    0.006764185448053083,
    0.0024333732126576722,
    -0.0016628637020130838,
    -0.0006381313430451114,
    0.00030225958181306315,
    0.00014054114970203437,
    -4.134043227251251e-05,
    -2.1315026809955787e-05,
    3.7346551751414047e-06,
    2.0637618513646814e-06,
    -1.6744288576823017e-07,
    -9.517657273819165e-08,
];
const COIF5_IHP: [f64; 30] = [
    -9.517657273819165e-08,
    1.6744288576823017e-07,
    2.0637618513646814e-06,
    -3.7346551751414047e-06,
    -2.1315026809955787e-05,
    4.134043227251251e-05,
    0.00014054114970203437,
    -0.00030225958181306315,
    -0.0006381313430451114,
    0.0016628637020130838,
    0.0024333732126576722,
    -0.006764185448053083,
    -0.009164231162481846,
    0.01976177894257264,
    0.03268357426711183,
    -0.0412892087501817,
    -0.10557420870333893,
    0.06203596396290357,
    0.4379916261718371,
    -0.7742896036529562,
    0.4215662066908515,
    0.05204316317624377,
    -0.09192001055969624,
    -0.02816802897093635,
    0.023408156785839195,
    0.010131117519849788,
    -0.004159358781386048,
    -0.0021782363581090178,
    0.00035858968789573785,
    0.00021208083980379827,
];
const DEB10_LP: [f64; 20] = [
    -1.326420300235487e-05,
    9.358867000108985e-05,
    -0.0001164668549943862,
    -0.0006858566950046825,
    0.00199240529499085,
    0.0013953517469940798,
    -0.010733175482979604,
    0.0036065535669883944,
    0.03321267405893324,
    -0.02945753682194567,
    -0.07139414716586077,
    0.09305736460380659,
    0.12736934033574265,
    -0.19594627437659665,
    -0.24984642432648865,
    0.2811723436604265,
    0.6884590394525921,
    0.5272011889309198,
    0.18817680007762133,
    0.026670057900950818,
];
const DEB10_HP: [f64; 20] = [
    -0.026670057900950818,
    0.18817680007762133,
    -0.5272011889309198,
    0.6884590394525921,
    -0.2811723436604265,
    -0.24984642432648865,
    0.19594627437659665,
    0.12736934033574265,
    -0.09305736460380659,
    -0.07139414716586077,
    0.02945753682194567,
    0.03321267405893324,
    -0.0036065535669883944,
    -0.010733175482979604,
    -0.0013953517469940798,
    0.00199240529499085,
    0.0006858566950046825,
    -0.0001164668549943862,
    -9.358867000108985e-05,
    -1.326420300235487e-05,
];
const DEB10_ILP: [f64; 20] = [
    0.026670057900950818,
    0.18817680007762133,
    0.5272011889309198,
    0.6884590394525921,
    0.2811723436604265,
    -0.24984642432648865,
    -0.19594627437659665,
    0.12736934033574265,
    0.09305736460380659,
    -0.07139414716586077,
    -0.02945753682194567,
    0.03321267405893324,
    0.0036065535669883944,
    -0.010733175482979604,
    0.0013953517469940798,
    0.00199240529499085,
    -0.0006858566950046825,
    -0.0001164668549943862,
    9.358867000108985e-05,
    -1.326420300235487e-05,
];
const DEB10_IHP: [f64; 20] = [
    -1.326420300235487e-05,
    -9.358867000108985e-05,
    -0.0001164668549943862,
    0.0006858566950046825,
    0.00199240529499085,
    -0.0013953517469940798,
    -0.010733175482979604,
    -0.0036065535669883944,
    0.03321267405893324,
    0.02945753682194567,
    -0.07139414716586077,
    -0.09305736460380659,
    0.12736934033574265,
    0.19594627437659665,
    -0.24984642432648865,
    -0.2811723436604265,
    0.6884590394525921,
    -0.5272011889309198,
    0.18817680007762133,
    -0.026670057900950818,
];
const SYM4_LP: [f64; 8] = [
    -0.07576571478927333,
    -0.02963552764599851,
    0.49761866763201545,
    0.8037387518059161,
    0.29785779560527736,
    -0.09921954357684722,
    -0.012603967262037833,
    0.0322231006040427,
];
const SYM4_HP: [f64; 8] = [
    -0.0322231006040427,
    -0.012603967262037833,
    0.09921954357684722,
    0.29785779560527736,
    -0.8037387518059161,
    0.49761866763201545,
    0.02963552764599851,
    -0.07576571478927333,
];
const SYM4_ILP: [f64; 8] = [
    0.0322231006040427,
    -0.012603967262037833,
    -0.09921954357684722,
    0.29785779560527736,
    0.8037387518059161,
    0.49761866763201545,
    -0.02963552764599851,
    -0.07576571478927333,
];
const SYM4_IHP: [f64; 8] = [
    -0.07576571478927333,
    0.02963552764599851,
    0.49761866763201545,
    -0.8037387518059161,
    0.29785779560527736,
    0.09921954357684722,
    -0.012603967262037833,
    -0.0322231006040427,
];
const SYM2_LP: [f64; 4] = [
    -0.12940952255092145,
    0.22414386804185735,
    0.836516303737469,
    0.48296291314469025,
];
const SYM2_HP: [f64; 4] = [
    -0.48296291314469025,
    0.836516303737469,
    -0.22414386804185735,
    -0.12940952255092145,
];
const SYM2_ILP: [f64; 4] = [
    0.48296291314469025,
    0.836516303737469,
    0.22414386804185735,
    -0.12940952255092145,
];
const SYM2_IHP: [f64; 4] = [
    -0.12940952255092145,
    -0.22414386804185735,
    0.836516303737469,
    -0.48296291314469025,
];

pub const AFWTDN_WAVET_SYM2: i64 = 0;
pub const AFWTDN_WAVET_SYM4: i64 = 1;
pub const AFWTDN_WAVET_RBIOR68: i64 = 2;
pub const AFWTDN_WAVET_DEB10: i64 = 3;
pub const AFWTDN_WAVET_SYM10: i64 = 4;
pub const AFWTDN_WAVET_COIF5: i64 = 5;
pub const AFWTDN_WAVET_BL3: i64 = 6;

const MAX_LEVELS: usize = 13;

fn pow2(x: u32) -> u32 {
    1u32 << x
}

/// `mod_pow2()` for the signed buffer indices: C `&` on two's complement.
fn mod_pow2(x: i32, power_of_two: i32) -> i32 {
    x & (power_of_two - 1)
}

fn mod_pow2_u64(x: u64, power_of_two: u64) -> u64 {
    x & (power_of_two - 1)
}

fn left_ext(wavelet_length: i32, levels: i32, sn: u64) -> i32 {
    if sn == 0 {
        return 0;
    }
    ((i64::from(pow2(levels as u32) - 1) * i64::from(wavelet_length - 2))
        + mod_pow2_u64(sn, u64::from(pow2(levels as u32))) as i64) as i32
}

fn nb_coefs(length: i32, level: i32, sn: u64) -> i32 {
    let pow2_level = u64::from(pow2(level as u32));
    (((sn + length as u64) / pow2_level) - sn / pow2_level) as i32
}

fn max_left_zeros_inverse(levels: i32, level: i32, wavelet_length: i32) -> i32 {
    (pow2((levels - level) as u32) as i32 - 1) * (wavelet_length - 1)
}

fn discard_left_ext(wavelet_length: i32, levels: i32, level: i32, sn: u64) -> i32 {
    if levels == level || sn == 0 {
        return 0;
    }
    ((i64::from(pow2((levels - level) as u32) - 1) * i64::from(wavelet_length - 2))
        + (mod_pow2_u64(sn, u64::from(pow2(levels as u32))) / u64::from(pow2(level as u32))) as i64)
        as i32
}

fn append_left_ext(wavelet_length: i32, levels: i32, level: i32, sn: u64) -> i32 {
    if levels == level {
        return 0;
    }
    ((i64::from(pow2((levels - level) as u32) - 1) * i64::from(wavelet_length - 2))
        + (mod_pow2_u64(sn, u64::from(pow2(levels as u32))) / u64::from(pow2(level as u32))) as i64)
        as i32
}

fn max_left_ext(wavelet_length: i32, levels: i32) -> i32 {
    (pow2(levels as u32) as i32 - 1) * (wavelet_length - 1)
}

fn min_left_ext(wavelet_length: i32, levels: i32) -> i32 {
    (pow2(levels as u32) as i32 - 1) * (wavelet_length - 2)
}

fn next_pow2(in_: i32) -> i32 {
    // av_log2(in) + 1
    1 << (i32::BITS - in_.max(1).leading_zeros()) as i32
}

/// Take two distinct elements out of a slice (the C code writes through two
/// independent pointers).
fn take2<T: Default>(v: &mut [T], a: usize, b: usize) -> (T, T) {
    if a < b {
        let (l, r) = v.split_at_mut(b);
        (std::mem::take(&mut l[a]), std::mem::take(&mut r[0]))
    } else {
        let (l, r) = v.split_at_mut(a);
        (std::mem::take(&mut r[0]), std::mem::take(&mut l[b]))
    }
}

fn put2<T>(v: &mut [T], a: usize, b: usize, x: T, y: T) {
    v[a] = x;
    v[b] = y;
}

fn conv_down(
    in_: &[f64],
    in_length: i32,
    low: &mut [f64],
    high: &mut [f64],
    out_length: i32,
    lp: &[f64],
    hp: &[f64],
    wavelet_length: i32,
    skip: i32,
    buffer: &mut [f64],
    buffer_length: i32,
) {
    let _ = in_length;
    let mut buff_idx = 1 + skip;
    for i in 0..buff_idx as usize {
        buffer[i] = in_[i];
    }
    for i in buff_idx as usize..buffer_length as usize {
        buffer[i] = 0.0;
    }

    for i in 0..(out_length - 1) as usize {
        let mut thigh = 0.0f64;
        let mut tlow = 0.0f64;
        for j in 0..wavelet_length as usize {
            let idx = mod_pow2(-(j as i32) + buff_idx - 1, buffer_length) as usize;
            let btemp = buffer[idx];
            thigh += btemp * hp[j];
            tlow += btemp * lp[j];
        }
        high[i] = thigh;
        low[i] = tlow;
        buffer[buff_idx as usize] = in_[(2 * i + 1 + skip as usize) as usize];
        buff_idx += 1;
        buffer[buff_idx as usize] = in_[(2 * i + 2 + skip as usize) as usize];
        buff_idx += 1;
        buff_idx = mod_pow2(buff_idx, buffer_length);
    }

    let mut thigh = 0.0f64;
    let mut tlow = 0.0f64;
    for i in 0..wavelet_length as usize {
        let idx = mod_pow2(-(i as i32) + buff_idx - 1, buffer_length) as usize;
        let btemp = buffer[idx];
        thigh += btemp * hp[i];
        tlow += btemp * lp[i];
    }
    high[(out_length - 1) as usize] = thigh;
    low[(out_length - 1) as usize] = tlow;
}

fn conv_up(
    low: &[f64],
    high: &[f64],
    in_length: i32,
    out: &mut [f64],
    out_length: i32,
    lp: &[f64],
    hp: &[f64],
    filter_length: i32,
    buffer: &mut [f64],
    buffer2: &mut [f64],
    buffer_length: i32,
) {
    let mut shift = 0i32;
    let mut buff_idx = 0i32;
    let mut in_idx = 0i32;
    for i in 0..buffer_length as usize {
        buffer[i] = 0.0;
        buffer2[i] = 0.0;
    }
    for i in 0..out_length as usize {
        let mut sum = 0.0f64;
        if i & 1 == 0 {
            if in_idx < in_length {
                buffer[buff_idx as usize] = low[in_idx as usize];
                buffer2[buff_idx as usize] = high[in_idx as usize];
                in_idx += 1;
            } else {
                buffer[buff_idx as usize] = 0.0;
                buffer2[buff_idx as usize] = 0.0;
            }
            buff_idx += 1;
            if buff_idx >= buffer_length {
                buff_idx = 0;
            }
            shift = 0;
        }
        for j in 0..((filter_length - shift + 1) / 2) as usize {
            let idx = mod_pow2(-(j as i32) + buff_idx - 1, buffer_length) as usize;
            sum += buffer[idx] * lp[j * 2 + shift as usize]
                + buffer2[idx] * hp[j * 2 + shift as usize];
        }
        out[i] = sum;
        shift = 1;
    }
}

#[derive(Default)]
struct ChannelParams {
    output_length: Vec<i32>,
    filter_length: Vec<i32>,
    output_coefs: Vec<Vec<f64>>,
    subbands: Vec<Vec<f64>>,
    sub_offset: Vec<i32>,
    tempa: Vec<f64>,
    tempd: Vec<f64>,
    temp_in: Vec<f64>,
    buffer: Vec<f64>,
    buffer2: Vec<f64>,
    prev: Vec<f64>,
    overlap: Vec<f64>,
    tempa_length: i32,
    tempa_len_max: i32,
    temp_in_length: i32,
    temp_in_max_length: i32,
    buffer_length: i32,
    min_left_ext: i32,
    max_left_ext: i32,
}

impl ChannelParams {
    /// `reallocate_inputs()`: grow/zero the `output_coefs` subband arrays.
    fn reallocate_inputs(&mut self, in_length: i32, levels: i32, sn: u64) {
        let temp_length = nb_coefs(in_length, levels, sn);
        for level in 0..levels as usize {
            let temp_length = nb_coefs(in_length, level as i32 + 1, sn);
            if temp_length > self.output_length[level] {
                self.output_coefs[level] = vec![0.0; temp_length as usize + 1];
                self.output_length[level] = temp_length + 1;
            }
            let n = (self.output_length[level] - temp_length).max(0) as usize;
            for i in 0..n {
                self.output_coefs[level][temp_length as usize + i] = 0.0;
            }
            self.output_length[level] = temp_length;
        }
        if temp_length > self.output_length[levels as usize] {
            self.output_coefs[levels as usize] = vec![0.0; temp_length as usize + 1];
            self.output_length[levels as usize] = temp_length + 1;
        }
        let n = (self.output_length[levels as usize] - temp_length).max(0) as usize;
        for i in 0..n {
            self.output_coefs[levels as usize][temp_length as usize + i] = 0.0;
        }
        self.output_length[levels as usize] = temp_length;
    }

    /// `reallocate_outputs()`: grow/zero the `filter_coefs` subband arrays.
    fn reallocate_outputs(&mut self, in_length: i32, levels: i32, sn: u64, wavelet_length: i32) {
        let mut add = 0i32;
        for level in 0..levels as usize {
            let temp_length = nb_coefs(in_length, level as i32 + 1, sn);
            if temp_length > self.filter_length[level] {
                self.subbands[level] = Vec::new();
                self.filter_length[level] = 0;
                add = max_left_zeros_inverse(levels, level as i32 + 1, wavelet_length);
                self.subbands[level] = vec![0.0; add as usize + temp_length as usize + 1];
                self.filter_length[level] = add + temp_length + 1;
                self.sub_offset[level] = add;
            }
            let stored = self.sub_offset[level] as usize;
            let n = (self.filter_length[level] - temp_length - add).max(0) as usize;
            for i in 0..n {
                self.subbands[level][stored + temp_length as usize + i] = 0.0;
            }
            self.filter_length[level] = temp_length;
        }

        let temp_length = nb_coefs(in_length, levels, sn);
        if temp_length > self.filter_length[levels as usize] {
            self.subbands[levels as usize] = Vec::new();
            self.filter_length[levels as usize] = 0;
            self.subbands[levels as usize] = vec![0.0; temp_length as usize + 1];
            self.filter_length[levels as usize] = temp_length + 1;
        }
        let n = (self.filter_length[levels as usize] - temp_length).max(0) as usize;
        for i in 0..n {
            self.subbands[levels as usize][temp_length as usize + i] = 0.0;
        }
        self.filter_length[levels as usize] = temp_length;
    }

    fn forward(
        &mut self,
        in_: &[f64],
        in_length: i32,
        levels: i32,
        wavelet_length: i32,
        lp: &[f64],
        hp: &[f64],
        prev_length: i32,
        sn: u64,
    ) {
        let skip = if sn != 0 { wavelet_length - 1 } else { 1 };
        self.reallocate_inputs(in_length, levels, sn);
        self.reallocate_outputs(in_length, levels, sn, wavelet_length);

        let leftext = left_ext(wavelet_length, levels, sn);
        if self.temp_in_max_length < in_length + self.max_left_ext + skip {
            self.temp_in_max_length = in_length + self.max_left_ext + skip;
            self.temp_in = vec![0.0; self.temp_in_max_length as usize];
        }
        self.temp_in.fill(0.0);
        self.temp_in_length = in_length + leftext;
        if leftext > 0 {
            let src = (prev_length - leftext) as usize;
            let dst = 0;
            for i in 0..leftext as usize {
                self.temp_in[dst + i] = self.prev[src + i];
            }
        }
        let base = leftext as usize;
        for i in 0..in_length as usize {
            self.temp_in[base + i] = in_[i];
        }

        if levels == 1 {
            let (mut lo, mut hi) = take2(&mut self.output_coefs, 1, 0);
            conv_down(
                &self.temp_in,
                self.temp_in_length,
                &mut lo,
                &mut hi,
                self.output_length[1],
                lp,
                hp,
                wavelet_length,
                skip,
                &mut self.buffer,
                self.buffer_length,
            );
            put2(&mut self.output_coefs, 1, 0, lo, hi);
        } else {
            let discard = discard_left_ext(wavelet_length, levels, 1, sn);
            let mut tempa_length_prev;
            let needed = (in_length + self.max_left_ext + wavelet_length - 1) / 2;
            if self.tempa_len_max < needed {
                self.tempa_len_max = needed;
                self.tempa = vec![0.0; self.tempa_len_max as usize];
                self.tempd = vec![0.0; self.tempa_len_max as usize];
            }
            self.tempa.fill(0.0);
            self.tempd.fill(0.0);

            self.tempa_length = self.output_length[0] + discard;
            conv_down(
                &self.temp_in,
                self.temp_in_length,
                &mut self.tempa,
                &mut self.tempd,
                self.tempa_length,
                lp,
                hp,
                wavelet_length,
                skip,
                &mut self.buffer,
                self.buffer_length,
            );
            for i in 0..self.output_length[0] as usize {
                self.output_coefs[0][i] = self.tempd[(discard as usize) + i];
            }
            tempa_length_prev = self.tempa_length;

            for level in 1..levels - 1 {
                if self.output_length[level as usize] == 0 {
                    return;
                }
                let discard = discard_left_ext(wavelet_length, levels, level + 1, sn);
                self.tempa_length = self.output_length[level as usize] + discard;
                let src: Vec<f64> = self.tempa.clone();
                conv_down(
                    &src,
                    tempa_length_prev,
                    &mut self.tempa,
                    &mut self.tempd,
                    self.tempa_length,
                    lp,
                    hp,
                    wavelet_length,
                    skip,
                    &mut self.buffer,
                    self.buffer_length,
                );
                for i in 0..self.output_length[level as usize] as usize {
                    self.output_coefs[level as usize][i] = self.tempd[(discard as usize) + i];
                }
                tempa_length_prev = self.tempa_length;
            }

            if self.output_length[levels as usize] == 0 {
                return;
            }
            let l = levels as usize;
            let (mut lo, mut hi) = take2(&mut self.output_coefs, l, l - 1);
            conv_down(
                &self.tempa,
                self.tempa_length,
                &mut lo,
                &mut hi,
                self.output_length[l],
                lp,
                hp,
                wavelet_length,
                skip,
                &mut self.buffer,
                self.buffer_length,
            );
            put2(&mut self.output_coefs, l, l - 1, lo, hi);
        }

        if prev_length < in_length {
            let start = (in_length - self.max_left_ext) as usize;
            for i in 0..self.max_left_ext as usize {
                self.prev[i] = in_[start + i];
            }
        } else {
            let pl = prev_length as usize;
            let il = in_length as usize;
            self.prev.copy_within(il..pl, 0);
            for i in 0..il {
                self.prev[pl - il + i] = in_[i];
            }
        }
    }

    fn inverse(
        &mut self,
        levels: i32,
        wavelet_length: i32,
        ilp: &[f64],
        ihp: &[f64],
        overlap_length: i32,
        out: &mut [f64],
        out_length: i32,
        sn: u64,
    ) {
        let leftext = left_ext(wavelet_length, levels, sn);
        let mut temp_skip = 0i32;
        if sn == 0 {
            temp_skip = self.min_left_ext;
        }
        for i in 0..out_length as usize {
            out[i] = 0.0;
        }
        if self.temp_in_max_length < out_length + self.max_left_ext + wavelet_length - 1 {
            self.temp_in_max_length = out_length + self.max_left_ext + wavelet_length - 1;
            self.temp_in = vec![0.0; self.temp_in_max_length as usize];
        }
        self.temp_in.fill(0.0);
        self.temp_in_length = out_length + self.max_left_ext;

        if levels == 1 {
            let add = 0;
            let low = &self.subbands[1][(self.sub_offset[1] - add) as usize..];
            let high = &self.subbands[0][(self.sub_offset[0] - add).max(0) as usize..];
            let dst_len = self.temp_in_length as usize;
            let mut dst = std::mem::take(&mut self.temp_in);
            conv_up(
                low,
                high,
                self.filter_length[1],
                &mut dst[..dst_len],
                self.temp_in_length,
                ilp,
                ihp,
                wavelet_length,
                &mut self.buffer,
                &mut self.buffer2,
                self.buffer_length,
            );
            self.temp_in = dst;
            let diff = self.max_left_ext - leftext;
            let n = (out_length - diff).max(0) as usize;
            for i in 0..n {
                out[(diff as usize) + i] = self.temp_in[(temp_skip as usize) + i];
            }
        } else {
            let mut hp1 = if levels & 1 != 0 { 0usize } else { 1usize }; // 0 = temp_in, 1 = tempa
            let mut hp2 = 1 - hp1;

            let add = append_left_ext(wavelet_length, levels, levels - 1, sn);
            {
                let low =
                    &self.subbands[levels as usize][self.sub_offset[levels as usize] as usize..];
                let high = &self.subbands[(levels - 1) as usize]
                    [(self.sub_offset[(levels - 1) as usize] - add).max(0) as usize..];
                let out_len = (self.filter_length[(levels - 2) as usize] + add) as usize;
                let in_len = self.filter_length[levels as usize];
                if hp1 == 0 {
                    let mut dst = std::mem::take(&mut self.temp_in);
                    conv_up(
                        low,
                        high,
                        in_len,
                        &mut dst[..out_len],
                        out_len as i32,
                        ilp,
                        ihp,
                        wavelet_length,
                        &mut self.buffer,
                        &mut self.buffer2,
                        self.buffer_length,
                    );
                    self.temp_in = dst;
                } else {
                    let mut dst = std::mem::take(&mut self.tempa);
                    conv_up(
                        low,
                        high,
                        in_len,
                        &mut dst[..out_len],
                        out_len as i32,
                        ilp,
                        ihp,
                        wavelet_length,
                        &mut self.buffer,
                        &mut self.buffer2,
                        self.buffer_length,
                    );
                    self.tempa = dst;
                }
            }

            for level in (2..levels).rev() {
                let add2 = append_left_ext(wavelet_length, levels, level - 1, sn);
                let add = append_left_ext(wavelet_length, levels, level, sn);
                let high = &self.subbands[(level - 1) as usize]
                    [(self.sub_offset[(level - 1) as usize] - add).max(0) as usize..];
                let in_len = self.filter_length[(level - 1) as usize] + add;
                let out_len = (self.filter_length[(level - 2) as usize] + add2) as usize;
                if hp1 == 0 {
                    let low = std::mem::take(&mut self.temp_in);
                    let mut dst = std::mem::take(&mut self.tempa);
                    conv_up(
                        &low[..],
                        high,
                        in_len,
                        &mut dst[..out_len],
                        out_len as i32,
                        ilp,
                        ihp,
                        wavelet_length,
                        &mut self.buffer,
                        &mut self.buffer2,
                        self.buffer_length,
                    );
                    self.temp_in = low;
                    self.tempa = dst;
                } else {
                    let low = std::mem::take(&mut self.tempa);
                    let mut dst = std::mem::take(&mut self.temp_in);
                    conv_up(
                        &low[..],
                        high,
                        in_len,
                        &mut dst[..out_len],
                        out_len as i32,
                        ilp,
                        ihp,
                        wavelet_length,
                        &mut self.buffer,
                        &mut self.buffer2,
                        self.buffer_length,
                    );
                    self.tempa = low;
                    self.temp_in = dst;
                }
                std::mem::swap(&mut hp1, &mut hp2);
            }

            let add = append_left_ext(wavelet_length, levels, 1, sn);
            let high = &self.subbands[0][(self.sub_offset[0] - add).max(0) as usize..];
            let in_len = self.filter_length[0] + add;
            let out_len = self.temp_in_length as usize;
            if hp1 == 0 {
                let low = std::mem::take(&mut self.temp_in);
                let mut dst = vec![0.0f64; out_len];
                conv_up(
                    &low[..],
                    high,
                    in_len,
                    &mut dst,
                    out_len as i32,
                    ilp,
                    ihp,
                    wavelet_length,
                    &mut self.buffer,
                    &mut self.buffer2,
                    self.buffer_length,
                );
                self.temp_in = dst;
            } else {
                let low = std::mem::take(&mut self.tempa);
                let mut dst = std::mem::take(&mut self.temp_in);
                conv_up(
                    &low[..],
                    high,
                    in_len,
                    &mut dst[..out_len],
                    out_len as i32,
                    ilp,
                    ihp,
                    wavelet_length,
                    &mut self.buffer,
                    &mut self.buffer2,
                    self.buffer_length,
                );
                self.tempa = low;
                self.temp_in = dst;
            }
        }

        for i in 0..temp_skip as usize {
            self.temp_in[i] = 0.0;
        }
        let diff = self.max_left_ext - leftext;
        if overlap_length <= out_length {
            let n = (out_length - diff).max(0) as usize;
            for i in 0..n {
                out[(diff as usize) + i] = self.temp_in[(temp_skip as usize) + i];
            }
            for i in 0..overlap_length.min(out_length) as usize {
                out[i] += self.overlap[i];
            }
            let start = (out_length - diff) as usize;
            for i in 0..overlap_length as usize {
                self.overlap[i] = self.temp_in[start + i];
            }
        } else {
            for i in 0..(overlap_length - diff) as usize {
                self.overlap[(i as i32 + diff) as usize] += self.temp_in[i];
            }
            for i in 0..out_length as usize {
                out[i] = self.overlap[i];
            }
            let ol = overlap_length as usize;
            self.overlap.copy_within(out_length as usize..ol, 0);
            let start = leftext as usize;
            for i in 0..out_length as usize {
                self.overlap[ol - out_length as usize + i] = self.temp_in[start + i];
            }
        }
    }
}

/// `af_afwtdn.c` - denoise audio stream using wavelets.
pub struct AFwtdnFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub sigma: f64,
    pub levels: i32,
    pub wavelet_type: i32,
    pub percent: f64,
    pub need_profile: bool,
    pub adaptive: bool,
    pub nb_samples: i32,
    pub softness: f64,
    sn: u64,
    eof_pts: i64,
    wavelet_length: i32,
    channels: usize,
    got_profile: bool,
    delay: i32,
    drop_samples: i32,
    padd_samples: i32,
    overlap_length: i32,
    prev_length: i32,
    cp: Vec<ChannelParams>,
    lp: &'static [f64],
    hp: &'static [f64],
    ilp: &'static [f64],
    ihp: &'static [f64],
    stddev: Vec<Vec<f64>>,
    new_stddev: Vec<Vec<f64>>,
    absmean: Vec<Vec<f64>>,
    new_absmean: Vec<Vec<f64>>,
    filter: Vec<Vec<f64>>,
    fifo: Vec<VecDeque<f64>>,
    pending: VecDeque<AVFrame>,
    time_base: AVRational,
    sample_rate: i32,
    channel_layout: u64,
}

impl AFwtdnFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            sigma: 0.0,
            levels: 10,
            wavelet_type: AFWTDN_WAVET_SYM10 as i32,
            percent: 85.0,
            need_profile: false,
            adaptive: false,
            nb_samples: 8192,
            softness: 1.0,
            sn: 1,
            eof_pts: 0,
            wavelet_length: 20,
            channels: 0,
            got_profile: false,
            delay: 0,
            drop_samples: 0,
            padd_samples: 0,
            overlap_length: 0,
            prev_length: 0,
            cp: Vec::new(),
            lp: &SYM10_LP,
            hp: &SYM10_HP,
            ilp: &SYM10_ILP,
            ihp: &SYM10_IHP,
            stddev: Vec::new(),
            new_stddev: Vec::new(),
            absmean: Vec::new(),
            new_absmean: Vec::new(),
            filter: Vec::new(),
            fifo: Vec::new(),
            pending: VecDeque::new(),
            time_base: AVRational::new(0, 1),
            sample_rate: 0,
            channel_layout: 0,
        };
        walk_opts(
            args,
            &[
                "sigma", "levels", "wavet", "percent", "profile", "adaptive", "samples", "softness",
            ],
            |key, val| match key {
                "sigma" => {
                    s.sigma = parse_double_opt(val, 0.0, 1.0)?;
                    Ok(())
                }
                "levels" => {
                    s.levels = parse_int_opt(val, 1.0, (MAX_LEVELS - 2) as f64)? as i32;
                    Ok(())
                }
                "wavet" => {
                    s.wavelet_type = parse_int_named(
                        val,
                        &[
                            ("sym2", AFWTDN_WAVET_SYM2),
                            ("sym4", AFWTDN_WAVET_SYM4),
                            ("rbior68", AFWTDN_WAVET_RBIOR68),
                            ("deb10", AFWTDN_WAVET_DEB10),
                            ("sym10", AFWTDN_WAVET_SYM10),
                            ("coif5", AFWTDN_WAVET_COIF5),
                            ("bl3", AFWTDN_WAVET_BL3),
                        ],
                        0.0,
                        6.0,
                    )? as i32;
                    Ok(())
                }
                "percent" => {
                    s.percent = parse_double_opt(val, 0.0, 100.0)?;
                    Ok(())
                }
                "profile" => {
                    s.need_profile = parse_bool_opt(val)?;
                    Ok(())
                }
                "adaptive" => {
                    s.adaptive = parse_bool_opt(val)?;
                    Ok(())
                }
                "samples" => {
                    s.nb_samples = parse_int_opt(val, 512.0, 65536.0)? as i32;
                    Ok(())
                }
                "softness" => {
                    s.softness = parse_double_opt(val, 0.0, 10.0)?;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(Box::new(s))
    }

    fn select_wavelet(&mut self) {
        let (wl, lp, hp, ilp, ihp) = match self.wavelet_type as i64 {
            AFWTDN_WAVET_SYM2 => (4, &SYM2_LP[..], &SYM2_HP[..], &SYM2_ILP[..], &SYM2_IHP[..]),
            AFWTDN_WAVET_SYM4 => (8, &SYM4_LP[..], &SYM4_HP[..], &SYM4_ILP[..], &SYM4_IHP[..]),
            AFWTDN_WAVET_RBIOR68 => (
                18,
                &RBIOR68_LP[..],
                &RBIOR68_HP[..],
                &RBIOR68_ILP[..],
                &RBIOR68_IHP[..],
            ),
            AFWTDN_WAVET_DEB10 => (
                20,
                &DEB10_LP[..],
                &DEB10_HP[..],
                &DEB10_ILP[..],
                &DEB10_IHP[..],
            ),
            AFWTDN_WAVET_SYM10 => (
                20,
                &SYM10_LP[..],
                &SYM10_HP[..],
                &SYM10_ILP[..],
                &SYM10_IHP[..],
            ),
            AFWTDN_WAVET_COIF5 => (
                30,
                &COIF5_LP[..],
                &COIF5_HP[..],
                &COIF5_ILP[..],
                &COIF5_IHP[..],
            ),
            _ => (42, &BL3_LP[..], &BL3_HP[..], &BL3_ILP[..], &BL3_IHP[..]),
        };
        self.wavelet_length = wl;
        self.lp = lp;
        self.hp = hp;
        self.ilp = ilp;
        self.ihp = ihp;
    }

    fn config_output(&mut self, link: &Link) {
        self.levels = self.levels.min(
            ((self.nb_samples as f64 / (self.wavelet_length as f64 - 1.0)).ln()
                / std::f64::consts::LN_2)
                .round_ties_even() as i32,
        );
        let levels = self.levels as usize;
        self.stddev = vec![vec![0.0; MAX_LEVELS]; self.channels];
        self.new_stddev = vec![vec![0.0; MAX_LEVELS]; self.channels];
        self.absmean = vec![vec![0.0; MAX_LEVELS]; self.channels];
        self.new_absmean = vec![vec![0.0; MAX_LEVELS]; self.channels];
        self.filter = vec![vec![0.0; self.nb_samples as usize]; self.channels];
        self.overlap_length = max_left_ext(self.wavelet_length, self.levels);
        self.prev_length = self.overlap_length;
        self.drop_samples = self.overlap_length;
        self.padd_samples = self.overlap_length;
        self.sn = 1;
        self.cp = Vec::with_capacity(self.channels);
        for _ch in 0..self.channels {
            let mut cp = ChannelParams {
                output_length: vec![0; levels + 1],
                filter_length: vec![0; levels + 1],
                output_coefs: vec![Vec::new(); levels + 1],
                subbands: vec![Vec::new(); levels + 1],
                sub_offset: vec![0; levels + 1],
                tempa: Vec::new(),
                tempd: Vec::new(),
                temp_in: Vec::new(),
                buffer: Vec::new(),
                buffer2: Vec::new(),
                prev: Vec::new(),
                overlap: Vec::new(),
                tempa_length: 0,
                tempa_len_max: 0,
                temp_in_length: 0,
                temp_in_max_length: 0,
                buffer_length: next_pow2(self.wavelet_length),
                min_left_ext: min_left_ext(self.wavelet_length, self.levels),
                max_left_ext: max_left_ext(self.wavelet_length, self.levels),
            };
            cp.buffer = vec![0.0; cp.buffer_length as usize];
            cp.buffer2 = vec![0.0; cp.buffer_length as usize];
            cp.prev = vec![0.0; self.prev_length as usize];
            cp.overlap = vec![0.0; self.overlap_length as usize];
            self.cp.push(cp);
        }
        self.fifo = (0..self.channels).map(|_| VecDeque::new()).collect();
        let _ = link;
    }

    fn filter_channel(&mut self, ch: usize, src: &[f64], in_ns: usize, dst: &mut [f64]) {
        let levels = self.levels;
        let wl = self.wavelet_length;
        let prev_length = self.prev_length;
        let overlap_length = self.overlap_length;
        let sn = self.sn;
        let nb_samples = self.nb_samples;
        let sample_rate = self.sample_rate;
        let sigma = self.sigma;
        let softness = self.softness;
        let percent = self.percent;
        let adaptive = self.adaptive;
        let need_profile = self.need_profile;
        let got_profile = self.got_profile;
        {
            let cp = &mut self.cp[ch];
            cp.forward(
                src,
                in_ns as i32,
                levels,
                wl,
                self.lp,
                self.hp,
                prev_length,
                sn,
            );
        }

        let stddev = &mut self.stddev[ch];
        let new_stddev = &mut self.new_stddev[ch];
        let absmean = &mut self.absmean[ch];
        let new_absmean = &mut self.new_absmean[ch];
        let filter = &mut self.filter[ch];
        let cp = &mut self.cp[ch];

        if !got_profile && need_profile {
            for level in 0..=levels as usize {
                let length = cp.output_length[level];
                let scale = (2.0 * f64::from(length).ln()).sqrt();
                stddev[level] = measure_stddev(
                    &cp.output_coefs[level][..length as usize],
                    length as usize,
                    measure_mean(&cp.output_coefs[level][..length as usize], length as usize),
                ) * scale;
                absmean[level] =
                    measure_absmean(&cp.output_coefs[level][..length as usize], length as usize)
                        * scale;
            }
        } else if !got_profile && !need_profile && !adaptive {
            for level in 0..=levels as usize {
                let length = cp.output_length[level];
                let scale = (2.0 * f64::from(length).ln()).sqrt();
                stddev[level] = 0.5 * sigma * scale;
                absmean[level] = 0.5 * sigma * scale;
            }
        }

        let mut is_noise = 0.0f64;
        for level in 0..=levels as usize {
            let length = cp.output_length[level] as usize;
            let mean = measure_mean(&cp.output_coefs[level][..length], length);
            new_stddev[level] = measure_stddev(&cp.output_coefs[level][..length], length, mean);
            new_absmean[level] = measure_absmean(&cp.output_coefs[level][..length], length);
            let vad = if new_absmean[level] <= f64::from(f32::EPSILON) {
                1.0
            } else {
                new_stddev[level] / new_absmean[level]
            };
            if level < levels as usize {
                is_noise += (vad - 1.232) * (vad - 1.232);
            }
        }
        is_noise *= f64::from(sample_rate);
        is_noise /= f64::from(nb_samples);

        for level in 0..=levels as usize {
            let length = cp.output_length[level] as usize;
            let scale = (2.0 * f64::from(length as i32).ln()).sqrt();
            if is_noise < 0.05 && adaptive {
                stddev[level] = new_stddev[level] * scale;
                absmean[level] = new_absmean[level] * scale;
            }
            noise_filter(
                stddev[level],
                &cp.output_coefs[level][..length],
                filter,
                absmean[level],
                softness,
                new_stddev[level],
                length,
            );
            let off = cp.sub_offset[level] as usize;
            let mut tmp = std::mem::take(&mut cp.subbands[level]);
            denoise_level(
                &mut tmp[off..off + length],
                &cp.output_coefs[level][..length],
                &filter[..length],
                percent,
                length,
            );
            cp.subbands[level] = tmp;
        }

        cp.inverse(
            levels,
            wl,
            self.ilp,
            self.ihp,
            overlap_length,
            dst,
            in_ns as i32,
            sn,
        );
    }

    fn process_block(&mut self, in_block: Option<Vec<Vec<f64>>>, in_pts: i64) -> Option<AVFrame> {
        let eof = in_block.is_none();
        let ns = self.nb_samples as usize;
        let in_nb = in_block.as_ref().map_or(0, |b| b[0].len());
        if !eof {
            self.eof_pts = in_pts + in_nb as i64;
        }

        let padded: Vec<Vec<f64>> = if eof || in_nb < ns {
            self.padd_samples -= ns as i32 - in_nb as i32;
            let mut v = vec![vec![0.0f64; ns]; self.channels];
            if let Some(b) = &in_block {
                for ch in 0..self.channels {
                    v[ch][..in_nb].copy_from_slice(&b[ch][..in_nb]);
                }
            }
            v
        } else {
            in_block.unwrap_or_default()
        };

        let mut out: Vec<Vec<f64>> = vec![vec![0.0f64; ns]; self.channels];
        for ch in 0..self.channels {
            let mut dst = std::mem::take(&mut out[ch]);
            self.filter_channel(ch, &padded[ch], ns, &mut dst);
            out[ch] = dst;
        }
        if self.need_profile {
            self.got_profile = true;
        }
        self.sn += self.nb_samples as u64;

        if self.drop_samples >= ns as i32 {
            self.drop_samples -= ns as i32;
            self.delay += ns as i32;
            return None;
        } else if self.drop_samples > 0 {
            let drop = self.drop_samples as usize;
            for ch in 0..self.channels {
                out[ch].copy_within(drop..ns, 0);
                out[ch].truncate(ns - drop);
            }
            self.delay += self.drop_samples;
            self.drop_samples = 0;
        } else {
            if self.padd_samples < 0 && eof {
                let keep = (ns as i32 + self.padd_samples).max(0) as usize;
                for ch in 0..self.channels {
                    out[ch].truncate(keep);
                }
                self.padd_samples = 0;
            }
        }

        let out_ns = out[0].len();
        let mut f = AVFrame::new();
        f.format = rustmpeg_util::samplefmt::AV_SAMPLE_FMT_DBLP;
        f.channels = self.channels as i32;
        f.channel_layout = self.channel_layout;
        if self.channel_layout != 0 {
            f.ch_layout = AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels: self.channels as i32,
                mask: self.channel_layout,
                map: Vec::new(),
            };
        }
        f.sample_rate = self.sample_rate;
        f.time_base = self.time_base;
        f.nb_samples = out_ns as i32;
        for ch in 0..self.channels {
            let bytes: Vec<u8> = out[ch].iter().flat_map(|v| v.to_le_bytes()).collect();
            f.linesize[ch] = bytes.len() as i32;
            f.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        }
        Some(f)
    }
}

fn measure_mean(in_: &[f64], length: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..length {
        sum += in_[i];
    }
    sum / length as f64
}

fn measure_absmean(in_: &[f64], length: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..length {
        sum += in_[i].abs();
    }
    sum / length as f64
}

fn measure_stddev(in_: &[f64], length: usize, mean: f64) -> f64 {
    let mut sum = 0.0;
    for i in 0..length {
        let d = in_[i] - mean;
        sum += d * d;
    }
    (sum / length as f64).sqrt()
}

fn noise_filter(
    stddev: f64,
    in_: &[f64],
    out: &mut [f64],
    absmean: f64,
    softness: f64,
    new_stddev: f64,
    length: usize,
) {
    for i in 0..length {
        if new_stddev <= stddev {
            out[i] = 0.0;
        } else if in_[i].abs() <= absmean {
            out[i] = 0.0;
        } else {
            out[i] = in_[i]
                - ffsign(in_[i]) * absmean
                    / (3.0 * softness * (in_[i].abs() - absmean) / absmean).exp();
        }
    }
}

fn denoise_level(out: &mut [f64], in_: &[f64], filter: &[f64], percent: f64, length: usize) {
    let x = percent * 0.01;
    let y = 1.0 - x;
    for i in 0..length {
        out[i] = x * filter[i] + in_[i] * y;
    }
}

impl FilterInstance for AFwtdnFilter {
    fn name(&self) -> &str {
        "afwtdn"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![rustmpeg_util::samplefmt::AV_SAMPLE_FMT_DBLP]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO
            || link.format != rustmpeg_util::samplefmt::AV_SAMPLE_FMT_DBLP
        {
            return Err(EINVAL);
        }
        self.channels = channels_of(&AVFrame::new(), link);
        if self.channels == 0 {
            return Err(EINVAL);
        }
        self.time_base = link.time_base;
        self.sample_rate = link.sample_rate;
        self.channel_layout = link.channel_layout;
        self.select_wavelet();
        self.config_output(link);
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if link.media_type != MEDIA_AUDIO
            || link.format != rustmpeg_util::samplefmt::AV_SAMPLE_FMT_DBLP
        {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let ch = channels_of(&frame, link);
        if ch != self.channels {
            return Err(EINVAL);
        }
        for c in 0..ch {
            let p = frame.plane(c);
            for i in 0..ns {
                let v = f64::from_le_bytes([
                    p[i * 8],
                    p[i * 8 + 1],
                    p[i * 8 + 2],
                    p[i * 8 + 3],
                    p[i * 8 + 4],
                    p[i * 8 + 5],
                    p[i * 8 + 6],
                    p[i * 8 + 7],
                ]);
                self.fifo[c].push_back(v);
            }
        }
        let ns_opt = self.nb_samples as usize;
        while self.fifo.first().map_or(0, VecDeque::len) >= ns_opt {
            let mut block = Vec::with_capacity(self.channels);
            for c in 0..self.channels {
                let mut v = Vec::with_capacity(ns_opt);
                for _ in 0..ns_opt {
                    v.push(self.fifo[c].pop_front().unwrap_or(0.0));
                }
                block.push(v);
            }
            if let Some(o) = self.process_block(Some(block), frame.pts) {
                self.pending.push_back(o);
            }
        }
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

impl AFwtdnFilter {
    /// EOF: first the remaining partial block (padded like
    /// `ff_inlink_consume_samples`), then the overlap tail frames until
    /// `padd_samples` is exhausted.
    pub fn drain(&mut self) -> Vec<AVFrame> {
        let rem = self.fifo.first().map_or(0, VecDeque::len);
        if rem > 0 {
            let mut block = Vec::with_capacity(self.channels);
            for c in 0..self.channels {
                let mut v = Vec::with_capacity(rem);
                for _ in 0..rem {
                    v.push(self.fifo[c].pop_front().unwrap_or(0.0));
                }
                block.push(v);
            }
            if let Some(o) = self.process_block(Some(block), 0) {
                self.pending.push_back(o);
            }
        }
        while self.padd_samples != 0 {
            if let Some(o) = self.process_block(None, 0) {
                self.pending.push_back(o);
            }
        }
        self.pending.drain(..).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ahistogram_option_table() {
        let f = AHistogramFilter::parse(
            "s=64x48:dmode=separate:scale=sqrt:ascale=lin:acount=3:rheight=0.25:slide=scroll:hmode=sign",
        )
        .unwrap();
        assert_eq!((f.w, f.h), (64, 48));
        assert_eq!(f.dmode, 1);
        assert_eq!(f.scale, 1);
        assert_eq!(f.ascale, 0);
        assert_eq!(f.acount, 3);
        assert_eq!(f.rheight, 0.25);
        assert_eq!(f.slide, 1);
        assert_eq!(f.hmode, 1);
        assert_eq!(AHistogramFilter::parse("scale=rlog").unwrap().scale, 4);
        assert_eq!(
            AHistogramFilter::parse("dmode=1:rate=50")
                .unwrap()
                .frame_rate
                .num,
            50
        );
        // positional shorthand in AVOption table order
        let p = AHistogramFilter::parse("separate:25:64x48").unwrap();
        assert_eq!(p.dmode, 1);
        assert_eq!((p.w, p.h), (64, 48));
        assert_eq!(p.frame_rate, AVRational::new(25, 1));
        assert!(AHistogramFilter::parse("acount=101").is_err());
        assert!(AHistogramFilter::parse("dmode=2").is_err());
        assert!(AHistogramFilter::parse("rheight=1.5").is_err());
        assert!(AHistogramFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn showspatial_option_table() {
        let f = ShowSpatialFilter::parse("s=64x64:win_size=2048:win_func=gauss:rate=37").unwrap();
        assert_eq!((f.w, f.h), (64, 64));
        assert_eq!(f.win_size, 2048);
        assert_eq!(f.win_func, crate::filters48::WFUNC_GAUSS);
        assert_eq!(f.frame_rate, AVRational::new(37, 1));
        assert!(ShowSpatialFilter::parse("win_size=512").is_err());
        assert!(ShowSpatialFilter::parse("win_func=21").is_err());
    }

    #[test]
    fn showvolume_option_table() {
        let f = ShowVolumeFilter::parse("o=v:m=r:ds=log:b=2:p=0.5:dm=1:dmc=red").unwrap();
        assert_eq!(f.orientation, 1);
        assert_eq!(f.mode, 1);
        assert_eq!(f.display_scale, 1);
        assert_eq!(f.b, 2);
        assert_eq!(f.bgopacity, 0.5);
        assert_eq!(f.draw_persistent_duration, 1.0);
        assert_eq!(f.persistant_max_rgba, [255, 0, 0, 255]);
        assert_eq!(ShowVolumeFilter::parse("m=p:t=0:v=no").unwrap().mode, 0);
        assert!(ShowVolumeFilter::parse("b=6").is_err());
        assert!(ShowVolumeFilter::parse("w=79").is_err());
        assert!(ShowVolumeFilter::parse("h=0").is_err());
        assert!(ShowVolumeFilter::parse("f=1.5").is_err());
    }

    #[test]
    fn showwaves_option_table() {
        let f = ShowWavesFilter::parse(
            "s=96x48:mode=p2p:n=1/2:rate=50:split_channels=1:colors=red|blue:scale=sqrt:draw=full",
        )
        .unwrap();
        assert_eq!((f.w, f.h), (96, 48));
        assert_eq!(f.mode, 2);
        assert_eq!(f.n, AVRational::new(1, 2));
        assert_eq!(f.rate, AVRational::new(50, 1));
        assert!(f.split_channels);
        assert_eq!(f.colors, "red|blue");
        assert_eq!(f.scale, 2);
        assert_eq!(f.draw_mode, 1);
        let pic = ShowWavesFilter::parse_pic("s=96x48:filter=peak").unwrap();
        assert_eq!(pic.filter_mode, 1);
        assert_eq!(pic.mode, 3);
        assert_eq!(pic.n, AVRational::new(0, 1));
        assert!(ShowWavesFilter::parse("mode=4").is_err());
        assert!(ShowWavesFilter::parse_pic("filter=2").is_err());
    }

    #[test]
    fn afwtdn_option_table() {
        let f = AFwtdnFilter::parse(
            "sigma=0.1:levels=3:wavet=bl3:percent=50:profile=1:adaptive=1:samples=512:softness=2",
        )
        .unwrap();
        assert_eq!(f.sigma, 0.1);
        assert_eq!(f.levels, 3);
        assert_eq!(f.wavelet_type, AFWTDN_WAVET_BL3 as i32);
        assert_eq!(f.percent, 50.0);
        assert!(f.need_profile);
        assert!(f.adaptive);
        assert_eq!(f.nb_samples, 512);
        assert_eq!(f.softness, 2.0);
        assert_eq!(AFwtdnFilter::parse("wavet=sym2").unwrap().wavelet_type, 0);
        assert!(AFwtdnFilter::parse("levels=13").is_err());
        assert!(AFwtdnFilter::parse("samples=511").is_err());
        assert!(AFwtdnFilter::parse("wavet=7").is_err());
    }
}
