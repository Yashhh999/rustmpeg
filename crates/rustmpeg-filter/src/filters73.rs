//! Filter batch 73: `chorus` and `flanger`.
//!
//! Clean-room ports against FFmpeg `release/9.1`.
//!
//! # Selection / audit summary
//!
//! Audited the PENDING `libavfilter` entries in `.rustmpeg/PROGRESS.json`
//! (362 entries, library=libavfilter) by grepping `src/` for the concrete
//! filter structs / `create_filter` arms. The vast majority are:
//!
//! * STALE (already implemented under another name or in an earlier batch):
//!   e.g. `af_aformat`, `af_anull`, `af_adeclick`, `af_afwtdn`, `af_aiir`,
//!   `af_asupercut`, `af_dialoguenhance`, `avf_showwaves`, `avf_showspectrum`,
//!   `avf_avectorscope`, `asrc_sine/sinc`, the whole `vf_*` DSP set, etc.
//! * INFEASIBLE for this single-in/single-out deterministic byte-exact port:
//!   * multi-in/out (`acrossover/amerge/amix/amultiply/anlms/arls/asdr/
//!     axcorrelate/aap/channelsplit/headphone/join/sidechaincompress/afir/
//!     surround`),
//!   * external libraries (`bs2b/ladspa/lv2/rubberband/sofalizer/whisper/
//!     asr(pocketsphinx)/arnndn(neural)/afftdn(FFT+ff_get_audio_buffer)/
//!     firequalizer(RDFT)/apsyclip(FFT)/dynaudnorm/loudnorm(ebur128)/
//!     iccdetect/iccgen(lcms2)/zscale(libzimg)/lensfun/libplacebo/libopencv/
//!     libvmaf/frei0r/quirc/subtitles(libass)/drawtext(libfreetype)/
//!     vidstab/opencolorio/lcevc`),
//!   * GPU / hardware / DNN (`*_cuda/*_vaapi/*_qsv/*_amf/*_d3d12/*_vulkan/
//!     *_opencl/hwupload/hwmap/hwdownload/dnn_*/nnedi/sr/derain`),
//!   * sources / sinks (`asrc_*/vsrc_*/asink_*/vsink_*/buffersrc/buffersink`),
//!   * codec-coupled (`vf_mcdeint` needs the snow encoder, `vf_uspp` needs
//!     snow/h264 encoders), `vf_drawvg` (81 KB vector-graphics language),
//!   * templates / arch-asm / core infra (`*_template.c`, `x86/`, `aarch64/`,
//!     `riscv/`, `formats.c`, `framesync.c`, `audio.c`, `video.c`, ...).
//! * REJECTED for uninitialized C heap delay-buffer state (per task guidance):
//!   `af_vibrato` (`av_malloc_array` delay line read before write). The
//!   `ff_get_audio_buffer` sliding-window filters (`dynaudnorm`, `apsyclip`,
//!   `afftdn`) and `av_malloc_array` history buffers (`loudnorm`) likewise.
//!
//! The genuinely-missing, feasible SISO audio filters found were `chorus`
//! (`af_chorus.c`) and `flanger` (`af_flanger.c`). Both allocate their delay
//! lines with `av_samples_alloc_array_and_samples`, which zeroes the buffer
//! via `av_samples_set_silence` (confirmed in `libavutil/samplefmt.c`), and
//! all other state with `av_calloc` — so they are fully deterministic and
//! byte-exact portable. (An earlier batch note had over-rejected them as
//! "uninitialized"; the zeroing allocation is verified here.)
//!
//! Source:
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/af_chorus.c`
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/af_flanger.c`
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/generate_wave_table.c`
//!
//! # Implemented
//!
//! * `chorus` (`af_chorus.c`): multi-voice chorus. Options: `in_gain`
//!   (0..1, default 0.4), `out_gain` (0..1, default 0.4), `delays`, `decays`,
//!   `speeds`, `depths` (pipe-separated float lists, all four required, same
//!   count, speeds > 0). Format: planar `fltp` only, any channel count.
//!   Adds `max_samples` silence tail at EOF (`request_frame` fade-out).
//! * `flanger` (`af_flanger.c`): flanger with LFO-swept delay line. Options:
//!   `delay` (0..30 ms, default 0), `depth` (0..10 ms, default 2), `regen`
//!   (-95..95, default 0), `width` (0..100, default 71), `speed` (0.1..10,
//!   default 0.5), `shape` (sinusoidal/triangular, default sinusoidal),
//!   `phase` (0..100, default 25), `interp` (linear/quadratic, default
//!   linear). Format: planar `dblp` only, any channel count. No EOF tail.
//!
//! # Limits / oracle notes
//!
//! * Oracle tests pin `-cpuflags 0 -filter_threads 1` and compare raw packed
//!   little-endian bytes produced by system ffmpeg 9.1.
//! * Timeline (`ctx->is_disabled`), slice threading and `process_command`
//!   are not modelled; processing is scalar and deterministic.
//! * `chorus`'s EOF fade-out is produced by the drain path (empty input frame
//!   -> one output frame holding the whole `fade_out` tail); the C code emits
//!   it in <=2048-sample chunks but the concatenated sample stream is identical.
//! * Sample data is stored little-endian, like the rest of the crate.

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
    clippy::derive_partial_eq_without_eq,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::identity_op,
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::redundant_clone,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::explicit_iter_loop,
    clippy::must_use_candidate,
    clippy::comparison_chain,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::nonminimal_bool,
    clippy::items_after_statements,
    clippy::semicolon_if_nothing_returned,
    clippy::manual_midpoint,
    clippy::neg_multiply,
    clippy::unnecessary_literal_bound,
    clippy::manual_memcpy,
    clippy::doc_markdown,
    clippy::wildcard_imports,
    clippy::cast_lossless,
    clippy::needless_pass_by_value,
    clippy::large_stack_arrays,
    clippy::excessive_precision
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP,
};
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

const EINVAL: i32 = -22;
const INT_MAX: i64 = i32::MAX as i64;
const PI: f64 = std::f64::consts::PI;

/// `enum WaveType` (generate_wave_table.h).
const WAVE_SIN: i32 = 0;
const WAVE_TRI: i32 = 1;

// ------------------------------------------------------------------ args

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

/// `AV_OPT_TYPE_FLOAT`: range-check the double, then store as float.
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_DOUBLE`: range-check and store the double.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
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

/// `av_clipd` (C FFMIN(FFMAX(a, amin), amax); NaN maps to amin).
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// C `MOD(a,b)` from af_chorus.c: a single conditional subtract (arguments
/// are bounded so one subtract suffices).
fn chorus_mod(a: i64, b: i64) -> i64 {
    if a >= b {
        a - b
    } else {
        a
    }
}

/// `lrint` / `rint`: round to nearest, ties to even (default FP rounding mode).
fn lrint(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `sscanf("%f")` / `sscanf("%lf")`: longest numeric prefix of the token.
fn sscanf_double(tok: &str) -> Option<f64> {
    let t = tok.trim_start();
    for end in (1..=t.len()).rev() {
        if !t.is_char_boundary(end) {
            continue;
        }
        if let Ok(v) = t[..end].parse::<f64>() {
            return Some(v);
        }
    }
    None
}

/// `strtok` on a delimiter set: skip runs of delimiters / empty tokens.
fn strtok_items<'a>(s: &'a str, delims: &[char]) -> Vec<&'a str> {
    s.split(|c| delims.contains(&c))
        .filter(|t| !t.is_empty())
        .collect()
}

// ---------------------------------------------------------- audio frames

fn bps_of(fmt: i32) -> usize {
    av_get_bytes_per_sample(fmt).max(0) as usize
}

fn fmt_planar(fmt: i32) -> bool {
    av_sample_fmt_is_planar(fmt)
}

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 {
        f.channels as usize
    } else if link.channels > 0 {
        link.channels as usize
    } else {
        0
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
            sample_rate: frame.sample_rate,
            time_base: if frame.time_base.den != 0 {
                frame.time_base
            } else {
                link.time_base
            },
        }
    }

    /// Allocate a zeroed audio frame of `ns` samples.
    fn alloc(&self, ns: usize) -> AVFrame {
        let bps = bps_of(self.format);
        let mut out = AVFrame::new();
        out.format = self.format;
        out.channels = self.channels as i32;
        out.channel_layout = self.channel_layout;
        out.sample_rate = self.sample_rate;
        out.time_base = self.time_base;
        out.nb_samples = ns as i32;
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

/// `av_frame_copy_props` subset for audio frames.
fn copy_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.pkt_dts = src.pkt_dts;
    dst.pkt_duration = src.pkt_duration;
    dst.duration = src.duration;
    dst.time_base = src.time_base;
    dst.flags = src.flags;
    dst.channel_layout = src.channel_layout;
    dst.ch_layout = src.ch_layout.clone();
    dst.sample_rate = src.sample_rate;
    dst.channels = src.channels;
    dst.format = src.format;
}

/// Snapshot every active plane of a frame (used before writing an output
/// that may alias the input when C would process in place).
fn snapshot_planes(f: &AVFrame, planes: usize) -> Vec<Vec<u8>> {
    (0..planes).map(|p| f.plane(p).to_vec()).collect()
}

/// Build an output frame: the input itself when writable, else a fresh
/// buffer with the C `av_frame_copy_props`.
fn output_frame(frame: AVFrame, p: &AudioParams) -> (AVFrame, bool) {
    if frame.is_writable() {
        (frame, true)
    } else {
        let ns = frame.nb_samples.max(0) as usize;
        let mut out = p.alloc(ns);
        copy_props(&mut out, &frame);
        (out, false)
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

// ------------------------------------------------------- generate_wave_table

/// Sample storage trait for `ff_generate_wave_table` (the C `sample_fmt`
/// switch). The C code stores little-endian; on x86 a native store of `T`
/// produces the same bytes, so `table[i] = T::cast(d)` is byte-identical.
trait WaveSample: Copy {
    fn cast(d: f64) -> Self;
}
impl WaveSample for f32 {
    fn cast(d: f64) -> Self {
        d as f32
    }
}
impl WaveSample for f64 {
    fn cast(d: f64) -> Self {
        d
    }
}
impl WaveSample for i16 {
    fn cast(d: f64) -> Self {
        (if d < 0.0 { d - 0.5 } else { d + 0.5 }) as i16
    }
}
impl WaveSample for i32 {
    fn cast(d: f64) -> Self {
        (if d < 0.0 { d - 0.5 } else { d + 0.5 }) as i32
    }
}

/// `ff_generate_wave_table` (generate_wave_table.c). Writes `table_size`
/// entries of type `T` (`FLT`/`DBL`/`S16`/`S32`) into `table`.
fn generate_wave_table<T: WaveSample>(
    wave_type: i32,
    table: &mut [T],
    table_size: i32,
    min: f64,
    max: f64,
    phase: f64,
) {
    if table_size <= 0 {
        return;
    }
    let ts = table_size as usize;
    let phase_offset = (phase / PI / 2.0 * table_size as f64 + 0.5) as u32;
    for i in 0..ts {
        let point = (i as u32 + phase_offset) % table_size as u32;
        let mut d: f64;
        match wave_type {
            WAVE_SIN => {
                d = ((point as f64 / table_size as f64 * 2.0 * PI).sin() + 1.0) / 2.0;
            }
            WAVE_TRI => {
                d = point as f64 * 2.0 / table_size as f64;
                match 4 * point / table_size as u32 {
                    0 => d = d + 0.5,
                    1 | 2 => d = 1.5 - d,
                    3 => d = d - 1.5,
                    _ => {}
                }
            }
            _ => return,
        }
        d = d * (max - min) + min;
        table[i] = T::cast(d);
    }
}

// ================================================================ chorus

/// `af_chorus.c`: multi-voice chorus effect (planar float).
pub struct ChorusFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `in_gain` (0..1, default 0.4).
    pub in_gain: f32,
    /// `out_gain` (0..1, default 0.4).
    pub out_gain: f32,
    delays: Vec<f32>,
    decays: Vec<f32>,
    speeds: Vec<f32>,
    depths: Vec<f32>,
    /// Number of chorus voices (`s->num_chorus`).
    pub num_chorus: usize,
    /// `s->max_samples` (largest `(delay+depth)*sr/1000`).
    max_samples: usize,
    /// `s->length[n]` (LFO period in samples per voice).
    length: Vec<usize>,
    /// `s->lookup_table[n]` (int32 LFO per voice).
    lookup_table: Vec<Vec<i32>>,
    /// `s->chorusbuf[c]` (per-channel delay line, zeroed).
    chorusbuf: Vec<Vec<f32>>,
    /// `s->phase[c][n]` (per-channel per-voice LFO phase).
    phase: Vec<Vec<i32>>,
    /// `s->counter[c]` (per-channel write index).
    counter: Vec<i32>,
    /// `s->fade_out` (EOF tail samples remaining).
    fade_out: usize,
    /// `s->next_pts`.
    next_pts: i64,
    channels: usize,
    sample_rate: i32,
    configured: bool,
}

impl ChorusFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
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
            in_gain: 0.4,
            out_gain: 0.4,
            delays: Vec::new(),
            decays: Vec::new(),
            speeds: Vec::new(),
            depths: Vec::new(),
            num_chorus: 0,
            max_samples: 0,
            length: Vec::new(),
            lookup_table: Vec::new(),
            chorusbuf: Vec::new(),
            phase: Vec::new(),
            counter: Vec::new(),
            fade_out: 0,
            next_pts: i64::MIN,
            channels: 0,
            sample_rate: 0,
            configured: false,
        };
        let mut delays_str: Option<String> = None;
        let mut decays_str: Option<String> = None;
        let mut speeds_str: Option<String> = None;
        let mut depths_str: Option<String> = None;
        walk_opts(
            args,
            &["in_gain", "out_gain", "delays", "decays", "speeds", "depths"],
            |key, val| {
                match key {
                    "in_gain" => f.in_gain = parse_float_opt(val, 0.0, 1.0)?,
                    "out_gain" => f.out_gain = parse_float_opt(val, 0.0, 1.0)?,
                    "delays" => delays_str = Some(val.to_string()),
                    "decays" => decays_str = Some(val.to_string()),
                    "speeds" => speeds_str = Some(val.to_string()),
                    "depths" => depths_str = Some(val.to_string()),
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init(): all four list options are mandatory.
        let (delays_str, decays_str, speeds_str, depths_str) = match (
            delays_str,
            decays_str,
            speeds_str,
            depths_str,
        ) {
            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
            _ => return Err(EINVAL),
        };
        f.delays = parse_float_list(&delays_str)?;
        f.decays = parse_float_list(&decays_str)?;
        f.speeds = parse_float_list(&speeds_str)?;
        f.depths = parse_float_list(&depths_str)?;
        if f.delays.is_empty()
            || f.delays.len() != f.decays.len()
            || f.delays.len() != f.speeds.len()
            || f.delays.len() != f.depths.len()
        {
            return Err(EINVAL);
        }
        f.num_chorus = f.delays.len();
        for &sp in &f.speeds {
            if !(sp > 0.0) {
                return Err(EINVAL);
            }
        }
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        let sr = link.sample_rate;
        let channels = link.channels.max(0) as usize;
        if channels == 0 {
            return Err(EINVAL);
        }
        let srf = f64::from(sr);
        let n = self.num_chorus;
        let mut length = vec![0usize; n];
        let mut lookup_table: Vec<Vec<i32>> = Vec::with_capacity(n);
        let mut max_samples = 0usize;
        for v in 0..n {
            let samples = ((self.delays[v] as f64 + self.depths[v] as f64) * srf / 1000.0) as i32;
            let depth_samples = (self.depths[v] as f64 * srf / 1000.0) as i32;
            // length[n] = av_clipd(sample_rate / speeds[n], 0, INT_MAX)
            let len = av_clipd(srf / f64::from(self.speeds[v]), 0.0, INT_MAX as f64) as i32;
            if len < 1 {
                return Err(EINVAL);
            }
            length[v] = len as usize;
            let mut tbl = vec![0i32; len as usize];
            generate_wave_table(WAVE_SIN, &mut tbl, len, 0.0, depth_samples as f64, 0.0);
            lookup_table.push(tbl);
            max_samples = max_samples.max(samples.max(0) as usize);
        }
        self.length = length;
        self.lookup_table = lookup_table;
        self.max_samples = max_samples;
        self.channels = channels;
        self.sample_rate = sr;
        // chorusbuf / phase / counter are av_calloc / av_samples_alloc (zeroed).
        self.chorusbuf = vec![vec![0.0f32; max_samples]; channels];
        self.phase = vec![vec![0i32; n]; channels];
        self.counter = vec![0i32; channels];
        self.fade_out = max_samples;
        self.next_pts = i64::MIN;
        self.configured = true;
        Ok(())
    }

    /// Process one frame of `nb_samples` samples per channel from `src`
    /// (planar float) into `dst`, advancing the delay-line state.
    fn process(
        &mut self,
        src: &[Vec<u8>],
        dst: &mut [Vec<u8>],
        nb_samples: usize,
    ) {
        let channels = self.channels;
        let num_chorus = self.num_chorus;
        let max_samples = self.max_samples as i64;
        let in_gain = self.in_gain;
        let out_gain = self.out_gain;
        let decays = &self.decays;
        let length = &self.length;
        let lookup_table = &self.lookup_table;
        for c in 0..channels {
            let src_c = &src[c];
            let dst_c = &mut dst[c];
            let chorusbuf = &mut self.chorusbuf[c];
            let phase = &mut self.phase[c];
            let counter = &mut self.counter[c];
            for i in 0..nb_samples {
                let inp = read_f32(src_c, i);
                let mut out = inp * in_gain;
                for v in 0..num_chorus {
                    let idx = chorus_mod(
                        max_samples + i64::from(*counter) - i64::from(lookup_table[v][phase[v] as usize]),
                        max_samples,
                    ) as usize;
                    out += chorusbuf[idx] * decays[v];
                    phase[v] = chorus_mod(i64::from(phase[v]) + 1, length[v] as i64) as i32;
                }
                out *= out_gain;
                write_f32(dst_c, i, out);
                chorusbuf[*counter as usize] = inp;
                *counter = chorus_mod(i64::from(*counter) + 1, max_samples) as i32;
            }
        }
    }

    /// `request_frame` EOF tail: feed `fade_out` silence samples through the
    /// normal path (C does it in <=2048 chunks; the sample stream is identical).
    fn drain(&mut self, f: &AVFrame, channels: usize) -> Result<AVFrame, i32> {
        let n = self.fade_out;
        let p = AudioParams {
            format: f.format,
            channels,
            channel_layout: f.channel_layout,
            sample_rate: f.sample_rate,
            time_base: f.time_base,
        };
        let mut out = p.alloc(n);
        if n == 0 {
            out.pts = self.next_pts;
            return Ok(out);
        }
        // av_samples_set_silence silence frame, then filter_frame on it.
        let src = vec![vec![0u8; n * 4]; channels];
        let mut dst = vec![vec![0u8; n * 4]; channels];
        self.process(&src, &mut dst, n);
        for c in 0..channels {
            let d = out.plane_mut(c);
            let len = (n * 4).min(d.len());
            d[..len].copy_from_slice(&dst[c][..len]);
        }
        self.fade_out = 0;
        out.pts = self.next_pts;
        Ok(out)
    }
}

/// Parse a pipe-separated float list like `fill_items` (strtok '|' + sscanf '%f').
fn parse_float_list(s: &str) -> Result<Vec<f32>, i32> {
    let mut out = Vec::new();
    for tok in strtok_items(s, &['|']) {
        if let Some(v) = sscanf_double(tok) {
            out.push(v as f32);
        }
    }
    Ok(out)
}

impl ChorusFilter {
    /// Public handle for tests: the per-voice LFO period.
    #[must_use]
    pub fn voice_length(&self, v: usize) -> usize {
        self.length.get(v).copied().unwrap_or(0)
    }
}

impl FilterInstance for ChorusFilter {
    fn name(&self) -> &str {
        "chorus"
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
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if f.format != AV_SAMPLE_FMT_FLTP {
            return Err(EINVAL);
        }
        let channels = channels_of(&f, link);
        if channels == 0 {
            return Err(EINVAL);
        }
        if f.nb_samples <= 0 {
            return self.drain(&f, channels);
        }
        let ns = f.nb_samples as usize;
        let p = AudioParams::from_frame(&f, link);
        let src = snapshot_planes(&f, channels);
        let (mut out, _in_place) = output_frame(f, &p);
        let mut dst = Vec::with_capacity(channels);
        for c in 0..channels {
            dst.push(out.plane_mut(c).to_vec());
        }
        self.process(&src, &mut dst, ns);
        for c in 0..channels {
            let d = out.plane_mut(c);
            let len = (ns * 4).min(d.len());
            d[..len].copy_from_slice(&dst[c][..len]);
        }
        // s->next_pts = frame->pts + rescale(nb_samples, 1/sr, time_base)
        self.next_pts = out.pts + rustmpeg_util::av_rescale_q(
            ns as i64,
            AVRational::new(1, self.sample_rate.max(1)),
            out.time_base,
        );
        Ok(out)
    }
}

// ================================================================ flanger

/// `af_flanger.c`: LFO-swept delay-line flanger (planar double).
pub struct FlangerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `delay` base delay in milliseconds (0..30, default 0).
    pub delay: f64,
    /// `depth` added swept delay in milliseconds (0..10, default 2).
    pub depth: f64,
    /// `regen` percentage regeneration (-95..95, default 0).
    pub regen: f64,
    /// `width` percentage of delayed signal mixed (0..100, default 71).
    pub width: f64,
    /// `speed` sweeps per second (0.1..10, default 0.5).
    pub speed: f64,
    /// `shape` (WAVE_SIN=0 / WAVE_TRI=1, default WAVE_SIN).
    pub shape: i32,
    /// `phase` swept wave percentage phase-shift (0..100, default 25).
    pub phase: f64,
    /// `interp` (0 linear / 1 quadratic, default 0).
    pub interp: i32,
    // derived (init)
    delay_min: f64,
    delay_depth: f64,
    feedback_gain: f64,
    delay_gain: f64,
    channel_phase: f64,
    in_gain: f64,
    // config
    max_samples: usize,
    lfo_length: usize,
    delay_buffer: Vec<Vec<f64>>,
    delay_buf_pos: usize,
    delay_last: Vec<f64>,
    lfo: Vec<f32>,
    lfo_pos: usize,
    channels: usize,
    sample_rate: i32,
    configured: bool,
}

impl FlangerFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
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
            delay: 0.0,
            depth: 2.0,
            regen: 0.0,
            width: 71.0,
            speed: 0.5,
            shape: WAVE_SIN,
            phase: 25.0,
            interp: 0,
            delay_min: 0.0,
            delay_depth: 0.0,
            feedback_gain: 0.0,
            delay_gain: 0.0,
            channel_phase: 0.0,
            in_gain: 0.0,
            max_samples: 0,
            lfo_length: 0,
            delay_buffer: Vec::new(),
            delay_buf_pos: 0,
            delay_last: Vec::new(),
            lfo: Vec::new(),
            lfo_pos: 0,
            channels: 0,
            sample_rate: 0,
            configured: false,
        };
        let shape_names: &[(&str, i64)] = &[
            ("sinusoidal", WAVE_SIN as i64),
            ("s", WAVE_SIN as i64),
            ("triangular", WAVE_TRI as i64),
            ("t", WAVE_TRI as i64),
        ];
        let interp_names: &[(&str, i64)] = &[("linear", 0), ("quadratic", 1)];
        walk_opts(
            args,
            &["delay", "depth", "regen", "width", "speed", "shape", "phase", "interp"],
            |key, val| {
                match key {
                    "delay" => f.delay = parse_double_opt(val, 0.0, 30.0)?,
                    "depth" => f.depth = parse_double_opt(val, 0.0, 10.0)?,
                    "regen" => f.regen = parse_double_opt(val, -95.0, 95.0)?,
                    "width" => f.width = parse_double_opt(val, 0.0, 100.0)?,
                    "speed" => f.speed = parse_double_opt(val, 0.1, 10.0)?,
                    "shape" => {
                        f.shape = parse_int_named(val, shape_names, WAVE_SIN as f64, 1.0)? as i32
                    }
                    "phase" => f.phase = parse_double_opt(val, 0.0, 100.0)?,
                    "interp" => {
                        f.interp = parse_int_named(val, interp_names, 0.0, 1.0)? as i32
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init()
        f.feedback_gain = f.regen / 100.0;
        f.delay_gain = f.width / 100.0;
        f.channel_phase = f.phase / 100.0;
        f.delay_min = f.delay / 1000.0;
        f.delay_depth = f.depth / 1000.0;
        f.in_gain = 1.0 / (1.0 + f.delay_gain);
        f.delay_gain /= 1.0 + f.delay_gain;
        f.delay_gain *= 1.0 - f.feedback_gain.abs();
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        let sr = link.sample_rate;
        let channels = link.channels.max(0) as usize;
        if channels == 0 {
            return Err(EINVAL);
        }
        let srf = f64::from(sr);
        // config_input
        self.max_samples = ((self.delay_min + self.delay_depth) * srf + 2.5) as i32 as usize;
        self.lfo_length = (srf / self.speed) as i32 as usize;
        if self.lfo_length == 0 {
            return Err(EINVAL);
        }
        self.delay_last = vec![0.0f64; channels];
        self.lfo = vec![0.0f32; self.lfo_length];
        let min = lrint(self.delay_min * srf) as f64;
        let max = self.max_samples as f64 - 2.0;
        generate_wave_table(
            self.shape,
            &mut self.lfo,
            self.lfo_length as i32,
            min,
            max,
            3.0 * PI / 2.0,
        );
        // delay_buffer: av_samples_alloc_array_and_samples (zeroed).
        self.delay_buffer = vec![vec![0.0f64; self.max_samples]; channels];
        self.delay_buf_pos = 0;
        self.lfo_pos = 0;
        self.channels = channels;
        self.sample_rate = sr;
        self.configured = true;
        Ok(())
    }

    fn process(&mut self, src: &[Vec<u8>], dst: &mut [Vec<u8>], nb_samples: usize) {
        let channels = self.channels;
        let max_samples = self.max_samples;
        let lfo_length = self.lfo_length;
        let feedback_gain = self.feedback_gain;
        let in_gain = self.in_gain;
        let delay_gain = self.delay_gain;
        let channel_phase_pct = self.channel_phase;
        let interp = self.interp;
        let lfo = &self.lfo;
        for i in 0..nb_samples {
            self.delay_buf_pos = (self.delay_buf_pos + max_samples - 1) % max_samples;
            for chan in 0..channels {
                let src_c = &src[chan];
                let dst_c = &mut dst[chan];
                let delay_buffer = &mut self.delay_buffer[chan];
                let channel_phase = ((chan * lfo_length) as f64 * channel_phase_pct + 0.5) as i32;
                let lfo_idx = (self.lfo_pos as i64 + i64::from(channel_phase)) as usize % lfo_length;
                let delay = f64::from(lfo[lfo_idx]);
                let mut int_delay = delay as i32;
                let frac_delay = delay - delay.trunc();
                let inp = read_f64(src_c, i);
                delay_buffer[self.delay_buf_pos] = inp + self.delay_last[chan] * feedback_gain;
                let base = self.delay_buf_pos as i64;
                let delayed_0 = delay_buffer[chorus_mod(base + i64::from(int_delay), max_samples as i64) as usize];
                int_delay += 1;
                let delayed_1 = delay_buffer[chorus_mod(base + i64::from(int_delay), max_samples as i64) as usize];
                int_delay += 1;
                let delayed;
                if interp == 0 {
                    delayed = delayed_0 + (delayed_1 - delayed_0) * frac_delay;
                } else {
                    let delayed_2 = delay_buffer[chorus_mod(base + i64::from(int_delay), max_samples as i64) as usize];
                    let delayed_2 = delayed_2 - delayed_0;
                    let delayed_1 = delayed_1 - delayed_0;
                    let a = delayed_2 * 0.5 - delayed_1;
                    let b = delayed_1 * 2.0 - delayed_2 * 0.5;
                    delayed = delayed_0 + (a * frac_delay + b) * frac_delay;
                }
                self.delay_last[chan] = delayed;
                let out = inp * in_gain + delayed * delay_gain;
                write_f64(dst_c, i, out);
            }
            self.lfo_pos = (self.lfo_pos + 1) % lfo_length;
        }
    }
}

impl FilterInstance for FlangerFilter {
    fn name(&self) -> &str {
        "flanger"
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
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if f.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let channels = channels_of(&f, link);
        if channels == 0 {
            return Err(EINVAL);
        }
        if f.nb_samples <= 0 {
            let p = AudioParams::from_frame(&f, link);
            return Ok(p.alloc(0));
        }
        let ns = f.nb_samples as usize;
        let p = AudioParams::from_frame(&f, link);
        let src = snapshot_planes(&f, channels);
        let (mut out, _in_place) = output_frame(f, &p);
        let mut dst = Vec::with_capacity(channels);
        for c in 0..channels {
            dst.push(out.plane_mut(c).to_vec());
        }
        self.process(&src, &mut dst, ns);
        for c in 0..channels {
            let d = out.plane_mut(c);
            let len = (ns * 8).min(d.len());
            d[..len].copy_from_slice(&dst[c][..len]);
        }
        Ok(out)
    }
}

/// `AV_OPT_TYPE_INT` with a unit's named constants.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    let v = parse_f64(t)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

// ============================================================ create_filter

/// Factory by filter name (graphparser subset).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    };
    match name {
        "chorus" => Ok(ChorusFilter::parse(args)? as Box<dyn FilterInstance>),
        "flanger" => Ok(FlangerFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(-22),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio_link(fmt: i32, ch: usize, rate: i32) -> Link {
        let mut l = Link::new(MEDIA_AUDIO);
        l.format = fmt;
        l.channels = ch as i32;
        l.sample_rate = rate;
        l.channel_layout = (1u64 << ch) - 1;
        l.time_base = AVRational::new(1, rate);
        l
    }

    fn frame(fmt: i32, ch: usize, ns: usize, rate: i32) -> AVFrame {
        let p = AudioParams {
            format: fmt,
            channels: ch,
            channel_layout: (1u64 << ch) - 1,
            sample_rate: rate,
            time_base: AVRational::new(1, rate),
        };
        p.alloc(ns)
    }

    #[test]
    fn chorus_parse_defaults_and_validation() {
        assert!(ChorusFilter::parse("").is_err()); // lists mandatory
        let f = ChorusFilter::parse(
            "in_gain=0.5:out_gain=0.5:delays=10|10:decays=0.5|0.5:speeds=0.5|0.5:depths=0.5|0.5",
        )
        .unwrap();
        assert_eq!(f.num_chorus, 2);
        assert_eq!(f.in_gain, 0.5);
        assert!(ChorusFilter::parse("delays=10:decays=0.5:speeds=0.5:depths=0.5").is_ok());
        // mismatched list lengths
        assert!(ChorusFilter::parse("delays=10|10:decays=0.5:speeds=0.5:depths=0.5").is_err());
        // non-positive speed
        assert!(ChorusFilter::parse("delays=10:decays=0.5:speeds=0:depths=0.5").is_err());
        // out of range gain
        assert!(ChorusFilter::parse("in_gain=2:delays=10:decays=0.5:speeds=0.5:depths=0.5").is_err());
    }

    #[test]
    fn flanger_parse_defaults() {
        let f = FlangerFilter::parse("").unwrap();
        assert_eq!(f.delay, 0.0);
        assert_eq!(f.depth, 2.0);
        assert_eq!(f.regen, 0.0);
        assert_eq!(f.width, 71.0);
        assert_eq!(f.speed, 0.5);
        assert_eq!(f.shape, WAVE_SIN);
        assert_eq!(f.phase, 25.0);
        assert_eq!(f.interp, 0);
        assert!(FlangerFilter::parse("shape=triangular").is_ok());
        assert!(FlangerFilter::parse("interp=quadratic").is_ok());
        assert!(FlangerFilter::parse("speed=0.05").is_err());
        assert!(FlangerFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn chorus_identity_run() {
        let mut f = ChorusFilter::parse(
            "in_gain=0.5:out_gain=0.5:delays=10:decays=0.5:speeds=0.5:depths=0.5",
        )
        .unwrap();
        let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 44100);
        f.configure(&link).unwrap();
        assert_eq!(f.voice_length(0), 88200); // 44100 / 0.5
        let inp = frame(AV_SAMPLE_FMT_FLTP, 2, 64, 44100);
        let out = f.filter_frame(&link, inp).unwrap();
        assert_eq!(out.nb_samples, 64);
        // drain produces the fade-out tail
        let empty = frame(AV_SAMPLE_FMT_FLTP, 2, 0, 44100);
        let tail = f.filter_frame(&link, empty).unwrap();
        assert_eq!(tail.nb_samples as usize, f.max_samples);
    }

    #[test]
    fn flanger_identity_run() {
        let mut f = FlangerFilter::parse("").unwrap();
        let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, 44100);
        f.configure(&link).unwrap();
        let inp = frame(AV_SAMPLE_FMT_DBLP, 2, 64, 44100);
        let out = f.filter_frame(&link, inp).unwrap();
        assert_eq!(out.nb_samples, 64);
        assert_eq!(out.format, AV_SAMPLE_FMT_DBLP);
    }

    #[test]
    fn factory() {
        assert!(create_filter("chorus").is_err());
        assert!(create_filter(
            "chorus=delays=10:decays=0.5:speeds=0.5:depths=0.5"
        )
        .is_ok());
        assert!(create_filter("flanger").is_ok());
        assert!(create_filter("bogus").is_err());
    }
}
