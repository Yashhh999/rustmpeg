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
//! Filter batch 71: `dcshift`, `extrastereo`, `apulsator`, `acrusher`.
//!
//! Clean-room ports against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Audited the PENDING `libavfilter` names in `.rustmpeg/PROGRESS.json` (many
//! stale). Searched this crate for the feasible single-input/single-output
//! deterministic audio DSP candidates not already present. Rejected multi-in/out
//! (acrossover/amix/amerge/afir/...), sources/sinks, GPU/external-lib/neural
//! (rubberband/speex/arnndn/loudnorm/dynaudnorm/...), and filters with
//! uninitialized C heap state (asupercut/asubcut/asuperpass/asuperstop family
//! reads `ff_get_audio_buffer()` state without zeroing; vibrato/flanger/chorus
//! per earlier batch notes). The four implemented here are deterministic with
//! zeroed/explicit state and no external deps.
//!
//! Sources:
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/af_dcshift.c`
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/af_extrastereo.c`
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/af_apulsator.c`
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/af_acrusher.c`
//!
//! # Implemented
//!
//! * `dcshift` (`af_dcshift.c`): DC shift + optional limiter. Options:
//!   `shift` (dbl, default 0, -1..1), `limitergain` (dbl, default 0, 0..1).
//!   Format: `s32p` only, any channel count.
//! * `extrastereo` (`af_extrastereo.c`): stereo difference amplification.
//!   Options: `m` (float, default 2.5, -10..10), `c` (bool, default 1).
//!   Format: packed `flt` only, stereo only (matches C `query_formats`).
//! * `apulsator` (`af_apulsator.c`): stereo amplitude LFO pulsator. Options:
//!   `level_in`, `level_out`, `mode` (sine/triangle/square/sawup/sawdown),
//!   `amount`, `offset_l`, `offset_r`, `width`, `timing` (bpm/ms/hz), `bpm`,
//!   `ms`, `hz`. Format: packed `dbl` only, stereo only. LFO phase starts at 0
//!   (C zeroed priv); deterministic.
//! * `acrusher` (`af_acrusher.c`): bit reduction / sample reduction / LFO.
//!   Options: `level_in`, `level_out`, `bits`, `mix`, `mode` (lin/log), `dc`,
//!   `aa`, `samples`, `lfo`, `lforange`, `lforate`. Format: packed `dbl` only,
//!   any channel count. SR state is zero-initialized (C uses av_calloc).
//!
//! # Limits / oracle notes
//!
//! * Oracle tests pin `-cpuflags 0 -filter_threads 1` and compare raw packed/
//!   planar sample bytes produced by system ffmpeg 9.1.
//! * `acrusher` uses `roundf()` in C for the bit-reduction `k` (float rounding)
//!   while intermediate `y` is double; this port mirrors that exactly.
//! * Timeline / slice threading / process_command are not modelled; processing
//!   is scalar and deterministic.
//! * Sample data is stored little-endian, like the rest of the crate.

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S32P};
use rustmpeg_util::{AVBuffer, AVFrame};

const EINVAL: i32 = -22;

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 { f.channels as usize } else if link.channels > 0 { link.channels as usize } else { 0 }
}
fn read_f32(s: &[u8], i: usize) -> f32 { let o=i*4; if o+4>s.len(){return 0.0;} f32::from_le_bytes(s[o..o+4].try_into().unwrap()) }
fn read_f64(s: &[u8], i: usize) -> f64 { let o=i*8; if o+8>s.len(){return 0.0;} f64::from_le_bytes(s[o..o+8].try_into().unwrap()) }
fn read_i32(s: &[u8], i: usize) -> i32 { let o=i*4; if o+4>s.len(){return 0;} i32::from_le_bytes(s[o..o+4].try_into().unwrap()) }
fn write_f32(s: &mut [u8], i: usize, v: f32) { let o=i*4; if o+4>s.len(){return;} s[o..o+4].copy_from_slice(&v.to_le_bytes()); }
fn write_f64(s: &mut [u8], i: usize, v: f64) { let o=i*8; if o+8>s.len(){return;} s[o..o+8].copy_from_slice(&v.to_le_bytes()); }
fn write_i32(s: &mut [u8], i: usize, v: i32) { let o=i*4; if o+4>s.len(){return;} s[o..o+4].copy_from_slice(&v.to_le_bytes()); }
fn snapshot_plane(f: &AVFrame, p: usize) -> Vec<u8> { f.plane(p).to_vec() }

fn parse_bool(s: &str) -> Result<bool, i32> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1"|"true"|"yes"|"on" => Ok(true),
        "0"|"false"|"no"|"off" => Ok(false),
        other => other.parse::<i64>().map(|v| v!=0).map_err(|_| EINVAL),
    }
}
fn parse_f64(s: &str) -> Result<f64, i32> { s.trim().parse::<f64>().map_err(|_| EINVAL) }
fn parse_i64(s: &str) -> Result<i64, i32> { s.trim().parse::<i64>().map_err(|_| EINVAL) }

fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where F: FnMut(&str, &str) -> Result<(), i32> {
    if args.is_empty() { return Ok(()); }
    let mut pos = 0usize;
    for part in args.split(':') {
        if part.is_empty() { continue; }
        if let Some((k, v)) = part.split_once('=') {
            set(k.trim(), v.trim())?;
        } else {
            if pos >= positional.len() { return Err(EINVAL); }
            set(positional[pos], part.trim())?;
            pos += 1;
        }
    }
    Ok(())
}

// -------------------------------------------------------------------------
// dcshift (af_dcshift.c)
// -------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DcShiftFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    dcshift: f64,
    limitergain: f64,
    limiterthreshold: f64,
}

impl Default for DcShiftFilter {
    fn default() -> Self {
        Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            dcshift: 0.0,
            limitergain: 0.0,
            limiterthreshold: 0.0,
        }
    }
}

impl DcShiftFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self::default();
        walk_opts(args, &["shift", "limitergain"], |k, v| {
            match k {
                "shift" => { s.dcshift = parse_f64(v)?; if s.dcshift < -1.0 || s.dcshift > 1.0 { return Err(EINVAL); } }
                "limitergain" => { s.limitergain = parse_f64(v)?; if s.limitergain < 0.0 || s.limitergain > 1.0 { return Err(EINVAL); } }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): limiterthreshold = INT32_MAX * (1.0 - (fabs(dcshift) - limitergain))
        s.limiterthreshold = (i32::MAX as f64) * (1.0 - (s.dcshift.abs() - s.limitergain));
        Ok(Box::new(s))
    }
}

#[inline]
fn av_clipl_int32(x: f64) -> i32 {
    // Match av_clipl_int32 behavior: clamp to [INT32_MIN, INT32_MAX]
    if x > i32::MAX as f64 { i32::MAX }
    else if x < i32::MIN as f64 { i32::MIN }
    else { x as i32 }
}

impl FilterInstance for DcShiftFilter {
    fn name(&self) -> &str { "dcshift" }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if f.format != AV_SAMPLE_FMT_S32P { return Err(EINVAL); }
        let channels = channels_of(&f, link);
        let ns = f.nb_samples.max(0) as usize;
        let mut out = AVFrame::new();
        out.format = f.format;
        out.channels = channels as i32;
        out.channel_layout = f.channel_layout;
        out.ch_layout = f.ch_layout.clone();
        out.sample_rate = f.sample_rate;
        out.time_base = f.time_base;
        out.nb_samples = f.nb_samples;
        out.pts = f.pts;
        let dcshift = self.dcshift;
        for ch in 0..channels {
            let src = snapshot_plane(&f, ch);
            let mut dst = vec![0u8; ns * 4];
            if self.limitergain > 0.0 {
                for j in 0..ns {
                    let d0 = read_i32(&src, j) as f64;
                    let mut d = d0;
                    if d > self.limiterthreshold && dcshift > 0.0 {
                        d = (d - self.limiterthreshold) * self.limitergain / ((i32::MAX as f64) - self.limiterthreshold)
                            + self.limiterthreshold + dcshift;
                    } else if d < -self.limiterthreshold && dcshift < 0.0 {
                        d = (d + self.limiterthreshold) * self.limitergain / ((i32::MAX as f64) - self.limiterthreshold)
                            - self.limiterthreshold + dcshift;
                    } else {
                        d = dcshift * (i32::MAX as f64) + d;
                    }
                    write_i32(&mut dst, j, av_clipl_int32(d));
                }
            } else {
                for j in 0..ns {
                    let d = dcshift * ((i32::MAX as f64) + 1.0) + read_i32(&src, j) as f64;
                    write_i32(&mut dst, j, av_clipl_int32(d));
                }
            }
            out.linesize[ch] = dst.len() as i32;
            out.buf[ch] = Some(AVBuffer::from_bytes(&dst));
        }
        Ok(out)
    }
}
// -------------------------------------------------------------------------
// extrastereo (af_extrastereo.c)
// -------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ExtraStereoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    mult: f32,
    clip: bool,
}

impl Default for ExtraStereoFilter {
    fn default() -> Self {
        Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            mult: 2.5,
            clip: true,
        }
    }
}

impl ExtraStereoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self::default();
        walk_opts(args, &["m", "c"], |k, v| {
            match k {
                "m" => { let d = parse_f64(v)?; if d < -10.0 || d > 10.0 { return Err(EINVAL); } s.mult = d as f32; }
                "c" => { s.clip = parse_bool(v)?; }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }
}

#[inline]
fn av_clipf(v: f32, min: f32, max: f32) -> f32 {
    if v < min { min } else if v > max { max } else { v }
}

impl FilterInstance for ExtraStereoFilter {
    fn name(&self) -> &str { "extrastereo" }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if f.format != AV_SAMPLE_FMT_FLT { return Err(EINVAL); }
        let channels = channels_of(&f, link);
        if channels != 2 { return Err(EINVAL); }
        let ns = f.nb_samples.max(0) as usize;
        let src = snapshot_plane(&f, 0);
        let mut dst = vec![0u8; ns * 2 * 4];
        let mult = self.mult;
        for n in 0..ns {
            let left = read_f32(&src, n * 2);
            let right = read_f32(&src, n * 2 + 1);
            let average = (left + right) / 2.0;
            let mut l = average + mult * (left - average);
            let mut r = average + mult * (right - average);
            if self.clip {
                l = av_clipf(l, -1.0, 1.0);
                r = av_clipf(r, -1.0, 1.0);
            }
            write_f32(&mut dst, n * 2, l);
            write_f32(&mut dst, n * 2 + 1, r);
        }
        let mut out = AVFrame::new();
        out.format = f.format;
        out.channels = channels as i32;
        out.channel_layout = f.channel_layout;
        out.ch_layout = f.ch_layout.clone();
        out.sample_rate = f.sample_rate;
        out.time_base = f.time_base;
        out.nb_samples = f.nb_samples;
        out.pts = f.pts;
        out.linesize[0] = dst.len() as i32;
        out.buf[0] = Some(AVBuffer::from_bytes(&dst));
        Ok(out)
    }
}
// -------------------------------------------------------------------------
// apulsator (af_apulsator.c)
// -------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PulsatorMode { Sine=0, Triangle=1, Square=2, SawUp=3, SawDown=4 }
impl PulsatorMode {
    fn from_i64(v: i64) -> Result<Self, i32> {
        Ok(match v { 0=>Self::Sine,1=>Self::Triangle,2=>Self::Square,3=>Self::SawUp,4=>Self::SawDown,_=>return Err(EINVAL)})
    }
    fn from_name(s: &str) -> Result<Self, i32> {
        match s { "sine"=>Ok(Self::Sine),"triangle"=>Ok(Self::Triangle),"square"=>Ok(Self::Square),"sawup"=>Ok(Self::SawUp),"sawdown"=>Ok(Self::SawDown), _=>Err(EINVAL) }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PulsatorTiming { Bpm=0, Ms=1, Hz=2 }
impl PulsatorTiming {
    fn from_i64(v: i64) -> Result<Self, i32> { Ok(match v {0=>Self::Bpm,1=>Self::Ms,2=>Self::Hz,_=>return Err(EINVAL)}) }
    fn from_name(s: &str) -> Result<Self, i32> { match s {"bpm"=>Ok(Self::Bpm),"ms"=>Ok(Self::Ms),"hz"=>Ok(Self::Hz),_=>Err(EINVAL)} }
}

#[derive(Clone, Debug, Default)]
struct SimpleLfo {
    phase: f64,
    freq: f64,
    offset: f64,
    amount: f64,
    pwidth: f64,
    mode: i32,
    srate: i32,
}

fn lfo_advance(lfo: &mut SimpleLfo, count: u32) {
    lfo.phase = (lfo.phase + (count as f64) * lfo.freq / (lfo.srate as f64)).abs();
    if lfo.phase >= 1.0 {
        lfo.phase = lfo.phase % 1.0;
    }
}

fn lfo_get_value(lfo: &SimpleLfo) -> f64 {
    let mut phs = (lfo.phase / lfo.pwidth.min(1.99).max(0.01) + lfo.offset).min(100.0);
    if phs > 1.0 {
        phs = phs % 1.0;
    }
    let val = match lfo.mode {
        0 => (phs * 2.0 * std::f64::consts::PI).sin(),
        1 => {
            if phs > 0.75 { (phs - 0.75) * 4.0 - 1.0 }
            else if phs > 0.25 { -4.0 * phs + 2.0 }
            else { phs * 4.0 }
        }
        2 => if phs < 0.5 { -1.0 } else { 1.0 },
        3 => phs * 2.0 - 1.0,
        4 => 1.0 - phs * 2.0,
        _ => 0.0,
    };
    val * lfo.amount
}

#[derive(Clone, Debug)]
pub struct APulsatorFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    mode: PulsatorMode,
    level_in: f64,
    level_out: f64,
    amount: f64,
    offset_l: f64,
    offset_r: f64,
    pwidth: f64,
    bpm: f64,
    hertz: f64,
    ms: i32,
    timing: PulsatorTiming,
    lfo_l: SimpleLfo,
    lfo_r: SimpleLfo,
    configured: bool,
}

impl Default for APulsatorFilter {
    fn default() -> Self {
        Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            mode: PulsatorMode::Sine,
            level_in: 1.0,
            level_out: 1.0,
            amount: 1.0,
            offset_l: 0.0,
            offset_r: 0.5,
            pwidth: 1.0,
            bpm: 120.0,
            hertz: 2.0,
            ms: 500,
            timing: PulsatorTiming::Hz,
            lfo_l: SimpleLfo::default(),
            lfo_r: SimpleLfo::default(),
            configured: false,
        }
    }
}

impl APulsatorFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self::default();
        walk_opts(args, &[], |k, v| {
            match k {
                "level_in" => { s.level_in = parse_f64(v)?; if s.level_in < 0.015625 || s.level_in > 64.0 { return Err(EINVAL); } }
                "level_out" => { s.level_out = parse_f64(v)?; if s.level_out < 0.015625 || s.level_out > 64.0 { return Err(EINVAL); } }
                "mode" => { s.mode = PulsatorMode::from_name(v).or_else(|_| parse_i64(v).and_then(PulsatorMode::from_i64))?; }
                "amount" => { s.amount = parse_f64(v)?; if s.amount < 0.0 || s.amount > 1.0 { return Err(EINVAL); } }
                "offset_l" => { s.offset_l = parse_f64(v)?; if s.offset_l < 0.0 || s.offset_l > 1.0 { return Err(EINVAL); } }
                "offset_r" => { s.offset_r = parse_f64(v)?; if s.offset_r < 0.0 || s.offset_r > 1.0 { return Err(EINVAL); } }
                "width" => { s.pwidth = parse_f64(v)?; if s.pwidth < 0.0 || s.pwidth > 2.0 { return Err(EINVAL); } }
                "timing" => { s.timing = PulsatorTiming::from_name(v).or_else(|_| parse_i64(v).and_then(PulsatorTiming::from_i64))?; }
                "bpm" => { s.bpm = parse_f64(v)?; if s.bpm < 30.0 || s.bpm > 300.0 { return Err(EINVAL); } }
                "ms" => { s.ms = parse_i64(v)? as i32; if s.ms < 10 || s.ms > 2000 { return Err(EINVAL); } }
                "hz" | "hertz" => { s.hertz = parse_f64(v)?; if s.hertz < 0.01 || s.hertz > 100.0 { return Err(EINVAL); } }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    fn ensure_config(&mut self, sample_rate: i32) {
        if self.configured { return; }
        let freq = match self.timing {
            PulsatorTiming::Bpm => self.bpm / 60.0,
            PulsatorTiming::Ms => 1.0 / (self.ms as f64 / 1000.0),
            PulsatorTiming::Hz => self.hertz,
        };
        for lfo in [&mut self.lfo_l, &mut self.lfo_r] {
            lfo.freq = freq;
            lfo.mode = self.mode as i32;
            lfo.srate = sample_rate;
            lfo.amount = self.amount;
            lfo.pwidth = self.pwidth;
        }
        self.lfo_l.offset = self.offset_l;
        self.lfo_r.offset = self.offset_r;
        self.configured = true;
    }
}

impl FilterInstance for APulsatorFilter {
    fn name(&self) -> &str { "apulsator" }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if f.format != AV_SAMPLE_FMT_DBL { return Err(EINVAL); }
        let channels = channels_of(&f, link);
        if channels != 2 { return Err(EINVAL); }
        self.ensure_config(f.sample_rate.max(1));
        let ns = f.nb_samples.max(0) as usize;
        let src = snapshot_plane(&f, 0);
        let mut dst = vec![0u8; ns * 2 * 8];
        let level_out = self.level_out;
        let level_in = self.level_in;
        let amount = self.amount;
        for n in 0..ns {
            let in_l = read_f64(&src, n * 2) * level_in;
            let in_r = read_f64(&src, n * 2 + 1) * level_in;
            let mut proc_l = in_l;
            let mut proc_r = in_r;
            proc_l *= lfo_get_value(&self.lfo_l) * 0.5 + amount / 2.0;
            proc_r *= lfo_get_value(&self.lfo_r) * 0.5 + amount / 2.0;
            let out_l = (proc_l + in_l * (1.0 - amount)) * level_out;
            let out_r = (proc_r + in_r * (1.0 - amount)) * level_out;
            write_f64(&mut dst, n * 2, out_l);
            write_f64(&mut dst, n * 2 + 1, out_r);
            lfo_advance(&mut self.lfo_l, 1);
            lfo_advance(&mut self.lfo_r, 1);
        }
        let mut out = AVFrame::new();
        out.format = f.format;
        out.channels = channels as i32;
        out.channel_layout = f.channel_layout;
        out.ch_layout = f.ch_layout.clone();
        out.sample_rate = f.sample_rate;
        out.time_base = f.time_base;
        out.nb_samples = f.nb_samples;
        out.pts = f.pts;
        out.linesize[0] = dst.len() as i32;
        out.buf[0] = Some(AVBuffer::from_bytes(&dst));
        Ok(out)
    }
}
// -------------------------------------------------------------------------
// acrusher (af_acrusher.c)
// -------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct SrContext {
    target: f64,
    real: f64,
    samples: f64,
    last: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct LfoContext {
    phase: f64,
    freq: f64,
    offset: f64,
    amount: f64,
    pwidth: f64,
    srate: i32,
}

fn lfo2_get(lfo: &LfoContext) -> f64 {
    let mut phs = (lfo.phase / lfo.pwidth.min(1.99).max(0.01) + lfo.offset).min(100.0);
    if phs > 1.0 { phs = phs % 1.0; }
    let val = ((phs * 360.0) * std::f64::consts::PI / 180.0).sin();
    val * lfo.amount
}
fn lfo2_advance(lfo: &mut LfoContext, count: u32) {
    lfo.phase = (lfo.phase + (count as f64) * lfo.freq * (1.0 / (lfo.srate as f64))).abs();
    if lfo.phase >= 1.0 { lfo.phase = lfo.phase % 1.0; }
}

#[derive(Clone, Debug)]
pub struct ACrusherFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    level_in: f64,
    level_out: f64,
    bits: f64,
    mix: f64,
    mode: i32, // 0 lin, 1 log
    dc: f64,
    aa: f64,
    samples: f64,
    is_lfo: bool,
    lforange: f64,
    lforate: f64,
    // computed
    sqr: f64,
    aa1: f64,
    coeff: f64,
    round: f64,
    smin: f64,
    sdiff: f64,
    idc: f64,
    lfo: LfoContext,
    sr: Vec<SrContext>,
    configured: bool,
}

impl Default for ACrusherFilter {
    fn default() -> Self {
        Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            level_in: 1.0,
            level_out: 1.0,
            bits: 8.0,
            mix: 0.5,
            mode: 0,
            dc: 1.0,
            aa: 0.5,
            samples: 1.0,
            is_lfo: false,
            lforange: 20.0,
            lforate: 0.3,
            sqr: 0.0, aa1: 0.0, coeff: 0.0, round: 1.0, smin: 0.0, sdiff: 0.0, idc: 1.0,
            lfo: LfoContext::default(),
            sr: Vec::new(),
            configured: false,
        }
    }
}

impl ACrusherFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self::default();
        walk_opts(args, &[], |k, v| {
            match k {
                "level_in" => { s.level_in = parse_f64(v)?; if s.level_in < 0.015625 || s.level_in > 64.0 { return Err(EINVAL); } }
                "level_out" => { s.level_out = parse_f64(v)?; if s.level_out < 0.015625 || s.level_out > 64.0 { return Err(EINVAL); } }
                "bits" => { s.bits = parse_f64(v)?; if s.bits < 1.0 || s.bits > 64.0 { return Err(EINVAL); } }
                "mix" => { s.mix = parse_f64(v)?; if s.mix < 0.0 || s.mix > 1.0 { return Err(EINVAL); } }
                "mode" => { s.mode = match v { "lin"=>0, "log"=>1, _ => { let n=parse_i64(v)?; if n==0||n==1 { n as i32 } else { return Err(EINVAL); } } }; }
                "dc" => { s.dc = parse_f64(v)?; if s.dc < 0.25 || s.dc > 4.0 { return Err(EINVAL); } }
                "aa" => { s.aa = parse_f64(v)?; if s.aa < 0.0 || s.aa > 1.0 { return Err(EINVAL); } }
                "samples" => { s.samples = parse_f64(v)?; if s.samples < 1.0 || s.samples > 250.0 { return Err(EINVAL); } }
                "lfo" => { s.is_lfo = parse_bool(v)?; }
                "lforange" => { s.lforange = parse_f64(v)?; if s.lforange < 1.0 || s.lforange > 250.0 { return Err(EINVAL); } }
                "lforate" => { s.lforate = parse_f64(v)?; if s.lforate < 0.01 || s.lforate > 200.0 { return Err(EINVAL); } }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    fn ensure_config(&mut self, sample_rate: i32, channels: usize) {
        if self.configured { return; }
        self.idc = 1.0 / self.dc;
        self.coeff = 2.0f64.powf(self.bits) - 1.0;
        self.sqr = (self.coeff / 2.0).sqrt();
        self.aa1 = (1.0 - self.aa) / 2.0;
        self.round = self.samples.round();
        let rad = self.lforange / 2.0;
        self.smin = (self.samples - rad).max(1.0);
        let sunder = self.samples - rad - self.smin;
        let mut smax = (self.samples + rad).min(250.0);
        let sover = self.samples + rad - smax;
        smax -= sunder;
        self.smin -= sover;
        self.sdiff = smax - self.smin;
        self.lfo.freq = self.lforate;
        self.lfo.pwidth = 1.0;
        self.lfo.srate = sample_rate;
        self.lfo.amount = 0.5;
        self.lfo.offset = 0.0;
        self.lfo.phase = 0.0;
        self.sr = vec![SrContext::default(); channels];
        self.configured = true;
    }

    fn samplereduction(&self, sr: &mut SrContext, input: f64) -> f64 {
        sr.samples += 1.0;
        if sr.samples >= self.round {
            sr.target += self.samples;
            sr.real += self.round;
            if sr.target + self.samples >= sr.real + 1.0 {
                sr.last = input;
                sr.target = 0.0;
                sr.real = 0.0;
            }
            sr.samples = 0.0;
        }
        sr.last
    }

    fn add_dc(&self, s: f64) -> f64 { if s > 0.0 { s * self.dc } else { s * self.idc } }
    fn remove_dc(&self, s: f64) -> f64 { if s > 0.0 { s * self.idc } else { s * self.dc } }

    fn factor(&self, y: f64, k: f64) -> f64 {
        0.5 * (((y - k).abs() - self.aa1) / self.aa * std::f64::consts::PI - std::f64::consts::FRAC_PI_2).sin() + 0.5
    }

    fn bitreduction(&self, input: f64) -> f64 {
        let mut k;
        // add dc
        let in_v = self.add_dc(input);
        match self.mode {
            0 => {
                // linear - C uses roundf(y) (float rounding)
                let y = in_v * self.coeff;
                k = (y as f32).round() as f64;
                if k - self.aa1 <= y && y <= k + self.aa1 {
                    k /= self.coeff;
                } else if y > k + self.aa1 {
                    k = k / self.coeff + ((k + 1.0) / self.coeff - k / self.coeff) * self.factor(y, k);
                } else {
                    k = k / self.coeff - (k / self.coeff - (k - 1.0) / self.coeff) * self.factor(y, k);
                }
            }
            1 => {
                // logarithmic
                let y = self.sqr * in_v.abs().ln() + self.sqr * self.sqr;
                k = (y as f32).round() as f64;
                if in_v == 0.0 {
                    k = 0.0;
                } else if k - self.aa1 <= y && y <= k + self.aa1 {
                    k = in_v.signum() * (k / self.sqr - self.sqr).exp();
                } else if y > k + self.aa1 {
                    let x = (k / self.sqr - self.sqr).exp();
                    k = in_v.signum() * (x + (((k + 1.0) / self.sqr - self.sqr).exp() - x) * self.factor(y, k));
                } else {
                    let x = (k / self.sqr - self.sqr).exp();
                    k = in_v.signum() * (x - (x - ((k - 1.0) / self.sqr - self.sqr).exp()) * self.factor(y, k));
                }
            }
            _ => { k = in_v; }
        }
        // mix
        k += (in_v - k) * self.mix;
        // remove dc
        self.remove_dc(k)
    }
}

impl FilterInstance for ACrusherFilter {
    fn name(&self) -> &str { "acrusher" }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if f.format != AV_SAMPLE_FMT_DBL { return Err(EINVAL); }
        let channels = channels_of(&f, link);
        if channels == 0 { return Err(EINVAL); }
        self.ensure_config(f.sample_rate.max(1), channels);
        let ns = f.nb_samples.max(0) as usize;
        let src = snapshot_plane(&f, 0);
        let mut dst = vec![0u8; ns * channels * 8];
        let level_in = self.level_in;
        let level_out = self.level_out;
        let mix = self.mix;
        // We need to mutate sr and lfo and possibly samples/round when lfo active.
        // Clone local state to avoid borrow issues.
        let mut sr = self.sr.clone();
        let mut lfo = self.lfo;
        let mut samples = self.samples;
        let mut round_v = self.round;
        for n in 0..ns {
            if self.is_lfo {
                samples = self.smin + self.sdiff * (lfo2_get(&lfo) + 0.5);
                round_v = samples.round();
            }
            // Temporarily update self fields used by samplereduction/bitreduction that depend on lfo
            let old_samples = self.samples;
            let old_round = self.round;
            self.samples = samples;
            self.round = round_v;
            for c in 0..channels {
                let s_in = read_f64(&src, n * channels + c);
                let mut sample = s_in * level_in;
                sample = mix * self.samplereduction(&mut sr[c], sample) + s_in * (1.0 - mix) * level_in;
                let outv = self.bitreduction(sample) * level_out;
                write_f64(&mut dst, n * channels + c, outv);
            }
            self.samples = old_samples;
            self.round = old_round;
            if self.is_lfo {
                lfo2_advance(&mut lfo, 1);
            }
        }
        // persist state
        self.sr = sr;
        self.lfo = lfo;
        self.samples = samples;
        self.round = round_v;
        let mut out = AVFrame::new();
        out.format = f.format;
        out.channels = channels as i32;
        out.channel_layout = f.channel_layout;
        out.ch_layout = f.ch_layout.clone();
        out.sample_rate = f.sample_rate;
        out.time_base = f.time_base;
        out.nb_samples = f.nb_samples;
        out.pts = f.pts;
        out.linesize[0] = dst.len() as i32;
        out.buf[0] = Some(AVBuffer::from_bytes(&dst));
        Ok(out)
    }
}
