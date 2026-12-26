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
//! Filter batch 72: `acompressor`.
//!
//! Clean-room port against FFmpeg `release/9.1`.
//!
//! # Selection / audit summary
//!
//! Audited the PENDING `libavfilter` entries in `.rustmpeg/PROGRESS.json`
//! (362 entries total, library=libavfilter). The vast majority are:
//! * STALE (already implemented in this crate): e.g. `af_aformat` (aformat),
//!   `af_anull` (anull), `af_adeclick`, `af_afwtdn`, `af_aiir`, `af_asupercut`,
//!   `af_dialoguenhance`, `avf_*` scopes, `asrc_sine/sinc`, etc.
//! * INFEASIBLE for this single-in/single-out deterministic byte-exact port:
//!   multi-in/out (`acrossover/amerge/amix/amultiply/anlms/arls/asdr/axcorrelate/
//!   channelsplit/headphone/join/sidechaincompress/afir`), external libs
//!   (`bs2b/ladspa/loudnorm/lv2/rubberband/sofalizer/whisper/asr/arnndn`),
//!   complex/FFT/neural (`afftdn/firequalizer/dynaudnorm/apsyclip/surround`),
//!   sources/sinks/hwaccel/arch-asm/templates/infra, and filters with
//!   uninitialized C heap delay-buffer state (`af_vibrato`, `af_flanger`,
//!   `af_chorus`, and the asupercut/asubcut/asuperpass/asuperstop family per
//!   earlier batch notes / task guidance).
//!
//! The only genuinely-missing, feasible SISO audio filter found was
//! `acompressor` (single-input variant defined in `af_sidechaincompress.c`;
//! the `sidechaincompress` multi-input filter in the same file is infeasible).
//!
//! Source:
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/af_sidechaincompress.c`
//! - `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/hermite.h`
//!
//! # Implemented
//!
//! * `acompressor` (`af_sidechaincompress.c`): audio compressor. Options:
//!   `level_in` (0.015625..64, default 1), `mode` (downward/upward, default downward),
//!   `threshold` (0.000976563..1, default 0.125), `ratio` (1..20, default 2),
//!   `attack` (0.01..2000, default 20), `release` (0.01..9000, default 250),
//!   `makeup` (1..64, default 1), `knee` (1..8, default 2.82843),
//!   `link` (average/maximum, default average), `detection` (peak/rms, default rms),
//!   `mix` (0..1, default 1). Format: packed `dbl` only, any channel count.
//!   State is zero-initialized (`lin_slope=0`) like C `av_mallocz` priv.
//!
//! # Limits / oracle notes
//!
//! * Oracle tests pin `-cpuflags 0 -filter_threads 1` and compare raw packed
//!   f64le bytes produced by system ffmpeg 9.1.
//! * `sidechaincompress` (2-input) is NOT implemented.
//! * Timeline / slice threading / process_command are not modelled; processing
//!   is scalar and deterministic.
//! * Sample data is stored little-endian, like the rest of the crate.

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_DBL;
use rustmpeg_util::{AVBuffer, AVFrame};

const EINVAL: i32 = -22;

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 {
        f.channels as usize
    } else if link.channels > 0 {
        link.channels as usize
    } else {
        0
    }
}
fn read_f64(s: &[u8], i: usize) -> f64 {
    let o = i * 8;
    if o + 8 > s.len() {
        return 0.0;
    }
    f64::from_le_bytes(s[o..o + 8].try_into().unwrap())
}
fn write_f64(s: &mut [u8], i: usize, v: f64) {
    let o = i * 8;
    if o + 8 > s.len() {
        return;
    }
    s[o..o + 8].copy_from_slice(&v.to_le_bytes());
}
fn snapshot_plane(f: &AVFrame, p: usize) -> Vec<u8> {
    f.plane(p).to_vec()
}

fn parse_f64(s: &str) -> Result<f64, i32> {
    s.trim().parse::<f64>().map_err(|_| EINVAL)
}
fn parse_i64(s: &str) -> Result<i64, i32> {
    s.trim().parse::<i64>().map_err(|_| EINVAL)
}

fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    if args.is_empty() {
        return Ok(());
    }
    let mut pos = 0usize;
    for part in args.split(':') {
        if part.is_empty() {
            continue;
        }
        if let Some((k, v)) = part.split_once('=') {
            set(k.trim(), v.trim())?;
        } else {
            if pos >= positional.len() {
                return Err(EINVAL);
            }
            set(positional[pos], part.trim())?;
            pos += 1;
        }
    }
    Ok(())
}

// -------------------------------------------------------------------------
// hermite (hermite.h)
// -------------------------------------------------------------------------

fn hermite_interpolation(x: f64, x0: f64, x1: f64, p0: f64, p1: f64, m0: f64, m1: f64) -> f64 {
    let width = x1 - x0;
    let t = (x - x0) / width;
    let m0 = m0 * width;
    let m1 = m1 * width;
    let t2 = t * t;
    let t3 = t2 * t;
    let ct0 = p0;
    let ct1 = m0;
    let ct2 = -3.0 * p0 - 2.0 * m0 + 3.0 * p1 - m1;
    let ct3 = 2.0 * p0 + m0 - 2.0 * p1 + m1;
    ct3 * t3 + ct2 * t2 + ct1 * t + ct0
}

// -------------------------------------------------------------------------
// acompressor (af_sidechaincompress.c)
// -------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ACompressorFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    level_in: f64,
    mode: i32, // 0 downward, 1 upward
    threshold: f64,
    ratio: f64,
    attack: f64,
    release: f64,
    makeup: f64,
    knee: f64,
    link: i32,      // 0 average, 1 maximum
    detection: i32, // 0 peak, 1 rms
    mix: f64,
    // derived
    thres: f64,
    lin_knee_start: f64,
    lin_knee_stop: f64,
    adj_knee_start: f64,
    adj_knee_stop: f64,
    knee_start: f64,
    knee_stop: f64,
    compressed_knee_start: f64,
    compressed_knee_stop: f64,
    attack_coeff: f64,
    release_coeff: f64,
    // state
    lin_slope: f64,
    configured: bool,
}

impl Default for ACompressorFilter {
    fn default() -> Self {
        Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            level_in: 1.0,
            mode: 0,
            threshold: 0.125,
            ratio: 2.0,
            attack: 20.0,
            release: 250.0,
            makeup: 1.0,
            knee: 2.82843,
            link: 0,
            detection: 1,
            mix: 1.0,
            thres: 0.0,
            lin_knee_start: 0.0,
            lin_knee_stop: 0.0,
            adj_knee_start: 0.0,
            adj_knee_stop: 0.0,
            knee_start: 0.0,
            knee_stop: 0.0,
            compressed_knee_start: 0.0,
            compressed_knee_stop: 0.0,
            attack_coeff: 0.0,
            release_coeff: 0.0,
            lin_slope: 0.0,
            configured: false,
        }
    }
}

impl ACompressorFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self::default();
        walk_opts(args, &[], |k, v| {
            match k {
                "level_in" => {
                    s.level_in = parse_f64(v)?;
                    if !(0.015625..=64.0).contains(&s.level_in) {
                        return Err(EINVAL);
                    }
                }
                "mode" => {
                    s.mode = match v {
                        "downward" => 0,
                        "upward" => 1,
                        _ => {
                            let n = parse_i64(v)?;
                            if n == 0 || n == 1 {
                                n as i32
                            } else {
                                return Err(EINVAL);
                            }
                        }
                    };
                }
                "threshold" => {
                    s.threshold = parse_f64(v)?;
                    if !(0.000976563..=1.0).contains(&s.threshold) {
                        return Err(EINVAL);
                    }
                }
                "ratio" => {
                    s.ratio = parse_f64(v)?;
                    if !(1.0..=20.0).contains(&s.ratio) {
                        return Err(EINVAL);
                    }
                }
                "attack" => {
                    s.attack = parse_f64(v)?;
                    if !(0.01..=2000.0).contains(&s.attack) {
                        return Err(EINVAL);
                    }
                }
                "release" => {
                    s.release = parse_f64(v)?;
                    if !(0.01..=9000.0).contains(&s.release) {
                        return Err(EINVAL);
                    }
                }
                "makeup" => {
                    s.makeup = parse_f64(v)?;
                    if !(1.0..=64.0).contains(&s.makeup) {
                        return Err(EINVAL);
                    }
                }
                "knee" => {
                    s.knee = parse_f64(v)?;
                    if !(1.0..=8.0).contains(&s.knee) {
                        return Err(EINVAL);
                    }
                }
                "link" => {
                    s.link = match v {
                        "average" => 0,
                        "maximum" => 1,
                        _ => {
                            let n = parse_i64(v)?;
                            if n == 0 || n == 1 {
                                n as i32
                            } else {
                                return Err(EINVAL);
                            }
                        }
                    };
                }
                "detection" => {
                    s.detection = match v {
                        "peak" => 0,
                        "rms" => 1,
                        _ => {
                            let n = parse_i64(v)?;
                            if n == 0 || n == 1 {
                                n as i32
                            } else {
                                return Err(EINVAL);
                            }
                        }
                    };
                }
                "level_sc" => {
                    // accepted for option compat in the shared class, but acompressor has no sidechain input
                    let _v = parse_f64(v)?;
                }
                "mix" => {
                    s.mix = parse_f64(v)?;
                    if !(0.0..=1.0).contains(&s.mix) {
                        return Err(EINVAL);
                    }
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    fn ensure_config(&mut self, sample_rate: i32) {
        if self.configured {
            return;
        }
        self.thres = self.threshold.ln();
        self.lin_knee_start = self.threshold / self.knee.sqrt();
        self.lin_knee_stop = self.threshold * self.knee.sqrt();
        self.adj_knee_start = self.lin_knee_start * self.lin_knee_start;
        self.adj_knee_stop = self.lin_knee_stop * self.lin_knee_stop;
        self.knee_start = self.lin_knee_start.ln();
        self.knee_stop = self.lin_knee_stop.ln();
        self.compressed_knee_start = (self.knee_start - self.thres) / self.ratio + self.thres;
        self.compressed_knee_stop = (self.knee_stop - self.thres) / self.ratio + self.thres;
        let sr = f64::from(sample_rate.max(1));
        self.attack_coeff = 1.0f64.min(1.0 / (self.attack * sr / 4000.0));
        self.release_coeff = 1.0f64.min(1.0 / (self.release * sr / 4000.0));
        self.configured = true;
    }
}

const FAKE_INFINITY: f64 = 65536.0 * 65536.0;
fn is_fake_infinity(value: f64) -> bool {
    (value - FAKE_INFINITY).abs() < 1.0
}

fn output_gain(
    lin_slope: f64,
    ratio: f64,
    thres: f64,
    knee: f64,
    knee_start: f64,
    knee_stop: f64,
    compressed_knee_start: f64,
    compressed_knee_stop: f64,
    detection: i32,
    mode: i32,
) -> f64 {
    let mut slope = lin_slope.ln();
    let mut gain;
    let delta;
    if detection != 0 {
        slope *= 0.5;
    }
    if is_fake_infinity(ratio) {
        gain = thres;
        delta = 0.0;
    } else {
        gain = (slope - thres) / ratio + thres;
        delta = 1.0 / ratio;
    }
    if mode != 0 {
        if knee > 1.0 && slope > knee_start {
            gain = hermite_interpolation(
                slope,
                knee_stop,
                knee_start,
                knee_stop,
                compressed_knee_start,
                1.0,
                delta,
            );
        }
    } else if knee > 1.0 && slope < knee_stop {
        gain = hermite_interpolation(
            slope,
            knee_start,
            knee_stop,
            knee_start,
            compressed_knee_stop,
            1.0,
            delta,
        );
    }
    (gain - slope).exp()
}

impl FilterInstance for ACompressorFilter {
    fn name(&self) -> &str {
        "acompressor"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if f.format != AV_SAMPLE_FMT_DBL {
            return Err(EINVAL);
        }
        let channels = channels_of(&f, link);
        if channels == 0 {
            return Err(EINVAL);
        }
        self.ensure_config(f.sample_rate.max(1));
        let ns = f.nb_samples.max(0) as usize;
        let src = snapshot_plane(&f, 0);
        let mut dst = vec![0u8; ns * channels * 8];
        let makeup = self.makeup;
        let mix = self.mix;
        let level_in = self.level_in;
        let level_sc = self.level_in; // acompressor uses same input as sidechain
        let lin_knee_start = self.lin_knee_start;
        let lin_knee_stop = self.lin_knee_stop;
        let adj_knee_start = self.adj_knee_start;
        let adj_knee_stop = self.adj_knee_stop;

        for i in 0..ns {
            let mut abs_sample = (read_f64(&src, i * channels) * level_sc).abs();
            if self.link == 1 {
                for c in 1..channels {
                    abs_sample = (read_f64(&src, i * channels + c) * level_sc)
                        .abs()
                        .max(abs_sample);
                }
            } else {
                for c in 1..channels {
                    abs_sample += (read_f64(&src, i * channels + c) * level_sc).abs();
                }
                abs_sample /= channels as f64;
            }
            if self.detection != 0 {
                abs_sample *= abs_sample;
            }
            let coeff = if abs_sample > self.lin_slope {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.lin_slope += (abs_sample - self.lin_slope) * coeff;

            let detected = if self.mode != 0 {
                let detector = if self.detection != 0 {
                    adj_knee_stop
                } else {
                    lin_knee_stop
                };
                let _ = detector;
                self.lin_slope < detector
            } else {
                let detector = if self.detection != 0 {
                    adj_knee_start
                } else {
                    lin_knee_start
                };
                let _ = detector;
                self.lin_slope > detector
            };

            let mut gain = 1.0f64;
            if self.lin_slope > 0.0 && detected {
                gain = output_gain(
                    self.lin_slope,
                    self.ratio,
                    self.thres,
                    self.knee,
                    self.knee_start,
                    self.knee_stop,
                    self.compressed_knee_start,
                    self.compressed_knee_stop,
                    self.detection,
                    self.mode,
                );
            }
            for c in 0..channels {
                let s_in = read_f64(&src, i * channels + c);
                let outv = s_in * level_in * (gain * makeup * mix + (1.0 - mix));
                write_f64(&mut dst, i * channels + c, outv);
            }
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
