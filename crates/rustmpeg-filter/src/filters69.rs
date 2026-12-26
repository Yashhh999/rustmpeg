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
//! Filter batch 69: adecorrelate.
//!
//! Clean-room port of `libavfilter/af_adecorrelate.c`
//! (`CONFIG_ADECORRELATE_FILTER`) against FFmpeg `release/9.1`.

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_DBLP;
use rustmpeg_util::{av_lfg_get, av_lfg_init, AVBuffer, AVFrame, AVLFG};
use std::f64::consts::PI;

const EINVAL: i32 = -22;
const MAX_STAGES: usize = 16;
const FILTER_FC: f64 = 1100.0;
const RT60_LF: f64 = 0.1;
const RT60_HF: f64 = 0.008;
const M_LOG2_10: f64 = 3.32192809488736234787;

#[inline]
fn ff_exp10(x: f64) -> f64 {
    (M_LOG2_10 * x).exp2()
}

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 { f.channels as usize } else if link.channels > 0 { link.channels as usize } else { 0 }
}
fn read_f64(s: &[u8], i: usize) -> f64 {
    let off = i * 8;
    if off + 8 > s.len() { return 0.0; }
    f64::from_le_bytes(s[off..off + 8].try_into().unwrap())
}
fn write_f64(s: &mut [u8], i: usize, v: f64) {
    let off = i * 8;
    if off + 8 > s.len() { return; }
    s[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn snapshot_plane(f: &AVFrame, p: usize) -> Vec<u8> { f.plane(p).to_vec() }

fn parse_i64(s: &str) -> Result<i64, i32> { s.trim().parse::<i64>().map_err(|_| EINVAL) }
fn parse_i32(s: &str) -> Result<i32, i32> { s.trim().parse::<i32>().map_err(|_| EINVAL) }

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

#[derive(Clone, Default)]
struct APContext {
    len: usize,
    p: usize,
    mx: Vec<f64>,
    my: Vec<f64>,
    b0: f64,
    b1: f64,
    a0: f64,
    a1: f64,
}

fn ap_init(fs: i32, delay: f64) -> Result<APContext, i32> {
    let delay_samples = (delay * fs as f64).round() as i64;
    if delay_samples < 0 { return Err(EINVAL); }
    let delay_samples = delay_samples as i32;
    let gain_lf = -60.0 / (RT60_LF * fs as f64) * (delay_samples as f64);
    let gain_hf = -60.0 / (RT60_HF * fs as f64) * (delay_samples as f64);
    let w0 = 2.0 * PI * FILTER_FC / (fs as f64);
    let t = (w0 / 2.0).tan();
    let g_hf = ff_exp10(gain_hf / 20.0);
    let gd = ff_exp10((gain_lf - gain_hf) / 20.0);
    let sgd = gd.sqrt();
    let a0 = t + sgd;
    let a1 = (t - sgd) / a0;
    let b0 = (gd * t - sgd) / a0 * g_hf;
    let b1 = (gd * t + sgd) / a0 * g_hf;
    Ok(APContext {
        len: (delay_samples + 1) as usize,
        p: 0,
        mx: vec![0.0; (delay_samples + 1) as usize],
        my: vec![0.0; (delay_samples + 1) as usize],
        b0, b1, a0: 1.0, a1,
    })
}

#[inline]
fn ap_run(ap: &mut APContext, x: f64) -> f64 {
    let i0 = if ap.p < 1 { ap.len } else { ap.p } - 1;
    let i_n1 = ap.p;
    let i_n2 = if ap.p + 1 >= ap.len { 0 } else { ap.p + 1 };
    let r = ap.b1 * x + ap.b0 * ap.mx[i0] + ap.a1 * ap.mx[i_n2] + ap.a0 * ap.mx[i_n1]
        - ap.a1 * ap.my[i0] - ap.b0 * ap.my[i_n2] - ap.b1 * ap.my[i_n1];
    ap.mx[ap.p] = x;
    ap.my[ap.p] = r;
    ap.p = if ap.p + 1 >= ap.len { 0 } else { ap.p + 1 };
    r
}

pub struct ADecorrelateFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub stages: i32,
    pub seed: i64,
    nb_channels: usize,
    sample_rate: i32,
    ap: Vec<Vec<APContext>>, // [channel][stage]
    configured: bool,
}

impl ADecorrelateFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBLP])],
            out_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBLP])],
            stages: 6,
            seed: -1,
            nb_channels: 0,
            sample_rate: 0,
            ap: Vec::new(),
            configured: false,
        };
        walk_opts(args, &["stages", "seed"], |key, val| {
            match key {
                "stages" => {
                    let v = parse_i32(val)?;
                    if v < 1 || v as usize > MAX_STAGES { return Err(EINVAL); }
                    f.stages = v;
                }
                "seed" => {
                    let v = parse_i64(val)?;
                    if v < -1 || v > u32::MAX as i64 { return Err(EINVAL); }
                    f.seed = v;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }
}

impl FilterInstance for ADecorrelateFilter {
    fn name(&self) -> &str { "adecorrelate" }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if self.configured { return Ok(()); }
        if in_link.media_type != MEDIA_AUDIO || in_link.sample_rate <= 0 { return Err(EINVAL); }
        let seed = if self.seed == -1 {
            // C uses av_get_random_seed(); oracle must pin explicit seed.
            0u32
        } else { self.seed as u32 };
        let mut lfg = AVLFG { index: 0, state: [0u32; 64] };
        av_lfg_init(&mut lfg, seed);
        let nb_channels = in_link.channels.max(1) as usize;
        self.nb_channels = nb_channels;
        self.sample_rate = in_link.sample_rate;
        self.ap = Vec::with_capacity(nb_channels);
        for _ch in 0..nb_channels {
            let mut stages = Vec::with_capacity(self.stages as usize);
            for _j in 0..self.stages {
                let r = av_lfg_get(&mut lfg) as f64;
                let delay = r / 0xffffffffu32 as f64 * 2.2917e-3 + 0.83333e-3;
                stages.push(ap_init(in_link.sample_rate, delay)?);
            }
            self.ap.push(stages);
        }
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_DBLP { return Err(EINVAL); }
        let channels = channels_of(&frame, link);
        if channels == 0 || channels != self.nb_channels { return Err(EINVAL); }
        let ns = frame.nb_samples.max(0) as usize;
        // snapshot per-plane
        let mut src_planes: Vec<Vec<u8>> = Vec::with_capacity(channels);
        for ch in 0..channels { src_planes.push(snapshot_plane(&frame, ch)); }
        // allocate output (planar dblp)
        let mut out = AVFrame::new();
        out.format = frame.format;
        out.nb_samples = frame.nb_samples;
        out.channels = channels as i32;
        out.channel_layout = frame.channel_layout;
        out.ch_layout = frame.ch_layout.clone();
        out.sample_rate = frame.sample_rate;
        out.pts = frame.pts;
        out.pkt_dts = frame.pkt_dts;
        out.pkt_duration = frame.pkt_duration;
        out.duration = frame.duration;
        out.time_base = if frame.time_base.den != 0 { frame.time_base } else { link.time_base };
        out.flags = frame.flags;
        for ch in 0..channels {
            let buf = vec![0u8; ns * 8];
            if ch < 8 {
                out.linesize[ch] = buf.len() as i32;
                out.buf[ch] = Some(AVBuffer::from_bytes(&buf));
            } else {
                out.extended_buf.push(AVBuffer::from_bytes(&buf));
                out.extended_data_offset.push(0);
            }
        }
        let stages = self.stages as usize;
        for ch in 0..channels {
            // need mutable access to out plane
            let dst: &mut [u8] = out.plane_mut(ch);
            let src = &src_planes[ch];
            for n in 0..ns {
                let mut v = read_f64(src, n);
                for si in 0..stages {
                    v = ap_run(&mut self.ap[ch][si], v);
                }
                write_f64(dst, n, v);
            }
        }
        Ok(out)
    }
}
