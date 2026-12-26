//! Oracle differential for filters70 (asoftclip, af_asoftclip.c).
//!
//! Generated with system ffmpeg 9.1 (Gyan full build) with -cpuflags 0 -filter_threads 1.
//! Input: aevalsrc 44100Hz 0.1s (4410 samples), aformat=sample_fmts=dbl/flt.
//! Outputs: raw packed f64le/f32le after asoftclip (oversample=1 default).
//! Note: oversample>1 is not oracle-tested because C uses uninitialized lowpass
//! history buffers (ff_get_audio_buffer not zeroed); this port zero-initializes.

#![allow(clippy::many_single_char_names, clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use rustmpeg_filter::filters70::ASoftClipFilter;
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(v),
            Some(h) => { out.push(h << 4 | v); hi = None; }
        }
    }
    out
}

fn assert_bytes_eq(name: &str, got: &[u8], want: &[u8]) {
    if got == want { return; }
    if got.len() != want.len() {
        panic!("{name}: length {} != {}", got.len(), want.len());
    }
    let ndiff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!("{name}: {ndiff} bytes differ; first at byte {i}: got {:?} want {:?}", &got[lo..hi], &want[lo..hi]);
}

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> { unhex(include_str!(concat!("fixtures/", $file))) }
    };
}

fixture!(in_dbl_stereo, "f70_in_dbl_stereo.hex");
fixture!(in_dbl_mono, "f70_in_dbl_mono.hex");
fixture!(in_flt_mono, "f70_in_flt_mono.hex");
fixture!(tanh_default_dbl_stereo, "f70_tanh_default_dbl_stereo.hex");
fixture!(hard_dbl_stereo, "f70_hard_dbl_stereo.hex");
fixture!(atan_p2_dbl_stereo, "f70_atan_p2_dbl_stereo.hex");
fixture!(cubic_th05_o08_dbl_stereo, "f70_cubic_th05_o08_dbl_stereo.hex");
fixture!(exp_dbl_stereo, "f70_exp_dbl_stereo.hex");
fixture!(alg_p15_dbl_stereo, "f70_alg_p15_dbl_stereo.hex");
fixture!(quintic_dbl_stereo, "f70_quintic_dbl_stereo.hex");
fixture!(sin_dbl_stereo, "f70_sin_dbl_stereo.hex");
fixture!(tanh_th03_o2_dbl_stereo, "f70_tanh_th03_o2_dbl_stereo.hex");
fixture!(tanh_flt_mono, "f70_tanh_flt_mono.hex");

const SR: i32 = 44100;
const FRAME_NS: usize = 1024;
const STEREO: u64 = 3;
const MONO: u64 = 4;

fn audio_link(fmt: i32, ch: usize, layout: u64, rate: i32) -> Link {
    let mut l = Link::new(MEDIA_AUDIO);
    l.format = fmt;
    l.channels = ch as i32;
    l.sample_rate = rate;
    l.channel_layout = layout;
    l.time_base = AVRational::new(1, rate);
    l
}

fn frame_from_packed(raw: &[u8], fmt: i32, ch: usize, ns: usize, pts: i64, layout: u64) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = ch as i32;
    f.channel_layout = layout;
    f.ch_layout = rustmpeg_util::AVChannelLayout {
        order: rustmpeg_util::AV_CHANNEL_ORDER_NATIVE,
        nb_channels: ch as i32,
        mask: layout,
        map: Vec::new(),
    };
    f.sample_rate = SR;
    f.time_base = AVRational::new(1, SR);
    f.nb_samples = ns as i32;
    f.pts = pts;
    if av_sample_fmt_is_planar(fmt) {
        for c in 0..ch {
            let mut buf = vec![0u8; ns * bps];
            for i in 0..ns {
                let so = (i * ch + c) * bps;
                if so + bps <= raw.len() { buf[i * bps..(i + 1) * bps].copy_from_slice(&raw[so..so + bps]); }
            }
            f.linesize[c] = buf.len() as i32;
            f.buf[c] = Some(AVBuffer::from_bytes(&buf));
        }
    } else {
        let buf = raw[..ns * ch * bps].to_vec();
        f.linesize[0] = buf.len() as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&buf));
    }
    f
}

fn split_frames(raw: &[u8], fmt: i32, ch: usize, ns: usize, layout: u64) -> Vec<AVFrame> {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let frame_bytes = ns * ch * bps;
    raw.chunks(frame_bytes)
        .enumerate()
        .map(|(i, chunk)| {
            let n = chunk.len() / (ch * bps);
            frame_from_packed(chunk, fmt, ch, n, (i * ns) as i64, layout)
        })
        .collect()
}

fn audio_frame_to_packed(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let ch = f.channels.max(1) as usize;
    let ns = f.nb_samples.max(0) as usize;
    let mut out = vec![0u8; ns * ch * bps];
    if av_sample_fmt_is_planar(fmt) {
        for c in 0..ch {
            let plane = f.plane(c);
            for i in 0..ns {
                let src = i * bps;
                let dst = (i * ch + c) * bps;
                if src + bps <= plane.len() && dst + bps <= out.len() {
                    out[dst..dst + bps].copy_from_slice(&plane[src..src + bps]);
                }
            }
        }
    } else {
        let plane = f.plane(0);
        let n = out.len().min(plane.len());
        out[..n].copy_from_slice(&plane[..n]);
    }
    out
}

fn run_filter(mut filt: Box<dyn FilterInstance>, raw: &[u8], fmt: i32, ch: usize, layout: u64) -> Vec<u8> {
    let mut link = audio_link(fmt, ch, layout, SR);
    filt.configure(&link).unwrap();
    link.format = fmt;
    let frames = split_frames(raw, fmt, ch, FRAME_NS, layout);
    let mut out = Vec::new();
    for fr in frames {
        let got = filt.filter_frame(&link, fr).unwrap();
        out.extend_from_slice(&audio_frame_to_packed(&got));
    }
    out
}

#[test]
fn oracle_asoftclip_tanh_default_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("tanh_default_dbl_stereo", &got, &tanh_default_dbl_stereo());
}

#[test]
fn oracle_asoftclip_hard_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("type=hard").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("hard_dbl_stereo", &got, &hard_dbl_stereo());
}

#[test]
fn oracle_asoftclip_atan_p2_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("type=atan:param=2").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("atan_p2_dbl_stereo", &got, &atan_p2_dbl_stereo());
}

#[test]
fn oracle_asoftclip_cubic_th05_o08_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("type=cubic:threshold=0.5:output=0.8").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("cubic_th05_o08_dbl_stereo", &got, &cubic_th05_o08_dbl_stereo());
}

#[test]
fn oracle_asoftclip_exp_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("type=exp").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("exp_dbl_stereo", &got, &exp_dbl_stereo());
}

#[test]
fn oracle_asoftclip_alg_p15_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("type=alg:param=1.5").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("alg_p15_dbl_stereo", &got, &alg_p15_dbl_stereo());
}

#[test]
fn oracle_asoftclip_quintic_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("type=quintic").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("quintic_dbl_stereo", &got, &quintic_dbl_stereo());
}

#[test]
fn oracle_asoftclip_sin_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("type=sin").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("sin_dbl_stereo", &got, &sin_dbl_stereo());
}

#[test]
fn oracle_asoftclip_tanh_th03_o2_dbl_stereo() {
    let got = run_filter(ASoftClipFilter::parse("type=tanh:threshold=0.3:output=2").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("tanh_th03_o2_dbl_stereo", &got, &tanh_th03_o2_dbl_stereo());
}

#[test]
fn oracle_asoftclip_tanh_flt_mono() {
    let got = run_filter(ASoftClipFilter::parse("type=tanh").unwrap(), &in_flt_mono(), AV_SAMPLE_FMT_FLTP, 1, MONO);
    assert_bytes_eq("tanh_flt_mono", &got, &tanh_flt_mono());
}
