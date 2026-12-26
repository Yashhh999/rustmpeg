//! Oracle differential for filters69 (adecorrelate, af_adecorrelate.c).
//!
//! Generated with system ffmpeg 9.1 (Gyan full build) with -cpuflags 0 -filter_threads 1.
//! Input: aevalsrc stereo/mono 44100Hz 0.1s (4410 samples), aformat=sample_fmts=dbl.
//! Outputs: raw packed f64le after adecorrelate with explicit seed.

#![allow(clippy::many_single_char_names, clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use rustmpeg_filter::filters69::ADecorrelateFilter;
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

fixture!(in_dbl_stereo, "f69_in_dbl_stereo.hex");
fixture!(in_dbl_mono, "f69_in_dbl_mono.hex");
fixture!(adec_seed1_default, "f69_adec_seed1_default.hex");
fixture!(adec_seed1_stages1, "f69_adec_seed1_stages1.hex");
fixture!(adec_seed42_stages3, "f69_adec_seed42_stages3.hex");
fixture!(adec_seed0_stages6, "f69_adec_seed0_stages6.hex");
fixture!(adec_seed1_stages16, "f69_adec_seed1_stages16.hex");
fixture!(adec_mono_s4_seed7, "f69_adec_mono_s4_seed7.hex");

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
                buf[i * bps..(i + 1) * bps].copy_from_slice(&raw[so..so + bps]);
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
    // update link format like graph would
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
fn oracle_adec_seed1_default() {
    let got = run_filter(ADecorrelateFilter::parse("seed=1").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("adec_seed1_default", &got, &adec_seed1_default());
}

#[test]
fn oracle_adec_seed1_stages1() {
    let got = run_filter(ADecorrelateFilter::parse("stages=1:seed=1").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("adec_seed1_stages1", &got, &adec_seed1_stages1());
}

#[test]
fn oracle_adec_seed42_stages3() {
    let got = run_filter(ADecorrelateFilter::parse("stages=3:seed=42").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("adec_seed42_stages3", &got, &adec_seed42_stages3());
}

#[test]
fn oracle_adec_seed0_stages6() {
    let got = run_filter(ADecorrelateFilter::parse("seed=0").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("adec_seed0_stages6", &got, &adec_seed0_stages6());
}

#[test]
fn oracle_adec_seed1_stages16() {
    let got = run_filter(ADecorrelateFilter::parse("stages=16:seed=1").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBLP, 2, STEREO);
    assert_bytes_eq("adec_seed1_stages16", &got, &adec_seed1_stages16());
}

#[test]
fn oracle_adec_mono_s4_seed7() {
    let got = run_filter(ADecorrelateFilter::parse("stages=4:seed=7").unwrap(), &in_dbl_mono(), AV_SAMPLE_FMT_DBLP, 1, MONO);
    assert_bytes_eq("adec_mono_s4_seed7", &got, &adec_mono_s4_seed7());
}
