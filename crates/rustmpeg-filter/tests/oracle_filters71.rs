//! Oracle differential for filters71 (dcshift, extrastereo, apulsator, acrusher).
//!
//! Generated with system ffmpeg 9.1 (Gyan full build) with -cpuflags 0 -filter_threads 1.
//! Input: aevalsrc 44100Hz 0.1s stereo (4410 samples), sin/cos mix.
//! Outputs: raw packed samples after each filter (s32le for dcshift, f32le for extrastereo, f64le for apulsator/acrusher).

#![allow(clippy::many_single_char_names, clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use rustmpeg_filter::filters71::{ACrusherFilter, APulsatorFilter, DcShiftFilter, ExtraStereoFilter};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c { b'0'..=b'9' => c - b'0', b'a'..=b'f' => c - b'a' + 10, b'A'..=b'F' => c - b'A' + 10, _ => continue };
        match hi { None => hi = Some(v), Some(h) => { out.push(h << 4 | v); hi = None; } }
    }
    out
}

fn assert_bytes_eq(name: &str, got: &[u8], want: &[u8]) {
    if got == want { return; }
    if got.len() != want.len() { panic!("{name}: length {} != {}", got.len(), want.len()); }
    let ndiff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!("{name}: {ndiff} bytes differ; first at byte {i}: got {:?} want {:?}", &got[lo..hi], &want[lo..hi]);
}

macro_rules! fixture {
    ($name:ident, $file:literal) => { fn $name() -> Vec<u8> { unhex(include_str!(concat!("fixtures/", $file))) } };
}

fixture!(in_s32_stereo, "f71_in_s32_stereo.hex");
fixture!(in_flt_stereo, "f71_in_flt_stereo.hex");
fixture!(in_dbl_stereo, "f71_in_dbl_stereo.hex");
fixture!(dcshift_01, "f71_dcshift_01.hex");
fixture!(dcshift_lim, "f71_dcshift_lim.hex");
fixture!(extrastereo_def, "f71_extrastereo_def.hex");
fixture!(extrastereo_m15, "f71_extrastereo_m15.hex");
fixture!(apulsator_def, "f71_apulsator_def.hex");
fixture!(apulsator_tri, "f71_apulsator_tri.hex");
fixture!(acrusher_def, "f71_acrusher_def.hex");
fixture!(acrusher_logdef, "f71_acrusher_logdef.hex");

const SR: i32 = 44100;
const FRAME_NS: usize = 1024;
const STEREO: u64 = 3;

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
    f.ch_layout = rustmpeg_util::AVChannelLayout { order: rustmpeg_util::AV_CHANNEL_ORDER_NATIVE, nb_channels: ch as i32, mask: layout, map: Vec::new() };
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
    raw.chunks(frame_bytes).enumerate().map(|(i, chunk)| {
        let n = chunk.len() / (ch * bps);
        frame_from_packed(chunk, fmt, ch, n, (i * ns) as i64, layout)
    }).collect()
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
                if src + bps <= plane.len() && dst + bps <= out.len() { out[dst..dst + bps].copy_from_slice(&plane[src..src + bps]); }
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
fn oracle_dcshift_01() {
    let got = run_filter(DcShiftFilter::parse("shift=0.1:limitergain=0").unwrap(), &in_s32_stereo(), AV_SAMPLE_FMT_S32P, 2, STEREO);
    assert_bytes_eq("dcshift_01", &got, &dcshift_01());
}

#[test]
fn oracle_dcshift_limiter() {
    let got = run_filter(DcShiftFilter::parse("shift=-0.2:limitergain=0.5").unwrap(), &in_s32_stereo(), AV_SAMPLE_FMT_S32P, 2, STEREO);
    assert_bytes_eq("dcshift_lim", &got, &dcshift_lim());
}

#[test]
fn oracle_extrastereo_default() {
    let got = run_filter(ExtraStereoFilter::parse("").unwrap(), &in_flt_stereo(), AV_SAMPLE_FMT_FLT, 2, STEREO);
    assert_bytes_eq("extrastereo_def", &got, &extrastereo_def());
}

#[test]
fn oracle_extrastereo_m15_noclip() {
    let got = run_filter(ExtraStereoFilter::parse("m=-1.5:c=0").unwrap(), &in_flt_stereo(), AV_SAMPLE_FMT_FLT, 2, STEREO);
    assert_bytes_eq("extrastereo_m15", &got, &extrastereo_m15());
}

#[test]
fn oracle_apulsator_default() {
    let got = run_filter(APulsatorFilter::parse("").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBL, 2, STEREO);
    assert_bytes_eq("apulsator_def", &got, &apulsator_def());
}

#[test]
fn oracle_apulsator_triangle() {
    let got = run_filter(APulsatorFilter::parse("mode=triangle:hz=5:amount=0.7:offset_l=0.2:offset_r=0.8:width=1.2").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBL, 2, STEREO);
    assert_bytes_eq("apulsator_tri", &got, &apulsator_tri());
}

#[test]
fn oracle_acrusher_default() {
    let got = run_filter(ACrusherFilter::parse("").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBL, 2, STEREO);
    assert_bytes_eq("acrusher_def", &got, &acrusher_def());
}

#[test]
fn oracle_acrusher_log_default() {
    let got = run_filter(ACrusherFilter::parse("mode=log").unwrap(), &in_dbl_stereo(), AV_SAMPLE_FMT_DBL, 2, STEREO);
    assert_bytes_eq("acrusher_logdef", &got, &acrusher_logdef());
}
