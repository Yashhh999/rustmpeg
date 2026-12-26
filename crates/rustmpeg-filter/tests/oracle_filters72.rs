//! Oracle differential for filters72 (acompressor).
//!
//! Generated with system ffmpeg 9.1 (Gyan full build) with -cpuflags 0 -filter_threads 1.
//! Input: aevalsrc 44100Hz 0.1s stereo (4410 samples), sin/cos mix.
//! Outputs: raw packed f64le after each acompressor setting.

#![allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use rustmpeg_filter::filters72::ACompressorFilter;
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
            Some(h) => {
                out.push(h << 4 | v);
                hi = None;
            }
        }
    }
    out
}

fn assert_bytes_eq(name: &str, got: &[u8], want: &[u8]) {
    if got == want {
        return;
    }
    if got.len() != want.len() {
        panic!("{name}: length {} != {}", got.len(), want.len());
    }
    let ndiff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!(
        "{name}: {ndiff} bytes differ; first at byte {i}: got {:?} want {:?}",
        &got[lo..hi],
        &want[lo..hi]
    );
}

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

fixture!(in_dbl_stereo, "f72_in_dbl_stereo.hex");
fixture!(acomp_def, "f72_acomp_def.hex");
fixture!(acomp_hard, "f72_acomp_hard.hex");
fixture!(acomp_up, "f72_acomp_up.hex");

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
    let buf = raw[..ns * ch * bps].to_vec();
    f.linesize[0] = buf.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&buf));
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
    let plane = f.plane(0);
    let n = out.len().min(plane.len());
    out[..n].copy_from_slice(&plane[..n]);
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
fn oracle_acompressor_default() {
    let got = run_filter(
        ACompressorFilter::parse("").unwrap(),
        &in_dbl_stereo(),
        AV_SAMPLE_FMT_DBL,
        2,
        STEREO,
    );
    assert_bytes_eq("acompressor_def", &got, &acomp_def());
}

#[test]
fn oracle_acompressor_hard() {
    let got = run_filter(
        ACompressorFilter::parse(
            "threshold=0.1:ratio=4:attack=5:release=100:makeup=2:knee=2:link=maximum:detection=peak:mix=0.8",
        )
        .unwrap(),
        &in_dbl_stereo(),
        AV_SAMPLE_FMT_DBL,
        2,
        STEREO,
    );
    assert_bytes_eq("acompressor_hard", &got, &acomp_hard());
}

#[test]
fn oracle_acompressor_upward() {
    let got = run_filter(
        ACompressorFilter::parse(
            "mode=upward:threshold=0.2:ratio=3:attack=10:release=200:level_in=1.5:makeup=1.2",
        )
        .unwrap(),
        &in_dbl_stereo(),
        AV_SAMPLE_FMT_DBL,
        2,
        STEREO,
    );
    assert_bytes_eq("acompressor_upward", &got, &acomp_up());
}
