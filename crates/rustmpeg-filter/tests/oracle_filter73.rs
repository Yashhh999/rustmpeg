//! Oracle differential for filters73 (chorus, flanger).
//!
//! Generated with system ffmpeg 9.1 (Gyan full build) with -cpuflags 0
//! -filter_threads 1. Input: aevalsrc 44100Hz 0.2s stereo (8820 samples),
//! multi-partial sin/cos mix. Outputs: raw packed little-endian bytes after
//! each filter setting (chorus adds its EOF fade-out tail).

#![allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::excessive_precision
)]

use rustmpeg_filter::filters73::{ChorusFilter, FlangerFilter};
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

fixture!(in_flt, "f73_in_flt.hex");
fixture!(in_dbl, "f73_in_dbl.hex");
fixture!(chorus_def, "f73_chorus_def.hex");
fixture!(chorus_one, "f73_chorus_one.hex");
fixture!(chorus_three, "f73_chorus_three.hex");
fixture!(flanger_def, "f73_flanger_def.hex");
fixture!(flanger_full, "f73_flanger_full.hex");
fixture!(flanger_sin, "f73_flanger_sin.hex");

const SR: i32 = 44100;
const CH: usize = 2;
const LAYOUT_STEREO: u64 = 3;
const FRAME_NS: usize = 500;

fn audio_link(fmt: i32) -> Link {
    let mut l = Link::new(MEDIA_AUDIO);
    l.format = fmt;
    l.channels = CH as i32;
    l.sample_rate = SR;
    l.channel_layout = LAYOUT_STEREO;
    l.time_base = AVRational::new(1, SR);
    l
}

/// Build a frame of `fmt` from packed (interleaved) little-endian samples,
/// de-interleaving when the target format is planar.
fn frame_from_packed(raw: &[u8], fmt: i32, ns: usize) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    assert!(raw.len() >= ns * CH * bps, "short raw input");
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = CH as i32;
    f.channel_layout = LAYOUT_STEREO;
    f.sample_rate = SR;
    f.time_base = AVRational::new(1, SR);
    f.nb_samples = ns as i32;
    if av_sample_fmt_is_planar(fmt) {
        for ch in 0..CH {
            let mut buf = vec![0u8; ns * bps];
            for i in 0..ns {
                let so = (i * CH + ch) * bps;
                buf[i * bps..(i + 1) * bps].copy_from_slice(&raw[so..so + bps]);
            }
            f.linesize[ch] = buf.len() as i32;
            f.buf[ch] = Some(AVBuffer::from_bytes(&buf));
        }
    } else {
        let buf = raw[..ns * CH * bps].to_vec();
        f.linesize[0] = buf.len() as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&buf));
    }
    f
}

/// Serialize a frame back to packed (interleaved) little-endian samples.
fn frame_to_packed(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let ns = f.nb_samples.max(0) as usize;
    if av_sample_fmt_is_planar(fmt) {
        let mut out = vec![0u8; ns * CH * bps];
        for ch in 0..CH {
            let p = f.plane(ch);
            for i in 0..ns {
                let dof = (i * CH + ch) * bps;
                out[dof..dof + bps].copy_from_slice(&p[i * bps..(i + 1) * bps]);
            }
        }
        out
    } else {
        f.plane(0)[..ns * CH * bps].to_vec()
    }
}

/// Split a packed raw stream into frames of `ns` samples (last frame short).
fn split_frames(raw: &[u8], fmt: i32, ns: usize) -> Vec<AVFrame> {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let frame_bytes = ns * CH * bps;
    raw.chunks(frame_bytes)
        .enumerate()
        .map(|(i, chunk)| {
            let n = chunk.len() / (CH * bps);
            let mut f = frame_from_packed(chunk, fmt, n);
            f.pts = (i * ns) as i64;
            f
        })
        .collect()
}

fn empty_frame(fmt: i32, pts: i64) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = CH as i32;
    f.channel_layout = LAYOUT_STEREO;
    f.sample_rate = SR;
    f.time_base = AVRational::new(1, SR);
    f.nb_samples = 0;
    f.pts = pts;
    f
}

/// Push a whole stream through a [`FilterInstance`], then drain with an empty
/// frame (chorus emits its EOF fade-out tail there), concatenating the output.
fn run_filter(f: &mut dyn FilterInstance, link: &Link, frames: Vec<AVFrame>) -> Vec<u8> {
    f.configure(link).unwrap();
    let mut out = Vec::new();
    let mut pts = 0i64;
    for fr in frames {
        let o = f.filter_frame(link, fr).unwrap();
        pts += o.nb_samples as i64;
        out.extend(frame_to_packed(&o));
    }
    let o = f.filter_frame(link, empty_frame(link.format, pts)).unwrap();
    out.extend(frame_to_packed(&o));
    out
}

// ================================================================ chorus

#[test]
fn oracle_chorus_default() {
    let link = audio_link(AV_SAMPLE_FMT_FLTP);
    let mut f = ChorusFilter::parse(
        "in_gain=0.5:out_gain=0.5:delays=10|10:decays=0.5|0.5:speeds=0.5|0.5:depths=0.5|0.5",
    )
    .unwrap();
    let got = run_filter(&mut *f, &link, split_frames(&in_flt(), AV_SAMPLE_FMT_FLTP, FRAME_NS));
    assert_bytes_eq("chorus_def", &got, &chorus_def());
}

#[test]
fn oracle_chorus_one_voice() {
    let link = audio_link(AV_SAMPLE_FMT_FLTP);
    let mut f = ChorusFilter::parse(
        "in_gain=0.6:out_gain=0.4:delays=20:decays=0.3:speeds=0.3:depths=2",
    )
    .unwrap();
    let got = run_filter(&mut *f, &link, split_frames(&in_flt(), AV_SAMPLE_FMT_FLTP, FRAME_NS));
    assert_bytes_eq("chorus_one", &got, &chorus_one());
}

#[test]
fn oracle_chorus_three_voices() {
    let link = audio_link(AV_SAMPLE_FMT_FLTP);
    let mut f = ChorusFilter::parse(
        "in_gain=0.3:out_gain=0.7:delays=5|15|25:decays=0.2|0.4|0.6:speeds=0.1|0.5|0.9:depths=1|3|5",
    )
    .unwrap();
    let got = run_filter(&mut *f, &link, split_frames(&in_flt(), AV_SAMPLE_FMT_FLTP, FRAME_NS));
    assert_bytes_eq("chorus_three", &got, &chorus_three());
}

#[test]
fn chorus_positional_and_validation() {
    let f = ChorusFilter::parse("delays=10:decays=0.5:speeds=0.5:depths=0.5").unwrap();
    assert_eq!(f.num_chorus, 1);
    assert_eq!(f.in_gain, 0.4); // default
    assert!(ChorusFilter::parse("").is_err());
    assert!(ChorusFilter::parse("delays=10|10:decays=0.5:speeds=0.5:depths=0.5").is_err());
    assert!(ChorusFilter::parse("delays=10:decays=0.5:speeds=0:depths=0.5").is_err());
    assert!(ChorusFilter::parse("in_gain=2:delays=10:decays=0.5:speeds=0.5:depths=0.5").is_err());
    // positional shorthand: in_gain out_gain delays decays speeds depths
    let f = ChorusFilter::parse("0.5:0.5:10:0.5:0.5:0.5").unwrap();
    assert_eq!(f.in_gain, 0.5);
    assert_eq!(f.out_gain, 0.5);
}

// ================================================================ flanger

#[test]
fn oracle_flanger_default() {
    let link = audio_link(AV_SAMPLE_FMT_DBLP);
    let mut f = FlangerFilter::parse("").unwrap();
    let got = run_filter(&mut *f, &link, split_frames(&in_dbl(), AV_SAMPLE_FMT_DBLP, FRAME_NS));
    assert_bytes_eq("flanger_def", &got, &flanger_def());
}

#[test]
fn oracle_flanger_full() {
    let link = audio_link(AV_SAMPLE_FMT_DBLP);
    let mut f = FlangerFilter::parse(
        "delay=5:depth=3:regen=20:width=50:speed=0.3:shape=triangular:phase=50:interp=quadratic",
    )
    .unwrap();
    let got = run_filter(&mut *f, &link, split_frames(&in_dbl(), AV_SAMPLE_FMT_DBLP, FRAME_NS));
    assert_bytes_eq("flanger_full", &got, &flanger_full());
}

#[test]
fn oracle_flanger_sin() {
    let link = audio_link(AV_SAMPLE_FMT_DBLP);
    let mut f = FlangerFilter::parse(
        "delay=10:depth=5:regen=-10:width=80:speed=1.0:shape=sinusoidal:phase=0:interp=linear",
    )
    .unwrap();
    let got = run_filter(&mut *f, &link, split_frames(&in_dbl(), AV_SAMPLE_FMT_DBLP, FRAME_NS));
    assert_bytes_eq("flanger_sin", &got, &flanger_sin());
}

#[test]
fn flanger_options_and_validation() {
    let f = FlangerFilter::parse("").unwrap();
    assert_eq!(f.delay, 0.0);
    assert_eq!(f.depth, 2.0);
    assert_eq!(f.regen, 0.0);
    assert_eq!(f.width, 71.0);
    assert_eq!(f.speed, 0.5);
    assert_eq!(f.shape, 0);
    assert_eq!(f.phase, 25.0);
    assert_eq!(f.interp, 0);
    assert!(FlangerFilter::parse("shape=triangular").is_ok());
    assert!(FlangerFilter::parse("shape=t").is_ok());
    assert!(FlangerFilter::parse("interp=quadratic").is_ok());
    assert!(FlangerFilter::parse("speed=0.05").is_err());
    assert!(FlangerFilter::parse("delay=31").is_err());
    assert!(FlangerFilter::parse("bogus=1").is_err());
    // positional shorthand: delay depth regen width speed shape phase interp
    let f = FlangerFilter::parse("5:3:20:50:0.3:triangular:50:quadratic").unwrap();
    assert_eq!(f.delay, 5.0);
    assert_eq!(f.shape, 1);
    assert_eq!(f.interp, 1);
}

// ============================================================ factory

#[test]
fn factory_register() {
    use rustmpeg_filter::create_filter;
    assert!(create_filter("chorus").is_err());
    assert!(create_filter(
        "chorus=delays=10:decays=0.5:speeds=0.5:depths=0.5"
    )
    .is_ok());
    assert!(create_filter("flanger").is_ok());
    assert!(create_filter("bogus").is_err());
}
