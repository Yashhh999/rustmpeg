//! Oracle differential for the filters64 filters (asoftclip, asupercut,
//! asubcut, asuperpass, asuperstop).
//!
//! Fixtures under `tests/fixtures/` (`f64_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w286_filters64`
//! from a stereo `aevalsrc` expression
//! (`0.5*sin(2*PI*440*t)+0.3*sin(2*PI*1234*t)+0.2*sin(2*PI*3100*t)` on the
//! left and `0.4*cos(2*PI*777*t)+0.25*sin(2*PI*5000*t)+0.15*cos(2*PI*180*t)`
//! on the right, 44100 Hz, 0.05 s), every run with
//! `-cpuflags 0 -filter_threads 1 -fps_mode passthrough` and an explicit
//! chain (`aformat=sample_fmts={fltp,dblp}:channel_layouts=stereo,<filter>`).
//! The filter runs re-read the packed raw input (`-f f32le`/`f64le`) so the
//! Rust harness replays exactly the same samples as 1024-sample frames (the
//! default `aevalsrc` framing; the filters are sample-recursive with state
//! kept across frames, so the framing is not observable).
//!
//! Every comparison is byte-exact over the full raw stream (planar output is
//! packed back before comparing, like the raw muxer does).

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::filters64::{ASoftClipFilter, ASuperCutFilter, SuperCutKind};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

// ------------------------------------------------------------------ hex IO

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

/// Byte-exact comparison with a compact first-mismatch report.
fn assert_bytes_eq(name: &str, got: &[u8], want: &[u8]) {
    if got == want {
        return;
    }
    if got.len() != want.len() {
        let common = got.len().min(want.len());
        let i = got[..common]
            .iter()
            .zip(&want[..common])
            .position(|(a, b)| a != b);
        panic!(
            "{name}: length {} != {}; first common-prefix mismatch: {:?}",
            got.len(),
            want.len(),
            i
        );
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

// inputs
fixture!(in_fltp_st, "f64_in_fltp_st.hex");
fixture!(in_dblp_st, "f64_in_dblp_st.hex");
// asoftclip
fixture!(asoftclip_default, "f64_asoftclip_default.hex");
fixture!(asoftclip_hard_os4, "f64_asoftclip_hard_os4.hex");
fixture!(asoftclip_cubic, "f64_asoftclip_cubic.hex");
fixture!(asoftclip_sin_os2, "f64_asoftclip_sin_os2.hex");
fixture!(asoftclip_alg, "f64_asoftclip_alg.hex");
fixture!(asoftclip_exp, "f64_asoftclip_exp.hex");
fixture!(asoftclip_quintic, "f64_asoftclip_quintic.hex");
fixture!(asoftclip_atan, "f64_asoftclip_atan.hex");
fixture!(asoftclip_dbl_default, "f64_asoftclip_dbl_default.hex");
// asupercut family
fixture!(asupercut_default, "f64_asupercut_default.hex");
fixture!(asupercut_odd, "f64_asupercut_odd.hex");
fixture!(asupercut_bypass, "f64_asupercut_bypass.hex");
fixture!(asubcut, "f64_asubcut.hex");
fixture!(asuperpass, "f64_asuperpass.hex");
fixture!(asuperstop, "f64_asuperstop.hex");

// ------------------------------------------------------- frame plumbing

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

/// Build a frame of `fmt` from packed (interleaved) little-endian samples,
/// de-interleaving when the target format is planar.
fn frame_from_packed(raw: &[u8], fmt: i32, ch: usize, ns: usize) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    assert!(raw.len() >= ns * ch * bps, "short raw input");
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = ch as i32;
    f.channel_layout = if ch == 1 { 4 } else { STEREO };
    f.sample_rate = SR;
    f.time_base = AVRational::new(1, SR);
    f.nb_samples = ns as i32;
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

/// Split a packed raw stream into frames of `ns` samples (last frame short).
fn split_frames(raw: &[u8], fmt: i32, ch: usize, ns: usize) -> Vec<AVFrame> {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let frame_bytes = ns * ch * bps;
    raw.chunks(frame_bytes)
        .enumerate()
        .map(|(i, chunk)| {
            let n = chunk.len() / (ch * bps);
            let mut f = frame_from_packed(chunk, fmt, ch, n);
            f.pts = (i * ns) as i64;
            f
        })
        .collect()
}

/// Serialize a planar audio frame back to packed little-endian samples.
fn audio_frame_to_packed(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let ns = f.nb_samples.max(0) as usize;
    let ch = f.channels.max(1) as usize;
    if ns == 0 {
        return Vec::new();
    }
    if av_sample_fmt_is_planar(fmt) {
        let mut out = vec![0u8; ns * ch * bps];
        for c in 0..ch {
            let p = f.plane(c);
            for i in 0..ns {
                let dof = (i * ch + c) * bps;
                out[dof..dof + bps].copy_from_slice(&p[i * bps..(i + 1) * bps]);
            }
        }
        out
    } else {
        f.plane(0)[..ns * ch * bps].to_vec()
    }
}

// =============================================================== asoftclip

fn run_softclip(opts: &str, raw: &[u8], fmt: i32, ch: usize) -> Vec<u8> {
    let mut f = ASoftClipFilter::parse(opts).unwrap();
    let link = audio_link(fmt, ch, STEREO, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, fmt, ch, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(audio_frame_to_packed(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    out
}

#[test]
fn softclip_default_fltp() {
    assert_bytes_eq(
        "asoftclip default",
        &run_softclip("", &in_fltp_st(), AV_SAMPLE_FMT_FLTP, 2),
        &asoftclip_default(),
    );
}

#[test]
fn softclip_hard_oversample4() {
    assert_bytes_eq(
        "asoftclip hard os=4",
        &run_softclip(
            "type=hard:oversample=4",
            &in_fltp_st(),
            AV_SAMPLE_FMT_FLTP,
            2,
        ),
        &asoftclip_hard_os4(),
    );
}

#[test]
fn softclip_cubic_dblp() {
    assert_bytes_eq(
        "asoftclip cubic dblp",
        &run_softclip(
            "type=cubic:param=2:threshold=0.5:output=2",
            &in_dblp_st(),
            AV_SAMPLE_FMT_DBLP,
            2,
        ),
        &asoftclip_cubic(),
    );
}

#[test]
fn softclip_sin_oversample2() {
    assert_bytes_eq(
        "asoftclip sin os=2",
        &run_softclip(
            "type=sin:oversample=2",
            &in_dblp_st(),
            AV_SAMPLE_FMT_DBLP,
            2,
        ),
        &asoftclip_sin_os2(),
    );
}

#[test]
fn softclip_alg() {
    assert_bytes_eq(
        "asoftclip alg",
        &run_softclip("type=alg:param=0.25", &in_fltp_st(), AV_SAMPLE_FMT_FLTP, 2),
        &asoftclip_alg(),
    );
}

#[test]
fn softclip_exp() {
    assert_bytes_eq(
        "asoftclip exp",
        &run_softclip(
            "type=exp:threshold=0.25",
            &in_dblp_st(),
            AV_SAMPLE_FMT_DBLP,
            2,
        ),
        &asoftclip_exp(),
    );
}

#[test]
fn softclip_quintic() {
    assert_bytes_eq(
        "asoftclip quintic",
        &run_softclip(
            "type=quintic:output=1.5",
            &in_fltp_st(),
            AV_SAMPLE_FMT_FLTP,
            2,
        ),
        &asoftclip_quintic(),
    );
}

#[test]
fn softclip_atan() {
    assert_bytes_eq(
        "asoftclip atan",
        &run_softclip("type=atan:param=3", &in_dblp_st(), AV_SAMPLE_FMT_DBLP, 2),
        &asoftclip_atan(),
    );
}

#[test]
fn softclip_default_dblp() {
    assert_bytes_eq(
        "asoftclip default dblp",
        &run_softclip("", &in_dblp_st(), AV_SAMPLE_FMT_DBLP, 2),
        &asoftclip_dbl_default(),
    );
}

// =========================================================== asupercut family

fn run_supercut(kind: SuperCutKind, opts: &str, raw: &[u8], fmt: i32, ch: usize) -> Vec<u8> {
    let mut f = ASuperCutFilter::parse(opts, kind).unwrap();
    let link = audio_link(fmt, ch, STEREO, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, fmt, ch, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(audio_frame_to_packed(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    out
}

#[test]
fn supercut_default() {
    assert_bytes_eq(
        "asupercut default",
        &run_supercut(
            SuperCutKind::SuperCut,
            "",
            &in_fltp_st(),
            AV_SAMPLE_FMT_FLTP,
            2,
        ),
        &asupercut_default(),
    );
}

#[test]
fn supercut_odd_order_level() {
    assert_bytes_eq(
        "asupercut odd order",
        &run_supercut(
            SuperCutKind::SuperCut,
            "cutoff=30000:order=7:level=0.5",
            &in_dblp_st(),
            AV_SAMPLE_FMT_DBLP,
            2,
        ),
        &asupercut_odd(),
    );
}

#[test]
fn supercut_bypass() {
    assert_bytes_eq(
        "asupercut bypass",
        &run_supercut(
            SuperCutKind::SuperCut,
            "cutoff=192000",
            &in_fltp_st(),
            AV_SAMPLE_FMT_FLTP,
            2,
        ),
        &asupercut_bypass(),
    );
}

#[test]
fn subcut_default_cutoff() {
    assert_bytes_eq(
        "asubcut",
        &run_supercut(
            SuperCutKind::SubCut,
            "cutoff=60:order=4",
            &in_fltp_st(),
            AV_SAMPLE_FMT_FLTP,
            2,
        ),
        &asubcut(),
    );
}

#[test]
fn superpass() {
    assert_bytes_eq(
        "asuperpass",
        &run_supercut(
            SuperCutKind::SuperPass,
            "centerf=1000:order=8:qfactor=2",
            &in_dblp_st(),
            AV_SAMPLE_FMT_DBLP,
            2,
        ),
        &asuperpass(),
    );
}

#[test]
fn superstop() {
    assert_bytes_eq(
        "asuperstop",
        &run_supercut(
            SuperCutKind::SuperStop,
            "centerf=2500:order=5:qfactor=0.5:level=0.7",
            &in_fltp_st(),
            AV_SAMPLE_FMT_FLTP,
            2,
        ),
        &asuperstop(),
    );
}
