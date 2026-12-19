//! Oracle differential for the filters63 filters (ahistogram, showspatial,
//! showvolume, showwaves/showwavespic, afwtdn).
//!
//! Fixtures under `tests/fixtures/` (`f63_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w263_filters63`
//! from `aevalsrc` expressions (44100 Hz stereo/mono: 0.2 s for the float and
//! s16 inputs, 0.05 s for the short double input and 0.5 s for the long mono
//! double input), every run with
//! `-cpuflags 0 -filter_threads 1 -fps_mode passthrough` and an explicit
//! chain. The filter runs re-read the packed raw input (`-f f32le`/`s16le`/
//! `f64le`) so the Rust harness replays exactly the same samples as
//! 1024-sample frames (the default `aevalsrc` framing; the filters buffer
//! internally, so the framing is not observable). Audio-to-video runs use
//! `-filter_complex "aformat=sample_fmts=<fmt>:channel_layouts=stereo,
//! <filter>[v]" -map [v] -f rawvideo -pix_fmt <fmt>`.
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

use rustmpeg_filter::filters63::{
    AFwtdnFilter, AHistogramFilter, ShowSpatialFilter, ShowVolumeFilter, ShowWavesFilter,
};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_AUDIO};
use rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational, av_pix_fmt_desc_get};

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
fixture!(in_fltp_st, "f63_in_fltp_st.hex");
fixture!(in_s16_st, "f63_in_s16_st.hex");
// ahistogram
fixture!(ahist_default, "f63_ahist_default.hex");
fixture!(ahist_sep_lin, "f63_ahist_sep_lin.hex");
fixture!(ahist_sqrt_acc3, "f63_ahist_sqrt_acc3.hex");
fixture!(ahist_cbrt_cum, "f63_ahist_cbrt_cum.hex");
fixture!(ahist_rlog_sep, "f63_ahist_rlog_sep.hex");
// showspatial
fixture!(showsp_default, "f63_showsp_default.hex");
fixture!(showsp_rect37, "f63_showsp_rect37.hex");
// showvolume
fixture!(showvol_default, "f63_showvol_default.hex");
fixture!(showvol_vert, "f63_showvol_vert.hex");
fixture!(showvol_persist, "f63_showvol_persist.hex");
// showwaves / showwavespic
fixture!(showwaves_default, "f63_showwaves_default.hex");
fixture!(showwaves_line, "f63_showwaves_line.hex");
fixture!(showwaves_p2p, "f63_showwaves_p2p.hex");
fixture!(showwaves_gray, "f63_showwaves_gray.hex");
fixture!(showwaves_n, "f63_showwaves_n.hex");
fixture!(showwavespic_default, "f63_showwavespic_default.hex");
fixture!(showwavespic_peak, "f63_showwavespic_peak.hex");
// afwtdn
fixture!(afwtdn_sym2, "f63_afwtdn_sym2.hex");
fixture!(afwtdn_profile, "f63_afwtdn_profile.hex");
fixture!(afwtdn_adaptive, "f63_afwtdn_adaptive.hex");
fixture!(afwtdn_default, "f63_afwtdn_default.hex");
fixture!(afwtdn_bl3, "f63_afwtdn_bl3.hex");
fixture!(in_dblp_short, "f63_in_dblp_short.hex");
fixture!(in_mono_dblp_long, "f63_in_mono_dblp_long.hex");

// ------------------------------------------------------- frame plumbing

const SR: i32 = 44100;
const FRAME_NS: usize = 1024;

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
    f.channel_layout = if ch == 1 { 4 } else { 3 };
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

fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

fn plane_dims(d: &rustmpeg_util::PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == p;
    let (mut pw, mut ph) = (w.max(0) as usize, h.max(0) as usize);
    if p > 0 && !alpha {
        if d.log2_chroma_w > 0 {
            pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        }
        if d.log2_chroma_h > 0 {
            ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
        }
    }
    (pw, ph)
}

fn plane_step(d: &rustmpeg_util::PixDesc, p: usize) -> usize {
    let mut step = 1usize;
    for i in 0..d.nb_components.max(0) as usize {
        if d.comp[i].plane as usize == p {
            step = step.max(d.comp[i].step as usize);
        }
    }
    step
}

/// Concatenate planes (respecting linesize) back into rawvideo bytes.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let d = av_pix_fmt_desc_get(f.format).expect("pixdesc");
    let mut out = Vec::new();
    for p in 0..plane_count(&d) {
        let (pw, ph) = plane_dims(&d, f.width, f.height, p);
        let step = plane_step(&d, p);
        let ls = if f.linesize[p] > 0 {
            f.linesize[p] as usize
        } else {
            pw * step
        };
        let data = f.plane(p);
        for r in 0..ph {
            out.extend_from_slice(&data[r * ls..r * ls + pw * step]);
        }
    }
    out
}

// =============================================================== ahistogram

fn run_ahistogram(opts: &str, raw: &[u8]) -> Vec<u8> {
    let mut f = AHistogramFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_raw(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(frame_to_raw(&o));
    }
    out
}

#[test]
fn ahistogram_default() {
    assert_bytes_eq(
        "ahistogram default",
        &run_ahistogram("s=64x48", &in_fltp_st()),
        &ahist_default(),
    );
}

#[test]
fn ahistogram_separate_linear_sign() {
    assert_bytes_eq(
        "ahistogram separate lin sign",
        &run_ahistogram(
            "s=64x48:dmode=separate:scale=lin:ascale=lin:rheight=0.25:hmode=sign",
            &in_fltp_st(),
        ),
        &ahist_sep_lin(),
    );
}

#[test]
fn ahistogram_sqrt_acount3_scroll() {
    assert_bytes_eq(
        "ahistogram sqrt acount=3 scroll",
        &run_ahistogram(
            "s=64x48:scale=sqrt:ascale=log:acount=3:slide=scroll",
            &in_fltp_st(),
        ),
        &ahist_sqrt_acc3(),
    );
}

#[test]
fn ahistogram_cbrt_cumulative() {
    assert_bytes_eq(
        "ahistogram cbrt acount=-1",
        &run_ahistogram("s=64x48:scale=cbrt:acount=-1", &in_fltp_st()),
        &ahist_cbrt_cum(),
    );
}

#[test]
fn ahistogram_rlog_separate_acount2() {
    assert_bytes_eq(
        "ahistogram rlog separate acount=2",
        &run_ahistogram(
            "s=64x48:scale=rlog:dmode=separate:acount=2:rheight=0.5",
            &in_fltp_st(),
        ),
        &ahist_rlog_sep(),
    );
}

// =============================================================== showspatial

fn run_showspatial(opts: &str) -> Vec<u8> {
    let mut f = ShowSpatialFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&in_fltp_st(), AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_raw(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(frame_to_raw(&o));
    }
    out
}

#[test]
fn showspatial_default() {
    assert_bytes_eq(
        "showspatial default",
        &run_showspatial("s=64x64:win_size=1024:rate=100"),
        &showsp_default(),
    );
}

#[test]
fn showspatial_rect_rate37() {
    assert_bytes_eq(
        "showspatial rect rate=37",
        &run_showspatial("s=64x64:win_size=2048:win_func=rect:rate=37"),
        &showsp_rect37(),
    );
}

// =============================================================== showvolume

fn run_showvolume(opts: &str) -> Vec<u8> {
    let mut f = ShowVolumeFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&in_fltp_st(), AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_raw(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(frame_to_raw(&o));
    }
    out
}

#[test]
fn showvolume_default() {
    assert_bytes_eq(
        "showvolume default",
        &run_showvolume("w=96:h=12"),
        &showvol_default(),
    );
}

#[test]
fn showvolume_vertical_step_log_rms() {
    assert_bytes_eq(
        "showvolume vertical",
        &run_showvolume("w=96:h=12:o=v:s=2:ds=log:m=r:f=0.5:b=2"),
        &showvol_vert(),
    );
}

#[test]
fn showvolume_persistent() {
    assert_bytes_eq(
        "showvolume persistent",
        &run_showvolume("w=96:h=12:t=0:v=0:dm=0.1:dmc=red:f=0"),
        &showvol_persist(),
    );
}

// =============================================================== showwaves

fn run_showwaves(opts: &str, gray: bool) -> Vec<u8> {
    let mut f = ShowWavesFilter::parse(opts).unwrap();
    if gray {
        f.out_format = Some(AV_PIX_FMT_GRAY8);
    }
    let link = audio_link(AV_SAMPLE_FMT_S16, 2, 3, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&in_s16_st(), AV_SAMPLE_FMT_S16, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_raw(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(frame_to_raw(&o));
    }
    out
}

#[test]
fn check_showwaves_default() {
    assert_bytes_eq(
        "showwaves default",
        &run_showwaves("s=96x48", false),
        &showwaves_default(),
    );
}

#[test]
fn showwaves_line_full() {
    assert_bytes_eq(
        "showwaves line full",
        &run_showwaves("s=96x48:mode=line:draw=full", false),
        &showwaves_line(),
    );
}

#[test]
fn showwaves_p2p_sqrt_split() {
    assert_bytes_eq(
        "showwaves p2p sqrt split",
        &run_showwaves(
            "s=96x48:mode=p2p:scale=sqrt:split_channels=1:colors=red|blue",
            false,
        ),
        &showwaves_p2p(),
    );
}

#[test]
fn showwaves_cline_cbrt_gray() {
    assert_bytes_eq(
        "showwaves cline cbrt gray",
        &run_showwaves("s=96x48:mode=cline:scale=cbrt", true),
        &showwaves_gray(),
    );
}

#[test]
fn showwaves_n16() {
    assert_bytes_eq(
        "showwaves n=16",
        &run_showwaves("s=96x48:n=16", false),
        &showwaves_n(),
    );
}

fn run_showwavespic(opts: &str) -> Vec<u8> {
    let mut f = ShowWavesFilter::parse_pic(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_S16, 2, 3, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&in_s16_st(), AV_SAMPLE_FMT_S16, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_raw(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(frame_to_raw(&o));
    }
    out
}

#[test]
fn check_showwavespic_default() {
    assert_bytes_eq(
        "showwavespic default",
        &run_showwavespic("s=96x48"),
        &showwavespic_default(),
    );
}

#[test]
fn showwavespic_peak_split_full_log() {
    assert_bytes_eq(
        "showwavespic peak split full log",
        &run_showwavespic("s=96x48:filter=peak:split_channels=1:draw=full:scale=log"),
        &showwavespic_peak(),
    );
}

// =============================================================== afwtdn

fn run_afwtdn(opts: &str, raw: &[u8], ch: usize) -> Vec<u8> {
    let mut f = AFwtdnFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, ch, if ch == 1 { 4 } else { 3 }, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_DBLP, ch, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(audio_frame_to_packed(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(audio_frame_to_packed(&o));
    }
    out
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

#[test]
fn afwtdn_sym2_l3_s512() {
    assert_bytes_eq(
        "afwtdn sym2 levels=3 samples=512",
        &run_afwtdn("wavet=sym2:levels=3:samples=512", &in_dblp_short(), 2),
        &afwtdn_sym2(),
    );
}

#[test]
fn check_afwtdn_profile() {
    assert_bytes_eq(
        "afwtdn profile",
        &run_afwtdn("profile=1:samples=512", &in_dblp_short(), 2),
        &afwtdn_profile(),
    );
}

#[test]
fn check_afwtdn_adaptive() {
    assert_bytes_eq(
        "afwtdn adaptive",
        &run_afwtdn(
            "adaptive=1:sigma=0.1:samples=512:percent=50:wavet=rbior68",
            &in_dblp_short(),
            2,
        ),
        &afwtdn_adaptive(),
    );
}

#[test]
fn check_afwtdn_default() {
    assert_bytes_eq(
        "afwtdn default",
        &run_afwtdn("", &in_mono_dblp_long(), 1),
        &afwtdn_default(),
    );
}

#[test]
fn check_afwtdn_bl3() {
    assert_bytes_eq(
        "afwtdn bl3 samples=512",
        &run_afwtdn("wavet=bl3:samples=512", &in_dblp_short(), 2),
        &afwtdn_bl3(),
    );
}
