//! Oracle differential for the filters65 filters (pan, anequalizer,
//! afftfilt, aspectralstats, showfreqs).
//!
//! Fixtures under `tests/fixtures/` (`f65_*.hex`) were generated with system
//! ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w290_filters65` from
//! `aevalsrc` expressions (44100 Hz stereo, 0.1 s = 4410 samples for the FLTP
//! and S16 inputs, 0.05 s = 2205 samples for the DBLP input):
//!
//! * input:
//!   `aevalsrc=0.5*sin(2*PI*440*t)+0.3*sin(2*PI*1234*t)|0.4*cos(2*PI*777*t)+0.2*sin(2*PI*3100*t):s=44100:d=<dur>`
//!   followed by `aformat=sample_fmts=<fltp|s16|dblp>:channel_layouts=stereo`
//!   written as `f32le`/`s16le`/`f64le`.
//! * filter runs re-read that raw input (`-f f32le`/`-f s16le`/`-f f64le
//!   -ar 44100 -ac 2 -i ...`), e.g.:
//!   - `ffmpeg -hide_banner -loglevel error -cpuflags 0 -filter_threads 1
//!     -f s16le -ar 44100 -ac 2 -i in_s16.raw -af "pan=stereo|FL=FR|FR=FL"
//!     -f s16le -fps_mode passthrough out.raw`
//!   - `ffmpeg ... -f f32le ... -i in_fltp.raw -af "afftfilt=real=re*0.5:imag=im*0.5"
//!     -f f32le -fps_mode passthrough out.raw`
//!   - `ffmpeg ... -f f32le ... -i in_fltp.raw -af "aspectralstats,ametadata=mode=print"
//!     -f null -` (metadata log values; `[Parsed_ametadata_...]` prefixes stripped)
//!   - `ffmpeg ... -f f32le ... -i in_fltp.raw -filter_complex
//!     "[0:a]showfreqs=s=48x24[v]" -map "[v]" -f rawvideo -pix_fmt rgba
//!     -fps_mode passthrough out.raw`
//!
//! Every comparison is byte-exact over the full raw stream (planar audio is
//! packed back before comparing, like the raw muxer does). Metadata runs
//! compare the exact `%g` text lines emitted for every output frame.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::filters65::{
    AFFTFiltFilter, ANEqualizerFilter, ASpectralStatsFilter, PanFilter, ShowFreqsFilter,
};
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

/// Text comparison with a line-level report.
fn assert_text_eq(name: &str, got: &str, want: &str) {
    if got == want {
        return;
    }
    let g: Vec<&str> = got.lines().collect();
    let w: Vec<&str> = want.lines().collect();
    if g.len() != w.len() {
        panic!(
            "{name}: {} lines != {} lines\n first got: {:?}\n first want: {:?}",
            g.len(),
            w.len(),
            g.first(),
            w.first()
        );
    }
    for i in 0..g.len() {
        if g[i] != w[i] {
            panic!(
                "{name}: line {} differs: got {:?} want {:?}",
                i,
                g[i],
                w[i]
            );
        }
    }
    panic!("{name}: strings differ");
}

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

// inputs
fixture!(in_fltp_st, "f65_in_fltp_st.hex");
fixture!(in_s16_st, "f65_in_s16_st.hex");
fixture!(in_dblp_st, "f65_in_dblp_st.hex");
// pan
fixture!(pan_pure_s16, "f65_pan_pure_s16.hex");
fixture!(pan_matrix_fltp, "f65_pan_matrix_fltp.hex");
fixture!(pan_mono_dblp, "f65_pan_mono_dblp.hex");
fixture!(pan_pure_mono_s16, "f65_pan_pure_mono_s16.hex");
fixture!(pan_pure_silence_fltp, "f65_pan_pure_silence_fltp.hex");
// anequalizer
fixture!(aneq_default, "f65_aneq_default.hex");
fixture!(aneq_butter, "f65_aneq_butter.hex");
fixture!(aneq_cheb, "f65_aneq_cheb.hex");
// afftfilt
fixture!(afft_default, "f65_afft_default.hex");
fixture!(afft_scale, "f65_afft_scale.hex");
fixture!(afft_expr, "f65_afft_expr.hex");
fixture!(afft_cross, "f65_afft_cross.hex");
// aspectralstats
fixture!(asst_default_audio, "f65_asst_default_audio.hex");
fixture!(asst_default_meta, "f65_asst_default_meta.hex");
fixture!(asst_custom_audio, "f65_asst_custom_audio.hex");
fixture!(asst_custom_meta, "f65_asst_custom_meta.hex");
fixture!(asst_none_audio, "f65_asst_none_audio.hex");
// showfreqs
fixture!(sf_default, "f65_sf_default.hex");
fixture!(sf_line_sqrt, "f65_sf_line_sqrt.hex");
fixture!(sf_dot_cbrt, "f65_sf_dot_cbrt.hex");
fixture!(sf_sep_lin, "f65_sf_sep_lin.hex");
fixture!(sf_phase, "f65_sf_phase.hex");
fixture!(sf_avg2, "f65_sf_avg2.hex");
fixture!(sf_delay, "f65_sf_delay.hex");
fixture!(sf_overlap0, "f65_sf_overlap0.hex");

// ------------------------------------------------------- frame plumbing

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

/// Build a frame of `fmt` from packed (interleaved) little-endian samples,
/// de-interleaving when the target format is planar.
fn frame_from_packed(raw: &[u8], fmt: i32, ch: usize, ns: usize, pts: i64) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    assert!(raw.len() >= ns * ch * bps, "short raw input");
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = ch as i32;
    f.channel_layout = if ch == 1 { MONO } else { STEREO };
    f.ch_layout = rustmpeg_util::AVChannelLayout {
        order: rustmpeg_util::AV_CHANNEL_ORDER_NATIVE,
        nb_channels: ch as i32,
        mask: f.channel_layout,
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

/// Split a packed raw stream into frames of `ns` samples (last frame short).
fn split_frames(raw: &[u8], fmt: i32, ch: usize, ns: usize) -> Vec<AVFrame> {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let frame_bytes = ns * ch * bps;
    raw.chunks(frame_bytes)
        .enumerate()
        .map(|(i, chunk)| {
            let n = chunk.len() / (ch * bps);
            frame_from_packed(chunk, fmt, ch, n, (i * ns) as i64)
        })
        .collect()
}

/// Serialize an audio frame (planar or packed) back to packed little-endian
/// samples, using `nb_samples` (so short EOF frames are handled).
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

fn video_frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let w = f.width.max(0) as usize;
    let h = f.height.max(0) as usize;
    let ls = if f.linesize[0] > 0 {
        f.linesize[0] as usize
    } else {
        w * 4
    };
    let data = f.plane(0);
    let mut out = Vec::with_capacity(w * h * 4);
    for r in 0..h {
        out.extend_from_slice(&data[r * ls..r * ls + w * 4]);
    }
    out
}

fn collect_frame(f: &mut dyn FilterInstance, link: &Link, frame: AVFrame) -> Vec<AVFrame> {
    let mut out = Vec::new();
    match f.filter_frame(link, frame) {
        Ok(o) => out.push(o),
        Err(-11) => {}
        Err(e) => panic!("filter error {e}"),
    }
    out
}

// ================================================================ pan

fn run_pan(opts: &str, raw: &[u8], fmt: i32, ch: usize) -> Vec<u8> {
    let mut f = PanFilter::parse(opts).unwrap();
    let link = audio_link(fmt, ch, if ch == 1 { MONO } else { STEREO }, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, fmt, ch, FRAME_NS) {
        let o = f.filter_frame(&link, fr).unwrap();
        out.extend(audio_frame_to_packed(&o));
    }
    out
}

#[test]
fn check_pan_pure_s16() {
    let got = run_pan("stereo|FL=FR|FR=FL", &in_s16_st(), AV_SAMPLE_FMT_S16, 2);
    assert_bytes_eq("pan pure s16", &got, &pan_pure_s16());
}

#[test]
fn check_pan_matrix_fltp() {
    let got = run_pan(
        "stereo|FL<FL+0.5*FR|FR=FR-0.25*FL",
        &in_fltp_st(),
        AV_SAMPLE_FMT_FLTP,
        2,
    );
    assert_bytes_eq("pan matrix fltp", &got, &pan_matrix_fltp());
}

#[test]
fn check_pan_mono_dblp() {
    let got = run_pan(
        "mono|c0=0.5*FL+0.5*FR",
        &in_dblp_st(),
        AV_SAMPLE_FMT_DBLP,
        2,
    );
    assert_bytes_eq("pan mono dblp", &got, &pan_mono_dblp());
}

#[test]
fn check_pan_pure_mono_s16() {
    // pure-gain path with a layout change (stereo -> mono)
    let got = run_pan("mono|FC=FL", &in_s16_st(), AV_SAMPLE_FMT_S16, 2);
    assert_bytes_eq("pan pure mono s16", &got, &pan_pure_mono_s16());
}

#[test]
fn check_pan_pure_silence_fltp() {
    // pure-gain path with an unmapped output channel (channel_map -1)
    let got = run_pan("stereo|FL=FL", &in_fltp_st(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("pan pure silence fltp", &got, &pan_pure_silence_fltp());
}

// =============================================================== anequalizer

fn run_aneq(opts: &str, raw: &[u8]) -> Vec<u8> {
    let mut f = ANEqualizerFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_DBLP, 2, FRAME_NS) {
        let o = f.filter_frame(&link, fr).unwrap();
        out.extend(audio_frame_to_packed(&o));
    }
    out
}

#[test]
fn check_aneq_default() {
    let got = run_aneq("", &in_dblp_st());
    assert_bytes_eq("anequalizer default", &got, &aneq_default());
}

#[test]
fn check_aneq_butter() {
    let got = run_aneq(
        "params=c0 f=440 w=200 g=6 t=0|c1 f=1000 w=300 g=-3",
        &in_dblp_st(),
    );
    assert_bytes_eq("anequalizer butterworth", &got, &aneq_butter());
}

#[test]
fn check_aneq_cheb() {
    let got = run_aneq(
        "params=c0 f=800 w=400 g=5 t=1|c1 f=2500 w=500 g=-4 t=2|c0 f=30000 w=100 g=2 t=1",
        &in_dblp_st(),
    );
    assert_bytes_eq("anequalizer chebyshev", &got, &aneq_cheb());
}

// ================================================================ afftfilt

fn run_afft(opts: &str, raw: &[u8]) -> Vec<u8> {
    let mut f = AFFTFiltFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut frames = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        frames.extend(collect_frame(f.as_mut(), &link, fr));
        frames.extend(f.take_pending());
    }
    frames.extend(f.drain());
    let mut out = Vec::new();
    for o in frames {
        out.extend(audio_frame_to_packed(&o));
    }
    out
}

#[test]
fn check_afft_default() {
    let got = run_afft("", &in_fltp_st());
    assert_bytes_eq("afftfilt default", &got, &afft_default());
}

#[test]
fn check_afft_scale() {
    let got = run_afft("real=re*0.5:imag=im*0.5", &in_fltp_st());
    assert_bytes_eq("afftfilt scale", &got, &afft_scale());
}

#[test]
fn check_afft_expr() {
    let got = run_afft(
        "real=re*cos(2*PI*b/nb):imag=im*0.5|im*0.25:win_size=1024:win_func=hamming:overlap=0.5",
        &in_fltp_st(),
    );
    assert_bytes_eq("afftfilt expr", &got, &afft_expr());
}

#[test]
fn check_afft_cross() {
    let got = run_afft(
        "real=re+real(b,1)*0.25:imag=im+imag(b,0)*0.25:win_size=2048:win_func=blackman:overlap=0.5",
        &in_fltp_st(),
    );
    assert_bytes_eq("afftfilt cross-channel", &got, &afft_cross());
}

// ========================================================== aspectralstats

/// Returns (packed audio, metadata text lines).
fn run_asst(opts: &str, raw: &[u8]) -> (Vec<u8>, String) {
    let mut f = ASpectralStatsFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut frames = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        frames.extend(collect_frame(f.as_mut(), &link, fr));
        frames.extend(f.take_pending());
    }
    frames.extend(f.drain());
    let mut audio = Vec::new();
    let mut meta = String::new();
    for o in frames {
        audio.extend(audio_frame_to_packed(&o));
        if let Some(d) = &o.metadata {
            for e in d.entries() {
                meta.push_str(&format!(
                    "{}={}\n",
                    e.key,
                    e.value.as_deref().unwrap_or("")
                ));
            }
        }
    }
    (audio, meta)
}

#[test]
fn check_asst_default() {
    let (audio, meta) = run_asst("", &in_fltp_st());
    assert_bytes_eq("aspectralstats default audio", &audio, &asst_default_audio());
    let want_meta = String::from_utf8(asst_default_meta()).unwrap();
    assert_text_eq("aspectralstats default metadata", &meta, &want_meta);
}

#[test]
fn check_asst_custom() {
    let (audio, meta) = run_asst(
        "win_size=512:win_func=hamming:overlap=0.25:measure=mean+centroid+flatness",
        &in_fltp_st(),
    );
    assert_bytes_eq("aspectralstats custom audio", &audio, &asst_custom_audio());
    let want_meta = String::from_utf8(asst_custom_meta()).unwrap();
    assert_text_eq("aspectralstats custom metadata", &meta, &want_meta);
}

#[test]
fn check_asst_none() {
    let (audio, meta) = run_asst("measure=none", &in_fltp_st());
    assert_bytes_eq("aspectralstats none audio", &audio, &asst_none_audio());
    assert!(meta.is_empty(), "measure=none produced metadata: {meta}");
}

// ================================================================ showfreqs

fn run_showfreqs(opts: &str, raw: &[u8]) -> Vec<u8> {
    let mut f = ShowFreqsFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut frames = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        frames.extend(collect_frame(f.as_mut(), &link, fr));
        frames.extend(f.take_pending());
    }
    frames.extend(f.drain());
    let mut out = Vec::new();
    for o in frames {
        out.extend(video_frame_to_raw(&o));
    }
    out
}

#[test]
fn check_sf_default() {
    let got = run_showfreqs("s=48x24", &in_fltp_st());
    assert_bytes_eq("showfreqs default", &got, &sf_default());
}

#[test]
fn check_sf_line_sqrt() {
    let got = run_showfreqs(
        "s=48x24:mode=line:ascale=sqrt:fscale=log:colors=red|green",
        &in_fltp_st(),
    );
    assert_bytes_eq("showfreqs line/sqrt/log", &got, &sf_line_sqrt());
}

#[test]
fn check_sf_dot_cbrt() {
    let got = run_showfreqs(
        "s=32x16:mode=dot:ascale=cbrt:fscale=rlog:win_size=1024:win_func=blackman:overlap=0.5",
        &in_fltp_st(),
    );
    assert_bytes_eq("showfreqs dot/cbrt/rlog", &got, &sf_dot_cbrt());
}

#[test]
fn check_sf_sep_lin() {
    let got = run_showfreqs(
        "s=32x24:cmode=separate:ascale=lin:colors=blue|yellow",
        &in_fltp_st(),
    );
    assert_bytes_eq("showfreqs separate/lin", &got, &sf_sep_lin());
}

#[test]
fn check_sf_phase() {
    let got = run_showfreqs("s=48x24:data=phase:averaging=0", &in_fltp_st());
    assert_bytes_eq("showfreqs phase/averaging0", &got, &sf_phase());
}

#[test]
fn check_sf_avg2() {
    let got = run_showfreqs(
        "s=48x24:averaging=2:win_size=1024:channels=FL:colors=red",
        &in_fltp_st(),
    );
    assert_bytes_eq("showfreqs averaging2/channels", &got, &sf_avg2());
}

#[test]
fn check_sf_delay() {
    let got = run_showfreqs("s=48x24:data=delay:averaging=3", &in_fltp_st());
    assert_bytes_eq("showfreqs delay/averaging3", &got, &sf_delay());
}

#[test]
fn check_sf_overlap0() {
    let got = run_showfreqs(
        "s=48x24:win_size=512:overlap=0:minamp=1e-7:channels=FR:colors=red|blue",
        &in_fltp_st(),
    );
    assert_bytes_eq("showfreqs overlap0/minamp/channels", &got, &sf_overlap0());
}
