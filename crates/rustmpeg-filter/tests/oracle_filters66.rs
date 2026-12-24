//! Oracle differential for the filters66 filters (adeclick/adeclip,
//! aphasemeter, showspectrum and showspectrumpic).
//!
//! Fixtures under `tests/fixtures/` (`f66_*.hex`/`.txt`) were generated with
//! system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w300_filters66` from `aevalsrc`
//! expressions (44100 Hz stereo), every filter run with
//! `-cpuflags 0 -filter_threads 1` and `-fps_mode passthrough`:
//!
//! * audio input:
//!   `aevalsrc=0.5*sin(2*PI*440*t)+0.3*sin(2*PI*1234*t)|0.4*cos(2*PI*777*t)+0.2*sin(2*PI*3100*t):s=44100:d=0.1`
//!   (`f32le` 4410 samples / `f64le` 4410 samples),
//!   `aevalsrc='if(gte(t,0.01)*lte(t,0.011),0.8,0.2*sin(2*PI*440*t))|if(gte(t,0.02)*lte(t,0.021),-0.8,0.2*cos(2*PI*777*t))':s=44100:d=0.1`
//!   (sparse clipping for the `adeclip` custom detector run), 0.01 s dual-mono
//!   `sin(2*PI*440*t)|sin(2*PI*440*t)` for the mono phasing test, and
//!   0.01 s anti-phase `sin(2*PI*440*t)|-sin(2*PI*440*t)` for the out-of-phase
//!   test.
//! * `adeclick`/`adeclip`:
//!   `ffmpeg ... -f f64le -ar 44100 -ac 2 -i in_f64.raw -af "adeclick[=...]" -f f64le -fps_mode passthrough out.raw`
//!   (`adeclick=w=40:o=60:a=4:t=3:b=5:m=save`,
//!   `adeclip=window=45:overlap=80:arorder=4:threshold=5:hsize=500:method=save`).
//!   The `Detected ...` uninit log lines are in `f66_ade*_log.txt`.
//! * `aphasemeter`:
//!   `ffmpeg ... -f f32le -ar 44100 -ac 2 -i in_f32.raw -filter_complex "[0:a]aphasemeter=s=16x8[a][v];[a]anullsink" -map "[v]" -f rawvideo -pix_fmt rgba -fps_mode passthrough out.raw`
//!   (custom: `aphasemeter=s=12x10:rc=5:gc=10:bc=3:mpc=red`).
//!   Metadata: `[0:a]aphasemeter=s=16x8[a][v];[a]ametadata=mode=print[ao];[v]nullsink`
//!   and the phasing run on the dual-mono input with
//!   `aphasemeter=s=16x8:phasing=1:duration=0.001:video=0,ametadata=mode=print`.
//! * `showspectrum`:
//!   `ffmpeg ... -f f32le -ar 44100 -ac 2 -i in_f32.raw -filter_complex "[0:a]showspectrum[=...][v]" -map "[v]" -f rawvideo -pix_fmt <pix> -fps_mode passthrough out.raw`
//! * `showspectrumpic`: same with `showspectrumpic=...`, including a
//!   `yuva444p` run. The legend runs use `orientation=horizontal` because
//!   release/9.1's vertical legend writes out of bounds into the U plane and
//!   is not run-to-run deterministic.
//!
//! Every comparison is byte-exact over the full raw stream (planar audio is
//! packed back before comparing, like the raw muxer does). Metadata and log
//! runs compare the exact text lines.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::filters66::{
    ADeclipFilter, ADeclickFilter, APhaseMeterFilter, ShowSpectrumFilter,
};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVChannelLayout, AVFrame, AVRational};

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
            "{name}: {} lines != {} lines\n got: {:?}\n want: {:?}",
            g.len(),
            w.len(),
            g,
            w
        );
    }
    for i in 0..g.len() {
        if g[i] != w[i] {
            panic!(
                "{name}: line {i} differs: got {:?} want {:?}",
                g[i], w[i]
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
fixture!(in_f32_st, "f66_in_f32_st.hex");
fixture!(in_f64_st, "f66_in_f64_st.hex");
fixture!(in_clip_f64_st, "f66_in_clip_f64_st.hex");
fixture!(in_mono_st, "f66_in_mono_st.hex");
fixture!(in_antiphase_st, "f66_in_antiphase_st.hex");
// adeclick / adeclip
fixture!(fix_adeclick_default, "f66_adeclick_default.hex");
fixture!(fix_adeclick_custom, "f66_adeclick_custom.hex");
fixture!(fix_adeclip_default, "f66_adeclip_default.hex");
fixture!(fix_adeclip_custom, "f66_adeclip_custom.hex");
// aphasemeter
fixture!(aphase_default, "f66_aphase_default.hex");
fixture!(aphase_custom, "f66_aphase_custom.hex");
// showspectrum / showspectrumpic
fixture!(showspec_default, "f66_showspectrum_default.hex");
fixture!(showspec_custom, "f66_showspectrum_custom.hex");
fixture!(showspec_full_uphase, "f66_showspectrum_full_uphase.hex");
fixture!(showspec_rscroll, "f66_showspectrum_rscroll.hex");
fixture!(showspec_lreplace, "f66_showspectrum_lreplace.hex");
fixture!(showspec_legend, "f66_showspectrum_legend.hex");
fixture!(showspecpic_default, "f66_showspectrumpic_default.hex");
fixture!(showspecpic_custom, "f66_showspectrumpic_custom.hex");
fixture!(showspecpic_yuva, "f66_showspectrumpic_yuva.hex");
fixture!(showspecpic_yuva_legend, "f66_showspectrumpic_yuva_legend.hex");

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

fn native_layout(ch: usize, mask: u64) -> AVChannelLayout {
    AVChannelLayout {
        order: rustmpeg_util::AV_CHANNEL_ORDER_NATIVE,
        nb_channels: ch as i32,
        mask,
        map: Vec::new(),
    }
}

fn force_cpu0() {
    rustmpeg_util::av_force_cpu_flags(0);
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
    f.ch_layout = native_layout(ch, f.channel_layout);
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

/// Serialize an audio frame (planar or packed) back to packed little-endian
/// samples, using `nb_samples`.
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

// ================================================================ adeclick

fn run_adeclick(opts: &str) -> (Vec<u8>, Option<String>) {
    let mut f = ADeclickFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&in_f64_st(), AV_SAMPLE_FMT_DBLP, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(audio_frame_to_packed(&o)),
            Err(-11) => {}
            Err(e) => panic!("adeclick error {e}"),
        }
        for o in f.take_pending() {
            out.extend(audio_frame_to_packed(&o));
        }
    }
    for o in f.drain() {
        out.extend(audio_frame_to_packed(&o));
    }
    (out, f.stats_line())
}

#[test]
fn adeclick_default() {
    let (got, log) = run_adeclick("");
    assert_bytes_eq("adeclick default", &got, &fix_adeclick_default());
    assert_text_eq(
        "adeclick default log",
        log.as_deref().unwrap_or(""),
        include_str!("fixtures/f66_adeclick_default_log.txt"),
    );
}

#[test]
fn adeclick_custom_save() {
    let (got, log) = run_adeclick("w=40:o=60:a=4:t=3:b=5:m=save");
    assert_bytes_eq("adeclick custom", &got, &fix_adeclick_custom());
    assert_text_eq(
        "adeclick custom log",
        log.as_deref().unwrap_or(""),
        include_str!("fixtures/f66_adeclick_custom_log.txt"),
    );
}

// ================================================================ adeclip

fn run_adeclip(opts: &str, raw: &[u8]) -> (Vec<u8>, Option<String>) {
    let mut f = ADeclipFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_DBLP, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(audio_frame_to_packed(&o)),
            Err(-11) => {}
            Err(e) => panic!("adeclip error {e}"),
        }
        for o in f.take_pending() {
            out.extend(audio_frame_to_packed(&o));
        }
    }
    for o in f.drain() {
        out.extend(audio_frame_to_packed(&o));
    }
    (out, f.stats_line())
}

#[test]
fn adeclip_default() {
    let (got, log) = run_adeclip("", &in_f64_st());
    assert_bytes_eq("adeclip default", &got, &fix_adeclip_default());
    assert_text_eq(
        "adeclip default log",
        log.as_deref().unwrap_or(""),
        include_str!("fixtures/f66_adeclip_default_log.txt"),
    );
}

#[test]
fn adeclip_custom_clipped_input() {
    let (got, log) = run_adeclip(
        "window=45:overlap=80:arorder=4:threshold=5:hsize=500:method=save",
        &in_clip_f64_st(),
    );
    assert_bytes_eq("adeclip custom", &got, &fix_adeclip_custom());
    assert_text_eq(
        "adeclip custom log",
        log.as_deref().unwrap_or(""),
        include_str!("fixtures/f66_adeclip_custom_log.txt"),
    );
}

// ================================================================ aphasemeter

fn run_aphase(opts: &str, raw: &[u8]) -> (Vec<AVFrame>, Vec<u8>, Vec<AVFrame>) {
    let mut f = APhaseMeterFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLT, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut audio = Vec::new();
    let mut audio_frames = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLT, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => {
                audio.extend(audio_frame_to_packed(&o));
                audio_frames.push(o);
            }
            Err(-11) => {}
            Err(e) => panic!("aphasemeter error {e}"),
        }
        for o in f.take_pending() {
            audio.extend(audio_frame_to_packed(&o));
            audio_frames.push(o);
        }
    }
    for o in f.drain() {
        audio.extend(audio_frame_to_packed(&o));
        audio_frames.push(o);
    }
    let video = f.take_video();
    (video, audio, audio_frames)
}

#[test]
fn aphasemeter_default_video() {
    let (video, audio, _) = run_aphase("s=16x8", &in_f32_st());
    let mut got = Vec::new();
    for v in &video {
        got.extend(frame_to_raw(v));
    }
    assert_bytes_eq("aphasemeter default video", &got, &aphase_default());
    // out0 is the untouched audio passthrough
    assert_bytes_eq("aphasemeter audio passthrough", &audio, &in_f32_st());
}

#[test]
fn aphasemeter_custom_mpc() {
    let (video, _, _) = run_aphase("s=12x10:rc=5:gc=10:bc=3:mpc=red", &in_f32_st());
    let mut got = Vec::new();
    for v in &video {
        got.extend(frame_to_raw(v));
    }
    assert_bytes_eq("aphasemeter custom video", &got, &aphase_custom());
}

#[test]
fn aphasemeter_metadata_phases() {
    let (_, _, frames) = run_aphase("s=16x8", &in_f32_st());
    let mut lines = Vec::new();
    for fr in &frames {
        if let Some(md) = &fr.metadata {
            for e in md.entries() {
                if e.key == "lavfi.aphasemeter.phase" {
                    lines.push(format!("{}={}", e.key, e.value.as_deref().unwrap_or("")));
                }
            }
        }
    }
    let got = lines.join("\n") + "\n";
    assert_text_eq(
        "aphasemeter metadata",
        &got,
        include_str!("fixtures/f66_aphase_meta.txt"),
    );
}

#[test]
fn aphasemeter_phasing_mono() {
    let mut f = APhaseMeterFilter::parse("s=16x8:phasing=1:duration=0.001:video=0").unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLT, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut fr = frame_from_packed(&in_mono_st(), AV_SAMPLE_FMT_FLT, 2, 441);
    fr.pts = 0;
    let out = f.filter_frame(&link, fr).unwrap();
    let mut meta = Vec::new();
    if let Some(md) = &out.metadata {
        for e in md.entries() {
            meta.push(format!("{}={}", e.key, e.value.as_deref().unwrap_or("")));
        }
    }
    f.uninit();
    let got_meta = meta.join("\n") + "\n";
    let got_log = f.logs.join("\n") + "\n";
    assert_text_eq(
        "aphasemeter phasing meta",
        &got_meta,
        include_str!("fixtures/f66_aphase_phasing_meta.txt"),
    );
    assert_text_eq(
        "aphasemeter phasing log",
        &got_log,
        include_str!("fixtures/f66_aphase_phasing_log.txt"),
    );
}



#[test]
fn aphasemeter_phasing_antiphase() {
    let mut f =
        APhaseMeterFilter::parse("s=16x8:phasing=1:duration=0.001:tolerance=0.5:angle=100:video=0")
            .unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLT, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut fr = frame_from_packed(&in_antiphase_st(), AV_SAMPLE_FMT_FLT, 2, 441);
    fr.pts = 0;
    let out = f.filter_frame(&link, fr).unwrap();
    let mut meta = Vec::new();
    if let Some(md) = &out.metadata {
        for e in md.entries() {
            meta.push(format!("{}={}", e.key, e.value.as_deref().unwrap_or("")));
        }
    }
    f.uninit();
    let got_meta = meta.join("\n") + "\n";
    let got_log = f.logs.join("\n") + "\n";
    assert_text_eq(
        "aphasemeter antiphase meta",
        &got_meta,
        include_str!("fixtures/f66_aphase_antiphase_meta.txt"),
    );
    assert_text_eq(
        "aphasemeter antiphase log",
        &got_log,
        include_str!("fixtures/f66_aphase_antiphase_log.txt"),
    );
}

// ================================================================ showspectrum

fn run_showspectrum(opts: &str) -> Vec<u8> {
    force_cpu0();
    let mut f = ShowSpectrumFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&in_f32_st(), AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_raw(&o)),
            Err(-11) => {}
            Err(e) => panic!("showspectrum error {e}"),
        }
        for o in f.take_pending() {
            out.extend(frame_to_raw(&o));
        }
    }
    for o in f.drain() {
        out.extend(frame_to_raw(&o));
    }
    out
}

#[test]
fn showspectrum_default() {
    let got = run_showspectrum("s=8x16");
    assert_bytes_eq("showspectrum default", &got, &showspec_default());
}

#[test]
fn showspectrum_custom_scroll_phase() {
    let got = run_showspectrum(
        "s=8x8:slide=scroll:mode=separate:color=rainbow:scale=log:fscale=log:saturation=0.5:win_func=hamming:orientation=horizontal:overlap=0.5:gain=2:data=phase:rotation=0.25:start=1000:stop=8000:drange=80:limit=-5:opacity=0.5",
    );
    assert_bytes_eq("showspectrum custom", &got, &showspec_custom());
}

#[test]
fn showspectrum_fullframe_uphase() {
    let got = run_showspectrum(
        "s=8x8:slide=fullframe:mode=combined:color=intensity:scale=lin:fscale=lin:data=uphase:win_func=blackman:orientation=vertical:gain=2:rotation=-0.5:legend=0:drange=60:limit=-10:opacity=2",
    );
    assert_bytes_eq("showspectrum fullframe uphase", &got, &showspec_full_uphase());
}

#[test]
fn showspectrum_rscroll_cool_cbrt_fps() {
    let got = run_showspectrum(
        "s=8x8:slide=rscroll:color=cool:scale=cbrt:win_func=welch:orientation=vertical:fps=25",
    );
    assert_bytes_eq("showspectrum rscroll", &got, &showspec_rscroll());
}

#[test]
fn showspectrum_lreplace_terrain_4thrt() {
    let got = run_showspectrum(
        "s=8x8:slide=lreplace:color=terrain:scale=4thrt:win_func=tukey:orientation=vertical",
    );
    assert_bytes_eq("showspectrum lreplace", &got, &showspec_lreplace());
}

#[test]
fn showspectrum_legend_horizontal_fps1() {
    // horizontal orientation avoids the upstream vertical-drawtext overflow;
    // fps=1 throttles the 0.1 s input to one emitted frame.
    let got = run_showspectrum("s=8x8:orientation=horizontal:legend=1:fps=1");
    assert_bytes_eq("showspectrum legend", &got, &showspec_legend());
}

fn run_showspectrumpic(opts: &str, out_fmt: Option<i32>) -> Vec<u8> {
    force_cpu0();
    let mut f = ShowSpectrumFilter::parse_pic(opts).unwrap();
    if let Some(fmt) = out_fmt {
        f.out_format = Some(fmt);
    }
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&in_f32_st(), AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_raw(&o)),
            Err(-11) => {}
            Err(e) => panic!("showspectrumpic error {e}"),
        }
        for o in f.take_pending() {
            out.extend(frame_to_raw(&o));
        }
    }
    for o in f.drain() {
        out.extend(frame_to_raw(&o));
    }
    out
}

#[test]
fn showspectrumpic_default_legend() {
    let got = run_showspectrumpic("s=16x8:orientation=horizontal", None);
    assert_bytes_eq("showspectrumpic default", &got, &showspecpic_default());
}

#[test]
fn showspectrumpic_custom() {
    let got = run_showspectrumpic(
        "s=32x16:mode=separate:color=channel:scale=lin:fscale=log:saturation=0.5:win_func=blackman:orientation=horizontal:gain=2:legend=0:rotation=-0.5:start=1000:stop=10000:drange=80:limit=-5:opacity=0.5",
        None,
    );
    assert_bytes_eq("showspectrumpic custom", &got, &showspecpic_custom());
}

#[test]
fn showspectrumpic_yuva444p() {
    let got = run_showspectrumpic("s=8x8:legend=0", Some(rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P));
    assert_bytes_eq("showspectrumpic yuva444p", &got, &showspecpic_yuva());
}

#[test]
fn showspectrumpic_yuva444p_legend() {
    let got = run_showspectrumpic("s=16x8:orientation=horizontal", Some(rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P));
    assert_bytes_eq("showspectrumpic yuva444p legend", &got, &showspecpic_yuva_legend());
}
