//! Oracle differential for the filters60 filters (silenceremove,
//! speechnorm, hdcd, abitscope, a3dscope).
//!
//! Fixtures under `tests/fixtures/` (`f60_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w205_filters60`
//! from `aevalsrc` expressions (44100 Hz stereo/mono unless noted, 0.32 s),
//! every run with `-cpuflags 0 -filter_threads 1 -fps_mode passthrough`. The
//! filter runs re-read the packed raw input (`-f f32le/s16le/s32le`) so the
//! Rust harness replays exactly the same samples as 1024-sample frames (the
//! default `aevalsrc` framing). Audio-to-video runs use
//! `-filter_complex "[0:a]aresample=out_sample_fmt=fltp,<filter>[v]" -map [v]
//! -f rawvideo -pix_fmt rgba`.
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

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters60::{
    A3dScopeFilter, ABitScopeFilter, HDCDFilter, SR_D_PEAK, SR_T_ALL, SR_T_ANY,
    SilenceRemoveFilter, SpeechNormFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO};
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

// ------------------------------------------------------------------ inputs

const SR: i32 = 44100;
const FRAME_NS: usize = 1024;

fn in_fltp() -> Vec<u8> {
    unhex(include_str!("fixtures/f60_in_fltp.hex"))
}
fn in_mono_fltp() -> Vec<u8> {
    unhex(include_str!("fixtures/f60_in_mono_fltp.hex"))
}

fn audio_link(fmt: i32, ch: usize, layout: u64) -> Link {
    audio_link_rate(fmt, ch, layout, SR)
}

fn audio_link_rate(fmt: i32, ch: usize, layout: u64, rate: i32) -> Link {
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

/// Push a whole stream through a [`FilterInstance`] and pack the output.
fn run_filter(f: &mut dyn FilterInstance, link: &Link, frames: Vec<AVFrame>) -> Vec<u8> {
    f.configure(link).unwrap();
    let mut out = Vec::new();
    for fr in frames {
        match f.filter_frame(link, fr) {
            Ok(o) => out.extend(frame_to_packed(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    out
}

/// Serialize a frame back to packed (interleaved) little-endian samples.
fn frame_to_packed(f: &AVFrame) -> Vec<u8> {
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
        let p = f.plane(0);
        p[..ns * ch * bps].to_vec()
    }
}

/// Concatenate the visible rows of an RGBA frame.
fn frame_to_video(f: &AVFrame) -> Vec<u8> {
    let row = f.width.max(0) as usize * 4;
    let h = f.height.max(0) as usize;
    let p = f.plane(0);
    let ls = f.linesize[0].max(0) as usize;
    let mut out = Vec::with_capacity(row * h);
    for y in 0..h {
        out.extend_from_slice(&p[y * ls..y * ls + row]);
    }
    out
}

// =============================================================== abitscope

fn run_abitscope(raw: &[u8], ch: usize, opts: &str) -> Vec<u8> {
    let mut f = ABitScopeFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, ch, if ch == 1 { 4 } else { 3 });
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLTP, ch, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_video(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(frame_to_video(&o));
    }
    out
}

#[test]
fn abitscope_oracle() {
    assert_bytes_eq(
        "abitscope default",
        &run_abitscope(&in_fltp(), 2, "s=64x48:r=25"),
        &unhex(include_str!("fixtures/f60_ab_default.hex")),
    );
    assert_bytes_eq(
        "abitscope small",
        &run_abitscope(&in_fltp(), 2, "s=32x16:r=10:colors=red|green"),
        &unhex(include_str!("fixtures/f60_ab_small.hex")),
    );
    assert_bytes_eq(
        "abitscope trace",
        &run_abitscope(&in_fltp(), 2, "m=trace:s=64x48:r=25"),
        &unhex(include_str!("fixtures/f60_ab_trace.hex")),
    );
    assert_bytes_eq(
        "abitscope mono",
        &run_abitscope(&in_mono_fltp(), 1, "s=64x48:r=25"),
        &unhex(include_str!("fixtures/f60_ab_mono.hex")),
    );
}

#[test]
fn abitscope_options() {
    let f = ABitScopeFilter::parse("").unwrap();
    assert_eq!((f.w, f.h), (1024, 256));
    assert_eq!(f.frame_rate, AVRational::new(25, 1));
    assert_eq!(f.mode, 0);
    let f = ABitScopeFilter::parse("12.5:32x16:red|blue:trace").unwrap();
    assert_eq!((f.w, f.h), (32, 16));
    assert_eq!(f.frame_rate, AVRational::new(25, 2));
    assert_eq!(f.mode, 1);
    assert!(ABitScopeFilter::parse("bogus=1").is_err());
    assert!(ABitScopeFilter::parse("s=notasize").is_err());
}

// ================================================================ a3dscope

fn run_a3dscope(raw: &[u8], ch: usize, opts: &str) -> Vec<u8> {
    let mut f = A3dScopeFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, ch, if ch == 1 { 4 } else { 3 });
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLTP, ch, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_video(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(frame_to_video(&o));
    }
    out
}

#[test]
fn a3dscope_oracle() {
    assert_bytes_eq(
        "a3dscope default",
        &run_a3dscope(&in_fltp(), 2, "s=64x48:r=25"),
        &unhex(include_str!("fixtures/f60_ad_default.hex")),
    );
    assert_bytes_eq(
        "a3dscope view",
        &run_a3dscope(&in_fltp(), 2, "s=32x32:fov=60:roll=10:pitch=20:yaw=30:r=25"),
        &unhex(include_str!("fixtures/f60_ad_view.hex")),
    );
    assert_bytes_eq(
        "a3dscope zoom",
        &run_a3dscope(
            &in_fltp(),
            2,
            "s=64x48:xzoom=2:yzoom=0.5:zzoom=1.5:xpos=10:ypos=-5:zpos=3:length=5:r=25",
        ),
        &unhex(include_str!("fixtures/f60_ad_zoom.hex")),
    );
}

#[test]
fn a3dscope_options() {
    let f = A3dScopeFilter::parse("").unwrap();
    assert_eq!((f.w, f.h), (1280, 720));
    assert_eq!(f.size, 15);
    assert_eq!(f.fov, 90.0);
    let f = A3dScopeFilter::parse("25:320x240:60:10:20:30:2:0.5:1.5:10:-5:3:5").unwrap();
    assert_eq!((f.w, f.h), (320, 240));
    assert_eq!((f.fov, f.roll, f.pitch, f.yaw), (60.0, 10.0, 20.0, 30.0));
    assert_eq!(f.zoom, [2.0, 0.5, 1.5]);
    assert_eq!(f.eye, [10.0, -5.0, 3.0]);
    assert_eq!(f.size, 5);
    assert!(A3dScopeFilter::parse("fov=200").is_err());
    assert!(A3dScopeFilter::parse("length=0").is_err());
    assert!(A3dScopeFilter::parse("bogus=1").is_err());
}

// ============================================================ silenceremove

fn in_sil_flt() -> Vec<u8> {
    unhex(include_str!("fixtures/f60_in_sil_flt.hex"))
}

fn run_silenceremove(opts: &str) -> Vec<u8> {
    let mut f = SilenceRemoveFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLT, 2, 3);
    run_filter(
        &mut *f,
        &link,
        split_frames(&in_sil_flt(), AV_SAMPLE_FMT_FLT, 2, FRAME_NS),
    )
}

#[test]
fn silenceremove_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f60_sr_default.hex")),
        (
            "start1",
            "start_periods=1:start_duration=0.01:start_threshold=0.01",
            include_str!("fixtures/f60_sr_start1.hex"),
        ),
        (
            "start2",
            "start_periods=2:start_duration=0.005:start_threshold=0.02:start_silence=0.01",
            include_str!("fixtures/f60_sr_start2.hex"),
        ),
        (
            "stop1",
            "stop_periods=1:stop_duration=0.01:stop_threshold=0.01",
            include_str!("fixtures/f60_sr_stop1.hex"),
        ),
        (
            "restart",
            "stop_periods=-1:stop_duration=0.005:stop_threshold=0.01",
            include_str!("fixtures/f60_sr_restart.hex"),
        ),
        (
            "both",
            "start_periods=1:start_duration=0.005:start_threshold=0.02:stop_periods=1:stop_duration=0.005:stop_threshold=0.02",
            include_str!("fixtures/f60_sr_both.hex"),
        ),
        (
            "peak",
            "start_periods=1:start_threshold=0.05:detection=peak",
            include_str!("fixtures/f60_sr_peak.hex"),
        ),
        (
            "median",
            "stop_periods=1:stop_threshold=0.05:detection=median",
            include_str!("fixtures/f60_sr_median.hex"),
        ),
        (
            "ptp",
            "stop_periods=1:stop_threshold=0.05:detection=ptp",
            include_str!("fixtures/f60_sr_ptp.hex"),
        ),
        (
            "avg",
            "start_periods=1:start_threshold=0.02:detection=avg",
            include_str!("fixtures/f60_sr_avg.hex"),
        ),
        (
            "dev",
            "stop_periods=1:stop_threshold=0.02:detection=dev",
            include_str!("fixtures/f60_sr_dev.hex"),
        ),
        (
            "all",
            "start_periods=1:start_threshold=0.02:start_mode=all:stop_periods=1:stop_threshold=0.02:stop_mode=any",
            include_str!("fixtures/f60_sr_all.hex"),
        ),
        (
            "copy",
            "start_periods=1:start_threshold=0.02:timestamp=copy",
            include_str!("fixtures/f60_sr_copy.hex"),
        ),
        (
            "window",
            "start_periods=1:start_threshold=0.02:window=0.01",
            include_str!("fixtures/f60_sr_window.hex"),
        ),
    ];
    for (name, opts, want) in cases {
        let got = run_silenceremove(opts);
        assert_bytes_eq(name, &got, &unhex(want));
    }
}

#[test]
fn silenceremove_options() {
    assert!(SilenceRemoveFilter::parse("start_periods=9001").is_err());
    assert!(SilenceRemoveFilter::parse("stop_periods=-9001").is_err());
    assert!(SilenceRemoveFilter::parse("start_mode=bogus").is_err());
    assert!(SilenceRemoveFilter::parse("detection=7").is_err());
    assert!(SilenceRemoveFilter::parse("timestamp=2").is_err());
    assert!(SilenceRemoveFilter::parse("bogus=1").is_err());
    let f =
        SilenceRemoveFilter::parse("1:0.01:0.02:0.003:all:2:0.004:0.05:0.006:any:peak").unwrap();
    assert_eq!(f.start_periods, 1);
    assert_eq!(f.start_mode, SR_T_ALL);
    assert_eq!(f.stop_periods, 2);
    assert_eq!(f.stop_mode, SR_T_ANY);
    assert_eq!(f.detection, SR_D_PEAK);
    assert!(f.restart == false);
    let f = SilenceRemoveFilter::parse("stop_periods=-2").unwrap();
    assert_eq!(f.stop_periods, 2);
    assert!(f.restart);
}

// =============================================================== speechnorm

fn run_speechnorm(raw: &[u8], ch: usize, opts: &str) -> Vec<u8> {
    let mut f = SpeechNormFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, ch, if ch == 1 { 4 } else { 3 });
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    // The oracle chain is `aresample=out_sample_fmt=fltp,speechnorm`, and
    // aresample hands the filter 4096-sample frames (the last one short).
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLTP, ch, 4096) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_packed(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    for o in f.drain() {
        out.extend(frame_to_packed(&o));
    }
    out
}

#[test]
fn speechnorm_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f60_sn_default.hex")),
        ("peak", "peak=0.5", include_str!("fixtures/f60_sn_peak.hex")),
        (
            "expcomp",
            "expansion=3:compression=4",
            include_str!("fixtures/f60_sn_expcomp.hex"),
        ),
        (
            "thr",
            "threshold=0.1:raise=0.01:fall=0.01",
            include_str!("fixtures/f60_sn_thr.hex"),
        ),
        ("link", "link=1", include_str!("fixtures/f60_sn_link.hex")),
        (
            "invert",
            "invert=1",
            include_str!("fixtures/f60_sn_invert.hex"),
        ),
        ("rms", "rms=0.2", include_str!("fixtures/f60_sn_rms.hex")),
        ("ch", "channels=FL", include_str!("fixtures/f60_sn_ch.hex")),
        (
            "all",
            "p=0.8:e=5:c=10:t=0.05:r=0.002:f=0.003:m=0.1:l=1:i=1",
            include_str!("fixtures/f60_sn_all.hex"),
        ),
    ];
    for (name, opts, want) in cases {
        let got = run_speechnorm(&in_fltp(), 2, opts);
        assert_bytes_eq(name, &got, &unhex(want));
    }
    let got = run_speechnorm(&in_mono_fltp(), 1, "");
    assert_bytes_eq(
        "mono",
        &got,
        &unhex(include_str!("fixtures/f60_sn_mono.hex")),
    );
}

#[test]
fn speechnorm_options() {
    assert!(SpeechNormFilter::parse("peak=2").is_err());
    assert!(SpeechNormFilter::parse("expansion=0.5").is_err());
    assert!(SpeechNormFilter::parse("compression=51").is_err());
    assert!(SpeechNormFilter::parse("rms=1.1").is_err());
    assert!(SpeechNormFilter::parse("invert=2").is_err());
    assert!(SpeechNormFilter::parse("bogus=1").is_err());
    let f = SpeechNormFilter::parse("0.5:3:4:0.1:0.01:0.02:FL:1:1:0.2").unwrap();
    assert_eq!(f.peak_value, 0.5);
    assert_eq!(f.max_expansion, 3.0);
    assert_eq!(f.max_compression, 4.0);
    assert_eq!(f.threshold_value, 0.1);
    assert_eq!(f.raise_amount, 0.01);
    assert_eq!(f.fall_amount, 0.02);
    assert_eq!(f.ch_layout_str, "FL");
    assert!(f.invert);
    assert!(f.link);
    assert_eq!(f.rms_value, 0.2);
}
// ==================================================================== hdcd

fn in_s16() -> Vec<u8> {
    unhex(include_str!("fixtures/f60_in_s16.hex"))
}
fn in_s32() -> Vec<u8> {
    unhex(include_str!("fixtures/f60_in_s32.hex"))
}
fn in_mono_s16() -> Vec<u8> {
    unhex(include_str!("fixtures/f60_in_mono_s16.hex"))
}
fn in_s16_48k() -> Vec<u8> {
    unhex(include_str!("fixtures/f60_in_s16_48k.hex"))
}

/// Run `hdcd` over a packed input stream, feeding `in_fmt` frames (the input
/// is de-interleaved when the format is planar) and packing the S32 output.
fn run_hdcd(raw: &[u8], in_fmt: i32, ch: usize, rate: i32, opts: &str) -> (Vec<u8>, Vec<String>) {
    let mut f = HDCDFilter::parse(opts).unwrap();
    let link = audio_link_rate(in_fmt, ch, if ch == 1 { 4 } else { 3 }, rate);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, in_fmt, ch, FRAME_NS) {
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_packed(&o)),
            Err(-11) => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    let lines = f.log_lines();
    (out, lines)
}

#[test]
fn hdcd_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f60_hd_default.hex")),
        (
            "nostereo",
            "process_stereo=0",
            include_str!("fixtures/f60_hd_nostereo.hex"),
        ),
        (
            "forcepe",
            "force_pe=1",
            include_str!("fixtures/f60_hd_forcepe.hex"),
        ),
        ("cdt", "cdt_ms=500", include_str!("fixtures/f60_hd_cdt.hex")),
    ];
    for (name, opts, want) in cases {
        let (got, lines) = run_hdcd(&in_s16(), AV_SAMPLE_FMT_S16, 2, SR, opts);
        assert_bytes_eq(name, &got, &unhex(want));
        assert_eq!(lines.last().unwrap(), "HDCD detected: no", "{name}: log");
    }
    // 20/24-bit decoding from S32 input.
    let (got, _) = run_hdcd(&in_s32(), AV_SAMPLE_FMT_S32, 2, SR, "bits_per_sample=20");
    assert_bytes_eq("b20", &got, &unhex(include_str!("fixtures/f60_hd_b20.hex")));
    let (got, _) = run_hdcd(&in_s32(), AV_SAMPLE_FMT_S32, 2, SR, "bits_per_sample=24");
    assert_bytes_eq("b24", &got, &unhex(include_str!("fixtures/f60_hd_b24.hex")));
    // Mono, and 48 kHz.
    let (got, _) = run_hdcd(&in_mono_s16(), AV_SAMPLE_FMT_S16, 1, SR, "");
    assert_bytes_eq(
        "mono",
        &got,
        &unhex(include_str!("fixtures/f60_hd_mono.hex")),
    );
    let (got, _) = run_hdcd(&in_s16_48k(), AV_SAMPLE_FMT_S16, 2, 48000, "");
    assert_bytes_eq("48k", &got, &unhex(include_str!("fixtures/f60_hd_48k.hex")));
}

#[test]
fn hdcd_planar_inputs_match_packed() {
    // S16P/S32P read the same samples; the packed oracle output is the
    // reference for both (the raw muxer only sees the S32 output).
    let (packed, _) = run_hdcd(&in_s16(), AV_SAMPLE_FMT_S16, 2, SR, "");
    let (planar, _) = run_hdcd(&in_s16(), AV_SAMPLE_FMT_S16P, 2, SR, "");
    assert_bytes_eq("s16p", &planar, &packed);
    let (packed, _) = run_hdcd(&in_s32(), AV_SAMPLE_FMT_S32, 2, SR, "");
    let (planar, _) = run_hdcd(&in_s32(), AV_SAMPLE_FMT_S32P, 2, SR, "");
    assert_bytes_eq("s32p", &planar, &packed);
}

#[test]
fn hdcd_options() {
    assert!(HDCDFilter::parse("cdt_ms=99").is_err());
    assert!(HDCDFilter::parse("cdt_ms=60001").is_err());
    assert!(HDCDFilter::parse("bits_per_sample=15").is_err());
    assert!(HDCDFilter::parse("bits_per_sample=25").is_err());
    assert!(HDCDFilter::parse("bits_per_sample=17").is_ok());
    assert!(HDCDFilter::parse("analyze_mode=5").is_err());
    assert!(HDCDFilter::parse("bogus=1").is_err());
    let f = HDCDFilter::parse("0:0:500:1:lle:20").unwrap();
    assert!(!f.disable_autoconvert);
    assert!(!f.process_stereo);
    assert_eq!(f.cdt_ms, 500);
    assert!(f.force_pe);
    assert_eq!(f.analyze_mode, 1);
    assert_eq!(f.bits_per_sample, 20);
    // The filter only accepts mono/stereo at the advertised rates and the
    // four integer sample formats.
    let mut f = HDCDFilter::parse("").unwrap();
    assert!(f.configure(&audio_link(AV_SAMPLE_FMT_FLT, 2, 3)).is_err());
    assert!(f.configure(&audio_link(AV_SAMPLE_FMT_S16, 3, 7)).is_err());
    // bits_per_sample falls back to 16 for S16 input.
    let f2 = HDCDFilter::parse("bits_per_sample=20").unwrap();
    let mut f2 = f2;
    f2.configure(&audio_link(AV_SAMPLE_FMT_S16, 2, 3)).unwrap();
    assert_eq!(f2.bits_per_sample, 16);
}
