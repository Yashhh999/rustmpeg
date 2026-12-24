//! Oracle differential for the filters67 filters (equalizer, bass, treble,
//! bandreject, allpass), all from `libavfilter/af_biquads.c`.
//!
//! Fixtures under `tests/fixtures/` (`f67_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w319_filters67`
//! from one `aevalsrc` expression (44100 Hz stereo, 0.1 s = 4410 samples):
//!
//! ```text
//! aevalsrc=0.5*sin(2*PI*440*t)+0.3*sin(2*PI*1234*t)|0.4*cos(2*PI*777*t)+0.2*sin(2*PI*3100*t):s=44100:d=0.1
//! ```
//!
//! Inputs were written with `aformat=sample_fmts=<fltp|s16|s32|dbl>:
//! channel_layouts=stereo` as `f32le`/`s16le`/`s32le`/`f64le`:
//! - `f67_in_fltp.hex` (35280 bytes), `f67_in_s16.hex` (17640 bytes),
//!   `f67_in_s32.hex` (35280 bytes), `f67_in_f64.hex` (70560 bytes).
//!
//! Every output was produced with the following shape (one explicit filter
//! per run, `-cpuflags 0 -filter_threads 1 -fps_mode passthrough`), e.g.:
//!
//! ```text
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:width_type=q:width=2:gain=6:mix=0.8:normalize=1" -f f32le -fps_mode passthrough out/eq_custom.raw
//! ```
//!
//! The exact 34 filter runs (input raw -> output raw format is the same in
//! each run):
//!
//! ```text
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer" -f f32le -fps_mode passthrough out/equalizer_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bass" -f f32le -fps_mode passthrough out/bass_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "treble" -f f32le -fps_mode passthrough out/treble_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bandreject" -f f32le -fps_mode passthrough out/bandreject_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "allpass" -f f32le -fps_mode passthrough out/allpass_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:width_type=q:width=2:gain=6:mix=0.8:normalize=1" -f f32le -fps_mode passthrough out/eq_custom.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bass=frequency=150:width_type=o:width=1.5:gain=-9:poles=1:mix=0.7:normalize=1" -f f32le -fps_mode passthrough out/bass_poles1.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "treble=frequency=3000:width_type=k:width=1:gain=6:poles=2:channels=FL" -f f32le -fps_mode passthrough out/treble_channels.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bandreject=frequency=1200:width_type=s:width=3:mix=0.9:transform=dii" -f f32le -fps_mode passthrough out/bandreject_slope.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "allpass=frequency=800:width_type=h:width=500:order=1:transform=tdi" -f f32le -fps_mode passthrough out/allpass_order1.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i in_s16.raw -af "equalizer=frequency=1000:gain=12:precision=s16" -f s16le -fps_mode passthrough out/eq_s16.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s32le -ar 44100 -ac 2 -i in_s32.raw -af "bass=frequency=120:gain=-6:precision=s32" -f s32le -fps_mode passthrough out/bass_s32.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f64le -ar 44100 -ac 2 -i in_f64.raw -af "treble=frequency=4000:gain=9:precision=f64" -f f64le -fps_mode passthrough out/treble_f64.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "allpass=frequency=2000:width=1.5:normalize=1:precision=f32" -f f32le -fps_mode passthrough out/allpass_f32.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i in_s16.raw -af "bandreject=frequency=900:width_type=o:width=1:precision=s16" -f s16le -fps_mode passthrough out/bandreject_s16.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:gain=6:transform=dii" -f f32le -fps_mode passthrough out/eq_dii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:gain=6:transform=tdi" -f f32le -fps_mode passthrough out/eq_tdi.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:gain=6:transform=tdii" -f f32le -fps_mode passthrough out/eq_tdii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:gain=6:transform=latt" -f f32le -fps_mode passthrough out/eq_latt.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:gain=6:transform=svf" -f f32le -fps_mode passthrough out/eq_svf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:gain=6:transform=zdf" -f f32le -fps_mode passthrough out/eq_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bass=frequency=200:gain=-9:poles=2:transform=zdf" -f f32le -fps_mode passthrough out/bass_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "treble=frequency=3000:gain=6:poles=2:transform=zdf" -f f32le -fps_mode passthrough out/treble_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bandreject=frequency=1000:transform=zdf" -f f32le -fps_mode passthrough out/bandreject_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "allpass=frequency=1500:transform=zdf" -f f32le -fps_mode passthrough out/allpass_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "treble=frequency=2000:gain=6:poles=1:width_type=s:width=2:mix=0.5" -f f32le -fps_mode passthrough out/treble_poles1.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:width_type=k:width=1.5:gain=-4:mix=0.25" -f f32le -fps_mode passthrough out/eq_khertz.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=1000:gain=6:blocksize=512" -f f32le -fps_mode passthrough out/eq_block512.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bandreject=frequency=800:width=1:blocksize=630" -f f32le -fps_mode passthrough out/bandreject_block630.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i in_s16.raw -af "equalizer=frequency=1000:gain=6:precision=s16:blocksize=256" -f s16le -fps_mode passthrough out/eq_block256_s16.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=0:gain=6" -f f32le -fps_mode passthrough out/eq_bypass.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bass=frequency=200:gain=9:channels=FR" -f f32le -fps_mode passthrough out/bass_channels_fr.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "allpass=frequency=1500:channels=bogus" -f f32le -fps_mode passthrough out/allpass_channels_bogus.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=1000:q:2:6:0.8" -f f32le -fps_mode passthrough out/eq_positional.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s32le -ar 44100 -ac 2 -i in_s32.raw -af "bass=frequency=120:gain=-6:precision=s32:blocksize=500" -f s32le -fps_mode passthrough out/bass_s32_block500.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f64le -ar 44100 -ac 2 -i in_f64.raw -af "treble=frequency=4000:gain=9:precision=f64:blocksize=1000" -f f64le -fps_mode passthrough out/treble_f64_block1000.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "bass=frequency=200:gain=9:channels=FR:blocksize=512" -f f32le -fps_mode passthrough out/bass_block_channels_fr.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i in_fltp.raw -af "equalizer=frequency=0:gain=6:blocksize=512" -f f32le -fps_mode passthrough out/eq_bypass_block512.raw
//! ```
//!
//! Every comparison is byte-exact over the full raw stream (planar audio is
//! packed back before comparing, like the raw muxer does; frame boundaries in
//! the Rust harness are 1024 samples, which does not change the byte stream
//! because the filter is sample-continuous and blocksize mode re-chunks).

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::filters67::{
    AllPassFilter, BandRejectFilter, BassFilter, EqualizerFilter, TrebleFilter,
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

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

// inputs
fixture!(in_fltp, "f67_in_fltp.hex");
fixture!(in_s16, "f67_in_s16.hex");
fixture!(in_s32, "f67_in_s32.hex");
fixture!(in_f64, "f67_in_f64.hex");
// defaults
fixture!(equalizer_default, "f67_equalizer_default.hex");
fixture!(bass_default, "f67_bass_default.hex");
fixture!(treble_default, "f67_treble_default.hex");
fixture!(bandreject_default, "f67_bandreject_default.hex");
fixture!(allpass_default, "f67_allpass_default.hex");
// custom options
fixture!(eq_custom, "f67_eq_custom.hex");
fixture!(bass_poles1, "f67_bass_poles1.hex");
fixture!(treble_channels, "f67_treble_channels.hex");
fixture!(bandreject_slope, "f67_bandreject_slope.hex");
fixture!(allpass_order1, "f67_allpass_order1.hex");
// formats / precision
fixture!(eq_s16, "f67_eq_s16.hex");
fixture!(bass_s32, "f67_bass_s32.hex");
fixture!(treble_f64, "f67_treble_f64.hex");
fixture!(allpass_f32, "f67_allpass_f32.hex");
fixture!(bandreject_s16, "f67_bandreject_s16.hex");
// transforms
fixture!(eq_dii, "f67_eq_dii.hex");
fixture!(eq_tdi, "f67_eq_tdi.hex");
fixture!(eq_tdii, "f67_eq_tdii.hex");
fixture!(eq_latt, "f67_eq_latt.hex");
fixture!(eq_svf, "f67_eq_svf.hex");
fixture!(eq_zdf, "f67_eq_zdf.hex");
// zdf per filter type
fixture!(bass_zdf, "f67_bass_zdf.hex");
fixture!(treble_zdf, "f67_treble_zdf.hex");
fixture!(bandreject_zdf, "f67_bandreject_zdf.hex");
fixture!(allpass_zdf, "f67_allpass_zdf.hex");
// extra option combinations
fixture!(treble_poles1, "f67_treble_poles1.hex");
fixture!(eq_khertz, "f67_eq_khertz.hex");
// blocksize
fixture!(eq_block512, "f67_eq_block512.hex");
fixture!(bandreject_block630, "f67_bandreject_block630.hex");
fixture!(eq_block256_s16, "f67_eq_block256_s16.hex");
// bypass / channels / positional
fixture!(eq_bypass, "f67_eq_bypass.hex");
fixture!(bass_channels_fr, "f67_bass_channels_fr.hex");
fixture!(allpass_channels_bogus, "f67_allpass_channels_bogus.hex");
fixture!(eq_positional, "f67_eq_positional.hex");
fixture!(bass_s32_block500, "f67_bass_s32_block500.hex");
fixture!(treble_f64_block1000, "f67_treble_f64_block1000.hex");
fixture!(bass_block_channels_fr, "f67_bass_block_channels_fr.hex");
fixture!(eq_bypass_block512, "f67_eq_bypass_block512.hex");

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

macro_rules! run_case {
    ($ty:ident, $opts:expr, $raw:expr, $fmt:expr, $ch:expr) => {{
        let mut f = $ty::parse($opts).unwrap();
        let link = audio_link($fmt, $ch, if $ch == 1 { MONO } else { STEREO }, SR);
        f.configure(&link).unwrap();
        let mut out = Vec::new();
        for fr in split_frames($raw, $fmt, $ch, FRAME_NS) {
            match f.filter_frame(&link, fr) {
                Ok(o) => out.extend(audio_frame_to_packed(&o)),
                Err(-11) => {}
                Err(e) => panic!("filter error {e}"),
            }
            for o in f.take_pending() {
                out.extend(audio_frame_to_packed(&o));
            }
        }
        for o in f.drain() {
            out.extend(audio_frame_to_packed(&o));
        }
        out
    }};
}

// =============================================================== defaults

#[test]
fn check_equalizer_default() {
    let got = run_case!(EqualizerFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("equalizer default", &got, &equalizer_default());
}

#[test]
fn check_bass_default() {
    let got = run_case!(BassFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bass default", &got, &bass_default());
}

#[test]
fn check_treble_default() {
    let got = run_case!(TrebleFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("treble default", &got, &treble_default());
}

#[test]
fn check_bandreject_default() {
    let got = run_case!(BandRejectFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bandreject default", &got, &bandreject_default());
}

#[test]
fn check_allpass_default() {
    let got = run_case!(AllPassFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("allpass default", &got, &allpass_default());
}

// =============================================================== custom

#[test]
fn check_eq_custom() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:width_type=q:width=2:gain=6:mix=0.8:normalize=1",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer custom", &got, &eq_custom());
}

#[test]
fn check_bass_poles1() {
    let got = run_case!(
        BassFilter,
        "frequency=150:width_type=o:width=1.5:gain=-9:poles=1:mix=0.7:normalize=1",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("bass poles=1", &got, &bass_poles1());
}

#[test]
fn check_treble_channels() {
    let got = run_case!(
        TrebleFilter,
        "frequency=3000:width_type=k:width=1:gain=6:poles=2:channels=FL",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("treble channels=FL", &got, &treble_channels());
}

#[test]
fn check_bandreject_slope() {
    let got = run_case!(
        BandRejectFilter,
        "frequency=1200:width_type=s:width=3:mix=0.9:transform=dii",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("bandreject slope", &got, &bandreject_slope());
}

#[test]
fn check_allpass_order1() {
    let got = run_case!(
        AllPassFilter,
        "frequency=800:width_type=h:width=500:order=1:transform=tdi",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("allpass order=1", &got, &allpass_order1());
}

// =============================================================== formats

#[test]
fn check_eq_s16() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=12:precision=s16",
        &in_s16(),
        AV_SAMPLE_FMT_S16P,
        2
    );
    assert_bytes_eq("equalizer s16", &got, &eq_s16());
}

#[test]
fn check_bass_s32() {
    let got = run_case!(
        BassFilter,
        "frequency=120:gain=-6:precision=s32",
        &in_s32(),
        AV_SAMPLE_FMT_S32P,
        2
    );
    assert_bytes_eq("bass s32", &got, &bass_s32());
}

#[test]
fn check_treble_f64() {
    let got = run_case!(
        TrebleFilter,
        "frequency=4000:gain=9:precision=f64",
        &in_f64(),
        AV_SAMPLE_FMT_DBLP,
        2
    );
    assert_bytes_eq("treble f64", &got, &treble_f64());
}

#[test]
fn check_allpass_f32() {
    let got = run_case!(
        AllPassFilter,
        "frequency=2000:width=1.5:normalize=1:precision=f32",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("allpass f32", &got, &allpass_f32());
}

#[test]
fn check_bandreject_s16() {
    let got = run_case!(
        BandRejectFilter,
        "frequency=900:width_type=o:width=1:precision=s16",
        &in_s16(),
        AV_SAMPLE_FMT_S16P,
        2
    );
    assert_bytes_eq("bandreject s16", &got, &bandreject_s16());
}

// =============================================================== transforms

#[test]
fn check_eq_dii() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=6:transform=dii",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer dii", &got, &eq_dii());
}

#[test]
fn check_eq_tdi() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=6:transform=tdi",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer tdi", &got, &eq_tdi());
}

#[test]
fn check_eq_tdii() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=6:transform=tdii",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer tdii", &got, &eq_tdii());
}

#[test]
fn check_eq_latt() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=6:transform=latt",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer latt", &got, &eq_latt());
}

#[test]
fn check_eq_svf() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=6:transform=svf",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer svf", &got, &eq_svf());
}

#[test]
fn check_eq_zdf() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=6:transform=zdf",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer zdf", &got, &eq_zdf());
}

// =============================================================== zdf per type

#[test]
fn check_bass_zdf() {
    let got = run_case!(
        BassFilter,
        "frequency=200:gain=-9:poles=2:transform=zdf",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("bass zdf", &got, &bass_zdf());
}

#[test]
fn check_treble_zdf() {
    let got = run_case!(
        TrebleFilter,
        "frequency=3000:gain=6:poles=2:transform=zdf",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("treble zdf", &got, &treble_zdf());
}

#[test]
fn check_bandreject_zdf() {
    let got = run_case!(
        BandRejectFilter,
        "frequency=1000:transform=zdf",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("bandreject zdf", &got, &bandreject_zdf());
}

#[test]
fn check_allpass_zdf() {
    let got = run_case!(
        AllPassFilter,
        "frequency=1500:transform=zdf",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("allpass zdf", &got, &allpass_zdf());
}

// =============================================================== extra options

#[test]
fn check_treble_poles1() {
    let got = run_case!(
        TrebleFilter,
        "frequency=2000:gain=6:poles=1:width_type=s:width=2:mix=0.5",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("treble poles=1", &got, &treble_poles1());
}

#[test]
fn check_eq_khertz() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:width_type=k:width=1.5:gain=-4:mix=0.25",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer khertz", &got, &eq_khertz());
}

// =============================================================== blocksize

#[test]
fn check_eq_block512() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=6:blocksize=512",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer blocksize=512", &got, &eq_block512());
}

#[test]
fn check_bandreject_block630() {
    let got = run_case!(
        BandRejectFilter,
        "frequency=800:width=1:blocksize=630",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("bandreject blocksize=630", &got, &bandreject_block630());
}

#[test]
fn check_eq_block256_s16() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=1000:gain=6:precision=s16:blocksize=256",
        &in_s16(),
        AV_SAMPLE_FMT_S16P,
        2
    );
    assert_bytes_eq("equalizer s16 blocksize=256", &got, &eq_block256_s16());
}

// =============================================================== bypass/channels

#[test]
fn check_eq_bypass() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=0:gain=6",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer bypass", &got, &eq_bypass());
}

#[test]
fn check_bass_channels_fr() {
    let got = run_case!(
        BassFilter,
        "frequency=200:gain=9:channels=FR",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("bass channels=FR", &got, &bass_channels_fr());
}

#[test]
fn check_allpass_channels_bogus() {
    let got = run_case!(
        AllPassFilter,
        "frequency=1500:channels=bogus",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq(
        "allpass channels=bogus",
        &got,
        &allpass_channels_bogus(),
    );
}

#[test]
fn check_eq_positional() {
    let got = run_case!(
        EqualizerFilter,
        "1000:q:2:6:0.8",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer positional", &got, &eq_positional());
}

#[test]
fn check_bass_s32_block500() {
    let got = run_case!(
        BassFilter,
        "frequency=120:gain=-6:precision=s32:blocksize=500",
        &in_s32(),
        AV_SAMPLE_FMT_S32P,
        2
    );
    assert_bytes_eq("bass s32 blocksize=500", &got, &bass_s32_block500());
}

#[test]
fn check_treble_f64_block1000() {
    let got = run_case!(
        TrebleFilter,
        "frequency=4000:gain=9:precision=f64:blocksize=1000",
        &in_f64(),
        AV_SAMPLE_FMT_DBLP,
        2
    );
    assert_bytes_eq("treble f64 blocksize=1000", &got, &treble_f64_block1000());
}

#[test]
fn check_bass_block_channels_fr() {
    let got = run_case!(
        BassFilter,
        "frequency=200:gain=9:channels=FR:blocksize=512",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq(
        "bass channels=FR blocksize=512",
        &got,
        &bass_block_channels_fr(),
    );
}

#[test]
fn check_eq_bypass_block512() {
    let got = run_case!(
        EqualizerFilter,
        "frequency=0:gain=6:blocksize=512",
        &in_fltp(),
        AV_SAMPLE_FMT_FLTP,
        2
    );
    assert_bytes_eq("equalizer bypass blocksize=512", &got, &eq_bypass_block512());
}
