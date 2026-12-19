//! Oracle differential for the filters59 filters (acopy, ashowinfo,
//! replaygain, astats, anlmdn).
//!
//! Fixtures under `tests/fixtures/` (`f59_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w190_filters59`
//! from `aevalsrc` stereo/mono expressions (44100 Hz, 0.05 s = 2205
//! samples), every run with `-cpuflags 0 -filter_threads 1 -fps_mode
//! passthrough` and an explicit chain
//! `aformat=sample_fmts=<fmt>:channel_layouts=<layout>,<filter>[=<opts>]`.
//! The packed raw streams are replayed as 1024-sample frames (the default
//! `aevalsrc` framing).
//!
//! Every audio comparison is byte-exact over the full raw stream (planar
//! output is packed back before comparing, like the raw muxer does). The
//! metadata filters (`ashowinfo`, `replaygain`, `astats`) additionally
//! compare the exact `av_log` text without the ffmpeg log prefix.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters59::{
    ACopyFilter, ANLMDNFilter, AShowInfoFilter, AStatsFilter, ReplayGainFilter,
    ANLMDN_MODE_NOISE, ANLMDN_MODE_OUT,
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
    assert_eq!(got.len(), want.len(), "{name}: output length");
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

fn in_flt() -> Vec<u8> {
    unhex(include_str!("fixtures/f59_in_flt.hex"))
}
fn in_s16() -> Vec<u8> {
    unhex(include_str!("fixtures/f59_in_s16.hex"))
}
fn in_dbl() -> Vec<u8> {
    unhex(include_str!("fixtures/f59_in_dbl.hex"))
}
fn in_s32() -> Vec<u8> {
    unhex(include_str!("fixtures/f59_in_s32.hex"))
}
fn in_mono_flt() -> Vec<u8> {
    unhex(include_str!("fixtures/f59_in_mono_flt.hex"))
}
fn in_mono_s16() -> Vec<u8> {
    unhex(include_str!("fixtures/f59_in_mono_s16.hex"))
}
fn in_mono_dbl() -> Vec<u8> {
    unhex(include_str!("fixtures/f59_in_mono_dbl.hex"))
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
        let o = f.filter_frame(link, fr).unwrap();
        out.extend(frame_to_packed(&o));
    }
    out
}

// =================================================================== acopy

fn run_acopy(raw: &[u8], fmt: i32, ch: usize) -> Vec<u8> {
    let mut f = ACopyFilter::parse("").unwrap();
    let link = audio_link(fmt, ch, if ch == 1 { 4 } else { 3 });
    run_filter(&mut *f, &link, split_frames(raw, fmt, ch, FRAME_NS))
}

#[test]
fn acopy_oracle() {
    // fltp: the output must keep the planar format and every sample.
    let mut f = ACopyFilter::parse("").unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3);
    let frames = split_frames(&in_flt(), AV_SAMPLE_FMT_FLTP, 2, FRAME_NS);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in frames {
        let o = f.filter_frame(&link, fr).unwrap();
        assert_eq!(o.format, AV_SAMPLE_FMT_FLTP);
        out.extend(frame_to_packed(&o));
    }
    assert_bytes_eq(
        "acopy fltp",
        &out,
        &unhex(include_str!("fixtures/f59_acopy_fltp.hex")),
    );

    assert_bytes_eq(
        "acopy s16",
        &run_acopy(&in_s16(), AV_SAMPLE_FMT_S16, 2),
        &unhex(include_str!("fixtures/f59_acopy_s16.hex")),
    );
    assert_bytes_eq(
        "acopy mono dbl",
        &run_acopy(&in_mono_dbl(), AV_SAMPLE_FMT_DBL, 1),
        &unhex(include_str!("fixtures/f59_acopy_mono_dbl.hex")),
    );
}

#[test]
fn acopy_rejects_options() {
    assert!(ACopyFilter::parse("foo=1").is_err());
}

// =============================================================== ashowinfo

const SI_FLTP: &[&str] = &[
    "n:0 pts:0 pts_time:0 fmt:fltp channels:2 chlayout:stereo rate:44100 nb_samples:1024 checksum:59870A09 plane_checksums: [ 6DE5E071 092A2989 ]",
    "n:1 pts:1024 pts_time:0.02322 fmt:fltp channels:2 chlayout:stereo rate:44100 nb_samples:1024 checksum:78A6053D plane_checksums: [ DCF6DA0E EF232B20 ]",
    "n:2 pts:2048 pts_time:0.0464399 fmt:fltp channels:2 chlayout:stereo rate:44100 nb_samples:157 checksum:FAB67BFD plane_checksums: [ 47733EB3 DB213D4A ]",
];

const SI_MONO_S16: &[&str] = &[
    "n:0 pts:0 pts_time:0 fmt:s16 channels:1 chlayout:mono rate:44100 nb_samples:1024 checksum:9A64EA8A plane_checksums: [ 9A64EA8A ]",
    "n:1 pts:1024 pts_time:0.02322 fmt:s16 channels:1 chlayout:mono rate:44100 nb_samples:1024 checksum:9F20E773 plane_checksums: [ 9F20E773 ]",
    "n:2 pts:2048 pts_time:0.0464399 fmt:s16 channels:1 chlayout:mono rate:44100 nb_samples:157 checksum:6632AE41 plane_checksums: [ 6632AE41 ]",
];

const SI_DBL: &[&str] = &[
    "n:0 pts:0 pts_time:0 fmt:dbl channels:2 chlayout:stereo rate:44100 nb_samples:1024 checksum:5FC987F1 plane_checksums: [ 5FC987F1 ]",
    "n:1 pts:1024 pts_time:0.02322 fmt:dbl channels:2 chlayout:stereo rate:44100 nb_samples:1024 checksum:A8236778 plane_checksums: [ A8236778 ]",
    "n:2 pts:2048 pts_time:0.0464399 fmt:dbl channels:2 chlayout:stereo rate:44100 nb_samples:157 checksum:34BE4EB5 plane_checksums: [ 34BE4EB5 ]",
];

fn run_ashowinfo(raw: &[u8], fmt: i32, ch: usize) -> (Vec<u8>, Vec<String>) {
    let mut f = AShowInfoFilter::parse("").unwrap();
    let link = audio_link(fmt, ch, if ch == 1 { 4 } else { 3 });
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    let mut lines = Vec::new();
    for fr in split_frames(raw, fmt, ch, FRAME_NS) {
        let o = f.filter_frame(&link, fr).unwrap();
        out.extend(frame_to_packed(&o));
        lines.extend(f.report().iter().cloned());
    }
    (out, lines)
}

fn expect_lines(name: &str, got: &[String], want: &[&str]) {
    assert_eq!(got.len(), want.len(), "{name}: line count {got:?}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g, w, "{name}: log line");
    }
}

#[test]
fn ashowinfo_oracle() {
    let (out, lines) = run_ashowinfo(&in_flt(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq(
        "ashowinfo fltp",
        &out,
        &unhex(include_str!("fixtures/f59_si_fltp.hex")),
    );
    expect_lines("ashowinfo fltp", &lines, SI_FLTP);

    let (out, lines) = run_ashowinfo(&in_mono_s16(), AV_SAMPLE_FMT_S16, 1);
    assert_bytes_eq(
        "ashowinfo mono s16",
        &out,
        &unhex(include_str!("fixtures/f59_si_mono_s16.hex")),
    );
    expect_lines("ashowinfo mono s16", &lines, SI_MONO_S16);

    let (out, lines) = run_ashowinfo(&in_dbl(), AV_SAMPLE_FMT_DBL, 2);
    assert_bytes_eq(
        "ashowinfo dbl",
        &out,
        &unhex(include_str!("fixtures/f59_si_dbl.hex")),
    );
    expect_lines("ashowinfo dbl", &lines, SI_DBL);
}

#[test]
fn ashowinfo_rejects_options() {
    assert!(AShowInfoFilter::parse("foo=1").is_err());
}

// =============================================================== replaygain

fn replay_case(name: &str, rate: i32) -> (Vec<u8>, Vec<String>) {
    let want = unhex(match name {
        "default" => include_str!("fixtures/f59_rg_default.hex"),
        "r48000" => include_str!("fixtures/f59_rg_r48000.hex"),
        "r8000" => include_str!("fixtures/f59_rg_r8000.hex"),
        "r96000" => include_str!("fixtures/f59_rg_r96000.hex"),
        "r22050" => include_str!("fixtures/f59_rg_r22050.hex"),
        "quiet" => include_str!("fixtures/f59_rg_quiet.hex"),
        "dc" => include_str!("fixtures/f59_rg_dc.hex"),
        "loud" => include_str!("fixtures/f59_rg_loud.hex"),
        _ => panic!("unknown case"),
    });
    let mut f = ReplayGainFilter::parse("").unwrap();
    let link = audio_link_rate(AV_SAMPLE_FMT_FLT, 2, 3, rate);
    // The filter is a passthrough: the expected output stream is also the
    // exact input the oracle consumed.
    let out = run_filter(
        &mut *f,
        &link,
        split_frames(&want, AV_SAMPLE_FMT_FLT, 2, FRAME_NS),
    );
    f.finish();
    (out, f.log_lines())
}

#[test]
fn replaygain_oracle() {
    let cases: &[(&str, i32, &str, &str)] = &[
        ("default", 44100, "-6.71", "0.646937"),
        ("r48000", 48000, "-6.62", "0.646542"),
        ("r8000", 8000, "-7.98", "0.643236"),
        ("r96000", 96000, "-6.52", "0.647075"),
        ("r22050", 22050, "-7.24", "0.646937"),
        ("quiet", 44100, "+52.72", "0.001000"),
        ("dc", 44100, "+11.09", "0.500000"),
        ("loud", 44100, "+1.14", "0.899994"),
    ];
    for (name, rate, gain, peak) in cases {
        let (out, lines) = replay_case(name, *rate);
        assert_eq!(
            out,
            unhex(match *name {
                "default" => include_str!("fixtures/f59_rg_default.hex"),
                "r48000" => include_str!("fixtures/f59_rg_r48000.hex"),
                "r8000" => include_str!("fixtures/f59_rg_r8000.hex"),
                "r96000" => include_str!("fixtures/f59_rg_r96000.hex"),
                "r22050" => include_str!("fixtures/f59_rg_r22050.hex"),
                "quiet" => include_str!("fixtures/f59_rg_quiet.hex"),
                "dc" => include_str!("fixtures/f59_rg_dc.hex"),
                "loud" => include_str!("fixtures/f59_rg_loud.hex"),
                _ => panic!(),
            }),
            "{name}: passthrough"
        );
        expect_lines(
            name,
            &lines,
            &[
                &format!("track_gain = {gain} dB"),
                &format!("track_peak = {peak}"),
            ],
        );
    }
}

#[test]
fn replaygain_options() {
    let f = ReplayGainFilter::parse("track_gain=3.5:track_peak=0.25").unwrap();
    assert_eq!(f.track_gain, 3.5);
    assert_eq!(f.track_peak, 0.25);
    assert!(ReplayGainFilter::parse("track_gain=1e30").is_ok());
    assert!(ReplayGainFilter::parse("bogus=1").is_err());
}

#[test]
fn replaygain_rejects_wrong_rate() {
    let mut f = ReplayGainFilter::parse("").unwrap();
    let link = audio_link_rate(AV_SAMPLE_FMT_FLT, 2, 3, 44101);
    assert!(f.configure(&link).is_err());
}

// ================================================================== astats

fn expect_text(name: &str, got: &[String], want: &str) {
    let want: Vec<&str> = want.lines().collect();
    assert_eq!(got.len(), want.len(), "{name}: line count");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g, w, "{name}: line {i}");
    }
}

fn run_astats(
    raw: &[u8],
    fmt: i32,
    ch: usize,
    opts: &str,
) -> (Vec<u8>, Vec<String>) {
    let mut f = AStatsFilter::parse(opts).unwrap();
    let link = audio_link(fmt, ch, if ch == 1 { 4 } else { 3 });
    let out = run_filter(&mut *f, &link, split_frames(raw, fmt, ch, FRAME_NS));
    let lines = f.print_lines();
    (out, lines)
}

#[test]
fn astats_oracle() {
    let (out, lines) = run_astats(&in_flt(), AV_SAMPLE_FMT_FLTP, 2, "");
    assert_bytes_eq("astats default out", &out, &in_flt());
    expect_text(
        "astats default",
        &lines,
        include_str!("fixtures/f59_as_default.txt"),
    );

    let (_, lines) = run_astats(&in_flt(), AV_SAMPLE_FMT_FLTP, 2, "length=0.02");
    expect_text(
        "astats length=0.02",
        &lines,
        include_str!("fixtures/f59_as_len002.txt"),
    );

    let (_, lines) = run_astats(&in_flt(), AV_SAMPLE_FMT_FLTP, 2, "length=0");
    expect_text(
        "astats length=0",
        &lines,
        include_str!("fixtures/f59_as_len0.txt"),
    );

    let (_, lines) = run_astats(
        &in_flt(),
        AV_SAMPLE_FMT_FLTP,
        2,
        "measure_perchannel=none:measure_overall=RMS_level+Peak_level",
    );
    expect_text(
        "astats subset",
        &lines,
        include_str!("fixtures/f59_as_subset.txt"),
    );

    let (_, lines) = run_astats(&in_s16(), AV_SAMPLE_FMT_S16, 2, "");
    expect_text(
        "astats s16",
        &lines,
        include_str!("fixtures/f59_as_s16.txt"),
    );

    let (_, lines) = run_astats(&in_s32(), AV_SAMPLE_FMT_S32P, 2, "");
    expect_text(
        "astats s32p",
        &lines,
        include_str!("fixtures/f59_as_s32p.txt"),
    );

    let (_, lines) = run_astats(&in_mono_dbl(), AV_SAMPLE_FMT_DBL, 1, "");
    expect_text(
        "astats dbl mono",
        &lines,
        include_str!("fixtures/f59_as_dblmono.txt"),
    );

    let (_, lines) = run_astats(&in_flt(), AV_SAMPLE_FMT_FLTP, 2, "reset=2");
    expect_text(
        "astats reset=2",
        &lines,
        include_str!("fixtures/f59_as_reset2.txt"),
    );

    // The MINMAXPEAK fast path (update_minmax instead of update_stat).
    let (_, lines) = run_astats(
        &in_flt(),
        AV_SAMPLE_FMT_FLTP,
        2,
        "measure_perchannel=Min_level+Max_level+Peak_level:measure_overall=Min_level+Max_level+Peak_level",
    );
    expect_text(
        "astats minmax",
        &lines,
        include_str!("fixtures/f59_as_minmax.txt"),
    );

    // No measures selected: print_stats emits nothing.
    let (out, lines) = run_astats(
        &in_flt(),
        AV_SAMPLE_FMT_FLTP,
        2,
        "measure_perchannel=none:measure_overall=none",
    );
    assert_bytes_eq(
        "astats none out",
        &out,
        &unhex(include_str!("fixtures/f59_as_nonenone.hex")),
    );
    assert!(lines.is_empty(), "astats none: {lines:?}");
}

#[test]
fn astats_metadata() {
    let mut f = AStatsFilter::parse("metadata=1").unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3);
    f.configure(&link).unwrap();
    let mut got: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for fr in split_frames(&in_flt(), AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        let o = f.filter_frame(&link, fr).unwrap();
        out.extend(frame_to_packed(&o));
        if let Some(md) = &o.metadata {
            for e in md.entries() {
                if e.key.starts_with("lavfi.astats") {
                    got.push(format!("{}={}", e.key, e.value.as_deref().unwrap_or("")));
                }
            }
        }
    }
    assert_bytes_eq(
        "astats metadata out",
        &out,
        &unhex(include_str!("fixtures/f59_as_meta.hex")),
    );
    let want: Vec<String> = include_str!("fixtures/f59_as_meta_print.txt")
        .lines()
        .filter(|l| l.contains('='))
        .map(str::to_string)
        .collect();
    assert_eq!(got.len(), want.len(), "metadata entry count");
    for (g, w) in got.iter().zip(want.iter()) {
        assert_eq!(g, w, "metadata entry");
    }
}

// ================================================================== anlmdn

fn run_anlmdn_split(raw: &[u8], ch: usize, opts: &str, split: usize) -> Vec<u8> {
    let mut f = ANLMDNFilter::parse(opts).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_FLTP, ch, if ch == 1 { 4 } else { 3 });
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(raw, AV_SAMPLE_FMT_FLTP, ch, split) {
        let o = f.filter_frame(&link, fr).unwrap();
        out.extend(frame_to_packed(&o));
    }
    out.extend(frame_to_packed(&f.drain()));
    out
}

fn run_anlmdn(raw: &[u8], ch: usize, opts: &str) -> Vec<u8> {
    run_anlmdn_split(raw, ch, opts, FRAME_NS)
}

#[test]
fn anlmdn_oracle() {
    let cases: &[(&str, usize, &str, &str)] = &[
        ("default", 2, "", include_str!("fixtures/f59_an_default.hex")),
        ("s1", 2, "strength=1", include_str!("fixtures/f59_an_s1.hex")),
        ("s0001", 2, "strength=0.0001", include_str!("fixtures/f59_an_s0001.hex")),
        (
            "patch1",
            2,
            "patch=1ms:research=2ms",
            include_str!("fixtures/f59_an_patch1.hex"),
        ),
        (
            "patch10",
            2,
            "patch=0.01:research=0.1",
            include_str!("fixtures/f59_an_patch10.hex"),
        ),
        (
            "outin",
            2,
            "output=i",
            include_str!("fixtures/f59_an_outin.hex"),
        ),
        (
            "outnoise",
            2,
            "output=n",
            include_str!("fixtures/f59_an_outnoise.hex"),
        ),
        (
            "smooth1",
            2,
            "smooth=1",
            include_str!("fixtures/f59_an_smooth1.hex"),
        ),
        (
            "smooth1000",
            2,
            "smooth=1000",
            include_str!("fixtures/f59_an_smooth1000.hex"),
        ),
        (
            "mono",
            1,
            "",
            include_str!("fixtures/f59_an_mono.hex"),
        ),
        (
            "pos",
            2,
            "0.5:0.002:0.006:0:3",
            include_str!("fixtures/f59_an_pos.hex"),
        ),
    ];
    for (name, ch, opts, want) in cases {
        let raw = if *ch == 1 { in_mono_flt() } else { in_flt() };
        let got = run_anlmdn(&raw, *ch, opts);
        assert_bytes_eq(name, &got, &unhex(want));
    }

    // 48 kHz: K and S are rescaled from the durations with a different rate.
    let raw48 = unhex(include_str!("fixtures/f59_in_flt_48k.hex"));
    let mut f = ANLMDNFilter::parse("").unwrap();
    let link = audio_link_rate(AV_SAMPLE_FMT_FLTP, 2, 3, 48000);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&raw48, AV_SAMPLE_FMT_FLTP, 2, FRAME_NS) {
        let o = f.filter_frame(&link, fr).unwrap();
        out.extend(frame_to_packed(&o));
    }
    out.extend(frame_to_packed(&f.drain()));
    assert_bytes_eq(
        "48k",
        &out,
        &unhex(include_str!("fixtures/f59_an_48k.hex")),
    );
}

/// The internal H-sample reblocking makes the output independent of the
/// pushed frame sizes.
#[test]
fn anlmdn_framing_invariant() {
    let a = run_anlmdn_split(&in_flt(), 2, "", FRAME_NS);
    for split in [1usize, 5, 177, 333, 777, 4096] {
        let b = run_anlmdn_split(&in_flt(), 2, "", split);
        assert_bytes_eq(&format!("split {split}"), &b, &a);
    }
}

#[test]
fn anlmdn_options() {
    assert!(ANLMDNFilter::parse("strength=0").is_err());
    assert!(ANLMDNFilter::parse("strength=10001").is_err());
    assert!(ANLMDNFilter::parse("patch=0.0005").is_err());
    assert!(ANLMDNFilter::parse("research=0.001").is_err());
    assert!(ANLMDNFilter::parse("output=3").is_err());
    assert!(ANLMDNFilter::parse("smooth=0").is_err());
    assert!(ANLMDNFilter::parse("bogus=1").is_err());
    let f = ANLMDNFilter::parse("s=0.5:p=0.003:r=0.004:o=n:m=5").unwrap();
    assert_eq!(f.strength, 0.5);
    assert_eq!((f.patch, f.research), (3000, 4000));
    assert_eq!(f.out_mode, ANLMDN_MODE_NOISE);
    assert_eq!(f.smooth, 5.0);
    let f = ANLMDNFilter::parse("").unwrap();
    assert_eq!(f.out_mode, ANLMDN_MODE_OUT);
    assert_eq!((f.patch, f.research), (2000, 6000));
}

#[test]
fn astats_options() {
    assert!(AStatsFilter::parse("length=11").is_err());
    assert!(AStatsFilter::parse("length=-1").is_err());
    assert!(AStatsFilter::parse("bogus=1").is_err());
    let f = AStatsFilter::parse("measure_perchannel=none").unwrap();
    assert_eq!(f.measure_perchannel, 0);
    let f = AStatsFilter::parse("measure_perchannel=all-Min_level").unwrap();
    assert_eq!(f.measure_perchannel, u32::MAX & !2);
    let f = AStatsFilter::parse("measure_overall=RMS_level+Peak_level").unwrap();
    assert_eq!(f.measure_overall, (1 << 8) | (1 << 7));
    let f = AStatsFilter::parse("metadata=1:reset=3").unwrap();
    assert!(f.metadata);
    assert_eq!(f.reset, 3);
}




