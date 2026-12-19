//! Oracle differential for the filters61 filters (channelmap, afreqshift,
//! aphaseshift, superequalizer, adynamicequalizer, adrc).
//!
//! Fixtures under `tests/fixtures/` (`f61_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w216_filters61`
//! from `aevalsrc` expressions (44100 Hz stereo/mono), every run with
//! `-cpuflags 0 -filter_threads 1 -fps_mode passthrough`. The filter runs
//! re-read the packed raw input (`-f f32le/f64le/s16le`) so the Rust harness
//! replays exactly the same samples; the raw audio demuxer hands the whole
//! short file to the graph as one frame, which is what the harness does too.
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
use rustmpeg_filter::filters61::{
    AdrcFilter, AudioDynamicEqualizerFilter, ChannelMapFilter, FreqShiftFilter,
    SuperEqualizerFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P, av_get_bytes_per_sample,
    av_sample_fmt_is_planar,
};
use rustmpeg_util::{AVBuffer, AVChannelLayout, AVFrame, AVRational};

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

fn in_f32_stereo() -> Vec<u8> {
    unhex(include_str!("fixtures/f61_in_f32_stereo.hex"))
}
fn in_f64_stereo() -> Vec<u8> {
    unhex(include_str!("fixtures/f61_in_f64_stereo.hex"))
}
fn in_s16_stereo() -> Vec<u8> {
    unhex(include_str!("fixtures/f61_in_s16_stereo.hex"))
}
fn in_f32_mono() -> Vec<u8> {
    unhex(include_str!("fixtures/f61_in_f32_mono.hex"))
}
fn in_f32_mono_small() -> Vec<u8> {
    unhex(include_str!("fixtures/f61_in_f32_mono_small.hex"))
}

fn audio_link(fmt: i32, ch: usize, layout: u64) -> Link {
    let mut l = Link::new(MEDIA_AUDIO);
    l.format = fmt;
    l.channels = ch as i32;
    l.sample_rate = SR;
    l.channel_layout = layout;
    l.time_base = AVRational::new(1, SR);
    l
}

/// Build one frame of `fmt` from packed (interleaved) little-endian samples,
/// de-interleaving when the target format is planar.
fn frame_from_packed(raw: &[u8], fmt: i32, ch: usize, ns: usize) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    assert!(raw.len() >= ns * ch * bps, "short raw input");
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = ch as i32;
    f.channel_layout = if ch == 1 { 4 } else { 3 };
    f.ch_layout = AVChannelLayout::default_for(ch as i32);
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

fn whole_frame(raw: &[u8], fmt: i32, ch: usize) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    frame_from_packed(raw, fmt, ch, raw.len() / (ch * bps))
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

fn run_frames(f: &mut dyn FilterInstance, link: &Link, frames: Vec<AVFrame>) -> Vec<u8> {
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

// ================================================================ channelmap

#[test]
fn channelmap_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3);
    let raw = in_f32_stereo();
    let mut f = ChannelMapFilter::parse("map=0-1|1-0").unwrap();
    let out = run_frames(&mut *f, &link, vec![whole_frame(&raw, AV_SAMPLE_FMT_FLTP, 2)]);
    assert_bytes_eq(
        "channelmap swap",
        &out,
        &unhex(include_str!("fixtures/f61_cm_swap.hex")),
    );

    let mut f = ChannelMapFilter::parse("map=FL-FL|FR-FR:channel_layout=stereo").unwrap();
    let out = run_frames(&mut *f, &link, vec![whole_frame(&raw, AV_SAMPLE_FMT_FLTP, 2)]);
    assert_bytes_eq(
        "channelmap named",
        &out,
        &unhex(include_str!("fixtures/f61_cm_named.hex")),
    );

    let mut f = ChannelMapFilter::parse("map=1|0").unwrap();
    let out = run_frames(&mut *f, &link, vec![whole_frame(&raw, AV_SAMPLE_FMT_FLTP, 2)]);
    assert_bytes_eq(
        "channelmap short",
        &out,
        &unhex(include_str!("fixtures/f61_cm_short.hex")),
    );

    let mono_link = audio_link(AV_SAMPLE_FMT_FLTP, 1, 4);
    let mut f = ChannelMapFilter::parse("map=0-0|0-1").unwrap();
    let out = run_frames(
        &mut *f,
        &mono_link,
        vec![whole_frame(&in_f32_mono_small(), AV_SAMPLE_FMT_FLTP, 1)],
    );
    assert_bytes_eq(
        "channelmap dup",
        &out,
        &unhex(include_str!("fixtures/f61_cm_dup.hex")),
    );

    let s16_link = audio_link(AV_SAMPLE_FMT_S16P, 2, 3);
    let mut f = ChannelMapFilter::parse("map=1|0").unwrap();
    let out = run_frames(
        &mut *f,
        &s16_link,
        vec![whole_frame(&in_s16_stereo(), AV_SAMPLE_FMT_S16P, 2)],
    );
    assert_bytes_eq(
        "channelmap s16",
        &out,
        &unhex(include_str!("fixtures/f61_cm_s16.hex")),
    );
}

#[test]
fn channelmap_options() {
    assert!(ChannelMapFilter::parse("").is_err());
    let f = ChannelMapFilter::parse("channel_layout=stereo").unwrap();
    assert_eq!(f.output_layout.nb_channels, 2);
    assert_eq!(f.nch, 2);
    let f = ChannelMapFilter::parse("map=0-1|1-0").unwrap();
    assert_eq!(f.output_layout.mask, 3);
    assert_eq!(f.nch, 2);
    let f = ChannelMapFilter::parse("map=FL-FR|FR-FL").unwrap();
    assert_eq!(f.output_layout.mask, 3);
    assert!(ChannelMapFilter::parse("map=0-1|1-1").is_err()); // out channel twice
    assert!(ChannelMapFilter::parse("map=bogus-0").is_err());
}

// ============================================================ afreqshift

#[test]
fn afreqshift_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3);
    let mut f = FreqShiftFilter::parse_afreqshift("shift=440:level=0.8:order=8").unwrap();
    let out = run_frames(
        &mut *f,
        &link,
        vec![whole_frame(&in_f32_stereo(), AV_SAMPLE_FMT_FLTP, 2)],
    );
    assert_bytes_eq(
        "afreqshift float",
        &out,
        &unhex(include_str!("fixtures/f61_fshift_f.hex")),
    );

    let dlink = audio_link(AV_SAMPLE_FMT_DBLP, 2, 3);
    let mut f = FreqShiftFilter::parse_afreqshift("shift=440:level=0.8:order=8").unwrap();
    let out = run_frames(
        &mut *f,
        &dlink,
        vec![whole_frame(&in_f64_stereo(), AV_SAMPLE_FMT_DBLP, 2)],
    );
    assert_bytes_eq(
        "afreqshift double",
        &out,
        &unhex(include_str!("fixtures/f61_fshift_d.hex")),
    );

    let mut f = FreqShiftFilter::parse_aphaseshift("shift=0.5:level=1:order=4").unwrap();
    let out = run_frames(
        &mut *f,
        &link,
        vec![whole_frame(&in_f32_stereo(), AV_SAMPLE_FMT_FLTP, 2)],
    );
    assert_bytes_eq(
        "aphaseshift float",
        &out,
        &unhex(include_str!("fixtures/f61_pshift_f.hex")),
    );
}

#[test]
fn afreqshift_options() {
    let f = FreqShiftFilter::parse_afreqshift("").unwrap();
    assert_eq!(f.shift, 0.0);
    assert_eq!(f.level, 1.0);
    assert_eq!(f.nb_coeffs, 8);
    let f = FreqShiftFilter::parse_afreqshift("100:0.5:2").unwrap();
    assert_eq!(f.shift, 100.0);
    assert_eq!(f.level, 0.5);
    assert_eq!(f.nb_coeffs, 2);
    assert!(FreqShiftFilter::parse_afreqshift("order=0").is_err());
    assert!(FreqShiftFilter::parse_afreqshift("order=17").is_err());
    assert!(FreqShiftFilter::parse_aphaseshift("shift=2").is_err());
    assert!(FreqShiftFilter::parse_afreqshift("level=2").is_err());
}

// =========================================================== superequalizer

#[test]
fn superequalizer_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 1, 4);
    let raw = in_f32_mono();
    let mut f = SuperEqualizerFilter::parse("").unwrap();
    let out = run_frames(&mut *f, &link, vec![whole_frame(&raw, AV_SAMPLE_FMT_FLTP, 1)]);
    assert_bytes_eq(
        "superequalizer default",
        &out,
        &unhex(include_str!("fixtures/f61_seq_default.hex")),
    );

    let mut f =
        SuperEqualizerFilter::parse("1b=4:2b=0.5:9b=2:17b=0:18b=1.5").unwrap();
    let one_block = &raw[..8191 * 4];
    let out = run_frames(&mut *f, &link, vec![whole_frame(one_block, AV_SAMPLE_FMT_FLTP, 1)]);
    assert_bytes_eq(
        "superequalizer custom",
        &out,
        &unhex(include_str!("fixtures/f61_seq_custom.hex")),
    );
}

#[test]
fn superequalizer_options() {
    let f = SuperEqualizerFilter::parse("").unwrap();
    assert!(f.gains.iter().all(|&g| g == 1.0));
    let f = SuperEqualizerFilter::parse("1b=4:18b=0").unwrap();
    assert_eq!(f.gains[0], 4.0);
    assert_eq!(f.gains[17], 0.0);
    assert!(SuperEqualizerFilter::parse("1b=21").is_err());
    assert!(SuperEqualizerFilter::parse("19b=1").is_err());
}

// ======================================================= adynamicequalizer

fn run_adeq(raw: &[u8], fmt: i32, opts: &str) -> Vec<u8> {
    let ch = 2;
    let link = audio_link(fmt, ch, 3);
    let mut f = AudioDynamicEqualizerFilter::parse(opts).unwrap();
    run_frames(&mut *f, &link, vec![whole_frame(raw, fmt, ch)])
}

#[test]
fn adynamicequalizer_oracle() {
    assert_bytes_eq(
        "adynamicequalizer default",
        &run_adeq(&in_f32_stereo(), AV_SAMPLE_FMT_FLTP, ""),
        &unhex(include_str!("fixtures/f61_adeq_default.hex")),
    );
    assert_bytes_eq(
        "adynamicequalizer custom",
        &run_adeq(
            &in_f32_stereo(),
            AV_SAMPLE_FMT_FLTP,
            "threshold=0.05:dfrequency=400:dqfactor=2:tfrequency=3000:tqfactor=0.7:attack=3:release=80:ratio=4:makeup=2:range=30:mode=cutabove:dftype=peak:tftype=lowshelf:auto=on:precision=float",
        ),
        &unhex(include_str!("fixtures/f61_adeq_custom.hex")),
    );
    assert_bytes_eq(
        "adynamicequalizer double",
        &run_adeq(
            &in_f64_stereo(),
            AV_SAMPLE_FMT_DBLP,
            "threshold=0.05:dfrequency=400:dqfactor=2:tfrequency=3000:tqfactor=0.7:attack=3:release=80:ratio=4:makeup=2:range=30:mode=cutabove:dftype=peak:tftype=lowshelf:auto=on:precision=double",
        ),
        &unhex(include_str!("fixtures/f61_adeq_double.hex")),
    );
}

#[test]
fn adynamicequalizer_options() {
    let f = AudioDynamicEqualizerFilter::parse("").unwrap();
    assert_eq!(f.opts.threshold, 0.0);
    assert_eq!(f.opts.dfrequency, 1000.0);
    assert_eq!(f.opts.dqfactor, 1.0);
    assert_eq!(f.opts.tfrequency, 1000.0);
    assert_eq!(f.opts.tqfactor, 1.0);
    assert_eq!(f.opts.attack, 20.0);
    assert_eq!(f.opts.release, 200.0);
    assert_eq!(f.opts.ratio, 1.0);
    assert_eq!(f.opts.makeup, 0.0);
    assert_eq!(f.opts.range, 50.0);
    assert_eq!(f.opts.mode, 0);
    assert_eq!(f.opts.dftype, 0);
    assert_eq!(f.opts.tftype, 0);
    assert_eq!(f.opts.detection, 2);
    assert_eq!(f.opts.precision, 0);
    let f = AudioDynamicEqualizerFilter::parse("mode=cutabove:dftype=peak:tftype=bell:auto=adaptive")
        .unwrap();
    assert_eq!(f.opts.mode, 1);
    assert_eq!(f.opts.dftype, 3);
    assert_eq!(f.opts.tftype, 0);
    assert_eq!(f.opts.detection, 4);
    assert!(AudioDynamicEqualizerFilter::parse("threshold=101").is_err());
    assert!(AudioDynamicEqualizerFilter::parse("dfrequency=1").is_err());
    assert!(AudioDynamicEqualizerFilter::parse("mode=bogus").is_err());
}

// ==================================================================== adrc

fn run_adrc(raw: &[u8], opts: &str) -> Vec<u8> {
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3);
    let mut f = AdrcFilter::parse(opts).unwrap();
    let mut out = run_frames(&mut *f, &link, vec![whole_frame(raw, AV_SAMPLE_FMT_FLTP, 2)]);
    for fr in f.drain() {
        out.extend(frame_to_packed(&fr));
    }
    out
}

#[test]
fn adrc_oracle() {
    assert_bytes_eq(
        "adrc default",
        &run_adrc(&in_f32_stereo(), ""),
        &unhex(include_str!("fixtures/f61_adrc_default.hex")),
    );
    assert_bytes_eq(
        "adrc custom",
        &run_adrc(
            &in_f32_stereo(),
            "transfer=if(gte(p,-25),p,-25):attack=10:release=50:channels=FL",
        ),
        &unhex(include_str!("fixtures/f61_adrc_custom.hex")),
    );
    assert_bytes_eq(
        "adrc sn/t variables",
        &run_adrc(&in_f32_stereo(), "transfer=p+0.001*sn+t*0.1"),
        &unhex(include_str!("fixtures/f61_adrc_snt.hex")),
    );
}

#[test]
fn adrc_options() {
    let f = AdrcFilter::parse("").unwrap();
    assert_eq!(f.expr_str, "p");
    assert_eq!(f.attack_ms, 50.0);
    assert_eq!(f.release_ms, 100.0);
    assert_eq!(f.channels_to_filter, "all");
    assert!(AdrcFilter::parse("attack=0").is_err());
    assert!(AdrcFilter::parse("release=4").is_err());
    assert!(AdrcFilter::parse("transfer=(").is_err());
}
