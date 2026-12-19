//! Oracle differential for the filters62 filters (aeval, detelecine,
//! avectorscope, aiir, dialoguenhance).
//!
//! Fixtures under `tests/fixtures/` (`f62_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w234_filters62`,
//! every run with `-cpuflags 0 -filter_threads 1 -fps_mode passthrough`.
//! The filter runs re-read the raw input (`-f f64le/f32le/s16le/s32le/rawvideo`)
//! so the Rust harness replays exactly the same samples/frames; the raw
//! demuxer hands short files to the graph in the same order.
//!
//! Every comparison is byte-exact over the full raw stream (planar audio is
//! packed back before comparing, like the raw muxer does).
//!
//! Trap: upstream `detelecine` reuses its internal output buffers without
//! making them writable, so with the asynchronous muxer the bytes written can
//! depend on scheduling (two runs differ). The oracle chain therefore appends
//! `pad=w=iw:h=ih:x=0:y=0`, a no-op copy that snapshots each output frame
//! synchronously; its output is deterministic and equals the logical filter
//! output the Rust port produces.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters62::{
    AevalFilter, AudioIirFilter, AudioVectorScopeFilter, DetelecineFilter,
    DialogueEnhanceFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16,
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P, av_get_bytes_per_sample, av_sample_fmt_is_planar,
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
    f.pts = 0;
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

// ===================================================================== aeval

fn run_aeval(raw: &[u8], ch: usize, args: &str) -> Vec<u8> {
    let link = audio_link(AV_SAMPLE_FMT_DBLP, ch, if ch == 1 { 4 } else { 3 });
    let mut f = AevalFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let frame = whole_frame(raw, AV_SAMPLE_FMT_DBLP, ch);
    let out = f.filter_frame(&link, frame).unwrap();
    frame_to_packed(&out)
}

#[test]
fn aeval_oracle() {
    let raw = unhex(include_str!("fixtures/f62_aeval_in.hex"));
    assert_bytes_eq(
        "aeval all vars",
        &run_aeval(
            &raw,
            2,
            "exprs=val(0)*0.5+val(1)*0.25+n*0.001|val(1)-val(0)+t*0.1+ch*0.01+nb_in_channels*0.001+nb_out_channels*0.002+s*0.00001:channel_layout=stereo",
        ),
        &unhex(include_str!("fixtures/f62_aeval_expr.hex")),
    );

    let mono = unhex(include_str!("fixtures/f62_aeval_in_mono.hex"));
    assert_bytes_eq(
        "aeval repeat last expr",
        &run_aeval(&mono, 1, "exprs=val(0)*0.5+val(0)*0.25|val(0)-ch:c=stereo"),
        &unhex(include_str!("fixtures/f62_aeval_repeat.hex")),
    );

    assert_bytes_eq(
        "aeval layout same",
        &run_aeval(&raw, 2, "exprs=val(0)*0.5+val(1)*0.25:channel_layout=same"),
        &unhex(include_str!("fixtures/f62_aeval_same.hex")),
    );
}

#[test]
fn aeval_options() {
    // No layout: the default layout follows the expression count.
    let f = AevalFilter::parse("exprs=val(0)").unwrap();
    assert_eq!(f.chlayout.nb_channels, 1);
    let f = AevalFilter::parse("exprs=val(0)|val(0)|val(0)").unwrap();
    assert_eq!(f.chlayout.nb_channels, 3);
    // A short expression list is extended with the last expression.
    let f = AevalFilter::parse("exprs=val(0):c=stereo").unwrap();
    assert_eq!(f.chlayout.nb_channels, 2);
    assert_eq!(f.exprs.len(), 2);
    assert!(AevalFilter::parse("").is_err());
    assert!(AevalFilter::parse("exprs=").is_err());
    assert!(AevalFilter::parse("exprs=val(0):c=bogus").is_err());
    assert!(AevalFilter::parse("exprs=val(0):c=stereo|3").is_err());
    assert!(AevalFilter::parse("exprs=(").is_err());
    assert!(AevalFilter::parse("bogus=1").is_err());
}

// ------------------------------------------------------------------ video

/// Raw bytes of one video frame in `fmt` (planes back to back, exact
/// linesizes, like the rawvideo muxer).
fn video_frame_size(fmt: i32, w: i32, h: i32) -> usize {
    let desc = rustmpeg_util::av_pix_fmt_desc_get(fmt).unwrap();
    let nb = rustmpeg_util::av_pix_fmt_count_planes(fmt).unwrap() as usize;
    let lines = rustmpeg_util::av_image_fill_linesizes(fmt, w).unwrap();
    let mut total = 0usize;
    for i in 0..nb {
        let shift = if i == 1 || i == 2 { desc.log2_chroma_h } else { 0 };
        let ph = (h + (1 << shift) - 1) >> shift;
        total += lines[i] as usize * ph as usize;
    }
    total
}

fn video_frame(fmt: i32, w: i32, h: i32, raw: &[u8], pts: i64) -> AVFrame {
    let desc = rustmpeg_util::av_pix_fmt_desc_get(fmt).unwrap();
    let nb = rustmpeg_util::av_pix_fmt_count_planes(fmt).unwrap() as usize;
    let lines = rustmpeg_util::av_image_fill_linesizes(fmt, w).unwrap();
    let mut f = AVFrame::new();
    f.format = fmt;
    f.width = w;
    f.height = h;
    f.pts = pts;
    let mut off = 0usize;
    for i in 0..nb {
        let shift = if i == 1 || i == 2 { desc.log2_chroma_h } else { 0 };
        let ph = ((h + (1 << shift) - 1) >> shift) as usize;
        let sz = lines[i] as usize * ph;
        f.linesize[i] = lines[i];
        f.buf[i] = Some(AVBuffer::from_bytes(&raw[off..off + sz]));
        off += sz;
    }
    f
}

fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let desc = rustmpeg_util::av_pix_fmt_desc_get(f.format).unwrap();
    let nb = rustmpeg_util::av_pix_fmt_count_planes(f.format).unwrap() as usize;
    let mut out = Vec::new();
    for i in 0..nb {
        let shift = if i == 1 || i == 2 { desc.log2_chroma_h } else { 0 };
        let ph = ((f.height + (1 << shift) - 1) >> shift) as usize;
        let ls = f.linesize[i].max(0) as usize;
        let p = f.plane(i);
        for y in 0..ph {
            out.extend_from_slice(&p[y * ls..y * ls + ls]);
        }
    }
    out
}

// ================================================================ detelecine

fn run_detelecine(input: &[u8], fmt: i32, w: i32, h: i32, args: &str) -> Vec<u8> {
    let fsz = video_frame_size(fmt, w, h);
    let mut link = Link::new(MEDIA_VIDEO);
    link.format = fmt;
    link.w = w;
    link.h = h;
    link.time_base = AVRational::new(1, 25);
    let mut f = DetelecineFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for (i, chunk) in input.chunks(fsz).enumerate() {
        let mut fr = video_frame(fmt, w, h, chunk, i as i64);
        fr.time_base = link.time_base;
        match f.filter_frame(&link, fr) {
            Ok(o) => out.extend(frame_to_raw(&o)),
            Err(-11) => {}
            Err(e) => panic!("detelecine error {e}"),
        }
        for o in f.drain() {
            out.extend(frame_to_raw(&o));
        }
    }
    out
}

#[test]
fn detelecine_oracle() {
    let raw = unhex(include_str!("fixtures/f62_detel_in.hex"));
    assert_bytes_eq(
        "detelecine 23",
        &run_detelecine(&raw, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P, 64, 48, ""),
        &unhex(include_str!("fixtures/f62_detel_23.hex")),
    );
    assert_bytes_eq(
        "detelecine 1212 start 1",
        &run_detelecine(
            &raw,
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P,
            64,
            48,
            "pattern=1212:start_frame=1",
        ),
        &unhex(include_str!("fixtures/f62_detel_1212.hex")),
    );
    assert_bytes_eq(
        "detelecine bottom 32",
        &run_detelecine(
            &raw,
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P,
            64,
            48,
            "first_field=bottom:pattern=32",
        ),
        &unhex(include_str!("fixtures/f62_detel_bottom.hex")),
    );
    let rgb = unhex(include_str!("fixtures/f62_detel_rgb_in.hex"));
    assert_bytes_eq(
        "detelecine rgb24 23",
        &run_detelecine(&rgb, rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24, 48, 32, ""),
        &unhex(include_str!("fixtures/f62_detel_rgb23.hex")),
    );
}

#[test]
fn detelecine_options() {
    let f = DetelecineFilter::parse("").unwrap();
    assert_eq!(f.first_field, 0);
    assert_eq!(f.pattern, "23");
    assert_eq!(f.start_frame, 0);
    let f = DetelecineFilter::parse("b:12:2").unwrap();
    assert_eq!(f.first_field, 1);
    assert_eq!(f.pattern, "12");
    assert_eq!(f.start_frame, 2);
    assert!(DetelecineFilter::parse("pattern=").is_err());
    assert!(DetelecineFilter::parse("pattern=2a").is_err());
    assert!(DetelecineFilter::parse("pattern=23:start_frame=5").is_err());
    assert!(DetelecineFilter::parse("first_field=x").is_err());
    assert!(DetelecineFilter::parse("start_frame=14").is_err());
}

// ============================================================= avectorscope

fn run_vs(input: &[u8], fmt: i32, args: &str) -> Vec<u8> {
    let link = audio_link(fmt, 2, 3);
    let mut f = AudioVectorScopeFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    let fr = whole_frame(input, fmt, 2);
    if let Ok(o) = f.filter_frame(&link, fr) {
        out.extend_from_slice(&o.plane(0)[..(o.width * o.height * 4) as usize]);
    }
    for o in f.drain() {
        out.extend_from_slice(&o.plane(0)[..(o.width * o.height * 4) as usize]);
    }
    out
}

#[test]
fn avectorscope_oracle() {
    let raw = unhex(include_str!("fixtures/f62_vs_in.hex"));
    assert_bytes_eq(
        "avectorscope default",
        &run_vs(&raw, AV_SAMPLE_FMT_FLT, "r=25:s=160x120"),
        &unhex(include_str!("fixtures/f62_vs_default.hex")),
    );
    assert_bytes_eq(
        "avectorscope xy line",
        &run_vs(
            &raw,
            AV_SAMPLE_FMT_FLT,
            "r=25:s=160x120:m=lissajous_xy:draw=line:swap=0:mirror=xy:zoom=2",
        ),
        &unhex(include_str!("fixtures/f62_vs_xyline.hex")),
    );
    assert_bytes_eq(
        "avectorscope polar",
        &run_vs(
            &raw,
            AV_SAMPLE_FMT_FLT,
            "r=25:s=160x120:m=polar:draw=aaline:scale=sqrt",
        ),
        &unhex(include_str!("fixtures/f62_vs_polar.hex")),
    );
    assert_bytes_eq(
        "avectorscope autozoom",
        &run_vs(&raw, AV_SAMPLE_FMT_FLT, "r=25:s=160x120:zoom=0.5:scale=lin"),
        &unhex(include_str!("fixtures/f62_vs_autozoom.hex")),
    );
    assert_bytes_eq(
        "avectorscope fade 255",
        &run_vs(
            &raw,
            AV_SAMPLE_FMT_FLT,
            "r=25:s=160x120:rf=255:gf=255:bf=255",
        ),
        &unhex(include_str!("fixtures/f62_vs_fade255.hex")),
    );
    let s16 = unhex(include_str!("fixtures/f62_vs_s16_in.hex"));
    assert_bytes_eq(
        "avectorscope s16",
        &run_vs(&s16, AV_SAMPLE_FMT_S16, "r=25:s=160x120"),
        &unhex(include_str!("fixtures/f62_vs_s16.hex")),
    );
}

#[test]
fn avectorscope_options() {
    let f = AudioVectorScopeFilter::parse("").unwrap();
    assert_eq!((f.w, f.h), (400, 400));
    assert_eq!(f.mode, 0);
    assert_eq!(f.draw, 0);
    assert_eq!(f.scale, 0);
    assert_eq!(f.contrast, [40, 160, 80, 255]);
    assert_eq!(f.fade, [15, 10, 5, 5]);
    assert_eq!(f.zoom, 1.0);
    assert!(f.swap);
    assert_eq!(f.mirror, 0);
    let f = AudioVectorScopeFilter::parse(
        "polar:r=30:s=320x240:rc=1:gc=2:bc=3:ac=4:rf=5:gf=6:bf=7:af=8:zoom=2.5:draw=aaline:scale=sqrt:swap=0:mirror=xy",
    )
    .unwrap();
    assert_eq!((f.w, f.h), (320, 240));
    assert_eq!(f.mode, 2);
    assert_eq!(f.draw, 2);
    assert_eq!(f.scale, 1);
    assert_eq!(f.contrast, [1, 2, 3, 4]);
    assert_eq!(f.fade, [5, 6, 7, 8]);
    assert_eq!(f.zoom, 2.5);
    assert!(!f.swap);
    assert_eq!(f.mirror, 3);
    assert_eq!(f.frame_rate, AVRational::new(30, 1));
    assert!(AudioVectorScopeFilter::parse("mode=bogus").is_err());
    assert!(AudioVectorScopeFilter::parse("rc=256").is_err());
    assert!(AudioVectorScopeFilter::parse("zoom=11").is_err());
    assert!(AudioVectorScopeFilter::parse("swap=maybe").is_err());
}

// ====================================================================== aiir

fn run_aiir(raw: &[u8], fmt: i32, args: &str) -> Vec<u8> {
    let link = audio_link(fmt, 2, 3);
    let mut f = AudioIirFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let fr = whole_frame(raw, fmt, 2);
    let o = f.filter_frame(&link, fr).unwrap();
    frame_to_packed(&o)
}

#[test]
fn aiir_oracle() {
    let f64in = unhex(include_str!("fixtures/f62_aiir_in_f64.hex"));
    let zp = "z=0.3+0.4i 0.3-0.4i:p=0.1+0.2i 0.1-0.2i";
    assert_bytes_eq(
        "aiir default",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, ""),
        &unhex(include_str!("fixtures/f62_aiir_default.hex")),
    );
    assert_bytes_eq(
        "aiir zp serial",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, zp),
        &unhex(include_str!("fixtures/f62_aiir_zp_serial.hex")),
    );
    assert_bytes_eq(
        "aiir zp parallel",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, &format!("{zp}:r=p")),
        &unhex(include_str!("fixtures/f62_aiir_zp_parallel.hex")),
    );
    assert_bytes_eq(
        "aiir zp direct",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, &format!("{zp}:r=d")),
        &unhex(include_str!("fixtures/f62_aiir_zp_direct.hex")),
    );
    assert_bytes_eq(
        "aiir tf direct",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, "f=tf:z=0.5 0.2:p=1 0.3:r=d"),
        &unhex(include_str!("fixtures/f62_aiir_tf_direct.hex")),
    );
    assert_bytes_eq(
        "aiir pr",
        &run_aiir(
            &f64in,
            AV_SAMPLE_FMT_DBLP,
            "f=pr:z=0.7+0.5r 0.7-0.5r:p=0.4+0.3r 0.4-0.3r",
        ),
        &unhex(include_str!("fixtures/f62_aiir_pr.hex")),
    );
    assert_bytes_eq(
        "aiir lattice",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, "f=ll:r=d:p=1 0.5 0.25:z=1 0.5"),
        &unhex(include_str!("fixtures/f62_aiir_lattice.hex")),
    );
    assert_bytes_eq(
        "aiir nonorm",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, &format!("n=0:{zp}")),
        &unhex(include_str!("fixtures/f62_aiir_nonorm.hex")),
    );
    let f32in = unhex(include_str!("fixtures/f62_aiir_in_f32.hex"));
    assert_bytes_eq(
        "aiir flt",
        &run_aiir(&f32in, AV_SAMPLE_FMT_FLTP, &format!("e=flt:{zp}")),
        &unhex(include_str!("fixtures/f62_aiir_flt.hex")),
    );
    let s16in = unhex(include_str!("fixtures/f62_aiir_in_s16.hex"));
    assert_bytes_eq(
        "aiir i16",
        &run_aiir(&s16in, AV_SAMPLE_FMT_S16P, &format!("e=i16:{zp}")),
        &unhex(include_str!("fixtures/f62_aiir_i16.hex")),
    );
    let s32in = unhex(include_str!("fixtures/f62_aiir_in_s32.hex"));
    assert_bytes_eq(
        "aiir i32",
        &run_aiir(&s32in, AV_SAMPLE_FMT_S32P, &format!("e=i32:{zp}")),
        &unhex(include_str!("fixtures/f62_aiir_i32.hex")),
    );
    assert_bytes_eq(
        "aiir sf",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, "f=sf:r=d:z=1 2:p=1 0.5"),
        &unhex(include_str!("fixtures/f62_aiir_sf.hex")),
    );
    assert_bytes_eq(
        "aiir sp",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, "f=sp:z=1+0.5i 1-0.5i:p=0.5+0.2i 0.5-0.2i"),
        &unhex(include_str!("fixtures/f62_aiir_sp.hex")),
    );
    assert_bytes_eq(
        "aiir pd",
        &run_aiir(&f64in, AV_SAMPLE_FMT_DBLP, "f=pd:z=0.7+30d 0.7-30d:p=0.4+20d 0.4-20d"),
        &unhex(include_str!("fixtures/f62_aiir_pd.hex")),
    );
}

#[test]
fn aiir_options() {
    let f = AudioIirFilter::parse("").unwrap();
    assert_eq!(f.opts.a_str, "1+0i 1-0i");
    assert_eq!(f.opts.b_str, "1+0i 1-0i");
    assert_eq!(f.opts.g_str, "1|1");
    assert_eq!(f.opts.format, 1);
    assert_eq!(f.opts.process, 1);
    assert_eq!(f.opts.precision, 0);
    assert!(f.opts.normalize);
    assert_eq!(f.opts.mix, 1.0);
    assert_eq!(f.opts.dry_gain, 1.0);
    assert_eq!(f.opts.wet_gain, 1.0);
    assert!(!f.opts.response);
    assert_eq!(f.opts.ir_channel, 0);
    assert_eq!((f.opts.w, f.opts.h), (1280, 720));
    assert_eq!(f.opts.rate, AVRational::new(25, 1));
    let f = AudioIirFilter::parse(
        "z=1 0.5:p=1 0.2:k=2|3:dry=0.5:wet=0.25:f=pr:r=d:e=i32:n=0:mix=0.5:channel=3:size=320x240:rate=30",
    )
    .unwrap();
    assert_eq!(f.opts.b_str, "1 0.5");
    assert_eq!(f.opts.a_str, "1 0.2");
    assert_eq!(f.opts.g_str, "2|3");
    assert_eq!(f.opts.format, 2);
    assert_eq!(f.opts.process, 0);
    assert_eq!(f.opts.precision, 2);
    assert!(!f.opts.normalize);
    assert_eq!(f.opts.mix, 0.5);
    assert_eq!(f.opts.ir_channel, 3);
    assert_eq!((f.opts.w, f.opts.h), (320, 240));
    assert!(AudioIirFilter::parse("format=5").is_err());
    assert!(AudioIirFilter::parse("process=3").is_err());
    assert!(AudioIirFilter::parse("precision=4").is_err());
    assert!(AudioIirFilter::parse("mix=2").is_err());
    assert!(AudioIirFilter::parse("normalize=x").is_err());
    // process modes unavailable for transfer-function coefficients
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, 3);
    let mut f = AudioIirFilter::parse("f=tf:r=s").unwrap();
    assert_eq!(
        f.configure(&link),
        Err(rustmpeg_util::error::AVERROR_PATCHWELCOME)
    );
    let mut f = AudioIirFilter::parse("f=tf:r=p").unwrap();
    assert_eq!(
        f.configure(&link),
        Err(rustmpeg_util::error::AVERROR_PATCHWELCOME)
    );
    let mut f = AudioIirFilter::parse("f=ll:r=s").unwrap();
    assert_eq!(
        f.configure(&link),
        Err(rustmpeg_util::error::AVERROR_PATCHWELCOME)
    );
}

// ============================================================ dialoguenhance

fn run_dlg(raw: &[u8], args: &str) -> Vec<u8> {
    let link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3);
    let mut f = DialogueEnhanceFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let fr = whole_frame(raw, AV_SAMPLE_FMT_FLTP, 2);
    let mut out = Vec::new();
    if let Ok(o) = f.filter_frame(&link, fr) {
        out.extend(frame_to_packed(&o));
    }
    for o in f.drain() {
        out.extend(frame_to_packed(&o));
    }
    out
}

#[test]
fn dialoguenhance_oracle() {
    let raw = unhex(include_str!("fixtures/f62_dlg_in.hex"));
    assert_bytes_eq(
        "dialoguenhance default",
        &run_dlg(&raw, ""),
        &unhex(include_str!("fixtures/f62_dlg_default.hex")),
    );
    assert_bytes_eq(
        "dialoguenhance custom",
        &run_dlg(&raw, "original=0.5:enhance=2:voice=8"),
        &unhex(include_str!("fixtures/f62_dlg_custom.hex")),
    );
    assert_bytes_eq(
        "dialoguenhance enhance 0",
        &run_dlg(&raw, "original=1:enhance=0"),
        &unhex(include_str!("fixtures/f62_dlg_enh0.hex")),
    );
    let tail = unhex(include_str!("fixtures/f62_dlg_in_tail.hex"));
    assert_bytes_eq(
        "dialoguenhance tail",
        &run_dlg(&tail, ""),
        &unhex(include_str!("fixtures/f62_dlg_tail.hex")),
    );
}

#[test]
fn dialoguenhance_enh0() {
    let raw = unhex(include_str!("fixtures/f62_dlg_in.hex"));
    assert_bytes_eq(
        "dialoguenhance enhance 0",
        &run_dlg(&raw, "original=1:enhance=0"),
        &unhex(include_str!("fixtures/f62_dlg_enh0.hex")),
    );
}

#[test]
fn dialoguenhance_options() {
    let f = DialogueEnhanceFilter::parse("").unwrap();
    assert_eq!(f.original, 1.0);
    assert_eq!(f.enhance, 1.0);
    assert_eq!(f.voice, 2.0);
    let f = DialogueEnhanceFilter::parse("0.25:2:16").unwrap();
    assert_eq!(f.original, 0.25);
    assert_eq!(f.enhance, 2.0);
    assert_eq!(f.voice, 16.0);
    assert!(DialogueEnhanceFilter::parse("original=2").is_err());
    assert!(DialogueEnhanceFilter::parse("enhance=4").is_err());
    assert!(DialogueEnhanceFilter::parse("voice=1").is_err());
    // fft_size selection by sample rate (fft_size / 4 overlap).
    let mut link = audio_link(AV_SAMPLE_FMT_FLTP, 2, 3);
    for (sr, want) in [(44100, (2048, 512)), (51000, (4096, 1024)), (110000, (8192, 2048))] {
        link.sample_rate = sr;
        let mut f = DialogueEnhanceFilter::parse("").unwrap();
        f.configure(&link).unwrap();
        assert_eq!((f.fft_size, f.overlap), want, "sample rate {sr}");
    }
    // DBLP is a documented limit (no double-precision RDFT in the crate).
    let db = audio_link(AV_SAMPLE_FMT_DBLP, 2, 3);
    let mut f = DialogueEnhanceFilter::parse("").unwrap();
    assert!(f.configure(&db).is_err());
}
