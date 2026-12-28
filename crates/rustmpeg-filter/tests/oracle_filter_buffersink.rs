//! Oracle differential for `libavfilter/buffersink.c` (release/9.1).
//!
//! The golden transcript under `tests/fixtures/oracle_filter_buffersink.txt`
//! was produced by a gcc `-O2 -fwrapv` C harness that `#include`s the
//! verbatim upstream `buffersink.c` and links the FFmpeg 9.1 static build
//! (`/home/vscode/ffmpeg9-inst`, `--disable-asm --enable-static`). The
//! harness drives the private `BufferSinkContext` and the static
//! `init_video`/`init_audio`/`activate`/`config_input_audio`/
//! `vsink_query_formats`/`asink_query_formats` functions directly, and
//! drives `av_buffersink_*` through a real `buffer`/`abuffer` ->
//! `buffersink`/`abuffersink` graph; scenario H hand-builds a two-filter
//! graph with a custom activating source so the `ff_filter_graph_run_once`
//! pull path is exercised deterministically. Every line is deterministic.
//!
//! This test replays the same scenarios against
//! `rustmpeg_filter::buffersink` and compares the transcript byte-for-byte.
//! The Rust port has no graph scheduler, so the graph-based sections are
//! replayed by seeding the input link with the values the graph negotiation
//! would have produced and by wiring a standalone source-filter activate
//! callback (documented in the module docs).
//!
//! Video frame checksums sum the *logical* (unaligned) plane bytes so they
//! are independent of the allocator's plane alignment, which differs
//! between the C and Rust `frame.c` ports (C aligns chroma to 32 bytes on
//! this host, the Rust port to 64).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use rustmpeg_filter::buffersink;
use rustmpeg_filter::buffersink::{
    abuffersink_class, activate, asink_query_formats, av_buffersink_get_alpha_mode,
    av_buffersink_get_channels, av_buffersink_get_ch_layout, av_buffersink_get_chroma_location,
    av_buffersink_get_color_range, av_buffersink_get_colorspace, av_buffersink_get_format,
    av_buffersink_get_frame, av_buffersink_get_frame_flags, av_buffersink_get_frame_rate,
    av_buffersink_get_hw_frames_ctx, av_buffersink_get_h, av_buffersink_get_sample_aspect_ratio,
    av_buffersink_get_sample_rate, av_buffersink_get_samples, av_buffersink_get_side_data,
    av_buffersink_get_time_base, av_buffersink_get_type, av_buffersink_get_w,
    av_buffersink_set_frame_size, buffersink_class,
    config_input_audio, ff_asink_abuffer, ff_avfilter_link_set_in_status, ff_filter_frame,
    ff_framequeue_queued_frames, ff_vsink_buffer, init_audio, init_video, vsink_query_formats,
    AVFilterContext, AVFilterFormatsConfig, AVFilterGraph, AVFilterLink, AV_BUFFERSINK_FLAG_NO_REQUEST,
    AV_BUFFERSINK_FLAG_PEEK, AVCOL_RANGE_UNSPECIFIED, AVCOL_SPC_UNSPECIFIED,
    AVALPHA_MODE_UNSPECIFIED, AVCHROMA_LOC_UNSPECIFIED, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
    FFERROR_BUFFERSRC_EMPTY, GraphFilter, SourceActivateFn,
};
use rustmpeg_util::error::AVERROR_EOF;
use rustmpeg_util::frame::{
    av_frame_get_buffer, AVBuffer, AVChannelLayout, AVFrame, AV_CHANNEL_ORDER_CUSTOM,
    AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC,
};
use rustmpeg_util::log::{
    av_log_default_callback, av_log_set_callback, av_log_set_level, AV_LOG_QUIET,
};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16,
};

const ORACLE: &str = include_str!("fixtures/oracle_filter_buffersink.txt");

// ------------------------------------------------------------- transcript

struct Transcript {
    out: String,
}

impl Transcript {
    fn new() -> Self {
        Self { out: String::new() }
    }

    fn line(&mut self, s: String) {
        self.out.push_str(&s);
        self.out.push('\n');
    }

    fn pint(&mut self, k: &str, v: i32) {
        self.line(format!("{k}={v}"));
    }
}

/// C `int` return convention for the Rust `Result<(), i32>` helpers.
fn ret(r: Result<(), i32>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) => e,
    }
}

// ------------------------------------------------------------- log capture

static LOG_MESSAGES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn capture_log(_avcl: Option<&OptObject>, _level: i32, msg: &str) {
    LOG_MESSAGES.lock().unwrap().push(msg.to_string());
}

// ---------------------------------------------------------------- frames

/// Logical (unaligned) plane bytes for 8-bit yuv420p.
fn yuv420p_plane_size(w: i32, h: i32, i: usize) -> i64 {
    if i == 0 {
        i64::from(w) * i64::from(h)
    } else {
        i64::from((w + 1) / 2) * i64::from((h + 1) / 2)
    }
}

/// yuv420p frame with a deterministic logical-plane payload.
fn video_frame(pts: i64, format: i32, w: i32, h: i32, fill: u8) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = format;
    f.width = w;
    f.height = h;
    f.pts = pts;
    f.time_base = AVRational::new(1, 25);
    f.sample_aspect_ratio = AVRational::new(1, 1);
    assert!(av_frame_get_buffer(&mut f, 0) >= 0);
    for i in 0..4 {
        if !f.plane_exists(i) {
            break;
        }
        let n = yuv420p_plane_size(w, h, i).max(0) as usize;
        for b in f.plane_mut(i).iter_mut().take(n) {
            *b = fill.wrapping_add(i as u8);
        }
    }
    f
}

/// s16 stereo frame with a deterministic byte ramp payload.
fn audio_frame(pts: i64, format: i32, nb_samples: i32, channels: i32, rate: i32, fill: u8) -> AVFrame {
    let mut f = AVFrame::new();
    let planar = av_sample_fmt_is_planar(format);
    let planes = if planar { channels } else { 1 };
    let bps = av_get_bytes_per_sample(format);
    let ls = nb_samples * bps * if planar { 1 } else { channels };
    f.format = format;
    f.nb_samples = nb_samples;
    f.pts = pts;
    f.sample_rate = rate;
    f.ch_layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_NATIVE,
        nb_channels: channels,
        mask: if channels == 2 { 0x3 } else { 0x4 },
        map: Vec::new(),
    };
    f.time_base = AVRational::new(1, rate);
    assert!(av_frame_get_buffer(&mut f, 0) >= 0);
    for i in 0..planes.max(0) as usize {
        for (j, b) in f.plane_mut(i).iter_mut().take(ls.max(0) as usize).enumerate() {
            *b = fill.wrapping_add(j as u8);
        }
    }
    f
}

fn frame_sum(f: &AVFrame) -> i64 {
    let planar = av_sample_fmt_is_planar(f.format);
    let planes = if f.nb_samples > 0 {
        if planar { f.ch_layout.nb_channels } else { 1 }
    } else {
        4
    };
    let bps = av_get_bytes_per_sample(f.format);
    let mut sum: i64 = 0;
    for i in 0..planes.max(0) as usize {
        if !f.plane_exists(i) {
            continue;
        }
        if f.nb_samples > 0 {
            let ls = f.nb_samples * bps * if planar { 1 } else { f.ch_layout.nb_channels };
            for &b in f.plane(i).iter().take(ls.max(0) as usize) {
                sum += i64::from(b);
            }
        } else {
            let n = yuv420p_plane_size(f.width, f.height, i).max(0) as usize;
            for &b in f.plane(i).iter().take(n) {
                sum += i64::from(b);
            }
        }
    }
    sum
}

fn dump_frame(t: &mut Transcript, label: &str, ret: i32, f: &AVFrame) {
    if ret < 0 {
        t.line(format!("{label} ret={ret}"));
        return;
    }
    let p = f.plane(0);
    let b = |i: usize| -> u8 { p.get(i).copied().unwrap_or(0) };
    t.line(format!(
        "{label} ret={ret} pts={} fmt={} w={} h={} tb={}/{} sar={}/{} b0={:02x}{:02x}{:02x}{:02x} sum={}",
        f.pts,
        f.format,
        f.width,
        f.height,
        f.time_base.num,
        f.time_base.den,
        f.sample_aspect_ratio.num,
        f.sample_aspect_ratio.den,
        b(0),
        b(1),
        b(2),
        b(3),
        frame_sum(f),
    ));
}

fn dump_audio(t: &mut Transcript, label: &str, ret: i32, f: &AVFrame) {
    if ret < 0 {
        t.line(format!("{label} ret={ret}"));
        return;
    }
    let p = f.plane(0);
    let b = |i: usize| -> u8 { p.get(i).copied().unwrap_or(0) };
    t.line(format!(
        "{label} ret={ret} pts={} nb_samples={} fmt={} ch={} sr={} b0={:02x} b1={:02x} b2={:02x} b3={:02x} sum={}",
        f.pts,
        f.nb_samples,
        f.format,
        f.ch_layout.nb_channels,
        f.sample_rate,
        b(0),
        b(1),
        b(2),
        b(3),
        frame_sum(f),
    ));
}

/// `dump_list` (C `AVFilterFormats *`): an empty Rust list mirrors NULL.
fn dump_formats(t: &mut Transcript, label: &str, fmts: &[i32]) {
    if fmts.is_empty() {
        t.line(format!("{label} null"));
        return;
    }
    let mut s = format!("{label} n={}:", fmts.len());
    for v in fmts {
        s.push_str(&format!(" {v}"));
    }
    t.line(s);
}

fn dump_layout(t: &mut Transcript, label: &str, cl: &AVChannelLayout) {
    t.line(format!(
        "{label} order={} ch={} mask=0x{:x}",
        cl.order, cl.nb_channels, cl.mask
    ));
}

// ------------------------------------------------------- graph seeding

/// Wire a source whose activate always reports `FFERROR_BUFFERSRC_EMPTY`
/// (the standalone model of a drained `buffer` source).
fn wire_empty_source(ctx: &mut AVFilterContext) {
    let src: SourceActivateFn =
        Rc::new(RefCell::new(|_link: &mut AVFilterLink| FFERROR_BUFFERSRC_EMPTY));
    let graph = Rc::new(RefCell::new(AVFilterGraph {
        filters: vec![GraphFilter {
            ready: 0,
            activate: Some(src),
        }],
    }));
    ctx.graph = Some(graph);
}

/// Seed the input link the way `avfilter_graph_config` would for a
/// `buffer` source with `video_size=WxH:pix_fmt=yuv420p:time_base=1/25`.
fn setup_video_graph(ctx: &mut AVFilterContext, w: i32, h: i32) {
    wire_empty_source(ctx);
    let l = &mut ctx.inputs[0];
    l.type_ = AVMEDIA_TYPE_VIDEO;
    l.format = AV_PIX_FMT_YUV420P;
    l.w = w;
    l.h = h;
    l.time_base = AVRational::new(1, 25);
    l.sample_aspect_ratio = AVRational::new(0, 1);
    l.colorspace = AVCOL_SPC_UNSPECIFIED;
    l.color_range = AVCOL_RANGE_UNSPECIFIED;
    l.alpha_mode = AVALPHA_MODE_UNSPECIFIED;
    l.chroma_location = AVCHROMA_LOC_UNSPECIFIED;
    l.frame_rate = AVRational::new(0, 1);
    l.cfg_format = AV_PIX_FMT_YUV420P;
    l.cfg_w = w;
    l.cfg_h = h;
    l.min_samples = 0;
    l.max_samples = 0;
}

/// Seed the input link the way `avfilter_graph_config` would for an
/// `abuffer` source with
/// `sample_rate=48000:sample_fmt=s16:channel_layout=stereo:time_base=1/48000`.
fn setup_audio_graph(ctx: &mut AVFilterContext) {
    wire_empty_source(ctx);
    let l = &mut ctx.inputs[0];
    l.type_ = AVMEDIA_TYPE_AUDIO;
    l.format = AV_SAMPLE_FMT_S16;
    l.sample_rate = 48000;
    l.ch_layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_NATIVE,
        nb_channels: 2,
        mask: 3,
        map: Vec::new(),
    };
    l.time_base = AVRational::new(1, 48000);
    l.frame_rate = AVRational::new(0, 1);
    l.cfg_format = AV_SAMPLE_FMT_S16;
    l.min_samples = 0;
    l.max_samples = 0;
}

// ---------------------------------------------------------------- replay

fn replay() -> String {
    let mut t = Transcript::new();

    // === A video basic ===
    t.line("=== A video basic ===".to_string());
    {
        let mut ctx = AVFilterContext::new_buffersink(Some("sink"));
        setup_video_graph(&mut ctx, 64, 48);
        // The C harness used a real buffer -> buffersink graph; avfilter_graph_config
        // ran init_video (warning_limit = 100).
        init_video(&mut ctx).unwrap();
        t.line(format!(
            "A01 warning_limit={} frame_size={} nb_pix={} pix_null={} nb_cs={} nb_cr={} nb_am={} nb_cl={}",
            ctx.priv_.warning_limit,
            ctx.priv_.frame_size,
            ctx.priv_.nb_pixel_formats,
            i32::from(ctx.priv_.pixel_formats.is_empty()),
            ctx.priv_.nb_colorspaces,
            ctx.priv_.nb_colorranges,
            ctx.priv_.nb_alphamodes,
            ctx.priv_.nb_chromalocations,
        ));

        for i in 0..3 {
            let f = video_frame(10 + 10 * i, AV_PIX_FMT_YUV420P, 64, 48, 0x10 + 0x10 * i as u8);
            let r = ret(ff_filter_frame(&mut ctx, f));
            t.pint(&format!("A02 add[{i}] ret"), r);
        }
        t.pint(
            "A03 queued",
            ff_framequeue_queued_frames(&ctx.inputs[0].fifo) as i32,
        );

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_frame(&mut t, "A04", r, &out);

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_PEEK);
        dump_frame(&mut t, "A05", r, &out);
        t.line(format!(
            "A06 queued_after_peek={} peeked={}",
            ff_framequeue_queued_frames(&ctx.inputs[0].fifo),
            i32::from(ctx.priv_.peeked_frame.is_some()),
        ));

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_PEEK);
        dump_frame(&mut t, "A05b", r, &out);
        t.line(format!(
            "A06b queued_after_peek2={} peeked={}",
            ff_framequeue_queued_frames(&ctx.inputs[0].fifo),
            i32::from(ctx.priv_.peeked_frame.is_some()),
        ));

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_frame(&mut t, "A07", r, &out);
        t.pint(
            "A08 peeked_after_consume",
            i32::from(ctx.priv_.peeked_frame.is_some()),
        );

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_NO_REQUEST);
        dump_frame(&mut t, "A09", r, &out);

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_NO_REQUEST);
        t.pint("A10 norequest_empty ret", r);

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        t.pint("A11 empty ret", r);

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(
            &mut ctx,
            &mut out,
            AV_BUFFERSINK_FLAG_PEEK | AV_BUFFERSINK_FLAG_NO_REQUEST,
        );
        t.pint("A11b peek_norequest ret", r);

        ff_avfilter_link_set_in_status(&mut ctx, AVERROR_EOF, 35);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        t.pint("A12 eof ret", r);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        t.pint("A13 eof_again ret", r);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_NO_REQUEST);
        t.pint("A13b eof_norequest ret", r);

        t.line(format!(
            "A14 type={} tb={}/{} fmt={} w={} h={} sar={}/{} cs={} cr={} am={} cl={}",
            av_buffersink_get_type(&ctx),
            av_buffersink_get_time_base(&ctx).num,
            av_buffersink_get_time_base(&ctx).den,
            av_buffersink_get_format(&ctx),
            av_buffersink_get_w(&ctx),
            av_buffersink_get_h(&ctx),
            av_buffersink_get_sample_aspect_ratio(&ctx).num,
            av_buffersink_get_sample_aspect_ratio(&ctx).den,
            av_buffersink_get_colorspace(&ctx),
            av_buffersink_get_color_range(&ctx),
            av_buffersink_get_alpha_mode(&ctx),
            av_buffersink_get_chroma_location(&ctx),
        ));
        t.line(format!(
            "A15 fr={}/{} sr={} ch={} hw={}",
            av_buffersink_get_frame_rate(&ctx).num,
            av_buffersink_get_frame_rate(&ctx).den,
            av_buffersink_get_sample_rate(&ctx),
            av_buffersink_get_channels(&ctx),
            i32::from(av_buffersink_get_hw_frames_ctx(&ctx).is_some()),
        ));

        buffersink::uninit(&mut ctx);
        t.pint(
            "A16 uninit peeked",
            i32::from(ctx.priv_.peeked_frame.is_some()),
        );
    }

    // === B activate ===
    t.line("=== B activate ===".to_string());
    {
        let mut ctx = AVFilterContext::new_buffersink(Some("sink"));
        setup_video_graph(&mut ctx, 2, 2);
        init_video(&mut ctx).unwrap();
        for i in 0..100 {
            let f = video_frame(i, AV_PIX_FMT_YUV420P, 2, 2, i as u8);
            ff_filter_frame(&mut ctx, f).unwrap();
        }
        LOG_MESSAGES.lock().unwrap().clear();
        let r = activate(&mut ctx);
        let logs = LOG_MESSAGES.lock().unwrap().clone();
        t.line(format!(
            "B01 ret={} warning_limit={} logs={}",
            r,
            ctx.priv_.warning_limit,
            logs.len()
        ));
        for (i, l) in logs.iter().enumerate() {
            // The captured av_log message already ends with '\n' (the C
            // printf("%s") adds none).
            t.out.push_str(&format!("B02 log[{i}]={l}"));
        }
        for i in 0..900 {
            let f = video_frame(i, AV_PIX_FMT_YUV420P, 2, 2, i as u8);
            ff_filter_frame(&mut ctx, f).unwrap();
        }
        activate(&mut ctx);
        t.line(format!("B03 warning_limit={}", ctx.priv_.warning_limit));
        activate(&mut ctx);
        t.line(format!("B04 warning_limit={}", ctx.priv_.warning_limit));
        ctx.priv_.warning_limit = 0;
        activate(&mut ctx);
        t.line(format!("B05 zero_limit={}", ctx.priv_.warning_limit));
    }

    // === C init_video ===
    t.line("=== C init_video ===".to_string());
    {
        let mut ctx = AVFilterContext::new_buffersink(Some("sink"));
        setup_video_graph(&mut ctx, 2, 2);
        let buf = &mut ctx.priv_;
        buf.pixel_formats = vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24];
        buf.nb_pixel_formats = 2;
        buf.colorspaces = vec![2]; // BT709
        buf.nb_colorspaces = 1;
        buf.colorranges = vec![1]; // MPEG
        buf.nb_colorranges = 1;
        buf.alphamodes = vec![1]; // PREMULTIPLIED
        buf.nb_alphamodes = 1;
        buf.chromalocations = vec![2]; // CENTER
        buf.nb_chromalocations = 1;

        let r = ret(init_video(&mut ctx));
        t.line(format!(
            "C01 init={} warning_limit={}",
            r, ctx.priv_.warning_limit
        ));
        let mut s = format!("C02 pix n={}:", ctx.priv_.nb_pixel_formats);
        for i in 0..3 {
            s.push_str(&format!(" {}", ctx.priv_.pixel_formats[i]));
        }
        t.line(s);
        let mut s = format!("C03 cs n={}:", ctx.priv_.nb_colorspaces);
        for i in 0..2 {
            s.push_str(&format!(" {}", ctx.priv_.colorspaces[i]));
        }
        t.line(s);
        let mut s = format!("C04 cr n={}:", ctx.priv_.nb_colorranges);
        for i in 0..2 {
            s.push_str(&format!(" {}", ctx.priv_.colorranges[i]));
        }
        t.line(s);
        let mut s = format!("C05 am n={}:", ctx.priv_.nb_alphamodes);
        for i in 0..2 {
            s.push_str(&format!(" {}", ctx.priv_.alphamodes[i]));
        }
        t.line(s);
        let mut s = format!("C06 cl n={}:", ctx.priv_.nb_chromalocations);
        for i in 0..2 {
            s.push_str(&format!(" {}", ctx.priv_.chromalocations[i]));
        }
        t.line(s);

        let r = ret(init_video(&mut ctx));
        let mut s = format!("C01b init2={} pixlen={}", r, ctx.priv_.nb_pixel_formats);
        for i in 0..3 {
            s.push_str(&format!(" {}", ctx.priv_.pixel_formats[i]));
        }
        t.line(s);

        let mut cin = AVFilterFormatsConfig::default();
        let mut cout = AVFilterFormatsConfig::default();
        let r = ret(vsink_query_formats(&ctx, &mut cin, &mut cout));
        t.pint("C07 query", r);
        dump_formats(&mut t, "C08 in.formats", &cin.formats);
        dump_formats(&mut t, "C09 out.formats", &cout.formats);
        dump_formats(&mut t, "C10 in.color_spaces", &cin.color_spaces);
        dump_formats(&mut t, "C11 in.color_ranges", &cin.color_ranges);
        dump_formats(&mut t, "C12 in.alpha_modes", &cin.alpha_modes);
        dump_formats(&mut t, "C13 in.chroma_locations", &cin.chroma_locations);
        dump_formats(&mut t, "C14 out.color_spaces", &cout.color_spaces);

        let mut in2 = AVFilterFormatsConfig::default();
        in2.formats = vec![AV_PIX_FMT_YUV444P];
        let mut out2 = AVFilterFormatsConfig::default();
        let r = ret(vsink_query_formats(&ctx, &mut in2, &mut out2));
        t.pint("C15 query_preset", r);
        dump_formats(&mut t, "C16 in2.formats", &in2.formats);
    }

    // === D init_audio ===
    t.line("=== D init_audio ===".to_string());
    {
        let mut ctx = AVFilterContext::new_abuffersink(Some("sink"));
        setup_audio_graph(&mut ctx);
        let buf = &mut ctx.priv_;
        buf.sample_formats = vec![AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLTP];
        buf.nb_sample_formats = 2;
        buf.samplerates = vec![44100, 48000];
        buf.nb_samplerates = 2;
        buf.channel_layouts = vec![
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels: 2,
                mask: 0x3,
                map: Vec::new(),
            },
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels: 1,
                mask: 0x4,
                map: Vec::new(),
            },
        ];
        buf.nb_channel_layouts = 2;

        let r = ret(init_audio(&mut ctx));
        t.line(format!(
            "D01 init={} warning_limit={}",
            r, ctx.priv_.warning_limit
        ));
        let mut s = format!("D02 sf n={}:", ctx.priv_.nb_sample_formats);
        for i in 0..3 {
            s.push_str(&format!(" {}", ctx.priv_.sample_formats[i]));
        }
        t.line(s);
        let mut s = format!("D03 sr n={}:", ctx.priv_.nb_samplerates);
        for i in 0..3 {
            s.push_str(&format!(" {}", ctx.priv_.samplerates[i]));
        }
        t.line(s);
        let mut s = format!("D04 cl n={}:", ctx.priv_.nb_channel_layouts);
        for i in 0..3 {
            s.push_str(&format!(" {}ch", ctx.priv_.channel_layouts[i].nb_channels));
        }
        t.line(s);

        let r = ret(init_audio(&mut ctx));
        let mut s = format!("D01b init2={} sflen={}", r, ctx.priv_.nb_sample_formats);
        for i in 0..3 {
            s.push_str(&format!(" {}", ctx.priv_.sample_formats[i]));
        }
        t.line(s);

        let mut cin = AVFilterFormatsConfig::default();
        let mut cout = AVFilterFormatsConfig::default();
        let r = ret(asink_query_formats(&ctx, &mut cin, &mut cout));
        t.pint("D05 query", r);
        dump_formats(&mut t, "D06 in.formats", &cin.formats);
        dump_formats(&mut t, "D07 out.formats", &cout.formats);
        dump_formats(&mut t, "D08 in.samplerates", &cin.samplerates);
        if let Some(cl) = cin.channel_layouts.first() {
            dump_layout(&mut t, "D09 in.channel_layouts0", cl);
        }
        if let Some(cl) = cin.channel_layouts.get(1) {
            dump_layout(&mut t, "D09b in.channel_layouts1", cl);
        }
        t.pint("D10 out.samplerates null", i32::from(cout.samplerates.is_empty()));
    }

    // === E audio samples ===
    t.line("=== E audio samples ===".to_string());
    {
        let mut ctx = AVFilterContext::new_abuffersink(Some("sink"));
        setup_audio_graph(&mut ctx);
        init_audio(&mut ctx).unwrap();
        av_buffersink_set_frame_size(&mut ctx, 1024);
        t.line(format!(
            "E01 frame_size={} min={} max={}",
            ctx.priv_.frame_size,
            ctx.inputs[0].min_samples,
            ctx.inputs[0].max_samples,
        ));

        for i in 0..3 {
            let f = audio_frame(500 * i, AV_SAMPLE_FMT_S16, 500, 2, 48000, 1 + 100 * i as u8);
            let r = ret(ff_filter_frame(&mut ctx, f));
            t.pint(&format!("E02 add[{i}] ret"), r);
        }
        t.line(format!(
            "E03 queued_frames={} queued_samples={}",
            ff_framequeue_queued_frames(&ctx.inputs[0].fifo),
            rustmpeg_filter::buffersink::ff_framequeue_queued_samples(&ctx.inputs[0].fifo),
        ));

        let mut out = AVFrame::new();
        let r = av_buffersink_get_samples(&mut ctx, &mut out, 1024);
        dump_audio(&mut t, "E04", r, &out);
        t.line(format!(
            "E05 after queued_frames={} queued_samples={}",
            ff_framequeue_queued_frames(&ctx.inputs[0].fifo),
            rustmpeg_filter::buffersink::ff_framequeue_queued_samples(&ctx.inputs[0].fifo),
        ));

        let mut out = AVFrame::new();
        let r = av_buffersink_get_samples(&mut ctx, &mut out, 1024);
        dump_audio(&mut t, "E06", r, &out);
        t.line(format!(
            "E07 after queued_frames={} queued_samples={}",
            ff_framequeue_queued_frames(&ctx.inputs[0].fifo),
            rustmpeg_filter::buffersink::ff_framequeue_queued_samples(&ctx.inputs[0].fifo),
        ));

        let mut out = AVFrame::new();
        let r = av_buffersink_get_samples(&mut ctx, &mut out, 1024);
        dump_audio(&mut t, "E08", r, &out);

        for i in 0..2 {
            // C: `uint8_t fill = 301 + 100 * i;` (mod-256 wrap).
            let fill = (301 + 100 * i) as u8;
            let f = audio_frame(1500 + 500 * i, AV_SAMPLE_FMT_S16, 500, 2, 48000, fill);
            ff_filter_frame(&mut ctx, f).unwrap();
        }
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_audio(&mut t, "E09", r, &out);
    }

    // === F config_input_audio ===
    t.line("=== F config_input_audio ===".to_string());
    {
        let mut ctx = AVFilterContext::new_abuffersink(Some("sink"));
        setup_audio_graph(&mut ctx);
        init_audio(&mut ctx).unwrap();
        let r = config_input_audio(&mut ctx);
        t.line(format!(
            "F01 ret={} min={} max={}",
            r, ctx.inputs[0].min_samples, ctx.inputs[0].max_samples
        ));
        av_buffersink_set_frame_size(&mut ctx, 512);
        t.line(format!(
            "F02 min={} max={}",
            ctx.inputs[0].min_samples, ctx.inputs[0].max_samples
        ));
        av_buffersink_set_frame_size(&mut ctx, 0);
        t.line(format!(
            "F03 min={} max={}",
            ctx.inputs[0].min_samples, ctx.inputs[0].max_samples
        ));
    }

    // === G uninit peek ===
    t.line("=== G uninit peek ===".to_string());
    {
        let mut ctx = AVFilterContext::new_buffersink(Some("sink"));
        setup_video_graph(&mut ctx, 2, 2);
        init_video(&mut ctx).unwrap();
        let f = video_frame(7, AV_PIX_FMT_YUV420P, 2, 2, 7);
        ff_filter_frame(&mut ctx, f).unwrap();
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_PEEK);
        t.line(format!(
            "G01 ret={} peeked={}",
            r,
            i32::from(ctx.priv_.peeked_frame.is_some())
        ));
        buffersink::uninit(&mut ctx);
        t.pint(
            "G02 uninit peeked",
            i32::from(ctx.priv_.peeked_frame.is_some()),
        );
    }

    // === H graph source ===
    t.line("=== H graph source ===".to_string());
    {
        let mut ctx = AVFilterContext::new_buffersink(Some("sink"));
        let l = &mut ctx.inputs[0];
        l.type_ = AVMEDIA_TYPE_VIDEO;
        l.format = AV_PIX_FMT_YUV420P;
        l.w = 2;
        l.h = 2;
        l.time_base = AVRational::new(1, 25);
        l.sample_aspect_ratio = AVRational::new(0, 1);
        l.colorspace = AVCOL_SPC_UNSPECIFIED;
        l.color_range = AVCOL_RANGE_UNSPECIFIED;
        l.alpha_mode = AVALPHA_MODE_UNSPECIFIED;
        l.chroma_location = AVCHROMA_LOC_UNSPECIFIED;
        l.frame_rate = AVRational::new(0, 1);
        l.cfg_format = AV_PIX_FMT_YUV420P;
        l.cfg_w = 2;
        l.cfg_h = 2;
        init_video(&mut ctx).unwrap();

        let pending = Rc::new(Cell::new(3));
        let mode = Rc::new(Cell::new(0));
        let p2 = pending.clone();
        let m2 = mode.clone();
        let src: SourceActivateFn = Rc::new(RefCell::new(move |link: &mut AVFilterLink| {
            if m2.get() == 1 || p2.get() <= 0 {
                return FFERROR_BUFFERSRC_EMPTY;
            }
            let n = p2.get();
            let f = video_frame(100 + (10 - n), AV_PIX_FMT_YUV420P, 2, 2, n as u8);
            rustmpeg_filter::buffersink::ff_framequeue_add(&mut link.fifo, f);
            p2.set(n - 1);
            0
        }));
        let graph = Rc::new(RefCell::new(AVFilterGraph {
            filters: vec![GraphFilter {
                ready: 0,
                activate: Some(src),
            }],
        }));
        ctx.graph = Some(graph);

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_frame(&mut t, "H01", r, &out);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_frame(&mut t, "H02", r, &out);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_frame(&mut t, "H03", r, &out);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        t.pint("H04 drained ret", r);

        pending.set(1);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_NO_REQUEST);
        t.line(format!("H05 norequest ret={} pending={}", r, pending.get()));

        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_frame(&mut t, "H05b", r, &out);

        mode.set(1);
        pending.set(0);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        t.pint("H06 empty_source ret", r);
    }

    // === I ch_layout side_data ===
    t.line("=== I ch_layout side_data ===".to_string());
    {
        let mut ctx = AVFilterContext::new_buffersink(Some("sink"));
        setup_video_graph(&mut ctx, 2, 2);
        init_video(&mut ctx).unwrap();
        ctx.inputs[0].ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: 3,
            mask: 0,
            map: Vec::new(),
        };
        let mut out = AVChannelLayout::EMPTY;
        let r = ret(av_buffersink_get_ch_layout(&ctx, &mut out));
        t.line(format!(
            "I01 ret={} order={} ch={} mask=0x{:x}",
            r, out.order, out.nb_channels, out.mask
        ));
        let mut out2 = AVChannelLayout::EMPTY;
        av_buffersink_get_ch_layout(&ctx, &mut out2).unwrap();
        t.pint("I02 ch", out2.nb_channels);

        let custom = AVChannelLayout {
            order: AV_CHANNEL_ORDER_CUSTOM,
            nb_channels: 3,
            mask: 0,
            map: vec![
                rustmpeg_util::frame::AVChannelCustom { id: 0, name: String::new() },
                rustmpeg_util::frame::AVChannelCustom { id: 1, name: String::new() },
                rustmpeg_util::frame::AVChannelCustom { id: 3, name: String::new() },
            ],
        };
        ctx.inputs[0].ch_layout = custom.clone();
        let mut out3 = AVChannelLayout::EMPTY;
        let r = ret(av_buffersink_get_ch_layout(&ctx, &mut out3));
        t.line(format!(
            "I01b ret={} order={} ch={} map0={} map1={} map2={}",
            r,
            out3.order,
            out3.nb_channels,
            out3.map[0].id,
            out3.map[1].id,
            out3.map[2].id,
        ));
        let _ = custom;
        let mut sd = rustmpeg_util::frame::AVFrameSideData {
            type_: 123,
            buf: AVBuffer::new(0),
            metadata: None,
        };
        sd.buf = AVBuffer::new(0);
        ctx.inputs[0].side_data = vec![sd];
        ctx.inputs[0].nb_side_data = 1;
        let mut nb = -1;
        let sdp = av_buffersink_get_side_data(&ctx, &mut nb);
        t.line(format!(
            "I03 nb={} same={} type={}",
            nb,
            i32::from(sdp.len() == 1),
            sdp[0].type_,
        ));
        ctx.inputs[0].side_data.clear();
        ctx.inputs[0].nb_side_data = 0;
    }

    // === J audio accessors ===
    t.line("=== J audio accessors ===".to_string());
    {
        let mut ctx = AVFilterContext::new_abuffersink(Some("sink"));
        setup_audio_graph(&mut ctx);
        init_audio(&mut ctx).unwrap();
        ctx.inputs[0].format = AV_SAMPLE_FMT_S16;
        ctx.inputs[0].sample_rate = 44100;
        ctx.inputs[0].ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 2,
            mask: 0x3,
            map: Vec::new(),
        };
        ctx.inputs[0].time_base = AVRational::new(1, 44100);
        ctx.inputs[0].frame_rate = AVRational::new(0, 0);
        t.line(format!(
            "J01 type={} tb={}/{} fmt={} sr={} ch={} fr={}/{}",
            av_buffersink_get_type(&ctx),
            av_buffersink_get_time_base(&ctx).num,
            av_buffersink_get_time_base(&ctx).den,
            av_buffersink_get_format(&ctx),
            av_buffersink_get_sample_rate(&ctx),
            av_buffersink_get_channels(&ctx),
            av_buffersink_get_frame_rate(&ctx).num,
            av_buffersink_get_frame_rate(&ctx).den,
        ));
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        t.pint("J02 empty ret", r);
    }

    // === K metadata ===
    t.line("=== K metadata ===".to_string());
    {
        let vf = ff_vsink_buffer();
        let af = ff_asink_abuffer();
        t.line(format!(
            "K01 v name={} desc={} flags_internal=0x{:x} nb_in={} nb_out={}",
            vf.p.name,
            vf.p.description.unwrap_or("(null)"),
            vf.flags_internal,
            vf.nb_inputs,
            vf.nb_outputs,
        ));
        t.line(format!(
            "K02 a name={} desc={} flags_internal=0x{:x} nb_in={} nb_out={}",
            af.p.name,
            af.p.description.unwrap_or("(null)"),
            af.flags_internal,
            af.nb_inputs,
            af.nb_outputs,
        ));
        let vc = buffersink_class();
        let ac = abuffersink_class();
        t.line(format!(
            "K03 v class={} vcat={} nopts={}",
            vc.class_name,
            vc.category,
            i32::from(!vc.option.is_empty()),
        ));
        t.line(format!(
            "K04 a class={} vcat={}",
            ac.class_name, ac.category
        ));
        for (i, o) in vc.option.iter().enumerate() {
            t.line(format!(
                "K05 vopt[{i}] name={} type=0x{:x} flags=0x{:x} min={} max={}",
                o.name,
                o.type_.0,
                o.flags,
                o.min as i64,
                o.max as i64,
            ));
        }
        for (i, o) in ac.option.iter().enumerate() {
            t.line(format!(
                "K06 aopt[{i}] name={} type=0x{:x} flags=0x{:x} min={} max={}",
                o.name,
                o.type_.0,
                o.flags,
                o.min as i64,
                o.max as i64,
            ));
        }
        t.line(format!(
            "K07 vpad name={} type={}",
            vf.p.inputs[0].name, vf.p.inputs[0].type_
        ));
        t.line(format!(
            "K08 apad name={} type={}",
            af.p.inputs[0].name, af.p.inputs[0].type_
        ));
        t.line(format!(
            "K09 voutputs={} aoutputs={}",
            i32::from(!vf.p.outputs.is_empty()),
            i32::from(!af.p.outputs.is_empty()),
        ));
    }

    // === L fresh ctx ===
    t.line("=== L fresh ctx ===".to_string());
    {
        let mut ctx = AVFilterContext::new_buffersink(Some("sink"));
        av_buffersink_set_frame_size(&mut ctx, 77);
        t.pint("L01 frame_size", ctx.priv_.frame_size as i32);
        av_buffersink_set_frame_size(&mut ctx, 0);
        t.pint("L02 frame_size", ctx.priv_.frame_size as i32);
        let r = ret(init_video(&mut ctx));
        t.line(format!(
            "L03 init={} warning_limit={}",
            r, ctx.priv_.warning_limit
        ));
    }

    // === M audio eof ===
    t.line("=== M audio eof ===".to_string());
    {
        let mut ctx = AVFilterContext::new_abuffersink(Some("sink"));
        setup_audio_graph(&mut ctx);
        init_audio(&mut ctx).unwrap();
        for i in 0..2 {
            let f = audio_frame(100 * i, AV_SAMPLE_FMT_S16, 100, 2, 48000, 3 + 10 * i as u8);
            ff_filter_frame(&mut ctx, f).unwrap();
        }
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_audio(&mut t, "M01", r, &out);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        dump_audio(&mut t, "M02", r, &out);
        ff_avfilter_link_set_in_status(&mut ctx, AVERROR_EOF, 200);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame(&mut ctx, &mut out);
        t.pint("M03 eof ret", r);
        let mut out = AVFrame::new();
        let r = av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_PEEK);
        t.pint("M04 eof_peek ret", r);
    }

    t.out
}

#[test]
fn oracle_buffersink_matches_c() {
    av_log_set_level(AV_LOG_QUIET);
    av_log_set_callback(Some(capture_log));
    let got = replay();
    av_log_set_callback(Some(av_log_default_callback));
    if got != ORACLE {
        // Print the first differing line for debugging.
        let g: Vec<&str> = got.lines().collect();
        let o: Vec<&str> = ORACLE.lines().collect();
        let mut first = None;
        for i in 0..g.len().max(o.len()) {
            let gv = g.get(i).copied().unwrap_or("<missing>");
            let ov = o.get(i).copied().unwrap_or("<missing>");
            if gv != ov {
                first = Some((i, gv, ov));
                break;
            }
        }
        panic!(
            "transcript mismatch at line {:?}: got {:?} want {:?}\n--- got (first 60) ---\n{}\n--- want (first 60) ---\n{}",
            first.map(|x| x.0),
            first.map(|x| x.1),
            first.map(|x| x.2),
            got.lines().take(60).collect::<Vec<_>>().join("\n"),
            ORACLE.lines().take(60).collect::<Vec<_>>().join("\n"),
        );
    }
}
