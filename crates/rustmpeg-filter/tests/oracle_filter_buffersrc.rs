//! Oracle differential for `libavfilter/buffersrc.c` (release/9.1).
//!
//! The golden transcript under `tests/fixtures/oracle_filter_buffersrc.txt`
//! was produced by a gcc `-O2 -fwrapv` C harness that `#include`s the
//! verbatim upstream `buffersrc.c` and links the FFmpeg 9.1 static build
//! (`/home/vscode/ffmpeg9-inst`, `--disable-asm --enable-static`). The
//! harness drives the private `BufferSourceContext` and the static
//! `init_video`/`init_audio`/`query_formats`/`config_props`/`activate`
//! functions directly, and drives `av_buffersrc_*` through a real
//! `buffer`/`abuffer` -> `buffersink` graph. Every line is deterministic
//! (frame payloads are filled with a fixed byte pattern).
//!
//! This test replays the same scenario against
//! `rustmpeg_filter::buffersrc` and compares the transcript byte-for-byte.
//! The Rust port has no graph scheduler, so the graph-based sections are
//! replayed by seeding the output link with the values the graph
//! negotiation would have produced (documented in the module docs).

use rustmpeg_filter::buffersrc;
use rustmpeg_filter::buffersrc::{
    abuffer_options, av_buffersrc_add_frame_flags, av_buffersrc_close,
    av_buffersrc_get_nb_failed_requests, av_buffersrc_get_status, av_buffersrc_parameters_alloc,
    av_buffersrc_parameters_set, av_buffersrc_write_frame, buffer_options, config_props, init_audio,
    init_video, query_formats, AVFilterFormatsConfig, AVFilterLink, AVFilterContext,
    AVCOL_RANGE_UNSPECIFIED, AVCOL_SPC_BT709, AVCOL_SPC_UNSPECIFIED,
    AV_BUFFERSRC_FLAG_NO_CHECK_FORMAT, AV_BUFFERSRC_FLAG_PUSH, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO, AVALPHA_MODE_UNSPECIFIED, AVCHROMA_LOC_LEFT,
    AVCHROMA_LOC_UNSPECIFIED,
};
use rustmpeg_util::error::AVERROR_EOF;
use rustmpeg_util::frame::{
    av_frame_new_side_data, AVBuffer, AVChannelLayout, AVFrame, AV_CHANNEL_ORDER_NATIVE,
    AV_CHANNEL_ORDER_UNSPEC,
};
use rustmpeg_util::frame_side_data::CONTENT_LIGHT_LEVEL;
use rustmpeg_util::opt::OptDefaultValue;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P};

const ORACLE: &str = include_str!("fixtures/oracle_filter_buffersrc.txt");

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

    fn pstr(&mut self, k: &str, v: &str) {
        self.line(format!("{k}={v}"));
    }

    fn pi64(&mut self, k: &str, v: i64) {
        self.line(format!("{k}={v}"));
    }

    fn pu64(&mut self, k: &str, v: u64) {
        self.line(format!("{k}={v}"));
    }

    fn pint(&mut self, k: &str, v: i32) {
        self.line(format!("{k}={v}"));
    }

    fn pg(&mut self, k: &str, v: f64) {
        self.line(format!("{k}={}", c_g17(v)));
    }

    fn phex(&mut self, k: &str, d: &[u8]) {
        let mut s = String::with_capacity(d.len() * 2);
        for b in d {
            s.push_str(&format!("{b:02x}"));
        }
        self.line(format!("{k}={s}"));
    }
}

/// C `printf("%.17g", v)`.
fn c_g17(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    // Base-10 exponent X with 10^X <= |v| < 10^(X+1).
    let mut x = v.abs().log10().floor() as i32;
    if v.abs() < 10f64.powi(x) {
        x -= 1;
    }
    if v.abs() >= 10f64.powi(x + 1) {
        x += 1;
    }
    if x < -4 || x >= 17 {
        // %e with precision 16, then strip mantissa trailing zeros.
        let s = format!("{v:.16e}");
        let (mant, exp) = s.split_once('e').unwrap();
        let mant = strip_zeros(mant);
        let exp: i32 = exp.parse().unwrap();
        format!(
            "{}e{}{:02}",
            mant,
            if exp >= 0 { "+" } else { "-" },
            exp.abs()
        )
    } else {
        // %f with precision 16 - X, then strip trailing zeros.
        let prec = (16 - x).max(0) as usize;
        strip_zeros(&format!("{v:.prec$}"))
    }
}

fn strip_zeros(s: &str) -> String {
    if !s.contains('.') {
        return s.to_string();
    }
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// C `AVFilterFormats *` / `AVFilterChannelLayouts *` count: an empty Rust
/// list mirrors the C NULL pointer, which the harness prints as -1.
fn count_or_null<T>(v: &[T]) -> i32 {
    if v.is_empty() {
        -1
    } else {
        v.len() as i32
    }
}

/// C `AVOption *` default dump: the harness prints `.const=` for
/// `AV_OPT_TYPE_CONST`, `.dbl=` for the floating-point union members and
/// `.i64=` for everything else (zero-initialised unions read as 0).
fn dump_opt_default(t: &mut Transcript, key: &str, o: &rustmpeg_util::opt::AVOption) {
    if o.type_.0 == rustmpeg_util::opt::AVOptionType::CONST.0 {
        let v = match &o.default_val {
            OptDefaultValue::Int(v) => *v,
            _ => 0,
        };
        t.pi64(&format!("{key}.const"), v);
        return;
    }
    match &o.default_val {
        OptDefaultValue::Int(v) => t.pi64(&format!("{key}.i64"), *v),
        OptDefaultValue::Double(v) => t.pg(&format!("{key}.dbl"), *v),
        OptDefaultValue::Str(_) => t.pi64(&format!("{key}.i64"), 0),
        OptDefaultValue::Rational(q) => t.pi64(&format!("{key}.i64"), q.num as i64),
        OptDefaultValue::Array(_) => t.pi64(&format!("{key}.i64"), 0),
    }
}

// ---------------------------------------------------------------- frames

/// 16x12 yuv420p frame with a deterministic payload (2304-byte buffer,
/// matching `av_frame_get_buffer` on the x86-64 oracle).
fn video_frame(pts: i64, colorspace: i32, mul: u8, add: u8) -> AVFrame {
    let mut f = AVFrame::new();
    f.width = 16;
    f.height = 12;
    f.format = AV_PIX_FMT_YUV420P;
    f.pts = pts;
    f.duration = 1;
    f.colorspace = colorspace;
    let data: Vec<u8> = (0..2304).map(|i| (i * mul as usize + add as usize) as u8).collect();
    f.buf[0] = Some(AVBuffer::from_bytes(&data));
    f
}

/// 32x24 yuv444p frame (3328-byte buffer).
fn video_frame_444(pts: i64, mul: u8, add: u8) -> AVFrame {
    let mut f = AVFrame::new();
    f.width = 32;
    f.height = 24;
    f.format = AV_PIX_FMT_YUV444P;
    f.pts = pts;
    f.duration = 1;
    let data: Vec<u8> = (0..3328).map(|i| (i * mul as usize + add as usize) as u8).collect();
    f.buf[0] = Some(AVBuffer::from_bytes(&data));
    f
}

/// s16 stereo 4-sample frame (160-byte buffer).
fn audio_frame(pts: i64, mul: u8, add: u8) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.sample_rate = 48000;
    f.nb_samples = 4;
    f.pts = pts;
    f.ch_layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_NATIVE,
        nb_channels: 2,
        mask: 3,
        map: Vec::new(),
    };
    let data: Vec<u8> = (0..160).map(|i| (i * mul as usize + add as usize) as u8).collect();
    f.buf[0] = Some(AVBuffer::from_bytes(&data));
    f
}

fn dump_frame(t: &mut Transcript, tag: &str, f: &AVFrame) {
    t.pi64(&format!("{tag}.pts"), f.pts);
    t.pi64(&format!("{tag}.duration"), f.duration);
    t.pint(&format!("{tag}.width"), f.width);
    t.pint(&format!("{tag}.height"), f.height);
    t.pint(&format!("{tag}.format"), f.format);
    t.pint(&format!("{tag}.colorspace"), f.colorspace);
    t.pint(&format!("{tag}.color_range"), f.color_range);
    t.pint(&format!("{tag}.alpha_mode"), f.alpha_mode);
    t.pint(&format!("{tag}.chroma_location"), f.chroma_location);
    t.pint(&format!("{tag}.sample_rate"), f.sample_rate);
    t.pint(&format!("{tag}.nb_samples"), f.nb_samples);
    t.pint(&format!("{tag}.ch.nb"), f.ch_layout.nb_channels);
    t.pint(&format!("{tag}.ch.order"), f.ch_layout.order);
    t.pu64(&format!("{tag}.ch.mask"), f.ch_layout.mask);
    t.pint(&format!("{tag}.sar.num"), f.sample_aspect_ratio.num);
    t.pint(&format!("{tag}.sar.den"), f.sample_aspect_ratio.den);
    t.pint(&format!("{tag}.tb.num"), f.time_base.num);
    t.pint(&format!("{tag}.tb.den"), f.time_base.den);
    t.pint(&format!("{tag}.nb_side_data"), f.side_data.len() as i32);
    if let Some(buf) = &f.buf[0] {
        t.pint(&format!("{tag}.buf0_size"), buf.len() as i32);
        t.phex(tag, buf.as_slice());
    } else {
        t.pint(&format!("{tag}.buf0_size"), -1);
    }
}

// ------------------------------------------------------- graph seeding

/// Seed the output link the way `avfilter_graph_config` would for a
/// `buffer` source with `video_size=16x12:pix_fmt=0:time_base=1/25`
/// feeding a `buffersink` (whose `flags_internal` is
/// `FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS`).
fn setup_video_graph(ctx: &mut AVFilterContext) {
    ctx.priv_.pix_fmt = AV_PIX_FMT_YUV420P;
    ctx.priv_.w = 16;
    ctx.priv_.h = 12;
    ctx.priv_.time_base = AVRational::new(1, 25);
    init_video(ctx).unwrap();

    let mut link = AVFilterLink::default();
    link.type_ = AVMEDIA_TYPE_VIDEO;
    link.format = AV_PIX_FMT_YUV420P;
    link.colorspace = AVCOL_SPC_UNSPECIFIED;
    link.color_range = AVCOL_RANGE_UNSPECIFIED;
    link.alpha_mode = AVALPHA_MODE_UNSPECIFIED;
    link.chroma_location = AVCHROMA_LOC_UNSPECIFIED;
    link.time_base = AVRational::new(1, 25);
    link.dst_flags_internal = buffersrc::FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS;
    config_props(ctx, &mut link).unwrap();
    ctx.outputs[0] = link;
}

/// Seed the output link the way `avfilter_graph_config` would for an
/// `abuffer` source with
/// `time_base=1/48000:sample_rate=48000:sample_fmt=s16:channel_layout=stereo`.
fn setup_audio_graph(ctx: &mut AVFilterContext) {
    ctx.priv_.sample_fmt = AV_SAMPLE_FMT_S16;
    ctx.priv_.sample_rate = 48000;
    ctx.priv_.ch_layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_NATIVE,
        nb_channels: 2,
        mask: 3,
        map: Vec::new(),
    };
    ctx.priv_.time_base = AVRational::new(1, 48000);
    init_audio(ctx).unwrap();

    let mut link = AVFilterLink::default();
    link.type_ = AVMEDIA_TYPE_AUDIO;
    link.format = AV_SAMPLE_FMT_S16;
    link.sample_rate = 48000;
    link.ch_layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_NATIVE,
        nb_channels: 2,
        mask: 3,
        map: Vec::new(),
    };
    link.time_base = AVRational::new(1, 48000);
    config_props(ctx, &mut link).unwrap();
    ctx.outputs[0] = link;
}

// ---------------------------------------------------------------- replay

fn replay() -> String {
    let mut t = Transcript::new();

    // 1. parameters_alloc defaults
    {
        let p = av_buffersrc_parameters_alloc();
        t.pint("alloc.format", p.format);
        t.pint("alloc.color_range", p.color_range);
        t.pint("alloc.color_space", p.color_space);
        t.pint("alloc.alpha_mode", p.alpha_mode);
        t.pint("alloc.chroma_location", p.chroma_location);
        t.pint("alloc.nb_side_data", p.nb_side_data);
        t.pi64("alloc.time_base.num", p.time_base.num as i64);
        t.pi64("alloc.time_base.den", p.time_base.den as i64);
    }

    // 2. option tables
    for (i, o) in buffer_options().iter().enumerate() {
        t.pstr(&format!("bopt.{i}.name"), &o.name);
        t.pint(&format!("bopt.{i}.type"), o.type_.0);
        t.pg(&format!("bopt.{i}.min"), o.min);
        t.pg(&format!("bopt.{i}.max"), o.max);
        t.pint(&format!("bopt.{i}.flags"), o.flags);
        t.pstr(
            &format!("bopt.{i}.unit"),
            o.unit.as_deref().unwrap_or("(null)"),
        );
        dump_opt_default(&mut t, &format!("bopt.{i}"), o);
    }
    for (i, o) in abuffer_options().iter().enumerate() {
        t.pstr(&format!("aopt.{i}.name"), &o.name);
        t.pint(&format!("aopt.{i}.type"), o.type_.0);
        t.pg(&format!("aopt.{i}.min"), o.min);
        t.pg(&format!("aopt.{i}.max"), o.max);
        t.pint(&format!("aopt.{i}.flags"), o.flags);
        t.pstr(
            &format!("aopt.{i}.unit"),
            o.unit.as_deref().unwrap_or("(null)"),
        );
        dump_opt_default(&mut t, &format!("aopt.{i}"), o);
    }
    t.pstr("buffer_class.name", &buffersrc::buffer_class().class_name);
    t.pint("buffer_class.version", buffersrc::buffer_class().version);
    t.pint("buffer_class.category", buffersrc::buffer_class().category);
    t.pstr("abuffer_class.name", &buffersrc::abuffer_class().class_name);
    t.pstr("ff_vsrc_buffer.name", buffersrc::ff_vsrc_buffer().p.name);
    t.pstr(
        "ff_vsrc_buffer.desc",
        buffersrc::ff_vsrc_buffer().p.description.unwrap_or("(null)"),
    );
    t.pint(
        "ff_vsrc_buffer.nb_outputs",
        buffersrc::ff_vsrc_buffer().p.outputs.len() as i32,
    );
    t.pstr(
        "ff_vsrc_buffer.out0.name",
        buffersrc::ff_vsrc_buffer().p.outputs[0].name,
    );
    t.pint(
        "ff_vsrc_buffer.out0.type",
        buffersrc::ff_vsrc_buffer().p.outputs[0].type_,
    );
    t.pstr("ff_asrc_abuffer.name", buffersrc::ff_asrc_abuffer().p.name);
    t.pint(
        "ff_asrc_abuffer.out0.type",
        buffersrc::ff_asrc_abuffer().p.outputs[0].type_,
    );

    // 3. init_video validation
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        t.pint("init_video.none", init_video(&mut ctx).unwrap_err());
        ctx.priv_.pix_fmt = AV_PIX_FMT_YUV420P;
        t.pint("init_video.wh0", init_video(&mut ctx).unwrap_err());
        ctx.priv_.w = 16;
        ctx.priv_.h = 12;
        t.pint("init_video.tb0", init_video(&mut ctx).unwrap());
        ctx.priv_.time_base = AVRational::new(1, 25);
        t.pint("init_video.ok", init_video(&mut ctx).unwrap());
        t.pint("init_video.warning_limit", ctx.priv_.warning_limit as i32);

        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.priv_.pix_fmt = 44; // AV_PIX_FMT_VAAPI
        ctx.priv_.w = 16;
        ctx.priv_.h = 12;
        ctx.priv_.time_base = AVRational::new(1, 25);
        t.pint("init_video.hwaccel", init_video(&mut ctx).unwrap_err());
    }

    // 4. init_audio validation
    {
        let mut ctx = AVFilterContext::new_abuffer(Some("src"));
        t.pint("init_audio.none", init_audio(&mut ctx).unwrap_err());
        ctx.priv_.sample_fmt = AV_SAMPLE_FMT_S16;
        t.pint("init_audio.noch", init_audio(&mut ctx).unwrap_err());
        ctx.priv_.channels = 2;
        t.pint("init_audio.norate", init_audio(&mut ctx).unwrap_err());
        ctx.priv_.sample_rate = 44100;
        t.pint("init_audio.ok", init_audio(&mut ctx).unwrap());
        t.pint("init_audio.tb.num", ctx.priv_.time_base.num);
        t.pint("init_audio.tb.den", ctx.priv_.time_base.den);
        t.pint("init_audio.ch_layout.order", ctx.priv_.ch_layout.order);
        t.pint("init_audio.ch_layout.nb", ctx.priv_.ch_layout.nb_channels);
        t.pint("init_audio.warning_limit", ctx.priv_.warning_limit as i32);

        let mut ctx = AVFilterContext::new_abuffer(Some("src"));
        ctx.priv_.sample_fmt = AV_SAMPLE_FMT_S16;
        ctx.priv_.sample_rate = 44100;
        ctx.priv_.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 2,
            mask: 3,
            map: Vec::new(),
        };
        ctx.priv_.channels = 1;
        t.pint("init_audio.mismatch", init_audio(&mut ctx).unwrap_err());

        let mut ctx = AVFilterContext::new_abuffer(Some("src"));
        ctx.priv_.sample_fmt = AV_SAMPLE_FMT_S16;
        ctx.priv_.sample_rate = 48000;
        ctx.priv_.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 6,
            mask: 0x3F,
            map: Vec::new(),
        };
        t.pint("init_audio.layout_only", init_audio(&mut ctx).unwrap());
        t.pint("init_audio.layout_only.ch", ctx.priv_.channels);
        t.pstr(
            "init_audio.layout_only.desc",
            &ctx.priv_.ch_layout.describe(),
        );
    }

    // 5. parameters_set video
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        let mut p = av_buffersrc_parameters_alloc();
        p.format = AV_PIX_FMT_YUV444P;
        p.time_base = AVRational::new(1, 30);
        p.width = 32;
        p.height = 24;
        p.sample_aspect_ratio = AVRational::new(4, 3);
        p.frame_rate = AVRational::new(25, 1);
        p.color_space = AVCOL_SPC_BT709;
        p.color_range = 2; // AVCOL_RANGE_JPEG
        p.alpha_mode = 2; // AVALPHA_MODE_STRAIGHT
        p.chroma_location = 2; // AVCHROMA_LOC_CENTER
        t.pint(
            "pset.video",
            av_buffersrc_parameters_set(&mut ctx, &p).unwrap(),
        );
        t.pint("pset.video.pix_fmt", ctx.priv_.pix_fmt);
        t.pint("pset.video.prev_pix_fmt", ctx.priv_.prev_pix_fmt);
        t.pint("pset.video.w", ctx.priv_.w);
        t.pint("pset.video.prev_w", ctx.priv_.prev_w);
        t.pint("pset.video.h", ctx.priv_.h);
        t.pint("pset.video.prev_h", ctx.priv_.prev_h);
        t.pint("pset.video.tb.num", ctx.priv_.time_base.num);
        t.pint("pset.video.tb.den", ctx.priv_.time_base.den);
        t.pint("pset.video.sar.num", ctx.priv_.pixel_aspect.num);
        t.pint("pset.video.sar.den", ctx.priv_.pixel_aspect.den);
        t.pint("pset.video.fr.num", ctx.priv_.frame_rate.num);
        t.pint("pset.video.fr.den", ctx.priv_.frame_rate.den);
        t.pint("pset.video.csp", ctx.priv_.color_space);
        t.pint("pset.video.range", ctx.priv_.color_range);
        t.pint("pset.video.alpha", ctx.priv_.alpha_mode);
        t.pint("pset.video.chroma", ctx.priv_.chroma_location);

        let mut p2 = av_buffersrc_parameters_alloc();
        p2.width = 64;
        t.pint(
            "pset.video2",
            av_buffersrc_parameters_set(&mut ctx, &p2).unwrap(),
        );
        t.pint("pset.video2.pix_fmt", ctx.priv_.pix_fmt);
        t.pint("pset.video2.w", ctx.priv_.w);
        t.pint("pset.video2.h", ctx.priv_.h);
        t.pint("pset.video2.tb.num", ctx.priv_.time_base.num);
    }

    // 6. parameters_set audio
    {
        let mut ctx = AVFilterContext::new_abuffer(Some("src"));
        let mut p = av_buffersrc_parameters_alloc();
        p.format = AV_SAMPLE_FMT_S16P;
        p.time_base = AVRational::new(1, 48000);
        p.sample_rate = 48000;
        p.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 2,
            mask: 3,
            map: Vec::new(),
        };
        t.pint(
            "pset.audio",
            av_buffersrc_parameters_set(&mut ctx, &p).unwrap(),
        );
        t.pint("pset.audio.fmt", ctx.priv_.sample_fmt);
        t.pint("pset.audio.rate", ctx.priv_.sample_rate);
        t.pint("pset.audio.tb.num", ctx.priv_.time_base.num);
        t.pint("pset.audio.ch.nb", ctx.priv_.ch_layout.nb_channels);
        t.pint("pset.audio.ch.order", ctx.priv_.ch_layout.order);
        t.pu64("pset.audio.ch.mask", ctx.priv_.ch_layout.mask);
    }

    // 7. parameters_set with an unknown link type still uses the filter's
    //    output pad type (video), so it succeeds.
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.outputs[0].type_ = AVMEDIA_TYPE_UNKNOWN;
        let p = av_buffersrc_parameters_alloc();
        t.pint(
            "pset.bug",
            av_buffersrc_parameters_set(&mut ctx, &p).unwrap(),
        );
    }

    // 8. query_formats video
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.priv_.pix_fmt = AV_PIX_FMT_YUV420P;
        ctx.priv_.color_space = AVCOL_SPC_BT709;
        ctx.priv_.color_range = AVCOL_RANGE_UNSPECIFIED;
        ctx.priv_.chroma_location = AVCHROMA_LOC_LEFT;
        let mut cfg = AVFilterFormatsConfig::default();
        t.pint("qf.video", query_formats(&ctx, &mut cfg).unwrap());
        t.pint("qf.video.formats", count_or_null(&cfg.formats));
        for (i, v) in cfg.formats.iter().enumerate() {
            t.pint(&format!("qf.video.fmt{i}"), *v);
        }
        t.pint("qf.video.csp", count_or_null(&cfg.color_spaces));
        for (i, v) in cfg.color_spaces.iter().enumerate() {
            t.pint(&format!("qf.video.cspv{i}"), *v);
        }
        t.pint("qf.video.range", count_or_null(&cfg.color_ranges));
        for (i, v) in cfg.color_ranges.iter().enumerate() {
            t.pint(&format!("qf.video.rv{i}"), *v);
        }
        t.pint("qf.video.alpha", count_or_null(&cfg.alpha_modes));
        t.pint("qf.video.chroma", count_or_null(&cfg.chroma_locations));
        for (i, v) in cfg.chroma_locations.iter().enumerate() {
            t.pint(&format!("qf.video.chv{i}"), *v);
        }

        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.priv_.pix_fmt = 12; // AV_PIX_FMT_YUVJ420P
        ctx.priv_.color_range = AVCOL_RANGE_UNSPECIFIED;
        let mut cfg = AVFilterFormatsConfig::default();
        t.pint("qf.yuvj", query_formats(&ctx, &mut cfg).unwrap());
        for (i, v) in cfg.color_ranges.iter().enumerate() {
            t.pint(&format!("qf.yuvj.rv{i}"), *v);
        }

        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.priv_.pix_fmt = 33; // AV_PIX_FMT_YUVA420P
        ctx.priv_.alpha_mode = AVALPHA_MODE_UNSPECIFIED;
        let mut cfg = AVFilterFormatsConfig::default();
        t.pint("qf.alpha", query_formats(&ctx, &mut cfg).unwrap());
        for (i, v) in cfg.alpha_modes.iter().enumerate() {
            t.pint(&format!("qf.alpha.av{i}"), *v);
        }

        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.priv_.pix_fmt = 8; // AV_PIX_FMT_GRAY8
        let mut cfg = AVFilterFormatsConfig::default();
        t.pint("qf.gray", query_formats(&ctx, &mut cfg).unwrap());
        t.pint("qf.gray.csp", count_or_null(&cfg.color_spaces));
        t.pint("qf.gray.range", count_or_null(&cfg.color_ranges));
    }

    // 9. query_formats audio
    {
        let mut ctx = AVFilterContext::new_abuffer(Some("src"));
        ctx.priv_.sample_fmt = AV_SAMPLE_FMT_FLTP;
        ctx.priv_.sample_rate = 44100;
        ctx.priv_.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 2,
            mask: 3,
            map: Vec::new(),
        };
        let mut cfg = AVFilterFormatsConfig::default();
        t.pint("qf.audio", query_formats(&ctx, &mut cfg).unwrap());
        for (i, v) in cfg.formats.iter().enumerate() {
            t.pint(&format!("qf.audio.fmt{i}"), *v);
        }
        for (i, v) in cfg.samplerates.iter().enumerate() {
            t.pint(&format!("qf.audio.sr{i}"), *v);
        }
        t.pint("qf.audio.layouts", count_or_null(&cfg.channel_layouts));
        if let Some(l) = cfg.channel_layouts.first() {
            t.pint("qf.audio.layout.nb", l.nb_channels);
            t.pint("qf.audio.layout.order", l.order);
        }
    }

    // 10. config_props
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.priv_.w = 16;
        ctx.priv_.h = 12;
        ctx.priv_.pixel_aspect = AVRational::new(1, 1);
        ctx.priv_.time_base = AVRational::new(1, 25);
        ctx.priv_.frame_rate = AVRational::new(25, 1);
        let mut link = AVFilterLink::default();
        link.type_ = AVMEDIA_TYPE_VIDEO;
        t.pint("cp.video", config_props(&mut ctx, &mut link).unwrap());
        t.pint("cp.video.w", link.w);
        t.pint("cp.video.h", link.h);
        t.pint("cp.video.sar.num", link.sample_aspect_ratio.num);
        t.pint("cp.video.tb.num", link.time_base.num);
        t.pint("cp.video.tb.den", link.time_base.den);
        t.pint("cp.video.fr.num", link.frame_rate.num);
        t.pint("cp.video.fr.den", link.frame_rate.den);

        let mut ctx = AVFilterContext::new_abuffer(Some("src"));
        ctx.priv_.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: 0,
            mask: 0,
            map: Vec::new(),
        };
        let mut link = AVFilterLink::default();
        link.type_ = AVMEDIA_TYPE_AUDIO;
        link.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 2,
            mask: 3,
            map: Vec::new(),
        };
        t.pint("cp.audio", config_props(&mut ctx, &mut link).unwrap());
        t.pint("cp.audio.ch.nb", ctx.priv_.ch_layout.nb_channels);
        t.pint("cp.audio.ch.order", ctx.priv_.ch_layout.order);
        t.pu64("cp.audio.ch.mask", ctx.priv_.ch_layout.mask);
    }

    // 11. close / get_status / activate / nb_failed_requests
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.priv_.last_pts = 42;
        t.pint("close", av_buffersrc_close(&mut ctx, 42, 0).unwrap());
        t.pint("close.eof", ctx.priv_.eof);
        t.pint("close.status_in", ctx.outputs[0].status_in);
        t.pi64("close.status_in_pts", ctx.outputs[0].status_in_pts);
        t.pint("get_status", av_buffersrc_get_status(&mut ctx));
        t.pint("nb_failed", av_buffersrc_get_nb_failed_requests(&ctx) as i32);
        t.pint("activate.eof", buffersrc::activate(&mut ctx));

        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        t.pint("activate.empty", buffersrc::activate(&mut ctx));
        t.pint(
            "activate.empty.nb_failed",
            av_buffersrc_get_nb_failed_requests(&ctx) as i32,
        );
        t.pint("activate.empty2", buffersrc::activate(&mut ctx));
        t.pint(
            "activate.empty2.nb_failed",
            av_buffersrc_get_nb_failed_requests(&ctx) as i32,
        );

        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.outputs[0].status_in = AVERROR_EOF;
        t.pint("get_status.downstream", av_buffersrc_get_status(&mut ctx));
        t.pint("get_status.downstream.eof", ctx.priv_.eof);
    }

    // 12. add_frame_flags through a real graph (replayed by seeding the link)
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        setup_video_graph(&mut ctx);
        t.pint("graph.video.config", 0);
        t.pint("graph.video.link.format", ctx.outputs[0].format);
        t.pint("graph.video.link.w", ctx.outputs[0].w);
        t.pint("graph.video.link.h", ctx.outputs[0].h);

        let f = video_frame(5, AVCOL_SPC_UNSPECIFIED, 7, 1);
        t.pint(
            "graph.video.add1",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f), 0).unwrap(),
        );
        t.pi64("graph.video.last_pts", ctx.priv_.last_pts);
        t.pint(
            "graph.video.nb_failed",
            av_buffersrc_get_nb_failed_requests(&ctx) as i32,
        );

        let f2 = video_frame(6, AVCOL_SPC_BT709, 3, 2);
        t.pint(
            "graph.video.add2",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f2), 0).unwrap(),
        );
        t.pint("graph.video.link_delta", ctx.priv_.link_delta);
        t.pint("graph.video.prev_delta", ctx.priv_.prev_delta);

        let f3 = video_frame(7, AVCOL_SPC_BT709, 5, 3);
        t.pint(
            "graph.video.add3",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f3), 0).unwrap(),
        );
        t.pint("graph.video.link_delta3", ctx.priv_.link_delta);
        t.pint("graph.video.prev_delta3", ctx.priv_.prev_delta);

        let mut n = 0;
        while let Some(out) = ctx.outputs[0].fifo.pop_front() {
            dump_frame(&mut t, &format!("graph.video.out{n}"), &out);
            n += 1;
        }
        t.pint("graph.video.nout", n);
        t.pint("graph.video.close", av_buffersrc_close(&mut ctx, 8, 0).unwrap());
        t.pint("graph.video.status", av_buffersrc_get_status(&mut ctx));
        t.pint("graph.video.activate", buffersrc::activate(&mut ctx));
    }

    // 13. audio graph
    {
        let mut ctx = AVFilterContext::new_abuffer(Some("src"));
        setup_audio_graph(&mut ctx);
        t.pint("graph.audio.config", 0);
        t.pint("graph.audio.link.format", ctx.outputs[0].format);
        t.pint("graph.audio.link.rate", ctx.outputs[0].sample_rate);
        t.pint(
            "graph.audio.link.ch.nb",
            ctx.outputs[0].ch_layout.nb_channels,
        );

        let f = audio_frame(0, 11, 5);
        t.pint(
            "graph.audio.add1",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f), 0).unwrap(),
        );
        t.pi64("graph.audio.last_pts", ctx.priv_.last_pts);

        let mut f2 = audio_frame(4, 0, 0);
        f2.sample_rate = 44100;
        t.pint(
            "graph.audio.add2",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f2), 0).unwrap_err(),
        );

        let mut f3 = audio_frame(8, 13, 7);
        f3.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: 2,
            mask: 0,
            map: Vec::new(),
        };
        t.pint(
            "graph.audio.add3",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f3), 0).unwrap(),
        );

        let mut n = 0;
        while let Some(out) = ctx.outputs[0].fifo.pop_front() {
            dump_frame(&mut t, &format!("graph.audio.out{n}"), &out);
            n += 1;
        }
        t.pint("graph.audio.nout", n);
    }

    // 14. warning_limit growth
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        setup_video_graph(&mut ctx);
        ctx.priv_.warning_limit = 2;
        for i in 0..5 {
            let f = video_frame(i, AVCOL_SPC_UNSPECIFIED, 1, 0);
            t.pint(
                "graph.warn.add",
                av_buffersrc_add_frame_flags(&mut ctx, Some(f), 0).unwrap(),
            );
            t.pint("graph.warn.limit", ctx.priv_.warning_limit as i32);
        }
    }

    // 15. side data cloning in parameters_set / config_props
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        let mut tmp = AVFrame::new();
        {
            let sd = av_frame_new_side_data(&mut tmp, CONTENT_LIGHT_LEVEL, 8).unwrap();
            for (i, b) in sd.buf.as_mut_slice().iter_mut().enumerate() {
                *b = 0xA0 + i as u8;
            }
        }
        let mut p = av_buffersrc_parameters_alloc();
        p.side_data = tmp.side_data.clone();
        p.nb_side_data = 1;
        t.pint(
            "pset.sd",
            av_buffersrc_parameters_set(&mut ctx, &p).unwrap(),
        );
        t.pint("pset.sd.nb", ctx.priv_.nb_side_data);
        t.pint("pset.sd.type", ctx.priv_.side_data[0].type_);
        t.phex("pset.sd.data", ctx.priv_.side_data[0].buf.as_slice());

        let mut link = AVFilterLink::default();
        link.type_ = AVMEDIA_TYPE_VIDEO;
        t.pint("cp.sd", config_props(&mut ctx, &mut link).unwrap());
        t.pint("cp.sd.nb", link.nb_side_data);
        t.pint("cp.sd.type", link.side_data[0].type_);
        t.phex("cp.sd.data", link.side_data[0].buf.as_slice());
    }

    // 16. write_frame (KEEP_REF), NO_CHECK_FORMAT, PUSH, NULL EOF
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        setup_video_graph(&mut ctx);

        let f = video_frame(10, AVCOL_SPC_UNSPECIFIED, 17, 9);
        t.pint("wf.write", av_buffersrc_write_frame(&mut ctx, &f).unwrap());
        t.pi64("wf.input.pts", f.pts);
        t.pint("wf.input.buf0", f.buf[0].is_some() as i32);
        t.pint("wf.input.size", f.buf[0].as_ref().unwrap().len() as i32);
        t.pi64("wf.last_pts", ctx.priv_.last_pts);

        let f2 = video_frame_444(11, 23, 11);
        t.pint(
            "wf.nocheck",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f2), AV_BUFFERSRC_FLAG_NO_CHECK_FORMAT)
                .unwrap(),
        );
        t.pint("wf.nocheck.link_delta", ctx.priv_.link_delta);
        t.pint("wf.nocheck.prev_delta", ctx.priv_.prev_delta);

        let f3 = video_frame(12, AVCOL_SPC_UNSPECIFIED, 29, 13);
        t.pint(
            "wf.push",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f3), AV_BUFFERSRC_FLAG_PUSH).unwrap(),
        );

        t.pint(
            "wf.null",
            av_buffersrc_add_frame_flags(&mut ctx, None, 0).unwrap(),
        );
        t.pint("wf.null.eof", ctx.priv_.eof);
        t.pint("wf.null.status", av_buffersrc_get_status(&mut ctx));
        t.pint("wf.null.activate", buffersrc::activate(&mut ctx));

        let mut n = 0;
        while let Some(out) = ctx.outputs[0].fifo.pop_front() {
            dump_frame(&mut t, &format!("wf.out{n}"), &out);
            n += 1;
        }
        t.pint("wf.nout", n);
    }

    // 17. eof then add -> AVERROR_EOF; get_status positive sentinel
    {
        let mut ctx = AVFilterContext::new_buffer(Some("src"));
        ctx.priv_.pix_fmt = AV_PIX_FMT_YUV420P;
        ctx.priv_.w = 16;
        ctx.priv_.h = 12;
        ctx.priv_.time_base = AVRational::new(1, 25);
        init_video(&mut ctx).unwrap();
        let mut link = AVFilterLink::default();
        link.type_ = AVMEDIA_TYPE_VIDEO;
        link.format = AV_PIX_FMT_YUV420P;
        config_props(&mut ctx, &mut link).unwrap();
        ctx.outputs[0] = link;

        let f = video_frame(0, AVCOL_SPC_UNSPECIFIED, 1, 0);
        t.pint(
            "eof.add",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f), 0).unwrap(),
        );
        t.pint("eof.close", av_buffersrc_close(&mut ctx, 1, 0).unwrap());
        let f = video_frame(0, AVCOL_SPC_UNSPECIFIED, 1, 0);
        t.pint(
            "eof.add2",
            av_buffersrc_add_frame_flags(&mut ctx, Some(f), 0).unwrap_err(),
        );
        t.pint("eof.status", av_buffersrc_get_status(&mut ctx));
    }

    t.out
}

#[test]
fn oracle_buffersrc_matches_c() {
    let got = replay();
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
            "transcript mismatch at line {:?}: got {:?} want {:?}\n--- got (first 40) ---\n{}\n--- want (first 40) ---\n{}",
            first.map(|x| x.0),
            first.map(|x| x.1),
            first.map(|x| x.2),
            got.lines().take(40).collect::<Vec<_>>().join("\n"),
            ORACLE.lines().take(40).collect::<Vec<_>>().join("\n"),
        );
    }
}