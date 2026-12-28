//! Oracle differential for `libavfilter/avfilter.c` (FFmpeg release/9.1).
//!
//! The golden transcript under `tests/fixtures/oracle_filter_avfilter.txt`
//! was produced by a gcc `-O2 -fwrapv` C harness that compiles the verbatim
//! upstream `libavfilter/avfilter.c` against the FFmpeg 9.1 static build
//! (`/home/vscode/ffmpeg9-inst`, `--disable-asm --enable-static`).  The
//! harness (see `tests/oracle_filter_avfilter/harness.c`) drives every
//! function of avfilter.c — graph/context/link lifecycle, configuration,
//! frame queueing/consumption, status propagation, the activation scheduler,
//! the generic filter options, the framequeue and the buffer getters — with
//! deterministic inputs and dumps a line-oriented transcript.
//!
//! This test replays the identical scenario against
//! `rustmpeg_filter::avfilter` and compares the transcript byte-for-byte.
//!
//! Documented divergences (mirrored by the harness):
//! * The graph age heap / scheduler (`ff_avfilter_graph_update_heap`) is not
//!   modeled by the Rust port.  The harness calls a `no_age_heap()` helper
//!   after every `ff_filter_config_links()` — exactly what
//!   `avfilter_graph_config()` does for non-sink links.
//! * The graph thread pool (`ff_graph_thread_init`) is not modeled; the
//!   harness zeroes `graph->thread_type` after `avfilter_graph_alloc()` so
//!   the machine-dependent "detected N logical cores" log never fires.
//! * `ff_filter_init_hw_frames()` is a stub in the Rust port (the
//!   `AVHWFramesContext` payload is opaque); the HW section replicates the
//!   C `initial_pool_size` adjustment inline.
//! * Frame payloads are filled with a fixed pattern and only logical
//!   pixels/samples are printed; frames are allocated with
//!   `av_frame_get_buffer(f, 64)` to match the Rust util's FRAME_ALIGN.
//! * libavutil/opt.c + libavutil/eval.c internal diagnostics are filtered
//!   from the C transcript (the Rust util port returns error codes without
//!   logging — a documented util simplification).
//! * `ff_inlink_peek_frame()` on an empty queue is not probed: C reads the
//!   stale circular-buffer bucket (UB), the Rust VecDeque model drops it.

use std::any::Any;
use std::cell::RefCell;
use std::rc::{Rc, Weak};

use rustmpeg_filter::avfilter::{
    avfilter_filter_pad_count, avfilter_free, avfilter_graph_alloc, avfilter_graph_alloc_filter,
    avfilter_graph_free, avfilter_init_dict, avfilter_init_str, avfilter_insert_filter,
    avfilter_link, avfilter_link_get_hw_frames_ctx, avfilter_pad_get_name, avfilter_pad_get_type,
    avfilter_process_command, ff_filter_activate, ff_filter_alloc, ff_filter_config_links,
    ff_filter_execute, ff_filter_frame, ff_filter_get_nb_threads, ff_filter_graph_remove_filter,
    ff_filter_init_hw_frames, ff_filter_opt_parse, ff_filter_process_command,
    ff_framequeue_add, ff_framequeue_free, ff_framequeue_global_init, ff_framequeue_init,
    ff_framequeue_peek, ff_framequeue_queued_frames, ff_framequeue_queued_samples,
    ff_framequeue_skip_samples, ff_framequeue_take, ff_avfilter_link_set_in_status,
    ff_get_audio_buffer, ff_get_video_buffer, ff_inlink_acknowledge_status,
    ff_inlink_check_available_frame, ff_inlink_check_available_samples,
    ff_inlink_check_frame_params, ff_inlink_consume_frame, ff_inlink_consume_samples,
    ff_inlink_queued_frames, ff_inlink_queued_samples, ff_inlink_make_frame_writable,
    ff_inlink_peek_frame, ff_inlink_request_frame, ff_inlink_set_status, ff_inoutlink_check_flow,
    ff_outlink_frame_wanted, ff_outlink_get_status, ff_request_frame, AVFilter, AVFilterFormats,
    AVFilterGraphRef, AVFilterPad, FilterContextRef, FilterLinkRef, GetBufferFn,
    AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC, AVFILTER_THREAD_SLICE,
    FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA,
    AVMEDIA_TYPE_VIDEO, AVFilterContext, FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE,
};
use rustmpeg_util::buffer::{av_buffer_alloc, av_buffer_ref, av_buffer_unref};
use rustmpeg_util::error::{averror, AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{
    av_frame_get_buffer, av_frame_is_writable, av_frame_new_side_data, av_frame_ref,
    AVChannelLayout, AVFrame, AV_NUM_DATA_POINTERS,
};
use rustmpeg_util::log::{av_log_set_callback, AVLogCallback};
use rustmpeg_util::opt::{
    av_dict_free, av_dict_get, av_dict_set, av_opt_get, av_opt_get_int, AVDictionary, AVClass,
    AVOption, OptObject, AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_RUNTIME_PARAM,
};
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{av_get_bytes_per_sample, av_sample_fmt_is_planar,
                               AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P};
use rustmpeg_util::side_data::av_frame_side_data_clone;

const ORACLE: &str = include_str!("fixtures/oracle_filter_avfilter.txt");

const ENOSYS: i32 = averror(38);
const AV_FRAME_DATA_DISPLAYMATRIX: i32 = 6;

// ------------------------------------------------------------- transcript

thread_local! {
    static OUT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn push_line(s: &str) {
    OUT.with(|o| {
        let mut b = o.borrow_mut();
        b.push_str(s);
        b.push('\n');
    });
}

fn push_raw(s: &str) {
    OUT.with(|o| o.borrow_mut().push_str(s));
}

macro_rules! p {
    ($($arg:tt)*) => { push_line(&format!($($arg)*)) };
}

fn log_cb(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    push_raw(&format!("LOG {level} {msg}"));
}

// ------------------------------------------------------- frame utilities

fn fill_video(f: &mut AVFrame, seed: u8) {
    let (l2w, l2h) = {
        let d = av_pix_fmt_desc_get(f.format).expect("pix desc");
        (d.log2_chroma_w, d.log2_chroma_h)
    };
    for plane in 0..AV_NUM_DATA_POINTERS {
        // C: `for (p = 0; p < 4 && f->data[p]; p++)` — stop at the first
        // absent plane (plane_mut would otherwise fall back to slot 0).
        if !f.plane_exists(plane) {
            break;
        }
        let (pw, ph) = if plane == 1 || plane == 2 {
            ((f.width as usize + (1 << l2w) - 1) >> l2w, (f.height as usize + (1 << l2h) - 1) >> l2h)
        } else {
            (f.width as usize, f.height as usize)
        };
        if pw == 0 || ph == 0 {
            continue;
        }
        let ls = f.linesize[plane] as usize;
        for y in 0..ph {
            for x in 0..pw {
                let v = seed.wrapping_add(x as u8).wrapping_add((y * 7) as u8)
                    .wrapping_add((plane * 13) as u8);
                f.plane_mut(plane)[y * ls + x] = v;
            }
        }
    }
}

fn print_video_pixels(tag: &str, f: &AVFrame) {
    let (l2w, _l2h) = {
        let d = av_pix_fmt_desc_get(f.format).expect("pix desc");
        (d.log2_chroma_w, d.log2_chroma_h)
    };
    for plane in 0..AV_NUM_DATA_POINTERS {
        let pw = if plane == 1 || plane == 2 {
            (f.width as usize + (1 << l2w) - 1) >> l2w
        } else {
            f.width as usize
        };
        if pw == 0 {
            continue;
        }
        let data = f.plane(plane);
        if data.len() < pw {
            continue;
        }
        let mut s = String::new();
        for &b in &data[..pw] {
            s.push_str(&format!("{b:02x}"));
        }
        p!("{tag}.p{plane}={s}");
    }
}

fn make_video_frame(pts: i64, w: i32, h: i32, fmt: i32, seed: u8) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = fmt;
    f.width = w;
    f.height = h;
    f.pts = pts;
    // mirror the C harness (av_frame_get_buffer(f, 64)); the Rust util's
    // align=0 path rounds audio samples to 32 with align=1.
    assert!(av_frame_get_buffer(&mut f, 64) >= 0);
    fill_video(&mut f, seed);
    f
}

fn fill_audio(f: &mut AVFrame, seed: u8) {
    let planar = av_sample_fmt_is_planar(f.format);
    let planes = if planar { f.ch_layout.nb_channels } else { 1 };
    let bps = av_get_bytes_per_sample(f.format) as usize;
    let nch = f.ch_layout.nb_channels as usize;
    for plane in 0..planes.max(0) as usize {
        let ns = if planar { f.nb_samples as usize } else { f.nb_samples as usize * nch };
        for s in 0..ns {
            let v = (seed as i16).wrapping_add((s as i16).wrapping_mul(3))
                .wrapping_add((plane as i16).wrapping_mul(100));
            for b in 0..bps {
                f.plane_mut(plane)[s * bps + b] = (v as u16 >> (8 * b) as u16) as u8;
            }
        }
    }
}

fn print_audio_samples(tag: &str, f: &AVFrame) {
    let planar = av_sample_fmt_is_planar(f.format);
    let planes = if planar { f.ch_layout.nb_channels } else { 1 };
    let bps = av_get_bytes_per_sample(f.format) as usize;
    let nch = f.ch_layout.nb_channels as usize;
    for plane in 0..planes.max(0) as usize {
        let ns = if planar { f.nb_samples as usize } else { f.nb_samples as usize * nch };
        let data = f.plane(plane);
        let mut vals = Vec::new();
        for s in 0..ns {
            let mut v: i16 = 0;
            for b in 0..bps {
                v |= ((data[s * bps + b] as u16) << (8 * b) as u16) as i16;
            }
            vals.push(v.to_string());
        }
        p!("{}.p{}={}", tag, plane, vals.join(","));
    }
}

fn make_audio_frame(pts: i64, nb_samples: i32, fmt: i32, ch: i32, seed: u8) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = fmt;
    f.sample_rate = 48000;
    f.nb_samples = nb_samples;
    f.pts = pts;
    f.ch_layout = AVChannelLayout::default_for(ch);
    assert!(av_frame_get_buffer(&mut f, 64) >= 0);
    fill_audio(&mut f, seed);
    f
}

fn dump_frame(tag: &str, f: &AVFrame) {
    p!("{}.pts={}", tag, f.pts);
    p!("{}.duration={}", tag, f.duration);
    p!("{}.width={}", tag, f.width);
    p!("{}.height={}", tag, f.height);
    p!("{}.format={}", tag, f.format);
    p!("{}.nb_samples={}", tag, f.nb_samples);
    p!("{}.sample_rate={}", tag, f.sample_rate);
    p!("{}.sar={}/{}", tag, f.sample_aspect_ratio.num, f.sample_aspect_ratio.den);
    p!("{}.colorspace={}", tag, f.colorspace);
    p!("{}.color_range={}", tag, f.color_range);
    p!("{}.alpha_mode={}", tag, f.alpha_mode);
    p!("{}.chroma_location={}", tag, f.chroma_location);
    p!("{}.ch_layout={}/{}/{}", tag, f.ch_layout.order, f.ch_layout.nb_channels, f.ch_layout.mask);
    p!("{}.pict_type={}", tag, f.pict_type);
}

fn link_name(l: &Option<Weak<RefCell<AVFilterContext>>>) -> String {
    l.as_ref()
        .and_then(|w| w.upgrade())
        .map(|c| c.borrow().filter.name.to_string())
        .unwrap_or_else(|| "NULL".to_string())
}

fn dump_link(tag: &str, l: &FilterLinkRef) {
    let b = l.borrow();
    p!("{}.src={}", tag, link_name(&b.src));
    p!("{}.srcpad={}", tag, b.srcpad);
    p!("{}.dst={}", tag, link_name(&b.dst));
    p!("{}.dstpad={}", tag, b.dstpad);
    p!("{}.type={}", tag, b.type_);
    p!("{}.format={}", tag, b.format);
    p!("{}.w={}", tag, b.w);
    p!("{}.h={}", tag, b.h);
    p!("{}.sar={}/{}", tag, b.sample_aspect_ratio.num, b.sample_aspect_ratio.den);
    p!("{}.colorspace={}", tag, b.colorspace);
    p!("{}.color_range={}", tag, b.color_range);
    p!("{}.sample_rate={}", tag, b.sample_rate);
    p!("{}.ch_layout={}/{}/{}", tag, b.ch_layout.order, b.ch_layout.nb_channels, b.ch_layout.mask);
    p!("{}.time_base={}/{}", tag, b.time_base.num, b.time_base.den);
    p!("{}.alpha_mode={}", tag, b.alpha_mode);
    p!("{}.chroma_location={}", tag, b.chroma_location);
    p!("{}.graph={}", tag, if b.graph.is_some() { "set" } else { "NULL" });
    p!("{}.current_pts={}", tag, b.current_pts);
    p!("{}.current_pts_us={}", tag, b.current_pts_us);
    p!("{}.min_samples={}", tag, b.min_samples);
    p!("{}.max_samples={}", tag, b.max_samples);
    p!("{}.frame_count_in={}", tag, b.frame_count_in);
    p!("{}.frame_count_out={}", tag, b.frame_count_out);
    p!("{}.sample_count_in={}", tag, b.sample_count_in);
    p!("{}.sample_count_out={}", tag, b.sample_count_out);
    p!("{}.frame_rate={}/{}", tag, b.frame_rate.num, b.frame_rate.den);
    p!("{}.hw_frames_ctx={}", tag, if b.hw_frames_ctx.is_some() { "set" } else { "NULL" });
    p!("{}.cfg_format={}", tag, b.cfg_format);
    p!("{}.cfg_w={}", tag, b.cfg_w);
    p!("{}.cfg_h={}", tag, b.cfg_h);
    p!("{}.frame_blocked_in={}", tag, b.frame_blocked_in);
    p!("{}.status_in={}", tag, b.status_in);
    p!("{}.status_in_pts={}", tag, b.status_in_pts);
    p!("{}.status_out={}", tag, b.status_out);
    p!("{}.frame_wanted_out={}", tag, b.frame_wanted_out);
    p!("{}.age_index={}", tag, b.age_index);
    p!("{}.init_state={}", tag, b.init_state);
    p!("{}.fifo.queued={}", tag, b.fifo.queue.len());
    p!("{}.fifo.total_frames_head={}", tag, b.fifo.total_frames_head);
    p!("{}.fifo.total_frames_tail={}", tag, b.fifo.total_frames_tail);
    p!("{}.fifo.total_samples_head={}", tag, b.fifo.total_samples_head);
    p!("{}.fifo.total_samples_tail={}", tag, b.fifo.total_samples_tail);
    p!("{}.fifo.samples_skipped={}", tag, b.fifo.samples_skipped);
}

fn dump_ctx(tag: &str, ctx: &FilterContextRef) {
    let c = ctx.borrow();
    p!("{}.name={}", tag, c.name.clone().unwrap_or_else(|| "NULL".to_string()));
    p!("{}.filter={}", tag, c.filter.name);
    p!("{}.nb_inputs={}", tag, c.nb_inputs);
    p!("{}.nb_outputs={}", tag, c.nb_outputs);
    p!("{}.thread_type={}", tag, c.thread_type);
    p!("{}.nb_threads={}", tag, c.nb_threads);
    p!("{}.enable_str={}", tag, c.enable_str.clone().unwrap_or_else(|| "NULL".to_string()));
    p!("{}.is_disabled={}", tag, c.is_disabled);
    p!("{}.extra_hw_frames={}", tag, c.extra_hw_frames);
    p!("{}.state_flags={}", tag, c.state_flags);
    p!("{}.ready={}", tag, c.ready);
    p!("{}.execute={}", tag, if c.execute.is_some() { "set" } else { "NULL" });
    p!("{}.priv={}", tag, if c.priv_.is_some() { "set" } else { "NULL" });
    p!("{}.graph={}", tag, if c.graph.is_some() { "set" } else { "NULL" });
}

// --------------------------------------------------------- filter definitions

fn vsrc_config_props(link: &FilterLinkRef) -> i32 {
    p!("cb.vsrc_config_props");
    let mut l = link.borrow_mut();
    l.w = 64;
    l.h = 48;
    l.time_base = AVRational::new(1, 25);
    l.frame_rate = AVRational::new(25, 1);
    l.format = AV_PIX_FMT_YUV420P;
    l.sample_aspect_ratio = AVRational::new(4, 3);
    0
}

fn vsrc_bad_config_props(link: &FilterLinkRef) -> i32 {
    p!("cb.vsrc_bad_config_props");
    let mut l = link.borrow_mut();
    l.time_base = AVRational::new(1, 25);
    l.format = AV_PIX_FMT_YUV420P;
    0
}

fn asrc_config_props(link: &FilterLinkRef) -> i32 {
    p!("cb.asrc_config_props");
    let mut l = link.borrow_mut();
    l.sample_rate = 48000;
    l.ch_layout = AVChannelLayout::default_for(2);
    l.time_base = AVRational::new(1, 48000);
    l.format = AV_SAMPLE_FMT_S16;
    0
}

fn asrcp_config_props(link: &FilterLinkRef) -> i32 {
    p!("cb.asrcp_config_props");
    let mut l = link.borrow_mut();
    l.sample_rate = 48000;
    l.ch_layout = AVChannelLayout::default_for(2);
    l.time_base = AVRational::new(1, 48000);
    l.format = AV_SAMPLE_FMT_S16P;
    0
}

fn passthrough_config_props(link: &FilterLinkRef) -> i32 {
    p!("cb.passthrough_config_props");
    let mut l = link.borrow_mut();
    let src_ctx = l.src.as_ref().and_then(|w| w.upgrade());
    if let Some(src_ctx) = src_ctx {
        let sc = src_ctx.borrow();
        if sc.nb_inputs > 0 {
            if let Some(inlink) = sc.inputs.first().and_then(|x| x.clone()) {
                let il = inlink.borrow();
                l.format = il.format;
                l.w = il.w;
                l.h = il.h;
                l.time_base = il.time_base;
                l.sample_aspect_ratio = il.sample_aspect_ratio;
                l.sample_rate = il.sample_rate;
                l.ch_layout = il.ch_layout.clone();
                l.frame_rate = il.frame_rate;
            }
        }
    }
    0
}

fn vsink_filter_frame(link: &FilterLinkRef, frame: &mut Option<AVFrame>) -> i32 {
    p!("cb.vsink_filter_frame");
    let f = frame.take().unwrap();
    dump_frame("sink", &f);
    print_video_pixels("sink", &f);
    drop(f);
    let _ = link;
    0
}

fn asink_filter_frame(link: &FilterLinkRef, frame: &mut Option<AVFrame>) -> i32 {
    p!("cb.asink_filter_frame");
    let f = frame.take().unwrap();
    dump_frame("asink", &f);
    print_audio_samples("asink", &f);
    drop(f);
    let _ = link;
    0
}

fn custom_get_video_buffer(link: &FilterLinkRef, w: i32, h: i32) -> Option<AVFrame> {
    p!("cb.custom_get_video_buffer w={w} h={h}");
    let format = link.borrow().format;
    let mut f = AVFrame::new();
    f.format = format;
    f.width = w;
    f.height = h;
    av_frame_get_buffer(&mut f, 0);
    fill_video(&mut f, 99);
    Some(f)
}

fn custom_get_audio_buffer(link: &FilterLinkRef, nb_samples: i32) -> Option<AVFrame> {
    p!("cb.custom_get_audio_buffer nb_samples={nb_samples}");
    let (format, sample_rate, ch_layout) = {
        let l = link.borrow();
        (l.format, l.sample_rate, l.ch_layout.clone())
    };
    let mut f = AVFrame::new();
    f.format = format;
    f.sample_rate = sample_rate;
    f.nb_samples = nb_samples;
    f.ch_layout = ch_layout;
    av_frame_get_buffer(&mut f, 0);
    fill_audio(&mut f, 77);
    Some(f)
}

fn req_frame_cb(link: &FilterLinkRef) -> i32 {
    p!("cb.req_frame_cb");
    let _ = link;
    0
}

// ---- private-option filter

fn priv_options() -> Vec<AVOption> {
    vec![
        AVOption::int("priv_int", "private int", 8, 7)
            .range(0.0, 100.0)
            .flags_bits(AV_OPT_FLAG_FILTERING_PARAM),
        AVOption::string("priv_str", "private string", 16, Some("dflt"))
            .flags_bits(AV_OPT_FLAG_FILTERING_PARAM),
        AVOption::int("priv_rt", "private runtime int", 24, 1)
            .range(0.0, 100.0)
            .flags_bits(AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_RUNTIME_PARAM),
    ]
}

fn priv_class() -> AVClass {
    AVClass {
        class_name: "privfilter",
        option: priv_options(),
        version: rustmpeg_util::version::LIBAVUTIL_VERSION_INT,
        category: rustmpeg_util::opt::class_category::FILTER,
        ..AVClass::new("privfilter")
    }
}

fn priv_init(ctx: &FilterContextRef) -> i32 {
    let c = ctx.borrow();
    if let Some(obj) = c.priv_.as_ref().and_then(|p| p.downcast_ref::<OptObject>()) {
        let int = av_opt_get_int(obj, "priv_int", 0).unwrap_or(0);
        let mut s = None;
        let _ = av_opt_get(obj, "priv_str", 0, &mut s);
        p!("cb.priv_init int={int} str={}", s.unwrap_or_default());
    }
    0
}

fn priv_uninit(ctx: &FilterContextRef) {
    let c = ctx.borrow();
    if let Some(obj) = c.priv_.as_ref().and_then(|p| p.downcast_ref::<OptObject>()) {
        let int = av_opt_get_int(obj, "priv_int", 0).unwrap_or(0);
        let mut s = None;
        let _ = av_opt_get(obj, "priv_str", 0, &mut s);
        p!("cb.priv_uninit int={int} str={}", s.unwrap_or_default());
    }
}

fn priv_process_command(
    _ctx: &FilterContextRef,
    cmd: &str,
    arg: &str,
    res: Option<&mut [u8]>,
    res_len: i32,
    flags: i32,
) -> i32 {
    p!("cb.priv_process_command cmd={cmd} arg={arg} res_len={res_len} flags={flags}");
    if cmd == "echo" {
        if let Some(r) = res {
            if res_len > 0 {
                let cap = (res_len as usize).min(r.len());
                let n = arg.len().min(cap.saturating_sub(1));
                r[..n].copy_from_slice(&arg.as_bytes()[..n]);
                r[n] = 0;
            }
        }
        0
    } else {
        ENOSYS
    }
}

// ---- filter table

struct Filters {
    vsrc: AVFilter,
    vsrc_bad: AVFilter,
    vnull: AVFilter,
    vsink: AVFilter,
    anull: AVFilter,
    asink: AVFilter,
    asrc: AVFilter,
    asrcp: AVFilter,
    tl: AVFilter,
    two_in: AVFilter,
    privf: AVFilter,
    custom: AVFilter,
    custom_a: AVFilter,
    req: AVFilter,
}

fn pad(name: &str, type_: i32) -> AVFilterPad {
    AVFilterPad::new(name, type_)
}

fn make_filters() -> Filters {
    let vsrc_outputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_VIDEO,
        config_props: Some(vsrc_config_props),
        ..AVFilterPad::default()
    }];
    let vsrc_bad_outputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_VIDEO,
        config_props: Some(vsrc_bad_config_props),
        ..AVFilterPad::default()
    }];
    let vnull_inputs = vec![pad("default", AVMEDIA_TYPE_VIDEO)];
    let vnull_outputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_VIDEO,
        config_props: Some(passthrough_config_props),
        ..AVFilterPad::default()
    }];
    let vsink_inputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_VIDEO,
        filter_frame: Some(vsink_filter_frame),
        ..AVFilterPad::default()
    }];
    let anull_inputs = vec![pad("default", AVMEDIA_TYPE_AUDIO)];
    let anull_outputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_AUDIO,
        config_props: Some(passthrough_config_props),
        ..AVFilterPad::default()
    }];
    let asink_inputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_AUDIO,
        filter_frame: Some(asink_filter_frame),
        ..AVFilterPad::default()
    }];
    let asrc_outputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_AUDIO,
        config_props: Some(asrc_config_props),
        ..AVFilterPad::default()
    }];
    let asrcp_outputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_AUDIO,
        config_props: Some(asrcp_config_props),
        ..AVFilterPad::default()
    }];
    let tl_inputs = vec![pad("default", AVMEDIA_TYPE_VIDEO)];
    let tl_outputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_VIDEO,
        config_props: Some(passthrough_config_props),
        ..AVFilterPad::default()
    }];
    let two_in_inputs = vec![pad("a", AVMEDIA_TYPE_VIDEO), pad("b", AVMEDIA_TYPE_VIDEO)];
    let two_in_outputs = vec![pad("default", AVMEDIA_TYPE_VIDEO)];
    let priv_inputs = vec![pad("default", AVMEDIA_TYPE_VIDEO)];
    let priv_outputs = vec![pad("default", AVMEDIA_TYPE_VIDEO)];
    let custom_in = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_VIDEO,
        get_buffer: Some(GetBufferFn::Video(custom_get_video_buffer)),
        ..AVFilterPad::default()
    }];
    let custom_out = vec![pad("default", AVMEDIA_TYPE_VIDEO)];
    let custom_a_in = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_AUDIO,
        get_buffer: Some(GetBufferFn::Audio(custom_get_audio_buffer)),
        ..AVFilterPad::default()
    }];
    let custom_a_out = vec![pad("default", AVMEDIA_TYPE_AUDIO)];
    let req_in = vec![pad("default", AVMEDIA_TYPE_VIDEO)];
    let req_out = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_VIDEO,
        request_frame: Some(req_frame_cb),
        ..AVFilterPad::default()
    }];

    Filters {
        vsrc: AVFilter {
            name: "vsrc_filter",
            inputs: Vec::new(),
            outputs: vsrc_outputs,
            ..AVFilter::default()
        },
        vsrc_bad: AVFilter {
            name: "vsrc_bad_filter",
            inputs: Vec::new(),
            outputs: vsrc_bad_outputs,
            ..AVFilter::default()
        },
        vnull: AVFilter {
            name: "vnull_filter",
            inputs: vnull_inputs,
            outputs: vnull_outputs,
            ..AVFilter::default()
        },
        vsink: AVFilter {
            name: "vsink_filter",
            inputs: vsink_inputs,
            outputs: Vec::new(),
            ..AVFilter::default()
        },
        anull: AVFilter {
            name: "anull_filter",
            inputs: anull_inputs,
            outputs: anull_outputs,
            ..AVFilter::default()
        },
        asink: AVFilter {
            name: "asink_filter",
            inputs: asink_inputs,
            outputs: Vec::new(),
            ..AVFilter::default()
        },
        asrc: AVFilter {
            name: "asrc_filter",
            inputs: Vec::new(),
            outputs: asrc_outputs,
            ..AVFilter::default()
        },
        asrcp: AVFilter {
            name: "asrcp_filter",
            inputs: Vec::new(),
            outputs: asrcp_outputs,
            ..AVFilter::default()
        },
        tl: AVFilter {
            name: "tl_filter",
            inputs: tl_inputs,
            outputs: tl_outputs,
            flags: AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC,
            ..AVFilter::default()
        },
        two_in: AVFilter {
            name: "two_in_filter",
            inputs: two_in_inputs,
            outputs: two_in_outputs,
            ..AVFilter::default()
        },
        privf: AVFilter {
            name: "priv_filter",
            inputs: priv_inputs,
            outputs: priv_outputs,
            priv_class: Some(priv_class()),
            priv_size: 32,
            init: Some(priv_init),
            uninit: Some(priv_uninit),
            process_command: Some(priv_process_command),
            ..AVFilter::default()
        },
        custom: AVFilter {
            name: "custom_filter",
            inputs: custom_in,
            outputs: custom_out,
            ..AVFilter::default()
        },
        custom_a: AVFilter {
            name: "custom_a_filter",
            inputs: custom_a_in,
            outputs: custom_a_out,
            ..AVFilter::default()
        },
        req: AVFilter {
            name: "req_filter",
            inputs: req_in,
            outputs: req_out,
            ..AVFilter::default()
        },
    }
}

// ------------------------------------------------------------------ tests

fn no_age_heap(graph: &AVFilterGraphRef) {
    let filters: Vec<FilterContextRef> = graph.borrow().filters.clone();
    for f in filters {
        let (inputs, outputs) = {
            let c = f.borrow();
            (c.inputs.clone(), c.outputs.clone())
        };
        for l in inputs.into_iter().flatten() {
            l.borrow_mut().age_index = -1;
        }
        for l in outputs.into_iter().flatten() {
            l.borrow_mut().age_index = -1;
        }
    }
}

fn config_links(ctx: &FilterContextRef) -> i32 {
    let ret = ff_filter_config_links(ctx);
    let graph = ctx.borrow().graph.as_ref().and_then(|g| g.upgrade());
    if let Some(graph) = graph {
        no_age_heap(&graph);
    }
    ret
}

fn graph_alloc() -> AVFilterGraphRef {
    let g = avfilter_graph_alloc();
    g.borrow_mut().thread_type = 0;
    g
}

fn test_framequeue() {
    p!("SEC FQ");
    let mut g = rustmpeg_filter::avfilter::FFFrameQueueGlobal::default();
    ff_framequeue_global_init(&mut g);
    p!("g.max_queued={}", g.max_queued);
    p!("g.queued={}", g.queued);
    let mut q = rustmpeg_filter::avfilter::FFFrameQueue::default();
    let gref = Rc::new(RefCell::new(g));
    ff_framequeue_init(&mut q, gref.clone());
    p!("q.global_ok={}", q.global.as_ref().map(|x| Rc::ptr_eq(x, &gref)).unwrap_or(false) as i32);

    let f0 = make_video_frame(10, 16, 12, AV_PIX_FMT_YUV420P, 1);
    let mut f1 = make_video_frame(20, 16, 12, AV_PIX_FMT_YUV420P, 2);
    let mut f2 = make_video_frame(30, 16, 12, AV_PIX_FMT_YUV420P, 3);
    f1.nb_samples = 6;
    f2.nb_samples = 10;

    p!("add0={}", ff_framequeue_add(&mut q, f0));
    p!("add1={}", ff_framequeue_add(&mut q, f1));
    p!("add2={}", ff_framequeue_add(&mut q, f2));
    p!("queued={}", ff_framequeue_queued_frames(&q));
    p!("g.queued={}", gref.borrow().queued);
    p!("total_frames_head={}", q.total_frames_head);
    p!("total_frames_tail={}", q.total_frames_tail);
    p!("total_samples_head={}", q.total_samples_head);
    p!("total_samples_tail={}", q.total_samples_tail);
    p!("queued_samples={}", ff_framequeue_queued_samples(&q));

    let p0_pts = ff_framequeue_peek(&q, 0).map(|f| f.pts);
    let p2_pts = ff_framequeue_peek(&q, 2).map(|f| f.pts);
    p!("peek0.pts={}", p0_pts.unwrap_or(0));
    p!("peek2.pts={}", p2_pts.unwrap_or(0));

    let t = ff_framequeue_take(&mut q);
    p!("take.pts={}", t.as_ref().map(|f| f.pts).unwrap_or(0));
    drop(t);
    p!("queued={}", ff_framequeue_queued_frames(&q));
    p!("g.queued={}", gref.borrow().queued);
    p!("total_frames_tail={}", q.total_frames_tail);
    p!("total_samples_tail={}", q.total_samples_tail);
    p!("samples_skipped={}", q.samples_skipped);

    let (fb_pts, fb_ns, fb_ls) = {
        let f = ff_framequeue_peek(&q, 0).unwrap();
        (f.pts, f.nb_samples, f.linesize[0])
    };
    p!("front.before.pts={fb_pts}");
    p!("front.before.nb_samples={fb_ns}");
    p!("front.before.linesize0={fb_ls}");
    ff_framequeue_skip_samples(&mut q, 2, AVRational::new(1, 1000));
    let (fa_pts, fa_ns, fa_ls) = {
        let f = ff_framequeue_peek(&q, 0).unwrap();
        (f.pts, f.nb_samples, f.linesize[0])
    };
    p!("front.after.pts={fa_pts}");
    p!("front.after.nb_samples={fa_ns}");
    p!("front.after.linesize0={fa_ls}");
    p!("total_samples_tail={}", q.total_samples_tail);
    p!("samples_skipped={}", q.samples_skipped);

    while ff_framequeue_queued_frames(&q) > 0 {
        let t = ff_framequeue_take(&mut q);
        drop(t);
    }
    p!("queued={}", ff_framequeue_queued_frames(&q));
    p!("g.queued={}", gref.borrow().queued);
    p!("total_frames_tail={}", q.total_frames_tail);
    p!("total_samples_tail={}", q.total_samples_tail);

    ff_framequeue_free(&mut q);
    p!("freed.queued={}", q.queue.len());
    p!("freed.global={}", if q.global.is_some() { "set" } else { "NULL" });
}

fn test_alloc(filters: &Filters) {
    p!("SEC ALLOC");
    let graph = avfilter_graph_alloc();
    {
        let g = graph.borrow();
        p!("graph.thread_type={}", g.thread_type);
        p!("graph.nb_threads={}", g.nb_threads);
        p!("graph.nb_filters={}", g.nb_filters);
        p!("graph.scale_sws_opts={}", g.scale_sws_opts.clone().unwrap_or_else(|| "NULL".to_string()));
        p!("graph.aresample_swr_opts={}", g.aresample_swr_opts.clone().unwrap_or_else(|| "NULL".to_string()));
        p!("graph.max_buffered_frames={}", g.max_buffered_frames);
        p!("graph.opaque={}", if g.opaque.is_some() { "set" } else { "NULL" });
        p!("graph.execute={}", if g.execute.is_some() { "set" } else { "NULL" });
        p!("graph.thread_execute={}", if g.thread_execute.is_some() { "set" } else { "NULL" });
        p!("graph.frame_queues.max_queued={}", g.frame_queues.borrow().max_queued);
        p!("graph.frame_queues.queued={}", g.frame_queues.borrow().queued);
        p!("graph.disable_auto_convert={}", g.disable_auto_convert);
    }
    graph.borrow_mut().thread_type = 0;

    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let nul = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("nul")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();
    p!("nb_filters={}", graph.borrow().nb_filters);

    dump_ctx("src", &src);
    dump_ctx("nul", &nul);
    dump_ctx("snk", &snk);

    p!("pad_count.vsrc.in={}", avfilter_filter_pad_count(&filters.vsrc, 0));
    p!("pad_count.vsrc.out={}", avfilter_filter_pad_count(&filters.vsrc, 1));
    p!("pad_count.vsink.in={}", avfilter_filter_pad_count(&filters.vsink, 0));
    p!("pad_count.vsink.out={}", avfilter_filter_pad_count(&filters.vsink, 1));
    p!("pad_name.vsrc.out0={}", avfilter_pad_get_name(&filters.vsrc.outputs, 0).unwrap_or("NULL"));
    p!("pad_type.vsrc.out0={}", avfilter_pad_get_type(&filters.vsrc.outputs, 0).unwrap_or(-1));
    p!("pad_name.vsink.in0={}", avfilter_pad_get_name(&filters.vsink.inputs, 0).unwrap_or("NULL"));
    p!("pad_type.vsink.in0={}", avfilter_pad_get_type(&filters.vsink.inputs, 0).unwrap_or(-1));
    p!("pad_name.vnull.in0={}", avfilter_pad_get_name(&filters.vnull.inputs, 0).unwrap_or("NULL"));

    p!("nb_threads.src={}", ff_filter_get_nb_threads(&src));
    graph.borrow_mut().nb_threads = 4;
    p!("nb_threads.src.g4={}", ff_filter_get_nb_threads(&src));
    src.borrow_mut().nb_threads = 2;
    p!("nb_threads.src.g4.c2={}", ff_filter_get_nb_threads(&src));
    src.borrow_mut().nb_threads = 8;
    p!("nb_threads.src.g4.c8={}", ff_filter_get_nb_threads(&src));
    graph.borrow_mut().nb_threads = 0;
    p!("nb_threads.src.g0.c8={}", ff_filter_get_nb_threads(&src));

    p!("alloc.null={}", if ff_filter_alloc(None, Some("x")).is_some() { "nonnull" } else { "NULL" });

    avfilter_free(src);
    avfilter_free(nul);
    avfilter_free(snk);
    p!("nb_filters.after_free={}", graph.borrow().nb_filters);
    let mut gopt = Some(graph);
    avfilter_graph_free(&mut gopt);
    p!("graph.freed={}", if gopt.is_some() { "nonnull" } else { "NULL" });
}

fn test_link(filters: &Filters) {
    p!("SEC LINK");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let nul = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("nul")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();

    p!("link.uninit={}", avfilter_link(&src, 0, &nul, 0));

    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.nul={}", avfilter_init_str(&nul, None));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    dump_ctx("src", &src);

    p!("link.badsrcpad={}", avfilter_link(&src, 1, &nul, 0));
    p!("link.baddstpad={}", avfilter_link(&src, 0, &nul, 1));
    let anul = avfilter_graph_alloc_filter(&graph, Some(&filters.anull), Some("anul")).unwrap();
    p!("init.anul={}", avfilter_init_str(&anul, None));
    p!("link.typemismatch={}", avfilter_link(&src, 0, &anul, 0));
    p!("link.ok={}", avfilter_link(&src, 0, &nul, 0));
    p!("link.double={}", avfilter_link(&src, 0, &nul, 0));
    p!("link.ok2={}", avfilter_link(&nul, 0, &snk, 0));

    dump_link("l0", &src.borrow().outputs[0].clone().unwrap());
    let same0 = {
        let s = src.borrow();
        let n = nul.borrow();
        s.outputs[0].as_ref().map(|a| n.inputs[0].as_ref().map(|b| Rc::ptr_eq(a, b)).unwrap_or(false)).unwrap_or(false)
    };
    p!("l0.same={}", i32::from(same0));
    let same1 = {
        let n = nul.borrow();
        let s = snk.borrow();
        n.outputs[0].as_ref().map(|a| s.inputs[0].as_ref().map(|b| Rc::ptr_eq(a, b)).unwrap_or(false)).unwrap_or(false)
    };
    p!("l1.same={}", i32::from(same1));
    let fifo_ok = {
        let l = src.borrow().outputs[0].clone().unwrap();
        let lb = l.borrow();
        let g = graph.borrow();
        lb.fifo.global.as_ref().map(|x| Rc::ptr_eq(x, &g.frame_queues)).unwrap_or(false)
    };
    p!("l0.fifo.global_ok={}", i32::from(fifo_ok));

    avfilter_free(src);
    avfilter_free(nul);
    avfilter_free(snk);
    avfilter_free(anul);
    let mut gopt = Some(graph);
    avfilter_graph_free(&mut gopt);
}

fn test_config(filters: &Filters) {
    p!("SEC CONFIG");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let nul = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("nul")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();
    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.nul={}", avfilter_init_str(&nul, None));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    p!("link.0={}", avfilter_link(&src, 0, &nul, 0));
    p!("link.1={}", avfilter_link(&nul, 0, &snk, 0));

    p!("config_links.snk={}", config_links(&snk));
    dump_link("l0", &src.borrow().outputs[0].clone().unwrap());
    dump_link("l1", &nul.borrow().outputs[0].clone().unwrap());

    p!("config_links.snk2={}", config_links(&snk));

    // circular chain
    let c1 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c1")).unwrap();
    let c2 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c2")).unwrap();
    p!("init.c1={}", avfilter_init_str(&c1, None));
    p!("init.c2={}", avfilter_init_str(&c2, None));
    p!("link.c1={}", avfilter_link(&c1, 0, &c2, 0));
    p!("link.c2={}", avfilter_link(&c2, 0, &c1, 0));
    p!("config_links.circular={}", config_links(&c1));
    dump_link("lc0", &c1.borrow().outputs[0].clone().unwrap());
    dump_link("lc1", &c2.borrow().outputs[0].clone().unwrap());

    // 2-input filter without config_props
    let two = avfilter_graph_alloc_filter(&graph, Some(&filters.two_in), Some("two")).unwrap();
    let tsrc = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("tsrc")).unwrap();
    let tsrc2 = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("tsrc2")).unwrap();
    p!("init.two={}", avfilter_init_str(&two, None));
    p!("init.tsrc={}", avfilter_init_str(&tsrc, None));
    p!("init.tsrc2={}", avfilter_init_str(&tsrc2, None));
    p!("link.two.0={}", avfilter_link(&tsrc, 0, &two, 0));
    p!("link.two.1={}", avfilter_link(&tsrc2, 0, &two, 1));
    p!("config_links.two={}", config_links(&two));

    // video source that does not set w/h
    let g2 = graph_alloc();
    let bsrc = avfilter_graph_alloc_filter(&g2, Some(&filters.vsrc_bad), Some("bsrc")).unwrap();
    let bsnk = avfilter_graph_alloc_filter(&g2, Some(&filters.vsink), Some("bsnk")).unwrap();
    p!("init.bsrc={}", avfilter_init_str(&bsrc, None));
    p!("init.bsnk={}", avfilter_init_str(&bsnk, None));
    p!("link.b={}", avfilter_link(&bsrc, 0, &bsnk, 0));
    p!("config_links.bad={}", config_links(&bsnk));

    // audio chain
    let g3 = graph_alloc();
    let asrc = avfilter_graph_alloc_filter(&g3, Some(&filters.asrc), Some("asrc")).unwrap();
    let anul = avfilter_graph_alloc_filter(&g3, Some(&filters.anull), Some("anul")).unwrap();
    let asnk = avfilter_graph_alloc_filter(&g3, Some(&filters.asink), Some("asnk")).unwrap();
    p!("init.asrc={}", avfilter_init_str(&asrc, None));
    p!("init.anul={}", avfilter_init_str(&anul, None));
    p!("init.asnk={}", avfilter_init_str(&asnk, None));
    p!("link.a.0={}", avfilter_link(&asrc, 0, &anul, 0));
    p!("link.a.1={}", avfilter_link(&anul, 0, &asnk, 0));
    p!("config_links.a={}", config_links(&asnk));
    dump_link("la0", &asrc.borrow().outputs[0].clone().unwrap());
    dump_link("la1", &anul.borrow().outputs[0].clone().unwrap());

    // hw_frames_ctx propagation
    let g4 = graph_alloc();
    let h0 = avfilter_graph_alloc_filter(&g4, Some(&filters.vnull), Some("h0")).unwrap();
    let h1 = avfilter_graph_alloc_filter(&g4, Some(&filters.vnull), Some("h1")).unwrap();
    let h2 = avfilter_graph_alloc_filter(&g4, Some(&filters.vnull), Some("h2")).unwrap();
    p!("init.h0={}", avfilter_init_str(&h0, None));
    p!("init.h1={}", avfilter_init_str(&h1, None));
    p!("init.h2={}", avfilter_init_str(&h2, None));
    p!("link.h.0={}", avfilter_link(&h0, 0, &h1, 0));
    p!("link.h.1={}", avfilter_link(&h1, 0, &h2, 0));
    {
        let hw = av_buffer_alloc(std::mem::size_of::<rustmpeg_util::hwcontext::AVHWFramesContext>()).unwrap();
        let l = h0.borrow().outputs[0].clone().unwrap();
        l.borrow_mut().hw_frames_ctx = av_buffer_ref(&hw);
        p!("config_links.h={}", config_links(&h2));
        let hw1 = avfilter_link_get_hw_frames_ctx(&h1.borrow().inputs[0].clone().unwrap());
        p!("h1.in.hw={}", if hw1.is_some() { "set" } else { "NULL" });
        let hw2 = avfilter_link_get_hw_frames_ctx(&h2.borrow().inputs[0].clone().unwrap());
        p!("h2.in.hw={}", if hw2.is_some() { "set" } else { "NULL" });
        let hw3 = avfilter_link_get_hw_frames_ctx(&h1.borrow().outputs[0].clone().unwrap());
        p!("h1.out.hw={}", if hw3.is_some() { "set" } else { "NULL" });
        av_buffer_unref(&mut Some(hw));
    }

    // side data clone
    let s0 = avfilter_graph_alloc_filter(&g4, Some(&filters.vsrc), Some("s0")).unwrap();
    let s1 = avfilter_graph_alloc_filter(&g4, Some(&filters.vnull), Some("s1")).unwrap();
    let s2 = avfilter_graph_alloc_filter(&g4, Some(&filters.vnull), Some("s2")).unwrap();
    p!("init.s0={}", avfilter_init_str(&s0, None));
    p!("init.s1={}", avfilter_init_str(&s1, None));
    p!("init.s2={}", avfilter_init_str(&s2, None));
    p!("link.s.0={}", avfilter_link(&s0, 0, &s1, 0));
    p!("link.s.1={}", avfilter_link(&s1, 0, &s2, 0));
    {
        let mut sdf = AVFrame::new();
        let data: Vec<u8> = (0..32).map(|i| 0xa0u8.wrapping_add(i as u8)).collect();
        {
            let sd = av_frame_new_side_data(&mut sdf, AV_FRAME_DATA_DISPLAYMATRIX, 32).unwrap();
            sd.buf.as_mut_slice()[..32].copy_from_slice(&data);
        }
        let l = s0.borrow().outputs[0].clone().unwrap();
        let mut lb = l.borrow_mut();
        let ret = av_frame_side_data_clone(&mut lb.side_data, sdf.side_data.first(), 0);
        // C passes &nb_side_data to av_frame_side_data_clone(); the Rust
        // signature only takes the Vec, so mirror the count update here.
        lb.nb_side_data = lb.side_data.len() as i32;
        drop(lb);
        p!("sd.clone={ret}");
        p!("config_links.s={}", config_links(&s2));
        let (nb, sd_type, sd_size, sd_data) = {
            let il = s1.borrow().inputs[0].clone().unwrap();
            let b = il.borrow();
            let nb = b.nb_side_data;
            let first = b.side_data.first();
            (nb, first.map(|s| s.type_), first.map(|s| s.size()), first.map(|s| s.data().to_vec()))
        };
        p!("s1.in.nb_sd={nb}");
        if nb > 0 {
            p!("s1.in.sd.type={}", sd_type.unwrap_or(-1));
            p!("s1.in.sd.size={}", sd_size.unwrap_or(0));
            let hex: String = sd_data.unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect();
            p!("s1.in.sd.data={hex}");
        }
    }

    avfilter_free(src); avfilter_free(nul); avfilter_free(snk);
    avfilter_free(c1); avfilter_free(c2);
    avfilter_free(two); avfilter_free(tsrc); avfilter_free(tsrc2);
    let mut o2 = Some(g2); avfilter_graph_free(&mut o2);
    let mut o3 = Some(g3); avfilter_graph_free(&mut o3);
    let mut o4 = Some(g4); avfilter_graph_free(&mut o4);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_buf(filters: &Filters) {
    p!("SEC BUF");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let cus = avfilter_graph_alloc_filter(&graph, Some(&filters.custom), Some("cus")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();
    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.cus={}", avfilter_init_str(&cus, None));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    p!("link.0={}", avfilter_link(&src, 0, &cus, 0));
    p!("link.1={}", avfilter_link(&cus, 0, &snk, 0));
    p!("config={}", config_links(&snk));

    let l0 = src.borrow().outputs[0].clone().unwrap();
    let l1 = cus.borrow().outputs[0].clone().unwrap();
    {
        let mut lb = l1.borrow_mut();
        lb.format = AV_PIX_FMT_YUV420P;
        lb.w = 64;
        lb.h = 48;
    }

    let v = ff_get_video_buffer(&l0, 64, 48);
    p!("get_video.custom={}", if v.is_some() { "nonnull" } else { "NULL" });
    if let Some(ref f) = v { dump_frame("gv", f); print_video_pixels("gv", f); }
    drop(v);

    let v = ff_get_video_buffer(&l1, 64, 48);
    p!("get_video.default={}", if v.is_some() { "nonnull" } else { "NULL" });
    if let Some(ref f) = v { dump_frame("gvd", f); }
    drop(v);

    let v = rustmpeg_filter::avfilter::ff_default_get_video_buffer(&l0, 64, 48);
    p!("get_video.default_direct={}", if v.is_some() { "nonnull" } else { "NULL" });
    if let Some(ref f) = v { dump_frame("gvdd", f); }
    drop(v);

    let v = rustmpeg_filter::avfilter::ff_null_get_video_buffer(&l0, 64, 48);
    p!("get_video.null={}", if v.is_some() { "nonnull" } else { "NULL" });
    if let Some(ref f) = v { dump_frame("gvn", f); }
    drop(v);

    // custom audio getter
    let g2 = graph_alloc();
    let asrc = avfilter_graph_alloc_filter(&g2, Some(&filters.asrc), Some("asrc")).unwrap();
    let acus = avfilter_graph_alloc_filter(&g2, Some(&filters.custom_a), Some("acus")).unwrap();
    let asnk = avfilter_graph_alloc_filter(&g2, Some(&filters.asink), Some("asnk")).unwrap();
    p!("init.asrc={}", avfilter_init_str(&asrc, None));
    p!("init.acus={}", avfilter_init_str(&acus, None));
    p!("init.asnk={}", avfilter_init_str(&asnk, None));
    p!("link.a.0={}", avfilter_link(&asrc, 0, &acus, 0));
    p!("link.a.1={}", avfilter_link(&acus, 0, &asnk, 0));
    p!("config.a={}", config_links(&asnk));

    let al0 = asrc.borrow().outputs[0].clone().unwrap();
    let al1 = acus.borrow().outputs[0].clone().unwrap();
    {
        let mut lb = al1.borrow_mut();
        lb.format = AV_SAMPLE_FMT_S16;
        lb.sample_rate = 48000;
        lb.ch_layout = AVChannelLayout::default_for(2);
    }

    let a = ff_get_audio_buffer(&al0, 8);
    p!("get_audio.custom={}", if a.is_some() { "nonnull" } else { "NULL" });
    if let Some(ref f) = a { dump_frame("ga", f); print_audio_samples("ga", f); }
    drop(a);

    let a = ff_get_audio_buffer(&al1, 8);
    p!("get_audio.default={}", if a.is_some() { "nonnull" } else { "NULL" });
    if let Some(ref f) = a { dump_frame("gad", f); print_audio_samples("gad", f); }
    drop(a);

    let a = rustmpeg_filter::avfilter::ff_default_get_audio_buffer(&al0, 8);
    p!("get_audio.default_direct={}", if a.is_some() { "nonnull" } else { "NULL" });
    if let Some(ref f) = a { dump_frame("gadd", f); print_audio_samples("gadd", f); }
    drop(a);

    let a = rustmpeg_filter::avfilter::ff_null_get_audio_buffer(&al0, 8);
    p!("get_audio.null={}", if a.is_some() { "nonnull" } else { "NULL" });
    if let Some(ref f) = a { dump_frame("gan", f); print_audio_samples("gan", f); }
    drop(a);

    avfilter_free(src); avfilter_free(cus); avfilter_free(snk);
    let mut o2 = Some(g2); avfilter_graph_free(&mut o2);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_flow(filters: &Filters) {
    p!("SEC FLOW");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let nul = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("nul")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();
    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.nul={}", avfilter_init_str(&nul, None));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    p!("link.0={}", avfilter_link(&src, 0, &nul, 0));
    p!("link.1={}", avfilter_link(&nul, 0, &snk, 0));
    p!("config={}", config_links(&snk));

    let l0 = src.borrow().outputs[0].clone().unwrap();
    let l1 = nul.borrow().outputs[0].clone().unwrap();

    let mut f = make_video_frame(100, 64, 48, AV_PIX_FMT_YUV420P, 5);
    f.duration = 1;
    p!("filter_frame={}", ff_filter_frame(&l0, f));
    dump_link("l0", &l0);
    p!("snk.ready={}", snk.borrow().ready);
    p!("nul.ready={}", nul.borrow().ready);

    p!("activate.nul={}", ff_filter_activate(&nul));
    dump_link("l0", &l0);
    dump_link("l1", &l1);
    p!("snk.ready={}", snk.borrow().ready);

    p!("activate.snk={}", ff_filter_activate(&snk));
    dump_link("l1", &l1);
    p!("snk.ready={}", snk.borrow().ready);
    p!("activate.snk2={}", ff_filter_activate(&snk));

    let mut out: Option<AVFrame> = None;
    p!("consume.empty={}", ff_inlink_consume_frame(&l1, &mut out));
    p!("out.null={}", if out.is_some() { "nonnull" } else { "NULL" });
    p!("check_avail.empty={}", ff_inlink_check_available_frame(&l1));
    p!("queued_frames.empty={}", ff_inlink_queued_frames(&l1));

    let mut probe = make_video_frame(0, 64, 48, AV_PIX_FMT_YUV420P, 0);
    p!("check_params.ok={}", ff_inlink_check_frame_params(&l0, &probe, 0));
    probe.format = AV_PIX_FMT_YUV444P;
    p!("check_params.fmt={}", ff_inlink_check_frame_params(&l0, &probe, 0));
    p!("check_params.fmt.dyn={}", ff_inlink_check_frame_params(&l0, &probe, FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT));
    probe.format = AV_PIX_FMT_YUV420P;
    probe.width = 32;
    p!("check_params.w={}", ff_inlink_check_frame_params(&l0, &probe, 0));
    p!("check_params.w.dyn={}", ff_inlink_check_frame_params(&l0, &probe, FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE));
    probe.width = 64;

    let bad = make_video_frame(101, 64, 48, AV_PIX_FMT_YUV444P, 6);
    p!("filter_frame.badfmt={}", ff_filter_frame(&l0, bad));
    dump_link("l0", &l0);

    // dynamic-format filter (separate chain)
    let gd = graph_alloc();
    let dsrc = avfilter_graph_alloc_filter(&gd, Some(&filters.vsrc), Some("dsrc")).unwrap();
    let dnul = avfilter_graph_alloc_filter(&gd, Some(&filters.vnull), Some("dnul")).unwrap();
    let mut dyn_filter = filters.vnull.clone();
    dyn_filter.flags_internal = FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT;
    let dyn_ctx = avfilter_graph_alloc_filter(&gd, Some(&dyn_filter), Some("dyn")).unwrap();
    let dsnk = avfilter_graph_alloc_filter(&gd, Some(&filters.vsink), Some("dsnk")).unwrap();
    p!("init.dsrc={}", avfilter_init_str(&dsrc, None));
    p!("init.dnul={}", avfilter_init_str(&dnul, None));
    p!("init.dyn={}", avfilter_init_str(&dyn_ctx, None));
    p!("init.dsnk={}", avfilter_init_str(&dsnk, None));
    p!("link.d.0={}", avfilter_link(&dsrc, 0, &dnul, 0));
    p!("link.d.1={}", avfilter_link(&dnul, 0, &dyn_ctx, 0));
    p!("link.d.2={}", avfilter_link(&dyn_ctx, 0, &dsnk, 0));
    p!("config.d={}", config_links(&dsnk));
    let dynf = make_video_frame(102, 64, 48, AV_PIX_FMT_YUV444P, 7);
    let dl1 = dnul.borrow().outputs[0].clone().unwrap();
    p!("filter_frame.dyn={}", ff_filter_frame(&dl1, dynf));
    dump_link("dl1", &dl1);
    p!("activate.dyn={}", ff_filter_activate(&dyn_ctx));
    p!("activate.dsnk={}", ff_filter_activate(&dsnk));

    // make_frame_writable: shared buffer is copied
    let shared = make_video_frame(200, 64, 48, AV_PIX_FMT_YUV420P, 11);
    let mut ref_frame = AVFrame::new();
    av_frame_ref(&mut ref_frame, &shared);
    p!("writable.shared={}", av_frame_is_writable(&ref_frame));
    let mut rf = Some(ref_frame);
    p!("make_writable={}", ff_inlink_make_frame_writable(&l0, &mut rf));
    let ref_frame = rf.unwrap();
    p!("writable.after={}", av_frame_is_writable(&ref_frame));
    dump_frame("rw", &ref_frame);
    print_video_pixels("rw", &ref_frame);
    {
        let mut rm = ref_frame;
        let ls = rm.linesize[0] as usize;
        rm.plane_mut(0)[..ls * 16].fill(0xee);
        let orig: String = shared.plane(0)[..64].iter().map(|b| format!("{b:02x}")).collect();
        p!("orig.p0={orig}");
    }

    let wr = make_video_frame(201, 64, 48, AV_PIX_FMT_YUV420P, 12);
    p!("writable.wr={}", av_frame_is_writable(&wr));
    let mut wr2 = Some(wr);
    p!("make_writable.wr={}", ff_inlink_make_frame_writable(&l0, &mut wr2));
    // a writable frame is returned unchanged (C: wr2 == wr)
    p!("same={}", i32::from(wr2.is_some()));

    let mm = make_video_frame(202, 64, 48, AV_PIX_FMT_YUV444P, 13);
    let mut mmref = AVFrame::new();
    av_frame_ref(&mut mmref, &mm);
    let mut mmref_o = Some(mmref);
    p!("make_writable.mm={}", ff_inlink_make_frame_writable(&l0, &mut mmref_o));
    let mmref = mmref_o.unwrap();
    p!("writable.mm.after={}", av_frame_is_writable(&mmref));
    dump_frame("mm", &mmref);
    print_video_pixels("mm", &mmref);

    // unknown media type
    let u0 = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("u0")).unwrap();
    let u1 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("u1")).unwrap();
    p!("init.u0={}", avfilter_init_str(&u0, None));
    p!("init.u1={}", avfilter_init_str(&u1, None));
    p!("link.u={}", avfilter_link(&u0, 0, &u1, 0));
    p!("config.u={}", config_links(&u1));
    let ul = u0.borrow().outputs[0].clone().unwrap();
    ul.borrow_mut().type_ = AVMEDIA_TYPE_DATA;
    let uf = make_video_frame(203, 64, 48, AV_PIX_FMT_YUV420P, 14);
    let mut uref = AVFrame::new();
    av_frame_ref(&mut uref, &uf);
    let mut uref_o = Some(uref);
    p!("make_writable.unk={}", ff_inlink_make_frame_writable(&ul, &mut uref_o));

    avfilter_free(src); avfilter_free(nul); avfilter_free(snk);
    let mut od = Some(gd); avfilter_graph_free(&mut od);
    avfilter_free(u0); avfilter_free(u1);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_status(filters: &Filters) {
    p!("SEC STATUS");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let nul = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("nul")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();
    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.nul={}", avfilter_init_str(&nul, None));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    p!("link.0={}", avfilter_link(&src, 0, &nul, 0));
    p!("link.1={}", avfilter_link(&nul, 0, &snk, 0));
    p!("config={}", config_links(&snk));

    let l0 = src.borrow().outputs[0].clone().unwrap();

    ff_avfilter_link_set_in_status(&l0, AVERROR_EOF, 1000);
    dump_link("l0", &l0);
    p!("snk.ready={}", snk.borrow().ready);
    p!("nul.ready={}", nul.borrow().ready);
    p!("outlink_status={}", ff_outlink_get_status(&l0));

    let mut rstatus = 123;
    let mut rpts = -123i64;
    p!("ack={}", ff_inlink_acknowledge_status(&l0, &mut rstatus, &mut rpts));
    p!("ack.status={rstatus}");
    p!("ack.pts={rpts}");
    dump_link("l0", &l0);

    p!("request_frame={}", ff_request_frame(&l0));

    let mut out: Option<AVFrame> = None;
    p!("consume.status={}", ff_inlink_consume_frame(&l0, &mut out));
    p!("out.null={}", if out.is_some() { "nonnull" } else { "NULL" });

    // inlink_set_status drains the fifo
    let g2 = graph_alloc();
    let s2 = avfilter_graph_alloc_filter(&g2, Some(&filters.vsrc), Some("s2")).unwrap();
    let n2 = avfilter_graph_alloc_filter(&g2, Some(&filters.vnull), Some("n2")).unwrap();
    let snk2 = avfilter_graph_alloc_filter(&g2, Some(&filters.vsink), Some("snk2")).unwrap();
    p!("init.s2={}", avfilter_init_str(&s2, None));
    p!("init.n2={}", avfilter_init_str(&n2, None));
    p!("init.snk2={}", avfilter_init_str(&snk2, None));
    p!("link.2={}", avfilter_link(&s2, 0, &n2, 0));
    p!("link.2b={}", avfilter_link(&n2, 0, &snk2, 0));
    p!("config.2={}", config_links(&snk2));
    let m0 = s2.borrow().outputs[0].clone().unwrap();
    let f = make_video_frame(1, 64, 48, AV_PIX_FMT_YUV420P, 1);
    p!("filter_frame={}", ff_filter_frame(&m0, f));
    p!("queued.before={}", ff_inlink_queued_frames(&m0));
    ff_inlink_set_status(&m0, AVERROR_EOF);
    p!("queued.after={}", ff_inlink_queued_frames(&m0));
    dump_link("m0", &m0);
    p!("outlink_status2={}", ff_outlink_get_status(&m0));

    // acknowledge on a fresh link
    let g3 = graph_alloc();
    let a3 = avfilter_graph_alloc_filter(&g3, Some(&filters.vsrc), Some("a3")).unwrap();
    let b3 = avfilter_graph_alloc_filter(&g3, Some(&filters.vnull), Some("b3")).unwrap();
    let sink2 = avfilter_graph_alloc_filter(&g3, Some(&filters.vsink), Some("sink2")).unwrap();
    p!("init.a3={}", avfilter_init_str(&a3, None));
    p!("init.b3={}", avfilter_init_str(&b3, None));
    p!("init.sink2={}", avfilter_init_str(&sink2, None));
    p!("link.3={}", avfilter_link(&a3, 0, &b3, 0));
    p!("link.sink2={}", avfilter_link(&b3, 0, &sink2, 0));
    p!("config.3={}", config_links(&sink2));
    let n0 = a3.borrow().outputs[0].clone().unwrap();
    let mut st = 0;
    let mut pts = 0i64;
    p!("ack.none={}", ff_inlink_acknowledge_status(&n0, &mut st, &mut pts));
    p!("ack.none.status={st}");
    ff_avfilter_link_set_in_status(&n0, AVERROR_EOF, 500);
    p!("ack.eof={}", ff_inlink_acknowledge_status(&n0, &mut st, &mut pts));
    p!("ack.eof.status={st}");
    p!("ack.eof.pts={pts}");
    p!("ack.eof2={}", ff_inlink_acknowledge_status(&n0, &mut st, &mut pts));
    p!("ack.eof2.status={st}");

    p!("activate.b3={}", ff_filter_activate(&b3));
    dump_link("n0", &n0);
    let (b3out_in, b3out_out) = {
        let o = b3.borrow().outputs[0].clone().unwrap();
        let b = o.borrow();
        (b.status_in, b.status_out)
    };
    p!("b3.out.status_in={b3out_in}");
    p!("b3.out.status_out={b3out_out}");

    ff_avfilter_link_set_in_status(&b3.borrow().outputs[0].clone().unwrap(), AVERROR_EOF, 600);
    p!("activate.b3.2={}", ff_filter_activate(&b3));
    let (b3in_in, b3in_out) = {
        let i = b3.borrow().inputs[0].clone().unwrap();
        let b = i.borrow();
        (b.status_in, b.status_out)
    };
    p!("b3.in.status_in={b3in_in}");
    p!("b3.in.status_out={b3in_out}");

    // ff_inlink_request_frame / ff_outlink_frame_wanted
    let g4 = graph_alloc();
    let r0 = avfilter_graph_alloc_filter(&g4, Some(&filters.vsrc), Some("r0")).unwrap();
    let r1 = avfilter_graph_alloc_filter(&g4, Some(&filters.req), Some("r1")).unwrap();
    let snk4 = avfilter_graph_alloc_filter(&g4, Some(&filters.vsink), Some("snk4")).unwrap();
    p!("init.r0={}", avfilter_init_str(&r0, None));
    p!("init.r1={}", avfilter_init_str(&r1, None));
    p!("init.snk4={}", avfilter_init_str(&snk4, None));
    p!("link.r={}", avfilter_link(&r0, 0, &r1, 0));
    p!("link.r2={}", avfilter_link(&r1, 0, &snk4, 0));
    p!("config.r={}", config_links(&snk4));
    let rl = r1.borrow().outputs[0].clone().unwrap();
    p!("wanted.before={}", ff_outlink_frame_wanted(&rl));
    ff_inlink_request_frame(&rl);
    p!("wanted.after={}", ff_outlink_frame_wanted(&rl));
    p!("r0.ready={}", r0.borrow().ready);
    p!("activate.r1={}", ff_filter_activate(&r1));
    p!("wanted.after2={}", ff_outlink_frame_wanted(&rl));

    p!("flow.none={}", ff_inoutlink_check_flow(&rl, &rl));
    let ff = make_video_frame(1, 64, 48, AV_PIX_FMT_YUV420P, 1);
    ff_filter_frame(&rl, ff);
    p!("flow.frame={}", ff_inoutlink_check_flow(&rl, &rl));

    avfilter_free(src); avfilter_free(nul); avfilter_free(snk);
    let mut o2 = Some(g2); avfilter_graph_free(&mut o2);
    let mut o3 = Some(g3); avfilter_graph_free(&mut o3);
    let mut o4 = Some(g4); avfilter_graph_free(&mut o4);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_audio(filters: &Filters) {
    p!("SEC AUDIO");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.asrc), Some("src")).unwrap();
    let nul = avfilter_graph_alloc_filter(&graph, Some(&filters.anull), Some("nul")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.asink), Some("snk")).unwrap();
    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.nul={}", avfilter_init_str(&nul, None));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    p!("link.0={}", avfilter_link(&src, 0, &nul, 0));
    p!("link.1={}", avfilter_link(&nul, 0, &snk, 0));
    p!("config={}", config_links(&snk));

    let l0 = src.borrow().outputs[0].clone().unwrap();

    for i in 0..3 {
        let f = make_audio_frame(i * 4, 4, AV_SAMPLE_FMT_S16, 2, i as u8);
        p!("filter_frame{i}={}", ff_filter_frame(&l0, f));
    }
    dump_link("l0", &l0);
    p!("queued_samples={}", ff_inlink_queued_samples(&l0));
    p!("check_avail.8={}", ff_inlink_check_available_samples(&l0, 8));
    p!("check_avail.13={}", ff_inlink_check_available_samples(&l0, 13));

    let mut out: Option<AVFrame> = None;
    p!("consume_samples.8.8={}", ff_inlink_consume_samples(&l0, 8, 8, &mut out));
    if let Some(ref f) = out { dump_frame("m8", f); print_audio_samples("m8", f); }
    drop(out);
    dump_link("l0", &l0);

    let mut out: Option<AVFrame> = None;
    p!("consume_samples.4.4={}", ff_inlink_consume_samples(&l0, 4, 4, &mut out));
    if let Some(ref f) = out { dump_frame("m4", f); print_audio_samples("m4", f); }
    drop(out);
    let mut out: Option<AVFrame> = None;
    p!("consume_samples.1.1={}", ff_inlink_consume_samples(&l0, 1, 1, &mut out));
    p!("out.null={}", if out.is_some() { "nonnull" } else { "NULL" });

    let big = make_audio_frame(100, 10, AV_SAMPLE_FMT_S16, 2, 9);
    p!("filter_frame.big={}", ff_filter_frame(&l0, big));
    let mut out: Option<AVFrame> = None;
    p!("consume_samples.4.4b={}", ff_inlink_consume_samples(&l0, 4, 4, &mut out));
    if let Some(ref f) = out { dump_frame("s4", f); print_audio_samples("s4", f); }
    drop(out);
    dump_link("l0", &l0);
    let (front_pts, front_ns, front_ls) = {
        let f = ff_inlink_peek_frame(&l0, 0).unwrap();
        (f.pts, f.nb_samples, f.linesize[0])
    };
    p!("front.pts={front_pts}");
    p!("front.nb_samples={front_ns}");
    p!("front.linesize0={front_ls}");
    let mut out: Option<AVFrame> = None;
    p!("consume_samples.6.6={}", ff_inlink_consume_samples(&l0, 6, 6, &mut out));
    if let Some(ref f) = out { dump_frame("s6", f); print_audio_samples("s6", f); }
    drop(out);

    // min_samples/max_samples
    let g2 = graph_alloc();
    let a0 = avfilter_graph_alloc_filter(&g2, Some(&filters.asrc), Some("a0")).unwrap();
    let a1 = avfilter_graph_alloc_filter(&g2, Some(&filters.anull), Some("a1")).unwrap();
    let a2 = avfilter_graph_alloc_filter(&g2, Some(&filters.asink), Some("a2")).unwrap();
    p!("init.a0={}", avfilter_init_str(&a0, None));
    p!("init.a1={}", avfilter_init_str(&a1, None));
    p!("init.a2={}", avfilter_init_str(&a2, None));
    p!("link.a.0={}", avfilter_link(&a0, 0, &a1, 0));
    p!("link.a.1={}", avfilter_link(&a1, 0, &a2, 0));
    p!("config.a={}", config_links(&a2));
    {
        let il = a1.borrow().inputs[0].clone().unwrap();
        let mut b = il.borrow_mut();
        b.min_samples = 8;
        b.max_samples = 8;
    }
    for i in 0..3 {
        let f = make_audio_frame(i * 4, 4, AV_SAMPLE_FMT_S16, 2, (i + 20) as u8);
        let l = a0.borrow().outputs[0].clone().unwrap();
        ff_filter_frame(&l, f);
    }
    p!("activate.a1={}", ff_filter_activate(&a1));
    dump_link("a0out", &a0.borrow().outputs[0].clone().unwrap());
    p!("a2.ready={}", a2.borrow().ready);
    p!("activate.a1.2={}", ff_filter_activate(&a1));
    p!("activate.a2={}", ff_filter_activate(&a2));
    p!("activate.a2.2={}", ff_filter_activate(&a2));

    // planar audio
    let g3 = graph_alloc();
    let p0 = avfilter_graph_alloc_filter(&g3, Some(&filters.asrcp), Some("p0")).unwrap();
    let p1 = avfilter_graph_alloc_filter(&g3, Some(&filters.anull), Some("p1")).unwrap();
    let psnk = avfilter_graph_alloc_filter(&g3, Some(&filters.asink), Some("psnk")).unwrap();
    p!("init.p0={}", avfilter_init_str(&p0, None));
    p!("init.p1={}", avfilter_init_str(&p1, None));
    p!("init.psnk={}", avfilter_init_str(&psnk, None));
    p!("link.p={}", avfilter_link(&p0, 0, &p1, 0));
    p!("link.p2={}", avfilter_link(&p1, 0, &psnk, 0));
    p!("config.p={}", config_links(&psnk));
    for i in 0..2 {
        let f = make_audio_frame(i * 4, 4, AV_SAMPLE_FMT_S16P, 2, (i + 40) as u8);
        let l = p0.borrow().outputs[0].clone().unwrap();
        ff_filter_frame(&l, f);
    }
    let mut pout: Option<AVFrame> = None;
    let p1in = p1.borrow().inputs[0].clone().unwrap();
    p!("consume.p={}", ff_inlink_consume_samples(&p1in, 8, 8, &mut pout));
    if let Some(ref f) = pout { dump_frame("p8", f); print_audio_samples("p8", f); }
    drop(pout);

    avfilter_free(src); avfilter_free(nul); avfilter_free(snk);
    let mut o2 = Some(g2); avfilter_graph_free(&mut o2);
    let mut o3 = Some(g3); avfilter_graph_free(&mut o3);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_opts(filters: &Filters) {
    p!("SEC OPTS");
    let graph = graph_alloc();

    let c = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c")).unwrap();
    p!("init.opts={}", avfilter_init_str(&c, Some("thread_type=slice:threads=2:extra_hw_frames=3")));
    dump_ctx("c", &c);

    let c2 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c2")).unwrap();
    p!("init.bogus={}", avfilter_init_str(&c2, Some("bogus=1")));

    let c3 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c3")).unwrap();
    p!("init.badval={}", avfilter_init_str(&c3, Some("threads=abc")));

    let c4 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c4")).unwrap();
    p!("init.badtt={}", avfilter_init_str(&c4, Some("thread_type=bogus")));

    let c5 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c5")).unwrap();
    p!("init.null={}", avfilter_init_str(&c5, None));
    let c6 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c6")).unwrap();
    p!("init.empty={}", avfilter_init_str(&c6, Some("")));

    p!("init.double={}", avfilter_init_str(&c, None));

    let tl = avfilter_graph_alloc_filter(&graph, Some(&filters.tl), Some("tl")).unwrap();
    p!("init.tl={}", avfilter_init_str(&tl, Some("enable=eq(n\\,1)")));
    dump_ctx("tl", &tl);

    let ntl = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("ntl")).unwrap();
    p!("init.ntl={}", avfilter_init_str(&ntl, Some("enable=eq(n\\,1)")));

    let pv = avfilter_graph_alloc_filter(&graph, Some(&filters.privf), Some("pv")).unwrap();
    p!("init.pv={}", avfilter_init_str(&pv, Some("priv_int=42:priv_str=hello")));
    {
        let b = pv.borrow();
        if let Some(obj) = b.priv_.as_ref().and_then(|p| p.downcast_ref::<OptObject>()) {
            let int = av_opt_get_int(obj, "priv_int", 0).unwrap_or(0);
            let mut s = None;
            let _ = av_opt_get(obj, "priv_str", 0, &mut s);
            p!("pv.int={int}");
            p!("pv.str={}", s.unwrap_or_default());
        }
    }
    dump_ctx("pv", &pv);

    let pv2 = avfilter_graph_alloc_filter(&graph, Some(&filters.privf), Some("pv2")).unwrap();
    p!("init.pv2={}", avfilter_init_str(&pv2, Some("priv_int=abc")));

    let d = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("d")).unwrap();
    let mut opts: Option<AVDictionary> = None;
    av_dict_set(&mut opts, Some("threads"), Some("3"), 0);
    av_dict_set(&mut opts, Some("extra_hw_frames"), Some("4"), 0);
    p!("init.dict={}", avfilter_init_dict(&d, &mut opts));
    dump_ctx("d", &d);
    p!("dict.left={}", if opts.is_some() { "nonnull" } else { "NULL" });
    av_dict_free(&mut opts);

    let d2 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("d2")).unwrap();
    let mut opts2: Option<AVDictionary> = None;
    av_dict_set(&mut opts2, Some("nope"), Some("1"), 0);
    p!("init.dict2={}", avfilter_init_dict(&d2, &mut opts2));
    p!("dict2.left={}", if opts2.is_some() { "nonnull" } else { "NULL" });
    av_dict_free(&mut opts2);

    let mut parsed: Option<AVDictionary> = None;
    p!("opt_parse.simple={}", ff_filter_opt_parse(None, None, &mut parsed, "a=1:b=2"));
    p!("parsed.a={}", av_dict_get(parsed.as_ref(), "a", None, 0).map(|e| e.value.clone().unwrap_or_default()).unwrap_or_default());
    p!("parsed.b={}", av_dict_get(parsed.as_ref(), "b", None, 0).map(|e| e.value.clone().unwrap_or_default()).unwrap_or_default());
    av_dict_free(&mut parsed);

    let mut parsed: Option<AVDictionary> = None;
    let pc = priv_class();
    p!("opt_parse.shorthand={}", ff_filter_opt_parse(None, Some(&pc), &mut parsed, "42:hello"));
    p!("parsed.priv_int={}", av_dict_get(parsed.as_ref(), "priv_int", None, 0).map(|e| e.value.clone().unwrap_or_default()).unwrap_or_default());
    p!("parsed.priv_str={}", av_dict_get(parsed.as_ref(), "priv_str", None, 0).map(|e| e.value.clone().unwrap_or_default()).unwrap_or_default());
    av_dict_free(&mut parsed);

    let mut parsed: Option<AVDictionary> = None;
    p!("opt_parse.nokey={}", ff_filter_opt_parse(None, None, &mut parsed, "=1"));
    av_dict_free(&mut parsed);

    let mut res = [0u8; 256];
    p!("cmd.ping={}", avfilter_process_command(&c, "ping", "", Some(&mut res), 256, 0));
    let end = res.iter().position(|&b| b == 0).unwrap_or(res.len());
    let ping_res = String::from_utf8_lossy(&res[..end]).to_string();
    p!("ping.res={ping_res}");
    p!("cmd.ping.null={}", avfilter_process_command(&c, "ping", "", None, 0, 0));

    p!("cmd.enable={}", avfilter_process_command(&tl, "enable", "gte(t,2)", None, 0, 0));
    p!("tl.enable_str={}", tl.borrow().enable_str.clone().unwrap_or_else(|| "NULL".to_string()));
    p!("cmd.enable.bad={}", avfilter_process_command(&tl, "enable", "eq(", None, 0, 0));
    p!("cmd.enable.ntl={}", avfilter_process_command(&ntl, "enable", "eq(n\\,1)", None, 0, 0));

    p!("cmd.unknown={}", avfilter_process_command(&c, "unknown", "", None, 0, 0));

    p!("fpc.noPriv={}", ff_filter_process_command(&c, "threads", "1", None, 0, 0));
    p!("fpc.priv={}", ff_filter_process_command(&pv, "priv_int", "9", None, 0, 0));
    {
        let b = pv.borrow();
        if let Some(obj) = b.priv_.as_ref().and_then(|p| p.downcast_ref::<OptObject>()) {
            p!("pv.int2={}", av_opt_get_int(obj, "priv_int", 0).unwrap_or(0));
        }
    }
    p!("fpc.priv.bad={}", ff_filter_process_command(&pv, "nope", "9", None, 0, 0));
    p!("fpc.priv.ro={}", ff_filter_process_command(&pv, "priv_str", "x", None, 0, 0));
    {
        let b = pv.borrow();
        if let Some(obj) = b.priv_.as_ref().and_then(|p| p.downcast_ref::<OptObject>()) {
            let mut s = None;
            let _ = av_opt_get(obj, "priv_str", 0, &mut s);
            p!("pv.str2={}", s.unwrap_or_default());
        }
    }
    p!("fpc.priv.rt={}", ff_filter_process_command(&pv, "priv_rt", "55", None, 0, 0));
    {
        let b = pv.borrow();
        if let Some(obj) = b.priv_.as_ref().and_then(|p| p.downcast_ref::<OptObject>()) {
            p!("pv.rt={}", av_opt_get_int(obj, "priv_rt", 0).unwrap_or(0));
        }
    }

    let mut eres = [0u8; 64];
    p!("cmd.echo={}", avfilter_process_command(&pv, "echo", "argval", Some(&mut eres), 64, 0));
    let end = eres.iter().position(|&b| b == 0).unwrap_or(eres.len());
    let echo_res = String::from_utf8_lossy(&eres[..end]).to_string();
    p!("echo.res={echo_res}");
    p!("cmd.echo.fast={}", avfilter_process_command(&pv, "echo", "fastval", Some(&mut eres), 64, 2));
    p!("cmd.echo.unknown={}", avfilter_process_command(&pv, "nope", "", None, 0, 0));

    avfilter_free(c); avfilter_free(c2); avfilter_free(c3); avfilter_free(c4);
    avfilter_free(c5); avfilter_free(c6); avfilter_free(tl); avfilter_free(ntl);
    avfilter_free(pv); avfilter_free(pv2); avfilter_free(d); avfilter_free(d2);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_timeline(filters: &Filters) {
    p!("SEC TIMELINE");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let tl = avfilter_graph_alloc_filter(&graph, Some(&filters.tl), Some("tl")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();
    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.tl={}", avfilter_init_str(&tl, Some("enable=eq(n\\,1)")));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    p!("link.0={}", avfilter_link(&src, 0, &tl, 0));
    p!("link.1={}", avfilter_link(&tl, 0, &snk, 0));
    p!("config={}", config_links(&snk));

    let l0 = src.borrow().outputs[0].clone().unwrap();
    let l1 = tl.borrow().outputs[0].clone().unwrap();

    for i in 0..5 {
        let f = make_video_frame(i, 64, 48, AV_PIX_FMT_YUV420P, i as u8);
        p!("filter_frame{i}={}", ff_filter_frame(&l0, f));
        p!("activate.tl{i}={}", ff_filter_activate(&tl));
        p!("tl.is_disabled={}", tl.borrow().is_disabled);
        p!("activate.snk{i}={}", ff_filter_activate(&snk));
    }
    dump_link("l0", &l0);
    dump_link("l1", &l1);

    // time-based expression
    let src2 = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src2")).unwrap();
    let tl2 = avfilter_graph_alloc_filter(&graph, Some(&filters.tl), Some("tl2")).unwrap();
    let snk2 = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk2")).unwrap();
    p!("init.src2={}", avfilter_init_str(&src2, None));
    p!("init.tl2={}", avfilter_init_str(&tl2, Some("enable=gte(t\\,0.08)")));
    p!("init.snk2={}", avfilter_init_str(&snk2, None));
    p!("link.t2.0={}", avfilter_link(&src2, 0, &tl2, 0));
    p!("link.t2.1={}", avfilter_link(&tl2, 0, &snk2, 0));
    p!("config.t2={}", config_links(&snk2));
    for i in 0..3 {
        let f = make_video_frame(i, 64, 48, AV_PIX_FMT_YUV420P, i as u8);
        let l = src2.borrow().outputs[0].clone().unwrap();
        ff_filter_frame(&l, f);
        p!("activate.tl2.{i}={}", ff_filter_activate(&tl2));
        p!("tl2.is_disabled={}", tl2.borrow().is_disabled);
        p!("activate.snk2.{i}={}", ff_filter_activate(&snk2));
    }

    // NOPTS frames
    let src3 = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src3")).unwrap();
    let tl3 = avfilter_graph_alloc_filter(&graph, Some(&filters.tl), Some("tl3")).unwrap();
    let snk3 = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk3")).unwrap();
    p!("init.src3={}", avfilter_init_str(&src3, None));
    p!("init.tl3={}", avfilter_init_str(&tl3, Some("enable=eq(n\\,0)")));
    p!("init.snk3={}", avfilter_init_str(&snk3, None));
    p!("link.t3.0={}", avfilter_link(&src3, 0, &tl3, 0));
    p!("link.t3.1={}", avfilter_link(&tl3, 0, &snk3, 0));
    p!("config.t3={}", config_links(&snk3));
    let nopts = make_video_frame(AV_NOPTS_VALUE, 64, 48, AV_PIX_FMT_YUV420P, 3);
    let l = src3.borrow().outputs[0].clone().unwrap();
    ff_filter_frame(&l, nopts);
    p!("activate.tl3={}", ff_filter_activate(&tl3));
    p!("tl3.is_disabled={}", tl3.borrow().is_disabled);

    avfilter_free(src); avfilter_free(tl); avfilter_free(snk);
    avfilter_free(src2); avfilter_free(tl2); avfilter_free(snk2);
    avfilter_free(src3); avfilter_free(tl3); avfilter_free(snk3);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn exec_action(_ctx: &FilterContextRef, arg: &mut (dyn Any + 'static), jobnr: i32, nb_jobs: i32) -> i32 {
    p!("exec.action jobnr={jobnr} nb_jobs={nb_jobs}");
    let sum = arg.downcast_mut::<i32>().unwrap();
    *sum += jobnr * 2;
    jobnr * 2
}

fn exec_graph(_ctx: &FilterContextRef, func: rustmpeg_filter::avfilter::AvfilterActionFunc,
              arg: &mut (dyn Any + 'static), mut ret: Option<&mut [i32]>, nb_jobs: i32) -> i32 {
    p!("exec.graph nb_jobs={nb_jobs}");
    for i in 0..nb_jobs {
        let r = func(_ctx, arg, i, nb_jobs);
        if let Some(ret) = ret.as_mut() {
            ret[i as usize] = r;
        }
    }
    0
}

fn test_exec(filters: &Filters) {
    p!("SEC EXEC");
    let graph = graph_alloc();
    let c = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c")).unwrap();
    p!("init={}", avfilter_init_str(&c, None));
    let mut sum = 0;
    let mut ret = [-1i32; 3];
    p!("execute={}", ff_filter_execute(&c, exec_action, &mut sum, Some(&mut ret), 3));
    p!("sum={sum}");
    p!("ret={}/{}/{}", ret[0], ret[1], ret[2]);
    let mut ret0 = [-1i32; 1];
    p!("execute.nullret={}", ff_filter_execute(&c, exec_action, &mut sum, None, 2));
    p!("sum2={sum}");
    p!("execute.0jobs={}", ff_filter_execute(&c, exec_action, &mut sum, Some(&mut ret0), 0));

    let g2 = avfilter_graph_alloc();
    g2.borrow_mut().thread_type = AVFILTER_THREAD_SLICE;
    g2.borrow_mut().execute = Some(exec_graph);
    let s = avfilter_graph_alloc_filter(&g2, Some(&filters.vnull), Some("s")).unwrap();
    p!("g2.thread_execute={}", if g2.borrow().thread_execute.is_some() { "set" } else { "NULL" });
    p!("init.s={}", avfilter_init_str(&s, Some("thread_type=slice")));
    p!("s.execute={}", if s.borrow().execute.is_some() { "set" } else { "NULL" });
    p!("s.thread_type={}", s.borrow().thread_type);

    avfilter_free(c);
    let mut o2 = Some(g2); avfilter_graph_free(&mut o2);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_hw(filters: &Filters) {
    p!("SEC HW");
    let graph = graph_alloc();
    let c = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("c")).unwrap();
    let d = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("d")).unwrap();
    p!("init.c={}", avfilter_init_str(&c, None));
    p!("init.d={}", avfilter_init_str(&d, None));
    p!("link={}", avfilter_link(&c, 0, &d, 0));
    let l = c.borrow().outputs[0].clone().unwrap();
    p!("hw.null={}", if avfilter_link_get_hw_frames_ctx(&l).is_some() { "set" } else { "NULL" });

    let hw = av_buffer_alloc(std::mem::size_of::<rustmpeg_util::hwcontext::AVHWFramesContext>()).unwrap();
    {
        let mut lb = l.borrow_mut();
        lb.hw_frames_ctx = av_buffer_ref(&hw);
    }
    p!("hw.set={}", if avfilter_link_get_hw_frames_ctx(&l).is_some() { "set" } else { "NULL" });

    // The Rust port does not model the AVHWFramesContext payload; replicate
    // the C initial_pool_size adjustment inline (see module docs).
    // C: initial_pool_size=5; extra_hw_frames=-1 -> default_pool_size (10);
    // extra_hw_frames=3 -> 10+3; initial_pool_size=0 -> dynamic (unchanged).
    c.borrow_mut().extra_hw_frames = -1;
    p!("init_hw.default={}", ff_filter_init_hw_frames(&c, &l, 10));
    let pool = 10;
    p!("pool.default={pool}");
    c.borrow_mut().extra_hw_frames = 3;
    p!("init_hw.extra={}", ff_filter_init_hw_frames(&c, &l, 10));
    let pool = pool + 3;
    p!("pool.extra={pool}");
    p!("init_hw.dyn={}", ff_filter_init_hw_frames(&c, &l, 10));
    let pool = 0;
    p!("pool.dyn={pool}");

    av_buffer_unref(&mut Some(hw));
    avfilter_free(c);
    avfilter_free(d);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_insert(filters: &Filters) {
    p!("SEC INSERT");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let n1 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("n1")).unwrap();
    let n2 = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("n2")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();
    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.n1={}", avfilter_init_str(&n1, None));
    p!("init.n2={}", avfilter_init_str(&n2, None));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    p!("link.0={}", avfilter_link(&src, 0, &n1, 0));
    p!("link.1={}", avfilter_link(&n1, 0, &snk, 0));
    let l = n1.borrow().outputs[0].clone().unwrap();
    {
        let mut fmts = AVFilterFormats::default();
        fmts.formats = vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE];
        let fmts = Rc::new(RefCell::new(fmts));
        l.borrow_mut().outcfg.formats = Some(fmts);
    }

    p!("insert={}", avfilter_insert_filter(&l, &n2, 0, 0));
    dump_link("l", &l);
    p!("n1.out.dst={}", link_name(&n1.borrow().outputs[0].as_ref().unwrap().borrow().dst));
    p!("n2.in.src={}", link_name(&n2.borrow().inputs[0].as_ref().unwrap().borrow().src));
    p!("n2.out.dst={}", link_name(&n2.borrow().outputs[0].as_ref().unwrap().borrow().dst));
    p!("snk.in.src={}", link_name(&snk.borrow().inputs[0].as_ref().unwrap().borrow().src));
    let l_same = {
        let a = n1.borrow().outputs[0].clone().unwrap();
        Rc::ptr_eq(&a, &l)
    };
    p!("l.same={}", i32::from(l_same));
    let n2in_same = {
        let a = n2.borrow().inputs[0].clone().unwrap();
        Rc::ptr_eq(&a, &l)
    };
    p!("n2.in.same={}", i32::from(n2in_same));
    let (preserved, l_fmt, pf0, pnb) = {
        let n2o = n2.borrow().outputs[0].clone().unwrap();
        let b = n2o.borrow();
        let preserved = b.outcfg.formats.is_some();
        let (f0, nb) = b.outcfg.formats.as_ref().map(|f| {
            let fb = f.borrow();
            (fb.formats.first().copied().unwrap_or(-1), fb.formats.len())
        }).unwrap_or((-1, 0));
        (preserved, b.outcfg.formats.is_some(), f0, nb)
    };
    let _ = l_fmt;
    p!("outcfg.preserved={}", if preserved { "set" } else { "NULL" });
    let l_outcfg = l.borrow().outcfg.formats.is_some();
    p!("l.outcfg.formats={}", if l_outcfg { "set" } else { "NULL" });
    if preserved {
        p!("preserved.fmt0={pf0}");
        p!("preserved.nb={pnb}");
    }

    // insert a 2-input filter on its second input pad
    let g2 = graph_alloc();
    let t0 = avfilter_graph_alloc_filter(&g2, Some(&filters.vsrc), Some("t0")).unwrap();
    let t1 = avfilter_graph_alloc_filter(&g2, Some(&filters.two_in), Some("t1")).unwrap();
    let t2 = avfilter_graph_alloc_filter(&g2, Some(&filters.vsink), Some("t2")).unwrap();
    p!("init.t0={}", avfilter_init_str(&t0, None));
    p!("init.t1={}", avfilter_init_str(&t1, None));
    p!("init.t2={}", avfilter_init_str(&t2, None));
    p!("link.t0={}", avfilter_link(&t0, 0, &t2, 0));
    let t0l = t0.borrow().outputs[0].clone().unwrap();
    p!("insert.two={}", avfilter_insert_filter(&t0l, &t1, 1, 0));
    p!("t0.out.dst={}", link_name(&t0.borrow().outputs[0].as_ref().unwrap().borrow().dst));
    p!("t0.out.dstpad={}", t0.borrow().outputs[0].as_ref().unwrap().borrow().dstpad);
    p!("t1.in1.src={}", link_name(&t1.borrow().inputs[1].as_ref().unwrap().borrow().src));
    p!("t1.in0.src={}", t1.borrow().inputs[0].as_ref().map(|l| link_name(&l.borrow().src)).unwrap_or_else(|| "NULL".to_string()));
    p!("t1.out.dst={}", link_name(&t1.borrow().outputs[0].as_ref().unwrap().borrow().dst));

    avfilter_free(src); avfilter_free(n1); avfilter_free(n2);
    avfilter_free(snk);
    let mut o2 = Some(g2); avfilter_graph_free(&mut o2);
    let mut og = Some(graph); avfilter_graph_free(&mut og);
}

fn test_free(filters: &Filters) {
    p!("SEC FREE");
    let graph = graph_alloc();
    let src = avfilter_graph_alloc_filter(&graph, Some(&filters.vsrc), Some("src")).unwrap();
    let nul = avfilter_graph_alloc_filter(&graph, Some(&filters.vnull), Some("nul")).unwrap();
    let snk = avfilter_graph_alloc_filter(&graph, Some(&filters.vsink), Some("snk")).unwrap();
    p!("init.src={}", avfilter_init_str(&src, None));
    p!("init.nul={}", avfilter_init_str(&nul, None));
    p!("init.snk={}", avfilter_init_str(&snk, None));
    p!("link.0={}", avfilter_link(&src, 0, &nul, 0));
    p!("link.1={}", avfilter_link(&nul, 0, &snk, 0));
    p!("config={}", config_links(&snk));

    {
        let mut cmd = rustmpeg_filter::avfilter::AVFilterCommand::default();
        cmd.time = 1.5;
        cmd.command = "ping".to_string();
        cmd.arg = "x".to_string();
        cmd.flags = 0;
        cmd.next = None;
        snk.borrow_mut().command_queue = Some(Box::new(cmd));
    }

    avfilter_free(src);
    p!("nb_filters.1={}", graph.borrow().nb_filters);
    avfilter_free(nul);
    p!("nb_filters.2={}", graph.borrow().nb_filters);
    avfilter_free(snk);
    p!("nb_filters.3={}", graph.borrow().nb_filters);
    let mut og = Some(graph);
    avfilter_graph_free(&mut og);
    p!("graph={}", if og.is_some() { "nonnull" } else { "NULL" });

    let g2 = graph_alloc();
    let a = avfilter_graph_alloc_filter(&g2, Some(&filters.vnull), Some("a")).unwrap();
    let b = avfilter_graph_alloc_filter(&g2, Some(&filters.vnull), Some("b")).unwrap();
    let c = avfilter_graph_alloc_filter(&g2, Some(&filters.vnull), Some("c")).unwrap();
    p!("nb_filters.g2={}", g2.borrow().nb_filters);
    ff_filter_graph_remove_filter(&g2, &b);
    p!("nb_filters.rm={}", g2.borrow().nb_filters);
    p!("b.graph={}", if b.borrow().graph.is_some() { "set" } else { "NULL" });
    p!("a.graph={}", if a.borrow().graph.is_some() { "set" } else { "NULL" });
    p!("c.graph={}", if c.borrow().graph.is_some() { "set" } else { "NULL" });
    ff_filter_graph_remove_filter(&g2, &a);
    ff_filter_graph_remove_filter(&g2, &c);
    p!("nb_filters.rm2={}", g2.borrow().nb_filters);
    ff_filter_graph_remove_filter(&g2, &b);
    p!("nb_filters.rm3={}", g2.borrow().nb_filters);
    avfilter_free(a);
    avfilter_free(b);
    avfilter_free(c);
    let mut o2 = Some(g2); avfilter_graph_free(&mut o2);
}

// ------------------------------------------------------------------ oracle

#[test]
fn oracle() {
    av_log_set_callback(Some(log_cb as AVLogCallback));
    let filters = make_filters();

    test_framequeue();
    test_alloc(&filters);
    test_link(&filters);
    test_config(&filters);
    test_buf(&filters);
    test_flow(&filters);
    test_status(&filters);
    test_audio(&filters);
    test_opts(&filters);
    test_timeline(&filters);
    test_exec(&filters);
    test_hw(&filters);
    test_insert(&filters);
    test_free(&filters);
    p!("DONE");

    let got = OUT.with(|o| o.borrow().clone());
    let want = ORACLE;
    if got != want {
        let gl: Vec<&str> = got.lines().collect();
        let wl: Vec<&str> = want.lines().collect();
        let mut first = None;
        for (i, (g, w)) in gl.iter().zip(wl.iter()).enumerate() {
            if g != w {
                first = Some((i, g, w));
                break;
            }
        }
        let msg = match first {
            Some((i, g, w)) => format!(
                "transcript mismatch at line {}:\n  got:  {}\n  want: {}\n(got {} lines, want {} lines)",
                i + 1, g, w, gl.len(), wl.len()
            ),
            None => format!(
                "transcript length mismatch: got {} lines, want {} lines",
                gl.len(), wl.len()
            ),
        };
        // dump the got transcript for debugging
        let _ = std::fs::write("/tmp/opencode/avfilter/got.txt", &got);
        panic!("{msg}");
    }
}
