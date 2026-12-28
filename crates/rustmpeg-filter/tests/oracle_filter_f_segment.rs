//! Oracle differential for `f_segment` — `libavfilter/f_segment.c`
//! (FFmpeg release/9.1), the `segment` / `asegment` filters.
//!
//! # Oracles
//!
//! Two gcc-compiled (`-O2 -fwrapv`) C harnesses compile the **verbatim**
//! release/9.1 `libavfilter/f_segment.c` against the static `libavfilter.a`
//! / `libavutil.a` of the release/9.1 build tree at `/home/vscode/ffmpeg9`
//! (configured `--disable-asm --enable-static --disable-shared`,
//! `-DHAVE_AV_CONFIG_H`):
//!
//! * `harness_unit` `#include`s `f_segment.c` and drives the static
//!   functions `count_points` / `parse_points` / `init` / `config_input` /
//!   `current_segment_finished` directly (plus the `AVFilter` metadata),
//!   dumping every return code, points array and output pad.
//! * `harness_graph` drives the real filter-graph scheduler
//!   (`buffer`/`abuffer` -> `segment`/`asegment` -> `buffersink`/
//!   `abuffersink`) over deterministic video/audio inputs, dumping per
//!   output the frame `(pts, nb_samples)` list, the EOF status and its
//!   pts, and the filter's private state.
//!
//! Both transcripts are embedded verbatim (`fixtures/…`) and replayed
//! scenario-by-scenario against the Rust port; the full transcript must
//! match byte-for-byte.
//!
//! ```text
//! # from the configured FFmpeg 9.1 build tree:
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
//!     -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
//!     -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
//!     -DHAVE_AV_CONFIG_H -std=c17 \
//!     harness_unit.c $FF9/libavfilter/libavfilter.a \
//!     $FF9/libavformat/libavformat.a $FF9/libavcodec/libavcodec.a \
//!     $FF9/libswscale/libswscale.a $FF9/libswresample/libswresample.a \
//!     $FF9/libavutil/libavutil.a \
//!     -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o harness_unit
//! ./harness_unit > transcript_unit.txt
//! ./harness_graph > transcript_graph.txt
//! ```
//!
//! The harness sources are committed next to this test in
//! `tests/oracle_filter_f_segment/` (`harness_unit.c`, `harness_graph.c`,
//! `build.sh`); the two fixtures are their verbatim stdout.  `build.sh`
//! recompiles both harnesses against the reference tree and diffs the
//! regenerated transcripts against the committed fixtures.
//!
//! # Coverage
//!
//! * `count_points`: NULL, empty, leading/trailing/consecutive `|`.
//! * `parse_points`: relative `+` points, `sscanf` quirks (`0x10` -> 0,
//!   `1.5` -> 1, `1e3` -> 1, whitespace, sign-only), timestamp mode
//!   (`av_parse_time` duration semantics: bare number = seconds,
//!   `HH:MM:SS`, fractional), i64 saturation and `-fwrapv` overflow of
//!   `points[i] += ref`, more points than tokens / fewer points than
//!   tokens, empty tokens.
//! * `init`: frames/samples/timestamps, both/neither supplied, bad numbers,
//!   empty tokens, unknown option, output pad naming.
//! * `config_input`: rescale from `AV_TIME_BASE_Q` to 1/25, 1/44100,
//!   1/90000, 1/1000, 1/1, 1/30000; no-op in frames mode.
//! * `current_segment_finished`: video `frame_count_out - 1`, audio
//!   `sample_count_out - nb_samples`, timestamp `pts`, `AV_NOPTS_VALUE`.
//! * End-to-end: split at frame/sample/timestamp boundaries, zero points,
//!   points beyond the input, more segments than frames, relative points,
//!   mid-frame audio splitting (`ff_inlink_consume_samples`), the
//!   `diff <= 0` multi-point skip loop, `AV_NOPTS_VALUE` pts, NEAR_INF
//!   rescale rounding, EOF propagation and status pts.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

use rustmpeg_filter::avfilter::{
    avfilter_filter_pad_count, ff_avfilter_link_set_in_status, ff_framequeue_add,
    ff_framequeue_take, AVFilterContext, AVFilterLink, FilterContextRef, FilterLinkRef,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_filter::f_segment::{
    activate, audio_init, config_input, count_points, current_segment_finished, ff_af_asegment,
    ff_vf_segment, parse_points, segment_context, segment_init_str, video_init, SegmentContext,
};
use rustmpeg_util::error::{AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{av_frame_get_buffer, AVFrame};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16;

/// The gcc-compiled verbatim-C unit transcript (see module docs).
const UNIT_TRANSCRIPT: &str = include_str!("fixtures/oracle_filter_f_segment_unit.txt");
/// The gcc-compiled verbatim-C graph transcript (see module docs).
const GRAPH_TRANSCRIPT: &str = include_str!("fixtures/oracle_filter_f_segment_graph.txt");

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// A `FilterContextRef` whose private object is a plain [`SegmentContext`]
/// (the port's priv model), for driving the static functions directly.
fn fake_ctx(use_timestamps: i32) -> FilterContextRef {
    let ctx = Rc::new(RefCell::new(AVFilterContext::default()));
    ctx.borrow_mut().priv_ = Some(Box::new(SegmentContext {
        use_timestamps,
        ..Default::default()
    }));
    ctx
}

fn dump_priv(out: &mut String, ctx: &FilterContextRef, indent: &str) {
    let c = ctx.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<SegmentContext>())
        .expect("segment priv");
    let _ = write!(
        out,
        "{indent}priv: nb_points={} use_ts={} cur={} last={} points=[",
        s.nb_points, s.use_timestamps, s.current_point, s.last_pts
    );
    for (i, p) in s.points.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{p}");
    }
    let _ = writeln!(out, "]");
    let _ = write!(out, "{indent}pads: nb_outputs={}", c.nb_outputs);
    for pad in &c.output_pads {
        let _ = write!(
            out,
            " {}(t={})",
            pad.name.as_deref().unwrap_or_default(),
            pad.type_
        );
    }
    let _ = writeln!(out);
}

fn dump_points_vec(out: &mut String, points: &[i64]) {
    for (i, p) in points.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{p}");
    }
}

// ---------------------------------------------------------------------------
// unit transcript replay
// ---------------------------------------------------------------------------

fn replay_metadata(out: &mut String) {
    let _ = writeln!(out, "## metadata");
    let vf = ff_vf_segment();
    let af = ff_af_asegment();
    let _ = writeln!(
        out,
        "vf name={} desc={} flags=0x{:x} nb_inputs={} nb_outputs={}",
        vf.name,
        vf.description.unwrap_or_default(),
        vf.flags,
        avfilter_filter_pad_count(&vf, 0),
        avfilter_filter_pad_count(&vf, 1)
    );
    let _ = writeln!(
        out,
        "af name={} desc={} flags=0x{:x} nb_inputs={} nb_outputs={}",
        af.name,
        af.description.unwrap_or_default(),
        af.flags,
        avfilter_filter_pad_count(&af, 0),
        avfilter_filter_pad_count(&af, 1)
    );
    let _ = writeln!(
        out,
        "vf input0 name={} type={}",
        vf.inputs[0].name.as_deref().unwrap_or_default(),
        vf.inputs[0].type_
    );
    let _ = writeln!(
        out,
        "af input0 name={} type={}",
        af.inputs[0].name.as_deref().unwrap_or_default(),
        af.inputs[0].type_
    );
    let _ = writeln!(
        out,
        "vf flags_internal=0x{:x} af flags_internal=0x{:x}",
        vf.flags_internal, af.flags_internal
    );
}

fn replay_count_points(out: &mut String) {
    let _ = writeln!(out, "## count_points");
    let strs: [Option<&str>; 11] = [
        None,
        Some(""),
        Some("a"),
        Some("a|b"),
        Some("||"),
        Some("a|b|c"),
        Some("|a"),
        Some("a|"),
        Some("a||b"),
        Some("||||"),
        Some("0|1|2|3|4|5|6|7|8|9"),
    ];
    for s in strs {
        let mut n: i32 = -1;
        count_points(s, &mut n);
        let _ = writeln!(out, "count({})={}", s.unwrap_or("NULL"), n);
    }
}

struct ParseCase {
    str: &'static str,
    nb: i32,
    ts: i32,
}

fn replay_parse_points(out: &mut String) {
    let _ = writeln!(out, "## parse_points");
    let cases = [
        ParseCase { str: "1|2|3", nb: 3, ts: 0 },
        ParseCase { str: "0|0", nb: 2, ts: 0 },
        ParseCase { str: "+1|+2", nb: 2, ts: 0 },
        ParseCase { str: "1|+2|+3", nb: 3, ts: 0 },
        ParseCase { str: "abc", nb: 1, ts: 0 },
        ParseCase { str: "1|abc", nb: 2, ts: 0 },
        ParseCase { str: "", nb: 1, ts: 0 },
        ParseCase { str: "1||2", nb: 3, ts: 0 },
        ParseCase { str: " 42 ", nb: 1, ts: 0 },
        ParseCase { str: "0x10", nb: 1, ts: 0 },
        ParseCase { str: "-5|+3", nb: 2, ts: 0 },
        ParseCase { str: "1|2|3|4", nb: 4, ts: 0 },
        ParseCase { str: "1", nb: 1, ts: 0 },
        ParseCase { str: "1|2", nb: 3, ts: 0 },
        ParseCase { str: "1|2|3", nb: 2, ts: 0 },
        ParseCase { str: "1.5", nb: 1, ts: 0 },
        ParseCase { str: "1|2", nb: 2, ts: 1 },
        ParseCase { str: "00:00:01|00:00:02", nb: 2, ts: 1 },
        ParseCase { str: "+1|+1", nb: 2, ts: 1 },
        ParseCase { str: "1.5|2.5", nb: 2, ts: 1 },
        ParseCase { str: "abc", nb: 1, ts: 1 },
        ParseCase { str: "1|2", nb: 1, ts: 1 },
        ParseCase { str: "0:00:00.5|1:00:00", nb: 2, ts: 1 },
        ParseCase { str: "1e3", nb: 1, ts: 0 },
        ParseCase { str: "+", nb: 1, ts: 0 },
        ParseCase { str: "+|+", nb: 2, ts: 0 },
        ParseCase { str: "-0|+0", nb: 2, ts: 0 },
        ParseCase { str: "9223372036854775807|1", nb: 2, ts: 0 },
        ParseCase { str: "1|9223372036854775807", nb: 2, ts: 0 },
        ParseCase { str: "+9223372036854775807|+1", nb: 2, ts: 0 },
        ParseCase { str: "9223372036854775807|+1", nb: 2, ts: 0 },
        ParseCase { str: "-9223372036854775808|-1", nb: 2, ts: 0 },
        ParseCase { str: "9223372036854775808", nb: 1, ts: 0 },
        ParseCase { str: "-9223372036854775809", nb: 1, ts: 0 },
        ParseCase { str: "  +12  ", nb: 1, ts: 0 },
        ParseCase { str: "\t7\n", nb: 1, ts: 0 },
    ];
    for case in cases {
        let ctx = fake_ctx(case.ts);
        let mut pts = [-12345i64; 8];
        let ret = parse_points(&ctx, case.str, case.nb, &mut pts);
        let _ = write!(
            out,
            "parse(str=\"{}\" nb={} ts={}) ret={} pts=[",
            case.str, case.nb, case.ts, ret
        );
        dump_points_vec(out, &pts[..case.nb.max(0) as usize]);
        let _ = writeln!(out, "]");
    }
}

struct InitCase {
    args: Option<&'static str>,
    audio: bool,
}

fn replay_init(out: &mut String) {
    let _ = writeln!(out, "## init");
    let cases = [
        InitCase { args: Some("frames=2|4"), audio: false },
        InitCase { args: Some("frames=0"), audio: false },
        InitCase { args: Some("frames=1|2|3"), audio: false },
        InitCase { args: Some("timestamps=40000|80000"), audio: false },
        InitCase { args: Some("timestamps=+100000|+100000"), audio: false },
        InitCase { args: Some("frames="), audio: false },
        InitCase { args: Some(""), audio: false },
        InitCase { args: None, audio: false },
        InitCase { args: Some("frames=1:timestamps=2"), audio: false },
        InitCase { args: Some("frames=abc"), audio: false },
        InitCase { args: Some("frames=1||2"), audio: false },
        InitCase { args: Some("samples=100|200"), audio: true },
        InitCase { args: Some("samples=0"), audio: true },
        InitCase { args: Some("timestamps=1|2"), audio: true },
        InitCase { args: None, audio: true },
        InitCase { args: Some("bogus=1"), audio: false },
    ];
    for case in cases {
        let ctx = segment_context(!case.audio);
        let ret = match case.args {
            Some(a) => segment_init_str(&ctx, a),
            None => {
                if case.audio {
                    audio_init(&ctx)
                } else {
                    video_init(&ctx)
                }
            }
        };
        let _ = writeln!(
            out,
            "init({} audio={}) ret={}",
            case.args.unwrap_or("NULL"),
            i32::from(case.audio),
            ret
        );
        if ret >= 0 {
            dump_priv(out, &ctx, "   ");
        }
    }
}

struct ConfigCase {
    args: &'static str,
    num: i32,
    den: i32,
}

fn replay_config_input(out: &mut String) {
    let _ = writeln!(out, "## config_input");
    let cases = [
        ConfigCase { args: "timestamps=40000|80000", num: 1, den: 25 },
        ConfigCase { args: "timestamps=40000|80000", num: 1, den: 44100 },
        ConfigCase { args: "timestamps=40000|80000", num: 1, den: 90000 },
        ConfigCase { args: "timestamps=0|1000000", num: 1, den: 1000 },
        ConfigCase { args: "timestamps=+100000|+100000", num: 1, den: 25 },
        ConfigCase { args: "timestamps=0|0", num: 1, den: 25 },
        ConfigCase { args: "timestamps=1|2", num: 1, den: 1 },
        ConfigCase { args: "timestamps=1000000|2000000", num: 1, den: 30000 },
        ConfigCase { args: "frames=2|4", num: 1, den: 25 },
    ];
    for case in cases {
        let ctx = segment_context(true);
        let ret = segment_init_str(&ctx, case.args);
        if ret < 0 {
            let _ = writeln!(
                out,
                "config_input({} tb={}/{}) create ret={}",
                case.args, case.num, case.den, ret
            );
            continue;
        }
        let inlink = Rc::new(RefCell::new(AVFilterLink::default()));
        inlink.borrow_mut().dst = Some(Rc::downgrade(&ctx));
        inlink.borrow_mut().time_base = AVRational::new(case.num, case.den);
        let ret = config_input(&inlink);
        let _ = writeln!(
            out,
            "config_input({} tb={}/{}) ret={}",
            case.args, case.num, case.den, ret
        );
        dump_priv(out, &ctx, "   ");
    }
}

/// Build a context + input link for `current_segment_finished` drives.
fn csf_ctx(
    use_timestamps: i32,
    points: Vec<i64>,
    current_point: i32,
    type_: i32,
) -> (FilterContextRef, FilterLinkRef) {
    let ctx = Rc::new(RefCell::new(AVFilterContext::default()));
    ctx.borrow_mut().priv_ = Some(Box::new(SegmentContext {
        use_timestamps,
        current_point,
        nb_points: points.len() as i32,
        points,
        ..Default::default()
    }));
    let inlink = Rc::new(RefCell::new(AVFilterLink::default()));
    inlink.borrow_mut().type_ = type_;
    ctx.borrow_mut().inputs = vec![Some(inlink.clone())];
    ctx.borrow_mut().nb_inputs = 1;
    (ctx, inlink)
}

fn replay_csf(out: &mut String) {
    let _ = writeln!(out, "## current_segment_finished");
    // video: frame_count_out - 1 >= points[current_point]
    {
        let (ctx, inlink) = csf_ctx(0, vec![5, 10, i64::MAX], 0, AVMEDIA_TYPE_VIDEO);
        let frame = AVFrame::new();
        for fc in 0..=12 {
            inlink.borrow_mut().frame_count_out = fc;
            let ret = current_segment_finished(&ctx, &frame);
            let _ = writeln!(
                out,
                "csf video fc_out={fc} points=[5,10,MAX] cur=0 -> {ret}"
            );
        }
        ctx.borrow_mut()
            .priv_
            .as_mut()
            .and_then(|p| p.downcast_mut::<SegmentContext>())
            .unwrap()
            .current_point = 1;
        for fc in 8..=12 {
            inlink.borrow_mut().frame_count_out = fc;
            let ret = current_segment_finished(&ctx, &frame);
            let _ = writeln!(
                out,
                "csf video fc_out={fc} points=[5,10,MAX] cur=1 -> {ret}"
            );
        }
    }
    // audio: sample_count_out - nb_samples >= points[current_point]
    {
        let (ctx, inlink) = csf_ctx(0, vec![100, i64::MAX], 0, AVMEDIA_TYPE_AUDIO);
        let mut frame = AVFrame::new();
        frame.nb_samples = 50;
        for sc in (0..=250).step_by(50) {
            inlink.borrow_mut().sample_count_out = sc;
            let ret = current_segment_finished(&ctx, &frame);
            let _ = writeln!(
                out,
                "csf audio sc_out={sc} ns=50 points=[100,MAX] -> {ret}"
            );
        }
    }
    // timestamps mode: frame->pts >= points[current_point]
    {
        let (ctx, _inlink) = csf_ctx(1, vec![7, i64::MAX], 0, AVMEDIA_TYPE_VIDEO);
        let mut frame = AVFrame::new();
        for pts in 5..=9 {
            frame.pts = pts;
            let ret = current_segment_finished(&ctx, &frame);
            let _ = writeln!(out, "csf ts pts={pts} points=[7,MAX] -> {ret}");
        }
        frame.pts = AV_NOPTS_VALUE;
        let ret = current_segment_finished(&ctx, &frame);
        let _ = writeln!(out, "csf ts pts=NOPTS points=[7,MAX] -> {ret}");
    }
}

fn replay_unit(out: &mut String) {
    replay_metadata(out);
    replay_count_points(out);
    replay_parse_points(out);
    replay_init(out);
    replay_config_input(out);
    replay_csf(out);
}

// ---------------------------------------------------------------------------
// graph transcript replay (manual activate() drive)
// ---------------------------------------------------------------------------

/// Create the output links for a configured segment context and return them.
/// `dummy` is the shared sink context the outlinks point at; the caller must
/// keep it alive for as long as the links are used (the links hold only a
/// `Weak` reference, like a real graph).
fn make_outlinks(
    ctx: &FilterContextRef,
    type_: i32,
    tb: AVRational,
    dummy: &FilterContextRef,
) -> Vec<FilterLinkRef> {
    let nout = ctx.borrow().nb_outputs;
    let mut outlinks = Vec::new();
    for i in 0..nout {
        let l = Rc::new(RefCell::new(AVFilterLink::default()));
        {
            let mut b = l.borrow_mut();
            b.type_ = type_;
            b.src = Some(Rc::downgrade(ctx));
            b.srcpad = i as usize;
            b.dst = Some(Rc::downgrade(dummy));
            b.dstpad = 0;
            b.time_base = tb;
            if type_ == AVMEDIA_TYPE_VIDEO {
                b.format = AV_PIX_FMT_YUV420P;
                b.w = 16;
                b.h = 16;
                b.cfg_format = AV_PIX_FMT_YUV420P;
                b.cfg_w = 16;
                b.cfg_h = 16;
            }
        }
        ctx.borrow_mut().outputs[i as usize] = Some(l.clone());
        outlinks.push(l);
    }
    outlinks
}

fn make_inlink(ctx: &FilterContextRef, type_: i32, tb: AVRational) -> FilterLinkRef {
    let inlink = Rc::new(RefCell::new(AVFilterLink::default()));
    {
        let mut b = inlink.borrow_mut();
        b.type_ = type_;
        b.dst = Some(Rc::downgrade(ctx));
        b.dstpad = 0;
        b.time_base = tb;
        if type_ == AVMEDIA_TYPE_VIDEO {
            b.format = AV_PIX_FMT_YUV420P;
            b.w = 16;
            b.h = 16;
            b.cfg_format = AV_PIX_FMT_YUV420P;
            b.cfg_w = 16;
            b.cfg_h = 16;
        }
    }
    ctx.borrow_mut().inputs[0] = Some(inlink.clone());
    ctx.borrow_mut().nb_inputs = 1;
    inlink
}

/// Run `activate()` until every output link has a status (EOF), mirroring
/// the graph scheduler draining the sinks.
fn drive(ctx: &FilterContextRef) {
    let mut guard = 0usize;
    loop {
        let ret = activate(ctx);
        if ret < 0 {
            break;
        }
        let done = {
            let c = ctx.borrow();
            (0..c.nb_outputs).all(|i| {
                c.outputs[i as usize]
                    .as_ref()
                    .is_some_and(|o| o.borrow().status_in != 0)
            })
        };
        if done {
            break;
        }
        guard += 1;
        assert!(guard < 1_000_000, "activate() made no progress");
    }
}

fn drain_outlink(out: &mut String, idx: usize, ol: &FilterLinkRef) {
    let mut frames: Vec<(i64, i32)> = Vec::new();
    loop {
        let f = {
            let mut b = ol.borrow_mut();
            ff_framequeue_take(&mut b.fifo)
        };
        match f {
            Some(f) => frames.push((f.pts, f.nb_samples)),
            None => break,
        }
    }
    let (status, status_pts) = {
        let b = ol.borrow();
        (b.status_in, b.status_in_pts)
    };
    let _ = write!(out, "  out{idx} frames:");
    for (p, n) in &frames {
        let _ = write!(out, " ({p},{n})");
    }
    let _ = writeln!(out, " n={}", frames.len());
    let _ = writeln!(out, "  out{idx} status={status} status_pts={status_pts}");
}

fn dump_priv_graph(out: &mut String, ctx: &FilterContextRef) {
    let c = ctx.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<SegmentContext>())
        .expect("segment priv");
    let _ = write!(
        out,
        "   priv cur={} last={} nb_points={} points=[",
        s.current_point, s.last_pts, s.nb_points
    );
    dump_points_vec(out, &s.points);
    let _ = writeln!(out, "]");
}

fn run_video(
    out: &mut String,
    tag: &str,
    args: Option<&str>,
    pts_list: &[i64],
    tb_num: i32,
    tb_den: i32,
) {
    let _ = writeln!(
        out,
        "== {tag} args={} nframes={} tb={tb_num}/{tb_den}",
        args.unwrap_or("NULL"),
        pts_list.len()
    );
    let ctx = segment_context(true);
    let ret = match args {
        Some(a) => segment_init_str(&ctx, a),
        None => video_init(&ctx),
    };
    if ret < 0 {
        let _ = writeln!(out, "  seg_create ret={ret}");
        return;
    }
    let tb = AVRational::new(tb_num, tb_den);
    let dummy = Rc::new(RefCell::new(AVFilterContext::default()));
    let outlinks = make_outlinks(&ctx, AVMEDIA_TYPE_VIDEO, tb, &dummy);
    let inlink = make_inlink(&ctx, AVMEDIA_TYPE_VIDEO, tb);
    // avfilter_graph_config() runs the input pad's config_props callback
    // (config_input) once the link time base is known; the manual drive
    // must do the same or timestamp points are never rescaled.
    let ret = config_input(&inlink);
    assert_eq!(ret, 0, "config_input");
    for &pts in pts_list {
        let mut f = AVFrame::new();
        f.pts = pts;
        f.width = 16;
        f.height = 16;
        f.format = AV_PIX_FMT_YUV420P;
        f.time_base = tb;
        ff_framequeue_add(&mut inlink.borrow_mut().fifo, f);
    }
    let eof_pts = pts_list.last().copied().unwrap_or(0) + 1;
    ff_avfilter_link_set_in_status(&inlink, AVERROR_EOF, eof_pts);
    drive(&ctx);
    for (i, ol) in outlinks.iter().enumerate() {
        drain_outlink(out, i, ol);
    }
    dump_priv_graph(out, &ctx);
}

fn run_audio(
    out: &mut String,
    tag: &str,
    args: Option<&str>,
    ns_list: &[i32],
    pts_list: &[i64],
    sr: i32,
    tb_num: i32,
    tb_den: i32,
) {
    let _ = writeln!(
        out,
        "== {tag} args={} nframes={} sr={sr} tb={tb_num}/{tb_den}",
        args.unwrap_or("NULL"),
        ns_list.len()
    );
    let ctx = segment_context(false);
    let ret = match args {
        Some(a) => segment_init_str(&ctx, a),
        None => audio_init(&ctx),
    };
    if ret < 0 {
        let _ = writeln!(out, "  seg_create ret={ret}");
        return;
    }
    let tb = AVRational::new(tb_num, tb_den);
    let dummy = Rc::new(RefCell::new(AVFilterContext::default()));
    let outlinks = make_outlinks(&ctx, AVMEDIA_TYPE_AUDIO, tb, &dummy);
    for ol in &outlinks {
        let mut b = ol.borrow_mut();
        b.format = AV_SAMPLE_FMT_S16;
        b.sample_rate = sr;
        b.ch_layout = rustmpeg_util::frame::AVChannelLayout::default_for(2);
    }
    let inlink = make_inlink(&ctx, AVMEDIA_TYPE_AUDIO, tb);
    {
        let mut b = inlink.borrow_mut();
        b.format = AV_SAMPLE_FMT_S16;
        b.sample_rate = sr;
        b.ch_layout = rustmpeg_util::frame::AVChannelLayout::default_for(2);
    }
    // avfilter_graph_config() runs the input pad's config_props callback
    // (config_input) once the link time base is known; the manual drive
    // must do the same or timestamp points are never rescaled.
    let ret = config_input(&inlink);
    assert_eq!(ret, 0, "config_input");
    for (&pts, &ns) in pts_list.iter().zip(ns_list.iter()) {
        let mut f = AVFrame::new();
        f.pts = pts;
        f.nb_samples = ns;
        f.format = AV_SAMPLE_FMT_S16;
        f.sample_rate = sr;
        f.time_base = tb;
        f.ch_layout = rustmpeg_util::frame::AVChannelLayout::default_for(2);
        av_frame_get_buffer(&mut f, 0);
        ff_framequeue_add(&mut inlink.borrow_mut().fifo, f);
    }
    let eof_pts = pts_list.last().copied().unwrap_or(0)
        + i64::from(ns_list.last().copied().unwrap_or(0));
    ff_avfilter_link_set_in_status(&inlink, AVERROR_EOF, eof_pts);
    drive(&ctx);
    for (i, ol) in outlinks.iter().enumerate() {
        drain_outlink(out, i, ol);
    }
    dump_priv_graph(out, &ctx);
}

fn replay_graph(out: &mut String) {
    // ---------------- video: frames mode ----------------
    {
        let pts: Vec<i64> = (0..10).collect();
        run_video(out, "V1", Some("frames=2|4"), &pts, 1, 25);
    }
    {
        let pts = [0, 1, 2, 3, 4];
        run_video(out, "V2", Some("frames=0"), &pts, 1, 25);
    }
    {
        let pts = [0, 1, 2];
        run_video(out, "V3", Some("frames=1|2|3|4|5"), &pts, 1, 25);
    }
    {
        let pts = [0, 2, 4, 6, 8];
        run_video(out, "V4", Some("frames=3"), &pts, 1, 25);
    }
    {
        let pts = [0, 1, 2, 3, 4];
        run_video(out, "V5", Some("frames=100"), &pts, 1, 25);
    }
    {
        let pts = [0];
        run_video(out, "V6", Some("frames=1"), &pts, 1, 25);
    }
    // ---------------- video: timestamps mode ----------------
    {
        let pts: Vec<i64> = (0..10).collect();
        run_video(out, "V7", Some("timestamps=0.04|0.08"), &pts, 1, 25);
    }
    {
        let pts: Vec<i64> = (0..10).collect();
        run_video(out, "V8", Some("timestamps=+0.1|+0.1"), &pts, 1, 25);
    }
    {
        let pts = [0, 1, 2, 3];
        run_video(out, "V9", Some("timestamps=0|0"), &pts, 1, 25);
    }
    {
        let pts = [0, 1, 2, 3, 4, 5];
        run_video(out, "V10", Some("timestamps=0|0.001"), &pts, 1, 1000);
    }
    {
        let pts: Vec<i64> = (0..10).collect();
        run_video(out, "V11", Some("timestamps=0.04|0.08"), &pts, 1, 90000);
    }
    {
        let pts = [0, AV_NOPTS_VALUE, 2, 3, 4, 5];
        run_video(out, "V12", Some("timestamps=0.04|0.08"), &pts, 1, 25);
    }
    {
        let pts = [0, 1, 2, 3];
        run_video(out, "V13", Some("frames=0|0"), &pts, 1, 25);
    }
    {
        let pts = [0, 1, 2, 3, 4, 5];
        run_video(out, "V14", Some("timestamps=0.5|1.5"), &pts, 1, 1);
    }
    // ---------------- audio: samples mode ----------------
    {
        let ns: Vec<i32> = (0..10).map(|_| 50).collect();
        let pts: Vec<i64> = (0..10).map(|i| 50 * i).collect();
        run_audio(out, "A1", Some("samples=100|200"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns = [100, 100, 100, 100, 100];
        let pts = [0, 100, 200, 300, 400];
        run_audio(out, "A2", Some("samples=0"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns = [30, 70, 100, 50, 120, 80];
        let pts = [0, 30, 100, 200, 250, 370];
        run_audio(out, "A3", Some("samples=150|300"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns = [100, 100, 100];
        let pts = [0, 100, 200];
        run_audio(out, "A4", Some("samples=1000"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns: Vec<i32> = (0..8).map(|_| 25).collect();
        let pts: Vec<i64> = (0..8).map(|i| 25 * i).collect();
        run_audio(out, "A5", Some("samples=50|50|50"), &ns, &pts, 44100, 1, 44100);
    }
    // ---------------- audio: timestamps mode ----------------
    {
        let ns: Vec<i32> = (0..10).map(|_| 100).collect();
        let pts: Vec<i64> = (0..10).map(|i| 100 * i).collect();
        run_audio(out, "A6", Some("timestamps=0.02|0.04"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns = [100, 100, 100, 100, 100, 100];
        let pts = [0, 100, 200, 300, 400, 500];
        run_audio(out, "A7", Some("timestamps=+0.01|+0.01"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns = [4410, 4410, 4410, 4410];
        let pts = [0, 4410, 8820, 13230];
        run_audio(out, "A8", Some("timestamps=0.1|0.2"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns = [500];
        let pts = [0];
        run_audio(out, "A9", Some("samples=100"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns = [100, 100, 100];
        let pts = [0, 100, 200];
        run_audio(out, "A10", Some("samples=0|0"), &ns, &pts, 44100, 1, 44100);
    }
    {
        let ns = [1000, 1000, 1000, 1000];
        let pts = [0, 1000, 2000, 3000];
        run_audio(out, "A11", Some("samples=2500|2500"), &ns, &pts, 48000, 1, 48000);
    }
    // ---------------- error paths ----------------
    {
        let ctx = segment_context(true);
        let ret = video_init(&ctx);
        let _ = writeln!(out, "== E1 noargs ret={ret}");
    }
    {
        let ctx = segment_context(false);
        let ret = audio_init(&ctx);
        let _ = writeln!(out, "== E2 asegment noargs ret={ret}");
    }
    {
        let ctx = segment_context(true);
        let ret = segment_init_str(&ctx, "timestamps=1:frames=2");
        let _ = writeln!(out, "== E3 both ret={ret}");
    }
    {
        let ctx = segment_context(true);
        let ret = segment_init_str(&ctx, "frames=abc");
        let _ = writeln!(out, "== E4 badnum ret={ret}");
    }
    {
        let ctx = segment_context(true);
        let ret = segment_init_str(&ctx, "frames=1||2");
        let _ = writeln!(out, "== E5 emptytok ret={ret}");
    }
    {
        let ctx = segment_context(true);
        let ret = segment_init_str(&ctx, "bogus=1");
        let _ = writeln!(out, "== E6 unknownopt ret={ret}");
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn unit_transcript_matches_c_oracle() {
    let mut out = String::new();
    replay_unit(&mut out);
    assert_eq!(out, UNIT_TRANSCRIPT, "unit transcript mismatch");
}

#[test]
fn graph_transcript_matches_c_oracle() {
    let mut out = String::new();
    replay_graph(&mut out);
    assert_eq!(out, GRAPH_TRANSCRIPT, "graph transcript mismatch");
}
