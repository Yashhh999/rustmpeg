//! Oracle differential for `libavfilter/framesync.c` (FFmpeg release/9.1).
//!
//! The expected transcript below was produced by a C harness that compiles
//! the verbatim FFmpeg release/9.1 `libavfilter/framesync.c` with
//! `gcc -O2 -fwrapv` and links it against the static `libavfilter.a` /
//! `libavutil.a` of a release/9.1 build (`--disable-asm --enable-static`,
//! no ffmpeg CLI involved).  Every line of the transcript is therefore
//! upstream behavior, not a Rust re-derivation:
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
//!     -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
//!     -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
//!     -DHAVE_AV_CONFIG_H -std=c17 \
//!     harness.c $FF9/libavfilter/libavfilter.a ... -o harness
//! ./harness > transcript.txt
//! ```
//!
//! The harness hand-builds filter contexts/links (the same link machinery a
//! real graph uses: `ff_filter_frame` pushes into the input FIFOs,
//! `ff_avfilter_link_set_in_status` injects EOF, `ff_framesync_activate`
//! consumes) and drives the public `FFFrameSync` API over 21 deterministic
//! scenarios: dual-input sync with equal/different time bases, auto time
//! base selection, every `eof_action`/`shortest`/`repeatlast`/`ts_sync_mode`
//! combination, disabled timeline, `dualinput_get_writable`, AV_NOPTS_VALUE
//! and INT64_MAX timestamps, empty streams, the `FFERROR_NOT_READY` path,
//! output-status forwarding, generic 2/3-input sync levels, and the
//! `ff_framesync_get_frame` ownership paths.  The Rust port is replayed
//! scenario-by-scenario and the full transcript must match byte-for-byte.
//!
//! `AVERROR(EINVAL)` is `-22`, `AVERROR(ENOMEM)` is `-12`,
//! `AVERROR_EOF` is `-541478725` and `FFERROR_NOT_READY` is `-1497649742`
//! (POSIX errno / tag errors negated, see `rustmpeg_util::error`).

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

use rustmpeg_filter::avfilter::{
    avfilter_graph_alloc, avfilter_graph_alloc_filter, avfilter_link,
    ff_avfilter_link_set_in_status, ff_filter_frame, ff_inlink_consume_frame,
    ff_inlink_request_frame, ff_outlink_get_status, AVFilter, AVFilterPad, AVMEDIA_TYPE_VIDEO,
    FFERROR_NOT_READY, FilterContextRef, FilterLinkRef,
};
use rustmpeg_filter::framesync::{
    ff_framesync_activate, ff_framesync_configure, ff_framesync_dualinput_get,
    ff_framesync_dualinput_get_writable, ff_framesync_get_frame, ff_framesync_init,
    ff_framesync_init_dualinput, EOF_ACTION_ENDALL, EOF_ACTION_PASS, EOF_ACTION_REPEAT,
    EXT_INFINITY, EXT_NULL, EXT_STOP, FFFrameSync, FFFrameSyncIn, TS_DEFAULT, TS_NEAREST,
};
use rustmpeg_util::error::{AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{
    av_frame_alloc, av_frame_clone, av_frame_get_buffer, AVFrame,
};
use rustmpeg_util::log::av_log_set_level;
use rustmpeg_util::opt::AV_CLASS_STATE_INITIALIZED;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::rational::AVRational;

// ---------------------------------------------------------------------------
// Scenario model (mirrors harness.c).
// ---------------------------------------------------------------------------

const MAX_IN: usize = 4;
const MAX_FRAMES: usize = 64;

#[derive(Clone, Debug)]
struct Scenario {
    name: &'static str,
    nb_in: usize,
    dualinput: bool,
    eof_action: i32,
    shortest: i32,
    repeatlast: i32,
    ts_sync_mode: i32,
    fs_tb: AVRational,
    in_tb: [AVRational; MAX_IN],
    in_sync: [i32; MAX_IN],
    in_before: [i32; MAX_IN],
    in_after: [i32; MAX_IN],
    is_disabled: bool,
    nframes: [usize; MAX_IN],
    pts: [[i64; MAX_FRAMES]; MAX_IN],
    eof_pts: [i64; MAX_IN],
    n_activate: usize,
    want_output: bool,
    output_main: bool,
    get_writable: bool,
    out_tb: AVRational,
    set_output_status: bool,
    status: i32,
    status_pts: i64,
    keep_ref: bool,
    no_eof: bool,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            name: "",
            nb_in: 2,
            dualinput: true,
            eof_action: EOF_ACTION_REPEAT,
            shortest: 0,
            repeatlast: 1,
            ts_sync_mode: TS_DEFAULT,
            fs_tb: AVRational::new(1, 25),
            in_tb: [AVRational::new(1, 25); MAX_IN],
            in_sync: [0; MAX_IN],
            in_before: [0; MAX_IN],
            in_after: [0; MAX_IN],
            is_disabled: false,
            nframes: [0; MAX_IN],
            pts: [[0; MAX_FRAMES]; MAX_IN],
            eof_pts: [0; MAX_IN],
            n_activate: 32,
            want_output: true,
            output_main: true,
            get_writable: false,
            out_tb: AVRational::new(1, 25),
            set_output_status: false,
            status: AVERROR_EOF,
            status_pts: 0,
            keep_ref: false,
            no_eof: false,
        }
    }
}

fn frames(rows: &[&[i64]]) -> ([usize; MAX_IN], [[i64; MAX_FRAMES]; MAX_IN]) {
    let mut n = [0usize; MAX_IN];
    let mut p = [[0i64; MAX_FRAMES]; MAX_IN];
    for (i, row) in rows.iter().enumerate() {
        n[i] = row.len();
        for (j, &v) in row.iter().enumerate() {
            p[i][j] = v;
        }
    }
    (n, p)
}

fn sc(name: &'static str, rows: &[&[i64]]) -> Scenario {
    let (nframes, pts) = frames(rows);
    Scenario {
        name,
        nframes,
        pts,
        ..Default::default()
    }
}

fn tbs(a: AVRational, b: AVRational) -> [AVRational; MAX_IN] {
    [a, b, AVRational::new(0, 0), AVRational::new(0, 0)]
}

fn tbs3(a: AVRational, b: AVRational, c: AVRational) -> [AVRational; MAX_IN] {
    [a, b, c, AVRational::new(0, 0)]
}

fn arr2(a: i32, b: i32) -> [i32; MAX_IN] {
    [a, b, 0, 0]
}

fn arr3(a: i32, b: i32, c: i32) -> [i32; MAX_IN] {
    [a, b, c, 0]
}

fn scenarios() -> Vec<Scenario> {
    vec![
        Scenario {
            name: "dual_basic",
            eof_pts: [4, 7, 0, 0],
            ..sc("dual_basic", &[&[0, 1, 2, 3], &[0, 2, 4, 6]])
        },
        Scenario {
            name: "dual_different_tb",
            fs_tb: AVRational::new(0, 0),
            in_tb: tbs(AVRational::new(1, 25), AVRational::new(1, 50)),
            eof_pts: [75, 150, 0, 0],
            ..sc("dual_different_tb", &[&[0, 25, 50], &[0, 50, 100]])
        },
        Scenario {
            name: "dual_eof_pass",
            eof_action: EOF_ACTION_PASS,
            eof_pts: [4, 2, 0, 0],
            ..sc("dual_eof_pass", &[&[0, 1, 2, 3], &[0, 1]])
        },
        Scenario {
            name: "dual_eof_endall",
            eof_action: EOF_ACTION_ENDALL,
            eof_pts: [4, 2, 0, 0],
            ..sc("dual_eof_endall", &[&[0, 1, 2, 3], &[0, 1]])
        },
        Scenario {
            name: "dual_shortest",
            shortest: 1,
            eof_pts: [4, 2, 0, 0],
            ..sc("dual_shortest", &[&[0, 1, 2, 3], &[0, 1]])
        },
        Scenario {
            name: "dual_repeatlast0",
            repeatlast: 0,
            eof_pts: [4, 2, 0, 0],
            ..sc("dual_repeatlast0", &[&[0, 1, 2, 3], &[0, 1]])
        },
        Scenario {
            name: "dual_ts_nearest",
            ts_sync_mode: TS_NEAREST,
            eof_pts: [30, 33, 0, 0],
            ..sc("dual_ts_nearest", &[&[0, 10, 20], &[3, 13, 23]])
        },
        Scenario {
            name: "dual_auto_tb",
            fs_tb: AVRational::new(0, 0),
            in_tb: tbs(AVRational::new(1, 25), AVRational::new(1, 50)),
            eof_pts: [50, 100, 0, 0],
            ..sc("dual_auto_tb", &[&[0, 25], &[0, 50]])
        },
        Scenario {
            name: "dual_disabled",
            is_disabled: true,
            eof_pts: [3, 3, 0, 0],
            ..sc("dual_disabled", &[&[0, 1, 2], &[0, 1, 2]])
        },
        Scenario {
            name: "dual_get_writable",
            get_writable: true,
            keep_ref: true,
            eof_pts: [3, 3, 0, 0],
            ..sc("dual_get_writable", &[&[0, 1, 2], &[0, 1, 2]])
        },
        Scenario {
            name: "dual_nopts",
            eof_pts: [2, 3, 0, 0],
            ..sc(
                "dual_nopts",
                &[
                    &[AV_NOPTS_VALUE, 0, 1],
                    &[AV_NOPTS_VALUE, 0, 2],
                ],
            )
        },
        Scenario {
            name: "dual_int64max",
            eof_pts: [i64::MAX, 2, 0, 0],
            ..sc(
                "dual_int64max",
                &[&[i64::MAX - 1, i64::MAX], &[0, 1]],
            )
        },
        Scenario {
            name: "dual_empty",
            n_activate: 8,
            ..sc("dual_empty", &[&[], &[]])
        },
        Scenario {
            name: "dual_not_wanted",
            n_activate: 8,
            want_output: false,
            eof_pts: [2, 2, 0, 0],
            ..sc("dual_not_wanted", &[&[0, 1], &[0, 1]])
        },
        Scenario {
            name: "dual_not_ready",
            n_activate: 4,
            want_output: false,
            no_eof: true,
            ..sc("dual_not_ready", &[&[], &[]])
        },
        Scenario {
            name: "dual_forward_status",
            n_activate: 8,
            set_output_status: true,
            status: AVERROR_EOF,
            status_pts: 5,
            eof_pts: [2, 2, 0, 0],
            ..sc("dual_forward_status", &[&[0, 1], &[0, 1]])
        },
        Scenario {
            name: "generic_2",
            dualinput: false,
            in_sync: arr2(2, 1),
            in_before: arr2(EXT_STOP, EXT_NULL),
            in_after: arr2(EXT_INFINITY, EXT_INFINITY),
            eof_pts: [4, 7, 0, 0],
            ..sc("generic_2", &[&[0, 1, 2, 3], &[0, 2, 4, 6]])
        },
        Scenario {
            name: "generic_3",
            dualinput: false,
            nb_in: 3,
            in_tb: tbs3(
                AVRational::new(1, 25),
                AVRational::new(1, 25),
                AVRational::new(1, 25),
            ),
            in_sync: arr3(3, 2, 1),
            in_before: arr3(EXT_STOP, EXT_NULL, EXT_NULL),
            in_after: arr3(EXT_INFINITY, EXT_INFINITY, EXT_INFINITY),
            eof_pts: [3, 6, 9, 0],
            ..sc("generic_3", &[&[0, 1, 2], &[0, 2, 4], &[0, 3, 6]])
        },
        Scenario {
            name: "generic_nosync",
            dualinput: false,
            in_sync: arr2(0, 0),
            in_before: arr2(EXT_STOP, EXT_NULL),
            in_after: arr2(EXT_INFINITY, EXT_INFINITY),
            n_activate: 8,
            eof_pts: [2, 2, 0, 0],
            ..sc("generic_nosync", &[&[0, 1], &[0, 1]])
        },
        Scenario {
            name: "dual_single",
            n_activate: 16,
            eof_pts: [1, 1, 0, 0],
            ..sc("dual_single", &[&[0], &[0]])
        },
        Scenario {
            name: "dual_uneven",
            eof_pts: [5, 2, 0, 0],
            ..sc("dual_uneven", &[&[0, 1, 2, 3, 4], &[0, 1]])
        },
    ]
}

// ---------------------------------------------------------------------------
// Test filter (mirrors harness.c).
// ---------------------------------------------------------------------------

struct TestCtx {
    fs: Rc<RefCell<FFFrameSync>>,
    sc: Scenario,
}

fn test_filter(nb_in: usize) -> AVFilter {
    let mut f = AVFilter::new("testfs");
    f.inputs = (0..nb_in)
        .map(|i| AVFilterPad::new(&format!("input{i}"), AVMEDIA_TYPE_VIDEO))
        .collect();
    f.outputs = vec![AVFilterPad {
        name: Some("default".to_string()),
        type_: AVMEDIA_TYPE_VIDEO,
        config_props: Some(test_config_output),
        ..Default::default()
    }];
    f
}

fn src_filter() -> AVFilter {
    let mut f = AVFilter::new("testsrc");
    f.outputs = vec![AVFilterPad::new("default", AVMEDIA_TYPE_VIDEO)];
    f
}

fn sink_filter() -> AVFilter {
    let mut f = AVFilter::new("testsink");
    f.inputs = vec![AVFilterPad::new("default", AVMEDIA_TYPE_VIDEO)];
    f
}

fn test_ctx(ctx: &FilterContextRef) -> Rc<RefCell<TestCtx>> {
    ctx.borrow()
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<Rc<RefCell<TestCtx>>>())
        .cloned()
        .expect("test private data")
}

fn fs_rc(ctx: &FilterContextRef) -> Rc<RefCell<FFFrameSync>> {
    test_ctx(ctx).borrow().fs.clone()
}

fn test_config_output(outlink: &FilterLinkRef) -> i32 {
    let ctx = {
        let l = outlink.borrow();
        l.src.as_ref().and_then(|s| s.upgrade()).expect("config_output src")
    };
    let sc = test_ctx(&ctx).borrow().sc.clone();
    let fs = fs_rc(&ctx);
    let mut fs = fs.borrow_mut();
    let ret = if sc.dualinput {
        ff_framesync_init_dualinput(&mut fs, &ctx)
    } else {
        let ret = ff_framesync_init(&mut fs, &ctx, sc.nb_in as u32);
        if ret >= 0 {
            for i in 0..sc.nb_in {
                fs.in_[i].time_base = sc.in_tb[i];
                fs.in_[i].sync = sc.in_sync[i] as u32;
                fs.in_[i].before = sc.in_before[i];
                fs.in_[i].after = sc.in_after[i];
            }
        }
        ret
    };
    if ret < 0 {
        return ret;
    }
    fs.time_base = sc.fs_tb;
    fs.opt_eof_action = sc.eof_action;
    fs.opt_shortest = sc.shortest;
    fs.opt_repeatlast = sc.repeatlast;
    fs.opt_ts_sync_mode = sc.ts_sync_mode;
    fs.on_event = Some(test_on_event);
    fs.opaque = Some(Rc::new(()) as Rc<dyn std::any::Any>);
    ff_framesync_configure(&mut fs)
}

// ---------------------------------------------------------------------------
// Transcript helpers (mirror harness.c's dump_* / printf).
// ---------------------------------------------------------------------------

thread_local! {
    static OUTPUT: RefCell<String> = const { RefCell::new(String::new()) };
    static G_SC: RefCell<Option<Scenario>> = const { RefCell::new(None) };
    static KEPT: RefCell<[Option<AVFrame>; MAX_IN]> = const {
        RefCell::new([None, None, None, None])
    };
}

fn w(args: std::fmt::Arguments<'_>) {
    OUTPUT.with(|o| o.borrow_mut().write_fmt(args).unwrap());
}

fn frame_csum(f: &AVFrame) -> u32 {
    let plane = f.plane(0);
    if plane.is_empty() {
        return 0;
    }
    let stride = f.linesize[0] as usize;
    let mut c = 0u32;
    for y in 0..16 {
        for x in 0..16 {
            c = c.wrapping_mul(31).wrapping_add(u32::from(plane[y * stride + x]));
        }
    }
    c
}

fn dump_in(in_: &FFFrameSyncIn, i: usize, prefix: &str) {
    w(format_args!(
        "{prefix}in{i} state={} sync={} ts_mode={} before={} after={} pts={} pts_next={} have_next={} frame={}\n",
        in_.state,
        in_.sync,
        in_.ts_mode,
        in_.before,
        in_.after,
        in_.pts,
        in_.pts_next,
        in_.have_next,
        if in_.frame.is_some() { "yes" } else { "no" }
    ));
}

fn dump_fs(fs: &FFFrameSync) {
    w(format_args!(
        "  final fs pts={} eof={} ready={} sync_level={} time_base={}/{}\n",
        fs.pts,
        fs.eof,
        fs.frame_ready,
        fs.sync_level,
        fs.time_base.num,
        fs.time_base.den
    ));
    for i in 0..fs.nb_in as usize {
        dump_in(&fs.in_[i], i, "  final ");
    }
}

fn drain(sink_ctx: &FilterContextRef, tag: &str) {
    let in_link = sink_ctx.borrow().inputs[0].clone().expect("sink input");
    let mut f: Option<AVFrame> = None;
    let mut n = 0;
    w(format_args!("  {tag} out frames:"));
    loop {
        let ret = ff_inlink_consume_frame(&in_link, &mut f);
        if ret <= 0 {
            break;
        }
        let frame = f.take().expect("frame present");
        w(format_args!(
            " ({},{},{:08x})",
            frame.pts,
            frame.format,
            frame_csum(&frame)
        ));
        n += 1;
    }
    w(format_args!(" n={n}\n"));
    let status = ff_outlink_get_status(&in_link);
    let status_pts = in_link.borrow().status_in_pts;
    w(format_args!("  {tag} out status={status} status_pts={status_pts}\n"));
}

fn test_on_event(fs: &mut FFFrameSync) -> i32 {
    let sc = G_SC.with(|g| g.borrow().clone().expect("scenario"));
    let ctx = fs.parent.as_ref().expect("parent").clone();
    // The graph scheduler (which derives is_disabled from the timeline
    // enable expression on every consumed frame) is not run here; inject
    // the scenario value at event time to exercise the disabled path.
    ctx.borrow_mut().is_disabled = i32::from(sc.is_disabled);
    w(format_args!(
        "  event pts={} eof={} ready={} sync_level={}\n",
        fs.pts, fs.eof, fs.frame_ready, fs.sync_level
    ));
    for i in 0..fs.nb_in as usize {
        dump_in(&fs.in_[i], i, "    ");
    }
    if sc.dualinput {
        let mut f0: Option<AVFrame> = None;
        let mut f1: Option<AVFrame> = None;
        let ret = if sc.get_writable {
            ff_framesync_dualinput_get_writable(fs, &mut f0, &mut f1)
        } else {
            ff_framesync_dualinput_get(fs, &mut f0, &mut f1)
        };
        w(format_args!(
            "  dualinput_get{} ret={} f0={} f1={}\n",
            if sc.get_writable { "_writable" } else { "" },
            ret,
            if f0.is_some() { "yes" } else { "no" },
            if f1.is_some() { "yes" } else { "no" }
        ));
        if let Some(f) = &f0 {
            w(format_args!(
                "    f0 pts={} format={} csum={:08x}\n",
                f.pts,
                f.format,
                frame_csum(f)
            ));
        }
        if let Some(f) = &f1 {
            w(format_args!(
                "    f1 pts={} format={} csum={:08x}\n",
                f.pts,
                f.format,
                frame_csum(f)
            ));
        }
        if sc.output_main {
            if let Some(f) = f0.take() {
                let out_link = ctx.borrow().outputs[0].clone().expect("output link");
                let ret = ff_filter_frame(&out_link, f);
                w(format_args!("    output_main ret={ret}\n"));
            }
        } else {
            drop(f0);
        }
    } else {
        for i in 0..fs.nb_in as usize {
            let mut f: Option<AVFrame> = None;
            let ret = ff_framesync_get_frame(fs, i as u32, &mut f, 1);
            w(format_args!(
                "  get_frame in{i} ret={ret} frame={}\n",
                if f.is_some() { "yes" } else { "no" }
            ));
            if let Some(f) = f {
                w(format_args!(
                    "    pts={} format={} csum={:08x}\n",
                    f.pts,
                    f.format,
                    frame_csum(&f)
                ));
            }
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Driver (mirrors harness.c's run_scenario).
// ---------------------------------------------------------------------------

fn make_frame(pts: i64, tb: AVRational, with_buf: bool) -> AVFrame {
    let mut f = av_frame_alloc();
    f.pts = pts;
    f.format = AV_PIX_FMT_YUV420P;
    f.width = 16;
    f.height = 16;
    f.time_base = tb;
    if with_buf {
        let ret = av_frame_get_buffer(&mut f, 0);
        assert_eq!(ret, 0, "av_frame_get_buffer");
        let stride = f.linesize[0] as usize;
        {
            let plane = f.plane_mut(0);
            for y in 0..16 {
                for x in 0..16 {
                    plane[y * stride + x] =
                        pts.wrapping_add(x as i64).wrapping_add(y as i64) as u8;
                }
            }
        }
    }
    f
}

fn run_scenario(sc: &Scenario) {
    G_SC.with(|g| *g.borrow_mut() = Some(sc.clone()));
    OUTPUT.with(|o| o.borrow_mut().clear());
    w(format_args!("== {}\n", sc.name));
    let graph = avfilter_graph_alloc();
    let filter = test_filter(sc.nb_in);
    let fs_ctx = avfilter_graph_alloc_filter(&graph, Some(&filter), Some("fs")).expect("fs alloc");
    let test_rc = Rc::new(RefCell::new(TestCtx {
        fs: Rc::new(RefCell::new(FFFrameSync::default())),
        sc: sc.clone(),
    }));
    fs_ctx.borrow_mut().priv_ = Some(Box::new(test_rc));
    fs_ctx.borrow_mut().state_flags |= AV_CLASS_STATE_INITIALIZED;

    let mut src_ctxs = Vec::new();
    for _ in 0..sc.nb_in {
        let filter = src_filter();
        let ctx = avfilter_graph_alloc_filter(&graph, Some(&filter), Some("src")).expect("src alloc");
        ctx.borrow_mut().state_flags |= AV_CLASS_STATE_INITIALIZED;
        src_ctxs.push(ctx);
    }
    let filter = sink_filter();
    let sink_ctx = avfilter_graph_alloc_filter(&graph, Some(&filter), Some("sink")).expect("sink alloc");
    sink_ctx.borrow_mut().state_flags |= AV_CLASS_STATE_INITIALIZED;

    for i in 0..sc.nb_in {
        let ret = avfilter_link(&src_ctxs[i], 0, &fs_ctx, i as u32);
        assert_eq!(ret, 0, "link in");
    }
    let ret = avfilter_link(&fs_ctx, 0, &sink_ctx, 0);
    assert_eq!(ret, 0, "link out");

    for i in 0..sc.nb_in {
        let l = src_ctxs[i].borrow().outputs[0].clone().expect("src output");
        let mut lb = l.borrow_mut();
        lb.time_base = sc.in_tb[i];
        lb.format = AV_PIX_FMT_YUV420P;
        lb.w = 16;
        lb.h = 16;
        lb.cfg_format = AV_PIX_FMT_YUV420P;
        lb.cfg_w = 16;
        lb.cfg_h = 16;
        // avfilter_graph_config() would set this; the age heap is not
        // initialised because the graph scheduler is not run.
        lb.age_index = -1;
    }
    let out_link = fs_ctx.borrow().outputs[0].clone().expect("fs output");
    {
        let mut ob = out_link.borrow_mut();
        ob.time_base = sc.out_tb;
        ob.format = AV_PIX_FMT_YUV420P;
        ob.w = 16;
        ob.h = 16;
        ob.cfg_format = AV_PIX_FMT_YUV420P;
        ob.cfg_w = 16;
        ob.cfg_h = 16;
        ob.age_index = -1;
    }

    let ret = test_config_output(&out_link);
    w(format_args!("  config_output ret={ret}\n"));
    if ret < 0 {
        return;
    }

    for i in 0..sc.nb_in {
        for j in 0..sc.nframes[i] {
            let mut f = make_frame(sc.pts[i][j], sc.in_tb[i], true);
            if sc.keep_ref && i == 0 && j == 0 {
                let clone = av_frame_clone(&f).expect("av_frame_clone");
                KEPT.with(|k| k.borrow_mut()[0] = Some(f));
                f = clone;
            }
            let l = src_ctxs[i].borrow().outputs[0].clone().expect("src output");
            let ret = ff_filter_frame(&l, f);
            w(format_args!("  push in{i} pts={} ret={ret}\n", sc.pts[i][j]));
        }
    }

    if !sc.no_eof {
        for i in 0..sc.nb_in {
            let l = src_ctxs[i].borrow().outputs[0].clone().expect("src output");
            ff_avfilter_link_set_in_status(&l, AVERROR_EOF, sc.eof_pts[i]);
            w(format_args!("  eof in{i} pts={}\n", sc.eof_pts[i]));
        }
    }
    if sc.set_output_status {
        ff_avfilter_link_set_in_status(&out_link, sc.status, sc.status_pts);
        w(format_args!(
            "  out_status set={} pts={}\n",
            sc.status, sc.status_pts
        ));
    }

    for k in 0..sc.n_activate {
        if sc.want_output && ff_outlink_get_status(&out_link) == 0 {
            ff_inlink_request_frame(&out_link);
        }
        let fs = fs_rc(&fs_ctx);
        let ret = {
            let mut fsb = fs.borrow_mut();
            ff_framesync_activate(&mut fsb)
        };
        let (eof, ready, pts) = {
            let fsb = fs.borrow();
            (fsb.eof, fsb.frame_ready, fsb.pts)
        };
        w(format_args!(
            "  activate[{k}] ret={ret} eof={eof} ready={ready} pts={pts}\n"
        ));
        if ret < 0 && ret != FFERROR_NOT_READY {
            break;
        }
        if eof != 0 && ready == 0 {
            break;
        }
    }

    drain(&sink_ctx, "final");
    {
        let fs = fs_rc(&fs_ctx);
        let fsb = fs.borrow();
        dump_fs(&fsb);
    }
    KEPT.with(|k| {
        let mut k = k.borrow_mut();
        for slot in k.iter_mut() {
            *slot = None;
        }
    });
}

// ---------------------------------------------------------------------------
// Oracle.
// ---------------------------------------------------------------------------

#[test]
fn oracle() {
    av_log_set_level(rustmpeg_util::log::AV_LOG_QUIET);
    let mut out = String::new();
    for sc in scenarios() {
        run_scenario(&sc);
        out.push_str(&OUTPUT.with(|o| o.borrow().clone()));
    }
    let expected = include_str!("fixtures/oracle_filter_framesync.txt");
    assert_eq!(out, expected);
}
