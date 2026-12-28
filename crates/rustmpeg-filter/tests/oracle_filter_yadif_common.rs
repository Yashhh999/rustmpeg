//! Oracle differential for `yadif_common` — `libavfilter/yadif_common.c`
//! (FFmpeg release/9.1), the deinterlacing frame pipeline shared by
//! `vf_yadif.c`.
//!
//! # Oracle
//!
//! The expected transcript below was produced by a C harness that compiles
//! the **verbatim** release/9.1 `libavfilter/yadif_common.c` with
//! `gcc -O2 -fwrapv` against the real `libavutil.a` of the release/9.1
//! build tree at `/home/vscode/ffmpeg9` (configured `--disable-asm
//! --enable-static --disable-shared`, `-DHAVE_AV_CONFIG_H`).  The
//! libavfilter-internal framework functions that `yadif_common.c` calls
//! (`ff_get_video_buffer`, `ff_default_get_video_buffer`, `ff_filter_frame`,
//! `ff_request_frame`, `ff_ccfifo_*`) are deterministic stubs in the
//! harness; everything else (`AVFrame`, `av_image_copy2`, `av_reduce`,
//! `av_mul_q`, `av_log`, `av_frame_*`) is the real libavutil.
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
//!     -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
//!     -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
//!     -DHAVE_AV_CONFIG_H -std=c17 \
//!     -c $FF9/libavfilter/yadif_common.c -o yadif_common.o
//! gcc -O2 -fwrapv ... harness.c yadif_common.o $FF9/libavutil/libavutil.a \
//!     -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o harness
//! ./harness > transcript.txt
//! ```
//!
//! The harness drives `ff_yadif_config_output_common` /
//! `ff_yadif_filter_frame` / `ff_yadif_request_frame` / `ff_yadif_uninit`
//! and the `ff_yadif_options` table over deterministic scenarios and dumps
//! every observable: return codes, emitted frames (`pts`, `duration`,
//! `flags`, `repeat_pict`, `format`, dimensions, linesizes and an FNV-1a
//! hash of the active pixels), the `YADIFContext` state after every step,
//! link state, and every `av_log` message.  The Rust port is replayed
//! scenario-by-scenario and the full transcript must match byte-for-byte.
//!
//! # Notes on the replay
//!
//! * The C harness's `ff_filter_frame` stub dumps and frees the frame at
//!   the call site.  The crate's real `ff_filter_frame` queues the frame on
//!   the output link; the replay drains the queue immediately after each
//!   operation, so the `OUT` lines appear in the same order.
//! * The C harness's `ff_request_frame` stub returns `AVERROR_EOF` once the
//!   input queue is empty.  The crate's real `ff_request_frame` reports EOF
//!   through the link status (`status_in`), so the replay marks the input
//!   link `status_in = AVERROR_EOF` before the drain; the observable return
//!   codes are identical.
//! * `AVOption.offset` is layout-dependent (the C and Rust `YADIFContext`
//!   layouts differ), so the transcript records the offset as a stable
//!   field index (`mode` = 0, `parity` = 1, `deint` = 2, constants = -1).
//! * `AVOption.min`/`max` are integral for every yadif option; the harness
//!   prints them as integers (C `%g` would print the same values in
//!   scientific notation for `INT_MIN`/`INT_MAX`).
//!
//! `AVERROR(ENOMEM)` is `-12`, `AVERROR(EINVAL)` is `-22`,
//! `AVERROR_EOF` is `-541478725` (POSIX errno negated / `FFERRTAG`).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Mutex;

use rustmpeg_filter::avfilter::{
    ff_framequeue_take, AVFilterContext, AVFilterLink, AVMEDIA_TYPE_VIDEO, FilterContextRef,
    FilterLinkRef,
};
use rustmpeg_filter::yadif_common::{
    ff_yadif_config_output_common, ff_yadif_filter_frame, ff_yadif_request_frame, ff_yadif_uninit,
    ff_yadif_options, YADIFContext, YADIF_DEINT_ALL, YADIF_DEINT_INTERLACED, YADIF_FIELD_NORMAL,
    YADIF_PARITY_AUTO, YADIF_PARITY_BFF, YADIF_PARITY_TFF,
};
use rustmpeg_util::error::{AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{av_frame_get_buffer, frame_flag, AVFrame};
use rustmpeg_util::log::{
    av_log_default_callback, av_log_set_callback, AVLogCallback,
};
use rustmpeg_util::opt::{AVOptionType, OptDefaultValue, OptObject};
use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
use rustmpeg_util::rational::AVRational;

/// The gcc-compiled verbatim-C transcript (see module docs).
const TRANSCRIPT: &str = include_str!("fixtures/oracle_filter_yadif_common.txt");

/// The whole transcript, appended to by the scenario runner and by the
/// stub pixel filter (which is a plain `fn` pointer and cannot capture the
/// runner's buffer).  A single test drives everything, so the mutex is
/// uncontended.
static TRANSCRIPT_BUF: Mutex<String> = Mutex::new(String::new());

fn transcribe(s: &str) {
    TRANSCRIPT_BUF
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_str(s);
}

/// C harness `log_callback`: `printf("LOG[%d] ", level); vprintf(fmt, vl);`.
fn log_callback(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    transcribe(&format!("LOG[{level}] {msg}"));
}

thread_local! {
    /// The output link of the scenario currently running.  The C harness's
    /// `ff_filter_frame` stub dumps the frame at the call site; the crate's
    /// real `ff_filter_frame` queues it, so the stub pixel filter drains
    /// the queue at its start to reproduce the exact `FILTER`/`OUT`
    /// interleaving (the last frame of an operation is drained by the
    /// runner afterwards).
    static OUT_LINK: RefCell<Option<FilterLinkRef>> = const { RefCell::new(None) };
}

fn drain_out_transcribe() {
    OUT_LINK.with(|l| {
        let link = l.borrow().clone();
        if let Some(link) = link {
            for f in drain_out(&link) {
                transcribe(&format!("OUT {}\n", dump_frame(&f)));
            }
        }
    });
}

// ---------------------------------------------------------------------------
// scenario description
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FrameSpec {
    pts: i64,
    flags: i32,
    repeat_pict: i32,
    align: i32,
    seed: i32,
}

const fn fs(pts: i64, flags: i32, repeat_pict: i32, align: i32, seed: i32) -> FrameSpec {
    FrameSpec {
        pts,
        flags,
        repeat_pict,
        align,
        seed,
    }
}

struct Scenario {
    name: &'static str,
    fmt: i32,
    w: i32,
    h: i32,
    tb: AVRational,
    fr: AVRational,
    mode: i32,
    parity: i32,
    deint: i32,
    is_disabled: i32,
    pts_multiplier: i32,
    filter_ret: i32,
    frames: &'static [FrameSpec],
    drain: bool,
}

// ---------------------------------------------------------------------------
// deterministic pixel helpers
// ---------------------------------------------------------------------------

fn fnv1a_update(mut h: u64, p: &[u8]) -> u64 {
    for &b in p {
        h ^= u64::from(b);
        h = h.wrapping_mul(1099511628211);
    }
    h
}

/// `AV_CEIL_RSHIFT` plane dimensions for plane `p`.
fn plane_dims(desc: &PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
    if p == 1 || p == 2 {
        (
            ((i64::from(w) + (1 << desc.log2_chroma_w) - 1) >> desc.log2_chroma_w) as usize,
            ((i64::from(h) + (1 << desc.log2_chroma_h) - 1) >> desc.log2_chroma_h) as usize,
        )
    } else {
        (w.max(0) as usize, h.max(0) as usize)
    }
}

fn fill_plane(f: &mut AVFrame, desc: &PixDesc, p: usize, seed: i32) {
    let (pw, ph) = plane_dims(desc, f.width, f.height, p);
    for y in 0..ph {
        let ls = f.linesize[p] as usize;
        let base = y * ls;
        let plane = f.plane_mut(p);
        for x in 0..pw {
            plane[base + x] =
                (seed.wrapping_add(x as i32 * 5).wrapping_add(y as i32 * 11).wrapping_add(p as i32 * 17))
                    as u8;
        }
    }
}

fn make_frame(
    fmt: i32,
    w: i32,
    h: i32,
    pts: i64,
    flags: i32,
    repeat_pict: i32,
    align: i32,
    seed: i32,
) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = fmt;
    f.width = w;
    f.height = h;
    f.pts = pts;
    f.flags = flags;
    f.repeat_pict = repeat_pict;
    assert_eq!(av_frame_get_buffer(&mut f, align), 0, "av_frame_get_buffer");
    let desc = av_pix_fmt_desc_get(fmt).expect("pix desc");
    for p in 0..desc.nb_components.max(0) as usize {
        fill_plane(&mut f, desc, p, seed);
    }
    f
}

// ---------------------------------------------------------------------------
// stub pixel filter (C: stub_filter)
// ---------------------------------------------------------------------------

fn stub_filter(
    _ctx: &FilterContextRef,
    dstpic: &mut AVFrame,
    parity: i32,
    tff: i32,
) -> i32 {
    // Emit the frame queued by the previous ff_filter_frame() call (see
    // OUT_LINK) so the transcript interleaves FILTER/OUT like the C harness.
    drain_out_transcribe();
    transcribe(&format!("FILTER parity={parity} tff={tff}\n"));
    let desc = av_pix_fmt_desc_get(dstpic.format).expect("pix desc");
    for p in 0..desc.nb_components.max(0) as usize {
        let (pw, ph) = plane_dims(desc, dstpic.width, dstpic.height, p);
        for y in 0..ph {
            let ls = dstpic.linesize[p] as usize;
            let base = y * ls;
            let plane = dstpic.plane_mut(p);
            for x in 0..pw {
                plane[base + x] = (x as i32 * 3)
                    .wrapping_add(y as i32 * 7)
                    .wrapping_add(p as i32 * 13)
                    .wrapping_add(parity.wrapping_mul(29))
                    .wrapping_add(tff.wrapping_mul(41)) as u8;
            }
        }
    }
    FILTER_RET.with(|r| r.get())
}

thread_local! {
    static FILTER_RET: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

// ---------------------------------------------------------------------------
// transcript dumps
// ---------------------------------------------------------------------------

fn dump_frame(f: &AVFrame) -> String {
    let mut s = format!(
        "pts={} dur={} flags={} rp={} fmt={} w={} h={} ls=[{},{},{},{}]",
        f.pts,
        f.duration,
        f.flags,
        f.repeat_pict,
        f.format,
        f.width,
        f.height,
        f.linesize[0],
        f.linesize[1],
        f.linesize[2],
        f.linesize[3]
    );
    if let Some(desc) = av_pix_fmt_desc_get(f.format) {
        for p in 0..desc.nb_components.max(0) as usize {
            let (pw, ph) = plane_dims(desc, f.width, f.height, p);
            let mut h: u64 = 1469598103934665603;
            for y in 0..ph {
                let ls = f.linesize[p] as usize;
                let base = y * ls;
                let plane = f.plane(p);
                if base + pw <= plane.len() {
                    h = fnv1a_update(h, &plane[base..base + pw]);
                }
            }
            s.push_str(&format!(" p{p}={h:016x}"));
        }
    }
    s
}

fn dump_opt_frame(tag: &str, f: Option<&AVFrame>) -> String {
    match f {
        None => format!("{tag}=null\n"),
        Some(f) => format!("{tag} {}\n", dump_frame(f)),
    }
}

fn dump_state(tag: &str, y: &YADIFContext) -> String {
    let mut s = format!(
        "{tag} state mode={} parity={} deint={} pending={} eof={} field={} mult={} cc_tb={}/{}\n",
        y.mode,
        y.parity,
        y.deint,
        y.frame_pending,
        y.eof,
        y.current_field,
        y.pts_multiplier,
        y.cc_fifo.framerate.num,
        y.cc_fifo.framerate.den
    );
    s.push_str(&dump_opt_frame("  prev", y.prev.as_ref()));
    s.push_str(&dump_opt_frame("  cur", y.cur.as_ref()));
    s.push_str(&dump_opt_frame("  next", y.next.as_ref()));
    s
}

fn dump_links(tag: &str, in_link: &FilterLinkRef, out_link: &FilterLinkRef) -> String {
    let (itb, iw, ih, ifr) = {
        let l = in_link.borrow();
        (l.time_base, l.w, l.h, l.frame_rate)
    };
    let (otb, ow, oh, ofr) = {
        let l = out_link.borrow();
        (l.time_base, l.w, l.h, l.frame_rate)
    };
    format!(
        "{tag} in_tb={}/{} out_tb={}/{} in_w={} out_w={} in_h={} out_h={} in_fr={}/{} out_fr={}/{}\n",
        itb.num, itb.den, otb.num, otb.den, iw, ow, ih, oh, ifr.num, ifr.den, ofr.num, ofr.den
    )
}

/// C `print_option_g`: integral values as integers (all yadif min/max).
fn print_option_g(v: f64) -> String {
    if v == (v as i64) as f64 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn dump_options() {
    transcribe("=== options ===\n");
    for (i, o) in ff_yadif_options().iter().enumerate() {
        let field = if o.offset == core::mem::offset_of!(YADIFContext, mode) {
            0
        } else if o.offset == core::mem::offset_of!(YADIFContext, parity) {
            1
        } else if o.offset == core::mem::offset_of!(YADIFContext, deint) {
            2
        } else {
            -1
        };
        let (type_, def) = match (o.type_, &o.default_val) {
            (AVOptionType::INT, OptDefaultValue::Int(v)) => (2, *v),
            (AVOptionType::CONST, OptDefaultValue::Int(v)) => (11, *v),
            _ => panic!("unexpected yadif option"),
        };
        transcribe(&format!(
            "opt[{i}] name={} help={} field={field} type={type_} def={def} min={} max={} flags={} unit={}\n",
            o.name,
            o.help,
            print_option_g(o.min),
            print_option_g(o.max),
            o.flags,
            o.unit.as_deref().unwrap_or("(null)")
        ));
    }
}

// ---------------------------------------------------------------------------
// harness setup
// ---------------------------------------------------------------------------

fn setup(
    fmt: i32,
    w: i32,
    h: i32,
    tb: AVRational,
    fr: AVRational,
    mode: i32,
    parity: i32,
    deint: i32,
    is_disabled: i32,
    pts_multiplier: i32,
) -> (
    FilterContextRef,
    FilterLinkRef,
    FilterLinkRef,
    Rc<RefCell<YADIFContext>>,
) {
    let ctx = Rc::new(RefCell::new(AVFilterContext::default()));
    let yadif = Rc::new(RefCell::new(YADIFContext {
        mode,
        parity,
        deint,
        pts_multiplier,
        current_field: YADIF_FIELD_NORMAL,
        csp: av_pix_fmt_desc_get(fmt),
        filter: Some(stub_filter),
        ..Default::default()
    }));
    ctx.borrow_mut().priv_ = Some(Box::new(yadif.clone()));
    ctx.borrow_mut().nb_inputs = 1;
    ctx.borrow_mut().nb_outputs = 1;
    ctx.borrow_mut().is_disabled = is_disabled;

    let in_link = Rc::new(RefCell::new(AVFilterLink::default()));
    let out_link = Rc::new(RefCell::new(AVFilterLink::default()));
    {
        let mut l = in_link.borrow_mut();
        l.src = Some(Rc::downgrade(&ctx));
        l.dst = Some(Rc::downgrade(&ctx));
        l.dstpad = 0;
        l.type_ = AVMEDIA_TYPE_VIDEO;
        l.format = fmt;
        l.w = w;
        l.h = h;
        l.time_base = tb;
        l.frame_rate = fr;
        l.cfg_format = fmt;
        l.cfg_w = w;
        l.cfg_h = h;
    }
    {
        let mut l = out_link.borrow_mut();
        l.src = Some(Rc::downgrade(&ctx));
        l.dst = Some(Rc::downgrade(&ctx));
        l.srcpad = 0;
        l.type_ = AVMEDIA_TYPE_VIDEO;
        l.format = fmt;
        l.w = w;
        l.h = h;
        l.time_base = tb;
        l.frame_rate = fr;
        l.cfg_format = fmt;
        l.cfg_w = w;
        l.cfg_h = h;
    }
    ctx.borrow_mut().inputs = vec![Some(in_link.clone())];
    ctx.borrow_mut().outputs = vec![Some(out_link.clone())];
    (ctx, in_link, out_link, yadif)
}

/// Drain the frames queued by the crate's `ff_filter_frame`.
fn drain_out(out_link: &FilterLinkRef) -> Vec<AVFrame> {
    let mut out = Vec::new();
    loop {
        let f = {
            let mut l = out_link.borrow_mut();
            ff_framequeue_take(&mut l.fifo)
        };
        match f {
            Some(f) => out.push(f),
            None => break,
        }
    }
    out
}

// ---------------------------------------------------------------------------
// scenario runner
// ---------------------------------------------------------------------------

fn run_scenario(sc: &Scenario) {
    transcribe(&format!("=== {} ===\n", sc.name));
    FILTER_RET.with(|r| r.set(sc.filter_ret));
    let (ctx, in_link, out_link, yadif) = setup(
        sc.fmt,
        sc.w,
        sc.h,
        sc.tb,
        sc.fr,
        sc.mode,
        sc.parity,
        sc.deint,
        sc.is_disabled,
        sc.pts_multiplier,
    );
    OUT_LINK.with(|l| *l.borrow_mut() = Some(out_link.clone()));
    {
        let y = yadif.borrow();
        transcribe(&dump_state("init", &y));
    }

    let ret = ff_yadif_config_output_common(&out_link);
    transcribe(&format!("config ret={ret}\n"));
    transcribe(&dump_links("config", &in_link, &out_link));
    {
        let y = yadif.borrow();
        transcribe(&dump_state("config", &y));
    }

    for (i, s) in sc.frames.iter().enumerate() {
        let frame = make_frame(
            sc.fmt, sc.w, sc.h, s.pts, s.flags, s.repeat_pict, s.align, s.seed,
        );
        let mut frame_opt = Some(frame);
        let ret = ff_yadif_filter_frame(&in_link, &mut frame_opt);
        for f in drain_out(&out_link) {
            transcribe(&format!("OUT {}\n", dump_frame(&f)));
        }
        transcribe(&format!("feed[{i}] ret={ret}\n"));
        let y = yadif.borrow();
        transcribe(&dump_state("feed", &y));
    }

    if sc.drain {
        // The crate's real ff_request_frame() reports EOF through the link
        // status (the C harness's stub returns AVERROR_EOF directly).
        in_link.borrow_mut().status_in = AVERROR_EOF;
        in_link.borrow_mut().status_in_pts = AV_NOPTS_VALUE;
        for i in 0..8 {
            let ret = ff_yadif_request_frame(&in_link);
            for f in drain_out(&out_link) {
                transcribe(&format!("OUT {}\n", dump_frame(&f)));
            }
            transcribe(&format!("req[{i}] ret={ret}\n"));
            let y = yadif.borrow();
            transcribe(&dump_state("req", &y));
            if ret == AVERROR_EOF {
                break;
            }
        }
    }

    ff_yadif_uninit(&ctx);
    {
        let y = yadif.borrow();
        transcribe(&dump_state("uninit", &y));
    }
}

fn run_config_matrix() {
    let tbs = [
        AVRational::new(1, 25),
        AVRational::new(1, 30),
        AVRational::new(1001, 30000),
        AVRational::new(1, 60),
        AVRational::new(1, 2000000000),
        AVRational::new(0, 0),
        AVRational::new(-1, 30),
    ];
    transcribe("=== config_matrix ===\n");
    for tb in tbs {
        for mode in 0..4 {
            let (ctx, in_link, out_link, yadif) = setup(
                AV_PIX_FMT_YUV420P,
                8,
                4,
                tb,
                AVRational::new(25, 1),
                mode,
                YADIF_PARITY_AUTO,
                YADIF_DEINT_ALL,
                0,
                1,
            );
            let ret = ff_yadif_config_output_common(&out_link);
            transcribe(&format!(
                "cfg tb={}/{} mode={mode} ret={ret}\n",
                tb.num, tb.den
            ));
            transcribe(&dump_links("cfg", &in_link, &out_link));
            {
                let y = yadif.borrow();
                transcribe(&dump_state("cfg", &y));
            }
            ff_yadif_uninit(&ctx);
        }
    }
    for wh in 0..2 {
        let (ctx, in_link, out_link, _yadif) = setup(
            AV_PIX_FMT_YUV420P,
            if wh != 0 { 8 } else { 2 },
            if wh != 0 { 2 } else { 4 },
            AVRational::new(1, 25),
            AVRational::new(25, 1),
            0,
            YADIF_PARITY_AUTO,
            YADIF_DEINT_ALL,
            0,
            1,
        );
        let ret = ff_yadif_config_output_common(&out_link);
        transcribe(&format!("cfg_bad wh={wh} ret={ret}\n"));
        transcribe(&dump_links("cfg_bad", &in_link, &out_link));
        ff_yadif_uninit(&ctx);
    }
}

// ---------------------------------------------------------------------------
// scenarios (mirror the C harness)
// ---------------------------------------------------------------------------

static SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "mode0_basic",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "mode1_fields",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 1,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "mode2_nospatial",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 2,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "mode3_nospatial",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 3,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "parity_tff",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_TFF,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[
            fs(0, frame_flag::INTERLACED, 0, 32, 1),
            fs(1, frame_flag::INTERLACED, 0, 32, 2),
            fs(2, frame_flag::INTERLACED, 0, 32, 3),
        ],
        drain: true,
    },
    Scenario {
        name: "parity_bff",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_BFF,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[
            fs(0, frame_flag::INTERLACED, 0, 32, 1),
            fs(1, frame_flag::INTERLACED, 0, 32, 2),
            fs(2, frame_flag::INTERLACED, 0, 32, 3),
        ],
        drain: true,
    },
    Scenario {
        name: "parity_auto_tff",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[
            fs(0, frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST, 0, 32, 1),
            fs(1, frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST, 0, 32, 2),
            fs(2, frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST, 0, 32, 3),
        ],
        drain: true,
    },
    Scenario {
        name: "parity_auto_notop",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[
            fs(0, frame_flag::INTERLACED, 0, 32, 1),
            fs(1, frame_flag::INTERLACED, 0, 32, 2),
            fs(2, frame_flag::INTERLACED, 0, 32, 3),
        ],
        drain: true,
    },
    Scenario {
        name: "deint_passthrough",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_INTERLACED,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "deint_repeat_pict",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_INTERLACED,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[
            fs(0, frame_flag::INTERLACED, 0, 32, 1),
            fs(1, 0, 1, 32, 2),
            fs(2, frame_flag::INTERLACED, 0, 32, 3),
        ],
        drain: true,
    },
    Scenario {
        name: "disabled",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 1,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "mult2_mode0",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 2,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "mult1_mode1",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 1,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "nopts",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[
            fs(AV_NOPTS_VALUE, 0, 0, 32, 1),
            fs(AV_NOPTS_VALUE, 0, 0, 32, 2),
            fs(AV_NOPTS_VALUE, 0, 0, 32, 3),
        ],
        drain: true,
    },
    Scenario {
        name: "stride",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 64, 2), fs(2, 0, 0, 64, 3)],
        drain: true,
    },
    Scenario {
        name: "single_frame",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1)],
        drain: false,
    },
    Scenario {
        name: "gray",
        fmt: AV_PIX_FMT_GRAY8,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "yuv444p",
        fmt: AV_PIX_FMT_YUV444P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: 0,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
    Scenario {
        name: "filter_error",
        fmt: AV_PIX_FMT_YUV420P,
        w: 8,
        h: 4,
        tb: AVRational::new(1, 25),
        fr: AVRational::new(25, 1),
        mode: 0,
        parity: YADIF_PARITY_AUTO,
        deint: YADIF_DEINT_ALL,
        is_disabled: 0,
        pts_multiplier: 1,
        filter_ret: -5,
        frames: &[fs(0, 0, 0, 32, 1), fs(1, 0, 0, 32, 2), fs(2, 0, 0, 32, 3)],
        drain: true,
    },
];

// ---------------------------------------------------------------------------
// test
// ---------------------------------------------------------------------------

/// Installs the transcript log callback for the duration of the test and
/// restores the default callback on drop.
struct LogGuard;

impl LogGuard {
    fn new() -> Self {
        av_log_set_callback(Some(log_callback as AVLogCallback));
        Self
    }
}

impl Drop for LogGuard {
    fn drop(&mut self) {
        av_log_set_callback(Some(av_log_default_callback));
    }
}

#[test]
fn oracle_yadif_common() {
    {
        let mut buf = TRANSCRIPT_BUF
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        buf.clear();
    }
    // The C harness installs a custom av_log callback that appends every
    // message to the transcript; mirror it (the crate's av_vlog dispatches
    // unconditionally, so no level filter is needed).
    let _guard = LogGuard::new();
    dump_options();
    run_config_matrix();
    for sc in SCENARIOS {
        run_scenario(sc);
    }
    let got = TRANSCRIPT_BUF
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    if got != TRANSCRIPT {
        let mut diff = String::new();
        for (i, (a, b)) in got.lines().zip(TRANSCRIPT.lines()).enumerate() {
            if a != b {
                diff.push_str(&format!(
                    "first difference at line {}:\n  got:      {a}\n  expected: {b}\n",
                    i + 1
                ));
                break;
            }
        }
        if diff.is_empty() {
            diff.push_str(&format!(
                "length mismatch: got {} lines, expected {} lines\n",
                got.lines().count(),
                TRANSCRIPT.lines().count()
            ));
        }
        panic!("yadif_common oracle mismatch\n{diff}");
    }
}
