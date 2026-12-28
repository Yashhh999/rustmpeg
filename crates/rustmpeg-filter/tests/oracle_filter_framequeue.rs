//! Oracle differential for `libavfilter/framequeue.c` (FFmpeg release/9.1).
//!
//! The expected transcript below is the exact stdout of a C harness that
//! compiles the verbatim release/9.1 `libavfilter/framequeue.c` with
//! `gcc -O2 -fwrapv` (the build tree's headers, `-DHAVE_AV_CONFIG_H`) and
//! links it against the static `libavutil.a` of the release/9.1 build at
//! `/home/vscode/ffmpeg9` (git 08fe207, `--disable-asm --enable-static`,
//! `ASSERT_LEVEL` undefined so `av_assert1`/`check_consistency` are
//! compiled out, `CONFIG_MEMORY_POISONING 0`).  Every line is therefore
//! upstream behavior, not a Rust re-derivation:
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavutil -DHAVE_AV_CONFIG_H ... \
//!     harness.c $FF9/libavfilter/framequeue.c $FF9/libavutil/libavutil.a \
//!     -lm -lpthread -latomic -lz
//! ./harness > transcript.txt
//! ```
//!
//! The harness drives `ff_framequeue_global_init` / `_init` / `_free` /
//! `_add` / `_take` / `_peek` / `_queued_frames` / `_queued_samples` /
//! `_update_peeked` / `_skip_samples` over deterministic scenarios:
//! global init, basic lifecycle, ring growth 1→8→16→32→64 with the
//! `tail != 0` memmove path and a full peek-order dump across the wrap,
//! the shared `FFFrameQueueGlobal` budget (`max_queued` = 3 and 0, two
//! queues sharing one global, `AVERROR(ENOMEM)`), a 30-cell `skip_samples`
//! matrix (every sample format packed/planar, 0/1/2/8/10 channels,
//! NOPTS, sample_rate 0, time bases 0/1, 1/0, 0/0, 30000/1001, round-half,
//! negative/INT64_MAX pts, skip 0/ns-1/ns/ns+5), skip interleavings,
//! free/double-free/re-init semantics, video (nb_samples = 0) frames,
//! negative nb_samples, and the huge-channel `size_t` wrapping case.
//! Every printed value is address-independent (per-plane offsets relative
//! to each plane's own base; `uintptr_t` subtraction for the wrapping
//! case).  The Rust port is replayed scenario-by-scenario and the full
//! transcript must match byte-for-byte.
//!
//! `AVERROR(ENOMEM)` is `-12` (POSIX errno negated, see
//! `rustmpeg_util::error::averror`).

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

use rustmpeg_filter::framequeue::{
    ff_framequeue_add, ff_framequeue_free, ff_framequeue_global_init, ff_framequeue_init,
    ff_framequeue_peek, ff_framequeue_peek_mut, ff_framequeue_queued_frames,
    ff_framequeue_queued_samples, ff_framequeue_skip_samples, ff_framequeue_take,
    ff_framequeue_update_peeked, FFFrameQueue, FFFrameQueueGlobal, FrameQueueGlobalRef,
};
use rustmpeg_util::error::AV_NOPTS_VALUE;
use rustmpeg_util::frame::{
    AVBuffer, AVFrame, AV_NUM_DATA_POINTERS, AV_CHANNEL_ORDER_UNSPEC,
};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP,
    AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_S16,
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_U8,
    AV_SAMPLE_FMT_U8P,
};

/// `MAX_PLANES` of the C harness's `FrameInfo`.
const MAX_PLANES: usize = 64;

/// Exact stdout of the C harness (`harness.c` + verbatim `framequeue.c`,
/// linked against release/9.1 libavutil).
const FRAMEQUEUE_EXPECTED: &str = include_str!("fixtures/oracle_filter_framequeue.txt");

// ---------------------------------------------------------------------------
// Transcript helpers (mirror the C harness's dump_* functions).
// ---------------------------------------------------------------------------

fn dump_gq(tag: &str, g: &FFFrameQueueGlobal, out: &mut String) {
    let _ = writeln!(out, "{tag} max={} q={}", g.max_queued, g.queued);
}

fn dump_q(tag: &str, fq: &FFFrameQueue, out: &mut String) {
    // C: fq->global ? (int64_t)fq->global->queued : -1
    let gq = match &fq.global {
        Some(g) => g.borrow().queued as i64,
        None => -1,
    };
    let _ = writeln!(
        out,
        "{tag} alloc={} tail={} q={} gq={gq} tfh={} tft={} tsh={} tst={} sk={}",
        fq.allocated,
        fq.tail,
        fq.queued,
        fq.total_frames_head,
        fq.total_frames_tail,
        fq.total_samples_head,
        fq.total_samples_tail,
        fq.samples_skipped,
    );
}

fn dump_f(tag: &str, f: &AVFrame, out: &mut String) {
    let _ = write!(
        out,
        "{tag} ns={} fmt={} pts={} sr={} ch={} ls0={}",
        f.nb_samples,
        f.format,
        f.pts,
        f.sample_rate,
        f.ch_layout.nb_channels,
        f.linesize[0],
    );
    // C prints data[i] - plane[i] for i < nplanes (else "dN=-"); the Rust
    // AVFrame model stores the per-plane offset directly in data_offset[i],
    // and a plane exists iff buf[i] is Some.
    for i in 0..AV_NUM_DATA_POINTERS {
        if f.buf[i].is_some() {
            let _ = write!(out, " d{i}={}", f.data_offset[i] as i64);
        } else {
            let _ = write!(out, " d{i}=-");
        }
    }
    for j in 0..f.extended_buf.len() {
        let off = f.extended_data_offset.get(j).copied().unwrap_or(0);
        let _ = write!(out, " e{}={}", j + AV_NUM_DATA_POINTERS, off as i64);
    }
    out.push('\n');
}

/// `make_frame`: every plane is its own buffer (offset 0), matching the C
/// harness's per-plane `av_malloc` layout.  `stride` becomes linesize[0].
fn make_frame(
    format: i32,
    channels: i32,
    nb_samples: i32,
    pts: i64,
    sample_rate: i32,
    stride: i32,
) -> AVFrame {
    let planar = av_sample_fmt_is_planar(format);
    let planes = if planar { channels } else { 1 };
    let planes = usize::try_from(planes.max(0)).expect("planes >= 0");
    assert!(planes <= MAX_PLANES, "make_frame: too many planes");
    let plane_size = usize::try_from(stride).expect("stride >= 0") + 64;

    let mut f = AVFrame::new();
    f.format = format;
    f.ch_layout.nb_channels = channels;
    f.ch_layout.order = AV_CHANNEL_ORDER_UNSPEC;
    f.nb_samples = nb_samples;
    f.pts = pts;
    f.sample_rate = sample_rate;
    f.linesize[0] = stride;
    if planes <= AV_NUM_DATA_POINTERS {
        for i in 0..planes {
            f.buf[i] = Some(AVBuffer::new(plane_size));
            f.data_offset[i] = 0;
        }
    } else {
        for i in 0..AV_NUM_DATA_POINTERS {
            f.buf[i] = Some(AVBuffer::new(plane_size));
            f.data_offset[i] = 0;
        }
        for _ in 0..planes - AV_NUM_DATA_POINTERS {
            f.extended_buf.push(AVBuffer::new(plane_size));
            f.extended_data_offset.push(0);
        }
    }
    f
}

fn new_global() -> FrameQueueGlobalRef {
    let mut g = FFFrameQueueGlobal::default();
    ff_framequeue_global_init(&mut g);
    Rc::new(RefCell::new(g))
}

// ---------------------------------------------------------------------------
// Scenarios (1:1 with the C harness).
// ---------------------------------------------------------------------------

fn sc_global_init(out: &mut String) {
    out.push_str("== global_init ==\n");
    let mut g = FFFrameQueueGlobal::default();
    dump_gq("gzero", &g, out);
    ff_framequeue_global_init(&mut g);
    dump_gq("ginit", &g, out);
    // re-init is idempotent
    ff_framequeue_global_init(&mut g);
    dump_gq("ginit2", &g, out);
}

fn sc_basic(g: &FrameQueueGlobalRef, out: &mut String) {
    let mut fq = FFFrameQueue::default();
    out.push_str("== basic ==\n");
    dump_q("bzero", &fq, out);
    ff_framequeue_init(&mut fq, g.clone());
    dump_q("binit", &fq, out);

    for i in 0..3i32 {
        let f = make_frame(
            AV_SAMPLE_FMT_S16P,
            2,
            100 * (i + 1),
            1000 + i as i64,
            48000,
            200 * (i + 1),
        );
        let ret = ff_framequeue_add(&mut fq, f);
        let _ = writeln!(out, "badd{i} ret={ret}");
        dump_q("bq", &fq, out);
        let p0 = ff_framequeue_peek(&fq, 0).expect("peek 0");
        dump_f("bpeek0", p0, out);
        let pi = ff_framequeue_peek(&fq, i as usize).expect("peek i");
        dump_f(&format!("bpeek{i}"), pi, out);
        let _ = writeln!(
            out,
            "bqf={} bqs={}",
            ff_framequeue_queued_frames(&fq),
            ff_framequeue_queued_samples(&fq),
        );
    }

    // update_peeked is an empty marker: state must not move
    ff_framequeue_update_peeked(&mut fq, 0);
    ff_framequeue_update_peeked(&mut fq, 2);
    dump_q("bupd", &fq, out);

    for _ in 0..3 {
        let t = ff_framequeue_take(&mut fq).expect("take");
        dump_f("btake", &t, out);
        dump_q("bq", &fq, out);
    }
    let _ = writeln!(
        out,
        "bempty qf={} qs={}",
        ff_framequeue_queued_frames(&fq),
        ff_framequeue_queued_samples(&fq),
    );
    ff_framequeue_free(&mut fq);
    dump_q("bfree", &fq, out);
}

fn sc_ring(g: &FrameQueueGlobalRef, out: &mut String) {
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    out.push_str("== ring ==\n");

    // 20 adds: growth 1 -> 8 (2nd add), 8 -> 16 (9th), 16 -> 32 (17th)
    for i in 0..20i32 {
        let f = make_frame(
            AV_SAMPLE_FMT_S16P,
            2,
            i + 1,
            1000 + i as i64,
            48000,
            64,
        );
        let ret = ff_framequeue_add(&mut fq, f);
        let _ = writeln!(out, "radd{i} ret={ret}");
        dump_q("rq", &fq, out);
    }

    // 5 takes: tail = 5, q = 15, allocated = 32
    for _ in 0..5 {
        let t = ff_framequeue_take(&mut fq).expect("take");
        dump_f("rtake", &t, out);
        dump_q("rq", &fq, out);
    }

    // 20 more adds: growth 32 -> 64 with tail != 0 (memmove path)
    for i in 0..20i32 {
        let f = make_frame(
            AV_SAMPLE_FMT_S16P,
            2,
            100 + i,
            2000 + i as i64,
            48000,
            64,
        );
        let ret = ff_framequeue_add(&mut fq, f);
        let _ = writeln!(out, "radd2_{i} ret={ret}");
        dump_q("rq", &fq, out);
    }

    // peek everything: verifies ring order across the wrap
    let n = ff_framequeue_queued_frames(&fq);
    for i in 0..n {
        let f = ff_framequeue_peek(&fq, i).expect("peek");
        dump_f(&format!("rpk{i}"), f, out);
    }
    let _ = writeln!(
        out,
        "rqf={n} rqs={}",
        ff_framequeue_queued_samples(&fq),
    );
    ff_framequeue_free(&mut fq);
    dump_q("rfree", &fq, out);
}

fn sc_cap(out: &mut String) {
    out.push_str("== cap ==\n");
    let mut g2 = FFFrameQueueGlobal::default();
    ff_framequeue_global_init(&mut g2);
    g2.max_queued = 3;
    dump_gq("capg", &g2, out);
    let g2 = Rc::new(RefCell::new(g2));

    let mut q1 = FFFrameQueue::default();
    let mut q2 = FFFrameQueue::default();
    ff_framequeue_init(&mut q1, g2.clone());
    ff_framequeue_init(&mut q2, g2.clone());

    for i in 0..2 {
        let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 100 + i, 48000, 20);
        let ret = ff_framequeue_add(&mut q1, f);
        let _ = writeln!(out, "capq1add{i} ret={ret}");
        dump_q("capq1", &q1, out);
        dump_gq("capg", &g2.borrow(), out);
    }
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 200, 48000, 20);
    let ret = ff_framequeue_add(&mut q2, f);
    let _ = writeln!(out, "capq2add0 ret={ret}");
    dump_q("capq2", &q2, out);
    dump_gq("capg", &g2.borrow(), out);

    // global limit reached: add fails, queue unchanged.  C keeps ownership
    // of the frame and frees it; the Rust signature consumes+drops it.
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 300, 48000, 20);
    let ret = ff_framequeue_add(&mut q1, f);
    let _ = writeln!(out, "capq1full ret={ret}");
    dump_q("capq1", &q1, out);
    dump_gq("capg", &g2.borrow(), out);

    // taking from q2 frees global budget for q1
    let t = ff_framequeue_take(&mut q2).expect("take");
    dump_f("captake", &t, out);
    drop(t);
    dump_q("capq2", &q2, out);
    dump_gq("capg", &g2.borrow(), out);

    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 300, 48000, 20);
    let ret = ff_framequeue_add(&mut q1, f);
    let _ = writeln!(out, "capq1retry ret={ret}");
    dump_q("capq1", &q1, out);
    dump_gq("capg", &g2.borrow(), out);

    ff_framequeue_free(&mut q1);
    ff_framequeue_free(&mut q2);
    dump_gq("capg_end", &g2.borrow(), out);

    // max_queued = 0: every add fails
    let mut g3 = FFFrameQueueGlobal::default();
    ff_framequeue_global_init(&mut g3);
    g3.max_queued = 0;
    let g3 = Rc::new(RefCell::new(g3));
    let mut q3 = FFFrameQueue::default();
    ff_framequeue_init(&mut q3, g3.clone());
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 400, 48000, 20);
    let ret = ff_framequeue_add(&mut q3, f);
    let _ = writeln!(out, "capzero ret={ret}");
    dump_q("capq3", &q3, out);
    dump_gq("capg3", &g3.borrow(), out);
    ff_framequeue_free(&mut q3);
}

/// One `skip_samples` matrix cell (`skip_case` in the C harness).
#[allow(clippy::too_many_arguments)]
fn skip_case(
    tag: &str,
    format: i32,
    channels: i32,
    nb_samples: i32,
    pts: i64,
    sample_rate: i32,
    tb_num: i32,
    tb_den: i32,
    nskip: usize,
    g: &FrameQueueGlobalRef,
    out: &mut String,
) {
    let bps = av_get_bytes_per_sample(format);
    let planar = av_sample_fmt_is_planar(format);
    let stride = if planar {
        nb_samples * bps
    } else {
        nb_samples * bps * channels
    };
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    let f = make_frame(format, channels, nb_samples, pts, sample_rate, stride);
    let ret = ff_framequeue_add(&mut fq, f);
    let _ = writeln!(out, "{tag} add={ret}");
    dump_q("skq", &fq, out);
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    dump_f("skf", p, out);
    ff_framequeue_skip_samples(&mut fq, nskip, AVRational::new(tb_num, tb_den));
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    dump_f("skf", p, out);
    dump_q("skq", &fq, out);
    let _ = writeln!(
        out,
        "{tag} qs={}",
        ff_framequeue_queued_samples(&fq),
    );
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("skt", &t, out);
    dump_q("skq", &fq, out);
    ff_framequeue_free(&mut fq);
}

fn sc_skip_matrix(g: &FrameQueueGlobalRef, out: &mut String) {
    out.push_str("== skip_matrix ==\n");
    skip_case("s16p2", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 48000, 100, g, out);
    skip_case(
        "s16p2tb1k",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        1000,
        48000,
        1,
        1000,
        100,
        g,
        out,
    );
    skip_case("s16pk2", AV_SAMPLE_FMT_S16, 2, 1000, 1000, 48000, 1, 48000, 100, g, out);
    skip_case("s16pk1", AV_SAMPLE_FMT_S16, 1, 1000, 1000, 48000, 1, 48000, 100, g, out);
    skip_case("u8p1", AV_SAMPLE_FMT_U8P, 1, 1000, 1000, 8000, 1, 8000, 100, g, out);
    skip_case("u8pk1", AV_SAMPLE_FMT_U8, 1, 1000, 1000, 8000, 1, 8000, 100, g, out);
    skip_case(
        "fltp6",
        AV_SAMPLE_FMT_FLTP,
        6,
        1000,
        1000,
        44100,
        1,
        1000,
        333,
        g,
        out,
    );
    skip_case(
        "fltpk6",
        AV_SAMPLE_FMT_FLT,
        6,
        1000,
        1000,
        44100,
        1,
        1000,
        333,
        g,
        out,
    );
    skip_case(
        "dblp2",
        AV_SAMPLE_FMT_DBLP,
        2,
        1000,
        1000,
        96000,
        1,
        96000,
        1,
        g,
        out,
    );
    skip_case(
        "dblpk2",
        AV_SAMPLE_FMT_DBL,
        2,
        1000,
        1000,
        96000,
        1,
        96000,
        1,
        g,
        out,
    );
    skip_case(
        "s64p2",
        AV_SAMPLE_FMT_S64P,
        2,
        1000,
        1000,
        192000,
        1,
        192000,
        1,
        g,
        out,
    );
    skip_case(
        "s64pk2",
        AV_SAMPLE_FMT_S64,
        2,
        1000,
        1000,
        192000,
        1,
        192000,
        1,
        g,
        out,
    );
    skip_case("s16p8", AV_SAMPLE_FMT_S16P, 8, 1000, 1000, 48000, 1, 48000, 100, g, out);
    skip_case(
        "s16p10",
        AV_SAMPLE_FMT_S16P,
        10,
        1000,
        1000,
        48000,
        1,
        48000,
        100,
        g,
        out,
    );
    skip_case(
        "fltp10",
        AV_SAMPLE_FMT_FLTP,
        10,
        1000,
        1000,
        48000,
        1,
        48000,
        100,
        g,
        out,
    );
    skip_case(
        "nopts",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        AV_NOPTS_VALUE,
        48000,
        1,
        48000,
        100,
        g,
        out,
    );
    skip_case("sr0", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 0, 1, 48000, 100, g, out);
    skip_case("tb01", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 0, 1, 100, g, out);
    skip_case("tb10", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 0, 100, g, out);
    skip_case("tb00", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 0, 0, 100, g, out);
    skip_case(
        "roundhalf",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        1000,
        2,
        1,
        1,
        1,
        g,
        out,
    );
    skip_case(
        "tbFilm",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        1000,
        48000,
        30000,
        1001,
        100,
        g,
        out,
    );
    skip_case(
        "negpts",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        -1000,
        48000,
        1,
        48000,
        100,
        g,
        out,
    );
    skip_case("skip0", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 48000, 0, g, out);
    skip_case(
        "skip999",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        1000,
        48000,
        1,
        48000,
        999,
        g,
        out,
    );
    skip_case(
        "skipall",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        1000,
        48000,
        1,
        48000,
        1000,
        g,
        out,
    );
    skip_case(
        "skipover",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        1000,
        48000,
        1,
        48000,
        1005,
        g,
        out,
    );
    skip_case("ch0", AV_SAMPLE_FMT_S16P, 0, 1000, 1000, 48000, 1, 48000, 100, g, out);
    skip_case(
        "fmtnone",
        AV_SAMPLE_FMT_NONE,
        2,
        1000,
        1000,
        48000,
        1,
        48000,
        100,
        g,
        out,
    );
    skip_case(
        "ptsmax",
        AV_SAMPLE_FMT_S16P,
        2,
        1000,
        i64::MAX,
        48000,
        1,
        48000,
        100,
        g,
        out,
    );
}

fn sc_skip_life(g: &FrameQueueGlobalRef, out: &mut String) {
    out.push_str("== skip_life ==\n");

    // double skip on the same head frame
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    let a = make_frame(AV_SAMPLE_FMT_S16P, 2, 1000, 5000, 48000, 2000);
    ff_framequeue_add(&mut fq, a);
    ff_framequeue_skip_samples(&mut fq, 100, AVRational::new(1, 48000));
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    dump_f("sl1", p, out);
    dump_q("slq", &fq, out);
    ff_framequeue_skip_samples(&mut fq, 200, AVRational::new(1, 48000));
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    dump_f("sl1", p, out);
    dump_q("slq", &fq, out);
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("slt", &t, out);
    ff_framequeue_free(&mut fq);

    // skip the head after some takes: head is now B
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    let a = make_frame(AV_SAMPLE_FMT_S16P, 2, 100, 1000, 48000, 200);
    let b = make_frame(AV_SAMPLE_FMT_S16P, 2, 200, 2000, 48000, 400);
    let c = make_frame(AV_SAMPLE_FMT_S16P, 2, 300, 3000, 48000, 600);
    ff_framequeue_add(&mut fq, a);
    ff_framequeue_add(&mut fq, b);
    ff_framequeue_add(&mut fq, c);
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("sl2takeA", &t, out);
    drop(t);
    ff_framequeue_skip_samples(&mut fq, 50, AVRational::new(1, 48000));
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    dump_f("sl2", p, out);
    dump_q("slq", &fq, out);
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("sl2takeB", &t, out);
    drop(t);
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("sl2takeC", &t, out);
    drop(t);
    dump_q("slq", &fq, out);
    ff_framequeue_free(&mut fq);

    // skip, then add, then take: both frames keep their own accounting
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    let a = make_frame(AV_SAMPLE_FMT_S16P, 2, 100, 1000, 48000, 200);
    let b = make_frame(AV_SAMPLE_FMT_S16P, 2, 200, 2000, 48000, 400);
    ff_framequeue_add(&mut fq, a);
    ff_framequeue_skip_samples(&mut fq, 10, AVRational::new(1, 48000));
    ff_framequeue_add(&mut fq, b);
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    dump_f("sl3", p, out);
    let p = ff_framequeue_peek(&fq, 1).expect("peek");
    dump_f("sl3", p, out);
    dump_q("slq", &fq, out);
    let _ = writeln!(
        out,
        "sl3 qs={}",
        ff_framequeue_queued_samples(&fq),
    );
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("sl3t", &t, out);
    drop(t);
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("sl3t", &t, out);
    drop(t);
    dump_q("slq", &fq, out);
    ff_framequeue_free(&mut fq);
}

fn sc_free(g: &FrameQueueGlobalRef, out: &mut String) {
    out.push_str("== free ==\n");
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    for i in 0..3i32 {
        let f = make_frame(
            AV_SAMPLE_FMT_S16P,
            2,
            10 * (i + 1),
            1000 + i as i64,
            48000,
            20,
        );
        ff_framequeue_add(&mut fq, f);
    }
    dump_q("fr_before", &fq, out);
    ff_framequeue_free(&mut fq);
    dump_q("fr_after", &fq, out);
    ff_framequeue_free(&mut fq); // double free is a no-op
    dump_q("fr_twice", &fq, out);

    // re-init after free works when tail == 0 (upstream keeps the counters)
    ff_framequeue_init(&mut fq, g.clone());
    dump_q("fr_reinit", &fq, out);
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 7, 7000, 48000, 14);
    ff_framequeue_add(&mut fq, f);
    dump_q("fr_q", &fq, out);
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("fr_t", &t, out);
    drop(t);
    ff_framequeue_free(&mut fq);

    // free on a zeroed (never init'd) queue
    let mut fq2 = FFFrameQueue::default();
    ff_framequeue_free(&mut fq2);
    dump_q("fr_zero", &fq2, out);
}

fn sc_video(g: &FrameQueueGlobalRef, out: &mut String) {
    out.push_str("== video ==\n");
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    for i in 0..3 {
        // nb_samples = 0 (video-like); format 0 is packed as a sample fmt
        let f = make_frame(0, 0, 0, 5000 + i, 0, 64);
        ff_framequeue_add(&mut fq, f);
        dump_q("vq", &fq, out);
    }
    let _ = writeln!(
        out,
        "vqs={}",
        ff_framequeue_queued_samples(&fq),
    );
    for _ in 0..3 {
        let t = ff_framequeue_take(&mut fq).expect("take");
        dump_f("vt", &t, out);
        dump_q("vq", &fq, out);
    }
    ff_framequeue_free(&mut fq);
}

fn sc_neg(g: &FrameQueueGlobalRef, out: &mut String) {
    out.push_str("== neg ==\n");
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, -5, 1000, 48000, 64);
    ff_framequeue_add(&mut fq, f);
    dump_q("ng", &fq, out);
    let _ = writeln!(
        out,
        "ng qs={}",
        ff_framequeue_queued_samples(&fq),
    );
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("ngt", &t, out);
    dump_q("ng", &fq, out);
    drop(t);
    ff_framequeue_free(&mut fq);
}

fn sc_wrap(g: &FrameQueueGlobalRef, out: &mut String) {
    out.push_str("== wrap ==\n");
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    // packed DBL, channels = INT32_MAX, nb_samples = INT32_MAX - 1:
    // bytes = (INT32_MAX - 2) * 8 * INT32_MAX wraps size_t; linesize[0] and
    // the plane offset wrap too.  Only plane 0 exists (packed).
    let f = make_frame(AV_SAMPLE_FMT_DBL, i32::MAX, i32::MAX - 1, 0, 48000, 8);
    ff_framequeue_add(&mut fq, f);
    dump_q("wp", &fq, out);
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    dump_f("wpf", p, out);
    ff_framequeue_skip_samples(
        &mut fq,
        usize::try_from(i32::MAX).expect("MAX") - 2,
        AVRational::new(1, 48000),
    );
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    dump_f("wpf", p, out);
    dump_q("wp", &fq, out);
    let _ = writeln!(
        out,
        "wp qs={}",
        ff_framequeue_queued_samples(&fq),
    );
    let t = ff_framequeue_take(&mut fq).expect("take");
    dump_f("wpt", &t, out);
    dump_q("wp", &fq, out);
    drop(t);
    ff_framequeue_free(&mut fq);
}

fn sc_reinit(out: &mut String) {
    out.push_str("== reinit ==\n");
    let mut g4 = FFFrameQueueGlobal::default();
    ff_framequeue_global_init(&mut g4);
    let g4 = Rc::new(RefCell::new(g4));
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g4.clone());
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 1000, 48000, 20);
    ff_framequeue_add(&mut fq, f);
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 20, 2000, 48000, 40);
    ff_framequeue_add(&mut fq, f);
    let t = ff_framequeue_take(&mut fq).expect("take");
    drop(t);
    dump_q("ri_before", &fq, out);
    // ff_framequeue_init only resets queue/allocated/global: tail, queued and
    // the total_* counters survive.  Using the queue after this is UB
    // upstream (stale tail), so only the struct state is dumped.
    ff_framequeue_init(&mut fq, g4.clone());
    dump_q("ri_after", &fq, out);
    dump_gq("ri_g", &g4.borrow(), out);
}

fn framequeue_harness() -> String {
    let mut out = String::new();
    let g_global = new_global();
    sc_global_init(&mut out);
    sc_basic(&g_global, &mut out);
    sc_ring(&g_global, &mut out);
    sc_cap(&mut out);
    sc_skip_matrix(&g_global, &mut out);
    sc_skip_life(&g_global, &mut out);
    sc_free(&g_global, &mut out);
    sc_video(&g_global, &mut out);
    sc_neg(&g_global, &mut out);
    sc_wrap(&g_global, &mut out);
    sc_reinit(&mut out);
    dump_gq("endg", &g_global.borrow(), &mut out);
    out.push_str("end\n");
    out
}

fn assert_transcript(got: &str, want: &str) {
    if got == want {
        return;
    }
    let gl: Vec<&str> = got.lines().collect();
    let wl: Vec<&str> = want.lines().collect();
    for (i, (g, w)) in gl.iter().zip(wl.iter()).enumerate() {
        if g != w {
            panic!("transcript line {i} differs:\n  got:  {g}\n  want: {w}");
        }
    }
    panic!(
        "transcript length differs: got {} lines, want {} lines",
        gl.len(),
        wl.len()
    );
}

#[test]
fn framequeue_matches_c_harness() {
    assert_transcript(&framequeue_harness(), FRAMEQUEUE_EXPECTED);
}

// ---------------------------------------------------------------------------
// Rust-only tests: internal ring invariants and the safe-Option semantics
// that replace upstream's ASSERT_LEVEL-0 UB.
// ---------------------------------------------------------------------------

/// The ring array always has `allocated` slots (a power of two), and the
/// growth relocation keeps every queued frame reachable through `peek`.
#[test]
fn ring_internals_match_the_literal_c_model() {
    let g = new_global();
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g);
    assert_eq!(fq.queue.len(), 1);
    assert_eq!(fq.allocated, 1);

    // add 40 frames, checking the ring invariant after every step
    for i in 0..40i32 {
        let f = make_frame(AV_SAMPLE_FMT_S16P, 2, i + 1, i as i64, 48000, 64);
        assert_eq!(ff_framequeue_add(&mut fq, f), 0);
        assert_eq!(fq.queue.len(), fq.allocated);
        assert!(fq.allocated.is_power_of_two());
        assert!(fq.queued <= fq.allocated);
        // logical order is preserved
        for j in 0..ff_framequeue_queued_frames(&fq) {
            assert_eq!(
                ff_framequeue_peek(&fq, j).expect("peek").nb_samples,
                (j + 1) as i32
            );
        }
    }
    assert_eq!(fq.allocated, 64);

    // take everything: the ring wraps repeatedly
    for i in 0..40 {
        let t = ff_framequeue_take(&mut fq).expect("take");
        assert_eq!(t.nb_samples, i + 1);
        assert_eq!(fq.queue.len(), fq.allocated);
    }
    assert!(ff_framequeue_take(&mut fq).is_none());
    assert_eq!(fq.tail, 40 & 63);
    assert_eq!(fq.queued, 0);
    assert_eq!(fq.total_frames_head, 40);
    assert_eq!(fq.total_frames_tail, 40);
    ff_framequeue_free(&mut fq);
}

/// take/peek on an empty queue and out-of-range peek return `None`
/// (upstream: `av_assert1` no-op + UB); skip on an empty queue is a no-op.
#[test]
fn empty_and_out_of_range_are_safe() {
    let g = new_global();
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g);
    assert!(ff_framequeue_take(&mut fq).is_none());
    assert!(ff_framequeue_peek(&fq, 0).is_none());
    assert!(ff_framequeue_peek(&fq, usize::MAX).is_none());
    assert!(ff_framequeue_peek_mut(&mut fq, 0).is_none());
    // skip on empty: no state change at all
    let before = format!("{fq:?}");
    ff_framequeue_skip_samples(&mut fq, 10, AVRational::new(1, 48000));
    assert_eq!(format!("{fq:?}"), before);
    assert_eq!(ff_framequeue_queued_samples(&fq), 0);

    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 100, 0, 48000, 200);
    ff_framequeue_add(&mut fq, f);
    assert!(ff_framequeue_peek(&fq, 1).is_none());
    assert!(ff_framequeue_peek_mut(&mut fq, 1).is_none());
    ff_framequeue_free(&mut fq);
}

/// `ff_framequeue_peek_mut` exposes the C `AVFrame *` mutation contract:
/// modify the peeked head in place, then `update_peeked` (a no-op marker).
#[test]
fn peek_mut_modifies_the_head_frame() {
    let g = new_global();
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g);
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 100, 0, 48000, 200);
    ff_framequeue_add(&mut fq, f);
    {
        let p = ff_framequeue_peek_mut(&mut fq, 0).expect("peek_mut");
        p.nb_samples = 50;
        p.pts = 123;
    }
    ff_framequeue_update_peeked(&mut fq, 0);
    let p = ff_framequeue_peek(&fq, 0).expect("peek");
    assert_eq!(p.nb_samples, 50);
    assert_eq!(p.pts, 123);
    // take returns the modified frame
    let t = ff_framequeue_take(&mut fq).expect("take");
    assert_eq!(t.nb_samples, 50);
    assert_eq!(t.pts, 123);
    ff_framequeue_free(&mut fq);
}

/// `ff_framequeue_free` with `allocated == 1` keeps the inline slot: the
/// queue stays usable for a single add, exactly like upstream.
#[test]
fn free_keeps_the_single_slot_usable() {
    let g = new_global();
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g);
    // no growth: allocated stays 1
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 0, 48000, 20);
    ff_framequeue_add(&mut fq, f);
    ff_framequeue_free(&mut fq);
    assert_eq!(fq.allocated, 1);
    assert_eq!(fq.queue.len(), 1);
    // one add still works (C: first_bucket survives)
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 0, 48000, 20);
    assert_eq!(ff_framequeue_add(&mut fq, f), 0);
    assert_eq!(ff_framequeue_queued_frames(&fq), 1);
    let t = ff_framequeue_take(&mut fq).expect("take");
    assert_eq!(t.nb_samples, 10);
    ff_framequeue_free(&mut fq);
}

/// The shared global budget: `max_queued = 0` rejects every add with
/// `AVERROR(ENOMEM)` (-12) and leaves the queue untouched.
#[test]
fn add_enomem_leaves_queue_untouched() {
    let mut g = FFFrameQueueGlobal::default();
    ff_framequeue_global_init(&mut g);
    g.max_queued = 0;
    let g = Rc::new(RefCell::new(g));
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g);
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 0, 48000, 20);
    assert_eq!(ff_framequeue_add(&mut fq, f), -12);
    assert_eq!(ff_framequeue_queued_frames(&fq), 0);
    assert_eq!(fq.total_frames_head, 0);
    assert_eq!(fq.total_samples_head, 0);
    assert_eq!(fq.queue.len(), 1);
    assert_eq!(fq.allocated, 1);
    ff_framequeue_free(&mut fq);
}

/// `ff_framequeue_init` resets only queue/allocated/global; the counters
/// and tail survive (upstream callers zero the struct first).
#[test]
fn init_keeps_counters() {
    let g = new_global();
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g.clone());
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 0, 48000, 20);
    ff_framequeue_add(&mut fq, f);
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, 20, 0, 48000, 40);
    ff_framequeue_add(&mut fq, f);
    let _ = ff_framequeue_take(&mut fq);
    assert_eq!(fq.total_frames_head, 2);
    assert_eq!(fq.total_frames_tail, 1);
    ff_framequeue_init(&mut fq, g);
    assert_eq!(fq.allocated, 1);
    assert_eq!(fq.queue.len(), 1);
    assert_eq!(fq.total_frames_head, 2);
    assert_eq!(fq.total_frames_tail, 1);
    assert_eq!(fq.queued, 1);
    assert_eq!(fq.tail, 1);
}

/// `ff_framequeue_queued_samples` is the wrapping head-tail difference.
#[test]
fn queued_samples_wrapping_difference() {
    let g = new_global();
    let mut fq = FFFrameQueue::default();
    ff_framequeue_init(&mut fq, g);
    // negative nb_samples: total_samples_head wraps to 2^64 - 5
    let f = make_frame(AV_SAMPLE_FMT_S16P, 2, -5, 0, 48000, 64);
    ff_framequeue_add(&mut fq, f);
    assert_eq!(fq.total_samples_head, u64::MAX - 4);
    assert_eq!(ff_framequeue_queued_samples(&fq), u64::MAX - 4);
    let _ = ff_framequeue_take(&mut fq);
    assert_eq!(ff_framequeue_queued_samples(&fq), 0);
    ff_framequeue_free(&mut fq);
}
