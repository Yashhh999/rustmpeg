//! Oracle differential for `ccfifo` (CEA-708 closed-caption FIFO).
//!
//! The expected transcript below was produced by a C harness that compiles
//! the verbatim FFmpeg release/9.1 `libavfilter/ccfifo.c` with
//! `gcc -O2 -fwrapv` and links it against the static `libavutil.a` of a
//! release/9.1 build (`--disable-asm --enable-static`, no ffmpeg CLI
//! involved).  Every line of the transcript is therefore upstream behavior,
//! not a Rust re-derivation:
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9/include -I. harness.c ccfifo.c \
//!     $FF9/lib/libavutil.a -lm -lpthread -latomic -lz -o harness
//! ./harness > transcript.txt
//! ```
//!
//! The harness drives `ff_ccfifo_init` / `_uninit` / `_extract` /
//! `_extractbytes` / `_inject` / `_injectbytes` / `_getoutputsize` /
//! `_ccdetected` over deterministic inputs (all lookup-table rates, every
//! cc_valid/cc_type combination, queue overflow past 128 tuples, short and
//! long `len`, AVFrame side-data append/remove, passthrough, the one-time
//! `av_log_once` warning, odd lengths and re-init) and dumps every
//! observable field, FIFO occupancy and output byte as hex/decimal.  The
//! Rust port is replayed scenario-by-scenario and the full transcript must
//! match byte-for-byte.
//!
//! `AVERROR(EINVAL)` is `-22`, `AVERROR(ENOMEM)` is `-12` (POSIX errno
//! negated, see `rustmpeg_util::error::averror`).

use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

use rustmpeg_filter::ccfifo::{
    ff_ccfifo_ccdetected, ff_ccfifo_extract, ff_ccfifo_extractbytes, ff_ccfifo_getoutputsize,
    ff_ccfifo_init, ff_ccfifo_inject, ff_ccfifo_injectbytes, ff_ccfifo_uninit, CCFifo,
};
use rustmpeg_util::frame::{
    av_frame_alloc, av_frame_new_side_data, frame_side_data, AVFrame,
};
use rustmpeg_util::fifo::av_fifo_can_read;
use rustmpeg_util::log::{
    av_log_default_callback, av_log_get_level, av_log_set_callback, av_log_set_level, AV_LOG_DEBUG,
};
use rustmpeg_util::mem::{av_max_alloc, av_max_alloc_get};
use rustmpeg_util::opt::{AVClass, OptObject};
use rustmpeg_util::rational::AVRational;

/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = -12;

/// The C harness's `cc_all8`: every cc_valid / cc_type combination.
static CC_ALL8: [u8; 24] = [
    0x00, 0x10, 0x20, // type 0 valid 0 -> 608
    0x01, 0x11, 0x21, // type 1 valid 0 -> 608
    0x02, 0x12, 0x22, // type 2 valid 0 -> drop
    0x03, 0x13, 0x23, // type 3 valid 0 -> drop
    0x04, 0x14, 0x24, // type 0 valid 1 -> 608
    0x05, 0x15, 0x25, // type 1 valid 1 -> 608
    0x06, 0x16, 0x26, // type 2 valid 1 -> 708
    0x07, 0x17, 0x27, // type 3 valid 1 -> 708
];

// `av_max_alloc` is process-global (like upstream); every test in this file
// takes the lock so OOM injection and the global log callback cannot leak
// into a concurrent test.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Log capture (the C harness's capture_log / dump_log).
// ---------------------------------------------------------------------------

static LOG_CAPTURE: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn sink_log(_avcl: Option<&OptObject>, _level: i32, _msg: &str) {}

fn capture_log(_avcl: Option<&OptObject>, _level: i32, msg: &str) {
    LOG_CAPTURE
        .lock()
        .unwrap()
        .extend_from_slice(msg.as_bytes());
}

/// A non-NULL `log_ctx` for the C harness's `&g_dummy`.
fn log_ctx() -> OptObject {
    static CLASS: OnceLock<std::sync::Arc<AVClass>> = OnceLock::new();
    let class = CLASS.get_or_init(|| std::sync::Arc::new(AVClass::new("ccfifo_test")));
    OptObject::fake(std::sync::Arc::clone(class))
}

// ---------------------------------------------------------------------------
// Transcript helpers.
// ---------------------------------------------------------------------------

fn dump_hex(out: &mut String, label: &str, buf: &[u8]) {
    let _ = write!(out, "{label}=");
    for &b in buf {
        let _ = write!(out, "{b:02x}");
    }
    out.push('\n');
}

/// `ff_ccfifo_injectbytes(ccf, buf, buf.len())` without the double borrow.
fn inject_all(ccf: &mut CCFifo, buf: &mut [u8]) -> i32 {
    let len = buf.len();
    ff_ccfifo_injectbytes(ccf, buf, len)
}

fn can608(ccf: &CCFifo) -> usize {
    av_fifo_can_read(ccf.cc_608_fifo.as_ref().expect("cc_608_fifo"))
}

fn can708(ccf: &CCFifo) -> usize {
    av_fifo_can_read(ccf.cc_708_fifo.as_ref().expect("cc_708_fifo"))
}

fn dump_frame_side_data(out: &mut String, label: &str, frame: &AVFrame) {
    for (i, sd) in frame.side_data.iter().enumerate() {
        let _ = writeln!(out, "{label}[{i}] type={} size={}", sd.type_, sd.size());
        dump_hex(out, "sd data", sd.data());
    }
}

// ---------------------------------------------------------------------------
// Scenarios (1:1 with the C harness).
// ---------------------------------------------------------------------------

fn scenario_init(out: &mut String) {
    const RATES: [AVRational; 19] = [
        AVRational::new(15, 1),
        AVRational::new(24, 1),
        AVRational::new(24000, 1001),
        AVRational::new(30, 1),
        AVRational::new(30000, 1001),
        AVRational::new(60, 1),
        AVRational::new(60000, 1001),
        AVRational::new(25, 1),
        AVRational::new(50, 1),
        AVRational::new(5, 1),
        AVRational::new(0, 0),
        AVRational::new(0, 1),
        AVRational::new(1, 0),
        AVRational::new(-30, 1),
        AVRational::new(30, -1),
        AVRational::new(30, 2),
        AVRational::new(60, 2),
        AVRational::new(15, 2),
        AVRational::new(24000, 1),
    ];
    let log_obj = log_ctx();
    out.push_str("== init ==\n");
    for rate in RATES {
        // The C harness poisons the struct with 0xAA before init; a
        // default-constructed CCFifo is the same starting point, and the
        // non-zero fields below verify that init resets them.
        let mut ccf = CCFifo::default();
        ccf.expected_cc_count = 0x1234;
        ccf.expected_608 = 0x1234;
        ccf.cc_detected = 0x1234;
        ccf.passthrough = 0x1234;
        ccf.passthrough_warning = 0x1234;
        ccf.framerate = AVRational::new(0x1234, 0x1234);
        ccf.log_ctx = Some(log_ctx());
        let ret = ff_ccfifo_init(&mut ccf, rate, Some(&log_obj));
        let _ = writeln!(
            out,
            "init {}/{} ret={} cc_count={} exp608={} pt={} outsize={} det={} warn={} log={}",
            rate.num,
            rate.den,
            ret,
            ccf.expected_cc_count,
            ccf.expected_608,
            ccf.passthrough,
            ff_ccfifo_getoutputsize(&ccf),
            ff_ccfifo_ccdetected(&ccf),
            ccf.passthrough_warning,
            ccf.log_ctx.is_some() as i32
        );
        ff_ccfifo_uninit(&mut ccf);
        let _ = writeln!(
            out,
            "uninit cc_count={} exp608={} pt={} det={} warn={} log={} fr={}/{} f608={} f708={}",
            ccf.expected_cc_count,
            ccf.expected_608,
            ccf.passthrough,
            ff_ccfifo_ccdetected(&ccf),
            ccf.passthrough_warning,
            ccf.log_ctx.is_some() as i32,
            ccf.framerate.num,
            ccf.framerate.den,
            ccf.cc_608_fifo.is_some() as i32,
            ccf.cc_708_fifo.is_some() as i32
        );
    }
}

fn scenario_extract_inject(out: &mut String) {
    out.push_str("== extract_inject ==\n");
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    let ret = ff_ccfifo_extractbytes(&mut ccf, &CC_ALL8, CC_ALL8.len());
    let _ = writeln!(
        out,
        "ei extract ret={} det={} can608={} can708={}",
        ret,
        ff_ccfifo_ccdetected(&ccf),
        can608(&ccf),
        can708(&ccf)
    );
    let mut buf = [0xEEu8; 64];
    let ret = inject_all(&mut ccf, &mut buf);
    let _ = writeln!(
        out,
        "ei inject1 ret={} can608={} can708={}",
        ret,
        can608(&ccf),
        can708(&ccf)
    );
    dump_hex(out, "ei out1", &buf[..60]);
    let _ = writeln!(out, "ei tail1={:02x}", buf[60]);
    buf.fill(0xEE);
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 60);
    let _ = writeln!(
        out,
        "ei inject2 ret={} can608={} can708={}",
        ret,
        can608(&ccf),
        can708(&ccf)
    );
    dump_hex(out, "ei out2", &buf[..60]);
    buf.fill(0xEE);
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 60);
    let _ = writeln!(
        out,
        "ei inject3 ret={} can608={} can708={}",
        ret,
        can608(&ccf),
        can708(&ccf)
    );
    dump_hex(out, "ei out3", &buf[..60]);
    ff_ccfifo_uninit(&mut ccf);

    // Same data at 60/1 (10 entries, 1x608) and 15/1 (40 entries, 4x608).
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(60, 1), None);
    ff_ccfifo_extractbytes(&mut ccf, &CC_ALL8, CC_ALL8.len());
    let mut buf = [0xEEu8; 64];
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 30);
    let _ = writeln!(
        out,
        "ei60 inject1 ret={} can608={} can708={}",
        ret,
        can608(&ccf),
        can708(&ccf)
    );
    dump_hex(out, "ei60 out1", &buf[..30]);
    buf.fill(0xEE);
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 30);
    let _ = writeln!(
        out,
        "ei60 inject2 ret={} can608={} can708={}",
        ret,
        can608(&ccf),
        can708(&ccf)
    );
    dump_hex(out, "ei60 out2", &buf[..30]);
    ff_ccfifo_uninit(&mut ccf);

    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(15, 1), None);
    ff_ccfifo_extractbytes(&mut ccf, &CC_ALL8, CC_ALL8.len());
    let mut buf = [0xEEu8; 128];
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 120);
    let _ = writeln!(
        out,
        "ei15 inject1 ret={} can608={} can708={}",
        ret,
        can608(&ccf),
        can708(&ccf)
    );
    dump_hex(out, "ei15 out1", &buf[..120]);
    ff_ccfifo_uninit(&mut ccf);
}

fn scenario_capacity(out: &mut String) {
    const RATES: [AVRational; 3] = [
        AVRational::new(30, 1),
        AVRational::new(15, 1),
        AVRational::new(60, 1),
    ];
    const OUTSIZES: [usize; 3] = [60, 120, 30];
    out.push_str("== capacity ==\n");
    for (r, rate) in RATES.iter().enumerate() {
        let mut ccf = CCFifo::default();
        ff_ccfifo_init(&mut ccf, *rate, None);
        let mut buf = [0u8; 3 * 300];
        for (i, slot) in buf.chunks_exact_mut(3).enumerate() {
            slot[0] = if i & 1 != 0 { 0x06 } else { 0x04 };
            slot[1] = i as u8;
            slot[2] = (i >> 8) as u8;
        }
        ff_ccfifo_extractbytes(&mut ccf, &buf, buf.len());
        let _ = writeln!(
            out,
            "cap{r} extract can608={} can708={}",
            can608(&ccf),
            can708(&ccf)
        );
        for k in 0..4 {
            let mut obuf = [0xEEu8; 120];
            ff_ccfifo_injectbytes(&mut ccf, &mut obuf, OUTSIZES[r]);
            let _ = writeln!(
                out,
                "cap{r} inject{k} can608={} can708={}",
                can608(&ccf),
                can708(&ccf)
            );
            dump_hex(out, "cap out", &obuf[..OUTSIZES[r]]);
        }
        ff_ccfifo_uninit(&mut ccf);
    }
}

fn scenario_short(out: &mut String) {
    out.push_str("== short ==\n");
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    let mut buf = [0xEEu8; 64];
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 59);
    let _ = writeln!(
        out,
        "short59 ret={} first={:02x} last={:02x}",
        ret, buf[0], buf[59]
    );
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 0);
    let _ = writeln!(out, "short0 ret={} first={:02x}", ret, buf[0]);
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 60);
    let _ = writeln!(out, "exact60 ret={}", ret);
    dump_hex(out, "exact60", &buf[..60]);
    buf.fill(0xEE);
    let ret = ff_ccfifo_injectbytes(&mut ccf, &mut buf, 100);
    let _ = writeln!(out, "long100 ret={}", ret);
    dump_hex(out, "long100", &buf[..60]);
    let _ = writeln!(out, "long100 tail={:02x}", buf[60]);
    ff_ccfifo_uninit(&mut ccf);
}

fn scenario_frame(out: &mut String) {
    out.push_str("== frame ==\n");
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    let mut frame = av_frame_alloc();
    let ret = ff_ccfifo_inject(&mut ccf, &mut frame);
    let _ = writeln!(out, "fr inject0 ret={} nbsd={}", ret, frame.side_data.len());
    ff_ccfifo_extractbytes(&mut ccf, &CC_ALL8, CC_ALL8.len());
    let ret = ff_ccfifo_inject(&mut ccf, &mut frame);
    let _ = writeln!(out, "fr inject1 ret={} nbsd={}", ret, frame.side_data.len());
    dump_frame_side_data(out, "fr", &frame);
    let ret = ff_ccfifo_inject(&mut ccf, &mut frame);
    let _ = writeln!(out, "fr inject2 ret={} nbsd={}", ret, frame.side_data.len());
    dump_frame_side_data(out, "fr", &frame);
    ff_ccfifo_uninit(&mut ccf);
}

fn scenario_frame_extract(out: &mut String) {
    out.push_str("== frame_extract ==\n");
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    let mut frame = av_frame_alloc();
    {
        let sd = av_frame_new_side_data(&mut frame, frame_side_data::PANSCAN, 4).unwrap();
        sd.buf.as_mut_slice().fill(0x11);
    }
    {
        let sd =
            av_frame_new_side_data(&mut frame, frame_side_data::A53_CC, CC_ALL8.len()).unwrap();
        sd.buf.as_mut_slice().copy_from_slice(&CC_ALL8);
    }
    let _ = writeln!(out, "fe before nbsd={}", frame.side_data.len());
    dump_frame_side_data(out, "fe before", &frame);
    let ret = ff_ccfifo_extract(&mut ccf, &mut frame);
    let _ = writeln!(
        out,
        "fe extract ret={} nbsd={} det={} can608={} can708={}",
        ret,
        frame.side_data.len(),
        ff_ccfifo_ccdetected(&ccf),
        can608(&ccf),
        can708(&ccf)
    );
    dump_frame_side_data(out, "fe after", &frame);
    let ret = ff_ccfifo_inject(&mut ccf, &mut frame);
    let _ = writeln!(out, "fe inject ret={} nbsd={}", ret, frame.side_data.len());
    dump_frame_side_data(out, "fe final", &frame);
    ff_ccfifo_uninit(&mut ccf);
}

fn scenario_passthrough(out: &mut String) {
    out.push_str("== passthrough ==\n");
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(25, 1), None);
    let ret = ff_ccfifo_extractbytes(&mut ccf, &CC_ALL8, CC_ALL8.len());
    let _ = writeln!(
        out,
        "pt extractbytes ret={} det={} can608={} can708={}",
        ret,
        ff_ccfifo_ccdetected(&ccf),
        can608(&ccf),
        can708(&ccf)
    );
    let mut buf = [0xEEu8; 64];
    let ret = inject_all(&mut ccf, &mut buf);
    let _ = writeln!(
        out,
        "pt injectbytes ret={} first={:02x} last={:02x}",
        ret, buf[0], buf[63]
    );
    let mut frame = av_frame_alloc();
    {
        let sd =
            av_frame_new_side_data(&mut frame, frame_side_data::A53_CC, CC_ALL8.len()).unwrap();
        sd.buf.as_mut_slice().copy_from_slice(&CC_ALL8);
    }
    let ret = ff_ccfifo_extract(&mut ccf, &mut frame);
    let _ = writeln!(out, "pt extract ret={} nbsd={}", ret, frame.side_data.len());
    dump_frame_side_data(out, "pt", &frame);
    let ret = ff_ccfifo_inject(&mut ccf, &mut frame);
    let _ = writeln!(out, "pt inject ret={} nbsd={}", ret, frame.side_data.len());
    ff_ccfifo_uninit(&mut ccf);
}

fn scenario_log_once(out: &mut String) {
    out.push_str("== log_once ==\n");
    let log_obj = log_ctx();
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(25, 1), Some(&log_obj));
    let cc = [0x04u8, 0x11, 0x21];
    ff_ccfifo_extractbytes(&mut ccf, &cc, 3);
    ff_ccfifo_extractbytes(&mut ccf, &cc, 3);
    ff_ccfifo_extractbytes(&mut ccf, &cc, 3);
    let _ = writeln!(
        out,
        "log_once warn={} log={}",
        ccf.passthrough_warning,
        ccf.log_ctx.is_some() as i32
    );
    let captured = {
        let mut guard = LOG_CAPTURE.lock().unwrap();
        std::mem::take(&mut *guard)
    };
    dump_hex(out, "log_once", &captured);
}

fn scenario_odd(out: &mut String) {
    out.push_str("== odd ==\n");
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    let cc = [0x04u8, 0x11, 0x21, 0x06, 0x13, 0x23, 0x99];
    ff_ccfifo_extractbytes(&mut ccf, &cc, 7);
    let _ = writeln!(out, "odd7 can608={} can708={}", can608(&ccf), can708(&ccf));
    ff_ccfifo_extractbytes(&mut ccf, &cc, 2);
    let _ = writeln!(out, "odd2 can608={} can708={}", can608(&ccf), can708(&ccf));
    ff_ccfifo_extractbytes(&mut ccf, &cc, 0);
    let _ = writeln!(out, "odd0 can608={} can708={}", can608(&ccf), can708(&ccf));
    ff_ccfifo_uninit(&mut ccf);
}

fn scenario_leftover(out: &mut String) {
    out.push_str("== leftover ==\n");
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(15, 1), None);
    let mut cc = [0u8; 27];
    for (i, slot) in cc.chunks_exact_mut(3).enumerate() {
        slot[0] = if i < 6 { 0x04 } else { 0x06 };
        slot[1] = (0x40 + i) as u8;
        slot[2] = (0x80 + i) as u8;
    }
    ff_ccfifo_extractbytes(&mut ccf, &cc, cc.len());
    let mut buf = [0xEEu8; 120];
    inject_all(&mut ccf, &mut buf);
    dump_hex(out, "lo out1", &buf);
    let _ = writeln!(out, "lo1 can608={} can708={}", can608(&ccf), can708(&ccf));
    buf.fill(0xEE);
    inject_all(&mut ccf, &mut buf);
    dump_hex(out, "lo out2", &buf);
    let _ = writeln!(out, "lo2 can608={} can708={}", can608(&ccf), can708(&ccf));
    buf.fill(0xEE);
    inject_all(&mut ccf, &mut buf);
    dump_hex(out, "lo out3", &buf);
    let _ = writeln!(out, "lo3 can608={} can708={}", can608(&ccf), can708(&ccf));
    ff_ccfifo_uninit(&mut ccf);
}

fn scenario_reinit(out: &mut String) {
    out.push_str("== reinit ==\n");
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    ff_ccfifo_extractbytes(&mut ccf, &CC_ALL8, CC_ALL8.len());
    ff_ccfifo_uninit(&mut ccf);
    let ret = ff_ccfifo_init(&mut ccf, AVRational::new(24, 1), None);
    let _ = writeln!(
        out,
        "reinit ret={} cc_count={} exp608={} pt={} det={} warn={} can608={} can708={}",
        ret,
        ccf.expected_cc_count,
        ccf.expected_608,
        ccf.passthrough,
        ff_ccfifo_ccdetected(&ccf),
        ccf.passthrough_warning,
        can608(&ccf),
        can708(&ccf)
    );
    ff_ccfifo_uninit(&mut ccf);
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

// ---------------------------------------------------------------------------
// Expected transcript (C harness output, verbatim).
// ---------------------------------------------------------------------------

const EXPECTED_TRANSCRIPT: &str = r#"== init ==
init 15/1 ret=0 cc_count=40 exp608=4 pt=0 outsize=120 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 24/1 ret=0 cc_count=25 exp608=3 pt=0 outsize=75 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 24000/1001 ret=0 cc_count=25 exp608=3 pt=0 outsize=75 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 30/1 ret=0 cc_count=20 exp608=2 pt=0 outsize=60 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 30000/1001 ret=0 cc_count=20 exp608=2 pt=0 outsize=60 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 60/1 ret=0 cc_count=10 exp608=1 pt=0 outsize=30 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 60000/1001 ret=0 cc_count=10 exp608=1 pt=0 outsize=30 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 25/1 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 50/1 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 5/1 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 0/0 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 0/1 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 1/0 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init -30/1 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 30/-1 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 30/2 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 60/2 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 15/2 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
init 24000/1 ret=0 cc_count=0 exp608=0 pt=1 outsize=0 det=0 warn=0 log=1
uninit cc_count=0 exp608=0 pt=0 det=0 warn=0 log=0 fr=0/0 f608=0 f708=0
== extract_inject ==
ei extract ret=0 det=1 can608=4 can708=2
ei inject1 ret=0 can608=2 can708=0
ei out1=001020011121061626071727fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
ei tail1=ee
ei inject2 ret=0 can608=0 can708=0
ei out2=041424051525fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
ei inject3 ret=0 can608=0 can708=0
ei out3=fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
ei60 inject1 ret=0 can608=3 can708=0
ei60 out1=001020061626071727fa0000fa0000fa0000fa0000fa0000fa0000fa0000
ei60 inject2 ret=0 can608=2 can708=0
ei60 out2=011121fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
ei15 inject1 ret=0 can608=0 can708=0
ei15 out1=001020011121041424051525061626071727fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
== capacity ==
cap0 extract can608=128 can708=128
cap0 inject0 can608=126 can708=110
cap out=040000040200060100060300060500060700060900060b00060d00060f00061100061300061500061700061900061b00061d00061f00062100062300
cap0 inject1 can608=124 can708=92
cap out=040400040600062500062700062900062b00062d00062f00063100063300063500063700063900063b00063d00063f00064100064300064500064700
cap0 inject2 can608=122 can708=74
cap out=040800040a00064900064b00064d00064f00065100065300065500065700065900065b00065d00065f00066100066300066500066700066900066b00
cap0 inject3 can608=120 can708=56
cap out=040c00040e00066d00066f00067100067300067500067700067900067b00067d00067f00068100068300068500068700068900068b00068d00068f00
cap1 extract can608=128 can708=128
cap1 inject0 can608=124 can708=92
cap out=040000040200040400040600060100060300060500060700060900060b00060d00060f00061100061300061500061700061900061b00061d00061f00062100062300062500062700062900062b00062d00062f00063100063300063500063700063900063b00063d00063f00064100064300064500064700
cap1 inject1 can608=120 can708=56
cap out=040800040a00040c00040e00064900064b00064d00064f00065100065300065500065700065900065b00065d00065f00066100066300066500066700066900066b00066d00066f00067100067300067500067700067900067b00067d00067f00068100068300068500068700068900068b00068d00068f00
cap1 inject2 can608=116 can708=20
cap out=041000041200041400041600069100069300069500069700069900069b00069d00069f0006a10006a30006a50006a70006a90006ab0006ad0006af0006b10006b30006b50006b70006b90006bb0006bd0006bf0006c10006c30006c50006c70006c90006cb0006cd0006cf0006d10006d30006d50006d700
cap1 inject3 can608=112 can708=0
cap out=041800041a00041c00041e0006d90006db0006dd0006df0006e10006e30006e50006e70006e90006eb0006ed0006ef0006f10006f30006f50006f70006f90006fb0006fd0006ff00fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
cap2 extract can608=128 can708=128
cap2 inject0 can608=127 can708=119
cap out=040000060100060300060500060700060900060b00060d00060f00061100
cap2 inject1 can608=126 can708=110
cap out=040200061300061500061700061900061b00061d00061f00062100062300
cap2 inject2 can608=125 can708=101
cap out=040400062500062700062900062b00062d00062f00063100063300063500
cap2 inject3 can608=124 can708=92
cap out=040600063700063900063b00063d00063f00064100064300064500064700
== short ==
short59 ret=-22 first=ee last=ee
short0 ret=-22 first=ee
exact60 ret=0
exact60=fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
long100 ret=0
long100=fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
long100 tail=ee
== frame ==
fr inject0 ret=0 nbsd=0
fr inject1 ret=0 nbsd=1
fr[0] type=1 size=60
sd data=001020011121061626071727fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
fr inject2 ret=0 nbsd=2
fr[0] type=1 size=60
sd data=001020011121061626071727fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
fr[1] type=1 size=60
sd data=041424051525fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
== frame_extract ==
fe before nbsd=2
fe before[0] type=0 size=4
sd data=11111111
fe before[1] type=1 size=24
sd data=001020011121021222031323041424051525061626071727
fe extract ret=0 nbsd=1 det=1 can608=4 can708=2
fe after[0] type=0 size=4
sd data=11111111
fe inject ret=0 nbsd=2
fe final[0] type=0 size=4
sd data=11111111
fe final[1] type=1 size=60
sd data=001020011121061626071727fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
== passthrough ==
pt extractbytes ret=0 det=0 can608=0 can708=0
pt injectbytes ret=0 first=ee last=ee
pt extract ret=0 nbsd=1
pt[0] type=1 size=24
sd data=001020011121021222031323041424051525061626071727
pt inject ret=0 nbsd=1
== log_once ==
log_once warn=1 log=1
log_once=63635f6669666f2063616e6e6f74207472616e73636f64652063617074696f6e73206670733d32352f310a63635f6669666f2063616e6e6f74207472616e73636f64652063617074696f6e73206670733d32352f310a63635f6669666f2063616e6e6f74207472616e73636f64652063617074696f6e73206670733d32352f310a
== odd ==
odd7 can608=1 can708=1
odd2 can608=1 can708=1
odd0 can608=1 can708=1
== leftover ==
lo out1=044080044181044282044383064686064787064888fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
lo1 can608=2 can708=0
lo out2=044484044585fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
lo2 can608=0 can708=0
lo out3=fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000fa0000
lo3 can608=0 can708=0
== reinit ==
reinit ret=0 cc_count=25 exp608=3 pt=0 det=0 warn=0 can608=0 can708=0
"#;

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[test]
fn transcript_matches_c_oracle() {
    let _g = lock();
    let orig_level = av_log_get_level();
    av_log_set_level(AV_LOG_DEBUG);
    // The C harness lets the passthrough scenario log to the default
    // callback (stderr); a sink keeps the test output clean.  The log_once
    // scenario swaps in the capture callback, exactly like the harness.
    av_log_set_callback(Some(sink_log));
    let mut out = String::new();
    scenario_init(&mut out);
    scenario_extract_inject(&mut out);
    scenario_capacity(&mut out);
    scenario_short(&mut out);
    scenario_frame(&mut out);
    scenario_frame_extract(&mut out);
    scenario_passthrough(&mut out);
    av_log_set_callback(Some(capture_log));
    {
        let mut guard = LOG_CAPTURE.lock().unwrap();
        guard.clear();
    }
    scenario_log_once(&mut out);
    av_log_set_callback(Some(av_log_default_callback));
    scenario_odd(&mut out);
    scenario_leftover(&mut out);
    scenario_reinit(&mut out);
    av_log_set_level(orig_level);
    assert_transcript(&out, EXPECTED_TRANSCRIPT);
}

#[test]
fn init_lookup_table() {
    let _g = lock();
    const CASES: [(i32, i32, i32, i32, i32); 7] = [
        (15, 1, 40, 4, 120),
        (24, 1, 25, 3, 75),
        (24000, 1001, 25, 3, 75),
        (30, 1, 20, 2, 60),
        (30000, 1001, 20, 2, 60),
        (60, 1, 10, 1, 30),
        (60000, 1001, 10, 1, 30),
    ];
    for (num, den, cc_count, exp608, outsize) in CASES {
        let mut ccf = CCFifo::default();
        assert_eq!(ff_ccfifo_init(&mut ccf, AVRational::new(num, den), None), 0);
        assert_eq!(ccf.expected_cc_count, cc_count);
        assert_eq!(ccf.expected_608, exp608);
        assert_eq!(ccf.passthrough, 0);
        assert_eq!(ff_ccfifo_getoutputsize(&ccf), outsize);
        assert_eq!(ff_ccfifo_ccdetected(&ccf), 0);
        ff_ccfifo_uninit(&mut ccf);
    }
    // Unsupported rates: passthrough, zero output size.
    for rate in [
        AVRational::new(25, 1),
        AVRational::new(50, 1),
        AVRational::new(0, 0),
        AVRational::new(1, 0),
    ] {
        let mut ccf = CCFifo::default();
        assert_eq!(ff_ccfifo_init(&mut ccf, rate, None), 0);
        assert_eq!(ccf.passthrough, 1);
        assert_eq!(ff_ccfifo_getoutputsize(&ccf), 0);
        ff_ccfifo_uninit(&mut ccf);
    }
}

#[test]
fn init_oom_returns_enomem() {
    let _g = lock();
    let old = av_max_alloc_get();
    av_max_alloc(1);
    let mut ccf = CCFifo::default();
    let ret = ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    assert_eq!(ret, ENOMEM);
    // ff_ccfifo_uninit() ran on the error path: everything is reset.
    assert!(ccf.cc_608_fifo.is_none());
    assert!(ccf.cc_708_fifo.is_none());
    assert_eq!(ccf.expected_cc_count, 0);
    assert_eq!(ccf.expected_608, 0);
    assert_eq!(ccf.passthrough, 0);
    assert_eq!(ccf.cc_detected, 0);
    av_max_alloc(old);
}

#[test]
fn extract_inject_roundtrip() {
    let _g = lock();
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    // 2x 608, one valid 708, one invalid 708.
    let data = [
        0x04, 0x11, 0x21, 0x01, 0x12, 0x22, 0x06, 0x13, 0x23, 0x03, 0x14, 0x24,
    ];
    assert_eq!(ff_ccfifo_extractbytes(&mut ccf, &data, data.len()), 0);
    assert_eq!(ff_ccfifo_ccdetected(&ccf), 1);

    let mut out = [0u8; 60];
    assert_eq!(ff_ccfifo_injectbytes(&mut ccf, &mut out, 60), 0);
    assert_eq!(&out[0..3], &[0x04, 0x11, 0x21]);
    assert_eq!(&out[3..6], &[0x01, 0x12, 0x22]);
    assert_eq!(&out[6..9], &[0x06, 0x13, 0x23]);
    for i in 3..20 {
        assert_eq!(&out[i * 3..i * 3 + 3], &[0xfa, 0x00, 0x00]);
    }

    // Second injection: the queues are empty, everything is 708 padding.
    let mut out = [0u8; 60];
    assert_eq!(ff_ccfifo_injectbytes(&mut ccf, &mut out, 60), 0);
    for i in 0..20 {
        assert_eq!(&out[i * 3..i * 3 + 3], &[0xfa, 0x00, 0x00]);
    }
    ff_ccfifo_uninit(&mut ccf);
}

#[test]
fn passthrough_keeps_side_data() {
    let _g = lock();
    // extractbytes() in passthrough emits the av_log_once warning; sink it.
    av_log_set_callback(Some(sink_log));
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(5, 1), None);
    let mut frame = av_frame_alloc();
    {
        let sd = av_frame_new_side_data(&mut frame, frame_side_data::A53_CC, 6).unwrap();
        sd.buf
            .as_mut_slice()
            .copy_from_slice(&[0x04, 0x11, 0x21, 0x01, 0x12, 0x22]);
    }
    assert_eq!(ff_ccfifo_extract(&mut ccf, &mut frame), 0);
    // Passthrough: the side data is kept, nothing is queued.
    assert_eq!(frame.side_data.len(), 1);
    assert_eq!(can608(&ccf), 0);
    assert_eq!(can708(&ccf), 0);
    assert_eq!(ff_ccfifo_inject(&mut ccf, &mut frame), 0);
    assert_eq!(frame.side_data.len(), 1);
    ff_ccfifo_uninit(&mut ccf);
    av_log_set_callback(Some(av_log_default_callback));
}

#[test]
fn inject_appends_and_extract_removes_side_data() {
    let _g = lock();
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    let mut frame = av_frame_alloc();
    // inject before any detection: no side data.
    assert_eq!(ff_ccfifo_inject(&mut ccf, &mut frame), 0);
    assert!(frame.side_data.is_empty());
    ff_ccfifo_extractbytes(&mut ccf, &CC_ALL8, CC_ALL8.len());
    assert_eq!(ff_ccfifo_inject(&mut ccf, &mut frame), 0);
    assert_eq!(frame.side_data.len(), 1);
    assert_eq!(frame.side_data[0].type_, frame_side_data::A53_CC);
    assert_eq!(frame.side_data[0].size(), 60);
    // A second inject appends a second side data (upstream does not replace).
    assert_eq!(ff_ccfifo_inject(&mut ccf, &mut frame), 0);
    assert_eq!(frame.side_data.len(), 2);
    // extract removes every A53 side data.
    assert_eq!(ff_ccfifo_extract(&mut ccf, &mut frame), 0);
    assert!(frame.side_data.is_empty());
    ff_ccfifo_uninit(&mut ccf);
}

#[test]
fn injectbytes_passthrough_precedes_len_check() {
    let _g = lock();
    // A manually-built context with passthrough=1 and a non-zero output size:
    // upstream checks `ccf->passthrough` before the `len < getoutputsize()`
    // guard, so even a too-short buffer is a silent no-op (not EINVAL).
    let mut ccf = CCFifo::default();
    ccf.passthrough = 1;
    ccf.expected_cc_count = 20;
    let mut buf = [0xEEu8; 64];
    assert_eq!(ff_ccfifo_injectbytes(&mut ccf, &mut buf, 0), 0);
    assert_eq!(ff_ccfifo_injectbytes(&mut ccf, &mut buf, 59), 0);
    assert!(buf.iter().all(|&b| b == 0xEE));
}

#[test]
fn extract_without_side_data_is_noop() {
    let _g = lock();
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    let mut frame = av_frame_alloc();
    assert_eq!(ff_ccfifo_extract(&mut ccf, &mut frame), 0);
    assert_eq!(ff_ccfifo_ccdetected(&ccf), 0);
    assert_eq!(can608(&ccf), 0);
    assert_eq!(can708(&ccf), 0);
    assert!(frame.side_data.is_empty());
    ff_ccfifo_uninit(&mut ccf);
}

#[test]
fn extractbytes_empty_sets_ccdetected() {
    let _g = lock();
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(30, 1), None);
    assert_eq!(ff_ccfifo_ccdetected(&ccf), 0);
    // Upstream sets cc_detected = 1 even for a zero-length input (the flag is
    // assigned before the tuple loop).
    assert_eq!(ff_ccfifo_extractbytes(&mut ccf, &[], 0), 0);
    assert_eq!(ff_ccfifo_ccdetected(&ccf), 1);
    assert_eq!(can608(&ccf), 0);
    assert_eq!(can708(&ccf), 0);
    ff_ccfifo_uninit(&mut ccf);
}

#[test]
fn passthrough_extractbytes_keeps_ccdetected_and_warns() {
    let _g = lock();
    // Passthrough returns before cc_detected is touched, but av_log_once()
    // still runs (and latches passthrough_warning) even for empty input.
    av_log_set_callback(Some(sink_log));
    let mut ccf = CCFifo::default();
    ff_ccfifo_init(&mut ccf, AVRational::new(25, 1), None);
    assert_eq!(ff_ccfifo_extractbytes(&mut ccf, &[], 0), 0);
    assert_eq!(ff_ccfifo_ccdetected(&ccf), 0);
    assert_eq!(ccf.passthrough_warning, 1);
    assert_eq!(can608(&ccf), 0);
    assert_eq!(can708(&ccf), 0);
    ff_ccfifo_uninit(&mut ccf);
    av_log_set_callback(Some(av_log_default_callback));
}
