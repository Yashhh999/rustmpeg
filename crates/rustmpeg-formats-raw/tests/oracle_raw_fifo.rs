//! Differential oracle test for the FIFO queue pseudo-muxer
//! [`rustmpeg_formats_raw::fifo`] (port of `libavformat/fifo.c`,
//! FFmpeg release/9.1, commit 08fe207).
//!
//! # Oracle
//!
//! Expected values come from two gcc-compiled C harnesses
//! (`gcc -O2 -fwrapv`) linked against the *unmodified* release/9.1 static
//! libraries (`/home/vscode/ffmpeg9-inst/lib/libavformat.a`,
//! `libavcodec.a`, `libavutil.a`, built `--disable-asm`):
//!
//! 1. `oracle_raw_fifo/fifo_muxer.c` — the *verbatim* upstream
//!    `libavformat/tests/fifo_muxer.c` test tool (it `#include`s
//!    `libavformat/fifo.c` with `FIFO_TEST` and therefore exercises the
//!    real fifo muxer + the `fifo_test` inner muxer).  Its deterministic
//!    stdout is `oracle_raw_fifo/fifo_muxer_stdout.txt`:
//!
//!    ```text
//!    flush count: 1
//!    pts seen nr: 15
//!    pts seen: 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
//!    nonfail test: ok
//!    recovery test: ok
//!    flush count: 1
//!    pts seen nr: 15
//!    pts seen: 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
//!    overflow without packet dropping: ok
//!    overflow with packet dropping: ok
//!    ```
//!
//!    covering: basic packet flow + flush, failure recovery
//!    (`attempt_recovery=1`, every write fails 3 times), blocking queue
//!    overflow (`queue_size=3`, slow consumer) and dropping overflow
//!    (`drop_pkts_on_overflow=1`, producer must not block).
//!
//! 2. `oracle_raw_fifo/fifo_crc_oracle.c` — a public-API harness driving
//!    `fifo_format=crc` over real file URLs (the `av_guess_format` path,
//!    `ff_stream_clone`, `ff_format_output_open`, inner
//!    `avformat_write_header`/`av_write_frame`/`av_write_trailer`).  Its
//!    deterministic stdout is `oracle_raw_fifo/fifo_crc_stdout.txt`:
//!    return codes plus the byte-exact `CRC=0x........\n` file contents for
//!    six scenarios (basic, queue_size=2, timeshift, mid-stream flush,
//!    two streams, big pts step).
//!
//! This test replays both harnesses through the Rust port and compares the
//! reconstructed transcripts line-for-line.  Tests never invoke C or
//! ffmpeg.
//!
//! # Rebuilding the oracle
//!
//! ```text
//! gcc -O2 -fwrapv -include /home/vscode/ffmpeg9/libavutil/internal.h \
//!     -I/home/vscode/ffmpeg9 -o fifo_muxer \
//!     /home/vscode/ffmpeg9/libavformat/tests/fifo_muxer.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavformat -lavcodec -lswresample \
//!     -lswscale -lavutil -lm -latomic -lbz2 -lz -lcurl -llzma -pthread
//! gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 -o fifo_crc_oracle fifo_crc_oracle.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavformat -lavcodec -lswresample \
//!     -lswscale -lavutil -lm -latomic -lbz2 -lz -lcurl -llzma -pthread
//! ```
//!
//! (`-include libavutil/internal.h` supplies `NULL_IF_CONFIG_SMALL`, which
//! the FFmpeg build reaches transitively; the macro is identical.)

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::map_unwrap_or,
    clippy::missing_panics_doc,
    clippy::too_many_lines,
    clippy::unnecessary_wraps
)]

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_RAWVIDEO};
use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_format_core::format::{media_type, OutputFormatDesc};
use rustmpeg_util::error::{AVERROR_MUXER_NOT_FOUND, AVERROR_OPTION_NOT_FOUND};
use rustmpeg_util::{
    AV_CODEC_ID_NONE, AVERROR_BUG, AV_PIX_FMT_YUV420P, AVPacket, AVRational, pkt_flag,
};

use rustmpeg_formats_raw::fifo::{
    FailingMuxerPacketData, FifoMuxer, FifoTestMuxer, InnerOutputFormat, PlainOutputFormat,
    SLEEPTIME_10_MS, SLEEPTIME_50_MS,
};
use rustmpeg_formats_raw::CrcMuxer;

/// `AVERROR(ETIMEDOUT)` (110 on Linux).
const AVERROR_ETIMEDOUT: i32 = -110;
/// `SLEEPTIME_50_MS*6/2` — the producer must not block on a full queue.
const DROP_TEST_MAX_USEC: i64 = (SLEEPTIME_50_MS as i64 * 6) / 2;

// ---------------------------------------------------------------------------
// Oracle A — the verbatim upstream fifo_muxer.c tool (fifo_test inner muxer)
// ---------------------------------------------------------------------------

/// The C tool's `TestCase` table (libavformat/tests/fifo_muxer.c).
struct FifoTestCase {
    name: &'static str,
    attempt_recovery: bool,
    recovery_wait_time: i64,
    queue_size: i32,
    drop_pkts_on_overflow: bool,
    print_deinit_summary: bool,
    write_header_ret: i32,
    write_trailer_ret: i32,
    pkt_data: FailingMuxerPacketData,
    /// `fifo_overflow_drop_test` (6 packets + timing check) vs
    /// `fifo_basic_test` (15 packets + flush).
    overflow_drop: bool,
}

const FIFO_TEST_CASES: &[FifoTestCase] = &[
    // {fifo_basic_test, "nonfail test", NULL, 1, 0, 0, {0, 0, 0}},
    FifoTestCase {
        name: "nonfail test",
        attempt_recovery: false,
        recovery_wait_time: 5_000_000,
        queue_size: 60,
        drop_pkts_on_overflow: false,
        print_deinit_summary: true,
        write_header_ret: 0,
        write_trailer_ret: 0,
        pkt_data: FailingMuxerPacketData { ret: 0, recover_after: 0, sleep_time: 0 },
        overflow_drop: false,
    },
    // {fifo_basic_test, "recovery test", "attempt_recovery=1:recovery_wait_time=0",
    //  0, 0, 0, {AVERROR(ETIMEDOUT), 3, 0}},
    FifoTestCase {
        name: "recovery test",
        attempt_recovery: true,
        recovery_wait_time: 0,
        queue_size: 60,
        drop_pkts_on_overflow: false,
        print_deinit_summary: false,
        write_header_ret: 0,
        write_trailer_ret: 0,
        pkt_data: FailingMuxerPacketData { ret: AVERROR_ETIMEDOUT, recover_after: 3, sleep_time: 0 },
        overflow_drop: false,
    },
    // {fifo_basic_test, "overflow without packet dropping", "queue_size=3",
    //  1, 0, 0, {0, 0, SLEEPTIME_10_MS}},
    FifoTestCase {
        name: "overflow without packet dropping",
        attempt_recovery: false,
        recovery_wait_time: 5_000_000,
        queue_size: 3,
        drop_pkts_on_overflow: false,
        print_deinit_summary: true,
        write_header_ret: 0,
        write_trailer_ret: 0,
        pkt_data: FailingMuxerPacketData { ret: 0, recover_after: 0, sleep_time: SLEEPTIME_10_MS },
        overflow_drop: false,
    },
    // {fifo_overflow_drop_test, "overflow with packet dropping",
    //  "queue_size=3:drop_pkts_on_overflow=1", 0, 0, 0, {0, 0, SLEEPTIME_50_MS}},
    FifoTestCase {
        name: "overflow with packet dropping",
        attempt_recovery: false,
        recovery_wait_time: 5_000_000,
        queue_size: 3,
        drop_pkts_on_overflow: true,
        print_deinit_summary: false,
        write_header_ret: 0,
        write_trailer_ret: 0,
        pkt_data: FailingMuxerPacketData { ret: 0, recover_after: 0, sleep_time: SLEEPTIME_50_MS },
        overflow_drop: true,
    },
];

/// Expected stdout of the verbatim C tool (`oracle_raw_fifo/fifo_muxer_stdout.txt`).
const FIFO_MUXER_EXPECTED: &str = "\
flush count: 1
pts seen nr: 15
pts seen: 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
nonfail test: ok
recovery test: ok
flush count: 1
pts seen nr: 15
pts seen: 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
overflow without packet dropping: ok
overflow with packet dropping: ok
";

/// Test-side wrapper: delegates to the `fifo_test` muxer and records the
/// `failing_deinit` summary so the test can compare it after the consumer
/// thread (which owns the muxer) has exited.
struct RecordingMuxer {
    inner: FifoTestMuxer,
    summary: Arc<Mutex<Option<String>>>,
}

impl InnerOutputFormat for RecordingMuxer {
    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> i32 {
        self.inner.write_header(ctx, io)
    }
    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &mut AVPacket,
    ) -> i32 {
        self.inner.write_packet(ctx, io, pkt)
    }
    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> i32 {
        self.inner.write_trailer(ctx, io)
    }
    fn write_flush(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> i32 {
        self.inner.write_flush(ctx, io)
    }
    fn deinit(&mut self, ctx: &mut AVFormatContext) {
        self.inner.deinit(ctx);
        *self.summary.lock().unwrap() = self.inner.deinit_summary();
    }
}

/// `prepare_packet`: a 12-byte `FailingMuxerPacketData` payload,
/// `pts = dts = i`, `duration = 1`.
fn prepare_packet(pkt_data: &FailingMuxerPacketData, pts: i64) -> AVPacket {
    let mut pkt = AVPacket::new(&pkt_data.to_payload());
    pkt.pts = pts;
    pkt.dts = pts;
    pkt.duration = 1;
    pkt
}

/// Run one C `TestCase` through the Rust port. Returns the reconstructed
/// transcript contribution (`summary + "name: ok\n"`) and the raw result.
fn run_fifo_test_case(tc: &FifoTestCase) -> (String, i32) {
    let mut mux = FifoMuxer::new();
    let summary: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let sink = summary.clone();
    let whr = tc.write_header_ret;
    let wtr = tc.write_trailer_ret;
    let pds = tc.print_deinit_summary;
    mux.register_inner_format(
        OutputFormatDesc::new("fifo_test"),
        Box::new(move || {
            let mut m = FifoTestMuxer::new();
            m.write_header_ret = whr;
            m.write_trailer_ret = wtr;
            m.print_deinit_summary = pds;
            Box::new(RecordingMuxer {
                inner: m,
                summary: sink.clone(),
            })
        }),
    );
    mux.attempt_recovery = tc.attempt_recovery;
    mux.recovery_wait_time = tc.recovery_wait_time;
    mux.queue_size = tc.queue_size;
    mux.drop_pkts_on_overflow = tc.drop_pkts_on_overflow;
    mux.format = Some("fifo_test".to_string());

    // initialize_fifo_tst_muxer_chain: avformat_alloc_output_context2(&oc,
    // NULL, "fifo", "-") + avformat_new_stream.  The C tool leaves the
    // stream at its avformat_new_stream defaults; init_muxer then defaults
    // the 0/0 time_base to 1/90000 and codecpar stays UNKNOWN/NONE.
    let mut ctx = AVFormatContext::new("-");
    {
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 90000);
        st.codecpar.codec_type = media_type::UNKNOWN;
        st.codecpar.codec_id = AV_CODEC_ID_NONE;
    }
    let mut io = MemoryIo::new_writable();

    let mut ret = mux.write_header(&mut ctx, &mut io).map_or_else(|e| e, |_| 0);
    if ret < 0 {
        return (format!("{}: fail\n", tc.name), ret);
    }

    if tc.overflow_drop {
        // fifo_overflow_drop_test: 6 packets, producer must not block.
        let start = Instant::now();
        for i in 0..6 {
            let pkt = prepare_packet(&tc.pkt_data, i);
            ret = mux
                .write_packet(&mut ctx, &mut io, &pkt)
                .map_or_else(|e| e, |_| 0);
            if ret < 0 {
                break;
            }
        }
        let elapsed = start.elapsed();
        if elapsed > Duration::from_micros(DROP_TEST_MAX_USEC as u64) {
            ret = AVERROR_BUG;
        }
    } else {
        // fifo_basic_test: 15 packets + flush.
        for i in 0..15 {
            let pkt = prepare_packet(&tc.pkt_data, i);
            ret = mux
                .write_packet(&mut ctx, &mut io, &pkt)
                .map_or_else(|e| e, |_| 0);
            if ret < 0 {
                break;
            }
        }
        if ret >= 0 {
            ret = mux
                .write_flush(&mut ctx, &mut io)
                .map_or_else(|e| e, |_| 0);
        }
    }

    if ret >= 0 {
        ret = mux
            .write_trailer(&mut ctx, &mut io)
            .map_or_else(|e| e, |_| 0);
    } else {
        // write_trailer_and_fail: av_write_trailer(oc)
        let _ = mux.write_trailer(&mut ctx, &mut io);
    }

    let summary = summary.lock().unwrap().clone().unwrap_or_default();
    let line = format!("{}: {}\n", tc.name, if ret < 0 { "fail" } else { "ok" });
    (format!("{summary}{line}"), ret)
}

#[test]
fn oracle_fifo_test_tool_transcript() {
    let mut got = String::new();
    let mut ret_all = 0;
    for tc in FIFO_TEST_CASES {
        let (text, ret) = run_fifo_test_case(tc);
        got.push_str(&text);
        if ret_all == 0 && ret < 0 {
            ret_all = ret;
        }
    }
    assert_eq!(ret_all, 0, "fifo_test cases returned an error");
    assert_eq!(
        got, FIFO_MUXER_EXPECTED,
        "reconstructed fifo_muxer.c transcript mismatch"
    );
}

// ---------------------------------------------------------------------------
// Oracle B — public-API harness driving fifo_format=crc over file URLs
// ---------------------------------------------------------------------------

/// One `Scenario` of `oracle_raw_fifo/fifo_crc_oracle.c`.
struct CrcScenario {
    name: &'static str,
    nb_streams: i32,
    flush_mid: bool,
    timeshift: i64,
    queue_size: i32,
    nb_packets: i32,
    pkt_size: i32,
    pts_step: i64,
}

const CRC_SCENARIOS: &[CrcScenario] = &[
    CrcScenario { name: "basic", nb_streams: 1, flush_mid: false, timeshift: 0, queue_size: 0, nb_packets: 5, pkt_size: 100, pts_step: 1 },
    CrcScenario { name: "queue2", nb_streams: 1, flush_mid: false, timeshift: 0, queue_size: 2, nb_packets: 7, pkt_size: 64, pts_step: 1 },
    CrcScenario { name: "timeshift", nb_streams: 1, flush_mid: false, timeshift: 5000, queue_size: 0, nb_packets: 5, pkt_size: 128, pts_step: 1 },
    CrcScenario { name: "flush", nb_streams: 1, flush_mid: true, timeshift: 0, queue_size: 0, nb_packets: 5, pkt_size: 96, pts_step: 1 },
    CrcScenario { name: "twostream", nb_streams: 2, flush_mid: false, timeshift: 0, queue_size: 0, nb_packets: 6, pkt_size: 80, pts_step: 1 },
    CrcScenario { name: "bigpts", nb_streams: 1, flush_mid: false, timeshift: 0, queue_size: 0, nb_packets: 4, pkt_size: 32, pts_step: 1000 },
];

/// Expected stdout of the C harness (`oracle_raw_fifo/fifo_crc_stdout.txt`).
const FIFO_CRC_EXPECTED: &str = "\
== scenario basic ==
write_header: 0
write_packet[0]: 0
write_packet[1]: 0
write_packet[2]: 0
write_packet[3]: 0
write_packet[4]: 0
write_trailer: 0
file_len: 15
file_hex: 4352433d307835653665666631620a
== scenario queue2 ==
write_header: 0
write_packet[0]: 0
write_packet[1]: 0
write_packet[2]: 0
write_packet[3]: 0
write_packet[4]: 0
write_packet[5]: 0
write_packet[6]: 0
write_trailer: 0
file_len: 15
file_hex: 4352433d307834343532653935620a
== scenario timeshift ==
write_header: 0
write_packet[0]: 0
write_packet[1]: 0
write_packet[2]: 0
write_packet[3]: 0
write_packet[4]: 0
write_trailer: 0
file_len: 15
file_hex: 4352433d307837363565343333380a
== scenario flush ==
write_header: 0
write_packet[0]: 0
write_packet[1]: 0
write_packet[2]: 0
flush: 0
write_packet[3]: 0
write_packet[4]: 0
write_trailer: 0
file_len: 15
file_hex: 4352433d307836376661663464390a
== scenario twostream ==
write_header: 0
write_packet[0]: 0
write_packet[1]: 0
write_packet[2]: 0
write_packet[3]: 0
write_packet[4]: 0
write_packet[5]: 0
write_trailer: 0
file_len: 15
file_hex: 4352433d307862643635663462660a
== scenario bigpts ==
write_header: 0
write_packet[0]: 0
write_packet[1]: 0
write_packet[2]: 0
write_packet[3]: 0
write_trailer: 0
file_len: 15
file_hex: 4352433d307864386334343338660a
== done ==
";

/// `av_log_set_level(AV_LOG_QUIET)` equivalent: the Rust port logs through
/// `rustmpeg_util::log`; silence it for the test.
fn quiet_log() {
    rustmpeg_util::log::av_log_set_level(rustmpeg_util::log::AV_LOG_QUIET);
}

/// Run one C `Scenario` through the Rust port and return the reconstructed
/// transcript block.
fn run_crc_scenario(sc: &CrcScenario) -> String {
    let mut mux = FifoMuxer::new();
    mux.register_inner_format(
        OutputFormatDesc::new("crc"),
        Box::new(|| Box::new(PlainOutputFormat(CrcMuxer::new()))),
    );
    mux.format = Some("crc".to_string());
    if sc.timeshift != 0 {
        // The C harness sets timeshift via AVOption "5000us" (a bare number
        // would be SECONDS — see the module docs).
        mux.timeshift = sc.timeshift;
    }
    if sc.queue_size != 0 {
        mux.queue_size = sc.queue_size;
    }

    let path = std::env::temp_dir().join(format!(
        "rustmpeg_fifo_oracle_{}_{}.crc",
        std::process::id(),
        sc.name
    ));
    let url = path.to_string_lossy().into_owned();
    let _ = std::fs::remove_file(&path);

    let mut ctx = AVFormatContext::new(&url);
    for s in 0..sc.nb_streams {
        let st = ctx.new_stream();
        if s == 0 {
            st.time_base = AVRational::new(1, 25);
            st.codecpar.codec_type = media_type::VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
            st.codecpar.width = 16;
            st.codecpar.height = 8;
            st.codecpar.format = AV_PIX_FMT_YUV420P;
        } else {
            st.time_base = AVRational::new(1, 48000);
            st.codecpar.codec_type = media_type::AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
            st.codecpar.sample_rate = 48000;
            st.codecpar.ch_layout.nb_channels = 2;
        }
    }

    let mut out = String::new();
    out.push_str(&format!("== scenario {} ==\n", sc.name));
    let mut io = MemoryIo::new_writable();

    let ret = mux
        .write_header(&mut ctx, &mut io)
        .map_or_else(|e| e, |_| 0);
    out.push_str(&format!("write_header: {ret}\n"));
    if ret < 0 {
        return out;
    }

    for i in 0..sc.nb_packets {
        let size = (sc.pkt_size + i) as usize;
        let stream_index = if sc.nb_streams > 1 { i % sc.nb_streams } else { 0 };
        let payload: Vec<u8> = (0..size)
            .map(|k| (i * 31 + k as i32 * 7 + stream_index) as u8)
            .collect();
        let mut pkt = AVPacket::new(&payload);
        pkt.pts = i as i64 * sc.pts_step;
        pkt.dts = pkt.pts;
        pkt.duration = sc.pts_step;
        pkt.stream_index = stream_index;
        pkt.flags = pkt_flag::KEY;
        let ret = mux
            .write_packet(&mut ctx, &mut io, &pkt)
            .map_or_else(|e| e, |_| 0);
        out.push_str(&format!("write_packet[{i}]: {ret}\n"));
        if ret < 0 {
            break;
        }
        if sc.flush_mid && i == 2 {
            let ret = mux
                .write_flush(&mut ctx, &mut io)
                .map_or_else(|e| e, |_| 0);
            out.push_str(&format!("flush: {ret}\n"));
            if ret < 0 {
                break;
            }
        }
    }

    let ret = mux
        .write_trailer(&mut ctx, &mut io)
        .map_or_else(|e| e, |_| 0);
    out.push_str(&format!("write_trailer: {ret}\n"));

    match std::fs::read(&path) {
        Ok(data) => {
            out.push_str(&format!("file_len: {}\n", data.len()));
            out.push_str("file_hex: ");
            for b in &data {
                out.push_str(&format!("{b:02x}"));
            }
            out.push('\n');
        }
        Err(_) => out.push_str("file: <missing>\n"),
    }
    let _ = std::fs::remove_file(&path);
    out
}

#[test]
fn oracle_fifo_crc_transcript() {
    quiet_log();
    let mut got = String::new();
    for sc in CRC_SCENARIOS {
        got.push_str(&run_crc_scenario(sc));
    }
    got.push_str("== done ==\n");
    assert_eq!(
        got, FIFO_CRC_EXPECTED,
        "reconstructed fifo_crc_oracle transcript mismatch"
    );
}

// ---------------------------------------------------------------------------
// Unit checks: AVOption table, defaults, option parsing
// ---------------------------------------------------------------------------

#[test]
fn fifo_options_table_matches_c() {
    use rustmpeg_formats_raw::fifo::{
        FIFO_DEFAULT_MAX_RECOVERY_ATTEMPTS, FIFO_DEFAULT_QUEUE_SIZE,
        FIFO_DEFAULT_RECOVERY_WAIT_TIME_USEC, FIFO_OPTIONS, FIFO_MUXER_FLAGS,
        FIFO_MUXER_FLAGS_INTERNAL, FIFO_MUXER_NAME, FIFO_MUXER_LONG_NAME,
        FF_OFMT_FLAG_ALLOW_FLUSH,
    };
    use rustmpeg_format_core::format::{AVFMT_NOFILE, AVFMT_TS_NEGATIVE};
    use rustmpeg_util::opt::AVOptionType;

    assert_eq!(FIFO_MUXER_NAME, "fifo");
    assert_eq!(FIFO_MUXER_LONG_NAME, "FIFO queue pseudo-muxer");
    assert_eq!(FIFO_MUXER_FLAGS, AVFMT_NOFILE | AVFMT_TS_NEGATIVE);
    assert_eq!(FIFO_MUXER_FLAGS_INTERNAL, FF_OFMT_FLAG_ALLOW_FLUSH);
    assert_eq!(FIFO_DEFAULT_QUEUE_SIZE, 60);
    assert_eq!(FIFO_DEFAULT_MAX_RECOVERY_ATTEMPTS, 0);
    assert_eq!(FIFO_DEFAULT_RECOVERY_WAIT_TIME_USEC, 5_000_000);

    let names: Vec<&str> = FIFO_OPTIONS.iter().map(|o| o.name).collect();
    assert_eq!(
        names,
        vec![
            "attempt_recovery",
            "drop_pkts_on_overflow",
            "fifo_format",
            "format_opts",
            "max_recovery_attempts",
            "queue_size",
            "recovery_wait_streamtime",
            "recovery_wait_time",
            "recover_any_error",
            "restart_with_keyframe",
            "timeshift",
        ]
    );
    // types / defaults / ranges exactly as options[] in fifo.c
    let types: Vec<AVOptionType> = FIFO_OPTIONS.iter().map(|o| o.type_).collect();
    assert_eq!(
        types,
        vec![
            AVOptionType::BOOL,
            AVOptionType::BOOL,
            AVOptionType::STRING,
            AVOptionType::DICT,
            AVOptionType::INT,
            AVOptionType::INT,
            AVOptionType::BOOL,
            AVOptionType::DURATION,
            AVOptionType::BOOL,
            AVOptionType::BOOL,
            AVOptionType::DURATION,
        ]
    );
    let defaults: Vec<i64> = FIFO_OPTIONS.iter().map(|o| o.default_i64).collect();
    assert_eq!(
        defaults,
        vec![0, 0, 0, 0, 0, 60, 0, 5_000_000, 0, 0, 0]
    );
    assert_eq!(FIFO_OPTIONS[4].max, i32::MAX as i64); // max_recovery_attempts
    assert_eq!(FIFO_OPTIONS[5].min, 1); // queue_size
    assert_eq!(FIFO_OPTIONS[7].max, i64::MAX); // recovery_wait_time
    assert_eq!(FIFO_OPTIONS[10].max, i64::MAX); // timeshift
    for o in FIFO_OPTIONS {
        assert_eq!(o.flags, rustmpeg_util::opt::AV_OPT_FLAG_ENCODING_PARAM);
    }
}

#[test]
fn fifo_defaults_and_set_option() {
    use rustmpeg_formats_raw::fifo::{
        FIFO_DEFAULT_MAX_RECOVERY_ATTEMPTS, FIFO_DEFAULT_QUEUE_SIZE,
        FIFO_DEFAULT_RECOVERY_WAIT_TIME_USEC, FifoMuxer,
    };

    let m = FifoMuxer::new();
    assert!(!m.attempt_recovery);
    assert!(!m.drop_pkts_on_overflow);
    assert!(m.format.is_none());
    assert!(m.format_options.is_none());
    assert_eq!(m.max_recovery_attempts, FIFO_DEFAULT_MAX_RECOVERY_ATTEMPTS);
    assert_eq!(m.queue_size, FIFO_DEFAULT_QUEUE_SIZE);
    assert!(!m.recovery_wait_streamtime);
    assert_eq!(m.recovery_wait_time, FIFO_DEFAULT_RECOVERY_WAIT_TIME_USEC);
    assert!(!m.recover_any_error);
    assert!(!m.restart_with_keyframe);
    assert_eq!(m.timeshift, 0);

    let mut m = FifoMuxer::new();
    // AV_OPT_TYPE_DURATION grammar: bare number = seconds.
    assert_eq!(m.set_option("timeshift", "5000us"), Ok(()));
    assert_eq!(m.timeshift, 5000);
    assert_eq!(m.set_option("recovery_wait_time", "5ms"), Ok(()));
    assert_eq!(m.recovery_wait_time, 5000);
    assert_eq!(m.set_option("queue_size", "3"), Ok(()));
    assert_eq!(m.queue_size, 3);
    assert_eq!(m.set_option("queue_size", "0"), Err(-34)); // ERANGE
    assert_eq!(m.set_option("attempt_recovery", "true"), Ok(()));
    assert!(m.attempt_recovery);
    assert_eq!(m.set_option("drop_pkts_on_overflow", "1"), Ok(()));
    assert!(m.drop_pkts_on_overflow);
    assert_eq!(m.set_option("recover_any_error", "false"), Ok(()));
    assert!(!m.recover_any_error);
    assert_eq!(m.set_option("fifo_format", "crc"), Ok(()));
    assert_eq!(m.format.as_deref(), Some("crc"));
    assert_eq!(m.set_option("format_opts", "a=b:c=d"), Ok(()));
    assert!(m.format_options.is_some());
    assert_eq!(
        m.set_option("no_such_option", "1"),
        Err(AVERROR_OPTION_NOT_FOUND)
    );
}

#[test]
fn fifo_init_rejects_streamtime_without_drop() {
    use rustmpeg_formats_raw::fifo::FifoMuxer;
    let mut mux = FifoMuxer::new();
    mux.recovery_wait_streamtime = true;
    mux.drop_pkts_on_overflow = false;
    mux.format = Some("crc".to_string());
    let mut ctx = AVFormatContext::new("out.crc");
    let mut io = MemoryIo::new_writable();
    // fifo_init: AVERROR(EINVAL)
    assert_eq!(
        mux.write_header(&mut ctx, &mut io),
        Err(-22),
        "recovery_wait_streamtime without drop_pkts_on_overflow"
    );
}

#[test]
fn fifo_init_muxer_not_found() {
    use rustmpeg_formats_raw::fifo::FifoMuxer;
    let mut mux = FifoMuxer::new();
    mux.format = Some("no_such_format".to_string());
    let mut ctx = AVFormatContext::new("out.bin");
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        mux.write_header(&mut ctx, &mut io),
        Err(AVERROR_MUXER_NOT_FOUND)
    );
}

#[test]
fn fifo_guess_format_by_extension() {
    // fifo_format unset: av_guess_format(NULL, url, NULL) over the registry.
    use rustmpeg_formats_raw::fifo::{FifoMuxer, PlainOutputFormat};
    let mut mux = FifoMuxer::new();
    let mut desc = OutputFormatDesc::new("crc");
    desc.extensions = Some("crc");
    mux.register_inner_format(desc, Box::new(|| Box::new(PlainOutputFormat(CrcMuxer::new()))));
    let path = std::env::temp_dir().join(format!("rustmpeg_fifo_ext_{}.crc", std::process::id()));
    let url = path.to_string_lossy().into_owned();
    let _ = std::fs::remove_file(&path);
    let mut ctx = AVFormatContext::new(&url);
    let st = ctx.new_stream();
    st.time_base = AVRational::new(1, 25);
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
    st.codecpar.width = 16;
    st.codecpar.height = 8;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let pkt = AVPacket::new(b"hello");
    mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    let data = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    // av_adler32_update(1, b"hello") = 0x062c0215 (zlib.adler32(b"hello", 1))
    assert_eq!(data, b"CRC=0x062c0215\n");
}
