//! LCEVC decoder wrapper oracle tests — `rustmpeg_codecs_video::lcevcdec`
//! (literal port of `libavcodec/lcevcdec.c`, FFmpeg release/9.1).
//!
//! # Oracles
//!
//! * **C harness** (gcc, the verbatim C functions with minimal stubs):
//!   `map_format` (all pixel formats -1..269), `get_log_level` (boundary
//!   levels), `event_callback` (the `sscanf("%u ")` + `level_map` + `data+2`
//!   log bridge over a table of crafted log payloads) and the `level_map`
//!   table itself.
//! * **Embedded fixtures** (the LCEVC access units from the `lcevc_parser`
//!   oracle, which are ffprobe-validated): `ff_lcevc_parse_frame` over the
//!   CBS parse path — every table resolution, the depth/chroma pixel-format
//!   matrix, custom dimensions with every conditional skip, multi-block
//!   NALs, malformed streams, missing GLOBAL_CONFIG, empty side data and
//!   garbage.  The return value and the four out-parameters are checked.
//! * **Differential**: the CBS parse path (`ff_lcevc_parse_frame`) vs the
//!   LCEVC parser path (`lcevc_parser`, itself ffprobe-validated) must agree
//!   on width/height/pixel format for every fixture.
//! * **Live ffprobe 9.1** (skipped when no non-rustmpeg `ffprobe` is on
//!   `PATH`): a subset of the fixtures is muxed into a minimal MPEG-TS
//!   (stream_type `0x36` = `STREAM_TYPE_VIDEO_LCEVC`) and
//!   `ffprobe -show_entries stream=width,height,pix_fmt` confirms the
//!   fixtures are valid LCEVC and reports the parser-derived dimensions.
//!   (The `ffmpeg` CLI cannot instantiate the dual-input `lcevc_merge` BSF
//!   that would drive `ff_lcevc_parse_frame` end-to-end, so the live oracle
//!   covers the parser path and the differential covers the CBS path.)
//! * **Mock decoder**: the external-library boundary (`LcevcDecoderApi`)
//!   driven through `ff_lcevc_process` / `ff_lcevc_flush` — the
//!   configuration sequence, the passthrough modes, every error path, the
//!   output frame field writes, the base-frame property copy and the
//!   picture flush loop.
//!
//! The tests never invoke C or ffmpeg except for the C harness and the live
//! ffprobe oracle.

// Casts mirror the C implicit conversions of the original code.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::unnecessary_wraps
)]

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LCEVC;
use rustmpeg_codec_core::parser::{
    av_parser_parse2, AVCodecParserContext, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codecs_video::lcevcdec::{
    self, event_callback, ff_lcevc_alloc, ff_lcevc_parse_frame, ff_lcevc_process,
    get_log_level, lcevc_create_decoder, lcevc_default_picture_desc, lcevc_set_decoder_factory,
    map_format, LCEVC_ColorFormat_Unknown, LCEVC_I420_10_LE, LCEVC_I420_12_LE, LCEVC_I420_14_LE,
    LCEVC_I420_8, LCEVC_I422_10_LE, LCEVC_I422_12_LE, LCEVC_I422_14_LE, LCEVC_I422_8,
    LCEVC_I444_10_LE, LCEVC_I444_12_LE, LCEVC_I444_14_LE, LCEVC_I444_8, LCEVC_Log,
    LCEVC_LogDebug, LCEVC_LogDisabled, LCEVC_LogError, LCEVC_LogFatal, LCEVC_LogInfo,
    LCEVC_LogTrace, LCEVC_LogWarning, LCEVC_LogLevelCount, LCEVC_NV12_8, LCEVC_NV21_8,
    LCEVC_PictureDesc, LCEVC_PictureHandle, LCEVC_Success, LCEVC_GRAY_10_LE, LCEVC_GRAY_12_LE,
    LCEVC_GRAY_14_LE, LCEVC_GRAY_8, AV_FRAME_DATA_LCEVC, FF_LCEVCDEC_FAIL, FF_LCEVCDEC_INIT,
    FF_LCEVCDEC_UNINIT, LcevcDecoderApi, LcevcDecoderHandle, LcevcEventCallback, FFLCEVCContext,
    FFLCEVCFrame, LCEVC_DecodeInformation, LCEVC_PicturePlaneDesc, AVCOL_RANGE_JPEG,
    AVCOL_RANGE_MPEG,
};
use rustmpeg_util::error::{AVERROR_EXTERNAL, AVERROR_OPTION_NOT_FOUND};
use rustmpeg_util::frame::frame_color::{
    AVCOL_PRI_UNSPECIFIED, AVCOL_RANGE_UNSPECIFIED, AVCOL_SPC_UNSPECIFIED, AVCOL_TRC_UNSPECIFIED,
};
use rustmpeg_util::log::{av_log_set_callback, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_FATAL, AV_LOG_INFO, AV_LOG_QUIET, AV_LOG_TRACE, AV_LOG_WARNING};
use rustmpeg_util::opt::{AVDictionary, OptObject};
use rustmpeg_util::pixfmt::{
    av_pix_fmt_name, AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY10LE, AV_PIX_FMT_NV12, AV_PIX_FMT_NV21,
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P12LE, AV_PIX_FMT_YUV420P14LE,
    AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV422P12LE, AV_PIX_FMT_YUV422P14LE,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV444P12LE, AV_PIX_FMT_YUV444P14LE,
};
use rustmpeg_util::{AVBuffer, AVFrame, AVFrameSideData, AVRational};

// ===========================================================================
// helpers
// ===========================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

/// Locate a system tool, walking `PATH` in order and skipping this workspace's
/// own CLI shims (any binary whose `-version` mentions `rustmpeg`).
fn system_tool(name: &str) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let text = format!("{stdout}{stderr}");
        if text.contains("rustmpeg") {
            continue;
        }
        if text.contains(&format!("{name} version")) {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg_lcevcdec_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn gcc() -> String {
    let p = r"C:\msys64\ucrt64\bin\gcc.exe";
    if std::path::Path::new(p).exists() {
        return p.to_string();
    }
    "gcc".to_string()
}

/// Compile `src` with gcc and return its stdout (panic on any failure).
fn compile_and_run_c(src: &str) -> String {
    let dir = temp_dir("ch");
    let n = {
        static CTR: Mutex<u32> = Mutex::new(0);
        let mut c = CTR.lock().unwrap();
        *c += 1;
        *c
    };
    let srcp = dir.join(format!("h{n}.c"));
    let exep = dir.join(format!("h{n}.exe"));
    std::fs::write(&srcp, src).unwrap();
    let out = Command::new(gcc())
        .arg("-O2")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-o")
        .arg(&exep)
        .arg(&srcp)
        .output()
        .expect("run gcc");
    assert!(
        out.status.success(),
        "gcc failed\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let run = Command::new(&exep).output().expect("run harness");
    assert!(
        run.status.success(),
        "harness failed\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n")
}

// ===========================================================================
// C harness: map_format
// ===========================================================================

const C_MAP_FORMAT: &str = r#"
#include <stdio.h>

/* libavutil/pixfmt.h (release/9.1) — the values map_format observes. */
#define AV_PIX_FMT_YUV420P 0
#define AV_PIX_FMT_YUV422P 4
#define AV_PIX_FMT_YUV444P 5
#define AV_PIX_FMT_GRAY8 8
#define AV_PIX_FMT_NV12 23
#define AV_PIX_FMT_NV21 24
#define AV_PIX_FMT_YUV420P10LE 62
#define AV_PIX_FMT_YUV420P12LE 123
#define AV_PIX_FMT_YUV420P14LE 125
#define AV_PIX_FMT_YUV422P10LE 64
#define AV_PIX_FMT_YUV422P12LE 127
#define AV_PIX_FMT_YUV422P14LE 129
#define AV_PIX_FMT_YUV444P10LE 68
#define AV_PIX_FMT_YUV444P12LE 131
#define AV_PIX_FMT_YUV444P14LE 133
#define AV_PIX_FMT_GRAY10LE 168
#define AV_PIX_FMT_GRAY12LE 166
#define AV_PIX_FMT_GRAY14LE 181
/* native-endian aliases (little-endian host, like the C build) */
#define AV_PIX_FMT_YUV420P10 AV_PIX_FMT_YUV420P10LE
#define AV_PIX_FMT_YUV420P12 AV_PIX_FMT_YUV420P12LE
#define AV_PIX_FMT_YUV420P14 AV_PIX_FMT_YUV420P14LE
#define AV_PIX_FMT_YUV422P10 AV_PIX_FMT_YUV422P10LE
#define AV_PIX_FMT_YUV422P12 AV_PIX_FMT_YUV422P12LE
#define AV_PIX_FMT_YUV422P14 AV_PIX_FMT_YUV422P14LE
#define AV_PIX_FMT_YUV444P10 AV_PIX_FMT_YUV444P10LE
#define AV_PIX_FMT_YUV444P12 AV_PIX_FMT_YUV444P12LE
#define AV_PIX_FMT_YUV444P14 AV_PIX_FMT_YUV444P14LE
#define AV_PIX_FMT_GRAY10 AV_PIX_FMT_GRAY10LE
#define AV_PIX_FMT_GRAY12 AV_PIX_FMT_GRAY12LE
#define AV_PIX_FMT_GRAY14 AV_PIX_FMT_GRAY14LE

/* <LCEVC/lcevc_dec.h> */
typedef enum LCEVC_ColorFormat {
    LCEVC_ColorFormat_Unknown = 0,
    LCEVC_I420_8 = 1001, LCEVC_I420_10_LE = 1002, LCEVC_I420_12_LE = 1003,
    LCEVC_I420_14_LE = 1004, LCEVC_I420_16_LE = 1005,
    LCEVC_I422_8 = 1201, LCEVC_I422_10_LE = 1202, LCEVC_I422_12_LE = 1203,
    LCEVC_I422_14_LE = 1204, LCEVC_I422_16_LE = 1205,
    LCEVC_I444_8 = 1401, LCEVC_I444_10_LE = 1402, LCEVC_I444_12_LE = 1403,
    LCEVC_I444_14_LE = 1404, LCEVC_I444_16_LE = 1405,
    LCEVC_NV12_8 = 2001, LCEVC_NV21_8 = 2002, LCEVC_P010_10 = 2101,
    LCEVC_P016_16 = 2102,
    LCEVC_RGB_8 = 3001, LCEVC_BGR_8 = 3002, LCEVC_RGBA_8 = 3003,
    LCEVC_BGRA_8 = 3004, LCEVC_ARGB_8 = 3005, LCEVC_ABGR_8 = 3006,
    LCEVC_RGBA_10_2_LE = 4001,
    LCEVC_GRAY_8 = 5001, LCEVC_GRAY_10_LE = 5002, LCEVC_GRAY_12_LE = 5003,
    LCEVC_GRAY_14_LE = 5004, LCEVC_GRAY_16_LE = 5005,
} LCEVC_ColorFormat;

static LCEVC_ColorFormat map_format(int format)
{
    switch (format) {
    case AV_PIX_FMT_YUV420P: return LCEVC_I420_8;
    case AV_PIX_FMT_YUV420P10: return LCEVC_I420_10_LE;
    case AV_PIX_FMT_YUV420P12: return LCEVC_I420_12_LE;
    case AV_PIX_FMT_YUV420P14: return LCEVC_I420_14_LE;
    case AV_PIX_FMT_YUV422P: return LCEVC_I422_8;
    case AV_PIX_FMT_YUV422P10: return LCEVC_I422_10_LE;
    case AV_PIX_FMT_YUV422P12: return LCEVC_I422_12_LE;
    case AV_PIX_FMT_YUV422P14: return LCEVC_I422_14_LE;
    case AV_PIX_FMT_YUV444P: return LCEVC_I444_8;
    case AV_PIX_FMT_YUV444P10: return LCEVC_I444_10_LE;
    case AV_PIX_FMT_YUV444P12: return LCEVC_I444_12_LE;
    case AV_PIX_FMT_YUV444P14: return LCEVC_I444_14_LE;
    case AV_PIX_FMT_NV12: return LCEVC_NV12_8;
    case AV_PIX_FMT_NV21: return LCEVC_NV21_8;
    case AV_PIX_FMT_GRAY8: return LCEVC_GRAY_8;
    case AV_PIX_FMT_GRAY10LE: return LCEVC_GRAY_10_LE;
    case AV_PIX_FMT_GRAY12LE: return LCEVC_GRAY_12_LE;
    case AV_PIX_FMT_GRAY14LE: return LCEVC_GRAY_14_LE;
    }
    return LCEVC_ColorFormat_Unknown;
}

int main(void)
{
    for (int i = -1; i < 270; i++)
        printf("%d %d\n", i, (int)map_format(i));
    return 0;
}
"#;

#[test]
fn map_format_matches_c() {
    let c = compile_and_run_c(C_MAP_FORMAT);
    let mut expect = HashMap::new();
    for line in c.lines() {
        let mut it = line.split(' ');
        let fmt: i32 = it.next().unwrap().parse().unwrap();
        let lcevc: i32 = it.next().unwrap().parse().unwrap();
        expect.insert(fmt, lcevc);
    }
    assert_eq!(expect.len(), 271);
    for (fmt, want) in expect {
        assert_eq!(map_format(fmt), want, "format {fmt}");
    }
}

// ===========================================================================
// C harness: get_log_level
// ===========================================================================

const C_GET_LOG_LEVEL: &str = r#"
#include <stdio.h>
#include <limits.h>

#define AV_LOG_QUIET -8
#define AV_LOG_PANIC 0
#define AV_LOG_FATAL 8
#define AV_LOG_ERROR 16
#define AV_LOG_WARNING 24
#define AV_LOG_INFO 32
#define AV_LOG_VERBOSE 40
#define AV_LOG_DEBUG 48
#define AV_LOG_TRACE 56

#define LCEVC_LogDisabled 0
#define LCEVC_LogFatal 1
#define LCEVC_LogError 2
#define LCEVC_LogWarning 3
#define LCEVC_LogInfo 4
#define LCEVC_LogDebug 5
#define LCEVC_LogTrace 6

static int get_log_level(int level)
{
    if (level <= AV_LOG_QUIET) return LCEVC_LogDisabled;
    if (level <= AV_LOG_FATAL) return LCEVC_LogFatal;
    if (level <= AV_LOG_ERROR) return LCEVC_LogError;
    if (level <= AV_LOG_WARNING) return LCEVC_LogWarning;
    if (level <= AV_LOG_INFO) return LCEVC_LogInfo;
    if (level <= AV_LOG_DEBUG) return LCEVC_LogDebug;
    return LCEVC_LogTrace;
}

int main(void)
{
    int levels[] = { INT_MIN, -1000, -100, -9, -8, -7, -1, 0, 7, 8, 9, 15, 16, 17,
                     23, 24, 25, 31, 32, 33, 39, 40, 41, 47, 48, 49, 55, 56, 57, 100, INT_MAX };
    for (unsigned i = 0; i < sizeof(levels)/sizeof(levels[0]); i++)
        printf("%d %d\n", levels[i], get_log_level(levels[i]));
    return 0;
}
"#;

#[test]
fn get_log_level_matches_c() {
    let c = compile_and_run_c(C_GET_LOG_LEVEL);
    for line in c.lines() {
        let mut it = line.split(' ');
        let level: i32 = it.next().unwrap().parse().unwrap();
        let want: i32 = it.next().unwrap().parse().unwrap();
        assert_eq!(get_log_level(level), want, "level {level}");
    }
}

// ===========================================================================
// C harness: event_callback (sscanf + level_map + data+2)
// ===========================================================================

const C_EVENT_CALLBACK: &str = r#"
#include <stdio.h>
#include <string.h>
#include <stdarg.h>

#define AV_LOG_QUIET -8
#define AV_LOG_PANIC 0
#define AV_LOG_FATAL 8
#define AV_LOG_ERROR 16
#define AV_LOG_WARNING 24
#define AV_LOG_INFO 32
#define AV_LOG_VERBOSE 40
#define AV_LOG_DEBUG 48
#define AV_LOG_TRACE 56

#define LCEVC_LogFatal 1
#define LCEVC_LogError 2
#define LCEVC_LogWarning 3
#define LCEVC_LogInfo 4
#define LCEVC_LogDebug 5
#define LCEVC_LogTrace 6
#define LCEVC_LogLevelCount 7

static const unsigned char level_map[LCEVC_LogLevelCount] = {
    [LCEVC_LogFatal] = AV_LOG_FATAL,
    [LCEVC_LogError] = AV_LOG_ERROR,
    [LCEVC_LogWarning] = AV_LOG_WARNING,
    [LCEVC_LogInfo] = AV_LOG_INFO,
    [LCEVC_LogDebug] = AV_LOG_DEBUG,
    [LCEVC_LogTrace] = AV_LOG_TRACE,
};

static void av_log(void *logctx, int level, const char *fmt, ...)
{
    va_list ap;
    (void)logctx;
    va_start(ap, fmt);
    printf("LOG %d ", level);
    vprintf(fmt, ap);
    va_end(ap);
}

/* The C event_callback reduced to the arguments it observes
 * (event, data, size, logctx); the decoder/picture/info/logctx pointers are
 * unused by the LCEVC_Log branch. */
static void event_callback(int event, const unsigned char *data,
                           unsigned int size, void *logctx)
{
    if (event != 0) return;
    unsigned int level = 0;
    if (size < 3) return;
    int ret = sscanf((const char *)data, "%u ", &level);
    if (ret != 1 || level >= LCEVC_LogLevelCount || !level_map[level]) return;
    av_log(logctx, level_map[level], "%s\n", data + 2);
}

static const char *cases[] = {
    "5 hello", "0 zero", "7 high", "abc", "  3 spaced", "+4 plus", "-1 neg",
    "1x y", "2 two", "  5 lead", "5\ttab", "4294967295 wrap", "4294967296 wrap0",
    "6 trail", "3", "4 ",
};

int main(void)
{
    for (unsigned i = 0; i < sizeof(cases)/sizeof(cases[0]); i++) {
        printf("CASE %u size %d\n", i, (int)strlen(cases[i]));
        event_callback(0, (const unsigned char *)cases[i],
                       (unsigned int)strlen(cases[i]), NULL);
    }
    /* size < 3 boundary */
    printf("CASE short size 2\n");
    event_callback(0, (const unsigned char *)"5", 2, NULL);
    /* non-log event */
    printf("CASE event size 7\n");
    event_callback(1, (const unsigned char *)"5 hello", 7, NULL);
    return 0;
}
"#;

thread_local! {
    static CAPTURED: RefCell<Vec<(i32, String)>> = RefCell::new(Vec::new());
}

fn capture_log(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    CAPTURED.with(|c| c.borrow_mut().push((level, msg.to_string())));
}

static CAPTURE_INSTALLED: OnceLock<()> = OnceLock::new();

fn install_capture() {
    CAPTURE_INSTALLED.get_or_init(|| {
        av_log_set_callback(Some(capture_log));
    });
}

#[test]
fn event_callback_matches_c() {
    install_capture();
    let c = compile_and_run_c(C_EVENT_CALLBACK);

    let cases: [&str; 16] = [
        "5 hello", "0 zero", "7 high", "abc", "  3 spaced", "+4 plus", "-1 neg",
        "1x y", "2 two", "  5 lead", "5\ttab", "4294967295 wrap", "4294967296 wrap0",
        "6 trail", "3", "4 ",
    ];

    let mut out = String::new();
    for (i, case) in cases.iter().enumerate() {
        out.push_str(&format!("CASE {i} size {}\n", case.len()));
        CAPTURED.with(|c| c.borrow_mut().clear());
        event_callback(
            None,
            LCEVC_Log,
            LCEVC_PictureHandle::default(),
            None,
            case.as_bytes(),
            case.len() as u32,
            None,
        );
        CAPTURED.with(|c| {
            for (level, msg) in c.borrow().iter() {
                out.push_str(&format!("LOG {level} {msg}"));
            }
        });
    }
    // size < 3 boundary
    out.push_str("CASE short size 2\n");
    CAPTURED.with(|c| c.borrow_mut().clear());
    event_callback(None, LCEVC_Log, LCEVC_PictureHandle::default(), None, b"5", 2, None);
    CAPTURED.with(|c| {
        for (level, msg) in c.borrow().iter() {
            out.push_str(&format!("LOG {level} {msg}"));
        }
    });
    // non-log event
    out.push_str("CASE event size 7\n");
    CAPTURED.with(|c| c.borrow_mut().clear());
    event_callback(
        None,
        1,
        LCEVC_PictureHandle::default(),
        None,
        b"5 hello",
        7,
        None,
    );
    CAPTURED.with(|c| {
        for (level, msg) in c.borrow().iter() {
            out.push_str(&format!("LOG {level} {msg}"));
        }
    });

    assert_eq!(out, c, "event_callback transcript mismatch");
}

#[test]
fn level_map_table() {
    // The C level_map[LCEVC_LogLevelCount] designated-initializer table.
    let c = compile_and_run_c(
        r#"
#include <stdio.h>
#define AV_LOG_FATAL 8
#define AV_LOG_ERROR 16
#define AV_LOG_WARNING 24
#define AV_LOG_INFO 32
#define AV_LOG_DEBUG 48
#define AV_LOG_TRACE 56
#define LCEVC_LogFatal 1
#define LCEVC_LogError 2
#define LCEVC_LogWarning 3
#define LCEVC_LogInfo 4
#define LCEVC_LogDebug 5
#define LCEVC_LogTrace 6
#define LCEVC_LogLevelCount 7
static const unsigned char level_map[LCEVC_LogLevelCount] = {
    [LCEVC_LogFatal] = AV_LOG_FATAL,
    [LCEVC_LogError] = AV_LOG_ERROR,
    [LCEVC_LogWarning] = AV_LOG_WARNING,
    [LCEVC_LogInfo] = AV_LOG_INFO,
    [LCEVC_LogDebug] = AV_LOG_DEBUG,
    [LCEVC_LogTrace] = AV_LOG_TRACE,
};
int main(void) {
    for (int i = 0; i < LCEVC_LogLevelCount; i++) printf("%d\n", level_map[i]);
    return 0;
}
"#,
    );
    let want: Vec<i32> = c.lines().map(|l| l.parse().unwrap()).collect();
    assert_eq!(want, vec![0, 8, 16, 24, 32, 48, 56]);
    // The Rust LEVEL_MAP is the same table.
    let rust: Vec<i32> = lcevcdec::LEVEL_MAP.iter().map(|&v| i32::from(v)).collect();
    assert_eq!(rust, want);
}

// ===========================================================================
// C harness: LCEVC_DefaultPictureDesc (the liblcevc defaults)
// ===========================================================================

#[test]
fn default_picture_desc_zero_filled() {
    let mut desc = LCEVC_PictureDesc {
        width: 1,
        height: 2,
        color_format: 3,
        color_range: 4,
        color_primaries: 5,
        matrix_coefficients: 6,
        transfer_characteristics: 7,
        sample_aspect_ratio_num: 8,
        sample_aspect_ratio_den: 9,
        crop_top: 10,
        crop_bottom: 11,
        crop_left: 12,
        crop_right: 13,
        hdr_static_info: lcevcdec::LCEVC_HDRStaticInfo {
            display_primaries_x0: 1,
            ..Default::default()
        },
    };
    assert_eq!(
        lcevc_default_picture_desc(&mut desc, LCEVC_I420_8, 1920, 1080),
        LCEVC_Success
    );
    assert_eq!(desc.width, 1920);
    assert_eq!(desc.height, 1080);
    assert_eq!(desc.color_format, LCEVC_I420_8);
    // Everything else is zeroed / defaulted.
    assert_eq!(desc.color_range, 0);
    assert_eq!(desc.color_primaries, 2);
    assert_eq!(desc.matrix_coefficients, 2);
    assert_eq!(desc.transfer_characteristics, 2);
    assert_eq!(desc.sample_aspect_ratio_num, 0);
    assert_eq!(desc.sample_aspect_ratio_den, 1);
    assert_eq!(desc.crop_top, 0);
    assert_eq!(desc.crop_bottom, 0);
    assert_eq!(desc.crop_left, 0);
    assert_eq!(desc.crop_right, 0);
    assert_eq!(desc.hdr_static_info.display_primaries_x0, 0);
}

// ===========================================================================
// ff_lcevc_parse_frame — embedded fixtures + differential
// ===========================================================================

/// One LCEVC access unit fixture (the same bytes as the `lcevc_parser`
/// oracle, which are ffprobe-validated).
struct ParseFixture {
    name: &'static str,
    data: &'static str,
    /// Expected (format, base_format, width, height).
    expect: (i32, i32, i32, i32),
}

const PARSE_FIXTURES: &[ParseFixture] = &[
    ParseFixture {
        name: "global_420_8",
        data: "000001780041344080",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 1920, 1080),
    },
    ParseFixture {
        name: "depth_0_0",
        data: "000001780041220080",
        expect: (AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY8, 1280, 720),
    },
    ParseFixture {
        name: "depth_0_1",
        data: "000001780041224080",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 1280, 720),
    },
    ParseFixture {
        name: "depth_0_2",
        data: "000001780041228080",
        expect: (AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P, 1280, 720),
    },
    ParseFixture {
        name: "depth_0_3",
        data: "00000178004122c080",
        expect: (AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P, 1280, 720),
    },
    ParseFixture {
        name: "depth_1_0",
        data: "000001780041220480",
        expect: (AV_PIX_FMT_GRAY10LE, AV_PIX_FMT_GRAY10LE, 1280, 720),
    },
    ParseFixture {
        name: "depth_1_1",
        data: "000001780041224480",
        expect: (AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P10LE, 1280, 720),
    },
    ParseFixture {
        name: "depth_1_2",
        data: "000001780041228480",
        expect: (AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV422P10LE, 1280, 720),
    },
    ParseFixture {
        name: "depth_1_3",
        data: "00000178004122c480",
        expect: (AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV444P10LE, 1280, 720),
    },
    ParseFixture {
        name: "depth_2_0",
        data: "000001780041220880",
        expect: (166, 166, 1280, 720), // GRAY12LE
    },
    ParseFixture {
        name: "depth_2_1",
        data: "000001780041224880",
        expect: (123, 123, 1280, 720), // YUV420P12LE
    },
    ParseFixture {
        name: "depth_2_2",
        data: "000001780041228880",
        expect: (127, 127, 1280, 720), // YUV422P12LE
    },
    ParseFixture {
        name: "depth_2_3",
        data: "00000178004122c880",
        expect: (131, 131, 1280, 720), // YUV444P12LE
    },
    ParseFixture {
        name: "depth_3_0",
        data: "000001780041220c80",
        expect: (181, 181, 1280, 720), // GRAY14LE
    },
    ParseFixture {
        name: "depth_3_1",
        data: "000001780041224c80",
        expect: (125, 125, 1280, 720), // YUV420P14LE
    },
    ParseFixture {
        name: "depth_3_2",
        data: "000001780041228c80",
        expect: (129, 129, 1280, 720), // YUV422P14LE
    },
    ParseFixture {
        name: "depth_3_3",
        data: "00000178004122cc80",
        expect: (133, 133, 1280, 720), // YUV444P14LE
    },
    ParseFixture {
        name: "res_0",
        data: "000001780041004080",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 0, 0),
    },
    ParseFixture {
        name: "res_1",
        data: "000001780041024080",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 360, 200),
    },
    ParseFixture {
        name: "res_26",
        data: "000001780041344080",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 1920, 1080),
    },
    ParseFixture {
        name: "res_50",
        data: "000001780041644080",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 7680, 4800),
    },
    ParseFixture {
        name: "res_51",
        data: "000001780041664080",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 0, 0),
    },
    ParseFixture {
        name: "custom_dims",
        data: "0000017800e1087e40000004d2023780",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 1234, 567),
    },
    ParseFixture {
        name: "custom_all_skips",
        data: "0000017800e118fece2430aabbccccccccccccccccddeeeeeeeeff10e1036c80",
        expect: (133, 133, 4321, 876),
    },
    ParseFixture {
        name: "multi_block",
        data: "0000017a00203441224080",
        expect: (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 1280, 720),
    },
];

/// Build an `AVFrame` carrying `data` as `AV_FRAME_DATA_LCEVC` side data.
fn frame_with_lcevc(data: &[u8]) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.side_data.push(AVFrameSideData {
        type_: AV_FRAME_DATA_LCEVC,
        buf: AVBuffer::from_bytes(data),
        metadata: None,
    });
    frame
}

fn parse_frame(data: &[u8]) -> (i32, i32, i32, i32, i32) {
    let mut options: Option<AVDictionary> = None;
    let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
    let ctx = ctx.data_mut().expect("exclusive");
    let frame = frame_with_lcevc(data);
    let mut format = -1;
    let mut base_format = -1;
    let mut width = 0;
    let mut height = 0;
    let ret = ff_lcevc_parse_frame(
        ctx,
        &frame,
        &mut format,
        &mut base_format,
        &mut width,
        &mut height,
    );
    (ret, format, base_format, width, height)
}

#[test]
fn parse_frame_fixtures() {
    for f in PARSE_FIXTURES {
        let (ret, format, base_format, width, height) = parse_frame(&hex_bytes(f.data));
        assert_eq!(ret, 0, "{}: ret", f.name);
        assert_eq!(
            (format, base_format, width, height),
            f.expect,
            "{}: parse mismatch",
            f.name
        );
    }
}

/// The LCEVC parser path (ffprobe-validated) must agree with the CBS path.
#[test]
fn parse_frame_matches_parser() {
    for f in PARSE_FIXTURES {
        let data = hex_bytes(f.data);
        let mut s = rustmpeg_codecs_video::lcevc_parser::lcevc_parser_init().expect("parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_LCEVC;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let (index, pkt) =
            av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).expect("parse");
        assert_eq!(index, data.len() as i32, "{}: parser index", f.name);
        assert!(pkt.is_some(), "{}: parser packet", f.name);

        let (ret, format, _base_format, width, height) = parse_frame(&data);
        assert_eq!(ret, 0, "{}: cbs ret", f.name);
        assert_eq!(s.width, width, "{}: width vs parser", f.name);
        assert_eq!(s.height, height, "{}: height vs parser", f.name);
        assert_eq!(s.format, format, "{}: format vs parser", f.name);
    }
}

#[test]
fn parse_frame_missing_global_config() {
    // A SEQUENCE_CONFIG-only NAL: no GLOBAL_CONFIG process block -> ret 0,
    // out-parameters untouched.
    let data = hex_bytes("0000017a00207580");
    let (ret, format, base_format, width, height) = parse_frame(&data);
    assert_eq!(ret, 0);
    assert_eq!(format, -1);
    assert_eq!(base_format, -1);
    assert_eq!(width, 0);
    assert_eq!(height, 0);
}

#[test]
fn parse_frame_empty_side_data() {
    let (ret, format, base_format, width, height) = parse_frame(&[]);
    assert_eq!(ret, 0);
    assert_eq!(format, -1);
    assert_eq!(base_format, -1);
    assert_eq!(width, 0);
    assert_eq!(height, 0);
}

#[test]
fn parse_frame_garbage_no_panic() {
    // Truncated / malformed access units must not panic.
    for data in [
        "00".to_string(),
        "000001".to_string(),
        "00000178".to_string(),
        "0000017800".to_string(),
        "0000017800ff".to_string(),
        "0000017800413440".to_string(),
        "ffffffff".to_string(),
        "0000017a00c080".to_string(), // payload_size_type 6
    ] {
        let _ = parse_frame(&hex_bytes(&data));
    }
}

#[test]
fn parse_frame_fragment_reset_reuses() {
    // The fragment is reset after every call; a second parse must behave
    // identically (no stale units).
    let data = hex_bytes("000001780041344080");
    let mut options: Option<AVDictionary> = None;
    let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
    let ctx = ctx.data_mut().expect("exclusive");
    for _ in 0..3 {
        let frame = frame_with_lcevc(&data);
        let mut format = -1;
        let mut base_format = -1;
        let mut width = 0;
        let mut height = 0;
        let ret = ff_lcevc_parse_frame(
            ctx,
            &frame,
            &mut format,
            &mut base_format,
            &mut width,
            &mut height,
        );
        assert_eq!(ret, 0);
        assert_eq!((format, base_format, width, height), (0, 0, 1920, 1080));
    }
}

#[test]
fn parse_frame_no_side_data_panics() {
    // C: av_frame_get_side_data(...) is dereferenced without a NULL check.
    let mut options: Option<AVDictionary> = None;
    let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
    let ctx = ctx.data_mut().expect("exclusive");
    let frame = AVFrame::new();
    let mut format = -1;
    let mut base_format = -1;
    let mut width = 0;
    let mut height = 0;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ff_lcevc_parse_frame(
            ctx,
            &frame,
            &mut format,
            &mut base_format,
            &mut width,
            &mut height,
        )
    }));
    assert!(r.is_err(), "missing side data must panic (C NULL deref)");
}

// ===========================================================================
// Live ffprobe oracle (fixture validation via the MPEG-TS parser path)
// ===========================================================================

fn crc32_mpeg(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn ts_packet(pid: u16, pusi: bool, cc: u8, payload: &[u8]) -> Vec<u8> {
    assert!(payload.len() <= 184);
    let mut hdr = Vec::with_capacity(4);
    hdr.push(0x47);
    hdr.push((if pusi { 0x40 } else { 0x00 }) | (((pid >> 8) & 0x1F) as u8));
    hdr.push((pid & 0xFF) as u8);
    hdr.push(0x10 | (cc & 0x0F));
    let mut body = payload.to_vec();
    if body.len() < 184 {
        let af_len = 184 - body.len() - 1;
        let mut af = Vec::new();
        if af_len == 0 {
            af.push(0);
        } else {
            af.push(af_len as u8);
            af.push(0);
            af.extend(std::iter::repeat(0xFF).take(af_len - 1));
        }
        body = af.into_iter().chain(body).collect();
        hdr[3] = 0x30 | (cc & 0x0F);
    }
    assert_eq!(body.len(), 184);
    hdr.extend(body);
    hdr
}

fn psi_section(pid: u16, section: &[u8], cc: u8) -> Vec<u8> {
    let mut payload = Vec::with_capacity(section.len() + 1);
    payload.push(0);
    payload.extend_from_slice(section);
    ts_packet(pid, true, cc, &payload)
}

fn make_pat(pmt_pid: u16) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0xC1);
    body.push(0);
    body.push(0);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.extend_from_slice(&(0xE000 | pmt_pid).to_be_bytes());
    let section_length = body.len() + 4;
    let mut sec = Vec::new();
    sec.push(0x00);
    sec.extend_from_slice(&(0xB000 | section_length as u16).to_be_bytes());
    sec.extend_from_slice(&body);
    sec.extend_from_slice(&crc32_mpeg(&sec).to_be_bytes());
    psi_section(0, &sec, 0)
}

fn make_pmt(pcr_pid: u16, stream_type: u8, video_pid: u16) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0xC1);
    body.push(0);
    body.push(0);
    body.extend_from_slice(&(0xE000 | pcr_pid).to_be_bytes());
    body.extend_from_slice(&0xF000u16.to_be_bytes());
    body.push(stream_type);
    body.extend_from_slice(&(0xE000 | video_pid).to_be_bytes());
    body.extend_from_slice(&0xF000u16.to_be_bytes());
    let section_length = body.len() + 4;
    let mut sec = Vec::new();
    sec.push(0x02);
    sec.extend_from_slice(&(0xB000 | section_length as u16).to_be_bytes());
    sec.extend_from_slice(&body);
    sec.extend_from_slice(&crc32_mpeg(&sec).to_be_bytes());
    psi_section(pcr_pid, &sec, 0)
}

fn make_pes(pid: u16, data: &[u8]) -> Vec<u8> {
    let mut pes = Vec::new();
    pes.extend_from_slice(&[0x00, 0x00, 0x01]);
    pes.push(0xE0);
    pes.extend_from_slice(&0u16.to_be_bytes());
    pes.push(0x80);
    pes.push(0x00);
    pes.push(0x00);
    pes.extend_from_slice(data);
    let mut out = Vec::new();
    let mut cc = 0u8;
    let mut first = true;
    for chunk in pes.chunks(184) {
        out.extend_from_slice(&ts_packet(pid, first, cc, chunk));
        first = false;
        cc = (cc + 1) & 0x0F;
    }
    out
}

fn mux_ts(es: &[u8]) -> Vec<u8> {
    let pmt_pid = 0x100u16;
    let video_pid = 0x101u16;
    let mut out = Vec::new();
    out.extend_from_slice(&make_pat(pmt_pid));
    out.extend_from_slice(&make_pmt(pmt_pid, 0x36, video_pid));
    out.extend_from_slice(&make_pes(video_pid, es));
    out
}

#[test]
fn live_ffprobe_fixtures() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("ffprobe not found on PATH; skipping live oracle");
        return;
    };
    let dir = temp_dir("ts");
    for f in PARSE_FIXTURES.iter().take(8) {
        let es = hex_bytes(f.data);
        let ts = mux_ts(&es);
        let path = dir.join(format!("{}.ts", f.name));
        std::fs::write(&path, &ts).unwrap();
        let out = Command::new(&ffprobe)
            .args([
                "-v", "error",
                "-show_entries", "stream=width,height,pix_fmt",
                "-of", "default=nw=1",
            ])
            .arg(&path)
            .output()
            .unwrap_or_else(|e| panic!("ffprobe: {e}"));
        assert!(
            out.status.success(),
            "ffprobe failed for {}: {}",
            f.name,
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout);
        let mut map = HashMap::new();
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                map.insert(k.trim(), v.trim());
            }
        }
        let width: i32 = map.get("width").and_then(|v| v.parse().ok()).unwrap_or(0);
        let height: i32 = map.get("height").and_then(|v| v.parse().ok()).unwrap_or(0);
        let pix_fmt = map.get("pix_fmt").copied().unwrap_or("none");
        assert_eq!(width, f.expect.2, "{}: ffprobe width", f.name);
        assert_eq!(height, f.expect.3, "{}: ffprobe height", f.name);
        let want_name = av_pix_fmt_name(f.expect.0).unwrap_or("none");
        assert_eq!(pix_fmt, want_name, "{}: ffprobe pix_fmt", f.name);
    }
}

// ===========================================================================
// Options / AVClass
// ===========================================================================

#[test]
fn context_class_introspection() {
    let class = lcevcdec::lcevcdec_context_class();
    assert_eq!(class.class_name, "liblcevc_dec");
    assert_eq!(class.category, rustmpeg_util::opt::class_category::DECODER);
    assert_eq!(class.version, rustmpeg_util::version::LIBAVUTIL_VERSION_INT);
    let names: Vec<&str> = class.option.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "passthrough_mode",
            "disable",
            "allow",
            "force",
            "scale",
            "allow_dithering",
            "highlight_residuals",
            "threads",
            "pipeline"
        ]
    );
    let pp = &class.option[0];
    assert_eq!(pp.type_, rustmpeg_util::opt::AVOptionType::INT);
    assert_eq!(pp.default_val, rustmpeg_util::opt::OptDefaultValue::Int(0));
    assert_eq!(pp.min, -1.0);
    assert_eq!(pp.max, 2.0);
    assert_eq!(pp.unit.as_deref(), Some("passthrough_mode"));
    assert_eq!(
        pp.flags,
        rustmpeg_util::opt::AV_OPT_FLAG_VIDEO_PARAM | rustmpeg_util::opt::AV_OPT_FLAG_DECODING_PARAM
    );
    for (i, v) in [-1, 0, 1, 2].iter().enumerate() {
        assert_eq!(class.option[i + 1].type_, rustmpeg_util::opt::AVOptionType::CONST);
        assert_eq!(
            class.option[i + 1].default_val,
            rustmpeg_util::opt::OptDefaultValue::Int(*v)
        );
        assert_eq!(class.option[i + 1].unit.as_deref(), Some("passthrough_mode"));
    }
    assert_eq!(class.option[5].default_val, rustmpeg_util::opt::OptDefaultValue::Int(1));
    assert_eq!(class.option[6].default_val, rustmpeg_util::opt::OptDefaultValue::Int(0));
    assert_eq!(class.option[7].default_val, rustmpeg_util::opt::OptDefaultValue::Int(1));
    assert_eq!(class.option[7].min, 0.0);
    assert_eq!(class.option[7].max, i32::MAX as f64);
    assert_eq!(class.option[8].type_, rustmpeg_util::opt::AVOptionType::STRING);
    assert_eq!(
        class.option[8].default_val,
        rustmpeg_util::opt::OptDefaultValue::Str(None)
    );
}

#[test]
fn alloc_defaults() {
    let mut options: Option<AVDictionary> = None;
    let ctx = ff_lcevc_alloc(&mut options, AV_LOG_DEBUG).expect("alloc");
    let ctx = ctx.data();
    assert_eq!(ctx.initialized, FF_LCEVCDEC_UNINIT);
    assert_eq!(ctx.loglevel, AV_LOG_DEBUG);
    assert_eq!(ctx.passthrough_mode, 0);
    assert_eq!(ctx.allow_dithering, 1);
    assert_eq!(ctx.highlight_residuals, 0);
    assert_eq!(ctx.threads, 1);
    assert!(ctx.pipeline.is_none());
    assert!(ctx.decoder.is_none());
    assert!(ctx.cbc.is_some());
    assert!(ctx.frame_pool.is_some());
    assert!(ctx.class.is_some());
    assert_eq!(ctx.last_pts, 0);
    assert_eq!(ctx.frag.nb_units, 0);
}

#[test]
fn alloc_with_dict() {
    let mut options: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(
        &mut options,
        Some("passthrough_mode"),
        Some("force"),
        0,
    )
    .unwrap();
    rustmpeg_util::opt::av_dict_set(&mut options, Some("threads"), Some("4"), 0).unwrap();
    rustmpeg_util::opt::av_dict_set(&mut options, Some("allow_dithering"), Some("0"), 0).unwrap();
    rustmpeg_util::opt::av_dict_set(
        &mut options,
        Some("highlight_residuals"),
        Some("1"),
        0,
    )
    .unwrap();
    rustmpeg_util::opt::av_dict_set(&mut options, Some("pipeline"), Some("cpu"), 0).unwrap();
    let ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
    let ctx = ctx.data();
    assert_eq!(ctx.passthrough_mode, 1);
    assert_eq!(ctx.threads, 4);
    assert_eq!(ctx.allow_dithering, 0);
    assert_eq!(ctx.highlight_residuals, 1);
    assert_eq!(ctx.pipeline.as_deref(), Some("cpu"));
    // applied entries are removed from the dictionary
    assert!(options.is_none());
}

#[test]
fn alloc_unknown_option() {
    let mut options: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(&mut options, Some("bogus"), Some("1"), 0).unwrap();
    let ret = ff_lcevc_alloc(&mut options, 0);
    assert_eq!(ret, Err(AVERROR_OPTION_NOT_FOUND));
    // the unknown entry is left in the dictionary
    assert!(options.is_some());
}

#[test]
fn alloc_bad_option_value() {
    let mut options: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(&mut options, Some("threads"), Some("-1"), 0).unwrap();
    assert!(ff_lcevc_alloc(&mut options, 0).is_err());
    let mut options: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(&mut options, Some("passthrough_mode"), Some("9"), 0).unwrap();
    assert!(ff_lcevc_alloc(&mut options, 0).is_err());
}

#[test]
fn alloc_negative_loglevel() {
    let mut options: Option<AVDictionary> = None;
    let ctx = ff_lcevc_alloc(&mut options, AV_LOG_QUIET).expect("alloc");
    assert_eq!(ctx.data().loglevel, AV_LOG_QUIET);
}

// ===========================================================================
// Mock decoder — the external-library boundary
// ===========================================================================

#[derive(Default)]
struct MockState {
    calls: Vec<String>,
    config_string: Option<i32>,
    config_int: Option<i32>,
    config_bool: Option<i32>,
    init: Option<i32>,
    flush: Option<i32>,
    sync: Option<i32>,
    send_enh: Option<i32>,
    send_base: Option<i32>,
    send_picture: Option<i32>,
    set_user_data: Option<i32>,
    free_picture: Option<i32>,
    skip: Option<i32>,
    alloc: Option<Result<LCEVC_PictureHandle, i32>>,
    alloc_desc: Option<LCEVC_PictureDesc>,
    alloc_planes: Option<Vec<LCEVC_PicturePlaneDesc>>,
    /// The first `alloc_picture_external` call (the base frame).
    first_alloc_desc: Option<LCEVC_PictureDesc>,
    first_alloc_planes: Option<Vec<LCEVC_PicturePlaneDesc>>,
    next_handle: u64,
    user_data: HashMap<u64, Option<Arc<AVFrame>>>,
    picture_desc: HashMap<u64, LCEVC_PictureDesc>,
    receive_picture: VecDeque<Result<(LCEVC_PictureHandle, LCEVC_DecodeInformation), i32>>,
    receive_base: VecDeque<Result<LCEVC_PictureHandle, i32>>,
    peek: Option<Result<LCEVC_PictureDesc, i32>>,
}

#[derive(Clone, Default)]
struct MockDecoder(Arc<Mutex<MockState>>);

impl MockDecoder {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(MockState::default())))
    }
    fn state(&self) -> std::sync::MutexGuard<'_, MockState> {
        self.0.lock().unwrap()
    }
}

impl LcevcDecoderApi for MockDecoder {
    fn configure_decoder_string(&mut self, name: &str, _val: &str) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("config_string:{name}"));
        s.config_string.unwrap_or(LCEVC_Success)
    }
    fn configure_decoder_int(&mut self, name: &str, _val: i32) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("config_int:{name}"));
        s.config_int.unwrap_or(LCEVC_Success)
    }
    fn configure_decoder_bool(&mut self, name: &str, _val: bool) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("config_bool:{name}"));
        s.config_bool.unwrap_or(LCEVC_Success)
    }
    fn configure_decoder_int_array(&mut self, name: &str, _arr: &[i32]) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("config_int_array:{name}"));
        LCEVC_Success
    }
    fn set_decoder_event_callback(&mut self, cb: Option<LcevcEventCallback>) {
        let mut s = self.state();
        s.calls.push(format!("set_event_callback:{}", cb.is_some()));
        // Exercise the callback once (the log bridge is covered by the C
        // harness test; here we only check it does not panic).
        if let Some(mut cb) = cb {
            cb(LCEVC_Log, b"5 hello");
        }
    }
    fn initialize_decoder(&mut self) -> i32 {
        let mut s = self.state();
        s.calls.push("initialize".to_string());
        s.init.unwrap_or(LCEVC_Success)
    }
    fn flush_decoder(&mut self) -> i32 {
        let mut s = self.state();
        s.calls.push("flush".to_string());
        s.flush.unwrap_or(LCEVC_Success)
    }
    fn synchronize_decoder(&mut self, drop_pending: bool) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("sync:{drop_pending}"));
        s.sync.unwrap_or(LCEVC_Success)
    }
    fn send_decoder_enhancement_data(&mut self, timestamp: u64, data: &[u8]) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("send_enh:{}:{}", timestamp, data.len()));
        s.send_enh.unwrap_or(LCEVC_Success)
    }
    fn alloc_picture_external(
        &mut self,
        desc: &LCEVC_PictureDesc,
        planes: &[LCEVC_PicturePlaneDesc],
    ) -> Result<LCEVC_PictureHandle, i32> {
        let mut s = self.state();
        s.calls.push(format!("alloc_picture:{}x{}", desc.width, desc.height));
        if s.first_alloc_desc.is_none() {
            s.first_alloc_desc = Some(*desc);
            s.first_alloc_planes = Some(planes.to_vec());
        }
        s.alloc_desc = Some(*desc);
        s.alloc_planes = Some(planes.to_vec());
        if let Some(r) = &s.alloc {
            return *r;
        }
        let h = LCEVC_PictureHandle(s.next_handle);
        s.next_handle += 1;
        Ok(h)
    }
    fn set_picture_user_data(
        &mut self,
        picture: LCEVC_PictureHandle,
        user_data: Option<Arc<AVFrame>>,
    ) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("set_user_data:{}", picture.0));
        s.user_data.insert(picture.0, user_data);
        s.set_user_data.unwrap_or(LCEVC_Success)
    }
    fn send_decoder_base(
        &mut self,
        timestamp: u64,
        picture: LCEVC_PictureHandle,
        timeout_us: u32,
        _user_data: Option<Arc<AVFrame>>,
    ) -> i32 {
        let mut s = self.state();
        s.calls.push(format!(
            "send_base:{}:{}:{}",
            timestamp, picture.0, timeout_us
        ));
        s.send_base.unwrap_or(LCEVC_Success)
    }
    fn peek_decoder_picture_desc(&mut self, timestamp: u64) -> Result<LCEVC_PictureDesc, i32> {
        let mut s = self.state();
        s.calls.push(format!("peek:{}", timestamp));
        match &s.peek {
            Some(r) => *r,
            None => Ok(s.alloc_desc.unwrap_or_default()),
        }
    }
    fn send_decoder_picture(&mut self, picture: LCEVC_PictureHandle) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("send_picture:{}", picture.0));
        s.send_picture.unwrap_or(LCEVC_Success)
    }
    fn receive_decoder_picture(
        &mut self,
    ) -> Result<(LCEVC_PictureHandle, LCEVC_DecodeInformation), i32> {
        let mut s = self.state();
        s.calls.push("receive_picture".to_string());
        match s.receive_picture.pop_front() {
            Some(r) => r,
            None => Err(lcevcdec::LCEVC_Again),
        }
    }
    fn receive_decoder_base(&mut self) -> Result<LCEVC_PictureHandle, i32> {
        let mut s = self.state();
        s.calls.push("receive_base".to_string());
        match s.receive_base.pop_front() {
            Some(r) => r,
            None => Err(lcevcdec::LCEVC_Again),
        }
    }
    fn get_picture_user_data(&mut self, picture: LCEVC_PictureHandle) -> Option<Arc<AVFrame>> {
        let mut s = self.state();
        s.calls.push(format!("get_user_data:{}", picture.0));
        s.user_data.get(&picture.0).cloned().flatten()
    }
    fn get_picture_desc(&mut self, picture: LCEVC_PictureHandle) -> Result<LCEVC_PictureDesc, i32> {
        let mut s = self.state();
        s.calls.push(format!("get_desc:{}", picture.0));
        Ok(s.picture_desc.get(&picture.0).copied().unwrap_or_default())
    }
    fn free_picture(&mut self, picture: LCEVC_PictureHandle) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("free_picture:{}", picture.0));
        s.free_picture.unwrap_or(LCEVC_Success)
    }
    fn skip_decoder(&mut self, timestamp: u64) -> i32 {
        let mut s = self.state();
        s.calls.push(format!("skip:{}", timestamp));
        s.skip.unwrap_or(LCEVC_Success)
    }
}

/// Install `mock` as the decoder factory; returns the shared handle.
fn install_mock(mock: &MockDecoder) -> MockDecoder {
    let m = mock.clone();
    lcevc_set_decoder_factory(Some(Box::new(move || {
        Some(LcevcDecoderHandle::new(Box::new(m.clone())))
    })));
    mock.clone()
}

fn reset_mock_factory() {
    lcevc_set_decoder_factory(None);
}

/// A context with the mock decoder installed and `initialized` forced to
/// `FF_LCEVCDEC_INIT` (the data path, bypassing `lcevc_init`).
fn context_with_decoder(mock: &MockDecoder) -> AVRefStructContext {
    let mut options: Option<AVDictionary> = None;
    let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
    let c = ctx.data_mut().expect("exclusive");
    c.decoder = Some(LcevcDecoderHandle::new(Box::new(mock.clone())));
    c.initialized = FF_LCEVCDEC_INIT;
    AVRefStructContext(ctx)
}

struct AVRefStructContext(AVRefStruct<FFLCEVCContext>);

impl std::ops::Deref for AVRefStructContext {
    type Target = AVRefStruct<FFLCEVCContext>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// A frame context whose enhanced frame is allocated (what `get_buffer2`
/// would have produced in decode.c) — required by `alloc_enhanced_frame`.
fn frame_ctx_with_enhanced(width: i32, height: i32, format: i32) -> FFLCEVCFrame {
    let mut f = FFLCEVCFrame::default();
    let mut frame = AVFrame::new();
    frame.width = width;
    frame.height = height;
    frame.format = format;
    f.frame = Some(frame);
    f
}

/// An input frame carrying LCEVC side data with the given dimensions.
fn input_frame(data: &[u8], width: i32, height: i32) -> AVFrame {
    let mut frame = frame_with_lcevc(data);
    frame.format = AV_PIX_FMT_YUV420P;
    frame.width = width;
    frame.height = height;
    frame.linesize = [width, width / 2, width / 2, 0, 0, 0, 0, 0];
    frame
}

/// Make the mock's peek return a desc that matches neither the enhanced
/// frame nor the base, forcing the "Output picture does not match the
/// enhancement data" path (SkipDecoder + SynchronizeDecoder + flush).
fn set_peek_mismatch(mock: &MockDecoder) {
    let mut peek = LCEVC_PictureDesc::default();
    peek.width = 1;
    peek.height = 1;
    peek.color_format = LCEVC_I420_8;
    mock.state().peek = Some(Ok(peek));
}

#[test]
fn create_decoder_default_is_none() {
    reset_mock_factory();
    assert!(lcevc_create_decoder().is_none());
}

#[test]
fn init_configuration_sequence() {
    let mock = MockDecoder::new();
    {
        // The peek returns the base desc (64x64) -> "Passing the base
        // picture through" -> lcevc_send_frame returns 1 -> 0 (no receive).
        let mut peek = LCEVC_PictureDesc::default();
        peek.width = 64;
        peek.height = 64;
        peek.color_format = LCEVC_I420_8;
        mock.state().peek = Some(Ok(peek));
    }
    install_mock(&mock);
    let mut options: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(&mut options, Some("pipeline"), Some("cpu"), 0).unwrap();
    let mut ctx = ff_lcevc_alloc(&mut options, AV_LOG_DEBUG).expect("alloc");
    // The enhanced frame context (1920x1080) and the base input (64x64).
    let mut frame_ctx = frame_ctx_with_enhanced(1920, 1080, AV_PIX_FMT_YUV420P);
    let mut frame = input_frame(&hex_bytes("000001780041344080"), 64, 64);
    let ret = ff_lcevc_process(None, ctx.data_mut().unwrap(), &mut frame_ctx, &mut frame);
    assert_eq!(ret, 0);
    let c = ctx.data();
    assert_eq!(c.initialized, FF_LCEVCDEC_INIT);
    assert!(c.decoder.is_some());
    drop(c);
    let calls = mock.state().calls.clone();
    assert!(calls.iter().any(|c| c == "config_string:pipeline"), "{calls:?}");
    assert!(calls.iter().any(|c| c == "config_int:log_level"), "{calls:?}");
    assert!(calls.iter().any(|c| c == "config_int:threads"), "{calls:?}");
    assert!(calls.iter().any(|c| c == "config_int:passthrough_mode"), "{calls:?}");
    assert!(calls.iter().any(|c| c == "config_bool:allow_dithering"), "{calls:?}");
    assert!(calls.iter().any(|c| c == "config_bool:highlight_residuals"), "{calls:?}");
    assert!(calls.iter().any(|c| c == "config_int_array:events"), "{calls:?}");
    assert!(calls.iter().any(|c| c.starts_with("set_event_callback:true")), "{calls:?}");
    assert!(calls.iter().any(|c| c == "initialize"), "{calls:?}");
    reset_mock_factory();
}

#[test]
fn init_failure_paths() {
    // initialize_decoder fails
    let mock = MockDecoder::new();
    mock.state().init = Some(lcevcdec::LCEVC_Error);
    install_mock(&mock);
    let mut options: Option<AVDictionary> = None;
    let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    let ret = ff_lcevc_process(None, ctx.data_mut().unwrap(), &mut frame_ctx, &mut frame);
    assert_eq!(ret, AVERROR_EXTERNAL);
    assert_eq!(ctx.data().initialized, FF_LCEVCDEC_FAIL);
    assert!(ctx.data().decoder.is_none());
    reset_mock_factory();

    // threads configuration fails
    let mock = MockDecoder::new();
    mock.state().config_int = Some(lcevcdec::LCEVC_Error);
    install_mock(&mock);
    let mut options: Option<AVDictionary> = None;
    let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    let ret = ff_lcevc_process(None, ctx.data_mut().unwrap(), &mut frame_ctx, &mut frame);
    assert_eq!(ret, AVERROR_EXTERNAL);
    assert_eq!(ctx.data().initialized, FF_LCEVCDEC_FAIL);
    reset_mock_factory();

    // pipeline configuration fails
    let mock = MockDecoder::new();
    mock.state().config_string = Some(lcevcdec::LCEVC_Error);
    install_mock(&mock);
    let mut options: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(&mut options, Some("pipeline"), Some("cpu"), 0).unwrap();
    let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    let ret = ff_lcevc_process(None, ctx.data_mut().unwrap(), &mut frame_ctx, &mut frame);
    assert_eq!(ret, AVERROR_EXTERNAL);
    assert_eq!(ctx.data().initialized, FF_LCEVCDEC_FAIL);
    reset_mock_factory();
}

#[test]
fn send_frame_passthrough_modes() {
    // passthrough_mode == 1: lcevc_send_frame returns 1 immediately.
    let mock = MockDecoder::new();
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    c.passthrough_mode = 1;
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, 0);
    // No decoder calls at all.
    assert!(mock.state().calls.is_empty(), "{:?}", mock.state().calls);
    // The LCEVC side data is NOT removed on the passthrough path.
    assert!(!frame.side_data.is_empty());
    drop(c);

    // No side data: returns 1.
    let mock = MockDecoder::new();
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = AVFrame::new();
    frame.format = AV_PIX_FMT_YUV420P;
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, 0);
    assert!(mock.state().calls.is_empty());
    drop(c);

    // Unknown format: returns 1.
    let mock = MockDecoder::new();
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = 1; // YUYV422, not mapped
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, 0);
    assert!(mock.state().calls.is_empty());
    drop(c);
}

#[test]
fn send_frame_error_paths() {
    // send_enhancement_data fails
    let mock = MockDecoder::new();
    mock.state().send_enh = Some(lcevcdec::LCEVC_Error);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, AVERROR_EXTERNAL);
    assert_eq!(c.last_pts, 1);
    drop(c);

    // alloc_picture_external fails
    let mock = MockDecoder::new();
    mock.state().alloc = Some(Err(lcevcdec::LCEVC_Error));
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, AVERROR_EXTERNAL);
    assert_eq!(c.last_pts, 1);
    drop(c);

    // set_picture_user_data fails
    let mock = MockDecoder::new();
    mock.state().set_user_data = Some(lcevcdec::LCEVC_Error);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, AVERROR_EXTERNAL);
    assert_eq!(c.last_pts, 1);
    drop(c);

    // send_decoder_base fails
    let mock = MockDecoder::new();
    mock.state().send_base = Some(lcevcdec::LCEVC_Error);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, AVERROR_EXTERNAL);
    assert_eq!(c.last_pts, 1);
    drop(c);

    // send_decoder_picture fails
    let mock = MockDecoder::new();
    mock.state().send_picture = Some(lcevcdec::LCEVC_Error);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut frame = input_frame(&hex_bytes("000001780041344080"), 64, 64);
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, AVERROR_EXTERNAL);
    assert_eq!(c.last_pts, 1);
    drop(c);
}

#[test]
fn send_frame_success_sequence() {
    let mock = MockDecoder::new();
    {
        // The peek returns a desc that matches neither the enhanced frame
        // (1920x1080) nor the base (64x64) -> "Output picture does not match
        // the enhancement data" -> AVERROR_INVALIDDATA + SkipDecoder +
        // SynchronizeDecoder + flush.
        let mut peek = LCEVC_PictureDesc::default();
        peek.width = 1280;
        peek.height = 720;
        peek.color_format = LCEVC_I420_8;
        mock.state().peek = Some(Ok(peek));
    }
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(1920, 1080, AV_PIX_FMT_YUV420P);
    let mut frame = input_frame(&hex_bytes("000001780041344080"), 64, 64);
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    assert_eq!(c.last_pts, 1);
    let calls = mock.state().calls.clone();
    assert!(calls.iter().any(|x| x.starts_with("send_enh:0:")), "{calls:?}");
    assert!(calls.iter().any(|x| x.starts_with("alloc_picture:64x64")), "{calls:?}");
    assert!(calls.iter().any(|x| x.starts_with("set_user_data:")), "{calls:?}");
    assert!(calls.iter().any(|x| x.starts_with("send_base:0:0:4294967295")), "{calls:?}");
    assert!(calls.iter().any(|x| x.starts_with("alloc_picture:1920x1080")), "{calls:?}");
    assert!(calls.iter().any(|x| x.starts_with("send_picture:")), "{calls:?}");
    assert!(calls.iter().any(|x| x == "skip:0"), "{calls:?}");
    assert!(calls.iter().any(|x| x == "sync:false"), "{calls:?}");
    drop(c);
}

#[test]
fn send_frame_passthrough_base_match() {
    let mock = MockDecoder::new();
    {
        // The peek returns the base desc (64x64) -> "Passing the base
        // picture through" -> lcevc_send_frame returns 1 -> 0.
        let mut peek = LCEVC_PictureDesc::default();
        peek.width = 64;
        peek.height = 64;
        peek.color_format = LCEVC_I420_8;
        mock.state().peek = Some(Ok(peek));
    }
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(1920, 1080, AV_PIX_FMT_YUV420P);
    let mut frame = input_frame(&hex_bytes("000001780041344080"), 64, 64);
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, 0);
    assert_eq!(c.last_pts, 1);
    let calls = mock.state().calls.clone();
    assert!(calls.iter().any(|x| x.starts_with("send_picture:")), "{calls:?}");
    assert!(!calls.iter().any(|x| x == "skip:0"), "{calls:?}");
    drop(c);
}

#[test]
fn generate_output_field_writes() {
    let mock = MockDecoder::new();
    {
        let mut s = mock.state();
        // The enhanced picture desc: 1920x1080 with crop 1/2/3/4, SAR 5/6,
        // full range, BT709 primaries, BT601 matrix, PQ transfer.
        let mut desc = LCEVC_PictureDesc::default();
        desc.width = 1920;
        desc.height = 1080;
        desc.color_format = LCEVC_I420_8;
        desc.crop_top = 1;
        desc.crop_bottom = 2;
        desc.crop_left = 3;
        desc.crop_right = 4;
        desc.sample_aspect_ratio_num = 5;
        desc.sample_aspect_ratio_den = 6;
        desc.color_range = lcevcdec::LCEVC_ColorRange_Full;
        desc.color_primaries = 1;
        desc.matrix_coefficients = 5;
        desc.transfer_characteristics = 16;
        let handle = LCEVC_PictureHandle(7);
        s.picture_desc.insert(handle.0, desc);
        s.receive_picture.push_back(Ok((
            handle,
            LCEVC_DecodeInformation {
                timestamp: 42,
                has_base: true,
                has_enhancement: true,
                skipped: false,
                enhanced: true,
                base_width: 64,
                base_height: 64,
                base_bitdepth: 8,
                base_user_data: None,
            },
        )));
    }
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(1920, 1080, AV_PIX_FMT_YUV420P);
    let mut out = AVFrame::new();
    out.width = 999;
    out.height = 999;
    let ret = lcevcdec::generate_output(&mut c, &mut frame_ctx, &mut out);
    assert_eq!(ret, 0);
    assert_eq!(out.width, 1920 + 3 + 4);
    assert_eq!(out.height, 1080 + 1 + 2);
    assert_eq!(out.crop_top, 1);
    assert_eq!(out.crop_bottom, 2);
    assert_eq!(out.crop_left, 3);
    assert_eq!(out.crop_right, 4);
    assert_eq!(out.sample_aspect_ratio, AVRational::new(5, 6));
    assert_eq!(out.color_range, AVCOL_RANGE_JPEG);
    assert_eq!(out.color_primaries, 1);
    assert_eq!(out.colorspace, 5);
    assert_eq!(out.color_trc, 16);
    // The enhanced frame context was moved out.
    assert!(frame_ctx.frame.is_none());
    let calls = mock.state().calls.clone();
    assert!(calls.iter().any(|x| x == "receive_picture"), "{calls:?}");
    assert!(calls.iter().any(|x| x == "get_desc:7"), "{calls:?}");
    assert!(calls.iter().any(|x| x == "free_picture:7"), "{calls:?}");
    drop(c);
}

#[test]
fn generate_output_copies_base_props() {
    let mock = MockDecoder::new();
    {
        let mut s = mock.state();
        let mut desc = LCEVC_PictureDesc::default();
        desc.width = 64;
        desc.height = 64;
        let handle = LCEVC_PictureHandle(1);
        s.picture_desc.insert(handle.0, desc);
        // The base frame whose properties must be copied into the output.
        let mut base = AVFrame::new();
        base.pts = 12345;
        base.pkt_dts = 12344;
        base.time_base = AVRational::new(1, 25);
        base.sample_aspect_ratio = AVRational::new(10, 11);
        base.color_range = AVCOL_RANGE_MPEG;
        base.color_primaries = AVCOL_PRI_UNSPECIFIED;
        base.colorspace = AVCOL_SPC_UNSPECIFIED;
        base.color_trc = AVCOL_TRC_UNSPECIFIED;
        rustmpeg_util::opt::av_dict_set(&mut base.metadata, Some("key"), Some("value"), 0).unwrap();
        s.receive_picture.push_back(Ok((
            handle,
            LCEVC_DecodeInformation {
                timestamp: 1,
                has_base: true,
                has_enhancement: false,
                skipped: false,
                enhanced: false,
                base_width: 64,
                base_height: 64,
                base_bitdepth: 8,
                base_user_data: Some(Arc::new(base)),
            },
        )));
    }
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut out = AVFrame::new();
    let ret = lcevcdec::generate_output(&mut c, &mut frame_ctx, &mut out);
    assert_eq!(ret, 0);
    // Properties copied from the base frame.
    assert_eq!(out.pts, 12345);
    assert_eq!(out.pkt_dts, 12344);
    assert_eq!(out.time_base, AVRational::new(1, 25));
    assert_eq!(out.metadata.as_ref().unwrap().get("key", None, 0).unwrap().value.as_deref(), Some("value"));
    // ...then overwritten by the descriptor (SAR 0/1, range unspecified).
    assert_eq!(out.sample_aspect_ratio, AVRational::new(0, 1));
    assert_eq!(out.color_range, AVCOL_RANGE_UNSPECIFIED);
    drop(c);
}

#[test]
fn generate_output_receive_again_then_success() {
    let mock = MockDecoder::new();
    {
        let mut s = mock.state();
        let mut desc = LCEVC_PictureDesc::default();
        desc.width = 64;
        desc.height = 64;
        let handle = LCEVC_PictureHandle(2);
        s.picture_desc.insert(handle.0, desc);
        s.receive_picture.push_back(Err(lcevcdec::LCEVC_Again));
        s.receive_picture.push_back(Ok((
            handle,
            LCEVC_DecodeInformation::default(),
        )));
    }
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut out = AVFrame::new();
    let ret = lcevcdec::generate_output(&mut c, &mut frame_ctx, &mut out);
    assert_eq!(ret, 0);
    let calls = mock.state().calls.clone();
    let receives = calls.iter().filter(|x| *x == "receive_picture").count();
    assert_eq!(receives, 2, "{calls:?}");
    drop(c);
}

#[test]
fn generate_output_receive_error() {
    let mock = MockDecoder::new();
    mock.state().receive_picture.push_back(Err(lcevcdec::LCEVC_Error));
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut out = AVFrame::new();
    let ret = lcevcdec::generate_output(&mut c, &mut frame_ctx, &mut out);
    assert_eq!(ret, AVERROR_EXTERNAL);
    drop(c);
}

#[test]
fn generate_output_get_desc_error() {
    let mock = MockDecoder::new();
    {
        let mut s = mock.state();
        s.receive_picture.push_back(Ok((
            LCEVC_PictureHandle(3),
            LCEVC_DecodeInformation::default(),
        )));
    }
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut out = AVFrame::new();
    let ret = lcevcdec::generate_output(&mut c, &mut frame_ctx, &mut out);
    assert_eq!(ret, 0);
    assert!(mock.state().calls.iter().any(|x| x == "free_picture:3"));
    drop(c);
}

#[test]
fn flush_pictures_loop() {
    let mock = MockDecoder::new();
    {
        let mut s = mock.state();
        // receive_base: Ok, Ok, Again.
        s.receive_base.push_back(Ok(LCEVC_PictureHandle(10)));
        s.receive_base.push_back(Ok(LCEVC_PictureHandle(11)));
        s.user_data.insert(10, None);
        s.user_data.insert(11, None);
    }
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let ret = lcevcdec::ff_lcevc_flush(&mut c);
    assert_eq!(ret, 0);
    let calls = mock.state().calls.clone();
    let receives = calls.iter().filter(|x| *x == "receive_base").count();
    assert_eq!(receives, 3, "{calls:?}");
    assert!(calls.iter().any(|x| x == "get_user_data:10"), "{calls:?}");
    assert!(calls.iter().any(|x| x == "get_user_data:11"), "{calls:?}");
    assert!(calls.iter().any(|x| x == "free_picture:10"), "{calls:?}");
    assert!(calls.iter().any(|x| x == "free_picture:11"), "{calls:?}");
    drop(c);
}

#[test]
fn flush_pictures_receive_error() {
    let mock = MockDecoder::new();
    mock.state().receive_base.push_back(Err(lcevcdec::LCEVC_Error));
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let ret = lcevcdec::ff_lcevc_flush(&mut c);
    // ff_lcevc_flush logs and returns () — the error is swallowed.
    assert_eq!(ret, ());
    drop(c);
}

#[test]
fn flush_decoder_error_logs() {
    let mock = MockDecoder::new();
    mock.state().flush = Some(lcevcdec::LCEVC_Error);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    // Must not panic; the C logs "Failed to flush LCEVC decoder".
    lcevcdec::ff_lcevc_flush(&mut c);
    drop(c);
}

#[test]
fn flush_uninitialized_noop() {
    let mock = MockDecoder::new();
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    c.initialized = FF_LCEVCDEC_UNINIT;
    lcevcdec::ff_lcevc_flush(&mut c);
    assert!(mock.state().calls.is_empty());
    drop(c);
}

#[test]
fn skip_decoder_on_mismatch() {
    // "Output picture does not match the enhancement data" path: the C
    // calls LCEVC_SkipDecoder + SynchronizeDecoder + flush_pictures.
    let mock = MockDecoder::new();
    set_peek_mismatch(&mock);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut frame = input_frame(&hex_bytes("000001780041344080"), 64, 64);
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    let calls = mock.state().calls.clone();
    assert!(calls.iter().any(|x| x == "skip:0"), "{calls:?}");
    assert!(calls.iter().any(|x| x == "sync:false"), "{calls:?}");
    drop(c);
}

#[test]
fn plane_descriptors() {
    // alloc_base_frame builds 4 plane descriptors from the frame.
    let mock = MockDecoder::new();
    set_peek_mismatch(&mock);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    frame.width = 64;
    frame.height = 64;
    frame.linesize = [64, 32, 32, 0, 0, 0, 0, 0];
    // Allocate plane buffers so the descriptors are non-null.
    frame.buf[0] = Some(AVBuffer::new(64 * 64));
    frame.buf[1] = Some(AVBuffer::new(32 * 32));
    frame.buf[2] = Some(AVBuffer::new(32 * 32));
    let _ = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    let s = mock.state();
    let planes = s.first_alloc_planes.as_ref().expect("planes");
    assert_eq!(planes.len(), 4);
    assert!(!planes[0].first_sample.is_null());
    assert!(!planes[1].first_sample.is_null());
    assert!(!planes[2].first_sample.is_null());
    assert!(planes[3].first_sample.is_null());
    assert_eq!(planes[0].row_byte_stride, 64);
    assert_eq!(planes[1].row_byte_stride, 32);
    assert_eq!(planes[2].row_byte_stride, 32);
    assert_eq!(planes[3].row_byte_stride, 0);
    // The base desc is the cropped frame dims.
    let desc = s.first_alloc_desc.expect("desc");
    assert_eq!(desc.width, 64);
    assert_eq!(desc.height, 64);
    assert_eq!(desc.color_format, LCEVC_I420_8);
    drop(s);
    drop(c);
}

#[test]
fn alloc_base_frame_crop() {
    let mock = MockDecoder::new();
    set_peek_mismatch(&mock);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    frame.width = 64;
    frame.height = 64;
    frame.crop_left = 4;
    frame.crop_right = 4;
    frame.crop_top = 2;
    frame.crop_bottom = 2;
    frame.linesize = [64, 32, 32, 0, 0, 0, 0, 0];
    frame.buf[0] = Some(AVBuffer::new(64 * 64));
    frame.buf[1] = Some(AVBuffer::new(32 * 32));
    frame.buf[2] = Some(AVBuffer::new(32 * 32));
    let _ = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    let s = mock.state();
    let desc = s.first_alloc_desc.expect("desc");
    assert_eq!(desc.width, 64 - 4 - 4);
    assert_eq!(desc.height, 64 - 2 - 2);
    assert_eq!(desc.crop_left, 4);
    assert_eq!(desc.crop_right, 4);
    assert_eq!(desc.crop_top, 2);
    assert_eq!(desc.crop_bottom, 2);
    drop(s);
    drop(c);
}

#[test]
fn alloc_base_frame_color_metadata() {
    let mock = MockDecoder::new();
    set_peek_mismatch(&mock);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    frame.width = 64;
    frame.height = 64;
    frame.sample_aspect_ratio = AVRational::new(10, 11);
    frame.color_range = AVCOL_RANGE_JPEG;
    frame.color_primaries = 1;
    frame.colorspace = 5;
    frame.color_trc = 16;
    frame.linesize = [64, 32, 32, 0, 0, 0, 0, 0];
    frame.buf[0] = Some(AVBuffer::new(64 * 64));
    frame.buf[1] = Some(AVBuffer::new(32 * 32));
    frame.buf[2] = Some(AVBuffer::new(32 * 32));
    let _ = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    let s = mock.state();
    let desc = s.first_alloc_desc.expect("desc");
    assert_eq!(desc.sample_aspect_ratio_num, 10);
    assert_eq!(desc.sample_aspect_ratio_den, 11);
    assert_eq!(desc.color_range, lcevcdec::LCEVC_ColorRange_Full);
    assert_eq!(desc.color_primaries, 1);
    assert_eq!(desc.matrix_coefficients, 5);
    assert_eq!(desc.transfer_characteristics, 16);
    drop(s);
    drop(c);

    // MPEG range -> Limited.
    let mock = MockDecoder::new();
    set_peek_mismatch(&mock);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    frame.width = 64;
    frame.height = 64;
    frame.color_range = AVCOL_RANGE_MPEG;
    frame.linesize = [64, 32, 32, 0, 0, 0, 0, 0];
    frame.buf[0] = Some(AVBuffer::new(64 * 64));
    frame.buf[1] = Some(AVBuffer::new(32 * 32));
    frame.buf[2] = Some(AVBuffer::new(32 * 32));
    let _ = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    let s = mock.state();
    assert_eq!(s.first_alloc_desc.expect("desc").color_range, lcevcdec::LCEVC_ColorRange_Limited);
    drop(s);
    drop(c);

    // Unspecified range -> Unknown.
    let mock = MockDecoder::new();
    set_peek_mismatch(&mock);
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    let mut frame_ctx = frame_ctx_with_enhanced(64, 64, AV_PIX_FMT_YUV420P);
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    frame.width = 64;
    frame.height = 64;
    frame.color_range = AVCOL_RANGE_UNSPECIFIED;
    frame.linesize = [64, 32, 32, 0, 0, 0, 0, 0];
    frame.buf[0] = Some(AVBuffer::new(64 * 64));
    frame.buf[1] = Some(AVBuffer::new(32 * 32));
    frame.buf[2] = Some(AVBuffer::new(32 * 32));
    let _ = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    let s = mock.state();
    assert_eq!(s.first_alloc_desc.expect("desc").color_range, lcevcdec::LCEVC_ColorRange_Unknown);
    drop(s);
    drop(c);
}

#[test]
fn last_pts_passthrough_does_not_increment() {
    // The C early `return 1` (passthrough / no side data / unknown format)
    // does NOT reach the `end:` label, so last_pts is unchanged.
    let mock = MockDecoder::new();
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    c.passthrough_mode = 1;
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    frame.format = AV_PIX_FMT_YUV420P;
    assert_eq!(c.last_pts, 0);
    let _ = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(c.last_pts, 0);
    let _ = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(c.last_pts, 0);
    drop(c);
}

#[test]
fn fail_state_short_circuits() {
    let mock = MockDecoder::new();
    let ctx = context_with_decoder(&mock);
    let mut c = ctx.0.data_mut().unwrap();
    c.initialized = FF_LCEVCDEC_FAIL;
    let mut frame_ctx = FFLCEVCFrame::default();
    let mut frame = frame_with_lcevc(&hex_bytes("000001780041344080"));
    let ret = ff_lcevc_process(None, &mut c, &mut frame_ctx, &mut frame);
    assert_eq!(ret, 0);
    assert!(mock.state().calls.is_empty());
    drop(c);
}

// ===========================================================================
// map_format / get_log_level spot checks (the C harness covers the rest)
// ===========================================================================

#[test]
fn map_format_spot() {
    assert_eq!(map_format(AV_PIX_FMT_YUV420P), LCEVC_I420_8);
    assert_eq!(map_format(AV_PIX_FMT_NV12), LCEVC_NV12_8);
    assert_eq!(map_format(AV_PIX_FMT_NV21), LCEVC_NV21_8);
    assert_eq!(map_format(AV_PIX_FMT_GRAY8), LCEVC_GRAY_8);
    assert_eq!(map_format(-1), LCEVC_ColorFormat_Unknown);
    assert_eq!(map_format(0x7FFF_FFFF), LCEVC_ColorFormat_Unknown);
}

#[test]
fn log_level_constants() {
    assert_eq!(lcevcdec::get_log_level(AV_LOG_QUIET), LCEVC_LogDisabled);
    assert_eq!(lcevcdec::get_log_level(AV_LOG_FATAL), LCEVC_LogFatal);
    assert_eq!(lcevcdec::get_log_level(AV_LOG_ERROR), LCEVC_LogError);
    assert_eq!(lcevcdec::get_log_level(AV_LOG_WARNING), LCEVC_LogWarning);
    assert_eq!(lcevcdec::get_log_level(AV_LOG_INFO), LCEVC_LogInfo);
    assert_eq!(lcevcdec::get_log_level(AV_LOG_DEBUG), LCEVC_LogDebug);
    assert_eq!(lcevcdec::get_log_level(AV_LOG_TRACE), LCEVC_LogTrace);
    assert_eq!(LCEVC_LogLevelCount, 7);
}
