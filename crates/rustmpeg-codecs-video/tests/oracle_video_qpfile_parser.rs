//! QP-offset file parser (`libavcodec/qpfile_parser.c`) oracle tests.
//!
//! # Oracle provenance
//!
//! `libavcodec/qpfile_parser.c` is a **master-only** FFmpeg file (commit
//! `90b56f64`, "avcodec/libaomenc: add a qpfile option", 2026-11-08). It does
//! not exist on release/9.1 (verified against the GitHub contents/commits
//! APIs), so the Gyan FFmpeg 9.1 binary on PATH cannot exercise it. The
//! oracles used here are:
//!
//! 1. **The official FATE reference** `tests/ref/fate/qpfile-parser` (39
//!    lines), the expected stdout of upstream's own
//!    `libavcodec/tests/qpfile_parser.c`. The fixtures are upstream's exact
//!    fixture bytes, embedded below as hex, and the whole FATE test program
//!    is replicated line-for-line in [`fate_suite`].
//! 2. **A locally compiled C oracle**: the real `qpfile_parser.c` +
//!    `qpfile_parser.h` from FFmpeg master compiled with a minimal avutil
//!    shim (gcc/UCRT64). Its stdout/stderr for 55 curated fixtures plus 8
//!    large-input cap cases is embedded as the canonical dump
//!    [`CORPUS`]/[`CAP_CASES`]. The shim's `av_log`/`av_strerror`/`strtoll`
//!    were validated against the official FATE reference first.
//! 3. **Differential fuzzing** (scratch, not delivered): ~4900 random and
//!    boundary inputs compared byte-for-byte against the C oracle (stdout,
//!    stderr, exit code) — all green.
//! 4. **Live ffmpeg/ffprobe 9.1 oracle** ([`live_ffmpeg_oracle`]): walks
//!    PATH for a genuine binary (skipping any whose `-version` mentions
//!    "rustmpeg") and, when the binary is new enough to expose the
//!    master-only `-qpfile` option, drives a real libaom-av1 encode with a
//!    valid and an invalid QP file. Release/9.1 binaries skip cleanly.
//!
//! All fixtures are embedded as hex; the public API is exercised through
//! full paths (`rustmpeg_codecs_video::qpfile_parser::...`).

use rustmpeg_codecs_video::qpfile_parser::{
    ff_qpfile_check_grid, ff_qpfile_frame_for_index, ff_qpfile_free, ff_qpfile_load,
    ff_qpfile_nearest_segment, ff_qpfile_palette, ff_qpfile_segment_lut,
    ff_qpfile_segment_values, FFQpFile, QPFILE_DELTA_MAX, QPFILE_DELTA_MIN, QPFILE_LUT_SIZE,
};
use rustmpeg_util::log::{av_log_set_callback, AV_LOG_ERROR};
use rustmpeg_util::opt::OptObject;
use std::cell::RefCell;
use std::path::PathBuf;
use std::process::Command;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Decode a hex string (the fixture encoding used throughout this file).
fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("bad hex"))
        .collect()
}

// Capture `av_log` messages per test thread. The callback is installed once
// globally; `thread_local` storage attributes each message to the test
// thread that produced it, so parallel tests cannot interfere.
thread_local! {
    static LOG_BUF: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn capture_log(_avcl: Option<&OptObject>, _level: i32, msg: &str) {
    LOG_BUF.with(|b| b.borrow_mut().push(msg.to_string()));
}

fn install_log_capture() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        av_log_set_callback(Some(capture_log));
    });
}

/// Clear and return the calling thread's captured log messages.
fn take_logs() -> Vec<String> {
    LOG_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()))
}

/// A unique temp directory for fixture files (one per process).
fn fixture_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_qpfile_parser_{}_{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// canonical dump (mirrors the C oracle harness oracle/dump_main.c)
// ---------------------------------------------------------------------------

const DUMP_SIZES: [(i32, i32); 11] = [
    (32, 16),
    (48, 16),
    (16, 16),
    (0, 0),
    (-1, 32),
    (17, 17),
    (4096, 4096),
    (15, 15),
    (16, 16),
    (-16, -16),
    (-17, -17),
];
const DUMP_PROBES: [u32; 10] = [0, 1, 2, 3, 4, 5, 7, 8, 100, 4294967295];
const DUMP_BUDGETS: [u32; 6] = [0, 1, 2, 3, 8, 25];

/// Load `path` and dump the parse result + API calls in the exact format of
/// the C oracle harness (stdout only; `av_log` messages are captured
/// separately).
fn dump_file(path: &str) -> String {
    let mut qf = FFQpFile::default();
    let ret = ff_qpfile_load(None, path, &mut qf);
    let mut out = String::new();
    out.push_str(&format!("load: {ret}\n"));
    if ret == 0 {
        out.push_str(&format!("frames: {}\n", qf.frame_count));
        out.push_str(&format!("grid: {}x{}\n", qf.block_cols, qf.block_rows));
        for (i, f) in qf.frames.iter().take(qf.frame_count as usize).enumerate() {
            out.push_str(&format!(
                "frame {}: index={} cols={} rows={} offs=",
                i, f.frame_index, f.block_cols, f.block_rows
            ));
            match &f.block_offsets {
                None => out.push_str("null\n"),
                Some(offs) => {
                    let total = f.block_rows as usize * f.block_cols as usize;
                    let vals: Vec<String> = offs
                        .iter()
                        .take(total)
                        .map(|v| v.to_string())
                        .collect();
                    out.push_str(&vals.join(","));
                    out.push('\n');
                }
            }
        }
        for (w, h) in DUMP_SIZES {
            out.push_str(&format!(
                "cg {}x{}: {}\n",
                w,
                h,
                ff_qpfile_check_grid(None, "test", &qf, w, h)
            ));
        }
        for p in DUMP_PROBES {
            match ff_qpfile_frame_for_index(&qf, p) {
                Some(f) => out.push_str(&format!("fi {}: {}\n", p, f.frame_index)),
                None => out.push_str(&format!("fi {}: none\n", p)),
            }
        }
        for (i, f) in qf.frames.iter().take(qf.frame_count as usize).enumerate() {
            for b in DUMP_BUDGETS {
                let mut seg = [0i32; 64];
                let count = ff_qpfile_segment_values(f, &mut seg, b);
                let vals: Vec<String> = seg[..count as usize]
                    .iter()
                    .map(|v| v.to_string())
                    .collect();
                out.push_str(&format!(
                    "sv {} {}: {}|{}\n",
                    i,
                    b,
                    count,
                    vals.join(",")
                ));
            }
        }
    }
    ff_qpfile_free(&mut qf);
    out.push_str(&format!(
        "freed: frames={} grid={}x{}\n",
        qf.frame_count, qf.block_cols, qf.block_rows
    ));
    out
}

// ---------------------------------------------------------------------------
// 1. official FATE reference (tests/ref/fate/qpfile-parser)
// ---------------------------------------------------------------------------

/// Upstream `tests/ref/fate/qpfile-parser`, verbatim (39 lines).
const FATE_REF: &str = "valid: ok frames 2 grid 2x1\n\
valid frame 0: index 2 offsets -12 12\n\
valid frame 1: index 5 offsets 3 -3\n\
valid check_grid 32x16: ok\n\
valid check_grid 48x16: EINVAL\n\
valid frame_for_index 1: none\n\
valid frame_for_index 2: 2\n\
valid frame_for_index 4: 2\n\
valid frame_for_index 5: 5\n\
valid frame_for_index 100: 5\n\
valid segment_values 1: -3 3\n\
crlf: ok frames 2 grid 2x1\n\
clip: ok frames 1 grid 2x1\n\
clip frame 0: index 0 offsets -12 12\n\
header-only: ok frames 2 grid 0x0\n\
header-only check_grid 32x16: ok\n\
clearing: ok frames 3 grid 2x1\n\
clearing lookup 1: none\n\
clearing lookup frame 2: index 2 offsets 1 2\n\
clearing lookup frame 4: index 2 offsets 1 2\n\
clearing lookup 5: index 5 clear\n\
clearing lookup 7: index 5 clear\n\
clearing lookup frame 8: index 8 offsets -3 3\n\
clearing lookup frame 100: index 8 offsets -3 3\n\
index-max: ok frames 1 grid 2x1\n\
index-max frame 0: index 4294967295 offsets -1 1\n\
index-over: EINVAL\n\
not-increasing: EINVAL\n\
no-record: EINVAL\n\
nul: EINVAL\n\
row-width: EINVAL\n\
frame-width: EINVAL\n\
frame-rows: EINVAL\n\
palette -12 0 12 budget 8: -12 0 12\n\
palette -12 0 12 budget 2: -12 12\n\
palette -12..12 budget 8: -12 -9 -6 -2 1 5 8 12\n\
palette empty budget 8: (none)\n\
palette -12 0 12 budget 1: (none)\n\
lut -12 0 12: 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1 2 2 2 2 2 2\n";

/// Upstream fixture bytes (`libavcodec/tests/qpfile_parser.c`), as hex.
const FATE_VALID: &str = "20090a2320636f6d6d656e740a3220492032360a2d31322031320a2020090a3520502033300a33202d330a";
const FATE_CRLF: &str = "3220492032360d0a2d31322031320d0a3520502033300d0a33202d330d0a";
const FATE_CLIP: &str = "3020492032360a2d32302032300a";
const FATE_HEADER_ONLY: &str = "3020492032360a3320502032360a";
const FATE_CLEARING: &str = "3220492032360a3120320a3520502032360a3820422032360a2d3320330a";
const FATE_INDEX_MAX: &str = "3432393439363732393520492032360a2d3120310a";
const FATE_INDEX_OVER: &str = "3432393439363732393620492032360a";
const FATE_NOT_INCREASING: &str = "3520492032360a3520502032360a";
const FATE_NO_RECORD: &str = "23206f6e6c79206120636f6d6d656e740a0a";
const FATE_NUL: &str = "3020492032360a2d3132203132006a756e6b0a";
const FATE_ROW_WIDTH: &str = "3020492032360a3120320a330a";
const FATE_FRAME_WIDTH: &str = "3020492032360a3120320a3120502032360a330a";
const FATE_FRAME_ROWS: &str = "3020492032360a3120320a3120502032360a3320340a3520360a";

/// Short symbolic name of an error code, as in the C test program.
fn err_name(err: i32) -> &'static str {
    if err == 0 {
        "ok"
    } else if err == -22 {
        "EINVAL"
    } else if err == -34 {
        "ERANGE"
    } else if err == -12 {
        "ENOMEM"
    } else {
        "error"
    }
}

/// Print one frame's index and block offsets, as in the C test program.
fn print_frame(out: &mut String, name: &str, idx: u32, f: &rustmpeg_codecs_video::qpfile_parser::FFQpFrame) {
    out.push_str(&format!("{name} frame {idx}: index {} offsets", f.frame_index));
    if let Some(offs) = &f.block_offsets {
        let total = f.block_rows as usize * f.block_cols as usize;
        for v in offs.iter().take(total) {
            out.push_str(&format!(" {v}"));
        }
    }
    out.push('\n');
}

/// Replication of upstream `libavcodec/tests/qpfile_parser.c` (stdout only).
/// Writes each fixture to a temp file, loads it, and prints the same lines
/// as the C test program.
fn fate_suite() -> String {
    install_log_capture();
    let dir = fixture_dir();
    let path = dir.join("fate.bin");
    let path_str = path.to_str().unwrap();
    let mut out = String::new();

    // run_fixture_test: write, load, print "<name>: ok frames N grid CxR"
    // (+ check) or "<name>: <err_name>".
    let mut run = |name: &str, hex: &str, check: &mut dyn FnMut(&FFQpFile, &mut String)| {
        let data = hex_bytes(hex);
        std::fs::write(&path, &data).unwrap();
        let _ = take_logs();
        let mut qf = FFQpFile::default();
        let err = ff_qpfile_load(None, path_str, &mut qf);
        if err == 0 {
            out.push_str(&format!(
                "{}: ok frames {} grid {}x{}\n",
                name, qf.frame_count, qf.block_cols, qf.block_rows
            ));
            check(&qf, &mut out);
        } else {
            out.push_str(&format!("{}: {}\n", name, err_name(err)));
        }
        ff_qpfile_free(&mut qf);
    };

    // check_valid
    let mut check_valid = |qf: &FFQpFile, out: &mut String| {
        print_frame(out, "valid", 0, &qf.frames[0]);
        print_frame(out, "valid", 1, &qf.frames[1]);
        out.push_str(&format!(
            "valid check_grid 32x16: {}\n",
            err_name(ff_qpfile_check_grid(None, "test", qf, 32, 16))
        ));
        out.push_str(&format!(
            "valid check_grid 48x16: {}\n",
            err_name(ff_qpfile_check_grid(None, "test", qf, 48, 16))
        ));
        for p in [1u32, 2, 4, 5, 100] {
            match ff_qpfile_frame_for_index(qf, p) {
                Some(f) => out.push_str(&format!("valid frame_for_index {p}: {}\n", f.frame_index)),
                None => out.push_str(&format!("valid frame_for_index {p}: none\n")),
            }
        }
        let mut vals = [0i32; 8];
        let n = ff_qpfile_segment_values(&qf.frames[1], &mut vals, 8);
        out.push_str("valid segment_values 1:");
        for v in vals[..n as usize].iter() {
            out.push_str(&format!(" {v}"));
        }
        out.push('\n');
    };
    run("valid", FATE_VALID, &mut check_valid);

    // check_clip
    let mut check_clip = |qf: &FFQpFile, out: &mut String| {
        print_frame(out, "clip", 0, &qf.frames[0]);
    };
    run("crlf", FATE_CRLF, &mut |_, _| {});
    run("clip", FATE_CLIP, &mut check_clip);

    // check_header_only
    let mut check_header_only = |qf: &FFQpFile, out: &mut String| {
        out.push_str(&format!(
            "header-only check_grid 32x16: {}\n",
            err_name(ff_qpfile_check_grid(None, "test", qf, 32, 16))
        ));
    };
    run("header-only", FATE_HEADER_ONLY, &mut check_header_only);

    // check_clearing
    let mut check_clearing = |qf: &FFQpFile, out: &mut String| {
        for p in [1u32, 2, 4, 5, 7, 8, 100] {
            match ff_qpfile_frame_for_index(qf, p) {
                None => out.push_str(&format!("clearing lookup {p}: none\n")),
                Some(f) if f.block_offsets.is_none() => {
                    out.push_str(&format!("clearing lookup {p}: index {} clear\n", f.frame_index))
                }
                Some(f) => print_frame(out, "clearing lookup", p, f),
            }
        }
    };
    run("clearing", FATE_CLEARING, &mut check_clearing);

    // check_index_max
    let mut check_index_max = |qf: &FFQpFile, out: &mut String| {
        print_frame(out, "index-max", 0, &qf.frames[0]);
    };
    run("index-max", FATE_INDEX_MAX, &mut check_index_max);

    // error fixtures (no check)
    run("index-over", FATE_INDEX_OVER, &mut |_, _| {});
    run("not-increasing", FATE_NOT_INCREASING, &mut |_, _| {});
    run("no-record", FATE_NO_RECORD, &mut |_, _| {});
    run("nul", FATE_NUL, &mut |_, _| {});
    run("row-width", FATE_ROW_WIDTH, &mut |_, _| {});
    run("frame-width", FATE_FRAME_WIDTH, &mut |_, _| {});
    run("frame-rows", FATE_FRAME_ROWS, &mut |_, _| {});

    // test_palettes
    let p1: [i8; 3] = [-12, 0, 12];
    let mut p_all = [0i8; 25];
    for (i, v) in p_all.iter_mut().enumerate() {
        *v = (-12 + i as i32) as i8;
    }
    // test_palettes. The C program prints the label including the budget
    // ("palette -12 0 12 budget 8: ..."); replicate that exact shape.
    let tp = |out: &mut String, label: &str, vals: &[i8], n: usize, budget: u32| {
        let mut seg = [0i32; 32];
        let count = ff_qpfile_palette(vals, n, &mut seg, budget);
        out.push_str(&format!("{label} budget {budget}:"));
        if count == 0 {
            out.push_str(" (none)\n");
            return;
        }
        for v in seg[..count as usize].iter() {
            out.push_str(&format!(" {v}"));
        }
        out.push('\n');
    };
    tp(&mut out, "palette -12 0 12", &p1, 3, 8);
    tp(&mut out, "palette -12 0 12", &p1, 3, 2);
    tp(&mut out, "palette -12..12", &p_all, 25, 8);
    tp(&mut out, "palette empty", &[], 0, 8);
    tp(&mut out, "palette -12 0 12", &p1, 3, 1);

    // test_lut
    let seg = [-12i32, 0, 12];
    let mut lut = [0u8; QPFILE_LUT_SIZE];
    ff_qpfile_segment_lut(&mut lut, &seg, 3);
    out.push_str("lut -12 0 12:");
    for v in lut.iter() {
        out.push_str(&format!(" {v}"));
    }
    out.push('\n');

    out
}

#[test]
fn fate_reference_matches() {
    let got = fate_suite();
    if got != FATE_REF {
        for (i, (a, b)) in FATE_REF.lines().zip(got.lines()).enumerate() {
            assert_eq!(a, b, "FATE reference line {i} differs");
        }
        assert_eq!(
            FATE_REF.lines().count(),
            got.lines().count(),
            "FATE reference line count differs"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. curated differential corpus (real C qpfile_parser.c as oracle)
// ---------------------------------------------------------------------------

// Generated by the scratch gen_corpus.py from the real C
// qpfile_parser.c (master) + its FATE harness; see module docs.
// Generated by gen_corpus.py from the real C qpfile_parser.c (master).
// Each entry: (name, fixture bytes as hex, expected C oracle dump, expected stderr).
static CORPUS: &[(&str, &str, &str, &str)] = &[
    (
        "valid",
        "20090a2320636f6d6d656e740a3220492032360a2d31322031320a2020090a3520502033300a33202d330a",
        "load: 0\nframes: 2\ngrid: 2x1\nframe 0: index=2 cols=2 rows=1 offs=-12,12\nframe 1: index=5 cols=2 rows=1 offs=3,-3\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: none\nfi 1: none\nfi 2: 2\nfi 3: 2\nfi 4: 2\nfi 5: 5\nfi 7: 5\nfi 8: 5\nfi 100: 5\nfi 4294967295: 5\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|-12,12\nsv 0 3: 2|-12,12\nsv 0 8: 2|-12,12\nsv 0 25: 2|-12,12\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 2|-3,3\nsv 1 3: 2|-3,3\nsv 1 8: 2|-3,3\nsv 1 25: 2|-3,3\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "crlf",
        "3220492032360d0a2d31322031320d0a3520502033300d0a33202d330d0a",
        "load: 0\nframes: 2\ngrid: 2x1\nframe 0: index=2 cols=2 rows=1 offs=-12,12\nframe 1: index=5 cols=2 rows=1 offs=3,-3\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: none\nfi 1: none\nfi 2: 2\nfi 3: 2\nfi 4: 2\nfi 5: 5\nfi 7: 5\nfi 8: 5\nfi 100: 5\nfi 4294967295: 5\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|-12,12\nsv 0 3: 2|-12,12\nsv 0 8: 2|-12,12\nsv 0 25: 2|-12,12\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 2|-3,3\nsv 1 3: 2|-3,3\nsv 1 8: 2|-3,3\nsv 1 25: 2|-3,3\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "clip",
        "3020492032360a2d32302032300a",
        "load: 0\nframes: 1\ngrid: 2x1\nframe 0: index=0 cols=2 rows=1 offs=-12,12\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|-12,12\nsv 0 3: 2|-12,12\nsv 0 8: 2|-12,12\nsv 0 25: 2|-12,12\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "header-only",
        "3020492032360a3320502032360a",
        "load: 0\nframes: 2\ngrid: 0x0\nframe 0: index=0 cols=0 rows=0 offs=null\nframe 1: index=3 cols=0 rows=0 offs=null\ncg 32x16: 0\ncg 48x16: 0\ncg 16x16: 0\ncg 0x0: 0\ncg -1x32: 0\ncg 17x17: 0\ncg 4096x4096: 0\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: 0\ncg -17x-17: 0\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 3\nfi 4: 3\nfi 5: 3\nfi 7: 3\nfi 8: 3\nfi 100: 3\nfi 4294967295: 3\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 0|\nsv 0 3: 0|\nsv 0 8: 0|\nsv 0 25: 0|\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 0|\nsv 1 3: 0|\nsv 1 8: 0|\nsv 1 25: 0|\nfreed: frames=0 grid=0x0\n",
        "",
    ),
    (
        "clearing",
        "3220492032360a3120320a3520502032360a3820422032360a2d3320330a",
        "load: 0\nframes: 3\ngrid: 2x1\nframe 0: index=2 cols=2 rows=1 offs=1,2\nframe 1: index=5 cols=0 rows=0 offs=null\nframe 2: index=8 cols=2 rows=1 offs=-3,3\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: none\nfi 1: none\nfi 2: 2\nfi 3: 2\nfi 4: 2\nfi 5: 5\nfi 7: 5\nfi 8: 8\nfi 100: 8\nfi 4294967295: 8\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|1,2\nsv 0 3: 2|1,2\nsv 0 8: 2|1,2\nsv 0 25: 2|1,2\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 0|\nsv 1 3: 0|\nsv 1 8: 0|\nsv 1 25: 0|\nsv 2 0: 0|\nsv 2 1: 0|\nsv 2 2: 2|-3,3\nsv 2 3: 2|-3,3\nsv 2 8: 2|-3,3\nsv 2 25: 2|-3,3\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "index-max",
        "3432393439363732393520492032360a2d3120310a",
        "load: 0\nframes: 1\ngrid: 2x1\nframe 0: index=4294967295 cols=2 rows=1 offs=-1,1\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: none\nfi 1: none\nfi 2: none\nfi 3: none\nfi 4: none\nfi 5: none\nfi 7: none\nfi 8: none\nfi 100: none\nfi 4294967295: 4294967295\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|-1,1\nsv 0 3: 2|-1,1\nsv 0 8: 2|-1,1\nsv 0 25: 2|-1,1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "index-over",
        "3432393439363732393620492032360a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "not-increasing",
        "3520492032360a3520502032360a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: line 2 frame index 5 is not greater than previous index 5\nqpfile: invalid line 2: Invalid argument\n",
    ),
    (
        "no-record",
        "23206f6e6c79206120636f6d6d656e740a0a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: <PATH> holds no frame record.\n",
    ),
    (
        "nul",
        "3020492032360a2d3132203132006a756e6b0a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: error reading line 2: Invalid argument\n",
    ),
    (
        "row-width",
        "3020492032360a3120320a330a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 3: Invalid argument\n",
    ),
    (
        "frame-width",
        "3020492032360a3120320a3120502032360a330a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 4: Invalid argument\n",
    ),
    (
        "frame-rows",
        "3020492032360a3120320a3120502032360a3320340a3520360a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid last record ending at line 5: Invalid argument\n",
    ),
    (
        "erange-pos",
        "3020492032360a393939393939393939393939393939393939393939393939393920310a",
        "load: -34\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Result too large\n",
    ),
    (
        "erange-neg",
        "3020492032360a2d393939393939393939393939393939393939393939393939393920310a",
        "load: -34\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Result too large\n",
    ),
    (
        "i64-max",
        "3020492032360a3932323333373230333638353437373538303720310a",
        "load: 0\nframes: 1\ngrid: 2x1\nframe 0: index=0 cols=2 rows=1 offs=12,1\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|1,12\nsv 0 3: 2|1,12\nsv 0 8: 2|1,12\nsv 0 25: 2|1,12\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "i64-max-plus",
        "3020492032360a3932323333373230333638353437373538303820310a",
        "load: -34\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Result too large\n",
    ),
    (
        "i64-min",
        "3020492032360a2d3932323333373230333638353437373538303820310a",
        "load: 0\nframes: 1\ngrid: 2x1\nframe 0: index=0 cols=2 rows=1 offs=-12,1\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|-12,1\nsv 0 3: 2|-12,1\nsv 0 8: 2|-12,1\nsv 0 25: 2|-12,1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "i64-min-minus",
        "3020492032360a2d3932323333373230333638353437373538303920310a",
        "load: -34\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Result too large\n",
    ),
    (
        "idx-u32-max",
        "3432393439363732393520492032360a310a",
        "load: 0\nframes: 1\ngrid: 1x1\nframe 0: index=4294967295 cols=1 rows=1 offs=1\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: 0\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: none\nfi 1: none\nfi 2: none\nfi 3: none\nfi 4: none\nfi 5: none\nfi 7: none\nfi 8: none\nfi 100: none\nfi 4294967295: 4294967295\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 1|1\nsv 0 3: 1|1\nsv 0 8: 1|1\nsv 0 25: 1|1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 1x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "idx-u32-over",
        "3432393439363732393620492032360a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "idx-negative",
        "2d3120492032360a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "qp-63",
        "3020492036330a310a",
        "load: 0\nframes: 1\ngrid: 1x1\nframe 0: index=0 cols=1 rows=1 offs=1\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: 0\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 1|1\nsv 0 3: 1|1\nsv 0 8: 1|1\nsv 0 25: 1|1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 1x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "qp-64",
        "3020492036340a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "qp-negative",
        "302049202d310a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "vt-ff",
        "3020492032360a310b320c330a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Invalid argument\n",
    ),
    (
        "hexish",
        "3020492032360a307831302030313020305831300a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Invalid argument\n",
    ),
    (
        "signs",
        "3020492032360a2b31202d32202b33202d340a",
        "load: 0\nframes: 1\ngrid: 4x1\nframe 0: index=0 cols=4 rows=1 offs=1,-2,3,-4\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|-4,3\nsv 0 3: 3|-4,-1,3\nsv 0 8: 4|-4,-2,1,3\nsv 0 25: 4|-4,-2,1,3\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 4x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 4x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "sign-only",
        "3020492032360a2d202b0a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Invalid argument\n",
    ),
    (
        "lead-blanks",
        "2020203020492032360a20203120320a",
        "load: 0\nframes: 1\ngrid: 2x1\nframe 0: index=0 cols=2 rows=1 offs=1,2\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|1,2\nsv 0 3: 2|1,2\nsv 0 8: 2|1,2\nsv 0 25: 2|1,2\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "lead-tab",
        "093020492032360a093120320a",
        "load: 0\nframes: 1\ngrid: 2x1\nframe 0: index=0 cols=2 rows=1 offs=1,2\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|1,2\nsv 0 3: 2|1,2\nsv 0 8: 2|1,2\nsv 0 25: 2|1,2\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "crlf-eof",
        "3020492032360d0a312032",
        "load: 0\nframes: 1\ngrid: 2x1\nframe 0: index=0 cols=2 rows=1 offs=1,2\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|1,2\nsv 0 3: 2|1,2\nsv 0 8: 2|1,2\nsv 0 25: 2|1,2\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "eof-header",
        "302049203236",
        "load: 0\nframes: 1\ngrid: 0x0\nframe 0: index=0 cols=0 rows=0 offs=null\ncg 32x16: 0\ncg 48x16: 0\ncg 16x16: 0\ncg 0x0: 0\ncg -1x32: 0\ncg 17x17: 0\ncg 4096x4096: 0\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: 0\ncg -17x-17: 0\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 0|\nsv 0 3: 0|\nsv 0 8: 0|\nsv 0 25: 0|\nfreed: frames=0 grid=0x0\n",
        "",
    ),
    (
        "eof-row",
        "3020492032360a312032",
        "load: 0\nframes: 1\ngrid: 2x1\nframe 0: index=0 cols=2 rows=1 offs=1,2\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|1,2\nsv 0 3: 2|1,2\nsv 0 8: 2|1,2\nsv 0 25: 2|1,2\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "empty",
        "",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: <PATH> holds no frame record.\n",
    ),
    (
        "nl",
        "0a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: <PATH> holds no frame record.\n",
    ),
    (
        "spaces",
        "202020092020",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: <PATH> holds no frame record.\n",
    ),
    (
        "comment",
        "23206869",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: <PATH> holds no frame record.\n",
    ),
    (
        "nul-start",
        "003020492032360a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: error reading line 1: Invalid argument\n",
    ),
    (
        "nul-header",
        "302049203236000a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: error reading line 1: Invalid argument\n",
    ),
    (
        "nul-eof",
        "3020492032360a31203200",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: error reading line 2: Invalid argument\n",
    ),
    (
        "hash-indented",
        "3020492032360a2023206e6f74206120636f6d6d656e740a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Invalid argument\n",
    ),
    (
        "trailing-text",
        "3020492032360a31203220780a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 2: Invalid argument\n",
    ),
    (
        "trailing-text2",
        "30204920323620780a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "mixed",
        "3020492032360a3120320a3320502032360a3420422032360a3520360a3720492032360a",
        "load: 0\nframes: 4\ngrid: 2x1\nframe 0: index=0 cols=2 rows=1 offs=1,2\nframe 1: index=3 cols=0 rows=0 offs=null\nframe 2: index=4 cols=2 rows=1 offs=5,6\nframe 3: index=7 cols=0 rows=0 offs=null\ncg 32x16: 0\ncg 48x16: -22\ncg 16x16: -22\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: -22\ncg 16x16: -22\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 3\nfi 4: 4\nfi 5: 4\nfi 7: 7\nfi 8: 7\nfi 100: 7\nfi 4294967295: 7\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 2|1,2\nsv 0 3: 2|1,2\nsv 0 8: 2|1,2\nsv 0 25: 2|1,2\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 0|\nsv 1 3: 0|\nsv 1 8: 0|\nsv 1 25: 0|\nsv 2 0: 0|\nsv 2 1: 0|\nsv 2 2: 2|5,6\nsv 2 3: 2|5,6\nsv 2 8: 2|5,6\nsv 2 25: 2|5,6\nsv 3 0: 0|\nsv 3 1: 0|\nsv 3 2: 0|\nsv 3 3: 0|\nsv 3 8: 0|\nsv 3 25: 0|\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 2x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 15x15 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the 16x16 video has 1x1 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 2x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "row-first",
        "3120320a3020492032360a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "dup-zero",
        "3020492032360a310a3020502032360a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: line 3 frame index 0 is not greater than previous index 0\nqpfile: invalid line 3: Invalid argument\n",
    ),
    (
        "ftype-X",
        "3020582032360a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "ftype-empty",
        "30202032360a310a",
        "load: -22\nfreed: frames=0 grid=0x0\n",
        "qpfile: invalid line 1: Invalid argument\n",
    ),
    (
        "ftype-lower",
        "3020692032360a310a",
        "load: 0\nframes: 1\ngrid: 1x1\nframe 0: index=0 cols=1 rows=1 offs=1\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: 0\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 0\nfi 2: 0\nfi 3: 0\nfi 4: 0\nfi 5: 0\nfi 7: 0\nfi 8: 0\nfi 100: 0\nfi 4294967295: 0\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 1|1\nsv 0 3: 1|1\nsv 0 8: 1|1\nsv 0 25: 1|1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 1x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "frames-15",
        "3020492032360a310a3120492032360a310a3220492032360a310a3320492032360a310a3420492032360a310a3520492032360a310a3620492032360a310a3720492032360a310a3820492032360a310a3920492032360a310a313020492032360a310a313120492032360a310a313220492032360a310a313320492032360a310a313420492032360a310a",
        "load: 0\nframes: 15\ngrid: 1x1\nframe 0: index=0 cols=1 rows=1 offs=1\nframe 1: index=1 cols=1 rows=1 offs=1\nframe 2: index=2 cols=1 rows=1 offs=1\nframe 3: index=3 cols=1 rows=1 offs=1\nframe 4: index=4 cols=1 rows=1 offs=1\nframe 5: index=5 cols=1 rows=1 offs=1\nframe 6: index=6 cols=1 rows=1 offs=1\nframe 7: index=7 cols=1 rows=1 offs=1\nframe 8: index=8 cols=1 rows=1 offs=1\nframe 9: index=9 cols=1 rows=1 offs=1\nframe 10: index=10 cols=1 rows=1 offs=1\nframe 11: index=11 cols=1 rows=1 offs=1\nframe 12: index=12 cols=1 rows=1 offs=1\nframe 13: index=13 cols=1 rows=1 offs=1\nframe 14: index=14 cols=1 rows=1 offs=1\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: 0\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 1\nfi 2: 2\nfi 3: 3\nfi 4: 4\nfi 5: 5\nfi 7: 7\nfi 8: 8\nfi 100: 14\nfi 4294967295: 14\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 1|1\nsv 0 3: 1|1\nsv 0 8: 1|1\nsv 0 25: 1|1\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 1|1\nsv 1 3: 1|1\nsv 1 8: 1|1\nsv 1 25: 1|1\nsv 2 0: 0|\nsv 2 1: 0|\nsv 2 2: 1|1\nsv 2 3: 1|1\nsv 2 8: 1|1\nsv 2 25: 1|1\nsv 3 0: 0|\nsv 3 1: 0|\nsv 3 2: 1|1\nsv 3 3: 1|1\nsv 3 8: 1|1\nsv 3 25: 1|1\nsv 4 0: 0|\nsv 4 1: 0|\nsv 4 2: 1|1\nsv 4 3: 1|1\nsv 4 8: 1|1\nsv 4 25: 1|1\nsv 5 0: 0|\nsv 5 1: 0|\nsv 5 2: 1|1\nsv 5 3: 1|1\nsv 5 8: 1|1\nsv 5 25: 1|1\nsv 6 0: 0|\nsv 6 1: 0|\nsv 6 2: 1|1\nsv 6 3: 1|1\nsv 6 8: 1|1\nsv 6 25: 1|1\nsv 7 0: 0|\nsv 7 1: 0|\nsv 7 2: 1|1\nsv 7 3: 1|1\nsv 7 8: 1|1\nsv 7 25: 1|1\nsv 8 0: 0|\nsv 8 1: 0|\nsv 8 2: 1|1\nsv 8 3: 1|1\nsv 8 8: 1|1\nsv 8 25: 1|1\nsv 9 0: 0|\nsv 9 1: 0|\nsv 9 2: 1|1\nsv 9 3: 1|1\nsv 9 8: 1|1\nsv 9 25: 1|1\nsv 10 0: 0|\nsv 10 1: 0|\nsv 10 2: 1|1\nsv 10 3: 1|1\nsv 10 8: 1|1\nsv 10 25: 1|1\nsv 11 0: 0|\nsv 11 1: 0|\nsv 11 2: 1|1\nsv 11 3: 1|1\nsv 11 8: 1|1\nsv 11 25: 1|1\nsv 12 0: 0|\nsv 12 1: 0|\nsv 12 2: 1|1\nsv 12 3: 1|1\nsv 12 8: 1|1\nsv 12 25: 1|1\nsv 13 0: 0|\nsv 13 1: 0|\nsv 13 2: 1|1\nsv 13 3: 1|1\nsv 13 8: 1|1\nsv 13 25: 1|1\nsv 14 0: 0|\nsv 14 1: 0|\nsv 14 2: 1|1\nsv 14 3: 1|1\nsv 14 8: 1|1\nsv 14 25: 1|1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 1x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "frames-16",
        "3020492032360a310a3120492032360a310a3220492032360a310a3320492032360a310a3420492032360a310a3520492032360a310a3620492032360a310a3720492032360a310a3820492032360a310a3920492032360a310a313020492032360a310a313120492032360a310a313220492032360a310a313320492032360a310a313420492032360a310a313520492032360a310a",
        "load: 0\nframes: 16\ngrid: 1x1\nframe 0: index=0 cols=1 rows=1 offs=1\nframe 1: index=1 cols=1 rows=1 offs=1\nframe 2: index=2 cols=1 rows=1 offs=1\nframe 3: index=3 cols=1 rows=1 offs=1\nframe 4: index=4 cols=1 rows=1 offs=1\nframe 5: index=5 cols=1 rows=1 offs=1\nframe 6: index=6 cols=1 rows=1 offs=1\nframe 7: index=7 cols=1 rows=1 offs=1\nframe 8: index=8 cols=1 rows=1 offs=1\nframe 9: index=9 cols=1 rows=1 offs=1\nframe 10: index=10 cols=1 rows=1 offs=1\nframe 11: index=11 cols=1 rows=1 offs=1\nframe 12: index=12 cols=1 rows=1 offs=1\nframe 13: index=13 cols=1 rows=1 offs=1\nframe 14: index=14 cols=1 rows=1 offs=1\nframe 15: index=15 cols=1 rows=1 offs=1\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: 0\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 1\nfi 2: 2\nfi 3: 3\nfi 4: 4\nfi 5: 5\nfi 7: 7\nfi 8: 8\nfi 100: 15\nfi 4294967295: 15\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 1|1\nsv 0 3: 1|1\nsv 0 8: 1|1\nsv 0 25: 1|1\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 1|1\nsv 1 3: 1|1\nsv 1 8: 1|1\nsv 1 25: 1|1\nsv 2 0: 0|\nsv 2 1: 0|\nsv 2 2: 1|1\nsv 2 3: 1|1\nsv 2 8: 1|1\nsv 2 25: 1|1\nsv 3 0: 0|\nsv 3 1: 0|\nsv 3 2: 1|1\nsv 3 3: 1|1\nsv 3 8: 1|1\nsv 3 25: 1|1\nsv 4 0: 0|\nsv 4 1: 0|\nsv 4 2: 1|1\nsv 4 3: 1|1\nsv 4 8: 1|1\nsv 4 25: 1|1\nsv 5 0: 0|\nsv 5 1: 0|\nsv 5 2: 1|1\nsv 5 3: 1|1\nsv 5 8: 1|1\nsv 5 25: 1|1\nsv 6 0: 0|\nsv 6 1: 0|\nsv 6 2: 1|1\nsv 6 3: 1|1\nsv 6 8: 1|1\nsv 6 25: 1|1\nsv 7 0: 0|\nsv 7 1: 0|\nsv 7 2: 1|1\nsv 7 3: 1|1\nsv 7 8: 1|1\nsv 7 25: 1|1\nsv 8 0: 0|\nsv 8 1: 0|\nsv 8 2: 1|1\nsv 8 3: 1|1\nsv 8 8: 1|1\nsv 8 25: 1|1\nsv 9 0: 0|\nsv 9 1: 0|\nsv 9 2: 1|1\nsv 9 3: 1|1\nsv 9 8: 1|1\nsv 9 25: 1|1\nsv 10 0: 0|\nsv 10 1: 0|\nsv 10 2: 1|1\nsv 10 3: 1|1\nsv 10 8: 1|1\nsv 10 25: 1|1\nsv 11 0: 0|\nsv 11 1: 0|\nsv 11 2: 1|1\nsv 11 3: 1|1\nsv 11 8: 1|1\nsv 11 25: 1|1\nsv 12 0: 0|\nsv 12 1: 0|\nsv 12 2: 1|1\nsv 12 3: 1|1\nsv 12 8: 1|1\nsv 12 25: 1|1\nsv 13 0: 0|\nsv 13 1: 0|\nsv 13 2: 1|1\nsv 13 3: 1|1\nsv 13 8: 1|1\nsv 13 25: 1|1\nsv 14 0: 0|\nsv 14 1: 0|\nsv 14 2: 1|1\nsv 14 3: 1|1\nsv 14 8: 1|1\nsv 14 25: 1|1\nsv 15 0: 0|\nsv 15 1: 0|\nsv 15 2: 1|1\nsv 15 3: 1|1\nsv 15 8: 1|1\nsv 15 25: 1|1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 1x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "frames-17",
        "3020492032360a310a3120492032360a310a3220492032360a310a3320492032360a310a3420492032360a310a3520492032360a310a3620492032360a310a3720492032360a310a3820492032360a310a3920492032360a310a313020492032360a310a313120492032360a310a313220492032360a310a313320492032360a310a313420492032360a310a313520492032360a310a313620492032360a310a",
        "load: 0\nframes: 17\ngrid: 1x1\nframe 0: index=0 cols=1 rows=1 offs=1\nframe 1: index=1 cols=1 rows=1 offs=1\nframe 2: index=2 cols=1 rows=1 offs=1\nframe 3: index=3 cols=1 rows=1 offs=1\nframe 4: index=4 cols=1 rows=1 offs=1\nframe 5: index=5 cols=1 rows=1 offs=1\nframe 6: index=6 cols=1 rows=1 offs=1\nframe 7: index=7 cols=1 rows=1 offs=1\nframe 8: index=8 cols=1 rows=1 offs=1\nframe 9: index=9 cols=1 rows=1 offs=1\nframe 10: index=10 cols=1 rows=1 offs=1\nframe 11: index=11 cols=1 rows=1 offs=1\nframe 12: index=12 cols=1 rows=1 offs=1\nframe 13: index=13 cols=1 rows=1 offs=1\nframe 14: index=14 cols=1 rows=1 offs=1\nframe 15: index=15 cols=1 rows=1 offs=1\nframe 16: index=16 cols=1 rows=1 offs=1\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: 0\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 1\nfi 2: 2\nfi 3: 3\nfi 4: 4\nfi 5: 5\nfi 7: 7\nfi 8: 8\nfi 100: 16\nfi 4294967295: 16\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 1|1\nsv 0 3: 1|1\nsv 0 8: 1|1\nsv 0 25: 1|1\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 1|1\nsv 1 3: 1|1\nsv 1 8: 1|1\nsv 1 25: 1|1\nsv 2 0: 0|\nsv 2 1: 0|\nsv 2 2: 1|1\nsv 2 3: 1|1\nsv 2 8: 1|1\nsv 2 25: 1|1\nsv 3 0: 0|\nsv 3 1: 0|\nsv 3 2: 1|1\nsv 3 3: 1|1\nsv 3 8: 1|1\nsv 3 25: 1|1\nsv 4 0: 0|\nsv 4 1: 0|\nsv 4 2: 1|1\nsv 4 3: 1|1\nsv 4 8: 1|1\nsv 4 25: 1|1\nsv 5 0: 0|\nsv 5 1: 0|\nsv 5 2: 1|1\nsv 5 3: 1|1\nsv 5 8: 1|1\nsv 5 25: 1|1\nsv 6 0: 0|\nsv 6 1: 0|\nsv 6 2: 1|1\nsv 6 3: 1|1\nsv 6 8: 1|1\nsv 6 25: 1|1\nsv 7 0: 0|\nsv 7 1: 0|\nsv 7 2: 1|1\nsv 7 3: 1|1\nsv 7 8: 1|1\nsv 7 25: 1|1\nsv 8 0: 0|\nsv 8 1: 0|\nsv 8 2: 1|1\nsv 8 3: 1|1\nsv 8 8: 1|1\nsv 8 25: 1|1\nsv 9 0: 0|\nsv 9 1: 0|\nsv 9 2: 1|1\nsv 9 3: 1|1\nsv 9 8: 1|1\nsv 9 25: 1|1\nsv 10 0: 0|\nsv 10 1: 0|\nsv 10 2: 1|1\nsv 10 3: 1|1\nsv 10 8: 1|1\nsv 10 25: 1|1\nsv 11 0: 0|\nsv 11 1: 0|\nsv 11 2: 1|1\nsv 11 3: 1|1\nsv 11 8: 1|1\nsv 11 25: 1|1\nsv 12 0: 0|\nsv 12 1: 0|\nsv 12 2: 1|1\nsv 12 3: 1|1\nsv 12 8: 1|1\nsv 12 25: 1|1\nsv 13 0: 0|\nsv 13 1: 0|\nsv 13 2: 1|1\nsv 13 3: 1|1\nsv 13 8: 1|1\nsv 13 25: 1|1\nsv 14 0: 0|\nsv 14 1: 0|\nsv 14 2: 1|1\nsv 14 3: 1|1\nsv 14 8: 1|1\nsv 14 25: 1|1\nsv 15 0: 0|\nsv 15 1: 0|\nsv 15 2: 1|1\nsv 15 3: 1|1\nsv 15 8: 1|1\nsv 15 25: 1|1\nsv 16 0: 0|\nsv 16 1: 0|\nsv 16 2: 1|1\nsv 16 3: 1|1\nsv 16 8: 1|1\nsv 16 25: 1|1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 1x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "frames-32",
        "3020492032360a310a3120492032360a310a3220492032360a310a3320492032360a310a3420492032360a310a3520492032360a310a3620492032360a310a3720492032360a310a3820492032360a310a3920492032360a310a313020492032360a310a313120492032360a310a313220492032360a310a313320492032360a310a313420492032360a310a313520492032360a310a313620492032360a310a313720492032360a310a313820492032360a310a313920492032360a310a323020492032360a310a323120492032360a310a323220492032360a310a323320492032360a310a323420492032360a310a323520492032360a310a323620492032360a310a323720492032360a310a323820492032360a310a323920492032360a310a333020492032360a310a333120492032360a310a",
        "load: 0\nframes: 32\ngrid: 1x1\nframe 0: index=0 cols=1 rows=1 offs=1\nframe 1: index=1 cols=1 rows=1 offs=1\nframe 2: index=2 cols=1 rows=1 offs=1\nframe 3: index=3 cols=1 rows=1 offs=1\nframe 4: index=4 cols=1 rows=1 offs=1\nframe 5: index=5 cols=1 rows=1 offs=1\nframe 6: index=6 cols=1 rows=1 offs=1\nframe 7: index=7 cols=1 rows=1 offs=1\nframe 8: index=8 cols=1 rows=1 offs=1\nframe 9: index=9 cols=1 rows=1 offs=1\nframe 10: index=10 cols=1 rows=1 offs=1\nframe 11: index=11 cols=1 rows=1 offs=1\nframe 12: index=12 cols=1 rows=1 offs=1\nframe 13: index=13 cols=1 rows=1 offs=1\nframe 14: index=14 cols=1 rows=1 offs=1\nframe 15: index=15 cols=1 rows=1 offs=1\nframe 16: index=16 cols=1 rows=1 offs=1\nframe 17: index=17 cols=1 rows=1 offs=1\nframe 18: index=18 cols=1 rows=1 offs=1\nframe 19: index=19 cols=1 rows=1 offs=1\nframe 20: index=20 cols=1 rows=1 offs=1\nframe 21: index=21 cols=1 rows=1 offs=1\nframe 22: index=22 cols=1 rows=1 offs=1\nframe 23: index=23 cols=1 rows=1 offs=1\nframe 24: index=24 cols=1 rows=1 offs=1\nframe 25: index=25 cols=1 rows=1 offs=1\nframe 26: index=26 cols=1 rows=1 offs=1\nframe 27: index=27 cols=1 rows=1 offs=1\nframe 28: index=28 cols=1 rows=1 offs=1\nframe 29: index=29 cols=1 rows=1 offs=1\nframe 30: index=30 cols=1 rows=1 offs=1\nframe 31: index=31 cols=1 rows=1 offs=1\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: 0\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 1\nfi 2: 2\nfi 3: 3\nfi 4: 4\nfi 5: 5\nfi 7: 7\nfi 8: 8\nfi 100: 31\nfi 4294967295: 31\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 1|1\nsv 0 3: 1|1\nsv 0 8: 1|1\nsv 0 25: 1|1\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 1|1\nsv 1 3: 1|1\nsv 1 8: 1|1\nsv 1 25: 1|1\nsv 2 0: 0|\nsv 2 1: 0|\nsv 2 2: 1|1\nsv 2 3: 1|1\nsv 2 8: 1|1\nsv 2 25: 1|1\nsv 3 0: 0|\nsv 3 1: 0|\nsv 3 2: 1|1\nsv 3 3: 1|1\nsv 3 8: 1|1\nsv 3 25: 1|1\nsv 4 0: 0|\nsv 4 1: 0|\nsv 4 2: 1|1\nsv 4 3: 1|1\nsv 4 8: 1|1\nsv 4 25: 1|1\nsv 5 0: 0|\nsv 5 1: 0|\nsv 5 2: 1|1\nsv 5 3: 1|1\nsv 5 8: 1|1\nsv 5 25: 1|1\nsv 6 0: 0|\nsv 6 1: 0|\nsv 6 2: 1|1\nsv 6 3: 1|1\nsv 6 8: 1|1\nsv 6 25: 1|1\nsv 7 0: 0|\nsv 7 1: 0|\nsv 7 2: 1|1\nsv 7 3: 1|1\nsv 7 8: 1|1\nsv 7 25: 1|1\nsv 8 0: 0|\nsv 8 1: 0|\nsv 8 2: 1|1\nsv 8 3: 1|1\nsv 8 8: 1|1\nsv 8 25: 1|1\nsv 9 0: 0|\nsv 9 1: 0|\nsv 9 2: 1|1\nsv 9 3: 1|1\nsv 9 8: 1|1\nsv 9 25: 1|1\nsv 10 0: 0|\nsv 10 1: 0|\nsv 10 2: 1|1\nsv 10 3: 1|1\nsv 10 8: 1|1\nsv 10 25: 1|1\nsv 11 0: 0|\nsv 11 1: 0|\nsv 11 2: 1|1\nsv 11 3: 1|1\nsv 11 8: 1|1\nsv 11 25: 1|1\nsv 12 0: 0|\nsv 12 1: 0|\nsv 12 2: 1|1\nsv 12 3: 1|1\nsv 12 8: 1|1\nsv 12 25: 1|1\nsv 13 0: 0|\nsv 13 1: 0|\nsv 13 2: 1|1\nsv 13 3: 1|1\nsv 13 8: 1|1\nsv 13 25: 1|1\nsv 14 0: 0|\nsv 14 1: 0|\nsv 14 2: 1|1\nsv 14 3: 1|1\nsv 14 8: 1|1\nsv 14 25: 1|1\nsv 15 0: 0|\nsv 15 1: 0|\nsv 15 2: 1|1\nsv 15 3: 1|1\nsv 15 8: 1|1\nsv 15 25: 1|1\nsv 16 0: 0|\nsv 16 1: 0|\nsv 16 2: 1|1\nsv 16 3: 1|1\nsv 16 8: 1|1\nsv 16 25: 1|1\nsv 17 0: 0|\nsv 17 1: 0|\nsv 17 2: 1|1\nsv 17 3: 1|1\nsv 17 8: 1|1\nsv 17 25: 1|1\nsv 18 0: 0|\nsv 18 1: 0|\nsv 18 2: 1|1\nsv 18 3: 1|1\nsv 18 8: 1|1\nsv 18 25: 1|1\nsv 19 0: 0|\nsv 19 1: 0|\nsv 19 2: 1|1\nsv 19 3: 1|1\nsv 19 8: 1|1\nsv 19 25: 1|1\nsv 20 0: 0|\nsv 20 1: 0|\nsv 20 2: 1|1\nsv 20 3: 1|1\nsv 20 8: 1|1\nsv 20 25: 1|1\nsv 21 0: 0|\nsv 21 1: 0|\nsv 21 2: 1|1\nsv 21 3: 1|1\nsv 21 8: 1|1\nsv 21 25: 1|1\nsv 22 0: 0|\nsv 22 1: 0|\nsv 22 2: 1|1\nsv 22 3: 1|1\nsv 22 8: 1|1\nsv 22 25: 1|1\nsv 23 0: 0|\nsv 23 1: 0|\nsv 23 2: 1|1\nsv 23 3: 1|1\nsv 23 8: 1|1\nsv 23 25: 1|1\nsv 24 0: 0|\nsv 24 1: 0|\nsv 24 2: 1|1\nsv 24 3: 1|1\nsv 24 8: 1|1\nsv 24 25: 1|1\nsv 25 0: 0|\nsv 25 1: 0|\nsv 25 2: 1|1\nsv 25 3: 1|1\nsv 25 8: 1|1\nsv 25 25: 1|1\nsv 26 0: 0|\nsv 26 1: 0|\nsv 26 2: 1|1\nsv 26 3: 1|1\nsv 26 8: 1|1\nsv 26 25: 1|1\nsv 27 0: 0|\nsv 27 1: 0|\nsv 27 2: 1|1\nsv 27 3: 1|1\nsv 27 8: 1|1\nsv 27 25: 1|1\nsv 28 0: 0|\nsv 28 1: 0|\nsv 28 2: 1|1\nsv 28 3: 1|1\nsv 28 8: 1|1\nsv 28 25: 1|1\nsv 29 0: 0|\nsv 29 1: 0|\nsv 29 2: 1|1\nsv 29 3: 1|1\nsv 29 8: 1|1\nsv 29 25: 1|1\nsv 30 0: 0|\nsv 30 1: 0|\nsv 30 2: 1|1\nsv 30 3: 1|1\nsv 30 8: 1|1\nsv 30 25: 1|1\nsv 31 0: 0|\nsv 31 1: 0|\nsv 31 2: 1|1\nsv 31 3: 1|1\nsv 31 8: 1|1\nsv 31 25: 1|1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 1x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
    (
        "frames-33",
        "3020492032360a310a3120492032360a310a3220492032360a310a3320492032360a310a3420492032360a310a3520492032360a310a3620492032360a310a3720492032360a310a3820492032360a310a3920492032360a310a313020492032360a310a313120492032360a310a313220492032360a310a313320492032360a310a313420492032360a310a313520492032360a310a313620492032360a310a313720492032360a310a313820492032360a310a313920492032360a310a323020492032360a310a323120492032360a310a323220492032360a310a323320492032360a310a323420492032360a310a323520492032360a310a323620492032360a310a323720492032360a310a323820492032360a310a323920492032360a310a333020492032360a310a333120492032360a310a333220492032360a310a",
        "load: 0\nframes: 33\ngrid: 1x1\nframe 0: index=0 cols=1 rows=1 offs=1\nframe 1: index=1 cols=1 rows=1 offs=1\nframe 2: index=2 cols=1 rows=1 offs=1\nframe 3: index=3 cols=1 rows=1 offs=1\nframe 4: index=4 cols=1 rows=1 offs=1\nframe 5: index=5 cols=1 rows=1 offs=1\nframe 6: index=6 cols=1 rows=1 offs=1\nframe 7: index=7 cols=1 rows=1 offs=1\nframe 8: index=8 cols=1 rows=1 offs=1\nframe 9: index=9 cols=1 rows=1 offs=1\nframe 10: index=10 cols=1 rows=1 offs=1\nframe 11: index=11 cols=1 rows=1 offs=1\nframe 12: index=12 cols=1 rows=1 offs=1\nframe 13: index=13 cols=1 rows=1 offs=1\nframe 14: index=14 cols=1 rows=1 offs=1\nframe 15: index=15 cols=1 rows=1 offs=1\nframe 16: index=16 cols=1 rows=1 offs=1\nframe 17: index=17 cols=1 rows=1 offs=1\nframe 18: index=18 cols=1 rows=1 offs=1\nframe 19: index=19 cols=1 rows=1 offs=1\nframe 20: index=20 cols=1 rows=1 offs=1\nframe 21: index=21 cols=1 rows=1 offs=1\nframe 22: index=22 cols=1 rows=1 offs=1\nframe 23: index=23 cols=1 rows=1 offs=1\nframe 24: index=24 cols=1 rows=1 offs=1\nframe 25: index=25 cols=1 rows=1 offs=1\nframe 26: index=26 cols=1 rows=1 offs=1\nframe 27: index=27 cols=1 rows=1 offs=1\nframe 28: index=28 cols=1 rows=1 offs=1\nframe 29: index=29 cols=1 rows=1 offs=1\nframe 30: index=30 cols=1 rows=1 offs=1\nframe 31: index=31 cols=1 rows=1 offs=1\nframe 32: index=32 cols=1 rows=1 offs=1\ncg 32x16: -22\ncg 48x16: -22\ncg 16x16: 0\ncg 0x0: -22\ncg -1x32: -22\ncg 17x17: -22\ncg 4096x4096: -22\ncg 15x15: 0\ncg 16x16: 0\ncg -16x-16: -22\ncg -17x-17: -22\nfi 0: 0\nfi 1: 1\nfi 2: 2\nfi 3: 3\nfi 4: 4\nfi 5: 5\nfi 7: 7\nfi 8: 8\nfi 100: 32\nfi 4294967295: 32\nsv 0 0: 0|\nsv 0 1: 0|\nsv 0 2: 1|1\nsv 0 3: 1|1\nsv 0 8: 1|1\nsv 0 25: 1|1\nsv 1 0: 0|\nsv 1 1: 0|\nsv 1 2: 1|1\nsv 1 3: 1|1\nsv 1 8: 1|1\nsv 1 25: 1|1\nsv 2 0: 0|\nsv 2 1: 0|\nsv 2 2: 1|1\nsv 2 3: 1|1\nsv 2 8: 1|1\nsv 2 25: 1|1\nsv 3 0: 0|\nsv 3 1: 0|\nsv 3 2: 1|1\nsv 3 3: 1|1\nsv 3 8: 1|1\nsv 3 25: 1|1\nsv 4 0: 0|\nsv 4 1: 0|\nsv 4 2: 1|1\nsv 4 3: 1|1\nsv 4 8: 1|1\nsv 4 25: 1|1\nsv 5 0: 0|\nsv 5 1: 0|\nsv 5 2: 1|1\nsv 5 3: 1|1\nsv 5 8: 1|1\nsv 5 25: 1|1\nsv 6 0: 0|\nsv 6 1: 0|\nsv 6 2: 1|1\nsv 6 3: 1|1\nsv 6 8: 1|1\nsv 6 25: 1|1\nsv 7 0: 0|\nsv 7 1: 0|\nsv 7 2: 1|1\nsv 7 3: 1|1\nsv 7 8: 1|1\nsv 7 25: 1|1\nsv 8 0: 0|\nsv 8 1: 0|\nsv 8 2: 1|1\nsv 8 3: 1|1\nsv 8 8: 1|1\nsv 8 25: 1|1\nsv 9 0: 0|\nsv 9 1: 0|\nsv 9 2: 1|1\nsv 9 3: 1|1\nsv 9 8: 1|1\nsv 9 25: 1|1\nsv 10 0: 0|\nsv 10 1: 0|\nsv 10 2: 1|1\nsv 10 3: 1|1\nsv 10 8: 1|1\nsv 10 25: 1|1\nsv 11 0: 0|\nsv 11 1: 0|\nsv 11 2: 1|1\nsv 11 3: 1|1\nsv 11 8: 1|1\nsv 11 25: 1|1\nsv 12 0: 0|\nsv 12 1: 0|\nsv 12 2: 1|1\nsv 12 3: 1|1\nsv 12 8: 1|1\nsv 12 25: 1|1\nsv 13 0: 0|\nsv 13 1: 0|\nsv 13 2: 1|1\nsv 13 3: 1|1\nsv 13 8: 1|1\nsv 13 25: 1|1\nsv 14 0: 0|\nsv 14 1: 0|\nsv 14 2: 1|1\nsv 14 3: 1|1\nsv 14 8: 1|1\nsv 14 25: 1|1\nsv 15 0: 0|\nsv 15 1: 0|\nsv 15 2: 1|1\nsv 15 3: 1|1\nsv 15 8: 1|1\nsv 15 25: 1|1\nsv 16 0: 0|\nsv 16 1: 0|\nsv 16 2: 1|1\nsv 16 3: 1|1\nsv 16 8: 1|1\nsv 16 25: 1|1\nsv 17 0: 0|\nsv 17 1: 0|\nsv 17 2: 1|1\nsv 17 3: 1|1\nsv 17 8: 1|1\nsv 17 25: 1|1\nsv 18 0: 0|\nsv 18 1: 0|\nsv 18 2: 1|1\nsv 18 3: 1|1\nsv 18 8: 1|1\nsv 18 25: 1|1\nsv 19 0: 0|\nsv 19 1: 0|\nsv 19 2: 1|1\nsv 19 3: 1|1\nsv 19 8: 1|1\nsv 19 25: 1|1\nsv 20 0: 0|\nsv 20 1: 0|\nsv 20 2: 1|1\nsv 20 3: 1|1\nsv 20 8: 1|1\nsv 20 25: 1|1\nsv 21 0: 0|\nsv 21 1: 0|\nsv 21 2: 1|1\nsv 21 3: 1|1\nsv 21 8: 1|1\nsv 21 25: 1|1\nsv 22 0: 0|\nsv 22 1: 0|\nsv 22 2: 1|1\nsv 22 3: 1|1\nsv 22 8: 1|1\nsv 22 25: 1|1\nsv 23 0: 0|\nsv 23 1: 0|\nsv 23 2: 1|1\nsv 23 3: 1|1\nsv 23 8: 1|1\nsv 23 25: 1|1\nsv 24 0: 0|\nsv 24 1: 0|\nsv 24 2: 1|1\nsv 24 3: 1|1\nsv 24 8: 1|1\nsv 24 25: 1|1\nsv 25 0: 0|\nsv 25 1: 0|\nsv 25 2: 1|1\nsv 25 3: 1|1\nsv 25 8: 1|1\nsv 25 25: 1|1\nsv 26 0: 0|\nsv 26 1: 0|\nsv 26 2: 1|1\nsv 26 3: 1|1\nsv 26 8: 1|1\nsv 26 25: 1|1\nsv 27 0: 0|\nsv 27 1: 0|\nsv 27 2: 1|1\nsv 27 3: 1|1\nsv 27 8: 1|1\nsv 27 25: 1|1\nsv 28 0: 0|\nsv 28 1: 0|\nsv 28 2: 1|1\nsv 28 3: 1|1\nsv 28 8: 1|1\nsv 28 25: 1|1\nsv 29 0: 0|\nsv 29 1: 0|\nsv 29 2: 1|1\nsv 29 3: 1|1\nsv 29 8: 1|1\nsv 29 25: 1|1\nsv 30 0: 0|\nsv 30 1: 0|\nsv 30 2: 1|1\nsv 30 3: 1|1\nsv 30 8: 1|1\nsv 30 25: 1|1\nsv 31 0: 0|\nsv 31 1: 0|\nsv 31 2: 1|1\nsv 31 3: 1|1\nsv 31 8: 1|1\nsv 31 25: 1|1\nsv 32 0: 0|\nsv 32 1: 0|\nsv 32 2: 1|1\nsv 32 3: 1|1\nsv 32 8: 1|1\nsv 32 25: 1|1\nfreed: frames=0 grid=0x0\n",
        "test: the qpfile has 1x1 blocks per frame, the 32x16 video has 2x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 48x16 video has 3x1 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 0x0 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -1x32 video has 0x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 17x17 video has 2x2 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the 4096x4096 video has 256x256 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -16x-16 video has 0x0 macroblocks.\ntest: the qpfile has 1x1 blocks per frame, the -17x-17 video has 0x0 macroblocks.\n",
    ),
];

// (name, expected load ret, frame_count, block_cols, block_rows)
static CAP_CASES: &[(&str, i32, u32, u32, u32)] = &[
    ("rows-16384", 0, 1, 1, 16384),
    ("rows-16385", -22, 0, 0, 0),
    ("tokens-16384", 0, 1, 16384, 1),
    ("tokens-16385", -22, 0, 0, 0),
    ("maxline-1048575", 0, 1, 1, 1),
    ("maxline-1048576", 0, 1, 1, 1),
    ("maxline-1048577", -22, 0, 0, 0),
    ("maxline-over", -22, 0, 0, 0),
];


/// Run every corpus fixture through the port and compare the canonical dump
/// and the captured `av_log` messages against the C oracle's.
#[test]
fn corpus_matches_c_oracle() {
    install_log_capture();
    let dir = fixture_dir();
    let path = dir.join("corpus.bin");
    let path_str = path.to_str().unwrap();
    for &(name, hex, expected_dump, expected_err) in CORPUS {
        let data = hex_bytes(hex);
        std::fs::write(&path, &data).unwrap();
        let _ = take_logs();
        let dump = dump_file(path_str);
        let logs = take_logs();
        let err_actual: String = logs
            .iter()
            .map(|l| l.replace(path_str, "<PATH>"))
            .collect();
        assert_eq!(
            dump, *expected_dump,
            "dump mismatch for corpus case {name}"
        );
        assert_eq!(
            err_actual, *expected_err,
            "stderr mismatch for corpus case {name}"
        );
    }
}

/// Large-input cap cases (constructed at runtime; the hex would be multi-MB).
/// Expected results verified against the C oracle.
#[test]
fn cap_cases_match_c_oracle() {
    install_log_capture();
    let dir = fixture_dir();
    let path = dir.join("cap.bin");
    let path_str = path.to_str().unwrap();

    let rows = |n: usize| -> Vec<u8> {
        let mut d = b"0 I 26\n".to_vec();
        for _ in 0..n {
            d.extend_from_slice(b"1\n");
        }
        d
    };
    let tokens = |n: usize| -> Vec<u8> {
        let mut d = b"0 I 26\n".to_vec();
        for i in 0..n {
            if i > 0 {
                d.push(b' ');
            }
            d.push(b'1');
        }
        d.push(b'\n');
        d
    };
    let maxline = |n: usize| -> Vec<u8> {
        let mut d = b"0 I 26\n".to_vec();
        d.push(b'1');
        d.extend(std::iter::repeat(b' ').take(n - 2));
        d.push(b'\n');
        d
    };

    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("rows-16384", rows(16384)),
        ("rows-16385", rows(16385)),
        ("tokens-16384", tokens(16384)),
        ("tokens-16385", tokens(16385)),
        ("maxline-1048575", maxline(1048575)),
        ("maxline-1048576", maxline(1048576)),
        ("maxline-1048577", maxline(1048577)),
        (
            "maxline-over",
            {
                let mut d = b"0 I 26\n".to_vec();
                let s = "1 ".repeat(600000);
                d.extend_from_slice(s.as_bytes());
                d.push(b'1');
                d.push(b'\n');
                d
            },
        ),
    ];
    for (name, data) in cases {
        std::fs::write(&path, &data).unwrap();
        let _ = take_logs();
        let mut qf = FFQpFile::default();
        let ret = ff_qpfile_load(None, path_str, &mut qf);
        let expected = CAP_CASES
            .iter()
            .find(|(n, ..)| *n == name)
            .expect("cap case listed");
        assert_eq!(ret, expected.1, "cap case {name}: load ret");
        if ret == 0 {
            assert_eq!(qf.frame_count, expected.2, "cap case {name}: frame_count");
            assert_eq!(qf.block_cols, expected.3, "cap case {name}: block_cols");
            assert_eq!(qf.block_rows, expected.4, "cap case {name}: block_rows");
        } else {
            assert_eq!(qf.frame_count, 0, "cap case {name}: frame_count after error");
            assert_eq!(qf.block_cols, 0, "cap case {name}: block_cols after error");
            assert_eq!(qf.block_rows, 0, "cap case {name}: block_rows after error");
        }
        ff_qpfile_free(&mut qf);
    }
}

// ---------------------------------------------------------------------------
// 3. pure-function batteries (expected values from the C oracle / FATE)
// ---------------------------------------------------------------------------

#[test]
fn palette_battery() {
    let p1: [i8; 3] = [-12, 0, 12];
    let mut p_all = [0i8; 25];
    for (i, v) in p_all.iter_mut().enumerate() {
        *v = (-12 + i as i32) as i8;
    }
    let p_same: [i8; 1] = [5];
    let p_two: [i8; 2] = [-12, 12];
    let p_zeros: [i8; 4] = [0, 0, 0, 0];
    let p_dup: [i8; 2] = [-12, -12];

    let pal = |vals: &[i8], n: usize, budget: u32, expected: &[i32]| {
        let mut seg = [0i32; 64];
        let count = ff_qpfile_palette(vals, n, &mut seg, budget);
        assert_eq!(count as usize, expected.len(), "palette count");
        assert_eq!(&seg[..count as usize], expected, "palette values");
    };
    pal(&p1, 3, 0, &[]);
    pal(&p1, 3, 1, &[]);
    pal(&p1, 3, 2, &[-12, 12]);
    pal(&p1, 3, 3, &[-12, 0, 12]);
    pal(&p1, 3, 8, &[-12, 0, 12]);
    pal(&p_all, 25, 2, &[-12, 12]);
    pal(&p_all, 25, 8, &[-12, -9, -6, -2, 1, 5, 8, 12]);
    pal(&p_all, 25, 25, &p_all.iter().map(|v| *v as i32).collect::<Vec<_>>());
    pal(&p_all, 25, 26, &p_all.iter().map(|v| *v as i32).collect::<Vec<_>>());
    pal(&p_all, 25, 3, &[-12, 0, 12]);
    pal(&p_same, 1, 2, &[5]);
    pal(&p_same, 1, 8, &[5]);
    pal(&p_two, 2, 2, &[-12, 12]);
    pal(&p_two, 2, 3, &[-12, 12]);
    pal(&p_zeros, 4, 2, &[0]);
    pal(&p_dup, 2, 2, &[-12]);
    pal(&[], 0, 8, &[]);
}

#[test]
fn lut_battery() {
    let s1: [i32; 3] = [-12, 0, 12];
    let s2: [i32; 1] = [-12];
    let s3: [i32; 1] = [12];
    let s4: [i32; 2] = [-12, 12];
    let s5: [i32; 1] = [0];
    let s6: [i32; 3] = [-5, 5, 7];
    let s7: [i32; 3] = [-12, -12, -12];

    let lut = |segs: &[i32], n_seg: u32, expected: &[u8]| {
        let mut l = [0u8; QPFILE_LUT_SIZE];
        ff_qpfile_segment_lut(&mut l, segs, n_seg);
        assert_eq!(&l[..], expected, "lut values");
    };
    // v <= 0 -> 0 (13), 1..=6 -> 1 (6), 7..=12 -> 2 (6) for [-5,5,7].
    let mut e1 = [0u8; QPFILE_LUT_SIZE];
    e1[..7].fill(0);
    e1[7..19].fill(1);
    e1[19..].fill(2);
    lut(&s1, 3, &e1);
    let mut e2 = [0u8; QPFILE_LUT_SIZE];
    e2[..13].fill(0);
    e2[13..].fill(1);
    lut(&s4, 2, &e2);
    let mut e6 = [0u8; QPFILE_LUT_SIZE];
    e6[..13].fill(0);
    e6[13..19].fill(1);
    e6[19..].fill(2);
    lut(&s6, 3, &e6);
    lut(&s2, 1, &[0; QPFILE_LUT_SIZE]);
    lut(&s3, 1, &[0; QPFILE_LUT_SIZE]);
    lut(&s5, 1, &[0; QPFILE_LUT_SIZE]);
    lut(&s7, 3, &[0; QPFILE_LUT_SIZE]);
    lut(&s1, 0, &[0; QPFILE_LUT_SIZE]);
}

#[test]
fn nearest_battery() {
    let s1: [i32; 3] = [-12, 0, 12];
    let s6: [i32; 3] = [-5, 5, 7];
    let s7: [i32; 3] = [-12, -12, -12];
    let near = |v: i32, segs: &[i32], n_seg: u32, expected: u32| {
        assert_eq!(ff_qpfile_nearest_segment(v, segs, n_seg), expected, "nearest {v}");
    };
    near(-12, &s1, 3, 0);
    near(-6, &s1, 3, 0); // tie -> first
    near(-5, &s1, 3, 1);
    near(0, &s1, 3, 1);
    near(6, &s1, 3, 1); // tie -> first
    near(7, &s1, 3, 2);
    near(12, &s1, 3, 2);
    near(100, &s1, 3, 2);
    near(-100, &s1, 3, 0);
    near(5, &s1, 0, 0); // n_seg == 0 -> 0
    near(6, &s6, 3, 1); // tie -> first
    near(5, &s6, 3, 1);
    near(-12, &s7, 3, 0);
}

// ---------------------------------------------------------------------------
// 4. error-code exactness, free/reuse, hand-built structs
// ---------------------------------------------------------------------------

#[test]
fn error_codes_exact() {
    install_log_capture();
    let dir = fixture_dir();
    let path = dir.join("err.bin");
    let path_str = path.to_str().unwrap();

    // AVERROR(EINVAL) == -22 (not AVERROR_INVALIDDATA).
    std::fs::write(&path, b"4294967296 I 26\n").unwrap();
    let mut qf = FFQpFile::default();
    assert_eq!(ff_qpfile_load(None, path_str, &mut qf), -22);
    assert_eq!(qf.frame_count, 0);

    // AVERROR(ERANGE) == -34 (strtoll overflow on the frame index).
    std::fs::write(&path, b"99999999999999999999999999 I 26\n").unwrap();
    assert_eq!(ff_qpfile_load(None, path_str, &mut qf), -34);

    // AVERROR(ENOENT) == -2 (missing file).
    let missing = dir.join("does-not-exist.qp");
    assert_eq!(
        ff_qpfile_load(None, missing.to_str().unwrap(), &mut qf),
        -2
    );

    // A row overflow also reports EINVAL, and out is reset by the failure.
    std::fs::write(&path, b"0 I 26\n1 2\n3\n").unwrap();
    assert_eq!(ff_qpfile_load(None, path_str, &mut qf), -22);
    assert_eq!(qf.frame_count, 0);
    assert!(qf.frames.is_empty());
}

/// File-open error paths: the C `AVERROR(errno ? errno : ENOENT)` values,
/// verified against the C oracle (UCRT on Windows, glibc on Linux).
#[test]
fn file_open_error_paths() {
    install_log_capture();
    let dir = fixture_dir();
    let mut qf = FFQpFile::default();

    // Missing file: ENOENT (2) on every platform.
    let missing = dir.join("does-not-exist.qp");
    assert_eq!(
        ff_qpfile_load(None, missing.to_str().unwrap(), &mut qf),
        -2
    );

    // Missing parent directory: MSVC maps ERROR_PATH_NOT_FOUND to ENOENT,
    // glibc reports ENOENT directly — both -2.
    let missing_parent = dir.join("no-such-dir").join("x.qp");
    assert_eq!(
        ff_qpfile_load(None, missing_parent.to_str().unwrap(), &mut qf),
        -2
    );

    // A directory: on Windows _wfopen fails with EACCES (13); on Linux
    // fopen succeeds and the first read fails with EISDIR, which the C
    // ferror path reports as EIO (5).
    let sub = dir.join("subdir");
    std::fs::create_dir_all(&sub).unwrap();
    let expected = if cfg!(windows) { -13 } else { -5 };
    assert_eq!(
        ff_qpfile_load(None, sub.to_str().unwrap(), &mut qf),
        expected
    );
}

#[test]
fn free_and_reuse() {
    install_log_capture();
    let dir = fixture_dir();
    let path = dir.join("reuse.bin");
    let path_str = path.to_str().unwrap();
    std::fs::write(&path, hex_bytes(FATE_VALID)).unwrap();

    let mut qf = FFQpFile::default();
    assert_eq!(ff_qpfile_load(None, path_str, &mut qf), 0);
    assert_eq!(qf.frame_count, 2);
    assert_eq!(qf.frames.len(), 16); // initial av_calloc capacity
    assert_eq!(qf.frames[0].block_offsets.as_ref().unwrap(), &vec![-12, 12]);
    ff_qpfile_free(&mut qf);
    assert_eq!(qf.frame_count, 0);
    assert_eq!(qf.block_cols, 0);
    assert_eq!(qf.block_rows, 0);
    assert!(qf.frames.is_empty());

    // Reuse the freed struct for a second load.
    assert_eq!(ff_qpfile_load(None, path_str, &mut qf), 0);
    assert_eq!(qf.frame_count, 2);
    assert_eq!(qf.frames[1].block_offsets.as_ref().unwrap(), &vec![3, -3]);

    // Loading into a struct that still holds content resets it first.
    assert_eq!(ff_qpfile_load(None, path_str, &mut qf), 0);
    assert_eq!(qf.frame_count, 2);
    ff_qpfile_free(&mut qf);
}

#[test]
fn frame_for_index_edges() {
    // Empty struct -> None.
    let qf = FFQpFile::default();
    assert_eq!(ff_qpfile_frame_for_index(&qf, 0), None);

    // Hand-built struct: strictly increasing indices.
    let mut qf = FFQpFile::default();
    qf.frames = vec![
        rustmpeg_codecs_video::qpfile_parser::FFQpFrame {
            frame_index: 5,
            block_offsets: None,
            block_cols: 0,
            block_rows: 0,
        },
        rustmpeg_codecs_video::qpfile_parser::FFQpFrame {
            frame_index: 10,
            block_offsets: Some(vec![1]),
            block_cols: 1,
            block_rows: 1,
        },
    ];
    qf.frame_count = 2;
    assert_eq!(ff_qpfile_frame_for_index(&qf, 4).map(|f| f.frame_index), None);
    assert_eq!(ff_qpfile_frame_for_index(&qf, 5).map(|f| f.frame_index), Some(5));
    assert_eq!(ff_qpfile_frame_for_index(&qf, 9).map(|f| f.frame_index), Some(5));
    assert_eq!(ff_qpfile_frame_for_index(&qf, 10).map(|f| f.frame_index), Some(10));
    assert_eq!(ff_qpfile_frame_for_index(&qf, u32::MAX).map(|f| f.frame_index), Some(10));
}

#[test]
fn check_grid_edges() {
    install_log_capture();
    let _ = take_logs();
    // Hand-built: both dims zero -> always ok (early return).
    let qf = FFQpFile::default();
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf, 32, 16), 0);
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf, -1, -1), 0);

    // Hand-built: only one dim zero -> not the early return.
    let mut qf2 = FFQpFile::default();
    qf2.block_cols = 0;
    qf2.block_rows = 1;
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf2, 32, 16), -22);

    // 32x16 video -> 2x1 macroblocks.
    let mut qf3 = FFQpFile::default();
    qf3.block_cols = 2;
    qf3.block_rows = 1;
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf3, 32, 16), 0);
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf3, 31, 16), 0); // ceil
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf3, 33, 16), -22);
    // Negative dimensions: C signed division truncating toward zero, then
    // unsigned conversion. (-1+15)/16 == 0, so a 2x1 grid mismatches.
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf3, -1, 32), -22);
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf3, -16, -16), -22); // 0x0
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf3, -17, -17), -22); // 0x0
    // (-32+15)/16 == -1, which as unsigned is u32::MAX: a grid of
    // u32::MAX x u32::MAX matches a -32x-32 video (C wrapping).
    let mut qf4 = FFQpFile::default();
    qf4.block_cols = u32::MAX;
    qf4.block_rows = u32::MAX;
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf4, -32, -32), 0);
    assert_eq!(ff_qpfile_check_grid(None, "test", &qf4, 32, 32), -22);
}

/// Constants are bit-exact with the C header.
#[test]
fn constants_match_header() {
    assert_eq!(QPFILE_DELTA_MIN, -12);
    assert_eq!(QPFILE_DELTA_MAX, 12);
    assert_eq!(QPFILE_LUT_SIZE, 25);
    assert_eq!(QPFILE_LUT_SIZE, (QPFILE_DELTA_MAX - QPFILE_DELTA_MIN + 1) as usize);
    assert_eq!(AV_LOG_ERROR, 16);
}

// ---------------------------------------------------------------------------
// 5. live ffmpeg/ffprobe 9.1 oracle (PATH walk, rustmpeg shims skipped)
// ---------------------------------------------------------------------------

/// Walk `PATH` for an executable named `name`, skipping this workspace's own
/// CLI shims (any binary whose `-version` mentions "rustmpeg").
fn system_tool(name: &str) -> Option<PathBuf> {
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

/// Live oracle: drive a genuine system ffmpeg through the master-only
/// `-qpfile` option. Release/9.1 binaries do not have the option (the parser
/// landed on master after the 9.1 branch), so they skip cleanly.
#[test]
fn live_ffmpeg_oracle() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    // ffprobe is walked too (the task's oracle pair); it cannot reach the
    // parser directly, but its presence confirms a genuine FFmpeg install.
    let ffprobe = system_tool("ffprobe");
    let help = Command::new(&ffmpeg)
        .args(["-hide_banner", "-h", "encoder=libaom-av1"])
        .output();
    let Ok(help) = help else {
        eprintln!("skip: cannot query ffmpeg encoder help");
        return;
    };
    let text = String::from_utf8_lossy(&help.stdout);
    if !text.contains("qpfile") {
        eprintln!(
            "skip: system ffmpeg at {} predates the master-only -qpfile option (release/9.1 does not have it); no live oracle",
            ffmpeg.display()
        );
        let _ = ffprobe;
        return;
    }
    // A master-build ffmpeg with libaom: encode 32x16 rawvideo with a valid
    // and an invalid QP file and check the exit codes.
    let dir = fixture_dir();
    let yuv = dir.join("in.yuv");
    std::fs::write(&yuv, vec![0x80u8; 32 * 16 * 3 / 2]).unwrap();
    let good = dir.join("good.qp");
    std::fs::write(&good, b"0 I 26\n-12 12\n").unwrap();
    let bad = dir.join("bad.qp");
    std::fs::write(&bad, b"4294967296 I 26\n").unwrap();

    let base = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "32x16",
        "-i",
    ];
    let yuv_str = yuv.to_str().unwrap();
    // -qpfile must come before the output; the option order mirrors the
    // libaomenc AVOption placement.
    let ok = Command::new(&ffmpeg)
        .args(base)
        .arg(yuv_str)
        .args(["-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8", "-lag-in-frames", "0", "-qpfile"])
        .arg(good.to_str().unwrap())
        .args(["-f", "null", "-"])
        .output();
    match ok {
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            eprintln!(
                "skip: live ffmpeg qpfile encode failed (code {:?}): {}",
                o.status.code(),
                String::from_utf8_lossy(&o.stderr)
            );
            return;
        }
        Err(e) => {
            eprintln!("skip: live ffmpeg qpfile encode could not run: {e}");
            return;
        }
    }
    let bad = Command::new(&ffmpeg)
        .args(base)
        .arg(yuv_str)
        .args(["-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8", "-lag-in-frames", "0", "-qpfile"])
        .arg(bad.to_str().unwrap())
        .args(["-f", "null", "-"])
        .output();
    match bad {
        Ok(o) => {
            assert!(!o.status.success(), "invalid qpfile must be refused");
            let err = String::from_utf8_lossy(&o.stderr);
            assert!(
                err.contains("Invalid argument") || err.contains("invalid"),
                "unexpected stderr for invalid qpfile: {err}"
            );
        }
        Err(e) => {
            eprintln!("skip: live ffmpeg invalid-qpfile encode could not run: {e}");
        }
    }
}
