//! Oracle differential for [`rustmpeg_filter::textutils`] — the
//! `libavfilter/textutils.c` helpers (FFmpeg `release/9.1`).
//!
//! # Oracle
//!
//! The fixture (`fixtures/oracle_filter_textutils.hex`) is the hex of the
//! stdout of a gcc-compiled (`-O2 -fwrapv`) C harness that `#include`s the
//! **verbatim** release/9.1 `libavfilter/textutils.c` (so the file-scope
//! static functions `ff_expand_text_function_internal()` /
//! `ff_expand_text_function()` are visible) and links the static FFmpeg
//! 9.1 `libavutil` installed in `/home/vscode/ffmpeg9-inst`:
//!
//! ```text
//! gcc -O2 -fwrapv -Wall -Wextra \
//!     -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9-inst/include -I. \
//!     -o /tmp/opencode/textutils/harness harness.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lz -latomic -pthread \
//!     -Wl,--wrap=av_gettime
//! TZ=UTC /tmp/opencode/textutils/harness > oracle.txt
//! ```
//!
//! `av_gettime()` is wrapped with a per-case constant so `ff_print_time()`
//! is deterministic; `TZ=UTC` makes `localtime_r()` == `gmtime_r()` so the
//! Rust port (which has no timezone database) matches both.  The harness
//! lives in `tests/oracle_filter_textutils/` (`harness.c`, verbatim
//! `textutils.c` + `textutils.h`, `README.md`); see its `README.md` for
//! regeneration.  This test replays the identical scenario against
//! `rustmpeg_filter::textutils` and compares the transcript byte-for-byte.
//!
//! # Wire format
//!
//! One record per case (all integers/f64 native little-endian x86-64):
//!
//! ```text
//! CASE <kind> <name>
//! IN <hex of the exact bytes the Rust side reconstructs as input>
//! OUT <hex of the exact bytes the Rust side must produce>
//! ```
//!
//! Kinds (see `harness.c` for the authoritative layout):
//!
//! * `expand`        in: u32 size_max, u32 text_len, text bytes
//!                   out: i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes
//! * `expand_null`   in: u32 size_max
//! * `expand_func`   in: u32 start_pos, u32 text_len, text bytes, u32 size_max
//!                   out: i32 ret, u32 new_pos, u32 bp_len, u32 bp_size,
//!                        u32 nbytes, bytes
//! * `print_pts`     in: f64 pts, u8 has_delta, optstr delta, str fmt,
//!                   optstr strftime_fmt
//! * `print_time`    in: i64 fake_unow, u8 localtime, optstr strftime_fmt
//! * `print_eval_expr` in: u32 expr_len, expr bytes, f64 x, f64 y, f64 z
//! * `print_fmt_expr` in: u32 expr_len, expr bytes, f64 x, f64 y, f64 z,
//!                   u8 format, i32 positions
//! * `load_textfile` in: u32 mode, u32 content_len, content bytes
//!                   out: i32 ret, u32 has_size, u32 text_size,
//!                        u32 text_len, text bytes
//! * `is_newline`    in: u32 c               out: i32 result
//!
//! `optstr` is u8 present, then a length-prefixed string.  The expansion
//! function table (`echo`, `concat`, `upper`, `const`, `fail`, `many`,
//! `empty`) and the eval tables (`x`/`y`/`z`, `add2`/`mul2`/`ctxadd`/
//! `bad`) are fixed and mirrored verbatim in both harness and test.
//!
//! # Coverage
//!
//! 3575 cases: every expansion escape/quote/overflow path (including the
//! 16-token `argv` drop quirk, embedded NULs, UTF-8, AVBPrint
//! COUNT_ONLY/AUTOMATIC/truncated buffers), `flt`/`hms`/`hms24hh` over
//! NaN/Inf/i64-boundary doubles, `gmtime`/`localtime` over 8 strftime
//! formats and 16 timestamps, 24 delta strings, `%[1-6]N` fractional
//! seconds over 12 fake times × 35 formats × localtime/UTC, 76
//! expressions × 9 variable triples, 28 values × 8 format chars × 6
//! zero-pad widths, 19 file contents × 11 load modes, and the newline
//! predicate.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unnested_or_patterns
)]

use std::any::Any;

use rustmpeg_filter::textutils::{
    ff_expand_text, ff_expand_text_function, ff_is_newline, ff_load_textfile,
    ff_print_eval_expr, ff_print_formatted_eval_expr, ff_print_pts, ff_print_time_at,
    FFExpandTextContext, FFExpandTextFunction,
};
use rustmpeg_util::bprint::{AVBPrint, AV_BPRINT_SIZE_UNLIMITED};
use rustmpeg_util::eval::ExprFunc2;
use rustmpeg_util::opt::OptObject;

const FIXTURE: &str = include_str!("fixtures/oracle_filter_textutils.hex");

// ------------------------------------------------------------------ hex IO

fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(v),
            Some(h) => {
                out.push(h << 4 | v);
                hi = None;
            }
        }
    }
    out
}

// --------------------------------------------------------------- fixture IO

struct Case {
    kind: String,
    name: String,
    input: Vec<u8>,
    output: Vec<u8>,
}

fn parse_fixture() -> Vec<Case> {
    let text = String::from_utf8(unhex(FIXTURE)).expect("fixture decodes as UTF-8");
    let mut cases = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        if line == "DONE" {
            break;
        }
        let mut it = line.split(' ');
        assert_eq!(it.next(), Some("CASE"), "bad case line {line:?}");
        let kind = it.next().expect("kind").to_string();
        let name = it.next().expect("name").to_string();
        let in_line = lines.next().expect("IN line");
        let out_line = lines.next().expect("OUT line");
        assert!(in_line.starts_with("IN "), "bad IN line {in_line:?}");
        assert!(out_line.starts_with("OUT "), "bad OUT line {out_line:?}");
        cases.push(Case {
            kind,
            name,
            input: unhex(&in_line[3..]),
            output: unhex(&out_line[4..]),
        });
    }
    cases
}

// ------------------------------------------------------------- binary reader

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        s
    }

    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
    }

    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take(8).try_into().unwrap())
    }

    fn string(&mut self) -> &'a str {
        let n = self.u32() as usize;
        std::str::from_utf8(self.take(n)).unwrap()
    }

    fn optstr(&mut self) -> Option<&'a str> {
        if self.u8() != 0 {
            Some(self.string())
        } else {
            None
        }
    }
}

// ------------------------------------------------------------ binary writer

#[derive(Default)]
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.u32(v as u32);
    }

    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    /// The C harness' `buf_bprint`: bp.len, bp.size, the bytes
    /// `as_bytes()` exposes (min(len, size-1)), then those bytes.
    fn bprint(&mut self, bp: &AVBPrint) {
        let n = if bp.len() < bp.size() {
            bp.len()
        } else if bp.size() > 0 {
            bp.size() - 1
        } else {
            0
        };
        self.u32(bp.len());
        self.u32(bp.size());
        self.u32(n);
        self.bytes(&bp.as_bytes()[..n as usize]);
    }
}

// ------------------------------------------------- expansion function table

fn fn_echo(
    _ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    _name: &str,
    argc: u32,
    args: &[String],
) -> i32 {
    if argc >= 1 {
        bp.av_bprintf(format_args!("{}", args[0]));
    }
    0
}

fn fn_concat(
    _ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    _name: &str,
    _argc: u32,
    args: &[String],
) -> i32 {
    for (i, arg) in args.iter().enumerate() {
        if i != 0 {
            bp.av_bprintf(format_args!("|"));
        }
        bp.av_bprintf(format_args!("{}", arg));
    }
    0
}

fn fn_upper(
    _ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    _name: &str,
    argc: u32,
    args: &[String],
) -> i32 {
    if argc >= 1 {
        for &b in args[0].as_bytes() {
            bp.av_bprint_chars(b.to_ascii_uppercase(), 1);
        }
    }
    0
}

fn fn_const(
    _ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    _name: &str,
    _argc: u32,
    _args: &[String],
) -> i32 {
    bp.av_bprintf(format_args!("CONST"));
    0
}

fn fn_fail(
    _ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    _name: &str,
    _argc: u32,
    _args: &[String],
) -> i32 {
    bp.av_bprintf(format_args!("PARTIAL"));
    -5
}

fn fn_many(
    _ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    _name: &str,
    argc: u32,
    _args: &[String],
) -> i32 {
    bp.av_bprintf(format_args!("{}", argc));
    0
}

fn fn_empty(
    _ctx: Option<&OptObject>,
    _bp: &mut AVBPrint,
    _name: &str,
    _argc: u32,
    _args: &[String],
) -> i32 {
    0
}

fn functions() -> Vec<FFExpandTextFunction> {
    vec![
        FFExpandTextFunction {
            name: "echo".to_string(),
            argc_min: 1,
            argc_max: 1,
            func: fn_echo,
        },
        FFExpandTextFunction {
            name: "concat".to_string(),
            argc_min: 0,
            argc_max: 16,
            func: fn_concat,
        },
        FFExpandTextFunction {
            name: "upper".to_string(),
            argc_min: 1,
            argc_max: 1,
            func: fn_upper,
        },
        FFExpandTextFunction {
            name: "const".to_string(),
            argc_min: 0,
            argc_max: 0,
            func: fn_const,
        },
        FFExpandTextFunction {
            name: "fail".to_string(),
            argc_min: 0,
            argc_max: 0,
            func: fn_fail,
        },
        FFExpandTextFunction {
            name: "many".to_string(),
            argc_min: 0,
            argc_max: 100,
            func: fn_many,
        },
        FFExpandTextFunction {
            name: "empty".to_string(),
            argc_min: 0,
            argc_max: 0,
            func: fn_empty,
        },
    ]
}

// --------------------------------------------------------------- eval table

#[derive(Debug)]
struct EvalCtx {
    base: f64,
}

fn fun_add2(_opaque: &mut (dyn Any + 'static), a: f64, b: f64) -> f64 {
    a + b
}

fn fun_mul2(_opaque: &mut (dyn Any + 'static), a: f64, b: f64) -> f64 {
    a * b
}

fn fun_ctxadd(opaque: &mut (dyn Any + 'static), a: f64, b: f64) -> f64 {
    let ctx = opaque.downcast_mut::<EvalCtx>().expect("EvalCtx");
    a + b + ctx.base
}

fn fun_bad(_opaque: &mut (dyn Any + 'static), _a: f64, _b: f64) -> f64 {
    f64::NAN
}

const VAR_NAMES: [&str; 3] = ["x", "y", "z"];
const FUN_NAMES: [&str; 4] = ["add2", "mul2", "ctxadd", "bad"];
const FUN_VALUES: [ExprFunc2; 4] = [fun_add2, fun_mul2, fun_ctxadd, fun_bad];

// ------------------------------------------------------------------ runners

fn run_expand(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let size_max = r.u32();
    let text_len = r.u32() as usize;
    let text = std::str::from_utf8(r.take(text_len)).unwrap();
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, size_max);
    let funcs = functions();
    let ctx = FFExpandTextContext {
        log_ctx: None,
        functions: &funcs,
    };
    let ret = ff_expand_text(&ctx, Some(text), &mut bp);
    let mut w = Writer::default();
    w.i32(ret);
    w.bprint(&bp);
    w.buf
}

fn run_expand_null(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let size_max = r.u32();
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, size_max);
    let funcs = functions();
    let ctx = FFExpandTextContext {
        log_ctx: None,
        functions: &funcs,
    };
    let ret = ff_expand_text(&ctx, None, &mut bp);
    let mut w = Writer::default();
    w.i32(ret);
    w.bprint(&bp);
    w.buf
}

fn run_expand_func(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let start_pos = r.u32() as usize;
    let text_len = r.u32() as usize;
    let text = std::str::from_utf8(r.take(text_len)).unwrap();
    let size_max = r.u32();
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, size_max);
    let funcs = functions();
    let ctx = FFExpandTextContext {
        log_ctx: None,
        functions: &funcs,
    };
    let mut rest = &text[start_pos..];
    let ret = ff_expand_text_function(&ctx, &mut bp, &mut rest);
    let new_pos = text.len() - rest.len();
    let mut w = Writer::default();
    w.i32(ret);
    w.u32(new_pos as u32);
    w.bprint(&bp);
    w.buf
}

fn run_print_pts(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let pts = r.f64();
    let _has_delta = r.u8();
    let delta = r.optstr();
    let fmt = r.string();
    let strftime_fmt = r.optstr();
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    let ret = ff_print_pts(None, &mut bp, pts, delta, fmt, strftime_fmt);
    let mut w = Writer::default();
    w.i32(ret);
    w.bprint(&bp);
    w.buf
}

fn run_print_time(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let unow = r.i64();
    let localtime = r.u8() as i8;
    let strftime_fmt = r.optstr();
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    let ret = ff_print_time_at(None, &mut bp, strftime_fmt, localtime, unow);
    let mut w = Writer::default();
    w.i32(ret);
    w.bprint(&bp);
    w.buf
}

fn run_print_eval_expr(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let expr_len = r.u32() as usize;
    let expr = std::str::from_utf8(r.take(expr_len)).unwrap();
    let x = r.f64();
    let y = r.f64();
    let z = r.f64();
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    let mut eval_ctx = EvalCtx { base: 100.0 };
    let var_values = [x, y, z];
    let ret = ff_print_eval_expr(
        None,
        &mut bp,
        expr,
        &FUN_NAMES,
        &FUN_VALUES,
        &VAR_NAMES,
        &var_values,
        &mut eval_ctx as &mut dyn Any,
    );
    let mut w = Writer::default();
    w.i32(ret);
    w.bprint(&bp);
    w.buf
}

fn run_print_fmt_expr(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let expr_len = r.u32() as usize;
    let expr = std::str::from_utf8(r.take(expr_len)).unwrap();
    let x = r.f64();
    let y = r.f64();
    let z = r.f64();
    let format = r.u8() as char;
    let positions = r.i32();
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    let mut eval_ctx = EvalCtx { base: 100.0 };
    let var_values = [x, y, z];
    let ret = ff_print_formatted_eval_expr(
        None,
        &mut bp,
        expr,
        &FUN_NAMES,
        &FUN_VALUES,
        &VAR_NAMES,
        &var_values,
        &mut eval_ctx as &mut dyn Any,
        format,
        positions,
    );
    let mut w = Writer::default();
    w.i32(ret);
    w.bprint(&bp);
    w.buf
}

fn run_load_textfile(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let mode = r.u32();
    let content_len = r.u32() as usize;
    let content = r.take(content_len);
    let path = std::env::temp_dir().join("rustmpeg_textutils_oracle_tmp.txt");
    let missing = std::env::temp_dir().join("rustmpeg_textutils_oracle_nonexistent.txt");
    let path = if mode == 5 { &missing } else { &path };
    if mode == 5 {
        let _ = std::fs::remove_file(&missing);
    } else {
        let mut data = content.to_vec();
        match mode {
            1 | 7 | 10 => data.push(b'\n'),
            2 | 9 => data.push(b'\r'),
            3 => data.push(0x0c),
            4 => data.push(0x0b),
            8 => {
                data.push(b'\n');
                data.push(b'\n');
            }
            _ => {}
        }
        std::fs::write(path, &data).unwrap();
    }
    let mut text: Option<Vec<u8>> = None;
    let mut text_size = 0usize;
    let text_size_p = if mode == 7 { None } else { Some(&mut text_size) };
    let ret = ff_load_textfile(
        None,
        path.to_str().unwrap(),
        &mut text,
        text_size_p,
    );
    let mut w = Writer::default();
    w.i32(ret);
    w.u32(if mode == 7 { 0 } else { 1 });
    w.u32(text_size as u32);
    if ret == 0 {
        let t = text.as_ref().unwrap();
        w.u32(text_size as u32);
        w.bytes(&t[..text_size]);
    } else {
        w.u32(0);
    }
    w.buf
}

fn run_is_newline(input: &[u8]) -> Vec<u8> {
    let mut r = Reader::new(input);
    let c = r.u32();
    let mut w = Writer::default();
    w.i32(i32::from(ff_is_newline(c)));
    w.buf
}

// -------------------------------------------------------------------- test

#[test]
fn oracle_textutils() {
    let cases = parse_fixture();
    assert!(!cases.is_empty(), "empty fixture");
    for case in &cases {
        let got = match case.kind.as_str() {
            "expand" => run_expand(&case.input),
            "expand_null" => run_expand_null(&case.input),
            "expand_func" => run_expand_func(&case.input),
            "print_pts" => run_print_pts(&case.input),
            "print_time" => run_print_time(&case.input),
            "print_eval_expr" => run_print_eval_expr(&case.input),
            "print_fmt_expr" => run_print_fmt_expr(&case.input),
            "load_textfile" => run_load_textfile(&case.input),
            "is_newline" => run_is_newline(&case.input),
            other => panic!("unknown kind {other}"),
        };
        assert_eq!(
            got, case.output,
            "case {} {}: input {}",
            case.kind,
            case.name,
            hex(&case.input)
        );
    }
}

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}
