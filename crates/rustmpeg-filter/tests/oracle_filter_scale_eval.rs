//! Oracle differential for `scale_eval` — `libavfilter/scale_eval.c`
//! (FFmpeg release/9.1), the width/height expression evaluation and
//! aspect-ratio adjustment used by the `scale` filter.
//!
//! # Oracle
//!
//! A gcc-compiled (`-O2 -fwrapv`) C harness `#include`s the **verbatim**
//! release/9.1 `libavfilter/scale_eval.c` from the configured build tree at
//! `/home/vscode/ffmpeg9` (version 08fe207) and drives:
//!
//! * the metadata (`var_names[]`, `var_name`, `SCALE_FORCE_OAR_*`),
//! * the static `eval_dimension()` over a hand-built `var_values` matrix,
//! * `ff_scale_eval_dimensions()` over a (w_expr, h_expr, link) matrix,
//! * `ff_scale_adjust_dimensions()` over a (ret_w, ret_h, oar, fdb, w_adj,
//!   inlink) matrix.
//!
//! Only `scale_eval.c`'s own `av_log` messages are captured (the expression
//! parser's `av_log` output is not reproduced by the Rust util eval port),
//! so the C callback filters on the two message prefixes.  The transcript is
//! embedded verbatim (`fixtures/oracle_filter_scale_eval.txt`) and replayed
//! against the Rust port; the full transcript must match byte-for-byte.
//!
//! ```text
//! # from the configured FFmpeg 9.1 build tree:
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
//!     -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
//!     -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
//!     -DHAVE_AV_CONFIG_H -std=c17 \
//!     harness.c $FF9/libavfilter/libavfilter.a $FF9/libavformat/libavformat.a \
//!     $FF9/libavcodec/libavcodec.a $FF9/libswscale/libswscale.a \
//!     $FF9/libswresample/libswresample.a $FF9/libavutil/libavutil.a \
//!     -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o harness
//! ./harness > transcript.txt
//! ```
//!
//! The harness source lives in the scratch directory
//! `/tmp/opencode/scale_eval_oracle/harness.c` (`build.sh` builds + runs it).
//!
//! # Coverage
//!
//! * `eval_dimension`: every variable (`in_w/iw`, `in_h/ih`, `out_w/ow`,
//!   `out_h/oh`, `a`, `sar`, `dar`, `hsub/vsub`, `ohsub/ovsub`), truncation
//!   toward zero (incl. `-0.5`/`0.5` -> in_dimension), the INT32 range
//!   guard (both bounds, ±1 over), NaN/inf rejection, the full builtin
//!   function set (math, comparison, `st`/`ld`, deterministic `random`/
//!   `randomi`, `taylor`, `root`, `mod`, `gauss`, `squish`, `bitand`/
//!   `bitor`, `clip` min>max NaN), whitespace stripping (`1 2` -> 12),
//!   hex floats (`0x10`), embedded NUL truncation, and the parse-error
//!   paths (empty, unknown identifier, trailing operators, paren imbalance,
//!   wrong arity).
//! * `ff_scale_eval_dimensions`: literal/arithmetic expressions, aspect
//!   ratio variables (SAR 0/1, 1/0, 4/0, negative), all chroma-subsampling
//!   combinations (yuv420p/422p/444p/410p/411p/rgb24/nv12/rgba/10le/gbrp,
//!   in != out), the two-pass width evaluation (`ow`-dependent heights,
//!   self-referencing `ow`/`oh` failures with the exact log message),
//!   zero-size links, and the fail-path log for both the height and the
//!   re-evaluated width.
//! * `ff_scale_adjust_dimensions`: `-1`/`-n` dimension synthesis (both
//!   axes, mixed), `w_adj` scaling (0, negative, NaN payload, ±inf,
//!   subnormal, 1±eps, 1e10, 1e30 -> `cvttsd2si` INT64_MIN), OAR
//!   decrease/increase with `force_divisible_by` 0/1/2/3/7/16/-2 (round
//!   down/up, the `av_rescale` c<=0 and b<0 INT64_MIN sentinels and their
//!   wrapping products), non-decrease OAR values (3/-1/99 -> increase
//!   branch), int32 overflow rejection, zero-size input links, and the
//!   exact "Rescaled dimensions WxH are invalid" log message.

use std::sync::Mutex;

use rustmpeg_filter::avfilter::AVFilterLink;
use rustmpeg_filter::scale_eval::{
    eval_dimension, ff_scale_adjust_dimensions, ff_scale_eval_dimensions, VAR_A, VAR_DAR,
    VAR_HSUB, VAR_IH, VAR_IN_H, VAR_IN_W, VAR_IW, VAR_OH, VAR_OHSUB, VAR_OUT_H, VAR_OUT_W,
    VAR_OW, VAR_OVSUB, VAR_SAR, VAR_VSUB, VAR_NAMES, VARS_NB, SCALE_FORCE_OAR_DISABLE,
    SCALE_FORCE_OAR_DECREASE, SCALE_FORCE_OAR_INCREASE, SCALE_FORCE_OAR_NB,
};
use rustmpeg_util::log::{
    av_log_default_callback, av_log_set_callback, av_log_set_level, AV_LOG_QUIET,
};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::OptObject;

/// The gcc-compiled verbatim-C transcript (see module docs).
const TRANSCRIPT: &str = include_str!("fixtures/oracle_filter_scale_eval.txt");

// ---------------------------------------------------------------------------
// log capture (only scale_eval.c's own messages are emitted by the port)
// ---------------------------------------------------------------------------
static LOG_MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn capture_log(_avcl: Option<&OptObject>, _level: i32, msg: &str) {
    LOG_MESSAGES.lock().unwrap().push(msg.to_string());
}

fn log_take() -> String {
    let mut v = LOG_MESSAGES.lock().unwrap();
    let s = v.concat();
    v.clear();
    s
}

/// C `%s` + the harness escaper: stop at the first NUL, escape newline,
/// backslash, quote and non-printables as `\xNN`.
fn esc(s: &str) -> String {
    let mut out = String::new();
    for &b in s.as_bytes() {
        if b == 0 {
            break;
        }
        match b {
            b'\n' => out.push_str("\\n"),
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            32..=126 => out.push(b as char),
            _ => out.push_str(&format!("\\x{b:02x}")),
        }
    }
    out
}

fn setup_link(w: i32, h: i32, format: i32, sar_num: i32, sar_den: i32) -> AVFilterLink {
    let mut l = AVFilterLink::default();
    l.w = w;
    l.h = h;
    l.format = format;
    l.sample_aspect_ratio = AVRational::new(sar_num, sar_den);
    l
}

// ---------------------------------------------------------------------------
// metadata
// ---------------------------------------------------------------------------
fn replay_metadata(out: &mut String) {
    out.push_str("## metadata\n");
    out.push_str("var_names:");
    for n in VAR_NAMES {
        out.push(' ');
        out.push_str(n);
    }
    out.push('\n');
    out.push_str(&format!("VARS_NB={VARS_NB}\n"));
    out.push_str(&format!(
        "SCALE_FORCE_OAR_DISABLE={SCALE_FORCE_OAR_DISABLE} SCALE_FORCE_OAR_DECREASE={SCALE_FORCE_OAR_DECREASE} SCALE_FORCE_OAR_INCREASE={SCALE_FORCE_OAR_INCREASE} SCALE_FORCE_OAR_NB={SCALE_FORCE_OAR_NB}\n"
    ));
    out.push_str(&format!(
        "enum: VAR_IN_W={VAR_IN_W} VAR_IW={VAR_IW} VAR_IN_H={VAR_IN_H} VAR_IH={VAR_IH} VAR_OUT_W={VAR_OUT_W} VAR_OW={VAR_OW} VAR_OUT_H={VAR_OUT_H} VAR_OH={VAR_OH} VAR_A={VAR_A} VAR_SAR={VAR_SAR} VAR_DAR={VAR_DAR} VAR_HSUB={VAR_HSUB} VAR_VSUB={VAR_VSUB} VAR_OHSUB={VAR_OHSUB} VAR_OVSUB={VAR_OVSUB}\n"
    ));
}

// ---------------------------------------------------------------------------
// eval_dimension (static)
// ---------------------------------------------------------------------------
fn run_eval_dimension(out: &mut String, tag: &str, expr: &str, vv: &[f64; VARS_NB], in_dim: i32) {
    let mut od = -12345;
    LOG_MESSAGES.lock().unwrap().clear();
    let ret = eval_dimension(None, expr, vv, in_dim, &mut od);
    let log = esc(&log_take());
    out.push_str(&format!(
        "edd({tag} expr='{}' in={in_dim}) ret={ret} out={od} log=[{log}]\n",
        esc(expr)
    ));
}

/// fill var_values the way ff_scale_eval_dimensions does
fn base_vv(
    vv: &mut [f64; VARS_NB],
    in_w: i32,
    in_h: i32,
    out_w: f64,
    out_h: f64,
    sar_num: i32,
    sar_den: i32,
) {
    vv.fill(0.0);
    vv[VAR_IN_W] = in_w as f64;
    vv[VAR_IW] = in_w as f64;
    vv[VAR_IN_H] = in_h as f64;
    vv[VAR_IH] = in_h as f64;
    vv[VAR_OUT_W] = out_w;
    vv[VAR_OW] = out_w;
    vv[VAR_OUT_H] = out_h;
    vv[VAR_OH] = out_h;
    vv[VAR_A] = in_w as f64 / in_h as f64;
    vv[VAR_SAR] = if sar_num != 0 {
        sar_num as f64 / sar_den as f64
    } else {
        1.0
    };
    vv[VAR_DAR] = vv[VAR_A] * vv[VAR_SAR];
    vv[VAR_HSUB] = 2.0;
    vv[VAR_VSUB] = 2.0;
    vv[VAR_OHSUB] = 2.0;
    vv[VAR_OVSUB] = 2.0;
}

fn replay_eval_dimension(out: &mut String) {
    let mut vv = [0.0f64; VARS_NB];
    out.push_str("## eval_dimension\n");

    base_vv(&mut vv, 1920, 1080, 0.0, 0.0, 0, 1);
    run_eval_dimension(out, "A", "iw", &vv, 100);
    run_eval_dimension(out, "B", "ih", &vv, 100);
    run_eval_dimension(out, "C", "iw+1", &vv, 100);
    run_eval_dimension(out, "D", "ow", &vv, 100);
    run_eval_dimension(out, "E", "oh", &vv, 100);
    run_eval_dimension(out, "F", "a", &vv, 100);
    run_eval_dimension(out, "G", "sar", &vv, 100);
    run_eval_dimension(out, "H", "dar", &vv, 100);
    run_eval_dimension(out, "I", "hsub", &vv, 100);
    run_eval_dimension(out, "J", "vsub", &vv, 100);
    run_eval_dimension(out, "K", "ohsub", &vv, 100);
    run_eval_dimension(out, "L", "ovsub", &vv, 100);

    base_vv(&mut vv, 0, 0, 0.0, 0.0, 0, 1);
    run_eval_dimension(out, "M", "iw", &vv, 100);
    run_eval_dimension(out, "N", "iw+0.5", &vv, 100);
    run_eval_dimension(out, "O", "iw-0.5", &vv, 100);
    run_eval_dimension(out, "P", "iw+1", &vv, 100);

    base_vv(&mut vv, 101, 101, 0.0, 0.0, 0, 1);
    run_eval_dimension(out, "Q", "iw*0.5", &vv, 100);
    run_eval_dimension(out, "R", "iw*0.4", &vv, 100);
    run_eval_dimension(out, "S", "iw*0.6", &vv, 100);
    run_eval_dimension(out, "T", "iw/3", &vv, 100);
    run_eval_dimension(out, "U", "trunc(iw/3)", &vv, 100);
    run_eval_dimension(out, "V", "floor(iw/3)", &vv, 100);
    run_eval_dimension(out, "W", "ceil(iw/3)", &vv, 100);
    run_eval_dimension(out, "X", "round(iw/3)", &vv, 100);

    base_vv(&mut vv, 1920, 1080, 640.0, 480.0, 4, 3);
    run_eval_dimension(out, "Y", "ow+oh", &vv, 100);
    run_eval_dimension(out, "Z", "ow-oh", &vv, 100);
    run_eval_dimension(out, "AA", "ow/oh", &vv, 100);
    run_eval_dimension(out, "AB", "a*ih", &vv, 100);
    run_eval_dimension(out, "AC", "dar*ih", &vv, 100);
    run_eval_dimension(out, "AD", "iw*sar", &vv, 100);
    run_eval_dimension(out, "AE", "sar", &vv, 100);
    run_eval_dimension(out, "AF", "dar", &vv, 100);
    run_eval_dimension(out, "AG", "iw/(sar)", &vv, 100);

    base_vv(&mut vv, 1920, 1080, 0.0, 0.0, 1, 0);
    run_eval_dimension(out, "AH", "sar", &vv, 100);
    base_vv(&mut vv, 1920, 1080, 0.0, 0.0, 4, 0);
    run_eval_dimension(out, "AI", "sar", &vv, 100);
    base_vv(&mut vv, 1920, 1080, 0.0, 0.0, 1, 2);
    run_eval_dimension(out, "AJ", "iw*sar", &vv, 100);
    base_vv(&mut vv, 1920, 1080, 0.0, 0.0, -4, 3);
    run_eval_dimension(out, "AK", "iw*sar", &vv, 100);

    // range checks
    base_vv(&mut vv, 1920, 1080, 0.0, 0.0, 0, 1);
    run_eval_dimension(out, "AL", "2147483647", &vv, 100);
    run_eval_dimension(out, "AM", "2147483648", &vv, 100);
    run_eval_dimension(out, "AN", "-2147483648", &vv, 100);
    run_eval_dimension(out, "AO", "-2147483649", &vv, 100);
    run_eval_dimension(out, "AP", "1e10", &vv, 100);
    run_eval_dimension(out, "AQ", "1/0", &vv, 100);
    run_eval_dimension(out, "AR", "0/0", &vv, 100);
    run_eval_dimension(out, "AS", "iw/0", &vv, 100);
    run_eval_dimension(out, "AT", "-iw", &vv, 100);
    run_eval_dimension(out, "AU", "iw+ih", &vv, 100);
    run_eval_dimension(out, "AV", "(iw+ih)/2", &vv, 100);

    // functions / operators
    base_vv(&mut vv, 1920, 1080, 0.0, 0.0, 0, 1);
    run_eval_dimension(out, "AW", "sqrt(iw)", &vv, 100);
    run_eval_dimension(out, "AX", "pow(iw,0.5)", &vv, 100);
    run_eval_dimension(out, "AY", "iw^0.5", &vv, 100);
    run_eval_dimension(out, "AZ", "max(iw,ih)", &vv, 100);
    run_eval_dimension(out, "BA", "min(iw,ih)", &vv, 100);
    run_eval_dimension(out, "BB", "if(gt(iw,1000),iw/2,iw)", &vv, 100);
    run_eval_dimension(out, "BC", "if(lt(ih,1000),ih*2,ih)", &vv, 100);
    run_eval_dimension(out, "BD", "clip(iw,100,2000)", &vv, 100);
    run_eval_dimension(out, "BE", "clip(iw,100,1000)", &vv, 100);
    run_eval_dimension(out, "BF", "lerp(iw,ih,0.5)", &vv, 100);
    run_eval_dimension(out, "BG", "lerp(iw,ih,0.25)", &vv, 100);
    run_eval_dimension(out, "BH", "hypot(iw,ih)", &vv, 100);
    run_eval_dimension(out, "BI", "gcd(iw,ih)", &vv, 100);
    run_eval_dimension(out, "BJ", "sgn(iw-ih)", &vv, 100);
    run_eval_dimension(out, "BK", "sgn(ih-iw)", &vv, 100);
    run_eval_dimension(out, "BL", "isnan(iw)", &vv, 100);
    run_eval_dimension(out, "BM", "isinf(iw)", &vv, 100);
    run_eval_dimension(out, "BN", "not(iw)", &vv, 100);
    run_eval_dimension(out, "BO", "between(iw,1000,2000)", &vv, 100);
    run_eval_dimension(out, "BP", "between(ih,1000,2000)", &vv, 100);
    run_eval_dimension(out, "BQ", "iw&1", &vv, 100);
    run_eval_dimension(out, "BR", "iw|1", &vv, 100);
    run_eval_dimension(out, "BS", "iw,ih", &vv, 100);
    run_eval_dimension(out, "BT", "st(0,iw);ld(0)", &vv, 100);
    run_eval_dimension(out, "BU", "st(0,iw)", &vv, 100);
    run_eval_dimension(out, "BV", "ld(0)", &vv, 100);
    run_eval_dimension(out, "BW", "random(0)", &vv, 100);
    run_eval_dimension(out, "BX", "random(1)", &vv, 100);
    run_eval_dimension(out, "BY", "randomi(0,100)", &vv, 100);
    run_eval_dimension(out, "BZ", "random(0)+random(0)", &vv, 100);
    run_eval_dimension(out, "CA", "print(iw)", &vv, 100);
    run_eval_dimension(out, "CB", "while(0,ih)", &vv, 100);
    run_eval_dimension(out, "CC", "1e3", &vv, 100);
    run_eval_dimension(out, "CD", "0x10", &vv, 100);
    run_eval_dimension(out, "CE", "1.5e2", &vv, 100);
    run_eval_dimension(out, "CF", ".5", &vv, 100);
    run_eval_dimension(out, "CG", "5.", &vv, 100);
    run_eval_dimension(out, "CH", "+iw", &vv, 100);
    run_eval_dimension(out, "CI", "--iw", &vv, 100);
    run_eval_dimension(out, "CJ", "pi", &vv, 100);
    run_eval_dimension(out, "CK", "e", &vv, 100);
    run_eval_dimension(out, "CL", "iw pi", &vv, 100);

    // more builtins (func2 / misc)
    base_vv(&mut vv, 1920, 1080, 0.0, 0.0, 0, 1);
    run_eval_dimension(out, "DA", "bitand(iw,1)", &vv, 100);
    run_eval_dimension(out, "DB", "bitor(iw,1)", &vv, 100);
    run_eval_dimension(out, "DC", "bitand(iw,ih)", &vv, 100);
    run_eval_dimension(out, "DD", "atan2(iw,ih)", &vv, 100);
    run_eval_dimension(out, "DE", "randomi(0,0,100)", &vv, 100);
    run_eval_dimension(out, "DF", "randomi(1,0,100)", &vv, 100);
    run_eval_dimension(out, "DG", "taylor(1,0.5)", &vv, 100);
    run_eval_dimension(out, "DH", "taylor(1,0.5,0)", &vv, 100);
    run_eval_dimension(out, "DI", "root(iw,2)", &vv, 100);
    run_eval_dimension(out, "DJ", "mod(iw,3)", &vv, 100);
    run_eval_dimension(out, "DK", "mod(iw,0)", &vv, 100);
    run_eval_dimension(out, "DL", "gauss(0)", &vv, 100);
    run_eval_dimension(out, "DM", "gauss(1)", &vv, 100);
    run_eval_dimension(out, "DN", "squish(iw)", &vv, 100);
    run_eval_dimension(out, "DO", "eq(iw,ih)", &vv, 100);
    run_eval_dimension(out, "DP", "eq(iw,iw)", &vv, 100);
    run_eval_dimension(out, "DQ", "gte(iw,ih)", &vv, 100);
    run_eval_dimension(out, "DR", "lte(iw,ih)", &vv, 100);
    run_eval_dimension(out, "DS", "gt(iw,ih)", &vv, 100);
    run_eval_dimension(out, "DT", "lt(iw,ih)", &vv, 100);
    run_eval_dimension(out, "DU", "ifnot(iw)", &vv, 100);
    run_eval_dimension(out, "DV", "ifnot(ih)", &vv, 100);
    run_eval_dimension(out, "DW", "abs(iw-ih)", &vv, 100);
    run_eval_dimension(out, "DX", "log(iw)", &vv, 100);
    run_eval_dimension(out, "DY", "exp(0)", &vv, 100);
    run_eval_dimension(out, "DZ", "exp(1)", &vv, 100);
    run_eval_dimension(out, "EA", "isnan(0/0)", &vv, 100);
    run_eval_dimension(out, "EB", "isinf(1/0)", &vv, 100);
    run_eval_dimension(out, "EC", "clip(iw,2000,1000)", &vv, 100);
    run_eval_dimension(out, "ED", "ld(1)", &vv, 100);
    run_eval_dimension(out, "EE", "st(1,iw);ld(1)", &vv, 100);
    run_eval_dimension(out, "EF", "st(1,iw)", &vv, 100);
    run_eval_dimension(out, "EG", "bitand(iw,ih)&1", &vv, 100);
    run_eval_dimension(out, "EH", "bitor(iw,1)+bitand(iw,1)", &vv, 100);

    // errors
    run_eval_dimension(out, "CM", "", &vv, 100);
    run_eval_dimension(out, "CN", "bogus", &vv, 100);
    run_eval_dimension(out, "CO", "iw+", &vv, 100);
    run_eval_dimension(out, "CP", "iw iw", &vv, 100);
    run_eval_dimension(out, "CQ", "iw(", &vv, 100);
    run_eval_dimension(out, "CR", "iw)", &vv, 100);
    run_eval_dimension(out, "CS", "sqrt", &vv, 100);
    run_eval_dimension(out, "CT", "sqrt()", &vv, 100);
    run_eval_dimension(out, "CU", "sqrt(1,2)", &vv, 100);
    run_eval_dimension(out, "CV", "if(iw)", &vv, 100);
    run_eval_dimension(out, "CW", "iw;", &vv, 100);
    run_eval_dimension(out, "CX", "iw,", &vv, 100);
    run_eval_dimension(out, "CY", ",iw", &vv, 100);
    run_eval_dimension(out, "CZ", "1 2", &vv, 100);
    run_eval_dimension(out, "EI", "iw\0junk", &vv, 100);
}

// ---------------------------------------------------------------------------
// ff_scale_eval_dimensions
// ---------------------------------------------------------------------------
struct EvalCase {
    w: &'static str,
    h: &'static str,
    iw: i32,
    ih: i32,
    sn: i32,
    sd: i32,
    ifmt: i32,
    ofmt: i32,
}

fn run_eval_case(out: &mut String, c: &EvalCase) {
    let inlink = setup_link(c.iw, c.ih, c.ifmt, c.sn, c.sd);
    let outlink = setup_link(0, 0, c.ofmt, 0, 1);
    let mut rw = -12345;
    let mut rh = -12345;
    LOG_MESSAGES.lock().unwrap().clear();
    let ret = ff_scale_eval_dimensions(None, c.w, c.h, &inlink, &outlink, &mut rw, &mut rh);
    let log = esc(&log_take());
    out.push_str(&format!(
        "ed(w='{}' h='{}' in={}x{} sar={}/{} ifmt={} ofmt={}) ret={ret} w={rw} h={rh} log=[{log}]\n",
        esc(c.w),
        esc(c.h),
        c.iw,
        c.ih,
        c.sn,
        c.sd,
        c.ifmt,
        c.ofmt
    ));
}

fn replay_eval_dimensions(out: &mut String) {
    const CASES: &[EvalCase] = &[
        // literals
        EvalCase { w: "1280", h: "720", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "640", h: "480", iw: 1920, ih: 1080, sn: 1, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw/2", h: "ih/2", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*2", h: "ih*2", iw: 640, ih: 480, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw+100", h: "ih+100", iw: 640, ih: 480, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw-100", h: "ih-100", iw: 640, ih: 480, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw/3", h: "ih/3", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*1.5", h: "ih*1.5", iw: 640, ih: 480, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw/1.5", h: "ih/1.5", iw: 640, ih: 480, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "trunc(iw/3)", h: "trunc(ih/3)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "floor(iw/3)", h: "floor(ih/3)", iw: 1921, ih: 1081, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "ceil(iw/3)", h: "ceil(ih/3)", iw: 1921, ih: 1081, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "round(iw/3)", h: "round(ih/3)", iw: 1921, ih: 1081, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw&1", h: "ih|1", iw: 1921, ih: 1081, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "0", h: "0", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "0.5", h: "0.5", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "-0.5", h: "-0.5", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "-1", h: "-1", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "1", h: "1", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "2147483647", h: "2147483647", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "2147483648", h: "720", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "-2147483648", h: "720", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "-2147483649", h: "720", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "1e10", h: "720", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "1/0", h: "720", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "0/0", h: "720", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw/0", h: "ih/0", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        // aspect-ratio variables
        EvalCase { w: "a*ih", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "dar*ih", h: "ih", iw: 1920, ih: 1080, sn: 4, sd: 3, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*sar", h: "ih", iw: 1920, ih: 1080, sn: 4, sd: 3, ifmt: 0, ofmt: 0 },
        EvalCase { w: "sar*ih", h: "ih", iw: 1920, ih: 1080, sn: 16, sd: 9, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw/(sar)", h: "ih", iw: 1920, ih: 1080, sn: 4, sd: 3, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ih", iw: 1920, ih: 1080, sn: 1, sd: 0, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*sar", h: "ih", iw: 1920, ih: 1080, sn: 1, sd: 0, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*sar", h: "ih", iw: 1920, ih: 1080, sn: 1, sd: 2, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*sar", h: "ih", iw: 1920, ih: 1080, sn: -4, sd: 3, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*sar", h: "ih", iw: 1920, ih: 1080, sn: 4, sd: 0, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*sar", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 0, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ih", iw: 0, ih: 0, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ih", iw: 1920, ih: 0, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "a", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "dar", h: "ih", iw: 1920, ih: 1080, sn: 4, sd: 3, ifmt: 0, ofmt: 0 },
        // chroma subsampling
        EvalCase { w: "hsub", h: "vsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "ohsub", h: "ovsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "hsub", h: "vsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 4, ofmt: 4 },
        EvalCase { w: "ohsub", h: "ovsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 4, ofmt: 4 },
        EvalCase { w: "hsub", h: "vsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 6, ofmt: 6 },
        EvalCase { w: "ohsub", h: "ovsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 6, ofmt: 6 },
        EvalCase { w: "hsub", h: "vsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 7, ofmt: 7 },
        EvalCase { w: "hsub", h: "vsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 2, ofmt: 2 },
        EvalCase { w: "ohsub", h: "ovsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 2 },
        EvalCase { w: "hsub*ohsub", h: "vsub*ovsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 6 },
        EvalCase { w: "iw/hsub", h: "ih/vsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*hsub", h: "ih*vsub", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 23, ofmt: 26 },
        EvalCase { w: "iw", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 62, ofmt: 71 },
        // out_w / out_h first pass and self-reference
        EvalCase { w: "ow", h: "oh", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "ow*2", h: "oh*2", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "ow", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ow", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ow/2", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ow*9/16", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw*2", h: "ow/2", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "oh*16/9", h: "oh", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw+ow", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ih+oh", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "ow", h: "ow", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "2*ow", h: "2*oh", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "st(0,iw);ld(0)", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "st(0,ow);ld(0)", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "oh", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "ow", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        // functions
        EvalCase { w: "sqrt(iw)", h: "sqrt(ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "pow(iw,0.5)", h: "pow(ih,0.5)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw^0.5", h: "ih^0.5", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "max(iw,ih)", h: "min(iw,ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "if(gt(iw,1000),iw/2,iw)", h: "if(lt(ih,1000),ih*2,ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "clip(iw,100,2000)", h: "clip(ih,100,2000)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "clip(iw,100,1000)", h: "clip(ih,100,1000)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "lerp(iw,ih,0.5)", h: "lerp(iw,ih,0.25)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "hypot(iw,ih)", h: "hypot(iw,ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "gcd(iw,ih)", h: "gcd(iw,ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "sgn(iw-ih)", h: "sgn(ih-iw)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "isnan(iw)", h: "isinf(iw)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "not(iw)", h: "not(ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "between(iw,1000,2000)", h: "between(ih,1000,2000)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "random(0)", h: "random(1)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "randomi(0,100)", h: "randomi(0,100)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "random(0)+random(0)", h: "random(1)+random(1)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "print(iw)", h: "print(ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "while(0,ih)", h: "while(0,iw)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "1e3", h: "1e3", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "0x10", h: "0x10", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "1.5e2", h: "1.5e2", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: ".5", h: ".5", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "5.", h: "5.", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "+iw", h: "+ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "--iw", h: "--ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "pi", h: "e", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw pi", h: "ih e", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw,ih", h: "ih,iw", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "-iw", h: "-ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw+ih", h: "iw-ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "(iw+ih)/2", h: "(iw-ih)/2", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw/(ih/1080)", h: "ih/(iw/1920)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        // errors
        EvalCase { w: "", h: "", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "bogus", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw+", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw iw", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "bogus", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "iw+", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw(", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw)", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "sqrt", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "sqrt()", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "sqrt(1,2)", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "if(iw)", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw;", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw,", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: ",iw", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "1 2", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "1 2", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "bogus", h: "bogus2", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "iw", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        // more builtins
        EvalCase { w: "bitand(iw,1)", h: "bitor(iw,1)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "bitand(iw,ih)", h: "atan2(iw,ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "randomi(0,0,100)", h: "randomi(1,0,100)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "taylor(1,0.5)", h: "taylor(1,0.5,0)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "root(iw,2)", h: "root(ih,2)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "mod(iw,3)", h: "mod(ih,3)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "mod(iw,0)", h: "mod(ih,0)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "gauss(0)", h: "gauss(1)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "squish(iw)", h: "squish(ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "eq(iw,ih)", h: "eq(iw,iw)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "gte(iw,ih)", h: "lte(iw,ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "gt(iw,ih)", h: "lt(iw,ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "ifnot(iw)", h: "ifnot(ih)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "abs(iw-ih)", h: "log(iw)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "exp(0)", h: "exp(1)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "isnan(0/0)", h: "isinf(1/0)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "clip(iw,2000,1000)", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "ld(1)", h: "st(1,iw);ld(1)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
        EvalCase { w: "bitand(iw,ih)&1", h: "bitor(iw,1)+bitand(iw,1)", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
    ];
    out.push_str("## eval_dimensions\n");
    for c in CASES {
        run_eval_case(out, c);
    }

    // embedded NUL in the width expression: C string semantics truncate
    run_eval_case(
        out,
        &EvalCase { w: "iw\0junk", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
    );
    run_eval_case(
        out,
        &EvalCase { w: "iw", h: "ih\0junk", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
    );
    run_eval_case(
        out,
        &EvalCase { w: "bogus\0iw", h: "ih", iw: 1920, ih: 1080, sn: 0, sd: 1, ifmt: 0, ofmt: 0 },
    );
}

// ---------------------------------------------------------------------------
// ff_scale_adjust_dimensions
// ---------------------------------------------------------------------------
struct AdjCase {
    rw: i32,
    rh: i32,
    oar: i32,
    fdb: i32,
    wadj: u64,
    iw: i32,
    ih: i32,
}

fn run_adj_case(out: &mut String, c: &AdjCase) {
    let inlink = setup_link(c.iw, c.ih, 0, 0, 1);
    let mut rw = c.rw;
    let mut rh = c.rh;
    let w_adj = f64::from_bits(c.wadj);
    LOG_MESSAGES.lock().unwrap().clear();
    let ret = ff_scale_adjust_dimensions(&inlink, &mut rw, &mut rh, c.oar, c.fdb, w_adj);
    let log = esc(&log_take());
    out.push_str(&format!(
        "adj(rw={} rh={} oar={} fdb={} wadj={:016x} in={}x{}) ret={ret} w={rw} h={rh} log=[{log}]\n",
        c.rw, c.rh, c.oar, c.fdb, c.wadj, c.iw, c.ih
    ));
}

fn replay_adjust_dimensions(out: &mut String) {
    const ONE: u64 = 0x3ff0000000000000;
    const TWO: u64 = 0x4000000000000000;
    const HALF: u64 = 0x3fe0000000000000;
    const CASES: &[AdjCase] = &[
        // baseline (OAR disabled)
        AdjCase { rw: 1920, rh: 1080, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1280, rh: 720, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 640, rh: 480, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1, rh: 1, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 0, rh: 0, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 0, rh: 720, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1280, rh: 0, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: 720, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -2, rh: 720, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1280, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1280, rh: -2, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -2, rh: -2, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -3, rh: -3, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -4, rh: -2, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: 0, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 0, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: TWO, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: HALF, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x4000555555555555, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x4007111111111111, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x0000000000000000, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0xbff0000000000000, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x4202a05f20000000, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x44b52d02c0000000, iw: 1920, ih: 1080 },
        AdjCase { rw: -2, rh: -1, oar: 0, fdb: 1, wadj: 0x44b52d02c0000000, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 0, fdb: 1, wadj: 0x44b52d02c0000000, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x7ff8000000000001, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x7ff0000000000000, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0xfff0000000000000, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x0000000000000001, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x3f1a36e2eb1c432d, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x3fefffffffffffff, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: 0x3ff0000000000001, iw: 1920, ih: 1080 },
        // OAR decrease
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1280, rh: 720, oar: 1, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 2000, rh: 2000, oar: 1, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1000, rh: 1000, oar: 1, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 2, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1921, rh: 1081, oar: 1, fdb: 2, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 16, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 100, rh: 100, oar: 1, fdb: 16, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 3, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 7, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 0, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: -2, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 1, wadj: TWO, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 1, wadj: HALF, iw: 1920, ih: 1080 },
        // OAR increase
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1280, rh: 720, oar: 2, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1000, rh: 1000, oar: 2, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 2000, rh: 2000, oar: 2, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 16, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 100, rh: 100, oar: 2, fdb: 16, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 2, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1921, rh: 1081, oar: 2, fdb: 2, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 0, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: -2, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 1, wadj: TWO, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 1, wadj: HALF, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 1, wadj: 0x4202a05f20000000, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 1, wadj: 0x44b52d02c0000000, iw: 1920, ih: 1080 },
        // other oar values fall into the increase branch
        AdjCase { rw: 1920, rh: 1080, oar: 3, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1000, rh: 1000, oar: 3, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: -1, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1000, rh: 1000, oar: -1, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1920, rh: 1080, oar: 99, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        // negative dims + OAR
        AdjCase { rw: -1, rh: -1, oar: 1, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 2, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: 720, oar: 1, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: 720, oar: 2, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -2, rh: 720, oar: 1, fdb: 2, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 1, fdb: 16, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 1, fdb: 16, wadj: TWO, iw: 1920, ih: 1080 },
        AdjCase { rw: -1, rh: -1, oar: 2, fdb: 16, wadj: TWO, iw: 1920, ih: 1080 },
        // int32 overflow via OAR
        AdjCase { rw: 2147483647, rh: 2147483647, oar: 2, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 1, rh: 1, oar: 2, fdb: 1, wadj: 0x4202a05f20000000, iw: 1920, ih: 1080 },
        AdjCase { rw: 1, rh: 1, oar: 2, fdb: 1, wadj: 0x44b52d02c0000000, iw: 1920, ih: 1080 },
        // zero-size input links
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 0, ih: 0 },
        AdjCase { rw: -1, rh: 720, oar: 0, fdb: 1, wadj: ONE, iw: 0, ih: 0 },
        AdjCase { rw: 1280, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 0, ih: 0 },
        AdjCase { rw: 1920, rh: 1080, oar: 1, fdb: 1, wadj: ONE, iw: 0, ih: 0 },
        AdjCase { rw: 1920, rh: 1080, oar: 2, fdb: 1, wadj: ONE, iw: 0, ih: 0 },
        // extreme ret values
        AdjCase { rw: 2147483647, rh: 1, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -2147483648, rh: 720, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: 2147483647, rh: -2147483648, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -2147483648, rh: -2147483648, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        AdjCase { rw: -2147483647, rh: -2147483647, oar: 0, fdb: 1, wadj: ONE, iw: 1920, ih: 1080 },
        // odd input sizes
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 1921, ih: 1081 },
        AdjCase { rw: -1, rh: 720, oar: 0, fdb: 1, wadj: ONE, iw: 1921, ih: 1081 },
        AdjCase { rw: 1280, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 1921, ih: 1081 },
        AdjCase { rw: -1, rh: -1, oar: 1, fdb: 1, wadj: ONE, iw: 1921, ih: 1081 },
        AdjCase { rw: -1, rh: -1, oar: 2, fdb: 1, wadj: ONE, iw: 1921, ih: 1081 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 1, ih: 1 },
        AdjCase { rw: -1, rh: 1, oar: 0, fdb: 1, wadj: ONE, iw: 1, ih: 1 },
        AdjCase { rw: 1, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 1, ih: 1 },
        AdjCase { rw: -1, rh: -1, oar: 0, fdb: 1, wadj: ONE, iw: 3, ih: 3 },
        AdjCase { rw: -2, rh: -2, oar: 0, fdb: 1, wadj: ONE, iw: 3, ih: 3 },
        AdjCase { rw: -1, rh: -1, oar: 1, fdb: 1, wadj: ONE, iw: 3, ih: 3 },
        AdjCase { rw: -1, rh: -1, oar: 2, fdb: 1, wadj: ONE, iw: 3, ih: 3 },
    ];
    out.push_str("## adjust_dimensions\n");
    for c in CASES {
        run_adj_case(out, c);
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------
#[test]
fn transcript_matches_c_oracle() {
    av_log_set_level(AV_LOG_QUIET);
    av_log_set_callback(Some(capture_log));
    let mut out = String::new();
    replay_metadata(&mut out);
    replay_eval_dimension(&mut out);
    replay_eval_dimensions(&mut out);
    replay_adjust_dimensions(&mut out);
    av_log_set_callback(Some(av_log_default_callback));
    assert_eq!(out, TRANSCRIPT, "transcript mismatch");
}
