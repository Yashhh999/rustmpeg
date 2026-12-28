//! `libavfilter/textutils.c` (FFmpeg release/9.1) — text expansion utilities.
//!
//! Literal port of the seven functions of `textutils.c` plus the
//! `ff_is_newline()` header inline:
//!
//! * [`ff_expand_text_function_internal`] / [`ff_expand_text_function`] /
//!   [`ff_expand_text`] — the `%{FUNCTION_NAME[:PARAMS]}` template
//!   expander (backslash escapes, single-quote and backslash token
//!   escaping, the 16-argument `argv` overflow quirk).
//! * [`ff_print_pts`] — `flt` / `hms` / `hms24hh` / `localtime` / `gmtime`
//!   PTS rendering.
//! * [`ff_print_time`] — `strftime()` rendering with the `%[1-6]N`
//!   fractional-second extension.
//! * [`ff_print_eval_expr`] / [`ff_print_formatted_eval_expr`] — expression
//!   evaluation wrappers around [`av_expr_parse_and_eval`].
//! * [`ff_load_textfile`] — whole-file text loader stripping one trailing
//!   newline.
//!
//! # Rust model / deviations
//!
//! * `void *log_ctx` becomes `Option<&OptObject>` (the crate's `av_log`
//!   model); it is only forwarded to `av_log` and to the expansion
//!   callbacks.
//! * C strings are `&str`: an embedded NUL truncates the input exactly
//!   like the C NUL terminator ([`truncate_at_nul`]).  The expansion
//!   callbacks receive `&[String]` instead of `char **argv` (the C array
//!   is always `argc`-bounded; `argv[argc]` is never read).
//! * `av_get_token()` never fails in Rust (it returns `String`), so the
//!   C `AVERROR(ENOMEM)` path of [`ff_expand_text_function`] is
//!   unreachable.  `av_realloc()` failure in [`ff_load_textfile`] is
//!   likewise unreachable; the C "old pointer stays valid on failure"
//!   semantics are not modeled (the Rust `av_realloc` consumes it).
//! * `localtime_r()`/`gmtime_r()` do not exist in safe `std`: both are
//!   rendered as UTC (the workspace-wide convention, see
//!   `rustmpeg-util`'s `parseutils`/`log`).  The C harness therefore runs
//!   with `TZ=UTC`.  Out-of-range `time_t` (where glibc returns NULL and
//!   the C code would read an uninitialized `struct tm`) yields a zeroed
//!   [`Tm`] instead of UB.
//! * `llrint()` is emulated with x86-64 `cvtsd2si` semantics: NaN and
//!   out-of-range doubles return `i64::MIN` (the hardware result) rather
//!   than Rust's saturating `as` cast.  The same emulation is used for the
//!   C `(time_t)pts` cast.
//! * C `printf` formats are reproduced by [`c_format_double_6`]
//!   (`%.6f`/`%f`, including glibc's `nan`/`-nan` spelling) and
//!   [`c_printf_int`] (`%0*d` for the `xXdu` conversions).
//! * The C `feclearexcept`/`fetestexcept` guard around `intval = res` is
//!   modelled as an explicit range check: NaN or a truncated value outside
//!   `i32` returns `AVERROR(EINVAL)`, exactly like the x86-64
//!   `cvttsd2si` + `FE_INVALID` path.
//! * `ff_print_time()` calls [`av_gettime`] (wall clock), so it is not
//!   reproducible in production; the oracle wraps `av_gettime` with a
//!   per-case constant.
//! * `ff_is_newline()` returns `bool` (C returns a non-negative `int`).
//!
//! # Oracle
//!
//! `tests/oracle_filter_textutils.rs` replays a gcc-compiled (`-O2
//! -fwrapv`) harness that `#include`s the **verbatim** release/9.1
//! `textutils.c` against the static FFmpeg 9.1 build
//! (`/home/vscode/ffmpeg9-inst`) and drives every function over 3500
//! deterministic cases (see `tests/oracle_filter_textutils/README.md`).

use std::any::Any;

use rustmpeg_util::avstring::av_get_token;
use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::eval::{av_expr_parse_and_eval, ExprFunc2};
use rustmpeg_util::file::av_file_map;
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_WARNING};
use rustmpeg_util::mem::{av_realloc, EINVAL, ENOMEM};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::parseutils::{av_parse_time, Tm};
use rustmpeg_util::time::av_gettime;
use rustmpeg_util::utils::AV_TIME_BASE;
use rustmpeg_util::av_clip;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -EINVAL;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -ENOMEM;

/// `typedef double (*ff_eval_func2)(void *, double, double);`
pub type FFExpandTextFunctionFn = fn(
    log_ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    function_name: &str,
    argc: u32,
    args: &[String],
) -> i32;

/// `struct FFExpandTextFunction` (textutils.h).
pub struct FFExpandTextFunction {
    /// `const char *name`
    pub name: String,
    /// `unsigned argc_min`
    pub argc_min: u32,
    /// `unsigned argc_max`
    pub argc_max: u32,
    /// `int (*func)(void *ctx, AVBPrint *bp, const char *function_name,
    /// unsigned argc, char **args)`
    pub func: FFExpandTextFunctionFn,
}

/// `struct FFExpandTextContext` (textutils.h).
pub struct FFExpandTextContext<'a> {
    /// `void *log_ctx`
    pub log_ctx: Option<&'a OptObject>,
    /// `const FFExpandTextFunction *functions` (C `functions_nb` is the
    /// slice length).
    pub functions: &'a [FFExpandTextFunction],
}

/// C `static inline int ff_is_newline(uint32_t c)`.
///
/// Returns `true` for `\n`, `\r`, `\f`, `\v` (not `\0`).
#[must_use]
pub fn ff_is_newline(c: u32) -> bool {
    matches!(c, 0x0a | 0x0d | 0x0c | 0x0b)
}

/// Truncate a Rust string at the first NUL, mirroring C NUL termination.
fn truncate_at_nul(s: &str) -> &str {
    match s.find('\0') {
        Some(i) => &s[..i],
        None => s,
    }
}

/// `static int ff_expand_text_function_internal(FFExpandTextContext
/// *expand_text, AVBPrint *bp, char *name, unsigned argc, char **argv)`.
///
/// Looks `name` up in the function table, validates the argument count and
/// dispatches.  Exposed `pub` (static upstream) so the oracle can drive it
/// directly.
pub fn ff_expand_text_function_internal(
    expand_text: &FFExpandTextContext,
    bp: &mut AVBPrint,
    name: &str,
    argc: u32,
    argv: &[String],
) -> i32 {
    let mut i = 0usize;
    while i < expand_text.functions.len() {
        if expand_text.functions[i].name != name {
            i += 1;
            continue;
        }
        if argc < expand_text.functions[i].argc_min {
            av_log(
                expand_text.log_ctx,
                AV_LOG_ERROR,
                &format!(
                    "%{{{name}}} requires at least {} arguments\n",
                    expand_text.functions[i].argc_min
                ),
            );
            return AVERROR_EINVAL;
        }
        if argc > expand_text.functions[i].argc_max {
            av_log(
                expand_text.log_ctx,
                AV_LOG_ERROR,
                &format!(
                    "%{{{name}}} requires at most {} arguments\n",
                    expand_text.functions[i].argc_max
                ),
            );
            return AVERROR_EINVAL;
        }
        break;
    }
    if i >= expand_text.functions.len() {
        av_log(
            expand_text.log_ctx,
            AV_LOG_ERROR,
            &format!("%{{{name}}} is not known\n"),
        );
        return AVERROR_EINVAL;
    }
    (expand_text.functions[i].func)(expand_text.log_ctx, bp, name, argc, argv)
}

/// `static int ff_expand_text_function(FFExpandTextContext *expand_text,
/// AVBPrint *bp, const char **rtext)`.
///
/// Parses one `%{...}` sequence starting at `*rtext`; on success `*rtext`
/// is advanced past the closing `}`.  Exposed `pub` (static upstream) so
/// the oracle can drive it directly.
pub fn ff_expand_text_function(
    expand_text: &FFExpandTextContext,
    bp: &mut AVBPrint,
    rtext: &mut &str,
) -> i32 {
    let text = truncate_at_nul(rtext);
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut argv: [Option<String>; 16] = std::array::from_fn(|_| None);
    let mut argc = 0usize;
    let mut ret = 0i32;

    if bytes.first() != Some(&b'{') {
        av_log(
            expand_text.log_ctx,
            AV_LOG_ERROR,
            &format!("Stray % near '{text}'\n"),
        );
        return AVERROR_EINVAL;
    }
    pos += 1;
    loop {
        let token = av_get_token(text, &mut pos, ":}");
        argv[argc] = Some(token);
        argc += 1;
        if pos >= bytes.len() {
            av_log(
                expand_text.log_ctx,
                AV_LOG_ERROR,
                &format!("Unterminated %{{}} near '{text}'\n"),
            );
            ret = AVERROR_EINVAL;
            break;
        }
        // C: if (argc == FF_ARRAY_ELEMS(argv)) av_freep(&argv[--argc]);
        if argc == 16 {
            argv[argc - 1] = None;
            argc -= 1;
        }
        if bytes[pos] == b'}' {
            break;
        }
        pos += 1;
    }

    if ret == 0 {
        let name = argv[0].as_deref().unwrap_or_default();
        let args: Vec<String> = argv[1..argc].iter().flatten().cloned().collect();
        ret = ff_expand_text_function_internal(
            expand_text,
            bp,
            name,
            u32::try_from(argc - 1).unwrap_or(u32::MAX),
            &args,
        );
        if ret >= 0 {
            ret = 0;
            *rtext = &text[pos + 1..];
        }
    }
    ret
}

/// `int ff_expand_text(FFExpandTextContext *expand_text, const char *text,
/// AVBPrint *bp)`.
///
/// Expands the template `text` into `bp`.  A NULL `text` clears `bp` and
/// returns 0.  Returns `AVERROR(ENOMEM)` when the (possibly truncated)
/// buffer is not complete.
pub fn ff_expand_text(
    expand_text: &FFExpandTextContext,
    text: Option<&str>,
    bp: &mut AVBPrint,
) -> i32 {
    bp.av_bprint_clear();
    let Some(text) = text else {
        return 0;
    };
    let text = truncate_at_nul(text);
    let bytes = text.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let c = bytes[pos];
        if c == b'\\' && pos + 1 < bytes.len() {
            bp.av_bprint_chars(bytes[pos + 1], 1);
            pos += 2;
        } else if c == b'%' {
            pos += 1;
            let mut rest = &text[pos..];
            let ret = ff_expand_text_function(expand_text, bp, &mut rest);
            if ret < 0 {
                return ret;
            }
            pos = bytes.len() - rest.len();
        } else {
            bp.av_bprint_chars(c, 1);
            pos += 1;
        }
    }
    if !bp.av_bprint_is_complete() {
        return AVERROR_ENOMEM;
    }
    0
}

/// C `printf("%.6f", x)` / `printf("%f", x)` (glibc spelling).
///
/// Rust's `{:.6}` matches glibc's fixed-precision rounding (round
/// half-to-even) for finite values, but spells NaN `NaN` and never prints
/// the sign; glibc prints `nan` / `-nan`.
fn c_format_double_6(x: f64) -> String {
    if x.is_nan() {
        if x.is_sign_negative() {
            "-nan".to_string()
        } else {
            "nan".to_string()
        }
    } else if x.is_infinite() {
        if x < 0.0 {
            "-inf".to_string()
        } else {
            "inf".to_string()
        }
    } else {
        format!("{x:.6}")
    }
}

/// x86-64 `llrint()` (`cvtsd2si`): round to nearest even; NaN and
/// out-of-range values return `i64::MIN` (the hardware sentinel) and raise
/// `FE_INVALID`, which the C callers do not check.
fn llrint_x86(x: f64) -> i64 {
    const TWO_63: f64 = 9223372036854775808.0;
    if x.is_nan() || x >= TWO_63 || x < -TWO_63 {
        i64::MIN
    } else {
        x.round_ties_even() as i64
    }
}

/// C `(time_t)pts` on x86-64 (`cvttsd2si`): truncate toward zero; NaN and
/// out-of-range values return `i64::MIN`.
fn double_to_time_t(x: f64) -> i64 {
    const TWO_63: f64 = 9223372036854775808.0;
    if x.is_nan() || x >= TWO_63 || x < -TWO_63 {
        i64::MIN
    } else {
        x as i64
    }
}

/// Days since 1970-01-01 from a civil date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `gmtime_r()` equivalent in UTC.  Returns `None` when the year does not
/// fit in `int` (glibc returns NULL; the C callers ignore it).
fn gmtime_r_utc(secs: i64) -> Option<Tm> {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    if y < i32::MIN as i64 || y > i32::MAX as i64 {
        return None;
    }
    Some(Tm {
        tm_sec: (rem % 60) as i32,
        tm_min: ((rem / 60) % 60) as i32,
        tm_hour: (rem / 3600) as i32,
        tm_mday: d as i32,
        tm_mon: (m - 1) as i32,
        tm_year: (y - 1900) as i32,
        tm_wday: ((days + 4).rem_euclid(7)) as i32,
        tm_yday: (days - days_from_civil(y, 1, 1)) as i32,
        tm_isdst: 0,
    })
}

/// C `av_bprintf(bp, "%0*d", width, intval)` for the `xXdu` conversions
/// (the only formats [`ff_print_formatted_eval_expr`] accepts).
fn c_printf_int(val: i32, format: char, positions: i32) -> String {
    let body = match format {
        'd' => val.to_string(),
        'u' => (val as u32).to_string(),
        'x' => format!("{:x}", val as u32),
        'X' => format!("{:X}", val as u32),
        _ => unreachable!("format validated by caller"),
    };
    if positions > 0 && (body.len() as i32) < positions {
        let zeros = "0".repeat(positions as usize - body.len());
        if let Some(rest) = body.strip_prefix('-') {
            format!("-{zeros}{rest}")
        } else {
            format!("{zeros}{body}")
        }
    } else {
        body
    }
}

/// `int ff_print_pts(void *log_ctx, AVBPrint *bp, double pts,
/// const char *delta, const char *fmt, const char *strftime_fmt)`.
///
/// `fmt` is one of `flt`, `hms`, `hms24hh`, `localtime`, `gmtime`.
pub fn ff_print_pts(
    log_ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    pts: f64,
    delta: Option<&str>,
    fmt: &str,
    strftime_fmt: Option<&str>,
) -> i32 {
    let mut pts = pts;

    if let Some(delta) = delta {
        let mut delta_i = 0i64;
        let ret = av_parse_time(&mut delta_i, delta, true);
        if ret < 0 {
            av_log(
                log_ctx,
                AV_LOG_ERROR,
                &format!("Invalid delta '{delta}'\n"),
            );
            return ret;
        }
        pts += (delta_i as f64) / (AV_TIME_BASE as f64);
    }

    if fmt == "flt" {
        let s = c_format_double_6(pts);
        bp.av_bprint_append_data(s.as_bytes());
    } else if fmt == "hms" || fmt == "hms24hh" {
        if pts.is_nan() {
            bp.av_bprint_append_data(b" ??:??:??.???");
        } else {
            let mut ms = llrint_x86(pts * 1000.0);
            let mut sign = b' ';
            if ms < 0 {
                sign = b'-';
                ms = ms.wrapping_neg();
            }
            if fmt == "hms24hh" {
                // wrap around 24 hours
                ms %= 24 * 60 * 60 * 1000;
            }
            let s = format!(
                "{}{:02}:{:02}:{:02}.{:03}",
                sign as char,
                (ms / (60 * 60 * 1000)) as i32,
                ((ms / (60 * 1000)) as i32) % 60,
                ((ms / 1000) as i32) % 60,
                (ms % 1000) as i32,
            );
            bp.av_bprint_append_data(s.as_bytes());
        }
    } else if fmt == "localtime" || fmt == "gmtime" {
        let ms = double_to_time_t(pts);
        // C uses localtime_r()/gmtime_r(); Rust has no timezone database,
        // so both are UTC (the workspace convention).
        let tm = gmtime_r_utc(ms).unwrap_or_default();
        bp.av_bprint_strftime(strftime_fmt.unwrap_or("%Y-%m-%d %H:%M:%S"), &tm);
    } else {
        av_log(
            log_ctx,
            AV_LOG_ERROR,
            &format!("Invalid format '{fmt}'\n"),
        );
        return AVERROR_EINVAL;
    }
    0
}

/// `int ff_print_time(void *log_ctx, AVBPrint *bp, const char
/// *strftime_fmt, char localtime)`.
///
/// Renders the current time with `strftime()`, extending the format with
/// `%[1-6]N` (fractional seconds, default 3 digits).  Uses
/// [`av_gettime`] (wall clock), so it is not reproducible in production.
pub fn ff_print_time(
    log_ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    strftime_fmt: Option<&str>,
    localtime: i8,
) -> i32 {
    ff_print_time_at(log_ctx, bp, strftime_fmt, localtime, av_gettime())
}

/// [`ff_print_time`] with an explicit `av_gettime()` value.
///
/// Testing hook: the C oracle wraps `av_gettime()` with a per-case
/// constant (`-Wl,--wrap=av_gettime`); Rust has no linker wrap, so the
/// oracle calls this with the same constant.  Production code uses
/// [`ff_print_time`].
#[doc(hidden)]
pub fn ff_print_time_at(
    log_ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    strftime_fmt: Option<&str>,
    localtime: i8,
    unow: i64,
) -> i32 {
    let fmt = strftime_fmt.unwrap_or("%Y-%m-%d %H:%M:%S");
    let mut fmt_bp = AVBPrint::default();

    let now = unow / 1000000;
    // C: if (localtime) localtime_r(&now, &tm); else tm = *gmtime_r(&now, &tm);
    // Rust has no timezone database, so both are UTC (the workspace
    // convention).
    let _ = localtime;
    let tm = gmtime_r_utc(now).unwrap_or_default();

    // Manually parse the format for %N (fractional seconds).
    let bytes = fmt.as_bytes();
    let mut begin = 0usize;
    let mut fmt_begin = 0usize;
    loop {
        // while ((begin = strchr(begin, '%')))
        let Some(rel) = bytes[begin..].iter().position(|&b| b == b'%') else {
            break;
        };
        begin += rel;
        let mut tmp = begin + 1;
        let mut len = 0i32;

        // Skip escaped "%%".
        if bytes.get(tmp) == Some(&b'%') {
            begin = tmp + 1;
            continue;
        }

        // Count digits between % and possible N.
        while tmp < bytes.len() && bytes[tmp].is_ascii_digit() {
            len += 1;
            tmp += 1;
        }

        // N encountered, insert time.
        if bytes.get(tmp) == Some(&b'N') {
            let mut num_digits = 3i32; // default show millisecond [1,6]

            // If digit given, expect [1,6], warn & clamp otherwise.
            if len == 1 {
                num_digits = av_clip(i32::from(bytes[begin + 1]) - i32::from(b'0'), 1, 6);
            } else if len > 1 {
                av_log(
                    log_ctx,
                    AV_LOG_WARNING,
                    &format!(
                        "Invalid number of decimals for %N, using default of {num_digits}\n"
                    ),
                );
            }

            len += 2; // add % and N to get length of string part

            let div = 10i32.pow((6 - num_digits) as u32);

            fmt_bp.av_bprint_append_data(&bytes[fmt_begin..begin]);
            let value = ((unow % 1000000) as i32) / div;
            fmt_bp.av_bprintf(format_args!(
                "{:0width$}",
                value,
                width = usize::try_from(num_digits).unwrap_or(0)
            ));

            begin += usize::try_from(len).unwrap_or(0);
            fmt_begin = begin;

            continue;
        }

        begin = tmp;
    }

    fmt_bp.av_bprint_append_data(&bytes[fmt_begin..]);
    if !fmt_bp.av_bprint_is_complete() {
        av_log(
            log_ctx,
            AV_LOG_WARNING,
            &format!(
                "Format string truncated at {}/{}.",
                fmt_bp.size(),
                fmt_bp.len()
            ),
        );
    }

    bp.av_bprint_strftime(&fmt_bp.to_string_lossy(), &tm);

    fmt_bp.av_bprint_finalize(None);

    0
}

/// `int ff_print_eval_expr(void *log_ctx, AVBPrint *bp, const char *expr,
/// const char * const *fun_names, const ff_eval_func2 *fun_values,
/// const char * const *var_names, const double *var_values, void
/// *eval_ctx)`.
///
/// Evaluates `expr` and prints the result as `%f` (6 decimals).  Returns
/// the `av_expr_parse_and_eval()` error code on failure.
pub fn ff_print_eval_expr(
    log_ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    expr: &str,
    fun_names: &[&str],
    fun_values: &[ExprFunc2],
    var_names: &[&str],
    var_values: &[f64],
    eval_ctx: &mut (dyn Any + 'static),
) -> i32 {
    match av_expr_parse_and_eval(
        expr,
        var_names,
        var_values,
        &[],
        &[],
        fun_names,
        fun_values,
        eval_ctx,
    ) {
        Ok(res) => {
            let s = c_format_double_6(res);
            bp.av_bprint_append_data(s.as_bytes());
            0
        }
        Err(ret) => {
            av_log(
                log_ctx,
                AV_LOG_ERROR,
                &format!("Text expansion expression '{expr}' is not valid\n"),
            );
            ret
        }
    }
}

/// `int ff_print_formatted_eval_expr(void *log_ctx, AVBPrint *bp, const
/// char *expr, const char * const *fun_names, const ff_eval_func2
/// *fun_values, const char * const *var_names, const double *var_values,
/// void *eval_ctx, const char format, int positions)`.
///
/// Evaluates `expr` and prints the truncated-to-`int` result with the
/// printf conversion `format` (`x`, `X`, `d`, `u`), zero-padded to
/// `positions` characters when `positions >= 0`.
pub fn ff_print_formatted_eval_expr(
    log_ctx: Option<&OptObject>,
    bp: &mut AVBPrint,
    expr: &str,
    fun_names: &[&str],
    fun_values: &[ExprFunc2],
    var_names: &[&str],
    var_values: &[f64],
    eval_ctx: &mut (dyn Any + 'static),
    format: char,
    positions: i32,
) -> i32 {
    let res = match av_expr_parse_and_eval(
        expr,
        var_names,
        var_values,
        &[],
        &[],
        fun_names,
        fun_values,
        eval_ctx,
    ) {
        Ok(res) => res,
        Err(ret) => {
            av_log(
                log_ctx,
                AV_LOG_ERROR,
                &format!("Text expansion expression '{expr}' is not valid\n"),
            );
            return ret;
        }
    };

    if !matches!(format, 'x' | 'X' | 'd' | 'u') {
        av_log(
            log_ctx,
            AV_LOG_ERROR,
            &format!(
                "Invalid format '{format}' specified, allowed values: 'x', 'X', 'd', 'u'\n"
            ),
        );
        return AVERROR_EINVAL;
    }

    // C: feclearexcept(FE_ALL_EXCEPT); intval = res;
    //    fetestexcept(FE_INVALID|FE_OVERFLOW|FE_UNDERFLOW).
    // x86-64 cvttsd2si raises FE_INVALID exactly for NaN and out-of-range
    // (truncated) values; FE_OVERFLOW/FE_UNDERFLOW are never raised by an
    // integer conversion.
    let truncated = res.trunc();
    let invalid = res.is_nan() || truncated >= 2147483648.0 || truncated < -2147483648.0;
    let intval = if invalid { i32::MIN } else { res as i32 };
    if invalid {
        av_log(
            log_ctx,
            AV_LOG_ERROR,
            &format!(
                "Conversion of floating-point result to int failed. Control register: 0x{:08x}. Conversion result: {intval}\n",
                1
            ),
        );
        return AVERROR_EINVAL;
    }

    let mut fmt_str = String::from("%");
    if positions >= 0 {
        fmt_str.push('0');
        fmt_str.push_str(&positions.to_string());
    }
    fmt_str.push(format);

    av_log(
        log_ctx,
        AV_LOG_DEBUG,
        &format!(
            "Formatting value {} (expr '{expr}') with spec '{fmt_str}'\n",
            c_format_double_6(res)
        ),
    );

    let s = c_printf_int(intval, format, positions);
    bp.av_bprint_append_data(s.as_bytes());

    0
}

/// `int ff_load_textfile(void *log_ctx, const char *textfile, unsigned
/// char **text, size_t *text_size)`.
///
/// Loads a whole file into `*text` (reallocating the caller's buffer),
/// stripping one trailing newline (`\n`, `\r`, `\f`, `\v`) and NUL
/// terminating.  On success returns 0 and sets `*text_size` (when not
/// NULL) to the length without the terminator.
pub fn ff_load_textfile(
    log_ctx: Option<&OptObject>,
    textfile: &str,
    text: &mut Option<Vec<u8>>,
    text_size: Option<&mut usize>,
) -> i32 {
    let textbuf = match av_file_map(textfile, 0) {
        Ok(buf) => buf,
        Err(err) => {
            av_log(
                log_ctx,
                AV_LOG_ERROR,
                &format!("The text file '{textfile}' could not be read or is empty\n"),
            );
            return err;
        }
    };

    let mut textbuf_size = textbuf.len();
    if textbuf_size > 0 && ff_is_newline(u32::from(textbuf[textbuf_size - 1])) {
        textbuf_size -= 1;
    }
    if textbuf_size > usize::MAX - 1 {
        return AVERROR_ENOMEM;
    }
    let tmp = av_realloc(text.take(), textbuf_size + 1);
    let mut tmp = match tmp {
        Some(tmp) => tmp,
        None => return AVERROR_ENOMEM,
    };
    tmp[..textbuf_size].copy_from_slice(&textbuf[..textbuf_size]);
    tmp[textbuf_size] = 0;
    *text = Some(tmp);
    if let Some(text_size) = text_size {
        *text_size = textbuf_size;
    }
    0
}
