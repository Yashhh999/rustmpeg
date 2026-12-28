//! `libavfilter/scale_eval.c` (FFmpeg release/9.1) — width/height expression
//! evaluation and aspect-ratio adjustment for the `scale` filter.
//!
//! # Rust model
//!
//! * `void *log_ctx` becomes `Option<&OptObject>` (the crate's `av_log`
//!   context), as in the other filter ports.
//! * `AVFilterLink *` becomes `&crate::avfilter::AVFilterLink` — the crate's
//!   full link struct, which (unlike `graph::Link`) carries
//!   `sample_aspect_ratio`.
//! * `av_expr_parse_and_eval()` is the `rustmpeg-util` eval port. C writes
//!   `NAN` to `*res` on error; the Rust port returns `Err(code)`, so the
//!   ignored return value of the first width evaluation is replayed with
//!   `.unwrap_or(f64::NAN)` — bit-identical to C.
//! * `av_pix_fmt_desc_get()` returns `Option`; C dereferences the `NULL`
//!   descriptor for an unknown format (crash). The port panics via
//!   `expect()` — unreachable for any valid `AVPixelFormat`.
//! * `av_log(inlink->dst, ...)` in [`ff_scale_adjust_dimensions`] uses the
//!   destination filter context as log context upstream; the crate's
//!   `AVFilterContext` is not an `OptObject`, so (like every other port in
//!   this crate) the message is emitted with a `None` context. The message
//!   text is unchanged.
//! * `(int64_t)double` conversions are C UB on overflow; the port reproduces
//!   the x86-64 `cvttsd2si` semantics the gcc -O2 oracle exhibits (`d2i64`).
//! * Integer arithmetic that C leaves to `-fwrapv` uses `wrapping_*` so the
//!   debug build never panics and matches the oracle byte-for-byte.
//!
//! Documented limits:
//! * Expression-parser `av_log` output (e.g. `Value 'x' not found`) is not
//!   reproduced (util eval port limitation); only the two `scale_eval.c`
//!   messages are.
//! * Embedded NUL bytes in expressions truncate the C `%s` log arguments;
//!   the port mirrors that (`cstr`).

use crate::avfilter::AVFilterLink;
use rustmpeg_util::eval::av_expr_parse_and_eval;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::mathematics::av_rescale;
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;

/// `SCALE_FORCE_OAR_DISABLE` — `force_original_aspect_ratio` off.
pub const SCALE_FORCE_OAR_DISABLE: i32 = 0;
/// `SCALE_FORCE_OAR_DECREASE` — keep the aspect ratio, shrink to fit.
pub const SCALE_FORCE_OAR_DECREASE: i32 = 1;
/// `SCALE_FORCE_OAR_INCREASE` — keep the aspect ratio, grow to fit.
pub const SCALE_FORCE_OAR_INCREASE: i32 = 2;
/// `SCALE_FORCE_OAR_NB`.
pub const SCALE_FORCE_OAR_NB: i32 = 3;

/// `VARS_NB` — number of expression variables.
pub const VARS_NB: usize = 15;

/// `var_names[]` — the identifiers accepted by the dimension expressions,
/// in `VAR_*` index order.
pub const VAR_NAMES: [&str; VARS_NB] = [
    "in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "a", "sar", "dar", "hsub", "vsub",
    "ohsub", "ovsub",
];

// `enum var_name` — indices into the `var_values[]` array.
pub const VAR_IN_W: usize = 0;
pub const VAR_IW: usize = 1;
pub const VAR_IN_H: usize = 2;
pub const VAR_IH: usize = 3;
pub const VAR_OUT_W: usize = 4;
pub const VAR_OW: usize = 5;
pub const VAR_OUT_H: usize = 6;
pub const VAR_OH: usize = 7;
pub const VAR_A: usize = 8;
pub const VAR_SAR: usize = 9;
pub const VAR_DAR: usize = 10;
pub const VAR_HSUB: usize = 11;
pub const VAR_VSUB: usize = 12;
pub const VAR_OHSUB: usize = 13;
pub const VAR_OVSUB: usize = 14;

/// C `%s` argument semantics: the C string ends at the first NUL byte.
fn cstr(s: &str) -> &str {
    match s.find('\0') {
        Some(i) => &s[..i],
        None => s,
    }
}

/// C `(int64_t)double` as compiled by gcc -O2 on x86-64 (`cvttsd2si`):
/// truncation toward zero, `i64::MIN` on NaN or out-of-range (the C
/// conversion is UB there; the oracle build exhibits the hardware result).
#[inline]
fn d2i64(v: f64) -> i64 {
    if v.is_nan() || v >= 9223372036854775808.0 || v < -9223372036854775808.0 {
        i64::MIN
    } else {
        v as i64
    }
}

/// `static int eval_dimension(void *log_ctx, const char *expr, const double
/// *var_values, int in_dimension, int *out_dimension)` — exposed for the
/// oracle (upstream `static`).
pub fn eval_dimension(
    log_ctx: Option<&OptObject>,
    expr: &str,
    var_values: &[f64],
    in_dimension: i32,
    out_dimension: &mut i32,
) -> i32 {
    // The util eval port drops the C log_offset/log_ctx (expression-parser
    // logging is not reproduced); keep the parameter for signature parity.
    let _ = log_ctx;
    let mut opaque = ();
    let res = match av_expr_parse_and_eval(
        expr,
        &VAR_NAMES,
        var_values,
        &[],
        &[],
        &[],
        &[],
        &mut opaque,
    ) {
        Ok(v) => v,
        Err(ret) => return ret,
    };
    if !(res >= i32::MIN as f64 && res <= i32::MAX as f64) {
        return EINVAL;
    }
    *out_dimension = if res as i32 == 0 {
        in_dimension
    } else {
        res as i32
    };
    0
}

/// `int ff_scale_eval_dimensions(void *ctx, const char *w_expr, const char
/// *h_expr, AVFilterLink *inlink, AVFilterLink *outlink, int *ret_w, int
/// *ret_h)`.
pub fn ff_scale_eval_dimensions(
    log_ctx: Option<&OptObject>,
    w_expr: &str,
    h_expr: &str,
    inlink: &AVFilterLink,
    outlink: &AVFilterLink,
    ret_w: &mut i32,
    ret_h: &mut i32,
) -> i32 {
    let desc = av_pix_fmt_desc_get(inlink.format).expect("av_pix_fmt_desc_get(inlink->format)");
    let out_desc =
        av_pix_fmt_desc_get(outlink.format).expect("av_pix_fmt_desc_get(outlink->format)");

    let mut var_values = [0.0f64; VARS_NB];

    var_values[VAR_IN_W] = inlink.w as f64;
    var_values[VAR_IW] = inlink.w as f64;
    var_values[VAR_IN_H] = inlink.h as f64;
    var_values[VAR_IH] = inlink.h as f64;
    var_values[VAR_OUT_W] = f64::NAN;
    var_values[VAR_OW] = f64::NAN;
    var_values[VAR_OUT_H] = f64::NAN;
    var_values[VAR_OH] = f64::NAN;
    var_values[VAR_A] = inlink.w as f64 / inlink.h as f64;
    var_values[VAR_SAR] = if inlink.sample_aspect_ratio.num != 0 {
        inlink.sample_aspect_ratio.num as f64 / inlink.sample_aspect_ratio.den as f64
    } else {
        1.0
    };
    var_values[VAR_DAR] = var_values[VAR_A] * var_values[VAR_SAR];
    var_values[VAR_HSUB] = 1i32.wrapping_shl(desc.log2_chroma_w as u32) as f64;
    var_values[VAR_VSUB] = 1i32.wrapping_shl(desc.log2_chroma_h as u32) as f64;
    var_values[VAR_OHSUB] = 1i32.wrapping_shl(out_desc.log2_chroma_w as u32) as f64;
    var_values[VAR_OVSUB] = 1i32.wrapping_shl(out_desc.log2_chroma_h as u32) as f64;

    // evaluate width and height
    // C ignores the return value; on error *res is NAN (eval.c writes NAN).
    let mut opaque = ();
    let res = av_expr_parse_and_eval(
        w_expr,
        &VAR_NAMES,
        &var_values,
        &[],
        &[],
        &[],
        &[],
        &mut opaque,
    )
    .unwrap_or(f64::NAN);
    let trunc_res = res.trunc();
    let out_w = if trunc_res == 0.0 {
        inlink.w as f64
    } else {
        trunc_res
    };
    var_values[VAR_OUT_W] = out_w;
    var_values[VAR_OW] = out_w;

    let mut eval_h = 0;
    let mut ret = eval_dimension(log_ctx, h_expr, &var_values, inlink.h, &mut eval_h);
    if ret < 0 {
        return fail(log_ctx, h_expr, w_expr, h_expr, ret);
    }

    var_values[VAR_OUT_H] = eval_h as f64;
    var_values[VAR_OH] = eval_h as f64;
    // evaluate again the width, as it may depend on the output height
    let mut eval_w = 0;
    ret = eval_dimension(log_ctx, w_expr, &var_values, inlink.w, &mut eval_w);
    if ret < 0 {
        return fail(log_ctx, w_expr, w_expr, h_expr, ret);
    }

    *ret_w = eval_w;
    *ret_h = eval_h;

    0
}

/// `fail:` label of `ff_scale_eval_dimensions` — log the self-referencing
/// hint and return the error code.
fn fail(log_ctx: Option<&OptObject>, expr: &str, w_expr: &str, h_expr: &str, ret: i32) -> i32 {
    av_log(
        log_ctx,
        AV_LOG_ERROR,
        &format!(
            "Error when evaluating the expression '{}'.\nMaybe the expression for out_w:'{}' or for out_h:'{}' is self-referencing.\n",
            cstr(expr),
            cstr(w_expr),
            cstr(h_expr)
        ),
    );
    ret
}

/// `int ff_scale_adjust_dimensions(AVFilterLink *inlink, int *ret_w, int
/// *ret_h, int force_original_aspect_ratio, int force_divisible_by, double
/// w_adj)`.
pub fn ff_scale_adjust_dimensions(
    inlink: &AVFilterLink,
    ret_w: &mut i32,
    ret_h: &mut i32,
    force_original_aspect_ratio: i32,
    force_divisible_by: i32,
    w_adj: f64,
) -> i32 {
    let mut w = *ret_w as i64;
    let mut h = *ret_h as i64;

    // Check if it is requested that the result has to be divisible by some
    // factor (w or h = -n with n being the factor).
    let mut factor_w = 1i64;
    let mut factor_h = 1i64;
    if w < -1 {
        factor_w = -w;
    }
    if h < -1 {
        factor_h = -h;
    }

    if w < 0 && h < 0 {
        w = d2i64(inlink.w as f64 * w_adj);
        h = inlink.h as i64;
    }

    // Make sure that the result is divisible by the factor we determined
    // earlier. If no factor was set, nothing will happen as the default
    // factor is 1.
    if w < 0 {
        w = av_rescale(
            h,
            d2i64(inlink.w as f64 * w_adj),
            (inlink.h as i64).wrapping_mul(factor_w),
        )
        .wrapping_mul(factor_w);
    }
    if h < 0 {
        h = av_rescale(
            w,
            inlink.h as i64,
            d2i64((inlink.w as f64 * w_adj) * factor_h as f64),
        )
        .wrapping_mul(factor_h);
    }

    // Note that force_original_aspect_ratio may overwrite the previous set
    // dimensions so that it is not divisible by the set factors anymore
    // unless force_divisible_by is defined as well.
    if force_original_aspect_ratio != SCALE_FORCE_OAR_DISABLE {
        // Including force_divisible_by here rounds to the nearest multiple of it.
        let tmp_w = av_rescale(
            h,
            d2i64(inlink.w as f64 * w_adj),
            (inlink.h as i64).wrapping_mul(force_divisible_by as i64),
        )
        .wrapping_mul(force_divisible_by as i64);
        let tmp_h = av_rescale(
            w,
            inlink.h as i64,
            d2i64((inlink.w as f64 * w_adj) * force_divisible_by as i64 as f64),
        )
        .wrapping_mul(force_divisible_by as i64);

        if force_original_aspect_ratio == SCALE_FORCE_OAR_DECREASE {
            w = tmp_w.min(w);
            h = tmp_h.min(h);
            if force_divisible_by > 1 {
                // round down in case provided w or h is not divisible.
                w = w / force_divisible_by as i64 * force_divisible_by as i64;
                h = h / force_divisible_by as i64 * force_divisible_by as i64;
            }
        } else {
            // SCALE_FORCE_OAR_INCREASE
            w = tmp_w.max(w);
            h = tmp_h.max(h);
            if force_divisible_by > 1 {
                // round up in case provided w or h is not divisible.
                w = w
                    .wrapping_add(force_divisible_by as i64)
                    .wrapping_sub(1)
                    / force_divisible_by as i64
                    * force_divisible_by as i64;
                h = h
                    .wrapping_add(force_divisible_by as i64)
                    .wrapping_sub(1)
                    / force_divisible_by as i64
                    * force_divisible_by as i64;
            }
        }
    }

    if (w as i32) as i64 != w || (h as i32) as i64 != h {
        return EINVAL;
    }

    if w <= 0 || h <= 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Rescaled dimensions {w}x{h} are invalid, output dimensions must be positive.\n"),
        );
        return EINVAL;
    }

    *ret_w = w as i32;
    *ret_h = h as i32;

    0
}
