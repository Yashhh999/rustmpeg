//! Rate control for video encoders — literal port of
//! `libavcodec/ratecontrol.c` (FFmpeg release/9.1).
//!
//! # Scope
//!
//! This module ports every function of `ratecontrol.c`:
//!
//! * [`ff_write_pass1_stats`] — the pass-1 statistics line (`snprintf` into
//!   `avctx->stats_out`, 256-byte buffer).
//! * [`ff_rate_control_init`] / [`ff_rate_control_uninit`] — context setup,
//!   `rc_eq` expression parsing, pass-2 statistics-file parsing
//!   (`sscanf` semantics via `rustmpeg_util::avsscanf`) and the two-pass
//!   rate-factor search ([`init_pass2`]).
//! * [`ff_rate_estimate_qscale`] — the per-frame QP estimator (pass 1 and
//!   pass 2), including the predictor update, short-term QP smoothing,
//!   VBV-aware [`modify_qscale`] and [`adaptive_quantization`].
//! * [`ff_vbv_update`] — the VBV buffer update / stuffing computation.
//! * [`ff_get_2pass_fcode`] — the pass-2 `f_code`/`b_code` lookup.
//!
//! The private helpers (`get_fps_q`, `get_fps`, `qp2bits`, `bits2qp`,
//! `get_diff_limited_q`, `get_qminmax`, `get_qscale`, `predict_size`,
//! `update_predictor`) are `pub` as well so the oracle tests can pin their
//! bit-exact behaviour directly.
//!
//! # Mapping onto the local model
//!
//! * The C `MPVMainEncContext` / `MPVEncContext` / `MpegEncContext` /
//!   `AVCodecContext` mirrors live in [`crate::mpegvideo_enc`]
//!   ([`MPVMainEncContext`], [`RateControlContext`], [`RateControlEntry`],
//!   [`Predictor`], [`Avctx`]); this module only adds behaviour.
//! * `AVExpr` is [`rustmpeg_util::eval::AVExpr`]; the `bits2qp` / `qp2bits`
//!   user functions are registered as [`ExprFunc1`] callbacks exactly like
//!   the C `func1[]` table.  The opaque pointer is modelled with
//!   [`std::any::Any`] downcasting to a *copy* of the `RateControlEntry`
//!   (the callbacks only read it, so the copy is bit-identical).
//! * `snprintf`'s 256-byte `stats_out` buffer is reproduced by truncating the
//!   formatted line to 255 bytes.
//! * `sscanf` is replaced by the crate's musl-derived
//!   [`rustmpeg_util::avsscanf::av_sscanf`] engine with the same format
//!   strings; the return-value accounting (`e != 13`, `e != 1`) is identical.
//! * C `double`→`int`/`int64` conversions use the x86-64 `cvttsd2si`
//!   semantics (truncation toward zero, `MIN` on NaN/out-of-range) via
//!   [`f64_to_i32_c`] / [`f64_to_i64_c`] / [`f32_to_i32_c`]; plain `as`
//!   casts saturate and would differ on overflow.
//!
//! # Traps
//!
//! * `get_qminmax` evaluates `qmin * FFABS(factor) + offset + 0.5` in
//!   **float** precision up to the `+ 0.5` (C's usual arithmetic
//!   conversions), then truncates; doing the whole expression in `f64`
//!   changes the result for some factors.
//! * `get_diff_limited_q` computes `maxdiff = FF_QP2LAMBDA * max_qdiff` in
//!   **integer** arithmetic (wrapping) before promoting to `double`.
//! * `init_pass2`'s `i_cplx_sum`/`p_cplx_sum`/`mv_bits_sum` accumulate
//!   `int * float` products converted to `u64` (truncation), and
//!   `const_bits` accumulates `int + int` (wrapping) sign-extended to `u64`.
//! * `ff_vbv_update`'s `left = buffer_size - buffer_index - 1` is a
//!   `double`→`int` truncation; `av_clip(left, min_rate, max_rate)` first
//!   truncates the *double* rates to `int`.
//! * `adaptive_quantization` is entirely **float** (`f32`) arithmetic;
//!   `q` is `double` and only enters through `float` conversions.
//! * The pass-2 statistics parser counts `;` characters (not lines) and
//!   processes exactly `num_entries - max_b_frames` segments; the trailing
//!   segment after the last `;` is ignored.
//!
//! # Documented limits
//!
//! * `AVCodecContext.rc_override` / `rc_override_count` are not present in
//!   the crate's [`Avctx`] mirror, so the `rc_override` user-override loop in
//!   `get_qscale` is a documented no-op (the crate's existing
//!   `mpegvideo_enc` rate-control port has the same limit).
//! * `av_log`'s log context is dropped (`None` is passed): the messages,
//!   levels and formatting are preserved but the per-context prefix is not.
//! * `av_assert0` is `assert!`, `av_assert1` is `debug_assert!` (upstream
//!   `ASSERT_LEVEL == 0` compiles the latter out).
//! * Negative `picture_number` / out-of-range `pict_type` indices are
//!   UB in C; the port returns an error / panics instead of reading
//!   out of bounds.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::manual_div_ceil,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::wildcard_imports,
    clippy::float_cmp,
    clippy::excessive_precision,
    clippy::module_name_repetitions,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc
)]

use std::any::Any;

use crate::mpegvideo_enc::{
    Avctx, MPVMainEncContext, Predictor, RateControlContext, RateControlEntry,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4;
use rustmpeg_util::avsscanf::{av_sscanf, SscanfDst};
use rustmpeg_util::error::averror;
use rustmpeg_util::eval::{av_expr_eval, av_expr_parse, ExprFunc1};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::{av_clip, av_log, AVRational, AV_NOPTS_VALUE};

// ---------------------------------------------------------------------------
// Constants (libavcodec/defs.h, libavutil/avutil.h, mpegvideoenc.h)
// ---------------------------------------------------------------------------

/// `AV_PICTURE_TYPE_NONE` (libavcodec/defs.h).
pub const AV_PICTURE_TYPE_NONE: i32 = 0;
/// `AV_PICTURE_TYPE_I`.
pub const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_P`.
pub const AV_PICTURE_TYPE_P: i32 = 2;
/// `AV_PICTURE_TYPE_B`.
pub const AV_PICTURE_TYPE_B: i32 = 3;
/// `AV_PICTURE_TYPE_S`.
pub const AV_PICTURE_TYPE_S: i32 = 4;

/// `FF_QP2LAMBDA` (libavutil/avutil.h).
const FF_QP2LAMBDA: i32 = 118;
/// `FF_LAMBDA_MAX` (libavutil/avutil.h).
const FF_LAMBDA_MAX: i32 = 256 * 128 - 1;
/// `MAX_FCODE` (mpegvideoenc.h).
const MAX_FCODE: i32 = 7;
/// `AV_CODEC_FLAG_PASS2` (avcodec.h).
const AV_CODEC_FLAG_PASS2: i32 = 1 << 10;
/// `FF_DEBUG_RC` (avcodec.h).
const FF_DEBUG_RC: i32 = 2;
/// `FF_MPV_FLAG_NAQ` (mpegvideoenc.h).
const FF_MPV_FLAG_NAQ: i32 = 0x0010;
/// `CANDIDATE_MB_TYPE_INTRA` (mpegvideoenc.h).
const CANDIDATE_MB_TYPE_INTRA: u32 = 1 << 0;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);

/// `INT_MAX / sizeof(RateControlEntry)` — the C pass-2 entry-count guard
/// (`sizeof(RateControlEntry) == 72` on all supported ABIs).
const MAX_ENTRIES: i32 = i32::MAX / 72;

/// `const_names[]` of `ff_rate_control_init` (NULL-terminated in C).
pub const CONST_NAMES: [&str; 20] = [
    "PI", "E", "iTex", "pTex", "tex", "mv", "fCode", "iCount", "mcVar", "var", "isI", "isP",
    "isB", "avgQP", "qComp", "avgIITex", "avgPITex", "avgPPTex", "avgBPTex", "avgTex",
];
/// `func1_names[]` of `ff_rate_control_init`.
pub const FUNC1_NAMES: [&str; 2] = ["bits2qp", "qp2bits"];

// ---------------------------------------------------------------------------
// C conversion / clamp helpers
// ---------------------------------------------------------------------------

/// C `(int)double` on x86-64 (`cvttsd2si`): truncation toward zero,
/// `i32::MIN` for NaN / out-of-range.
#[inline]
fn f64_to_i32_c(x: f64) -> i32 {
    if x.is_nan() || x >= 2147483648.0 || x < -2147483648.0 {
        i32::MIN
    } else {
        x as i32
    }
}

/// C `(int64_t)double` on x86-64 (`cvttsd2si`): truncation toward zero,
/// `i64::MIN` for NaN / out-of-range.
#[inline]
fn f64_to_i64_c(x: f64) -> i64 {
    if x.is_nan() || x >= 9223372036854775808.0 || x < -9223372036854775808.0 {
        i64::MIN
    } else {
        x as i64
    }
}

/// C `(int)float` on x86-64: truncation toward zero, `i32::MIN` for
/// NaN / out-of-range.
#[inline]
fn f32_to_i32_c(x: f32) -> i32 {
    if x.is_nan() || x >= 2147483648.0 || x < -2147483648.0 {
        i32::MIN
    } else {
        x as i32
    }
}

/// `FFMAX` for `f64` with C ternary NaN semantics.
#[inline]
fn ffmax_f64(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// `FFMAX` for `f32` with C ternary NaN semantics.
#[inline]
fn ffmax_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `av_clipf` (libavutil/common.h).
#[inline]
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

// ---------------------------------------------------------------------------
// ratecontrol.c
// ---------------------------------------------------------------------------

/// `ff_write_pass1_stats` (ratecontrol.c).
///
/// Formats the pass-1 statistics line into `avctx->stats_out` (C:
/// `snprintf(stats_out, 256, ...)`; the 255-byte truncation is reproduced).
pub fn ff_write_pass1_stats(m: &mut MPVMainEncContext) {
    let line = {
        let s = &m.s;
        let pic = s
            .c
            .cur_pic
            .ptr
            .as_ref()
            .expect("ff_write_pass1_stats: cur_pic.ptr is NULL")
            .borrow();
        format!(
            "in:{} out:{} type:{} q:{} itex:{} ptex:{} mv:{} misc:{} \
             fcode:{} bcode:{} mc-var:{} var:{} icount:{} hbits:{};\n",
            pic.display_picture_number,
            pic.coded_picture_number,
            s.c.pict_type,
            pic.f.quality,
            s.i_tex_bits,
            s.p_tex_bits,
            s.mv_bits,
            s.misc_bits,
            s.f_code,
            s.b_code,
            m.mc_mb_var_sum,
            m.mb_var_sum,
            s.i_count,
            m.header_bits
        )
    };
    // C's snprintf writes at most 255 bytes + NUL into the 256-byte buffer.
    let mut line = line;
    if line.len() > 255 {
        line.truncate(255);
    }
    m.s.c.avctx.stats_out = Some(line);
}

/// `get_fpsQ` (ratecontrol.c, static).
pub fn get_fps_q(avctx: &Avctx) -> AVRational {
    if avctx.framerate.num > 0 && avctx.framerate.den > 0 {
        avctx.framerate
    } else {
        avctx.time_base.inv_q()
    }
}

/// `get_fps` (ratecontrol.c, static).
pub fn get_fps(avctx: &Avctx) -> f64 {
    get_fps_q(avctx).q2d()
}

/// `qp2bits` (ratecontrol.c, static inline).
pub fn qp2bits(rce: &RateControlEntry, qp: f64) -> f64 {
    if qp <= 0.0 {
        av_log(None, rustmpeg_util::AV_LOG_ERROR, "qp<=0.0\n");
    }
    rce.qscale as f64
        * rce
            .i_tex_bits
            .wrapping_add(rce.p_tex_bits)
            .wrapping_add(1) as f64
        / qp
}

/// `qp2bits_cb` (ratecontrol.c, static): the `qp2bits` expression function.
pub fn qp2bits_cb(opaque: &mut dyn Any, qp: f64) -> f64 {
    let rce = opaque
        .downcast_mut::<RateControlEntry>()
        .expect("qp2bits_cb: opaque is not a RateControlEntry");
    qp2bits(rce, qp)
}

/// `bits2qp` (ratecontrol.c, static inline).
pub fn bits2qp(rce: &RateControlEntry, bits: f64) -> f64 {
    if bits < 0.9 {
        av_log(None, rustmpeg_util::AV_LOG_ERROR, "bits<0.9\n");
    }
    rce.qscale as f64
        * rce
            .i_tex_bits
            .wrapping_add(rce.p_tex_bits)
            .wrapping_add(1) as f64
        / bits
}

/// `bits2qp_cb` (ratecontrol.c, static): the `bits2qp` expression function.
///
/// C names the parameter `qp` but it is the *bits* argument.
pub fn bits2qp_cb(opaque: &mut dyn Any, qp: f64) -> f64 {
    let rce = opaque
        .downcast_mut::<RateControlEntry>()
        .expect("bits2qp_cb: opaque is not a RateControlEntry");
    bits2qp(rce, qp)
}

/// `get_diff_limited_q` (ratecontrol.c, static).
pub fn get_diff_limited_q(m: &mut MPVMainEncContext, rce: &RateControlEntry, mut q: f64) -> f64 {
    let pict_type = rce.new_pict_type;
    let a = &m.s.c.avctx;
    let last_p_q = m.rc_context.last_qscale_for[AV_PICTURE_TYPE_P as usize];
    let last_non_b_pict_type = m.rc_context.last_non_b_pict_type;
    let last_non_b_q = m.rc_context.last_qscale_for[last_non_b_pict_type as usize];

    if pict_type == AV_PICTURE_TYPE_I
        && (a.i_quant_factor > 0.0 || last_non_b_pict_type == AV_PICTURE_TYPE_P)
    {
        q = last_p_q * a.i_quant_factor.abs() as f64 + a.i_quant_offset as f64;
    } else if pict_type == AV_PICTURE_TYPE_B && a.b_quant_factor > 0.0 {
        q = last_non_b_q * a.b_quant_factor.abs() as f64 + a.b_quant_offset as f64;
    }
    if q < 1.0 {
        q = 1.0;
    }

    /* last qscale / qdiff stuff */
    let last_non_b_pict_type = m.rc_context.last_non_b_pict_type;
    if last_non_b_pict_type == pict_type || pict_type != AV_PICTURE_TYPE_I {
        let last_q = m.rc_context.last_qscale_for[pict_type as usize];
        // C: const int maxdiff = FF_QP2LAMBDA * a->max_qdiff;  (int math)
        let maxdiff = FF_QP2LAMBDA.wrapping_mul(a.max_qdiff);

        if q > last_q + maxdiff as f64 {
            q = last_q + maxdiff as f64;
        } else if q < last_q - maxdiff as f64 {
            q = last_q - maxdiff as f64;
        }
    }

    // Note we cannot do that after blurring
    m.rc_context.last_qscale_for[pict_type as usize] = q;

    if pict_type != AV_PICTURE_TYPE_B {
        m.rc_context.last_non_b_pict_type = pict_type;
    }

    q
}

/// `get_qminmax` (ratecontrol.c, static).
///
/// C signature is `void get_qminmax(int *qmin_ret, int *qmax_ret,
/// MPVMainEncContext *m, int pict_type)`.
pub fn get_qminmax(
    qmin_ret: &mut i32,
    qmax_ret: &mut i32,
    m: &MPVMainEncContext,
    pict_type: i32,
) {
    let mut qmin = m.lmin;
    let mut qmax = m.lmax;

    assert!(qmin <= qmax);

    let a = &m.s.c.avctx;
    match pict_type {
        AV_PICTURE_TYPE_B => {
            // C: (int)(qmin * FFABS(float) + float + 0.5) — float math up to
            // the double `+ 0.5`.
            qmin = f64_to_i32_c((qmin as f32 * a.b_quant_factor.abs() + a.b_quant_offset) as f64 + 0.5);
            qmax = f64_to_i32_c((qmax as f32 * a.b_quant_factor.abs() + a.b_quant_offset) as f64 + 0.5);
        }
        AV_PICTURE_TYPE_I => {
            qmin = f64_to_i32_c((qmin as f32 * a.i_quant_factor.abs() + a.i_quant_offset) as f64 + 0.5);
            qmax = f64_to_i32_c((qmax as f32 * a.i_quant_factor.abs() + a.i_quant_offset) as f64 + 0.5);
        }
        _ => {}
    }

    qmin = av_clip(qmin, 1, FF_LAMBDA_MAX);
    qmax = av_clip(qmax, 1, FF_LAMBDA_MAX);

    if qmax < qmin {
        qmax = qmin;
    }

    *qmin_ret = qmin;
    *qmax_ret = qmax;
}

/// `modify_qscale` (ratecontrol.c, static).
pub fn modify_qscale(
    m: &mut MPVMainEncContext,
    rce: &RateControlEntry,
    mut q: f64,
    frame_num: i32,
) -> f64 {
    let pict_type = rce.new_pict_type;
    let (mut qmin, mut qmax) = (0, 0);
    get_qminmax(&mut qmin, &mut qmax, m, pict_type);

    let buffer_size = m.s.c.avctx.rc_buffer_size as f64;
    let fps = get_fps(&m.s.c.avctx);
    let min_rate = m.s.c.avctx.rc_min_rate as f64 / fps;
    let max_rate = m.s.c.avctx.rc_max_rate as f64 / fps;
    let rcc = &mut m.rc_context;

    /* modulation */
    if rcc.qmod_freq != 0
        && frame_num % rcc.qmod_freq == 0
        && pict_type == AV_PICTURE_TYPE_P
    {
        q *= rcc.qmod_amp as f64;
    }

    /* buffer overflow/underflow protection */
    if buffer_size != 0.0 {
        let expected_size = rcc.buffer_index;
        let mut q_limit;

        if min_rate != 0.0 {
            let mut d = 2.0 * (buffer_size - expected_size) / buffer_size;
            if d > 1.0 {
                d = 1.0;
            } else if d < 0.0001 {
                d = 0.0001;
            }
            q *= d.powf(1.0 / rcc.buffer_aggressivity as f64);

            q_limit = bits2qp(
                rce,
                ffmax_f64(
                    (min_rate - buffer_size + rcc.buffer_index)
                        * m.s.c.avctx.rc_min_vbv_overflow_use as f64,
                    1.0,
                ),
            );

            if q > q_limit {
                if m.s.c.avctx.debug & FF_DEBUG_RC != 0 {
                    av_log(
                        None,
                        rustmpeg_util::AV_LOG_DEBUG,
                        &format!("limiting QP {q} -> {q_limit}\n"),
                    );
                }
                q = q_limit;
            }
        }

        if max_rate != 0.0 {
            let mut d = 2.0 * expected_size / buffer_size;
            if d > 1.0 {
                d = 1.0;
            } else if d < 0.0001 {
                d = 0.0001;
            }
            q /= d.powf(1.0 / rcc.buffer_aggressivity as f64);

            q_limit = bits2qp(
                rce,
                ffmax_f64(
                    rcc.buffer_index * m.s.c.avctx.rc_max_available_vbv_use as f64,
                    1.0,
                ),
            );
            if q < q_limit {
                if m.s.c.avctx.debug & FF_DEBUG_RC != 0 {
                    av_log(
                        None,
                        rustmpeg_util::AV_LOG_DEBUG,
                        &format!("limiting QP {q} -> {q_limit}\n"),
                    );
                }
                q = q_limit;
            }
        }
    }
    if rcc.qsquish == 0.0 || qmin == qmax {
        if q < qmin as f64 {
            q = qmin as f64;
        } else if q > qmax as f64 {
            q = qmax as f64;
        }
    } else {
        let min2 = (qmin as f64).ln();
        let max2 = (qmax as f64).ln();

        q = q.ln();
        q = (q - min2) / (max2 - min2) - 0.5;
        q *= -4.0;
        q = 1.0 / (1.0 + q.exp());
        q = q * (max2 - min2) + min2;

        q = q.exp();
    }

    q
}

/// `get_qscale` (ratecontrol.c, static).
pub fn get_qscale(
    m: &mut MPVMainEncContext,
    rce: &RateControlEntry,
    rate_factor: f64,
    frame_num: i32,
) -> f64 {
    let s = &m.s;
    let rcc = &mut m.rc_context;
    let avctx = &s.c.avctx;
    let pict_type = rce.new_pict_type;
    let mb_num = s.c.mb_num as f64;

    let const_values = [
        std::f64::consts::PI,
        std::f64::consts::E,
        (rce.i_tex_bits as f32 * rce.qscale) as f64,
        (rce.p_tex_bits as f32 * rce.qscale) as f64,
        rce.i_tex_bits
            .wrapping_add(rce.p_tex_bits) as f64
            * rce.qscale as f64,
        rce.mv_bits as f64 / mb_num,
        if rce.pict_type == AV_PICTURE_TYPE_B {
            rce.f_code.wrapping_add(rce.b_code) as f64 * 0.5
        } else {
            rce.f_code as f64
        },
        rce.i_count as f64 / mb_num,
        rce.mc_mb_var_sum as f64 / mb_num,
        rce.mb_var_sum as f64 / mb_num,
        f64::from(rce.pict_type == AV_PICTURE_TYPE_I),
        f64::from(rce.pict_type == AV_PICTURE_TYPE_P),
        f64::from(rce.pict_type == AV_PICTURE_TYPE_B),
        rcc.qscale_sum[pict_type as usize] as f64
            / rcc.frame_count[pict_type as usize] as f64,
        avctx.qcompress as f64,
        rcc.i_cplx_sum[AV_PICTURE_TYPE_I as usize] as f64
            / rcc.frame_count[AV_PICTURE_TYPE_I as usize] as f64,
        rcc.i_cplx_sum[AV_PICTURE_TYPE_P as usize] as f64
            / rcc.frame_count[AV_PICTURE_TYPE_P as usize] as f64,
        rcc.p_cplx_sum[AV_PICTURE_TYPE_P as usize] as f64
            / rcc.frame_count[AV_PICTURE_TYPE_P as usize] as f64,
        rcc.p_cplx_sum[AV_PICTURE_TYPE_B as usize] as f64
            / rcc.frame_count[AV_PICTURE_TYPE_B as usize] as f64,
        (rcc.i_cplx_sum[pict_type as usize]
            .wrapping_add(rcc.p_cplx_sum[pict_type as usize])) as f64
            / rcc.frame_count[pict_type as usize] as f64,
        0.0,
    ];

    // The C callbacks receive a pointer to the live entry; the callbacks only
    // read it, so a bit-identical copy is used as the Any opaque.
    let mut rce_copy = *rce;
    let opaque: &mut dyn Any = &mut rce_copy;
    let mut bits = match &mut rcc.rc_eq_eval {
        Some(e) => av_expr_eval(e, &const_values, opaque),
        None => 0.0,
    };
    if bits.is_nan() {
        let rc_eq = rcc.rc_eq.clone().unwrap_or_default();
        av_log(
            None,
            rustmpeg_util::AV_LOG_ERROR,
            &format!("Error evaluating rc_eq \"{rc_eq}\"\n"),
        );
        return -1.0;
    }

    rcc.pass1_rc_eq_output_sum += bits;
    bits *= rate_factor;
    if bits < 0.0 {
        bits = 0.0;
    }
    bits += 1.0; // avoid 1/0 issues

    /* user override */
    // DOCUMENTED LIMIT: AVCodecContext.rc_override / rc_override_count are
    // not part of the crate's Avctx mirror, so this loop is a no-op.
    let _ = frame_num;

    let mut q = bits2qp(rce, bits);

    /* I/B difference */
    if pict_type == AV_PICTURE_TYPE_I && avctx.i_quant_factor < 0.0 {
        q = -q * avctx.i_quant_factor as f64 + avctx.i_quant_offset as f64;
    } else if pict_type == AV_PICTURE_TYPE_B && avctx.b_quant_factor < 0.0 {
        q = -q * avctx.b_quant_factor as f64 + avctx.b_quant_offset as f64;
    }
    if q < 1.0 {
        q = 1.0;
    }

    q
}

/// `init_pass2` (ratecontrol.c, static).
pub fn init_pass2(m: &mut MPVMainEncContext) -> i32 {
    let fps = get_fps_q(&m.s.c.avctx);
    let mut complexity = [0.0f64; 5]; // approximate bits at quant=1
    let mut const_bits = [0u64; 5]; // quantizer independent bits
    let all_available_bits = av_rescale_q(
        m.bit_rate,
        AVRational::new(m.rc_context.num_entries, 1),
        fps,
    ) as u64;
    let mut rate_factor = 0.0f64;
    let filter_size = f64_to_i32_c(m.s.c.avctx.qblur as f64 * 4.0) | 1;
    let mut expected_bits = 0.0f64; // init to silence gcc warning
    let num_entries = m.rc_context.num_entries;
    let num_entries_usize = num_entries as usize;

    /* find complexity & const_bits & decide the pict_types */
    for i in 0..num_entries_usize {
        let (pict_type, new_pict_type, i_tex_bits, p_tex_bits, mv_bits, misc_bits, qscale) = {
            let rce = &mut m.rc_context.entry[i];
            rce.new_pict_type = rce.pict_type;
            (
                rce.pict_type,
                rce.new_pict_type,
                rce.i_tex_bits,
                rce.p_tex_bits,
                rce.mv_bits,
                rce.misc_bits,
                rce.qscale,
            )
        };
        let rcc = &mut m.rc_context;
        let pt = pict_type as usize;
        rcc.i_cplx_sum[pt] = rcc.i_cplx_sum[pt]
            .wrapping_add((i_tex_bits as f32 * qscale) as u64);
        rcc.p_cplx_sum[pt] = rcc.p_cplx_sum[pt]
            .wrapping_add((p_tex_bits as f32 * qscale) as u64);
        rcc.mv_bits_sum[pt] = rcc.mv_bits_sum[pt].wrapping_add(mv_bits as u64);
        rcc.frame_count[pt] = rcc.frame_count[pt].wrapping_add(1);

        let npt = new_pict_type as usize;
        complexity[npt] +=
            i_tex_bits.wrapping_add(p_tex_bits) as f64 * qscale as f64;
        const_bits[npt] = const_bits[npt]
            .wrapping_add(mv_bits.wrapping_add(misc_bits) as u64);
    }

    let all_const_bits = const_bits[AV_PICTURE_TYPE_I as usize]
        .wrapping_add(const_bits[AV_PICTURE_TYPE_P as usize])
        .wrapping_add(const_bits[AV_PICTURE_TYPE_B as usize]);

    if all_available_bits < all_const_bits {
        av_log(None, rustmpeg_util::AV_LOG_ERROR, "requested bitrate is too low\n");
        return -1;
    }

    let mut qscale = vec![0.0f64; num_entries_usize];
    let mut blurred_qscale = vec![0.0f64; num_entries_usize];
    let mut toobig = 0;

    let mut step = 256.0 * 256.0;
    while step > 0.0000001 {
        expected_bits = 0.0;
        rate_factor += step;

        m.rc_context.buffer_index = (m.s.c.avctx.rc_buffer_size / 2) as f64;

        /* find qscale */
        for i in 0..num_entries_usize {
            let rce = m.rc_context.entry[i];
            qscale[i] = get_qscale(m, &rce, rate_factor, i as i32);
            let pt = rce.pict_type as usize;
            m.rc_context.last_qscale_for[pt] = qscale[i];
        }
        assert!(filter_size % 2 == 1);

        /* fixed I/B QP relative to P mode */
        let start = ffmax_i32(0, num_entries.wrapping_sub(300));
        for i in start..num_entries {
            let rce = m.rc_context.entry[i as usize];
            qscale[i as usize] = get_diff_limited_q(m, &rce, qscale[i as usize]);
        }

        for i in (0..num_entries).rev() {
            let rce = m.rc_context.entry[i as usize];
            qscale[i as usize] = get_diff_limited_q(m, &rce, qscale[i as usize]);
        }

        /* smooth curve */
        for i in 0..num_entries_usize {
            let pict_type = m.rc_context.entry[i].new_pict_type;
            let mut q = 0.0f64;
            let mut sum = 0.0f64;

            for j in 0..filter_size {
                let index = i as i32 + j - filter_size / 2;
                let d = index as f64 - i as f64;
                let qblur = m.s.c.avctx.qblur;
                let coeff = if qblur == 0.0 {
                    1.0
                } else {
                    (-d * d / (qblur * qblur) as f64).exp()
                };

                if index < 0 || index >= num_entries {
                    continue;
                }
                if pict_type != m.rc_context.entry[index as usize].new_pict_type {
                    continue;
                }
                q += qscale[index as usize] * coeff;
                sum += coeff;
            }
            blurred_qscale[i] = q / sum;
        }

        /* find expected bits */
        for i in 0..num_entries_usize {
            let rce = m.rc_context.entry[i];
            let blurred = blurred_qscale[i];
            let new_qscale = modify_qscale(m, &rce, blurred, i as i32);

            m.rc_context.entry[i].new_qscale = new_qscale as f32;
            let mut bits =
                qp2bits(&rce, new_qscale) + rce.mv_bits.wrapping_add(rce.misc_bits) as f64;
            bits += 8.0 * ff_vbv_update(m, f64_to_i32_c(bits)) as f64;

            m.rc_context.entry[i].expected_bits = expected_bits as u64;
            expected_bits += bits;
        }

        if expected_bits > all_available_bits as f64 {
            rate_factor -= step;
            toobig += 1;
        }
        step *= 0.5;
    }

    /* check bitrate calculations and print info */
    let mut qscale_sum = 0.0f64;
    for i in 0..num_entries_usize {
        let new_qscale = m.rc_context.entry[i].new_qscale;
        qscale_sum += av_clip(
            f32_to_i32_c(new_qscale / FF_QP2LAMBDA as f32),
            m.s.c.avctx.qmin,
            m.s.c.avctx.qmax,
        ) as f64;
    }
    assert!(toobig <= 40);
    let _ = qscale_sum;
    let _ = complexity;

    if toobig == 0 {
        av_log(
            None,
            rustmpeg_util::AV_LOG_INFO,
            "[lavc rc] Using all of requested bitrate is not necessary for this video with these parameters.\n",
        );
    } else if toobig == 40 {
        av_log(
            None,
            rustmpeg_util::AV_LOG_ERROR,
            "[lavc rc] Error: bitrate too low for this video with these parameters.\n",
        );
        return -1;
    } else if (expected_bits / all_available_bits as f64 - 1.0).abs() > 0.01 {
        av_log(
            None,
            rustmpeg_util::AV_LOG_ERROR,
            "[lavc rc] Error: 2pass curve failed to converge\n",
        );
        return -1;
    }

    0
}

/// `ff_rate_control_init` (ratecontrol.c).
pub fn ff_rate_control_init(m: &mut MPVMainEncContext) -> i32 {
    if m.s.c.avctx.rc_max_available_vbv_use == 0.0 && m.s.c.avctx.rc_buffer_size != 0 {
        if m.s.c.avctx.rc_max_rate != 0 {
            let fps = get_fps(&m.s.c.avctx);
            m.s.c.avctx.rc_max_available_vbv_use = av_clipf(
                (m.s.c.avctx.rc_max_rate as f64
                    / (m.s.c.avctx.rc_buffer_size as f64 * fps)) as f32,
                1.0 / 3.0,
                1.0,
            );
        } else {
            m.s.c.avctx.rc_max_available_vbv_use = 1.0;
        }
    }

    let rc_eq = m
        .rc_context
        .rc_eq
        .clone()
        .unwrap_or_else(|| "tex^qComp".to_string());
    let funcs1: [ExprFunc1; 2] = [bits2qp_cb, qp2bits_cb];
    match av_expr_parse(
        &rc_eq,
        &CONST_NAMES,
        &FUNC1_NAMES,
        &funcs1,
        &[],
        &[],
    ) {
        Ok(e) => m.rc_context.rc_eq_eval = Some(e),
        Err(res) => {
            av_log(
                None,
                rustmpeg_util::AV_LOG_ERROR,
                &format!("Error parsing rc_eq \"{rc_eq}\"\n"),
            );
            return res;
        }
    }

    for i in 0..5 {
        m.rc_context.pred[i].coeff = FF_QP2LAMBDA as f64 * 7.0;
        m.rc_context.pred[i].count = 1.0;
        m.rc_context.pred[i].decay = 0.4;

        m.rc_context.i_cplx_sum[i] = 1;
        m.rc_context.p_cplx_sum[i] = 1;
        m.rc_context.mv_bits_sum[i] = 1;
        m.rc_context.qscale_sum[i] = 1;
        m.rc_context.frame_count[i] = 1; // 1 is better because of 1/0 and such

        m.rc_context.last_qscale_for[i] = FF_QP2LAMBDA as f64 * 5.0;
    }
    m.rc_context.buffer_index = m.s.c.avctx.rc_initial_buffer_occupancy as f64;
    if m.rc_context.buffer_index == 0.0 {
        m.rc_context.buffer_index =
            (m.s.c.avctx.rc_buffer_size.wrapping_mul(3) / 4) as f64;
    }

    if m.s.c.avctx.flags & AV_CODEC_FLAG_PASS2 != 0 {
        let stats_in = m.s.c.avctx.stats_in.clone().unwrap_or_default();
        let max_b_frames = m.max_b_frames;

        /* find number of pics */
        let mut num = 0i32;
        let mut p = stats_in.as_str();
        while num < MAX_ENTRIES {
            match p.find(';') {
                Some(pos) => {
                    num += 1;
                    p = &p[pos + 1..];
                }
                None => break,
            }
        }
        num = num.wrapping_add(max_b_frames);
        if num <= 0 || num >= MAX_ENTRIES {
            return -1;
        }
        let num_entries = num;
        m.rc_context.entry = vec![RateControlEntry::default(); num_entries as usize];
        m.rc_context.num_entries = num_entries;

        /* init all to skipped P-frames
         * (with B-frames we might have a not encoded frame at the end FIXME) */
        for i in 0..num_entries as usize {
            let rce = &mut m.rc_context.entry[i];
            rce.pict_type = AV_PICTURE_TYPE_P;
            rce.new_pict_type = AV_PICTURE_TYPE_P;
            rce.qscale = FF_QP2LAMBDA as f32 * 2.0;
            rce.new_qscale = FF_QP2LAMBDA as f32 * 2.0;
            rce.misc_bits = m.s.c.mb_num.wrapping_add(10);
            rce.mb_var_sum = m.s.c.mb_num as i64 * 100;
        }

        /* read stats */
        let count = num_entries.wrapping_sub(max_b_frames);
        let segments: Vec<&str> = stats_in.split(';').collect();
        for i in 0..count.max(0) as usize {
            let line = segments.get(i).copied().unwrap_or("");
            let mut picture_number = 0i32;
            let e1 = av_sscanf(
                line,
                " in:%d ",
                &mut [SscanfDst::I32(&mut picture_number)],
            );
            if e1 != 1 || picture_number < 0 || picture_number >= num_entries {
                av_log(
                    None,
                    rustmpeg_util::AV_LOG_ERROR,
                    &format!(
                        "statistics are damaged at line {}, parser out={}\n",
                        i, e1
                    ),
                );
                return -1;
            }

            let mut pict_type = 0i32;
            let mut qscale = 0f32;
            let mut i_tex_bits = 0i32;
            let mut p_tex_bits = 0i32;
            let mut mv_bits = 0i32;
            let mut misc_bits = 0i32;
            let mut f_code = 0i32;
            let mut b_code = 0i32;
            let mut mc_mb_var_sum = 0i64;
            let mut mb_var_sum = 0i64;
            let mut i_count = 0i32;
            let mut header_bits = 0i32;
            let e2 = av_sscanf(
                line,
                " in:%*d out:%*d type:%d q:%f itex:%d ptex:%d \
                 mv:%d misc:%d fcode:%d bcode:%d mc-var:%lld var:%lld \
                 icount:%d hbits:%d",
                &mut [
                    SscanfDst::I32(&mut pict_type),
                    SscanfDst::F32(&mut qscale),
                    SscanfDst::I32(&mut i_tex_bits),
                    SscanfDst::I32(&mut p_tex_bits),
                    SscanfDst::I32(&mut mv_bits),
                    SscanfDst::I32(&mut misc_bits),
                    SscanfDst::I32(&mut f_code),
                    SscanfDst::I32(&mut b_code),
                    SscanfDst::I64(&mut mc_mb_var_sum),
                    SscanfDst::I64(&mut mb_var_sum),
                    SscanfDst::I32(&mut i_count),
                    SscanfDst::I32(&mut header_bits),
                ],
            );
            let e = e1.wrapping_add(e2);
            if e != 13 {
                av_log(
                    None,
                    rustmpeg_util::AV_LOG_ERROR,
                    &format!(
                        "statistics are damaged at line {}, parser out={}\n",
                        i, e
                    ),
                );
                return -1;
            }
            if !(AV_PICTURE_TYPE_I..=AV_PICTURE_TYPE_B).contains(&pict_type) {
                av_log(
                    None,
                    rustmpeg_util::AV_LOG_ERROR,
                    &format!("invalid picture type {pict_type} at line {i}\n"),
                );
                return -1;
            }
            if (f_code as u32) > MAX_FCODE as u32 || (b_code as u32) > MAX_FCODE as u32 {
                av_log(
                    None,
                    rustmpeg_util::AV_LOG_ERROR,
                    &format!("invalid fcode {f_code} / bcode {b_code} at line {i}\n"),
                );
                return -1;
            }

            let rce = &mut m.rc_context.entry[picture_number as usize];
            rce.pict_type = pict_type;
            rce.qscale = qscale;
            rce.i_tex_bits = i_tex_bits;
            rce.p_tex_bits = p_tex_bits;
            rce.mv_bits = mv_bits;
            rce.misc_bits = misc_bits;
            rce.f_code = f_code;
            rce.b_code = b_code;
            rce.mc_mb_var_sum = mc_mb_var_sum;
            rce.mb_var_sum = mb_var_sum;
            rce.i_count = i_count;
            rce.header_bits = header_bits;
        }

        let res = init_pass2(m);
        if res < 0 {
            return res;
        }
    }

    if m.s.c.avctx.flags & AV_CODEC_FLAG_PASS2 == 0 {
        m.rc_context.short_term_qsum = 0.001;
        m.rc_context.short_term_qcount = 0.001;

        m.rc_context.pass1_rc_eq_output_sum = 0.001;
        m.rc_context.pass1_wanted_bits = 0.001;

        if m.s.c.avctx.qblur > 1.0 {
            av_log(None, rustmpeg_util::AV_LOG_ERROR, "qblur too large\n");
            return -1;
        }
        /* init stuff with the user specified complexity */
        let initial_cplx = m.rc_context.initial_cplx;
        if initial_cplx != 0.0 {
            let gop_div = m.gop_size.wrapping_add(3) / 4;
            let b_div = m.max_b_frames.wrapping_add(1);
            let mb_num = m.s.c.mb_num;
            let pict_type0 = m.s.c.pict_type;
            let bit_rate = m.bit_rate;
            for i in 0..60 * 30 {
                let bits = initial_cplx as f64 * (i as f64 / 10000.0 + 1.0) * mb_num as f64;
                let mut rce = RateControlEntry::default();

                // C divides by these without a guard (UB on 0); the port
                // treats a zero divisor as "not this picture type".
                if gop_div != 0 && i % gop_div == 0 {
                    rce.pict_type = AV_PICTURE_TYPE_I;
                } else if b_div != 0 && i % b_div != 0 {
                    rce.pict_type = AV_PICTURE_TYPE_B;
                } else {
                    rce.pict_type = AV_PICTURE_TYPE_P;
                }

                rce.new_pict_type = rce.pict_type;
                rce.mc_mb_var_sum = f64_to_i64_c(bits * mb_num as f64 / 100000.0);
                rce.mb_var_sum = mb_num as i64;

                rce.qscale = FF_QP2LAMBDA as f32 * 2.0;
                rce.f_code = 2;
                rce.b_code = 1;
                rce.misc_bits = 1;

                if pict_type0 == AV_PICTURE_TYPE_I {
                    rce.i_count = mb_num;
                    rce.i_tex_bits = f64_to_i32_c(bits);
                    rce.p_tex_bits = 0;
                    rce.mv_bits = 0;
                } else {
                    rce.i_count = 0; // FIXME we do know this approx
                    rce.i_tex_bits = 0;
                    rce.p_tex_bits = f64_to_i32_c(bits * 0.9);
                    rce.mv_bits = f64_to_i32_c(bits * 0.1);
                }
                let pt = rce.pict_type as usize;
                let rcc = &mut m.rc_context;
                rcc.i_cplx_sum[pt] = rcc.i_cplx_sum[pt]
                    .wrapping_add((rce.i_tex_bits as f32 * rce.qscale) as u64);
                rcc.p_cplx_sum[pt] = rcc.p_cplx_sum[pt]
                    .wrapping_add((rce.p_tex_bits as f32 * rce.qscale) as u64);
                rcc.mv_bits_sum[pt] = rcc.mv_bits_sum[pt].wrapping_add(rce.mv_bits as u64);
                rcc.frame_count[pt] = rcc.frame_count[pt].wrapping_add(1);
                let rate_factor = rcc.pass1_wanted_bits / rcc.pass1_rc_eq_output_sum;

                let _ = get_qscale(m, &rce, rate_factor, i);

                // FIXME misbehaves a little for variable fps
                let fps = get_fps(&m.s.c.avctx);
                m.rc_context.pass1_wanted_bits += bit_rate as f64 / fps;
            }
        }
    }

    if m.s.adaptive_quant != 0 {
        let mb_array_size = m.s.c.mb_stride.wrapping_mul(m.s.c.mb_height) as u32;
        let cplx_len = 2u32.wrapping_mul(mb_array_size) as usize;
        let bits_len = mb_array_size as usize;
        let mut cplx_tab = Vec::new();
        if cplx_tab.try_reserve_exact(cplx_len).is_err() {
            return AVERROR_ENOMEM;
        }
        cplx_tab.resize(cplx_len, 0.0f32);
        let mut bits_tab = Vec::new();
        if bits_tab.try_reserve_exact(bits_len).is_err() {
            return AVERROR_ENOMEM;
        }
        bits_tab.resize(bits_len, 0.0f32);
        m.rc_context.cplx_tab = cplx_tab;
        m.rc_context.bits_tab = bits_tab;
    }

    0
}

/// `ff_rate_control_uninit` (ratecontrol.c).
pub fn ff_rate_control_uninit(rcc: &mut RateControlContext) {
    // rc_eq is always managed via an AVOption and therefore not freed here.
    rcc.rc_eq_eval = None;
    rcc.entry = Vec::new();
    rcc.cplx_tab = Vec::new();
    rcc.bits_tab = Vec::new();
}

/// `ff_vbv_update` (ratecontrol.c).
pub fn ff_vbv_update(m: &mut MPVMainEncContext, frame_size: i32) -> i32 {
    let fps = get_fps(&m.s.c.avctx);
    let buffer_size = m.s.c.avctx.rc_buffer_size as i32;
    let min_rate = m.s.c.avctx.rc_min_rate as f64 / fps;
    let max_rate = m.s.c.avctx.rc_max_rate as f64 / fps;

    if buffer_size != 0 {
        let rcc = &mut m.rc_context;
        rcc.buffer_index -= frame_size as f64;
        if rcc.buffer_index < 0.0 {
            av_log(None, rustmpeg_util::AV_LOG_ERROR, "rc buffer underflow\n");
            if frame_size as f64 > max_rate && m.s.c.qscale == m.s.c.avctx.qmax {
                av_log(
                    None,
                    rustmpeg_util::AV_LOG_ERROR,
                    "max bitrate possibly too small or try trellis with large lmax or increase qmax\n",
                );
            }
            rcc.buffer_index = 0.0;
        }

        let left = f64_to_i32_c(buffer_size as f64 - rcc.buffer_index - 1.0);
        let amin = f64_to_i32_c(min_rate);
        let amax = f64_to_i32_c(max_rate);
        rcc.buffer_index += av_clip(left, amin, amax) as f64;

        if rcc.buffer_index > buffer_size as f64 {
            let mut stuffing = f64_to_i32_c(((rcc.buffer_index - buffer_size as f64) / 8.0).ceil());

            if stuffing < 4 && m.s.c.codec_id == AV_CODEC_ID_MPEG4 {
                stuffing = 4;
            }
            rcc.buffer_index -= 8i32.wrapping_mul(stuffing) as f64;

            if m.s.c.avctx.debug & FF_DEBUG_RC != 0 {
                av_log(
                    None,
                    rustmpeg_util::AV_LOG_DEBUG,
                    &format!("stuffing {stuffing} bytes\n"),
                );
            }

            return stuffing;
        }
    }
    0
}

/// `predict_size` (ratecontrol.c, static).
pub fn predict_size(p: &Predictor, q: f64, var: f64) -> f64 {
    p.coeff * var / (q * p.count)
}

/// `update_predictor` (ratecontrol.c, static).
pub fn update_predictor(p: &mut Predictor, q: f64, var: f64, size: f64) {
    let new_coeff = size * q / (var + 1.0);
    if var < 10.0 {
        return;
    }

    p.count *= p.decay;
    p.coeff *= p.decay;
    p.count += 1.0;
    p.coeff += new_coeff;
}

/// `adaptive_quantization` (ratecontrol.c, static).
///
/// C signature is `adaptive_quantization(RateControlContext *rcc,
/// MPVMainEncContext *m, double q)`; the port takes `m` and reaches into
/// `m.rc_context` so the two `&mut` views cannot alias.
pub fn adaptive_quantization(m: &mut MPVMainEncContext, q: f64) {
    let lumi_masking = (m.s.c.avctx.lumi_masking as f64 / (128.0 * 128.0)) as f32;
    let dark_masking = (m.s.c.avctx.dark_masking as f64 / (128.0 * 128.0)) as f32;
    let temp_cplx_masking = m.s.c.avctx.temporal_cplx_masking;
    let spatial_cplx_masking = m.s.c.avctx.spatial_cplx_masking;
    let p_masking = m.s.c.avctx.p_masking;
    let border_masking = m.border_masking;
    let mut bits_sum = 0.0f32;
    let mut cplx_sum = 0.0f32;
    let qmin = m.s.c.avctx.mb_lmin;
    let qmax = m.s.c.avctx.mb_lmax;
    let mb_width = m.s.c.mb_width;
    let mb_height = m.s.c.mb_height;
    let mb_num = m.s.c.mb_num;
    let mb_stride = m.s.c.mb_stride;

    let s = &mut m.s;
    let rcc = &mut m.rc_context;

    for i in 0..mb_num as usize {
        let mb_xy = s.c.mb_index2xy[i];
        let mut temp_cplx = ((s.mc_mb_var[mb_xy as usize] as f64).sqrt()) as f32; // FIXME merge in pow()
        let mut spat_cplx = ((s.mb_var[mb_xy as usize] as f64).sqrt()) as f32;
        let lumi = s.mb_mean[mb_xy as usize] as i32;
        let mb_x = mb_xy % mb_stride;
        let mb_y = mb_xy / mb_stride;
        let mut mb_factor = 0.0f32;
        if spat_cplx < 4.0 {
            spat_cplx = 4.0; // FIXME fine-tune
        }
        if temp_cplx < 4.0 {
            temp_cplx = 4.0; // FIXME fine-tune
        }

        let cplx;
        let mut factor;
        if s.mb_type[mb_xy as usize] as u32 & CANDIDATE_MB_TYPE_INTRA != 0 {
            // FIXME hq mode
            cplx = spat_cplx;
            // C: factor = 1.0 + p_masking;  (double add, then float)
            factor = (1.0f64 + p_masking as f64) as f32;
        } else {
            cplx = temp_cplx;
            factor = ((temp_cplx as f64).powf(-(temp_cplx_masking as f64))) as f32;
        }
        // C: factor *= pow(...);  — the multiply is done in double.
        factor = (factor as f64
            * (spat_cplx as f64).powf(-(spatial_cplx_masking as f64)))
        as f32;

        if lumi > 127 {
            let t = lumi
                .wrapping_sub(128)
                .wrapping_mul(lumi.wrapping_sub(128)) as f32
                * lumi_masking;
            factor = (factor as f64 * (1.0f64 - t as f64)) as f32;
        } else {
            let t = lumi
                .wrapping_sub(128)
                .wrapping_mul(lumi.wrapping_sub(128)) as f32
                * dark_masking;
            factor = (factor as f64 * (1.0f64 - t as f64)) as f32;
        }

        if mb_x < mb_width / 5 {
            let mb_distance = mb_width / 5 - mb_x;
            mb_factor = mb_distance as f32 / (mb_width / 5) as f32;
        } else if mb_x > 4 * mb_width / 5 {
            let mb_distance = mb_x - 4 * mb_width / 5;
            mb_factor = mb_distance as f32 / (mb_width / 5) as f32;
        }
        if mb_y < mb_height / 5 {
            let mb_distance = mb_height / 5 - mb_y;
            mb_factor = ffmax_f32(mb_factor, mb_distance as f32 / (mb_height / 5) as f32);
        } else if mb_y > 4 * mb_height / 5 {
            let mb_distance = mb_y - 4 * mb_height / 5;
            mb_factor = ffmax_f32(mb_factor, mb_distance as f32 / (mb_height / 5) as f32);
        }

        let t = border_masking * mb_factor;
        factor = (factor as f64 * (1.0f64 - t as f64)) as f32;

        if (factor as f64) < 0.00001 {
            factor = 0.00001f32;
        }

        let bits = cplx * factor;
        cplx_sum += cplx;
        bits_sum += bits;
        rcc.cplx_tab[i] = cplx;
        rcc.bits_tab[i] = bits;
    }

    /* handle qmin/qmax clipping */
    if s.mpv_flags & FF_MPV_FLAG_NAQ != 0 {
        let mut factor = bits_sum / cplx_sum;
        for i in 0..mb_num as usize {
            let mut newq = (q * rcc.cplx_tab[i] as f64 / rcc.bits_tab[i] as f64) as f32;
            newq *= factor;

            if newq > qmax as f32 {
                bits_sum -= rcc.bits_tab[i];
                cplx_sum -= (rcc.cplx_tab[i] as f64 * q / qmax as f64) as f32;
            } else if newq < qmin as f32 {
                bits_sum -= rcc.bits_tab[i];
                cplx_sum -= (rcc.cplx_tab[i] as f64 * q / qmin as f64) as f32;
            }
        }
        if (bits_sum as f64) < 0.001 {
            bits_sum = 0.001f32;
        }
        if (cplx_sum as f64) < 0.001 {
            cplx_sum = 0.001f32;
        }
        factor = bits_sum / cplx_sum;
        for i in 0..mb_num as usize {
            let mb_xy = s.c.mb_index2xy[i] as usize;
            let mut newq = (q * rcc.cplx_tab[i] as f64 / rcc.bits_tab[i] as f64) as f32;
            newq *= factor;

            let mut intq = f64_to_i32_c(newq as f64 + 0.5);
            if intq > qmax {
                intq = qmax;
            } else if intq < qmin {
                intq = qmin;
            }
            s.lambda_table[mb_xy] = intq;
        }
        return;
    }

    for i in 0..mb_num as usize {
        let mb_xy = s.c.mb_index2xy[i] as usize;
        let newq = (q * rcc.cplx_tab[i] as f64 / rcc.bits_tab[i] as f64) as f32;
        let mut intq = f64_to_i32_c(newq as f64 + 0.5);

        if intq > qmax {
            intq = qmax;
        } else if intq < qmin {
            intq = qmin;
        }
        s.lambda_table[mb_xy] = intq;
    }
}

/// `ff_get_2pass_fcode` (ratecontrol.c).
pub fn ff_get_2pass_fcode(m: &mut MPVMainEncContext) -> i32 {
    let picture_number = m.s.picture_number;
    let num_entries = m.rc_context.num_entries;
    if picture_number >= num_entries || picture_number < 0 {
        av_log(
            None,
            rustmpeg_util::AV_LOG_ERROR,
            "Input is longer than 2-pass log file\n",
        );
        return AVERROR_EINVAL;
    }
    let rce = m.rc_context.entry[picture_number as usize];
    m.s.f_code = rce.f_code;
    m.s.b_code = rce.b_code;
    0
}

/// `ff_rate_estimate_qscale` (ratecontrol.c).
pub fn ff_rate_estimate_qscale(m: &mut MPVMainEncContext, dry_run: bool) -> f32 {
    let pict_type = m.s.c.pict_type;
    let picture_number = m.s.picture_number;
    let (mut qmin, mut qmax) = (0, 0);
    get_qminmax(&mut qmin, &mut qmax, m, pict_type);

    let fps = get_fps(&m.s.c.avctx);
    /* update predictors */
    if picture_number > 2 && !dry_run {
        let last_pict_type = m.last_pict_type;
        let last_var = if last_pict_type == AV_PICTURE_TYPE_I {
            m.rc_context.last_mb_var_sum
        } else {
            m.rc_context.last_mc_mb_var_sum
        };
        debug_assert!(m.frame_bits >= m.stuffing_bits);
        let last_qscale = m.rc_context.last_qscale;
        let frame_bits = m.frame_bits;
        let stuffing_bits = m.stuffing_bits;
        update_predictor(
            &mut m.rc_context.pred[last_pict_type as usize],
            last_qscale,
            (last_var as f64).sqrt(),
            frame_bits.wrapping_sub(stuffing_bits) as f64,
        );
    }

    let mut q: f32;
    let mut short_term_q = 0.0f64; /* avoid warning */
    let wanted_bits: i64;
    let mut local_rce = RateControlEntry::default();
    let mut use_pass2 = false;
    let mut rce_idx = 0usize;

    if m.s.c.avctx.flags & AV_CODEC_FLAG_PASS2 != 0 {
        assert!(picture_number >= 0);
        if picture_number >= m.rc_context.num_entries {
            av_log(
                None,
                rustmpeg_util::AV_LOG_ERROR,
                "Input is longer than 2-pass log file\n",
            );
            return -1.0;
        }
        rce_idx = picture_number as usize;
        use_pass2 = true;
        wanted_bits = m.rc_context.entry[rce_idx].expected_bits as i64;
    } else {
        /* FIXME add a dts field to AVFrame and ensure it is set and use it
         * here instead of reordering but the reordering is simpler for now
         * until H.264 B-pyramid must be handled. */
        let dts_pic = if pict_type == AV_PICTURE_TYPE_B || m.s.c.low_delay != 0 {
            m.s.c.cur_pic.ptr.clone()
        } else {
            m.s.c.last_pic.ptr.clone()
        };
        let wanted_bits_double = match &dts_pic {
            Some(p) if p.borrow().f.pts != AV_NOPTS_VALUE => {
                m.bit_rate as f64 * p.borrow().f.pts as f64 / fps
            }
            _ => m.bit_rate as f64 * picture_number as f64 / fps,
        };
        if wanted_bits_double >= 9223372036854775808.0 {
            av_log(
                None,
                rustmpeg_util::AV_LOG_WARNING,
                "Bits exceed 64bit range\n",
            );
            wanted_bits = i64::MAX;
        } else {
            wanted_bits = f64_to_i64_c(ffmax_f64(wanted_bits_double, i64::MIN as f64));
        }
    }

    let diff = m.total_bits as f64 - wanted_bits as f64;
    let mut br_compensation = ((m.s.c.avctx.bit_rate_tolerance as f64 - diff)
        / m.s.c.avctx.bit_rate_tolerance as f64) as f32;
    if br_compensation <= 0.0 {
        br_compensation = 0.001;
    }

    let var = if pict_type == AV_PICTURE_TYPE_I {
        m.mb_var_sum
    } else {
        m.mc_mb_var_sum
    };

    if use_pass2 {
        if pict_type != AV_PICTURE_TYPE_I {
            assert!(pict_type == m.rc_context.entry[rce_idx].new_pict_type);
        }

        q = m.rc_context.entry[rce_idx].new_qscale / br_compensation;
    } else {
        local_rce.pict_type = pict_type;
        local_rce.new_pict_type = pict_type;
        local_rce.mc_mb_var_sum = m.mc_mb_var_sum;
        local_rce.mb_var_sum = m.mb_var_sum;
        local_rce.qscale = FF_QP2LAMBDA as f32 * 2.0;
        local_rce.f_code = m.s.f_code;
        local_rce.b_code = m.s.b_code;
        local_rce.misc_bits = 1;

        let bits = predict_size(
            &m.rc_context.pred[pict_type as usize],
            local_rce.qscale as f64,
            (var as f64).sqrt(),
        );
        if pict_type == AV_PICTURE_TYPE_I {
            local_rce.i_count = m.s.c.mb_num;
            local_rce.i_tex_bits = f64_to_i32_c(bits);
            local_rce.p_tex_bits = 0;
            local_rce.mv_bits = 0;
        } else {
            local_rce.i_count = 0; // FIXME we do know this approx
            local_rce.i_tex_bits = 0;
            local_rce.p_tex_bits = f64_to_i32_c(bits * 0.9);
            local_rce.mv_bits = f64_to_i32_c(bits * 0.1);
        }
        let pt = pict_type as usize;
        let rcc = &mut m.rc_context;
        rcc.i_cplx_sum[pt] = rcc.i_cplx_sum[pt]
            .wrapping_add((local_rce.i_tex_bits as f32 * local_rce.qscale) as u64);
        rcc.p_cplx_sum[pt] = rcc.p_cplx_sum[pt]
            .wrapping_add((local_rce.p_tex_bits as f32 * local_rce.qscale) as u64);
        rcc.mv_bits_sum[pt] = rcc.mv_bits_sum[pt].wrapping_add(local_rce.mv_bits as u64);
        rcc.frame_count[pt] = rcc.frame_count[pt].wrapping_add(1);
        let rate_factor =
            rcc.pass1_wanted_bits / rcc.pass1_rc_eq_output_sum * br_compensation as f64;

        q = get_qscale(m, &local_rce, rate_factor, picture_number) as f32;
        if q < 0.0 {
            return -1.0;
        }

        assert!(q > 0.0);
        q = get_diff_limited_q(m, &local_rce, q as f64) as f32;
        assert!(q > 0.0);

        // FIXME type dependent blur like in 2-pass
        if pict_type == AV_PICTURE_TYPE_P || m.intra_only != 0 {
            let qblur = m.s.c.avctx.qblur as f64;
            let rcc = &mut m.rc_context;
            rcc.short_term_qsum *= qblur;
            rcc.short_term_qcount *= qblur;

            rcc.short_term_qsum += q as f64;
            rcc.short_term_qcount += 1.0;
            short_term_q = rcc.short_term_qsum / rcc.short_term_qcount;
            q = short_term_q as f32;
        }
        assert!(q > 0.0);

        q = modify_qscale(m, &local_rce, q as f64, picture_number) as f32;

        let bit_rate = m.bit_rate;
        m.rc_context.pass1_wanted_bits += bit_rate as f64 / fps;

        assert!(q > 0.0);
    }

    if m.s.c.avctx.debug & FF_DEBUG_RC != 0 {
        let pic_char = rustmpeg_util::av_get_picture_type_char(pict_type);
        av_log(
            None,
            rustmpeg_util::AV_LOG_DEBUG,
            &format!(
                "{pic_char} qp:{qmin}<{q:.1}<{qmax} {picture_number} want:{} total:{} comp:{br_compensation:.6} st_q:{short_term_q:.2} size:{} var:{}/{} br:{} fps:{}\n",
                wanted_bits.wrapping_div(1000),
                m.total_bits.wrapping_div(1000),
                m.frame_bits,
                m.mb_var_sum,
                m.mc_mb_var_sum,
                m.bit_rate.wrapping_div(1000),
                f64_to_i32_c(fps),
            ),
        );
    }

    if q < qmin as f32 {
        q = qmin as f32;
    } else if q > qmax as f32 {
        q = qmax as f32;
    }

    if m.s.adaptive_quant != 0 {
        adaptive_quantization(m, q as f64);
    } else {
        q = f64_to_i32_c(q as f64 + 0.5) as f32;
    }

    if !dry_run {
        let mc_mb_var_sum = m.mc_mb_var_sum;
        let mb_var_sum = m.mb_var_sum;
        let rcc = &mut m.rc_context;
        rcc.last_qscale = q as f64;
        rcc.last_mc_mb_var_sum = mc_mb_var_sum;
        rcc.last_mb_var_sum = mb_var_sum;
    }
    q
}

/// `FFMAX` for `i32`.
#[inline]
fn ffmax_i32(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}
