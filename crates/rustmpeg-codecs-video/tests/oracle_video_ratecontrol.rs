//! Oracle tests for `libavcodec/ratecontrol.c` (FFmpeg release/9.1).
//!
//! The port under test is [`rustmpeg_codecs_video::ratecontrol`].
//!
//! # Fixture provenance
//!
//! `oracle_video_ratecontrol.hex` is the hex encoding of the output of a C
//! oracle that compiles the **real** `libavcodec/ratecontrol.c` from the
//! FFmpeg release/9.1 branch (gcc, MSYS2 ucrt64) against minimal stub
//! headers.  The only non-upstream code in the oracle is a tiny
//! `av_expr_parse`/`av_expr_eval` recursive-descent evaluator for the
//! `+ - * / ^` grammar (the real `libavutil/eval.c` is already ported and
//! tested in `rustmpeg-util`); every rate-control function, every constant
//! and every struct layout is the upstream C.  The oracle prints each
//! result as little-endian hex bytes, one `<name> <hex>` line per call, so
//! the Rust port is compared byte-for-byte (including NaN/inf bit
//! patterns).
//!
//! # Coverage
//!
//! * `qp2bits` / `bits2qp` (including the `qp<=0` / `bits<0.9` log paths),
//!   `get_fps_q` / `get_fps` (framerate vs inverted time_base, zero and
//!   negative components).
//! * `get_qminmax` for every picture type with positive/negative/zero
//!   quant factors and offsets (float-precision `+0.5` truncation).
//! * `get_diff_limited_q` (I/P/B, `last_non_b_pict_type` combinations,
//!   integer `maxdiff` wrapping).
//! * `modify_qscale` (qsquish clip vs continuous, VBV min/max rate,
//!   qmod, buffer aggressivity).
//! * `get_qscale` with seven different `rc_eq` expressions including the
//!   `bits2qp`/`qp2bits` user functions.
//! * `ff_vbv_update` (underflow, stuffing, MPEG-4 4-byte stuffing).
//! * `predict_size` / `update_predictor` (var < 10 early return).
//! * `adaptive_quantization` (NAQ on/off, all masking options, border
//!   masking, intra/inter MB types).
//! * `ff_write_pass1_stats` (the exact 256-byte `snprintf` line).
//! * `ff_get_2pass_fcode` (in-range and out-of-range picture numbers).
//! * `ff_rate_control_init` pass-2 statistics parsing + `init_pass2`
//!   (three bitrates x VBV on/off x qblur 0/0.5/1.0).
//! * `ff_rate_estimate_qscale` pass 1, pass 2 and `dry_run`.
//!
//! # Live CLI oracle
//!
//! When a system `ffmpeg` / `ffprobe` is on `PATH` (candidates whose
//! `-version` mentions "rustmpeg" are skipped, `ORACLE_FFMPEG` /
//! `ORACLE_FFPROBE` override), a 2-pass MPEG-4 encode is driven through
//! the real binary: pass 1 produces a statistics file, which is fed to
//! `ff_rate_control_init` (PASS2) and the parsed `RateControlEntry`
//! fields are compared against the text.  This validates the `sscanf`
//! parser against real FFmpeg output.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::float_cmp)]
#![allow(clippy::excessive_precision)]

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::process::Command;
use std::rc::Rc;

use rustmpeg_codecs_video::mpegvideo_enc::{
    Avctx, MPVMainEncContext, MPVPicture, Predictor, RateControlEntry,
};
use rustmpeg_codecs_video::ratecontrol::{
    adaptive_quantization, bits2qp, bits2qp_cb, CONST_NAMES, ff_get_2pass_fcode,
    ff_rate_control_init, ff_rate_control_uninit, ff_rate_estimate_qscale, ff_vbv_update,
    ff_write_pass1_stats, get_diff_limited_q, get_fps, get_fps_q, get_qminmax, get_qscale,
    modify_qscale, predict_size, qp2bits, qp2bits_cb, update_predictor, AV_PICTURE_TYPE_B,
    AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_NONE, AV_PICTURE_TYPE_P, AV_PICTURE_TYPE_S,
    FUNC1_NAMES,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4;
use rustmpeg_util::eval::{av_expr_parse, ExprFunc1};
use rustmpeg_util::{AVFrame, AVRational, AV_NOPTS_VALUE};

/// Hex-encoded output of the compiled-C oracle (see module docs).
const FIXTURE_HEX: &str = include_str!("oracle_video_ratecontrol.hex");

const FF_QP2LAMBDA: i32 = 118;
const AV_CODEC_FLAG_PASS2: i32 = 1 << 10;

// ---------------------------------------------------------------------------
// fixture decoding
// ---------------------------------------------------------------------------

fn hex_decode(s: &str) -> String {
    let b = s.as_bytes();
    assert_eq!(b.len() % 2, 0, "odd hex length");
    let mut out = String::with_capacity(b.len() / 2);
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16).unwrap_or_else(|| panic!("bad hex at {i}"));
        let lo = (b[i + 1] as char).to_digit(16).unwrap_or_else(|| panic!("bad hex at {i}"));
        out.push(char::from_u32((hi << 4 | lo) as u32).unwrap());
    }
    out
}

#[derive(Debug)]
struct Fixtures {
    map: HashMap<String, VecDeque<String>>,
}

impl Fixtures {
    fn new() -> Self {
        let text = hex_decode(FIXTURE_HEX);
        let mut map: HashMap<String, VecDeque<String>> = HashMap::new();
        for line in text.lines() {
            let mut it = line.splitn(2, ' ');
            let name = it.next().unwrap_or("").to_string();
            let hex = it.next().unwrap_or("").to_string();
            map.entry(name).or_default().push_back(hex);
        }
        Self { map }
    }

    fn next(&mut self, name: &str) -> String {
        self.map
            .get_mut(name)
            .unwrap_or_else(|| panic!("no fixture group {name}"))
            .pop_front()
            .unwrap_or_else(|| panic!("fixture group {name} exhausted"))
    }
}

fn hx(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}
fn hx_f64(v: f64) -> String {
    hx(&v.to_le_bytes())
}
fn hx_f32(v: f32) -> String {
    hx(&v.to_le_bytes())
}
fn hx_i32(v: i32) -> String {
    hx(&v.to_le_bytes())
}
fn hx_u64(v: u64) -> String {
    hx(&v.to_le_bytes())
}

// ---------------------------------------------------------------------------
// context scaffolding (mirrors the C oracle's zero_main / set_fps)
// ---------------------------------------------------------------------------

fn zero_main() -> MPVMainEncContext {
    let mut m = MPVMainEncContext::default();
    m.s.c.avctx.qmin = 2;
    m.s.c.avctx.qmax = 31;
    m.s.c.avctx.max_qdiff = 3;
    m.s.c.avctx.qcompress = 0.5;
    m.s.c.avctx.qblur = 0.5;
    m.s.c.avctx.bit_rate_tolerance = 0;
    m.s.c.avctx.mb_lmin = 2 * FF_QP2LAMBDA;
    m.s.c.avctx.mb_lmax = 31 * FF_QP2LAMBDA;
    m.s.c.avctx.codec_id = AV_CODEC_ID_MPEG4;
    m.lmin = 2 * FF_QP2LAMBDA;
    m.lmax = 31 * FF_QP2LAMBDA;
    m.gop_size = 12;
    m.max_b_frames = 2;
    m.bit_rate = 200000;
    m.s.c.mb_num = 16;
    m.s.c.mb_width = 4;
    m.s.c.mb_height = 4;
    m.s.c.mb_stride = 4;
    m.s.c.pict_type = AV_PICTURE_TYPE_P;
    m.s.c.codec_id = AV_CODEC_ID_MPEG4;
    m.s.f_code = 2;
    m.s.b_code = 1;
    m
}

fn set_fps(m: &mut MPVMainEncContext, num: i32, den: i32) {
    m.s.c.avctx.time_base = AVRational::new(den, num);
    m.s.c.avctx.framerate = AVRational::new(num, den);
}

fn funcs1() -> [ExprFunc1; 2] {
    [bits2qp_cb, qp2bits_cb]
}

// ---------------------------------------------------------------------------
// oracle scenarios
// ---------------------------------------------------------------------------

fn oracle_qp2bits(fx: &mut Fixtures) {
    let qt = [1, 2, 5, 236, 1000];
    let it = [0, 1, 100, 100000];
    let pt = [0, 3, 50, 5000];
    for &a in &qt {
        for &b in &it {
            for &c in &pt {
                let mut rce = RateControlEntry::default();
                rce.qscale = a as f32;
                rce.i_tex_bits = b;
                rce.p_tex_bits = c;
                for &qp in &[0.5f64, 1.0, 236.0] {
                    assert_eq!(hx_f64(qp2bits(&rce, qp)), fx.next("qp2bits"));
                    assert_eq!(hx_f64(bits2qp(&rce, qp)), fx.next("bits2qp"));
                }
            }
        }
    }
}

fn oracle_get_fps(fx: &mut Fixtures) {
    let vals = [
        [0, 0, 1, 25],
        [25, 1, 1, 25],
        [30000, 1001, 1001, 30000],
        [24, 1, 0, 0],
        [1, 1, 1, 1],
        [-1, 2, 3, 4],
    ];
    for v in vals {
        let mut a = Avctx::default();
        a.framerate = AVRational::new(v[0], v[1]);
        a.time_base = AVRational::new(v[2], v[3]);
        let q = get_fps_q(&a);
        assert_eq!(
            format!("{}{}", hx_i32(q.num), hx_i32(q.den)),
            fx.next("get_fps_q")
        );
        assert_eq!(hx_f64(get_fps(&a)), fx.next("get_fps"));
    }
}

fn oracle_get_qminmax(fx: &mut Fixtures) {
    let pts = [
        AV_PICTURE_TYPE_NONE,
        AV_PICTURE_TYPE_I,
        AV_PICTURE_TYPE_P,
        AV_PICTURE_TYPE_B,
        AV_PICTURE_TYPE_S,
    ];
    let fac = [0.0f32, 1.0, 0.5, 2.0, -1.5, 1.0 / 3.0];
    let off = [0.0f32, 1.0, -2.0, 0.25];
    for &p in &pts {
        for (fi, &f) in fac.iter().enumerate() {
            for (oi, &o) in off.iter().enumerate() {
                let mut m = zero_main();
                m.s.c.avctx.i_quant_factor = f;
                m.s.c.avctx.b_quant_factor = fac[(fi + 1) % 6];
                m.s.c.avctx.i_quant_offset = o;
                m.s.c.avctx.b_quant_offset = off[(oi + 1) % 4];
                let (mut qmin, mut qmax) = (0, 0);
                get_qminmax(&mut qmin, &mut qmax, &m, p);
                assert_eq!(
                    format!("{}{}", hx_i32(qmin), hx_i32(qmax)),
                    fx.next("get_qminmax")
                );
            }
        }
    }
}

fn oracle_get_diff_limited_q(fx: &mut Fixtures) {
    let pts = [AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P, AV_PICTURE_TYPE_B];
    let qs = [0.5f64, 1.0, 100.0, 590.0, 10000.0];
    for &p in &pts {
        for &q in &qs {
            for l in 0..3 {
                let mut m = zero_main();
                for i in 0..5 {
                    m.rc_context.last_qscale_for[i] = 100.0 + i as f64 * 37.0;
                }
                m.rc_context.last_non_b_pict_type = pts[l];
                m.s.c.avctx.i_quant_factor = if l == 0 { 0.0 } else { 0.7 };
                m.s.c.avctx.b_quant_factor = if l == 2 { 0.0 } else { 1.3 };
                m.s.c.avctx.i_quant_offset = 3.0;
                m.s.c.avctx.b_quant_offset = -4.0;
                m.s.c.avctx.max_qdiff = (l as i32 + 1) * 3;
                let mut rce = RateControlEntry::default();
                rce.new_pict_type = p;
                assert_eq!(
                    hx_f64(get_diff_limited_q(&mut m, &rce, q)),
                    fx.next("get_diff_limited_q")
                );
            }
        }
    }
}

fn oracle_modify_qscale(fx: &mut Fixtures) {
    let pts = [AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P, AV_PICTURE_TYPE_B];
    let qs = [0.5f64, 1.0, 50.0, 590.0, 5000.0];
    let bufs = [0i64, 1000, 100000];
    let mins = [0i64, 1000];
    let maxs = [0i64, 1000, 100000];
    let squish = [0.0f32, 0.5, 1.0];
    for &p in &pts {
        for q in 0..5 {
            for b in 0..3 {
                for sq in 0..3 {
                    let mut m = zero_main();
                    set_fps(&mut m, 25, 1);
                    m.s.c.avctx.rc_buffer_size = bufs[b];
                    m.s.c.avctx.rc_min_rate = mins[(b + q) % 2];
                    m.s.c.avctx.rc_max_rate = maxs[(b + q) % 3];
                    m.s.c.avctx.rc_min_vbv_overflow_use = 0.25;
                    m.s.c.avctx.rc_max_available_vbv_use = 0.75;
                    m.rc_context.qsquish = squish[sq];
                    m.rc_context.qmod_freq = if q % 2 != 0 { 3 } else { 0 };
                    m.rc_context.qmod_amp = 1.5;
                    m.rc_context.buffer_aggressivity = 0.5;
                    m.rc_context.buffer_index = 500.0;
                    m.lmin = 2 * FF_QP2LAMBDA;
                    m.lmax = 31 * FF_QP2LAMBDA;
                    m.s.c.avctx.i_quant_factor = 0.7;
                    m.s.c.avctx.b_quant_factor = 1.3;
                    let mut rce = RateControlEntry::default();
                    rce.new_pict_type = p;
                    rce.i_tex_bits = 100;
                    rce.p_tex_bits = 200;
                    rce.qscale = 236.0;
                    assert_eq!(
                        hx_f64(modify_qscale(&mut m, &rce, qs[q], 7)),
                        fx.next("modify_qscale")
                    );
                }
            }
        }
    }
}

fn oracle_get_qscale(fx: &mut Fixtures) {
    let eqs = [
        "tex^qComp",
        "iTex+pTex",
        "bits2qp(tex)",
        "qp2bits(tex)",
        "mv+var",
        "avgQP",
        "tex",
    ];
    let pts = [AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P, AV_PICTURE_TYPE_B];
    for eq in eqs {
        for p in 0..3 {
            let mut m = zero_main();
            set_fps(&mut m, 25, 1);
            m.rc_context.rc_eq = Some(eq.to_string());
            let f1 = funcs1();
            let expr = av_expr_parse(eq, &CONST_NAMES, &FUNC1_NAMES, &f1, &[], &[])
                .expect("av_expr_parse");
            m.rc_context.rc_eq_eval = Some(expr);
            m.s.c.avctx.i_quant_factor = if p == 0 { -0.5 } else { 0.0 };
            m.s.c.avctx.b_quant_factor = if p == 2 { -0.75 } else { 0.0 };
            m.s.c.avctx.i_quant_offset = 2.0;
            m.s.c.avctx.b_quant_offset = -1.0;
            m.s.c.mb_num = 16;
            m.rc_context.qscale_sum[AV_PICTURE_TYPE_I as usize] = 1000;
            m.rc_context.qscale_sum[AV_PICTURE_TYPE_P as usize] = 2000;
            m.rc_context.qscale_sum[AV_PICTURE_TYPE_B as usize] = 3000;
            m.rc_context.frame_count[AV_PICTURE_TYPE_I as usize] = 2;
            m.rc_context.frame_count[AV_PICTURE_TYPE_P as usize] = 3;
            m.rc_context.frame_count[AV_PICTURE_TYPE_B as usize] = 4;
            m.rc_context.i_cplx_sum[AV_PICTURE_TYPE_I as usize] = 111;
            m.rc_context.i_cplx_sum[AV_PICTURE_TYPE_P as usize] = 222;
            m.rc_context.p_cplx_sum[AV_PICTURE_TYPE_P as usize] = 333;
            m.rc_context.p_cplx_sum[AV_PICTURE_TYPE_B as usize] = 444;
            let mut rce = RateControlEntry::default();
            rce.new_pict_type = pts[p];
            rce.pict_type = pts[p];
            rce.i_tex_bits = 100;
            rce.p_tex_bits = 200;
            rce.mv_bits = 30;
            rce.i_count = 10;
            rce.mc_mb_var_sum = 12345;
            rce.mb_var_sum = 6789;
            rce.f_code = 2;
            rce.b_code = 1;
            rce.qscale = 236.0;
            assert_eq!(
                hx_f64(get_qscale(&mut m, &rce, 1.5, 3)),
                fx.next("get_qscale")
            );
            m.rc_context.rc_eq_eval = None;
        }
    }
}

fn oracle_vbv_update(fx: &mut Fixtures) {
    let bufs = [0i64, 1000, 100000];
    let mins = [0i64, 1000];
    let maxs = [0i64, 1000, 100000];
    let sizes = [0i32, 1, 100, 100000];
    for &b in &bufs {
        for &mn in &mins {
            for &mx in &maxs {
                for (s, &size) in sizes.iter().enumerate() {
                    let mut m = zero_main();
                    set_fps(&mut m, 25, 1);
                    m.s.c.avctx.rc_buffer_size = b;
                    m.s.c.avctx.rc_min_rate = mn;
                    m.s.c.avctx.rc_max_rate = mx;
                    m.s.c.avctx.qmax = 31;
                    m.s.c.qscale = if s % 2 != 0 { 31 } else { 10 };
                    m.rc_context.buffer_index = 500.0;
                    let st = ff_vbv_update(&mut m, size);
                    assert_eq!(
                        format!("{}{}", hx_i32(st), hx_f64(m.rc_context.buffer_index)),
                        fx.next("ff_vbv_update")
                    );
                }
            }
        }
    }
}

fn oracle_predict(fx: &mut Fixtures) {
    let vars = [0.0f64, 9.9, 10.0, 100.0, 1e9];
    let qs = [0.5f64, 1.0, 236.0, 1000.0];
    let sizes = [0.0f64, 1.0, 100.0, 1e6];
    for &var in &vars {
        for &q in &qs {
            for &size in &sizes {
                let mut p = Predictor {
                    coeff: 826.0,
                    count: 1.0,
                    decay: 0.4,
                };
                assert_eq!(hx_f64(predict_size(&p, q, var)), fx.next("predict_size"));
                update_predictor(&mut p, q, var, size);
                assert_eq!(
                    format!("{}{}{}", hx_f64(p.coeff), hx_f64(p.count), hx_f64(p.decay)),
                    fx.next("update_predictor")
                );
            }
        }
    }
}

fn oracle_adaptive_quantization(fx: &mut Fixtures) {
    let mb_num = 16usize;
    let mb_w = 4i32;
    let mb_h = 4i32;
    let mb_stride = 4i32;
    let flags = [0i32, 0x0010];
    let masks = [
        [0.0f32, 0.0, 0.0, 0.0, 0.0],
        [0.5f32, 0.25, 0.75, 0.1, 0.2],
        [-0.5f32, -0.25, 1.5, 0.0, 0.0],
    ];
    for &flag in &flags {
        for (k, mask) in masks.iter().enumerate() {
            let mut m = zero_main();
            m.s.c.mb_num = mb_num as i32;
            m.s.c.mb_width = mb_w;
            m.s.c.mb_height = mb_h;
            m.s.c.mb_stride = mb_stride;
            m.s.c.mb_index2xy = (0..mb_num as i32).collect();
            m.s.mb_type = vec![0u16; (mb_stride * mb_h) as usize];
            m.s.mb_var = vec![0u16; (mb_stride * mb_h) as usize];
            m.s.mc_mb_var = vec![0u16; (mb_stride * mb_h) as usize];
            m.s.mb_mean = vec![0u8; (mb_stride * mb_h) as usize];
            m.s.lambda_table = vec![0i32; (mb_stride * mb_h) as usize];
            for i in 0..mb_num {
                m.s.mb_type[i] = if i % 3 == 0 { 1 } else { 0 };
                m.s.mb_var[i] = (i * 37 + 1) as u16;
                m.s.mc_mb_var[i] = (i * 91 + 3) as u16;
                m.s.mb_mean[i] = (i * 17) as u8;
            }
            m.rc_context.cplx_tab = vec![0.0f32; 2 * mb_stride as usize * mb_h as usize];
            m.rc_context.bits_tab = vec![0.0f32; 2 * mb_stride as usize * mb_h as usize];
            m.s.mpv_flags = flag;
            m.s.c.avctx.lumi_masking = mask[0];
            m.s.c.avctx.dark_masking = mask[1];
            m.s.c.avctx.temporal_cplx_masking = mask[2];
            m.s.c.avctx.spatial_cplx_masking = mask[3];
            m.s.c.avctx.p_masking = mask[4];
            m.border_masking = if k == 1 { 0.3 } else { 0.0 };
            m.s.c.avctx.mb_lmin = 2 * FF_QP2LAMBDA;
            m.s.c.avctx.mb_lmax = 31 * FF_QP2LAMBDA;
            adaptive_quantization(&mut m, 236.0);
            let mut out = String::new();
            for i in 0..(mb_stride * mb_h) as usize {
                out.push_str(&hx_i32(m.s.lambda_table[i]));
            }
            for i in 0..mb_num {
                out.push_str(&hx_f32(m.rc_context.cplx_tab[i]));
            }
            for i in 0..mb_num {
                out.push_str(&hx_f32(m.rc_context.bits_tab[i]));
            }
            assert_eq!(out, fx.next("adaptive_quantization"));
        }
    }
}

fn oracle_write_pass1_stats(fx: &mut Fixtures) {
    let mut m = zero_main();
    let mut f = AVFrame::new();
    f.pts = 42;
    f.quality = 236;
    let mut pic = MPVPicture::default();
    pic.f = f;
    pic.display_picture_number = 7;
    pic.coded_picture_number = 9;
    m.s.c.cur_pic.ptr = Some(Rc::new(RefCell::new(pic)));
    m.s.c.pict_type = AV_PICTURE_TYPE_I;
    m.s.i_tex_bits = 100;
    m.s.p_tex_bits = 200;
    m.s.mv_bits = 30;
    m.s.misc_bits = 40;
    m.s.f_code = 2;
    m.s.b_code = 1;
    m.mc_mb_var_sum = 12345;
    m.mb_var_sum = 6789;
    m.s.i_count = 10;
    m.header_bits = 55;
    ff_write_pass1_stats(&mut m);
    let line = m.s.c.avctx.stats_out.clone().unwrap_or_default();
    assert_eq!(hx(line.as_bytes()), fx.next("ff_write_pass1_stats"));
}

fn oracle_get_2pass_fcode(fx: &mut Fixtures) {
    let mut m = zero_main();
    m.rc_context.num_entries = 4;
    m.rc_context.entry = vec![RateControlEntry::default(); 4];
    for i in 0..4 {
        m.rc_context.entry[i].f_code = i as i32 + 1;
        m.rc_context.entry[i].b_code = i as i32 + 2;
    }
    for pn in [0i32, 3, 4] {
        m.s.picture_number = pn;
        let r = ff_get_2pass_fcode(&mut m);
        assert_eq!(
            format!("{}{}{}", hx_i32(r), hx_i32(m.s.f_code), hx_i32(m.s.b_code)),
            fx.next("ff_get_2pass_fcode")
        );
    }
}

const STATS4: &str = concat!(
    "in:0 out:0 type:1 q:2.000000 itex:1000 ptex:0 mv:100 misc:50 fcode:2 bcode:1 mc-var:12345 var:67890 icount:16 hbits:200;\n",
    "in:1 out:1 type:2 q:3.000000 itex:0 ptex:500 mv:80 misc:40 fcode:2 bcode:1 mc-var:11111 var:22222 icount:0 hbits:150;\n",
    "in:2 out:2 type:3 q:4.000000 itex:0 ptex:300 mv:60 misc:30 fcode:2 bcode:1 mc-var:9999 var:8888 icount:0 hbits:100;\n",
    "in:3 out:3 type:2 q:3.500000 itex:0 ptex:450 mv:70 misc:35 fcode:2 bcode:1 mc-var:10000 var:20000 icount:0 hbits:140;\n",
);

fn oracle_pass2_init(fx: &mut Fixtures) {
    let rates = [200000i64, 1000000, 10000000];
    let bufs = [0i64, 100000];
    let qblurs = [0.0f32, 0.5, 1.0];
    for &rate in &rates {
        for &buf in &bufs {
            for &qb in &qblurs {
                let mut m = zero_main();
                set_fps(&mut m, 25, 1);
                m.bit_rate = rate;
                m.s.c.avctx.rc_buffer_size = buf;
                m.s.c.avctx.qblur = qb;
                m.s.c.avctx.i_quant_factor = 0.7;
                m.s.c.avctx.b_quant_factor = 1.3;
                m.s.c.avctx.i_quant_offset = 1.0;
                m.s.c.avctx.b_quant_offset = -1.0;
                m.s.c.avctx.flags = AV_CODEC_FLAG_PASS2;
                m.s.c.avctx.stats_in = Some(STATS4.to_string());
                m.max_b_frames = 0;
                m.s.c.mb_num = 16;
                let res = ff_rate_control_init(&mut m);
                let mut out = hx_i32(res);
                if res == 0 {
                    out.push_str(&hx_i32(m.rc_context.num_entries));
                    for i in 0..m.rc_context.num_entries as usize {
                        out.push_str(&hx_f32(m.rc_context.entry[i].new_qscale));
                        out.push_str(&hx_u64(m.rc_context.entry[i].expected_bits));
                        out.push_str(&hx_i32(m.rc_context.entry[i].new_pict_type));
                    }
                    out.push_str(&hx_f64(m.rc_context.buffer_index));
                }
                assert_eq!(out, fx.next("rate_control_init_pass2"));
                ff_rate_control_uninit(&mut m.rc_context);
            }
        }
    }
}

fn oracle_estimate_pass1(fx: &mut Fixtures) {
    let mut m = zero_main();
    set_fps(&mut m, 25, 1);
    m.bit_rate = 200000;
    m.s.c.avctx.bit_rate_tolerance = 200000;
    m.s.c.avctx.flags = 0;
    m.s.c.avctx.qblur = 0.5;
    m.s.c.avctx.qcompress = 0.5;
    m.s.c.avctx.qmin = 2;
    m.s.c.avctx.qmax = 31;
    m.s.c.avctx.i_quant_factor = 0.0;
    m.s.c.avctx.b_quant_factor = 0.0;
    m.s.c.avctx.i_quant_offset = 0.0;
    m.s.c.avctx.b_quant_offset = 0.0;
    m.s.c.avctx.rc_buffer_size = 0;
    m.s.c.avctx.rc_min_rate = 0;
    m.s.c.avctx.rc_max_rate = 0;
    m.s.c.avctx.stats_in = None;
    m.max_b_frames = 0;
    m.gop_size = 12;
    m.s.c.mb_num = 16;
    m.s.c.low_delay = 0;
    let mut f = AVFrame::new();
    f.pts = AV_NOPTS_VALUE;
    let mut pic = MPVPicture::default();
    pic.f = f;
    let pic = Rc::new(RefCell::new(pic));
    m.s.c.cur_pic.ptr = Some(pic.clone());
    m.s.c.last_pic.ptr = Some(pic);
    let res = ff_rate_control_init(&mut m);
    assert_eq!(hx_i32(res), fx.next("rate_control_init_pass1"));
    let types = [
        AV_PICTURE_TYPE_I,
        AV_PICTURE_TYPE_P,
        AV_PICTURE_TYPE_P,
        AV_PICTURE_TYPE_B,
        AV_PICTURE_TYPE_P,
    ];
    for (i, &pt) in types.iter().enumerate() {
        m.s.c.pict_type = pt;
        m.s.picture_number = i as i32;
        m.last_pict_type = if i == 0 { AV_PICTURE_TYPE_NONE } else { types[i - 1] };
        m.mb_var_sum = 1000 + i as i64 * 111;
        m.mc_mb_var_sum = 2000 + i as i64 * 222;
        m.frame_bits = 5000 + i as i32 * 100;
        m.stuffing_bits = 0;
        m.total_bits = 5000i64 * i as i64 + 100 * i as i64 * (i as i64 - 1) / 2;
        let q = ff_rate_estimate_qscale(&mut m, false);
        let out = format!(
            "{}{}{}{}{}{}",
            hx_f32(q),
            hx_f64(m.rc_context.last_qscale),
            hx_f64(m.rc_context.short_term_qsum),
            hx_f64(m.rc_context.short_term_qcount),
            hx_f64(m.rc_context.pass1_wanted_bits),
            hx_f64(m.rc_context.pass1_rc_eq_output_sum),
        );
        assert_eq!(out, fx.next("rate_estimate_qscale_pass1"));
    }
    ff_rate_control_uninit(&mut m.rc_context);
}

fn oracle_estimate_pass2(fx: &mut Fixtures) {
    let mut m = zero_main();
    set_fps(&mut m, 25, 1);
    m.bit_rate = 200000;
    m.s.c.avctx.bit_rate_tolerance = 200000;
    m.s.c.avctx.flags = AV_CODEC_FLAG_PASS2;
    m.s.c.avctx.stats_in = Some(STATS4.to_string());
    m.s.c.avctx.qblur = 0.5;
    m.s.c.avctx.qcompress = 0.5;
    m.s.c.avctx.qmin = 2;
    m.s.c.avctx.qmax = 31;
    m.s.c.avctx.i_quant_factor = 0.7;
    m.s.c.avctx.b_quant_factor = 1.3;
    m.s.c.avctx.i_quant_offset = 1.0;
    m.s.c.avctx.b_quant_offset = -1.0;
    m.s.c.avctx.rc_buffer_size = 0;
    m.s.c.avctx.rc_min_rate = 0;
    m.s.c.avctx.rc_max_rate = 0;
    m.max_b_frames = 0;
    m.s.c.mb_num = 16;
    let res = ff_rate_control_init(&mut m);
    assert_eq!(hx_i32(res), fx.next("rate_control_init_pass2_est"));
    let types = [
        AV_PICTURE_TYPE_I,
        AV_PICTURE_TYPE_P,
        AV_PICTURE_TYPE_B,
        AV_PICTURE_TYPE_P,
    ];
    let totals = [0i64, 5000, 12000, 20000];
    for (i, &pt) in types.iter().enumerate() {
        m.s.c.pict_type = pt;
        m.s.picture_number = i as i32;
        m.total_bits = totals[i];
        m.mb_var_sum = 1000 + i as i64 * 111;
        m.mc_mb_var_sum = 2000 + i as i64 * 222;
        m.frame_bits = 5000 + i as i32 * 100;
        m.stuffing_bits = 0;
        let q = ff_rate_estimate_qscale(&mut m, false);
        assert_eq!(hx_f32(q), fx.next("rate_estimate_qscale_pass2"));
    }
    ff_rate_control_uninit(&mut m.rc_context);
}

fn oracle_estimate_dry(fx: &mut Fixtures) {
    let mut m = zero_main();
    set_fps(&mut m, 25, 1);
    m.bit_rate = 200000;
    m.s.c.avctx.bit_rate_tolerance = 200000;
    m.s.c.avctx.flags = 0;
    m.s.c.avctx.qblur = 0.5;
    m.s.c.avctx.qmin = 2;
    m.s.c.avctx.qmax = 31;
    m.s.c.avctx.rc_buffer_size = 0;
    m.max_b_frames = 0;
    m.s.c.mb_num = 16;
    m.s.c.low_delay = 0;
    let mut f = AVFrame::new();
    f.pts = AV_NOPTS_VALUE;
    let mut pic = MPVPicture::default();
    pic.f = f;
    let pic = Rc::new(RefCell::new(pic));
    m.s.c.cur_pic.ptr = Some(pic.clone());
    m.s.c.last_pic.ptr = Some(pic);
    ff_rate_control_init(&mut m);
    m.s.c.pict_type = AV_PICTURE_TYPE_P;
    m.s.picture_number = 5;
    m.last_pict_type = AV_PICTURE_TYPE_P;
    m.mb_var_sum = 1000;
    m.mc_mb_var_sum = 2000;
    m.frame_bits = 5000;
    m.stuffing_bits = 0;
    m.total_bits = 25000;
    let q = ff_rate_estimate_qscale(&mut m, true);
    assert_eq!(
        format!("{}{}", hx_f32(q), hx_f64(m.rc_context.last_qscale)),
        fx.next("rate_estimate_qscale_dry")
    );
    ff_rate_control_uninit(&mut m.rc_context);
}

// ---------------------------------------------------------------------------
// live ffmpeg / ffprobe oracle
// ---------------------------------------------------------------------------

fn find_binary(name: &str) -> Option<std::path::PathBuf> {
    let override_var = if name == "ffmpeg" {
        std::env::var_os("ORACLE_FFMPEG")
    } else {
        std::env::var_os("ORACLE_FFPROBE")
    };
    if let Some(p) = override_var {
        let p = std::path::PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for ext in ["", ".exe", ".com", ".bat", ".cmd"] {
            let cand = dir.join(format!("{name}{ext}"));
            if cand.is_file() {
                if let Ok(out) = Command::new(&cand).arg("-version").output() {
                    let stdout = String::from_utf8_lossy(&out.stdout).to_lowercase();
                    let stderr = String::from_utf8_lossy(&out.stderr).to_lowercase();
                    if !stdout.contains("rustmpeg") && !stderr.contains("rustmpeg") {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

fn generate_yuv() -> Vec<u8> {
    let (w, h, frames) = (16usize, 16usize, 3usize);
    let mut data = Vec::with_capacity(w * h * 3 / 2 * frames);
    for f in 0..frames {
        for y in 0..h {
            for x in 0..w {
                data.push((x * 16 + y * 8 + f * 32) as u8);
            }
        }
        data.extend(std::iter::repeat(128u8).take((w / 2) * (h / 2)));
        data.extend(std::iter::repeat(128u8).take((w / 2) * (h / 2)));
    }
    data
}

/// Minimal parser for the `ff_write_pass1_stats` line format, used as the
/// independent oracle for the live-ffmpeg statistics round trip.
fn parse_stats_line(line: &str) -> Vec<i64> {
    let line = line.trim().trim_end_matches(';').trim();
    let mut out = Vec::new();
    for tok in line.split_whitespace() {
        let (_, val) = tok.split_once(':').unwrap_or((tok, "0"));
        out.push(val.parse::<i64>().unwrap_or(0));
    }
    out
}

#[test]
fn live_ffmpeg_2pass_stats() {
    let Some(ffmpeg) = find_binary("ffmpeg") else {
        eprintln!("live_ffmpeg_2pass_stats: no ffmpeg on PATH, skipped");
        return;
    };
    let tmp = std::env::temp_dir().join(format!("rustmpeg_rc_oracle_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let input = tmp.join("input.yuv");
    std::fs::write(&input, generate_yuv()).unwrap();
    let passlog = tmp.join("pass");
    let out = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "16x16",
            "-r",
            "25",
            "-i",
        ])
        .arg(&input)
        .args([
            "-c:v",
            "mpeg4",
            "-b:v",
            "200000",
            "-pass",
            "1",
            "-passlogfile",
        ])
        .arg(&passlog)
        .args(["-f", "null", "-"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ffmpeg pass1 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let log = if tmp.join("pass-0.log").is_file() {
        tmp.join("pass-0.log")
    } else if tmp.join("pass-stats.log").is_file() {
        tmp.join("pass-stats.log")
    } else {
        let mut found = None;
        for e in std::fs::read_dir(&tmp).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x == "log") {
                found = Some(p);
                break;
            }
        }
        found.expect("ffmpeg pass log file")
    };
    let text = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(!lines.is_empty(), "empty pass log");

    // Feed the real FFmpeg statistics file to the port.
    let mut m = zero_main();
    set_fps(&mut m, 25, 1);
    m.bit_rate = 200000;
    // The ffmpeg CLI defaults `-i_qfactor 0.8 -b_qfactor 0.8`; mirror them so
    // get_qminmax() produces the same I/B qmin/qmax as the real encoder.
    m.s.c.avctx.i_quant_factor = 0.8;
    m.s.c.avctx.b_quant_factor = 0.8;
    m.s.c.avctx.flags = AV_CODEC_FLAG_PASS2;
    m.s.c.avctx.stats_in = Some(text.clone());
    m.max_b_frames = 0;
    m.s.c.mb_num = 1; // 16x16 -> one macroblock
    let res = ff_rate_control_init(&mut m);
    assert_eq!(res, 0, "ff_rate_control_init rejected a real FFmpeg stats file");
    assert_eq!(m.rc_context.num_entries as usize, lines.len());
    for (i, line) in lines.iter().enumerate() {
        let f = parse_stats_line(line);
        assert_eq!(f.len(), 14, "bad stats line {line}");
        let e = &m.rc_context.entry[i];
        assert_eq!(e.pict_type, f[2] as i32, "type mismatch line {i}");
        assert_eq!(e.qscale, f[3] as f32, "q mismatch line {i}");
        assert_eq!(e.i_tex_bits, f[4] as i32, "itex mismatch line {i}");
        assert_eq!(e.p_tex_bits, f[5] as i32, "ptex mismatch line {i}");
        assert_eq!(e.mv_bits, f[6] as i32, "mv mismatch line {i}");
        assert_eq!(e.misc_bits, f[7] as i32, "misc mismatch line {i}");
        assert_eq!(e.f_code, f[8] as i32, "fcode mismatch line {i}");
        assert_eq!(e.b_code, f[9] as i32, "bcode mismatch line {i}");
        assert_eq!(e.mc_mb_var_sum, f[10], "mc-var mismatch line {i}");
        assert_eq!(e.mb_var_sum, f[11], "var mismatch line {i}");
        assert_eq!(e.i_count, f[12] as i32, "icount mismatch line {i}");
        assert_eq!(e.header_bits, f[13] as i32, "hbits mismatch line {i}");
    }
    ff_rate_control_uninit(&mut m.rc_context);

    // Round trip: our own pass-1 line must parse back to the same fields.
    let mut w = zero_main();
    let mut f = AVFrame::new();
    f.pts = 0;
    f.quality = 236;
    let mut pic = MPVPicture::default();
    pic.f = f;
    pic.display_picture_number = 3;
    pic.coded_picture_number = 4;
    w.s.c.cur_pic.ptr = Some(Rc::new(RefCell::new(pic)));
    w.s.c.pict_type = AV_PICTURE_TYPE_P;
    w.s.i_tex_bits = 11;
    w.s.p_tex_bits = 22;
    w.s.mv_bits = 33;
    w.s.misc_bits = 44;
    w.s.f_code = 2;
    w.s.b_code = 1;
    w.mc_mb_var_sum = 55;
    w.mb_var_sum = 66;
    w.s.i_count = 77;
    w.header_bits = 88;
    ff_write_pass1_stats(&mut w);
    let our_line = w.s.c.avctx.stats_out.clone().unwrap_or_default();
    let ours = parse_stats_line(&our_line);
    assert_eq!(ours.len(), 14);
    assert_eq!(ours[0], 3);
    assert_eq!(ours[1], 4);
    assert_eq!(ours[2], AV_PICTURE_TYPE_P as i64);
    assert_eq!(ours[3], 236);
    assert_eq!(ours[4], 11);
    assert_eq!(ours[5], 22);
    assert_eq!(ours[6], 33);
    assert_eq!(ours[7], 44);
    assert_eq!(ours[8], 2);
    assert_eq!(ours[9], 1);
    assert_eq!(ours[10], 55);
    assert_eq!(ours[11], 66);
    assert_eq!(ours[12], 77);
    assert_eq!(ours[13], 88);

    let _ = std::fs::remove_dir_all(&tmp);
}

// ---------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------

#[test]
fn oracle_video_ratecontrol() {
    let mut fx = Fixtures::new();
    oracle_qp2bits(&mut fx);
    oracle_get_fps(&mut fx);
    oracle_get_qminmax(&mut fx);
    oracle_get_diff_limited_q(&mut fx);
    oracle_modify_qscale(&mut fx);
    oracle_get_qscale(&mut fx);
    oracle_vbv_update(&mut fx);
    oracle_predict(&mut fx);
    oracle_adaptive_quantization(&mut fx);
    oracle_write_pass1_stats(&mut fx);
    oracle_get_2pass_fcode(&mut fx);
    oracle_pass2_init(&mut fx);
    oracle_estimate_pass1(&mut fx);
    oracle_estimate_pass2(&mut fx);
    oracle_estimate_dry(&mut fx);
}



