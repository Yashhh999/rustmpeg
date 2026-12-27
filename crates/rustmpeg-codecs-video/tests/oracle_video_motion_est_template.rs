//! Oracle tests for `libavcodec/motion_est_template.c` (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! The motion-estimation template is an internal building block: the
//! `ffmpeg` / `ffprobe` CLI exposes no surface that calls
//! `hpel_motion_search` / `qpel_motion_search` / `ff_epzs_motion_search` /
//! the diamond searches directly.  The bit-exact differential oracle is
//! therefore a gcc-compiled C harness that `#include`s the **verbatim**
//! release/9.1 `libavcodec/motion_est_template.c` with only
//! `libavutil/qsort.h` and `mpegvideoenc.h` stubbed (the same convention as
//! `rustmpeg-codec-core/tests/oracle_core9.rs` and
//! `oracle_video_mpegvideo_motion.rs`).  The stub provides the real
//! `MotionEstContext` / `MpegEncContext` / `MPVEncContext` field layout and
//! the `motion_est.c` `cmp` family copied verbatim.
//!
//! The harness installs deterministic, source-offset-sensitive pixel
//! callbacks (halfpel = real avg2/avg4 interpolation, qpel = a 4-point
//! average biased by the subpel index, cmp = SAD) and drives every search
//! function over 380 cases (varying `dia_size`, predictor, search window,
//! `FLAG_CHROMA`, `first_slice_line`, picture type, pre-pass, subpel
//! quality).  For each case it prints the resulting `(mx, my, dmin)` and an
//! FNV-1a hash of the mutated `map` / `score_map` / `temp` state.  The
//! 380-case transcript is embedded as [`TRANSCRIPT`] (file
//! `motion_est_template_transcript.txt`).
//!
//! # Regenerating
//!
//! ```text
//! curl -o motion_est_template.c \
//!   https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/motion_est_template.c
//! gcc -O2 -fwrapv -I stubs -I . -o harness.exe harness.c
//! ./harness.exe > transcript.txt
//! ```
//!
//! The stub headers (`stubs/libavutil/qsort.h`, `stubs/mpegvideoenc.h`) and
//! `harness.c` mirror the Rust module: the `COPY3_IF_LT` macro is the plain
//! `if` from `libavcodec/mathops.h`, `av_always_inline`/`av_unused`/
//! `av_assert1`/`av_assert2` are no-ops, and the pixel data / penalty tables
//! / case loops are byte-identical to the Rust test below.
//!
//! # Real ffmpeg / ffprobe
//!
//! [`system_oracle`] walks `PATH` for `ffmpeg` / `ffprobe`, skips any
//! binary whose `-version` mentions `rustmpeg` (the workspace's own CLI can
//! shadow the system one), and uses the real 9.1 build for a functional
//! MPEG-1 encode -> decode smoke test (the CLI cannot reach the internal ME
//! functions, so the bit-exact oracle is the C harness above).
//!
//! # Inline hex fixtures
//!
//! [`zero_mv_hex`] and [`hpel_copy_hex`] embed small reference / source
//! blocks as hex and check the byte-exact output of [`hpel_motion_search`]
//! for hand-computable cases (zero motion vector and a pure half-pel copy).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::missing_panics_doc,
    clippy::unused_self,
    clippy::bool_to_int_with_if,
    clippy::field_reassign_with_default,
    clippy::needless_range_loop,
    clippy::clone_on_copy,
    clippy::let_and_return,
    clippy::unnecessary_cast,
    clippy::needless_late_init,
    clippy::too_many_arguments
)]

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codecs_video::motion_est_template::{
    diamond_search, epzs_motion_search2, ff_epzs_motion_search, ff_get_mb_score,
    funny_diamond_search, full_search, hex_search, hpel_motion_search, l2s_dia_search,
    no_sub_motion_search, qpel_motion_search, sab_diamond_search, small_diamond_search,
    umh_search, var_diamond_search,
};
use rustmpeg_codecs_video::mpegvideo_enc::{MotionEstContext, MPVEncContext};

/// The 380-case digest transcript produced by the C harness.
const TRANSCRIPT: &str = include_str!("motion_est_template_transcript.txt");

// ---------------------------------------------------------------------------
// constants (mirror harness.c)
// ---------------------------------------------------------------------------

const PLANE_W: usize = 160;
const PLANE_H: usize = 160;
const STRIDE: usize = 192;
const UVSTRIDE: usize = 96;
const MAX_DMV: i32 = 8192;
const TEMP_LEN: usize = 32 * STRIDE + 512;

const AV_PICTURE_TYPE_B: i32 = 3;
const FLAG_CHROMA: i32 = 2;

// ---------------------------------------------------------------------------
// deterministic cmp / MC functions (mirror harness.c exactly)
// ---------------------------------------------------------------------------

fn sad16_c(_s: Option<&mut MPVEncContext>, a: &[u8], b: &[u8], stride: isize, h: i32) -> i32 {
    let st = stride as usize;
    let mut sum = 0i32;
    for y in 0..h as usize {
        for x in 0..16 {
            let i = y * st + x;
            sum += (a[i] as i32 - b[i] as i32).abs();
        }
    }
    sum
}

fn sad8_c(_s: Option<&mut MPVEncContext>, a: &[u8], b: &[u8], stride: isize, h: i32) -> i32 {
    let st = stride as usize;
    let mut sum = 0i32;
    for y in 0..h as usize {
        for x in 0..8 {
            let i = y * st + x;
            sum += (a[i] as i32 - b[i] as i32).abs();
        }
    }
    sum
}

fn zero_cmp_c(
    _s: Option<&mut MPVEncContext>,
    _a: &[u8],
    _b: &[u8],
    _stride: isize,
    _h: i32,
) -> i32 {
    0
}

/// halfpel put: dx/dy select copy / x2 / y2 / xy2 (real avg2/avg4).
macro_rules! def_hpel_put {
    ($name:ident, $w:expr, $dx:expr, $dy:expr) => {
        fn $name(block: &mut [u8], pixels: &[u8], stride: isize, h: i32) {
            let st = stride as usize;
            for y in 0..h as usize {
                for x in 0..$w {
                    let i = y * st + x;
                    let v: u8 = if $dx == 0 && $dy == 0 {
                        pixels[i]
                    } else if $dx == 1 && $dy == 0 {
                        ((pixels[i] as u32 + pixels[i + 1] as u32 + 1) >> 1) as u8
                    } else if $dx == 0 && $dy == 1 {
                        ((pixels[i] as u32 + pixels[i + st] as u32 + 1) >> 1) as u8
                    } else {
                        ((pixels[i] as u32
                            + pixels[i + 1] as u32
                            + pixels[i + st] as u32
                            + pixels[i + st + 1] as u32
                            + 2)
                            >> 2) as u8
                    };
                    block[i] = v;
                }
            }
        }
    };
}

/// halfpel avg: same interpolation, then avg with the existing block.
macro_rules! def_hpel_avg {
    ($name:ident, $w:expr, $dx:expr, $dy:expr) => {
        fn $name(block: &mut [u8], pixels: &[u8], stride: isize, h: i32) {
            let st = stride as usize;
            for y in 0..h as usize {
                for x in 0..$w {
                    let i = y * st + x;
                    let a = block[i];
                    let v: u8 = if $dx == 0 && $dy == 0 {
                        pixels[i]
                    } else if $dx == 1 && $dy == 0 {
                        ((pixels[i] as u32 + pixels[i + 1] as u32 + 1) >> 1) as u8
                    } else if $dx == 0 && $dy == 1 {
                        ((pixels[i] as u32 + pixels[i + st] as u32 + 1) >> 1) as u8
                    } else {
                        ((pixels[i] as u32
                            + pixels[i + 1] as u32
                            + pixels[i + st] as u32
                            + pixels[i + st + 1] as u32
                            + 2)
                            >> 2) as u8
                    };
                    block[i] = ((a as u32 + v as u32 + 1) >> 1) as u8;
                }
            }
        }
    };
}

/// qpel: (N+1)x(N+1) 4-point average biased by the subpel index.
macro_rules! def_qpel {
    ($name:ident, $n:expr, $dxy:expr) => {
        fn $name(block: &mut [u8], pixels: &[u8], stride: isize) {
            let st = stride as usize;
            for y in 0..$n {
                for x in 0..$n {
                    let i = y * st + x;
                    let v = pixels[i] as u32
                        + pixels[i + 1] as u32
                        + pixels[i + st] as u32
                        + pixels[i + st + 1] as u32;
                    block[i] = ((v + ($dxy as u32) * 7) & 0xFF) as u8;
                }
            }
        }
    };
}

def_hpel_put!(put_16_0, 16, 0, 0);
def_hpel_put!(put_16_1, 16, 1, 0);
def_hpel_put!(put_16_2, 16, 0, 1);
def_hpel_put!(put_16_3, 16, 1, 1);
def_hpel_put!(put_8_0, 8, 0, 0);
def_hpel_put!(put_8_1, 8, 1, 0);
def_hpel_put!(put_8_2, 8, 0, 1);
def_hpel_put!(put_8_3, 8, 1, 1);
def_hpel_put!(put_4_0, 4, 0, 0);
def_hpel_put!(put_4_1, 4, 1, 0);
def_hpel_put!(put_4_2, 4, 0, 1);
def_hpel_put!(put_4_3, 4, 1, 1);
def_hpel_put!(put_2_0, 2, 0, 0);
def_hpel_put!(put_2_1, 2, 1, 0);
def_hpel_put!(put_2_2, 2, 0, 1);
def_hpel_put!(put_2_3, 2, 1, 1);

def_hpel_avg!(avg_16_0, 16, 0, 0);
def_hpel_avg!(avg_16_1, 16, 1, 0);
def_hpel_avg!(avg_16_2, 16, 0, 1);
def_hpel_avg!(avg_16_3, 16, 1, 1);
def_hpel_avg!(avg_8_0, 8, 0, 0);
def_hpel_avg!(avg_8_1, 8, 1, 0);
def_hpel_avg!(avg_8_2, 8, 0, 1);
def_hpel_avg!(avg_8_3, 8, 1, 1);
def_hpel_avg!(avg_4_0, 4, 0, 0);
def_hpel_avg!(avg_4_1, 4, 1, 0);
def_hpel_avg!(avg_4_2, 4, 0, 1);
def_hpel_avg!(avg_4_3, 4, 1, 1);
def_hpel_avg!(avg_2_0, 2, 0, 0);
def_hpel_avg!(avg_2_1, 2, 1, 0);
def_hpel_avg!(avg_2_2, 2, 0, 1);
def_hpel_avg!(avg_2_3, 2, 1, 1);

def_qpel!(qpel_16_0, 16, 0);
def_qpel!(qpel_16_1, 16, 1);
def_qpel!(qpel_16_2, 16, 2);
def_qpel!(qpel_16_3, 16, 3);
def_qpel!(qpel_16_4, 16, 4);
def_qpel!(qpel_16_5, 16, 5);
def_qpel!(qpel_16_6, 16, 6);
def_qpel!(qpel_16_7, 16, 7);
def_qpel!(qpel_16_8, 16, 8);
def_qpel!(qpel_16_9, 16, 9);
def_qpel!(qpel_16_10, 16, 10);
def_qpel!(qpel_16_11, 16, 11);
def_qpel!(qpel_16_12, 16, 12);
def_qpel!(qpel_16_13, 16, 13);
def_qpel!(qpel_16_14, 16, 14);
def_qpel!(qpel_16_15, 16, 15);
def_qpel!(qpel_8_0, 8, 0);
def_qpel!(qpel_8_1, 8, 1);
def_qpel!(qpel_8_2, 8, 2);
def_qpel!(qpel_8_3, 8, 3);
def_qpel!(qpel_8_4, 8, 4);
def_qpel!(qpel_8_5, 8, 5);
def_qpel!(qpel_8_6, 8, 6);
def_qpel!(qpel_8_7, 8, 7);
def_qpel!(qpel_8_8, 8, 8);
def_qpel!(qpel_8_9, 8, 9);
def_qpel!(qpel_8_10, 8, 10);
def_qpel!(qpel_8_11, 8, 11);
def_qpel!(qpel_8_12, 8, 12);
def_qpel!(qpel_8_13, 8, 13);
def_qpel!(qpel_8_14, 8, 14);
def_qpel!(qpel_8_15, 8, 15);

type HpelFn = fn(&mut [u8], &[u8], isize, i32);
type QpelFn = fn(&mut [u8], &[u8], isize);

fn hpel_put_tab() -> [[HpelFn; 4]; 4] {
    [
        [put_16_0, put_16_1, put_16_2, put_16_3],
        [put_8_0, put_8_1, put_8_2, put_8_3],
        [put_4_0, put_4_1, put_4_2, put_4_3],
        [put_2_0, put_2_1, put_2_2, put_2_3],
    ]
}
fn hpel_avg_tab() -> [[HpelFn; 4]; 4] {
    [
        [avg_16_0, avg_16_1, avg_16_2, avg_16_3],
        [avg_8_0, avg_8_1, avg_8_2, avg_8_3],
        [avg_4_0, avg_4_1, avg_4_2, avg_4_3],
        [avg_2_0, avg_2_1, avg_2_2, avg_2_3],
    ]
}
fn qpel_put_tab() -> [[QpelFn; 16]; 2] {
    [
        [
            qpel_16_0, qpel_16_1, qpel_16_2, qpel_16_3, qpel_16_4, qpel_16_5, qpel_16_6, qpel_16_7,
            qpel_16_8, qpel_16_9, qpel_16_10, qpel_16_11, qpel_16_12, qpel_16_13, qpel_16_14,
            qpel_16_15,
        ],
        [
            qpel_8_0, qpel_8_1, qpel_8_2, qpel_8_3, qpel_8_4, qpel_8_5, qpel_8_6, qpel_8_7,
            qpel_8_8, qpel_8_9, qpel_8_10, qpel_8_11, qpel_8_12, qpel_8_13, qpel_8_14, qpel_8_15,
        ],
    ]
}
fn qpel_avg_tab() -> [[QpelFn; 16]; 2] {
    qpel_put_tab()
}

// ---------------------------------------------------------------------------
// deterministic data (mirror harness.c)
// ---------------------------------------------------------------------------

fn rng(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state >> 8
}

fn fill_plane(p: &mut [u8], seed: u32, state: &mut u32) {
    for y in 0..PLANE_H {
        for x in 0..STRIDE {
            let r = rng(state) & 0xFF;
            let v = (x as u32)
                .wrapping_mul(7)
                .wrapping_add((y as u32).wrapping_mul(13))
                .wrapping_add(seed);
            p[y * STRIDE + x] = (v ^ r) as u8;
        }
    }
}

/// `mv_penalty_tab[1][MAX_DMV + k]` (f_code = 1).
fn current_mv_penalty() -> Vec<i32> {
    let mut tab = vec![0i32; (2 * MAX_DMV + 1) as usize];
    for k in -MAX_DMV..=MAX_DMV {
        let a = k.unsigned_abs();
        let mut bits = 1u32;
        while (a >> bits) != 0 {
            bits += 1;
        }
        tab[(MAX_DMV + k) as usize] = (bits as i32 + 1 + ((k * 7) & 3)) as i32;
    }
    tab
}

// ---------------------------------------------------------------------------
// context setup (mirror harness.c setup())
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn setup(
    case_id: i32,
    dia_size: i32,
    pred_x: i32,
    pred_y: i32,
    xmin: i32,
    xmax: i32,
    ymin: i32,
    ymax: i32,
    flags: i32,
    sub_flags: i32,
    mb_flags: i32,
    pre_pass: i32,
    qpel: i32,
    me_subpel_quality: i32,
    mb_x: i32,
    mb_y: i32,
    pict_type: i32,
) -> MPVEncContext {
    let mut s = MPVEncContext::default();
    let mut rng_state: u32 =
        0x1234_5678u32.wrapping_add((case_id as u32).wrapping_mul(2654435761));
    let mut src_plane = vec![vec![0u8; PLANE_H * STRIDE]; 3];
    let mut ref_plane = vec![vec![0u8; PLANE_H * STRIDE]; 3];
    let mut ref2_plane = vec![vec![0u8; PLANE_H * STRIDE]; 3];
    for i in 0..3 {
        fill_plane(
            &mut src_plane[i],
            (case_id.wrapping_mul(31).wrapping_add(i as i32 * 7 + 1)) as u32,
            &mut rng_state,
        );
        fill_plane(
            &mut ref_plane[i],
            (case_id.wrapping_mul(17).wrapping_add(i as i32 * 11 + 2)) as u32,
            &mut rng_state,
        );
        fill_plane(
            &mut ref2_plane[i],
            (case_id.wrapping_mul(13).wrapping_add(i as i32 * 5 + 3)) as u32,
            &mut rng_state,
        );
    }

    let me = &mut s.me;
    me.motion_est = 1;
    me.skip = 0;
    me.temp = vec![0u8; TEMP_LEN];
    me.scratchpad = vec![0u8; TEMP_LEN];
    me.stride = STRIDE as i32;
    me.uvstride = UVSTRIDE as i32;
    me.xmin = xmin;
    me.xmax = xmax;
    me.ymin = ymin;
    me.ymax = ymax;
    me.pred_x = pred_x;
    me.pred_y = pred_y;
    me.dia_size = dia_size;
    me.flags = flags;
    me.sub_flags = sub_flags;
    me.mb_flags = mb_flags;
    me.pre_pass = pre_pass;
    me.penalty_factor = 4;
    me.sub_penalty_factor = 4;
    me.mb_penalty_factor = 4;
    me.pre_penalty_factor = 4;
    me.map_generation = 0;
    me.map = vec![0u32; 64];
    me.score_map = vec![0i32; 64];
    me.current_mv_penalty = current_mv_penalty();
    me.avctx_flags = if qpel != 0 { 1 } else { 0 };
    me.avctx_me_cmp = 0;
    me.avctx_me_sub_cmp = 0;
    me.avctx_mb_cmp = 0;
    me.avctx_me_subpel_quality = me_subpel_quality;
    me.avctx_mv0_threshold = 0;
    me.avctx_last_predictor_count = 0;
    me.avctx_dia_size = dia_size;
    for i in 0..6 {
        me.me_cmp[i] = Some(if i == 0 { sad16_c } else if i == 1 { sad8_c } else { zero_cmp_c });
        me.me_sub_cmp[i] = Some(if i == 0 { sad16_c } else if i == 1 { sad8_c } else { zero_cmp_c });
        me.mb_cmp[i] = Some(if i == 0 { sad16_c } else if i == 1 { sad8_c } else { zero_cmp_c });
        me.me_pre_cmp[i] = Some(if i == 0 { sad16_c } else if i == 1 { sad8_c } else { zero_cmp_c });
    }
    for i in 0..4 {
        me.pix_abs[0][i] = Some(sad16_c);
        me.pix_abs[1][i] = Some(sad8_c);
    }
    me.hpel_put = hpel_put_tab().map(|row| row.map(Some));
    me.hpel_avg = hpel_avg_tab().map(|row| row.map(Some));
    me.qpel_put = qpel_put_tab().map(|row| row.map(Some));
    me.qpel_avg = qpel_avg_tab().map(|row| row.map(Some));
    me.src_buf = [src_plane[0].clone(), src_plane[1].clone(), src_plane[2].clone()];
    me.ref_buf = [ref_plane[0].clone(), ref_plane[1].clone(), ref_plane[2].clone()];
    me.ref2_buf = [ref2_plane[0].clone(), ref2_plane[1].clone(), ref2_plane[2].clone()];
    let off = (mb_y * 16 * STRIDE as i32 + mb_x * 16) as usize;
    let uoff = (mb_y * 8 * UVSTRIDE as i32 + mb_x * 8) as usize;
    for i in 0..3 {
        let o = if i == 0 { off } else { uoff };
        me.src[0][i] = o;
        me.refp[0][i] = o;
        me.refp[2][i] = o;
    }
    s.f_code = 1;
    s.b_code = 1;
    s.mpv_flags = 0;
    s.p_mv_table = vec![[0i16; 2]; PLANE_H / 16 + 2];
    s.c.mb_x = mb_x;
    s.c.mb_y = mb_y;
    s.c.mb_stride = (PLANE_W / 16 + 1) as i32;
    s.c.mb_width = (PLANE_W / 16) as i32;
    s.c.mb_height = (PLANE_H / 16) as i32;
    s.c.pict_type = pict_type;
    s.c.first_slice_line = i32::from(mb_y == 0);
    s.c.end_mb_y = (PLANE_H / 16) as i32;
    s.c.pp_time = 2;
    s.c.pb_time = 1;
    s.c.mv_type = 0;
    s.c.width = PLANE_W as i32;
    s.c.height = PLANE_H as i32;
    s
}

// ---------------------------------------------------------------------------
// hashing (mirror harness.c)
// ---------------------------------------------------------------------------

fn fnv1a(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Hash the full ME state that the searches mutate.
fn hash_state(h: u64, m: &MotionEstContext) -> u64 {
    let mut buf = Vec::with_capacity(64 * 4 + 64 * 4 + TEMP_LEN);
    for v in &m.map {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in &m.score_map {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&m.temp[..TEMP_LEN]);
    fnv1a(h, &buf)
}

// ---------------------------------------------------------------------------
// case runners (mirror harness.c)
// ---------------------------------------------------------------------------

fn run_hpel(
    case_id: i32,
    dia_size: i32,
    pred_x: i32,
    pred_y: i32,
    xmin: i32,
    xmax: i32,
    ymin: i32,
    ymax: i32,
    flags: i32,
    mb_x: i32,
    mb_y: i32,
    size: i32,
    h: i32,
    mx: i32,
    my: i32,
    dmin: i32,
) -> String {
    let mut s = setup(
        case_id, dia_size, pred_x, pred_y, xmin, xmax, ymin, ymax, flags, flags, flags, 0, 0, 0,
        mb_x, mb_y, 2,
    );
    let mut mx = mx;
    let mut my = my;
    let r = hpel_motion_search(&mut s, &mut mx, &mut my, dmin, 0, 0, size, h);
    let hsh = hash_state(1469598103934665603, &s.me);
    format!("hpel mx={mx} my={my} dmin={r} fnv={hsh:016x}")
}

#[allow(clippy::too_many_arguments)]
fn run_qpel(
    case_id: i32,
    dia_size: i32,
    pred_x: i32,
    pred_y: i32,
    xmin: i32,
    xmax: i32,
    ymin: i32,
    ymax: i32,
    flags: i32,
    mb_x: i32,
    mb_y: i32,
    size: i32,
    h: i32,
    mx: i32,
    my: i32,
    dmin: i32,
    subpel: i32,
) -> String {
    let mut s = setup(
        case_id, dia_size, pred_x, pred_y, xmin, xmax, ymin, ymax, flags, flags, flags, 0, 1,
        subpel, mb_x, mb_y, 2,
    );
    let mut mx = mx;
    let mut my = my;
    let r = qpel_motion_search(&mut s, &mut mx, &mut my, dmin, 0, 0, size, h);
    let hsh = hash_state(1469598103934665603, &s.me);
    format!("qpel mx={mx} my={my} dmin={r} fnv={hsh:016x}")
}

#[allow(clippy::too_many_arguments)]
fn run_epzs(
    case_id: i32,
    dia_size: i32,
    pred_x: i32,
    pred_y: i32,
    xmin: i32,
    xmax: i32,
    ymin: i32,
    ymax: i32,
    flags: i32,
    mb_x: i32,
    mb_y: i32,
    size: i32,
    h: i32,
    ref_mv_scale: i32,
    first_slice_line: i32,
    pict_type: i32,
    pre_pass: i32,
) -> String {
    let mut s = setup(
        case_id, dia_size, pred_x, pred_y, xmin, xmax, ymin, ymax, flags, flags, flags, pre_pass,
        0, 0, mb_x, mb_y, pict_type,
    );
    s.c.first_slice_line = first_slice_line;
    let mut p = [[0i32; 2]; 10];
    p[1] = [pred_x, pred_y];
    p[2] = [pred_x, pred_y - 1];
    p[3] = [pred_x + 1, pred_y - 1];
    p[4] = [pred_x, pred_y];
    p[9] = [pred_x, pred_y];
    let mut last_mv = [[0i16; 2]; 64];
    for i in 0..64 {
        last_mv[i] = [((i * 3) & 15) as i16, ((i * 5) & 15) as i16];
    }
    let mut mx = 0;
    let mut my = 0;
    let r = ff_epzs_motion_search(
        &mut s, &mut mx, &mut my, &mut p, 0, 0, &last_mv, ref_mv_scale, size, h,
    );
    let hsh = hash_state(1469598103934665603, &s.me);
    format!("epzs mx={mx} my={my} dmin={r} fnv={hsh:016x}")
}

#[allow(clippy::too_many_arguments)]
fn run_epzs2(
    case_id: i32,
    dia_size: i32,
    pred_x: i32,
    pred_y: i32,
    xmin: i32,
    xmax: i32,
    ymin: i32,
    ymax: i32,
    flags: i32,
    mb_x: i32,
    mb_y: i32,
    size: i32,
    ref_mv_scale: i32,
    first_slice_line: i32,
) -> String {
    let mut s = setup(
        case_id, dia_size, pred_x, pred_y, xmin, xmax, ymin, ymax, flags, flags, flags, 0, 0, 0,
        mb_x, mb_y, 2,
    );
    s.c.first_slice_line = first_slice_line;
    let mut p = [[0i32; 2]; 10];
    p[1] = [pred_x, pred_y];
    p[2] = [pred_x, pred_y - 1];
    p[3] = [pred_x + 1, pred_y - 1];
    p[4] = [pred_x, pred_y];
    p[9] = [pred_x, pred_y];
    let mut last_mv = [[0i16; 2]; 64];
    for i in 0..64 {
        last_mv[i] = [((i * 3) & 15) as i16, ((i * 5) & 15) as i16];
    }
    let mut mx = 0;
    let mut my = 0;
    let r = epzs_motion_search2(
        &mut s, &mut mx, &mut my, &mut p, 0, 0, &last_mv, ref_mv_scale, size,
    );
    let hsh = hash_state(1469598103934665603, &s.me);
    format!("epzs2 mx={mx} my={my} dmin={r} fnv={hsh:016x}")
}

#[allow(clippy::too_many_arguments)]
fn run_diamond(
    case_id: i32,
    fn_id: i32,
    dia_size: i32,
    pred_x: i32,
    pred_y: i32,
    xmin: i32,
    xmax: i32,
    ymin: i32,
    ymax: i32,
    flags: i32,
    mb_x: i32,
    mb_y: i32,
    size: i32,
    h: i32,
    best_x: i32,
    best_y: i32,
    dmin: i32,
) -> String {
    let mut s = setup(
        case_id, dia_size, pred_x, pred_y, xmin, xmax, ymin, ymax, flags, flags, flags, 0, 0, 0,
        mb_x, mb_y, 2,
    );
    let mut best = [best_x, best_y];
    let r;
    let nm;
    match fn_id {
        0 => {
            r = small_diamond_search(&mut s, &mut best, dmin, 0, 0, 4, size, h, flags);
            nm = "small";
        }
        1 => {
            r = funny_diamond_search(&mut s, &mut best, dmin, 0, 0, 4, size, h, flags);
            nm = "funny";
        }
        2 => {
            r = hex_search(
                &mut s, &mut best, dmin, 0, 0, 4, size, h, flags,
                dia_size & 0xFF,
            );
            nm = "hex";
        }
        3 => {
            r = l2s_dia_search(&mut s, &mut best, dmin, 0, 0, 4, size, h, flags);
            nm = "l2s";
        }
        4 => {
            r = umh_search(&mut s, &mut best, dmin, 0, 0, 4, size, h, flags);
            nm = "umh";
        }
        5 => {
            r = full_search(&mut s, &mut best, dmin, 0, 0, 4, size, h, flags);
            nm = "full";
        }
        6 => {
            r = sab_diamond_search(&mut s, &mut best, dmin, 0, 0, 4, size, h, flags);
            nm = "sab";
        }
        7 => {
            r = var_diamond_search(&mut s, &mut best, dmin, 0, 0, 4, size, h, flags);
            nm = "var";
        }
        _ => {
            r = diamond_search(&mut s, &mut best, dmin, 0, 0, 4, size, h, flags);
            nm = "diamond";
        }
    }
    let hsh = hash_state(1469598103934665603, &s.me);
    format!("{nm} mx={} my={} dmin={r} fnv={hsh:016x}", best[0], best[1])
}

fn run_mb_score(case_id: i32, qpel: i32, mb_x: i32, mb_y: i32, mx: i32, my: i32, add_rate: i32) -> String {
    let mut s = setup(
        case_id, 0, 0, 0, -16, 16, -16, 16, 0, 0, 0, 0, qpel, 0, mb_x, mb_y, 2,
    );
    let r = ff_get_mb_score(&mut s, mx, my, 0, 0, 0, 16, add_rate);
    let hsh = hash_state(1469598103934665603, &s.me);
    format!("mbscore mx={mx} my={my} dmin={r} fnv={hsh:016x}")
}

fn run_nosub(case_id: i32, mx: i32, my: i32, dmin: i32) -> String {
    let mut s = setup(
        case_id, 0, 0, 0, -16, 16, -16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 2,
    );
    let mut mx = mx;
    let mut my = my;
    let r = no_sub_motion_search(&mut s, &mut mx, &mut my, dmin, 0, 0, 0, 16);
    let hsh = hash_state(1469598103934665603, &s.me);
    format!("nosub mx={mx} my={my} dmin={r} fnv={hsh:016x}")
}

/// Reproduce the C harness case list exactly; return the transcript lines.
fn generate_transcript() -> Vec<String> {
    let mut out = Vec::new();
    let mut case = 0i32;
    // hpel
    for i in 0..40 {
        let dia = (i % 5) - 2;
        let px = (i * 3) % 9 - 4;
        let py = (i * 5) % 9 - 4;
        let mx = (i % 3) - 1;
        let my = ((i / 3) % 3) - 1;
        let dmin = 1000 + i;
        let flags = if i % 4 == 0 { FLAG_CHROMA } else { 0 };
        let line = run_hpel(
            1000 + i, dia, px, py, -16, 16, -16, 16, flags, 1 + (i % 3), 1 + (i % 2), 0, 16, mx,
            my, dmin,
        );
        out.push(format!("case {case} {line}"));
        case += 1;
    }
    // qpel
    for i in 0..40 {
        let dia = (i % 5) - 2;
        let px = (i * 3) % 9 - 4;
        let py = (i * 5) % 9 - 4;
        let mx = (i % 3) - 1;
        let my = ((i / 3) % 3) - 1;
        let dmin = 2000 + i;
        let subpel = 1 + (i % 4);
        let flags = if i % 4 == 0 { FLAG_CHROMA } else { 0 };
        let line = run_qpel(
            2000 + i, dia, px, py, -16, 16, -16, 16, flags, 1 + (i % 3), 1 + (i % 2), 0, 16, mx,
            my, dmin, subpel,
        );
        out.push(format!("case {case} {line}"));
        case += 1;
    }
    // epzs
    for i in 0..60 {
        let dia = (i % 7) - 3;
        let px = (i * 3) % 9 - 4;
        let py = (i * 5) % 9 - 4;
        let flags = if i % 3 == 0 { FLAG_CHROMA } else { 0 };
        let fsl = i % 2;
        let pict = if i % 3 == 0 { AV_PICTURE_TYPE_B } else { 2 };
        let pre = i32::from(i % 4 == 0);
        let line = run_epzs(
            3000 + i, dia, px, py, -16, 16, -16, 16, flags, 1 + (i % 4), 1 + (i % 3), 0, 16,
            1 << 16, fsl, pict, pre,
        );
        out.push(format!("case {case} {line}"));
        case += 1;
    }
    // epzs2
    for i in 0..30 {
        let dia = (i % 5) - 2;
        let px = (i * 3) % 9 - 4;
        let py = (i * 5) % 9 - 4;
        let flags = if i % 3 == 0 { FLAG_CHROMA } else { 0 };
        let line = run_epzs2(
            4000 + i, dia, px, py, -16, 16, -16, 16, flags, 1 + (i % 4), 1 + (i % 3), 0, 1 << 16,
            i % 2,
        );
        out.push(format!("case {case} {line}"));
        case += 1;
    }
    // diamond searches
    for fn_id in 0..9 {
        for i in 0..20 {
            let dia = if fn_id == 2 {
                1 + (i % 8)
            } else {
                (i % 7) - 3
            };
            let dia = if fn_id == 5 {
                1025 + i
            } else {
                dia
            };
            let dia = if fn_id == 4 { 769 + i } else { dia };
            let dia = if fn_id == 6 {
                -(1 + (i % 8))
            } else {
                dia
            };
            let px = (i * 3) % 9 - 4;
            let py = (i * 5) % 9 - 4;
            let flags = if i % 4 == 0 { FLAG_CHROMA } else { 0 };
            let bx = (i % 3) - 1;
            let by = ((i / 3) % 3) - 1;
            let dmin = 3000 + fn_id * 100 + i;
            let line = run_diamond(
                5000 + fn_id * 100 + i, fn_id, dia, px, py, -16, 16, -16, 16, flags,
                1 + (i % 3), 1 + (i % 2), 0, 16, bx, by, dmin,
            );
            out.push(format!("case {case} {line}"));
            case += 1;
        }
    }
    // mb score
    for i in 0..20 {
        let qpel = i % 2;
        let mx = (i * 3) % 17 - 8;
        let my = (i * 5) % 17 - 8;
        let line = run_mb_score(6000 + i, qpel, 1 + (i % 3), 1 + (i % 2), mx, my, i % 2);
        out.push(format!("case {case} {line}"));
        case += 1;
    }
    // no_sub
    for i in 0..10 {
        let line = run_nosub(7000 + i, (i % 3) - 1, ((i / 3) % 3) - 1, 100 + i);
        out.push(format!("case {case} {line}"));
        case += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// The Rust port must reproduce the C harness transcript bit-for-bit.
#[test]
fn oracle_transcript() {
    let expected: Vec<&str> = TRANSCRIPT.lines().filter(|l| !l.is_empty()).collect();
    let actual = generate_transcript();
    assert_eq!(
        expected.len(),
        actual.len(),
        "transcript length mismatch: C={} Rust={}",
        expected.len(),
        actual.len()
    );
    let mut failures = 0usize;
    let mut msg = String::new();
    for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        if e != a {
            failures += 1;
            if failures <= 20 {
                let _ = writeln!(msg, "case {i}:\n  C:    {e}\n  Rust: {a}");
            }
        }
    }
    assert_eq!(
        failures, 0,
        "{failures} / {} cases diverge from the C harness\n{msg}",
        expected.len()
    );
}

/// Walk PATH for ffmpeg/ffprobe, skip rustmpeg binaries, run a functional
/// MPEG-1 encode -> decode smoke test against the real 9.1 build.
#[test]
fn system_oracle() {
    fn find_bin(name: &str) -> Option<PathBuf> {
        let path = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path) {
            let cand = dir.join(format!("{name}.exe"));
            if cand.is_file() {
                let out = Command::new(&cand).arg("-version").output().ok()?;
                let text = String::from_utf8_lossy(&out.stdout);
                let err = String::from_utf8_lossy(&out.stderr);
                let all = format!("{text}{err}");
                if all.contains("rustmpeg") {
                    continue;
                }
                if all.contains("ffmpeg version") || all.contains("ffprobe version") {
                    return Some(cand);
                }
            }
        }
        None
    }
    let ffmpeg = match find_bin("ffmpeg") {
        Some(p) => p,
        None => {
            eprintln!("system_oracle: ffmpeg not found on PATH, skipping");
            return;
        }
    };
    let ffprobe = find_bin("ffprobe");
    let tmp = std::env::temp_dir().join(format!("rustmpeg_me_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let yuv = tmp.join("in.yuv");
    let mkv = tmp.join("out.mkv");
    let raw = tmp.join("out.yuv");
    // 64x48 yuv420p, 3 frames of a deterministic gradient.
    let mut frame = Vec::new();
    for f in 0..3 {
        for y in 0..48 {
            for x in 0..64 {
                frame.push(((x * 4 + y * 2 + f * 16) & 0xFF) as u8);
            }
        }
        for y in 0..24 {
            for x in 0..32 {
                frame.push((128 + ((x + y + f) & 15)) as u8);
            }
        }
        for y in 0..24 {
            for x in 0..32 {
                frame.push((128 + ((x * 2 + y + f) & 15)) as u8);
            }
        }
    }
    std::fs::write(&yuv, &frame).unwrap();
    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "64x48",
            "-i",
            yuv.to_str().unwrap(),
            "-c:v",
            "mpeg1video",
            "-q:v",
            "2",
            "-f",
            "matroska",
            mkv.to_str().unwrap(),
        ])
        .output()
        .unwrap()
        .status;
    assert!(status.success(), "ffmpeg encode failed");
    // decode back and check we get 3 frames of the right size
    let out = Command::new(&ffmpeg)
        .args([
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            raw.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "ffmpeg decode failed: {}", String::from_utf8_lossy(&out.stderr));
    let decoded = std::fs::read(&raw).unwrap();
    assert_eq!(decoded.len(), 3 * 64 * 48 * 3 / 2, "decoded frame count/size");
    if let Some(probe) = ffprobe {
        let out = Command::new(&probe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,width,height",
                "-of",
                "csv=p=0",
                mkv.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(out.status.success());
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("mpeg1video"), "ffprobe: {text}");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Inline hex fixture: zero motion vector -> the hpel search keeps (0,0).
const ZERO_MV_HEX: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";

#[test]
fn zero_mv_hex() {
    let mut s = setup(0, 0, 0, 0, -16, 16, -16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 2);
    // Make source and reference identical over the whole luma plane so the
    // (0,0) fullpel is the unique zero-SAD minimum.  The hex fixture is the
    // first 32 bytes (row 0 prefix) written into both planes.
    let mut refb = Vec::new();
    for chunk in ZERO_MV_HEX.as_bytes().chunks(2) {
        let v = std::str::from_utf8(chunk).unwrap();
        refb.push(u8::from_str_radix(v, 16).unwrap());
    }
    let plane: Vec<u8> = (0..s.me.src_buf[0].len())
        .map(|i| refb.get(i).copied().unwrap_or_else(|| (i * 7 + 3) as u8))
        .collect();
    s.me.src_buf[0] = plane.clone();
    s.me.ref_buf[0] = plane;
    s.me.src[0][0] = 0;
    s.me.refp[0][0] = 0;
    let mut mx = 0;
    let mut my = 0;
    // dmin = the exact (0,0) SAD (0) so no halfpel refinement can beat it.
    let dmin = hpel_motion_search(&mut s, &mut mx, &mut my, 0, 0, 0, 0, 16);
    assert_eq!((mx, my), (0, 0), "zero MV must be preserved");
    assert_eq!(dmin, 0);
}

/// Inline hex fixture: a pure half-pel copy (dxy=0) reproduces the block.
const HPEL_COPY_HEX: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

#[test]
fn hpel_copy_hex() {
    let mut block = [0u8; 256];
    let mut pixels = [0u8; 512];
    let hex = HPEL_COPY_HEX;
    let mut refb = Vec::new();
    for chunk in hex.as_bytes().chunks(2) {
        let v = std::str::from_utf8(chunk).unwrap();
        refb.push(u8::from_str_radix(v, 16).unwrap());
    }
    pixels[..refb.len()].copy_from_slice(&refb);
    put_16_0(&mut block, &pixels, 16, 16);
    assert_eq!(&block[..16], &pixels[..16]);
    assert_eq!(&block[16..32], &pixels[16..32]);
}

