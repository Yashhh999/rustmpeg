//! Oracle test for `libavcodec/motion_est.c` + `libavcodec/motion_est_template.c`
//! (FFmpeg release/9.1), ported to `rustmpeg_codecs_video::motion_est`.
//!
//! # Oracles
//!
//! The motion-estimation internals are not reachable from the `ffmpeg` /
//! `ffprobe` CLI.  The bit-exact differential oracle is therefore a
//! gcc-compiled C harness that `#include`s the **verbatim** release/9.1
//! `libavcodec/motion_est.c` (which itself `#include`s
//! `motion_est_template.c`) against the real release/9.1 headers, with only
//! the leaf functions (`av_log`, `ff_set_cmp`) and the pixel callbacks
//! replaced.  The callbacks are deterministic pure functions with baked-in
//! op-ids, so comparing the whole destination buffer / MV tables / map
//! isolates the motion-estimation logic from the DSP.
//!
//! The 828-case transcript is embedded as [`TRANSCRIPT`]
//! (`oracle_video_motion_est/transcript.txt`).  Regenerating:
//!
//! ```text
//! curl -o motion_est.c https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/motion_est.c
//! curl -o motion_est_template.c https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/motion_est_template.c
//! # + the real headers, config.h stub, me_cmp_stub.h (verbatim ff_set_cmp),
//! #   pel_ops.h (deterministic callbacks), harness.c
//! gcc -O2 -fwrapv -DHAVE_AV_CONFIG_H -DCONFIG_GPL=1 -DCONFIG_SNOW_DECODER=1
//!     -DCONFIG_SNOW_ENCODER=1 -DCONFIG_MPEGVIDEOENCDSP=1 -DCONFIG_ME_CMP=1
//!     -I ffsrc -I ffsrc/libavcodec -I ffsrc/libavutil
//!     -o harness.exe harness.c ffsrc/libavcodec/mathtables.c ffsrc/libavutil/log2_tab.c
//! ./harness.exe > transcript.txt
//! ```
//!
//! # Real ffmpeg / ffprobe
//!
//! [`system_oracle`] walks `PATH` for `ffmpeg` / `ffprobe`, skips any
//! binary whose `-version` mentions `rustmpeg` (the workspace CLI can
//! shadow the system one), and uses the real 9.1 build for a functional
//! MPEG-4 encode/decode smoke test.  The CLI cannot reach the internal ME
//! functions, so the bit-exact oracle is the C harness above.
//!
//! # Inline hex fixtures
//!
//! [`sad_hex`] / [`epzs_hex`] embed small reference / destination buffers
//! as hex and check hand-computable cases of [`sad_hpel_motion_search`] /
//! [`ff_epzs_motion_search`].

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
    clippy::borrow_as_ptr,
    clippy::let_and_return,
    clippy::unnecessary_cast,
    clippy::needless_late_init,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_bool,
    clippy::manual_div_ceil,
    clippy::many_single_char_names,
    clippy::items_after_statements,
    clippy::missing_errors_doc
)]

use std::cell::RefCell;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;

use rustmpeg_codecs_video::motion_est::*;
use rustmpeg_codecs_video::mpegvideo::{MSMP4_UNUSED, MV_TYPE_16X16, MV_TYPE_8X8};
use rustmpeg_codecs_video::mpegvideo_dec::{FMT_H261, FMT_H263, FMT_MPEG1};
use rustmpeg_codecs_video::mpegvideo_enc::{
    Avctx, MECmpContext, MeCmpFunc, MPVEncContext, MPVPicture, MPVWorkPicture, MotionEstContext,
    OffTable,
};
use rustmpeg_util::AVFrame;

/// The 828-case digest transcript produced by the gcc C harness.
const TRANSCRIPT: &str = include_str!("oracle_video_motion_est/transcript.txt");

// ---------------------------------------------------------------------------
// Deterministic pixel callbacks (mirror c-harness/pel_ops.h exactly)
// ---------------------------------------------------------------------------

/// `det_cmp_impl`: sum over a 16-wide, h-tall block of |(a^opid)-(b^opid)|.
fn det_cmp_impl(opid: i32, a: &[u8], b: &[u8], stride: isize, h: i32) -> i32 {
    let mut sum = 0i32;
    for y in 0..h {
        let ra = y as isize * stride;
        for x in 0..16 {
            let va = a[(ra + x) as usize] ^ (opid as u8);
            let vb = b[(ra + x) as usize] ^ (opid as u8);
            sum += (va as i32 - vb as i32).abs();
        }
    }
    sum
}

macro_rules! def_cmp {
    ($name:ident, $opid:expr) => {
        fn $name(_s: Option<&mut MPVEncContext>, a: &[u8], b: &[u8], st: isize, h: i32) -> i32 {
            det_cmp_impl($opid, a, b, st, h)
        }
    };
}

// me_cmp arrays: opid = base + size (mirrors pel_ops.h)
def_cmp!(cmp_sad_0, 1); def_cmp!(cmp_sad_1, 2); def_cmp!(cmp_sad_2, 3);
def_cmp!(cmp_sad_3, 4); def_cmp!(cmp_sad_4, 5); def_cmp!(cmp_sad_5, 6);
def_cmp!(cmp_sse_0, 11); def_cmp!(cmp_sse_1, 12); def_cmp!(cmp_sse_2, 13);
def_cmp!(cmp_sse_3, 14); def_cmp!(cmp_sse_4, 15); def_cmp!(cmp_sse_5, 16);
def_cmp!(cmp_satd_0, 21); def_cmp!(cmp_satd_1, 22); def_cmp!(cmp_satd_2, 23);
def_cmp!(cmp_satd_3, 24); def_cmp!(cmp_satd_4, 25); def_cmp!(cmp_satd_5, 26);
def_cmp!(cmp_dct_0, 31); def_cmp!(cmp_dct_1, 32); def_cmp!(cmp_dct_2, 33);
def_cmp!(cmp_dct_3, 34); def_cmp!(cmp_dct_4, 35); def_cmp!(cmp_dct_5, 36);
def_cmp!(cmp_psnr_0, 41); def_cmp!(cmp_psnr_1, 42); def_cmp!(cmp_psnr_2, 43);
def_cmp!(cmp_psnr_3, 44); def_cmp!(cmp_psnr_4, 45); def_cmp!(cmp_psnr_5, 46);
def_cmp!(cmp_bit_0, 51); def_cmp!(cmp_bit_1, 52); def_cmp!(cmp_bit_2, 53);
def_cmp!(cmp_bit_3, 54); def_cmp!(cmp_bit_4, 55); def_cmp!(cmp_bit_5, 56);
def_cmp!(cmp_rd_0, 61); def_cmp!(cmp_rd_1, 62); def_cmp!(cmp_rd_2, 63);
def_cmp!(cmp_rd_3, 64); def_cmp!(cmp_rd_4, 65); def_cmp!(cmp_rd_5, 66);
def_cmp!(cmp_vsad_0, 71); def_cmp!(cmp_vsad_1, 72); def_cmp!(cmp_vsad_2, 73);
def_cmp!(cmp_vsad_3, 74); def_cmp!(cmp_vsad_4, 75); def_cmp!(cmp_vsad_5, 76);
def_cmp!(cmp_vsse_0, 81); def_cmp!(cmp_vsse_1, 82); def_cmp!(cmp_vsse_2, 83);
def_cmp!(cmp_vsse_3, 84); def_cmp!(cmp_vsse_4, 85); def_cmp!(cmp_vsse_5, 86);
def_cmp!(cmp_nsse_0, 91); def_cmp!(cmp_nsse_1, 92); def_cmp!(cmp_nsse_2, 93);
def_cmp!(cmp_nsse_3, 94); def_cmp!(cmp_nsse_4, 95); def_cmp!(cmp_nsse_5, 96);
def_cmp!(cmp_w53_0, 101); def_cmp!(cmp_w53_1, 102); def_cmp!(cmp_w53_2, 103);
def_cmp!(cmp_w53_3, 104); def_cmp!(cmp_w53_4, 105); def_cmp!(cmp_w53_5, 106);
def_cmp!(cmp_w97_0, 111); def_cmp!(cmp_w97_1, 112); def_cmp!(cmp_w97_2, 113);
def_cmp!(cmp_w97_3, 114); def_cmp!(cmp_w97_4, 115); def_cmp!(cmp_w97_5, 116);
def_cmp!(cmp_dctmax_0, 121); def_cmp!(cmp_dctmax_1, 122); def_cmp!(cmp_dctmax_2, 123);
def_cmp!(cmp_dctmax_3, 124); def_cmp!(cmp_dctmax_4, 125); def_cmp!(cmp_dctmax_5, 126);
def_cmp!(cmp_dct264_0, 131); def_cmp!(cmp_dct264_1, 132); def_cmp!(cmp_dct264_2, 133);
def_cmp!(cmp_dct264_3, 134); def_cmp!(cmp_dct264_4, 135); def_cmp!(cmp_dct264_5, 136);
def_cmp!(cmp_msad_0, 141); def_cmp!(cmp_msad_1, 142); def_cmp!(cmp_msad_2, 143);
def_cmp!(cmp_msad_3, 144); def_cmp!(cmp_msad_4, 145); def_cmp!(cmp_msad_5, 146);
def_cmp!(cmp_pa00, 151); def_cmp!(cmp_pa01, 152); def_cmp!(cmp_pa02, 153); def_cmp!(cmp_pa03, 154);
def_cmp!(cmp_pa10, 161); def_cmp!(cmp_pa11, 162); def_cmp!(cmp_pa12, 163); def_cmp!(cmp_pa13, 164);

/// `det_put_impl` / `det_avg_impl` (mirror pel_ops.h).  The extra half-pel
/// row/column is folded into `dst[0]`.
fn det_put_impl(opid: i32, dst: &mut [u8], src: &[u8], stride: isize, h: i32, w: i32) {
    for y in 0..h {
        for x in 0..w {
            let o = y as isize * stride + x as isize;
            dst[o as usize] = src[o as usize] ^ (opid as u8);
        }
    }
    let mut extra = 0u8;
    for y in 0..h {
        extra ^= src[(y as isize * stride + w as isize) as usize];
    }
    for x in 0..w {
        extra ^= src[(h as isize * stride + x as isize) as usize];
    }
    dst[0] ^= extra;
}

fn det_avg_impl(opid: i32, dst: &mut [u8], src: &[u8], stride: isize, h: i32, w: i32) {
    for y in 0..h {
        for x in 0..w {
            let o = y as isize * stride + x as isize;
            let v = src[o as usize] ^ (opid as u8);
            dst[o as usize] = ((u32::from(dst[o as usize]) + u32::from(v) + 1) >> 1) as u8;
        }
    }
    let mut extra = 0u8;
    for y in 0..h {
        extra ^= src[(y as isize * stride + w as isize) as usize];
    }
    for x in 0..w {
        extra ^= src[(h as isize * stride + x as isize) as usize];
    }
    dst[0] ^= extra;
}

macro_rules! def_hput {
    ($name:ident, $size:expr, $dxy:expr) => {
        fn $name(d: &mut [u8], s: &[u8], st: isize, h: i32) {
            det_put_impl(200 + ($size) * 4 + ($dxy), d, s, st, h, if $size == 0 { 16 } else { 8 });
        }
    };
}
macro_rules! def_havg {
    ($name:ident, $size:expr, $dxy:expr) => {
        fn $name(d: &mut [u8], s: &[u8], st: isize, h: i32) {
            det_avg_impl(240 + ($size) * 4 + ($dxy), d, s, st, h, if $size == 0 { 16 } else { 8 });
        }
    };
}
def_hput!(hput00, 0, 0); def_hput!(hput01, 0, 1); def_hput!(hput02, 0, 2); def_hput!(hput03, 0, 3);
def_hput!(hput10, 1, 0); def_hput!(hput11, 1, 1); def_hput!(hput12, 1, 2); def_hput!(hput13, 1, 3);
def_hput!(hput20, 2, 0); def_hput!(hput21, 2, 1); def_hput!(hput22, 2, 2); def_hput!(hput23, 2, 3);
def_hput!(hput30, 3, 0); def_hput!(hput31, 3, 1); def_hput!(hput32, 3, 2); def_hput!(hput33, 3, 3);
def_havg!(havg00, 0, 0); def_havg!(havg01, 0, 1); def_havg!(havg02, 0, 2); def_havg!(havg03, 0, 3);
def_havg!(havg10, 1, 0); def_havg!(havg11, 1, 1); def_havg!(havg12, 1, 2); def_havg!(havg13, 1, 3);
def_havg!(havg20, 2, 0); def_havg!(havg21, 2, 1); def_havg!(havg22, 2, 2); def_havg!(havg23, 2, 3);
def_havg!(havg30, 3, 0); def_havg!(havg31, 3, 1); def_havg!(havg32, 3, 2); def_havg!(havg33, 3, 3);

macro_rules! def_qput {
    ($name:ident, $size:expr, $dxy:expr) => {
        fn $name(d: &mut [u8], s: &[u8], st: isize) {
            det_put_impl(300 + ($size) * 16 + ($dxy), d, s, st, if $size == 0 { 16 } else { 8 }, if $size == 0 { 16 } else { 8 });
        }
    };
}
macro_rules! def_qavg {
    ($name:ident, $size:expr, $dxy:expr) => {
        fn $name(d: &mut [u8], s: &[u8], st: isize) {
            det_avg_impl(340 + ($size) * 16 + ($dxy), d, s, st, if $size == 0 { 16 } else { 8 }, if $size == 0 { 16 } else { 8 });
        }
    };
}
def_qput!(qput00, 0, 0); def_qput!(qput01, 0, 1); def_qput!(qput02, 0, 2); def_qput!(qput03, 0, 3);
def_qput!(qput04, 0, 4); def_qput!(qput05, 0, 5); def_qput!(qput06, 0, 6); def_qput!(qput07, 0, 7);
def_qput!(qput08, 0, 8); def_qput!(qput09, 0, 9); def_qput!(qput010, 0, 10); def_qput!(qput011, 0, 11);
def_qput!(qput012, 0, 12); def_qput!(qput013, 0, 13); def_qput!(qput014, 0, 14); def_qput!(qput015, 0, 15);
def_qput!(qput10, 1, 0); def_qput!(qput11, 1, 1); def_qput!(qput12, 1, 2); def_qput!(qput13, 1, 3);
def_qput!(qput14, 1, 4); def_qput!(qput15, 1, 5); def_qput!(qput16, 1, 6); def_qput!(qput17, 1, 7);
def_qput!(qput18, 1, 8); def_qput!(qput19, 1, 9); def_qput!(qput110, 1, 10); def_qput!(qput111, 1, 11);
def_qput!(qput112, 1, 12); def_qput!(qput113, 1, 13); def_qput!(qput114, 1, 14); def_qput!(qput115, 1, 15);
def_qavg!(qavg00, 0, 0); def_qavg!(qavg01, 0, 1); def_qavg!(qavg02, 0, 2); def_qavg!(qavg03, 0, 3);
def_qavg!(qavg04, 0, 4); def_qavg!(qavg05, 0, 5); def_qavg!(qavg06, 0, 6); def_qavg!(qavg07, 0, 7);
def_qavg!(qavg08, 0, 8); def_qavg!(qavg09, 0, 9); def_qavg!(qavg010, 0, 10); def_qavg!(qavg011, 0, 11);
def_qavg!(qavg012, 0, 12); def_qavg!(qavg013, 0, 13); def_qavg!(qavg014, 0, 14); def_qavg!(qavg015, 0, 15);
def_qavg!(qavg10, 1, 0); def_qavg!(qavg11, 1, 1); def_qavg!(qavg12, 1, 2); def_qavg!(qavg13, 1, 3);
def_qavg!(qavg14, 1, 4); def_qavg!(qavg15, 1, 5); def_qavg!(qavg16, 1, 6); def_qavg!(qavg17, 1, 7);
def_qavg!(qavg18, 1, 8); def_qavg!(qavg19, 1, 9); def_qavg!(qavg110, 1, 10); def_qavg!(qavg111, 1, 11);
def_qavg!(qavg112, 1, 12); def_qavg!(qavg113, 1, 13); def_qavg!(qavg114, 1, 14); def_qavg!(qavg115, 1, 15);

const SAD_F: [MeCmpFunc; 6] = [cmp_sad_0, cmp_sad_1, cmp_sad_2, cmp_sad_3, cmp_sad_4, cmp_sad_5];
const SSE_F: [MeCmpFunc; 6] = [cmp_sse_0, cmp_sse_1, cmp_sse_2, cmp_sse_3, cmp_sse_4, cmp_sse_5];
const SATD_F: [MeCmpFunc; 6] = [cmp_satd_0, cmp_satd_1, cmp_satd_2, cmp_satd_3, cmp_satd_4, cmp_satd_5];
const DCT_F: [MeCmpFunc; 6] = [cmp_dct_0, cmp_dct_1, cmp_dct_2, cmp_dct_3, cmp_dct_4, cmp_dct_5];
const PSNR_F: [MeCmpFunc; 6] = [cmp_psnr_0, cmp_psnr_1, cmp_psnr_2, cmp_psnr_3, cmp_psnr_4, cmp_psnr_5];
const BIT_F: [MeCmpFunc; 6] = [cmp_bit_0, cmp_bit_1, cmp_bit_2, cmp_bit_3, cmp_bit_4, cmp_bit_5];
const RD_F: [MeCmpFunc; 6] = [cmp_rd_0, cmp_rd_1, cmp_rd_2, cmp_rd_3, cmp_rd_4, cmp_rd_5];
const VSAD_F: [MeCmpFunc; 6] = [cmp_vsad_0, cmp_vsad_1, cmp_vsad_2, cmp_vsad_3, cmp_vsad_4, cmp_vsad_5];
const VSSE_F: [MeCmpFunc; 6] = [cmp_vsse_0, cmp_vsse_1, cmp_vsse_2, cmp_vsse_3, cmp_vsse_4, cmp_vsse_5];
const NSSE_F: [MeCmpFunc; 6] = [cmp_nsse_0, cmp_nsse_1, cmp_nsse_2, cmp_nsse_3, cmp_nsse_4, cmp_nsse_5];
const W53_F: [MeCmpFunc; 6] = [cmp_w53_0, cmp_w53_1, cmp_w53_2, cmp_w53_3, cmp_w53_4, cmp_w53_5];
const W97_F: [MeCmpFunc; 6] = [cmp_w97_0, cmp_w97_1, cmp_w97_2, cmp_w97_3, cmp_w97_4, cmp_w97_5];
const DCTMAX_F: [MeCmpFunc; 6] = [cmp_dctmax_0, cmp_dctmax_1, cmp_dctmax_2, cmp_dctmax_3, cmp_dctmax_4, cmp_dctmax_5];
const DCT264_F: [MeCmpFunc; 6] = [cmp_dct264_0, cmp_dct264_1, cmp_dct264_2, cmp_dct264_3, cmp_dct264_4, cmp_dct264_5];
const MSAD_F: [MeCmpFunc; 6] = [cmp_msad_0, cmp_msad_1, cmp_msad_2, cmp_msad_3, cmp_msad_4, cmp_msad_5];
const PA_F: [[MeCmpFunc; 4]; 2] = [
    [cmp_pa00, cmp_pa01, cmp_pa02, cmp_pa03],
    [cmp_pa10, cmp_pa11, cmp_pa12, cmp_pa13],
];

const HPUT: [[fn(&mut [u8], &[u8], isize, i32); 4]; 4] = [
    [hput00, hput01, hput02, hput03],
    [hput10, hput11, hput12, hput13],
    [hput20, hput21, hput22, hput23],
    [hput30, hput31, hput32, hput33],
];
const HAVG: [[fn(&mut [u8], &[u8], isize, i32); 4]; 4] = [
    [havg00, havg01, havg02, havg03],
    [havg10, havg11, havg12, havg13],
    [havg20, havg21, havg22, havg23],
    [havg30, havg31, havg32, havg33],
];
const QPUT: [[fn(&mut [u8], &[u8], isize); 16]; 2] = [
    [qput00, qput01, qput02, qput03, qput04, qput05, qput06, qput07, qput08, qput09, qput010, qput011, qput012, qput013, qput014, qput015],
    [qput10, qput11, qput12, qput13, qput14, qput15, qput16, qput17, qput18, qput19, qput110, qput111, qput112, qput113, qput114, qput115],
];
const QAVG: [[fn(&mut [u8], &[u8], isize); 16]; 2] = [
    [qavg00, qavg01, qavg02, qavg03, qavg04, qavg05, qavg06, qavg07, qavg08, qavg09, qavg010, qavg011, qavg012, qavg013, qavg014, qavg015],
    [qavg10, qavg11, qavg12, qavg13, qavg14, qavg15, qavg16, qavg17, qavg18, qavg19, qavg110, qavg111, qavg112, qavg113, qavg114, qavg115],
];

/// `pix_sum_c` (libavcodec/mpegvideoencdsp.c) — sum of a 16x16 block.
fn pix_sum_c(pix: &[u8], line_size: isize) -> i32 {
    let mut s = 0i32;
    let mut off = 0isize;
    for _ in 0..16 {
        for j in (0..16).step_by(8) {
            let p = (off + j) as usize;
            for k in 0..8 {
                s += pix[p + k] as i32;
            }
        }
        off += line_size;
    }
    s
}

/// `pix_norm1_c` (libavcodec/mpegvideoencdsp.c) — sum of squared bytes.
fn pix_norm1_c(pix: &[u8], line_size: isize) -> i32 {
    let mut s = 0u32;
    let mut off = 0isize;
    for _ in 0..16 {
        for j in (0..16).step_by(8) {
            let p = (off + j) as usize;
            for k in 0..8 {
                let v = pix[p + k] as i32;
                s += (v * v) as u32;
            }
        }
        off += line_size;
    }
    s as i32
}

// ---------------------------------------------------------------------------
// Plane layout / hashing (mirrors c-harness/harness.c)
// ---------------------------------------------------------------------------

const PAD: usize = 32;
const SENTINEL: u8 = 0xA5;
const PIC_W: usize = 64;
const PIC_H: usize = 64;
const MBW: i32 = (PIC_W as i32 + 15) / 16;
const MBH: i32 = (PIC_H as i32 + 15) / 16;
const MB_STRIDE: i32 = MBW + 1;
const B8_STRIDE: i32 = 2 * MBW + 1;
const MV_LEN: usize = ((2 * MBW + 1) * (2 * MBH + 1)) as usize;
const LS: isize = PIC_W as isize + 2 * PAD as isize;
const UVLS: isize = (PIC_W / 2) as isize + 2 * PAD as isize;
const TEMP_SIZE: usize = 32 * LS as usize + 32 * UVLS as usize + 256;
const SCRATCH_SIZE: usize = 32 * LS as usize + 32 * UVLS as usize + 256;

#[derive(Clone)]
struct Plane {
    ls: isize,
    buf: Vec<u8>,
    org: usize,
}

impl Plane {
    /// Full padded plane (picture origin at `org`).
    fn new(w: usize, h: usize, fill: u8, seed: u8) -> Self {
        let ls = w as isize + 2 * PAD as isize;
        let n = (h + 2 * PAD) * ls as usize;
        let mut buf = vec![fill; n];
        let org = PAD * ls as usize + PAD;
        for y in 0..h {
            for x in 0..w {
                buf[org + y * ls as usize + x] = (x * 7 + y * 13 + seed as usize) as u8;
            }
        }
        Self { ls, buf, org }
    }
    /// Origin-onwards view (picture origin at offset 0).
    fn origin(w: usize, h: usize, fill: u8, seed: u8) -> Self {
        let full = Self::new(w, h, fill, seed);
        let org = full.org;
        Self { ls: full.ls, buf: full.buf[org..].to_vec(), org: 0 }
    }
}

fn fnv1a(p: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in p {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

/// FNV-1a over a `[[i16; 2]]` MV table (little-endian bytes).
fn fnv_mv(t: &[[i16; 2]]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for e in t {
        for v in e {
            h ^= u64::from(*v as u16);
            h = h.wrapping_mul(1_099_511_628_211);
            h ^= u64::from((*v as u16) >> 8);
            h = h.wrapping_mul(1_099_511_628_211);
        }
    }
    h
}

fn fnv_u16(t: &[u16]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &v in t {
        h ^= u64::from(v);
        h = h.wrapping_mul(1_099_511_628_211);
        h ^= u64::from(v >> 8);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn fnv_u32(t: &[u32]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &v in t {
        for b in 0..4 {
            h ^= u64::from((v >> (8 * b)) as u8);
            h = h.wrapping_mul(1_099_511_628_211);
        }
    }
    h
}

// ---------------------------------------------------------------------------
// Config + harness (mirrors c-harness Cfg / setup_me)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Cfg {
    codec_id: i32,
    out_format: i32,
    quarter_sample: i32,
    flags: i32,
    me_cmp: i32,
    me_sub_cmp: i32,
    mb_cmp: i32,
    me_pre_cmp: i32,
    dia_size: i32,
    pre_dia_size: i32,
    me_range: i32,
    me_subpel_quality: i32,
    mv0_threshold: i32,
    last_predictor_count: i32,
    bidir_refine: i32,
    mb_decision: i32,
    strict_std_compliance: i32,
    mpv_flags: i32,
    intra_penalty: i32,
    f_code: i32,
    b_code: i32,
    pict_type: i32,
    pp_time: i32,
    pb_time: i32,
    first_slice_line: i32,
    mb_x: i32,
    mb_y: i32,
    unrestricted_mv: i32,
    motion_est: i32,
    no_rounding: i32,
    qscale: i32,
    msmpeg4_version: i32,
    lambda: i32,
    lambda2: i32,
    mv_type: i32,
    end_mb_y: i32,
    mv_penalty_pattern: i32,
    pred_pattern: i32,
    last_mv_pattern: i32,
    ref_mv_scale: i32,
    src_index: i32,
    ref_index: i32,
    size: i32,
    h_param: i32,
    x: i32,
    y: i32,
    subx: i32,
    suby: i32,
    seed: i32,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            codec_id: 12, // AV_CODEC_ID_MPEG4
            out_format: FMT_H263,
            quarter_sample: 0,
            flags: 0,
            me_cmp: FF_CMP_SAD,
            me_sub_cmp: FF_CMP_SAD,
            mb_cmp: FF_CMP_SAD,
            me_pre_cmp: FF_CMP_SAD,
            dia_size: 0,
            pre_dia_size: 0,
            me_range: 0,
            me_subpel_quality: 8,
            mv0_threshold: 0,
            last_predictor_count: 0,
            bidir_refine: 0,
            mb_decision: FF_MB_DECISION_SIMPLE,
            strict_std_compliance: FF_COMPLIANCE_NORMAL,
            f_code: 1,
            b_code: 1,
            pict_type: 2, // AV_PICTURE_TYPE_P
            pp_time: 2,
            pb_time: 1,
            first_slice_line: 0,
            mb_x: 0,
            mb_y: 0,
            unrestricted_mv: 0,
            motion_est: FF_ME_EPZS,
            no_rounding: 0,
            qscale: 0,
            msmpeg4_version: MSMP4_UNUSED,
            lambda: 0,
            lambda2: 0,
            mv_type: 0,
            end_mb_y: MBH,
            mv_penalty_pattern: 0,
            pred_pattern: 0,
            last_mv_pattern: 0,
            ref_mv_scale: 1 << 16,
            src_index: 0,
            ref_index: 0,
            size: 0,
            h_param: 16,
            x: 0,
            y: 0,
            subx: 0,
            suby: 0,
            seed: 1,
        }
    }
}

fn fill_mv_penalty(pattern: i32) -> Vec<[i32; (2 * MAX_DMV + 1) as usize]> {
    let mut t = vec![[0i32; (2 * MAX_DMV + 1) as usize]; (MAX_FCODE + 1) as usize];
    for (f, row) in t.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = match pattern {
                0 => 0,
                1 => (j as i32 * 7 + f as i32 * 13 + 1) & 0xFF,
                _ => ((j as i32 - MAX_DMV) * 7 + f as i32 * 13 + 1) & 0xFF,
            };
        }
    }
    t
}

fn fill_pred(p: &mut [[i32; 2]; 10], pattern: i32, shift: i32) {
    for i in 0..10 {
        for k in 0..2 {
            p[i][k] = match pattern {
                0 => 0,
                1 => (i as i32 * 3 + k as i32 * 5) << shift,
                _ => ((i as i32 * 7 + k as i32 * 11) % 9 - 4) << shift,
            };
        }
    }
}

fn fill_last_mv(tab: &mut [[i16; 2]], pattern: i32, shift: i32) {
    for (i, e) in tab.iter_mut().enumerate() {
        for k in 0..2 {
            let v = match pattern {
                0 => 0,
                1 => (i as i32 * 3 + k as i32 * 5) % 17 - 8,
                _ => (i as i32 * 7 + k as i32 * 11) % 9 - 4,
            };
            e[k] = (v << shift) as i16;
        }
    }
}

struct Harness {
    s: MPVEncContext,
    av: Avctx,
    mecc: MECmpContext,
    ry: Plane, ru: Plane, rv: Plane,
    ry2: Plane, ru2: Plane, rv2: Plane,
    ny: Plane, nu: Plane, nv: Plane,
    p_mv: Vec<[i16; 2]>,
    b_forw: Vec<[i16; 2]>,
    b_back: Vec<[i16; 2]>,
    b_bidir_forw: Vec<[i16; 2]>,
    b_bidir_back: Vec<[i16; 2]>,
    b_direct: Vec<[i16; 2]>,
    b_field: Vec<Vec<Vec<[i16; 2]>>>,
    p_fsel: Vec<Vec<u8>>,
    b_fsel: Vec<Vec<Vec<u8>>>,
    mv_tab: Vec<[i16; 2]>,
    mv_tab2: Vec<[i16; 2]>,
    mb_type_tbl: Vec<u32>,
    mb_type_tbl2: Vec<u32>,
    mb_type_u16: Vec<u16>,
    mbskip_tbl: Vec<u8>,
    mbskip_tbl2: Vec<u8>,
    mb_var: Vec<u16>,
    mc_mb_var: Vec<u16>,
    mb_mean: Vec<u8>,
    mv_penalty: Vec<[i32; (2 * MAX_DMV + 1) as usize]>,
    default_fcode_tab: Vec<u8>,
    temp: Vec<u8>,
    scratch: Vec<u8>,
    field_mv_p: Vec<Vec<Vec<[i16; 2]>>>,
}

impl Harness {
    fn new() -> Self {
        let n = MB_STRIDE as usize * MBH as usize;
        let mut h = Self {
            s: MPVEncContext::default(),
            av: Avctx::default(),
            mecc: MECmpContext::default(),
            ry: Plane::new(PIC_W, PIC_H, 0x11, 7),
            ru: Plane::new(PIC_W / 2, PIC_H / 2, 0x22, 11),
            rv: Plane::new(PIC_W / 2, PIC_H / 2, 0x33, 13),
            ry2: Plane::new(PIC_W, PIC_H, 0x44, 17),
            ru2: Plane::new(PIC_W / 2, PIC_H / 2, 0x55, 19),
            rv2: Plane::new(PIC_W / 2, PIC_H / 2, 0x66, 23),
            ny: Plane::new(PIC_W, PIC_H, 0x77, 29),
            nu: Plane::new(PIC_W / 2, PIC_H / 2, 0x88, 31),
            nv: Plane::new(PIC_W / 2, PIC_H / 2, 0x99, 37),
            p_mv: vec![[0; 2]; n],
            b_forw: vec![[0; 2]; n],
            b_back: vec![[0; 2]; n],
            b_bidir_forw: vec![[0; 2]; n],
            b_bidir_back: vec![[0; 2]; n],
            b_direct: vec![[0; 2]; n],
            b_field: vec![vec![vec![[0; 2]; n]; 2]; 2],
            p_fsel: vec![vec![0u8; n]; 2],
            b_fsel: vec![vec![vec![0u8; n]; 2]; 2],
            mv_tab: vec![[0; 2]; MV_LEN],
            mv_tab2: vec![[0; 2]; MV_LEN],
            mb_type_tbl: vec![0u32; n],
            mb_type_tbl2: vec![0u32; n],
            mb_type_u16: vec![0u16; n],
            mbskip_tbl: vec![0u8; n],
            mbskip_tbl2: vec![0u8; n],
            mb_var: vec![0u16; n],
            mc_mb_var: vec![0u16; n],
            mb_mean: vec![0u8; n],
            mv_penalty: fill_mv_penalty(0),
            default_fcode_tab: vec![0u8; (2 * MAX_MV + 1) as usize],
            temp: vec![SENTINEL; TEMP_SIZE],
            scratch: vec![SENTINEL; SCRATCH_SIZE],
            field_mv_p: vec![vec![vec![[0; 2]; n]; 2]; 2],
        };
        h.mecc.sad = std::array::from_fn(|i| Some(SAD_F[i]));
        h.mecc.sse = std::array::from_fn(|i| Some(SSE_F[i]));
        h.mecc.hadamard8_diff = std::array::from_fn(|i| Some(SATD_F[i]));
        h.mecc.dct_sad = std::array::from_fn(|i| Some(DCT_F[i]));
        h.mecc.quant_psnr = std::array::from_fn(|i| Some(PSNR_F[i]));
        h.mecc.bit = std::array::from_fn(|i| Some(BIT_F[i]));
        h.mecc.rd = std::array::from_fn(|i| Some(RD_F[i]));
        h.mecc.vsad = std::array::from_fn(|i| Some(VSAD_F[i]));
        h.mecc.vsse = std::array::from_fn(|i| Some(VSSE_F[i]));
        h.mecc.nsse = std::array::from_fn(|i| Some(NSSE_F[i]));
        h.mecc.w53 = std::array::from_fn(|i| Some(W53_F[i]));
        h.mecc.w97 = std::array::from_fn(|i| Some(W97_F[i]));
        h.mecc.dct_max = std::array::from_fn(|i| Some(DCTMAX_F[i]));
        h.mecc.dct264_sad = std::array::from_fn(|i| Some(DCT264_F[i]));
        h.mecc.median_sad = std::array::from_fn(|i| Some(MSAD_F[i]));
        h.mecc.pix_abs = PA_F.map(|row| row.map(Some));
        h
    }

    /// Mirror of the C harness `setup_me`.  `origin` selects the
    /// origin-onwards plane model (for the per-MB drivers, whose internal
    /// `init_ref` uses base offset 0) vs the full padded model (for the
    /// direct search calls, which pass the picture-origin offsets).
    fn setup(&mut self, c: &Cfg, origin: bool) {
        let n = MB_STRIDE as usize * MBH as usize;
        self.s = MPVEncContext::default();
        self.av = Avctx::default();
        let mk = |w: usize, h: usize, f: u8, s: u8| if origin { Plane::origin(w, h, f, s) } else { Plane::new(w, h, f, s) };
        self.ry = mk(PIC_W, PIC_H, 0x11, 7);
        self.ru = mk(PIC_W / 2, PIC_H / 2, 0x22, 11);
        self.rv = mk(PIC_W / 2, PIC_H / 2, 0x33, 13);
        self.ry2 = mk(PIC_W, PIC_H, 0x44, 17);
        self.ru2 = mk(PIC_W / 2, PIC_H / 2, 0x55, 19);
        self.rv2 = mk(PIC_W / 2, PIC_H / 2, 0x66, 23);
        self.ny = mk(PIC_W, PIC_H, 0x77, 29);
        self.nu = mk(PIC_W / 2, PIC_H / 2, 0x88, 31);
        self.nv = mk(PIC_W / 2, PIC_H / 2, 0x99, 37);

        self.av.codec_id = c.codec_id;
        self.av.flags = c.flags;
        self.av.me_cmp = c.me_cmp;
        self.av.me_sub_cmp = c.me_sub_cmp;
        self.av.mb_cmp = c.mb_cmp;
        self.av.me_pre_cmp = c.me_pre_cmp;
        self.av.dia_size = c.dia_size;
        self.av.pre_dia_size = c.pre_dia_size;
        self.av.me_range = c.me_range;
        self.av.me_subpel_quality = c.me_subpel_quality;
        self.av.mv0_threshold = c.mv0_threshold;
        self.av.last_predictor_count = c.last_predictor_count;
        self.av.bidir_refine = c.bidir_refine;
        self.av.mb_decision = c.mb_decision;
        self.av.strict_std_compliance = c.strict_std_compliance;

        let s = &mut self.s;
        s.me.avctx_flags = self.av.flags;
        s.me.avctx_me_cmp = self.av.me_cmp;
        s.me.avctx_me_sub_cmp = self.av.me_sub_cmp;
        s.me.avctx_mb_cmp = self.av.mb_cmp;
        s.me.avctx_dia_size = self.av.dia_size;
        s.me.avctx_me_subpel_quality = self.av.me_subpel_quality;
        s.me.avctx_mv0_threshold = self.av.mv0_threshold;
        s.me.avctx_last_predictor_count = self.av.last_predictor_count;
        s.me.avctx_me_range = self.av.me_range;
        s.me.avctx_codec_id = self.av.codec_id;
        s.me.avctx_strict_std_compliance = self.av.strict_std_compliance;
        s.me.avctx_bidir_refine = self.av.bidir_refine;
        s.me.mv_penalty = self.mv_penalty.clone();
        s.me.scratchpad = self.scratch.clone();
        s.me.temp = self.temp.clone();
        s.me.map_generation = 0;
        s.me.dia_size = c.dia_size;
        s.me.unrestricted_mv = c.unrestricted_mv;
        s.me.motion_est = c.motion_est;
        s.me.pre_pass = 0;
        s.me.flags = 0;
        s.me.sub_flags = 0;
        s.me.mb_flags = 0;
        s.me.stride = LS as i32;
        s.me.uvstride = UVLS as i32;
        s.me.map = vec![0; ME_MAP_SIZE];
        s.me.score_map = vec![0; ME_MAP_SIZE];
        s.me.sub_motion_search = None;
        s.me.hpel_put = HPUT.map(|row| row.map(Some));
        s.me.hpel_avg = HAVG.map(|row| row.map(Some));
        s.me.qpel_put = QPUT.map(|row| row.map(Some));
        s.me.qpel_avg = QAVG.map(|row| row.map(Some));
        s.me.current_mv_penalty = s.me.mv_penalty[1].to_vec();
        s.me.pix_abs = PA_F.map(|row| row.map(Some));

        s.c.width = PIC_W as i32;
        s.c.height = PIC_H as i32;
        s.c.mb_width = MBW;
        s.c.mb_height = MBH;
        s.c.mb_stride = MB_STRIDE;
        s.c.b8_stride = B8_STRIDE;
        s.c.h_edge_pos = PIC_W as i32;
        s.c.v_edge_pos = PIC_H as i32;
        s.c.mb_num = MBW * MBH;
        s.c.linesize = LS;
        s.c.uvlinesize = UVLS;
        s.c.out_format = c.out_format;
        s.c.codec_id = c.codec_id;
        s.c.encoding = 1;
        s.c.pict_type = c.pict_type;
        s.c.quarter_sample = c.quarter_sample;
        s.c.first_slice_line = c.first_slice_line;
        s.c.mb_x = c.mb_x;
        s.c.mb_y = c.mb_y;
        s.c.mv_type = c.mv_type;
        s.c.no_rounding = c.no_rounding;
        s.c.qscale = c.qscale;
        s.c.msmpeg4_version = c.msmpeg4_version;
        s.c.pp_time = c.pp_time as u16;
        s.c.pb_time = c.pb_time as u16;
        s.c.end_mb_y = c.end_mb_y;
        s.c.chroma_x_shift = 1;
        s.c.chroma_y_shift = 1;
        for i in 0..6 {
            s.c.block_index[i] = if i < 4 { (i as i32 & 1) + (i as i32 >> 1) * B8_STRIDE } else { 0 };
            s.c.block_wrap[i] = B8_STRIDE;
        }
        s.c.block_index[4] = MB_STRIDE * MBH;
        s.c.block_index[5] = MB_STRIDE * MBH;

        s.c.hdsp.put_pixels_tab = HPUT;
        s.c.hdsp.avg_pixels_tab = HAVG;
        for i in 0..3 {
            for j in 0..4 {
                s.c.hdsp.put_no_rnd_pixels_tab[i][j] = Some(HPUT[i][j]);
            }
        }
        for j in 0..4 {
            s.c.hdsp.avg_no_rnd_pixels_tab[j] = Some(HAVG[0][j]);
        }
        s.c.qdsp.put_qpel_pixels_tab = QPUT;
        s.c.qdsp.avg_qpel_pixels_tab = QAVG;
        s.c.qdsp.put_no_rnd_qpel_pixels_tab = QPUT;
        s.mpvencdsp.pix_sum = pix_sum_c;
        s.mpvencdsp.pix_norm1 = pix_norm1_c;

        // pictures
        self.p_mv = vec![[0; 2]; n];
        self.b_forw = vec![[0; 2]; n];
        self.b_back = vec![[0; 2]; n];
        self.b_bidir_forw = vec![[0; 2]; n];
        self.b_bidir_back = vec![[0; 2]; n];
        self.b_direct = vec![[0; 2]; n];
        self.b_field = vec![vec![vec![[0; 2]; n]; 2]; 2];
        self.p_fsel = vec![vec![0u8; n]; 2];
        self.b_fsel = vec![vec![vec![0u8; n]; 2]; 2];
        self.mv_tab = vec![[0; 2]; MV_LEN];
        self.mv_tab2 = vec![[0; 2]; MV_LEN];
        self.mb_type_tbl = vec![0u32; n];
        self.mb_type_tbl2 = vec![0u32; n];
        self.mb_type_u16 = vec![0u16; n];
        self.mbskip_tbl = vec![0u8; n];
        self.mbskip_tbl2 = vec![0u8; n];
        self.mb_var = vec![0u16; n];
        self.mc_mb_var = vec![0u16; n];
        self.mb_mean = vec![0u8; n];
        self.field_mv_p = vec![vec![vec![[0; 2]; n]; 2]; 2];
        self.temp = vec![SENTINEL; TEMP_SIZE];
        self.scratch = vec![SENTINEL; SCRATCH_SIZE];
        self.mv_penalty = fill_mv_penalty(c.mv_penalty_pattern);
        s.me.mv_penalty = self.mv_penalty.clone();
        s.me.current_mv_penalty = s.me.mv_penalty[1].to_vec();

        for i in -16..16 {
            self.default_fcode_tab[(i + MAX_MV) as usize] = 1;
        }

        // wire pictures into the context (Rc<RefCell<MPVPicture>>)
        let mk_pic = |mv: &Vec<[i16; 2]>, mv2: &Vec<[i16; 2]>, mb: &Vec<u32>, skip: &Vec<u8>, pts: i64| -> MpvPicRef {
            let mut p = MPVPicture::default();
            p.f = AVFrame::new();
            p.f.pts = pts;
            p.motion_val_base = [OffTable::new(MV_LEN, 0), OffTable::new(MV_LEN, 0)];
            p.motion_val_base[0].base.copy_from_slice(mv);
            p.motion_val_base[1].base.copy_from_slice(mv2);
            p.mb_type_base = mb.clone();
            p.mbskip_table = skip.clone();
            Rc::new(RefCell::new(p))
        };
        let cur_pic = mk_pic(&self.mv_tab, &self.mv_tab2, &self.mb_type_tbl, &self.mbskip_tbl, 1);
        let last_pic = mk_pic(&self.mv_tab, &self.mv_tab2, &self.mb_type_tbl2, &self.mbskip_tbl2, 0);
        let next_pic = mk_pic(&self.mv_tab, &self.mv_tab2, &self.mb_type_tbl2, &self.mbskip_tbl2, 2);
        s.c.cur_pic = MPVWorkPicture { data: [0; 3], linesize: [LS, UVLS, UVLS], ptr: Some(cur_pic), qscale_table_off: 0, mb_type_off: 0, motion_val_off: [0, 0], ref_index_off: [0, 0], reference: 0 };
        s.c.last_pic = MPVWorkPicture { data: [0; 3], linesize: [LS, UVLS, UVLS], ptr: Some(last_pic), qscale_table_off: 0, mb_type_off: 0, motion_val_off: [0, 0], ref_index_off: [0, 0], reference: 0 };
        s.c.next_pic = MPVWorkPicture { data: [0; 3], linesize: [LS, UVLS, UVLS], ptr: Some(next_pic), qscale_table_off: 0, mb_type_off: 0, motion_val_off: [0, 0], ref_index_off: [0, 0], reference: 0 };

        let mut nf = AVFrame::new();
        nf.pts = 0;
        s.new_pic = nf;

        s.p_mv_table = self.p_mv.clone();
        s.b_forw_mv_table = self.b_forw.clone();
        s.b_back_mv_table = self.b_back.clone();
        s.b_bidir_forw_mv_table = self.b_bidir_forw.clone();
        s.b_bidir_back_mv_table = self.b_bidir_back.clone();
        s.b_direct_mv_table = self.b_direct.clone();
        s.b_field_mv_table = self.b_field.clone();
        s.p_field_select_table = self.p_fsel.clone();
        s.b_field_select_table = self.b_fsel.clone();
        s.c.p_field_mv_table = self.field_mv_p.clone();
        s.mb_type = self.mb_type_u16.clone();
        s.mb_var = self.mb_var.clone();
        s.mc_mb_var = self.mc_mb_var.clone();
        s.mb_mean = self.mb_mean.clone();
        s.lambda = c.lambda as u32;
        s.lambda2 = c.lambda2 as u32;
        s.f_code = c.f_code;
        s.b_code = c.b_code;
        s.mpv_flags = c.mpv_flags;
        s.intra_penalty = c.intra_penalty;
        s.c.mbskip_table = self.mbskip_tbl.clone();

        let ret = ff_me_init(&mut s.me, &mut self.av, &self.mecc, true);
        assert_eq!(ret, 0, "ff_me_init");
        // C keeps `s->c.avctx` as a pointer to the live AVCodecContext, so
        // the H.261 `me_sub_cmp` fixup inside ff_me_init is visible here.
        s.c.avctx = self.av.clone();
        ff_me_init_pic(s);

        let src_off = [self.ny.org, self.nu.org, self.nv.org];
        let ref_off = [self.ry.org, self.ru.org, self.rv.org];
        let ref2_off = [self.ry2.org, self.ru2.org, self.rv2.org];
        if origin {
            init_ref(&mut s.me, [0; 3], [0; 3], [0; 3], 0, 0, 2);
        } else {
            init_ref(&mut s.me, src_off, ref_off, ref2_off, 0, 0, 2);
        }
        for i in 1..4 {
            for p in 0..3 {
                s.me.src[i][p] = s.me.src[0][p];
                if i != 2 {
                    s.me.refp[i][p] = s.me.refp[0][p];
                }
            }
        }
    }

    /// Re-wire the picture tables after the caller seeded `mv_tab` /
    /// `mb_type_tbl` / `mbskip_tbl` (the `Rc<RefCell<MPVPicture>>` handles
    /// are shared with `s`).
    fn reseed_pics(&mut self) {
        let s = &mut self.s;
        let cur = s.c.cur_pic.ptr.as_ref().unwrap().clone();
        let last = s.c.last_pic.ptr.as_ref().unwrap().clone();
        let next = s.c.next_pic.ptr.as_ref().unwrap().clone();
        {
            let mut b = cur.borrow_mut();
            b.motion_val_base[0].base.copy_from_slice(&self.mv_tab);
            b.motion_val_base[1].base.copy_from_slice(&self.mv_tab2);
            b.mb_type_base.copy_from_slice(&self.mb_type_tbl);
            b.mbskip_table.copy_from_slice(&self.mbskip_tbl);
        }
        {
            let mut b = last.borrow_mut();
            b.motion_val_base[0].base.copy_from_slice(&self.mv_tab);
            b.mb_type_base.copy_from_slice(&self.mb_type_tbl2);
            b.mbskip_table.copy_from_slice(&self.mbskip_tbl2);
        }
        {
            let mut b = next.borrow_mut();
            b.motion_val_base[0].base.copy_from_slice(&self.mv_tab);
            b.mb_type_base.copy_from_slice(&self.mb_type_tbl2);
            b.mbskip_table.copy_from_slice(&self.mbskip_tbl2);
        }
    }

    /// Read `s->c.cur_pic.mb_type[idx]`.
    fn cur_mb_type(&self, idx: isize) -> u32 {
        let pic = self.s.c.cur_pic.ptr.as_ref().unwrap();
        let b = pic.borrow();
        let off = b.mb_type_off as isize + idx;
        b.mb_type_base[off as usize]
    }

    /// Sync the Harness's copy of every table back from `s` (the search
    /// functions write through `s` and the `Rc<RefCell<MPVPicture>>`
    /// pictures; the C harness writes the static arrays directly).
    fn sync_tables(&mut self) {
        let s = &self.s;
        self.p_mv.copy_from_slice(&s.p_mv_table);
        self.b_forw.copy_from_slice(&s.b_forw_mv_table);
        self.b_back.copy_from_slice(&s.b_back_mv_table);
        self.b_bidir_forw.copy_from_slice(&s.b_bidir_forw_mv_table);
        self.b_bidir_back.copy_from_slice(&s.b_bidir_back_mv_table);
        self.b_direct.copy_from_slice(&s.b_direct_mv_table);
        self.mb_type_u16.copy_from_slice(&s.mb_type);
        self.mb_var.copy_from_slice(&s.mb_var);
        self.mc_mb_var.copy_from_slice(&s.mc_mb_var);
        self.mb_mean.copy_from_slice(&s.mb_mean);
        self.temp.copy_from_slice(&s.me.temp);
        self.scratch.copy_from_slice(&s.me.scratchpad);
        for i in 0..2 {
            self.p_fsel[i].copy_from_slice(&s.p_field_select_table[i]);
            for j in 0..2 {
                self.b_field[i][j].copy_from_slice(&s.b_field_mv_table[i][j]);
                self.b_fsel[i][j].copy_from_slice(&s.b_field_select_table[i][j]);
            }
        }
        let cur = s.c.cur_pic.ptr.as_ref().unwrap();
        let b = cur.borrow();
        self.mv_tab.copy_from_slice(&b.motion_val_base[0].base);
        self.mv_tab2.copy_from_slice(&b.motion_val_base[1].base);
        self.mb_type_tbl.copy_from_slice(&b.mb_type_base);
        self.mbskip_tbl.copy_from_slice(&b.mbskip_table);
        let last = s.c.last_pic.ptr.as_ref().unwrap();
        let b = last.borrow();
        self.mb_type_tbl2.copy_from_slice(&b.mb_type_base);
        self.mbskip_tbl2.copy_from_slice(&b.mbskip_table);
        let next = s.c.next_pic.ptr.as_ref().unwrap();
        let b = next.borrow();
        self.mb_type_tbl2.copy_from_slice(&b.mb_type_base);
        self.mbskip_tbl2.copy_from_slice(&b.mbskip_table);
    }
}

// ---------------------------------------------------------------------------
// Scenario: ff_get_best_fcode
// ---------------------------------------------------------------------------

fn run_get_best_fcode(h: &mut Harness, out: &mut Out) {
    let pict_types = [2i32, 3]; // P, B
    let msmpeg4 = [MSMP4_UNUSED, 1]; // UNUSED, V1
    let codecs = [12i32, 2]; // MPEG4, MPEG2VIDEO
    let strict = [FF_COMPLIANCE_NORMAL, 1]; // NORMAL, STRICT
    let types = [CANDIDATE_MB_TYPE_INTER, CANDIDATE_MB_TYPE_INTER | CANDIDATE_MB_TYPE_INTER4V, CANDIDATE_MB_TYPE_FORWARD];
    for (pt, &ptv) in pict_types.iter().enumerate() {
        for (ms, &msv) in msmpeg4.iter().enumerate() {
            for (co, &cov) in codecs.iter().enumerate() {
                for (st, &stv) in strict.iter().enumerate() {
                    for (ty, &tyv) in types.iter().enumerate() {
                        for mer in 0..2 {
                            let mut c = Cfg::default();
                            c.pict_type = ptv;
                            c.msmpeg4_version = msv;
                            c.codec_id = cov;
                            c.strict_std_compliance = stv;
                            c.me_range = if mer != 0 { 16 } else { 0 };
                            c.motion_est = FF_ME_EPZS;
                            c.mb_x = 0;
                            c.mb_y = 0;
                            h.setup(&c, false);
                            let n = MB_STRIDE as usize * MBH as usize;
                            for i in 0..n {
                                h.mb_type_u16[i] = if i % 2 == 0 { tyv as u16 } else { 0 };
                                h.p_mv[i] = [((i as i32 * 7) % 23 - 11) as i16, ((i as i32 * 11) % 23 - 11) as i16];
                                h.mc_mb_var[i] = (i * 3) as u16;
                                h.mb_var[i] = (i * 5) as u16;
                            }
                            h.s.p_mv_table = h.p_mv.clone();
                            h.s.mb_type = h.mb_type_u16.clone();
                            h.s.mc_mb_var = h.mc_mb_var.clone();
                            h.s.mb_var = h.mb_var.clone();
                            let mut m = rustmpeg_codecs_video::mpegvideo_enc::MPVMainEncContext::default();
                            m.s = h.s.clone();
                            m.fcode_tab = h.default_fcode_tab.clone();
                            let best = ff_get_best_fcode(&mut m, &h.p_mv, tyv);
                            out.begin("bestfcode");
                            out.kv("pt", pt as i64);
                            out.kv("ms", ms as i64);
                            out.kv("co", co as i64);
                            out.kv("st", st as i64);
                            out.kv("ty", ty as i64);
                            out.kv("mer", mer);
                            out.kv("best", best as i64);
                            out.end();
                        }
                    }
                }
            }
        }
    }
    {
        let mut c = Cfg::default();
        c.motion_est = FF_ME_ZERO;
        h.setup(&c, false);
        let mut m = rustmpeg_codecs_video::mpegvideo_enc::MPVMainEncContext::default();
        m.s = h.s.clone();
        m.fcode_tab = h.default_fcode_tab.clone();
        let best = ff_get_best_fcode(&mut m, &h.p_mv, CANDIDATE_MB_TYPE_INTER);
        out.begin("bestfcode_zero");
        out.kv("best", best as i64);
        out.end();
    }
}

// ---------------------------------------------------------------------------
// Scenario: ff_fix_long_mvs / ff_fix_long_p_mvs
// ---------------------------------------------------------------------------

fn run_fix_long(h: &mut Harness, out: &mut Out) {
    let f_codes = [1i32, 2, 3];
    let meranges = [0i32, 16, 64];
    let ofs = [FMT_H263, FMT_MPEG1];
    let mss = [MSMP4_UNUSED, 1];
    for (fc, &fcv) in f_codes.iter().enumerate() {
        for (mr, &mrv) in meranges.iter().enumerate() {
            for (of, &ofv) in ofs.iter().enumerate() {
                for (ms, &msv) in mss.iter().enumerate() {
                    for trunc in 0..2 {
                        for fsel in 0..2 {
                            let mut c = Cfg::default();
                            c.f_code = fcv;
                            c.me_range = mrv;
                            c.out_format = ofv;
                            c.msmpeg4_version = msv;
                            c.pict_type = 2; // P
                            c.mb_x = 0;
                            c.mb_y = 0;
                            h.setup(&c, false);
                            let n = MB_STRIDE as usize * MBH as usize;
                            for i in 0..n {
                                h.mb_type_u16[i] = CANDIDATE_MB_TYPE_INTER as u16;
                                h.p_mv[i] = [((i as i32 * 7) % 41 - 20) as i16, ((i as i32 * 11) % 41 - 20) as i16];
                                h.p_fsel[0][i] = (i & 1) as u8;
                            }
                            h.s.p_mv_table = h.p_mv.clone();
                            h.s.mb_type = h.mb_type_u16.clone();
                            ff_fix_long_mvs(&mut h.s, &h.p_fsel[0], fsel, &mut h.p_mv, c.f_code, CANDIDATE_MB_TYPE_INTER, trunc);
                            h.sync_tables();
                            out.begin("fixlong");
                            out.kv("fc", fc as i64);
                            out.kv("mr", mr as i64);
                            out.kv("of", of as i64);
                            out.kv("ms", ms as i64);
                            out.kv("trunc", trunc);
                            out.kv("fsel", fsel);
                            out.hash("pmv", hash_mv_tab(&h.p_mv));
                            out.hash("mbtype", fnv_u16(&h.mb_type_u16));
                            out.end();
                        }
                    }
                }
            }
        }
    }
    for (fc, &fcv) in f_codes.iter().enumerate() {
        for (mr, &mrv) in meranges.iter().enumerate() {
            for (of, &ofv) in ofs.iter().enumerate() {
                for (ms, &msv) in mss.iter().enumerate() {
                    if ms == 1 && fcv > 1 {
                        continue;
                    }
                    let mut c = Cfg::default();
                    c.f_code = fcv;
                    c.me_range = mrv;
                    c.out_format = ofv;
                    c.msmpeg4_version = msv;
                    c.pict_type = 2; // P
                    c.flags = AV_CODEC_FLAG_4MV;
                    c.mb_x = 0;
                    c.mb_y = 0;
                    h.setup(&c, false);
                    let n = MB_STRIDE as usize * MBH as usize;
                    for i in 0..n {
                        h.mb_type_u16[i] = (CANDIDATE_MB_TYPE_INTER4V | CANDIDATE_MB_TYPE_INTER) as u16;
                        h.mv_tab[i] = [((i as i32 * 7) % 41 - 20) as i16, ((i as i32 * 11) % 41 - 20) as i16];
                    }
                    h.reseed_pics();
                    h.s.mb_type = h.mb_type_u16.clone();
                    ff_fix_long_p_mvs(&mut h.s, CANDIDATE_MB_TYPE_INTER);
                    h.sync_tables();
                    out.begin("fixlongp");
                    out.kv("fc", fc as i64);
                    out.kv("mr", mr as i64);
                    out.kv("of", of as i64);
                    out.kv("ms", ms as i64);
                    out.hash("mbtype", fnv_u16(&h.mb_type_u16));
                    out.hash("mvtab", hash_mv_tab(&h.mv_tab));
                    out.end();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: ff_get_mb_score
// ---------------------------------------------------------------------------

fn run_get_mb_score(h: &mut Harness, out: &mut Out) {
    for qs in 0..2 {
        for add_rate in 0..2 {
            for sz in 0..2 {
                let mut c = Cfg::default();
                c.quarter_sample = qs;
                c.mv_penalty_pattern = 2;
                c.mb_x = 1;
                c.mb_y = 1;
                c.flags = if qs != 0 { AV_CODEC_FLAG_QPEL } else { 0 };
                h.setup(&c, false);
                h.s.me.penalty_factor = 3;
                h.s.me.sub_penalty_factor = 5;
                h.s.me.mb_penalty_factor = 7;
                h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                get_limits(&mut h.s, 16, 16, false);
                let src_off = [h.ny.org, h.nu.org, h.nv.org];
                let ref_off = [h.ry.org, h.ru.org, h.rv.org];
                let ref2_off = [h.ry2.org, h.ru2.org, h.rv2.org];
                init_ref(&mut h.s.me, src_off, ref_off, ref2_off, 16, 16, 0);
                let sizes = [(0i32, 16i32), (1, 8)];
                let v = ff_get_mb_score(&mut h.s, 2, -1, 0, 0, sizes[sz].0, sizes[sz].1, add_rate);
                h.sync_tables();
                out.begin("getmbscore");
                out.kv("qs", qs);
                out.kv("add_rate", add_rate);
                out.kv("sz", sz);
                out.kv("v", v as i64);
                out.hash("temp", fnv1a(&h.temp));
                out.end();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: h263_mv4_search / interlaced_search direct
// ---------------------------------------------------------------------------

fn run_mv4_interlaced(h: &mut Harness, out: &mut Out) {
    for qs in 0..2 {
        for umv in 0..2 {
            let mut c = Cfg::default();
            c.quarter_sample = qs;
            c.unrestricted_mv = umv;
            c.mv_penalty_pattern = 2;
            c.mb_x = 1;
            c.mb_y = 1;
            c.flags = AV_CODEC_FLAG_4MV | (if qs != 0 { AV_CODEC_FLAG_QPEL } else { 0 });
            h.setup(&c, false);
            for i in 0..MV_LEN {
                h.mv_tab[i] = [((i as i32 * 3) % 9 - 4) as i16, ((i as i32 * 5) % 9 - 4) as i16];
            }
            h.reseed_pics();
            h.s.me.penalty_factor = 3;
            h.s.me.sub_penalty_factor = 5;
            h.s.me.mb_penalty_factor = 7;
            h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
            get_limits(&mut h.s, 16, 16, false);
            let src_off = [h.ny.org, h.nu.org, h.nv.org];
            let ref_off = [h.ry.org, h.ru.org, h.rv.org];
            let ref2_off = [h.ry2.org, h.ru2.org, h.rv2.org];
            init_ref(&mut h.s.me, src_off, ref_off, ref2_off, 16, 16, 0);
            let v = h263_mv4_search(&mut h.s, 1, -1, 1 + qs);
            h.sync_tables();
            out.begin("mv4");
            out.kv("qs", qs);
            out.kv("umv", umv);
            out.kv("v", v as i64);
            out.hash("mvtab", hash_mv_tab(&h.mv_tab));
            out.hash("temp", fnv1a(&h.temp));
            out.hash("scratch", fnv1a(&h.scratch));
            out.end();
        }
    }
    for qs in 0..2 {
        for ufs in 0..2 {
            let mut c = Cfg::default();
            c.quarter_sample = qs;
            c.mv_penalty_pattern = 2;
            c.mb_x = 1;
            c.mb_y = 1;
            c.flags = AV_CODEC_FLAG_INTERLACED_ME;
            h.setup(&c, false);
            for i in 0..MV_LEN {
                h.mv_tab[i] = [((i as i32 * 3) % 9 - 4) as i16, ((i as i32 * 5) % 9 - 4) as i16];
            }
            let n = MB_STRIDE as usize * MBH as usize;
            for i in 0..n {
                h.p_mv[i] = [((i as i32 * 7) % 9 - 4) as i16, ((i as i32 * 11) % 9 - 4) as i16];
                h.p_fsel[0][i] = (i & 1) as u8;
            }
            h.s.p_mv_table = h.p_mv.clone();
            h.reseed_pics();
            h.s.me.penalty_factor = 3;
            h.s.me.sub_penalty_factor = 5;
            h.s.me.mb_penalty_factor = 7;
            h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
            get_limits(&mut h.s, 16, 16, false);
            let src_off = [h.ny.org, h.nu.org, h.nv.org];
            let ref_off = [h.ry.org, h.ru.org, h.rv.org];
            let ref2_off = [h.ry2.org, h.ru2.org, h.rv2.org];
            init_ref(&mut h.s.me, src_off, ref_off, ref2_off, 16, 16, 0);
            let mut pfmv = h.s.c.p_field_mv_table.clone();
            let mut fst = h.s.p_field_select_table.clone();
            let v = interlaced_search(&mut h.s, 0, &mut pfmv, &mut fst, 1, -1, ufs != 0);
            h.sync_tables();
            out.begin("interlaced");
            out.kv("qs", qs);
            out.kv("ufs", ufs);
            out.kv("v", v as i64);
            out.hash("pmv", hash_mv_tab(&h.p_mv));
            out.hash("pfsel", fnv1a(&h.p_fsel[0]));
            out.hash("temp", fnv1a(&h.temp));
            out.hash("scratch", fnv1a(&h.scratch));
            out.end();
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: bidir_refine / direct_search / estimate_motion_b
// ---------------------------------------------------------------------------

fn run_bidir(h: &mut Harness, out: &mut Out) {
    let bidir = [0i32, 1, 2, 3, 4];
    for (bi, &br) in bidir.iter().enumerate() {
        for qs in 0..2 {
            let mut c = Cfg::default();
            c.bidir_refine = br;
            c.quarter_sample = qs;
            c.mv_penalty_pattern = 2;
            c.mb_x = 1;
            c.mb_y = 1;
            c.pict_type = 3; // B
            c.f_code = 1;
            c.b_code = 1;
            c.lambda = 100;
            c.lambda2 = 1000;
            h.setup(&c, false);
            let n = MB_STRIDE as usize * MBH as usize;
            for i in 0..n {
                h.b_forw[i] = [((i as i32 * 7) % 11 - 5) as i16, ((i as i32 * 11) % 11 - 5) as i16];
                h.b_back[i] = [((i as i32 * 13) % 11 - 5) as i16, ((i as i32 * 17) % 11 - 5) as i16];
                h.b_bidir_forw[i] = [((i as i32 * 19) % 11 - 5) as i16, ((i as i32 * 23) % 11 - 5) as i16];
                h.b_bidir_back[i] = [((i as i32 * 29) % 11 - 5) as i16, ((i as i32 * 31) % 11 - 5) as i16];
            }
            h.s.b_forw_mv_table = h.b_forw.clone();
            h.s.b_back_mv_table = h.b_back.clone();
            h.s.b_bidir_forw_mv_table = h.b_bidir_forw.clone();
            h.s.b_bidir_back_mv_table = h.b_bidir_back.clone();
            h.s.me.penalty_factor = 3;
            h.s.me.sub_penalty_factor = 5;
            h.s.me.mb_penalty_factor = 7;
            h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
            get_limits(&mut h.s, 16, 16, true);
            let src_off = [h.ny.org, h.nu.org, h.nv.org];
            let ref_off = [h.ry.org, h.ru.org, h.rv.org];
            let ref2_off = [h.ry2.org, h.ru2.org, h.rv2.org];
            init_ref(&mut h.s.me, src_off, ref_off, ref2_off, 16, 16, 2);
            let v = bidir_refine(&mut h.s, c.mb_x, c.mb_y);
            h.sync_tables();
            out.begin("bidir");
            out.kv("bi", bi as i64);
            out.kv("qs", qs);
            out.kv("v", v as i64);
            out.hash("bbidirforw", hash_mv_tab(&h.b_bidir_forw));
            out.hash("bbidirback", hash_mv_tab(&h.b_bidir_back));
            out.hash("temp", fnv1a(&h.temp));
            out.hash("scratch", fnv1a(&h.scratch));
            out.end();
        }
    }
    for qs in 0..2 {
        for mvtype in 0..2 {
            let mut c = Cfg::default();
            c.quarter_sample = qs;
            c.mv_type = mvtype;
            c.mv_penalty_pattern = 2;
            c.mb_x = 1;
            c.mb_y = 1;
            c.pict_type = 3; // B
            c.pp_time = 2;
            c.pb_time = 1;
            c.codec_id = 12; // MPEG4
            h.setup(&c, false);
            for i in 0..MV_LEN {
                h.mv_tab[i] = [((i as i32 * 3) % 9 - 4) as i16, ((i as i32 * 5) % 9 - 4) as i16];
            }
            let n = MB_STRIDE as usize * MBH as usize;
            for i in 0..n {
                h.mb_type_tbl2[i] = if mvtype != 0 { CANDIDATE_MB_TYPE_INTER4V } else { CANDIDATE_MB_TYPE_INTER };
            }
            h.reseed_pics();
            h.s.me.penalty_factor = 3;
            h.s.me.sub_penalty_factor = 5;
            h.s.me.mb_penalty_factor = 7;
            h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
            let v = direct_search(&mut h.s, c.mb_x, c.mb_y);
            h.sync_tables();
            out.begin("direct");
            out.kv("qs", qs);
            out.kv("mvtype", mvtype);
            out.kv("v", v as i64);
            out.hash("bdirect", hash_mv_tab(&h.b_direct));
            out.hash("mvtab", hash_mv_tab(&h.mv_tab));
            out.hash("temp", fnv1a(&h.temp));
            out.hash("scratch", fnv1a(&h.scratch));
            out.hash("map", fnv_u32(&h.s.me.map));
            out.hash("score", hash_i32_slice(&h.s.me.score_map));
            out.end();
        }
    }
    for qs in 0..2 {
        for refi in 0..3 {
            for fc in 0..2 {
                let mut c = Cfg::default();
                c.quarter_sample = qs;
                c.mv_penalty_pattern = 2;
                c.mb_x = 1;
                c.mb_y = 1;
                c.pict_type = 3; // B
                c.pp_time = 2;
                c.pb_time = 1;
                c.f_code = 1;
                c.b_code = 1;
                h.setup(&c, false);
                let n = MB_STRIDE as usize * MBH as usize;
                for i in 0..n {
                    h.b_forw[i] = [((i as i32 * 7) % 11 - 5) as i16, ((i as i32 * 11) % 11 - 5) as i16];
                    h.b_back[i] = [((i as i32 * 13) % 11 - 5) as i16, ((i as i32 * 17) % 11 - 5) as i16];
                }
                h.s.b_forw_mv_table = h.b_forw.clone();
                h.s.b_back_mv_table = h.b_back.clone();
                h.s.me.penalty_factor = 3;
                h.s.me.sub_penalty_factor = 5;
                h.s.me.mb_penalty_factor = 7;
                h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                let mut tbl = if refi == 2 { h.b_back.clone() } else { h.b_forw.clone() };
                let v = estimate_motion_b(&mut h.s, c.mb_x, c.mb_y, &mut tbl, refi, if fc != 0 { c.b_code } else { c.f_code });
                if refi == 2 { h.b_back = tbl; } else { h.b_forw = tbl; }
                h.sync_tables();
                out.begin("estmb");
                out.kv("qs", qs);
                out.kv("ref", refi);
                out.kv("fc", fc);
                out.kv("v", v as i64);
                out.hash("bforw", hash_mv_tab(&h.b_forw));
                out.hash("bback", hash_mv_tab(&h.b_back));
                out.hash("map", fnv_u32(&h.s.me.map));
                out.hash("score", hash_i32_slice(&h.s.me.score_map));
                out.hash("temp", fnv1a(&h.temp));
                out.end();
            }
        }
    }
}

fn run_all_cases(out: &mut Out) {
    let mut h = Harness::new();
    run_penalty(&mut h, out);
    run_map_gen(&mut h, out);
    run_me_init(&mut h, out);
    run_epzs(&mut h, out);
    run_sub_motion(&mut h, out);
    run_cmp(&mut h, out);
    run_init(&mut h, out);
    run_estimate_p(&mut h, out);
    run_pre_estimate_p(&mut h, out);
    run_estimate_b(&mut h, out);
    run_get_best_fcode(&mut h, out);
    run_fix_long(&mut h, out);
    run_get_mb_score(&mut h, out);
    run_mv4_interlaced(&mut h, out);
    run_bidir(&mut h, out);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The C-harness differential oracle: every case must match bit-for-bit.
#[test]
fn c_harness_transcript() {
    let mut out = Out::default();
    run_all_cases(&mut out);
    let want: Vec<&str> = TRANSCRIPT.lines().filter(|l| !l.is_empty()).collect();
    let got: Vec<&str> = out.buf.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(got.len(), want.len(), "case count: got {}, want {}", got.len(), want.len());
    let mut first_bad = None;
    let mut nbad = 0usize;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if g != w {
            nbad += 1;
            if first_bad.is_none() {
                first_bad = Some((i, *g, *w));
            }
        }
    }
    if let Some((i, g, w)) = first_bad {
        panic!("first mismatch at case {i}:\n  got:  {g}\n  want: {w}\n{nbad} total mismatches");
    }
}

// ---------------------------------------------------------------------------
// Inline hex fixtures (hand-computable cases)
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Zero-MV 16x16 `put` copies the reference block verbatim (XOR op-id 1).
const ZERO_MV_REF: &str = concat!(
    "000102030405060708090a0b0c0d0e0f",
    "101112131415161718191a1b1c1d1e1f",
    "202122232425262728292a2b2c2d2e2f",
    "303132333435363738393a3b3c3d3e3f",
    "404142434445464748494a4b4c4d4e4f",
    "505152535455565758595a5b5c5d5e5f",
    "606162636465666768696a6b6c6d6e6f",
    "707172737475767778797a7b7c7d7e7f",
    "808182838485868788898a8b8c8d8e8f",
    "909192939495969798999a9b9c9d9e9f",
    "a0a1a2a3a4a5a6a7a8a9aaabacadaeaf",
    "b0b1b2b3b4b5b6b7b8b9babbbcbdbebf",
    "c0c1c2c3c4c5c6c7c8c9cacbcccdcecf",
    "d0d1d2d3d4d5d6d7d8d9dadbdcddedeeef",
    "e0e1e2e3e4e5e6e7e8e9eaebecedeeeff",
    "f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff",
);

/// `sad_hpel_motion_search` with `mx=my=0`, `dmin=0` and identical src/ref
/// returns 0 and leaves the MV at (0,0).  The reference luma is a 16x16
/// gradient (hex); the destination is 0xA5 sentinel.
#[test]
fn sad_hex() {
    let w = 32usize;
    let h = 32usize;
    let ls = w as isize;
    let ref_y = hex_bytes(ZERO_MV_REF);
    let mut ry = vec![0u8; w * h];
    for y in 0..16 {
        ry[y * ls as usize..y * ls as usize + 16].copy_from_slice(&ref_y[y * 16..y * 16 + 16]);
    }
    let mut ny = ry.clone();
    let mut s = MPVEncContext::default();
    let mut me = MotionEstContext::default();
    me.stride = ls as i32;
    me.uvstride = (w / 2) as i32;
    me.temp = vec![SENTINEL; TEMP_SIZE];
    me.scratchpad = vec![SENTINEL; SCRATCH_SIZE];
    me.map = vec![0; ME_MAP_SIZE];
    me.score_map = vec![0; ME_MAP_SIZE];
    me.mv_penalty = vec![[0i32; (2 * MAX_DMV + 1) as usize]; (MAX_FCODE + 1) as usize];
    me.current_mv_penalty = me.mv_penalty[1].to_vec();
    me.pix_abs = PA_F.map(|row| row.map(Some));
    me.hpel_put = HPUT.map(|row| row.map(Some));
    me.hpel_avg = HAVG.map(|row| row.map(Some));
    me.qpel_put = QPUT.map(|row| row.map(Some));
    me.qpel_avg = QAVG.map(|row| row.map(Some));
    me.sub_penalty_factor = 0;
    me.penalty_factor = 0;
    me.mb_penalty_factor = 0;
    me.xmin = -16;
    me.xmax = 16;
    me.ymin = -16;
    me.ymax = 16;
    me.src[0][0] = 0;
    me.src_buf[0] = ny.clone();
    me.refp[0][0] = 0;
    me.ref_buf[0] = ry.clone();
    s.me = me;
    s.c.linesize = ls;
    s.c.uvlinesize = (w / 2) as isize;
    s.c.mb_x = 0;
    s.c.mb_y = 0;
    s.c.mb_width = 2;
    s.c.mb_height = 2;
    s.c.mb_stride = 3;
    s.c.b8_stride = 5;
    s.c.width = w as i32;
    s.c.height = h as i32;
    let mut mx = 0i32;
    let mut my = 0i32;
    let dmin = sad_hpel_motion_search(&mut s, &mut mx, &mut my, 0, 0, 0, 0, 16);
    assert_eq!(dmin, 0, "sad_hpel dmin");
    assert_eq!(mx, 0, "sad_hpel mx");
    assert_eq!(my, 0, "sad_hpel my");
}

/// `ff_epzs_motion_search` with identical src/ref planes and `dia_size=0`
/// picks the zero MV with score 0.
#[test]
fn epzs_hex() {
    let w = 32usize;
    let h = 32usize;
    let ls = w as isize;
    let ref_y = hex_bytes(ZERO_MV_REF);
    let mut ry = vec![0u8; w * h];
    for y in 0..16 {
        ry[y * ls as usize..y * ls as usize + 16].copy_from_slice(&ref_y[y * 16..y * 16 + 16]);
    }
    let ny = ry.clone();
    let mut s = MPVEncContext::default();
    let mut me = MotionEstContext::default();
    me.stride = ls as i32;
    me.uvstride = (w / 2) as i32;
    me.temp = vec![SENTINEL; TEMP_SIZE];
    me.scratchpad = vec![SENTINEL; SCRATCH_SIZE];
    me.map = vec![0; ME_MAP_SIZE];
    me.score_map = vec![0; ME_MAP_SIZE];
    me.mv_penalty = vec![[0i32; (2 * MAX_DMV + 1) as usize]; (MAX_FCODE + 1) as usize];
    me.current_mv_penalty = me.mv_penalty[1].to_vec();
    me.me_cmp = std::array::from_fn(|i| Some(SAD_F[i]));
    me.pix_abs = PA_F.map(|row| row.map(Some));
    me.hpel_put = HPUT.map(|row| row.map(Some));
    me.hpel_avg = HAVG.map(|row| row.map(Some));
    me.qpel_put = QPUT.map(|row| row.map(Some));
    me.qpel_avg = QAVG.map(|row| row.map(Some));
    me.penalty_factor = 0;
    me.sub_penalty_factor = 0;
    me.mb_penalty_factor = 0;
    me.dia_size = 0;
    me.motion_est = FF_ME_EPZS;
    me.flags = 0;
    me.sub_flags = 0;
    me.mb_flags = 0;
    me.map_generation = 0;
    me.avctx_mv0_threshold = 0;
    me.avctx_last_predictor_count = 0;
    me.src[0][0] = 0;
    me.src_buf[0] = ny;
    me.refp[0][0] = 0;
    me.ref_buf[0] = ry;
    s.me = me;
    s.c.linesize = ls;
    s.c.uvlinesize = (w / 2) as isize;
    s.c.mb_x = 0;
    s.c.mb_y = 0;
    s.c.mb_width = 2;
    s.c.mb_height = 2;
    s.c.mb_stride = 3;
    s.c.b8_stride = 5;
    s.c.width = w as i32;
    s.c.height = h as i32;
    s.c.first_slice_line = 1;
    s.c.pict_type = 2; // P
    s.c.quarter_sample = 0;
    s.c.end_mb_y = 2;
    s.mpv_flags = 0;
    s.p_mv_table = vec![[0i16; 2]; 9];
    let mut p = [[0i32; 2]; 10];
    let mut last = vec![[0i16; 2]; 9];
    let mut mx = 0i32;
    let mut my = 0i32;
    let dmin = ff_epzs_motion_search(&mut s, &mut mx, &mut my, &mut p, 0, 0, &last, 1 << 16, 0, 16);
    assert_eq!(dmin, 0, "epzs dmin");
    assert_eq!(mx, 0, "epzs mx");
    assert_eq!(my, 0, "epzs my");
}

// ---------------------------------------------------------------------------
// Real ffmpeg / ffprobe
// ---------------------------------------------------------------------------

/// Walk `PATH` for `ffmpeg` / `ffprobe`, skipping any binary whose
/// `-version` mentions `rustmpeg` (the workspace CLI can shadow the system
/// one).  Returns the first real 9.1 binary found.
fn find_system_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        return Some(p.into());
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let p = dir.join(name);
            if !p.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&p).arg("-version").output() else {
                continue;
            };
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("rustmpeg") {
                continue;
            }
            if text.contains("9.1") {
                return Some(p);
            }
        }
    }
    None
}

/// The CLI cannot reach the internal ME functions, so this is a functional
/// smoke test: the real 9.1 `mpeg4` encoder/decoder round trip must
/// produce the expected number of frames and a non-empty picture.
#[test]
fn system_oracle() {
    let Some(ffmpeg) = find_system_ffmpeg() else {
        eprintln!("system_oracle: no real ffmpeg 9.1 on PATH, skipping");
        return;
    };
    eprintln!("system_oracle: using {}", ffmpeg.display());
    let dir = std::env::temp_dir().join(format!("rustmpeg_me_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let raw = dir.join("live.m4v");
    let out = Command::new(&ffmpeg)
        .args([
            "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25",
            "-frames:v", "3", "-c:v", "mpeg4",
            "-flags", "+bitexact", "-threads", "1",
            "-g", "1", "-bf", "0", "-q:v", "2",
            "-f", "m4v", "-y",
        ])
        .arg(&raw)
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(out.status.success(), "oracle ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
    let bytes = std::fs::read(&raw).expect("read oracle output");
    std::fs::remove_dir_all(&dir).ok();
    assert!(bytes.len() > 100, "oracle m4v too small: {}", bytes.len());
    // Decode it back with the real ffmpeg and check we get 3 frames.
    let dec = dir.join("dec.yuv");
    let out = Command::new(&ffmpeg)
        .args([
            "-hide_banner", "-loglevel", "error",
            "-i", &raw.to_string_lossy(),
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-y",
        ])
        .arg(&dec)
        .output()
        .expect("spawn oracle ffmpeg decode");
    assert!(out.status.success(), "oracle decode failed: {}", String::from_utf8_lossy(&out.stderr));
    let yuv = std::fs::read(&dec).expect("read decoded yuv");
    std::fs::remove_dir_all(&dir).ok();
    // 64x48 yuv420p = 64*48 + 2*(32*24) = 3072 + 1536 = 4608 bytes/frame.
    assert_eq!(yuv.len(), 4608 * 3, "decoded frame count");
}

// ---------------------------------------------------------------------------
// Scenario runner
// ---------------------------------------------------------------------------

thread_local! {
    static CASE_NO: std::cell::RefCell<usize> = const { std::cell::RefCell::new(0) };
}

#[derive(Default)]
struct Out {
    buf: String,
}
impl Out {
    fn begin(&mut self, label: &str) {
        let n = CASE_NO.with(|c| { let v = *c.borrow(); *c.borrow_mut() += 1; v });
        self.buf.push_str(&format!("case {n} {label}"));
    }
    fn kv(&mut self, k: &str, v: i64) {
        self.buf.push_str(&format!(" {k}={v}"));
    }
    fn hash(&mut self, k: &str, v: u64) {
        self.buf.push_str(&format!(" {k}={v:016x}"));
    }
    fn end(&mut self) {
        self.buf.push('\n');
    }
}

fn hash_mv_tab(t: &[[i16; 2]]) -> u64 {
    fnv_mv(t)
}

// ---------------------------------------------------------------------------
// Scenario: get_penalty_factor
// ---------------------------------------------------------------------------

fn run_penalty(h: &mut Harness, out: &mut Out) {
    let _ = h;
    let types = [
        FF_CMP_SAD, FF_CMP_SSE, FF_CMP_SATD, FF_CMP_DCT, FF_CMP_PSNR,
        FF_CMP_BIT, FF_CMP_RD, FF_CMP_VSAD, FF_CMP_VSSE, FF_CMP_NSSE,
        FF_CMP_W53, FF_CMP_W97, FF_CMP_DCTMAX, FF_CMP_DCT264, FF_CMP_MEDIAN_SAD,
        FF_CMP_CHROMA | FF_CMP_SAD,
    ];
    let lambdas = [(0, 0), (1, 1), (100, 200), (12345, 67890), (-5, -7)];
    for &t in &types {
        for &(lam, lam2) in &lambdas {
            let v = get_penalty_factor(lam, lam2, t);
            out.begin("penalty");
            out.kv("t", t as i64);
            out.kv("lam", lam as i64);
            out.kv("lam2", lam2 as i64);
            out.kv("v", v as i64);
            out.end();
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: update_map_generation
// ---------------------------------------------------------------------------

fn run_map_gen(h: &mut Harness, out: &mut Out) {
    let c = Cfg::default();
    h.setup(&c, false);
    for i in 0..4 {
        let g = update_map_generation(&mut h.s.me);
        out.begin("mapgen");
        out.kv("i", i);
        out.kv("g", g as i64);
        out.hash("map", fnv_u32(&h.s.me.map));
        out.end();
    }
    h.s.me.map_generation = 0xFFFF_FC00;
    for i in 0..4 {
        let g = update_map_generation(&mut h.s.me);
        out.begin("mapgenwrap");
        out.kv("i", i);
        out.kv("g", g as i64);
        out.hash("map", fnv_u32(&h.s.me.map));
        out.end();
    }
}

fn hash_i32_slice(t: &[i32]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &v in t {
        for b in 0..4 {
            h ^= u64::from((v as u32 >> (8 * b)) as u8);
            h = h.wrapping_mul(1_099_511_628_211);
        }
    }
    h
}

fn hash_u8_slice(t: &[u8]) -> u64 {
    fnv1a(t)
}

// ---------------------------------------------------------------------------
// Scenario: ff_me_init matrix
// ---------------------------------------------------------------------------

fn run_me_init(h: &mut Harness, out: &mut Out) {
    let codec_ids = [3i32, 12, 1, 205]; // H261, MPEG4, MPEG1VIDEO, SNOW
    let flag_sets = [0i32, AV_CODEC_FLAG_QPEL, AV_CODEC_FLAG_4MV, AV_CODEC_FLAG_INTERLACED_ME, AV_CODEC_FLAG_QPEL | AV_CODEC_FLAG_4MV];
    let cmp_sets = [
        [FF_CMP_SAD, FF_CMP_SAD, FF_CMP_SAD, FF_CMP_SAD],
        [FF_CMP_SSE, FF_CMP_SSE, FF_CMP_SSE, FF_CMP_SSE],
        [FF_CMP_SAD | FF_CMP_CHROMA, FF_CMP_SAD | FF_CMP_CHROMA, FF_CMP_SAD | FF_CMP_CHROMA, FF_CMP_SAD | FF_CMP_CHROMA],
        [FF_CMP_SSE, FF_CMP_SAD, FF_CMP_SATD, FF_CMP_NSSE],
        [FF_CMP_ZERO, FF_CMP_ZERO, FF_CMP_ZERO, FF_CMP_ZERO],
        [FF_CMP_DCT, FF_CMP_RD, FF_CMP_BIT, FF_CMP_PSNR],
    ];
    for (ci, &codec_id) in codec_ids.iter().enumerate() {
        for (fi, &flags) in flag_sets.iter().enumerate() {
            for (mi, &cmps) in cmp_sets.iter().enumerate() {
                let mut c = Cfg::default();
                c.codec_id = codec_id;
                c.flags = flags;
                c.me_cmp = cmps[0];
                c.me_sub_cmp = cmps[1];
                c.mb_cmp = cmps[2];
                c.me_pre_cmp = cmps[3];
                c.dia_size = fi as i32 - 1;
                c.pre_dia_size = mi as i32 - 2;
                h.setup(&c, false);
                let mut mx = 0i32;
                let mut my = 0i32;
                let mut p = [[0i32; 2]; 10];
                fill_pred(&mut p, 2, 1);
                let mut last = vec![[0i16; 2]; MV_LEN];
                fill_last_mv(&mut last, 1, 0);
                h.s.me.penalty_factor = 1;
                h.s.me.sub_penalty_factor = 1;
                h.s.me.mb_penalty_factor = 1;
                h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                get_limits(&mut h.s, 16 * c.mb_x, 16 * c.mb_y, false);
                let dmin = ff_epzs_motion_search(&mut h.s, &mut mx, &mut my, &mut p, 0, 0, &last, 1 << 16, 0, 16);
                let sub = h.s.me.sub_motion_search.unwrap();
                let subv = sub(&mut h.s, &mut mx, &mut my, dmin, 0, 0, 0, 16);
                h.sync_tables();
                out.begin("meinit");
                out.kv("ci", ci as i64);
                out.kv("fi", fi as i64);
                out.kv("mi", mi as i64);
                out.kv("ret", 0);
                out.kv("flags", h.s.me.flags as i64);
                out.kv("sub_flags", h.s.me.sub_flags as i64);
                out.kv("mb_flags", h.s.me.mb_flags as i64);
                out.kv("stride", h.s.me.stride as i64);
                out.kv("uvstride", h.s.me.uvstride as i64);
                out.kv("mx", mx as i64);
                out.kv("my", my as i64);
                out.kv("dmin", dmin as i64);
                out.kv("sub", subv as i64);
                out.hash("map", fnv_u32(&h.s.me.map));
                out.hash("score", hash_i32_slice(&h.s.me.score_map));
                out.hash("temp", fnv1a(&h.temp));
                out.end();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: ff_epzs_motion_search direct
// ---------------------------------------------------------------------------

fn epzs_case(h: &mut Harness, out: &mut Out, label: &str, c: &Cfg, extra: &[(&str, i64)]) {
    h.setup(c, false);
    let mut mx = 0i32;
    let mut my = 0i32;
    let mut p = [[0i32; 2]; 10];
    fill_pred(&mut p, c.pred_pattern, 1 + c.quarter_sample);
    let mut last = vec![[0i16; 2]; MV_LEN];
    fill_last_mv(&mut last, c.last_mv_pattern, 0);
    h.s.me.penalty_factor = 3;
    h.s.me.sub_penalty_factor = 5;
    h.s.me.mb_penalty_factor = 7;
    h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
    get_limits(&mut h.s, 16 * c.mb_x, 16 * c.mb_y, false);
    let dmin = ff_epzs_motion_search(&mut h.s, &mut mx, &mut my, &mut p, c.src_index, c.ref_index, &last, c.ref_mv_scale, c.size, c.h_param);
    h.sync_tables();
    out.begin(label);
    for (k, v) in extra {
        out.kv(k, *v);
    }
    out.kv("mx", mx as i64);
    out.kv("my", my as i64);
    out.kv("dmin", dmin as i64);
    out.hash("map", fnv_u32(&h.s.me.map));
    out.hash("score", hash_i32_slice(&h.s.me.score_map));
    out.hash("temp", fnv1a(&h.temp));
    out.end();
}

fn run_epzs(h: &mut Harness, out: &mut Out) {
    let dias = [-4i32, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 256, 257, 512, 513, 768, 769, 1024, 1025];
    for &dia in &dias {
        for qs in 0..2 {
            let mut c = Cfg::default();
            c.dia_size = dia;
            c.quarter_sample = qs;
            c.mv_penalty_pattern = 2;
            c.pred_pattern = 2;
            c.last_mv_pattern = 1;
            c.mb_x = 1;
            c.mb_y = 1;
            epzs_case(h, out, "epzs", &c, &[("dia", dia as i64), ("qs", qs)]);
        }
    }
    for chroma in 0..2 {
        for sz in 0..3 {
            let mut c = Cfg::default();
            c.flags = if chroma != 0 { FLAG_CHROMA } else { 0 };
            c.dia_size = 2;
            c.mv_penalty_pattern = 2;
            c.pred_pattern = 2;
            c.last_mv_pattern = 1;
            c.mb_x = 1;
            c.mb_y = 1;
            let sizes = [(0i32, 16i32), (1, 8), (2, 8)];
            c.size = sizes[sz].0;
            c.h_param = sizes[sz].1;
            epzs_case(h, out, "epzs_sz", &c, &[("chroma", chroma), ("sz", sz)]);
        }
    }
    for refi in 0..3 {
        for srci in 0..3 {
            for umv in 0..2 {
                let mut c = Cfg::default();
                c.dia_size = 1;
                c.mv_penalty_pattern = 2;
                c.pred_pattern = 2;
                c.last_mv_pattern = 1;
                c.mb_x = 1;
                c.mb_y = 1;
                c.unrestricted_mv = umv;
                c.src_index = srci;
                c.ref_index = refi;
                epzs_case(h, out, "epzs_refsrc", &c, &[("ref", refi), ("src", srci), ("umv", umv)]);
            }
        }
    }
    for mr in 0..3 {
        for fsl in 0..2 {
            for mv0 in 0..2 {
                for lpc in 0..3 {
                    let mut c = Cfg::default();
                    c.dia_size = 2;
                    c.mv_penalty_pattern = 2;
                    c.pred_pattern = 2;
                    c.last_mv_pattern = 1;
                    c.mb_x = 1;
                    c.mb_y = 1;
                    c.me_range = [0i32, 16, 64][mr];
                    c.first_slice_line = fsl;
                    c.mv0_threshold = mv0;
                    c.last_predictor_count = lpc;
                    epzs_case(h, out, "epzs_param", &c, &[("mr", mr), ("fsl", fsl), ("mv0", mv0), ("lpc", lpc)]);
                }
            }
        }
    }
    for pp in 0..2 {
        for pf in 0..3 {
            for scale in 0..3 {
                let mut c = Cfg::default();
                c.dia_size = 2;
                c.mv_penalty_pattern = 2;
                c.pred_pattern = 2;
                c.last_mv_pattern = 1;
                c.mb_x = 1;
                c.mb_y = 1;
                c.pict_type = if pp != 0 { 3 } else { 2 }; // B : P
                c.ref_mv_scale = [1i32 << 16, 1 << 15, 1000][scale];
                h.setup(&c, false);
                let mut mx = 0i32;
                let mut my = 0i32;
                let mut p = [[0i32; 2]; 10];
                fill_pred(&mut p, c.pred_pattern, 1);
                let mut last = vec![[0i16; 2]; MV_LEN];
                fill_last_mv(&mut last, c.last_mv_pattern, 0);
                h.s.me.penalty_factor = [0i32, 3, 100][pf];
                h.s.me.sub_penalty_factor = 5;
                h.s.me.mb_penalty_factor = 7;
                h.s.me.pre_penalty_factor = 11;
                h.s.me.pre_pass = pp;
                h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                get_limits(&mut h.s, 16 * c.mb_x, 16 * c.mb_y, false);
                let dmin = ff_epzs_motion_search(&mut h.s, &mut mx, &mut my, &mut p, 0, 0, &last, c.ref_mv_scale, 0, 16);
                h.sync_tables();
                out.begin("epzs_pre");
                out.kv("pp", pp);
                out.kv("pf", pf);
                out.kv("scale", scale);
                out.kv("mx", mx as i64);
                out.kv("my", my as i64);
                out.kv("dmin", dmin as i64);
                out.hash("map", fnv_u32(&h.s.me.map));
                out.hash("score", hash_i32_slice(&h.s.me.score_map));
                out.end();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: sub_motion_search direct
// ---------------------------------------------------------------------------

fn run_sub_motion(h: &mut Harness, out: &mut Out) {
    for qs in 0..2 {
        for sz in 0..2 {
            for dia in 0..3 {
                let mut c = Cfg::default();
                c.quarter_sample = qs;
                c.flags = AV_CODEC_FLAG_QPEL; // qpel_put must be installed
                c.dia_size = [0i32, 1, 2][dia];
                c.mv_penalty_pattern = 2;
                c.pred_pattern = 2;
                c.last_mv_pattern = 1;
                c.mb_x = 1;
                c.mb_y = 1;
                h.setup(&c, false);
                let mut mx = 1i32;
                let mut my = 1i32;
                let mut p = [[0i32; 2]; 10];
                fill_pred(&mut p, c.pred_pattern, 1 + qs);
                let mut last = vec![[0i16; 2]; MV_LEN];
                fill_last_mv(&mut last, c.last_mv_pattern, 0);
                h.s.me.penalty_factor = 3;
                h.s.me.sub_penalty_factor = 5;
                h.s.me.mb_penalty_factor = 7;
                h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                get_limits(&mut h.s, 16 * c.mb_x, 16 * c.mb_y, false);
                let dmin = ff_epzs_motion_search(&mut h.s, &mut mx, &mut my, &mut p, 0, 0, &last, 1 << 16, 0, 16);
                let mut mx2 = mx; let mut my2 = my;
                let d1 = sad_hpel_motion_search(&mut h.s, &mut mx2, &mut my2, dmin, 0, 0, 0, 16);
                let mut mx3 = mx; let mut my3 = my;
                let d2 = hpel_motion_search(&mut h.s, &mut mx3, &mut my3, dmin, 0, 0, 0, 16);
                let mut mx4 = mx; let mut my4 = my;
                let d3 = qpel_motion_search(&mut h.s, &mut mx4, &mut my4, dmin, 0, 0, 0, 16);
                let mut mx5 = mx; let mut my5 = my;
                let d4 = no_sub_motion_search(&mut h.s, &mut mx5, &mut my5, dmin, 0, 0, 0, 16);
                h.sync_tables();
                out.begin("submotion");
                out.kv("qs", qs);
                out.kv("sz", sz);
                out.kv("dia", dia);
                out.kv("mx", mx as i64);
                out.kv("my", my as i64);
                out.kv("dmin", dmin as i64);
                out.kv("d1", d1 as i64); out.kv("mx1", mx2 as i64); out.kv("my1", my2 as i64);
                out.kv("d2", d2 as i64); out.kv("mx2", mx3 as i64); out.kv("my2", my3 as i64);
                out.kv("d3", d3 as i64); out.kv("mx3", mx4 as i64); out.kv("my3", my4 as i64);
                out.kv("d4", d4 as i64); out.kv("mx4", mx5 as i64); out.kv("my4", my5 as i64);
                out.hash("map", fnv_u32(&h.s.me.map));
                out.hash("score", hash_i32_slice(&h.s.me.score_map));
                out.hash("temp", fnv1a(&h.temp));
                out.end();
            }
        }
    }
    for qs in 0..2 {
        let mut c = Cfg::default();
        c.quarter_sample = qs;
        c.dia_size = 1;
        c.mv_penalty_pattern = 2;
        c.mb_x = 1;
        c.mb_y = 1;
        h.setup(&c, false);
        let mut mx = 3i32;
        let mut my = -2i32;
        h.s.me.skip = 1;
        h.s.me.penalty_factor = 3;
        h.s.me.sub_penalty_factor = 5;
        h.s.me.mb_penalty_factor = 7;
        h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
        get_limits(&mut h.s, 16, 16, false);
        let d1 = sad_hpel_motion_search(&mut h.s, &mut mx, &mut my, 1234, 0, 0, 0, 16);
        let d2 = hpel_motion_search(&mut h.s, &mut mx, &mut my, 1234, 0, 0, 0, 16);
        let d3 = qpel_motion_search(&mut h.s, &mut mx, &mut my, 1234, 0, 0, 0, 16);
        let d4 = no_sub_motion_search(&mut h.s, &mut mx, &mut my, 1234, 0, 0, 0, 16);
        h.sync_tables();
        out.begin("subskip");
        out.kv("qs", qs);
        out.kv("d1", d1 as i64); out.kv("d2", d2 as i64); out.kv("d3", d3 as i64); out.kv("d4", d4 as i64);
        out.kv("mx", mx as i64); out.kv("my", my as i64);
        out.end();
    }
}

// ---------------------------------------------------------------------------
// Scenario: cmp family direct
// ---------------------------------------------------------------------------

fn run_cmp(h: &mut Harness, out: &mut Out) {
    for qs in 0..2 {
        for mvtype in 0..2 {
            for flags in 0..4 {
                let mut c = Cfg::default();
                c.quarter_sample = qs;
                c.mv_type = mvtype;
                c.mv_penalty_pattern = 2;
                c.mb_x = 1;
                c.mb_y = 1;
                c.flags = (if flags & 1 != 0 { FLAG_DIRECT } else { 0 }) | (if flags & 2 != 0 { FLAG_CHROMA } else { 0 });
                h.setup(&c, false);
                h.s.c.mv_type = if mvtype != 0 { MV_TYPE_8X8 } else { MV_TYPE_16X16 };
                h.s.c.pp_time = 2;
                h.s.c.pb_time = 1;
                for i in 0..4 {
                    h.s.me.co_located_mv[i] = [(i as i32 * 3 - 2) << (1 + qs), (i as i32 * 5 - 3) << (1 + qs)];
                    h.s.me.direct_basis_mv[i] = [(i as i32 * 7 - 1) << (1 + qs), (i as i32 * 11 - 4) << (1 + qs)];
                }
                h.s.me.penalty_factor = 3;
                h.s.me.sub_penalty_factor = 5;
                h.s.me.mb_penalty_factor = 7;
                h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                get_limits(&mut h.s, 16, 16, false);
                let src_off = [h.ny.org, h.nu.org, h.nv.org];
                let ref_off = [h.ry.org, h.ru.org, h.rv.org];
                let ref2_off = [h.ry2.org, h.ru2.org, h.rv2.org];
                init_ref(&mut h.s.me, src_off, ref_off, ref2_off, 16, 16, 2);
                let cmpf = h.s.me.me_cmp[0].unwrap();
                let chromaf = h.s.me.me_cmp[1].unwrap();
                let v = cmp(&mut h.s, 0, 0, 0, 0, 0, 16, 0, 0, cmpf, chromaf, h.s.me.flags);
                h.sync_tables();
                out.begin("cmp");
                out.kv("qs", qs);
                out.kv("mvtype", mvtype);
                out.kv("flags", flags);
                out.kv("v", v as i64);
                out.hash("temp", fnv1a(&h.temp));
                out.end();
            }
        }
    }
    for qs in 0..2 {
        for subx in 0..2 {
            for suby in 0..2 {
                let mut c = Cfg::default();
                c.quarter_sample = qs;
                c.flags = AV_CODEC_FLAG_QPEL;
                c.mv_penalty_pattern = 2;
                c.mb_x = 1;
                c.mb_y = 1;
                h.setup(&c, false);
                h.s.me.penalty_factor = 3;
                h.s.me.sub_penalty_factor = 5;
                h.s.me.mb_penalty_factor = 7;
                h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                get_limits(&mut h.s, 16, 16, false);
                let src_off = [h.ny.org, h.nu.org, h.nv.org];
                let ref_off = [h.ry.org, h.ru.org, h.rv.org];
                let ref2_off = [h.ry2.org, h.ru2.org, h.rv2.org];
                init_ref(&mut h.s.me, src_off, ref_off, ref2_off, 16, 16, 0);
                let cmpf = h.s.me.me_cmp[0].unwrap();
                let chromaf = h.s.me.me_cmp[1].unwrap();
                let v = cmp(&mut h.s, 0, 0, subx, suby, 0, 16, 0, 0, cmpf, chromaf, 0);
                let v2 = cmp_hpel(&mut h.s, 0, 0, subx, suby, 0, 16, 0, 0, cmpf, chromaf, 0);
                let v3 = cmp_qpel(&mut h.s, 0, 0, subx, suby, 0, 16, 0, 0, cmpf, chromaf, 0);
                h.sync_tables();
                out.begin("cmpsub");
                out.kv("qs", qs);
                out.kv("subx", subx);
                out.kv("suby", suby);
                out.kv("v", v as i64);
                out.kv("v2", v2 as i64);
                out.kv("v3", v3 as i64);
                out.hash("temp", fnv1a(&h.temp));
                out.end();
            }
        }
    }
    for qs in 0..2 {
        for mvtype in 0..2 {
            let mut c = Cfg::default();
            c.quarter_sample = qs;
            c.mv_type = mvtype;
            c.mv_penalty_pattern = 2;
            c.mb_x = 1;
            c.mb_y = 1;
            c.flags = FLAG_DIRECT | (if qs != 0 { AV_CODEC_FLAG_QPEL } else { 0 });
            h.setup(&c, false);
            h.s.c.mv_type = if mvtype != 0 { MV_TYPE_8X8 } else { MV_TYPE_16X16 };
            h.s.c.pp_time = 2;
            h.s.c.pb_time = 1;
            for i in 0..4 {
                h.s.me.co_located_mv[i] = [(i as i32 * 3 - 2) << (1 + qs), (i as i32 * 5 - 3) << (1 + qs)];
                h.s.me.direct_basis_mv[i] = [(i as i32 * 7 - 1) << (1 + qs), (i as i32 * 11 - 4) << (1 + qs)];
            }
            h.s.me.penalty_factor = 3;
            h.s.me.sub_penalty_factor = 5;
            h.s.me.mb_penalty_factor = 7;
            h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
            get_limits(&mut h.s, 16, 16, false);
            let src_off = [h.ny.org, h.nu.org, h.nv.org];
            let ref_off = [h.ry.org, h.ru.org, h.rv.org];
            let ref2_off = [h.ry2.org, h.ru2.org, h.rv2.org];
            init_ref(&mut h.s.me, src_off, ref_off, ref2_off, 16, 16, 2);
            let cmpf = h.s.me.me_cmp[0].unwrap();
            let chromaf = h.s.me.me_cmp[1].unwrap();
            let v = cmp_direct_inline(&mut h.s, 0, 0, 0, 0, 0, 16, 0, 0, cmpf, chromaf, qs);
            h.sync_tables();
            out.begin("cmpdirect");
            out.kv("qs", qs);
            out.kv("mvtype", mvtype);
            out.kv("v", v as i64);
            out.hash("temp", fnv1a(&h.temp));
            out.end();
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: init_ref / get_limits / set_p_mv_tables / init_mv4_ref
// ---------------------------------------------------------------------------

fn run_init(h: &mut Harness, out: &mut Out) {
    for ri in 0..3 {
        let mut c = Cfg::default();
        c.mb_x = 1;
        c.mb_y = 1;
        h.setup(&c, false);
        let src_off = [h.ny.org, h.nu.org, h.nv.org];
        let ref_off = [h.ry.org, h.ru.org, h.rv.org];
        let ref2_off = [h.ry2.org, h.ru2.org, h.rv2.org];
        init_ref(&mut h.s.me, src_off, ref_off, ref2_off, 32, 32, ri);
        out.begin("initref");
        out.kv("ri", ri);
        for i in 0..3 {
            out.kv("src", (h.s.me.src[0][i] as i64) - (h.ny.buf.as_ptr() as i64));
            out.kv("ref", (h.s.me.refp[0][i] as i64) - (h.ry.buf.as_ptr() as i64));
            out.kv("ref2", (h.s.me.refp[2][i] as i64) - (h.ry2.buf.as_ptr() as i64));
        }
        out.end();
    }
    for umv in 0..2 {
        for of in 0..3 {
            for qs in 0..2 {
                for mr in 0..3 {
                    let mut c = Cfg::default();
                    c.unrestricted_mv = umv;
                    c.out_format = [FMT_H263, FMT_H261, FMT_MPEG1][of];
                    c.quarter_sample = qs;
                    c.me_range = [0i32, 16, 64][mr];
                    c.mb_x = 1;
                    c.mb_y = 1;
                    h.setup(&c, false);
                    get_limits(&mut h.s, 16, 16, false);
                    out.begin("getlimits");
                    out.kv("umv", umv);
                    out.kv("of", of);
                    out.kv("qs", qs);
                    out.kv("mr", mr);
                    out.kv("xmin", h.s.me.xmin as i64);
                    out.kv("xmax", h.s.me.xmax as i64);
                    out.kv("ymin", h.s.me.ymin as i64);
                    out.kv("ymax", h.s.me.ymax as i64);
                    out.end();
                }
            }
        }
    }
    for mv4 in 0..2 {
        let mut c = Cfg::default();
        c.mb_x = 1;
        c.mb_y = 1;
        h.setup(&c, false);
        set_p_mv_tables(&mut h.s, 5, -7, mv4 != 0);
        init_mv4_ref(&mut h.s.me);
        init_interlaced_ref(&mut h.s, 0);
        init_interlaced_ref(&mut h.s, 2);
        h.sync_tables();
        out.begin("setpmv");
        out.kv("mv4", mv4);
        out.kv("pmv0", h.p_mv[MB_STRIDE as usize + 1][0] as i64);
        out.kv("pmv1", h.p_mv[MB_STRIDE as usize + 1][1] as i64);
        out.hash("mvtab", hash_mv_tab(&h.mv_tab));
        out.kv("ref1", (h.s.me.refp[1][0] as i64) - (h.ry.buf.as_ptr() as i64));
        out.kv("ref2", (h.s.me.refp[2][0] as i64) - (h.ry.buf.as_ptr() as i64));
        out.kv("ref3", (h.s.me.refp[3][0] as i64) - (h.ry.buf.as_ptr() as i64));
        out.kv("src1", (h.s.me.src[1][0] as i64) - (h.ny.buf.as_ptr() as i64));
        out.end();
    }
}

// ---------------------------------------------------------------------------
// Scenario: ff_estimate_p_frame_motion
// ---------------------------------------------------------------------------

fn run_estimate_p(h: &mut Harness, out: &mut Out) {
    let flag_sets = [0i32, AV_CODEC_FLAG_4MV, AV_CODEC_FLAG_INTERLACED_ME, AV_CODEC_FLAG_4MV | AV_CODEC_FLAG_INTERLACED_ME, AV_CODEC_FLAG_QPEL];
    let codec_ids = [12i32, 1, 3]; // MPEG4, MPEG1VIDEO, H261
    for (fi, &flags) in flag_sets.iter().enumerate() {
        for (ci, &codec_id) in codec_ids.iter().enumerate() {
            for md in 0..2 {
                for qs in 0..2 {
                    let mut c = Cfg::default();
                    c.flags = flags;
                    c.codec_id = codec_id;
                    c.mb_decision = if md != 0 { 2 } else { FF_MB_DECISION_SIMPLE }; // RD : SIMPLE
                    c.quarter_sample = qs;
                    c.mv_penalty_pattern = 2;
                    c.mb_x = 1;
                    c.mb_y = 1;
                    c.lambda = 100;
                    c.lambda2 = 1000;
                    c.qscale = 2;
                    c.intra_penalty = 0;
                    c.mpv_flags = if md != 0 { FF_MPV_FLAG_MV0 } else { 0 };
                    c.pict_type = 2; // P
                    c.f_code = 1;
                    h.setup(&c, true);
                    let n = MB_STRIDE as usize * MBH as usize;
                    for i in 0..MV_LEN {
                        h.mv_tab[i] = [((i as i32 * 3) % 9 - 4) as i16, ((i as i32 * 5) % 9 - 4) as i16];
                    }
                    for i in 0..n {
                        h.mb_type_tbl[i] = if i % 3 == 0 { 0 } else { CANDIDATE_MB_TYPE_INTER };
                    }
                    // re-wire the pictures with the seeded tables
                    h.reseed_pics();
                    h.s.me.penalty_factor = 3;
                    h.s.me.sub_penalty_factor = 5;
                    h.s.me.mb_penalty_factor = 7;
                    h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                    ff_estimate_p_frame_motion(&mut h.s, c.mb_x, c.mb_y);
                    h.sync_tables();
                    let xy = (h.s.c.mb_stride * c.mb_y + c.mb_x) as usize;
                    out.begin("estp");
                    out.kv("fi", fi as i64);
                    out.kv("ci", ci as i64);
                    out.kv("md", md);
                    out.kv("qs", qs);
                    out.kv("mb_type", h.s.mb_type[xy] as i64);
                    out.kv("mb_var", h.s.mb_var[xy] as i64);
                    out.kv("mc_mb_var", h.s.mc_mb_var[xy] as i64);
                    out.kv("mb_mean", h.s.mb_mean[xy] as i64);
                    out.kv("scene", h.s.me.scene_change_score as i64);
                    out.kv("mb_var_sum", h.s.me.mb_var_sum_temp);
                    out.kv("mc_mb_var_sum", h.s.me.mc_mb_var_sum_temp);
                    out.kv("cur_mb_type", h.cur_mb_type(xy as isize) as i64);
                    out.hash("pmv", hash_mv_tab(&h.p_mv));
                    out.hash("mvtab", hash_mv_tab(&h.mv_tab));
                    out.hash("mbtype", fnv_u32(&h.mb_type_tbl));
                    out.hash("mbvar", fnv_u16(&h.mb_var));
                    out.hash("mcmbvar", fnv_u16(&h.mc_mb_var));
                    out.hash("mbmean", fnv1a(&h.mb_mean));
                    out.hash("temp", fnv1a(&h.temp));
                    out.hash("scratch", fnv1a(&h.scratch));
                    out.hash("map", fnv_u32(&h.s.me.map));
                    out.hash("score", hash_i32_slice(&h.s.me.score_map));
                    out.end();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: ff_pre_estimate_p_frame_motion
// ---------------------------------------------------------------------------

fn run_pre_estimate_p(h: &mut Harness, out: &mut Out) {
    for qs in 0..2 {
        for fsl in 0..2 {
            let mut c = Cfg::default();
            c.quarter_sample = qs;
            c.first_slice_line = fsl;
            c.mv_penalty_pattern = 2;
            c.mb_x = 1;
            c.mb_y = 1;
            c.f_code = 1;
            h.setup(&c, true);
            let n = MB_STRIDE as usize * MBH as usize;
            for i in 0..n {
                h.p_mv[i] = [((i as i32 * 3) % 9 - 4) as i16, ((i as i32 * 5) % 9 - 4) as i16];
            }
            h.s.p_mv_table = h.p_mv.clone();
            h.s.me.penalty_factor = 3;
            h.s.me.sub_penalty_factor = 5;
            h.s.me.mb_penalty_factor = 7;
            h.s.me.pre_penalty_factor = 11;
            h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
            let dmin = ff_pre_estimate_p_frame_motion(&mut h.s, c.mb_x, c.mb_y);
            h.sync_tables();
            let xy = (c.mb_y * h.s.c.mb_stride + c.mb_x) as usize;
            out.begin("preestp");
            out.kv("qs", qs);
            out.kv("fsl", fsl);
            out.kv("dmin", dmin as i64);
            out.kv("pmv0", h.p_mv[xy][0] as i64);
            out.kv("pmv1", h.p_mv[xy][1] as i64);
            out.hash("pmv", hash_mv_tab(&h.p_mv));
            out.hash("map", fnv_u32(&h.s.me.map));
            out.hash("score", hash_i32_slice(&h.s.me.score_map));
            out.hash("temp", fnv1a(&h.temp));
            out.end();
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario: ff_estimate_b_frame_motion
// ---------------------------------------------------------------------------

fn run_estimate_b(h: &mut Harness, out: &mut Out) {
    let bidir = [0i32, 1, 2, 3, 4];
    for (bi, &br) in bidir.iter().enumerate() {
        for mpeg4 in 0..2 {
            for skip in 0..2 {
                for ilace in 0..2 {
                    let mut c = Cfg::default();
                    c.codec_id = if mpeg4 != 0 { 12 } else { 1 }; // MPEG4 : MPEG1VIDEO
                    c.bidir_refine = br;
                    c.flags = if ilace != 0 { AV_CODEC_FLAG_INTERLACED_ME } else { 0 };
                    c.mv_penalty_pattern = 2;
                    c.mb_x = 1;
                    c.mb_y = 1;
                    c.pict_type = 3; // B
                    c.f_code = 1;
                    c.b_code = 1;
                    c.pp_time = 2;
                    c.pb_time = 1;
                    c.lambda = 100;
                    c.lambda2 = 1000;
                    c.qscale = 2;
                    c.mpv_flags = FF_MPV_FLAG_MV0;
                    c.mb_decision = 2; // RD
                    h.setup(&c, true);
                    let n = MB_STRIDE as usize * MBH as usize;
                    let xy = c.mb_y * h.s.c.mb_stride + c.mb_x;
                    for i in 0..MV_LEN {
                        h.mv_tab[i] = [((i as i32 * 3) % 9 - 4) as i16, ((i as i32 * 5) % 9 - 4) as i16];
                    }
                    for i in 0..n {
                        h.mb_type_tbl2[i] = if i % 3 == 0 { 0 } else { CANDIDATE_MB_TYPE_INTER };
                        h.mbskip_tbl2[i] = if skip != 0 && i == xy as usize { 1 } else { 0 };
                        h.b_forw[i] = [((i as i32 * 7) % 11 - 5) as i16, ((i as i32 * 11) % 11 - 5) as i16];
                        h.b_back[i] = [((i as i32 * 13) % 11 - 5) as i16, ((i as i32 * 17) % 11 - 5) as i16];
                    }
                    h.reseed_pics();
                    h.s.b_forw_mv_table = h.b_forw.clone();
                    h.s.b_back_mv_table = h.b_back.clone();
                    h.s.me.penalty_factor = 3;
                    h.s.me.sub_penalty_factor = 5;
                    h.s.me.mb_penalty_factor = 7;
                    h.s.me.current_mv_penalty = h.s.me.mv_penalty[1].to_vec();
                    ff_estimate_b_frame_motion(&mut h.s, c.mb_x, c.mb_y);
                    h.sync_tables();
                    let xyu = xy as usize;
                    out.begin("estb");
                    out.kv("bi", bi as i64);
                    out.kv("mpeg4", mpeg4);
                    out.kv("skip", skip);
                    out.kv("ilace", ilace);
                    out.kv("mb_type", h.s.mb_type[xyu] as i64);
                    out.kv("mc_mb_var", h.s.mc_mb_var[xyu] as i64);
                    out.kv("mc_mb_var_sum", h.s.me.mc_mb_var_sum_temp);
                    out.hash("bforw", hash_mv_tab(&h.b_forw));
                    out.hash("bback", hash_mv_tab(&h.b_back));
                    out.hash("bbidirforw", hash_mv_tab(&h.b_bidir_forw));
                    out.hash("bbidirback", hash_mv_tab(&h.b_bidir_back));
                    out.hash("bdirect", hash_mv_tab(&h.b_direct));
                    out.hash("mvtab", hash_mv_tab(&h.mv_tab));
                    out.hash("mbtype", fnv_u32(&h.mb_type_tbl));
                    out.hash("temp", fnv1a(&h.temp));
                    out.hash("scratch", fnv1a(&h.scratch));
                    out.hash("map", fnv_u32(&h.s.me.map));
                    out.hash("score", hash_i32_slice(&h.s.me.score_map));
                    out.end();
                }
            }
        }
    }
}
