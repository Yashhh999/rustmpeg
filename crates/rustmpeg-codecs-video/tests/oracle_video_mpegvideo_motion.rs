//! Oracle tests for `libavcodec/mpegvideo_motion.c` (`FFmpeg release/9.1`).
//!
//! # Oracles
//!
//! The motion-compensation dispatch (`hpel_motion`, `mpeg_motion_internal`,
//! `qpel_motion`, `chroma_4mv_motion`, `put_obmc`, `obmc_motion`,
//! `apply_obmc`, `apply_8x8`, `mpv_motion_internal`, `ff_mpv_motion`) is an
//! internal building block: the `ffmpeg` / `ffprobe` CLI exposes no surface
//! that calls it directly.  The bit-exact differential oracle is therefore a
//! gcc-compiled C harness that `#include`s the **verbatim** release/9.1
//! `libavcodec/mpegvideo_motion.c` with only `config_components.h`,
//! `libavutil/{avassert,internal,mem_internal,rational}.h`, `avcodec.h`,
//! `h261.h`, `h263.h`, `mpegutils.h`, `mpegvideo.h`, `mpeg4videodec.h`,
//! `qpeldsp.h`, `wmv2dec.h` stubbed (the same convention as
//! `rustmpeg-codec-core/tests/oracle_core9.rs` and
//! `oracle_video_mpeg4videodsp.rs`).
//!
//! The harness installs deterministic, source-offset-sensitive pixel
//! callbacks (each XORs the source block with a unique op id and folds the
//! extra half-pel row/column into `block[0]`), so comparing the whole
//! destination buffer (sentinel `0xA5` padding included) checks both the MC
//! dispatch arithmetic and the data flow.  The 6500-case transcript is
//! embedded as [`TRANSCRIPT`] (file `mpegvideo_motion_transcript.txt`).
//!
//! # Regenerating
//!
//! The C harness is a small directory of stub headers (`config_components.h`,
//! `libavutil/{avassert,internal,mem_internal,rational}.h`, `avcodec.h`,
//! `h261.h`, `h263.h`, `mpegutils.h`, `mpegvideo.h`, `mpeg4videodec.h`,
//! `qpeldsp.h`, `wmv2dec.h`) plus a `harness.c` that `#include`s the verbatim
//! `mpegvideo_motion.c` and the deterministic pixel callbacks (the
//! `DEF_HPEL` / `DEF_QPEL` macros below are the Rust mirror of the C
//! `pel_ops.h`).  Build and run:
//!
//! ```text
//! curl -o mpegvideo_motion.c \
//!   https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/mpegvideo_motion.c
//! gcc -O2 -fwrapv -I stubs -I . -o harness.exe harness.c
//! ./harness.exe > transcript.txt
//! ```
//!
//! then replace `mpegvideo_motion_transcript.txt` with `transcript.txt`.
//!
//! # Real ffmpeg / ffprobe
//!
//! [`system_oracle`] walks `PATH` for `ffmpeg` / `ffprobe`, skips any
//! binary whose `-version` mentions `rustmpeg` (the workspace's own CLI can
//! shadow the system one), and uses the real 9.1 build for a functional
//! MPEG-1 encode/decode smoke test.  The CLI cannot reach the internal MC
//! functions, so the bit-exact oracle is the C harness above.
//!
//! # Inline hex fixtures
//!
//! [`zero_mv_copy_hex`] and [`half_pel_hex`] embed small reference /
//! destination buffers as hex and check the byte-exact output of
//! [`ff_mpv_motion`] / [`hpel_motion`] for hand-computable cases.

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
    clippy::needless_late_init
)]

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codec_core::avcodec::{
    AV_CODEC_FLAG_GRAY, FF_BUG_HPEL_CHROMA, FF_BUG_IEDGE, FF_BUG_QPEL_CHROMA, FF_BUG_QPEL_CHROMA2,
};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H261, AV_CODEC_ID_MPEG1VIDEO};
use rustmpeg_codec_core::hpeldsp::{HpelDSPContext, OpPixelsFunc};
use rustmpeg_codec_core::qpeldsp::{QpelDSPContext, QpelMcFunc};
use rustmpeg_codec_core::videodsp::VideoDSPContext;
use rustmpeg_codecs_video::mpegvideo_motion::{
    ff_mpv_motion, hpel_motion, put_obmc, MpegEncContext, OutputFormat, PICT_FRAME,
    PICT_TOP_FIELD, MV_TYPE_16X16, MV_TYPE_16X8, MV_TYPE_8X8, MV_TYPE_DMV, MV_TYPE_FIELD,
    ScratchpadContext,
};

/// The 6500-case digest transcript produced by the C harness.
const TRANSCRIPT: &str = include_str!("mpegvideo_motion_transcript.txt");

// ---------------------------------------------------------------------------
// Deterministic pixel callbacks (mirrors c-harness/pel_ops.h exactly)
// ---------------------------------------------------------------------------

macro_rules! def_hpel {
    ($name:ident, $w:expr, $avg:expr, $opid:expr) => {
        fn $name(block: &mut [u8], pixels: &[u8], ls: isize, h: i32) {
            for i in 0..h {
                for x in 0..$w {
                    let off = i as isize * ls + x as isize;
                    let mut v = pixels[off as usize] ^ $opid;
                    if $avg {
                        v = ((u32::from(block[off as usize]) + u32::from(v) + 1) >> 1) as u8;
                    }
                    block[off as usize] = v;
                }
            }
            let mut extra = 0u8;
            for i in 0..h {
                extra = extra.wrapping_add(pixels[(i as isize * ls + $w as isize) as usize]);
            }
            for x in 0..$w {
                extra = extra.wrapping_add(pixels[(h as isize * ls + x as isize) as usize]);
            }
            block[0] ^= extra;
        }
    };
}

macro_rules! def_qpel {
    ($name:ident, $w:expr, $h:expr, $avg:expr, $opid:expr) => {
        fn $name(dst: &mut [u8], src: &[u8], ls: isize) {
            for i in 0..$h {
                for x in 0..$w {
                    let off = i as isize * ls + x as isize;
                    let mut v = src[off as usize] ^ $opid;
                    if $avg {
                        v = ((u32::from(dst[off as usize]) + u32::from(v) + 1) >> 1) as u8;
                    }
                    dst[off as usize] = v;
                }
            }
            let mut extra = 0u8;
            for i in 0..$h {
                extra = extra.wrapping_add(src[(i as isize * ls + $w as isize) as usize]);
            }
            for x in 0..$w {
                extra = extra.wrapping_add(src[($h as isize * ls + x as isize) as usize]);
            }
            dst[0] ^= extra;
        }
    };
}

def_hpel!(put16_0, 16, false, 1u8);
def_hpel!(put16_1, 16, false, 2u8);
def_hpel!(put16_2, 16, false, 3u8);
def_hpel!(put16_3, 16, false, 4u8);
def_hpel!(avg16_0, 16, true, 5u8);
def_hpel!(avg16_1, 16, true, 6u8);
def_hpel!(avg16_2, 16, true, 7u8);
def_hpel!(avg16_3, 16, true, 8u8);
def_hpel!(put8_0, 8, false, 9u8);
def_hpel!(put8_1, 8, false, 10u8);
def_hpel!(put8_2, 8, false, 11u8);
def_hpel!(put8_3, 8, false, 12u8);
def_hpel!(avg8_0, 8, true, 13u8);
def_hpel!(avg8_1, 8, true, 14u8);
def_hpel!(avg8_2, 8, true, 15u8);
def_hpel!(avg8_3, 8, true, 16u8);

def_qpel!(qput16_0, 16, 16, false, 17u8);
def_qpel!(qput16_1, 16, 16, false, 18u8);
def_qpel!(qput16_2, 16, 16, false, 19u8);
def_qpel!(qput16_3, 16, 16, false, 20u8);
def_qpel!(qput16_4, 16, 16, false, 21u8);
def_qpel!(qput16_5, 16, 16, false, 22u8);
def_qpel!(qput16_6, 16, 16, false, 23u8);
def_qpel!(qput16_7, 16, 16, false, 24u8);
def_qpel!(qput16_8, 16, 16, false, 25u8);
def_qpel!(qput16_9, 16, 16, false, 26u8);
def_qpel!(qput16_10, 16, 16, false, 27u8);
def_qpel!(qput16_11, 16, 16, false, 28u8);
def_qpel!(qput16_12, 16, 16, false, 29u8);
def_qpel!(qput16_13, 16, 16, false, 30u8);
def_qpel!(qput16_14, 16, 16, false, 31u8);
def_qpel!(qput16_15, 16, 16, false, 32u8);
def_qpel!(qavg16_0, 16, 16, true, 33u8);
def_qpel!(qavg16_1, 16, 16, true, 34u8);
def_qpel!(qavg16_2, 16, 16, true, 35u8);
def_qpel!(qavg16_3, 16, 16, true, 36u8);
def_qpel!(qavg16_4, 16, 16, true, 37u8);
def_qpel!(qavg16_5, 16, 16, true, 38u8);
def_qpel!(qavg16_6, 16, 16, true, 39u8);
def_qpel!(qavg16_7, 16, 16, true, 40u8);
def_qpel!(qavg16_8, 16, 16, true, 41u8);
def_qpel!(qavg16_9, 16, 16, true, 42u8);
def_qpel!(qavg16_10, 16, 16, true, 43u8);
def_qpel!(qavg16_11, 16, 16, true, 44u8);
def_qpel!(qavg16_12, 16, 16, true, 45u8);
def_qpel!(qavg16_13, 16, 16, true, 46u8);
def_qpel!(qavg16_14, 16, 16, true, 47u8);
def_qpel!(qavg16_15, 16, 16, true, 48u8);
def_qpel!(qput8_0, 8, 8, false, 49u8);
def_qpel!(qput8_1, 8, 8, false, 50u8);
def_qpel!(qput8_2, 8, 8, false, 51u8);
def_qpel!(qput8_3, 8, 8, false, 52u8);
def_qpel!(qput8_4, 8, 8, false, 53u8);
def_qpel!(qput8_5, 8, 8, false, 54u8);
def_qpel!(qput8_6, 8, 8, false, 55u8);
def_qpel!(qput8_7, 8, 8, false, 56u8);
def_qpel!(qput8_8, 8, 8, false, 57u8);
def_qpel!(qput8_9, 8, 8, false, 58u8);
def_qpel!(qput8_10, 8, 8, false, 59u8);
def_qpel!(qput8_11, 8, 8, false, 60u8);
def_qpel!(qput8_12, 8, 8, false, 61u8);
def_qpel!(qput8_13, 8, 8, false, 62u8);
def_qpel!(qput8_14, 8, 8, false, 63u8);
def_qpel!(qput8_15, 8, 8, false, 64u8);
def_qpel!(qavg8_0, 8, 8, true, 65u8);
def_qpel!(qavg8_1, 8, 8, true, 66u8);
def_qpel!(qavg8_2, 8, 8, true, 67u8);
def_qpel!(qavg8_3, 8, 8, true, 68u8);
def_qpel!(qavg8_4, 8, 8, true, 69u8);
def_qpel!(qavg8_5, 8, 8, true, 70u8);
def_qpel!(qavg8_6, 8, 8, true, 71u8);
def_qpel!(qavg8_7, 8, 8, true, 72u8);
def_qpel!(qavg8_8, 8, 8, true, 73u8);
def_qpel!(qavg8_9, 8, 8, true, 74u8);
def_qpel!(qavg8_10, 8, 8, true, 75u8);
def_qpel!(qavg8_11, 8, 8, true, 76u8);
def_qpel!(qavg8_12, 8, 8, true, 77u8);
def_qpel!(qavg8_13, 8, 8, true, 78u8);
def_qpel!(qavg8_14, 8, 8, true, 79u8);
def_qpel!(qavg8_15, 8, 8, true, 80u8);

const PUT16: [OpPixelsFunc; 4] = [put16_0, put16_1, put16_2, put16_3];
const AVG16: [OpPixelsFunc; 4] = [avg16_0, avg16_1, avg16_2, avg16_3];
const PUT8: [OpPixelsFunc; 4] = [put8_0, put8_1, put8_2, put8_3];
const AVG8: [OpPixelsFunc; 4] = [avg8_0, avg8_1, avg8_2, avg8_3];
const QPUT16: [QpelMcFunc; 16] = [
    qput16_0, qput16_1, qput16_2, qput16_3, qput16_4, qput16_5, qput16_6, qput16_7, qput16_8,
    qput16_9, qput16_10, qput16_11, qput16_12, qput16_13, qput16_14, qput16_15,
];
const QAVG16: [QpelMcFunc; 16] = [
    qavg16_0, qavg16_1, qavg16_2, qavg16_3, qavg16_4, qavg16_5, qavg16_6, qavg16_7, qavg16_8,
    qavg16_9, qavg16_10, qavg16_11, qavg16_12, qavg16_13, qavg16_14, qavg16_15,
];
const QPUT8: [QpelMcFunc; 16] = [
    qput8_0, qput8_1, qput8_2, qput8_3, qput8_4, qput8_5, qput8_6, qput8_7, qput8_8, qput8_9,
    qput8_10, qput8_11, qput8_12, qput8_13, qput8_14, qput8_15,
];
const QAVG8: [QpelMcFunc; 16] = [
    qavg8_0, qavg8_1, qavg8_2, qavg8_3, qavg8_4, qavg8_5, qavg8_6, qavg8_7, qavg8_8, qavg8_9,
    qavg8_10, qavg8_11, qavg8_12, qavg8_13, qavg8_14, qavg8_15,
];

fn make_hdsp() -> HpelDSPContext {
    let mut c = HpelDSPContext::default();
    for i in 0..4 {
        c.put_pixels_tab[0][i] = PUT16[i];
        c.avg_pixels_tab[0][i] = AVG16[i];
        c.put_pixels_tab[1][i] = PUT8[i];
        c.avg_pixels_tab[1][i] = AVG8[i];
        c.put_pixels_tab[2][i] = PUT8[i];
        c.avg_pixels_tab[2][i] = AVG8[i];
        c.put_pixels_tab[3][i] = PUT8[i];
        c.avg_pixels_tab[3][i] = AVG8[i];
    }
    c
}

fn make_qdsp() -> QpelDSPContext {
    let mut c = QpelDSPContext::default();
    for i in 0..16 {
        c.put_qpel_pixels_tab[0][i] = QPUT16[i];
        c.avg_qpel_pixels_tab[0][i] = QAVG16[i];
        c.put_qpel_pixels_tab[1][i] = QPUT8[i];
        c.avg_qpel_pixels_tab[1][i] = QAVG8[i];
    }
    c
}

// ---------------------------------------------------------------------------
// Plane layout / hashing (mirrors c-harness/harness.c)
// ---------------------------------------------------------------------------

const PAD: usize = 32;
const SENTINEL: u8 = 0xA5;

struct Plane {
    ls: isize,
    buf: Vec<u8>,
    org: usize,
}

impl Plane {
    fn new(w: usize, h: usize, fill: u8) -> Self {
        let ls = (w + 2 * PAD) as isize;
        let n = (h + 2 * PAD) * (ls as usize);
        let mut buf = vec![fill; n];
        let org = PAD * ls as usize + PAD;
        for y in 0..h {
            for x in 0..w {
                buf[org + y * ls as usize + x] = (x * 7 + y * 13 + 3) as u8;
            }
        }
        Self { ls, buf, org }
    }

    fn org_slice(&self) -> &[u8] {
        &self.buf[self.org..]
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

// ---------------------------------------------------------------------------
// Scenario runner
// ---------------------------------------------------------------------------

struct Scenario {
    label: &'static str,
    out_format: OutputFormat,
    codec_id: i32,
    w: usize,
    h: usize,
    chroma_x_shift: i32,
    chroma_y_shift: i32,
    mb_x: i32,
    mb_y: i32,
    mv_type: i32,
    mv: [[[i32; 2]; 4]; 2],
    field_select: [[i32; 2]; 2],
    quarter_sample: i32,
    obmc: i32,
    mcsel: i32,
    mspel: i32,
    picture_structure: i32,
    first_field: i32,
    workaround_bugs: i64,
    mtype: i32,
    pict_type: i32,
    dir: i32,
    self_ref: bool,
    gray: bool,
    use_avg: bool,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            label: "",
            out_format: OutputFormat::H263,
            codec_id: AV_CODEC_ID_H261,
            w: 64,
            h: 64,
            chroma_x_shift: 1,
            chroma_y_shift: 1,
            mb_x: 1,
            mb_y: 1,
            mv_type: MV_TYPE_16X16,
            mv: [[[0; 2]; 4]; 2],
            field_select: [[0; 2]; 2],
            quarter_sample: 0,
            obmc: 0,
            mcsel: 0,
            mspel: 0,
            picture_structure: PICT_FRAME,
            first_field: 0,
            workaround_bugs: 0,
            mtype: 0,
            pict_type: 2, // AV_PICTURE_TYPE_P
            dir: 0,
            self_ref: false,
            gray: false,
            use_avg: false,
        }
    }
}

fn run_case(sc: &Scenario, out: &mut String) {
    let cw = sc.w >> sc.chroma_x_shift;
    let ch = sc.h >> sc.chroma_y_shift;
    let ry = Plane::new(sc.w, sc.h, 0x11);
    let ru = Plane::new(cw, ch, 0x22);
    let rv = Plane::new(cw, ch, 0x33);
    let mut dy = Plane::new(sc.w, sc.h, SENTINEL);
    let mut du = Plane::new(cw, ch, SENTINEL);
    let mut dv = Plane::new(cw, ch, SENTINEL);

    let mut s = MpegEncContext::default();
    s.avctx_flags = if sc.gray { AV_CODEC_FLAG_GRAY } else { 0 };
    s.avctx_is_decoder = true;
    s.width = sc.w as i32;
    s.height = sc.h as i32;
    s.out_format = sc.out_format;
    s.codec_id = sc.codec_id;
    s.workaround_bugs = sc.workaround_bugs;
    s.mb_width = (sc.w as i32 + 15) / 16;
    s.mb_height = (sc.h as i32 + 15) / 16;
    s.mb_stride = s.mb_width + 1;
    s.b8_stride = 2 * s.mb_width + 1;
    s.h_edge_pos = sc.w as i32;
    s.v_edge_pos = sc.h as i32;
    s.linesize = ry.ls;
    s.uvlinesize = ru.ls;
    s.chroma_x_shift = sc.chroma_x_shift;
    s.chroma_y_shift = sc.chroma_y_shift;
    s.mb_x = sc.mb_x;
    s.mb_y = sc.mb_y;
    s.mv_type = sc.mv_type;
    s.quarter_sample = sc.quarter_sample;
    s.obmc = sc.obmc;
    s.mcsel = sc.mcsel;
    s.mspel = sc.mspel;
    s.picture_structure = sc.picture_structure;
    s.first_field = sc.first_field;
    s.mtype = sc.mtype;
    s.pict_type = sc.pict_type;
    s.mb_skipped = 0;
    s.mv = sc.mv;
    s.field_select = sc.field_select;

    // The field-picture self-reference (`s->cur_pic.ptr->f->data`) aliases
    // the destination in C.  The read and write regions are always disjoint
    // (opposite fields / opposite 16x8 halves), so a snapshot of the
    // destination visible area is bit-equivalent to the C aliasing.
    let dy_org = dy.org;
    let du_org = du.org;
    let dv_org = dv.org;
    s.cur_pic.data[0] = dy.buf[dy_org..].to_vec();
    s.cur_pic.data[1] = du.buf[du_org..].to_vec();
    s.cur_pic.data[2] = dv.buf[dv_org..].to_vec();
    s.cur_pic.linesize = [dy.ls, du.ls, dv.ls];

    let mbw = s.mb_width as usize;
    let mbh = s.mb_height as usize;
    let mv_len = (2 * mbw + 1) * (2 * mbh + 1);
    let mut mv0: Vec<[i16; 2]> = vec![[0; 2]; mv_len];
    for (i, e) in mv0.iter_mut().enumerate() {
        e[0] = ((i * 37) % 33) as i16 - 16;
        e[1] = ((i * 53) % 33) as i16 - 16;
    }
    let mb_type: Vec<u32> = (0..(mbw + 1) * (mbh + 1))
        .map(|i| if i % 3 == 0 { 0 } else { 1 })
        .collect();
    s.cur_pic.motion_val[0].clone_from(&mv0);
    s.cur_pic.motion_val[1] = mv0;
    s.cur_pic.mb_type = mb_type;
    s.cur_pic.reference = 0;

    s.sc = ScratchpadContext::new(ry.ls as i32);
    s.hdsp = make_hdsp();
    s.qdsp = make_qdsp();
    s.vdsp = VideoDSPContext::default();

    let dy_slice = &mut dy.buf[dy_org..];
    let du_slice = &mut du.buf[du_org..];
    let dv_slice = &mut dv.buf[dv_org..];

    let ref_picture: [&[u8]; 3] = if sc.self_ref {
        [&s.cur_pic.data[0], &s.cur_pic.data[1], &s.cur_pic.data[2]]
    } else {
        [ry.org_slice(), ru.org_slice(), rv.org_slice()]
    };

    // The context is read through a raw-pointer-derived reference so the
    // whole-struct immutable borrow does not conflict with the scratch
    // buffer `&mut` below.
    let s_ptr = std::ptr::from_ref(&s);
    // SAFETY: `s` outlives the call and is not mutated through `s_ref`;
    // the only mutation is through the disjoint `s.sc` / destination
    // slices, matching the C contract.
    let s_ref = unsafe { &*s_ptr };

    let (pix_op, qpix_op): (&[[OpPixelsFunc; 4]; 4], &[[QpelMcFunc; 16]; 2]) = if sc.use_avg {
        (&s.hdsp.avg_pixels_tab, &s.qdsp.avg_qpel_pixels_tab)
    } else {
        (&s.hdsp.put_pixels_tab, &s.qdsp.put_qpel_pixels_tab)
    };

    ff_mpv_motion(
        s_ref,
        &mut s.sc.edge_emu_buffer,
        &mut s.sc.obmc_scratchpad,
        dy_slice,
        du_slice,
        dv_slice,
        sc.dir,
        &ref_picture,
        pix_op,
        qpix_op,
    );

    let mut h = fnv1a(&dy.buf);
    h = h.wrapping_mul(1_099_511_628_211) ^ fnv1a(&du.buf);
    h = h.wrapping_mul(1_099_511_628_211) ^ fnv1a(&dv.buf);
    writeln!(out, "case {} {} fnv={:016x}", CASE_NO.with(|c| { let v = *c.borrow(); v }), sc.label, h).unwrap();
    CASE_NO.with(|c| *c.borrow_mut() += 1);
}

thread_local! {
    static CASE_NO: std::cell::RefCell<usize> = const { std::cell::RefCell::new(0) };
}

// ---------------------------------------------------------------------------
// Case battery, in the exact order of the C harness's main
// ---------------------------------------------------------------------------

fn run_all_cases(out: &mut String) {
    // 1. FMT_H263, frame, MV_TYPE_16X16.
    for mx in (-5..=5).step_by(2) {
        for my in (-5..=5).step_by(2) {
            let mut sc = Scenario::default();
            sc.label = "h263_16x16";
            sc.mv[0][0][0] = mx;
            sc.mv[0][0][1] = my;
            run_case(&sc, out);
        }
    }

    // 2. FMT_H263, MV_TYPE_8X8.
    for k in 0..8 {
        let mut sc = Scenario::default();
        sc.label = "h263_8x8";
        sc.mv_type = MV_TYPE_8X8;
        for i in 0..4 {
            sc.mv[0][i][0] = (k as i32 * 3 + i as i32 * 5) % 11 - 5;
            sc.mv[0][i][1] = (k as i32 * 7 + i as i32 * 3) % 11 - 5;
        }
        run_case(&sc, out);
    }

    // 3. FMT_H263 OBMC.
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "h263_obmc";
        sc.mv[0][0][0] = k * 2 - 3;
        sc.mv[0][0][1] = k - 2;
        sc.obmc = 1;
        run_case(&sc, out);
    }

    // 4. FMT_MPEG1 420.
    for mx in (-4..=4).step_by(4) {
        for my in (-4..=4).step_by(4) {
            let mut sc = Scenario::default();
            sc.label = "mpeg1_420";
            sc.out_format = OutputFormat::Mpeg1;
            sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
            sc.mv[0][0][0] = mx;
            sc.mv[0][0][1] = my;
            run_case(&sc, out);
        }
    }

    // 5. FMT_MPEG1 422 / 444.
    for fmt in 0..2 {
        let mut sc = Scenario::default();
        sc.label = if fmt == 0 { "mpeg1_422" } else { "mpeg1_444" };
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.chroma_x_shift = if fmt == 0 { 1 } else { 0 };
        sc.chroma_y_shift = 0;
        sc.mv[0][0][0] = 3;
        sc.mv[0][0][1] = -3;
        run_case(&sc, out);
    }

    // 6. FMT_MPEG1 field pictures (MV_TYPE_FIELD, frame structure).
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_field";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv_type = MV_TYPE_FIELD;
        sc.mv[0][0][0] = k - 2;
        sc.mv[0][0][1] = k - 1;
        sc.mv[0][1][0] = 2 - k;
        sc.mv[0][1][1] = 1 - k;
        sc.field_select[0][0] = 0;
        sc.field_select[0][1] = 1;
        run_case(&sc, out);
    }

    // 7. FMT_MPEG1 16x8.
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_16x8";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv_type = MV_TYPE_16X8;
        sc.mv[0][0][0] = k - 2;
        sc.mv[0][0][1] = k - 1;
        sc.mv[0][1][0] = 2 - k;
        sc.mv[0][1][1] = 1 - k;
        sc.mb_y = 2;
        run_case(&sc, out);
    }

    // 8. FMT_MPEG1 DMV, frame structure.
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_dmv_frame";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv_type = MV_TYPE_DMV;
        for i in 0..2 {
            for j in 0..2 {
                sc.mv[0][2 * i + j][0] = (k as i32 + i as i32 + j as i32) % 5 - 2;
                sc.mv[0][2 * i + j][1] = (k as i32 + 2 * i as i32 + j as i32) % 5 - 2;
            }
        }
        run_case(&sc, out);
    }

    // 9. FMT_MPEG1 DMV, field picture structure (self-reference).
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_dmv_field";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv_type = MV_TYPE_DMV;
        for i in 0..2 {
            sc.mv[0][2 * i][0] = (k as i32 + i as i32) % 5 - 2;
            sc.mv[0][2 * i][1] = (k as i32 + 2 * i as i32) % 5 - 2;
        }
        sc.picture_structure = PICT_TOP_FIELD;
        sc.self_ref = true;
        run_case(&sc, out);
    }

    // 10. FMT_MPEG1 field picture structure, MV_TYPE_FIELD (self-reference).
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_field_self";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv_type = MV_TYPE_FIELD;
        sc.mv[0][0][0] = k - 2;
        sc.mv[0][0][1] = k - 1;
        sc.field_select[0][0] = 1;
        sc.picture_structure = PICT_TOP_FIELD;
        sc.self_ref = true;
        run_case(&sc, out);
    }

    // 11. FMT_H261 (full-pel chroma, loop filter).
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "h261";
        sc.out_format = OutputFormat::H261;
        sc.mv[0][0][0] = k * 4 - 6;
        sc.mv[0][0][1] = k * 4 - 6;
        sc.mtype = 1 << 9; // MB_TYPE_H261_FIL
        run_case(&sc, out);
    }

    // 12. qpel, FMT_H263, all 16 dxy.
    for k in 0..16 {
        let mut sc = Scenario::default();
        sc.label = "h263_qpel";
        sc.mv[0][0][0] = (k & 3) as i32;
        sc.mv[0][0][1] = ((k >> 2) & 3) as i32;
        sc.quarter_sample = 1;
        run_case(&sc, out);
    }

    // 13. qpel with FF_BUG_QPEL_CHROMA / QPEL_CHROMA2.
    for bug in 0..2 {
        for k in 0..8 {
            let mut sc = Scenario::default();
            sc.label = if bug == 0 {
                "h263_qpel_chroma"
            } else {
                "h263_qpel_chroma2"
            };
            sc.mv[0][0][0] = (k * 5) % 13 - 6;
            sc.mv[0][0][1] = (k * 7) % 13 - 6;
            sc.quarter_sample = 1;
            sc.workaround_bugs = if bug == 0 {
                FF_BUG_QPEL_CHROMA
            } else {
                FF_BUG_QPEL_CHROMA2
            };
            run_case(&sc, out);
        }
    }

    // 14. FF_BUG_HPEL_CHROMA field case.
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "h263_hpel_chroma_field";
        sc.mv_type = MV_TYPE_FIELD;
        sc.mv[0][0][0] = k - 2;
        sc.mv[0][0][1] = k - 1;
        sc.mv[0][1][0] = 2 - k;
        sc.mv[0][1][1] = 1 - k;
        sc.field_select[0][0] = 0;
        sc.field_select[0][1] = 1;
        sc.workaround_bugs = FF_BUG_HPEL_CHROMA;
        run_case(&sc, out);
    }

    // 15. FF_BUG_IEDGE.
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "h263_iedge";
        sc.mv[0][0][0] = k * 8 - 16;
        sc.mv[0][0][1] = k * 8 - 16;
        sc.workaround_bugs = FF_BUG_IEDGE;
        run_case(&sc, out);
    }

    // 16. AV_CODEC_FLAG_GRAY.
    for k in 0..2 {
        let mut sc = Scenario::default();
        sc.label = "h263_gray";
        sc.mv[0][0][0] = k * 3 - 1;
        sc.mv[0][0][1] = k * 2 - 1;
        sc.gray = k != 0;
        run_case(&sc, out);
    }

    // 17. backward direction (avg pixel ops).
    for k in 0..4 {
        let mut sc = Scenario::default();
        sc.label = "h263_avg";
        sc.mv[1][0][0] = k - 2;
        sc.mv[1][0][1] = k - 1;
        sc.pict_type = 3; // AV_PICTURE_TYPE_B
        sc.dir = 1;
        sc.use_avg = true;
        run_case(&sc, out);
    }

    // 18. MPEG-1/2 out-of-boundary MV: mpeg_motion_internal logs and
    //     returns without touching the destination.
    {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_oob";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv[0][0][0] = 1000;
        sc.mv[0][0][1] = 1000;
        run_case(&sc, out);
    }
    {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_field_oob";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv_type = MV_TYPE_FIELD;
        sc.mv[0][0][0] = -1000;
        sc.mv[0][0][1] = 1000;
        sc.mv[0][1][0] = 1000;
        sc.mv[0][1][1] = -1000;
        sc.field_select[0][0] = 0;
        sc.field_select[0][1] = 1;
        run_case(&sc, out);
    }
    {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_16x8_oob";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv_type = MV_TYPE_16X8;
        sc.mv[0][0][0] = 1000;
        sc.mv[0][0][1] = -1000;
        sc.mv[0][1][0] = -1000;
        sc.mv[0][1][1] = 1000;
        sc.mb_y = 2;
        run_case(&sc, out);
    }
    {
        let mut sc = Scenario::default();
        sc.label = "mpeg1_dmv_oob";
        sc.out_format = OutputFormat::Mpeg1;
        sc.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        sc.mv_type = MV_TYPE_DMV;
        for i in 0..2 {
            for j in 0..2 {
                sc.mv[0][2 * i + j][0] = 1000;
                sc.mv[0][2 * i + j][1] = -1000;
            }
        }
        run_case(&sc, out);
    }

    // 19. hpel_motion direct sweep.
    run_hpel_direct(out);

    // 20. put_obmc direct.
    run_obmc_direct(out);
}

fn run_hpel_direct(out: &mut String) {
    let w = 64usize;
    let h = 64usize;
    let ry = Plane::new(w, h, 0x11);
    let mut dy = Plane::new(w, h, SENTINEL);
    let mut s = MpegEncContext::default();
    s.avctx_is_decoder = true;
    s.width = w as i32;
    s.height = h as i32;
    s.h_edge_pos = w as i32;
    s.v_edge_pos = h as i32;
    s.linesize = ry.ls;
    s.uvlinesize = ry.ls;
    s.cur_pic.linesize = [ry.ls, ry.ls, ry.ls];
    s.sc = ScratchpadContext::new(ry.ls as i32);
    s.hdsp = make_hdsp();
    s.qdsp = make_qdsp();
    s.vdsp = VideoDSPContext::default();
    let pix = PUT8;
    let s_ptr = std::ptr::from_ref(&s);
    // SAFETY: `s` outlives the loop; the raw-pointer reference avoids the
    // whole-struct immutable borrow conflicting with the scratch-buffer
    // `&mut` below.
    let s_ref = unsafe { &*s_ptr };
    for sx in (-20..=w as i32 + 4).step_by(7) {
        for sy in (-20..=h as i32 + 4).step_by(9) {
            for mx in -3..=3 {
                for my in -3..=3 {
                    dy.buf.fill(SENTINEL);
                    hpel_motion(
                        s_ref,
                        &mut s.sc.edge_emu_buffer,
                        &mut dy.buf[dy.org..],
                        ry.org_slice(),
                        sx,
                        sy,
                        &pix,
                        mx,
                        my,
                    );
                    let hh = fnv1a(&dy.buf);
                    let n = CASE_NO.with(|c| {
                        let v = *c.borrow();
                        *c.borrow_mut() += 1;
                        v
                    });
                    writeln!(
                        out,
                        "case {n} hpel sx={sx} sy={sy} mx={mx} my={my} fnv={hh:016x}"
                    )
                    .unwrap();
                }
            }
        }
    }
}

fn run_obmc_direct(out: &mut String) {
    let w = 16usize;
    let h = 16usize;
    let mut src = Vec::new();
    for i in 0..5 {
        src.push(Plane::new(w, h, 0x10 + i as u8));
    }
    let mut dst = Plane::new(w, h, SENTINEL);
    let sp: [&[u8]; 5] = [
        src[0].org_slice(),
        src[1].org_slice(),
        src[2].org_slice(),
        src[3].org_slice(),
        src[4].org_slice(),
    ];
    put_obmc(&mut dst.buf[dst.org..], &sp, dst.ls);
    let hh = fnv1a(&dst.buf);
    let n = CASE_NO.with(|c| {
        let v = *c.borrow();
        *c.borrow_mut() += 1;
        v
    });
    writeln!(out, "case {n} put_obmc fnv={hh:016x}").unwrap();
}

/// The C-harness differential oracle: every case must match bit-for-bit.
#[test]
fn c_harness_transcript() {
    let mut out = String::new();
    run_all_cases(&mut out);
    let want: Vec<&str> = TRANSCRIPT.lines().filter(|l| !l.is_empty()).collect();
    let got: Vec<&str> = out.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(
        got.len(),
        want.len(),
        "case count: got {}, want {}",
        got.len(),
        want.len()
    );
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

/// Zero-MV 16x16 `put` copies the reference block verbatim.  The reference
/// luma is a 16x16 gradient (hex), the destination is 0xA5 sentinel.
const ZERO_MV_REF_Y: &str = concat!(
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
const ZERO_MV_REF_U: &str = concat!(
    "00020406080a0c0e", "10121416181a1c1e", "20222426282a2c2e", "30323436383a3c3e",
    "40424446484a4c4e", "50525456585a5c5e", "60626466686a6c6e", "70727476787a7c7e",
);
const ZERO_MV_REF_V: &str = concat!(
    "01030507090b0d0f", "11131517191b1d1f", "21232527292b2d2f", "31333537393b3d3f",
    "41434547494b4d4f", "51535557595b5d5f", "61636567696b6d6f", "71737577797b7d7f",
);

#[test]
fn zero_mv_copy_hex() {
    let w = 32usize;
    let h = 32usize;
    let ls = w as isize;
    let mut ry = vec![0u8; w * h];
    let mut ru = vec![0u8; (w / 2) * (h / 2)];
    let mut rv = vec![0u8; (w / 2) * (h / 2)];
    let ref_y = hex_bytes(ZERO_MV_REF_Y);
    let ref_u = hex_bytes(ZERO_MV_REF_U);
    let ref_v = hex_bytes(ZERO_MV_REF_V);
    for y in 0..16 {
        ry[y * ls as usize..y * ls as usize + 16].copy_from_slice(&ref_y[y * 16..y * 16 + 16]);
    }
    for y in 0..8 {
        ru[y * 16..y * 16 + 8].copy_from_slice(&ref_u[y * 8..y * 8 + 8]);
        rv[y * 16..y * 16 + 8].copy_from_slice(&ref_v[y * 8..y * 8 + 8]);
    }
    let mut dy = vec![0xA5u8; w * h];
    let mut du = vec![0xA5u8; (w / 2) * (h / 2)];
    let mut dv = vec![0xA5u8; (w / 2) * (h / 2)];

    let mut s = MpegEncContext::default();
    s.avctx_is_decoder = true;
    s.width = w as i32;
    s.height = h as i32;
    s.out_format = OutputFormat::H263;
    s.h_edge_pos = w as i32;
    s.v_edge_pos = h as i32;
    s.linesize = ls;
    s.uvlinesize = (w / 2) as isize;
    s.chroma_x_shift = 1;
    s.chroma_y_shift = 1;
    s.mb_width = (w as i32 + 15) / 16;
    s.mb_height = (h as i32 + 15) / 16;
    s.mb_stride = s.mb_width + 1;
    s.b8_stride = 2 * s.mb_width + 1;
    s.mb_x = 0;
    s.mb_y = 0;
    s.mv_type = MV_TYPE_16X16;
    s.picture_structure = PICT_FRAME;
    s.pict_type = 2;
    s.cur_pic.linesize = [ls, (w / 2) as isize, (w / 2) as isize];
    s.sc = ScratchpadContext::new(ls as i32);
    s.hdsp = HpelDSPContext::default();
    s.qdsp = QpelDSPContext::default();
    s.vdsp = VideoDSPContext::default();
    let rp: [&[u8]; 3] = [&ry, &ru, &rv];
    let s_ptr = std::ptr::from_ref(&s);
    // SAFETY: `s` outlives the call; the raw-pointer reference avoids the
    // whole-struct immutable borrow conflicting with the scratch-buffer
    // `&mut` below.
    let s_ref = unsafe { &*s_ptr };
    ff_mpv_motion(
        s_ref,
        &mut s.sc.edge_emu_buffer,
        &mut s.sc.obmc_scratchpad,
        &mut dy,
        &mut du,
        &mut dv,
        0,
        &rp,
        &s.hdsp.put_pixels_tab,
        &s.qdsp.put_qpel_pixels_tab,
    );
    for y in 0..16 {
        assert_eq!(
            &dy[y * ls as usize..y * ls as usize + 16],
            &ref_y[y * 16..y * 16 + 16],
            "luma row {y}"
        );
    }
    for y in 0..8 {
        assert_eq!(&du[y * 16..y * 16 + 8], &ref_u[y * 8..y * 8 + 8], "cb row {y}");
        assert_eq!(&dv[y * 16..y * 16 + 8], &ref_v[y * 8..y * 8 + 8], "cr row {y}");
    }
    // Sentinel untouched outside the 16x16 luma / 8x8 chroma blocks.
    assert_eq!(&dy[16 * ls as usize..], &[0xA5u8; 32 * 32 - 16 * 32]);
}

/// Half-pel `hpel_motion` with `motion_x = 1`, `motion_y = 0`: the 8x8
/// output is the rounded average of each source pixel and its right
/// neighbour.  The reference row is 0,2,4,...,30; the expected output row
/// is 1,3,5,...,31.
const HALF_PEL_REF: &str = concat!(
    "00020406080a0c0e10121416181a1c1e",
    "00020406080a0c0e10121416181a1c1e",
    "00020406080a0c0e10121416181a1c1e",
    "00020406080a0c0e10121416181a1c1e",
    "00020406080a0c0e10121416181a1c1e",
    "00020406080a0c0e10121416181a1c1e",
    "00020406080a0c0e10121416181a1c1e",
    "00020406080a0c0e10121416181a1c1e",
    "00020406080a0c0e10121416181a1c1e",
);
const HALF_PEL_WANT: &str = concat!(
    "01030507090b0d0f",
    "01030507090b0d0f",
    "01030507090b0d0f",
    "01030507090b0d0f",
    "01030507090b0d0f",
    "01030507090b0d0f",
    "01030507090b0d0f",
    "01030507090b0d0f",
);

#[test]
fn half_pel_hex() {
    let w = 32usize;
    let h = 32usize;
    let ls = w as isize;
    let mut ry = vec![0u8; w * h];
    let ref_y = hex_bytes(HALF_PEL_REF);
    for y in 0..9 {
        ry[y * ls as usize..y * ls as usize + 16].copy_from_slice(&ref_y[y * 16..y * 16 + 16]);
    }
    let mut dy = vec![0xA5u8; w * h];
    let mut s = MpegEncContext::default();
    s.avctx_is_decoder = true;
    s.width = w as i32;
    s.height = h as i32;
    s.h_edge_pos = w as i32;
    s.v_edge_pos = h as i32;
    s.linesize = ls;
    s.uvlinesize = ls;
    s.sc = ScratchpadContext::new(ls as i32);
    s.hdsp = HpelDSPContext::default();
    s.qdsp = QpelDSPContext::default();
    s.vdsp = VideoDSPContext::default();
    let s_ptr = std::ptr::from_ref(&s);
    // SAFETY: `s` outlives the call; the raw-pointer reference avoids the
    // whole-struct immutable borrow conflicting with the scratch-buffer
    // `&mut` below.
    let s_ref = unsafe { &*s_ptr };
    hpel_motion(
        s_ref,
        &mut s.sc.edge_emu_buffer,
        &mut dy,
        &ry,
        0,
        0,
        &s.hdsp.put_pixels_tab[1],
        1,
        0,
    );
    let want = hex_bytes(HALF_PEL_WANT);
    for y in 0..8 {
        assert_eq!(
            &dy[y * ls as usize..y * ls as usize + 8],
            &want[y * 8..y * 8 + 8],
            "row {y}"
        );
    }
}

// ---------------------------------------------------------------------------
// Real ffmpeg / ffprobe
// ---------------------------------------------------------------------------

/// Walk `PATH` for `ffmpeg` / `ffprobe`, skipping any binary whose
/// `-version` mentions `rustmpeg` (the workspace CLI can shadow the system
/// one).  Returns the first real 9.1 binary found.
fn find_system_ffmpeg() -> Option<PathBuf> {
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

/// The CLI cannot reach the internal MC functions, so this is a functional
/// smoke test: the real 9.1 `mpeg1video` encoder/decoder round trip must
/// produce the expected number of frames and a non-empty picture.
#[test]
fn system_oracle() {
    let Some(ffmpeg) = find_system_ffmpeg() else {
        eprintln!("system_oracle: no real ffmpeg 9.1 on PATH, skipping");
        return;
    };
    eprintln!("system_oracle: using {}", ffmpeg.display());

    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_mpegvideo_motion_oracle_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let m1v = dir.join("t.m1v");
    let yuv = dir.join("t.yuv");

    // Encode 3 frames of a 64x64 testsrc with the native mpeg1video encoder.
    let enc = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=25",
            "-frames:v",
            "3",
            "-c:v",
            "mpeg1video",
            "-q:v",
            "2",
            "-y",
        ])
        .arg(&m1v)
        .output()
        .expect("ffmpeg encode");
    assert!(
        enc.status.success(),
        "ffmpeg encode failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    assert!(m1v.is_file() && m1v.metadata().unwrap().len() > 0);

    // Decode back to raw yuv420p.
    let dec = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(&m1v)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-y"])
        .arg(&yuv)
        .output()
        .expect("ffmpeg decode");
    assert!(
        dec.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    let bytes = std::fs::read(&yuv).unwrap();
    // 64x64 yuv420p = 64*64 + 2*32*32 = 6144 bytes per frame.
    assert_eq!(bytes.len(), 3 * 6144, "decoded frame count");
    assert!(bytes.iter().any(|&b| b != 0), "decoded picture is non-empty");

    let _ = std::fs::remove_dir_all(&dir);
}
