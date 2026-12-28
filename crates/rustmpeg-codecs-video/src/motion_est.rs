//! Motion estimation — literal port of FFmpeg release/9.1
//! `libavcodec/motion_est.c` plus `libavcodec/motion_est_template.c`
//! (which `motion_est.c` `#include`s, so both are one translation unit).
//!
//! # Status
//!
//! Every function of the two C files is ported literally: the EPZS /
//! diamond / SAB / UMH / hex / L2S / full / funny search family, the
//! half-pel / quarter-pel / SAD-hpel sub-pel refinements, the `cmp`
//! block-comparison family, the per-MB P/B drivers, direct / bidir
//! refinement, interlaced + 4MV search, and the `ff_fix_long_mvs` /
//! `ff_get_best_fcode` post-passes.  Integer math is bit-exact; C
//! wrapping/truncating casts are reproduced with explicit `as` /
//! `wrapping_*`.
//!
//! # Mapping onto the crate's model
//!
//! * The crate's [`MotionEstContext`](crate::mpegvideo_enc::MotionEstContext)
//!   stores C pixel pointers as byte offsets into owned plane buffers
//!   (`src: [[usize;4];4]` / `refp` + `src_buf` / `ref_buf` / `ref2_buf`),
//!   and `temp` / `scratchpad` as `Vec<u8>`.  C pointer arithmetic
//!   `ptr + off` becomes `&buf[off..]`.
//! * C `mv_penalty[f_code] + MAX_DMV` (a *centred* pointer) is represented
//!   by the full `current_mv_penalty: Vec<i32>` row; every C index `k`
//!   becomes Rust index `k + MAX_DMV`.
//! * C `ref[8]` inside `cmp_direct_inline` is the flattened
//!   `c->ref[ref_index + 2][0]` (the second / `next_pic` reference); it is
//!   spelled out explicitly here.
//! * `s->c.cur_pic.motion_val` / `mb_type` / `mbskip_table` are read
//!   through `cur_pic.ptr` (`Rc<RefCell<MPVPicture>>`) exactly like the
//!   rest of the crate.
//! * The `av_builtin_constant_p` specialisation of `cmp()` is a pure
//!   performance hint: the runtime dispatch below is semantically
//!   identical (the `flags==0 && h==16 && size==0` case is a subset of
//!   the `subx==suby==0` case).
//! * `ff_sqrt` is the exact integer square root (the C table version and
//!   the bit-by-bit version below agree for every input).
//!
//! # Traps found while porting
//!
//! * `mv_penalty` is a *centred* pointer in C (`row + MAX_DMV`); indexing
//!   the raw row without the `+ MAX_DMV` offset silently reads the wrong
//!   penalty (the sibling `mpegvideo_enc.rs` port does exactly this — it
//!   is only masked when the penalty table is all zero).
//! * `cmp_direct_inline` reads `ref[8]`, i.e. `c->ref[ref_index+2][0]`,
//!   not an out-of-bounds row access.
//! * `ff_estimate_b_frame_motion` tests `s->c.next_pic.mbskip_table[xy]`
//!   (the co-located *next P-frame* skip table), not `mb_type`.
//! * `ff_fix_long_p_mvs` has `av_assert0(range <= 16 || msmpeg4 == UNUSED)`
//!   — with `msmpeg4_version != MSMP4_UNUSED` only `f_code == 1` is legal.
//! * `get_limits` clamps `range` to `MAX_MV >> (1 + qpel)`; `me_range == 0`
//!   means "use the maximum".
//! * `h263_mv4_search` returns `INT_MAX` when all four 8x8 MVs equal the
//!   16x16 MV (`same`), and adds `11 * mb_penalty_factor` unless
//!   `mb_cmp == FF_CMP_RD`.
//! * `interlaced_search` halves `ymin/ymax`, doubles `stride/uvstride`
//!   for the duration of the search and restores them afterwards.
//! * `bidir_refine`'s `HASH` is `fx + 17*fy + 63*bx + 117*by` truncated
//!   to `u8` for the map index; `borderdist` can go negative.
//! * `update_map_generation` wraps at 2^22 and memsets the map on wrap.
//! * `sad_hpel_motion_search` doubles `mx/my` *before* the half-pel
//!   checks (`mx += mx`) and the `CHECK_SAD_HALF_MV` macro uses
//!   `pix_abs[size][(x?1:0)+(y?2:0)]`.
//!
//! # Documented limits
//!
//! * The module is a faithful single-threaded port; the C `av_assert*`
//!   macros are compiled out exactly as in a release build (`ASSERT_LEVEL`
//!   undefined), so `av_assert1/2` are no-ops and `av_assert0` is
//!   represented by the surrounding logic (no runtime panics are added).
//! * `ff_me_init` logs via `av_log` in C; the log lines are dropped here
//!   (return values are preserved).

// This is a bit-exact port of C code: explicit narrowing/wrapping casts,
// short register names and C-style table indexing are intentional.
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
    clippy::missing_errors_doc,
    clippy::unused_self,
    clippy::bool_to_int_with_if,
    clippy::let_and_return,
    clippy::needless_late_init,
    clippy::clone_on_copy,
    clippy::borrow_as_ptr,
    clippy::unnecessary_cast
)]

use crate::mpegvideo::{MSMP4_UNUSED, MV_TYPE_16X16, MV_TYPE_8X8};
use crate::mpegvideo_dec::{ffmax, ffmin, FMT_H261, FMT_H263, FMT_MPEG1};
use crate::mpegvideo_enc::{
    Avctx, MECmpContext, MeCmpFunc, MPVEncContext, MPVMainEncContext, MotionEstContext, OffTable,
};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H261, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4, AV_CODEC_ID_SNOW,
};
use rustmpeg_util::av_clip;

// ---------------------------------------------------------------------------
// Constants (motion_est.h / mpegvideoenc.h / mpegvideo.h / avcodec.h)
// ---------------------------------------------------------------------------

/// `AV_CODEC_FLAG_4MV` (avcodec.h) — i32 mirror (the codec_core constant is i64).
pub const AV_CODEC_FLAG_4MV: i32 = 1 << 2;
/// `AV_CODEC_FLAG_QPEL` (avcodec.h).
pub const AV_CODEC_FLAG_QPEL: i32 = 1 << 4;
/// `AV_CODEC_FLAG_INTERLACED_ME` (avcodec.h).
pub const AV_CODEC_FLAG_INTERLACED_ME: i32 = 1 << 29;
/// `FF_COMPLIANCE_NORMAL` (defs.h).
pub const FF_COMPLIANCE_NORMAL: i32 = 0;

/// `ME_MAP_SHIFT` (motion_est.c).
pub const ME_MAP_SHIFT: u32 = 3;
/// `ME_MAP_MV_BITS` (motion_est.c).
pub const ME_MAP_MV_BITS: u32 = 11;
/// `ME_MAP_SIZE` (motion_est.h).
pub const ME_MAP_SIZE: usize = 64;
/// `MAX_MV` (motion_est.h, non-IA64).
pub const MAX_MV: i32 = 4096;
/// `MAX_DMV` (motion_est.h).
pub const MAX_DMV: i32 = 2 * MAX_MV;
/// `MAX_SAB_SIZE` (motion_est_template.c).
pub const MAX_SAB_SIZE: usize = ME_MAP_SIZE;

/// `FLAG_QPEL` (motion_est.c) — must be 1.
pub const FLAG_QPEL: i32 = 1;
/// `FLAG_CHROMA` (motion_est.c).
pub const FLAG_CHROMA: i32 = 2;
/// `FLAG_DIRECT` (motion_est.c).
pub const FLAG_DIRECT: i32 = 4;

/// `FF_ME_ZERO` (motion_est.h).
pub const FF_ME_ZERO: i32 = 0;
/// `FF_ME_EPZS` (motion_est.h).
pub const FF_ME_EPZS: i32 = 1;
/// `FF_ME_XONE` (motion_est.h).
pub const FF_ME_XONE: i32 = 2;

/// `FF_CMP_SAD` (avcodec.h).
pub const FF_CMP_SAD: i32 = 0;
/// `FF_CMP_SSE` (avcodec.h).
pub const FF_CMP_SSE: i32 = 1;
/// `FF_CMP_SATD` (avcodec.h).
pub const FF_CMP_SATD: i32 = 2;
/// `FF_CMP_DCT` (avcodec.h).
pub const FF_CMP_DCT: i32 = 3;
/// `FF_CMP_PSNR` (avcodec.h).
pub const FF_CMP_PSNR: i32 = 4;
/// `FF_CMP_BIT` (avcodec.h).
pub const FF_CMP_BIT: i32 = 5;
/// `FF_CMP_RD` (avcodec.h).
pub const FF_CMP_RD: i32 = 6;
/// `FF_CMP_ZERO` (avcodec.h).
pub const FF_CMP_ZERO: i32 = 7;
/// `FF_CMP_VSAD` (avcodec.h).
pub const FF_CMP_VSAD: i32 = 8;
/// `FF_CMP_VSSE` (avcodec.h).
pub const FF_CMP_VSSE: i32 = 9;
/// `FF_CMP_NSSE` (avcodec.h).
pub const FF_CMP_NSSE: i32 = 10;
/// `FF_CMP_W53` (avcodec.h).
pub const FF_CMP_W53: i32 = 11;
/// `FF_CMP_W97` (avcodec.h).
pub const FF_CMP_W97: i32 = 12;
/// `FF_CMP_DCTMAX` (avcodec.h).
pub const FF_CMP_DCTMAX: i32 = 13;
/// `FF_CMP_DCT264` (avcodec.h).
pub const FF_CMP_DCT264: i32 = 14;
/// `FF_CMP_MEDIAN_SAD` (avcodec.h).
pub const FF_CMP_MEDIAN_SAD: i32 = 15;
/// `FF_CMP_CHROMA` (avcodec.h).
pub const FF_CMP_CHROMA: i32 = 256;

/// `FF_MB_DECISION_SIMPLE` (avcodec.h).
pub const FF_MB_DECISION_SIMPLE: i32 = 0;
/// `FF_LAMBDA_SHIFT` (libavutil/avutil.h).
pub const FF_LAMBDA_SHIFT: i32 = 7;
/// `MAX_FCODE` (mpegvideoenc.h).
pub const MAX_FCODE: usize = 7;

/// `CANDIDATE_MB_TYPE_INTRA` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_INTRA: u32 = 1 << 0;
/// `CANDIDATE_MB_TYPE_INTER` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_INTER: u32 = 1 << 1;
/// `CANDIDATE_MB_TYPE_INTER4V` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_INTER4V: u32 = 1 << 2;
/// `CANDIDATE_MB_TYPE_SKIPPED` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_SKIPPED: u32 = 1 << 3;
/// `CANDIDATE_MB_TYPE_DIRECT` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_DIRECT: u32 = 1 << 4;
/// `CANDIDATE_MB_TYPE_FORWARD` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_FORWARD: u32 = 1 << 5;
/// `CANDIDATE_MB_TYPE_BACKWARD` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_BACKWARD: u32 = 1 << 6;
/// `CANDIDATE_MB_TYPE_BIDIR` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_BIDIR: u32 = 1 << 7;
/// `CANDIDATE_MB_TYPE_INTER_I` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_INTER_I: u32 = 1 << 8;
/// `CANDIDATE_MB_TYPE_FORWARD_I` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_FORWARD_I: u32 = 1 << 9;
/// `CANDIDATE_MB_TYPE_BACKWARD_I` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_BACKWARD_I: u32 = 1 << 10;
/// `CANDIDATE_MB_TYPE_BIDIR_I` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_BIDIR_I: u32 = 1 << 11;
/// `CANDIDATE_MB_TYPE_DIRECT0` (mpegvideoenc.h).
pub const CANDIDATE_MB_TYPE_DIRECT0: u32 = 1 << 12;

/// `FF_MPV_FLAG_MV0` (mpegvideoenc.h).
pub const FF_MPV_FLAG_MV0: i32 = 0x0020;

/// `P_LEFT` (motion_est.c) — index into the `P[10][2]` predictor array.
const P_LEFT: usize = 1;
/// `P_TOP` (motion_est.c).
const P_TOP: usize = 2;
/// `P_TOPRIGHT` (motion_est.c).
const P_TOPRIGHT: usize = 3;
/// `P_MEDIAN` (motion_est.c).
const P_MEDIAN: usize = 4;
/// `P_MV1` (motion_est.c).
const P_MV1: usize = 9;

// ---------------------------------------------------------------------------
// Small helpers (mathops.h / mpegutils.h / common.h)
// ---------------------------------------------------------------------------

/// `median3_c` / `mid_pred` (mathops.h) — median of three.
#[inline]
pub fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

/// `ffabs` (mpegutils.h).
#[inline]
pub fn ffabs(v: i32) -> i32 {
    v.abs()
}

/// `ff_sqrt` — exact integer square root (libavutil/mathematics.c).
///
/// The C `mathops.h` version is table-driven; this bit-by-bit version
/// computes the identical `floor(sqrt(a))` for every `u32` input.
#[inline]
pub fn ff_sqrt(a: u32) -> u32 {
    if a <= 1 {
        return a;
    }
    let mut a = a as u64;
    let mut ret: u64 = 0;
    let mut i = 15i32;
    while i >= 0 {
        ret <<= 1;
        let t = ret + (1u64 << i);
        if a >= t {
            a -= t;
            ret += 1;
        }
        i -= 1;
    }
    ret as u32
}

// ---------------------------------------------------------------------------
// Pixel-slice helpers (C pointer arithmetic -> offsets into owned buffers)
// ---------------------------------------------------------------------------

/// C `c->src[index][plane]` as a slice.
#[inline]
fn me_src(c: &MotionEstContext, index: usize, plane: usize) -> &[u8] {
    &c.src_buf[plane][c.src[index][plane]..]
}

/// C `c->ref[index][plane]` as a slice (`index == 2` reads `ref2_buf`).
#[inline]
fn me_ref(c: &MotionEstContext, index: usize, plane: usize) -> &[u8] {
    let off = c.refp[index][plane];
    if index == 2 {
        &c.ref2_buf[plane][off..]
    } else {
        &c.ref_buf[plane][off..]
    }
}

/// C `c->src[index][plane]` copied (needed when `&mut s` is also passed).
#[inline]
fn me_src_vec(c: &MotionEstContext, index: usize, plane: usize) -> Vec<u8> {
    c.src_buf[plane][c.src[index][plane]..].to_vec()
}

/// C `c->ref[index][plane]` copied.
#[inline]
fn me_ref_vec(c: &MotionEstContext, index: usize, plane: usize) -> Vec<u8> {
    let off = c.refp[index][plane];
    if index == 2 {
        c.ref2_buf[plane][off..].to_vec()
    } else {
        c.ref_buf[plane][off..].to_vec()
    }
}

/// C `c->ref[index][plane] + off` as a full-buffer slice + absolute offset.
/// Unlike [`me_ref`], the offset may be negative (the C reads into the
/// edge padding); the caller adds it to the MV offset before indexing.
#[inline]
fn me_ref_abs(c: &MotionEstContext, index: usize, plane: usize) -> (&[u8], isize) {
    let off = c.refp[index][plane] as isize;
    let buf = if index == 2 { &c.ref2_buf[plane] } else { &c.ref_buf[plane] };
    (buf, off)
}

/// C `c->src[index][plane]` as a full-buffer slice + absolute offset.
#[inline]
fn me_src_abs(c: &MotionEstContext, index: usize, plane: usize) -> (&[u8], isize) {
    (&c.src_buf[plane], c.src[index][plane] as isize)
}

/// C `index & (ME_MAP_SIZE-1)` for a possibly-negative i32 index.
#[inline]
fn me_map_index(i: i32) -> usize {
    (i as u32 & (ME_MAP_SIZE as u32 - 1)) as usize
}

/// C `ref[8]` inside `cmp_direct_inline`: the flattened
/// `c->ref[ref_index + 2][0]` (second reference).  Only `ref_index == 0`
/// is used by upstream (direct mode), giving `c->ref[2][0]`.
#[inline]
fn me_ref_flat8(c: &MotionEstContext, ref_index: usize, plane: usize) -> &[u8] {
    let idx = ref_index + 2;
    let off = c.refp[idx][0];
    if idx == 2 {
        &c.ref2_buf[plane][off..]
    } else {
        &c.ref_buf[plane][off..]
    }
}

/// Read `s->c.cur_pic.motion_val[0][idx]` (C `int16_t (*)[2]`).
#[inline]
fn cur_mv(s: &MPVEncContext, idx: isize) -> [i16; 2] {
    let pic = s.c.cur_pic.ptr.as_ref().expect("cur_pic.ptr");
    let b = pic.borrow();
    let mv: &OffTable<[i16; 2]> = &b.motion_val_base[0];
    mv.base[(mv.off as isize + idx) as usize]
}

/// Write `s->c.cur_pic.motion_val[0][idx]`.
#[inline]
fn cur_mv_set(s: &MPVEncContext, idx: isize, v: [i16; 2]) {
    let pic = s.c.cur_pic.ptr.as_ref().expect("cur_pic.ptr");
    let mut b = pic.borrow_mut();
    let off = b.motion_val_base[0].off as isize + idx;
    b.motion_val_base[0].base[off as usize] = v;
}

/// Read `s->c.next_pic.motion_val[0][idx]`.
#[inline]
fn next_mv(s: &MPVEncContext, idx: isize) -> [i16; 2] {
    let pic = s.c.next_pic.ptr.as_ref().expect("next_pic.ptr");
    let b = pic.borrow();
    let mv: &OffTable<[i16; 2]> = &b.motion_val_base[0];
    mv.base[(mv.off as isize + idx) as usize]
}

/// Read `s->c.next_pic.mb_type[idx]` (C `uint32_t *`).
#[inline]
fn next_mb_type(s: &MPVEncContext, idx: isize) -> u32 {
    let pic = s.c.next_pic.ptr.as_ref().expect("next_pic.ptr");
    let b = pic.borrow();
    let off = b.mb_type_off as isize + idx;
    b.mb_type_base[off as usize]
}

/// Read `s->c.next_pic.mbskip_table[idx]` (C `uint8_t *`).
#[inline]
fn next_mbskip(s: &MPVEncContext, idx: isize) -> u8 {
    let pic = s.c.next_pic.ptr.as_ref().expect("next_pic.ptr");
    let b = pic.borrow();
    b.mbskip_table[idx as usize]
}

/// Write `s->c.cur_pic.mb_type[idx]` (C `uint32_t *`).
#[inline]
fn cur_mb_type_set(s: &MPVEncContext, idx: isize, v: u32) {
    let pic = s.c.cur_pic.ptr.as_ref().expect("cur_pic.ptr");
    let mut b = pic.borrow_mut();
    let off = b.mb_type_off as isize + idx;
    b.mb_type_base[off as usize] = v;
}

// ---------------------------------------------------------------------------
// motion_est.c — update_map_generation / Minima / init_ref / get_flags
// ---------------------------------------------------------------------------

/// `update_map_generation` (motion_est.c).
pub fn update_map_generation(c: &mut MotionEstContext) -> u32 {
    c.map_generation = c.map_generation.wrapping_add(1 << (ME_MAP_MV_BITS * 2));
    if c.map_generation == 0 {
        c.map_generation = 1 << (ME_MAP_MV_BITS * 2);
        c.map.fill(0);
    }
    c.map_generation
}

/// `Minima` (motion_est.c) — shape adaptive search entry.
#[derive(Clone, Copy, Default)]
pub struct Minima {
    pub height: i32,
    pub x: i32,
    pub y: i32,
    pub checked: i32,
}

/// `minima_cmp` (motion_est.c) — `qsort` comparator.
pub fn minima_cmp(a: &Minima, b: &Minima) -> std::cmp::Ordering {
    a.height.cmp(&b.height)
}

/// `init_ref` (motion_est.c).
///
/// The C version takes `uint8_t *const src[3]` picture pointers; the crate
/// model passes the byte offset of each plane origin inside the owning
/// `src_buf` / `ref_buf` / `ref2_buf` instead.
pub fn init_ref(c: &mut MotionEstContext, src_off: [usize; 3], ref_off: [usize; 3], ref2_off: [usize; 3], x: i32, y: i32, ref_index: i32) {
    let offset = [
        y as isize * c.stride as isize + x as isize,
        (y as isize * c.uvstride as isize + x as isize) >> 1,
        (y as isize * c.uvstride as isize + x as isize) >> 1,
    ];
    for i in 0..3 {
        c.src[0][i] = (src_off[i] as isize + offset[i]) as usize;
        c.refp[0][i] = (ref_off[i] as isize + offset[i]) as usize;
    }
    if ref_index != 0 {
        for i in 0..3 {
            c.refp[ref_index as usize][i] = (ref2_off[i] as isize + offset[i]) as usize;
        }
    }
}

/// `get_flags` (motion_est.c).
pub fn get_flags(c: &MotionEstContext, direct: bool, chroma: bool) -> i32 {
    (if c.avctx_flags & AV_CODEC_FLAG_QPEL != 0 { FLAG_QPEL } else { 0 })
        + i32::from(direct) * FLAG_DIRECT
        + i32::from(chroma) * FLAG_CHROMA
}

// ---------------------------------------------------------------------------
// motion_est.c — cmp_direct_inline / cmp_inline / cmp family
// ---------------------------------------------------------------------------

/// `cmp_direct_inline` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn cmp_direct_inline(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    subx: i32,
    suby: i32,
    _size: i32,
    _h: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    _chroma_cmp_func: MeCmpFunc,
    qpel: i32,
) -> i32 {
    let stride = s.me.stride;
    let hx = subx + x * (1 << (1 + qpel));
    let hy = suby + y * (1 << (1 + qpel));
    let mut temp = std::mem::take(&mut s.me.temp);
    let d;
    if x >= s.me.xmin && hx <= s.me.xmax << (qpel + 1) && y >= s.me.ymin && hy <= s.me.ymax << (qpel + 1) {
        let time_pp = s.c.pp_time;
        let time_pb = s.c.pb_time;
        let mask = 2 * qpel + 1;
        if s.c.mv_type == MV_TYPE_8X8 {
            for i in 0..4 {
                let fx = s.me.direct_basis_mv[i][0] + hx;
                let fy = s.me.direct_basis_mv[i][1] + hy;
                let bx = if hx != 0 {
                    fx - s.me.co_located_mv[i][0]
                } else {
                    s.me.co_located_mv[i][0] * (time_pb - time_pp) / time_pp + ((i as i32 & 1) << (qpel + 4))
                };
                let by = if hy != 0 {
                    fy - s.me.co_located_mv[i][1]
                } else {
                    s.me.co_located_mv[i][1] * (time_pb - time_pp) / time_pp + ((i as i32 >> 1) << (qpel + 4))
                };
                let fxy = (fx & mask) + ((fy & mask) << (qpel + 1));
                let bxy = (bx & mask) + ((by & mask) << (qpel + 1));
                let o = 8 * (i as i32 & 1) + 8 * stride * (i as i32 >> 1);
                let dst = &mut temp[o as usize..];
                if qpel != 0 {
                    let put = s.me.qpel_put[1][fxy as usize].unwrap();
                    let avg = s.me.qpel_avg[1][bxy as usize].unwrap();
                    let src = me_ref(&s.me, ref_index as usize, 0);
                    (put)(dst, &src[((fx >> 2) + (fy >> 2) * stride) as usize..], stride as isize);
                    let src8 = me_ref_flat8(&s.me, ref_index as usize, 0);
                    avg(dst, &src8[((bx >> 2) + (by >> 2) * stride) as usize..], stride as isize);
                } else {
                    let put = s.me.hpel_put[1][fxy as usize].unwrap();
                    let avg = s.me.hpel_avg[1][bxy as usize].unwrap();
                    let src = me_ref(&s.me, ref_index as usize, 0);
                    (put)(dst, &src[((fx >> 1) + (fy >> 1) * stride) as usize..], stride as isize, 8);
                    let src8 = me_ref_flat8(&s.me, ref_index as usize, 0);
                    avg(dst, &src8[((bx >> 1) + (by >> 1) * stride) as usize..], stride as isize, 8);
                }
            }
        } else {
            let fx = s.me.direct_basis_mv[0][0] + hx;
            let fy = s.me.direct_basis_mv[0][1] + hy;
            let bx = if hx != 0 {
                fx - s.me.co_located_mv[0][0]
            } else {
                s.me.co_located_mv[0][0] * (time_pb - time_pp) / time_pp
            };
            let by = if hy != 0 {
                fy - s.me.co_located_mv[0][1]
            } else {
                s.me.co_located_mv[0][1] * (time_pb - time_pp) / time_pp
            };
            let fxy = (fx & mask) + ((fy & mask) << (qpel + 1));
            let bxy = (bx & mask) + ((by & mask) << (qpel + 1));
            let dst = &mut temp[..];
            if qpel != 0 {
                let put = s.me.qpel_put[1][fxy as usize].unwrap();
                let avg = s.me.qpel_avg[1][bxy as usize].unwrap();
                let src = me_ref(&s.me, ref_index as usize, 0);
                for (dx, dy) in [(0usize, 0usize), (8, 0), (0, 8 * stride as usize), (8, 8 * stride as usize)] {
                    (put)(&mut dst[dx + dy..], &src[((fx >> 2) + (fy >> 2) * stride) as usize + dx + dy..], stride as isize);
                }
                let src8 = me_ref_flat8(&s.me, ref_index as usize, 0);
                for (dx, dy) in [(0usize, 0usize), (8, 0), (0, 8 * stride as usize), (8, 8 * stride as usize)] {
                    avg(&mut dst[dx + dy..], &src8[((bx >> 2) + (by >> 2) * stride) as usize + dx + dy..], stride as isize);
                }
            } else {
                let put = s.me.hpel_put[0][fxy as usize].unwrap();
                let avg = s.me.hpel_avg[0][bxy as usize].unwrap();
                let src = me_ref(&s.me, ref_index as usize, 0);
                (put)(dst, &src[((fx >> 1) + (fy >> 1) * stride) as usize..], stride as isize, 16);
                let src8 = me_ref_flat8(&s.me, ref_index as usize, 0);
                avg(dst, &src8[((bx >> 1) + (by >> 1) * stride) as usize..], stride as isize, 16);
            }
        }
        let src = me_src_vec(&s.me, src_index as usize, 0);
        d = cmp_func(Some(s), &temp, &src, stride as isize, 16);
    } else {
        d = 256 * 256 * 256 * 32;
    }
    s.me.temp = temp;
    d
}

/// `cmp_inline` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn cmp_inline(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    subx: i32,
    suby: i32,
    size: i32,
    h: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    chroma_cmp_func: MeCmpFunc,
    qpel: i32,
    chroma: bool,
) -> i32 {
    let stride = s.me.stride;
    let uvstride = s.me.uvstride;
    let mut temp = std::mem::take(&mut s.me.temp);
    let dxy = subx + (suby << (1 + qpel));
    let hx = subx + x * (1 << (1 + qpel));
    let hy = suby + y * (1 << (1 + qpel));
    let mut d;
    let mut uvdxy = 0i32;
    if dxy != 0 {
        if qpel != 0 {
            // The Rust h264qpel kernels want `src` exactly 2 rows + 2
            // pixels before the block top-left (max negative 6-tap tap);
            // the C passes the block origin and reads neighbours with
            // pointer arithmetic.  Only snow routes the H.264 tables
            // through `qpel_put`, so only it shifts the slice back.
            let pre = if s.me.avctx_codec_id == AV_CODEC_ID_SNOW {
                (2 + 2 * stride) as isize
            } else {
                0
            };
            if (h << size) == 16 {
                let put = s.me.qpel_put[size as usize][dxy as usize].unwrap();
                let (src, soff) = me_ref_abs(&s.me, ref_index as usize, 0);
                let o = (soff + x as isize + y as isize * stride as isize - pre) as usize;
                (put)(&mut temp[..], &src[o..], stride as isize);
            } else if size == 0 && h == 8 {
                let put = s.me.qpel_put[1][dxy as usize].unwrap();
                let (src, soff) = me_ref_abs(&s.me, ref_index as usize, 0);
                let o = (soff + x as isize + y as isize * stride as isize - pre) as usize;
                (put)(&mut temp[..], &src[o..], stride as isize);
                (put)(&mut temp[8..], &src[o + 8..], stride as isize);
            }
            if chroma {
                let cx = hx / 2;
                let cy = hy / 2;
                let cx = (cx >> 1) | (cx & 1);
                let cy = (cy >> 1) | (cy & 1);
                uvdxy = (cx & 1) + 2 * (cy & 1);
            }
        } else {
            let put = s.me.hpel_put[size as usize][dxy as usize].unwrap();
            let (src, soff) = me_ref_abs(&s.me, ref_index as usize, 0);
            // The C `mc_block_hpel{dx}{dy}{b_w}` wrappers (snow.c `mca`)
            // subtract `HTAPS_MAX/2-1` rows+cols internally; the Rust
            // slice-based snow hpel callbacks instead receive a source
            // slice that already starts at that pre-prefixed position.
            // The plain hpeldsp kernels (other codecs) want the block
            // origin, so only snow shifts the slice back.
            let pre = if s.me.avctx_codec_id == AV_CODEC_ID_SNOW {
                (3 + 3 * stride) as isize
            } else {
                0
            };
            let o = (soff + x as isize + y as isize * stride as isize - pre) as usize;
            (put)(&mut temp[..], &src[o..], stride as isize, h);
            if chroma {
                uvdxy = dxy | (x & 1) | (2 * (y & 1));
            }
        }
        let src = me_src_vec(&s.me, src_index as usize, 0);
        d = cmp_func(Some(s), &temp, &src, stride as isize, h);
    } else {
        let (src, soff) = me_src_abs(&s.me, src_index as usize, 0);
        let (r, roff) = me_ref_abs(&s.me, ref_index as usize, 0);
        let ro = (roff + x as isize + y as isize * stride as isize) as usize;
        let src = src[soff.max(0) as usize..].to_vec();
        let r = r[ro..].to_vec();
        d = cmp_func(Some(s), &src, &r, stride as isize, h);
        if chroma {
            uvdxy = (x & 1) + 2 * (y & 1);
        }
    }
    if chroma {
        let uvtemp_off = 16 * stride;
        let put = s.me.hpel_put[(size + 1) as usize][uvdxy as usize].unwrap();
        let r1 = me_ref(&s.me, ref_index as usize, 1);
        let r2 = me_ref(&s.me, ref_index as usize, 2);
        let o1 = ((x >> 1) + (y >> 1) * uvstride) as usize;
        let t = &mut temp[uvtemp_off as usize..];
        (put)(&mut t[..], &r1[o1..], uvstride as isize, h >> 1);
        (put)(&mut t[8..], &r2[o1..], uvstride as isize, h >> 1);
        let src1 = me_src_vec(&s.me, src_index as usize, 1);
        let src2 = me_src_vec(&s.me, src_index as usize, 2);
        d += chroma_cmp_func(Some(s), &temp[uvtemp_off as usize..], &src1, uvstride as isize, h >> 1);
        d += chroma_cmp_func(Some(s), &temp[(uvtemp_off + 8) as usize..], &src2, uvstride as isize, h >> 1);
    }
    s.me.temp = temp;
    d
}

/// `cmp_simple` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn cmp_simple(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    chroma_cmp_func: MeCmpFunc,
) -> i32 {
    cmp_inline(s, x, y, 0, 0, 0, 16, ref_index, src_index, cmp_func, chroma_cmp_func, 0, false)
}

/// `cmp_fpel_internal` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn cmp_fpel_internal(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    size: i32,
    h: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    chroma_cmp_func: MeCmpFunc,
    flags: i32,
) -> i32 {
    if flags & FLAG_DIRECT != 0 {
        cmp_direct_inline(s, x, y, 0, 0, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, flags & FLAG_QPEL)
    } else {
        cmp_inline(s, x, y, 0, 0, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 0, flags & FLAG_CHROMA != 0)
    }
}

/// `cmp_internal` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn cmp_internal(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    subx: i32,
    suby: i32,
    size: i32,
    h: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    chroma_cmp_func: MeCmpFunc,
    flags: i32,
) -> i32 {
    if flags & FLAG_DIRECT != 0 {
        cmp_direct_inline(s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, flags & FLAG_QPEL)
    } else {
        cmp_inline(s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, flags & FLAG_QPEL, flags & FLAG_CHROMA != 0)
    }
}

/// `cmp` (motion_est.c).
///
/// The C `av_builtin_constant_p` specialisation is a performance hint only;
/// the runtime dispatch below is semantically identical.
#[allow(clippy::too_many_arguments)]
pub fn cmp(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    subx: i32,
    suby: i32,
    size: i32,
    h: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    chroma_cmp_func: MeCmpFunc,
    flags: i32,
) -> i32 {
    if subx == 0 && suby == 0 {
        cmp_fpel_internal(s, x, y, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, flags)
    } else {
        cmp_internal(s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, flags)
    }
}

/// `cmp_hpel` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn cmp_hpel(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    subx: i32,
    suby: i32,
    size: i32,
    h: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    chroma_cmp_func: MeCmpFunc,
    flags: i32,
) -> i32 {
    if flags & FLAG_DIRECT != 0 {
        cmp_direct_inline(s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 0)
    } else {
        cmp_inline(s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 0, flags & FLAG_CHROMA != 0)
    }
}

/// `cmp_qpel` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn cmp_qpel(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    subx: i32,
    suby: i32,
    size: i32,
    h: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    chroma_cmp_func: MeCmpFunc,
    flags: i32,
) -> i32 {
    if flags & FLAG_DIRECT != 0 {
        cmp_direct_inline(s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 1)
    } else {
        cmp_inline(s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 1, flags & FLAG_CHROMA != 0)
    }
}

/// `zero_cmp` (motion_est.c).
pub fn zero_cmp(_s: Option<&mut MPVEncContext>, _a: &[u8], _b: &[u8], _stride: isize, _h: i32) -> i32 {
    0
}

/// `zero_hpel` (motion_est.c).
pub fn zero_hpel(_a: &mut [u8], _b: &[u8], _stride: isize, _h: i32) {}

// ---------------------------------------------------------------------------
// motion_est.c — ff_me_init / ff_me_init_pic
// ---------------------------------------------------------------------------

/// `AVERROR(EINVAL)` (libavutil/error.h).
pub const AVERROR_EINVAL: i32 = -22;

/// `ff_me_init` (motion_est.c).
///
/// The C version stores the `AVCodecContext *` in `c->avctx`; the crate
/// snapshots the fields the ME code reads into `c.avctx_*`.  The H.261
/// `avctx->me_sub_cmp = avctx->me_cmp` fixup is applied to `avctx` first
/// so the snapshot (and the sub-pel selection) sees the adjusted value.
pub fn ff_me_init(c: &mut MotionEstContext, avctx: &mut Avctx, mecc: &MECmpContext, mpvenc: bool) -> i32 {
    let cache_size = (ME_MAP_SIZE >> ME_MAP_SHIFT).min(1 << ME_MAP_SHIFT);
    let dia_size = ffmax(ffabs(avctx.dia_size) & 255, ffabs(avctx.pre_dia_size) & 255);

    if ffmin(avctx.dia_size, avctx.pre_dia_size) < -ffmin(ME_MAP_SIZE as i32, MAX_SAB_SIZE as i32) {
        // av_log(avctx, AV_LOG_ERROR, "ME_MAP size is too small for SAB diamond\n");
        return AVERROR_EINVAL;
    }

    if avctx.codec_id == AV_CODEC_ID_H261 {
        avctx.me_sub_cmp = avctx.me_cmp;
    }

    c.avctx_flags = avctx.flags;
    c.avctx_me_cmp = avctx.me_cmp;
    c.avctx_me_sub_cmp = avctx.me_sub_cmp;
    c.avctx_mb_cmp = avctx.mb_cmp;
    c.avctx_dia_size = avctx.dia_size;
    c.avctx_me_subpel_quality = avctx.me_subpel_quality;
    c.avctx_mv0_threshold = avctx.mv0_threshold;
    c.avctx_last_predictor_count = avctx.last_predictor_count;
    c.avctx_me_range = avctx.me_range;
    c.avctx_codec_id = avctx.codec_id;
    c.avctx_strict_std_compliance = avctx.strict_std_compliance;
    c.avctx_bidir_refine = avctx.bidir_refine;

    // if (cache_size < 2 * dia_size) av_log(... "ME_MAP size may be a little small ...");
    let _ = cache_size < 2 * dia_size as usize;

    let mut ret = crate::mpegvideo_enc::ff_set_cmp(mecc, &mut c.me_pre_cmp, avctx.me_pre_cmp, mpvenc);
    ret |= crate::mpegvideo_enc::ff_set_cmp(mecc, &mut c.me_cmp, avctx.me_cmp, mpvenc);
    ret |= crate::mpegvideo_enc::ff_set_cmp(mecc, &mut c.me_sub_cmp, avctx.me_sub_cmp, mpvenc);
    ret |= crate::mpegvideo_enc::ff_set_cmp(mecc, &mut c.mb_cmp, avctx.mb_cmp, mpvenc);
    if ret < 0 {
        return ret;
    }

    c.sse = mecc.sse[0];
    c.pix_abs = mecc.pix_abs;

    c.flags = get_flags(c, false, avctx.me_cmp & FF_CMP_CHROMA != 0);
    c.sub_flags = get_flags(c, false, avctx.me_sub_cmp & FF_CMP_CHROMA != 0);
    c.mb_flags = get_flags(c, false, avctx.mb_cmp & FF_CMP_CHROMA != 0);

    if avctx.codec_id == AV_CODEC_ID_H261 {
        c.sub_motion_search = Some(no_sub_motion_search);
    } else if avctx.flags & AV_CODEC_FLAG_QPEL != 0 {
        c.sub_motion_search = Some(qpel_motion_search);
    } else if avctx.me_sub_cmp & FF_CMP_CHROMA != 0 {
        c.sub_motion_search = Some(hpel_motion_search);
    } else if avctx.me_sub_cmp == FF_CMP_SAD && avctx.me_cmp == FF_CMP_SAD && avctx.mb_cmp == FF_CMP_SAD {
        c.sub_motion_search = Some(sad_hpel_motion_search);
    } else {
        c.sub_motion_search = Some(hpel_motion_search);
    }

    /* 8x8 fullpel search would need a 4x4 chroma compare, which we do
     * not have yet, and even if we had, the motion estimation code
     * does not expect it. */
    if avctx.codec_id != AV_CODEC_ID_SNOW {
        if avctx.me_cmp & FF_CMP_CHROMA != 0 {
            c.me_cmp[2] = Some(zero_cmp);
        }
        if avctx.me_sub_cmp & FF_CMP_CHROMA != 0 && c.me_sub_cmp[2].is_none() {
            c.me_sub_cmp[2] = Some(zero_cmp);
        }
    }

    0
}

/// `ff_me_init_pic` (motion_est.c).
pub fn ff_me_init_pic(s: &mut MPVEncContext) {
    if s.me.avctx_flags & AV_CODEC_FLAG_QPEL != 0 {
        s.me.qpel_avg = s.c.qdsp.avg_qpel_pixels_tab.map(|row| row.map(Some));
        if s.c.no_rounding != 0 {
            s.me.qpel_put = s.c.qdsp.put_no_rnd_qpel_pixels_tab.map(|row| row.map(Some));
        } else {
            s.me.qpel_put = s.c.qdsp.put_qpel_pixels_tab.map(|row| row.map(Some));
        }
    }
    s.me.hpel_avg = s.c.hdsp.avg_pixels_tab.map(|row| row.map(Some));
    if s.c.no_rounding != 0 {
        let mut t = [[None; 4]; 4];
        for i in 0..3 {
            for j in 0..4 {
                t[i][j] = s.c.hdsp.put_no_rnd_pixels_tab[i][j];
            }
        }
        s.me.hpel_put = t;
    } else {
        s.me.hpel_put = s.c.hdsp.put_pixels_tab.map(|row| row.map(Some));
    }

    if s.c.linesize != 0 {
        s.me.stride = s.c.linesize as i32;
        s.me.uvstride = s.c.uvlinesize as i32;
    } else {
        s.me.stride = 16 * s.c.mb_width + 32;
        s.me.uvstride = 8 * s.c.mb_width + 16;
    }
    if s.c.codec_id != AV_CODEC_ID_SNOW {
        s.me.hpel_put[2][0] = Some(zero_hpel);
        s.me.hpel_put[2][1] = Some(zero_hpel);
        s.me.hpel_put[2][2] = Some(zero_hpel);
        s.me.hpel_put[2][3] = Some(zero_hpel);
    }
    /* Reset the average MB variance and scene change stats */
    s.me.scene_change_score = 0;
    s.me.mb_var_sum_temp = 0;
    s.me.mc_mb_var_sum_temp = 0;
}

// ---------------------------------------------------------------------------
// motion_est.c — CHECK_SAD_HALF_MV / sad_hpel_motion_search
// ---------------------------------------------------------------------------

/// `sad_hpel_motion_search` (motion_est.c).
///
/// Only reads `s.me` (the `pix_abs` / `score_map` / `mv_penalty` tables and
/// the src/ref planes), so it borrows `s.me` immutably; `mx_ptr` / `my_ptr`
/// are the only mutable outputs.
#[allow(unused_assignments)]
pub fn sad_hpel_motion_search(
    s: &mut MPVEncContext,
    mx_ptr: &mut i32,
    my_ptr: &mut i32,
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    size: i32,
    h: i32,
) -> i32 {
    let penalty_factor = s.me.sub_penalty_factor;
    let stride = s.me.stride;
    let xmin = s.me.xmin;
    let ymin = s.me.ymin;
    let xmax = s.me.xmax;
    let ymax = s.me.ymax;
    let mv_penalty = &s.me.current_mv_penalty;
    let pred_x = s.me.pred_x;
    let pred_y = s.me.pred_y;
    let pix_abs = &s.me.pix_abs;

    if s.me.skip != 0 {
        *mx_ptr = 0;
        *my_ptr = 0;
        return dmin;
    }

    let pix_off = s.me.src[src_index as usize][0];
    let pix = &s.me.src_buf[0][pix_off..];
    let ref_off = s.me.refp[ref_index as usize][0];
    let ref_buf = &s.me.ref_buf[0];

    let mut mx = *mx_ptr;
    let mut my = *my_ptr;
    let mut ptr: isize = ref_off as isize + (my * stride + mx) as isize;
    let mut dminh = dmin;

    if mx > xmin && mx < xmax && my > ymin && my < ymax {
        let mut dx = 0i32;
        let mut dy = 0i32;
        let index = my * (1 << ME_MAP_SHIFT) + mx;
        let t = s.me.score_map[me_map_index(index - (1 << ME_MAP_SHIFT))];
        let l = s.me.score_map[me_map_index(index - 1)];
        let r = s.me.score_map[me_map_index(index + 1)];
        let b = s.me.score_map[me_map_index(index + (1 << ME_MAP_SHIFT))];
        mx += mx;
        my += my;

        let pen_x = pred_x + mx;
        let pen_y = pred_y + my;

        ptr -= stride as isize;
        // CHECK_SAD_HALF_MV(suffix, x, y)
        macro_rules! check {
            ($x:expr, $y:expr) => {{
                let xx: i32 = $x;
                let yy: i32 = $y;
                let src = &ref_buf[(ptr + (xx >> 1) as isize) as usize..];
                let mut d = pix_abs[size as usize][(xx != 0) as usize + 2 * (yy != 0) as usize]
                    .unwrap()(None, pix, src, stride as isize, h);
                d += (mv_penalty[(pen_x + xx + MAX_DMV) as usize] + mv_penalty[(pen_y + yy + MAX_DMV) as usize]) * penalty_factor;
                if d < dminh {
                    dminh = d;
                    dx = xx;
                    dy = yy;
                }
            }};
        }
        if t <= b {
            check!(0, -1);
            if l <= r {
                check!(-1, -1);
                if t + r <= b + l {
                    check!(1, -1);
                    ptr += stride as isize;
                } else {
                    ptr += stride as isize;
                    check!(-1, 1);
                }
                check!(-1, 0);
            } else {
                check!(1, -1);
                if t + l <= b + r {
                    check!(-1, -1);
                    ptr += stride as isize;
                } else {
                    ptr += stride as isize;
                    check!(1, 1);
                }
                check!(1, 0);
            }
        } else {
            if l <= r {
                if t + l <= b + r {
                    check!(-1, -1);
                    ptr += stride as isize;
                } else {
                    ptr += stride as isize;
                    check!(1, 1);
                }
                check!(-1, 0);
                check!(-1, 1);
            } else {
                if t + r <= b + l {
                    check!(1, -1);
                    ptr += stride as isize;
                } else {
                    ptr += stride as isize;
                    check!(-1, 1);
                }
                check!(1, 0);
                check!(1, 1);
            }
            check!(0, 1);
        }
        mx += dx;
        my += dy;
    } else {
        mx += mx;
        my += my;
    }

    *mx_ptr = mx;
    *my_ptr = my;
    dminh
}

// ---------------------------------------------------------------------------
// motion_est.c — set_p_mv_tables / get_limits / init_mv4_ref
// ---------------------------------------------------------------------------

/// `set_p_mv_tables` (motion_est.c).
pub fn set_p_mv_tables(s: &mut MPVEncContext, mx: i32, my: i32, mv4: bool) {
    let xy = s.c.mb_x + s.c.mb_y * s.c.mb_stride;
    s.p_mv_table[xy as usize][0] = mx as i16;
    s.p_mv_table[xy as usize][1] = my as i16;

    /* has already been set to the 4 MV if 4MV is done */
    if mv4 {
        let mot_xy = s.c.block_index[0];
        cur_mv_set(s, mot_xy as isize, [mx as i16, my as i16]);
        cur_mv_set(s, mot_xy as isize + 1, [mx as i16, my as i16]);
        let b8 = s.c.b8_stride;
        cur_mv_set(s, mot_xy as isize + b8 as isize, [mx as i16, my as i16]);
        cur_mv_set(s, mot_xy as isize + b8 as isize + 1, [mx as i16, my as i16]);
    }
}

/// `get_limits` (motion_est.c) — get fullpel ME search limits.
pub fn get_limits(s: &mut MPVEncContext, x: i32, y: i32, bframe: bool) {
    let mut range = s.me.avctx_me_range >> (1 + i32::from(s.me.flags & FLAG_QPEL != 0));
    let max_range = MAX_MV >> (1 + i32::from(s.me.flags & FLAG_QPEL != 0));
    if s.me.unrestricted_mv != 0 {
        s.me.xmin = -x - 16;
        s.me.ymin = -y - 16;
        s.me.xmax = -x + s.c.width;
        s.me.ymax = -y + s.c.height;
    } else if !bframe && s.c.out_format == FMT_H261 {
        // Search range of H.261 is different from other codec standards
        s.me.xmin = if x > 15 { -15 } else { 0 };
        s.me.ymin = if y > 15 { -15 } else { 0 };
        s.me.xmax = if x < s.c.mb_width * 16 - 16 { 15 } else { 0 };
        s.me.ymax = if y < s.c.mb_height * 16 - 16 { 15 } else { 0 };
    } else {
        s.me.xmin = -x;
        s.me.ymin = -y;
        s.me.xmax = -x + s.c.mb_width * 16 - 16;
        s.me.ymax = -y + s.c.mb_height * 16 - 16;
    }
    if range == 0 || range > max_range {
        range = max_range;
    }
    if range != 0 {
        s.me.xmin = ffmax(s.me.xmin, -range);
        s.me.xmax = ffmin(s.me.xmax, range);
        s.me.ymin = ffmax(s.me.ymin, -range);
        s.me.ymax = ffmin(s.me.ymax, range);
    }
}

/// `init_mv4_ref` (motion_est.c).
pub fn init_mv4_ref(c: &mut MotionEstContext) {
    let stride = c.stride;
    let b0 = c.refp[0][0];
    c.refp[1][0] = b0 + 8;
    c.refp[2][0] = b0 + 8 * stride as usize;
    c.refp[3][0] = c.refp[2][0] + 8;
    let s0 = c.src[0][0];
    c.src[1][0] = s0 + 8;
    c.src[2][0] = s0 + 8 * stride as usize;
    c.src[3][0] = c.src[2][0] + 8;
}

// ---------------------------------------------------------------------------
// motion_est.c — h263_mv4_search
// ---------------------------------------------------------------------------

/// `h263_mv4_search` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn h263_mv4_search(s: &mut MPVEncContext, mx: i32, my: i32, shift: i32) -> i32 {
    let size = 1;
    let h = 8;
    let stride = s.me.stride;
    let mut dmin_sum = 0i32;
    let mut mx4_sum = 0i32;
    let mut my4_sum = 0i32;
    let mut same = true;
    let mv_penalty = s.me.current_mv_penalty.clone();
    let safety_clipping = s.me.unrestricted_mv != 0 && s.c.width & 15 != 0 && s.c.height & 15 != 0;
    let mut scratchpad = std::mem::take(&mut s.me.scratchpad);

    init_mv4_ref(&mut s.me);

    for block in 0..4 {
        let mut mx4 = 0i32;
        let mut my4 = 0i32;
        let pred_x4;
        let pred_y4;
        let mut dmin4;
        const OFF: [i32; 4] = [2, 1, 1, -1];
        let mot_stride = s.c.b8_stride;
        let mot_xy = s.c.block_index[block as usize];

        if safety_clipping {
            s.me.xmax = -16 * s.c.mb_x + s.c.width - 8 * (block & 1);
            s.me.ymax = -16 * s.c.mb_y + s.c.height - 8 * (block >> 1);
        }

        let mut p = [[0i32; 2]; 10];
        let p_left_raw = cur_mv(s, mot_xy as isize - 1);
        let mut p_left = [p_left_raw[0] as i32, p_left_raw[1] as i32];
        if p_left[0] > s.me.xmax * (1 << shift) {
            p_left[0] = s.me.xmax * (1 << shift);
        }
        p[P_LEFT] = p_left;

        /* special case for first line */
        if s.c.first_slice_line != 0 && block < 2 {
            s.me.pred_x = p_left[0];
            s.me.pred_y = p_left[1];
            pred_x4 = p_left[0];
            pred_y4 = p_left[1];
        } else {
            let p_top_raw = cur_mv(s, mot_xy as isize - mot_stride as isize);
            let p_topright_raw = cur_mv(s, mot_xy as isize - mot_stride as isize + OFF[block as usize] as isize);
            let mut p_top = [p_top_raw[0] as i32, p_top_raw[1] as i32];
            let mut p_topright = [p_topright_raw[0] as i32, p_topright_raw[1] as i32];
            if p_top[1] > s.me.ymax * (1 << shift) {
                p_top[1] = s.me.ymax * (1 << shift);
            }
            if p_topright[0] < s.me.xmin * (1 << shift) {
                p_topright[0] = s.me.xmin * (1 << shift);
            }
            if p_topright[0] > s.me.xmax * (1 << shift) {
                p_topright[0] = s.me.xmax * (1 << shift);
            }
            if p_topright[1] > s.me.ymax * (1 << shift) {
                p_topright[1] = s.me.ymax * (1 << shift);
            }
            p[P_TOP] = p_top;
            p[P_TOPRIGHT] = p_topright;
            p[P_MEDIAN] = [
                mid_pred(p_left[0], p_top[0], p_topright[0]),
                mid_pred(p_left[1], p_top[1], p_topright[1]),
            ];
            s.me.pred_x = p[P_MEDIAN][0];
            s.me.pred_y = p[P_MEDIAN][1];
            pred_x4 = p[P_MEDIAN][0];
            pred_y4 = p[P_MEDIAN][1];
        }
        p[P_MV1] = [mx, my];
        if safety_clipping {
            for i in 1..10 {
                if s.c.first_slice_line != 0 && block < 2 && i > 1 && i < 9 {
                    continue;
                }
                if i > 4 && i < 9 {
                    continue;
                }
                if p[i][0] > s.me.xmax * (1 << shift) {
                    p[i][0] = s.me.xmax * (1 << shift);
                }
                if p[i][1] > s.me.ymax * (1 << shift) {
                    p[i][1] = s.me.ymax * (1 << shift);
                }
            }
        }

        let pmv = s.p_mv_table.clone();
        dmin4 = epzs_motion_search2(s, &mut mx4, &mut my4, &mut p, block, block, &pmv, (1 << 16) >> shift, 1);

        let sub = s.me.sub_motion_search.unwrap();
        dmin4 = sub(s, &mut mx4, &mut my4, dmin4, block, block, size, h);

        if s.me.me_sub_cmp[0] != s.me.mb_cmp[0] {
            let offset = ((block & 1) + (block >> 1) * stride) * 8;
            if s.c.quarter_sample != 0 {
                let refp = s.me.refp[block as usize][0];
                let dxy = ((my4 & 3) << 2) | (mx4 & 3);
                let put = s.me.qpel_put[1][dxy as usize].unwrap();
                let src = &s.me.ref_buf[0][(refp + (mx4 >> 2) as usize + (my4 >> 2) as usize * stride as usize)..];
                (put)(&mut scratchpad[offset as usize..], src, stride as isize);
            } else {
                let refp = s.me.refp[block as usize][0];
                let dxy = ((my4 & 1) << 1) | (mx4 & 1);
                let put = s.me.hpel_put[1][dxy as usize].unwrap();
                let src = &s.me.ref_buf[0][(refp + (mx4 >> 1) as usize + (my4 >> 1) as usize * stride as usize)..];
                (put)(&mut scratchpad[offset as usize..], src, stride as isize, h);
            }
            dmin_sum += (mv_penalty[(mx4 - pred_x4 + MAX_DMV) as usize] + mv_penalty[(my4 - pred_y4 + MAX_DMV) as usize]) * s.me.mb_penalty_factor;
        } else {
            dmin_sum += dmin4;
        }

        if s.c.quarter_sample != 0 {
            mx4_sum += mx4 / 2;
            my4_sum += my4 / 2;
        } else {
            mx4_sum += mx4;
            my4_sum += my4;
        }

        cur_mv_set(s, s.c.block_index[block as usize] as isize, [mx4 as i16, my4 as i16]);

        if mx4 != mx || my4 != my {
            same = false;
        }
    }

    if same {
        s.me.scratchpad = scratchpad;
        return i32::MAX;
    }

    if s.me.me_sub_cmp[0] != s.me.mb_cmp[0] {
        let src = s.new_pic.plane(0)[(s.c.mb_x * 16 + s.c.mb_y * 16 * stride) as usize..].to_vec();
        let cmp = s.me.mb_cmp[0].unwrap();
        dmin_sum += cmp(Some(s), &src, &scratchpad, stride as isize, 16);
    }

    if s.me.avctx_mb_cmp & FF_CMP_CHROMA != 0 {
        let mx_chroma = crate::mpegvideo_enc::ff_h263_round_chroma(mx4_sum);
        let my_chroma = crate::mpegvideo_enc::ff_h263_round_chroma(my4_sum);
        let dxy = ((my_chroma & 1) << 1) | (mx_chroma & 1);
        let offset = (s.c.mb_x * 8 + (mx_chroma >> 1)) + (s.c.mb_y * 8 + (my_chroma >> 1)) * s.c.uvlinesize as i32;
        let offset = offset as usize;
        let put = s.me.hpel_put[1][dxy as usize].unwrap();
        {
            let src1 = &s.me.ref_buf[1][offset..];
            let src2 = &s.me.ref_buf[2][offset..];
            (put)(&mut scratchpad[..], src1, s.c.uvlinesize, 8);
            (put)(&mut scratchpad[8..], src2, s.c.uvlinesize, 8);
        }
        let n1 = s.new_pic.plane(1)[(s.c.mb_x * 8 + s.c.mb_y * 8 * s.c.uvlinesize as i32) as usize..].to_vec();
        let n2 = s.new_pic.plane(2)[(s.c.mb_x * 8 + s.c.mb_y * 8 * s.c.uvlinesize as i32) as usize..].to_vec();
        let cmp1 = s.me.mb_cmp[1].unwrap();
        let uvl = s.c.uvlinesize;
        dmin_sum += cmp1(Some(s), &n1, &scratchpad, uvl, 8);
        dmin_sum += cmp1(Some(s), &n2, &scratchpad[8..], uvl, 8);
    }

    s.me.pred_x = mx;
    s.me.pred_y = my;
    s.me.scratchpad = scratchpad;

    if s.me.avctx_mb_cmp & 0xFF == FF_CMP_RD {
        dmin_sum
    } else {
        dmin_sum + 11 * s.me.mb_penalty_factor
    }
}

// ---------------------------------------------------------------------------
// motion_est.c — init_interlaced_ref / interlaced_search
// ---------------------------------------------------------------------------

/// `init_interlaced_ref` (motion_est.c).
pub fn init_interlaced_ref(s: &mut MPVEncContext, ref_index: i32) {
    let ls = s.c.linesize as i32;
    let uvs = s.c.uvlinesize as i32;
    let b = s.me.refp[ref_index as usize][0];
    s.me.refp[(1 + ref_index) as usize][0] = b + ls as usize;
    let s0 = s.me.src[0][0];
    s.me.src[1][0] = s0 + ls as usize;
    if s.me.flags & FLAG_CHROMA != 0 {
        let b1 = s.me.refp[ref_index as usize][1];
        let b2 = s.me.refp[ref_index as usize][2];
        s.me.refp[(1 + ref_index) as usize][1] = b1 + uvs as usize;
        s.me.refp[(1 + ref_index) as usize][2] = b2 + uvs as usize;
        let s1 = s.me.src[0][1];
        let s2 = s.me.src[0][2];
        s.me.src[1][1] = s1 + uvs as usize;
        s.me.src[1][2] = s2 + uvs as usize;
    }
}

/// `interlaced_search` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn interlaced_search(
    s: &mut MPVEncContext,
    ref_index: i32,
    mv_tables: &mut [[Vec<[i16; 2]>; 2]; 2],
    field_select_tables: &mut [Vec<u8>; 2],
    mx: i32,
    my: i32,
    user_field_select: bool,
) -> i32 {
    let size = 0;
    let h = 8;
    let mut dmin_sum = 0i32;
    let mut same = true;
    let stride = 2 * s.c.linesize;
    let mot_stride = s.c.mb_stride;
    let xy = s.c.mb_x + s.c.mb_y * mot_stride;
    s.me.ymin >>= 1;
    s.me.ymax >>= 1;
    s.me.stride <<= 1;
    s.me.uvstride <<= 1;
    init_interlaced_ref(s, ref_index);
    let mv_penalty = s.me.current_mv_penalty.clone();
    let mut scratchpad = std::mem::take(&mut s.me.scratchpad);

    for block in 0..2 {
        let mut best_dmin = i32::MAX;
        let mut best_field = -1i32;

        for field_select in 0..2 {
            let mut dmin;
            let mut mx_i = 0i32;
            let mut my_i = 0i32;
            if user_field_select && field_select_tables[block as usize][xy as usize] != field_select as u8 {
                continue;
            }
            let mut p = [[0i32; 2]; 10];
            let t = &mv_tables[block as usize][field_select as usize];
            let p_left_raw = t[(xy - 1) as usize];
            let p_top_raw = t[(xy - mot_stride) as usize];
            let p_topright_raw = t[(xy - mot_stride + 1) as usize];
            let mut p_left = [p_left_raw[0] as i32, p_left_raw[1] as i32];
            let p_top = [p_top_raw[0] as i32, p_top_raw[1] as i32];
            let mut p_topright = [p_topright_raw[0] as i32, p_topright_raw[1] as i32];
            if p_left[0] > s.me.xmax << 1 {
                p_left[0] = s.me.xmax << 1;
            }
            s.me.pred_x = p_left[0];
            s.me.pred_y = p_left[1];
            if s.c.first_slice_line == 0 {
                if p_topright[0] < s.me.xmin * 2 {
                    p_topright[0] = s.me.xmin * 2;
                }
                if p_topright[0] > s.me.xmax << 1 {
                    p_topright[0] = s.me.xmax << 1;
                }
                if p_topright[1] > s.me.ymax << 1 {
                    p_topright[1] = s.me.ymax << 1;
                }
                p[P_TOP] = p_top;
                p[P_TOPRIGHT] = p_topright;
                p[P_MEDIAN] = [
                    mid_pred(p_left[0], p_top[0], p_topright[0]),
                    mid_pred(p_left[1], p_top[1], p_topright[1]),
                ];
            }
            p[P_MV1] = [mx, my / 2];
            p[P_LEFT] = p_left;
            dmin = epzs_motion_search2(s, &mut mx_i, &mut my_i, &mut p, block, field_select + ref_index, &mv_tables[block as usize][field_select as usize], (1 << 16) >> 1, 0);
            let sub = s.me.sub_motion_search.unwrap();
            dmin = sub(s, &mut mx_i, &mut my_i, dmin, block, field_select + ref_index, size, h);
            mv_tables[block as usize][field_select as usize][xy as usize][0] = mx_i as i16;
            mv_tables[block as usize][field_select as usize][xy as usize][1] = my_i as i16;

            if s.me.me_sub_cmp[0] != s.me.mb_cmp[0] {
                let dxy = ((my_i & 1) << 1) | (mx_i & 1);
                let refp = s.me.refp[(field_select + ref_index) as usize][0];
                let put = s.me.hpel_put[size as usize][dxy as usize].unwrap();
                let src = &s.me.ref_buf[0][(refp + (mx_i >> 1) as usize + (my_i >> 1) as usize * stride as usize)..];
                (put)(&mut scratchpad[..], src, stride, h);
                let src0 = s.me.src_buf[block as usize].clone();
                let cmp = s.me.mb_cmp[size as usize].unwrap();
                dmin = cmp(Some(s), &src0, &scratchpad, stride, h);
                dmin += (mv_penalty[(mx_i - s.me.pred_x + MAX_DMV) as usize] + mv_penalty[(my_i - s.me.pred_y + MAX_DMV) as usize] + 1) * s.me.mb_penalty_factor;
            } else {
                dmin += s.me.mb_penalty_factor;
            }

            dmin += i32::from(field_select != block);
            if dmin < best_dmin {
                best_dmin = dmin;
                best_field = field_select;
            }
        }
        {
            let t = mv_tables[block as usize][best_field as usize][xy as usize];
            if t[0] != mx as i16 || t[1] & 1 != 0 || t[1] as i32 * 2 != my || best_field != block {
                same = false;
            }
        }
        field_select_tables[block as usize][xy as usize] = best_field as u8;
        dmin_sum += best_dmin;
    }

    s.me.ymin *= 2;
    s.me.ymax <<= 1;
    s.me.stride >>= 1;
    s.me.uvstride >>= 1;
    s.me.scratchpad = scratchpad;
    if same {
        return i32::MAX;
    }
    if s.me.avctx_mb_cmp & 0xFF == FF_CMP_RD {
        dmin_sum
    } else {
        dmin_sum + 11 * s.me.mb_penalty_factor
    }
}

// ---------------------------------------------------------------------------
// motion_est.c — get_penalty_factor
// ---------------------------------------------------------------------------

/// `get_penalty_factor` (motion_est.c).
pub fn get_penalty_factor(lambda: i32, lambda2: i32, typ: i32) -> i32 {
    match typ & 0xFF {
        FF_CMP_DCT => (3 * lambda) >> (FF_LAMBDA_SHIFT + 1),
        FF_CMP_W53 => (4 * lambda) >> FF_LAMBDA_SHIFT,
        FF_CMP_W97 => (2 * lambda) >> FF_LAMBDA_SHIFT,
        FF_CMP_SATD | FF_CMP_DCT264 => (2 * lambda) >> FF_LAMBDA_SHIFT,
        FF_CMP_RD | FF_CMP_PSNR | FF_CMP_SSE | FF_CMP_NSSE => lambda2 >> FF_LAMBDA_SHIFT,
        FF_CMP_BIT | FF_CMP_MEDIAN_SAD => 1,
        _ => lambda >> FF_LAMBDA_SHIFT,
    }
}

// ---------------------------------------------------------------------------
// motion_est.c — ff_estimate_p_frame_motion
// ---------------------------------------------------------------------------

/// `ff_estimate_p_frame_motion` (motion_est.c).
///
/// The C version calls `init_ref(c, s->new_pic->data, s->c.last_pic.data,
/// NULL, ...)`; the crate model keeps the picture origins at offset 0 of
/// `src_buf` / `ref_buf` (see `ff_me_init_pic`), so the base offsets are
/// zero here.
pub fn ff_estimate_p_frame_motion(s: &mut MPVEncContext, mb_x: i32, mb_y: i32) {
    let shift = 1 + s.c.quarter_sample;
    let mut mx = 0i32;
    let mut my = 0i32;
    let mut dmin = 0i32;
    let mut p = [[0i32; 2]; 10];
    let mut mb_type = 0u32;

    init_ref(&mut s.me, [0; 3], [0; 3], [0; 3], 16 * mb_x, 16 * mb_y, 0);

    s.me.penalty_factor = get_penalty_factor(s.lambda as i32, s.lambda2 as i32, s.me.avctx_me_cmp);
    s.me.sub_penalty_factor = get_penalty_factor(s.lambda as i32, s.lambda2 as i32, s.me.avctx_me_sub_cmp);
    s.me.mb_penalty_factor = get_penalty_factor(s.lambda as i32, s.lambda2 as i32, s.me.avctx_mb_cmp);
    s.me.current_mv_penalty = s.me.mv_penalty[s.f_code as usize].to_vec();

    get_limits(s, 16 * mb_x, 16 * mb_y, false);
    s.me.skip = 0;

    /* intra / predictive decision */
    let pix_off = s.me.src[0][0];
    let sum;
    let varc;
    {
        let pix = &s.me.src_buf[0][pix_off..];
        let ls = s.c.linesize;
        sum = (s.mpvencdsp.pix_sum)(pix, ls);
        varc = (s.mpvencdsp.pix_norm1)(pix, ls) - ((((sum as u32) * (sum as u32)) >> 8) as i32) + 500;
    }
    let xy = (s.c.mb_stride * mb_y + mb_x) as usize;
    s.mb_mean[xy] = ((sum + 128) >> 8) as u8;
    s.mb_var[xy] = ((varc + 128) >> 8) as u16;
    s.me.mb_var_sum_temp += ((varc + 128) >> 8) as i64;

    if s.me.motion_est != FF_ME_ZERO {
        let mot_stride = s.c.b8_stride;
        let mot_xy = s.c.block_index[0];
        let p_left_raw = cur_mv(s, mot_xy as isize - 1);
        let mut p_left = [p_left_raw[0] as i32, p_left_raw[1] as i32];
        if p_left[0] > s.me.xmax << shift {
            p_left[0] = s.me.xmax << shift;
        }
        if s.c.first_slice_line == 0 {
            let p_top_raw = cur_mv(s, mot_xy as isize - mot_stride as isize);
            let p_topright_raw = cur_mv(s, mot_xy as isize - mot_stride as isize + 2);
            let mut p_top = [p_top_raw[0] as i32, p_top_raw[1] as i32];
            let mut p_topright = [p_topright_raw[0] as i32, p_topright_raw[1] as i32];
            if p_top[1] > s.me.ymax << shift {
                p_top[1] = s.me.ymax << shift;
            }
            if p_topright[0] < s.me.xmin << shift {
                p_topright[0] = s.me.xmin << shift;
            }
            if p_topright[1] > s.me.ymax << shift {
                p_topright[1] = s.me.ymax << shift;
            }
            p[P_MEDIAN] = [
                mid_pred(p_left[0], p_top[0], p_topright[0]),
                mid_pred(p_left[1], p_top[1], p_topright[1]),
            ];
            if s.c.out_format == FMT_H263 {
                s.me.pred_x = p[P_MEDIAN][0];
                s.me.pred_y = p[P_MEDIAN][1];
            } else {
                /* MPEG-1 at least */
                s.me.pred_x = p_left[0];
                s.me.pred_y = p_left[1];
            }
            p[P_TOP] = p_top;
            p[P_TOPRIGHT] = p_topright;
        } else {
            s.me.pred_x = p_left[0];
            s.me.pred_y = p_left[1];
        }
        p[P_LEFT] = p_left;
        let pmv = s.p_mv_table.clone();
        dmin = ff_epzs_motion_search(s, &mut mx, &mut my, &mut p, 0, 0, &pmv, (1 << 16) >> shift, 0, 16);
    }

    /* At this point (mx,my) are full-pel and the relative displacement */
    let ppix_off = s.me.refp[0][0] + (my * s.c.linesize as i32 + mx) as usize;
    let vard;
    {
        let pix = &s.me.src_buf[0][pix_off..];
        let ppix = &s.me.ref_buf[0][ppix_off..];
        vard = s.me.sse.unwrap()(None, pix, ppix, s.c.linesize, 16);
    }
    s.mc_mb_var[xy] = ((vard + 128) >> 8) as u16;
    s.me.mc_mb_var_sum_temp += ((vard + 128) >> 8) as i64;

    if s.c.avctx.mb_decision > FF_MB_DECISION_SIMPLE {
        let p_score = ffmin(vard, varc - 500 + (s.lambda2 >> FF_LAMBDA_SHIFT) as i32 * 100);
        let i_score = varc - 500 + (s.lambda2 >> FF_LAMBDA_SHIFT) as i32 * 20;
        s.me.scene_change_score = s.me.scene_change_score.wrapping_add(
            ff_sqrt(p_score as u32).wrapping_sub(ff_sqrt(i_score as u32)) as i32,
        );

        if vard * 2 + 200 * 256 > varc && s.intra_penalty == 0 {
            mb_type |= CANDIDATE_MB_TYPE_INTRA;
        }
        if varc * 2 + 200 * 256 > vard || s.c.qscale > 24 {
            mb_type |= CANDIDATE_MB_TYPE_INTER;
            let sub = s.me.sub_motion_search.unwrap();
            // C discards the return value here (dmin is passed by value).
            let _ = sub(s, &mut mx, &mut my, dmin, 0, 0, 0, 16);
            if s.mpv_flags & FF_MPV_FLAG_MV0 != 0 && (mx != 0 || my != 0) {
                mb_type |= CANDIDATE_MB_TYPE_SKIPPED;
            }
        } else {
            mx *= 1 << shift;
            my *= 1 << shift;
        }
        if s.c.avctx.flags & AV_CODEC_FLAG_4MV != 0 && s.me.skip == 0 && varc > 50 << 8 && vard > 10 << 8 {
            if h263_mv4_search(s, mx, my, shift) < i32::MAX {
                mb_type |= CANDIDATE_MB_TYPE_INTER4V;
            }
            set_p_mv_tables(s, mx, my, false);
        } else {
            set_p_mv_tables(s, mx, my, true);
        }
        if s.c.avctx.flags & AV_CODEC_FLAG_INTERLACED_ME != 0 && s.me.skip == 0 {
            let mut fst = s.p_field_select_table.clone();
            let mut pfmv = std::mem::take(&mut s.c.p_field_mv_table);
            let r = interlaced_search(s, 0, &mut pfmv, &mut fst, mx, my, false);
            s.c.p_field_mv_table = pfmv;
            if r < i32::MAX {
                mb_type |= CANDIDATE_MB_TYPE_INTER_I;
            }
        }
    } else {
        let mut intra_score;
        mb_type = CANDIDATE_MB_TYPE_INTER;

        let sub = s.me.sub_motion_search.unwrap();
        dmin = sub(s, &mut mx, &mut my, dmin, 0, 0, 0, 16);
        if s.me.avctx_me_sub_cmp != s.me.avctx_mb_cmp && s.me.skip == 0 {
            dmin = ff_get_mb_score(s, mx, my, 0, 0, 0, 16, 1);
        }

        if s.c.avctx.flags & AV_CODEC_FLAG_4MV != 0 && s.me.skip == 0 && varc > 50 << 8 && vard > 10 << 8 {
            let dmin4 = h263_mv4_search(s, mx, my, shift);
            if dmin4 < dmin {
                mb_type = CANDIDATE_MB_TYPE_INTER4V;
                dmin = dmin4;
            }
        }
        if s.c.avctx.flags & AV_CODEC_FLAG_INTERLACED_ME != 0 && s.me.skip == 0 {
            let mut fst = s.p_field_select_table.clone();
            let mut pfmv = std::mem::take(&mut s.c.p_field_mv_table);
            let dmin_i = interlaced_search(s, 0, &mut pfmv, &mut fst, mx, my, false);
            s.c.p_field_mv_table = pfmv;
            if dmin_i < dmin {
                mb_type = CANDIDATE_MB_TYPE_INTER_I;
                dmin = dmin_i;
            }
        }

        set_p_mv_tables(s, mx, my, mb_type != CANDIDATE_MB_TYPE_INTER4V);

        /* get intra luma score */
        if s.me.avctx_mb_cmp & 0xFF == FF_CMP_SSE {
            intra_score = varc - 500;
        } else {
            let mut mean = (sum + 128) >> 8;
            mean *= 0x0101_0101;
            let mut scratch = std::mem::take(&mut s.me.scratchpad);
            for i in 0..16 {
                let o = i as usize * s.c.linesize as usize;
                scratch[o..o + 4].copy_from_slice(&mean.to_le_bytes());
                scratch[o + 4..o + 8].copy_from_slice(&mean.to_le_bytes());
                scratch[o + 8..o + 12].copy_from_slice(&mean.to_le_bytes());
                scratch[o + 12..o + 16].copy_from_slice(&mean.to_le_bytes());
            }
            let pix = s.me.src_buf[0][pix_off..].to_vec();
            let cmp0 = s.me.mb_cmp[0].unwrap();
            let ls = s.c.linesize;
            intra_score = cmp0(Some(s), &scratch, &pix, ls, 16);
            s.me.scratchpad = scratch;
        }
        intra_score += s.me.mb_penalty_factor * 16 + s.intra_penalty;

        if intra_score < dmin {
            mb_type = CANDIDATE_MB_TYPE_INTRA;
            cur_mb_type_set(s, (mb_y * s.c.mb_stride + mb_x) as isize, CANDIDATE_MB_TYPE_INTRA);
        } else {
            cur_mb_type_set(s, (mb_y * s.c.mb_stride + mb_x) as isize, 0);
        }

        let p_score = ffmin(vard, varc - 500 + (s.lambda2 >> FF_LAMBDA_SHIFT) as i32 * 100);
        let i_score = varc - 500 + (s.lambda2 >> FF_LAMBDA_SHIFT) as i32 * 20;
        s.me.scene_change_score = s.me.scene_change_score.wrapping_add(
            ff_sqrt(p_score as u32).wrapping_sub(ff_sqrt(i_score as u32)) as i32,
        );
    }

    s.mb_type[(mb_y * s.c.mb_stride + mb_x) as usize] = mb_type as u16;
}

// ---------------------------------------------------------------------------
// motion_est.c — ff_pre_estimate_p_frame_motion
// ---------------------------------------------------------------------------

/// `ff_pre_estimate_p_frame_motion` (motion_est.c).
pub fn ff_pre_estimate_p_frame_motion(s: &mut MPVEncContext, mb_x: i32, mb_y: i32) -> i32 {
    let shift = 1 + s.c.quarter_sample;
    let xy = mb_x + mb_y * s.c.mb_stride;
    let mut mx = 0i32;
    let mut my = 0i32;
    let mut p = [[0i32; 2]; 10];
    let dmin;

    init_ref(&mut s.me, [0; 3], [0; 3], [0; 3], 16 * mb_x, 16 * mb_y, 0);

    s.me.pre_penalty_factor = get_penalty_factor(s.lambda as i32, s.lambda2 as i32, s.me.avctx_me_cmp);
    s.me.current_mv_penalty = s.me.mv_penalty[s.f_code as usize].to_vec();

    get_limits(s, 16 * mb_x, 16 * mb_y, false);
    s.me.skip = 0;

    let p_left = [
        ffmax(s.p_mv_table[(xy + 1) as usize][0] as i32, s.me.xmin * (1 << shift)),
        s.p_mv_table[(xy + 1) as usize][1] as i32,
    ];

    /* special case for first line */
    if s.c.first_slice_line != 0 {
        s.me.pred_x = p_left[0];
        s.me.pred_y = p_left[1];
        p[P_TOP] = [0, 0];
        p[P_TOPRIGHT] = [0, 0];
        p[P_MEDIAN] = [0, 0];
    } else {
        let p_top = [
            s.p_mv_table[(xy + s.c.mb_stride) as usize][0] as i32,
            s.p_mv_table[(xy + s.c.mb_stride) as usize][1] as i32,
        ];
        let mut p_topright = [
            s.p_mv_table[(xy + s.c.mb_stride - 1) as usize][0] as i32,
            s.p_mv_table[(xy + s.c.mb_stride - 1) as usize][1] as i32,
        ];
        if p_topright[0] > s.me.xmax << shift {
            p_topright[0] = s.me.xmax << shift;
        }
        if p_topright[1] < s.me.ymin << shift {
            p_topright[1] = s.me.ymin << shift;
        }
        p[P_TOP] = p_top;
        p[P_TOPRIGHT] = p_topright;
        p[P_MEDIAN] = [
            mid_pred(p_left[0], p_top[0], p_topright[0]),
            mid_pred(p_left[1], p_top[1], p_topright[1]),
        ];
        s.me.pred_x = p[P_MEDIAN][0];
        s.me.pred_y = p[P_MEDIAN][1];
    }
    p[P_LEFT] = p_left;

    let pmv = s.p_mv_table.clone();
    dmin = ff_epzs_motion_search(s, &mut mx, &mut my, &mut p, 0, 0, &pmv, (1 << 16) >> shift, 0, 16);

    s.p_mv_table[xy as usize][0] = (mx << shift) as i16;
    s.p_mv_table[xy as usize][1] = (my << shift) as i16;

    dmin
}

// ---------------------------------------------------------------------------
// motion_est.c — estimate_motion_b
// ---------------------------------------------------------------------------

/// `estimate_motion_b` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn estimate_motion_b(
    s: &mut MPVEncContext,
    mb_x: i32,
    mb_y: i32,
    mv_table: &mut Vec<[i16; 2]>,
    ref_index: i32,
    f_code: i32,
) -> i32 {
    let shift = 1 + s.c.quarter_sample;
    let mot_stride = s.c.mb_stride;
    let mot_xy = mb_y * mot_stride + mb_x;
    let mut mx = 0i32;
    let mut my = 0i32;
    let mut dmin = 0i32;
    let mut p = [[0i32; 2]; 10];

    s.me.current_mv_penalty = s.me.mv_penalty[f_code as usize].to_vec();

    get_limits(s, 16 * mb_x, 16 * mb_y, true);

    if s.me.motion_est != FF_ME_ZERO {
        let mut p_left = [mv_table[(mot_xy - 1) as usize][0] as i32, mv_table[(mot_xy - 1) as usize][1] as i32];
        if p_left[0] > s.me.xmax << shift {
            p_left[0] = s.me.xmax << shift;
        }
        if s.c.first_slice_line == 0 {
            let p_top = [mv_table[(mot_xy - mot_stride) as usize][0] as i32, mv_table[(mot_xy - mot_stride) as usize][1] as i32];
            let mut p_topright = [mv_table[(mot_xy - mot_stride + 1) as usize][0] as i32, mv_table[(mot_xy - mot_stride + 1) as usize][1] as i32];
            if p_topright[0] < s.me.xmin << shift {
                p_topright[0] = s.me.xmin << shift;
            }
            if p_topright[1] > s.me.ymax << shift {
                p_topright[1] = s.me.ymax << shift;
            }
            p[P_MEDIAN] = [
                mid_pred(p_left[0], p_top[0], p_topright[0]),
                mid_pred(p_left[1], p_top[1], p_topright[1]),
            ];
            p[P_TOP] = p_top;
            p[P_TOPRIGHT] = p_topright;
        }
        s.me.pred_x = p_left[0];
        s.me.pred_y = p_left[1];
        p[P_LEFT] = p_left;

        let pp = s.c.next_pic.ptr.as_ref().unwrap().borrow().f.pts - s.c.last_pic.ptr.as_ref().unwrap().borrow().f.pts;
        let pb = s.c.cur_pic.ptr.as_ref().unwrap().borrow().f.pts - s.c.last_pic.ptr.as_ref().unwrap().borrow().f.pts;
        // C: `if (mv_table == s->b_forw_mv_table)`.  The only caller passes
        // b_forw_mv_table with ref_index == 0 and b_back_mv_table with
        // ref_index == 2, so ref_index == 0 is equivalent (and avoids the
        // &mut s / &mut s.field double borrow).
        let is_forw = ref_index == 0;
        let mv_scale = if is_forw {
            (pb << (16 - shift)) / pp
        } else {
            (pb - pp) * (1 << (16 - shift)) / pp
        };
        let pmv = s.p_mv_table.clone();
        dmin = ff_epzs_motion_search(s, &mut mx, &mut my, &mut p, 0, ref_index, &pmv, mv_scale as i32, 0, 16);
    }

    let sub = s.me.sub_motion_search.unwrap();
    dmin = sub(s, &mut mx, &mut my, dmin, 0, ref_index, 0, 16);

    if s.me.avctx_me_sub_cmp != s.me.avctx_mb_cmp && s.me.skip == 0 {
        dmin = ff_get_mb_score(s, mx, my, 0, ref_index, 0, 16, 1);
    }

    mv_table[mot_xy as usize][0] = mx as i16;
    mv_table[mot_xy as usize][1] = my as i16;

    dmin
}

// ---------------------------------------------------------------------------
// motion_est.c — check_bidir_mv / bidir_refine
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

/// `check_bidir_mv` (motion_est.c).
#[allow(clippy::too_many_arguments)]
pub fn check_bidir_mv(
    s: &mut MPVEncContext,
    motion_fx: i32,
    motion_fy: i32,
    motion_bx: i32,
    motion_by: i32,
    pred_fx: i32,
    pred_fy: i32,
    pred_bx: i32,
    pred_by: i32,
    size: i32,
    h: i32,
) -> i32 {
    let stride = s.me.stride;
    let mv_penalty_f = s.me.mv_penalty[s.f_code as usize].clone();
    let mv_penalty_b = s.me.mv_penalty[s.b_code as usize].clone();
    let mut scratchpad = std::mem::take(&mut s.me.scratchpad);
    let mut dxy;
    let mut src_x;
    let mut src_y;
    let fbmin;

    if s.c.quarter_sample != 0 {
        dxy = ((motion_fy & 3) << 2) | (motion_fx & 3);
        src_x = motion_fx >> 2;
        src_y = motion_fy >> 2;
        let put = s.c.qdsp.put_qpel_pixels_tab[0][dxy as usize];
        let refp = s.me.refp[0][0];
        let src = &s.me.ref_buf[0][(refp + (src_y * stride + src_x) as usize)..];
        (put)(&mut scratchpad[..], src, stride as isize);
        dxy = ((motion_by & 3) << 2) | (motion_bx & 3);
        src_x = motion_bx >> 2;
        src_y = motion_by >> 2;
        let avg = s.c.qdsp.avg_qpel_pixels_tab[size as usize][dxy as usize];
        let ref2p = s.me.refp[2][0];
        let src = &s.me.ref2_buf[0][(ref2p + (src_y * stride + src_x) as usize)..];
        avg(&mut scratchpad[..], src, stride as isize);
    } else {
        dxy = ((motion_fy & 1) << 1) | (motion_fx & 1);
        src_x = motion_fx >> 1;
        src_y = motion_fy >> 1;
        let put = s.c.hdsp.put_pixels_tab[size as usize][dxy as usize];
        let refp = s.me.refp[0][0];
        let src = &s.me.ref_buf[0][(refp + (src_y * stride + src_x) as usize)..];
        (put)(&mut scratchpad[..], src, stride as isize, h);
        dxy = ((motion_by & 1) << 1) | (motion_bx & 1);
        src_x = motion_bx >> 1;
        src_y = motion_by >> 1;
        let avg = s.c.hdsp.avg_pixels_tab[size as usize][dxy as usize];
        let ref2p = s.me.refp[2][0];
        let src = &s.me.ref2_buf[0][(ref2p + (src_y * stride + src_x) as usize)..];
        avg(&mut scratchpad[..], src, stride as isize, h);
    }

    let src_data = me_src_vec(&s.me, 0, 0);
    let cmp = s.me.mb_cmp[size as usize].unwrap();
    let fbmin_v = (mv_penalty_f[(motion_fx - pred_fx + MAX_DMV) as usize] + mv_penalty_f[(motion_fy - pred_fy + MAX_DMV) as usize]) * s.me.mb_penalty_factor
        + (mv_penalty_b[(motion_bx - pred_bx + MAX_DMV) as usize] + mv_penalty_b[(motion_by - pred_by + MAX_DMV) as usize]) * s.me.mb_penalty_factor
        + cmp(Some(s), &src_data, &scratchpad, stride as isize, h);
    s.me.scratchpad = scratchpad;
    fbmin = fbmin_v;
    // if(c->avctx->mb_cmp&FF_CMP_CHROMA){ }  // FIXME CHROMA !!!
    fbmin
}

/// `HASH(fx,fy,bx,by)` (motion_est.c) — `fx + 17*fy + 63*bx + 117*by`.
#[inline]
fn bidir_hash(fx: i32, fy: i32, bx: i32, by: i32) -> i32 {
    fx + 17 * fy + 63 * bx + 117 * by
}

/// `bidir_refine` (motion_est.c) — refine the bidir vectors in hq mode and
/// return the score in both lq & hq mode.
pub fn bidir_refine(s: &mut MPVEncContext, mb_x: i32, mb_y: i32) -> i32 {
    const LIMITTAB: [i32; 5] = [0, 8, 32, 64, 80];
    const VECT: [[i32; 4]; 80] = [
        [0, 0, 0, 1], [0, 0, 0, -1], [0, 0, 1, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, -1, 0, 0], [1, 0, 0, 0], [-1, 0, 0, 0],
        [0, 0, 1, 1], [0, 0, -1, -1], [0, 1, 1, 0], [0, -1, -1, 0], [1, 1, 0, 0], [-1, -1, 0, 0], [1, 0, 0, 1], [-1, 0, 0, -1],
        [0, 1, 0, 1], [0, -1, 0, -1], [1, 0, 1, 0], [-1, 0, -1, 0],
        [0, 0, -1, 1], [0, 0, 1, -1], [0, -1, 1, 0], [0, 1, -1, 0], [-1, 1, 0, 0], [1, -1, 0, 0], [1, 0, 0, -1], [-1, 0, 0, 1],
        [0, -1, 0, 1], [0, 1, 0, -1], [-1, 0, 1, 0], [1, 0, -1, 0],
        [0, 1, 1, 1], [0, -1, -1, -1], [1, 1, 1, 0], [-1, -1, -1, 0], [1, 1, 0, 1], [-1, -1, 0, -1], [1, 0, 1, 1], [-1, 0, -1, -1],
        [0, -1, 1, 1], [0, 1, -1, -1], [-1, 1, 1, 0], [1, -1, -1, 0], [1, 1, 0, -1], [-1, -1, 0, 1], [1, 0, -1, 1], [-1, 0, 1, -1],
        [0, 1, -1, 1], [0, -1, 1, -1], [1, -1, 1, 0], [-1, 1, -1, 0], [-1, 1, 0, 1], [1, -1, 0, -1], [1, 0, 1, -1], [-1, 0, -1, 1],
        [0, 1, 1, -1], [0, -1, -1, 1], [1, 1, -1, 0], [-1, -1, 1, 0], [1, -1, 0, 1], [-1, 1, 0, -1], [-1, 0, 1, 1], [1, 0, -1, -1],
        [1, 1, 1, 1], [-1, -1, -1, -1],
        [1, 1, 1, -1], [-1, -1, -1, 1], [1, 1, -1, 1], [-1, -1, 1, -1], [1, -1, 1, 1], [-1, 1, -1, -1], [-1, 1, 1, 1], [1, -1, -1, -1],
        [1, 1, -1, -1], [-1, -1, 1, 1], [1, -1, -1, 1], [-1, 1, 1, -1], [1, -1, 1, -1], [-1, 1, -1, 1],
    ];

    let mot_stride = s.c.mb_stride;
    let xy = mb_y * mot_stride + mb_x;
    let pred_fx = s.b_bidir_forw_mv_table[(xy - 1) as usize][0] as i32;
    let pred_fy = s.b_bidir_forw_mv_table[(xy - 1) as usize][1] as i32;
    let pred_bx = s.b_bidir_back_mv_table[(xy - 1) as usize][0] as i32;
    let pred_by = s.b_bidir_back_mv_table[(xy - 1) as usize][1] as i32;
    let mut motion_fx = s.b_forw_mv_table[xy as usize][0] as i32;
    let mut motion_fy = s.b_forw_mv_table[xy as usize][1] as i32;
    let mut motion_bx = s.b_back_mv_table[xy as usize][0] as i32;
    let mut motion_by = s.b_back_mv_table[xy as usize][1] as i32;
    s.b_bidir_forw_mv_table[xy as usize][0] = motion_fx as i16;
    s.b_bidir_forw_mv_table[xy as usize][1] = motion_fy as i16;
    s.b_bidir_back_mv_table[xy as usize][0] = motion_bx as i16;
    s.b_bidir_back_mv_table[xy as usize][1] = motion_by as i16;
    let flags = s.me.sub_flags;
    let qpel = flags & FLAG_QPEL;
    let shift = 1 + qpel;
    let xmin = s.me.xmin * (1 << shift);
    let ymin = s.me.ymin * (1 << shift);
    let xmax = s.me.xmax << shift;
    let ymax = s.me.ymax << shift;
    let mut hashidx = bidir_hash(motion_fx, motion_fy, motion_bx, motion_by);
    let mut map = [0u8; 256];

    map[(hashidx & 255) as usize] = 1;

    let mut fbmin = check_bidir_mv(s, motion_fx, motion_fy, motion_bx, motion_by, pred_fx, pred_fy, pred_bx, pred_by, 0, 16);
    let mut end;

    if s.me.avctx_bidir_refine != 0 {
        let limit = LIMITTAB[s.me.avctx_bidir_refine as usize];
        let hashv: [u8; 80] = std::array::from_fn(|i| {
            let v = VECT[i];
            bidir_hash(v[0], v[1], v[2], v[3]) as u8
        });

        // CHECK_BIDIR(fx,fy,bx,by)
        macro_rules! check_bidir {
            ($fx:expr, $fy:expr, $bx:expr, $by:expr) => {{
                let fx: i32 = $fx;
                let fy: i32 = $fy;
                let bx: i32 = $bx;
                let by: i32 = $by;
                let hi = (hashidx + bidir_hash(fx, fy, bx, by)) & 255;
                if map[hi as usize] == 0
                    && (fx <= 0 || motion_fx + fx <= xmax) && (fy <= 0 || motion_fy + fy <= ymax)
                    && (bx <= 0 || motion_bx + bx <= xmax) && (by <= 0 || motion_by + by <= ymax)
                    && (fx >= 0 || motion_fx + fx >= xmin) && (fy >= 0 || motion_fy + fy >= ymin)
                    && (bx >= 0 || motion_bx + bx >= xmin) && (by >= 0 || motion_by + by >= ymin)
                {
                    map[hi as usize] = 1;
                    let score = check_bidir_mv(s, motion_fx + fx, motion_fy + fy, motion_bx + bx, motion_by + by, pred_fx, pred_fy, pred_bx, pred_by, 0, 16);
                    if score < fbmin {
                        hashidx += bidir_hash(fx, fy, bx, by);
                        fbmin = score;
                        motion_fx += fx;
                        motion_fy += fy;
                        motion_bx += bx;
                        motion_by += by;
                        end = false;
                    }
                }
            }};
        }
        // CHECK_BIDIR2(a,b,c,d)
        macro_rules! check_bidir2 {
            ($a:expr, $b:expr, $c:expr, $d:expr) => {{
                let a: i32 = $a;
                let b: i32 = $b;
                let c: i32 = $c;
                let d: i32 = $d;
                check_bidir!(a, b, c, d);
                check_bidir!(-a, -b, -c, -d);
            }};
        }

        loop {
            let mut i;
            let mut borderdist = 0i32;
            end = true;

            check_bidir2!(0, 0, 0, 1);
            check_bidir2!(0, 0, 1, 0);
            check_bidir2!(0, 1, 0, 0);
            check_bidir2!(1, 0, 0, 0);

            i = 8;
            while i < limit {
                let fx = motion_fx + VECT[i as usize][0];
                let fy = motion_fy + VECT[i as usize][1];
                let bx = motion_bx + VECT[i as usize][2];
                let by = motion_by + VECT[i as usize][3];
                if borderdist <= 0 {
                    let a = (xmax - ffmax(fx, bx)) | (ffmin(fx, bx) - xmin);
                    let b = (ymax - ffmax(fy, by)) | (ffmin(fy, by) - ymin);
                    if (a | b) < 0 {
                        map[((hashidx + hashv[i as usize] as i32) & 255) as usize] = 1;
                    }
                }
                if map[((hashidx + hashv[i as usize] as i32) & 255) as usize] == 0 {
                    map[((hashidx + hashv[i as usize] as i32) & 255) as usize] = 1;
                    let score = check_bidir_mv(s, fx, fy, bx, by, pred_fx, pred_fy, pred_bx, pred_by, 0, 16);
                    if score < fbmin {
                        hashidx += hashv[i as usize] as i32;
                        fbmin = score;
                        motion_fx = fx;
                        motion_fy = fy;
                        motion_bx = bx;
                        motion_by = by;
                        end = false;
                        borderdist -= 1;
                        if borderdist <= 0 {
                            let a = ffmin(xmax - ffmax(fx, bx), ffmin(fx, bx) - xmin);
                            let b = ffmin(ymax - ffmax(fy, by), ffmin(fy, by) - ymin);
                            borderdist = ffmin(a, b);
                        }
                    }
                }
                i += 1;
            }
            if end {
                break;
            }
        }
    }

    s.b_bidir_forw_mv_table[xy as usize][0] = motion_fx as i16;
    s.b_bidir_forw_mv_table[xy as usize][1] = motion_fy as i16;
    s.b_bidir_back_mv_table[xy as usize][0] = motion_bx as i16;
    s.b_bidir_back_mv_table[xy as usize][1] = motion_by as i16;

    fbmin
}

// ---------------------------------------------------------------------------
// motion_est.c — direct_search
// ---------------------------------------------------------------------------

/// `direct_search` (motion_est.c).
pub fn direct_search(s: &mut MPVEncContext, mb_x: i32, mb_y: i32) -> i32 {
    let mut p = [[0i32; 2]; 10];
    let mot_stride = s.c.mb_stride;
    let mot_xy = mb_y * mot_stride + mb_x;
    let shift = 1 + s.c.quarter_sample;
    let time_pp = s.c.pp_time;
    let time_pb = s.c.pb_time;
    let mut mx = 0i32;
    let mut my = 0i32;
    let mut xmin;
    let mut xmax;
    let mut ymin;
    let mut ymax;
    // C aliases `int16_t (*mv_table)[2] = s->b_direct_mv_table`; the crate
    // model takes the table out so `&mut s` can be passed to the searches.
    let mut mv_table = std::mem::take(&mut s.b_direct_mv_table);

    s.me.current_mv_penalty = s.me.mv_penalty[1].to_vec();
    ymin = (-32) >> shift;
    xmin = ymin;
    ymax = 31 >> shift;
    xmax = ymax;

    if next_mb_type(s, mot_xy as isize) & 0x40 != 0 {
        s.c.mv_type = MV_TYPE_8X8;
    } else {
        s.c.mv_type = MV_TYPE_16X16;
    }

    for i in 0..4 {
        let index = s.c.block_index[i as usize];
        let co = next_mv(s, index as isize);
        let mut min;
        let mut max;

        s.me.co_located_mv[i as usize] = [co[0] as i32, co[1] as i32];
        s.me.direct_basis_mv[i as usize] = [
            co[0] as i32 * time_pb / time_pp + ((i as i32 & 1) << (shift + 3)),
            co[1] as i32 * time_pb / time_pp + ((i as i32 >> 1) << (shift + 3)),
        ];

        let direct = s.me.direct_basis_mv[i as usize];
        max = ffmax(direct[0], direct[0] - co[0] as i32) >> shift;
        min = ffmin(direct[0], direct[0] - co[0] as i32) >> shift;
        max += 16 * mb_x + 1; // +-1 is for the simpler rounding
        min += 16 * mb_x - 1;
        xmax = ffmin(xmax, s.c.width - max);
        xmin = ffmax(xmin, -16 - min);

        max = ffmax(direct[1], direct[1] - co[1] as i32) >> shift;
        min = ffmin(direct[1], direct[1] - co[1] as i32) >> shift;
        max += 16 * mb_y + 1;
        min += 16 * mb_y - 1;
        ymax = ffmin(ymax, s.c.height - max);
        ymin = ffmax(ymin, -16 - min);

        if s.c.mv_type == MV_TYPE_16X16 {
            break;
        }
    }

    if xmax < 0 || xmin > 0 || ymax < 0 || ymin > 0 {
        mv_table[mot_xy as usize][0] = 0;
        mv_table[mot_xy as usize][1] = 0;
        return 256 * 256 * 256 * 64 - 1;
    }

    s.me.xmin = xmin;
    s.me.ymin = ymin;
    s.me.xmax = xmax;
    s.me.ymax = ymax;
    s.me.flags |= FLAG_DIRECT;
    s.me.sub_flags |= FLAG_DIRECT;
    s.me.pred_x = 0;
    s.me.pred_y = 0;

    p[P_LEFT] = [
        av_clip(mv_table[(mot_xy - 1) as usize][0] as i32, xmin * (1 << shift), xmax << shift),
        av_clip(mv_table[(mot_xy - 1) as usize][1] as i32, ymin * (1 << shift), ymax << shift),
    ];

    /* special case for first line */
    if s.c.first_slice_line == 0 {
        p[P_TOP] = [
            av_clip(mv_table[(mot_xy - mot_stride) as usize][0] as i32, xmin * (1 << shift), xmax << shift),
            av_clip(mv_table[(mot_xy - mot_stride) as usize][1] as i32, ymin * (1 << shift), ymax << shift),
        ];
        p[P_TOPRIGHT] = [
            av_clip(mv_table[(mot_xy - mot_stride + 1) as usize][0] as i32, xmin * (1 << shift), xmax << shift),
            av_clip(mv_table[(mot_xy - mot_stride + 1) as usize][1] as i32, ymin * (1 << shift), ymax << shift),
        ];
        p[P_MEDIAN] = [
            mid_pred(p[P_LEFT][0], p[P_TOP][0], p[P_TOPRIGHT][0]),
            mid_pred(p[P_LEFT][1], p[P_TOP][1], p[P_TOPRIGHT][1]),
        ];
    }

    let mut dmin = ff_epzs_motion_search(s, &mut mx, &mut my, &mut p, 0, 0, &mv_table, 1 << (16 - shift), 0, 16);
    if s.me.sub_flags & FLAG_QPEL != 0 {
        dmin = qpel_motion_search(s, &mut mx, &mut my, dmin, 0, 0, 0, 16);
    } else {
        dmin = hpel_motion_search(s, &mut mx, &mut my, dmin, 0, 0, 0, 16);
    }

    if s.me.avctx_me_sub_cmp != s.me.avctx_mb_cmp && s.me.skip == 0 {
        dmin = ff_get_mb_score(s, mx, my, 0, 0, 0, 16, 1);
    }

    get_limits(s, 16 * mb_x, 16 * mb_y, true); // restore c->?min/max, maybe not needed

    mv_table[mot_xy as usize][0] = mx as i16;
    mv_table[mot_xy as usize][1] = my as i16;
    s.me.flags &= !FLAG_DIRECT;
    s.me.sub_flags &= !FLAG_DIRECT;
    s.b_direct_mv_table = mv_table;

    dmin
}

// ---------------------------------------------------------------------------
// motion_est.c — ff_estimate_b_frame_motion
// ---------------------------------------------------------------------------

/// `ff_estimate_b_frame_motion` (motion_est.c).
pub fn ff_estimate_b_frame_motion(s: &mut MPVEncContext, mb_x: i32, mb_y: i32) {
    let fmin;
    let bmin;
    let dmin;
    let fbmin;
    let bimin;
    let fimin;
    let mut typ;
    let xy = mb_y * s.c.mb_stride + mb_x;

    init_ref(&mut s.me, [0; 3], [0; 3], [0; 3], 16 * mb_x, 16 * mb_y, 2);

    get_limits(s, 16 * mb_x, 16 * mb_y, true);

    s.me.skip = 0;

    if s.c.codec_id == AV_CODEC_ID_MPEG4 && next_mbskip(s, xy as isize) != 0 {
        let mut score = direct_search(s, mb_x, mb_y); // FIXME just check 0,0
        score = (((score as u32).wrapping_mul(score as u32).wrapping_add(128 * 256)) >> 16) as i32;
        s.me.mc_mb_var_sum_temp += score as i64;
        s.mc_mb_var[xy as usize] = score as u16;
        s.mb_type[xy as usize] = CANDIDATE_MB_TYPE_DIRECT0 as u16;
        return;
    }

    s.me.penalty_factor = get_penalty_factor(s.lambda as i32, s.lambda2 as i32, s.me.avctx_me_cmp);
    s.me.sub_penalty_factor = get_penalty_factor(s.lambda as i32, s.lambda2 as i32, s.me.avctx_me_sub_cmp);
    s.me.mb_penalty_factor = get_penalty_factor(s.lambda as i32, s.lambda2 as i32, s.me.avctx_mb_cmp);

    if s.c.codec_id == AV_CODEC_ID_MPEG4 {
        dmin = direct_search(s, mb_x, mb_y);
    } else {
        dmin = i32::MAX;
    }

    // FIXME penalty stuff for non-MPEG-4
    s.me.skip = 0;
    let mut forw = std::mem::take(&mut s.b_forw_mv_table);
    fmin = estimate_motion_b(s, mb_x, mb_y, &mut forw, 0, s.f_code) + 3 * s.me.mb_penalty_factor;
    s.b_forw_mv_table = forw;

    s.me.skip = 0;
    let mut back = std::mem::take(&mut s.b_back_mv_table);
    bmin = estimate_motion_b(s, mb_x, mb_y, &mut back, 2, s.b_code) + 2 * s.me.mb_penalty_factor;
    s.b_back_mv_table = back;

    s.me.skip = 0;
    fbmin = bidir_refine(s, mb_x, mb_y) + s.me.mb_penalty_factor;

    if s.c.avctx.flags & AV_CODEC_FLAG_INTERLACED_ME != 0 {
        // FIXME mb type penalty
        s.me.skip = 0;
        s.me.current_mv_penalty = s.me.mv_penalty[s.f_code as usize].to_vec();
        let mut fst = s.b_field_select_table[0].clone();
        let fw = s.b_forw_mv_table[xy as usize];
        let mut bfmv0 = std::mem::take(&mut s.b_field_mv_table[0]);
        fimin = interlaced_search(s, 0, &mut bfmv0, &mut fst, fw[0] as i32, fw[1] as i32, false);
        s.b_field_mv_table[0] = bfmv0;
        s.me.current_mv_penalty = s.me.mv_penalty[s.b_code as usize].to_vec();
        let mut bst = s.b_field_select_table[1].clone();
        let bw = s.b_back_mv_table[xy as usize];
        let mut bfmv1 = std::mem::take(&mut s.b_field_mv_table[1]);
        bimin = interlaced_search(s, 2, &mut bfmv1, &mut bst, bw[0] as i32, bw[1] as i32, false);
        s.b_field_mv_table[1] = bfmv1;
    } else {
        fimin = i32::MAX;
        bimin = i32::MAX;
    }

    {
        let mut score = fmin;
        typ = CANDIDATE_MB_TYPE_FORWARD;

        if dmin <= score {
            score = dmin;
            typ = CANDIDATE_MB_TYPE_DIRECT;
        }
        if bmin < score {
            score = bmin;
            typ = CANDIDATE_MB_TYPE_BACKWARD;
        }
        if fbmin < score {
            score = fbmin;
            typ = CANDIDATE_MB_TYPE_BIDIR;
        }
        if fimin < score {
            score = fimin;
            typ = CANDIDATE_MB_TYPE_FORWARD_I;
        }
        if bimin < score {
            score = bimin;
            typ = CANDIDATE_MB_TYPE_BACKWARD_I;
        }

        score = (((score as u32).wrapping_mul(score as u32).wrapping_add(128 * 256)) >> 16) as i32;
        s.me.mc_mb_var_sum_temp += score as i64;
        s.mc_mb_var[xy as usize] = score as u16;
    }

    if s.c.avctx.mb_decision > FF_MB_DECISION_SIMPLE {
        typ = CANDIDATE_MB_TYPE_FORWARD | CANDIDATE_MB_TYPE_BACKWARD | CANDIDATE_MB_TYPE_BIDIR | CANDIDATE_MB_TYPE_DIRECT;
        if fimin < i32::MAX {
            typ |= CANDIDATE_MB_TYPE_FORWARD_I;
        }
        if bimin < i32::MAX {
            typ |= CANDIDATE_MB_TYPE_BACKWARD_I;
        }
        if fimin < i32::MAX && bimin < i32::MAX {
            typ |= CANDIDATE_MB_TYPE_BIDIR_I;
        }
        // FIXME something smarter
        if dmin > 256 * 256 * 16 {
            typ &= !CANDIDATE_MB_TYPE_DIRECT; // do not try direct mode if it is invalid for this MB
        }
        if s.c.codec_id == AV_CODEC_ID_MPEG4
            && typ & CANDIDATE_MB_TYPE_DIRECT != 0
            && s.mpv_flags & FF_MPV_FLAG_MV0 != 0
            && (s.b_direct_mv_table[xy as usize][0] != 0 || s.b_direct_mv_table[xy as usize][1] != 0)
        {
            typ |= CANDIDATE_MB_TYPE_DIRECT0;
        }
    }

    s.mb_type[xy as usize] = typ as u16;
}

// ---------------------------------------------------------------------------
// motion_est.c — ff_get_best_fcode / ff_fix_long_p_mvs / ff_fix_long_mvs
// ---------------------------------------------------------------------------

/// `ff_get_best_fcode` (motion_est.c) — find best f_code for ME which do
/// unlimited searches.
///
/// # `fcode_tab` convention
///
/// C `m->fcode_tab` is a pointer into the *middle* of the
/// `default_fcode_tab[MAX_MV*2+1]` table (`default_fcode_tab + MAX_MV`), so
/// `fcode_tab[mx]` is valid for negative `mx`.  The crate model stores the
/// **full** `[2*MAX_MV+1]` table in `m.fcode_tab` and indexes it with
/// `mv + MAX_MV`.  (The sibling `mpegvideo_enc.rs` port stores only the
/// upper half and indexes it raw — that is a latent bug there, masked when
/// the table is all zero.)
pub fn ff_get_best_fcode(m: &mut MPVMainEncContext, mv_table: &[[i16; 2]], typ: u32) -> i32 {
    let s = &mut m.s;
    if s.me.motion_est != FF_ME_ZERO {
        let mut score = [0i32; 8];
        let mut range = if s.me.avctx_me_range != 0 { s.me.avctx_me_range } else { i32::MAX / 2 };
        let fcode_tab = &m.fcode_tab;
        let mut best_fcode = -1;
        let mut best_score = -10_000_000;

        if s.c.msmpeg4_version != MSMP4_UNUSED {
            range = ffmin(range, 16);
        } else if s.c.codec_id == AV_CODEC_ID_MPEG2VIDEO && s.me.avctx_strict_std_compliance >= FF_COMPLIANCE_NORMAL {
            range = ffmin(range, 256);
        }

        for i in 0..8 {
            score[i] = s.c.mb_num * (8 - i as i32);
        }

        for y in 0..s.c.mb_height {
            let mut xy = y * s.c.mb_stride;
            for _x in 0..s.c.mb_width {
                if s.mb_type[xy as usize] as u32 & typ != 0 {
                    let mx = mv_table[xy as usize][0] as i32;
                    let my = mv_table[xy as usize][1] as i32;
                    let fcode = ffmax(
                        fcode_tab[(mx + MAX_MV) as usize] as i32,
                        fcode_tab[(my + MAX_MV) as usize] as i32,
                    );

                    if mx >= range || mx < -range || my >= range || my < -range {
                        xy += 1;
                        continue;
                    }

                    for j in 0..ffmin(fcode, 8) {
                        if s.c.pict_type == 3 /* AV_PICTURE_TYPE_B */ || s.mc_mb_var[xy as usize] < s.mb_var[xy as usize] {
                            score[j as usize] -= 170;
                        }
                    }
                }
                xy += 1;
            }
        }

        for i in 1..8 {
            if score[i] > best_score {
                best_score = score[i];
                best_fcode = i as i32;
            }
        }

        best_fcode
    } else {
        1
    }
}

/// `ff_fix_long_p_mvs` (motion_est.c).
pub fn ff_fix_long_p_mvs(s: &mut MPVEncContext, typ: u32) {
    let f_code = s.f_code;
    // av_assert0(s->c.pict_type == AV_PICTURE_TYPE_P);
    let base: i32 = if s.c.out_format == FMT_MPEG1 || s.c.msmpeg4_version != MSMP4_UNUSED { 8 } else { 16 };
    let mut range = base << f_code;

    // av_assert0(range <= 16 || s->c.msmpeg4_version == MSMP4_UNUSED);
    // av_assert0(range <= 256 || !(s->c.codec_id == AV_CODEC_ID_MPEG2VIDEO && ...));

    if s.me.avctx_me_range != 0 && range > s.me.avctx_me_range {
        range = s.me.avctx_me_range;
    }

    if s.c.avctx.flags & AV_CODEC_FLAG_4MV != 0 {
        let wrap = s.c.b8_stride;

        /* clip / convert to intra 8x8 type MVs */
        for y in 0..s.c.mb_height {
            let mut xy = y * 2 * wrap;
            let mut i = y * s.c.mb_stride;
            for _x in 0..s.c.mb_width {
                if s.mb_type[i as usize] & CANDIDATE_MB_TYPE_INTER4V as u16 != 0 {
                    for block in 0..4 {
                        let off = (block & 1) + (block >> 1) * wrap;
                        let mx = cur_mv(s, (xy + off) as isize)[0] as i32;
                        let my = cur_mv(s, (xy + off) as isize)[1] as i32;

                        if mx >= range || mx < -range || my >= range || my < -range {
                            s.mb_type[i as usize] &= !CANDIDATE_MB_TYPE_INTER4V as u16;
                            s.mb_type[i as usize] |= typ as u16;
                            cur_mb_type_set(s, i as isize, typ);
                        }
                    }
                }
                xy += 2;
                i += 1;
            }
        }
    }
}

/// `ff_fix_long_mvs` (motion_est.c).
///
/// @param truncate 1 for truncation, 0 for using intra
pub fn ff_fix_long_mvs(
    s: &mut MPVEncContext,
    field_select_table: &[u8],
    field_select: i32,
    mv_table: &mut [[i16; 2]],
    f_code: i32,
    typ: u32,
    truncate: i32,
) {
    // RAL: 8 in MPEG-1, 16 in MPEG-4
    let base: i32 = if s.c.out_format == FMT_MPEG1 || s.c.msmpeg4_version != MSMP4_UNUSED { 8 } else { 16 };
    let mut range = base << f_code;

    if s.me.avctx_me_range != 0 && range > s.me.avctx_me_range {
        range = s.me.avctx_me_range;
    }

    let h_range = range;
    let v_range = if !field_select_table.is_empty() { range >> 1 } else { range };

    /* clip / convert to intra 16x16 type MVs */
    for y in 0..s.c.mb_height {
        let mut xy = y * s.c.mb_stride;
        for _x in 0..s.c.mb_width {
            if s.mb_type[xy as usize] as u32 & typ != 0 {
                // RAL: "type" test added...
                if field_select_table.is_empty() || field_select_table[xy as usize] == field_select as u8 {
                    let mx = mv_table[xy as usize][0] as i32;
                    let my = mv_table[xy as usize][1] as i32;
                    if mx >= h_range || mx < -h_range || my >= v_range || my < -v_range {
                        if truncate != 0 {
                            if mx > h_range - 1 {
                                mv_table[xy as usize][0] = (h_range - 1) as i16;
                            } else if mx < -h_range {
                                mv_table[xy as usize][0] = (-h_range) as i16;
                            }
                            if my > v_range - 1 {
                                mv_table[xy as usize][1] = (v_range - 1) as i16;
                            } else if my < -v_range {
                                mv_table[xy as usize][1] = (-v_range) as i16;
                            }
                        } else {
                            s.mb_type[xy as usize] &= !(typ as u16);
                            s.mb_type[xy as usize] |= CANDIDATE_MB_TYPE_INTRA as u16;
                            mv_table[xy as usize][0] = 0;
                            mv_table[xy as usize][1] = 0;
                        }
                    }
                }
            }
            xy += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// motion_est_template.c — shared diamond-search state
// ---------------------------------------------------------------------------

/// Read-only state shared by the `CHECK_MV` / `CHECK_CLIPPED_MV` /
/// `CHECK_MV_DIR` / `SAB_CHECK_MV` macros.  `mv_penalty` is cloned once
/// per search (the C code reads it through `c->current_mv_penalty` while
/// `cmp()` mutates `s`); `map` / `score_map` are accessed through `s.me`
/// directly so the writes persist without a store-back step.
pub struct DiaCtx {
    pub size: i32,
    pub h: i32,
    pub ref_index: i32,
    pub src_index: i32,
    pub cmpf: MeCmpFunc,
    pub chroma_cmpf: MeCmpFunc,
    pub flags: i32,
    pub penalty_factor: i32,
    pub mv_penalty: Vec<i32>,
    pub map_generation: u32,
    pub qpel: i32,
    pub shift: i32,
    pub pred_x: i32,
    pub pred_y: i32,
}

impl DiaCtx {
    /// `LOAD_COMMON` + `LOAD_COMMON2` snapshot.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        s: &MPVEncContext,
        size: i32,
        h: i32,
        ref_index: i32,
        src_index: i32,
        cmpf: MeCmpFunc,
        chroma_cmpf: MeCmpFunc,
        flags: i32,
        penalty_factor: i32,
    ) -> Self {
        Self {
            size,
            h,
            ref_index,
            src_index,
            cmpf,
            chroma_cmpf,
            flags,
            penalty_factor,
            mv_penalty: s.me.current_mv_penalty.clone(),
            map_generation: s.me.map_generation,
            qpel: flags & FLAG_QPEL,
            shift: 1 + (flags & FLAG_QPEL),
            pred_x: s.me.pred_x,
            pred_y: s.me.pred_y,
        }
    }

    /// `CHECK_MV(x, y)` (motion_est_template.c).
    pub fn check_mv(&self, s: &mut MPVEncContext, x: i32, y: i32, best: &mut [i32; 2], dmin: &mut i32) {
        let key = ((y as u32) << ME_MAP_MV_BITS).wrapping_add(x as u32).wrapping_add(self.map_generation);
        let index = (((y as u32) << ME_MAP_SHIFT).wrapping_add(x as u32) as usize) & (ME_MAP_SIZE - 1);
        if s.me.map[index] != key {
            let d = cmp(s, x, y, 0, 0, self.size, self.h, self.ref_index, self.src_index, self.cmpf, self.chroma_cmpf, self.flags);
            s.me.map[index] = key;
            s.me.score_map[index] = d;
            let d = d
                + (self.mv_penalty[(x.wrapping_mul(1 << self.shift) - self.pred_x + MAX_DMV) as usize]
                    + self.mv_penalty[(y.wrapping_mul(1 << self.shift) - self.pred_y + MAX_DMV) as usize])
                    * self.penalty_factor;
            if d < *dmin {
                *dmin = d;
                best[0] = x;
                best[1] = y;
            }
        }
    }

    /// `CHECK_CLIPPED_MV(ax, ay)` (motion_est_template.c).
    pub fn check_clipped_mv(&self, s: &mut MPVEncContext, ax: i32, ay: i32, best: &mut [i32; 2], dmin: &mut i32) {
        let lx2 = ffmax(s.me.xmin, ffmin(ax, s.me.xmax));
        let ly2 = ffmax(s.me.ymin, ffmin(ay, s.me.ymax));
        self.check_mv(s, lx2, ly2, best, dmin);
    }

    /// `CHECK_MV_DIR(x, y, new_dir)` (motion_est_template.c).
    #[allow(clippy::too_many_arguments)]
    pub fn check_mv_dir(&self, s: &mut MPVEncContext, x: i32, y: i32, best: &mut [i32; 2], dmin: &mut i32, next_dir: &mut i32, new_dir: i32) {
        let key = ((y as u32) << ME_MAP_MV_BITS).wrapping_add(x as u32).wrapping_add(self.map_generation);
        let index = (((y as u32) << ME_MAP_SHIFT).wrapping_add(x as u32) as usize) & (ME_MAP_SIZE - 1);
        if s.me.map[index] != key {
            let d = cmp(s, x, y, 0, 0, self.size, self.h, self.ref_index, self.src_index, self.cmpf, self.chroma_cmpf, self.flags);
            s.me.map[index] = key;
            s.me.score_map[index] = d;
            let d = d
                + (self.mv_penalty[(x.wrapping_shl(self.shift as u32) - self.pred_x + MAX_DMV) as usize]
                    + self.mv_penalty[(y.wrapping_shl(self.shift as u32) - self.pred_y + MAX_DMV) as usize])
                    * self.penalty_factor;
            if d < *dmin {
                *dmin = d;
                best[0] = x;
                best[1] = y;
                *next_dir = new_dir;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// motion_est_template.c — hpel_motion_search / no_sub_motion_search
// ---------------------------------------------------------------------------

/// `hpel_motion_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
#[allow(unused_assignments)]
pub fn hpel_motion_search(
    s: &mut MPVEncContext,
    mx_ptr: &mut i32,
    my_ptr: &mut i32,
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    size: i32,
    h: i32,
) -> i32 {
    let mx = *mx_ptr;
    let my = *my_ptr;
    let penalty_factor = s.me.sub_penalty_factor;
    let mut bx = 2 * mx;
    let mut by = 2 * my;
    let score_map = s.me.score_map.clone();
    let xmin = s.me.xmin;
    let ymin = s.me.ymin;
    let xmax = s.me.xmax;
    let ymax = s.me.ymax;
    let mv_penalty = s.me.current_mv_penalty.clone();
    let pred_x = s.me.pred_x;
    let pred_y = s.me.pred_y;
    let flags = s.me.sub_flags;
    let cmp_sub = s.me.me_sub_cmp[size as usize].unwrap();
    let chroma_cmp_sub = s.me.me_sub_cmp[(size + 1) as usize].unwrap_or(zero_cmp);

    if s.me.skip != 0 {
        *mx_ptr = 0;
        *my_ptr = 0;
        return dmin;
    }

    let mut dminh = dmin;
    if s.me.avctx_me_cmp != s.me.avctx_me_sub_cmp {
        dminh = cmp(s, mx, my, 0, 0, size, h, ref_index, src_index, cmp_sub, chroma_cmp_sub, flags);
        if mx != 0 || my != 0 || size > 0 {
            dminh += (mv_penalty[(2 * mx - pred_x + MAX_DMV) as usize] + mv_penalty[(2 * my - pred_y + MAX_DMV) as usize]) * penalty_factor;
        }
    }

    if mx > xmin && mx < xmax && my > ymin && my < ymax {
        let mut d = dminh;
        let index = my * (1 << ME_MAP_SHIFT) + mx;
        let penalty_factor_c = s.me.penalty_factor;
        let t = score_map[me_map_index(index - (1 << ME_MAP_SHIFT))]
            + (mv_penalty[(bx - pred_x + MAX_DMV) as usize] + mv_penalty[(by - 2 - pred_y + MAX_DMV) as usize]) * penalty_factor_c;
        let l = score_map[me_map_index(index - 1)]
            + (mv_penalty[(bx - 2 - pred_x + MAX_DMV) as usize] + mv_penalty[(by - pred_y + MAX_DMV) as usize]) * penalty_factor_c;
        let r = score_map[me_map_index(index + 1)]
            + (mv_penalty[(bx + 2 - pred_x + MAX_DMV) as usize] + mv_penalty[(by - pred_y + MAX_DMV) as usize]) * penalty_factor_c;
        let b = score_map[me_map_index(index + (1 << ME_MAP_SHIFT))]
            + (mv_penalty[(bx - pred_x + MAX_DMV) as usize] + mv_penalty[(by + 2 - pred_y + MAX_DMV) as usize]) * penalty_factor_c;

        // CHECK_HALF_MV(dx, dy, x, y)
        macro_rules! check {
            ($dx:expr, $dy:expr, $x:expr, $y:expr) => {{
                let dx: i32 = $dx;
                let dy: i32 = $dy;
                let xx: i32 = $x;
                let yy: i32 = $y;
                let hx = 2 * xx + dx;
                let hy = 2 * yy + dy;
                let mut dd = cmp_hpel(s, xx, yy, dx, dy, size, h, ref_index, src_index, cmp_sub, chroma_cmp_sub, flags);
                dd += (mv_penalty[(hx - pred_x + MAX_DMV) as usize] + mv_penalty[(hy - pred_y + MAX_DMV) as usize]) * penalty_factor;
                if dd < d {
                    d = dd;
                    bx = hx;
                    by = hy;
                }
            }};
        }
        if t <= b {
            check!(0, 1, mx, my - 1);
            if l <= r {
                check!(1, 1, mx - 1, my - 1);
                if t + r <= b + l {
                    check!(1, 1, mx, my - 1);
                } else {
                    check!(1, 1, mx - 1, my);
                }
                check!(1, 0, mx - 1, my);
            } else {
                check!(1, 1, mx, my - 1);
                if t + l <= b + r {
                    check!(1, 1, mx - 1, my - 1);
                } else {
                    check!(1, 1, mx, my);
                }
                check!(1, 0, mx, my);
            }
        } else {
            if l <= r {
                if t + l <= b + r {
                    check!(1, 1, mx - 1, my - 1);
                } else {
                    check!(1, 1, mx, my);
                }
                check!(1, 0, mx - 1, my);
                check!(1, 1, mx - 1, my);
            } else {
                if t + r <= b + l {
                    check!(1, 1, mx, my - 1);
                } else {
                    check!(1, 1, mx - 1, my);
                }
                check!(1, 0, mx, my);
                check!(1, 1, mx, my);
            }
            check!(0, 1, mx, my);
        }
    }

    *mx_ptr = bx;
    *my_ptr = by;
    dminh
}

/// `no_sub_motion_search` (motion_est_template.c).
pub fn no_sub_motion_search(_s: &mut MPVEncContext, mx_ptr: &mut i32, my_ptr: &mut i32, dmin: i32, _src_index: i32, _ref_index: i32, _size: i32, _h: i32) -> i32 {
    *mx_ptr *= 2;
    *my_ptr *= 2;
    dmin
}

/// `get_mb_score` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn get_mb_score(
    s: &mut MPVEncContext,
    mx: i32,
    my: i32,
    src_index: i32,
    ref_index: i32,
    size: i32,
    h: i32,
    add_rate: i32,
) -> i32 {
    let penalty_factor = s.me.mb_penalty_factor;
    let flags = s.me.mb_flags;
    let qpel = flags & FLAG_QPEL;
    let mask = 1 + 2 * qpel;
    let mv_penalty = s.me.current_mv_penalty.clone();
    let pred_x = s.me.pred_x;
    let pred_y = s.me.pred_y;
    let cmp_sub = s.me.mb_cmp[size as usize].unwrap();
    let chroma_cmp_sub = s.me.mb_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let mut d = cmp(s, mx >> (qpel + 1), my >> (qpel + 1), mx & mask, my & mask, size, h, ref_index, src_index, cmp_sub, chroma_cmp_sub, flags);
    if add_rate != 0 && (mx != 0 || my != 0 || size > 0) {
        d += (mv_penalty[(mx - pred_x + MAX_DMV) as usize] + mv_penalty[(my - pred_y + MAX_DMV) as usize]) * penalty_factor;
    }
    d
}

/// `ff_get_mb_score` (motion_est_template.c).
pub fn ff_get_mb_score(s: &mut MPVEncContext, mx: i32, my: i32, src_index: i32, ref_index: i32, size: i32, h: i32, add_rate: i32) -> i32 {
    get_mb_score(s, mx, my, src_index, ref_index, size, h, add_rate)
}

// ---------------------------------------------------------------------------
// motion_est_template.c — qpel_motion_search
// ---------------------------------------------------------------------------

/// `qpel_motion_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn qpel_motion_search(
    s: &mut MPVEncContext,
    mx_ptr: &mut i32,
    my_ptr: &mut i32,
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    size: i32,
    h: i32,
) -> i32 {
    let mx = *mx_ptr;
    let my = *my_ptr;
    let penalty_factor = s.me.sub_penalty_factor;
    let map_generation = s.me.map_generation;
    let subpel_quality = s.me.avctx_me_subpel_quality;
    let score_map = s.me.score_map.clone();
    let xmin = s.me.xmin;
    let ymin = s.me.ymin;
    let xmax = s.me.xmax;
    let ymax = s.me.ymax;
    let mv_penalty = s.me.current_mv_penalty.clone();
    let pred_x = s.me.pred_x;
    let pred_y = s.me.pred_y;
    let flags = s.me.sub_flags;
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let cmp_sub = s.me.me_sub_cmp[size as usize].unwrap();
    let chroma_cmp_sub = s.me.me_sub_cmp[(size + 1) as usize].unwrap_or(zero_cmp);

    if s.me.skip != 0 {
        *mx_ptr = 0;
        *my_ptr = 0;
        return dmin;
    }
    let mut dminh = dmin;
    if s.me.avctx_me_cmp != s.me.avctx_me_sub_cmp {
        dminh = cmp(s, mx, my, 0, 0, size, h, ref_index, src_index, cmp_sub, chroma_cmp_sub, flags);
        if mx != 0 || my != 0 || size > 0 {
            dminh += (mv_penalty[(4 * mx - pred_x + MAX_DMV) as usize] + mv_penalty[(4 * my - pred_y + MAX_DMV) as usize]) * penalty_factor;
        }
    }

    if mx > xmin && mx < xmax && my > ymin && my < ymax {
        let mut bx = 4 * mx;
        let mut by = 4 * my;
        let mut d = dminh;
        let index = my * (1 << ME_MAP_SHIFT) + mx;
        let t = score_map[me_map_index(index - (1 << ME_MAP_SHIFT))];
        let l = score_map[me_map_index(index - 1)];
        let r = score_map[me_map_index(index + 1)];
        let b = score_map[me_map_index(index + (1 << ME_MAP_SHIFT))];
        let cc = score_map[me_map_index(index)];
        // C `memset(best, 64, sizeof(int)*8)` sets each *byte* to 64, i.e.
        // every int becomes 0x40404040 (a large sentinel), not 64.
        let mut best = [0x40404040i32; 8];
        let mut best_pos = [[0i32; 2]; 8];

        if s.me.dia_size >= 2 {
            let tl = score_map[me_map_index(index - (1 << ME_MAP_SHIFT) - 1)];
            let bl = score_map[me_map_index(index + (1 << ME_MAP_SHIFT) - 1)];
            let tr = score_map[me_map_index(index - (1 << ME_MAP_SHIFT) + 1)];
            let br = score_map[me_map_index(index + (1 << ME_MAP_SHIFT) + 1)];

            for ny in -3i32..=3 {
                for nx in -3i32..=3 {
                    let t2 = nx as i64 * nx as i64 * (tr + tl - 2 * t) as i64 + 4 * nx as i64 * (tr - tl) as i64 + 32 * t as i64;
                    let c2 = nx as i64 * nx as i64 * (r + l - 2 * cc) as i64 + 4 * nx as i64 * (r - l) as i64 + 32 * cc as i64;
                    let b2 = nx as i64 * nx as i64 * (br + bl - 2 * b) as i64 + 4 * nx as i64 * (br - bl) as i64 + 32 * b as i64;
                    let mut score = ((ny as i64 * ny as i64 * (b2 + t2 - 2 * c2) + 4 * ny as i64 * (b2 - t2) + 32 * c2 + 512) >> 10) as i32;
                    if (nx & 3) == 0 && (ny & 3) == 0 {
                        continue;
                    }
                    score += (mv_penalty[(4 * mx + nx - pred_x + MAX_DMV) as usize] + mv_penalty[(4 * my + ny - pred_y + MAX_DMV) as usize]) * penalty_factor;
                    for i in 0..8 {
                        if score < best[i] {
                            for j in (i + 1..8).rev() {
                                best[j] = best[j - 1];
                                best_pos[j] = best_pos[j - 1];
                            }
                            best[i] = score;
                            best_pos[i] = [nx + 4 * mx, ny + 4 * my];
                            break;
                        }
                    }
                }
            }
        } else {
            let cx = 4 * (r - l);
            let cx2 = r + l - 2 * cc;
            let cy = 4 * (b - t);
            let cy2 = b + t - 2 * cc;
            let tl;
            {
                let map = &s.me.map;
                if map[me_map_index(index - (1 << ME_MAP_SHIFT) - 1)]
                    == ((my - 1).wrapping_mul(1 << ME_MAP_MV_BITS).wrapping_add(mx - 1).wrapping_add(map_generation as i32)) as u32
                {
                    tl = score_map[me_map_index(index - (1 << ME_MAP_SHIFT) - 1)];
                } else {
                    tl = cmp(s, mx - 1, my - 1, 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags);
                }
            }
            let cxy = 2 * tl + (cx + cy) / 4 - (cx2 + cy2) - 2 * cc;
            for ny in -3i32..=3 {
                for nx in -3i32..=3 {
                    let mut score = ny * nx * cxy + nx * nx * cx2 + ny * ny * cy2 + nx * cx + ny * cy + 32 * cc;
                    if (nx & 3) == 0 && (ny & 3) == 0 {
                        continue;
                    }
                    score += 32 * (mv_penalty[(4 * mx + nx - pred_x + MAX_DMV) as usize] + mv_penalty[(4 * my + ny - pred_y + MAX_DMV) as usize]) * penalty_factor;
                    for i in 0..8 {
                        if score < best[i] {
                            for j in (i + 1..8).rev() {
                                best[j] = best[j - 1];
                                best_pos[j] = best_pos[j - 1];
                            }
                            best[i] = score;
                            best_pos[i] = [nx + 4 * mx, ny + 4 * my];
                            break;
                        }
                    }
                }
            }
        }
        for i in 0..subpel_quality {
            let nx = best_pos[i as usize][0];
            let ny = best_pos[i as usize][1];
            let mut dd = cmp_qpel(s, nx >> 2, ny >> 2, nx & 3, ny & 3, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags);
            dd += (mv_penalty[(nx - pred_x + MAX_DMV) as usize] + mv_penalty[(ny - pred_y + MAX_DMV) as usize]) * penalty_factor;
            if dd < d {
                d = dd;
                bx = nx;
                by = ny;
            }
        }
        *mx_ptr = bx;
        *my_ptr = by;
    } else {
        *mx_ptr = 4 * mx;
        *my_ptr = 4 * my;
    }

    dminh
}

// ---------------------------------------------------------------------------
// motion_est_template.c — diamond searches
// ---------------------------------------------------------------------------

/// `small_diamond_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn small_diamond_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let mut next_dir = -1i32;
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let map_generation = ctx.map_generation;

    {
        /* ensure that the best point is in the MAP as h/qpel refinement needs it */
        let key = ((best[1] as u32) << ME_MAP_MV_BITS).wrapping_add(best[0] as u32).wrapping_add(map_generation);
        let index = me_map_index((((best[1] as u32) << ME_MAP_SHIFT).wrapping_add(best[0] as u32)) as i32);
        if s.me.map[index] != key {
            // this will be executed only very rarely
            s.me.score_map[index] = cmp(s, best[0], best[1], 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags);
            s.me.map[index] = key;
        }
    }

    let mut dmin = dmin;
    loop {
        let dir = next_dir;
        let x = best[0];
        let y = best[1];
        next_dir = -1;

        if dir != 2 && x > s.me.xmin {
            ctx.check_mv_dir(s, x - 1, y, best, &mut dmin, &mut next_dir, 0);
        }
        if dir != 3 && y > s.me.ymin {
            ctx.check_mv_dir(s, x, y - 1, best, &mut dmin, &mut next_dir, 1);
        }
        if dir != 0 && x < s.me.xmax {
            ctx.check_mv_dir(s, x + 1, y, best, &mut dmin, &mut next_dir, 2);
        }
        if dir != 1 && y < s.me.ymax {
            ctx.check_mv_dir(s, x, y + 1, best, &mut dmin, &mut next_dir, 3);
        }

        if next_dir == -1 {
            return dmin;
        }
    }
}

/// `funny_diamond_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn funny_diamond_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let mut dmin = dmin;

    let mut dia_size = 1i32;
    while dia_size <= 4 {
        let x = best[0];
        let y = best[1];

        if dia_size & (dia_size - 1) != 0 {
            dia_size += 1;
            continue;
        }

        if x + dia_size > s.me.xmax
            || x - dia_size < s.me.xmin
            || y + dia_size > s.me.ymax
            || y - dia_size < s.me.ymin
        {
            dia_size += 1;
            continue;
        }

        let mut dir = 0;
        while dir < dia_size {
            ctx.check_mv(s, x + dir, y + dia_size - dir, best, &mut dmin);
            ctx.check_mv(s, x + dia_size - dir, y - dir, best, &mut dmin);
            ctx.check_mv(s, x - dir, y - dia_size + dir, best, &mut dmin);
            ctx.check_mv(s, x - dia_size + dir, y + dir, best, &mut dmin);
            dir += 2;
        }

        if x != best[0] || y != best[1] {
            dia_size = 0;
        }
        dia_size += 1;
    }
    dmin
}

/// `hex_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn hex_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
    dia_size: i32,
) -> i32 {
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let mut dmin = dmin;
    let dec = dia_size & (dia_size - 1);

    let mut dia_size = dia_size;
    while dia_size != 0 {
        loop {
            let x = best[0];
            let y = best[1];

            ctx.check_clipped_mv(s, x - dia_size, y, best, &mut dmin);
            ctx.check_clipped_mv(s, x + dia_size, y, best, &mut dmin);
            ctx.check_clipped_mv(s, x + (dia_size >> 1), y + dia_size, best, &mut dmin);
            ctx.check_clipped_mv(s, x + (dia_size >> 1), y - dia_size, best, &mut dmin);
            if dia_size > 1 {
                ctx.check_clipped_mv(s, x + ((-dia_size) >> 1), y + dia_size, best, &mut dmin);
                ctx.check_clipped_mv(s, x + ((-dia_size) >> 1), y - dia_size, best, &mut dmin);
            }
            if best[0] == x && best[1] == y {
                break;
            }
        }
        dia_size = if dec != 0 { dia_size - 1 } else { dia_size >> 1 };
    }
    dmin
}

/// `l2s_dia_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn l2s_dia_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    const HEX: [[i32; 2]; 8] = [[-2, 0], [-1, -1], [0, -2], [1, -1], [2, 0], [1, 1], [0, 2], [-1, 1]];
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let mut dmin = dmin;
    let mut dia_size = s.me.dia_size & 0xFF;
    let dec = dia_size & (dia_size - 1);

    while dia_size != 0 {
        loop {
            let x = best[0];
            let y = best[1];
            for i in 0..8 {
                ctx.check_clipped_mv(s, x + HEX[i][0] * dia_size, y + HEX[i][1] * dia_size, best, &mut dmin);
            }
            if best[0] == x && best[1] == y {
                break;
            }
        }
        dia_size = if dec != 0 { dia_size - 1 } else { dia_size >> 1 };
    }

    let x = best[0];
    let y = best[1];
    ctx.check_clipped_mv(s, x + 1, y, best, &mut dmin);
    ctx.check_clipped_mv(s, x, y + 1, best, &mut dmin);
    ctx.check_clipped_mv(s, x - 1, y, best, &mut dmin);
    ctx.check_clipped_mv(s, x, y - 1, best, &mut dmin);
    dmin
}

/// `umh_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn umh_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    const HEX: [[i32; 2]; 16] = [
        [-4, -2], [-4, -1], [-4, 0], [-4, 1], [-4, 2],
        [4, -2], [4, -1], [4, 0], [4, 1], [4, 2],
        [-2, 3], [0, 4], [2, 3],
        [-2, -3], [0, -4], [2, -3],
    ];
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let mut dmin = dmin;
    let dia_size = s.me.dia_size & 0xFE;

    let mut x = best[0];
    let mut y = best[1];
    let mut x2 = ffmax(x - dia_size + 1, s.me.xmin);
    while x2 <= ffmin(x + dia_size - 1, s.me.xmax) {
        ctx.check_mv(s, x2, y, best, &mut dmin);
        x2 += 2;
    }
    let mut y2 = ffmax(y - dia_size / 2 + 1, s.me.ymin);
    while y2 <= ffmin(y + dia_size / 2 - 1, s.me.ymax) {
        ctx.check_mv(s, x, y2, best, &mut dmin);
        y2 += 2;
    }

    x = best[0];
    y = best[1];
    y2 = ffmax(y - 2, s.me.ymin);
    while y2 <= ffmin(y + 2, s.me.ymax) {
        x2 = ffmax(x - 2, s.me.xmin);
        while x2 <= ffmin(x + 2, s.me.xmax) {
            ctx.check_mv(s, x2, y2, best, &mut dmin);
            x2 += 1;
        }
        y2 += 1;
    }

    // FIXME prevent the CLIP stuff
    let mut j = 1;
    while j <= dia_size / 4 {
        for i in 0..16 {
            ctx.check_clipped_mv(s, x + HEX[i][0] * j, y + HEX[i][1] * j, best, &mut dmin);
        }
        j += 1;
    }

    hex_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags, 2)
}

/// `full_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn full_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let mut dmin = dmin;
    let dia_size = s.me.dia_size & 0xFF;

    let mut y = ffmax(-dia_size, s.me.ymin);
    while y <= ffmin(dia_size, s.me.ymax) {
        let mut x = ffmax(-dia_size, s.me.xmin);
        while x <= ffmin(dia_size, s.me.xmax) {
            ctx.check_mv(s, x, y, best, &mut dmin);
            x += 1;
        }
        y += 1;
    }

    let x = best[0];
    let y = best[1];
    let d = dmin;
    ctx.check_clipped_mv(s, x, y, best, &mut dmin);
    ctx.check_clipped_mv(s, x + 1, y, best, &mut dmin);
    ctx.check_clipped_mv(s, x, y + 1, best, &mut dmin);
    ctx.check_clipped_mv(s, x - 1, y, best, &mut dmin);
    ctx.check_clipped_mv(s, x, y - 1, best, &mut dmin);
    best[0] = x;
    best[1] = y;
    d
}

/// `SAB_CHECK_MV` insertion helper (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
fn sab_check_mv(
    s: &mut MPVEncContext,
    minima: &mut [Minima],
    minima_count: usize,
    ax: i32,
    ay: i32,
    ctx: &DiaCtx,
    i: &mut isize,
    d: &mut i32,
) -> bool {
    let key = ((ay as u32) << ME_MAP_MV_BITS).wrapping_add(ax as u32).wrapping_add(ctx.map_generation);
    let index = me_map_index((((ay as u32) << ME_MAP_SHIFT).wrapping_add(ax as u32)) as i32);
    if s.me.map[index] != key {
        *d = cmp(s, ax, ay, 0, 0, ctx.size, ctx.h, ctx.ref_index, ctx.src_index, ctx.cmpf, ctx.chroma_cmpf, ctx.flags);
        s.me.map[index] = key;
        s.me.score_map[index] = *d;
        *d += (ctx.mv_penalty[(ax.wrapping_shl(ctx.shift as u32) - ctx.pred_x + MAX_DMV) as usize]
            + ctx.mv_penalty[(ay.wrapping_shl(ctx.shift as u32) - ctx.pred_y + MAX_DMV) as usize])
            * ctx.penalty_factor;
        if *d < minima[minima_count - 1].height {
            let mut j = 0usize;
            while *d >= minima[j].height {
                j += 1;
            }
            for k in (j + 1..minima_count).rev() {
                minima[k] = minima[k - 1];
            }
            minima[j].checked = 0;
            minima[j].height = *d;
            minima[j].x = ax;
            minima[j].y = ay;
            *i = -1;
            return true;
        }
    }
    false
}

/// `sab_diamond_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
#[allow(unused_assignments)]
pub fn sab_diamond_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let mut minima = [Minima::default(); MAX_SAB_SIZE];
    let minima_count = ffabs(s.me.dia_size) as usize;
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let map_generation = ctx.map_generation;
    let mut dmin = dmin;

    let mut j = 0usize;
    let mut i: isize = -1;
    loop {
        i += 1;
        if i >= ME_MAP_SIZE as isize || j >= MAX_SAB_SIZE {
            break;
        }
        let mut key = s.me.map[i as usize];
        key = key.wrapping_add((1 << (ME_MAP_MV_BITS - 1)) + (1 << (2 * ME_MAP_MV_BITS - 1)));
        if (key & ((-(1i32 << (2 * ME_MAP_MV_BITS))) as u32)) != map_generation {
            continue;
        }
        minima[j].height = s.me.score_map[i as usize] as i32;
        minima[j].x = (key & ((1 << ME_MAP_MV_BITS) - 1)) as i32;
        let key2 = key >> ME_MAP_MV_BITS;
        minima[j].y = (key2 & ((1 << ME_MAP_MV_BITS) - 1)) as i32;
        minima[j].x -= 1 << (ME_MAP_MV_BITS - 1);
        minima[j].y -= 1 << (ME_MAP_MV_BITS - 1);

        // all entries in map should be in range except if the mv overflows
        if minima[j].x > s.me.xmax || minima[j].x < s.me.xmin || minima[j].y > s.me.ymax || minima[j].y < s.me.ymin {
            continue;
        }
        minima[j].checked = 0;
        if minima[j].x != 0 || minima[j].y != 0 {
            minima[j].height += (ctx.mv_penalty[(minima[j].x.wrapping_shl(ctx.shift as u32) - ctx.pred_x + MAX_DMV) as usize]
                + ctx.mv_penalty[(minima[j].y.wrapping_shl(ctx.shift as u32) - ctx.pred_y + MAX_DMV) as usize])
                * ctx.penalty_factor;
        }
        j += 1;
    }

    minima[..j].sort_by(minima_cmp);

    while j < minima_count {
        minima[j].height = 256 * 256 * 256 * 64;
        minima[j].checked = 0;
        minima[j].x = 0;
        minima[j].y = 0;
        j += 1;
    }

    let mut i = 0usize;
    while i < minima_count {
        let x = minima[i].x;
        let y = minima[i].y;
        if minima[i].checked != 0 {
            i += 1;
            continue;
        }
        if x >= s.me.xmax || x <= s.me.xmin || y >= s.me.ymax || y <= s.me.ymin {
            i += 1;
            continue;
        }
        let mut ii: isize = i as isize;
        let mut dd = 0i32;
        if sab_check_mv(s, &mut minima, minima_count, x - 1, y, &ctx, &mut ii, &mut dd) {
            i = 0;
            continue;
        }
        if sab_check_mv(s, &mut minima, minima_count, x + 1, y, &ctx, &mut ii, &mut dd) {
            i = 0;
            continue;
        }
        if sab_check_mv(s, &mut minima, minima_count, x, y - 1, &ctx, &mut ii, &mut dd) {
            i = 0;
            continue;
        }
        if sab_check_mv(s, &mut minima, minima_count, x, y + 1, &ctx, &mut ii, &mut dd) {
            i = 0;
            continue;
        }
        minima[i].checked = 1;
        i += 1;
    }

    best[0] = minima[0].x;
    best[1] = minima[0].y;
    dmin = minima[0].height;

    if best[0] < s.me.xmax && best[0] > s.me.xmin && best[1] < s.me.ymax && best[1] > s.me.ymin {
        let mut dd = 0i32;
        let mut ii: isize = 0;
        // ensure that the reference samples for hpel refinement are in the map
        let _ = sab_check_mv(s, &mut minima, minima_count, best[0] - 1, best[1], &ctx, &mut ii, &mut dd);
        let _ = sab_check_mv(s, &mut minima, minima_count, best[0] + 1, best[1], &ctx, &mut ii, &mut dd);
        let _ = sab_check_mv(s, &mut minima, minima_count, best[0], best[1] - 1, &ctx, &mut ii, &mut dd);
        let _ = sab_check_mv(s, &mut minima, minima_count, best[0], best[1] + 1, &ctx, &mut ii, &mut dd);
    }
    dmin
}

/// `var_diamond_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn var_diamond_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let mut dmin = dmin;

    let mut dia_size = 1i32;
    while dia_size <= s.me.dia_size {
        let x = best[0];
        let y = best[1];

        let start = ffmax(0, y + dia_size - s.me.ymax);
        let end = ffmin(dia_size, s.me.xmax - x + 1);
        let mut dir = start;
        while dir < end {
            ctx.check_mv(s, x + dir, y + dia_size - dir, best, &mut dmin);
            dir += 1;
        }

        let start = ffmax(0, x + dia_size - s.me.xmax);
        let end = ffmin(dia_size, y - s.me.ymin + 1);
        let mut dir = start;
        while dir < end {
            ctx.check_mv(s, x + dia_size - dir, y - dir, best, &mut dmin);
            dir += 1;
        }

        let start = ffmax(0, -y + dia_size + s.me.ymin);
        let end = ffmin(dia_size, x - s.me.xmin + 1);
        let mut dir = start;
        while dir < end {
            ctx.check_mv(s, x - dir, y - dia_size + dir, best, &mut dmin);
            dir += 1;
        }

        let start = ffmax(0, -x + dia_size + s.me.xmin);
        let end = ffmin(dia_size, s.me.ymax - y + 1);
        let mut dir = start;
        while dir < end {
            ctx.check_mv(s, x - dia_size + dir, y + dir, best, &mut dmin);
            dir += 1;
        }

        if x != best[0] || y != best[1] {
            dia_size = 0;
        }
        dia_size += 1;
    }
    dmin
}

/// `diamond_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn diamond_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    if s.me.dia_size == -1 {
        funny_diamond_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    } else if s.me.dia_size < -1 {
        sab_diamond_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    } else if s.me.dia_size < 2 {
        small_diamond_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    } else if s.me.dia_size > 1024 {
        full_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    } else if s.me.dia_size > 768 {
        umh_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    } else if s.me.dia_size > 512 {
        hex_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags, s.me.dia_size & 0xFF)
    } else if s.me.dia_size > 256 {
        l2s_dia_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    } else {
        var_diamond_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    }
}

// ---------------------------------------------------------------------------
// motion_est_template.c — epzs_motion_search_internal / ff_epzs_motion_search
// ---------------------------------------------------------------------------

/// `epzs_motion_search_internal` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn epzs_motion_search_internal(
    s: &mut MPVEncContext,
    mx_ptr: &mut i32,
    my_ptr: &mut i32,
    p: &mut [[i32; 2]; 10],
    src_index: i32,
    ref_index: i32,
    last_mv: &[[i16; 2]],
    ref_mv_scale: i32,
    flags: i32,
    size: i32,
    h: i32,
) -> i32 {
    let mut best = [0i32; 2];
    let mut dmin;
    let ref_mv_stride = s.c.mb_stride;
    let ref_mv_xy = s.c.mb_x + s.c.mb_y * ref_mv_stride;
    let penalty_factor;
    let cmpf;
    let chroma_cmpf;
    if s.me.pre_pass != 0 {
        penalty_factor = s.me.pre_penalty_factor;
        cmpf = s.me.me_pre_cmp[size as usize].unwrap();
        chroma_cmpf = s.me.me_pre_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    } else {
        penalty_factor = s.me.penalty_factor;
        cmpf = s.me.me_cmp[size as usize].unwrap();
        chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    }

    let map_generation = update_map_generation(&mut s.me);
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    // DiaCtx snapshots map_generation before update_map_generation ran; fix it.
    let ctx = DiaCtx { map_generation, ..ctx };
    let shift = ctx.shift;

    dmin = cmp(s, 0, 0, 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags);
    s.me.map[0] = map_generation;
    s.me.score_map[0] = dmin;

    if (s.c.pict_type == 3 /* AV_PICTURE_TYPE_B */ && s.me.flags & FLAG_DIRECT == 0) || s.mpv_flags & FF_MPV_FLAG_MV0 != 0 {
        dmin += (ctx.mv_penalty[(ctx.pred_x + MAX_DMV) as usize] + ctx.mv_penalty[(ctx.pred_y + MAX_DMV) as usize]) * penalty_factor;
    }

    let last = |i: isize| -> i32 { (last_mv[i as usize][0] as i32 * ref_mv_scale + (1 << 15)) >> 16 };
    let lasty = |i: isize| -> i32 { (last_mv[i as usize][1] as i32 * ref_mv_scale + (1 << 15)) >> 16 };

    /* first line */
    if s.c.first_slice_line != 0 {
        ctx.check_mv(s, p[P_LEFT][0] >> shift, p[P_LEFT][1] >> shift, &mut best, &mut dmin);
        ctx.check_clipped_mv(s, last(ref_mv_xy as isize), lasty(ref_mv_xy as isize), &mut best, &mut dmin);
    } else {
        if dmin < ((h * h * s.me.avctx_mv0_threshold) >> 8)
            && (p[P_LEFT][0] | p[P_LEFT][1] | p[P_TOP][0] | p[P_TOP][1] | p[P_TOPRIGHT][0] | p[P_TOPRIGHT][1]) == 0
        {
            *mx_ptr = 0;
            *my_ptr = 0;
            s.me.skip = 1;
            return dmin;
        }
        ctx.check_mv(s, p[P_MEDIAN][0] >> shift, p[P_MEDIAN][1] >> shift, &mut best, &mut dmin);
        ctx.check_clipped_mv(s, p[P_MEDIAN][0] >> shift, (p[P_MEDIAN][1] >> shift) - 1, &mut best, &mut dmin);
        ctx.check_clipped_mv(s, p[P_MEDIAN][0] >> shift, (p[P_MEDIAN][1] >> shift) + 1, &mut best, &mut dmin);
        ctx.check_clipped_mv(s, (p[P_MEDIAN][0] >> shift) - 1, p[P_MEDIAN][1] >> shift, &mut best, &mut dmin);
        ctx.check_clipped_mv(s, (p[P_MEDIAN][0] >> shift) + 1, p[P_MEDIAN][1] >> shift, &mut best, &mut dmin);
        ctx.check_clipped_mv(s, last(ref_mv_xy as isize), lasty(ref_mv_xy as isize), &mut best, &mut dmin);
        ctx.check_mv(s, p[P_LEFT][0] >> shift, p[P_LEFT][1] >> shift, &mut best, &mut dmin);
        ctx.check_mv(s, p[P_TOP][0] >> shift, p[P_TOP][1] >> shift, &mut best, &mut dmin);
        ctx.check_mv(s, p[P_TOPRIGHT][0] >> shift, p[P_TOPRIGHT][1] >> shift, &mut best, &mut dmin);
    }
    if dmin > h * h * 4 {
        if s.me.pre_pass != 0 {
            ctx.check_clipped_mv(s, last(ref_mv_xy as isize - 1), lasty(ref_mv_xy as isize - 1), &mut best, &mut dmin);
            if s.c.first_slice_line == 0 {
                ctx.check_clipped_mv(s, last(ref_mv_xy as isize - ref_mv_stride as isize), lasty(ref_mv_xy as isize - ref_mv_stride as isize), &mut best, &mut dmin);
            }
        } else {
            ctx.check_clipped_mv(s, last(ref_mv_xy as isize + 1), lasty(ref_mv_xy as isize + 1), &mut best, &mut dmin);
            if s.c.mb_y + 1 < s.c.end_mb_y {
                ctx.check_clipped_mv(s, last(ref_mv_xy as isize + ref_mv_stride as isize), lasty(ref_mv_xy as isize + ref_mv_stride as isize), &mut best, &mut dmin);
            }
        }
    }

    if s.me.avctx_last_predictor_count != 0 {
        let count = s.me.avctx_last_predictor_count;
        let xstart = ffmax(0, s.c.mb_x - count);
        let ystart = ffmax(0, s.c.mb_y - count);
        let xend = ffmin(s.c.mb_width, s.c.mb_x + count + 1);
        let yend = ffmin(s.c.mb_height, s.c.mb_y + count + 1);
        for mby in ystart..yend {
            for mbx in xstart..xend {
                let xy = mbx + 1 + (mby + 1) * ref_mv_stride;
                let mx = last(xy as isize);
                let my = lasty(xy as isize);
                if mx > s.me.xmax || mx < s.me.xmin || my > s.me.ymax || my < s.me.ymin {
                    continue;
                }
                ctx.check_mv(s, mx, my, &mut best, &mut dmin);
            }
        }
    }

    dmin = diamond_search(s, &mut best, dmin, src_index, ref_index, penalty_factor, size, h, flags);

    *mx_ptr = best[0];
    *my_ptr = best[1];

    dmin
}

/// `ff_epzs_motion_search` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn ff_epzs_motion_search(
    s: &mut MPVEncContext,
    mx_ptr: &mut i32,
    my_ptr: &mut i32,
    p: &mut [[i32; 2]; 10],
    src_index: i32,
    ref_index: i32,
    last_mv: &[[i16; 2]],
    ref_mv_scale: i32,
    size: i32,
    h: i32,
) -> i32 {
    if s.me.flags == 0 && h == 16 && size == 0 {
        epzs_motion_search_internal(s, mx_ptr, my_ptr, p, src_index, ref_index, last_mv, ref_mv_scale, 0, 0, 16)
    } else {
        let flags = s.me.flags;
        epzs_motion_search_internal(s, mx_ptr, my_ptr, p, src_index, ref_index, last_mv, ref_mv_scale, flags, size, h)
    }
}

/// `epzs_motion_search2` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
pub fn epzs_motion_search2(
    s: &mut MPVEncContext,
    mx_ptr: &mut i32,
    my_ptr: &mut i32,
    p: &mut [[i32; 2]; 10],
    src_index: i32,
    ref_index: i32,
    last_mv: &[[i16; 2]],
    ref_mv_scale: i32,
    size: i32,
) -> i32 {
    let mut best = [0i32; 2];
    let penalty_factor = s.me.penalty_factor;
    let h = 8;
    let ref_mv_stride = s.c.mb_stride;
    let ref_mv_xy = s.c.mb_x + s.c.mb_y * ref_mv_stride;
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap_or(zero_cmp);
    let map_generation = update_map_generation(&mut s.me);
    let flags = s.me.flags;
    let ctx = DiaCtx::new(s, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor);
    let ctx = DiaCtx { map_generation, ..ctx };
    let shift = ctx.shift;
    let mut dmin = 1_000_000;

    let last = |i: isize| -> i32 { (last_mv[i as usize][0] as i32 * ref_mv_scale + (1 << 15)) >> 16 };
    let lasty = |i: isize| -> i32 { (last_mv[i as usize][1] as i32 * ref_mv_scale + (1 << 15)) >> 16 };

    /* first line */
    if s.c.first_slice_line != 0 {
        ctx.check_mv(s, p[P_LEFT][0] >> shift, p[P_LEFT][1] >> shift, &mut best, &mut dmin);
        ctx.check_clipped_mv(s, last(ref_mv_xy as isize), lasty(ref_mv_xy as isize), &mut best, &mut dmin);
        ctx.check_mv(s, p[P_MV1][0] >> shift, p[P_MV1][1] >> shift, &mut best, &mut dmin);
    } else {
        ctx.check_mv(s, p[P_MV1][0] >> shift, p[P_MV1][1] >> shift, &mut best, &mut dmin);
        // FIXME try some early stop
        ctx.check_mv(s, p[P_MEDIAN][0] >> shift, p[P_MEDIAN][1] >> shift, &mut best, &mut dmin);
        ctx.check_mv(s, p[P_LEFT][0] >> shift, p[P_LEFT][1] >> shift, &mut best, &mut dmin);
        ctx.check_mv(s, p[P_TOP][0] >> shift, p[P_TOP][1] >> shift, &mut best, &mut dmin);
        ctx.check_mv(s, p[P_TOPRIGHT][0] >> shift, p[P_TOPRIGHT][1] >> shift, &mut best, &mut dmin);
        ctx.check_clipped_mv(s, last(ref_mv_xy as isize), lasty(ref_mv_xy as isize), &mut best, &mut dmin);
    }
    if dmin > 64 * 4 {
        ctx.check_clipped_mv(s, last(ref_mv_xy as isize + 1), lasty(ref_mv_xy as isize + 1), &mut best, &mut dmin);
        if s.c.mb_y + 1 < s.c.end_mb_y {
            ctx.check_clipped_mv(s, last(ref_mv_xy as isize + ref_mv_stride as isize), lasty(ref_mv_xy as isize + ref_mv_stride as isize), &mut best, &mut dmin);
        }
    }

    dmin = diamond_search(s, &mut best, dmin, src_index, ref_index, penalty_factor, size, h, flags);

    *mx_ptr = best[0];
    *my_ptr = best[1];

    dmin
}
