//! Port of `libavcodec/motion_est_template.c` (FFmpeg release/9.1).
//!
//! # Scope
//!
//! This is the literal port of the motion-estimation *template*: the
//! half-pel / quarter-pel refinements (`hpel_motion_search`,
//! `qpel_motion_search`, `no_sub_motion_search`), the MB scoring helper
//! (`get_mb_score` / `ff_get_mb_score`) and the whole EPZS / diamond search
//! family (`small_diamond_search`, `funny_diamond_search`, `hex_search`,
//! `l2s_dia_search`, `umh_search`, `full_search`, `sab_diamond_search`,
//! `var_diamond_search`, `diamond_search`, `epzs_motion_search_internal`,
//! `ff_epzs_motion_search`, `epzs_motion_search2`).
//!
//! In C this file is `#include`d by `motion_est.c`, so it relies on the
//! `cmp` / `cmp_hpel` / `cmp_qpel` block-comparison helpers, the
//! `update_map_generation` / `Minima` machinery and the `P_LEFT` .. `P_MV1`
//! predictor macros defined there.  Those helpers are reproduced below (they
//! are part of the same translation unit) so this module is self-contained.
//!
//! # Modeling conventions (safe Rust, `#![forbid(unsafe_code)]`)
//!
//! * The C code reads/writes the reference pictures through raw pointers
//!   (`c->src[4][4]`, `c->ref[4][4]`, `c->temp`).  The crate's
//!   [`MotionEstContext`] instead owns byte-offset tables (`src`, `refp`)
//!   into owned plane copies (`src_buf`, `ref_buf`, `ref2_buf`) plus a
//!   scratch `temp` buffer (see `ff_me_init_pic` in `mpegvideo_enc.rs`).
//! * The block comparators are [`MeCmpFunc`] =
//!   `fn(Option<&mut MPVEncContext>, &[u8], &[u8], isize, i32) -> i32`.
//!   Calling one with `Some(s)` while also handing it slices that borrow
//!   `s.me` is aliasing in safe Rust.  The port therefore *takes* the four
//!   scratch/plane `Vec`s out of `s.me` (`std::mem::take`, an O(1) pointer
//!   move), runs the comparison on the locals, and moves them back.  The
//!   comparator callbacks never touch `s->me`, so the temporarily-empty
//!   fields are unobservable.  This is bit-exact and allocation-free.
//! * `current_mv_penalty` is the raw `[2*MAX_DMV+1]` table; the C code
//!   indexes it through `mv_penalty[f_code] + MAX_DMV`, so every index is
//!   biased by `MAX_DMV` here as well.
//! * C `int` is `i32`, `unsigned` is `u32`, `ptrdiff_t` is `isize`.
//!   Overflow uses `wrapping_*` exactly where the C code wraps (shifted
//!   map keys, score arithmetic); `/` and `%` already truncate toward zero
//!   like C89.
//!
//! # Documented limits
//!
//! * `sab_diamond_search` uses Rust's *stable* `sort_by`; glibc `qsort` on
//!   the <= 64 element `minima` array is also stable (insertion/merge sort),
//!   so tie order matches.  `minima_cmp` uses `Ord` instead of C's
//!   `da->height - db->height` (which can overflow); the order is identical
//!   for all non-overflowing heights.
//! * `memset(best, 64, sizeof(int)*8)` in `qpel_motion_search` fills with
//!   the *byte* 64, i.e. each `int` becomes `0x40404040`; the port uses
//!   `[0x4040_4040; 8]` (a naive `[64; 8]` would be wrong).
//! * The C `check(x,y,S,v)` debug macro is only referenced from commented
//!   out lines; it is omitted (dead code).
//! * `cmp_direct_inline`'s `ref[8]` is `c->ref[ref_index + 2][0]`; direct
//!   mode only runs with `ref_index == 0`, so it maps to `ref2_buf` plane 0
//!   at `refp[2]`.  Other `ref_index` values would index past the C array
//!   (undefined behaviour) and are not modelled.
//! * The reference/source plane copies must carry the same edge padding the
//!   C edge emulation provides; reads past the copy are clamped to zero
//!   instead of faulting (C would read whatever the padding holds).
//! * `last_mv` is indexed exactly like the C pointer; the C MV tables carry
//!   a one-element border so `last_mv[ref_mv_xy - 1]` is valid at the
//!   picture origin.  Callers must therefore pass a slice whose index 0 is
//!   the C table origin and ensure `ref_mv_xy >= 1` on the pre-pass path
//!   (or supply the border), matching upstream's allocation.
//! * `MpegEncContext::{pp_time,pb_time}` are `u16` in this crate (C `uint16_t`
//!   promoted to `int`); they are cast to `i32` before the direct-mode
//!   `(time_pb - time_pp) / time_pp` arithmetic.
//! * The C diamond searches share `c->map` / `c->score_map` through pointers
//!   across the nested `epzs -> diamond_search` and `umh -> hex_search`
//!   calls.  The port's `DiaState` owns clones, so the outer search stores
//!   its clone back into `s.me` *before* the nested call and lets the inner
//!   search's store-back be final (otherwise the inner updates are lost).
//! * `full_search` returns the *last evaluated* clipped-check score, not the
//!   minimum: the C `CHECK_MV` macro reassigns the local `d = cmp(...)` on
//!   every call.  The port mirrors this with the score-returning
//!   [`DiaState::check_clipped_mv_score`].
//! * `sab_diamond_search`'s `SAB_CHECK_MV` restarts the `i` loop from 0 on
//!   every insertion - including the *fourth* neighbour `(x, y+1)`, whose
//!   return value must not be dropped.
//! * `ensure_temp` / `ensure_maps` lazily size the scratch `Vec`s (C uses
//!   fixed arrays / a pre-allocated scratchpad); they are idempotent.
//! * The block comparators are handed *compacted* blocks (stride = width)
//!   rather than the real stride: every `me_cmp_func` only reads pixel
//!   values through the stride, so compacting is value-preserving, and it
//!   is what lets the comparator be called with `Some(s)` in safe Rust.

use crate::mpegvideo_enc::{MeCmpFunc, MotionEstContext, MPVEncContext};

// ---------------------------------------------------------------------------
// Constants (motion_est.h / motion_est.c / mpegvideoenc.h / mpegvideo.h)
// ---------------------------------------------------------------------------

/// `MAX_MV` (motion_est.h).
const MAX_MV: i32 = 4096;
/// `MAX_DMV` (motion_est.h).
const MAX_DMV: i32 = 2 * MAX_MV;
/// `ME_MAP_SIZE` (motion_est.h).
const ME_MAP_SIZE: usize = 64;
/// `ME_MAP_SHIFT` (motion_est.c).
const ME_MAP_SHIFT: u32 = 3;
/// `ME_MAP_MV_BITS` (motion_est.c).
const ME_MAP_MV_BITS: u32 = 11;
/// `MAX_SAB_SIZE` (motion_est_template.c).
const MAX_SAB_SIZE: usize = ME_MAP_SIZE;

/// `FLAG_QPEL` (motion_est.c) - must be 1.
const FLAG_QPEL: i32 = 1;
/// `FLAG_CHROMA` (motion_est.c).
const FLAG_CHROMA: i32 = 2;
/// `FLAG_DIRECT` (motion_est.c).
const FLAG_DIRECT: i32 = 4;

/// `AV_PICTURE_TYPE_B` (avcodec.h).
const AV_PICTURE_TYPE_B: i32 = 3;
/// `MV_TYPE_8X8` (mpegvideo.h).
const MV_TYPE_8X8: i32 = 1;
/// `FF_MPV_FLAG_MV0` (mpegvideoenc.h).
const FF_MPV_FLAG_MV0: i32 = 0x0020;

/// `P_LEFT P[1]` (motion_est.c).
const P_LEFT: usize = 1;
/// `P_TOP P[2]` (motion_est.c).
const P_TOP: usize = 2;
/// `P_TOPRIGHT P[3]` (motion_est.c).
const P_TOPRIGHT: usize = 3;
/// `P_MEDIAN P[4]` (motion_est.c).
const P_MEDIAN: usize = 4;
/// `P_MV1 P[9]` (motion_est.c).
const P_MV1: usize = 9;

/// Largest luma block the comparators read (16x16).
const CMP_BLOCK_MAX: usize = 16 * 16;

// ---------------------------------------------------------------------------
// Small helpers (libavutil/common.h, mpegvideoenc.h)
// ---------------------------------------------------------------------------

#[inline]
fn ffmax(a: i32, b: i32) -> i32 {
    a.max(b)
}

#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    a.min(b)
}

#[inline]
fn ffabs(a: i32) -> i32 {
    a.wrapping_abs()
}

/// `COPY3_IF_LT(a, b, c, d, e, f)`: if `a > b` then `a=b, c=d, e=f`.
/// The C macro is always used with `best[0]`/`best[1]` as the `c`/`e`
/// operands, so the port takes the pair together (avoids aliasing two
/// `&mut best[i]`).
#[inline]
fn copy3_if_lt(dmin: &mut i32, d: i32, best: &mut [i32; 2], x: i32, y: i32) {
    if *dmin > d {
        *dmin = d;
        best[0] = x;
        best[1] = y;
    }
}

/// `update_map_generation` (motion_est.c).
fn update_map_generation(c: &mut MotionEstContext) -> u32 {
    c.map_generation = c
        .map_generation
        .wrapping_add(1u32 << (ME_MAP_MV_BITS * 2));
    if c.map_generation == 0 {
        c.map_generation = 1u32 << (ME_MAP_MV_BITS * 2);
        c.map = vec![0; ME_MAP_SIZE];
    }
    c.map_generation
}

/// `Minima` (motion_est.c) - shape-adaptive-search bookkeeping.
#[derive(Clone, Copy, Default)]
struct Minima {
    height: i32,
    x: i32,
    y: i32,
    checked: bool,
}

/// `minima_cmp` (motion_est.c).  C returns `da->height - db->height`;
/// `Ord` gives the same order without the subtraction overflow.
fn minima_cmp(a: &Minima, b: &Minima) -> std::cmp::Ordering {
    a.height.cmp(&b.height)
}

/// Make sure the scratch buffer is large enough for the biggest block the
/// C code writes (`temp + 16*stride` chroma area included).  The C code
/// allocates this once in `ff_mpv_encode_init`; the port lazily grows it so
/// the module is usable with a default-constructed context.
fn ensure_temp(c: &mut MotionEstContext) {
    let need = 32 * c.stride.max(0) as usize + 32 * c.uvstride.max(0) as usize + 512;
    if c.temp.len() < need {
        c.temp.resize(need, 0);
    }
}

/// The C code uses fixed `uint32_t map[ME_MAP_SIZE]` / `score_map[ME_MAP_SIZE]`
/// arrays; the port's `Vec`s must be sized.  Lazily grow them (the caller
/// `ff_me_init` normally does this).
fn ensure_maps(c: &mut MotionEstContext) {
    if c.map.len() < ME_MAP_SIZE {
        c.map.resize(ME_MAP_SIZE, 0);
    }
    if c.score_map.len() < ME_MAP_SIZE {
        c.score_map.resize(ME_MAP_SIZE, 0);
    }
}

/// Copy a `h`-row x `width` block at `src[off + i*stride]` into the flat
/// row-major scratch `dst` (stride `width`).  The comparators only read
/// pixel values through the stride, so compacting is value-preserving.
/// Out-of-range rows read as zero (C reads edge padding).
fn compact_block(dst: &mut [u8], src: &[u8], off: isize, stride: usize, width: usize, h: i32) {
    for i in 0..h as usize {
        let o = off + i as isize * stride as isize;
        let d = &mut dst[i * width..i * width + width];
        if o >= 0 {
            let o = o as usize;
            if let Some(row) = src.get(o..o + width) {
                d.copy_from_slice(row);
                continue;
            }
        }
        d.fill(0);
    }
}

/// Snapshot of the offset tables (Copy) so plane slices can be computed
/// without borrowing `s.me`.
#[derive(Clone, Copy)]
struct Offs {
    src: [[usize; 4]; 4],
    refp: [[usize; 4]; 4],
}

/// `&buf[off..]` for a possibly-negative C pointer offset (clamped at 0).
#[inline]
fn slice_at(buf: &[u8], off: isize) -> &[u8] {
    if off <= 0 {
        buf
    } else {
        let o = off as usize;
        if o < buf.len() {
            &buf[o..]
        } else {
            &[]
        }
    }
}

// ---------------------------------------------------------------------------
// cmp / cmp_hpel / cmp_qpel  (motion_est.c)
//
// The four scratch/plane Vecs are taken out of `s.me` so the comparator can
// be called with `Some(s)` while the block slices live in locals.  See the
// module docs.
// ---------------------------------------------------------------------------

/// The taken-out buffers, restored before returning.  Destructure into
/// locals so the plane slices and the scratch buffer are disjoint borrows.
struct MeBufs {
    temp: Vec<u8>,
    src_buf: [Vec<u8>; 3],
    ref_buf: [Vec<u8>; 3],
    ref2_buf: [Vec<u8>; 3],
    offs: Offs,
}

impl MeBufs {
    #[inline]
    fn take(s: &mut MPVEncContext) -> Self {
        let offs = Offs {
            src: s.me.src,
            refp: s.me.refp,
        };
        Self {
            temp: std::mem::take(&mut s.me.temp),
            src_buf: std::mem::take(&mut s.me.src_buf),
            ref_buf: std::mem::take(&mut s.me.ref_buf),
            ref2_buf: std::mem::take(&mut s.me.ref2_buf),
            offs,
        }
    }
}

/// `c->ref[ref_index][plane] + off` as a slice (C pointer arithmetic).
/// `off` is C `int` arithmetic; the base offset is the byte offset table.
#[inline]
fn ref_slice<'a>(
    ref_buf: &'a [u8],
    ref2_buf: &'a [u8],
    refp: [[usize; 4]; 4],
    ref_index: usize,
    plane: usize,
    off: i32,
) -> &'a [u8] {
    let base = refp[ref_index][plane] as isize + off as isize;
    if ref_index == 2 {
        slice_at(ref2_buf, base)
    } else {
        slice_at(ref_buf, base)
    }
}

/// `c->ref[ref_index + 2][plane] + off` (the C `ref[8]` direct-mode second
/// reference; only `ref_index == 0` is reachable).
#[inline]
fn ref_second_slice<'a>(
    ref_buf: &'a [u8],
    ref2_buf: &'a [u8],
    refp: [[usize; 4]; 4],
    ref_index: usize,
    plane: usize,
    off: i32,
) -> &'a [u8] {
    let second = ref_index + 2;
    let base = refp[second][plane] as isize + off as isize;
    if second == 2 {
        slice_at(ref2_buf, base)
    } else {
        slice_at(ref_buf, base)
    }
}

/// `c->src[src_index][plane]` as a slice.
#[inline]
fn src_slice(src_buf: &[u8], src: [[usize; 4]; 4], src_index: usize, plane: usize) -> &[u8] {
    &src_buf[src[src_index][plane]..]
}

/// `cmp_direct_inline` (motion_est.c).
#[allow(clippy::too_many_arguments)]
fn cmp_direct_inline(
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
    let d;
    ensure_temp(&mut s.me);
    let MeBufs {
        mut temp,
        src_buf,
        ref_buf,
        ref2_buf,
        offs,
    } = MeBufs::take(s);
    if x >= s.me.xmin
        && hx <= s.me.xmax << (qpel + 1)
        && y >= s.me.ymin
        && hy <= s.me.ymax << (qpel + 1)
    {
        let time_pp = s.c.pp_time as i32;
        let time_pb = s.c.pb_time as i32;
        let mask = 2 * qpel + 1;
        if s.c.mv_type == MV_TYPE_8X8 {
            for i in 0..4 {
                let fx = s.me.direct_basis_mv[i][0] + hx;
                let fy = s.me.direct_basis_mv[i][1] + hy;
                let bx = if hx != 0 {
                    fx - s.me.co_located_mv[i][0]
                } else {
                    s.me.co_located_mv[i][0] * (time_pb - time_pp) / time_pp
                        + ((i as i32 & 1) << (qpel + 4))
                };
                let by = if hy != 0 {
                    fy - s.me.co_located_mv[i][1]
                } else {
                    s.me.co_located_mv[i][1] * (time_pb - time_pp) / time_pp
                        + ((i as i32 >> 1) << (qpel + 4))
                };
                let fxy = (fx & mask) + ((fy & mask) << (qpel + 1));
                let bxy = (bx & mask) + ((by & mask) << (qpel + 1));
                let o = 8 * (i as i32 & 1) + 8 * stride * (i as i32 >> 1);
                let dst = &mut temp[o as usize..];
                if qpel != 0 {
                    let put = s.me.qpel_put[1][fxy as usize].unwrap();
                    let avg = s.me.qpel_avg[1][bxy as usize].unwrap();
                    let src = ref_slice(
                        &ref_buf[0],
                        &ref2_buf[0],
                        offs.refp,
                        ref_index as usize,
                        0,
                        (fx >> 2) + (fy >> 2) * stride,
                    );
                    (put)(dst, src, stride as isize);
                    let src8 = ref_second_slice(
                        &ref_buf[0],
                        &ref2_buf[0],
                        offs.refp,
                        ref_index as usize,
                        0,
                        (bx >> 2) + (by >> 2) * stride,
                    );
                    avg(dst, src8, stride as isize);
                } else {
                    let put = s.me.hpel_put[1][fxy as usize].unwrap();
                    let avg = s.me.hpel_avg[1][bxy as usize].unwrap();
                    let src = ref_slice(
                        &ref_buf[0],
                        &ref2_buf[0],
                        offs.refp,
                        ref_index as usize,
                        0,
                        (fx >> 1) + (fy >> 1) * stride,
                    );
                    (put)(dst, src, stride as isize, 8);
                    let src8 = ref_second_slice(
                        &ref_buf[0],
                        &ref2_buf[0],
                        offs.refp,
                        ref_index as usize,
                        0,
                        (bx >> 1) + (by >> 1) * stride,
                    );
                    avg(dst, src8, stride as isize, 8);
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
                let src = ref_slice(
                    &ref_buf[0],
                    &ref2_buf[0],
                    offs.refp,
                    ref_index as usize,
                    0,
                    (fx >> 2) + (fy >> 2) * stride,
                );
                for (dx, dy) in [
                    (0usize, 0usize),
                    (8, 0),
                    (0, 8 * stride as usize),
                    (8, 8 * stride as usize),
                ] {
                    (put)(&mut dst[dx + dy..], &src[dx + dy..], stride as isize);
                }
                let src8 = ref_second_slice(
                    &ref_buf[0],
                    &ref2_buf[0],
                    offs.refp,
                    ref_index as usize,
                    0,
                    (bx >> 2) + (by >> 2) * stride,
                );
                for (dx, dy) in [
                    (0usize, 0usize),
                    (8, 0),
                    (0, 8 * stride as usize),
                    (8, 8 * stride as usize),
                ] {
                    avg(&mut dst[dx + dy..], &src8[dx + dy..], stride as isize);
                }
            } else {
                let put = s.me.hpel_put[0][fxy as usize].unwrap();
                let avg = s.me.hpel_avg[0][bxy as usize].unwrap();
                let src = ref_slice(
                    &ref_buf[0],
                    &ref2_buf[0],
                    offs.refp,
                    ref_index as usize,
                    0,
                    (fx >> 1) + (fy >> 1) * stride,
                );
                (put)(dst, src, stride as isize, 16);
                let src8 = ref_second_slice(
                    &ref_buf[0],
                    &ref2_buf[0],
                    offs.refp,
                    ref_index as usize,
                    0,
                    (bx >> 1) + (by >> 1) * stride,
                );
                avg(dst, src8, stride as isize, 16);
            }
        }
        let src = src_slice(&src_buf[0], offs.src, src_index as usize, 0);
        let mut b1 = [0u8; CMP_BLOCK_MAX];
        let mut b2 = [0u8; CMP_BLOCK_MAX];
        compact_block(&mut b1, &temp, 0, stride as usize, 16, 16);
        compact_block(&mut b2, src, 0, stride as usize, 16, 16);
        d = cmp_func(Some(s), &b1, &b2, 16, 16);
    } else {
        d = 256 * 256 * 256 * 32;
    }
    s.me.temp = temp;
    s.me.src_buf = src_buf;
    s.me.ref_buf = ref_buf;
    s.me.ref2_buf = ref2_buf;
    d
}

/// `cmp_inline` (motion_est.c).
#[allow(clippy::too_many_arguments)]
fn cmp_inline(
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
    let dxy = subx + (suby << (1 + qpel));
    let hx = subx + x * (1 << (1 + qpel));
    let hy = suby + y * (1 << (1 + qpel));
    let mut d;
    let mut uvdxy = 0i32;
    ensure_temp(&mut s.me);
    let MeBufs {
        mut temp,
        src_buf,
        ref_buf,
        ref2_buf,
        offs,
    } = MeBufs::take(s);
    if dxy != 0 {
        let ro = x + y * stride;
        if qpel != 0 {
            if (h << size) == 16 {
                let put = s.me.qpel_put[size as usize][dxy as usize].unwrap();
                let src = ref_slice(&ref_buf[0], &ref2_buf[0], offs.refp, ref_index as usize, 0, ro);
                (put)(&mut temp[..], src, stride as isize);
            } else if size == 0 && h == 8 {
                let put = s.me.qpel_put[1][dxy as usize].unwrap();
                let src = ref_slice(&ref_buf[0], &ref2_buf[0], offs.refp, ref_index as usize, 0, ro);
                (put)(&mut temp[..], src, stride as isize);
                (put)(&mut temp[8..], &src[8..], stride as isize);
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
            let src = ref_slice(&ref_buf[0], &ref2_buf[0], offs.refp, ref_index as usize, 0, ro);
            (put)(&mut temp[..], src, stride as isize, h);
            if chroma {
                uvdxy = dxy | (x & 1) | (2 * (y & 1));
            }
        }
        let src = src_slice(&src_buf[0], offs.src, src_index as usize, 0);
        let width = 16 >> size;
        let mut b1 = [0u8; CMP_BLOCK_MAX];
        let mut b2 = [0u8; CMP_BLOCK_MAX];
        compact_block(&mut b1, &temp, 0, stride as usize, width as usize, h);
        compact_block(&mut b2, src, 0, stride as usize, width as usize, h);
        d = cmp_func(Some(s), &b1, &b2, width as isize, h);
    } else {
        let src = src_slice(&src_buf[0], offs.src, src_index as usize, 0);
        let ro = x + y * stride;
        let r = ref_slice(&ref_buf[0], &ref2_buf[0], offs.refp, ref_index as usize, 0, ro);
        let width = 16 >> size;
        let mut b1 = [0u8; CMP_BLOCK_MAX];
        let mut b2 = [0u8; CMP_BLOCK_MAX];
        compact_block(&mut b1, src, 0, stride as usize, width as usize, h);
        compact_block(&mut b2, r, 0, stride as usize, width as usize, h);
        d = cmp_func(Some(s), &b1, &b2, width as isize, h);
        if chroma {
            uvdxy = (x & 1) + 2 * (y & 1);
        }
    }
    if chroma {
        let uvtemp_off = 16 * stride;
        let uro = (x >> 1) + (y >> 1) * uvstride;
        let put = s.me.hpel_put[(size + 1) as usize][uvdxy as usize].unwrap();
        let r1 = ref_slice(&ref_buf[1], &ref2_buf[1], offs.refp, ref_index as usize, 1, uro);
        let r2 = ref_slice(&ref_buf[2], &ref2_buf[2], offs.refp, ref_index as usize, 2, uro);
        let t = &mut temp[uvtemp_off as usize..];
        (put)(&mut t[..], r1, uvstride as isize, h >> 1);
        (put)(&mut t[8..], r2, uvstride as isize, h >> 1);
        let src1 = src_slice(&src_buf[1], offs.src, src_index as usize, 1);
        let src2 = src_slice(&src_buf[2], offs.src, src_index as usize, 2);
        let cwidth = 8 >> size;
        let mut b1 = [0u8; CMP_BLOCK_MAX];
        let mut b2 = [0u8; CMP_BLOCK_MAX];
        compact_block(
            &mut b1,
            &temp,
            uvtemp_off as isize,
            uvstride as usize,
            cwidth as usize,
            h >> 1,
        );
        compact_block(&mut b2, src1, 0, uvstride as usize, cwidth as usize, h >> 1);
        d += chroma_cmp_func(Some(s), &b1, &b2, cwidth as isize, h >> 1);
        compact_block(
            &mut b1,
            &temp,
            (uvtemp_off + 8) as isize,
            uvstride as usize,
            cwidth as usize,
            h >> 1,
        );
        compact_block(&mut b2, src2, 0, uvstride as usize, cwidth as usize, h >> 1);
        d += chroma_cmp_func(Some(s), &b1, &b2, cwidth as isize, h >> 1);
    }
    s.me.temp = temp;
    s.me.src_buf = src_buf;
    s.me.ref_buf = ref_buf;
    s.me.ref2_buf = ref2_buf;
    d
}

/// `cmp_simple` (motion_est.c).
#[allow(clippy::too_many_arguments)]
fn cmp_simple(
    s: &mut MPVEncContext,
    x: i32,
    y: i32,
    ref_index: i32,
    src_index: i32,
    cmp_func: MeCmpFunc,
    chroma_cmp_func: MeCmpFunc,
) -> i32 {
    cmp_inline(
        s, x, y, 0, 0, 0, 16, ref_index, src_index, cmp_func, chroma_cmp_func, 0, false,
    )
}

/// `cmp_fpel_internal` (motion_est.c).
#[allow(clippy::too_many_arguments)]
fn cmp_fpel_internal(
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
        cmp_direct_inline(
            s, x, y, 0, 0, size, h, ref_index, src_index, cmp_func, chroma_cmp_func,
            flags & FLAG_QPEL,
        )
    } else {
        cmp_inline(
            s, x, y, 0, 0, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 0,
            flags & FLAG_CHROMA != 0,
        )
    }
}

/// `cmp_internal` (motion_est.c).
#[allow(clippy::too_many_arguments)]
fn cmp_internal(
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
        cmp_direct_inline(
            s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func,
            flags & FLAG_QPEL,
        )
    } else {
        cmp_inline(
            s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func,
            flags & FLAG_QPEL, flags & FLAG_CHROMA != 0,
        )
    }
}

/// `cmp` (motion_est.c).  The `av_builtin_constant_p` guards are compile-time
/// hints only; the runtime value checks are equivalent.
#[allow(clippy::too_many_arguments)]
fn cmp(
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
    if flags == 0 && h == 16 && size == 0 && subx == 0 && suby == 0 {
        cmp_simple(s, x, y, ref_index, src_index, cmp_func, chroma_cmp_func)
    } else if subx == 0 && suby == 0 {
        cmp_fpel_internal(s, x, y, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, flags)
    } else {
        cmp_internal(
            s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, flags,
        )
    }
}

/// `cmp_hpel` (motion_est.c).
#[allow(clippy::too_many_arguments)]
fn cmp_hpel(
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
        cmp_direct_inline(
            s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 0,
        )
    } else {
        cmp_inline(
            s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 0,
            flags & FLAG_CHROMA != 0,
        )
    }
}

/// `cmp_qpel` (motion_est.c).
#[allow(clippy::too_many_arguments)]
fn cmp_qpel(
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
        cmp_direct_inline(
            s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 1,
        )
    } else {
        cmp_inline(
            s, x, y, subx, suby, size, h, ref_index, src_index, cmp_func, chroma_cmp_func, 1,
            flags & FLAG_CHROMA != 0,
        )
    }
}

// ---------------------------------------------------------------------------
// LOAD_COMMON / LOAD_COMMON2 state shared by the diamond searches
// ---------------------------------------------------------------------------

/// `LOAD_COMMON` + `LOAD_COMMON2` snapshot.  The C macros bind pointers into
/// `c->map` / `c->score_map`; the port owns clones and stores them back.
/// (`LOAD_COMMON2`'s `qpel` local is unused by the template - only `shift`
/// is read - so it is not modelled.)
struct DiaState {
    score_map: Vec<i32>,
    map: Vec<u32>,
    xmin: i32,
    ymin: i32,
    xmax: i32,
    ymax: i32,
    mv_penalty: Vec<i32>,
    pred_x: i32,
    pred_y: i32,
    map_generation: u32,
    shift: i32,
}

impl DiaState {
    fn new(c: &mut MotionEstContext) -> Self {
        ensure_maps(c);
        Self {
            score_map: c.score_map.clone(),
            map: c.map.clone(),
            xmin: c.xmin,
            ymin: c.ymin,
            xmax: c.xmax,
            ymax: c.ymax,
            mv_penalty: c.current_mv_penalty.clone(),
            pred_x: c.pred_x,
            pred_y: c.pred_y,
            map_generation: c.map_generation,
            shift: 1 + (c.flags & FLAG_QPEL),
        }
    }
    fn store(&mut self, c: &mut MotionEstContext) {
        c.score_map = self.score_map.clone();
        c.map = self.map.clone();
        c.map_generation = self.map_generation;
    }
    /// `mv_penalty[idx]` with the C `+ MAX_DMV` pointer bias.
    #[inline]
    fn pen(&self, idx: i32) -> i32 {
        self.mv_penalty[MAX_DMV.wrapping_add(idx) as usize]
    }
    /// `CHECK_MV(x, y)`.
    #[allow(clippy::too_many_arguments)]
    fn check_mv(
        &mut self,
        s: &mut MPVEncContext,
        x: i32,
        y: i32,
        size: i32,
        h: i32,
        ref_index: i32,
        src_index: i32,
        cmpf: MeCmpFunc,
        chroma_cmpf: MeCmpFunc,
        flags: i32,
        penalty_factor: i32,
        best: &mut [i32; 2],
        dmin: &mut i32,
    ) {
        let key = ((y as u32) << ME_MAP_MV_BITS)
            .wrapping_add(x as u32)
            .wrapping_add(self.map_generation);
        let index =
            ((((y as u32) << ME_MAP_SHIFT).wrapping_add(x as u32)) as usize) & (ME_MAP_SIZE - 1);
        if self.map[index] != key {
            let mut d = cmp(s, x, y, 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags);
            self.map[index] = key;
            self.score_map[index] = d;
            d = d.wrapping_add(
                (self.pen(x.wrapping_shl(self.shift as u32) - self.pred_x)
                    + self.pen(y.wrapping_shl(self.shift as u32) - self.pred_y))
                    * penalty_factor,
            );
            copy3_if_lt(dmin, d, best, x, y);
        }
    }
    /// `CHECK_MV` variant that returns the raw `d` (SAD + penalty) when the
    /// position was evaluated.  `full_search` relies on the C macro's
    /// `d = cmp(...)` *reassignment* (it returns the last evaluated score,
    /// not the minimum), so it needs the score even when it is worse.
    #[allow(clippy::too_many_arguments)]
    fn check_mv_score(
        &mut self,
        s: &mut MPVEncContext,
        x: i32,
        y: i32,
        size: i32,
        h: i32,
        ref_index: i32,
        src_index: i32,
        cmpf: MeCmpFunc,
        chroma_cmpf: MeCmpFunc,
        flags: i32,
        penalty_factor: i32,
        best: &mut [i32; 2],
        dmin: &mut i32,
    ) -> Option<i32> {
        let key = ((y as u32) << ME_MAP_MV_BITS)
            .wrapping_add(x as u32)
            .wrapping_add(self.map_generation);
        let index =
            ((((y as u32) << ME_MAP_SHIFT).wrapping_add(x as u32)) as usize) & (ME_MAP_SIZE - 1);
        if self.map[index] != key {
            let mut d = cmp(s, x, y, 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags);
            self.map[index] = key;
            self.score_map[index] = d;
            d = d.wrapping_add(
                (self.pen(x.wrapping_shl(self.shift as u32) - self.pred_x)
                    + self.pen(y.wrapping_shl(self.shift as u32) - self.pred_y))
                    * penalty_factor,
            );
            copy3_if_lt(dmin, d, best, x, y);
            Some(d)
        } else {
            None
        }
    }
    /// `CHECK_CLIPPED_MV(ax, ay)` score-returning variant (see
    /// [`Self::check_mv_score`]).
    #[allow(clippy::too_many_arguments)]
    fn check_clipped_mv_score(
        &mut self,
        s: &mut MPVEncContext,
        ax: i32,
        ay: i32,
        size: i32,
        h: i32,
        ref_index: i32,
        src_index: i32,
        cmpf: MeCmpFunc,
        chroma_cmpf: MeCmpFunc,
        flags: i32,
        penalty_factor: i32,
        best: &mut [i32; 2],
        dmin: &mut i32,
    ) -> Option<i32> {
        let lx = ax;
        let ly = ay;
        let lx2 = ffmax(self.xmin, ffmin(lx, self.xmax));
        let ly2 = ffmax(self.ymin, ffmin(ly, self.ymax));
        self.check_mv_score(
            s, lx2, ly2, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
            best, dmin,
        )
    }
    /// `CHECK_CLIPPED_MV(ax, ay)`.
    #[allow(clippy::too_many_arguments)]
    fn check_clipped_mv(
        &mut self,
        s: &mut MPVEncContext,
        ax: i32,
        ay: i32,
        size: i32,
        h: i32,
        ref_index: i32,
        src_index: i32,
        cmpf: MeCmpFunc,
        chroma_cmpf: MeCmpFunc,
        flags: i32,
        penalty_factor: i32,
        best: &mut [i32; 2],
        dmin: &mut i32,
    ) {
        let lx = ax;
        let ly = ay;
        let lx2 = ffmax(self.xmin, ffmin(lx, self.xmax));
        let ly2 = ffmax(self.ymin, ffmin(ly, self.ymax));
        self.check_mv(
            s, lx2, ly2, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
            best, dmin,
        );
    }
    /// `CHECK_MV_DIR(x, y, new_dir)`.
    #[allow(clippy::too_many_arguments)]
    fn check_mv_dir(
        &mut self,
        s: &mut MPVEncContext,
        x: i32,
        y: i32,
        new_dir: i32,
        size: i32,
        h: i32,
        ref_index: i32,
        src_index: i32,
        cmpf: MeCmpFunc,
        chroma_cmpf: MeCmpFunc,
        flags: i32,
        penalty_factor: i32,
        best: &mut [i32; 2],
        dmin: &mut i32,
        next_dir: &mut i32,
    ) {
        let key = ((y as u32) << ME_MAP_MV_BITS)
            .wrapping_add(x as u32)
            .wrapping_add(self.map_generation);
        let index =
            ((((y as u32) << ME_MAP_SHIFT).wrapping_add(x as u32)) as usize) & (ME_MAP_SIZE - 1);
        if self.map[index] != key {
            let mut d = cmp(s, x, y, 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags);
            self.map[index] = key;
            self.score_map[index] = d;
            d = d.wrapping_add(
                (self.pen(x.wrapping_shl(self.shift as u32) - self.pred_x)
                    + self.pen(y.wrapping_shl(self.shift as u32) - self.pred_y))
                    * penalty_factor,
            );
            if d < *dmin {
                best[0] = x;
                best[1] = y;
                *dmin = d;
                *next_dir = new_dir;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// no_sub_motion_search / hpel_motion_search / get_mb_score / qpel_motion_search
// ---------------------------------------------------------------------------

/// `no_sub_motion_search` (motion_est_template.c).
pub fn no_sub_motion_search(
    _s: &mut MPVEncContext,
    mx_ptr: &mut i32,
    my_ptr: &mut i32,
    dmin: i32,
    _src_index: i32,
    _ref_index: i32,
    _size: i32,
    _h: i32,
) -> i32 {
    *mx_ptr *= 2;
    *my_ptr *= 2;
    dmin
}

/// `LOAD_COMMON` snapshot for the sub-pel searches.
struct SubCommon {
    score_map: Vec<i32>,
    xmin: i32,
    ymin: i32,
    xmax: i32,
    ymax: i32,
    mv_penalty: Vec<i32>,
    pred_x: i32,
    pred_y: i32,
}

impl SubCommon {
    fn new(c: &mut MotionEstContext) -> Self {
        ensure_maps(c);
        Self {
            score_map: c.score_map.clone(),
            xmin: c.xmin,
            ymin: c.ymin,
            xmax: c.xmax,
            ymax: c.ymax,
            mv_penalty: c.current_mv_penalty.clone(),
            pred_x: c.pred_x,
            pred_y: c.pred_y,
        }
    }
    #[inline]
    fn pen(&self, idx: i32) -> i32 {
        self.mv_penalty[MAX_DMV.wrapping_add(idx) as usize]
    }
    fn store(&mut self, c: &mut MotionEstContext) {
        c.score_map = self.score_map.clone();
    }
}

/// `hpel_motion_search` (motion_est_template.c).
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
    let mut cm = SubCommon::new(&mut s.me);
    let flags = s.me.sub_flags;
    let cmp_sub = s.me.me_sub_cmp[size as usize].unwrap();
    let chroma_cmp_sub = s.me.me_sub_cmp[(size + 1) as usize].unwrap();
    if s.me.skip != 0 {
        *mx_ptr = 0;
        *my_ptr = 0;
        return dmin;
    }
    let mut dminh = dmin;
    if s.me.avctx_me_cmp != s.me.avctx_me_sub_cmp {
        dminh = cmp(
            s, mx, my, 0, 0, size, h, ref_index, src_index, cmp_sub, chroma_cmp_sub, flags,
        );
        if mx != 0 || my != 0 || size > 0 {
            dminh = dminh.wrapping_add(
                (cm.pen(2 * mx - cm.pred_x) + cm.pen(2 * my - cm.pred_y)) * penalty_factor,
            );
        }
    }
    if mx > cm.xmin && mx < cm.xmax && my > cm.ymin && my < cm.ymax {
        let mut d = dminh;
        let index = my * (1 << ME_MAP_SHIFT) + mx;
        let penalty_factor_c = s.me.penalty_factor;
        let t = cm.score_map[(index - (1 << ME_MAP_SHIFT)) as usize & (ME_MAP_SIZE - 1)]
            + (cm.pen(bx - cm.pred_x) + cm.pen(by - 2 - cm.pred_y)) * penalty_factor_c;
        let l = cm.score_map[(index - 1) as usize & (ME_MAP_SIZE - 1)]
            + (cm.pen(bx - 2 - cm.pred_x) + cm.pen(by - cm.pred_y)) * penalty_factor_c;
        let r = cm.score_map[(index + 1) as usize & (ME_MAP_SIZE - 1)]
            + (cm.pen(bx + 2 - cm.pred_x) + cm.pen(by - cm.pred_y)) * penalty_factor_c;
        let b = cm.score_map[(index + (1 << ME_MAP_SHIFT)) as usize & (ME_MAP_SIZE - 1)]
            + (cm.pen(bx - cm.pred_x) + cm.pen(by + 2 - cm.pred_y)) * penalty_factor_c;
        // CHECK_HALF_MV(dx, dy, x, y)
        macro_rules! check {
            ($dx:expr, $dy:expr, $x:expr, $y:expr) => {{
                let ddx: i32 = $dx;
                let ddy: i32 = $dy;
                let xx: i32 = $x;
                let yy: i32 = $y;
                let hx = 2 * xx + ddx;
                let hy = 2 * yy + ddy;
                let mut dd = cmp_hpel(
                    s, xx, yy, ddx, ddy, size, h, ref_index, src_index, cmp_sub, chroma_cmp_sub,
                    flags,
                );
                dd = dd.wrapping_add(
                    (cm.pen(hx - cm.pred_x) + cm.pen(hy - cm.pred_y)) * penalty_factor,
                );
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
    cm.store(&mut s.me);
    dminh
}

/// `get_mb_score` (motion_est_template.c).
#[allow(clippy::too_many_arguments)]
fn get_mb_score(
    s: &mut MPVEncContext,
    mx: i32,
    my: i32,
    src_index: i32,
    ref_index: i32,
    size: i32,
    h: i32,
    add_rate: bool,
) -> i32 {
    let penalty_factor = s.me.mb_penalty_factor;
    let flags = s.me.mb_flags;
    let qpel = flags & FLAG_QPEL;
    let mask = 1 + 2 * qpel;
    let mv_penalty = s.me.current_mv_penalty.clone();
    let pred_x = s.me.pred_x;
    let pred_y = s.me.pred_y;
    let cmp_sub = s.me.mb_cmp[size as usize].unwrap();
    let chroma_cmp_sub = s.me.mb_cmp[(size + 1) as usize].unwrap();
    let mut d = cmp(
        s,
        mx >> (qpel + 1),
        my >> (qpel + 1),
        mx & mask,
        my & mask,
        size,
        h,
        ref_index,
        src_index,
        cmp_sub,
        chroma_cmp_sub,
        flags,
    );
    // FIXME check cbp before adding penalty for (0,0) vector
    if add_rate && (mx != 0 || my != 0 || size > 0) {
        d = d.wrapping_add(
            (mv_penalty[MAX_DMV.wrapping_add(mx - pred_x) as usize]
                + mv_penalty[MAX_DMV.wrapping_add(my - pred_y) as usize])
                * penalty_factor,
        );
    }
    d
}

/// `ff_get_mb_score` (motion_est.c).
pub fn ff_get_mb_score(
    s: &mut MPVEncContext,
    mx: i32,
    my: i32,
    src_index: i32,
    ref_index: i32,
    size: i32,
    h: i32,
    add_rate: i32,
) -> i32 {
    get_mb_score(s, mx, my, src_index, ref_index, size, h, add_rate != 0)
}

/// `qpel_motion_search` (motion_est_template.c).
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
    let mut cm = SubCommon::new(&mut s.me);
    let flags = s.me.sub_flags;
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let cmp_sub = s.me.me_sub_cmp[size as usize].unwrap();
    let chroma_cmp_sub = s.me.me_sub_cmp[(size + 1) as usize].unwrap();
    if s.me.skip != 0 {
        *mx_ptr = 0;
        *my_ptr = 0;
        return dmin;
    }
    let mut dminh = dmin;
    if s.me.avctx_me_cmp != s.me.avctx_me_sub_cmp {
        dminh = cmp(
            s, mx, my, 0, 0, size, h, ref_index, src_index, cmp_sub, chroma_cmp_sub, flags,
        );
        if mx != 0 || my != 0 || size > 0 {
            dminh = dminh.wrapping_add(
                (cm.pen(4 * mx - cm.pred_x) + cm.pen(4 * my - cm.pred_y)) * penalty_factor,
            );
        }
    }
    if mx > cm.xmin && mx < cm.xmax && my > cm.ymin && my < cm.ymax {
        let mut bx = 4 * mx;
        let mut by = 4 * my;
        let mut d = dminh;
        let index = my * (1 << ME_MAP_SHIFT) + mx;
        let t = cm.score_map[(index - (1 << ME_MAP_SHIFT)) as usize & (ME_MAP_SIZE - 1)];
        let l = cm.score_map[(index - 1) as usize & (ME_MAP_SIZE - 1)];
        let r = cm.score_map[(index + 1) as usize & (ME_MAP_SIZE - 1)];
        let b = cm.score_map[(index + (1 << ME_MAP_SHIFT)) as usize & (ME_MAP_SIZE - 1)];
        let cc = cm.score_map[index as usize & (ME_MAP_SIZE - 1)];
        // memset(best, 64, sizeof(int)*8) fills with the *byte* 64.
        let mut best = [0x4040_4040i32; 8];
        let mut best_pos = [[0i32; 2]; 8];
        if s.me.dia_size >= 2 {
            let tl = cm.score_map[(index - (1 << ME_MAP_SHIFT) - 1) as usize & (ME_MAP_SIZE - 1)];
            let bl = cm.score_map[(index + (1 << ME_MAP_SHIFT) - 1) as usize & (ME_MAP_SIZE - 1)];
            let tr = cm.score_map[(index - (1 << ME_MAP_SHIFT) + 1) as usize & (ME_MAP_SIZE - 1)];
            let br = cm.score_map[(index + (1 << ME_MAP_SHIFT) + 1) as usize & (ME_MAP_SIZE - 1)];
            for ny in -3i32..=3 {
                for nx in -3i32..=3 {
                    let t2 = nx as i64 * nx as i64 * (tr + tl - 2 * t) as i64
                        + 4 * nx as i64 * (tr - tl) as i64
                        + 32 * t as i64;
                    let c2 = nx as i64 * nx as i64 * (r + l - 2 * cc) as i64
                        + 4 * nx as i64 * (r - l) as i64
                        + 32 * cc as i64;
                    let b2 = nx as i64 * nx as i64 * (br + bl - 2 * b) as i64
                        + 4 * nx as i64 * (br - bl) as i64
                        + 32 * b as i64;
                    let score = (ny as i64 * ny as i64 * (b2 + t2 - 2 * c2)
                        + 4 * ny as i64 * (b2 - t2)
                        + 32 * c2
                        + 512)
                        >> 10;
                    if (nx & 3) == 0 && (ny & 3) == 0 {
                        continue;
                    }
                    let score = score as i32
                        + (cm.pen(4 * mx + nx - cm.pred_x)
                            + cm.pen(4 * my + ny - cm.pred_y))
                            * penalty_factor;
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
                if map[(index - (1 << ME_MAP_SHIFT) - 1) as usize & (ME_MAP_SIZE - 1)]
                    == ((my - 1) * (1 << ME_MAP_MV_BITS) + (mx - 1) + map_generation as i32)
                        as u32
                {
                    tl = cm.score_map
                        [(index - (1 << ME_MAP_SHIFT) - 1) as usize & (ME_MAP_SIZE - 1)];
                } else {
                    tl = cmp(
                        s, mx - 1, my - 1, 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                        flags,
                    );
                }
            }
            let cxy = 2 * tl + (cx + cy) / 4 - (cx2 + cy2) - 2 * cc;
            for ny in -3i32..=3 {
                for nx in -3i32..=3 {
                    let mut score = ny * nx * cxy
                        + nx * nx * cx2
                        + ny * ny * cy2
                        + nx * cx
                        + ny * cy
                        + 32 * cc;
                    if (nx & 3) == 0 && (ny & 3) == 0 {
                        continue;
                    }
                    score = score.wrapping_add(
                        32 * (cm.pen(4 * mx + nx - cm.pred_x)
                            + cm.pen(4 * my + ny - cm.pred_y))
                            * penalty_factor,
                    );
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
            let mut dd = cmp_qpel(
                s,
                nx >> 2,
                ny >> 2,
                nx & 3,
                ny & 3,
                size,
                h,
                ref_index,
                src_index,
                cmpf,
                chroma_cmpf,
                flags,
            );
            dd = dd.wrapping_add(
                (cm.pen(nx - cm.pred_x) + cm.pen(ny - cm.pred_y)) * penalty_factor,
            );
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
    cm.store(&mut s.me);
    dminh
}

// ---------------------------------------------------------------------------
// Diamond searches (motion_est_template.c)
// ---------------------------------------------------------------------------

/// `small_diamond_search` (motion_est_template.c).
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
    let mut ds = DiaState::new(&mut s.me);
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let mut next_dir = -1;
    {
        // ensure that the best point is in the MAP as h/qpel refinement needs it
        let key = ((best[1] as u32) << ME_MAP_MV_BITS)
            .wrapping_add(best[0] as u32)
            .wrapping_add(ds.map_generation);
        let index = (((best[1] as u32) << ME_MAP_SHIFT).wrapping_add(best[0] as u32) as usize)
            & (ME_MAP_SIZE - 1);
        if ds.map[index] != key {
            // this will be executed only very rarely
            ds.score_map[index] = cmp(
                s, best[0], best[1], 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags,
            );
            ds.map[index] = key;
        }
    }
    let mut dmin = dmin;
    loop {
        let dir = next_dir;
        let x = best[0];
        let y = best[1];
        next_dir = -1;
        if dir != 2 && x > ds.xmin {
            ds.check_mv_dir(
                s, x - 1, y, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
                penalty_factor, best, &mut dmin, &mut next_dir,
            );
        }
        if dir != 3 && y > ds.ymin {
            ds.check_mv_dir(
                s, x, y - 1, 1, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
                penalty_factor, best, &mut dmin, &mut next_dir,
            );
        }
        if dir != 0 && x < ds.xmax {
            ds.check_mv_dir(
                s, x + 1, y, 2, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
                penalty_factor, best, &mut dmin, &mut next_dir,
            );
        }
        if dir != 1 && y < ds.ymax {
            ds.check_mv_dir(
                s, x, y + 1, 3, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
                penalty_factor, best, &mut dmin, &mut next_dir,
            );
        }
        if next_dir == -1 {
            ds.store(&mut s.me);
            return dmin;
        }
    }
}

/// `funny_diamond_search` (motion_est_template.c).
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
    let mut ds = DiaState::new(&mut s.me);
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let mut dmin = dmin;
    // C: for(dia_size=1; dia_size<=4; dia_size++) with `dia_size=0` restart.
    let mut dia_size = 1;
    while dia_size <= 4 {
        let x = best[0];
        let y = best[1];
        if dia_size & (dia_size - 1) != 0 {
            dia_size += 1;
            continue;
        }
        if x + dia_size > ds.xmax
            || x - dia_size < ds.xmin
            || y + dia_size > ds.ymax
            || y - dia_size < ds.ymin
        {
            dia_size += 1;
            continue;
        }
        let mut dir = 0;
        while dir < dia_size {
            ds.check_mv(
                s, x + dir, y + dia_size - dir, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags, penalty_factor, best, &mut dmin,
            );
            ds.check_mv(
                s, x + dia_size - dir, y - dir, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags, penalty_factor, best, &mut dmin,
            );
            ds.check_mv(
                s, x - dir, y - dia_size + dir, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags, penalty_factor, best, &mut dmin,
            );
            ds.check_mv(
                s, x - dia_size + dir, y + dir, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags, penalty_factor, best, &mut dmin,
            );
            dir += 2;
        }
        if x != best[0] || y != best[1] {
            dia_size = 0;
        }
        dia_size += 1;
    }
    ds.store(&mut s.me);
    dmin
}

/// `hex_search` (motion_est_template.c).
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
    let mut ds = DiaState::new(&mut s.me);
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let mut dmin = dmin;
    let dec = dia_size & (dia_size - 1);
    let mut dia_size = dia_size;
    while dia_size != 0 {
        loop {
            let x = best[0];
            let y = best[1];
            ds.check_clipped_mv(
                s, x - dia_size, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
                penalty_factor, best, &mut dmin,
            );
            ds.check_clipped_mv(
                s, x + dia_size, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
                penalty_factor, best, &mut dmin,
            );
            ds.check_clipped_mv(
                s, x + (dia_size >> 1), y + dia_size, size, h, ref_index, src_index, cmpf,
                chroma_cmpf, flags, penalty_factor, best, &mut dmin,
            );
            ds.check_clipped_mv(
                s, x + (dia_size >> 1), y - dia_size, size, h, ref_index, src_index, cmpf,
                chroma_cmpf, flags, penalty_factor, best, &mut dmin,
            );
            if dia_size > 1 {
                ds.check_clipped_mv(
                    s, x + (-dia_size >> 1), y + dia_size, size, h, ref_index, src_index, cmpf,
                    chroma_cmpf, flags, penalty_factor, best, &mut dmin,
                );
                ds.check_clipped_mv(
                    s, x + (-dia_size >> 1), y - dia_size, size, h, ref_index, src_index, cmpf,
                    chroma_cmpf, flags, penalty_factor, best, &mut dmin,
                );
            }
            if best[0] == x && best[1] == y {
                break;
            }
        }
        dia_size = if dec != 0 { dia_size - 1 } else { dia_size >> 1 };
    }
    ds.store(&mut s.me);
    dmin
}

/// `l2s_dia_search` (motion_est_template.c).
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
    let mut ds = DiaState::new(&mut s.me);
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let mut dmin = dmin;
    let mut dia_size = s.me.dia_size & 0xFF;
    let dec = dia_size & (dia_size - 1);
    const HEX: [[i32; 2]; 8] = [
        [-2, 0],
        [-1, -1],
        [0, -2],
        [1, -1],
        [2, 0],
        [1, 1],
        [0, 2],
        [-1, 1],
    ];
    while dia_size != 0 {
        loop {
            let x = best[0];
            let y = best[1];
            for i in 0..8 {
                ds.check_clipped_mv(
                    s, x + HEX[i][0] * dia_size, y + HEX[i][1] * dia_size, size, h, ref_index,
                    src_index, cmpf, chroma_cmpf, flags, penalty_factor, best, &mut dmin,
                );
            }
            if best[0] == x && best[1] == y {
                break;
            }
        }
        dia_size = if dec != 0 { dia_size - 1 } else { dia_size >> 1 };
    }
    let x = best[0];
    let y = best[1];
    ds.check_clipped_mv(
        s, x + 1, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
        best, &mut dmin,
    );
    ds.check_clipped_mv(
        s, x, y + 1, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
        best, &mut dmin,
    );
    ds.check_clipped_mv(
        s, x - 1, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
        best, &mut dmin,
    );
    ds.check_clipped_mv(
        s, x, y - 1, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
        best, &mut dmin,
    );
    ds.store(&mut s.me);
    dmin
}

/// `umh_search` (motion_est_template.c).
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
    let mut ds = DiaState::new(&mut s.me);
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let mut dmin = dmin;
    let dia_size = s.me.dia_size & 0xFE;
    const HEX: [[i32; 2]; 16] = [
        [-4, -2],
        [-4, -1],
        [-4, 0],
        [-4, 1],
        [-4, 2],
        [4, -2],
        [4, -1],
        [4, 0],
        [4, 1],
        [4, 2],
        [-2, 3],
        [0, 4],
        [2, 3],
        [-2, -3],
        [0, -4],
        [2, -3],
    ];
    let mut x = best[0];
    let mut y = best[1];
    let mut x2 = ffmax(x - dia_size + 1, ds.xmin);
    while x2 <= ffmin(x + dia_size - 1, ds.xmax) {
        ds.check_mv(
            s, x2, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
            best, &mut dmin,
        );
        x2 += 2;
    }
    let mut y2 = ffmax(y - dia_size / 2 + 1, ds.ymin);
    while y2 <= ffmin(y + dia_size / 2 - 1, ds.ymax) {
        ds.check_mv(
            s, x, y2, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
            best, &mut dmin,
        );
        y2 += 2;
    }
    x = best[0];
    y = best[1];
    let mut y2 = ffmax(y - 2, ds.ymin);
    while y2 <= ffmin(y + 2, ds.ymax) {
        let mut x2 = ffmax(x - 2, ds.xmin);
        while x2 <= ffmin(x + 2, ds.xmax) {
            ds.check_mv(
                s, x2, y2, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
                best, &mut dmin,
            );
            x2 += 1;
        }
        y2 += 1;
    }
    // FIXME prevent the CLIP stuff
    let mut j = 1;
    while j <= dia_size / 4 {
        for i in 0..16 {
            ds.check_clipped_mv(
                s, x + HEX[i][0] * j, y + HEX[i][1] * j, size, h, ref_index, src_index, cmpf,
                chroma_cmpf, flags, penalty_factor, best, &mut dmin,
            );
        }
        j += 1;
    }
    ds.store(&mut s.me);
    hex_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags, 2)
}

/// `full_search` (motion_est_template.c).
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
    let mut ds = DiaState::new(&mut s.me);
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let mut dmin = dmin;
    let dia_size = s.me.dia_size & 0xFF;
    let mut y = ffmax(-dia_size, ds.ymin);
    while y <= ffmin(dia_size, ds.ymax) {
        let mut x = ffmax(-dia_size, ds.xmin);
        while x <= ffmin(dia_size, ds.xmax) {
            ds.check_mv(
                s, x, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor,
                best, &mut dmin,
            );
            x += 1;
        }
        y += 1;
    }
    let x = best[0];
    let y = best[1];
    let mut d = dmin;
    // C: `d = dmin;` then each CHECK_CLIPPED_MV *reassigns* `d = cmp(...) +
    // penalty` (the C returns the *last* evaluated score, not the minimum).
    // The parameter `dmin` is updated too but discarded, and `best` is
    // restored to the pre-check (x,y) below.
    let mut cdmin = dmin;
    if let Some(sd) = ds.check_clipped_mv_score(
        s, x, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor, best,
        &mut cdmin,
    ) {
        d = sd;
    }
    if let Some(sd) = ds.check_clipped_mv_score(
        s, x + 1, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor, best,
        &mut cdmin,
    ) {
        d = sd;
    }
    if let Some(sd) = ds.check_clipped_mv_score(
        s, x, y + 1, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor, best,
        &mut cdmin,
    ) {
        d = sd;
    }
    if let Some(sd) = ds.check_clipped_mv_score(
        s, x - 1, y, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor, best,
        &mut cdmin,
    ) {
        d = sd;
    }
    if let Some(sd) = ds.check_clipped_mv_score(
        s, x, y - 1, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags, penalty_factor, best,
        &mut cdmin,
    ) {
        d = sd;
    }
    best[0] = x;
    best[1] = y;
    ds.store(&mut s.me);
    d
}

/// `SAB_CHECK_MV(ax, ay)` - inserts into the sorted `minima` list.
/// Returns `true` when the C macro would `i=-1; continue;` (restart scan).
#[allow(clippy::too_many_arguments)]
fn sab_check_mv(
    ds: &mut DiaState,
    s: &mut MPVEncContext,
    ax: i32,
    ay: i32,
    minima: &mut [Minima],
    minima_count: usize,
    size: i32,
    h: i32,
    ref_index: i32,
    src_index: i32,
    cmpf: MeCmpFunc,
    chroma_cmpf: MeCmpFunc,
    flags: i32,
    penalty_factor: i32,
) -> bool {
    let key = ((ay as u32) << ME_MAP_MV_BITS)
        .wrapping_add(ax as u32)
        .wrapping_add(ds.map_generation);
    let index =
        ((((ay as u32) << ME_MAP_SHIFT).wrapping_add(ax as u32)) as usize) & (ME_MAP_SIZE - 1);
    if ds.map[index] != key {
        let mut d = cmp(s, ax, ay, 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags);
        ds.map[index] = key;
        ds.score_map[index] = d;
        d = d.wrapping_add(
            (ds.pen(ax.wrapping_shl(ds.shift as u32) - ds.pred_x)
                + ds.pen(ay.wrapping_shl(ds.shift as u32) - ds.pred_y))
                * penalty_factor,
        );
        if d < minima[minima_count - 1].height {
            let mut j = 0;
            while d >= minima[j].height {
                j += 1;
            }
            minima.copy_within(j..minima_count - 1, j + 1);
            minima[j].checked = false;
            minima[j].height = d;
            minima[j].x = ax;
            minima[j].y = ay;
            return true;
        }
    }
    false
}

/// `sab_diamond_search` (motion_est_template.c).
pub fn sab_diamond_search(
    s: &mut MPVEncContext,
    best: &mut [i32; 2],
    _dmin: i32,
    src_index: i32,
    ref_index: i32,
    penalty_factor: i32,
    size: i32,
    h: i32,
    flags: i32,
) -> i32 {
    let mut ds = DiaState::new(&mut s.me);
    let mut minima = [Minima::default(); MAX_SAB_SIZE];
    let minima_count = ffabs(s.me.dia_size) as usize;
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    // av_assert1(minima_count <= MAX_SAB_SIZE)
    let mut j = 0usize;
    let mut i = 0usize;
    while i < ME_MAP_SIZE && j < MAX_SAB_SIZE {
        let mut key = ds.map[i];
        key = key.wrapping_add((1u32 << (ME_MAP_MV_BITS - 1)) + (1u32 << (2 * ME_MAP_MV_BITS - 1)));
        if (key & (!0u32 << (2 * ME_MAP_MV_BITS))) != ds.map_generation {
            i += 1;
            continue;
        }
        minima[j].height = ds.score_map[i];
        minima[j].x = (key & ((1u32 << ME_MAP_MV_BITS) - 1)) as i32;
        let k2 = key >> ME_MAP_MV_BITS;
        minima[j].y = (k2 & ((1u32 << ME_MAP_MV_BITS) - 1)) as i32;
        minima[j].x -= 1 << (ME_MAP_MV_BITS - 1);
        minima[j].y -= 1 << (ME_MAP_MV_BITS - 1);
        // all entries in map should be in range except if the mv overflows
        // their ME_MAP_MV_BITS bits space
        if minima[j].x > ds.xmax
            || minima[j].x < ds.xmin
            || minima[j].y > ds.ymax
            || minima[j].y < ds.ymin
        {
            i += 1;
            continue;
        }
        minima[j].checked = false;
        if minima[j].x != 0 || minima[j].y != 0 {
            minima[j].height = minima[j].height.wrapping_add(
                (ds.pen(minima[j].x.wrapping_shl(ds.shift as u32) - ds.pred_x)
                    + ds.pen(minima[j].y.wrapping_shl(ds.shift as u32) - ds.pred_y))
                    * penalty_factor,
            );
        }
        j += 1;
        i += 1;
    }
    minima[..j].sort_by(minima_cmp);
    while j < minima_count {
        minima[j].height = 256 * 256 * 256 * 64;
        minima[j].checked = false;
        minima[j].x = 0;
        minima[j].y = 0;
        j += 1;
    }
    // C: for(i=0; i<minima_count; i++) with SAB_CHECK_MV doing i=-1; continue;
    let mut i = 0usize;
    while i < minima_count {
        let x = minima[i].x;
        let y = minima[i].y;
        if minima[i].checked {
            i += 1;
            continue;
        }
        if x >= ds.xmax || x <= ds.xmin || y >= ds.ymax || y <= ds.ymin {
            i += 1;
            continue;
        }
        if sab_check_mv(
            &mut ds, s, x - 1, y, &mut minima, minima_count, size, h, ref_index, src_index, cmpf,
            chroma_cmpf, flags, penalty_factor,
        ) {
            i = 0;
            continue;
        }
        if sab_check_mv(
            &mut ds, s, x + 1, y, &mut minima, minima_count, size, h, ref_index, src_index, cmpf,
            chroma_cmpf, flags, penalty_factor,
        ) {
            i = 0;
            continue;
        }
        if sab_check_mv(
            &mut ds, s, x, y - 1, &mut minima, minima_count, size, h, ref_index, src_index, cmpf,
            chroma_cmpf, flags, penalty_factor,
        ) {
            i = 0;
            continue;
        }
        if sab_check_mv(
            &mut ds, s, x, y + 1, &mut minima, minima_count, size, h, ref_index, src_index, cmpf,
            chroma_cmpf, flags, penalty_factor,
        ) {
            i = 0;
            continue;
        }
        minima[i].checked = true;
        i += 1;
    }
    best[0] = minima[0].x;
    best[1] = minima[0].y;
    let mut dmin = minima[0].height;
    if best[0] < ds.xmax && best[0] > ds.xmin && best[1] < ds.ymax && best[1] > ds.ymin {
        // ensure that the reference samples for hpel refinement are in the map
        ds.check_mv(
            s, best[0] - 1, best[1], size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
            penalty_factor, best, &mut dmin,
        );
        ds.check_mv(
            s, best[0] + 1, best[1], size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
            penalty_factor, best, &mut dmin,
        );
        ds.check_mv(
            s, best[0], best[1] - 1, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
            penalty_factor, best, &mut dmin,
        );
        ds.check_mv(
            s, best[0], best[1] + 1, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
            penalty_factor, best, &mut dmin,
        );
    }
    ds.store(&mut s.me);
    dmin
}

/// `var_diamond_search` (motion_est_template.c).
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
    let mut ds = DiaState::new(&mut s.me);
    let cmpf = s.me.me_cmp[size as usize].unwrap();
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let mut dmin = dmin;
    // C: for(dia_size=1; dia_size<=c->dia_size; dia_size++) with `dia_size=0`
    // restart.
    let mut dia_size = 1;
    while dia_size <= s.me.dia_size {
        let x = best[0];
        let y = best[1];
        let start = ffmax(0, y + dia_size - ds.ymax);
        let end = ffmin(dia_size, ds.xmax - x + 1);
        let mut dir = start;
        while dir < end {
            ds.check_mv(
                s, x + dir, y + dia_size - dir, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags, penalty_factor, best, &mut dmin,
            );
            dir += 1;
        }
        let start = ffmax(0, x + dia_size - ds.xmax);
        let end = ffmin(dia_size, y - ds.ymin + 1);
        let mut dir = start;
        while dir < end {
            ds.check_mv(
                s, x + dia_size - dir, y - dir, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags, penalty_factor, best, &mut dmin,
            );
            dir += 1;
        }
        let start = ffmax(0, -y + dia_size + ds.ymin);
        let end = ffmin(dia_size, x - ds.xmin + 1);
        let mut dir = start;
        while dir < end {
            ds.check_mv(
                s, x - dir, y - dia_size + dir, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags, penalty_factor, best, &mut dmin,
            );
            dir += 1;
        }
        let start = ffmax(0, -x + dia_size + ds.xmin);
        let end = ffmin(dia_size, ds.ymax - y + 1);
        let mut dir = start;
        while dir < end {
            ds.check_mv(
                s, x - dia_size + dir, y + dir, size, h, ref_index, src_index, cmpf, chroma_cmpf,
                flags, penalty_factor, best, &mut dmin,
            );
            dir += 1;
        }
        if x != best[0] || y != best[1] {
            dia_size = 0;
        }
        dia_size += 1;
    }
    ds.store(&mut s.me);
    dmin
}

/// `diamond_search` (motion_est_template.c).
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
        hex_search(
            s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags,
            s.me.dia_size & 0xFF,
        )
    } else if s.me.dia_size > 256 {
        l2s_dia_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    } else {
        var_diamond_search(s, best, dmin, src_index, ref_index, penalty_factor, size, h, flags)
    }
}

// ---------------------------------------------------------------------------
// EPZS (motion_est_template.c)
// ---------------------------------------------------------------------------

/// `epzs_motion_search_internal` (motion_est_template.c).
///
/// `P` is the C `int P[10][2]` candidate list (`P_LEFT=P[1]`, `P_TOP=P[2]`,
/// `P_TOPRIGHT=P[3]`, `P_MEDIAN=P[4]`, `P_MV1=P[9]`).
#[allow(clippy::too_many_arguments)]
fn epzs_motion_search_internal(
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
    let ref_mv_stride = s.c.mb_stride;
    let ref_mv_xy = s.c.mb_x + s.c.mb_y * ref_mv_stride;
    let penalty_factor;
    let cmpf;
    let chroma_cmpf;
    if s.me.pre_pass != 0 {
        penalty_factor = s.me.pre_penalty_factor;
        cmpf = s.me.me_pre_cmp[size as usize].unwrap();
        chroma_cmpf = s.me.me_pre_cmp[(size + 1) as usize].unwrap();
    } else {
        penalty_factor = s.me.penalty_factor;
        cmpf = s.me.me_cmp[size as usize].unwrap();
        chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    }
    let map_generation = update_map_generation(&mut s.me);
    let mut ds = DiaState::new(&mut s.me);
    ds.map_generation = map_generation;
    let mut dmin = cmp(
        s, 0, 0, 0, 0, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
    );
    ds.map[0] = map_generation;
    ds.score_map[0] = dmin;
    // FIXME precalc first term below?
    if (s.c.pict_type == AV_PICTURE_TYPE_B && s.me.flags & FLAG_DIRECT == 0)
        || s.mpv_flags & FF_MPV_FLAG_MV0 != 0
    {
        dmin = dmin.wrapping_add((ds.pen(ds.pred_x) + ds.pen(ds.pred_y)) * penalty_factor);
    }
    let last = |i: isize| -> i32 {
        (last_mv[i as usize][0] as i32 * ref_mv_scale + (1 << 15)) >> 16
    };
    let lasty = |i: isize| -> i32 {
        (last_mv[i as usize][1] as i32 * ref_mv_scale + (1 << 15)) >> 16
    };
    // first line
    if s.c.first_slice_line != 0 {
        ds.check_mv(
            s, p[P_LEFT][0] >> ds.shift, p[P_LEFT][1] >> ds.shift, size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_clipped_mv(
            s, last(ref_mv_xy as isize), lasty(ref_mv_xy as isize), size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
    } else {
        if dmin < ((h * h * s.me.avctx_mv0_threshold) >> 8)
            && (p[P_LEFT][0] | p[P_LEFT][1] | p[P_TOP][0] | p[P_TOP][1] | p[P_TOPRIGHT][0]
                | p[P_TOPRIGHT][1])
                == 0
        {
            *mx_ptr = 0;
            *my_ptr = 0;
            s.me.skip = 1;
            ds.store(&mut s.me);
            return dmin;
        }
        ds.check_mv(
            s, p[P_MEDIAN][0] >> ds.shift, p[P_MEDIAN][1] >> ds.shift, size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_clipped_mv(
            s, p[P_MEDIAN][0] >> ds.shift, (p[P_MEDIAN][1] >> ds.shift) - 1, size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_clipped_mv(
            s, p[P_MEDIAN][0] >> ds.shift, (p[P_MEDIAN][1] >> ds.shift) + 1, size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_clipped_mv(
            s, (p[P_MEDIAN][0] >> ds.shift) - 1, p[P_MEDIAN][1] >> ds.shift, size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_clipped_mv(
            s, (p[P_MEDIAN][0] >> ds.shift) + 1, p[P_MEDIAN][1] >> ds.shift, size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_clipped_mv(
            s, last(ref_mv_xy as isize), lasty(ref_mv_xy as isize), size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_mv(
            s, p[P_LEFT][0] >> ds.shift, p[P_LEFT][1] >> ds.shift, size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_mv(
            s, p[P_TOP][0] >> ds.shift, p[P_TOP][1] >> ds.shift, size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_mv(
            s, p[P_TOPRIGHT][0] >> ds.shift, p[P_TOPRIGHT][1] >> ds.shift, size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
    }
    if dmin > h * h * 4 {
        if s.me.pre_pass != 0 {
            ds.check_clipped_mv(
                s, last(ref_mv_xy as isize - 1), lasty(ref_mv_xy as isize - 1), size, h, ref_index,
                src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
            );
            if s.c.first_slice_line == 0 {
                ds.check_clipped_mv(
                    s, last(ref_mv_xy as isize - ref_mv_stride as isize),
                    lasty(ref_mv_xy as isize - ref_mv_stride as isize), size, h, ref_index,
                    src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
                );
            }
        } else {
            ds.check_clipped_mv(
                s, last(ref_mv_xy as isize + 1), lasty(ref_mv_xy as isize + 1), size, h, ref_index,
                src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
            );
            if s.c.mb_y + 1 < s.c.end_mb_y {
                // FIXME replace at least with last_slice_line
                ds.check_clipped_mv(
                    s, last(ref_mv_xy as isize + ref_mv_stride as isize),
                    lasty(ref_mv_xy as isize + ref_mv_stride as isize), size, h, ref_index,
                    src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
                );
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
                if mx > ds.xmax || mx < ds.xmin || my > ds.ymax || my < ds.ymin {
                    continue;
                }
                ds.check_mv(
                    s, mx, my, size, h, ref_index, src_index, cmpf, chroma_cmpf, flags,
                    penalty_factor, &mut best, &mut dmin,
                );
            }
        }
    }
    // Store the EPZS map/score_map updates before the nested diamond search:
    // the C code shares c->map/c->score_map through pointers, so the inner
    // search sees (and keeps) the outer search's updates.  The port's
    // DiaState owns clones, so the inner search must clone the *updated*
    // arrays (storing first) and its own store-back is then final.
    ds.store(&mut s.me);
    dmin = diamond_search(
        s, &mut best, dmin, src_index, ref_index, penalty_factor, size, h, flags,
    );
    *mx_ptr = best[0];
    *my_ptr = best[1];
    dmin
}

/// `ff_epzs_motion_search` (motion_est.c).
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
        epzs_motion_search_internal(
            s, mx_ptr, my_ptr, p, src_index, ref_index, last_mv, ref_mv_scale, 0, 0, 16,
        )
    } else {
        let flags = s.me.flags;
        epzs_motion_search_internal(
            s, mx_ptr, my_ptr, p, src_index, ref_index, last_mv, ref_mv_scale, flags, size, h,
        )
    }
}

/// `epzs_motion_search2` (motion_est_template.c).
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
    let chroma_cmpf = s.me.me_cmp[(size + 1) as usize].unwrap();
    let map_generation = update_map_generation(&mut s.me);
    let flags = s.me.flags;
    let mut ds = DiaState::new(&mut s.me);
    ds.map_generation = map_generation;
    let mut dmin = 1_000_000;
    let last = |i: isize| -> i32 {
        (last_mv[i as usize][0] as i32 * ref_mv_scale + (1 << 15)) >> 16
    };
    let lasty = |i: isize| -> i32 {
        (last_mv[i as usize][1] as i32 * ref_mv_scale + (1 << 15)) >> 16
    };
    // first line
    if s.c.first_slice_line != 0 {
        ds.check_mv(
            s, p[P_LEFT][0] >> ds.shift, p[P_LEFT][1] >> ds.shift, size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_clipped_mv(
            s, last(ref_mv_xy as isize), lasty(ref_mv_xy as isize), size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_mv(
            s, p[P_MV1][0] >> ds.shift, p[P_MV1][1] >> ds.shift, size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
    } else {
        ds.check_mv(
            s, p[P_MV1][0] >> ds.shift, p[P_MV1][1] >> ds.shift, size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        // FIXME try some early stop
        ds.check_mv(
            s, p[P_MEDIAN][0] >> ds.shift, p[P_MEDIAN][1] >> ds.shift, size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_mv(
            s, p[P_LEFT][0] >> ds.shift, p[P_LEFT][1] >> ds.shift, size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_mv(
            s, p[P_TOP][0] >> ds.shift, p[P_TOP][1] >> ds.shift, size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_mv(
            s, p[P_TOPRIGHT][0] >> ds.shift, p[P_TOPRIGHT][1] >> ds.shift, size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        ds.check_clipped_mv(
            s, last(ref_mv_xy as isize), lasty(ref_mv_xy as isize), size, h, ref_index, src_index,
            cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
    }
    if dmin > 64 * 4 {
        ds.check_clipped_mv(
            s, last(ref_mv_xy as isize + 1), lasty(ref_mv_xy as isize + 1), size, h, ref_index,
            src_index, cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
        );
        if s.c.mb_y + 1 < s.c.end_mb_y {
            // FIXME replace at least with last_slice_line
            ds.check_clipped_mv(
                s, last(ref_mv_xy as isize + ref_mv_stride as isize),
                lasty(ref_mv_xy as isize + ref_mv_stride as isize), size, h, ref_index, src_index,
                cmpf, chroma_cmpf, flags, penalty_factor, &mut best, &mut dmin,
            );
        }
    }
    // Store the EPZS map/score_map updates before the nested diamond search:
    // the C code shares c->map/c->score_map through pointers, so the inner
    // search sees (and keeps) the outer search's updates.  The port's
    // DiaState owns clones, so the inner search must clone the *updated*
    // arrays (storing first) and its own store-back is then final.
    ds.store(&mut s.me);
    dmin = diamond_search(
        s, &mut best, dmin, src_index, ref_index, penalty_factor, size, h, flags,
    );
    *mx_ptr = best[0];
    *my_ptr = best[1];
    dmin
}

// ---------------------------------------------------------------------------
// Unit tests for the pure helpers (no MPVEncContext needed).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffmax_ffmin_ffabs() {
        assert_eq!(ffmax(3, 5), 5);
        assert_eq!(ffmax(-3, -5), -3);
        assert_eq!(ffmin(3, 5), 3);
        assert_eq!(ffmin(-3, -5), -5);
        assert_eq!(ffabs(-7), 7);
        assert_eq!(ffabs(0), 0);
        // C FFABS(INT_MIN) is UB; wrapping_abs mirrors the two's-complement result.
        assert_eq!(ffabs(i32::MIN), i32::MIN);
    }

    #[test]
    fn copy3_if_lt_semantics() {
        // if dmin > d then dmin=d, best=(x,y)
        let mut dmin = 10;
        let mut best = [0, 0];
        copy3_if_lt(&mut dmin, 5, &mut best, 3, 4);
        assert_eq!(dmin, 5);
        assert_eq!(best, [3, 4]);
        // not less: unchanged
        copy3_if_lt(&mut dmin, 7, &mut best, 9, 9);
        assert_eq!(dmin, 5);
        assert_eq!(best, [3, 4]);
        // equal: unchanged (strict <)
        copy3_if_lt(&mut dmin, 5, &mut best, 1, 1);
        assert_eq!(dmin, 5);
        assert_eq!(best, [3, 4]);
    }

    #[test]
    fn update_map_generation_wraps() {
        let mut c = MotionEstContext::default();
        c.map = vec![0; ME_MAP_SIZE];
        c.map_generation = 0;
        let g = update_map_generation(&mut c);
        assert_eq!(g, 1u32 << (ME_MAP_MV_BITS * 2));
        assert_eq!(c.map_generation, g);
        // force wrap: map_generation + (1<<22) == 0 (mod 2^32) -> reset
        c.map_generation = 0xFFC0_0000;
        c.map[0] = 0xDEAD_BEEF;
        let g2 = update_map_generation(&mut c);
        assert_eq!(g2, 1u32 << (ME_MAP_MV_BITS * 2));
        assert_eq!(c.map[0], 0, "map must be cleared on wrap");
    }

    #[test]
    fn minima_sort_is_stable() {
        let mut v = vec![
            Minima { height: 5, x: 0, y: 0, checked: false },
            Minima { height: 3, x: 1, y: 1, checked: false },
            Minima { height: 5, x: 2, y: 2, checked: false },
            Minima { height: 1, x: 3, y: 3, checked: false },
        ];
        v.sort_by(minima_cmp);
        assert_eq!(v[0].height, 1);
        assert_eq!(v[1].height, 3);
        assert_eq!(v[2].height, 5);
        assert_eq!(v[3].height, 5);
        // stable: the two height-5 entries keep their input order
        assert_eq!(v[2].x, 0);
        assert_eq!(v[3].x, 2);
    }

    #[test]
    fn compact_block_rows() {
        let src: Vec<u8> = (0..64u8).collect();
        let mut dst = [0u8; 16];
        // 2 rows x 4 wide, stride 8, offset 4
        compact_block(&mut dst, &src, 4, 8, 4, 2);
        assert_eq!(&dst[0..4], &src[4..8]);
        assert_eq!(&dst[4..8], &src[12..16]);
        assert_eq!(&dst[8..16], &[0u8; 8]);
    }

    #[test]
    fn compact_block_oob_zero_fills() {
        let src = vec![1u8; 8];
        let mut dst = [0u8; 8];
        // offset past the end -> zero fill
        compact_block(&mut dst, &src, 100, 4, 4, 2);
        assert_eq!(dst, [0u8; 8]);
        // negative offset: row 0 (o=-4) zero-fills, row 1 (o=0) copies
        compact_block(&mut dst, &src, -4, 4, 4, 2);
        assert_eq!(dst, [0, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn ensure_temp_and_maps() {
        let mut c = MotionEstContext::default();
        c.stride = 192;
        c.uvstride = 96;
        ensure_temp(&mut c);
        assert!(c.temp.len() >= 32 * 192 + 32 * 96 + 512);
        ensure_maps(&mut c);
        assert_eq!(c.map.len(), ME_MAP_SIZE);
        assert_eq!(c.score_map.len(), ME_MAP_SIZE);
        // idempotent
        let tl = c.temp.len();
        ensure_temp(&mut c);
        assert_eq!(c.temp.len(), tl);
    }

    #[test]
    fn dia_state_pen_bias() {
        // pen(idx) == mv_penalty[MAX_DMV + idx]
        let mut c = MotionEstContext::default();
        c.current_mv_penalty = (0..(2 * MAX_DMV + 1) as i32).collect();
        let ds = DiaState::new(&mut c);
        assert_eq!(ds.pen(0), MAX_DMV);
        assert_eq!(ds.pen(5), MAX_DMV + 5);
        assert_eq!(ds.pen(-5), MAX_DMV - 5);
        assert_eq!(ds.shift, 1);
    }

    #[test]
    fn constants_match_c() {
        assert_eq!(ME_MAP_SIZE, 64);
        assert_eq!(ME_MAP_SHIFT, 3);
        assert_eq!(ME_MAP_MV_BITS, 11);
        assert_eq!(MAX_MV, 4096);
        assert_eq!(MAX_DMV, 8192);
        assert_eq!(FLAG_QPEL, 1);
        assert_eq!(FLAG_CHROMA, 2);
        assert_eq!(FLAG_DIRECT, 4);
        assert_eq!(AV_PICTURE_TYPE_B, 3);
        assert_eq!(MV_TYPE_8X8, 1);
        assert_eq!(FF_MPV_FLAG_MV0, 0x20);
        assert_eq!(P_LEFT, 1);
        assert_eq!(P_TOP, 2);
        assert_eq!(P_TOPRIGHT, 3);
        assert_eq!(P_MEDIAN, 4);
        assert_eq!(P_MV1, 9);
    }
}
