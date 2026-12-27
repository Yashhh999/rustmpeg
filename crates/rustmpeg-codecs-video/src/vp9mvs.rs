//! VP9 motion vector prediction — clean-room 1:1 Rust port of
//! `libavcodec/vp9mvs.c` (FFmpeg release/9.1).
//!
//! Ported items:
//!   * `clamp_mv`            (static av_always_inline)
//!   * `find_ref_mvs`        (static)
//!   * `read_mv_component`   (static av_always_inline)
//!   * `ff_vp9_fill_mv`      (public entry point, declared in vp9dec.h)
//!   * `mv_ref_blk_off[N_BS_SIZES][8][2]` (file-static table)
//!   * `ff_vp9_mv_joint_tree` / `ff_vp9_mv_class_tree` / `ff_vp9_mv_fp_tree`
//!     (libavcodec/vp9data.c; also present in `vp9_tables.rs`)
//!
//! # Adaptations (documented deviations from the C)
//!
//! * The C functions fetch the decoder context through `td->s`.  The Rust
//!   [`TileData`] has no back-pointer, so the context is passed explicitly
//!   as the first argument (`s: &DecCtx` / `s: &mut DecCtx`).
//! * The boolean decoder is abstracted behind the [`VpxRac`] trait
//!   (`vpx_rac_get_prob` + `vp89_rac_get_tree`).  The concrete
//!   `VpxRangeCoder` lives in [`crate::vp9`] and is module-private there;
//!   a later wave can `impl VpxRac` for it directly.  `VpxRac::get_tree`
//!   has a default body that is a literal translation of
//!   `vp89_rac_get_tree` (vp89_rac.h).
//! * Single-threaded: `ff_progress_frame_await(&frames[REF_FRAME_MVPAIR].tf,
//!   row >> 3)` is a no-op (the frame is always complete when it is read).
//! * `av_assert2` is compiled out exactly like in a release FFmpeg build
//!   (the oracle harness uses `-O2` without assertions); the invariants it
//!   guards (`idx == 1`, `mem != INVALID_MV` in the sub-8x8 path) are
//!   caller guarantees, not checks the port performs.
//! * Where C truncates into `int16_t` (the `mv[0].y += read_mv_component()`
//!   compound assignments and the SWAR negation `-mv.x`), the port uses
//!   `wrapping_*` so debug builds match the C two's-complement wrap instead
//!   of panicking.
//! * `abs(mv.x) < 64` is evaluated in `i32` (`abs(i16::MIN)` would overflow
//!   `i16::abs`); the C promotes to `int` first, so this is bit-identical.
//!
//! # Preconditions (caller responsibilities, as in C)
//!
//! * `ref_` is a valid reference index (`0..=2`); it indexes
//!   [`Header::signbias`].  `z` and `idx` are `0`/`1`.
//! * `s.cur_mv` and (when `s.h.use_last_frame_mvs`) `s.prev_mv` are sized
//!   `sb_cols * 8 * sb_rows * 8` entries; `s.above_mv_ctx` has `cols * 2`
//!   entries; `td.left_mv_ctx` has 16.  Out-of-bounds indexing panics
//!   where C would invoke UB.
//! * `td.b` is the block currently being decoded (C `td->b`).
//!
//! # Limits
//!
//! This module is only the MV-prediction logic.  It does not decode
//! symbols itself; the caller drives the range coder through [`VpxRac`].
//! No SIMD is involved (the C file is pure scalar).

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::many_single_char_names)]

use crate::vp9::{DecCtx, Mv, TileData, NEARMV, NEWMV, ZEROMV};

// ============================================================================
// Constants (vp9dec.h / vp9shared.h / vp9.h)
// ============================================================================

/// `enum MVJoint` (vp9dec.h).  Only `MV_JOINT_V` is referenced by name in
/// vp9mvs.c (`j >= MV_JOINT_V`); the others are the tree leaf values.
const MV_JOINT_V: i32 = 2;

/// `INVALID_MV` (vp9mvs.c): the packed `{ x = y = -32768 }` sentinel.
const INVALID_MV: u32 = 0x8000_8000;

/// `mv_ref_blk_off[N_BS_SIZES][8][2]` (vp9mvs.c).
#[rustfmt::skip]
pub static MV_REF_BLK_OFF: [[[i8; 2]; 8]; 13] = [
    [[  3, -1 ], [ -1,  3 ], [  4, -1 ], [ -1,  4 ],
     [ -1, -1 ], [  0, -1 ], [ -1,  0 ], [  6, -1 ]],
    [[  0, -1 ], [ -1,  0 ], [  4, -1 ], [ -1,  2 ],
     [ -1, -1 ], [  0, -3 ], [ -3,  0 ], [  2, -1 ]],
    [[ -1,  0 ], [  0, -1 ], [ -1,  4 ], [  2, -1 ],
     [ -1, -1 ], [ -3,  0 ], [  0, -3 ], [ -1,  2 ]],
    [[  1, -1 ], [ -1,  1 ], [  2, -1 ], [ -1,  2 ],
     [ -1, -1 ], [  0, -3 ], [ -3,  0 ], [ -3, -3 ]],
    [[  0, -1 ], [ -1,  0 ], [  2, -1 ], [ -1, -1 ],
     [ -1,  1 ], [  0, -3 ], [ -3,  0 ], [ -3, -3 ]],
    [[ -1,  0 ], [  0, -1 ], [ -1,  2 ], [ -1, -1 ],
     [  1, -1 ], [ -3,  0 ], [  0, -3 ], [ -3, -3 ]],
    [[  0, -1 ], [ -1,  0 ], [  1, -1 ], [ -1,  1 ],
     [ -1, -1 ], [  0, -3 ], [ -3,  0 ], [ -3, -3 ]],
    [[  0, -1 ], [ -1,  0 ], [  1, -1 ], [ -1, -1 ],
     [  0, -2 ], [ -2,  0 ], [ -2, -1 ], [ -1, -2 ]],
    [[ -1,  0 ], [  0, -1 ], [ -1,  1 ], [ -1, -1 ],
     [ -2,  0 ], [  0, -2 ], [ -1, -2 ], [ -2, -1 ]],
    [[  0, -1 ], [ -1,  0 ], [ -1, -1 ], [  0, -2 ],
     [ -2,  0 ], [ -1, -2 ], [ -2, -1 ], [ -2, -2 ]],
    [[  0, -1 ], [ -1,  0 ], [ -1, -1 ], [  0, -2 ],
     [ -2,  0 ], [ -1, -2 ], [ -2, -1 ], [ -2, -2 ]],
    [[  0, -1 ], [ -1,  0 ], [ -1, -1 ], [  0, -2 ],
     [ -2,  0 ], [ -1, -2 ], [ -2, -1 ], [ -2, -2 ]],
    [[  0, -1 ], [ -1,  0 ], [ -1, -1 ], [  0, -2 ],
     [ -2,  0 ], [ -1, -2 ], [ -2, -1 ], [ -2, -2 ]],
];

/// `ff_vp9_mv_joint_tree` (vp9data.c).
pub static MV_JOINT_TREE: [[i8; 2]; 3] = [[0, 1], [-1, 2], [-2, -3]];

/// `ff_vp9_mv_class_tree` (vp9data.c).
#[rustfmt::skip]
pub static MV_CLASS_TREE: [[i8; 2]; 10] = [
    [  0,  1 ],
    [ -1,  2 ],
    [  3,  4 ],
    [ -2, -3 ],
    [  5,  6 ],
    [ -4, -5 ],
    [ -6,  7 ],
    [  8,  9 ],
    [ -7, -8 ],
    [ -9, -10 ],
];

/// `ff_vp9_mv_fp_tree` (vp9data.c).
pub static MV_FP_TREE: [[i8; 2]; 3] = [[0, 1], [-1, 2], [-2, -3]];

// ============================================================================
// Boolean decoder abstraction (vpx_rac.h / vp89_rac.h)
// ============================================================================

/// The two VPX boolean-decoder operations vp9mvs.c needs.
///
/// This mirrors the free functions `vpx_rac_get_prob` (vpx_rac.h) and
/// `vp89_rac_get_tree` (vp89_rac.h).  The concrete `VpxRangeCoder` in
/// [`crate::vp9`] is module-private; implement this trait for it (or for a
/// test decoder) to drive the MV syntax reader.
pub trait VpxRac {
    /// `vpx_rac_get_prob(c, prob)` — returns 0 or 1.
    fn get_prob(&mut self, prob: u8) -> i32;

    /// `vp89_rac_get_tree(c, tree, probs)` — walks the binary tree and
    /// returns the (non-negative) leaf index.
    fn get_tree(&mut self, tree: &[[i8; 2]], probs: &[u8]) -> i32 {
        let mut i = 0i32;
        loop {
            i = i32::from(tree[i as usize][self.get_prob(probs[i as usize]) as usize]);
            if i <= 0 {
                return -i;
            }
        }
    }
}

// ============================================================================
// Helpers
// ============================================================================

/// `AV_RN32A` on a little-endian machine: pack `{ x, y }` into a `u32`
/// with `x` in the low 16 bits.
#[inline]
fn mv_to_u32(mv: Mv) -> u32 {
    u32::from(mv.x as u16) | (u32::from(mv.y as u16) << 16)
}

/// `av_clip` specialised to `i16` (never panics, unlike `i16::clamp`, when
/// `amin > amax` — matching the C macro's branch structure).
#[inline]
fn av_clip_i16(a: i16, amin: i16, amax: i16) -> i16 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `clamp_mv` (vp9mvs.c).
#[inline]
fn clamp_mv(td: &TileData, mv: Mv) -> Mv {
    Mv {
        x: av_clip_i16(mv.x, td.min_mv.x, td.max_mv.x),
        y: av_clip_i16(mv.y, td.min_mv.y, td.max_mv.y),
    }
}

/// `RETURN_DIRECT_MV(mv)` macro: returns `Some(mv)` when the caller must
/// store it and return, `None` to continue searching.  Updates `mem`.
/// Note: unlike `RETURN_MV`, this stores the *unclamped* MV.
#[inline]
fn ret_direct_mv(mv: Mv, idx: usize, mem: &mut u32) -> Option<Mv> {
    let m = mv_to_u32(mv);
    if idx == 0 {
        Some(mv)
    } else if *mem == INVALID_MV {
        *mem = m;
        None
    } else if m != *mem {
        Some(mv)
    } else {
        None
    }
}

/// `RETURN_MV(mv)` macro: returns `Some(result)` when the caller must store
/// it and return, `None` to continue searching.  Updates `mem` / `mem_sub8x8`.
#[inline]
fn ret_mv(
    mv: Mv,
    sb: i32,
    idx: usize,
    mem: &mut u32,
    mem_sub8x8: &mut u32,
    td: &TileData,
) -> Option<Mv> {
    if sb > 0 {
        // av_assert2(idx == 1); av_assert2(mem != INVALID_MV);  (release: no-op)
        if *mem_sub8x8 == INVALID_MV {
            let tmp = clamp_mv(td, mv);
            let m = mv_to_u32(tmp);
            if m != *mem {
                return Some(tmp);
            }
            *mem_sub8x8 = mv_to_u32(mv);
        } else if *mem_sub8x8 != mv_to_u32(mv) {
            let tmp = clamp_mv(td, mv);
            let m = mv_to_u32(tmp);
            return Some(if m != *mem {
                tmp
            } else {
                // BUG I'm pretty sure this isn't the intention
                Mv::default()
            });
        }
        None
    } else {
        let m = mv_to_u32(mv);
        if idx == 0 {
            Some(clamp_mv(td, mv))
        } else if *mem == INVALID_MV {
            *mem = m;
            None
        } else if m != *mem {
            Some(clamp_mv(td, mv))
        } else {
            None
        }
    }
}

/// `RETURN_SCALE_MV(mv, scale)` macro: SWAR-negates both components when
/// `scale` is set, then forwards to [`ret_mv`].
#[inline]
fn ret_scale_mv(
    mv: Mv,
    scale: bool,
    sb: i32,
    idx: usize,
    mem: &mut u32,
    mem_sub8x8: &mut u32,
    td: &TileData,
) -> Option<Mv> {
    let mv = if scale {
        // VP9mv mv_temp = { -mv.x, -mv.y };  (int16_t truncation = wrapping)
        Mv {
            x: mv.x.wrapping_neg(),
            y: mv.y.wrapping_neg(),
        }
    } else {
        mv
    };
    ret_mv(mv, sb, idx, mem, mem_sub8x8, td)
}

// ============================================================================
// find_ref_mvs (vp9mvs.c)
// ============================================================================

/// `find_ref_mvs` (vp9mvs.c): predict the MV for reference `ref_` of the
/// current block, writing the result to `pmv`.
///
/// `sb` is the sub-block index (`0..=3`) for sub-8x8 blocks, or `-1` for a
/// whole-block prediction (the C caller passes `mode == NEWMV ? -1 : sb`).
/// `idx` is `1` for NEARMV and `0` otherwise.  `z` selects the reference
/// slot (`0`/`1`).
///
/// # Panics
/// Panics if the context caches are not sized as documented on the module
/// (the C would read out of bounds).
pub fn find_ref_mvs(
    s: &DecCtx,
    td: &TileData,
    pmv: &mut Mv,
    ref_: usize,
    z: usize,
    idx: usize,
    sb: i32,
) {
    let b = &td.b;
    let p = &MV_REF_BLK_OFF[b.bs];
    let row = td.row;
    let col = td.col;
    let row7 = td.row7;
    let mut mem = INVALID_MV;
    let mut mem_sub8x8 = INVALID_MV;

    if sb >= 0 {
        let sb_u = sb as usize;
        if sb == 2 || sb == 1 {
            if let Some(v) = ret_direct_mv(b.mv[0][z], idx, &mut mem) {
                *pmv = v;
                return;
            }
        } else if sb == 3 {
            for k in [2usize, 1, 0] {
                if let Some(v) = ret_direct_mv(b.mv[k][z], idx, &mut mem) {
                    *pmv = v;
                    return;
                }
            }
        }

        if row > 0 {
            let mv = &s.cur_mv[(row - 1) * s.sb_cols * 8 + col];
            if mv.ref_[0] >= 0 && mv.ref_[0] as usize == ref_ {
                if let Some(v) = ret_mv(
                    s.above_mv_ctx[2 * col + (sb_u & 1)][0],
                    sb,
                    idx,
                    &mut mem,
                    &mut mem_sub8x8,
                    td,
                ) {
                    *pmv = v;
                    return;
                }
            } else if mv.ref_[1] >= 0 && mv.ref_[1] as usize == ref_ {
                if let Some(v) = ret_mv(
                    s.above_mv_ctx[2 * col + (sb_u & 1)][1],
                    sb,
                    idx,
                    &mut mem,
                    &mut mem_sub8x8,
                    td,
                ) {
                    *pmv = v;
                    return;
                }
            }
        }
        if col > td.tile_col_start {
            let mv = &s.cur_mv[row * s.sb_cols * 8 + col - 1];
            if mv.ref_[0] >= 0 && mv.ref_[0] as usize == ref_ {
                if let Some(v) = ret_mv(
                    td.left_mv_ctx[2 * row7 + (sb_u >> 1)][0],
                    sb,
                    idx,
                    &mut mem,
                    &mut mem_sub8x8,
                    td,
                ) {
                    *pmv = v;
                    return;
                }
            } else if mv.ref_[1] >= 0 && mv.ref_[1] as usize == ref_ {
                if let Some(v) = ret_mv(
                    td.left_mv_ctx[2 * row7 + (sb_u >> 1)][1],
                    sb,
                    idx,
                    &mut mem,
                    &mut mem_sub8x8,
                    td,
                ) {
                    *pmv = v;
                    return;
                }
            }
        }
    }

    // previously coded MVs in this neighborhood, using same reference frame
    let starts = if sb >= 0 { 2 } else { 0 };
    for k in starts..8 {
        let c = i32::from(p[k][0]) + col as i32;
        let r = i32::from(p[k][1]) + row as i32;
        if c >= td.tile_col_start as i32 && c < s.cols as i32 && r >= 0 && r < s.rows as i32 {
            let mv = &s.cur_mv[r as usize * s.sb_cols * 8 + c as usize];
            if mv.ref_[0] >= 0 && mv.ref_[0] as usize == ref_ {
                if let Some(v) = ret_mv(
                    mv.mv[0], sb, idx, &mut mem, &mut mem_sub8x8, td,
                ) {
                    *pmv = v;
                    return;
                }
            } else if mv.ref_[1] >= 0 && mv.ref_[1] as usize == ref_ {
                if let Some(v) = ret_mv(
                    mv.mv[1], sb, idx, &mut mem, &mut mem_sub8x8, td,
                ) {
                    *pmv = v;
                    return;
                }
            }
        }
    }

    // MV at this position in previous frame, using same reference frame
    if s.h.use_last_frame_mvs {
        let mv = &s.prev_mv[row * s.sb_cols * 8 + col];
        // ff_progress_frame_await(&frames[REF_FRAME_MVPAIR].tf, row >> 3)
        // is a no-op in the single-threaded port.
        if mv.ref_[0] >= 0 && mv.ref_[0] as usize == ref_ {
            if let Some(v) = ret_mv(
                mv.mv[0], sb, idx, &mut mem, &mut mem_sub8x8, td,
            ) {
                *pmv = v;
                return;
            }
        } else if mv.ref_[1] >= 0 && mv.ref_[1] as usize == ref_ {
            if let Some(v) = ret_mv(
                mv.mv[1], sb, idx, &mut mem, &mut mem_sub8x8, td,
            ) {
                *pmv = v;
                return;
            }
        }
    }

    // previously coded MVs in this neighborhood, using different reference frame
    for k in 0..8 {
        let c = i32::from(p[k][0]) + col as i32;
        let r = i32::from(p[k][1]) + row as i32;
        if c >= td.tile_col_start as i32 && c < s.cols as i32 && r >= 0 && r < s.rows as i32 {
            let mv = &s.cur_mv[r as usize * s.sb_cols * 8 + c as usize];
            if mv.ref_[0] >= 0 && mv.ref_[0] as usize != ref_ {
                let scale = s.h.signbias[mv.ref_[0] as usize] != s.h.signbias[ref_];
                if let Some(v) = ret_scale_mv(
                    mv.mv[0], scale, sb, idx, &mut mem, &mut mem_sub8x8, td,
                ) {
                    *pmv = v;
                    return;
                }
            }
            if mv.ref_[1] >= 0
                && mv.ref_[1] as usize != ref_
                // BUG - libvpx has this condition regardless of whether
                // we used the first ref MV and pre-scaling
                && mv.mv[0] != mv.mv[1]
            {
                let scale = s.h.signbias[mv.ref_[1] as usize] != s.h.signbias[ref_];
                if let Some(v) = ret_scale_mv(
                    mv.mv[1], scale, sb, idx, &mut mem, &mut mem_sub8x8, td,
                ) {
                    *pmv = v;
                    return;
                }
            }
        }
    }

    // MV at this position in previous frame, using different reference frame
    if s.h.use_last_frame_mvs {
        let mv = &s.prev_mv[row * s.sb_cols * 8 + col];
        // no need to await_progress, because we already did that above
        if mv.ref_[0] >= 0 && mv.ref_[0] as usize != ref_ {
            let scale = s.h.signbias[mv.ref_[0] as usize] != s.h.signbias[ref_];
            if let Some(v) = ret_scale_mv(
                mv.mv[0], scale, sb, idx, &mut mem, &mut mem_sub8x8, td,
            ) {
                *pmv = v;
                return;
            }
        }
        if mv.ref_[1] >= 0
            && mv.ref_[1] as usize != ref_
            // BUG - libvpx has this condition regardless of whether
            // we used the first ref MV and pre-scaling
            && mv.mv[0] != mv.mv[1]
        {
            let scale = s.h.signbias[mv.ref_[1] as usize] != s.h.signbias[ref_];
            if let Some(v) = ret_scale_mv(
                mv.mv[1], scale, sb, idx, &mut mem, &mut mem_sub8x8, td,
            ) {
                *pmv = v;
                return;
            }
        }
    }

    *pmv = clamp_mv(td, Mv::default());
}

// ============================================================================
// read_mv_component (vp9mvs.c)
// ============================================================================

/// `read_mv_component` (vp9mvs.c): read one MV component (x or y) from the
/// boolean decoder and return the signed delta.  `idx` is `0` (y) or `1`
/// (x); `hp` is the high-precision flag.
///
/// The symbol counts in `td.counts.mv_comp[idx]` are updated exactly like
/// the C, including the two documented libvpx bugs (the `hp[1]` /
/// `class0_hp[1]` counts are bumped even when the bit was not coded).
///
/// # Panics
/// Panics if `idx > 1`.
pub fn read_mv_component<C: VpxRac>(
    s: &mut DecCtx,
    c: &mut C,
    td: &mut TileData,
    idx: usize,
    hp: bool,
) -> i32 {
    let sign = c.get_prob(s.prob.p.mv_comp[idx].sign);
    let class = c.get_tree(&MV_CLASS_TREE, &s.prob.p.mv_comp[idx].classes);

    td.counts.mv_comp[idx].sign[sign as usize] += 1;
    td.counts.mv_comp[idx].classes[class as usize] += 1;
    let n: i32;
    if class != 0 {
        let mut m = 0i32;
        for k in 0..class as usize {
            let bit = c.get_prob(s.prob.p.mv_comp[idx].bits[k]);
            m |= bit << k;
            td.counts.mv_comp[idx].bits[k][bit as usize] += 1;
        }
        let mut v = m << 3;
        let bit = c.get_tree(&MV_FP_TREE, &s.prob.p.mv_comp[idx].fp);
        v |= bit << 1;
        td.counts.mv_comp[idx].fp[bit as usize] += 1;
        if hp {
            let bit = c.get_prob(s.prob.p.mv_comp[idx].hp);
            td.counts.mv_comp[idx].hp[bit as usize] += 1;
            v |= bit;
        } else {
            v |= 1;
            // bug in libvpx - we count for bw entropy purposes even if the
            // bit wasn't coded
            td.counts.mv_comp[idx].hp[1] += 1;
        }
        v += 8 << class;
        n = v;
    } else {
        let c0 = c.get_prob(s.prob.p.mv_comp[idx].class0);
        td.counts.mv_comp[idx].class0[c0 as usize] += 1;
        let bit = c.get_tree(
            &MV_FP_TREE,
            &s.prob.p.mv_comp[idx].class0_fp[c0 as usize],
        );
        td.counts.mv_comp[idx].class0_fp[c0 as usize][bit as usize] += 1;
        let mut v = (c0 << 3) | (bit << 1);
        if hp {
            let bit = c.get_prob(s.prob.p.mv_comp[idx].class0_hp);
            td.counts.mv_comp[idx].class0_hp[bit as usize] += 1;
            v |= bit;
        } else {
            v |= 1;
            // bug in libvpx - we count for bw entropy purposes even if the
            // bit wasn't coded
            td.counts.mv_comp[idx].class0_hp[1] += 1;
        }
        n = v;
    }

    if sign != 0 { -(n + 1) } else { n + 1 }
}

// ============================================================================
// ff_vp9_fill_mv (vp9mvs.c)
// ============================================================================

/// `ff_vp9_fill_mv` (vp9mvs.c): fill `mv[0]` (and `mv[1]` for compound
/// prediction) for the current block.
///
/// `mode` is one of the `InterPredMode` constants (`NEARESTMV`,
/// [`NEARMV`], [`ZEROMV`], [`NEWMV`]); `sb` is the sub-block index for
/// sub-8x8 blocks or `-1` for a whole block.
///
/// The C caller passes `b->mv[sub]` as `mv`, so the output aliases the
/// block's MV slot.  No aliasing between the output and the inputs read by
/// `find_ref_mvs` actually occurs (the z=0 write never overlaps the z=1
/// reads and vice versa), so a separate `&mut [Mv; 2]` is equivalent; the
/// caller is responsible for copying the result back into `td.b.mv[sub]`.
///
/// For `mode != ZEROMV` without compound prediction, `mv[1]` is left
/// untouched (the C caller then copies `mv[0]` over it), exactly like the C.
///
/// # Panics
/// Panics if the context caches are not sized as documented on the module.
pub fn ff_vp9_fill_mv<C: VpxRac>(
    s: &mut DecCtx,
    c: &mut C,
    td: &mut TileData,
    mv: &mut [Mv; 2],
    mode: u8,
    sb: i32,
) {
    let comp = td.b.comp != 0;
    if mode == ZEROMV {
        mv[0] = Mv::default();
        mv[1] = Mv::default();
    } else {
        // FIXME cache this value and reuse for other subblocks
        let refs = [td.b.ref_[0] as usize, td.b.ref_[1] as usize];
        let idx_arg = usize::from(mode == NEARMV);
        // vp9mvs.c: find_ref_mvs(..., mode == NEWMV ? -1 : sb)
        let sb_arg = if mode == NEWMV { -1 } else { sb };

        find_ref_mvs(s, td, &mut mv[0], refs[0], 0, idx_arg, sb_arg);
        // FIXME maybe move this code into find_ref_mvs()
        let mut hp = false;
        if mode == NEWMV || sb == -1 {
            hp = s.h.highprecisionmvs
                && (mv[0].x as i32).abs() < 64
                && (mv[0].y as i32).abs() < 64;
            if !hp {
                if (mv[0].y & 1) != 0 {
                    if mv[0].y < 0 {
                        mv[0].y = mv[0].y.wrapping_add(1);
                    } else {
                        mv[0].y = mv[0].y.wrapping_sub(1);
                    }
                }
                if (mv[0].x & 1) != 0 {
                    if mv[0].x < 0 {
                        mv[0].x = mv[0].x.wrapping_add(1);
                    } else {
                        mv[0].x = mv[0].x.wrapping_sub(1);
                    }
                }
            }
        }
        if mode == NEWMV {
            let j = c.get_tree(&MV_JOINT_TREE, &s.prob.p.mv_joint);
            td.counts.mv_joint[j as usize] += 1;
            if j >= MV_JOINT_V {
                let d = read_mv_component(s, c, td, 0, hp);
                mv[0].y = mv[0].y.wrapping_add(d as i16);
            }
            if (j & 1) != 0 {
                let d = read_mv_component(s, c, td, 1, hp);
                mv[0].x = mv[0].x.wrapping_add(d as i16);
            }
        }

        if comp {
            // FIXME cache this value and reuse for other subblocks
            find_ref_mvs(s, td, &mut mv[1], refs[1], 1, idx_arg, sb_arg);
            if mode == NEWMV || sb == -1 {
                hp = s.h.highprecisionmvs
                    && (mv[1].x as i32).abs() < 64
                    && (mv[1].y as i32).abs() < 64;
                if !hp {
                    if (mv[1].y & 1) != 0 {
                        if mv[1].y < 0 {
                            mv[1].y = mv[1].y.wrapping_add(1);
                        } else {
                            mv[1].y = mv[1].y.wrapping_sub(1);
                        }
                    }
                    if (mv[1].x & 1) != 0 {
                        if mv[1].x < 0 {
                            mv[1].x = mv[1].x.wrapping_add(1);
                        } else {
                            mv[1].x = mv[1].x.wrapping_sub(1);
                        }
                    }
                }
            }
            if mode == NEWMV {
                let j = c.get_tree(&MV_JOINT_TREE, &s.prob.p.mv_joint);
                td.counts.mv_joint[j as usize] += 1;
                if j >= MV_JOINT_V {
                    let d = read_mv_component(s, c, td, 0, hp);
                    mv[1].y = mv[1].y.wrapping_add(d as i16);
                }
                if (j & 1) != 0 {
                    let d = read_mv_component(s, c, td, 1, hp);
                    mv[1].x = mv[1].x.wrapping_add(d as i16);
                }
            }
        }
    }
}

// ============================================================================
// Unit tests (table / smoke checks; the full differential oracle lives in
// tests/oracle_video_vp9mvs.rs)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vp9::{Header, Prob, ProbCtx};

    /// Build a minimal `DecCtx` with the fields the MV code touches.
    fn ctx() -> DecCtx {
        DecCtx {
            profile: 0,
            bpp: 8,
            bpp_index: 0,
            bytesperpixel: 1,
            ss_h: 1,
            ss_v: 1,
            width: 64,
            height: 64,
            sb_cols: 1,
            sb_rows: 1,
            cols: 8,
            rows: 8,
            last_bpp: 0,
            h: Header::default(),
            prob_ctx: [ProbCtx::default(); 4],
            prob: Prob::default(),
            filter_lut: crate::vp9::FilterLut::default(),
            frame: None,
            above_partition_ctx: Vec::new(),
            above_mode_ctx: Vec::new(),
            above_y_nnz_ctx: Vec::new(),
            above_uv_nnz_ctx: [Vec::new(), Vec::new()],
            above_skip_ctx: Vec::new(),
            above_txfm_ctx: Vec::new(),
            above_segpred_ctx: Vec::new(),
            above_intra_ctx: Vec::new(),
            above_comp_ctx: Vec::new(),
            above_ref_ctx: Vec::new(),
            above_filter_ctx: Vec::new(),
            above_mv_ctx: vec![[Mv::default(); 2]; 16],
            intra_pred_data: Vec::new(),
            lflvl: Vec::new(),
            refs: [None, None, None, None, None, None, None, None],
            prev_frame: None,
            prev_mv: Vec::new(),
            cur_mv: vec![crate::vp9::MvrefPair::default(); 64],
            segmap_ref: None,
            segmap: Vec::new(),
            mvscale: [[0; 2]; 3],
            mvstep: [[0; 2]; 3],
            refidx_sizes: [[0; 2]; 3],
            frame_no: 0,
            last_keyframe: false,
        }
    }

    #[test]
    fn tables_match_upstream() {
        // Spot-check mv_ref_blk_off against libavcodec/vp9mvs.c.
        assert_eq!(MV_REF_BLK_OFF[0][0], [3, -1]);
        assert_eq!(MV_REF_BLK_OFF[0][7], [6, -1]);
        assert_eq!(MV_REF_BLK_OFF[3][3], [-1, 2]);
        assert_eq!(MV_REF_BLK_OFF[9][4], [-2, 0]);
        assert_eq!(MV_REF_BLK_OFF[12][7], [-2, -2]);
        assert_eq!(MV_REF_BLK_OFF.len(), 13);
        // vp9data.c trees.
        assert_eq!(MV_JOINT_TREE, [[0, 1], [-1, 2], [-2, -3]]);
        assert_eq!(MV_FP_TREE, [[0, 1], [-1, 2], [-2, -3]]);
        assert_eq!(
            MV_CLASS_TREE,
            [
                [0, 1],
                [-1, 2],
                [3, 4],
                [-2, -3],
                [5, 6],
                [-4, -5],
                [-6, 7],
                [8, 9],
                [-7, -8],
                [-9, -10]
            ]
        );
    }

    #[test]
    fn find_ref_mvs_no_neighbor_clamps_zero() {
        let s = ctx();
        let mut td = TileData::default();
        td.row = 0;
        td.col = 0;
        td.row7 = 0;
        td.tile_col_start = 0;
        td.min_mv = Mv { x: -128, y: -128 };
        td.max_mv = Mv { x: 128, y: 128 };
        td.b.bs = crate::vp9::BS_64x64;
        let mut pmv = Mv { x: 1, y: 1 };
        find_ref_mvs(&s, &td, &mut pmv, 0, 0, 0, -1);
        assert_eq!((pmv.x, pmv.y), (0, 0));
    }

    #[test]
    fn find_ref_mvs_neighbor_clamped() {
        let mut s = ctx();
        let mut td = TileData::default();
        td.row = 1;
        td.col = 1;
        td.row7 = 1;
        td.tile_col_start = 0;
        td.min_mv = Mv { x: -128, y: -128 };
        td.max_mv = Mv { x: 128, y: 128 };
        td.b.bs = crate::vp9::BS_64x64;
        // Only cur_mv[1] (reached via p[5] = {0,-1}) references frame 0.
        for pair in &mut s.cur_mv {
            pair.ref_ = [-1, -1];
        }
        s.cur_mv[1].ref_ = [0, -1];
        s.cur_mv[1].mv[0] = Mv { x: 200, y: -200 };
        let mut pmv = Mv::default();
        find_ref_mvs(&s, &td, &mut pmv, 0, 0, 0, -1);
        assert_eq!((pmv.x, pmv.y), (128, -128));
    }

    /// Minimal independent boolean decoder used by the KAT below.  It is a
    /// direct port of vpx_rac.h (scalar path) so the KAT does not depend on
    /// the crate-private VpxRangeCoder.
    struct Rac {
        high: i32,
        bits: i32,
        buffer: usize,
        end: usize,
        code_word: u32,
        data: Vec<u8>,
    }

    impl Rac {
        fn new(data: &[u8]) -> Self {
            let mut word = 0u32;
            for i in 0..3 {
                word = (word << 8) | u32::from(data.get(i).copied().unwrap_or(0));
            }
            Self {
                high: 255,
                bits: -16,
                buffer: 3,
                end: data.len(),
                code_word: word,
                data: data.to_vec(),
            }
        }
        fn renorm(&mut self) -> u32 {
            // ff_vpx_norm_shift[high] = 8 - bit_length(high), valid for every
            // high including 0 (the table holds 8 there).
            let shift = 8 - (32 - (self.high as u32).leading_zeros() as i32);
            let mut bits = self.bits;
            let mut code_word = self.code_word;
            self.high <<= shift;
            code_word <<= shift;
            bits += shift;
            if bits >= 0 && self.buffer < self.end {
                let hi = u32::from(self.data[self.buffer]);
                let lo = u32::from(self.data.get(self.buffer + 1).copied().unwrap_or(0));
                code_word |= ((hi << 8) | lo).wrapping_shl(bits as u32);
                bits -= 16;
                self.buffer += 2;
            }
            self.bits = bits;
            self.code_word = code_word;
            code_word
        }
    }

    impl VpxRac for Rac {
        fn get_prob(&mut self, prob: u8) -> i32 {
            let code_word = self.renorm();
            let low = 1 + (((self.high - 1) * i32::from(prob)) >> 8);
            let low_shift = (low as u32) << 16;
            let bit = i32::from(code_word >= low_shift);
            if bit != 0 {
                self.high -= low;
                self.code_word = code_word - low_shift;
            } else {
                self.high = low;
                self.code_word = code_word;
            }
            bit
        }
    }

    #[test]
    fn read_mv_component_class0_kat() {
        // Hand-driven: force every decision to 0 by using prob=255 and a
        // zero code word (bit=0 path).  class0 -> n = 1 (sign 0).
        let mut s = ctx();
        let mut td = TileData::default();
        for i in 0..2 {
            s.prob.p.mv_comp[i].sign = 255;
            s.prob.p.mv_comp[i].class0 = 255;
            for j in 0..3 {
                s.prob.p.mv_comp[i].class0_fp[0][j] = 255;
            }
        }
        let data = [0u8; 16];
        let mut rac = Rac::new(&data);
        let n = read_mv_component(&mut s, &mut rac, &mut td, 0, false);
        // sign=0, class0 bit=0 -> c0=0, fp tree with all-255 probs and
        // code_word 0 -> bit 0.  Internal n = (0<<3)|(0<<1)|1 = 1 (the
        // implicit low bit when hp is off), and the C returns n + 1 = 2.
        assert_eq!(n, 2);
        assert_eq!(td.counts.mv_comp[0].sign, [1, 0]);
        assert_eq!(td.counts.mv_comp[0].class0, [1, 0]);
        assert_eq!(td.counts.mv_comp[0].class0_fp[0], [1, 0, 0, 0]);
        assert_eq!(td.counts.mv_comp[0].class0_hp, [0, 1]);
    }
}
