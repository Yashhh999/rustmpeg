//! H.264 / AVC / MPEG-4 part10 macroblock decoding - literal port of
//! `libavcodec/h264_mb.c` (FFmpeg release/9.1).
//!
//! # Scope
//!
//! This module ports the *non-template* part of `h264_mb.c`: the
//! `static av_always_inline` helpers and the public per-macroblock
//! reconstruction dispatcher.  The three `#include "h264_mb_template.c"`
//! instantiations (`SIMPLE=1,BITS=8`, `SIMPLE=1,BITS=16`, `SIMPLE=0`) and the
//! `h264_mc_template.c` they pull in are ported in
//! [`crate::h264_mb_template`]; `ff_h264_hl_decode_mb` below dispatches to those
//! instantiations exactly like the C dispatcher calls the template-generated
//! `hl_decode_mb_simple_8` / `_simple_16` / `_complex` / `_444_*`.
//!
//! Functions ported here (all of `h264_mb.c` outside the template includes):
//!
//! * [`get_lowest_part_list_y`], [`get_lowest_part_y`], [`await_references`] -
//!   the frame-threading reference-row dependency walk.
//! * [`mc_dir_part`], [`mc_part_std`], [`mc_part_weighted`], [`prefetch_motion`]
//!   - the motion-compensation orchestration (one reference list direction, the
//!   put/avg and weighted/unweighted partition drivers, and the cache prefetch).
//! * [`xchg_mb_border`] - the top-border save/exchange for the loop filter.
//! * [`dctcoef_get`], [`dctcoef_set`] - the 16/32-bit coefficient accessors.
//! * [`hl_decode_mb_predict_luma`], [`hl_decode_mb_idct_luma`] - the intra
//!   prediction + residual-add drivers for one plane.
//! * [`ff_h264_hl_decode_mb`] - the public dispatcher.
//!
//! # Mapping onto the local model
//!
//! The crate builds with `#![forbid(unsafe_code)]`, so this port reuses the
//! safe type model established by [`crate::h264_mb_template`] (the same C
//! subsystem): [`Context`], [`SliceContext`], [`Plane`], [`Coeffs`], [`Ref`],
//! the injected DSP function-pointer tables ([`H264Dsp`], [`H264Chroma`],
//! [`H264Pred`], [`H264Qpel`], [`VideoDsp`]) and the parameter-set / picture
//! subsets.  C raw-pointer arithmetic is expressed as signed byte offsets
//! (`isize`) relative to a plane's visible origin; every pixel/coefficient
//! access is a checked slice index.  The orchestration guarantees the offsets
//! stay in bounds exactly where C relies on frame padding.
//!
//! All integer math is two's-complement wrapping where C wraps (`wrapping_*`)
//! and saturating only where C saturates (`FFMAX`/`FFMIN` clamp, `av_clip*`).
//! The IDCT / dequant / prediction / qpel / chroma / weight / edge-emulation
//! kernels are *injected* function pointers, so this file only reproduces the
//! exact control flow, offsets and loop bounds of the C.
//!
//! # Documented limits
//!
//! * `av_assert2` / `av_assert0` are no-ops in release builds (`ASSERT_LEVEL <
//!   2`); the ports keep the conditions as debug comments only.
//! * `HAVE_THREADS == 0` in the reference build: `ff_h264_hl_decode_mb` never
//!   reaches [`await_references`] (the C guards the call with `#if HAVE_THREADS`
//!   in `h264_mb_template.c`), and the `ff_thread_await_progress` calls are
//!   no-ops.  [`await_references`] is still ported and exercised directly by the
//!   oracle tests.  Its progress-equality clause is modelled as always-equal
//!   (both `ThreadFrame.progress` fields zero-initialise), reducing the C guard
//!   to `(ref->reference & 3) != h->picture_structure`; see the function.
//! * `CONFIG_GRAY` is 1; the `AV_CODEC_FLAG_GRAY` paths are ported and
//!   selectable through [`Context::flags`].
//! * `CONFIG_SMALL` is 0 (it only forces the complex path in the dispatcher).
//! * C reads frame padding before `data[0]` (e.g. `src_y - linesize - 1` in
//!   [`xchg_mb_border`], the 6-tap qpel taps above a block).  The Rust `Plane`
//!   buffers carry a border so those signed offsets land in the allocation.
//!
//! # Traps
//!
//! * `hl_decode_mb_predict_luma` builds the `topright` pointer for
//!   `DIAG_DOWN_LEFT_PRED` / `VERT_LEFT_PRED` by *replicating* the sample at
//!   `ptr[3 - linesize]` (`* 0x01010101u`, or `* 0x0001000100010001ULL` in
//!   16-bit) when `topright_samples_available` is clear; otherwise it is
//!   `ptr + (4 << pixel_shift) - linesize`.  The pointer is passed to
//!   `pred4x4[dir]` even though only those two modes read it.
//! * `dctcoef_get` / `dctcoef_set` read/write 16-bit at `mb + index` for
//!   `pixel_shift == 0` but 32-bit at `((int32_t *)mb) + index` for
//!   `pixel_shift == 1` - the *same* `index` expression, two element sizes.
//! * `xchg_mb_border`'s `XCHG` macro swaps 8 bytes (`pixel_shift == 0`) or
//!   16 bytes (`pixel_shift == 1`) between the saved top border and the frame;
//!   the `xchg` flag distinguishes the current MB's own border (swap) from its
//!   neighbours (copy).  Note the asymmetric chroma offsets in the non-444
//!   branch (`src_cb + 1 + pixel_shift`, not `+ (1 << pixel_shift)`).
//! * `mc_dir_part`'s chroma vertical shift is `ysh = 3 - (chroma_idc == 2)`;
//!   for 4:2:0 field pictures the chroma `my` is biased by
//!   `2 * ((mb_y & 1) - (reference - 1))` and the emu flag is recomputed from
//!   the biased `my`.  The chroma fractional coordinates passed to
//!   `chroma_op` are `mx & 7` and `((unsigned)my << (chroma_idc == 2)) & 7`
//!   (an *unsigned* left shift).
//! * `mc_part_weighted`'s bi-pred scratch layout is
//!   `tmp_cb = bipred_scratchpad`, `tmp_cr = bipred_scratchpad + (8 << pixel_shift) + (chroma_idc == 3)`,
//!   `tmp_y = bipred_scratchpad + 16 * mb_uvlinesize`; the implicit-weight path
//!   uses `log2_denom = 5` and `weight1 = 64 - weight0`.
//! * `mc_part` (in `h264_mc_template.c`) selects weighted prediction when
//!   `use_weight == 2 && list0 && list1 && implicit_weight != 32` or
//!   `use_weight == 1`; the `!= 32` (not `> 32`) is the implicit-weight
//!   "no bias" sentinel.
//! * `prefetch_motion` reads `ref_list[list][refn].data` (the C `uint8_t **`)
//!   and prefetches 4 rows; the chroma prefetch uses `src[2] - src[1]` as the
//!   stride (a pointer difference, modelled as `2` here).

// Literal port of C pointer arithmetic and C identifier spelling, so the
// pedantic lints below are inherent here (same convention as h264_mb_template.rs).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

// Reuse the safe type model of the H.264 macroblock subsystem.  These are the
// crate's existing types for this exact C translation unit (see
// `h264_mb_template.rs`); only the orchestration functions below are new.
use crate::h264_mb_template::{
    mb_field, mb_mbaff, frame_mbaff, chroma444, field_picture,
    is_dir, is_intra16x16, is_intra4x4, is_sub_4x8, is_sub_8x4,
    is_sub_8x8, is_16x16, is_16x8, is_8x16, is_8x8dct,
    Context, SliceContext, Plane, Coeffs, Ref,
    WeightFunc, BiweightFunc, QpelMcFunc, ChromaMcFunc,
    SCAN8, LUMA_DC_BLOCK_INDEX,
    AV_CODEC_FLAG_GRAY, QP_MAX_NUM,
    DIAG_DOWN_LEFT_PRED, VERT_LEFT_PRED,
    VERT_PRED8x8, HOR_PRED8x8,
};

// ===========================================================================
// dctcoef_get / dctcoef_set (h264_mb.c)
// ===========================================================================

/// `dctcoef_get` (h264_mb.c): read one coefficient.  For `pixel_shift == 0`
/// this is a 16-bit load at `mb + index` (`AV_RN16A`); for `pixel_shift == 1`
/// a 32-bit load at `((int32_t *)mb) + index` (`AV_RN32A`, i.e. two `i16`
/// slots, little-endian).
#[inline]
pub fn dctcoef_get(mb: &Coeffs, pixel_shift: usize, index: i32) -> i32 {
    let i = index as usize;
    if pixel_shift != 0 {
        let lo = mb.data[2 * i] as u16 as u32;
        let hi = mb.data[2 * i + 1] as u16 as u32;
        (lo | (hi << 16)) as i32
    } else {
        mb.data[i] as i16 as i32
    }
}

/// `dctcoef_set` (h264_mb.c): write one coefficient (inverse of
/// [`dctcoef_get`]).
#[inline]
pub fn dctcoef_set(mb: &mut Coeffs, pixel_shift: usize, index: i32, value: i32) {
    let i = index as usize;
    if pixel_shift != 0 {
        let v = value as u32;
        mb.data[2 * i] = (v & 0xffff) as u16 as i16;
        mb.data[2 * i + 1] = (v >> 16) as u16 as i16;
    } else {
        mb.data[i] = value as i16;
    }
}

// ===========================================================================
// get_lowest_part_list_y / get_lowest_part_y / await_references (h264_mb.c)
// ===========================================================================

/// `get_lowest_part_list_y` (h264_mb.c).
pub fn get_lowest_part_list_y(
    sl: &SliceContext,
    n: usize,
    height: i32,
    y_offset: i32,
    list: usize,
) -> i32 {
    let raw_my = sl.mv_cache[list][SCAN8[n] as usize][1] as i32;
    let filter_height_down = if raw_my & 3 != 0 { 3 } else { 0 };
    let full_my = (raw_my >> 2) + y_offset;
    let bottom = full_my + filter_height_down + height;
    // av_assert2(height >= 0);
    0.max(bottom)
}

/// `get_lowest_part_y` (h264_mb.c).  Single-threaded reference build: the
/// `tf.progress` half of the C guard is always-equal (both fields
/// zero-initialise), so the update fires iff
/// `(ref->reference & 3) != h->picture_structure` (fields/field-pictures can
/// wait on each other; the current picture in the ref list is skipped).
pub fn get_lowest_part_y(
    h: &Context,
    sl: &SliceContext,
    refs: &mut [[i16; 48]; 2],
    n: usize,
    height: i32,
    y_offset: i32,
    list0: bool,
    list1: bool,
    nrefs: &mut [i32; 2],
) {
    let mut y_offset = y_offset;
    y_offset += 16 * (sl.mb_y >> mb_field(sl) as i32);

    if list0 {
        let ref_n = sl.ref_cache[0][SCAN8[n] as usize];
        // C names this `H264Ref *ref`; `ref` is a Rust keyword.
        let ref_pic = &sl.ref_list[0][ref_n as usize];
        // Error resilience puts the current picture in the ref list; don't wait
        // on it (deadlock).  Fields can wait on each other, though.
        if (ref_pic.reference & 3) != h.picture_structure {
            let my = get_lowest_part_list_y(sl, n, height, y_offset, 0);
            if refs[0][ref_n as usize] < 0 {
                nrefs[0] += 1;
            }
            refs[0][ref_n as usize] = refs[0][ref_n as usize].max(my as i16);
        }
    }

    if list1 {
        let ref_n = sl.ref_cache[1][SCAN8[n] as usize];
        let ref_pic = &sl.ref_list[1][ref_n as usize];
        if (ref_pic.reference & 3) != h.picture_structure {
            let my = get_lowest_part_list_y(sl, n, height, y_offset, 1);
            if refs[1][ref_n as usize] < 0 {
                nrefs[1] += 1;
            }
            refs[1][ref_n as usize] = refs[1][ref_n as usize].max(my as i16);
        }
    }
}

/// `await_references` (h264_mb.c).  Ported verbatim; with `HAVE_THREADS == 0`
/// the caller (`hl_motion`) never invokes it and the progress awaits are
/// no-ops, so the observable behaviour is the `refs`/`nrefs` walk below.
#[allow(clippy::too_many_lines)]
pub fn await_references(h: &Context, sl: &SliceContext) {
    let mb_xy = sl.mb_xy;
    let mb_type = h.cur_pic.mb_type[mb_xy];
    let mut refs = [[-1i16; 48]; 2];
    let mut nrefs = [0i32; 2];

    if is_16x16(mb_type) {
        get_lowest_part_y(h, sl, &mut refs, 0, 16, 0, is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1), &mut nrefs);
    } else if is_16x8(mb_type) {
        get_lowest_part_y(h, sl, &mut refs, 0, 8, 0, is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1), &mut nrefs);
        get_lowest_part_y(h, sl, &mut refs, 8, 8, 8, is_dir(mb_type, 1, 0), is_dir(mb_type, 1, 1), &mut nrefs);
    } else if is_8x16(mb_type) {
        get_lowest_part_y(h, sl, &mut refs, 0, 16, 0, is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1), &mut nrefs);
        get_lowest_part_y(h, sl, &mut refs, 4, 16, 0, is_dir(mb_type, 1, 0), is_dir(mb_type, 1, 1), &mut nrefs);
    } else {
        // av_assert2(IS_8X8(mb_type));
        for i in 0..4usize {
            let sub_mb_type = sl.sub_mb_type[i];
            let n = 4 * i;
            let y_offset = ((i & 2) << 2) as i32;
            if is_sub_8x8(sub_mb_type) {
                get_lowest_part_y(h, sl, &mut refs, n, 8, y_offset, is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), &mut nrefs);
            } else if is_sub_8x4(sub_mb_type) {
                get_lowest_part_y(h, sl, &mut refs, n, 4, y_offset, is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), &mut nrefs);
                get_lowest_part_y(h, sl, &mut refs, n + 2, 4, y_offset + 4, is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), &mut nrefs);
            } else if is_sub_4x8(sub_mb_type) {
                get_lowest_part_y(h, sl, &mut refs, n, 8, y_offset, is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), &mut nrefs);
                get_lowest_part_y(h, sl, &mut refs, n + 1, 8, y_offset, is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), &mut nrefs);
            } else {
                // av_assert2(IS_SUB_4X4(sub_mb_type));
                for j in 0..4usize {
                    let sub_y_offset = y_offset + 2 * ((j & 2) as i32);
                    get_lowest_part_y(h, sl, &mut refs, n + j, 4, sub_y_offset, is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), &mut nrefs);
                }
            }
        }
    }

    for list in (0..sl.list_count.max(0) as usize).rev() {
        let mut ref_ = 0usize;
        while ref_ < 48 && nrefs[list] != 0 {
            let row = refs[list][ref_];
            if row >= 0 {
                let ref_pic = &sl.ref_list[list][ref_];
                let ref_field = ref_pic.reference - 1;
                let ref_field_picture = ref_pic.field_picture;
                let pic_height = 16 * h.mb_height >> ref_field_picture as i32;
                let mut row = row as i32;
                row <<= mb_mbaff(sl) as i32;
                nrefs[list] -= 1;
                // ff_thread_await_progress(...) is a no-op in this build; the
                // four cases below only compute the (row, field) argument.
                let _ = (ref_field, ref_field_picture, pic_height, row, field_picture(h));
            }
            ref_ += 1;
        }
    }
}

// ===========================================================================
// mc_dir_part / mc_part_std / mc_part_weighted / prefetch_motion (h264_mb.c)
// ===========================================================================

/// `mc_dir_part` (h264_mb.c).  `dest`/`pic.data` are the three planes; the
/// reference planes are read from `pic` (the caller clones the `Ref` out of the
/// slice context first so the mutable slice scratch buffers can alias).
#[allow(clippy::too_many_arguments)]
pub fn mc_dir_part(
    h: &Context,
    sl: &mut SliceContext,
    pic: &Ref,
    n: usize,
    square: bool,
    height: i32,
    delta: usize,
    list: usize,
    dest: &mut [Plane; 3],
    dest_off: [isize; 3],
    src_x_offset: i32,
    src_y_offset: i32,
    qpix_op: [QpelMcFunc; 16],
    chroma_op: ChromaMcFunc,
    pixel_shift: usize,
    chroma_idc: i32,
) {
    let mx = sl.mv_cache[list][SCAN8[n] as usize][0] as i32 + src_x_offset * 8;
    let mut my = sl.mv_cache[list][SCAN8[n] as usize][1] as i32 + src_y_offset * 8;
    let luma_xy = ((mx & 3) + ((my & 3) << 2)) as usize;
    let offset = (mx >> 2) as isize * (1 << pixel_shift) as isize
        + (my >> 2) as isize * sl.mb_linesize as isize;
    let mut src_y_off = offset;
    let mut extra_width = 0;
    let mut extra_height = 0;
    let mut emu = false;
    let full_mx = mx >> 2;
    let full_my = my >> 2;
    let pic_width = 16 * h.mb_width;
    let pic_height = (16 * h.mb_height) >> mb_field(sl) as i32;
    let ysh;

    if mx & 7 != 0 {
        extra_width -= 3;
    }
    if my & 7 != 0 {
        extra_height -= 3;
    }

    if full_mx < 0 - extra_width
        || full_my < 0 - extra_height
        || full_mx + 16 /*FIXME*/ > pic_width + extra_width
        || full_my + 16 /*FIXME*/ > pic_height + extra_height
    {
        let src_off = src_y_off - (2 << pixel_shift) as isize - 2 * sl.mb_linesize as isize;
        (h.vdsp.emulated_edge_mc)(
            &mut sl.edge_emu_buffer, 0,
            &pic.data[0], src_off,
            sl.mb_linesize, sl.mb_linesize,
            16 + 5, 16 + 5 /*FIXME*/, full_mx - 2, full_my - 2, pic_width, pic_height,
        );
        src_y_off = (2 << pixel_shift) as isize + 2 * sl.mb_linesize as isize;
        emu = true;
    }

    (qpix_op[luma_xy])(&mut dest[0], dest_off[0], &pic.data[0], src_y_off, sl.mb_linesize);
    if !square {
        (qpix_op[luma_xy])(&mut dest[0], dest_off[0] + delta as isize, &pic.data[0], src_y_off + delta as isize, sl.mb_linesize);
    }

    if h.flags & AV_CODEC_FLAG_GRAY != 0 {
        return;
    }

    if chroma_idc == 3 /* yuv444 */ {
        let mut src_cb_off = offset;
        let mut src_cr_off = offset;
        if emu {
            (h.vdsp.emulated_edge_mc)(
                &mut sl.edge_emu_buffer, 0,
                &pic.data[1], src_cb_off - (2 << pixel_shift) as isize - 2 * sl.mb_linesize as isize,
                sl.mb_linesize, sl.mb_linesize,
                16 + 5, 16 + 5 /*FIXME*/, full_mx - 2, full_my - 2, pic_width, pic_height,
            );
            src_cb_off = (2 << pixel_shift) as isize + 2 * sl.mb_linesize as isize;
        }
        (qpix_op[luma_xy])(&mut dest[1], dest_off[1], &pic.data[1], src_cb_off, sl.mb_linesize);
        if !square {
            (qpix_op[luma_xy])(&mut dest[1], dest_off[1] + delta as isize, &pic.data[1], src_cb_off + delta as isize, sl.mb_linesize);
        }

        if emu {
            (h.vdsp.emulated_edge_mc)(
                &mut sl.edge_emu_buffer, 0,
                &pic.data[2], src_cr_off - (2 << pixel_shift) as isize - 2 * sl.mb_linesize as isize,
                sl.mb_linesize, sl.mb_linesize,
                16 + 5, 16 + 5 /*FIXME*/, full_mx - 2, full_my - 2, pic_width, pic_height,
            );
            src_cr_off = (2 << pixel_shift) as isize + 2 * sl.mb_linesize as isize;
        }
        (qpix_op[luma_xy])(&mut dest[2], dest_off[2], &pic.data[2], src_cr_off, sl.mb_linesize);
        if !square {
            (qpix_op[luma_xy])(&mut dest[2], dest_off[2] + delta as isize, &pic.data[2], src_cr_off + delta as isize, sl.mb_linesize);
        }
        return;
    }

    ysh = 3 - if chroma_idc == 2 { 1 } else { 0 };
    if chroma_idc == 1 /* yuv420 */ && mb_field(sl) {
        // chroma offset when predicting from a field of opposite parity
        my += 2 * ((sl.mb_y & 1) - (pic.reference - 1));
        emu |= (my >> 3) < 0 || (my >> 3) + 8 >= (pic_height >> 1);
    }

    let mut src_cb_off = ((mx >> 3) as isize * (1 << pixel_shift) as isize)
        + (my >> ysh) as isize * sl.mb_uvlinesize as isize;
    let mut src_cr_off = ((mx >> 3) as isize * (1 << pixel_shift) as isize)
        + (my >> ysh) as isize * sl.mb_uvlinesize as isize;

    if emu {
        (h.vdsp.emulated_edge_mc)(
            &mut sl.edge_emu_buffer, 0,
            &pic.data[1], src_cb_off,
            sl.mb_uvlinesize, sl.mb_uvlinesize,
            9, 8 * chroma_idc + 1, mx >> 3, my >> ysh,
            pic_width >> 1, pic_height >> if chroma_idc == 1 { 1 } else { 0 },
        );
        src_cb_off = 0;
    }
    (chroma_op)(
        &mut dest[1], dest_off[1], &pic.data[1], src_cb_off, sl.mb_uvlinesize,
        height >> if chroma_idc == 1 { 1 } else { 0 },
        mx & 7, (((my as u32) << if chroma_idc == 2 { 1 } else { 0 }) & 7) as i32,
    );

    if emu {
        (h.vdsp.emulated_edge_mc)(
            &mut sl.edge_emu_buffer, 0,
            &pic.data[2], src_cr_off,
            sl.mb_uvlinesize, sl.mb_uvlinesize,
            9, 8 * chroma_idc + 1, mx >> 3, my >> ysh,
            pic_width >> 1, pic_height >> if chroma_idc == 1 { 1 } else { 0 },
        );
        src_cr_off = 0;
    }
    (chroma_op)(
        &mut dest[2], dest_off[2], &pic.data[2], src_cr_off, sl.mb_uvlinesize,
        height >> if chroma_idc == 1 { 1 } else { 0 },
        mx & 7, (((my as u32) << if chroma_idc == 2 { 1 } else { 0 }) & 7) as i32,
    );
}

/// `mc_part_std` (h264_mb.c).
#[allow(clippy::too_many_arguments)]
pub fn mc_part_std(
    h: &Context,
    sl: &mut SliceContext,
    n: usize,
    square: bool,
    height: i32,
    delta: usize,
    dest: &mut [Plane; 3],
    dest_off: [isize; 3],
    x_offset: i32,
    y_offset: i32,
    qpix_put: [QpelMcFunc; 16],
    chroma_put: ChromaMcFunc,
    qpix_avg: [QpelMcFunc; 16],
    chroma_avg: ChromaMcFunc,
    list0: bool,
    list1: bool,
    pixel_shift: usize,
    chroma_idc: i32,
) {
    let mut qpix_op = qpix_put;
    let mut chroma_op = chroma_put;

    let mut dest_off = dest_off;
    dest_off[0] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
    if chroma_idc == 3 /* yuv444 */ {
        dest_off[1] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
        dest_off[2] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
    } else if chroma_idc == 2 /* yuv422 */ {
        dest_off[1] += (x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_uvlinesize as isize;
        dest_off[2] += (x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_uvlinesize as isize;
    } else { /* yuv420 */
        dest_off[1] += (x_offset << pixel_shift) as isize + y_offset as isize * sl.mb_uvlinesize as isize;
        dest_off[2] += (x_offset << pixel_shift) as isize + y_offset as isize * sl.mb_uvlinesize as isize;
    }
    let x_offset = x_offset + 8 * sl.mb_x;
    let y_offset = y_offset + 8 * (sl.mb_y >> mb_field(sl) as i32);

    if list0 {
        let refn = sl.ref_cache[0][SCAN8[n] as usize];
        let pic = sl.ref_list[0][refn as usize].clone();
        mc_dir_part(h, sl, &pic, n, square, height, delta, 0, dest, dest_off, x_offset, y_offset, qpix_op, chroma_op, pixel_shift, chroma_idc);
        qpix_op = qpix_avg;
        chroma_op = chroma_avg;
    }

    if list1 {
        let refn = sl.ref_cache[1][SCAN8[n] as usize];
        let pic = sl.ref_list[1][refn as usize].clone();
        mc_dir_part(h, sl, &pic, n, square, height, delta, 1, dest, dest_off, x_offset, y_offset, qpix_op, chroma_op, pixel_shift, chroma_idc);
    }
}

/// `mc_part_weighted` (h264_mb.c).
#[allow(clippy::too_many_arguments)]
pub fn mc_part_weighted(
    h: &Context,
    sl: &mut SliceContext,
    n: usize,
    square: bool,
    height: i32,
    delta: usize,
    dest: &mut [Plane; 3],
    dest_off: [isize; 3],
    x_offset: i32,
    y_offset: i32,
    qpix_put: [QpelMcFunc; 16],
    chroma_put: ChromaMcFunc,
    luma_weight_op: WeightFunc,
    chroma_weight_op: WeightFunc,
    luma_weight_avg: BiweightFunc,
    chroma_weight_avg: BiweightFunc,
    list0: bool,
    list1: bool,
    pixel_shift: usize,
    chroma_idc: i32,
) {
    let mut dest_off = dest_off;
    let chroma_height;
    let mut chroma_weight_avg = chroma_weight_avg;
    let mut chroma_weight_op = chroma_weight_op;

    dest_off[0] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
    if chroma_idc == 3 /* yuv444 */ {
        chroma_height = height;
        chroma_weight_avg = luma_weight_avg;
        chroma_weight_op = luma_weight_op;
        dest_off[1] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
        dest_off[2] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
    } else if chroma_idc == 2 /* yuv422 */ {
        chroma_height = height;
        dest_off[1] += (x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_uvlinesize as isize;
        dest_off[2] += (x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_uvlinesize as isize;
    } else { /* yuv420 */
        chroma_height = height >> 1;
        dest_off[1] += (x_offset << pixel_shift) as isize + y_offset as isize * sl.mb_uvlinesize as isize;
        dest_off[2] += (x_offset << pixel_shift) as isize + y_offset as isize * sl.mb_uvlinesize as isize;
    }
    let x_offset = x_offset + 8 * sl.mb_x;
    let y_offset = y_offset + 8 * (sl.mb_y >> mb_field(sl) as i32);

    if list0 && list1 {
        /* don't optimize for luma-only case, since B-frames usually
         * use implicit weights => chroma too. */
        let tmp_cb_off = 0isize;
        let tmp_cr_off = (8 << pixel_shift) as isize + if chroma_idc == 3 { 1 } else { 0 } as isize;
        let tmp_y_off = 16 * sl.mb_uvlinesize as isize;
        let refn0 = sl.ref_cache[0][SCAN8[n] as usize];
        let refn1 = sl.ref_cache[1][SCAN8[n] as usize];

        let pic0 = sl.ref_list[0][refn0 as usize].clone();
        mc_dir_part(h, sl, &pic0, n, square, height, delta, 0, dest, dest_off, x_offset, y_offset, qpix_put, chroma_put, pixel_shift, chroma_idc);
        let pic1 = sl.ref_list[1][refn1 as usize].clone();
        let mut tmp_dest = [sl.bipred_scratchpad.clone(), sl.bipred_scratchpad.clone(), sl.bipred_scratchpad.clone()];
        let tmp_dest_off = [tmp_y_off, tmp_cb_off, tmp_cr_off];
        mc_dir_part(h, sl, &pic1, n, square, height, delta, 1, &mut tmp_dest, tmp_dest_off, x_offset, y_offset, qpix_put, chroma_put, pixel_shift, chroma_idc);

        if sl.pwt.use_weight == 2 {
            let weight0 = sl.pwt.implicit_weight[refn0 as usize][refn1 as usize][(sl.mb_y & 1) as usize];
            let weight1 = 64 - weight0;
            (luma_weight_avg)(&mut dest[0], dest_off[0], &tmp_dest[0], tmp_y_off, sl.mb_linesize, height, 5, weight0, weight1, 0);
            if h.flags & AV_CODEC_FLAG_GRAY == 0 {
                (chroma_weight_avg)(&mut dest[1], dest_off[1], &tmp_dest[1], tmp_cb_off, sl.mb_uvlinesize, chroma_height, 5, weight0, weight1, 0);
                (chroma_weight_avg)(&mut dest[2], dest_off[2], &tmp_dest[2], tmp_cr_off, sl.mb_uvlinesize, chroma_height, 5, weight0, weight1, 0);
            }
        } else {
            (luma_weight_avg)(
                &mut dest[0], dest_off[0], &tmp_dest[0], tmp_y_off, sl.mb_linesize, height,
                sl.pwt.luma_log2_weight_denom,
                sl.pwt.luma_weight[refn0 as usize][0][0],
                sl.pwt.luma_weight[refn1 as usize][1][0],
                sl.pwt.luma_weight[refn0 as usize][0][1] + sl.pwt.luma_weight[refn1 as usize][1][1],
            );
            if h.flags & AV_CODEC_FLAG_GRAY == 0 {
                (chroma_weight_avg)(
                    &mut dest[1], dest_off[1], &tmp_dest[1], tmp_cb_off, sl.mb_uvlinesize, chroma_height,
                    sl.pwt.chroma_log2_weight_denom,
                    sl.pwt.chroma_weight[refn0 as usize][0][0][0],
                    sl.pwt.chroma_weight[refn1 as usize][1][0][0],
                    sl.pwt.chroma_weight[refn0 as usize][0][0][1] + sl.pwt.chroma_weight[refn1 as usize][1][0][1],
                );
                (chroma_weight_avg)(
                    &mut dest[2], dest_off[2], &tmp_dest[2], tmp_cr_off, sl.mb_uvlinesize, chroma_height,
                    sl.pwt.chroma_log2_weight_denom,
                    sl.pwt.chroma_weight[refn0 as usize][0][1][0],
                    sl.pwt.chroma_weight[refn1 as usize][1][1][0],
                    sl.pwt.chroma_weight[refn0 as usize][0][1][1] + sl.pwt.chroma_weight[refn1 as usize][1][1][1],
                );
            }
        }
    } else {
        let list = if list1 { 1 } else { 0 };
        let refn = sl.ref_cache[list][SCAN8[n] as usize];
        let pic = sl.ref_list[list][refn as usize].clone();
        mc_dir_part(h, sl, &pic, n, square, height, delta, list, dest, dest_off, x_offset, y_offset, qpix_put, chroma_put, pixel_shift, chroma_idc);

        (luma_weight_op)(&mut dest[0], dest_off[0], sl.mb_linesize, height, sl.pwt.luma_log2_weight_denom, sl.pwt.luma_weight[refn as usize][list][0], sl.pwt.luma_weight[refn as usize][list][1]);
        if h.flags & AV_CODEC_FLAG_GRAY == 0 {
            if sl.pwt.use_weight_chroma != 0 {
                (chroma_weight_op)(&mut dest[1], dest_off[1], sl.mb_uvlinesize, chroma_height, sl.pwt.chroma_log2_weight_denom, sl.pwt.chroma_weight[refn as usize][list][0][0], sl.pwt.chroma_weight[refn as usize][list][0][1]);
                (chroma_weight_op)(&mut dest[2], dest_off[2], sl.mb_uvlinesize, chroma_height, sl.pwt.chroma_log2_weight_denom, sl.pwt.chroma_weight[refn as usize][list][1][0], sl.pwt.chroma_weight[refn as usize][list][1][1]);
            }
        }
    }
}

/// `prefetch_motion` (h264_mb.c).
pub fn prefetch_motion(h: &Context, sl: &SliceContext, list: usize, pixel_shift: usize, chroma_idc: i32) {
    /* fetch pixels for estimated mv 4 macroblocks ahead
     * optimized for 64byte cache lines */
    let refn = sl.ref_cache[list][SCAN8[0] as usize];
    if refn >= 0 {
        let mx = (sl.mv_cache[list][SCAN8[0] as usize][0] as i32 >> 2) + 16 * sl.mb_x + 8;
        let my = (sl.mv_cache[list][SCAN8[0] as usize][1] as i32 >> 2) + 16 * sl.mb_y;
        let off = mx as isize * (1 << pixel_shift) as isize
            + (my + (sl.mb_x & 3) * 4) as isize * sl.mb_linesize as isize
            + (64 << pixel_shift) as isize;
        (h.vdsp.prefetch)(&sl.ref_list[list][refn as usize].data[0], off, sl.linesize, 4);
        if chroma_idc == 3 /* yuv444 */ {
            (h.vdsp.prefetch)(&sl.ref_list[list][refn as usize].data[1], off, sl.linesize, 4);
            (h.vdsp.prefetch)(&sl.ref_list[list][refn as usize].data[2], off, sl.linesize, 4);
        } else {
            let off = ((mx >> 1) + 64) as isize * (1 << pixel_shift) as isize
                + ((my >> 1) + (sl.mb_x & 7)) as isize * sl.uvlinesize as isize;
            // C: h->vdsp.prefetch(src[1] + off, src[2] - src[1], 2) - the stride
            // is the pointer difference between the Cr and Cb planes.
            (h.vdsp.prefetch)(&sl.ref_list[list][refn as usize].data[1], off, 2, 2);
        }
    }
}

// ===========================================================================
// xchg_mb_border (h264_mb.c)
// ===========================================================================

/// Byte-level `XCHG(a, b, xchg)` from `xchg_mb_border`: for `pixel_shift == 0`
/// 8 bytes, for `pixel_shift == 1` 16 bytes.  `xchg` swaps the two ranges,
/// otherwise `b` is overwritten with `a` (`AV_COPY64(b, a)`).
#[inline]
fn xchg_bytes(top: &mut [u8], top_off: usize, frame: &mut Plane, frame_off: isize, pixel_shift: usize, do_xchg: bool) {
    let n = if pixel_shift != 0 { 16 } else { 8 };
    if do_xchg {
        for k in 0..n {
            let t = top[top_off + k];
            let f = frame.get(frame_off + k as isize);
            frame.set(frame_off + k as isize, t);
            top[top_off + k] = f;
        }
    } else {
        for k in 0..n {
            let t = top[top_off + k];
            frame.set(frame_off + k as isize, t);
        }
    }
}

/// `xchg_mb_border` (h264_mb.c).  Saves/exchanges the top border of the current
/// MB into `sl.top_borders` for the loop filter.  `top_borders` is a flat
/// `[2][mb_width][(16*3)*2]` byte array; `top_borders_stride` is the per-MB
/// block size (96).
#[allow(clippy::too_many_arguments)]
pub fn xchg_mb_border(
    h: &Context,
    sl: &mut SliceContext,
    src_y: &mut Plane,
    src_y_off: isize,
    src_cb: &mut Plane,
    src_cb_off: isize,
    src_cr: &mut Plane,
    src_cr_off: isize,
    linesize: usize,
    uvlinesize: usize,
    xchg: bool,
    chroma444: bool,
    simple: bool,
    pixel_shift: usize,
) {
    let deblock_topleft;
    let deblock_top;
    let mut top_idx = 1usize;
    let top_border_m1_off;
    let top_border_off;

    if !simple && frame_mbaff(h) {
        if sl.mb_y & 1 != 0 {
            if !mb_mbaff(sl) {
                return;
            }
        } else {
            top_idx = if mb_mbaff(sl) { 0 } else { 1 };
        }
    }

    if sl.deblocking_filter == 2 {
        deblock_topleft = h.slice_table[(sl.mb_xy as isize - 1 - (h.mb_stride << mb_field(sl) as i32) as isize) as usize] == sl.slice_num as u16;
        deblock_top = sl.top_type;
    } else {
        deblock_topleft = sl.mb_x > 0;
        deblock_top = (sl.mb_y > if mb_field(sl) { 1 } else { 0 }) as i32;
    }

    let src_y_off = src_y_off - linesize as isize - 1 - pixel_shift as isize;
    let src_cb_off = src_cb_off - uvlinesize as isize - 1 - pixel_shift as isize;
    let src_cr_off = src_cr_off - uvlinesize as isize - 1 - pixel_shift as isize;

    let mbx = sl.mb_x as usize;
    let mbw = h.mb_width as usize;
    // Per-row block offsets within `top_borders[top_idx]` (each row is
    // `mb_width` blocks of `top_borders_stride` bytes).
    top_border_m1_off = mbx.wrapping_sub(1).wrapping_mul(sl.top_borders_stride);
    top_border_off = mbx * sl.top_borders_stride;
    let next_border_off = (mbx + 1) * sl.top_borders_stride;

    if deblock_top != 0 {
        if deblock_topleft {
            xchg_bytes(&mut sl.top_borders[top_idx], top_border_m1_off + (8 << pixel_shift), src_y, src_y_off - (7 << pixel_shift) as isize, pixel_shift, true);
        }
        xchg_bytes(&mut sl.top_borders[top_idx], top_border_off + (0 << pixel_shift), src_y, src_y_off + (1 << pixel_shift) as isize, pixel_shift, xchg);
        xchg_bytes(&mut sl.top_borders[top_idx], top_border_off + (8 << pixel_shift), src_y, src_y_off + (9 << pixel_shift) as isize, pixel_shift, true);
        if mbx + 1 < mbw {
            xchg_bytes(&mut sl.top_borders[top_idx], next_border_off, src_y, src_y_off + (17 << pixel_shift) as isize, pixel_shift, true);
        }
        if h.flags & AV_CODEC_FLAG_GRAY == 0 {
            if chroma444 {
                if deblock_topleft {
                    xchg_bytes(&mut sl.top_borders[top_idx], top_border_m1_off + (24 << pixel_shift), src_cb, src_cb_off - (7 << pixel_shift) as isize, pixel_shift, true);
                    xchg_bytes(&mut sl.top_borders[top_idx], top_border_m1_off + (40 << pixel_shift), src_cr, src_cr_off - (7 << pixel_shift) as isize, pixel_shift, true);
                }
                xchg_bytes(&mut sl.top_borders[top_idx], top_border_off + (16 << pixel_shift), src_cb, src_cb_off + (1 << pixel_shift) as isize, pixel_shift, xchg);
                xchg_bytes(&mut sl.top_borders[top_idx], top_border_off + (24 << pixel_shift), src_cb, src_cb_off + (9 << pixel_shift) as isize, pixel_shift, true);
                xchg_bytes(&mut sl.top_borders[top_idx], top_border_off + (32 << pixel_shift), src_cr, src_cr_off + (1 << pixel_shift) as isize, pixel_shift, xchg);
                xchg_bytes(&mut sl.top_borders[top_idx], top_border_off + (40 << pixel_shift), src_cr, src_cr_off + (9 << pixel_shift) as isize, pixel_shift, true);
                if mbx + 1 < mbw {
                    xchg_bytes(&mut sl.top_borders[top_idx], next_border_off + (16 << pixel_shift), src_cb, src_cb_off + (17 << pixel_shift) as isize, pixel_shift, true);
                    xchg_bytes(&mut sl.top_borders[top_idx], next_border_off + (32 << pixel_shift), src_cr, src_cr_off + (17 << pixel_shift) as isize, pixel_shift, true);
                }
            } else {
                if deblock_topleft {
                    xchg_bytes(&mut sl.top_borders[top_idx], top_border_m1_off + (16 << pixel_shift), src_cb, src_cb_off - (7 << pixel_shift) as isize, pixel_shift, true);
                    xchg_bytes(&mut sl.top_borders[top_idx], top_border_m1_off + (24 << pixel_shift), src_cr, src_cr_off - (7 << pixel_shift) as isize, pixel_shift, true);
                }
                xchg_bytes(&mut sl.top_borders[top_idx], top_border_off + (16 << pixel_shift), src_cb, src_cb_off + 1 + pixel_shift as isize, pixel_shift, true);
                xchg_bytes(&mut sl.top_borders[top_idx], top_border_off + (24 << pixel_shift), src_cr, src_cr_off + 1 + pixel_shift as isize, pixel_shift, true);
            }
        }
    }
}

// ===========================================================================
// hl_decode_mb_predict_luma / hl_decode_mb_idct_luma (h264_mb.c)
// ===========================================================================

/// Read the `topright` bytes for `pred4x4` exactly like `hl_decode_mb_predict_luma`
/// builds the C pointer: `None` for `NULL`, otherwise the four samples the
/// pointer aliases (replicated sample when unavailable, real pixels otherwise).
#[allow(clippy::too_many_arguments)]
fn pred4x4_topright(
    dest_y: &Plane,
    ptr_off: isize,
    dir: usize,
    i: usize,
    linesize: usize,
    pixel_shift: usize,
    topright_samples_available: u32,
) -> Option<[u8; 8]> {
    if dir != DIAG_DOWN_LEFT_PRED && dir != VERT_LEFT_PRED {
        return None;
    }
    let topright_avail = (topright_samples_available << i) & 0x8000;
    let mut buf = [0u8; 8];
    if topright_avail == 0 {
        if pixel_shift != 0 {
            // tr_high = ((uint16_t *)ptr)[3 - linesize / 2] * 0x0001000100010001ULL
            let byte_off = 6 - linesize as isize; // 2 * (3 - linesize/2)
            let lo = dest_y.get(ptr_off + byte_off) as u16 as u64;
            let hi = dest_y.get(ptr_off + byte_off + 1) as u16 as u64;
            let sample = lo | (hi << 8);
            let rep = sample.wrapping_mul(0x0001_0001_0001_0001);
            buf.copy_from_slice(&rep.to_le_bytes());
        } else {
            // tr = ptr[3 - linesize] * 0x01010101u
            let v = dest_y.get(ptr_off + 3 - linesize as isize);
            buf[0] = v;
            buf[1] = v;
            buf[2] = v;
            buf[3] = v;
        }
    } else {
        // topright = ptr + (4 << pixel_shift) - linesize
        let tr_off = ptr_off + (4 << pixel_shift) as isize - linesize as isize;
        let n = 4 << pixel_shift;
        for (k, slot) in buf.iter_mut().enumerate().take(n) {
            *slot = dest_y.get(tr_off + k as isize);
        }
    }
    Some(buf)
}

/// `hl_decode_mb_predict_luma` (h264_mb.c).  `block_offset` is the base
/// `&h->block_offset[0]` (or `[48]`); the plane `p` advances it by `16 * p`.
#[allow(clippy::too_many_arguments)]
pub fn hl_decode_mb_predict_luma(
    h: &Context,
    sl: &mut SliceContext,
    mb_type: u32,
    simple: bool,
    transform_bypass: bool,
    pixel_shift: usize,
    block_offset: &[i32],
    linesize: usize,
    dest_y: &mut Plane,
    dest_off: isize,
    p: usize,
) {
    let _ = simple;
    let qscale = if p == 0 { sl.qscale } else { sl.chroma_qp[p - 1] };
    let sps = h.ps.sps.clone();
    let pps = h.ps.pps.clone();
    let profile_idc = sps.as_ref().map(|s| s.profile_idc).unwrap_or(0);
    let idct_add;
    let idct_dc_add;

    if is_intra4x4(mb_type) {
        if is_8x8dct(mb_type) {
            if transform_bypass {
                idct_dc_add = h.h264dsp.add_pixels8_clear;
                idct_add = h.h264dsp.add_pixels8_clear;
            } else {
                idct_dc_add = h.h264dsp.idct8_dc_add;
                idct_add = h.h264dsp.idct8_add;
            }
            let mut i = 0usize;
            while i < 16 {
                let ptr_off = dest_off + block_offset[16 * p + i] as isize;
                let dir = sl.intra4x4_pred_mode_cache[SCAN8[i] as usize] as usize;
                if transform_bypass && profile_idc == 244 && dir <= 1 {
                    let boff = ((i * 16 + p * 256) << pixel_shift) as usize;
                    if h.x264_build < 151 {
                        (h.hpc.pred8x8l_add[dir])(dest_y, ptr_off, &mut sl.mb, boff, linesize);
                    } else {
                        let topleft = ((sl.topleft_samples_available << i) & 0x8000) as i32;
                        let topright = ((sl.topright_samples_available << i) & 0x4000) as i32;
                        (h.hpc.pred8x8l_filter_add[dir])(dest_y, ptr_off, &mut sl.mb, boff, topleft, topright, linesize);
                    }
                } else {
                    let nnz = sl.non_zero_count_cache[SCAN8[i + p * 16] as usize];
                    let topleft = ((sl.topleft_samples_available << i) & 0x8000) as i32;
                    let topright = ((sl.topright_samples_available << i) & 0x4000) as i32;
                    (h.hpc.pred8x8l[dir])(dest_y, ptr_off, topleft, topright, linesize);
                    if nnz != 0 {
                        let boff = ((i * 16 + p * 256) << pixel_shift) as usize;
                        if nnz == 1 && dctcoef_get(&sl.mb, pixel_shift, (i * 16 + p * 256) as i32) != 0 {
                            (idct_dc_add)(dest_y, ptr_off, &mut sl.mb, boff, linesize);
                        } else {
                            (idct_add)(dest_y, ptr_off, &mut sl.mb, boff, linesize);
                        }
                    }
                }
                i += 4;
            }
        } else {
            if transform_bypass {
                idct_dc_add = h.h264dsp.add_pixels4_clear;
                idct_add = h.h264dsp.add_pixels4_clear;
            } else {
                idct_dc_add = h.h264dsp.idct_dc_add;
                idct_add = h.h264dsp.idct_add;
            }
            for i in 0..16usize {
                let ptr_off = dest_off + block_offset[16 * p + i] as isize;
                let dir = sl.intra4x4_pred_mode_cache[SCAN8[i] as usize] as usize;
                if transform_bypass && profile_idc == 244 && dir <= 1 {
                    let boff = ((i * 16 + p * 256) << pixel_shift) as usize;
                    (h.hpc.pred4x4_add[dir])(dest_y, ptr_off, &mut sl.mb, boff, linesize);
                } else {
                    let topright = pred4x4_topright(
                        dest_y, ptr_off, dir, i, linesize, pixel_shift, sl.topright_samples_available,
                    );
                    (h.hpc.pred4x4[dir])(dest_y, ptr_off, topright, linesize);
                    let nnz = sl.non_zero_count_cache[SCAN8[i + p * 16] as usize];
                    if nnz != 0 {
                        let boff = ((i * 16 + p * 256) << pixel_shift) as usize;
                        if nnz == 1 && dctcoef_get(&sl.mb, pixel_shift, (i * 16 + p * 256) as i32) != 0 {
                            (idct_dc_add)(dest_y, ptr_off, &mut sl.mb, boff, linesize);
                        } else {
                            (idct_add)(dest_y, ptr_off, &mut sl.mb, boff, linesize);
                        }
                    }
                }
            }
        }
    } else {
        (h.hpc.pred16x16[sl.intra16x16_pred_mode as usize])(dest_y, dest_off, linesize);
        if sl.non_zero_count_cache[SCAN8[LUMA_DC_BLOCK_INDEX + p] as usize] != 0 {
            if !transform_bypass {
                let qmul = pps.as_ref().map(|pp| pp.dequant4_coeff[p][qscale.clamp(0, QP_MAX_NUM as i32 - 1) as usize][0] as i32).unwrap_or(0);
                let boff = (p * 256) << pixel_shift;
                (h.h264dsp.luma_dc_dequant_idct)(&mut sl.mb, boff, &mut sl.mb_luma_dc[p], 0, qmul);
            } else {
                // static const uint8_t dc_mapping[16] (h264_mb.c)
                const DC_MAPPING: [usize; 16] = [
                    0 * 16, 1 * 16, 4 * 16, 5 * 16,
                    2 * 16, 3 * 16, 6 * 16, 7 * 16,
                    8 * 16, 9 * 16, 12 * 16, 13 * 16,
                    10 * 16, 11 * 16, 14 * 16, 15 * 16,
                ];
                for i in 0..16usize {
                    let v = dctcoef_get(&sl.mb_luma_dc[p], pixel_shift, i as i32);
                    dctcoef_set(&mut sl.mb, pixel_shift, DC_MAPPING[i] as i32, v);
                }
            }
        }
    }
}

/// `hl_decode_mb_idct_luma` (h264_mb.c).
#[allow(clippy::too_many_arguments)]
pub fn hl_decode_mb_idct_luma(
    h: &Context,
    sl: &mut SliceContext,
    mb_type: u32,
    simple: bool,
    transform_bypass: bool,
    pixel_shift: usize,
    block_offset: &[i32],
    linesize: usize,
    dest_y: &mut Plane,
    dest_off: isize,
    p: usize,
) {
    let _ = simple;
    let sps = h.ps.sps.clone();
    let profile_idc = sps.as_ref().map(|s| s.profile_idc).unwrap_or(0);
    let idct_add;

    if !is_intra4x4(mb_type) {
        if is_intra16x16(mb_type) {
            if transform_bypass {
                if profile_idc == 244
                    && (sl.intra16x16_pred_mode == VERT_PRED8x8 as i32
                        || sl.intra16x16_pred_mode == HOR_PRED8x8 as i32)
                {
                    let boff = (p * 256) << pixel_shift;
                    (h.hpc.pred16x16_add[sl.intra16x16_pred_mode as usize])(
                        dest_y, dest_off, &block_offset[16 * p..], &mut sl.mb, boff, linesize,
                    );
                } else {
                    for i in 0..16usize {
                        if sl.non_zero_count_cache[SCAN8[i + p * 16] as usize] != 0
                            || dctcoef_get(&sl.mb, pixel_shift, (i * 16 + p * 256) as i32) != 0
                        {
                            let ptr_off = dest_off + block_offset[16 * p + i] as isize;
                            let boff = ((i * 16 + p * 256) << pixel_shift) as usize;
                            (h.h264dsp.add_pixels4_clear)(dest_y, ptr_off, &mut sl.mb, boff, linesize);
                        }
                    }
                }
            } else {
                let boff = (p * 256) << pixel_shift;
                let nnzc = &sl.non_zero_count_cache[p * 5 * 8..];
                (h.h264dsp.idct_add16intra)(dest_y, dest_off, &block_offset[16 * p..], &mut sl.mb, boff, linesize, nnzc);
            }
        } else if sl.cbp & 15 != 0 {
            if transform_bypass {
                let di = if is_8x8dct(mb_type) { 4 } else { 1 };
                idct_add = if is_8x8dct(mb_type) { h.h264dsp.add_pixels8_clear } else { h.h264dsp.add_pixels4_clear };
                let mut i = 0usize;
                while i < 16 {
                    if sl.non_zero_count_cache[SCAN8[i + p * 16] as usize] != 0 {
                        let ptr_off = dest_off + block_offset[16 * p + i] as isize;
                        let boff = ((i * 16 + p * 256) << pixel_shift) as usize;
                        (idct_add)(dest_y, ptr_off, &mut sl.mb, boff, linesize);
                    }
                    i += di;
                }
            } else {
                let boff = (p * 256) << pixel_shift;
                let nnzc = &sl.non_zero_count_cache[p * 5 * 8..];
                if is_8x8dct(mb_type) {
                    (h.h264dsp.idct8_add4)(dest_y, dest_off, &block_offset[16 * p..], &mut sl.mb, boff, linesize, nnzc);
                } else {
                    (h.h264dsp.idct_add16)(dest_y, dest_off, &block_offset[16 * p..], &mut sl.mb, boff, linesize, nnzc);
                }
            }
        }
    }
}

// ===========================================================================
// ff_h264_hl_decode_mb (h264_mb.c)
// ===========================================================================

/// `ff_h264_hl_decode_mb` (h264_mb.c): the per-MB reconstruction dispatcher.
///
/// The C body selects one of the three `h264_mb_template.c` instantiations
/// (`hl_decode_mb_simple_8` / `_simple_16` / `_complex`) or the 4:4:4 pair
/// (`hl_decode_mb_444_simple_8` / `_444_complex`).  Those instantiations are
/// ported in [`crate::h264_mb_template`]; this dispatcher calls them exactly
/// like the C calls the template-generated functions.
pub fn ff_h264_hl_decode_mb(h: &mut Context, sl: &mut SliceContext, cur: &mut [Plane; 3]) {
    let mb_xy = sl.mb_xy;
    let mb_type = h.cur_pic.mb_type[mb_xy];
    let is_complex = h.is_complex(sl, mb_type);

    if chroma444(h) {
        if is_complex || h.pixel_shift != 0 {
            crate::h264_mb_template::hl_decode_mb_444_complex(h, sl, cur);
        } else {
            crate::h264_mb_template::hl_decode_mb_444_simple_8(h, sl, cur);
        }
    } else if is_complex {
        crate::h264_mb_template::hl_decode_mb_complex(h, sl, cur);
    } else if h.pixel_shift != 0 {
        crate::h264_mb_template::hl_decode_mb_simple_16(h, sl, cur);
    } else {
        crate::h264_mb_template::hl_decode_mb_simple_8(h, sl, cur);
    }
}

// ===========================================================================
// Inline unit tests (cargo test --lib h264_mb)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264_mb_template as tpl;

    /// `dctcoef_get`/`dctcoef_set` known-answer vectors (both element sizes).
    #[test]
    fn h264_mb_dctcoef_get_set_kat() {
        let mut c = Coeffs::new(8);
        // 8-bit path: 16-bit load/store at mb + index.
        dctcoef_set(&mut c, 0, 0, 0x1234);
        dctcoef_set(&mut c, 0, 1, -1);
        dctcoef_set(&mut c, 0, 2, 0x7fff);
        dctcoef_set(&mut c, 0, 3, -0x8000);
        assert_eq!(dctcoef_get(&c, 0, 0), 0x1234);
        assert_eq!(dctcoef_get(&c, 0, 1), -1);
        assert_eq!(dctcoef_get(&c, 0, 2), 0x7fff);
        assert_eq!(dctcoef_get(&c, 0, 3), -0x8000);
        // 16-bit path: 32-bit load/store at ((int32_t *)mb) + index.
        dctcoef_set(&mut c, 1, 0, 0x12345678);
        dctcoef_set(&mut c, 1, 1, -1);
        dctcoef_set(&mut c, 1, 2, 0x7fffffff);
        dctcoef_set(&mut c, 1, 3, i32::MIN);
        assert_eq!(dctcoef_get(&c, 1, 0), 0x12345678);
        assert_eq!(dctcoef_get(&c, 1, 1), -1);
        assert_eq!(dctcoef_get(&c, 1, 2), 0x7fffffff);
        assert_eq!(dctcoef_get(&c, 1, 3), i32::MIN);
        // little-endian slot layout for the 16-bit path
        assert_eq!(c.data[0], 0x5678i16);
        assert_eq!(c.data[1], 0x1234i16);
    }

    /// Constant / predicate sanity (scan8 layout, MB_TYPE flags, IS_* macros).
    #[test]
    fn h264_mb_constants_and_predicates() {
        assert_eq!(SCAN8[0], 12);
        assert_eq!(SCAN8[1], 13);
        // scan8[48..51] are the luma/chroma DC block indices (0, 40, 80).
        assert_eq!(SCAN8[48], 0);
        assert_eq!(SCAN8[49], 40);
        assert_eq!(SCAN8[50], 80);
        assert_eq!(LUMA_DC_BLOCK_INDEX, 48);
        assert!(is_intra4x4(tpl::MB_TYPE_INTRA4X4));
        assert!(is_intra16x16(tpl::MB_TYPE_INTRA16X16));
        assert!(!is_intra4x4(tpl::MB_TYPE_16X16));
        assert!(is_16x16(tpl::MB_TYPE_16X16));
        assert!(is_8x8dct(tpl::MB_TYPE_8X8DCT));
        assert!(is_dir(tpl::MB_TYPE_P0L0, 0, 0));
        assert!(!is_dir(tpl::MB_TYPE_P0L0, 0, 1));
        assert!(tpl::uses_list(tpl::MB_TYPE_P0L0, 0));
        assert!(is_sub_8x8(tpl::MB_TYPE_16X16));
        assert_eq!(AV_CODEC_FLAG_GRAY, 1 << 13);
        assert_eq!(QP_MAX_NUM, 87);
    }
}
