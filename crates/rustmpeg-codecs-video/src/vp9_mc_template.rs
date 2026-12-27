//! VP9 inter prediction - literal port of FFmpeg release/9.1
//! `libavcodec/vp9_mc_template.c`.
//!
//! # Coverage
//!
//! * `ROUNDED_DIV_MVx2()` / `ROUNDED_DIV_MVx4()`: the chroma motion-vector
//!   averaging macros (rounded division by 2 / 4, round-half-away-from-zero).
//! * `inter_pred()` in all four of its `vp9recon.c` instantiations:
//!   `inter_pred_8bpp` / `inter_pred_16bpp` (`SCALED == 0`) and
//!   `inter_pred_scaled_8bpp` / `inter_pred_scaled_16bpp` (`SCALED == 1`).
//!   Every block-size dispatch (`BS_8x4`, `BS_4x8`, `BS_4x4`, and the generic
//!   `bs <= BS_8x8` path), every chroma-subsampling combination
//!   (`ss_h`/`ss_v` in {0,1}), single and compound reference, is ported
//!   literally, including the libvpx-compatibility BUG comments (webm issues
//!   820 / 993).
//!
//! # Dependencies from vp9recon.c
//!
//! `vp9_mc_template.c` is `#include`d by `libavcodec/vp9recon.c` and is not
//! self-contained: it invokes the `mc_luma_dir()` / `mc_chroma_dir()` macros
//! (defined in `vp9recon.c`) which expand to `mc_luma_unscaled()` /
//! `mc_luma_scaled()` / `mc_chroma_unscaled()` / `mc_chroma_scaled()`.  To
//! keep this module buildable on its own those four helpers and the two
//! `*_dir` dispatchers are ported here as well (they are otherwise private to
//! `crate::vp9recon`).  The DSP kernels themselves are *not* duplicated: the
//! helpers call the public `Vp9Dsp::mc` / `Vp9Dsp::smc` entry points and
//! `rustmpeg_codec_core::videodsp`'s `emulated_edge_mc`, exactly like
//! `vp9recon.rs`.
//!
//! # Mapping onto safe Rust
//!
//! * The C `const VP9Context *s` is `Rc<RefCell<Vp9Context<P>>>`; the C
//!   `uint8_t *dst[3]` are byte offsets (`td.dst_off[]`) into the current
//!   frame, sliced once per `inter_pred` call.
//! * The current frame is borrowed mutably for the whole call (as the C
//!   writes through `td->dst[]`); the scaled-MC helpers receive the current
//!   frame dimensions as parameters instead of re-borrowing the `RefCell`
//!   (which would panic on a double borrow).
//! * The C `#if SCALED == 0` / `#endif` around the `BS_8x4` / `BS_4x8`
//!   special cases is expressed with the `SCALED` const generic: for
//!   `SCALED == 1` the guards short-circuit and every `bs > BS_8x8` block
//!   takes the 4x4 decomposition, exactly like the preprocessed C.
//! * `ff_progress_frame_await()` is a no-op (single-threaded port).
//!
//! # Bit exactness
//!
//! All integer math mirrors the C source: `wrapping_*` where C wraps,
//! arithmetic shifts, the exact `ROUNDED_DIV` rounding, and the
//! libvpx-compatible scaled-MV rounding bugs.  In particular the scaled-MV
//! clamp result is stored in a `VP9mv` (`int16_t` fields) and therefore
//! *truncates to i16* before being scaled - this is reproduced literally.
//!
//! # Documented limits
//!
//! * Only the scalar C DSP is provided (no SIMD dispatch); it is the
//!   reference implementation the SIMD kernels must match bit-for-bit.
//! * `ARCH_AARCH64 || ARCH_ARM` emulated-edge trigger conditions in the MC
//!   helpers are compiled out (x86 host), matching `vp9recon.rs`.
//! * The 16bpp instantiations are exercised directly (the main `vp9.rs`
//!   decoder rejects profiles 2/3 with `AVERROR_PATCHWELCOME`).
//! * The scaled helpers take the current-frame dimensions as parameters
//!   (the C re-reads `s->s.frames[CUR_FRAME].tf.f->width/height`); this is
//!   the only signature deviation and is bit-identical.
//!
//! # Traps found while porting
//!
//! * **`mc[bwl]` is an hsize *index*, but `Vp9Dsp::mc` takes a pixel
//!   *width*.**  The C `mc[3][filter][avg]` selects a size-specialised
//!   function pointer; the Rust DSP is size-generic and receives the width.
//!   The generic path must therefore pass `mc_width(bwl) = 64 >> bwl`
//!   (0->64, 1->32, 2->16, 3->8, 4->4), not `bwl`.  The `BS_8x4`/`BS_4x8`/
//!   `BS_4x4` special cases pass literal widths (8/4) and are correct.
//! * **`AvFrame::off()` is u8-only.**  It computes
//!   `(y + MARGIN) * linesize + x + MARGIN` without scaling `x` by
//!   `sizeof(pixel)`, so it is wrong for the 16bpp path.  This module uses
//!   `plane_origin() = MARGIN * linesize + MARGIN * P::BYTES` instead.
//!   (`vp9recon.rs`'s `inter_pred_16bpp` still uses `off()` and is therefore
//!   broken for u16 - a latent upstream bug in that sibling port.)
//! * **Scaled-MV clamp truncates to `int16_t`.**  The C stores the
//!   `av_clip()` result in a `VP9mv` (`int16_t x, y`), so a clamp bound that
//!   overflows i16 (frames > ~4092 px with extreme MVs) wraps.  Reproduced
//!   literally (`as i16`); `vp9recon.rs` omits the truncation.
//! * **`SCALED == 1` compiles out the sub-8x8 special cases.**  The
//!   `#if SCALED == 0` around `if (bs == BS_8x4) ... else if (bs == BS_4x8)`
//!   means the scaled instantiation always runs the 4x4 decomposition for
//!   every `bs > BS_8x8` block (writing an 8x8 region for 8x4/4x8/4x4).
//!   Expressed with `!SCALED &&` guards on the const generic.
//! * **The generic `else` path is only `BS_8x8`.**  `bs > BS_8x8` is
//!   `{BS_8x4, BS_4x8, BS_4x4}` (the sub-8x8 blocks); everything 8x8 and
//!   larger takes the generic `bwlog_tab`/`bwh_tab` path.
//! * **`mc_luma_dir`/`mc_chroma_dir` macro trick.**  The C body ends in
//!   `s->dsp.mc` where `mc` is the macro *parameter*, so the call-site
//!   argument `mc[H][F][A]` is spliced in as `s->dsp.mc[H][F][A]` (and
//!   `s->dsp.s##mc` -> `s->dsp.smc[H][F][A]` in the scaled case).  The
//!   `px/py/pw/ph` arguments are unused by the unscaled expansion.
//! * **`vp9recon.rs`'s `inter_pred_scaled` double-borrows the frame
//!   `RefCell`** (it holds `cur.borrow_mut()` while `mc_luma_scaled`
//!   re-borrows `frames[CUR_FRAME]`), so it panics for any scaled call.
//!   This module passes the current-frame dimensions down instead.  The
//!   oracle suite therefore validates the scaled path with independent
//!   nearest-neighbour / compound models, not against that sibling port.

#![allow(clippy::all)]
#![allow(non_upper_case_globals)]

use crate::vp9recon::{
    ff_progress_frame_await, BWH_TAB, BS_4x4, BS_4x8, BS_8x4, BS_8x8, CUR_FRAME,
    N_BS_SIZES, Pixel, ProgressFrame, Vp9Mv, Vp9TileData, AvFrame,
};

/// `bwlog_tab[2][N_BS_SIZES]` (function-local static in the C file).
const BWLOG_TAB: [[u8; N_BS_SIZES]; 2] = [
    [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
    [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4],
];

/// `64 >> bwl` - the luma block width selected by `mc[bwl]` (the C hsize
/// index 0=64,1=32,2=16,3=8,4=4 is the width here because `Vp9Dsp::mc` takes
/// the pixel width, not the index).
#[inline]
fn mc_width(bwl: usize) -> usize {
    64 >> bwl
}

/// `PIXEL_MARGIN` (vp9recon.rs): guard pixels around every plane; the picture
/// origin is `(PIXEL_MARGIN, PIXEL_MARGIN)`.
const PIXEL_MARGIN: usize = 64;

/// Byte offset of visible pixel `(0, 0)` in plane `p`, correct for both u8
/// and u16 (`PIXEL_MARGIN * linesize + PIXEL_MARGIN * sizeof(pixel)`).
///
/// `AvFrame::off()` is *u8-only* (it adds `x + PIXEL_MARGIN` without scaling
/// by `sizeof(pixel)`), so it must not be used for the 16bpp path - this is
/// a latent bug in `vp9recon.rs`'s `inter_pred_16bpp` that this port fixes.
#[inline]
fn plane_origin<P: Pixel>(f: &AvFrame, p: usize) -> usize {
    PIXEL_MARGIN * f.linesize[p] + PIXEL_MARGIN * P::BYTES
}

// ============================================================================
// ROUNDED_DIV_MVx2 / ROUNDED_DIV_MVx4 (vp9_mc_template.c)
// ============================================================================

/// `ROUNDED_DIV(a, b)` from libavutil/common.h: round-half-away-from-zero.
#[inline]
fn rounded_div(a: i32, b: i32) -> i32 {
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

/// `ROUNDED_DIV_MVx2(a, b)`.
#[inline]
pub fn rounded_div_mv2(a: &Vp9Mv, b: &Vp9Mv) -> Vp9Mv {
    Vp9Mv {
        x: rounded_div(i32::from(a.x) + i32::from(b.x), 2) as i16,
        y: rounded_div(i32::from(a.y) + i32::from(b.y), 2) as i16,
    }
}

/// `ROUNDED_DIV_MVx4(a, b, c, d)`.
#[inline]
pub fn rounded_div_mv4(a: &Vp9Mv, b: &Vp9Mv, c: &Vp9Mv, d: &Vp9Mv) -> Vp9Mv {
    Vp9Mv {
        x: rounded_div(
            i32::from(a.x) + i32::from(b.x) + i32::from(c.x) + i32::from(d.x),
            4,
        ) as i16,
        y: rounded_div(
            i32::from(a.y) + i32::from(b.y) + i32::from(c.y) + i32::from(d.y),
            4,
        ) as i16,
    }
}

// ============================================================================
// mc_luma_unscaled / mc_chroma_unscaled (vp9recon.c)
// ============================================================================

/// `mc_luma_unscaled()`.
#[allow(clippy::too_many_arguments)]
fn mc_luma_unscaled<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    ref_frame: &ProgressFrame,
    y: isize,
    x: isize,
    mv: &Vp9Mv,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let mut mx = i32::from(mv.x);
    let mut my = i32::from(mv.y);
    let y = y + (my >> 3) as isize;
    let x = x + (mx >> 3) as isize;
    let mut src_off = y * src_stride as isize + x * P::BYTES as isize;
    mx &= 7;
    my &= 7;
    // FIXME bilinear filter only needs 0/1 pixels, not 3/4
    // we use +7 because the last 7 pixels of each sbrow can be changed in
    // the longest loopfilter of the next sbrow
    let th = (y + bh as isize + 4 * isize::from(my != 0) + 7) >> 6;
    ff_progress_frame_await(ref_frame, th.max(0) as i32);
    // The arm/aarch64 _hv filters read one more row than what actually is
    // needed, so switch to emulated edge one pixel sooner vertically
    // (!!my * 5) than horizontally (!!mx * 4).
    // The arm/aarch64 _h filters read one more pixel than what actually is
    // needed, so switch to emulated edge if that would read beyond the bottom
    // right block.
    let emu = x < isize::from(mx != 0) * 3
        || y < isize::from(my != 0) * 3
        || x + isize::from(mx != 0) * 4 > pic_w as isize - bw as isize
        || y + isize::from(my != 0) * 5 > pic_h as isize - bh as isize;
    if emu {
        let bw_emu = bw as i32 + i32::from(mx != 0) * 7;
        let bh_emu = bh as i32 + i32::from(my != 0) * 7;
        let sx = (x - isize::from(mx != 0) * 3) as i32;
        let sy = (y - isize::from(my != 0) * 3) as i32;
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src,
            160,
            src_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        src_off = i32::from(my != 0) as isize * 3 * 160
            + i32::from(mx != 0) as isize * 3 * P::BYTES as isize;
        let src_stride = 160usize;
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst,
            dst_stride,
            &td.edge_emu_buffer,
            src_off,
            src_stride,
            bh,
            mx << 1,
            my << 1,
        );
    } else {
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst,
            dst_stride,
            src,
            src_off,
            src_stride,
            bh,
            mx << 1,
            my << 1,
        );
    }
}

/// `mc_chroma_unscaled()`.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_unscaled<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_stride: usize,
    src_u: &[u8],
    src_u_stride: usize,
    src_v: &[u8],
    src_v_stride: usize,
    ref_frame: &ProgressFrame,
    y: isize,
    x: isize,
    mv: &Vp9Mv,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let ss_h = s.ss_h;
    let ss_v = s.ss_v;
    let mut mx = i32::from(mv.x) * (1 << (1 - ss_h as i32));
    let mut my = i32::from(mv.y) * (1 << (1 - ss_v as i32));
    let y = y + (my >> 4) as isize;
    let x = x + (mx >> 4) as isize;
    let src_u_off = y * src_u_stride as isize + x * P::BYTES as isize;
    let src_v_off = y * src_v_stride as isize + x * P::BYTES as isize;
    mx &= 15;
    my &= 15;
    // FIXME bilinear filter only needs 0/1 pixels, not 3/4
    // we use +7 because the last 7 pixels of each sbrow can be changed in
    // the longest loopfilter of the next sbrow
    let th = (y + bh as isize + 4 * isize::from(my != 0) + 7) >> (6 - ss_v as i32);
    ff_progress_frame_await(ref_frame, th.max(0) as i32);
    // The arm/aarch64 _hv filters read one more row than what actually is
    // needed, so switch to emulated edge one pixel sooner vertically
    // (!!my * 5) than horizontally (!!mx * 4).
    // The arm/aarch64 _h filters read one more pixel than what actually is
    // needed, so switch to emulated edge if that would read beyond the bottom
    // right block.
    let emu = x < isize::from(mx != 0) * 3
        || y < isize::from(my != 0) * 3
        || x + isize::from(mx != 0) * 4 > pic_w as isize - bw as isize
        || y + isize::from(my != 0) * 5 > pic_h as isize - bh as isize;
    if emu {
        let bw_emu = bw as i32 + i32::from(mx != 0) * 7;
        let bh_emu = bh as i32 + i32::from(my != 0) * 7;
        let sx = (x - isize::from(mx != 0) * 3) as i32;
        let sy = (y - isize::from(my != 0) * 3) as i32;
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src_u,
            160,
            src_u_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        let src_u_off_emu = i32::from(my != 0) as isize * 3 * 160
            + i32::from(mx != 0) as isize * 3 * P::BYTES as isize;
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_u,
            dst_stride,
            &td.edge_emu_buffer,
            src_u_off_emu,
            160,
            bh,
            mx,
            my,
        );
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src_v,
            160,
            src_v_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        let src_v_off_emu = i32::from(my != 0) as isize * 3 * 160
            + i32::from(mx != 0) as isize * 3 * P::BYTES as isize;
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_v,
            dst_stride,
            &td.edge_emu_buffer,
            src_v_off_emu,
            160,
            bh,
            mx,
            my,
        );
    } else {
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_u,
            dst_stride,
            src_u,
            src_u_off,
            src_u_stride,
            bh,
            mx,
            my,
        );
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_v,
            dst_stride,
            src_v,
            src_v_off,
            src_v_stride,
            bh,
            mx,
            my,
        );
    }
}

// ============================================================================
// mc_luma_scaled / mc_chroma_scaled (vp9recon.c)
// ============================================================================

/// `mc_luma_scaled()`.  `cur_w`/`cur_h` are the current-frame dimensions
/// (the C re-reads `s->s.frames[CUR_FRAME].tf.f->width/height`).
#[allow(clippy::too_many_arguments)]
fn mc_luma_scaled<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    ref_frame: &ProgressFrame,
    y: isize,
    x: isize,
    in_mv: &Vp9Mv,
    px: isize,
    py: isize,
    pw: isize,
    ph: isize,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
    cur_w: i32,
    cur_h: i32,
    scale: &[u16; 2],
    step: &[u8; 2],
) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let (ref_w, ref_h) = {
        let r = ref_frame.f.borrow();
        (r.width, r.height)
    };
    if cur_w == ref_w && cur_h == ref_h {
        mc_luma_unscaled::<P>(
            td, w, filter, avg, dst, dst_stride, src, src_stride, ref_frame, y, x, in_mv,
            bw, bh, pic_w, pic_h,
        );
        return;
    }
    let scale_mv = |n: i64, dim: usize| (n * i64::from(scale[dim])) >> 14;
    let lo_x = -((x + pw - px + 4) * 8);
    let hi_x = (s.cols as isize * 8 - x + px + 3) * 8;
    let lo_y = -((y + ph - py + 4) * 8);
    let hi_y = (s.rows as isize * 8 - y + py + 3) * 8;
    // C: `VP9mv mv; mv.x = av_clip(...)` - the clamp result is stored in an
    // int16_t field, so it truncates to i16 before being scaled.
    let mvx = i32::from(in_mv.x).clamp(lo_x as i32, hi_x as i32) as i16;
    let mvy = i32::from(in_mv.y).clamp(lo_y as i32, hi_y as i32) as i16;
    let mx = (scale_mv(i64::from(mvx) * 2, 0) + scale_mv((x * 16) as i64, 0)) as i32;
    let my = (scale_mv(i64::from(mvy) * 2, 1) + scale_mv((y * 16) as i64, 1)) as i32;
    let y = (my >> 4) as isize;
    let x = (mx >> 4) as isize;
    let mut src_off = y * src_stride as isize + x * P::BYTES as isize;
    let mx = mx & 15;
    let my = my & 15;
    let refbw_m1 = (((bw as i32 - 1) * i32::from(step[0])) + mx) >> 4;
    let refbh_m1 = (((bh as i32 - 1) * i32::from(step[1])) + my) >> 4;
    // FIXME bilinear filter only needs 0/1 pixels, not 3/4
    // we use +7 because the last 7 pixels of each sbrow can be changed in
    // the longest loopfilter of the next sbrow
    let th = (y + refbh_m1 as isize + 4 + 7) >> 6;
    ff_progress_frame_await(ref_frame, th.max(0) as i32);
    // The arm/aarch64 _hv filters read one more row than what actually is
    // needed, so switch to emulated edge one pixel sooner vertically
    // (y + 5 >= h - refbh_m1) than horizontally (x + 4 >= w - refbw_m1).
    let emu = x < 3
        || y < 3
        || x + 4 >= pic_w as isize - refbw_m1 as isize
        || y + 5 >= pic_h as isize - refbh_m1 as isize;
    if emu {
        let bw_emu = refbw_m1 + 8;
        let bh_emu = refbh_m1 + 8;
        let sx = (x - 3) as i32;
        let sy = (y - 3) as i32;
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src,
            288,
            src_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        src_off = 3 * 288 + 3 * P::BYTES as isize;
        let src_stride = 288usize;
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst,
            dst_stride,
            &td.edge_emu_buffer,
            src_off,
            src_stride,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
    } else {
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst,
            dst_stride,
            src,
            src_off,
            src_stride,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
    }
}

/// `mc_chroma_scaled()`.  `cur_w`/`cur_h` are the current-frame dimensions.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_scaled<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_stride: usize,
    src_u: &[u8],
    src_u_stride: usize,
    src_v: &[u8],
    src_v_stride: usize,
    ref_frame: &ProgressFrame,
    y: isize,
    x: isize,
    in_mv: &Vp9Mv,
    px: isize,
    py: isize,
    pw: isize,
    ph: isize,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
    cur_w: i32,
    cur_h: i32,
    scale: &[u16; 2],
    step: &[u8; 2],
) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let ss_h = s.ss_h;
    let ss_v = s.ss_v;
    let (ref_w, ref_h) = {
        let r = ref_frame.f.borrow();
        (r.width, r.height)
    };
    if cur_w == ref_w && cur_h == ref_h {
        mc_chroma_unscaled::<P>(
            td, w, filter, avg, dst_u, dst_v, dst_stride, src_u, src_u_stride, src_v,
            src_v_stride, ref_frame, y, x, in_mv, bw, bh, pic_w, pic_h,
        );
        return;
    }
    let scale_mv = |n: i64, dim: usize| (n * i64::from(scale[dim])) >> 14;
    let mx: i32;
    let my: i32;
    if ss_h != 0 {
        // BUG https://code.google.com/p/webm/issues/detail?id=820
        let lo = -((x + pw - px + 4) * 16);
        let hi = (s.cols as isize * 4 - x + px + 3) * 16;
        let mvx = i32::from(in_mv.x).clamp(lo as i32, hi as i32) as i16;
        mx = (scale_mv(i64::from(mvx), 0)
            + (scale_mv((x * 16) as i64, 0) & !15)
            + (scale_mv((x * 32) as i64, 0) & 15)) as i32;
    } else {
        let lo = -((x + pw - px + 4) * 8);
        let hi = (s.cols as isize * 8 - x + px + 3) * 8;
        let mvx = i32::from(in_mv.x).clamp(lo as i32, hi as i32) as i16;
        mx = (scale_mv(i64::from(mvx) * 2, 0) + scale_mv((x * 16) as i64, 0)) as i32;
    }
    if ss_v != 0 {
        // BUG https://code.google.com/p/webm/issues/detail?id=820
        let lo = -((y + ph - py + 4) * 16);
        let hi = (s.rows as isize * 4 - y + py + 3) * 16;
        let mvy = i32::from(in_mv.y).clamp(lo as i32, hi as i32) as i16;
        my = (scale_mv(i64::from(mvy), 1)
            + (scale_mv((y * 16) as i64, 1) & !15)
            + (scale_mv((y * 32) as i64, 1) & 15)) as i32;
    } else {
        let lo = -((y + ph - py + 4) * 8);
        let hi = (s.rows as isize * 8 - y + py + 3) * 8;
        let mvy = i32::from(in_mv.y).clamp(lo as i32, hi as i32) as i16;
        my = (scale_mv(i64::from(mvy) * 2, 1) + scale_mv((y * 16) as i64, 1)) as i32;
    }
    let y = (my >> 4) as isize;
    let x = (mx >> 4) as isize;
    let src_u_off = y * src_u_stride as isize + x * P::BYTES as isize;
    let src_v_off = y * src_v_stride as isize + x * P::BYTES as isize;
    let mx = mx & 15;
    let my = my & 15;
    let refbw_m1 = (((bw as i32 - 1) * i32::from(step[0])) + mx) >> 4;
    let refbh_m1 = (((bh as i32 - 1) * i32::from(step[1])) + my) >> 4;
    // FIXME bilinear filter only needs 0/1 pixels, not 3/4
    // we use +7 because the last 7 pixels of each sbrow can be changed in
    // the longest loopfilter of the next sbrow
    let th = (y + refbh_m1 as isize + 4 + 7) >> (6 - ss_v as i32);
    ff_progress_frame_await(ref_frame, th.max(0) as i32);
    // The arm/aarch64 _hv filters read one more row than what actually is
    // needed, so switch to emulated edge one pixel sooner vertically
    // (y + 5 >= h - refbh_m1) than horizontally (x + 4 >= w - refbw_m1).
    let emu = x < 3
        || y < 3
        || x + 4 >= pic_w as isize - refbw_m1 as isize
        || y + 5 >= pic_h as isize - refbh_m1 as isize;
    if emu {
        let bw_emu = refbw_m1 + 8;
        let bh_emu = refbh_m1 + 8;
        let sx = (x - 3) as i32;
        let sy = (y - 3) as i32;
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src_u,
            288,
            src_u_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        let src_u_off_emu = 3 * 288 + 3 * P::BYTES as isize;
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_u,
            dst_stride,
            &td.edge_emu_buffer,
            src_u_off_emu,
            288,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src_v,
            288,
            src_v_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        let src_v_off_emu = 3 * 288 + 3 * P::BYTES as isize;
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_v,
            dst_stride,
            &td.edge_emu_buffer,
            src_v_off_emu,
            288,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
    } else {
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_u,
            dst_stride,
            src_u,
            src_u_off,
            src_u_stride,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_v,
            dst_stride,
            src_v,
            src_v_off,
            src_v_stride,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
    }
}

// ============================================================================
// mc_luma_dir / mc_chroma_dir macros (vp9recon.c, both SCALED instantiations)
// ============================================================================

/// `mc_luma_dir()` macro (both SCALED instantiations).
#[allow(clippy::too_many_arguments)]
fn mc_luma_dir<P: Pixel, const SCALED: bool>(
    td: &mut Vp9TileData<P>,
    cur_w: i32,
    cur_h: i32,
    w: usize,
    filter: usize,
    avg: bool,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    tref: &ProgressFrame,
    row: isize,
    col: isize,
    mv: &Vp9Mv,
    px: isize,
    py: isize,
    pw: isize,
    ph: isize,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
    ref_idx: usize,
) {
    if SCALED {
        let (scale, step) = {
            let s = td.s.borrow();
            (s.mvscale[ref_idx], s.mvstep[ref_idx])
        };
        mc_luma_scaled::<P>(
            td, w, filter, avg, dst, dst_stride, src, src_stride, tref, row, col, mv, px,
            py, pw, ph, bw, bh, pic_w, pic_h, cur_w, cur_h, &scale, &step,
        );
    } else {
        mc_luma_unscaled::<P>(
            td, w, filter, avg, dst, dst_stride, src, src_stride, tref, row, col, mv, bw,
            bh, pic_w, pic_h,
        );
    }
}

/// `mc_chroma_dir()` macro (both SCALED instantiations).
#[allow(clippy::too_many_arguments)]
fn mc_chroma_dir<P: Pixel, const SCALED: bool>(
    td: &mut Vp9TileData<P>,
    cur_w: i32,
    cur_h: i32,
    w: usize,
    filter: usize,
    avg: bool,
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_stride: usize,
    src_u: &[u8],
    src_u_stride: usize,
    src_v: &[u8],
    src_v_stride: usize,
    tref: &ProgressFrame,
    row: isize,
    col: isize,
    mv: &Vp9Mv,
    px: isize,
    py: isize,
    pw: isize,
    ph: isize,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
    ref_idx: usize,
) {
    if SCALED {
        let (scale, step) = {
            let s = td.s.borrow();
            (s.mvscale[ref_idx], s.mvstep[ref_idx])
        };
        mc_chroma_scaled::<P>(
            td, w, filter, avg, dst_u, dst_v, dst_stride, src_u, src_u_stride, src_v,
            src_v_stride, tref, row, col, mv, px, py, pw, ph, bw, bh, pic_w, pic_h, cur_w,
            cur_h, &scale, &step,
        );
    } else {
        mc_chroma_unscaled::<P>(
            td, w, filter, avg, dst_u, dst_v, dst_stride, src_u, src_u_stride, src_v,
            src_v_stride, tref, row, col, mv, bw, bh, pic_w, pic_h,
        );
    }
}

// ============================================================================
// inter_pred (vp9_mc_template.c, both SCALED instantiations)
// ============================================================================

/// The `vp9_mc_template.c` body.  `SCALED` selects the `SCALED == 1`
/// instantiation (`inter_pred_scaled_*bpp`) vs `SCALED == 0`
/// (`inter_pred_*bpp`).
#[allow(clippy::too_many_arguments)]
fn inter_pred<P: Pixel, const SCALED: bool>(td: &mut Vp9TileData<P>) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let b = td.b;
    let row = td.row;
    let col = td.col;
    let ls_y = td.y_stride;
    let ls_uv = td.uv_stride;
    let ss_h = s.ss_h;
    let ss_v = s.ss_v;

    let tref1 = s.refs[s.refidx[b.ref_[0] as usize] as usize].clone();
    let ref1_rc = tref1.f.clone();
    let ref1 = ref1_rc.borrow();
    let mut w1 = ref1.width;
    let mut h1 = ref1.height;
    let tref2 = if b.comp != 0 {
        Some(s.refs[s.refidx[b.ref_[1] as usize] as usize].clone())
    } else {
        None
    };
    let ref2_rc = tref2.as_ref().map(|t| t.f.clone());
    let ref2 = ref2_rc.as_ref().map(|r| r.borrow());
    let mut w2 = ref2.as_ref().map(|r| r.width).unwrap_or(0);
    let mut h2 = ref2.as_ref().map(|r| r.height).unwrap_or(0);

    // Current-frame dimensions (the C scaled helpers re-read
    // s->s.frames[CUR_FRAME].tf.f->width/height; captured here so the frame
    // RefCell is not re-borrowed while the dst slices are alive).
    let (cur_w, cur_h) = {
        let c = s.frames[CUR_FRAME].tf.f.borrow();
        (c.width, c.height)
    };

    let cur_rc = s.frames[CUR_FRAME].tf.f.clone();
    let mut cur = cur_rc.borrow_mut();
    // `td.dst_off[]` holds absolute byte offsets (the C `uint8_t *dst[3]`).
    let (d0, rest) = cur.data.split_at_mut(1);
    let (d1, d2) = rest.split_at_mut(1);
    let dst0 = &mut d0[0][td.dst_off[0]..];
    let dst1 = &mut d1[0][td.dst_off[1]..];
    let dst2 = &mut d2[0][td.dst_off[2]..];

    let r0 = plane_origin::<P>(&ref1, 0);
    let ro1 = plane_origin::<P>(&ref1, 1);
    let ro2 = plane_origin::<P>(&ref1, 2);
    let src0 = &ref1.data[0][r0..];
    let src1 = &ref1.data[1][ro1..];
    let src2 = &ref1.data[2][ro2..];
    let (src2_0, src2_1, src2_2) = if let Some(rb) = ref2.as_ref() {
        let o0 = plane_origin::<P>(rb, 0);
        let o1 = plane_origin::<P>(rb, 1);
        let o2 = plane_origin::<P>(rb, 2);
        (
            &rb.data[0][o0..],
            &rb.data[1][o1..],
            &rb.data[2][o2..],
        )
    } else {
        (src0, src1, src2)
    };
    let ls0 = ref1.linesize[0];
    let ls1 = ref1.linesize[1];
    let ls2 = ref1.linesize[2];
    let (ls2_0, ls2_1, ls2_2) = if let Some(rb) = ref2.as_ref() {
        (rb.linesize[0], rb.linesize[1], rb.linesize[2])
    } else {
        (ls0, ls1, ls2)
    };

    // ---- luma + chroma for ref1 (and ref2 when compound) ----
    //
    // The C macro `mc_luma_dir(td, mc[W][filter][avg], ...)` selects the
    // width W (0=64, 1=32, 2=16, 3=8, 4=4), the filter and put/avg; the
    // trailing `i` selects `mvscale/mvstep[b->ref[i]]` in the scaled case.
    if b.bs > BS_8x8 {
        let mut uvmv;
        // `#if SCALED == 0` guards the BS_8x4 / BS_4x8 special cases; for
        // SCALED == 1 every bs > BS_8x8 block takes the 4x4 decomposition.
        if !SCALED && b.bs == BS_8x4 {
            // ---- BS_8x4 ----
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, 8, b.filter, false, dst0, ls_y, src0, ls0, &tref1,
                (row << 3) as isize, (col << 3) as isize, &b.mv[0][0], 0, 0, 0, 0,
                8, 4, w1 as usize, h1 as usize, 0,
            );
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, 8, b.filter, false, &mut dst0[4 * ls_y..], ls_y, src0, ls0, &tref1,
                ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][0], 0, 0, 0, 0,
                8, 4, w1 as usize, h1 as usize, 0,
            );
            w1 = (w1 + ss_h as i32) >> ss_h;
            if ss_v != 0 {
                h1 = (h1 + 1) >> 1;
                uvmv = rounded_div_mv2(&b.mv[0][0], &b.mv[2][0]);
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 8 >> ss_h, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 2) as isize, (col << (3 - ss_h)) as isize, &uvmv,
                    0, 0, 0, 0, 8 >> ss_h, 4, w1 as usize, h1 as usize, 0,
                );
            } else {
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 8 >> ss_h, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 3) as isize, (col << (3 - ss_h)) as isize, &b.mv[0][0],
                    0, 0, 0, 0, 8 >> ss_h, 4, w1 as usize, h1 as usize, 0,
                );
                // BUG for 4:2:2 bs=8x4, libvpx uses the wrong block index
                // to get the motion vector for the bottom 4x4 block
                // https://code.google.com/p/webm/issues/detail?id=993
                uvmv = if ss_h == 0 {
                    b.mv[2][0]
                } else {
                    rounded_div_mv2(&b.mv[0][0], &b.mv[2][0])
                };
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 8 >> ss_h, b.filter, false,
                    &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    ((row << 3) + 4) as isize, (col << (3 - ss_h)) as isize, &uvmv,
                    0, 0, 0, 0, 8 >> ss_h, 4, w1 as usize, h1 as usize, 0,
                );
            }
            if b.comp != 0 {
                mc_luma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 8, b.filter, true, dst0, ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, (col << 3) as isize, &b.mv[0][1], 0, 0, 0, 0,
                    8, 4, w2 as usize, h2 as usize, 1,
                );
                mc_luma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 8, b.filter, true, &mut dst0[4 * ls_y..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][1], 0, 0, 0, 0,
                    8, 4, w2 as usize, h2 as usize, 1,
                );
                w2 = (w2 + ss_h as i32) >> ss_h;
                if ss_v != 0 {
                    h2 = (h2 + 1) >> 1;
                    uvmv = rounded_div_mv2(&b.mv[0][1], &b.mv[2][1]);
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 8 >> ss_h, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 2) as isize, (col << (3 - ss_h)) as isize, &uvmv,
                        0, 0, 0, 0, 8 >> ss_h, 4, w2 as usize, h2 as usize, 1,
                    );
                } else {
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 8 >> ss_h, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 3) as isize, (col << (3 - ss_h)) as isize, &b.mv[0][1],
                        0, 0, 0, 0, 8 >> ss_h, 4, w2 as usize, h2 as usize, 1,
                    );
                    uvmv = if ss_h == 0 {
                        b.mv[2][1]
                    } else {
                        rounded_div_mv2(&b.mv[0][1], &b.mv[2][1])
                    };
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 8 >> ss_h, b.filter, true,
                        &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        ((row << 3) + 4) as isize, (col << (3 - ss_h)) as isize, &uvmv,
                        0, 0, 0, 0, 8 >> ss_h, 4, w2 as usize, h2 as usize, 1,
                    );
                }
            }
        } else if !SCALED && b.bs == BS_4x8 {
            // ---- BS_4x8 ----
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, 4, b.filter, false, dst0, ls_y, src0, ls0, &tref1,
                (row << 3) as isize, (col << 3) as isize, &b.mv[0][0], 0, 0, 0, 0,
                4, 8, w1 as usize, h1 as usize, 0,
            );
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, 4, b.filter, false, &mut dst0[4 * P::BYTES..], ls_y, src0, ls0, &tref1,
                (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][0], 0, 0, 0, 0,
                4, 8, w1 as usize, h1 as usize, 0,
            );
            h1 = (h1 + ss_v as i32) >> ss_v;
            if ss_h != 0 {
                w1 = (w1 + 1) >> 1;
                uvmv = rounded_div_mv2(&b.mv[0][0], &b.mv[1][0]);
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << (3 - ss_v)) as isize, (col << 2) as isize, &uvmv,
                    0, 0, 0, 0, 4, 8 >> ss_v, w1 as usize, h1 as usize, 0,
                );
            } else {
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << (3 - ss_v)) as isize, (col << 3) as isize, &b.mv[0][0],
                    0, 0, 0, 0, 4, 8 >> ss_v, w1 as usize, h1 as usize, 0,
                );
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false,
                    &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << (3 - ss_v)) as isize, ((col << 3) + 4) as isize, &b.mv[1][0],
                    0, 0, 0, 0, 4, 8 >> ss_v, w1 as usize, h1 as usize, 0,
                );
            }
            if b.comp != 0 {
                mc_luma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, true, dst0, ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, (col << 3) as isize, &b.mv[0][1], 0, 0, 0, 0,
                    4, 8, w2 as usize, h2 as usize, 1,
                );
                mc_luma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, true, &mut dst0[4 * P::BYTES..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][1], 0, 0, 0, 0,
                    4, 8, w2 as usize, h2 as usize, 1,
                );
                h2 = (h2 + ss_v as i32) >> ss_v;
                if ss_h != 0 {
                    w2 = (w2 + 1) >> 1;
                    uvmv = rounded_div_mv2(&b.mv[0][1], &b.mv[1][1]);
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << (3 - ss_v)) as isize, (col << 2) as isize, &uvmv,
                        0, 0, 0, 0, 4, 8 >> ss_v, w2 as usize, h2 as usize, 1,
                    );
                } else {
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << (3 - ss_v)) as isize, (col << 3) as isize, &b.mv[0][1],
                        0, 0, 0, 0, 4, 8 >> ss_v, w2 as usize, h2 as usize, 1,
                    );
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true,
                        &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << (3 - ss_v)) as isize, ((col << 3) + 4) as isize, &b.mv[1][1],
                        0, 0, 0, 0, 4, 8 >> ss_v, w2 as usize, h2 as usize, 1,
                    );
                }
            }
        } else {
            // ---- BS_4x4 (for SCALED == 0 the `else` of the chain, i.e.
            // bs == BS_4x4; for SCALED == 1 always taken) ----
            if !SCALED {
                debug_assert_eq!(b.bs, BS_4x4);
            }
            // FIXME if two horizontally adjacent blocks have the same MV,
            // do a w8 instead of a w4 call
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, 4, b.filter, false, dst0, ls_y, src0, ls0, &tref1,
                (row << 3) as isize, (col << 3) as isize, &b.mv[0][0],
                0, 0, 8, 8, 4, 4, w1 as usize, h1 as usize, 0,
            );
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, 4, b.filter, false, &mut dst0[4 * P::BYTES..], ls_y, src0, ls0, &tref1,
                (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][0],
                4, 0, 8, 8, 4, 4, w1 as usize, h1 as usize, 0,
            );
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, 4, b.filter, false, &mut dst0[4 * ls_y..], ls_y, src0, ls0, &tref1,
                ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][0],
                0, 4, 8, 8, 4, 4, w1 as usize, h1 as usize, 0,
            );
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, 4, b.filter, false, &mut dst0[4 * ls_y + 4 * P::BYTES..], ls_y, src0, ls0, &tref1,
                ((row << 3) + 4) as isize, ((col << 3) + 4) as isize, &b.mv[3][0],
                4, 4, 8, 8, 4, 4, w1 as usize, h1 as usize, 0,
            );
            if ss_v != 0 {
                h1 = (h1 + 1) >> 1;
                if ss_h != 0 {
                    w1 = (w1 + 1) >> 1;
                    uvmv = rounded_div_mv4(&b.mv[0][0], &b.mv[1][0], &b.mv[2][0], &b.mv[3][0]);
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, false, dst1, dst2, ls_uv,
                        src1, ls1, src2, ls2, &tref1,
                        (row << 2) as isize, (col << 2) as isize, &uvmv,
                        0, 0, 4, 4, 4, 4, w1 as usize, h1 as usize, 0,
                    );
                } else {
                    uvmv = rounded_div_mv2(&b.mv[0][0], &b.mv[2][0]);
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, false, dst1, dst2, ls_uv,
                        src1, ls1, src2, ls2, &tref1,
                        (row << 2) as isize, (col << 3) as isize, &uvmv,
                        0, 0, 8, 4, 4, 4, w1 as usize, h1 as usize, 0,
                    );
                    uvmv = rounded_div_mv2(&b.mv[1][0], &b.mv[3][0]);
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, false,
                        &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                        src1, ls1, src2, ls2, &tref1,
                        (row << 2) as isize, ((col << 3) + 4) as isize, &uvmv,
                        4, 0, 8, 4, 4, 4, w1 as usize, h1 as usize, 0,
                    );
                }
            } else if ss_h != 0 {
                w1 = (w1 + 1) >> 1;
                uvmv = rounded_div_mv2(&b.mv[0][0], &b.mv[1][0]);
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 3) as isize, (col << 2) as isize, &uvmv,
                    0, 0, 4, 8, 4, 4, w1 as usize, h1 as usize, 0,
                );
                // BUG libvpx uses wrong block index for 4:2:2 bs=4x4
                // bottom block
                // https://code.google.com/p/webm/issues/detail?id=993
                uvmv = rounded_div_mv2(&b.mv[1][0], &b.mv[2][0]);
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false,
                    &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    ((row << 3) + 4) as isize, (col << 2) as isize, &uvmv,
                    0, 4, 4, 8, 4, 4, w1 as usize, h1 as usize, 0,
                );
            } else {
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 3) as isize, (col << 3) as isize, &b.mv[0][0],
                    0, 0, 8, 8, 4, 4, w1 as usize, h1 as usize, 0,
                );
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false,
                    &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][0],
                    4, 0, 8, 8, 4, 4, w1 as usize, h1 as usize, 0,
                );
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false,
                    &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][0],
                    0, 4, 8, 8, 4, 4, w1 as usize, h1 as usize, 0,
                );
                mc_chroma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, false,
                    &mut dst1[4 * ls_uv + 4 * P::BYTES..], &mut dst2[4 * ls_uv + 4 * P::BYTES..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    ((row << 3) + 4) as isize, ((col << 3) + 4) as isize, &b.mv[3][0],
                    4, 4, 8, 8, 4, 4, w1 as usize, h1 as usize, 0,
                );
            }
            if b.comp != 0 {
                mc_luma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, true, dst0, ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, (col << 3) as isize, &b.mv[0][1],
                    0, 0, 8, 8, 4, 4, w2 as usize, h2 as usize, 1,
                );
                mc_luma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, true, &mut dst0[4 * P::BYTES..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][1],
                    4, 0, 8, 8, 4, 4, w2 as usize, h2 as usize, 1,
                );
                mc_luma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, true, &mut dst0[4 * ls_y..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][1],
                    0, 4, 8, 8, 4, 4, w2 as usize, h2 as usize, 1,
                );
                mc_luma_dir::<P, SCALED>(
                    td, cur_w, cur_h, 4, b.filter, true, &mut dst0[4 * ls_y + 4 * P::BYTES..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    ((row << 3) + 4) as isize, ((col << 3) + 4) as isize, &b.mv[3][1],
                    4, 4, 8, 8, 4, 4, w2 as usize, h2 as usize, 1,
                );
                if ss_v != 0 {
                    h2 = (h2 + 1) >> 1;
                    if ss_h != 0 {
                        w2 = (w2 + 1) >> 1;
                        uvmv = rounded_div_mv4(&b.mv[0][1], &b.mv[1][1], &b.mv[2][1], &b.mv[3][1]);
                        mc_chroma_dir::<P, SCALED>(
                            td, cur_w, cur_h, 4, b.filter, true, dst1, dst2, ls_uv,
                            src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                            (row << 2) as isize, (col << 2) as isize, &uvmv,
                            0, 0, 4, 4, 4, 4, w2 as usize, h2 as usize, 1,
                        );
                    } else {
                        uvmv = rounded_div_mv2(&b.mv[0][1], &b.mv[2][1]);
                        mc_chroma_dir::<P, SCALED>(
                            td, cur_w, cur_h, 4, b.filter, true, dst1, dst2, ls_uv,
                            src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                            (row << 2) as isize, (col << 3) as isize, &uvmv,
                            0, 0, 8, 4, 4, 4, w2 as usize, h2 as usize, 1,
                        );
                        uvmv = rounded_div_mv2(&b.mv[1][1], &b.mv[3][1]);
                        mc_chroma_dir::<P, SCALED>(
                            td, cur_w, cur_h, 4, b.filter, true,
                            &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                            src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                            (row << 2) as isize, ((col << 3) + 4) as isize, &uvmv,
                            4, 0, 8, 4, 4, 4, w2 as usize, h2 as usize, 1,
                        );
                    }
                } else if ss_h != 0 {
                    w2 = (w2 + 1) >> 1;
                    uvmv = rounded_div_mv2(&b.mv[0][1], &b.mv[1][1]);
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 3) as isize, (col << 2) as isize, &uvmv,
                        0, 0, 4, 8, 4, 4, w2 as usize, h2 as usize, 1,
                    );
                    // BUG libvpx uses wrong block index for 4:2:2 bs=4x4
                    // bottom block
                    // https://code.google.com/p/webm/issues/detail?id=993
                    uvmv = rounded_div_mv2(&b.mv[1][1], &b.mv[2][1]);
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true,
                        &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        ((row << 3) + 4) as isize, (col << 2) as isize, &uvmv,
                        0, 4, 4, 8, 4, 4, w2 as usize, h2 as usize, 1,
                    );
                } else {
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 3) as isize, (col << 3) as isize, &b.mv[0][1],
                        0, 0, 8, 8, 4, 4, w2 as usize, h2 as usize, 1,
                    );
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true,
                        &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][1],
                        4, 0, 8, 8, 4, 4, w2 as usize, h2 as usize, 1,
                    );
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true,
                        &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][1],
                        0, 4, 8, 8, 4, 4, w2 as usize, h2 as usize, 1,
                    );
                    mc_chroma_dir::<P, SCALED>(
                        td, cur_w, cur_h, 4, b.filter, true,
                        &mut dst1[4 * ls_uv + 4 * P::BYTES..], &mut dst2[4 * ls_uv + 4 * P::BYTES..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        ((row << 3) + 4) as isize, ((col << 3) + 4) as isize, &b.mv[3][1],
                        4, 4, 8, 8, 4, 4, w2 as usize, h2 as usize, 1,
                    );
                }
            }
        }
    } else {
        // ---- bs <= BS_8x8 ----
        let bwl = BWLOG_TAB[0][b.bs] as usize;
        let bw = usize::from(BWH_TAB[0][b.bs][0]) * 4;
        let bh = usize::from(BWH_TAB[0][b.bs][1]) * 4;
        let uvbw = usize::from(BWH_TAB[ss_h as usize][b.bs][0]) * 4;
        let uvbh = usize::from(BWH_TAB[ss_v as usize][b.bs][1]) * 4;

        mc_luma_dir::<P, SCALED>(
            td, cur_w, cur_h, mc_width(bwl), b.filter, false, dst0, ls_y, src0, ls0, &tref1,
            (row << 3) as isize, (col << 3) as isize, &b.mv[0][0],
            0, 0, bw as isize, bh as isize, bw, bh, w1 as usize, h1 as usize, 0,
        );
        w1 = (w1 + ss_h as i32) >> ss_h;
        h1 = (h1 + ss_v as i32) >> ss_v;
        mc_chroma_dir::<P, SCALED>(
            td, cur_w, cur_h, mc_width(bwl + ss_h as usize), b.filter, false, dst1, dst2, ls_uv,
            src1, ls1, src2, ls2, &tref1,
            (row << (3 - ss_v)) as isize, (col << (3 - ss_h)) as isize, &b.mv[0][0],
            0, 0, uvbw as isize, uvbh as isize, uvbw, uvbh, w1 as usize, h1 as usize, 0,
        );

        if b.comp != 0 {
            mc_luma_dir::<P, SCALED>(
                td, cur_w, cur_h, mc_width(bwl), b.filter, true, dst0, ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                (row << 3) as isize, (col << 3) as isize, &b.mv[0][1],
                0, 0, bw as isize, bh as isize, bw, bh, w2 as usize, h2 as usize, 1,
            );
            w2 = (w2 + ss_h as i32) >> ss_h;
            h2 = (h2 + ss_v as i32) >> ss_v;
            mc_chroma_dir::<P, SCALED>(
                td, cur_w, cur_h, mc_width(bwl + ss_h as usize), b.filter, true, dst1, dst2, ls_uv,
                src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                (row << (3 - ss_v)) as isize, (col << (3 - ss_h)) as isize, &b.mv[0][1],
                0, 0, uvbw as isize, uvbh as isize, uvbw, uvbh, w2 as usize, h2 as usize, 1,
            );
        }
    }
}

/// `ff_vp9_inter_pred_8bpp()` (`SCALED == 0`, `BYTES_PER_PIXEL == 1`).
pub fn inter_pred_8bpp(td: &mut Vp9TileData<u8>) {
    inter_pred::<u8, false>(td);
}

/// `ff_vp9_inter_pred_16bpp()` (`SCALED == 0`, `BYTES_PER_PIXEL == 2`).
pub fn inter_pred_16bpp(td: &mut Vp9TileData<u16>) {
    inter_pred::<u16, false>(td);
}

/// `ff_vp9_inter_pred_scaled_8bpp()` (`SCALED == 1`, `BYTES_PER_PIXEL == 1`).
pub fn inter_pred_scaled_8bpp(td: &mut Vp9TileData<u8>) {
    inter_pred::<u8, true>(td);
}

/// `ff_vp9_inter_pred_scaled_16bpp()` (`SCALED == 1`, `BYTES_PER_PIXEL == 2`).
pub fn inter_pred_scaled_16bpp(td: &mut Vp9TileData<u16>) {
    inter_pred::<u16, true>(td);
}

// ============================================================================
// Unit tests (self-contained KATs; the full oracle suite lives in
// tests/oracle_video_vp9_mc_template.rs)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn m(x: i16, y: i16) -> Vp9Mv {
        Vp9Mv { x, y }
    }

    /// `ROUNDED_DIV(a, 2)` round-half-away-from-zero, including negatives.
    #[test]
    fn rounded_div_mv2_kat() {
        assert_eq!(rounded_div_mv2(&m(4, 6), &m(2, 0)), m(3, 3));
        assert_eq!(rounded_div_mv2(&m(3, 5), &m(2, 2)), m(3, 4));
        assert_eq!(rounded_div_mv2(&m(-4, -6), &m(-2, 0)), m(-3, -3));
        // odd negatives: (-1-1)/2 = -1, (-3-1)/2 = -2
        assert_eq!(rounded_div_mv2(&m(-1, -3), &m(0, 0)), m(-1, -2));
        assert_eq!(rounded_div_mv2(&m(1, 3), &m(0, 0)), m(1, 2));
        // extremes stay exact in i16 (65534/2 = 32767, -65536/2 = -32768)
        assert_eq!(
            rounded_div_mv2(&m(32767, -32768), &m(32767, -32768)),
            m(32767, -32768)
        );
    }

    /// `ROUNDED_DIV(a, 4)` round-half-away-from-zero.
    #[test]
    fn rounded_div_mv4_kat() {
        assert_eq!(
            rounded_div_mv4(&m(4, 8), &m(4, 8), &m(4, 8), &m(4, 8)),
            m(4, 8)
        );
        assert_eq!(
            rounded_div_mv4(&m(1, 2), &m(1, 2), &m(1, 2), &m(1, 2)),
            m(1, 2)
        ); // (4+2)/4 = 1
        assert_eq!(
            rounded_div_mv4(&m(3, 3), &m(3, 3), &m(3, 3), &m(3, 3)),
            m(3, 3)
        ); // (12+2)/4 = 3
        assert_eq!(
            rounded_div_mv4(&m(-1, -1), &m(-1, -1), &m(-1, -1), &m(-1, -1)),
            m(-1, -1)
        ); // (-4-2)/4 = -1
        assert_eq!(
            rounded_div_mv4(&m(10, -10), &m(-6, 6), &m(2, -2), &m(-2, 2)),
            m(1, -1)
        );
    }

    /// `mc_width(bwl) = 64 >> bwl` (the C hsize index -> pixel width).
    #[test]
    fn mc_width_kat() {
        assert_eq!(mc_width(0), 64);
        assert_eq!(mc_width(1), 32);
        assert_eq!(mc_width(2), 16);
        assert_eq!(mc_width(3), 8);
        assert_eq!(mc_width(4), 4);
    }

    /// `bwlog_tab` (the function-local static in the C file).
    #[test]
    fn bwlog_tab_kat() {
        assert_eq!(BWLOG_TAB[0], [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4]);
        assert_eq!(BWLOG_TAB[1], [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4]);
        // BS_8x4 (10) -> bwl 3 (8-wide), BS_4x4 (12) -> bwl 4 (4-wide).
        assert_eq!(BWLOG_TAB[0][BS_8x4], 3);
        assert_eq!(BWLOG_TAB[0][BS_4x4], 4);
    }

    /// `plane_origin` is u8/u16 correct (the `AvFrame::off()` u8-only trap).
    #[test]
    fn plane_origin_kat() {
        let f = AvFrame {
            width: 16,
            height: 16,
            data: [vec![0u8; 16 * 16], vec![0u8; 16 * 16], vec![0u8; 16 * 16]],
            linesize: [16, 16, 16],
        };
        // u8: M*linesize + M*1 = 64*16 + 64 = 1088.
        assert_eq!(plane_origin::<u8>(&f, 0), 64 * 16 + 64);
        // u16: M*linesize + M*2 = 64*16 + 128 = 1152 (AvFrame::off would give 1088).
        assert_eq!(plane_origin::<u16>(&f, 0), 64 * 16 + 128);
    }
}
