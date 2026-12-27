//! VC-1 / WMV3 loop filter — clean-room 1:1 Rust port of FFmpeg release/9.1
//! `libavcodec/vc1_loopfilter.c`, plus the scalar `libavcodec/vc1dsp.c`
//! kernels it dispatches through `VC1DSPContext`:
//!
//! * `vc1_v_s_overlap` / `vc1_h_s_overlap` — coefficient-domain overlap
//!   smoothing (`ff_vc1_i_overlap_filter`, `ff_vc1_p_overlap_filter`).
//! * `vc1_v_loop_filter4/8/16`, `vc1_h_loop_filter4/8/16` — the in-loop
//!   deblocking kernels (`vc1_filter_line` + `vc1_loop_filter`).
//! * `ff_vc1_i_loop_filter`, `ff_vc1_p_loop_filter`,
//!   `ff_vc1_p_intfr_loop_filter`, `ff_vc1_b_intfi_loop_filter` — the four
//!   top-level deblocking drivers (I / P progressive / P interlaced-frame /
//!   B interlaced-field).
//!
//! ## Layout / pointer model
//!
//! The C file works on raw `uint8_t *` / `int16_t *` into an `AVFrame` plane
//! or into the `VC1Context.block` ring.  Rust has no pointer arithmetic, so:
//!
//! * A picture plane is a [`Plane`]: a `Vec<u8>` with a guard margin on every
//!   side (mirroring the padding FFmpeg's frame buffers provide) and the
//!   visible origin at [`Plane::origin`].  Every kernel takes the whole plane
//!   buffer plus the *byte index* of the C pointer; all reads/writes go
//!   through bounds-checked [`lf_ld`]/[`lf_st`] helpers, which are a safety
//!   net only — for valid inputs the guard margin makes every access
//!   in-bounds.
//! * The per-MB coefficient ring is [`Vc1LoopFilterContext::block`], a
//!   `Vec<[i16; 384]>`: one flat 6×64 block group per ring slot, matching the
//!   C `int16_t (*block)[6][64]`.  The overlap kernels index it with flat
//!   element offsets.  This matters for the interlaced-frame FIELDTX case:
//!   `vc1_h_s_overlap` is called with a stride of 16 elements, so its 8
//!   iterations touch `left[6..119]` — i.e. it deliberately reads/writes the
//!   *next* 64-element block inside the same 384-element group (the C code
//!   relies on the blocks being contiguous; see FFmpeg commit
//!   975a1a81 "fix overlap filter for frame interlaced pictures").  A flat
//!   group reproduces that bit-for-bit.
//! * The per-MB side-info arrays (`cbp`, `is_intra`, `luma_mv`, `mv_f`,
//!   `ttblk`, `mb_type`, the bitplanes) are [`Grid`]s: a flat `Vec` plus a
//!   base offset so the negative C indices (`&v->cbp[mb_x - 2*mb_stride - 1]`,
//!   `over_flags_plane[mb_pos - 1 - mb_stride]`, …) are representable.  The
//!   bases mirror the C allocations in `vc1_decode_init_alloc_tables`.
//!
//! ## Bit-exactness
//!
//! All arithmetic is the exact integer math of the C reference: wrapping
//! two's-complement shifts (`>>` on negative i32 is arithmetic, as in C),
//! `av_clip_uint8` saturating stores, and the `FFABS`/`FFMIN` sign tricks in
//! `vc1_filter_line`.  No floating point, no external crates, no `unsafe`
//! (the crate forbids it).
//!
//! ## Limits
//!
//! * Scalar C reference paths only; no SIMD kernels are ported here (the
//!   `rustmpeg-simd` crate owns the x86 `vc1dsp_loopfilter.asm` ports).
//! * `CONFIG_GRAY` is modelled as the compile-time constant `true` (FFmpeg
//!   always builds it on); `AV_CODEC_FLAG_GRAY` is a runtime context flag.
//! * The C `av_assert2`/`av_assert0` debug checks do not affect output and
//!   are intentionally not reproduced.
//! * The caller must provide planes with at least [`VC1_LF_MARGIN`] pixels
//!   of guard on every side and `dest[]` offsets consistent with
//!   [`Plane::mb_dest`]; the deblocking drivers read up to ~36 rows / ~36
//!   columns outside the current macroblock (into the guard) exactly like the
//!   C code reads into FFmpeg's `EDGE_WIDTH` frame padding.

#![allow(clippy::all, clippy::pedantic)]

// ============================================================================
// Constants (vc1.h, vc1_common.h, mpegutils.h, avcodec.h, config_components.h)
// ============================================================================

/// `CONFIG_GRAY` — FFmpeg always builds gray decoding on.
pub const CONFIG_GRAY: bool = true;

/// `AV_CODEC_FLAG_GRAY` (libavcodec/avcodec.h).
pub const AV_CODEC_FLAG_GRAY: i32 = 1 << 13;

/// `PROFILE_ADVANCED` (vc1_common.h enum Profile).
pub const PROFILE_ADVANCED: i32 = 3;

/// `CONDOVER_ALL` (vc1.h enum COTypes).
pub const CONDOVER_ALL: i32 = 1;

/// `ILACE_FRAME` (vc1.h enum FrameCodingMode).
pub const ILACE_FRAME: i32 = 1;

/// `ILACE_FIELD` (vc1.h enum FrameCodingMode).
pub const ILACE_FIELD: i32 = 2;

/// `TT_8X4` (vc1.h enum TransformTypes).
pub const TT_8X4: i32 = 3;

/// `TT_4X8` (vc1.h enum TransformTypes).
pub const TT_4X8: i32 = 6;

/// `TT_4X4` (vc1.h enum TransformTypes).
pub const TT_4X4: i32 = 7;

/// `LEFT_EDGE` (vc1_loopfilter.c).
pub const LEFT_EDGE: u32 = 1 << 0;
/// `RIGHT_EDGE` (vc1_loopfilter.c).
pub const RIGHT_EDGE: u32 = 1 << 1;
/// `TOP_EDGE` (vc1_loopfilter.c).
pub const TOP_EDGE: u32 = 1 << 2;
/// `BOTTOM_EDGE` (vc1_loopfilter.c).
pub const BOTTOM_EDGE: u32 = 1 << 3;

/// Guard margin (in pixels) the caller must provide around every plane.
///
/// The deblocking drivers read up to ~36 rows above / ~36 columns left of the
/// current macroblock (the C code reads into FFmpeg's `EDGE_WIDTH` frame
/// padding); 64 is comfortably above the worst case.
pub const VC1_LF_MARGIN: usize = 64;

// ============================================================================
// Grid — flat array with a base offset (negative C indices)
// ============================================================================

/// A flat array addressed by the C `block_index[]` / `mb_pos` layout, with a
/// base offset so negative C indices are representable.  Mirrors the private
/// `Grid<T>` used by the crate's `vc1` decoder module.
#[derive(Clone)]
pub struct Grid<T: Copy + Default> {
    pub data: Vec<T>,
    pub base: i64,
}

impl<T: Copy + Default> Grid<T> {
    pub fn new(size: usize, base: i64) -> Self {
        Self {
            data: vec![T::default(); size],
            base,
        }
    }
    pub fn from_vec(data: Vec<T>, base: i64) -> Self {
        Self { data, base }
    }
    #[inline]
    pub fn at(&self, i: i64) -> T {
        self.data[(i + self.base) as usize]
    }
    #[inline]
    pub fn set(&mut self, i: i64, v: T) {
        self.data[(i + self.base) as usize] = v;
    }
    #[inline]
    pub fn get_mut(&mut self, i: i64) -> &mut T {
        &mut self.data[(i + self.base) as usize]
    }
    pub fn fill(&mut self, v: T) {
        self.data.fill(v);
    }
    pub fn len(&self) -> usize {
        self.data.len()
    }
}

// ============================================================================
// Plane / Vc1Frame
// ============================================================================

/// A picture plane: a `Vec<u8>` with a guard margin on every side and the
/// visible origin at [`Plane::origin`].  All filter kernels take the whole
/// buffer plus a byte index (the C pointer value).
#[derive(Clone)]
pub struct Plane {
    pub data: Vec<u8>,
    pub stride: isize,
    pub w: usize,
    pub h: usize,
    pub margin: usize,
}

impl Plane {
    pub fn new(w: usize, h: usize, margin: usize) -> Self {
        let stride = (w + 2 * margin) as isize;
        Self {
            data: vec![0u8; stride as usize * (h + 2 * margin)],
            stride,
            w,
            h,
            margin,
        }
    }
    /// Byte index of the visible top-left pixel (C `f->data[p]`).
    pub fn origin(&self) -> isize {
        self.margin as isize * self.stride + self.margin as isize
    }
    /// Byte index of macroblock (`mb_x`, `mb_y`) of size `mb_size`×`mb_size`
    /// (C `s->dest[p]` for the current MB).
    pub fn mb_dest(&self, mb_x: i32, mb_y: i32, mb_size: i32) -> isize {
        self.origin() + (mb_y * mb_size) as isize * self.stride + (mb_x * mb_size) as isize
    }
}

/// The three picture planes the deblocking drivers write.
#[derive(Clone)]
pub struct Vc1Frame {
    pub y: Plane,
    pub u: Plane,
    pub v: Plane,
}

impl Vc1Frame {
    /// Plane for block index `i` (0..=3 luma, 4 U, 5 V).
    fn plane(&mut self, i: i32) -> &mut Plane {
        match i {
            0..=3 => &mut self.y,
            4 => &mut self.u,
            _ => &mut self.v,
        }
    }
}

// ============================================================================
// Vc1LoopFilterContext — the subset of VC1Context + MpegEncContext that
// vc1_loopfilter.c reads/writes.
// ============================================================================

/// The subset of `VC1Context` (vc1.h) and `MpegEncContext` (mpegvideo.h) that
/// `vc1_loopfilter.c` touches.  Field names and semantics match the C structs;
/// the per-MB arrays are [`Grid`]s so the C code's negative indices work.
#[derive(Clone)]
pub struct Vc1LoopFilterContext {
    // ---- MpegEncContext subset ----
    pub mb_x: i32,
    pub mb_y: i32,
    pub mb_stride: i32,
    pub mb_width: i32,
    pub mb_height: i32,
    pub linesize: isize,
    pub uvlinesize: isize,
    /// C `s->dest[0..3]`: byte index of the current MB in each plane.
    pub dest: [isize; 3],
    pub first_slice_line: bool,
    pub start_mb_y: i32,
    pub end_mb_y: i32,
    pub block_index: [i32; 6],
    pub block_wrap: [i32; 6],
    pub b8_stride: i32,
    /// C `s->avctx->flags` (only `AV_CODEC_FLAG_GRAY` is inspected).
    pub avctx_flags: i32,
    /// C `s->cur_pic.motion_val[0]` (base `b8_stride + 1`).
    pub cur_pic_motion_val: Grid<[i16; 2]>,

    // ---- VC1Context subset ----
    pub pq: i32,
    pub profile: i32,
    pub condover: i32,
    pub fcm: i32,
    /// C `v->over_flags_plane` (base `mb_stride`, one guard row above).
    pub over_flags_plane: Grid<u8>,
    /// C `v->fieldtx_plane` (base `mb_stride`, one guard row above).
    pub fieldtx_plane: Grid<u8>,
    /// C `v->block` ring: one flat 6×64 block group per slot.
    pub block: Vec<[i16; 384]>,
    pub topleft_blk_idx: usize,
    pub top_blk_idx: usize,
    pub left_blk_idx: usize,
    pub cur_blk_idx: usize,
    /// C `v->mb_type` (base `b8_stride + 1`).
    pub mb_type: Grid<u8>,
    /// C `v->cbp` (base `2*mb_stride`).
    pub cbp: Grid<u32>,
    /// C `v->is_intra` (base `2*mb_stride`).
    pub is_intra: Grid<u8>,
    /// C `v->luma_mv` (base `2*mb_stride`).
    pub luma_mv: Grid<[i16; 2]>,
    /// C `v->mv_f[0]` (base `b8_stride + 1`).
    pub mv_f: Grid<u8>,
    /// C `v->ttblk` (base `2*mb_stride`).
    pub ttblk: Grid<i32>,
    pub blocks_off: i64,
    pub mb_off: i64,
    pub end_mb_x: i32,
}

impl Vc1LoopFilterContext {
    /// `block_count` — `CONFIG_GRAY && (flags & AV_CODEC_FLAG_GRAY) ? 4 : 6`.
    #[inline]
    pub fn block_count(&self) -> i32 {
        if CONFIG_GRAY && (self.avctx_flags & AV_CODEC_FLAG_GRAY) != 0 {
            4
        } else {
            6
        }
    }
}

// ============================================================================
// vc1dsp.c scalar kernels
// ============================================================================

/// C `av_clip_uint8`.
#[inline]
fn clip_uint8(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// `dest + (block_num & 2) * 4 * linesize + (block_num & 1) * 8` — the
/// per-block destination offset used by every deblocking helper.
#[inline]
fn block_off(dest: isize, block_num: i32, linesize: isize) -> isize {
    dest + ((block_num & 2) * 4) as isize * linesize + ((block_num & 1) * 8) as isize
}

/// Bounds-checked plane read (safety net; valid inputs never hit the fallback).
#[inline]
fn lf_ld(buf: &[u8], i: isize) -> u8 {
    if i < 0 {
        return 0;
    }
    buf.get(i as usize).copied().unwrap_or(0)
}

/// Bounds-checked plane write (safety net; valid inputs never hit the fallback).
#[inline]
fn lf_st(buf: &mut [u8], i: isize, v: u8) {
    if i >= 0 {
        if let Some(p) = buf.get_mut(i as usize) {
            *p = v;
        }
    }
}

/// C `vc1_filter_line`: one line of the VC-1 deblocking decision.
///
/// `line_stride` is the distance between consecutive pixels along the line
/// (the row stride for vertical filters, 1 for horizontal ones); `p` is the
/// byte index of C's `src[0]`.  Returns C's `filt3` (1 = the other three
/// pixels of the group should be filtered).
fn filter_line(buf: &mut [u8], line_stride: isize, p: isize, pq: i32) -> i32 {
    let a0 = (2 * (lf_ld(buf, p - 2 * line_stride) as i32 - lf_ld(buf, p + line_stride) as i32)
        - 5 * (lf_ld(buf, p - line_stride) as i32 - lf_ld(buf, p) as i32)
        + 4)
        >> 3;
    let a0_sign = a0 >> 31; /* Store sign */
    let a0 = (a0 ^ a0_sign) - a0_sign; /* a0 = FFABS(a0) */
    if a0 < pq {
        let a1 = ((2 * (lf_ld(buf, p - 4 * line_stride) as i32 - lf_ld(buf, p - line_stride) as i32)
            - 5 * (lf_ld(buf, p - 3 * line_stride) as i32 - lf_ld(buf, p - 2 * line_stride) as i32)
            + 4)
            >> 3)
        .abs();
        let a2 = ((2 * (lf_ld(buf, p) as i32 - lf_ld(buf, p + 3 * line_stride) as i32)
            - 5 * (lf_ld(buf, p + line_stride) as i32 - lf_ld(buf, p + 2 * line_stride) as i32)
            + 4)
            >> 3)
        .abs();
        if a1 < a0 || a2 < a0 {
            let clip = lf_ld(buf, p - line_stride) as i32 - lf_ld(buf, p) as i32;
            let clip_sign = clip >> 31;
            let clip = ((clip ^ clip_sign) - clip_sign) >> 1;
            if clip != 0 {
                let a3 = a1.min(a2);
                let mut d = (5 * (a0 - a3)) >> 3;
                if a0_sign ^ clip_sign != 0 {
                    d = d.min(clip);
                    d = (d ^ clip_sign) - clip_sign; /* Restore sign */
                    let v0 = clip_uint8(lf_ld(buf, p - line_stride) as i32 - d);
                    let v1 = clip_uint8(lf_ld(buf, p) as i32 + d);
                    lf_st(buf, p - line_stride, v0);
                    lf_st(buf, p, v1);
                }
                return 1;
            }
        }
    }
    0
}

/// C `vc1_loop_filter`: `step` is the pixel step along the edge,
/// `line_stride` the distance between pixels of one filtered line, `src` the
/// byte index of C's `src[0]`.
fn vc1_loop_filter(
    buf: &mut [u8],
    step: isize,
    line_stride: isize,
    len: i32,
    mut src: isize,
    pq: i32,
) {
    let mut i = 0;
    while i < len {
        let filt3 = filter_line(buf, line_stride, src + 2 * step, pq);
        if filt3 != 0 {
            filter_line(buf, line_stride, src, pq);
            filter_line(buf, line_stride, src + step, pq);
            filter_line(buf, line_stride, src + 3 * step, pq);
        }
        src += step * 4;
        i += 4;
    }
}

/// `vc1_v_loop_filter4_c`: 4-column vertical edge.
pub fn vc1_v_loop_filter4(buf: &mut [u8], src: isize, stride: isize, pq: i32) {
    vc1_loop_filter(buf, 1, stride, 4, src, pq);
}
/// `vc1_h_loop_filter4_c`: 4-row horizontal edge.
pub fn vc1_h_loop_filter4(buf: &mut [u8], src: isize, stride: isize, pq: i32) {
    vc1_loop_filter(buf, stride, 1, 4, src, pq);
}
/// `vc1_v_loop_filter8_c`: 8-column vertical edge.
pub fn vc1_v_loop_filter8(buf: &mut [u8], src: isize, stride: isize, pq: i32) {
    vc1_loop_filter(buf, 1, stride, 8, src, pq);
}
/// `vc1_h_loop_filter8_c`: 8-row horizontal edge.
pub fn vc1_h_loop_filter8(buf: &mut [u8], src: isize, stride: isize, pq: i32) {
    vc1_loop_filter(buf, stride, 1, 8, src, pq);
}
/// `vc1_v_loop_filter16_c`: 16-column vertical edge.
pub fn vc1_v_loop_filter16(buf: &mut [u8], src: isize, stride: isize, pq: i32) {
    vc1_loop_filter(buf, 1, stride, 16, src, pq);
}
/// `vc1_h_loop_filter16_c`: 16-row horizontal edge.
pub fn vc1_h_loop_filter16(buf: &mut [u8], src: isize, stride: isize, pq: i32) {
    vc1_loop_filter(buf, stride, 1, 16, src, pq);
}

/// `vc1_v_s_overlap_c`: vertical (horizontal-edge) coefficient overlap.
///
/// `top` / `bottom` are the two 64-element blocks (C `int16_t *top`,
/// `int16_t *bottom`); the kernel touches `top[48..63]` and `bottom[0..15]`.
pub fn vc1_v_s_overlap(top: &mut [i16], bottom: &mut [i16]) {
    let mut rnd1 = 4;
    let mut rnd2 = 3;
    for i in 0..8 {
        let a = top[48 + i] as i32;
        let b = top[56 + i] as i32;
        let c = bottom[i] as i32;
        let d = bottom[8 + i] as i32;
        let d1 = a - d;
        let d2 = a - d + b - c;
        top[48 + i] = (((a * 8) - d1 + rnd1) >> 3) as i16;
        top[56 + i] = (((b * 8) - d2 + rnd2) >> 3) as i16;
        bottom[i] = (((c * 8) + d2 + rnd1) >> 3) as i16;
        bottom[8 + i] = (((d * 8) + d1 + rnd2) >> 3) as i16;
        rnd2 = 7 - rnd2;
        rnd1 = 7 - rnd1;
    }
}

/// `vc1_h_s_overlap_c`: horizontal (vertical-edge) coefficient overlap.
///
/// `left` / `right` are flat slices starting at the C `int16_t *left` /
/// `int16_t *right`; the strides are in **elements** and may be 16 (the
/// interlaced-frame FIELDTX case), in which case the kernel deliberately
/// touches up to `left[119]` / `right[119]` — the caller must pass slices
/// that cover the rest of the 384-element block group (see module docs).
pub fn vc1_h_s_overlap(
    left: &mut [i16],
    right: &mut [i16],
    left_stride: isize,
    right_stride: isize,
    flags: i32,
) {
    let mut rnd1 = if flags & 2 != 0 { 3 } else { 4 };
    let mut rnd2 = 7 - rnd1;
    let mut loff: isize = 0;
    let mut roff: isize = 0;
    for _ in 0..8 {
        let a = left[(loff + 6) as usize] as i32;
        let b = left[(loff + 7) as usize] as i32;
        let c = right[roff as usize] as i32;
        let d = right[(roff + 1) as usize] as i32;
        let d1 = a - d;
        let d2 = a - d + b - c;
        left[(loff + 6) as usize] = (((a * 8) - d1 + rnd1) >> 3) as i16;
        left[(loff + 7) as usize] = (((b * 8) - d2 + rnd2) >> 3) as i16;
        right[roff as usize] = (((c * 8) + d2 + rnd1) >> 3) as i16;
        right[(roff + 1) as usize] = (((d * 8) + d1 + rnd2) >> 3) as i16;
        loff += left_stride;
        roff += right_stride;
        if flags & 1 != 0 {
            rnd2 = 7 - rnd2;
            rnd1 = 7 - rnd1;
        }
    }
}

// ============================================================================
// Overlap smoothing (vc1_loopfilter.c)
// ============================================================================

/// Two mutable flat slices into the block ring, starting at ring slot `a`
/// element `aoff` and ring slot `b` element `boff`.  Handles the same-slot
/// case (both blocks in one 384-element group) with `split_at_mut`.
#[allow(clippy::too_many_arguments)]
fn block_slices(
    block: &mut Vec<[i16; 384]>,
    a: usize,
    b: usize,
    aoff: usize,
    boff: usize,
) -> (&mut [i16], &mut [i16]) {
    if a == b {
        debug_assert!(aoff != boff, "overlap filter needs two distinct blocks");
        let g = &mut block[a];
        if aoff < boff {
            let (x, y) = g.split_at_mut(boff);
            (&mut x[aoff..], &mut y[..])
        } else {
            let (x, y) = g.split_at_mut(aoff);
            (&mut y[..], &mut x[boff..])
        }
    } else if a < b {
        let (x, y) = block.split_at_mut(b);
        (&mut x[a][aoff..], &mut y[0][boff..])
    } else {
        let (x, y) = block.split_at_mut(a);
        (&mut y[0][aoff..], &mut x[b][boff..])
    }
}

/// `vc1_h_overlap_filter` (static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn vc1_h_overlap_filter(
    v: &mut Vc1LoopFilterContext,
    left_blk: usize,
    right_blk: usize,
    left_fieldtx: i32,
    right_fieldtx: i32,
    block_num: i32,
) {
    let differ = left_fieldtx ^ right_fieldtx != 0;
    let lstride: isize = if differ { (16 - 8 * left_fieldtx) as isize } else { 8 };
    let rstride: isize = if differ { (16 - 8 * right_fieldtx) as isize } else { 8 };
    match block_num {
        0 => {
            let (l, r) = block_slices(&mut v.block, left_blk, right_blk, 2 * 64, 0);
            vc1_h_s_overlap(
                l,
                r,
                lstride,
                rstride,
                if left_fieldtx != 0 || right_fieldtx != 0 {
                    0
                } else {
                    1
                },
            );
        }
        1 => {
            let (l, r) = block_slices(&mut v.block, right_blk, right_blk, 0, 2 * 64);
            vc1_h_s_overlap(l, r, 8, 8, if right_fieldtx != 0 { 0 } else { 1 });
        }
        2 => {
            let la = if left_fieldtx == 0 && right_fieldtx != 0 {
                2 * 64 + 8
            } else {
                3 * 64
            };
            let rb = if left_fieldtx != 0 && right_fieldtx == 0 {
                0 * 64 + 8
            } else {
                1 * 64
            };
            let (l, r) = block_slices(&mut v.block, left_blk, right_blk, la, rb);
            vc1_h_s_overlap(
                l,
                r,
                lstride,
                rstride,
                if left_fieldtx != 0 || right_fieldtx != 0 {
                    2
                } else {
                    1
                },
            );
        }
        3 => {
            let (l, r) = block_slices(&mut v.block, right_blk, right_blk, 1 * 64, 3 * 64);
            vc1_h_s_overlap(l, r, 8, 8, if right_fieldtx != 0 { 2 } else { 1 });
        }
        _ => {
            let off = block_num as usize * 64;
            let (l, r) = block_slices(&mut v.block, left_blk, right_blk, off, off);
            vc1_h_s_overlap(l, r, 8, 8, 1);
        }
    }
}

/// `vc1_v_overlap_filter` (static av_always_inline).
fn vc1_v_overlap_filter(
    v: &mut Vc1LoopFilterContext,
    top_blk: usize,
    bottom_blk: usize,
    block_num: i32,
) {
    match block_num {
        0 => {
            let (t, b) = block_slices(&mut v.block, top_blk, bottom_blk, 1 * 64, 0);
            vc1_v_s_overlap(t, b);
        }
        1 => {
            let (t, b) = block_slices(&mut v.block, top_blk, bottom_blk, 3 * 64, 2 * 64);
            vc1_v_s_overlap(t, b);
        }
        2 => {
            let (t, b) = block_slices(&mut v.block, bottom_blk, bottom_blk, 0, 1 * 64);
            vc1_v_s_overlap(t, b);
        }
        3 => {
            let (t, b) = block_slices(&mut v.block, bottom_blk, bottom_blk, 2 * 64, 3 * 64);
            vc1_v_s_overlap(t, b);
        }
        _ => {
            let off = block_num as usize * 64;
            let (t, b) = block_slices(&mut v.block, top_blk, bottom_blk, off, off);
            vc1_v_s_overlap(t, b);
        }
    }
}

/// `ff_vc1_i_overlap_filter`.
pub fn ff_vc1_i_overlap_filter(v: &mut Vc1LoopFilterContext) {
    let block_count = v.block_count();
    let mb_pos = v.mb_x + v.mb_y * v.mb_stride;
    let topleft = v.topleft_blk_idx;
    let top = v.top_blk_idx;
    let left = v.left_blk_idx;
    let cur = v.cur_blk_idx;

    for i in 0..block_count {
        if v.mb_x == 0 && (i & 5) != 1 {
            continue;
        }
        let cond = v.pq >= 9
            || (v.profile == PROFILE_ADVANCED
                && (v.condover == CONDOVER_ALL
                    || (v.over_flags_plane.at(mb_pos as i64) != 0
                        && ((i & 5) == 1
                            || v.over_flags_plane.at(mb_pos as i64 - 1) != 0))));
        if cond {
            let left_blk = if v.mb_x != 0 { left } else { cur };
            let left_fieldtx = if v.fcm == ILACE_FRAME && v.mb_x != 0 {
                v.fieldtx_plane.at(mb_pos as i64 - 1) as i32
            } else {
                0
            };
            let right_fieldtx = if v.fcm == ILACE_FRAME {
                v.fieldtx_plane.at(mb_pos as i64) as i32
            } else {
                0
            };
            vc1_h_overlap_filter(v, left_blk, cur, left_fieldtx, right_fieldtx, i);
        }
    }

    if v.fcm != ILACE_FRAME {
        for i in 0..block_count {
            if v.first_slice_line && (i & 2) == 0 {
                continue;
            }
            let cond_left = v.mb_x != 0
                && (v.pq >= 9
                    || (v.profile == PROFILE_ADVANCED
                        && (v.condover == CONDOVER_ALL
                            || (v.over_flags_plane.at(mb_pos as i64 - 1) != 0
                                && ((i & 2) != 0
                                    || v.over_flags_plane
                                        .at(mb_pos as i64 - 1 - v.mb_stride as i64)
                                        != 0)))));
            if cond_left {
                let top_blk = if v.first_slice_line { left } else { topleft };
                vc1_v_overlap_filter(v, top_blk, left, i);
            }
            let cond_right = v.mb_x == v.mb_width - 1
                && (v.pq >= 9
                    || (v.profile == PROFILE_ADVANCED
                        && (v.condover == CONDOVER_ALL
                            || (v.over_flags_plane.at(mb_pos as i64) != 0
                                && ((i & 2) != 0
                                    || v.over_flags_plane
                                        .at(mb_pos as i64 - v.mb_stride as i64)
                                        != 0)))));
            if cond_right {
                let top_blk = if v.first_slice_line { cur } else { top };
                vc1_v_overlap_filter(v, top_blk, cur, i);
            }
        }
    }
}

/// `ff_vc1_p_overlap_filter`.
pub fn ff_vc1_p_overlap_filter(v: &mut Vc1LoopFilterContext) {
    let block_count = v.block_count();
    let mb_pos = v.mb_x + v.mb_y * v.mb_stride;
    let topleft = v.topleft_blk_idx;
    let top = v.top_blk_idx;
    let left = v.left_blk_idx;
    let cur = v.cur_blk_idx;

    for i in 0..block_count {
        if v.mb_x == 0 && (i & 5) != 1 {
            continue;
        }
        let bi = v.block_index[i as usize] as i64;
        if v.mb_type.at(bi) != 0 && v.mb_type.at(bi - 1) != 0 {
            let left_blk = if v.mb_x != 0 { left } else { cur };
            let left_fieldtx = if v.fcm == ILACE_FRAME && v.mb_x != 0 {
                v.fieldtx_plane.at(mb_pos as i64 - 1) as i32
            } else {
                0
            };
            let right_fieldtx = if v.fcm == ILACE_FRAME {
                v.fieldtx_plane.at(mb_pos as i64) as i32
            } else {
                0
            };
            vc1_h_overlap_filter(v, left_blk, cur, left_fieldtx, right_fieldtx, i);
        }
    }

    if v.fcm != ILACE_FRAME {
        for i in 0..block_count {
            if v.first_slice_line && (i & 2) == 0 {
                continue;
            }
            let bi = v.block_index[i as usize] as i64;
            let bw = v.block_wrap[i as usize] as i64;
            let gt3 = i64::from(i > 3);
            if v.mb_x != 0
                && v.mb_type.at(bi - 2 + gt3) != 0
                && v.mb_type.at(bi - bw - 2 + gt3) != 0
            {
                let top_blk = if v.first_slice_line { left } else { topleft };
                vc1_v_overlap_filter(v, top_blk, left, i);
            }
            if v.mb_x == v.mb_width - 1
                && v.mb_type.at(bi) != 0
                && v.mb_type.at(bi - bw) != 0
            {
                let top_blk = if v.first_slice_line { cur } else { top };
                vc1_v_overlap_filter(v, top_blk, cur, i);
            }
        }
    }
}

// ============================================================================
// In-loop deblocking helpers (vc1_loopfilter.c)
// ============================================================================

/// `vc1_i_h_loop_filter` (static av_always_inline).
fn vc1_i_h_loop_filter(
    v: &Vc1LoopFilterContext,
    plane: &mut Plane,
    dest: isize,
    flags: u32,
    block_num: i32,
) {
    let pq = v.pq;
    if block_num & 2 != 0 {
        return;
    }
    if flags & LEFT_EDGE == 0 || (block_num & 5) == 1 {
        let dst = if block_num > 3 {
            dest
        } else {
            block_off(dest, block_num, v.linesize)
        };
        if v.fcm == ILACE_FRAME {
            if block_num > 3 {
                vc1_h_loop_filter4(&mut plane.data, dst, 2 * v.uvlinesize, pq);
                vc1_h_loop_filter4(&mut plane.data, dst + v.uvlinesize, 2 * v.uvlinesize, pq);
            } else {
                vc1_h_loop_filter8(&mut plane.data, dst, 2 * v.linesize, pq);
                vc1_h_loop_filter8(&mut plane.data, dst + v.linesize, 2 * v.linesize, pq);
            }
        } else if block_num > 3 {
            vc1_h_loop_filter8(&mut plane.data, dst, v.uvlinesize, pq);
        } else {
            vc1_h_loop_filter16(&mut plane.data, dst, v.linesize, pq);
        }
    }
}

/// `vc1_i_v_loop_filter` (static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn vc1_i_v_loop_filter(
    v: &Vc1LoopFilterContext,
    plane: &mut Plane,
    dest: isize,
    flags: u32,
    fieldtx: u8,
    block_num: i32,
) {
    let pq = v.pq;
    if (block_num & 5) == 1 {
        return;
    }
    if flags & TOP_EDGE == 0 || block_num & 2 != 0 {
        let dst = if block_num > 3 {
            dest
        } else {
            block_off(dest, block_num, v.linesize)
        };
        if v.fcm == ILACE_FRAME {
            if block_num > 3 {
                vc1_v_loop_filter8(&mut plane.data, dst, 2 * v.uvlinesize, pq);
                vc1_v_loop_filter8(&mut plane.data, dst + v.uvlinesize, 2 * v.uvlinesize, pq);
            } else if block_num < 2 || fieldtx == 0 {
                vc1_v_loop_filter16(&mut plane.data, dst, 2 * v.linesize, pq);
                vc1_v_loop_filter16(&mut plane.data, dst + v.linesize, 2 * v.linesize, pq);
            }
        } else if block_num > 3 {
            vc1_v_loop_filter8(&mut plane.data, dst, v.uvlinesize, pq);
        } else {
            vc1_v_loop_filter16(&mut plane.data, dst, v.linesize, pq);
        }
    }
}

/// `ff_vc1_i_loop_filter`.
pub fn ff_vc1_i_loop_filter(v: &Vc1LoopFilterContext, frame: &mut Vc1Frame) {
    let block_count = v.block_count();
    let mb_pos = v.mb_x + v.mb_y * v.mb_stride;
    let ls = v.linesize;
    let uvs = v.uvlinesize;
    let mut flags: u32;

    if !v.first_slice_line {
        let mut dest = v.dest[0] - 16 * ls - 16;
        flags = if v.mb_y == v.start_mb_y + 1 { TOP_EDGE } else { 0 };
        if v.mb_x != 0 {
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - v.mb_stride as i64 - 1);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8 * uvs - 8
                } else {
                    dest
                };
                let plane = frame.plane(i);
                vc1_i_v_loop_filter(v, plane, d, flags, fieldtx, i);
            }
        }
        if v.mb_x == v.end_mb_x - 1 {
            dest += 16;
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - v.mb_stride as i64);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8 * uvs
                } else {
                    dest
                };
                let plane = frame.plane(i);
                vc1_i_v_loop_filter(v, plane, d, flags, fieldtx, i);
            }
        }
    }
    if v.mb_y == v.end_mb_y - 1 {
        let mut dest = v.dest[0] - 16;
        flags = if v.first_slice_line {
            TOP_EDGE | BOTTOM_EDGE
        } else {
            BOTTOM_EDGE
        };
        if v.mb_x != 0 {
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - 1);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8
                } else {
                    dest
                };
                let plane = frame.plane(i);
                vc1_i_v_loop_filter(v, plane, d, flags, fieldtx, i);
            }
        }
        if v.mb_x == v.end_mb_x - 1 {
            dest += 16;
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize]
                } else {
                    dest
                };
                let plane = frame.plane(i);
                vc1_i_v_loop_filter(v, plane, d, flags, fieldtx, i);
            }
        }
    }

    if v.mb_y >= v.start_mb_y + 2 {
        let mut dest = v.dest[0] - 32 * ls - 16;
        if v.mb_x != 0 {
            flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16 * uvs - 8
                } else {
                    dest
                };
                let plane = frame.plane(i);
                vc1_i_h_loop_filter(v, plane, d, flags, i);
            }
        }
        if v.mb_x == v.end_mb_x - 1 {
            dest += 16;
            flags = if v.mb_x == 0 {
                LEFT_EDGE | RIGHT_EDGE
            } else {
                RIGHT_EDGE
            };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16 * uvs
                } else {
                    dest
                };
                let plane = frame.plane(i);
                vc1_i_h_loop_filter(v, plane, d, flags, i);
            }
        }
    }
    if v.mb_y == v.end_mb_y - 1 {
        if v.mb_y >= v.start_mb_y + 1 {
            let mut dest = v.dest[0] - 16 * ls - 16;
            if v.mb_x != 0 {
                flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8 * uvs - 8
                    } else {
                        dest
                    };
                    let plane = frame.plane(i);
                    vc1_i_h_loop_filter(v, plane, d, flags, i);
                }
            }
            if v.mb_x == v.end_mb_x - 1 {
                flags = if v.mb_x == 0 {
                    LEFT_EDGE | RIGHT_EDGE
                } else {
                    RIGHT_EDGE
                };
                dest += 16;
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8 * uvs
                    } else {
                        dest
                    };
                    let plane = frame.plane(i);
                    vc1_i_h_loop_filter(v, plane, d, flags, i);
                }
            }
        }
        let mut dest = v.dest[0] - 16;
        if v.mb_x != 0 {
            flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8
                } else {
                    dest
                };
                let plane = frame.plane(i);
                vc1_i_h_loop_filter(v, plane, d, flags, i);
            }
        }
        if v.mb_x == v.end_mb_x - 1 {
            dest += 16;
            flags = if v.mb_x == 0 {
                LEFT_EDGE | RIGHT_EDGE
            } else {
                RIGHT_EDGE
            };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize]
                } else {
                    dest
                };
                let plane = frame.plane(i);
                vc1_i_h_loop_filter(v, plane, d, flags, i);
            }
        }
    }
}

/// `vc1_p_h_loop_filter` (static av_always_inline).
///
/// `cbp` / `is_intra` / `mv_f` / `ttblk` are base indices into the context
/// `Grid`s; `mv` is the luma (`cur_pic_motion_val`) or chroma (`luma_mv`)
/// motion-vector grid and `mv_base` its base index.
#[allow(clippy::too_many_arguments)]
fn vc1_p_h_loop_filter(
    v: &Vc1LoopFilterContext,
    plane: &mut Plane,
    dest: isize,
    cbp: i64,
    is_intra: i64,
    mv: &Grid<[i16; 2]>,
    mv_base: i64,
    mv_f: i64,
    ttblk: i64,
    flags: u32,
    block_num: i32,
) {
    let pq = v.pq;
    let left_cbp = v.cbp.at(cbp) >> (block_num * 4);
    let right_cbp;
    let left_is_intra;
    let right_is_intra;
    let linesize = if block_num > 3 { v.uvlinesize } else { v.linesize };
    let dst = if block_num > 3 {
        dest
    } else {
        block_off(dest, block_num, v.linesize)
    };

    if flags & RIGHT_EDGE == 0 || block_num & 5 == 0 {
        left_is_intra = v.is_intra.at(is_intra) & (1 << block_num);
        if block_num > 3 {
            right_is_intra = v.is_intra.at(is_intra + 1) & (1 << block_num);
            right_cbp = v.cbp.at(cbp + 1) >> (block_num * 4);
        } else if block_num & 1 != 0 {
            right_is_intra = v.is_intra.at(is_intra + 1) & (1 << (block_num - 1));
            right_cbp = v.cbp.at(cbp + 1) >> ((block_num - 1) * 4);
        } else {
            right_is_intra = v.is_intra.at(is_intra) & (1 << (block_num + 1));
            right_cbp = v.cbp.at(cbp) >> ((block_num + 1) * 4);
        }

        if left_is_intra != 0
            || right_is_intra != 0
            || mv.at(mv_base)[0] != mv.at(mv_base + 1)[0]
            || mv.at(mv_base)[1] != mv.at(mv_base + 1)[1]
            || (v.fcm == ILACE_FIELD && v.mv_f.at(mv_f) != v.mv_f.at(mv_f + 1))
        {
            vc1_h_loop_filter8(&mut plane.data, dst + 8, linesize, pq);
        } else {
            let idx = (left_cbp | (right_cbp >> 1)) & 5;
            if idx & 1 != 0 {
                vc1_h_loop_filter4(&mut plane.data, dst + 4 * linesize + 8, linesize, pq);
            }
            if idx & 4 != 0 {
                vc1_h_loop_filter4(&mut plane.data, dst + 8, linesize, pq);
            }
        }
    }

    let tt = v.ttblk.at(ttblk) >> (block_num * 4) & 0xf;
    if tt == TT_4X4 || tt == TT_4X8 {
        if left_cbp & 3 != 0 {
            vc1_h_loop_filter4(&mut plane.data, dst + 4 * linesize + 4, linesize, pq);
        }
        if left_cbp & 12 != 0 {
            vc1_h_loop_filter4(&mut plane.data, dst + 4, linesize, pq);
        }
    }
}

/// `vc1_p_v_loop_filter` (static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn vc1_p_v_loop_filter(
    v: &Vc1LoopFilterContext,
    plane: &mut Plane,
    dest: isize,
    cbp: i64,
    is_intra: i64,
    mv: &Grid<[i16; 2]>,
    mv_base: i64,
    mv_f: i64,
    ttblk: i64,
    flags: u32,
    block_num: i32,
) {
    let pq = v.pq;
    let top_cbp = v.cbp.at(cbp) >> (block_num * 4);
    let bottom_cbp;
    let top_is_intra;
    let bottom_is_intra;
    let linesize = if block_num > 3 { v.uvlinesize } else { v.linesize };
    let dst = if block_num > 3 {
        dest
    } else {
        block_off(dest, block_num, v.linesize)
    };
    let ms = v.mb_stride as i64;
    let b8s = v.b8_stride as i64;

    if flags & BOTTOM_EDGE == 0 || block_num < 2 {
        top_is_intra = v.is_intra.at(is_intra) & (1 << block_num);
        if block_num > 3 {
            bottom_is_intra = v.is_intra.at(is_intra + ms) & (1 << block_num);
            bottom_cbp = v.cbp.at(cbp + ms) >> (block_num * 4);
        } else if block_num < 2 {
            bottom_is_intra = v.is_intra.at(is_intra) & (1 << (block_num + 2));
            bottom_cbp = v.cbp.at(cbp) >> ((block_num + 2) * 4);
        } else {
            bottom_is_intra = v.is_intra.at(is_intra + ms) & (1 << (block_num - 2));
            bottom_cbp = v.cbp.at(cbp + ms) >> ((block_num - 2) * 4);
        }

        let mvs = if block_num > 3 { ms } else { b8s };
        if top_is_intra != 0
            || bottom_is_intra != 0
            || mv.at(mv_base)[0] != mv.at(mv_base + mvs)[0]
            || mv.at(mv_base)[1] != mv.at(mv_base + mvs)[1]
            || (v.fcm == ILACE_FIELD && v.mv_f.at(mv_f) != v.mv_f.at(mv_f + mvs))
        {
            vc1_v_loop_filter8(&mut plane.data, dst + 8 * linesize, linesize, pq);
        } else {
            let idx = (top_cbp | (bottom_cbp >> 2)) & 3;
            if idx & 1 != 0 {
                vc1_v_loop_filter4(&mut plane.data, dst + 8 * linesize + 4, linesize, pq);
            }
            if idx & 2 != 0 {
                vc1_v_loop_filter4(&mut plane.data, dst + 8 * linesize, linesize, pq);
            }
        }
    }

    let tt = v.ttblk.at(ttblk) >> (block_num * 4) & 0xf;
    if tt == TT_4X4 || tt == TT_8X4 {
        if top_cbp & 5 != 0 {
            vc1_v_loop_filter4(&mut plane.data, dst + 4 * linesize + 4, linesize, pq);
        }
        if top_cbp & 10 != 0 {
            vc1_v_loop_filter4(&mut plane.data, dst + 4 * linesize, linesize, pq);
        }
    }
}

/// Per-block dispatch for the P progressive deblocking drivers: selects the
/// chroma (`luma_mv`) or luma (`cur_pic_motion_val`) MV grid and calls
/// `vc1_p_v_loop_filter`.
#[allow(clippy::too_many_arguments)]
fn p_v_call(
    v: &Vc1LoopFilterContext,
    frame: &mut Vc1Frame,
    i: i32,
    dest: isize,
    cbp: i64,
    is_intra: i64,
    uvmv: i64,
    ttblk: i64,
    mv_luma: i64,
    mvf_luma: i64,
    mvf_chroma: i64,
    flags: u32,
) {
    let plane = frame.plane(i);
    if i > 3 {
        vc1_p_v_loop_filter(
            v, plane, dest, cbp, is_intra, &v.luma_mv, uvmv, mvf_chroma, ttblk, flags, i,
        );
    } else {
        vc1_p_v_loop_filter(
            v,
            plane,
            dest,
            cbp,
            is_intra,
            &v.cur_pic_motion_val,
            mv_luma,
            mvf_luma,
            ttblk,
            flags,
            i,
        );
    }
}

/// Per-block dispatch for the P progressive horizontal deblocking drivers.
#[allow(clippy::too_many_arguments)]
fn p_h_call(
    v: &Vc1LoopFilterContext,
    frame: &mut Vc1Frame,
    i: i32,
    dest: isize,
    cbp: i64,
    is_intra: i64,
    uvmv: i64,
    ttblk: i64,
    mv_luma: i64,
    mvf_luma: i64,
    mvf_chroma: i64,
    flags: u32,
) {
    let plane = frame.plane(i);
    if i > 3 {
        vc1_p_h_loop_filter(
            v, plane, dest, cbp, is_intra, &v.luma_mv, uvmv, mvf_chroma, ttblk, flags, i,
        );
    } else {
        vc1_p_h_loop_filter(
            v,
            plane,
            dest,
            cbp,
            is_intra,
            &v.cur_pic_motion_val,
            mv_luma,
            mvf_luma,
            ttblk,
            flags,
            i,
        );
    }
}

/// `ff_vc1_p_loop_filter`.
pub fn ff_vc1_p_loop_filter(v: &Vc1LoopFilterContext, frame: &mut Vc1Frame) {
    let block_count = v.block_count();
    let ls = v.linesize;
    let uvs = v.uvlinesize;
    let ms = v.mb_stride as i64;
    let b8s = v.b8_stride as i64;
    let bo = v.blocks_off;
    let mo = v.mb_off;
    let bi = v.block_index;
    let mut flags: u32;

    if v.mb_y >= v.start_mb_y + 2 {
        if v.mb_x != 0 {
            let dest = v.dest[0] - 32 * ls - 16;
            let cbp = v.mb_x as i64 - 2 * ms - 1;
            let is_intra = cbp;
            let uvmv = cbp;
            let ttblk = cbp;
            flags = if v.mb_y == v.start_mb_y + 2 { TOP_EDGE } else { 0 };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16 * uvs - 8
                } else {
                    dest
                };
                let mvl = bi[i as usize] as i64 - 4 * b8s - 2 + bo;
                let mvfl = bi[i as usize] as i64 - 2 * ms - 1 + mo;
                let mvfc = bi[i as usize] as i64 - 2 * ms - 1 + mo;
                p_v_call(
                    v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                );
            }
        }
        if v.mb_x == v.mb_width - 1 {
            let dest = v.dest[0] - 32 * ls;
            let cbp = v.mb_x as i64 - 2 * ms;
            let is_intra = cbp;
            let uvmv = cbp;
            let ttblk = cbp;
            flags = if v.mb_y == v.start_mb_y + 2 { TOP_EDGE } else { 0 };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16 * uvs
                } else {
                    dest
                };
                let mvl = bi[i as usize] as i64 - 4 * b8s + bo;
                let mvfl = bi[i as usize] as i64 - 2 * ms + mo;
                let mvfc = bi[i as usize] as i64 - 2 * ms + mo;
                p_v_call(
                    v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                );
            }
        }
    }
    if v.mb_y == v.end_mb_y - 1 {
        if v.mb_x != 0 {
            if v.mb_y >= v.start_mb_y + 1 {
                let dest = v.dest[0] - 16 * ls - 16;
                let cbp = v.mb_x as i64 - ms - 1;
                let is_intra = cbp;
                let uvmv = cbp;
                let ttblk = cbp;
                flags = if v.mb_y == v.start_mb_y + 1 { TOP_EDGE } else { 0 };
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8 * uvs - 8
                    } else {
                        dest
                    };
                    let mvl = bi[i as usize] as i64 - 2 * b8s - 2 + bo;
                    let mvfl = bi[i as usize] as i64 - ms - 1 + mo;
                    let mvfc = bi[i as usize] as i64 - 2 * b8s - 2 + bo;
                    p_v_call(
                        v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                    );
                }
            }
            let dest = v.dest[0] - 16;
            let cbp = v.mb_x as i64 - 1;
            let is_intra = cbp;
            let uvmv = cbp;
            let ttblk = cbp;
            flags = if v.mb_y == v.start_mb_y {
                TOP_EDGE | BOTTOM_EDGE
            } else {
                BOTTOM_EDGE
            };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8
                } else {
                    dest
                };
                let mvl = bi[i as usize] as i64 - 2 + bo;
                let mvfl = bi[i as usize] as i64 - 1 + mo;
                let mvfc = bi[i as usize] as i64 - 2 + bo;
                p_v_call(
                    v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                );
            }
        }
        if v.mb_x == v.mb_width - 1 {
            if v.mb_y >= v.start_mb_y + 1 {
                let dest = v.dest[0] - 16 * ls;
                let cbp = v.mb_x as i64 - ms;
                let is_intra = cbp;
                let uvmv = cbp;
                let ttblk = cbp;
                flags = if v.mb_y == v.start_mb_y + 1 { TOP_EDGE } else { 0 };
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8 * uvs
                    } else {
                        dest
                    };
                    let mvl = bi[i as usize] as i64 - 2 * b8s + bo;
                    let mvfl = bi[i as usize] as i64 - ms + mo;
                    let mvfc = bi[i as usize] as i64 - 2 * b8s + bo;
                    p_v_call(
                        v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                    );
                }
            }
            let dest = v.dest[0];
            let cbp = v.mb_x as i64;
            let is_intra = cbp;
            let uvmv = cbp;
            let ttblk = cbp;
            flags = if v.mb_y == v.start_mb_y {
                TOP_EDGE | BOTTOM_EDGE
            } else {
                BOTTOM_EDGE
            };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize]
                } else {
                    dest
                };
                let mvl = bi[i as usize] as i64 + bo;
                let mvfl = bi[i as usize] as i64 + mo;
                let mvfc = bi[i as usize] as i64 + bo;
                p_v_call(
                    v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                );
            }
        }
    }

    if v.mb_y >= v.start_mb_y + 2 {
        if v.mb_x >= 2 {
            let dest = v.dest[0] - 32 * ls - 32;
            let cbp = v.mb_x as i64 - 2 * ms - 2;
            let is_intra = cbp;
            let uvmv = cbp;
            let ttblk = cbp;
            flags = if v.mb_x == 2 { LEFT_EDGE } else { 0 };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16 * uvs - 16
                } else {
                    dest
                };
                let mvl = bi[i as usize] as i64 - 4 * b8s - 4 + bo;
                let mvfl = bi[i as usize] as i64 - 2 * ms - 2 + mo;
                let mvfc = bi[i as usize] as i64 - 4 * b8s - 4 + bo;
                p_h_call(
                    v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                );
            }
        }
        if v.mb_x == v.mb_width - 1 {
            if v.mb_x >= 1 {
                let dest = v.dest[0] - 32 * ls - 16;
                let cbp = v.mb_x as i64 - 2 * ms - 1;
                let is_intra = cbp;
                let uvmv = cbp;
                let ttblk = cbp;
                flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 16 * uvs - 8
                    } else {
                        dest
                    };
                    let mvl = bi[i as usize] as i64 - 4 * b8s - 2 + bo;
                    let mvfl = bi[i as usize] as i64 - 2 * ms - 1 + mo;
                    let mvfc = bi[i as usize] as i64 - 4 * b8s - 2 + bo;
                    p_h_call(
                        v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                    );
                }
            }
            let dest = v.dest[0] - 32 * ls;
            let cbp = v.mb_x as i64 - 2 * ms;
            let is_intra = cbp;
            let uvmv = cbp;
            let ttblk = cbp;
            flags = if v.mb_x != 0 { RIGHT_EDGE } else { LEFT_EDGE | RIGHT_EDGE };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16 * uvs
                } else {
                    dest
                };
                let mvl = bi[i as usize] as i64 - 4 * b8s + bo;
                let mvfl = bi[i as usize] as i64 - 2 * ms + mo;
                let mvfc = bi[i as usize] as i64 - 4 * b8s + bo;
                p_h_call(
                    v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                );
            }
        }
    }
    if v.mb_y == v.end_mb_y - 1 {
        if v.mb_y >= v.start_mb_y + 1 {
            if v.mb_x >= 2 {
                let dest = v.dest[0] - 16 * ls - 32;
                let cbp = v.mb_x as i64 - ms - 2;
                let is_intra = cbp;
                let uvmv = cbp;
                let ttblk = cbp;
                flags = if v.mb_x == 2 { LEFT_EDGE } else { 0 };
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8 * uvs - 16
                    } else {
                        dest
                    };
                    let mvl = bi[i as usize] as i64 - 2 * b8s - 4 + bo;
                    let mvfl = bi[i as usize] as i64 - ms - 2 + mo;
                    let mvfc = bi[i as usize] as i64 - 2 * b8s - 4 + bo;
                    p_h_call(
                        v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                    );
                }
            }
            if v.mb_x == v.mb_width - 1 {
                if v.mb_x >= 1 {
                    let dest = v.dest[0] - 16 * ls - 16;
                    let cbp = v.mb_x as i64 - ms - 1;
                    let is_intra = cbp;
                    let uvmv = cbp;
                    let ttblk = cbp;
                    flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
                    for i in 0..block_count {
                        let d = if i > 3 {
                            v.dest[(i - 3) as usize] - 8 * uvs - 8
                        } else {
                            dest
                        };
                        let mvl = bi[i as usize] as i64 - 2 * b8s - 2 + bo;
                        let mvfl = bi[i as usize] as i64 - ms - 1 + mo;
                        let mvfc = bi[i as usize] as i64 - 2 * b8s - 2 + bo;
                        p_h_call(
                            v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                        );
                    }
                }
                let dest = v.dest[0] - 16 * ls;
                let cbp = v.mb_x as i64 - ms;
                let is_intra = cbp;
                let uvmv = cbp;
                let ttblk = cbp;
                flags = if v.mb_x != 0 { RIGHT_EDGE } else { LEFT_EDGE | RIGHT_EDGE };
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8 * uvs
                    } else {
                        dest
                    };
                    let mvl = bi[i as usize] as i64 - 2 * b8s + bo;
                    let mvfl = bi[i as usize] as i64 - ms + mo;
                    let mvfc = bi[i as usize] as i64 - 2 * b8s + bo;
                    p_h_call(
                        v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                    );
                }
            }
        }
        if v.mb_x >= 2 {
            let dest = v.dest[0] - 32;
            let cbp = v.mb_x as i64 - 2;
            let is_intra = cbp;
            let uvmv = cbp;
            let ttblk = cbp;
            flags = if v.mb_x == 2 { LEFT_EDGE } else { 0 };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16
                } else {
                    dest
                };
                let mvl = bi[i as usize] as i64 - 4 + bo;
                let mvfl = bi[i as usize] as i64 - 2 + mo;
                let mvfc = bi[i as usize] as i64 - 4 + bo;
                p_h_call(
                    v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                );
            }
        }
        if v.mb_x == v.mb_width - 1 {
            if v.mb_x >= 1 {
                let dest = v.dest[0] - 16;
                let cbp = v.mb_x as i64 - 1;
                let is_intra = cbp;
                let uvmv = cbp;
                let ttblk = cbp;
                flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8
                    } else {
                        dest
                    };
                    let mvl = bi[i as usize] as i64 - 2 + bo;
                    let mvfl = bi[i as usize] as i64 - 1 + mo;
                    let mvfc = bi[i as usize] as i64 - 2 + bo;
                    p_h_call(
                        v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                    );
                }
            }
            let dest = v.dest[0];
            let cbp = v.mb_x as i64;
            let is_intra = cbp;
            let uvmv = cbp;
            let ttblk = cbp;
            flags = if v.mb_x != 0 { RIGHT_EDGE } else { LEFT_EDGE | RIGHT_EDGE };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize]
                } else {
                    dest
                };
                let mvl = bi[i as usize] as i64 + bo;
                let mvfl = bi[i as usize] as i64 + mo;
                let mvfc = bi[i as usize] as i64 + bo;
                p_h_call(
                    v, frame, i, d, cbp, is_intra, uvmv, ttblk, mvl, mvfl, mvfc, flags,
                );
            }
        }
    }
}

/// `vc1_p_h_intfr_loop_filter` (static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn vc1_p_h_intfr_loop_filter(
    v: &Vc1LoopFilterContext,
    plane: &mut Plane,
    dest: isize,
    ttblk: i64,
    flags: u32,
    fieldtx: u8,
    block_num: i32,
) {
    let pq = v.pq;
    let linesize = if block_num > 3 { v.uvlinesize } else { v.linesize };
    let dst = if block_num > 3 {
        dest
    } else {
        block_off(dest, block_num, v.linesize)
    };
    let tt = v.ttblk.at(ttblk) >> (block_num * 4) & 0xf;
    if block_num < 4 {
        if fieldtx != 0 {
            if block_num < 2 {
                if tt == TT_4X4 || tt == TT_4X8 {
                    vc1_h_loop_filter8(&mut plane.data, dst + 4, 2 * linesize, pq);
                }
                if flags & RIGHT_EDGE == 0 || block_num == 0 {
                    vc1_h_loop_filter8(&mut plane.data, dst + 8, 2 * linesize, pq);
                }
            } else {
                if tt == TT_4X4 || tt == TT_4X8 {
                    vc1_h_loop_filter8(&mut plane.data, dst - 7 * linesize + 4, 2 * linesize, pq);
                }
                if flags & RIGHT_EDGE == 0 || block_num == 2 {
                    vc1_h_loop_filter8(&mut plane.data, dst - 7 * linesize + 8, 2 * linesize, pq);
                }
            }
        } else {
            if tt == TT_4X4 || tt == TT_4X8 {
                vc1_h_loop_filter4(&mut plane.data, dst + 4, 2 * linesize, pq);
                vc1_h_loop_filter4(&mut plane.data, dst + linesize + 4, 2 * linesize, pq);
            }
            if flags & RIGHT_EDGE == 0 || block_num & 5 == 0 {
                vc1_h_loop_filter4(&mut plane.data, dst + 8, 2 * linesize, pq);
                vc1_h_loop_filter4(&mut plane.data, dst + linesize + 8, 2 * linesize, pq);
            }
        }
    } else {
        if tt == TT_4X4 || tt == TT_4X8 {
            vc1_h_loop_filter4(&mut plane.data, dst + 4, 2 * linesize, pq);
            vc1_h_loop_filter4(&mut plane.data, dst + linesize + 4, 2 * linesize, pq);
        }
        if flags & RIGHT_EDGE == 0 {
            vc1_h_loop_filter4(&mut plane.data, dst + 8, 2 * linesize, pq);
            vc1_h_loop_filter4(&mut plane.data, dst + linesize + 8, 2 * linesize, pq);
        }
    }
}

/// `vc1_p_v_intfr_loop_filter` (static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn vc1_p_v_intfr_loop_filter(
    v: &Vc1LoopFilterContext,
    plane: &mut Plane,
    dest: isize,
    ttblk: i64,
    flags: u32,
    fieldtx: u8,
    block_num: i32,
) {
    let pq = v.pq;
    let linesize = if block_num > 3 { v.uvlinesize } else { v.linesize };
    let dst = if block_num > 3 {
        dest
    } else {
        block_off(dest, block_num, v.linesize)
    };
    let tt = v.ttblk.at(ttblk) >> (block_num * 4) & 0xf;
    if block_num < 4 {
        if fieldtx != 0 {
            if block_num < 2 {
                if tt == TT_4X4 || tt == TT_8X4 {
                    vc1_v_loop_filter8(&mut plane.data, dst + 8 * linesize, 2 * linesize, pq);
                }
                if flags & BOTTOM_EDGE == 0 {
                    vc1_v_loop_filter8(&mut plane.data, dst + 16 * linesize, 2 * linesize, pq);
                }
            } else {
                if tt == TT_4X4 || tt == TT_8X4 {
                    vc1_v_loop_filter8(&mut plane.data, dst + linesize, 2 * linesize, pq);
                }
                if flags & BOTTOM_EDGE == 0 {
                    vc1_v_loop_filter8(&mut plane.data, dst + 9 * linesize, 2 * linesize, pq);
                }
            }
        } else if block_num < 2 {
            if flags & TOP_EDGE == 0 && (tt == TT_4X4 || tt == TT_8X4) {
                vc1_v_loop_filter8(&mut plane.data, dst + 4 * linesize, 2 * linesize, pq);
                vc1_v_loop_filter8(&mut plane.data, dst + 5 * linesize, 2 * linesize, pq);
            }
            vc1_v_loop_filter8(&mut plane.data, dst + 8 * linesize, 2 * linesize, pq);
            vc1_v_loop_filter8(&mut plane.data, dst + 9 * linesize, 2 * linesize, pq);
        } else if flags & BOTTOM_EDGE == 0 {
            if tt == TT_4X4 || tt == TT_8X4 {
                vc1_v_loop_filter8(&mut plane.data, dst + 4 * linesize, 2 * linesize, pq);
                vc1_v_loop_filter8(&mut plane.data, dst + 5 * linesize, 2 * linesize, pq);
            }
            vc1_v_loop_filter8(&mut plane.data, dst + 8 * linesize, 2 * linesize, pq);
            vc1_v_loop_filter8(&mut plane.data, dst + 9 * linesize, 2 * linesize, pq);
        }
    } else if flags & BOTTOM_EDGE == 0 {
        if flags & TOP_EDGE == 0 && (tt == TT_4X4 || tt == TT_8X4) {
            vc1_v_loop_filter8(&mut plane.data, dst + 4 * linesize, 2 * linesize, pq);
            vc1_v_loop_filter8(&mut plane.data, dst + 5 * linesize, 2 * linesize, pq);
        }
        vc1_v_loop_filter8(&mut plane.data, dst + 8 * linesize, 2 * linesize, pq);
        vc1_v_loop_filter8(&mut plane.data, dst + 9 * linesize, 2 * linesize, pq);
    }
}

/// Per-block dispatch for the interlaced-frame P deblocking drivers.
#[allow(clippy::too_many_arguments)]
fn p_v_intfr_call(
    v: &Vc1LoopFilterContext,
    frame: &mut Vc1Frame,
    i: i32,
    dest: isize,
    ttblk: i64,
    flags: u32,
    fieldtx: u8,
) {
    let plane = frame.plane(i);
    vc1_p_v_intfr_loop_filter(v, plane, dest, ttblk, flags, fieldtx, i);
}

/// Per-block dispatch for the interlaced-frame P horizontal deblocking drivers.
#[allow(clippy::too_many_arguments)]
fn p_h_intfr_call(
    v: &Vc1LoopFilterContext,
    frame: &mut Vc1Frame,
    i: i32,
    dest: isize,
    ttblk: i64,
    flags: u32,
    fieldtx: u8,
) {
    let plane = frame.plane(i);
    vc1_p_h_intfr_loop_filter(v, plane, dest, ttblk, flags, fieldtx, i);
}

/// `ff_vc1_p_intfr_loop_filter`.
pub fn ff_vc1_p_intfr_loop_filter(v: &Vc1LoopFilterContext, frame: &mut Vc1Frame) {
    let block_count = v.block_count();
    let mb_pos = v.mb_x + v.mb_y * v.mb_stride;
    let ls = v.linesize;
    let uvs = v.uvlinesize;
    let ms = v.mb_stride as i64;
    let mut flags: u32;

    if v.mb_x != 0 {
        if v.mb_y >= v.start_mb_y + 1 {
            let dest = v.dest[0] - 16 * ls - 16;
            let ttblk = v.mb_x as i64 - ms - 1;
            flags = if v.mb_y == v.start_mb_y + 1 { TOP_EDGE } else { 0 };
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - ms - 1);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8 * uvs - 8
                } else {
                    dest
                };
                p_v_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
            }
        }
    }
    if v.mb_x == v.mb_width - 1 {
        if v.mb_y >= v.start_mb_y + 1 {
            let dest = v.dest[0] - 16 * ls;
            let ttblk = v.mb_x as i64 - ms;
            flags = if v.mb_y == v.start_mb_y + 1 { TOP_EDGE } else { 0 };
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - ms);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8 * uvs
                } else {
                    dest
                };
                p_v_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
            }
        }
    }
    if v.mb_y == v.end_mb_y - 1 {
        if v.mb_x != 0 {
            let dest = v.dest[0] - 16;
            let ttblk = v.mb_x as i64 - 1;
            flags = if v.mb_y == v.start_mb_y {
                TOP_EDGE | BOTTOM_EDGE
            } else {
                BOTTOM_EDGE
            };
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - 1);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8
                } else {
                    dest
                };
                p_v_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
            }
        }
        if v.mb_x == v.mb_width - 1 {
            let dest = v.dest[0];
            let ttblk = v.mb_x as i64;
            flags = if v.mb_y == v.start_mb_y {
                TOP_EDGE | BOTTOM_EDGE
            } else {
                BOTTOM_EDGE
            };
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize]
                } else {
                    dest
                };
                p_v_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
            }
        }
    }

    if v.mb_y >= v.start_mb_y + 2 {
        if v.mb_x >= 2 {
            let dest = v.dest[0] - 32 * ls - 32;
            let ttblk = v.mb_x as i64 - 2 * ms - 2;
            flags = if v.mb_x == 2 { LEFT_EDGE } else { 0 };
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - 2 * ms - 2);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16 * uvs - 16
                } else {
                    dest
                };
                p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
            }
        }
        if v.mb_x == v.mb_width - 1 {
            if v.mb_x >= 1 {
                let dest = v.dest[0] - 32 * ls - 16;
                let ttblk = v.mb_x as i64 - 2 * ms - 1;
                flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
                let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - 2 * ms - 1);
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 16 * uvs - 8
                    } else {
                        dest
                    };
                    p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
                }
            }
            let dest = v.dest[0] - 32 * ls;
            let ttblk = v.mb_x as i64 - 2 * ms;
            flags = if v.mb_x != 0 { RIGHT_EDGE } else { LEFT_EDGE | RIGHT_EDGE };
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - 2 * ms);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16 * uvs
                } else {
                    dest
                };
                p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
            }
        }
    }
    if v.mb_y == v.end_mb_y - 1 {
        if v.mb_y >= v.start_mb_y + 1 {
            if v.mb_x >= 2 {
                let dest = v.dest[0] - 16 * ls - 32;
                let ttblk = v.mb_x as i64 - ms - 2;
                flags = if v.mb_x == 2 { LEFT_EDGE } else { 0 };
                let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - ms - 2);
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8 * uvs - 16
                    } else {
                        dest
                    };
                    p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
                }
            }
            if v.mb_x == v.mb_width - 1 {
                if v.mb_x >= 1 {
                    let dest = v.dest[0] - 16 * ls - 16;
                    let ttblk = v.mb_x as i64 - ms - 1;
                    flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
                    let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - ms - 1);
                    for i in 0..block_count {
                        let d = if i > 3 {
                            v.dest[(i - 3) as usize] - 8 * uvs - 8
                        } else {
                            dest
                        };
                        p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
                    }
                }
                let dest = v.dest[0] - 16 * ls;
                let ttblk = v.mb_x as i64 - ms;
                flags = if v.mb_x != 0 { RIGHT_EDGE } else { LEFT_EDGE | RIGHT_EDGE };
                let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - ms);
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8 * uvs
                    } else {
                        dest
                    };
                    p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
                }
            }
        }
        if v.mb_x >= 2 {
            let dest = v.dest[0] - 32;
            let ttblk = v.mb_x as i64 - 2;
            flags = if v.mb_x == 2 { LEFT_EDGE } else { 0 };
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - 2);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 16
                } else {
                    dest
                };
                p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
            }
        }
        if v.mb_x == v.mb_width - 1 {
            if v.mb_x >= 1 {
                let dest = v.dest[0] - 16;
                let ttblk = v.mb_x as i64 - 1;
                flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
                let fieldtx = v.fieldtx_plane.at(mb_pos as i64 - 1);
                for i in 0..block_count {
                    let d = if i > 3 {
                        v.dest[(i - 3) as usize] - 8
                    } else {
                        dest
                    };
                    p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
                }
            }
            let dest = v.dest[0];
            let ttblk = v.mb_x as i64;
            flags = if v.mb_x != 0 { RIGHT_EDGE } else { LEFT_EDGE | RIGHT_EDGE };
            let fieldtx = v.fieldtx_plane.at(mb_pos as i64);
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize]
                } else {
                    dest
                };
                p_h_intfr_call(v, frame, i, d, ttblk, flags, fieldtx);
            }
        }
    }
}

/// `vc1_b_h_intfi_loop_filter` (static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn vc1_b_h_intfi_loop_filter(
    v: &Vc1LoopFilterContext,
    plane: &mut Plane,
    dest: isize,
    cbp: i64,
    ttblk: i64,
    flags: u32,
    block_num: i32,
) {
    let pq = v.pq;
    let block_cbp = v.cbp.at(cbp) >> (block_num * 4);
    let linesize = if block_num > 3 { v.uvlinesize } else { v.linesize };
    let dst = if block_num > 3 {
        dest
    } else {
        block_off(dest, block_num, v.linesize)
    };

    if flags & RIGHT_EDGE == 0 || block_num & 5 == 0 {
        vc1_h_loop_filter8(&mut plane.data, dst + 8, linesize, pq);
    }

    let tt = v.ttblk.at(ttblk) >> (block_num * 4) & 0xf;
    if tt == TT_4X4 || tt == TT_4X8 {
        let idx = (block_cbp | (block_cbp >> 1)) & 5;
        if idx & 1 != 0 {
            vc1_h_loop_filter4(&mut plane.data, dst + 4 * linesize + 4, linesize, pq);
        }
        if idx & 4 != 0 {
            vc1_h_loop_filter4(&mut plane.data, dst + 4, linesize, pq);
        }
    }
}

/// `vc1_b_v_intfi_loop_filter` (static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn vc1_b_v_intfi_loop_filter(
    v: &Vc1LoopFilterContext,
    plane: &mut Plane,
    dest: isize,
    cbp: i64,
    ttblk: i64,
    flags: u32,
    block_num: i32,
) {
    let pq = v.pq;
    let block_cbp = v.cbp.at(cbp) >> (block_num * 4);
    let linesize = if block_num > 3 { v.uvlinesize } else { v.linesize };
    let dst = if block_num > 3 {
        dest
    } else {
        block_off(dest, block_num, v.linesize)
    };

    if flags & BOTTOM_EDGE == 0 || block_num < 2 {
        vc1_v_loop_filter8(&mut plane.data, dst + 8 * linesize, linesize, pq);
    }

    let tt = v.ttblk.at(ttblk) >> (block_num * 4) & 0xf;
    if tt == TT_4X4 || tt == TT_8X4 {
        let idx = (block_cbp | (block_cbp >> 2)) & 3;
        if idx & 1 != 0 {
            vc1_v_loop_filter4(&mut plane.data, dst + 4 * linesize + 4, linesize, pq);
        }
        if idx & 2 != 0 {
            vc1_v_loop_filter4(&mut plane.data, dst + 4 * linesize, linesize, pq);
        }
    }
}

/// Per-block dispatch for the interlaced-field B deblocking drivers.
#[allow(clippy::too_many_arguments)]
fn b_v_intfi_call(
    v: &Vc1LoopFilterContext,
    frame: &mut Vc1Frame,
    i: i32,
    dest: isize,
    cbp: i64,
    ttblk: i64,
    flags: u32,
) {
    let plane = frame.plane(i);
    vc1_b_v_intfi_loop_filter(v, plane, dest, cbp, ttblk, flags, i);
}

/// Per-block dispatch for the interlaced-field B horizontal deblocking drivers.
#[allow(clippy::too_many_arguments)]
fn b_h_intfi_call(
    v: &Vc1LoopFilterContext,
    frame: &mut Vc1Frame,
    i: i32,
    dest: isize,
    cbp: i64,
    ttblk: i64,
    flags: u32,
) {
    let plane = frame.plane(i);
    vc1_b_h_intfi_loop_filter(v, plane, dest, cbp, ttblk, flags, i);
}

/// `ff_vc1_b_intfi_loop_filter`.
pub fn ff_vc1_b_intfi_loop_filter(v: &Vc1LoopFilterContext, frame: &mut Vc1Frame) {
    let block_count = v.block_count();
    let ls = v.linesize;
    let uvs = v.uvlinesize;
    let ms = v.mb_stride as i64;
    let mut flags: u32;

    if !v.first_slice_line {
        let dest = v.dest[0] - 16 * ls;
        let cbp = v.mb_x as i64 - ms;
        let ttblk = cbp;
        flags = if v.mb_y == v.start_mb_y + 1 { TOP_EDGE } else { 0 };
        for i in 0..block_count {
            let d = if i > 3 {
                v.dest[(i - 3) as usize] - 8 * uvs
            } else {
                dest
            };
            b_v_intfi_call(v, frame, i, d, cbp, ttblk, flags);
        }
    }
    if v.mb_y == v.end_mb_y - 1 {
        let dest = v.dest[0];
        let cbp = v.mb_x as i64;
        let ttblk = cbp;
        flags = if v.first_slice_line {
            TOP_EDGE | BOTTOM_EDGE
        } else {
            BOTTOM_EDGE
        };
        for i in 0..block_count {
            let d = if i > 3 {
                v.dest[(i - 3) as usize]
            } else {
                dest
            };
            b_v_intfi_call(v, frame, i, d, cbp, ttblk, flags);
        }
    }

    if !v.first_slice_line {
        let mut dest = v.dest[0] - 16 * ls - 16;
        let mut cbp = v.mb_x as i64 - ms - 1;
        let mut ttblk = cbp;
        if v.mb_x != 0 {
            flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8 * uvs - 8
                } else {
                    dest
                };
                b_h_intfi_call(v, frame, i, d, cbp, ttblk, flags);
            }
        }
        if v.mb_x == v.mb_width - 1 {
            dest += 16;
            cbp += 1;
            ttblk += 1;
            flags = if v.mb_x == 0 {
                LEFT_EDGE | RIGHT_EDGE
            } else {
                RIGHT_EDGE
            };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8 * uvs
                } else {
                    dest
                };
                b_h_intfi_call(v, frame, i, d, cbp, ttblk, flags);
            }
        }
    }
    if v.mb_y == v.end_mb_y - 1 {
        let mut dest = v.dest[0] - 16;
        let mut cbp = v.mb_x as i64 - 1;
        let mut ttblk = cbp;
        if v.mb_x != 0 {
            flags = if v.mb_x == 1 { LEFT_EDGE } else { 0 };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize] - 8
                } else {
                    dest
                };
                b_h_intfi_call(v, frame, i, d, cbp, ttblk, flags);
            }
        }
        if v.mb_x == v.mb_width - 1 {
            dest += 16;
            cbp += 1;
            ttblk += 1;
            flags = if v.mb_x == 0 {
                LEFT_EDGE | RIGHT_EDGE
            } else {
                RIGHT_EDGE
            };
            for i in 0..block_count {
                let d = if i > 3 {
                    v.dest[(i - 3) as usize]
                } else {
                    dest
                };
                b_h_intfi_call(v, frame, i, d, cbp, ttblk, flags);
            }
        }
    }
}

// ============================================================================
// Unit tests (scalar helpers + hand-computed kernel answers)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_addresses_negative_indices() {
        let mut g = Grid::<i64>::new(10, 5);
        for i in -5i64..5 {
            g.set(i, i * 100);
        }
        for i in -5i64..5 {
            assert_eq!(g.at(i), i * 100);
        }
        assert_eq!(g.len(), 10);
        *g.get_mut(-5) = 7;
        assert_eq!(g.at(-5), 7);
        g.fill(0);
        assert!(g.data.iter().all(|&x| x == 0));
    }

    #[test]
    fn plane_origin_and_mb_dest() {
        let p = Plane::new(16, 16, 8);
        assert_eq!(p.stride, 32);
        assert_eq!(p.origin(), 8 * 32 + 8);
        assert_eq!(p.mb_dest(0, 0, 16), p.origin());
        assert_eq!(p.mb_dest(1, 1, 16), p.origin() + 16 * 32 + 16);
        assert_eq!(p.mb_dest(0, 0, 8), p.origin());
        assert_eq!(p.data.len(), 32 * 32);
    }

    #[test]
    fn block_off_layout() {
        // (block_num & 2) * 4 * linesize + (block_num & 1) * 8
        assert_eq!(block_off(0, 0, 64), 0);
        assert_eq!(block_off(0, 1, 64), 8);
        assert_eq!(block_off(0, 2, 64), 8 * 64);
        assert_eq!(block_off(0, 3, 64), 8 * 64 + 8);
        assert_eq!(block_off(100, 2, 64), 100 + 8 * 64);
        assert_eq!(block_off(100, 5, 64), 108);
    }

    /// Hand-computed `vc1_v_s_overlap_c` answer: only `top[48] = 10` is
    /// non-zero, so `d1 = d2 = 10`, `rnd1 = 4`, `rnd2 = 3` give
    /// `top[48] = 9`, `top[56] = -1`, `bottom[0] = 1`, `bottom[8] = 1`.
    #[test]
    fn v_s_overlap_known_answer() {
        let mut top = [999i16; 64];
        let mut bottom = [999i16; 64];
        top[48] = 10;
        for i in 49..64 {
            top[i] = 0;
        }
        for i in 0..16 {
            bottom[i] = 0;
        }
        vc1_v_s_overlap(&mut top, &mut bottom);
        assert_eq!(top[48], 9);
        assert_eq!(top[56], -1);
        assert_eq!(bottom[0], 1);
        assert_eq!(bottom[8], 1);
        for i in 49..56 {
            assert_eq!(top[i], 0);
        }
        for i in 57..64 {
            assert_eq!(top[i], 0);
        }
        for i in 1..8 {
            assert_eq!(bottom[i], 0);
        }
        for i in 9..16 {
            assert_eq!(bottom[i], 0);
        }
        for i in 0..48 {
            assert_eq!(top[i], 999);
        }
        for i in 16..64 {
            assert_eq!(bottom[i], 999);
        }
    }

    /// Hand-computed `vc1_h_s_overlap_c` answer with `flags = 1`: only
    /// `left[6] = 10` is non-zero, so `left[6] = 9`, `left[7] = -1`,
    /// `right[0] = 1`, `right[1] = 1`.
    #[test]
    fn h_s_overlap_known_answer() {
        let mut left = [0i16; 64];
        let mut right = [0i16; 64];
        left[6] = 10;
        vc1_h_s_overlap(&mut left, &mut right, 8, 8, 1);
        assert_eq!(left[6], 9);
        assert_eq!(left[7], -1);
        assert_eq!(right[0], 1);
        assert_eq!(right[1], 1);
        for i in 8..64 {
            assert_eq!(left[i], 0);
        }
        for i in 2..64 {
            assert_eq!(right[i], 0);
        }
    }

    #[test]
    fn loop_filter_kernels_deterministic() {
        // Non-periodic pseudo-random data (xorshift32) so the deblocking
        // decision actually fires; a stride-periodic pattern would be a no-op.
        let mut base = vec![0u8; 4096];
        let mut state = 0x1234_5678u32;
        for v in base.iter_mut() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *v = (state & 0x3F) as u8;
        }
        let mut a = base.clone();
        let mut b = base.clone();
        vc1_v_loop_filter8(&mut a, 288, 64, 127);
        vc1_v_loop_filter8(&mut b, 288, 64, 127);
        assert_eq!(a, b, "vc1_v_loop_filter8 must be deterministic");
        assert_ne!(a, base, "vc1_v_loop_filter8 must change pixels");

        let mut c = base.clone();
        let mut d = base.clone();
        vc1_h_loop_filter8(&mut c, 288, 64, 127);
        vc1_h_loop_filter8(&mut d, 288, 64, 127);
        assert_eq!(c, d, "vc1_h_loop_filter8 must be deterministic");
        assert_ne!(c, base, "vc1_h_loop_filter8 must change pixels");

        for (f, name) in [
            (vc1_v_loop_filter4 as fn(&mut [u8], isize, isize, i32), "v4"),
            (vc1_h_loop_filter4, "h4"),
            (vc1_v_loop_filter16, "v16"),
            (vc1_h_loop_filter16, "h16"),
        ] {
            let mut x = base.clone();
            let mut y = base.clone();
            f(&mut x, 288, 64, 127);
            f(&mut y, 288, 64, 127);
            assert_eq!(x, y, "{name} must be deterministic");
        }
    }
}
