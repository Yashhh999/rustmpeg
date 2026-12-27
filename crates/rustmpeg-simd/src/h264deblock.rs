//! H.264/AVC deblocking-filter kernels from `libavcodec/x86/h264_deblock.asm`
//! (`FFmpeg` release/9.1, x264-derived MMX/SSE2/AVX code) and the C reference
//! in `libavcodec/h264_loopfilter.c` (the file `libavcodec/h264deblock.c` was
//! merged into on release/9.1) plus `libavcodec/h264dsp_template.c`.
//!
//! # Upstream surface
//!
//! The 8-bit `H264DSPContext` loop-filter entry points (all `uint8_t *pix,
//! ptrdiff_t stride, int alpha, int beta[, int8_t *tc0]`):
//!
//! ```text
//! ff_deblock_v_luma_8 / ff_deblock_h_luma_8 / ff_deblock_h_luma_mbaff_8
//! ff_deblock_v_luma_intra_8 / ff_deblock_h_luma_intra_8
//! ff_deblock_v_chroma_8 / ff_deblock_h_chroma_8 / ff_deblock_h_chroma422_8
//! ff_deblock_v_chroma_intra_8 / ff_deblock_h_chroma_intra_8
//! ff_deblock_h_chroma422_intra_8
//! ff_h264_loop_filter_strength_mmxext
//! ```
//!
//! `h_loop_filter_luma_mbaff_intra`, `h_loop_filter_chroma_mbaff`,
//! `h_loop_filter_chroma422_mbaff`, `h_loop_filter_chroma_mbaff_intra` and
//! `h_loop_filter_chroma422_mbaff_intra` are C-only on release/9.1 (no asm);
//! they are ported from `h264dsp_template.c` as scalar + SIMD too.
//!
//! The asm processes fixed blocks: luma edges are 16 pixels wide (4 groups of
//! 4, one `tc0[i]` per group), chroma 4:2:0 edges are 8 pixels (4 groups of 2),
//! chroma 4:2:2 horizontal edges are 16 rows, MBAFF luma horizontal edges are
//! 8 rows and MBAFF chroma horizontal edges are 4 (4:2:0) / 8 (4:2:2) rows.
//! The Rust API generalizes the loop bound (`width` for vertical filters,
//! `height` for horizontal ones) so every vector tail can be exercised; the
//! `tc0` group pattern repeats every `4 * inner_iters` pixels/rows.  The
//! fixed-size wrappers use the upstream constants.
//!
//! # C reference arithmetic (`h264dsp_template.c`, BIT_DEPTH 8)
//!
//! Inter luma, per pixel (`p2 p1 p0 | q0 q1 q2`, `tc = tc0[i]`):
//!
//! ```text
//! if tc < 0: skip the whole tc0 group
//! if |p0-q0| < alpha && |p1-p0| < beta && |q1-q0| < beta:
//!     if |p2-p0| < beta:  if tc != 0: p1 = p1 + clip((p2 + ((p0+q0+1)>>1))>>1 - p1, -tc, tc)
//!                         tc++
//!     if |q2-q0| < beta:  if tc != 0: q1 = q1 + clip((q2 + ((p0+q0+1)>>1))>>1 - q1, -tc, tc)
//!                         tc++
//!     d = clip((((q0-p0)*4) + (p1-q1) + 4) >> 3, -tc, tc)   # original p1/q1
//!     p0 = clip_pixel(p0 + d);  q0 = clip_pixel(q0 - d)
//! ```
//!
//! Inter chroma: same but no p1/q1 update, `tc = tc0[i]` and the group is
//! skipped when `tc <= 0` (the caller passes `tc0_table[...]+1`).
//!
//! Intra luma (`p3 p2 p1 p0 | q0 q1 q2 q3`):
//!
//! ```text
//! if |p0-q0| < alpha && |p1-p0| < beta && |q1-q0| < beta:
//!     if |p0-q0| < (alpha>>2)+2:
//!         if |p2-p0| < beta:
//!             p0 = (p2 + 2*p1 + 2*p0 + 2*q0 + q1 + 4) >> 3
//!             p1 = (p2 + p1 + p0 + q0 + 2) >> 2
//!             p2 = (2*p3 + 3*p2 + p1 + p0 + q0 + 4) >> 3
//!         else: p0 = (2*p1 + p0 + q1 + 2) >> 2
//!         if |q2-q0| < beta:
//!             q0 = (p1 + 2*p0 + 2*q0 + 2*q1 + q2 + 4) >> 3
//!             q1 = (p0 + q0 + q1 + q2 + 2) >> 2
//!             q2 = (2*q3 + 3*q2 + q1 + q0 + p0 + 4) >> 3
//!         else: q0 = (2*q1 + q0 + p1 + 2) >> 2
//!     else:
//!         p0 = (2*p1 + p0 + q1 + 2) >> 2
//!         q0 = (2*q1 + q0 + p1 + 2) >> 2
//! ```
//!
//! Intra chroma: only `p1 p0 | q0 q1`, `p0 = (2*p1+p0+q1+2)>>2`,
//! `q0 = (2*q1+q0+p1+2)>>2`.
//!
//! All shifts are arithmetic (floor); every sum is non-negative so the
//! `>>` is plain floor division.  `av_clip_pixel` clamps to `[0,255]`.
//!
//! # Buffer contract
//!
//! The C API takes a raw `pix` pointer; the Rust API takes the whole plane
//! (`buf`) plus the byte offset of `pix` inside it (`src`).  `stride` is a
//! signed `isize` (negative strides supported, like `ptrdiff_t`).  `width`
//! (vertical) / `height` (horizontal) generalize the upstream loop bounds.
//!
//! Every byte read or written must lie inside `buf`; the safe entry points
//! validate this and panic otherwise.  The SIMD kernels additionally assume
//! the filtered rows are disjoint:
//!
//! * vertical: `|stride| >= width` (the row window is `width` bytes), or
//!   `stride == 0`.  With `stride == 0` all six/seven "rows" alias the same
//!   `width` bytes, but every column is independent and the filter is a
//!   per-column no-op (`p0 == q0` etc.), so the vector kernel matches C.
//! * horizontal: `|stride| >= 8` (luma: the transpose loads 8 bytes per row
//!   at `pix-4`), `|stride| >= 4` (chroma: 4 bytes at `pix-2`).
//!   `stride == 0` is **not** supported: all rows alias the same bytes and
//!   the C reference's sequential in-place passes are not idempotent, so the
//!   vector kernel (like the upstream asm) cannot reproduce them.
//!
//! For smaller non-zero strides the C reference has cross-row read-modify-
//! write dependencies that the vector kernels (like the upstream asm) do not
//! reproduce.  The safe dispatch entry points detect those cases and fall
//! back to the scalar reference, so they are always bit-exact with C; only
//! the `unsafe` SIMD kernels require the disjoint-row contract.
//!
//! # Documented limits
//!
//! * `alpha`/`beta` are passed through verbatim (the decoder computes them
//!   from `ALPHA_TABLE`/`BETA_TABLE`; the C reference has UB for out-of-range
//!   indices).  `tc0` is `i8`; luma skips a group when `tc0[i] < 0`, chroma
//!   when `tc0[i] <= 0`.
//! * `width`/`height` are generalized loop bounds; upstream hardcodes
//!   16/8/4/2/1.  The `tc0` pattern repeats every `4*inner_iters`.
//! * Overlapping rows (see above) are outside the SIMD contract.
//! * No alignment requirements: all loads/stores are unaligned.
//!
//! # Traps
//!
//! * The C `/` truncates toward zero; the asm takes `|n| >> 3` and re-applies
//!   the sign.  The scalar reference uses C `/` exactly; the SIMD lanes
//!   compute the same `d` in 16-bit two's-complement (arithmetic `>> 3`).
//! * `p0`/`q0` are clamped to `[0,255]` (`av_clip_pixel`), while the asm's
//!   `paddusb`/`psubusb` saturate.  The p1/q1 clip bounds can exceed the byte
//!   range but the clipped value is always in `[0,255]`.
//! * The asm's `pavgb`-based delta identity: `m3+m4-161 == d` where
//!   `d = ((q0-p0)*4 + (p1-q1) + 4) >> 3`; the Rust SIMD computes `d`
//!   directly in 16-bit lanes (same value, easier to verify).
//! * `loop_filter_strength`: the upstream MMX asm computes the bidir mask as
//!   `(A|B|C1|D) & (E|F)` (see `check_mv` below); the C `check_mv` is exactly
//!   equivalent because its `if (v)` block returns `E|F`, never `v`.  The
//!   scalar oracle additionally honours the C's `ref[0][b] != -1` guard
//!   (always true in the decoder's calling context); the SIMD matches the
//!   scalar for all inputs, including adversarial `ref == -1`.
//! * The mv comparison `mv[b][0]-mv[bn][0]+3 >= 7U` (unsigned) is exactly
//!   `|dx| >= 4`; the asm's `paddb limit`/`psubusb 2*limit` byte trick is
//!   equivalent for every int16 difference (the `packsswb` saturation
//!   preserves the `|d| >= limit+1` property).  The Rust SIMD uses the
//!   direct `|dx| >= 4` / `|dy| >= mvy_limit` form.
//! * `ff_h264_loop_filter_strength` dir=0: the upstream MMX asm computes
//!   row-wise and transposes `bS[0]` at the end, and its mask-skip reuses
//!   the previous *row*'s `m0` register.  That is only equivalent to the C
//!   `check_mv` + per-*edge* skip (the oracle) in the decoder's calling
//!   context (`mask_mv0 != 0` implies both MBs are 16x16/8x16, so the
//!   mv/ref check is uniform across vertical edges).  For adversarial
//!   standalone inputs the two differ; the Rust port (scalar AND SIMD)
//!   follows the C column-wise per-edge semantics, so it is bit-exact with
//!   the C reference for all inputs.  The SIMD gathers the stride-8
//!   column pairs with `gather4b_stride8`/`gather4mv_stride8`.
//! * The C `check_mv`'s `if (v)` block returns `E|F` (never `v`), which is
//!   why the bidir formula is a pure `(same) & (cross)` mask.

use crate::dispatch::{has_avx2, has_sse2};

// # Tables (`libavcodec/h264_loopfilter.c`)
//
// Indexed by `qp + slice_alpha_c0_offset` / `qp + slice_beta_offset`
// (`index_a` / `index_b` in `filter_mb_edgev`); the decoder guarantees the
// index is in `0..156`.  Exposed for the codec crate and the oracle tests.

pub const ALPHA_TABLE: [u8; 156] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17,
    20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113,
    127, 144, 162, 182, 203, 226, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];

pub const BETA_TABLE: [u8; 156] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14,
    15, 15, 16, 16, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
];

pub const TC0_TABLE: [[i8; 4]; 156] = [
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 1],
    [-1, 0, 0, 1],
    [-1, 0, 0, 1],
    [-1, 0, 0, 1],
    [-1, 0, 1, 1],
    [-1, 0, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, 1, 2],
    [-1, 1, 1, 2],
    [-1, 1, 1, 2],
    [-1, 1, 1, 2],
    [-1, 1, 2, 3],
    [-1, 1, 2, 3],
    [-1, 2, 2, 3],
    [-1, 2, 2, 4],
    [-1, 2, 3, 4],
    [-1, 2, 3, 4],
    [-1, 3, 3, 5],
    [-1, 3, 4, 6],
    [-1, 3, 4, 6],
    [-1, 4, 5, 7],
    [-1, 4, 5, 8],
    [-1, 4, 6, 9],
    [-1, 5, 7, 10],
    [-1, 6, 8, 11],
    [-1, 6, 8, 13],
    [-1, 7, 10, 14],
    [-1, 8, 11, 16],
    [-1, 9, 12, 18],
    [-1, 10, 13, 20],
    [-1, 11, 15, 23],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
];


// ---------------------------------------------------------------- scalar

/// `av_clip` (C truncation-free clamp).
#[inline]
#[must_use]
fn clip3(x: i32, lo: i32, hi: i32) -> i32 {
    x.clamp(lo, hi)
}

/// `av_clip_pixel`.
#[inline]
#[must_use]
fn clip_pixel(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// `check_mv` (`libavcodec/h264_loopfilter.c`), literal transcription.
///
/// `mv_diff` is the C `mv[b][0] - mv[bn][0] + 3 >= 7U |
/// FFABS(mv[b][1] - mv[bn][1]) >= mvy_limit` (the unsigned test is exactly
/// `|dx| >= 4`).
#[inline]
fn mv_diff(m: [i16; 2], n: [i16; 2], mvy_limit: i32) -> i32 {
    let dx = m[0] as i32 - n[0] as i32;
    let dy = m[1] as i32 - n[1] as i32;
    (((dx + 3) as u32) >= 7) as i32 | ((dy.abs() as i32) >= mvy_limit) as i32
}

/// Literal `check_mv` (libavcodec/h264_loopfilter.c).  `list_count == 2` is
/// `bidir`.
#[inline]
fn check_mv(
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    b_idx: usize,
    bn_idx: usize,
    mvy_limit: i32,
    bidir: bool,
) -> i32 {
    let mut v = (refs[0][b_idx] != refs[0][bn_idx]) as i32;
    if v == 0 && refs[0][b_idx] != -1 {
        v = mv_diff(mv[0][b_idx], mv[0][bn_idx], mvy_limit);
    }
    if bidir {
        if v == 0 {
            v = (refs[1][b_idx] != refs[1][bn_idx]) as i32
                | mv_diff(mv[1][b_idx], mv[1][bn_idx], mvy_limit);
        }
        if v != 0 {
            if (refs[0][b_idx] != refs[1][bn_idx]) | (refs[1][b_idx] != refs[0][bn_idx]) {
                return 1;
            }
            return mv_diff(mv[0][b_idx], mv[1][bn_idx], mvy_limit)
                | mv_diff(mv[1][b_idx], mv[0][bn_idx], mvy_limit);
        }
    }
    v
}

/// `ff_h264_loop_filter_strength_mmxext` (`libavcodec/x86/h264_deblock.asm`),
/// scalar transcription of the MMX algorithm with the C `check_mv` oracle.
///
/// `bs[dir][edge][i]` (`dir` 0 = vertical edges, 1 = horizontal).  The asm
/// iterates dir=1 first (mask zeroed per edge) then dir=0 (the `m0` register
/// persists across the mask-skip, reproducing the upstream optimization);
/// `bs[0]` is computed column-wise here so no final transpose is needed.
pub fn loop_filter_strength_scalar(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: bool,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: bool,
) {
    let mvy_limit = if field { 2 } else { 4 };
    // dir = 1 (horizontal edges): b_idx = 8*edge, loc = 12 + i + 8*edge.
    let mut edge = 0i32;
    while edge < edges {
        let mut mv_or = [0i32; 4]; // pxor m0, m0 (mask_dir == 0)
        if edge & mask_mv1 == 0 {
            for i in 0..4usize {
                let loc = 12 + i + 8 * edge as usize;
                mv_or[i] = check_mv(refs, mv, loc, loc - 8, mvy_limit, bidir);
            }
        }
        for i in 0..4usize {
            let loc = 12 + i + 8 * edge as usize;
            let nnz_or = (nnz[loc] | nnz[loc - 8]).min(1) as i16;
            bs[1][edge as usize][i] = ((nnz_or << 1) as i16).max(mv_or[i] as i16);
        }
        edge += step;
    }
    // dir = 0 (vertical edges): b_idx = 8*edge, loc = 12 + edge + 8*i.
    // The asm's m0 register persists across the mask-skip; reproduce it.
    let mut prev_mv_or = [0i32; 4];
    for edge in 0..4usize {
        let mut mv_or = prev_mv_or;
        if (edge as i32) & mask_mv0 == 0 {
            for i in 0..4usize {
                let loc = 12 + edge + 8 * i;
                mv_or[i] = check_mv(refs, mv, loc, loc - 1, mvy_limit, bidir);
            }
            prev_mv_or = mv_or;
        }
        for i in 0..4usize {
            let loc = 12 + edge + 8 * i;
            let nnz_or = (nnz[loc] | nnz[loc - 1]).min(1) as i16;
            bs[0][edge][i] = ((nnz_or << 1) as i16).max(mv_or[i] as i16);
        }
    }
}

/// Vertical inter luma, columns `x0..x1` (C `h264_loop_filter_luma`,
/// `xstride = stride`, `ystride = 1`, `inner_iters` groups).
fn v_luma_inter_range(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    x0: usize,
    x1: usize,
    inner_iters: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in x0..x1 {
        let tc_orig = tc0[(x / inner_iters) % 4] as i32;
        if tc_orig < 0 {
            continue;
        }
        let base = base0 + x as i64;
        let p2 = buf[(base - 3 * st) as usize] as i32;
        let p1 = buf[(base - 2 * st) as usize] as i32;
        let p0 = buf[(base - st) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + st) as usize] as i32;
        let q2 = buf[(base + 2 * st) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let mut tc = tc_orig;
            let mut p1n = p1;
            let mut q1n = q1;
            if (p2 - p0).abs() < beta {
                if tc_orig != 0 {
                    p1n = p1
                        + clip3(
                            ((p2 + ((p0 + q0 + 1) >> 1)) >> 1) - p1,
                            -tc_orig,
                            tc_orig,
                        );
                }
                tc += 1;
            }
            if (q2 - q0).abs() < beta {
                if tc_orig != 0 {
                    q1n = q1
                        + clip3(
                            ((q2 + ((p0 + q0 + 1) >> 1)) >> 1) - q1,
                            -tc_orig,
                            tc_orig,
                        );
                }
                tc += 1;
            }
            let d = clip3((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - 2 * st) as usize] = clip_pixel(p1n);
            buf[(base - st) as usize] = clip_pixel(p0 + d);
            buf[base as usize] = clip_pixel(q0 - d);
            buf[(base + st) as usize] = clip_pixel(q1n);
        }
    }
}

/// Vertical inter chroma, columns `x0..x1` (C `h264_loop_filter_chroma`,
/// `xstride = stride`, `ystride = 1`).
fn v_chroma_inter_range(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    x0: usize,
    x1: usize,
    inner_iters: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in x0..x1 {
        let tc = tc0[(x / inner_iters) % 4] as i32;
        if tc <= 0 {
            continue;
        }
        let base = base0 + x as i64;
        let p1 = buf[(base - 2 * st) as usize] as i32;
        let p0 = buf[(base - st) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + st) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let delta = clip3((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - st) as usize] = clip_pixel(p0 + delta);
            buf[base as usize] = clip_pixel(q0 - delta);
        }
    }
}

/// Horizontal inter luma, rows `y0..y1` (C `h264_loop_filter_luma`,
/// `xstride = 1`, `ystride = stride`).
fn h_luma_inter_range(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    y0: usize,
    y1: usize,
    inner_iters: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in y0..y1 {
        let tc_orig = tc0[(y / inner_iters) % 4] as i32;
        if tc_orig < 0 {
            continue;
        }
        let base = base0 + y as i64 * st;
        let p2 = buf[(base - 3) as usize] as i32;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        let q2 = buf[(base + 2) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let mut tc = tc_orig;
            let mut p1n = p1;
            let mut q1n = q1;
            if (p2 - p0).abs() < beta {
                if tc_orig != 0 {
                    p1n = p1
                        + clip3(
                            ((p2 + ((p0 + q0 + 1) >> 1)) >> 1) - p1,
                            -tc_orig,
                            tc_orig,
                        );
                }
                tc += 1;
            }
            if (q2 - q0).abs() < beta {
                if tc_orig != 0 {
                    q1n = q1
                        + clip3(
                            ((q2 + ((p0 + q0 + 1) >> 1)) >> 1) - q1,
                            -tc_orig,
                            tc_orig,
                        );
                }
                tc += 1;
            }
            let d = clip3((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - 2) as usize] = clip_pixel(p1n);
            buf[(base - 1) as usize] = clip_pixel(p0 + d);
            buf[base as usize] = clip_pixel(q0 - d);
            buf[(base + 1) as usize] = clip_pixel(q1n);
        }
    }
}

/// Horizontal inter chroma, rows `y0..y1` (C `h264_loop_filter_chroma`,
/// `xstride = 1`, `ystride = stride`).
fn h_chroma_inter_range(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    y0: usize,
    y1: usize,
    inner_iters: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in y0..y1 {
        let tc = tc0[(y / inner_iters) % 4] as i32;
        if tc <= 0 {
            continue;
        }
        let base = base0 + y as i64 * st;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let delta = clip3((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            buf[(base - 1) as usize] = clip_pixel(p0 + delta);
            buf[base as usize] = clip_pixel(q0 - delta);
        }
    }
}

/// Vertical intra luma, columns `x0..x1` (C `h264_loop_filter_luma_intra`,
/// `xstride = stride`, `ystride = 1`).
fn v_luma_intra_range(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    x0: usize,
    x1: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in x0..x1 {
        let base = base0 + x as i64;
        let p3 = buf[(base - 4 * st) as usize] as i32;
        let p2 = buf[(base - 3 * st) as usize] as i32;
        let p1 = buf[(base - 2 * st) as usize] as i32;
        let p0 = buf[(base - st) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + st) as usize] as i32;
        let q2 = buf[(base + 2 * st) as usize] as i32;
        let q3 = buf[(base + 3 * st) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            if (p0 - q0).abs() < (alpha >> 2) + 2 {
                let (p0n, p1n, p2n) = if (p2 - p0).abs() < beta {
                    (
                        (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3,
                        (p2 + p1 + p0 + q0 + 2) >> 2,
                        (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3,
                    )
                } else {
                    ((2 * p1 + p0 + q1 + 2) >> 2, p1, p2)
                };
                let (q0n, q1n, q2n) = if (q2 - q0).abs() < beta {
                    (
                        (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3,
                        (p0 + q0 + q1 + q2 + 2) >> 2,
                        (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3,
                    )
                } else {
                    ((2 * q1 + q0 + p1 + 2) >> 2, q1, q2)
                };
                buf[(base - 3 * st) as usize] = p2n as u8;
                buf[(base - 2 * st) as usize] = p1n as u8;
                buf[(base - st) as usize] = p0n as u8;
                buf[base as usize] = q0n as u8;
                buf[(base + st) as usize] = q1n as u8;
                buf[(base + 2 * st) as usize] = q2n as u8;
            } else {
                buf[(base - st) as usize] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                buf[base as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
        }
    }
}

/// Vertical intra chroma, columns `x0..x1` (C `h264_loop_filter_chroma_intra`,
/// `xstride = stride`, `ystride = 1`).
fn v_chroma_intra_range(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    x0: usize,
    x1: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for x in x0..x1 {
        let base = base0 + x as i64;
        let p1 = buf[(base - 2 * st) as usize] as i32;
        let p0 = buf[(base - st) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + st) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            buf[(base - st) as usize] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            buf[base as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

/// Horizontal intra luma, rows `y0..y1` (C `h264_loop_filter_luma_intra`,
/// `xstride = 1`, `ystride = stride`).
fn h_luma_intra_range(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    y0: usize,
    y1: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in y0..y1 {
        let base = base0 + y as i64 * st;
        let p3 = buf[(base - 4) as usize] as i32;
        let p2 = buf[(base - 3) as usize] as i32;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        let q2 = buf[(base + 2) as usize] as i32;
        let q3 = buf[(base + 3) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            if (p0 - q0).abs() < (alpha >> 2) + 2 {
                let (p0n, p1n, p2n) = if (p2 - p0).abs() < beta {
                    (
                        (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3,
                        (p2 + p1 + p0 + q0 + 2) >> 2,
                        (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3,
                    )
                } else {
                    ((2 * p1 + p0 + q1 + 2) >> 2, p1, p2)
                };
                let (q0n, q1n, q2n) = if (q2 - q0).abs() < beta {
                    (
                        (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3,
                        (p0 + q0 + q1 + q2 + 2) >> 2,
                        (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3,
                    )
                } else {
                    ((2 * q1 + q0 + p1 + 2) >> 2, q1, q2)
                };
                buf[(base - 3) as usize] = p2n as u8;
                buf[(base - 2) as usize] = p1n as u8;
                buf[(base - 1) as usize] = p0n as u8;
                buf[base as usize] = q0n as u8;
                buf[(base + 1) as usize] = q1n as u8;
                buf[(base + 2) as usize] = q2n as u8;
            } else {
                buf[(base - 1) as usize] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                buf[base as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
        }
    }
}

/// Horizontal intra chroma, rows `y0..y1` (C `h264_loop_filter_chroma_intra`,
/// `xstride = 1`, `ystride = stride`).
fn h_chroma_intra_range(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    y0: usize,
    y1: usize,
) {
    let st = stride as i64;
    let base0 = src as i64;
    for y in y0..y1 {
        let base = base0 + y as i64 * st;
        let p1 = buf[(base - 2) as usize] as i32;
        let p0 = buf[(base - 1) as usize] as i32;
        let q0 = buf[base as usize] as i32;
        let q1 = buf[(base + 1) as usize] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            buf[(base - 1) as usize] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            buf[base as usize] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

// ------------------------------------------------- public scalar wrappers

/// Scalar C reference, vertical inter luma, `width` columns (upstream 16).
pub fn deblock_v_luma_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
) {
    v_luma_inter_range(buf, src, stride, alpha, beta, tc0, 0, width, 4);
}

/// Scalar C reference, horizontal inter luma, `height` rows (upstream 16).
pub fn deblock_h_luma_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    h_luma_inter_range(buf, src, stride, alpha, beta, tc0, 0, height, 4);
}

/// Scalar C reference, horizontal inter luma MBAFF, `height` rows (upstream 8).
pub fn deblock_h_luma_mbaff_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    h_luma_inter_range(buf, src, stride, alpha, beta, tc0, 0, height, 2);
}

/// Scalar C reference, vertical intra luma, `width` columns (upstream 16).
pub fn deblock_v_luma_intra_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    v_luma_intra_range(buf, src, stride, alpha, beta, 0, width);
}

/// Scalar C reference, horizontal intra luma, `height` rows (upstream 16).
pub fn deblock_h_luma_intra_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    h_luma_intra_range(buf, src, stride, alpha, beta, 0, height);
}

/// Scalar C reference, horizontal intra luma MBAFF, `height` rows (upstream 8).
pub fn deblock_h_luma_mbaff_intra_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    h_luma_intra_range(buf, src, stride, alpha, beta, 0, height);
}

/// Scalar C reference, vertical inter chroma, `width` columns (upstream 8).
pub fn deblock_v_chroma_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
) {
    v_chroma_inter_range(buf, src, stride, alpha, beta, tc0, 0, width, 2);
}

/// Scalar C reference, horizontal inter chroma, `height` rows (upstream 8).
pub fn deblock_h_chroma_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    h_chroma_inter_range(buf, src, stride, alpha, beta, tc0, 0, height, 2);
}

/// Scalar C reference, horizontal inter chroma 4:2:2, `height` rows (upstream 16).
pub fn deblock_h_chroma422_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    h_chroma_inter_range(buf, src, stride, alpha, beta, tc0, 0, height, 4);
}

/// Scalar C reference, horizontal inter chroma MBAFF, `height` rows (upstream 4).
pub fn deblock_h_chroma_mbaff_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    h_chroma_inter_range(buf, src, stride, alpha, beta, tc0, 0, height, 1);
}

/// Scalar C reference, horizontal inter chroma 4:2:2 MBAFF, `height` rows (upstream 8).
pub fn deblock_h_chroma422_mbaff_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    h_chroma_inter_range(buf, src, stride, alpha, beta, tc0, 0, height, 2);
}

/// Scalar C reference, vertical intra chroma, `width` columns (upstream 8).
pub fn deblock_v_chroma_intra_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    v_chroma_intra_range(buf, src, stride, alpha, beta, 0, width);
}

/// Scalar C reference, horizontal intra chroma, `height` rows (upstream 8).
pub fn deblock_h_chroma_intra_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    h_chroma_intra_range(buf, src, stride, alpha, beta, 0, height);
}

/// Scalar C reference, horizontal intra chroma 4:2:2, `height` rows (upstream 16).
pub fn deblock_h_chroma422_intra_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    h_chroma_intra_range(buf, src, stride, alpha, beta, 0, height);
}

/// Scalar C reference, horizontal intra chroma MBAFF, `height` rows (upstream 4).
pub fn deblock_h_chroma_mbaff_intra_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    h_chroma_intra_range(buf, src, stride, alpha, beta, 0, height);
}

/// Scalar C reference, horizontal intra chroma 4:2:2 MBAFF, `height` rows (upstream 8).
pub fn deblock_h_chroma422_mbaff_intra_scalar(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    h_chroma_intra_range(buf, src, stride, alpha, beta, 0, height);
}

// ---------------------------------------------------------------- validation

/// Lowest/highest byte offset touched by a vertical filter with row offsets
/// `rows_lo..=rows_hi` (negative) and a `width`-byte row window.
#[inline]
#[must_use]
fn v_range(src: usize, stride: isize, width: usize, rows_lo: i64, rows_hi: i64) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let w = i64::try_from(width).unwrap_or(i64::MAX);
    let mut lo = base;
    let mut hi = base.saturating_add(w).saturating_sub(1);
    for k in rows_lo..=rows_hi {
        let d = k.saturating_mul(st);
        lo = lo.min(base.saturating_add(d));
        hi = hi.max(base.saturating_add(d).saturating_add(w).saturating_sub(1));
    }
    (lo, hi)
}

/// Lowest/highest byte offset touched by a horizontal filter with a
/// `[cols_lo, cols_hi]` column window and `height` rows.
#[inline]
#[must_use]
fn h_range(src: usize, stride: isize, height: usize, cols_lo: i64, cols_hi: i64) -> (i64, i64) {
    let base = src as i64;
    let st = stride as i64;
    let h = i64::try_from(height).unwrap_or(i64::MAX);
    let last = h.saturating_sub(1).saturating_mul(st);
    let (lo_row, hi_row) = if st >= 0 { (0, last) } else { (last, 0) };
    (
        base.saturating_add(lo_row).saturating_add(cols_lo),
        base.saturating_add(hi_row).saturating_add(cols_hi),
    )
}

#[cold]
fn oob(kind: &str, lo: i64, hi: i64, len: usize) -> ! {
    panic!(
        "h264 deblock {kind}: access out of bounds (range {lo}..={hi}, len {len})"
    );
}

#[inline]
fn check_range(len: usize, lo: i64, hi: i64, kind: &str) {
    if lo < 0 || hi >= i64::try_from(len).unwrap_or(i64::MAX) {
        oob(kind, lo, hi, len);
    }
}

// ---------------------------------------------------------------- dispatch

/// Runtime-dispatched vertical inter luma, `width` columns (upstream 16).
///
/// Falls back to the scalar reference when the effective CPU flags (see
/// [`crate::dispatch`]) do not advertise SSE2/AVX2 or when the rows overlap
/// (`0 < |stride| < width`), where the C reference's cross-column
/// read-modify-write dependencies require the sequential path.
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_v_luma_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
) {
    check_range(buf.len(), v_range(src, stride, width, -3, 2).0, v_range(src, stride, width, -3, 2).1, "v luma");
    if stride != 0 && width > stride.unsigned_abs() {
        deblock_v_luma_scalar(buf, src, stride, alpha, beta, tc0, width);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_v_luma_avx2_inner(buf, src, stride, alpha, beta, tc0, width, 4) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_v_luma_sse2_inner(buf, src, stride, alpha, beta, tc0, width, 4) };
            return;
        }
    }
    deblock_v_luma_scalar(buf, src, stride, alpha, beta, tc0, width);
}

/// Runtime-dispatched horizontal inter luma, `height` rows (upstream 16).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_luma_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -4, 3).0, h_range(src, stride, height, -4, 3).1, "h luma");
    if stride == 0 || stride.unsigned_abs() < 8 {
        deblock_h_luma_scalar(buf, src, stride, alpha, beta, tc0, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_luma_avx2_inner(buf, src, stride, alpha, beta, tc0, height, 4) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_luma_sse2_inner(buf, src, stride, alpha, beta, tc0, height, 4) };
            return;
        }
    }
    deblock_h_luma_scalar(buf, src, stride, alpha, beta, tc0, height);
}

/// Runtime-dispatched horizontal inter luma MBAFF, `height` rows (upstream 8).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_luma_mbaff_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -4, 3).0, h_range(src, stride, height, -4, 3).1, "h luma mbaff");
    if stride == 0 || stride.unsigned_abs() < 8 {
        deblock_h_luma_mbaff_scalar(buf, src, stride, alpha, beta, tc0, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_luma_avx2_inner(buf, src, stride, alpha, beta, tc0, height, 2) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_luma_sse2_inner(buf, src, stride, alpha, beta, tc0, height, 2) };
            return;
        }
    }
    deblock_h_luma_mbaff_scalar(buf, src, stride, alpha, beta, tc0, height);
}

/// Runtime-dispatched vertical intra luma, `width` columns (upstream 16).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_v_luma_intra_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    check_range(buf.len(), v_range(src, stride, width, -4, 3).0, v_range(src, stride, width, -4, 3).1, "v luma intra");
    if stride != 0 && width > stride.unsigned_abs() {
        deblock_v_luma_intra_scalar(buf, src, stride, alpha, beta, width);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_v_luma_intra_avx2(buf, src, stride, alpha, beta, width) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_v_luma_intra_sse2(buf, src, stride, alpha, beta, width) };
            return;
        }
    }
    deblock_v_luma_intra_scalar(buf, src, stride, alpha, beta, width);
}

/// Runtime-dispatched horizontal intra luma, `height` rows (upstream 16).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_luma_intra_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -4, 3).0, h_range(src, stride, height, -4, 3).1, "h luma intra");
    if stride == 0 || stride.unsigned_abs() < 8 {
        deblock_h_luma_intra_scalar(buf, src, stride, alpha, beta, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_luma_intra_avx2(buf, src, stride, alpha, beta, height) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_luma_intra_sse2(buf, src, stride, alpha, beta, height) };
            return;
        }
    }
    deblock_h_luma_intra_scalar(buf, src, stride, alpha, beta, height);
}

/// Runtime-dispatched horizontal intra luma MBAFF, `height` rows (upstream 8).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_luma_mbaff_intra_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -4, 3).0, h_range(src, stride, height, -4, 3).1, "h luma mbaff intra");
    if stride == 0 || stride.unsigned_abs() < 8 {
        deblock_h_luma_mbaff_intra_scalar(buf, src, stride, alpha, beta, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_luma_intra_avx2(buf, src, stride, alpha, beta, height) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_luma_intra_sse2(buf, src, stride, alpha, beta, height) };
            return;
        }
    }
    deblock_h_luma_mbaff_intra_scalar(buf, src, stride, alpha, beta, height);
}

/// Runtime-dispatched vertical inter chroma, `width` columns (upstream 8).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_v_chroma_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
) {
    check_range(buf.len(), v_range(src, stride, width, -2, 1).0, v_range(src, stride, width, -2, 1).1, "v chroma");
    if stride != 0 && width > stride.unsigned_abs() {
        deblock_v_chroma_scalar(buf, src, stride, alpha, beta, tc0, width);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_v_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, width, 2) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_v_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, width, 2) };
            return;
        }
    }
    deblock_v_chroma_scalar(buf, src, stride, alpha, beta, tc0, width);
}

/// Runtime-dispatched horizontal inter chroma, `height` rows (upstream 8).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_chroma_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -2, 1).0, h_range(src, stride, height, -2, 1).1, "h chroma");
    if stride == 0 || stride.unsigned_abs() < 4 {
        deblock_h_chroma_scalar(buf, src, stride, alpha, beta, tc0, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, height, 2) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, height, 2) };
            return;
        }
    }
    deblock_h_chroma_scalar(buf, src, stride, alpha, beta, tc0, height);
}

/// Runtime-dispatched horizontal inter chroma 4:2:2, `height` rows (upstream 16).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_chroma422_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -2, 1).0, h_range(src, stride, height, -2, 1).1, "h chroma422");
    if stride == 0 || stride.unsigned_abs() < 4 {
        deblock_h_chroma422_scalar(buf, src, stride, alpha, beta, tc0, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, height, 4) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, height, 4) };
            return;
        }
    }
    deblock_h_chroma422_scalar(buf, src, stride, alpha, beta, tc0, height);
}

/// Runtime-dispatched horizontal inter chroma MBAFF, `height` rows (upstream 4).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_chroma_mbaff_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -2, 1).0, h_range(src, stride, height, -2, 1).1, "h chroma mbaff");
    if stride == 0 || stride.unsigned_abs() < 4 {
        deblock_h_chroma_mbaff_scalar(buf, src, stride, alpha, beta, tc0, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, height, 1) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, height, 1) };
            return;
        }
    }
    deblock_h_chroma_mbaff_scalar(buf, src, stride, alpha, beta, tc0, height);
}

/// Runtime-dispatched horizontal inter chroma 4:2:2 MBAFF, `height` rows (upstream 8).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_chroma422_mbaff_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -2, 1).0, h_range(src, stride, height, -2, 1).1, "h chroma422 mbaff");
    if stride == 0 || stride.unsigned_abs() < 4 {
        deblock_h_chroma422_mbaff_scalar(buf, src, stride, alpha, beta, tc0, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, height, 2) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, height, 2) };
            return;
        }
    }
    deblock_h_chroma422_mbaff_scalar(buf, src, stride, alpha, beta, tc0, height);
}

/// Runtime-dispatched vertical intra chroma, `width` columns (upstream 8).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_v_chroma_intra_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    check_range(buf.len(), v_range(src, stride, width, -2, 1).0, v_range(src, stride, width, -2, 1).1, "v chroma intra");
    if stride != 0 && width > stride.unsigned_abs() {
        deblock_v_chroma_intra_scalar(buf, src, stride, alpha, beta, width);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_v_chroma_intra_avx2(buf, src, stride, alpha, beta, width) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_v_chroma_intra_sse2(buf, src, stride, alpha, beta, width) };
            return;
        }
    }
    deblock_v_chroma_intra_scalar(buf, src, stride, alpha, beta, width);
}

/// Runtime-dispatched horizontal intra chroma, `height` rows (upstream 8).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_chroma_intra_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -2, 1).0, h_range(src, stride, height, -2, 1).1, "h chroma intra");
    if stride == 0 || stride.unsigned_abs() < 4 {
        deblock_h_chroma_intra_scalar(buf, src, stride, alpha, beta, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_intra_avx2(buf, src, stride, alpha, beta, height) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_intra_sse2(buf, src, stride, alpha, beta, height) };
            return;
        }
    }
    deblock_h_chroma_intra_scalar(buf, src, stride, alpha, beta, height);
}

/// Runtime-dispatched horizontal intra chroma 4:2:2, `height` rows (upstream 16).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_chroma422_intra_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -2, 1).0, h_range(src, stride, height, -2, 1).1, "h chroma422 intra");
    if stride == 0 || stride.unsigned_abs() < 4 {
        deblock_h_chroma422_intra_scalar(buf, src, stride, alpha, beta, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_intra_avx2(buf, src, stride, alpha, beta, height) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_intra_sse2(buf, src, stride, alpha, beta, height) };
            return;
        }
    }
    deblock_h_chroma422_intra_scalar(buf, src, stride, alpha, beta, height);
}

/// Runtime-dispatched horizontal intra chroma MBAFF, `height` rows (upstream 4).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_chroma_mbaff_intra_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -2, 1).0, h_range(src, stride, height, -2, 1).1, "h chroma mbaff intra");
    if stride == 0 || stride.unsigned_abs() < 4 {
        deblock_h_chroma_mbaff_intra_scalar(buf, src, stride, alpha, beta, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_intra_avx2(buf, src, stride, alpha, beta, height) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_intra_sse2(buf, src, stride, alpha, beta, height) };
            return;
        }
    }
    deblock_h_chroma_mbaff_intra_scalar(buf, src, stride, alpha, beta, height);
}

/// Runtime-dispatched horizontal intra chroma 4:2:2 MBAFF, `height` rows (upstream 8).
///
/// # Panics
///
/// Panics if any byte read or written by the filter lies outside `buf`.
pub fn deblock_h_chroma422_mbaff_intra_wide(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    check_range(buf.len(), h_range(src, stride, height, -2, 1).0, h_range(src, stride, height, -2, 1).1, "h chroma422 mbaff intra");
    if stride == 0 || stride.unsigned_abs() < 4 {
        deblock_h_chroma422_mbaff_intra_scalar(buf, src, stride, alpha, beta, height);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_intra_avx2(buf, src, stride, alpha, beta, height) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available and the range check proved every
            // byte the kernel touches is inside `buf`.
            unsafe { deblock_h_chroma_intra_sse2(buf, src, stride, alpha, beta, height) };
            return;
        }
    }
    deblock_h_chroma422_mbaff_intra_scalar(buf, src, stride, alpha, beta, height);
}

/// Runtime-dispatched `ff_h264_loop_filter_strength_mmxext`.
pub fn loop_filter_strength(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: bool,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available; the function only touches the
            // fixed-size `bs`/`nnz`/`refs`/`mv` arrays.
            unsafe { loop_filter_strength_avx2(bs, nnz, refs, mv, bidir, edges, step, mask_mv0, mask_mv1, field) };
            return;
        }
        if has_sse2() {
            // SAFETY: SSE2 is available; the function only touches the
            // fixed-size `bs`/`nnz`/`refs`/`mv` arrays.
            unsafe { loop_filter_strength_sse2(bs, nnz, refs, mv, bidir, edges, step, mask_mv0, mask_mv1, field) };
            return;
        }
    }
    loop_filter_strength_scalar(bs, nnz, refs, mv, bidir, edges, step, mask_mv0, mask_mv1, field);
}

// ------------------------------------------------- fixed-size wrappers

/// Vertical inter luma, 16 columns (upstream `ff_deblock_v_luma_8`).
pub fn deblock_v_luma(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    deblock_v_luma_wide(buf, src, stride, alpha, beta, tc0, 16);
}

/// Horizontal inter luma, 16 rows (upstream `ff_deblock_h_luma_8`).
pub fn deblock_h_luma(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    deblock_h_luma_wide(buf, src, stride, alpha, beta, tc0, 16);
}

/// Horizontal inter luma MBAFF, 8 rows (upstream `ff_deblock_h_luma_mbaff_8`).
pub fn deblock_h_luma_mbaff(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    deblock_h_luma_mbaff_wide(buf, src, stride, alpha, beta, tc0, 8);
}

/// Vertical intra luma, 16 columns (upstream `ff_deblock_v_luma_intra_8`).
pub fn deblock_v_luma_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    deblock_v_luma_intra_wide(buf, src, stride, alpha, beta, 16);
}

/// Horizontal intra luma, 16 rows (upstream `ff_deblock_h_luma_intra_8`).
pub fn deblock_h_luma_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    deblock_h_luma_intra_wide(buf, src, stride, alpha, beta, 16);
}

/// Horizontal intra luma MBAFF, 8 rows (upstream `ff_deblock_h_luma_mbaff_intra_8`).
pub fn deblock_h_luma_mbaff_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    deblock_h_luma_mbaff_intra_wide(buf, src, stride, alpha, beta, 8);
}

/// Vertical inter chroma, 8 columns (upstream `ff_deblock_v_chroma_8`).
pub fn deblock_v_chroma(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    deblock_v_chroma_wide(buf, src, stride, alpha, beta, tc0, 8);
}

/// Horizontal inter chroma, 8 rows (upstream `ff_deblock_h_chroma_8`).
pub fn deblock_h_chroma(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    deblock_h_chroma_wide(buf, src, stride, alpha, beta, tc0, 8);
}

/// Horizontal inter chroma 4:2:2, 16 rows (upstream `ff_deblock_h_chroma422_8`).
pub fn deblock_h_chroma422(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    deblock_h_chroma422_wide(buf, src, stride, alpha, beta, tc0, 16);
}

/// Horizontal inter chroma MBAFF, 4 rows (upstream `ff_deblock_h_chroma_mbaff_8`).
pub fn deblock_h_chroma_mbaff(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    deblock_h_chroma_mbaff_wide(buf, src, stride, alpha, beta, tc0, 4);
}

/// Horizontal inter chroma 4:2:2 MBAFF, 8 rows (upstream `ff_deblock_h_chroma422_mbaff_8`).
pub fn deblock_h_chroma422_mbaff(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    deblock_h_chroma422_mbaff_wide(buf, src, stride, alpha, beta, tc0, 8);
}

/// Vertical intra chroma, 8 columns (upstream `ff_deblock_v_chroma_intra_8`).
pub fn deblock_v_chroma_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    deblock_v_chroma_intra_wide(buf, src, stride, alpha, beta, 8);
}

/// Horizontal intra chroma, 8 rows (upstream `ff_deblock_h_chroma_intra_8`).
pub fn deblock_h_chroma_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    deblock_h_chroma_intra_wide(buf, src, stride, alpha, beta, 8);
}

/// Horizontal intra chroma 4:2:2, 16 rows (upstream `ff_deblock_h_chroma422_intra_8`).
pub fn deblock_h_chroma422_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    deblock_h_chroma422_intra_wide(buf, src, stride, alpha, beta, 16);
}

/// Horizontal intra chroma MBAFF, 4 rows (upstream `ff_deblock_h_chroma_mbaff_intra_8`).
pub fn deblock_h_chroma_mbaff_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    deblock_h_chroma_mbaff_intra_wide(buf, src, stride, alpha, beta, 4);
}

/// Horizontal intra chroma 4:2:2 MBAFF, 8 rows (upstream `ff_deblock_h_chroma422_mbaff_intra_8`).
pub fn deblock_h_chroma422_mbaff_intra(buf: &mut [u8], src: usize, stride: isize, alpha: i32, beta: i32) {
    deblock_h_chroma422_mbaff_intra_wide(buf, src, stride, alpha, beta, 8);
}

// ---------------------------------------------------------------- SSE2

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `|x|` per 16-bit lane.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn abs16_sse2(x: __m128i) -> __m128i {
    // SAFETY: SSE2 is available (caller guarantee); no memory access.
    unsafe {
        let zero = _mm_setzero_si128();
        let sign = _mm_cmpgt_epi16(zero, x);
        _mm_sub_epi16(_mm_xor_si128(x, sign), sign)
    }
}

/// `clip(x, lo, hi)` per 16-bit lane.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn clip16_sse2(x: __m128i, lo: __m128i, hi: __m128i) -> __m128i {
    // SAFETY: SSE2 is available; no memory access.
    unsafe { _mm_max_epi16(_mm_min_epi16(x, hi), lo) }
}

/// `(a & mask) | (b & !mask)` per byte lane.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn blend_sse2(mask: __m128i, a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: SSE2 is available; no memory access.
    unsafe {
        _mm_or_si128(
            _mm_and_si128(mask, a),
            _mm_andnot_si128(mask, b),
        )
    }
}

/// Zero-extend the low 8 bytes to 8 u16 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn widen8_sse2(x: __m128i) -> __m128i {
    // SAFETY: SSE2 is available; no memory access.
    unsafe { _mm_unpacklo_epi8(x, _mm_setzero_si128()) }
}

/// Pack 8 u16 lanes (each `0..=255`) into the low 8 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn pack8_sse2(x: __m128i) -> __m128i {
    // SAFETY: SSE2 is available; no memory access.  The lanes are already
    // clipped to `0..=255`, so `packus` is exact.
    unsafe { _mm_packus_epi16(x, _mm_setzero_si128()) }
}

/// Inter luma lane core (8 i16 lanes): C `h264_loop_filter_luma` per-pixel
/// arithmetic.  Returns `(p1', p0', q0', q1')`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn luma_inter_lane8_sse2(
    p2: __m128i,
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    q2: __m128i,
    tc0w: __m128i,
    alpha: __m128i,
    beta: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    // SAFETY: SSE2 is available; all lanes are independent and the
    // arithmetic matches the scalar C reference (see module docs).
    unsafe {
        let zero = _mm_setzero_si128();
        let one = _mm_set1_epi16(1);
        let m0 = _mm_cmpgt_epi16(alpha, abs16_sse2(_mm_sub_epi16(p0, q0)));
        let m1 = _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(p1, p0)));
        let m2 = _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(q1, q0)));
        let mask = _mm_and_si128(_mm_and_si128(m0, m1), m2);
        // active = mask && tc0 >= 0 (luma skips only tc0 < 0)
        let tc_nonneg = _mm_cmpgt_epi16(_mm_add_epi16(tc0w, one), zero);
        let active = _mm_and_si128(mask, tc_nonneg);
        let cp = _mm_and_si128(
            _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(p2, p0))),
            active,
        );
        let cq = _mm_and_si128(
            _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(q2, q0))),
            active,
        );
        // p1'/q1' update (only when tc0 > 0)
        let avg = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(p0, q0), one), 1);
        let valp = _mm_srai_epi16(_mm_add_epi16(p2, avg), 1);
        let valq = _mm_srai_epi16(_mm_add_epi16(q2, avg), 1);
        let tc_pos = _mm_cmpgt_epi16(tc0w, zero);
        let tcp = _mm_and_si128(tc0w, _mm_and_si128(cp, tc_pos));
        let tcq = _mm_and_si128(tc0w, _mm_and_si128(cq, tc_pos));
        let p1n = clip16_sse2(valp, _mm_sub_epi16(p1, tcp), _mm_add_epi16(p1, tcp));
        let q1n = clip16_sse2(valq, _mm_sub_epi16(q1, tcq), _mm_add_epi16(q1, tcq));
        // delta tc = tc0 + cond_p + cond_q (0 when inactive)
        let cp1 = _mm_srli_epi16(cp, 15);
        let cq1 = _mm_srli_epi16(cq, 15);
        let sum = _mm_add_epi16(_mm_add_epi16(tc0w, cp1), cq1);
        let tc_d = _mm_and_si128(sum, active);
        let d = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(_mm_sub_epi16(q0, p0), 2), _mm_sub_epi16(p1, q1)),
                _mm_set1_epi16(4),
            ),
            3,
        );
        let d = clip16_sse2(d, _mm_sub_epi16(zero, tc_d), tc_d);
        let p0n = clip16_sse2(_mm_add_epi16(p0, d), zero, _mm_set1_epi16(255));
        let q0n = clip16_sse2(_mm_sub_epi16(q0, d), zero, _mm_set1_epi16(255));
        (p1n, p0n, q0n, q1n)
    }
}

/// Inter chroma lane core (8 i16 lanes): C `h264_loop_filter_chroma`.
/// Returns `(p0', q0')`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn chroma_inter_lane8_sse2(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    tc0w: __m128i,
    alpha: __m128i,
    beta: __m128i,
) -> (__m128i, __m128i) {
    // SAFETY: SSE2 is available; all lanes are independent.
    unsafe {
        let zero = _mm_setzero_si128();
        let m0 = _mm_cmpgt_epi16(alpha, abs16_sse2(_mm_sub_epi16(p0, q0)));
        let m1 = _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(p1, p0)));
        let m2 = _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(q1, q0)));
        let mask = _mm_and_si128(_mm_and_si128(m0, m1), m2);
        // active = mask && tc0 > 0 (chroma skips tc0 <= 0)
        let active = _mm_and_si128(mask, _mm_cmpgt_epi16(tc0w, zero));
        let d = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(_mm_sub_epi16(q0, p0), 2), _mm_sub_epi16(p1, q1)),
                _mm_set1_epi16(4),
            ),
            3,
        );
        let tc_d = _mm_and_si128(tc0w, active);
        let d = clip16_sse2(d, _mm_sub_epi16(zero, tc_d), tc_d);
        let p0n = clip16_sse2(_mm_add_epi16(p0, d), zero, _mm_set1_epi16(255));
        let q0n = clip16_sse2(_mm_sub_epi16(q0, d), zero, _mm_set1_epi16(255));
        (p0n, q0n)
    }
}

/// Intra luma lane core (8 i16 lanes): C `h264_loop_filter_luma_intra`.
/// Returns `(p2', p1', p0', q0', q1', q2')`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn luma_intra_lane8_sse2(
    p3: __m128i,
    p2: __m128i,
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    q2: __m128i,
    q3: __m128i,
    alpha: __m128i,
    beta: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i, __m128i, __m128i) {
    // SAFETY: SSE2 is available; all lanes are independent.  Every sum is
    // non-negative and <= 2044, so the arithmetic shifts are floor.
    unsafe {
        let two = _mm_set1_epi16(2);
        let four = _mm_set1_epi16(4);
        let m0 = _mm_cmpgt_epi16(alpha, abs16_sse2(_mm_sub_epi16(p0, q0)));
        let m1 = _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(p1, p0)));
        let m2 = _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(q1, q0)));
        let mask = _mm_and_si128(_mm_and_si128(m0, m1), m2);
        let a4 = _mm_add_epi16(_mm_srai_epi16(alpha, 2), two);
        let strong = _mm_and_si128(
            mask,
            _mm_cmpgt_epi16(a4, abs16_sse2(_mm_sub_epi16(p0, q0))),
        );
        let cp = _mm_and_si128(
            strong,
            _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(p2, p0))),
        );
        let cq = _mm_and_si128(
            strong,
            _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(q2, q0))),
        );
        // p0a = (p2 + 2*p1 + 2*(p0+q0) + q1 + 4) >> 3
        let p0a = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(p2, _mm_slli_epi16(p1, 1)),
                    _mm_slli_epi16(_mm_add_epi16(p0, q0), 1),
                ),
                _mm_add_epi16(q1, four),
            ),
            3,
        );
        // p1a = (p2 + p1 + p0 + q0 + 2) >> 2
        let p1a = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_add_epi16(p2, p1), _mm_add_epi16(p0, q0)),
                two,
            ),
            2,
        );
        // p2a = (2*p3 + 3*p2 + p1 + p0 + q0 + 4) >> 3
        let p2a = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_slli_epi16(p3, 1),
                        _mm_add_epi16(_mm_slli_epi16(p2, 1), p2),
                    ),
                    _mm_add_epi16(p1, _mm_add_epi16(p0, q0)),
                ),
                four,
            ),
            3,
        );
        // p0b = (2*p1 + p0 + q1 + 2) >> 2
        let p0b = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(p1, 1), _mm_add_epi16(p0, q1)),
                two,
            ),
            2,
        );
        // q0a = (p1 + 2*(p0+q0) + 2*q1 + q2 + 4) >> 3
        let q0a = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(p1, _mm_slli_epi16(_mm_add_epi16(p0, q0), 1)),
                    _mm_slli_epi16(q1, 1),
                ),
                _mm_add_epi16(q2, four),
            ),
            3,
        );
        // q1a = (p0 + q0 + q1 + q2 + 2) >> 2
        let q1a = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_add_epi16(p0, q0), _mm_add_epi16(q1, q2)),
                two,
            ),
            2,
        );
        // q2a = (2*q3 + 3*q2 + q1 + q0 + p0 + 4) >> 3
        let q2a = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_slli_epi16(q3, 1),
                        _mm_add_epi16(_mm_slli_epi16(q2, 1), q2),
                    ),
                    _mm_add_epi16(q1, _mm_add_epi16(q0, p0)),
                ),
                four,
            ),
            3,
        );
        // q0b = (2*q1 + q0 + p1 + 2) >> 2
        let q0b = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(q1, 1), _mm_add_epi16(q0, p1)),
                two,
            ),
            2,
        );
        let p0n = blend_sse2(cp, p0a, blend_sse2(mask, p0b, p0));
        let p1n = blend_sse2(cp, p1a, p1);
        let p2n = blend_sse2(cp, p2a, p2);
        let q0n = blend_sse2(cq, q0a, blend_sse2(mask, q0b, q0));
        let q1n = blend_sse2(cq, q1a, q1);
        let q2n = blend_sse2(cq, q2a, q2);
        (p2n, p1n, p0n, q0n, q1n, q2n)
    }
}

/// Intra chroma lane core (8 i16 lanes): C `h264_loop_filter_chroma_intra`.
/// Returns `(p0', q0')`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn chroma_intra_lane8_sse2(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    alpha: __m128i,
    beta: __m128i,
) -> (__m128i, __m128i) {
    // SAFETY: SSE2 is available; all lanes are independent.
    unsafe {
        let two = _mm_set1_epi16(2);
        let m0 = _mm_cmpgt_epi16(alpha, abs16_sse2(_mm_sub_epi16(p0, q0)));
        let m1 = _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(p1, p0)));
        let m2 = _mm_cmpgt_epi16(beta, abs16_sse2(_mm_sub_epi16(q1, q0)));
        let mask = _mm_and_si128(_mm_and_si128(m0, m1), m2);
        let p0b = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(p1, 1), _mm_add_epi16(p0, q1)),
                two,
            ),
            2,
        );
        let q0b = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(q1, 1), _mm_add_epi16(q0, p1)),
                two,
            ),
            2,
        );
        let p0n = blend_sse2(mask, p0b, p0);
        let q0n = blend_sse2(mask, q0b, q0);
        (p0n, q0n)
    }
}

/// Transpose 8 rows x 8 bytes (low halves) into 8 columns x 8 bytes.
/// Involution: applying it twice restores the rows.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x8_sse2(r: [__m128i; 8]) -> [__m128i; 8] {
    // SAFETY: SSE2 is available; no memory access.
    unsafe {
        let t0 = _mm_unpacklo_epi8(r[0], r[1]);
        let t1 = _mm_unpacklo_epi8(r[2], r[3]);
        let t2 = _mm_unpacklo_epi8(r[4], r[5]);
        let t3 = _mm_unpacklo_epi8(r[6], r[7]);
        let u0 = _mm_unpacklo_epi16(t0, t1);
        let u1 = _mm_unpackhi_epi16(t0, t1);
        let u2 = _mm_unpacklo_epi16(t2, t3);
        let u3 = _mm_unpackhi_epi16(t2, t3);
        let v0 = _mm_unpacklo_epi32(u0, u2);
        let v1 = _mm_unpackhi_epi32(u0, u2);
        let v2 = _mm_unpacklo_epi32(u1, u3);
        let v3 = _mm_unpackhi_epi32(u1, u3);
        [
            _mm_unpacklo_epi64(v0, v0),
            _mm_unpackhi_epi64(v0, v0),
            _mm_unpacklo_epi64(v1, v1),
            _mm_unpackhi_epi64(v1, v1),
            _mm_unpacklo_epi64(v2, v2),
            _mm_unpackhi_epi64(v2, v2),
            _mm_unpacklo_epi64(v3, v3),
            _mm_unpackhi_epi64(v3, v3),
        ]
    }
}

/// Transpose 8 rows x 4 bytes (low dwords) into 4 columns x 8 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x4_fwd_sse2(r: [__m128i; 8]) -> [__m128i; 4] {
    // SAFETY: SSE2 is available; no memory access.
    unsafe {
        let t0 = _mm_unpacklo_epi8(r[0], r[1]);
        let t1 = _mm_unpacklo_epi8(r[2], r[3]);
        let t2 = _mm_unpacklo_epi8(r[4], r[5]);
        let t3 = _mm_unpacklo_epi8(r[6], r[7]);
        let u0 = _mm_unpacklo_epi16(t0, t1);
        let u1 = _mm_unpacklo_epi16(t2, t3);
        let v0 = _mm_unpacklo_epi32(u0, u1);
        let v1 = _mm_unpackhi_epi32(u0, u1);
        [
            _mm_unpacklo_epi64(v0, v0),
            _mm_unpackhi_epi64(v0, v0),
            _mm_unpacklo_epi64(v1, v1),
            _mm_unpackhi_epi64(v1, v1),
        ]
    }
}

/// Inverse of [`transpose8x4_fwd_sse2`]: 4 columns x 8 bytes into 8 rows x
/// 4 bytes (low dwords).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose8x4_inv_sse2(c: [__m128i; 4]) -> [__m128i; 8] {
    // SAFETY: SSE2 is available; no memory access.
    unsafe {
        let t0 = _mm_unpacklo_epi8(c[0], c[1]);
        let t1 = _mm_unpacklo_epi8(c[2], c[3]);
        let u0 = _mm_unpacklo_epi16(t0, t1);
        let u1 = _mm_unpackhi_epi16(t0, t1);
        [
            _mm_shuffle_epi32(u0, 0),
            _mm_shuffle_epi32(u0, 1),
            _mm_shuffle_epi32(u0, 2),
            _mm_shuffle_epi32(u0, 3),
            _mm_shuffle_epi32(u1, 0),
            _mm_shuffle_epi32(u1, 1),
            _mm_shuffle_epi32(u1, 2),
            _mm_shuffle_epi32(u1, 3),
        ]
    }
}

/// Load 8 bytes at `p` (asm `movq`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load8_sse2(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 8 readable bytes at `p`.
    unsafe { _mm_loadl_epi64(p as *const __m128i) }
}

/// Load 4 bytes at `p` (asm `movd`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load4_sse2(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 4 readable bytes at `p`.
    unsafe { _mm_cvtsi32_si128((p as *const i32).read_unaligned()) }
}

/// Load 16 bytes at `p` (asm `movdqu`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load16_sse2(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { _mm_loadu_si128(p as *const __m128i) }
}

/// Store 8 bytes at `p` (asm `movq`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store8_sse2(p: *mut u8, v: __m128i) {
    // SAFETY: the caller guarantees 8 writable bytes at `p`.
    unsafe { _mm_storel_epi64(p as *mut __m128i, v) }
}

/// Store 4 bytes at `p` (asm `movd`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store4_sse2(p: *mut u8, v: __m128i) {
    // SAFETY: the caller guarantees 4 writable bytes at `p`.
    unsafe { _mm_storeu_si32(p, v) }
}


/// Per-lane `tc0` (sign-extended i8) for a chunk starting at index `x`
/// with the given group size (`inner_iters`: 4 luma, 2 chroma 4:2:0, ...).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn tc0_pattern8_sse2(tc0: &[i8; 4], x: usize, inner_iters: usize) -> __m128i {
    // SAFETY: SSE2 is available; the pattern buffer is 8 bytes.
    unsafe {
        let mut pat = [0i8; 8];
        for j in 0..8 {
            pat[j] = tc0[((x + j) / inner_iters) % 4];
        }
        let b = _mm_loadl_epi64(pat.as_ptr() as *const __m128i);
        _mm_srai_epi16(_mm_unpacklo_epi8(b, b), 8)
    }
}

/// SSE2 vertical inter luma, `width` columns, `inner_iters`-pixel tc0 groups.
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that SSE2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_v_luma_sse2_inner(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
    inner_iters: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; SSE2 is available.  All loads/stores are unaligned.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm_set1_epi16(alpha as i16);
        let beta_w = _mm_set1_epi16(beta as i16);
        let mut x = 0usize;
        while x + 8 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p2 = widen8_sse2(load8_sse2(p.wrapping_offset(-3 * st)));
            let p1 = widen8_sse2(load8_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen8_sse2(load8_sse2(p.wrapping_offset(-st)));
            let q0 = widen8_sse2(load8_sse2(p));
            let q1 = widen8_sse2(load8_sse2(p.wrapping_offset(st)));
            let q2 = widen8_sse2(load8_sse2(p.wrapping_offset(2 * st)));
            let tc0w = tc0_pattern8_sse2(tc0, x, inner_iters);
            let (p1n, p0n, q0n, q1n) =
                luma_inter_lane8_sse2(p2, p1, p0, q0, q1, q2, tc0w, alpha_w, beta_w);
            store8_sse2(p.wrapping_offset(-2 * st), pack8_sse2(p1n));
            store8_sse2(p.wrapping_offset(-st), pack8_sse2(p0n));
            store8_sse2(p, pack8_sse2(q0n));
            store8_sse2(p.wrapping_offset(st), pack8_sse2(q1n));
            x += 8;
        }
        v_luma_inter_range(buf, src, stride, alpha, beta, tc0, x, width, inner_iters);
    }
}

/// SSE2 vertical inter chroma, `width` columns, `inner_iters`-pixel groups.
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that SSE2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_v_chroma_sse2_inner(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
    inner_iters: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; SSE2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm_set1_epi16(alpha as i16);
        let beta_w = _mm_set1_epi16(beta as i16);
        let mut x = 0usize;
        while x + 8 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p1 = widen8_sse2(load8_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen8_sse2(load8_sse2(p.wrapping_offset(-st)));
            let q0 = widen8_sse2(load8_sse2(p));
            let q1 = widen8_sse2(load8_sse2(p.wrapping_offset(st)));
            let tc0w = tc0_pattern8_sse2(tc0, x, inner_iters);
            let (p0n, q0n) = chroma_inter_lane8_sse2(p1, p0, q0, q1, tc0w, alpha_w, beta_w);
            store8_sse2(p.wrapping_offset(-st), pack8_sse2(p0n));
            store8_sse2(p, pack8_sse2(q0n));
            x += 8;
        }
        v_chroma_inter_range(buf, src, stride, alpha, beta, tc0, x, width, inner_iters);
    }
}

/// SSE2 horizontal inter luma, `height` rows, `inner_iters`-row tc0 groups.
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that SSE2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_luma_sse2_inner(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; SSE2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm_set1_epi16(alpha as i16);
        let beta_w = _mm_set1_epi16(beta as i16);
        let mut y = 0usize;
        while y + 8 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 4);
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows[i] = load8_sse2(p.wrapping_offset(i as isize * st));
            }
            let cols = transpose8x8_sse2(rows);
            let c1 = widen8_sse2(cols[1]);
            let c2 = widen8_sse2(cols[2]);
            let c3 = widen8_sse2(cols[3]);
            let c4 = widen8_sse2(cols[4]);
            let c5 = widen8_sse2(cols[5]);
            let c6 = widen8_sse2(cols[6]);
            let tc0w = tc0_pattern8_sse2(tc0, y, inner_iters);
            let (p1n, p0n, q0n, q1n) =
                luma_inter_lane8_sse2(c1, c2, c3, c4, c5, c6, tc0w, alpha_w, beta_w);
            let mut cols2 = cols;
            cols2[2] = pack8_sse2(p1n);
            cols2[3] = pack8_sse2(p0n);
            cols2[4] = pack8_sse2(q0n);
            cols2[5] = pack8_sse2(q1n);
            let rows2 = transpose8x8_sse2(cols2);
            for i in 0..8 {
                store8_sse2(p.wrapping_offset(i as isize * st), rows2[i]);
            }
            y += 8;
        }
        h_luma_inter_range(buf, src, stride, alpha, beta, tc0, y, height, inner_iters);
    }
}

/// SSE2 horizontal inter chroma, `height` rows, `inner_iters`-row groups.
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that SSE2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_chroma_sse2_inner(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; SSE2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm_set1_epi16(alpha as i16);
        let beta_w = _mm_set1_epi16(beta as i16);
        let mut y = 0usize;
        while y + 8 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 2);
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows[i] = load4_sse2(p.wrapping_offset(i as isize * st));
            }
            let cols = transpose8x4_fwd_sse2(rows);
            let c0 = widen8_sse2(cols[0]);
            let c1 = widen8_sse2(cols[1]);
            let c2 = widen8_sse2(cols[2]);
            let c3 = widen8_sse2(cols[3]);
            let tc0w = tc0_pattern8_sse2(tc0, y, inner_iters);
            let (p0n, q0n) =
                chroma_inter_lane8_sse2(c0, c1, c2, c3, tc0w, alpha_w, beta_w);
            let mut cols2 = cols;
            cols2[1] = pack8_sse2(p0n);
            cols2[2] = pack8_sse2(q0n);
            let rows2 = transpose8x4_inv_sse2(cols2);
            for i in 0..8 {
                store4_sse2(p.wrapping_offset(i as isize * st), rows2[i]);
            }
            y += 8;
        }
        h_chroma_inter_range(buf, src, stride, alpha, beta, tc0, y, height, inner_iters);
    }
}

/// SSE2 vertical intra luma, `width` columns (8 per iteration + scalar tail).
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that SSE2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_v_luma_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; SSE2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm_set1_epi16(alpha as i16);
        let beta_w = _mm_set1_epi16(beta as i16);
        let mut x = 0usize;
        while x + 8 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p3 = widen8_sse2(load8_sse2(p.wrapping_offset(-4 * st)));
            let p2 = widen8_sse2(load8_sse2(p.wrapping_offset(-3 * st)));
            let p1 = widen8_sse2(load8_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen8_sse2(load8_sse2(p.wrapping_offset(-st)));
            let q0 = widen8_sse2(load8_sse2(p));
            let q1 = widen8_sse2(load8_sse2(p.wrapping_offset(st)));
            let q2 = widen8_sse2(load8_sse2(p.wrapping_offset(2 * st)));
            let q3 = widen8_sse2(load8_sse2(p.wrapping_offset(3 * st)));
            let (p2n, p1n, p0n, q0n, q1n, q2n) =
                luma_intra_lane8_sse2(p3, p2, p1, p0, q0, q1, q2, q3, alpha_w, beta_w);
            store8_sse2(p.wrapping_offset(-3 * st), pack8_sse2(p2n));
            store8_sse2(p.wrapping_offset(-2 * st), pack8_sse2(p1n));
            store8_sse2(p.wrapping_offset(-st), pack8_sse2(p0n));
            store8_sse2(p, pack8_sse2(q0n));
            store8_sse2(p.wrapping_offset(st), pack8_sse2(q1n));
            store8_sse2(p.wrapping_offset(2 * st), pack8_sse2(q2n));
            x += 8;
        }
        v_luma_intra_range(buf, src, stride, alpha, beta, x, width);
    }
}

/// SSE2 vertical intra chroma, `width` columns (8 per iteration + tail).
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that SSE2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_v_chroma_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; SSE2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm_set1_epi16(alpha as i16);
        let beta_w = _mm_set1_epi16(beta as i16);
        let mut x = 0usize;
        while x + 8 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p1 = widen8_sse2(load8_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen8_sse2(load8_sse2(p.wrapping_offset(-st)));
            let q0 = widen8_sse2(load8_sse2(p));
            let q1 = widen8_sse2(load8_sse2(p.wrapping_offset(st)));
            let (p0n, q0n) = chroma_intra_lane8_sse2(p1, p0, q0, q1, alpha_w, beta_w);
            store8_sse2(p.wrapping_offset(-st), pack8_sse2(p0n));
            store8_sse2(p, pack8_sse2(q0n));
            x += 8;
        }
        v_chroma_intra_range(buf, src, stride, alpha, beta, x, width);
    }
}

/// SSE2 horizontal intra luma, `height` rows (8 per iteration + tail).
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that SSE2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_luma_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; SSE2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm_set1_epi16(alpha as i16);
        let beta_w = _mm_set1_epi16(beta as i16);
        let mut y = 0usize;
        while y + 8 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 4);
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows[i] = load8_sse2(p.wrapping_offset(i as isize * st));
            }
            let cols = transpose8x8_sse2(rows);
            let c0 = widen8_sse2(cols[0]);
            let c1 = widen8_sse2(cols[1]);
            let c2 = widen8_sse2(cols[2]);
            let c3 = widen8_sse2(cols[3]);
            let c4 = widen8_sse2(cols[4]);
            let c5 = widen8_sse2(cols[5]);
            let c6 = widen8_sse2(cols[6]);
            let c7 = widen8_sse2(cols[7]);
            let (p2n, p1n, p0n, q0n, q1n, q2n) =
                luma_intra_lane8_sse2(c0, c1, c2, c3, c4, c5, c6, c7, alpha_w, beta_w);
            let mut cols2 = cols;
            cols2[1] = pack8_sse2(p2n);
            cols2[2] = pack8_sse2(p1n);
            cols2[3] = pack8_sse2(p0n);
            cols2[4] = pack8_sse2(q0n);
            cols2[5] = pack8_sse2(q1n);
            cols2[6] = pack8_sse2(q2n);
            let rows2 = transpose8x8_sse2(cols2);
            for i in 0..8 {
                store8_sse2(p.wrapping_offset(i as isize * st), rows2[i]);
            }
            y += 8;
        }
        h_luma_intra_range(buf, src, stride, alpha, beta, y, height);
    }
}

/// SSE2 horizontal intra chroma, `height` rows (8 per iteration + tail).
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that SSE2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_chroma_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; SSE2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm_set1_epi16(alpha as i16);
        let beta_w = _mm_set1_epi16(beta as i16);
        let mut y = 0usize;
        while y + 8 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 2);
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows[i] = load4_sse2(p.wrapping_offset(i as isize * st));
            }
            let cols = transpose8x4_fwd_sse2(rows);
            let c0 = widen8_sse2(cols[0]);
            let c1 = widen8_sse2(cols[1]);
            let c2 = widen8_sse2(cols[2]);
            let c3 = widen8_sse2(cols[3]);
            let (p0n, q0n) = chroma_intra_lane8_sse2(c0, c1, c2, c3, alpha_w, beta_w);
            let mut cols2 = cols;
            cols2[1] = pack8_sse2(p0n);
            cols2[2] = pack8_sse2(q0n);
            let rows2 = transpose8x4_inv_sse2(cols2);
            for i in 0..8 {
                store4_sse2(p.wrapping_offset(i as isize * st), rows2[i]);
            }
            y += 8;
        }
        h_chroma_intra_range(buf, src, stride, alpha, beta, y, height);
    }
}

// ------------------------------------------- fixed-size SSE2 wrappers

/// SSE2 vertical inter luma, 16 columns (upstream `ff_deblock_v_luma_8_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_v_luma_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_v_luma_sse2_inner(buf, src, stride, alpha, beta, tc0, 16, 4) }
}

/// SSE2 horizontal inter luma, 16 rows (upstream `ff_deblock_h_luma_8_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_luma_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_h_luma_sse2_inner(buf, src, stride, alpha, beta, tc0, 16, 4) }
}

/// SSE2 horizontal inter luma MBAFF, 8 rows (upstream `ff_deblock_h_luma_mbaff_8_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_luma_mbaff_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_h_luma_sse2_inner(buf, src, stride, alpha, beta, tc0, 8, 2) }
}

/// SSE2 vertical inter chroma, 8 columns (upstream `ff_deblock_v_chroma_8_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_v_chroma_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_v_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, 8, 2) }
}

/// SSE2 horizontal inter chroma, 8 rows (upstream `ff_deblock_h_chroma_8_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_chroma_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_h_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, 8, 2) }
}

/// SSE2 horizontal inter chroma 4:2:2, 16 rows (upstream `ff_deblock_h_chroma422_8_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_chroma422_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_h_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, 16, 4) }
}

/// SSE2 horizontal inter chroma MBAFF, 4 rows (upstream `ff_deblock_h_chroma_mbaff_8_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_chroma_mbaff_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_h_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, 4, 1) }
}

/// SSE2 horizontal inter chroma 4:2:2 MBAFF, 8 rows (upstream `ff_deblock_h_chroma422_mbaff_8_sse2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_chroma422_mbaff_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_h_chroma_sse2_inner(buf, src, stride, alpha, beta, tc0, 8, 2) }
}

/// SSE2 horizontal intra chroma 4:2:2, 16 rows (upstream `ff_deblock_h_chroma422_intra_8_sse2`).
///
/// Identical to [`deblock_h_chroma_intra_sse2`] (the intra filter has no
/// `tc0` groups); provided for API symmetry with the upstream name.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn deblock_h_chroma422_intra_sse2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    // SAFETY: the caller guarantees the buffer contract and SSE2.
    unsafe { deblock_h_chroma_intra_sse2(buf, src, stride, alpha, beta, height) }
}

// ---------------------------------------------------------------- AVX2

/// `|x|` per 16-bit lane.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn abs16_avx2(x: __m256i) -> __m256i {
    // SAFETY: AVX2 is available (caller guarantee); no memory access.
    unsafe {
        let zero = _mm256_setzero_si256();
        let sign = _mm256_cmpgt_epi16(zero, x);
        _mm256_sub_epi16(_mm256_xor_si256(x, sign), sign)
    }
}

/// `clip(x, lo, hi)` per 16-bit lane.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn clip16_avx2(x: __m256i, lo: __m256i, hi: __m256i) -> __m256i {
    // SAFETY: AVX2 is available; no memory access.
    unsafe { _mm256_max_epi16(_mm256_min_epi16(x, hi), lo) }
}

/// `(a & mask) | (b & !mask)` per byte lane.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn blend_avx2(mask: __m256i, a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: AVX2 is available; no memory access.
    unsafe {
        _mm256_or_si256(
            _mm256_and_si256(mask, a),
            _mm256_andnot_si256(mask, b),
        )
    }
}

/// Zero-extend 16 bytes to 16 u16 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn widen16_avx2(x: __m128i) -> __m256i {
    // SAFETY: AVX2 is available; no memory access.
    unsafe { _mm256_cvtepu8_epi16(x) }
}

/// Pack 16 u16 lanes (each `0..=255`) into 16 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack16_avx2(x: __m256i) -> __m128i {
    // SAFETY: AVX2 is available; no memory access.  The lanes are already
    // clipped to `0..=255`, so `packus` is exact.
    unsafe {
        let p = _mm256_packus_epi16(x, x);
        let q = _mm256_permute4x64_epi64(p, 0x08);
        _mm256_castsi256_si128(q)
    }
}

/// Per-lane `tc0` (sign-extended i8) for a 16-lane chunk starting at `x`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tc0_pattern16_avx2(tc0: &[i8; 4], x: usize, inner_iters: usize) -> __m256i {
    // SAFETY: AVX2 is available; the pattern buffer is 16 bytes.
    unsafe {
        let mut pat = [0i8; 16];
        for j in 0..16 {
            pat[j] = tc0[((x + j) / inner_iters) % 4];
        }
        let b = _mm_loadu_si128(pat.as_ptr() as *const __m128i);
        _mm256_cvtepi8_epi16(b)
    }
}

/// Inter luma lane core (16 i16 lanes).  Returns `(p1', p0', q0', q1')`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn luma_inter_lane16_avx2(
    p2: __m256i,
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    q2: __m256i,
    tc0w: __m256i,
    alpha: __m256i,
    beta: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    // SAFETY: AVX2 is available; all lanes are independent and the
    // arithmetic matches the scalar C reference.
    unsafe {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi16(1);
        let m0 = _mm256_cmpgt_epi16(alpha, abs16_avx2(_mm256_sub_epi16(p0, q0)));
        let m1 = _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(p1, p0)));
        let m2 = _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(q1, q0)));
        let mask = _mm256_and_si256(_mm256_and_si256(m0, m1), m2);
        let tc_nonneg = _mm256_cmpgt_epi16(_mm256_add_epi16(tc0w, one), zero);
        let active = _mm256_and_si256(mask, tc_nonneg);
        let cp = _mm256_and_si256(
            _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(p2, p0))),
            active,
        );
        let cq = _mm256_and_si256(
            _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(q2, q0))),
            active,
        );
        let avg = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(p0, q0), one), 1);
        let valp = _mm256_srai_epi16(_mm256_add_epi16(p2, avg), 1);
        let valq = _mm256_srai_epi16(_mm256_add_epi16(q2, avg), 1);
        let tc_pos = _mm256_cmpgt_epi16(tc0w, zero);
        let tcp = _mm256_and_si256(tc0w, _mm256_and_si256(cp, tc_pos));
        let tcq = _mm256_and_si256(tc0w, _mm256_and_si256(cq, tc_pos));
        let p1n = clip16_avx2(valp, _mm256_sub_epi16(p1, tcp), _mm256_add_epi16(p1, tcp));
        let q1n = clip16_avx2(valq, _mm256_sub_epi16(q1, tcq), _mm256_add_epi16(q1, tcq));
        let cp1 = _mm256_srli_epi16(cp, 15);
        let cq1 = _mm256_srli_epi16(cq, 15);
        let sum = _mm256_add_epi16(_mm256_add_epi16(tc0w, cp1), cq1);
        let tc_d = _mm256_and_si256(sum, active);
        let d = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(_mm256_slli_epi16(_mm256_sub_epi16(q0, p0), 2), _mm256_sub_epi16(p1, q1)),
                _mm256_set1_epi16(4),
            ),
            3,
        );
        let d = clip16_avx2(d, _mm256_sub_epi16(zero, tc_d), tc_d);
        let p0n = clip16_avx2(_mm256_add_epi16(p0, d), zero, _mm256_set1_epi16(255));
        let q0n = clip16_avx2(_mm256_sub_epi16(q0, d), zero, _mm256_set1_epi16(255));
        (p1n, p0n, q0n, q1n)
    }
}

/// Inter chroma lane core (16 i16 lanes).  Returns `(p0', q0')`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn chroma_inter_lane16_avx2(
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    tc0w: __m256i,
    alpha: __m256i,
    beta: __m256i,
) -> (__m256i, __m256i) {
    // SAFETY: AVX2 is available; all lanes are independent.
    unsafe {
        let zero = _mm256_setzero_si256();
        let m0 = _mm256_cmpgt_epi16(alpha, abs16_avx2(_mm256_sub_epi16(p0, q0)));
        let m1 = _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(p1, p0)));
        let m2 = _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(q1, q0)));
        let mask = _mm256_and_si256(_mm256_and_si256(m0, m1), m2);
        let active = _mm256_and_si256(mask, _mm256_cmpgt_epi16(tc0w, zero));
        let d = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(_mm256_slli_epi16(_mm256_sub_epi16(q0, p0), 2), _mm256_sub_epi16(p1, q1)),
                _mm256_set1_epi16(4),
            ),
            3,
        );
        let tc_d = _mm256_and_si256(tc0w, active);
        let d = clip16_avx2(d, _mm256_sub_epi16(zero, tc_d), tc_d);
        let p0n = clip16_avx2(_mm256_add_epi16(p0, d), zero, _mm256_set1_epi16(255));
        let q0n = clip16_avx2(_mm256_sub_epi16(q0, d), zero, _mm256_set1_epi16(255));
        (p0n, q0n)
    }
}

/// Intra luma lane core (16 i16 lanes).
/// Returns `(p2', p1', p0', q0', q1', q2')`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn luma_intra_lane16_avx2(
    p3: __m256i,
    p2: __m256i,
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    q2: __m256i,
    q3: __m256i,
    alpha: __m256i,
    beta: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i, __m256i, __m256i) {
    // SAFETY: AVX2 is available; all lanes are independent.  Every sum is
    // non-negative and <= 2044, so the arithmetic shifts are floor.
    unsafe {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi16(1);
        let two = _mm256_set1_epi16(2);
        let four = _mm256_set1_epi16(4);
        let m0 = _mm256_cmpgt_epi16(alpha, abs16_avx2(_mm256_sub_epi16(p0, q0)));
        let m1 = _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(p1, p0)));
        let m2 = _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(q1, q0)));
        let mask = _mm256_and_si256(_mm256_and_si256(m0, m1), m2);
        let a4 = _mm256_add_epi16(_mm256_srai_epi16(alpha, 2), two);
        let strong = _mm256_and_si256(
            mask,
            _mm256_cmpgt_epi16(a4, abs16_avx2(_mm256_sub_epi16(p0, q0))),
        );
        let cp = _mm256_and_si256(
            strong,
            _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(p2, p0))),
        );
        let cq = _mm256_and_si256(
            strong,
            _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(q2, q0))),
        );
        let p0a = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(p2, _mm256_slli_epi16(p1, 1)),
                    _mm256_slli_epi16(_mm256_add_epi16(p0, q0), 1),
                ),
                _mm256_add_epi16(q1, four),
            ),
            3,
        );
        let p1a = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(_mm256_add_epi16(p2, p1), _mm256_add_epi16(p0, q0)),
                two,
            ),
            2,
        );
        let p2a = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_slli_epi16(p3, 1),
                        _mm256_add_epi16(_mm256_slli_epi16(p2, 1), p2),
                    ),
                    _mm256_add_epi16(p1, _mm256_add_epi16(p0, q0)),
                ),
                four,
            ),
            3,
        );
        let p0b = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(_mm256_slli_epi16(p1, 1), _mm256_add_epi16(p0, q1)),
                two,
            ),
            2,
        );
        let q0a = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(p1, _mm256_slli_epi16(_mm256_add_epi16(p0, q0), 1)),
                    _mm256_slli_epi16(q1, 1),
                ),
                _mm256_add_epi16(q2, four),
            ),
            3,
        );
        let q1a = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(_mm256_add_epi16(p0, q0), _mm256_add_epi16(q1, q2)),
                two,
            ),
            2,
        );
        let q2a = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_slli_epi16(q3, 1),
                        _mm256_add_epi16(_mm256_slli_epi16(q2, 1), q2),
                    ),
                    _mm256_add_epi16(q1, _mm256_add_epi16(q0, p0)),
                ),
                four,
            ),
            3,
        );
        let q0b = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(_mm256_slli_epi16(q1, 1), _mm256_add_epi16(q0, p1)),
                two,
            ),
            2,
        );
        let p0n = blend_avx2(cp, p0a, blend_avx2(mask, p0b, p0));
        let p1n = blend_avx2(cp, p1a, p1);
        let p2n = blend_avx2(cp, p2a, p2);
        let q0n = blend_avx2(cq, q0a, blend_avx2(mask, q0b, q0));
        let q1n = blend_avx2(cq, q1a, q1);
        let q2n = blend_avx2(cq, q2a, q2);
        (p2n, p1n, p0n, q0n, q1n, q2n)
    }
}

/// Intra chroma lane core (16 i16 lanes).  Returns `(p0', q0')`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn chroma_intra_lane16_avx2(
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    alpha: __m256i,
    beta: __m256i,
) -> (__m256i, __m256i) {
    // SAFETY: AVX2 is available; all lanes are independent.
    unsafe {
        let two = _mm256_set1_epi16(2);
        let m0 = _mm256_cmpgt_epi16(alpha, abs16_avx2(_mm256_sub_epi16(p0, q0)));
        let m1 = _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(p1, p0)));
        let m2 = _mm256_cmpgt_epi16(beta, abs16_avx2(_mm256_sub_epi16(q1, q0)));
        let mask = _mm256_and_si256(_mm256_and_si256(m0, m1), m2);
        let p0b = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(_mm256_slli_epi16(p1, 1), _mm256_add_epi16(p0, q1)),
                two,
            ),
            2,
        );
        let q0b = _mm256_srai_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(_mm256_slli_epi16(q1, 1), _mm256_add_epi16(q0, p1)),
                two,
            ),
            2,
        );
        let p0n = blend_avx2(mask, p0b, p0);
        let q0n = blend_avx2(mask, q0b, q0);
        (p0n, q0n)
    }
}

/// AVX2 vertical inter luma, `width` columns, `inner_iters`-pixel groups.
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that AVX2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_v_luma_avx2_inner(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
    inner_iters: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; AVX2 is available.  All loads/stores are unaligned.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm256_set1_epi16(alpha as i16);
        let beta_w = _mm256_set1_epi16(beta as i16);
        let mut x = 0usize;
        while x + 16 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p2 = widen16_avx2(load16_sse2(p.wrapping_offset(-3 * st)));
            let p1 = widen16_avx2(load16_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen16_avx2(load16_sse2(p.wrapping_offset(-st)));
            let q0 = widen16_avx2(load16_sse2(p));
            let q1 = widen16_avx2(load16_sse2(p.wrapping_offset(st)));
            let q2 = widen16_avx2(load16_sse2(p.wrapping_offset(2 * st)));
            let tc0w = tc0_pattern16_avx2(tc0, x, inner_iters);
            let (p1n, p0n, q0n, q1n) =
                luma_inter_lane16_avx2(p2, p1, p0, q0, q1, q2, tc0w, alpha_w, beta_w);
            store16_avx2(p.wrapping_offset(-2 * st), pack16_avx2(p1n));
            store16_avx2(p.wrapping_offset(-st), pack16_avx2(p0n));
            store16_avx2(p, pack16_avx2(q0n));
            store16_avx2(p.wrapping_offset(st), pack16_avx2(q1n));
            x += 16;
        }
        while x + 8 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p2 = widen8_sse2(load8_sse2(p.wrapping_offset(-3 * st)));
            let p1 = widen8_sse2(load8_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen8_sse2(load8_sse2(p.wrapping_offset(-st)));
            let q0 = widen8_sse2(load8_sse2(p));
            let q1 = widen8_sse2(load8_sse2(p.wrapping_offset(st)));
            let q2 = widen8_sse2(load8_sse2(p.wrapping_offset(2 * st)));
            let tc0w = tc0_pattern8_sse2(tc0, x, inner_iters);
            let (p1n, p0n, q0n, q1n) =
                luma_inter_lane8_sse2(p2, p1, p0, q0, q1, q2, tc0w, _mm_set1_epi16(alpha as i16), _mm_set1_epi16(beta as i16));
            store8_sse2(p.wrapping_offset(-2 * st), pack8_sse2(p1n));
            store8_sse2(p.wrapping_offset(-st), pack8_sse2(p0n));
            store8_sse2(p, pack8_sse2(q0n));
            store8_sse2(p.wrapping_offset(st), pack8_sse2(q1n));
            x += 8;
        }
        v_luma_inter_range(buf, src, stride, alpha, beta, tc0, x, width, inner_iters);
    }
}

/// AVX2 vertical inter chroma, `width` columns, `inner_iters`-pixel groups.
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that AVX2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_v_chroma_avx2_inner(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    width: usize,
    inner_iters: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; AVX2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm256_set1_epi16(alpha as i16);
        let beta_w = _mm256_set1_epi16(beta as i16);
        let mut x = 0usize;
        while x + 16 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p1 = widen16_avx2(load16_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen16_avx2(load16_sse2(p.wrapping_offset(-st)));
            let q0 = widen16_avx2(load16_sse2(p));
            let q1 = widen16_avx2(load16_sse2(p.wrapping_offset(st)));
            let tc0w = tc0_pattern16_avx2(tc0, x, inner_iters);
            let (p0n, q0n) = chroma_inter_lane16_avx2(p1, p0, q0, q1, tc0w, alpha_w, beta_w);
            store16_avx2(p.wrapping_offset(-st), pack16_avx2(p0n));
            store16_avx2(p, pack16_avx2(q0n));
            x += 16;
        }
        while x + 8 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p1 = widen8_sse2(load8_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen8_sse2(load8_sse2(p.wrapping_offset(-st)));
            let q0 = widen8_sse2(load8_sse2(p));
            let q1 = widen8_sse2(load8_sse2(p.wrapping_offset(st)));
            let tc0w = tc0_pattern8_sse2(tc0, x, inner_iters);
            let (p0n, q0n) = chroma_inter_lane8_sse2(p1, p0, q0, q1, tc0w, _mm_set1_epi16(alpha as i16), _mm_set1_epi16(beta as i16));
            store8_sse2(p.wrapping_offset(-st), pack8_sse2(p0n));
            store8_sse2(p, pack8_sse2(q0n));
            x += 8;
        }
        v_chroma_inter_range(buf, src, stride, alpha, beta, tc0, x, width, inner_iters);
    }
}

/// AVX2 horizontal inter luma, `height` rows, `inner_iters`-row groups.
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that AVX2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_luma_avx2_inner(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; AVX2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm256_set1_epi16(alpha as i16);
        let beta_w = _mm256_set1_epi16(beta as i16);
        let mut y = 0usize;
        while y + 16 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 4);
            let mut rows_lo = [_mm_setzero_si128(); 8];
            let mut rows_hi = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows_lo[i] = load8_sse2(p.wrapping_offset(i as isize * st));
                rows_hi[i] = load8_sse2(p.wrapping_offset((i + 8) as isize * st));
            }
            let cols_lo = transpose8x8_sse2(rows_lo);
            let cols_hi = transpose8x8_sse2(rows_hi);
            let mut c = [_mm256_setzero_si256(); 8];
            for j in 0..8 {
                let joined = _mm_unpacklo_epi64(cols_lo[j], cols_hi[j]);
                c[j] = widen16_avx2(joined);
            }
            let tc0w = tc0_pattern16_avx2(tc0, y, inner_iters);
            let (p1n, p0n, q0n, q1n) =
                luma_inter_lane16_avx2(c[1], c[2], c[3], c[4], c[5], c[6], tc0w, alpha_w, beta_w);
            let mut cols2_lo = cols_lo;
            let mut cols2_hi = cols_hi;
            let a = pack16_avx2(p1n);
            let b = pack16_avx2(p0n);
            let d = pack16_avx2(q0n);
            let e = pack16_avx2(q1n);
            cols2_lo[2] = a;
            cols2_lo[3] = b;
            cols2_lo[4] = d;
            cols2_lo[5] = e;
            cols2_hi[2] = _mm_unpackhi_epi64(a, a);
            cols2_hi[3] = _mm_unpackhi_epi64(b, b);
            cols2_hi[4] = _mm_unpackhi_epi64(d, d);
            cols2_hi[5] = _mm_unpackhi_epi64(e, e);
            let rows_lo2 = transpose8x8_sse2(cols2_lo);
            let rows_hi2 = transpose8x8_sse2(cols2_hi);
            for i in 0..8 {
                store8_sse2(p.wrapping_offset(i as isize * st), rows_lo2[i]);
                store8_sse2(p.wrapping_offset((i + 8) as isize * st), rows_hi2[i]);
            }
            y += 16;
        }
        while y + 8 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 4);
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows[i] = load8_sse2(p.wrapping_offset(i as isize * st));
            }
            let cols = transpose8x8_sse2(rows);
            let c1 = widen8_sse2(cols[1]);
            let c2 = widen8_sse2(cols[2]);
            let c3 = widen8_sse2(cols[3]);
            let c4 = widen8_sse2(cols[4]);
            let c5 = widen8_sse2(cols[5]);
            let c6 = widen8_sse2(cols[6]);
            let tc0w = tc0_pattern8_sse2(tc0, y, inner_iters);
            let (p1n, p0n, q0n, q1n) =
                luma_inter_lane8_sse2(c1, c2, c3, c4, c5, c6, tc0w, _mm_set1_epi16(alpha as i16), _mm_set1_epi16(beta as i16));
            let mut cols2 = cols;
            cols2[2] = pack8_sse2(p1n);
            cols2[3] = pack8_sse2(p0n);
            cols2[4] = pack8_sse2(q0n);
            cols2[5] = pack8_sse2(q1n);
            let rows2 = transpose8x8_sse2(cols2);
            for i in 0..8 {
                store8_sse2(p.wrapping_offset(i as isize * st), rows2[i]);
            }
            y += 8;
        }
        h_luma_inter_range(buf, src, stride, alpha, beta, tc0, y, height, inner_iters);
    }
}

/// AVX2 horizontal inter chroma, `height` rows, `inner_iters`-row groups.
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that AVX2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_chroma_avx2_inner(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
    height: usize,
    inner_iters: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; AVX2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm256_set1_epi16(alpha as i16);
        let beta_w = _mm256_set1_epi16(beta as i16);
        let mut y = 0usize;
        while y + 16 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 2);
            let mut rows_lo = [_mm_setzero_si128(); 8];
            let mut rows_hi = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows_lo[i] = load4_sse2(p.wrapping_offset(i as isize * st));
                rows_hi[i] = load4_sse2(p.wrapping_offset((i + 8) as isize * st));
            }
            let cols_lo = transpose8x4_fwd_sse2(rows_lo);
            let cols_hi = transpose8x4_fwd_sse2(rows_hi);
            let mut c = [_mm256_setzero_si256(); 4];
            for j in 0..4 {
                let joined = _mm_unpacklo_epi64(cols_lo[j], cols_hi[j]);
                c[j] = widen16_avx2(joined);
            }
            let tc0w = tc0_pattern16_avx2(tc0, y, inner_iters);
            let (p0n, q0n) = chroma_inter_lane16_avx2(c[0], c[1], c[2], c[3], tc0w, alpha_w, beta_w);
            let mut cols2_lo = cols_lo;
            let mut cols2_hi = cols_hi;
            let a = pack16_avx2(p0n);
            let b = pack16_avx2(q0n);
            cols2_lo[1] = a;
            cols2_lo[2] = b;
            cols2_hi[1] = _mm_unpackhi_epi64(a, a);
            cols2_hi[2] = _mm_unpackhi_epi64(b, b);
            let rows_lo2 = transpose8x4_inv_sse2(cols2_lo);
            let rows_hi2 = transpose8x4_inv_sse2(cols2_hi);
            for i in 0..8 {
                store4_sse2(p.wrapping_offset(i as isize * st), rows_lo2[i]);
                store4_sse2(p.wrapping_offset((i + 8) as isize * st), rows_hi2[i]);
            }
            y += 16;
        }
        while y + 8 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 2);
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows[i] = load4_sse2(p.wrapping_offset(i as isize * st));
            }
            let cols = transpose8x4_fwd_sse2(rows);
            let c0 = widen8_sse2(cols[0]);
            let c1 = widen8_sse2(cols[1]);
            let c2 = widen8_sse2(cols[2]);
            let c3 = widen8_sse2(cols[3]);
            let tc0w = tc0_pattern8_sse2(tc0, y, inner_iters);
            let (p0n, q0n) = chroma_inter_lane8_sse2(c0, c1, c2, c3, tc0w, _mm_set1_epi16(alpha as i16), _mm_set1_epi16(beta as i16));
            let mut cols2 = cols;
            cols2[1] = pack8_sse2(p0n);
            cols2[2] = pack8_sse2(q0n);
            let rows2 = transpose8x4_inv_sse2(cols2);
            for i in 0..8 {
                store4_sse2(p.wrapping_offset(i as isize * st), rows2[i]);
            }
            y += 8;
        }
        h_chroma_inter_range(buf, src, stride, alpha, beta, tc0, y, height, inner_iters);
    }
}

/// Store 16 bytes at `p`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn store16_avx2(p: *mut u8, v: __m128i) {
    // SAFETY: the caller guarantees 16 writable bytes at `p`.
    unsafe { _mm_storeu_si128(p as *mut __m128i, v) }
}

/// AVX2 vertical intra luma, `width` columns (16 per iteration + tail).
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that AVX2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_v_luma_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; AVX2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm256_set1_epi16(alpha as i16);
        let beta_w = _mm256_set1_epi16(beta as i16);
        let mut x = 0usize;
        while x + 16 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p3 = widen16_avx2(load16_sse2(p.wrapping_offset(-4 * st)));
            let p2 = widen16_avx2(load16_sse2(p.wrapping_offset(-3 * st)));
            let p1 = widen16_avx2(load16_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen16_avx2(load16_sse2(p.wrapping_offset(-st)));
            let q0 = widen16_avx2(load16_sse2(p));
            let q1 = widen16_avx2(load16_sse2(p.wrapping_offset(st)));
            let q2 = widen16_avx2(load16_sse2(p.wrapping_offset(2 * st)));
            let q3 = widen16_avx2(load16_sse2(p.wrapping_offset(3 * st)));
            let (p2n, p1n, p0n, q0n, q1n, q2n) =
                luma_intra_lane16_avx2(p3, p2, p1, p0, q0, q1, q2, q3, alpha_w, beta_w);
            store16_avx2(p.wrapping_offset(-3 * st), pack16_avx2(p2n));
            store16_avx2(p.wrapping_offset(-2 * st), pack16_avx2(p1n));
            store16_avx2(p.wrapping_offset(-st), pack16_avx2(p0n));
            store16_avx2(p, pack16_avx2(q0n));
            store16_avx2(p.wrapping_offset(st), pack16_avx2(q1n));
            store16_avx2(p.wrapping_offset(2 * st), pack16_avx2(q2n));
            x += 16;
        }
        while x + 8 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p3 = widen8_sse2(load8_sse2(p.wrapping_offset(-4 * st)));
            let p2 = widen8_sse2(load8_sse2(p.wrapping_offset(-3 * st)));
            let p1 = widen8_sse2(load8_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen8_sse2(load8_sse2(p.wrapping_offset(-st)));
            let q0 = widen8_sse2(load8_sse2(p));
            let q1 = widen8_sse2(load8_sse2(p.wrapping_offset(st)));
            let q2 = widen8_sse2(load8_sse2(p.wrapping_offset(2 * st)));
            let q3 = widen8_sse2(load8_sse2(p.wrapping_offset(3 * st)));
            let (p2n, p1n, p0n, q0n, q1n, q2n) = luma_intra_lane8_sse2(
                p3, p2, p1, p0, q0, q1, q2, q3, _mm_set1_epi16(alpha as i16), _mm_set1_epi16(beta as i16),
            );
            store8_sse2(p.wrapping_offset(-3 * st), pack8_sse2(p2n));
            store8_sse2(p.wrapping_offset(-2 * st), pack8_sse2(p1n));
            store8_sse2(p.wrapping_offset(-st), pack8_sse2(p0n));
            store8_sse2(p, pack8_sse2(q0n));
            store8_sse2(p.wrapping_offset(st), pack8_sse2(q1n));
            store8_sse2(p.wrapping_offset(2 * st), pack8_sse2(q2n));
            x += 8;
        }
        v_luma_intra_range(buf, src, stride, alpha, beta, x, width);
    }
}

/// AVX2 vertical intra chroma, `width` columns (16 per iteration + tail).
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that AVX2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_v_chroma_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    width: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; AVX2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm256_set1_epi16(alpha as i16);
        let beta_w = _mm256_set1_epi16(beta as i16);
        let mut x = 0usize;
        while x + 16 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p1 = widen16_avx2(load16_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen16_avx2(load16_sse2(p.wrapping_offset(-st)));
            let q0 = widen16_avx2(load16_sse2(p));
            let q1 = widen16_avx2(load16_sse2(p.wrapping_offset(st)));
            let (p0n, q0n) = chroma_intra_lane16_avx2(p1, p0, q0, q1, alpha_w, beta_w);
            store16_avx2(p.wrapping_offset(-st), pack16_avx2(p0n));
            store16_avx2(p, pack16_avx2(q0n));
            x += 16;
        }
        while x + 8 <= width {
            let p = base.wrapping_offset(src as isize + x as isize);
            let p1 = widen8_sse2(load8_sse2(p.wrapping_offset(-2 * st)));
            let p0 = widen8_sse2(load8_sse2(p.wrapping_offset(-st)));
            let q0 = widen8_sse2(load8_sse2(p));
            let q1 = widen8_sse2(load8_sse2(p.wrapping_offset(st)));
            let (p0n, q0n) = chroma_intra_lane8_sse2(
                p1, p0, q0, q1, _mm_set1_epi16(alpha as i16), _mm_set1_epi16(beta as i16),
            );
            store8_sse2(p.wrapping_offset(-st), pack8_sse2(p0n));
            store8_sse2(p, pack8_sse2(q0n));
            x += 8;
        }
        v_chroma_intra_range(buf, src, stride, alpha, beta, x, width);
    }
}

/// AVX2 horizontal intra luma, `height` rows (16 per iteration + tail).
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that AVX2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_luma_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; AVX2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm256_set1_epi16(alpha as i16);
        let beta_w = _mm256_set1_epi16(beta as i16);
        let mut y = 0usize;
        while y + 16 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 4);
            let mut rows_lo = [_mm_setzero_si128(); 8];
            let mut rows_hi = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows_lo[i] = load8_sse2(p.wrapping_offset(i as isize * st));
                rows_hi[i] = load8_sse2(p.wrapping_offset((i + 8) as isize * st));
            }
            let cols_lo = transpose8x8_sse2(rows_lo);
            let cols_hi = transpose8x8_sse2(rows_hi);
            let mut c = [_mm256_setzero_si256(); 8];
            for j in 0..8 {
                let joined = _mm_unpacklo_epi64(cols_lo[j], cols_hi[j]);
                c[j] = widen16_avx2(joined);
            }
            let (p2n, p1n, p0n, q0n, q1n, q2n) = luma_intra_lane16_avx2(
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], alpha_w, beta_w,
            );
            let mut cols2_lo = cols_lo;
            let mut cols2_hi = cols_hi;
            let a = pack16_avx2(p2n);
            let b = pack16_avx2(p1n);
            let d = pack16_avx2(p0n);
            let e = pack16_avx2(q0n);
            let f = pack16_avx2(q1n);
            let g = pack16_avx2(q2n);
            cols2_lo[1] = a;
            cols2_lo[2] = b;
            cols2_lo[3] = d;
            cols2_lo[4] = e;
            cols2_lo[5] = f;
            cols2_lo[6] = g;
            cols2_hi[1] = _mm_unpackhi_epi64(a, a);
            cols2_hi[2] = _mm_unpackhi_epi64(b, b);
            cols2_hi[3] = _mm_unpackhi_epi64(d, d);
            cols2_hi[4] = _mm_unpackhi_epi64(e, e);
            cols2_hi[5] = _mm_unpackhi_epi64(f, f);
            cols2_hi[6] = _mm_unpackhi_epi64(g, g);
            let rows_lo2 = transpose8x8_sse2(cols2_lo);
            let rows_hi2 = transpose8x8_sse2(cols2_hi);
            for i in 0..8 {
                store8_sse2(p.wrapping_offset(i as isize * st), rows_lo2[i]);
                store8_sse2(p.wrapping_offset((i + 8) as isize * st), rows_hi2[i]);
            }
            y += 16;
        }
        while y + 8 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 4);
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows[i] = load8_sse2(p.wrapping_offset(i as isize * st));
            }
            let cols = transpose8x8_sse2(rows);
            let c0 = widen8_sse2(cols[0]);
            let c1 = widen8_sse2(cols[1]);
            let c2 = widen8_sse2(cols[2]);
            let c3 = widen8_sse2(cols[3]);
            let c4 = widen8_sse2(cols[4]);
            let c5 = widen8_sse2(cols[5]);
            let c6 = widen8_sse2(cols[6]);
            let c7 = widen8_sse2(cols[7]);
            let (p2n, p1n, p0n, q0n, q1n, q2n) = luma_intra_lane8_sse2(
                c0, c1, c2, c3, c4, c5, c6, c7, _mm_set1_epi16(alpha as i16), _mm_set1_epi16(beta as i16),
            );
            let mut cols2 = cols;
            cols2[1] = pack8_sse2(p2n);
            cols2[2] = pack8_sse2(p1n);
            cols2[3] = pack8_sse2(p0n);
            cols2[4] = pack8_sse2(q0n);
            cols2[5] = pack8_sse2(q1n);
            cols2[6] = pack8_sse2(q2n);
            let rows2 = transpose8x8_sse2(cols2);
            for i in 0..8 {
                store8_sse2(p.wrapping_offset(i as isize * st), rows2[i]);
            }
            y += 8;
        }
        h_luma_intra_range(buf, src, stride, alpha, beta, y, height);
    }
}

/// AVX2 horizontal intra chroma, `height` rows (16 per iteration + tail).
///
/// # Safety
///
/// The caller must guarantee the module-level buffer contract and that AVX2
/// is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_chroma_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    // SAFETY: the caller validated every accessed byte and the row
    // disjointness; AVX2 is available.
    unsafe {
        let base = buf.as_mut_ptr();
        let st = stride;
        let alpha_w = _mm256_set1_epi16(alpha as i16);
        let beta_w = _mm256_set1_epi16(beta as i16);
        let mut y = 0usize;
        while y + 16 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 2);
            let mut rows_lo = [_mm_setzero_si128(); 8];
            let mut rows_hi = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows_lo[i] = load4_sse2(p.wrapping_offset(i as isize * st));
                rows_hi[i] = load4_sse2(p.wrapping_offset((i + 8) as isize * st));
            }
            let cols_lo = transpose8x4_fwd_sse2(rows_lo);
            let cols_hi = transpose8x4_fwd_sse2(rows_hi);
            let mut c = [_mm256_setzero_si256(); 4];
            for j in 0..4 {
                let joined = _mm_unpacklo_epi64(cols_lo[j], cols_hi[j]);
                c[j] = widen16_avx2(joined);
            }
            let (p0n, q0n) = chroma_intra_lane16_avx2(c[0], c[1], c[2], c[3], alpha_w, beta_w);
            let mut cols2_lo = cols_lo;
            let mut cols2_hi = cols_hi;
            let a = pack16_avx2(p0n);
            let b = pack16_avx2(q0n);
            cols2_lo[1] = a;
            cols2_lo[2] = b;
            cols2_hi[1] = _mm_unpackhi_epi64(a, a);
            cols2_hi[2] = _mm_unpackhi_epi64(b, b);
            let rows_lo2 = transpose8x4_inv_sse2(cols2_lo);
            let rows_hi2 = transpose8x4_inv_sse2(cols2_hi);
            for i in 0..8 {
                store4_sse2(p.wrapping_offset(i as isize * st), rows_lo2[i]);
                store4_sse2(p.wrapping_offset((i + 8) as isize * st), rows_hi2[i]);
            }
            y += 16;
        }
        while y + 8 <= height {
            let p = base.wrapping_offset(src as isize + y as isize * st - 2);
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..8 {
                rows[i] = load4_sse2(p.wrapping_offset(i as isize * st));
            }
            let cols = transpose8x4_fwd_sse2(rows);
            let c0 = widen8_sse2(cols[0]);
            let c1 = widen8_sse2(cols[1]);
            let c2 = widen8_sse2(cols[2]);
            let c3 = widen8_sse2(cols[3]);
            let (p0n, q0n) = chroma_intra_lane8_sse2(
                c0, c1, c2, c3, _mm_set1_epi16(alpha as i16), _mm_set1_epi16(beta as i16),
            );
            let mut cols2 = cols;
            cols2[1] = pack8_sse2(p0n);
            cols2[2] = pack8_sse2(q0n);
            let rows2 = transpose8x4_inv_sse2(cols2);
            for i in 0..8 {
                store4_sse2(p.wrapping_offset(i as isize * st), rows2[i]);
            }
            y += 8;
        }
        h_chroma_intra_range(buf, src, stride, alpha, beta, y, height);
    }
}

// ------------------------------------------- fixed-size AVX2 wrappers

/// AVX2 vertical inter luma, 16 columns (upstream `ff_deblock_v_luma_8_avx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_v_luma_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_v_luma_avx2_inner(buf, src, stride, alpha, beta, tc0, 16, 4) }
}

/// AVX2 horizontal inter luma, 16 rows (upstream `ff_deblock_h_luma_8_avx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_luma_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_h_luma_avx2_inner(buf, src, stride, alpha, beta, tc0, 16, 4) }
}

/// AVX2 horizontal inter luma MBAFF, 8 rows (upstream `ff_deblock_h_luma_mbaff_8_avx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_luma_mbaff_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_h_luma_avx2_inner(buf, src, stride, alpha, beta, tc0, 8, 2) }
}

/// AVX2 vertical inter chroma, 8 columns (upstream `ff_deblock_v_chroma_8_avx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_v_chroma_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_v_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, 8, 2) }
}

/// AVX2 horizontal inter chroma, 8 rows (upstream `ff_deblock_h_chroma_8_avx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_chroma_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_h_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, 8, 2) }
}

/// AVX2 horizontal inter chroma 4:2:2, 16 rows (upstream `ff_deblock_h_chroma422_8_avx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_chroma422_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_h_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, 16, 4) }
}

/// AVX2 horizontal inter chroma MBAFF, 4 rows (upstream `ff_deblock_h_chroma_mbaff_8_avx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_chroma_mbaff_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_h_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, 4, 1) }
}

/// AVX2 horizontal inter chroma 4:2:2 MBAFF, 8 rows (upstream `ff_deblock_h_chroma422_mbaff_8_avx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_chroma422_mbaff_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    tc0: &[i8; 4],
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_h_chroma_avx2_inner(buf, src, stride, alpha, beta, tc0, 8, 2) }
}

/// AVX2 horizontal intra chroma 4:2:2, 16 rows (upstream `ff_deblock_h_chroma422_intra_8_avx`).
///
/// Identical to [`deblock_h_chroma_intra_avx2`] (the intra filter has no
/// `tc0` groups); provided for API symmetry with the upstream name.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn deblock_h_chroma422_intra_avx2(
    buf: &mut [u8],
    src: usize,
    stride: isize,
    alpha: i32,
    beta: i32,
    height: usize,
) {
    // SAFETY: the caller guarantees the buffer contract and AVX2.
    unsafe { deblock_h_chroma_intra_avx2(buf, src, stride, alpha, beta, height) }
}

// ------------------------------------------------- loop_filter_strength SIMD

/// Gather 4 bytes at `base + off0 + 8*i` (i = 0..4) into the low 4 bytes.
/// Reads one byte per lane (safe at the end of the 40-entry arrays).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn gather4b_stride8(base: *const u8, off0: isize) -> __m128i {
    // SAFETY: the caller guarantees base + off0 + 24 is inside the array
    // (one byte read per lane).  The byte is zero-extended (`as u8 as i32`)
    // so the unpack interleaves single bytes, not sign-extended dwords.
    unsafe {
        let b0 = _mm_cvtsi32_si128(*base.wrapping_offset(off0) as u8 as i32);
        let b1 = _mm_cvtsi32_si128(*base.wrapping_offset(off0 + 8) as u8 as i32);
        let b2 = _mm_cvtsi32_si128(*base.wrapping_offset(off0 + 16) as u8 as i32);
        let b3 = _mm_cvtsi32_si128(*base.wrapping_offset(off0 + 24) as u8 as i32);
        let a = _mm_unpacklo_epi8(b0, b1);
        let b = _mm_unpacklo_epi8(b2, b3);
        _mm_unpacklo_epi16(a, b)
    }
}

/// Gather 4 `[i16; 2]` sub-blocks at `base + off0 + 8*i` (i = 0..4) into
/// the low 16 bytes (`[x0,y0,x1,y1,..]`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn gather4mv_stride8(base: *const [i16; 2], off0: usize) -> __m128i {
    // SAFETY: the caller guarantees base + off0 + 24 is inside the array
    // (4-byte read per lane).
    unsafe {
        let m0 = _mm_cvtsi32_si128((base.wrapping_add(off0) as *const i32).read_unaligned());
        let m1 = _mm_cvtsi32_si128((base.wrapping_add(off0 + 8) as *const i32).read_unaligned());
        let m2 = _mm_cvtsi32_si128((base.wrapping_add(off0 + 16) as *const i32).read_unaligned());
        let m3 = _mm_cvtsi32_si128((base.wrapping_add(off0 + 24) as *const i32).read_unaligned());
        let a = _mm_unpacklo_epi32(m0, m1);
        let b = _mm_unpacklo_epi32(m2, m3);
        _mm_unpacklo_epi64(a, b)
    }
}

/// `mv[b] - mv[bn]` comparison mask for 4 sub-blocks (8 i16 lanes of
/// `[x0,y0,x1,y1,..]`), reduced to 4 i16 lanes (0xFFFF where
/// `|dx| >= 4 | |dy| >= mvy_limit`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn mv_cmp4_sse2(a: __m128i, b: __m128i, mvy_limit: i32) -> __m128i {
    // SAFETY: SSE2 is available; no memory access.
    unsafe {
        let zero = _mm_setzero_si128();
        // deinterleave x/y (sign-preserving)
        let xa = _mm_packs_epi32(_mm_srai_epi32(_mm_slli_epi32(a, 16), 16), zero);
        let xb = _mm_packs_epi32(_mm_srai_epi32(_mm_slli_epi32(b, 16), 16), zero);
        let ya = _mm_packs_epi32(_mm_srai_epi32(a, 16), zero);
        let yb = _mm_packs_epi32(_mm_srai_epi32(b, 16), zero);
        let ax = abs16_sse2(_mm_sub_epi16(xa, xb));
        let ay = abs16_sse2(_mm_sub_epi16(ya, yb));
        let cx = _mm_cmpgt_epi16(ax, _mm_set1_epi16(3));
        let cy = _mm_cmpgt_epi16(ay, _mm_set1_epi16(mvy_limit as i16 - 1));
        _mm_or_si128(cx, cy)
    }
}

/// `check_mv` vector core: the four reference pairs (low 4 bytes each) and
/// the four mv vectors (low 16 bytes each).  Returns 4 i16 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn check_mv_core_sse2(
    r0a: __m128i,
    r0b: __m128i,
    r1a: __m128i,
    r1b: __m128i,
    m0a: __m128i,
    m0b: __m128i,
    m1a: __m128i,
    m1b: __m128i,
    mvy_limit: i32,
    bidir: bool,
) -> __m128i {
    // SAFETY: SSE2 is available; no memory access.
    unsafe {
        // The ref masks are 4-byte lanes; widen them to 4 i16 lanes BEFORE
        // combining with the mv masks (a byte-wise AND would misalign the
        // sub-block lanes).
        let allones = _mm_set1_epi8(-1);
        let ext = |x: __m128i| _mm_srai_epi16(_mm_unpacklo_epi8(x, x), 8);
        let a = ext(_mm_xor_si128(_mm_cmpeq_epi8(r0a, r0b), allones));
        let ref0ok = ext(_mm_xor_si128(_mm_cmpeq_epi8(r0a, allones), allones));
        let b = mv_cmp4_sse2(m0a, m0b, mvy_limit);
        let mut or_mask = _mm_or_si128(a, _mm_and_si128(ref0ok, b));
        if bidir {
            let c1 = ext(_mm_xor_si128(_mm_cmpeq_epi8(r1a, r1b), allones));
            let d = mv_cmp4_sse2(m1a, m1b, mvy_limit);
            let e = ext(_mm_or_si128(
                _mm_xor_si128(_mm_cmpeq_epi8(r0a, r1b), allones),
                _mm_xor_si128(_mm_cmpeq_epi8(r1a, r0b), allones),
            ));
            let f = _mm_or_si128(
                mv_cmp4_sse2(m0a, m1b, mvy_limit),
                mv_cmp4_sse2(m1a, m0b, mvy_limit),
            );
            let same = _mm_or_si128(
                _mm_or_si128(_mm_or_si128(a, _mm_and_si128(ref0ok, b)), c1),
                d,
            );
            or_mask = _mm_and_si128(same, _mm_or_si128(e, f));
        }
        or_mask
    }
}

/// `check_mv` for 4 contiguous sub-blocks, as 4 i16 lanes (0xFFFF where
/// non-zero).  Literal C `check_mv` (including the `ref[0][b] != -1` guard).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn check_mv4_sse2(
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    loc: usize,
    locn: usize,
    mvy_limit: i32,
    bidir: bool,
) -> __m128i {
    // SAFETY: SSE2 is available; the caller guarantees loc/locn + 4 are
    // inside the 40-entry arrays.
    unsafe {
        let rp = refs[0].as_ptr();
        let r0a = load4_sse2(rp.wrapping_add(loc) as *const u8);
        let r0b = load4_sse2(rp.wrapping_add(locn) as *const u8);
        let mp = mv[0].as_ptr();
        let m0a = _mm_loadu_si128(mp.wrapping_add(loc) as *const __m128i);
        let m0b = _mm_loadu_si128(mp.wrapping_add(locn) as *const __m128i);
        let (r1a, r1b, m1a, m1b) = if bidir {
            let r1p = refs[1].as_ptr();
            let m1p = mv[1].as_ptr();
            (
                load4_sse2(r1p.wrapping_add(loc) as *const u8),
                load4_sse2(r1p.wrapping_add(locn) as *const u8),
                _mm_loadu_si128(m1p.wrapping_add(loc) as *const __m128i),
                _mm_loadu_si128(m1p.wrapping_add(locn) as *const __m128i),
            )
        } else {
            (_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128())
        };
        check_mv_core_sse2(r0a, r0b, r1a, r1b, m0a, m0b, m1a, m1b, mvy_limit, bidir)
    }
}

/// `check_mv` for 4 column-wise pairs `(base + 8*i, base - 1 + 8*i)`
/// (i = 0..4), as 4 i16 lanes.  This is the C `check_mv` layout for the
/// vertical edges (dir = 0).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn check_mv4_col_sse2(
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    base: usize,
    mvy_limit: i32,
    bidir: bool,
) -> __m128i {
    // SAFETY: SSE2 is available; base + 24 + 1 is inside the 40-entry
    // arrays (base = 12 + edge, edge <= 3).
    unsafe {
        let rp = refs[0].as_ptr() as *const u8;
        let r0a = gather4b_stride8(rp, base as isize);
        let r0b = gather4b_stride8(rp, base as isize - 1);
        let mp = mv[0].as_ptr();
        let m0a = gather4mv_stride8(mp, base);
        let m0b = gather4mv_stride8(mp, base - 1);
        let (r1a, r1b, m1a, m1b) = if bidir {
            let r1p = refs[1].as_ptr() as *const u8;
            let m1p = mv[1].as_ptr();
            (
                gather4b_stride8(r1p, base as isize),
                gather4b_stride8(r1p, base as isize - 1),
                gather4mv_stride8(m1p, base),
                gather4mv_stride8(m1p, base - 1),
            )
        } else {
            (_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128())
        };
        check_mv_core_sse2(r0a, r0b, r1a, r1b, m0a, m0b, m1a, m1b, mvy_limit, bidir)
    }
}

/// `max(2*min(nnz_or,1), mv_or & 1)` for 4 contiguous sub-blocks, as 4 i16
/// lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn strength_combine4_sse2(nnz: &[u8; 40], loc: usize, locn: usize, mv_or: __m128i) -> __m128i {
    // SAFETY: SSE2 is available; loc/locn + 4 are inside the 40-entry array.
    unsafe {
        let np = nnz.as_ptr();
        let n0 = load4_sse2(np.wrapping_add(loc) as *const u8);
        let n1 = load4_sse2(np.wrapping_add(locn) as *const u8);
        let nor = _mm_or_si128(n0, n1);
        let nmin = _mm_min_epu8(nor, _mm_set1_epi8(1));
        let n16 = _mm_srai_epi16(_mm_unpacklo_epi8(nmin, nmin), 8);
        let nshift = _mm_slli_epi16(n16, 1);
        _mm_max_epi16(nshift, _mm_and_si128(mv_or, _mm_set1_epi16(1)))
    }
}

/// `max(2*min(nnz_or,1), mv_or & 1)` for 4 column-wise pairs
/// `(base + 8*i, base - 1 + 8*i)`, as 4 i16 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn strength_combine4_col_sse2(nnz: &[u8; 40], base: usize, mv_or: __m128i) -> __m128i {
    // SAFETY: SSE2 is available; base + 24 is inside the 40-entry array.
    unsafe {
        let np = nnz.as_ptr() as *const u8;
        let n0 = gather4b_stride8(np, base as isize);
        let n1 = gather4b_stride8(np, base as isize - 1);
        let nor = _mm_or_si128(n0, n1);
        let nmin = _mm_min_epu8(nor, _mm_set1_epi8(1));
        let n16 = _mm_srai_epi16(_mm_unpacklo_epi8(nmin, nmin), 8);
        let nshift = _mm_slli_epi16(n16, 1);
        _mm_max_epi16(nshift, _mm_and_si128(mv_or, _mm_set1_epi16(1)))
    }
}

/// dir = 0 (vertical edges) column-wise, shared by the SSE2/AVX2 kernels.
/// Reproduces the C `check_mv` + per-edge mask-skip semantics (the asm's
/// row-wise transpose is only equivalent in the decoder's calling context).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn strength_dir0_sse2(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    mvy_limit: i32,
    bidir: bool,
    mask_mv0: i32,
) {
    // SAFETY: SSE2 is available; all indices are inside the fixed arrays.
    unsafe {
        let mut prev_mv_or = _mm_setzero_si128();
        for edge in 0..4usize {
            let base = 12 + edge;
            let mv_or = if (edge as i32) & mask_mv0 == 0 {
                let v = check_mv4_col_sse2(refs, mv, base, mvy_limit, bidir);
                prev_mv_or = v;
                v
            } else {
                prev_mv_or
            };
            let v = strength_combine4_col_sse2(nnz, base, mv_or);
            let dst = bs[0][edge].as_mut_ptr();
            _mm_storel_epi64(dst as *mut __m128i, v);
        }
    }
}

/// SSE2 `ff_h264_loop_filter_strength_mmxext`.
///
/// # Safety
///
/// SSE2 is available; `bs`/`nnz`/`refs`/`mv` are the fixed upstream sizes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn loop_filter_strength_sse2(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: bool,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: bool,
) {
    // SAFETY: SSE2 is available; all array accesses are bounds-checked by
    // the fixed upstream sizes (edges <= 4, step >= 1).
    unsafe {
        let mvy_limit = if field { 2 } else { 4 };
        // dir = 1 (horizontal edges): 4 contiguous sub-blocks per edge.
        let mut edge = 0i32;
        while edge < edges {
            let loc = 12 + 8 * edge as usize;
            let locn = loc - 8;
            let mv_or = if edge & mask_mv1 == 0 {
                check_mv4_sse2(refs, mv, loc, locn, mvy_limit, bidir)
            } else {
                _mm_setzero_si128()
            };
            let v = strength_combine4_sse2(nnz, loc, locn, mv_or);
            let dst = bs[1][edge as usize].as_mut_ptr();
            _mm_storel_epi64(dst as *mut __m128i, v);
            edge += step;
        }
        strength_dir0_sse2(bs, nnz, refs, mv, mvy_limit, bidir, mask_mv0);
    }
}

/// AVX2 `mv[b] - mv[bn]` comparison mask for 8 sub-blocks (16 i16 lanes of
/// `[x0,y0,..]`), reduced to 8 i16 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mv_cmp8_avx2(a: __m256i, b: __m256i, mvy_limit: i32) -> __m256i {
    // SAFETY: AVX2 is available; no memory access.
    unsafe {
        let zero = _mm256_setzero_si256();
        // _mm256_packs_epi32 works per 128-bit lane, so the high 4 dwords
        // land in lanes 8..11; permute4x64(0xD8) compacts them to lanes
        // 4..7 ([x0..x7, 0..0]).
        let compact = |x: __m256i| _mm256_permute4x64_epi64(x, 0xD8);
        let xa = compact(_mm256_packs_epi32(_mm256_srai_epi32(_mm256_slli_epi32(a, 16), 16), zero));
        let xb = compact(_mm256_packs_epi32(_mm256_srai_epi32(_mm256_slli_epi32(b, 16), 16), zero));
        let ya = compact(_mm256_packs_epi32(_mm256_srai_epi32(a, 16), zero));
        let yb = compact(_mm256_packs_epi32(_mm256_srai_epi32(b, 16), zero));
        let ax = abs16_avx2(_mm256_sub_epi16(xa, xb));
        let ay = abs16_avx2(_mm256_sub_epi16(ya, yb));
        let cx = _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(3));
        let cy = _mm256_cmpgt_epi16(ay, _mm256_set1_epi16(mvy_limit as i16 - 1));
        _mm256_or_si256(cx, cy)
    }
}

/// AVX2 `check_mv` for 8 contiguous sub-blocks (two edges), 8 i16 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn check_mv8_avx2(
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    loc0: usize,
    locn0: usize,
    loc1: usize,
    locn1: usize,
    mvy_limit: i32,
    bidir: bool,
) -> __m256i {
    // SAFETY: AVX2 is available; loc/locn + 8 are inside the 40-entry
    // arrays (the two edges are adjacent: loc1 = loc0 + 8).
    unsafe {
        let rp = refs[0].as_ptr();
        let r0a = _mm_unpacklo_epi32(
            load4_sse2(rp.wrapping_add(loc0) as *const u8),
            load4_sse2(rp.wrapping_add(loc1) as *const u8),
        );
        let r0b = _mm_unpacklo_epi32(
            load4_sse2(rp.wrapping_add(locn0) as *const u8),
            load4_sse2(rp.wrapping_add(locn1) as *const u8),
        );
        let allones = _mm_set1_epi8(-1);
        let a = _mm_xor_si128(_mm_cmpeq_epi8(r0a, r0b), allones);
        let ref0ok = _mm_xor_si128(_mm_cmpeq_epi8(r0a, allones), allones);
        let mp = mv[0].as_ptr();
        let m0a = _mm256_castsi128_si256(_mm_loadu_si128(mp.wrapping_add(loc0) as *const __m128i));
        let m0 = _mm256_inserti128_si256(m0a, _mm_loadu_si128(mp.wrapping_add(loc1) as *const __m128i), 1);
        let mn0 = _mm256_castsi128_si256(_mm_loadu_si128(mp.wrapping_add(locn0) as *const __m128i));
        let mn = _mm256_inserti128_si256(mn0, _mm_loadu_si128(mp.wrapping_add(locn1) as *const __m128i), 1);
        let b = mv_cmp8_avx2(m0, mn, mvy_limit);
        let mut or_mask = _mm256_or_si256(
            _mm256_cvtepi8_epi16(a),
            _mm256_and_si256(_mm256_cvtepi8_epi16(ref0ok), b),
        );
        if bidir {
            let r1p = refs[1].as_ptr();
            let r1a = _mm_unpacklo_epi32(
                load4_sse2(r1p.wrapping_add(loc0) as *const u8),
                load4_sse2(r1p.wrapping_add(loc1) as *const u8),
            );
            let r1b = _mm_unpacklo_epi32(
                load4_sse2(r1p.wrapping_add(locn0) as *const u8),
                load4_sse2(r1p.wrapping_add(locn1) as *const u8),
            );
            let c1 = _mm_xor_si128(_mm_cmpeq_epi8(r1a, r1b), allones);
            let m1p = mv[1].as_ptr();
            let m1a = _mm256_castsi128_si256(_mm_loadu_si128(m1p.wrapping_add(loc0) as *const __m128i));
            let m1 = _mm256_inserti128_si256(m1a, _mm_loadu_si128(m1p.wrapping_add(loc1) as *const __m128i), 1);
            let mn1 = _mm256_castsi128_si256(_mm_loadu_si128(m1p.wrapping_add(locn0) as *const __m128i));
            let mn1n = _mm256_inserti128_si256(mn1, _mm_loadu_si128(m1p.wrapping_add(locn1) as *const __m128i), 1);
            let d = mv_cmp8_avx2(m1, mn1n, mvy_limit);
            let e = _mm_or_si128(
                _mm_xor_si128(_mm_cmpeq_epi8(r0a, r1b), allones),
                _mm_xor_si128(_mm_cmpeq_epi8(r1a, r0b), allones),
            );
            let f = _mm256_or_si256(
                mv_cmp8_avx2(m0, mn1n, mvy_limit),
                mv_cmp8_avx2(m1, mn, mvy_limit),
            );
            let same = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_or_si256(
                        _mm256_cvtepi8_epi16(a),
                        _mm256_and_si256(_mm256_cvtepi8_epi16(ref0ok), b),
                    ),
                    _mm256_cvtepi8_epi16(c1),
                ),
                d,
            );
            or_mask = _mm256_and_si256(same, _mm256_or_si256(_mm256_cvtepi8_epi16(e), f));
        }
        or_mask
    }
}

/// AVX2 `strength_combine4` for 8 sub-blocks (two edges).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn strength_combine8_avx2(
    nnz: &[u8; 40],
    loc0: usize,
    locn0: usize,
    loc1: usize,
    locn1: usize,
    mv_or: __m256i,
) -> __m256i {
    // SAFETY: AVX2 is available; indices are inside the 40-entry array.
    unsafe {
        let np = nnz.as_ptr();
        let n0 = _mm_unpacklo_epi32(
            load4_sse2(np.wrapping_add(loc0) as *const u8),
            load4_sse2(np.wrapping_add(loc1) as *const u8),
        );
        let n1 = _mm_unpacklo_epi32(
            load4_sse2(np.wrapping_add(locn0) as *const u8),
            load4_sse2(np.wrapping_add(locn1) as *const u8),
        );
        let nor = _mm_or_si128(n0, n1);
        let nmin = _mm_min_epu8(nor, _mm_set1_epi8(1));
        let n16 = _mm256_cvtepi8_epi16(nmin);
        let nshift = _mm256_slli_epi16(n16, 1);
        _mm256_max_epi16(nshift, _mm256_and_si256(mv_or, _mm256_set1_epi16(1)))
    }
}

/// AVX2 `ff_h264_loop_filter_strength_mmxext` (two edges per iteration).
///
/// # Safety
///
/// AVX2 is available; `bs`/`nnz`/`refs`/`mv` are the fixed upstream sizes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn loop_filter_strength_avx2(
    bs: &mut [[[i16; 4]; 4]; 2],
    nnz: &[u8; 40],
    refs: &[[i8; 40]; 2],
    mv: &[[[i16; 2]; 40]; 2],
    bidir: bool,
    edges: i32,
    step: i32,
    mask_mv0: i32,
    mask_mv1: i32,
    field: bool,
) {
    // SAFETY: AVX2 is available; all array accesses are bounds-checked by
    // the fixed upstream sizes.
    unsafe {
        let mvy_limit = if field { 2 } else { 4 };
        // dir = 1: two edges (8 contiguous sub-blocks) per iteration.  Only
        // when step == 1 (step == 2 visits every other edge).
        let mut edge = 0i32;
        while step == 1 && edge + 2 <= edges {
            let loc0 = 12 + 8 * edge as usize;
            let loc1 = loc0 + 8;
            let locn0 = loc0 - 8;
            let locn1 = loc1 - 8;
            let mut mv_or = check_mv8_avx2(refs, mv, loc0, locn0, loc1, locn1, mvy_limit, bidir);
            // per-edge skip: dir=1 zeroes m0 (pxor) for skipped edges
            let s0 = edge & mask_mv1 != 0;
            let s1 = (edge + 1) & mask_mv1 != 0;
            if s0 || s1 {
                let k0 = if s0 { 0i16 } else { -1i16 };
                let k1 = if s1 { 0i16 } else { -1i16 };
                let keep = _mm256_setr_epi16(
                    k0, k0, k0, k0, k1, k1, k1, k1,
                    k0, k0, k0, k0, k1, k1, k1, k1,
                );
                mv_or = _mm256_and_si256(mv_or, keep);
            }
            let v = strength_combine8_avx2(nnz, loc0, locn0, loc1, locn1, mv_or);
            // low 8 i16 lanes = the two edges' 4+4 sub-blocks; each edge is
            // 4 i16, so the offset is 4*edge i16 (NOT 8*edge bytes).
            let dst = bs[1].as_mut_ptr() as *mut i16;
            let dst = dst.wrapping_add(4 * edge as usize) as *mut __m128i;
            _mm_storeu_si128(dst, _mm256_castsi256_si128(v));
            edge += 2;
        }
        while edge < edges {
            let loc = 12 + 8 * edge as usize;
            let locn = loc - 8;
            let mv_or = if edge & mask_mv1 == 0 {
                check_mv4_sse2(refs, mv, loc, locn, mvy_limit, bidir)
            } else {
                _mm_setzero_si128()
            };
            let v = strength_combine4_sse2(nnz, loc, locn, mv_or);
            let dst = bs[1][edge as usize].as_mut_ptr();
            _mm_storel_epi64(dst as *mut __m128i, v);
            edge += step;
        }
        // dir = 0: column-wise (C semantics), shared with the SSE2 kernel.
        strength_dir0_sse2(bs, nnz, refs, mv, mvy_limit, bidir, mask_mv0);
    }
}

