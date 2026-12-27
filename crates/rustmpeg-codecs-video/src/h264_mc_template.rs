//! H.264 / AVC / MPEG-4 Part 10 inter macroblock motion compensation.
//!
//! Literal port of FFmpeg release/9.1 `libavcodec/h264_mc_template.c` plus the
//! `static` helpers that file is only reachable through (`mc_part_std`,
//! `mc_part_weighted`, `mc_dir_part`, `prefetch_motion`, `await_references`,
//! `get_lowest_part_y`, `get_lowest_part_list_y` from `libavcodec/h264_mb.c`)
//! and the macroblock-type predicates / `scan8` table from
//! `libavcodec/mpegutils.h`, `libavcodec/h264dec.h` and
//! `libavcodec/h264_parse.h`.
//!
//! # Coverage
//!
//! * [`mc_part`] - one partition: dispatches to [`mc_part_weighted`] or
//!   [`mc_part_std`] from `sl.pwt.use_weight` / `implicit_weight`.
//! * [`hl_motion`] - whole-macroblock motion compensation: 16x16, 16x8, 8x16
//!   and 8x8 with all four sub-partition shapes (8x8, 8x4, 4x8, 4x4), for
//!   every chroma format.
//! * [`mc_part_std`] / [`mc_part_weighted`] - list0/list1/bi-prediction
//!   dispatch, explicit vs implicit weights, luma vs chroma weights.
//! * [`mc_dir_part`] - one reference direction: quarter-pel luma, bilinear
//!   chroma (4:2:0 / 4:2:2 / 4:4:4), edge emulation, field-picture chroma
//!   parity fix-up.
//! * [`prefetch_motion`] - cache prefetch hint (no output effect).
//! * [`await_references`] - frame-thread reference progress barrier (no
//!   output effect; a no-op unless `H264McContext::frame_threading`).
//!
//! # Instantiation
//!
//! Upstream this file is a *template*: `libavcodec/h264_mb_template.c`
//! `#include`s it three times (`CHROMA_IDC` 1/2/3) for each of the
//! `SIMPLE`/`BITS` combinations, and `PIXEL_SHIFT` is `0` (8-bit) or `1`
//! (high bit depth).  That yields the eight entry points
//! `hl_motion_{420,422,444}{,_simple_8,_simple_16,_complex}`.
//!
//! Every use of `CHROMA_IDC` / `PIXEL_SHIFT` in the template body is
//! value-level arithmetic (`chroma_idc == 3`, `8 << PIXEL_SHIFT`,
//! `height >> (chroma_idc == 1)`, ...) - there is no `sizeof`, no type
//! selection and no compile-time-only branch.  The Rust port therefore
//! instantiates the template **once at runtime** with `chroma_idc: u32` and
//! `pixel_shift: u32` parameters, which is bit-for-bit equivalent to the
//! eight C copies.  [`hl_motion_420`], [`hl_motion_422`] and
//! [`hl_motion_444`] are convenience wrappers for the three chroma formats
//! at `pixel_shift == 0`.
//!
//! # Mapping onto the local model
//!
//! The crate forbids `unsafe`, so the C pointer model is replaced by slices
//! plus explicit byte offsets:
//!
//! * `uint8_t *dest_y / dest_cb / dest_cr` become a [`DstPlanes`].  For the
//!   real frame it holds three `&mut [u8]` planes and a `usize` byte offset
//!   into each (the C pointer value relative to the plane base); all C
//!   `dest += ...` pointer arithmetic becomes `dst.add_off(p, ...)`.  For
//!   the bi-pred scratchpad it holds the whole buffer plus three offsets,
//!   because the C scratchpad *interleaves* `tmp_cb` / `tmp_cr` by row
//!   (see [`DstPlanes`]).
//! * `pic->data[p]` becomes `H264Ref::data[p]: &[u8]` (the whole reference
//!   plane); `src_y = pic->data[0] + offset` becomes a signed `isize`
//!   offset passed to the kernel.  Offsets are non-negative by the time a
//!   kernel is called (see [`mc_dir_part`]), so the kernel sees `usize`.
//! * `sl->edge_emu_buffer` / `sl->bipred_scratchpad` are `Vec<u8>` fields
//!   that [`hl_motion`] `std::mem::take`s out of the slice context before
//!   descending into the helpers and restores afterwards.  This is the same
//!   ownership trick used by `rustmpeg-codecs-video::h264` and avoids
//!   aliasing `&mut sl` with `&sl` inside the helpers.
//! * The DSP kernels (`qpel_mc_func`, `h264_chroma_mc_func`,
//!   `h264_weight_func`, `h264_biweight_func`, `emulated_edge_mc`,
//!   `prefetch`) are **injected function pointers**, exactly as they are
//!   context members in C.  Their Rust signatures take the whole backing
//!   buffer plus a byte offset instead of a raw pointer, e.g.
//!   `fn(dst: &mut [u8], dst_off: usize, src: &[u8], src_off: usize, stride: isize)`.
//!   The C `qpel_mc_func` signature is `void (*)(uint8_t *dst, const
//!   uint8_t *src, ptrdiff_t stride)`; the width/height are encoded in
//!   *which* table entry is called (`qpix_op[luma_xy]` for luma,
//!   `chroma_op` for chroma), never in the arguments.
//! * `h->vdsp.prefetch` and `ff_thread_await_progress` have no effect on
//!   decoded pixels.  They are still called (with the same arguments the C
//!   code computes) so the control flow is identical, but the default
//!   implementations are no-ops.
//!
//! # Bit-exactness
//!
//! All arithmetic is the C `int` / `ptrdiff_t` evaluation order with
//! two's-complement wrapping.  Shifts use `wrapping_shl`-free plain `<<`
//! on values that are in range (the C code relies on the same).  The
//! `(unsigned)my << (chroma_idc == 2)` chroma sub-pixel y coordinate is
//! reproduced with `my as u32` (a wrapping cast, matching C's unsigned
//! conversion) before the shift and mask.  No floating point is involved.
//!
//! # Documented limits
//!
//! * `av_assert2(IS_INTER(mb_type))`, `av_assert2(IS_8X8(mb_type))`,
//!   `av_assert2(IS_SUB_4X4(sub_mb_type))` and the `av_assert2`s in
//!   `await_references` are no-ops at FFmpeg's default `ASSERT_LEVEL == 0`.
//!   They are documented but not reproduced as panics.
//! * `HAVE_THREADS && (h->avctx->active_thread_type & FF_THREAD_FRAME)` is
//!   modelled by `H264McContext::frame_threading`.  When false (the only
//!   mode the oracle exercises) [`await_references`] is not called, exactly
//!   like C.  When true, the ported barrier calls
//!   `H264McContext::await_progress` (default no-op) - real thread
//!   synchronisation is out of scope for this module.
//! * `CONFIG_GRAY` is modelled as the constant [`CONFIG_GRAY`] (the default
//!   FFmpeg build value, `1`).  The gray check is
//!   `CONFIG_GRAY && h.flags & AV_CODEC_FLAG_GRAY`.
//! * C does not bounds-check `ref_cache[...]` / `ref_list[...]`: the
//!   reference index must be in `0..48` (and non-negative) whenever
//!   `list0`/`list1` is set.  Rust panics on a violation where C would read
//!   out of bounds.
//! * The kernels are responsible for their own bounds.  They receive the
//!   whole plane and a byte offset; a kernel that reads or writes past the
//!   slice panics (C would corrupt the heap).
//! * `prefetch_motion`'s chroma prefetch stride is `src[2] - src[1]`, a C
//!   pointer difference between the Cb and Cr plane bases.  Safe Rust
//!   cannot form that difference; the port passes `sl.uvlinesize` as a
//!   documented stand-in.  The call is a cache hint with no output effect.
//! * Field pictures (PAFF) and MBAFF are supported by the ported code
//!   (the `MB_FIELD` / `MB_MBAFF` / `FRAME_MBAFF` macros are reproduced),
//!   but the oracle fixtures only exercise frame pictures.
//!
//! # Traps
//!
//! * `8 << pixel_shift + (chroma_idc == 3)` (the bi-pred scratch `tmp_cr`
//!   offset) parses in C as `8 << (pixel_shift + (chroma_idc == 3))`
//!   because `+` binds tighter than `<<`.  The Rust port writes the
//!   parentheses explicitly.
//! * `2 * x_offset << pixel_shift` parses as `(2 * x_offset) <<
//!   pixel_shift` (shift binds looser than `*`).
//! * `((unsigned)my << (chroma_idc == 2)) & 7` is an *unsigned* shift of a
//!   possibly negative `my`; a signed Rust shift would be a different
//!   (arithmetic) value.  The port casts to `u32` first.
//! * `mc_part` reads `implicit_weight[ref_cache[0][scan8[n]]][ref_cache[1][scan8[n]]][mb_y & 1]`
//!   only when `use_weight == 2 && list0 && list1`; the short-circuit
//!   order matters because the reference indices are not validated.
//! * `mc_part_std` switches `qpix_op`/`chroma_op` from `put` to `avg`
//!   *after* the list0 call, so list1 averages into the list0 result.
//! * `mc_part_weighted`'s 4:4:4 branch aliases `chroma_weight_op` /
//!   `chroma_weight_avg` to the luma weight functions and uses
//!   `chroma_height == height`.
//! * `hl_motion`'s 8x8 loop passes `&weight_op[1]` / `&weight_op[2]` (a
//!   pointer *into* the table), so `mc_part`'s `weight_op[0]` / `[1]`
//!   indexes are relative to that sub-pointer.  The Rust port passes
//!   `&weight_op[1..]` / `&weight_op[2..]` slices.
//! * `mc_dir_part`'s `emu` flag is shared between luma and chroma: a luma
//!   edge-emulation also forces chroma edge-emulation, and the 4:2:0 field
//!   parity fix-up can *additionally* set it after the luma block.
//! * `my += 2 * ((sl->mb_y & 1) - (pic->reference - 1))` runs *after* the
//!   luma kernels and only for `chroma_idc == 1 && MB_FIELD(sl)`; it
//!   changes the chroma source offset and can flip `emu`.
//! * C passes `dest_y` / `dest_cb` / `dest_cr` to `mc_part` **by value**:
//!   `mc_part_std` / `mc_part_weighted` advance their local copies, so every
//!   `mc_part` call starts from the caller's base offset.  The Rust port
//!   mutates the shared [`DstPlanes`] offsets, so [`mc_part`] saves and
//!   restores them around the dispatch (without this, the 8x8 loop's four
//!   sub-blocks would accumulate offsets).
//! * After edge emulation the C code *reassigns* `src_y` / `src_cb` /
//!   `src_cr` into `sl->edge_emu_buffer`; the kernels then read the emu
//!   buffer, not the reference plane.  [`mc_dir_part`] models this with an
//!   `if emu_flag { (&*emu, off) } else { (pic.data[p], off) }` source
//!   selection.
//! * The bi-pred scratchpad is one flat buffer with `tmp_cb` / `tmp_cr`
//!   *interleaved by row* (the chroma kernels write 8 bytes per row, so
//!   `tmp_cb` row `r` is `[r*mb_uvlinesize, +8)` and `tmp_cr` row `r` is
//!   `[r*mb_uvlinesize+8, +16)`).  Safe Rust cannot hand out two `&mut`
//!   views of one buffer, hence the [`DstPlanes::Scratch`] variant.

// Literal port of C pointer arithmetic and C identifier spelling, so the
// pedantic lints below are inherent here (same convention as g728_template.rs
// and mpeg4videodsp.rs).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::erasing_op,
    clippy::identity_op,
    clippy::large_stack_arrays,
    clippy::many_single_char_names,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

/// `CONFIG_GRAY` (libavcodec/config.h) for a default FFmpeg build.
pub const CONFIG_GRAY: bool = true;

/// `AV_CODEC_FLAG_GRAY` (libavcodec/avcodec.h): `(1 << 13)`.
pub const AV_CODEC_FLAG_GRAY: u32 = 1 << 13;

/// `PICT_TOP_FIELD` (libavcodec/mpegutils.h).
pub const PICT_TOP_FIELD: i32 = 1;
/// `PICT_BOTTOM_FIELD` (libavcodec/mpegutils.h).
pub const PICT_BOTTOM_FIELD: i32 = 2;
/// `PICT_FRAME` (libavcodec/mpegutils.h).
pub const PICT_FRAME: i32 = 3;

// ---------------------------------------------------------------------------
// Macroblock type bits (libavcodec/mpegutils.h, libavcodec/h264_parse.h)
// ---------------------------------------------------------------------------

/// `MB_TYPE_INTRA4x4` (1 << 0).
pub const MB_TYPE_INTRA4X4: u32 = 1 << 0;
/// `MB_TYPE_INTRA16x16` (1 << 1).
pub const MB_TYPE_INTRA16X16: u32 = 1 << 1;
/// `MB_TYPE_INTRA_PCM` (1 << 2).
pub const MB_TYPE_INTRA_PCM: u32 = 1 << 2;
/// `MB_TYPE_16x16` (1 << 3).
pub const MB_TYPE_16X16: u32 = 1 << 3;
/// `MB_TYPE_16x8` (1 << 4).
pub const MB_TYPE_16X8: u32 = 1 << 4;
/// `MB_TYPE_8x16` (1 << 5).
pub const MB_TYPE_8X16: u32 = 1 << 5;
/// `MB_TYPE_8x8` (1 << 6).
pub const MB_TYPE_8X8: u32 = 1 << 6;
/// `MB_TYPE_INTERLACED` (1 << 7).
pub const MB_TYPE_INTERLACED: u32 = 1 << 7;
/// `MB_TYPE_DIRECT2` (1 << 8).
pub const MB_TYPE_DIRECT2: u32 = 1 << 8;
/// `MB_TYPE_CODEC_SPECIFIC` (1 << 9).
pub const MB_TYPE_CODEC_SPECIFIC: u32 = 1 << 9;
/// `MB_TYPE_CBP` (1 << 10).
pub const MB_TYPE_CBP: u32 = 1 << 10;
/// `MB_TYPE_QUANT` (1 << 11).
pub const MB_TYPE_QUANT: u32 = 1 << 11;
/// `MB_TYPE_P0L0` (1 << 12).
pub const MB_TYPE_P0L0: u32 = 1 << 12;
/// `MB_TYPE_P1L0` (1 << 13).
pub const MB_TYPE_P1L0: u32 = 1 << 13;
/// `MB_TYPE_P0L1` (1 << 14).
pub const MB_TYPE_P0L1: u32 = 1 << 14;
/// `MB_TYPE_P1L1` (1 << 15).
pub const MB_TYPE_P1L1: u32 = 1 << 15;
/// `MB_TYPE_GMC` (1 << 16).
pub const MB_TYPE_GMC: u32 = 1 << 16;
/// `MB_TYPE_SKIP` (1 << 17).
pub const MB_TYPE_SKIP: u32 = 1 << 17;
/// `MB_TYPE_ACPRED` (1 << 18).
pub const MB_TYPE_ACPRED: u32 = 1 << 18;
/// `MB_TYPE_8x8DCT` (0x01000000, h264_parse.h).
pub const MB_TYPE_8X8DCT: u32 = 0x0100_0000;
/// `MB_TYPE_REF0` = `MB_TYPE_CODEC_SPECIFIC` (h264_parse.h).
pub const MB_TYPE_REF0: u32 = MB_TYPE_CODEC_SPECIFIC;

/// `IS_INTRA4x4(a)` (mpegutils.h).
#[inline]
pub fn is_intra4x4(a: u32) -> bool {
    a & MB_TYPE_INTRA4X4 != 0
}
/// `IS_INTRA16x16(a)` (mpegutils.h).
#[inline]
pub fn is_intra16x16(a: u32) -> bool {
    a & MB_TYPE_INTRA16X16 != 0
}
/// `IS_PCM(a)` (mpegutils.h).
#[inline]
pub fn is_pcm(a: u32) -> bool {
    a & MB_TYPE_INTRA_PCM != 0
}
/// `IS_INTRA(a)` (mpegutils.h): `a & 7`.
#[inline]
pub fn is_intra(a: u32) -> bool {
    a & 7 != 0
}
/// `IS_INTER(a)` (mpegutils.h).
#[inline]
pub fn is_inter(a: u32) -> bool {
    a & (MB_TYPE_16X16 | MB_TYPE_16X8 | MB_TYPE_8X16 | MB_TYPE_8X8) != 0
}
/// `IS_SKIP(a)` (mpegutils.h).
#[inline]
pub fn is_skip(a: u32) -> bool {
    a & MB_TYPE_SKIP != 0
}
/// `IS_INTRA_PCM(a)` (mpegutils.h).
#[inline]
pub fn is_intra_pcm(a: u32) -> bool {
    a & MB_TYPE_INTRA_PCM != 0
}
/// `IS_INTERLACED(a)` (mpegutils.h).
#[inline]
pub fn is_interlaced(a: u32) -> bool {
    a & MB_TYPE_INTERLACED != 0
}
/// `IS_DIRECT(a)` (mpegutils.h).
#[inline]
pub fn is_direct(a: u32) -> bool {
    a & MB_TYPE_DIRECT2 != 0
}
/// `IS_GMC(a)` (mpegutils.h).
#[inline]
pub fn is_gmc(a: u32) -> bool {
    a & MB_TYPE_GMC != 0
}
/// `IS_16X16(a)` (mpegutils.h).
#[inline]
pub fn is_16x16(a: u32) -> bool {
    a & MB_TYPE_16X16 != 0
}
/// `IS_16X8(a)` (mpegutils.h).
#[inline]
pub fn is_16x8(a: u32) -> bool {
    a & MB_TYPE_16X8 != 0
}
/// `IS_8X16(a)` (mpegutils.h).
#[inline]
pub fn is_8x16(a: u32) -> bool {
    a & MB_TYPE_8X16 != 0
}
/// `IS_8X8(a)` (mpegutils.h).
#[inline]
pub fn is_8x8(a: u32) -> bool {
    a & MB_TYPE_8X8 != 0
}
/// `IS_8x8DCT(a)` (h264_parse.h).
#[inline]
pub fn is_8x8dct(a: u32) -> bool {
    a & MB_TYPE_8X8DCT != 0
}
/// `IS_REF0(a)` (h264dec.h).
#[inline]
pub fn is_ref0(a: u32) -> bool {
    a & MB_TYPE_REF0 != 0
}
/// `IS_SUB_8X8(a)` (h264dec.h): reuses `MB_TYPE_16x16`.
#[inline]
pub fn is_sub_8x8(a: u32) -> bool {
    a & MB_TYPE_16X16 != 0
}
/// `IS_SUB_8X4(a)` (h264dec.h): reuses `MB_TYPE_16x8`.
#[inline]
pub fn is_sub_8x4(a: u32) -> bool {
    a & MB_TYPE_16X8 != 0
}
/// `IS_SUB_4X8(a)` (h264dec.h): reuses `MB_TYPE_8x16`.
#[inline]
pub fn is_sub_4x8(a: u32) -> bool {
    a & MB_TYPE_8X16 != 0
}
/// `IS_SUB_4X4(a)` (h264dec.h): reuses `MB_TYPE_8x8`.
#[inline]
pub fn is_sub_4x4(a: u32) -> bool {
    a & MB_TYPE_8X8 != 0
}
/// `IS_DIR(a, part, list)` (h264dec.h).
#[inline]
pub fn is_dir(a: u32, part: u32, list: u32) -> bool {
    a & (MB_TYPE_P0L0 << (part + 2 * list)) != 0
}
/// `USES_LIST(a, list)` (h264dec.h).
#[inline]
pub fn uses_list(a: u32, list: u32) -> bool {
    a & ((MB_TYPE_P0L0 | MB_TYPE_P1L0) << (2 * list)) != 0
}

/// `scan8[16 * 3 + 3]` (libavcodec/h264_parse.h).
pub const SCAN8: [u8; 16 * 3 + 3] = [
    4 + 1 * 8, 5 + 1 * 8, 4 + 2 * 8, 5 + 2 * 8,
    6 + 1 * 8, 7 + 1 * 8, 6 + 2 * 8, 7 + 2 * 8,
    4 + 3 * 8, 5 + 3 * 8, 4 + 4 * 8, 5 + 4 * 8,
    6 + 3 * 8, 7 + 3 * 8, 6 + 4 * 8, 7 + 4 * 8,
    4 + 6 * 8, 5 + 6 * 8, 4 + 7 * 8, 5 + 7 * 8,
    6 + 6 * 8, 7 + 6 * 8, 6 + 7 * 8, 7 + 7 * 8,
    4 + 8 * 8, 5 + 8 * 8, 4 + 9 * 8, 5 + 9 * 8,
    6 + 8 * 8, 7 + 8 * 8, 6 + 9 * 8, 7 + 9 * 8,
    4 + 11 * 8, 5 + 11 * 8, 4 + 12 * 8, 5 + 12 * 8,
    6 + 11 * 8, 7 + 11 * 8, 6 + 12 * 8, 7 + 12 * 8,
    4 + 13 * 8, 5 + 13 * 8, 4 + 14 * 8, 5 + 14 * 8,
    6 + 13 * 8, 7 + 13 * 8, 6 + 14 * 8, 7 + 14 * 8,
    0 + 0 * 8, 0 + 5 * 8, 0 + 10 * 8,
];

// ---------------------------------------------------------------------------
// Injected DSP kernel signatures (libavcodec/qpeldsp.h, h264chroma.h,
// h264dsp.h, videodsp.h) - adapted to safe slices + byte offsets.
// ---------------------------------------------------------------------------

/// `qpel_mc_func` (qpeldsp.h): `void (*)(uint8_t *dst, const uint8_t *src,
/// ptrdiff_t stride)`.
///
/// The Rust form passes the whole backing buffer plus the byte offset of the
/// C `dst` / `src` pointer.  The block width/height is implied by *which*
/// table entry is called (`qpix_op[luma_xy]`), never by an argument.
pub type QpelMcFunc =
    fn(dst: &mut [u8], dst_off: usize, src: &[u8], src_off: usize, stride: isize);

/// `h264_chroma_mc_func` (h264chroma.h):
/// `void (*)(uint8_t *dst, const uint8_t *src, ptrdiff_t srcStride, int h, int x, int y)`.
pub type H264ChromaMcFunc = fn(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: isize,
    h: i32,
    x: i32,
    y: i32,
);

/// `h264_weight_func` (h264dsp.h):
/// `void (*)(uint8_t *block, ptrdiff_t stride, int height, int log2_denom, int weight, int offset)`.
pub type H264WeightFunc = fn(
    block: &mut [u8],
    off: usize,
    stride: isize,
    height: i32,
    log2_denom: i32,
    weight: i32,
    offset: i32,
);

/// `h264_biweight_func` (h264dsp.h):
/// `void (*)(uint8_t *dst, uint8_t *src, ptrdiff_t stride, int height, int log2_denom, int weightd, int weights, int offset)`.
pub type H264BiweightFunc = fn(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: isize,
    height: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
);

/// `VideoDSPContext::emulated_edge_mc` (videodsp.h):
/// `void (*)(uint8_t *dst, const uint8_t *src, ptrdiff_t dst_linesize, ptrdiff_t src_linesize, int block_w, int block_h, int src_x, int src_y, int w, int h)`.
///
/// `src_off` is signed because the C `src` pointer may point *before* the
/// plane base (the caller subtracts the qpel border).
pub type EmulatedEdgeMcFunc = fn(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: isize,
    dst_linesize: isize,
    src_linesize: isize,
    block_w: i32,
    block_h: i32,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
);

/// `VideoDSPContext::prefetch` (videodsp.h):
/// `void (*)(const uint8_t *buf, ptrdiff_t stride, int h)`.
///
/// Cache hint only - no effect on decoded pixels.
pub type PrefetchFunc = fn(buf: &[u8], off: isize, stride: isize, h: i32);

/// `ff_thread_await_progress` (libavcodec/pthread_frame.c) stand-in.
///
/// Thread synchronisation only - no effect on decoded pixels.
pub type AwaitProgressFunc = fn(pic: &H264PictureRef, row: i32, field: i32);

// ---------------------------------------------------------------------------
// Context / slice state
// ---------------------------------------------------------------------------

/// `H264PredWeightTable` (libavcodec/h264_parse.h).
///
/// `Default` is implemented by hand because the `48`-element arrays are
/// larger than the `Default` blanket impl covers.
#[derive(Clone)]
pub struct H264PredWeightTable {
    /// `use_weight`.
    pub use_weight: i32,
    /// `use_weight_chroma`.
    pub use_weight_chroma: i32,
    /// `luma_log2_weight_denom`.
    pub luma_log2_weight_denom: i32,
    /// `chroma_log2_weight_denom`.
    pub chroma_log2_weight_denom: i32,
    /// `luma_weight_flag[2]`.
    pub luma_weight_flag: [i32; 2],
    /// `chroma_weight_flag[2]`.
    pub chroma_weight_flag: [i32; 2],
    /// `luma_weight[48][2][2]`.
    pub luma_weight: [[[i32; 2]; 2]; 48],
    /// `chroma_weight[48][2][2][2]`.
    pub chroma_weight: [[[[i32; 2]; 2]; 2]; 48],
    /// `implicit_weight[48][48][2]`.
    pub implicit_weight: [[[i32; 2]; 48]; 48],
}

impl Default for H264PredWeightTable {
    fn default() -> Self {
        Self {
            use_weight: 0,
            use_weight_chroma: 0,
            luma_log2_weight_denom: 0,
            chroma_log2_weight_denom: 0,
            luma_weight_flag: [0; 2],
            chroma_weight_flag: [0; 2],
            luma_weight: [[[0; 2]; 2]; 48],
            chroma_weight: [[[[0; 2]; 2]; 2]; 48],
            implicit_weight: [[[0; 2]; 48]; 48],
        }
    }
}

/// The subset of `H264Picture` needed by the frame-thread barrier
/// (`ref->parent->...`).
#[derive(Clone, Copy, Default)]
pub struct H264PictureRef {
    /// `parent->tf.progress`.
    pub tf_progress: i32,
    /// `parent->field_picture`.
    pub field_picture: bool,
    /// `parent->reference`.
    pub reference: i32,
}

/// `H264Ref` (libavcodec/h264dec.h) - one reference picture plane set.
#[derive(Clone, Copy)]
pub struct H264Ref<'a> {
    /// `data[3]` - whole reference planes (safe-Rust stand-in for `uint8_t *data[3]`).
    pub data: [&'a [u8]; 3],
    /// `linesize[3]`.
    pub linesize: [isize; 3],
    /// `reference`.
    pub reference: i32,
    /// `poc`.
    pub poc: i32,
    /// `pic_id`.
    pub pic_id: i32,
    /// `parent` (only used by [`await_references`]).
    pub parent: H264PictureRef,
}

impl H264Ref<'_> {
    /// An all-zero / empty reference (the C zero-initialised `H264Ref`).
    pub const fn empty() -> Self {
        Self {
            data: [&[]; 3],
            linesize: [0; 3],
            reference: 0,
            poc: 0,
            pic_id: 0,
            parent: H264PictureRef {
                tf_progress: 0,
                field_picture: false,
                reference: 0,
            },
        }
    }
}

impl Default for H264Ref<'_> {
    fn default() -> Self {
        Self::empty()
    }
}

/// The parts of `H264Context` (libavcodec/h264dec.h) read by
/// `h264_mc_template.c` / `h264_mb.c`.
#[derive(Clone)]
pub struct H264McContext {
    /// `h->mb_width` (coded width in macroblocks).
    pub mb_width: i32,
    /// `h->mb_height` (coded height in macroblocks).
    pub mb_height: i32,
    /// `h->picture_structure` (`PICT_FRAME` / `PICT_TOP_FIELD` / `PICT_BOTTOM_FIELD`).
    pub picture_structure: i32,
    /// `h->mb_aff_frame` (`FRAME_MBAFF(h)`).
    pub mb_aff_frame: bool,
    /// `h->flags` (only `AV_CODEC_FLAG_GRAY` is consulted).
    pub flags: u32,
    /// `h->cur_pic.mb_type[sl->mb_xy]` - the current macroblock type.
    pub cur_pic_mb_type: u32,
    /// `h->cur_pic.tf.progress` (frame-thread barrier).
    pub cur_pic_tf_progress: i32,
    /// `HAVE_THREADS && (h->avctx->active_thread_type & FF_THREAD_FRAME)`.
    pub frame_threading: bool,
    /// `h->vdsp.emulated_edge_mc`.
    pub emulated_edge_mc: EmulatedEdgeMcFunc,
    /// `h->vdsp.prefetch`.
    pub prefetch: PrefetchFunc,
    /// `ff_thread_await_progress`.
    pub await_progress: AwaitProgressFunc,
}

impl Default for H264McContext {
    fn default() -> Self {
        Self {
            mb_width: 0,
            mb_height: 0,
            picture_structure: PICT_FRAME,
            mb_aff_frame: false,
            flags: 0,
            cur_pic_mb_type: 0,
            cur_pic_tf_progress: 0,
            frame_threading: false,
            emulated_edge_mc: noop_emulated_edge_mc,
            prefetch: noop_prefetch,
            await_progress: noop_await_progress,
        }
    }
}

/// `H264SliceContext` (libavcodec/h264dec.h) - the fields read by the MC code.
///
/// `Default` is implemented by hand because the `40`/`48`-element arrays are
/// larger than the `Default` blanket impl covers.
#[derive(Clone)]
pub struct H264McSlice<'a> {
    /// `sl->mb_x`.
    pub mb_x: i32,
    /// `sl->mb_y`.
    pub mb_y: i32,
    /// `sl->mb_xy`.
    pub mb_xy: usize,
    /// `sl->mb_linesize` (may be `linesize * 2` for MBAFF).
    pub mb_linesize: isize,
    /// `sl->mb_uvlinesize`.
    pub mb_uvlinesize: isize,
    /// `sl->linesize`.
    pub linesize: isize,
    /// `sl->uvlinesize`.
    pub uvlinesize: isize,
    /// `sl->mb_field_decoding_flag` (`MB_FIELD(sl)`).
    pub mb_field_decoding_flag: bool,
    /// `sl->mb_mbaff` (`MB_MBAFF(sl)`).
    pub mb_mbaff: bool,
    /// `sl->list_count`.
    pub list_count: i32,
    /// `sl->ref_cache[2][5 * 8]`.
    pub ref_cache: [[i8; 5 * 8]; 2],
    /// `sl->mv_cache[2][5 * 8][2]`.
    pub mv_cache: [[[i16; 2]; 5 * 8]; 2],
    /// `sl->sub_mb_type[4]`.
    pub sub_mb_type: [u32; 4],
    /// `sl->pwt`.
    pub pwt: H264PredWeightTable,
    /// `sl->edge_emu_buffer` (taken out by [`hl_motion`]).
    pub edge_emu_buffer: Vec<u8>,
    /// `sl->bipred_scratchpad` (taken out by [`hl_motion`]).
    pub bipred_scratchpad: Vec<u8>,
    /// `sl->ref_list[2][48]`.
    pub ref_list: [[H264Ref<'a>; 48]; 2],
}

impl Default for H264McSlice<'_> {
    fn default() -> Self {
        Self {
            mb_x: 0,
            mb_y: 0,
            mb_xy: 0,
            mb_linesize: 0,
            mb_uvlinesize: 0,
            linesize: 0,
            uvlinesize: 0,
            mb_field_decoding_flag: false,
            mb_mbaff: false,
            list_count: 0,
            ref_cache: [[0; 5 * 8]; 2],
            mv_cache: [[[0; 2]; 5 * 8]; 2],
            sub_mb_type: [0; 4],
            pwt: H264PredWeightTable::default(),
            edge_emu_buffer: Vec::new(),
            bipred_scratchpad: Vec::new(),
            ref_list: [[H264Ref::empty(); 48]; 2],
        }
    }
}

/// The destination of `mc_part` / `mc_dir_part`: either the three real frame
/// planes, or the bi-prediction scratchpad.
///
/// # Why an enum
///
/// The C bi-pred scratchpad is **not** three disjoint planes.  It is one
/// flat buffer with
///
/// ```text
/// tmp_cb = scratch
/// tmp_cr = scratch + (8 << pixel_shift + (chroma_idc == 3))
/// tmp_y  = scratch + 16 * mb_uvlinesize
/// ```
///
/// and the chroma kernels write only 8 bytes per row (stride
/// `mb_uvlinesize`), so `tmp_cb` row `r` lives at `[r*mb_uvlinesize,
/// r*mb_uvlinesize+8)` and `tmp_cr` row `r` at `[r*mb_uvlinesize+8,
/// r*mb_uvlinesize+16)`: the two chroma blocks are **interleaved by row**,
/// adjacent within each row, not overlapping.  Safe Rust cannot hand out two
/// `&mut [u8]` views of the same buffer, so the scratch variant keeps the
/// whole buffer plus three byte offsets and the kernels index into it.
///
/// `y_off` / `cb_off` / `cr_off` are the C pointer values (byte offsets from
/// the buffer base); all C `dest += ...` pointer arithmetic mutates them.
pub enum DstPlanes<'a> {
    /// Three disjoint destination planes (the real frame).
    Planes {
        /// `dest_y` plane.
        y: &'a mut [u8],
        /// `dest_cb` plane.
        cb: &'a mut [u8],
        /// `dest_cr` plane.
        cr: &'a mut [u8],
        /// Byte offset of `dest_y`.
        y_off: usize,
        /// Byte offset of `dest_cb`.
        cb_off: usize,
        /// Byte offset of `dest_cr`.
        cr_off: usize,
    },
    /// One bi-prediction scratchpad buffer; `cb`/`cr` are interleaved by row.
    Scratch {
        /// The whole scratchpad.
        buf: &'a mut [u8],
        /// Byte offset of `tmp_y`.
        y_off: usize,
        /// Byte offset of `tmp_cb` (always 0).
        cb_off: usize,
        /// Byte offset of `tmp_cr`.
        cr_off: usize,
    },
}

impl<'a> DstPlanes<'a> {
    /// Three disjoint destination planes (the real frame).
    pub fn new_planes(
        y: &'a mut [u8],
        cb: &'a mut [u8],
        cr: &'a mut [u8],
    ) -> Self {
        Self::Planes {
            y,
            cb,
            cr,
            y_off: 0,
            cb_off: 0,
            cr_off: 0,
        }
    }

    /// Build the bi-prediction scratchpad view used by `mc_part_weighted`:
    /// `tmp_cb = scratch`, `tmp_cr = scratch + (8 << pixel_shift + (chroma_idc == 3))`,
    /// `tmp_y = scratch + 16 * mb_uvlinesize`.
    ///
    /// The C expression `8 << pixel_shift + (chroma_idc == 3)` parses as
    /// `8 << (pixel_shift + (chroma_idc == 3))` (`+` binds tighter than `<<`).
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_scratch(
        scratch: &'a mut [u8],
        mb_uvlinesize: isize,
        pixel_shift: u32,
        chroma_idc: u32,
    ) -> Self {
        let y_off = 16usize.wrapping_mul(mb_uvlinesize as usize);
        let cr_off = 8usize << (pixel_shift + u32::from(chroma_idc == 3));
        Self::Scratch {
            buf: scratch,
            y_off,
            cb_off: 0,
            cr_off,
        }
    }

    /// Byte offset of plane `p` (0 = y, 1 = cb, 2 = cr).
    pub fn off(&self, p: usize) -> usize {
        match self {
            Self::Planes {
                y_off, cb_off, cr_off, ..
            }
            | Self::Scratch {
                y_off, cb_off, cr_off, ..
            } => match p {
                0 => *y_off,
                1 => *cb_off,
                _ => *cr_off,
            },
        }
    }

    /// Set the byte offset of plane `p`.
    fn set_off(&mut self, p: usize, v: usize) {
        let off = match self {
            Self::Planes {
                y_off, cb_off, cr_off, ..
            }
            | Self::Scratch {
                y_off, cb_off, cr_off, ..
            } => match p {
                0 => y_off,
                1 => cb_off,
                _ => cr_off,
            },
        };
        *off = v;
    }

    /// Add `delta` to the byte offset of plane `p`.
    fn add_off(&mut self, p: usize, delta: isize) {
        let off = match self {
            Self::Planes {
                y_off, cb_off, cr_off, ..
            }
            | Self::Scratch {
                y_off, cb_off, cr_off, ..
            } => match p {
                0 => y_off,
                1 => cb_off,
                _ => cr_off,
            },
        };
        *off = (*off as isize + delta) as usize;
    }

    /// `(buffer, byte offset)` of plane `p`.
    fn plane(&mut self, p: usize) -> (&mut [u8], usize) {
        match self {
            Self::Planes {
                y, cb, cr,
                y_off, cb_off, cr_off,
            } => {
                let off = match p {
                    0 => *y_off,
                    1 => *cb_off,
                    _ => *cr_off,
                };
                let buf = match p {
                    0 => &mut **y,
                    1 => &mut **cb,
                    _ => &mut **cr,
                };
                (buf, off)
            }
            Self::Scratch {
                buf,
                y_off, cb_off, cr_off,
            } => {
                let off = match p {
                    0 => *y_off,
                    1 => *cb_off,
                    _ => *cr_off,
                };
                (&mut **buf, off)
            }
        }
    }

    /// `qpix_op[luma_xy](plane, off, src, src_off, stride)`.
    fn put_qpel(
        &mut self,
        f: QpelMcFunc,
        p: usize,
        src: &[u8],
        src_off: usize,
        stride: isize,
    ) {
        let (buf, off) = self.plane(p);
        f(buf, off, src, src_off, stride);
    }

    /// `qpix_op[luma_xy](plane, off + dst_delta, src, src_off, stride)`.
    fn put_qpel_at(
        &mut self,
        f: QpelMcFunc,
        p: usize,
        dst_delta: isize,
        src: &[u8],
        src_off: usize,
        stride: isize,
    ) {
        let (buf, off) = self.plane(p);
        f(buf, (off as isize + dst_delta) as usize, src, src_off, stride);
    }

    /// `chroma_op(plane, off, src, src_off, stride, h, x, y)`.
    fn put_chroma(
        &mut self,
        f: H264ChromaMcFunc,
        p: usize,
        src: &[u8],
        src_off: usize,
        stride: isize,
        h: i32,
        x: i32,
        y: i32,
    ) {
        let (buf, off) = self.plane(p);
        f(buf, off, src, src_off, stride, h, x, y);
    }

    /// `weight_op(plane, off, stride, height, log2_denom, weight, offset)`.
    fn weight(
        &mut self,
        f: H264WeightFunc,
        p: usize,
        stride: isize,
        height: i32,
        log2_denom: i32,
        weight: i32,
        offset: i32,
    ) {
        let (buf, off) = self.plane(p);
        f(buf, off, stride, height, log2_denom, weight, offset);
    }

    /// `biweight_op(plane, off, src.plane, src_off, stride, ...)`.
    fn biweight(
        &mut self,
        f: H264BiweightFunc,
        src: &mut DstPlanes<'_>,
        p: usize,
        stride: isize,
        height: i32,
        log2_denom: i32,
        weightd: i32,
        weights: i32,
        offset: i32,
    ) {
        let (sb, so) = src.plane(p);
        let (db, doff) = self.plane(p);
        f(db, doff, &*sb, so, stride, height, log2_denom, weightd, weights, offset);
    }
}

// ---------------------------------------------------------------------------
// No-op DSP / threading stand-ins (cache hints and barriers have no output
// effect; the C defaults are `just_return` and a real thread barrier).
// ---------------------------------------------------------------------------

/// `just_return` (libavcodec/videodsp.c): the default `prefetch`.
pub fn noop_prefetch(_buf: &[u8], _off: isize, _stride: isize, _h: i32) {}

/// Default `emulated_edge_mc` - never called by the oracle (a real one is
/// injected); present so `H264McContext::default()` is usable.
pub fn noop_emulated_edge_mc(
    _dst: &mut [u8],
    _dst_off: usize,
    _src: &[u8],
    _src_off: isize,
    _dst_linesize: isize,
    _src_linesize: isize,
    _block_w: i32,
    _block_h: i32,
    _src_x: i32,
    _src_y: i32,
    _w: i32,
    _h: i32,
) {
}

/// Default `ff_thread_await_progress`.
pub fn noop_await_progress(_pic: &H264PictureRef, _row: i32, _field: i32) {}

// ---------------------------------------------------------------------------
// h264_mb.c static helpers
// ---------------------------------------------------------------------------

/// `get_lowest_part_list_y` (h264_mb.c).
#[allow(clippy::too_many_arguments)]
pub fn get_lowest_part_list_y(
    sl: &H264McSlice<'_>,
    n: usize,
    height: i32,
    y_offset: i32,
    list: usize,
) -> i32 {
    let raw_my = i32::from(sl.mv_cache[list][SCAN8[n] as usize][1]);
    let filter_height_down = if raw_my & 3 != 0 { 3 } else { 0 };
    let full_my = (raw_my >> 2) + y_offset;
    let bottom = full_my + filter_height_down + height;
    // av_assert2(height >= 0)
    bottom.max(0)
}

/// `get_lowest_part_y` (h264_mb.c).
#[allow(clippy::too_many_arguments)]
pub fn get_lowest_part_y(
    h: &H264McContext,
    sl: &H264McSlice<'_>,
    refs: &mut [[i16; 48]; 2],
    n: usize,
    height: i32,
    y_offset: i32,
    list0: bool,
    list1: bool,
    nrefs: &mut [i32; 2],
) {
    let y_offset = y_offset + 16 * (sl.mb_y >> i32::from(sl.mb_field_decoding_flag));

    if list0 {
        let ref_n = sl.ref_cache[0][SCAN8[n] as usize];
        let ref_pic = &sl.ref_list[0][ref_n as usize];

        // Error resilience puts the current picture in the ref list.
        // Don't try to wait on these as it will cause a deadlock.
        // Fields can wait on each other, though.
        if ref_pic.parent.tf_progress != h.cur_pic_tf_progress
            || (ref_pic.reference & 3) != h.picture_structure
        {
            let my = get_lowest_part_list_y(sl, n, height, y_offset, 0);
            if refs[0][ref_n as usize] < 0 {
                nrefs[0] += 1;
            }
            refs[0][ref_n as usize] = i32::from(refs[0][ref_n as usize]).max(my) as i16;
        }
    }

    if list1 {
        let ref_n = sl.ref_cache[1][SCAN8[n] as usize];
        let ref_pic = &sl.ref_list[1][ref_n as usize];

        if ref_pic.parent.tf_progress != h.cur_pic_tf_progress
            || (ref_pic.reference & 3) != h.picture_structure
        {
            let my = get_lowest_part_list_y(sl, n, height, y_offset, 1);
            if refs[1][ref_n as usize] < 0 {
                nrefs[1] += 1;
            }
            refs[1][ref_n as usize] = i32::from(refs[1][ref_n as usize]).max(my) as i16;
        }
    }
}

/// `await_references` (h264_mb.c) - frame-thread reference progress barrier.
///
/// No effect on decoded pixels.  Only called when
/// `H264McContext::frame_threading` is set.
pub fn await_references(h: &H264McContext, sl: &H264McSlice<'_>) {
    // C: const int mb_xy = sl->mb_xy; const int mb_type = h->cur_pic.mb_type[mb_xy];
    // `H264McContext::cur_pic_mb_type` already holds that value.
    let mb_type = h.cur_pic_mb_type;
    let mut refs = [[-1i16; 48]; 2];
    let mut nrefs = [0i32; 2];

    if is_16x16(mb_type) {
        get_lowest_part_y(
            h,
            sl,
            &mut refs,
            0,
            16,
            0,
            is_dir(mb_type, 0, 0),
            is_dir(mb_type, 0, 1),
            &mut nrefs,
        );
    } else if is_16x8(mb_type) {
        get_lowest_part_y(
            h,
            sl,
            &mut refs,
            0,
            8,
            0,
            is_dir(mb_type, 0, 0),
            is_dir(mb_type, 0, 1),
            &mut nrefs,
        );
        get_lowest_part_y(
            h,
            sl,
            &mut refs,
            8,
            8,
            8,
            is_dir(mb_type, 1, 0),
            is_dir(mb_type, 1, 1),
            &mut nrefs,
        );
    } else if is_8x16(mb_type) {
        get_lowest_part_y(
            h,
            sl,
            &mut refs,
            0,
            16,
            0,
            is_dir(mb_type, 0, 0),
            is_dir(mb_type, 0, 1),
            &mut nrefs,
        );
        get_lowest_part_y(
            h,
            sl,
            &mut refs,
            4,
            16,
            0,
            is_dir(mb_type, 1, 0),
            is_dir(mb_type, 1, 1),
            &mut nrefs,
        );
    } else {
        // av_assert2(IS_8X8(mb_type))
        for i in 0..4i32 {
            let sub_mb_type = sl.sub_mb_type[i as usize];
            let n = 4 * i;
            let y_offset = (i & 2) << 2;

            if is_sub_8x8(sub_mb_type) {
                get_lowest_part_y(
                    h,
                    sl,
                    &mut refs,
                    n as usize,
                    8,
                    y_offset,
                    is_dir(sub_mb_type, 0, 0),
                    is_dir(sub_mb_type, 0, 1),
                    &mut nrefs,
                );
            } else if is_sub_8x4(sub_mb_type) {
                get_lowest_part_y(
                    h,
                    sl,
                    &mut refs,
                    n as usize,
                    4,
                    y_offset,
                    is_dir(sub_mb_type, 0, 0),
                    is_dir(sub_mb_type, 0, 1),
                    &mut nrefs,
                );
                get_lowest_part_y(
                    h,
                    sl,
                    &mut refs,
                    (n + 2) as usize,
                    4,
                    y_offset + 4,
                    is_dir(sub_mb_type, 0, 0),
                    is_dir(sub_mb_type, 0, 1),
                    &mut nrefs,
                );
            } else if is_sub_4x8(sub_mb_type) {
                get_lowest_part_y(
                    h,
                    sl,
                    &mut refs,
                    n as usize,
                    8,
                    y_offset,
                    is_dir(sub_mb_type, 0, 0),
                    is_dir(sub_mb_type, 0, 1),
                    &mut nrefs,
                );
                get_lowest_part_y(
                    h,
                    sl,
                    &mut refs,
                    (n + 1) as usize,
                    8,
                    y_offset,
                    is_dir(sub_mb_type, 0, 0),
                    is_dir(sub_mb_type, 0, 1),
                    &mut nrefs,
                );
            } else {
                // av_assert2(IS_SUB_4X4(sub_mb_type))
                for j in 0..4i32 {
                    let sub_y_offset = y_offset + 2 * (j & 2);
                    get_lowest_part_y(
                        h,
                        sl,
                        &mut refs,
                        (n + j) as usize,
                        4,
                        sub_y_offset,
                        is_dir(sub_mb_type, 0, 0),
                        is_dir(sub_mb_type, 0, 1),
                        &mut nrefs,
                    );
                }
            }
        }
    }

    for list in (0..sl.list_count.max(0) as usize).rev() {
        let mut ref_idx = 0usize;
        while ref_idx < 48 && nrefs[list] != 0 {
            let row = refs[list][ref_idx];
            if row >= 0 {
                let ref_pic = &sl.ref_list[list][ref_idx];
                let ref_field = ref_pic.reference - 1;
                let ref_field_picture = ref_pic.parent.field_picture;
                let pic_height = (16 * h.mb_height) >> i32::from(ref_field_picture);

                let mut row = i32::from(row);
                row <<= i32::from(sl.mb_mbaff);
                nrefs[list] -= 1;

                if h.picture_structure != PICT_FRAME && ref_field_picture {
                    // frame referencing two fields
                    // av_assert2((ref_pic->parent->reference & 3) == 3)
                    (h.await_progress)(
                        &ref_pic.parent,
                        ((row >> 1) - i32::from(row & 1 != 0)).min(pic_height - 1),
                        1,
                    );
                    (h.await_progress)(
                        &ref_pic.parent,
                        (row >> 1).min(pic_height - 1),
                        0,
                    );
                } else if h.picture_structure != PICT_FRAME && !ref_field_picture {
                    // field referencing one field of a frame
                    (h.await_progress)(
                        &ref_pic.parent,
                        (row * 2 + ref_field).min(pic_height - 1),
                        0,
                    );
                } else if h.picture_structure != PICT_FRAME {
                    (h.await_progress)(
                        &ref_pic.parent,
                        row.min(pic_height - 1),
                        ref_field,
                    );
                } else {
                    (h.await_progress)(
                        &ref_pic.parent,
                        row.min(pic_height - 1),
                        0,
                    );
                }
            }
            ref_idx += 1;
        }
    }
}

/// `mc_dir_part` (h264_mb.c) - predict one partition from one reference.
#[allow(clippy::too_many_arguments)]
pub fn mc_dir_part(
    h: &H264McContext,
    sl: &H264McSlice<'_>,
    emu: &mut [u8],
    pic: &H264Ref<'_>,
    n: usize,
    square: bool,
    height: i32,
    delta: isize,
    list: usize,
    dst: &mut DstPlanes<'_>,
    src_x_offset: i32,
    src_y_offset: i32,
    qpix_op: &[QpelMcFunc; 16],
    chroma_op: H264ChromaMcFunc,
    pixel_shift: u32,
    chroma_idc: u32,
) {
    let mb_field = sl.mb_field_decoding_flag;

    let mx = i32::from(sl.mv_cache[list][SCAN8[n] as usize][0]) + src_x_offset * 8;
    let mut my = i32::from(sl.mv_cache[list][SCAN8[n] as usize][1]) + src_y_offset * 8;
    let luma_xy = ((mx & 3) + ((my & 3) << 2)) as usize;
    let offset: isize = (mx >> 2) as isize * (1isize << pixel_shift)
        + (my >> 2) as isize * sl.mb_linesize;
    let mut src_y_off = offset;
    let mut extra_width = 0i32;
    let mut extra_height = 0i32;
    let mut emu_flag = false;

    let full_mx = mx >> 2;
    let full_my = my >> 2;
    let pic_width = 16 * h.mb_width;
    let pic_height = (16 * h.mb_height) >> i32::from(mb_field);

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
        (h.emulated_edge_mc)(
            emu,
            0,
            pic.data[0],
            offset - (2isize << pixel_shift) - 2 * sl.mb_linesize,
            sl.mb_linesize,
            sl.mb_linesize,
            16 + 5,
            16 + 5 /*FIXME*/,
            full_mx - 2,
            full_my - 2,
            pic_width,
            pic_height,
        );
        src_y_off = (2isize << pixel_shift) + 2 * sl.mb_linesize;
        emu_flag = true;
    }

    // After edge emulation the C code reassigns `src_y` into the emu buffer.
    let (luma_src, luma_src_off): (&[u8], usize) = if emu_flag {
        (&*emu, src_y_off as usize)
    } else {
        (pic.data[0], src_y_off as usize)
    };
    dst.put_qpel(
        qpix_op[luma_xy],
        0,
        luma_src,
        luma_src_off,
        sl.mb_linesize,
    );
    if !square {
        dst.put_qpel_at(
            qpix_op[luma_xy],
            0,
            delta,
            luma_src,
            (src_y_off + delta) as usize,
            sl.mb_linesize,
        );
    }

    if CONFIG_GRAY && h.flags & AV_CODEC_FLAG_GRAY != 0 {
        return;
    }

    if chroma_idc == 3 /* yuv444 */ {
        let mut src_cb_off = offset;
        if emu_flag {
            (h.emulated_edge_mc)(
                emu,
                0,
                pic.data[1],
                src_cb_off - (2isize << pixel_shift) - 2 * sl.mb_linesize,
                sl.mb_linesize,
                sl.mb_linesize,
                16 + 5,
                16 + 5 /*FIXME*/,
                full_mx - 2,
                full_my - 2,
                pic_width,
                pic_height,
            );
            src_cb_off = (2isize << pixel_shift) + 2 * sl.mb_linesize;
        }
        let (cb_src, cb_src_off): (&[u8], usize) = if emu_flag {
            (&*emu, src_cb_off as usize)
        } else {
            (pic.data[1], src_cb_off as usize)
        };
        dst.put_qpel(qpix_op[luma_xy], 1, cb_src, cb_src_off, sl.mb_linesize);
        if !square {
            dst.put_qpel_at(
                qpix_op[luma_xy],
                1,
                delta,
                cb_src,
                (src_cb_off + delta) as usize,
                sl.mb_linesize,
            );
        }

        let mut src_cr_off = offset;
        if emu_flag {
            (h.emulated_edge_mc)(
                emu,
                0,
                pic.data[2],
                src_cr_off - (2isize << pixel_shift) - 2 * sl.mb_linesize,
                sl.mb_linesize,
                sl.mb_linesize,
                16 + 5,
                16 + 5 /*FIXME*/,
                full_mx - 2,
                full_my - 2,
                pic_width,
                pic_height,
            );
            src_cr_off = (2isize << pixel_shift) + 2 * sl.mb_linesize;
        }
        let (cr_src, cr_src_off): (&[u8], usize) = if emu_flag {
            (&*emu, src_cr_off as usize)
        } else {
            (pic.data[2], src_cr_off as usize)
        };
        dst.put_qpel(qpix_op[luma_xy], 2, cr_src, cr_src_off, sl.mb_linesize);
        if !square {
            dst.put_qpel_at(
                qpix_op[luma_xy],
                2,
                delta,
                cr_src,
                (src_cr_off + delta) as usize,
                sl.mb_linesize,
            );
        }
        return;
    }

    let ysh = 3 - i32::from(chroma_idc == 2 /* yuv422 */);
    if chroma_idc == 1 /* yuv420 */ && mb_field {
        // chroma offset when predicting from a field of opposite parity
        my += 2 * ((sl.mb_y & 1) - (pic.reference - 1));
        emu_flag |= (my >> 3) < 0 || (my >> 3) + 8 >= (pic_height >> 1);
    }

    let src_cb_off: isize = (mx >> 3) as isize * (1isize << pixel_shift)
        + (my >> ysh) as isize * sl.mb_uvlinesize;
    let src_cr_off = src_cb_off;

    if emu_flag {
        (h.emulated_edge_mc)(
            emu,
            0,
            pic.data[1],
            src_cb_off,
            sl.mb_uvlinesize,
            sl.mb_uvlinesize,
            9,
            8 * chroma_idc as i32 + 1,
            mx >> 3,
            my >> ysh,
            pic_width >> 1,
            pic_height >> i32::from(chroma_idc == 1 /* yuv420 */),
        );
    }
    if emu_flag {
        dst.put_chroma(
            chroma_op,
            1,
            &*emu,
            0,
            sl.mb_uvlinesize,
            height >> i32::from(chroma_idc == 1 /* yuv420 */),
            mx & 7,
            (((my as u32) << u32::from(chroma_idc == 2 /* yuv422 */)) & 7) as i32,
        );
    } else {
        dst.put_chroma(
            chroma_op,
            1,
            pic.data[1],
            src_cb_off as usize,
            sl.mb_uvlinesize,
            height >> i32::from(chroma_idc == 1 /* yuv420 */),
            mx & 7,
            (((my as u32) << u32::from(chroma_idc == 2 /* yuv422 */)) & 7) as i32,
        );
    }

    if emu_flag {
        (h.emulated_edge_mc)(
            emu,
            0,
            pic.data[2],
            src_cr_off,
            sl.mb_uvlinesize,
            sl.mb_uvlinesize,
            9,
            8 * chroma_idc as i32 + 1,
            mx >> 3,
            my >> ysh,
            pic_width >> 1,
            pic_height >> i32::from(chroma_idc == 1 /* yuv420 */),
        );
    }
    if emu_flag {
        dst.put_chroma(
            chroma_op,
            2,
            &*emu,
            0,
            sl.mb_uvlinesize,
            height >> i32::from(chroma_idc == 1 /* yuv420 */),
            mx & 7,
            (((my as u32) << u32::from(chroma_idc == 2 /* yuv422 */)) & 7) as i32,
        );
    } else {
        dst.put_chroma(
            chroma_op,
            2,
            pic.data[2],
            src_cr_off as usize,
            sl.mb_uvlinesize,
            height >> i32::from(chroma_idc == 1 /* yuv420 */),
            mx & 7,
            (((my as u32) << u32::from(chroma_idc == 2 /* yuv422 */)) & 7) as i32,
        );
    }
}

/// `mc_part_std` (h264_mb.c) - unweighted partition prediction.
#[allow(clippy::too_many_arguments)]
pub fn mc_part_std(
    h: &H264McContext,
    sl: &H264McSlice<'_>,
    emu: &mut [u8],
    n: usize,
    square: bool,
    height: i32,
    delta: isize,
    dst: &mut DstPlanes<'_>,
    x_offset: i32,
    y_offset: i32,
    qpix_put: &[QpelMcFunc; 16],
    chroma_put: H264ChromaMcFunc,
    qpix_avg: &[QpelMcFunc; 16],
    chroma_avg: H264ChromaMcFunc,
    list0: bool,
    list1: bool,
    pixel_shift: u32,
    chroma_idc: u32,
) {
    let mut qpix_op = qpix_put;
    let mut chroma_op = chroma_put;

    let x_off = x_offset as isize;
    let y_off = y_offset as isize;
    let ps = pixel_shift;
    let dy = ((2 * x_off) << ps) + 2 * y_off * sl.mb_linesize;
    dst.add_off(0, dy);
    if chroma_idc == 3 /* yuv444 */ {
        dst.add_off(1, dy);
        dst.add_off(2, dy);
    } else if chroma_idc == 2 /* yuv422 */ {
        let dc = (x_off << ps) + 2 * y_off * sl.mb_uvlinesize;
        dst.add_off(1, dc);
        dst.add_off(2, dc);
    } else {
        /* yuv420 */
        let dc = (x_off << ps) + y_off * sl.mb_uvlinesize;
        dst.add_off(1, dc);
        dst.add_off(2, dc);
    }
    let x_offset = x_offset + 8 * sl.mb_x;
    let y_offset = y_offset + 8 * (sl.mb_y >> i32::from(sl.mb_field_decoding_flag));

    if list0 {
        let ref_n = sl.ref_cache[0][SCAN8[n] as usize];
        let ref_pic = &sl.ref_list[0][ref_n as usize];
        mc_dir_part(
            h, sl, emu, ref_pic, n, square, height, delta, 0, dst, x_offset, y_offset,
            qpix_op, chroma_op, pixel_shift, chroma_idc,
        );

        qpix_op = qpix_avg;
        chroma_op = chroma_avg;
    }

    if list1 {
        let ref_n = sl.ref_cache[1][SCAN8[n] as usize];
        let ref_pic = &sl.ref_list[1][ref_n as usize];
        mc_dir_part(
            h, sl, emu, ref_pic, n, square, height, delta, 1, dst, x_offset, y_offset,
            qpix_op, chroma_op, pixel_shift, chroma_idc,
        );
    }
}

/// `mc_part_weighted` (h264_mb.c) - weighted partition prediction.
#[allow(clippy::too_many_arguments)]
pub fn mc_part_weighted(
    h: &H264McContext,
    sl: &H264McSlice<'_>,
    emu: &mut [u8],
    scratch: &mut [u8],
    n: usize,
    square: bool,
    height: i32,
    delta: isize,
    dst: &mut DstPlanes<'_>,
    x_offset: i32,
    y_offset: i32,
    qpix_put: &[QpelMcFunc; 16],
    chroma_put: H264ChromaMcFunc,
    luma_weight_op: H264WeightFunc,
    chroma_weight_op: H264WeightFunc,
    luma_weight_avg: H264BiweightFunc,
    chroma_weight_avg: H264BiweightFunc,
    list0: bool,
    list1: bool,
    pixel_shift: u32,
    chroma_idc: u32,
) {
    let chroma_height;

    let x_off = x_offset as isize;
    let y_off = y_offset as isize;
    let ps = pixel_shift;
    let dy = ((2 * x_off) << ps) + 2 * y_off * sl.mb_linesize;
    dst.add_off(0, dy);
    // The C parameters are assigned the luma functions in the 4:4:4 branch;
    // shadow them with mutable copies (the 4:2:0/4:2:2 branches keep the
    // caller-supplied chroma functions).
    let mut chroma_weight_avg = chroma_weight_avg;
    let mut chroma_weight_op = chroma_weight_op;
    if chroma_idc == 3 /* yuv444 */ {
        chroma_height = height;
        chroma_weight_avg = luma_weight_avg;
        chroma_weight_op = luma_weight_op;
        dst.add_off(1, dy);
        dst.add_off(2, dy);
    } else if chroma_idc == 2 /* yuv422 */ {
        chroma_height = height;
        let dc = (x_off << ps) + 2 * y_off * sl.mb_uvlinesize;
        dst.add_off(1, dc);
        dst.add_off(2, dc);
    } else {
        /* yuv420 */
        chroma_height = height >> 1;
        let dc = (x_off << ps) + y_off * sl.mb_uvlinesize;
        dst.add_off(1, dc);
        dst.add_off(2, dc);
    }
    let x_offset = x_offset + 8 * sl.mb_x;
    let y_offset = y_offset + 8 * (sl.mb_y >> i32::from(sl.mb_field_decoding_flag));

    if list0 && list1 {
        /* don't optimize for luma-only case, since B-frames usually
         * use implicit weights => chroma too. */
        let mut scratch_dst =
            DstPlanes::from_scratch(scratch, sl.mb_uvlinesize, pixel_shift, chroma_idc);
        let refn0 = sl.ref_cache[0][SCAN8[n] as usize];
        let refn1 = sl.ref_cache[1][SCAN8[n] as usize];

        mc_dir_part(
            h, sl, emu, &sl.ref_list[0][refn0 as usize], n, square, height, delta, 0,
            dst, x_offset, y_offset, qpix_put, chroma_put, pixel_shift, chroma_idc,
        );
        mc_dir_part(
            h, sl, emu, &sl.ref_list[1][refn1 as usize], n, square, height, delta, 1,
            &mut scratch_dst, x_offset, y_offset, qpix_put, chroma_put, pixel_shift, chroma_idc,
        );

        if sl.pwt.use_weight == 2 {
            let weight0 = sl.pwt.implicit_weight[refn0 as usize][refn1 as usize]
                [(sl.mb_y & 1) as usize];
            let weight1 = 64 - weight0;
            dst.biweight(
                luma_weight_avg,
                &mut scratch_dst,
                0,
                sl.mb_linesize,
                height,
                5,
                weight0,
                weight1,
                0,
            );
            if !CONFIG_GRAY || h.flags & AV_CODEC_FLAG_GRAY == 0 {
                dst.biweight(
                    chroma_weight_avg,
                    &mut scratch_dst,
                    1,
                    sl.mb_uvlinesize,
                    chroma_height,
                    5,
                    weight0,
                    weight1,
                    0,
                );
                dst.biweight(
                    chroma_weight_avg,
                    &mut scratch_dst,
                    2,
                    sl.mb_uvlinesize,
                    chroma_height,
                    5,
                    weight0,
                    weight1,
                    0,
                );
            }
        } else {
            dst.biweight(
                luma_weight_avg,
                &mut scratch_dst,
                0,
                sl.mb_linesize,
                height,
                sl.pwt.luma_log2_weight_denom,
                sl.pwt.luma_weight[refn0 as usize][0][0],
                sl.pwt.luma_weight[refn1 as usize][1][0],
                sl.pwt.luma_weight[refn0 as usize][0][1] + sl.pwt.luma_weight[refn1 as usize][1][1],
            );
            if !CONFIG_GRAY || h.flags & AV_CODEC_FLAG_GRAY == 0 {
                dst.biweight(
                    chroma_weight_avg,
                    &mut scratch_dst,
                    1,
                    sl.mb_uvlinesize,
                    chroma_height,
                    sl.pwt.chroma_log2_weight_denom,
                    sl.pwt.chroma_weight[refn0 as usize][0][0][0],
                    sl.pwt.chroma_weight[refn1 as usize][1][0][0],
                    sl.pwt.chroma_weight[refn0 as usize][0][0][1]
                        + sl.pwt.chroma_weight[refn1 as usize][1][0][1],
                );
                dst.biweight(
                    chroma_weight_avg,
                    &mut scratch_dst,
                    2,
                    sl.mb_uvlinesize,
                    chroma_height,
                    sl.pwt.chroma_log2_weight_denom,
                    sl.pwt.chroma_weight[refn0 as usize][0][1][0],
                    sl.pwt.chroma_weight[refn1 as usize][1][1][0],
                    sl.pwt.chroma_weight[refn0 as usize][0][1][1]
                        + sl.pwt.chroma_weight[refn1 as usize][1][1][1],
                );
            }
        }
    } else {
        let list = usize::from(list1);
        let refn = sl.ref_cache[list][SCAN8[n] as usize];
        let ref_pic = &sl.ref_list[list][refn as usize];
        mc_dir_part(
            h, sl, emu, ref_pic, n, square, height, delta, list, dst, x_offset, y_offset,
            qpix_put, chroma_put, pixel_shift, chroma_idc,
        );

        dst.weight(
            luma_weight_op,
            0,
            sl.mb_linesize,
            height,
            sl.pwt.luma_log2_weight_denom,
            sl.pwt.luma_weight[refn as usize][list][0],
            sl.pwt.luma_weight[refn as usize][list][1],
        );
        if (!CONFIG_GRAY || h.flags & AV_CODEC_FLAG_GRAY == 0) && sl.pwt.use_weight_chroma != 0 {
            dst.weight(
                chroma_weight_op,
                1,
                sl.mb_uvlinesize,
                chroma_height,
                sl.pwt.chroma_log2_weight_denom,
                sl.pwt.chroma_weight[refn as usize][list][0][0],
                sl.pwt.chroma_weight[refn as usize][list][0][1],
            );
            dst.weight(
                chroma_weight_op,
                2,
                sl.mb_uvlinesize,
                chroma_height,
                sl.pwt.chroma_log2_weight_denom,
                sl.pwt.chroma_weight[refn as usize][list][1][0],
                sl.pwt.chroma_weight[refn as usize][list][1][1],
            );
        }
    }
}

/// `prefetch_motion` (h264_mb.c) - cache prefetch hint, no output effect.
pub fn prefetch_motion(
    h: &H264McContext,
    sl: &H264McSlice<'_>,
    list: usize,
    pixel_shift: u32,
    chroma_idc: u32,
) {
    /* fetch pixels for estimated mv 4 macroblocks ahead
     * optimized for 64byte cache lines */
    let refn = sl.ref_cache[list][SCAN8[0] as usize];
    if refn >= 0 {
        let mx = (i32::from(sl.mv_cache[list][SCAN8[0] as usize][0]) >> 2) + 16 * sl.mb_x + 8;
        let my = (i32::from(sl.mv_cache[list][SCAN8[0] as usize][1]) >> 2) + 16 * sl.mb_y;
        let src = sl.ref_list[list][refn as usize].data;
        let mut off: isize = (mx as isize) * (1isize << pixel_shift)
            + (my + (sl.mb_x & 3) * 4) as isize * sl.mb_linesize
            + (64isize << pixel_shift);
        (h.prefetch)(src[0], off, sl.linesize, 4);
        if chroma_idc == 3 /* yuv444 */ {
            (h.prefetch)(src[1], off, sl.linesize, 4);
            (h.prefetch)(src[2], off, sl.linesize, 4);
        } else {
            off = ((mx >> 1) + 64) as isize * (1isize << pixel_shift)
                + ((my >> 1) + (sl.mb_x & 7)) as isize * sl.uvlinesize;
            // C: h->vdsp.prefetch(src[1] + off, src[2] - src[1], 2);
            // `src[2] - src[1]` is a C pointer difference that safe Rust
            // cannot form; `sl.uvlinesize` is a documented stand-in.  The
            // call is a cache hint with no output effect.
            (h.prefetch)(src[1], off, sl.uvlinesize, 2);
        }
    }
}

/// `mc_part` (h264_mc_template.c) - one partition, weighted or not.
#[allow(clippy::too_many_arguments)]
pub fn mc_part(
    h: &H264McContext,
    sl: &H264McSlice<'_>,
    emu: &mut [u8],
    scratch: &mut [u8],
    n: usize,
    square: bool,
    height: i32,
    delta: isize,
    dst: &mut DstPlanes<'_>,
    x_offset: i32,
    y_offset: i32,
    qpix_put: &[QpelMcFunc; 16],
    chroma_put: H264ChromaMcFunc,
    qpix_avg: &[QpelMcFunc; 16],
    chroma_avg: H264ChromaMcFunc,
    weight_op: &[H264WeightFunc],
    weight_avg: &[H264BiweightFunc],
    list0: bool,
    list1: bool,
    pixel_shift: u32,
    chroma_idc: u32,
) {
    let refn0 = sl.ref_cache[0][SCAN8[n] as usize];
    let refn1 = sl.ref_cache[1][SCAN8[n] as usize];
    let weighted = sl.pwt.use_weight == 1
        || (sl.pwt.use_weight == 2
            && list0
            && list1
            && sl.pwt.implicit_weight[refn0 as usize][refn1 as usize][(sl.mb_y & 1) as usize]
                != 32);
    // C passes `dest_y` / `dest_cb` / `dest_cr` *by value*: mc_part_std /
    // mc_part_weighted advance their local copies, so every mc_part call
    // starts from the caller's base offset.  The Rust port mutates the
    // shared DstPlanes offsets, so save and restore them here.
    let save = [dst.off(0), dst.off(1), dst.off(2)];
    if weighted {
        mc_part_weighted(
            h, sl, emu, scratch, n, square, height, delta, dst, x_offset, y_offset,
            qpix_put, chroma_put, weight_op[0], weight_op[1], weight_avg[0], weight_avg[1],
            list0, list1, pixel_shift, chroma_idc,
        );
    } else {
        mc_part_std(
            h, sl, emu, n, square, height, delta, dst, x_offset, y_offset, qpix_put,
            chroma_put, qpix_avg, chroma_avg, list0, list1, pixel_shift, chroma_idc,
        );
    }
    dst.set_off(0, save[0]);
    dst.set_off(1, save[1]);
    dst.set_off(2, save[2]);
}

/// `hl_motion` (h264_mc_template.c) - whole-macroblock motion compensation.
///
/// This is the single runtime instantiation of the C template; `chroma_idc`
/// is 1/2/3 and `pixel_shift` is 0/1.  See the module docs for the mapping.
///
/// # Panics
///
/// Panics if `h.cur_pic_mb_type` is not an inter macroblock type (the C code
/// only asserts this), if a reference index is out of `0..48`, or if a
/// kernel reads/writes out of its plane.
#[allow(clippy::too_many_arguments)]
pub fn hl_motion(
    h: &H264McContext,
    sl: &mut H264McSlice<'_>,
    dst: &mut DstPlanes<'_>,
    qpix_put: &[[QpelMcFunc; 16]; 3],
    chroma_put: &[H264ChromaMcFunc; 4],
    qpix_avg: &[[QpelMcFunc; 16]; 3],
    chroma_avg: &[H264ChromaMcFunc; 4],
    weight_op: &[H264WeightFunc; 4],
    weight_avg: &[H264BiweightFunc; 4],
    pixel_shift: u32,
    chroma_idc: u32,
) {
    let mb_type = h.cur_pic_mb_type;
    // av_assert2(IS_INTER(mb_type));

    // Take the scratch buffers out of the slice context so the helpers can
    // hold `&H264McSlice` (immutable) and `&mut [u8]` (the buffers) at the
    // same time.  Restored at the end.
    let mut emu = std::mem::take(&mut sl.edge_emu_buffer);
    let mut scratch = std::mem::take(&mut sl.bipred_scratchpad);

    if h.frame_threading {
        await_references(h, sl);
    }
    if uses_list(mb_type, 0) {
        prefetch_motion(h, sl, 0, pixel_shift, chroma_idc);
    }

    if is_16x16(mb_type) {
        mc_part(
            h, sl, &mut emu, &mut scratch, 0, true, 16, 0, dst, 0, 0,
            &qpix_put[0], chroma_put[0], &qpix_avg[0], chroma_avg[0],
            weight_op, weight_avg, is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1),
            pixel_shift, chroma_idc,
        );
    } else if is_16x8(mb_type) {
        mc_part(
            h, sl, &mut emu, &mut scratch, 0, false, 8, 8 << pixel_shift, dst, 0, 0,
            &qpix_put[1], chroma_put[0], &qpix_avg[1], chroma_avg[0],
            weight_op, weight_avg, is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1),
            pixel_shift, chroma_idc,
        );
        mc_part(
            h, sl, &mut emu, &mut scratch, 8, false, 8, 8 << pixel_shift, dst, 0, 4,
            &qpix_put[1], chroma_put[0], &qpix_avg[1], chroma_avg[0],
            weight_op, weight_avg, is_dir(mb_type, 1, 0), is_dir(mb_type, 1, 1),
            pixel_shift, chroma_idc,
        );
    } else if is_8x16(mb_type) {
        let delta = 8 * sl.mb_linesize;
        mc_part(
            h, sl, &mut emu, &mut scratch, 0, false, 16, delta, dst, 0, 0,
            &qpix_put[1], chroma_put[1], &qpix_avg[1], chroma_avg[1],
            &weight_op[1..], &weight_avg[1..], is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1),
            pixel_shift, chroma_idc,
        );
        mc_part(
            h, sl, &mut emu, &mut scratch, 4, false, 16, delta, dst, 4, 0,
            &qpix_put[1], chroma_put[1], &qpix_avg[1], chroma_avg[1],
            &weight_op[1..], &weight_avg[1..], is_dir(mb_type, 1, 0), is_dir(mb_type, 1, 1),
            pixel_shift, chroma_idc,
        );
    } else {
        // av_assert2(IS_8X8(mb_type));
        for i in 0..4i32 {
            let sub_mb_type = sl.sub_mb_type[i as usize];
            let n = 4 * i;
            let x_offset = (i & 1) << 2;
            let y_offset = (i & 2) << 1;

            if is_sub_8x8(sub_mb_type) {
                mc_part(
                    h, sl, &mut emu, &mut scratch, n as usize, true, 8, 0, dst,
                    x_offset, y_offset,
                    &qpix_put[1], chroma_put[1], &qpix_avg[1], chroma_avg[1],
                    &weight_op[1..], &weight_avg[1..],
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1),
                    pixel_shift, chroma_idc,
                );
            } else if is_sub_8x4(sub_mb_type) {
                mc_part(
                    h, sl, &mut emu, &mut scratch, n as usize, false, 4, 4 << pixel_shift, dst,
                    x_offset, y_offset,
                    &qpix_put[2], chroma_put[1], &qpix_avg[2], chroma_avg[1],
                    &weight_op[1..], &weight_avg[1..],
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1),
                    pixel_shift, chroma_idc,
                );
                mc_part(
                    h, sl, &mut emu, &mut scratch, (n + 2) as usize, false, 4, 4 << pixel_shift, dst,
                    x_offset, y_offset + 2,
                    &qpix_put[2], chroma_put[1], &qpix_avg[2], chroma_avg[1],
                    &weight_op[1..], &weight_avg[1..],
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1),
                    pixel_shift, chroma_idc,
                );
            } else if is_sub_4x8(sub_mb_type) {
                let delta = 4 * sl.mb_linesize;
                mc_part(
                    h, sl, &mut emu, &mut scratch, n as usize, false, 8, delta, dst,
                    x_offset, y_offset,
                    &qpix_put[2], chroma_put[2], &qpix_avg[2], chroma_avg[2],
                    &weight_op[2..], &weight_avg[2..],
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1),
                    pixel_shift, chroma_idc,
                );
                mc_part(
                    h, sl, &mut emu, &mut scratch, (n + 1) as usize, false, 8, delta, dst,
                    x_offset + 2, y_offset,
                    &qpix_put[2], chroma_put[2], &qpix_avg[2], chroma_avg[2],
                    &weight_op[2..], &weight_avg[2..],
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1),
                    pixel_shift, chroma_idc,
                );
            } else {
                // av_assert2(IS_SUB_4X4(sub_mb_type));
                for j in 0..4i32 {
                    let sub_x_offset = x_offset + 2 * (j & 1);
                    let sub_y_offset = y_offset + (j & 2);
                    mc_part(
                        h, sl, &mut emu, &mut scratch, (n + j) as usize, true, 4, 0, dst,
                        sub_x_offset, sub_y_offset,
                        &qpix_put[2], chroma_put[2], &qpix_avg[2], chroma_avg[2],
                        &weight_op[2..], &weight_avg[2..],
                        is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1),
                        pixel_shift, chroma_idc,
                    );
                }
            }
        }
    }

    if uses_list(mb_type, 1) {
        prefetch_motion(h, sl, 1, pixel_shift, chroma_idc);
    }

    sl.edge_emu_buffer = emu;
    sl.bipred_scratchpad = scratch;
}

/// `hl_motion_420` - `CHROMA_IDC == 1`, `PIXEL_SHIFT == 0`.
#[allow(clippy::too_many_arguments)]
pub fn hl_motion_420(
    h: &H264McContext,
    sl: &mut H264McSlice<'_>,
    dst: &mut DstPlanes<'_>,
    qpix_put: &[[QpelMcFunc; 16]; 3],
    chroma_put: &[H264ChromaMcFunc; 4],
    qpix_avg: &[[QpelMcFunc; 16]; 3],
    chroma_avg: &[H264ChromaMcFunc; 4],
    weight_op: &[H264WeightFunc; 4],
    weight_avg: &[H264BiweightFunc; 4],
) {
    hl_motion(
        h, sl, dst, qpix_put, chroma_put, qpix_avg, chroma_avg, weight_op, weight_avg,
        0, 1,
    );
}

/// `hl_motion_422` - `CHROMA_IDC == 2`, `PIXEL_SHIFT == 0`.
#[allow(clippy::too_many_arguments)]
pub fn hl_motion_422(
    h: &H264McContext,
    sl: &mut H264McSlice<'_>,
    dst: &mut DstPlanes<'_>,
    qpix_put: &[[QpelMcFunc; 16]; 3],
    chroma_put: &[H264ChromaMcFunc; 4],
    qpix_avg: &[[QpelMcFunc; 16]; 3],
    chroma_avg: &[H264ChromaMcFunc; 4],
    weight_op: &[H264WeightFunc; 4],
    weight_avg: &[H264BiweightFunc; 4],
) {
    hl_motion(
        h, sl, dst, qpix_put, chroma_put, qpix_avg, chroma_avg, weight_op, weight_avg,
        0, 2,
    );
}

/// `hl_motion_444` - `CHROMA_IDC == 3`, `PIXEL_SHIFT == 0`.
#[allow(clippy::too_many_arguments)]
pub fn hl_motion_444(
    h: &H264McContext,
    sl: &mut H264McSlice<'_>,
    dst: &mut DstPlanes<'_>,
    qpix_put: &[[QpelMcFunc; 16]; 3],
    chroma_put: &[H264ChromaMcFunc; 4],
    qpix_avg: &[[QpelMcFunc; 16]; 3],
    chroma_avg: &[H264ChromaMcFunc; 4],
    weight_op: &[H264WeightFunc; 4],
    weight_avg: &[H264BiweightFunc; 4],
) {
    hl_motion(
        h, sl, dst, qpix_put, chroma_put, qpix_avg, chroma_avg, weight_op, weight_avg,
        0, 3,
    );
}
