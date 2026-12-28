//! H.264 / AVC / MPEG-4 part10 macroblock reconstruction - literal port of
//! `libavcodec/h264_mb_template.c` (FFmpeg release/9.1), together with the
//! template it `#include`s (`h264_mc_template.c`, instantiated for
//! `CHROMA_IDC` 1/2/3) and the `static av_always_inline` helpers it calls
//! from its includer `h264_mb.c` (`mc_dir_part`, `mc_part_std`,
//! `mc_part_weighted`, `prefetch_motion`, `xchg_mb_border`, `dctcoef_get`,
//! `dctcoef_set`, `hl_decode_mb_predict_luma`, `hl_decode_mb_idct_luma`,
//! `get_lowest_part_list_y`, `get_lowest_part_y`, `await_references`) and the
//! public dispatcher `ff_h264_hl_decode_mb`.
//!
//! # Coverage
//!
//! * [`ff_h264_hl_decode_mb`] - the per-macroblock reconstruction dispatcher
//!   (simple 8-bit, simple high-bit-depth, complex, and the 4:4:4 variants).
//! * [`hl_decode_mb_simple_8`] / [`hl_decode_mb_simple_16`] /
//!   [`hl_decode_mb_complex`] - `FUNC(hl_decode_mb)` for the three template
//!   instantiations (`SIMPLE=1,BITS=8`, `SIMPLE=1,BITS=16`, `SIMPLE=0`).
//! * [`hl_decode_mb_444_simple_8`] / [`hl_decode_mb_444_complex`] -
//!   `FUNC(hl_decode_mb_444)` (`!SIMPLE || BITS == 8`).
//! * [`hl_motion_420`] / [`hl_motion_422`] / [`hl_motion_444`] -
//!   `MCFUNC(hl_motion)` from `h264_mc_template.c` (the inter prediction
//!   partition traversal, all 16x16/16x8/8x16/8x8 and sub-8x8 shapes).
//! * The `h264_mb.c` helpers above, ported verbatim.
//!
//! # Instantiation
//!
//! Upstream this file is a *template*: `h264_mb.c` does
//!
//! ```c
//! #define BITS 8   #define SIMPLE 1   #include "h264_mb_template.c"
//! #undef  BITS   #define BITS 16            #include "h264_mb_template.c"
//! #undef  SIMPLE #define SIMPLE 0           #include "h264_mb_template.c"
//! ```
//!
//! producing `hl_decode_mb_simple_8`, `hl_decode_mb_simple_16`,
//! `hl_decode_mb_complex` (and the `_444` pair).  `SIMPLE` selects
//! `PIXEL_SHIFT = BITS >> 4` (a compile-time 0/1) versus the runtime
//! `h->pixel_shift`, and gates the field/MBAFF, PCM, deblocking-border and
//! transform-bypass paths behind `!SIMPLE`.  Here the three instantiations are
//! ordinary functions taking `pixel_shift: usize` / `simple: bool`; the
//! `!SIMPLE && ...` guards become `!simple && ...` and are bit-identical.
//!
//! # Mapping onto the local model
//!
//! The crate builds with `#![forbid(unsafe_code)]`, so the C raw-pointer
//! arithmetic is expressed as *signed byte offsets* (`isize`, mirroring C
//! `ptrdiff_t`) relative to a plane's visible origin (`Plane::origin`, the
//! index of the C `data[0]`).  Every pixel/coefficient access is a checked
//! slice index; the orchestration guarantees the offsets stay in bounds
//! exactly where C relies on frame padding.  The DSP kernels (IDCT, intra
//! prediction, qpel/chroma motion compensation, weighted prediction, edge
//! emulation, prefetch) are *injected* `fn` pointers in [`H264Dsp`],
//! [`H264Chroma`], [`H264Pred`], [`H264Qpel`] and [`VideoDsp`], matching the
//! C function-pointer tables - this file is the orchestration, not the pixel
//! kernels (those live in `h264dsp.c`/`h264idct.c`/`h264pred.c`/
//! `h264qpel.c`/`h264chroma.c`/`videodsp.c` upstream).
//!
//! All integer math is two's-complement wrapping where C wraps (`wrapping_*`)
//! and saturating only where C saturates; the IDCT/dequant/QP arithmetic is
//! performed by the injected kernels, so this file only needs the exact
//! control flow, offsets and loop bounds.
//!
//! # Documented limits
//!
//! * `av_assert2` / `av_assert0` are no-ops in release builds (`ASSERT_LEVEL <
//!   2`); the ports keep the conditions as debug comments only.
//! * `HAVE_THREADS == 0` in the reference build: [`await_references`] and the
//!   `ff_thread_await_progress` calls are ported faithfully but never fire.
//! * `CONFIG_GRAY` is 1; the `AV_CODEC_FLAG_GRAY` paths are ported and
//!   selectable through [`Context::flags`].
//! * `CONFIG_SMALL` is 0 (it only forces the complex path in
//!   `ff_h264_hl_decode_mb`).
//! * C reads frame padding before `data[0]` (e.g. `src_y - linesize - 1` in
//!   [`xchg_mb_border`], the 6-tap qpel taps above a block).  The Rust model
//!   allocates [`Plane`] buffers with a border so those signed offsets land in
//!   the allocation; the *recorded* offsets are relative to the visible origin
//!   and are layout-independent.
//! * The `topright` argument of `pred4x4` is modelled as `Option<[u8; 4]>`
//!   (the four bytes the C pointer aliases).  For `pixel_shift == 1` the C
//!   pointer aliases 16-bit samples; the differential harness exercises the
//!   topright replication for 8-bit and the real-pointer case for both.
//!
//! # Traps
//!
//! * `hl_decode_mb_predict_luma` computes `topright` for `DIAG_DOWN_LEFT_PRED`
//!   and `VERT_LEFT_PRED` by *replicating* the sample at `ptr[3 - linesize]`
//!   (`* 0x01010101u`, or `* 0x0001000100010001ULL` in 16-bit) when
//!   `topright_samples_available` is clear; otherwise it is
//!   `ptr + (4 << pixel_shift) - linesize`.  The pointer is passed to
//!   `pred4x4[dir]` even though the value is only used by those two modes.
//! * `dctcoef_get`/`dctcoef_set` read/write 16-bit at `mb + index` for
//!   `pixel_shift == 0` but 32-bit at `((int32_t *)mb) + index` for
//!   `pixel_shift == 1` - the *same* `index` expression, two different
//!   element sizes.
//! * The luma `block_offset` used by the IDCT dispatch is `&h->block_offset[0]`
//!   (frame) or `&h->block_offset[48]` (field); chroma uses `+16`/`+32` and
//!   the field layout is `+48`/`+64`/`+80`.  `h264_slice.c` fills six groups
//!   of 16 entries (the `block_offset[0..23]` comment in `h264dec.h` is
//!   stale).
//! * `ff_h264_mb_sizes[4] = { 256, 384, 512, 768 }` (h264dec.c) - note this
//!   differs from the `MB_SIZES` constant in the crate's monolithic `h264.rs`
//!   (`[256, 512, 768, 768]`); the PCM bit-reader size only needs to be >= the
//!   real sample count so the decoder is unaffected, but this port uses the
//!   upstream values.
//! * `mc_part` chooses weighted over std prediction when
//!   `use_weight == 2 && list0 && list1 && implicit_weight[...] != 32` or
//!   `use_weight == 1`; the `!= 32` (not `> 32`) is the implicit-weight
//!   "no bias" sentinel.
//! * `xchg_mb_border`'s `XCHG` macro swaps 8 bytes (`pixel_shift == 0`) or
//!   16 bytes (`pixel_shift == 1`) between the saved top border and the frame;
//!   the `xchg` flag distinguishes the current MB's own border (swap) from the
//!   neighbours (copy).
//! * `hl_decode_mb` writes `h->list_counts[mb_xy] = sl->list_count` *before*
//!   the field/MBAFF ref-cache fixup, and the fixup uses
//!   `(16 + *ref) ^ (sl->mb_y & 1)`.
//! * The 4:4:4 path uses `linesize` for *all* three planes (`uvlinesize` is
//!   never used) and `plane_count` is 1 under `AV_CODEC_FLAG_GRAY`.

// Literal port of C pointer arithmetic and C identifier spelling, so the
// pedantic lints below are inherent here (same convention as g728_template.rs).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use std::rc::Rc;

// ===========================================================================
// Constants (mpegutils.h, h264_parse.h, h264pred.h, h264.h, h264dec.c)
// ===========================================================================

/// `MB_TYPE_*` flags (mpegutils.h + h264_parse.h).
pub const MB_TYPE_INTRA4X4: u32 = 1 << 0;
pub const MB_TYPE_INTRA16X16: u32 = 1 << 1;
pub const MB_TYPE_INTRA_PCM: u32 = 1 << 2;
pub const MB_TYPE_16X16: u32 = 1 << 3;
pub const MB_TYPE_16X8: u32 = 1 << 4;
pub const MB_TYPE_8X16: u32 = 1 << 5;
pub const MB_TYPE_8X8: u32 = 1 << 6;
pub const MB_TYPE_INTERLACED: u32 = 1 << 7;
pub const MB_TYPE_DIRECT2: u32 = 1 << 8;
pub const MB_TYPE_CODEC_SPECIFIC: u32 = 1 << 9;
pub const MB_TYPE_REF0: u32 = MB_TYPE_CODEC_SPECIFIC;
pub const MB_TYPE_CBP: u32 = 1 << 10;
pub const MB_TYPE_QUANT: u32 = 1 << 11;
pub const MB_TYPE_P0L0: u32 = 1 << 12;
pub const MB_TYPE_P1L0: u32 = 1 << 13;
pub const MB_TYPE_P0L1: u32 = 1 << 14;
pub const MB_TYPE_P1L1: u32 = 1 << 15;
pub const MB_TYPE_L0: u32 = MB_TYPE_P0L0 | MB_TYPE_P1L0;
pub const MB_TYPE_L1: u32 = MB_TYPE_P0L1 | MB_TYPE_P1L1;
pub const MB_TYPE_L0L1: u32 = MB_TYPE_L0 | MB_TYPE_L1;
pub const MB_TYPE_SKIP: u32 = 1 << 17;
pub const MB_TYPE_8X8DCT: u32 = 0x0100_0000;

/// `AV_CODEC_FLAG_GRAY` (avcodec.h).
pub const AV_CODEC_FLAG_GRAY: i32 = 1 << 13;

/// `PICT_*` (mpegutils.h).
pub const PICT_TOP_FIELD: i32 = 1;
pub const PICT_BOTTOM_FIELD: i32 = 2;
pub const PICT_FRAME: i32 = 3;

/// `QP_MAX_NUM` (h264.h): `51 + 6*6`.
pub const QP_MAX_NUM: usize = 51 + 6 * 6;

/// `ff_h264_mb_sizes[4]` (h264dec.c): luma samples per MB for
/// chroma_format_idc 0..3 (4:0:0, 4:2:0, 4:2:2, 4:4:4).
pub const MB_SIZES: [usize; 4] = [256, 384, 512, 768];

/// `scan8[16*3+3]` (h264_parse.h).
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

pub const LUMA_DC_BLOCK_INDEX: usize = 48;
pub const CHROMA_DC_BLOCK_INDEX: usize = 49;

/// Intra 4x4 / 16x16 prediction modes (h264pred.h).
pub const VERT_PRED: usize = 0;
pub const HOR_PRED: usize = 1;
pub const DC_PRED: usize = 2;
pub const DIAG_DOWN_LEFT_PRED: usize = 3;
pub const DIAG_DOWN_RIGHT_PRED: usize = 4;
pub const VERT_RIGHT_PRED: usize = 5;
pub const HOR_DOWN_PRED: usize = 6;
pub const VERT_LEFT_PRED: usize = 7;
pub const HOR_UP_PRED: usize = 8;

/// 8x8 prediction modes (h264pred.h).
pub const DC_PRED8x8: usize = 0;
pub const HOR_PRED8x8: usize = 1;
pub const VERT_PRED8x8: usize = 2;
pub const PLANE_PRED8x8: usize = 3;

// ===========================================================================
// MB_TYPE predicate macros (h264dec.h / h264_parse.h)
// ===========================================================================

#[inline]
pub const fn is_intra4x4(a: u32) -> bool { a & MB_TYPE_INTRA4X4 != 0 }
#[inline]
pub const fn is_intra16x16(a: u32) -> bool { a & MB_TYPE_INTRA16X16 != 0 }
#[inline]
pub const fn is_intra(a: u32) -> bool { a & 7 != 0 }
#[inline]
pub const fn is_inter(a: u32) -> bool {
    a & (MB_TYPE_16X16 | MB_TYPE_16X8 | MB_TYPE_8X16 | MB_TYPE_8X8) != 0
}
#[inline]
pub const fn is_skip(a: u32) -> bool { a & MB_TYPE_SKIP != 0 }
#[inline]
pub const fn is_direct(a: u32) -> bool { a & MB_TYPE_DIRECT2 != 0 }
#[inline]
pub const fn is_intra_pcm(a: u32) -> bool { a & MB_TYPE_INTRA_PCM != 0 }
#[inline]
pub const fn is_sub_8x8(a: u32) -> bool { a & MB_TYPE_16X16 != 0 }
#[inline]
pub const fn is_sub_8x4(a: u32) -> bool { a & MB_TYPE_16X8 != 0 }
#[inline]
pub const fn is_sub_4x8(a: u32) -> bool { a & MB_TYPE_8X16 != 0 }
/// `IS_SUB_4X4(a)` (h264dec.h): reuses `MB_TYPE_8x8`.
#[inline]
pub const fn is_sub_4x4(a: u32) -> bool { a & MB_TYPE_8X8 != 0 }
#[inline]
pub const fn is_ref0(a: u32) -> bool { a & MB_TYPE_REF0 != 0 }
#[inline]
pub const fn is_16x16(a: u32) -> bool { a & MB_TYPE_16X16 != 0 }
#[inline]
pub const fn is_16x8(a: u32) -> bool { a & MB_TYPE_16X8 != 0 }
#[inline]
pub const fn is_8x16(a: u32) -> bool { a & MB_TYPE_8X16 != 0 }
#[inline]
pub const fn is_8x8(a: u32) -> bool { a & MB_TYPE_8X8 != 0 }
#[inline]
pub const fn is_8x8dct(a: u32) -> bool { a & MB_TYPE_8X8DCT != 0 }
#[inline]
pub const fn uses_list(a: u32, list: usize) -> bool {
    a & (MB_TYPE_P0L0 | MB_TYPE_P1L0) << (2 * list) != 0
}
#[inline]
pub const fn is_dir(a: u32, part: usize, list: usize) -> bool {
    a & MB_TYPE_P0L0 << (part + 2 * list) != 0
}

/// `CHROMA(h)` (h264dec.h): `h->ps.sps->chroma_format_idc`.
#[inline]
pub fn chroma(h: &Context) -> i32 {
    h.ps.sps.as_ref().map(|s| s.chroma_format_idc).unwrap_or(1)
}
/// `CHROMA422(h)` (h264dec.h).
#[inline]
pub fn chroma422(h: &Context) -> bool {
    chroma(h) == 2
}
/// `CHROMA444(h)` (h264dec.h).
#[inline]
pub fn chroma444(h: &Context) -> bool {
    chroma(h) == 3
}
/// `MB_MBAFF(sl)` (h264dec.h): `sl->mb_mbaff`.
#[inline]
pub fn mb_mbaff(sl: &SliceContext) -> bool { sl.mb_mbaff }
/// `MB_FIELD(sl)` (h264dec.h).
#[inline]
pub fn mb_field(sl: &SliceContext) -> bool { sl.mb_field_decoding_flag }
/// `FRAME_MBAFF(h)` (h264dec.h).
#[inline]
pub fn frame_mbaff(h: &Context) -> bool { h.mb_aff_frame }
/// `FIELD_PICTURE(h)` (h264dec.h).
#[inline]
pub fn field_picture(h: &Context) -> bool { h.picture_structure != PICT_FRAME }

// ===========================================================================
// Pixel / coefficient buffers
// ===========================================================================

/// A picture plane or scratch buffer. `data` is the backing byte storage
/// (including a border so C's pre-`data[0]` reads are in bounds); `stride` is
/// the byte line size; `origin` is the index in `data` of the C `data[0]`
/// (the visible top-left). All orchestration offsets are signed bytes relative
/// to `origin`, mirroring C `ptrdiff_t` pointer differences.
#[derive(Clone)]
pub struct Plane {
    pub data: Vec<u8>,
    pub stride: usize,
    pub origin: usize,
}

impl Plane {
    /// Allocate a plane with a `border`-pixel (byte, for 8-bit) halo. The
    /// visible area is `width * height` samples at `stride` bytes per row.
    pub fn new(width: usize, height: usize, stride: usize, border: usize) -> Self {
        let origin = border * stride + border;
        let data = vec![0u8; origin + height * stride + border * stride + 64];
        Self { data, stride, origin }
    }

    /// Read the byte at signed offset `off` from the visible origin.
    #[inline]
    pub fn get(&self, off: isize) -> u8 {
        let i = self.origin as isize + off;
        debug_assert!(i >= 0 && (i as usize) < self.data.len());
        self.data[i as usize]
    }

    /// Write the byte at signed offset `off` from the visible origin.
    #[inline]
    pub fn set(&mut self, off: isize, v: u8) {
        let i = self.origin as isize + off;
        debug_assert!(i >= 0 && (i as usize) < self.data.len());
        self.data[i as usize] = v;
    }
}

/// DCT coefficient storage (`int16_t mb[16*48*2]`). For `pixel_shift == 1`
/// each 32-bit coefficient occupies two `i16` slots (little-endian).
#[derive(Clone)]
pub struct Coeffs {
    pub data: Vec<i16>,
}

impl Coeffs {
    pub fn new(n: usize) -> Self {
        Self { data: vec![0; n] }
    }
}

/// MSB-first bit reader for the I_PCM payload (`GetBitContext` with
/// `init_get_bits` / `get_bits`, `UNCHECKED_BITSTREAM_READER` semantics: reads
/// past the end return zero bits).
pub struct PcmBits {
    buf: Vec<u8>,
    index: usize,
    size_in_bits: usize,
}

impl PcmBits {
    pub fn new(data: &[u8], size_in_bits: usize) -> Self {
        Self { buf: data.to_vec(), index: 0, size_in_bits }
    }

    #[inline]
    pub fn get_bits(&mut self, n: u32) -> u32 {
        let mut v: u32 = 0;
        for _ in 0..n {
            let byte = self.index >> 3;
            let shift = 7 - (self.index & 7);
            let b = if byte < self.buf.len() { (self.buf[byte] >> shift) & 1 } else { 0 };
            v = (v << 1) | b as u32;
            self.index += 1;
        }
        let _ = self.size_in_bits;
        v
    }
}

// ===========================================================================
// DSP kernel function-pointer types (h264dsp.h, h264chroma.h, h264pred.h,
// qpeldsp.h, h264qpel.h, videodsp.h) - injected by the caller.
// ===========================================================================

/// `h264_weight_func` (h264dsp.h).
pub type WeightFunc = fn(block: &mut Plane, block_off: isize, stride: usize, height: i32, log2_denom: i32, weight: i32, offset: i32);
/// `h264_biweight_func` (h264dsp.h).
pub type BiweightFunc = fn(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize, height: i32, log2_denom: i32, weightd: i32, weights: i32, offset: i32);
/// `qpel_mc_func` (qpeldsp.h).
pub type QpelMcFunc = fn(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize);
/// `h264_chroma_mc_func` (h264chroma.h).
pub type ChromaMcFunc = fn(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize, h: i32, x: i32, y: i32);
/// `idct_add` / `idct8_add` / `idct_dc_add` / `idct8_dc_add` (h264dsp.h).
pub type IdctFunc = fn(dst: &mut Plane, dst_off: isize, block: &mut Coeffs, block_off: usize, stride: usize);
/// `idct_add16` / `idct8_add4` / `idct_add16intra` (h264dsp.h).
pub type IdctAdd16Func = fn(dst: &mut Plane, dst_off: isize, blockoffset: &[i32], block: &mut Coeffs, block_off: usize, stride: usize, nnzc: &[u8]);
/// `idct_add8` (h264dsp.h).
pub type IdctAdd8Func = fn(dst: [&mut Plane; 2], dst_off: [isize; 2], blockoffset: &[i32], block: &mut Coeffs, block_off: usize, stride: usize, nnzc: &[u8]);
/// `luma_dc_dequant_idct` (h264dsp.h).
pub type LumaDcDequantIdctFunc = fn(output: &mut Coeffs, output_off: usize, input: &mut Coeffs, input_off: usize, qmul: i32);
/// `chroma_dc_dequant_idct` (h264dsp.h).
pub type ChromaDcDequantIdctFunc = fn(block: &mut Coeffs, block_off: usize, qmul: i32);
/// `add_pixels8_clear` / `add_pixels4_clear` (h264dsp.h).
pub type AddPixelsClearFunc = fn(dst: &mut Plane, dst_off: isize, block: &mut Coeffs, block_off: usize, stride: usize);
/// `pred4x4[dir]` (h264pred.h). `topright` is the bytes the C pointer aliases
/// (`None` for `NULL`); up to `4 << pixel_shift` valid bytes.
pub type Pred4x4Func = fn(src: &mut Plane, src_off: isize, topright: Option<[u8; 8]>, stride: usize);
/// `pred8x8l[dir]` (h264pred.h).
pub type Pred8x8lFunc = fn(src: &mut Plane, src_off: isize, topleft: i32, topright: i32, stride: usize);
/// `pred8x8[dir]` (h264pred.h).
pub type Pred8x8Func = fn(src: &mut Plane, src_off: isize, stride: usize);
/// `pred16x16[dir]` (h264pred.h).
pub type Pred16x16Func = fn(src: &mut Plane, src_off: isize, stride: usize);
/// `pred4x4_add` / `pred8x8l_add` (h264pred.h).
pub type PredAddFunc = fn(pix: &mut Plane, pix_off: isize, block: &mut Coeffs, block_off: usize, stride: usize);
/// `pred8x8l_filter_add` (h264pred.h).
pub type Pred8x8lFilterAddFunc = fn(pix: &mut Plane, pix_off: isize, block: &mut Coeffs, block_off: usize, topleft: i32, topright: i32, stride: usize);
/// `pred8x8_add` / `pred16x16_add` (h264pred.h).
pub type Pred8x8AddFunc = fn(pix: &mut Plane, pix_off: isize, block_offset: &[i32], block: &mut Coeffs, block_off: usize, stride: usize);
/// `emulated_edge_mc` (videodsp.h).
pub type EmulatedEdgeMcFunc = fn(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, dst_linesize: usize, src_linesize: usize, block_w: i32, block_h: i32, src_x: i32, src_y: i32, w: i32, h: i32);
/// `prefetch` (videodsp.h).
pub type PrefetchFunc = fn(buf: &Plane, buf_off: isize, stride: usize, h: i32);

// ===========================================================================
// DSP contexts (h264dsp.h, h264chroma.h, h264pred.h, h264qpel.h, videodsp.h)
// ===========================================================================

/// `H264DSPContext` (h264dsp.h), reduced to the fields used by the MB code.
#[derive(Clone, Copy)]
pub struct H264Dsp {
    pub weight_pixels_tab: [WeightFunc; 4],
    pub biweight_pixels_tab: [BiweightFunc; 4],
    pub idct_add: IdctFunc,
    pub idct8_add: IdctFunc,
    pub idct_dc_add: IdctFunc,
    pub idct8_dc_add: IdctFunc,
    pub idct_add16: IdctAdd16Func,
    pub idct8_add4: IdctAdd16Func,
    pub idct_add8: IdctAdd8Func,
    pub idct_add16intra: IdctAdd16Func,
    pub luma_dc_dequant_idct: LumaDcDequantIdctFunc,
    pub chroma_dc_dequant_idct: ChromaDcDequantIdctFunc,
    pub add_pixels8_clear: AddPixelsClearFunc,
    pub add_pixels4_clear: AddPixelsClearFunc,
}

/// `H264ChromaContext` (h264chroma.h).
#[derive(Clone, Copy)]
pub struct H264Chroma {
    pub put_h264_chroma_pixels_tab: [ChromaMcFunc; 4],
    pub avg_h264_chroma_pixels_tab: [ChromaMcFunc; 4],
}

/// `H264PredContext` (h264pred.h).
#[derive(Clone, Copy)]
pub struct H264Pred {
    pub pred4x4: [Pred4x4Func; 15],
    pub pred8x8l: [Pred8x8lFunc; 12],
    pub pred8x8: [Pred8x8Func; 11],
    pub pred16x16: [Pred16x16Func; 9],
    pub pred4x4_add: [PredAddFunc; 2],
    pub pred8x8l_add: [PredAddFunc; 2],
    pub pred8x8l_filter_add: [Pred8x8lFilterAddFunc; 2],
    pub pred8x8_add: [Pred8x8AddFunc; 3],
    pub pred16x16_add: [Pred8x8AddFunc; 3],
}

/// `H264QpelContext` (h264qpel.h).
#[derive(Clone, Copy)]
pub struct H264Qpel {
    pub put_h264_qpel_pixels_tab: [[QpelMcFunc; 16]; 3],
    pub avg_h264_qpel_pixels_tab: [[QpelMcFunc; 16]; 3],
}

/// `VideoDSPContext` (videodsp.h).
#[derive(Clone, Copy)]
pub struct VideoDsp {
    pub emulated_edge_mc: EmulatedEdgeMcFunc,
    pub prefetch: PrefetchFunc,
}

// ===========================================================================
// Parameter sets (h264_ps.h) - only the fields read by the MB code.
// ===========================================================================

/// `SPS` subset.
#[derive(Clone)]
pub struct Sps {
    pub profile_idc: i32,
    pub chroma_format_idc: i32,
    pub transform_bypass: bool,
    pub mb_aff: bool,
    pub bit_depth_luma: i32,
}

/// `PPS` subset.
#[derive(Clone)]
pub struct Pps {
    /// `dequant4_coeff[6][QP_MAX_NUM+1][16]` (u32).
    pub dequant4_coeff: Box<[[[u32; 16]; QP_MAX_NUM + 1]; 6]>,
    /// `chroma_qp_table[2][QP_MAX_NUM+1]`.
    pub chroma_qp_table: [[u8; QP_MAX_NUM + 1]; 2],
}

impl Pps {
    /// `get_chroma_qp` (h264dec.h): `pps->chroma_qp_table[t][qscale]`.
    #[inline]
    pub fn chroma_qp(&self, t: usize, qscale: i32) -> i32 {
        self.chroma_qp_table[t][qscale.clamp(0, QP_MAX_NUM as i32 - 1) as usize] as i32
    }
}

/// `H264ParamSets` subset (the active SPS/PPS).
#[derive(Clone, Default)]
pub struct ParamSets {
    pub sps: Option<Rc<Sps>>,
    pub pps: Option<Rc<Pps>>,
}

// ===========================================================================
// Pictures / references (h264dec.h)
// ===========================================================================

/// `H264Picture` subset (the current picture's metadata; the planes live in
/// `Context::cur_planes` so the decoder can hold `&Context` and `&mut` planes
/// without aliasing).
#[derive(Clone)]
pub struct Picture {
    pub mb_type: Vec<u32>,
    pub field_picture: bool,
    pub reference: i32,
    pub poc: i32,
    pub pic_id: i32,
}

/// `H264Ref` (h264dec.h). The planes are `Rc`-shared with the DPB entry so
/// the motion-compensation code can read them while mutating the slice
/// scratch buffers (and so all 48 reference slots alias the same storage,
/// like the C `uint8_t *data[3]` pointers).
#[derive(Clone)]
pub struct Ref {
    pub data: [Rc<Plane>; 3],
    pub linesize: [usize; 3],
    pub reference: i32,
    pub poc: i32,
    pub pic_id: i32,
    pub field_picture: bool,
}

/// `H264PredWeightTable` (h264_parse.h).
#[derive(Clone)]
pub struct PredWeightTable {
    pub use_weight: i32,
    pub use_weight_chroma: i32,
    pub luma_log2_weight_denom: i32,
    pub chroma_log2_weight_denom: i32,
    pub luma_weight: [[[i32; 2]; 2]; 48],
    pub chroma_weight: [[[[i32; 2]; 2]; 2]; 48],
    pub implicit_weight: [[[i32; 2]; 48]; 48],
}

impl Default for PredWeightTable {
    fn default() -> Self {
        Self {
            use_weight: 0,
            use_weight_chroma: 0,
            luma_log2_weight_denom: 0,
            chroma_log2_weight_denom: 0,
            luma_weight: [[[0; 2]; 2]; 48],
            chroma_weight: [[[[0; 2]; 2]; 2]; 48],
            implicit_weight: [[[0; 2]; 48]; 48],
        }
    }
}

// ===========================================================================
// H264SliceContext (h264dec.h) - only the fields read/written by the MB code.
// ===========================================================================

/// `H264SliceContext` subset.
#[derive(Clone)]
pub struct SliceContext {
    pub mb_x: i32,
    pub mb_y: i32,
    pub mb_xy: usize,
    pub qscale: i32,
    pub chroma_qp: [i32; 2],
    pub deblocking_filter: i32,
    pub slice_num: i32,
    pub top_type: i32,
    pub chroma_pred_mode: i32,
    pub intra16x16_pred_mode: i32,
    pub intra4x4_pred_mode_cache: [i8; 5 * 8],
    pub topright_samples_available: u32,
    pub topleft_samples_available: u32,
    pub linesize: usize,
    pub uvlinesize: usize,
    pub mb_linesize: usize,
    pub mb_uvlinesize: usize,
    pub picture_structure: i32,
    pub mb_field_decoding_flag: bool,
    pub mb_mbaff: bool,
    pub cbp: i32,
    pub list_count: i32,
    pub sub_mb_type: [u32; 4],
    pub intra_pcm_ptr: Vec<u8>,
    pub bipred_scratchpad: Plane,
    pub edge_emu_buffer: Plane,
    /// `top_borders[2][mb_width][(16*3)*2]`.
    pub top_borders: [Vec<u8>; 2],
    pub top_borders_stride: usize,
    pub non_zero_count_cache: [u8; 15 * 8],
    pub mv_cache: [[[i16; 2]; 5 * 8]; 2],
    pub ref_cache: [[i8; 5 * 8]; 2],
    pub ref_list: [[Ref; 48]; 2],
    pub mb: Coeffs,
    pub mb_luma_dc: [Coeffs; 3],
    pub pwt: PredWeightTable,
    pub is_complex: bool,
    pub slice_type: i32,
    pub slice_type_nos: i32,
}

impl SliceContext {
    /// `scan8[i]` as a usize, the common index into the caches.
    #[inline]
    pub fn scan8(&self, i: usize) -> usize { SCAN8[i] as usize }
}

// ===========================================================================
// H264Context (h264dec.h) - only the fields read by the MB code.
// ===========================================================================

/// `H264Context` subset.
#[derive(Clone)]
pub struct Context {
    pub vdsp: VideoDsp,
    pub h264dsp: H264Dsp,
    pub h264chroma: H264Chroma,
    pub h264qpel: H264Qpel,
    pub hpc: H264Pred,
    pub cur_pic: Picture,
    pub ps: ParamSets,
    pub pixel_shift: usize,
    pub chroma_y_shift: i32,
    pub flags: i32,
    pub x264_build: u32,
    pub block_offset: [i32; 2 * (16 * 3)],
    pub slice_table: Vec<u16>,
    pub mb_stride: usize,
    pub mb_aff_frame: bool,
    pub picture_structure: i32,
    pub list_counts: Vec<u8>,
    pub mb_width: i32,
    pub mb_height: i32,
    pub mb_y: i32,
}

impl Context {
    /// `ff_h264_hl_decode_mb`'s `is_complex` test.
    #[inline]
    pub fn is_complex(&self, sl: &SliceContext, mb_type: u32) -> bool {
        sl.is_complex || is_intra_pcm(mb_type) || sl.qscale == 0
    }
}

// ===========================================================================
// fill_rectangle (rectangle.h)
// ===========================================================================

/// `fill_rectangle` (rectangle.h): fill a `w`x`h` rectangle of `size`-byte
/// elements with `val`, `stride` elements between rows. `w` must be 1..4 and
/// `size` 1/2/4 (the C `av_assert2`s).
pub fn fill_rectangle(vp: &mut [u8], w: usize, h: usize, stride: usize, val: u32, size: usize) {
    debug_assert!(size == 1 || size == 2 || size == 4);
    debug_assert!(w <= 4);
    let w = w * size;
    let stride = stride * size;
    let p = vp;
    if w == 2 {
        let v = if size == 4 { val } else { val * 0x0101 } as u16;
        let b = v.to_le_bytes();
        p[0 * stride..0 * stride + 2].copy_from_slice(&b);
        if h == 1 { return; }
        p[1 * stride..1 * stride + 2].copy_from_slice(&b);
        if h == 2 { return; }
        p[2 * stride..2 * stride + 2].copy_from_slice(&b);
        p[3 * stride..3 * stride + 2].copy_from_slice(&b);
    } else if w == 4 {
        let v = if size == 4 { val } else if size == 2 { val * 0x00010001 } else { val * 0x01010101 };
        let b = v.to_le_bytes();
        p[0 * stride..0 * stride + 4].copy_from_slice(&b);
        if h == 1 { return; }
        p[1 * stride..1 * stride + 4].copy_from_slice(&b);
        if h == 2 { return; }
        p[2 * stride..2 * stride + 4].copy_from_slice(&b);
        p[3 * stride..3 * stride + 4].copy_from_slice(&b);
    } else if w == 8 {
        let v = if size == 2 { (val as u64) * 0x0001000100010001 } else { (val as u64) * 0x0100000001 };
        let b = v.to_le_bytes();
        p[0 * stride..0 * stride + 8].copy_from_slice(&b);
        if h == 1 { return; }
        p[1 * stride..1 * stride + 8].copy_from_slice(&b);
        if h == 2 { return; }
        p[2 * stride..2 * stride + 8].copy_from_slice(&b);
        p[3 * stride..3 * stride + 8].copy_from_slice(&b);
    } else if w == 16 {
        let v = (val as u64) * 0x0100000001;
        let b = v.to_le_bytes();
        for r in 0..4 {
            p[r * stride..r * stride + 8].copy_from_slice(&b);
            p[r * stride + 8..r * stride + 16].copy_from_slice(&b);
            if h == 1 && r == 0 { return; }
            if h == 2 && r == 1 { return; }
        }
    } else {
        debug_assert!(false, "fill_rectangle: unsupported width");
    }
}

// ===========================================================================
// dctcoef_get / dctcoef_set (h264_mb.c)
// ===========================================================================

/// `dctcoef_get` (h264_mb.c): read one coefficient. For `pixel_shift == 0`
/// this is a 16-bit load at `mb + index`; for `pixel_shift == 1` a 32-bit load
/// at `((int32_t *)mb) + index` (i.e. two `i16` slots, little-endian).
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

/// `get_lowest_part_y` (h264_mb.c). Single-threaded reference build: the
/// progress comparison is against a never-awaiting stub, so the `refs`/`nrefs`
/// updates are the observable behaviour.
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
        // Error resilience puts the current picture in the ref list; the
        // progress guard is a no-op in the single-threaded build.
        let my = get_lowest_part_list_y(sl, n, height, y_offset, 0);
        if refs[0][ref_n as usize] < 0 {
            nrefs[0] += 1;
        }
        refs[0][ref_n as usize] = refs[0][ref_n as usize].max(my as i16);
    }

    if list1 {
        let ref_n = sl.ref_cache[1][SCAN8[n] as usize];
        let my = get_lowest_part_list_y(sl, n, height, y_offset, 1);
        if refs[1][ref_n as usize] < 0 {
            nrefs[1] += 1;
        }
        refs[1][ref_n as usize] = refs[1][ref_n as usize].max(my as i16);
    }
    let _ = h;
}

/// `await_references` (h264_mb.c). Ported verbatim; with `HAVE_THREADS == 0`
/// the caller never invokes it, and the progress awaits are no-ops.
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
        for i in 0..4 {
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
                for j in 0..4 {
                    let sub_y_offset = y_offset + 2 * (j & 2) as i32;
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
                let _ = (ref_field, ref_field_picture, pic_height, row);
                // ff_thread_await_progress(...) is a no-op in this build.
            }
            ref_ += 1;
        }
    }
}

// ===========================================================================
// mc_dir_part / mc_part_std / mc_part_weighted / prefetch_motion (h264_mb.c)
// ===========================================================================

/// `mc_dir_part` (h264_mb.c). `dest`/`src` are the three planes; the reference
/// planes are passed as `&[Plane; 3]` so the caller can clone the `Ref` out of
/// the slice context first.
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
    let mut ysh;

    if mx & 7 != 0 {
        extra_width -= 3;
    }
    if my & 7 != 0 {
        extra_height -= 3;
    }

    if full_mx < 0 - extra_width
        || full_my < 0 - extra_height
        || full_mx + 16 > pic_width + extra_width
        || full_my + 16 > pic_height + extra_height
    {
        let src_off = src_y_off - (2 << pixel_shift) as isize - 2 * sl.mb_linesize as isize;
        (h.vdsp.emulated_edge_mc)(
            &mut sl.edge_emu_buffer, 0,
            &pic.data[0], src_off,
            sl.mb_linesize, sl.mb_linesize,
            16 + 5, 16 + 5,
            full_mx - 2, full_my - 2, pic_width, pic_height,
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

    if chroma_idc == 3 {
        let mut src_cb_off = offset;
        let mut src_cr_off = offset;
        if emu {
            (h.vdsp.emulated_edge_mc)(
                &mut sl.edge_emu_buffer, 0,
                &pic.data[1], src_cb_off - (2 << pixel_shift) as isize - 2 * sl.mb_linesize as isize,
                sl.mb_linesize, sl.mb_linesize,
                16 + 5, 16 + 5,
                full_mx - 2, full_my - 2, pic_width, pic_height,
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
                16 + 5, 16 + 5,
                full_mx - 2, full_my - 2, pic_width, pic_height,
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
    if chroma_idc == 1 && mb_field(sl) {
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
            9, 8 * chroma_idc + 1, (mx >> 3), (my >> ysh),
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
            9, 8 * chroma_idc + 1, (mx >> 3), (my >> ysh),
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
    if chroma_idc == 3 {
        dest_off[1] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
        dest_off[2] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
    } else if chroma_idc == 2 {
        dest_off[1] += (x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_uvlinesize as isize;
        dest_off[2] += (x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_uvlinesize as isize;
    } else {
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
    if chroma_idc == 3 {
        chroma_height = height;
        chroma_weight_avg = luma_weight_avg;
        chroma_weight_op = luma_weight_op;
        dest_off[1] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
        dest_off[2] += (2 * x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_linesize as isize;
    } else if chroma_idc == 2 {
        chroma_height = height;
        dest_off[1] += (x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_uvlinesize as isize;
        dest_off[2] += (x_offset << pixel_shift) as isize + 2 * y_offset as isize * sl.mb_uvlinesize as isize;
    } else {
        chroma_height = height >> 1;
        dest_off[1] += (x_offset << pixel_shift) as isize + y_offset as isize * sl.mb_uvlinesize as isize;
        dest_off[2] += (x_offset << pixel_shift) as isize + y_offset as isize * sl.mb_uvlinesize as isize;
    }
    let x_offset = x_offset + 8 * sl.mb_x;
    let y_offset = y_offset + 8 * (sl.mb_y >> mb_field(sl) as i32);

    if list0 && list1 {
        // don't optimize for luma-only case, since B-frames usually
        // use implicit weights => chroma too.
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
            if !(h.flags & AV_CODEC_FLAG_GRAY != 0) {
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
            if !(h.flags & AV_CODEC_FLAG_GRAY != 0) {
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
        if !(h.flags & AV_CODEC_FLAG_GRAY != 0) {
            if sl.pwt.use_weight_chroma != 0 {
                (chroma_weight_op)(&mut dest[1], dest_off[1], sl.mb_uvlinesize, chroma_height, sl.pwt.chroma_log2_weight_denom, sl.pwt.chroma_weight[refn as usize][list][0][0], sl.pwt.chroma_weight[refn as usize][list][0][1]);
                (chroma_weight_op)(&mut dest[2], dest_off[2], sl.mb_uvlinesize, chroma_height, sl.pwt.chroma_log2_weight_denom, sl.pwt.chroma_weight[refn as usize][list][1][0], sl.pwt.chroma_weight[refn as usize][list][1][1]);
            }
        }
    }
}

/// `prefetch_motion` (h264_mb.c).
pub fn prefetch_motion(h: &Context, sl: &SliceContext, list: usize, pixel_shift: usize, chroma_idc: i32) {
    // fetch pixels for estimated mv 4 macroblocks ahead, optimized for 64byte
    // cache lines
    let refn = sl.ref_cache[list][SCAN8[0] as usize];
    if refn >= 0 {
        let mx = (sl.mv_cache[list][SCAN8[0] as usize][0] as i32 >> 2) + 16 * sl.mb_x + 8;
        let my = (sl.mv_cache[list][SCAN8[0] as usize][1] as i32 >> 2) + 16 * sl.mb_y;
        let off = mx as isize * (1 << pixel_shift) as isize
            + (my + (sl.mb_x & 3) * 4) as isize * sl.mb_linesize as isize
            + (64 << pixel_shift) as isize;
        (h.vdsp.prefetch)(&sl.ref_list[list][refn as usize].data[0], off, sl.linesize, 4);
        if chroma_idc == 3 {
            (h.vdsp.prefetch)(&sl.ref_list[list][refn as usize].data[1], off, sl.linesize, 4);
            (h.vdsp.prefetch)(&sl.ref_list[list][refn as usize].data[2], off, sl.linesize, 4);
        } else {
            let off = ((mx >> 1) + 64) as isize * (1 << pixel_shift) as isize
                + ((my >> 1) + (sl.mb_x & 7)) as isize * sl.uvlinesize as isize;
            (h.vdsp.prefetch)(&sl.ref_list[list][refn as usize].data[1], off, 2, 2);
        }
    }
}

// ===========================================================================
// xchg_mb_border (h264_mb.c)
// ===========================================================================

/// Byte-level `XCHG(a, b, xchg)` from `xchg_mb_border`: for `pixel_shift == 0`
/// 8 bytes, for `pixel_shift == 1` 16 bytes. `xchg` swaps the two ranges,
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

/// `xchg_mb_border` (h264_mb.c). Saves/exchanges the top border of the current
/// MB into `sl.top_borders` for the loop filter. `top_borders` is a flat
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
    top_border_m1_off = mbx.wrapping_sub(1) * sl.top_borders_stride;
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
        if !(h.flags & AV_CODEC_FLAG_GRAY != 0) {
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
// fill_rectangle for i8 caches (rectangle.h, size == 1)
// ===========================================================================

/// `fill_rectangle` specialised to `size == 1` over `int8_t` (the ref-cache
/// fixup in `hl_decode_mb`). `w` is 1..4, `stride` in elements.
pub fn fill_rectangle_i8(vp: &mut [i8], w: usize, h: usize, stride: usize, val: i8) {
    debug_assert!(w <= 4);
    for r in 0..h {
        for c in 0..w {
            vp[r * stride + c] = val;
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

/// `hl_decode_mb_predict_luma` (h264_mb.c). `block_offset` is the base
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
    let mut idct_add;
    let mut idct_dc_add;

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
                let qmul = pps.as_ref().map(|pp| pp.dequant4_coeff[p][qscale.clamp(0, QP_MAX_NUM as i32 - 1) as usize][0]).unwrap_or(0);
                let boff = (p * 256) << pixel_shift;
                (h.h264dsp.luma_dc_dequant_idct)(&mut sl.mb, boff, &mut sl.mb_luma_dc[p], 0, qmul as i32);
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
// mc_part / hl_motion (h264_mc_template.c, CHROMA_IDC 1/2/3)
// ===========================================================================

/// `mc_part` (h264_mc_template.c): choose weighted vs std prediction.
/// `weight_base` is the C pointer offset into `weight_op` (0 for 16-wide luma
/// partitions, 1 for 8-wide, 2 for 4-wide); the C passes `&weight_op[base]`
/// and `mc_part_weighted` then reads `[0]` (luma) and `[1]` (chroma).
#[allow(clippy::too_many_arguments)]
pub fn mc_part_impl(
    h: &Context,
    sl: &mut SliceContext,
    chroma_idc: i32,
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
    weight_op: [WeightFunc; 4],
    weight_avg: [BiweightFunc; 4],
    weight_base: usize,
    list0: bool,
    list1: bool,
    pixel_shift: usize,
) {
    let refn0 = sl.ref_cache[0][SCAN8[n] as usize];
    let refn1 = sl.ref_cache[1][SCAN8[n] as usize];
    let implicit = sl.pwt.implicit_weight[refn0 as usize][refn1 as usize][(sl.mb_y & 1) as usize];
    if (sl.pwt.use_weight == 2 && list0 && list1 && implicit != 32) || sl.pwt.use_weight == 1 {
        mc_part_weighted(
            h, sl, n, square, height, delta, dest, dest_off, x_offset, y_offset,
            qpix_put, chroma_put, weight_op[weight_base], weight_op[weight_base + 1],
            weight_avg[weight_base], weight_avg[weight_base + 1],
            list0, list1, pixel_shift, chroma_idc,
        );
    } else {
        mc_part_std(
            h, sl, n, square, height, delta, dest, dest_off, x_offset, y_offset,
            qpix_put, chroma_put, qpix_avg, chroma_avg, list0, list1, pixel_shift, chroma_idc,
        );
    }
}

/// `mc_part_420` (`CHROMA_IDC == 1`).
#[allow(clippy::too_many_arguments)]
pub fn mc_part_420(
    h: &Context, sl: &mut SliceContext, n: usize, square: bool, height: i32, delta: usize,
    dest: &mut [Plane; 3], dest_off: [isize; 3], x_offset: i32, y_offset: i32,
    qpix_put: [QpelMcFunc; 16], chroma_put: ChromaMcFunc, qpix_avg: [QpelMcFunc; 16], chroma_avg: ChromaMcFunc,
    weight_op: [WeightFunc; 4], weight_avg: [BiweightFunc; 4], weight_base: usize, list0: bool, list1: bool, pixel_shift: usize,
) {
    mc_part_impl(h, sl, 1, n, square, height, delta, dest, dest_off, x_offset, y_offset, qpix_put, chroma_put, qpix_avg, chroma_avg, weight_op, weight_avg, weight_base, list0, list1, pixel_shift);
}
/// `mc_part_422` (`CHROMA_IDC == 2`).
#[allow(clippy::too_many_arguments)]
pub fn mc_part_422(
    h: &Context, sl: &mut SliceContext, n: usize, square: bool, height: i32, delta: usize,
    dest: &mut [Plane; 3], dest_off: [isize; 3], x_offset: i32, y_offset: i32,
    qpix_put: [QpelMcFunc; 16], chroma_put: ChromaMcFunc, qpix_avg: [QpelMcFunc; 16], chroma_avg: ChromaMcFunc,
    weight_op: [WeightFunc; 4], weight_avg: [BiweightFunc; 4], weight_base: usize, list0: bool, list1: bool, pixel_shift: usize,
) {
    mc_part_impl(h, sl, 2, n, square, height, delta, dest, dest_off, x_offset, y_offset, qpix_put, chroma_put, qpix_avg, chroma_avg, weight_op, weight_avg, weight_base, list0, list1, pixel_shift);
}
/// `mc_part_444` (`CHROMA_IDC == 3`).
#[allow(clippy::too_many_arguments)]
pub fn mc_part_444(
    h: &Context, sl: &mut SliceContext, n: usize, square: bool, height: i32, delta: usize,
    dest: &mut [Plane; 3], dest_off: [isize; 3], x_offset: i32, y_offset: i32,
    qpix_put: [QpelMcFunc; 16], chroma_put: ChromaMcFunc, qpix_avg: [QpelMcFunc; 16], chroma_avg: ChromaMcFunc,
    weight_op: [WeightFunc; 4], weight_avg: [BiweightFunc; 4], weight_base: usize, list0: bool, list1: bool, pixel_shift: usize,
) {
    mc_part_impl(h, sl, 3, n, square, height, delta, dest, dest_off, x_offset, y_offset, qpix_put, chroma_put, qpix_avg, chroma_avg, weight_op, weight_avg, weight_base, list0, list1, pixel_shift);
}

/// `MCFUNC(hl_motion)` (h264_mc_template.c) - the inter prediction partition
/// traversal. `dest_off` holds the MB-origin byte offsets of the three planes.
#[allow(clippy::too_many_arguments)]
pub fn hl_motion_impl(
    h: &Context,
    sl: &mut SliceContext,
    chroma_idc: i32,
    dest: &mut [Plane; 3],
    dest_off: [isize; 3],
    pixel_shift: usize,
) {
    let mb_xy = sl.mb_xy;
    let mb_type = h.cur_pic.mb_type[mb_xy];
    debug_assert!(is_inter(mb_type));

    // HAVE_THREADS == 0: await_references is not called.
    let qpix_put = h.h264qpel.put_h264_qpel_pixels_tab;
    let qpix_avg = h.h264qpel.avg_h264_qpel_pixels_tab;
    let chroma_put_tab = h.h264chroma.put_h264_chroma_pixels_tab;
    let chroma_avg_tab = h.h264chroma.avg_h264_chroma_pixels_tab;
    let weight_op = h.h264dsp.weight_pixels_tab;
    let weight_avg = h.h264dsp.biweight_pixels_tab;

    if uses_list(mb_type, 0) {
        prefetch_motion(h, sl, 0, pixel_shift, chroma_idc);
    }

    if is_16x16(mb_type) {
        mc_part_impl(h, sl, chroma_idc, 0, true, 16, 0, dest, dest_off, 0, 0,
            qpix_put[0], chroma_put_tab[0], qpix_avg[0], chroma_avg_tab[0], weight_op, weight_avg, 0,
            is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1), pixel_shift);
    } else if is_16x8(mb_type) {
        mc_part_impl(h, sl, chroma_idc, 0, false, 8, 8 << pixel_shift, dest, dest_off, 0, 0,
            qpix_put[1], chroma_put_tab[0], qpix_avg[1], chroma_avg_tab[0], weight_op, weight_avg, 0,
            is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1), pixel_shift);
        mc_part_impl(h, sl, chroma_idc, 8, false, 8, 8 << pixel_shift, dest, dest_off, 0, 4,
            qpix_put[1], chroma_put_tab[0], qpix_avg[1], chroma_avg_tab[0], weight_op, weight_avg, 0,
            is_dir(mb_type, 1, 0), is_dir(mb_type, 1, 1), pixel_shift);
    } else if is_8x16(mb_type) {
        mc_part_impl(h, sl, chroma_idc, 0, false, 16, 8 * sl.mb_linesize, dest, dest_off, 0, 0,
            qpix_put[1], chroma_put_tab[1], qpix_avg[1], chroma_avg_tab[1], weight_op, weight_avg, 1,
            is_dir(mb_type, 0, 0), is_dir(mb_type, 0, 1), pixel_shift);
        mc_part_impl(h, sl, chroma_idc, 4, false, 16, 8 * sl.mb_linesize, dest, dest_off, 4, 0,
            qpix_put[1], chroma_put_tab[1], qpix_avg[1], chroma_avg_tab[1], weight_op, weight_avg, 1,
            is_dir(mb_type, 1, 0), is_dir(mb_type, 1, 1), pixel_shift);
    } else {
        debug_assert!(is_8x8(mb_type));
        for i in 0..4usize {
            let sub_mb_type = sl.sub_mb_type[i];
            let n = 4 * i;
            let x_offset = (i & 1) << 2;
            let y_offset = (i & 2) << 1;
            if is_sub_8x8(sub_mb_type) {
                mc_part_impl(h, sl, chroma_idc, n, true, 8, 0, dest, dest_off, x_offset as i32, y_offset as i32,
                    qpix_put[1], chroma_put_tab[1], qpix_avg[1], chroma_avg_tab[1], weight_op, weight_avg, 1,
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), pixel_shift);
            } else if is_sub_8x4(sub_mb_type) {
                mc_part_impl(h, sl, chroma_idc, n, false, 4, 4 << pixel_shift, dest, dest_off, x_offset as i32, y_offset as i32,
                    qpix_put[2], chroma_put_tab[1], qpix_avg[2], chroma_avg_tab[1], weight_op, weight_avg, 1,
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), pixel_shift);
                mc_part_impl(h, sl, chroma_idc, n + 2, false, 4, 4 << pixel_shift, dest, dest_off, x_offset as i32, (y_offset + 2) as i32,
                    qpix_put[2], chroma_put_tab[1], qpix_avg[2], chroma_avg_tab[1], weight_op, weight_avg, 1,
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), pixel_shift);
            } else if is_sub_4x8(sub_mb_type) {
                mc_part_impl(h, sl, chroma_idc, n, false, 8, 4 * sl.mb_linesize, dest, dest_off, x_offset as i32, y_offset as i32,
                    qpix_put[2], chroma_put_tab[2], qpix_avg[2], chroma_avg_tab[2], weight_op, weight_avg, 2,
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), pixel_shift);
                mc_part_impl(h, sl, chroma_idc, n + 1, false, 8, 4 * sl.mb_linesize, dest, dest_off, (x_offset + 2) as i32, y_offset as i32,
                    qpix_put[2], chroma_put_tab[2], qpix_avg[2], chroma_avg_tab[2], weight_op, weight_avg, 2,
                    is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), pixel_shift);
            } else {
                debug_assert!(is_sub_4x4(sub_mb_type) || sub_mb_type & MB_TYPE_8X8 != 0);
                for j in 0..4usize {
                    let sub_x_offset = x_offset + 2 * (j & 1);
                    let sub_y_offset = y_offset + (j & 2);
                    mc_part_impl(h, sl, chroma_idc, n + j, true, 4, 0, dest, dest_off, sub_x_offset as i32, sub_y_offset as i32,
                        qpix_put[2], chroma_put_tab[2], qpix_avg[2], chroma_avg_tab[2], weight_op, weight_avg, 2,
                        is_dir(sub_mb_type, 0, 0), is_dir(sub_mb_type, 0, 1), pixel_shift);
                }
            }
        }
    }

    if uses_list(mb_type, 1) {
        prefetch_motion(h, sl, 1, pixel_shift, chroma_idc);
    }
}

/// `hl_motion_420` (`CHROMA_IDC == 1`).
#[allow(clippy::too_many_arguments)]
pub fn hl_motion_420(h: &Context, sl: &mut SliceContext, dest: &mut [Plane; 3], dest_off: [isize; 3], pixel_shift: usize) {
    hl_motion_impl(h, sl, 1, dest, dest_off, pixel_shift);
}
/// `hl_motion_422` (`CHROMA_IDC == 2`).
#[allow(clippy::too_many_arguments)]
pub fn hl_motion_422(h: &Context, sl: &mut SliceContext, dest: &mut [Plane; 3], dest_off: [isize; 3], pixel_shift: usize) {
    hl_motion_impl(h, sl, 2, dest, dest_off, pixel_shift);
}
/// `hl_motion_444` (`CHROMA_IDC == 3`).
#[allow(clippy::too_many_arguments)]
pub fn hl_motion_444(h: &Context, sl: &mut SliceContext, dest: &mut [Plane; 3], dest_off: [isize; 3], pixel_shift: usize) {
    hl_motion_impl(h, sl, 3, dest, dest_off, pixel_shift);
}

// ===========================================================================
// FUNC(hl_decode_mb) (h264_mb_template.c)
// ===========================================================================

/// `FUNC(hl_decode_mb)` body. `simple` is the C `SIMPLE` macro; `pixel_shift`
/// is `BITS >> 4` for the simple instantiations and `h->pixel_shift` for the
/// complex one.
#[allow(clippy::too_many_arguments)]
pub fn hl_decode_mb_impl(
    h: &mut Context,
    sl: &mut SliceContext,
    cur: &mut [Plane; 3],
    simple: bool,
    pixel_shift: usize,
) {
    let mb_x = sl.mb_x;
    let mb_y = sl.mb_y;
    let mb_xy = sl.mb_xy;
    let mb_type = h.cur_pic.mb_type[mb_xy];
    let sps = h.ps.sps.clone();
    let pps = h.ps.pps.clone();
    let block_offset_base = h.block_offset;
    let transform_bypass = !simple && sl.qscale == 0 && sps.as_ref().map(|s| s.transform_bypass).unwrap_or(false);
    let block_h = 16 >> h.chroma_y_shift;
    let chroma422 = chroma422(h);
    let chroma_format_idc = chroma(h);

    let mut dest_y_off = ((mb_x << pixel_shift) + mb_y * sl.linesize as i32) as isize * 16;
    let mut dest_cb_off = ((mb_x << pixel_shift) * 8 + mb_y * sl.uvlinesize as i32 * block_h) as isize;
    let mut dest_cr_off = dest_cb_off;

    // h->vdsp.prefetch(dest_y + (mb_x & 3) * 4 * linesize + (64 << PIXEL_SHIFT), linesize, 4)
    (h.vdsp.prefetch)(&cur[0], dest_y_off + ((mb_x & 3) * 4 * sl.linesize as i32 + (64 << pixel_shift)) as isize, sl.linesize, 4);
    (h.vdsp.prefetch)(&cur[1], dest_cb_off + ((mb_x & 7) * sl.uvlinesize as i32 + (64 << pixel_shift)) as isize, (dest_cr_off - dest_cb_off) as usize, 2);

    h.list_counts[mb_xy] = sl.list_count as u8;

    let mut block_offset: &[i32] = &block_offset_base[0..];
    let linesize;
    let uvlinesize;
    if !simple && mb_field(sl) {
        sl.mb_linesize = sl.linesize * 2;
        sl.mb_uvlinesize = sl.uvlinesize * 2;
        linesize = sl.mb_linesize;
        uvlinesize = sl.mb_uvlinesize;
        block_offset = &block_offset_base[48..];
        if mb_y & 1 != 0 {
            dest_y_off -= sl.linesize as isize * 15;
            dest_cb_off -= sl.uvlinesize as isize * (block_h as isize - 1);
            dest_cr_off -= sl.uvlinesize as isize * (block_h as isize - 1);
        }
        if frame_mbaff(h) {
            for list in 0..sl.list_count.max(0) as usize {
                if !uses_list(mb_type, list) {
                    continue;
                }
                if is_16x16(mb_type) {
                    let r = sl.ref_cache[list][SCAN8[0] as usize];
                    let val = ((16 + r as i32) ^ (mb_y & 1)) as i8;
                    fill_rectangle_i8(&mut sl.ref_cache[list][SCAN8[0] as usize..], 4, 4, 8, val);
                } else {
                    for i in (0..16usize).step_by(4) {
                        let r = sl.ref_cache[list][SCAN8[i] as usize];
                        if r >= 0 {
                            let val = ((16 + r as i32) ^ (mb_y & 1)) as i8;
                            let base = SCAN8[i] as usize;
                            fill_rectangle_i8(&mut sl.ref_cache[list][base..], 2, 2, 8, val);
                        }
                    }
                }
            }
        }
    } else {
        sl.mb_linesize = sl.linesize;
        sl.mb_uvlinesize = sl.uvlinesize;
        linesize = sl.mb_linesize;
        uvlinesize = sl.mb_uvlinesize;
    }

    if !simple && is_intra_pcm(mb_type) {
        let bit_depth = sps.as_ref().map(|s| s.bit_depth_luma).unwrap_or(8);
        if pixel_shift != 0 {
            let mb_size = MB_SIZES[chroma_format_idc as usize] * bit_depth as usize;
            let mut gb = PcmBits::new(&sl.intra_pcm_ptr, mb_size);
            let mut i = 0usize;
            while i < 16 {
                let mut j = 0usize;
                while j < 16 {
                    let v = gb.get_bits(bit_depth as u32);
                    cur[0].set(dest_y_off + (i * linesize + j * (1 << pixel_shift)) as isize, v as u8);
                    // 16-bit samples: write both bytes
                    if pixel_shift != 0 {
                        cur[0].set(dest_y_off + (i * linesize + j * 2 + 1) as isize, (v >> 8) as u8);
                    }
                    j += 1;
                }
                i += 1;
            }
            if !(h.flags & AV_CODEC_FLAG_GRAY != 0) {
                if chroma_format_idc == 0 {
                    let mut i = 0usize;
                    while i < block_h as usize {
                        let mut j = 0usize;
                        while j < 8 {
                            let v = 1u32 << (bit_depth - 1);
                            cur[1].set(dest_cb_off + (i * uvlinesize + j * (1 << pixel_shift)) as isize, v as u8);
                            cur[2].set(dest_cr_off + (i * uvlinesize + j * (1 << pixel_shift)) as isize, v as u8);
                            if pixel_shift != 0 {
                                cur[1].set(dest_cb_off + (i * uvlinesize + j * 2 + 1) as isize, (v >> 8) as u8);
                                cur[2].set(dest_cr_off + (i * uvlinesize + j * 2 + 1) as isize, (v >> 8) as u8);
                            }
                            j += 1;
                        }
                        i += 1;
                    }
                } else {
                    let mut i = 0usize;
                    while i < block_h as usize {
                        let mut j = 0usize;
                        while j < 8 {
                            let v = gb.get_bits(bit_depth as u32);
                            cur[1].set(dest_cb_off + (i * uvlinesize + j * (1 << pixel_shift)) as isize, v as u8);
                            if pixel_shift != 0 {
                                cur[1].set(dest_cb_off + (i * uvlinesize + j * 2 + 1) as isize, (v >> 8) as u8);
                            }
                            j += 1;
                        }
                        i += 1;
                    }
                    let mut i = 0usize;
                    while i < block_h as usize {
                        let mut j = 0usize;
                        while j < 8 {
                            let v = gb.get_bits(bit_depth as u32);
                            cur[2].set(dest_cr_off + (i * uvlinesize + j * (1 << pixel_shift)) as isize, v as u8);
                            if pixel_shift != 0 {
                                cur[2].set(dest_cr_off + (i * uvlinesize + j * 2 + 1) as isize, (v >> 8) as u8);
                            }
                            j += 1;
                        }
                        i += 1;
                    }
                }
            }
        } else {
            for i in 0..16usize {
                for j in 0..16usize {
                    let v = sl.intra_pcm_ptr[i * 16 + j];
                    cur[0].set(dest_y_off + (i * linesize + j) as isize, v);
                }
            }
            if !(h.flags & AV_CODEC_FLAG_GRAY != 0) {
                if chroma_format_idc == 0 {
                    for i in 0..8usize {
                        for j in 0..8usize {
                            let v = (1u32 << (bit_depth - 1)) as u8;
                            cur[1].set(dest_cb_off + (i * uvlinesize + j) as isize, v);
                            cur[2].set(dest_cr_off + (i * uvlinesize + j) as isize, v);
                        }
                    }
                } else {
                    let src_cb = 256usize;
                    let src_cr = 256 + block_h as usize * 8;
                    for i in 0..block_h as usize {
                        for j in 0..8usize {
                            cur[1].set(dest_cb_off + (i * uvlinesize + j) as isize, sl.intra_pcm_ptr[src_cb + i * 8 + j]);
                            cur[2].set(dest_cr_off + (i * uvlinesize + j) as isize, sl.intra_pcm_ptr[src_cr + i * 8 + j]);
                        }
                    }
                }
            }
        }
    } else {
        if is_intra(mb_type) {
            if sl.deblocking_filter != 0 {
                let [ref mut cy, ref mut ccb, ref mut ccr] = *cur;
                xchg_mb_border(h, sl, cy, dest_y_off, ccb, dest_cb_off, ccr, dest_cr_off, linesize, uvlinesize, true, false, simple, pixel_shift);
            }
            if simple || h.flags & AV_CODEC_FLAG_GRAY == 0 {
                (h.hpc.pred8x8[sl.chroma_pred_mode as usize])(&mut cur[1], dest_cb_off, uvlinesize);
                (h.hpc.pred8x8[sl.chroma_pred_mode as usize])(&mut cur[2], dest_cr_off, uvlinesize);
            }
            hl_decode_mb_predict_luma(h, sl, mb_type, simple, transform_bypass, pixel_shift, block_offset, linesize, &mut cur[0], dest_y_off, 0);
            if sl.deblocking_filter != 0 {
                let [ref mut cy, ref mut ccb, ref mut ccr] = *cur;
                xchg_mb_border(h, sl, cy, dest_y_off, ccb, dest_cb_off, ccr, dest_cr_off, linesize, uvlinesize, false, false, simple, pixel_shift);
            }
        } else {
            if chroma422 {
                hl_motion_422(h, sl, cur, [dest_y_off, dest_cb_off, dest_cr_off], pixel_shift);
            } else {
                hl_motion_420(h, sl, cur, [dest_y_off, dest_cb_off, dest_cr_off], pixel_shift);
            }
        }

        hl_decode_mb_idct_luma(h, sl, mb_type, simple, transform_bypass, pixel_shift, block_offset, linesize, &mut cur[0], dest_y_off, 0);

        if (simple || h.flags & AV_CODEC_FLAG_GRAY == 0) && sl.cbp & 0x30 != 0 {
            // uint8_t *dest[2] = { dest_cb, dest_cr };
            let dest_off = [dest_cb_off, dest_cr_off];
            let (c01, c2) = cur.split_at_mut(2);
            let mut dest_planes: [&mut Plane; 2] = [&mut c01[1], &mut c2[0]];
            if transform_bypass {
                if is_intra(mb_type) && sps.as_ref().map(|s| s.profile_idc).unwrap_or(0) == 244
                    && (sl.chroma_pred_mode == VERT_PRED8x8 as i32 || sl.chroma_pred_mode == HOR_PRED8x8 as i32)
                {
                    let boff1 = (16 * 16 * 1) << pixel_shift;
                    let boff2 = (16 * 16 * 2) << pixel_shift;
                    (h.hpc.pred8x8_add[sl.chroma_pred_mode as usize])(&mut dest_planes[0], dest_off[0], &block_offset[16..], &mut sl.mb, boff1, uvlinesize);
                    (h.hpc.pred8x8_add[sl.chroma_pred_mode as usize])(&mut dest_planes[1], dest_off[1], &block_offset[32..], &mut sl.mb, boff2, uvlinesize);
                } else {
                    let idct_add = h.h264dsp.add_pixels4_clear;
                    for j in 1..3usize {
                        let mut i = j * 16;
                        while i < j * 16 + 4 {
                            if sl.non_zero_count_cache[SCAN8[i] as usize] != 0
                                || dctcoef_get(&sl.mb, pixel_shift, (i * 16) as i32) != 0
                            {
                                let boff = (i * 16) << pixel_shift;
                                (idct_add)(&mut dest_planes[j - 1], dest_off[j - 1], &mut sl.mb, boff, uvlinesize);
                            }
                            i += 1;
                        }
                        if chroma422 {
                            let mut i = j * 16 + 4;
                            while i < j * 16 + 8 {
                                if sl.non_zero_count_cache[SCAN8[i + 4] as usize] != 0
                                    || dctcoef_get(&sl.mb, pixel_shift, (i * 16) as i32) != 0
                                {
                                    let boff = (i * 16) << pixel_shift;
                                    (idct_add)(&mut dest_planes[j - 1], dest_off[j - 1] + block_offset[i + 4] as isize, &mut sl.mb, boff, uvlinesize);
                                }
                                i += 1;
                            }
                        }
                    }
                }
            } else {
                let qp = if chroma422 {
                    [sl.chroma_qp[0] + 3, sl.chroma_qp[1] + 3]
                } else {
                    [sl.chroma_qp[0], sl.chroma_qp[1]]
                };
                if sl.non_zero_count_cache[SCAN8[CHROMA_DC_BLOCK_INDEX + 0] as usize] != 0 {
                    let qmul = pps.as_ref().map(|pp| pp.dequant4_coeff[if is_intra(mb_type) { 1 } else { 4 }][qp[0].clamp(0, QP_MAX_NUM as i32 - 1) as usize][0]).unwrap_or(0);
                    let boff = (16 * 16 * 1) << pixel_shift;
                    (h.h264dsp.chroma_dc_dequant_idct)(&mut sl.mb, boff, qmul as i32);
                }
                if sl.non_zero_count_cache[SCAN8[CHROMA_DC_BLOCK_INDEX + 1] as usize] != 0 {
                    let qmul = pps.as_ref().map(|pp| pp.dequant4_coeff[if is_intra(mb_type) { 2 } else { 5 }][qp[1].clamp(0, QP_MAX_NUM as i32 - 1) as usize][0]).unwrap_or(0);
                    let boff = (16 * 16 * 2) << pixel_shift;
                    (h.h264dsp.chroma_dc_dequant_idct)(&mut sl.mb, boff, qmul as i32);
                }
                (h.h264dsp.idct_add8)(dest_planes, dest_off, &block_offset[0..], &mut sl.mb, 0, uvlinesize, &sl.non_zero_count_cache);
            }
        }
    }
}

/// `hl_decode_mb_simple_8` (`SIMPLE=1, BITS=8`).
pub fn hl_decode_mb_simple_8(h: &mut Context, sl: &mut SliceContext, cur: &mut [Plane; 3]) {
    hl_decode_mb_impl(h, sl, cur, true, 0);
}
/// `hl_decode_mb_simple_16` (`SIMPLE=1, BITS=16`).
pub fn hl_decode_mb_simple_16(h: &mut Context, sl: &mut SliceContext, cur: &mut [Plane; 3]) {
    hl_decode_mb_impl(h, sl, cur, true, 1);
}
/// `hl_decode_mb_complex` (`SIMPLE=0`).
pub fn hl_decode_mb_complex(h: &mut Context, sl: &mut SliceContext, cur: &mut [Plane; 3]) {
    let pixel_shift = h.pixel_shift;
    hl_decode_mb_impl(h, sl, cur, false, pixel_shift);
}

// ===========================================================================
// FUNC(hl_decode_mb_444) (h264_mb_template.c, !SIMPLE || BITS == 8)
// ===========================================================================

/// `FUNC(hl_decode_mb_444)` body.
#[allow(clippy::too_many_arguments)]
pub fn hl_decode_mb_444_impl(
    h: &mut Context,
    sl: &mut SliceContext,
    cur: &mut [Plane; 3],
    simple: bool,
    pixel_shift: usize,
) {
    let mb_x = sl.mb_x;
    let mb_y = sl.mb_y;
    let mb_xy = sl.mb_xy;
    let mb_type = h.cur_pic.mb_type[mb_xy];
    let sps = h.ps.sps.clone();
    let block_offset_base = h.block_offset;
    let transform_bypass = !simple && sl.qscale == 0 && sps.as_ref().map(|s| s.transform_bypass).unwrap_or(false);
    let plane_count = if simple || h.flags & AV_CODEC_FLAG_GRAY == 0 { 3 } else { 1 };

    let mut dest_off = [0isize; 3];
    for p in 0..plane_count {
        dest_off[p] = ((mb_x << pixel_shift) + mb_y * sl.linesize as i32) as isize * 16;
        (h.vdsp.prefetch)(&cur[p], dest_off[p] + ((mb_x & 3) * 4 * sl.linesize as i32 + (64 << pixel_shift)) as isize, sl.linesize, 4);
    }

    h.list_counts[mb_xy] = sl.list_count as u8;

    let mut block_offset: &[i32] = &block_offset_base[0..];
    let linesize;
    if !simple && mb_field(sl) {
        sl.mb_linesize = sl.linesize * 2;
        sl.mb_uvlinesize = sl.mb_linesize;
        linesize = sl.mb_linesize;
        block_offset = &block_offset_base[48..];
        if mb_y & 1 != 0 {
            for p in 0..3 {
                dest_off[p] -= sl.linesize as isize * 15;
            }
        }
        if frame_mbaff(h) {
            for list in 0..sl.list_count.max(0) as usize {
                if !uses_list(mb_type, list) {
                    continue;
                }
                if is_16x16(mb_type) {
                    let r = sl.ref_cache[list][SCAN8[0] as usize];
                    let val = ((16 + r as i32) ^ (mb_y & 1)) as i8;
                    fill_rectangle_i8(&mut sl.ref_cache[list][SCAN8[0] as usize..], 4, 4, 8, val);
                } else {
                    for i in (0..16usize).step_by(4) {
                        let r = sl.ref_cache[list][SCAN8[i] as usize];
                        if r >= 0 {
                            let val = ((16 + r as i32) ^ (mb_y & 1)) as i8;
                            let base = SCAN8[i] as usize;
                            fill_rectangle_i8(&mut sl.ref_cache[list][base..], 2, 2, 8, val);
                        }
                    }
                }
            }
        }
    } else {
        sl.mb_linesize = sl.linesize;
        sl.mb_uvlinesize = sl.mb_linesize;
        linesize = sl.mb_linesize;
    }

    if !simple && is_intra_pcm(mb_type) {
        let bit_depth = sps.as_ref().map(|s| s.bit_depth_luma).unwrap_or(8);
        if pixel_shift != 0 {
            let mb_size = 768 * bit_depth as usize;
            let mut gb = PcmBits::new(&sl.intra_pcm_ptr, mb_size);
            for p in 0..plane_count {
                for i in 0..16usize {
                    for j in 0..16usize {
                        let v = gb.get_bits(bit_depth as u32);
                        cur[p].set(dest_off[p] + (i * linesize + j * (1 << pixel_shift)) as isize, v as u8);
                        if pixel_shift != 0 {
                            cur[p].set(dest_off[p] + (i * linesize + j * 2 + 1) as isize, (v >> 8) as u8);
                        }
                    }
                }
            }
        } else {
            for p in 0..plane_count {
                for i in 0..16usize {
                    for j in 0..16usize {
                        let v = sl.intra_pcm_ptr[p * 256 + i * 16 + j];
                        cur[p].set(dest_off[p] + (i * linesize + j) as isize, v);
                    }
                }
            }
        }
    } else {
        if is_intra(mb_type) {
            if sl.deblocking_filter != 0 {
                let [ref mut cy, ref mut ccb, ref mut ccr] = *cur;
                xchg_mb_border(h, sl, cy, dest_off[0], ccb, dest_off[1], ccr, dest_off[2], linesize, linesize, true, true, simple, pixel_shift);
            }
            for p in 0..plane_count {
                hl_decode_mb_predict_luma(h, sl, mb_type, simple, transform_bypass, pixel_shift, block_offset, linesize, &mut cur[p], dest_off[p], p);
            }
            if sl.deblocking_filter != 0 {
                let [ref mut cy, ref mut ccb, ref mut ccr] = *cur;
                xchg_mb_border(h, sl, cy, dest_off[0], ccb, dest_off[1], ccr, dest_off[2], linesize, linesize, false, true, simple, pixel_shift);
            }
        } else {
            hl_motion_444(h, sl, cur, dest_off, pixel_shift);
        }
        for p in 0..plane_count {
            hl_decode_mb_idct_luma(h, sl, mb_type, simple, transform_bypass, pixel_shift, block_offset, linesize, &mut cur[p], dest_off[p], p);
        }
    }
}

/// `hl_decode_mb_444_simple_8` (`SIMPLE=1, BITS=8`).
pub fn hl_decode_mb_444_simple_8(h: &mut Context, sl: &mut SliceContext, cur: &mut [Plane; 3]) {
    hl_decode_mb_444_impl(h, sl, cur, true, 0);
}
/// `hl_decode_mb_444_complex` (`SIMPLE=0`).
pub fn hl_decode_mb_444_complex(h: &mut Context, sl: &mut SliceContext, cur: &mut [Plane; 3]) {
    let pixel_shift = h.pixel_shift;
    hl_decode_mb_444_impl(h, sl, cur, false, pixel_shift);
}

// ===========================================================================
// ff_h264_hl_decode_mb (h264_mb.c)
// ===========================================================================

/// `ff_h264_hl_decode_mb` (h264_mb.c): the per-MB reconstruction dispatcher.
pub fn ff_h264_hl_decode_mb(h: &mut Context, sl: &mut SliceContext, cur: &mut [Plane; 3]) {
    let mb_xy = sl.mb_xy;
    let mb_type = h.cur_pic.mb_type[mb_xy];
    let is_complex = h.is_complex(sl, mb_type);

    if chroma444(h) {
        if is_complex || h.pixel_shift != 0 {
            hl_decode_mb_444_complex(h, sl, cur);
        } else {
            hl_decode_mb_444_simple_8(h, sl, cur);
        }
    } else if is_complex {
        hl_decode_mb_complex(h, sl, cur);
    } else if h.pixel_shift != 0 {
        hl_decode_mb_simple_16(h, sl, cur);
    } else {
        hl_decode_mb_simple_8(h, sl, cur);
    }
}
