//! RV30 decoder DSP - literal port of `libavcodec/rv30dsp.c`
//! (FFmpeg release/9.1), plus the C-reference H.264 qpel `mc00` kernels
//! (`libavcodec/h264qpel.c` / `h264qpel_template.c` / `pel_template.c`,
//! `BIT_DEPTH == 8`) and the H.264 chroma MC kernels
//! (`libavcodec/h264chroma.c` / `h264chroma_template.c`, `BIT_DEPTH == 8`)
//! that `ff_rv30dsp_init` installs into the context.
//!
//! # Coverage
//!
//! | C reference (`rv30dsp.c`) | Rust |
//! |---|---|
//! | `RV30_LOWPASS(put_/avg_, ...)` `rv30_tpel{8,16}_h_lowpass` | `put/avg_rv30_tpel{8,16}_h_lowpass` |
//! | `RV30_LOWPASS` `rv30_tpel{8,16}_v_lowpass` | `put/avg_rv30_tpel{8,16}_v_lowpass` |
//! | `RV30_LOWPASS` `rv30_tpel{8,16}_{hv,hhv,hvv,hhvv}_lowpass` | `put/avg_rv30_tpel{8,16}_{hv,hhv,hvv,hhvv}_lowpass` |
//! | `RV30_MC(...)` `rv30_tpel{8,16}_mc{10,20,01,02,11,12,21,22}_c` | `put/avg_rv30_tpel{8,16}_mc*_c` |
//! | `ff_rv30dsp_init(RV34DSPContext *)` | [`ff_rv30dsp_init`] + [`Rv30DspContext`] |
//! | `h264qpel.c` `put/avg_h264_qpel{8,16}_mc00_8_c` (table entry 0) | `put/avg_h264_qpel{8,16}_mc00_8_c` |
//! | `h264chroma.c` `put/avg_h264_chroma_mc{8,4}_8_c` (chroma tabs) | `put/avg_rv30_chroma_mc{8,4}_c` (offset adapters over [`rustmpeg_codec_core::h264chroma`]) |
//!
//! # Mapping onto safe Rust
//!
//! C passes raw `uint8_t *` pointers and a `ptrdiff_t stride` in bytes.
//! Every kernel here takes the whole plane buffer (`dst: &mut [u8]` /
//! `src: &[u8]`) plus a byte offset of the block inside it (`dst_off` /
//! `src_off`) and a line `stride: isize`; row `r`, column `c` is byte
//! `off + r*stride + c`.  All loads/stores are unaligned.  The lowpass
//! functions keep the C `dstStride` / `srcStride` split (the C API has
//! both); the `mc*` wrappers pass one stride for both, exactly like the C
//! `RV30_MC` macro.  `debug_assert!`s validate the documented read/write
//! windows in debug builds; release builds trust the caller (same as the C
//! raw-pointer API).  A too-short slice panics, it never over-reads.
//!
//! The C `ptrdiff_t stride` is always non-negative at the call sites
//! (frame linesizes); a negative stride panics with a clear message
//! ([`nonneg_stride`]).
//!
//! # Bit exactness
//!
//! All integer math mirrors the C source: 32-bit two's-complement `int`
//! arithmetic, arithmetic `>>` shifts, and the exact rounding constants
//! (`+8 >> 4` for the 1-D lowpass, `+128 >> 8` for the 2-D lowpass).
//! Every intermediate fits `i32` for `u8` pixels (largest 2-D tap sum
//! `400 * 255 + 128 = 102128`), so no `wrapping_*` is needed - plain `i32`
//! ops are the C `int` ops.  The lowpass result is clipped to `[0,255]`
//! (`cm[]` / `ff_crop_tab + MAX_NEG_CROP`) before the `avg` rounding,
//! exactly like C.
//!
//! # Documented limits
//!
//! * Scalar C reference only; no SIMD dispatch (the `rustmpeg-simd` crate
//!   carries the x86/ARM kernels).  This module is the bit-exact oracle.
//! * Only 8-bit pixels; high bit depth is out of scope (RV30 is 8-bit).
//! * The architecture-specific `ff_rv34dsp_init_{x86,arm,riscv}` overrides
//!   are not ported; [`ff_rv30dsp_init`] installs the C reference
//!   functions, which are bit-exact with the asm kernels for all valid
//!   inputs.
//! * The C struct is `RV34DSPContext` (`rv34dsp.h`).  [`Rv30DspContext`]
//!   is the subset of its fields that `ff_rv30dsp_init` populates (the two
//!   pixel tables and the two chroma tables).  Upstream also calls
//!   `ff_rv34dsp_init(c)` first, which installs the four IDCT slots
//!   (`rv34_inv_transform*`, `rv34_idct_add*`, owned by
//!   `libavcodec/rv34dsp.c` - see [`crate::rv34dsp::ff_rv34dsp_init`]);
//!   those fields are not part of this struct.  The `rv40_weight_pixels_tab`
//!   and `rv40_*_loop_filter` slots are likewise not touched by
//!   `ff_rv30dsp_init` and are not part of it.
//! * C leaves the pixel-table slots that `ff_rv30dsp_init` does not assign
//!   (`[0][3]`, `[0][7]`, `[0][11..16]`, `[1][3]`, `[1][7]`, `[1][11..16]`)
//!   zero-initialised (NULL function pointers) when the caller zero-inits
//!   the struct.  Rust function pointers cannot be null: [`Default`] fills
//!   every slot with a benign placeholder before [`ff_rv30dsp_init`]
//!   overwrites the C-assigned ones.  Only the assigned slots are
//!   meaningful; calling a placeholder is a caller bug (in C it would be
//!   a NULL dereference).
//! * **Chroma adapters**: the C copies the function pointers out of
//!   `H264ChromaContext` (`ff_h264chroma_init(&h264chroma, 8)`), i.e. the
//!   RV30 chroma MC *is* the H.264 chroma MC.  The adapters
//!   [`put_rv30_chroma_mc8_c`] / [`avg_rv30_chroma_mc8_c`] /
//!   [`put_rv30_chroma_mc4_c`] / [`avg_rv30_chroma_mc4_c`] slice the
//!   plane buffers at the block offset and forward to the verified
//!   `rustmpeg_codec_core::h264chroma` kernels (`put/avg_h264_chroma_mc{8,4}_8_c`).
//!   For every valid `x`,`y` in `0..=7` the H.264 chroma weights are
//!   non-negative and sum to 64, so the C `uint8_t` truncation and the
//!   codec-core `av_clip_uint8` are identical (the sum never leaves
//!   `[0,255]`).
//! * **Source windows**: the 1-D lowpass reads one pixel left of the block
//!   and two right (`src[-1..=+9]` per row for `h`, rows `-1..=+9` for
//!   `v`); the 2-D lowpass reads a 4x4 window (rows `-1..=+2`, columns
//!   `-1..=+2`, except `hhvv` which reads rows/columns `0..=+2`).  The
//!   16-wide wrappers run the 8-wide kernel on a 2x2 grid of 8x8 blocks.
//!   `src_off` / `dst_off` must be large enough that every read is inside
//!   the slice (the decoder's edge emulation guarantees this; see the
//!   `debug_assert!`s).
//!
//! # Traps
//!
//! * The lowpass result is **clipped** to `[0,255]` *before* the `avg`
//!   rounding - it is not a wrapping store.  `op_avg(a, b)` is
//!   `a = (a + cm[b] + 1) >> 1` with the **old** destination byte `a`.
//! * The four 2-D lowpass kernels are *not* the same filter: `hv`, `hhv`,
//!   `hvv` permute the 144/72/36 coefficient rows (see the coefficient
//!   matrices in the per-function docs), and `hhvv` is the separable
//!   36/54/6 x 36/54/6 product.  Mixing them up is the classic bug.
//! * `mc10` uses `(C1,C2) = (12,6)`, `mc20` uses `(6,12)`; `mc01`/`mc02`
//!   are the vertical equivalents.  The 2-D modes (`mc11`..`mc22`) take no
//!   coefficients.
//! * The 16-wide lowpass wrappers always run the first two 8-wide calls
//!   with `h = 8` / `w = 8` (then the second 8-row/8-column band); the C
//!   macro has no height parameter.
//! * `>> 4` (1-D) vs `>> 8` (2-D) with `+8` / `+128` rounding respectively;
//!   both shifts are arithmetic (C `int`).
//! * The `h264_qpel{8,16}_mc00` entry-0 kernels are plain copies
//!   (`put`) and per-byte rounded averages (`avg`), not lowpass filters.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

// ---------------------------------------------------------------- helpers

/// `cm[b]` / `av_clip_uint8`: the `ff_crop_tab + MAX_NEG_CROP` read
/// (`MAX_NEG_CROP == 1024`, `mathops.h`).  `cm[b]` is
/// `ff_crop_tab[MAX_NEG_CROP + b] == clip(b, 0, 255)` for every value the
/// kernels can produce (`-400..=400` for the 2-D filters, `-32..=287` for
/// the 1-D ones), well inside the table's `-1024..=1279` window.
#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Assert a non-negative stride and widen it.
#[inline]
fn nonneg_stride(stride: isize) -> usize {
    assert!(
        stride >= 0,
        "negative stride {stride} cannot be addressed by a Rust slice"
    );
    stride as usize
}

/// `src[off] as i32` (C `uint8_t` -> `int` promotion).
#[inline]
fn px(buf: &[u8], off: usize) -> i32 {
    i32::from(buf[off])
}

/// `op_put` / `op_avg` (`rv30dsp.c`): clip the new value with `cm[]`, then
/// either store it or round-average it with the old destination byte.
#[inline]
fn op_store(dst: &mut [u8], off: usize, val: i32, avg: bool) {
    let c = i32::from(clip_u8(val));
    dst[off] = if avg {
        (((i32::from(dst[off])) + c + 1) >> 1) as u8
    } else {
        c as u8
    };
}

// ---------------------------------------------------------------- lowpass

/// Scalar `put/avg rv30_tpel8_h_lowpass` (C `RV30_LOWPASS` horizontal).
///
/// 8 rows x 8 columns; output `j` reads `src[j-1..=j+2]` of the same row:
/// `(-(src[j-1] + src[j+2]) + src[j]*C1 + src[j+1]*C2 + 8) >> 4`.
/// `src[0]` is the pixel at offset `-1` of the first input row.
#[allow(clippy::too_many_arguments)]
fn tpel8_h_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    c1: i32,
    c2: i32,
) {
    debug_assert!(src_off >= 1);
    debug_assert!(src.len() >= src_off + 7 * src_stride + 10);
    debug_assert!(dst.len() >= dst_off + 7 * dst_stride + 8);
    for i in 0..8 {
        let s = src_off + i * src_stride;
        let d = dst_off + i * dst_stride;
        for j in 0..8 {
            let val = (-(px(src, s + j - 1) + px(src, s + j + 2))
                + px(src, s + j) * c1
                + px(src, s + j + 1) * c2
                + 8)
                >> 4;
            op_store(dst, d + j, val, avg);
        }
    }
}

/// Scalar `put/avg rv30_tpel8_v_lowpass` (C `RV30_LOWPASS` vertical).
///
/// 8 columns x 8 rows; output row `k` reads input rows `k-1..=k+2`:
/// `(-(src[k-1] + src[k+2]) + src[k]*C1 + src[k+1]*C2 + 8) >> 4`.
/// `src[0]` is the first pixel of input row 0.
#[allow(clippy::too_many_arguments)]
fn tpel8_v_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    c1: i32,
    c2: i32,
) {
    debug_assert!(src_off >= src_stride);
    debug_assert!(src.len() >= src_off + 9 * src_stride + 8);
    debug_assert!(dst.len() >= dst_off + 7 * dst_stride + 8);
    for i in 0..8 {
        let s = src_off + i;
        let src_a = px(src, s - src_stride);
        let src0 = px(src, s);
        let src1 = px(src, s + src_stride);
        let src2 = px(src, s + 2 * src_stride);
        let src3 = px(src, s + 3 * src_stride);
        let src4 = px(src, s + 4 * src_stride);
        let src5 = px(src, s + 5 * src_stride);
        let src6 = px(src, s + 6 * src_stride);
        let src7 = px(src, s + 7 * src_stride);
        let src8 = px(src, s + 8 * src_stride);
        let src9 = px(src, s + 9 * src_stride);
        let vals = [
            (-(src_a + src2) + src0 * c1 + src1 * c2 + 8) >> 4,
            (-(src0 + src3) + src1 * c1 + src2 * c2 + 8) >> 4,
            (-(src1 + src4) + src2 * c1 + src3 * c2 + 8) >> 4,
            (-(src2 + src5) + src3 * c1 + src4 * c2 + 8) >> 4,
            (-(src3 + src6) + src4 * c1 + src5 * c2 + 8) >> 4,
            (-(src4 + src7) + src5 * c1 + src6 * c2 + 8) >> 4,
            (-(src5 + src8) + src6 * c1 + src7 * c2 + 8) >> 4,
            (-(src6 + src9) + src7 * c1 + src8 * c2 + 8) >> 4,
        ];
        for (row, &val) in vals.iter().enumerate() {
            op_store(dst, dst_off + row * dst_stride + i, val, avg);
        }
    }
}

/// Scalar `put/avg rv30_tpel8_hv_lowpass` (C `RV30_LOWPASS`).
///
/// 8x8, 4x4 tap window (rows `-1..=+2`, columns `-1..=+2`) with the
/// coefficient matrix
///
/// ```text
/// [   1,  -12,   -6,    1]
/// [ -12,  144,   72,  -12]
/// [  -6,   72,   36,   -6]
/// [   1,  -12,   -6,    1]
/// ```
///
/// `(sum + 128) >> 8`.  `src[0]` is the pixel at offset `-stride-1`.
fn tpel8_hv_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    debug_assert!(src_off >= src_stride + 1);
    debug_assert!(src.len() >= src_off + 9 * src_stride + 10);
    debug_assert!(dst.len() >= dst_off + 7 * dst_stride + 8);
    for j in 0..8 {
        let s = src_off + j * src_stride;
        let d = dst_off + j * dst_stride;
        for i in 0..8 {
            let p = s + i;
            let val = (px(src, p - src_stride - 1)
                - 12 * px(src, p - src_stride)
                - 6 * px(src, p - src_stride + 1)
                + px(src, p - src_stride + 2)
                - 12 * px(src, p - 1)
                + 144 * px(src, p)
                + 72 * px(src, p + 1)
                - 12 * px(src, p + 2)
                - 6 * px(src, p + src_stride - 1)
                + 72 * px(src, p + src_stride)
                + 36 * px(src, p + src_stride + 1)
                - 6 * px(src, p + src_stride + 2)
                + px(src, p + 2 * src_stride - 1)
                - 12 * px(src, p + 2 * src_stride)
                - 6 * px(src, p + 2 * src_stride + 1)
                + px(src, p + 2 * src_stride + 2)
                + 128)
                >> 8;
            op_store(dst, d + i, val, avg);
        }
    }
}

/// Scalar `put/avg rv30_tpel8_hhv_lowpass` (C `RV30_LOWPASS`).
///
/// 8x8, same 4x4 window as [`tpel8_hv_lowpass_impl`] but with the
/// 144/72/36 rows permuted (the `-12`/`-6` pair of each row is swapped):
///
/// ```text
/// [   1,   -6,  -12,    1]
/// [ -12,   72,  144,  -12]
/// [  -6,   36,   72,   -6]
/// [   1,   -6,  -12,    1]
/// ```
fn tpel8_hhv_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    debug_assert!(src_off >= src_stride + 1);
    debug_assert!(src.len() >= src_off + 9 * src_stride + 10);
    debug_assert!(dst.len() >= dst_off + 7 * dst_stride + 8);
    for j in 0..8 {
        let s = src_off + j * src_stride;
        let d = dst_off + j * dst_stride;
        for i in 0..8 {
            let p = s + i;
            let val = (px(src, p - src_stride - 1)
                - 12 * px(src, p - src_stride + 1)
                - 6 * px(src, p - src_stride)
                + px(src, p - src_stride + 2)
                - 12 * px(src, p - 1)
                + 144 * px(src, p + 1)
                + 72 * px(src, p)
                - 12 * px(src, p + 2)
                - 6 * px(src, p + src_stride - 1)
                + 72 * px(src, p + src_stride + 1)
                + 36 * px(src, p + src_stride)
                - 6 * px(src, p + src_stride + 2)
                + px(src, p + 2 * src_stride - 1)
                - 12 * px(src, p + 2 * src_stride + 1)
                - 6 * px(src, p + 2 * src_stride)
                + px(src, p + 2 * src_stride + 2)
                + 128)
                >> 8;
            op_store(dst, d + i, val, avg);
        }
    }
}

/// Scalar `put/avg rv30_tpel8_hvv_lowpass` (C `RV30_LOWPASS`).
///
/// 8x8, same 4x4 window as [`tpel8_hv_lowpass_impl`] but with the middle
/// two rows swapped (the 144 row is row `+1`, not row `0`):
///
/// ```text
/// [   1,  -12,   -6,    1]
/// [  -6,   72,   36,   -6]
/// [ -12,  144,   72,  -12]
/// [   1,  -12,   -6,    1]
/// ```
fn tpel8_hvv_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    debug_assert!(src_off >= src_stride + 1);
    debug_assert!(src.len() >= src_off + 9 * src_stride + 10);
    debug_assert!(dst.len() >= dst_off + 7 * dst_stride + 8);
    for j in 0..8 {
        let s = src_off + j * src_stride;
        let d = dst_off + j * dst_stride;
        for i in 0..8 {
            let p = s + i;
            let val = (px(src, p - src_stride - 1)
                - 12 * px(src, p - src_stride)
                - 6 * px(src, p - src_stride + 1)
                + px(src, p - src_stride + 2)
                - 6 * px(src, p - 1)
                + 72 * px(src, p)
                + 36 * px(src, p + 1)
                - 6 * px(src, p + 2)
                - 12 * px(src, p + src_stride - 1)
                + 144 * px(src, p + src_stride)
                + 72 * px(src, p + src_stride + 1)
                - 12 * px(src, p + src_stride + 2)
                + px(src, p + 2 * src_stride - 1)
                - 12 * px(src, p + 2 * src_stride)
                - 6 * px(src, p + 2 * src_stride + 1)
                + px(src, p + 2 * src_stride + 2)
                + 128)
                >> 8;
            op_store(dst, d + i, val, avg);
        }
    }
}

/// Scalar `put/avg rv30_tpel8_hhvv_lowpass` (C `RV30_LOWPASS`).
///
/// 8x8, 3x3 tap window (rows/columns `0..=+2`) with the separable
/// 36/54/6 x 36/54/6 product:
///
/// ```text
/// [ 36,  54,   6]
/// [ 54,  81,   9]
/// [  6,   9,   1]
/// ```
///
/// `(sum + 128) >> 8`.  `src[0]` is the top-left pixel of the block.
fn tpel8_hhvv_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    debug_assert!(src.len() >= src_off + 2 * src_stride + 10);
    debug_assert!(dst.len() >= dst_off + 7 * dst_stride + 8);
    for j in 0..8 {
        let s = src_off + j * src_stride;
        let d = dst_off + j * dst_stride;
        for i in 0..8 {
            let p = s + i;
            let val = (36 * px(src, p)
                + 54 * px(src, p + 1)
                + 6 * px(src, p + 2)
                + 54 * px(src, p + src_stride)
                + 81 * px(src, p + src_stride + 1)
                + 9 * px(src, p + src_stride + 2)
                + 6 * px(src, p + 2 * src_stride)
                + 9 * px(src, p + 2 * src_stride + 1)
                + px(src, p + 2 * src_stride + 2)
                + 128)
                >> 8;
            op_store(dst, d + i, val, avg);
        }
    }
}

/// Scalar `put/avg rv30_tpel16_h_lowpass` (C): four 8-wide calls on a 2x2
/// grid of 8x8 blocks (top-left, top-right, bottom-left, bottom-right).
#[allow(clippy::too_many_arguments)]
fn tpel16_h_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    c1: i32,
    c2: i32,
) {
    tpel8_h_lowpass_impl(avg, dst, dst_off, dst_stride, src, src_off, src_stride, c1, c2);
    tpel8_h_lowpass_impl(avg, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, c1, c2);
    let d2 = dst_off + 8 * dst_stride;
    let s2 = src_off + 8 * src_stride;
    tpel8_h_lowpass_impl(avg, dst, d2, dst_stride, src, s2, src_stride, c1, c2);
    tpel8_h_lowpass_impl(avg, dst, d2 + 8, dst_stride, src, s2 + 8, src_stride, c1, c2);
}

/// Scalar `put/avg rv30_tpel16_v_lowpass` (C): four 8-wide calls.
#[allow(clippy::too_many_arguments)]
fn tpel16_v_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    c1: i32,
    c2: i32,
) {
    tpel8_v_lowpass_impl(avg, dst, dst_off, dst_stride, src, src_off, src_stride, c1, c2);
    tpel8_v_lowpass_impl(avg, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride, c1, c2);
    let d2 = dst_off + 8 * dst_stride;
    let s2 = src_off + 8 * src_stride;
    tpel8_v_lowpass_impl(avg, dst, d2, dst_stride, src, s2, src_stride, c1, c2);
    tpel8_v_lowpass_impl(avg, dst, d2 + 8, dst_stride, src, s2 + 8, src_stride, c1, c2);
}

/// Scalar `put/avg rv30_tpel16_hv_lowpass` (C): four 8-wide calls.
fn tpel16_hv_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    tpel8_hv_lowpass_impl(avg, dst, dst_off, dst_stride, src, src_off, src_stride);
    tpel8_hv_lowpass_impl(avg, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride);
    let d2 = dst_off + 8 * dst_stride;
    let s2 = src_off + 8 * src_stride;
    tpel8_hv_lowpass_impl(avg, dst, d2, dst_stride, src, s2, src_stride);
    tpel8_hv_lowpass_impl(avg, dst, d2 + 8, dst_stride, src, s2 + 8, src_stride);
}

/// Scalar `put/avg rv30_tpel16_hhv_lowpass` (C): four 8-wide calls.
fn tpel16_hhv_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    tpel8_hhv_lowpass_impl(avg, dst, dst_off, dst_stride, src, src_off, src_stride);
    tpel8_hhv_lowpass_impl(avg, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride);
    let d2 = dst_off + 8 * dst_stride;
    let s2 = src_off + 8 * src_stride;
    tpel8_hhv_lowpass_impl(avg, dst, d2, dst_stride, src, s2, src_stride);
    tpel8_hhv_lowpass_impl(avg, dst, d2 + 8, dst_stride, src, s2 + 8, src_stride);
}

/// Scalar `put/avg rv30_tpel16_hvv_lowpass` (C): four 8-wide calls.
fn tpel16_hvv_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    tpel8_hvv_lowpass_impl(avg, dst, dst_off, dst_stride, src, src_off, src_stride);
    tpel8_hvv_lowpass_impl(avg, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride);
    let d2 = dst_off + 8 * dst_stride;
    let s2 = src_off + 8 * src_stride;
    tpel8_hvv_lowpass_impl(avg, dst, d2, dst_stride, src, s2, src_stride);
    tpel8_hvv_lowpass_impl(avg, dst, d2 + 8, dst_stride, src, s2 + 8, src_stride);
}

/// Scalar `put/avg rv30_tpel16_hhvv_lowpass` (C): four 8-wide calls.
fn tpel16_hhvv_lowpass_impl(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
) {
    tpel8_hhvv_lowpass_impl(avg, dst, dst_off, dst_stride, src, src_off, src_stride);
    tpel8_hhvv_lowpass_impl(avg, dst, dst_off + 8, dst_stride, src, src_off + 8, src_stride);
    let d2 = dst_off + 8 * dst_stride;
    let s2 = src_off + 8 * src_stride;
    tpel8_hhvv_lowpass_impl(avg, dst, d2, dst_stride, src, s2, src_stride);
    tpel8_hhvv_lowpass_impl(avg, dst, d2 + 8, dst_stride, src, s2 + 8, src_stride);
}

// ---------------------------------------------------------------- lowpass pub

/// Generate the `put_`/`avg_` pair of a 1-D lowpass (C `RV30_LOWPASS`
/// `h`/`v` instantiations): the public kernel takes the C `C1`/`C2`
/// coefficients and separate `dst`/`src` strides.
macro_rules! rv30_1d_lowpass_funcs {
    ($put:ident, $avg:ident, $kernel:ident) => {
        #[doc = concat!("`", stringify!($put), "` (C reference): `rv30_tpel*_h/v_lowpass` with the given `C1`/`C2`.")]
        #[allow(clippy::too_many_arguments)]
        pub fn $put(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: isize,
            src: &[u8],
            src_off: usize,
            src_stride: isize,
            c1: i32,
            c2: i32,
        ) {
            let (ds, ss) = (nonneg_stride(dst_stride), nonneg_stride(src_stride));
            $kernel(false, dst, dst_off, ds, src, src_off, ss, c1, c2);
        }
        #[doc = concat!("`", stringify!($avg), "` (C reference).")]
        #[allow(clippy::too_many_arguments)]
        pub fn $avg(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: isize,
            src: &[u8],
            src_off: usize,
            src_stride: isize,
            c1: i32,
            c2: i32,
        ) {
            let (ds, ss) = (nonneg_stride(dst_stride), nonneg_stride(src_stride));
            $kernel(true, dst, dst_off, ds, src, src_off, ss, c1, c2);
        }
    };
}

/// Generate the `put_`/`avg_` pair of a 2-D lowpass (C `RV30_LOWPASS`
/// `hv`/`hhv`/`hvv`/`hhvv` instantiations): no coefficients.
macro_rules! rv30_2d_lowpass_funcs {
    ($put:ident, $avg:ident, $kernel:ident) => {
        #[doc = concat!("`", stringify!($put), "` (C reference).")]
        pub fn $put(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: isize,
            src: &[u8],
            src_off: usize,
            src_stride: isize,
        ) {
            let (ds, ss) = (nonneg_stride(dst_stride), nonneg_stride(src_stride));
            $kernel(false, dst, dst_off, ds, src, src_off, ss);
        }
        #[doc = concat!("`", stringify!($avg), "` (C reference).")]
        pub fn $avg(
            dst: &mut [u8],
            dst_off: usize,
            dst_stride: isize,
            src: &[u8],
            src_off: usize,
            src_stride: isize,
        ) {
            let (ds, ss) = (nonneg_stride(dst_stride), nonneg_stride(src_stride));
            $kernel(true, dst, dst_off, ds, src, src_off, ss);
        }
    };
}

rv30_1d_lowpass_funcs!(put_rv30_tpel8_h_lowpass, avg_rv30_tpel8_h_lowpass, tpel8_h_lowpass_impl);
rv30_1d_lowpass_funcs!(put_rv30_tpel8_v_lowpass, avg_rv30_tpel8_v_lowpass, tpel8_v_lowpass_impl);
rv30_2d_lowpass_funcs!(put_rv30_tpel8_hv_lowpass, avg_rv30_tpel8_hv_lowpass, tpel8_hv_lowpass_impl);
rv30_2d_lowpass_funcs!(put_rv30_tpel8_hhv_lowpass, avg_rv30_tpel8_hhv_lowpass, tpel8_hhv_lowpass_impl);
rv30_2d_lowpass_funcs!(put_rv30_tpel8_hvv_lowpass, avg_rv30_tpel8_hvv_lowpass, tpel8_hvv_lowpass_impl);
rv30_2d_lowpass_funcs!(put_rv30_tpel8_hhvv_lowpass, avg_rv30_tpel8_hhvv_lowpass, tpel8_hhvv_lowpass_impl);

rv30_1d_lowpass_funcs!(put_rv30_tpel16_h_lowpass, avg_rv30_tpel16_h_lowpass, tpel16_h_lowpass_impl);
rv30_1d_lowpass_funcs!(put_rv30_tpel16_v_lowpass, avg_rv30_tpel16_v_lowpass, tpel16_v_lowpass_impl);
rv30_2d_lowpass_funcs!(put_rv30_tpel16_hv_lowpass, avg_rv30_tpel16_hv_lowpass, tpel16_hv_lowpass_impl);
rv30_2d_lowpass_funcs!(put_rv30_tpel16_hhv_lowpass, avg_rv30_tpel16_hhv_lowpass, tpel16_hhv_lowpass_impl);
rv30_2d_lowpass_funcs!(put_rv30_tpel16_hvv_lowpass, avg_rv30_tpel16_hvv_lowpass, tpel16_hvv_lowpass_impl);
rv30_2d_lowpass_funcs!(put_rv30_tpel16_hhvv_lowpass, avg_rv30_tpel16_hhvv_lowpass, tpel16_hhvv_lowpass_impl);

// ---------------------------------------------------------------- mc

/// Generate one `put`/`avg` `rv30_tpel{SIZE}_mc{MODE}_c` pair (C
/// `RV30_MC`): a thin wrapper that fixes the coefficients / 2-D kernel of
/// the mode and passes one stride for both buffers.
macro_rules! rv30_mc_funcs {
    ($put:ident, $avg:ident, $kernel:ident $(, $c1:expr, $c2:expr)?) => {
        #[doc = concat!("`", stringify!($put), "` (C reference): `rv30_tpel", stringify!($kernel), "_mc`.")]
        pub fn $put(dst: &mut [u8], dst_off: usize, stride: isize, src: &[u8], src_off: usize) {
            let stride = nonneg_stride(stride);
            $kernel(false, dst, dst_off, stride, src, src_off, stride $(, $c1, $c2)?);
        }
        #[doc = concat!("`", stringify!($avg), "` (C reference).")]
        pub fn $avg(dst: &mut [u8], dst_off: usize, stride: isize, src: &[u8], src_off: usize) {
            let stride = nonneg_stride(stride);
            $kernel(true, dst, dst_off, stride, src, src_off, stride $(, $c1, $c2)?);
        }
    };
}

// 8-wide: mc10 = h(12,6), mc20 = h(6,12), mc01 = v(12,6), mc02 = v(6,12),
// mc11 = hv, mc12 = hvv, mc21 = hhv, mc22 = hhvv (C RV30_MC).
rv30_mc_funcs!(put_rv30_tpel8_mc10_c, avg_rv30_tpel8_mc10_c, tpel8_h_lowpass_impl, 12, 6);
rv30_mc_funcs!(put_rv30_tpel8_mc20_c, avg_rv30_tpel8_mc20_c, tpel8_h_lowpass_impl, 6, 12);
rv30_mc_funcs!(put_rv30_tpel8_mc01_c, avg_rv30_tpel8_mc01_c, tpel8_v_lowpass_impl, 12, 6);
rv30_mc_funcs!(put_rv30_tpel8_mc02_c, avg_rv30_tpel8_mc02_c, tpel8_v_lowpass_impl, 6, 12);
rv30_mc_funcs!(put_rv30_tpel8_mc11_c, avg_rv30_tpel8_mc11_c, tpel8_hv_lowpass_impl);
rv30_mc_funcs!(put_rv30_tpel8_mc12_c, avg_rv30_tpel8_mc12_c, tpel8_hvv_lowpass_impl);
rv30_mc_funcs!(put_rv30_tpel8_mc21_c, avg_rv30_tpel8_mc21_c, tpel8_hhv_lowpass_impl);
rv30_mc_funcs!(put_rv30_tpel8_mc22_c, avg_rv30_tpel8_mc22_c, tpel8_hhvv_lowpass_impl);

// 16-wide (C RV30_MC with SIZE == 16).
rv30_mc_funcs!(put_rv30_tpel16_mc10_c, avg_rv30_tpel16_mc10_c, tpel16_h_lowpass_impl, 12, 6);
rv30_mc_funcs!(put_rv30_tpel16_mc20_c, avg_rv30_tpel16_mc20_c, tpel16_h_lowpass_impl, 6, 12);
rv30_mc_funcs!(put_rv30_tpel16_mc01_c, avg_rv30_tpel16_mc01_c, tpel16_v_lowpass_impl, 12, 6);
rv30_mc_funcs!(put_rv30_tpel16_mc02_c, avg_rv30_tpel16_mc02_c, tpel16_v_lowpass_impl, 6, 12);
rv30_mc_funcs!(put_rv30_tpel16_mc11_c, avg_rv30_tpel16_mc11_c, tpel16_hv_lowpass_impl);
rv30_mc_funcs!(put_rv30_tpel16_mc12_c, avg_rv30_tpel16_mc12_c, tpel16_hvv_lowpass_impl);
rv30_mc_funcs!(put_rv30_tpel16_mc21_c, avg_rv30_tpel16_mc21_c, tpel16_hhv_lowpass_impl);
rv30_mc_funcs!(put_rv30_tpel16_mc22_c, avg_rv30_tpel16_mc22_c, tpel16_hhvv_lowpass_impl);

// ---------------------------------------------------------------- h264 qpel mc00

/// `copy_block8` (`h264qpel_template.c`): `h` rows of 8 bytes.
fn copy_block8(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    h: i32,
) {
    for y in 0..h {
        let d = dst_off + y as usize * dst_stride;
        let s = src_off + y as usize * src_stride;
        dst[d..d + 8].copy_from_slice(&src[s..s + 8]);
    }
}

/// `put_pixels8` (`pel_template.c`): copy 8x`h`.
fn put_pixels8(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
    h: i32,
) {
    copy_block8(dst, dst_off, stride, src, src_off, stride, h);
}

/// `avg_pixels8` (`pel_template.c`): per-byte rounded average, 8x`h`.
fn avg_pixels8(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
    h: i32,
) {
    for y in 0..h {
        let d = dst_off + y as usize * stride;
        let s = src_off + y as usize * stride;
        for x in 0..8 {
            let a = i32::from(dst[d + x]);
            let b = i32::from(src[s + x]);
            dst[d + x] = ((a + b + 1) >> 1) as u8;
        }
    }
}

/// `put_pixels16` (`pel_template.c`): copy 16x`h`.
fn put_pixels16(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
    h: i32,
) {
    put_pixels8(dst, dst_off, stride, src, src_off, h);
    put_pixels8(dst, dst_off + 8, stride, src, src_off + 8, h);
}

/// `avg_pixels16` (`pel_template.c`): per-byte rounded average, 16x`h`.
fn avg_pixels16(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    src: &[u8],
    src_off: usize,
    h: i32,
) {
    avg_pixels8(dst, dst_off, stride, src, src_off, h);
    avg_pixels8(dst, dst_off + 8, stride, src, src_off + 8, h);
}

/// `put_h264_qpel16_mc00_8_c` (C): copy 16x16.  Installed at
/// `put_pixels_tab[0][0]` by `ff_rv30dsp_init`.
pub fn put_h264_qpel16_mc00_8_c(
    dst: &mut [u8],
    dst_off: usize,
    stride: isize,
    src: &[u8],
    src_off: usize,
) {
    let stride = nonneg_stride(stride);
    put_pixels16(dst, dst_off, stride, src, src_off, 16);
}

/// `avg_h264_qpel16_mc00_8_c` (C): rounded-average copy 16x16.  Installed
/// at `avg_pixels_tab[0][0]`.
pub fn avg_h264_qpel16_mc00_8_c(
    dst: &mut [u8],
    dst_off: usize,
    stride: isize,
    src: &[u8],
    src_off: usize,
) {
    let stride = nonneg_stride(stride);
    avg_pixels16(dst, dst_off, stride, src, src_off, 16);
}

/// `put_h264_qpel8_mc00_8_c` (C): copy 8x8.  Installed at
/// `put_pixels_tab[1][0]`.
pub fn put_h264_qpel8_mc00_8_c(
    dst: &mut [u8],
    dst_off: usize,
    stride: isize,
    src: &[u8],
    src_off: usize,
) {
    let stride = nonneg_stride(stride);
    put_pixels8(dst, dst_off, stride, src, src_off, 8);
}

/// `avg_h264_qpel8_mc00_8_c` (C): rounded-average copy 8x8.  Installed at
/// `avg_pixels_tab[1][0]`.
pub fn avg_h264_qpel8_mc00_8_c(
    dst: &mut [u8],
    dst_off: usize,
    stride: isize,
    src: &[u8],
    src_off: usize,
) {
    let stride = nonneg_stride(stride);
    avg_pixels8(dst, dst_off, stride, src, src_off, 8);
}

// ---------------------------------------------------------------- chroma

/// `put_rv30_chroma_mc8_c`: 8-wide H.264 chroma MC (C
/// `put_h264_chroma_mc8_8_c` via `ff_h264chroma_init(&h264chroma, 8)`),
/// offset adapter over [`rustmpeg_codec_core::h264chroma::put_h264_chroma_mc8_8_c`].
/// Installed at `put_chroma_pixels_tab[0]`.
pub fn put_rv30_chroma_mc8_c(
    dst: &mut [u8],
    dst_off: usize,
    stride: isize,
    src: &[u8],
    src_off: usize,
    h: i32,
    x: i32,
    y: i32,
) {
    rustmpeg_codec_core::h264chroma::put_h264_chroma_mc8_8_c(
        &mut dst[dst_off..],
        &src[src_off..],
        stride,
        h,
        x,
        y,
    );
}

/// `avg_rv30_chroma_mc8_c`: 8-wide H.264 chroma MC, avg.  Installed at
/// `avg_chroma_pixels_tab[0]`.
pub fn avg_rv30_chroma_mc8_c(
    dst: &mut [u8],
    dst_off: usize,
    stride: isize,
    src: &[u8],
    src_off: usize,
    h: i32,
    x: i32,
    y: i32,
) {
    rustmpeg_codec_core::h264chroma::avg_h264_chroma_mc8_8_c(
        &mut dst[dst_off..],
        &src[src_off..],
        stride,
        h,
        x,
        y,
    );
}

/// `put_rv30_chroma_mc4_c`: 4-wide H.264 chroma MC.  Installed at
/// `put_chroma_pixels_tab[1]`.
pub fn put_rv30_chroma_mc4_c(
    dst: &mut [u8],
    dst_off: usize,
    stride: isize,
    src: &[u8],
    src_off: usize,
    h: i32,
    x: i32,
    y: i32,
) {
    rustmpeg_codec_core::h264chroma::put_h264_chroma_mc4_8_c(
        &mut dst[dst_off..],
        &src[src_off..],
        stride,
        h,
        x,
        y,
    );
}

/// `avg_rv30_chroma_mc4_c`: 4-wide H.264 chroma MC, avg.  Installed at
/// `avg_chroma_pixels_tab[1]`.
pub fn avg_rv30_chroma_mc4_c(
    dst: &mut [u8],
    dst_off: usize,
    stride: isize,
    src: &[u8],
    src_off: usize,
    h: i32,
    x: i32,
    y: i32,
) {
    rustmpeg_codec_core::h264chroma::avg_h264_chroma_mc4_8_c(
        &mut dst[dst_off..],
        &src[src_off..],
        stride,
        h,
        x,
        y,
    );
}

// ---------------------------------------------------------------- context

/// `qpel_mc_func` (`qpeldsp.h`): `(dst, dst_off, stride, src, src_off)`.
pub type QpelMcFunc = fn(&mut [u8], usize, isize, &[u8], usize);

/// `h264_chroma_mc_func` (`h264chroma.h`):
/// `(dst, dst_off, stride, src, src_off, h, x, y)`.
pub type Rv30ChromaMcFunc = fn(&mut [u8], usize, isize, &[u8], usize, i32, i32, i32);

/// The subset of `RV34DSPContext` (`rv34dsp.h`) that `ff_rv30dsp_init`
/// populates: the two pixel tables and the two chroma tables.  The IDCT
/// fields (`rv34_inv_transform*`, `rv34_idct_add*`, owned by
/// `libavcodec/rv34dsp.c`) and the `rv40_weight_pixels_tab` /
/// `rv40_*_loop_filter` fields are not touched by `ff_rv30dsp_init` and
/// are not part of this struct (see the module docs).
#[derive(Clone, Copy)]
pub struct Rv30DspContext {
    /// `[size 0=16, 1=8][mode 0..16]` (`put_pixels_tab`).
    pub put_pixels_tab: [[QpelMcFunc; 16]; 2],
    /// `[size 0=16, 1=8][mode 0..16]` (`avg_pixels_tab`).
    pub avg_pixels_tab: [[QpelMcFunc; 16]; 2],
    /// `[0=8-wide, 1=4-wide]` (`put_chroma_pixels_tab`).
    pub put_chroma_pixels_tab: [Rv30ChromaMcFunc; 2],
    /// `[0=8-wide, 1=4-wide]` (`avg_chroma_pixels_tab`).
    pub avg_chroma_pixels_tab: [Rv30ChromaMcFunc; 2],
}

impl Default for Rv30DspContext {
    fn default() -> Self {
        let mut c = Self {
            put_pixels_tab: [[put_rv30_tpel8_mc10_c; 16]; 2],
            avg_pixels_tab: [[avg_rv30_tpel8_mc10_c; 16]; 2],
            put_chroma_pixels_tab: [put_rv30_chroma_mc8_c; 2],
            avg_chroma_pixels_tab: [avg_rv30_chroma_mc8_c; 2],
        };
        ff_rv30dsp_init(&mut c);
        c
    }
}

/// `ff_rv30dsp_init` (C paths only).
///
/// Upstream also calls `ff_rv34dsp_init(c)` first (the four IDCT slots,
/// see [`crate::rv34dsp::ff_rv34dsp_init`]) and `ff_h264chroma_init` /
/// `ff_h264qpel_init` with `bit_depth == 8`; the latter two are
/// reproduced here by the `put/avg_h264_qpel{8,16}_mc00_8_c` kernels
/// (table entry 0) and the `put/avg_rv30_chroma_mc{8,4}_c` adapters
/// (chroma entries 0/1), the former is out of scope (see
/// [`Rv30DspContext`]).
pub fn ff_rv30dsp_init(c: &mut Rv30DspContext) {
    // H.264 qpel entry 0 (mc00 copies), 16-wide then 8-wide.
    c.put_pixels_tab[0][0] = put_h264_qpel16_mc00_8_c;
    c.avg_pixels_tab[0][0] = avg_h264_qpel16_mc00_8_c;
    c.put_pixels_tab[1][0] = put_h264_qpel8_mc00_8_c;
    c.avg_pixels_tab[1][0] = avg_h264_qpel8_mc00_8_c;

    // RV30 third-pel entries, 16-wide.
    c.put_pixels_tab[0][1] = put_rv30_tpel16_mc10_c;
    c.put_pixels_tab[0][2] = put_rv30_tpel16_mc20_c;
    c.put_pixels_tab[0][4] = put_rv30_tpel16_mc01_c;
    c.put_pixels_tab[0][5] = put_rv30_tpel16_mc11_c;
    c.put_pixels_tab[0][6] = put_rv30_tpel16_mc21_c;
    c.put_pixels_tab[0][8] = put_rv30_tpel16_mc02_c;
    c.put_pixels_tab[0][9] = put_rv30_tpel16_mc12_c;
    c.put_pixels_tab[0][10] = put_rv30_tpel16_mc22_c;
    c.avg_pixels_tab[0][1] = avg_rv30_tpel16_mc10_c;
    c.avg_pixels_tab[0][2] = avg_rv30_tpel16_mc20_c;
    c.avg_pixels_tab[0][4] = avg_rv30_tpel16_mc01_c;
    c.avg_pixels_tab[0][5] = avg_rv30_tpel16_mc11_c;
    c.avg_pixels_tab[0][6] = avg_rv30_tpel16_mc21_c;
    c.avg_pixels_tab[0][8] = avg_rv30_tpel16_mc02_c;
    c.avg_pixels_tab[0][9] = avg_rv30_tpel16_mc12_c;
    c.avg_pixels_tab[0][10] = avg_rv30_tpel16_mc22_c;

    // RV30 third-pel entries, 8-wide.
    c.put_pixels_tab[1][1] = put_rv30_tpel8_mc10_c;
    c.put_pixels_tab[1][2] = put_rv30_tpel8_mc20_c;
    c.put_pixels_tab[1][4] = put_rv30_tpel8_mc01_c;
    c.put_pixels_tab[1][5] = put_rv30_tpel8_mc11_c;
    c.put_pixels_tab[1][6] = put_rv30_tpel8_mc21_c;
    c.put_pixels_tab[1][8] = put_rv30_tpel8_mc02_c;
    c.put_pixels_tab[1][9] = put_rv30_tpel8_mc12_c;
    c.put_pixels_tab[1][10] = put_rv30_tpel8_mc22_c;
    c.avg_pixels_tab[1][1] = avg_rv30_tpel8_mc10_c;
    c.avg_pixels_tab[1][2] = avg_rv30_tpel8_mc20_c;
    c.avg_pixels_tab[1][4] = avg_rv30_tpel8_mc01_c;
    c.avg_pixels_tab[1][5] = avg_rv30_tpel8_mc11_c;
    c.avg_pixels_tab[1][6] = avg_rv30_tpel8_mc21_c;
    c.avg_pixels_tab[1][8] = avg_rv30_tpel8_mc02_c;
    c.avg_pixels_tab[1][9] = avg_rv30_tpel8_mc12_c;
    c.avg_pixels_tab[1][10] = avg_rv30_tpel8_mc22_c;

    // H.264 chroma entries (8-wide, 4-wide).
    c.put_chroma_pixels_tab[0] = put_rv30_chroma_mc8_c;
    c.put_chroma_pixels_tab[1] = put_rv30_chroma_mc4_c;
    c.avg_chroma_pixels_tab[0] = avg_rv30_chroma_mc8_c;
    c.avg_chroma_pixels_tab[1] = avg_rv30_chroma_mc4_c;
}

// ---------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(buf: &mut [u8], seed: u32) {
        let mut s = seed;
        for b in buf.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (s >> 24) as u8;
        }
    }

    /// Every 1-D/2-D lowpass preserves a constant field.  The 1-D tap
    /// weights are `[-1, C1, C2, -1]` normalised by `>> 4`, so a constant
    /// field is preserved only when `C1 + C2 == 18` - i.e. the two
    /// coefficient sets the C `RV30_MC` macro actually uses, `(12,6)` and
    /// `(6,12)`.  (The 2-D filters normalise by `>> 8` with weights
    /// summing to 256, so they preserve constants unconditionally.)  `avg`
    /// with a zeroed destination is `(c+1)>>1`, not `c` - the constant
    /// KAT is therefore `put`-only; `avg` is exercised by `kat_avg_self`.
    #[test]
    fn kat_constant_source_is_constant() {
        let mut src = [0u8; 1024];
        fill(&mut src, 1);
        src.fill(100);
        for &(c1, c2) in &[(12, 6), (6, 12)] {
            let mut dst = [0u8; 1024];
            put_rv30_tpel8_h_lowpass(&mut dst, 0, 8, &src, 1, 8, c1, c2);
            assert!(dst[..64].iter().all(|&b| b == 100), "h ({c1},{c2})");
            let mut dst = [0u8; 1024];
            put_rv30_tpel8_v_lowpass(&mut dst, 0, 8, &src, 8, 8, c1, c2);
            assert!(dst[..64].iter().all(|&b| b == 100), "v ({c1},{c2})");
            let mut dst = [0u8; 1024];
            put_rv30_tpel16_h_lowpass(&mut dst, 0, 16, &src, 17, 16, c1, c2);
            assert!(dst[..256].iter().all(|&b| b == 100), "16h ({c1},{c2})");
            let mut dst = [0u8; 1024];
            put_rv30_tpel16_v_lowpass(&mut dst, 0, 16, &src, 17 * 16, 16, c1, c2);
            assert!(dst[..256].iter().all(|&b| b == 100), "16v ({c1},{c2})");
        }
        for dir in 0..4 {
            let mut dst = [0u8; 1024];
            match dir {
                0 => put_rv30_tpel8_hv_lowpass(&mut dst, 0, 8, &src, 9, 8),
                1 => put_rv30_tpel8_hhv_lowpass(&mut dst, 0, 8, &src, 9, 8),
                2 => put_rv30_tpel8_hvv_lowpass(&mut dst, 0, 8, &src, 9, 8),
                _ => put_rv30_tpel8_hhvv_lowpass(&mut dst, 0, 8, &src, 0, 8),
            }
            assert!(dst[..64].iter().all(|&b| b == 100), "2d {dir}");
        }
        for dir in 0..4 {
            let mut dst = [0u8; 1024];
            match dir {
                0 => put_rv30_tpel16_hv_lowpass(&mut dst, 0, 16, &src, 17, 16),
                1 => put_rv30_tpel16_hhv_lowpass(&mut dst, 0, 16, &src, 17, 16),
                2 => put_rv30_tpel16_hvv_lowpass(&mut dst, 0, 16, &src, 17, 16),
                _ => put_rv30_tpel16_hhvv_lowpass(&mut dst, 0, 16, &src, 0, 16),
            }
            assert!(dst[..256].iter().all(|&b| b == 100), "16 2d {dir}");
        }
    }

    /// `avg(a, a) = a` for every kernel: running `avg` over the `put`
    /// output reproduces it (the filter kernels are not copies, so the
    /// reference is the `put` output, not the source).
    #[test]
    fn kat_avg_self() {
        let mut src = [0u8; 1024];
        fill(&mut src, 3);
        let mut dst = [0u8; 1024];
        put_rv30_tpel8_mc11_c(&mut dst, 0, 8, &src, 9);
        let reference = dst;
        avg_rv30_tpel8_mc11_c(&mut dst, 0, 8, &src, 9);
        assert_eq!(&dst[..64], &reference[..64]);
        let mut dst = [0u8; 1024];
        put_rv30_tpel16_mc22_c(&mut dst, 0, 16, &src, 0);
        let reference = dst;
        avg_rv30_tpel16_mc22_c(&mut dst, 0, 16, &src, 0);
        assert_eq!(&dst[..256], &reference[..256]);
        let mut dst = [0u8; 1024];
        put_rv30_tpel8_mc10_c(&mut dst, 0, 8, &src, 1);
        let reference = dst;
        avg_rv30_tpel8_mc10_c(&mut dst, 0, 8, &src, 1);
        assert_eq!(&dst[..64], &reference[..64]);
    }

    /// The H.264 `mc00` entry-0 kernels are exact copies (put) and
    /// self-averages (avg).
    #[test]
    fn h264_mc00_copy_and_self_avg() {
        let mut src = [0u8; 1024];
        fill(&mut src, 4);
        let mut dst = [0u8; 1024];
        put_h264_qpel16_mc00_8_c(&mut dst, 0, 16, &src, 0);
        assert_eq!(&dst[..256], &src[..256]);
        avg_h264_qpel16_mc00_8_c(&mut dst, 0, 16, &src, 0);
        assert_eq!(&dst[..256], &src[..256]);
        let mut dst = [0u8; 1024];
        put_h264_qpel8_mc00_8_c(&mut dst, 0, 8, &src, 0);
        assert_eq!(&dst[..64], &src[..64]);
        avg_h264_qpel8_mc00_8_c(&mut dst, 0, 8, &src, 0);
        assert_eq!(&dst[..64], &src[..64]);
    }

    /// The chroma adapters: `x = y = 0` is an exact copy (put) and a
    /// self-average (avg); the 4-wide and 8-wide paths agree on the
    /// shared 4x4 corner.  The copy tests use `stride == width` so the
    /// written block is contiguous.
    #[test]
    fn chroma_adapter_copy_and_self_avg() {
        let mut src = [0u8; 1024];
        fill(&mut src, 5);
        let mut dst = [0xAAu8; 1024];
        put_rv30_chroma_mc8_c(&mut dst, 0, 8, &src, 0, 8, 0, 0);
        assert_eq!(&dst[..64], &src[..64]);
        avg_rv30_chroma_mc8_c(&mut dst, 0, 8, &src, 0, 8, 0, 0);
        assert_eq!(&dst[..64], &src[..64]);
        let mut dst = [0xAAu8; 1024];
        put_rv30_chroma_mc4_c(&mut dst, 0, 4, &src, 0, 4, 0, 0);
        assert_eq!(&dst[..16], &src[..16]);
        // 4-wide result equals the top-left 4 columns of the 8-wide result
        // (same stride, so both read the same source pixels).
        let mut d8 = [0u8; 1024];
        let mut d4 = [0u8; 1024];
        put_rv30_chroma_mc8_c(&mut d8, 0, 16, &src, 0, 8, 3, 5);
        put_rv30_chroma_mc4_c(&mut d4, 0, 16, &src, 0, 8, 3, 5);
        for row in 0..8 {
            assert_eq!(&d8[row * 16..row * 16 + 4], &d4[row * 16..row * 16 + 4]);
        }
    }

    /// `ff_rv30dsp_init` installs the C reference functions in every slot
    /// the C source assigns (and leaves the rest as the `Default`
    /// placeholder).
    #[test]
    fn context_installs_c_paths() {
        let mut c = Rv30DspContext::default();
        ff_rv30dsp_init(&mut c);
        let check = |got: QpelMcFunc, want: QpelMcFunc| {
            assert!(std::ptr::fn_addr_eq(got, want));
        };
        check(c.put_pixels_tab[0][0], put_h264_qpel16_mc00_8_c);
        check(c.avg_pixels_tab[0][0], avg_h264_qpel16_mc00_8_c);
        check(c.put_pixels_tab[1][0], put_h264_qpel8_mc00_8_c);
        check(c.avg_pixels_tab[1][0], avg_h264_qpel8_mc00_8_c);
        check(c.put_pixels_tab[0][1], put_rv30_tpel16_mc10_c);
        check(c.put_pixels_tab[0][2], put_rv30_tpel16_mc20_c);
        check(c.put_pixels_tab[0][4], put_rv30_tpel16_mc01_c);
        check(c.put_pixels_tab[0][5], put_rv30_tpel16_mc11_c);
        check(c.put_pixels_tab[0][6], put_rv30_tpel16_mc21_c);
        check(c.put_pixels_tab[0][8], put_rv30_tpel16_mc02_c);
        check(c.put_pixels_tab[0][9], put_rv30_tpel16_mc12_c);
        check(c.put_pixels_tab[0][10], put_rv30_tpel16_mc22_c);
        check(c.avg_pixels_tab[0][1], avg_rv30_tpel16_mc10_c);
        check(c.avg_pixels_tab[0][2], avg_rv30_tpel16_mc20_c);
        check(c.avg_pixels_tab[0][4], avg_rv30_tpel16_mc01_c);
        check(c.avg_pixels_tab[0][5], avg_rv30_tpel16_mc11_c);
        check(c.avg_pixels_tab[0][6], avg_rv30_tpel16_mc21_c);
        check(c.avg_pixels_tab[0][8], avg_rv30_tpel16_mc02_c);
        check(c.avg_pixels_tab[0][9], avg_rv30_tpel16_mc12_c);
        check(c.avg_pixels_tab[0][10], avg_rv30_tpel16_mc22_c);
        check(c.put_pixels_tab[1][1], put_rv30_tpel8_mc10_c);
        check(c.put_pixels_tab[1][2], put_rv30_tpel8_mc20_c);
        check(c.put_pixels_tab[1][4], put_rv30_tpel8_mc01_c);
        check(c.put_pixels_tab[1][5], put_rv30_tpel8_mc11_c);
        check(c.put_pixels_tab[1][6], put_rv30_tpel8_mc21_c);
        check(c.put_pixels_tab[1][8], put_rv30_tpel8_mc02_c);
        check(c.put_pixels_tab[1][9], put_rv30_tpel8_mc12_c);
        check(c.put_pixels_tab[1][10], put_rv30_tpel8_mc22_c);
        check(c.avg_pixels_tab[1][1], avg_rv30_tpel8_mc10_c);
        check(c.avg_pixels_tab[1][2], avg_rv30_tpel8_mc20_c);
        check(c.avg_pixels_tab[1][4], avg_rv30_tpel8_mc01_c);
        check(c.avg_pixels_tab[1][5], avg_rv30_tpel8_mc11_c);
        check(c.avg_pixels_tab[1][6], avg_rv30_tpel8_mc21_c);
        check(c.avg_pixels_tab[1][8], avg_rv30_tpel8_mc02_c);
        check(c.avg_pixels_tab[1][9], avg_rv30_tpel8_mc12_c);
        check(c.avg_pixels_tab[1][10], avg_rv30_tpel8_mc22_c);
        let check_chroma = |got: Rv30ChromaMcFunc, want: Rv30ChromaMcFunc| {
            assert!(std::ptr::fn_addr_eq(got, want));
        };
        check_chroma(c.put_chroma_pixels_tab[0], put_rv30_chroma_mc8_c);
        check_chroma(c.put_chroma_pixels_tab[1], put_rv30_chroma_mc4_c);
        check_chroma(c.avg_chroma_pixels_tab[0], avg_rv30_chroma_mc8_c);
        check_chroma(c.avg_chroma_pixels_tab[1], avg_rv30_chroma_mc4_c);
    }

    /// Every assigned context slot is callable on a small buffer (catches
    /// stray writes / panics through the function-pointer tables).
    #[test]
    fn context_tables_are_callable() {
        let c = Rv30DspContext::default();
        let mut src = [0u8; 2048];
        fill(&mut src, 6);
        let mut dst = [0u8; 2048];
        for size in 0..2 {
            let stride: usize = if size == 0 { 16 } else { 8 };
            for mode in [0usize, 1, 2, 4, 5, 6, 8, 9, 10] {
                let src_off = 2 * stride + 2;
                c.put_pixels_tab[size][mode](&mut dst, 0, stride as isize, &src, src_off);
                c.avg_pixels_tab[size][mode](&mut dst, 0, stride as isize, &src, src_off);
            }
        }
        for tab in 0..2 {
            let (w, h) = if tab == 0 { (16, 8) } else { (8, 4) };
            for &(x, y) in &[(0i32, 0i32), (3, 5), (7, 7), (2, 6)] {
                c.put_chroma_pixels_tab[tab](&mut dst, 0, w as isize, &src, w + 2, h, x, y);
                c.avg_chroma_pixels_tab[tab](&mut dst, 0, w as isize, &src, w + 2, h, x, y);
            }
        }
    }

    /// Independent `i64` reference for the six 8-wide lowpass directions
    /// (coefficient matrices, no shared code with the port) cross-checked
    /// against the port over random buffers, both `put` and `avg`.
    #[test]
    fn reference_crosscheck_lowpass() {
        // Tap coefficient matrices (rows x cols), C order.
        const HV: [[i64; 4]; 4] = [
            [1, -12, -6, 1],
            [-12, 144, 72, -12],
            [-6, 72, 36, -6],
            [1, -12, -6, 1],
        ];
        const HHV: [[i64; 4]; 4] = [
            [1, -6, -12, 1],
            [-12, 72, 144, -12],
            [-6, 36, 72, -6],
            [1, -6, -12, 1],
        ];
        const HVV: [[i64; 4]; 4] = [
            [1, -12, -6, 1],
            [-6, 72, 36, -6],
            [-12, 144, 72, -12],
            [1, -12, -6, 1],
        ];
        const HHVV: [[i64; 3]; 3] = [[36, 54, 6], [54, 81, 9], [6, 9, 1]];

        // `base` is added to every source read so the negative tap offsets
        // (the `-1` row/column) stay in bounds; the caller passes the
        // offset of the block inside `src`.
        fn ref_1d(
            dst: &mut [u8],
            ds: usize,
            src: &[u8],
            ss: usize,
            base: usize,
            c1: i64,
            c2: i64,
            avg: bool,
            vertical: bool,
        ) {
            for j in 0..8 {
                for k in 0..8 {
                    let (r, col) = if vertical { (k, j) } else { (j, k) };
                    let taps = [-1i64, c1, c2, -1];
                    let mut sum = 0i64;
                    for (t, &w) in taps.iter().enumerate() {
                        let off = if vertical {
                            (r as i64 + t as i64 - 1) * ss as i64 + col as i64
                        } else {
                            r as i64 * ss as i64 + col as i64 + t as i64 - 1
                        };
                        sum += w * i64::from(src[(off + base as i64) as usize]);
                    }
                    let val = (sum + 8) >> 4;
                    let val = val.clamp(0, 255);
                    let d = r * ds + col;
                    dst[d] = if avg {
                        (((i64::from(dst[d])) + val + 1) >> 1) as u8
                    } else {
                        val as u8
                    };
                }
            }
        }

        fn ref_2d(
            dst: &mut [u8],
            ds: usize,
            src: &[u8],
            ss: usize,
            base: usize,
            avg: bool,
            mat: &[[i64; 4]; 4],
            row0: i64,
            col0: i64,
        ) {
            for j in 0..8 {
                for i in 0..8 {
                    let mut sum = 0i64;
                    for (r, row) in mat.iter().enumerate() {
                        for (c, &w) in row.iter().enumerate() {
                            let off = (j as i64 + row0 + r as i64) * ss as i64
                                + i as i64
                                + col0
                                + c as i64;
                            sum += w * i64::from(src[(off + base as i64) as usize]);
                        }
                    }
                    let val = ((sum + 128) >> 8).clamp(0, 255);
                    let d = j * ds + i;
                    dst[d] = if avg {
                        (((i64::from(dst[d])) + val + 1) >> 1) as u8
                    } else {
                        val as u8
                    };
                }
            }
        }

        let mut src = [0u8; 1024];
        fill(&mut src, 7);
        for &avg in &[false, true] {
            for &(c1, c2) in &[(12i64, 6i64), (6, 12), (20, 20), (32, 32)] {
                let mut want = [0x55u8; 1024];
                ref_1d(&mut want, 8, &src, 8, 1, c1, c2, avg, false);
                let mut got = [0x55u8; 1024];
                if avg {
                    avg_rv30_tpel8_h_lowpass(&mut got, 0, 8, &src, 1, 8, c1 as i32, c2 as i32);
                } else {
                    put_rv30_tpel8_h_lowpass(&mut got, 0, 8, &src, 1, 8, c1 as i32, c2 as i32);
                }
                assert_eq!(&got[..64], &want[..64], "h avg={avg} ({c1},{c2})");
                let mut want = [0x55u8; 1024];
                ref_1d(&mut want, 8, &src, 8, 8, c1, c2, avg, true);
                let mut got = [0x55u8; 1024];
                if avg {
                    avg_rv30_tpel8_v_lowpass(&mut got, 0, 8, &src, 8, 8, c1 as i32, c2 as i32);
                } else {
                    put_rv30_tpel8_v_lowpass(&mut got, 0, 8, &src, 8, 8, c1 as i32, c2 as i32);
                }
                assert_eq!(&got[..64], &want[..64], "v avg={avg} ({c1},{c2})");
            }
            let mut want = [0x55u8; 1024];
            let mut got = [0x55u8; 1024];
            ref_2d(&mut want, 8, &src, 8, 9, avg, &HV, -1, -1);
            if avg {
                avg_rv30_tpel8_hv_lowpass(&mut got, 0, 8, &src, 9, 8);
            } else {
                put_rv30_tpel8_hv_lowpass(&mut got, 0, 8, &src, 9, 8);
            }
            assert_eq!(&got[..64], &want[..64], "hv avg={avg}");
            let mut want = [0x55u8; 1024];
            let mut got = [0x55u8; 1024];
            ref_2d(&mut want, 8, &src, 8, 9, avg, &HHV, -1, -1);
            if avg {
                avg_rv30_tpel8_hhv_lowpass(&mut got, 0, 8, &src, 9, 8);
            } else {
                put_rv30_tpel8_hhv_lowpass(&mut got, 0, 8, &src, 9, 8);
            }
            assert_eq!(&got[..64], &want[..64], "hhv avg={avg}");
            let mut want = [0x55u8; 1024];
            let mut got = [0x55u8; 1024];
            ref_2d(&mut want, 8, &src, 8, 9, avg, &HVV, -1, -1);
            if avg {
                avg_rv30_tpel8_hvv_lowpass(&mut got, 0, 8, &src, 9, 8);
            } else {
                put_rv30_tpel8_hvv_lowpass(&mut got, 0, 8, &src, 9, 8);
            }
            assert_eq!(&got[..64], &want[..64], "hvv avg={avg}");
            // hhvv: 3x3 matrix, rows/cols 0..=2.
            let mut want = [0x55u8; 1024];
            for j in 0..8 {
                for i in 0..8 {
                    let mut sum = 0i64;
                    for (r, row) in HHVV.iter().enumerate() {
                        for (c, &w) in row.iter().enumerate() {
                            sum += w * i64::from(src[(j + r) * 8 + i + c]);
                        }
                    }
                    let val = ((sum + 128) >> 8).clamp(0, 255);
                    want[j * 8 + i] = if avg {
                        (((0x55i64) + val + 1) >> 1) as u8
                    } else {
                        val as u8
                    };
                }
            }
            let mut got = [0x55u8; 1024];
            if avg {
                avg_rv30_tpel8_hhvv_lowpass(&mut got, 0, 8, &src, 0, 8);
            } else {
                put_rv30_tpel8_hhvv_lowpass(&mut got, 0, 8, &src, 0, 8);
            }
            assert_eq!(&got[..64], &want[..64], "hhvv avg={avg}");
        }
    }
}
