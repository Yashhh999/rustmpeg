//! `libavcodec/videodsp.c` + `libavcodec/videodsp.h` +
//! `libavcodec/videodsp_template.c` + `libavcodec/bit_depth_template.c`
//! (the parts used by `emulated_edge_mc`) - literal port of the FFmpeg
//! release/9.1 core video DSP helpers.
//!
//! # Coverage
//!
//! * [`VideoDSPContext`] with the two C callbacks (`emulated_edge_mc`,
//!   `prefetch`) and the [`EmulatedEdgeMcFn`] / [`PrefetchFn`] types.
//! * [`ff_videodsp_init`]: installs `just_return` for `prefetch` and selects
//!   `emulated_edge_mc_8` when `bpc <= 8`, else `emulated_edge_mc_16`.
//! * [`emulated_edge_mc_8`] and [`emulated_edge_mc_16`]: the two
//!   `BIT_DEPTH` instantiations of `emulated_edge_mc` from
//!   `videodsp_template.c` (8-bit `uint8_t` pixels and 16-bit `uint16_t`
//!   pixels).
//! * [`just_return`]: the no-op `prefetch` fallback.
//!
//! # Mapping onto the local model
//!
//! In C the source pointer is the *block origin* (`picture + src_y *
//! linesize + src_x * sizeof(pixel)`), which may point outside the picture
//! and is shifted back into the picture by pointer arithmetic before any
//! load. A safe Rust slice cannot point outside its allocation, so
//! [`emulated_edge_mc_8`] / [`emulated_edge_mc_16`] take `src` covering the
//! picture starting at `(0, 0)` and `dst` covering the destination block
//! starting at `(0, 0)`; `src_x` / `src_y` are the (possibly negative or
//! out-of-range) block coordinates relative to the picture origin.
//!
//! `buf_linesize` and `src_linesize` are byte strides (`ptrdiff_t`), exactly
//! as in C. For 16-bit pixels `block_w`, `src_x` and `w` are still in
//! pixels, and `dst`/`src` offsets are multiplied by 2 bytes
//! (`sizeof(uint16_t)`) like the C template's `sizeof(pixel)`.
//!
//! The C implementation adjusts the source pointer and then copies the
//! overlapping rows/columns. The Rust port computes the same clamped
//! row/column for each destination sample, which is algebraically identical
//! to the C copy-and-replicate loops:
//! `src_row = clamp(src_y + y, 0, h - 1)`,
//! `src_col = clamp(src_x + x, 0, w - 1)`.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_videodsp_init_{aarch64,arm,loongarch,
//!   mips,ppc,riscv,x86}` overrides are not ported (SIMD kernels belong to
//!   `rustmpeg-simd`). `ff_videodsp_init` installs the C reference
//!   functions, which are bit-exact with the asm kernels for all valid
//!   inputs.
//! * C takes `ptrdiff_t` line sizes and can work with a pointer to the last
//!   row of a buffer (negative stride). Safe Rust slices cannot address
//!   memory before their start, so only non-negative row offsets are
//!   supported; a negative row offset panics with a clear message.
//! * C's `av_assert2(block_w * sizeof(pixel) <= FFABS(buf_linesize))` is
//!   disabled in default (`ASSERT_LEVEL == 0`) builds; this port keeps it
//!   only as `debug_assert!` in the C-condition form (non-negative strides).
//! * No bounds checking in C; the Rust functions panic if `dst` or `src` is
//!   too short for the requested block/picture.
//!
//! # Traps
//!
//! * The early return checks only `!w || !h` (i.e. `w == 0 || h == 0`);
//!   `block_w` and `block_h` are expected to be positive. In that case the
//!   destination buffer is left completely untouched.
//! * The C condition is `bpc <= 8`: negative, zero and 8 select the 8-bit
//!   path, and only values `>= 9` (e.g. 9, 10, 12, 16, 17, 32) select the
//!   16-bit path.
//! * For `emulated_edge_mc_16` the stride is in **bytes**, not pixels; the
//!   destination slice offsets are byte offsets.
//! * `prefetch` (`just_return`) does nothing at all; on x86 asm builds
//!   FFmpeg replaces it with `prefetch_*` instructions, which have no
//!   architecturally visible effect.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

/// `emulated_edge_mc` callback type.
pub type EmulatedEdgeMcFn = fn(
    &mut [u8],
    &[u8],
    isize,
    isize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
);

/// `prefetch` callback type.
pub type PrefetchFn = fn(&[u8], isize, i32);

/// `VideoDSPContext` (`videodsp.h`).
#[derive(Clone, Copy)]
pub struct VideoDSPContext {
    /// `emulated_edge_mc`.
    pub emulated_edge_mc: EmulatedEdgeMcFn,
    /// `prefetch`.
    pub prefetch: PrefetchFn,
}

impl Default for VideoDSPContext {
    fn default() -> Self {
        Self {
            emulated_edge_mc: emulated_edge_mc_8,
            prefetch: just_return,
        }
    }
}

/// `static void just_return(const uint8_t *buf, ptrdiff_t stride, int h)`.
///
/// The no-op `prefetch` fallback; it never reads or writes `buf`.
pub fn just_return(_buf: &[u8], _stride: isize, _h: i32) {}

#[inline]
fn row_offset(row: i64, stride: isize) -> usize {
    let off = row * stride as i64;
    assert!(
        off >= 0,
        "negative linesize row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

fn emulated_edge_mc_impl(
    dst: &mut [u8],
    src: &[u8],
    buf_linesize: isize,
    src_linesize: isize,
    block_w: i32,
    block_h: i32,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
    pixel_size: usize,
) {
    if w == 0 || h == 0 {
        return;
    }

    // av_assert2(block_w * sizeof(pixel) <= FFABS(buf_linesize));
    debug_assert!(
        block_w as isize * pixel_size as isize <= buf_linesize.abs()
    );

    let mut sx = src_x;
    let mut sy = src_y;

    if sy >= h {
        sy = h - 1;
    } else if sy <= -block_h {
        sy = 1 - block_h;
    }
    if sx >= w {
        sx = w - 1;
    } else if sx <= -block_w {
        sx = 1 - block_w;
    }

    let start_y = (-sy).max(0);
    let start_x = (-sx).max(0);
    let end_y = block_h.min(h - sy);
    let end_x = block_w.min(w - sx);

    // av_assert2(start_y < end_y && block_h);
    // av_assert2(start_x < end_x && block_w);
    debug_assert!(start_y < end_y && block_h != 0);
    debug_assert!(start_x < end_x && block_w != 0);

    for y in 0..block_h {
        let src_row = if y < start_y {
            0
        } else if y < end_y {
            sy + y
        } else {
            h - 1
        };
        let dst_off = row_offset(y as i64, buf_linesize);
        let src_row_off = row_offset(src_row as i64, src_linesize);
        for x in 0..block_w {
            let src_col = if x < start_x {
                0
            } else if x < end_x {
                sx + x
            } else {
                w - 1
            };
            let s = src_row_off + src_col as usize * pixel_size;
            let d = dst_off + x as usize * pixel_size;
            dst[d..d + pixel_size].copy_from_slice(&src[s..s + pixel_size]);
        }
    }
}

/// `static void emulated_edge_mc_8(uint8_t *buf, const uint8_t *src,
/// ptrdiff_t buf_linesize, ptrdiff_t src_linesize, int block_w, int block_h,
/// int src_x, int src_y, int w, int h)`.
///
/// `src` covers the `w` x `h` picture starting at its origin; `dst` covers
/// the `block_w` x `block_h` destination block. Strides are in bytes.
pub fn emulated_edge_mc_8(
    dst: &mut [u8],
    src: &[u8],
    buf_linesize: isize,
    src_linesize: isize,
    block_w: i32,
    block_h: i32,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
) {
    emulated_edge_mc_impl(
        dst,
        src,
        buf_linesize,
        src_linesize,
        block_w,
        block_h,
        src_x,
        src_y,
        w,
        h,
        1,
    );
}

/// `static void emulated_edge_mc_16(uint8_t *buf, const uint8_t *src,
/// ptrdiff_t buf_linesize, ptrdiff_t src_linesize, int block_w, int block_h,
/// int src_x, int src_y, int w, int h)`.
///
/// 16-bit (`uint16_t` pixels, native-endian, 2 bytes each) instantiation of
/// `emulated_edge_mc`. `src_x`, `src_y`, `block_w`, `block_h`, `w`, `h` are
/// in pixels; `buf_linesize` and `src_linesize` are in **bytes**, exactly as
/// in the C template.
pub fn emulated_edge_mc_16(
    dst: &mut [u8],
    src: &[u8],
    buf_linesize: isize,
    src_linesize: isize,
    block_w: i32,
    block_h: i32,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
) {
    emulated_edge_mc_impl(
        dst,
        src,
        buf_linesize,
        src_linesize,
        block_w,
        block_h,
        src_x,
        src_y,
        w,
        h,
        2,
    );
}

/// `av_cold void ff_videodsp_init(VideoDSPContext *ctx, int bpc)`.
pub fn ff_videodsp_init(ctx: &mut VideoDSPContext, bpc: i32) {
    ctx.prefetch = just_return;
    if bpc <= 8 {
        ctx.emulated_edge_mc = emulated_edge_mc_8;
    } else {
        ctx.emulated_edge_mc = emulated_edge_mc_16;
    }
}
