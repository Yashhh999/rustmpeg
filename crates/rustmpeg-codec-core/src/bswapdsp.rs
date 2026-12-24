//! `libavcodec/bswapdsp.c` + `libavcodec/bswapdsp.h` - literal port of the
//! FFmpeg release/9.1 byte-swap DSP context and its pure-C fallbacks.
//!
//! # Coverage
//!
//! * [`BswapDSPContext`] with the two C callbacks (`bswap_buf`,
//!   `bswap16_buf`) and their [`BswapBufFn`] / [`Bswap16BufFn`] types.
//! * [`ff_bswapdsp_init`]: default function assignments.
//! * [`bswap_buf`] and [`bswap16_buf`]: byte-order reversal of `u32` /
//!   `u16` buffers, identical to `av_bswap32` / `av_bswap16` in
//!   `libavutil/bswap.h`.
//! * [`bswap_buf_in_place`] and [`bswap16_buf_in_place`]: safe-Rust helpers
//!   for the common C idiom `bswap_buf((uint32_t*)buf, (uint32_t*)buf, w)`
//!   where source and destination alias.
//!
//! # Mapping onto the local model
//!
//! C takes raw pointers (`uint32_t *dst, const uint32_t *src, int w`); the
//! Rust callbacks take `&mut [u32]` and `&[u32]` with the same element
//! count semantics. Because Rust forbids mutable/immutable borrows of the
//! same buffer at once, aliasing (in-place) calls use the dedicated
//! `*_in_place` helpers.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_bswapdsp_init_{riscv,x86}` overrides are
//!   not ported (SIMD kernels belong to `rustmpeg-simd`). `ff_bswapdsp_init`
//!   installs the C reference functions, which are bit-exact with the asm
//!   kernels for all valid inputs.
//! * C's `bswap16_buf` is a `while (len--)` loop; a negative `len` is
//!   undefined behaviour there. The Rust port requires `len >= 0` and performs
//!   no iterations for `len <= 0`.
//! * No bounds checking in C; the Rust callbacks panic if the destination or
//!   source slice is shorter than `w` / `len` elements.
//!
//! # Traps
//!
//! * `bswap_buf`'s output for `w == 0` is empty (nothing written, including
//!   the destination sentinel).
//! * `av_bswap32` / `av_bswap16` are unconditional byte swaps regardless of
//!   host endianness, so this is *not* a host-endian conversion: on a
//!   little-endian host it converts little-endian data to big-endian data.

/// `bswap_buf` callback type.
pub type BswapBufFn = fn(&mut [u32], &[u32], i32);
/// `bswap16_buf` callback type.
pub type Bswap16BufFn = fn(&mut [u16], &[u16], i32);

/// `BswapDSPContext` (`bswapdsp.h`).
#[derive(Clone, Copy)]
pub struct BswapDSPContext {
    /// `bswap_buf(uint32_t *dst, const uint32_t *src, int w)`.
    pub bswap_buf: BswapBufFn,
    /// `bswap16_buf(uint16_t *dst, const uint16_t *src, int len)`.
    pub bswap16_buf: Bswap16BufFn,
}

impl Default for BswapDSPContext {
    fn default() -> Self {
        Self {
            bswap_buf,
            bswap16_buf,
        }
    }
}

/// `static void bswap_buf(uint32_t *dst, const uint32_t *src, int w)`.
pub fn bswap_buf(dst: &mut [u32], src: &[u32], w: i32) {
    for i in 0..w {
        let i = i as usize;
        dst[i] = src[i].swap_bytes();
    }
}

/// `static void bswap16_buf(uint16_t *dst, const uint16_t *src, int len)`.
pub fn bswap16_buf(dst: &mut [u16], src: &[u16], len: i32) {
    for i in 0..len {
        let i = i as usize;
        dst[i] = src[i].swap_bytes();
    }
}

/// In-place equivalent of C's `bswap_buf(buf, buf, w)`.
pub fn bswap_buf_in_place(buf: &mut [u32], w: i32) {
    for i in 0..w {
        let i = i as usize;
        buf[i] = buf[i].swap_bytes();
    }
}

/// In-place equivalent of C's `bswap16_buf(buf, buf, len)`.
pub fn bswap16_buf_in_place(buf: &mut [u16], len: i32) {
    for i in 0..len {
        let i = i as usize;
        buf[i] = buf[i].swap_bytes();
    }
}

/// `av_cold void ff_bswapdsp_init(BswapDSPContext *c)`.
pub fn ff_bswapdsp_init(c: &mut BswapDSPContext) {
    c.bswap_buf = bswap_buf;
    c.bswap16_buf = bswap16_buf;
}
