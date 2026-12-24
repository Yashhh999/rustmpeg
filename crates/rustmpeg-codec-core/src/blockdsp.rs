//! `libavcodec/blockdsp.c` + `libavcodec/blockdsp.h` - literal port of the
//! FFmpeg release/9.1 block DSP context and its pure-C fallbacks.
//!
//! # Coverage
//!
//! * [`BlockDSPContext`] with the three C callbacks (`clear_block`,
//!   `clear_blocks`, `fill_block_tab[2]`) and the [`OpFillFunc`] typedef.
//! * [`ff_blockdsp_init`]: default function assignments
//!   (`fill_block_tab[0] = fill_block16_c`, `fill_block_tab[1] =
//!   fill_block8_c`).
//! * [`clear_block_c`], [`clear_blocks_c`], [`fill_block16_c`] and
//!   [`fill_block8_c`].
//!
//! # Mapping onto the local model
//!
//! C's `clear_block(int16_t *)` / `clear_blocks(int16_t *)` clear 64 / 384
//! `int16_t` elements; the Rust functions take `&mut [i16]` and clear
//! exactly the same prefix (panicking on a shorter slice instead of writing
//! out of bounds).
//!
//! C's `op_fill_func` takes a raw `uint8_t *block` plus a byte
//! `ptrdiff_t line_size`. The Rust [`OpFillFunc`] takes `&mut [u8]` and the
//! same `isize` byte stride; row `i` starts at `i * line_size` bytes into
//! the slice.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_blockdsp_init_{arm,ppc,riscv,x86,mips}`
//!   overrides are not ported (SIMD kernels belong to `rustmpeg-simd` /
//!   the architecture layer). `ff_blockdsp_init` installs the C reference
//!   functions, which are bit-exact with the asm kernels for all valid
//!   inputs.
//! * C takes `ptrdiff_t line_size` and allows negative strides when the
//!   pointer points to the last row of a larger buffer. A safe Rust slice
//!   cannot address memory before its start, so only non-negative row
//!   offsets are supported; a negative offset panics with a clear message.
//! * C does not bounds-check the block buffer; Rust panics if the slice is
//!   shorter than the rows it reads/writes.
//!
//! # Traps
//!
//! * `fill_block_tab[0]` is the **16**-byte-wide fill and
//!   `fill_block_tab[1]` is the **8**-byte-wide fill (matching C's
//!   `BlockDSPContext` field order, not the width order).
//! * `line_size` is a byte stride, so it may be larger than the filled width
//!   (padding between rows is left untouched) and for a tight block equals
//!   16 or 8 respectively.
//! * `h <= 0` performs no writes (the C `for (i = 0; i < h; i++)` loop does
//!   not run).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

/// `op_fill_func`: fill an `h`-row block with `value`, advancing `line_size`
/// bytes per row.
pub type OpFillFunc = fn(&mut [u8], u8, isize, i32);

/// `BlockDSPContext` (`blockdsp.h`).
#[derive(Clone, Copy)]
pub struct BlockDSPContext {
    /// `clear_block`: zero 64 `int16_t` coefficients (one 8x8 block).
    pub clear_block: fn(&mut [i16]),
    /// `clear_blocks`: zero 6 * 64 `int16_t` coefficients.
    pub clear_blocks: fn(&mut [i16]),
    /// `fill_block_tab[0]` = `fill_block16_c`, `fill_block_tab[1]` =
    /// `fill_block8_c`.
    pub fill_block_tab: [OpFillFunc; 2],
}

impl Default for BlockDSPContext {
    fn default() -> Self {
        Self {
            clear_block: clear_block_c,
            clear_blocks: clear_blocks_c,
            fill_block_tab: [fill_block16_c, fill_block8_c],
        }
    }
}

#[inline]
fn row_offset(row: usize, line_size: isize) -> usize {
    let off = (row as isize) * line_size;
    assert!(
        off >= 0,
        "negative line_size row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

/// `static void clear_block_c(int16_t *block)`.
///
/// Clears the first 64 `i16` elements (`sizeof(int16_t) * 64` bytes in C).
pub fn clear_block_c(block: &mut [i16]) {
    block[..64].fill(0);
}

/// `static void clear_blocks_c(int16_t *blocks)`.
///
/// Clears the first 384 `i16` elements (`sizeof(int16_t) * 6 * 64` bytes in
/// C).
pub fn clear_blocks_c(blocks: &mut [i16]) {
    blocks[..384].fill(0);
}

/// `static void fill_block16_c(uint8_t *block, uint8_t value,
/// ptrdiff_t line_size, int h)`.
pub fn fill_block16_c(block: &mut [u8], value: u8, line_size: isize, h: i32) {
    for i in 0..h {
        let off = row_offset(i as usize, line_size);
        block[off..off + 16].fill(value);
    }
}

/// `static void fill_block8_c(uint8_t *block, uint8_t value,
/// ptrdiff_t line_size, int h)`.
pub fn fill_block8_c(block: &mut [u8], value: u8, line_size: isize, h: i32) {
    for i in 0..h {
        let off = row_offset(i as usize, line_size);
        block[off..off + 8].fill(value);
    }
}

/// `av_cold void ff_blockdsp_init(BlockDSPContext *c)`.
pub fn ff_blockdsp_init(c: &mut BlockDSPContext) {
    c.clear_block = clear_block_c;
    c.clear_blocks = clear_blocks_c;

    c.fill_block_tab[0] = fill_block16_c;
    c.fill_block_tab[1] = fill_block8_c;
}
