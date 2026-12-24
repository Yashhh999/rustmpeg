//! `libavcodec/pixblockdsp.c` + `libavcodec/pixblockdsp.h` - literal port of
//! the FFmpeg release/9.1 pixel-block DSP context and its pure-C fallbacks.
//!
//! # Coverage
//!
//! * [`PixblockDSPContext`] with the four C callbacks (`get_pixels`,
//!   `get_pixels_unaligned`, `diff_pixels`, `diff_pixels_unaligned`) and
//!   the `PIXBLOCKDSP_8BPP_GET_PIXELS_SUPPORTS_UNALIGNED` macro as a
//!   constant.
//! * [`ff_pixblockdsp_init`]: high-bit-depth selection
//!   (`bits_per_raw_sample > 8 && bits_per_raw_sample <= 16`) and the
//!   default function assignments.
//! * [`get_pixels_16_c`], [`get_pixels_unaligned_16_c`], [`get_pixels_8_c`]
//!   and [`diff_pixels_c`].
//!
//! # Mapping onto the local model
//!
//! C's `AV_COPY128(dst, src)` / `AV_COPY128U(dst, src)` copy 16 bytes from
//! the pixel buffer into eight `int16_t` block elements (two bytes per
//! sample for high-bit-depth input). The safe port performs the same
//! native-endian two-byte load for each of the eight samples
//! (`i16::from_ne_bytes`), which is byte-identical on every target.
//!
//! The C functions take raw pointers and a `ptrdiff_t stride`; the Rust
//! functions take slices and `stride: isize`. A row's byte offset is
//! `row * stride`; negative offsets are rejected because safe slices cannot
//! address memory before their start.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_pixblockdsp_init_{aarch64,arm,ppc,riscv,
//!   x86,mips}` overrides are not ported (SIMD kernels are outside this
//!   crate). `ff_pixblockdsp_init` installs the C reference functions, which
//!   are bit-exact with the asm kernels for all valid inputs.
//! * C takes `ptrdiff_t stride` and supports negative strides when the
//!   caller's pointer points to the last row of a larger buffer. A safe Rust
//!   slice cannot address memory before its start, so only non-negative row
//!   offsets are supported; a negative stride panics with a clear message.
//! * C does not bounds-check the pixel buffer; Rust panics if the slice is
//!   shorter than the 8 rows it reads.
//!
//! # Traps
//!
//! * `high_bit_depth` is true only for `9..=16` inclusive:
//!   `bits_per_raw_sample = 8`, `0`, negative values and values `> 16`
//!   select the 8-bit path.
//! * For `high_bit_depth`, each row consumes **16 bytes** (eight 16-bit
//!   samples), so the stride must be in bytes and the slice must contain 16
//!   bytes per row; `get_pixels_16_c` and `get_pixels_unaligned_16_c`
//!   produce identical output in the safe port (the only C difference is
//!   the aligned vs unaligned 128-bit load instruction).
//! * `diff_pixels_c` writes `s1 - s2` where both operands are `uint8_t`
//!   promoted to `int`, then stored into `int16_t`; the result is in
//!   `-255..=255`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

/// `PIXBLOCKDSP_8BPP_GET_PIXELS_SUPPORTS_UNALIGNED` (`pixblockdsp.h`) on
/// x86-64 / non-ARM/MIPS/PPC/RISCV targets.
pub const PIXBLOCKDSP_8BPP_GET_PIXELS_SUPPORTS_UNALIGNED: bool = true;

/// `get_pixels` / `get_pixels_unaligned` callback type (`pixblockdsp.h`).
pub type GetPixelsFn = fn(&mut [i16], &[u8], isize);
/// `diff_pixels` / `diff_pixels_unaligned` callback type (`pixblockdsp.h`).
pub type DiffPixelsFn = fn(&mut [i16], &[u8], &[u8], isize);

/// `PixblockDSPContext` (`pixblockdsp.h`).
#[derive(Clone, Copy)]
pub struct PixblockDSPContext {
    /// `get_pixels`.
    pub get_pixels: GetPixelsFn,
    /// `get_pixels_unaligned`.
    pub get_pixels_unaligned: GetPixelsFn,
    /// `diff_pixels`.
    pub diff_pixels: DiffPixelsFn,
    /// `diff_pixels_unaligned`.
    pub diff_pixels_unaligned: DiffPixelsFn,
}

#[inline]
fn row_offset(row: usize, stride: isize) -> usize {
    let off = (row as isize) * stride;
    assert!(
        off >= 0,
        "negative stride row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

/// `static void get_pixels_16_c(int16_t *restrict block,
/// const uint8_t *pixels, ptrdiff_t stride)`.
pub fn get_pixels_16_c(block: &mut [i16], pixels: &[u8], stride: isize) {
    for i in 0..8 {
        let row = row_offset(i, stride);
        for j in 0..8 {
            let p = row + 2 * j;
            block[i * 8 + j] = i16::from_ne_bytes([pixels[p], pixels[p + 1]]);
        }
    }
}

/// `static void get_pixels_unaligned_16_c(int16_t *restrict block,
/// const uint8_t *pixels, ptrdiff_t stride)`.
pub fn get_pixels_unaligned_16_c(block: &mut [i16], pixels: &[u8], stride: isize) {
    for i in 0..8 {
        let row = row_offset(i, stride);
        for j in 0..8 {
            let p = row + 2 * j;
            block[i * 8 + j] = i16::from_ne_bytes([pixels[p], pixels[p + 1]]);
        }
    }
}

/// `static void get_pixels_8_c(int16_t *restrict block,
/// const uint8_t *pixels, ptrdiff_t stride)`.
pub fn get_pixels_8_c(block: &mut [i16], pixels: &[u8], stride: isize) {
    for i in 0..8 {
        let row = row_offset(i, stride);
        for j in 0..8 {
            block[i * 8 + j] = i16::from(pixels[row + j]);
        }
    }
}

/// `static void diff_pixels_c(int16_t *restrict block, const uint8_t *s1,
/// const uint8_t *s2, ptrdiff_t stride)`.
pub fn diff_pixels_c(block: &mut [i16], s1: &[u8], s2: &[u8], stride: isize) {
    for i in 0..8 {
        let row = row_offset(i, stride);
        for j in 0..8 {
            block[i * 8 + j] = i16::from(s1[row + j]) - i16::from(s2[row + j]);
        }
    }
}

/// `av_cold void ff_pixblockdsp_init(PixblockDSPContext *c,
/// int bits_per_raw_sample)`.
pub fn ff_pixblockdsp_init(c: &mut PixblockDSPContext, bits_per_raw_sample: i32) {
    let high_bit_depth = bits_per_raw_sample > 8 && bits_per_raw_sample <= 16;

    c.diff_pixels_unaligned = diff_pixels_c;
    c.diff_pixels = diff_pixels_c;

    if high_bit_depth {
        c.get_pixels_unaligned = get_pixels_unaligned_16_c;
        c.get_pixels = get_pixels_16_c;
    } else {
        c.get_pixels_unaligned = get_pixels_8_c;
        c.get_pixels = get_pixels_8_c;
    }
}
