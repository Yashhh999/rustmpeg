//! `libavcodec/pel_template.c` + `libavcodec/pixels.h` +
//! `libavcodec/rnd_avg.h` + `libavcodec/bit_depth_template.c` - literal
//! port of the FFmpeg release/9.1 full-pel block **copy** / **rounded
//! average** DSP helpers.
//!
//! # Coverage
//!
//! `pel_template.c` is a preprocessor template: it is `#include`d by
//! `libavcodec/hpeldsp.c` once with `BIT_DEPTH 8` (the only instantiation in
//! the whole FFmpeg build), and it defines, for each `OPNAME` in
//! `{put, avg}` and each width in `{2, 4, 8, 16}`, a static-inline
//! `OPNAME ## _pixels<N> ## _<BIT_DEPTH>_c` block kernel:
//!
//! | width | C symbol (8-bit)            | C symbol (16-bit)             |
//! |---|---|---|
//! | 2  | [`put_pixels2_8_c`]  / [`avg_pixels2_8_c`]  | [`put_pixels2_16_c`]  / [`avg_pixels2_16_c`]  |
//! | 4  | [`put_pixels4_8_c`]  / [`avg_pixels4_8_c`]  | [`put_pixels4_16_c`]  / [`avg_pixels4_16_c`]  |
//! | 8  | [`put_pixels8_8_c`]  / [`avg_pixels8_8_c`]  | [`put_pixels8_16_c`]  / [`avg_pixels8_16_c`]  |
//! | 16 | [`put_pixels16_8_c`] / [`avg_pixels16_8_c`] | [`put_pixels16_16_c`] / [`avg_pixels16_16_c`] |
//!
//! * `put` is the `op_put(a, b) a = b` macro: a plain word-sized copy of the
//!   source block into the destination (`AV_RN2P` / `AV_RN4P` native-endian
//!   unaligned loads, `pixel2` / `pixel4` stores).
//! * `avg` is the `op_avg(a, b) a = rnd_avg_pixel4(a, b)` macro: the
//!   destination word is replaced by the carry-free rounded average
//!   `rnd_avg32` / `rnd_avg64` of the old destination word and the source
//!   word (see [`rnd_avg32`] / [`rnd_avg64`]).
//! * The 16-wide kernels are `CALL_2X_PIXELS(..., 8 * sizeof(pixel))`: two
//!   8-wide calls, the second at byte offset `8` (8-bit) / `16` (16-bit).
//!
//! The `BIT_DEPTH > 8` branch of `bit_depth_template.c` is ported as the
//! `*_16_c` family (`pixel = uint16_t`, `pixel2 = uint32_t`,
//! `pixel4 = uint64_t`, `rnd_avg_pixel4 = rnd_avg64`, `AV_RN2P = AV_RN32`,
//! `AV_RN4P = AV_RN64`). It is bit-exact with the C template instantiated at
//! any `BIT_DEPTH > 8` (9/10/12/14/16): the only `BIT_DEPTH`-dependent
//! inputs are the pixel width and the function-name suffix, and `pel_template`
//! itself never clips, so the arithmetic is identical for all of them.
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *block` / `const uint8_t *pixels` pointers and a
//! `ptrdiff_t line_size` **byte** stride. The Rust port takes
//! `block: &mut [u8]` (destination block, row 0 col 0),
//! `pixels: &[u8]` (source picture, row 0 col 0) and the same
//! `line_size: isize` in bytes; row `i` starts at byte offset
//! `i * line_size` in both slices. For the `*_16_c` family the buffers are
//! still byte slices (2 bytes per pixel, native-endian `uint16_t`), exactly
//! like the C `uint8_t *` + `pixel *` casts and like
//! `rustmpeg_codec_core::videodsp::emulated_edge_mc_16`.
//!
//! The word loads/stores are reproduced with `u16/u32/u64::from_ne_bytes` /
//! `to_ne_bytes` (native machine order, unaligned-safe), which is exactly
//! `AV_RN16/32/64` / the `pixel*` stores on every supported (little-endian)
//! target. The `rnd_avg` helpers are the literal `rnd_avg.h` bit operations
//! (no per-byte shortcut), so the port is a 1:1 transcription of the C.
//!
//! # Documented limits
//!
//! * Only the `put`/`avg` full-pel kernels live here. The half-pel
//!   (`*_x2` / `*_y2` / `*_xy2` / `*_l2`) and no-rounding variants are
//!   `hpel_template.c` / `hpeldsp.c`'s `PIXOP2` and belong to
//!   `rustmpeg_codec_core::hpeldsp` (and the SIMD overrides to
//!   `rustmpeg-simd`). `pel_template.c` defines no other functions.
//! * `hpeldsp.c` instantiates the template only at `BIT_DEPTH 8`; the
//!   `*_16_c` family is the template's `BIT_DEPTH > 8` form, ported for
//!   completeness and bit-exactness but not reached by upstream's
//!   `ff_hpeldsp_init`.
//! * C takes `ptrdiff_t line_size` and supports a negative stride when the
//!   caller points at the last row of a larger buffer. A safe Rust slice
//!   cannot address memory before its start, so only non-negative row
//!   offsets are supported; a negative offset panics with a clear message
//!   (same convention as `rustmpeg_codec_core::videodsp`).
//! * C does not bounds-check: `block` / `pixels` must cover
//!   `(h - 1) * line_size + width` bytes (plus the `+8`/`+16` second half
//!   for the 16-wide kernels). The Rust slices panic instead of reading or
//!   writing garbage; valid inputs behave identically.
//! * `h <= 0` is a no-op (the C `for (i = 0; i < h; i++)` loop does not
//!   execute); the port returns before touching either buffer.
//!
//! # Traps
//!
//! * **`rnd_avg` is carry-free per lane, not a plain average.** `rnd_avg32`
//!   is `(a | b) - (((a ^ b) & 0xFEFEFEFE) >> 1)`, which equals
//!   `(a + b + 1) >> 1` independently in each byte lane with no cross-byte
//!   carry. The port keeps the bit trick verbatim; a naive
//!   `(a.wrapping_add(b) + 1) >> 1` on the whole word would be wrong.
//! * **`avg` reads the destination word first.** `op_avg` is a
//!   read-modify-write: the old `block` word is one operand. `put` overwrites
//!   without reading.
//! * **The 16-wide kernel is two 8-wide calls, not one 16-byte op.** The
//!   second half is at byte offset `8 * sizeof(pixel)` and each half walks
//!   its own `line_size` stride; a single 16-byte row copy would be
//!   equivalent only because the two halves are contiguous, but the port
//!   reproduces the two-call structure literally.
//! * **`pixel2` / `pixel4` are word types, not pixel counts.** For 8-bit
//!   `pixel2 = uint16_t` (2 bytes) and `pixel4 = uint32_t` (4 bytes); for
//!   `BIT_DEPTH > 8` `pixel2 = uint32_t` (4 bytes) and `pixel4 = uint64_t`
//!   (8 bytes). The `AV_RN2P` / `AV_RN4P` load width follows `pixel2` /
//!   `pixel4`, not the pixel count.
//! * **Native endianness.** `AV_RN16/32/64` are unaligned *native* loads;
//!   the port uses `from_ne_bytes` / `to_ne_bytes`, matching on every
//!   supported target (all little-endian).

// Literal port of C identifier spelling and pointer/word arithmetic, so the
// pedantic lints below are inherent here (same convention as
// flacdsp_template.rs / g728_template.rs / rustmpeg_codec_core::hpeldsp).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments
)]

/// `BYTE_VEC32(c)` with `c = 0x01` (`rnd_avg.h`).
pub const BYTE_VEC32: u32 = 0x0101_0101;
/// `BYTE_VEC64(c)` with `c = 0x01` (`rnd_avg.h`).
pub const BYTE_VEC64: u64 = 0x0001_0001_0001_0001;

/// `ptrdiff_t` row offset. Panics on a negative offset: a safe Rust slice
/// cannot address memory before its start, unlike the C pointer arithmetic.
#[inline]
fn row_offset(row: i32, line_size: isize) -> usize {
    let off = row as isize * line_size;
    assert!(
        off >= 0,
        "negative line_size row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

/// `static inline uint32_t rnd_avg32(uint32_t a, uint32_t b)` (`rnd_avg.h`).
///
/// Carry-free rounded average, independent per byte lane.
#[inline]
#[must_use]
pub fn rnd_avg32(a: u32, b: u32) -> u32 {
    (a | b) - (((a ^ b) & !BYTE_VEC32) >> 1)
}

/// `static inline uint32_t no_rnd_avg32(uint32_t a, uint32_t b)` (`rnd_avg.h`).
///
/// Carry-free floor average, independent per byte lane.
#[inline]
#[must_use]
pub fn no_rnd_avg32(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) & !BYTE_VEC32) >> 1)
}

/// `static inline uint64_t rnd_avg64(uint64_t a, uint64_t b)` (`rnd_avg.h`).
///
/// Carry-free rounded average, independent per 16-bit lane (the
/// `BIT_DEPTH > 8` `rnd_avg_pixel4`).
#[inline]
#[must_use]
pub fn rnd_avg64(a: u64, b: u64) -> u64 {
    (a | b) - (((a ^ b) & !BYTE_VEC64) >> 1)
}

/// `static inline uint64_t no_rnd_avg64(uint64_t a, uint64_t b)` (`rnd_avg.h`).
///
/// Carry-free floor average, independent per 16-bit lane.
#[inline]
#[must_use]
pub fn no_rnd_avg64(a: u64, b: u64) -> u64 {
    (a & b) + (((a ^ b) & !BYTE_VEC64) >> 1)
}

/// Per-byte equivalent of [`rnd_avg32`] / [`rnd_avg64`]: `(a + b + 1) >> 1`.
///
/// Convenience scalar used by the unit tests; bit-identical to the word
/// helpers because the bit trick has no cross-lane carries.
#[inline]
#[must_use]
pub fn rnd_avg_byte(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
}

/// Per-byte equivalent of [`no_rnd_avg32`] / [`no_rnd_avg64`]: `(a + b) >> 1`.
#[inline]
#[must_use]
pub fn no_rnd_avg_byte(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b)) >> 1) as u8
}

// Native-endian unaligned word loads/stores (AV_RN16/32/64 and the pixel*
// stores). Indexing panics on an out-of-bounds slice, where C would
// over-read/over-write.
#[inline]
fn rd16(b: &[u8], off: usize) -> u16 {
    u16::from_ne_bytes([b[off], b[off + 1]])
}
#[inline]
fn rd32(b: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from_ne_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}
#[inline]
fn wr16(b: &mut [u8], off: usize, v: u16) {
    let e = v.to_ne_bytes();
    b[off] = e[0];
    b[off + 1] = e[1];
}
#[inline]
fn wr32(b: &mut [u8], off: usize, v: u32) {
    let e = v.to_ne_bytes();
    b[off] = e[0];
    b[off + 1] = e[1];
    b[off + 2] = e[2];
    b[off + 3] = e[3];
}
#[inline]
fn wr64(b: &mut [u8], off: usize, v: u64) {
    let e = v.to_ne_bytes();
    b[off] = e[0];
    b[off + 1] = e[1];
    b[off + 2] = e[2];
    b[off + 3] = e[3];
    b[off + 4] = e[4];
    b[off + 5] = e[5];
    b[off + 6] = e[6];
    b[off + 7] = e[7];
}

// ---------------------------------------------------------------------------
// BIT_DEPTH 8: pixel = uint8_t, pixel2 = uint16_t, pixel4 = uint32_t,
// PIXELSIZE = 8, rnd_avg_pixel4 = rnd_avg32, AV_RN2P = AV_RN16,
// AV_RN4P = AV_RN32.
// ---------------------------------------------------------------------------

/// `static inline void put_pixels2_8_c(uint8_t *block, const uint8_t *pixels,
/// ptrdiff_t line_size, int h)` - `op_put` 2-byte copy.
pub fn put_pixels2_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr16(block, off, rd16(pixels, off));
    }
}

/// `static inline void put_pixels4_8_c(...)` - `op_put` 4-byte copy.
pub fn put_pixels4_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr32(block, off, rd32(pixels, off));
    }
}

/// `static inline void put_pixels8_8_c(...)` - two `op_put` 4-byte copies.
pub fn put_pixels8_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr32(block, off, rd32(pixels, off));
        wr32(block, off + 4, rd32(pixels, off + 4));
    }
}

/// `av_unused CALL_2X_PIXELS(put_pixels16_8_c, put_pixels8_8_c, 8)` - two
/// [`put_pixels8_8_c`] calls, the second at byte offset 8.
pub fn put_pixels16_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    put_pixels8_8_c(&mut block[..], pixels, line_size, h);
    put_pixels8_8_c(&mut block[8..], &pixels[8..], line_size, h);
}

/// `static inline void avg_pixels2_8_c(...)` - `op_avg` 2-byte rounded
/// average (`rnd_avg32` on the promoted `pixel2` words).
pub fn avg_pixels2_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        let a = u32::from(rd16(block, off));
        let b = u32::from(rd16(pixels, off));
        wr16(block, off, rnd_avg32(a, b) as u16);
    }
}

/// `static inline void avg_pixels4_8_c(...)` - `op_avg` 4-byte rounded
/// average (`rnd_avg32` on the `pixel4` words).
pub fn avg_pixels4_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr32(block, off, rnd_avg32(rd32(block, off), rd32(pixels, off)));
    }
}

/// `static inline void avg_pixels8_8_c(...)` - two `op_avg` 4-byte rounded
/// averages.
pub fn avg_pixels8_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr32(block, off, rnd_avg32(rd32(block, off), rd32(pixels, off)));
        wr32(block, off + 4, rnd_avg32(rd32(block, off + 4), rd32(pixels, off + 4)));
    }
}

/// `av_unused CALL_2X_PIXELS(avg_pixels16_8_c, avg_pixels8_8_c, 8)` - two
/// [`avg_pixels8_8_c`] calls, the second at byte offset 8.
pub fn avg_pixels16_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    avg_pixels8_8_c(&mut block[..], pixels, line_size, h);
    avg_pixels8_8_c(&mut block[8..], &pixels[8..], line_size, h);
}

// ---------------------------------------------------------------------------
// BIT_DEPTH > 8 (ported at 16): pixel = uint16_t, pixel2 = uint32_t,
// pixel4 = uint64_t, PIXELSIZE = 16, rnd_avg_pixel4 = rnd_avg64,
// AV_RN2P = AV_RN32, AV_RN4P = AV_RN64. Byte buffers, byte strides.
// ---------------------------------------------------------------------------

/// `put_pixels2_16_c` - `op_put` 4-byte (2 x `uint16_t`) copy.
pub fn put_pixels2_16_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr32(block, off, rd32(pixels, off));
    }
}

/// `put_pixels4_16_c` - `op_put` 8-byte (4 x `uint16_t`) copy.
pub fn put_pixels4_16_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr64(block, off, rd64(pixels, off));
    }
}

/// `put_pixels8_16_c` - two `op_put` 8-byte copies.
pub fn put_pixels8_16_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr64(block, off, rd64(pixels, off));
        wr64(block, off + 8, rd64(pixels, off + 8));
    }
}

/// `av_unused CALL_2X_PIXELS(put_pixels16_16_c, put_pixels8_16_c, 16)` - two
/// [`put_pixels8_16_c`] calls, the second at byte offset 16.
pub fn put_pixels16_16_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    put_pixels8_16_c(&mut block[..], pixels, line_size, h);
    put_pixels8_16_c(&mut block[16..], &pixels[16..], line_size, h);
}

/// `avg_pixels2_16_c` - `op_avg` 4-byte rounded average (`rnd_avg64` on the
/// promoted `pixel2` words; the upper two 16-bit lanes are zero).
pub fn avg_pixels2_16_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        let a = u64::from(rd32(block, off));
        let b = u64::from(rd32(pixels, off));
        wr32(block, off, rnd_avg64(a, b) as u32);
    }
}

/// `avg_pixels4_16_c` - `op_avg` 8-byte rounded average (`rnd_avg64` on the
/// `pixel4` words).
pub fn avg_pixels4_16_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr64(block, off, rnd_avg64(rd64(block, off), rd64(pixels, off)));
    }
}

/// `avg_pixels8_16_c` - two `op_avg` 8-byte rounded averages.
pub fn avg_pixels8_16_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    for i in 0..h as usize {
        let off = row_offset(i as i32, line_size);
        wr64(block, off, rnd_avg64(rd64(block, off), rd64(pixels, off)));
        wr64(block, off + 8, rnd_avg64(rd64(block, off + 8), rd64(pixels, off + 8)));
    }
}

/// `av_unused CALL_2X_PIXELS(avg_pixels16_16_c, avg_pixels8_16_c, 16)` - two
/// [`avg_pixels8_16_c`] calls, the second at byte offset 16.
pub fn avg_pixels16_16_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    if h <= 0 {
        return;
    }
    avg_pixels8_16_c(&mut block[..], pixels, line_size, h);
    avg_pixels8_16_c(&mut block[16..], &pixels[16..], line_size, h);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG fill (matches the oracle harness).
    fn fill(buf: &mut [u8], seed: u32) {
        let mut s = seed;
        for b in buf.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (s >> 24) as u8;
        }
    }

    #[test]
    fn rnd_avg_word_helpers_match_byte_form() {
        // Exhaustive over one byte lane; the word helpers must equal the
        // per-byte (a+b+1)>>1 / (a+b)>>1 in every lane.
        for a in 0u32..=255 {
            for b in 0u32..=255 {
                assert_eq!(rnd_avg32(a, b), u32::from(rnd_avg_byte(a as u8, b as u8)));
                assert_eq!(no_rnd_avg32(a, b), u32::from(no_rnd_avg_byte(a as u8, b as u8)));
            }
        }
        // Multi-lane: no cross-lane carries.
        let a = 0x1234_5678u32;
        let b = 0x9abc_def0u32;
        let expect: u32 = (0..4)
            .map(|i| {
                let x = (a >> (8 * i)) & 0xff;
                let y = (b >> (8 * i)) & 0xff;
                ((x + y + 1) >> 1) << (8 * i)
            })
            .sum();
        assert_eq!(rnd_avg32(a, b), expect);
        let a = 0x1234_5678_9abc_def0u64;
        let b = 0xfedc_ba98_7654_3210u64;
        let expect: u64 = (0..4)
            .map(|i| {
                let x = (a >> (16 * i)) & 0xffff;
                let y = (b >> (16 * i)) & 0xffff;
                ((x + y + 1) >> 1) << (16 * i)
            })
            .sum();
        assert_eq!(rnd_avg64(a, b), expect);
    }

    #[test]
    fn put_8_is_copy_and_avg_8_is_pavgb() {
        // 8-bit, width 16, stride 20, h 8.
        let stride = 20isize;
        let h = 8i32;
        let n = (h as usize - 1) * stride as usize + 16 + 8;
        let mut src = vec![0u8; n];
        fill(&mut src, 0x1234_5678);
        let mut dst = vec![0u8; n];
        fill(&mut dst, 0x9abc_def0);

        let mut put = dst.clone();
        put_pixels16_8_c(&mut put, &src, stride, h);
        for i in 0..h as usize {
            let o = i * stride as usize;
            assert_eq!(&put[o..o + 16], &src[o..o + 16]);
            // canary beyond the written block
            assert_eq!(&put[o + 16..o + 20], &dst[o + 16..o + 20]);
        }

        let mut avg = dst.clone();
        avg_pixels16_8_c(&mut avg, &src, stride, h);
        for i in 0..h as usize {
            let o = i * stride as usize;
            for x in 0..16 {
                assert_eq!(avg[o + x], rnd_avg_byte(dst[o + x], src[o + x]));
            }
            assert_eq!(&avg[o + 16..o + 20], &dst[o + 16..o + 20]);
        }
    }

    #[test]
    fn put_16_and_avg_16() {
        // 16-bit pixels: stride in bytes, 2 bytes per pixel.
        let stride = 40isize; // 16 pixels * 2 + 8
        let h = 4i32;
        let n = (h as usize - 1) * stride as usize + 32 + 8;
        let mut src = vec![0u8; n];
        fill(&mut src, 0x0bad_f00d);
        let mut dst = vec![0u8; n];
        fill(&mut dst, 0xfeed_face);

        let mut put = dst.clone();
        put_pixels16_16_c(&mut put, &src, stride, h);
        for i in 0..h as usize {
            let o = i * stride as usize;
            assert_eq!(&put[o..o + 32], &src[o..o + 32]);
        }

        let mut avg = dst.clone();
        avg_pixels16_16_c(&mut avg, &src, stride, h);
        for i in 0..h as usize {
            let o = i * stride as usize;
            for p in 0..16 {
                let a = u16::from_ne_bytes([dst[o + 2 * p], dst[o + 2 * p + 1]]);
                let b = u16::from_ne_bytes([src[o + 2 * p], src[o + 2 * p + 1]]);
                let r = rnd_avg64(u64::from(a), u64::from(b)) as u16;
                let got = u16::from_ne_bytes([avg[o + 2 * p], avg[o + 2 * p + 1]]);
                assert_eq!(got, r);
            }
        }
    }

    #[test]
    fn zero_height_is_noop() {
        let mut block = vec![0xAAu8; 64];
        let pixels = vec![0x55u8; 64];
        let before = block.clone();
        put_pixels16_8_c(&mut block, &pixels, 16, 0);
        avg_pixels16_8_c(&mut block, &pixels, 16, 0);
        put_pixels2_8_c(&mut block, &pixels, 16, -3);
        avg_pixels4_16_c(&mut block, &pixels, 16, 0);
        assert_eq!(block, before);
    }

    #[test]
    fn zero_height_short_buffer_is_noop() {
        // The 16-wide kernels must return before slicing when h <= 0, so a
        // buffer shorter than the second-half offset is still safe (C's
        // `block + 8` pointer arithmetic does not dereference).
        let mut b4 = vec![0xAAu8; 4];
        let p4 = vec![0x55u8; 4];
        let before = b4.clone();
        put_pixels16_8_c(&mut b4, &p4, 4, 0);
        avg_pixels16_8_c(&mut b4, &p4, 4, 0);
        assert_eq!(b4, before);

        let mut b8 = vec![0xAAu8; 8];
        let p8 = vec![0x55u8; 8];
        let before = b8.clone();
        put_pixels16_16_c(&mut b8, &p8, 8, -1);
        avg_pixels16_16_c(&mut b8, &p8, 8, 0);
        assert_eq!(b8, before);
    }

    #[test]
    fn narrow_widths_and_odd_heights() {
        // width 2/4 with odd heights still run the C loop literally.
        for (w, stride) in [(2usize, 2isize), (4, 4), (8, 8)] {
            let h = 3i32;
            let n = (h as usize - 1) * stride as usize + w;
            let mut src = vec![0u8; n];
            fill(&mut src, 0x1111_1111);
            let mut dst = vec![0u8; n];
            fill(&mut dst, 0x2222_2222);
            let mut got = dst.clone();
            match w {
                2 => {
                    put_pixels2_8_c(&mut got, &src, stride, h);
                    avg_pixels2_8_c(&mut got, &src, stride, h);
                }
                4 => {
                    put_pixels4_8_c(&mut got, &src, stride, h);
                    avg_pixels4_8_c(&mut got, &src, stride, h);
                }
                _ => {
                    put_pixels8_8_c(&mut got, &src, stride, h);
                    avg_pixels8_8_c(&mut got, &src, stride, h);
                }
            }
            // avg after put: result is pavgb(src, src) == src.
            for i in 0..h as usize {
                let o = i * stride as usize;
                assert_eq!(&got[o..o + w], &src[o..o + w]);
            }
        }
    }
}
