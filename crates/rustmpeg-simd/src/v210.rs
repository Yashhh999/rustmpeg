//! V210 ("Uncompressed 4:2:2 10-bit") SIMD unpack/pack kernels.
//!
//! Ported from FFmpeg release/9.1:
//!
//! * `libavcodec/x86/v210.asm` â€” `v210_planar_unpack` (SSSE3 / AVX / AVX2,
//!   `unaligned` and `aligned` flavours, plus an AVX512ICL variant).  The
//!   AVX 128-bit path is behaviourally identical to SSSE3 and the aligned
//!   path differs from the unaligned one only in `mova` vs `movu`, so this
//!   module provides one unaligned kernel per ISA level (the crate contract
//!   forbids emitting aligned loads on arbitrary frame pointers).  C
//!   reference: `v210_planar_unpack_c` in `libavcodec/v210dec_init.h` and
//!   the `decode_row` driver in `libavcodec/v210dec.c`.
//! * `libavcodec/x86/v210enc.asm` â€” `v210_planar_pack_10` (SSSE3 / AVX2) and
//!   `v210_planar_pack_8` (SSSE3 / AVX / AVX2).  C references:
//!   `v210_planar_pack_10_c` / `v210_planar_pack_8_c` in
//!   `libavcodec/v210enc_init.h` and the row driver in
//!   `libavcodec/v210_template.c` (instantiated by `libavcodec/v210enc.c`).
//!
//! # Sample layout
//!
//! Each little-endian 32-bit word holds three 10-bit samples at bits
//! 0-9, 10-19 and 20-29.  Six pixels (6 Y + 3 U + 3 V = 12 samples) occupy
//! four words, in the order
//!
//! ```text
//! w0 = u0 | y0<<10 | v0<<20     w1 = y1 | u1<<10 | y2<<20
//! w2 = v1 | y3<<10 | u2<<20     w3 = y4 | v2<<10 | y5<<20
//! ```
//!
//! which is exactly what `READ_PIXELS(u,y,v) READ_PIXELS(y,u,y)
//! READ_PIXELS(v,y,u) READ_PIXELS(y,v,y)` produces in the C reference.
//!
//! # Chunking / tail contract
//!
//! The asm unpack processes 6 pixels per iteration (SSSE3, 16 bytes in) or
//! 12 pixels per iteration (AVX2, 32 bytes in); the packers process 6
//! pixels / 16 bytes out (`pack_10` SSSE3) or 12 pixels / 32 bytes out
//! (`pack_10` AVX2, `pack_8` SSSE3/AVX2).  The C references
//! (`v210_planar_unpack_c`, `v210_planar_pack_*_c`) only ever process
//! `floor(width / chunk) * chunk` pixels; the remainder is the caller's
//! tail (`decode_row` in `v210dec.c`, the `v210_template.c` row body).
//! The SIMD kernels here reproduce that exactly: they process
//! `floor(width / chunk) * chunk` pixels and leave the remainder alone, so
//! they are bit-identical to the C reference for *every* width.  The
//! AVX2 unpack additionally folds the possible 6-pixel remainder
//! (`width % 12 >= 6`) into an SSSE3 step so that the dispatched entry
//! point always covers `floor(width / 6) * 6` pixels, like the C code.
//!
//! # Overread / overstore contract (matches upstream asm)
//!
//! * Unpack **reads** exactly `floor(width/chunk)*chunk*8/3` bytes of `src`
//!   (no overread) but **stores** one full vector per chunk, i.e. up to 4
//!   `u16` past the last processed Y pixel (AVX2) / 2 (SSSE3) and 2 / 1
//!   past the last U/V pixel.  Those extra lanes are zero (the asm's
//!   `pshufb` zeroing) and are overwritten by the caller's tail or land in
//!   the frame linesize padding.  Callers must therefore provide writable
//!   padding of at least 4 `u16` for `y` and 2 `u16` for `u`/`v` past the
//!   processed region (FFmpeg relies on the same linesize slack).
//! * Pack **writes** exactly `floor(width/chunk)*chunk/6*16` (pack_10) or
//!   `floor(width/chunk)*chunk/12*32` (pack_8) bytes (no overstore) but
//!   **reads** up to 2 `u16` past the last processed Y sample (pack_10) /
//!   4 bytes (pack_8) and 1 `u16` / 2 bytes past U/V.  Callers must provide
//!   readable padding of at least 8 bytes past the last valid sample of
//!   each plane (again the linesize slack upstream relies on).
//!
//! # Deliberate divergence from upstream asm: the pack clip
//!
//! Upstream `v210enc.asm` clips with `pmaxsw`/`pminsw` (a *signed* 16-bit
//! clamp).  For inputs `>= 0x8000` that differs from the C reference
//! (`av_clip` on an `int`-promoted `uint16_t`, which clamps everything
//! above 1019 to 1019).  This port uses an unsigned clamp
//! (`psubusw`/`psubw`/`paddw`) that is bit-identical to the C reference for
//! *all* `u16` inputs, including the out-of-range ones.  For the entire
//! valid 10-bit domain `[0, 1023]` both behaviours coincide.  The 8-bit
//! packer uses `pmaxub`/`pminub`, which already matches C for all `u8`.
//!
//! # Limits
//!
//! * AVX512 / AVX512ICL paths (`vpermb`, `vpsllvw`, `vpcompressw`,
//!   `kmovw`) from both asm files are **not** ported; they fall back to the
//!   AVX2 kernels (which are bit-identical on the pixels they cover).
//! * The AVX (128-bit VEX) unpack/pack_8 paths are behaviourally identical
//!   to their SSSE3 counterparts and are covered by the SSSE3 kernels.
//! * `src` words are interpreted as little-endian (native on x86), matching
//!   `av_le2ne32` on the only architecture this module's SIMD runs on.
//! * All SIMD kernels use unaligned loads/stores only.

use crate::dispatch::{has_avx2, has_ssse3};

// ---------------------------------------------------------------------------
// scalar helpers
// ---------------------------------------------------------------------------

/// `CLIP(v, 10)` from `v210enc_init.h`: `av_clip(v, 4, 1019)` with C
/// `int` promotion of the `uint16_t` sample (exact for all `u16`).
#[inline]
fn clip10(v: u16) -> u32 {
    (v as i32).clamp(4, 1019) as u32
}

/// `CLIP(v, 8)` from `v210enc_init.h`: `av_clip(v, 1, 254)`.
#[inline]
fn clip8(v: u8) -> u32 {
    (v as i32).clamp(1, 254) as u32
}

/// `AV_WL32(dst, val)`: store one little-endian 32-bit word.
#[inline]
fn put_word(dst: &mut [u8], d: usize, val: u32) {
    dst[d..d + 4].copy_from_slice(&val.to_le_bytes());
}

/// `av_le2ne32(*src++)` on a little-endian byte stream.
#[inline]
fn get_word(src: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([src[4 * i], src[4 * i + 1], src[4 * i + 2], src[4 * i + 3]])
}

/// `w = (FFMAX(0, width - 12) / 12) * 12` from `decode_row`.
#[inline]
fn decode_prefix_width(width: usize) -> usize {
    if width > 12 {
        (width - 12) / 12 * 12
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// scalar reference: decoder (libavcodec/v210dec_init.h, v210dec.c)
// ---------------------------------------------------------------------------

/// `v210_planar_unpack_c`: unpack `floor(width/6)*6` pixels from the packed
/// little-endian 32-bit stream into planar Y/U/V.
///
/// `src` must cover at least `floor(width/6)*6*8/3` bytes; `y` at least
/// `floor(width/6)*6` samples and `u`/`v` at least `floor(width/6)*3`.
/// The remainder `width % 6` is ignored, exactly like the C reference.
pub fn v210_planar_unpack_scalar(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    let n = width / 6;
    let mut si = 0usize;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    for _ in 0..n {
        // READ_PIXELS(u, y, v)
        let val = get_word(src, si);
        u[ui] = (val & 0x3FF) as u16;
        y[yi] = ((val >> 10) & 0x3FF) as u16;
        v[vi] = ((val >> 20) & 0x3FF) as u16;
        ui += 1;
        yi += 1;
        vi += 1;
        // READ_PIXELS(y, u, y)
        let val = get_word(src, si + 1);
        y[yi] = (val & 0x3FF) as u16;
        u[ui] = ((val >> 10) & 0x3FF) as u16;
        y[yi + 1] = ((val >> 20) & 0x3FF) as u16;
        yi += 2;
        ui += 1;
        // READ_PIXELS(v, y, u)
        let val = get_word(src, si + 2);
        v[vi] = (val & 0x3FF) as u16;
        y[yi] = ((val >> 10) & 0x3FF) as u16;
        u[ui] = ((val >> 20) & 0x3FF) as u16;
        vi += 1;
        yi += 1;
        ui += 1;
        // READ_PIXELS(y, v, y)
        let val = get_word(src, si + 3);
        y[yi] = (val & 0x3FF) as u16;
        v[vi] = ((val >> 10) & 0x3FF) as u16;
        y[yi + 1] = ((val >> 20) & 0x3FF) as u16;
        yi += 2;
        vi += 1;
        si += 4;
    }
}

/// The scalar tail of `decode_row` (the `while (w < width - 5)` loop plus
/// the nested `if (w++ < width)` chain), starting from the state left by
/// the bulk unpack of the first `w` pixels.
// The trailing index bumps mirror the C `*ptr++` side effects; the very
// last ones are dead (nothing reads them) but kept for a 1:1 structure.
#[allow(unused_assignments)]
fn decode_row_tail(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
    w: usize,
) {
    let mut si = w * 2 / 3;
    let mut yi = w;
    let mut ui = w / 2;
    let mut vi = w / 2;
    let mut w = w;
    while w + 5 < width {
        // READ_PIXELS(u, y, v)
        let val = get_word(src, si);
        si += 1;
        u[ui] = (val & 0x3FF) as u16;
        y[yi] = ((val >> 10) & 0x3FF) as u16;
        v[vi] = ((val >> 20) & 0x3FF) as u16;
        ui += 1;
        yi += 1;
        vi += 1;
        // READ_PIXELS(y, u, y)
        let val = get_word(src, si);
        si += 1;
        y[yi] = (val & 0x3FF) as u16;
        u[ui] = ((val >> 10) & 0x3FF) as u16;
        y[yi + 1] = ((val >> 20) & 0x3FF) as u16;
        yi += 2;
        ui += 1;
        // READ_PIXELS(v, y, u)
        let val = get_word(src, si);
        si += 1;
        v[vi] = (val & 0x3FF) as u16;
        y[yi] = ((val >> 10) & 0x3FF) as u16;
        u[ui] = ((val >> 20) & 0x3FF) as u16;
        vi += 1;
        yi += 1;
        ui += 1;
        // READ_PIXELS(y, v, y)
        let val = get_word(src, si);
        si += 1;
        y[yi] = (val & 0x3FF) as u16;
        v[vi] = ((val >> 10) & 0x3FF) as u16;
        y[yi + 1] = ((val >> 20) & 0x3FF) as u16;
        yi += 2;
        vi += 1;
        w += 6;
    }
    if w < width {
        w += 1;
        // READ_PIXELS(u, y, v)
        let val = get_word(src, si);
        si += 1;
        u[ui] = (val & 0x3FF) as u16;
        y[yi] = ((val >> 10) & 0x3FF) as u16;
        v[vi] = ((val >> 20) & 0x3FF) as u16;
        ui += 1;
        yi += 1;
        vi += 1;
        if w < width {
            w += 1;
            let val = get_word(src, si);
            si += 1;
            y[yi] = (val & 0x3FF) as u16;
            yi += 1;
            if w < width {
                w += 1;
                u[ui] = ((val >> 10) & 0x3FF) as u16;
                y[yi] = ((val >> 20) & 0x3FF) as u16;
                ui += 1;
                yi += 1;
                let val = get_word(src, si);
                si += 1;
                v[vi] = (val & 0x3FF) as u16;
                vi += 1;
                if w < width {
                    w += 1;
                    y[yi] = ((val >> 10) & 0x3FF) as u16;
                    yi += 1;
                    if w < width {
                        w += 1;
                        u[ui] = ((val >> 20) & 0x3FF) as u16;
                        ui += 1;
                        let val = get_word(src, si);
                        si += 1;
                        y[yi] = (val & 0x3FF) as u16;
                        yi += 1;
                        v[vi] = ((val >> 10) & 0x3FF) as u16;
                        vi += 1;
                        if w < width {
                            y[yi] = ((val >> 20) & 0x3FF) as u16;
                        }
                    }
                }
            }
        }
    }
}

/// `decode_row` from `libavcodec/v210dec.c` with the C bulk unpacker:
/// full row including the scalar tail, for any `width`.
///
/// `src` must cover the row's packed stream (at least
/// `ceil(width*8/3)` bytes rounded up to a word); `y` needs `width`
/// samples and `u`/`v` `width/2` (the tail writes exactly the valid
/// pixels; the bulk unpack's zero overstore is always overwritten).
pub fn v210_decode_row_scalar(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    let w = decode_prefix_width(width);
    v210_planar_unpack_scalar(src, y, u, v, w);
    decode_row_tail(src, y, u, v, width, w);
}

// ---------------------------------------------------------------------------
// scalar reference: encoder (libavcodec/v210enc_init.h, v210_template.c)
// ---------------------------------------------------------------------------

/// `v210_planar_pack_10_c`: pack `floor(width/6)*6` pixels of planar
/// Y/U/V10 into the little-endian V210 word stream.
///
/// Returns the number of bytes written (`floor(width/6)*16`).  Reads up to
/// 2 `u16` past the last processed Y sample and 1 past U/V (the C reference
/// itself never reads past the valid samples; the padding is only needed by
/// the SIMD kernels, but providing it keeps the two interchangeable).
pub fn v210_planar_pack_10_scalar(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) -> usize {
    let n = width / 6;
    let mut d = 0usize;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    for _ in 0..n {
        // WRITE_PIXELS(u, y, v, 10)
        let w0 = clip10(u[ui]) | (clip10(y[yi]) << 10) | (clip10(v[vi]) << 20);
        ui += 1;
        yi += 1;
        vi += 1;
        // WRITE_PIXELS(y, u, y, 10)
        let w1 = clip10(y[yi]) | (clip10(u[ui]) << 10) | (clip10(y[yi + 1]) << 20);
        yi += 2;
        ui += 1;
        // WRITE_PIXELS(v, y, u, 10)
        let w2 = clip10(v[vi]) | (clip10(y[yi]) << 10) | (clip10(u[ui]) << 20);
        vi += 1;
        yi += 1;
        ui += 1;
        // WRITE_PIXELS(y, v, y, 10)
        let w3 = clip10(y[yi]) | (clip10(v[vi]) << 10) | (clip10(y[yi + 1]) << 20);
        yi += 2;
        vi += 1;
        put_word(dst, d, w0);
        put_word(dst, d + 4, w1);
        put_word(dst, d + 8, w2);
        put_word(dst, d + 12, w3);
        d += 16;
    }
    d
}

/// `v210_planar_pack_8_c`: pack `floor(width/12)*12` pixels of planar
/// Y/U/V8 into the V210 word stream (8-bit samples, `CLIP` to `[1, 254]`).
///
/// Returns the number of bytes written (`floor(width/12)*32`).
pub fn v210_planar_pack_8_scalar(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) -> usize {
    let n = width / 12;
    let mut d = 0usize;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    for _ in 0..n {
        // two 6-pixel groups: (u,y,v) (y,u,y) (v,y,u) (y,v,y) x2
        let w0 = clip8(u[ui]) << 2 | (clip8(y[yi]) << 12) | (clip8(v[vi]) << 22);
        ui += 1;
        yi += 1;
        vi += 1;
        let w1 = clip8(y[yi]) << 2 | (clip8(u[ui]) << 12) | (clip8(y[yi + 1]) << 22);
        yi += 2;
        ui += 1;
        let w2 = clip8(v[vi]) << 2 | (clip8(y[yi]) << 12) | (clip8(u[ui]) << 22);
        vi += 1;
        yi += 1;
        ui += 1;
        let w3 = clip8(y[yi]) << 2 | (clip8(v[vi]) << 12) | (clip8(y[yi + 1]) << 22);
        yi += 2;
        vi += 1;
        let w4 = clip8(u[ui]) << 2 | (clip8(y[yi]) << 12) | (clip8(v[vi]) << 22);
        ui += 1;
        yi += 1;
        vi += 1;
        let w5 = clip8(y[yi]) << 2 | (clip8(u[ui]) << 12) | (clip8(y[yi + 1]) << 22);
        yi += 2;
        ui += 1;
        let w6 = clip8(v[vi]) << 2 | (clip8(y[yi]) << 12) | (clip8(u[ui]) << 22);
        vi += 1;
        yi += 1;
        ui += 1;
        let w7 = clip8(y[yi]) << 2 | (clip8(v[vi]) << 12) | (clip8(y[yi + 1]) << 22);
        yi += 2;
        vi += 1;
        put_word(dst, d, w0);
        put_word(dst, d + 4, w1);
        put_word(dst, d + 8, w2);
        put_word(dst, d + 12, w3);
        put_word(dst, d + 16, w4);
        put_word(dst, d + 20, w5);
        put_word(dst, d + 24, w6);
        put_word(dst, d + 28, w7);
        d += 32;
    }
    d
}

/// Row stride of the V210 encoder: `FFALIGN(width, 48) * 8 / 3`.
#[inline]
fn enc_stride(width: usize) -> usize {
    width.div_ceil(48) * 48 * 8 / 3
}

/// `line_padding = stride - ((width * 8 + 11) / 12) * 4` from
/// `v210_template.c`.
#[inline]
fn enc_line_padding(width: usize) -> usize {
    enc_stride(width) - (width * 8).div_ceil(12) * 4
}

/// The tail of one `v210_template.c` row (DEPTH=10) after `pack_line`
/// packed the first `w` pixels into `d` bytes.  Mirrors the C control flow
/// exactly, including the reused `val` and the final `memset` padding.
// Trailing index bumps mirror the C `*ptr++` side effects (see above).
#[allow(unused_assignments)]
fn enc_row_10_tail(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
    w: usize,
    d: usize,
) {
    let mut w = w;
    let mut d = d;
    let mut yi = w;
    let mut ui = w / 2;
    let mut vi = w / 2;
    while w + 5 < width {
        // WRITE_PIXELS(u, y, v, 10)
        let val = clip10(u[ui]) | (clip10(y[yi]) << 10) | (clip10(v[vi]) << 20);
        put_word(dst, d, val);
        d += 4;
        ui += 1;
        yi += 1;
        vi += 1;
        // WRITE_PIXELS(y, u, y, 10)
        let val = clip10(y[yi]) | (clip10(u[ui]) << 10) | (clip10(y[yi + 1]) << 20);
        put_word(dst, d, val);
        d += 4;
        yi += 2;
        ui += 1;
        // WRITE_PIXELS(v, y, u, 10)
        let val = clip10(v[vi]) | (clip10(y[yi]) << 10) | (clip10(u[ui]) << 20);
        put_word(dst, d, val);
        d += 4;
        vi += 1;
        yi += 1;
        ui += 1;
        // WRITE_PIXELS(y, v, y, 10)
        let val = clip10(y[yi]) | (clip10(v[vi]) << 10) | (clip10(y[yi + 1]) << 20);
        put_word(dst, d, val);
        d += 4;
        yi += 2;
        vi += 1;
        w += 6;
    }
    let mut val = 0u32;
    if w + 1 < width {
        // WRITE_PIXELS(u, y, v, 10)
        val = clip10(u[ui]) | (clip10(y[yi]) << 10) | (clip10(v[vi]) << 20);
        put_word(dst, d, val);
        d += 4;
        ui += 1;
        yi += 1;
        vi += 1;

        val = clip10(y[yi]);
        yi += 1;
        if w + 2 == width {
            put_word(dst, d, val);
            d += 4;
        }
    }
    if w + 3 < width {
        val |= (clip10(u[ui]) << 10) | (clip10(y[yi]) << 20);
        ui += 1;
        yi += 1;
        put_word(dst, d, val);
        d += 4;

        // CLIP(*v++) << (10-DEPTH) | CLIP(*y++) << (20-DEPTH) with DEPTH=10
        val = clip10(v[vi]) | (clip10(y[yi]) << 10);
        vi += 1;
        yi += 1;
        put_word(dst, d, val);
        d += 4;
    }
    // memset(dst, 0, line_padding)
    let line_padding = enc_line_padding(width);
    dst[d..d + line_padding].fill(0);
}

/// The tail of one `v210_template.c` row (DEPTH=8) after `pack_line`
/// packed the first `w` pixels into `d` bytes.
// Trailing index bumps mirror the C `*ptr++` side effects (see above).
#[allow(unused_assignments)]
fn enc_row_8_tail(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
    w: usize,
    d: usize,
) {
    let mut w = w;
    let mut d = d;
    let mut yi = w;
    let mut ui = w / 2;
    let mut vi = w / 2;
    while w + 5 < width {
        let val = clip8(u[ui]) << 2 | (clip8(y[yi]) << 12) | (clip8(v[vi]) << 22);
        put_word(dst, d, val);
        d += 4;
        ui += 1;
        yi += 1;
        vi += 1;
        let val = clip8(y[yi]) << 2 | (clip8(u[ui]) << 12) | (clip8(y[yi + 1]) << 22);
        put_word(dst, d, val);
        d += 4;
        yi += 2;
        ui += 1;
        let val = clip8(v[vi]) << 2 | (clip8(y[yi]) << 12) | (clip8(u[ui]) << 22);
        put_word(dst, d, val);
        d += 4;
        vi += 1;
        yi += 1;
        ui += 1;
        let val = clip8(y[yi]) << 2 | (clip8(v[vi]) << 12) | (clip8(y[yi + 1]) << 22);
        put_word(dst, d, val);
        d += 4;
        yi += 2;
        vi += 1;
        w += 6;
    }
    let mut val = 0u32;
    if w + 1 < width {
        val = clip8(u[ui]) << 2 | (clip8(y[yi]) << 12) | (clip8(v[vi]) << 22);
        put_word(dst, d, val);
        d += 4;
        ui += 1;
        yi += 1;
        vi += 1;

        val = clip8(y[yi]) << 2;
        yi += 1;
        if w + 2 == width {
            put_word(dst, d, val);
            d += 4;
        }
    }
    if w + 3 < width {
        val |= (clip8(u[ui]) << 12) | (clip8(y[yi]) << 22);
        ui += 1;
        yi += 1;
        put_word(dst, d, val);
        d += 4;

        // CLIP(*v++) << (10-DEPTH) | CLIP(*y++) << (20-DEPTH) with DEPTH=8
        val = (clip8(v[vi]) << 2) | (clip8(y[yi]) << 12);
        vi += 1;
        yi += 1;
        put_word(dst, d, val);
        d += 4;
    }
    let line_padding = enc_line_padding(width);
    dst[d..d + line_padding].fill(0);
}

/// One row of `v210_template.c` with `DEPTH=10`, `TYPE=uint16_t`,
/// `sample_factor=1` (the C `pack_line_10` prefix), scalar reference.
///
/// `dst` is the row's packed buffer and must be at least
/// `FFALIGN(width,48)*8/3` bytes; the trailing `line_padding` bytes are
/// zeroed exactly like the C `memset`.
pub fn v210_enc_row_10_scalar(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) {
    let d = v210_planar_pack_10_scalar(y, u, v, dst, width);
    let w = width / 6 * 6;
    enc_row_10_tail(y, u, v, dst, width, w, d);
}

/// One row of `v210_template.c` with `DEPTH=8`, `TYPE=uint8_t`,
/// `sample_factor=2` (the C `pack_line_8` prefix), scalar reference.
pub fn v210_enc_row_8_scalar(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) {
    let d = v210_planar_pack_8_scalar(y, u, v, dst, width);
    let w = width / 12 * 12;
    enc_row_8_tail(y, u, v, dst, width, w, d);
}

// ---------------------------------------------------------------------------
// runtime dispatch
// ---------------------------------------------------------------------------

/// `v210_planar_unpack`: AVX2 â†’ SSSE3 â†’ C scalar.  See the module docs for
/// the overstore contract.
pub fn v210_planar_unpack(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified by the runtime check; the kernels only
            // touch the documented (padded) regions.
            unsafe { v210_planar_unpack_avx2(src, y, u, v, width) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 verified by the runtime check.
            unsafe { v210_planar_unpack_ssse3(src, y, u, v, width) };
            return;
        }
    }
    v210_planar_unpack_scalar(src, y, u, v, width);
}

/// `decode_row`: AVX2/SSSE3 bulk unpack of the first
/// `(FFMAX(0, width-12)/12)*12` pixels + the exact C scalar tail.
pub fn v210_decode_row(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    let w = decode_prefix_width(width);
    v210_planar_unpack(src, y, u, v, w);
    decode_row_tail(src, y, u, v, width, w);
}

/// `v210_planar_pack_10`: AVX2 â†’ SSSE3 â†’ C scalar.  Returns the bytes
/// written.  See the module docs for the overread contract.
pub fn v210_planar_pack_10(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified by the runtime check.
            return unsafe { v210_planar_pack_10_avx2(y, u, v, dst, width) };
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 verified by the runtime check.
            return unsafe { v210_planar_pack_10_ssse3(y, u, v, dst, width) };
        }
    }
    v210_planar_pack_10_scalar(y, u, v, dst, width)
}

/// `v210_planar_pack_8`: AVX2 â†’ SSSE3 â†’ C scalar.  Returns the bytes
/// written.
pub fn v210_planar_pack_8(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified by the runtime check.
            return unsafe { v210_planar_pack_8_avx2(y, u, v, dst, width) };
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 verified by the runtime check.
            return unsafe { v210_planar_pack_8_ssse3(y, u, v, dst, width) };
        }
    }
    v210_planar_pack_8_scalar(y, u, v, dst, width)
}

/// One `v210_template.c` DEPTH=10 row, dispatched pack prefix + C tail.
pub fn v210_enc_row_10(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified by the runtime check.
            unsafe { v210_enc_row_10_avx2(y, u, v, dst, width) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 verified by the runtime check.
            unsafe { v210_enc_row_10_ssse3(y, u, v, dst, width) };
            return;
        }
    }
    v210_enc_row_10_scalar(y, u, v, dst, width);
}

/// One `v210_template.c` DEPTH=8 row, dispatched pack prefix + C tail.
pub fn v210_enc_row_8(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified by the runtime check.
            unsafe { v210_enc_row_8_avx2(y, u, v, dst, width) };
            return;
        }
        if has_ssse3() && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 verified by the runtime check.
            unsafe { v210_enc_row_8_ssse3(y, u, v, dst, width) };
            return;
        }
    }
    v210_enc_row_8_scalar(y, u, v, dst, width);
}

// ---------------------------------------------------------------------------
// SSSE3 / AVX2 kernels (x86_64 only)
// ---------------------------------------------------------------------------

/// `av_clip(v, 4, 1019)` for 16 `u16` lanes, exact for ALL `u16` inputs.
///
/// Unsigned clamp: `min(v, max) = v - subs_epu16(v, max)` then
/// `max(t, min) = min + subs_epu16(t, min)`.  Upstream's `pmaxsw`/`pminsw`
/// is a signed clamp and differs from the C reference for `v >= 0x8000`.
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn clip_w128(v: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSSE3 (SSE2 integer ops) verified by the caller; the
    // intrinsics below are pure register operations (no memory access).
    let min = _mm_set1_epi16(4);
    let max = _mm_set1_epi16(1019);
    let t = _mm_sub_epi16(v, _mm_subs_epu16(v, max));
    _mm_add_epi16(min, _mm_subs_epu16(t, min))
}

/// 256-bit version of [`clip_w128`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn clip_w256(v: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 verified by the caller; pure register operations.
    let min = _mm256_set1_epi16(4);
    let max = _mm256_set1_epi16(1019);
    let t = _mm256_sub_epi16(v, _mm256_subs_epu16(v, max));
    _mm256_add_epi16(min, _mm256_subs_epu16(t, min))
}

/// `v210_planar_unpack` SSSE3 kernel: 6 pixels per 16-byte load, one
/// 16-byte Y store and two 8-byte U/V stores per iteration.
///
/// # Safety
/// SSSE3 must be available.  `src` must cover
/// `floor(width/6)*6*8/3` bytes.  `y` must have 2 writable `u16` of
/// padding past `floor(width/6)*6`, `u`/`v` 1 (the asm's full-vector
/// overstore; see module docs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn v210_planar_unpack_ssse3(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3 and the padding contract above.
    // Every load/store is unaligned; the loop consumes exactly 16 bytes of
    // `src` and advances the pixel index by 6 per iteration, so all
    // accesses stay inside the documented regions.
    unsafe {
        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let up = u.as_mut_ptr();
        let vp = v.as_mut_ptr();
        // v210_mult: dw 64,4,64,4,64,4,64,4
        let mult = _mm_setr_epi16(64, 4, 64, 4, 64, 4, 64, 4);
        // v210_luma_shuf: db 8,9,0,1,2,3,12,13,4,5,6,7,-1,-1,-1,-1
        let luma_shuf = _mm_setr_epi8(
            8, 9, 0, 1, 2, 3, 12, 13, 4, 5, 6, 7, -128, -128, -128, -128,
        );
        // v210_chroma_shuf: db 0,1,8,9,6,7,-1,-1,2,3,4,5,12,13,-1,-1
        let chroma_shuf = _mm_setr_epi8(
            0, 1, 8, 9, 6, 7, -128, -128, 2, 3, 4, 5, 12, 13, -128, -128,
        );
        let nchunks = width / 6;
        let mut woff = 0usize;
        let mut p = 0usize;
        for _ in 0..nchunks {
            // movu m0, [srcq]
            let m0 = _mm_loadu_si128(sp.add(woff) as *const __m128i);
            // pmullw m1, m0, m3 ; psrlw m1, 6  -> 1st/3rd samples
            let m1 = _mm_srli_epi16(_mm_mullo_epi16(m0, mult), 6);
            // pslld m0, 12 ; psrld m0, 22    -> 2nd sample
            let m0 = _mm_srli_epi32(_mm_slli_epi32(m0, 12), 22);
            // shufps m2, m1, m0, 0x8d ; pshufb m2, m4
            let m2 = _mm_castps_si128(_mm_shuffle_ps(
                _mm_castsi128_ps(m1),
                _mm_castsi128_ps(m0),
                0x8d,
            ));
            let m2 = _mm_shuffle_epi8(m2, luma_shuf);
            _mm_storeu_si128(yp.add(p) as *mut __m128i, m2);
            // shufps m1, m0, 0xd8 ; pshufb m1, m5
            let m1 = _mm_castps_si128(_mm_shuffle_ps(
                _mm_castsi128_ps(m1),
                _mm_castsi128_ps(m0),
                0xd8,
            ));
            let m1 = _mm_shuffle_epi8(m1, chroma_shuf);
            // movq [uq+wq], m1 ; movhps [vq+wq], m1
            _mm_storel_epi64(up.add(p / 2) as *mut __m128i, m1);
            let hi = _mm_unpackhi_epi64(m1, m1);
            _mm_storel_epi64(vp.add(p / 2) as *mut __m128i, hi);
            woff += 16;
            p += 6;
        }
    }
}

/// `v210_planar_unpack` AVX2 kernel: 12 pixels per 32-byte load, one
/// 32-byte Y store and two 16-byte U/V stores per iteration; a possible
/// 6-pixel remainder (`width % 12 >= 6`) is handled with the SSSE3 step so
/// the kernel always covers `floor(width/6)*6` pixels like the C code.
///
/// # Safety
/// AVX2 must be available.  `src` must cover
/// `floor(width/12)*12*8/3 + (width%12>=6 ? 16 : 0)` bytes.  `y` must have
/// 4 writable `u16` of padding past the processed region, `u`/`v` 2 (the
/// asm's full-vector overstore; see module docs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v210_planar_unpack_avx2(
    src: &[u8],
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    width: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and the padding contract above.
    // Unaligned loads/stores only; the loop consumes exactly 32 bytes of
    // `src` and advances 12 pixels per iteration.
    unsafe {
        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let up = u.as_mut_ptr();
        let vp = v.as_mut_ptr();
        let mult = _mm256_setr_epi16(
            64, 4, 64, 4, 64, 4, 64, 4, 64, 4, 64, 4, 64, 4, 64, 4,
        );
        // v210_luma_shuf_avx2: db 0,1,4,5,6,7,8,9,12,13,14,15,-1,-1,-1,-1
        let luma_shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 1, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, -128, -128, -128, -128,
        ));
        // v210_chroma_shuf_avx2: db 0,1,4,5,10,11,-1,-1,2,3,8,9,12,13,-1,-1
        let chroma_shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 1, 4, 5, 10, 11, -128, -128, 2, 3, 8, 9, 12, 13, -128, -128,
        ));
        // v210_luma_permute: dd 0,1,2,4,5,6,7,7
        let luma_permute = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 7, 7);
        // v210_chroma_shuf2: db 0,1,2,3,4,5,8,9,10,11,12,13,-1,-1,-1,-1
        let chroma_shuf2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -128, -128, -128, -128,
        ));
        let nchunks = width / 12;
        let mut woff = 0usize;
        let mut p = 0usize;
        for _ in 0..nchunks {
            // movu m0, [srcq]
            let m0 = _mm256_loadu_si256(sp.add(woff) as *const __m256i);
            let m1 = _mm256_srli_epi16(_mm256_mullo_epi16(m0, mult), 6);
            let m0 = _mm256_srli_epi32(_mm256_slli_epi32(m0, 12), 22);
            // vpblendd m2, m1, m0, 0x55 ; pshufb m2, m4 ; vpermd m2, m6, m2
            let m2 = _mm256_blend_epi32(m1, m0, 0x55);
            let m2 = _mm256_shuffle_epi8(m2, luma_shuf);
            let m2 = _mm256_permutevar8x32_epi32(m2, luma_permute);
            _mm256_storeu_si256(yp.add(p) as *mut __m256i, m2);
            // vpblendd m1, m1, m0, 0xaa ; pshufb ; vpermq 0xd8 ; pshufb
            let m1 = _mm256_blend_epi32(m1, m0, 0xaa);
            let m1 = _mm256_shuffle_epi8(m1, chroma_shuf);
            let m1 = _mm256_permute4x64_epi64(m1, 0xd8);
            let m1 = _mm256_shuffle_epi8(m1, chroma_shuf2);
            // movu [uq+wq], xm1 ; vextracti128 [vq+wq], m1, 1
            _mm_storeu_si128(
                up.add(p / 2) as *mut __m128i,
                _mm256_castsi256_si128(m1),
            );
            let hi = _mm256_extracti128_si256(m1, 1);
            _mm_storeu_si128(vp.add(p / 2) as *mut __m128i, hi);
            woff += 32;
            p += 12;
        }
        // 6-pixel remainder with the SSSE3 step (matches the C coverage).
        let rem = width % 12;
        if rem >= 6 {
            let src_tail = &src[woff..];
            let (_, y_tail) = y.split_at_mut(p);
            let (_, u_tail) = u.split_at_mut(p / 2);
            let (_, v_tail) = v.split_at_mut(p / 2);
            // SAFETY: same contract as the SSSE3 kernel; `p` pixels were
            // already processed, `src[woff..]` holds the remaining packed
            // words.  AVX2 implies SSSE3 at runtime.
            v210_planar_unpack_ssse3(src_tail, y_tail, u_tail, v_tail, rem);
        }
    }
}

/// `v210_planar_pack_10` SSSE3 kernel: 6 pixels per 16-byte store.
///
/// # Safety
/// SSSE3 must be available.  `y` must have 2 readable `u16` of padding
/// past `floor(width/6)*6`, `u`/`v` 1 (the asm's overread; see module
/// docs).  `dst` must cover `floor(width/6)*16` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn v210_planar_pack_10_ssse3(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) -> usize {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3 and the padding contract above.
    // Unaligned loads/stores only; the loop writes exactly 16 bytes per
    // 6-pixel iteration.
    unsafe {
        let yp = y.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();
        let dp = dst.as_mut_ptr();
        // v210_enc_luma_mult_10: times 2 dw 4,1,16,4,1,16,0,0
        let luma_mult = _mm_setr_epi16(4, 1, 16, 4, 1, 16, 0, 0);
        // v210_enc_luma_shuf_10: times 2 db -1,0,1,-1,2,3,4,5,-1,6,7,-1,8,9,10,11
        let luma_shuf = _mm_setr_epi8(
            -128, 0, 1, -128, 2, 3, 4, 5, -128, 6, 7, -128, 8, 9, 10, 11,
        );
        // v210_enc_chroma_mult_10: times 2 dw 1,4,16,0,16,1,4,0
        let chroma_mult = _mm_setr_epi16(1, 4, 16, 0, 16, 1, 4, 0);
        // v210_enc_chroma_shuf_10: times 2 db 0,1,8,9,-1,2,3,-1,10,11,4,5,-1,12,13,-1
        let chroma_shuf = _mm_setr_epi8(
            0, 1, 8, 9, -128, 2, 3, -128, 10, 11, 4, 5, -128, 12, 13, -128,
        );
        let nchunks = width / 6;
        let mut p = 0usize;
        let mut d = 0usize;
        for _ in 0..nchunks {
            // movu xm0, [yq+2*widthq] ; CLIPW
            let yv = _mm_loadu_si128(yp.add(p) as *const __m128i);
            let yv = clip_w128(yv);
            // movq xm1, [uq+widthq] ; movhps xm1, [vq+widthq] ; CLIPW
            let ulo = _mm_loadl_epi64(up.add(p / 2) as *const __m128i);
            let vlo = _mm_loadl_epi64(vp.add(p / 2) as *const __m128i);
            let uv = _mm_unpacklo_epi64(ulo, vlo);
            let uv = clip_w128(uv);
            let yv = _mm_shuffle_epi8(_mm_mullo_epi16(yv, luma_mult), luma_shuf);
            let uv = _mm_shuffle_epi8(_mm_mullo_epi16(uv, chroma_mult), chroma_shuf);
            // por m0, m1 ; movu [dstq], m0
            let out = _mm_or_si128(yv, uv);
            _mm_storeu_si128(dp.add(d) as *mut __m128i, out);
            p += 6;
            d += 16;
        }
        d
    }
}

/// `v210_planar_pack_10` AVX2 kernel: 12 pixels per 32-byte store; a
/// possible 6-pixel remainder is handled with the SSSE3 step.
///
/// # Safety
/// AVX2 must be available.  `y` must have 2 readable `u16` of padding
/// past `floor(width/6)*6`, `u`/`v` 1.  `dst` must cover
/// `floor(width/6)*16` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v210_planar_pack_10_avx2(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) -> usize {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and the padding contract above.
    // Unaligned loads/stores only; the loop writes exactly 32 bytes per
    // 12-pixel iteration.
    unsafe {
        let yp = y.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();
        let dp = dst.as_mut_ptr();
        let mult = _mm256_setr_epi16(
            4, 1, 16, 4, 1, 16, 0, 0, 4, 1, 16, 4, 1, 16, 0, 0,
        );
        let luma_shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -128, 0, 1, -128, 2, 3, 4, 5, -128, 6, 7, -128, 8, 9, 10, 11,
        ));
        let chroma_mult = _mm256_setr_epi16(
            1, 4, 16, 0, 16, 1, 4, 0, 1, 4, 16, 0, 16, 1, 4, 0,
        );
        let chroma_shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 1, 8, 9, -128, 2, 3, -128, 10, 11, 4, 5, -128, 12, 13, -128,
        ));
        let nchunks = width / 12;
        let mut p = 0usize;
        let mut d = 0usize;
        for _ in 0..nchunks {
            // movu xm0, [yq+2*widthq] ; vinserti128 m0, m0, [yq+...+12], 1
            let ylo = _mm_loadu_si128(yp.add(p) as *const __m128i);
            let yhi = _mm_loadu_si128(yp.add(p + 6) as *const __m128i);
            let yv = _mm256_inserti128_si256(_mm256_castsi128_si256(ylo), yhi, 1);
            let yv = clip_w256(yv);
            // movq/movhps low + high chroma lanes (offset +6 bytes = 3 u16)
            let ulo = _mm_unpacklo_epi64(
                _mm_loadl_epi64(up.add(p / 2) as *const __m128i),
                _mm_loadl_epi64(vp.add(p / 2) as *const __m128i),
            );
            let uhi = _mm_unpacklo_epi64(
                _mm_loadl_epi64(up.add(p / 2 + 3) as *const __m128i),
                _mm_loadl_epi64(vp.add(p / 2 + 3) as *const __m128i),
            );
            let uv = _mm256_inserti128_si256(_mm256_castsi128_si256(ulo), uhi, 1);
            let uv = clip_w256(uv);
            let yv = _mm256_shuffle_epi8(_mm256_mullo_epi16(yv, mult), luma_shuf);
            let uv = _mm256_shuffle_epi8(_mm256_mullo_epi16(uv, chroma_mult), chroma_shuf);
            let out = _mm256_or_si256(yv, uv);
            _mm256_storeu_si256(dp.add(d) as *mut __m256i, out);
            p += 12;
            d += 32;
        }
        let rem = width % 12;
        if rem >= 6 {
            let (_, y_tail) = y.split_at(p);
            let (_, u_tail) = u.split_at(p / 2);
            let (_, v_tail) = v.split_at(p / 2);
            let dst_tail = &mut dst[d..];
            // SAFETY: same contract as the SSSE3 kernel.  AVX2 implies
            // SSSE3 at runtime.
            d += v210_planar_pack_10_ssse3(y_tail, u_tail, v_tail, dst_tail, rem);
        }
        d
    }
}

/// `v210_planar_pack_8` SSSE3 kernel: 12 pixels per 32-byte store (two
/// 16-byte halves).
///
/// # Safety
/// SSSE3 must be available.  `y` must have 4 readable bytes of padding
/// past `floor(width/12)*12`, `u`/`v` 2.  `dst` must cover
/// `floor(width/12)*32` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn v210_planar_pack_8_ssse3(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) -> usize {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSSE3 and the padding contract above.
    // Unaligned loads/stores only; the loop writes exactly 32 bytes per
    // 12-pixel iteration.
    unsafe {
        let yp = y.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();
        let dp = dst.as_mut_ptr();
        // v210_enc_min_8 = pb_1, v210_enc_max_8 = pb_FE
        let min8 = _mm_set1_epi8(1);
        let max8 = _mm_set1_epi8(0xFEu8 as i8);
        let zero = _mm_setzero_si128();
        // v210_enc_luma_shuf_8: times 2 db 6,-1,7,-1,8,-1,9,-1,10,-1,11,-1,-1,-1,-1,-1
        let luma_shuf8 = _mm_setr_epi8(
            6, -128, 7, -128, 8, -128, 9, -128, 10, -128, 11, -128, -128, -128,
            -128, -128,
        );
        // v210_enc_luma_mult_8: times 2 dw 16,4,64,16,4,64,0,0
        let luma_mult8 = _mm_setr_epi16(16, 4, 64, 16, 4, 64, 0, 0);
        // v210_enc_chroma_shuf1_8: times 2 db 0,-1,1,-1,2,-1,3,-1,8,-1,9,-1,10,-1,11,-1
        let chroma_shuf1_8 = _mm_setr_epi8(
            0, -128, 1, -128, 2, -128, 3, -128, 8, -128, 9, -128, 10, -128,
            11, -128,
        );
        // v210_enc_chroma_shuf2_8: times 2 db 3,-1,4,-1,5,-1,7,-1,11,-1,12,-1,13,-1,15,-1
        let chroma_shuf2_8 = _mm_setr_epi8(
            3, -128, 4, -128, 5, -128, 7, -128, 11, -128, 12, -128, 13, -128,
            15, -128,
        );
        // v210_enc_chroma_mult_8: times 2 dw 4,16,64,0,64,4,16,0
        let chroma_mult8 = _mm_setr_epi16(4, 16, 64, 0, 64, 4, 16, 0);
        // v210_enc_luma_shuf_10 / v210_enc_chroma_shuf_10 (shared with the
        // 10-bit packer: the 8-bit path reuses them after the byte shuffles).
        let luma_shuf = _mm_setr_epi8(
            -128, 0, 1, -128, 2, 3, 4, 5, -128, 6, 7, -128, 8, 9, 10, 11,
        );
        let chroma_shuf = _mm_setr_epi8(
            0, 1, 8, 9, -128, 2, 3, -128, 10, 11, 4, 5, -128, 12, 13, -128,
        );
        let nchunks = width / 12;
        let mut p = 0usize;
        let mut d = 0usize;
        for _ in 0..nchunks {
            // movu xm1, [yq+widthq*2] ; CLIPUB
            let yb = _mm_loadu_si128(yp.add(p) as *const __m128i);
            let yb = _mm_min_epu8(_mm_max_epu8(yb, min8), max8);
            // punpcklbw m0, m1, m6 ; pshufb m1, [v210_enc_luma_shuf_8]
            let ylo = _mm_unpacklo_epi8(yb, zero);
            let yhi = _mm_shuffle_epi8(yb, luma_shuf8);
            let ylo = _mm_shuffle_epi8(_mm_mullo_epi16(ylo, luma_mult8), luma_shuf);
            let yhi = _mm_shuffle_epi8(_mm_mullo_epi16(yhi, luma_mult8), luma_shuf);
            // movq xm3, [uq+widthq] ; movhps xm3, [vq+widthq] ; CLIPUB
            let uvb = _mm_unpacklo_epi64(
                _mm_loadl_epi64(up.add(p / 2) as *const __m128i),
                _mm_loadl_epi64(vp.add(p / 2) as *const __m128i),
            );
            let uvb = _mm_min_epu8(_mm_max_epu8(uvb, min8), max8);
            let c1 = _mm_shuffle_epi8(uvb, chroma_shuf1_8);
            let c2 = _mm_shuffle_epi8(uvb, chroma_shuf2_8);
            let c1 = _mm_shuffle_epi8(_mm_mullo_epi16(c1, chroma_mult8), chroma_shuf);
            let c2 = _mm_shuffle_epi8(_mm_mullo_epi16(c2, chroma_mult8), chroma_shuf);
            // por m0, m2 ; por m1, m3 ; movu [dstq], xm0 ; movu [dstq+16], xm1
            let out0 = _mm_or_si128(ylo, c1);
            let out1 = _mm_or_si128(yhi, c2);
            _mm_storeu_si128(dp.add(d) as *mut __m128i, out0);
            _mm_storeu_si128(dp.add(d + 16) as *mut __m128i, out1);
            p += 12;
            d += 32;
        }
        d
    }
}

/// `v210_planar_pack_8` AVX2 kernel (`v210_planar_pack_8_new`): 12 pixels
/// per 32-byte store via `vpermd` + `pshufb` + `pmaddubsw`.
///
/// # Safety
/// AVX2 must be available.  `y` must have 4 readable bytes of padding
/// past `floor(width/12)*12`, `u`/`v` 2.  `dst` must cover
/// `floor(width/12)*32` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v210_planar_pack_8_avx2(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) -> usize {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and the padding contract above.
    // Unaligned loads/stores only; the loop writes exactly 32 bytes per
    // 12-pixel iteration.
    unsafe {
        let yp = y.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();
        let dp = dst.as_mut_ptr();
        let min8 = _mm256_set1_epi8(1);
        let max8 = _mm256_set1_epi8(0xFEu8 as i8);
        // v210enc_8_permd: dd 0,1,4,5,1,2,5,6
        let permd = _mm256_setr_epi32(0, 1, 4, 5, 1, 2, 5, 6);
        // v210enc_8_shufb (32 bytes, distinct per lane)
        let shufb = _mm256_setr_epi8(
            0, 8, 1, -128, 9, 2, 10, -128, 3, 11, 4, -128, 12, 5, 13, -128, 2, 10,
            3, -128, 11, 4, 12, -128, 5, 13, 6, -128, 14, 7, 15, -128,
        );
        // v210enc_8_mult: db 4,0,64,0  ->  dword 0x00400004
        let mult = _mm256_set1_epi32(0x0040_0004);
        // v210enc_8_mask: dd 255<<12
        let mask = _mm256_set1_epi32(255 << 12);
        let nchunks = width / 12;
        let mut p = 0usize;
        let mut d = 0usize;
        for _ in 0..nchunks {
            // movq xm0, [uq+widthq] ; movq xm1, [vq+widthq] ;
            // punpcklbw xm1, xm0, xm1 ; vinserti128 m1, m1, [yq+2*widthq], 1
            let ulo = _mm_loadl_epi64(up.add(p / 2) as *const __m128i);
            let vlo = _mm_loadl_epi64(vp.add(p / 2) as *const __m128i);
            let uv = _mm_unpacklo_epi8(ulo, vlo);
            let yb = _mm_loadu_si128(yp.add(p) as *const __m128i);
            let m1 = _mm256_inserti128_si256(_mm256_castsi128_si256(uv), yb, 1);
            // vpermd m1, m2, m1 ; pshufb m1, m7 ; CLIPUB
            let m1 = _mm256_permutevar8x32_epi32(m1, permd);
            let m1 = _mm256_shuffle_epi8(m1, shufb);
            let m1 = _mm256_min_epu8(_mm256_max_epu8(m1, min8), max8);
            // pmaddubsw m0, m1, m3 ; pslld m1, 4 ; pand m1, m6 ; por
            let m0 = _mm256_maddubs_epi16(m1, mult);
            let m1 = _mm256_slli_epi32(m1, 4);
            let m1 = _mm256_and_si256(m1, mask);
            let out = _mm256_or_si256(m0, m1);
            _mm256_storeu_si256(dp.add(d) as *mut __m256i, out);
            p += 12;
            d += 32;
        }
        d
    }
}

// ---------------------------------------------------------------------------
// dispatched full-row encoder helpers (pack prefix + C tail)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v210_enc_row_10_avx2(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) {
    // SAFETY: AVX2 verified by the caller; pack prefix + C tail.
    //
    // The AVX2 pack_10 kernel covers `floor(width/6)*6` pixels (12-pixel
    // AVX2 chunks plus the SSSE3 6-pixel remainder step), so the tail must
    // start at `width/6*6`, not `width/12*12`.
    unsafe {
        let d = v210_planar_pack_10_avx2(y, u, v, dst, width);
        let w = width / 6 * 6;
        enc_row_10_tail(y, u, v, dst, width, w, d);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn v210_enc_row_10_ssse3(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    dst: &mut [u8],
    width: usize,
) {
    // SAFETY: SSSE3 verified by the caller; pack prefix + C tail.
    unsafe {
        let d = v210_planar_pack_10_ssse3(y, u, v, dst, width);
        let w = width / 6 * 6;
        enc_row_10_tail(y, u, v, dst, width, w, d);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v210_enc_row_8_avx2(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) {
    // SAFETY: AVX2 verified by the caller; pack prefix + C tail.
    unsafe {
        let d = v210_planar_pack_8_avx2(y, u, v, dst, width);
        let w = width / 12 * 12;
        enc_row_8_tail(y, u, v, dst, width, w, d);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn v210_enc_row_8_ssse3(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
) {
    // SAFETY: SSSE3 verified by the caller; pack prefix + C tail.
    unsafe {
        let d = v210_planar_pack_8_ssse3(y, u, v, dst, width);
        let w = width / 12 * 12;
        enc_row_8_tail(y, u, v, dst, width, w, d);
    }
}

// ---------------------------------------------------------------------------
// unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG (Numerical Recipes constants).
    fn pattern(n: usize, seed: u32) -> Vec<u32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                s
            })
            .collect()
    }

    fn packed_bytes(words: &[u32]) -> Vec<u8> {
        let mut v = Vec::with_capacity(words.len() * 4);
        for w in words {
            v.extend_from_slice(&w.to_le_bytes());
        }
        v
    }

    /// Independent naive decode of the V210 sample stream.  The stream is
    /// the period-4 sequence `u, y, v, y` (one U/V pair per two pixels):
    /// stream index `4k` -> `u[k]`, `4k+1` -> `y[2k]`, `4k+2` -> `v[k]`,
    /// `4k+3` -> `y[2k+1]`.  Decodes `width` pixels (the first
    /// `width + 2*ceil(width/2)` stream samples).
    fn naive_decode(words: &[u32], width: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let nc = (width + 1) / 2;
        let mut y = vec![0u16; width];
        let mut u = vec![0u16; nc];
        let mut v = vec![0u16; nc];
        let mut yi = 0usize;
        let mut ui = 0usize;
        let mut vi = 0usize;
        let mut idx = 0usize; // stream sample index
        let mut si = 0usize; // word index
        while yi < width || ui < nc || vi < nc {
            let w = words[si];
            si += 1;
            for s in 0..3 {
                let sample = (w >> (10 * s)) & 0x3FF;
                match idx % 4 {
                    0 => {
                        if ui < nc {
                            u[ui] = sample as u16;
                            ui += 1;
                        }
                    }
                    1 | 3 => {
                        if yi < width {
                            y[yi] = sample as u16;
                            yi += 1;
                        }
                    }
                    _ => {
                        if vi < nc {
                            v[vi] = sample as u16;
                            vi += 1;
                        }
                    }
                }
                idx += 1;
            }
        }
        (y, u, v)
    }

    #[test]
    fn scalar_unpack_matches_naive() {
        for width in [0usize, 1, 5, 6, 7, 11, 12, 13, 17, 18, 19, 24, 25, 36] {
            let nwords = width.div_ceil(3) * 2 + 4;
            let words = pattern(nwords, width as u32 + 1);
            let src = packed_bytes(&words);
            let n = width / 6 * 6;
            let mut y = vec![0u16; n + 8];
            let mut u = vec![0u16; n / 2 + 8];
            let mut v = vec![0u16; n / 2 + 8];
            v210_planar_unpack_scalar(&src, &mut y, &mut u, &mut v, width);
            let (ny, nu, nv) = naive_decode(&words, n);
            assert_eq!(&y[..n], &ny[..], "width={width}");
            assert_eq!(&u[..n / 2], &nu[..], "width={width}");
            assert_eq!(&v[..n / 2], &nv[..], "width={width}");
        }
    }

    #[test]
    fn scalar_pack_roundtrip() {
        for width in [6usize, 12, 18, 24, 30, 48] {
            let nc = width / 2;
            let mut vals = pattern(width + 2 * nc + 8, width as u32);
            for x in vals.iter_mut() {
                *x = (*x % 1016) + 4; // valid 10-bit domain [4, 1019]
            }
            let y: Vec<u16> = vals[..width].iter().map(|&x| x as u16).collect();
            let u: Vec<u16> = vals[width..width + nc].iter().map(|&x| x as u16).collect();
            let v: Vec<u16> = vals[width + nc..width + 2 * nc]
                .iter()
                .map(|&x| x as u16)
                .collect();
            let mut dst = vec![0u8; width / 6 * 16 + 64];
            let d = v210_planar_pack_10_scalar(&y, &u, &v, &mut dst, width);
            assert_eq!(d, width / 6 * 16);
            let mut y2 = vec![0u16; width + 8];
            let mut u2 = vec![0u16; width / 2 + 8];
            let mut v2 = vec![0u16; width / 2 + 8];
            v210_planar_unpack_scalar(&dst[..d], &mut y2, &mut u2, &mut v2, width);
            assert_eq!(&y2[..width], &y[..], "width={width}");
            assert_eq!(&u2[..width / 2], &u[..], "width={width}");
            assert_eq!(&v2[..width / 2], &v[..], "width={width}");
        }
    }

    #[test]
    fn decode_row_scalar_small_widths() {
        // width 0..=40: decode_row must produce exactly width valid pixels.
        for width in 0..=40usize {
            let nwords = width.div_ceil(3) * 2 + 8;
            let words = pattern(nwords, width as u32 + 7);
            let src = packed_bytes(&words);
            let nc = (width + 1) / 2;
            let mut y = vec![0u16; width + 8];
            let mut u = vec![0u16; nc + 8];
            let mut v = vec![0u16; nc + 8];
            v210_decode_row_scalar(&src, &mut y, &mut u, &mut v, width);
            let (ny, nu, nv) = naive_decode(&words, width);
            assert_eq!(&y[..width], &ny[..], "width={width}");
            assert_eq!(&u[..nc], &nu[..], "width={width}");
            assert_eq!(&v[..nc], &nv[..], "width={width}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_matches_scalar_small() {
        if !std::is_x86_feature_detected!("ssse3") {
            return;
        }
        for width in [0usize, 1, 5, 6, 7, 11, 12, 13, 17, 18, 19, 24, 25, 36, 48] {
            let nwords = width.div_ceil(3) * 2 + 8;
            let words = pattern(nwords, width as u32 + 3);
            let src = packed_bytes(&words);
            let n = width / 6 * 6;
            let mut ys = vec![0u16; n + 8];
            let mut us = vec![0u16; n / 2 + 8];
            let mut vs = vec![0u16; n / 2 + 8];
            v210_planar_unpack_scalar(&src, &mut ys, &mut us, &mut vs, width);
            let mut yd = vec![0u16; n + 8];
            let mut ud = vec![0u16; n / 2 + 8];
            let mut vd = vec![0u16; n / 2 + 8];
            v210_planar_unpack(&src, &mut yd, &mut ud, &mut vd, width);
            assert_eq!(&yd[..n], &ys[..n], "unpack width={width}");
            assert_eq!(&ud[..n / 2], &us[..n / 2], "unpack width={width}");
            assert_eq!(&vd[..n / 2], &vs[..n / 2], "unpack width={width}");

            let mut y = vec![0u16; width + 8];
            let mut u = vec![0u16; n / 2 + 8];
            let mut v = vec![0u16; n / 2 + 8];
            for (i, x) in y.iter_mut().enumerate() {
                *x = ((i as u32 * 37) % 1016 + 4) as u16;
            }
            for (i, x) in u.iter_mut().enumerate() {
                *x = ((i as u32 * 53) % 1016 + 4) as u16;
            }
            for (i, x) in v.iter_mut().enumerate() {
                *x = ((i as u32 * 71) % 1016 + 4) as u16;
            }
            let mut d0 = vec![0u8; width / 6 * 16 + 64];
            let mut d1 = vec![0u8; width / 6 * 16 + 64];
            let s0 = v210_planar_pack_10_scalar(&y, &u, &v, &mut d0, width);
            let s1 = v210_planar_pack_10(&y, &u, &v, &mut d1, width);
            assert_eq!(s0, s1, "pack10 width={width}");
            assert_eq!(&d0[..s0], &d1[..s0], "pack10 width={width}");
        }
    }
}
