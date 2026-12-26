//! `libavcodec/h264idct.c` + `libavcodec/h264idct_template.c` - literal port.
//!
//! H.264 4x4 / 8x8 inverse DCT (`idct_add`, `idct8_add`, the `dc_add` variants
//! and the `add16` / `add16intra` / `add8` / `add8_422` / `add8_add4`
//! block-loop drivers) instantiated for `BIT_DEPTH` 8, 9, 10, 12 and 14, plus
//! the luma / chroma DC dequant+IDCT helpers (`PIXELSIZE` 8 and 16).
//!
//! # Semantics (from `bit_depth_template.c` and `libavutil/internal.h`)
//!
//! * `BIT_DEPTH == 8`: `pixel = u8`, `dctcoef = i16`,
//!   `av_clip_pixel = av_clip_uint8`.
//! * `BIT_DEPTH > 8`: `pixel = u16`, `dctcoef = i32`,
//!   `av_clip_pixel = av_clip_uintp2(a, BIT_DEPTH)`.
//! * `SUINT` is `unsigned` in production builds, so every butterfly
//!   intermediate is a **wrapping 32-bit** value. Rust reproduces this with
//!   `wrapping_*` on `u32`; the C `(unsigned)` / `(SUINT)` casts are the
//!   `DctCoef::bits` sign-extension (i16) / bit-reinterpretation (i32).
//! * Stores into `dctcoef` truncate to the low 16 bits (i16) or reinterpret
//!   the 32 bits (i32) - exactly what `DctCoef::from_bits` does.
//! * The final `(int)(z0 + z3) >> 6` is an **arithmetic** shift of the wrapped
//!   `u32` reinterpreted as `i32`.
//! * `stride` is in **bytes**; for `BIT_DEPTH > 8` the C does
//!   `stride >>= sizeof(pixel) - 1` (i.e. `>> 1`) to get a pixel stride. The
//!   destination buffer is always a byte slice (`u8`), matching the C
//!   `uint8_t *` signature; high-bit-depth pixels are native-endian `u16`.
//!
//! # Documented limits
//!
//! * The coefficient buffer is a safe slice. The primitive 4x4 / 8x8 kernels
//!   take exactly 16 / 64 coefficients (the C `memset` zeroes exactly that
//!   many); the block-loop drivers take a slice of at least `16 * 16` (or
//!   `16 * 16` for the 8x8 driver) coefficients and address each sub-block at
//!   `i * 16` (the H.264 macroblock layout).
//! * The C functions read/write past the slice on malformed arguments; the
//!   safe port panics instead (slice bounds). Valid inputs are identical.
//! * Architecture SIMD overrides (`x86` / `arm` / ...) are not ported; the C
//!   reference kernels are bit-exact with them for all valid inputs.
//! * `ff_h264_idct_add8` / `ff_h264_idct_add8_422` take `dest: &mut [&mut [u8]; 2]`
//!   (the C `uint8_t **dest` with two planes).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::missing_panics_doc,
    clippy::too_many_arguments
)]

/// `scan8` from `libavcodec/h264_parse.h` (`16 * 3 + 3` entries).
///
/// The zig-zag-to-raster map used by the block-loop drivers to look up the
/// `nnzc` of the i-th 4x4 block inside the 5x8 (or 15x8) neighbour grid.
pub const SCAN8: [u8; 51] = [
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

/// `av_clip_uint8_c` (`libavutil/common.h`).
#[inline]
fn av_clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clip_uintp2_c` (`libavutil/common.h`).
#[inline]
fn av_clip_uintp2(a: i32, p: u32) -> u32 {
    let mask = (1u32 << p) - 1;
    if (a as u32) & !mask != 0 {
        (((!a) >> 31) as u32) & mask
    } else {
        a as u32
    }
}

/// Coefficient type of the H.264 IDCT: `i16` for 8-bit, `i32` for >8-bit.
///
/// `bits` reproduces the C integer promotion followed by the `(unsigned)` /
/// `(SUINT)` cast: sign-extend to 32 bits then reinterpret (i16) or plain
/// bit-reinterpretation (i32). `from_bits` reproduces the store into
/// `dctcoef` (truncate / reinterpret).
trait DctCoef: Copy {
    fn bits(self) -> u32;
    fn from_bits(u: u32) -> Self;
}

impl DctCoef for i16 {
    #[inline]
    fn bits(self) -> u32 {
        self as i32 as u32
    }
    #[inline]
    fn from_bits(u: u32) -> Self {
        u as i16
    }
}

impl DctCoef for i32 {
    #[inline]
    fn bits(self) -> u32 {
        self as u32
    }
    #[inline]
    fn from_bits(u: u32) -> Self {
        u as i32
    }
}

/// Read pixel `i` (pixel index, not byte) from a byte buffer.
#[inline(always)]
fn px_rd<const BD: u32>(b: &[u8], i: isize) -> i32 {
    if BD == 8 {
        b[i as usize] as i32
    } else {
        let j = i as usize * 2;
        u16::from_ne_bytes([b[j], b[j + 1]]) as i32
    }
}

/// Write pixel `i` (pixel index) into a byte buffer, clipped to the bit depth.
#[inline(always)]
fn px_wr<const BD: u32>(b: &mut [u8], i: isize, v: i32) {
    if BD == 8 {
        b[i as usize] = av_clip_uint8(v);
    } else {
        let x = av_clip_uintp2(v, BD) as u16;
        let j = i as usize * 2;
        let e = x.to_ne_bytes();
        b[j] = e[0];
        b[j + 1] = e[1];
    }
}

/// `stride >>= sizeof(pixel) - 1`: bytes for 8-bit, pixels for >8-bit.
#[inline(always)]
fn pix_stride<const BD: u32>(stride: isize) -> isize {
    if BD == 8 {
        stride
    } else {
        stride >> 1
    }
}

/// `ff_h264_idct_add` (4x4, add to dst, then zero the 16 coefficients).
fn idct_add_impl<T: DctCoef, const BD: u32>(dst: &mut [u8], block: &mut [T], stride: isize) {
    let ps = pix_stride::<BD>(stride);

    block[0] = T::from_bits(block[0].bits().wrapping_add(1 << 5));

    for i in 0..4 {
        let z0 = block[i].bits().wrapping_add(block[i + 4 * 2].bits());
        let z1 = block[i].bits().wrapping_sub(block[i + 4 * 2].bits());
        let z2 = (block[i + 4 * 1].bits() as i32 >> 1) as u32;
        let z2 = z2.wrapping_sub(block[i + 4 * 3].bits());
        let z3 = block[i + 4 * 1].bits().wrapping_add((block[i + 4 * 3].bits() as i32 >> 1) as u32);

        block[i + 4 * 0] = T::from_bits(z0.wrapping_add(z3));
        block[i + 4 * 1] = T::from_bits(z1.wrapping_add(z2));
        block[i + 4 * 2] = T::from_bits(z1.wrapping_sub(z2));
        block[i + 4 * 3] = T::from_bits(z0.wrapping_sub(z3));
    }

    for i in 0..4 {
        let z0 = block[0 + 4 * i].bits().wrapping_add(block[2 + 4 * i].bits());
        let z1 = block[0 + 4 * i].bits().wrapping_sub(block[2 + 4 * i].bits());
        let z2 = (block[1 + 4 * i].bits() as i32 >> 1) as u32;
        let z2 = z2.wrapping_sub(block[3 + 4 * i].bits());
        let z3 = block[1 + 4 * i].bits().wrapping_add((block[3 + 4 * i].bits() as i32 >> 1) as u32);

        let v0 = (z0.wrapping_add(z3) as i32) >> 6;
        let v1 = (z1.wrapping_add(z2) as i32) >> 6;
        let v2 = (z1.wrapping_sub(z2) as i32) >> 6;
        let v3 = (z0.wrapping_sub(z3) as i32) >> 6;
        let c = i as isize;
        let p = px_rd::<BD>(dst, c + 0 * ps);
        px_wr::<BD>(dst, c + 0 * ps, p + v0);
        let p = px_rd::<BD>(dst, c + 1 * ps);
        px_wr::<BD>(dst, c + 1 * ps, p + v1);
        let p = px_rd::<BD>(dst, c + 2 * ps);
        px_wr::<BD>(dst, c + 2 * ps, p + v2);
        let p = px_rd::<BD>(dst, c + 3 * ps);
        px_wr::<BD>(dst, c + 3 * ps, p + v3);
    }

    block[..16].fill(T::from_bits(0));
}

/// `ff_h264_idct8_add` (8x8, add to dst, then zero the 64 coefficients).
fn idct8_add_impl<T: DctCoef, const BD: u32>(dst: &mut [u8], block: &mut [T], stride: isize) {
    let ps = pix_stride::<BD>(stride);

    block[0] = T::from_bits(block[0].bits().wrapping_add(32));

    for i in 0..8 {
        let a0 = block[i + 0 * 8].bits().wrapping_add(block[i + 4 * 8].bits());
        let a2 = block[i + 0 * 8].bits().wrapping_sub(block[i + 4 * 8].bits());
        let a4 = (block[i + 2 * 8].bits() as i32 >> 1) as u32;
        let a4 = a4.wrapping_sub(block[i + 6 * 8].bits());
        let a6 = (block[i + 6 * 8].bits() as i32 >> 1) as u32;
        let a6 = a6.wrapping_add(block[i + 2 * 8].bits());

        let b0 = a0.wrapping_add(a6);
        let b2 = a2.wrapping_add(a4);
        let b4 = a2.wrapping_sub(a4);
        let b6 = a0.wrapping_sub(a6);

        let a1 = block[i + 3 * 8]
            .bits()
            .wrapping_neg()
            .wrapping_add(block[i + 5 * 8].bits())
            .wrapping_sub(block[i + 7 * 8].bits())
            .wrapping_sub((block[i + 7 * 8].bits() as i32 >> 1) as u32);
        let a3 = block[i + 1 * 8]
            .bits()
            .wrapping_add(block[i + 7 * 8].bits())
            .wrapping_sub(block[i + 3 * 8].bits())
            .wrapping_sub((block[i + 3 * 8].bits() as i32 >> 1) as u32);
        let a5 = block[i + 1 * 8]
            .bits()
            .wrapping_neg()
            .wrapping_add(block[i + 7 * 8].bits())
            .wrapping_add(block[i + 5 * 8].bits())
            .wrapping_add((block[i + 5 * 8].bits() as i32 >> 1) as u32);
        let a7 = block[i + 3 * 8]
            .bits()
            .wrapping_add(block[i + 5 * 8].bits())
            .wrapping_add(block[i + 1 * 8].bits())
            .wrapping_add((block[i + 1 * 8].bits() as i32 >> 1) as u32);

        let b1 = ((a7 as i32) >> 2) as u32;
        let b1 = b1.wrapping_add(a1);
        let b3 = a3.wrapping_add(((a5 as i32) >> 2) as u32);
        let b5 = ((a3 as i32) >> 2) as u32;
        let b5 = b5.wrapping_sub(a5);
        let b7 = a7.wrapping_sub(((a1 as i32) >> 2) as u32);

        block[i + 0 * 8] = T::from_bits(b0.wrapping_add(b7));
        block[i + 7 * 8] = T::from_bits(b0.wrapping_sub(b7));
        block[i + 1 * 8] = T::from_bits(b2.wrapping_add(b5));
        block[i + 6 * 8] = T::from_bits(b2.wrapping_sub(b5));
        block[i + 2 * 8] = T::from_bits(b4.wrapping_add(b3));
        block[i + 5 * 8] = T::from_bits(b4.wrapping_sub(b3));
        block[i + 3 * 8] = T::from_bits(b6.wrapping_add(b1));
        block[i + 4 * 8] = T::from_bits(b6.wrapping_sub(b1));
    }

    for i in 0..8 {
        let r = i * 8;
        let a0 = block[0 + r].bits().wrapping_add(block[4 + r].bits());
        let a2 = block[0 + r].bits().wrapping_sub(block[4 + r].bits());
        let a4 = (block[2 + r].bits() as i32 >> 1) as u32;
        let a4 = a4.wrapping_sub(block[6 + r].bits());
        let a6 = (block[6 + r].bits() as i32 >> 1) as u32;
        let a6 = a6.wrapping_add(block[2 + r].bits());

        let b0 = a0.wrapping_add(a6);
        let b2 = a2.wrapping_add(a4);
        let b4 = a2.wrapping_sub(a4);
        let b6 = a0.wrapping_sub(a6);

        let a1 = block[3 + r]
            .bits()
            .wrapping_neg()
            .wrapping_add(block[5 + r].bits())
            .wrapping_sub(block[7 + r].bits())
            .wrapping_sub((block[7 + r].bits() as i32 >> 1) as u32);
        let a3 = block[1 + r]
            .bits()
            .wrapping_add(block[7 + r].bits())
            .wrapping_sub(block[3 + r].bits())
            .wrapping_sub((block[3 + r].bits() as i32 >> 1) as u32);
        let a5 = block[1 + r]
            .bits()
            .wrapping_neg()
            .wrapping_add(block[7 + r].bits())
            .wrapping_add(block[5 + r].bits())
            .wrapping_add((block[5 + r].bits() as i32 >> 1) as u32);
        let a7 = block[3 + r]
            .bits()
            .wrapping_add(block[5 + r].bits())
            .wrapping_add(block[1 + r].bits())
            .wrapping_add((block[1 + r].bits() as i32 >> 1) as u32);

        let b1 = ((a7 as i32) >> 2) as u32;
        let b1 = b1.wrapping_add(a1);
        let b3 = a3.wrapping_add(((a5 as i32) >> 2) as u32);
        let b5 = ((a3 as i32) >> 2) as u32;
        let b5 = b5.wrapping_sub(a5);
        let b7 = a7.wrapping_sub(((a1 as i32) >> 2) as u32);

        let c = i as isize;
        let p = px_rd::<BD>(dst, c + 0 * ps);
        px_wr::<BD>(dst, c + 0 * ps, p + ((b0.wrapping_add(b7) as i32) >> 6));
        let p = px_rd::<BD>(dst, c + 1 * ps);
        px_wr::<BD>(dst, c + 1 * ps, p + ((b2.wrapping_add(b5) as i32) >> 6));
        let p = px_rd::<BD>(dst, c + 2 * ps);
        px_wr::<BD>(dst, c + 2 * ps, p + ((b4.wrapping_add(b3) as i32) >> 6));
        let p = px_rd::<BD>(dst, c + 3 * ps);
        px_wr::<BD>(dst, c + 3 * ps, p + ((b6.wrapping_add(b1) as i32) >> 6));
        let p = px_rd::<BD>(dst, c + 4 * ps);
        px_wr::<BD>(dst, c + 4 * ps, p + ((b6.wrapping_sub(b1) as i32) >> 6));
        let p = px_rd::<BD>(dst, c + 5 * ps);
        px_wr::<BD>(dst, c + 5 * ps, p + ((b4.wrapping_sub(b3) as i32) >> 6));
        let p = px_rd::<BD>(dst, c + 6 * ps);
        px_wr::<BD>(dst, c + 6 * ps, p + ((b2.wrapping_sub(b5) as i32) >> 6));
        let p = px_rd::<BD>(dst, c + 7 * ps);
        px_wr::<BD>(dst, c + 7 * ps, p + ((b0.wrapping_sub(b7) as i32) >> 6));
    }

    block[..64].fill(T::from_bits(0));
}

/// `ff_h264_idct_dc_add` (assumes all AC coefficients are 0).
fn idct_dc_add_impl<T: DctCoef, const BD: u32>(dst: &mut [u8], block: &mut [T], stride: isize) {
    let ps = pix_stride::<BD>(stride);
    let dc = (block[0].bits() as i32).wrapping_add(32) >> 6;
    block[0] = T::from_bits(0);
    for j in 0..4 {
        for i in 0..4 {
            let idx = i as isize + j as isize * ps;
            let p = px_rd::<BD>(dst, idx);
            px_wr::<BD>(dst, idx, p + dc);
        }
    }
}

/// `ff_h264_idct8_dc_add` (assumes all AC coefficients are 0).
fn idct8_dc_add_impl<T: DctCoef, const BD: u32>(dst: &mut [u8], block: &mut [T], stride: isize) {
    let ps = pix_stride::<BD>(stride);
    let dc = (block[0].bits() as i32).wrapping_add(32) >> 6;
    block[0] = T::from_bits(0);
    for j in 0..8 {
        for i in 0..8 {
            let idx = i as isize + j as isize * ps;
            let p = px_rd::<BD>(dst, idx);
            px_wr::<BD>(dst, idx, p + dc);
        }
    }
}

/// `ff_h264_idct_add16`.
fn idct_add16_impl<T: DctCoef, const BD: u32>(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
    nnzc: &[u8],
) {
    for i in 0..16 {
        let nnz = nnzc[SCAN8[i] as usize];
        if nnz != 0 {
            let off = block_offset[i] as usize;
            let use_dc = nnz == 1 && block[i * 16].bits() != 0;
            let b = &mut block[i * 16..i * 16 + 16];
            let d = &mut dst[off..];
            if use_dc {
                idct_dc_add_impl::<T, BD>(d, b, stride);
            } else {
                idct_add_impl::<T, BD>(d, b, stride);
            }
        }
    }
}

/// `ff_h264_idct_add16intra`.
fn idct_add16intra_impl<T: DctCoef, const BD: u32>(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
    nnzc: &[u8],
) {
    for i in 0..16 {
        let nnz = nnzc[SCAN8[i] as usize];
        let off = block_offset[i] as usize;
        if nnz != 0 {
            let b = &mut block[i * 16..i * 16 + 16];
            let d = &mut dst[off..];
            idct_add_impl::<T, BD>(d, b, stride);
        } else if block[i * 16].bits() != 0 {
            let b = &mut block[i * 16..i * 16 + 16];
            let d = &mut dst[off..];
            idct_dc_add_impl::<T, BD>(d, b, stride);
        }
    }
}

/// `ff_h264_idct8_add4`.
fn idct8_add4_impl<T: DctCoef, const BD: u32>(
    dst: &mut [u8],
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
    nnzc: &[u8],
) {
    for i in (0..16).step_by(4) {
        let nnz = nnzc[SCAN8[i] as usize];
        if nnz != 0 {
            let off = block_offset[i] as usize;
            let use_dc = nnz == 1 && block[i * 16].bits() != 0;
            let b = &mut block[i * 16..i * 16 + 64];
            let d = &mut dst[off..];
            if use_dc {
                idct8_dc_add_impl::<T, BD>(d, b, stride);
            } else {
                idct8_add_impl::<T, BD>(d, b, stride);
            }
        }
    }
}

/// `ff_h264_idct_add8` (two chroma planes).
fn idct_add8_impl<T: DctCoef, const BD: u32>(
    dest: &mut [&mut [u8]; 2],
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
    nnzc: &[u8],
) {
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let nnz = nnzc[SCAN8[i] as usize];
            let dc_nonzero = block[i * 16].bits() != 0;
            if nnz != 0 || dc_nonzero {
                let off = block_offset[i] as usize;
                let b = &mut block[i * 16..i * 16 + 16];
                let d = &mut dest[j - 1][off..];
                if nnz != 0 {
                    idct_add_impl::<T, BD>(d, b, stride);
                } else {
                    idct_dc_add_impl::<T, BD>(d, b, stride);
                }
            }
        }
    }
}

/// `ff_h264_idct_add8_422` (two chroma planes, 4:2:2 layout).
///
/// Trap preserved from C: the second pass reuses `block + i*16` (not `i+4`)
/// and the `block[i*16]` DC test, but reads `nnzc[scan8[i+4]]` and writes
/// `block_offset[i+4]`.
fn idct_add8_422_impl<T: DctCoef, const BD: u32>(
    dest: &mut [&mut [u8]; 2],
    block_offset: &[i32],
    block: &mut [T],
    stride: isize,
    nnzc: &[u8],
) {
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let nnz = nnzc[SCAN8[i] as usize];
            let dc_nonzero = block[i * 16].bits() != 0;
            if nnz != 0 || dc_nonzero {
                let off = block_offset[i] as usize;
                let b = &mut block[i * 16..i * 16 + 16];
                let d = &mut dest[j - 1][off..];
                if nnz != 0 {
                    idct_add_impl::<T, BD>(d, b, stride);
                } else {
                    idct_dc_add_impl::<T, BD>(d, b, stride);
                }
            }
        }
    }
    for j in 1..3 {
        for i in j * 16..j * 16 + 4 {
            let nnz = nnzc[SCAN8[i + 4] as usize];
            let dc_nonzero = block[i * 16].bits() != 0;
            if nnz != 0 || dc_nonzero {
                let off = block_offset[i + 4] as usize;
                let b = &mut block[i * 16..i * 16 + 16];
                let d = &mut dest[j - 1][off..];
                if nnz != 0 {
                    idct_add_impl::<T, BD>(d, b, stride);
                } else {
                    idct_dc_add_impl::<T, BD>(d, b, stride);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public per-bit-depth entry points (FUNCC / FUNCC2 names).
// ---------------------------------------------------------------------------

macro_rules! def_idct_fn {
    ($name:ident, $bd:expr, $dct:ty, $impl:ident) => {
        pub fn $name(dst: &mut [u8], block: &mut [$dct], stride: isize) {
            $impl::<$dct, $bd>(dst, block, stride);
        }
    };
}

macro_rules! def_comp_fn {
    ($name:ident, $bd:expr, $dct:ty, $impl:ident) => {
        pub fn $name(
            dst: &mut [u8],
            block_offset: &[i32],
            block: &mut [$dct],
            stride: isize,
            nnzc: &[u8],
        ) {
            $impl::<$dct, $bd>(dst, block_offset, block, stride, nnzc);
        }
    };
}

macro_rules! def_comp2_fn {
    ($name:ident, $bd:expr, $dct:ty, $impl:ident) => {
        pub fn $name(
            dest: &mut [&mut [u8]; 2],
            block_offset: &[i32],
            block: &mut [$dct],
            stride: isize,
            nnzc: &[u8],
        ) {
            $impl::<$dct, $bd>(dest, block_offset, block, stride, nnzc);
        }
    };
}

def_idct_fn!(ff_h264_idct_add_8_c, 8, i16, idct_add_impl);
def_idct_fn!(ff_h264_idct_add_9_c, 9, i32, idct_add_impl);
def_idct_fn!(ff_h264_idct_add_10_c, 10, i32, idct_add_impl);
def_idct_fn!(ff_h264_idct_add_12_c, 12, i32, idct_add_impl);
def_idct_fn!(ff_h264_idct_add_14_c, 14, i32, idct_add_impl);

def_idct_fn!(ff_h264_idct8_add_8_c, 8, i16, idct8_add_impl);
def_idct_fn!(ff_h264_idct8_add_9_c, 9, i32, idct8_add_impl);
def_idct_fn!(ff_h264_idct8_add_10_c, 10, i32, idct8_add_impl);
def_idct_fn!(ff_h264_idct8_add_12_c, 12, i32, idct8_add_impl);
def_idct_fn!(ff_h264_idct8_add_14_c, 14, i32, idct8_add_impl);

def_idct_fn!(ff_h264_idct_dc_add_8_c, 8, i16, idct_dc_add_impl);
def_idct_fn!(ff_h264_idct_dc_add_9_c, 9, i32, idct_dc_add_impl);
def_idct_fn!(ff_h264_idct_dc_add_10_c, 10, i32, idct_dc_add_impl);
def_idct_fn!(ff_h264_idct_dc_add_12_c, 12, i32, idct_dc_add_impl);
def_idct_fn!(ff_h264_idct_dc_add_14_c, 14, i32, idct_dc_add_impl);

def_idct_fn!(ff_h264_idct8_dc_add_8_c, 8, i16, idct8_dc_add_impl);
def_idct_fn!(ff_h264_idct8_dc_add_9_c, 9, i32, idct8_dc_add_impl);
def_idct_fn!(ff_h264_idct8_dc_add_10_c, 10, i32, idct8_dc_add_impl);
def_idct_fn!(ff_h264_idct8_dc_add_12_c, 12, i32, idct8_dc_add_impl);
def_idct_fn!(ff_h264_idct8_dc_add_14_c, 14, i32, idct8_dc_add_impl);

def_comp_fn!(ff_h264_idct_add16_8_c, 8, i16, idct_add16_impl);
def_comp_fn!(ff_h264_idct_add16_9_c, 9, i32, idct_add16_impl);
def_comp_fn!(ff_h264_idct_add16_10_c, 10, i32, idct_add16_impl);
def_comp_fn!(ff_h264_idct_add16_12_c, 12, i32, idct_add16_impl);
def_comp_fn!(ff_h264_idct_add16_14_c, 14, i32, idct_add16_impl);

def_comp_fn!(ff_h264_idct_add16intra_8_c, 8, i16, idct_add16intra_impl);
def_comp_fn!(ff_h264_idct_add16intra_9_c, 9, i32, idct_add16intra_impl);
def_comp_fn!(ff_h264_idct_add16intra_10_c, 10, i32, idct_add16intra_impl);
def_comp_fn!(ff_h264_idct_add16intra_12_c, 12, i32, idct_add16intra_impl);
def_comp_fn!(ff_h264_idct_add16intra_14_c, 14, i32, idct_add16intra_impl);

def_comp_fn!(ff_h264_idct8_add4_8_c, 8, i16, idct8_add4_impl);
def_comp_fn!(ff_h264_idct8_add4_9_c, 9, i32, idct8_add4_impl);
def_comp_fn!(ff_h264_idct8_add4_10_c, 10, i32, idct8_add4_impl);
def_comp_fn!(ff_h264_idct8_add4_12_c, 12, i32, idct8_add4_impl);
def_comp_fn!(ff_h264_idct8_add4_14_c, 14, i32, idct8_add4_impl);

def_comp2_fn!(ff_h264_idct_add8_8_c, 8, i16, idct_add8_impl);
def_comp2_fn!(ff_h264_idct_add8_9_c, 9, i32, idct_add8_impl);
def_comp2_fn!(ff_h264_idct_add8_10_c, 10, i32, idct_add8_impl);
def_comp2_fn!(ff_h264_idct_add8_12_c, 12, i32, idct_add8_impl);
def_comp2_fn!(ff_h264_idct_add8_14_c, 14, i32, idct_add8_impl);

def_comp2_fn!(ff_h264_idct_add8_422_8_c, 8, i16, idct_add8_422_impl);
def_comp2_fn!(ff_h264_idct_add8_422_9_c, 9, i32, idct_add8_422_impl);
def_comp2_fn!(ff_h264_idct_add8_422_10_c, 10, i32, idct_add8_422_impl);
def_comp2_fn!(ff_h264_idct_add8_422_12_c, 12, i32, idct_add8_422_impl);
def_comp2_fn!(ff_h264_idct_add8_422_14_c, 14, i32, idct_add8_422_impl);

// ---------------------------------------------------------------------------
// DC dequant + IDCT (only instantiated for PIXELSIZE 8 and 16, i.e. the
// BIT_DEPTH 8 and BIT_DEPTH 9 template inclusions).
// ---------------------------------------------------------------------------

/// `(int)((z)*qmul + 128) >> 8` stored into `dctcoef`.
#[inline]
fn dequant_store<T: DctCoef>(z: u32, qmul: u32, round: u32, shift: u32) -> T {
    let v = (z.wrapping_mul(qmul).wrapping_add(round) as i32) >> shift;
    T::from_bits(v as u32)
}

/// `ff_h264_luma_dc_dequant_idct` (PIXELSIZE 8/16).
fn luma_dc_dequant_impl<T: DctCoef>(output: &mut [T], input: &[T], qmul: i32) {
    let mut temp = [0i32; 16];
    const X_OFFSET: [usize; 4] = [0, 2 * 16, 8 * 16, 10 * 16];

    for i in 0..4 {
        let z0 = input[4 * i + 0].bits() as i32;
        let z0 = z0.wrapping_add(input[4 * i + 1].bits() as i32);
        let z1 = input[4 * i + 0].bits() as i32;
        let z1 = z1.wrapping_sub(input[4 * i + 1].bits() as i32);
        let z2 = input[4 * i + 2].bits() as i32;
        let z2 = z2.wrapping_sub(input[4 * i + 3].bits() as i32);
        let z3 = input[4 * i + 2].bits() as i32;
        let z3 = z3.wrapping_add(input[4 * i + 3].bits() as i32);

        temp[4 * i + 0] = z0.wrapping_add(z3);
        temp[4 * i + 1] = z0.wrapping_sub(z3);
        temp[4 * i + 2] = z1.wrapping_sub(z2);
        temp[4 * i + 3] = z1.wrapping_add(z2);
    }

    for i in 0..4 {
        let offset = X_OFFSET[i];
        let z0 = (temp[4 * 0 + i] as u32).wrapping_add(temp[4 * 2 + i] as u32);
        let z1 = (temp[4 * 0 + i] as u32).wrapping_sub(temp[4 * 2 + i] as u32);
        let z2 = (temp[4 * 1 + i] as u32).wrapping_sub(temp[4 * 3 + i] as u32);
        let z3 = (temp[4 * 1 + i] as u32).wrapping_add(temp[4 * 3 + i] as u32);

        output[16 * 0 + offset] = dequant_store(z0.wrapping_add(z3), qmul as u32, 128, 8);
        output[16 * 1 + offset] = dequant_store(z1.wrapping_add(z2), qmul as u32, 128, 8);
        output[16 * 4 + offset] = dequant_store(z1.wrapping_sub(z2), qmul as u32, 128, 8);
        output[16 * 5 + offset] = dequant_store(z0.wrapping_sub(z3), qmul as u32, 128, 8);
    }
}

/// `ff_h264_chroma422_dc_dequant_idct` (PIXELSIZE 8/16).
fn chroma422_dc_dequant_impl<T: DctCoef>(block: &mut [T], qmul: i32) {
    const STRIDE: usize = 16 * 2;
    const XSTRIDE: usize = 16;
    let mut temp = [0u32; 8];

    for i in 0..4 {
        temp[2 * i + 0] = block[STRIDE * i + XSTRIDE * 0]
            .bits()
            .wrapping_add(block[STRIDE * i + XSTRIDE * 1].bits());
        temp[2 * i + 1] = block[STRIDE * i + XSTRIDE * 0]
            .bits()
            .wrapping_sub(block[STRIDE * i + XSTRIDE * 1].bits());
    }

    for i in 0..2 {
        let offset = i * XSTRIDE;
        let z0 = temp[2 * 0 + i].wrapping_add(temp[2 * 2 + i]);
        let z1 = temp[2 * 0 + i].wrapping_sub(temp[2 * 2 + i]);
        let z2 = temp[2 * 1 + i].wrapping_sub(temp[2 * 3 + i]);
        let z3 = temp[2 * 1 + i].wrapping_add(temp[2 * 3 + i]);

        block[STRIDE * 0 + offset] = dequant_store(z0.wrapping_add(z3), qmul as u32, 128, 8);
        block[STRIDE * 1 + offset] = dequant_store(z1.wrapping_add(z2), qmul as u32, 128, 8);
        block[STRIDE * 2 + offset] = dequant_store(z1.wrapping_sub(z2), qmul as u32, 128, 8);
        block[STRIDE * 3 + offset] = dequant_store(z0.wrapping_sub(z3), qmul as u32, 128, 8);
    }
}

/// `ff_h264_chroma_dc_dequant_idct` (PIXELSIZE 8/16).
fn chroma_dc_dequant_impl<T: DctCoef>(block: &mut [T], qmul: i32) {
    const STRIDE: usize = 16 * 2;
    const XSTRIDE: usize = 16;

    let a = block[STRIDE * 0 + XSTRIDE * 0].bits();
    let b = block[STRIDE * 0 + XSTRIDE * 1].bits();
    let c = block[STRIDE * 1 + XSTRIDE * 0].bits();
    let d = block[STRIDE * 1 + XSTRIDE * 1].bits();

    let e = a.wrapping_sub(b);
    let a = a.wrapping_add(b);
    let b = c.wrapping_sub(d);
    let c = c.wrapping_add(d);

    block[STRIDE * 0 + XSTRIDE * 0] = dequant_store(a.wrapping_add(c), qmul as u32, 0, 7);
    block[STRIDE * 0 + XSTRIDE * 1] = dequant_store(e.wrapping_add(b), qmul as u32, 0, 7);
    block[STRIDE * 1 + XSTRIDE * 0] = dequant_store(a.wrapping_sub(c), qmul as u32, 0, 7);
    block[STRIDE * 1 + XSTRIDE * 1] = dequant_store(e.wrapping_sub(b), qmul as u32, 0, 7);
}

macro_rules! def_dequant_fn {
    ($name:ident, $dct:ty, $impl:ident) => {
        pub fn $name(output: &mut [$dct], input: &[$dct], qmul: i32) {
            $impl::<$dct>(output, input, qmul);
        }
    };
}
macro_rules! def_dequant_blk {
    ($name:ident, $dct:ty, $impl:ident) => {
        pub fn $name(block: &mut [$dct], qmul: i32) {
            $impl::<$dct>(block, qmul);
        }
    };
}

def_dequant_fn!(ff_h264_luma_dc_dequant_idct_8_c, i16, luma_dc_dequant_impl);
def_dequant_fn!(ff_h264_luma_dc_dequant_idct_16_c, i32, luma_dc_dequant_impl);
def_dequant_blk!(ff_h264_chroma422_dc_dequant_idct_8_c, i16, chroma422_dc_dequant_impl);
def_dequant_blk!(ff_h264_chroma422_dc_dequant_idct_16_c, i32, chroma422_dc_dequant_impl);
def_dequant_blk!(ff_h264_chroma_dc_dequant_idct_8_c, i16, chroma_dc_dequant_impl);
def_dequant_blk!(ff_h264_chroma_dc_dequant_idct_16_c, i32, chroma_dc_dequant_impl);
