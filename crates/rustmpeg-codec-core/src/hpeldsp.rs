//! `libavcodec/hpeldsp.c` + `libavcodec/hpeldsp.h` +
//! `libavcodec/hpel_template.c` + `libavcodec/pel_template.c` +
//! `libavcodec/pixels.h` + `libavcodec/rnd_avg.h` - literal port of the
//! FFmpeg release/9.1 half-pel DSP context and its pure-C fallbacks.
//!
//! # Coverage
//!
//! * [`HpelDSPContext`] with the four C tables (`put_pixels_tab[4][4]`,
//!   `avg_pixels_tab[4][4]`, `put_no_rnd_pixels_tab[3][4]`,
//!   `avg_no_rnd_pixels_tab[4]`) and the [`OpPixelsFunc`] callback type.
//! * [`ff_hpeldsp_init`]: installs every C reference callback exactly where
//!   `hpeldsp.c` assigns it.
//! * All callback kernels from `hpel_template.c` / `pel_template.c` /
//!   `hpeldsp.c`'s `PIXOP2` macro, plus the `*_l2_8` helpers.
//! * [`rnd_avg32`] / [`no_rnd_avg32`] (bytewise equivalents of the 32-bit
//!   `rnd_avg.h` helpers) and [`rnd_avg_byte`] / [`no_rnd_avg_byte`].
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *` block/pixels pointers and a `ptrdiff_t
//! line_size` byte stride. The Rust callbacks take `block: &mut [u8]` (the
//! destination block at row 0, column 0), `pixels: &[u8]` (the source
//! picture at row 0, column 0) and the same `line_size: isize` in bytes.
//! Row `i` starts at byte offset `i * line_size` into the slice. The
//! half-pel kernels read one row/column beyond the written block, exactly
//! like the C pointer arithmetic (`pixels + 1`, `pixels + line_size`, ...).
//!
//! The 32-bit word helpers `rnd_avg32` / `no_rnd_avg32` are the literal
//! `rnd_avg.h` bit operations; the kernel implementations use the
//! mathematically identical per-byte form `(a + b + 1) >> 1` /
//! `(a + b) >> 1` (the bit trick operates independently on each byte with
//! no cross-byte carries).
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_hpeldsp_init_{aarch64,arm,ppc,x86,mips,
//!   loongarch}` overrides are not ported (SIMD kernels belong to
//!   `rustmpeg-simd`). `ff_hpeldsp_init` installs the C reference
//!   functions, which are bit-exact with the asm kernels for all valid
//!   inputs. `flags` is accepted and ignored by the C reference code.
//! * C takes `ptrdiff_t line_size` and supports negative strides when the
//!   caller points at the last row of a larger buffer. A safe Rust slice
//!   cannot address memory before its start, so only non-negative row
//!   offsets are supported; a negative offset panics with a clear message.
//! * C does not bounds-check the pixel buffers; Rust panics if `block` /
//!   `pixels` is too short for the height/width and extra half-pel row or
//!   column.
//!
//! # Traps
//!
//! * `put_no_rnd_pixels_tab` has shape `[3][4]` in C "to avoid out of
//!   bounds accesses in the motion estimation code" but `ff_hpeldsp_init`
//!   only writes rows `[0]` and `[1]`; row `[2]` stays untouched (it is
//!   `None` in a default-constructed context and `ff_hpeldsp_init` does not
//!   overwrite it).
//! * `put_no_rnd_pixels_tab[..][0]` is the *plain* `put_pixels{16,8}_8_c`
//!   (macro alias in C), and `avg_no_rnd_pixels_tab[0]` is the *rounding*
//!   `avg_pixels16_8_c` (C defines
//!   `avg_no_rnd_pixels16_8_c avg_pixels16_8_c`).
//! * `avg_no_rnd_pixels_tab[1..3]` interpolate with `no_rnd_avg` and then
//!   average with the destination using the *rounding* `rnd_avg`, exactly
//!   like C's `OPNAME = avg` instantiation of `PIXOP2`.
//! * `avg_pixels2_xy2_8_c` does **not** average with the destination: the C
//!   macro writes `block[0]`/`block[1]` directly (`/* FIXME non put */`),
//!   so `avg_pixels_tab[3][3]` is bit-identical to
//!   `put_pixels_tab[3][3]`.
//! * `avg_no_rnd_pixels_tab` is a 1-D array of 4 entries for width 16 only,
//!   indexed by `xhalfpel + 2 * yhalfpel`.
//! * Widths `2` and `4` require `h` to be a positive multiple of 2 and
//!   widths `8` / `16` a positive multiple of 4 in the header contract; for
//!   `h <= 0` no writes happen.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

/// `op_pixels_func`: `void (*)(uint8_t *block, const uint8_t *pixels,
/// ptrdiff_t line_size, int h)`.
pub type OpPixelsFunc = fn(&mut [u8], &[u8], isize, i32);

/// `HpelDSPContext` (`hpeldsp.h`).
#[derive(Clone, Copy)]
pub struct HpelDSPContext {
    /// `op_pixels_func put_pixels_tab[4][4]`, widths
    /// `[0]=16, [1]=8, [2]=4, [3]=2`; subpel `xhalfpel + 2*yhalfpel`.
    pub put_pixels_tab: [[OpPixelsFunc; 4]; 4],
    /// `op_pixels_func avg_pixels_tab[4][4]`.
    pub avg_pixels_tab: [[OpPixelsFunc; 4]; 4],
    /// `op_pixels_func put_no_rnd_pixels_tab[3][4]`; only rows 0 and 1 are
    /// initialised by `ff_hpeldsp_init`.
    pub put_no_rnd_pixels_tab: [[Option<OpPixelsFunc>; 4]; 3],
    /// `op_pixels_func avg_no_rnd_pixels_tab[4]` (width 16 only).
    pub avg_no_rnd_pixels_tab: [OpPixelsFunc; 4],
}

impl Default for HpelDSPContext {
    fn default() -> Self {
        let mut c = Self {
            put_pixels_tab: [[put_pixels16_8_c; 4]; 4],
            avg_pixels_tab: [[avg_pixels16_8_c; 4]; 4],
            put_no_rnd_pixels_tab: [[None; 4]; 3],
            avg_no_rnd_pixels_tab: [avg_pixels16_8_c; 4],
        };
        ff_hpeldsp_init(&mut c, 0);
        c
    }
}

#[inline]
fn row_offset(row: i32, line_size: isize) -> usize {
    let off = row as isize * line_size;
    assert!(
        off >= 0,
        "negative line_size row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

/// Per-byte equivalent of `rnd_avg32` / `rnd_avg64`: `(a + b + 1) >> 1`.
#[inline]
#[must_use]
pub fn rnd_avg_byte(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
}

/// Per-byte equivalent of `no_rnd_avg32` / `no_rnd_avg64`: `(a + b) >> 1`.
#[inline]
#[must_use]
pub fn no_rnd_avg_byte(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b)) >> 1) as u8
}

/// `static inline uint32_t rnd_avg32(uint32_t a, uint32_t b)`
/// (`rnd_avg.h`).
#[inline]
#[must_use]
pub fn rnd_avg32(a: u32, b: u32) -> u32 {
    (a | b) - (((a ^ b) & !0x0101_0101u32) >> 1)
}

/// `static inline uint32_t no_rnd_avg32(uint32_t a, uint32_t b)`
/// (`rnd_avg.h`).
#[inline]
#[must_use]
pub fn no_rnd_avg32(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) & !0x0101_0101u32) >> 1)
}

fn put_pixels(
    block: &mut [u8],
    pixels: &[u8],
    line_size: isize,
    h: i32,
    width: usize,
) {
    for i in 0..h {
        let d = row_offset(i, line_size);
        let s = row_offset(i, line_size);
        block[d..d + width].copy_from_slice(&pixels[s..s + width]);
    }
}

fn avg_pixels(
    block: &mut [u8],
    pixels: &[u8],
    line_size: isize,
    h: i32,
    width: usize,
) {
    for i in 0..h {
        let d = row_offset(i, line_size);
        let s = row_offset(i, line_size);
        for x in 0..width {
            block[d + x] = rnd_avg_byte(block[d + x], pixels[s + x]);
        }
    }
}

fn pixels_l2(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    h: i32,
    width: usize,
    no_rnd: bool,
    avg: bool,
) {
    for i in 0..h {
        let d = row_offset(i, dst_stride);
        let s1 = row_offset(i, src_stride1);
        let s2 = row_offset(i, src_stride2);
        for x in 0..width {
            let a = src1[s1 + x];
            let b = src2[s2 + x];
            let v = if no_rnd {
                no_rnd_avg_byte(a, b)
            } else {
                rnd_avg_byte(a, b)
            };
            dst[d + x] = if avg { rnd_avg_byte(dst[d + x], v) } else { v };
        }
    }
}

fn pixels_x2(
    block: &mut [u8],
    pixels: &[u8],
    line_size: isize,
    h: i32,
    width: usize,
    no_rnd: bool,
    avg: bool,
) {
    for i in 0..h {
        let d = row_offset(i, line_size);
        let s = row_offset(i, line_size);
        for x in 0..width {
            let a = pixels[s + x];
            let b = pixels[s + x + 1];
            let v = if no_rnd {
                no_rnd_avg_byte(a, b)
            } else {
                rnd_avg_byte(a, b)
            };
            block[d + x] = if avg { rnd_avg_byte(block[d + x], v) } else { v };
        }
    }
}

fn pixels_y2(
    block: &mut [u8],
    pixels: &[u8],
    line_size: isize,
    h: i32,
    width: usize,
    no_rnd: bool,
    avg: bool,
) {
    for i in 0..h {
        let d = row_offset(i, line_size);
        let s0 = row_offset(i, line_size);
        let s1 = row_offset(i + 1, line_size);
        for x in 0..width {
            let a = pixels[s0 + x];
            let b = pixels[s1 + x];
            let v = if no_rnd {
                no_rnd_avg_byte(a, b)
            } else {
                rnd_avg_byte(a, b)
            };
            block[d + x] = if avg { rnd_avg_byte(block[d + x], v) } else { v };
        }
    }
}

fn pixels_xy2(
    block: &mut [u8],
    pixels: &[u8],
    line_size: isize,
    h: i32,
    width: usize,
    no_rnd: bool,
    avg: bool,
) {
    let bias = if no_rnd { 1 } else { 2 };
    for i in 0..h {
        let d = row_offset(i, line_size);
        let s0 = row_offset(i, line_size);
        let s1 = row_offset(i + 1, line_size);
        for x in 0..width {
            let sum = u32::from(pixels[s0 + x])
                + u32::from(pixels[s0 + x + 1])
                + u32::from(pixels[s1 + x])
                + u32::from(pixels[s1 + x + 1])
                + bias;
            let v = (sum >> 2) as u8;
            block[d + x] = if avg { rnd_avg_byte(block[d + x], v) } else { v };
        }
    }
}

macro_rules! def_put_avg {
    ($put:ident, $avg:ident, $w:expr) => {
        pub fn $put(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            put_pixels(block, pixels, line_size, h, $w);
        }
        pub fn $avg(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            avg_pixels(block, pixels, line_size, h, $w);
        }
    };
}

macro_rules! def_put_avg_x2 {
    ($put:ident, $avg:ident, $w:expr) => {
        pub fn $put(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_x2(block, pixels, line_size, h, $w, false, false);
        }
        pub fn $avg(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_x2(block, pixels, line_size, h, $w, false, true);
        }
    };
}

macro_rules! def_put_avg_y2 {
    ($put:ident, $avg:ident, $w:expr) => {
        pub fn $put(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_y2(block, pixels, line_size, h, $w, false, false);
        }
        pub fn $avg(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_y2(block, pixels, line_size, h, $w, false, true);
        }
    };
}

macro_rules! def_put_avg_xy2 {
    ($put:ident, $avg:ident, $w:expr) => {
        pub fn $put(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_xy2(block, pixels, line_size, h, $w, false, false);
        }
        pub fn $avg(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_xy2(block, pixels, line_size, h, $w, false, true);
        }
    };
}

def_put_avg!(put_pixels2_8_c, avg_pixels2_8_c, 2);
def_put_avg!(put_pixels4_8_c, avg_pixels4_8_c, 4);
def_put_avg!(put_pixels8_8_c, avg_pixels8_8_c, 8);
def_put_avg!(put_pixels16_8_c, avg_pixels16_8_c, 16);

def_put_avg_x2!(put_pixels2_x2_8_c, avg_pixels2_x2_8_c, 2);
def_put_avg_x2!(put_pixels4_x2_8_c, avg_pixels4_x2_8_c, 4);
def_put_avg_x2!(put_pixels8_x2_8_c, avg_pixels8_x2_8_c, 8);
def_put_avg_x2!(put_pixels16_x2_8_c, avg_pixels16_x2_8_c, 16);

def_put_avg_y2!(put_pixels2_y2_8_c, avg_pixels2_y2_8_c, 2);
def_put_avg_y2!(put_pixels4_y2_8_c, avg_pixels4_y2_8_c, 4);
def_put_avg_y2!(put_pixels8_y2_8_c, avg_pixels8_y2_8_c, 8);
def_put_avg_y2!(put_pixels16_y2_8_c, avg_pixels16_y2_8_c, 16);

/// `put_pixels2_xy2_8_c`: 2-wide, 3-column bilinear put.
pub fn put_pixels2_xy2_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    pixels_xy2(block, pixels, line_size, h, 2, false, false);
}

/// `avg_pixels2_xy2_8_c`: C's `PIXOP2` writes the block directly
/// (`/* FIXME non put */`) and never reads the destination, so this is
/// bit-identical to [`put_pixels2_xy2_8_c`].
pub fn avg_pixels2_xy2_8_c(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
    pixels_xy2(block, pixels, line_size, h, 2, false, false);
}

def_put_avg_xy2!(put_pixels4_xy2_8_c, avg_pixels4_xy2_8_c, 4);
def_put_avg_xy2!(put_pixels8_xy2_8_c, avg_pixels8_xy2_8_c, 8);
def_put_avg_xy2!(put_pixels16_xy2_8_c, avg_pixels16_xy2_8_c, 16);

macro_rules! def_put_no_rnd {
    ($put:ident, $avg:ident, $w:expr) => {
        pub fn $put(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_x2(block, pixels, line_size, h, $w, true, false);
        }
        pub fn $avg(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_x2(block, pixels, line_size, h, $w, true, true);
        }
    };
}

macro_rules! def_put_no_rnd_y2 {
    ($put:ident, $avg:ident, $w:expr) => {
        pub fn $put(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_y2(block, pixels, line_size, h, $w, true, false);
        }
        pub fn $avg(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_y2(block, pixels, line_size, h, $w, true, true);
        }
    };
}

macro_rules! def_put_no_rnd_xy2 {
    ($put:ident, $avg:ident, $w:expr) => {
        pub fn $put(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_xy2(block, pixels, line_size, h, $w, true, false);
        }
        pub fn $avg(block: &mut [u8], pixels: &[u8], line_size: isize, h: i32) {
            pixels_xy2(block, pixels, line_size, h, $w, true, true);
        }
    };
}

def_put_no_rnd!(put_no_rnd_pixels8_x2_8_c, avg_no_rnd_pixels8_x2_8_c, 8);
def_put_no_rnd!(put_no_rnd_pixels16_x2_8_c, avg_no_rnd_pixels16_x2_8_c, 16);
def_put_no_rnd_y2!(put_no_rnd_pixels8_y2_8_c, avg_no_rnd_pixels8_y2_8_c, 8);
def_put_no_rnd_y2!(put_no_rnd_pixels16_y2_8_c, avg_no_rnd_pixels16_y2_8_c, 16);
def_put_no_rnd_xy2!(put_no_rnd_pixels8_xy2_8_c, avg_no_rnd_pixels8_xy2_8_c, 8);
def_put_no_rnd_xy2!(put_no_rnd_pixels16_xy2_8_c, avg_no_rnd_pixels16_xy2_8_c, 16);

macro_rules! def_l2 {
    ($name:ident, $w:expr, $no_rnd:expr, $avg:expr) => {
        pub fn $name(
            dst: &mut [u8],
            src1: &[u8],
            src2: &[u8],
            dst_stride: isize,
            src_stride1: isize,
            src_stride2: isize,
            h: i32,
        ) {
            pixels_l2(
                dst,
                src1,
                src2,
                dst_stride,
                src_stride1,
                src_stride2,
                h,
                $w,
                $no_rnd,
                $avg,
            );
        }
    };
}

def_l2!(put_pixels2_l2_8, 2, false, false);
def_l2!(put_pixels4_l2_8, 4, false, false);
def_l2!(put_pixels8_l2_8, 8, false, false);
def_l2!(put_pixels16_l2_8, 16, false, false);
def_l2!(avg_pixels2_l2_8, 2, false, true);
def_l2!(avg_pixels4_l2_8, 4, false, true);
def_l2!(avg_pixels8_l2_8, 8, false, true);
def_l2!(avg_pixels16_l2_8, 16, false, true);
def_l2!(put_no_rnd_pixels8_l2_8, 8, true, false);
def_l2!(avg_no_rnd_pixels8_l2_8, 8, true, true);

/// `av_cold void ff_hpeldsp_init(HpelDSPContext *c, int flags)`.
pub fn ff_hpeldsp_init(c: &mut HpelDSPContext, _flags: i32) {
    c.put_pixels_tab = [
        [
            put_pixels16_8_c,
            put_pixels16_x2_8_c,
            put_pixels16_y2_8_c,
            put_pixels16_xy2_8_c,
        ],
        [
            put_pixels8_8_c,
            put_pixels8_x2_8_c,
            put_pixels8_y2_8_c,
            put_pixels8_xy2_8_c,
        ],
        [
            put_pixels4_8_c,
            put_pixels4_x2_8_c,
            put_pixels4_y2_8_c,
            put_pixels4_xy2_8_c,
        ],
        [
            put_pixels2_8_c,
            put_pixels2_x2_8_c,
            put_pixels2_y2_8_c,
            put_pixels2_xy2_8_c,
        ],
    ];
    c.avg_pixels_tab = [
        [
            avg_pixels16_8_c,
            avg_pixels16_x2_8_c,
            avg_pixels16_y2_8_c,
            avg_pixels16_xy2_8_c,
        ],
        [
            avg_pixels8_8_c,
            avg_pixels8_x2_8_c,
            avg_pixels8_y2_8_c,
            avg_pixels8_xy2_8_c,
        ],
        [
            avg_pixels4_8_c,
            avg_pixels4_x2_8_c,
            avg_pixels4_y2_8_c,
            avg_pixels4_xy2_8_c,
        ],
        [
            avg_pixels2_8_c,
            avg_pixels2_x2_8_c,
            avg_pixels2_y2_8_c,
            avg_pixels2_xy2_8_c,
        ],
    ];
    c.put_no_rnd_pixels_tab[0] = [
        Some(put_pixels16_8_c),
        Some(put_no_rnd_pixels16_x2_8_c),
        Some(put_no_rnd_pixels16_y2_8_c),
        Some(put_no_rnd_pixels16_xy2_8_c),
    ];
    c.put_no_rnd_pixels_tab[1] = [
        Some(put_pixels8_8_c),
        Some(put_no_rnd_pixels8_x2_8_c),
        Some(put_no_rnd_pixels8_y2_8_c),
        Some(put_no_rnd_pixels8_xy2_8_c),
    ];
    c.avg_no_rnd_pixels_tab = [
        avg_pixels16_8_c,
        avg_no_rnd_pixels16_x2_8_c,
        avg_no_rnd_pixels16_y2_8_c,
        avg_no_rnd_pixels16_xy2_8_c,
    ];
}
