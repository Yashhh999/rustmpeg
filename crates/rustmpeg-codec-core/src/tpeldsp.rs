//! `libavcodec/tpeldsp.c` + `libavcodec/tpeldsp.h` +
//! `libavcodec/pel_template.c` - literal port of the FFmpeg release/9.1
//! third-pel DSP context and its pure-C fallbacks.
//!
//! # Coverage
//!
//! * [`TpelDSPContext`] with the two 11-entry tables (`put_tpel_pixels_tab`,
//!   `avg_tpel_pixels_tab`) and the [`TpelMcFunc`] callback type.
//! * [`ff_tpeldsp_init`]: installs the nine defined third-pel positions
//!   (`0, 1, 2, 4, 5, 6, 8, 9, 10`) and leaves slots `3` and `7` untouched.
//! * All 18 kernels `{put,avg}_tpel_pixels_mc{00,10,20,01,11,21,02,12,22}_c`
//!   plus the `pel_template.c` 2/4/8/16-wide `put`/`avg` helpers they call
//!   for position `mc00`.
//!
//! # Mapping onto the local model
//!
//! C passes `uint8_t *block`, `const uint8_t *pixels` and `int line_size,
//! w, h`. The Rust callback takes `block: &mut [u8]` (destination block at
//! row 0, column 0), `pixels: &[u8]` (source picture at row 0, column 0)
//! and the same `line_size: i32` byte stride, `w: i32`, `h: i32`. Row `i`
//! starts at byte offset `i * line_size` in both slices.
//!
//! The C `mc00` kernels dispatch to `put_pixels{2,4,8,16}_8_c` /
//! `avg_pixels{2,4,8,16}_8_c` from `pel_template.c`; the Rust module performs
//! the same `w` switch and per-row copy/average.
//!
//! # Documented limits
//!
//! * C takes `int line_size` and supports negative strides when the caller
//!   points at the last row of a larger buffer. A safe Rust slice cannot
//!   address memory before its start, so only non-negative row offsets are
//!   supported; a negative offset panics with a clear message.
//! * C does not bounds-check the buffer; Rust panics if `block` or `pixels`
//!   is too short for the requested block and its `+1` tap.
//! * Only the C reference implementation is ported; `tpeldsp.c` has no
//!   architecture-specific init function in release/9.1.
//!
//! # Traps
//!
//! * Slots `3` and `7` of both tables are **never assigned** by
//!   `ff_tpeldsp_init` (the third-pel positions are `x + 3*y` for
//!   `x, y in {0, 1, 2}`, so `3` and `7` are not valid positions). They are
//!   represented as `Option<TpelMcFunc>` and remain `None` in a default
//!   context (or keep whatever value the caller stored before init).
//! * `mc00` only handles `w` in `{2, 4, 8, 16}`: the C `switch (width)` has
//!   no `default`, so any other width (including 0 or 3) writes nothing.
//! * `mc10` / `mc20` / `mc01` / `mc02` use the constant `683` and shift
//!   `>> 11`; the two-dimensional positions (`mc11`, `mc12`, `mc21`,
//!   `mc22`) use `2731` and shift `>> 15`, with the `+ 6` rounding offset
//!   inside the multiply.
//! * The `avg` variants average `dst` with the already-rounded interpolated
//!   value using `(dst + interp + 1) >> 1` - not a fused `>> 1` of the
//!   unrounded filter sum.
//! * `h <= 0` performs no writes; `w <= 0` performs no writes.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

/// `tpel_mc_func`: `void (*)(uint8_t *block, const uint8_t *pixels,
/// int line_size, int w, int h)`.
pub type TpelMcFunc = fn(&mut [u8], &[u8], i32, i32, i32);

/// `TpelDSPContext` (`tpeldsp.h`).
#[derive(Clone, Copy)]
pub struct TpelDSPContext {
    /// `tpel_mc_func put_tpel_pixels_tab[11]`; slots `3` and `7` are never
    /// assigned by `ff_tpeldsp_init`.
    pub put_tpel_pixels_tab: [Option<TpelMcFunc>; 11],
    /// `tpel_mc_func avg_tpel_pixels_tab[11]`; slots `3` and `7` are never
    /// assigned by `ff_tpeldsp_init`.
    pub avg_tpel_pixels_tab: [Option<TpelMcFunc>; 11],
}

impl Default for TpelDSPContext {
    fn default() -> Self {
        let mut c = Self {
            put_tpel_pixels_tab: [None; 11],
            avg_tpel_pixels_tab: [None; 11],
        };
        ff_tpeldsp_init(&mut c);
        c
    }
}

#[inline]
fn row_offset(row: i32, line_size: i32) -> usize {
    let off = i64::from(row) * i64::from(line_size);
    assert!(
        off >= 0,
        "negative line_size row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

fn pixels_put(dst: &mut [u8], src: &[u8], line_size: i32, h: i32, width: usize) {
    for i in 0..h {
        let d = row_offset(i, line_size);
        let s = row_offset(i, line_size);
        dst[d..d + width].copy_from_slice(&src[s..s + width]);
    }
}

fn pixels_avg(dst: &mut [u8], src: &[u8], line_size: i32, h: i32, width: usize) {
    for i in 0..h {
        let d = row_offset(i, line_size);
        let s = row_offset(i, line_size);
        for x in 0..width {
            let a = u32::from(dst[d + x]);
            let b = u32::from(src[s + x]);
            dst[d + x] = ((a + b + 1) >> 1) as u8;
        }
    }
}

/// `static inline void put_tpel_pixels_mc00_c(uint8_t *dst,
/// const uint8_t *src, int stride, int width, int height)`.
pub fn put_tpel_pixels_mc00_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    match width {
        2 => pixels_put(dst, src, stride, height, 2),
        4 => pixels_put(dst, src, stride, height, 4),
        8 => pixels_put(dst, src, stride, height, 8),
        16 => pixels_put(dst, src, stride, height, 16),
        _ => {}
    }
}

/// `static inline void put_tpel_pixels_mc10_c(...)`.
pub fn put_tpel_pixels_mc10_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((2 * i32::from(src[s + j]) + i32::from(src[s + j + 1]) + 1) * 683) >> 11;
            dst[d + j] = v as u8;
        }
    }
}

/// `static inline void put_tpel_pixels_mc20_c(...)`.
pub fn put_tpel_pixels_mc20_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((i32::from(src[s + j]) + 2 * i32::from(src[s + j + 1]) + 1) * 683) >> 11;
            dst[d + j] = v as u8;
        }
    }
}

/// `static inline void put_tpel_pixels_mc01_c(...)`.
pub fn put_tpel_pixels_mc01_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v =
                ((2 * i32::from(src[s + j]) + i32::from(src[s1 + j]) + 1) * 683) >> 11;
            dst[d + j] = v as u8;
        }
    }
}

/// `static inline void put_tpel_pixels_mc11_c(...)`.
pub fn put_tpel_pixels_mc11_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((4 * i32::from(src[s + j])
                + 3 * i32::from(src[s + j + 1])
                + 3 * i32::from(src[s1 + j])
                + 2 * i32::from(src[s1 + j + 1])
                + 6)
                * 2731)
                >> 15;
            dst[d + j] = v as u8;
        }
    }
}

/// `static inline void put_tpel_pixels_mc12_c(...)`.
pub fn put_tpel_pixels_mc12_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((3 * i32::from(src[s + j])
                + 2 * i32::from(src[s + j + 1])
                + 4 * i32::from(src[s1 + j])
                + 3 * i32::from(src[s1 + j + 1])
                + 6)
                * 2731)
                >> 15;
            dst[d + j] = v as u8;
        }
    }
}

/// `static inline void put_tpel_pixels_mc02_c(...)`.
pub fn put_tpel_pixels_mc02_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v =
                ((i32::from(src[s + j]) + 2 * i32::from(src[s1 + j]) + 1) * 683) >> 11;
            dst[d + j] = v as u8;
        }
    }
}

/// `static inline void put_tpel_pixels_mc21_c(...)`.
pub fn put_tpel_pixels_mc21_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((3 * i32::from(src[s + j])
                + 4 * i32::from(src[s + j + 1])
                + 2 * i32::from(src[s1 + j])
                + 3 * i32::from(src[s1 + j + 1])
                + 6)
                * 2731)
                >> 15;
            dst[d + j] = v as u8;
        }
    }
}

/// `static inline void put_tpel_pixels_mc22_c(...)`.
pub fn put_tpel_pixels_mc22_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((2 * i32::from(src[s + j])
                + 3 * i32::from(src[s + j + 1])
                + 3 * i32::from(src[s1 + j])
                + 4 * i32::from(src[s1 + j + 1])
                + 6)
                * 2731)
                >> 15;
            dst[d + j] = v as u8;
        }
    }
}

/// `static inline void avg_tpel_pixels_mc00_c(...)`.
pub fn avg_tpel_pixels_mc00_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    match width {
        2 => pixels_avg(dst, src, stride, height, 2),
        4 => pixels_avg(dst, src, stride, height, 4),
        8 => pixels_avg(dst, src, stride, height, 8),
        16 => pixels_avg(dst, src, stride, height, 16),
        _ => {}
    }
}

fn avg_tpel(dst: &mut [u8], d: usize, j: usize, interp: i32) {
    dst[d + j] = ((i32::from(dst[d + j]) + interp + 1) >> 1) as u8;
}

/// `static inline void avg_tpel_pixels_mc10_c(...)`.
pub fn avg_tpel_pixels_mc10_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((2 * i32::from(src[s + j]) + i32::from(src[s + j + 1]) + 1) * 683) >> 11;
            avg_tpel(dst, d, j, v);
        }
    }
}

/// `static inline void avg_tpel_pixels_mc20_c(...)`.
pub fn avg_tpel_pixels_mc20_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((i32::from(src[s + j]) + 2 * i32::from(src[s + j + 1]) + 1) * 683) >> 11;
            avg_tpel(dst, d, j, v);
        }
    }
}

/// `static inline void avg_tpel_pixels_mc01_c(...)`.
pub fn avg_tpel_pixels_mc01_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v =
                ((2 * i32::from(src[s + j]) + i32::from(src[s1 + j]) + 1) * 683) >> 11;
            avg_tpel(dst, d, j, v);
        }
    }
}

/// `static inline void avg_tpel_pixels_mc11_c(...)`.
pub fn avg_tpel_pixels_mc11_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((4 * i32::from(src[s + j])
                + 3 * i32::from(src[s + j + 1])
                + 3 * i32::from(src[s1 + j])
                + 2 * i32::from(src[s1 + j + 1])
                + 6)
                * 2731)
                >> 15;
            avg_tpel(dst, d, j, v);
        }
    }
}

/// `static inline void avg_tpel_pixels_mc12_c(...)`.
pub fn avg_tpel_pixels_mc12_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((3 * i32::from(src[s + j])
                + 2 * i32::from(src[s + j + 1])
                + 4 * i32::from(src[s1 + j])
                + 3 * i32::from(src[s1 + j + 1])
                + 6)
                * 2731)
                >> 15;
            avg_tpel(dst, d, j, v);
        }
    }
}

/// `static inline void avg_tpel_pixels_mc02_c(...)`.
pub fn avg_tpel_pixels_mc02_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v =
                ((i32::from(src[s + j]) + 2 * i32::from(src[s1 + j]) + 1) * 683) >> 11;
            avg_tpel(dst, d, j, v);
        }
    }
}

/// `static inline void avg_tpel_pixels_mc21_c(...)`.
pub fn avg_tpel_pixels_mc21_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((3 * i32::from(src[s + j])
                + 4 * i32::from(src[s + j + 1])
                + 2 * i32::from(src[s1 + j])
                + 3 * i32::from(src[s1 + j + 1])
                + 6)
                * 2731)
                >> 15;
            avg_tpel(dst, d, j, v);
        }
    }
}

/// `static inline void avg_tpel_pixels_mc22_c(...)`.
pub fn avg_tpel_pixels_mc22_c(
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    width: i32,
    height: i32,
) {
    for i in 0..height {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        let s1 = row_offset(i + 1, stride);
        for j in 0..width {
            let j = j as usize;
            let v = ((2 * i32::from(src[s + j])
                + 3 * i32::from(src[s + j + 1])
                + 3 * i32::from(src[s1 + j])
                + 4 * i32::from(src[s1 + j + 1])
                + 6)
                * 2731)
                >> 15;
            avg_tpel(dst, d, j, v);
        }
    }
}

/// `av_cold void ff_tpeldsp_init(TpelDSPContext *c)`.
pub fn ff_tpeldsp_init(c: &mut TpelDSPContext) {
    c.put_tpel_pixels_tab[0] = Some(put_tpel_pixels_mc00_c);
    c.put_tpel_pixels_tab[1] = Some(put_tpel_pixels_mc10_c);
    c.put_tpel_pixels_tab[2] = Some(put_tpel_pixels_mc20_c);
    c.put_tpel_pixels_tab[4] = Some(put_tpel_pixels_mc01_c);
    c.put_tpel_pixels_tab[5] = Some(put_tpel_pixels_mc11_c);
    c.put_tpel_pixels_tab[6] = Some(put_tpel_pixels_mc21_c);
    c.put_tpel_pixels_tab[8] = Some(put_tpel_pixels_mc02_c);
    c.put_tpel_pixels_tab[9] = Some(put_tpel_pixels_mc12_c);
    c.put_tpel_pixels_tab[10] = Some(put_tpel_pixels_mc22_c);

    c.avg_tpel_pixels_tab[0] = Some(avg_tpel_pixels_mc00_c);
    c.avg_tpel_pixels_tab[1] = Some(avg_tpel_pixels_mc10_c);
    c.avg_tpel_pixels_tab[2] = Some(avg_tpel_pixels_mc20_c);
    c.avg_tpel_pixels_tab[4] = Some(avg_tpel_pixels_mc01_c);
    c.avg_tpel_pixels_tab[5] = Some(avg_tpel_pixels_mc11_c);
    c.avg_tpel_pixels_tab[6] = Some(avg_tpel_pixels_mc21_c);
    c.avg_tpel_pixels_tab[8] = Some(avg_tpel_pixels_mc02_c);
    c.avg_tpel_pixels_tab[9] = Some(avg_tpel_pixels_mc12_c);
    c.avg_tpel_pixels_tab[10] = Some(avg_tpel_pixels_mc22_c);
}
