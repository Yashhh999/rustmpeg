//! `libavcodec/qpeldsp.c` + `libavcodec/qpeldsp.h` +
//! `libavcodec/hpel_template.c` + `libavcodec/pel_template.c` +
//! `libavcodec/qpel_template.c` + `libavcodec/copy_block.h` +
//! `libavcodec/mathtables.c` (`ff_crop_tab`) - literal port of the FFmpeg
//! release/9.1 quarter-pel DSP context and its pure-C fallbacks.
//!
//! # Coverage
//!
//! * [`QpelDSPContext`] with the three C tables (`put_qpel_pixels_tab[2][16]`,
//!   `avg_qpel_pixels_tab[2][16]`, `put_no_rnd_qpel_pixels_tab[2][16]`) and
//!   the [`QpelMcFunc`] callback type.
//! * [`ff_qpeldsp_init`]: installs all 16 quarter-pel positions for the 16-
//!   and 8-wide blocks for put / avg / put_no_rnd.
//! * All callbacks emitted by the `QPEL_MC` macro (`*_mc10_c` .. `*_mc33_c`),
//!   including the 36 exported `ff_{put,put_no_rnd,avg}_qpel{8,16}_mc*_old_c`
//!   functions and the `ff_put_pixels{8,16}x{8,16}_c` /
//!   `ff_put_pixels8_l2_8` public helpers.
//! * The `CONFIG_DIRAC_DECODER` wrappers `ff_{put,avg}_dirac_pixels{8,16,32}
//!   *{,_l2,_l4}_c` from `qpeldsp.c` / `diracdsp.h`.
//! * [`MAX_NEG_CROP`] and the exact cropping behaviour of `ff_crop_tab`
//!   from `mathtables.c` (`clip(x, 0, 255)` for the indices reachable here).
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *` pointers and a `ptrdiff_t stride` in bytes. The
//! Rust callbacks take `dst: &mut [u8]` (block at row 0, column 0),
//! `src: &[u8]` (source picture at row 0, column 0) and `stride: isize`.
//! Row `r`, column `c` is byte `r * stride + c`. Local temporary buffers that
//! C allocates on the stack (`full`, `halfH`, `halfV`, `halfHV`) are fixed
//! `[0u8; 408]` arrays (large enough for the 16-wide `full[24 * 17]`)
//! addressed with the same byte strides as C.
//!
//! The `ff_crop_tab` pointer in C is `ff_crop_tab + MAX_NEG_CROP`, where
//! `ff_crop_tab` is 1024 zero bytes followed by `0..=255` followed by 1024
//! `0xFF` bytes. Thus `cm[i] == clip(i, 0, 255)`, which is what the Rust
//! code computes directly (the reachable C indices are in `-112..=255`).
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_qpeldsp_init_{x86,mips}` overrides are
//!   not ported (SIMD kernels belong to `rustmpeg-simd`). `ff_qpeldsp_init`
//!   installs the C reference functions, which are bit-exact with the asm
//!   kernels for all valid inputs.
//! * C supports negative strides when the caller points at the last row of a
//!   larger buffer. A safe Rust slice cannot address memory before its start,
//!   so only non-negative row offsets are supported; a negative offset
//!   panics with a clear message.
//! * C does not bounds-check the pixel buffers; Rust panics if a slice is too
//!   short for the requested block and its half-pel taps.
//!
//! # Traps
//!
//! * `QPEL_MC` is instantiated for `put_` (crop `(b + 16) >> 5`), `put_no_rnd_`
//!   (crop `(b + 15) >> 5`) and `avg_` (crop `(b + 16) >> 5`, then
//!   `(dst + c + 1) >> 1`).
//! * The standard `mc11` / `mc31` / `mc13` / `mc33` paths rewrite `halfH`
//!   in place with `put_pixelsN_l2_8` for `put_` / `avg_` and with
//!   `put_no_rnd_pixelsN_l2_8` for `put_no_rnd_`; the `avg_` instantiation
//!   still uses `put_pixelsN_l2_8` for that intermediate step and only
//!   averages with `dst` in the final `avg_pixelsN_l2_8`.
//! * The `*_old_c` exported functions intentionally use the older separable
//!   lowpass path (`halfV`, and four-source `l4` / two-source `l2`) and are
//!   not generally bit-identical to the `mc11`.. functions installed in the
//!   table.
//! * `*_mc00_c` are macros mapping to `ff_put_pixels8x8_c` /
//!   `ff_put_pixels16x16_c` (and the avg equivalents), so `put_no_rnd` mc00
//!   uses the same copy as `put` mc00.
//! * The `CONFIG_DIRAC_DECODER` wrappers in `qpeldsp.c` ignore `src[4]`
//!   (the 1/8-pel weights are used by `diracdsp.c` code, not here) and only
//!   use `src[0]` for put, `src[0..2]` for `l2`, `src[0..4]` for `l4`.
//! * `ff_put_pixels8_l2_8` takes `int` strides in C (not `ptrdiff_t`); the
//!   Rust signature keeps `i32` for those strides and `h`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

/// `MAX_NEG_CROP` (`mathops.h`).
pub const MAX_NEG_CROP: i32 = 1024;

/// `qpel_mc_func`: `void (*)(uint8_t *dst, const uint8_t *src,
/// ptrdiff_t stride)`.
pub type QpelMcFunc = fn(&mut [u8], &[u8], isize);

/// `QpelDSPContext` (`qpeldsp.h`).
#[derive(Clone, Copy)]
pub struct QpelDSPContext {
    /// `put_qpel_pixels_tab[2][16]`; `[0]` = 16-wide, `[1]` = 8-wide.
    pub put_qpel_pixels_tab: [[QpelMcFunc; 16]; 2],
    /// `avg_qpel_pixels_tab[2][16]`.
    pub avg_qpel_pixels_tab: [[QpelMcFunc; 16]; 2],
    /// `put_no_rnd_qpel_pixels_tab[2][16]`.
    pub put_no_rnd_qpel_pixels_tab: [[QpelMcFunc; 16]; 2],
}

impl Default for QpelDSPContext {
    fn default() -> Self {
        let mut c = Self {
            put_qpel_pixels_tab: [[ff_put_pixels16x16_c; 16]; 2],
            avg_qpel_pixels_tab: [[ff_avg_pixels16x16_c; 16]; 2],
            put_no_rnd_qpel_pixels_tab: [[ff_put_pixels16x16_c; 16]; 2],
        };
        ff_qpeldsp_init(&mut c);
        c
    }
}

#[inline]
fn row_offset(row: i32, stride: isize) -> usize {
    let off = row as isize * stride;
    assert!(
        off >= 0,
        "negative stride row offset {off} cannot be addressed by a Rust slice"
    );
    off as usize
}

#[inline]
fn rnd_avg(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
}

#[inline]
fn no_rnd_avg(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b)) >> 1) as u8
}

#[inline]
fn crop_byte(x: i32) -> u8 {
    if x < 0 {
        0
    } else if x > 255 {
        255
    } else {
        x as u8
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QpelMode {
    Put,
    PutNoRnd,
    Avg,
}

// --- pel_template.c (BIT_DEPTH 8) ---------------------------------------

fn pixels_put(dst: &mut [u8], src: &[u8], stride: isize, h: i32, width: usize) {
    for i in 0..h {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        dst[d..d + width].copy_from_slice(&src[s..s + width]);
    }
}

fn pixels_avg(dst: &mut [u8], src: &[u8], stride: isize, h: i32, width: usize) {
    for i in 0..h {
        let d = row_offset(i, stride);
        let s = row_offset(i, stride);
        for x in 0..width {
            dst[d + x] = rnd_avg(dst[d + x], src[s + x]);
        }
    }
}

// --- hpel_template.c / qpel_template.c pixel combination helpers --------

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
                no_rnd_avg(a, b)
            } else {
                rnd_avg(a, b)
            };
            dst[d + x] = if avg { rnd_avg(dst[d + x], v) } else { v };
        }
    }
}

fn pixels_l2_inplace(
    buf: &mut [u8],
    buf_stride: isize,
    src: &[u8],
    src_stride: isize,
    h: i32,
    width: usize,
    no_rnd: bool,
) {
    for i in 0..h {
        let d = row_offset(i, buf_stride);
        let s = row_offset(i, src_stride);
        for x in 0..width {
            let a = buf[d + x];
            let b = src[s + x];
            buf[d + x] = if no_rnd {
                no_rnd_avg(a, b)
            } else {
                rnd_avg(a, b)
            };
        }
    }
}

fn pixels_l4(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    src4: &[u8],
    dst_stride: isize,
    src_stride1: isize,
    src_stride2: isize,
    src_stride3: isize,
    src_stride4: isize,
    h: i32,
    width: usize,
    no_rnd: bool,
    avg: bool,
) {
    let bias = if no_rnd { 1 } else { 2 };
    for i in 0..h {
        let d = row_offset(i, dst_stride);
        let s1 = row_offset(i, src_stride1);
        let s2 = row_offset(i, src_stride2);
        let s3 = row_offset(i, src_stride3);
        let s4 = row_offset(i, src_stride4);
        for x in 0..width {
            let sum = u32::from(src1[s1 + x])
                + u32::from(src2[s2 + x])
                + u32::from(src3[s3 + x])
                + u32::from(src4[s4 + x])
                + bias;
            let v = (sum >> 2) as u8;
            dst[d + x] = if avg { rnd_avg(dst[d + x], v) } else { v };
        }
    }
}

// --- copy_block.h -------------------------------------------------------

fn copy_block(
    dst: &mut [u8],
    src: &[u8],
    dst_stride: isize,
    src_stride: isize,
    h: i32,
    width: usize,
) {
    for i in 0..h {
        let d = row_offset(i, dst_stride);
        let s = row_offset(i, src_stride);
        dst[d..d + width].copy_from_slice(&src[s..s + width]);
    }
}

// --- QPEL_MC lowpass filters -------------------------------------------

fn lowpass8_pixel(s: &[i32; 17], k: usize) -> i32 {
    match k {
        0 => (s[0] + s[1]) * 20 - (s[0] + s[2]) * 6 + (s[1] + s[3]) * 3 - (s[2] + s[4]),
        1 => (s[1] + s[2]) * 20 - (s[0] + s[3]) * 6 + (s[0] + s[4]) * 3 - (s[1] + s[5]),
        2 => (s[2] + s[3]) * 20 - (s[1] + s[4]) * 6 + (s[0] + s[5]) * 3 - (s[0] + s[6]),
        3 => (s[3] + s[4]) * 20 - (s[2] + s[5]) * 6 + (s[1] + s[6]) * 3 - (s[0] + s[7]),
        4 => (s[4] + s[5]) * 20 - (s[3] + s[6]) * 6 + (s[2] + s[7]) * 3 - (s[1] + s[8]),
        5 => (s[5] + s[6]) * 20 - (s[4] + s[7]) * 6 + (s[3] + s[8]) * 3 - (s[2] + s[8]),
        6 => (s[6] + s[7]) * 20 - (s[5] + s[8]) * 6 + (s[4] + s[8]) * 3 - (s[3] + s[7]),
        7 => (s[7] + s[8]) * 20 - (s[6] + s[8]) * 6 + (s[5] + s[7]) * 3 - (s[4] + s[6]),
        _ => 0,
    }
}

fn lowpass16_pixel(s: &[i32; 17], k: usize) -> i32 {
    match k {
        0 => (s[0] + s[1]) * 20 - (s[0] + s[2]) * 6 + (s[1] + s[3]) * 3 - (s[2] + s[4]),
        1 => (s[1] + s[2]) * 20 - (s[0] + s[3]) * 6 + (s[0] + s[4]) * 3 - (s[1] + s[5]),
        2 => (s[2] + s[3]) * 20 - (s[1] + s[4]) * 6 + (s[0] + s[5]) * 3 - (s[0] + s[6]),
        3 => (s[3] + s[4]) * 20 - (s[2] + s[5]) * 6 + (s[1] + s[6]) * 3 - (s[0] + s[7]),
        4 => (s[4] + s[5]) * 20 - (s[3] + s[6]) * 6 + (s[2] + s[7]) * 3 - (s[1] + s[8]),
        5 => (s[5] + s[6]) * 20 - (s[4] + s[7]) * 6 + (s[3] + s[8]) * 3 - (s[2] + s[9]),
        6 => (s[6] + s[7]) * 20 - (s[5] + s[8]) * 6 + (s[4] + s[9]) * 3 - (s[3] + s[10]),
        7 => (s[7] + s[8]) * 20 - (s[6] + s[9]) * 6 + (s[5] + s[10]) * 3 - (s[4] + s[11]),
        8 => (s[8] + s[9]) * 20 - (s[7] + s[10]) * 6 + (s[6] + s[11]) * 3 - (s[5] + s[12]),
        9 => (s[9] + s[10]) * 20 - (s[8] + s[11]) * 6 + (s[7] + s[12]) * 3 - (s[6] + s[13]),
        10 => (s[10] + s[11]) * 20 - (s[9] + s[12]) * 6 + (s[8] + s[13]) * 3 - (s[7] + s[14]),
        11 => (s[11] + s[12]) * 20 - (s[10] + s[13]) * 6 + (s[9] + s[14]) * 3 - (s[8] + s[15]),
        12 => (s[12] + s[13]) * 20 - (s[11] + s[14]) * 6 + (s[10] + s[15]) * 3 - (s[9] + s[16]),
        13 => (s[13] + s[14]) * 20 - (s[12] + s[15]) * 6 + (s[11] + s[16]) * 3 - (s[10] + s[16]),
        14 => (s[14] + s[15]) * 20 - (s[13] + s[16]) * 6 + (s[12] + s[16]) * 3 - (s[11] + s[15]),
        15 => (s[15] + s[16]) * 20 - (s[14] + s[16]) * 6 + (s[13] + s[15]) * 3 - (s[12] + s[14]),
        _ => 0,
    }
}

fn store_crop(dst: &mut u8, val: i32, mode: QpelMode) {
    let c = if mode == QpelMode::PutNoRnd {
        crop_byte((val + 15) >> 5)
    } else {
        crop_byte((val + 16) >> 5)
    };
    *dst = match mode {
        QpelMode::Avg => (((i32::from(*dst)) + i32::from(c) + 1) >> 1) as u8,
        _ => c,
    };
}

fn h_lowpass(
    dst: &mut [u8],
    dst_stride: isize,
    src: &[u8],
    src_stride: isize,
    h: i32,
    width: usize,
    mode: QpelMode,
) {
    for i in 0..h {
        let d = row_offset(i, dst_stride);
        let s = row_offset(i, src_stride);
        let mut taps = [0i32; 17];
        for (k, t) in taps.iter_mut().enumerate().take(width + 1) {
            *t = i32::from(src[s + k]);
        }
        for k in 0..width {
            let val = if width == 8 {
                lowpass8_pixel(&taps, k)
            } else {
                lowpass16_pixel(&taps, k)
            };
            store_crop(&mut dst[d + k], val, mode);
        }
    }
}

fn v_lowpass(
    dst: &mut [u8],
    dst_stride: isize,
    src: &[u8],
    src_stride: isize,
    width: usize,
    mode: QpelMode,
) {
    for col in 0..width {
        let mut taps = [0i32; 17];
        for (k, t) in taps.iter_mut().enumerate().take(width + 1) {
            let s = row_offset(k as i32, src_stride);
            *t = i32::from(src[s + col]);
        }
        for k in 0..width {
            let val = if width == 8 {
                lowpass8_pixel(&taps, k)
            } else {
                lowpass16_pixel(&taps, k)
            };
            let d = row_offset(k as i32, dst_stride);
            store_crop(&mut dst[d + col], val, mode);
        }
    }
}

// --- QPEL_MC body -------------------------------------------------------

fn l2_mode(
    dst: &mut [u8],
    dst_stride: isize,
    src1: &[u8],
    src_stride1: isize,
    src2: &[u8],
    src_stride2: isize,
    h: i32,
    width: usize,
    mode: QpelMode,
) {
    match mode {
        QpelMode::Put => pixels_l2(
            dst,
            src1,
            src2,
            dst_stride,
            src_stride1,
            src_stride2,
            h,
            width,
            false,
            false,
        ),
        QpelMode::PutNoRnd => pixels_l2(
            dst,
            src1,
            src2,
            dst_stride,
            src_stride1,
            src_stride2,
            h,
            width,
            true,
            false,
        ),
        QpelMode::Avg => pixels_l2(
            dst,
            src1,
            src2,
            dst_stride,
            src_stride1,
            src_stride2,
            h,
            width,
            false,
            true,
        ),
    }
}

fn qpel_mc(size: usize, mode: QpelMode, mc: usize, dst: &mut [u8], src: &[u8], stride: isize) {
    let full_stride: isize = if size == 8 { 16 } else { 24 };
    let half_stride = size as isize;
    let h = size as i32;
    // Intermediate half blocks are always produced with the put-style
    // lowpass (`put ## RND ## mpeg4_qpel*_lowpass` in C), even in avg mode.
    let interp_mode = if mode == QpelMode::Avg {
        QpelMode::Put
    } else {
        mode
    };
    let mut full = [0u8; 408];
    let mut half_h = [0u8; 408];
    let mut half_v = [0u8; 408];
    let mut half_hv = [0u8; 408];

    match mc {
        1 => {
            // mc10
            h_lowpass(
                &mut half_h,
                half_stride,
                src,
                stride,
                h,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                src,
                stride,
                &half_h,
                half_stride,
                h,
                size,
                mode,
            );
        }
        2 => {
            // mc20
            h_lowpass(dst, stride, src, stride, h, size, mode);
        }
        3 => {
            // mc30
            h_lowpass(
                &mut half_h,
                half_stride,
                src,
                stride,
                h,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &src[1..],
                stride,
                &half_h,
                half_stride,
                h,
                size,
                mode,
            );
        }
        4 => {
            // mc01
            copy_block(&mut full, src, full_stride, stride, h + 1, size);
            v_lowpass(
                &mut half_v,
                half_stride,
                &full,
                full_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &full,
                full_stride,
                &half_v,
                half_stride,
                h,
                size,
                mode,
            );
        }
        5 => {
            // mc11
            copy_block(&mut full, src, full_stride, stride, h + 1, size + 1);
            h_lowpass(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                interp_mode,
            );
            pixels_l2_inplace(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                mode == QpelMode::PutNoRnd,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &half_h,
                half_stride,
                &half_hv,
                half_stride,
                h,
                size,
                mode,
            );
        }
        6 => {
            // mc21
            h_lowpass(
                &mut half_h,
                half_stride,
                src,
                stride,
                h + 1,
                size,
                interp_mode,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &half_h,
                half_stride,
                &half_hv,
                half_stride,
                h,
                size,
                mode,
            );
        }
        7 => {
            // mc31
            copy_block(&mut full, src, full_stride, stride, h + 1, size + 1);
            h_lowpass(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                interp_mode,
            );
            pixels_l2_inplace(
                &mut half_h,
                half_stride,
                &full[1..],
                full_stride,
                h + 1,
                size,
                mode == QpelMode::PutNoRnd,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &half_h,
                half_stride,
                &half_hv,
                half_stride,
                h,
                size,
                mode,
            );
        }
        8 => {
            // mc02
            copy_block(&mut full, src, full_stride, stride, h + 1, size);
            v_lowpass(dst, stride, &full, full_stride, size, mode);
        }
        9 => {
            // mc12
            copy_block(&mut full, src, full_stride, stride, h + 1, size + 1);
            h_lowpass(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                interp_mode,
            );
            pixels_l2_inplace(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                mode == QpelMode::PutNoRnd,
            );
            v_lowpass(dst, stride, &half_h, half_stride, size, mode);
        }
        10 => {
            // mc22
            h_lowpass(
                &mut half_h,
                half_stride,
                src,
                stride,
                h + 1,
                size,
                interp_mode,
            );
            v_lowpass(dst, stride, &half_h, half_stride, size, mode);
        }
        11 => {
            // mc32
            copy_block(&mut full, src, full_stride, stride, h + 1, size + 1);
            h_lowpass(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                interp_mode,
            );
            pixels_l2_inplace(
                &mut half_h,
                half_stride,
                &full[1..],
                full_stride,
                h + 1,
                size,
                mode == QpelMode::PutNoRnd,
            );
            v_lowpass(dst, stride, &half_h, half_stride, size, mode);
        }
        12 => {
            // mc03
            copy_block(&mut full, src, full_stride, stride, h + 1, size);
            v_lowpass(
                &mut half_v,
                half_stride,
                &full,
                full_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &full[full_stride as usize..],
                full_stride,
                &half_v,
                half_stride,
                h,
                size,
                mode,
            );
        }
        13 => {
            // mc13
            copy_block(&mut full, src, full_stride, stride, h + 1, size + 1);
            h_lowpass(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                interp_mode,
            );
            pixels_l2_inplace(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                mode == QpelMode::PutNoRnd,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &half_h[size..],
                half_stride,
                &half_hv,
                half_stride,
                h,
                size,
                mode,
            );
        }
        14 => {
            // mc23
            h_lowpass(
                &mut half_h,
                half_stride,
                src,
                stride,
                h + 1,
                size,
                interp_mode,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &half_h[size..],
                half_stride,
                &half_hv,
                half_stride,
                h,
                size,
                mode,
            );
        }
        15 => {
            // mc33
            copy_block(&mut full, src, full_stride, stride, h + 1, size + 1);
            h_lowpass(
                &mut half_h,
                half_stride,
                &full,
                full_stride,
                h + 1,
                size,
                interp_mode,
            );
            pixels_l2_inplace(
                &mut half_h,
                half_stride,
                &full[1..],
                full_stride,
                h + 1,
                size,
                mode == QpelMode::PutNoRnd,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &half_h[size..],
                half_stride,
                &half_hv,
                half_stride,
                h,
                size,
                mode,
            );
        }
        _ => {}
    }
}
// --- old exported QPEL_MC variants --------------------------------------

fn old_qpel_mc(size: usize, mode: QpelMode, mc: usize, dst: &mut [u8], src: &[u8], stride: isize) {
    let full_stride: isize = if size == 8 { 16 } else { 24 };
    let half_stride = size as isize;
    let h = size as i32;
    let interp_mode = if mode == QpelMode::Avg {
        QpelMode::Put
    } else {
        mode
    };
    let mut full = [0u8; 408];
    let mut half_h = [0u8; 408];
    let mut half_v = [0u8; 408];
    let mut half_hv = [0u8; 408];

    copy_block(&mut full, src, full_stride, stride, h + 1, size + 1);
    h_lowpass(
        &mut half_h,
        half_stride,
        &full,
        full_stride,
        h + 1,
        size,
        interp_mode,
    );

    match mc {
        11 | 13 => {
            v_lowpass(
                &mut half_v,
                half_stride,
                &full,
                full_stride,
                size,
                interp_mode,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            if mc == 11 {
                pixels_l4(
                    dst,
                    &full,
                    &half_h,
                    &half_v,
                    &half_hv,
                    stride,
                    full_stride,
                    half_stride,
                    half_stride,
                    half_stride,
                    h,
                    size,
                    mode == QpelMode::PutNoRnd,
                    mode == QpelMode::Avg,
                );
            } else {
                pixels_l4(
                    dst,
                    &full[full_stride as usize..],
                    &half_h[size..],
                    &half_v,
                    &half_hv,
                    stride,
                    full_stride,
                    half_stride,
                    half_stride,
                    half_stride,
                    h,
                    size,
                    mode == QpelMode::PutNoRnd,
                    mode == QpelMode::Avg,
                );
            }
        }
        31 | 33 => {
            v_lowpass(
                &mut half_v,
                half_stride,
                &full[1..],
                full_stride,
                size,
                interp_mode,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            if mc == 31 {
                pixels_l4(
                    dst,
                    &full[1..],
                    &half_h,
                    &half_v,
                    &half_hv,
                    stride,
                    full_stride,
                    half_stride,
                    half_stride,
                    half_stride,
                    h,
                    size,
                    mode == QpelMode::PutNoRnd,
                    mode == QpelMode::Avg,
                );
            } else {
                pixels_l4(
                    dst,
                    &full[full_stride as usize + 1..],
                    &half_h[size..],
                    &half_v,
                    &half_hv,
                    stride,
                    full_stride,
                    half_stride,
                    half_stride,
                    half_stride,
                    h,
                    size,
                    mode == QpelMode::PutNoRnd,
                    mode == QpelMode::Avg,
                );
            }
        }
        12 | 32 => {
            let full_src = if mc == 12 { &full[..] } else { &full[1..] };
            v_lowpass(
                &mut half_v,
                half_stride,
                full_src,
                full_stride,
                size,
                interp_mode,
            );
            v_lowpass(
                &mut half_hv,
                half_stride,
                &half_h,
                half_stride,
                size,
                interp_mode,
            );
            l2_mode(
                dst,
                stride,
                &half_v,
                half_stride,
                &half_hv,
                half_stride,
                h,
                size,
                mode,
            );
        }
        _ => {}
    }
}
// --- table callbacks ----------------------------------------------------

macro_rules! def_qpel_fn {
    ($name:ident, $size:expr, $mode:expr, $mc:expr) => {
        pub fn $name(dst: &mut [u8], src: &[u8], stride: isize) {
            qpel_mc($size, $mode, $mc, dst, src, stride);
        }
    };
}

macro_rules! def_old_qpel_fn {
    ($name:ident, $size:expr, $mode:expr, $mc:expr) => {
        pub fn $name(dst: &mut [u8], src: &[u8], stride: isize) {
            old_qpel_mc($size, $mode, $mc, dst, src, stride);
        }
    };
}

def_qpel_fn!(put_qpel8_mc10_c, 8, QpelMode::Put, 1);
def_qpel_fn!(put_qpel8_mc20_c, 8, QpelMode::Put, 2);
def_qpel_fn!(put_qpel8_mc30_c, 8, QpelMode::Put, 3);
def_qpel_fn!(put_qpel8_mc01_c, 8, QpelMode::Put, 4);
def_qpel_fn!(put_qpel8_mc11_c, 8, QpelMode::Put, 5);
def_qpel_fn!(put_qpel8_mc21_c, 8, QpelMode::Put, 6);
def_qpel_fn!(put_qpel8_mc31_c, 8, QpelMode::Put, 7);
def_qpel_fn!(put_qpel8_mc02_c, 8, QpelMode::Put, 8);
def_qpel_fn!(put_qpel8_mc12_c, 8, QpelMode::Put, 9);
def_qpel_fn!(put_qpel8_mc22_c, 8, QpelMode::Put, 10);
def_qpel_fn!(put_qpel8_mc32_c, 8, QpelMode::Put, 11);
def_qpel_fn!(put_qpel8_mc03_c, 8, QpelMode::Put, 12);
def_qpel_fn!(put_qpel8_mc13_c, 8, QpelMode::Put, 13);
def_qpel_fn!(put_qpel8_mc23_c, 8, QpelMode::Put, 14);
def_qpel_fn!(put_qpel8_mc33_c, 8, QpelMode::Put, 15);

def_qpel_fn!(put_qpel16_mc10_c, 16, QpelMode::Put, 1);
def_qpel_fn!(put_qpel16_mc20_c, 16, QpelMode::Put, 2);
def_qpel_fn!(put_qpel16_mc30_c, 16, QpelMode::Put, 3);
def_qpel_fn!(put_qpel16_mc01_c, 16, QpelMode::Put, 4);
def_qpel_fn!(put_qpel16_mc11_c, 16, QpelMode::Put, 5);
def_qpel_fn!(put_qpel16_mc21_c, 16, QpelMode::Put, 6);
def_qpel_fn!(put_qpel16_mc31_c, 16, QpelMode::Put, 7);
def_qpel_fn!(put_qpel16_mc02_c, 16, QpelMode::Put, 8);
def_qpel_fn!(put_qpel16_mc12_c, 16, QpelMode::Put, 9);
def_qpel_fn!(put_qpel16_mc22_c, 16, QpelMode::Put, 10);
def_qpel_fn!(put_qpel16_mc32_c, 16, QpelMode::Put, 11);
def_qpel_fn!(put_qpel16_mc03_c, 16, QpelMode::Put, 12);
def_qpel_fn!(put_qpel16_mc13_c, 16, QpelMode::Put, 13);
def_qpel_fn!(put_qpel16_mc23_c, 16, QpelMode::Put, 14);
def_qpel_fn!(put_qpel16_mc33_c, 16, QpelMode::Put, 15);

def_qpel_fn!(put_no_rnd_qpel8_mc10_c, 8, QpelMode::PutNoRnd, 1);
def_qpel_fn!(put_no_rnd_qpel8_mc20_c, 8, QpelMode::PutNoRnd, 2);
def_qpel_fn!(put_no_rnd_qpel8_mc30_c, 8, QpelMode::PutNoRnd, 3);
def_qpel_fn!(put_no_rnd_qpel8_mc01_c, 8, QpelMode::PutNoRnd, 4);
def_qpel_fn!(put_no_rnd_qpel8_mc11_c, 8, QpelMode::PutNoRnd, 5);
def_qpel_fn!(put_no_rnd_qpel8_mc21_c, 8, QpelMode::PutNoRnd, 6);
def_qpel_fn!(put_no_rnd_qpel8_mc31_c, 8, QpelMode::PutNoRnd, 7);
def_qpel_fn!(put_no_rnd_qpel8_mc02_c, 8, QpelMode::PutNoRnd, 8);
def_qpel_fn!(put_no_rnd_qpel8_mc12_c, 8, QpelMode::PutNoRnd, 9);
def_qpel_fn!(put_no_rnd_qpel8_mc22_c, 8, QpelMode::PutNoRnd, 10);
def_qpel_fn!(put_no_rnd_qpel8_mc32_c, 8, QpelMode::PutNoRnd, 11);
def_qpel_fn!(put_no_rnd_qpel8_mc03_c, 8, QpelMode::PutNoRnd, 12);
def_qpel_fn!(put_no_rnd_qpel8_mc13_c, 8, QpelMode::PutNoRnd, 13);
def_qpel_fn!(put_no_rnd_qpel8_mc23_c, 8, QpelMode::PutNoRnd, 14);
def_qpel_fn!(put_no_rnd_qpel8_mc33_c, 8, QpelMode::PutNoRnd, 15);

def_qpel_fn!(put_no_rnd_qpel16_mc10_c, 16, QpelMode::PutNoRnd, 1);
def_qpel_fn!(put_no_rnd_qpel16_mc20_c, 16, QpelMode::PutNoRnd, 2);
def_qpel_fn!(put_no_rnd_qpel16_mc30_c, 16, QpelMode::PutNoRnd, 3);
def_qpel_fn!(put_no_rnd_qpel16_mc01_c, 16, QpelMode::PutNoRnd, 4);
def_qpel_fn!(put_no_rnd_qpel16_mc11_c, 16, QpelMode::PutNoRnd, 5);
def_qpel_fn!(put_no_rnd_qpel16_mc21_c, 16, QpelMode::PutNoRnd, 6);
def_qpel_fn!(put_no_rnd_qpel16_mc31_c, 16, QpelMode::PutNoRnd, 7);
def_qpel_fn!(put_no_rnd_qpel16_mc02_c, 16, QpelMode::PutNoRnd, 8);
def_qpel_fn!(put_no_rnd_qpel16_mc12_c, 16, QpelMode::PutNoRnd, 9);
def_qpel_fn!(put_no_rnd_qpel16_mc22_c, 16, QpelMode::PutNoRnd, 10);
def_qpel_fn!(put_no_rnd_qpel16_mc32_c, 16, QpelMode::PutNoRnd, 11);
def_qpel_fn!(put_no_rnd_qpel16_mc03_c, 16, QpelMode::PutNoRnd, 12);
def_qpel_fn!(put_no_rnd_qpel16_mc13_c, 16, QpelMode::PutNoRnd, 13);
def_qpel_fn!(put_no_rnd_qpel16_mc23_c, 16, QpelMode::PutNoRnd, 14);
def_qpel_fn!(put_no_rnd_qpel16_mc33_c, 16, QpelMode::PutNoRnd, 15);

def_qpel_fn!(avg_qpel8_mc10_c, 8, QpelMode::Avg, 1);
def_qpel_fn!(avg_qpel8_mc20_c, 8, QpelMode::Avg, 2);
def_qpel_fn!(avg_qpel8_mc30_c, 8, QpelMode::Avg, 3);
def_qpel_fn!(avg_qpel8_mc01_c, 8, QpelMode::Avg, 4);
def_qpel_fn!(avg_qpel8_mc11_c, 8, QpelMode::Avg, 5);
def_qpel_fn!(avg_qpel8_mc21_c, 8, QpelMode::Avg, 6);
def_qpel_fn!(avg_qpel8_mc31_c, 8, QpelMode::Avg, 7);
def_qpel_fn!(avg_qpel8_mc02_c, 8, QpelMode::Avg, 8);
def_qpel_fn!(avg_qpel8_mc12_c, 8, QpelMode::Avg, 9);
def_qpel_fn!(avg_qpel8_mc22_c, 8, QpelMode::Avg, 10);
def_qpel_fn!(avg_qpel8_mc32_c, 8, QpelMode::Avg, 11);
def_qpel_fn!(avg_qpel8_mc03_c, 8, QpelMode::Avg, 12);
def_qpel_fn!(avg_qpel8_mc13_c, 8, QpelMode::Avg, 13);
def_qpel_fn!(avg_qpel8_mc23_c, 8, QpelMode::Avg, 14);
def_qpel_fn!(avg_qpel8_mc33_c, 8, QpelMode::Avg, 15);

def_qpel_fn!(avg_qpel16_mc10_c, 16, QpelMode::Avg, 1);
def_qpel_fn!(avg_qpel16_mc20_c, 16, QpelMode::Avg, 2);
def_qpel_fn!(avg_qpel16_mc30_c, 16, QpelMode::Avg, 3);
def_qpel_fn!(avg_qpel16_mc01_c, 16, QpelMode::Avg, 4);
def_qpel_fn!(avg_qpel16_mc11_c, 16, QpelMode::Avg, 5);
def_qpel_fn!(avg_qpel16_mc21_c, 16, QpelMode::Avg, 6);
def_qpel_fn!(avg_qpel16_mc31_c, 16, QpelMode::Avg, 7);
def_qpel_fn!(avg_qpel16_mc02_c, 16, QpelMode::Avg, 8);
def_qpel_fn!(avg_qpel16_mc12_c, 16, QpelMode::Avg, 9);
def_qpel_fn!(avg_qpel16_mc22_c, 16, QpelMode::Avg, 10);
def_qpel_fn!(avg_qpel16_mc32_c, 16, QpelMode::Avg, 11);
def_qpel_fn!(avg_qpel16_mc03_c, 16, QpelMode::Avg, 12);
def_qpel_fn!(avg_qpel16_mc13_c, 16, QpelMode::Avg, 13);
def_qpel_fn!(avg_qpel16_mc23_c, 16, QpelMode::Avg, 14);
def_qpel_fn!(avg_qpel16_mc33_c, 16, QpelMode::Avg, 15);

def_old_qpel_fn!(ff_put_qpel8_mc11_old_c, 8, QpelMode::Put, 11);
def_old_qpel_fn!(ff_put_qpel8_mc31_old_c, 8, QpelMode::Put, 31);
def_old_qpel_fn!(ff_put_qpel8_mc12_old_c, 8, QpelMode::Put, 12);
def_old_qpel_fn!(ff_put_qpel8_mc32_old_c, 8, QpelMode::Put, 32);
def_old_qpel_fn!(ff_put_qpel8_mc13_old_c, 8, QpelMode::Put, 13);
def_old_qpel_fn!(ff_put_qpel8_mc33_old_c, 8, QpelMode::Put, 33);
def_old_qpel_fn!(ff_put_qpel16_mc11_old_c, 16, QpelMode::Put, 11);
def_old_qpel_fn!(ff_put_qpel16_mc31_old_c, 16, QpelMode::Put, 31);
def_old_qpel_fn!(ff_put_qpel16_mc12_old_c, 16, QpelMode::Put, 12);
def_old_qpel_fn!(ff_put_qpel16_mc32_old_c, 16, QpelMode::Put, 32);
def_old_qpel_fn!(ff_put_qpel16_mc13_old_c, 16, QpelMode::Put, 13);
def_old_qpel_fn!(ff_put_qpel16_mc33_old_c, 16, QpelMode::Put, 33);

def_old_qpel_fn!(ff_put_no_rnd_qpel8_mc11_old_c, 8, QpelMode::PutNoRnd, 11);
def_old_qpel_fn!(ff_put_no_rnd_qpel8_mc31_old_c, 8, QpelMode::PutNoRnd, 31);
def_old_qpel_fn!(ff_put_no_rnd_qpel8_mc12_old_c, 8, QpelMode::PutNoRnd, 12);
def_old_qpel_fn!(ff_put_no_rnd_qpel8_mc32_old_c, 8, QpelMode::PutNoRnd, 32);
def_old_qpel_fn!(ff_put_no_rnd_qpel8_mc13_old_c, 8, QpelMode::PutNoRnd, 13);
def_old_qpel_fn!(ff_put_no_rnd_qpel8_mc33_old_c, 8, QpelMode::PutNoRnd, 33);
def_old_qpel_fn!(ff_put_no_rnd_qpel16_mc11_old_c, 16, QpelMode::PutNoRnd, 11);
def_old_qpel_fn!(ff_put_no_rnd_qpel16_mc31_old_c, 16, QpelMode::PutNoRnd, 31);
def_old_qpel_fn!(ff_put_no_rnd_qpel16_mc12_old_c, 16, QpelMode::PutNoRnd, 12);
def_old_qpel_fn!(ff_put_no_rnd_qpel16_mc32_old_c, 16, QpelMode::PutNoRnd, 32);
def_old_qpel_fn!(ff_put_no_rnd_qpel16_mc13_old_c, 16, QpelMode::PutNoRnd, 13);
def_old_qpel_fn!(ff_put_no_rnd_qpel16_mc33_old_c, 16, QpelMode::PutNoRnd, 33);

def_old_qpel_fn!(ff_avg_qpel8_mc11_old_c, 8, QpelMode::Avg, 11);
def_old_qpel_fn!(ff_avg_qpel8_mc31_old_c, 8, QpelMode::Avg, 31);
def_old_qpel_fn!(ff_avg_qpel8_mc12_old_c, 8, QpelMode::Avg, 12);
def_old_qpel_fn!(ff_avg_qpel8_mc32_old_c, 8, QpelMode::Avg, 32);
def_old_qpel_fn!(ff_avg_qpel8_mc13_old_c, 8, QpelMode::Avg, 13);
def_old_qpel_fn!(ff_avg_qpel8_mc33_old_c, 8, QpelMode::Avg, 33);
def_old_qpel_fn!(ff_avg_qpel16_mc11_old_c, 16, QpelMode::Avg, 11);
def_old_qpel_fn!(ff_avg_qpel16_mc31_old_c, 16, QpelMode::Avg, 31);
def_old_qpel_fn!(ff_avg_qpel16_mc12_old_c, 16, QpelMode::Avg, 12);
def_old_qpel_fn!(ff_avg_qpel16_mc32_old_c, 16, QpelMode::Avg, 32);
def_old_qpel_fn!(ff_avg_qpel16_mc13_old_c, 16, QpelMode::Avg, 13);
def_old_qpel_fn!(ff_avg_qpel16_mc33_old_c, 16, QpelMode::Avg, 33);

// --- public pixel helpers ----------------------------------------------

/// `void ff_put_pixels8x8_c(uint8_t *dst, const uint8_t *src,
/// ptrdiff_t stride)`.
pub fn ff_put_pixels8x8_c(dst: &mut [u8], src: &[u8], stride: isize) {
    pixels_put(dst, src, stride, 8, 8);
}

/// `void ff_avg_pixels8x8_c(uint8_t *dst, const uint8_t *src,
/// ptrdiff_t stride)`.
pub fn ff_avg_pixels8x8_c(dst: &mut [u8], src: &[u8], stride: isize) {
    pixels_avg(dst, src, stride, 8, 8);
}

/// `void ff_put_pixels16x16_c(uint8_t *dst, const uint8_t *src,
/// ptrdiff_t stride)`.
pub fn ff_put_pixels16x16_c(dst: &mut [u8], src: &[u8], stride: isize) {
    pixels_put(dst, src, stride, 16, 16);
}

/// `void ff_avg_pixels16x16_c(uint8_t *dst, const uint8_t *src,
/// ptrdiff_t stride)`.
pub fn ff_avg_pixels16x16_c(dst: &mut [u8], src: &[u8], stride: isize) {
    pixels_avg(dst, src, stride, 16, 16);
}

/// `void ff_put_pixels8_l2_8(uint8_t *dst, const uint8_t *src1,
/// const uint8_t *src2, int dst_stride, int src_stride1, int src_stride2,
/// int h)`.
pub fn ff_put_pixels8_l2_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    dst_stride: i32,
    src_stride1: i32,
    src_stride2: i32,
    h: i32,
) {
    pixels_l2(
        dst,
        src1,
        src2,
        dst_stride as isize,
        src_stride1 as isize,
        src_stride2 as isize,
        h,
        8,
        false,
        false,
    );
}

// --- Dirac wrappers (CONFIG_DIRAC_DECODER) ------------------------------

fn dirac_put(dst: &mut [u8], src: &[&[u8]; 5], stride: isize, h: i32, width: usize) {
    match width {
        8 => pixels_put(dst, src[0], stride, h, 8),
        16 => pixels_put(dst, src[0], stride, h, 16),
        32 => {
            pixels_put(dst, src[0], stride, h, 16);
            pixels_put(&mut dst[16..], &src[0][16..], stride, h, 16);
        }
        _ => {}
    }
}

fn dirac_avg(dst: &mut [u8], src: &[&[u8]; 5], stride: isize, h: i32, width: usize) {
    match width {
        8 => pixels_avg(dst, src[0], stride, h, 8),
        16 => pixels_avg(dst, src[0], stride, h, 16),
        32 => {
            pixels_avg(dst, src[0], stride, h, 16);
            pixels_avg(&mut dst[16..], &src[0][16..], stride, h, 16);
        }
        _ => {}
    }
}

fn dirac_l2(
    dst: &mut [u8],
    src: &[&[u8]; 5],
    stride: isize,
    h: i32,
    width: usize,
    avg: bool,
) {
    match width {
        8 => pixels_l2(
            dst, src[0], src[1], stride, stride, stride, h, 8, false, avg,
        ),
        16 => pixels_l2(
            dst, src[0], src[1], stride, stride, stride, h, 16, false, avg,
        ),
        32 => {
            pixels_l2(
                dst, src[0], src[1], stride, stride, stride, h, 16, false, avg,
            );
            pixels_l2(
                &mut dst[16..],
                &src[0][16..],
                &src[1][16..],
                stride,
                stride,
                stride,
                h,
                16,
                false,
                avg,
            );
        }
        _ => {}
    }
}

fn dirac_l4(
    dst: &mut [u8],
    src: &[&[u8]; 5],
    stride: isize,
    h: i32,
    width: usize,
    avg: bool,
) {
    match width {
        8 => pixels_l4(
            dst, src[0], src[1], src[2], src[3], stride, stride, stride, stride, stride, h, 8,
            false, avg,
        ),
        16 => pixels_l4(
            dst, src[0], src[1], src[2], src[3], stride, stride, stride, stride, stride, h, 16,
            false, avg,
        ),
        32 => {
            pixels_l4(
                dst, src[0], src[1], src[2], src[3], stride, stride, stride, stride, stride, h,
                16, false, avg,
            );
            pixels_l4(
                &mut dst[16..],
                &src[0][16..],
                &src[1][16..],
                &src[2][16..],
                &src[3][16..],
                stride,
                stride,
                stride,
                stride,
                stride,
                h,
                16,
                false,
                avg,
            );
        }
        _ => {}
    }
}

macro_rules! def_dirac {
    ($name:ident, $kind:ident, $width:expr) => {
        pub fn $name(dst: &mut [u8], src: &[&[u8]; 5], stride: isize, h: i32) {
            $kind(dst, src, stride, h, $width);
        }
    };
}

def_dirac!(ff_put_dirac_pixels8_c, dirac_put, 8);
def_dirac!(ff_put_dirac_pixels16_c, dirac_put, 16);
def_dirac!(ff_put_dirac_pixels32_c, dirac_put, 32);
def_dirac!(ff_put_dirac_pixels8_l2_c, dirac_l2_put, 8);
def_dirac!(ff_put_dirac_pixels16_l2_c, dirac_l2_put, 16);
def_dirac!(ff_put_dirac_pixels32_l2_c, dirac_l2_put, 32);
def_dirac!(ff_put_dirac_pixels8_l4_c, dirac_l4_put, 8);
def_dirac!(ff_put_dirac_pixels16_l4_c, dirac_l4_put, 16);
def_dirac!(ff_put_dirac_pixels32_l4_c, dirac_l4_put, 32);
def_dirac!(ff_avg_dirac_pixels8_c, dirac_avg, 8);
def_dirac!(ff_avg_dirac_pixels16_c, dirac_avg, 16);
def_dirac!(ff_avg_dirac_pixels32_c, dirac_avg, 32);
def_dirac!(ff_avg_dirac_pixels8_l2_c, dirac_l2_avg, 8);
def_dirac!(ff_avg_dirac_pixels16_l2_c, dirac_l2_avg, 16);
def_dirac!(ff_avg_dirac_pixels32_l2_c, dirac_l2_avg, 32);
def_dirac!(ff_avg_dirac_pixels8_l4_c, dirac_l4_avg, 8);
def_dirac!(ff_avg_dirac_pixels16_l4_c, dirac_l4_avg, 16);
def_dirac!(ff_avg_dirac_pixels32_l4_c, dirac_l4_avg, 32);

fn dirac_l2_put(
    dst: &mut [u8],
    src: &[&[u8]; 5],
    stride: isize,
    h: i32,
    width: usize,
) {
    dirac_l2(dst, src, stride, h, width, false);
}

fn dirac_l2_avg(
    dst: &mut [u8],
    src: &[&[u8]; 5],
    stride: isize,
    h: i32,
    width: usize,
) {
    dirac_l2(dst, src, stride, h, width, true);
}

fn dirac_l4_put(
    dst: &mut [u8],
    src: &[&[u8]; 5],
    stride: isize,
    h: i32,
    width: usize,
) {
    dirac_l4(dst, src, stride, h, width, false);
}

fn dirac_l4_avg(
    dst: &mut [u8],
    src: &[&[u8]; 5],
    stride: isize,
    h: i32,
    width: usize,
) {
    dirac_l4(dst, src, stride, h, width, true);
}

/// `av_cold void ff_qpeldsp_init(QpelDSPContext *c)`.
pub fn ff_qpeldsp_init(c: &mut QpelDSPContext) {
    c.put_qpel_pixels_tab[0] = [
        ff_put_pixels16x16_c,
        put_qpel16_mc10_c,
        put_qpel16_mc20_c,
        put_qpel16_mc30_c,
        put_qpel16_mc01_c,
        put_qpel16_mc11_c,
        put_qpel16_mc21_c,
        put_qpel16_mc31_c,
        put_qpel16_mc02_c,
        put_qpel16_mc12_c,
        put_qpel16_mc22_c,
        put_qpel16_mc32_c,
        put_qpel16_mc03_c,
        put_qpel16_mc13_c,
        put_qpel16_mc23_c,
        put_qpel16_mc33_c,
    ];
    c.put_qpel_pixels_tab[1] = [
        ff_put_pixels8x8_c,
        put_qpel8_mc10_c,
        put_qpel8_mc20_c,
        put_qpel8_mc30_c,
        put_qpel8_mc01_c,
        put_qpel8_mc11_c,
        put_qpel8_mc21_c,
        put_qpel8_mc31_c,
        put_qpel8_mc02_c,
        put_qpel8_mc12_c,
        put_qpel8_mc22_c,
        put_qpel8_mc32_c,
        put_qpel8_mc03_c,
        put_qpel8_mc13_c,
        put_qpel8_mc23_c,
        put_qpel8_mc33_c,
    ];
    c.avg_qpel_pixels_tab[0] = [
        ff_avg_pixels16x16_c,
        avg_qpel16_mc10_c,
        avg_qpel16_mc20_c,
        avg_qpel16_mc30_c,
        avg_qpel16_mc01_c,
        avg_qpel16_mc11_c,
        avg_qpel16_mc21_c,
        avg_qpel16_mc31_c,
        avg_qpel16_mc02_c,
        avg_qpel16_mc12_c,
        avg_qpel16_mc22_c,
        avg_qpel16_mc32_c,
        avg_qpel16_mc03_c,
        avg_qpel16_mc13_c,
        avg_qpel16_mc23_c,
        avg_qpel16_mc33_c,
    ];
    c.avg_qpel_pixels_tab[1] = [
        ff_avg_pixels8x8_c,
        avg_qpel8_mc10_c,
        avg_qpel8_mc20_c,
        avg_qpel8_mc30_c,
        avg_qpel8_mc01_c,
        avg_qpel8_mc11_c,
        avg_qpel8_mc21_c,
        avg_qpel8_mc31_c,
        avg_qpel8_mc02_c,
        avg_qpel8_mc12_c,
        avg_qpel8_mc22_c,
        avg_qpel8_mc32_c,
        avg_qpel8_mc03_c,
        avg_qpel8_mc13_c,
        avg_qpel8_mc23_c,
        avg_qpel8_mc33_c,
    ];
    c.put_no_rnd_qpel_pixels_tab[0] = [
        ff_put_pixels16x16_c,
        put_no_rnd_qpel16_mc10_c,
        put_no_rnd_qpel16_mc20_c,
        put_no_rnd_qpel16_mc30_c,
        put_no_rnd_qpel16_mc01_c,
        put_no_rnd_qpel16_mc11_c,
        put_no_rnd_qpel16_mc21_c,
        put_no_rnd_qpel16_mc31_c,
        put_no_rnd_qpel16_mc02_c,
        put_no_rnd_qpel16_mc12_c,
        put_no_rnd_qpel16_mc22_c,
        put_no_rnd_qpel16_mc32_c,
        put_no_rnd_qpel16_mc03_c,
        put_no_rnd_qpel16_mc13_c,
        put_no_rnd_qpel16_mc23_c,
        put_no_rnd_qpel16_mc33_c,
    ];
    c.put_no_rnd_qpel_pixels_tab[1] = [
        ff_put_pixels8x8_c,
        put_no_rnd_qpel8_mc10_c,
        put_no_rnd_qpel8_mc20_c,
        put_no_rnd_qpel8_mc30_c,
        put_no_rnd_qpel8_mc01_c,
        put_no_rnd_qpel8_mc11_c,
        put_no_rnd_qpel8_mc21_c,
        put_no_rnd_qpel8_mc31_c,
        put_no_rnd_qpel8_mc02_c,
        put_no_rnd_qpel8_mc12_c,
        put_no_rnd_qpel8_mc22_c,
        put_no_rnd_qpel8_mc32_c,
        put_no_rnd_qpel8_mc03_c,
        put_no_rnd_qpel8_mc13_c,
        put_no_rnd_qpel8_mc23_c,
        put_no_rnd_qpel8_mc33_c,
    ];
}
