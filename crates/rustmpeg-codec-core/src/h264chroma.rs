/*
 * H.264 chroma MC (C reference) - port of libavcodec/h264chroma.c + h264chroma_template.c.
 *
 * Pure CPU, no SIMD. Supports bit_depth 8 and 9..=16 (16-bit path).
 */
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]

pub type H264ChromaMcFunc =
    fn(dst: &mut [u8], src: &[u8], src_stride: isize, h: i32, x: i32, y: i32);

#[derive(Clone, Copy)]
pub struct H264ChromaContext {
    pub put_h264_chroma_pixels_tab: [H264ChromaMcFunc; 4],
    pub avg_h264_chroma_pixels_tab: [H264ChromaMcFunc; 4],
}

impl Default for H264ChromaContext {
    fn default() -> Self {
        let mut c = Self {
            put_h264_chroma_pixels_tab: [put_h264_chroma_mc8_8_c; 4],
            avg_h264_chroma_pixels_tab: [avg_h264_chroma_mc8_8_c; 4],
        };
        ff_h264chroma_init(&mut c, 8);
        c
    }
}

fn clip_u8(v: i32) -> u8 { v.clamp(0, 255) as u8 }
fn av_clip_uintp2(v: i32, p: u32) -> u16 {
    let max = ((1u32 << p) - 1) as i32;
    v.clamp(0, max) as u16
}

#[inline(always)]
fn rd_u8(buf: &[u8], idx: isize) -> i32 { buf[idx as usize] as i32 }
#[inline(always)]
fn wr_u8(buf: &mut [u8], idx: isize, v: u8) { buf[idx as usize] = v; }

#[inline(always)]
fn rd_u16(buf: &[u8], idx_pix: isize) -> i32 {
    let i = (idx_pix as usize) * 2;
    u16::from_ne_bytes([buf[i], buf[i + 1]]) as i32
}
#[inline(always)]
fn wr_u16(buf: &mut [u8], idx_pix: isize, v: u16) {
    let i = (idx_pix as usize) * 2;
    let b = v.to_ne_bytes();
    buf[i] = b[0]; buf[i + 1] = b[1];
}

macro_rules! h264_chroma_mc {
    ($name:ident, $op:ident, $w:expr, $bd:expr) => {
        pub fn $name(dst: &mut [u8], src: &[u8], src_stride: isize, h: i32, x: i32, y: i32) {
            debug_assert!(x < 8 && y < 8 && x >= 0 && y >= 0);
            let a = (8 - x) * (8 - y);
            let b = x * (8 - y);
            let c = (8 - x) * y;
            let d = x * y;
            if $bd == 8 {
                let stride = src_stride;
                let mut di: isize = 0;
                let mut si: isize = 0;
                if d != 0 {
                    for _ in 0..h {
                        for n in 0..$w {
                            let v = a * rd_u8(src, si + n) + b * rd_u8(src, si + n + 1)
                                + c * rd_u8(src, si + stride + n) + d * rd_u8(src, si + stride + n + 1);
                            $op!(8, dst, di + n, v);
                        }
                        di += stride; si += stride;
                    }
                } else if b + c != 0 {
                    let e = b + c;
                    let step: isize = if c != 0 { stride } else { 1 };
                    for _ in 0..h {
                        for n in 0..$w {
                            let v = a * rd_u8(src, si + n) + e * rd_u8(src, si + step + n);
                            $op!(8, dst, di + n, v);
                        }
                        di += stride; si += stride;
                    }
                } else {
                    for _ in 0..h {
                        for n in 0..$w {
                            let v = a * rd_u8(src, si + n);
                            $op!(8, dst, di + n, v);
                        }
                        di += stride; si += stride;
                    }
                }
            } else {
                let stride = src_stride >> 1; // pixel stride
                let mut di: isize = 0;
                let mut si: isize = 0;
                if d != 0 {
                    for _ in 0..h {
                        for n in 0..$w {
                            let v = a * rd_u16(src, si + n) + b * rd_u16(src, si + n + 1)
                                + c * rd_u16(src, si + stride + n) + d * rd_u16(src, si + stride + n + 1);
                            $op!(16, dst, di + n, v, $bd);
                        }
                        di += stride; si += stride;
                    }
                } else if b + c != 0 {
                    let e = b + c;
                    let step: isize = if c != 0 { stride } else { 1 };
                    for _ in 0..h {
                        for n in 0..$w {
                            let v = a * rd_u16(src, si + n) + e * rd_u16(src, si + step + n);
                            $op!(16, dst, di + n, v, $bd);
                        }
                        di += stride; si += stride;
                    }
                } else {
                    for _ in 0..h {
                        for n in 0..$w {
                            let v = a * rd_u16(src, si + n);
                            $op!(16, dst, di + n, v, $bd);
                        }
                        di += stride; si += stride;
                    }
                }
            }
        }
    };
}

macro_rules! op_put {
    (8, $dst:expr, $idx:expr, $v:expr) => { wr_u8($dst, $idx, clip_u8((($v) + 32) >> 6)); };
    (16, $dst:expr, $idx:expr, $v:expr, $bd:expr) => { wr_u16($dst, $idx, av_clip_uintp2((($v) + 32) >> 6, $bd as u32)); };
}
macro_rules! op_avg {
    (8, $dst:expr, $idx:expr, $v:expr) => {
        let a0 = rd_u8($dst, $idx);
        wr_u8($dst, $idx, clip_u8((a0 + ((($v) + 32) >> 6) + 1) >> 1));
    };
    (16, $dst:expr, $idx:expr, $v:expr, $bd:expr) => {
        let a0 = rd_u16($dst, $idx);
        wr_u16($dst, $idx, av_clip_uintp2((a0 + ((($v) + 32) >> 6) + 1) >> 1, $bd as u32));
    };
}

h264_chroma_mc!(put_h264_chroma_mc8_8_c, op_put, 8isize, 8);
h264_chroma_mc!(put_h264_chroma_mc4_8_c, op_put, 4isize, 8);
h264_chroma_mc!(put_h264_chroma_mc2_8_c, op_put, 2isize, 8);
h264_chroma_mc!(avg_h264_chroma_mc8_8_c, op_avg, 8isize, 8);
h264_chroma_mc!(avg_h264_chroma_mc4_8_c, op_avg, 4isize, 8);
h264_chroma_mc!(avg_h264_chroma_mc2_8_c, op_avg, 2isize, 8);

h264_chroma_mc!(put_h264_chroma_mc8_16_c, op_put, 8isize, 16);
h264_chroma_mc!(put_h264_chroma_mc4_16_c, op_put, 4isize, 16);
h264_chroma_mc!(put_h264_chroma_mc2_16_c, op_put, 2isize, 16);
h264_chroma_mc!(avg_h264_chroma_mc8_16_c, op_avg, 8isize, 16);
h264_chroma_mc!(avg_h264_chroma_mc4_16_c, op_avg, 4isize, 16);
h264_chroma_mc!(avg_h264_chroma_mc2_16_c, op_avg, 2isize, 16);

pub fn ff_put_h264_chroma_mc2_8_c(dst: &mut [u8], src: &[u8], src_stride: isize, h: i32, x: i32, y: i32) { put_h264_chroma_mc2_8_c(dst, src, src_stride, h, x, y); }
pub fn ff_avg_h264_chroma_mc2_8_c(dst: &mut [u8], src: &[u8], src_stride: isize, h: i32, x: i32, y: i32) { avg_h264_chroma_mc2_8_c(dst, src, src_stride, h, x, y); }

pub fn ff_h264chroma_init(c: &mut H264ChromaContext, bit_depth: i32) {
    if bit_depth > 8 && bit_depth <= 16 {
        c.put_h264_chroma_pixels_tab[0] = put_h264_chroma_mc8_16_c;
        c.put_h264_chroma_pixels_tab[1] = put_h264_chroma_mc4_16_c;
        c.put_h264_chroma_pixels_tab[2] = put_h264_chroma_mc2_16_c;
        c.avg_h264_chroma_pixels_tab[0] = avg_h264_chroma_mc8_16_c;
        c.avg_h264_chroma_pixels_tab[1] = avg_h264_chroma_mc4_16_c;
        c.avg_h264_chroma_pixels_tab[2] = avg_h264_chroma_mc2_16_c;
    } else {
        c.put_h264_chroma_pixels_tab[0] = put_h264_chroma_mc8_8_c;
        c.put_h264_chroma_pixels_tab[1] = put_h264_chroma_mc4_8_c;
        c.put_h264_chroma_pixels_tab[2] = put_h264_chroma_mc2_8_c;
        c.avg_h264_chroma_pixels_tab[0] = avg_h264_chroma_mc8_8_c;
        c.avg_h264_chroma_pixels_tab[1] = avg_h264_chroma_mc4_8_c;
        c.avg_h264_chroma_pixels_tab[2] = avg_h264_chroma_mc2_8_c;
    }
    // no arch overrides in pure-Rust build
}
