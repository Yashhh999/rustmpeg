//! Snow video decoder - literal port of `libavcodec/snowdec.c`,
//! `libavcodec/snow.c`, `libavcodec/snow_dwt.c` and `libavcodec/snow.h`
//! (FFmpeg release/9.1), plus the scalar 8-bit H.264 quarter-pel and
//! video edge-emulation kernels used by Snow (`h264qpel_template.c`,
//! `videodsp_template.c`).

use rustmpeg_bitstream::RangeCoder;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SNOW;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::frame_flag;
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV410P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

const MAX_DECOMPOSITIONS: usize = 8;
const MAX_PLANES: usize = 4;
const MAX_REF_FRAMES: usize = 8;
const MAX_DECOMPOSITIONS_I: i32 = 8;
const QSHIFT: i32 = 5;
const QROOT: i32 = 1 << QSHIFT;
const LOSSLESS_QLOG: i32 = -128;
const FRAC_BITS: i32 = 4;
const LOG2_OBMC_MAX: i32 = 6;
const LOG2_MB_SIZE: i32 = 4;
const MB_SIZE: i32 = 1 << LOG2_MB_SIZE;
const HTAPS_MAX: i32 = 8;
const QBIAS_SHIFT: i32 = 3;
const QEXPSHIFT: i32 = 7 - FRAC_BITS + 8;
const MID_STATE: u8 = 128;
const BLOCK_INTRA: u8 = 1;
const DWT_97: i32 = 0;
const DWT_53: i32 = 1;

const W_AM: i32 = 3;
const W_AO: i32 = 0;
const W_AS: i32 = 1;
const W_BM: i32 = 1;
const W_BO: i32 = 8;
const W_BS: i32 = 4;
const W_CM: i32 = 1;
const W_CO: i32 = 0;
const W_CS: i32 = 0;
const W_DM: i32 = 3;
const W_DO: i32 = 4;
const W_DS: i32 = 3;

const OBMC32: [u8; 1024] = [
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1,
    1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6,
    6, 5, 5, 5, 4, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 1, 2, 2, 3, 3, 4, 5,
    5, 6, 7, 7, 8, 8, 9, 10, 10, 9, 8, 8, 7, 7, 6, 5, 5, 4, 3, 3, 2, 2, 1, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 14, 13, 12, 11, 10, 9, 8, 7,
    7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17,
    17, 16, 15, 14, 13, 12, 11, 10, 8, 7, 6, 5, 4, 3, 2, 1, 1, 2, 3, 5, 6, 8, 9, 10,
    12, 13, 14, 16, 17, 19, 20, 21, 21, 20, 19, 17, 16, 14, 13, 12, 10, 9, 8, 6, 5, 3, 2, 1,
    1, 2, 4, 6, 7, 9, 11, 12, 14, 15, 17, 19, 20, 22, 24, 25, 25, 24, 22, 20, 19, 17, 15, 14,
    12, 11, 9, 7, 6, 4, 2, 1, 1, 3, 5, 7, 8, 10, 12, 14, 16, 18, 20, 22, 23, 25, 27, 29,
    29, 27, 25, 23, 22, 20, 18, 16, 14, 12, 10, 8, 7, 5, 3, 1, 1, 3, 5, 7, 10, 12, 14, 16,
    18, 20, 22, 24, 27, 29, 31, 33, 33, 31, 29, 27, 24, 22, 20, 18, 16, 14, 12, 10, 7, 5, 3, 1,
    1, 4, 6, 8, 11, 13, 15, 18, 20, 23, 25, 27, 30, 32, 34, 37, 37, 34, 32, 30, 27, 25, 23, 20,
    18, 15, 13, 11, 8, 6, 4, 1, 1, 4, 7, 9, 12, 14, 17, 20, 22, 25, 28, 30, 33, 35, 38, 41,
    41, 38, 35, 33, 30, 28, 25, 22, 20, 17, 14, 12, 9, 7, 4, 1, 1, 4, 7, 10, 13, 16, 19, 22,
    24, 27, 30, 33, 36, 39, 42, 45, 45, 42, 39, 36, 33, 30, 27, 24, 22, 19, 16, 13, 10, 7, 4, 1,
    2, 5, 8, 11, 14, 17, 20, 23, 27, 30, 33, 36, 39, 42, 45, 48, 48, 45, 42, 39, 36, 33, 30, 27,
    23, 20, 17, 14, 11, 8, 5, 2, 2, 5, 8, 12, 15, 19, 22, 25, 29, 32, 35, 39, 42, 46, 49, 52,
    52, 49, 46, 42, 39, 35, 32, 29, 25, 22, 19, 15, 12, 8, 5, 2, 2, 5, 9, 13, 16, 20, 24, 27,
    31, 34, 38, 42, 45, 49, 53, 56, 56, 53, 49, 45, 42, 38, 34, 31, 27, 24, 20, 16, 13, 9, 5, 2,
    2, 6, 10, 14, 17, 21, 25, 29, 33, 37, 41, 45, 48, 52, 56, 60, 60, 56, 52, 48, 45, 41, 37, 33,
    29, 25, 21, 17, 14, 10, 6, 2, 2, 6, 10, 14, 17, 21, 25, 29, 33, 37, 41, 45, 48, 52, 56, 60,
    60, 56, 52, 48, 45, 41, 37, 33, 29, 25, 21, 17, 14, 10, 6, 2, 2, 5, 9, 13, 16, 20, 24, 27,
    31, 34, 38, 42, 45, 49, 53, 56, 56, 53, 49, 45, 42, 38, 34, 31, 27, 24, 20, 16, 13, 9, 5, 2,
    2, 5, 8, 12, 15, 19, 22, 25, 29, 32, 35, 39, 42, 46, 49, 52, 52, 49, 46, 42, 39, 35, 32, 29,
    25, 22, 19, 15, 12, 8, 5, 2, 2, 5, 8, 11, 14, 17, 20, 23, 27, 30, 33, 36, 39, 42, 45, 48,
    48, 45, 42, 39, 36, 33, 30, 27, 23, 20, 17, 14, 11, 8, 5, 2, 1, 4, 7, 10, 13, 16, 19, 22,
    24, 27, 30, 33, 36, 39, 42, 45, 45, 42, 39, 36, 33, 30, 27, 24, 22, 19, 16, 13, 10, 7, 4, 1,
    1, 4, 7, 9, 12, 14, 17, 20, 22, 25, 28, 30, 33, 35, 38, 41, 41, 38, 35, 33, 30, 28, 25, 22,
    20, 17, 14, 12, 9, 7, 4, 1, 1, 4, 6, 8, 11, 13, 15, 18, 20, 23, 25, 27, 30, 32, 34, 37,
    37, 34, 32, 30, 27, 25, 23, 20, 18, 15, 13, 11, 8, 6, 4, 1, 1, 3, 5, 7, 10, 12, 14, 16,
    18, 20, 22, 24, 27, 29, 31, 33, 33, 31, 29, 27, 24, 22, 20, 18, 16, 14, 12, 10, 7, 5, 3, 1,
    1, 3, 5, 7, 8, 10, 12, 14, 16, 18, 20, 22, 23, 25, 27, 29, 29, 27, 25, 23, 22, 20, 18, 16,
    14, 12, 10, 8, 7, 5, 3, 1, 1, 2, 4, 6, 7, 9, 11, 12, 14, 15, 17, 19, 20, 22, 24, 25,
    25, 24, 22, 20, 19, 17, 15, 14, 12, 11, 9, 7, 6, 4, 2, 1, 1, 2, 3, 5, 6, 8, 9, 10,
    12, 13, 14, 16, 17, 19, 20, 21, 21, 20, 19, 17, 16, 14, 13, 12, 10, 9, 8, 6, 5, 3, 2, 1,
    1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 17, 16, 15, 14, 13, 12, 11, 10,
    8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14,
    14, 13, 12, 11, 10, 9, 8, 7, 7, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 2, 3, 3, 4, 5,
    5, 6, 7, 7, 8, 8, 9, 10, 10, 9, 8, 8, 7, 7, 6, 5, 5, 4, 3, 3, 2, 2, 1, 0,
    0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 5, 5, 5, 4, 4, 4, 3,
    3, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
    2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0,
];

const OBMC16: [u8; 256] = [
    0, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 2, 2, 1, 1, 0, 1, 2, 4, 5, 7, 8, 10, 11,
    11, 10, 8, 7, 5, 4, 2, 1, 1, 4, 6, 9, 11, 14, 16, 19, 19, 16, 14, 11, 9, 6, 4, 1,
    2, 5, 9, 12, 16, 19, 23, 26, 26, 23, 19, 16, 12, 9, 5, 2, 2, 7, 11, 16, 20, 25, 29, 34,
    34, 29, 25, 20, 16, 11, 7, 2, 3, 8, 14, 19, 25, 30, 36, 41, 41, 36, 30, 25, 19, 14, 8, 3,
    3, 10, 16, 23, 29, 36, 42, 49, 49, 42, 36, 29, 23, 16, 10, 3, 4, 11, 19, 26, 34, 41, 49, 56,
    56, 49, 41, 34, 26, 19, 11, 4, 4, 11, 19, 26, 34, 41, 49, 56, 56, 49, 41, 34, 26, 19, 11, 4,
    3, 10, 16, 23, 29, 36, 42, 49, 49, 42, 36, 29, 23, 16, 10, 3, 3, 8, 14, 19, 25, 30, 36, 41,
    41, 36, 30, 25, 19, 14, 8, 3, 2, 7, 11, 16, 20, 25, 29, 34, 34, 29, 25, 20, 16, 11, 7, 2,
    2, 5, 9, 12, 16, 19, 23, 26, 26, 23, 19, 16, 12, 9, 5, 2, 1, 4, 6, 9, 11, 14, 16, 19,
    19, 16, 14, 11, 9, 6, 4, 1, 1, 2, 4, 5, 7, 8, 10, 11, 11, 10, 8, 7, 5, 4, 2, 1,
    0, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 2, 2, 1, 1, 0,
];

const OBMC8: [u8; 64] = [
    1, 3, 5, 7, 7, 5, 3, 1, 3, 9, 15, 21, 21, 15, 9, 3, 5, 15, 25, 35, 35, 25, 15, 5,
    7, 21, 35, 49, 49, 35, 21, 7, 7, 21, 35, 49, 49, 35, 21, 7, 5, 15, 25, 35, 35, 25, 15, 5,
    3, 9, 15, 21, 21, 15, 9, 3, 1, 3, 5, 7, 7, 5, 3, 1,
];

const OBMC4: [u8; 16] = [
    4, 12, 12, 4, 12, 36, 36, 12, 12, 36, 36, 12, 4, 12, 12, 4,
];

const FF_QUANT3BA: [i8; 256] = [
    0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
];

const FF_QEXP: [u8; 32] = [
    128, 131, 134, 137, 140, 143, 146, 149, 152, 156, 159, 162, 166, 170, 173, 177, 181, 185, 189, 193, 197, 202, 206, 211, 215, 220, 225, 230, 235, 240, 245, 251,
];

const OBMC_TAB: [&[u8]; 4] = [&OBMC32, &OBMC16, &OBMC8, &OBMC4];

#[inline]
fn avpriv_mirror(mut x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    while (x as u32) > (w as u32) {
        x = -x;
        if x < 0 {
            x += 2 * w;
        }
    }
    x
}

#[inline]
fn av_log2(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if b > a {
        if c > b {
            b
        } else if c > a {
            c
        } else {
            a
        }
    } else if c > a {
        a
    } else if c > b {
        c
    } else {
        b
    }
}

#[inline]
fn clip_uint8(v: i32) -> u8 {
    if v & !0xff != 0 {
        (!v >> 31) as u8
    } else {
        v as u8
    }
}

#[inline]
fn get_u8(buf: &[u8], idx: i64) -> u8 {
    if idx < 0 {
        0
    } else {
        buf.get(idx as usize).copied().unwrap_or(0)
    }
}

#[inline]
fn set_u8(buf: &mut [u8], idx: i64, v: u8) {
    if idx >= 0 {
        if let Some(p) = buf.get_mut(idx as usize) {
            *p = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Range coder symbol helpers (snowdec.c)
// ---------------------------------------------------------------------------

fn get_symbol(c: &mut RangeCoder, state: &mut [u8], is_signed: bool) -> i32 {
    if c.get_rac(&mut state[0]) != 0 {
        return 0;
    }
    let mut e: i32 = 0;
    loop {
        let idx = 1 + e.min(9) as usize;
        if c.get_rac(&mut state[idx]) == 0 {
            break;
        }
        e += 1;
        if e > 31 {
            return AVERROR_INVALIDDATA;
        }
    }
    let mut a: u32 = 1;
    let mut i = e - 1;
    while i >= 0 {
        let idx = 22 + i.min(9) as usize;
        a = a.wrapping_add(a).wrapping_add(c.get_rac(&mut state[idx]) as u32);
        i -= 1;
    }
    let neg = if is_signed && c.get_rac(&mut state[11 + e.min(10) as usize]) != 0 {
        -1i32
    } else {
        0i32
    };
    let u = neg as u32;
    (a ^ u).wrapping_sub(u) as i32
}

fn get_symbol2(c: &mut RangeCoder, state: &mut [u8], log2_in: i32) -> i32 {
    let mut log2 = log2_in;
    let mut r: i32 = if log2 >= 0 { 1i32 << log2 } else { 1 };
    let mut v: i32 = 0;
    while log2 < 28 && c.get_rac(&mut state[(4 + log2) as usize]) != 0 {
        v = v.wrapping_add(r);
        log2 += 1;
        if log2 > 0 {
            r = r.wrapping_add(r);
        }
    }
    let mut i = log2 - 1;
    while i >= 0 {
        v = v.wrapping_add(c.get_rac(&mut state[(31 - i) as usize]) << i);
        i -= 1;
    }
    v
}

// ---------------------------------------------------------------------------
// Slice buffer (snow_dwt.c / snow_dwt.h)
// ---------------------------------------------------------------------------

struct SliceBuffer {
    line: Vec<i32>,
    data_stack: Vec<i32>,
    data_stack_top: i32,
    line_count: i32,
    line_width: i32,
    data_count: i32,
    buffers: Vec<i16>,
}

impl SliceBuffer {
    fn new() -> Self {
        Self {
            line: Vec::new(),
            data_stack: Vec::new(),
            data_stack_top: -1,
            line_count: 0,
            line_width: 0,
            data_count: 0,
            buffers: Vec::new(),
        }
    }

    fn destroy(&mut self) {
        self.line.clear();
        self.data_stack.clear();
        self.buffers.clear();
        self.data_stack_top = -1;
        self.data_count = 0;
    }

    fn init(
        &mut self,
        line_count: i32,
        max_allocated_lines: i32,
        line_width: i32,
    ) -> Result<(), i32> {
        if line_count < 0 || max_allocated_lines < 0 || line_width < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.line_count = line_count;
        self.line_width = line_width;
        self.data_count = max_allocated_lines;
        self.line = vec![-1i32; line_count as usize];
        self.data_stack = vec![0i32; max_allocated_lines as usize];
        for i in 0..max_allocated_lines as usize {
            self.data_stack[i] = i as i32;
        }
        self.data_stack_top = max_allocated_lines - 1;
        self.buffers = vec![0i16; (max_allocated_lines as usize) * (line_width as usize)];
        Ok(())
    }

    fn load_line(&mut self, line: i32) -> i32 {
        if line < 0 || line >= self.line_count {
            return -1;
        }
        let li = line as usize;
        if self.line[li] != -1 {
            return self.line[li];
        }
        if self.data_stack_top < 0 {
            return -1;
        }
        let slot = self.data_stack[self.data_stack_top as usize];
        self.data_stack_top -= 1;
        self.line[li] = slot;
        slot
    }

    fn release_line(&mut self, line: i32) {
        if line < 0 || line >= self.line_count {
            return;
        }
        let li = line as usize;
        if self.line[li] == -1 {
            return;
        }
        let slot = self.line[li];
        self.data_stack_top += 1;
        if (self.data_stack_top as usize) < self.data_stack.len() {
            self.data_stack[self.data_stack_top as usize] = slot;
        }
        self.line[li] = -1;
    }

    fn flush(&mut self) {
        for i in 0..self.line_count {
            if self.line[i as usize] != -1 {
                self.release_line(i);
            }
        }
    }

    #[inline]
    fn get(&self, slot: i32, x: i32) -> i32 {
        if slot < 0 || x < 0 || self.line_width <= 0 {
            return 0;
        }
        let idx = (slot as usize) * (self.line_width as usize) + x as usize;
        self.buffers.get(idx).copied().unwrap_or(0) as i32
    }

    #[inline]
    fn set(&mut self, slot: i32, x: i32, v: i32) {
        if slot < 0 || x < 0 || self.line_width <= 0 {
            return;
        }
        let idx = (slot as usize) * (self.line_width as usize) + x as usize;
        if let Some(p) = self.buffers.get_mut(idx) {
            *p = v as i16;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DwtCompose {
    b0: i32,
    b1: i32,
    b2: i32,
    b3: i32,
    y: i32,
}

// ---------------------------------------------------------------------------
// Snow data structures
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct XAndCoeff {
    x: i16,
    coeff: u16,
}

#[derive(Clone)]
struct SubBand {
    level: i32,
    stride: i32,
    width: i32,
    height: i32,
    qlog: i32,
    buf_off: i32,
    buf_x_offset: i32,
    buf_y_offset: i32,
    stride_line: i32,
    x_coeff: Vec<XAndCoeff>,
    state: Vec<u8>,
}

impl Default for SubBand {
    fn default() -> Self {
        Self {
            level: 0,
            stride: 0,
            width: 0,
            height: 0,
            qlog: 0,
            buf_off: 0,
            buf_x_offset: 0,
            buf_y_offset: 0,
            stride_line: 0,
            x_coeff: Vec::new(),
            state: vec![0u8; 34 * 32],
        }
    }
}

struct SnowPlane {
    width: i32,
    height: i32,
    band: Vec<SubBand>,
    htaps: i32,
    hcoeff: [i8; 4],
    diag_mc: i32,
    fast_mc: i32,
}

impl Default for SnowPlane {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            band: (0..MAX_DECOMPOSITIONS * 4).map(|_| SubBand::default()).collect(),
            htaps: 0,
            hcoeff: [0; 4],
            diag_mc: 0,
            fast_mc: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct BlockNode {
    mx: i16,
    my: i16,
    ref_: u8,
    color: [u8; 3],
    type_: u8,
    level: u8,
}

fn null_block() -> BlockNode {
    BlockNode {
        mx: 0,
        my: 0,
        ref_: 0,
        color: [128, 128, 128],
        type_: 0,
        level: 0,
    }
}

fn same_block(a: &BlockNode, b: &BlockNode) -> bool {
    if (a.type_ & BLOCK_INTRA) != 0 && (b.type_ & BLOCK_INTRA) != 0 {
        let d = (a.color[0] as i32 - b.color[0] as i32)
            | (a.color[1] as i32 - b.color[1] as i32)
            | (a.color[2] as i32 - b.color[2] as i32);
        d == 0
    } else {
        let d = (a.mx as i32 - b.mx as i32)
            | (a.my as i32 - b.my as i32)
            | (a.ref_ as i32 - b.ref_ as i32)
            | ((a.type_ ^ b.type_) & BLOCK_INTRA) as i32;
        d == 0
    }
}

struct SnowFrame {
    data: [Vec<u8>; 3],
    linesize: [i32; 3],
    format: i32,
    key: bool,
    pict_type: i32,
}

impl Default for SnowFrame {
    fn default() -> Self {
        Self {
            data: [Vec::new(), Vec::new(), Vec::new()],
            linesize: [0; 3],
            format: 0,
            key: false,
            pict_type: 0,
        }
    }
}

impl SnowFrame {
    fn has_data(&self) -> bool {
        !self.data[0].is_empty()
    }
}

// ---------------------------------------------------------------------------
// DWT (snow_dwt.c)
// ---------------------------------------------------------------------------

fn horizontal_compose53i(sb: &mut SliceBuffer, slot: i32, temp: &mut [i16], width: i32) {
    let width2 = width >> 1;
    let w2 = (width + 1) >> 1;
    for x in 0..width2 {
        temp[(2 * x) as usize] = sb.get(slot, x) as i16;
        temp[(2 * x + 1) as usize] = sb.get(slot, x + w2) as i16;
    }
    if width & 1 != 0 {
        let x = width2;
        temp[(2 * x) as usize] = sb.get(slot, x) as i16;
    }
    let t0 = temp[0] as i32;
    let t1 = temp[1] as i32;
    sb.set(slot, 0, t0 - ((t1 + 1) >> 1));
    let mut x = 2;
    while x < width - 1 {
        let tx = temp[x as usize] as i32;
        let txm1 = temp[(x - 1) as usize] as i32;
        let txp1 = temp[(x + 1) as usize] as i32;
        let v = tx - ((txm1 + txp1 + 2) >> 2);
        sb.set(slot, x, v);
        let bx2 = sb.get(slot, x - 2);
        let bx = sb.get(slot, x);
        let v2 = txm1 + ((bx2 + bx + 1) >> 1);
        sb.set(slot, x - 1, v2);
        x += 2;
    }
    if width & 1 != 0 {
        let tx = temp[x as usize] as i32;
        let txm1 = temp[(x - 1) as usize] as i32;
        let v = tx - ((txm1 + 1) >> 1);
        sb.set(slot, x, v);
        let bx2 = sb.get(slot, x - 2);
        let bx = sb.get(slot, x);
        let v2 = txm1 + ((bx2 + bx + 1) >> 1);
        sb.set(slot, x - 1, v2);
    } else {
        let txm1 = temp[(x - 1) as usize] as i32;
        let bx2 = sb.get(slot, x - 2);
        sb.set(slot, x - 1, txm1 + bx2);
    }
}

fn snow_horizontal_compose97i(sb: &mut SliceBuffer, slot: i32, temp: &mut [i16], width: i32) {
    let w2 = (width + 1) >> 1;
    let b0 = sb.get(slot, 0);
    let bw2 = sb.get(slot, w2);
    temp[0] = (b0 - ((3 * bw2 + 2) >> 2)) as i16;
    let mut x = 1;
    while x < (width >> 1) {
        let bx = sb.get(slot, x);
        let a = sb.get(slot, x + w2 - 1);
        let b = sb.get(slot, x + w2);
        temp[(2 * x) as usize] = (bx - ((3 * (a + b) + 4) >> 3)) as i16;
        temp[(2 * x - 1) as usize] = (a - temp[(2 * x - 2) as usize] as i32
            - temp[(2 * x) as usize] as i32) as i16;
        x += 1;
    }
    if width & 1 != 0 {
        let bx = sb.get(slot, x);
        let a = sb.get(slot, x + w2 - 1);
        temp[(2 * x) as usize] = (bx - ((3 * a + 2) >> 2)) as i16;
        temp[(2 * x - 1) as usize] = (a - temp[(2 * x - 2) as usize] as i32
            - temp[(2 * x) as usize] as i32) as i16;
    } else {
        let a = sb.get(slot, x + w2 - 1);
        temp[(2 * x - 1) as usize] =
            (a - 2 * temp[(2 * x - 2) as usize] as i32) as i16;
    }
    let t0 = temp[0] as i32;
    let t1 = temp[1] as i32;
    sb.set(slot, 0, t0 + ((2 * t0 + t1 + 4) >> 3));
    let mut x = 2;
    while x < width - 1 {
        let tx = temp[x as usize] as i32;
        let txm1 = temp[(x - 1) as usize] as i32;
        let txp1 = temp[(x + 1) as usize] as i32;
        let v = tx + ((4 * tx + txm1 + txp1 + 8) >> 4);
        sb.set(slot, x, v);
        let bx2 = sb.get(slot, x - 2);
        let bx = sb.get(slot, x);
        let v2 = txm1 + ((3 * (bx2 + bx)) >> 1);
        sb.set(slot, x - 1, v2);
        x += 2;
    }
    if width & 1 != 0 {
        let tx = temp[x as usize] as i32;
        let txm1 = temp[(x - 1) as usize] as i32;
        let v = tx + ((2 * tx + txm1 + 4) >> 3);
        sb.set(slot, x, v);
        let bx2 = sb.get(slot, x - 2);
        let bx = sb.get(slot, x);
        let v2 = txm1 + ((3 * (bx2 + bx)) >> 1);
        sb.set(slot, x - 1, v2);
    } else {
        let txm1 = temp[(x - 1) as usize] as i32;
        let bx2 = sb.get(slot, x - 2);
        sb.set(slot, x - 1, txm1 + 3 * bx2);
    }
}

fn vertical_compose97i_h0(sb: &mut SliceBuffer, b0: i32, b1: i32, b2: i32, width: i32) {
    for i in 0..width {
        let v = sb.get(b1, i)
            + ((W_AM * (sb.get(b0, i) + sb.get(b2, i)) + W_AO) >> W_AS);
        sb.set(b1, i, v);
    }
}

fn vertical_compose97i_h1(sb: &mut SliceBuffer, b0: i32, b1: i32, b2: i32, width: i32) {
    for i in 0..width {
        let v = sb.get(b1, i)
            - ((W_CM * (sb.get(b0, i) + sb.get(b2, i)) + W_CO) >> W_CS);
        sb.set(b1, i, v);
    }
}

fn vertical_compose97i_l0(sb: &mut SliceBuffer, b0: i32, b1: i32, b2: i32, width: i32) {
    for i in 0..width {
        let v = sb.get(b1, i)
            + ((W_BM * (sb.get(b0, i) + sb.get(b2, i)) + 4 * sb.get(b1, i) + W_BO) >> W_BS);
        sb.set(b1, i, v);
    }
}

fn vertical_compose97i_l1(sb: &mut SliceBuffer, b0: i32, b1: i32, b2: i32, width: i32) {
    for i in 0..width {
        let v = sb.get(b1, i)
            - ((W_DM * (sb.get(b0, i) + sb.get(b2, i)) + W_DO) >> W_DS);
        sb.set(b1, i, v);
    }
}

fn snow_vertical_compose97i(
    sb: &mut SliceBuffer,
    b0: i32,
    b1: i32,
    b2: i32,
    b3: i32,
    b4: i32,
    b5: i32,
    width: i32,
) {
    for i in 0..width {
        let v4 = sb.get(b4, i)
            - ((W_DM * (sb.get(b3, i) + sb.get(b5, i)) + W_DO) >> W_DS);
        sb.set(b4, i, v4);
        let v3 = sb.get(b3, i)
            - ((W_CM * (sb.get(b2, i) + sb.get(b4, i)) + W_CO) >> W_CS);
        sb.set(b3, i, v3);
        let v2 = sb.get(b2, i)
            + ((W_BM * (sb.get(b1, i) + sb.get(b3, i)) + 4 * sb.get(b2, i) + W_BO) >> W_BS);
        sb.set(b2, i, v2);
        let v1 = sb.get(b1, i)
            + ((W_AM * (sb.get(b0, i) + sb.get(b2, i)) + W_AO) >> W_AS);
        sb.set(b1, i, v1);
    }
}

fn vertical_compose53i_h0(sb: &mut SliceBuffer, b0: i32, b1: i32, b2: i32, width: i32) {
    for i in 0..width {
        let v = sb.get(b1, i) + ((sb.get(b0, i) + sb.get(b2, i)) >> 1);
        sb.set(b1, i, v);
    }
}

fn vertical_compose53i_l0(sb: &mut SliceBuffer, b0: i32, b1: i32, b2: i32, width: i32) {
    for i in 0..width {
        let v = sb.get(b1, i) - ((sb.get(b0, i) + sb.get(b2, i) + 2) >> 2);
        sb.set(b1, i, v);
    }
}

fn spatial_compose53i_buffered_init(
    cs: &mut DwtCompose,
    sb: &mut SliceBuffer,
    height: i32,
    stride_line: i32,
) {
    cs.b0 = sb.load_line(avpriv_mirror(-1 - 1, height - 1) * stride_line);
    cs.b1 = sb.load_line(avpriv_mirror(-1, height - 1) * stride_line);
    cs.y = -1;
}

fn spatial_compose53i_dy_buffered(
    cs: &mut DwtCompose,
    sb: &mut SliceBuffer,
    temp: &mut [i16],
    width: i32,
    height: i32,
    stride_line: i32,
) {
    let y = cs.y;
    let b0 = cs.b0;
    let b1 = cs.b1;
    let b2 = sb.load_line(avpriv_mirror(y + 1, height - 1) * stride_line);
    let b3 = sb.load_line(avpriv_mirror(y + 2, height - 1) * stride_line);

    if ((y + 1) as u32) < height as u32 && (y as u32) < height as u32 {
        for x in 0..width {
            let v2 = sb.get(b2, x) - ((sb.get(b1, x) + sb.get(b3, x) + 2) >> 2);
            sb.set(b2, x, v2);
            let v1 = sb.get(b1, x) + ((sb.get(b0, x) + sb.get(b2, x)) >> 1);
            sb.set(b1, x, v1);
        }
    } else {
        if ((y + 1) as u32) < height as u32 {
            vertical_compose53i_l0(sb, b1, b2, b3, width);
        }
        if (y as u32) < height as u32 {
            vertical_compose53i_h0(sb, b0, b1, b2, width);
        }
    }

    if ((y - 1) as u32) < height as u32 {
        horizontal_compose53i(sb, b0, temp, width);
    }
    if (y as u32) < height as u32 {
        horizontal_compose53i(sb, b1, temp, width);
    }

    cs.b0 = b2;
    cs.b1 = b3;
    cs.y += 2;
}

fn spatial_compose97i_buffered_init(
    cs: &mut DwtCompose,
    sb: &mut SliceBuffer,
    height: i32,
    stride_line: i32,
) {
    cs.b0 = sb.load_line(avpriv_mirror(-3 - 1, height - 1) * stride_line);
    cs.b1 = sb.load_line(avpriv_mirror(-3, height - 1) * stride_line);
    cs.b2 = sb.load_line(avpriv_mirror(-3 + 1, height - 1) * stride_line);
    cs.b3 = sb.load_line(avpriv_mirror(-3 + 2, height - 1) * stride_line);
    cs.y = -3;
}

fn spatial_compose97i_dy_buffered(
    sb: &mut SliceBuffer,
    temp: &mut [i16],
    cs: &mut DwtCompose,
    width: i32,
    height: i32,
    stride_line: i32,
) {
    let y = cs.y;
    let b0 = cs.b0;
    let b1 = cs.b1;
    let b2 = cs.b2;
    let b3 = cs.b3;
    let b4 = sb.load_line(avpriv_mirror(y + 3, height - 1) * stride_line);
    let b5 = sb.load_line(avpriv_mirror(y + 4, height - 1) * stride_line);

    if y > 0 && y + 4 < height {
        snow_vertical_compose97i(sb, b0, b1, b2, b3, b4, b5, width);
    } else {
        if ((y + 3) as u32) < height as u32 {
            vertical_compose97i_l1(sb, b3, b4, b5, width);
        }
        if ((y + 2) as u32) < height as u32 {
            vertical_compose97i_h1(sb, b2, b3, b4, width);
        }
        if ((y + 1) as u32) < height as u32 {
            vertical_compose97i_l0(sb, b1, b2, b3, width);
        }
        if (y as u32) < height as u32 {
            vertical_compose97i_h0(sb, b0, b1, b2, width);
        }
    }

    if ((y - 1) as u32) < height as u32 {
        snow_horizontal_compose97i(sb, b0, temp, width);
    }
    if (y as u32) < height as u32 {
        snow_horizontal_compose97i(sb, b1, temp, width);
    }

    cs.b0 = b2;
    cs.b1 = b3;
    cs.b2 = b4;
    cs.b3 = b5;
    cs.y += 2;
}

fn spatial_idwt_buffered_init(
    cs: &mut [DwtCompose],
    sb: &mut SliceBuffer,
    width: i32,
    height: i32,
    stride_line: i32,
    type_: i32,
    decomposition_count: i32,
) {
    let _ = width;
    let mut level = decomposition_count - 1;
    while level >= 0 {
        match type_ {
            DWT_97 => spatial_compose97i_buffered_init(
                &mut cs[level as usize],
                sb,
                height >> level,
                stride_line << level,
            ),
            DWT_53 => spatial_compose53i_buffered_init(
                &mut cs[level as usize],
                sb,
                height >> level,
                stride_line << level,
            ),
            _ => {}
        }
        level -= 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn spatial_idwt_buffered_slice(
    cs: &mut [DwtCompose],
    sb: &mut SliceBuffer,
    temp: &mut [i16],
    width: i32,
    height: i32,
    stride_line: i32,
    type_: i32,
    decomposition_count: i32,
    y: i32,
) {
    let support = if type_ == 1 { 3 } else { 5 };
    if type_ == 2 {
        return;
    }
    let mut level = decomposition_count - 1;
    while level >= 0 {
        while cs[level as usize].y <= (y >> level) + support
            && cs[level as usize].y <= (height >> level)
        {
            match type_ {
                DWT_97 => spatial_compose97i_dy_buffered(
                    sb,
                    temp,
                    &mut cs[level as usize],
                    width >> level,
                    height >> level,
                    stride_line << level,
                ),
                DWT_53 => spatial_compose53i_dy_buffered(
                    &mut cs[level as usize],
                    sb,
                    temp,
                    width >> level,
                    height >> level,
                    stride_line << level,
                ),
                _ => break,
            }
        }
        level -= 1;
    }
}

// ---------------------------------------------------------------------------
// H.264 quarter-pel (8-bit scalar) + video edge emulation
// ---------------------------------------------------------------------------

fn h264_lowpass(dst: &mut [u8], src: &[u8], src_off: i64, stride: i32, size: i32, horizontal: bool) {
    let s = stride as i64;
    let n = size as i64;
    if horizontal {
        for y in 0..n {
            for x in 0..n {
                let p = src_off + y * s + x;
                let val = (get_u8(src, p) as i32 + get_u8(src, p + 1) as i32) * 20
                    - (get_u8(src, p - 1) as i32 + get_u8(src, p + 2) as i32) * 5
                    + (get_u8(src, p - 2) as i32 + get_u8(src, p + 3) as i32);
                let out = clip_uint8((val + 16) >> 5);
                if let Some(slot) = dst.get_mut((y * n + x) as usize) {
                    *slot = out;
                }
            }
        }
    } else {
        for x in 0..n {
            for y in 0..n {
                let p = src_off + y * s + x;
                let val = (get_u8(src, p) as i32 + get_u8(src, p + s) as i32) * 20
                    - (get_u8(src, p - s) as i32 + get_u8(src, p + 2 * s) as i32) * 5
                    + (get_u8(src, p - 2 * s) as i32 + get_u8(src, p + 3 * s) as i32);
                let out = clip_uint8((val + 16) >> 5);
                if let Some(slot) = dst.get_mut((y * n + x) as usize) {
                    *slot = out;
                }
            }
        }
    }
}

fn h264_hv_lowpass(dst: &mut [u8], src: &[u8], src_off: i64, stride: i32, size: i32) {
    let s = stride as i64;
    let n = size as i64;
    let mut tmp = vec![0i32; ((size + 5) * size) as usize];
    for row in 0..(n + 5) {
        for x in 0..n {
            let p = src_off + (row - 2) * s + x;
            let val = (get_u8(src, p) as i32 + get_u8(src, p + 1) as i32) * 20
                - (get_u8(src, p - 1) as i32 + get_u8(src, p + 2) as i32) * 5
                + (get_u8(src, p - 2) as i32 + get_u8(src, p + 3) as i32);
            tmp[(row * n + x) as usize] = val;
        }
    }
    for y in 0..n {
        for x in 0..n {
            let v0 = tmp[((y) * n + x) as usize];
            let v1 = tmp[((y + 1) * n + x) as usize];
            let v2 = tmp[((y + 2) * n + x) as usize];
            let v3 = tmp[((y + 3) * n + x) as usize];
            let v4 = tmp[((y + 4) * n + x) as usize];
            let v5 = tmp[((y + 5) * n + x) as usize];
            let val = (v2 + v3) * 20 - (v1 + v4) * 5 + (v0 + v5);
            let out = clip_uint8((val + 512) >> 10);
            if let Some(slot) = dst.get_mut((y * n + x) as usize) {
                *slot = out;
            }
        }
    }
}

fn qpel_avg(a: &[u8], b: &[u8], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    for i in 0..n {
        let av = a.get(i).copied().unwrap_or(0) as u32;
        let bv = b.get(i).copied().unwrap_or(0) as u32;
        out[i] = ((av + bv + 1) >> 1) as u8;
    }
    out
}

fn h264_qpel_put(
    dst: &mut [u8],
    dst_off: i64,
    src: &[u8],
    src_off: i64,
    stride: i32,
    size: i32,
    idx: usize,
) {
    let n = size as usize;
    let nsq = n * n;
    let dx = idx & 3;
    let dy = idx >> 2;
    let copy_src = |off: i64| -> Vec<u8> {
        let mut v = vec![0u8; nsq];
        for y in 0..n {
            for x in 0..n {
                v[y * n + x] = get_u8(src, off + (y as i64) * (stride as i64) + x as i64);
            }
        }
        v
    };
    let out: Vec<u8> = match (dx, dy) {
        (0, 0) => copy_src(src_off),
        (1, 0) => {
            let mut h = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off, stride, size, true);
            qpel_avg(&copy_src(src_off), &h, nsq)
        }
        (2, 0) => {
            let mut h = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off, stride, size, true);
            h
        }
        (3, 0) => {
            let mut h = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off, stride, size, true);
            qpel_avg(&copy_src(src_off + 1), &h, nsq)
        }
        (0, 1) => {
            let mut v = vec![0u8; nsq];
            h264_lowpass(&mut v, src, src_off, stride, size, false);
            qpel_avg(&copy_src(src_off), &v, nsq)
        }
        (1, 1) => {
            let mut h = vec![0u8; nsq];
            let mut v = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off, stride, size, true);
            h264_lowpass(&mut v, src, src_off, stride, size, false);
            qpel_avg(&h, &v, nsq)
        }
        (2, 1) => {
            let mut h = vec![0u8; nsq];
            let mut hv = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off, stride, size, true);
            h264_hv_lowpass(&mut hv, src, src_off, stride, size);
            qpel_avg(&h, &hv, nsq)
        }
        (3, 1) => {
            let mut h = vec![0u8; nsq];
            let mut v = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off + stride as i64, stride, size, true);
            h264_lowpass(&mut v, src, src_off + 1, stride, size, false);
            qpel_avg(&h, &v, nsq)
        }
        (0, 2) => {
            let mut v = vec![0u8; nsq];
            h264_lowpass(&mut v, src, src_off, stride, size, false);
            v
        }
        (1, 2) => {
            let mut v = vec![0u8; nsq];
            let mut hv = vec![0u8; nsq];
            h264_lowpass(&mut v, src, src_off, stride, size, false);
            h264_hv_lowpass(&mut hv, src, src_off, stride, size);
            qpel_avg(&v, &hv, nsq)
        }
        (2, 2) => {
            let mut hv = vec![0u8; nsq];
            h264_hv_lowpass(&mut hv, src, src_off, stride, size);
            hv
        }
        (3, 2) => {
            let mut v = vec![0u8; nsq];
            let mut hv = vec![0u8; nsq];
            h264_lowpass(&mut v, src, src_off + 1, stride, size, false);
            h264_hv_lowpass(&mut hv, src, src_off, stride, size);
            qpel_avg(&v, &hv, nsq)
        }
        (0, 3) => {
            let mut v = vec![0u8; nsq];
            h264_lowpass(&mut v, src, src_off, stride, size, false);
            qpel_avg(&copy_src(src_off + stride as i64), &v, nsq)
        }
        (1, 3) => {
            let mut h = vec![0u8; nsq];
            let mut v = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off + stride as i64, stride, size, true);
            h264_lowpass(&mut v, src, src_off, stride, size, false);
            qpel_avg(&h, &v, nsq)
        }
        (2, 3) => {
            let mut h = vec![0u8; nsq];
            let mut hv = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off + stride as i64, stride, size, true);
            h264_hv_lowpass(&mut hv, src, src_off, stride, size);
            qpel_avg(&h, &hv, nsq)
        }
        _ => {
            let mut h = vec![0u8; nsq];
            let mut v = vec![0u8; nsq];
            h264_lowpass(&mut h, src, src_off + stride as i64, stride, size, true);
            h264_lowpass(&mut v, src, src_off + 1, stride, size, false);
            qpel_avg(&h, &v, nsq)
        }
    };
    for y in 0..n {
        for x in 0..n {
            if let Some(p) = dst.get_mut((dst_off + (y as i64) * (stride as i64) + x as i64) as usize)
            {
                *p = out[y * n + x];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mc_block(
    p: Option<&SnowPlane>,
    dst: &mut [u8],
    dst_off: i64,
    src: &[u8],
    src_off: i64,
    stride: i32,
    b_w: i32,
    b_h: i32,
    dx: i32,
    dy: i32,
) {
    const WEIGHT: [u8; 64] = [
        8, 7, 6, 5, 4, 3, 2, 1, 7, 7, 0, 0, 0, 0, 0, 1, 6, 0, 6, 0, 0, 0, 2, 0, 5, 0, 0, 5, 0,
        3, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 3, 0, 0, 5, 0, 3, 0, 0, 2, 0, 6, 0, 0, 0, 2, 0, 1, 7,
        0, 0, 0, 0, 0, 1,
    ];
    const BRANE: [u8; 256] = [
        0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x11, 0x12, 0x12, 0x12, 0x12, 0x12, 0x12, 0x12,
        0x04, 0x05, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x41, 0x15, 0x16, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x52,
        0x04, 0xcc, 0x05, 0xcc, 0xcc, 0xcc, 0x41, 0xcc, 0x15, 0xcc, 0x16, 0xcc, 0xcc, 0xcc, 0x52, 0xcc,
        0x04, 0xcc, 0xcc, 0x05, 0xcc, 0x41, 0xcc, 0xcc, 0x15, 0xcc, 0xcc, 0x16, 0xcc, 0x52, 0xcc, 0xcc,
        0x04, 0xcc, 0xcc, 0xcc, 0x41, 0xcc, 0xcc, 0xcc, 0x15, 0xcc, 0xcc, 0xcc, 0x16, 0xcc, 0xcc, 0xcc,
        0x04, 0xcc, 0xcc, 0x41, 0xcc, 0x05, 0xcc, 0xcc, 0x15, 0xcc, 0xcc, 0x52, 0xcc, 0x16, 0xcc, 0xcc,
        0x04, 0xcc, 0x41, 0xcc, 0xcc, 0xcc, 0x05, 0xcc, 0x15, 0xcc, 0x52, 0xcc, 0xcc, 0xcc, 0x16, 0xcc,
        0x04, 0x41, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x05, 0x15, 0x52, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x16,
        0x44, 0x45, 0x45, 0x45, 0x45, 0x45, 0x45, 0x45, 0x55, 0x56, 0x56, 0x56, 0x56, 0x56, 0x56, 0x56,
        0x48, 0x49, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x85, 0x59, 0x5a, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x96,
        0x48, 0xcc, 0x49, 0xcc, 0xcc, 0xcc, 0x85, 0xcc, 0x59, 0xcc, 0x5a, 0xcc, 0xcc, 0xcc, 0x96, 0xcc,
        0x48, 0xcc, 0xcc, 0x49, 0xcc, 0x85, 0xcc, 0xcc, 0x59, 0xcc, 0xcc, 0x5a, 0xcc, 0x96, 0xcc, 0xcc,
        0x48, 0xcc, 0xcc, 0xcc, 0x49, 0xcc, 0xcc, 0xcc, 0x59, 0xcc, 0xcc, 0xcc, 0x96, 0xcc, 0xcc, 0xcc,
        0x48, 0xcc, 0xcc, 0x85, 0xcc, 0x49, 0xcc, 0xcc, 0x59, 0xcc, 0xcc, 0x96, 0xcc, 0x5a, 0xcc, 0xcc,
        0x48, 0xcc, 0x85, 0xcc, 0xcc, 0xcc, 0x49, 0xcc, 0x59, 0xcc, 0x96, 0xcc, 0xcc, 0xcc, 0x5a, 0xcc,
        0x48, 0x85, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x49, 0x59, 0x96, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x5a,
    ];
    const NEEDS: [u8; 16] = [0, 1, 0, 0, 2, 4, 2, 0, 0, 1, 0, 0, 15, 0, 0, 0];

    let mut sp = src_off;
    let mut tmp_it = [0i16; 64 * (32 + HTAPS_MAX as usize)];
    let mut tmp2t = [[0u8; 64 * (32 + HTAPS_MAX as usize)]; 3];
    let mut tmp_i = 0usize;
    let mut tmp2 = 0usize;
    let r = (BRANE[(dx + 16 * dy) as usize] & 15) as i32;
    let l = (BRANE[(dx + 16 * dy) as usize] >> 4) as i32;
    let dsp_is_fast = match p {
        Some(pl) => pl.fast_mc != 0,
        None => true,
    };
    let mut b = (NEEDS[l as usize] | NEEDS[r as usize]) as i32;
    if let Some(pl) = p {
        if pl.diag_mc == 0 {
            b = 15;
        }
    }

    if b & 5 != 0 {
        let mut y = 0;
        while y < b_h + HTAPS_MAX - 1 {
            for x in 0..b_w {
                let a_1 = get_u8(src, sp + (x + 0) as i64) as i32;
                let a0 = get_u8(src, sp + (x + 1) as i64) as i32;
                let a1 = get_u8(src, sp + (x + 2) as i64) as i32;
                let a2 = get_u8(src, sp + (x + 3) as i64) as i32;
                let a3 = get_u8(src, sp + (x + 4) as i64) as i32;
                let a4 = get_u8(src, sp + (x + 5) as i64) as i32;
                let a5 = get_u8(src, sp + (x + 6) as i64) as i32;
                let a6 = get_u8(src, sp + (x + 7) as i64) as i32;
                let am_raw;
                let am;
                if p.is_none() || dsp_is_fast {
                    am_raw = 20 * (a2 + a3) - 5 * (a1 + a4) + (a0 + a5);
                    am = (am_raw + 16) >> 5;
                } else {
                    let pl = p.unwrap();
                    am_raw = pl.hcoeff[0] as i32 * (a2 + a3)
                        + pl.hcoeff[1] as i32 * (a1 + a4)
                        + pl.hcoeff[2] as i32 * (a0 + a5)
                        + pl.hcoeff[3] as i32 * (a_1 + a6);
                    am = (am_raw + 32) >> 6;
                }
                tmp_it[tmp_i + x as usize] = am_raw as i16;
                tmp2t[0][tmp2 + x as usize] = clip_uint8(am);
            }
            tmp_i += 64;
            tmp2 += 64;
            sp += stride as i64;
            y += 1;
        }
        sp -= stride as i64 * y as i64;
    }
    sp += (HTAPS_MAX / 2 - 1) as i64;
    tmp2 = 0;
    if b & 2 != 0 {
        let mut y = 0;
        while y < b_h {
            for x in 0..b_w + 1 {
                let a_1 = get_u8(src, sp + (x as i64) + 0 * stride as i64) as i32;
                let a0 = get_u8(src, sp + (x as i64) + 1 * stride as i64) as i32;
                let a1 = get_u8(src, sp + (x as i64) + 2 * stride as i64) as i32;
                let a2 = get_u8(src, sp + (x as i64) + 3 * stride as i64) as i32;
                let a3 = get_u8(src, sp + (x as i64) + 4 * stride as i64) as i32;
                let a4 = get_u8(src, sp + (x as i64) + 5 * stride as i64) as i32;
                let a5 = get_u8(src, sp + (x as i64) + 6 * stride as i64) as i32;
                let a6 = get_u8(src, sp + (x as i64) + 7 * stride as i64) as i32;
                let am = if p.is_none() || dsp_is_fast {
                    (20 * (a2 + a3) - 5 * (a1 + a4) + (a0 + a5) + 16) >> 5
                } else {
                    let pl = p.unwrap();
                    (pl.hcoeff[0] as i32 * (a2 + a3)
                        + pl.hcoeff[1] as i32 * (a1 + a4)
                        + pl.hcoeff[2] as i32 * (a0 + a5)
                        + pl.hcoeff[3] as i32 * (a_1 + a6)
                        + 32)
                        >> 6
                };
                tmp2t[1][tmp2 + x as usize] = clip_uint8(am);
            }
            sp += stride as i64;
            tmp2 += 64;
            y += 1;
        }
        sp -= stride as i64 * y as i64;
    }
    sp += stride as i64 * (HTAPS_MAX / 2 - 1) as i64;
    tmp2 = 0;
    tmp_i = 0;
    if b & 4 != 0 {
        let mut y = 0;
        while y < b_h {
            for x in 0..b_w {
                let a_1 = tmp_it[tmp_i + x as usize] as i32;
                let a0 = tmp_it[tmp_i + 64 + x as usize] as i32;
                let a1 = tmp_it[tmp_i + 128 + x as usize] as i32;
                let a2 = tmp_it[tmp_i + 192 + x as usize] as i32;
                let a3 = tmp_it[tmp_i + 256 + x as usize] as i32;
                let a4 = tmp_it[tmp_i + 320 + x as usize] as i32;
                let a5 = tmp_it[tmp_i + 384 + x as usize] as i32;
                let a6 = tmp_it[tmp_i + 448 + x as usize] as i32;
                let am = if p.is_none() || dsp_is_fast {
                    (20 * (a2 + a3) - 5 * (a1 + a4) + (a0 + a5) + 512) >> 10
                } else {
                    let pl = p.unwrap();
                    (pl.hcoeff[0] as i32 * (a2 + a3)
                        + pl.hcoeff[1] as i32 * (a1 + a4)
                        + pl.hcoeff[2] as i32 * (a0 + a5)
                        + pl.hcoeff[3] as i32 * (a_1 + a6)
                        + 2048)
                        >> 12
                };
                tmp2t[2][tmp2 + x as usize] = clip_uint8(am);
            }
            tmp_i += 64;
            tmp2 += 64;
            y += 1;
        }
    }

    // hpel source descriptors: (kind, offset)
    let mut hk = [0u8; 11];
    let mut ho = [0i64; 11];
    hk[0] = 0;
    ho[0] = sp;
    hk[1] = 1;
    ho[1] = 64 * (HTAPS_MAX / 2 - 1) as i64;
    hk[2] = 0;
    ho[2] = sp + 1;
    hk[4] = 2;
    ho[4] = 0;
    hk[5] = 3;
    ho[5] = 0;
    hk[6] = 2;
    ho[6] = 1;
    hk[8] = 0;
    ho[8] = sp + stride as i64;
    hk[9] = 1;
    ho[9] = 64 * (HTAPS_MAX / 2) as i64;
    hk[10] = 0;
    ho[10] = sp + stride as i64 + 1;

    let get_hpel = |idx: usize,
                     x: i32,
                     y: i32,
                     src: &[u8],
                     tmp0: &[u8; 64 * (32 + HTAPS_MAX as usize)],
                     tmp1: &[u8; 64 * (32 + HTAPS_MAX as usize)],
                     tmp2: &[u8; 64 * (32 + HTAPS_MAX as usize)]|
     -> i32 {
        let rowstride = if hk[idx] == 0 { stride as i64 } else { 64i64 };
        let off = ho[idx] + (y as i64) * rowstride + x as i64;
        match hk[idx] {
            0 => get_u8(src, off) as i32,
            1 => tmp0.get(off as usize).copied().unwrap_or(0) as i32,
            2 => tmp1.get(off as usize).copied().unwrap_or(0) as i32,
            _ => tmp2.get(off as usize).copied().unwrap_or(0) as i32,
        }
    };

    if b == 15 {
        let dxy = (dx / 8 + dy / 8 * 4) as usize;
        let (sidx1, sidx2, sidx3, sidx4) = (dxy, dxy + 1, dxy + 4, dxy + 5);
        let ddx = dx & 7;
        let ddy = dy & 7;
        for y in 0..b_h {
            for x in 0..b_w {
                let s1 = get_hpel(sidx1, x, y, src, &tmp2t[0], &tmp2t[1], &tmp2t[2]);
                let s2 = get_hpel(sidx2, x, y, src, &tmp2t[0], &tmp2t[1], &tmp2t[2]);
                let s3 = get_hpel(sidx3, x, y, src, &tmp2t[0], &tmp2t[1], &tmp2t[2]);
                let s4 = get_hpel(sidx4, x, y, src, &tmp2t[0], &tmp2t[1], &tmp2t[2]);
                let v = ((8 - ddx) * (8 - ddy) * s1
                    + ddx * (8 - ddy) * s2
                    + (8 - ddx) * ddy * s3
                    + ddx * ddy * s4
                    + 32)
                    >> 6;
                set_u8(
                    dst,
                    dst_off + (y as i64) * (stride as i64) + x as i64,
                    v as u8,
                );
            }
        }
    } else {
        let (il, ir) = (l as usize, r as usize);
        let a = WEIGHT[((dx & 7) + 8 * (dy & 7)) as usize] as i32;
        let bb = 8 - a;
        for y in 0..b_h {
            for x in 0..b_w {
                let s1 = get_hpel(il, x, y, src, &tmp2t[0], &tmp2t[1], &tmp2t[2]);
                let s2 = get_hpel(ir, x, y, src, &tmp2t[0], &tmp2t[1], &tmp2t[2]);
                let v = (a * s1 + bb * s2 + 4) >> 3;
                set_u8(
                    dst,
                    dst_off + (y as i64) * (stride as i64) + x as i64,
                    v as u8,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    dst: &mut [u8],
    dst_off: i64,
    dst_linesize: i32,
    src: &[u8],
    src_linesize: i32,
    block_w: i32,
    block_h: i32,
    mut src_x: i32,
    mut src_y: i32,
    w: i32,
    h: i32,
) {
    if w == 0 || h == 0 || block_w <= 0 || block_h <= 0 {
        return;
    }
    if src_y >= h {
        src_y = h - 1;
    } else if src_y <= -block_h {
        src_y = 1 - block_h;
    }
    if src_x >= w {
        src_x = w - 1;
    } else if src_x <= -block_w {
        src_x = 1 - block_w;
    }
    let start_y = (-src_y).max(0);
    let start_x = (-src_x).max(0);
    let end_y = block_h.min(h - src_y);
    let end_x = block_w.min(w - src_x);
    if start_y >= end_y || start_x >= end_x {
        return;
    }
    for y in 0..block_h {
        let sy = if y < start_y {
            src_y + start_y
        } else if y < end_y {
            src_y + y
        } else {
            src_y + end_y - 1
        };
        for x in 0..block_w {
            let sx = if x < start_x {
                src_x + start_x
            } else if x < end_x {
                src_x + x
            } else {
                src_x + end_x - 1
            };
            let v = if sx >= 0 && sx < w && sy >= 0 && sy < h {
                get_u8(src, (sy as i64) * (src_linesize as i64) + sx as i64)
            } else {
                0
            };
            set_u8(
                dst,
                dst_off + (y as i64) * (dst_linesize as i64) + x as i64,
                v,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Snow decoder context
// ---------------------------------------------------------------------------

struct SnowContext {
    c: RangeCoder,
    current_picture: SnowFrame,
    last_picture: Vec<Option<SnowFrame>>,
    header_state: [u8; 32],
    block_state: Vec<u8>,
    keyframe: i32,
    always_reset: i32,
    version: i32,
    spatial_decomposition_type: i32,
    temporal_decomposition_type: i32,
    spatial_decomposition_count: i32,
    temporal_decomposition_count: i32,
    max_ref_frames: i32,
    ref_frames: i32,
    spatial_dwt_buffer: Vec<i32>,
    temp_dwt_buffer: Vec<i32>,
    spatial_idwt_buffer: Vec<i16>,
    temp_idwt_buffer: Vec<i16>,
    run_buffer: Vec<i32>,
    colorspace_type: i32,
    chroma_h_shift: i32,
    chroma_v_shift: i32,
    spatial_scalability: i32,
    qlog: i32,
    mv_scale: i32,
    qbias: i32,
    b_width: i32,
    b_height: i32,
    block_max_depth: i32,
    nb_planes: i32,
    plane: Vec<SnowPlane>,
    block: Vec<BlockNode>,
    sb: SliceBuffer,
    scratchbuf: Vec<u8>,
    width: i32,
    height: i32,
    pix_fmt: i32,
    packet_end: usize,
    cur_obmc_idx: i32,
    scale_mv_ref: [[i32; MAX_REF_FRAMES]; MAX_REF_FRAMES],
}

impl SnowContext {
    fn new() -> Self {
        let mut scale_mv_ref = [[0i32; MAX_REF_FRAMES]; MAX_REF_FRAMES];
        for i in 0..MAX_REF_FRAMES {
            for j in 0..MAX_REF_FRAMES {
                scale_mv_ref[i][j] = 256 * ((i + 1) as i32) / ((j + 1) as i32);
            }
        }
        Self {
            c: RangeCoder::new_decoder(&[]),
            current_picture: SnowFrame::default(),
            last_picture: (0..MAX_REF_FRAMES).map(|_| None).collect(),
            header_state: [0; 32],
            block_state: vec![0u8; 128 + 32 * 128],
            keyframe: 0,
            always_reset: 0,
            version: 0,
            spatial_decomposition_type: 0,
            temporal_decomposition_type: 0,
            spatial_decomposition_count: 1,
            temporal_decomposition_count: 0,
            max_ref_frames: 1,
            ref_frames: 0,
            spatial_dwt_buffer: Vec::new(),
            temp_dwt_buffer: Vec::new(),
            spatial_idwt_buffer: Vec::new(),
            temp_idwt_buffer: Vec::new(),
            run_buffer: Vec::new(),
            colorspace_type: 0,
            chroma_h_shift: 0,
            chroma_v_shift: 0,
            spatial_scalability: 0,
            qlog: 0,
            mv_scale: 0,
            qbias: 0,
            b_width: 0,
            b_height: 0,
            block_max_depth: 0,
            nb_planes: 0,
            plane: (0..MAX_PLANES).map(|_| SnowPlane::default()).collect(),
            block: Vec::new(),
            sb: SliceBuffer::new(),
            scratchbuf: Vec::new(),
            width: 0,
            height: 0,
            pix_fmt: AV_PIX_FMT_YUV420P,
            packet_end: 0,
            cur_obmc_idx: 0,
            scale_mv_ref,
        }
    }

    fn common_init(&mut self, width: i32, height: i32) {
        self.width = width;
        self.height = height;
        self.max_ref_frames = 1;
        self.spatial_decomposition_count = 1;
        let n = (width.max(0) as usize) * (height.max(0) as usize);
        self.spatial_idwt_buffer = vec![0i16; n];
        self.spatial_dwt_buffer = vec![0i32; n];
        self.temp_dwt_buffer = vec![0i32; width.max(0) as usize];
        self.temp_idwt_buffer = vec![0i16; width.max(0) as usize];
        let rn = (((width + 1) >> 1).max(0) as usize) * (((height + 1) >> 1).max(0) as usize) + 1;
        self.run_buffer = vec![0i32; rn];
    }

    fn reset_contexts(&mut self) {
        for plane_index in 0..3 {
            for level in 0..MAX_DECOMPOSITIONS {
                let start = if level != 0 { 1 } else { 0 };
                for orientation in start..4 {
                    let b = &mut self.plane[plane_index].band[level * 4 + orientation];
                    b.state.fill(MID_STATE);
                }
            }
        }
        self.header_state.fill(MID_STATE);
        self.block_state.fill(MID_STATE);
    }

    fn alloc_blocks(&mut self) {
        let w = (self.width + 15) >> LOG2_MB_SIZE;
        let h = (self.height + 15) >> LOG2_MB_SIZE;
        self.b_width = w;
        self.b_height = h;
        let count = ((w * h) as usize) << (self.block_max_depth * 2) as usize;
        self.block = vec![BlockNode::default(); count.max(0)];
    }

    fn frames_prepare(&mut self) -> Result<(), i32> {
        let max_ref = self.max_ref_frames.clamp(1, MAX_REF_FRAMES as i32) as usize;
        for i in (1..max_ref).rev() {
            self.last_picture[i] = self.last_picture[i - 1].take();
        }
        self.last_picture[0] = Some(std::mem::replace(
            &mut self.current_picture,
            SnowFrame::default(),
        ));
        if self.keyframe != 0 {
            self.ref_frames = 0;
            self.current_picture.key = true;
            Ok(())
        } else {
            let mut i = 0;
            while i < self.max_ref_frames
                && self.last_picture[i as usize]
                    .as_ref()
                    .map_or(false, |f| f.has_data())
            {
                if i != 0 && self.last_picture[(i - 1) as usize].as_ref().map_or(false, |f| f.key) {
                    break;
                }
                i += 1;
            }
            self.ref_frames = i;
            if self.ref_frames == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.current_picture.key = false;
            Ok(())
        }
    }

    fn common_init_after_header(&mut self) -> Result<(), i32> {
        let linesize0 = self.current_picture.linesize[0];
        let need = linesize0.max(2 * self.width + 256).max(1) as usize * 7 * MB_SIZE as usize;
        if self.scratchbuf.is_empty() {
            self.scratchbuf = vec![0u8; need];
        } else if self.scratchbuf.len() < need {
            self.scratchbuf.resize(need, 0);
        }
        for plane_index in 0..self.nb_planes as usize {
            let mut w = self.width;
            let mut h = self.height;
            if plane_index != 0 {
                w = (w + (1 << self.chroma_h_shift) - 1) >> self.chroma_h_shift;
                h = (h + (1 << self.chroma_v_shift) - 1) >> self.chroma_v_shift;
            }
            self.plane[plane_index].width = w;
            self.plane[plane_index].height = h;
            let mut level = self.spatial_decomposition_count - 1;
            while level >= 0 {
                let start = if level != 0 { 1 } else { 0 };
                for orientation in start..4 {
                    let idx = (level * 4 + orientation) as usize;
                    let plane_width = self.plane[plane_index].width;
                    let dec_shift = self.spatial_decomposition_count - level;
                    let b = &mut self.plane[plane_index].band[idx];
                    b.level = level;
                    b.stride = plane_width << dec_shift;
                    b.width = (w + if orientation & 1 == 0 { 1 } else { 0 }) >> 1;
                    b.height = (h + if (orientation & 2) == 0 { 1 } else { 0 }) >> 1;
                    b.stride_line = 1 << dec_shift;
                    b.buf_x_offset = 0;
                    b.buf_y_offset = 0;
                    b.buf_off = 0;
                    if orientation & 1 != 0 {
                        b.buf_off += (w + 1) >> 1;
                        b.buf_x_offset = (w + 1) >> 1;
                    }
                    if orientation > 1 {
                        b.buf_off += b.stride >> 1;
                        b.buf_y_offset = b.stride_line >> 1;
                    }
                    let sz = ((b.width + 1).max(0) as usize) * (b.height.max(0) as usize) + 1;
                    b.x_coeff = vec![XAndCoeff::default(); sz];
                }
                w = (w + 1) >> 1;
                h = (h + 1) >> 1;
                level -= 1;
            }
        }
        Ok(())
    }

    fn decode_qlogs(&mut self) {
        for plane_index in 0..self.nb_planes {
            for level in 0..self.spatial_decomposition_count {
                let start = if level != 0 { 1 } else { 0 };
                for orientation in start..4 {
                    let q;
                    if plane_index == 2 {
                        q = self.plane[1].band[(level * 4 + orientation) as usize].qlog;
                    } else if orientation == 2 {
                        q = self.plane[plane_index as usize].band[(level * 4 + 1) as usize].qlog;
                    } else {
                        q = get_symbol(&mut self.c, &mut self.header_state, true);
                    }
                    self.plane[plane_index as usize].band[(level * 4 + orientation) as usize].qlog = q;
                }
            }
        }
    }

    fn decode_header(&mut self) -> Result<(), i32> {
        let mut kstate = [MID_STATE; 32];
        self.keyframe = self.c.get_rac(&mut kstate[0]);
        if self.keyframe != 0 || self.always_reset != 0 {
            self.reset_contexts();
            self.spatial_decomposition_type = 0;
            self.qlog = 0;
            self.qbias = 0;
            self.mv_scale = 0;
            self.block_max_depth = 0;
        }
        if self.keyframe != 0 {
            let tmp = get_symbol(&mut self.c, &mut self.header_state, false);
            if !(tmp as u32 == 0) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.version = tmp;
            self.always_reset = self.c.get_rac(&mut self.header_state[0]);
            self.temporal_decomposition_type =
                get_symbol(&mut self.c, &mut self.header_state, false);
            self.temporal_decomposition_count =
                get_symbol(&mut self.c, &mut self.header_state, false);
            let tmp = get_symbol(&mut self.c, &mut self.header_state, false);
            if !(tmp > 0 && tmp <= MAX_DECOMPOSITIONS_I) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.spatial_decomposition_count = tmp;
            self.colorspace_type = get_symbol(&mut self.c, &mut self.header_state, false);
            if self.colorspace_type == 1 {
                self.pix_fmt = AV_PIX_FMT_GRAY8;
                self.nb_planes = 1;
            } else if self.colorspace_type == 0 {
                self.chroma_h_shift = get_symbol(&mut self.c, &mut self.header_state, false);
                self.chroma_v_shift = get_symbol(&mut self.c, &mut self.header_state, false);
                if self.chroma_h_shift == 1 && self.chroma_v_shift == 1 {
                    self.pix_fmt = AV_PIX_FMT_YUV420P;
                } else if self.chroma_h_shift == 0 && self.chroma_v_shift == 0 {
                    self.pix_fmt = AV_PIX_FMT_YUV444P;
                } else if self.chroma_h_shift == 2 && self.chroma_v_shift == 2 {
                    self.pix_fmt = AV_PIX_FMT_YUV410P;
                } else {
                    self.chroma_h_shift = 1;
                    self.chroma_v_shift = 1;
                    self.pix_fmt = AV_PIX_FMT_YUV420P;
                    return Err(AVERROR_INVALIDDATA);
                }
                self.nb_planes = 3;
            } else {
                self.chroma_h_shift = 1;
                self.chroma_v_shift = 1;
                self.pix_fmt = AV_PIX_FMT_YUV420P;
                return Err(AVERROR_INVALIDDATA);
            }
            self.spatial_scalability = self.c.get_rac(&mut self.header_state[0]);
            let tmp = get_symbol(&mut self.c, &mut self.header_state, false);
            if !((tmp as u32) < MAX_REF_FRAMES as u32) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.max_ref_frames = tmp + 1;
            self.decode_qlogs();
        }

        if self.keyframe == 0 {
            if self.c.get_rac(&mut self.header_state[0]) != 0 {
                for plane_index in 0..self.nb_planes.min(2) as usize {
                    let p = &mut self.plane[plane_index];
                    p.diag_mc = self.c.get_rac(&mut self.header_state[0]);
                    let htaps = get_symbol(&mut self.c, &mut self.header_state, false);
                    if (htaps as u32) >= (HTAPS_MAX / 2 - 1) as u32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let htaps = htaps * 2 + 2;
                    p.htaps = htaps;
                    let mut sum = 0i32;
                    let mut i = htaps / 2;
                    while i != 0 {
                        let hcoeff = get_symbol(&mut self.c, &mut self.header_state, false);
                        if hcoeff > 127 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        p.hcoeff[i as usize] = (hcoeff * (1 - 2 * (i & 1))) as i8;
                        sum += p.hcoeff[i as usize] as i32;
                        i -= 1;
                    }
                    p.hcoeff[0] = (32 - sum) as i8;
                }
                self.plane[2].diag_mc = self.plane[1].diag_mc;
                self.plane[2].htaps = self.plane[1].htaps;
                self.plane[2].hcoeff = self.plane[1].hcoeff;
            }
            if self.c.get_rac(&mut self.header_state[0]) != 0 {
                let tmp = get_symbol(&mut self.c, &mut self.header_state, false);
                if !(tmp > 0 && tmp <= MAX_DECOMPOSITIONS_I) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.spatial_decomposition_count = tmp;
                self.decode_qlogs();
            }
        }

        self.spatial_decomposition_type +=
            get_symbol(&mut self.c, &mut self.header_state, true);
        if !(self.spatial_decomposition_type >= 0 && self.spatial_decomposition_type <= 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        let min_dim = (self.width >> self.chroma_h_shift)
            .min(self.height >> self.chroma_v_shift);
        if (min_dim >> (self.spatial_decomposition_count - 1)) <= 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.width > 65536 - 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.qlog += get_symbol(&mut self.c, &mut self.header_state, true);
        self.mv_scale += get_symbol(&mut self.c, &mut self.header_state, true);
        self.qbias += get_symbol(&mut self.c, &mut self.header_state, true);
        self.block_max_depth += get_symbol(&mut self.c, &mut self.header_state, true);
        if self.block_max_depth > 1
            || self.block_max_depth < 0
            || (self.mv_scale as u32) > 256
        {
            self.block_max_depth = 0;
            self.mv_scale = 0;
            return Err(AVERROR_INVALIDDATA);
        }
        if (self.qbias as i64).abs() > 127 {
            self.qbias = 0;
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn set_blocks(
        &mut self,
        level: i32,
        x: i32,
        y: i32,
        l: i32,
        cb: i32,
        cr: i32,
        mx: i32,
        my: i32,
        ref_: i32,
        type_: u8,
    ) {
        let w = self.b_width << self.block_max_depth;
        let rem_depth = self.block_max_depth - level;
        let index = ((x + y * w) << rem_depth) as usize;
        let block_w = 1 << rem_depth;
        let block_h = 1 << rem_depth;
        let block = BlockNode {
            mx: mx as i16,
            my: my as i16,
            ref_: ref_ as u8,
            color: [l as u8, cb as u8, cr as u8],
            type_: type_,
            level: level as u8,
        };
        for j in 0..block_h {
            for i in 0..block_w {
                let idx = index + (i + j * w) as usize;
                if let Some(slot) = self.block.get_mut(idx) {
                    *slot = block;
                }
            }
        }
    }

    fn pred_mv(
        &self,
        mx: &mut i32,
        my: &mut i32,
        ref_: i32,
        left: &BlockNode,
        top: &BlockNode,
        tr: &BlockNode,
    ) {
        if self.ref_frames == 1 {
            *mx = mid_pred(left.mx as i32, top.mx as i32, tr.mx as i32);
            *my = mid_pred(left.my as i32, top.my as i32, tr.my as i32);
        } else {
            let scale = &self.scale_mv_ref[ref_ as usize];
            *mx = mid_pred(
                (left.mx as i32 * scale[left.ref_ as usize] + 128) >> 8,
                (top.mx as i32 * scale[top.ref_ as usize] + 128) >> 8,
                (tr.mx as i32 * scale[tr.ref_ as usize] + 128) >> 8,
            );
            *my = mid_pred(
                (left.my as i32 * scale[left.ref_ as usize] + 128) >> 8,
                (top.my as i32 * scale[top.ref_ as usize] + 128) >> 8,
                (tr.my as i32 * scale[tr.ref_ as usize] + 128) >> 8,
            );
        }
    }

    fn get_block(&self, idx: i32) -> BlockNode {
        if idx < 0 {
            return null_block();
        }
        self.block.get(idx as usize).copied().unwrap_or_else(null_block)
    }

    fn decode_q_branch(&mut self, level: i32, x: i32, y: i32) -> Result<(), i32> {
        let w = self.b_width << self.block_max_depth;
        let rem_depth = self.block_max_depth - level;
        let index = (x + y * w) << rem_depth;
        let trx = (x + 1) << rem_depth;
        let left = if x != 0 { self.get_block(index - 1) } else { null_block() };
        let top = if y != 0 { self.get_block(index - w) } else { null_block() };
        let tl = if y != 0 && x != 0 {
            self.get_block(index - w - 1)
        } else {
            left
        };
        let tr = if y != 0 && trx < w && ((x & 1) == 0 || level == 0) {
            self.get_block(index - w + (1 << rem_depth))
        } else {
            tl
        };
        let s_context =
            2 * left.level as i32 + 2 * top.level as i32 + tl.level as i32 + tr.level as i32;

        if self.keyframe != 0 {
            let nb = null_block();
            self.set_blocks(
                level,
                x,
                y,
                nb.color[0] as i32,
                nb.color[1] as i32,
                nb.color[2] as i32,
                nb.mx as i32,
                nb.my as i32,
                nb.ref_ as i32,
                BLOCK_INTRA,
            );
            return Ok(());
        }

        let go_down = level == self.block_max_depth
            || self.c.get_rac(&mut self.block_state[(4 + s_context) as usize]) != 0;
        if go_down {
            let mut l = left.color[0] as i32;
            let mut cb = left.color[1] as i32;
            let mut cr = left.color[2] as i32;
            let mut ref_: i32 = 0;
            let ref_context =
                av_log2(2 * left.ref_ as u32) as i32 + av_log2(2 * top.ref_ as u32) as i32;
            let mx_context =
                av_log2(2 * ((left.mx as i32 - top.mx as i32).abs()) as u32) as i32;
            let my_context =
                av_log2(2 * ((left.my as i32 - top.my as i32).abs()) as u32) as i32;
            let type_ = if self.c.get_rac(
                &mut self.block_state[(1 + left.type_ as usize + top.type_ as usize)],
            ) != 0
            {
                BLOCK_INTRA
            } else {
                0
            };
            let mut mx = 0i32;
            let mut my = 0i32;
            if type_ != 0 {
                self.pred_mv(&mut mx, &mut my, 0, &left, &top, &tr);
                let ld = get_symbol(&mut self.c, &mut self.block_state[32..], true);
                if ld < -255 || ld > 255 {
                    return Err(AVERROR_INVALIDDATA);
                }
                l += ld;
                if self.nb_planes > 2 {
                    let cbd = get_symbol(&mut self.c, &mut self.block_state[64..], true);
                    let crd = get_symbol(&mut self.c, &mut self.block_state[96..], true);
                    if !(cbd >= -255 && cbd <= 255) || !(crd >= -255 && crd <= 255) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    cb += cbd;
                    cr += crd;
                }
            } else {
                if self.ref_frames > 1 {
                    let off = 128 + 1024 + 32 * ref_context as usize;
                    ref_ = get_symbol(&mut self.c, &mut self.block_state[off..], false);
                }
                if ref_ >= self.ref_frames {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.pred_mv(&mut mx, &mut my, ref_, &left, &top, &tr);
                let offx = 128 + 32 * (mx_context + 16 * i32::from(ref_ != 0)) as usize;
                let dx = get_symbol(&mut self.c, &mut self.block_state[offx..], true);
                let offy = 128 + 32 * (my_context + 16 * i32::from(ref_ != 0)) as usize;
                let dy = get_symbol(&mut self.c, &mut self.block_state[offy..], true);
                mx = mx.wrapping_add(dx as u32 as i32);
                my = my.wrapping_add(dy as u32 as i32);
            }
            self.set_blocks(level, x, y, l, cb, cr, mx, my, ref_, type_);
        } else {
            self.decode_q_branch(level + 1, 2 * x, 2 * y)?;
            self.decode_q_branch(level + 1, 2 * x + 1, 2 * y)?;
            self.decode_q_branch(level + 1, 2 * x, 2 * y + 1)?;
            self.decode_q_branch(level + 1, 2 * x + 1, 2 * y + 1)?;
        }
        Ok(())
    }

    fn unpack_coeffs(
        c: &mut RangeCoder,
        quant3ba: &[i8; 256],
        b: &mut SubBand,
        parent: Option<&SubBand>,
    ) {
        let w = b.width;
        let h = b.height;
        let parent_width = parent.map_or(0, |p| p.width);
        let parent_xc: Vec<XAndCoeff> = parent.map_or_else(Vec::new, |p| p.x_coeff.clone());
        let mut xc_idx = 0usize;
        let mut prev_xc_idx: Option<usize> = None;
        let mut prev2_xc_idx = 0usize;
        let mut parent_xc_idx: Option<usize> = if parent.is_some() { Some(0) } else { None };
        let mut prev_parent_xc_idx: Option<usize> = parent_xc_idx;

        let runs = get_symbol2(c, &mut b.state[30 * 32..], 0);
        let mut runs_val = runs;
        let mut run: i32;
        if runs_val > 0 {
            runs_val -= 1;
            run = get_symbol2(c, &mut b.state[32..], 3);
        } else {
            runs_val -= 1;
            run = i32::MAX;
        }

        for y in 0..h {
            let mut v: i32 = 0;
            let mut lt: i32 = 0;
            let mut t: i32 = 0;
            let mut rt: i32 = 0;
            if y != 0 {
                if let Some(pi) = prev_xc_idx {
                    if let Some(px) = b.x_coeff.get(pi) {
                        if px.x == 0 {
                            rt = px.coeff as i32;
                        }
                    }
                }
            }
            let mut x = 0i32;
            while x < w {
                let mut p: i32 = 0;
                let l = v;
                lt = t;
                t = rt;

                if y != 0 {
                    if let Some(pi) = prev_xc_idx {
                        let cur_x = b.x_coeff.get(pi).map_or(w + 1, |e| e.x as i32);
                        if cur_x <= x {
                            prev_xc_idx = Some(pi + 1);
                        }
                        if let Some(e) = b.x_coeff.get(prev_xc_idx.unwrap_or(pi)) {
                            if e.x as i32 == x + 1 {
                                rt = e.coeff as i32;
                            } else {
                                rt = 0;
                            }
                        } else {
                            rt = 0;
                        }
                    }
                }
                if parent.is_some() {
                    if let Some(pi) = parent_xc_idx {
                        if (x >> 1) > parent_xc.get(pi).map_or(i32::MAX, |e| e.x as i32) {
                            parent_xc_idx = Some(pi + 1);
                        }
                        if parent_xc.get(parent_xc_idx.unwrap_or(pi)).map_or(-1, |e| e.x as i32)
                            == (x >> 1)
                        {
                            p = parent_xc
                                .get(parent_xc_idx.unwrap_or(pi))
                                .map_or(0, |e| e.coeff as i32);
                        }
                    }
                }
                if (l | lt | t | rt | p) != 0 {
                    let sum = 3 * (l >> 1) + (lt >> 1) + (t & !1) + (rt >> 1) + (p >> 1);
                    let context = av_log2(sum as u32);
                    v = c.get_rac(&mut b.state[context as usize]);
                    if v != 0 {
                        let mut vv = 2
                            * (get_symbol2(c, &mut b.state[(context as usize + 2) * 32..], context - 4)
                                + 1);
                        let idx2 = (16 + 1 + 3 + quant3ba[(l & 0xFF) as usize] as i32 + 3 * quant3ba[(t & 0xFF) as usize] as i32) as usize;
                        let extra = c.get_rac(&mut b.state[idx2]);
                        vv += extra;
                        if (vv as u16) as i32 != vv {
                            vv = 1;
                        }
                        v = vv;
                        if xc_idx < b.x_coeff.len() {
                            b.x_coeff[xc_idx].x = x as i16;
                            b.x_coeff[xc_idx].coeff = v as u16;
                            xc_idx += 1;
                        }
                    }
                } else if run == 0 {
                    runs_val -= 1;
                    if runs_val >= 0 {
                        run = get_symbol2(c, &mut b.state[32..], 3);
                    } else {
                        run = i32::MAX;
                    }
                    let mut vv = 2 * (get_symbol2(c, &mut b.state[64..], -4) + 1);
                    let extra = c.get_rac(&mut b.state[16 + 1 + 3]);
                    vv += extra;
                    if (vv as u16) as i32 != vv {
                        vv = 1;
                    }
                    v = vv;
                    if xc_idx < b.x_coeff.len() {
                        b.x_coeff[xc_idx].x = x as i16;
                        b.x_coeff[xc_idx].coeff = v as u16;
                        xc_idx += 1;
                    }
                } else {
                    run -= 1;
                    let max_run = if y != 0 {
                        let px = prev_xc_idx.and_then(|pi| b.x_coeff.get(pi)).map_or(0, |e| e.x as i32);
                        run.min(px - x - 2)
                    } else {
                        run.min(w - x - 1)
                    };
                    let max_run = if parent.is_some() {
                        let px = parent_xc_idx.and_then(|pi| parent_xc.get(pi)).map_or(0, |e| e.x as i32);
                        max_run.min(2 * px - x - 1)
                    } else {
                        max_run
                    };
                    let max_run = max_run.max(0);
                    v = 0;
                    x += max_run;
                    run -= max_run;
                }
                x += 1;
            }
            if xc_idx < b.x_coeff.len() {
                b.x_coeff[xc_idx].x = (w + 1) as i16;
                b.x_coeff[xc_idx].coeff = 0;
                xc_idx += 1;
            }
            prev_xc_idx = Some(prev2_xc_idx);
            prev2_xc_idx = xc_idx;
            if parent.is_some() {
                if y & 1 != 0 {
                    if let Some(mut pi) = parent_xc_idx {
                        while parent_xc
                            .get(pi)
                            .map_or(false, |e| e.x as i32 != parent_width + 1)
                        {
                            pi += 1;
                        }
                        // advance past sentinel
                        if parent_xc.get(pi).map_or(false, |e| e.x as i32 == parent_width + 1) {
                            pi += 1;
                        }
                        parent_xc_idx = Some(pi);
                        prev_parent_xc_idx = Some(pi);
                    }
                } else {
                    parent_xc_idx = prev_parent_xc_idx;
                }
            }
        }
        if xc_idx < b.x_coeff.len() {
            b.x_coeff[xc_idx].x = (w + 1) as i16;
            b.x_coeff[xc_idx].coeff = 0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_subband_slice(
        sb: &mut SliceBuffer,
        b: &SubBand,
        qlog_base: i32,
        qbias: i32,
        start_y: i32,
        end_y: i32,
        save_state: &mut i32,
    ) {
        let w = b.width;
        let qlog = (qlog_base + b.qlog).clamp(0, QROOT * 16);
        let mut qmul = (FF_QEXP[(qlog & (QROOT - 1)) as usize] as i32) << (qlog >> QSHIFT);
        let mut qadd = qbias.wrapping_mul(qmul) >> QBIAS_SHIFT;
        if b.buf_off == 0 || qlog_base == LOSSLESS_QLOG {
            qadd = 0;
            qmul = 1 << QEXPSHIFT;
        }
        let mut new_index = if start_y != 0 { *save_state as usize } else { 0usize };
        for y in start_y..end_y {
            let slot = sb.load_line(y * b.stride_line + b.buf_y_offset);
            if slot < 0 {
                continue;
            }
            for xx in 0..w {
                sb.set(slot, b.buf_x_offset + xx, 0);
            }
            if new_index >= b.x_coeff.len() {
                continue;
            }
            let mut v = b.x_coeff[new_index].coeff as i32;
            let mut x = b.x_coeff[new_index].x as i32;
            new_index += 1;
            while x < w {
                let t = ((((v as u32) >> 1).wrapping_mul(qmul as u32)).wrapping_add(qadd as u32)
                    >> QEXPSHIFT) as i32;
                let u = -(v & 1);
                let val = (t ^ u) - u;
                if x >= 0 {
                    sb.set(slot, b.buf_x_offset + x, val);
                }
                if new_index >= b.x_coeff.len() {
                    break;
                }
                v = b.x_coeff[new_index].coeff as i32;
                x = b.x_coeff[new_index].x as i32;
                new_index += 1;
            }
        }
        *save_state = new_index as i32;
    }

    fn correlate_slice(sb: &mut SliceBuffer, b: &SubBand, start_y: i32, end_y: i32) {
        let w = b.width;
        let xoff = b.buf_x_offset;
        let yoff = b.buf_y_offset;
        let stride_line = b.stride_line;
        for y in start_y..end_y {
            let line_slot = sb.load_line(y * stride_line + yoff);
            let prev_slot = if y != 0 {
                sb.load_line((y - 1) * stride_line + yoff)
            } else {
                -1
            };
            if line_slot < 0 {
                continue;
            }
            for x in 0..w {
                let cur_off = xoff + x;
                if x != 0 {
                    let l = sb.get(line_slot, cur_off - 1);
                    if y != 0 {
                        let t = sb.get(prev_slot, cur_off);
                        let tprev = sb.get(prev_slot, cur_off - 1);
                        let val = mid_pred(l, t, l + t - tprev);
                        let cur = sb.get(line_slot, cur_off);
                        sb.set(line_slot, cur_off, cur + val);
                    } else {
                        let cur = sb.get(line_slot, cur_off);
                        sb.set(line_slot, cur_off, cur + l);
                    }
                } else if y != 0 {
                    let cur = sb.get(line_slot, cur_off);
                    let t = sb.get(prev_slot, cur_off);
                    sb.set(line_slot, cur_off, cur + t);
                }
            }
        }
    }

    fn dequantize_slice(
        sb: &mut SliceBuffer,
        b: &SubBand,
        qlog_base: i32,
        qbias: i32,
        start_y: i32,
        end_y: i32,
    ) {
        if qlog_base == LOSSLESS_QLOG {
            return;
        }
        let w = b.width;
        let xoff = b.buf_x_offset;
        let yoff = b.buf_y_offset;
        let stride_line = b.stride_line;
        let qlog = (qlog_base + b.qlog).clamp(0, QROOT * 16);
        let qmul = (FF_QEXP[(qlog & (QROOT - 1)) as usize] as i32) << (qlog >> QSHIFT);
        let qadd = qbias.wrapping_mul(qmul) >> QBIAS_SHIFT;
        for y in start_y..end_y {
            let slot = sb.load_line(y * stride_line + yoff);
            if slot < 0 {
                continue;
            }
            for x in 0..w {
                let i = sb.get(slot, xoff + x);
                let out = if i < 0 {
                    -(((((-i) as u32).wrapping_mul(qmul as u32)).wrapping_add(qadd as u32)
                        >> QEXPSHIFT) as i32)
                } else if i > 0 {
                    ((((i as u32).wrapping_mul(qmul as u32)).wrapping_add(qadd as u32))
                        >> QEXPSHIFT) as i32
                } else {
                    0
                };
                sb.set(slot, xoff + x, out);
            }
        }
    }

    fn decode_blocks(&mut self) -> Result<(), i32> {
        let w = self.b_width;
        let h = self.b_height;
        for y in 0..h {
            for x in 0..w {
                if self.c.bytestream_pos() >= self.packet_end {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.decode_q_branch(0, x, y)?;
            }
        }
        Ok(())
    }

    fn alloc_frame(&self) -> SnowFrame {
        let w = self.width;
        let h = self.height;
        let mut frame = SnowFrame {
            data: [Vec::new(), Vec::new(), Vec::new()],
            linesize: [0; 3],
            format: self.pix_fmt,
            key: false,
            pict_type: 0,
        };
        let planes = self.nb_planes.max(1) as usize;
        for pi in 0..planes.min(3) {
            let pw = if pi == 0 {
                w
            } else {
                (w + (1 << self.chroma_h_shift) - 1) >> self.chroma_h_shift
            };
            let ph = if pi == 0 {
                h
            } else {
                (h + (1 << self.chroma_v_shift) - 1) >> self.chroma_v_shift
            };
            frame.linesize[pi] = pw.max(0);
            frame.data[pi] = vec![0u8; (pw.max(0) as usize) * (ph.max(0) as usize)];
        }
        frame
    }

    #[allow(clippy::too_many_arguments)]
    fn pred_block(
        &mut self,
        dst_off: i64,
        tmp_off: i64,
        stride: i32,
        mut sx: i32,
        mut sy: i32,
        b_w: i32,
        b_h: i32,
        block: BlockNode,
        plane_index: usize,
        w: i32,
        h: i32,
    ) {
        if block.type_ & BLOCK_INTRA != 0 {
            let color = block.color[plane_index.min(2)];
            for y in 0..b_h {
                for x in 0..b_w {
                    set_u8(
                        &mut self.scratchbuf,
                        dst_off + (y as i64) * (stride as i64) + x as i64,
                        color,
                    );
                }
            }
            return;
        }
        let ref_idx = block.ref_ as usize;
        if !self
            .last_picture
            .get(ref_idx)
            .and_then(|f| f.as_ref())
            .map_or(false, |f| f.has_data())
        {
            for y in 0..b_h {
                for x in 0..b_w {
                    set_u8(
                        &mut self.scratchbuf,
                        dst_off + (y as i64) * (stride as i64) + x as i64,
                        0,
                    );
                }
            }
            return;
        }
        let scale = if plane_index != 0 {
            (2 * self.mv_scale) >> self.chroma_h_shift
        } else {
            2 * self.mv_scale
        };
        let mx = block.mx as i32 * scale;
        let my = block.my as i32 * scale;
        let dx = mx & 15;
        let dy = my & 15;
        sx += (mx >> 4) - (HTAPS_MAX / 2 - 1);
        sy += (my >> 4) - (HTAPS_MAX / 2 - 1);
        let wlim = (w - b_w - (HTAPS_MAX - 2)).max(0) as u32;
        let hlim = (h - b_h - (HTAPS_MAX - 2)).max(0) as u32;
        let edge = (sx as u32) >= wlim || (sy as u32) >= hlim;
        if edge {
            {
                let src_frame = self.last_picture[ref_idx].as_ref().unwrap();
                emulated_edge_mc(
                    &mut self.scratchbuf,
                    tmp_off + MB_SIZE as i64,
                    stride,
                    &src_frame.data[plane_index],
                    stride,
                    b_w + HTAPS_MAX - 1,
                    b_h + HTAPS_MAX - 1,
                    sx,
                    sy,
                    w,
                    h,
                );
            }
            let rows = (b_h + HTAPS_MAX - 1).max(0) as usize;
            let cols = (b_w + HTAPS_MAX - 1).max(0) as usize;
            let st = stride.max(0) as usize;
            let mut local = vec![0u8; rows * st];
            for yy in 0..rows {
                for xx in 0..cols {
                    let v = get_u8(
                        &self.scratchbuf,
                        tmp_off
                            + MB_SIZE as i64
                            + (yy as i64) * (stride as i64)
                            + xx as i64,
                    );
                    local[yy * st + xx] = v;
                }
            }
            let plane = &self.plane[plane_index];
            mc_block_or_qpel(plane, &mut self.scratchbuf, dst_off, &local, 0, stride, b_w, b_h, dx, dy);
        } else {
            let src_off = (sx as i64) + (sy as i64) * (stride as i64);
            let plane = &self.plane[plane_index];
            let (scratch, last) = (&mut self.scratchbuf, &self.last_picture);
            if let Some(f) = last.get(ref_idx).and_then(|f| f.as_ref()) {
                mc_block_or_qpel(
                    plane,
                    scratch,
                    dst_off,
                    &f.data[plane_index],
                    src_off,
                    stride,
                    b_w,
                    b_h,
                    dx,
                    dy,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_yblock(
        &mut self,
        src_x_in: i32,
        src_y_in: i32,
        b_w_in: i32,
        b_h_in: i32,
        w: i32,
        h: i32,
        src_stride: i32,
        obmc_stride: i32,
        b_x: i32,
        b_y: i32,
        plane_index: usize,
    ) {
        let b_width = self.b_width << self.block_max_depth;
        let b_height = self.b_height << self.block_max_depth;
        let b_stride = b_width;
        let mut lt_idx = b_x + b_y * b_stride;
        let mut rt_idx = lt_idx + 1;
        let mut lb_idx = lt_idx + b_stride;
        let mut rb_idx = lb_idx + 1;
        if b_x < 0 {
            lt_idx = rt_idx;
            lb_idx = rb_idx;
        } else if b_x + 1 >= b_width {
            rt_idx = lt_idx;
            rb_idx = lb_idx;
        }
        if b_y < 0 {
            lt_idx = lb_idx;
            rt_idx = rb_idx;
        } else if b_y + 1 >= b_height {
            lb_idx = lt_idx;
            rb_idx = rt_idx;
        }
        let lt = self.get_block(lt_idx);
        let rt = self.get_block(rt_idx);
        let lb = self.get_block(lb_idx);
        let rb = self.get_block(rb_idx);

        let mut src_x = src_x_in;
        let mut src_y = src_y_in;
        let mut b_w = b_w_in;
        let mut b_h = b_h_in;
        let mut obmc_off = 0i32;
        if src_x < 0 {
            obmc_off -= src_x;
            b_w += src_x;
            src_x = 0;
        }
        if src_x + b_w > w {
            b_w = w - src_x;
        }
        if src_y < 0 {
            obmc_off -= src_y * obmc_stride;
            b_h += src_y;
            src_y = 0;
        }
        if src_y + b_h > h {
            b_h = h - src_y;
        }
        if b_w <= 0 || b_h <= 0 {
            return;
        }

        let tmp_step = if src_stride >= 7 * MB_SIZE {
            MB_SIZE
        } else {
            MB_SIZE * src_stride
        };
        let mut block_off = [0i64; 4];
        block_off[0] = (3 * tmp_step) as i64;
        let mut ptmp = block_off[0] + tmp_step as i64;
        if same_block(&lt, &rt) {
            block_off[1] = block_off[0];
        } else {
            block_off[1] = ptmp;
            ptmp += tmp_step as i64;
        }
        if same_block(&lt, &lb) {
            block_off[2] = block_off[0];
        } else if same_block(&rt, &lb) {
            block_off[2] = block_off[1];
        } else {
            block_off[2] = ptmp;
            ptmp += tmp_step as i64;
        }
        if same_block(&lt, &rb) {
            block_off[3] = block_off[0];
        } else if same_block(&rt, &rb) {
            block_off[3] = block_off[1];
        } else if same_block(&lb, &rb) {
            block_off[2] = block_off[2];
            block_off[3] = block_off[2];
        } else {
            block_off[3] = ptmp;
        }

        self.pred_block(block_off[0], 0, src_stride, src_x, src_y, b_w, b_h, lt, plane_index, w, h);
        if block_off[1] != block_off[0] {
            self.pred_block(block_off[1], 0, src_stride, src_x, src_y, b_w, b_h, rt, plane_index, w, h);
        }
        if block_off[2] != block_off[0] && block_off[2] != block_off[1] {
            self.pred_block(block_off[2], 0, src_stride, src_x, src_y, b_w, b_h, lb, plane_index, w, h);
        }
        if block_off[3] != block_off[0]
            && block_off[3] != block_off[1]
            && block_off[3] != block_off[2]
        {
            self.pred_block(block_off[3], 0, src_stride, src_x, src_y, b_w, b_h, rb, plane_index, w, h);
        }

        let obmc = OBMC_TAB[(self.cur_obmc_idx as usize).min(3)];
        for y in 0..b_h {
            let row_line = src_y + y;
            let slot = self.sb.line.get(row_line as usize).copied().unwrap_or(-1);
            let lw = self.sb.line_width;
            for x in 0..b_w {
                let o1 = get_u8(obmc, (obmc_off + y * obmc_stride + x) as i64) as i32;
                let o2 = get_u8(obmc, (obmc_off + y * obmc_stride + x + (obmc_stride >> 1)) as i64) as i32;
                let o3 = get_u8(
                    obmc,
                    (obmc_off + y * obmc_stride + x + obmc_stride * (obmc_stride >> 1)) as i64,
                ) as i32;
                let o4 = get_u8(
                    obmc,
                    (obmc_off
                        + y * obmc_stride
                        + x
                        + obmc_stride * (obmc_stride >> 1)
                        + (obmc_stride >> 1)) as i64,
                ) as i32;
                let getblk = |bo: i64| -> i32 {
                    get_u8(
                        &self.scratchbuf,
                        bo + (y as i64) * (src_stride as i64) + x as i64,
                    ) as i32
                };
                let mut v = o1 * getblk(block_off[3])
                    + o2 * getblk(block_off[2])
                    + o3 * getblk(block_off[1])
                    + o4 * getblk(block_off[0]);
                v >>= LOG2_OBMC_MAX - FRAC_BITS;
                let idwt_off = src_x + x;
                if slot >= 0 {
                    let didx = (slot as usize) * (lw as usize) + idwt_off as usize;
                    if let Some(pdst) = self.sb.buffers.get_mut(didx) {
                        let mut vv = v + (*pdst as i32);
                        vv = (vv + (1 << (FRAC_BITS - 1))) >> FRAC_BITS;
                        let out = clip_uint8(vv);
                        let didx8 = (src_y + y) as usize * src_stride as usize
                            + src_x as usize
                            + x as usize;
                        if let Some(q) = self.current_picture.data[plane_index].get_mut(didx8) {
                            *q = out;
                        }
                    }
                }
            }
        }
    }

    fn predict_slice_buffered(&mut self, plane_index: usize, mb_y: i32) {
        let mb_w = self.b_width << self.block_max_depth;
        let mb_h = self.b_height << self.block_max_depth;
        let block_size = MB_SIZE >> self.block_max_depth;
        let block_w = if plane_index != 0 {
            block_size >> self.chroma_h_shift
        } else {
            block_size
        };
        let block_h = if plane_index != 0 {
            block_size >> self.chroma_v_shift
        } else {
            block_size
        };
        let obmc_idx = if plane_index != 0 {
            self.block_max_depth + self.chroma_h_shift
        } else {
            self.block_max_depth
        };
        self.cur_obmc_idx = obmc_idx;
        let obmc_stride = if plane_index != 0 {
            (2 * block_size) >> self.chroma_h_shift
        } else {
            2 * block_size
        };
        let ref_stride = self.current_picture.linesize[plane_index];
        let w = self.plane[plane_index].width;
        let h = self.plane[plane_index].height;

        if self.keyframe != 0 {
            if mb_y == mb_h {
                return;
            }
            let lw = self.sb.line_width;
            for y in (block_h * mb_y)..h.min(block_h * (mb_y + 1)) {
                let slot = self.sb.line.get(y as usize).copied().unwrap_or(-1);
                for x in 0..w {
                    let bufv = if slot >= 0 {
                        let idx = (slot as usize) * (lw as usize) + x as usize;
                        self.sb.buffers.get(idx).copied().unwrap_or(0) as i32
                    } else {
                        0
                    };
                    let mut v = bufv + (128 << FRAC_BITS) + (1 << (FRAC_BITS - 1));
                    v >>= FRAC_BITS;
                    if v & !255 != 0 {
                        v = !(v >> 31);
                    }
                    let off = (y as usize) * (ref_stride as usize) + x as usize;
                    if let Some(q) = self.current_picture.data[plane_index].get_mut(off) {
                        *q = v as u8;
                    }
                }
            }
            return;
        }

        for mb_x in 0..=mb_w {
            self.add_yblock(
                block_w * mb_x - block_w / 2,
                block_h * mb_y - block_h / 2,
                block_w,
                block_h,
                w,
                h,
                ref_stride,
                obmc_stride,
                mb_x - 1,
                mb_y - 1,
                plane_index,
            );
        }
    }

    fn output_frame(&self) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        for pi in 0..self.nb_planes.min(3) as usize {
            frame.linesize[pi] = self.current_picture.linesize[pi];
            frame.buf[pi] = Some(AVBuffer::from_bytes(&self.current_picture.data[pi]));
        }
        frame.pict_type = self.current_picture.pict_type;
        if self.current_picture.key {
            frame.flags |= frame_flag::KEY;
        }
        frame
    }

    fn decode_frame(&mut self, buf: &[u8], end_pos: usize) -> Result<AVFrame, i32> {
        self.packet_end = end_pos;
        self.c = RangeCoder::new_decoder(buf);
        self.c.build_rac_states((0.05 * ((1i64 << 32) as f64)) as i32, 256 - 8);

        self.current_picture.pict_type = picture_type::I;
        self.decode_header()?;

        if self.current_picture.has_data() && self.current_picture.format != self.pix_fmt {
            return Err(AVERROR_PATCHWELCOME);
        }

        self.common_init_after_header()?;

        let max_lines = (MB_SIZE >> self.block_max_depth)
            + self.spatial_decomposition_count * 11
            + 1;
        self.sb.destroy();
        self.sb
            .init(self.plane[0].height, max_lines, self.plane[0].width)?;

        for plane_index in 0..self.nb_planes as usize {
            let p = &mut self.plane[plane_index];
            p.fast_mc = i32::from(
                p.diag_mc != 0
                    && p.htaps == 6
                    && p.hcoeff[0] == 40
                    && p.hcoeff[1] == -10
                    && p.hcoeff[2] == 2,
            );
        }

        self.alloc_blocks();
        self.frames_prepare()?;

        self.current_picture = self.alloc_frame();
        self.current_picture.pict_type = if self.keyframe != 0 {
            picture_type::I
        } else {
            picture_type::P
        };
        self.current_picture.key = self.keyframe != 0;

        self.decode_blocks()?;

        for plane_index in 0..self.nb_planes as usize {
            let w = self.plane[plane_index].width;
            let h = self.plane[plane_index].height;
            let mut decode_state = [[0i32; 4]; MAX_DECOMPOSITIONS];

            for level in 0..self.spatial_decomposition_count {
                let start = if level != 0 { 1 } else { 0 };
                for orientation in start..4 {
                    let idx = (level * 4 + orientation) as usize;
                    let (left, right) = self.plane[plane_index].band.split_at_mut(idx);
                    let b = &mut right[0];
                    let parent = if level != 0 {
                        Some(&left[idx - 4])
                    } else {
                        None
                    };
                    Self::unpack_coeffs(&mut self.c, &FF_QUANT3BA, b, parent);
                }
            }

            let mb_h = self.b_height << self.block_max_depth;
            let block_size = MB_SIZE >> self.block_max_depth;
            let block_h = if plane_index != 0 {
                block_size >> self.chroma_v_shift
            } else {
                block_size
            };
            let mut cs = [DwtCompose::default(); MAX_DECOMPOSITIONS];
            let mut yd = 0i32;
            let mut yq = 0i32;
            spatial_idwt_buffered_init(
                &mut cs,
                &mut self.sb,
                w,
                h,
                1,
                self.spatial_decomposition_type,
                self.spatial_decomposition_count,
            );
            let mut mb_y = 0;
            while mb_y <= mb_h {
                let mut slice_starty = block_h * mb_y;
                let mut slice_h = block_h * (mb_y + 1);
                if self.keyframe == 0 {
                    slice_starty = (slice_starty - (block_h >> 1)).max(0);
                    slice_h -= block_h >> 1;
                }
                for level in 0..self.spatial_decomposition_count {
                    for orientation in (if level != 0 { 1 } else { 0 })..4 {
                        let idx = (level * 4 + orientation) as usize;
                        let bh = self.plane[plane_index].band[idx].height;
                        let extra = 3;
                        let mut start_y = if mb_y != 0 {
                            ((block_h * mb_y) >> (self.spatial_decomposition_count - level))
                                + self.spatial_decomposition_count
                                - level
                                + extra
                        } else {
                            0
                        };
                        let mut end_y = ((block_h * (mb_y + 1))
                            >> (self.spatial_decomposition_count - level))
                            + self.spatial_decomposition_count
                            - level
                            + extra;
                        if self.keyframe == 0 {
                            let sh = 1 + self.spatial_decomposition_count - level;
                            start_y = (start_y - (block_h >> sh)).max(0);
                            end_y = (end_y - (block_h >> sh)).max(0);
                        }
                        start_y = start_y.min(bh);
                        end_y = end_y.min(bh);
                        if start_y != end_y {
                            if orientation == 0 {
                                let corr_end_y = bh.min(end_y + 1);
                                let corr_start_y = bh.min(if start_y != 0 { start_y + 1 } else { 0 });
                                Self::decode_subband_slice(
                                    &mut self.sb,
                                    &self.plane[plane_index].band[0],
                                    self.qlog,
                                    self.qbias,
                                    corr_start_y,
                                    corr_end_y,
                                    &mut decode_state[0][0],
                                );
                                Self::correlate_slice(
                                    &mut self.sb,
                                    &self.plane[plane_index].band[0],
                                    corr_start_y,
                                    corr_end_y,
                                );
                                Self::dequantize_slice(
                                    &mut self.sb,
                                    &self.plane[plane_index].band[0],
                                    self.qlog,
                                    self.qbias,
                                    start_y,
                                    end_y,
                                );
                            } else {
                                Self::decode_subband_slice(
                                    &mut self.sb,
                                    &self.plane[plane_index].band[idx],
                                    self.qlog,
                                    self.qbias,
                                    start_y,
                                    end_y,
                                    &mut decode_state[level as usize][orientation as usize],
                                );
                            }
                        }
                    }
                }
                while yd < slice_h {
                    spatial_idwt_buffered_slice(
                        &mut cs,
                        &mut self.sb,
                        &mut self.temp_idwt_buffer,
                        w,
                        h,
                        1,
                        self.spatial_decomposition_type,
                        self.spatial_decomposition_count,
                        yd,
                    );
                    yd += 4;
                }
                if self.qlog == LOSSLESS_QLOG {
                    while yq < slice_h && yq < h {
                        let slot = self.sb.load_line(yq);
                        for x in 0..w {
                            let v = self.sb.get(slot, x) * (1 << FRAC_BITS);
                            self.sb.set(slot, x, v);
                        }
                        yq += 1;
                    }
                }
                self.predict_slice_buffered(plane_index, mb_y);
                let mut y = self.plane[plane_index].height.min(slice_starty);
                let end_y2 = self.plane[plane_index].height.min(slice_h);
                while y < end_y2 {
                    self.sb.release_line(y);
                    y += 1;
                }
                mb_y += 1;
            }
            self.sb.flush();
        }

        let max_ref = self.max_ref_frames.clamp(1, MAX_REF_FRAMES as i32) as usize;
        self.last_picture[max_ref - 1] = None;

        Ok(self.output_frame())
    }
}

#[allow(clippy::too_many_arguments)]
fn mc_block_or_qpel(
    plane: &SnowPlane,
    dst: &mut [u8],
    dst_off: i64,
    src: &[u8],
    src_off: i64,
    stride: i32,
    b_w: i32,
    b_h: i32,
    dx: i32,
    dy: i32,
) {
    if (dx & 3) != 0
        || (dy & 3) != 0
        || !(b_w == b_h || 2 * b_w == b_h || b_w == 2 * b_h)
        || (b_w & (b_w - 1)) != 0
        || b_w == 1
        || b_h == 1
        || plane.fast_mc == 0
    {
        mc_block(Some(plane), dst, dst_off, src, src_off, stride, b_w, b_h, dx, dy);
        return;
    }
    let qp_idx = (dy + (dx >> 2)) as usize;
    if b_w == 32 {
        let mut y = 0;
        while y < b_h {
            h264_qpel_put(
                dst,
                dst_off + (y as i64) * (stride as i64),
                src,
                src_off + 3 + ((y + 3) as i64) * (stride as i64),
                stride,
                16,
                qp_idx,
            );
            h264_qpel_put(
                dst,
                dst_off + 16 + (y as i64) * (stride as i64),
                src,
                src_off + 19 + ((y + 3) as i64) * (stride as i64),
                stride,
                16,
                qp_idx,
            );
            y += 16;
        }
    } else if b_w == b_h {
        h264_qpel_put(
            dst,
            dst_off,
            src,
            src_off + 3 + 3 * (stride as i64),
            stride,
            b_w,
            qp_idx,
        );
    } else if b_w == 2 * b_h {
        let sz = b_h;
        h264_qpel_put(
            dst,
            dst_off,
            src,
            src_off + 3 + 3 * (stride as i64),
            stride,
            sz,
            qp_idx,
        );
        h264_qpel_put(
            dst,
            dst_off + b_h as i64,
            src,
            src_off + 3 + (b_h as i64) + 3 * (stride as i64),
            stride,
            sz,
            qp_idx,
        );
    } else {
        let sz = b_w;
        h264_qpel_put(
            dst,
            dst_off,
            src,
            src_off + 3 + 3 * (stride as i64),
            stride,
            sz,
            qp_idx,
        );
        h264_qpel_put(
            dst,
            dst_off + (b_w as i64) * (stride as i64),
            src,
            src_off + 3 + 3 * (stride as i64) + (b_w as i64) * (stride as i64),
            stride,
            sz,
            qp_idx,
        );
    }
}


// ---------------------------------------------------------------------------
// Decoder trait wrapper
// ---------------------------------------------------------------------------

/// Snow video decoder (`ff_snow_decoder`).
pub struct SnowDecoder {
    ctx: SnowContext,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for SnowDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SnowDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: SnowContext::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl Decoder for SnowDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.width > 65536 - 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.ctx.common_init(par.width, par.height);
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let buf = pkt.data();
                let end_pos = if buf.len() >= 2
                    && u16::from_be_bytes([buf[0], buf[1]]) >= 0xFF00
                {
                    2
                } else {
                    buf.len()
                };
                let f = self.ctx.decode_frame(buf, end_pos)?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SNOW
    }

    fn name(&self) -> &'static str {
        "snow"
    }
}
