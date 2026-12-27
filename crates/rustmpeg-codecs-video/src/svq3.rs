//! SVQ3 (Sorenson Video 3) decoder - literal port of `libavcodec/svq3.c`
//! (FFmpeg release/9.1), together with the scalar 8-bit H.264 prediction,
//! half-pel/third-pel and edge-emulation kernels it uses from
//! `h264pred.c`/`h264pred_template.c`, `hpeldsp.c`, `h264idct_template.c`,
//! `tpeldsp.c`, `videodsp_template.c` and `h264_parse.c`.
//!
//! Documented limits (mirroring the upstream C code's compile-time options):
//! - The watermark logo is decompressed with the crate's zlib inflater; if
//!   it fails the decoder reports the same error as upstream without zlib.
//! - `AV_CODEC_FLAG_GRAY` / `skip_frame` / `draw_horiz_band` are not exposed
//!   by the common `Decoder` trait, so their default (all planes, no skip)
//!   behavior is used.
//! - All pixel accesses are bounds-checked; malformed/truncated packets
//!   return `AVERROR_INVALIDDATA` instead of panicking.

use rustmpeg_bitstream::golomb::{get_interleaved_se_golomb, get_interleaved_ue_golomb};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SVQ3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::crc::{av_crc_with, AvCrcId};
use rustmpeg_util::error::AVERROR_EXTERNAL;
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const NUM_PICS: usize = 3;
const PART_NOT_AVAILABLE: i8 = -2;

const VERT_PRED: usize = 0;
const HOR_PRED: usize = 1;
const DC_PRED: usize = 2;
const DIAG_DOWN_LEFT_PRED: usize = 3;
const DIAG_DOWN_RIGHT_PRED: usize = 4;
const VERT_RIGHT_PRED: usize = 5;
const HOR_DOWN_PRED: usize = 6;
const VERT_LEFT_PRED: usize = 7;
const HOR_UP_PRED: usize = 8;
const LEFT_DC_PRED: usize = 9;
const TOP_DC_PRED: usize = 10;
const DC_128_PRED: usize = 11;

const MB_TYPE_INTRA4x4: u32 = 1 << 0;
const MB_TYPE_INTRA16x16: u32 = 1 << 1;
const MB_TYPE_16x16: u32 = 1 << 3;
const MB_TYPE_16x8: u32 = 1 << 4;
const MB_TYPE_8x16: u32 = 1 << 5;
const MB_TYPE_8x8: u32 = 1 << 6;
const MB_TYPE_SKIP: u32 = 1 << 17;

#[inline]
fn is_intra(a: u32) -> bool {
    (a & 7) != 0
}
#[inline]
fn is_intra4x4(a: u32) -> bool {
    (a & MB_TYPE_INTRA4x4) != 0
}
#[inline]
fn is_intra16x16(a: u32) -> bool {
    (a & MB_TYPE_INTRA16x16) != 0
}
#[inline]
fn is_inter(a: u32) -> bool {
    (a & (MB_TYPE_16x16 | MB_TYPE_16x8 | MB_TYPE_8x16 | MB_TYPE_8x8)) != 0
}
#[inline]
fn is_skip(a: u32) -> bool {
    (a & MB_TYPE_SKIP) != 0
}

const PREDICT_MODE: i32 = 4;
const FULLPEL_MODE: i32 = 1;
const HALFPEL_MODE: i32 = 2;
const THIRDPEL_MODE: i32 = 3;

const SCAN8: [u8; 16 * 3 + 3] = [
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

const SVQ3_SCAN: [u8; 16] = [
    0, 1, 2, 6, 10, 3, 7, 11, 4, 8, 5, 9, 12, 13, 14, 15,
];

const LUMA_DC_ZIGZAG_SCAN: [u8; 16] = [
    0, 16, 32, 128, 48, 64, 80, 96, 144, 160, 176, 192, 112, 208, 224, 240,
];

const FF_ZIGZAG_SCAN: [u8; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

const H264_CHROMA_DC_SCAN: [u8; 4] = [0, 16, 32, 48];

const SVQ3_PRED_0: [[i8; 2]; 25] = [
    [0, 0],
    [1, 0], [0, 1],
    [0, 2], [1, 1], [2, 0],
    [3, 0], [2, 1], [1, 2], [0, 3],
    [0, 4], [1, 3], [2, 2], [3, 1], [4, 0],
    [4, 1], [3, 2], [2, 3], [1, 4],
    [2, 4], [3, 3], [4, 2],
    [4, 3], [3, 4],
    [4, 4],
];

const SVQ3_PRED_1: [[[i8; 5]; 6]; 6] = [
    [[2, -1, -1, -1, -1], [2, 1, -1, -1, -1], [1, 2, -1, -1, -1], [2, 1, -1, -1, -1], [1, 2, -1, -1, -1], [1, 2, -1, -1, -1]],
    [[0, 2, -1, -1, -1], [0, 2, 1, 4, 3], [0, 1, 2, 4, 3], [0, 2, 1, 4, 3], [2, 0, 1, 3, 4], [0, 4, 2, 1, 3]],
    [[2, 0, -1, -1, -1], [2, 1, 0, 4, 3], [1, 2, 4, 0, 3], [2, 1, 0, 4, 3], [2, 1, 4, 3, 0], [1, 2, 4, 0, 3]],
    [[2, 0, -1, -1, -1], [2, 0, 1, 4, 3], [1, 2, 0, 4, 3], [2, 1, 0, 4, 3], [2, 1, 3, 4, 0], [2, 4, 1, 0, 3]],
    [[0, 2, -1, -1, -1], [0, 2, 1, 3, 4], [1, 2, 3, 0, 4], [2, 0, 1, 3, 4], [2, 1, 3, 0, 4], [2, 0, 4, 3, 1]],
    [[0, 2, -1, -1, -1], [0, 2, 4, 1, 3], [1, 4, 2, 0, 3], [4, 2, 0, 1, 3], [2, 0, 1, 4, 3], [4, 2, 1, 0, 3]],
];

const SVQ3_DCT_TABLES_RUN: [[u8; 16]; 2] = [
    [0, 0, 1, 2, 0, 3, 4, 5, 0, 1, 2, 6, 7, 8, 9, 0],
    [0, 0, 1, 0, 2, 0, 0, 0, 3, 4, 1, 1, 0, 0, 0, 0],
];
const SVQ3_DCT_TABLES_LEVEL: [[u8; 16]; 2] = [
    [0, 1, 1, 1, 2, 1, 1, 1, 3, 2, 2, 1, 1, 1, 1, 4],
    [0, 1, 1, 2, 1, 3, 4, 5, 1, 1, 2, 3, 6, 7, 8, 9],
];

const SVQ3_DEQUANT_COEFF: [u32; 32] = [
    3881, 4351, 4890, 5481, 6154, 6914, 7761, 8718, 9781, 10987, 12339, 13828, 15523, 17435,
    19561, 21873, 24552, 27656, 30847, 34870, 38807, 43747, 49103, 54683, 61694, 68745, 77615,
    89113, 100253, 109366, 126635, 141533,
];

const DEQUANT4_COEFF_INIT: [[u8; 3]; 6] = [
    [10, 13, 16],
    [11, 14, 18],
    [13, 16, 20],
    [14, 18, 23],
    [16, 20, 25],
    [18, 23, 29],
];

const GOLOMB_TO_PICT_TYPE: [i32; 5] = [
    picture_type::P,
    picture_type::B,
    picture_type::I,
    picture_type::SP,
    picture_type::SI,
];

const GOLOMB_TO_INTRA4X4_CBP: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26,
    28, 35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

const GOLOMB_TO_INTER_CBP: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33,
    34, 36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

const I_MB_TYPE_PRED_MODE: [i32; 26] = [
    -1, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0, 3, -1,
];
const I_MB_TYPE_CBP: [i32; 26] = [
    -1, 0, 0, 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 15, 15, 15, 15, 31, 31, 31, 31, 47, 47, 47,
    47, -1,
];

const H264_CHROMA_QP0: [u8; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    25, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38,
    39, 39, 39, 39,
];

thread_local! {
    static SVQ3_DBG: std::cell::RefCell<(i32, i32, bool)> = const { std::cell::RefCell::new((0, 0, false)) };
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
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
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
// Bit reader (checked GetBitContext semantics)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct BitReader {
    data: Vec<u8>,
    index: i32,
    size_in_bits: i32,
}

impl BitReader {
    fn new(data: &[u8]) -> Self {
        Self {
            data: data.to_vec(),
            index: 0,
            size_in_bits: (data.len() as i64 * 8) as i32,
        }
    }

    fn new_bits(data: &[u8], size_in_bits: i32) -> Self {
        Self {
            data: data.to_vec(),
            index: 0,
            size_in_bits,
        }
    }

    #[inline]
    fn bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }

    #[inline]
    fn bits_count(&self) -> i32 {
        self.index
    }

    #[inline]
    fn skip_bits(&mut self, n: i32) {
        let hi = self.size_in_bits + 8 - self.index;
        let lo = -self.index;
        let n = n.clamp(lo, hi);
        self.index += n;
    }

    #[inline]
    fn skip_bits1(&mut self) {
        self.skip_bits(1);
    }

    #[inline]
    fn get_bit1(&mut self) -> u32 {
        let byte = (self.index >> 3) as usize;
        let shift = 7 - (self.index & 7);
        let v = if byte < self.data.len() {
            ((self.data[byte] >> shift) & 1) as u32
        } else {
            0
        };
        self.skip_bits(1);
        v
    }

    #[inline]
    fn get_bits(&mut self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.get_bit1();
        }
        v
    }

    #[inline]
    fn show_bits(&self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let mut v = 0u32;
        for k in 0..n {
            let idx = self.index + k;
            let byte = (idx >> 3) as usize;
            let shift = 7 - (idx & 7);
            let b = if byte < self.data.len() {
                ((self.data[byte] >> shift) & 1) as u32
            } else {
                0
            };
            v = (v << 1) | b;
        }
        v
    }

    #[inline]
    fn show_bits_long(&self, n: i32) -> u32 {
        self.show_bits(n)
    }

    #[inline]
    fn skip_bits_long(&mut self, n: i32) {
        self.skip_bits(n);
    }

    fn with_gb<R>(&mut self, f: impl FnOnce(&mut rustmpeg_bitstream::GetBitContext) -> R) -> R {
        let logical_len = (((self.size_in_bits + 7) / 8).max(0) as usize).min(self.data.len());
        let mut gb = rustmpeg_bitstream::GetBitContext::init_get_bits(&self.data[..logical_len]);
        gb.skip_bits_long(self.index);
        let r = f(&mut gb);
        self.index = gb.get_bits_count();
        r
    }

    fn ue_interleaved(&mut self) -> u32 {
        self.with_gb(get_interleaved_ue_golomb)
    }

    fn se_interleaved(&mut self) -> i32 {
        self.with_gb(get_interleaved_se_golomb)
    }
}

fn skip_1stop_8data_bits(gb: &mut BitReader) -> i32 {
    if gb.bits_left() <= 0 {
        return AVERROR_INVALIDDATA;
    }
    while gb.get_bit1() != 0 {
        gb.skip_bits(8);
        if gb.bits_left() <= 0 {
            return AVERROR_INVALIDDATA;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// H.264 prediction helpers (8-bit)
// ---------------------------------------------------------------------------

fn pred_get(d: &[u8], off: usize, stride: usize, x: isize, y: isize) -> i32 {
    let idx = off as isize + y * stride as isize + x;
    if idx < 0 {
        0
    } else {
        d.get(idx as usize).copied().unwrap_or(0) as i32
    }
}

fn pred_put(d: &mut [u8], off: usize, stride: usize, x: usize, y: usize, v: i32) {
    let idx = off + y * stride + x;
    if let Some(slot) = d.get_mut(idx) {
        *slot = clip_uint8(v);
    }
}

fn svq3_pred4x4(dst: &mut [u8], off: usize, stride: usize, mode: usize, tr: [u8; 4]) {
    let t = [pred_get(dst, off, stride, 0, -1), pred_get(dst, off, stride, 1, -1), pred_get(dst, off, stride, 2, -1), pred_get(dst, off, stride, 3, -1)];
    let l = [pred_get(dst, off, stride, -1, 0), pred_get(dst, off, stride, -1, 1), pred_get(dst, off, stride, -1, 2), pred_get(dst, off, stride, -1, 3)];
    let lt = pred_get(dst, off, stride, -1, -1);
    let t4 = tr[0] as i32;
    let t5 = tr[1] as i32;
    let t6 = tr[2] as i32;
    let t7 = tr[3] as i32;
    match mode {
        0 => {
            for y in 0..4 {
                for x in 0..4 {
                    pred_put(dst, off, stride, x, y, t[x]);
                }
            }
        }
        1 => {
            for y in 0..4 {
                for x in 0..4 {
                    pred_put(dst, off, stride, x, y, l[y]);
                }
            }
        }
        2 => {
            let dc = (t[0] + t[1] + t[2] + t[3] + l[0] + l[1] + l[2] + l[3] + 4) >> 3;
            for y in 0..4 {
                for x in 0..4 {
                    pred_put(dst, off, stride, x, y, dc);
                }
            }
        }
        3 => {
            // SVQ3-specific diagonal down-left (h264pred.c pred4x4_down_left_svq3_c)
            let v1 = (l[1] + t[1]) >> 1;
            let v2 = (l[2] + t[2]) >> 1;
            let v3 = (l[3] + t[3]) >> 1;
            pred_put(dst, off, stride, 0, 0, v1);
            pred_put(dst, off, stride, 1, 0, v2);
            pred_put(dst, off, stride, 0, 1, v2);
            pred_put(dst, off, stride, 2, 0, v3);
            pred_put(dst, off, stride, 1, 1, v3);
            pred_put(dst, off, stride, 0, 2, v3);
            pred_put(dst, off, stride, 3, 0, v3);
            pred_put(dst, off, stride, 2, 1, v3);
            pred_put(dst, off, stride, 1, 2, v3);
            pred_put(dst, off, stride, 0, 3, v3);
            pred_put(dst, off, stride, 3, 1, v3);
            pred_put(dst, off, stride, 2, 2, v3);
            pred_put(dst, off, stride, 1, 3, v3);
            pred_put(dst, off, stride, 3, 2, v3);
            pred_put(dst, off, stride, 2, 3, v3);
            pred_put(dst, off, stride, 3, 3, v3);
        }
        4 => {
            pred_put(dst, off, stride, 0, 3, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            pred_put(dst, off, stride, 0, 2, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            pred_put(dst, off, stride, 1, 3, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            pred_put(dst, off, stride, 0, 1, (l[1] + 2 * l[0] + lt + 2) >> 2);
            pred_put(dst, off, stride, 1, 2, (l[1] + 2 * l[0] + lt + 2) >> 2);
            pred_put(dst, off, stride, 2, 3, (l[1] + 2 * l[0] + lt + 2) >> 2);
            pred_put(dst, off, stride, 0, 0, (l[0] + 2 * lt + t[0] + 2) >> 2);
            pred_put(dst, off, stride, 1, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
            pred_put(dst, off, stride, 2, 2, (l[0] + 2 * lt + t[0] + 2) >> 2);
            pred_put(dst, off, stride, 3, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
            pred_put(dst, off, stride, 1, 0, (lt + 2 * t[0] + t[1] + 2) >> 2);
            pred_put(dst, off, stride, 2, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
            pred_put(dst, off, stride, 3, 2, (lt + 2 * t[0] + t[1] + 2) >> 2);
            pred_put(dst, off, stride, 2, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            pred_put(dst, off, stride, 3, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            pred_put(dst, off, stride, 3, 0, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
        }
        5 => {
            pred_put(dst, off, stride, 0, 0, (lt + t[0] + 1) >> 1);
            pred_put(dst, off, stride, 1, 2, (lt + t[0] + 1) >> 1);
            pred_put(dst, off, stride, 1, 0, (t[0] + t[1] + 1) >> 1);
            pred_put(dst, off, stride, 2, 2, (t[0] + t[1] + 1) >> 1);
            pred_put(dst, off, stride, 2, 0, (t[1] + t[2] + 1) >> 1);
            pred_put(dst, off, stride, 3, 2, (t[1] + t[2] + 1) >> 1);
            pred_put(dst, off, stride, 3, 0, (t[2] + t[3] + 1) >> 1);
            pred_put(dst, off, stride, 0, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
            pred_put(dst, off, stride, 1, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
            pred_put(dst, off, stride, 1, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
            pred_put(dst, off, stride, 2, 3, (lt + 2 * t[0] + t[1] + 2) >> 2);
            pred_put(dst, off, stride, 2, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            pred_put(dst, off, stride, 3, 3, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            pred_put(dst, off, stride, 3, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            pred_put(dst, off, stride, 0, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
            pred_put(dst, off, stride, 0, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
        }
        6 => {
            pred_put(dst, off, stride, 0, 0, (lt + l[0] + 1) >> 1);
            pred_put(dst, off, stride, 2, 1, (lt + l[0] + 1) >> 1);
            pred_put(dst, off, stride, 1, 0, (l[0] + 2 * lt + t[0] + 2) >> 2);
            pred_put(dst, off, stride, 3, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
            pred_put(dst, off, stride, 2, 0, (lt + 2 * t[0] + t[1] + 2) >> 2);
            pred_put(dst, off, stride, 3, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            pred_put(dst, off, stride, 0, 1, (l[0] + l[1] + 1) >> 1);
            pred_put(dst, off, stride, 2, 2, (l[0] + l[1] + 1) >> 1);
            pred_put(dst, off, stride, 1, 1, (lt + 2 * l[0] + l[1] + 2) >> 2);
            pred_put(dst, off, stride, 3, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
            pred_put(dst, off, stride, 0, 2, (l[1] + l[2] + 1) >> 1);
            pred_put(dst, off, stride, 2, 3, (l[1] + l[2] + 1) >> 1);
            pred_put(dst, off, stride, 1, 2, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            pred_put(dst, off, stride, 3, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            pred_put(dst, off, stride, 0, 3, (l[2] + l[3] + 1) >> 1);
            pred_put(dst, off, stride, 1, 3, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
        }
        7 => {
            pred_put(dst, off, stride, 0, 0, (t[0] + t[1] + 1) >> 1);
            pred_put(dst, off, stride, 1, 0, (t[1] + t[2] + 1) >> 1);
            pred_put(dst, off, stride, 0, 2, (t[1] + t[2] + 1) >> 1);
            pred_put(dst, off, stride, 2, 0, (t[2] + t[3] + 1) >> 1);
            pred_put(dst, off, stride, 1, 2, (t[2] + t[3] + 1) >> 1);
            pred_put(dst, off, stride, 3, 0, (t[3] + t4 + 1) >> 1);
            pred_put(dst, off, stride, 2, 2, (t[3] + t4 + 1) >> 1);
            pred_put(dst, off, stride, 3, 2, (t4 + t5 + 1) >> 1);
            pred_put(dst, off, stride, 0, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            pred_put(dst, off, stride, 1, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            pred_put(dst, off, stride, 0, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            pred_put(dst, off, stride, 2, 1, (t[2] + 2 * t[3] + t4 + 2) >> 2);
            pred_put(dst, off, stride, 1, 3, (t[2] + 2 * t[3] + t4 + 2) >> 2);
            pred_put(dst, off, stride, 3, 1, (t[3] + 2 * t4 + t5 + 2) >> 2);
            pred_put(dst, off, stride, 2, 3, (t[3] + 2 * t4 + t5 + 2) >> 2);
            pred_put(dst, off, stride, 3, 3, (t4 + 2 * t5 + t6 + 2) >> 2);
        }
        8 => {
            pred_put(dst, off, stride, 0, 0, (l[0] + l[1] + 1) >> 1);
            pred_put(dst, off, stride, 1, 0, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            pred_put(dst, off, stride, 2, 0, (l[1] + l[2] + 1) >> 1);
            pred_put(dst, off, stride, 0, 1, (l[1] + l[2] + 1) >> 1);
            pred_put(dst, off, stride, 3, 0, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            pred_put(dst, off, stride, 1, 1, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            pred_put(dst, off, stride, 2, 1, (l[2] + l[3] + 1) >> 1);
            pred_put(dst, off, stride, 0, 2, (l[2] + l[3] + 1) >> 1);
            pred_put(dst, off, stride, 3, 1, (l[2] + 2 * l[3] + l[3] + 2) >> 2);
            pred_put(dst, off, stride, 1, 2, (l[2] + 2 * l[3] + l[3] + 2) >> 2);
            pred_put(dst, off, stride, 1, 3, l[3]);
            pred_put(dst, off, stride, 0, 3, l[3]);
            pred_put(dst, off, stride, 2, 2, l[3]);
            pred_put(dst, off, stride, 2, 3, l[3]);
            pred_put(dst, off, stride, 3, 3, l[3]);
            pred_put(dst, off, stride, 3, 2, l[3]);
        }
        9 => {
            let dc = (l[0] + l[1] + l[2] + l[3] + 2) >> 2;
            for y in 0..4 {
                for x in 0..4 {
                    pred_put(dst, off, stride, x, y, dc);
                }
            }
        }
        10 => {
            let dc = (t[0] + t[1] + t[2] + t[3] + 2) >> 2;
            for y in 0..4 {
                for x in 0..4 {
                    pred_put(dst, off, stride, x, y, dc);
                }
            }
        }
        _ => {
            for y in 0..4 {
                for x in 0..4 {
                    pred_put(dst, off, stride, x, y, 128);
                }
            }
        }
    }
}

fn svq3_pred16x16(dst: &mut [u8], off: usize, stride: usize, mode: usize) {
    match mode {
        0 => {
            let mut dc = 0i32;
            for i in 0..16 {
                dc += pred_get(dst, off, stride, -1, i as isize) + pred_get(dst, off, stride, i as isize, -1);
            }
            let dc = (dc + 16) >> 5;
            for y in 0..16 {
                for x in 0..16 {
                    pred_put(dst, off, stride, x, y, dc);
                }
            }
        }
        1 => {
            for y in 0..16 {
                let v = pred_get(dst, off, stride, -1, y as isize);
                for x in 0..16 {
                    pred_put(dst, off, stride, x, y, v);
                }
            }
        }
        2 => {
            for y in 0..16 {
                for x in 0..16 {
                    pred_put(dst, off, stride, x, y, pred_get(dst, off, stride, x as isize, -1));
                }
            }
        }
        3 => {
            // SVQ3 plane prediction (pred16x16_plane_svq3_c)
            let mut h = pred_get(dst, off, stride, 8, -1) - pred_get(dst, off, stride, 6, -1);
            let mut v = pred_get(dst, off, stride, -1, 8) - pred_get(dst, off, stride, -1, 6);
            for k in 2..=8i32 {
                h += k * (pred_get(dst, off, stride, (7 + k) as isize, -1) - pred_get(dst, off, stride, (7 - k) as isize, -1));
                v += k * (pred_get(dst, off, stride, -1, (7 + k) as isize) - pred_get(dst, off, stride, -1, (7 - k) as isize));
            }
            h = (5 * (h / 4)) / 16;
            v = (5 * (v / 4)) / 16;
            std::mem::swap(&mut h, &mut v);
            let a = 16 * (pred_get(dst, off, stride, -1, 15) + pred_get(dst, off, stride, 15, -1) + 1) - 7 * (v + h);
            let mut a = a;
            for y in 0..16 {
                let mut b = a;
                a += v;
                for x in 0..16 {
                    pred_put(dst, off, stride, x, y, b >> 5);
                    b += h;
                }
            }
        }
        4 => {
            let mut dc = 0i32;
            for i in 0..16 {
                dc += pred_get(dst, off, stride, -1, i as isize);
            }
            let dc = (dc + 8) >> 4;
            for y in 0..16 {
                for x in 0..16 {
                    pred_put(dst, off, stride, x, y, dc);
                }
            }
        }
        5 => {
            let mut dc = 0i32;
            for i in 0..16 {
                dc += pred_get(dst, off, stride, i as isize, -1);
            }
            let dc = (dc + 8) >> 4;
            for y in 0..16 {
                for x in 0..16 {
                    pred_put(dst, off, stride, x, y, dc);
                }
            }
        }
        _ => {
            for y in 0..16 {
                for x in 0..16 {
                    pred_put(dst, off, stride, x, y, 128);
                }
            }
        }
    }
}

fn svq3_pred8x8(dst: &mut [u8], off: usize, stride: usize, mode_in: usize) {
    let mode = if mode_in > 10 { 6 } else { mode_in };
    match mode {
        0 => {
            let mut dc0 = 0;
            let mut dc1 = 0;
            let mut dc2 = 0;
            for i in 0..4 {
                dc0 += pred_get(dst, off, stride, -1, i) + pred_get(dst, off, stride, i as isize, -1);
                dc1 += pred_get(dst, off, stride, 4 + i as isize, -1);
                dc2 += pred_get(dst, off, stride, -1, (i + 4) as isize);
            }
            let dc0 = (dc0 + 4) >> 3;
            let dc1s = (dc1 + 2) >> 2;
            let dc2s = (dc2 + 2) >> 2;
            let dc3 = (dc1 + dc2 + 4) >> 3;
            for y in 0..4 {
                for x in 0..4 {
                    pred_put(dst, off, stride, x, y, dc0);
                    pred_put(dst, off, stride, x + 4, y, dc1s);
                    pred_put(dst, off, stride, x, y + 4, dc2s);
                    pred_put(dst, off, stride, x + 4, y + 4, dc3);
                }
            }
        }
        1 => {
            for y in 0..8 {
                let v = pred_get(dst, off, stride, -1, y as isize);
                for x in 0..8 {
                    pred_put(dst, off, stride, x, y, v);
                }
            }
        }
        2 => {
            for y in 0..8 {
                for x in 0..8 {
                    pred_put(dst, off, stride, x, y, pred_get(dst, off, stride, x as isize, -1));
                }
            }
        }
        3 => {
            let mut h = pred_get(dst, off, stride, 4, -1) - pred_get(dst, off, stride, 2, -1);
            let mut v = pred_get(dst, off, stride, -1, 4) - pred_get(dst, off, stride, -1, 2);
            for k in 2..=4i32 {
                h += k * (pred_get(dst, off, stride, (3 + k) as isize, -1) - pred_get(dst, off, stride, (3 - k) as isize, -1));
                v += k * (pred_get(dst, off, stride, -1, (3 + k) as isize) - pred_get(dst, off, stride, -1, (3 - k) as isize));
            }
            h = (17 * h + 16) >> 5;
            v = (17 * v + 16) >> 5;
            let a = 16 * (pred_get(dst, off, stride, -1, 7) + pred_get(dst, off, stride, 7, -1) + 1) - 3 * (v + h);
            let mut a = a;
            for y in 0..8 {
                let mut b = a;
                a += v;
                for x in 0..8 {
                    pred_put(dst, off, stride, x, y, b >> 5);
                    b += h;
                }
            }
        }
        4 => {
            let dc0: i32 = (0..4).map(|i| pred_get(dst, off, stride, -1, i)).sum();
            let dc2: i32 = (4..8).map(|i| pred_get(dst, off, stride, -1, i)).sum();
            let dc0 = (dc0 + 2) >> 2;
            let dc2 = (dc2 + 2) >> 2;
            for y in 0..4 {
                for x in 0..8 {
                    pred_put(dst, off, stride, x, y, dc0);
                }
            }
            for y in 4..8 {
                for x in 0..8 {
                    pred_put(dst, off, stride, x, y, dc2);
                }
            }
        }
        5 => {
            let dc0: i32 = (0..4).map(|i| pred_get(dst, off, stride, i, -1)).sum();
            let dc1: i32 = (4..8).map(|i| pred_get(dst, off, stride, i, -1)).sum();
            let dc0 = (dc0 + 2) >> 2;
            let dc1 = (dc1 + 2) >> 2;
            for y in 0..8 {
                for x in 0..4 {
                    pred_put(dst, off, stride, x, y, dc0);
                }
                for x in 4..8 {
                    pred_put(dst, off, stride, x, y, dc1);
                }
            }
        }
        6 => {
            for y in 0..8 {
                for x in 0..8 {
                    pred_put(dst, off, stride, x, y, 128);
                }
            }
        }
        7 => {
            svq3_pred8x8(dst, off, stride, 5);
            svq3_pred4x4(dst, off, stride, 2, [0; 4]);
        }
        8 => {
            svq3_pred8x8(dst, off, stride, 0);
            svq3_pred4x4(dst, off, stride, 10, [0; 4]);
        }
        9 => {
            svq3_pred8x8(dst, off, stride, 4);
            svq3_pred4x4(dst, off + 4 * stride, stride, 11, [0; 4]);
            svq3_pred4x4(dst, off + 4 * stride + 4, stride, 11, [0; 4]);
        }
        _ => {
            svq3_pred8x8(dst, off, stride, 4);
            svq3_pred4x4(dst, off, stride, 11, [0; 4]);
            svq3_pred4x4(dst, off + 4, stride, 11, [0; 4]);
        }
    }
}

// ---------------------------------------------------------------------------
// IDCT helpers (svq3.c)
// ---------------------------------------------------------------------------

fn svq3_luma_dc_dequant_idct(output: &mut [i16], input: &[i16], qp: i32) {
    let qmul = SVQ3_DEQUANT_COEFF[qp.clamp(0, 31) as usize];
    let x_offset = [0usize, 16, 64, 80];
    let mut temp = [0i32; 16];
    for i in 0..4 {
        let z0 = 13 * (input[4 * i] as i32 + input[4 * i + 2] as i32);
        let z1 = 13 * (input[4 * i] as i32 - input[4 * i + 2] as i32);
        let z2 = 7 * input[4 * i + 1] as i32 - 17 * input[4 * i + 3] as i32;
        let z3 = 17 * input[4 * i + 1] as i32 + 7 * input[4 * i + 3] as i32;
        temp[4 * i] = z0 + z3;
        temp[4 * i + 1] = z1 + z2;
        temp[4 * i + 2] = z1 - z2;
        temp[4 * i + 3] = z0 - z3;
    }
    for i in 0..4 {
        let offset = x_offset[i];
        let z0 = 13 * (temp[0 + i] + temp[8 + i]);
        let z1 = 13 * (temp[0 + i] - temp[8 + i]);
        let z2 = 7 * temp[4 + i] - 17 * temp[12 + i];
        let z3 = 17 * temp[4 + i] + 7 * temp[12 + i];
        let v0 = (((z0 + z3) as u32).wrapping_mul(qmul).wrapping_add(0x80000) as i32) >> 20;
        let v1 = (((z1 + z2) as u32).wrapping_mul(qmul).wrapping_add(0x80000) as i32) >> 20;
        let v2 = (((z1 - z2) as u32).wrapping_mul(qmul).wrapping_add(0x80000) as i32) >> 20;
        let v3 = (((z0 - z3) as u32).wrapping_mul(qmul).wrapping_add(0x80000) as i32) >> 20;
        if let Some(p) = output.get_mut(offset) {
            *p = v0 as i16;
        }
        if let Some(p) = output.get_mut(32 + offset) {
            *p = v1 as i16;
        }
        if let Some(p) = output.get_mut(128 + offset) {
            *p = v2 as i16;
        }
        if let Some(p) = output.get_mut(160 + offset) {
            *p = v3 as i16;
        }
    }
}

fn svq3_add_idct_c(
    dst: &mut [u8],
    dst_off: i64,
    block: &mut [i16],
    stride: i32,
    qp: i32,
    dc: i32,
) {
    let qmul = SVQ3_DEQUANT_COEFF[qp.clamp(0, 31) as usize];
    let mut dc = dc;
    if dc != 0 {
        dc = 13 * 13 * (if dc == 1 {
            (1538i32).wrapping_mul(block[0] as i32)
        } else {
            (qmul as i32) * ((block[0] as i32) >> 3) / 2
        });
        block[0] = 0;
    }
    for i in 0..4 {
        let b0 = block[0 + 4 * i] as i32;
        let b1 = block[1 + 4 * i] as i32;
        let b2 = block[2 + 4 * i] as i32;
        let b3 = block[3 + 4 * i] as i32;
        let z0 = 13 * (b0 + b2);
        let z1 = 13 * (b0 - b2);
        let z2 = 7 * b1 - 17 * b3;
        let z3 = 17 * b1 + 7 * b3;
        block[0 + 4 * i] = (z0 + z3) as i16;
        block[1 + 4 * i] = (z1 + z2) as i16;
        block[2 + 4 * i] = (z1 - z2) as i16;
        block[3 + 4 * i] = (z0 - z3) as i16;
    }
    for i in 0..4 {
        let b0 = block[i + 0] as i32;
        let b1 = block[i + 4] as i32;
        let b2 = block[i + 8] as i32;
        let b3 = block[i + 12] as i32;
        let z0 = (13 * (b0 + b2)) as u32;
        let z1 = (13 * (b0 - b2)) as u32;
        let z2 = (7 * b1 - 17 * b3) as u32;
        let z3 = (17 * b1 + 7 * b3) as u32;
        let rr = (dc as u32).wrapping_add(0x80000);
        let a0 = (z0.wrapping_add(z3).wrapping_mul(qmul).wrapping_add(rr) as i32) >> 20;
        let a1 = (z1.wrapping_add(z2).wrapping_mul(qmul).wrapping_add(rr) as i32) >> 20;
        let a2 = (z1.wrapping_sub(z2).wrapping_mul(qmul).wrapping_add(rr) as i32) >> 20;
        let a3 = (z0.wrapping_sub(z3).wrapping_mul(qmul).wrapping_add(rr) as i32) >> 20;
        let base = dst_off + i as i64;
        let st = stride as i64;
        let d0 = get_u8(dst, base) as i32 + a0;
        set_u8(dst, base, clip_uint8(d0));
        let d1 = get_u8(dst, base + st) as i32 + a1;
        set_u8(dst, base + st, clip_uint8(d1));
        let d2 = get_u8(dst, base + 2 * st) as i32 + a2;
        set_u8(dst, base + 2 * st, clip_uint8(d2));
        let d3 = get_u8(dst, base + 3 * st) as i32 + a3;
        set_u8(dst, base + 3 * st, clip_uint8(d3));
    }
    for x in block.iter_mut().take(16) {
        *x = 0;
    }
}

fn svq3_chroma_dc_dequant_idct(block: &mut [i16], base: usize, qmul: i32) {
    let a0 = block.get(base).copied().unwrap_or(0) as u32;
    let b0 = block.get(base + 16).copied().unwrap_or(0) as u32;
    let c0 = block.get(base + 32).copied().unwrap_or(0) as u32;
    let d0 = block.get(base + 48).copied().unwrap_or(0) as u32;
    let q = qmul as u32;
    let e = a0.wrapping_sub(b0);
    let a = a0.wrapping_add(b0);
    let b = c0.wrapping_sub(d0);
    let c = c0.wrapping_add(d0);
    let ops = [
        (a.wrapping_add(c)),
        (e.wrapping_add(b)),
        (a.wrapping_sub(c)),
        (e.wrapping_sub(b)),
    ];
    for (k, val) in ops.iter().enumerate() {
        let idx = base + k * 16;
        if let Some(p) = block.get_mut(idx) {
            *p = (((*val).wrapping_mul(q)) as i32 >> 7) as i16;
        }
    }
}

// ---------------------------------------------------------------------------
// Motion compensation (hpel / tpel / videodsp emulated_edge_mc)
// ---------------------------------------------------------------------------

fn h264_hpel(
    dst: &mut [u8],
    dst_off: i64,
    src: &[u8],
    src_off: i64,
    dst_stride: i32,
    src_stride: i32,
    width: i32,
    height: i32,
    dxy: usize,
    avg: bool,
) {
    let xh = (dxy & 1) as i32;
    let yh = ((dxy >> 1) & 1) as i32;
    for yy in 0..height {
        for xx in 0..width {
            let p = src_off + (yy as i64) * src_stride as i64 + xx as i64;
            let v: i32 = match (xh, yh) {
                (0, 0) => get_u8(src, p) as i32,
                (1, 0) => (get_u8(src, p) as i32 + get_u8(src, p + 1) as i32 + 1) >> 1,
                (0, 1) => {
                    (get_u8(src, p) as i32 + get_u8(src, p + src_stride as i64) as i32 + 1)
                        >> 1
                }
                _ => {
                    (get_u8(src, p) as i32
                        + get_u8(src, p + 1) as i32
                        + get_u8(src, p + src_stride as i64) as i32
                        + get_u8(src, p + src_stride as i64 + 1) as i32
                        + 2)
                        >> 2
                }
            };
            let doff = dst_off + (yy as i64) * dst_stride as i64 + xx as i64;
            if avg {
                let d = get_u8(dst, doff) as i32;
                set_u8(dst, doff, ((d + v + 1) >> 1) as u8);
            } else {
                set_u8(dst, doff, v as u8);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn h264_tpel(
    dst: &mut [u8],
    dst_off: i64,
    src: &[u8],
    src_off: i64,
    dst_stride: i32,
    src_stride: i32,
    width: i32,
    height: i32,
    dxy: usize,
    avg: bool,
) {
    let xp = (dxy & 3) as usize;
    let yp = ((dxy >> 2) & 3) as usize;
    for yy in 0..height {
        for xx in 0..width {
            let p = src_off + (yy as i64) * src_stride as i64 + xx as i64;
            let s = |dx: i64, dy: i64| -> i32 { get_u8(src, p + dx + dy * src_stride as i64) as i32 };
            let v: i32 = match (xp, yp) {
                (0, 0) => s(0, 0),
                (1, 0) => ((2 * s(0, 0) + s(1, 0) + 1) * 683) >> 11,
                (2, 0) => ((s(0, 0) + 2 * s(1, 0) + 1) * 683) >> 11,
                (0, 1) => ((2 * s(0, 0) + s(0, 1) + 1) * 683) >> 11,
                (1, 1) => {
                    ((4 * s(0, 0) + 3 * s(1, 0) + 3 * s(0, 1) + 2 * s(1, 1) + 6) * 2731) >> 15
                }
                (2, 1) => {
                    ((3 * s(0, 0) + 4 * s(1, 0) + 2 * s(0, 1) + 3 * s(1, 1) + 6) * 2731) >> 15
                }
                (0, 2) => ((s(0, 0) + 2 * s(0, 1) + 1) * 683) >> 11,
                (1, 2) => {
                    ((3 * s(0, 0) + 2 * s(1, 0) + 4 * s(0, 1) + 3 * s(1, 1) + 6) * 2731) >> 15
                }
                _ => {
                    ((2 * s(0, 0) + 3 * s(1, 0) + 3 * s(0, 1) + 4 * s(1, 1) + 6) * 2731) >> 15
                }
            };
            let doff = dst_off + (yy as i64) * dst_stride as i64 + xx as i64;
            if avg {
                let d = get_u8(dst, doff) as i32;
                set_u8(dst, doff, ((d + v + 1) >> 1) as u8);
            } else {
                set_u8(dst, doff, v as u8);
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
            set_u8(dst, dst_off + (y as i64) * (dst_linesize as i64) + x as i64, v);
        }
    }
}

// ---------------------------------------------------------------------------
// SVQ3 tables from h264data.c / h264pred.c
// ---------------------------------------------------------------------------

fn ff_h264_check_intra4x4_pred_mode(
    cache: &mut [i8; 40],
    top_samples_available: u32,
    left_samples_available: u32,
) -> Result<(), i32> {
    const TOP: [i8; 12] = [-1, 0, LEFT_DC_PRED as i8, -1, -1, -1, -1, -1, 0, 0, 0, 0];
    const LEFT: [i8; 12] = [0, -1, TOP_DC_PRED as i8, 0, -1, -1, -1, 0, -1, DC_128_PRED as i8, 0, 0];
    if (top_samples_available & 0x8000) == 0 {
        for i in 0..4 {
            let m = cache[SCAN8[0] as usize + i];
            if m < 0 || m as usize >= TOP.len() {
                // C would index out of bounds; mismatch is reported.
                return Err(AVERROR_INVALIDDATA);
            }
            let status = TOP[m as usize];
            if status < 0 {
                return Err(AVERROR_INVALIDDATA);
            } else if status != 0 {
                cache[SCAN8[0] as usize + i] = status;
            }
        }
    }
    if (left_samples_available & 0x8888) != 0x8888 {
        let mask = [0x8000u32, 0x2000, 0x80, 0x20];
        for i in 0..4 {
            if (left_samples_available & mask[i]) == 0 {
                let m = cache[SCAN8[0] as usize + 8 * i];
                if m < 0 || m as usize >= LEFT.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let status = LEFT[m as usize];
                if status < 0 {
                    return Err(AVERROR_INVALIDDATA);
                } else if status != 0 {
                    cache[SCAN8[0] as usize + 8 * i] = status;
                }
            }
        }
    }
    Ok(())
}

fn ff_h264_check_intra_pred_mode(
    top_samples_available: u32,
    left_samples_available: u32,
    mode_in: i32,
    is_chroma: bool,
) -> i32 {
    const TOP: [i8; 4] = [4, 1, -1, -1];
    const LEFT: [i8; 5] = [5, -1, 2, -1, 6];
    let mut mode = mode_in;
    if (mode as u32) > 3 {
        return AVERROR_INVALIDDATA;
    }
    if (top_samples_available & 0x8000) == 0 {
        let m = TOP[mode as usize] as i32;
        if m < 0 {
            return AVERROR_INVALIDDATA;
        }
        mode = m;
    }
    if (left_samples_available & 0x8080) != 0x8080 {
        let m = LEFT[mode as usize] as i32;
        if m < 0 {
            return AVERROR_INVALIDDATA;
        }
        mode = m;
        if is_chroma && (left_samples_available & 0x8080) != 0 {
            mode = 7
                + if (left_samples_available & 0x8000) == 0 { 1 } else { 0 }
                + 2 * if mode == 6 { 1 } else { 0 };
        }
    }
    mode
}

// ---------------------------------------------------------------------------
// SVQ3 frame / context
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Svq3Frame {
    data: [Vec<u8>; 3],
    linesize: [i32; 3],
    key: bool,
    pict_type: i32,
    motion_val: [Vec<[i16; 2]>; 2],
    mb_type: Vec<i32>,
}

impl Svq3Frame {
    fn new(motion_len: usize, mb_len: usize) -> Self {
        Self {
            data: [Vec::new(), Vec::new(), Vec::new()],
            linesize: [0; 3],
            key: false,
            pict_type: 0,
            motion_val: [vec![[0i16; 2]; motion_len], vec![[0i16; 2]; motion_len]],
            mb_type: vec![0i32; mb_len],
        }
    }

    fn has_data(&self) -> bool {
        !self.data[0].is_empty()
    }

    fn unref_pixels(&mut self) {
        self.data = [Vec::new(), Vec::new(), Vec::new()];
        self.linesize = [0; 3];
        self.key = false;
        self.pict_type = 0;
    }
}

struct Svq3Context {
    frames: [Svq3Frame; 3],
    cur_pic: usize,
    last_pic: usize,
    next_pic: usize,

    gb: BitReader,
    gb_slice: BitReader,
    slice_buf: Vec<u8>,
    slice_buf_size: usize,

    halfpel_flag: i32,
    thirdpel_flag: i32,
    has_watermark: bool,
    watermark_key: u32,
    adaptive_quant: i32,
    h_edge_pos: i32,
    v_edge_pos: i32,
    slice_num: i32,
    qscale: i32,
    cbp: i32,
    frame_num: i32,
    frame_num_offset: i32,
    prev_frame_num_offset: i32,
    prev_frame_num: i32,
    pict_type: i32,
    slice_type: i32,
    low_delay: i32,

    mb_x: i32,
    mb_y: i32,
    mb_xy: i32,
    mb_width: i32,
    mb_height: i32,
    mb_stride: i32,
    mb_num: i32,
    b_stride: i32,

    width: i32,
    height: i32,

    mb2br_xy: Vec<i32>,
    chroma_pred_mode: i32,
    intra16x16_pred_mode: i32,
    intra4x4_pred_mode_cache: [i8; 40],
    intra4x4_pred_mode: Vec<i8>,
    top_samples_available: u32,
    left_samples_available: u32,
    edge_emu_buffer: Vec<u8>,

    mv_cache: [[[i16; 2]; 40]; 2],
    ref_cache: [[i8; 40]; 2],
    mb: [i16; 16 * 48 * 2],
    mb_luma_dc: [[i16; 32]; 3],
    non_zero_count_cache: [u8; 15 * 8],
    dequant4_coeff: [[u32; 16]; 52],
    block_offset: [i32; 2 * (16 * 3)],
}

impl Svq3Context {
    fn new() -> Self {
        Self {
            frames: [
                Svq3Frame::new(0, 0),
                Svq3Frame::new(0, 0),
                Svq3Frame::new(0, 0),
            ],
            cur_pic: 0,
            last_pic: 1,
            next_pic: 2,
            gb: BitReader::new(&[]),
            gb_slice: BitReader::new(&[]),
            slice_buf: Vec::new(),
            slice_buf_size: 0,
            halfpel_flag: 1,
            thirdpel_flag: 1,
            has_watermark: false,
            watermark_key: 0,
            adaptive_quant: 0,
            h_edge_pos: 0,
            v_edge_pos: 0,
            slice_num: 0,
            qscale: 0,
            cbp: 0,
            frame_num: 0,
            frame_num_offset: 0,
            prev_frame_num_offset: 0,
            prev_frame_num: 0,
            pict_type: 0,
            slice_type: 0,
            low_delay: 0,
            mb_x: 0,
            mb_y: 0,
            mb_xy: 0,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            mb_num: 0,
            b_stride: 0,
            width: 0,
            height: 0,
            mb2br_xy: Vec::new(),
            chroma_pred_mode: 0,
            intra16x16_pred_mode: 0,
            intra4x4_pred_mode_cache: [0; 40],
            intra4x4_pred_mode: Vec::new(),
            top_samples_available: 0,
            left_samples_available: 0,
            edge_emu_buffer: Vec::new(),
            mv_cache: [[[0; 2]; 40]; 2],
            ref_cache: [[0; 40]; 2],
            mb: [0; 16 * 48 * 2],
            mb_luma_dc: [[0; 32]; 3],
            non_zero_count_cache: [0; 15 * 8],
            dequant4_coeff: [[0; 16]; 52],
            block_offset: [0; 2 * (16 * 3)],
        }
    }

    fn init_dequant4_coeff_table(&mut self) {
        for q in 0..=51usize {
            let shift = (q / 6) as i32 + 2;
            let idx = q % 6;
            for x in 0..16usize {
                let dst = (x >> 2) | ((x << 2) & 0xF);
                self.dequant4_coeff[q][dst] = (DEQUANT4_COEFF_INIT[idx]
                    [(x & 1) + ((x >> 2) & 1)] as u32
                    * 16)
                    << shift;
            }
        }
    }

    fn parse_extradata(&mut self, extra: &[u8], seqh_offset: usize) -> Result<(), i32> {
        if seqh_offset + 8 > extra.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = u32::from_be_bytes([
            extra[seqh_offset + 4],
            extra[seqh_offset + 5],
            extra[seqh_offset + 6],
            extra[seqh_offset + 7],
        ]) as usize;
        if size > extra.len() - seqh_offset - 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let payload = &extra[seqh_offset + 8..seqh_offset + 8 + size];
        let mut gb = BitReader::new(payload);
        let frame_size_code = gb.get_bits(3);
        let (w, h) = match frame_size_code {
            0 => (160, 120),
            1 => (128, 96),
            2 => (176, 144),
            3 => (352, 288),
            4 => (704, 576),
            5 => (240, 180),
            6 => (320, 240),
            _ => (gb.get_bits(12) as i32, gb.get_bits(12) as i32),
        };
        if w <= 0 || h <= 0 || w > 65535 || h > 65535 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = w;
        self.height = h;
        self.halfpel_flag = gb.get_bit1() as i32;
        self.thirdpel_flag = gb.get_bit1() as i32;
        let _unk0 = gb.get_bit1();
        let _unk1 = gb.get_bit1();
        let _unk2 = gb.get_bit1();
        let _unk3 = gb.get_bit1();
        self.low_delay = gb.get_bit1() as i32;
        let _unk4 = gb.get_bit1();
        if skip_1stop_8data_bits(&mut gb) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.has_watermark = gb.get_bit1() != 0;
        if !self.has_watermark {
            return Ok(());
        }
        let watermark_width = gb.ue_interleaved();
        let watermark_height = gb.ue_interleaved();
        let _u1 = gb.ue_interleaved();
        let _u2 = gb.get_bits(8);
        let _u3 = gb.get_bits(2);
        let _u4 = gb.ue_interleaved();
        let buf_len = (watermark_width as u64) * (watermark_height as u64) * 4;
        let offset = ((gb.bits_count() + 7) >> 3) as usize;
        if watermark_height == 0
            || gb.bits_left() <= 0
            || (watermark_width as u64) * 4 > u32::MAX as u64 / watermark_height as u64
            || buf_len > (1u64 << 31)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if offset >= payload.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let dec = rustmpeg_bitstream::inflate_zlib(&payload[offset..])
            .map_err(|_| AVERROR_EXTERNAL)?;
        let crc = av_crc_with(AvCrcId::Crc16Ccitt, 0, &dec);
        let key16 = ((crc & 0xFFFF) as u16).swap_bytes() as u32;
        self.watermark_key = (key16 << 16) | key16;
        if std::env::var("SVQ3_DEBUG").is_ok() {
            eprintln!(
                "DBG extradata w={} h={} hp={} tp={} lowdelay={} wm={} key={:08x} dec_len={}",
                w, h, self.halfpel_flag, self.thirdpel_flag, self.low_delay, self.has_watermark,
                self.watermark_key, dec.len()
            );
        }
        Ok(())
    }

    fn finish_init(&mut self) -> Result<(), i32> {
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mb_width = (self.width + 15) / 16;
        self.mb_height = (self.height + 15) / 16;
        self.mb_stride = self.mb_width + 1;
        self.mb_num = self.mb_width * self.mb_height;
        self.b_stride = 4 * self.mb_width;
        self.h_edge_pos = self.mb_width * 16;
        self.v_edge_pos = self.mb_height * 16;
        let big_mb_num = (self.mb_stride * (self.mb_height + 2) + 1) as usize;
        let b4_stride = (self.mb_width * 4 + 1) as usize;
        let b4_array_size = b4_stride * self.mb_height as usize * 4;
        let motion_val_buf_size = b4_array_size + 4;
        for i in 0..NUM_PICS {
            self.frames[i].mb_type = vec![0i32; big_mb_num];
            self.frames[i].motion_val =
                [vec![[0i16; 2]; motion_val_buf_size], vec![[0i16; 2]; motion_val_buf_size]];
        }
        self.intra4x4_pred_mode = vec![0i8; (self.mb_stride * 2 * 8) as usize];
        self.mb2br_xy = vec![0i32; (self.mb_stride * (self.mb_height + 1)) as usize];
        for y in 0..self.mb_height {
            for x in 0..self.mb_width {
                let mb_xy = x + y * self.mb_stride;
                self.mb2br_xy[mb_xy as usize] = 8 * (mb_xy % (2 * self.mb_stride));
            }
        }
        self.init_dequant4_coeff_table();
        Ok(())
    }

    fn decode_slice_header(&mut self, gb: &mut BitReader) -> Result<(), i32> {
        if std::env::var("SVQ3_DEBUG").is_ok() {
            eprintln!("DBG slicehdr at mb_x={} mb_y={} mb_xy={} pic={}", self.mb_x, self.mb_y, self.mb_xy, self.pict_type);
        }
        let header = gb.get_bits(8);
        if ((header & 0x9F) != 1 && (header & 0x9F) != 2) || (header & 0x60) == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let length = ((header >> 5) & 3) as i32;
        let slice_length = gb.show_bits(8 * length) as i32;
        let slice_bits = slice_length * 8;
        let slice_bytes = slice_length + length - 1;
        gb.skip_bits(8);
        if slice_bytes < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.slice_buf_size = slice_bytes as usize;
        self.slice_buf.resize(self.slice_buf_size + 64, 0);
        if slice_bytes * 8 > gb.bits_left() {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..slice_bytes as usize {
            self.slice_buf[i] = gb.data.get((gb.index / 8) as usize + i).copied().unwrap_or(0);
        }
        if length > 0 {
            let sl = slice_length as usize;
            let n = (length - 1) as usize;
            for i in 0..n {
                let v = self.slice_buf.get(sl + i).copied().unwrap_or(0);
                if let Some(p) = self.slice_buf.get_mut(i) {
                    *p = v;
                }
            }
        }
        if self.watermark_key != 0 && self.slice_buf.len() >= 5 {
            let h = u32::from_le_bytes([
                self.slice_buf[1],
                self.slice_buf[2],
                self.slice_buf[3],
                self.slice_buf[4],
            ]) ^ self.watermark_key;
            self.slice_buf[1..5].copy_from_slice(&h.to_le_bytes());
        }
        self.gb_slice = BitReader::new_bits(&self.slice_buf, slice_bits);
        gb.skip_bits(slice_bytes * 8);

        let slice_id = self.gb_slice.ue_interleaved();
        if slice_id >= 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.slice_type = GOLOMB_TO_PICT_TYPE[slice_id as usize];

        if (header & 0x9F) == 2 {
            let i = if self.mb_num < 64 {
                6
            } else {
                1 + av_log2((self.mb_num - 1) as u32)
            };
            self.gb_slice.get_bits(i);
        } else if self.gb_slice.get_bit1() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.slice_num = self.gb_slice.get_bits(8) as i32;
        self.qscale = self.gb_slice.get_bits(5) as i32;
        self.adaptive_quant = self.gb_slice.get_bit1() as i32;
        self.gb_slice.skip_bits1();
        if self.has_watermark {
            self.gb_slice.skip_bits1();
        }
        self.gb_slice.skip_bits1();
        self.gb_slice.skip_bits(2);
        if skip_1stop_8data_bits(&mut self.gb_slice) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mb_xy = self.mb_xy;
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        if mb_x > 0 {
            let base = self.mb2br_xy[(mb_xy - 1) as usize] as usize;
            for k in 0..4usize {
                if let Some(p) = self.intra4x4_pred_mode.get_mut(base + 3 + k) {
                    *p = -1;
                }
            }
            let base = self.mb2br_xy[(mb_xy - mb_x) as usize] as usize;
            let n = (8 * mb_x) as usize;
            for k in 0..n {
                if let Some(p) = self.intra4x4_pred_mode.get_mut(base + k) {
                    *p = -1;
                }
            }
        }
        if mb_y > 0 {
            let base = self.mb2br_xy[(mb_xy - self.mb_stride) as usize] as usize;
            let n = (8 * (self.mb_width - mb_x)) as usize;
            for k in 0..n {
                if let Some(p) = self.intra4x4_pred_mode.get_mut(base + k) {
                    *p = -1;
                }
            }
            if mb_x > 0 {
                let idx = self.mb2br_xy[(mb_xy - self.mb_stride - 1) as usize] as usize + 3;
                if let Some(p) = self.intra4x4_pred_mode.get_mut(idx) {
                    *p = -1;
                }
            }
        }
        Ok(())
    }

    fn alloc_frame_for(&self) -> Svq3Frame {
        let w = self.h_edge_pos as usize;
        let h = self.v_edge_pos as usize;
        let cw = w / 2;
        let ch = h / 2;
        let mut f = Svq3Frame {
            data: [vec![0u8; w * h], vec![0u8; cw * ch], vec![0u8; cw * ch]],
            linesize: [w as i32, cw as i32, cw as i32],
            key: false,
            pict_type: 0,
            motion_val: [Vec::new(), Vec::new()],
            mb_type: Vec::new(),
        };
        f
    }

    fn get_buffer_for(&mut self, idx: usize) {
        let old_vals = [
            std::mem::take(&mut self.frames[idx].motion_val[0]),
            std::mem::take(&mut self.frames[idx].motion_val[1]),
        ];
        let old_mb = std::mem::take(&mut self.frames[idx].mb_type);
        let mut f = self.alloc_frame_for();
        f.motion_val = old_vals;
        f.mb_type = old_mb;
        self.frames[idx] = f;
        if self.edge_emu_buffer.is_empty() {
            let ls = self.frames[idx].linesize[0].max(1) as usize;
            self.edge_emu_buffer = vec![0u8; ls * 17];
        }
    }

    fn alloc_dummy_frame(&mut self, idx: usize) {
        self.frames[idx].unref_pixels();
        self.get_buffer_for(idx);
        let linesize = self.frames[idx].linesize[0] as usize;
        let h = self.height as usize;
        for y in 0..h {
            let start = y * linesize;
            if start + linesize <= self.frames[idx].data[0].len() {
                self.frames[idx].data[0][start..start + linesize].fill(0);
            }
        }
        let uvls = self.frames[idx].linesize[1] as usize;
        for y in 0..h / 2 {
            let start = y * uvls;
            if start + uvls <= self.frames[idx].data[1].len() {
                self.frames[idx].data[1][start..start + uvls].fill(0x80);
                self.frames[idx].data[2][start..start + uvls].fill(0x80);
            }
        }
    }

    fn pred_mv(
        &self,
        mx: &mut i32,
        my: &mut i32,
        n: usize,
        part_width: i32,
        list: usize,
        ref_: i32,
    ) {
        let index8 = SCAN8[n] as usize;
        let topright_ref = self.ref_cache[list][index8 - 8 + part_width as usize];
        let diagonal_ref: i32;
        let c_mv: [i16; 2];
        if topright_ref != PART_NOT_AVAILABLE {
            c_mv = self.mv_cache[list][index8 - 8 + part_width as usize];
            diagonal_ref = topright_ref as i32;
        } else {
            c_mv = self.mv_cache[list][index8 - 8 - 1];
            diagonal_ref = self.ref_cache[list][index8 - 8 - 1] as i32;
        }
        let top_ref = self.ref_cache[list][index8 - 8] as i32;
        let left_ref = self.ref_cache[list][index8 - 1] as i32;
        let a = self.mv_cache[list][index8 - 1];
        let b = self.mv_cache[list][index8 - 8];
        let match_count = (diagonal_ref == ref_) as i32
            + (top_ref == ref_) as i32
            + (left_ref == ref_) as i32;
        if std::env::var("SVQ3_DEBUG").is_ok() && n == 8 {
            eprintln!("PREDMV n=8 list={} ref={} A={:?} B={:?} C={:?} top_ref={} left_ref={} diag_ref={} mc={}", list, ref_, a, b, c_mv, top_ref, left_ref, diagonal_ref, match_count);
        }
        if match_count > 1 {
            *mx = mid_pred(a[0] as i32, b[0] as i32, c_mv[0] as i32);
            *my = mid_pred(a[1] as i32, b[1] as i32, c_mv[1] as i32);
        } else if match_count == 1 {
            if left_ref == ref_ {
                *mx = a[0] as i32;
                *my = a[1] as i32;
            } else if top_ref == ref_ {
                *mx = b[0] as i32;
                *my = b[1] as i32;
            } else {
                *mx = c_mv[0] as i32;
                *my = c_mv[1] as i32;
            }
        } else if top_ref == PART_NOT_AVAILABLE as i32
            && diagonal_ref == PART_NOT_AVAILABLE as i32
            && left_ref != PART_NOT_AVAILABLE as i32
        {
            *mx = a[0] as i32;
            *my = a[1] as i32;
        } else {
            *mx = mid_pred(a[0] as i32, b[0] as i32, c_mv[0] as i32);
            *my = mid_pred(a[1] as i32, b[1] as i32, c_mv[1] as i32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mc_dir(
        &mut self,
        size: i32,
        mode: i32,
        dir: i32,
        avg: bool,
    ) -> Result<(), i32> {
        let part_width = if (size & 5) == 4 { 4 } else { 16 >> (size & 1) };
        let part_height = 16 >> (((size + 1) as u32) / 3);
        let extra_width = if mode == PREDICT_MODE { -16 * 6 } else { 0 };
        let h_edge_pos = 6 * (self.h_edge_pos - part_width) - extra_width;
        let v_edge_pos = 6 * (self.v_edge_pos - part_height) - extra_width;
        let mut i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 16 {
                let b_xy = (4 * self.mb_x + (j >> 2))
                    + (4 * self.mb_y + (i >> 2)) * self.b_stride;
                let x = 16 * self.mb_x + j;
                let y = 16 * self.mb_y + i;
                let k = ((j >> 2) & 1) + ((i >> 1) & 2) + ((j >> 1) & 4) + (i & 8);
                let mut mx = 0;
                let mut my = 0;
                if mode != PREDICT_MODE {
                    self.pred_mv(&mut mx, &mut my, k as usize, part_width >> 2, dir as usize, 1);
                } else {
                    let next = self.frames[self.next_pic].motion_val[0]
                        .get(b_xy as usize)
                        .copied()
                        .unwrap_or([0, 0]);
                    if std::env::var("SVQ3_DEBUG").is_ok() && self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                        eprintln!("BDIRRAW k={} dir={} b_xy={} next={:?} next_pic={}", k, dir, b_xy, next, self.next_pic);
                    }
                    mx = next[0] as i32 * 2;
                    my = next[1] as i32 * 2;
                    let denom = self.prev_frame_num_offset;
                    if dir == 0 {
                        if denom != 0 {
                            mx = (mx * self.frame_num_offset / denom + 1) >> 1;
                            my = (my * self.frame_num_offset / denom + 1) >> 1;
                        } else {
                            mx = 0;
                            my = 0;
                        }
                    } else {
                        if denom != 0 {
                            mx = (mx * (self.frame_num_offset - self.prev_frame_num_offset)
                                / denom
                                + 1)
                                >> 1;
                            my = (my * (self.frame_num_offset - self.prev_frame_num_offset)
                                / denom
                                + 1)
                                >> 1;
                        } else {
                            mx = 0;
                            my = 0;
                        }
                    }
                }
                mx = av_clip(mx, extra_width - 6 * x, h_edge_pos - 6 * x);
                my = av_clip(my, extra_width - 6 * y, v_edge_pos - 6 * y);
                if std::env::var("SVQ3_DEBUG").is_ok() && self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                    eprintln!("BDIR k={} dir={} mode={} mx={} my={} x={} y={} fno={} pfno={}", k, dir, mode, mx, my, x, y, self.frame_num_offset, self.prev_frame_num_offset);
                }
                let mut dx = 0;
                let mut dy = 0;
                if mode != PREDICT_MODE {
                    let bp = self.gb_slice.bits_count();
                    let show = self.gb_slice.show_bits(32);
                    dy = self.gb_slice.se_interleaved();
                    let bp2 = self.gb_slice.bits_count();
                    dx = self.gb_slice.se_interleaved();
                    if std::env::var("SVQ3_DEBUG").is_ok() && self.slice_num == 3 {
                        eprintln!("  MV part k={} dir={} pred=({},{}) dx={} dy={} bitpos={} show32={:08x} bp2={}", k, dir, mx, my, dx, dy, bp, show, bp2);
                    }
                    if dx != dx as i16 as i32 || dy != dy as i16 as i32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                if mode == THIRDPEL_MODE {
                    let mut mx = ((mx + 1) >> 1) + dx;
                    let mut my = ((my + 1) >> 1) + dy;
                    let fx = ((mx as u32).wrapping_add(0x30000) / 3) as i32 - 0x10000;
                    let fy = ((my as u32).wrapping_add(0x30000) / 3) as i32 - 0x10000;
                    let dxy = ((mx - 3 * fx) + 4 * (my - 3 * fy)) as usize;
                    self.mc_dir_part(x, y, part_width, part_height, fx, fy, dxy, true, dir, avg);
                    mx += mx;
                    my += my;
                    self.finish_mv(
                        dir, b_xy, i, j, part_width, part_height, k, mode, mx, my,
                    );
                } else if mode == HALFPEL_MODE || mode == PREDICT_MODE {
                    let mut mx = ((mx as u32).wrapping_add(1).wrapping_add(0x30000) / 3)
                        .wrapping_add(dx as u32)
                        .wrapping_sub(0x10000) as i32;
                    let mut my = ((my as u32).wrapping_add(1).wrapping_add(0x30000) / 3)
                        .wrapping_add(dy as u32)
                        .wrapping_sub(0x10000) as i32;
                    let dxy = ((mx & 1) + 2 * (my & 1)) as usize;
                    self.mc_dir_part(
                        x,
                        y,
                        part_width,
                        part_height,
                        mx >> 1,
                        my >> 1,
                        dxy,
                        false,
                        dir,
                        avg,
                    );
                    mx = mx.wrapping_mul(3);
                    my = my.wrapping_mul(3);
                    self.finish_mv(
                        dir, b_xy, i, j, part_width, part_height, k, mode, mx, my,
                    );
                } else {
                    let mut mx = ((mx as u32).wrapping_add(3).wrapping_add(0x60000) / 6)
                        .wrapping_add(dx as u32)
                        .wrapping_sub(0x10000) as i32;
                    let mut my = ((my as u32).wrapping_add(3).wrapping_add(0x60000) / 6)
                        .wrapping_add(dy as u32)
                        .wrapping_sub(0x10000) as i32;
                    self.mc_dir_part(
                        x,
                        y,
                        part_width,
                        part_height,
                        mx,
                        my,
                        0,
                        false,
                        dir,
                        avg,
                    );
                    mx = mx.wrapping_mul(6);
                    my = my.wrapping_mul(6);
                    self.finish_mv(
                        dir, b_xy, i, j, part_width, part_height, k, mode, mx, my,
                    );
                }
                j += part_width;
            }
            i += part_height;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_mv(
        &mut self,
        dir: i32,
        b_xy: i32,
        i: i32,
        j: i32,
        part_width: i32,
        part_height: i32,
        k: i32,
        mode: i32,
        mx: i32,
        my: i32,
    ) {
        if mode != PREDICT_MODE {
            let mv = [mx as i16, my as i16];
            let s8 = SCAN8[k as usize] as usize;
            if part_height == 8 && i < 8 {
                self.mv_cache[dir as usize][s8 + 8] = mv;
                if part_width == 8 && j < 8 {
                    self.mv_cache[dir as usize][s8 + 9] = mv;
                }
            }
            if part_width == 8 && j < 8 {
                self.mv_cache[dir as usize][s8 + 1] = mv;
            }
            if part_width == 4 || part_height == 4 {
                self.mv_cache[dir as usize][s8] = mv;
            }
        }
        let cur = self.cur_pic;
        let pw = (part_width >> 2).max(1);
        let ph = (part_height >> 2).max(1);
        for yy in 0..ph {
            for xx in 0..pw {
                let idx = b_xy + xx + yy * self.b_stride;
                if idx >= 0 {
                    if let Some(slot) = self.frames[cur].motion_val[dir as usize].get_mut(idx as usize) {
                        *slot = [mx as i16, my as i16];
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mc_dir_part(
        &mut self,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        mx_in: i32,
        my_in: i32,
        dxy: usize,
        thirdpel: bool,
        dir: i32,
        avg: bool,
    ) {
        let ref_frame_idx = if dir == 0 { self.last_pic } else { self.next_pic };

        if !self.frames[ref_frame_idx].has_data() {
            return;
        }
        let cur = self.cur_pic;
        let linesize = self.frames[cur].linesize[0];
        let uvlinesize = self.frames[cur].linesize[1];
        let mut mx = mx_in + x;
        let mut my = my_in + y;
        let mut emu = false;
        if mx < 0
            || mx >= self.h_edge_pos - width - 1
            || my < 0
            || my >= self.v_edge_pos - height - 1
        {
            emu = true;
            mx = av_clip(mx, -16, self.h_edge_pos - width + 15);
            my = av_clip(my, -16, self.v_edge_pos - height + 15);
        }
        // luma
        {
            let pw = width + 1;
            let ph = height + 1;
            let mut local = vec![0u8; (pw * ph) as usize];
            if emu {
                let src = &self.frames[ref_frame_idx].data[0];
                let ls = linesize;
                emulated_edge_mc(
                    &mut self.edge_emu_buffer,
                    0,
                    ls,
                    src,
                    ls,
                    pw,
                    ph,
                    mx,
                    my,
                    self.h_edge_pos,
                    self.v_edge_pos,
                );
                for yy in 0..ph {
                    for xx in 0..pw {
                        local[(yy * pw + xx) as usize] =
                            get_u8(&self.edge_emu_buffer, (yy as i64) * ls as i64 + xx as i64);
                    }
                }
            } else {
                let src = &self.frames[ref_frame_idx].data[0];
                let ls = linesize as i64;
                for yy in 0..ph {
                    for xx in 0..pw {
                        local[(yy * pw + xx) as usize] =
                            get_u8(src, (mx + xx) as i64 + ((my + yy) as i64) * ls);
                    }
                }
            }
            if self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                eprintln!("MC k0 x={} y={} mxin={} myin={} mx={} my={} dxy={} thirdpel={} avg={} w={} h={} ref={}", x, y, mx_in, my_in, mx, my, dxy, thirdpel, avg, width, height, ref_frame_idx);
                let mut s = String::new();
                for yy in 0..4i64 { for xx in 0..9i64 { s.push_str(&format!("{} ", local[(yy*pw as i64+xx) as usize])); } s.push('\n'); }
                eprint!("SRC {s}");
            }
            let dst_off = (x as i64) + (y as i64) * linesize as i64;
            let dst = &mut self.frames[cur].data[0];
            if thirdpel {
                h264_tpel(dst, dst_off, &local, 0, linesize, pw, width, height, dxy, avg);
            } else {
                h264_hpel(dst, dst_off, &local, 0, linesize, pw, width, height, dxy, avg);
            }
            if self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                let mut s = String::new();
                for yy in 0..4i64 { for xx in 0..8i64 { s.push_str(&format!("{} ", get_u8(dst, dst_off + yy*linesize as i64 + xx))); } s.push('\n'); }
                eprint!("MCOUT {s}");
            }
        }
        // chroma
        {
            let cwidth = width >> 1;
            let cheight = height >> 1;
            for plane in 1..3usize {
                let cmx = (mx + if mx < x { 1 } else { 0 }) >> 1;
                let cmy = (my + if my < y { 1 } else { 0 }) >> 1;
                let pw = cwidth + 1;
                let ph = cheight + 1;
                let mut local = vec![0u8; (pw * ph) as usize];
                if emu {
                    let src = &self.frames[ref_frame_idx].data[plane];
                    let ls = uvlinesize;
                    emulated_edge_mc(
                        &mut self.edge_emu_buffer,
                        0,
                        ls,
                        src,
                        ls,
                        pw,
                        ph,
                        cmx,
                        cmy,
                        self.h_edge_pos >> 1,
                        self.v_edge_pos >> 1,
                    );
                    for yy in 0..ph {
                        for xx in 0..pw {
                            local[(yy * pw + xx) as usize] = get_u8(
                                &self.edge_emu_buffer,
                                (yy as i64) * ls as i64 + xx as i64,
                            );
                        }
                    }
                } else {
                    let src = &self.frames[ref_frame_idx].data[plane];
                    let ls = uvlinesize as i64;
                    for yy in 0..ph {
                        for xx in 0..pw {
                            local[(yy * pw + xx) as usize] =
                                get_u8(src, (cmx + xx) as i64 + ((cmy + yy) as i64) * ls);
                        }
                    }
                }
                let dst_off = ((x >> 1) as i64)
                    + ((y >> 1) as i64) * uvlinesize as i64;
                let dst = &mut self.frames[cur].data[plane];
                if thirdpel {
                    h264_tpel(dst, dst_off, &local, 0, uvlinesize, pw, cwidth, cheight, dxy, avg);
                } else {
                    h264_hpel(dst, dst_off, &local, 0, uvlinesize, pw, cwidth, cheight, dxy, avg);
                }
                if self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                    eprintln!("CMC plane={} x={} y={} cmx={} cmy={} dxy={} thirdpel={} avg={} cw={} ch={} ref={}", plane, x, y, cmx, cmy, dxy, thirdpel, avg, cwidth, cheight, ref_frame_idx);
                    let mut s = String::new();
                    for yy in 0..(cheight + 1) as i64 { for xx in 0..(cwidth + 1) as i64 { s.push_str(&format!("{} ", local[(yy*pw as i64+xx) as usize])); } s.push('\n'); }
                    eprint!("CSRC {s}");
                    let mut s = String::new();
                    for yy in 0..cheight as i64 { for xx in 0..cwidth as i64 { s.push_str(&format!("{} ", get_u8(dst, dst_off + yy*uvlinesize as i64 + xx))); } s.push('\n'); }
                    eprint!("COUT {s}");
                }
            }
        }
    }

    fn svq3_decode_block(
        gb: &mut BitReader,
        block: &mut [i16],
        mut index: i32,
        type_: i32,
    ) -> Result<(), i32> {
        const SCAN_PATTERNS: [&[u8]; 4] = [
            &LUMA_DC_ZIGZAG_SCAN,
            &FF_ZIGZAG_SCAN,
            &SVQ3_SCAN,
            &H264_CHROMA_DC_SCAN,
        ];
        let intra = (3 * type_) >> 2;
        let scan = SCAN_PATTERNS[type_ as usize];
        let mut limit = 16 >> intra;
        while index < 16 {
            loop {
                let bp0 = gb.bits_count();
                let vlc = gb.ue_interleaved();
                if std::env::var("SVQ3_DEBUG").is_ok() {
                    let (x, y, tr) = SVQ3_DBG.with(|d| *d.borrow());
                    if tr {
                        eprintln!("B {} {} {} {} {} {} {}", x, y, type_, index, vlc, bp0, gb.bits_count());
                    }
                }
                if vlc == 0 {
                    break;
                }
                if (vlc as i32) < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let sign = if (vlc & 1) != 0 { 0i32 } else { -1i32 };
                let mut vlc = (vlc + 1) >> 1;
                let run: i32;
                let level: i32;
                if type_ == 3 {
                    if vlc < 3 {
                        run = 0;
                        level = vlc as i32;
                    } else if vlc < 4 {
                        run = 1;
                        level = 1;
                    } else {
                        run = (vlc & 0x3) as i32;
                        level = ((vlc + 9) >> 2) as i32 - run;
                    }
                } else if vlc < 16 {
                    run = SVQ3_DCT_TABLES_RUN[intra as usize][vlc as usize] as i32;
                    level = SVQ3_DCT_TABLES_LEVEL[intra as usize][vlc as usize] as i32;
                } else if intra != 0 {
                    run = (vlc & 0x7) as i32;
                    level = (vlc >> 3) as i32
                        + if run == 0 {
                            8
                        } else if run < 2 {
                            2
                        } else if run < 5 {
                            0
                        } else {
                            -1
                        };
                } else {
                    run = (vlc & 0xF) as i32;
                    level = (vlc >> 4) as i32
                        + if run == 0 {
                            4
                        } else if run < 3 {
                            2
                        } else if run < 10 {
                            1
                        } else {
                            0
                        };
                }
                index += run;
                if index >= limit {
                    return Err(AVERROR_INVALIDDATA);
                }
                let si = scan[index.min(15) as usize] as usize;
                if let Some(slot) = block.get_mut(si) {
                    *slot = ((level ^ sign) - sign) as i16;
                }
                index += 1;
            }
            if type_ != 2 {
                break;
            }
            index = limit;
            limit += 8;
        }
        Ok(())
    }

    fn decode_mb(&mut self, mut mb_type: u32) -> Result<(), i32> {
        let raw_mb_type = mb_type;
        let mb_xy = self.mb_xy;
        let b_xy = 4 * self.mb_x + 4 * self.mb_y * self.b_stride;
        SVQ3_DBG.with(|d| *d.borrow_mut() = (self.mb_x, self.mb_y, self.slice_num == 3));
        if self.pict_type == picture_type::B && self.mb_y == 3 && (self.mb_x == 7 || self.mb_x == 8) {
            let ls = self.frames[self.cur_pic].linesize[0] as i64;
            let v = get_u8(&self.frames[self.cur_pic].data[0], 51 * ls + 127);
            eprintln!("MBORDER x={} y={} left51col127={} cur={}", self.mb_x, self.mb_y, v, self.cur_pic);
        }
        self.top_samples_available = if self.mb_y == 0 { 0x33FF } else { 0xFFFF };
        self.left_samples_available = if self.mb_x == 0 { 0x5F5F } else { 0xFFFF };
        let mut cbp = 0i32;

        if mb_type == 0 {
            // SKIP
            if self.pict_type == picture_type::P
                || self.frames[self.next_pic].mb_type.get(mb_xy as usize).copied().unwrap_or(0) == -1
            {
                self.mc_dir_part(
                    16 * self.mb_x,
                    16 * self.mb_y,
                    16,
                    16,
                    0,
                    0,
                    0,
                    false,
                    0,
                    false,
                );
                if self.pict_type == picture_type::B {
                    self.mc_dir_part(
                        16 * self.mb_x,
                        16 * self.mb_y,
                        16,
                        16,
                        0,
                        0,
                        0,
                        false,
                        1,
                        true,
                    );
                }
                mb_type = MB_TYPE_SKIP;
            } else {
                mb_type = self.frames[self.next_pic]
                    .mb_type
                    .get(mb_xy as usize)
                    .copied()
                    .unwrap_or(0)
                    .min(6) as u32;
                self.mc_dir(mb_type as i32, PREDICT_MODE as i32, 0, false)?;
                self.mc_dir(mb_type as i32, PREDICT_MODE as i32, 1, true)?;
                mb_type = MB_TYPE_16x16;
            }
        } else if mb_type < 8 {
            // INTER
            let mode: i32;
            if self.thirdpel_flag != 0
                && self.halfpel_flag == if self.gb_slice.get_bit1() == 0 { 1 } else { 0 }
            {
                mode = THIRDPEL_MODE;
            } else if self.halfpel_flag != 0
                && self.thirdpel_flag == if self.gb_slice.get_bit1() == 0 { 1 } else { 0 }
            {
                mode = HALFPEL_MODE;
            } else {
                mode = FULLPEL_MODE;
            }
            if std::env::var("SVQ3_DEBUG").is_ok() {
                eprintln!("DBG mode pt={} x={} y={} raw={} mode={}", self.pict_type, self.mb_x, self.mb_y, raw_mb_type, mode);
            }

            // fill caches
            for m in 0..2usize {
                if self.mb_x > 0
                    && self.intra4x4_pred_mode
                        [self.mb2br_xy[(mb_xy - 1) as usize] as usize + 6]
                        != -1
                {
                    for i in 0..4 {
                        let idx = (SCAN8[0] as usize - 1) + i * 8;
                        let v = self.frames[self.cur_pic].motion_val[m]
                            .get((b_xy - 1 + (i as i32) * self.b_stride) as usize)
                            .copied()
                            .unwrap_or([0, 0]);
                        self.mv_cache[m][idx] = v;
                    }
                } else {
                    for i in 0..4 {
                        let idx = (SCAN8[0] as usize - 1) + i * 8;
                        self.mv_cache[m][idx] = [0, 0];
                    }
                }
                if self.mb_y > 0 {
                    for j in 0..4 {
                        let idx = (SCAN8[0] as usize - 8) + j;
                        let v = self.frames[self.cur_pic].motion_val[m]
                            .get((b_xy - self.b_stride) as usize + j)
                            .copied()
                            .unwrap_or([0, 0]);
                        self.mv_cache[m][idx] = v;
                    }
                    let flag = if self.intra4x4_pred_mode
                        [self.mb2br_xy[(mb_xy - self.mb_stride) as usize] as usize]
                        == -1
                    {
                        PART_NOT_AVAILABLE
                    } else {
                        1
                    };
                    for j in 0..4 {
                        self.ref_cache[m][(SCAN8[0] as usize - 8) + j] = flag;
                    }
                    if self.mb_x < self.mb_width - 1 {
                        let idx = (SCAN8[0] as usize + 4) - 8;
                        let v = self.frames[self.cur_pic].motion_val[m]
                            .get((b_xy - self.b_stride + 4) as usize)
                            .copied()
                            .unwrap_or([0, 0]);
                        self.mv_cache[m][idx] = v;
                        let a = self.intra4x4_pred_mode
                            [self.mb2br_xy[(mb_xy - self.mb_stride + 1) as usize] as usize
                                + 6];
                        let b = self.intra4x4_pred_mode
                            [self.mb2br_xy[(mb_xy - self.mb_stride) as usize] as usize];
                        self.ref_cache[m][idx] = if a == -1 || b == -1 {
                            PART_NOT_AVAILABLE
                        } else {
                            1
                        };
                    } else {
                        self.ref_cache[m][(SCAN8[0] as usize + 4) - 8] = PART_NOT_AVAILABLE;
                    }
                    if self.mb_x > 0 {
                        let idx = (SCAN8[0] as usize - 1) - 8;
                        let v = self.frames[self.cur_pic].motion_val[m]
                            .get((b_xy - self.b_stride - 1) as usize)
                            .copied()
                            .unwrap_or([0, 0]);
                        self.mv_cache[m][idx] = v;
                        let a = self.intra4x4_pred_mode
                            [self.mb2br_xy[(mb_xy - self.mb_stride - 1) as usize] as usize
                                + 3];
                        self.ref_cache[m][idx] = if a == -1 {
                            PART_NOT_AVAILABLE
                        } else {
                            1
                        };
                    } else {
                        self.ref_cache[m][(SCAN8[0] as usize - 1) - 8] = PART_NOT_AVAILABLE;
                    }
                } else {
                    for j in 0..8 {
                        self.ref_cache[m][(SCAN8[0] as usize - 8 - 1) + j] = PART_NOT_AVAILABLE;
                    }
                }
                if self.pict_type != picture_type::B {
                    break;
                }
            }

            // decode motion vector(s) and form prediction(s)
            if self.pict_type == picture_type::P {
                self.mc_dir(mb_type as i32 - 1, mode, 0, false)?;
            } else {
                if mb_type != 2 {
                    self.mc_dir(0, mode, 0, false)?;
                } else {
                    self.zero_motion_val(0, b_xy);
                }
                if mb_type != 1 {
                    self.mc_dir(0, mode, 1, mb_type == 3)?;
                } else {
                    self.zero_motion_val(1, b_xy);
                }
            }
            mb_type = MB_TYPE_16x16;
        } else if mb_type == 8 || mb_type == 33 {
            // INTRA4x4
            self.intra4x4_pred_mode_cache = [-1; 40];
            if mb_type == 8 {
                if self.mb_x > 0 {
                    for i in 0..4 {
                        let src_idx = self.mb2br_xy[(mb_xy - 1) as usize] as usize + 6 - i;
                        self.intra4x4_pred_mode_cache[(SCAN8[0] as usize - 1) + i * 8] =
                            self.intra4x4_pred_mode.get(src_idx).copied().unwrap_or(0);
                    }
                    if self.intra4x4_pred_mode_cache[SCAN8[0] as usize - 1] == -1 {
                        self.left_samples_available = 0x5F5F;
                    }
                }
                if self.mb_y > 0 {
                    let base = self.mb2br_xy[(mb_xy - self.mb_stride) as usize] as usize;
                    for j in 0..4 {
                        self.intra4x4_pred_mode_cache[4 + j] =
                            self.intra4x4_pred_mode.get(base + j).copied().unwrap_or(0);
                    }
                    if self.intra4x4_pred_mode_cache[4] == -1 {
                        self.top_samples_available = 0x33FF;
                    }
                }
                let mut i = 0usize;
                while i < 16 {
                    let vlc = self.gb_slice.ue_interleaved();
                    if vlc >= 25 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let li = SCAN8[i] as usize - 1;
                    let ti = SCAN8[i] as usize - 8;
                    let top0 = self.intra4x4_pred_mode_cache[ti] as i32 + 1;
                    let left0 = self.intra4x4_pred_mode_cache[li] as i32 + 1;
                    let p0 = SVQ3_PRED_0[vlc as usize][0] as usize;
                    let v1 = SVQ3_PRED_1[top0.clamp(0, 5) as usize][left0.clamp(0, 5) as usize][p0];
                    self.intra4x4_pred_mode_cache[li + 1] = v1;
                    let top1 = self.intra4x4_pred_mode_cache[ti + 1] as i32 + 1;
                    let left1 = self.intra4x4_pred_mode_cache[li + 1] as i32 + 1;
                    let p1 = SVQ3_PRED_0[vlc as usize][1] as usize;
                    let v2 = SVQ3_PRED_1[top1.clamp(0, 5) as usize][left1.clamp(0, 5) as usize][p1];
                    self.intra4x4_pred_mode_cache[li + 2] = v2;
                    if self.mb_x == 8 && self.mb_y == 3 {
                        eprintln!("PVLC i={} vlc={} bp={} top0={} left0={} v1={} top1={} left1={} v2={}",
                            i, vlc, self.gb_slice.bits_count(), top0, left0, v1, top1, left1, v2);
                    }
                    if v1 == -1 || v2 == -1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    i += 2;
                }
            } else {
                // mb_type == 33: 4x4 DC_PRED blocks
                for i in 0..4 {
                    for j in 0..4 {
                        self.intra4x4_pred_mode_cache[SCAN8[0] as usize + 8 * i + j] = 2;
                    }
                }
            }
            // write back i4x4
            let base = self.mb2br_xy[mb_xy as usize] as usize;
            for k in 0..4 {
                self.intra4x4_pred_mode[base + k] = self.intra4x4_pred_mode_cache[36 + k];
            }
            self.intra4x4_pred_mode[base + 4] = self.intra4x4_pred_mode_cache[31];
            self.intra4x4_pred_mode[base + 5] = self.intra4x4_pred_mode_cache[23];
            self.intra4x4_pred_mode[base + 6] = self.intra4x4_pred_mode_cache[15];

            if mb_type == 8 {
                if ff_h264_check_intra4x4_pred_mode(
                    &mut self.intra4x4_pred_mode_cache,
                    self.top_samples_available,
                    self.left_samples_available,
                )
                .is_err()
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.top_samples_available = if self.mb_y == 0 { 0x33FF } else { 0xFFFF };
                self.left_samples_available = if self.mb_x == 0 { 0x5F5F } else { 0xFFFF };
            } else {
                for i in 0..4 {
                    for j in 0..4 {
                        self.intra4x4_pred_mode_cache[(SCAN8[0] as usize + 8 * i) + j] = 11;
                    }
                }
                self.top_samples_available = 0x33FF;
                self.left_samples_available = 0x5F5F;
            }
            mb_type = MB_TYPE_INTRA4x4;
        } else {
            // INTRA16x16
            let info = (mb_type as usize).saturating_sub(8).min(25);
            let mut dir = I_MB_TYPE_PRED_MODE[info];
            dir = (dir >> 1) ^ (3 * (dir & 1)) ^ 1;
            let mode = ff_h264_check_intra_pred_mode(
                self.top_samples_available,
                self.left_samples_available,
                dir,
                false,
            );
            if mode < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.intra16x16_pred_mode = mode;
            cbp = I_MB_TYPE_CBP[info];
            mb_type = MB_TYPE_INTRA16x16;
        }

        if !is_inter(mb_type) && self.pict_type != picture_type::I {
            self.zero_motion_val(0, b_xy);
            if self.pict_type == picture_type::B {
                self.zero_motion_val(1, b_xy);
            }
        }
        if !is_intra4x4(mb_type) {
            let base = self.mb2br_xy[mb_xy as usize] as usize;
            for k in 0..8 {
                if let Some(p) = self.intra4x4_pred_mode.get_mut(base + k) {
                    *p = 2;
                }
            }
        }
        if !is_skip(mb_type) || self.pict_type == picture_type::B {
            for k in 8..(15 * 8) {
                self.non_zero_count_cache[k] = 0;
            }
        }
        if !is_intra16x16(mb_type)
            && (!is_skip(mb_type) || self.pict_type == picture_type::B)
        {
            let vlc = self.gb_slice.ue_interleaved();
            if vlc >= 48 {
                return Err(AVERROR_INVALIDDATA);
            }
            cbp = if is_intra(mb_type) {
                GOLOMB_TO_INTRA4X4_CBP[vlc as usize] as i32
            } else {
                GOLOMB_TO_INTER_CBP[vlc as usize] as i32
            };
        }
        if is_intra16x16(mb_type)
            || (self.pict_type != picture_type::I && self.adaptive_quant != 0 && cbp != 0)
        {
            self.qscale += self.gb_slice.se_interleaved();
            if (self.qscale as u32) > 31 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 3 {
            eprintln!("CQ cbp={} qscale={} bp={}", cbp, self.qscale, self.gb_slice.bits_count());
        }
        if is_intra16x16(mb_type) {
            for k in 0..16 {
                self.mb_luma_dc[0][k] = 0;
            }
            Svq3Context::svq3_decode_block(
                &mut self.gb_slice,
                &mut self.mb_luma_dc[0],
                0,
                1,
            )?;
        }
        if cbp != 0 {
            let index = if is_intra16x16(mb_type) { 1 } else { 0 };
            let type_ = if self.qscale < 24 && is_intra4x4(mb_type) {
                2
            } else {
                1
            };
            for i in 0..4 {
                if (cbp & (1 << i)) != 0 {
                    for j in 0..4 {
                        let k = if index != 0 {
                            1 * (j & 1) + 2 * (i & 1) + 2 * (j & 2) + 4 * (i & 2)
                        } else {
                            4 * i + j
                        };
                        self.non_zero_count_cache[SCAN8[k] as usize] = 1;
                        Svq3Context::svq3_decode_block(
                            &mut self.gb_slice,
                            &mut self.mb[(16 * k) as usize..],
                            index,
                            type_,
                        )?;
                    }
                }
            }
            if (cbp & 0x30) != 0 {
                for i in 1..3 {
                    Svq3Context::svq3_decode_block(
                        &mut self.gb_slice,
                        &mut self.mb[(16 * 16 * i) as usize..],
                        0,
                        3,
                    )?;
                }
                if (cbp & 0x20) != 0 {
                    for i in 1..3 {
                        for j in 0..4 {
                            let k = 16 * i + j;
                            self.non_zero_count_cache[SCAN8[k as usize] as usize] = 1;
                            Svq3Context::svq3_decode_block(
                                &mut self.gb_slice,
                                &mut self.mb[(16 * k) as usize..],
                                1,
                                1,
                            )?;
                        }
                    }
                }
            }
        }
        self.cbp = cbp;
        if mb_xy >= 0 {
            if let Some(slot) = self.frames[self.cur_pic].mb_type.get_mut(mb_xy as usize) {
                *slot = mb_type as i32;
            }
        }
        if is_intra(mb_type) {
            self.chroma_pred_mode = ff_h264_check_intra_pred_mode(
                self.top_samples_available,
                self.left_samples_available,
                0,
                true,
            );
        }
        if std::env::var("SVQ3_DEBUG").is_ok() {
            eprintln!("DBG mb pt={} x={} y={} raw={} out={:#x} q={} cbp={} cp={} i16={}",
                self.pict_type, self.mb_x, self.mb_y, raw_mb_type, mb_type, self.qscale, self.cbp,
                self.chroma_pred_mode, self.intra16x16_pred_mode);
            if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 4 {
                eprintln!("PRED: {:?}", self.intra4x4_pred_mode_cache);
                for b in 0..24usize {
                    eprintln!("BLK {}: {:?}", b, &self.mb[b * 16..b * 16 + 16]);
                }
            }
            if self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                for b in 0..24usize {
                    eprintln!("P4BLK {}: {:?}", b, &self.mb[b * 16..b * 16 + 16]);
                }
                eprintln!("P4OFF: {:?}", &self.block_offset[..16]);
            }
        }
        Ok(())
    }

    fn zero_motion_val(&mut self, list: usize, b_xy: i32) {
        let cur = self.cur_pic;
        // C: for (i = 0; i < 4; i++)
        //        memset(motion_val[list][b_xy + i * b_stride], 0,
        //               4 * 2 * sizeof(int16_t));
        // i.e. four MV entries (4 * 2 int16_t) per row, four rows.
        for i in 0..4 {
            for j in 0..4 {
                let idx = b_xy + j + i * self.b_stride;
                if idx >= 0 {
                    if let Some(slot) = self.frames[cur].motion_val[list].get_mut(idx as usize) {
                        *slot = [0, 0];
                    }
                }
            }
        }
    }

    fn hl_decode_mb_predict_luma(&mut self, mb_type: u32, linesize: usize, dest_y: usize) {
        let cur = self.cur_pic;
        if is_intra4x4(mb_type) {
            for i in 0..16usize {
                let off = dest_y + self.block_offset[i].max(0) as usize;
                let dir = self.intra4x4_pred_mode_cache[SCAN8[i] as usize] as i32;
                if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 3 {
                    eprintln!("PRED4 i={} dir={} off={} nz={}", i, dir, self.block_offset[i], self.non_zero_count_cache[SCAN8[i] as usize]);
                }
                let tr = if dir == DIAG_DOWN_LEFT_PRED as i32 || dir == VERT_LEFT_PRED as i32 {
                    let base = off as i64 + 4 - linesize as i64;
                    [
                        get_u8(&self.frames[cur].data[0], base),
                        get_u8(&self.frames[cur].data[0], base + 1),
                        get_u8(&self.frames[cur].data[0], base + 2),
                        get_u8(&self.frames[cur].data[0], base + 3),
                    ]
                } else {
                    [0u8; 4]
                };
                let mode = dir.clamp(0, 11) as usize;
                if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 3 && i == 0 {
                    let t = [
                        get_u8(&self.frames[cur].data[0], off as i64 - linesize as i64),
                        get_u8(&self.frames[cur].data[0], off as i64 - linesize as i64 + 1),
                        get_u8(&self.frames[cur].data[0], off as i64 - linesize as i64 + 2),
                        get_u8(&self.frames[cur].data[0], off as i64 - linesize as i64 + 3),
                    ];
                    let l = [
                        get_u8(&self.frames[cur].data[0], off as i64 - 1),
                        get_u8(&self.frames[cur].data[0], off as i64 - 1 + linesize as i64),
                        get_u8(&self.frames[cur].data[0], off as i64 - 1 + 2 * linesize as i64),
                        get_u8(&self.frames[cur].data[0], off as i64 - 1 + 3 * linesize as i64),
                    ];
                    eprintln!("DC0 t={:?} l={:?} off={} ls={}", t, l, off, linesize);
                }
                svq3_pred4x4(&mut self.frames[cur].data[0], off, linesize, mode, tr);
                if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 3 && i == 0 {
                    let mut blk = Vec::new();
                    for y in 0..4i64 {
                        for x in 0..4i64 {
                            blk.push(get_u8(&self.frames[cur].data[0], off as i64 + y * linesize as i64 + x));
                        }
                    }
                    eprintln!("DC0 after pred: {:?}", blk);
                }
                let nnz = self.non_zero_count_cache[SCAN8[i] as usize];
                if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 3 {
                    eprintln!("I4x4 i={} nnz={} mb={:?}", i, nnz, &self.mb[i * 16..i * 16 + 16]);
                }
                if nnz != 0 {
                    svq3_add_idct_c(
                        &mut self.frames[cur].data[0],
                        off as i64,
                        &mut self.mb[i * 16..],
                        linesize as i32,
                        self.qscale,
                        0,
                    );
                }
            }
        } else {
            let mode = self.intra16x16_pred_mode.clamp(0, 6) as usize;
            svq3_pred16x16(&mut self.frames[cur].data[0], dest_y, linesize, mode);
            svq3_luma_dc_dequant_idct(&mut self.mb, &self.mb_luma_dc[0], self.qscale);
        }
    }

    fn hl_decode_mb_idct_luma(&mut self, mb_type: u32, linesize: usize, dest_y: usize) {
        let cur = self.cur_pic;
        if !is_intra4x4(mb_type) {
            for i in 0..16usize {
                if self.non_zero_count_cache[SCAN8[i] as usize] != 0 || self.mb[i * 16] != 0 {
                    if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 3 {
                        eprintln!("IDCT16 i={} off={} mb={:?}", i, self.block_offset[i], &self.mb[i * 16..i * 16 + 16]);
                    }
                    let off = dest_y + self.block_offset[i].max(0) as usize;
                    let dc = if is_intra(mb_type) { 1 } else { 0 };
                    if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 4 && i == 0 {
                        let mut s = String::new();
                        for yy in 0..4i64 { for xx in 0..4i64 { s.push_str(&format!("{} ", get_u8(&self.frames[cur].data[0], off as i64 + yy*linesize as i64 + xx))); } s.push('\n'); }
                        eprint!("PREIDCT {s}");
                        eprintln!("PREIDCT mb={:?}", &self.mb[0..16]);
                    }
                    svq3_add_idct_c(
                        &mut self.frames[cur].data[0],
                        off as i64,
                        &mut self.mb[i * 16..],
                        linesize as i32,
                        self.qscale,
                        dc,
                    );
                    if self.pict_type == picture_type::B && self.mb_x == 8 && self.mb_y == 4 && i < 2 {
                        let mut s = String::new();
                        for yy in 0..4i64 { for xx in 0..4i64 { s.push_str(&format!("{} ", get_u8(&self.frames[cur].data[0], off as i64 + yy*linesize as i64 + xx))); } s.push('\n'); }
                        eprint!("IDCT{} off={} q={} {s}", i, self.block_offset[i], self.qscale);
                    }
                }
            }
        }
    }

    fn hl_decode_mb(&mut self) {
        let cur = self.cur_pic;
        let mb_type = self.frames[cur]
            .mb_type
            .get(self.mb_xy as usize)
            .copied()
            .unwrap_or(0) as u32;
        if self.slice_num == 3 && self.mb_y == 4 && self.mb_x >= 7 && self.mb_x <= 11 {
            let ls = self.frames[cur].linesize[1] as i64;
            let px = get_u8(&self.frames[cur].data[1], 32 * ls + 60);
            eprintln!("HLSTART x={} y={} px32_60={}", self.mb_x, self.mb_y, px);
        }
        if self.pict_type == picture_type::B && self.mb_x == 7 && self.mb_y == 3 {
            let ls = self.frames[cur].linesize[0] as i64;
            let mut blk = Vec::new();
            for y in 0..4i64 { for x in 0..4i64 { blk.push(get_u8(&self.frames[cur].data[0], (48+y)*ls + 124 + x)); } }
            eprintln!("MB73BLK5 {:?}", blk);
        }
        let linesize = self.frames[cur].linesize[0] as usize;
        let uvlinesize = self.frames[cur].linesize[1] as usize;
        let mb_x = self.mb_x as usize;
        let mb_y = self.mb_y as usize;
        let dest_y = mb_x * 16 + mb_y * 16 * linesize;
        let dest_c = mb_x * 8 + mb_y * 8 * uvlinesize;
        if is_intra(mb_type) {
            let cp = if self.chroma_pred_mode < 0 || self.chroma_pred_mode > 10 {
                6
            } else {
                self.chroma_pred_mode as usize
            };
            svq3_pred8x8(&mut self.frames[cur].data[1], dest_c, uvlinesize, cp);
            svq3_pred8x8(&mut self.frames[cur].data[2], dest_c, uvlinesize, cp);
            self.hl_decode_mb_predict_luma(mb_type, linesize, dest_y);
        }
        self.hl_decode_mb_idct_luma(mb_type, linesize, dest_y);
        if (self.cbp & 0x30) != 0 {
            let qmul = self.dequant4_coeff[4][0] as i32;
            if self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                for j in 0..4 {
                    let b = 16 + j;
                    eprintln!("CBLK1 {}: {:?}", b, &self.mb[b * 16..b * 16 + 16]);
                }
                for j in 0..4 {
                    let b = 32 + j;
                    eprintln!("CBLK2 {}: {:?}", b, &self.mb[b * 16..b * 16 + 16]);
                }
                eprintln!("CQP qscale={} qp={} qmul={}", self.qscale, H264_CHROMA_QP0[(self.qscale + 12).clamp(0, 51) as usize] as i32 - 12, qmul);
            }
            svq3_chroma_dc_dequant_idct(&mut self.mb, 16 * 16 * 1, qmul);
            svq3_chroma_dc_dequant_idct(&mut self.mb, 16 * 16 * 2, qmul);
            if self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                for j in 0..4 {
                    let b = 16 + j;
                    eprintln!("CBLK1D {}: {:?}", b, &self.mb[b * 16..b * 16 + 16]);
                }
            }
            for j in 1..3usize {
                for i in (j * 16)..(j * 16 + 4) {
                    if self.non_zero_count_cache[SCAN8[i] as usize] != 0 || self.mb[i * 16] != 0 {
                        let off = dest_c + self.block_offset[i].max(0) as usize;
                        let qp = H264_CHROMA_QP0[(self.qscale + 12).clamp(0, 51) as usize] as i32 - 12;
                        if self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                            eprintln!("CIDCT j={} i={} off={} b0={} qp={} nnz={}", j, i, off, self.mb[i * 16], qp, self.non_zero_count_cache[SCAN8[i] as usize]);
                        }
                        svq3_add_idct_c(
                            &mut self.frames[cur].data[j],
                            off as i64,
                            &mut self.mb[i * 16..],
                            uvlinesize as i32,
                            qp,
                            2,
                        );
                        if self.slice_num == 3 && self.mb_x == 7 && self.mb_y == 4 {
                            let ls = uvlinesize as i64;
                            let px = get_u8(&self.frames[cur].data[j], off as i64);
                            eprintln!("CIDCT after j={} i={} px={}", j, i, px);
                        }
                    }
                }
            }
        }
    }

    fn frame_to_avframe(&self, idx: usize) -> AVFrame {
        let f = &self.frames[idx];
        let mut af = AVFrame::new();
        af.width = self.width;
        af.height = self.height;
        af.format = AV_PIX_FMT_YUVJ420P;
        for p in 0..3 {
            af.linesize[p] = f.linesize[p];
            af.buf[p] = Some(AVBuffer::from_bytes(&f.data[p]));
        }
        af.pict_type = f.pict_type;
        if f.key {
            af.flags |= rustmpeg_util::frame_flag::KEY;
        }
        af
    }

    fn flush_frame(&mut self) -> Option<AVFrame> {
        if self.frames[self.next_pic].has_data() && self.low_delay == 0 {
            let out = self.frame_to_avframe(self.next_pic);
            self.frames[self.next_pic].unref_pixels();
            Some(out)
        } else {
            None
        }
    }

    fn decode_packet(&mut self, buf: &[u8]) -> Result<Option<AVFrame>, i32> {
        if buf.is_empty() {
            return Ok(self.flush_frame());
        }
        self.mb_x = 0;
        self.mb_y = 0;
        self.mb_xy = 0;
        self.gb = BitReader::new(buf);
        let mut gb = std::mem::replace(&mut self.gb, BitReader::new(&[]));
        let hdr_res = self.decode_slice_header(&mut gb);
        self.gb = gb;
        hdr_res?;

        if (buf.len() as i32) < self.mb_width * self.mb_height / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pict_type = self.slice_type;
        if self.pict_type != picture_type::B {
            std::mem::swap(&mut self.next_pic, &mut self.last_pic);
        }
        let cur = self.cur_pic;
        self.frames[cur].unref_pixels();
        self.get_buffer_for(cur);
        self.frames[cur].pict_type = self.pict_type;
        self.frames[cur].key = self.pict_type == picture_type::I;

        let linesize0 = self.frames[cur].linesize[0];
        let linesize1 = self.frames[cur].linesize[1];
        for i in 0..16usize {
            let d = SCAN8[i] as i32 - SCAN8[0] as i32;
            self.block_offset[i] = 4 * (d & 7) + 4 * linesize0 * (d >> 3);
            self.block_offset[48 + i] = 4 * (d & 7) + 8 * linesize0 * (d >> 3);
            let off = 4 * (d & 7) + 4 * linesize1 * (d >> 3);
            self.block_offset[16 + i] = off;
            self.block_offset[32 + i] = off;
            let off8 = 4 * (d & 7) + 8 * linesize1 * (d >> 3);
            self.block_offset[48 + 16 + i] = off8;
            self.block_offset[48 + 32 + i] = off8;
        }

        if self.pict_type != picture_type::I {
            if !self.frames[self.last_pic].has_data() {
                let li = self.last_pic;
                self.alloc_dummy_frame(li);
            }
            if self.pict_type == picture_type::B && !self.frames[self.next_pic].has_data() {
                let ni = self.next_pic;
                self.alloc_dummy_frame(ni);
            }
        }

        if std::env::var("SVQ3_DEBUG").is_ok() && self.slice_num == 3 {
            eprintln!("FRAMEMGMT slice_num={} pict={} cur={} last={} next={} frame_num={} prev_frame_num={} fno={} pfno={}", self.slice_num, self.pict_type, self.cur_pic, self.last_pic, self.next_pic, self.frame_num, self.prev_frame_num, self.frame_num_offset, self.prev_frame_num_offset);
            for fi in 0..3usize {
                eprintln!("  frame{} pict={} key={} has_data={} mv0[1182]={:?}", fi, self.frames[fi].pict_type, self.frames[fi].key, self.frames[fi].has_data(), self.frames[fi].motion_val[0].get(1182).copied());
            }
        }
        if self.pict_type == picture_type::B {
            self.frame_num_offset = self.slice_num - self.prev_frame_num;
            if self.frame_num_offset < 0 {
                self.frame_num_offset += 256;
            }
            if self.frame_num_offset == 0 || self.frame_num_offset >= self.prev_frame_num_offset {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            self.prev_frame_num = self.frame_num;
            self.frame_num = self.slice_num;
            self.prev_frame_num_offset = self.frame_num - self.prev_frame_num;
            if self.prev_frame_num_offset < 0 {
                self.prev_frame_num_offset += 256;
            }
        }

        for m in 0..2usize {
            for i in 0..4usize {
                let mut j = -1i32;
                while j < 4 {
                    let idx = (SCAN8[0] as i32 + 8 * i as i32 + j) as usize;
                    self.ref_cache[m][idx] = 1;
                    j += 1;
                }
                if i < 3 {
                    self.ref_cache[m][(SCAN8[0] as i32 + 8 * i as i32 + j) as usize] =
                        PART_NOT_AVAILABLE;
                }
            }
        }

        let mut mb_y = 0;
        while mb_y < self.mb_height {
            let mut mb_x = 0;
            while mb_x < self.mb_width {
                self.mb_x = mb_x;
                self.mb_y = mb_y;
                self.mb_xy = mb_x + mb_y * self.mb_stride;

                if self.gb_slice.bits_left() <= 7 {
                    let bl = self.gb_slice.bits_left();
                    if (self.gb_slice.bits_count() & 7) == 0
                        || self.gb_slice.show_bits(bl & 7) == 0
                    {
                        let mut gb = std::mem::replace(&mut self.gb, BitReader::new(&[]));
                        let res = self.decode_slice_header(&mut gb);
                        self.gb = gb;
                        res?;
                    }
                }

                let bitpos_before = self.gb_slice.bits_count();
                let mut mb_type = self.gb_slice.ue_interleaved();
                let raw_mb_type = mb_type;
                if self.pict_type == picture_type::I {
                    mb_type = mb_type.wrapping_add(8);
                } else if self.pict_type == picture_type::B && mb_type >= 4 {
                    mb_type = mb_type.wrapping_add(4);
                }
                let dbg = std::env::var("SVQ3_DEBUG").is_ok() && self.slice_num == 3;
                if dbg {
                    eprintln!("P2 MB({},{}) bitpos={} raw_mb_type={} mb_type={}", mb_x, mb_y, bitpos_before, raw_mb_type, mb_type);
                }
                if mb_type > 33 || self.decode_mb(mb_type).is_err() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if dbg {
                    eprintln!("  -> cbp={} qscale={} mode_cache0={}", self.cbp, self.qscale, self.intra4x4_pred_mode_cache[SCAN8[0] as usize]);
                }
                if mb_type != 0 || self.cbp != 0 {
                    self.hl_decode_mb();
                }

                if self.pict_type != picture_type::B && self.low_delay == 0 {
                    let v = if self.pict_type == picture_type::P && mb_type < 8 {
                        mb_type as i32 - 1
                    } else {
                        -1
                    };
                    if let Some(slot) = self.frames[self.cur_pic]
                        .mb_type
                        .get_mut(self.mb_xy as usize)
                    {
                        *slot = v;
                    }
                }
                mb_x += 1;
            }
            mb_y += 1;
        }

        let left = (buf.len() as i32) * 8 - self.gb_slice.bits_count();
        if self.slice_num == 3 {
            let ls = self.frames[self.cur_pic].linesize[0] as i64;
            let v = get_u8(&self.frames[self.cur_pic].data[0], 51 * ls + 127);
            eprintln!("P2END left51col127={} cur={}", v, self.cur_pic);
        }
        if left < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut out_idx: Option<usize> = None;
        if self.pict_type == picture_type::B || self.low_delay != 0 {
            out_idx = Some(self.cur_pic);
        } else if self.frames[self.last_pic].has_data() {
            out_idx = Some(self.last_pic);
        }
        let got_frame = self.frames[self.last_pic].has_data() || self.low_delay != 0;
        let out = if got_frame {
            out_idx.map(|i| self.frame_to_avframe(i))
        } else {
            None
        };

        if self.pict_type != picture_type::B {
            std::mem::swap(&mut self.cur_pic, &mut self.next_pic);
        } else {
            self.frames[self.cur_pic].unref_pixels();
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Decoder trait wrapper
// ---------------------------------------------------------------------------

/// SVQ3 video decoder (`ff_svq3_decoder`).
pub struct Svq3Decoder {
    ctx: Svq3Context,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Svq3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Svq3Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: Svq3Context::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl Decoder for Svq3Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.ctx.width = par.width;
        self.ctx.height = par.height;
        if !par.extradata.is_empty() {
            let extra = par.extradata.clone();
            let mut found = None;
            let mut m = 0usize;
            while m + 8 < extra.len() {
                if extra[m] == b'S'
                    && extra[m + 1] == b'E'
                    && extra[m + 2] == b'Q'
                    && extra[m + 3] == b'H'
                {
                    found = Some(m);
                    break;
                }
                m += 1;
            }
            if let Some(off) = found {
                self.ctx.parse_extradata(&extra, off)?;
            }
        }
        self.ctx.finish_init()?;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                if let Some(f) = self.ctx.flush_frame() {
                    self.queue.push_back(f);
                }
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(f) = self.ctx.decode_packet(pkt.data())? {
                    self.queue.push_back(f);
                }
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
        AV_CODEC_ID_SVQ3
    }

    fn name(&self) -> &'static str {
        "svq3"
    }
}






