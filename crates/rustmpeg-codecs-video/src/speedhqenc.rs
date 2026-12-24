//! SpeedHQ encoder - literal port of `libavcodec/speedhqenc.c` together with
//! the SpeedHQ-specific parts of `libavcodec/mpegvideo_enc.c` it depends on
//! (`dct_quantize_c`, the fixed-qscale I-frame path, `ff_speedhq_end_slice`
//! and the DCT/quant matrix setup) from FFmpeg release/9.1.
//!
//! The output is byte-identical to
//! `ffmpeg -c:v speedhq -qscale:v N -threads 1 -cpuflags 0` for YUV420P,
//! YUV422P and YUV444P input whose width is a multiple of 16 (the C encoder's
//! requirement).
//!
//! Limits:
//! - Only the fixed-qscale path (`AV_CODEC_FLAG_QSCALE`, i.e. `-qscale:v N`)
//!   is ported; per-frame rate control (`rc.c`) is not. The lambda used for a
//!   frame is `AVFrame.quality` (ffmpeg writes `FF_QP2LAMBDA * qscale` there),
//!   falling back to [`SpeedHqEncoder::global_quality`].
//! - `-cpuflags 0` selects the C `ff_jpeg_fdct_islow_8` and
//!   `dct_quantize_c`; the x86 SIMD paths (which may produce slightly
//!   different rounding) are not ported here.
//! - MWP `noise_reduction`, `trellis` and `mb_decision` other than simple are
//!   not applied (defaults).

use crate::dvenc::fdct_islow_8;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SPEEDHQ;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket};
use std::collections::VecDeque;
use std::sync::OnceLock;

// SpeedHQ AC VLC: ff_speedhq_vlc_table[121 + 2] (escape and EOB at the end).
// Same data as `speedhq.rs` (ported from libavcodec/speedhq.c).
const RL_CODE: [u16; 123] = [
    0x0001, 0x0003, 0x000E, 0x0007, 0x0017, 0x0028, 0x0008, 0x006F,
    0x001F, 0x00C4, 0x0044, 0x005F, 0x00DF, 0x007F, 0x00FF, 0x3E00,
    0x1E00, 0x2E00, 0x0E00, 0x3600, 0x1600, 0x2600, 0x0600, 0x3A00,
    0x1A00, 0x2A00, 0x0A00, 0x3200, 0x1200, 0x2200, 0x0200, 0x0C00,
    0x7400, 0x3400, 0x5400, 0x1400, 0x6400, 0x2400, 0x4400, 0x0400,
    0x0002, 0x000C, 0x004F, 0x00E4, 0x0004, 0x0D00, 0x1500, 0x7C00,
    0x3C00, 0x5C00, 0x1C00, 0x6C00, 0x2C00, 0x4C00, 0xC800, 0x4800,
    0x8800, 0x0800, 0x0300, 0x1D00, 0x0014, 0x0070, 0x003F, 0x00C0,
    0x0500, 0x0180, 0x0280, 0x0C80, 0x0080, 0x0B00, 0x1300, 0x001C,
    0x0064, 0x0380, 0x1900, 0x0D80, 0x0018, 0x00BF, 0x0480, 0x0B80,
    0x0038, 0x0040, 0x0900, 0x0030, 0x0780, 0x2800, 0x0010, 0x0A80,
    0x0050, 0x0880, 0x000F, 0x1100, 0x002F, 0x0100, 0x0084, 0x5800,
    0x00A4, 0x9800, 0x0024, 0x1800, 0x0140, 0xE800, 0x01C0, 0x6800,
    0x02C0, 0xA800, 0x0F80, 0x0580, 0x0980, 0x0E80, 0x0680, 0x1F00,
    0x0F00, 0x1700, 0x0700, 0x1B00, 0xF800, 0x7800, 0xB800, 0x3800,
    0xD800, 0x0020, 0x0006,
];
const RL_BITS: [u8; 123] = [
    2, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 3, 5, 7, 8, 8, 13, 13, 15,
    15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 13, 13, 5, 7, 8, 10,
    13, 12, 12, 12, 12, 13, 13, 5, 8, 12, 13, 12, 6, 8, 12, 12,
    6, 9, 13, 7, 12, 16, 7, 12, 7, 12, 7, 13, 7, 13, 8, 16,
    8, 16, 8, 16, 9, 16, 9, 16, 10, 16, 12, 12, 12, 12, 12, 13,
    13, 13, 13, 13, 16, 16, 16, 16, 16, 6, 4,
];
const RL_LEVEL: [u8; 121] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 1, 2, 3, 4,
    5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 1, 2, 3, 4,
    1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
    1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1,
];
const RL_RUN: [u8; 121] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 6, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
    12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 27, 28, 29, 30, 31,
];

// libavcodec/mpeg12data.c (release/9.1).
const MPEG12_DC_LUM_BITS: [u8; 12] = [3, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 9];
const MPEG12_DC_CHROMA_BITS: [u8; 12] = [2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10];
// speedhqenc.c local tables.
const MPEG12_DC_LUM_CODE_REVERSED: [u16; 12] = [
    0x1, 0x0, 0x2, 0x5, 0x3, 0x7, 0xF, 0x1F, 0x3F, 0x7F, 0xFF, 0x1FF,
];
const MPEG12_DC_CHROMA_CODE_REVERSED: [u16; 12] = [
    0x0, 0x2, 0x1, 0x3, 0x7, 0xF, 0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF,
];

// ff_mpeg1_default_intra_matrix (mpeg12data.c), natural order.
const MPEG1_DEFAULT_INTRA_MATRIX: [u16; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83,
];

// ff_zigzag_direct (jpeg_tables.rs).
const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

const QMAT_SHIFT: i32 = 21;
const QUANT_BIAS_SHIFT: i32 = 8;
const FF_LAMBDA_SHIFT: i32 = 7;
const FF_LAMBDA_SCALE: i32 = 1 << FF_LAMBDA_SHIFT;
const FF_QP2LAMBDA: i32 = 118;
const QMIN: i32 = 2;
const QMAX: i32 = 31;

/// `ff_rl_init_level_run` for the SpeedHQ run/level table.
fn init_level_run() -> ([u8; 64], [u8; 64]) {
    let mut max_level = [0u8; 64];
    let mut index_run = [RL_RUN.len() as u8; 64];
    for i in 0..RL_RUN.len() {
        let run = RL_RUN[i] as usize;
        let level = RL_LEVEL[i];
        if index_run[run] == RL_RUN.len() as u8 {
            index_run[run] = i as u8;
        }
        if level > max_level[run] {
            max_level[run] = level;
        }
    }
    (max_level, index_run)
}

fn max_level_table() -> &'static [u8; 64] {
    static MAX: OnceLock<[u8; 64]> = OnceLock::new();
    MAX.get_or_init(|| init_level_run().0)
}

fn index_run_table() -> &'static [u8; 64] {
    static IDX: OnceLock<[u8; 64]> = OnceLock::new();
    IDX.get_or_init(|| init_level_run().1)
}

#[inline]
fn log2_u32(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

#[inline]
fn zero_extend(v: u32, bits: u32) -> u32 {
    if bits >= 32 {
        v
    } else {
        v & ((1u32 << bits) - 1)
    }
}

/// `speedhq_lum_dc_uni` / `speedhq_chr_dc_uni` (512 entries each).
fn dc_uni_tables() -> &'static ([u32; 512], [u32; 512]) {
    static UNI: OnceLock<([u32; 512], [u32; 512])> = OnceLock::new();
    UNI.get_or_init(|| {
        let mut lum = [0u32; 512];
        let mut chr = [0u32; 512];
        for i in -255i32..=255 {
            let diff = if i < 0 { i - 1 } else { i };
            let index = log2_u32((2 * i.abs()) as u32) as usize;
            let bits_l = u32::from(MPEG12_DC_LUM_BITS[index]) + index as u32;
            let code_l = u32::from(MPEG12_DC_LUM_CODE_REVERSED[index])
                + (zero_extend(diff as u32, index as u32) << MPEG12_DC_LUM_BITS[index]);
            lum[(i + 255) as usize] = bits_l + (code_l << 8);
            let bits_c = u32::from(MPEG12_DC_CHROMA_BITS[index]) + index as u32;
            let code_c = u32::from(MPEG12_DC_CHROMA_CODE_REVERSED[index])
                + (zero_extend(diff as u32, index as u32) << MPEG12_DC_CHROMA_BITS[index]);
            chr[(i + 255) as usize] = bits_c + (code_c << 8);
        }
        (lum, chr)
    })
}

/// `q_intra_matrix[qscale][i]` for the default intra matrix and C FDCT.
fn q_intra_tables() -> &'static [[i32; 64]; 32] {
    static QMAT: OnceLock<[[i32; 64]; 32]> = OnceLock::new();
    QMAT.get_or_init(|| {
        let mut qmat = [[0i32; 64]; 32];
        for qscale in QMIN as usize..=QMAX as usize {
            let qscale2 = (qscale << 1) as u64;
            for i in 0..64usize {
                let den = qscale2 * u64::from(MPEG1_DEFAULT_INTRA_MATRIX[i]);
                qmat[qscale][i] = ((2u64 << QMAT_SHIFT) / den) as i32;
            }
        }
        qmat
    })
}

/// Little-endian bit writer matching `put_bits_le` / `flush_put_bits_le` with
/// `BUF_BITS = 64`, plus the byte buffer needed for `AV_WL24` slice patching.
struct LeBits {
    buf: Vec<u8>,
    bit_buf: u64,
    bit_left: i32,
}

impl LeBits {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            bit_buf: 0,
            bit_left: 64,
        }
    }

    fn put_bits_le(&mut self, n: i32, value: u64) {
        if n <= 0 {
            return;
        }
        let value = if n >= 64 {
            value
        } else {
            value & ((1u64 << n) - 1)
        };
        let old_left = self.bit_left;
        self.bit_buf |= value << (64 - old_left);
        if n >= old_left {
            self.buf.extend_from_slice(&self.bit_buf.to_le_bytes());
            self.bit_buf = if old_left >= 64 {
                0
            } else {
                value >> old_left
            };
            self.bit_left = old_left + 64 - n;
        } else {
            self.bit_left = old_left - n;
        }
    }

    fn flush(&mut self) {
        while self.bit_left < 64 {
            self.buf.push(self.bit_buf as u8);
            self.bit_buf >>= 8;
            self.bit_left += 8;
        }
        self.bit_left = 64;
        self.bit_buf = 0;
    }

    fn patch_le24(&mut self, pos: usize, value: u32) {
        if pos + 3 <= self.buf.len() {
            let b = value.to_le_bytes();
            self.buf[pos..pos + 3].copy_from_slice(&b[..3]);
        }
    }
}

fn encode_dc(w: &mut LeBits, mut diff: i32, component: usize) {
    let diff_u = (diff as u32).wrapping_add(255);
    if diff_u >= 511 {
        let index;
        if diff < 0 {
            index = log2_u32((-2 * diff) as u32) as usize;
            diff -= 1;
        } else {
            index = log2_u32((2 * diff) as u32) as usize;
        }
        if component == 0 {
            w.put_bits_le(
                i32::from(MPEG12_DC_LUM_BITS[index]) + index as i32,
                u64::from(
                    u32::from(MPEG12_DC_LUM_CODE_REVERSED[index])
                        + (zero_extend(diff as u32, index as u32)
                            << MPEG12_DC_LUM_BITS[index]),
                ),
            );
        } else {
            w.put_bits_le(
                i32::from(MPEG12_DC_CHROMA_BITS[index]) + index as i32,
                u64::from(
                    u32::from(MPEG12_DC_CHROMA_CODE_REVERSED[index])
                        + (zero_extend(diff as u32, index as u32)
                            << MPEG12_DC_CHROMA_BITS[index]),
                ),
            );
        }
    } else {
        let (lum, chr) = dc_uni_tables();
        let entry = if component == 0 {
            lum[(diff + 255) as usize]
        } else {
            chr[(diff + 255) as usize]
        };
        w.put_bits_le((entry & 0xFF) as i32, u64::from(entry >> 8));
    }
}

/// `speedhq_encode_mb` + `encode_block` from speedhqenc.c.
fn encode_block(
    w: &mut LeBits,
    n: usize,
    blocks: &[[i16; 64]; 12],
    last_index: &[i32; 12],
    last_dc: &mut [i32; 3],
) {
    let max_level = max_level_table();
    let index_run = index_run_table();

    // DC coef
    let component = if n <= 3 { 0 } else { (n & 1) + 1 };
    let dc = i32::from(blocks[n][0]);
    let val = last_dc[component] - dc;
    encode_dc(w, val, component);
    last_dc[component] = dc;

    // now quantify & encode AC coefs
    let mut last_non_zero = 0usize;
    let last_idx = last_index[n].clamp(0, 63) as usize;
    for i in 1..=last_idx {
        let j = usize::from(ZIGZAG_DIRECT[i]);
        let level = i32::from(blocks[n][j]);
        if level != 0 {
            let run = i - last_non_zero - 1;
            let mask = level >> 31;
            let alevel = (level ^ mask) - mask;
            let sign = (mask & 1) as u64;
            if alevel <= i32::from(max_level[run]) {
                let code = usize::from(index_run[run]) + alevel as usize - 1;
                let bits = i32::from(RL_BITS[code]) + 1;
                let value = u64::from(RL_CODE[code]) | (sign << RL_BITS[code]);
                w.put_bits_le(bits, value);
            } else {
                // escape value 100000b together with run and level
                let v = 0x20u32
                    | ((run as u32) << 6)
                    | (((level + 2048) as u32) << 12);
                w.put_bits_le(6 + 6 + 12, u64::from(v));
            }
            last_non_zero = i;
        }
    }
    // end of block; corresponds to ff_speedhq_vlc_table[122]
    w.put_bits_le(4, 6);
}

/// `dct_quantize_c` from mpegvideo_enc.c for the SpeedHQ configuration
/// (`FF_IDCT_PERM_NONE`, `y_dc_scale = c_dc_scale = 1`,
/// `intra_quant_bias = 96`, `max_qcoeff = 2047`, `min_qcoeff = -2048`).
fn dct_quantize(block: &mut [i16; 64], _n: usize, qscale: usize) -> i32 {
    fdct_islow_8(block);

    let q = 8i32; // (1 << 3)
    block[0] = ((i32::from(block[0]) + (q >> 1)) / q) as i16;
    let start_i = 1usize;
    let mut last_non_zero = 0i32;

    let qmat = &q_intra_tables()[qscale];
    let intra_quant_bias = 3 << (QUANT_BIAS_SHIFT - 3); // 96
    let bias = intra_quant_bias * (1 << (QMAT_SHIFT - QUANT_BIAS_SHIFT));
    let threshold1: i32 = (1 << QMAT_SHIFT) - bias - 1;
    let threshold2: i32 = threshold1 << 1;

    let mut i = 63usize;
    loop {
        if i < start_i {
            break;
        }
        let j = usize::from(ZIGZAG_DIRECT[i]);
        let level = i64::from(block[j]) * i64::from(qmat[j]);
        if ((level + i64::from(threshold1)) as u64) > threshold2 as u64 {
            last_non_zero = i as i32;
            break;
        } else {
            block[j] = 0;
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }

    let mut max = 0i32;
    for i in start_i..=(last_non_zero.max(0) as usize) {
        if last_non_zero < start_i as i32 {
            break;
        }
        let j = usize::from(ZIGZAG_DIRECT[i]);
        let level = i64::from(block[j]) * i64::from(qmat[j]);
        if ((level + i64::from(threshold1)) as u64) > threshold2 as u64 {
            let qlevel: i64;
            if level > 0 {
                qlevel = (i64::from(bias) + level) >> QMAT_SHIFT;
                block[j] = qlevel as i16;
            } else {
                qlevel = (i64::from(bias) - level) >> QMAT_SHIFT;
                block[j] = (-qlevel) as i16;
            }
            max |= qlevel as i32;
        } else {
            block[j] = 0;
        }
    }

    // overflow = s->max_qcoeff < max; clip AC coefficients if so.
    if 2047 < max {
        for i in start_i..=(last_non_zero.max(0) as usize) {
            let j = usize::from(ZIGZAG_DIRECT[i]);
            let mut level = i32::from(block[j]);
            if level > 2047 {
                level = 2047;
            } else if level < -2048 {
                level = -2048;
            }
            block[j] = level as i16;
        }
    }
    last_non_zero
}

/// `ff_speedhq_mb_rows_in_slice` / `ff_speedhq_mb_y_order_to_mb`.
fn mb_rows_in_slice(slice_num: i32, mb_height: i32) -> i32 {
    mb_height / 4 + i32::from(slice_num < (mb_height % 4))
}
fn mb_y_order_to_mb(mut mb_y_order: i32, mb_height: i32) -> (i32, bool) {
    let mut slice_num = 0i32;
    while mb_y_order >= mb_rows_in_slice(slice_num, mb_height) {
        mb_y_order -= mb_rows_in_slice(slice_num, mb_height);
        slice_num += 1;
        if slice_num > 4 {
            break;
        }
    }
    (mb_y_order * 4 + slice_num, mb_y_order == 0)
}

fn get_pixels(
    plane: &[u8],
    stride: usize,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    out: &mut [i16; 64],
) {
    for by in 0..8usize {
        let sy = (y + by).min(height.saturating_sub(1));
        let row = sy.saturating_mul(stride);
        for bx in 0..8usize {
            let sx = (x + bx).min(width.saturating_sub(1));
            out[by * 8 + bx] = plane.get(row + sx).copied().unwrap_or(0) as i16;
        }
    }
}

/// SpeedHQ encoder (`ff_speedhq_encoder`).
#[derive(Debug)]
pub struct SpeedHqEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    chroma_x_shift: usize,
    chroma_y_shift: usize,
    /// `AVCodecContext.global_quality` (`FF_QP2LAMBDA * qscale`).
    pub global_quality: i32,
    /// `AVCodecContext.flags & AV_CODEC_FLAG_QSCALE`.
    pub fixed_qscale: bool,
}

impl Default for SpeedHqEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: AV_PIX_FMT_YUV420P,
            chroma_x_shift: 1,
            chroma_y_shift: 1,
            global_quality: FF_QP2LAMBDA * 2,
            fixed_qscale: true,
        }
    }
}

impl SpeedHqEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fixed-qscale encoder (`-qscale:v qscale`).
    #[must_use]
    pub fn with_qscale(qscale: i32) -> Self {
        Self {
            global_quality: FF_QP2LAMBDA * qscale,
            fixed_qscale: true,
            ..Self::default()
        }
    }

    fn encode_frame(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || w % 16 != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if frame.format != self.pix_fmt {
            return Err(AVERROR_INVALIDDATA);
        }
        let cw = if self.chroma_x_shift == 1 { w / 2 } else { w };
        let ch = if self.chroma_y_shift == 1 { (h + 1) / 2 } else { h };
        let dims = [(w, h), (cw, ch), (cw, ch)];
        let mut linesizes = [0usize; 3];
        let mut planes: [&[u8]; 3] = [&[], &[], &[]];
        for i in 0..3usize {
            let ls = frame.linesize[i];
            if ls <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let (pw, ph) = dims[i];
            let need = (ph - 1)
                .checked_mul(ls as usize)
                .and_then(|v| v.checked_add(pw))
                .ok_or(AVERROR_INVALIDDATA)?;
            let plane = frame.plane(i);
            if plane.len() < need {
                return Err(AVERROR_INVALIDDATA);
            }
            linesizes[i] = ls as usize;
            planes[i] = plane;
        }

        // lambda -> qscale (update_qscale + ff_mpv_encode_init fixed_qscale path).
        let lambda = if self.fixed_qscale && frame.quality != 0 {
            frame.quality
        } else {
            self.global_quality
        };
        let qscale = (((lambda
            .wrapping_mul(139)
            .wrapping_add(FF_LAMBDA_SCALE * 64))
            >> (FF_LAMBDA_SHIFT + 7))
        .clamp(QMIN, QMAX)) as usize;

        let mb_width = w / 16;
        let mb_height = (h + 15) / 16;

        let mut out = LeBits::new();
        // speedhq_encode_picture_header
        out.put_bits_le(8, (100 - qscale as i32 * 2) as u64);
        out.put_bits_le(24, 4); // no second field
        let mut slice_start = 4usize;
        out.put_bits_le(24, 0); // length of first slice, patched later

        let mut blocks = [[0i16; 64]; 12];
        let mut last_index = [0i32; 12];

        let end_slice = |out: &mut LeBits, slice_start: &mut usize| {
            out.flush();
            let slice_len = out.buf.len() as u32 - *slice_start as u32;
            out.patch_le24(*slice_start, slice_len);
            *slice_start = out.buf.len();
            out.put_bits_le(24, 0);
        };

        for mb_y_order in 0..mb_height as i32 {
            let (mb_y, first_in_slice) = mb_y_order_to_mb(mb_y_order, mb_height as i32);
            if first_in_slice && mb_y_order != 0 {
                end_slice(&mut out, &mut slice_start);
            }
            let mut last_dc = [1024i32; 3];
            let my = mb_y as usize;
            for mb_x in 0..mb_width {
                let mx = mb_x;
                // get_pixels + DCT + quantize, in block order 0..mb_block_count.
                for i in 0..4usize {
                    let px = mx * 16 + (i & 1) * 8;
                    let py = my * 16 + (i >> 1) * 8;
                    get_pixels(planes[0], linesizes[0], px, py, w, h, &mut blocks[i]);
                }
                match self.pix_fmt {
                    AV_PIX_FMT_YUV420P => {
                        for (k, i) in [(0usize, 4usize), (1usize, 5usize)] {
                            let px = mx * 8;
                            let py = my * 8;
                            get_pixels(planes[1 + k], linesizes[1 + k], px, py, cw, ch, &mut blocks[i]);
                        }
                    }
                    AV_PIX_FMT_YUV422P => {
                        for (k, i) in [
                            (0usize, 4usize),
                            (1usize, 5usize),
                            (0usize, 6usize),
                            (1usize, 7usize),
                        ] {
                            let px = mx * 8;
                            let py = my * 16 + if i >= 6 { 8 } else { 0 };
                            get_pixels(planes[1 + k], linesizes[1 + k], px, py, cw, ch, &mut blocks[i]);
                        }
                    }
                    _ => {
                        // YUV444P: blocks 4/5 at (0,0), 6/7 at (8,0),
                        // 8/9 at (0,8), 10/11 at (8,8).
                        for (k, i) in [
                            (0usize, 4usize),
                            (1usize, 5usize),
                            (0usize, 6usize),
                            (1usize, 7usize),
                            (0usize, 8usize),
                            (1usize, 9usize),
                            (0usize, 10usize),
                            (1usize, 11usize),
                        ] {
                            let pair = (i - 4) / 2;
                            let px = mx * 16 + (pair & 1) * 8;
                            let py = my * 16 + (pair >> 1) * 8;
                            get_pixels(planes[1 + k], linesizes[1 + k], px, py, cw, ch, &mut blocks[i]);
                        }
                    }
                }

                let mb_block_count = match self.pix_fmt {
                    AV_PIX_FMT_YUV420P => 6usize,
                    AV_PIX_FMT_YUV422P => 8usize,
                    _ => 12usize,
                };
                for i in 0..mb_block_count {
                    last_index[i] = dct_quantize(&mut blocks[i], i, qscale);
                }

                for i in 0..6usize {
                    encode_block(&mut out, i, &blocks, &last_index, &mut last_dc);
                }
                if self.pix_fmt == AV_PIX_FMT_YUV444P {
                    for i in [8usize, 9, 6, 7, 10, 11] {
                        encode_block(&mut out, i, &blocks, &last_index, &mut last_dc);
                    }
                } else if self.pix_fmt == AV_PIX_FMT_YUV422P {
                    encode_block(&mut out, 6, &blocks, &last_index, &mut last_dc);
                    encode_block(&mut out, 7, &blocks, &last_index, &mut last_dc);
                }
            }
        }
        // write_slice_end
        end_slice(&mut out, &mut slice_start);
        out.flush();
        Ok(out.buf)
    }
}

impl Encoder for SpeedHqEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        match par.format {
            AV_PIX_FMT_YUV420P => {
                self.chroma_x_shift = 1;
                self.chroma_y_shift = 1;
            }
            AV_PIX_FMT_YUV422P => {
                self.chroma_x_shift = 1;
                self.chroma_y_shift = 0;
            }
            AV_PIX_FMT_YUV444P => {
                self.chroma_x_shift = 0;
                self.chroma_y_shift = 0;
            }
            _ => return Err(-22),
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(-22);
        }
        if par.width > 65500 || par.height > 65500 {
            return Err(-22);
        }
        if par.width % 16 != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.duration;
                pkt.time_base = f.time_base;
                pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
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
        AV_CODEC_ID_SPEEDHQ
    }

    fn name(&self) -> &'static str {
        "speedhq"
    }
}
