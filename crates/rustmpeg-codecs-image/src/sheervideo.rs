//! BitJazz SheerVideo decoder - literal port of `libavcodec/sheervideo.c`
//! together with the VLC tables of `sheervideodata.h` (FFmpeg release/9.1).
//!
//! The decoder handles the 25 Sheer formats registered upstream (8/10-bit
//! Y'CbCr[A] 4:2:2 and 4:4:4, RGB[A] packed and GBR planar). Every row starts
//! with a bit selecting raw 8/10-bit samples or the VLC-coded predictive path;
//! prediction is either a simple delta chain or the 2D
//! `(3*(T+L) - 2*TL) >> 2` predictor (chroma uses `((L-TL)>>1)+T`).
//!
//! Output planes are decoded into tightly packed buffers and then wrapped in
//! an [`AVFrame`]; bytes a format never writes are zero (C leaves them
//! uninitialised). Reads of not-yet-written neighbours return 0 instead of
//! faulting, so truncated packets never panic.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

/// `SHEER_VLC_BITS`.
const SHEER_VLC_BITS: i32 = 12;

/// `AVERROR_PATCHWELCOME` ("unsupported format" path).
const AVERROR_PATCHWELCOME: i32 = rustmpeg_util::AVERROR_PATCHWELCOME;

/// Native-endian alias of the 10-bit formats (the oracle host is LE).
const AV_PIX_FMT_YUV422P10: i32 = AV_PIX_FMT_YUV422P10LE;
const AV_PIX_FMT_YUV444P10: i32 = AV_PIX_FMT_YUV444P10LE;
const AV_PIX_FMT_YUVA422P10: i32 = 89; // AV_PIX_FMT_YUVA422P10LE
const AV_PIX_FMT_YUVA444P10: i32 = 91; // AV_PIX_FMT_YUVA444P10LE
const AV_PIX_FMT_GBRAP10: i32 = AV_PIX_FMT_GBRAP10LE;
const AV_PIX_FMT_RGB0: i32 = 119;

// ---------------------------------------------------------------------------
// sheervideodata.h
// ---------------------------------------------------------------------------

/// `SheerTable`.
struct SheerTable {
    lens: [u8; 30],
    nb_16s: u16,
}

const fn st(lens: [u8; 30], nb_16s: u16) -> SheerTable {
    SheerTable { lens, nb_16s }
}

const RGB: [SheerTable; 2] = [
    st(
        [
            0, 0, 2, 2, 3, 3, 5, 5, 8, 8, 10, 9, 14, 15, 18, 17, 16, 13, 10, 10, 8, 7, 6, 5, 3, 2,
            3, 0, 0, 0,
        ],
        54,
    ),
    st(
        [
            0, 2, 0, 2, 0, 1, 1, 0, 2, 1, 3, 3, 4, 7, 13, 11, 8, 4, 3, 3, 1, 2, 1, 0, 1, 0, 1, 2, 0,
            0,
        ],
        180,
    ),
];

const RGBI: [SheerTable; 2] = [
    st(
        [
            0, 0, 1, 3, 3, 3, 6, 8, 8, 11, 12, 15, 18, 21, 38, 0, 22, 19, 15, 12, 11, 7, 8, 6, 4, 2,
            3, 0, 0, 0,
        ],
        0,
    ),
    st(
        [
            1, 0, 1, 1, 1, 1, 2, 1, 2, 4, 3, 5, 5, 6, 12, 14, 6, 6, 5, 3, 3, 3, 2, 1, 1, 2, 0, 1, 0,
            0,
        ],
        164,
    ),
];

const YBR: [SheerTable; 2] = [
    st(
        [
            0, 0, 2, 2, 2, 3, 5, 5, 7, 7, 8, 9, 13, 13, 19, 16, 14, 12, 9, 9, 7, 6, 6, 4, 4, 1, 2,
            1, 0, 0,
        ],
        70,
    ),
    st(
        [
            1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 2, 2, 3, 5, 5, 5, 5, 3, 2, 2, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0,
        ],
        212,
    ),
];

const YBYR: [SheerTable; 2] = [
    st(
        [
            0, 0, 2, 2, 3, 3, 5, 5, 8, 8, 10, 10, 13, 15, 19, 18, 15, 12, 10, 10, 8, 7, 6, 5, 3,
            2, 3, 0, 0, 0,
        ],
        54,
    ),
    st(
        [
            1, 1, 0, 1, 0, 1, 0, 1, 1, 2, 2, 3, 2, 5, 5, 5, 4, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 1, 0,
            0,
        ],
        208,
    ),
];

const BYRY: [SheerTable; 2] = [
    st(
        [
            0, 0, 2, 2, 2, 3, 5, 5, 7, 7, 8, 11, 10, 14, 19, 14, 16, 12, 10, 8, 7, 6, 6, 4, 4, 1,
            2, 1, 0, 0,
        ],
        70,
    ),
    st(
        [
            1, 1, 0, 1, 0, 1, 0, 1, 2, 1, 2, 2, 3, 4, 6, 6, 4, 2, 3, 2, 1, 1, 1, 1, 1, 0, 0, 1, 0,
            0,
        ],
        208,
    ),
];

const YBR10I: [SheerTable; 2] = [
    st(
        [
            0, 0, 1, 0, 3, 8, 9, 12, 19, 27, 27, 39, 50, 63, 93, 89, 64, 50, 38, 26, 26, 20, 12, 9,
            8, 3, 0, 0, 0, 0,
        ],
        328,
    ),
    st(
        [
            0, 1, 1, 2, 2, 1, 2, 2, 4, 4, 6, 7, 9, 13, 28, 28, 12, 11, 6, 7, 5, 3, 3, 1, 1, 2, 2,
            1, 0, 0,
        ],
        860,
    ),
];

const YBR10: [SheerTable; 2] = [
    st(
        [
            0, 0, 0, 1, 6, 6, 8, 12, 18, 21, 27, 29, 36, 47, 71, 72, 46, 36, 29, 27, 21, 17, 13, 7,
            7, 5, 0, 0, 0, 0,
        ],
        462,
    ),
    st(
        [
            0, 1, 2, 1, 2, 1, 1, 1, 2, 3, 2, 5, 6, 10, 20, 20, 10, 6, 4, 3, 2, 2, 2, 1, 1, 1, 2,
            1, 0, 0,
        ],
        912,
    ),
];

const RGBX: [SheerTable; 2] = [
    st(
        [
            0, 0, 0, 1, 3, 9, 10, 13, 19, 26, 28, 35, 40, 53, 77, 77, 50, 42, 34, 28, 25, 19, 13,
            10, 8, 4, 0, 0, 0, 0,
        ],
        400,
    ),
    st(
        [
            0, 0, 1, 2, 6, 4, 3, 2, 3, 4, 6, 8, 10, 18, 39, 39, 18, 11, 8, 6, 4, 4, 1, 3, 5, 4, 3,
            0, 0, 0,
        ],
        812,
    ),
];

const YRY10: [SheerTable; 2] = [
    st(
        [
            0, 0, 0, 1, 6, 6, 8, 12, 18, 21, 27, 29, 36, 47, 71, 72, 46, 36, 29, 27, 21, 17, 13, 7,
            7, 5, 0, 0, 0, 0,
        ],
        462,
    ),
    st(
        [
            0, 1, 2, 1, 1, 1, 2, 3, 2, 4, 5, 5, 8, 14, 16, 18, 11, 7, 7, 4, 4, 3, 2, 2, 1, 1, 2,
            1, 0, 0,
        ],
        896,
    ),
];

const YRY10I: [SheerTable; 2] = [
    st(
        [
            0, 0, 1, 0, 3, 8, 9, 12, 19, 27, 27, 40, 48, 64, 93, 89, 65, 49, 38, 26, 26, 20, 12, 9,
            8, 3, 0, 0, 0, 0,
        ],
        328,
    ),
    st(
        [
            0, 1, 0, 3, 1, 3, 3, 3, 6, 7, 7, 12, 11, 19, 23, 20, 18, 12, 12, 8, 6, 5, 4, 3, 2, 2,
            2, 1, 0, 0,
        ],
        830,
    ),
];

const YBRI: [SheerTable; 2] = [
    st(
        [
            0, 0, 2, 2, 2, 3, 5, 5, 7, 10, 11, 13, 15, 13, 26, 20, 16, 17, 12, 11, 9, 7, 5, 5, 3,
            3, 1, 1, 0, 0,
        ],
        32,
    ),
    st(
        [
            1, 0, 1, 0, 1, 1, 0, 2, 1, 2, 2, 2, 3, 6, 6, 5, 6, 3, 2, 2, 2, 1, 2, 0, 1, 1, 0, 0, 1,
            0,
        ],
        202,
    ),
];

const BYRYI: [SheerTable; 2] = [
    st(
        [
            0, 0, 2, 2, 2, 2, 6, 5, 8, 8, 12, 12, 16, 14, 24, 20, 16, 18, 12, 12, 8, 7, 5, 6, 3,
            1, 2, 1, 0, 0,
        ],
        32,
    ),
    st(
        [
            1, 0, 1, 1, 0, 2, 1, 2, 2, 3, 3, 4, 5, 4, 6, 7, 5, 4, 4, 3, 3, 2, 2, 2, 0, 1, 1, 1, 0,
            0,
        ],
        186,
    ),
];

const RGBXI: [SheerTable; 2] = [
    st(
        [
            0, 0, 1, 3, 2, 3, 4, 6, 16, 23, 27, 29, 24, 29, 76, 78, 29, 21, 29, 27, 23, 15, 7, 4,
            3, 2, 3, 0, 0, 0,
        ],
        540,
    ),
    st(
        [
            0, 1, 1, 2, 0, 2, 6, 4, 3, 9, 7, 12, 13, 16, 29, 32, 17, 14, 12, 7, 8, 4, 4, 6, 2, 0,
            2, 1, 0, 0,
        ],
        810,
    ),
];

/// `build_vlc()`.
fn build_vlc(table: &SheerTable) -> Result<VlcTable, i32> {
    let mut lens = [0i8; 1024];
    let mut count = 0usize;
    let mut cur = 0usize;
    let mut step = 1i32;
    let mut len = 1i32;

    while len > 0 {
        let mut new_count = count;
        if len == 16 {
            new_count += table.nb_16s as usize;
            step = -1;
        } else {
            new_count += table.lens.get(cur).copied().unwrap_or(0) as usize;
            cur += 1;
        }
        while count < new_count {
            if count < lens.len() {
                lens[count] = len as i8;
            }
            count += 1;
        }
        len += step;
    }

    VlcTable::init_from_lengths(SHEER_VLC_BITS, &lens[..count.min(lens.len())], None, 0)
}

// ---------------------------------------------------------------------------
// Plane storage
// ---------------------------------------------------------------------------

/// Tightly packed output planes. Reads outside the written area return 0
/// (C reads uninitialised pixels there; a safe port uses 0).
struct Planes {
    data: Vec<Vec<u8>>,
    stride: Vec<usize>,
    width: usize,
    height: usize,
}

impl Planes {
    fn new(width: usize, height: usize, specs: &[(usize, usize)]) -> Self {
        let data = specs.iter().map(|&(_, h)| vec![0u8; h * height]).collect();
        let stride = specs.iter().map(|&(s, _)| s).collect();
        Self {
            data,
            stride,
            width,
            height,
        }
    }

    #[inline]
    fn g8(&self, p: usize, x: usize, y: usize) -> i32 {
        if y >= self.height {
            return 0;
        }
        let off = y * self.stride[p] + x;
        self.data.get(p).and_then(|d| d.get(off)).copied().unwrap_or(0) as i32
    }

    #[inline]
    fn s8(&mut self, p: usize, x: usize, y: usize, v: i32) {
        if y >= self.height {
            return;
        }
        let off = y * self.stride[p] + x;
        if let Some(d) = self.data.get_mut(p) {
            if off < d.len() {
                d[off] = v as u8;
            }
        }
    }

    #[inline]
    fn g16(&self, p: usize, x: usize, y: usize) -> i32 {
        if y >= self.height {
            return 0;
        }
        let off = y * self.stride[p] + x * 2;
        match self.data.get(p) {
            Some(d) if off + 1 < d.len() => i32::from(u16::from_le_bytes([d[off], d[off + 1]])),
            _ => 0,
        }
    }

    #[inline]
    fn s16(&mut self, p: usize, x: usize, y: usize, v: i32) {
        if y >= self.height {
            return;
        }
        let off = y * self.stride[p] + x * 2;
        if let Some(d) = self.data.get_mut(p) {
            if off + 1 < d.len() {
                let b = (v as u16).to_le_bytes();
                d[off] = b[0];
                d[off + 1] = b[1];
            }
        }
    }
}

type Vlc2<'a> = &'a [VlcTable];

// ---------------------------------------------------------------------------
// 8-bit packed RGB / ARGB decoders
// ---------------------------------------------------------------------------

fn decode_rgb(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            for c in 0..3 {
                let v = gb.get_bits(8) as i32;
                p.s8(0, x * 4 + c, 0, v);
            }
        }
    } else {
        let mut pred = [-128i32; 4];
        for x in 0..w {
            let r = vlc[0].get_vlc2(gb, 2);
            let g = vlc[1].get_vlc2(gb, 2);
            let b = vlc[1].get_vlc2(gb, 2);
            pred[0] = (r + pred[0]) & 0xff;
            pred[1] = (r + g + pred[1]) & 0xff;
            pred[2] = (r + g + b + pred[2]) & 0xff;
            p.s8(0, x * 4 + 0, 0, pred[0]);
            p.s8(0, x * 4 + 1, 0, pred[1]);
            p.s8(0, x * 4 + 2, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                for c in 0..3 {
                    let v = gb.get_bits(8) as i32;
                    p.s8(0, x * 4 + c, y, v);
                }
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            pred_tl[0] = p.g8(0, 0, y - 1);
            pred_tl[1] = p.g8(0, 1, y - 1);
            pred_tl[2] = p.g8(0, 2, y - 1);
            pred_l[0] = pred_tl[0];
            pred_l[1] = pred_tl[1];
            pred_l[2] = pred_tl[2];
            for x in 0..w {
                let pred_t = [
                    p.g8(0, 4 * x, y - 1),
                    p.g8(0, 4 * x + 1, y - 1),
                    p.g8(0, 4 * x + 2, y - 1),
                ];
                let r = vlc[0].get_vlc2(gb, 2);
                let g = vlc[1].get_vlc2(gb, 2);
                let b = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (r + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                pred_l[1] = (r + g + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0xff;
                pred_l[2] =
                    (r + g + b + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0xff;
                p.s8(0, 4 * x + 0, y, pred_l[0]);
                p.s8(0, 4 * x + 1, y, pred_l[1]);
                p.s8(0, 4 * x + 2, y, pred_l[2]);
                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }
    }
}

fn decode_rgbi(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            for c in 0..3 {
                let v = gb.get_bits(8) as i32;
                p.s8(0, x * 4 + c, 0, v);
            }
        }
    } else {
        let mut pred = [-128i32; 4];
        for x in 0..w {
            let r = vlc[0].get_vlc2(gb, 2);
            let g = vlc[1].get_vlc2(gb, 2);
            let b = vlc[1].get_vlc2(gb, 2);
            pred[0] = (r + pred[0]) & 0xff;
            pred[1] = (r + g + pred[1]) & 0xff;
            pred[2] = (r + g + b + pred[2]) & 0xff;
            p.s8(0, x * 4 + 0, 0, pred[0]);
            p.s8(0, x * 4 + 1, 0, pred[1]);
            p.s8(0, x * 4 + 2, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                for c in 0..3 {
                    let v = gb.get_bits(8) as i32;
                    p.s8(0, x * 4 + c, y, v);
                }
            }
        } else {
            let mut pred_l = [0i32; 4];
            pred_l[0] = p.g8(0, 0, y - 1);
            pred_l[1] = p.g8(0, 1, y - 1);
            pred_l[2] = p.g8(0, 2, y - 1);
            for x in 0..w {
                let r = vlc[0].get_vlc2(gb, 2);
                let g = vlc[1].get_vlc2(gb, 2);
                let b = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (r + pred_l[0]) & 0xff;
                pred_l[1] = (r + g + pred_l[1]) & 0xff;
                pred_l[2] = (r + g + b + pred_l[2]) & 0xff;
                p.s8(0, 4 * x + 0, y, pred_l[0]);
                p.s8(0, 4 * x + 1, y, pred_l[1]);
                p.s8(0, 4 * x + 2, y, pred_l[2]);
            }
        }
    }
}

fn decode_argb(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            for c in 0..4 {
                let v = gb.get_bits(8) as i32;
                p.s8(0, x * 4 + c, 0, v);
            }
        }
    } else {
        let mut pred = [-128i32; 4];
        for x in 0..w {
            let a = vlc[1].get_vlc2(gb, 2);
            let r = vlc[0].get_vlc2(gb, 2);
            let g = vlc[1].get_vlc2(gb, 2);
            let b = vlc[1].get_vlc2(gb, 2);
            pred[0] = (a + pred[0]) & 0xff;
            pred[1] = (r + pred[1]) & 0xff;
            pred[2] = (r + g + pred[2]) & 0xff;
            pred[3] = (r + g + b + pred[3]) & 0xff;
            for c in 0..4 {
                p.s8(0, 4 * x + c, 0, pred[c]);
            }
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                for c in 0..4 {
                    let v = gb.get_bits(8) as i32;
                    p.s8(0, x * 4 + c, y, v);
                }
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            for c in 0..4 {
                pred_tl[c] = p.g8(0, c, y - 1);
                pred_l[c] = pred_tl[c];
            }
            for x in 0..w {
                let pred_t: [i32; 4] = [
                    p.g8(0, 4 * x, y - 1),
                    p.g8(0, 4 * x + 1, y - 1),
                    p.g8(0, 4 * x + 2, y - 1),
                    p.g8(0, 4 * x + 3, y - 1),
                ];
                let a = vlc[1].get_vlc2(gb, 2);
                let r = vlc[0].get_vlc2(gb, 2);
                let g = vlc[1].get_vlc2(gb, 2);
                let b = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (a + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                pred_l[1] = (r + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0xff;
                pred_l[2] = (r + g + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0xff;
                pred_l[3] =
                    (r + g + b + ((3 * (pred_t[3] + pred_l[3]) - 2 * pred_tl[3]) >> 2)) & 0xff;
                for c in 0..4 {
                    p.s8(0, 4 * x + c, y, pred_l[c]);
                }
                pred_tl = pred_t;
            }
        }
    }
}

fn decode_argbi(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            for c in 0..4 {
                let v = gb.get_bits(8) as i32;
                p.s8(0, x * 4 + c, 0, v);
            }
        }
    } else {
        let mut pred = [-128i32; 4];
        for x in 0..w {
            let a = vlc[1].get_vlc2(gb, 2);
            let r = vlc[0].get_vlc2(gb, 2);
            let g = vlc[1].get_vlc2(gb, 2);
            let b = vlc[1].get_vlc2(gb, 2);
            pred[0] = (a + pred[0]) & 0xff;
            pred[1] = (r + pred[1]) & 0xff;
            pred[2] = (r + g + pred[2]) & 0xff;
            pred[3] = (r + g + b + pred[3]) & 0xff;
            for c in 0..4 {
                p.s8(0, 4 * x + c, 0, pred[c]);
            }
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                for c in 0..4 {
                    let v = gb.get_bits(8) as i32;
                    p.s8(0, x * 4 + c, y, v);
                }
            }
        } else {
            let mut pred_l = [0i32; 4];
            for c in 0..4 {
                pred_l[c] = p.g8(0, c, y - 1);
            }
            for x in 0..w {
                let a = vlc[1].get_vlc2(gb, 2);
                let r = vlc[0].get_vlc2(gb, 2);
                let g = vlc[1].get_vlc2(gb, 2);
                let b = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (a + pred_l[0]) & 0xff;
                pred_l[1] = (r + pred_l[1]) & 0xff;
                pred_l[2] = (r + g + pred_l[2]) & 0xff;
                pred_l[3] = (r + g + b + pred_l[3]) & 0xff;
                for c in 0..4 {
                    p.s8(0, 4 * x + c, y, pred_l[c]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8-bit planar Y'CbCr[A] decoders
// ---------------------------------------------------------------------------

fn decode_ybr(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2, alt: bool) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            let y = gb.get_bits(8) as i32;
            let u = gb.get_bits(8) as i32;
            let v = gb.get_bits(8) as i32;
            p.s8(0, x, 0, y);
            p.s8(1, x, 0, u);
            p.s8(2, x, 0, v);
        }
    } else {
        let mut pred = [if alt { 125 } else { -146 }, -128, -128, -128];
        for x in 0..w {
            let y = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y + pred[0]) & 0xff;
            pred[1] = (u + pred[1]) & 0xff;
            pred[2] = (v + pred[2]) & 0xff;
            p.s8(0, x, 0, pred[0]);
            p.s8(1, x, 0, pred[1]);
            p.s8(2, x, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                let a = gb.get_bits(8) as i32;
                let b = gb.get_bits(8) as i32;
                let c = gb.get_bits(8) as i32;
                p.s8(0, x, y, a);
                p.s8(1, x, y, b);
                p.s8(2, x, y, c);
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];
            for c in 0..3 {
                pred_tl[c] = p.g8(c, 0, y - 1);
                pred_l[c] = pred_tl[c];
            }
            for x in 0..w {
                for c in 0..3 {
                    pred_t[c] = p.g8(c, x, y - 1);
                }
                let yy = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (yy + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                pred_l[1] = (u + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0xff;
                pred_l[2] = (v + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0xff;
                for c in 0..3 {
                    p.s8(c, x, y, pred_l[c]);
                }
                pred_tl = pred_t;
            }
        }
    }
}

fn decode_ybri(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2, alt: bool) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            let y = gb.get_bits(8) as i32;
            let u = gb.get_bits(8) as i32;
            let v = gb.get_bits(8) as i32;
            p.s8(0, x, 0, y);
            p.s8(1, x, 0, u);
            p.s8(2, x, 0, v);
        }
    } else {
        let mut pred = [if alt { 125 } else { -146 }, -128, -128, -128];
        for x in 0..w {
            let y = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y + pred[0]) & 0xff;
            pred[1] = (u + pred[1]) & 0xff;
            pred[2] = (v + pred[2]) & 0xff;
            p.s8(0, x, 0, pred[0]);
            p.s8(1, x, 0, pred[1]);
            p.s8(2, x, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                let a = gb.get_bits(8) as i32;
                let b = gb.get_bits(8) as i32;
                let c = gb.get_bits(8) as i32;
                p.s8(0, x, y, a);
                p.s8(1, x, y, b);
                p.s8(2, x, y, c);
            }
        } else {
            let mut pred_l = [0i32; 4];
            for c in 0..3 {
                pred_l[c] = p.g8(c, 0, y - 1);
            }
            for x in 0..w {
                let yy = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (yy + pred_l[0]) & 0xff;
                pred_l[1] = (u + pred_l[1]) & 0xff;
                pred_l[2] = (v + pred_l[2]) & 0xff;
                for c in 0..3 {
                    p.s8(c, x, y, pred_l[c]);
                }
            }
        }
    }
}

fn decode_aybr(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2, alt: bool) {
    let (w, h) = (p.width, p.height);
    let (pa, py, pu, pv) = (3usize, 0usize, 1usize, 2usize);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            p.s8(pa, x, 0, gb.get_bits(8) as i32);
            p.s8(py, x, 0, gb.get_bits(8) as i32);
            p.s8(pu, x, 0, gb.get_bits(8) as i32);
            p.s8(pv, x, 0, gb.get_bits(8) as i32);
        }
    } else {
        let mut pred = [125, if alt { 125 } else { -146 }, -128, -128];
        for x in 0..w {
            let a = vlc[1].get_vlc2(gb, 2);
            let y = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (a + pred[0]) & 0xff;
            pred[1] = (y + pred[1]) & 0xff;
            pred[2] = (u + pred[2]) & 0xff;
            pred[3] = (v + pred[3]) & 0xff;
            p.s8(pa, x, 0, pred[0]);
            p.s8(py, x, 0, pred[1]);
            p.s8(pu, x, 0, pred[2]);
            p.s8(pv, x, 0, pred[3]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s8(pa, x, y, gb.get_bits(8) as i32);
                p.s8(py, x, y, gb.get_bits(8) as i32);
                p.s8(pu, x, y, gb.get_bits(8) as i32);
                p.s8(pv, x, y, gb.get_bits(8) as i32);
            }
        } else {
            let mut pred_l = [0i32; 4];
            pred_l[0] = p.g8(pa, 0, y - 1);
            pred_l[1] = p.g8(py, 0, y - 1);
            pred_l[2] = p.g8(pu, 0, y - 1);
            pred_l[3] = p.g8(pv, 0, y - 1);
            for x in 0..w {
                let a = vlc[1].get_vlc2(gb, 2);
                let yy = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (a + pred_l[0]) & 0xff;
                pred_l[1] = (yy + pred_l[1]) & 0xff;
                pred_l[2] = (u + pred_l[2]) & 0xff;
                pred_l[3] = (v + pred_l[3]) & 0xff;
                p.s8(pa, x, y, pred_l[0]);
                p.s8(py, x, y, pred_l[1]);
                p.s8(pu, x, y, pred_l[2]);
                p.s8(pv, x, y, pred_l[3]);
            }
        }
    }
}

fn decode_aybri(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2, alt: bool) {
    let (w, h) = (p.width, p.height);
    let (pa, py, pu, pv) = (3usize, 0usize, 1usize, 2usize);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            p.s8(pa, x, 0, gb.get_bits(8) as i32);
            p.s8(py, x, 0, gb.get_bits(8) as i32);
            p.s8(pu, x, 0, gb.get_bits(8) as i32);
            p.s8(pv, x, 0, gb.get_bits(8) as i32);
        }
    } else {
        let mut pred = [125, if alt { 125 } else { -146 }, -128, -128];
        for x in 0..w {
            let a = vlc[1].get_vlc2(gb, 2);
            let y = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (a + pred[0]) & 0xff;
            pred[1] = (y + pred[1]) & 0xff;
            pred[2] = (u + pred[2]) & 0xff;
            pred[3] = (v + pred[3]) & 0xff;
            p.s8(pa, x, 0, pred[0]);
            p.s8(py, x, 0, pred[1]);
            p.s8(pu, x, 0, pred[2]);
            p.s8(pv, x, 0, pred[3]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s8(pa, x, y, gb.get_bits(8) as i32);
                p.s8(py, x, y, gb.get_bits(8) as i32);
                p.s8(pu, x, y, gb.get_bits(8) as i32);
                p.s8(pv, x, y, gb.get_bits(8) as i32);
            }
        } else {
            let mut pred_l = [0i32; 4];
            pred_l[0] = p.g8(pa, 0, y - 1);
            pred_l[1] = p.g8(py, 0, y - 1);
            pred_l[2] = p.g8(pu, 0, y - 1);
            pred_l[3] = p.g8(pv, 0, y - 1);
            for x in 0..w {
                let a = vlc[1].get_vlc2(gb, 2);
                let yy = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (a + pred_l[0]) & 0xff;
                pred_l[1] = (yy + pred_l[1]) & 0xff;
                pred_l[2] = (u + pred_l[2]) & 0xff;
                pred_l[3] = (v + pred_l[3]) & 0xff;
                p.s8(pa, x, y, pred_l[0]);
                p.s8(py, x, y, pred_l[1]);
                p.s8(pu, x, y, pred_l[2]);
                p.s8(pv, x, y, pred_l[3]);
            }
        }
    }
}

fn decode_byry(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in (0..w).step_by(2) {
            p.s8(0, x, 0, gb.get_bits(8) as i32);
            p.s8(1, x / 2, 0, gb.get_bits(8) as i32);
            p.s8(0, x + 1, 0, gb.get_bits(8) as i32);
            p.s8(2, x / 2, 0, gb.get_bits(8) as i32);
        }
    } else {
        let mut pred = [125, -128, -128, 0];
        for x in (0..w).step_by(2) {
            let y1 = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let y2 = vlc[0].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y1 + pred[0]) & 0xff;
            p.s8(0, x, 0, pred[0]);
            pred[1] = (u + pred[1]) & 0xff;
            p.s8(1, x / 2, 0, pred[1]);
            pred[0] = (y2 + pred[0]) & 0xff;
            p.s8(0, x + 1, 0, pred[0]);
            pred[2] = (v + pred[2]) & 0xff;
            p.s8(2, x / 2, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s8(0, x, y, gb.get_bits(8) as i32);
                p.s8(1, x / 2, y, gb.get_bits(8) as i32);
                p.s8(0, x + 1, y, gb.get_bits(8) as i32);
                p.s8(2, x / 2, y, gb.get_bits(8) as i32);
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];
            for c in 0..3 {
                pred_tl[c] = p.g8(c, 0, y - 1);
                pred_l[c] = pred_tl[c];
            }
            for x in (0..w).step_by(2) {
                pred_t[0] = p.g8(0, x, y - 1);
                pred_t[3] = p.g8(0, x + 1, y - 1);
                pred_t[1] = p.g8(1, x / 2, y - 1);
                pred_t[2] = p.g8(2, x / 2, y - 1);
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                p.s8(0, x, y, pred_l[0]);
                pred_l[1] = (u + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0xff;
                p.s8(1, x / 2, y, pred_l[1]);
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0xff;
                p.s8(0, x + 1, y, pred_l[0]);
                pred_l[2] = (v + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0xff;
                p.s8(2, x / 2, y, pred_l[2]);
                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }
    }
}

fn decode_byryi(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in (0..w).step_by(2) {
            p.s8(0, x, 0, gb.get_bits(8) as i32);
            p.s8(1, x / 2, 0, gb.get_bits(8) as i32);
            p.s8(0, x + 1, 0, gb.get_bits(8) as i32);
            p.s8(2, x / 2, 0, gb.get_bits(8) as i32);
        }
    } else {
        let mut pred = [125, -128, -128, 0];
        for x in (0..w).step_by(2) {
            let y1 = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let y2 = vlc[0].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y1 + pred[0]) & 0xff;
            p.s8(0, x, 0, pred[0]);
            pred[1] = (u + pred[1]) & 0xff;
            p.s8(1, x / 2, 0, pred[1]);
            pred[0] = (y2 + pred[0]) & 0xff;
            p.s8(0, x + 1, 0, pred[0]);
            pred[2] = (v + pred[2]) & 0xff;
            p.s8(2, x / 2, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s8(0, x, y, gb.get_bits(8) as i32);
                p.s8(1, x / 2, y, gb.get_bits(8) as i32);
                p.s8(0, x + 1, y, gb.get_bits(8) as i32);
                p.s8(2, x / 2, y, gb.get_bits(8) as i32);
            }
        } else {
            let mut pred_l = [0i32; 4];
            pred_l[0] = p.g8(0, 0, y - 1);
            pred_l[1] = p.g8(1, 0, y - 1);
            pred_l[2] = p.g8(2, 0, y - 1);
            for x in (0..w).step_by(2) {
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (y1 + pred_l[0]) & 0xff;
                pred_l[1] = (u + pred_l[1]) & 0xff;
                pred_l[0] = (y2 + pred_l[0]) & 0xff;
                pred_l[2] = (v + pred_l[2]) & 0xff;
                p.s8(0, x, y, pred_l[0]);
                p.s8(1, x / 2, y, pred_l[1]);
                p.s8(0, x + 1, y, pred_l[0]);
                p.s8(2, x / 2, y, pred_l[2]);
            }
        }
    }
}

fn decode_ybyr(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in (0..w).step_by(2) {
            p.s8(0, x, 0, gb.get_bits(8) as i32);
            p.s8(1, x / 2, 0, gb.get_bits(8) as i32 + 128);
            p.s8(0, x + 1, 0, gb.get_bits(8) as i32);
            p.s8(2, x / 2, 0, gb.get_bits(8) as i32 + 128);
        }
    } else {
        let mut pred = [-128, 128, 128, 0];
        for x in (0..w).step_by(2) {
            let y1 = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let y2 = vlc[0].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y1 + pred[0]) & 0xff;
            p.s8(0, x, 0, pred[0]);
            pred[1] = (u + pred[1]) & 0xff;
            p.s8(1, x / 2, 0, pred[1]);
            pred[0] = (y2 + pred[0]) & 0xff;
            p.s8(0, x + 1, 0, pred[0]);
            pred[2] = (v + pred[2]) & 0xff;
            p.s8(2, x / 2, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s8(0, x, y, gb.get_bits(8) as i32);
                p.s8(1, x / 2, y, gb.get_bits(8) as i32 + 128);
                p.s8(0, x + 1, y, gb.get_bits(8) as i32);
                p.s8(2, x / 2, y, gb.get_bits(8) as i32 + 128);
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];
            for c in 0..3 {
                pred_tl[c] = p.g8(c, 0, y - 1);
                pred_l[c] = pred_tl[c];
            }
            for x in (0..w).step_by(2) {
                pred_t[0] = p.g8(0, x, y - 1);
                pred_t[3] = p.g8(0, x + 1, y - 1);
                pred_t[1] = p.g8(1, x / 2, y - 1);
                pred_t[2] = p.g8(2, x / 2, y - 1);
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                p.s8(0, x, y, pred_l[0]);
                pred_l[1] = (u + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0xff;
                p.s8(1, x / 2, y, pred_l[1]);
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0xff;
                p.s8(0, x + 1, y, pred_l[0]);
                pred_l[2] = (v + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0xff;
                p.s8(2, x / 2, y, pred_l[2]);
                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }
    }
}

// 4-plane 8-bit 4:2:2 (C82) uses the byry tables but a different layout.

fn decode_c82p(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in (0..w).step_by(2) {
            p.s8(3, x, 0, gb.get_bits(8) as i32);
            p.s8(0, x, 0, gb.get_bits(8) as i32);
            p.s8(1, x / 2, 0, gb.get_bits(8) as i32);
            p.s8(3, x + 1, 0, gb.get_bits(8) as i32);
            p.s8(0, x + 1, 0, gb.get_bits(8) as i32);
            p.s8(2, x / 2, 0, gb.get_bits(8) as i32);
        }
    } else {
        let mut pred = [125, -128, -128, 125];
        for x in (0..w).step_by(2) {
            let a1 = vlc[1].get_vlc2(gb, 2);
            let y1 = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let a2 = vlc[1].get_vlc2(gb, 2);
            let y2 = vlc[0].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y1 + pred[0]) & 0xff;
            p.s8(0, x, 0, pred[0]);
            pred[0] = (y2 + pred[0]) & 0xff;
            p.s8(0, x + 1, 0, pred[0]);
            pred[1] = (u + pred[1]) & 0xff;
            p.s8(1, x / 2, 0, pred[1]);
            pred[2] = (v + pred[2]) & 0xff;
            p.s8(2, x / 2, 0, pred[2]);
            pred[3] = (a1 + pred[3]) & 0xff;
            p.s8(3, x, 0, pred[3]);
            pred[3] = (a2 + pred[3]) & 0xff;
            p.s8(3, x + 1, 0, pred[3]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s8(3, x, y, gb.get_bits(8) as i32);
                p.s8(0, x, y, gb.get_bits(8) as i32);
                p.s8(1, x / 2, y, gb.get_bits(8) as i32);
                p.s8(3, x + 1, y, gb.get_bits(8) as i32);
                p.s8(0, x + 1, y, gb.get_bits(8) as i32);
                p.s8(2, x / 2, y, gb.get_bits(8) as i32);
            }
        } else {
            let mut pred_tl = [0i32; 6];
            let mut pred_l = [0i32; 6];
            let mut pred_t = [0i32; 6];
            for c in 0..3 {
                pred_tl[c] = p.g8(c, 0, y - 1);
                pred_l[c] = pred_tl[c];
            }
            pred_tl[4] = p.g8(3, 0, y - 1);
            pred_l[4] = pred_tl[4];
            for x in (0..w).step_by(2) {
                pred_t[0] = p.g8(0, x, y - 1);
                pred_t[3] = p.g8(0, x + 1, y - 1);
                pred_t[1] = p.g8(1, x / 2, y - 1);
                pred_t[2] = p.g8(2, x / 2, y - 1);
                pred_t[4] = p.g8(3, x, y - 1);
                pred_t[5] = p.g8(3, x + 1, y - 1);
                let a1 = vlc[1].get_vlc2(gb, 2);
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let a2 = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                p.s8(0, x, y, pred_l[0]);
                pred_l[1] = (u + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0xff;
                p.s8(1, x / 2, y, pred_l[1]);
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0xff;
                p.s8(0, x + 1, y, pred_l[0]);
                pred_l[2] = (v + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0xff;
                p.s8(2, x / 2, y, pred_l[2]);
                pred_l[4] = (a1 + ((3 * (pred_t[4] + pred_l[4]) - 2 * pred_tl[4]) >> 2)) & 0xff;
                p.s8(3, x, y, pred_l[4]);
                pred_l[4] = (a2 + ((3 * (pred_t[5] + pred_l[4]) - 2 * pred_t[4]) >> 2)) & 0xff;
                p.s8(3, x + 1, y, pred_l[4]);
                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[4] = pred_t[5];
            }
        }
    }
}

fn decode_c82i(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    for y in 0..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s8(3, x, y, gb.get_bits(8) as i32);
                p.s8(0, x, y, gb.get_bits(8) as i32);
                p.s8(1, x / 2, y, gb.get_bits(8) as i32);
                p.s8(3, x + 1, y, gb.get_bits(8) as i32);
                p.s8(0, x + 1, y, gb.get_bits(8) as i32);
                p.s8(2, x / 2, y, gb.get_bits(8) as i32);
            }
        } else {
            let mut pred = [125, -128, -128, 125];
            for x in (0..w).step_by(2) {
                let a1 = vlc[1].get_vlc2(gb, 2);
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let a2 = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred[0] = (y1 + pred[0]) & 0xff;
                p.s8(0, x, y, pred[0]);
                pred[0] = (y2 + pred[0]) & 0xff;
                p.s8(0, x + 1, y, pred[0]);
                pred[1] = (u + pred[1]) & 0xff;
                p.s8(1, x / 2, y, pred[1]);
                pred[2] = (v + pred[2]) & 0xff;
                p.s8(2, x / 2, y, pred[2]);
                pred[3] = (a1 + pred[3]) & 0xff;
                p.s8(3, x, y, pred[3]);
                pred[3] = (a2 + pred[3]) & 0xff;
                p.s8(3, x + 1, y, pred[3]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10-bit Y'CbCr[A] decoders (4:4:4 and 4:2:2)
// ---------------------------------------------------------------------------

fn decode_ybr10(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            let y = gb.get_bits(10) as i32;
            let u = gb.get_bits(10) as i32;
            let v = gb.get_bits(10) as i32;
            p.s16(0, x, 0, y);
            p.s16(1, x, 0, u);
            p.s16(2, x, 0, v);
        }
    } else {
        let mut pred = [502i32, 512, 512, 512];
        for x in 0..w {
            let y = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y + pred[0]) & 0x3ff;
            pred[1] = (u + pred[1]) & 0x3ff;
            pred[2] = (v + pred[2]) & 0x3ff;
            p.s16(0, x, 0, pred[0]);
            p.s16(1, x, 0, pred[1]);
            p.s16(2, x, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                let a = gb.get_bits(10) as i32;
                let b = gb.get_bits(10) as i32;
                let c = gb.get_bits(10) as i32;
                p.s16(0, x, y, a);
                p.s16(1, x, y, b);
                p.s16(2, x, y, c);
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];
            for c in 0..3 {
                pred_tl[c] = p.g16(c, 0, y - 1);
                pred_l[c] = pred_tl[c];
            }
            for x in 0..w {
                for c in 0..3 {
                    pred_t[c] = p.g16(c, x, y - 1);
                }
                let yy = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (yy + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                pred_l[1] = (u + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0x3ff;
                pred_l[2] = (v + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0x3ff;
                for c in 0..3 {
                    p.s16(c, x, y, pred_l[c]);
                }
                pred_tl = pred_t;
            }
        }
    }
}

fn decode_ybr10i(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    for y in 0..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x, y, gb.get_bits(10) as i32);
                p.s16(2, x, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred = [502i32, 512, 512, 512];
            for x in 0..w {
                let yy = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred[0] = (yy + pred[0]) & 0x3ff;
                pred[1] = (u + pred[1]) & 0x3ff;
                pred[2] = (v + pred[2]) & 0x3ff;
                p.s16(0, x, y, pred[0]);
                p.s16(1, x, y, pred[1]);
                p.s16(2, x, y, pred[2]);
            }
        }
    }
}

fn decode_ca4p(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            p.s16(3, x, 0, gb.get_bits(10) as i32);
            p.s16(0, x, 0, gb.get_bits(10) as i32);
            p.s16(1, x, 0, gb.get_bits(10) as i32);
            p.s16(2, x, 0, gb.get_bits(10) as i32);
        }
    } else {
        let mut pred = [502i32, 512, 512, 502];
        for x in 0..w {
            let a = vlc[1].get_vlc2(gb, 2);
            let y = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[3] = (a + pred[3]) & 0x3ff;
            pred[0] = (y + pred[0]) & 0x3ff;
            pred[1] = (u + pred[1]) & 0x3ff;
            pred[2] = (v + pred[2]) & 0x3ff;
            p.s16(3, x, 0, pred[3]);
            p.s16(0, x, 0, pred[0]);
            p.s16(1, x, 0, pred[1]);
            p.s16(2, x, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s16(3, x, y, gb.get_bits(10) as i32);
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x, y, gb.get_bits(10) as i32);
                p.s16(2, x, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];
            for c in 0..4 {
                pred_tl[c] = p.g16(c, 0, y - 1);
                pred_l[c] = pred_tl[c];
            }
            for x in 0..w {
                for c in 0..4 {
                    pred_t[c] = p.g16(c, x, y - 1);
                }
                let a = vlc[1].get_vlc2(gb, 2);
                let yy = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[3] = (a + ((3 * (pred_t[3] + pred_l[3]) - 2 * pred_tl[3]) >> 2)) & 0x3ff;
                pred_l[0] = (yy + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                pred_l[1] = (u + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0x3ff;
                pred_l[2] = (v + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0x3ff;
                for c in 0..4 {
                    p.s16(c, x, y, pred_l[c]);
                }
                pred_tl = pred_t;
            }
        }
    }
}

fn decode_ca4i(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    for y in 0..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s16(3, x, y, gb.get_bits(10) as i32);
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x, y, gb.get_bits(10) as i32);
                p.s16(2, x, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred = [502i32, 512, 512, 502];
            for x in 0..w {
                let a = vlc[1].get_vlc2(gb, 2);
                let yy = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred[3] = (a + pred[3]) & 0x3ff;
                pred[0] = (yy + pred[0]) & 0x3ff;
                pred[1] = (u + pred[1]) & 0x3ff;
                pred[2] = (v + pred[2]) & 0x3ff;
                p.s16(3, x, y, pred[3]);
                p.s16(0, x, y, pred[0]);
                p.s16(1, x, y, pred[1]);
                p.s16(2, x, y, pred[2]);
            }
        }
    }
}

fn decode_yry10(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in (0..w).step_by(2) {
            p.s16(0, x, 0, gb.get_bits(10) as i32);
            p.s16(1, x / 2, 0, gb.get_bits(10) as i32);
            p.s16(0, x + 1, 0, gb.get_bits(10) as i32);
            p.s16(2, x / 2, 0, gb.get_bits(10) as i32);
        }
    } else {
        let mut pred = [502i32, 512, 512, 0];
        for x in (0..w).step_by(2) {
            let y1 = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let y2 = vlc[0].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y1 + pred[0]) & 0x3ff;
            p.s16(0, x, 0, pred[0]);
            pred[1] = (u + pred[1]) & 0x3ff;
            p.s16(1, x / 2, 0, pred[1]);
            pred[0] = (y2 + pred[0]) & 0x3ff;
            p.s16(0, x + 1, 0, pred[0]);
            pred[2] = (v + pred[2]) & 0x3ff;
            p.s16(2, x / 2, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x / 2, y, gb.get_bits(10) as i32);
                p.s16(0, x + 1, y, gb.get_bits(10) as i32);
                p.s16(2, x / 2, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred_tl = [0i32; 6];
            let mut pred_l = [0i32; 6];
            let mut pred_t = [0i32; 6];
            for c in 0..3 {
                pred_tl[c] = p.g16(c, 0, y - 1);
                pred_l[c] = pred_tl[c];
            }
            for x in (0..w).step_by(2) {
                pred_t[0] = p.g16(0, x, y - 1);
                pred_t[3] = p.g16(0, x + 1, y - 1);
                pred_t[1] = p.g16(1, x / 2, y - 1);
                pred_t[2] = p.g16(2, x / 2, y - 1);
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                p.s16(0, x, y, pred_l[0]);
                pred_l[1] = (u + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0x3ff;
                p.s16(1, x / 2, y, pred_l[1]);
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0x3ff;
                p.s16(0, x + 1, y, pred_l[0]);
                pred_l[2] = (v + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0x3ff;
                p.s16(2, x / 2, y, pred_l[2]);
                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }
    }
}

fn decode_yry10i(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    for y in 0..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x / 2, y, gb.get_bits(10) as i32);
                p.s16(0, x + 1, y, gb.get_bits(10) as i32);
                p.s16(2, x / 2, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred = [502i32, 512, 512, 0];
            for x in (0..w).step_by(2) {
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred[0] = (y1 + pred[0]) & 0x3ff;
                p.s16(0, x, y, pred[0]);
                pred[1] = (u + pred[1]) & 0x3ff;
                p.s16(1, x / 2, y, pred[1]);
                pred[0] = (y2 + pred[0]) & 0x3ff;
                p.s16(0, x + 1, y, pred[0]);
                pred[2] = (v + pred[2]) & 0x3ff;
                p.s16(2, x / 2, y, pred[2]);
            }
        }
    }
}

fn decode_ca2p(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in (0..w).step_by(2) {
            p.s16(3, x, 0, gb.get_bits(10) as i32);
            p.s16(0, x, 0, gb.get_bits(10) as i32);
            p.s16(1, x / 2, 0, gb.get_bits(10) as i32);
            p.s16(3, x + 1, 0, gb.get_bits(10) as i32);
            p.s16(0, x + 1, 0, gb.get_bits(10) as i32);
            p.s16(2, x / 2, 0, gb.get_bits(10) as i32);
        }
    } else {
        let mut pred = [502i32, 512, 512, 502];
        for x in (0..w).step_by(2) {
            let a1 = vlc[1].get_vlc2(gb, 2);
            let y1 = vlc[0].get_vlc2(gb, 2);
            let u = vlc[1].get_vlc2(gb, 2);
            let a2 = vlc[1].get_vlc2(gb, 2);
            let y2 = vlc[0].get_vlc2(gb, 2);
            let v = vlc[1].get_vlc2(gb, 2);
            pred[0] = (y1 + pred[0]) & 0x3ff;
            p.s16(0, x, 0, pred[0]);
            pred[0] = (y2 + pred[0]) & 0x3ff;
            p.s16(0, x + 1, 0, pred[0]);
            pred[1] = (u + pred[1]) & 0x3ff;
            p.s16(1, x / 2, 0, pred[1]);
            pred[2] = (v + pred[2]) & 0x3ff;
            p.s16(2, x / 2, 0, pred[2]);
            pred[3] = (a1 + pred[3]) & 0x3ff;
            p.s16(3, x, 0, pred[3]);
            pred[3] = (a2 + pred[3]) & 0x3ff;
            p.s16(3, x + 1, 0, pred[3]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s16(3, x, y, gb.get_bits(10) as i32);
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x / 2, y, gb.get_bits(10) as i32);
                p.s16(3, x + 1, y, gb.get_bits(10) as i32);
                p.s16(0, x + 1, y, gb.get_bits(10) as i32);
                p.s16(2, x / 2, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred_tl = [0i32; 6];
            let mut pred_l = [0i32; 6];
            let mut pred_t = [0i32; 6];
            for c in 0..3 {
                pred_tl[c] = p.g16(c, 0, y - 1);
                pred_l[c] = pred_tl[c];
            }
            pred_tl[4] = p.g16(3, 0, y - 1);
            pred_l[4] = pred_tl[4];
            for x in (0..w).step_by(2) {
                pred_t[0] = p.g16(0, x, y - 1);
                pred_t[3] = p.g16(0, x + 1, y - 1);
                pred_t[1] = p.g16(1, x / 2, y - 1);
                pred_t[2] = p.g16(2, x / 2, y - 1);
                pred_t[4] = p.g16(3, x, y - 1);
                pred_t[5] = p.g16(3, x + 1, y - 1);
                let a1 = vlc[1].get_vlc2(gb, 2);
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let a2 = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                p.s16(0, x, y, pred_l[0]);
                pred_l[1] = (u + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0x3ff;
                p.s16(1, x / 2, y, pred_l[1]);
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0x3ff;
                p.s16(0, x + 1, y, pred_l[0]);
                pred_l[2] = (v + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0x3ff;
                p.s16(2, x / 2, y, pred_l[2]);
                pred_l[4] = (a1 + ((3 * (pred_t[4] + pred_l[4]) - 2 * pred_tl[4]) >> 2)) & 0x3ff;
                p.s16(3, x, y, pred_l[4]);
                pred_l[4] = (a2 + ((3 * (pred_t[5] + pred_l[4]) - 2 * pred_t[4]) >> 2)) & 0x3ff;
                p.s16(3, x + 1, y, pred_l[4]);
                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[4] = pred_t[5];
            }
        }
    }
}

fn decode_ca2i(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    for y in 0..h {
        if gb.get_bits1() != 0 {
            for x in (0..w).step_by(2) {
                p.s16(3, x, y, gb.get_bits(10) as i32);
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x / 2, y, gb.get_bits(10) as i32);
                p.s16(3, x + 1, y, gb.get_bits(10) as i32);
                p.s16(0, x + 1, y, gb.get_bits(10) as i32);
                p.s16(2, x / 2, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred = [502i32, 512, 512, 502];
            for x in (0..w).step_by(2) {
                let a1 = vlc[1].get_vlc2(gb, 2);
                let y1 = vlc[0].get_vlc2(gb, 2);
                let u = vlc[1].get_vlc2(gb, 2);
                let a2 = vlc[1].get_vlc2(gb, 2);
                let y2 = vlc[0].get_vlc2(gb, 2);
                let v = vlc[1].get_vlc2(gb, 2);
                pred[0] = (y1 + pred[0]) & 0x3ff;
                p.s16(0, x, y, pred[0]);
                pred[0] = (y2 + pred[0]) & 0x3ff;
                p.s16(0, x + 1, y, pred[0]);
                pred[1] = (u + pred[1]) & 0x3ff;
                p.s16(1, x / 2, y, pred[1]);
                pred[2] = (v + pred[2]) & 0x3ff;
                p.s16(2, x / 2, y, pred[2]);
                pred[3] = (a1 + pred[3]) & 0x3ff;
                p.s16(3, x, y, pred[3]);
                pred[3] = (a2 + pred[3]) & 0x3ff;
                p.s16(3, x + 1, y, pred[3]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10-bit RGB planar decoders (GBRAP10 / GBRP10)
// ---------------------------------------------------------------------------

fn decode_rgbx(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    // dst_r -> data[2], dst_g -> data[0], dst_b -> data[1]
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            p.s16(2, x, 0, gb.get_bits(10) as i32);
            p.s16(0, x, 0, gb.get_bits(10) as i32);
            p.s16(1, x, 0, gb.get_bits(10) as i32);
        }
    } else {
        let mut pred = [512i32, 512, 512, 0];
        for x in 0..w {
            let r = vlc[0].get_vlc2(gb, 2);
            let g = vlc[1].get_vlc2(gb, 2);
            let b = vlc[1].get_vlc2(gb, 2);
            pred[0] = (r + pred[0]) & 0x3ff;
            pred[1] = (r + g + pred[1]) & 0x3ff;
            pred[2] = (r + g + b + pred[2]) & 0x3ff;
            p.s16(2, x, 0, pred[0]);
            p.s16(0, x, 0, pred[1]);
            p.s16(1, x, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s16(2, x, y, gb.get_bits(10) as i32);
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];
            pred_tl[0] = p.g16(2, 0, y - 1);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = p.g16(0, 0, y - 1);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = p.g16(1, 0, y - 1);
            pred_l[2] = pred_tl[2];
            for x in 0..w {
                pred_t[0] = p.g16(2, x, y - 1);
                pred_t[1] = p.g16(0, x, y - 1);
                pred_t[2] = p.g16(1, x, y - 1);
                let r = vlc[0].get_vlc2(gb, 2);
                let g = vlc[1].get_vlc2(gb, 2);
                let b = vlc[1].get_vlc2(gb, 2);
                pred_l[0] = (r + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                pred_l[1] = (r + g + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0x3ff;
                pred_l[2] =
                    (r + g + b + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0x3ff;
                p.s16(2, x, y, pred_l[0]);
                p.s16(0, x, y, pred_l[1]);
                p.s16(1, x, y, pred_l[2]);
                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }
    }
}

fn decode_rgbxi(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    for y in 0..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s16(2, x, y, gb.get_bits(10) as i32);
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred = [512i32, 512, 512, 0];
            for x in 0..w {
                let r = vlc[0].get_vlc2(gb, 2);
                let g = vlc[1].get_vlc2(gb, 2);
                let b = vlc[1].get_vlc2(gb, 2);
                pred[0] = (r + pred[0]) & 0x3ff;
                pred[1] = (r + g + pred[1]) & 0x3ff;
                pred[2] = (r + g + b + pred[2]) & 0x3ff;
                p.s16(2, x, y, pred[0]);
                p.s16(0, x, y, pred[1]);
                p.s16(1, x, y, pred[2]);
            }
        }
    }
}

fn decode_argx(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    // dst_r -> data[2], dst_g -> data[0], dst_b -> data[1], dst_a -> data[3]
    let (w, h) = (p.width, p.height);
    if gb.get_bits1() != 0 {
        for x in 0..w {
            p.s16(3, x, 0, gb.get_bits(10) as i32);
            p.s16(2, x, 0, gb.get_bits(10) as i32);
            p.s16(0, x, 0, gb.get_bits(10) as i32);
            p.s16(1, x, 0, gb.get_bits(10) as i32);
        }
    } else {
        let mut pred = [512i32, 512, 512, 512];
        for x in 0..w {
            let a = vlc[1].get_vlc2(gb, 2);
            let r = vlc[0].get_vlc2(gb, 2);
            let g = vlc[1].get_vlc2(gb, 2);
            let b = vlc[1].get_vlc2(gb, 2);
            pred[3] = (a + pred[3]) & 0x3ff;
            pred[0] = (r + pred[0]) & 0x3ff;
            pred[1] = (r + g + pred[1]) & 0x3ff;
            pred[2] = (r + g + b + pred[2]) & 0x3ff;
            p.s16(3, x, 0, pred[3]);
            p.s16(2, x, 0, pred[0]);
            p.s16(0, x, 0, pred[1]);
            p.s16(1, x, 0, pred[2]);
        }
    }
    for y in 1..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s16(3, x, y, gb.get_bits(10) as i32);
                p.s16(2, x, y, gb.get_bits(10) as i32);
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];
            pred_tl[0] = p.g16(2, 0, y - 1);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = p.g16(0, 0, y - 1);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = p.g16(1, 0, y - 1);
            pred_l[2] = pred_tl[2];
            pred_tl[3] = p.g16(3, 0, y - 1);
            pred_l[3] = pred_tl[3];
            for x in 0..w {
                pred_t[0] = p.g16(2, x, y - 1);
                pred_t[1] = p.g16(0, x, y - 1);
                pred_t[2] = p.g16(1, x, y - 1);
                pred_t[3] = p.g16(3, x, y - 1);
                let a = vlc[1].get_vlc2(gb, 2);
                let r = vlc[0].get_vlc2(gb, 2);
                let g = vlc[1].get_vlc2(gb, 2);
                let b = vlc[1].get_vlc2(gb, 2);
                pred_l[3] = (a + ((3 * (pred_t[3] + pred_l[3]) - 2 * pred_tl[3]) >> 2)) & 0x3ff;
                pred_l[0] = (r + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                pred_l[1] = (r + g + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0x3ff;
                pred_l[2] =
                    (r + g + b + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0x3ff;
                p.s16(3, x, y, pred_l[3]);
                p.s16(2, x, y, pred_l[0]);
                p.s16(0, x, y, pred_l[1]);
                p.s16(1, x, y, pred_l[2]);
                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[3] = pred_t[3];
            }
        }
    }
}

fn decode_argxi(p: &mut Planes, gb: &mut GetBitContext, vlc: Vlc2) {
    let (w, h) = (p.width, p.height);
    for y in 0..h {
        if gb.get_bits1() != 0 {
            for x in 0..w {
                p.s16(3, x, y, gb.get_bits(10) as i32);
                p.s16(2, x, y, gb.get_bits(10) as i32);
                p.s16(0, x, y, gb.get_bits(10) as i32);
                p.s16(1, x, y, gb.get_bits(10) as i32);
            }
        } else {
            let mut pred = [512i32, 512, 512, 512];
            for x in 0..w {
                let a = vlc[1].get_vlc2(gb, 2);
                let r = vlc[0].get_vlc2(gb, 2);
                let g = vlc[1].get_vlc2(gb, 2);
                let b = vlc[1].get_vlc2(gb, 2);
                pred[3] = (a + pred[3]) & 0x3ff;
                pred[0] = (r + pred[0]) & 0x3ff;
                pred[1] = (r + g + pred[1]) & 0x3ff;
                pred[2] = (r + g + b + pred[2]) & 0x3ff;
                p.s16(3, x, y, pred[3]);
                p.s16(2, x, y, pred[0]);
                p.s16(0, x, y, pred[1]);
                p.s16(1, x, y, pred[2]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// Which decode function the format selects.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fmt {
    Rgb,
    Rgbi,
    Argx,
    Argxi,
    Rgbx,
    Rgbxi,
    Argb,
    Argbi,
    Aybr,
    Aybri,
    Ybr,
    Ybri,
    Ybr10,
    Ybr10i,
    Ca4p,
    Ca4i,
    Byry,
    Byryi,
    Ybyr,
    C82p,
    C82i,
    Yry10,
    Yry10i,
    Ca2p,
    Ca2i,
}

struct FormatSpec {
    fmt: Fmt,
    pix_fmt: i32,
    table: &'static [SheerTable; 2],
    alt: bool,
}

fn format_spec(format: u32) -> Option<FormatSpec> {
    let f = |fmt, pix_fmt, table, alt| Some(FormatSpec {
        fmt,
        pix_fmt,
        table,
        alt,
    });
    match format {
        x if x == fourcc(b" RGB") => f(Fmt::Rgb, AV_PIX_FMT_RGB0, &RGB, false),
        x if x == fourcc(b" rGB") => f(Fmt::Rgbi, AV_PIX_FMT_RGB0, &RGBI, false),
        x if x == fourcc(b"ARGX") => f(Fmt::Argx, AV_PIX_FMT_GBRAP10, &RGBX, false),
        x if x == fourcc(b"ArGX") => f(Fmt::Argxi, AV_PIX_FMT_GBRAP10, &RGBXI, false),
        x if x == fourcc(b"RGBX") => f(Fmt::Rgbx, AV_PIX_FMT_GBRP10, &RGBX, false),
        x if x == fourcc(b"rGBX") => f(Fmt::Rgbxi, AV_PIX_FMT_GBRP10, &RGBXI, false),
        x if x == fourcc(b"ARGB") => f(Fmt::Argb, AV_PIX_FMT_ARGB, &RGB, false),
        x if x == fourcc(b"ArGB") => f(Fmt::Argbi, AV_PIX_FMT_ARGB, &RGBI, false),
        x if x == fourcc(b"AYBR") => f(Fmt::Aybr, AV_PIX_FMT_YUVA444P, &YBR, true),
        x if x == fourcc(b"AYbR") => f(Fmt::Aybr, AV_PIX_FMT_YUVA444P, &YBR, false),
        x if x == fourcc(b"AyBR") => f(Fmt::Aybri, AV_PIX_FMT_YUVA444P, &YBRI, true),
        x if x == fourcc(b"AybR") => f(Fmt::Aybri, AV_PIX_FMT_YUVA444P, &YBRI, false),
        x if x == fourcc(b" YBR") => f(Fmt::Ybr, AV_PIX_FMT_YUV444P, &YBR, true),
        x if x == fourcc(b" YbR") => f(Fmt::Ybr, AV_PIX_FMT_YUV444P, &YBR, false),
        x if x == fourcc(b" yBR") => f(Fmt::Ybri, AV_PIX_FMT_YUV444P, &YBRI, true),
        x if x == fourcc(b" ybR") => f(Fmt::Ybri, AV_PIX_FMT_YUV444P, &YBRI, false),
        x if x == fourcc(b"YBR\n") => f(Fmt::Ybr10, AV_PIX_FMT_YUV444P10, &YBR10, false),
        x if x == fourcc(b"yBR\n") => f(Fmt::Ybr10i, AV_PIX_FMT_YUV444P10, &YBR10I, false),
        x if x == fourcc(b"CA4p") => f(Fmt::Ca4p, AV_PIX_FMT_YUVA444P10, &YBR10, false),
        x if x == fourcc(b"CA4i") => f(Fmt::Ca4i, AV_PIX_FMT_YUVA444P10, &YBR10I, false),
        x if x == fourcc(b"BYRY") => f(Fmt::Byry, AV_PIX_FMT_YUV422P, &BYRY, false),
        x if x == fourcc(b"BYRy") => f(Fmt::Byryi, AV_PIX_FMT_YUV422P, &BYRYI, false),
        x if x == fourcc(b"YbYr") => f(Fmt::Ybyr, AV_PIX_FMT_YUV422P, &YBYR, false),
        x if x == fourcc(b"C82p") => f(Fmt::C82p, AV_PIX_FMT_YUVA422P, &BYRY, false),
        x if x == fourcc(b"C82i") => f(Fmt::C82i, AV_PIX_FMT_YUVA422P, &BYRYI, false),
        x if x == fourcc(&[0xa2, b'Y', b'R', b'Y']) => {
            f(Fmt::Yry10, AV_PIX_FMT_YUV422P10, &YRY10, false)
        }
        x if x == fourcc(&[0xa2, b'Y', b'R', b'y']) => {
            f(Fmt::Yry10i, AV_PIX_FMT_YUV422P10, &YRY10I, false)
        }
        x if x == fourcc(b"CA2p") => f(Fmt::Ca2p, AV_PIX_FMT_YUVA422P10, &YRY10, false),
        x if x == fourcc(b"CA2i") => f(Fmt::Ca2i, AV_PIX_FMT_YUVA422P10, &YRY10I, false),
        _ => None,
    }
}

/// `MKTAG` read as little-endian 32-bit (the four characters are stored in
/// order).
const fn fourcc(s: &[u8; 4]) -> u32 {
    (s[0] as u32) | ((s[1] as u32) << 8) | ((s[2] as u32) << 16) | ((s[3] as u32) << 24)
}

/// Decoder context (`SheerVideoContext`).
pub struct SheerVideoDecoder {
    format: u32,
    alt: bool,
    vlc: [Option<VlcTable>; 2],
    width: usize,
    height: usize,
    frame: Option<AVFrame>,
    flushed: bool,
}

impl Default for SheerVideoDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SheerVideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            format: 0,
            alt: false,
            vlc: [None, None],
            width: 0,
            height: 0,
            frame: None,
            flushed: false,
        }
    }

    /// Plane layout `(stride, bytes_per_frame)` for a pixel format.
    fn plane_specs(pix_fmt: i32, w: usize, h: usize) -> Vec<(usize, usize)> {
        let chroma_w = w.div_ceil(2);
        match pix_fmt {
            x if x == AV_PIX_FMT_RGB0 || x == AV_PIX_FMT_ARGB => vec![(w * 4, w * 4)],
            x if x == AV_PIX_FMT_GBRAP10 => vec![(w * 2, w * 2); 4],
            x if x == AV_PIX_FMT_GBRP10 => vec![(w * 2, w * 2); 3],
            x if x == AV_PIX_FMT_YUVA444P => vec![(w, w); 4],
            x if x == AV_PIX_FMT_YUV444P => vec![(w, w); 3],
            x if x == AV_PIX_FMT_YUVA444P10 => vec![(w * 2, w * 2); 4],
            x if x == AV_PIX_FMT_YUV444P10 => vec![(w * 2, w * 2); 3],
            x if x == AV_PIX_FMT_YUVA422P => vec![(w, w), (chroma_w, chroma_w), (chroma_w, chroma_w), (w, w)],
            x if x == AV_PIX_FMT_YUV422P => vec![(w, w), (chroma_w, chroma_w), (chroma_w, chroma_w)],
            x if x == AV_PIX_FMT_YUVA422P10 => vec![
                (w * 2, w * 2),
                (chroma_w * 2, chroma_w * 2),
                (chroma_w * 2, chroma_w * 2),
                (w * 2, w * 2),
            ],
            x if x == AV_PIX_FMT_YUV422P10 => vec![
                (w * 2, w * 2),
                (chroma_w * 2, chroma_w * 2),
                (chroma_w * 2, chroma_w * 2),
            ],
            _ => Vec::new(),
        }
    }

    /// `decode_frame()`: decodes one packet into `self.frame`.
    pub fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.len() <= 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tag = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if tag != fourcc(b"Shir") && tag != fourcc(b"Zwak") {
            return Err(AVERROR_INVALIDDATA);
        }

        self.alt = false;
        let format = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
        let spec = format_spec(format).ok_or(AVERROR_PATCHWELCOME)?;

        if self.format != format {
            let t0 = build_vlc(&spec.table[0]);
            let t1 = build_vlc(&spec.table[1]);
            match (t0, t1) {
                (Ok(a), Ok(b)) => {
                    self.vlc = [Some(a), Some(b)];
                }
                _ => {
                    self.format = 0;
                    self.vlc = [None, None];
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            self.format = format;
        }

        if data.len()
            < 20usize.saturating_add(self.width.saturating_mul(self.height) / 16)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let specs = Self::plane_specs(spec.pix_fmt, self.width, self.height);
        if specs.is_empty() {
            return Err(AVERROR_PATCHWELCOME);
        }
        let mut planes = Planes::new(self.width, self.height, &specs);
        let mut gb = GetBitContext::init_get_bits(&data[20..]);
        let vlc: [VlcTable; 2] = [
            self.vlc[0].clone().ok_or(AVERROR_INVALIDDATA)?,
            self.vlc[1].clone().ok_or(AVERROR_INVALIDDATA)?,
        ];
        let v = &vlc;
        match spec.fmt {
            Fmt::Rgb => decode_rgb(&mut planes, &mut gb, v),
            Fmt::Rgbi => decode_rgbi(&mut planes, &mut gb, v),
            Fmt::Argx => decode_argx(&mut planes, &mut gb, v),
            Fmt::Argxi => decode_argxi(&mut planes, &mut gb, v),
            Fmt::Rgbx => decode_rgbx(&mut planes, &mut gb, v),
            Fmt::Rgbxi => decode_rgbxi(&mut planes, &mut gb, v),
            Fmt::Argb => decode_argb(&mut planes, &mut gb, v),
            Fmt::Argbi => decode_argbi(&mut planes, &mut gb, v),
            Fmt::Aybr => decode_aybr(&mut planes, &mut gb, v, spec.alt),
            Fmt::Aybri => decode_aybri(&mut planes, &mut gb, v, spec.alt),
            Fmt::Ybr => decode_ybr(&mut planes, &mut gb, v, spec.alt),
            Fmt::Ybri => decode_ybri(&mut planes, &mut gb, v, spec.alt),
            Fmt::Ybr10 => decode_ybr10(&mut planes, &mut gb, v),
            Fmt::Ybr10i => decode_ybr10i(&mut planes, &mut gb, v),
            Fmt::Ca4p => decode_ca4p(&mut planes, &mut gb, v),
            Fmt::Ca4i => decode_ca4i(&mut planes, &mut gb, v),
            Fmt::Byry => decode_byry(&mut planes, &mut gb, v),
            Fmt::Byryi => decode_byryi(&mut planes, &mut gb, v),
            Fmt::Ybyr => decode_ybyr(&mut planes, &mut gb, v),
            Fmt::C82p => decode_c82p(&mut planes, &mut gb, v),
            Fmt::C82i => decode_c82i(&mut planes, &mut gb, v),
            Fmt::Yry10 => decode_yry10(&mut planes, &mut gb, v),
            Fmt::Yry10i => decode_yry10i(&mut planes, &mut gb, v),
            Fmt::Ca2p => decode_ca2p(&mut planes, &mut gb, v),
            Fmt::Ca2i => decode_ca2i(&mut planes, &mut gb, v),
        }

        let mut f = AVFrame::new();
        f.format = spec.pix_fmt;
        f.width = self.width as i32;
        f.height = self.height as i32;
        for (i, plane) in planes.data.iter().enumerate() {
            f.linesize[i] = planes.stride[i] as i32;
            f.buf[i] = Some(AVBuffer::from_bytes(plane));
        }
        self.frame = Some(f);
        Ok(())
    }
}

impl Decoder for SheerVideoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width.max(0) as usize;
        self.height = par.height.max(0) as usize;
        self.format = 0;
        self.vlc = [None, None];
        self.frame = None;
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => self.decode_packet(pkt.data()),
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.frame.take() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.frame = None;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SHEERVIDEO
    }

    fn name(&self) -> &'static str {
        "sheervideo"
    }
}
