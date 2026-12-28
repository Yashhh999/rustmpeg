//! BitJazz SheerVideo decoder — literal port of `libavcodec/sheervideo.c`
//! (FFmpeg release/9.1, git blob `4d6e9934…`) together with the VLC code
//! length tables of `libavcodec/sheervideodata.h` (blob `5251e75d…`).
//!
//! # Self-contained mapping
//!
//! * `SheerVideoContext` becomes [`SheerVideoContext`]; the per-packet
//!   `decode_frame` dispatch is [`SheerVideoContext::decode_frame`].
//! * The 25 `decode_*` row loops are free functions taking the frame
//!   planes as explicit `&mut [u8]` / `&mut [u16]` slices with row strides
//!   (in samples, i.e. C `linesize` for 8-bit and C `linesize / 2` for
//!   10-bit formats) instead of `AVFrame *` + `GetBitContext *` internals.
//! * `get_bits1` / `get_bits` are [`GetBitContext::get_bits1`] /
//!   [`GetBitContext::get_bits`]; `get_vlc2(gb, s->vlc[i].table, 12, 2)`
//!   is [`get_vlc2`] over the crate's [`VlcTable`].
//! * `build_vlc` is [`build_vlc`] (the `lens[1024]` expansion loop plus
//!   `ff_vlc_init_from_lengths(vlc, 12, count, lens, 1, NULL, 0, 0, 0, 0,
//!   NULL)`).
//! * `AVFrame`/`AVCodecContext` geometry is caller-supplied; the
//!   [`SheerVideoDecoder`] adapter implements the crate's [`Decoder`]
//!   send/receive trait exactly like the other video decoders.
//!
//! # Integer semantics
//!
//! All prediction math is `i32` with C two's-complement semantics: the
//! gradient terms `3 * (pred_T + pred_L) - 2 * pred_TL` and
//! `(pred_L - pred_TL) >> 1` use arithmetic shifts on possibly negative
//! values, and the final `& 0x3ff` / `& 0xff` masks wrap exactly like the
//! C `uint16_t` / `uint8_t` stores. Raw 8-bit reads store through
//! `wrapping_add(128)` where the C code adds 128 into a `uint8_t`.
//!
//! # VLC tables
//!
//! Every `SheerTable` expands to a *complete* prefix code (Kraft sum 1,
//! 256 symbols for the 8-bit residual tables, 1024 for the 10-bit ones,
//! max code length 16 = `SHEER_VLC_BITS` + 4). Consequently `get_vlc2`
//! never returns -1 on any bit pattern and the crate-level invalid-code
//! rewind deviation is unobservable for this codec.
//!
//! # Documented limits
//!
//! * The C decoder allocates frames through `ff_thread_get_buffer` with
//!   aligned linesizes and *uninitialized* padding. This port allocates
//!   tight, zeroed planes. For `RGB0`/`ARGB` the C decoder never writes
//!   the 4th byte of each pixel; the oracle harness installs a zeroing
//!   `get_buffer2` so that byte is deterministically 0, and this port
//!   zero-fills its plane buffers to match.
//! * For 4:2:2 formats with odd `width`, the C `x += 2` loops write one
//!   sample past `width` (into the linesize padding) and read it back on
//!   the next row: the luma scratch column is read as `pred_T[3]` and the
//!   alpha scratch column (C82p/C82i/CA2p/CA2i) as `pred_T[5]`. This port
//!   models both scratch columns explicitly: the luma and alpha plane
//!   strides are `width + (width & 1)` and the extra column is
//!   zero-initialized (it is always written by row 0 before any read, so
//!   the initial value is unobservable).
//! * Frame-threading (`AV_CODEC_CAP_FRAME_THREADS`) is not modelled; the
//!   decoder is synchronous, which is decode-identical for this
//!   intra-only codec.
//! * `avctx->width * avctx->height` is evaluated in `i64` for the
//!   `20 + w*h/16` packet-size guard (C evaluates it in `int`; the
//!   difference is only observable for dimensions that `av_image_check_size`
//!   would reject anyway).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{get_vlc2, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_ARGB, AV_PIX_FMT_GBRAP10LE, AV_PIX_FMT_GBRP10LE, AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUVA422P,
    AV_PIX_FMT_YUVA444P,
};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

/// `SHEER_VLC_BITS`.
pub const SHEER_VLC_BITS: i32 = 12;

/// `AVERROR(EINVAL)` — returned by `ff_thread_get_buffer` for
/// non-positive dimensions (via `av_image_check_size`).
const AVERROR_EINVAL: i32 = -22;

// Native-endian pixel-format aliases for the names used by sheervideo.c
// (LE host). `rustmpeg_util::pixfmt` already exports the `*LE` constants
// for the 10-bit formats; the three missing ones keep their exact
// upstream `AVPixelFormat` enum values.
/// `AV_PIX_FMT_RGB0` (pixfmt.h value 119).
const AV_PIX_FMT_RGB0: i32 = 119;
/// `AV_PIX_FMT_YUVA444P10` == `AV_PIX_FMT_YUVA444P10LE` (91).
const AV_PIX_FMT_YUVA444P10: i32 = 91;
/// `AV_PIX_FMT_YUVA422P10` == `AV_PIX_FMT_YUVA422P10LE` (89).
const AV_PIX_FMT_YUVA422P10: i32 = 89;

/// `MKTAG(a,b,c,d)` — little-endian fourcc packing.
#[must_use]
pub const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from_le_bytes([a, b, c, d])
}

/// `SheerTable` from sheervideodata.h.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SheerTable {
    /// `lens[2 * 15]` — code counts per length, first half ascending
    /// 1..=15, second half descending 15..=1 (the `len == 16` slot is
    /// `nb_16s`).
    pub lens: [u8; 2 * 15],
    /// `nb_16s` — number of 16-bit codes.
    pub nb_16s: u16,
}

/// `rgb[2]` — residual tables for ` RGB` / `ARGB`.
pub const RGB: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 2, 2, 3, 3, 5, 5, 8, 8, 10, 9, 14, 15, 18, 17, 16, 13, 10, 10, 8, 7, 6, 5, 3, 2, 3,
            0, 0, 0,
        ],
        nb_16s: 54,
    },
    SheerTable {
        lens: [
            0, 2, 0, 2, 0, 1, 1, 0, 2, 1, 3, 3, 4, 7, 13, 11, 8, 4, 3, 3, 1, 2, 1, 0, 1, 0, 1, 2, 0,
            0,
        ],
        nb_16s: 180,
    },
];

/// `rgbi[2]` — residual tables for ` rGB` / `ArGB`.
pub const RGBI: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 1, 3, 3, 3, 6, 8, 8, 11, 12, 15, 18, 21, 38, 0, 22, 19, 15, 12, 11, 7, 8, 6, 4, 2,
            3, 0, 0, 0,
        ],
        nb_16s: 0,
    },
    SheerTable {
        lens: [
            1, 0, 1, 1, 1, 1, 2, 1, 2, 4, 3, 5, 5, 6, 12, 14, 6, 6, 5, 3, 3, 3, 2, 1, 1, 2, 0, 1, 0,
            0,
        ],
        nb_16s: 164,
    },
];

/// `ybr[2]` — residual tables for ` YBR` / `AYBR`.
pub const YBR: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 2, 2, 2, 3, 5, 5, 7, 7, 8, 9, 13, 13, 19, 16, 14, 12, 9, 9, 7, 6, 6, 4, 4, 1, 2, 1,
            0, 0,
        ],
        nb_16s: 70,
    },
    SheerTable {
        lens: [
            1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 2, 2, 3, 5, 5, 5, 5, 3, 2, 2, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0,
        ],
        nb_16s: 212,
    },
];

/// `ybyr[2]` — residual tables for `YbYr`.
pub const YBYR: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 2, 2, 3, 3, 5, 5, 8, 8, 10, 10, 13, 15, 19, 18, 15, 12, 10, 10, 8, 7, 6, 5, 3, 2, 3,
            0, 0, 0,
        ],
        nb_16s: 54,
    },
    SheerTable {
        lens: [
            1, 1, 0, 1, 0, 1, 0, 1, 1, 2, 2, 3, 2, 5, 5, 5, 4, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 1, 0, 0,
        ],
        nb_16s: 208,
    },
];

/// `byry[2]` — residual tables for `BYRY` / `C82p`.
pub const BYRY: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 2, 2, 2, 3, 5, 5, 7, 7, 8, 11, 10, 14, 19, 14, 16, 12, 10, 8, 7, 6, 6, 4, 4, 1, 2,
            1, 0, 0,
        ],
        nb_16s: 70,
    },
    SheerTable {
        lens: [
            1, 1, 0, 1, 0, 1, 0, 1, 2, 1, 2, 2, 3, 4, 6, 6, 4, 2, 3, 2, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0,
        ],
        nb_16s: 208,
    },
];

/// `ybr10i[2]` — residual tables for `yBR\n` / `CA4i`.
pub const YBR10I: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 1, 0, 3, 8, 9, 12, 19, 27, 27, 39, 50, 63, 93, 89, 64, 50, 38, 26, 26, 20, 12, 9, 8,
            3, 0, 0, 0, 0,
        ],
        nb_16s: 328,
    },
    SheerTable {
        lens: [
            0, 1, 1, 2, 2, 1, 2, 2, 4, 4, 6, 7, 9, 13, 28, 28, 12, 11, 6, 7, 5, 3, 3, 1, 1, 2, 2, 1,
            0, 0,
        ],
        nb_16s: 860,
    },
];

/// `ybr10[2]` — residual tables for `YBR\n` / `CA4p`.
pub const YBR10: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 0, 1, 6, 6, 8, 12, 18, 21, 27, 29, 36, 47, 71, 72, 46, 36, 29, 27, 21, 17, 13, 7, 7,
            5, 0, 0, 0, 0,
        ],
        nb_16s: 462,
    },
    SheerTable {
        lens: [
            0, 1, 2, 1, 2, 1, 1, 1, 2, 3, 2, 5, 6, 10, 20, 20, 10, 6, 4, 3, 2, 2, 2, 1, 1, 1, 2, 1, 0,
            0,
        ],
        nb_16s: 912,
    },
];

/// `rgbx[2]` — residual tables for `RGBX` / `ARGX`.
pub const RGBX: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 0, 1, 3, 9, 10, 13, 19, 26, 28, 35, 40, 53, 77, 77, 50, 42, 34, 28, 25, 19, 13, 10,
            8, 4, 0, 0, 0, 0,
        ],
        nb_16s: 400,
    },
    SheerTable {
        lens: [
            0, 0, 1, 2, 6, 4, 3, 2, 3, 4, 6, 8, 10, 18, 39, 39, 18, 11, 8, 6, 4, 4, 1, 3, 5, 4, 3, 0,
            0, 0,
        ],
        nb_16s: 812,
    },
];

/// `yry10[2]` — residual tables for `\xa2YRY` / `CA2p`.
pub const YRY10: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 0, 1, 6, 6, 8, 12, 18, 21, 27, 29, 36, 47, 71, 72, 46, 36, 29, 27, 21, 17, 13, 7, 7,
            5, 0, 0, 0, 0,
        ],
        nb_16s: 462,
    },
    SheerTable {
        lens: [
            0, 1, 2, 1, 1, 1, 2, 3, 2, 4, 5, 5, 8, 14, 16, 18, 11, 7, 7, 4, 4, 3, 2, 2, 1, 1, 2, 1, 0,
            0,
        ],
        nb_16s: 896,
    },
];

/// `yry10i[2]` — residual tables for `\xa2YRy` / `CA2i`.
pub const YRY10I: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 1, 0, 3, 8, 9, 12, 19, 27, 27, 40, 48, 64, 93, 89, 65, 49, 38, 26, 26, 20, 12, 9, 8,
            3, 0, 0, 0, 0,
        ],
        nb_16s: 328,
    },
    SheerTable {
        lens: [
            0, 1, 0, 3, 1, 3, 3, 3, 6, 7, 7, 12, 11, 19, 23, 20, 18, 12, 12, 8, 6, 5, 4, 3, 2, 2, 2, 1,
            0, 0,
        ],
        nb_16s: 830,
    },
];

/// `ybri[2]` — residual tables for ` yBR` / `AyBR` / `Ay bR`.
pub const YBRI: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 2, 2, 2, 3, 5, 5, 7, 10, 11, 13, 15, 13, 26, 20, 16, 17, 12, 11, 9, 7, 5, 5, 3, 3, 1,
            1, 0, 0,
        ],
        nb_16s: 32,
    },
    SheerTable {
        lens: [
            1, 0, 1, 0, 1, 1, 0, 2, 1, 2, 2, 2, 3, 6, 6, 5, 6, 3, 2, 2, 2, 1, 2, 0, 1, 1, 0, 0, 1, 0,
        ],
        nb_16s: 202,
    },
];

/// `byryi[2]` — residual tables for `BYRy` / `C82i`.
pub const BYRYI: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 2, 2, 2, 2, 6, 5, 8, 8, 12, 12, 16, 14, 24, 20, 16, 18, 12, 12, 8, 7, 5, 6, 3, 1, 2,
            1, 0, 0,
        ],
        nb_16s: 32,
    },
    SheerTable {
        lens: [
            1, 0, 1, 1, 0, 2, 1, 2, 2, 3, 3, 4, 5, 4, 6, 7, 5, 4, 4, 3, 3, 2, 2, 2, 0, 1, 1, 1, 0, 0,
        ],
        nb_16s: 186,
    },
];

/// `rgbxi[2]` — residual tables for `rGBX` / `ArGX`.
pub const RGBXI: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 1, 3, 2, 3, 4, 6, 16, 23, 27, 29, 24, 29, 76, 78, 29, 21, 29, 27, 23, 15, 7, 4, 3, 2,
            3, 0, 0, 0,
        ],
        nb_16s: 540,
    },
    SheerTable {
        lens: [
            0, 1, 1, 2, 0, 2, 6, 4, 3, 9, 7, 12, 13, 16, 29, 32, 17, 14, 12, 7, 8, 4, 4, 6, 2, 0, 2, 1,
            0, 0,
        ],
        nb_16s: 810,
    },
];

/// `build_vlc` — expand the `SheerTable` into a `lens[1024]` array and
/// build the VLC table with `SHEER_VLC_BITS` first-level bits.
pub fn build_vlc(table: &SheerTable) -> Result<VlcTable, i32> {
    let mut lens = [0u8; 1024];
    let mut count = 0usize;
    let mut cur = 0usize;
    let mut step = 1i32;
    let mut len = 1i32;
    while len > 0 {
        let mut new_count = count;
        if len == 16 {
            new_count += usize::from(table.nb_16s);
            step = -1;
        } else {
            new_count += usize::from(table.lens[cur]);
            cur += 1;
        }
        while count < new_count {
            lens[count] = len as u8;
            count += 1;
        }
        len += step;
    }
    let lens8: Vec<i8> = lens[..count].iter().map(|&l| l as i8).collect();
    VlcTable::init_from_lengths(SHEER_VLC_BITS, &lens8, None, 0)
}

// ---------------------------------------------------------------------------
// Row decoders. Each is a literal transcription of the C function with the
// same name; `ly`/`lu`/… are the C `linesize[i]` (8-bit) or `linesize[i] / 2`
// (10-bit) row strides in samples, and the plane slices are the C
// `p->data[i]` buffers. Offsets advance exactly like the C `dst_* +=`
// pointer arithmetic.
// ---------------------------------------------------------------------------

/// `decode_ca4i` — `CA4i`, YUVA444P10, interleaved rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_ca4i(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    a: &mut [u16],
    ly: usize,
    lu: usize,
    lv: usize,
    la: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    let mut a_off = 0usize;
    for _row in 0..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                a[a_off + x] = gb.get_bits(10) as u16;
                y[y_off + x] = gb.get_bits(10) as u16;
                u[u_off + x] = gb.get_bits(10) as u16;
                v[v_off + x] = gb.get_bits(10) as u16;
            }
        } else {
            let mut pred = [502i32, 512, 512, 502];
            for x in 0..width {
                let a_ = get_vlc2(&vlc[1], gb, 2);
                let y_ = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred[3] = (a_ + pred[3]) & 0x3ff;
                a[a_off + x] = pred[3] as u16;
                pred[0] = (y_ + pred[0]) & 0x3ff;
                y[y_off + x] = pred[0] as u16;
                pred[1] = (u_ + pred[1]) & 0x3ff;
                u[u_off + x] = pred[1] as u16;
                pred[2] = (v_ + pred[2]) & 0x3ff;
                v[v_off + x] = pred[2] as u16;
            }
        }
        y_off += ly;
        u_off += lu;
        v_off += lv;
        a_off += la;
    }
}

/// `decode_ca4p` — `CA4p`, YUVA444P10, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_ca4p(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    a: &mut [u16],
    ly: usize,
    lu: usize,
    lv: usize,
    la: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    let mut a_off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            a[a_off + x] = gb.get_bits(10) as u16;
            y[y_off + x] = gb.get_bits(10) as u16;
            u[u_off + x] = gb.get_bits(10) as u16;
            v[v_off + x] = gb.get_bits(10) as u16;
        }
    } else {
        let mut pred = [502i32, 512, 512, 502];
        for x in 0..width {
            let a_ = get_vlc2(&vlc[1], gb, 2);
            let y_ = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[3] = (a_ + pred[3]) & 0x3ff;
            a[a_off + x] = pred[3] as u16;
            pred[0] = (y_ + pred[0]) & 0x3ff;
            y[y_off + x] = pred[0] as u16;
            pred[1] = (u_ + pred[1]) & 0x3ff;
            u[u_off + x] = pred[1] as u16;
            pred[2] = (v_ + pred[2]) & 0x3ff;
            v[v_off + x] = pred[2] as u16;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;
    a_off += la;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                a[a_off + x] = gb.get_bits(10) as u16;
                y[y_off + x] = gb.get_bits(10) as u16;
                u[u_off + x] = gb.get_bits(10) as u16;
                v[v_off + x] = gb.get_bits(10) as u16;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(y[y_off - ly]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(u[u_off - lu]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(v[v_off - lv]);
            pred_l[2] = pred_tl[2];
            pred_tl[3] = i32::from(a[a_off - la]);
            pred_l[3] = pred_tl[3];

            for x in 0..width {
                pred_t[0] = i32::from(y[y_off - ly + x]);
                pred_t[1] = i32::from(u[u_off - lu + x]);
                pred_t[2] = i32::from(v[v_off - lv + x]);
                pred_t[3] = i32::from(a[a_off - la + x]);

                let a_ = get_vlc2(&vlc[1], gb, 2);
                let y_ = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[3] = (a_ + ((3 * (pred_t[3] + pred_l[3]) - 2 * pred_tl[3]) >> 2)) & 0x3ff;
                a[a_off + x] = pred_l[3] as u16;
                pred_l[0] = (y_ + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                y[y_off + x] = pred_l[0] as u16;
                pred_l[1] = (u_ + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0x3ff;
                u[u_off + x] = pred_l[1] as u16;
                pred_l[2] = (v_ + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0x3ff;
                v[v_off + x] = pred_l[2] as u16;

                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[3] = pred_t[3];
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
        a_off += la;
    }
}

/// `decode_ybr10i` — `yBR\n`, YUV444P10, interleaved rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_ybr10i(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    ly: usize,
    lu: usize,
    lv: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    for _row in 0..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                y[y_off + x] = gb.get_bits(10) as u16;
                u[u_off + x] = gb.get_bits(10) as u16;
                v[v_off + x] = gb.get_bits(10) as u16;
            }
        } else {
            let mut pred = [502i32, 512, 512, 512];
            for x in 0..width {
                let y_ = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred[0] = (y_ + pred[0]) & 0x3ff;
                y[y_off + x] = pred[0] as u16;
                pred[1] = (u_ + pred[1]) & 0x3ff;
                u[u_off + x] = pred[1] as u16;
                pred[2] = (v_ + pred[2]) & 0x3ff;
                v[v_off + x] = pred[2] as u16;
            }
        }
        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_ybr10` — `YBR\n`, YUV444P10, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_ybr10(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    ly: usize,
    lu: usize,
    lv: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            y[y_off + x] = gb.get_bits(10) as u16;
            u[u_off + x] = gb.get_bits(10) as u16;
            v[v_off + x] = gb.get_bits(10) as u16;
        }
    } else {
        let mut pred = [502i32, 512, 512, 512];
        for x in 0..width {
            let y_ = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y_ + pred[0]) & 0x3ff;
            y[y_off + x] = pred[0] as u16;
            pred[1] = (u_ + pred[1]) & 0x3ff;
            u[u_off + x] = pred[1] as u16;
            pred[2] = (v_ + pred[2]) & 0x3ff;
            v[v_off + x] = pred[2] as u16;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                y[y_off + x] = gb.get_bits(10) as u16;
                u[u_off + x] = gb.get_bits(10) as u16;
                v[v_off + x] = gb.get_bits(10) as u16;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(y[y_off - ly]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(u[u_off - lu]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(v[v_off - lv]);
            pred_l[2] = pred_tl[2];

            for x in 0..width {
                pred_t[0] = i32::from(y[y_off - ly + x]);
                pred_t[1] = i32::from(u[u_off - lu + x]);
                pred_t[2] = i32::from(v[v_off - lv + x]);

                let y_ = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y_ + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                y[y_off + x] = pred_l[0] as u16;
                pred_l[1] = (u_ + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0x3ff;
                u[u_off + x] = pred_l[1] as u16;
                pred_l[2] = (v_ + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0x3ff;
                v[v_off + x] = pred_l[2] as u16;

                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_yry10i` — `\xa2YRy`, YUV422P10, interleaved rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_yry10i(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    ly: usize,
    lu: usize,
    lv: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    for _row in 0..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                y[y_off + x] = gb.get_bits(10) as u16;
                u[u_off + x / 2] = gb.get_bits(10) as u16;
                y[y_off + x + 1] = gb.get_bits(10) as u16;
                v[v_off + x / 2] = gb.get_bits(10) as u16;
                x += 2;
            }
        } else {
            let mut pred = [502i32, 512, 512, 0];
            let mut x = 0usize;
            while x < width {
                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred[0] = (y1 + pred[0]) & 0x3ff;
                y[y_off + x] = pred[0] as u16;
                pred[1] = (u_ + pred[1]) & 0x3ff;
                u[u_off + x / 2] = pred[1] as u16;
                pred[0] = (y2 + pred[0]) & 0x3ff;
                y[y_off + x + 1] = pred[0] as u16;
                pred[2] = (v_ + pred[2]) & 0x3ff;
                v[v_off + x / 2] = pred[2] as u16;
                x += 2;
            }
        }
        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_yry10` — `\xa2YRY`, YUV422P10, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_yry10(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    ly: usize,
    lu: usize,
    lv: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    if gb.get_bits1() != 0 {
        let mut x = 0usize;
        while x < width {
            y[y_off + x] = gb.get_bits(10) as u16;
            u[u_off + x / 2] = gb.get_bits(10) as u16;
            y[y_off + x + 1] = gb.get_bits(10) as u16;
            v[v_off + x / 2] = gb.get_bits(10) as u16;
            x += 2;
        }
    } else {
        let mut pred = [502i32, 512, 512, 0];
        let mut x = 0usize;
        while x < width {
            let y1 = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let y2 = get_vlc2(&vlc[0], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y1 + pred[0]) & 0x3ff;
            y[y_off + x] = pred[0] as u16;
            pred[1] = (u_ + pred[1]) & 0x3ff;
            u[u_off + x / 2] = pred[1] as u16;
            pred[0] = (y2 + pred[0]) & 0x3ff;
            y[y_off + x + 1] = pred[0] as u16;
            pred[2] = (v_ + pred[2]) & 0x3ff;
            v[v_off + x / 2] = pred[2] as u16;
            x += 2;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                y[y_off + x] = gb.get_bits(10) as u16;
                u[u_off + x / 2] = gb.get_bits(10) as u16;
                y[y_off + x + 1] = gb.get_bits(10) as u16;
                v[v_off + x / 2] = gb.get_bits(10) as u16;
                x += 2;
            }
        } else {
            let mut pred_tl = [0i32; 6];
            let mut pred_l = [0i32; 6];
            let mut pred_t = [0i32; 6];

            pred_tl[0] = i32::from(y[y_off - ly]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(u[u_off - lu]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(v[v_off - lv]);
            pred_l[2] = pred_tl[2];

            let mut x = 0usize;
            while x < width {
                pred_t[0] = i32::from(y[y_off - ly + x]);
                pred_t[3] = i32::from(y[y_off - ly + x + 1]);
                pred_t[1] = i32::from(u[u_off - lu + x / 2]);
                pred_t[2] = i32::from(v[v_off - lv + x / 2]);

                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                y[y_off + x] = pred_l[0] as u16;
                pred_l[1] = (u_ + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0x3ff;
                u[u_off + x / 2] = pred_l[1] as u16;
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0x3ff;
                y[y_off + x + 1] = pred_l[0] as u16;
                pred_l[2] = (v_ + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0x3ff;
                v[v_off + x / 2] = pred_l[2] as u16;

                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                x += 2;
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_ca2i` — `CA2i`, YUVA422P10, interleaved rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_ca2i(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    a: &mut [u16],
    ly: usize,
    lu: usize,
    lv: usize,
    la: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    let mut a_off = 0usize;
    for _row in 0..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                a[a_off + x] = gb.get_bits(10) as u16;
                y[y_off + x] = gb.get_bits(10) as u16;
                u[u_off + x / 2] = gb.get_bits(10) as u16;
                a[a_off + x + 1] = gb.get_bits(10) as u16;
                y[y_off + x + 1] = gb.get_bits(10) as u16;
                v[v_off + x / 2] = gb.get_bits(10) as u16;
                x += 2;
            }
        } else {
            let mut pred = [502i32, 512, 512, 502];
            let mut x = 0usize;
            while x < width {
                let a1 = get_vlc2(&vlc[1], gb, 2);
                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let a2 = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred[0] = (y1 + pred[0]) & 0x3ff;
                y[y_off + x] = pred[0] as u16;
                pred[1] = (u_ + pred[1]) & 0x3ff;
                u[u_off + x / 2] = pred[1] as u16;
                pred[0] = (y2 + pred[0]) & 0x3ff;
                y[y_off + x + 1] = pred[0] as u16;
                pred[3] = (a1 + pred[3]) & 0x3ff;
                a[a_off + x] = pred[3] as u16;
                pred[2] = (v_ + pred[2]) & 0x3ff;
                v[v_off + x / 2] = pred[2] as u16;
                pred[3] = (a2 + pred[3]) & 0x3ff;
                a[a_off + x + 1] = pred[3] as u16;
                x += 2;
            }
        }
        y_off += ly;
        u_off += lu;
        v_off += lv;
        a_off += la;
    }
}

/// `decode_ca2p` — `CA2p`, YUVA422P10, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_ca2p(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    a: &mut [u16],
    ly: usize,
    lu: usize,
    lv: usize,
    la: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    let mut a_off = 0usize;
    if gb.get_bits1() != 0 {
        let mut x = 0usize;
        while x < width {
            a[a_off + x] = gb.get_bits(10) as u16;
            y[y_off + x] = gb.get_bits(10) as u16;
            u[u_off + x / 2] = gb.get_bits(10) as u16;
            a[a_off + x + 1] = gb.get_bits(10) as u16;
            y[y_off + x + 1] = gb.get_bits(10) as u16;
            v[v_off + x / 2] = gb.get_bits(10) as u16;
            x += 2;
        }
    } else {
        let mut pred = [502i32, 512, 512, 502];
        let mut x = 0usize;
        while x < width {
            let a1 = get_vlc2(&vlc[1], gb, 2);
            let y1 = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let a2 = get_vlc2(&vlc[1], gb, 2);
            let y2 = get_vlc2(&vlc[0], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y1 + pred[0]) & 0x3ff;
            y[y_off + x] = pred[0] as u16;
            pred[1] = (u_ + pred[1]) & 0x3ff;
            u[u_off + x / 2] = pred[1] as u16;
            pred[0] = (y2 + pred[0]) & 0x3ff;
            y[y_off + x + 1] = pred[0] as u16;
            pred[3] = (a1 + pred[3]) & 0x3ff;
            a[a_off + x] = pred[3] as u16;
            pred[2] = (v_ + pred[2]) & 0x3ff;
            v[v_off + x / 2] = pred[2] as u16;
            pred[3] = (a2 + pred[3]) & 0x3ff;
            a[a_off + x + 1] = pred[3] as u16;
            x += 2;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;
    a_off += la;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                a[a_off + x] = gb.get_bits(10) as u16;
                y[y_off + x] = gb.get_bits(10) as u16;
                u[u_off + x / 2] = gb.get_bits(10) as u16;
                a[a_off + x + 1] = gb.get_bits(10) as u16;
                y[y_off + x + 1] = gb.get_bits(10) as u16;
                v[v_off + x / 2] = gb.get_bits(10) as u16;
                x += 2;
            }
        } else {
            let mut pred_tl = [0i32; 6];
            let mut pred_l = [0i32; 6];
            let mut pred_t = [0i32; 6];

            pred_tl[0] = i32::from(y[y_off - ly]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(u[u_off - lu]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(v[v_off - lv]);
            pred_l[2] = pred_tl[2];
            pred_tl[4] = i32::from(a[a_off - la]);
            pred_l[4] = pred_tl[4];

            let mut x = 0usize;
            while x < width {
                pred_t[0] = i32::from(y[y_off - ly + x]);
                pred_t[3] = i32::from(y[y_off - ly + x + 1]);
                pred_t[1] = i32::from(u[u_off - lu + x / 2]);
                pred_t[2] = i32::from(v[v_off - lv + x / 2]);
                pred_t[4] = i32::from(a[a_off - la + x]);
                pred_t[5] = i32::from(a[a_off - la + x + 1]);

                let a1 = get_vlc2(&vlc[1], gb, 2);
                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let a2 = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                y[y_off + x] = pred_l[0] as u16;
                pred_l[1] = (u_ + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0x3ff;
                u[u_off + x / 2] = pred_l[1] as u16;
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0x3ff;
                y[y_off + x + 1] = pred_l[0] as u16;
                pred_l[2] = (v_ + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0x3ff;
                v[v_off + x / 2] = pred_l[2] as u16;
                pred_l[4] = (a1 + ((3 * (pred_t[4] + pred_l[4]) - 2 * pred_tl[4]) >> 2)) & 0x3ff;
                a[a_off + x] = pred_l[4] as u16;
                pred_l[4] = (a2 + ((3 * (pred_t[5] + pred_l[4]) - 2 * pred_t[4]) >> 2)) & 0x3ff;
                a[a_off + x + 1] = pred_l[4] as u16;

                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[4] = pred_t[5];
                x += 2;
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
        a_off += la;
    }
}

/// `decode_c82i` — `C82i`, YUVA422P, interleaved rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_c82i(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    a: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    la: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    let mut a_off = 0usize;
    for _row in 0..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                a[a_off + x] = gb.get_bits(8) as u8;
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x / 2] = gb.get_bits(8) as u8;
                a[a_off + x + 1] = gb.get_bits(8) as u8;
                y[y_off + x + 1] = gb.get_bits(8) as u8;
                v[v_off + x / 2] = gb.get_bits(8) as u8;
                x += 2;
            }
        } else {
            let mut pred = [125i32, -128, -128, 125];
            let mut x = 0usize;
            while x < width {
                let a1 = get_vlc2(&vlc[1], gb, 2);
                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let a2 = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred[0] = (y1 + pred[0]) & 0xff;
                y[y_off + x] = pred[0] as u8;
                pred[0] = (y2 + pred[0]) & 0xff;
                y[y_off + x + 1] = pred[0] as u8;
                pred[1] = (u_ + pred[1]) & 0xff;
                u[u_off + x / 2] = pred[1] as u8;
                pred[2] = (v_ + pred[2]) & 0xff;
                v[v_off + x / 2] = pred[2] as u8;
                pred[3] = (a1 + pred[3]) & 0xff;
                a[a_off + x] = pred[3] as u8;
                pred[3] = (a2 + pred[3]) & 0xff;
                a[a_off + x + 1] = pred[3] as u8;
                x += 2;
            }
        }
        y_off += ly;
        u_off += lu;
        v_off += lv;
        a_off += la;
    }
}

/// `decode_c82p` — `C82p`, YUVA422P, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_c82p(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    a: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    la: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    let mut a_off = 0usize;
    if gb.get_bits1() != 0 {
        let mut x = 0usize;
        while x < width {
            a[a_off + x] = gb.get_bits(8) as u8;
            y[y_off + x] = gb.get_bits(8) as u8;
            u[u_off + x / 2] = gb.get_bits(8) as u8;
            a[a_off + x + 1] = gb.get_bits(8) as u8;
            y[y_off + x + 1] = gb.get_bits(8) as u8;
            v[v_off + x / 2] = gb.get_bits(8) as u8;
            x += 2;
        }
    } else {
        let mut pred = [125i32, -128, -128, 125];
        let mut x = 0usize;
        while x < width {
            let a1 = get_vlc2(&vlc[1], gb, 2);
            let y1 = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let a2 = get_vlc2(&vlc[1], gb, 2);
            let y2 = get_vlc2(&vlc[0], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y1 + pred[0]) & 0xff;
            y[y_off + x] = pred[0] as u8;
            pred[1] = (u_ + pred[1]) & 0xff;
            u[u_off + x / 2] = pred[1] as u8;
            pred[0] = (y2 + pred[0]) & 0xff;
            y[y_off + x + 1] = pred[0] as u8;
            pred[3] = (a1 + pred[3]) & 0xff;
            a[a_off + x] = pred[3] as u8;
            pred[2] = (v_ + pred[2]) & 0xff;
            v[v_off + x / 2] = pred[2] as u8;
            pred[3] = (a2 + pred[3]) & 0xff;
            a[a_off + x + 1] = pred[3] as u8;
            x += 2;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;
    a_off += la;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                a[a_off + x] = gb.get_bits(8) as u8;
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x / 2] = gb.get_bits(8) as u8;
                a[a_off + x + 1] = gb.get_bits(8) as u8;
                y[y_off + x + 1] = gb.get_bits(8) as u8;
                v[v_off + x / 2] = gb.get_bits(8) as u8;
                x += 2;
            }
        } else {
            let mut pred_tl = [0i32; 6];
            let mut pred_l = [0i32; 6];
            let mut pred_t = [0i32; 6];

            pred_tl[0] = i32::from(y[y_off - ly]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(u[u_off - lu]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(v[v_off - lv]);
            pred_l[2] = pred_tl[2];
            pred_tl[4] = i32::from(a[a_off - la]);
            pred_l[4] = pred_tl[4];

            let mut x = 0usize;
            while x < width {
                pred_t[0] = i32::from(y[y_off - ly + x]);
                pred_t[3] = i32::from(y[y_off - ly + x + 1]);
                pred_t[1] = i32::from(u[u_off - lu + x / 2]);
                pred_t[2] = i32::from(v[v_off - lv + x / 2]);
                pred_t[4] = i32::from(a[a_off - la + x]);
                pred_t[5] = i32::from(a[a_off - la + x + 1]);

                let a1 = get_vlc2(&vlc[1], gb, 2);
                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let a2 = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                y[y_off + x] = pred_l[0] as u8;
                pred_l[1] = (u_ + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0xff;
                u[u_off + x / 2] = pred_l[1] as u8;
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0xff;
                y[y_off + x + 1] = pred_l[0] as u8;
                pred_l[2] = (v_ + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0xff;
                v[v_off + x / 2] = pred_l[2] as u8;
                pred_l[4] = (a1 + ((3 * (pred_t[4] + pred_l[4]) - 2 * pred_tl[4]) >> 2)) & 0xff;
                a[a_off + x] = pred_l[4] as u8;
                pred_l[4] = (a2 + ((3 * (pred_t[5] + pred_l[4]) - 2 * pred_t[4]) >> 2)) & 0xff;
                a[a_off + x + 1] = pred_l[4] as u8;

                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[4] = pred_t[5];
                x += 2;
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
        a_off += la;
    }
}

/// `decode_ybyr` — `YbYr`, YUV422P, progressive rows (u/v biased +128).
#[allow(clippy::too_many_arguments)]
pub fn decode_ybyr(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    if gb.get_bits1() != 0 {
        let mut x = 0usize;
        while x < width {
            y[y_off + x] = gb.get_bits(8) as u8;
            u[u_off + x / 2] = (gb.get_bits(8) as u8).wrapping_add(128);
            y[y_off + x + 1] = gb.get_bits(8) as u8;
            v[v_off + x / 2] = (gb.get_bits(8) as u8).wrapping_add(128);
            x += 2;
        }
    } else {
        let mut pred = [-128i32, 128, 128, 0];
        let mut x = 0usize;
        while x < width {
            let y1 = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let y2 = get_vlc2(&vlc[0], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y1 + pred[0]) & 0xff;
            y[y_off + x] = pred[0] as u8;
            pred[1] = (u_ + pred[1]) & 0xff;
            u[u_off + x / 2] = pred[1] as u8;
            pred[0] = (y2 + pred[0]) & 0xff;
            y[y_off + x + 1] = pred[0] as u8;
            pred[2] = (v_ + pred[2]) & 0xff;
            v[v_off + x / 2] = pred[2] as u8;
            x += 2;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x / 2] = (gb.get_bits(8) as u8).wrapping_add(128);
                y[y_off + x + 1] = gb.get_bits(8) as u8;
                v[v_off + x / 2] = (gb.get_bits(8) as u8).wrapping_add(128);
                x += 2;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(y[y_off - ly]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(u[u_off - lu]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(v[v_off - lv]);
            pred_l[2] = pred_tl[2];

            let mut x = 0usize;
            while x < width {
                pred_t[0] = i32::from(y[y_off - ly + x]);
                pred_t[3] = i32::from(y[y_off - ly + x + 1]);
                pred_t[1] = i32::from(u[u_off - lu + x / 2]);
                pred_t[2] = i32::from(v[v_off - lv + x / 2]);

                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                y[y_off + x] = pred_l[0] as u8;
                pred_l[1] = (u_ + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0xff;
                u[u_off + x / 2] = pred_l[1] as u8;
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0xff;
                y[y_off + x + 1] = pred_l[0] as u8;
                pred_l[2] = (v_ + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0xff;
                v[v_off + x / 2] = pred_l[2] as u8;

                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                x += 2;
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_byryi` — `BYRy`, YUV422P, interleaved rows (left predictor).
#[allow(clippy::too_many_arguments)]
pub fn decode_byryi(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    if gb.get_bits1() != 0 {
        let mut x = 0usize;
        while x < width {
            y[y_off + x] = gb.get_bits(8) as u8;
            u[u_off + x / 2] = gb.get_bits(8) as u8;
            y[y_off + x + 1] = gb.get_bits(8) as u8;
            v[v_off + x / 2] = gb.get_bits(8) as u8;
            x += 2;
        }
    } else {
        let mut pred = [125i32, -128, -128, 0];
        let mut x = 0usize;
        while x < width {
            let y1 = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let y2 = get_vlc2(&vlc[0], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y1 + pred[0]) & 0xff;
            y[y_off + x] = pred[0] as u8;
            pred[1] = (u_ + pred[1]) & 0xff;
            u[u_off + x / 2] = pred[1] as u8;
            pred[0] = (y2 + pred[0]) & 0xff;
            y[y_off + x + 1] = pred[0] as u8;
            pred[2] = (v_ + pred[2]) & 0xff;
            v[v_off + x / 2] = pred[2] as u8;
            x += 2;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x / 2] = gb.get_bits(8) as u8;
                y[y_off + x + 1] = gb.get_bits(8) as u8;
                v[v_off + x / 2] = gb.get_bits(8) as u8;
                x += 2;
            }
        } else {
            let mut pred_l = [0i32; 4];

            pred_l[0] = i32::from(y[y_off - ly]);
            pred_l[1] = i32::from(u[u_off - lu]);
            pred_l[2] = i32::from(v[v_off - lv]);

            let mut x = 0usize;
            while x < width {
                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y1 + pred_l[0]) & 0xff;
                y[y_off + x] = pred_l[0] as u8;
                pred_l[1] = (u_ + pred_l[1]) & 0xff;
                u[u_off + x / 2] = pred_l[1] as u8;
                pred_l[0] = (y2 + pred_l[0]) & 0xff;
                y[y_off + x + 1] = pred_l[0] as u8;
                pred_l[2] = (v_ + pred_l[2]) & 0xff;
                v[v_off + x / 2] = pred_l[2] as u8;
                x += 2;
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_byry` — `BYRY`, YUV422P, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_byry(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    if gb.get_bits1() != 0 {
        let mut x = 0usize;
        while x < width {
            y[y_off + x] = gb.get_bits(8) as u8;
            u[u_off + x / 2] = gb.get_bits(8) as u8;
            y[y_off + x + 1] = gb.get_bits(8) as u8;
            v[v_off + x / 2] = gb.get_bits(8) as u8;
            x += 2;
        }
    } else {
        let mut pred = [125i32, -128, -128, 0];
        let mut x = 0usize;
        while x < width {
            let y1 = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let y2 = get_vlc2(&vlc[0], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y1 + pred[0]) & 0xff;
            y[y_off + x] = pred[0] as u8;
            pred[1] = (u_ + pred[1]) & 0xff;
            u[u_off + x / 2] = pred[1] as u8;
            pred[0] = (y2 + pred[0]) & 0xff;
            y[y_off + x + 1] = pred[0] as u8;
            pred[2] = (v_ + pred[2]) & 0xff;
            v[v_off + x / 2] = pred[2] as u8;
            x += 2;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            let mut x = 0usize;
            while x < width {
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x / 2] = gb.get_bits(8) as u8;
                y[y_off + x + 1] = gb.get_bits(8) as u8;
                v[v_off + x / 2] = gb.get_bits(8) as u8;
                x += 2;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(y[y_off - ly]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(u[u_off - lu]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(v[v_off - lv]);
            pred_l[2] = pred_tl[2];

            let mut x = 0usize;
            while x < width {
                pred_t[0] = i32::from(y[y_off - ly + x]);
                pred_t[3] = i32::from(y[y_off - ly + x + 1]);
                pred_t[1] = i32::from(u[u_off - lu + x / 2]);
                pred_t[2] = i32::from(v[v_off - lv + x / 2]);

                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                y[y_off + x] = pred_l[0] as u8;
                pred_l[1] = (u_ + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0xff;
                u[u_off + x / 2] = pred_l[1] as u8;
                pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0xff;
                y[y_off + x + 1] = pred_l[0] as u8;
                pred_l[2] = (v_ + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0xff;
                v[v_off + x / 2] = pred_l[2] as u8;

                pred_tl[0] = pred_t[3];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                x += 2;
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_ybri` — ` yBR`, YUV444P, interleaved rows (left predictor).
#[allow(clippy::too_many_arguments)]
pub fn decode_ybri(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    alt: i32,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            y[y_off + x] = gb.get_bits(8) as u8;
            u[u_off + x] = gb.get_bits(8) as u8;
            v[v_off + x] = gb.get_bits(8) as u8;
        }
    } else {
        let mut pred = [if alt != 0 { 125 } else { -146 }, -128, -128, -128];
        for x in 0..width {
            let y_ = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y_ + pred[0]) & 0xff;
            y[y_off + x] = pred[0] as u8;
            pred[1] = (u_ + pred[1]) & 0xff;
            u[u_off + x] = pred[1] as u8;
            pred[2] = (v_ + pred[2]) & 0xff;
            v[v_off + x] = pred[2] as u8;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x] = gb.get_bits(8) as u8;
                v[v_off + x] = gb.get_bits(8) as u8;
            }
        } else {
            let mut pred_l = [0i32; 4];

            pred_l[0] = i32::from(y[y_off - ly]);
            pred_l[1] = i32::from(u[u_off - lu]);
            pred_l[2] = i32::from(v[v_off - lv]);

            for x in 0..width {
                let y_ = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y_ + pred_l[0]) & 0xff;
                y[y_off + x] = pred_l[0] as u8;
                pred_l[1] = (u_ + pred_l[1]) & 0xff;
                u[u_off + x] = pred_l[1] as u8;
                pred_l[2] = (v_ + pred_l[2]) & 0xff;
                v[v_off + x] = pred_l[2] as u8;
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_ybr` — ` YBR`, YUV444P, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_ybr(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    alt: i32,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            y[y_off + x] = gb.get_bits(8) as u8;
            u[u_off + x] = gb.get_bits(8) as u8;
            v[v_off + x] = gb.get_bits(8) as u8;
        }
    } else {
        let mut pred = [if alt != 0 { 125 } else { -146 }, -128, -128, -128];
        for x in 0..width {
            let y_ = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (y_ + pred[0]) & 0xff;
            y[y_off + x] = pred[0] as u8;
            pred[1] = (u_ + pred[1]) & 0xff;
            u[u_off + x] = pred[1] as u8;
            pred[2] = (v_ + pred[2]) & 0xff;
            v[v_off + x] = pred[2] as u8;
        }
    }

    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x] = gb.get_bits(8) as u8;
                v[v_off + x] = gb.get_bits(8) as u8;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(y[y_off - ly]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(u[u_off - lu]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(v[v_off - lv]);
            pred_l[2] = pred_tl[2];

            for x in 0..width {
                pred_t[0] = i32::from(y[y_off - ly + x]);
                pred_t[1] = i32::from(u[u_off - lu + x]);
                pred_t[2] = i32::from(v[v_off - lv + x]);

                let y_ = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (y_ + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                y[y_off + x] = pred_l[0] as u8;
                pred_l[1] = (u_ + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0xff;
                u[u_off + x] = pred_l[1] as u8;
                pred_l[2] = (v_ + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0xff;
                v[v_off + x] = pred_l[2] as u8;

                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }

        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_aybri` — `Ay bR`, YUVA444P, interleaved rows (left predictor).
#[allow(clippy::too_many_arguments)]
pub fn decode_aybri(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    a: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    la: usize,
    alt: i32,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    let mut a_off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            a[a_off + x] = gb.get_bits(8) as u8;
            y[y_off + x] = gb.get_bits(8) as u8;
            u[u_off + x] = gb.get_bits(8) as u8;
            v[v_off + x] = gb.get_bits(8) as u8;
        }
    } else {
        let mut pred = [125i32, if alt != 0 { 125 } else { -146 }, -128, -128];
        for x in 0..width {
            let a_ = get_vlc2(&vlc[1], gb, 2);
            let y_ = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (a_ + pred[0]) & 0xff;
            a[a_off + x] = pred[0] as u8;
            pred[1] = (y_ + pred[1]) & 0xff;
            y[y_off + x] = pred[1] as u8;
            pred[2] = (u_ + pred[2]) & 0xff;
            u[u_off + x] = pred[2] as u8;
            pred[3] = (v_ + pred[3]) & 0xff;
            v[v_off + x] = pred[3] as u8;
        }
    }

    a_off += la;
    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                a[a_off + x] = gb.get_bits(8) as u8;
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x] = gb.get_bits(8) as u8;
                v[v_off + x] = gb.get_bits(8) as u8;
            }
        } else {
            let mut pred_l = [0i32; 4];

            pred_l[0] = i32::from(a[a_off - la]);
            pred_l[1] = i32::from(y[y_off - ly]);
            pred_l[2] = i32::from(u[u_off - lu]);
            pred_l[3] = i32::from(v[v_off - lv]);

            for x in 0..width {
                let a_ = get_vlc2(&vlc[1], gb, 2);
                let y_ = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (a_ + pred_l[0]) & 0xff;
                a[a_off + x] = pred_l[0] as u8;
                pred_l[1] = (y_ + pred_l[1]) & 0xff;
                y[y_off + x] = pred_l[1] as u8;
                pred_l[2] = (u_ + pred_l[2]) & 0xff;
                u[u_off + x] = pred_l[2] as u8;
                pred_l[3] = (v_ + pred_l[3]) & 0xff;
                v[v_off + x] = pred_l[3] as u8;
            }
        }

        a_off += la;
        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_aybr` — `AYBR`/`AyBR`, YUVA444P, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_aybr(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    a: &mut [u8],
    ly: usize,
    lu: usize,
    lv: usize,
    la: usize,
    alt: i32,
    vlc: &[VlcTable; 2],
) {
    let mut y_off = 0usize;
    let mut u_off = 0usize;
    let mut v_off = 0usize;
    let mut a_off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            a[a_off + x] = gb.get_bits(8) as u8;
            y[y_off + x] = gb.get_bits(8) as u8;
            u[u_off + x] = gb.get_bits(8) as u8;
            v[v_off + x] = gb.get_bits(8) as u8;
        }
    } else {
        let mut pred = [125i32, if alt != 0 { 125 } else { -146 }, -128, -128];
        for x in 0..width {
            let a_ = get_vlc2(&vlc[1], gb, 2);
            let y_ = get_vlc2(&vlc[0], gb, 2);
            let u_ = get_vlc2(&vlc[1], gb, 2);
            let v_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (a_ + pred[0]) & 0xff;
            a[a_off + x] = pred[0] as u8;
            pred[1] = (y_ + pred[1]) & 0xff;
            y[y_off + x] = pred[1] as u8;
            pred[2] = (u_ + pred[2]) & 0xff;
            u[u_off + x] = pred[2] as u8;
            pred[3] = (v_ + pred[3]) & 0xff;
            v[v_off + x] = pred[3] as u8;
        }
    }

    a_off += la;
    y_off += ly;
    u_off += lu;
    v_off += lv;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                a[a_off + x] = gb.get_bits(8) as u8;
                y[y_off + x] = gb.get_bits(8) as u8;
                u[u_off + x] = gb.get_bits(8) as u8;
                v[v_off + x] = gb.get_bits(8) as u8;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(a[a_off - la]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(y[y_off - ly]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(u[u_off - lu]);
            pred_l[2] = pred_tl[2];
            pred_tl[3] = i32::from(v[v_off - lv]);
            pred_l[3] = pred_tl[3];

            for x in 0..width {
                pred_t[0] = i32::from(a[a_off - la + x]);
                pred_t[1] = i32::from(y[y_off - ly + x]);
                pred_t[2] = i32::from(u[u_off - lu + x]);
                pred_t[3] = i32::from(v[v_off - lv + x]);

                let a_ = get_vlc2(&vlc[1], gb, 2);
                let y_ = get_vlc2(&vlc[0], gb, 2);
                let u_ = get_vlc2(&vlc[1], gb, 2);
                let v_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (a_ + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                a[a_off + x] = pred_l[0] as u8;
                pred_l[1] = (y_ + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0xff;
                y[y_off + x] = pred_l[1] as u8;
                pred_l[2] = (u_ + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0xff;
                u[u_off + x] = pred_l[2] as u8;
                pred_l[3] = (v_ + ((3 * (pred_t[3] + pred_l[3]) - 2 * pred_tl[3]) >> 2)) & 0xff;
                v[v_off + x] = pred_l[3] as u8;

                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[3] = pred_t[3];
            }
        }

        a_off += la;
        y_off += ly;
        u_off += lu;
        v_off += lv;
    }
}

/// `decode_argxi` — `ArGX`, GBRAP10, interleaved rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_argxi(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    r: &mut [u16],
    g: &mut [u16],
    b: &mut [u16],
    a: &mut [u16],
    lr: usize,
    lg: usize,
    lb: usize,
    la: usize,
    vlc: &[VlcTable; 2],
) {
    let mut r_off = 0usize;
    let mut g_off = 0usize;
    let mut b_off = 0usize;
    let mut a_off = 0usize;
    for _row in 0..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                a[a_off + x] = gb.get_bits(10) as u16;
                r[r_off + x] = gb.get_bits(10) as u16;
                g[g_off + x] = gb.get_bits(10) as u16;
                b[b_off + x] = gb.get_bits(10) as u16;
            }
        } else {
            let mut pred = [512i32, 512, 512, 512];
            for x in 0..width {
                let a_ = get_vlc2(&vlc[1], gb, 2);
                let r_ = get_vlc2(&vlc[0], gb, 2);
                let g_ = get_vlc2(&vlc[1], gb, 2);
                let b_ = get_vlc2(&vlc[1], gb, 2);

                pred[3] = (a_ + pred[3]) & 0x3ff;
                a[a_off + x] = pred[3] as u16;
                pred[0] = (r_ + pred[0]) & 0x3ff;
                r[r_off + x] = pred[0] as u16;
                pred[1] = (r_ + g_ + pred[1]) & 0x3ff;
                g[g_off + x] = pred[1] as u16;
                pred[2] = (r_ + g_ + b_ + pred[2]) & 0x3ff;
                b[b_off + x] = pred[2] as u16;
            }
        }
        r_off += lr;
        g_off += lg;
        b_off += lb;
        a_off += la;
    }
}

/// `decode_argx` — `ARGX`, GBRAP10, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_argx(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    r: &mut [u16],
    g: &mut [u16],
    b: &mut [u16],
    a: &mut [u16],
    lr: usize,
    lg: usize,
    lb: usize,
    la: usize,
    vlc: &[VlcTable; 2],
) {
    let mut r_off = 0usize;
    let mut g_off = 0usize;
    let mut b_off = 0usize;
    let mut a_off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            a[a_off + x] = gb.get_bits(10) as u16;
            r[r_off + x] = gb.get_bits(10) as u16;
            g[g_off + x] = gb.get_bits(10) as u16;
            b[b_off + x] = gb.get_bits(10) as u16;
        }
    } else {
        let mut pred = [512i32, 512, 512, 512];
        for x in 0..width {
            let a_ = get_vlc2(&vlc[1], gb, 2);
            let r_ = get_vlc2(&vlc[0], gb, 2);
            let g_ = get_vlc2(&vlc[1], gb, 2);
            let b_ = get_vlc2(&vlc[1], gb, 2);

            pred[3] = (a_ + pred[3]) & 0x3ff;
            a[a_off + x] = pred[3] as u16;
            pred[0] = (r_ + pred[0]) & 0x3ff;
            r[r_off + x] = pred[0] as u16;
            pred[1] = (r_ + g_ + pred[1]) & 0x3ff;
            g[g_off + x] = pred[1] as u16;
            pred[2] = (r_ + g_ + b_ + pred[2]) & 0x3ff;
            b[b_off + x] = pred[2] as u16;
        }
    }

    r_off += lr;
    g_off += lg;
    b_off += lb;
    a_off += la;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                a[a_off + x] = gb.get_bits(10) as u16;
                r[r_off + x] = gb.get_bits(10) as u16;
                g[g_off + x] = gb.get_bits(10) as u16;
                b[b_off + x] = gb.get_bits(10) as u16;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(r[r_off - lr]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(g[g_off - lg]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(b[b_off - lb]);
            pred_l[2] = pred_tl[2];
            pred_tl[3] = i32::from(a[a_off - la]);
            pred_l[3] = pred_tl[3];

            for x in 0..width {
                pred_t[0] = i32::from(r[r_off - lr + x]);
                pred_t[1] = i32::from(g[g_off - lg + x]);
                pred_t[2] = i32::from(b[b_off - lb + x]);
                pred_t[3] = i32::from(a[a_off - la + x]);

                let a_ = get_vlc2(&vlc[1], gb, 2);
                let r_ = get_vlc2(&vlc[0], gb, 2);
                let g_ = get_vlc2(&vlc[1], gb, 2);
                let b_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[3] = (a_ + ((3 * (pred_t[3] + pred_l[3]) - 2 * pred_tl[3]) >> 2)) & 0x3ff;
                a[a_off + x] = pred_l[3] as u16;
                pred_l[0] = (r_ + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                r[r_off + x] = pred_l[0] as u16;
                pred_l[1] = (r_ + g_ + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0x3ff;
                g[g_off + x] = pred_l[1] as u16;
                pred_l[2] = (r_ + g_ + b_ + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2))
                    & 0x3ff;
                b[b_off + x] = pred_l[2] as u16;

                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[3] = pred_t[3];
            }
        }

        r_off += lr;
        g_off += lg;
        b_off += lb;
        a_off += la;
    }
}

/// `decode_rgbxi` — `rGBX`, GBRP10, interleaved rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_rgbxi(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    r: &mut [u16],
    g: &mut [u16],
    b: &mut [u16],
    lr: usize,
    lg: usize,
    lb: usize,
    vlc: &[VlcTable; 2],
) {
    let mut r_off = 0usize;
    let mut g_off = 0usize;
    let mut b_off = 0usize;
    for _row in 0..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                r[r_off + x] = gb.get_bits(10) as u16;
                g[g_off + x] = gb.get_bits(10) as u16;
                b[b_off + x] = gb.get_bits(10) as u16;
            }
        } else {
            let mut pred = [512i32, 512, 512, 0];
            for x in 0..width {
                let r_ = get_vlc2(&vlc[0], gb, 2);
                let g_ = get_vlc2(&vlc[1], gb, 2);
                let b_ = get_vlc2(&vlc[1], gb, 2);

                pred[0] = (r_ + pred[0]) & 0x3ff;
                r[r_off + x] = pred[0] as u16;
                pred[1] = (r_ + g_ + pred[1]) & 0x3ff;
                g[g_off + x] = pred[1] as u16;
                pred[2] = (r_ + g_ + b_ + pred[2]) & 0x3ff;
                b[b_off + x] = pred[2] as u16;
            }
        }
        r_off += lr;
        g_off += lg;
        b_off += lb;
    }
}

/// `decode_rgbx` — `RGBX`, GBRP10, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_rgbx(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    r: &mut [u16],
    g: &mut [u16],
    b: &mut [u16],
    lr: usize,
    lg: usize,
    lb: usize,
    vlc: &[VlcTable; 2],
) {
    let mut r_off = 0usize;
    let mut g_off = 0usize;
    let mut b_off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            r[r_off + x] = gb.get_bits(10) as u16;
            g[g_off + x] = gb.get_bits(10) as u16;
            b[b_off + x] = gb.get_bits(10) as u16;
        }
    } else {
        let mut pred = [512i32, 512, 512, 0];
        for x in 0..width {
            let r_ = get_vlc2(&vlc[0], gb, 2);
            let g_ = get_vlc2(&vlc[1], gb, 2);
            let b_ = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (r_ + pred[0]) & 0x3ff;
            r[r_off + x] = pred[0] as u16;
            pred[1] = (r_ + g_ + pred[1]) & 0x3ff;
            g[g_off + x] = pred[1] as u16;
            pred[2] = (r_ + g_ + b_ + pred[2]) & 0x3ff;
            b[b_off + x] = pred[2] as u16;
        }
    }

    r_off += lr;
    g_off += lg;
    b_off += lb;

    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                r[r_off + x] = gb.get_bits(10) as u16;
                g[g_off + x] = gb.get_bits(10) as u16;
                b[b_off + x] = gb.get_bits(10) as u16;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(r[r_off - lr]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(g[g_off - lg]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(b[b_off - lb]);
            pred_l[2] = pred_tl[2];

            for x in 0..width {
                pred_t[0] = i32::from(r[r_off - lr + x]);
                pred_t[1] = i32::from(g[g_off - lg + x]);
                pred_t[2] = i32::from(b[b_off - lb + x]);

                let r_ = get_vlc2(&vlc[0], gb, 2);
                let g_ = get_vlc2(&vlc[1], gb, 2);
                let b_ = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (r_ + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0x3ff;
                r[r_off + x] = pred_l[0] as u16;
                pred_l[1] = (r_ + g_ + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0x3ff;
                g[g_off + x] = pred_l[1] as u16;
                pred_l[2] = (r_ + g_ + b_ + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2))
                    & 0x3ff;
                b[b_off + x] = pred_l[2] as u16;

                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }

        r_off += lr;
        g_off += lg;
        b_off += lb;
    }
}

/// `decode_argbi` — `ArGB`, ARGB packed, interleaved rows (left predictor).
#[allow(clippy::too_many_arguments)]
pub fn decode_argbi(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    dst: &mut [u8],
    ls: usize,
    vlc: &[VlcTable; 2],
) {
    let mut off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            dst[off + x * 4 + 0] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 1] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 2] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 3] = gb.get_bits(8) as u8;
        }
    } else {
        let mut pred = [-128i32, -128, -128, -128];
        for x in 0..width {
            let a = get_vlc2(&vlc[1], gb, 2);
            let r = get_vlc2(&vlc[0], gb, 2);
            let g = get_vlc2(&vlc[1], gb, 2);
            let b = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (a + pred[0]) & 0xff;
            dst[off + 4 * x + 0] = pred[0] as u8;
            pred[1] = (r + pred[1]) & 0xff;
            dst[off + 4 * x + 1] = pred[1] as u8;
            pred[2] = (r + g + pred[2]) & 0xff;
            dst[off + 4 * x + 2] = pred[2] as u8;
            pred[3] = (r + g + b + pred[3]) & 0xff;
            dst[off + 4 * x + 3] = pred[3] as u8;
        }
    }

    off += ls;
    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                dst[off + x * 4 + 0] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 1] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 2] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 3] = gb.get_bits(8) as u8;
            }
        } else {
            let mut pred_l = [0i32; 4];

            pred_l[0] = i32::from(dst[off - ls + 0]);
            pred_l[1] = i32::from(dst[off - ls + 1]);
            pred_l[2] = i32::from(dst[off - ls + 2]);
            pred_l[3] = i32::from(dst[off - ls + 3]);

            for x in 0..width {
                let a = get_vlc2(&vlc[1], gb, 2);
                let r = get_vlc2(&vlc[0], gb, 2);
                let g = get_vlc2(&vlc[1], gb, 2);
                let b = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (a + pred_l[0]) & 0xff;
                dst[off + 4 * x + 0] = pred_l[0] as u8;
                pred_l[1] = (r + pred_l[1]) & 0xff;
                dst[off + 4 * x + 1] = pred_l[1] as u8;
                pred_l[2] = (r + g + pred_l[2]) & 0xff;
                dst[off + 4 * x + 2] = pred_l[2] as u8;
                pred_l[3] = (r + g + b + pred_l[3]) & 0xff;
                dst[off + 4 * x + 3] = pred_l[3] as u8;
            }
        }
        off += ls;
    }
}

/// `decode_argb` — `ARGB`, ARGB packed, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_argb(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    dst: &mut [u8],
    ls: usize,
    vlc: &[VlcTable; 2],
) {
    let mut off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            dst[off + x * 4 + 0] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 1] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 2] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 3] = gb.get_bits(8) as u8;
        }
    } else {
        let mut pred = [-128i32, -128, -128, -128];
        for x in 0..width {
            let a = get_vlc2(&vlc[1], gb, 2);
            let r = get_vlc2(&vlc[0], gb, 2);
            let g = get_vlc2(&vlc[1], gb, 2);
            let b = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (a + pred[0]) & 0xff;
            dst[off + 4 * x + 0] = pred[0] as u8;
            pred[1] = (r + pred[1]) & 0xff;
            dst[off + 4 * x + 1] = pred[1] as u8;
            pred[2] = (r + g + pred[2]) & 0xff;
            dst[off + 4 * x + 2] = pred[2] as u8;
            pred[3] = (r + g + b + pred[3]) & 0xff;
            dst[off + 4 * x + 3] = pred[3] as u8;
        }
    }

    off += ls;
    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                dst[off + x * 4 + 0] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 1] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 2] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 3] = gb.get_bits(8) as u8;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(dst[off - ls + 0]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(dst[off - ls + 1]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(dst[off - ls + 2]);
            pred_l[2] = pred_tl[2];
            pred_tl[3] = i32::from(dst[off - ls + 3]);
            pred_l[3] = pred_tl[3];

            for x in 0..width {
                pred_t[0] = i32::from(dst[off - ls + 4 * x + 0]);
                pred_t[1] = i32::from(dst[off - ls + 4 * x + 1]);
                pred_t[2] = i32::from(dst[off - ls + 4 * x + 2]);
                pred_t[3] = i32::from(dst[off - ls + 4 * x + 3]);

                let a = get_vlc2(&vlc[1], gb, 2);
                let r = get_vlc2(&vlc[0], gb, 2);
                let g = get_vlc2(&vlc[1], gb, 2);
                let b = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (a + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                dst[off + 4 * x + 0] = pred_l[0] as u8;
                pred_l[1] = (r + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0xff;
                dst[off + 4 * x + 1] = pred_l[1] as u8;
                pred_l[2] = (r + g + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0xff;
                dst[off + 4 * x + 2] = pred_l[2] as u8;
                pred_l[3] = (r + g + b + ((3 * (pred_t[3] + pred_l[3]) - 2 * pred_tl[3]) >> 2)) & 0xff;
                dst[off + 4 * x + 3] = pred_l[3] as u8;

                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
                pred_tl[3] = pred_t[3];
            }
        }
        off += ls;
    }
}

/// `decode_rgbi` — ` rGB`, RGB0 packed, interleaved rows (left predictor).
#[allow(clippy::too_many_arguments)]
pub fn decode_rgbi(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    dst: &mut [u8],
    ls: usize,
    vlc: &[VlcTable; 2],
) {
    let mut off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            dst[off + x * 4 + 0] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 1] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 2] = gb.get_bits(8) as u8;
        }
    } else {
        let mut pred = [-128i32, -128, -128, -128];
        for x in 0..width {
            let r = get_vlc2(&vlc[0], gb, 2);
            let g = get_vlc2(&vlc[1], gb, 2);
            let b = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (r + pred[0]) & 0xff;
            dst[off + 4 * x + 0] = pred[0] as u8;
            pred[1] = (r + g + pred[1]) & 0xff;
            dst[off + 4 * x + 1] = pred[1] as u8;
            pred[2] = (r + g + b + pred[2]) & 0xff;
            dst[off + 4 * x + 2] = pred[2] as u8;
        }
    }

    off += ls;
    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                dst[off + x * 4 + 0] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 1] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 2] = gb.get_bits(8) as u8;
            }
        } else {
            let mut pred_l = [0i32; 4];

            pred_l[0] = i32::from(dst[off - ls + 0]);
            pred_l[1] = i32::from(dst[off - ls + 1]);
            pred_l[2] = i32::from(dst[off - ls + 2]);

            for x in 0..width {
                let r = get_vlc2(&vlc[0], gb, 2);
                let g = get_vlc2(&vlc[1], gb, 2);
                let b = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (r + pred_l[0]) & 0xff;
                dst[off + 4 * x + 0] = pred_l[0] as u8;
                pred_l[1] = (r + g + pred_l[1]) & 0xff;
                dst[off + 4 * x + 1] = pred_l[1] as u8;
                pred_l[2] = (r + g + b + pred_l[2]) & 0xff;
                dst[off + 4 * x + 2] = pred_l[2] as u8;
            }
        }
        off += ls;
    }
}

/// `decode_rgb` — ` RGB`, RGB0 packed, progressive rows.
#[allow(clippy::too_many_arguments)]
pub fn decode_rgb(
    gb: &mut GetBitContext,
    width: usize,
    height: usize,
    dst: &mut [u8],
    ls: usize,
    vlc: &[VlcTable; 2],
) {
    let mut off = 0usize;
    if gb.get_bits1() != 0 {
        for x in 0..width {
            dst[off + x * 4 + 0] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 1] = gb.get_bits(8) as u8;
            dst[off + x * 4 + 2] = gb.get_bits(8) as u8;
        }
    } else {
        let mut pred = [-128i32, -128, -128, -128];
        for x in 0..width {
            let r = get_vlc2(&vlc[0], gb, 2);
            let g = get_vlc2(&vlc[1], gb, 2);
            let b = get_vlc2(&vlc[1], gb, 2);

            pred[0] = (r + pred[0]) & 0xff;
            dst[off + 4 * x + 0] = pred[0] as u8;
            pred[1] = (r + g + pred[1]) & 0xff;
            dst[off + 4 * x + 1] = pred[1] as u8;
            pred[2] = (r + g + b + pred[2]) & 0xff;
            dst[off + 4 * x + 2] = pred[2] as u8;
        }
    }

    off += ls;
    for _row in 1..height {
        if gb.get_bits1() != 0 {
            for x in 0..width {
                dst[off + x * 4 + 0] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 1] = gb.get_bits(8) as u8;
                dst[off + x * 4 + 2] = gb.get_bits(8) as u8;
            }
        } else {
            let mut pred_tl = [0i32; 4];
            let mut pred_l = [0i32; 4];
            let mut pred_t = [0i32; 4];

            pred_tl[0] = i32::from(dst[off - ls + 0]);
            pred_l[0] = pred_tl[0];
            pred_tl[1] = i32::from(dst[off - ls + 1]);
            pred_l[1] = pred_tl[1];
            pred_tl[2] = i32::from(dst[off - ls + 2]);
            pred_l[2] = pred_tl[2];

            for x in 0..width {
                pred_t[0] = i32::from(dst[off - ls + 4 * x + 0]);
                pred_t[1] = i32::from(dst[off - ls + 4 * x + 1]);
                pred_t[2] = i32::from(dst[off - ls + 4 * x + 2]);

                let r = get_vlc2(&vlc[0], gb, 2);
                let g = get_vlc2(&vlc[1], gb, 2);
                let b = get_vlc2(&vlc[1], gb, 2);

                pred_l[0] = (r + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                dst[off + 4 * x + 0] = pred_l[0] as u8;
                pred_l[1] = (r + g + ((3 * (pred_t[1] + pred_l[1]) - 2 * pred_tl[1]) >> 2)) & 0xff;
                dst[off + 4 * x + 1] = pred_l[1] as u8;
                pred_l[2] = (r + g + b + ((3 * (pred_t[2] + pred_l[2]) - 2 * pred_tl[2]) >> 2)) & 0xff;
                dst[off + 4 * x + 2] = pred_l[2] as u8;

                pred_tl[0] = pred_t[0];
                pred_tl[1] = pred_t[1];
                pred_tl[2] = pred_t[2];
            }
        }
        off += ls;
    }
}

// ---------------------------------------------------------------------------
// decode_frame
// ---------------------------------------------------------------------------

/// `SheerVideoContext` — the C struct (`format`, `alt`, `vlc[2]`) plus the
/// frame geometry taken from `avctx`.
#[derive(Default)]
pub struct SheerVideoContext {
    /// `s->format` — fourcc of the currently built VLC tables (0 = none).
    pub format: u32,
    /// `s->alt` — per-packet alt flag (`AYBR`-family).
    pub alt: i32,
    /// `s->vlc[2]` — built tables (None until the first packet).
    pub vlc: Option<[VlcTable; 2]>,
    /// `avctx->width`.
    pub width: i32,
    /// `avctx->height`.
    pub height: i32,
}

impl SheerVideoContext {
    /// `av_cold` constructor equivalent.
    #[must_use]
    pub fn new(width: i32, height: i32) -> Self {
        Self {
            format: 0,
            alt: 0,
            vlc: None,
            width,
            height,
        }
    }

    /// Rebuild the VLC tables for `table` (the `s->format != format`
    /// branch). Returns the error and resets `s->format = 0` on failure,
    /// exactly like the C code.
    fn rebuild_vlc(&mut self, table: &[SheerTable; 2]) -> Result<(), i32> {
        let v0 = build_vlc(&table[0])?;
        let v1 = build_vlc(&table[1])?;
        self.vlc = Some([v0, v1]);
        Ok(())
    }

    /// `decode_frame` — the full packet-level entry point: header checks,
    /// format switch, VLC rebuild, size guard, bit reader init and the row
    /// decoder dispatch. Returns the decoded [`AVFrame`].
    pub fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() <= 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tag = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if tag != mktag(b'S', b'h', b'i', b'r') && tag != mktag(b'Z', b'w', b'a', b'k') {
            return Err(AVERROR_INVALIDDATA);
        }

        self.alt = 0;
        let format = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
        // `switch (format)` — the `av_fallthrough` cases (`AYBR`/`YBR` with
        // capital Y) set `s->alt = 1` and fall into the lowercase variant.
        let (pix_fmt, table, kind): (i32, &[SheerTable; 2], Kind) = match format {
            x if x == mktag(b' ', b'R', b'G', b'B') => (AV_PIX_FMT_RGB0, &RGB, Kind::Rgb),
            x if x == mktag(b' ', b'r', b'G', b'B') => (AV_PIX_FMT_RGB0, &RGBI, Kind::Rgbi),
            x if x == mktag(b'A', b'R', b'G', b'X') => (AV_PIX_FMT_GBRAP10LE, &RGBX, Kind::Argx),
            x if x == mktag(b'A', b'r', b'G', b'X') => (AV_PIX_FMT_GBRAP10LE, &RGBXI, Kind::Argxi),
            x if x == mktag(b'R', b'G', b'B', b'X') => (AV_PIX_FMT_GBRP10LE, &RGBX, Kind::Rgbx),
            x if x == mktag(b'r', b'G', b'B', b'X') => (AV_PIX_FMT_GBRP10LE, &RGBXI, Kind::Rgbxi),
            x if x == mktag(b'A', b'R', b'G', b'B') => (AV_PIX_FMT_ARGB, &RGB, Kind::Argb),
            x if x == mktag(b'A', b'r', b'G', b'B') => (AV_PIX_FMT_ARGB, &RGBI, Kind::Argbi),
            x if x == mktag(b'A', b'Y', b'B', b'R') => {
                self.alt = 1;
                (AV_PIX_FMT_YUVA444P, &YBR, Kind::Aybr)
            }
            x if x == mktag(b'A', b'Y', b'b', b'R') => (AV_PIX_FMT_YUVA444P, &YBR, Kind::Aybr),
            x if x == mktag(b'A', b'y', b'B', b'R') => {
                self.alt = 1;
                (AV_PIX_FMT_YUVA444P, &YBRI, Kind::Aybri)
            }
            x if x == mktag(b'A', b'y', b'b', b'R') => (AV_PIX_FMT_YUVA444P, &YBRI, Kind::Aybri),
            x if x == mktag(b' ', b'Y', b'B', b'R') => {
                self.alt = 1;
                (AV_PIX_FMT_YUV444P, &YBR, Kind::Ybr)
            }
            x if x == mktag(b' ', b'Y', b'b', b'R') => (AV_PIX_FMT_YUV444P, &YBR, Kind::Ybr),
            x if x == mktag(b' ', b'y', b'B', b'R') => {
                self.alt = 1;
                (AV_PIX_FMT_YUV444P, &YBRI, Kind::Ybri)
            }
            x if x == mktag(b' ', b'y', b'b', b'R') => (AV_PIX_FMT_YUV444P, &YBRI, Kind::Ybri),
            x if x == mktag(b'Y', b'B', b'R', 0x0a) => {
                (AV_PIX_FMT_YUV444P10LE, &YBR10, Kind::Ybr10)
            }
            x if x == mktag(b'y', b'B', b'R', 0x0a) => {
                (AV_PIX_FMT_YUV444P10LE, &YBR10I, Kind::Ybr10i)
            }
            x if x == mktag(b'C', b'A', b'4', b'p') => {
                (AV_PIX_FMT_YUVA444P10, &YBR10, Kind::Ca4p)
            }
            x if x == mktag(b'C', b'A', b'4', b'i') => {
                (AV_PIX_FMT_YUVA444P10, &YBR10I, Kind::Ca4i)
            }
            x if x == mktag(b'B', b'Y', b'R', b'Y') => (AV_PIX_FMT_YUV422P, &BYRY, Kind::Byry),
            x if x == mktag(b'B', b'Y', b'R', b'y') => (AV_PIX_FMT_YUV422P, &BYRYI, Kind::Byryi),
            x if x == mktag(b'Y', b'b', b'Y', b'r') => (AV_PIX_FMT_YUV422P, &YBYR, Kind::Ybyr),
            x if x == mktag(b'C', b'8', b'2', b'p') => (AV_PIX_FMT_YUVA422P, &BYRY, Kind::C82p),
            x if x == mktag(b'C', b'8', b'2', b'i') => (AV_PIX_FMT_YUVA422P, &BYRYI, Kind::C82i),
            x if x == mktag(0xa2, b'Y', b'R', b'Y') => {
                (AV_PIX_FMT_YUV422P10LE, &YRY10, Kind::Yry10)
            }
            x if x == mktag(0xa2, b'Y', b'R', b'y') => {
                (AV_PIX_FMT_YUV422P10LE, &YRY10I, Kind::Yry10i)
            }
            x if x == mktag(b'C', b'A', b'2', b'p') => {
                (AV_PIX_FMT_YUVA422P10, &YRY10, Kind::Ca2p)
            }
            x if x == mktag(b'C', b'A', b'2', b'i') => {
                (AV_PIX_FMT_YUVA422P10, &YRY10I, Kind::Ca2i)
            }
            _ => return Err(AVERROR_PATCHWELCOME),
        };

        if self.format != format {
            if self.rebuild_vlc(table).is_err() {
                self.format = 0;
                return Err(AVERROR_INVALIDDATA);
            }
            self.format = format;
        }
        if (data.len() as i64) < 20 + (i64::from(self.width) * i64::from(self.height)) / 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.width <= 0 || self.height <= 0 {
            // ff_thread_get_buffer -> av_image_check_size rejects these.
            return Err(AVERROR_EINVAL);
        }

        let width = self.width as usize;
        let height = self.height as usize;
        let cw = (width + 1) / 2;
        // 4:2:2 luma scratch column for odd widths (see module docs).
        let ly = width + (width & 1);
        let vlc = self.vlc.as_ref().expect("vlc built");
        let mut gb = GetBitContext::init_get_bits(&data[20..]);

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        frame.nb_samples = 0;

        match kind {
            Kind::Ybyr | Kind::Byry | Kind::Byryi => {
                let mut py = vec![0u8; ly * height];
                let mut pu = vec![0u8; cw * height];
                let mut pv = vec![0u8; cw * height];
                match kind {
                    Kind::Ybyr => decode_ybyr(&mut gb, width, height, &mut py, &mut pu, &mut pv, ly, cw, cw, vlc),
                    Kind::Byry => decode_byry(&mut gb, width, height, &mut py, &mut pu, &mut pv, ly, cw, cw, vlc),
                    _ => decode_byryi(&mut gb, width, height, &mut py, &mut pu, &mut pv, ly, cw, cw, vlc),
                }
                frame.linesize[0] = ly as i32;
                frame.linesize[1] = cw as i32;
                frame.linesize[2] = cw as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&py));
                frame.buf[1] = Some(AVBuffer::from_bytes(&pu));
                frame.buf[2] = Some(AVBuffer::from_bytes(&pv));
            }
            Kind::C82p | Kind::C82i => {
                // The alpha plane gets the same scratch column as luma: the
                // C `x += 2` loops write `dst_a[x + 1]` at `x = width - 1`
                // for odd widths (into the linesize padding) and read it
                // back as `pred_T[5]` on the next row.
                let la = width + (width & 1);
                let mut py = vec![0u8; ly * height];
                let mut pu = vec![0u8; cw * height];
                let mut pv = vec![0u8; cw * height];
                let mut pa = vec![0u8; la * height];
                match kind {
                    Kind::C82p => decode_c82p(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, &mut pa, ly, cw, cw, la, vlc,
                    ),
                    _ => decode_c82i(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, &mut pa, ly, cw, cw, la, vlc,
                    ),
                }
                frame.linesize[0] = ly as i32;
                frame.linesize[1] = cw as i32;
                frame.linesize[2] = cw as i32;
                frame.linesize[3] = la as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&py));
                frame.buf[1] = Some(AVBuffer::from_bytes(&pu));
                frame.buf[2] = Some(AVBuffer::from_bytes(&pv));
                frame.buf[3] = Some(AVBuffer::from_bytes(&pa));
            }
            Kind::Ybr | Kind::Ybri => {
                let mut py = vec![0u8; width * height];
                let mut pu = vec![0u8; width * height];
                let mut pv = vec![0u8; width * height];
                match kind {
                    Kind::Ybr => decode_ybr(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, width, width, width, self.alt, vlc,
                    ),
                    _ => decode_ybri(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, width, width, width, self.alt, vlc,
                    ),
                }
                frame.linesize[0] = width as i32;
                frame.linesize[1] = width as i32;
                frame.linesize[2] = width as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&py));
                frame.buf[1] = Some(AVBuffer::from_bytes(&pu));
                frame.buf[2] = Some(AVBuffer::from_bytes(&pv));
            }
            Kind::Aybr | Kind::Aybri => {
                let mut py = vec![0u8; width * height];
                let mut pu = vec![0u8; width * height];
                let mut pv = vec![0u8; width * height];
                let mut pa = vec![0u8; width * height];
                match kind {
                    Kind::Aybr => decode_aybr(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, &mut pa, width, width, width, width, self.alt, vlc,
                    ),
                    _ => decode_aybri(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, &mut pa, width, width, width, width, self.alt, vlc,
                    ),
                }
                frame.linesize[0] = width as i32;
                frame.linesize[1] = width as i32;
                frame.linesize[2] = width as i32;
                frame.linesize[3] = width as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&py));
                frame.buf[1] = Some(AVBuffer::from_bytes(&pu));
                frame.buf[2] = Some(AVBuffer::from_bytes(&pv));
                frame.buf[3] = Some(AVBuffer::from_bytes(&pa));
            }
            Kind::Ybr10 | Kind::Ybr10i => {
                let mut py = vec![0u16; width * height];
                let mut pu = vec![0u16; width * height];
                let mut pv = vec![0u16; width * height];
                match kind {
                    Kind::Ybr10 => decode_ybr10(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, width, width, width, vlc,
                    ),
                    _ => decode_ybr10i(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, width, width, width, vlc,
                    ),
                }
                frame.linesize[0] = (width * 2) as i32;
                frame.linesize[1] = (width * 2) as i32;
                frame.linesize[2] = (width * 2) as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&py)));
                frame.buf[1] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pu)));
                frame.buf[2] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pv)));
            }
            Kind::Ca4p | Kind::Ca4i => {
                let mut py = vec![0u16; width * height];
                let mut pu = vec![0u16; width * height];
                let mut pv = vec![0u16; width * height];
                let mut pa = vec![0u16; width * height];
                match kind {
                    Kind::Ca4p => decode_ca4p(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, &mut pa, width, width, width, width, vlc,
                    ),
                    _ => decode_ca4i(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, &mut pa, width, width, width, width, vlc,
                    ),
                }
                frame.linesize[0] = (width * 2) as i32;
                frame.linesize[1] = (width * 2) as i32;
                frame.linesize[2] = (width * 2) as i32;
                frame.linesize[3] = (width * 2) as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&py)));
                frame.buf[1] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pu)));
                frame.buf[2] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pv)));
                frame.buf[3] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pa)));
            }
            Kind::Yry10 | Kind::Yry10i => {
                let mut py = vec![0u16; ly * height];
                let mut pu = vec![0u16; cw * height];
                let mut pv = vec![0u16; cw * height];
                match kind {
                    Kind::Yry10 => decode_yry10(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, ly, cw, cw, vlc,
                    ),
                    _ => decode_yry10i(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, ly, cw, cw, vlc,
                    ),
                }
                frame.linesize[0] = (ly * 2) as i32;
                frame.linesize[1] = (cw * 2) as i32;
                frame.linesize[2] = (cw * 2) as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&py)));
                frame.buf[1] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pu)));
                frame.buf[2] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pv)));
            }
            Kind::Ca2p | Kind::Ca2i => {
                // Alpha scratch column, same rationale as C82p/C82i above.
                let la = width + (width & 1);
                let mut py = vec![0u16; ly * height];
                let mut pu = vec![0u16; cw * height];
                let mut pv = vec![0u16; cw * height];
                let mut pa = vec![0u16; la * height];
                match kind {
                    Kind::Ca2p => decode_ca2p(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, &mut pa, ly, cw, cw, la, vlc,
                    ),
                    _ => decode_ca2i(
                        &mut gb, width, height, &mut py, &mut pu, &mut pv, &mut pa, ly, cw, cw, la, vlc,
                    ),
                }
                frame.linesize[0] = (ly * 2) as i32;
                frame.linesize[1] = (cw * 2) as i32;
                frame.linesize[2] = (cw * 2) as i32;
                frame.linesize[3] = (la * 2) as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&py)));
                frame.buf[1] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pu)));
                frame.buf[2] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pv)));
                frame.buf[3] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pa)));
            }
            Kind::Rgbx | Kind::Rgbxi => {
                let mut pr = vec![0u16; width * height];
                let mut pg = vec![0u16; width * height];
                let mut pb = vec![0u16; width * height];
                match kind {
                    Kind::Rgbx => decode_rgbx(
                        &mut gb, width, height, &mut pr, &mut pg, &mut pb, width, width, width, vlc,
                    ),
                    _ => decode_rgbxi(
                        &mut gb, width, height, &mut pr, &mut pg, &mut pb, width, width, width, vlc,
                    ),
                }
                // C: dst_r = data[2], dst_g = data[0], dst_b = data[1].
                frame.linesize[0] = (width * 2) as i32;
                frame.linesize[1] = (width * 2) as i32;
                frame.linesize[2] = (width * 2) as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pg)));
                frame.buf[1] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pb)));
                frame.buf[2] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pr)));
            }
            Kind::Argx | Kind::Argxi => {
                let mut pr = vec![0u16; width * height];
                let mut pg = vec![0u16; width * height];
                let mut pb = vec![0u16; width * height];
                let mut pa = vec![0u16; width * height];
                match kind {
                    Kind::Argx => decode_argx(
                        &mut gb, width, height, &mut pr, &mut pg, &mut pb, &mut pa, width, width, width, width, vlc,
                    ),
                    _ => decode_argxi(
                        &mut gb, width, height, &mut pr, &mut pg, &mut pb, &mut pa, width, width, width, width, vlc,
                    ),
                }
                frame.linesize[0] = (width * 2) as i32;
                frame.linesize[1] = (width * 2) as i32;
                frame.linesize[2] = (width * 2) as i32;
                frame.linesize[3] = (width * 2) as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pg)));
                frame.buf[1] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pb)));
                frame.buf[2] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pr)));
                frame.buf[3] = Some(AVBuffer::from_bytes(&u16_plane_to_bytes(&pa)));
            }
            Kind::Rgb | Kind::Rgbi | Kind::Argb | Kind::Argbi => {
                let mut pd = vec![0u8; width * 4 * height];
                match kind {
                    Kind::Rgb => decode_rgb(&mut gb, width, height, &mut pd, width * 4, vlc),
                    Kind::Rgbi => decode_rgbi(&mut gb, width, height, &mut pd, width * 4, vlc),
                    Kind::Argb => decode_argb(&mut gb, width, height, &mut pd, width * 4, vlc),
                    _ => decode_argbi(&mut gb, width, height, &mut pd, width * 4, vlc),
                }
                frame.linesize[0] = (width * 4) as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&pd));
            }
        }

        Ok(frame)
    }
}

/// The 25 `decode_*` row-loop variants, keyed by the format fourcc.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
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

/// Little-endian byte view of a `u16` sample plane (the C `uint16_t *`
/// stores on the LE oracle host).
fn u16_plane_to_bytes(plane: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(plane.len() * 2);
    for &v in plane {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Decoder trait adapter
// ---------------------------------------------------------------------------

/// BitJazz SheerVideo decoder (send/receive model).
pub struct SheerVideoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    ctx: SheerVideoContext,
}

impl Default for SheerVideoDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            ctx: SheerVideoContext::new(0, 0),
        }
    }
}

impl SheerVideoDecoder {
    /// Construct an empty decoder (dimensions come from [`Decoder::open`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Direct access to the underlying context (VLC cache, alt flag).
    #[must_use]
    pub fn context(&self) -> &SheerVideoContext {
        &self.ctx
    }
}

impl Decoder for SheerVideoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.ctx = SheerVideoContext::new(par.width, par.height);
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let Some(pkt) = packet else {
            self.flushed = true;
            return Ok(());
        };
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame = self.ctx.decode_frame(pkt.data())?;
        self.queue.push_back(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SHEERVIDEO
    }

    fn name(&self) -> &'static str {
        "sheervideo"
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Canonical code assignment, mirroring `ff_vlc_init_from_lengths`
    /// (the same algorithm the gcc oracle harness uses to *encode* valid
    /// SheerVideo bitstreams). Returns `(symbol, len, code)` in input
    /// order; `code` is right-aligned in its low `len` bits.
    fn canonical_codes(table: &SheerTable) -> Vec<(i32, i32, u32)> {
        let mut lens = [0u8; 1024];
        let mut count = 0usize;
        let mut cur = 0usize;
        let mut step = 1i32;
        let mut len = 1i32;
        while len > 0 {
            let mut new_count = count;
            if len == 16 {
                new_count += usize::from(table.nb_16s);
                step = -1;
            } else {
                new_count += usize::from(table.lens[cur]);
                cur += 1;
            }
            while count < new_count {
                lens[count] = len as u8;
                count += 1;
            }
            len += step;
        }
        let mut code: u64 = 0;
        let mut out = Vec::with_capacity(count);
        for (i, &l) in lens[..count].iter().enumerate() {
            let d = l as i32;
            if d == 0 {
                continue;
            }
            out.push((i as i32, d, (code >> (32 - d)) as u32));
            code += 1u64 << (32 - d);
        }
        out
    }

    /// MSB-first bit writer for the round-trip tests.
    struct BitWriter {
        bytes: Vec<u8>,
        bit: u32,
        acc: u32,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bit: 0,
                acc: 0,
            }
        }
        fn put(&mut self, n: i32, v: u32) {
            for i in (0..n).rev() {
                self.acc = (self.acc << 1) | ((v >> i) & 1);
                self.bit += 1;
                if self.bit == 8 {
                    self.bytes.push(self.acc as u8);
                    self.acc = 0;
                    self.bit = 0;
                }
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bit != 0 {
                self.bytes.push((self.acc << (8 - self.bit)) as u8);
            }
            self.bytes
        }
    }

    const ALL_TABLES: &[(&str, &[SheerTable; 2])] = &[
        ("rgb", &RGB),
        ("rgbi", &RGBI),
        ("ybr", &YBR),
        ("ybyr", &YBYR),
        ("byry", &BYRY),
        ("ybr10i", &YBR10I),
        ("ybr10", &YBR10),
        ("rgbx", &RGBX),
        ("yry10", &YRY10),
        ("yry10i", &YRY10I),
        ("ybri", &YBRI),
        ("byryi", &BYRYI),
        ("rgbxi", &RGBXI),
    ];

    /// Every `SheerTable` expands to a complete 256/1024-symbol code and
    /// every canonical codeword round-trips through `build_vlc` +
    /// `get_vlc2` (the exact `get_vlc2(gb, table, 12, 2)` call shape).
    #[test]
    fn build_vlc_canonical_roundtrip() {
        for (name, tables) in ALL_TABLES {
            for (ti, table) in tables.iter().enumerate() {
                let vlc = build_vlc(table).unwrap_or_else(|e| panic!("{name}[{ti}] build: {e}"));
                let codes = canonical_codes(table);
                // 10-bit residual tables cover 1024 symbols; `rgbx`/`rgbxi`
                // are 10-bit too but their names do not contain "10".
                let is_10bit = matches!(
                    *name,
                    "ybr10i" | "ybr10" | "rgbx" | "yry10" | "yry10i" | "rgbxi"
                );
                let expected_syms: usize = if is_10bit { 1024 } else { 256 };
                assert_eq!(codes.len(), expected_syms, "{name}[{ti}] symbol count");
                // Kraft sum == 1 (complete code).
                let mut kraft = 0u64;
                for &(_, len, _) in &codes {
                    kraft += 1u64 << (16 - len);
                }
                assert_eq!(kraft, 1u64 << 16, "{name}[{ti}] kraft");
                assert!(vlc.max_len() <= 16, "{name}[{ti}] max_len");

                // Encode every symbol in order, then decode the stream.
                let mut bw = BitWriter::new();
                for &(_, len, code) in &codes {
                    bw.put(len, code);
                }
                let bytes = bw.finish();
                let mut gb = GetBitContext::init_get_bits(&bytes);
                for (i, &(sym, len, _)) in codes.iter().enumerate() {
                    let got = get_vlc2(&vlc, &mut gb, 2);
                    assert_eq!(got, sym, "{name}[{ti}] symbol {i} (len {len})");
                }
                // The decoder consumes exactly the code bits; the writer
                // zero-pads the final byte.
                let total_bits: i32 = codes.iter().map(|&(_, l, _)| l).sum();
                assert_eq!(gb.get_bits_count(), total_bits);
                assert!(gb.get_bits_count() <= bytes.len() as i32 * 8);
            }
        }
    }

    /// Spot known-answer codewords (canonical assignment, first codes of
    /// each table) so a silent regression in either the expansion loop or
    /// the canonical assignment is caught even without the round trip.
    #[test]
    fn build_vlc_known_answers() {
        // rgb[0]: lens[0]=lens[1]=0, lens[2]=2 -> two 3-bit codes
        // (sym0 = 000, sym1 = 001), then two 4-bit codes (0100, 0101)...
        let codes = canonical_codes(&RGB[0]);
        assert_eq!(codes[0], (0, 3, 0b000));
        assert_eq!(codes[1], (1, 3, 0b001));
        assert_eq!(codes[2], (2, 4, 0b0100));
        assert_eq!(codes[3], (3, 4, 0b0101));
        // ybr10i[0]: lens[2]=1 -> one 3-bit code, then lens[4]=3 five-bit
        // codes (00100, 00101, 00110).
        let codes = canonical_codes(&YBR10I[0]);
        assert_eq!(codes[0], (0, 3, 0b000));
        assert_eq!(codes[1], (1, 5, 0b00100));
        assert_eq!(codes[2], (2, 5, 0b00101));
        // rgbi[1]: lens[0]=1 -> sym0 is the single 1-bit code 0; the next
        // code (len 3) is 100, then 1010 (len 4).
        let codes = canonical_codes(&RGBI[1]);
        assert_eq!(codes[0], (0, 1, 0b0));
        assert_eq!(codes[1], (1, 3, 0b100));
        assert_eq!(codes[2], (2, 4, 0b1010));
        // ybyr[1]: lens[0]=1 (sym0 = 0), lens[1]=1 (sym1 = 10).
        let codes = canonical_codes(&YBYR[1]);
        assert_eq!(codes[0], (0, 1, 0b0));
        assert_eq!(codes[1], (1, 2, 0b10));
    }

    /// `decode_frame` header guards: short packet, bad tag, unsupported
    /// format, and the `20 + w*h/16` size guard.
    #[test]
    fn decode_frame_guards() {
        let mut ctx = SheerVideoContext::new(16, 16);
        assert_eq!(ctx.decode_frame(&[]).unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(ctx.decode_frame(&[0u8; 20]).unwrap_err(), AVERROR_INVALIDDATA);
        // 21 bytes, bad tag
        let mut pkt = vec![0u8; 21];
        assert_eq!(ctx.decode_frame(&pkt).unwrap_err(), AVERROR_INVALIDDATA);
        // good tag, unsupported format
        pkt[0..4].copy_from_slice(b"Shir");
        pkt[16..20].copy_from_slice(b"XXXX");
        assert_eq!(ctx.decode_frame(&pkt).unwrap_err(), AVERROR_PATCHWELCOME);
        // good tag + format, but packet too small for 16x16 (needs >= 20+16)
        pkt[16..20].copy_from_slice(b"YbYr");
        assert_eq!(ctx.decode_frame(&pkt).unwrap_err(), AVERROR_INVALIDDATA);
        // exactly at the guard boundary but still short of a full row set:
        // the decoder reads past the end (zero fill) and must not panic.
        let mut big = vec![0u8; 20 + 16 * 16 / 16 + 64];
        big[0..4].copy_from_slice(b"Shir");
        big[16..20].copy_from_slice(b"YbYr");
        let f = ctx.decode_frame(&big).unwrap();
        assert_eq!((f.width, f.height), (16, 16));
        assert_eq!(f.format, AV_PIX_FMT_YUV422P);
    }

    /// Non-positive dimensions are rejected like `av_image_check_size`.
    #[test]
    fn decode_frame_bad_dimensions() {
        let mut ctx = SheerVideoContext::new(0, 16);
        let mut pkt = vec![0u8; 64];
        pkt[0..4].copy_from_slice(b"Shir");
        pkt[16..20].copy_from_slice(b"YbYr");
        assert_eq!(ctx.decode_frame(&pkt).unwrap_err(), AVERROR_EINVAL);
        let mut ctx = SheerVideoContext::new(-4, 16);
        assert_eq!(ctx.decode_frame(&pkt).unwrap_err(), AVERROR_EINVAL);
    }

    /// Helper: build a packet whose every row is raw (flag bit 1), with
    /// sample values 0, 1, 2, ... (mod 2^bits).
    fn raw_packet(fourcc: [u8; 4], rows: usize, samples_per_row: usize, bits: i32) -> Vec<u8> {
        let mut bw = BitWriter::new();
        let mut s = 0u32;
        for _ in 0..rows {
            bw.put(1, 1);
            for _ in 0..samples_per_row {
                bw.put(bits, s & (((1i32 << bits) - 1) as u32));
                s += 1;
            }
        }
        let mut pkt = vec![0u8; 20];
        pkt[0..4].copy_from_slice(b"Shir");
        pkt[16..20].copy_from_slice(&fourcc);
        pkt.extend_from_slice(&bw.finish());
        pkt
    }

    /// Tiny end-to-end decode of every format family with raw rows,
    /// checking geometry, pix_fmt, plane order and sample placement.
    #[test]
    fn decode_frame_raw_rows_all_families() {
        // RGB0 4x2: 3 samples/pixel, 8 bits; 4th byte stays 0.
        let mut ctx = SheerVideoContext::new(4, 2);
        let pkt = raw_packet(*b" RGB", 2, 12, 8);
        let f = ctx.decode_frame(&pkt).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_RGB0);
        assert_eq!((f.width, f.height), (4, 2));
        let plane = f.plane(0);
        assert_eq!(&plane[0..16], &[0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0]);
        assert_eq!(&plane[16..32], &[12, 13, 14, 0, 15, 16, 17, 0, 18, 19, 20, 0, 21, 22, 23, 0]);

        // YUV422P 4x2 (YbYr): 4 samples per pair, 8 bits, u/v biased +128.
        let mut ctx = SheerVideoContext::new(4, 2);
        let pkt = raw_packet(*b"YbYr", 2, 8, 8);
        let f = ctx.decode_frame(&pkt).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV422P);
        let py = f.plane(0);
        let pu = f.plane(1);
        let pv = f.plane(2);
        // row 0: y0=0, u0=1+128, y1=2, v0=3+128, y2=4, u1=5+128, y3=6, v1=7+128
        assert_eq!(&py[0..4], &[0, 2, 4, 6]);
        assert_eq!(pu[0], 129);
        assert_eq!(pu[1], 133);
        assert_eq!(pv[0], 131);
        assert_eq!(pv[1], 135);
        // row 1: samples 8..15
        assert_eq!(&py[4..8], &[8, 10, 12, 14]);
        assert_eq!(pu[2], 9 + 128);
        assert_eq!(pv[2], 11 + 128);

        // YUV444P10 2x1 (YBR\n): 3 samples/pixel, 10 bits, LE u16 stores,
        // interleaved y,u,v per pixel (C reads dst_y[x], dst_u[x], dst_v[x]
        // in the same loop).
        let mut ctx = SheerVideoContext::new(2, 1);
        let pkt = raw_packet(*b"YBR\n", 1, 6, 10);
        let f = ctx.decode_frame(&pkt).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV444P10LE);
        assert_eq!(&f.plane(0)[0..4], &[0, 0, 3, 0]); // y = 0, 3
        assert_eq!(&f.plane(1)[0..4], &[1, 0, 4, 0]); // u = 1, 4
        assert_eq!(&f.plane(2)[0..4], &[2, 0, 5, 0]); // v = 2, 5

        // GBRAP10 1x1 (ARGX): read order a,r,g,b; data[0]=g,[1]=b,[2]=r,[3]=a.
        let mut ctx = SheerVideoContext::new(1, 1);
        let pkt = raw_packet(*b"ARGX", 1, 4, 10);
        let f = ctx.decode_frame(&pkt).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_GBRAP10LE);
        assert_eq!(&f.plane(0)[0..2], &[2, 0]); // g = sample 2
        assert_eq!(&f.plane(1)[0..2], &[3, 0]); // b = sample 3
        assert_eq!(&f.plane(2)[0..2], &[1, 0]); // r = sample 1
        assert_eq!(&f.plane(3)[0..2], &[0, 0]); // a = sample 0

        // ARGB packed 1x1: read order a,r,g,b.
        let mut ctx = SheerVideoContext::new(1, 1);
        let pkt = raw_packet(*b"ARGB", 1, 4, 8);
        let f = ctx.decode_frame(&pkt).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_ARGB);
        assert_eq!(&f.plane(0)[0..4], &[0, 1, 2, 3]);

        // YUVA422P10 4x1 (CA2p): 6 samples per pair, 10 bits; read order
        // a1,y1,u,a2,y2,v. data[0]=y,[1]=u,[2]=v,[3]=a.
        let mut ctx = SheerVideoContext::new(4, 1);
        let pkt = raw_packet(*b"CA2p", 1, 12, 10);
        let f = ctx.decode_frame(&pkt).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUVA422P10);
        let py = f.plane(0);
        let pu = f.plane(1);
        let pv = f.plane(2);
        let pa = f.plane(3);
        // pair 0: a1=0,y1=1,u=2,a2=3,y2=4,v=5 ; pair 1: a1=6,y1=7,u=8,a2=9,y2=10,v=11
        assert_eq!(&py[0..8], &[1, 0, 4, 0, 7, 0, 10, 0]);
        assert_eq!(&pu[0..4], &[2, 0, 8, 0]);
        assert_eq!(&pv[0..4], &[5, 0, 11, 0]);
        assert_eq!(&pa[0..8], &[0, 0, 3, 0, 6, 0, 9, 0]);
    }

    /// VLC-coded (flag 0) rows: encode a known residual sequence with the
    /// canonical codes and check the DPCM reconstruction of the first row.
    #[test]
    fn decode_frame_vlc_first_row() {
        // YbYr 2x1, one VLC row: symbols y1,u,y2,v = 0,0,0,0 with pred
        // starting at {-128, 128, 128, 0}.
        let codes0 = canonical_codes(&YBYR[0]);
        let codes1 = canonical_codes(&YBYR[1]);
        let mut bw = BitWriter::new();
        bw.put(1, 0); // VLC row
        // y1 = vlc0 sym0, u = vlc1 sym0, y2 = vlc0 sym0, v = vlc1 sym0
        let (_, l0, c0) = codes0[0];
        let (_, l1, c1) = codes1[0];
        bw.put(l0, c0);
        bw.put(l1, c1);
        bw.put(l0, c0);
        bw.put(l1, c1);
        let mut pkt = vec![0u8; 20];
        pkt[0..4].copy_from_slice(b"Shir");
        pkt[16..20].copy_from_slice(b"YbYr");
        pkt.extend_from_slice(&bw.finish());
        let mut ctx = SheerVideoContext::new(2, 1);
        let f = ctx.decode_frame(&pkt).unwrap();
        let py = f.plane(0);
        let pu = f.plane(1);
        let pv = f.plane(2);
        // pred[0] = -128 + 0 = -128 & 0xff = 128; pred[1] = 128 + 0 = 128;
        // pred[2] = 128 + 0 = 128 (the v predictor also starts at 128).
        assert_eq!(&py[0..2], &[128, 128]);
        assert_eq!(pu[0], 128);
        assert_eq!(pv[0], 128);
    }

    /// The `Decoder` adapter: open/send/receive/flush semantics.
    #[test]
    fn decoder_trait_semantics() {
        use rustmpeg_codec_core::codec_par::AVCodecParameters;
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
        par.width = 4;
        par.height = 2;
        let mut dec = SheerVideoDecoder::new();
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        dec.open(&par).unwrap();
        let mut pkt = vec![0u8; 20];
        pkt[0..4].copy_from_slice(b"Zwak");
        pkt[16..20].copy_from_slice(b" RGB");
        // raw rows: 4x2 RGB0 = 12 samples/row * 8 bits
        let mut bw = BitWriter::new();
        for _ in 0..2 {
            bw.put(1, 1);
            for s in 0..12 {
                bw.put(8, s as u32);
            }
        }
        pkt.extend_from_slice(&bw.finish());
        dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!((f.width, f.height), (4, 2));
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        dec.send_packet(None).unwrap();
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
        dec.flush();
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        assert_eq!(dec.codec_id(), AV_CODEC_ID_SHEERVIDEO);
        assert_eq!(dec.name(), "sheervideo");
    }
}
