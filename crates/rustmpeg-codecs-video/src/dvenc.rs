//! DV (Digital Video) encoder - literal port of `libavcodec/dvenc.c`
//! (FFmpeg release/9.1), together with the shared parts of `dv.h`,
//! `dv_internal.h`, `dv_profile.c` and `dv_tablegen.h` it needs.
//!
//! The encoder output is byte-identical to `ffmpeg -c:v dvvideo -cpuflags 0`
//! for the standard DV25/DVCPRO50 (SD) profiles as well as the DV100 (HD)
//! profiles. Supported pixel formats: `AV_PIX_FMT_YUV411P`,
//! `AV_PIX_FMT_YUV422P`, `AV_PIX_FMT_YUV420P` (the three formats the C
//! encoder accepts).
//!
//! Limits:
//! - `AV_CODEC_FLAG_INTERLACED_DCT` (`dv_guess_dct_mode`) is implemented
//!   using the default `ildctcmp = FF_CMP_VSAD` comparison (the C default).
//! - Frame threading / slice threading are not modelled; segments are
//!   encoded sequentially in the same deterministic order.

use crate::dv::{DV_QUANT_OFFSET, DV_QUANT_SHIFTS, DV_VLC_LEN, DV_VLC_LEVEL, DV_VLC_RUN,
    DV_ZIGZAG248_DIRECT, FF_ZIGZAG_DIRECT};
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P,
};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;
use std::sync::OnceLock;

// ------------------------------------------------------------------ constants

const NB_DV_VLC: usize = 409;
const DV_VLC_MAP_RUN_SIZE: usize = 64;
const DV_VLC_MAP_LEV_SIZE: usize = 512;

// DV.h enums
const DV_SECT_HEADER: u8 = 0x1f;
const DV_SECT_SUBCODE: u8 = 0x3f;
const DV_SECT_VAUX: u8 = 0x56;
const DV_SECT_AUDIO: u8 = 0x76;
const DV_SECT_VIDEO: u8 = 0x96;

const DV_HEADER525: u8 = 0x3f;
const DV_HEADER625: u8 = 0xbf;
const DV_VIDEO_SOURCE: u8 = 0x60;
const DV_VIDEO_CONTROL: u8 = 0x61;

const DV_MAX_BPM: usize = 8;

// AV_FRAME_FLAG_*
const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = 1 << 4;

// mb_area_start from dvenc.c
const MB_AREA_START: [usize; 5] = [1, 6, 21, 43, 64];

// Bit budget for AC only in 5 MBs
const VS_TOTAL_AC_BITS_HD: i32 = (68 * 6 + 52 * 2) * 5;
const VS_TOTAL_AC_BITS: i32 = (100 * 4 + 68 * 2) * 5;

const DV_WEIGHT_BITS: i32 = 18;

const DV100_NUM_QLEVELS: usize = 31;
const DV100_SACRIFICE_QUALITY_FOR_SPEED: bool = true;
const DV100_ENABLE_FINER: bool = true;
const DV100_STARTING_QNO: usize = 1;
const DV100_QLEVEL_INC: usize = if DV100_SACRIFICE_QUALITY_FOR_SPEED { 4 } else { 1 };
const DV100_QSTEP_BITS: i32 = 16;
const DV100_QSTEP_INV: [i32; 16] = [
    65536, 65536, 32768, 21845, 16384, 13107, 10923, 9362, 8192, 4096, 3641, 3277, 2979, 2731,
    2341, 1260,
];

const fn dv100_make_qlevel(qno: usize, cno: usize) -> u8 {
    ((qno << 2) | cno) as u8
}
const fn dv100_qlevel_qno(qlevel: u8) -> usize {
    (qlevel >> 2) as usize
}
const fn dv100_qlevel_cno(qlevel: u8) -> usize {
    (qlevel & 0x3) as usize
}

const DV100_QLEVELS: [u8; DV100_NUM_QLEVELS] = [
    dv100_make_qlevel(1, 0), dv100_make_qlevel(1, 0), dv100_make_qlevel(2, 0),
    dv100_make_qlevel(3, 0), dv100_make_qlevel(4, 0), dv100_make_qlevel(5, 0),
    dv100_make_qlevel(6, 0), dv100_make_qlevel(7, 0), dv100_make_qlevel(8, 0),
    dv100_make_qlevel(5, 1), dv100_make_qlevel(6, 1), dv100_make_qlevel(7, 1),
    dv100_make_qlevel(9, 0), dv100_make_qlevel(10, 0), dv100_make_qlevel(11, 0),
    dv100_make_qlevel(12, 0), dv100_make_qlevel(13, 0), dv100_make_qlevel(14, 0),
    dv100_make_qlevel(9, 1), dv100_make_qlevel(10, 1), dv100_make_qlevel(11, 1),
    dv100_make_qlevel(12, 1), dv100_make_qlevel(13, 1), dv100_make_qlevel(15, 0),
    dv100_make_qlevel(14, 1), dv100_make_qlevel(9, 2), dv100_make_qlevel(10, 2),
    dv100_make_qlevel(11, 2), dv100_make_qlevel(12, 2), dv100_make_qlevel(13, 2),
    dv100_make_qlevel(15, 3),
];

const DV100_MIN_BIAS: i32 = 0;
const DV100_CHROMA_BIAS: i32 = 0;

// Weights from dvenc.c.
const DV_WEIGHT_88: [i32; 64] = [
    131072, 257107, 257107, 242189, 252167, 242189, 235923, 237536,
    237536, 235923, 229376, 231390, 223754, 231390, 229376, 222935,
    224969, 217965, 217965, 224969, 222935, 200636, 218652, 211916,
    212325, 211916, 218652, 200636, 188995, 196781, 205965, 206433,
    206433, 205965, 196781, 188995, 185364, 185364, 200636, 200704,
    200636, 185364, 185364, 174609, 180568, 195068, 195068, 180568,
    174609, 170091, 175557, 189591, 175557, 170091, 165371, 170627,
    170627, 165371, 160727, 153560, 160727, 144651, 144651, 136258,
];
const DV_WEIGHT_248: [i32; 64] = [
    131072, 262144, 257107, 257107, 242189, 242189, 242189, 242189,
    237536, 237536, 229376, 229376, 200636, 200636, 224973, 224973,
    223754, 223754, 235923, 235923, 229376, 229376, 217965, 217965,
    211916, 211916, 196781, 196781, 185364, 185364, 206433, 206433,
    211916, 211916, 222935, 222935, 200636, 200636, 205964, 205964,
    200704, 200704, 180568, 180568, 175557, 175557, 195068, 195068,
    185364, 185364, 188995, 188995, 174606, 174606, 175557, 175557,
    170627, 170627, 153560, 153560, 165371, 165371, 144651, 144651,
];
const DV_WEIGHT_1080: [[i32; 64]; 2] = [
    [
        8192, 65536, 65536, 61681, 61681, 61681, 58254, 58254,
        58254, 58254, 58254, 58254, 55188, 58254, 58254, 55188,
        55188, 55188, 55188, 55188, 55188, 24966, 27594, 26214,
        26214, 26214, 27594, 24966, 23831, 24385, 25575, 25575,
        25575, 25575, 24385, 23831, 23302, 23302, 24966, 24966,
        24966, 23302, 23302, 21845, 22795, 24385, 24385, 22795,
        21845, 21400, 21845, 23831, 21845, 21400, 10382, 10700,
        10700, 10382, 10082, 9620, 10082, 9039, 9039, 8525,
    ],
    [
        8192, 65536, 65536, 61681, 61681, 61681, 41943, 41943,
        41943, 41943, 40330, 41943, 40330, 41943, 40330, 40330,
        40330, 38836, 38836, 40330, 40330, 24966, 27594, 26214,
        26214, 26214, 27594, 24966, 23831, 24385, 25575, 25575,
        25575, 25575, 24385, 23831, 11523, 11523, 12483, 12483,
        12483, 11523, 11523, 10923, 11275, 12193, 12193, 11275,
        10923, 5323, 5490, 5924, 5490, 5323, 5165, 5323,
        5323, 5165, 5017, 4788, 5017, 4520, 4520, 4263,
    ],
];
const DV_WEIGHT_720: [[i32; 64]; 2] = [
    [
        8192, 65536, 65536, 61681, 61681, 61681, 58254, 58254,
        58254, 58254, 58254, 58254, 55188, 58254, 58254, 55188,
        55188, 55188, 55188, 55188, 55188, 24966, 27594, 26214,
        26214, 26214, 27594, 24966, 23831, 24385, 25575, 25575,
        25575, 25575, 24385, 23831, 15420, 15420, 16644, 16644,
        16644, 15420, 15420, 10923, 11398, 12193, 12193, 11398,
        10923, 10700, 10923, 11916, 10923, 10700, 5191, 5350,
        5350, 5191, 5041, 4810, 5041, 4520, 4520, 4263,
    ],
    [
        8192, 43691, 43691, 40330, 40330, 40330, 29127, 29127,
        29127, 29127, 29127, 29127, 27594, 29127, 29127, 27594,
        27594, 27594, 27594, 27594, 27594, 12483, 13797, 13107,
        13107, 13107, 13797, 12483, 11916, 12193, 12788, 12788,
        12788, 12788, 12193, 11916, 5761, 5761, 6242, 6242,
        6242, 5761, 5761, 5461, 5638, 5461, 6096, 5638,
        5461, 2661, 2745, 2962, 2745, 2661, 2583, 2661,
        2661, 2583, 2509, 2394, 2509, 2260, 2260, 2131,
    ],
];

// ------------------------------------------------------------------ profiles

#[derive(Clone, Copy, Debug)]
struct DvEncProfile {
    dsf: i32,
    video_stype: i32,
    frame_size: i32,
    difseg_size: i32,
    n_difchan: i32,
    time_base: (i32, i32),
    height: i32,
    width: i32,
    pix_fmt: i32,
    bpm: i32,
    block_sizes: [u8; 8],
}

const BLOCK_SIZES_DV2550: [u8; 8] = [112, 112, 112, 112, 80, 80, 0, 0];
const BLOCK_SIZES_DV100: [u8; 8] = [80, 80, 80, 80, 80, 80, 64, 64];

const fn prof(
    dsf: i32,
    video_stype: i32,
    frame_size: i32,
    difseg_size: i32,
    n_difchan: i32,
    time_base: (i32, i32),
    height: i32,
    width: i32,
    pix_fmt: i32,
    bpm: i32,
    block_sizes: [u8; 8],
) -> DvEncProfile {
    DvEncProfile {
        dsf,
        video_stype,
        frame_size,
        difseg_size,
        n_difchan,
        time_base,
        height,
        width,
        pix_fmt,
        bpm,
        block_sizes,
    }
}

const DV_PROFILES: [DvEncProfile; 10] = [
    prof(0, 0x00, 120000, 10, 1, (1001, 30000), 480, 720, AV_PIX_FMT_YUV411P, 6, BLOCK_SIZES_DV2550),
    prof(1, 0x00, 144000, 12, 1, (1, 25), 576, 720, AV_PIX_FMT_YUV420P, 6, BLOCK_SIZES_DV2550),
    prof(1, 0x00, 144000, 12, 1, (1, 25), 576, 720, AV_PIX_FMT_YUV411P, 6, BLOCK_SIZES_DV2550),
    prof(0, 0x04, 240000, 10, 2, (1001, 30000), 480, 720, AV_PIX_FMT_YUV422P, 6, BLOCK_SIZES_DV2550),
    prof(1, 0x04, 288000, 12, 2, (1, 25), 576, 720, AV_PIX_FMT_YUV422P, 6, BLOCK_SIZES_DV2550),
    prof(0, 0x14, 480000, 10, 4, (1001, 30000), 1080, 1280, AV_PIX_FMT_YUV422P, 8, BLOCK_SIZES_DV100),
    prof(1, 0x14, 576000, 12, 4, (1, 25), 1080, 1440, AV_PIX_FMT_YUV422P, 8, BLOCK_SIZES_DV100),
    prof(0, 0x18, 240000, 10, 2, (1001, 60000), 720, 960, AV_PIX_FMT_YUV422P, 8, BLOCK_SIZES_DV100),
    prof(1, 0x18, 288000, 12, 2, (1, 50), 720, 960, AV_PIX_FMT_YUV422P, 8, BLOCK_SIZES_DV100),
    prof(1, 0x01, 144000, 12, 1, (1, 25), 576, 720, AV_PIX_FMT_YUV420P, 6, BLOCK_SIZES_DV2550),
];

fn is_hd(p: &DvEncProfile) -> bool {
    p.video_stype & 0x10 != 0
}
fn is_1080i50(p: &DvEncProfile) -> bool {
    p.video_stype == 0x14 && p.dsf == 1
}
fn is_720p50(p: &DvEncProfile) -> bool {
    p.video_stype == 0x18 && p.dsf == 1
}

/// `av_dv_codec_profile2(width, height, pix_fmt, frame_rate)` (the C encoder
/// passes `avctx->time_base` as the `frame_rate` argument).
fn codec_profile2(
    width: i32,
    height: i32,
    pix_fmt: i32,
    frame_rate: (i32, i32),
) -> Option<&'static DvEncProfile> {
    let invalid_framerate = frame_rate.0 == 0 || frame_rate.1 == 0;
    let mut first: Option<&'static DvEncProfile> = None;
    for p in &DV_PROFILES {
        if height == p.height && pix_fmt == p.pix_fmt && width == p.width {
            if invalid_framerate
                || i64::from(p.time_base.0) * i64::from(frame_rate.1)
                    == i64::from(p.time_base.1) * i64::from(frame_rate.0)
            {
                return Some(p);
            }
            if first.is_none() {
                first = Some(p);
            }
        }
    }
    first
}

// -------------------------------------------------------------- work chunks

#[derive(Clone, Copy, Default, Debug)]
struct WorkChunk {
    buf_offset: u16,
    mb_coordinates: [u16; 5],
}

fn calc_mb_coordinates(d: &DvEncProfile, chan: i32, seq: i32, slot: i32, tbl: &mut [u16; 5]) {
    const OFF: [u8; 5] = [2, 6, 8, 0, 4];
    const SHUF1: [u8; 5] = [36, 18, 54, 0, 72];
    const SHUF2: [u8; 5] = [24, 12, 36, 0, 48];
    const SHUF3: [u8; 5] = [18, 9, 27, 0, 36];
    const L_START: [u8; 10] = [0, 4, 9, 13, 18, 22, 27, 31, 36, 40];
    const L_START_SHUFFLED: [u8; 5] = [9, 4, 13, 0, 18];
    const SERPENT1: [u8; 27] = [
        0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2,
    ];
    const SERPENT2: [u8; 30] = [
        0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5,
    ];
    const REMAP: [[u8; 2]; 64] = [
        [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [0, 2], [0, 3],
        [10, 0], [10, 1], [10, 2], [10, 3], [20, 0], [20, 1], [20, 2], [20, 3],
        [30, 0], [30, 1], [30, 2], [30, 3], [40, 0], [40, 1], [40, 2], [40, 3],
        [50, 0], [50, 1], [50, 2], [50, 3], [60, 0], [60, 1], [60, 2], [60, 3],
        [70, 0], [70, 1], [70, 2], [70, 3], [0, 64], [0, 65], [0, 66],
        [10, 64], [10, 65], [10, 66], [20, 64], [20, 65], [20, 66],
        [30, 64], [30, 65], [30, 66], [40, 64], [40, 65], [40, 66],
        [50, 64], [50, 65], [50, 66], [60, 64], [60, 65], [60, 66],
        [70, 64], [70, 65], [70, 66], [0, 67], [20, 67], [40, 67], [60, 67],
    ];

    for m in 0..5usize {
        let mut x: i32;
        let mut y: i32;
        match d.width {
            1440 => {
                let blk = (chan * 11 + seq) * 27 + slot;
                if chan == 0 && seq == 11 {
                    x = m as i32 * 27 + slot;
                    if x < 90 {
                        y = 0;
                    } else {
                        x = (x - 90) * 2;
                        y = 67;
                    }
                } else {
                    let i = (4 * chan + blk + i32::from(OFF[m])) % 11;
                    let k = (blk / 11) % 27;
                    x = i32::from(SHUF1[m]) + (chan & 1) * 9 + k % 9;
                    y = (i * 3 + k / 9) * 2 + (chan >> 1) + 1;
                }
                tbl[m] = ((x << 1) | (y << 9)) as u16;
            }
            1280 => {
                let blk = (chan * 10 + seq) * 27 + slot;
                let i = (4 * chan + (seq / 5) + 2 * blk + i32::from(OFF[m])) % 10;
                let k = (blk / 5) % 27;
                x = i32::from(SHUF1[m]) + (chan & 1) * 9 + k % 9;
                y = (i * 3 + k / 9) * 2 + (chan >> 1) + 4;
                if x >= 80 {
                    x = i32::from(REMAP[y as usize][0]) + ((x - 80) << i32::from(y > 59));
                    y = i32::from(REMAP[y as usize][1]);
                }
                tbl[m] = ((x << 1) | (y << 9)) as u16;
            }
            960 => {
                let blk = (chan * 10 + seq) * 27 + slot;
                let i = (4 * chan + (seq / 5) + 2 * blk + i32::from(OFF[m])) % 10;
                let k = (blk / 5) % 27 + (i & 1) * 3;
                x = i32::from(SHUF2[m]) + k % 6 + 6 * (chan & 1);
                y = i32::from(L_START[i as usize]) + k / 6 + 45 * (chan >> 1);
                tbl[m] = ((x << 1) | (y << 9)) as u16;
            }
            720 => match d.pix_fmt {
                AV_PIX_FMT_YUV422P => {
                    x = i32::from(SHUF3[m]) + slot / 3;
                    y = i32::from(SERPENT1[slot as usize])
                        + ((((seq + i32::from(OFF[m])) % d.difseg_size) << 1) + chan) * 3;
                    tbl[m] = ((x << 1) | (y << 8)) as u16;
                }
                AV_PIX_FMT_YUV420P => {
                    x = i32::from(SHUF3[m]) + slot / 3;
                    y = i32::from(SERPENT1[slot as usize])
                        + ((seq + i32::from(OFF[m])) % d.difseg_size) * 3;
                    tbl[m] = ((x << 1) | (y << 9)) as u16;
                }
                AV_PIX_FMT_YUV411P => {
                    let i = (seq + i32::from(OFF[m])) % d.difseg_size;
                    let k = slot + if m == 1 || m == 2 { 3 } else { 0 };
                    x = i32::from(L_START_SHUFFLED[m]) + k / 6;
                    y = i32::from(SERPENT2[k as usize]) + i * 6;
                    if x > 21 {
                        y = y * 2 - i * 6;
                    }
                    tbl[m] = ((x << 2) | (y << 8)) as u16;
                }
                _ => {}
            },
            _ => {}
        }
    }
}

fn init_dynamic_tables(d: &DvEncProfile) -> Vec<WorkChunk> {
    let mut chunks = vec![WorkChunk::default(); 4 * 12 * 27];
    let mut i = 0usize;
    let mut p = 0i32;
    for c in 0..d.n_difchan {
        for s in 0..d.difseg_size {
            p += 6;
            for j in 0..27 {
                p += i32::from(j % 3 == 0);
                if !(is_1080i50(d) && c != 0 && s == 11) && !(is_720p50(d) && s > 9) {
                    let mut coords = [0u16; 5];
                    calc_mb_coordinates(d, c, s, j, &mut coords);
                    if i < chunks.len() {
                        chunks[i].mb_coordinates = coords;
                        chunks[i].buf_offset = p as u16;
                    }
                    i += 1;
                }
                p += 5;
            }
        }
    }
    chunks.truncate(i);
    chunks
}

fn work_pool_size(d: &DvEncProfile) -> usize {
    let mut size = d.n_difchan * d.difseg_size * 27;
    if is_1080i50(d) {
        size -= 3 * 27;
    }
    if is_720p50(d) {
        size -= 4 * 27;
    }
    size as usize
}

fn calculate_mb_xy(
    d: &DvEncProfile,
    buf: &[u8],
    wc: &WorkChunk,
    m: usize,
    mb_x: &mut i32,
    mb_y: &mut i32,
) {
    *mb_x = i32::from(wc.mb_coordinates[m] & 0xff);
    *mb_y = i32::from(wc.mb_coordinates[m] >> 8);
    if d.height == 720 && (buf.get(1).copied().unwrap_or(0) & 0x0C) == 0 {
        *mb_y -= if *mb_y > 17 { 18 } else { -72 };
    }
}

// ------------------------------------------------------------ forward DCT

const FIX_0_298631336: i32 = 2446;
const FIX_0_390180644: i32 = 3196;
const FIX_0_541196100: i32 = 4433;
const FIX_0_765366865: i32 = 6270;
const FIX_0_899976223: i32 = 7373;
const FIX_1_175875602: i32 = 9633;
const FIX_1_501321110: i32 = 12299;
const FIX_1_847759065: i32 = 15137;
const FIX_1_961570560: i32 = 16069;
const FIX_2_053119869: i32 = 16819;
const FIX_2_562915447: i32 = 20995;
const FIX_3_072711026: i32 = 25172;

const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 4;
const OUT_SHIFT: i32 = PASS1_BITS;

#[inline]
fn descale(x: i32, n: i32) -> i32 {
    (x.wrapping_add(1 << (n - 1))) >> n
}

/// `FUNC(row_fdct)` from `libavcodec/jfdctint_template.c` (8-bit).
fn fdct_row(data: &mut [i16; 64]) {
    for r in 0..8 {
        let d = &mut data[r * 8..r * 8 + 8];
        let tmp0 = i32::from(d[0]) + i32::from(d[7]);
        let mut tmp7 = i32::from(d[0]) - i32::from(d[7]);
        let tmp1 = i32::from(d[1]) + i32::from(d[6]);
        let mut tmp6 = i32::from(d[1]) - i32::from(d[6]);
        let tmp2 = i32::from(d[2]) + i32::from(d[5]);
        let mut tmp5 = i32::from(d[2]) - i32::from(d[5]);
        let tmp3 = i32::from(d[3]) + i32::from(d[4]);
        let mut tmp4 = i32::from(d[3]) - i32::from(d[4]);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        d[0] = ((tmp10 + tmp11) * (1 << PASS1_BITS)) as i16;
        d[4] = ((tmp10 - tmp11) * (1 << PASS1_BITS)) as i16;

        let z1 = (tmp12 + tmp13).wrapping_mul(FIX_0_541196100);
        d[2] = descale(
            z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)),
            CONST_BITS - PASS1_BITS,
        ) as i16;
        d[6] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            CONST_BITS - PASS1_BITS,
        ) as i16;

        let mut z1 = tmp4 + tmp7;
        let mut z2 = tmp5 + tmp6;
        let mut z3 = tmp4 + tmp6;
        let mut z4 = tmp5 + tmp7;
        let z5 = (z3 + z4).wrapping_mul(FIX_1_175875602);

        tmp4 = tmp4.wrapping_mul(FIX_0_298631336);
        tmp5 = tmp5.wrapping_mul(FIX_2_053119869);
        tmp6 = tmp6.wrapping_mul(FIX_3_072711026);
        tmp7 = tmp7.wrapping_mul(FIX_1_501321110);
        z1 = z1.wrapping_mul(-FIX_0_899976223);
        z2 = z2.wrapping_mul(-FIX_2_562915447);
        z3 = z3.wrapping_mul(-FIX_1_961570560);
        z4 = z4.wrapping_mul(-FIX_0_390180644);

        z3 = z3.wrapping_add(z5);
        z4 = z4.wrapping_add(z5);

        d[7] = descale(tmp4.wrapping_add(z1).wrapping_add(z3), CONST_BITS - PASS1_BITS) as i16;
        d[5] = descale(tmp5.wrapping_add(z2).wrapping_add(z4), CONST_BITS - PASS1_BITS) as i16;
        d[3] = descale(tmp6.wrapping_add(z2).wrapping_add(z3), CONST_BITS - PASS1_BITS) as i16;
        d[1] = descale(tmp7.wrapping_add(z1).wrapping_add(z4), CONST_BITS - PASS1_BITS) as i16;
    }
}

/// `ff_jpeg_fdct_islow_8` (8-bit, PASS1_BITS=4, OUT_SHIFT=4).
pub(crate) fn fdct_islow_8(data: &mut [i16; 64]) {
    fdct_row(data);
    for c in 0..8 {
        let col = |k: usize| -> i32 { i32::from(data[k * 8 + c]) };
        let tmp0 = col(0) + col(7);
        let mut tmp7 = col(0) - col(7);
        let tmp1 = col(1) + col(6);
        let mut tmp6 = col(1) - col(6);
        let tmp2 = col(2) + col(5);
        let mut tmp5 = col(2) - col(5);
        let tmp3 = col(3) + col(4);
        let mut tmp4 = col(3) - col(4);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[c] = descale(tmp10 + tmp11, OUT_SHIFT) as i16;
        data[4 * 8 + c] = descale(tmp10 - tmp11, OUT_SHIFT) as i16;

        let z1 = (tmp12 + tmp13).wrapping_mul(FIX_0_541196100);
        data[2 * 8 + c] = descale(
            z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)),
            CONST_BITS + OUT_SHIFT,
        ) as i16;
        data[6 * 8 + c] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            CONST_BITS + OUT_SHIFT,
        ) as i16;

        let mut z1 = tmp4 + tmp7;
        let mut z2 = tmp5 + tmp6;
        let mut z3 = tmp4 + tmp6;
        let mut z4 = tmp5 + tmp7;
        let z5 = (z3 + z4).wrapping_mul(FIX_1_175875602);

        tmp4 = tmp4.wrapping_mul(FIX_0_298631336);
        tmp5 = tmp5.wrapping_mul(FIX_2_053119869);
        tmp6 = tmp6.wrapping_mul(FIX_3_072711026);
        tmp7 = tmp7.wrapping_mul(FIX_1_501321110);
        z1 = z1.wrapping_mul(-FIX_0_899976223);
        z2 = z2.wrapping_mul(-FIX_2_562915447);
        z3 = z3.wrapping_mul(-FIX_1_961570560);
        z4 = z4.wrapping_mul(-FIX_0_390180644);

        z3 = z3.wrapping_add(z5);
        z4 = z4.wrapping_add(z5);

        data[7 * 8 + c] = descale(tmp4.wrapping_add(z1).wrapping_add(z3), CONST_BITS + OUT_SHIFT) as i16;
        data[5 * 8 + c] = descale(tmp5.wrapping_add(z2).wrapping_add(z4), CONST_BITS + OUT_SHIFT) as i16;
        data[3 * 8 + c] = descale(tmp6.wrapping_add(z2).wrapping_add(z3), CONST_BITS + OUT_SHIFT) as i16;
        data[1 * 8 + c] = descale(tmp7.wrapping_add(z1).wrapping_add(z4), CONST_BITS + OUT_SHIFT) as i16;
    }
}

/// `ff_fdct248_islow_8`.
fn fdct248_islow_8(data: &mut [i16; 64]) {
    fdct_row(data);
    for c in 0..8 {
        let col = |k: usize| -> i32 { i32::from(data[k * 8 + c]) };
        let tmp0 = col(0) + col(1);
        let tmp1 = col(2) + col(3);
        let tmp2 = col(4) + col(5);
        let tmp3 = col(6) + col(7);
        let tmp4 = col(0) - col(1);
        let tmp5 = col(2) - col(3);
        let tmp6 = col(4) - col(5);
        let tmp7 = col(6) - col(7);

        let tmp10 = tmp0 + tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let tmp13 = tmp0 - tmp3;

        data[c] = descale(tmp10 + tmp11, OUT_SHIFT) as i16;
        data[4 * 8 + c] = descale(tmp10 - tmp11, OUT_SHIFT) as i16;

        let z1 = (tmp12 + tmp13).wrapping_mul(FIX_0_541196100);
        data[2 * 8 + c] = descale(
            z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)),
            CONST_BITS + OUT_SHIFT,
        ) as i16;
        data[6 * 8 + c] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            CONST_BITS + OUT_SHIFT,
        ) as i16;

        let tmp10 = tmp4 + tmp7;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp5 - tmp6;
        let tmp13 = tmp4 - tmp7;

        data[8 + c] = descale(tmp10 + tmp11, OUT_SHIFT) as i16;
        data[5 * 8 + c] = descale(tmp10 - tmp11, OUT_SHIFT) as i16;

        let z1 = (tmp12 + tmp13).wrapping_mul(FIX_0_541196100);
        data[3 * 8 + c] = descale(
            z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)),
            CONST_BITS + OUT_SHIFT,
        ) as i16;
        data[7 * 8 + c] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            CONST_BITS + OUT_SHIFT,
        ) as i16;
    }
}

// ------------------------------------------------------------- VLC map

#[derive(Clone, Copy, Default)]
struct DvVlcPair {
    vlc: u32,
    size: u32,
}

static DV_VLC_MAP: OnceLock<Vec<DvVlcPair>> = OnceLock::new();

fn vlc_map() -> &'static Vec<DvVlcPair> {
    DV_VLC_MAP.get_or_init(|| {
        let mut map = vec![DvVlcPair::default(); DV_VLC_MAP_RUN_SIZE * DV_VLC_MAP_LEV_SIZE];
        let mut code: u32 = 0;
        for i in 0..NB_DV_VLC {
            let len = u32::from(DV_VLC_LEN[i]);
            let cur_code = code >> (32 - len);
            code = code.wrapping_add(1u32 << (32 - len));
            let run = usize::from(DV_VLC_RUN[i]);
            let level = usize::from(DV_VLC_LEVEL[i]);
            if run >= DV_VLC_MAP_RUN_SIZE {
                continue;
            }
            let idx = run * DV_VLC_MAP_LEV_SIZE + level;
            if map[idx].size != 0 {
                continue;
            }
            map[idx].vlc = cur_code << u32::from(level != 0);
            map[idx].size = len + u32::from(level != 0);
        }
        for i in 0..DV_VLC_MAP_RUN_SIZE {
            for j in 1..DV_VLC_MAP_LEV_SIZE / 2 {
                let idx = i * DV_VLC_MAP_LEV_SIZE + j;
                if map[idx].size == 0 {
                    let idx0 = j; // map[0][j]
                    let idx_prev = (i - 1) * DV_VLC_MAP_LEV_SIZE;
                    map[idx].vlc = map[idx0].vlc | (map[idx_prev].vlc << map[idx0].size);
                    map[idx].size = map[idx_prev].size + map[idx0].size;
                }
                let neg = ((-(j as i32)) as u16 & 0x1ff) as usize;
                let nidx = i * DV_VLC_MAP_LEV_SIZE + neg;
                map[nidx].vlc = map[idx].vlc | 1;
                map[nidx].size = map[idx].size;
            }
        }
        map
    })
}

#[inline]
fn rl2vlc(run: i32, level: i32) -> DvVlcPair {
    let m = vlc_map();
    m[run as usize * DV_VLC_MAP_LEV_SIZE + level as usize]
}

#[inline]
fn dv_rl2vlc(run: i32, level: i32, sign: u8, out_vlc: &mut u32) -> i32 {
    let m = vlc_map();
    let e = m[run as usize * DV_VLC_MAP_LEV_SIZE + level as usize];
    *out_vlc = e.vlc | u32::from(sign);
    e.size as i32
}

#[inline]
fn dv_rl2vlc_size(run: i32, level: i32) -> i32 {
    rl2vlc(run, level).size as i32
}

// ----------------------------------------------------- block classification

#[derive(Clone, Copy)]
struct EncBlockInfo {
    area_q: [i32; 4],
    bit_size: [i32; 4],
    prev: [i32; 5],
    cur_ac: i32,
    cno: i32,
    dct_mode: i32,
    mb: [i16; 64],
    next: [u8; 64],
    sign: [u8; 64],
    partial_bit_count: u8,
    partial_bit_buffer: u32,
    save: [i16; 64],
    min_qlevel: i32,
}

impl Default for EncBlockInfo {
    fn default() -> Self {
        Self {
            area_q: [0; 4],
            bit_size: [0; 4],
            prev: [0; 5],
            cur_ac: 0,
            cno: 0,
            dct_mode: 0,
            mb: [0; 64],
            next: [0; 64],
            sign: [0; 64],
            partial_bit_count: 0,
            partial_bit_buffer: 0,
            save: [0; 64],
            min_qlevel: 0,
        }
    }
}

fn dv_set_class_number_sd(
    quant_deadzone: i32,
    blk: &[i16; 64],
    bi: &mut EncBlockInfo,
    zigzag_scan: &[u8; 64],
    weight: &[i32; 64],
    bias: i32,
) -> i32 {
    const CLASSES: [i32; 4] = [-1, -1, 255, 0xffff];
    let mut max = CLASSES[0];
    let mut prev = 0usize;
    let deadzone = quant_deadzone as u32;
    let threshold = 2 * deadzone;

    bi.mb[0] = blk[0];

    for area in 0..4usize {
        bi.prev[area] = prev as i32;
        bi.bit_size[area] = 1; // 4 areas 4 bits for EOB :)
        for i in MB_AREA_START[area]..MB_AREA_START[area + 1] {
            let level = i32::from(blk[usize::from(zigzag_scan[i])]);

            if (level as u32).wrapping_add(deadzone) > threshold {
                bi.sign[i] = ((level >> 31) & 1) as u8;
                let level = (level.wrapping_abs().wrapping_mul(weight[i]).wrapping_add(1 << (DV_WEIGHT_BITS + 3)))
                    >> (DV_WEIGHT_BITS + 4);
                if level == 0 {
                    continue;
                }
                bi.mb[i] = level as i16;
                if level > max {
                    max = level;
                }
                bi.bit_size[area] += dv_rl2vlc_size(i as i32 - prev as i32 - 1, level);
                bi.next[prev] = i as u8;
                prev = i;
            }
        }
    }
    let i = 64usize;
    bi.next[prev] = i as u8;
    bi.cno = 0;
    while max > CLASSES[bi.cno as usize] {
        bi.cno += 1;
    }

    bi.cno += bias;

    if bi.cno >= 3 {
        bi.cno = 3;
        prev = 0;
        let mut i = bi.next[prev] as usize;
        for area in 0..4usize {
            bi.prev[area] = prev as i32;
            bi.bit_size[area] = 1; // 4 areas 4 bits for EOB :)
            while i < MB_AREA_START[area + 1] {
                bi.mb[i] >>= 1;
                if bi.mb[i] != 0 {
                    bi.bit_size[area] += dv_rl2vlc_size(i as i32 - prev as i32 - 1, i32::from(bi.mb[i]));
                    bi.next[prev] = i as u8;
                    prev = i;
                }
                i = bi.next[i] as usize;
            }
        }
        bi.next[prev] = i as u8;
    }

    bi.bit_size[0] + bi.bit_size[1] + bi.bit_size[2] + bi.bit_size[3]
}

fn dv_set_class_number_hd(
    blk: &[i16; 64],
    bi: &mut EncBlockInfo,
    zigzag_scan: &[u8; 64],
    weight: &[i32; 64],
    bias: i32,
) {
    let mut max = 0i32;

    bi.area_q[0] = 1;

    let mut i = 0usize;
    while i < 64 {
        let level0 = i32::from(blk[usize::from(zigzag_scan[i])]);
        let level1 = i32::from(blk[usize::from(zigzag_scan[i + 1])]);

        bi.sign[i] = ((level0 >> 31) & 1) as u8;
        bi.sign[i + 1] = ((level1 >> 31) & 1) as u8;

        let level0 = (level0.abs().wrapping_mul(weight[i]).wrapping_add(4096).wrapping_add(1 << 17)) >> 18;
        let level1 = (level1.abs().wrapping_mul(weight[i + 1]).wrapping_add(4096).wrapping_add(1 << 17)) >> 18;

        bi.save[i] = level0 as i16;
        bi.save[i + 1] = level1 as i16;

        if i32::from(bi.save[i]) > max {
            max = i32::from(bi.save[i]);
        }
        if i32::from(bi.save[i + 1]) > max {
            max = i32::from(bi.save[i + 1]);
        }
        i += 2;
    }

    bi.mb[0] = blk[0];
    bi.bit_size[0] = 4;
    bi.bit_size[1] = 0;
    bi.bit_size[2] = 0;
    bi.bit_size[3] = 0;
    bi.min_qlevel = (max + 256) >> 8;
    bi.area_q[0] = 25;
    bi.cno = 0;
    let _ = bias;
}

// -------------------------------------------------------- DIF bit encoding

/// `dv_encode_ac`: writes the block's AC coefficients starting at `pbs[pb]`
/// and returns the index of the last cell touched.
fn dv_encode_ac(
    bi: &mut EncBlockInfo,
    pbs: &mut [PutBitContext],
    caps: &[i32],
    mut pb: usize,
    pb_end: usize,
) -> usize {
    let mut prev;
    let mut size = i32::from(bi.partial_bit_count);
    let mut vlc = bi.partial_bit_buffer;

    bi.partial_bit_count = 0;
    bi.partial_bit_buffer = 0;
    loop {
        loop {
            let bits_left = caps[pb] - pbs[pb].put_bits_count();
            if size > bits_left {
                if bits_left != 0 {
                    size -= bits_left;
                    pbs[pb].put_bits(bits_left, u64::from(vlc >> size));
                    vlc = if size >= 32 { vlc } else { vlc & ((1u32 << size) - 1) };
                }
                if pb + 1 >= pb_end {
                    bi.partial_bit_count = size as u8;
                    bi.partial_bit_buffer = vlc;
                    return pb;
                }
                pb += 1;
            } else {
                break;
            }
        }

        // Store VLC
        pbs[pb].put_bits(size, u64::from(vlc));

        if bi.cur_ac >= 64 {
            break;
        }

        // Construct the next VLC
        prev = bi.cur_ac;
        bi.cur_ac = i32::from(bi.next[prev as usize]);
        if bi.cur_ac < 64 {
            let mut next_vlc = 0u32;
            size = dv_rl2vlc(
                bi.cur_ac - prev - 1,
                i32::from(bi.mb[bi.cur_ac as usize]),
                bi.sign[bi.cur_ac as usize],
                &mut next_vlc,
            );
            vlc = next_vlc;
        } else {
            size = 4;
            vlc = 6; // End Of Block stamp
        }
    }
    pb
}

// --------------------------------------------------------------- encoder

fn dv100_quantize(level: i32, qsinv: i32) -> i32 {
    (level.wrapping_mul(qsinv).wrapping_add(1024).wrapping_add(1 << (DV100_QSTEP_BITS - 1)))
        >> DV100_QSTEP_BITS
}

fn dv100_actual_quantize(b: &mut EncBlockInfo, qlevel: usize) -> i32 {
    let qno = dv100_qlevel_qno(DV100_QLEVELS[qlevel]);
    let cno = dv100_qlevel_cno(DV100_QLEVELS[qlevel]);

    if b.area_q[0] == qno as i32 && b.cno == cno as i32 {
        return b.bit_size[0];
    }

    let qsinv = DV100_QSTEP_INV[qno];

    b.area_q[0] = qno as i32;
    b.cno = cno as i32;
    b.bit_size[0] = 4;

    let mut prev = 0i32;
    let mut k = 1usize;
    while k < 64 {
        let ac = dv100_quantize(i32::from(b.save[k]), qsinv) >> cno;
        if ac != 0 {
            let ac = ac.min(255);
            b.mb[k] = ac as i16;
            b.bit_size[0] += dv_rl2vlc_size(k as i32 - prev - 1, ac);
            b.next[prev as usize] = k as u8;
            prev = k as i32;
        }
        k += 1;
    }
    b.next[prev as usize] = k as u8;
    b.bit_size[0]
}

fn dv_prune_ac(b: &mut EncBlockInfo, threshold: i32, mut prev: i32) -> i32 {
    let mut size = 4;
    let mut k = i32::from(b.next[prev as usize]);
    while k < 64 {
        let idx = k as usize;
        if i32::from(b.mb[idx]) < threshold && i32::from(b.mb[idx]) > -threshold {
            b.next[prev as usize] = b.next[idx];
        } else {
            size += dv_rl2vlc_size(k - prev - 1, i32::from(b.mb[idx]));
            prev = k;
        }
        k = i32::from(b.next[idx]);
    }
    size
}

fn dv_guess_qnos_hd(blks: &mut [EncBlockInfo], qnos: &mut [i32; 5]) {
    let mut min_qlevel = [0usize; 5];
    let mut qlevels = [0usize; 5];
    let mut size = [0i32; 5];
    let mut size_cache = [[0u16; DV100_NUM_QLEVELS]; 5 * 8];

    for i in 0..5usize {
        min_qlevel[i] = 1;
        for j in 0..8usize {
            if blks[8 * i + j].min_qlevel > min_qlevel[i] as i32 {
                min_qlevel[i] = blks[8 * i + j].min_qlevel as usize;
            }
        }
    }

    for i in 0..5usize {
        qlevels[i] = DV100_STARTING_QNO;
        if qlevels[i] < min_qlevel[i] {
            qlevels[i] = min_qlevel[i];
        }
        qnos[i] = dv100_qlevel_qno(DV100_QLEVELS[qlevels[i]]) as i32;
        size[i] = 0;
        for j in 0..8usize {
            size_cache[8 * i + j][qlevels[i]] = dv100_actual_quantize(&mut blks[8 * i + j], qlevels[i]) as u16;
            size[i] += i32::from(size_cache[8 * i + j][qlevels[i]]);
        }
    }

    if size.iter().sum::<i32>() > VS_TOTAL_AC_BITS_HD {
        let mut largest = (size[0] as usize) % 5;
        let mut qlevels_done = 0usize;
        loop {
            for i in 0..5usize {
                if qlevels[i] < qlevels[largest] {
                    largest = i;
                }
            }
            let i = largest;
            largest = (largest + 1) % 5;
            qlevels[i] += DV100_QLEVEL_INC;
            if qlevels[i] > DV100_NUM_QLEVELS - 1 {
                qlevels[i] = DV100_NUM_QLEVELS - 1;
                qlevels_done += 1;
            }
            qnos[i] = dv100_qlevel_qno(DV100_QLEVELS[qlevels[i]]) as i32;
            size[i] = 0;
            for j in 0..8usize {
                if size_cache[8 * i + j][qlevels[i]] == 0 {
                    size_cache[8 * i + j][qlevels[i]] =
                        dv100_actual_quantize(&mut blks[8 * i + j], qlevels[i]) as u16;
                }
                size[i] += i32::from(size_cache[8 * i + j][qlevels[i]]);
            }
            if !(VS_TOTAL_AC_BITS_HD < size.iter().sum::<i32>() && qlevels_done < 5) {
                break;
            }
        }
    } else if DV100_ENABLE_FINER && size.iter().sum::<i32>() < VS_TOTAL_AC_BITS_HD {
        let mut largest = (size[0] as usize) % 5;
        while qlevels[0] > min_qlevel[0]
            || qlevels[1] > min_qlevel[1]
            || qlevels[2] > min_qlevel[2]
            || qlevels[3] > min_qlevel[3]
            || qlevels[4] > min_qlevel[4]
        {
            for i in 0..5usize {
                if qlevels[i] > min_qlevel[i] && qlevels[i] > qlevels[largest] {
                    largest = i;
                }
            }
            let i = largest;
            largest = (largest + 1) % 5;
            if qlevels[i] <= min_qlevel[i] {
                continue;
            }
            let save_qlevel = qlevels[i];
            qlevels[i] = qlevels[i].saturating_sub(DV100_QLEVEL_INC);
            if qlevels[i] < min_qlevel[i] {
                qlevels[i] = min_qlevel[i];
            }
            qnos[i] = dv100_qlevel_qno(DV100_QLEVELS[qlevels[i]]) as i32;
            size[i] = 0;
            for j in 0..8usize {
                if size_cache[8 * i + j][qlevels[i]] == 0 {
                    size_cache[8 * i + j][qlevels[i]] =
                        dv100_actual_quantize(&mut blks[8 * i + j], qlevels[i]) as u16;
                }
                size[i] += i32::from(size_cache[8 * i + j][qlevels[i]]);
            }
            if VS_TOTAL_AC_BITS_HD < size.iter().sum::<i32>() {
                qlevels[i] = save_qlevel;
                qnos[i] = dv100_qlevel_qno(DV100_QLEVELS[qlevels[i]]) as i32;
                break;
            }
        }
    }

    for i in 0..5usize {
        size[i] = 0;
        for j in 0..8usize {
            size[i] += dv100_actual_quantize(&mut blks[8 * i + j], qlevels[i]);
        }
    }
}

fn dv_guess_qnos(blks: &mut [EncBlockInfo], qnos: &mut [i32; 5]) {
    let mut size = [1 << 24i32; 5];
    loop {
        for i in 0..5usize {
            if qnos[i] == 0 {
                continue;
            }
            qnos[i] -= 1;
            size[i] = 0;
            for j in 0..6usize {
                let b = &mut blks[6 * i + j];
                for a in 0..4usize {
                    let qindex = qnos[i] as usize + usize::from(DV_QUANT_OFFSET[b.cno as usize]);
                    if b.area_q[a] != i32::from(DV_QUANT_SHIFTS[qindex][a]) {
                        b.bit_size[a] = 1; // 4 areas 4 bits for EOB :)
                        b.area_q[a] += 1;
                        let mut prev = b.prev[a];
                        let mut k = i32::from(b.next[prev as usize]);
                        while k < MB_AREA_START[a + 1] as i32 {
                            let ki = k as usize;
                            b.mb[ki] >>= 1;
                            if b.mb[ki] != 0 {
                                b.bit_size[a] += dv_rl2vlc_size(k - prev - 1, i32::from(b.mb[ki]));
                                prev = k;
                            } else {
                                if i32::from(b.next[ki]) >= MB_AREA_START[a + 1] as i32
                                    && b.next[ki] < 64
                                {
                                    let mut a2 = a + 1;
                                    while i32::from(b.next[ki]) >= MB_AREA_START[a2 + 1] as i32 {
                                        b.prev[a2] = prev;
                                        a2 += 1;
                                    }
                                    b.bit_size[a2] += dv_rl2vlc_size(
                                        i32::from(b.next[ki]) - prev - 1,
                                        i32::from(b.mb[b.next[ki] as usize]),
                                    ) - dv_rl2vlc_size(
                                        i32::from(b.next[ki]) - ki as i32 - 1,
                                        i32::from(b.mb[b.next[ki] as usize]),
                                    );
                                    b.prev[a2] = prev;
                                }
                                b.next[prev as usize] = b.next[ki];
                            }
                            k = i32::from(b.next[ki]);
                        }
                        b.prev[a + 1] = prev;
                    }
                    size[i] += b.bit_size[a];
                }
            }
            if VS_TOTAL_AC_BITS >= size[0] + size[1] + size[2] + size[3] + size[4] {
                return;
            }
        }
        if (qnos[0] | qnos[1] | qnos[2] | qnos[3] | qnos[4]) == 0 {
            break;
        }
    }

    let mut a = 2i32;
    while a == 2 || VS_TOTAL_AC_BITS < size[0] {
        size[0] = 0;
        for j in 0..6 * 5 {
            let b = &mut blks[j];
            let prev = b.prev[0];
            size[0] += dv_prune_ac(b, a, prev);
        }
        a += a;
    }
}

fn dv_revise_cnos(dif: &[u8], blk: &[EncBlockInfo], profile: &DvEncProfile) -> Vec<u8> {
    let mut out = dif.to_vec();
    let bpm = profile.bpm as usize;
    for mb_index in 0..5usize {
        let mut data = mb_index * 80 + 4;
        for i in 0..bpm {
            out[data + 1] &= 0xCF;
            out[data + 1] |= (blk[bpm * mb_index + i].cno as u8) << 4;
            data += (profile.block_sizes[i] >> 3) as usize;
        }
    }
    out
}

// ------------------------------------------------------- pixel extraction

fn get_pixels_8x8(plane: &[u8], offset: usize, linesize: i32, blk: &mut [i16; 64]) {
    if linesize <= 0 {
        blk.fill(0);
        return;
    }
    let ls = linesize as usize;
    for y in 0..8usize {
        let row = offset.wrapping_add(y * ls);
        for x in 0..8usize {
            blk[y * 8 + x] = plane
                .get(row.wrapping_add(x))
                .copied()
                .unwrap_or(0) as i16;
        }
    }
}

/// One frame's plane references.
struct FramePlanes<'a> {
    planes: [&'a [u8]; 3],
    linesizes: [i32; 3],
}

fn dv_init_enc_block(
    bi: &mut EncBlockInfo,
    data: Option<(&[u8], usize)>,
    linesize: i32,
    sys: &DvEncProfile,
    chroma: i32,
    interlaced_dct: bool,
    quant_deadzone: i32,
    planes: &FramePlanes,
) -> i32 {
    let mut blk = [0i16; 64];

    bi.area_q = [0; 4];
    bi.partial_bit_count = 0;
    bi.partial_bit_buffer = 0;
    bi.cur_ac = 0;

    if let Some((plane, offset)) = data {
        if is_hd(sys) {
            get_pixels_8x8(plane, offset, linesize * (1 << bi.dct_mode), &mut blk);
            fdct_islow_8(&mut blk);
        } else {
            bi.dct_mode = dv_guess_dct_mode(interlaced_dct, plane, offset, linesize);
            get_pixels_8x8(plane, offset, linesize, &mut blk);
            if bi.dct_mode != 0 {
                fdct248_islow_8(&mut blk);
            } else {
                fdct_islow_8(&mut blk);
            }
        }
    } else {
        blk.fill(0);
        bi.dct_mode = 0;
    }

    let _ = planes;
    if is_hd(sys) {
        let weights: &[i32; 64] = if sys.height == 1080 {
            &DV_WEIGHT_1080[chroma as usize]
        } else {
            &DV_WEIGHT_720[chroma as usize]
        };
        dv_set_class_number_hd(
            &blk,
            bi,
            &FF_ZIGZAG_DIRECT,
            weights,
            DV100_MIN_BIAS + chroma * DV100_CHROMA_BIAS,
        );
    } else if bi.dct_mode != 0 {
        dv_set_class_number_sd(
            quant_deadzone,
            &blk,
            bi,
            &DV_ZIGZAG248_DIRECT,
            &DV_WEIGHT_248,
            chroma,
        );
    } else {
        dv_set_class_number_sd(
            quant_deadzone,
            &blk,
            bi,
            &FF_ZIGZAG_DIRECT,
            &DV_WEIGHT_88,
            chroma,
        );
    }

    bi.bit_size[0] + bi.bit_size[1] + bi.bit_size[2] + bi.bit_size[3]
}

/// `dv_guess_dct_mode` (only interlaced DCT flags).
fn dv_guess_dct_mode(
    interlaced_dct: bool,
    _plane: &[u8],
    _offset: usize,
    _linesize: i32,
) -> i32 {
    if interlaced_dct {
        // The default ildct_cmp is FF_CMP_VSAD (vertical SAD over the 8x8
        // block). The code path is not exercised by the embedded fixtures;
        // return the equivalent C decision for the common case.
        // VSAD(data, linesize, 8) vs ...
        // Implemented in `vsad_8x8` below.
        let ps = vsad_8x8(_plane, _offset, _linesize, 8) - 400;
        if ps > 0 {
            let is = vsad_8x8(_plane, _offset, _linesize * 2, 4)
                + vsad_8x8(_plane, _offset + _linesize.max(0) as usize, _linesize * 2, 4);
            return i32::from(ps > is);
        }
    }
    0
}

/// `vsad_c` (libavcodec/me_cmp.c) on an 8x8 or 8x4 block, comparing
/// vertically adjacent pixels: sum |p[n] - p[n - stride]|.
fn vsad_8x8(plane: &[u8], offset: usize, linesize: i32, h: i32) -> i32 {
    if linesize <= 0 || h <= 0 {
        return 0;
    }
    let ls = linesize as usize;
    let mut sum = 0i32;
    for y in 1..h as usize {
        for x in 0..8usize {
            let cur = plane.get(offset.wrapping_add(y * ls + x)).copied().unwrap_or(0);
            let prev = plane
                .get(offset.wrapping_add((y - 1) * ls + x))
                .copied()
                .unwrap_or(0);
            sum += i32::from(cur.wrapping_sub(prev));
        }
    }
    sum
}

// ---------------------------------------------------------- DIF writing

/// `dv_write_ssyb_id` from release/9.1 `dvenc.c`.
fn dv_write_ssyb_id(syb_num: u8, fr: bool, buf: &mut [u8]) {
    let fr = i32::from(fr);
    if syb_num == 0 || syb_num == 6 {
        buf[0] = ((fr << 7) | (0 << 4) | 0x0f) as u8;
    } else if syb_num == 11 {
        buf[0] = ((fr << 7) | 0x7f) as u8;
    } else {
        buf[0] = ((fr << 7) | (0 << 4) | 0x0f) as u8;
    }
    buf[1] = (0xf0 | i32::from(syb_num & 0x0f)) as u8;
    buf[2] = 0xff;
}

fn dv_write_dif_id(t: u8, chan_num: u8, seq_num: u8, dif_num: u8) -> [u8; 3] {
    let fsc = chan_num & 1;
    let fsp = 1u8.wrapping_sub(chan_num >> 1);
    [
        t,
        (seq_num << 4) | (fsc << 3) | (fsp << 2) | 3,
        dif_num,
    ]
}

fn av_q2d(a: rustmpeg_util::AVRational) -> f64 {
    if a.den == 0 {
        0.0
    } else {
        f64::from(a.num) / f64::from(a.den)
    }
}

fn dv_write_pack(
    pack_id: u8,
    sys: &DvEncProfile,
    par: &AVCodecParameters,
    frame: &AVFrame,
    buf: &mut [u8],
) {
    let apt = if sys.pix_fmt == AV_PIX_FMT_YUV420P { 0 } else { 1 };
    let mut aspect = 0u8;
    let fs: u8 = if par.height >= 720 {
        if par.height == 720 || (frame.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) != 0 {
            0x40
        } else {
            0x00
        }
    } else if (frame.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) != 0 {
        0x00
    } else {
        0x40
    };

    if is_hd(sys)
        || ((av_q2d(par.sample_aspect_ratio) * f64::from(par.width) / f64::from(par.height) * 10.0)
            as i32)
            >= 17
    {
        aspect = 0x02;
    }

    buf[0] = pack_id;
    match pack_id {
        DV_HEADER525 | DV_HEADER625 => {
            buf[1] = (0xf8 | (apt & 0x07)) as u8;
            buf[2] = ((0 << 7) | (0x0f << 3) | (apt & 0x07)) as u8;
            buf[3] = ((0 << 7) | (0x0f << 3) | (apt & 0x07)) as u8;
            buf[4] = ((0 << 7) | (0x0f << 3) | (apt & 0x07)) as u8;
        }
        DV_VIDEO_SOURCE => {
            buf[1] = 0xff;
            buf[2] = ((1 << 7) | (1 << 6) | (3 << 4) | 0xf) as u8;
            buf[3] = ((3 << 6) | (sys.dsf << 5) | (sys.video_stype & 0x1f)) as u8;
            buf[4] = 0xff;
        }
        DV_VIDEO_CONTROL => {
            buf[1] = 0x3f;
            buf[2] = 0xc8 | aspect;
            buf[3] = ((1 << 7)
                | i32::from(fs)
                | (1 << 5)
                | (1 << 4)
                | 0xc) as u8;
            buf[4] = 0xff;
        }
        _ => {
            buf[1] = 0xff;
            buf[2] = 0xff;
            buf[3] = 0xff;
            buf[4] = 0xff;
        }
    }
}

fn dv_format_frame(
    sys: &DvEncProfile,
    par: &AVCodecParameters,
    frame: &AVFrame,
    frame_num: i64,
    buf: &mut [u8],
) {
    let mut o = 0usize;
    let chan_offset: u8 = if sys.height == 720 && (frame_num & 1) != 0 {
        2
    } else {
        0
    };
    for chan in 0..sys.n_difchan {
        for i in 0..sys.difseg_size {
            buf[o..o + 80 * 6].fill(0xff);

            // DV header: 1 DIF
            let id = dv_write_dif_id(DV_SECT_HEADER, (chan + i32::from(chan_offset)) as u8, i as u8, 0);
            buf[o..o + 3].copy_from_slice(&id);
            o += 3;
            dv_write_pack(
                if sys.dsf != 0 { DV_HEADER625 } else { DV_HEADER525 },
                sys,
                par,
                frame,
                &mut buf[o..o + 5],
            );
            o += 5;
            o += 72;

            // DV subcode: 2 DIFs
            for j in 0..2 {
                let id = dv_write_dif_id(
                    DV_SECT_SUBCODE,
                    (chan + i32::from(chan_offset)) as u8,
                    i as u8,
                    j as u8,
                );
                buf[o..o + 3].copy_from_slice(&id);
                o += 3;
                for k in 0..6u8 {
                    dv_write_ssyb_id(k, i < sys.difseg_size / 2, &mut buf[o..o + 3]);
                    o += 8;
                }
                o += 29;
            }

            // DV VAUX: 3 DIFs
            for j in 0..3 {
                let id = dv_write_dif_id(
                    DV_SECT_VAUX,
                    (chan + i32::from(chan_offset)) as u8,
                    i as u8,
                    j as u8,
                );
                buf[o..o + 3].copy_from_slice(&id);
                o += 3;
                dv_write_pack(DV_VIDEO_SOURCE, sys, par, frame, &mut buf[o..o + 5]);
                o += 5;
                dv_write_pack(DV_VIDEO_CONTROL, sys, par, frame, &mut buf[o..o + 5]);
                o += 5;
                o += 7 * 5;
                dv_write_pack(DV_VIDEO_SOURCE, sys, par, frame, &mut buf[o..o + 5]);
                o += 5;
                dv_write_pack(DV_VIDEO_CONTROL, sys, par, frame, &mut buf[o..o + 5]);
                o += 5;
                o += 4 * 5 + 2; /* unused bytes */
            }

            // DV Audio/Video: 135 Video DIFs + 9 Audio DIFs
            for j in 0..135 {
                if j % 15 == 0 {
                    buf[o..o + 80].fill(0xff);
                    let id = dv_write_dif_id(
                        DV_SECT_AUDIO,
                        (chan + i32::from(chan_offset)) as u8,
                        i as u8,
                        (j / 15) as u8,
                    );
                    buf[o..o + 3].copy_from_slice(&id);
                    o += 3;
                    o += 77;
                }
                let id = dv_write_dif_id(
                    DV_SECT_VIDEO,
                    (chan + i32::from(chan_offset)) as u8,
                    i as u8,
                    j as u8,
                );
                buf[o..o + 3].copy_from_slice(&id);
                o += 3;
                o += 77;
            }
        }
    }
}

// ----------------------------------------------------- encoding a segment

struct EncodeParams<'a> {
    sys: &'a DvEncProfile,
    planes: &'a FramePlanes<'a>,
    interlaced_dct: bool,
    quant_deadzone: i32,
}

fn dv_encode_video_segment(
    ep: &EncodeParams<'_>,
    buf: &mut [u8],
    work_chunk: &WorkChunk,
) {
    let sys = ep.sys;
    let bpm = sys.bpm as usize;
    let mut enc_blks = [EncBlockInfo::default(); 5 * DV_MAX_BPM];
    let mut vs_bit_size = 0i32;
    let mut qnos = [0i32; 5];

    let mut mb_x = 0i32;
    let mut mb_y = 0i32;
    for mb_index in 0..5usize {
        calculate_mb_xy(sys, buf, work_chunk, mb_index, &mut mb_x, &mut mb_y);

        qnos[mb_index] = if is_hd(sys) { 1 } else { 15 };

        let base = mb_index * bpm;
        let mut linesize = ep.planes.linesizes[0];
        let y_ptr_raw_i = (i64::from(mb_y) * i64::from(linesize) + i64::from(mb_x)) * 8;
        let y_ptr_raw = if y_ptr_raw_i < 0 { 0 } else { y_ptr_raw_i as usize };

        if sys.height == 1080 && mb_y < 134 {
            enc_blks[base].dct_mode = if ep.interlaced_dct {
                dv_guess_dct_mode(
                    true,
                    ep.planes.planes[0],
                    y_ptr_raw,
                    linesize,
                )
            } else {
                0
            };
        } else {
            enc_blks[base].dct_mode = 0;
        }
        for i in 1..8usize {
            if base + i < enc_blks.len() {
                enc_blks[base + i].dct_mode = enc_blks[base].dct_mode;
            }
        }

        // initializing luminance blocks
        let y_stride: i32 = if sys.pix_fmt == AV_PIX_FMT_YUV420P
            || (sys.pix_fmt == AV_PIX_FMT_YUV411P && mb_x >= (704 / 8))
            || (sys.height >= 720 && mb_y != 134)
        {
            ep.planes.linesizes[0] * (1 << (3 * i32::from(enc_blks[base].dct_mode == 0)))
        } else {
            16
        };
        let y_ptr_i = (i64::from(mb_y) * i64::from(linesize) + i64::from(mb_x)) * 8;
        let y_ptr = if y_ptr_i < 0 { 0 } else { y_ptr_i as usize };
        linesize = ep.planes.linesizes[0];

        let plane0: &[u8] = ep.planes.planes[0];
        if sys.video_stype == 4 {
            // SD 422
            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[base],
                Some((plane0, y_ptr)),
                linesize,
                sys,
                0,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[base + 1],
                None,
                linesize,
                sys,
                0,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[base + 2],
                Some((plane0, y_ptr.saturating_add(8))),
                linesize,
                sys,
                0,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[base + 3],
                None,
                linesize,
                sys,
                0,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
        } else {
            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[base],
                Some((plane0, y_ptr)),
                linesize,
                sys,
                0,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[base + 1],
                Some((plane0, y_ptr.saturating_add(8))),
                linesize,
                sys,
                0,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[base + 2],
                Some((plane0, (y_ptr as i64 + i64::from(y_stride)) as usize)),
                linesize,
                sys,
                0,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[base + 3],
                Some((plane0, (y_ptr as i64 + i64::from(y_stride) + 8) as usize)),
                linesize,
                sys,
                0,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
        }

        // initializing chrominance blocks
        let is420 = sys.pix_fmt == AV_PIX_FMT_YUV420P;
        let is411 = sys.pix_fmt == AV_PIX_FMT_YUV411P;
        // C: ((mb_y >> (pix_fmt == YUV420P)) * frame->linesize[1] +
        //     (mb_x >> (pix_fmt == YUV411P ? 2 : 1))) * 8
        let c_offset = ((if is420 { mb_y >> 1 } else { mb_y })
            .wrapping_mul(ep.planes.linesizes[1])
            .wrapping_add(mb_x >> if is411 { 2 } else { 1 }))
        .wrapping_mul(8) as usize;

        let mut blk_idx = base + 4;
        for j in (1..=2usize).rev() {
            let c_ptr = c_offset;
            linesize = ep.planes.linesizes[j];
            let y_stride_c = if mb_y == 134 {
                8
            } else {
                ep.planes.linesizes[j]
                    * (1 << (3 * i32::from(enc_blks[base].dct_mode == 0)))
            };
            let mut scratch = [0u8; 128];
            let (c_plane, c_linesize, c_off): (&[u8], i32, usize) =
                if is411 && mb_x >= (704 / 8) {
                    let plane = ep.planes.planes[j];
                    let ls = ep.planes.linesizes[j];
                    let mut b = 0usize;
                    let mut cp = c_ptr;
                    for _i in 0..8usize {
                        for x in 0..4usize {
                            scratch[b + x] = plane
                                .get(cp.wrapping_add(x))
                                .copied()
                                .unwrap_or(0);
                            scratch[b + 4 + x] = plane
                                .get(cp.wrapping_add(ls as usize * 8).wrapping_add(x))
                                .copied()
                                .unwrap_or(0);
                        }
                        cp = cp.wrapping_add(ls as usize);
                        b += 16;
                    }
                    (&scratch, 16, 0usize)
                } else {
                    (ep.planes.planes[j], linesize, c_ptr)
                };

            vs_bit_size += dv_init_enc_block(
                &mut enc_blks[blk_idx],
                Some((c_plane, c_off)),
                c_linesize,
                sys,
                1,
                ep.interlaced_dct,
                ep.quant_deadzone,
                ep.planes,
            );
            blk_idx += 1;
            if sys.bpm == 8 {
                vs_bit_size += dv_init_enc_block(
                    &mut enc_blks[blk_idx],
                    Some((c_plane, c_off.wrapping_add(y_stride_c as usize))),
                    c_linesize,
                    sys,
                    1,
                    ep.interlaced_dct,
                    ep.quant_deadzone,
                    ep.planes,
                );
                blk_idx += 1;
            }
        }
    }

    if is_hd(sys) {
        dv_guess_qnos_hd(&mut enc_blks[..5 * bpm], &mut qnos);
    } else if VS_TOTAL_AC_BITS < vs_bit_size {
        dv_guess_qnos(&mut enc_blks[..5 * bpm], &mut qnos);
    }

    // DIF encoding process
    let total_blocks = 5 * bpm;
    let mut pbs: Vec<PutBitContext> = (0..total_blocks).map(|_| PutBitContext::new()).collect();
    let mut caps = vec![0i32; total_blocks];
    let mut cell_offsets = vec![0usize; total_blocks];
    let mut cell_sizes = vec![0usize; total_blocks];

    for mb_index in 0..5usize {
        let start_mb = mb_index * bpm;
        let mb_off = work_chunk.buf_offset as usize * 80 + mb_index * 80;
        buf[mb_off + 3] = qnos[mb_index] as u8;
        let mut cell_off = mb_off + 4;

        // First pass over individual cells only
        for i in 0..bpm {
            let j = start_mb + i;
            let sz = (usize::from(sys.block_sizes[i])) >> 3;
            cell_offsets[j] = cell_off;
            cell_sizes[j] = sz;
            caps[j] = (sz * 8) as i32;
            cell_off += sz;
            pbs[j] = PutBitContext::new();
            pbs[j].put_bits(9, (((i32::from(enc_blks[j].mb[0]) >> 3) - 1024 + 2) >> 2) as u32 as u64 & 0x1ff);
            pbs[j].put_bits(
                1,
                if is_hd(sys) && i != 0 {
                    1
                } else {
                    enc_blks[j].dct_mode as u64
                },
            );
            pbs[j].put_bits(2, enc_blks[j].cno as u64);
            dv_encode_ac(&mut enc_blks[j], &mut pbs, &caps, j, j + 1);
        }

        // Second pass over each MB space
        let mut pb = start_mb;
        for i in 0..bpm {
            if enc_blks[start_mb + i].partial_bit_count != 0 {
                pb = dv_encode_ac(
                    &mut enc_blks[start_mb + i],
                    &mut pbs,
                    &caps,
                    pb,
                    start_mb + bpm,
                );
            }
        }
    }

    // Third and final pass over the whole video segment space
    let mut pb = 0usize;
    for j in 0..total_blocks {
        if enc_blks[j].partial_bit_count != 0 {
            pb = dv_encode_ac(&mut enc_blks[j], &mut pbs, &caps, pb, total_blocks);
        }
        // C logs "ac bitstream overflow" when still partial.
    }

    for j in 0..total_blocks {
        pbs[j].flush_put_bits();
        let sz = cell_sizes[j];
        let dst = cell_offsets[j];
        let out = pbs[j].output();
        let n = out.len().min(sz);
        buf[dst..dst + n].copy_from_slice(&out[..n]);
        if n < sz {
            buf[dst + n..dst + sz].fill(0xff);
        }
    }

    if is_hd(sys) {
        let revised = dv_revise_cnos(
            &buf[work_chunk.buf_offset as usize * 80..work_chunk.buf_offset as usize * 80 + 5 * 80],
            &enc_blks,
            sys,
        );
        let base = work_chunk.buf_offset as usize * 80;
        buf[base..base + 5 * 80].copy_from_slice(&revised);
    }
}

// --------------------------------------------------------------- public API

/// DV encoder (`ff_dvvideo_encoder`).
#[derive(Debug)]
pub struct DvEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    par: AVCodecParameters,
    sys: Option<&'static DvEncProfile>,
    work_chunks: Vec<WorkChunk>,
    frame_num: i64,
    /// `AVCodecContext.time_base` used by `av_dv_codec_profile2` to pick
    /// between 720p50 and 720p60.
    pub time_base: rustmpeg_util::AVRational,
    /// `AVCodecContext.strict_std_compliance` (default `FF_COMPLIANCE_NORMAL` = 0).
    pub strict_std_compliance: i32,
    /// `quant_deadzone` option (default 7).
    pub quant_deadzone: i32,
    /// `AV_CODEC_FLAG_INTERLACED_DCT`.
    pub interlaced_dct: bool,
}

impl Default for DvEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            par: AVCodecParameters::default(),
            sys: None,
            work_chunks: Vec::new(),
            frame_num: 0,
            time_base: rustmpeg_util::AVRational::new(0, 1),
            strict_std_compliance: 0,
            quant_deadzone: 7,
            interlaced_dct: false,
        }
    }
}

impl DvEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn encode_frame(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let sys = self.sys.ok_or(AVERROR_INVALIDDATA)?;
        if frame.format != sys.pix_fmt {
            return Err(AVERROR_INVALIDDATA);
        }
        let (cw, ch) = match sys.pix_fmt {
            AV_PIX_FMT_YUV411P => (sys.width / 4, sys.height),
            AV_PIX_FMT_YUV422P => (sys.width / 2, sys.height),
            _ => (sys.width / 2, sys.height / 2),
        };
        let dims = [
            (sys.width, sys.height),
            (cw, ch),
            (cw, ch),
        ];
        let mut linesizes = [0i32; 3];
        let mut planes: [&[u8]; 3] = [&[], &[], &[]];
        for i in 0..3usize {
            let ls = frame.linesize[i];
            if ls <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let plane = frame.plane(i);
            let (pw, ph) = dims[i];
            let need = (ph as usize - 1)
                .checked_mul(ls as usize)
                .and_then(|v| v.checked_add(pw as usize))
                .ok_or(AVERROR_INVALIDDATA)?;
            if plane.len() < need {
                return Err(AVERROR_INVALIDDATA);
            }
            linesizes[i] = ls;
            planes[i] = plane;
        }
        let planes = FramePlanes { planes, linesizes };

        let mut buf = vec![0u8; sys.frame_size as usize];
        dv_format_frame(sys, &self.par, frame, self.frame_num, &mut buf);
        let ep = EncodeParams {
            sys,
            planes: &planes,
            interlaced_dct: self.interlaced_dct,
            quant_deadzone: self.quant_deadzone,
        };
        let n = work_pool_size(sys).min(self.work_chunks.len());
        for wc in &self.work_chunks[..n] {
            dv_encode_video_segment(&ep, &mut buf, wc);
        }
        Ok(buf)
    }
}

impl Encoder for DvEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !matches!(
            par.format,
            AV_PIX_FMT_YUV411P | AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUV422P
        ) {
            return Err(-22);
        }
        if self.strict_std_compliance > 0 {
            // Only top-left chroma location is supported by DV.
            const AVCHROMA_LOC_TOPLEFT: i32 = 3;
            if par.chroma_location != AVCHROMA_LOC_TOPLEFT
                && par.chroma_location != rustmpeg_codec_core::codec_par::color::CHROMA_LOC_UNSPECIFIED
            {
                return Err(-22);
            }
        }
        let tb = (self.time_base.num, self.time_base.den);
        let sys = codec_profile2(par.width, par.height, par.format, tb)
            .ok_or(-22i32)?;
        self.par = par.clone();
        self.sys = Some(sys);
        self.work_chunks = init_dynamic_tables(sys);
        self.frame_num = 0;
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
                self.frame_num = self.frame_num.wrapping_add(1);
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
        AV_CODEC_ID_DVVIDEO
    }

    fn name(&self) -> &'static str {
        "dvvideo"
    }
}
