//! `libavcodec/proresenc_kostya_common.c` + `proresenc_kostya_common.h` -
//! shared ProRes (`prores_ks`) encoder tables, init and header writers.
//!
//! Literal port of:
//! * `ff_prores_kostya_encode_init()`
//! * `ff_prores_kostya_write_frame_header()`
//! * `ff_prores_kostya_write_picture_header()`
//! * `ff_mov_csp_translate()` (`libavcodec/proresdata.h`)
//!
//! plus the profile / quantiser-matrix tables and constants from
//! `proresenc_kostya_common.h`.

use rustmpeg_util::pixfmt::{AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_YUV422P10LE};
use rustmpeg_util::{av_pix_fmt_desc_get, AVERROR_INVALIDDATA};

/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;

/// `CFACTOR_Y422`.
pub const CFACTOR_Y422: i32 = 2;
/// `CFACTOR_Y444`.
pub const CFACTOR_Y444: i32 = 3;
/// `MAX_MBS_PER_SLICE`.
pub const MAX_MBS_PER_SLICE: usize = 8;
/// `MAX_PLANES`.
pub const MAX_PLANES: usize = 4;
/// `NUM_MB_LIMITS`.
pub const NUM_MB_LIMITS: usize = 4;
/// `MAX_STORED_Q`.
pub const MAX_STORED_Q: usize = 16;

/// `FF_QP2LAMBDA`.
pub const FF_QP2LAMBDA: i32 = 118;
/// `FF_INPUT_BUFFER_MIN_SIZE`.
pub const FF_INPUT_BUFFER_MIN_SIZE: i32 = 16384;
/// `FRAME_ID` (`MKBETAG('i','c','p','f')`).
pub const FRAME_ID: u32 = 0x6963_7066;

// Profile enum.
pub const PRORES_PROFILE_AUTO: i32 = -1;
pub const PRORES_PROFILE_PROXY: i32 = 0;
pub const PRORES_PROFILE_LT: i32 = 1;
pub const PRORES_PROFILE_STANDARD: i32 = 2;
pub const PRORES_PROFILE_HQ: i32 = 3;
pub const PRORES_PROFILE_4444: i32 = 4;
pub const PRORES_PROFILE_4444XQ: i32 = 5;

// Quantiser matrix selector enum.
pub const QUANT_MAT_PROXY: usize = 0;
pub const QUANT_MAT_PROXY_CHROMA: usize = 1;
pub const QUANT_MAT_LT: usize = 2;
pub const QUANT_MAT_STANDARD: usize = 3;
pub const QUANT_MAT_HQ: usize = 4;
pub const QUANT_MAT_XQ_LUMA: usize = 5;
pub const QUANT_MAT_DEFAULT: usize = 6;

/// `ff_prores_progressive_scan` (`proresdata.c`).
pub const PROGRESSIVE_SCAN: [u8; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28,
    29, 22, 15, 23, 30, 31, 32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58,
    59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `ff_prores_interlaced_scan` (`proresdata.c`).
pub const INTERLACED_SCAN: [u8; 64] = [
    0, 8, 1, 9, 16, 24, 17, 25, 2, 10, 3, 11, 18, 26, 19, 27, 32, 40, 33, 34, 41, 48, 56, 49, 42,
    35, 43, 50, 57, 58, 51, 59, 4, 12, 5, 6, 13, 20, 28, 21, 14, 7, 15, 22, 29, 36, 44, 37, 30, 23,
    31, 38, 45, 52, 60, 53, 46, 39, 47, 54, 61, 62, 55, 63,
];

/// `prores_quant_matrices` (`proresenc_kostya_common.c`).
pub const QUANT_MATRICES: [[u8; 64]; 7] = [
    // proxy
    [
        4, 7, 9, 11, 13, 14, 15, 63, 7, 7, 11, 12, 14, 15, 63, 63, 9, 11, 13, 14, 15, 63, 63, 63,
        11, 11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63,
        63, 13, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    ],
    // proxy chroma
    [
        4, 7, 9, 11, 13, 14, 63, 63, 7, 7, 11, 12, 14, 63, 63, 63, 9, 11, 13, 14, 63, 63, 63, 63,
        11, 11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63,
        63, 13, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    ],
    // LT
    [
        4, 5, 6, 7, 9, 11, 13, 15, 5, 5, 7, 8, 11, 13, 15, 17, 6, 7, 9, 11, 13, 15, 15, 17, 7, 7,
        9, 11, 13, 15, 17, 19, 7, 9, 11, 13, 14, 16, 19, 23, 9, 11, 13, 14, 16, 19, 23, 29, 9, 11,
        13, 15, 17, 21, 28, 35, 11, 13, 16, 17, 21, 28, 35, 41,
    ],
    // standard
    [
        4, 4, 5, 5, 6, 7, 7, 9, 4, 4, 5, 6, 7, 7, 9, 9, 5, 5, 6, 7, 7, 9, 9, 10, 5, 5, 6, 7, 7, 9,
        9, 10, 5, 6, 7, 7, 8, 9, 10, 12, 6, 7, 7, 8, 9, 10, 12, 15, 6, 7, 7, 9, 10, 11, 14, 17, 7,
        7, 9, 10, 11, 14, 17, 21,
    ],
    // high quality
    [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 5, 4, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4, 4, 4,
        5, 6, 7, 7,
    ],
    // XQ luma
    [
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 3, 2, 2, 2, 2, 2, 2, 3, 3, 2, 2, 2, 2, 2, 3, 3, 3, 2, 2, 2, 2, 3, 3, 3, 4, 2, 2, 2, 2,
        3, 3, 4, 4,
    ],
    // codec default
    [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 4, 4, 4,
    ],
];

/// `prores_mb_limits`.
pub const MB_LIMITS: [i32; NUM_MB_LIMITS] = [1620, 2700, 6075, 9216];

/// `prores_profile` + `prores_profile_info`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProresProfileInfo {
    pub full_name: &'static str,
    pub tag: u32,
    pub min_quant: i32,
    pub max_quant: i32,
    pub br_tab: [i32; NUM_MB_LIMITS],
    pub quant: usize,
    pub quant_chroma: usize,
}

const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `prores_profile_info[6]`.
pub const PROFILE_INFO: [ProresProfileInfo; 6] = [
    ProresProfileInfo {
        full_name: "proxy",
        tag: mktag(b'a', b'p', b'c', b'o'),
        min_quant: 4,
        max_quant: 8,
        br_tab: [300, 242, 220, 194],
        quant: QUANT_MAT_PROXY,
        quant_chroma: QUANT_MAT_PROXY_CHROMA,
    },
    ProresProfileInfo {
        full_name: "LT",
        tag: mktag(b'a', b'p', b'c', b's'),
        min_quant: 1,
        max_quant: 9,
        br_tab: [720, 560, 490, 440],
        quant: QUANT_MAT_LT,
        quant_chroma: QUANT_MAT_LT,
    },
    ProresProfileInfo {
        full_name: "standard",
        tag: mktag(b'a', b'p', b'c', b'n'),
        min_quant: 1,
        max_quant: 6,
        br_tab: [1050, 808, 710, 632],
        quant: QUANT_MAT_STANDARD,
        quant_chroma: QUANT_MAT_STANDARD,
    },
    ProresProfileInfo {
        full_name: "high quality",
        tag: mktag(b'a', b'p', b'c', b'h'),
        min_quant: 1,
        max_quant: 6,
        br_tab: [1566, 1216, 1070, 950],
        quant: QUANT_MAT_HQ,
        quant_chroma: QUANT_MAT_HQ,
    },
    ProresProfileInfo {
        full_name: "4444",
        tag: mktag(b'a', b'p', b'4', b'h'),
        min_quant: 1,
        max_quant: 6,
        br_tab: [2350, 1828, 1600, 1425],
        quant: QUANT_MAT_HQ,
        quant_chroma: QUANT_MAT_HQ,
    },
    ProresProfileInfo {
        full_name: "4444XQ",
        tag: mktag(b'a', b'p', b'4', b'x'),
        min_quant: 1,
        max_quant: 6,
        br_tab: [3525, 2742, 2400, 2137],
        quant: QUANT_MAT_HQ,
        quant_chroma: QUANT_MAT_HQ,
    },
];

/// `av_log2(v)` = `31 - __builtin_clz(v | 1)` (so `av_log2(0) == 0`).
#[inline]
pub fn av_log2(v: u32) -> i32 {
    31 - (v | 1).leading_zeros() as i32
}

/// `av_popcount`.
#[inline]
pub fn av_popcount(v: i32) -> i32 {
    (v as u32).count_ones() as i32
}

/// `FFALIGN`.
#[inline]
pub const fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

/// Inputs to `ff_prores_kostya_encode_init` (the AVCodecContext/pixfmt and
/// AVOption values it reads).
#[derive(Clone, Copy, Debug)]
pub struct ProresCommonInput {
    pub width: i32,
    pub height: i32,
    pub pix_fmt: i32,
    pub mbs_per_slice: i32,
    pub profile: i32,
    pub quant_sel: i32,
    pub bits_per_mb: i32,
    pub alpha_bits: i32,
    pub global_quality: i32,
    pub interlaced: bool,
    pub vendor: [u8; 4],
}

/// The `ProresContext` fields produced/consumed by the common helpers.
#[derive(Clone, Debug)]
pub struct ProresCommonContext {
    pub quants: [[i16; 64]; MAX_STORED_Q],
    pub quants_chroma: [[i16; 64]; MAX_STORED_Q],
    pub quant_mat: [u8; 64],
    pub quant_chroma_mat: [u8; 64],
    pub scantable: [u8; 64],
    pub mb_width: i32,
    pub mb_height: i32,
    pub mbs_per_slice: i32,
    pub chroma_factor: i32,
    pub slices_width: i32,
    pub slices_per_picture: i32,
    pub pictures_per_frame: i32,
    pub num_planes: i32,
    pub bits_per_mb: i32,
    pub force_quant: i32,
    pub alpha_bits: i32,
    pub quant_sel: i32,
    pub frame_size_upper_bound: i32,
    pub slice_size_upper_bound: i32,
    pub profile: i32,
    pub profile_info: ProresProfileInfo,
    // AVCodecContext outputs written by ff_prores_kostya_encode_init.
    pub bits_per_raw_sample: i32,
    pub bits_per_coded_sample: i32,
    pub codec_tag: u32,
}

impl Default for ProresCommonContext {
    fn default() -> Self {
        Self {
            quants: [[0; 64]; MAX_STORED_Q],
            quants_chroma: [[0; 64]; MAX_STORED_Q],
            quant_mat: [0; 64],
            quant_chroma_mat: [0; 64],
            scantable: [0; 64],
            mb_width: 0,
            mb_height: 0,
            mbs_per_slice: 0,
            chroma_factor: 0,
            slices_width: 0,
            slices_per_picture: 0,
            pictures_per_frame: 1,
            num_planes: 0,
            bits_per_mb: 0,
            force_quant: 0,
            alpha_bits: 0,
            quant_sel: 0,
            frame_size_upper_bound: 0,
            slice_size_upper_bound: 0,
            profile: PRORES_PROFILE_AUTO,
            profile_info: PROFILE_INFO[0],
            bits_per_raw_sample: 0,
            bits_per_coded_sample: 0,
            codec_tag: 0,
        }
    }
}

/// `ff_prores_kostya_encode_init()`.
///
/// Safety bounds absent from C (which would index out of bounds) are kept as
/// errors: an invalid profile returns `AVERROR(EINVAL)` and an invalid
/// `quant_sel` returns `AVERROR_INVALIDDATA`.
pub fn ff_prores_kostya_encode_init(
    ctx: &mut ProresCommonContext,
    input: &ProresCommonInput,
) -> Result<(), i32> {
    let interlaced = input.interlaced;
    let pix_fmt = input.pix_fmt;

    ctx.bits_per_raw_sample = 10;
    ctx.scantable = if interlaced {
        INTERLACED_SCAN
    } else {
        PROGRESSIVE_SCAN
    };

    let mps = input.mbs_per_slice;
    ctx.mbs_per_slice = mps;
    if mps & (mps - 1) != 0 {
        return Err(AVERROR_EINVAL);
    }

    let desc = av_pix_fmt_desc_get(pix_fmt).ok_or(AVERROR_INVALIDDATA)?;
    let mut profile = input.profile;
    if profile == PRORES_PROFILE_AUTO {
        let is_alpha = (desc.flags & AV_PIX_FMT_FLAG_ALPHA) != 0;
        let no_chroma_sub = (desc.log2_chroma_w + desc.log2_chroma_h) == 0;
        profile = if is_alpha || no_chroma_sub {
            PRORES_PROFILE_4444
        } else {
            PRORES_PROFILE_HQ
        };
    }
    if !(0..PROFILE_INFO.len() as i32).contains(&profile) {
        return Err(AVERROR_EINVAL);
    }
    ctx.profile = profile;
    ctx.profile_info = PROFILE_INFO[profile as usize];

    let mut alpha_bits = input.alpha_bits;
    if (desc.flags & AV_PIX_FMT_FLAG_ALPHA) != 0 {
        if profile != PRORES_PROFILE_4444 && profile != PRORES_PROFILE_4444XQ {
            alpha_bits = 0;
        }
        if alpha_bits & 7 != 0 {
            return Err(AVERROR_EINVAL);
        }
        ctx.bits_per_coded_sample = 32;
    } else {
        alpha_bits = 0;
    }
    ctx.alpha_bits = alpha_bits;

    ctx.chroma_factor = if pix_fmt == AV_PIX_FMT_YUV422P10LE {
        CFACTOR_Y422
    } else {
        CFACTOR_Y444
    };
    ctx.num_planes = 3 + i32::from(alpha_bits != 0);

    ctx.mb_width = ffalign(input.width, 16) >> 4;
    ctx.mb_height = if interlaced {
        ffalign(input.height, 32) >> 5
    } else {
        ffalign(input.height, 16) >> 4
    };

    ctx.slices_width = ctx.mb_width / mps;
    ctx.slices_width += av_popcount(ctx.mb_width - ctx.slices_width * mps);
    ctx.slices_per_picture = ctx.mb_height * ctx.slices_width;
    ctx.pictures_per_frame = 1 + i32::from(interlaced);

    let quant_sel = input.quant_sel;
    ctx.quant_sel = quant_sel;
    if quant_sel == -1 {
        ctx.quant_mat = QUANT_MATRICES[ctx.profile_info.quant];
        ctx.quant_chroma_mat = QUANT_MATRICES[ctx.profile_info.quant_chroma];
    } else {
        if !(0..QUANT_MATRICES.len() as i32).contains(&quant_sel) {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.quant_mat = QUANT_MATRICES[quant_sel as usize];
        ctx.quant_chroma_mat = QUANT_MATRICES[quant_sel as usize];
    }

    if input.vendor.contains(&0) {
        return Err(AVERROR_INVALIDDATA);
    }

    ctx.quants = [[0; 64]; MAX_STORED_Q];
    ctx.quants_chroma = [[0; 64]; MAX_STORED_Q];
    let mut bits_per_mb = input.bits_per_mb;
    ctx.force_quant = input.global_quality / FF_QP2LAMBDA;
    if ctx.force_quant == 0 {
        if bits_per_mb == 0 {
            let mut idx = NUM_MB_LIMITS - 1;
            for (i, limit) in MB_LIMITS.iter().enumerate().take(NUM_MB_LIMITS - 1) {
                if *limit >= ctx.mb_width * ctx.mb_height * ctx.pictures_per_frame {
                    idx = i;
                    break;
                }
            }
            bits_per_mb = ctx.profile_info.br_tab[idx];
            if ctx.alpha_bits != 0 {
                bits_per_mb *= 20;
            }
        } else if bits_per_mb < 128 {
            return Err(AVERROR_INVALIDDATA);
        }

        let min_quant = ctx.profile_info.min_quant;
        for i in min_quant..MAX_STORED_Q as i32 {
            for j in 0..64 {
                ctx.quants[i as usize][j] = i16::from(ctx.quant_mat[j]) * (i as i16);
                ctx.quants_chroma[i as usize][j] =
                    i16::from(ctx.quant_chroma_mat[j]) * (i as i16);
            }
        }
    } else {
        let mut ls: i32 = 0;
        let mut ls_chroma: i32 = 0;
        if ctx.force_quant > 64 {
            return Err(AVERROR_INVALIDDATA);
        }
        for j in 0..64 {
            ctx.quants[0][j] = i16::from(ctx.quant_mat[j]) * (ctx.force_quant as i16);
            ctx.quants_chroma[0][j] = i16::from(ctx.quant_chroma_mat[j]) * (ctx.force_quant as i16);
            ls += av_log2(((1i32 << 11) / i32::from(ctx.quants[0][j])) as u32) * 2 + 1;
            ls_chroma +=
                av_log2(((1i32 << 11) / i32::from(ctx.quants_chroma[0][j])) as u32) * 2 + 1;
        }
        bits_per_mb = ls * 4 + ls_chroma * 4;
        if ctx.chroma_factor == CFACTOR_Y444 {
            bits_per_mb += ls_chroma * 4;
        }
    }
    ctx.bits_per_mb = bits_per_mb;

    let frame_size_upper_bound: i64 = i64::from(ctx.pictures_per_frame * ctx.slices_per_picture + 1)
        * i64::from(2 + 2 * ctx.num_planes + (mps * ctx.bits_per_mb) / 8)
        + 200;
    ctx.slice_size_upper_bound =
        mps * if ctx.chroma_factor == CFACTOR_Y444 { 768 } else { 512 } * 8;

    if ctx.alpha_bits != 0 {
        // The alpha plane is run-coded and might exceed the bit budget.
        let alpha_slice_size = (mps * 256 * (1 + ctx.alpha_bits + 1) + 7) >> 3;
        let fsu = frame_size_upper_bound
            + i64::from(ctx.pictures_per_frame * ctx.slices_per_picture + 1)
                * i64::from(alpha_slice_size);
        ctx.slice_size_upper_bound += alpha_slice_size;
        if fsu + i64::from(ctx.slice_size_upper_bound) + i64::from(FF_INPUT_BUFFER_MIN_SIZE)
            > i64::from(i32::MAX)
        {
            return Err(AVERROR_EINVAL);
        }
        ctx.frame_size_upper_bound = fsu as i32;
    } else {
        if frame_size_upper_bound
            + i64::from(ctx.slice_size_upper_bound)
            + i64::from(FF_INPUT_BUFFER_MIN_SIZE)
            > i64::from(i32::MAX)
        {
            return Err(AVERROR_EINVAL);
        }
        ctx.frame_size_upper_bound = frame_size_upper_bound as i32;
    }

    ctx.codec_tag = ctx.profile_info.tag;
    Ok(())
}

/// `ff_mov_csp_translate()` (`libavcodec/proresdata.h`), with
/// `allow_zero = 1`.
pub fn ff_mov_csp_translate(
    primaries: &mut i32,
    trc: &mut i32,
    matrix: &mut i32,
    allow_zero: bool,
) {
    const AVCOL_PRI_SMPTE170M: i32 = 6;
    const AVCOL_PRI_SMPTE240M: i32 = 7;
    const AVCOL_PRI_UNSPECIFIED: i32 = 2;
    const AVCOL_TRC_BT709: i32 = 1;
    const AVCOL_TRC_SMPTE170M: i32 = 6;
    const AVCOL_TRC_GAMMA22: i32 = 4;
    const AVCOL_TRC_GAMMA28: i32 = 5;
    const AVCOL_TRC_UNSPECIFIED: i32 = 2;
    const AVCOL_TRC_BT2020_10: i32 = 14;
    const AVCOL_TRC_BT2020_12: i32 = 15;
    const AVCOL_SPC_BT470BG: i32 = 5;
    const AVCOL_SPC_SMPTE170M: i32 = 6;
    const AVCOL_SPC_UNSPECIFIED: i32 = 2;

    let csp = |code: i32| -> i32 {
        if code < 256 && (code != 0 || allow_zero) {
            code
        } else {
            AVCOL_PRI_UNSPECIFIED
        }
    };
    if csp(*primaries) == AVCOL_PRI_UNSPECIFIED {
        *primaries = AVCOL_PRI_UNSPECIFIED;
    }
    if csp(*trc) == AVCOL_PRI_UNSPECIFIED {
        *trc = AVCOL_TRC_UNSPECIFIED;
    }
    if csp(*matrix) == AVCOL_PRI_UNSPECIFIED {
        *matrix = AVCOL_SPC_UNSPECIFIED;
    }

    if *primaries == AVCOL_PRI_SMPTE240M {
        *primaries = AVCOL_PRI_SMPTE170M;
    }
    if *trc == AVCOL_TRC_SMPTE170M || *trc == AVCOL_TRC_BT2020_10 || *trc == AVCOL_TRC_BT2020_12
    {
        *trc = AVCOL_TRC_BT709;
    }
    if *trc == AVCOL_TRC_GAMMA22 || *trc == AVCOL_TRC_GAMMA28 {
        *trc = AVCOL_TRC_UNSPECIFIED;
    }
    if *matrix == AVCOL_SPC_BT470BG {
        *matrix = AVCOL_SPC_SMPTE170M;
    }
}

/// Parameters of `ff_prores_kostya_write_frame_header()`.
pub struct ProresFrameHeaderParams<'a> {
    pub width: i32,
    pub height: i32,
    pub chroma_factor: i32,
    pub alpha_bits: i32,
    pub vendor: [u8; 4],
    pub interlaced_dct: bool,
    pub top_field_first: bool,
    pub color_primaries: i32,
    pub color_trc: i32,
    pub colorspace: i32,
    pub quant_sel: i32,
    pub quant_mat: &'a [u8; 64],
    pub quant_chroma_mat: &'a [u8; 64],
}

/// `ff_prores_kostya_write_frame_header()`.
///
/// `orig_buf` must already contain the 4-byte frame-size placeholder at its
/// end (the caller's `out.extend_from_slice(&[0; 4])`). The function appends
/// the frame atom ID and the frame header exactly like the C writer and
/// returns the new buffer length (`buf` in C, i.e. first byte after the
/// header).
pub fn ff_prores_kostya_write_frame_header(
    orig_buf: &mut Vec<u8>,
    p: &ProresFrameHeaderParams<'_>,
) -> usize {
    orig_buf.extend_from_slice(&FRAME_ID.to_be_bytes());
    // `*orig_buf` now points to the frame header; `tmp = buf`.
    let tmp = orig_buf.len();
    orig_buf.extend_from_slice(&[0, 0]); // frame header size will be stored here

    let v: u16 = if p.chroma_factor != CFACTOR_Y422 || p.alpha_bits != 0 {
        1
    } else {
        0
    };
    orig_buf.extend_from_slice(&v.to_be_bytes());
    orig_buf.extend_from_slice(&p.vendor);
    orig_buf.extend_from_slice(&(p.width as u16).to_be_bytes());
    orig_buf.extend_from_slice(&(p.height as u16).to_be_bytes());

    let mut frame_flags = ((p.chroma_factor & 0xff) << 6) as u8;
    if p.interlaced_dct {
        frame_flags |= if p.top_field_first { 0x04 } else { 0x08 };
    }
    orig_buf.push(frame_flags);
    orig_buf.push(0); // reserved

    let mut primaries = p.color_primaries;
    let mut trc = p.color_trc;
    let mut colorspace = p.colorspace;
    ff_mov_csp_translate(&mut primaries, &mut trc, &mut colorspace, true);
    orig_buf.push(primaries as u8);
    orig_buf.push(trc as u8);
    orig_buf.push(colorspace as u8);
    orig_buf.push((p.alpha_bits >> 3) as u8);
    orig_buf.push(0); // reserved

    if p.quant_sel != QUANT_MAT_DEFAULT as i32 {
        orig_buf.push(0x03); // matrix flags - both matrices are present
        orig_buf.extend_from_slice(p.quant_mat);
        orig_buf.extend_from_slice(p.quant_chroma_mat);
    } else {
        orig_buf.push(0x00); // matrix flags - default matrices are used
    }

    let hdr_size = (orig_buf.len() - tmp) as u16;
    orig_buf[tmp..tmp + 2].copy_from_slice(&hdr_size.to_be_bytes());
    orig_buf.len()
}

/// `ff_prores_kostya_write_picture_header()`.
///
/// Appends the picture header (with a 4-byte picture-data-size placeholder)
/// and returns the position right after it. The caller fills in the picture
/// size and the slice seek table afterwards.
pub fn ff_prores_kostya_write_picture_header(
    buf: &mut Vec<u8>,
    slices_per_picture: i32,
    mbs_per_slice: i32,
) -> usize {
    buf.push(0x40); // picture header size (in bits)
    buf.extend_from_slice(&[0, 0, 0, 0]); // picture data size will be stored here
    buf.extend_from_slice(&(slices_per_picture as u16).to_be_bytes());
    buf.push((av_log2(mbs_per_slice as u32) << 4) as u8); // slice width and height in MBs
    buf.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_tags() {
        assert_eq!(PROFILE_INFO[0].tag, u32::from_le_bytes(*b"apco"));
        assert_eq!(PROFILE_INFO[5].tag, u32::from_le_bytes(*b"ap4x"));
    }

    #[test]
    fn picture_header_layout() {
        let mut buf = Vec::new();
        let end = ff_prores_kostya_write_picture_header(&mut buf, 3, 8);
        assert_eq!(end, 8);
        assert_eq!(buf, vec![0x40, 0, 0, 0, 0, 0, 3, 0x30]);
    }
}
