//! VC3/DNxHD encoder — literal port of `libavcodec/dnxhdenc.c` (FFmpeg
//! release/9.1) plus the DNxHD-specific parts of `libavcodec/dnxhddata.c`
//! (`ff_dnxhd_find_cid`, `ff_dnxhd_get_hr_frame_size`,
//! `ff_dnxhd_print_profiles`), `libavcodec/mpegvideo_enc.c`
//! (`ff_convert_matrix`, `dct_quantize_c`, `denoise_dct`),
//! `libavcodec/videodsp_template.c` (`emulated_edge_mc`),
//! `libavcodec/mpegvideoencdsp.c` (`pix_sum`, `pix_norm1`) and
//! `libavcodec/encode.c` (`ff_encode_add_stats_side_data`).
//!
//! The encoder is intra-only: 8x8 DCT blocks (10-bit reads 16 bytes per row),
//! VC-3 VLC tables built from the CID tables, per-macroblock rate control
//! (fast variance-based or RD-optimal) and one fixed-size coding unit per
//! field.
//!
//! Output is byte-identical to
//! `ffmpeg -c:v dnxhd ... -cpuflags 0 -threads 1` for the supported pixel
//! formats (`yuv422p`, `yuv422p10le`, `yuv444p10le`, `gbrp10le`) and
//! profiles (`dnxhd`, `dnxhr_lb`, `dnxhr_sq`, `dnxhr_hq`, `dnxhr_hqx`,
//! `dnxhr_444`).
//!
//! # Traps carried over from the C source
//! * `dnxhd_10bit_dct_quantize_444` uses `unsigned` threshold arithmetic
//!   (`(unsigned)(level + threshold1) > threshold2`), so negative levels wrap;
//! * `dnxhd_mb_var_thread` computes the variance in `unsigned` arithmetic
//!   (`varc - ((unsigned)sum*sum >> 8) + 128`);
//! * `radix_sort` uses arithmetic right shifts on the signed `value`, so
//!   negative variances sort first;
//! * `dnxhd_find_qscale` returns 1 (not 0) when it settles on qscale 1, and
//!   `dnxhd_encode_fast` then skips the variance/radix refinement;
//! * the 1080-line special case in `dnxhd_get_blocks` clears (progressive) or
//!   mirror-fills (interlaced) the bottom block row;
//! * `buf[0x2c]` only tests `AV_PIX_FMT_YUV444P10` (not GBRP10);
//! * `vdsp.emulated_edge_mc` is only installed for `profile != AV_PROFILE_DNXHD`
//!   (legacy DNxHD CIDs are all multiples of 16, so edge emulation never
//!   triggers there);
//! * after `dnxhd_encode_rdo`, `ctx->qscale` is left at `qmax - 1` (the last
//!   loop value), which is what the quality-stats side data reports;
//! * `CIDEntry::bit_rates` / `packet_scale` are not in the crate's
//!   `dnxhd_tables::CidEntry`; they are reproduced locally below.
//!
//! # Documented limits
//! * slice/frame threading is not modelled: `avctx->execute2` runs sequentially
//!   and `thread[MAX_THREADS]` collapses to the single context;
//! * `noise_reduction` is not exposed (`denoise_dct` is a no-op because
//!   `dct_error_sum` is never allocated); `trellis` is 0;
//! * the x86 SIMD FDCT/IDCT/get_pixels kernels are not ported (the `-cpuflags 0`
//!   C paths are the reference);
//! * negative frame strides are rejected (`AVERROR_INVALIDDATA`);
//! * `av_assert1`/`av_assert0` conditions are `debug_assert!`s; the two
//!   out-of-bounds reads they guard (DC VLC index, `alevel > 64` escape
//!   search) are unreachable for valid input and yield 0 / skip instead.

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::avcodec::AV_PKT_DATA_QUALITY_STATS;
use rustmpeg_codec_core::blockdsp::{ff_blockdsp_init, BlockDSPContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXHD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::fdctdsp::FDCTDSPContext;
use rustmpeg_codec_core::idctdsp::{
    ff_init_scantable_permutation, IDCTDSPContext, IdctPermutationType,
};
use rustmpeg_codec_core::jfdctint::{
    ff_fdct248_islow_10, ff_fdct248_islow_8, ff_jpeg_fdct_islow_10, ff_jpeg_fdct_islow_8,
};
use rustmpeg_codec_core::mpegvideoencdsp::MpegvideoEncDSPContext;
use rustmpeg_codec_core::packet::av_packet_new_side_data;
use rustmpeg_codec_core::pixblockdsp::{ff_pixblockdsp_init, PixblockDSPContext};
use rustmpeg_codec_core::profiles::{
    AV_PROFILE_DNXHD, AV_PROFILE_DNXHR_444, AV_PROFILE_DNXHR_HQ, AV_PROFILE_DNXHR_HQX,
    AV_PROFILE_DNXHR_LB, AV_PROFILE_DNXHR_SQ,
};
use rustmpeg_codec_core::simple_idct::{ff_simple_idct_int16_10bit, ff_simple_idct_int16_8bit};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_codec_core::videodsp::{ff_videodsp_init, VideoDSPContext};
use rustmpeg_util::char::av_log2_16bit;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GBRP10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

use crate::dnxhd_tables::{get_cid_table, CidEntry};
use crate::mpeg12_tables::ZIGZAG_DIRECT;
use crate::mpegvideo_enc::{ff_block_permute, ff_init_scantable, ScanTable};

// ---------------------------------------------------------------------------
// Constants (dnxhdenc.c / dnxhddata.h / mpegvideo_enc.c / defs.h / put_bits.h)
// ---------------------------------------------------------------------------

/// `DNX10BIT_QMAT_SHIFT` — largest value that will not overflow for 10-bit.
const DNX10BIT_QMAT_SHIFT: i32 = 18;
/// `RC_VARIANCE` — use variance (1) or ssd (0) for fast rate control.
const RC_VARIANCE: i32 = 1;
/// `LAMBDA_FRAC_BITS`.
const LAMBDA_FRAC_BITS: i32 = 10;

/// `QMAT_SHIFT` (mpegvideo_enc.c).
const QMAT_SHIFT: i32 = 21;
/// `QMAT_SHIFT_MMX` (mpegvideo_enc.c).
const QMAT_SHIFT_MMX: i32 = 16;
/// `QUANT_BIAS_SHIFT` (mpegvideo_enc.c).
const QUANT_BIAS_SHIFT: i32 = 8;

/// `FF_QP2LAMBDA` (ratecontrol.h).
const FF_QP2LAMBDA: i32 = 118;
/// `MAX_THREADS` (mpegvideo.h).
const MAX_THREADS: usize = 32;
/// `AV_PICTURE_TYPE_I` (avcodec.h).
const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_FRAME_FLAG_INTERLACED` (frame.h).
const AV_FRAME_FLAG_INTERLACED: i32 = 1 << 3;
/// `AV_FRAME_FLAG_TOP_FIELD_FIRST` (frame.h).
const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = 1 << 4;
/// `AV_CODEC_FLAG_INTERLACED_DCT` (avcodec.h) — `!!(avctx->flags & ...)` is
/// the `interlaced_dct` argument of [`dnxhd_find_cid`].
const AV_CODEC_FLAG_INTERLACED_DCT: i32 = 1 << 18;

/// `FF_MB_DECISION_SIMPLE` (mpegvideo.h).
const FF_MB_DECISION_SIMPLE: i32 = 0;
/// `FF_MB_DECISION_RD` (mpegvideo.h).
const FF_MB_DECISION_RD: i32 = 2;
/// `FF_COMPLIANCE_EXPERIMENTAL` (defs.h).
const FF_COMPLIANCE_EXPERIMENTAL: i32 = -2;

/// `DNXHD_INTERLACED` (dnxhddata.h).
const DNXHD_INTERLACED: u16 = 1 << 0;
/// `DNXHD_MBAFF` (dnxhddata.h).
const DNXHD_MBAFF: u16 = 1 << 1;
/// `DNXHD_444` (dnxhddata.h).
const DNXHD_444: u16 = 1 << 2;
/// `DNXHD_VARIABLE` (dnxhddata.h).
const DNXHD_VARIABLE: u32 = 0;

/// `BUCKET_BITS` (dnxhdenc.c radix sort).
const BUCKET_BITS: i32 = 8;
/// `RADIX_PASSES` (dnxhdenc.c radix sort).
const RADIX_PASSES: i32 = 4;
/// `NBUCKETS` (dnxhdenc.c radix sort).
const NBUCKETS: i32 = 1 << BUCKET_BITS;

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `ff_dnxhdenc_init` — the x86 SIMD override is intentionally not ported
/// (scalar C paths are the reference); kept as a no-op for call parity.
fn ff_dnxhdenc_init(_ctx: &mut DnxhdEncContext) {}

/// `pixblockdsp_default()` (mpegvideo_enc.c) — the crate keeps the helper
/// private, so rebuild the context from the public C fallbacks and let
/// `ff_pixblockdsp_init` select the 8/16-bit kernels.
fn pixblockdsp_default() -> PixblockDSPContext {
    use rustmpeg_codec_core::pixblockdsp::{diff_pixels_c, get_pixels_8_c};
    // The caller runs `ff_pixblockdsp_init` with the real bit depth, which
    // overwrites all four fields.
    PixblockDSPContext {
        get_pixels: get_pixels_8_c,
        get_pixels_unaligned: get_pixels_8_c,
        diff_pixels: diff_pixels_c,
        diff_pixels_unaligned: diff_pixels_c,
    }
}

// ---------------------------------------------------------------------------
// libavutil/intmath.h + libavutil/common.h + libavcodec/mathops.h helpers
// ---------------------------------------------------------------------------

/// `av_zero_extend(a, p)` = `a & ((1 << p) - 1)` for `0 <= p <= 31`.
#[inline]
fn av_zero_extend(a: u32, p: u32) -> u32 {
    if p >= 32 {
        a
    } else {
        a & ((1u32 << p) - 1)
    }
}

/// `MASK_ABS(mask, level)` (mathops.h): `mask = level >> 31; level = abs(level)`.
#[inline]
fn mask_abs(mask: &mut i32, level: &mut i32) {
    *mask = *level >> 31;
    *level = (*level ^ *mask) - *mask;
}

/// `FF_SIGNBIT(x)` (mathops.h): arithmetic `x >> 31` (0 or -1).
#[inline]
fn ff_signbit(x: i32) -> i32 {
    x >> 31
}

// ---------------------------------------------------------------------------
// dnxhddata.c — CID selection (the crate's CidEntry lacks bit_rates and
// packet_scale, so they are reproduced here verbatim from dnxhddata.c)
// ---------------------------------------------------------------------------

/// `CIDEntry::bit_rates[5]` per CID (zero-padded), from dnxhddata.c.
const CID_BIT_RATES: &[(i32, [u32; 5])] = &[
    (1235, [175, 185, 365, 440, 0]),
    (1237, [115, 120, 145, 240, 290]),
    (1238, [175, 185, 220, 365, 440]),
    (1241, [185, 220, 0, 0, 0]),
    (1242, [120, 145, 0, 0, 0]),
    (1243, [185, 220, 0, 0, 0]),
    (1244, [120, 145, 0, 0, 0]),
    (1250, [90, 180, 220, 0, 0]),
    (1251, [90, 110, 180, 220, 0]),
    (1252, [60, 75, 120, 145, 0]),
    (1253, [36, 45, 75, 90, 0]),
    (1256, [350, 390, 440, 730, 880]),
    (1258, [42, 60, 75, 115, 0]),
    (1259, [63, 84, 100, 110, 0]),
    (1260, [80, 90, 100, 110, 0]),
    (1270, [0, 0, 0, 0, 0]),
    (1271, [0, 0, 0, 0, 0]),
    (1272, [0, 0, 0, 0, 0]),
    (1273, [0, 0, 0, 0, 0]),
    (1274, [0, 0, 0, 0, 0]),
];

/// `CIDEntry::packet_scale` for the `DNXHD_VARIABLE` CIDs (1270..=1274).
const CID_PACKET_SCALE: &[(i32, i32, i32)] = &[
    (1270, 57344, 255),
    (1271, 28672, 255),
    (1272, 28672, 255),
    (1273, 18944, 255),
    (1274, 5888, 255),
];

/// `ff_dnxhd_get_cid_table` (dnxhddata.c) — re-exported for the oracle tests.
#[must_use]
pub fn dnxhd_get_cid_table(cid: i32) -> Option<&'static CidEntry> {
    get_cid_table(cid)
}

/// `ff_dnxhd_get_frame_size` (dnxhddata.c).
#[must_use]
pub fn dnxhd_get_frame_size(cid: i32) -> i32 {
    match get_cid_table(cid) {
        Some(e) => e.frame_size as i32,
        None => -1,
    }
}

/// `ff_dnxhd_get_hr_frame_size` (dnxhddata.c).
#[must_use]
pub fn dnxhd_get_hr_frame_size(cid: i32, w: i32, h: i32) -> i32 {
    if get_cid_table(cid).is_none() {
        return -1;
    }
    let (num, den) = CID_PACKET_SCALE
        .iter()
        .find(|(c, _, _)| *c == cid)
        .map_or((0, 1), |(_, n, d)| (*n, *d));
    let mut result = (((h + 15) / 16) as i64 * ((w + 15) / 16) as i64 * num as i64) / den as i64;
    result = (result + 2048) / 4096 * 4096;
    result.max(8192) as i32
}

/// `dnxhd_find_hr_cid` (dnxhddata.c).
fn dnxhd_find_hr_cid(profile: i32) -> i32 {
    match profile {
        AV_PROFILE_DNXHR_444 => 1270,
        AV_PROFILE_DNXHR_HQX => 1271,
        AV_PROFILE_DNXHR_HQ => 1272,
        AV_PROFILE_DNXHR_SQ => 1273,
        AV_PROFILE_DNXHR_LB => 1274,
        _ => 0,
    }
}

/// `ff_dnxhd_find_cid` (dnxhddata.c).
///
/// `interlaced_dct` is `!!(avctx->flags & AV_CODEC_FLAG_INTERLACED_DCT)`.
#[must_use]
pub fn dnxhd_find_cid(
    profile: i32,
    bit_rate: i64,
    width: i32,
    height: i32,
    interlaced_dct: bool,
    bit_depth: i32,
    strict_std_compliance: i32,
) -> i32 {
    let mbs = (bit_rate / 1_000_000) as i32;

    if profile != AV_PROFILE_DNXHD {
        return dnxhd_find_hr_cid(profile);
    }
    if mbs == 0 {
        return 0;
    }
    for (cid, bit_rates) in CID_BIT_RATES {
        let Some(entry) = get_cid_table(*cid) else {
            continue;
        };
        let interlaced = i32::from(entry.flags & DNXHD_INTERLACED != 0);
        if entry.width == width as u32
            && entry.height == height as u32
            && interlaced == i32::from(interlaced_dct)
            && entry.flags & DNXHD_444 == 0
            && entry.bit_depth == bit_depth
        {
            if strict_std_compliance > FF_COMPLIANCE_EXPERIMENTAL
                && entry.flags & DNXHD_MBAFF != 0
            {
                continue;
            }
            for br in bit_rates {
                if *br == mbs as u32 {
                    return *cid;
                }
            }
        }
    }
    0
}

/// `ff_dnxhd_print_profiles` (dnxhddata.c) — returns the log text instead of
/// logging it (the crate has no `av_log` sink here).
#[must_use]
pub fn dnxhd_print_profiles() -> String {
    let mut out = String::new();
    for (cid, bit_rates) in CID_BIT_RATES {
        let Some(entry) = get_cid_table(*cid) else {
            continue;
        };
        for br in bit_rates {
            if *br == 0 {
                break;
            }
            let pix_fmt = if entry.flags & DNXHD_444 != 0 {
                "yuv444p10, gbrp10"
            } else if entry.bit_depth == 10 {
                "yuv422p10"
            } else {
                "yuv422p"
            };
            out.push_str(&format!(
                "Frame size: {}x{}{}; bitrate: {}Mbps; pixel format: {}\n",
                entry.width,
                entry.height,
                if entry.flags & DNXHD_INTERLACED != 0 { 'i' } else { 'p' },
                br,
                pix_fmt,
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// mpegvideo_enc.c — ff_convert_matrix / dct_quantize_c / denoise_dct
// ---------------------------------------------------------------------------

/// `FdctFunc` (fdctdsp.h).
type FdctFunc = fn(&mut [i16; 64]);

/// Function-pointer constants so the address comparisons in
/// [`ff_convert_matrix`] cast fn pointers (not fn items) to `usize`.
const FDCT_ISLOW_8: FdctFunc = ff_jpeg_fdct_islow_8;
const FDCT_ISLOW_10: FdctFunc = ff_jpeg_fdct_islow_10;
const FDCT_IFAST: FdctFunc = rustmpeg_codec_core::jfdctfst::ff_fdct_ifast;

/// `ff_convert_matrix` (mpegvideo_enc.c).
///
/// `fdct` is `s->fdsp.fdct`, `q_scale_type` is `s->c.q_scale_type`,
/// `idct_permutation` is `s->c.idsp.idct_permutation`.
#[allow(clippy::too_many_arguments)]
fn ff_convert_matrix(
    fdct: FdctFunc,
    q_scale_type: i32,
    idct_permutation: &[u8; 64],
    qmat: &mut [[i32; 64]],
    qmat16: &mut [[[u16; 64]; 2]],
    quant_matrix: &[u16; 64],
    bias: i32,
    qmin: i32,
    qmax: i32,
    intra: i32,
) {
    let mut shift = 0i32;

    for qscale in qmin..=qmax {
        let qscale2 = if q_scale_type != 0 {
            // ff_mpeg2_non_linear_qscale — unreachable for DNxHD
            // (q_scale_type is never set); kept for literal parity.
            let t = [
                0u8, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48,
                52, 56, 64, 72, 80, 88, 96, 104, 112,
            ];
            i32::from(t.get(qscale as usize).copied().unwrap_or(0))
        } else {
            qscale << 1
        };

        // C compares `fdsp->fdct` against the C function addresses; compare
        // the Rust fn-pointer addresses the same way (fn-pointer `==` is
        // lint-restricted, so go through `usize`).
        if (fdct as usize) == (FDCT_ISLOW_8 as usize)
            || (fdct as usize) == (FDCT_ISLOW_10 as usize)
        {
            for i in 0..64 {
                let j = idct_permutation[i] as usize;
                let den = qscale2 as i64 * quant_matrix[j] as i64;
                qmat[qscale as usize][i] = (((2u64 << QMAT_SHIFT) / den as u64) as i64) as i32;
            }
        } else if (fdct as usize) == (FDCT_IFAST as usize) {
            for i in 0..64 {
                let j = idct_permutation[i] as usize;
                let den = rustmpeg_codec_core::aandcttab::FF_AANSCALES[i] as i64
                    * qscale2 as i64
                    * quant_matrix[j] as i64;
                qmat[qscale as usize][i] =
                    (((2u64 << (QMAT_SHIFT + 14)) / den as u64) as i64) as i32;
            }
        } else {
            for i in 0..64 {
                let j = idct_permutation[i] as usize;
                let den = qscale2 as i64 * quant_matrix[j] as i64;
                qmat[qscale as usize][i] = (((2u64 << QMAT_SHIFT) / den as u64) as i64) as i32;
                qmat16[qscale as usize][0][i] = ((2u64 << QMAT_SHIFT_MMX) / den as u64) as u16;
                if qmat16[qscale as usize][0][i] == 0 || qmat16[qscale as usize][0][i] == 128u16 * 256 {
                    qmat16[qscale as usize][0][i] = 128u16 * 256 - 1;
                }
                qmat16[qscale as usize][1][i] = rounded_div(
                    bias as i64 * (1 << (16 - QUANT_BIAS_SHIFT)),
                    qmat16[qscale as usize][0][i] as i64,
                ) as u16;
            }
        }

        for i in intra..64 {
            let mut max: i64 = 8191;
            if (fdct as usize) == (FDCT_IFAST as usize) {
                max = (8191i64 * rustmpeg_codec_core::aandcttab::FF_AANSCALES[i as usize] as i64)
                    >> 14;
            }
            while ((max * qmat[qscale as usize][i as usize] as i64) >> shift) > i32::MAX as i64 {
                shift += 1;
            }
        }
    }
    let _ = shift;
}

/// `ROUNDED_DIV(a, b)` (libavutil/common.h).
#[inline]
fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + b / 2) / b
    } else {
        (a - b / 2) / b
    }
}

/// `denoise_dct` (mpegvideo_enc.c) — a no-op for DNxHD: `dct_error_sum` is
/// only allocated when `noise_reduction != 0`, which the DNxHD private class
/// does not expose (default 0).
#[inline]
fn denoise_dct(_s: &MpvEncCtx, _block: &mut [i16; 64]) {}

/// `dct_quantize_c` (mpegvideo_enc.c) — the 8-bit DNxHD path.
///
/// `s.c.mb_intra = 1` and `s.c.h263_aic = 1` are set by `dnxhd_encode_init`,
/// so the AIC branch (`q = 1 << 3`) is always taken.
fn dct_quantize_c(
    s: &mut MpvEncCtx,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
    overflow: &mut i32,
) -> i32 {
    let mut max = 0i32;
    let (fdct, mb_intra, h263_aic) = (s.fdsp.fdct, s.mb_intra, s.h263_aic);
    let mut q;
    let start_i: i32;
    let mut last_non_zero: i32;
    let scantable: &'static [u8; 64];
    let qmat: &[i32; 64];
    let bias: i32;

    fdct(block);
    denoise_dct(s, block);

    if mb_intra != 0 {
        scantable = s.intra_scantable.scantable;
        if h263_aic == 0 {
            q = if n < 4 { s.y_dc_scale } else { s.c_dc_scale };
            q <<= 3;
        } else {
            // For AIC we skip quant/dequant of INTRADC
            q = 1 << 3;
        }
        // note: block[0] is assumed to be positive
        block[0] = ((i32::from(block[0]) + (q >> 1)) / q) as i16;
        start_i = 1;
        last_non_zero = 0;
        qmat = if n < 4 {
            &s.q_intra_matrix[qscale as usize]
        } else {
            &s.q_chroma_intra_matrix[qscale as usize]
        };
        bias = s.intra_quant_bias * (1 << (QMAT_SHIFT - QUANT_BIAS_SHIFT));
    } else {
        // Unreachable for DNxHD (mb_intra = 1): the inter matrix is never
        // allocated. Kept for literal parity with dct_quantize_c.
        scantable = s.inter_scantable_scantable();
        start_i = 0;
        last_non_zero = -1;
        qmat = &s.q_intra_matrix[qscale as usize];
        bias = s.inter_quant_bias * (1 << (QMAT_SHIFT - QUANT_BIAS_SHIFT));
    }
    let threshold1: u32 = (1u32 << QMAT_SHIFT).wrapping_sub(bias as u32).wrapping_sub(1);
    let threshold2: u32 = threshold1 << 1;

    let mut i = 63i32;
    while i >= start_i {
        let j = scantable[i as usize] as usize;
        let level = i64::from(block[j]) * i64::from(qmat[j]);
        if (level as i64 + threshold1 as i64) as u64 > threshold2 as u64 {
            last_non_zero = i;
            break;
        } else {
            block[j] = 0;
        }
        i -= 1;
    }
    for i in start_i..=last_non_zero {
        let j = scantable[i as usize] as usize;
        let level = i64::from(block[j]) * i64::from(qmat[j]);
        if (level + threshold1 as i64) as u64 > threshold2 as u64 {
            if level > 0 {
                let level = (bias as i64 + level) >> QMAT_SHIFT;
                block[j] = level as i16;
            } else {
                let level = (bias as i64 - level) >> QMAT_SHIFT;
                block[j] = (-level) as i16;
            }
            max |= level as i32;
        } else {
            block[j] = 0;
        }
    }
    *overflow = i32::from(s.max_qcoeff < max); // overflow might have happened

    // we need this permutation so that we correct the IDCT, we only permute
    // the !=0 elements
    if s.idsp.perm_type != IdctPermutationType::FfIdctPermNone {
        ff_block_permute(
            block,
            &s.idsp.idct_permutation,
            scantable,
            last_non_zero,
        );
    }
    last_non_zero
}

// ---------------------------------------------------------------------------
// dnxhdenc.c — get_pixels / dct_quantize variants
// ---------------------------------------------------------------------------

/// `dnxhd_8bit_get_pixels_8x4_sym` (dnxhdenc.c).
fn dnxhd_8bit_get_pixels_8x4_sym(block: &mut [i16; 64], pixels: &[u8], line_size: isize) {
    for i in 0..4 {
        let row = (i as isize * line_size) as usize;
        for j in 0..8 {
            block[i * 8 + j] = i16::from(pixels[row + j]);
        }
    }
    // memcpy(block, block - 8, 8 * sizeof(*block)); etc. — mirror the 4 rows.
    // A temporary is needed because the C memcpys overlap.
    let mut tmp = [0i16; 32];
    tmp.copy_from_slice(&block[..32]);
    block[32..40].copy_from_slice(&tmp[24..32]);
    block[40..48].copy_from_slice(&tmp[16..24]);
    block[48..56].copy_from_slice(&tmp[8..16]);
    block[56..64].copy_from_slice(&tmp[0..8]);
}

/// `dnxhd_10bit_get_pixels_8x4_sym` (dnxhdenc.c).
fn dnxhd_10bit_get_pixels_8x4_sym(block: &mut [i16; 64], pixels: &[u8], line_size: isize) {
    for i in 0..4 {
        let row = (i as isize * line_size) as usize;
        for j in 0..8 {
            block[i * 8 + j] = i16::from_ne_bytes([pixels[row + 2 * j], pixels[row + 2 * j + 1]]);
        }
    }
    // Overlapping memcpys in C; use a temporary.
    let mut tmp = [0i16; 32];
    tmp.copy_from_slice(&block[..32]);
    block[56..64].copy_from_slice(&tmp[0..8]);
    block[48..56].copy_from_slice(&tmp[8..16]);
    block[40..48].copy_from_slice(&tmp[16..24]);
    block[32..40].copy_from_slice(&tmp[24..32]);
}

/// `dnxhd_10bit_dct_quantize_444` (dnxhdenc.c).
fn dnxhd_10bit_dct_quantize_444(
    ctx: &mut MpvEncCtx,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
    overflow: &mut i32,
) -> i32 {
    let mut max = 0i32;
    let scantable = ctx.intra_scantable.scantable;
    let qmat: &[i32; 64] = if n < 4 {
        &ctx.q_intra_matrix[qscale as usize]
    } else {
        &ctx.q_chroma_intra_matrix[qscale as usize]
    };
    let bias = ctx.intra_quant_bias * (1 << (16 - 8));
    let threshold1: u32 = (1u32 << 16).wrapping_sub(bias as u32).wrapping_sub(1);
    let threshold2: u32 = threshold1 << 1;

    let fdct = ctx.fdsp.fdct;
    fdct(block);

    block[0] = ((i32::from(block[0]) + 2) >> 2) as i16;
    let start_i = 1i32;
    let mut last_non_zero = 0i32;

    let mut i = 63i32;
    while i >= start_i {
        let j = scantable[i as usize] as usize;
        let level = i32::from(block[j]).wrapping_mul(qmat[j]);
        if (level as u32).wrapping_add(threshold1) > threshold2 {
            last_non_zero = i;
            break;
        } else {
            block[j] = 0;
        }
        i -= 1;
    }

    for i in start_i..=last_non_zero {
        let j = scantable[i as usize] as usize;
        let level = i32::from(block[j]).wrapping_mul(qmat[j]);
        if (level as u32).wrapping_add(threshold1) > threshold2 {
            let level = if level > 0 {
                let level = (bias.wrapping_add(level)) >> 16;
                block[j] = level as i16;
                level
            } else {
                let level = (bias.wrapping_sub(level)) >> 16;
                block[j] = (-level) as i16;
                level
            };
            max |= level;
        } else {
            block[j] = 0;
        }
    }
    *overflow = i32::from(ctx.max_qcoeff < max); // overflow might have happened

    // we need this permutation so that we correct the IDCT, we only permute
    // the !=0 elements
    if ctx.idsp.perm_type != IdctPermutationType::FfIdctPermNone {
        ff_block_permute(
            block,
            &ctx.idsp.idct_permutation,
            scantable,
            last_non_zero,
        );
    }
    last_non_zero
}

/// `dnxhd_10bit_dct_quantize` (dnxhdenc.c).
fn dnxhd_10bit_dct_quantize(
    ctx: &mut MpvEncCtx,
    block: &mut [i16; 64],
    _n: i32,
    qscale: i32,
    _overflow: &mut i32,
) -> i32 {
    let scantable = ctx.intra_scantable.scantable;
    let qmat: &[i32; 64] = if _n < 4 {
        &ctx.q_intra_matrix[qscale as usize]
    } else {
        &ctx.q_chroma_intra_matrix[qscale as usize]
    };
    let mut last_non_zero = 0i32;

    let fdct = ctx.fdsp.fdct;
    fdct(block);

    // Divide by 4 with rounding, to compensate scaling of DCT coefficients
    block[0] = ((i32::from(block[0]) + 2) >> 2) as i16;

    for i in 1..64 {
        let j = scantable[i] as usize;
        let sign = ff_signbit(i32::from(block[j]));
        let mut level = (i32::from(block[j]) ^ sign) - sign;
        level = level.wrapping_mul(qmat[j]) >> DNX10BIT_QMAT_SHIFT;
        block[j] = ((level ^ sign) - sign) as i16;
        if level != 0 {
            last_non_zero = i as i32;
        }
    }

    // we need this permutation so that we correct the IDCT, we only permute
    // the !=0 elements
    if ctx.idsp.perm_type != IdctPermutationType::FfIdctPermNone {
        ff_block_permute(
            block,
            &ctx.idsp.idct_permutation,
            scantable,
            last_non_zero,
        );
    }
    last_non_zero
}

// ---------------------------------------------------------------------------
// dnxhdenc.c — VLC tables
// ---------------------------------------------------------------------------

/// `RCCMPEntry` (dnxhdenc.h).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RcCmpEntry {
    pub mb: u32,
    pub value: i32,
}

/// `RCEntry` (dnxhdenc.h).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RcEntry {
    pub ssd: i32,
    pub bits: i32,
}

/// `DNXHDEncContext`'s VLC tables (`orig_vlc_codes` / `orig_vlc_bits` /
/// `run_codes` / `run_bits`), built by [`DnxhdVlc::new`] (dnxhd_init_vlc).
///
/// `codes` / `bits` hold `max_level * 4` entries; the C code aliases
/// `vlc_codes = orig_vlc_codes + max_level * 2`, so the public index is
/// `level * 2 + run + max_level * 2`.
#[derive(Clone, Default, Debug)]
pub struct DnxhdVlc {
    pub max_level: i32,
    pub codes: Vec<u32>,
    pub bits: Vec<u8>,
    pub run_codes: Vec<u16>,
    pub run_bits: Vec<u8>,
}

impl DnxhdVlc {
    /// `dnxhd_init_vlc` (dnxhdenc.c).
    #[must_use]
    pub fn new(bit_depth: i32, cid_table: &CidEntry) -> Self {
        let max_level = 1i32 << (bit_depth + 2);
        let n = (max_level * 4) as usize;
        let base = (max_level * 2) as i32;
        let mut codes = vec![0u32; n];
        let mut bits = vec![0u8; n];

        for level in -max_level..max_level {
            for run in 0..2 {
                let index = level * (1 << 1) | run;
                let mut sign = 0i32;
                let mut alevel = level;
                mask_abs(&mut sign, &mut alevel);
                let mut offset = 0i32;
                if alevel > 64 {
                    offset = (alevel - 1) >> 6;
                    alevel -= offset << 6;
                }
                let mut j = 0usize;
                for jj in 0..257 {
                    let info0 = i32::from(cid_table.ac_info[2 * jj]);
                    let info1 = i32::from(cid_table.ac_info[2 * jj + 1]);
                    if info0 >> 1 == alevel
                        && (offset == 0 || (info1 & 1) != 0 && offset != 0)
                        && (run == 0 || (info1 & 2) != 0 && run != 0)
                    {
                        j = jj;
                        let idx = (base + index) as usize;
                        if alevel != 0 {
                            codes[idx] = ((u64::from(cid_table.ac_codes[jj]) << 1)
                                | u64::from(sign as u32 & 1)) as u32;
                            bits[idx] = cid_table.ac_bits[jj] + 1;
                        } else {
                            codes[idx] = u64::from(cid_table.ac_codes[jj]) as u32;
                            bits[idx] = cid_table.ac_bits[jj];
                        }
                        break;
                    }
                }
                debug_assert!(alevel == 0 || j < 257);
                if offset != 0 {
                    let idx = (base + index) as usize;
                    codes[idx] = (codes[idx] << cid_table.index_bits) | (offset as u32);
                    bits[idx] += cid_table.index_bits as u8;
                }
            }
        }

        let mut run_codes = vec![0u16; 63];
        let mut run_bits = vec![0u8; 63];
        for i in 0..62 {
            let run = cid_table.run[i] as usize;
            debug_assert!(run < 63);
            run_codes[run] = cid_table.run_codes[i];
            run_bits[run] = cid_table.run_bits[i];
        }

        Self {
            max_level,
            codes,
            bits,
            run_codes,
            run_bits,
        }
    }

    /// `vlc_codes[level * 2 | run]` / `vlc_bits[...]` (the C pointer aliasing
    /// `orig_vlc_codes + max_level * 2`).
    #[inline]
    #[must_use]
    pub fn code(&self, level: i32, run: i32) -> (u32, u8) {
        let idx = (self.max_level * 2 + level * 2 + run) as usize;
        (self.codes[idx], self.bits[idx])
    }

    /// `vlc_codes[rlevel]` / `vlc_bits[rlevel]` for a pre-combined index.
    #[inline]
    #[must_use]
    pub fn code_at(&self, rlevel: i32) -> (u32, u8) {
        let idx = (self.max_level * 2 + rlevel) as usize;
        (self.codes[idx], self.bits[idx])
    }

    /// `vlc_bits[0]` — the EOB code length.
    #[inline]
    #[must_use]
    pub fn eob_bits(&self) -> i32 {
        i32::from(self.bits[(self.max_level * 2) as usize])
    }
}

// ---------------------------------------------------------------------------
// dnxhdenc.c — context structures
// ---------------------------------------------------------------------------

/// `DctQuantizeFn` — `MPVEncContext::dct_quantize` (mpegvideoenc.h).
type DctQuantizeFn = fn(&mut MpvEncCtx, &mut [i16; 64], i32, i32, &mut i32) -> i32;

/// `GetPixels8x4SymFn` — `DNXHDEncContext::get_pixels_8x4_sym` (dnxhdenc.h).
type GetPixels8x4SymFn = fn(&mut [i16; 64], &[u8], isize);

/// The MPEG-side half of `DNXHDEncContext` (`MPVEncContext m`): only the
/// fields `dnxhdenc.c` actually touches.
struct MpvEncCtx {
    // MpegEncContext
    linesize: isize,
    uvlinesize: isize,
    mb_width: i32,
    mb_height: i32,
    mb_num: i32,
    width: i32,
    height: i32,
    pix_fmt: i32,
    q_scale_type: i32,
    mb_intra: i32,
    h263_aic: i32,
    y_dc_scale: i32,
    c_dc_scale: i32,
    idsp: IDCTDSPContext,
    intra_scantable: ScanTable,
    inter_scantable: ScanTable,
    bdsp: BlockDSPContext,
    /// `vdsp` — `None` for `AV_PROFILE_DNXHD` (C leaves it zero-initialised).
    vdsp: Option<VideoDSPContext>,
    // MPVEncContext
    fdsp: FDCTDSPContext,
    pdsp: PixblockDSPContext,
    mpvencdsp: MpegvideoEncDSPContext,
    dct_quantize: DctQuantizeFn,
    q_intra_matrix: Vec<[i32; 64]>,
    q_chroma_intra_matrix: Vec<[i32; 64]>,
    q_intra_matrix16: Vec<[[u16; 64]; 2]>,
    q_chroma_intra_matrix16: Vec<[[u16; 64]; 2]>,
    max_qcoeff: i32,
    intra_quant_bias: i32,
    inter_quant_bias: i32,
    trellis: i32,
    mb_decision: i32,
    qmax: i32,
    last_dc: [i32; 3],
}

impl MpvEncCtx {
    #[inline]
    fn inter_scantable_scantable(&self) -> &'static [u8; 64] {
        self.inter_scantable.scantable
    }

    #[inline]
    fn dct_quantize(&mut self, block: &mut [i16; 64], n: i32, qscale: i32, overflow: &mut i32) -> i32 {
        let f = self.dct_quantize;
        f(self, block, n, qscale, overflow)
    }
}

/// `DNXHDEncContext` (dnxhdenc.h) — the DNxHD-specific half.
struct DnxhdEncContext {
    m: MpvEncCtx,
    cid: i32,
    profile: i32,
    bit_depth: i32,
    is_444: i32,
    cid_table: Option<&'static CidEntry>,
    // `msip` is `buf + 0x170`; the packet buffer is passed per call instead.
    slice_size: Vec<u32>,
    slice_offs: Vec<u32>,
    // `thread[MAX_THREADS]` collapses to the single context (no threading).
    dct_y_offset: u32,
    dct_uv_offset: u32,
    block_width_l2: u32,
    frame_size: i32,
    coding_unit_size: i32,
    data_offset: i32,
    interlaced: i32,
    cur_field: i32,
    nitris_compat: i32,
    min_padding: u32,
    intra_quant_bias: i32,
    // `blocks[12][64]` are per-row locals in the Rust port (C reuses the
    // context fields for cache locality); the edge scratch buffers stay here.
    edge_buf_y: [u8; 512],
    edge_buf_uv: [[u8; 512]; 2],
    qmatrix_c: Vec<[i32; 64]>,
    qmatrix_l: Vec<[i32; 64]>,
    qmatrix_l16: Vec<[[u16; 64]; 2]>,
    qmatrix_c16: Vec<[[u16; 64]; 2]>,
    frame_bits: u32,
    // `src[3]` — frame planes are passed per call (no self-referential borrow).
    vlc: DnxhdVlc,
    /// `slice_bits` (dnxhdenc.h) — written by no upstream code path.
    #[allow(dead_code)]
    slice_bits: u32,
    qscale: u32,
    lambda: u32,
    mb_bits: Vec<u32>,
    mb_qscale: Vec<u8>,
    mb_cmp: Vec<RcCmpEntry>,
    mb_cmp_tmp: Vec<RcCmpEntry>,
    mb_rc: Vec<RcEntry>,
    get_pixels_8x4_sym: GetPixels8x4SymFn,
    bit_rate: i64,
    strict_std_compliance: i32,
    interlaced_dct: bool,
}

impl DnxhdEncContext {
    #[inline]
    fn cid_table(&self) -> &'static CidEntry {
        self.cid_table.expect("dnxhd: cid table not initialised")
    }
}

// ---------------------------------------------------------------------------
// dnxhdenc.c — init
// ---------------------------------------------------------------------------

/// `dnxhd_init_qmat` (dnxhdenc.c). `lbias` / `cbias` are unused upstream too.
fn dnxhd_init_qmat(ctx: &mut DnxhdEncContext, lbias: i32, cbias: i32) -> Result<(), i32> {
    let _ = (lbias, cbias);
    // init first elem to 1 to avoid div by 0 in convert_matrix
    let mut weight_matrix = [0u16; 64];
    weight_matrix[0] = 1;
    let qmax = ctx.m.qmax;
    let cid_table = ctx.cid_table();
    let luma_weight_table = cid_table.luma_weight;
    let chroma_weight_table = cid_table.chroma_weight;
    let fdct = ctx.m.fdsp.fdct;
    let q_scale_type = ctx.m.q_scale_type;
    let idct_permutation = ctx.m.idsp.idct_permutation;

    let n = (qmax + 1) as usize;
    ctx.qmatrix_l = vec![[0i32; 64]; n];
    ctx.qmatrix_c = vec![[0i32; 64]; n];
    ctx.qmatrix_l16 = vec![[[0u16; 64]; 2]; n];
    ctx.qmatrix_c16 = vec![[[0u16; 64]; 2]; n];

    if ctx.bit_depth == 8 {
        for i in 1..64 {
            let j = idct_permutation[ZIGZAG_DIRECT[i] as usize] as usize;
            weight_matrix[j] = u16::from(cid_table.luma_weight[i]);
        }
        ff_convert_matrix(
            fdct,
            q_scale_type,
            &idct_permutation,
            &mut ctx.qmatrix_l,
            &mut ctx.qmatrix_l16,
            &weight_matrix,
            ctx.intra_quant_bias,
            1,
            qmax,
            1,
        );
        let mut weight_matrix = [0u16; 64];
        weight_matrix[0] = 1;
        for i in 1..64 {
            let j = idct_permutation[ZIGZAG_DIRECT[i] as usize] as usize;
            weight_matrix[j] = u16::from(chroma_weight_table[i]);
        }
        ff_convert_matrix(
            fdct,
            q_scale_type,
            &idct_permutation,
            &mut ctx.qmatrix_c,
            &mut ctx.qmatrix_c16,
            &weight_matrix,
            ctx.intra_quant_bias,
            1,
            qmax,
            1,
        );

        for qscale in 1..=qmax {
            for i in 0..64 {
                ctx.qmatrix_l[qscale as usize][i] <<= 2;
                ctx.qmatrix_c[qscale as usize][i] <<= 2;
                for k in 0..2 {
                    ctx.qmatrix_l16[qscale as usize][k][i] <<= 2;
                    ctx.qmatrix_c16[qscale as usize][k][i] <<= 2;
                }
            }
        }
    } else {
        // 10-bit
        for qscale in 1..=qmax {
            for i in 1..64 {
                let j = ZIGZAG_DIRECT[i] as usize;

                /* The quantization formula from the VC-3 standard is:
                 * quantized = sign(block[i]) * floor(abs(block[i]/s) * p /
                 *             (qscale * weight_table[i]))
                 * Where p is 32 for 8-bit samples and 8 for 10-bit ones.
                 * The s factor compensates scaling of DCT coefficients done by
                 * the DCT routines, and therefore is not present in standard.
                 * It's 8 for 8-bit samples and 4 for 10-bit ones.
                 * We want values of ctx->qtmatrix_l and ctx->qtmatrix_r to be:
                 *     ((1 << DNX10BIT_QMAT_SHIFT) * (p / s)) /
                 *     (qscale * weight_table[i])
                 * For 10-bit samples, p / s == 2 */
                ctx.qmatrix_l[qscale as usize][j] = (1 << (DNX10BIT_QMAT_SHIFT + 1))
                    / (qscale * i32::from(luma_weight_table[i]));
                ctx.qmatrix_c[qscale as usize][j] = (1 << (DNX10BIT_QMAT_SHIFT + 1))
                    / (qscale * i32::from(chroma_weight_table[i]));
            }
        }
    }

    ctx.m.q_chroma_intra_matrix = ctx.qmatrix_c.clone();
    ctx.m.q_intra_matrix = ctx.qmatrix_l.clone();
    ctx.m.q_chroma_intra_matrix16 = ctx.qmatrix_c16.clone();
    ctx.m.q_intra_matrix16 = ctx.qmatrix_l16.clone();

    Ok(())
}

/// `dnxhd_init_rc` (dnxhdenc.c).
fn dnxhd_init_rc(ctx: &mut DnxhdEncContext) -> Result<(), i32> {
    let qmax = ctx.m.qmax;
    let mb_num = ctx.m.mb_num;
    let n = (qmax + 1) as usize * mb_num as usize;
    ctx.mb_rc = vec![RcEntry::default(); n];

    if ctx.m.mb_decision != FF_MB_DECISION_RD {
        ctx.mb_cmp = vec![RcCmpEntry::default(); mb_num as usize];
        ctx.mb_cmp_tmp = vec![RcCmpEntry::default(); mb_num as usize];
    }
    let v = (ctx.coding_unit_size.wrapping_sub(ctx.data_offset))
        .wrapping_sub(4)
        .wrapping_sub(ctx.min_padding as i32);
    ctx.frame_bits = v.wrapping_mul(8) as u32;
    ctx.qscale = 1;
    ctx.lambda = 2 << LAMBDA_FRAC_BITS; // qscale 2
    Ok(())
}

/// `dnxhd_encode_init` (dnxhdenc.c).
fn dnxhd_encode_init(ctx: &mut DnxhdEncContext) -> Result<(), i32> {
    let pix_fmt = ctx.m.pix_fmt;
    let width = ctx.m.width;
    let height = ctx.m.height;
    let profile = ctx.profile;

    match pix_fmt {
        AV_PIX_FMT_YUV422P => ctx.bit_depth = 8,
        AV_PIX_FMT_YUV422P10LE | AV_PIX_FMT_YUV444P10LE | AV_PIX_FMT_GBRP10LE => {
            ctx.bit_depth = 10;
        }
        _ => return Err(AVERROR_EINVAL),
    }

    if (profile == AV_PROFILE_DNXHR_444
        && pix_fmt != AV_PIX_FMT_YUV444P10LE
        && pix_fmt != AV_PIX_FMT_GBRP10LE)
        || (profile != AV_PROFILE_DNXHR_444
            && (pix_fmt == AV_PIX_FMT_YUV444P10LE || pix_fmt == AV_PIX_FMT_GBRP10LE))
    {
        return Err(AVERROR_EINVAL);
    }

    if profile == AV_PROFILE_DNXHR_HQX && pix_fmt != AV_PIX_FMT_YUV422P10LE {
        return Err(AVERROR_EINVAL);
    }

    if (profile == AV_PROFILE_DNXHR_LB
        || profile == AV_PROFILE_DNXHR_SQ
        || profile == AV_PROFILE_DNXHR_HQ)
        && pix_fmt != AV_PIX_FMT_YUV422P
    {
        return Err(AVERROR_EINVAL);
    }

    ctx.is_444 = i32::from(profile == AV_PROFILE_DNXHR_444);
    let bit_depth = ctx.bit_depth;
    let interlaced_dct = ctx.interlaced_dct;
    let strict = ctx.strict_std_compliance;
    let bit_rate = ctx.bit_rate;
    ctx.cid = dnxhd_find_cid(
        profile,
        bit_rate,
        width,
        height,
        interlaced_dct,
        bit_depth,
        strict,
    );
    if ctx.cid == 0 {
        return Err(AVERROR_EINVAL);
    }

    if (1270..=1274).contains(&ctx.cid) {
        // avctx->codec_tag = MKTAG('A','V','d','h');
    }

    if width < 256 || height < 120 {
        return Err(AVERROR_EINVAL);
    }

    let Some(cid_table) = get_cid_table(ctx.cid) else {
        return Err(AVERROR_EINVAL);
    };
    ctx.cid_table = Some(cid_table);

    ctx.m.mb_intra = 1;
    ctx.m.h263_aic = 1;

    // avctx->bits_per_raw_sample = ctx->bit_depth;
    // ff_blockdsp_init / ff_fdctdsp_init / ff_mpv_idct_init /
    // ff_mpegvideoencdsp_init / ff_pixblockdsp_init / ff_dct_encode_init
    ff_blockdsp_init(&mut ctx.m.bdsp);
    let mut fdsp = FDCTDSPContext::default();
    if bit_depth == 10 || bit_depth == 9 {
        fdsp.fdct = ff_jpeg_fdct_islow_10;
        fdsp.fdct248 = ff_fdct248_islow_10;
    } else {
        fdsp.fdct = ff_jpeg_fdct_islow_8;
        fdsp.fdct248 = ff_fdct248_islow_8;
    }
    ctx.m.fdsp = fdsp;
    // ff_mpv_idct_init: ff_idctdsp_init with lowres = 0, idct_algo =
    // FF_IDCT_AUTO, bits_per_raw_sample = bit_depth.
    let mut idsp = IDCTDSPContext::default();
    idsp.idct = if bit_depth == 10 {
        ff_simple_idct_int16_10bit
    } else {
        ff_simple_idct_int16_8bit
    };
    idsp.perm_type = IdctPermutationType::FfIdctPermNone;
    ff_init_scantable_permutation(&mut idsp.idct_permutation, IdctPermutationType::FfIdctPermNone);
    ctx.m.idsp = idsp;
    ff_init_scantable(
        &ctx.m.idsp.idct_permutation,
        &mut ctx.m.inter_scantable,
        &ZIGZAG_DIRECT,
    );
    ff_init_scantable(
        &ctx.m.idsp.idct_permutation,
        &mut ctx.m.intra_scantable,
        &ZIGZAG_DIRECT,
    );
    ctx.m.mpvencdsp = MpegvideoEncDSPContext::default();
    ff_pixblockdsp_init(&mut ctx.m.pdsp, bit_depth);
    ctx.m.dct_quantize = dct_quantize_c;
    if ctx.m.trellis != 0 {
        // dct_quantize_trellis_c — not reachable (trellis is 0 for DNxHD).
        ctx.m.dct_quantize = dct_quantize_c;
    }

    if profile != AV_PROFILE_DNXHD {
        let mut vdsp = VideoDSPContext::default();
        ff_videodsp_init(&mut vdsp, bit_depth);
        ctx.m.vdsp = Some(vdsp);
    }

    if ctx.is_444 != 0 || profile == AV_PROFILE_DNXHR_HQX {
        ctx.m.dct_quantize = dnxhd_10bit_dct_quantize_444;
        ctx.get_pixels_8x4_sym = dnxhd_10bit_get_pixels_8x4_sym;
        ctx.block_width_l2 = 4;
    } else if bit_depth == 10 {
        ctx.m.dct_quantize = dnxhd_10bit_dct_quantize;
        ctx.get_pixels_8x4_sym = dnxhd_10bit_get_pixels_8x4_sym;
        ctx.block_width_l2 = 4;
    } else {
        ctx.get_pixels_8x4_sym = dnxhd_8bit_get_pixels_8x4_sym;
        ctx.block_width_l2 = 3;
    }

    ff_dnxhdenc_init(ctx);

    ctx.m.mb_height = (height + 15) / 16;
    ctx.m.mb_width = (width + 15) / 16;

    if ctx.interlaced_dct {
        ctx.interlaced = 1;
        ctx.m.mb_height /= 2;
    }

    if ctx.interlaced != 0 && profile != AV_PROFILE_DNXHD {
        return Err(AVERROR_EINVAL);
    }

    ctx.m.mb_num = ctx.m.mb_height * ctx.m.mb_width;

    if cid_table.frame_size == DNXHD_VARIABLE {
        ctx.frame_size = dnxhd_get_hr_frame_size(ctx.cid, width, height);
        debug_assert!(ctx.frame_size >= 0);
        ctx.coding_unit_size = ctx.frame_size;
    } else {
        ctx.frame_size = cid_table.frame_size as i32;
        ctx.coding_unit_size = cid_table.coding_unit_size as i32;
    }

    if ctx.m.mb_height > 68 {
        ctx.data_offset = 0x170 + (ctx.m.mb_height << 2);
    } else {
        ctx.data_offset = 0x280;
    }

    dnxhd_init_qmat(ctx, ctx.intra_quant_bias, 0)?;

    // Avid Nitris hardware decoder requires a minimum amount of padding
    // in the coding unit payload
    if ctx.nitris_compat != 0 {
        ctx.min_padding = 1600;
    }

    ctx.vlc = DnxhdVlc::new(ctx.bit_depth, cid_table);
    dnxhd_init_rc(ctx)?;

    let mb_height = ctx.m.mb_height as usize;
    let mb_num = ctx.m.mb_num as usize;
    ctx.slice_size = vec![0u32; mb_height];
    ctx.slice_offs = vec![0u32; mb_height];
    ctx.mb_bits = vec![0u32; mb_num];
    ctx.mb_qscale = vec![0u8; mb_num];

    if ctx.m.qmax <= 1 {
        return Err(AVERROR_EINVAL);
    }
    if ctx.m.mb_num > 0 && ctx.mb_rc.len() < (ctx.m.qmax as usize + 1) * mb_num {
        return Err(AVERROR_ENOMEM);
    }
    let _ = MAX_THREADS;
    Ok(())
}

// ---------------------------------------------------------------------------
// dnxhdenc.c — header / bitstream writers
// ---------------------------------------------------------------------------

/// `dnxhd_write_header` (dnxhdenc.c). `buf` is one coding unit.
fn dnxhd_write_header(
    ctx: &DnxhdEncContext,
    buf: &mut [u8],
    width: i32,
    height: i32,
    pix_fmt: i32,
) {
    let data_offset = ctx.data_offset as usize;
    buf[..data_offset].fill(0);

    // * write prefix *
    // AV_WB16(buf + 0x02, ctx->data_offset);
    buf[0x02] = (ctx.data_offset >> 8) as u8;
    buf[0x03] = ctx.data_offset as u8;
    buf[4] = if (1270..=1274).contains(&ctx.cid) { 0x03 } else { 0x01 };

    buf[5] = if ctx.interlaced != 0 {
        (ctx.cur_field + 2) as u8
    } else {
        0x01
    };
    buf[6] = 0x80; // crc flag off
    buf[7] = 0xa0; // reserved
    let h = height >> ctx.interlaced;
    // AV_WB16(buf + 0x18, avctx->height >> ctx->interlaced); // ALPF
    buf[0x18] = (h >> 8) as u8;
    buf[0x19] = h as u8;
    // AV_WB16(buf + 0x1a, avctx->width);  // SPL
    buf[0x1a] = (width >> 8) as u8;
    buf[0x1b] = width as u8;
    // AV_WB16(buf + 0x1d, avctx->height >> ctx->interlaced); // NAL
    buf[0x1d] = (h >> 8) as u8;
    buf[0x1e] = h as u8;

    buf[0x21] = if ctx.bit_depth == 10 { 0x58 } else { 0x38 };
    buf[0x22] = (0x88 + (ctx.interlaced << 2)) as u8;
    // AV_WB32(buf + 0x28, ctx->cid); // CID
    buf[0x28] = (ctx.cid >> 24) as u8;
    buf[0x29] = (ctx.cid >> 16) as u8;
    buf[0x2a] = (ctx.cid >> 8) as u8;
    buf[0x2b] = ctx.cid as u8;
    buf[0x2c] = ((i32::from(ctx.interlaced == 0) << 7)
        | (ctx.is_444 << 6)
        | i32::from(pix_fmt == AV_PIX_FMT_YUV444P10LE)) as u8;

    buf[0x5f] = 0x01; // UDL

    buf[0x167] = 0x02; // reserved
    // AV_WB16(buf + 0x16a, ctx->m.c.mb_height * 4 + 4); // MSIPS
    let msips = ctx.m.mb_height * 4 + 4;
    buf[0x16a] = (msips >> 8) as u8;
    buf[0x16b] = msips as u8;
    // AV_WB16(buf + 0x16c, ctx->m.c.mb_height); // Ns
    buf[0x16c] = (ctx.m.mb_height >> 8) as u8;
    buf[0x16d] = ctx.m.mb_height as u8;
    buf[0x16f] = 0x10; // reserved
}

/// `dnxhd_encode_dc` (dnxhdenc.c).
#[inline]
fn dnxhd_encode_dc(pb: &mut PutBitContext, ctx: &DnxhdEncContext, diff: i32) {
    let nbits;
    let mut diff = diff;
    if diff < 0 {
        nbits = av_log2_16bit((-2i32).wrapping_mul(diff) as u32);
        diff -= 1;
    } else {
        nbits = av_log2_16bit((2i32).wrapping_mul(diff) as u32);
    }
    let cid_table = ctx.cid_table();
    let dc_bits = cid_table.dc_bits.get(nbits as usize).copied().unwrap_or(0);
    let dc_codes = cid_table.dc_codes.get(nbits as usize).copied().unwrap_or(0);
    pb.put_bits(
        i32::from(dc_bits) + nbits,
        (u64::from(dc_codes) << nbits) + u64::from(av_zero_extend(diff as u32, nbits as u32)),
    );
}

/// `dnxhd_encode_block` (dnxhdenc.c).
fn dnxhd_encode_block(
    pb: &mut PutBitContext,
    ctx: &mut DnxhdEncContext,
    block: &mut [i16; 64],
    last_index: i32,
    n: i32,
) {
    let mut last_non_zero = 0i32;

    dnxhd_encode_dc(
        pb,
        ctx,
        i32::from(block[0]) - ctx.m.last_dc[n as usize],
    );
    ctx.m.last_dc[n as usize] = i32::from(block[0]);

    for i in 1..=last_index {
        let j = ctx.m.intra_scantable.permutated[i as usize] as usize;
        let slevel = i32::from(block[j]);
        if slevel != 0 {
            let run_level = i - last_non_zero - 1;
            let rlevel = slevel.wrapping_mul(1 << 1) | i32::from(run_level != 0);
            let (code, bits) = ctx.vlc.code_at(rlevel);
            pb.put_bits(i32::from(bits), u64::from(code));
            if run_level != 0 {
                let (run_code, run_bits) = (
                    ctx.vlc.run_codes[run_level as usize],
                    ctx.vlc.run_bits[run_level as usize],
                );
                pb.put_bits(i32::from(run_bits), u64::from(run_code));
            }
            last_non_zero = i;
        }
    }
    let (code, bits) = ctx.vlc.code_at(0);
    pb.put_bits(i32::from(bits), u64::from(code)); // EOB
}

/// `dnxhd_unquantize_c` (dnxhdenc.c).
fn dnxhd_unquantize_c(
    ctx: &DnxhdEncContext,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
    last_index: i32,
) {
    let cid_table = ctx.cid_table();
    let weight_matrix: &[u8] = if ctx.is_444 != 0 {
        if n % 6 < 2 {
            cid_table.luma_weight
        } else {
            cid_table.chroma_weight
        }
    } else if n & 2 != 0 {
        cid_table.chroma_weight
    } else {
        cid_table.luma_weight
    };

    for i in 1..=last_index {
        let j = ctx.m.intra_scantable.permutated[i as usize] as usize;
        let mut level = i32::from(block[j]);
        if level != 0 {
            let w = i32::from(weight_matrix[i as usize]);
            if level < 0 {
                level = (1 - 2 * level).wrapping_mul(qscale).wrapping_mul(w);
                if ctx.bit_depth == 10 {
                    if w != 8 {
                        level += 8;
                    }
                    level >>= 4;
                } else {
                    if w != 32 {
                        level += 32;
                    }
                    level >>= 6;
                }
                level = level.wrapping_neg();
            } else {
                level = (2 * level + 1).wrapping_mul(qscale).wrapping_mul(w);
                if ctx.bit_depth == 10 {
                    if w != 8 {
                        level += 8;
                    }
                    level >>= 4;
                } else {
                    if w != 32 {
                        level += 32;
                    }
                    level >>= 6;
                }
            }
            block[j] = level as i16;
        }
    }
}

/// `dnxhd_ssd_block` (dnxhdenc.c).
fn dnxhd_ssd_block(qblock: &[i16; 64], block: &[i16; 64]) -> i32 {
    let mut score = 0i32;
    for i in 0..64 {
        let d = i32::from(block[i]) - i32::from(qblock[i]);
        score = score.wrapping_add(d.wrapping_mul(d));
    }
    score
}

/// `dnxhd_calc_ac_bits` (dnxhdenc.c).
fn dnxhd_calc_ac_bits(ctx: &DnxhdEncContext, block: &[i16; 64], last_index: i32) -> i32 {
    let mut last_non_zero = 0i32;
    let mut bits = 0i32;
    for i in 1..=last_index {
        let j = ctx.m.intra_scantable.permutated[i as usize] as usize;
        let level = i32::from(block[j]);
        if level != 0 {
            let run_level = i - last_non_zero - 1;
            let (_, b) = ctx.vlc.code_at(level.wrapping_mul(1 << 1) | i32::from(run_level != 0));
            bits += i32::from(b) + i32::from(ctx.vlc.run_bits[run_level as usize]);
            last_non_zero = i;
        }
    }
    bits
}

/// `dnxhd_get_blocks` (dnxhdenc.c). `blocks` is the per-row scratch array
/// (C keeps it in the context).
fn dnxhd_get_blocks(
    ctx: &mut DnxhdEncContext,
    src: [&[u8]; 3],
    mb_x: i32,
    mb_y: i32,
    blocks: &mut [[i16; 64]; 12],
) {
    let bs = ctx.block_width_l2 as i32;
    let bw = 1i32 << bs;
    let mut dct_y_offset = ctx.dct_y_offset;
    let mut dct_uv_offset = ctx.dct_uv_offset;
    let mut linesize = ctx.m.linesize;
    let mut uvlinesize = ctx.m.uvlinesize;
    let width = ctx.m.width;
    let height = ctx.m.height;
    let is_444 = ctx.is_444;
    let bit_depth = ctx.bit_depth;
    let get_pixels = ctx.m.pdsp.get_pixels;
    let clear_block = ctx.m.bdsp.clear_block;
    let get_pixels_8x4_sym = ctx.get_pixels_8x4_sym;

    let y_off = (((mb_y << 4) as isize) * ctx.m.linesize + (mb_x << (bs + 1)) as isize) as usize;
    let u_off =
        (((mb_y << 4) as isize) * ctx.m.uvlinesize + (mb_x << (bs + is_444)) as isize) as usize;
    // Chroma block origin in *pixels* (the C pointer offset is in bytes and
    // is `mb_x << (bs + is_444)`; divide by the 1- or 2-byte sample).
    let uv_x = mb_x << (3 + is_444);

    let mut edge = false;
    let y_slice: &[u8];
    let u_slice: &[u8];
    let v_slice: &[u8];

    if let Some(vdsp) = ctx.m.vdsp {
        let emulated_edge_mc = vdsp.emulated_edge_mc;
        if bit_depth != 10 && ((mb_x << 4) + 16 > width || (mb_y << 4) + 16 > height) {
            edge = true;
            let y_w = width - (mb_x << 4);
            let y_h = height - (mb_y << 4);
            let uv_w = (y_w + 1) / 2;
            let uv_h = y_h;
            linesize = 16;
            uvlinesize = 8;

            emulated_edge_mc(
                &mut ctx.edge_buf_y,
                src[0],
                linesize,
                ctx.m.linesize,
                linesize as i32,
                16,
                mb_x << 4,
                mb_y << 4,
                width,
                height,
            );
            emulated_edge_mc(
                &mut ctx.edge_buf_uv[0],
                src[1],
                uvlinesize,
                ctx.m.uvlinesize,
                uvlinesize as i32,
                16,
                uv_x,
                mb_y << 4,
                uv_w,
                uv_h,
            );
            emulated_edge_mc(
                &mut ctx.edge_buf_uv[1],
                src[2],
                uvlinesize,
                ctx.m.uvlinesize,
                uvlinesize as i32,
                16,
                uv_x,
                mb_y << 4,
                uv_w,
                uv_h,
            );

            dct_y_offset = (bw as isize * linesize) as u32;
            dct_uv_offset = (bw as isize * uvlinesize) as u32;
            y_slice = &ctx.edge_buf_y;
            u_slice = &ctx.edge_buf_uv[0];
            v_slice = &ctx.edge_buf_uv[1];
        } else if bit_depth == 10 && ((mb_x << 4) + 16 > width || (mb_y << 4) + 16 > height) {
            edge = true;
            let y_w = width - (mb_x << 4);
            let y_h = height - (mb_y << 4);
            let uv_w = if is_444 != 0 { y_w } else { (y_w + 1) / 2 };
            let uv_h = y_h;
            linesize = 32;
            uvlinesize = (16 + 16 * is_444) as isize;

            emulated_edge_mc(
                &mut ctx.edge_buf_y,
                src[0],
                linesize,
                ctx.m.linesize,
                (linesize / 2) as i32,
                16,
                mb_x << 4,
                mb_y << 4,
                width,
                height,
            );
            emulated_edge_mc(
                &mut ctx.edge_buf_uv[0],
                src[1],
                uvlinesize,
                ctx.m.uvlinesize,
                (uvlinesize / 2) as i32,
                16,
                uv_x,
                mb_y << 4,
                uv_w,
                uv_h,
            );
            emulated_edge_mc(
                &mut ctx.edge_buf_uv[1],
                src[2],
                uvlinesize,
                ctx.m.uvlinesize,
                (uvlinesize / 2) as i32,
                16,
                uv_x,
                mb_y << 4,
                uv_w,
                uv_h,
            );

            dct_y_offset = (bw as isize * linesize / 2) as u32;
            dct_uv_offset = (bw as isize * uvlinesize / 2) as u32;
            y_slice = &ctx.edge_buf_y;
            u_slice = &ctx.edge_buf_uv[0];
            v_slice = &ctx.edge_buf_uv[1];
        } else {
            y_slice = &src[0][y_off..];
            u_slice = &src[1][u_off..];
            v_slice = &src[2][u_off..];
        }
    } else {
        y_slice = &src[0][y_off..];
        u_slice = &src[1][u_off..];
        v_slice = &src[2][u_off..];
    }
    let _ = edge;

    if is_444 == 0 {
        get_pixels(&mut blocks[0], y_slice, linesize);
        get_pixels(&mut blocks[1], &y_slice[bw as usize..], linesize);
        get_pixels(&mut blocks[2], u_slice, uvlinesize);
        get_pixels(&mut blocks[3], v_slice, uvlinesize);

        if mb_y + 1 == ctx.m.mb_height && height == 1080 {
            if ctx.interlaced != 0 {
                get_pixels_8x4_sym(
                    &mut blocks[4],
                    &y_slice[dct_y_offset as usize..],
                    linesize,
                );
                get_pixels_8x4_sym(
                    &mut blocks[5],
                    &y_slice[(dct_y_offset + bw as u32) as usize..],
                    linesize,
                );
                get_pixels_8x4_sym(
                    &mut blocks[6],
                    &u_slice[dct_uv_offset as usize..],
                    uvlinesize,
                );
                get_pixels_8x4_sym(
                    &mut blocks[7],
                    &v_slice[dct_uv_offset as usize..],
                    uvlinesize,
                );
            } else {
                clear_block(&mut blocks[4]);
                clear_block(&mut blocks[5]);
                clear_block(&mut blocks[6]);
                clear_block(&mut blocks[7]);
            }
        } else {
            get_pixels(
                &mut blocks[4],
                &y_slice[dct_y_offset as usize..],
                linesize,
            );
            get_pixels(
                &mut blocks[5],
                &y_slice[(dct_y_offset + bw as u32) as usize..],
                linesize,
            );
            get_pixels(
                &mut blocks[6],
                &u_slice[dct_uv_offset as usize..],
                uvlinesize,
            );
            get_pixels(
                &mut blocks[7],
                &v_slice[dct_uv_offset as usize..],
                uvlinesize,
            );
        }
    } else {
        get_pixels(&mut blocks[0], y_slice, linesize);
        get_pixels(&mut blocks[1], &y_slice[bw as usize..], linesize);
        get_pixels(
            &mut blocks[6],
            &y_slice[dct_y_offset as usize..],
            linesize,
        );
        get_pixels(
            &mut blocks[7],
            &y_slice[(dct_y_offset + bw as u32) as usize..],
            linesize,
        );

        get_pixels(&mut blocks[2], u_slice, uvlinesize);
        get_pixels(&mut blocks[3], &u_slice[bw as usize..], uvlinesize);
        get_pixels(
            &mut blocks[8],
            &u_slice[dct_uv_offset as usize..],
            uvlinesize,
        );
        get_pixels(
            &mut blocks[9],
            &u_slice[(dct_uv_offset + bw as u32) as usize..],
            uvlinesize,
        );

        get_pixels(&mut blocks[4], v_slice, uvlinesize);
        get_pixels(&mut blocks[5], &v_slice[bw as usize..], uvlinesize);
        get_pixels(
            &mut blocks[10],
            &v_slice[dct_uv_offset as usize..],
            uvlinesize,
        );
        get_pixels(
            &mut blocks[11],
            &v_slice[(dct_uv_offset + bw as u32) as usize..],
            uvlinesize,
        );
    }
}

/// `dnxhd_switch_matrix` (dnxhdenc.c).
fn dnxhd_switch_matrix(ctx: &DnxhdEncContext, i: i32) -> i32 {
    if ctx.is_444 != 0 {
        (i >> 1) % 3
    } else {
        const COMPONENT: [i32; 8] = [0, 0, 1, 2, 0, 0, 1, 2];
        COMPONENT[i as usize]
    }
}

// ---------------------------------------------------------------------------
// dnxhdenc.c — rate control
// ---------------------------------------------------------------------------

/// `dnxhd_calc_bits_thread` (dnxhdenc.c) — one job per macroblock row.
fn dnxhd_calc_bits_thread(ctx: &mut DnxhdEncContext, src: [&[u8]; 3]) {
    for mb_y in 0..ctx.m.mb_height {
        dnxhd_calc_bits_row(ctx, src, mb_y);
    }
}

/// One `dnxhd_calc_bits_thread` job (`mb_y` is the jobnr).
fn dnxhd_calc_bits_row(ctx: &mut DnxhdEncContext, src: [&[u8]; 3], mb_y: i32) {
    let qscale = ctx.qscale;
    let mut block = [0i16; 64];
    let mut blocks = [[0i16; 64]; 12];
    let init_dc = 1i32 << (ctx.bit_depth + 2);
    ctx.m.last_dc = [init_dc; 3];
    let mb_width = ctx.m.mb_width;
    let mb_num = ctx.m.mb_num;
    let is_444 = ctx.is_444;
    let mb_decision = ctx.m.mb_decision;
    let eob_bits = ctx.vlc.eob_bits();

    for mb_x in 0..mb_width {
        let mb = (mb_y * mb_width + mb_x) as usize;
        let mut ssd = 0i32;
        let mut ac_bits = 0i32;
        let mut dc_bits = 0i32;

        dnxhd_get_blocks(ctx, src, mb_x, mb_y, &mut blocks);

        for i in 0..(8 + 4 * is_444) {
            let src_block = blocks[i as usize];
            let n = dnxhd_switch_matrix(ctx, i);

            block.copy_from_slice(&src_block);
            let mut overflow = 0i32;
            let n_arg = if is_444 != 0 {
                4 * i32::from(n > 0)
            } else {
                4 & (2 * i)
            };
            let last_index = ctx.m.dct_quantize(&mut block, n_arg, qscale as i32, &mut overflow);
            ac_bits += dnxhd_calc_ac_bits(ctx, &block, last_index);

            let diff = i32::from(block[0]) - ctx.m.last_dc[n as usize];
            let nbits = if diff < 0 {
                av_log2_16bit((-2i32).wrapping_mul(diff) as u32)
            } else {
                av_log2_16bit((2i32).wrapping_mul(diff) as u32)
            };
            debug_assert!(nbits < ctx.bit_depth + 4);
            let db = ctx.cid_table().dc_bits.get(nbits as usize).copied().unwrap_or(0);
            dc_bits += i32::from(db) + nbits;

            ctx.m.last_dc[n as usize] = i32::from(block[0]);

            if mb_decision == FF_MB_DECISION_RD || RC_VARIANCE == 0 {
                dnxhd_unquantize_c(ctx, &mut block, i, qscale as i32, last_index);
                let idct = ctx.m.idsp.idct;
                idct(&mut block);
                ssd += dnxhd_ssd_block(&block, &src_block);
            }
        }
        let idx = (qscale as usize * mb_num as usize) + mb;
        ctx.mb_rc[idx].ssd = ssd;
        ctx.mb_rc[idx].bits = ac_bits + dc_bits + 12 + (1 + is_444) * 8 * eob_bits;
    }
}

/// `dnxhd_encode_thread` (dnxhdenc.c) — one job per macroblock row.
fn dnxhd_encode_thread(ctx: &mut DnxhdEncContext, src: [&[u8]; 3], buf: &mut [u8], mb_y: i32) {
    let slice_off = ctx.data_offset as usize + ctx.slice_offs[mb_y as usize] as usize;
    let slice_size = ctx.slice_size[mb_y as usize] as usize;
    let slice = &mut buf[slice_off..slice_off + slice_size];
    let mut pb = PutBitContext::with_capacity(slice_size);
    let init_dc = 1i32 << (ctx.bit_depth + 2);
    ctx.m.last_dc = [init_dc; 3];
    let mb_width = ctx.m.mb_width;
    let is_444 = ctx.is_444;
    let pix_fmt = ctx.m.pix_fmt;
    let mut blocks = [[0i16; 64]; 12];

    for mb_x in 0..mb_width {
        let mb = (mb_y * mb_width + mb_x) as usize;
        let qscale = ctx.mb_qscale[mb];

        pb.put_bits(11, u64::from(qscale));
        pb.put_bits(1, u64::from(pix_fmt == AV_PIX_FMT_YUV444P10LE));

        dnxhd_get_blocks(ctx, src, mb_x, mb_y, &mut blocks);

        for i in 0..(8 + 4 * is_444) {
            let n = dnxhd_switch_matrix(ctx, i);
            let mut overflow = 0i32;
            let n_arg = if is_444 != 0 {
                if ((i >> 1) % 3) < 1 {
                    0
                } else {
                    4
                }
            } else {
                4 & (2 * i)
            };
            let last_index = ctx
                .m
                .dct_quantize(&mut blocks[i as usize], n_arg, qscale as i32, &mut overflow);

            dnxhd_encode_block(&mut pb, ctx, &mut blocks[i as usize], last_index, n);
        }
    }
    pb.flush_put_bits();
    let n = pb.put_bits_ptr();
    debug_assert!(n <= slice.len());
    slice[..n].copy_from_slice(pb.output());
    slice[n..].fill(0);
}

/// `dnxhd_setup_threads_slices` (dnxhdenc.c).
fn dnxhd_setup_threads_slices(ctx: &mut DnxhdEncContext) {
    let mut offset = 0u32;
    for mb_y in 0..ctx.m.mb_height as usize {
        let mut slice_size = 0u32;
        ctx.slice_offs[mb_y] = offset;
        ctx.slice_size[mb_y] = 0;
        for mb_x in 0..ctx.m.mb_width as usize {
            let mb = mb_y * ctx.m.mb_width as usize + mb_x;
            slice_size += ctx.mb_bits[mb];
        }
        slice_size = (slice_size + 31u32) & !31u32;
        slice_size >>= 3;
        ctx.slice_size[mb_y] = slice_size;
        offset += slice_size;
    }
}

/// `dnxhd_mb_var_thread` (dnxhdenc.c) — one job per macroblock row.
fn dnxhd_mb_var_thread(ctx: &mut DnxhdEncContext, src: [&[u8]; 3]) {
    for mb_y in 0..ctx.m.mb_height {
        dnxhd_mb_var_row(ctx, src, mb_y);
    }
}

/// One `dnxhd_mb_var_thread` job.
fn dnxhd_mb_var_row(ctx: &mut DnxhdEncContext, src: [&[u8]; 3], mb_y: i32) {
    let partial_last_row = (mb_y == ctx.m.mb_height - 1)
        && ((ctx.m.height >> ctx.interlaced) & 0xF) != 0;
    let mb_width = ctx.m.mb_width;

    if ctx.bit_depth == 8 {
        let pix_sum = ctx.m.mpvencdsp.pix_sum;
        let pix_norm1 = ctx.m.mpvencdsp.pix_norm1;
        let linesize = ctx.m.linesize;
        let width = ctx.m.width;
        let height = ctx.m.height >> ctx.interlaced;
        let y_off = (mb_y << 4) as isize * linesize;
        for mb_x in 0..mb_width {
            let mb = (mb_y * mb_width + mb_x) as usize;
            let mut sum = 0i32;
            let mut varc = 0i32;

            if !partial_last_row && mb_x * 16 <= width - 16 && width % 16 == 0 {
                let pix = &src[0][(y_off + mb_x as isize * 16) as usize..];
                sum = pix_sum(pix, linesize);
                varc = pix_norm1(pix, linesize);
            } else {
                let bw = (width - 16 * mb_x).min(16);
                let bh = (height - 16 * mb_y).min(16);
                for y in 0..bh {
                    for x in 0..bw {
                        let val = src[0]
                            [(y_off + mb_x as isize * 16 + x as isize + y as isize * linesize)
                                as usize];
                        sum += i32::from(val);
                        varc += i32::from(val) * i32::from(val);
                    }
                }
            }
            let u = (varc as u32)
                .wrapping_sub(((sum as u32).wrapping_mul(sum as u32)) >> 8)
                .wrapping_add(128);
            let varc = (u >> 8) as i32;

            ctx.mb_cmp[mb].value = varc;
            ctx.mb_cmp[mb].mb = mb as u32;
        }
    } else {
        // 10-bit
        let linesize = (ctx.m.linesize >> 1) as i32;
        let width = ctx.m.width;
        let height = ctx.m.height >> ctx.interlaced;
        for mb_x in 0..mb_width {
            let mb = (mb_y * mb_width + mb_x) as usize;
            let mut sum = 0i32;
            let mut sqsum = 0i32;
            let bw = (width - 16 * mb_x).min(16);
            let bh = (height - 16 * mb_y).min(16);
            let base = (mb_y << 4) * linesize + (mb_x << 4);
            // Macroblocks are 16x16 pixels, unlike DCT blocks which are 8x8.
            for i in 0..bh {
                for j in 0..bw {
                    let p = (base + i * linesize + j) as usize;
                    // Turn 16-bit pixels into 10-bit ones.
                    let sample = (u16::from_ne_bytes([src[0][2 * p], src[0][2 * p + 1]]) as u32
                        >> 6) as i32;
                    sum += sample;
                    sqsum += sample * sample;
                    // 2^10 * 2^10 * 16 * 16 = 2^28, which is less than INT_MAX
                }
            }
            let mean = sum >> 8; // 16*16 == 2^8
            let sqmean = sqsum >> 8;
            ctx.mb_cmp[mb].value = sqmean - mean * mean;
            ctx.mb_cmp[mb].mb = mb as u32;
        }
    }
}

/// `dnxhd_encode_rdo` (dnxhdenc.c).
fn dnxhd_encode_rdo(ctx: &mut DnxhdEncContext, src: [&[u8]; 3]) -> Result<(), i32> {
    let qmax = ctx.m.qmax;
    let mut up_step;
    let mut down_step;
    let mut last_lower = i32::MAX;
    let mut last_higher = 0i32;

    for q in 1..qmax {
        ctx.qscale = q as u32;
        dnxhd_calc_bits_thread(ctx, src);
    }
    up_step = 2 << LAMBDA_FRAC_BITS;
    down_step = 2 << LAMBDA_FRAC_BITS;
    let mut lambda = ctx.lambda as i32;

    loop {
        let mut bits = 0i32;
        let mut end = 0i32;
        if lambda == last_higher {
            lambda += 1;
            end = 1; // need to set final qscales/bits
        }
        for _y in 0..ctx.m.mb_height {
            for _x in 0..ctx.m.mb_width {
                let mut min = u32::MAX;
                let mut qscale = 1i32;
                let mb = (_y * ctx.m.mb_width + _x) as usize;
                let mut rc = 0usize;
                for q in 1..qmax {
                    let i = (q as usize * ctx.m.mb_num as usize) + mb;
                    let score = (ctx.mb_rc[i].bits.wrapping_mul(lambda) as u32)
                        .wrapping_add((ctx.mb_rc[i].ssd as u32) << LAMBDA_FRAC_BITS);
                    if score < min {
                        min = score;
                        qscale = q;
                        rc = i;
                    }
                }
                bits += ctx.mb_rc[rc].bits;
                ctx.mb_qscale[mb] = qscale as u8;
                ctx.mb_bits[mb] = ctx.mb_rc[rc].bits as u32;
            }
            bits = (bits + 31) & !31; // padding
            if (bits as u32) > ctx.frame_bits {
                break;
            }
        }
        if end != 0 {
            if (bits as u32) > ctx.frame_bits {
                return Err(AVERROR_EINVAL);
            }
            break;
        }
        if (bits as u32) < ctx.frame_bits {
            last_lower = lambda.min(last_lower);
            if last_higher != 0 {
                lambda = (lambda + last_higher) >> 1;
            } else {
                lambda -= down_step;
            }
            down_step = ((down_step as i64 * 5).min(i32::MAX as i64)) as i32;
            up_step = 1 << LAMBDA_FRAC_BITS;
            lambda = lambda.max(1);
            if lambda == last_lower {
                break;
            }
        } else {
            last_higher = lambda.max(last_higher);
            if last_lower != i32::MAX {
                lambda = (lambda + last_lower) >> 1;
            } else if (lambda as i64 + up_step as i64) > i32::MAX as i64 {
                return Err(AVERROR_EINVAL);
            } else {
                lambda += up_step;
            }
            up_step = ((up_step as i64 * 5).min(i32::MAX as i64)) as i32;
            down_step = 1 << LAMBDA_FRAC_BITS;
        }
    }
    ctx.lambda = lambda as u32;
    Ok(())
}

/// `dnxhd_find_qscale` (dnxhdenc.c). Returns 1 when it settles on qscale 1
/// (the caller skips the refinement), 0 on success, `< 0` on error.
fn dnxhd_find_qscale(ctx: &mut DnxhdEncContext, src: [&[u8]; 3]) -> i32 {
    let mut up_step = 1i32;
    let mut down_step = 1i32;
    let mut last_higher = 0i32;
    let mut last_lower = i32::MAX;
    let mut qscale = ctx.qscale as i32;
    let qmax = ctx.m.qmax;
    let mb_num = ctx.m.mb_num;
    let mb_width = ctx.m.mb_width;
    let mb_height = ctx.m.mb_height;
    let frame_bits = ctx.frame_bits;

    loop {
        let mut bits = 0i32;
        ctx.qscale = qscale as u32;
        // XXX avoid recalculating bits
        dnxhd_calc_bits_thread(ctx, src);
        for _y in 0..mb_height {
            for _x in 0..mb_width {
                bits += ctx.mb_rc[(qscale as usize * mb_num as usize)
                    + (_y * mb_width + _x) as usize]
                .bits;
            }
            bits = (bits + 31) & !31; // padding
            if (bits as u32) > frame_bits {
                break;
            }
        }
        if (bits as u32) < frame_bits {
            if qscale == 1 {
                return 1;
            }
            if last_higher == qscale - 1 {
                qscale = last_higher;
                break;
            }
            last_lower = qscale.min(last_lower);
            if last_higher != 0 {
                qscale = (qscale + last_higher) >> 1;
            } else {
                qscale -= down_step;
                down_step += 1;
            }
            if qscale < 1 {
                qscale = 1;
            }
            up_step = 1;
        } else {
            if last_lower == qscale + 1 {
                break;
            }
            last_higher = qscale.max(last_higher);
            if last_lower != i32::MAX {
                qscale = (qscale + last_lower) >> 1;
            } else {
                qscale += up_step;
                up_step += 1;
            }
            down_step = 1;
            if qscale >= qmax {
                return AVERROR_EINVAL;
            }
        }
    }
    ctx.qscale = qscale as u32;
    0
}

/// `get_bucket` (dnxhdenc.c radix sort).
#[inline]
fn get_bucket(mut value: i32, shift: i32) -> i32 {
    value >>= shift;
    value &= NBUCKETS - 1;
    NBUCKETS - 1 - value
}

/// `radix_count` (dnxhdenc.c radix sort).
fn radix_count(
    data: &[RcCmpEntry],
    size: i32,
    buckets: &mut [[i32; NBUCKETS as usize]; RADIX_PASSES as usize],
) {
    for b in buckets.iter_mut() {
        b.fill(0);
    }
    for i in 0..size as usize {
        let mut v = data[i].value;
        for j in 0..RADIX_PASSES as usize {
            buckets[j][get_bucket(v, 0) as usize] += 1;
            v >>= BUCKET_BITS;
        }
        // C: av_assert1(!v) — disabled by default (ASSERT_LEVEL == 0). For
        // negative values the arithmetic shift leaves v == -1.
        debug_assert!(v == 0 || v == -1);
    }
    for j in 0..RADIX_PASSES as usize {
        let mut offset = size;
        for i in (0..NBUCKETS as usize).rev() {
            offset -= buckets[j][i];
            buckets[j][i] = offset;
        }
        debug_assert_eq!(buckets[j][0], 0);
    }
}

/// `radix_sort_pass` (dnxhdenc.c radix sort).
fn radix_sort_pass(
    dst: &mut [RcCmpEntry],
    data: &[RcCmpEntry],
    size: i32,
    buckets: &mut [i32; NBUCKETS as usize],
    pass: i32,
) {
    let shift = pass * BUCKET_BITS;
    for i in 0..size as usize {
        let v = get_bucket(data[i].value, shift);
        let pos = buckets[v as usize];
        buckets[v as usize] += 1;
        dst[pos as usize] = data[i];
    }
}

/// `radix_sort` (dnxhdenc.c radix sort).
fn radix_sort(data: &mut [RcCmpEntry], tmp: &mut [RcCmpEntry], size: i32) {
    let mut buckets = [[0i32; NBUCKETS as usize]; RADIX_PASSES as usize];
    radix_count(data, size, &mut buckets);
    radix_sort_pass(tmp, data, size, &mut buckets[0], 0);
    radix_sort_pass(data, tmp, size, &mut buckets[1], 1);
    if buckets[2][NBUCKETS as usize - 1] != 0 || buckets[3][NBUCKETS as usize - 1] != 0 {
        radix_sort_pass(tmp, data, size, &mut buckets[2], 2);
        radix_sort_pass(data, tmp, size, &mut buckets[3], 3);
    }
}

/// `dnxhd_encode_fast` (dnxhdenc.c).
fn dnxhd_encode_fast(ctx: &mut DnxhdEncContext, src: [&[u8]; 3]) -> Result<(), i32> {
    let mut max_bits = 0i32;
    let ret = dnxhd_find_qscale(ctx, src);
    if ret < 0 {
        return Err(ret);
    }
    let mb_num = ctx.m.mb_num;
    let mb_width = ctx.m.mb_width;
    let mb_height = ctx.m.mb_height;
    let qscale = ctx.qscale;
    let frame_bits = ctx.frame_bits;

    for y in 0..mb_height {
        for x in 0..mb_width {
            let mb = (y * mb_width + x) as usize;
            let rc = (qscale as usize * mb_num as usize) + mb;
            ctx.mb_qscale[mb] = qscale as u8;
            ctx.mb_bits[mb] = ctx.mb_rc[rc].bits as u32;
            max_bits += ctx.mb_rc[rc].bits;
        }
        max_bits += 31; // worst padding
    }
    if ret == 0 {
        if RC_VARIANCE != 0 {
            dnxhd_mb_var_thread(ctx, src);
        }
        radix_sort(&mut ctx.mb_cmp, &mut ctx.mb_cmp_tmp, mb_num);
        loop {
            let mut x = 0usize;
            while x < mb_num as usize && (max_bits as u32) > frame_bits {
                let mb = ctx.mb_cmp[x].mb as usize;
                let rc = (qscale as usize * mb_num as usize) + mb;
                max_bits -= ctx.mb_rc[rc].bits - ctx.mb_rc[rc + mb_num as usize].bits;
                if ctx.mb_qscale[mb] < 255 {
                    ctx.mb_qscale[mb] += 1;
                }
                ctx.mb_bits[mb] = ctx.mb_rc[rc + mb_num as usize].bits as u32;
                x += 1;
            }
            if (max_bits as u32) > frame_bits {
                continue;
            }
            break;
        }
    }
    Ok(())
}

/// `dnxhd_load_picture` (dnxhdenc.c).
fn dnxhd_load_picture(ctx: &mut DnxhdEncContext, frame: &AVFrame) {
    // Single-threaded: thread[0] only.
    ctx.m.linesize = (frame.linesize[0] << ctx.interlaced) as isize;
    ctx.m.uvlinesize = (frame.linesize[1] << ctx.interlaced) as isize;
    ctx.dct_y_offset = (ctx.m.linesize * 8) as u32;
    ctx.dct_uv_offset = (ctx.m.uvlinesize * 8) as u32;

    ctx.cur_field = i32::from(
        (frame.flags & AV_FRAME_FLAG_INTERLACED) != 0
            && (frame.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) == 0,
    );
}

/// `dnxhd_encode_picture` (dnxhdenc.c).
fn dnxhd_encode_picture(enc: &mut DnxhdEncoder, frame: &AVFrame) -> Result<AVPacket, i32> {
    let ctx = enc.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;
    let frame_size = ctx.frame_size;
    let coding_unit_size = ctx.coding_unit_size;
    let interlaced = ctx.interlaced;
    if frame_size <= 0 || coding_unit_size <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut pkt = AVPacket::with_capacity(frame_size as usize);

    dnxhd_load_picture(ctx, frame);

    let mut first_field = true;
    let mut buf_off = 0usize;

    'encode_coding_unit: loop {
        let field_shift = if interlaced != 0 && ctx.cur_field != 0 {
            1
        } else {
            0
        };
        let y_shift = if field_shift != 0 {
            frame.linesize[0] as usize
        } else {
            0
        };
        let u_shift = if field_shift != 0 {
            frame.linesize[1] as usize
        } else {
            0
        };
        let src: [&[u8]; 3] = [
            &frame.plane(0)[y_shift..],
            &frame.plane(1)[u_shift..],
            &frame.plane(2)[u_shift..],
        ];

        {
            let buf = pkt.make_writable();
            let buf = &mut buf[buf_off..buf_off + coding_unit_size as usize];
            let (w, h, pf) = (ctx.m.width, ctx.m.height, ctx.m.pix_fmt);
            dnxhd_write_header(ctx, buf, w, h, pf);

            let rc = if ctx.m.mb_decision == FF_MB_DECISION_RD {
                dnxhd_encode_rdo(ctx, src)
            } else {
                dnxhd_encode_fast(ctx, src)
            };
            if let Err(e) = rc {
                return Err(e);
            }

            dnxhd_setup_threads_slices(ctx);

            let mut offset = 0u32;
            for i in 0..ctx.m.mb_height as usize {
                let msip = 0x170 + i * 4;
                buf[msip] = (offset >> 24) as u8;
                buf[msip + 1] = (offset >> 16) as u8;
                buf[msip + 2] = (offset >> 8) as u8;
                buf[msip + 3] = offset as u8;
                offset += ctx.slice_size[i];
                debug_assert_eq!(ctx.slice_size[i] & 3, 0);
            }

            for i in 0..ctx.m.mb_height as usize {
                dnxhd_encode_thread(ctx, src, buf, i as i32);
            }

            let offset_usize = offset as usize;
            let du = ctx.data_offset as usize;
            let cu = ctx.coding_unit_size as usize;
            debug_assert!(du + offset_usize + 4 <= cu);
            // memset(buf + data_offset + offset, 0, coding_unit_size - 4 - offset - data_offset)
            let start = du + offset_usize;
            let len = cu - 4 - offset_usize - du;
            buf[start..start + len].fill(0);
            // AV_WB32(buf + coding_unit_size - 4, 0x600DC0DE); // EOF
            let eof = cu - 4;
            buf[eof] = 0x60;
            buf[eof + 1] = 0x0d;
            buf[eof + 2] = 0xc0;
            buf[eof + 3] = 0xde;
        }
        if interlaced != 0 && first_field {
            first_field = false;
            ctx.cur_field ^= 1;
            buf_off += coding_unit_size as usize;
            continue 'encode_coding_unit;
        }
        break;
    }

    // ff_encode_add_stats_side_data(pkt, ctx->qscale * FF_QP2LAMBDA, NULL, 0, AV_PICTURE_TYPE_I)
    // (ctx->qscale is left at qmax - 1 by dnxhd_encode_rdo, a C quirk).
    let quality = (ctx.qscale as i32).wrapping_mul(FF_QP2LAMBDA) as u32;
    let mut sd = [0u8; 8];
    sd[..4].copy_from_slice(&quality.to_le_bytes());
    sd[4] = AV_PICTURE_TYPE_I as u8;
    sd[5] = 0; // error_count
    if let Some(s) = av_packet_new_side_data(&mut pkt, AV_PKT_DATA_QUALITY_STATS as i32, 8) {
        s.copy_from_slice(&sd);
    }

    pkt.pts = frame.pts;
    pkt.dts = frame.pts;
    pkt.duration = frame.duration;
    pkt.time_base = frame.time_base;
    pkt.flags |= rustmpeg_util::pkt_flag::KEY;
    Ok(pkt)
}

// ---------------------------------------------------------------------------
// Public encoder
// ---------------------------------------------------------------------------

/// VC3/DNxHD encoder (`ff_dnxhd_encoder`).
///
/// ```text
/// ffmpeg -c:v dnxhd -profile:v dnxhr_hq -b:v 185M -cpuflags 0 -threads 1
/// ```
/// is the reference configuration; the crate's `Encoder` trait is the
/// send-frame/receive-packet surface.
pub struct DnxhdEncoder {
    profile: i32,
    profile_set: bool,
    nitris_compat: bool,
    intra_quant_bias: i32,
    qmax: i32,
    mb_decision: i32,
    bit_rate: i64,
    bit_rate_set: bool,
    strict_std_compliance: i32,
    /// `avctx->flags` (`AV_CODEC_FLAG_*`).
    flags: i32,
    ctx: Option<DnxhdEncContext>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl std::fmt::Debug for DnxhdEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DnxhdEncoder")
            .field("profile", &self.profile)
            .field("nitris_compat", &self.nitris_compat)
            .field("intra_quant_bias", &self.intra_quant_bias)
            .field("qmax", &self.qmax)
            .field("mb_decision", &self.mb_decision)
            .field("bit_rate", &self.bit_rate)
            .field("strict_std_compliance", &self.strict_std_compliance)
            .field("flags", &self.flags)
            .field("cid", &self.cid())
            .field("qscale", &self.qscale())
            .field("frame_size", &self.frame_size())
            .field("opened", &self.opened)
            .field("queued", &self.queue.len())
            .finish()
    }
}

impl Default for DnxhdEncoder {
    fn default() -> Self {
        Self {
            profile: AV_PROFILE_DNXHD,
            profile_set: false,
            nitris_compat: false,
            intra_quant_bias: 0,
            qmax: 1024, // dnxhd_defaults[] = { "qmax", "1024" }
            mb_decision: FF_MB_DECISION_SIMPLE,
            bit_rate: 200_000, // AV_CODEC_DEFAULT_BITRATE
            bit_rate_set: false,
            strict_std_compliance: 0, // FF_COMPLIANCE_NORMAL
            flags: 0,
            ctx: None,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl DnxhdEncoder {
    /// `avcodec_alloc_context3(ff_dnxhd_encoder)`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// DNxHD/DNxHR profile (`-profile:v`).
    #[must_use]
    pub fn with_profile(mut self, profile: i32) -> Self {
        self.profile = profile;
        self.profile_set = true;
        self
    }

    /// `-nitris_compat 1`.
    #[must_use]
    pub fn with_nitris_compat(mut self, nitris_compat: bool) -> Self {
        self.nitris_compat = nitris_compat;
        self
    }

    /// `-ibias` (intra quant bias).
    #[must_use]
    pub fn with_intra_quant_bias(mut self, intra_quant_bias: i32) -> Self {
        self.intra_quant_bias = intra_quant_bias;
        self
    }

    /// `-qmax` (default 1024 for this codec).
    #[must_use]
    pub fn with_qmax(mut self, qmax: i32) -> Self {
        self.qmax = qmax;
        self
    }

    /// `-mb_decision` (`FF_MB_DECISION_SIMPLE` or `FF_MB_DECISION_RD`).
    #[must_use]
    pub fn with_mb_decision(mut self, mb_decision: i32) -> Self {
        self.mb_decision = mb_decision;
        self
    }

    /// `-b:v` bit rate in bits/s (selects the CID for `-profile:v dnxhd`).
    #[must_use]
    pub fn with_bit_rate(mut self, bit_rate: i64) -> Self {
        self.bit_rate = bit_rate;
        self.bit_rate_set = true;
        self
    }

    /// `-strict` (`FF_COMPLIANCE_*`).
    #[must_use]
    pub fn with_strict_std_compliance(mut self, strict: i32) -> Self {
        self.strict_std_compliance = strict;
        self
    }

    /// `-flags +ildct+ilme` (interlaced DCT, `AV_CODEC_FLAG_INTERLACED_DCT`).
    #[must_use]
    pub fn with_interlaced_dct(mut self, interlaced_dct: bool) -> Self {
        if interlaced_dct {
            self.flags |= AV_CODEC_FLAG_INTERLACED_DCT;
        } else {
            self.flags &= !AV_CODEC_FLAG_INTERLACED_DCT;
        }
        self
    }

    /// The selected CID (0 before [`Encoder::open`]).
    #[must_use]
    pub fn cid(&self) -> i32 {
        self.ctx.as_ref().map_or(0, |c| c.cid)
    }

    /// The final `ctx->qscale` after rate control (0 before open).
    #[must_use]
    pub fn qscale(&self) -> u32 {
        self.ctx.as_ref().map_or(0, |c| c.qscale)
    }

    /// The frame size in bytes of one packet (0 before open).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.ctx.as_ref().map_or(0, |c| c.frame_size)
    }

    /// Encode one frame (`dnxhd_encode_picture`).
    pub fn encode_frame(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        dnxhd_encode_picture(self, frame)
    }
}

impl Encoder for DnxhdEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !self.profile_set && (AV_PROFILE_DNXHD..=AV_PROFILE_DNXHR_444).contains(&par.profile) {
            self.profile = par.profile;
        }
        if !self.bit_rate_set && par.bit_rate > 0 {
            self.bit_rate = par.bit_rate;
        }
        let mut ctx = DnxhdEncContext {
            m: MpvEncCtx {
                linesize: 0,
                uvlinesize: 0,
                mb_width: 0,
                mb_height: 0,
                mb_num: 0,
                width: par.width,
                height: par.height,
                pix_fmt: par.format,
                q_scale_type: 0,
                mb_intra: 0,
                h263_aic: 0,
                y_dc_scale: 1,
                c_dc_scale: 1,
                idsp: IDCTDSPContext::default(),
                intra_scantable: ScanTable::default(),
                inter_scantable: ScanTable::default(),
                bdsp: BlockDSPContext::default(),
                vdsp: None,
                fdsp: FDCTDSPContext::default(),
                pdsp: pixblockdsp_default(),
                mpvencdsp: MpegvideoEncDSPContext::default(),
                dct_quantize: dct_quantize_c,
                q_intra_matrix: Vec::new(),
                q_chroma_intra_matrix: Vec::new(),
                q_intra_matrix16: Vec::new(),
                q_chroma_intra_matrix16: Vec::new(),
                max_qcoeff: 2047, // 11 bits + sign
                intra_quant_bias: self.intra_quant_bias,
                inter_quant_bias: 0,
                trellis: 0,
                mb_decision: self.mb_decision,
                qmax: self.qmax,
                last_dc: [0; 3],
            },
            cid: 0,
            profile: self.profile,
            bit_depth: 0,
            is_444: 0,
            cid_table: None,
            slice_size: Vec::new(),
            slice_offs: Vec::new(),
            dct_y_offset: 0,
            dct_uv_offset: 0,
            block_width_l2: 0,
            frame_size: 0,
            coding_unit_size: 0,
            data_offset: 0,
            interlaced: 0,
            cur_field: 0,
            nitris_compat: i32::from(self.nitris_compat),
            min_padding: 0,
            intra_quant_bias: self.intra_quant_bias,
            edge_buf_y: [0; 512],
            edge_buf_uv: [[0; 512]; 2],
            qmatrix_c: Vec::new(),
            qmatrix_l: Vec::new(),
            qmatrix_l16: Vec::new(),
            qmatrix_c16: Vec::new(),
            frame_bits: 0,
            vlc: DnxhdVlc::default(),
            slice_bits: 0,
            qscale: 0,
            lambda: 0,
            mb_bits: Vec::new(),
            mb_qscale: Vec::new(),
            mb_cmp: Vec::new(),
            mb_cmp_tmp: Vec::new(),
            mb_rc: Vec::new(),
            get_pixels_8x4_sym: dnxhd_8bit_get_pixels_8x4_sym,
            bit_rate: self.bit_rate,
            strict_std_compliance: self.strict_std_compliance,
            interlaced_dct: (self.flags & AV_CODEC_FLAG_INTERLACED_DCT) != 0,
        };
        dnxhd_encode_init(&mut ctx)?;
        self.ctx = Some(ctx);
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
                let (fmt, w, h) = {
                    let ctx = self.ctx.as_ref().ok_or(AVERROR_INVALIDDATA)?;
                    (ctx.m.pix_fmt, ctx.m.width, ctx.m.height)
                };
                if f.format != fmt || f.width != w || f.height != h {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = self.encode_frame(f)?;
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
                    Err(rustmpeg_util::AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DNXHD
    }

    fn name(&self) -> &'static str {
        "dnxhd"
    }
}

// ---------------------------------------------------------------------------
// Unit tests (known-answer vectors; the end-to-end oracle lives in
// tests/oracle_video_dnxhdenc.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cid_entry(cid: i32) -> &'static CidEntry {
        get_cid_table(cid).unwrap()
    }

    #[test]
    fn find_cid_known_values() {
        // 1920x1080 10-bit at 185 Mbps -> CID 1235 (DNxHD HQ).
        assert_eq!(
            dnxhd_find_cid(
                AV_PROFILE_DNXHD,
                185_000_000,
                1920,
                1080,
                false,
                10,
                0
            ),
            1235
        );
        // 1920x1080 8-bit at 145 Mbps -> CID 1237 (DNxHD SQ).
        assert_eq!(
            dnxhd_find_cid(
                AV_PROFILE_DNXHD,
                145_000_000,
                1920,
                1080,
                false,
                8,
                0
            ),
            1237
        );
        // 1280x720 8-bit at 90 Mbps -> CID 1251.
        assert_eq!(
            dnxhd_find_cid(
                AV_PROFILE_DNXHD,
                90_000_000,
                1280,
                720,
                false,
                8,
                0
            ),
            1251
        );
        // Interlaced 1080i 10-bit at 185 Mbps -> CID 1241.
        assert_eq!(
            dnxhd_find_cid(
                AV_PROFILE_DNXHD,
                185_000_000,
                1920,
                1080,
                true,
                10,
                0
            ),
            1241
        );
        // MBAFF CID 1260 is skipped at strict > EXPERIMENTAL.
        assert_eq!(
            dnxhd_find_cid(
                AV_PROFILE_DNXHD,
                100_000_000,
                1440,
                1080,
                true,
                8,
                0
            ),
            0
        );
        assert_eq!(
            dnxhd_find_cid(
                AV_PROFILE_DNXHD,
                100_000_000,
                1440,
                1080,
                true,
                8,
                FF_COMPLIANCE_EXPERIMENTAL
            ),
            1260
        );
        // DNxHR profiles map to the variable CIDs.
        assert_eq!(
            dnxhd_find_cid(AV_PROFILE_DNXHR_444, 0, 1, 1, false, 10, 0),
            1270
        );
        assert_eq!(
            dnxhd_find_cid(AV_PROFILE_DNXHR_HQX, 0, 1, 1, false, 10, 0),
            1271
        );
        assert_eq!(
            dnxhd_find_cid(AV_PROFILE_DNXHR_HQ, 0, 1, 1, false, 8, 0),
            1272
        );
        assert_eq!(
            dnxhd_find_cid(AV_PROFILE_DNXHR_SQ, 0, 1, 1, false, 8, 0),
            1273
        );
        assert_eq!(
            dnxhd_find_cid(AV_PROFILE_DNXHR_LB, 0, 1, 1, false, 8, 0),
            1274
        );
        // No bitrate -> no CID.
        assert_eq!(
            dnxhd_find_cid(AV_PROFILE_DNXHD, 0, 1920, 1080, false, 10, 0),
            0
        );
    }

    #[test]
    fn hr_frame_size_known_values() {
        // 1920x1080 DNxHR HQX: 120*68*57344/255 = 1835005 -> 1835008.
        assert_eq!(dnxhd_get_hr_frame_size(1270, 1920, 1080), 1_835_008);
        // 1920x1080 DNxHR HQ: 120*68*28672/255 = 917502 -> 917504.
        assert_eq!(dnxhd_get_hr_frame_size(1271, 1920, 1080), 917_504);
        // 1920x1080 DNxHR SQ: 120*68*18944/255 = 606201 -> 606208.
        assert_eq!(dnxhd_get_hr_frame_size(1273, 1920, 1080), 606_208);
        // 1920x1080 DNxHR LB: 120*68*5888/255 = 188397 -> 188416.
        assert_eq!(dnxhd_get_hr_frame_size(1274, 1920, 1080), 188_416);
        // Minimum clamp.
        assert_eq!(dnxhd_get_hr_frame_size(1274, 256, 120), 8192);
        assert_eq!(dnxhd_get_hr_frame_size(9999, 1920, 1080), -1);
    }

    #[test]
    fn print_profiles_matches_upstream() {
        let s = dnxhd_print_profiles();
        assert!(s.starts_with(
            "Frame size: 1920x1080p; bitrate: 175Mbps; pixel format: yuv422p10\n"
        ));
        assert!(s.contains(
            "Frame size: 1920x1080i; bitrate: 185Mbps; pixel format: yuv422p10\n"
        ));
        assert!(s.contains(
            "Frame size: 1920x1080p; bitrate: 350Mbps; pixel format: yuv444p10, gbrp10\n"
        ));
    }

    #[test]
    fn vlc_eob_and_first_codes() {
        // CID 1237 (8-bit). ac_info[0..2] = {3, 0} (level 1), ac_info[6..8]
        // = {0, 0} (EOB), ac_info[2..4] = {3, 2} (level 1, run 1).
        let vlc = DnxhdVlc::new(8, cid_entry(1237));
        // max_level = 1 << (bit_depth + 2) = 1 << 10.
        assert_eq!(vlc.max_level, 1024);
        // EOB: ac_codes[3] = 5, ac_bits[3] = 3.
        assert_eq!(vlc.eob_bits(), 3);
        assert_eq!(vlc.code_at(0), (5, 3));
        // level 1, run 0 -> sign 0 -> ac_codes[0] = 0, ac_bits[0] = 2,
        // +1 sign bit -> (0 << 1 | 0, 3) = (0, 3).
        assert_eq!(vlc.code(1, 0), (0, 3));
        // level -1, run 0 -> sign 1 -> (0 << 1 | 1, 3) = (1, 3).
        assert_eq!(vlc.code(-1, 0), (1, 3));
        // level 1, run 1 -> ac_codes[1] = 1, ac_bits[1] = 2, sign 0
        // -> (1 << 1 | 0, 3) = (2, 3).
        assert_eq!(vlc.code(1, 1), (2, 3));
        // level -1, run 1 -> sign 1 -> (1 << 1 | 1, 3) = (3, 3).
        assert_eq!(vlc.code(-1, 1), (3, 3));
        // run[i] scatters the table: run[0] = 1 -> run_codes[1] = 0,
        // run_bits[1] = 1; run[1] = 2 -> run_codes[2] = 4, run_bits[2] = 3.
        assert_eq!(vlc.run_codes[1], 0);
        assert_eq!(vlc.run_bits[1], 1);
        assert_eq!(vlc.run_codes[2], 4);
        assert_eq!(vlc.run_bits[2], 3);
    }

    #[test]
    fn vlc_10bit_escape() {
        // CID 1235 (10-bit): level 65 needs the escape path. alevel > 64
        // reduces to offset = (65 - 1) >> 6 = 1, alevel = 1, and the table
        // entry is the level-1 one with the escape bit (ac_info & 1).
        let vlc = DnxhdVlc::new(10, cid_entry(1235));
        // max_level = 1 << (bit_depth + 2) = 1 << 12.
        assert_eq!(vlc.max_level, 4096);
        let e = cid_entry(1235);
        let mut found = None;
        for j in 0..257 {
            if i32::from(e.ac_info[2 * j]) >> 1 == 1 && (e.ac_info[2 * j + 1] & 1) != 0 {
                found = Some(j);
                break;
            }
        }
        let j = found.expect("level-65 escape entry in ac_info");
        let (code, bits) = vlc.code(65, 0);
        assert_eq!(i32::from(bits), i32::from(e.ac_bits[j]) + 1 + e.index_bits);
        // base = ac_codes[j] << 1 (sign 0), then << index_bits | offset(1).
        assert_eq!(
            u64::from(code),
            ((u64::from(e.ac_codes[j]) << 1) << e.index_bits) | 1
        );
    }

    #[test]
    fn radix_sort_matches_stable_sort() {
        let mut data = vec![
            RcCmpEntry { mb: 0, value: 5 },
            RcCmpEntry { mb: 1, value: -3 },
            RcCmpEntry { mb: 2, value: 0 },
            RcCmpEntry { mb: 3, value: 5 },
            RcCmpEntry { mb: 4, value: -1 },
            RcCmpEntry { mb: 5, value: 1000 },
            RcCmpEntry { mb: 6, value: -1000 },
            RcCmpEntry { mb: 7, value: 256 },
            RcCmpEntry { mb: 8, value: 65536 },
            RcCmpEntry { mb: 9, value: i32::MIN },
        ];
        let mut tmp = vec![RcCmpEntry::default(); data.len()];
        let n = data.len() as i32;
        radix_sort(&mut data, &mut tmp, n);
        // The C radix sort orders by `NBUCKETS - 1 - byte`, i.e. descending
        // by the unsigned 32-bit value (sign-extended for negatives). That is
        // what dnxhd_encode_fast wants: highest-variance MBs first.
        let mut expected = vec![
            RcCmpEntry { mb: 0, value: 5 },
            RcCmpEntry { mb: 1, value: -3 },
            RcCmpEntry { mb: 2, value: 0 },
            RcCmpEntry { mb: 3, value: 5 },
            RcCmpEntry { mb: 4, value: -1 },
            RcCmpEntry { mb: 5, value: 1000 },
            RcCmpEntry { mb: 6, value: -1000 },
            RcCmpEntry { mb: 7, value: 256 },
            RcCmpEntry { mb: 8, value: 65536 },
            RcCmpEntry { mb: 9, value: i32::MIN },
        ];
        expected.sort_by_key(|e| u32::MAX - e.value as u32);
        assert_eq!(data, expected);
    }

    #[test]
    fn get_pixels_8x4_sym_mirrors() {
        let pixels: Vec<u8> = (0..32).collect();
        let mut block = [0i16; 64];
        dnxhd_8bit_get_pixels_8x4_sym(&mut block, &pixels, 8);
        // rows 0..3 = pixels[0..8], pixels[8..16], pixels[16..24], pixels[24..32]
        for r in 0..4 {
            for c in 0..8 {
                assert_eq!(block[r * 8 + c], i16::from(pixels[r * 8 + c]));
            }
        }
        // rows 4..7 mirror rows 3,2,1,0
        for r in 0..4 {
            for c in 0..8 {
                assert_eq!(block[(4 + r) * 8 + c], block[(3 - r) * 8 + c]);
            }
        }
    }

    #[test]
    fn zero_extend_and_mask_abs() {
        assert_eq!(av_zero_extend(0xFFFF_FFFF, 4), 0xF);
        assert_eq!(av_zero_extend(0x1234_5678, 0), 0);
        assert_eq!(av_zero_extend(0x1234_5678, 31), 0x1234_5678);
        let mut sign = 0;
        let mut level = -123;
        mask_abs(&mut sign, &mut level);
        assert_eq!(sign, -1);
        assert_eq!(level, 123);
        let mut sign = 0;
        let mut level = 0;
        mask_abs(&mut sign, &mut level);
        assert_eq!(sign, 0);
        assert_eq!(level, 0);
    }

    #[test]
    fn encoder_header_and_eof() {
        // 256x120 yuv422p, DNxHR LB -> CID 1274, frame size 8192.
        let mut par = AVCodecParameters::new(
            rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
            AV_CODEC_ID_DNXHD,
        );
        par.width = 256;
        par.height = 120;
        par.format = AV_PIX_FMT_YUV422P;
        par.profile = AV_PROFILE_DNXHR_LB;
        let mut enc = DnxhdEncoder::new().with_bit_rate(1_000_000);
        enc.open(&par).unwrap();
        assert_eq!(enc.cid(), 1274);
        assert_eq!(enc.frame_size(), 8192);

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV422P;
        frame.width = 256;
        frame.height = 120;
        frame.linesize[0] = 256;
        frame.linesize[1] = 128;
        frame.linesize[2] = 128;
        frame.buf[0] = Some(rustmpeg_util::AVBuffer::new(256 * 120));
        frame.buf[1] = Some(rustmpeg_util::AVBuffer::new(128 * 120));
        frame.buf[2] = Some(rustmpeg_util::AVBuffer::new(128 * 120));
        frame.pts = 0;
        frame.time_base = rustmpeg_util::AVRational::new(1, 25);

        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data().len(), 8192);
        assert!(pkt.is_key());
        // DNxHD 444/HR prefix: 00 00 02 80 03 ...
        assert_eq!(&pkt.data()[..6], &[0x00, 0x00, 0x02, 0x80, 0x03, 0x01]);
        // data_offset = 0x280 (mb_height = 8 <= 68)
        assert_eq!(u16::from_be_bytes([pkt.data()[2], pkt.data()[3]]), 0x280);
        // CID 1274
        assert_eq!(
            u32::from_be_bytes([
                pkt.data()[0x28],
                pkt.data()[0x29],
                pkt.data()[0x2a],
                pkt.data()[0x2b]
            ]),
            1274
        );
        // EOF marker at coding_unit_size - 4
        assert_eq!(
            &pkt.data()[8192 - 4..],
            &[0x60, 0x0d, 0xc0, 0xde]
        );
        // quality stats side data: quality = qscale * FF_QP2LAMBDA
        let sd = pkt.side_data.iter().find(|(t, _)| *t == AV_PKT_DATA_QUALITY_STATS as i32).unwrap();
        assert_eq!(sd.1.len(), 8);
        assert_eq!(u32::from_le_bytes([sd.1[0], sd.1[1], sd.1[2], sd.1[3]]), enc.qscale() as u32 * FF_QP2LAMBDA as u32);
        assert_eq!(sd.1[4], AV_PICTURE_TYPE_I as u8);
        assert_eq!(sd.1[5], 0);

        // Flush.
        enc.send_frame(None).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), rustmpeg_util::AVERROR_EOF);
    }

    #[test]
    fn encoder_rejects_bad_profile_pixfmt() {
        let mut par = AVCodecParameters::new(
            rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
            AV_CODEC_ID_DNXHD,
        );
        par.width = 1920;
        par.height = 1080;
        par.format = AV_PIX_FMT_YUV422P;
        par.profile = AV_PROFILE_DNXHR_444;
        let mut enc = DnxhdEncoder::new();
        assert_eq!(enc.open(&par).unwrap_err(), AVERROR_EINVAL);
    }

    #[test]
    fn encoder_rejects_small_dimensions() {
        let mut par = AVCodecParameters::new(
            rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
            AV_CODEC_ID_DNXHD,
        );
        par.width = 128;
        par.height = 120;
        par.format = AV_PIX_FMT_YUV422P;
        par.profile = AV_PROFILE_DNXHR_LB;
        let mut enc = DnxhdEncoder::new();
        assert_eq!(enc.open(&par).unwrap_err(), AVERROR_EINVAL);
    }
}
