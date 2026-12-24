//! DCA (DTS Coherent Acoustics) encoder - literal port of
//! `libavcodec/dcaenc.c`, the encoder half of `libavcodec/dcaadpcm.c`,
//! `libavcodec/dcamath.h`, `libavcodec/dcaenc.h` and the encoder-side VLC
//! tables of `libavcodec/dcahuff.c` (FFmpeg release/9.1).
//!
//! The encoder produces core DTS frames of `32 * SUBBAND_SAMPLES = 512`
//! input samples, `frame_size = FFALIGN(bit_rate * 512 / sample_rate, 32)/8`
//! bytes, S32 packed input, 1/2/4/5/6 channels (LFE for 3/6 channels, i.e.
//! the 5.1 layout), sampling rates 8000/16000/32000/11025/22050/44100/
//! 12000/24000/48000 Hz, bit rates 32000..3840000 (default 1411200).
//!
//! The int32 forward MDCT (`AV_TX_INT32_MDCT`, len 256, forward, scale 1.0)
//! is a literal port of `libavutil/tx_template.c`'s int32 split-radix FFT and
//! `ff_tx_mdct_fwd`, matching the generic C codelet FFmpeg selects with
//! `-cpuflags 0`.
//!
//! Deliberate limits: only the `dca_adpcm` AVOption is modelled
//! ([`DcaEncoder::set_adpcm_mode`], default off); there are no other encoder
//! options upstream. Input frames with fewer than 512 samples are zero-padded
//! like the generic `encode.c` layer and must be the last frame.

#![allow(clippy::too_many_arguments)]

#[path = "dca_tables.rs"]
mod tables;
use tables::{
    ADPCM_VB, BITALLOC_OFFSETS, BITALLOC_SIZES, BIT_RATES, FIR_32BANDS_NONPERFECT,
    FIR_32BANDS_PERFECT, LFE_FIR_64, LOSSLESS_QUANT, LOSSY_QUANT, QUANT_INDEX_GROUP_SIZE,
    QUANT_INDEX_SEL_NBITS, QUANT_LEVELS, SCALE_FACTOR_QUANT7, VLC_SRC_TABLES,
};
use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_S32};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

const MAX_CHANNELS: usize = 6;
const DCA_MAX_FRAME_SIZE: i32 = 16384;
const DCA_LFE_SAMPLES: usize = 8;
const DCAENC_SUBBANDS: usize = 32;
const SUBFRAMES: usize = 1;
const SUBSUBFRAMES: usize = 2;
const SUBBAND_SAMPLES: usize = SUBFRAMES * SUBSUBFRAMES * 8;
const AUBANDS: usize = 25;
const DCA_ADPCM_COEFFS: usize = 4;
const DCA_ADPCM_VQCODEBOOK_SZ: usize = 4096;
const DCA_CODE_BOOKS: usize = 10;
const DCA_BITALLOC_12_COUNT: usize = 5;

/// `M_LOG2_10` (`libavutil/mathematics.h`).
const M_LOG2_10: f64 = 3.321_928_094_887_362_3;

/// `softfloat` from `dcaenc.h`.
#[derive(Clone, Copy, Default, Debug)]
struct SoftFloat {
    m: i32,
    e: i32,
}

const SAMPLE_RATES: [i32; 9] = [8000, 16000, 32000, 11025, 22050, 44100, 12000, 24000, 48000];
const BITSTREAM_SFREQ: [u8; 9] = [1, 2, 3, 6, 7, 8, 11, 12, 13];
const FC: [u16; 25] = [50, 150, 250, 350, 450, 570, 700, 840, 1000, 1170, 1370, 1600, 1850, 2150, 2500, 2900, 3400, 4000, 4800, 5800, 7000, 8500, 10500, 13500, 17000];
const ERB: [u16; 25] = [80, 100, 100, 100, 110, 120, 140, 150, 160, 190, 210, 240, 280, 320, 380, 450, 550, 700, 900, 1100, 1300, 1800, 2500, 3500, 4500];
const STEPSIZE_INV: [SoftFloat; 27] = [SoftFloat { m: 0, e: 0 }, SoftFloat { m: 1342177360, e: 21 }, SoftFloat { m: 2147483647, e: 21 }, SoftFloat { m: 1342177360, e: 20 }, SoftFloat { m: 1819901661, e: 20 }, SoftFloat { m: 2147483647, e: 20 }, SoftFloat { m: 1278263843, e: 19 }, SoftFloat { m: 1579032492, e: 19 }, SoftFloat { m: 1412817763, e: 18 }, SoftFloat { m: 1220162327, e: 17 }, SoftFloat { m: 1118482133, e: 16 }, SoftFloat { m: 1917391412, e: 16 }, SoftFloat { m: 1766017772, e: 15 }, SoftFloat { m: 1525212826, e: 14 }, SoftFloat { m: 1290553940, e: 13 }, SoftFloat { m: 2097179000, e: 13 }, SoftFloat { m: 1677683200, e: 12 }, SoftFloat { m: 1497972244, e: 11 }, SoftFloat { m: 1310893147, e: 10 }, SoftFloat { m: 1165354136, e: 9 }, SoftFloat { m: 1748031204, e: 9 }, SoftFloat { m: 1542092044, e: 8 }, SoftFloat { m: 1636178017, e: 7 }, SoftFloat { m: 1636178017, e: 6 }, SoftFloat { m: 1636178017, e: 5 }, SoftFloat { m: 1636178017, e: 4 }, SoftFloat { m: 1636178017, e: 3 }];
const SCALEFACTOR_INV: [SoftFloat; 128] = [SoftFloat { m: 2147483647, e: 1 }, SoftFloat { m: 2147483647, e: 1 }, SoftFloat { m: 2147483647, e: 2 }, SoftFloat { m: 2147483647, e: 2 }, SoftFloat { m: 2147483647, e: 2 }, SoftFloat { m: 2147483647, e: 2 }, SoftFloat { m: 1431655765, e: 2 }, SoftFloat { m: 1431655765, e: 2 }, SoftFloat { m: 1431655765, e: 2 }, SoftFloat { m: 2147483647, e: 3 }, SoftFloat { m: 2147483647, e: 3 }, SoftFloat { m: 1717986918, e: 3 }, SoftFloat { m: 1431655765, e: 3 }, SoftFloat { m: 1227133513, e: 3 }, SoftFloat { m: 1227133513, e: 3 }, SoftFloat { m: 2147483647, e: 4 }, SoftFloat { m: 1717986918, e: 4 }, SoftFloat { m: 1561806289, e: 4 }, SoftFloat { m: 1431655765, e: 4 }, SoftFloat { m: 1227133513, e: 4 }, SoftFloat { m: 2147483647, e: 5 }, SoftFloat { m: 1908874353, e: 5 }, SoftFloat { m: 1717986918, e: 5 }, SoftFloat { m: 1493901668, e: 5 }, SoftFloat { m: 1321528398, e: 5 }, SoftFloat { m: 1145324612, e: 5 }, SoftFloat { m: 2021161080, e: 6 }, SoftFloat { m: 1808407282, e: 6 }, SoftFloat { m: 1561806289, e: 6 }, SoftFloat { m: 1374389534, e: 6 }, SoftFloat { m: 1227133513, e: 6 }, SoftFloat { m: 2147483647, e: 7 }, SoftFloat { m: 1908874353, e: 7 }, SoftFloat { m: 1676084798, e: 7 }, SoftFloat { m: 1477838209, e: 7 }, SoftFloat { m: 1296593900, e: 7 }, SoftFloat { m: 1145324612, e: 7 }, SoftFloat { m: 2021161080, e: 8 }, SoftFloat { m: 1773405851, e: 8 }, SoftFloat { m: 1561806289, e: 8 }, SoftFloat { m: 1374389534, e: 8 }, SoftFloat { m: 1216273924, e: 8 }, SoftFloat { m: 2139127680, e: 9 }, SoftFloat { m: 1882725390, e: 9 }, SoftFloat { m: 1660893697, e: 9 }, SoftFloat { m: 1462116526, e: 9 }, SoftFloat { m: 1287484341, e: 9 }, SoftFloat { m: 1135859119, e: 9 }, SoftFloat { m: 1999112050, e: 10 }, SoftFloat { m: 1762037865, e: 10 }, SoftFloat { m: 1552982525, e: 10 }, SoftFloat { m: 1367551775, e: 10 }, SoftFloat { m: 1205604855, e: 10 }, SoftFloat { m: 2124660150, e: 11 }, SoftFloat { m: 1871509153, e: 11 }, SoftFloat { m: 1648443220, e: 11 }, SoftFloat { m: 1452459217, e: 11 }, SoftFloat { m: 1279990253, e: 11 }, SoftFloat { m: 1127704233, e: 11 }, SoftFloat { m: 1987368509, e: 12 }, SoftFloat { m: 1750814693, e: 12 }, SoftFloat { m: 1542632939, e: 12 }, SoftFloat { m: 1359099663, e: 12 }, SoftFloat { m: 1197398995, e: 12 }, SoftFloat { m: 2109880792, e: 13 }, SoftFloat { m: 1858853132, e: 13 }, SoftFloat { m: 1638006149, e: 13 }, SoftFloat { m: 1443165385, e: 13 }, SoftFloat { m: 1271479187, e: 13 }, SoftFloat { m: 1120235993, e: 13 }, SoftFloat { m: 1973767086, e: 14 }, SoftFloat { m: 1739045674, e: 14 }, SoftFloat { m: 1532153461, e: 14 }, SoftFloat { m: 1349922194, e: 14 }, SoftFloat { m: 1189384493, e: 14 }, SoftFloat { m: 2095804865, e: 15 }, SoftFloat { m: 1846464029, e: 15 }, SoftFloat { m: 1626872524, e: 15 }, SoftFloat { m: 1433347133, e: 15 }, SoftFloat { m: 1262853884, e: 15 }, SoftFloat { m: 1112619678, e: 15 }, SoftFloat { m: 1960569045, e: 16 }, SoftFloat { m: 1727349015, e: 16 }, SoftFloat { m: 1521881227, e: 16 }, SoftFloat { m: 1340842289, e: 16 }, SoftFloat { m: 1181357555, e: 16 }, SoftFloat { m: 2081669156, e: 17 }, SoftFloat { m: 1834047752, e: 17 }, SoftFloat { m: 1615889229, e: 17 }, SoftFloat { m: 1423675973, e: 17 }, SoftFloat { m: 1254322457, e: 17 }, SoftFloat { m: 1105123583, e: 17 }, SoftFloat { m: 1947330755, e: 18 }, SoftFloat { m: 1715693602, e: 18 }, SoftFloat { m: 1511607799, e: 18 }, SoftFloat { m: 1331801790, e: 18 }, SoftFloat { m: 1173384427, e: 18 }, SoftFloat { m: 2067616532, e: 19 }, SoftFloat { m: 1821667648, e: 19 }, SoftFloat { m: 1604980024, e: 19 }, SoftFloat { m: 1414066955, e: 19 }, SoftFloat { m: 1245861410, e: 19 }, SoftFloat { m: 1097665748, e: 19 }, SoftFloat { m: 1934193616, e: 20 }, SoftFloat { m: 1704119624, e: 20 }, SoftFloat { m: 1501412075, e: 20 }, SoftFloat { m: 1322817107, e: 20 }, SoftFloat { m: 1165466323, e: 20 }, SoftFloat { m: 2053666205, e: 21 }, SoftFloat { m: 1809379407, e: 21 }, SoftFloat { m: 1594151671, e: 21 }, SoftFloat { m: 1404526328, e: 21 }, SoftFloat { m: 1237455941, e: 21 }, SoftFloat { m: 1090259329, e: 21 }, SoftFloat { m: 1921143210, e: 22 }, SoftFloat { m: 1692621231, e: 22 }, SoftFloat { m: 1491281857, e: 22 }, SoftFloat { m: 1313892269, e: 22 }, SoftFloat { m: 1157603482, e: 22 }, SoftFloat { m: 2039810470, e: 23 }, SoftFloat { m: 1797172644, e: 23 }, SoftFloat { m: 1583396912, e: 23 }, SoftFloat { m: 1395050052, e: 23 }, SoftFloat { m: 1229107276, e: 23 }, SoftFloat { m: 1082903494, e: 23 }, SoftFloat { m: 1082903494, e: 23 }, SoftFloat { m: 1082903494, e: 23 }, SoftFloat { m: 1082903494, e: 23 }];
const BIT_CONSUMPTION: [i32; 27] = [-8, 28, 40, 48, 52, 60, 68, 76, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368];
const LFE_INDEX: [i8; 16] = [1, 2, 2, 2, 2, 3, 2, 3, 2, 3, 2, 3, 1, 3, 2, 3];
static CHANNEL_REORDER_LFE: [[i8; 9]; 16] = [
    [0, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, -1, -1, -1, -1, -1, -1, -1],
    [2, 0, 1, -1, -1, -1, -1, -1, -1],
    [0, 1, 3, -1, -1, -1, -1, -1, -1],
    [2, 0, 1, 4, -1, -1, -1, -1, -1],
    [0, 1, 3, 4, -1, -1, -1, -1, -1],
    [2, 0, 1, 4, 5, -1, -1, -1, -1],
    [3, 4, 0, 1, 5, 6, -1, -1, -1],
    [2, 0, 1, 4, 5, 6, -1, -1, -1],
    [0, 6, 4, 5, 2, 3, -1, -1, -1],
    [4, 2, 5, 0, 1, 6, 7, -1, -1],
    [5, 6, 0, 1, 7, 3, 8, 4, -1],
    [4, 2, 5, 0, 1, 6, 8, 7, -1],
];
static CHANNEL_REORDER_NOLFE: [[i8; 9]; 16] = [
    [0, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, -1, -1, -1, -1, -1, -1, -1],
    [2, 0, 1, -1, -1, -1, -1, -1, -1],
    [0, 1, 2, -1, -1, -1, -1, -1, -1],
    [2, 0, 1, 3, -1, -1, -1, -1, -1],
    [0, 1, 2, 3, -1, -1, -1, -1, -1],
    [2, 0, 1, 3, 4, -1, -1, -1, -1],
    [2, 3, 0, 1, 4, 5, -1, -1, -1],
    [2, 0, 1, 3, 4, 5, -1, -1, -1],
    [0, 5, 3, 4, 1, 2, -1, -1, -1],
    [3, 2, 4, 0, 1, 5, 6, -1, -1],
    [4, 5, 0, 1, 6, 2, 7, 3, -1],
    [3, 2, 4, 0, 1, 5, 7, 6, -1],
];


/// `norm__(a, bits)` from `dcamath.h`.
#[inline]
fn norm__(a: i64, bits: i32) -> i32 {
    if bits > 0 {
        ((a + (1i64 << (bits - 1))) >> bits) as i32
    } else {
        a as i32
    }
}

/// `mul__(a, b, 32)` from `dcamath.h`.
#[inline]
fn mul32(a: i32, b: i32) -> i32 {
    norm__(i64::from(a) * i64::from(b), 32)
}

/// `quantize_value()` from `dcaenc.h`.
///
/// C uses plain shifts; the shifts are kept as wrapping shifts so malformed
/// parameters can never panic (for valid `abits`/`e` the results are exact).
#[inline]
fn quantize_value(value: i32, quant: SoftFloat) -> i32 {
    let offset = 1i32.wrapping_shl(quant.e.wrapping_sub(1) as u32);
    let value = mul32(value, quant.m).wrapping_add(offset);
    value.wrapping_shr(quant.e as u32)
}

/// `clip23()` from `dcamath.h`.
#[inline]
fn clip23(a: i32) -> i32 {
    a.clamp(-(1 << 23), (1 << 23) - 1)
}

/// `ff_exp10()` from `libavutil/ffmath.h`.
#[inline]
fn ff_exp10(x: f64) -> f64 {
    (M_LOG2_10 * x).exp2()
}

/// `av_log2()` for a positive i64 (0 for 0).
#[inline]
fn av_log2_i64(v: i64) -> i32 {
    if v == 0 {
        0
    } else {
        63 - v.leading_zeros() as i32
    }
}

/// `ff_dca_core_dequantize()` from `dca_core.h`.
fn dca_core_dequantize(
    output: &mut [i32],
    input: &[i32],
    step_size: i32,
    scale: i32,
    residual: bool,
    len: usize,
) {
    let mut step_scale = i64::from(step_size) * i64::from(scale);
    let mut shift = 0i32;
    if step_scale > (1 << 23) {
        shift = av_log2_i64(step_scale >> 23) + 1;
        step_scale >>= shift;
    }
    if residual {
        for n in 0..len {
            output[n] = output[n].wrapping_add(norm__(i64::from(input[n]) * step_scale, 22 - shift));
        }
    } else {
        for n in 0..len {
            output[n] = norm__(i64::from(input[n]) * step_scale, 22 - shift);
        }
    }
}

// ---------------------------------------------------------------------------
// dcamath / dcaadpcm encoder helpers
// ---------------------------------------------------------------------------

/// `ff_dcaadpcm_predict()`.
#[inline]
fn adpcm_predict(pred_vq_index: usize, hist: &[i32]) -> i32 {
    let coeff = &ADPCM_VB[pred_vq_index];
    let mut pred: i64 = 0;
    for i in 0..DCA_ADPCM_COEFFS {
        pred += i64::from(hist[DCA_ADPCM_COEFFS - 1 - i]) * i64::from(coeff[i]);
    }
    clip23(norm__(pred, 13))
}

/// `precalc()` from `dcaadpcm.c`.
fn adpcm_precalc() -> Vec<[i32; 10]> {
    let mut data = vec![[0i32; 10]; DCA_ADPCM_VQCODEBOOK_SZ];
    for i in 0..DCA_ADPCM_VQCODEBOOK_SZ {
        let mut id = 0usize;
        for j in 0..DCA_ADPCM_COEFFS {
            for k in j..DCA_ADPCM_COEFFS {
                let mut t = i32::from(ADPCM_VB[i][j]) * i32::from(ADPCM_VB[i][k]);
                if j != k {
                    t = t.wrapping_mul(2);
                }
                data[i][id] = t;
                id += 1;
            }
        }
    }
    data
}

/// `calc_corr()` from `dcaadpcm.c` (`in+4` is the current sample window).
fn calc_corr(in20: &[i32; 20], len: usize, j: usize, k: usize) -> i64 {
    let mut s: i64 = 0;
    for n in 0..len {
        s += i64::from(in20[4 + n - j]) * i64::from(in20[4 + n - k]);
    }
    s
}

/// `apply_filter()` from `dcaadpcm.c`.
fn apply_filter(a: &[i16; 4], corr: &[i64; 15], aa: &[i32; 10]) -> i64 {
    let mut err = corr[0];
    let mut tmp: i64 = 0;

    tmp += i64::from(a[0]) * corr[1];
    tmp += i64::from(a[1]) * corr[2];
    tmp += i64::from(a[2]) * corr[3];
    tmp += i64::from(a[3]) * corr[4];

    tmp = i64::from(norm__(tmp, 13));
    tmp += tmp;

    err -= tmp;
    tmp = 0;

    tmp += corr[5] * i64::from(aa[0]);
    tmp += corr[6] * i64::from(aa[1]);
    tmp += corr[7] * i64::from(aa[2]);
    tmp += corr[8] * i64::from(aa[3]);
    tmp += corr[9] * i64::from(aa[4]);
    tmp += corr[10] * i64::from(aa[5]);
    tmp += corr[11] * i64::from(aa[6]);
    tmp += corr[12] * i64::from(aa[7]);
    tmp += corr[13] * i64::from(aa[8]);
    tmp += corr[14] * i64::from(aa[9]);

    tmp = i64::from(norm__(tmp, 26));

    err += tmp;

    err.abs()
}

/// `find_best_filter()` from `dcaadpcm.c`.
fn find_best_filter(precalc: &[[i32; 10]], in20: &[i32; 20], len: usize) -> i32 {
    let mut k = 0usize;
    let mut corr = [0i64; 15];
    for i in 0..=DCA_ADPCM_COEFFS {
        for j in i..=DCA_ADPCM_COEFFS {
            corr[k] = calc_corr(in20, len, i, j);
            k += 1;
        }
    }

    let mut vq = -1i32;
    let mut min_err: i64 = 1i64 << 62;
    for i in 0..DCA_ADPCM_VQCODEBOOK_SZ {
        let err = apply_filter(&ADPCM_VB[i], &corr, &precalc[i]);
        if err < min_err {
            min_err = err;
            vq = i as i32;
        }
    }
    vq
}

/// `calc_prediction_gain()` from `dcaadpcm.c`.
fn calc_prediction_gain(pred_vq: usize, in20: &[i32; 20], out: &mut [i32; 16], len: usize) -> i64 {
    let mut signal_energy: i64 = 0;
    let mut error_energy: i64 = 0;
    for i in 0..len {
        let error = in20[DCA_ADPCM_COEFFS + i] - adpcm_predict(pred_vq, &in20[i..i + DCA_ADPCM_COEFFS]);
        out[i] = error;
        signal_energy += i64::from(in20[DCA_ADPCM_COEFFS + i]) * i64::from(in20[DCA_ADPCM_COEFFS + i]);
        error_energy += i64::from(error) * i64::from(error);
    }
    if error_energy == 0 {
        return -1;
    }
    signal_energy / error_energy
}

/// `ff_dcaadpcm_subband_analysis()` from `dcaadpcm.c`.
fn dcaadpcm_subband_analysis(precalc: &[[i32; 10]], input: &[i32; 20], len: usize, diff: &mut [i32; 16]) -> i32 {
    let mut input_buffer = [0i32; 20];
    let mut input_buffer2 = [0i32; 20];

    let mut max: i32 = 0;
    for v in input.iter().take(len + DCA_ADPCM_COEFFS) {
        max |= v.wrapping_abs();
    }

    // normalize input to simplify apply_filter
    let shift_bits = {
        let m = max as u32;
        31 - ((m | 1).leading_zeros() as i32) - 11
    };

    for i in 0..len + DCA_ADPCM_COEFFS {
        input_buffer[i] = norm__(i64::from(input[i]), 7);
        input_buffer2[i] = norm__(i64::from(input[i]), shift_bits);
    }

    let pred_vq = find_best_filter(precalc, &input_buffer2, len);
    if pred_vq < 0 {
        return -1;
    }

    let pg = calc_prediction_gain(pred_vq as usize, &input_buffer, diff, len);

    // Greater than 10db (10*log(10)) prediction gain to use ADPCM.
    if pg < 10 {
        return -1;
    }

    for d in diff.iter_mut().take(len) {
        *d <<= 7;
    }

    pred_vq
}

/// `ff_dcaadpcm_do_real()` from `dcaadpcm.c`.
fn dcaadpcm_do_real(
    pred_vq_index: usize,
    quant: SoftFloat,
    scale_factor: i32,
    step_size: i32,
    prev_hist: &[i32; 4],
    input: &[i32],
    next_hist: &mut [i32; 4],
    out: &mut [i32; 16],
    len: usize,
    peak: i32,
) {
    let mut work_buf = [0i32; 16 + DCA_ADPCM_COEFFS];
    work_buf[..DCA_ADPCM_COEFFS].copy_from_slice(prev_hist);

    for i in 0..len {
        work_buf[DCA_ADPCM_COEFFS + i] = adpcm_predict(pred_vq_index, &work_buf[i..i + DCA_ADPCM_COEFFS]);

        let delta = i64::from(input[i]) - (i64::from(work_buf[DCA_ADPCM_COEFFS + i]) << 7);

        let clipped = delta.clamp(i64::from(-peak), i64::from(peak)) as i32;
        out[i] = quantize_value(clipped, quant);

        let mut dequant_tmp = [0i32; 1];
        dca_core_dequantize(&mut dequant_tmp, &out[i..i + 1], step_size, scale_factor, false, 1);
        work_buf[DCA_ADPCM_COEFFS + i] = work_buf[DCA_ADPCM_COEFFS + i].wrapping_add(dequant_tmp[0]);
    }

    next_hist.copy_from_slice(&work_buf[len..len + DCA_ADPCM_COEFFS]);
}

// ---------------------------------------------------------------------------
// AV_TX_INT32_MDCT (forward, len 256), libavutil/tx_template.c
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Ci {
    re: i32,
    im: i32,
}

/// `RESCALE()` from `tx_priv.h`: `av_clip64(llrintf(x * 2147483648.0), ...)`.
#[inline]
fn rescale_int32(x: f64) -> i32 {
    let v = ((x * 2_147_483_648.0) as f32).round_ties_even();
    v.clamp(-2_147_483_648.0, 2_147_483_647.0) as i32
}

/// `CMUL` for `TX_INT32`.
#[inline]
fn cmul_int32(dre: &mut i32, dim: &mut i32, are: i32, aim: i32, bre: i32, bim: i32) {
    let mut accu = i64::from(bre) * i64::from(are);
    accu -= i64::from(bim) * i64::from(aim);
    *dre = ((accu + 0x4000_0000) >> 31) as i32;
    accu = i64::from(bim) * i64::from(are);
    accu += i64::from(bre) * i64::from(aim);
    *dim = ((accu + 0x4000_0000) >> 31) as i32;
}

#[inline]
fn split_radix_permutation(i: i32, mut len: i32, inv: i32) -> i32 {
    len >>= 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        split_radix_permutation(i, len, inv) * 2
    } else {
        len >>= 1;
        split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ inv)
    }
}

fn sr_tab_int32_init(len: usize) -> Vec<i32> {
    let freq = 2.0 * std::f64::consts::PI / len as f64;
    let mut tab = vec![0i32; len / 4 + 1];
    for (i, t) in tab.iter_mut().take(len / 4).enumerate() {
        *t = rescale_int32((i as f64 * freq).cos());
    }
    tab
}

fn sr_tab_int32(len: usize) -> Vec<i32> {
    sr_tab_int32_init(len)
}

/// `BF` for `TX_INT32`: `x = a - (unsigned)b; y = a + (unsigned)b;`.
#[inline]
fn bf_i32(x: &mut i32, y: &mut i32, a: i32, b: i32) {
    *x = a.wrapping_sub(b);
    *y = a.wrapping_add(b);
}

/// `BUTTERFLIES` macro for `TX_INT32`.
#[inline]
fn butterflies_i32(
    a0: &mut Ci,
    a1: &mut Ci,
    a2: &mut Ci,
    a3: &mut Ci,
    t1: i32,
    t2: i32,
    t5: i32,
    t6: i32,
) {
    let r0 = a0.re;
    let i0 = a0.im;
    let r1 = a1.re;
    let i1 = a1.im;

    let mut t3 = 0i32;
    let mut t5v = t5;
    bf_i32(&mut t3, &mut t5v, t5, t1);
    let t5 = t5v;

    let mut a2re = 0i32;
    let mut a0re = 0i32;
    bf_i32(&mut a2re, &mut a0re, r0, t5);

    let mut a3im = 0i32;
    let mut a1im = 0i32;
    bf_i32(&mut a3im, &mut a1im, i1, t3);

    let mut t4 = 0i32;
    let mut t6v = t6;
    bf_i32(&mut t4, &mut t6v, t2, t6);
    let t6 = t6v;

    let mut a3re = 0i32;
    let mut a1re = 0i32;
    bf_i32(&mut a3re, &mut a1re, r1, t4);

    let mut a2im = 0i32;
    let mut a0im = 0i32;
    bf_i32(&mut a2im, &mut a0im, i0, t6);

    a0.re = a0re;
    a0.im = a0im;
    a1.re = a1re;
    a1.im = a1im;
    a2.re = a2re;
    a2.im = a2im;
    a3.re = a3re;
    a3.im = a3im;
}

/// `TRANSFORM` macro for `TX_INT32`.
#[inline]
fn transform_i32(b: &mut [Ci], i0: usize, i1: usize, i2: usize, i3: usize, wre: i32, wim: i32) {
    let a2 = b[i2];
    let a3 = b[i3];
    let mut t1 = 0i32;
    let mut t2 = 0i32;
    let mut t5 = 0i32;
    let mut t6 = 0i32;
    cmul_int32(&mut t1, &mut t2, a2.re, a2.im, wre, wim.wrapping_neg());
    cmul_int32(&mut t5, &mut t6, a3.re, a3.im, wre, wim);
    let mut a0 = b[i0];
    let mut a1 = b[i1];
    let mut a2v = a2;
    let mut a3v = a3;
    butterflies_i32(&mut a0, &mut a1, &mut a2v, &mut a3v, t1, t2, t5, t6);
    b[i0] = a0;
    b[i1] = a1;
    b[i2] = a2v;
    b[i3] = a3v;
}

fn fft2_ns_int32(b: &mut [Ci]) {
    let a0 = b[0];
    let a1 = b[1];
    let mut tre = 0i32;
    let mut bre = 0i32;
    bf_i32(&mut tre, &mut bre, a0.re, a1.re);
    let mut tim = 0i32;
    let mut bim = 0i32;
    bf_i32(&mut tim, &mut bim, a0.im, a1.im);
    b[0] = Ci { re: bre, im: bim };
    b[1] = Ci { re: tre, im: tim };
}

fn fft4_ns_int32(b: &mut [Ci]) {
    let s0 = b[0];
    let s1 = b[1];
    let s2 = b[2];
    let s3 = b[3];
    let mut t3 = 0i32;
    let mut t1 = 0i32;
    bf_i32(&mut t3, &mut t1, s0.re, s1.re);
    let mut t8 = 0i32;
    let mut t6 = 0i32;
    bf_i32(&mut t8, &mut t6, s3.re, s2.re);
    let mut d2re = 0i32;
    let mut d0re = 0i32;
    bf_i32(&mut d2re, &mut d0re, t1, t6);
    let mut t4 = 0i32;
    let mut t2 = 0i32;
    bf_i32(&mut t4, &mut t2, s0.im, s1.im);
    let mut t7 = 0i32;
    let mut t5 = 0i32;
    bf_i32(&mut t7, &mut t5, s2.im, s3.im);
    let mut d3im = 0i32;
    let mut d1im = 0i32;
    bf_i32(&mut d3im, &mut d1im, t4, t8);
    let mut d3re = 0i32;
    let mut d1re = 0i32;
    bf_i32(&mut d3re, &mut d1re, t3, t7);
    let mut d2im = 0i32;
    let mut d0im = 0i32;
    bf_i32(&mut d2im, &mut d0im, t2, t5);
    b[0] = Ci { re: d0re, im: d0im };
    b[1] = Ci { re: d1re, im: d1im };
    b[2] = Ci { re: d2re, im: d2im };
    b[3] = Ci { re: d3re, im: d3im };
}

fn fft8_ns_int32(b: &mut [Ci]) {
    fft4_ns_int32(&mut b[0..4]);
    let cos = sr_tab_int32(8)[1];

    let mut t1 = 0i32;
    let mut d5re = 0i32;
    bf_i32(&mut t1, &mut d5re, b[4].re, b[5].re.wrapping_neg());
    let mut t2 = 0i32;
    let mut d5im = 0i32;
    bf_i32(&mut t2, &mut d5im, b[4].im, b[5].im.wrapping_neg());
    b[5] = Ci { re: d5re, im: d5im };

    let mut t5 = 0i32;
    let mut d7re = 0i32;
    bf_i32(&mut t5, &mut d7re, b[6].re, b[7].re.wrapping_neg());
    let mut t6 = 0i32;
    let mut d7im = 0i32;
    bf_i32(&mut t6, &mut d7im, b[6].im, b[7].im.wrapping_neg());
    b[7] = Ci { re: d7re, im: d7im };

    {
        let (a0, a1, a2, a3) = (b[0], b[2], b[4], b[6]);
        let mut a0 = a0;
        let mut a1 = a1;
        let mut a2 = a2;
        let mut a3 = a3;
        butterflies_i32(&mut a0, &mut a1, &mut a2, &mut a3, t1, t2, t5, t6);
        b[0] = a0;
        b[2] = a1;
        b[4] = a2;
        b[6] = a3;
    }
    transform_i32(b, 1, 3, 5, 7, cos, cos);
}

fn fft16_ns_int32(b: &mut [Ci]) {
    let cos = sr_tab_int32(16);
    let (cos_16_1, cos_16_2, cos_16_3) = (cos[1], cos[2], cos[3]);
    fft8_ns_int32(&mut b[0..8]);
    fft4_ns_int32(&mut b[8..12]);
    fft4_ns_int32(&mut b[12..16]);

    let t1 = b[8].re;
    let t2 = b[8].im;
    let t5 = b[12].re;
    let t6 = b[12].im;

    {
        let (mut a0, mut a1, mut a2, mut a3) = (b[0], b[4], b[8], b[12]);
        butterflies_i32(&mut a0, &mut a1, &mut a2, &mut a3, t1, t2, t5, t6);
        b[0] = a0;
        b[4] = a1;
        b[8] = a2;
        b[12] = a3;
    }
    transform_i32(b, 2, 6, 10, 14, cos_16_2, cos_16_2);
    transform_i32(b, 1, 5, 9, 13, cos_16_1, cos_16_3);
    transform_i32(b, 3, 7, 11, 15, cos_16_3, cos_16_1);
}

fn fft_sr_combine_int32(b: &mut [Ci], cos: &[i32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    for it in 0..len / 4 {
        let zo = it * 8;
        let co = it * 8;
        for j in 0..8 {
            let wre = cos[co + j];
            let wim = cos[o1 - co - j];
            transform_i32(b, zo + j, zo + o1 + j, zo + o2 + j, zo + o3 + j, wre, wim);
        }
    }
}

fn fft_ns_int32(n: usize, b: &mut [Ci]) {
    match n {
        1 => {}
        2 => fft2_ns_int32(b),
        4 => fft4_ns_int32(b),
        8 => fft8_ns_int32(b),
        16 => {
            // Decode 8/16 tables once per call through the cached vectors.
            let _ = sr_tab_int32(8);
            fft16_ns_int32(b);
        }
        _ => {
            let n4 = n / 4;
            {
                let (l, _) = b.split_at_mut(2 * n4);
                fft_ns_int32(n / 2, l);
            }
            {
                let (_, m) = b.split_at_mut(2 * n4);
                let (l, _) = m.split_at_mut(n4);
                fft_ns_int32(n4, l);
            }
            {
                let (_, m) = b.split_at_mut(3 * n4);
                fft_ns_int32(n4, m);
            }
            let cos = sr_tab_int32(n);
            fft_sr_combine_int32(b, &cos, n4 / 2);
        }
    }
}

/// `AV_TX_INT32_MDCT` forward transform (length `len`, scale 1.0), generic C
/// split-radix codelet path.
struct TxMdctInt32 {
    len: usize,
    exp: Vec<Ci>,
    map: Vec<usize>,
}

impl TxMdctInt32 {
    /// `av_tx_init(..., AV_TX_INT32_MDCT, 0, len, &scale, 0)`.
    fn new(len: usize, scale: f32) -> Self {
        let n = len >> 1;
        // ff_tx_gen_ptwo_revtab() with FF_TX_MAP_SCATTER, inv = 0.
        let mut map = vec![0usize; n];
        for i in 0..n {
            let idx = (-split_radix_permutation(i as i32, n as i32, 0) & (n as i32 - 1)) as usize;
            map[idx] = i;
        }
        // ff_tx_mdct_gen_exp() for forward (pre_tab == NULL).
        let len4 = len >> 1;
        let scale_d = f64::from(scale);
        let theta = if scale_d < 0.0 { len4 as f64 } else { 0.0 } + 1.0 / 8.0;
        let sc = scale_d.abs().sqrt();
        let mut exp = vec![Ci::default(); len4];
        for (i, e) in exp.iter_mut().enumerate() {
            let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + theta) / len4 as f64;
            *e = Ci {
                re: rescale_int32(alpha.cos() * sc),
                im: rescale_int32(alpha.sin() * sc),
            };
        }
        Self { len, exp, map }
    }

    /// `ff_tx_mdct_fwd()`: `src` has `2 * len` samples, `dst` gets `len`
    /// coefficients.
    fn forward(&self, dst: &mut [i32], src: &[i32]) {
        let len2 = self.len >> 1;
        let len4 = self.len >> 2;
        let len3 = len2 * 3;
        let mut z = vec![Ci::default(); len2];

        let fold = |x: i32, y: i32| -> i32 {
            let s: i32 = x.wrapping_add(y).wrapping_add(32);
            s >> 6
        };

        for i in 0..len2 {
            let k = 2 * i;
            let idx = self.map[i];
            let (tmp_re, tmp_im);
            if k < len2 {
                tmp_re = fold(src[len2 + k].wrapping_neg(), src[len2 - 1 - k]);
                tmp_im = fold(src[len3 + k].wrapping_neg(), src[len3 - 1 - k].wrapping_neg());
            } else {
                tmp_re = fold(src[len2 + k].wrapping_neg(), src[5 * len2 - 1 - k].wrapping_neg());
                tmp_im = fold(src[k - len2], src[len3 - 1 - k].wrapping_neg());
            }
            let mut dre = 0i32;
            let mut dim = 0i32;
            cmul_int32(&mut dre, &mut dim, tmp_re, tmp_im, self.exp[i].re, self.exp[i].im);
            z[idx] = Ci { re: dim, im: dre };
        }

        fft_ns_int32(len2, &mut z);

        for i in 0..len4 {
            let i0 = len4 + i;
            let i1 = len4 - i - 1;
            let src1 = z[i1];
            let src0 = z[i0];

            let mut dre = 0i32;
            let mut dim = 0i32;
            cmul_int32(&mut dre, &mut dim, src0.re, src0.im, self.exp[i0].im, self.exp[i0].re);
            dst[2 * i1 + 1] = dre;
            dst[2 * i0] = dim;

            cmul_int32(&mut dre, &mut dim, src1.re, src1.im, self.exp[i1].im, self.exp[i1].re);
            dst[2 * i0 + 1] = dre;
            dst[2 * i1] = dim;
        }
    }
}

// ---------------------------------------------------------------------------
// Static encoder tables (dcaenc_init_static_tables)
// ---------------------------------------------------------------------------

struct StaticTables {
    bitalloc_12_table: [[[u16; 2]; 13]; 5],
    bitalloc_tables: [[Vec<[u16; 2]>; 7]; 10],
}

fn build_static_tables() -> StaticTables {
    let mut bitalloc_12_table = [[[0u16; 2]; 13]; 5];
    let mut bitalloc_tables: [[Vec<[u16; 2]>; 7]; DCA_CODE_BOOKS] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));

    let mut src_off = 0usize;

    for i in 0..DCA_CODE_BOOKS {
        let count = usize::from(BITALLOC_SIZES[i]);
        for j in 0..usize::from(QUANT_INDEX_GROUP_SIZE[i]) {
            let mut dst = vec![[0u16; 2]; count];
            let mut code: u32 = 0;
            for _ in 0..count {
                let e = VLC_SRC_TABLES[src_off];
                src_off += 1;
                let dst_idx = usize::from(e[0]);
                let len = e[1];
                if dst_idx < count {
                    dst[dst_idx][0] = (code >> (16 - len)) as u16;
                    dst[dst_idx][1] = u16::from(len);
                }
                code += 1u32 << (16 - len);
            }
            bitalloc_tables[i][j] = dst;
        }
    }

    for i in 0..DCA_BITALLOC_12_COUNT {
        let mut code: u32 = 0;
        for _ in 0..12 {
            let e = VLC_SRC_TABLES[src_off];
            src_off += 1;
            let dst_idx = usize::from(e[0]);
            let len = e[1];
            if dst_idx < 12 {
                bitalloc_12_table[i][1 + dst_idx][0] = (code >> (16 - len)) as u16;
                bitalloc_12_table[i][1 + dst_idx][1] = u16::from(len);
            }
            code += 1u32 << (16 - len);
        }
    }
    StaticTables {
        bitalloc_12_table,
        bitalloc_tables,
    }
}

impl StaticTables {
    #[inline]
    fn quant_code(&self, table: usize, sel: usize, value: i32) -> [u16; 2] {
        let idx = (value - i32::from(BITALLOC_OFFSETS[table])) as i64;
        if idx >= 0 {
            if let Some(e) = self.bitalloc_tables[table][sel].get(idx as usize) {
                return *e;
            }
        }
        [0, 0]
    }

    #[inline]
    fn alloc_code(&self, sel: usize, value: i32) -> [u16; 2] {
        if value >= 0 {
            if let Some(e) = self.bitalloc_12_table[sel].get(value as usize) {
                return *e;
            }
        }
        [0, 0]
    }
}

// ---------------------------------------------------------------------------
// Encoder context
// ---------------------------------------------------------------------------

/// DCA encoder (`ff_dca_encoder`).
pub struct DcaEncoder {
    sample_rate: i32,
    channels: usize,
    bit_rate: i64,
    frame_size: i32,
    frame_bits: i32,
    fullband_channels: usize,
    lfe_channel: bool,
    samplerate_index: usize,
    bitrate_index: usize,
    channel_config: usize,
    channel_order_tab: &'static [i8; 9],

    prediction_mode: [[i32; DCAENC_SUBBANDS]; MAX_CHANNELS],
    adpcm_history: [[[i32; DCA_ADPCM_COEFFS * 2]; DCAENC_SUBBANDS]; MAX_CHANNELS],
    history: [[i32; 512]; MAX_CHANNELS],
    subband: [[[i32; SUBBAND_SAMPLES + DCA_ADPCM_COEFFS]; DCAENC_SUBBANDS]; MAX_CHANNELS],
    quantized: [[[i32; SUBBAND_SAMPLES]; DCAENC_SUBBANDS]; MAX_CHANNELS],
    peak_cb: [[i32; DCAENC_SUBBANDS]; MAX_CHANNELS],
    diff_peak_cb: [[i32; DCAENC_SUBBANDS]; MAX_CHANNELS],
    downsampled_lfe: [i32; DCA_LFE_SAMPLES],
    masking_curve_cb: [[i32; 256]; SUBSUBFRAMES],
    bit_allocation_sel: [i32; MAX_CHANNELS],
    abits: [[i32; DCAENC_SUBBANDS]; MAX_CHANNELS],
    scale_factor: [[i32; DCAENC_SUBBANDS]; MAX_CHANNELS],
    quant: [[SoftFloat; DCAENC_SUBBANDS]; MAX_CHANNELS],
    quant_index_sel: [[i32; DCA_CODE_BOOKS]; MAX_CHANNELS],
    eff_masking_curve_cb: [i32; 256],
    band_masking_cb: [i32; DCAENC_SUBBANDS],
    worst_quantization_noise: i32,
    worst_noise_ever: i32,
    consumed_bits: i32,
    consumed_adpcm_bits: i32,
    lfe_scale_factor: i32,
    lfe_quant: SoftFloat,
    lfe_peak_cb: i32,

    cos_table: [i32; 2048],
    band_interpolation_tab: [[i32; 512]; 2],
    band_spectrum_tab: [[i32; 8]; 2],
    auf: Box<[[[i32; 256]; AUBANDS]; 9]>,
    cb_to_add: [i32; 256],
    cb_to_level: [i32; 2048],
    lfe_fir_64i: [i32; 512],

    static_tables: StaticTables,
    adpcm_precalc: Vec<[i32; 10]>,
    tx: TxMdctInt32,
    adpcm_mode: bool,

    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    last_audio_frame: bool,
}

fn hom(f: f64) -> f64 {
    let f1 = f / 1000.0;
    -3.64 * f1.powf(-0.8)
        + 6.8 * (-0.6 * (f1 - 3.4) * (f1 - 3.4)).exp()
        - 6.0 * (-0.15 * (f1 - 8.7) * (f1 - 8.7)).exp()
        - 0.0006 * (f1 * f1) * (f1 * f1)
}

fn gammafilter(i: usize, f: f64) -> f64 {
    let mut h = (f - f64::from(FC[i])) / f64::from(ERB[i]);
    h = 1.0 + h * h;
    h = 1.0 / (h * h);
    20.0 * h.log10()
}

impl DcaEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            sample_rate: 0,
            channels: 0,
            bit_rate: 0,
            frame_size: 0,
            frame_bits: 0,
            fullband_channels: 0,
            lfe_channel: false,
            samplerate_index: 0,
            bitrate_index: 0,
            channel_config: 0,
            channel_order_tab: &CHANNEL_REORDER_NOLFE[0],
            prediction_mode: [[-1; DCAENC_SUBBANDS]; MAX_CHANNELS],
            adpcm_history: [[[0; DCA_ADPCM_COEFFS * 2]; DCAENC_SUBBANDS]; MAX_CHANNELS],
            history: [[0; 512]; MAX_CHANNELS],
            subband: [[[0; SUBBAND_SAMPLES + DCA_ADPCM_COEFFS]; DCAENC_SUBBANDS]; MAX_CHANNELS],
            quantized: [[[0; SUBBAND_SAMPLES]; DCAENC_SUBBANDS]; MAX_CHANNELS],
            peak_cb: [[0; DCAENC_SUBBANDS]; MAX_CHANNELS],
            diff_peak_cb: [[0; DCAENC_SUBBANDS]; MAX_CHANNELS],
            downsampled_lfe: [0; DCA_LFE_SAMPLES],
            masking_curve_cb: [[0; 256]; SUBSUBFRAMES],
            bit_allocation_sel: [6; MAX_CHANNELS],
            abits: [[0; DCAENC_SUBBANDS]; MAX_CHANNELS],
            scale_factor: [[0; DCAENC_SUBBANDS]; MAX_CHANNELS],
            quant: [[SoftFloat::default(); DCAENC_SUBBANDS]; MAX_CHANNELS],
            quant_index_sel: [[0; DCA_CODE_BOOKS]; MAX_CHANNELS],
            eff_masking_curve_cb: [0; 256],
            band_masking_cb: [0; DCAENC_SUBBANDS],
            worst_quantization_noise: -2047,
            worst_noise_ever: -2047,
            consumed_bits: 0,
            consumed_adpcm_bits: 0,
            lfe_scale_factor: 0,
            lfe_quant: SoftFloat::default(),
            lfe_peak_cb: 0,
            cos_table: [0; 2048],
            band_interpolation_tab: [[0; 512]; 2],
            band_spectrum_tab: [[0; 8]; 2],
            auf: Box::new([[[0; 256]; AUBANDS]; 9]),
            cb_to_add: [0; 256],
            cb_to_level: [0; 2048],
            lfe_fir_64i: [0; 512],
            static_tables: build_static_tables(),
            adpcm_precalc: Vec::new(),
            tx: TxMdctInt32::new(256, 1.0),
            adpcm_mode: false,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            last_audio_frame: false,
        }
    }

    /// `dca_adpcm` AVOption (default false).
    pub fn set_adpcm_mode(&mut self, v: bool) {
        self.adpcm_mode = v;
    }

    /// Frame size in bytes after `open` (0 before).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// Samples per frame (512 after `open`, 0 before).
    #[must_use]
    pub fn frame_samples(&self) -> usize {
        if self.opened { 32 * SUBBAND_SAMPLES } else { 0 }
    }

    /// `init_static` / init tables, literal port of `encode_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_SAMPLE_FMT_S32 {
            return Err(AVERROR_EINVAL);
        }
        let channels = par.ch_layout.nb_channels;
        if !matches!(channels, 1 | 2 | 4 | 5 | 6) {
            return Err(AVERROR_EINVAL);
        }
        self.channels = channels as usize;
        self.sample_rate = par.sample_rate;
        self.bit_rate = if par.bit_rate == 0 { 1_411_200 } else { par.bit_rate };
        self.lfe_channel = self.channels == 3 || self.channels == 6;
        self.fullband_channels = self.channels;
        if self.lfe_channel {
            self.fullband_channels -= 1;
        }

        self.channel_config = match channels {
            1 => 0,
            2 => 2,
            4 => 8,
            5 => 9,
            6 => 9,
            _ => return Err(AVERROR_EINVAL),
        };

        self.channel_order_tab = if self.lfe_channel {
            &CHANNEL_REORDER_LFE[self.channel_config]
        } else {
            &CHANNEL_REORDER_NOLFE[self.channel_config]
        };

        let mut samplerate_index = 9usize;
        for i in 0..9 {
            if SAMPLE_RATES[i] == self.sample_rate {
                samplerate_index = i;
                break;
            }
        }
        if samplerate_index == 9 {
            return Err(AVERROR_EINVAL);
        }
        self.samplerate_index = samplerate_index;

        if !(32000..=3_840_000).contains(&self.bit_rate) {
            return Err(AVERROR_EINVAL);
        }
        let mut bitrate_index = 0usize;
        while bitrate_index < 32 && i64::from(BIT_RATES[bitrate_index]) < self.bit_rate {
            bitrate_index += 1;
        }
        if bitrate_index >= 32 {
            return Err(AVERROR_EINVAL);
        }
        self.bitrate_index = bitrate_index;

        let sr = i64::from(self.sample_rate);
        let fb = ((self.bit_rate * 512 + sr - 1) / sr + 31) & !31;
        self.frame_bits = fb as i32;
        let min_frame_bits =
            132 + (493 + 28 * 32) * self.fullband_channels as i32 + i32::from(self.lfe_channel) * 72;
        if self.frame_bits < min_frame_bits || self.frame_bits > (DCA_MAX_FRAME_SIZE << 3) {
            return Err(AVERROR_EINVAL);
        }
        self.frame_size = (self.frame_bits + 7) / 8;

        // Init all tables
        self.cos_table[0] = 0x7fff_ffff;
        self.cos_table[512] = 0;
        self.cos_table[1024] = -self.cos_table[0];
        for i in 1..512 {
            let v = (f64::from(0x7fff_ffff) * (std::f64::consts::PI * i as f64 / 1024.0).cos()) as i32;
            self.cos_table[i] = v;
            self.cos_table[1024 - i] = -v;
            self.cos_table[1024 + i] = -v;
            self.cos_table[2048 - i] = v;
        }

        for i in 0..2048 {
            self.cb_to_level[i] = (f64::from(0x7fff_ffff) * ff_exp10(-0.005 * i as f64)) as i32;
        }

        for k in 0..32 {
            for j in 0..8 {
                let v = (0xffff_ff80_0000u64 as f64 * f64::from(LFE_FIR_64[8 * k + j])) as i32;
                self.lfe_fir_64i[64 * j + k] = v;
                self.lfe_fir_64i[64 * (7 - j) + (63 - k)] = v;
            }
        }

        for i in 0..512 {
            self.band_interpolation_tab[0][i] =
                (0x10_0000_0000u64 as f64 * f64::from(FIR_32BANDS_PERFECT[i])) as i32;
            self.band_interpolation_tab[1][i] =
                (0x10_0000_0000u64 as f64 * f64::from(FIR_32BANDS_NONPERFECT[i])) as i32;
        }

        for i in 0..9 {
            for j in 0..AUBANDS {
                for k in 0..256 {
                    let freq = f64::from(SAMPLE_RATES[i]) * (k as f64 + 0.5) / 512.0;
                    self.auf[i][j][k] = (10.0 * (hom(freq) + gammafilter(j, freq))) as i32;
                }
            }
        }

        for i in 0..256 {
            let add = 1.0 + ff_exp10(-0.01 * i as f64);
            self.cb_to_add[i] = (100.0 * add.log10()) as i32;
        }
        for j in 0..8 {
            let mut accum = 0.0f64;
            for i in 0..512 {
                let reconst = f64::from(FIR_32BANDS_PERFECT[i]) * if (i & 64) != 0 { -1.0 } else { 1.0 };
                accum += reconst
                    * (2.0 * std::f64::consts::PI * (i as f64 + 0.5 - 256.0) * (j as f64 + 0.5) / 512.0)
                        .cos();
            }
            self.band_spectrum_tab[0][j] = (200.0 * accum.log10()) as i32;
        }
        for j in 0..8 {
            let mut accum = 0.0f64;
            for i in 0..512 {
                let reconst = f64::from(FIR_32BANDS_NONPERFECT[i]) * if (i & 64) != 0 { -1.0 } else { 1.0 };
                accum += reconst
                    * (2.0 * std::f64::consts::PI * (i as f64 + 0.5 - 256.0) * (j as f64 + 0.5) / 512.0)
                        .cos();
            }
            self.band_spectrum_tab[1][j] = (200.0 * accum.log10()) as i32;
        }

        // dcaenc_init_static_tables() + ff_dcaadpcm_init()
        self.adpcm_precalc = adpcm_precalc();

        for i in 0..MAX_CHANNELS {
            for j in 0..DCA_CODE_BOOKS {
                self.quant_index_sel[i][j] = i32::from(QUANT_INDEX_GROUP_SIZE[j]);
            }
            // 6 - no Huffman
            self.bit_allocation_sel[i] = 6;
            for j in 0..DCAENC_SUBBANDS {
                // -1 - no ADPCM
                self.prediction_mode[i][j] = -1;
                self.adpcm_history[i][j] = [0; DCA_ADPCM_COEFFS * 2];
            }
        }

        self.worst_quantization_noise = -2047;
        self.worst_noise_ever = -2047;
        self.consumed_adpcm_bits = 0;
        Ok(())
    }

    #[inline]
    fn cos_t(&self, x: i32) -> i32 {
        self.cos_table[(x & 2047) as usize]
    }

    /// `subband_transform()`
    fn subband_transform(&mut self, input: &[i32]) {
        for ch in 0..self.fullband_channels {
            let mut hist = self.history[ch];
            let mut hist_start = 0usize;
            let chi = self.channel_order_tab[ch] as usize;
            for subs in 0..SUBBAND_SAMPLES {
                let mut accum = [0i32; 64];
                let mut k = 0usize;
                let mut i = hist_start;
                let mut j = 0usize;
                while i < 512 {
                    accum[k] = accum[k].wrapping_add(mul32(hist[i], self.band_interpolation_tab[1][j]));
                    k = (k + 1) & 63;
                    i += 1;
                    j += 1;
                }
                let mut i = 0usize;
                while i < hist_start {
                    accum[k] = accum[k].wrapping_add(mul32(hist[i], self.band_interpolation_tab[1][j]));
                    k = (k + 1) & 63;
                    i += 1;
                    j += 1;
                }
                for k in 16..32 {
                    accum[k] = accum[k].wrapping_sub(accum[31 - k]);
                }
                for k in 32..48 {
                    accum[k] = accum[k].wrapping_add(accum[95 - k]);
                }
                for band in 0..32 {
                    let mut resp: i32 = 0;
                    for i in 16..48 {
                        let s = (2 * band + 1) * (2 * (i + 16) + 1);
                        resp = resp.wrapping_add(mul32(accum[i], self.cos_t((s << 3) as i32)) >> 3);
                    }
                    self.subband[ch][band][DCA_ADPCM_COEFFS + subs] = if ((band + 1) & 2) != 0 { -resp } else { resp };
                }
                for i in 0..32 {
                    hist[hist_start + i] = input[(subs * 32 + i) * self.channels + chi];
                }
                hist_start = (hist_start + 32) & 511;
            }
        }
    }

    /// `lfe_downsample()`
    fn lfe_downsample(&mut self, input: &[i32]) {
        let lfech = LFE_INDEX[self.channel_config] as usize;
        let mut hist = self.history[self.channels - 1];
        let mut hist_start = 0usize;
        for lfes in 0..DCA_LFE_SAMPLES {
            let mut accum: i32 = 0;
            let mut i = hist_start;
            let mut j = 0usize;
            while i < 512 {
                accum = accum.wrapping_add(mul32(hist[i], self.lfe_fir_64i[j]));
                i += 1;
                j += 1;
            }
            let mut i = 0usize;
            while i < hist_start {
                accum = accum.wrapping_add(mul32(hist[i], self.lfe_fir_64i[j]));
                i += 1;
                j += 1;
            }
            self.downsampled_lfe[lfes] = accum;
            for i in 0..64 {
                hist[hist_start + i] = input[(lfes * 64 + i) * self.channels + lfech];
            }
            hist_start = (hist_start + 64) & 511;
        }
    }

    #[inline]
    fn get_cb(&self, input: i32) -> i32 {
        let mut res = 0i32;
        let in_abs = input.wrapping_abs();
        let mut i = 1024i32;
        while i > 0 {
            if self.cb_to_level[(i + res) as usize] >= in_abs {
                res += i;
            }
            i >>= 1;
        }
        -res
    }

    #[inline]
    fn add_cb(&self, a: i32, b: i32) -> i32 {
        let (a, b) = if a < b { (b, a) } else { (a, b) };
        if a - b >= 256 {
            return a;
        }
        a.wrapping_add(self.cb_to_add[(a - b) as usize])
    }

    /// `calc_power()`
    fn calc_power(&self, input: &[i32; 512], power: &mut [i32; 256]) {
        let mut data = [0i32; 512];
        for i in 0..512 {
            data[i] = norm__(
                i64::from(mul32(input[i], 0x3fff_ffff - (self.cos_t((4 * i + 2) as i32) >> 1))),
                4,
            );
        }
        let mut coeff = [0i32; 256];
        self.tx.forward(&mut coeff, &data);
        for i in 0..256 {
            let cb = self.get_cb(coeff[i]);
            power[i] = self.add_cb(cb, cb);
        }
    }

    /// `adjust_jnd()`
    fn adjust_jnd(&mut self, input: &[i32; 512], ssf: usize) {
        let mut power = [0i32; 256];
        self.calc_power(input, &mut power);

        let mut out_cb_unnorm = [-2047i32; 256];
        let ca_cb: i32 = -1114;
        let cs_cb: i32 = 928;
        let samplerate_index = self.samplerate_index;

        for i in 0..AUBANDS {
            let mut denom = ca_cb;
            for j in 0..256 {
                denom = self.add_cb(denom, power[j] + self.auf[samplerate_index][i][j]);
            }
            for j in 0..256 {
                out_cb_unnorm[j] = self.add_cb(
                    out_cb_unnorm[j],
                    -denom + self.auf[samplerate_index][i][j],
                );
            }
        }

        for j in 0..256 {
            self.masking_curve_cb[ssf][j] =
                self.add_cb(self.masking_curve_cb[ssf][j], -out_cb_unnorm[j] - ca_cb - cs_cb);
        }
    }

    /// `calc_masking()`
    fn calc_masking(&mut self, input: &[i32]) {
        for i in 0..256 {
            for ssf in 0..SUBSUBFRAMES {
                self.masking_curve_cb[ssf][i] = -2047;
            }
        }

        for ssf in 0..SUBSUBFRAMES {
            for ch in 0..self.fullband_channels {
                let chi = self.channel_order_tab[ch] as usize;
                let mut data = [0i32; 512];
                let mut i = 0usize;
                let mut k = 128 + 256 * ssf;
                while k < 512 {
                    data[i] = self.history[ch][k];
                    i += 1;
                    k += 1;
                }
                k -= 512;
                while i < 512 {
                    data[i] = input[k * self.channels + chi];
                    i += 1;
                    k += 1;
                }
                self.adjust_jnd(&data, ssf);
            }
        }

        for i in 0..256 {
            let mut m = 2048i32;
            for ssf in 0..SUBSUBFRAMES {
                if self.masking_curve_cb[ssf][i] < m {
                    m = self.masking_curve_cb[ssf][i];
                }
            }
            self.eff_masking_curve_cb[i] = m;
        }

        for band in 0..32 {
            self.band_masking_cb[band] = 2048;
            // walk_band_low
            if band == 0 {
                for f in 0..4 {
                    let band1 = 0usize;
                    let value = self.eff_masking_curve_cb[f] - 0;
                    if value < self.band_masking_cb[band1] {
                        self.band_masking_cb[band1] = value;
                    }
                }
            } else {
                for f in 0..8 {
                    let band1 = band;
                    let spectrum1 = self.band_spectrum_tab[1][7 - f];
                    let value = self.eff_masking_curve_cb[8 * band - 4 + f] - spectrum1;
                    if value < self.band_masking_cb[band1] {
                        self.band_masking_cb[band1] = value;
                    }
                }
            }
            // walk_band_high
            if band == 31 {
                for f in 0..4 {
                    let band1 = 31usize;
                    let value = self.eff_masking_curve_cb[256 - 4 + f] - 0;
                    if value < self.band_masking_cb[band1] {
                        self.band_masking_cb[band1] = value;
                    }
                }
            } else {
                for f in 0..8 {
                    let band1 = band;
                    let spectrum1 = self.band_spectrum_tab[1][f];
                    let value = self.eff_masking_curve_cb[8 * band + 4 + f] - spectrum1;
                    if value < self.band_masking_cb[band1] {
                        self.band_masking_cb[band1] = value;
                    }
                }
            }
        }
    }

    #[inline]
    fn find_peak(&self, input: &[i32]) -> i32 {
        let mut m = 0i32;
        for &s in input {
            let v = s.wrapping_abs();
            if m < v {
                m = v;
            }
        }
        self.get_cb(m)
    }

    /// `find_peaks()`
    fn find_peaks(&mut self) {
        for ch in 0..self.fullband_channels {
            for band in 0..32 {
                let samples = self.subband[ch][band][DCA_ADPCM_COEFFS..DCA_ADPCM_COEFFS + SUBBAND_SAMPLES].to_vec();
                self.peak_cb[ch][band] = self.find_peak(&samples);
            }
        }
        if self.lfe_channel {
            self.lfe_peak_cb = self.find_peak(&self.downsampled_lfe);
        }
    }

    /// `adpcm_analysis()`
    fn adpcm_analysis(&mut self) {
        self.consumed_adpcm_bits = 0;
        for ch in 0..self.fullband_channels {
            for band in 0..32 {
                let mut diff = [0i32; SUBBAND_SAMPLES];
                let pred_vq_id =
                    dcaadpcm_subband_analysis(&self.adpcm_precalc, &self.subband[ch][band], SUBBAND_SAMPLES, &mut diff);
                if pred_vq_id >= 0 {
                    self.prediction_mode[ch][band] = pred_vq_id;
                    self.consumed_adpcm_bits += 12;
                    self.diff_peak_cb[ch][band] = self.find_peak(&diff);
                } else {
                    self.prediction_mode[ch][band] = -1;
                }
            }
        }
    }

    #[inline]
    fn get_step_size(&self, ch: usize, band: usize) -> i32 {
        let abits = self.abits[ch][band] as usize;
        if self.bitrate_index == 3 {
            LOSSLESS_QUANT[abits] as i32
        } else {
            LOSSY_QUANT[abits] as i32
        }
    }

    /// `calc_one_scale()`: returns `(our_nscale, quant)`.
    fn calc_one_scale(&self, peak_cb: i32, abits: usize) -> (i32, SoftFloat) {
        let mut our_nscale = 127i32;
        let peak = self.cb_to_level[(-peak_cb) as usize];
        let mut our_quant = SoftFloat::default();

        let stepsize = STEPSIZE_INV[abits];
        let mut try_remove = 64i32;
        while try_remove > 0 {
            let sf = SCALEFACTOR_INV[(our_nscale - try_remove) as usize];
            if sf.e + stepsize.e <= 17 {
                try_remove >>= 1;
                continue;
            }
            our_quant.m = mul32(sf.m, stepsize.m);
            our_quant.e = sf.e + stepsize.e - 17;
            if (QUANT_LEVELS[abits] as i32 - 1) / 2 < quantize_value(peak, our_quant) {
                try_remove >>= 1;
                continue;
            }
            our_nscale -= try_remove;
            try_remove >>= 1;
        }

        if our_nscale >= 125 {
            our_nscale = 124;
        }

        let sf = SCALEFACTOR_INV[our_nscale as usize];
        our_quant.m = mul32(sf.m, stepsize.m);
        our_quant.e = sf.e + stepsize.e - 17;

        (our_nscale, our_quant)
    }

    /// `dca_vlc_calc_quant_bits()`
    fn dca_vlc_calc_quant_bits(&self, values: &[i32], n: usize, sel: usize, table: usize) -> u32 {
        let mut sum = 0u32;
        for &v in values.iter().take(n) {
            sum = sum.wrapping_add(u32::from(self.static_tables.quant_code(table, sel, v)[1]));
        }
        sum
    }

    /// `dca_vlc_enc_quant()`
    fn dca_vlc_enc_quant(&self, pb: &mut PutBitContext, values: &[i32], n: usize, sel: usize, table: usize) {
        for &v in values.iter().take(n) {
            let e = self.static_tables.quant_code(table, sel, v);
            pb.put_bits(i32::from(e[1]), u64::from(e[0]));
        }
    }

    /// `dca_vlc_calc_alloc_bits()`
    fn dca_vlc_calc_alloc_bits(&self, values: &[i32], n: usize, sel: usize) -> u32 {
        let mut sum = 0u32;
        for &v in values.iter().take(n) {
            sum = sum.wrapping_add(u32::from(self.static_tables.alloc_code(sel, v)[1]));
        }
        sum
    }

    /// `dca_vlc_enc_alloc()`
    fn dca_vlc_enc_alloc(&self, pb: &mut PutBitContext, values: &[i32], n: usize, sel: usize) {
        for &v in values.iter().take(n) {
            let e = self.static_tables.alloc_code(sel, v);
            pb.put_bits(i32::from(e[1]), u64::from(e[0]));
        }
    }

    /// `set_best_abits_code()`
    fn set_best_abits_code(&self, abits: &[i32; DCAENC_SUBBANDS], bands: usize) -> (u32, i32) {
        let mut best_sel = 6i32;
        let mut best_bits = (bands * 5) as u32;
        for &a in abits.iter().take(bands) {
            if a > 12 || a == 0 {
                return (best_bits, best_sel);
            }
        }
        for i in 0..DCA_BITALLOC_12_COUNT {
            let t = self.dca_vlc_calc_alloc_bits(abits, bands, i);
            if t < best_bits {
                best_bits = t;
                best_sel = i as i32;
            }
        }
        (best_bits, best_sel)
    }

    /// `accumulate_huff_bit_consumption()`
    fn accumulate_huff_bit_consumption(&self, abits: i32, quantized: &[i32; SUBBAND_SAMPLES], result: &mut [u32; 7]) {
        let id = (abits - 1) as usize;
        for sel in 0..usize::from(QUANT_INDEX_GROUP_SIZE[id]) {
            let bits = self.dca_vlc_calc_quant_bits(quantized, SUBBAND_SAMPLES, sel, id);
            result[sel] = result[sel].wrapping_add(bits);
        }
    }

    /// `set_best_code()`
    fn set_best_code(vlc_bits: &[[u32; 7]; DCA_CODE_BOOKS], clc_bits: &[u32; DCA_CODE_BOOKS], res: &mut [i32; DCA_CODE_BOOKS]) -> u32 {
        let mut best_sel_bits = [0u32; DCA_CODE_BOOKS];
        let mut best_sel_id = [0i32; DCA_CODE_BOOKS];
        let mut bits = 0u32;
        for i in 0..DCA_CODE_BOOKS {
            if vlc_bits[i][0] == 0 {
                res[i] = i32::from(QUANT_INDEX_GROUP_SIZE[i]);
                continue;
            }
            best_sel_bits[i] = vlc_bits[i][0];
            best_sel_id[i] = 0;
            for sel in 0..usize::from(QUANT_INDEX_GROUP_SIZE[i]) {
                if best_sel_bits[i] > vlc_bits[i][sel] && vlc_bits[i][sel] != 0 {
                    best_sel_bits[i] = vlc_bits[i][sel];
                    best_sel_id[i] = sel as i32;
                }
            }
            let t = best_sel_bits[i] + 2;
            if t < clc_bits[i] {
                res[i] = best_sel_id[i];
                bits = bits.wrapping_add(t);
            } else {
                res[i] = i32::from(QUANT_INDEX_GROUP_SIZE[i]);
                bits = bits.wrapping_add(clc_bits[i]);
            }
        }
        bits
    }

    /// `quantize_adpcm_subband()`
    fn quantize_adpcm_subband(&mut self, ch: usize, band: usize) {
        let diff_peak_cb = self.diff_peak_cb[ch][band];
        let abits = self.abits[ch][band] as usize;
        let (nscale, quant) = self.calc_one_scale(diff_peak_cb, abits);
        self.scale_factor[ch][band] = nscale;

        let step_size = self.get_step_size(ch, band);
        let scale = SCALE_FACTOR_QUANT7[nscale as usize] as i32;
        let pred = self.prediction_mode[ch][band] as usize;
        let mut prev_hist = [0i32; 4];
        prev_hist.copy_from_slice(&self.adpcm_history[ch][band][..4]);
        let input = self.subband[ch][band][DCA_ADPCM_COEFFS..DCA_ADPCM_COEFFS + SUBBAND_SAMPLES].to_vec();
        let mut next_hist = [0i32; 4];
        let mut out = [0i32; SUBBAND_SAMPLES];
        let peak = self.cb_to_level[(-diff_peak_cb) as usize];
        dcaadpcm_do_real(
            pred,
            quant,
            scale,
            step_size,
            &prev_hist,
            &input,
            &mut next_hist,
            &mut out,
            SUBBAND_SAMPLES,
            peak,
        );
        self.adpcm_history[ch][band][4..8].copy_from_slice(&next_hist);
        self.quantized[ch][band].copy_from_slice(&out);
    }

    /// `quantize_adpcm()`
    fn quantize_adpcm(&mut self) {
        for ch in 0..self.fullband_channels {
            for band in 0..DCAENC_SUBBANDS {
                if self.prediction_mode[ch][band] >= 0 {
                    self.quantize_adpcm_subband(ch, band);
                }
            }
        }
    }

    /// `quantize_pcm()`
    fn quantize_pcm(&mut self) {
        for ch in 0..self.fullband_channels {
            for band in 0..DCAENC_SUBBANDS {
                if self.prediction_mode[ch][band] == -1 {
                    let q = self.quant[ch][band];
                    for sample in 0..SUBBAND_SAMPLES {
                        let val = quantize_value(self.subband[ch][band][DCA_ADPCM_COEFFS + sample], q);
                        self.quantized[ch][band][sample] = val;
                    }
                }
            }
        }
    }

    /// `init_quantization_noise()`
    fn init_quantization_noise(&mut self, noise: i32, forbid_zero: bool) -> i32 {
        const USED_1ABITS: i32 = 1;
        const USED_26ABITS: i32 = 4;

        let mut ret = USED_26ABITS | USED_1ABITS;

        self.consumed_bits = 132 + 333 * self.fullband_channels as i32;
        self.consumed_bits = self.consumed_bits.wrapping_add(self.consumed_adpcm_bits);
        if self.lfe_channel {
            self.consumed_bits = self.consumed_bits.wrapping_add(72);
        }

        for ch in 0..self.fullband_channels {
            for band in 0..DCAENC_SUBBANDS {
                let snr_cb = self.peak_cb[ch][band] - self.band_masking_cb[band] - noise;
                if snr_cb >= 1312 {
                    self.abits[ch][band] = 26;
                    ret &= !USED_1ABITS;
                } else if snr_cb >= 222 {
                    self.abits[ch][band] = 8 + mul32(snr_cb - 222, 69_000_000);
                    ret &= !(USED_26ABITS | USED_1ABITS);
                } else if snr_cb >= 0 {
                    self.abits[ch][band] = 2 + mul32(snr_cb, 106_000_000);
                    ret &= !(USED_26ABITS | USED_1ABITS);
                } else if forbid_zero || snr_cb >= -140 {
                    self.abits[ch][band] = 1;
                    ret &= !USED_26ABITS;
                } else {
                    self.abits[ch][band] = 0;
                    ret &= !(USED_26ABITS | USED_1ABITS);
                }
            }
            let abits_copy = self.abits[ch];
            let (best_bits, best_sel) = self.set_best_abits_code(&abits_copy, 32);
            self.bit_allocation_sel[ch] = best_sel;
            self.consumed_bits = self.consumed_bits.wrapping_add(best_bits as i32);
        }

        // Recalc scale_factor each time to get bits consumption in case of Huffman coding.
        for ch in 0..self.fullband_channels {
            for band in 0..DCAENC_SUBBANDS {
                if self.prediction_mode[ch][band] == -1 {
                    let abits = self.abits[ch][band] as usize;
                    let (nscale, quant) = self.calc_one_scale(self.peak_cb[ch][band], abits);
                    self.scale_factor[ch][band] = nscale;
                    self.quant[ch][band] = quant;
                }
            }
        }
        self.quantize_adpcm();
        self.quantize_pcm();

        let mut huff_bit_count_accum = [[[0u32; 7]; DCA_CODE_BOOKS]; MAX_CHANNELS];
        let mut clc_bit_count_accum = [[0u32; DCA_CODE_BOOKS]; MAX_CHANNELS];
        let mut bits_counter = 0u32;
        for ch in 0..self.fullband_channels {
            for band in 0..DCAENC_SUBBANDS {
                let abits = self.abits[ch][band];
                if abits != 0 && abits <= DCA_CODE_BOOKS as i32 {
                    let q = self.quantized[ch][band];
                    let acc = &mut huff_bit_count_accum[ch][(abits - 1) as usize];
                    self.accumulate_huff_bit_consumption(abits, &q, acc);
                    let id = (abits - 1) as usize;
                    clc_bit_count_accum[ch][id] = clc_bit_count_accum[ch][id]
                        .wrapping_add(BIT_CONSUMPTION[abits as usize] as u32);
                } else {
                    bits_counter = bits_counter.wrapping_add(BIT_CONSUMPTION[abits as usize] as u32);
                }
            }
        }

        for ch in 0..self.fullband_channels {
            let vlc = huff_bit_count_accum[ch];
            let clc = clc_bit_count_accum[ch];
            let mut res = [0i32; DCA_CODE_BOOKS];
            bits_counter = bits_counter.wrapping_add(Self::set_best_code(&vlc, &clc, &mut res));
            self.quant_index_sel[ch] = res;
        }

        self.consumed_bits = self.consumed_bits.wrapping_add(bits_counter as i32);

        ret
    }

    /// `assign_bits()`
    #[allow(unused_assignments)]
    fn assign_bits(&mut self) {
        const SNR_FUDGE: i32 = 128;
        let mut forbid_zero = 1i32;
        'restart: loop {
            let mut used_abits =
                self.init_quantization_noise(self.worst_quantization_noise, forbid_zero != 0);
            let mut low = self.worst_quantization_noise;
            let mut high = self.worst_quantization_noise;
            if self.consumed_bits > self.frame_bits {
                while self.consumed_bits > self.frame_bits {
                    if used_abits == 1 && forbid_zero != 0 {
                        forbid_zero = 0;
                        continue 'restart;
                    }
                    low = high;
                    high += SNR_FUDGE;
                    used_abits = self.init_quantization_noise(high, forbid_zero != 0);
                }
            } else {
                while self.consumed_bits <= self.frame_bits {
                    high = low;
                    if used_abits == 4 {
                        // out
                        self.worst_quantization_noise = high;
                        if high > self.worst_noise_ever {
                            self.worst_noise_ever = high;
                        }
                        return;
                    }
                    low -= SNR_FUDGE;
                    used_abits = self.init_quantization_noise(low, forbid_zero != 0);
                }
            }

            // Binary search between low and high to see what fits.
            let mut down = SNR_FUDGE >> 1;
            while down > 0 {
                self.init_quantization_noise(high - down, forbid_zero != 0);
                if self.consumed_bits <= self.frame_bits {
                    high -= down;
                }
                down >>= 1;
            }
            self.init_quantization_noise(high, forbid_zero != 0);
            self.worst_quantization_noise = high;
            if high > self.worst_noise_ever {
                self.worst_noise_ever = high;
            }
            return;
        }
    }

    /// `shift_history()`
    fn shift_history(&mut self, input: &[i32]) {
        for k in 0..512 {
            for ch in 0..self.channels {
                let chi = if ch < self.fullband_channels {
                    self.channel_order_tab[ch] as usize
                } else {
                    LFE_INDEX[self.channel_config] as usize
                };
                self.history[ch][k] = input[k * self.channels + chi];
            }
        }
    }

    /// `fill_in_adpcm_bufer()`
    fn fill_in_adpcm_bufer(&mut self) {
        for ch in 0..self.channels {
            for band in 0..DCAENC_SUBBANDS {
                if self.prediction_mode[ch][band] == -1 {
                    let step_size = self.get_step_size(ch, band);
                    let scale = SCALE_FACTOR_QUANT7[self.scale_factor[ch][band] as usize] as i32;
                    let mut out = [0i32; 4];
                    let input = self.quantized[ch][band][12..16].to_vec();
                    let mut hist_out = [0i32; 4];
                    dca_core_dequantize(&mut hist_out, &input, step_size, scale, false, 4);
                    out.copy_from_slice(&hist_out);
                    self.adpcm_history[ch][band][..4].copy_from_slice(&out);
                } else {
                    let tmp = self.adpcm_history[ch][band][4..8].to_vec();
                    self.adpcm_history[ch][band][..4].copy_from_slice(&tmp);
                }
                for i in 0..4 {
                    self.subband[ch][band][i] = self.adpcm_history[ch][band][i] * (1 << 7);
                }
            }
        }
    }

    /// `calc_lfe_scales()`
    fn calc_lfe_scales(&mut self) {
        if self.lfe_channel {
            let (nscale, quant) = self.calc_one_scale(self.lfe_peak_cb, 11);
            self.lfe_scale_factor = nscale;
            self.lfe_quant = quant;
        }
    }

    /// `put_frame_header()`
    fn put_frame_header(&self, pb: &mut PutBitContext) {
        // SYNC
        pb.put_bits(16, 0x7ffe);
        pb.put_bits(16, 0x8001);
        // Frame type: normal
        pb.put_bits(1, 1);
        // Deficit sample count: none
        pb.put_bits(5, 31);
        // CRC is not present
        pb.put_bits(1, 0);
        // Number of PCM sample blocks
        pb.put_bits(7, (SUBBAND_SAMPLES - 1) as u64);
        // Primary frame byte size
        pb.put_bits(14, (self.frame_size - 1) as u64);
        // Audio channel arrangement
        pb.put_bits(6, self.channel_config as u64);
        // Core audio sampling frequency
        pb.put_bits(4, u64::from(BITSTREAM_SFREQ[self.samplerate_index]));
        // Transmission bit rate
        pb.put_bits(5, self.bitrate_index as u64);
        // Embedded down mix: disabled
        pb.put_bits(1, 0);
        // Embedded dynamic range flag: not present
        pb.put_bits(1, 0);
        // Embedded time stamp flag: not present
        pb.put_bits(1, 0);
        // Auxiliary data flag: not present
        pb.put_bits(1, 0);
        // HDCD source: no
        pb.put_bits(1, 0);
        // Extension audio ID: N/A
        pb.put_bits(3, 0);
        // Extended audio data: not present
        pb.put_bits(1, 0);
        // Audio sync word insertion flag: after each sub-frame
        pb.put_bits(1, 0);
        // Low frequency effects flag: not present or 64x subsampling
        pb.put_bits(2, if self.lfe_channel { 2 } else { 0 });
        // Predictor history switch flag: on
        pb.put_bits(1, 1);
        // No CRC
        // Multirate interpolator switch: non-perfect reconstruction
        pb.put_bits(1, 0);
        // Encoder software revision: 7
        pb.put_bits(4, 7);
        // Copy history: 0
        pb.put_bits(2, 0);
        // Source PCM resolution: 16 bits, not DTS ES
        pb.put_bits(3, 0);
        // Front sum/difference coding: no
        pb.put_bits(1, 0);
        // Surrounds sum/difference coding: no
        pb.put_bits(1, 0);
        // Dialog normalization: 0 dB
        pb.put_bits(4, 0);
    }

    /// `put_primary_audio_header()`
    fn put_primary_audio_header(&self, pb: &mut PutBitContext) {
        // Number of subframes
        pb.put_bits(4, (SUBFRAMES - 1) as u64);
        // Number of primary audio channels
        pb.put_bits(3, (self.fullband_channels - 1) as u64);
        // Subband activity count
        for _ in 0..self.fullband_channels {
            pb.put_bits(5, (DCAENC_SUBBANDS - 2) as u64);
        }
        // High frequency VQ start subband
        for _ in 0..self.fullband_channels {
            pb.put_bits(5, (DCAENC_SUBBANDS - 1) as u64);
        }
        // Joint intensity coding index: 0, 0
        for _ in 0..self.fullband_channels {
            pb.put_bits(3, 0);
        }
        // Transient mode codebook: A4, A4 (arbitrary)
        for _ in 0..self.fullband_channels {
            pb.put_bits(2, 0);
        }
        // Scale factor code book: 7 bit linear, 7-bit sqrt table (for each channel)
        for _ in 0..self.fullband_channels {
            pb.put_bits(3, 6);
        }
        // Bit allocation quantizer select: linear 5-bit
        for ch in 0..self.fullband_channels {
            pb.put_bits(3, self.bit_allocation_sel[ch] as u64);
        }
        // Quantization index codebook select
        for i in 0..DCA_CODE_BOOKS {
            for ch in 0..self.fullband_channels {
                pb.put_bits(i32::from(QUANT_INDEX_SEL_NBITS[i]), self.quant_index_sel[ch][i] as u64);
            }
        }
        // Scale factor adjustment index: transmitted in case of Huffman coding
        for i in 0..DCA_CODE_BOOKS {
            for ch in 0..self.fullband_channels {
                if self.quant_index_sel[ch][i] < i32::from(QUANT_INDEX_GROUP_SIZE[i]) {
                    pb.put_bits(2, 0);
                }
            }
        }
    }

    /// `put_subframe_samples()`
    fn put_subframe_samples(&self, pb: &mut PutBitContext, ss: usize, band: usize, ch: usize) {
        let abits = self.abits[ch][band];
        if abits > 0 && abits <= DCA_CODE_BOOKS as i32 {
            let sel = self.quant_index_sel[ch][(abits - 1) as usize] as usize;
            if sel < usize::from(QUANT_INDEX_GROUP_SIZE[(abits - 1) as usize]) {
                let q = self.quantized[ch][band];
                let start = ss * 8;
                self.dca_vlc_enc_quant(pb, &q[start..start + 8], 8, sel, (abits - 1) as usize);
                return;
            }
            if abits <= 7 {
                for i in (0..8).step_by(4) {
                    let mut sum: i32 = 0;
                    for j in (0..4).rev() {
                        sum = sum.wrapping_mul(QUANT_LEVELS[abits as usize] as i32);
                        sum = sum.wrapping_add(self.quantized[ch][band][ss * 8 + i + j]);
                        sum = sum.wrapping_add((QUANT_LEVELS[abits as usize] as i32 - 1) / 2);
                    }
                    pb.put_bits(BIT_CONSUMPTION[abits as usize] / 4, sum as u32 as u64);
                }
                return;
            }
        }
        for i in 0..8 {
            let bits = BIT_CONSUMPTION[abits as usize] / 16;
            put_sbits(pb, bits, self.quantized[ch][band][ss * 8 + i]);
        }
    }

    /// `put_subframe()`
    fn put_subframe(&self, pb: &mut PutBitContext) {
        // Subsubframes count
        pb.put_bits(2, (SUBSUBFRAMES - 1) as u64);
        // Partial subsubframe sample count: dummy
        pb.put_bits(3, 0);
        // Prediction mode
        for ch in 0..self.fullband_channels {
            for band in 0..DCAENC_SUBBANDS {
                pb.put_bits(1, u64::from(self.prediction_mode[ch][band] != -1));
            }
        }
        // Prediction VQ address
        for ch in 0..self.fullband_channels {
            for band in 0..DCAENC_SUBBANDS {
                if self.prediction_mode[ch][band] >= 0 {
                    pb.put_bits(12, self.prediction_mode[ch][band] as u64);
                }
            }
        }
        // Bit allocation index
        for ch in 0..self.fullband_channels {
            if self.bit_allocation_sel[ch] == 6 {
                for band in 0..DCAENC_SUBBANDS {
                    pb.put_bits(5, self.abits[ch][band] as u64);
                }
            } else {
                let abits = self.abits[ch];
                let sel = self.bit_allocation_sel[ch] as usize;
                self.dca_vlc_enc_alloc(pb, &abits, DCAENC_SUBBANDS, sel);
            }
        }
        if SUBSUBFRAMES > 1 {
            // Transition mode: none for each channel and subband
            for ch in 0..self.fullband_channels {
                for band in 0..DCAENC_SUBBANDS {
                    if self.abits[ch][band] != 0 {
                        pb.put_bits(1, 0);
                    }
                }
            }
        }
        // Scale factors
        for ch in 0..self.fullband_channels {
            for band in 0..DCAENC_SUBBANDS {
                if self.abits[ch][band] != 0 {
                    pb.put_bits(7, self.scale_factor[ch][band] as u64);
                }
            }
        }
        // LFE data
        if self.lfe_channel {
            for i in 0..DCA_LFE_SAMPLES {
                pb.put_bits(8, (quantize_value(self.downsampled_lfe[i], self.lfe_quant) & 0xff) as u32 as u64);
            }
            pb.put_bits(8, self.lfe_scale_factor as u64);
        }
        // Audio data (subsubframes)
        for ss in 0..SUBSUBFRAMES {
            for ch in 0..self.fullband_channels {
                for band in 0..DCAENC_SUBBANDS {
                    if self.abits[ch][band] != 0 {
                        self.put_subframe_samples(pb, ss, band, ch);
                    }
                }
            }
        }
        // DSYNC
        pb.put_bits(16, 0xffff);
    }

    /// `encode_frame()`
    fn encode_frame(&mut self, input: &[i32]) -> Result<Vec<u8>, i32> {
        self.subband_transform(input);
        if self.lfe_channel {
            self.lfe_downsample(input);
        }
        self.calc_masking(input);
        if self.adpcm_mode {
            self.adpcm_analysis();
        }
        self.find_peaks();
        self.assign_bits();
        self.calc_lfe_scales();
        self.shift_history(input);

        self.fill_in_adpcm_bufer();

        let mut pb = PutBitContext::with_capacity(self.frame_size as usize);
        self.put_frame_header(&mut pb);
        self.put_primary_audio_header(&mut pb);
        for _ in 0..SUBFRAMES {
            self.put_subframe(&mut pb);
        }
        pb.flush_put_bits();
        let mut out = pb.output().to_vec();
        let fs = self.frame_size as usize;
        if out.len() > fs {
            return Err(AVERROR_INVALIDDATA);
        }
        out.resize(fs, 0);
        Ok(out)
    }
}

impl Default for DcaEncoder {
    fn default() -> Self {
        Self::new()
    }
}

fn put_sbits(pb: &mut PutBitContext, n: i32, value: i32) {
    if n <= 0 || n >= 32 {
        pb.put_bits(n.max(0), value as u32 as u64);
    } else {
        let mask = (1u32 << n) - 1;
        pb.put_bits(n, u64::from((value as u32) & mask));
    }
}

impl Encoder for DcaEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.opened = true;
        self.flushed = false;
        self.last_audio_frame = false;
        self.queue.clear();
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
                if self.last_audio_frame {
                    return Err(AVERROR_EINVAL);
                }
                let n = f.nb_samples;
                if n < 0 || n as usize > 32 * SUBBAND_SAMPLES {
                    return Err(AVERROR_EINVAL);
                }
                let channels = self.channels;
                let mut samples = vec![0i32; 32 * SUBBAND_SAMPLES * channels];
                let plane = f.plane(0);
                let nsamples = n as usize;
                for i in 0..nsamples {
                    for ch in 0..channels {
                        let off = (i * channels + ch) * 4;
                        let v = if off + 4 <= plane.len() {
                            i32::from_le_bytes([plane[off], plane[off + 1], plane[off + 2], plane[off + 3]])
                        } else {
                            0
                        };
                        samples[i * channels + ch] = v;
                    }
                }
                let out = self.encode_frame(&samples)?;
                self.queue.push_back(AVPacket::new(&out));
                if nsamples < 32 * SUBBAND_SAMPLES {
                    self.last_audio_frame = true;
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DTS
    }

    fn name(&self) -> &'static str {
        "dca"
    }
}
