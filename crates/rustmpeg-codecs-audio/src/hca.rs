//! CRI HCA decoder - literal port of `libavcodec/hcadec.c` and
//! `libavcodec/hca_data.h` (FFmpeg release/9.1).
//!
//! HCA is a 128-band MDCT codec. Each frame carries 1024 samples per channel
//! (8 x 128-sample subframes). The transform is FFmpeg's
//! `AV_TX_FLOAT_MDCT` inverse of length 128 with scale 1/8, reused from
//! [`crate::aac::TxMdct`] (the generic C split-radix codelet path), followed
//! by the literal `vector_fmul_window` overlap-add.
//!
//! Supported: 16/20/24-bit headers, `comp` and `dec` chunks, cipher type 0
//! (identity) and 56 (key cipher), ATH type 0/1, HFR reconstruction and
//! intensity stereo, 1..=16 channels, optional in-band `HCA\0` header packet.
//!
//! Deliberate limits: like upstream this is a FLTP-only decoder; the
//! CRC-16 check is only performed when `set_err_recognition(AV_EF_CRCCHECK)`
//! is enabled (the trait API has no err_recognition field, so the default is
//! off, matching the upstream default).

use crate::aac::TxMdct;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HCA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::crc::{av_crc_with, AvCrcId};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_FLTP};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AV_EF_CRCCHECK`.
const AV_EF_CRCCHECK: i32 = 1 << 0;

const HCA_MASK: u32 = 0x7f7f_7f7f;
const MAX_CHANNELS: usize = 16;

const MAX_BITS_TABLE: [u8; 16] = [
    0, 2, 3, 3, 4, 4, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12,
];

const QUANT_SPECTRUM_BITS: [u8; 128] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 2, 2, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
];

const QUANT_SPECTRUM_VALUE: [i8; 128] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 1, -1, -1, 2, -2, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, -1, 2, -2, 3, -3, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 1, -1, -1, 2, 2, -2, -2, 3, 3, -3, -3, 4, -4,
    0, 0, 1, 1, -1, -1, 2, 2, -2, -2, 3, -3, 4, -4, 5, -5,
    0, 0, 1, 1, -1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6,
    0, 0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7,
];

const SCALE_TABLE: [u8; 59] = [
    15, 14, 14, 14, 14, 14, 14, 13, 13, 13, 13, 13, 13, 12, 12, 12,
    12, 12, 12, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10,
    9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 7, 6, 6, 5,
    4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1,
];

const WINDOW: [f32; 128] = [0.000690534, 0.00197623, 0.00367386, 0.00572424, 0.0080967, 0.0107732, 0.0137425, 0.0169979, 0.0205353, 0.0243529, 0.0284505, 0.0328291, 0.0374906, 0.0424379, 0.0476744, 0.0532043, 0.0590321, 0.0651629, 0.071602, 0.0783552, 0.0854285, 0.092828, 0.10056, 0.108631, 0.117048, 0.125817, 0.134944, 0.144437, 0.1543, 0.164539, 0.175161, 0.186169, 0.197569, 0.209363, 0.221555, 0.234145, 0.247136, 0.260526, 0.274313, 0.288493, 0.303062, 0.318012, 0.333333, 0.349015, 0.365044, 0.381403, 0.398073, 0.415034, 0.43226, 0.449725, 0.4674, 0.485251, 0.503245, 0.521344, 0.539509, 0.557698, 0.575869, 0.593978, 0.611981, 0.629831, 0.647486, 0.6649, 0.682031, 0.698838, 0.71528, 0.731323, 0.746932, 0.762077, 0.776732, 0.790873, 0.804481, 0.817542, 0.830044, 0.84198, 0.853347, 0.864144, 0.874375, 0.884046, 0.893167, 0.901749, 0.909806, 0.917354, 0.924409, 0.93099, 0.937117, 0.942809, 0.948087, 0.952971, 0.957482, 0.961641, 0.965467, 0.968981, 0.972202, 0.975148, 0.977838, 0.980289, 0.982518, 0.98454, 0.986371, 0.988024, 0.989514, 0.990853, 0.992053, 0.993126, 0.994082, 0.994931, 0.995682, 0.996344, 0.996926, 0.997433, 0.997875, 0.998256, 0.998584, 0.998863, 0.999099, 0.999297, 0.999461, 0.999595, 0.999703, 0.999789, 0.999856, 0.999906, 0.999942, 0.999967, 0.999984, 0.999993, 0.999998, 1.0, ];

const INTENSITY_RATIO_TABLE: [f32; 16] = [2.0, 1.85714, 1.71429, 1.57143, 1.42857, 1.28571, 1.14286, 1.0, 0.857143, 0.714286, 0.571429, 0.428571, 0.285714, 0.142857, 0.0, 0.0, ];

const SCALE_CONVERSION_TABLE: [f32; 128] = [0.0, 0.0, 1.87066e-08, 2.49253e-08, 3.32113e-08, 4.42518e-08, 5.89626e-08, 7.85637e-08, 1.04681e-07, 1.3948e-07, 1.85848e-07, 2.4763e-07, 3.2995e-07, 4.39636e-07, 5.85785e-07, 7.80519e-07, 1.03999e-06, 1.38572e-06, 1.84637e-06, 2.46017e-06, 3.27801e-06, 4.36772e-06, 5.8197e-06, 7.75435e-06, 1.03321e-05, 1.37669e-05, 1.83435e-05, 2.44414e-05, 3.25665e-05, 4.33927e-05, 5.78179e-05, 7.70384e-05, 0.000102648, 0.000136772, 0.00018224, 0.000242822, 0.000323544, 0.000431101, 0.000574413, 0.000765366, 0.0010198, 0.00135881, 0.00181053, 0.0024124, 0.00321437, 0.00428293, 0.00570671, 0.00760381, 0.0101316, 0.0134996, 0.0179873, 0.0239669, 0.0319343, 0.0425503, 0.0566954, 0.0755428, 0.100656, 0.134117, 0.178702, 0.238108, 0.317263, 0.422731, 0.563261, 0.750507, 1.0, 1.33243, 1.77538, 2.36557, 3.15196, 4.19978, 5.59592, 7.45618, 9.93486, 13.2375, 17.6381, 23.5016, 31.3143, 41.7242, 55.5947, 74.0762, 98.7015, 131.513, 175.232, 233.485, 311.103, 414.524, 552.326, 735.937, 980.586, 1306.56, 1740.91, 2319.64, 3090.77, 4118.24, 5487.28, 7311.43, 9741.98, 12980.5, 17295.7, 23045.3, 30706.4, 40914.2, 54515.4, 72638.0, 96785.3, 128960.0, 171830.0, 228952.0, 305064.0, 406477.0, 541603.0, 721649.0, 961548.0, 1.2812e+06, 1.70711e+06, 2.27461e+06, 3.03076e+06, 4.03829e+06, 5.38075e+06, 7.16948e+06, 9.55285e+06, 1.27285e+07, 1.69599e+07, 2.25979e+07, 3.01102e+07, 4.01198e+07, 5.3457e+07, 0.0, ];

const SCALE_CONV_BIAS: i32 = 64;


const DEQUANTIZER_SCALING_TABLE: [f32; 64] = [1.58838e-07, 2.11641e-07, 2.81998e-07, 3.75743e-07, 5.00652e-07, 6.67085e-07, 8.88846e-07, 1.18433e-06, 1.57804e-06, 2.10263e-06, 2.80161e-06, 3.73296e-06, 4.97391e-06, 6.6274e-06, 8.83057e-06, 1.17661e-05, 1.56776e-05, 2.08893e-05, 2.78336e-05, 3.70864e-05, 4.94151e-05, 6.58423e-05, 8.77305e-05, 0.000116895, 0.000155755, 0.000207533, 0.000276523, 0.000368448, 0.000490933, 0.000654135, 0.00087159, 0.00116134, 0.0015474, 0.00206181, 0.00274722, 0.00366048, 0.00487735, 0.00649874, 0.00865913, 0.0115377, 0.0153732, 0.0204838, 0.0272932, 0.0363664, 0.0484558, 0.0645641, 0.0860272, 0.114626, 0.152731, 0.203503, 0.271155, 0.361295, 0.481401, 0.641435, 0.854669, 1.13879, 1.51736, 2.02178, 2.69388, 3.58942, 4.78266, 6.37257, 8.49102, 11.3137, ];

const QUANT_STEP_SIZE: [f32; 16] = [0.0, 0.666667, 0.4, 0.285714, 0.222222, 0.181818, 0.153846, 0.133333, 0.0645161, 0.031746, 0.015748, 0.00784314, 0.00391389, 0.00195503, 0.00097704, 0.000488401, ];

const ATH_BASE_CURVE: [u8; 656] = [
    0x78, 0x5F, 0x56, 0x51, 0x4E, 0x4C, 0x4B, 0x49, 0x48, 0x48, 0x47, 0x46, 0x46, 0x45, 0x45, 0x45,
    0x44, 0x44, 0x44, 0x44, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42,
    0x42, 0x42, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x40, 0x40, 0x40, 0x40,
    0x40, 0x40, 0x40, 0x40, 0x40, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F,
    0x3F, 0x3F, 0x3F, 0x3E, 0x3E, 0x3E, 0x3E, 0x3E, 0x3E, 0x3D, 0x3D, 0x3D, 0x3D, 0x3D, 0x3D, 0x3D,
    0x3C, 0x3C, 0x3C, 0x3C, 0x3C, 0x3C, 0x3C, 0x3C, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B,
    0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B,
    0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3B, 0x3C, 0x3C, 0x3C, 0x3C, 0x3C, 0x3C, 0x3C, 0x3C,
    0x3D, 0x3D, 0x3D, 0x3D, 0x3D, 0x3D, 0x3D, 0x3D, 0x3E, 0x3E, 0x3E, 0x3E, 0x3E, 0x3E, 0x3E, 0x3F,
    0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F,
    0x3F, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41,
    0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41,
    0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42,
    0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x43, 0x43, 0x43,
    0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x43, 0x44, 0x44,
    0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x45, 0x45, 0x45, 0x45,
    0x45, 0x45, 0x45, 0x45, 0x45, 0x45, 0x45, 0x45, 0x46, 0x46, 0x46, 0x46, 0x46, 0x46, 0x46, 0x46,
    0x46, 0x46, 0x47, 0x47, 0x47, 0x47, 0x47, 0x47, 0x47, 0x47, 0x47, 0x47, 0x48, 0x48, 0x48, 0x48,
    0x48, 0x48, 0x48, 0x48, 0x49, 0x49, 0x49, 0x49, 0x49, 0x49, 0x49, 0x49, 0x4A, 0x4A, 0x4A, 0x4A,
    0x4A, 0x4A, 0x4A, 0x4A, 0x4B, 0x4B, 0x4B, 0x4B, 0x4B, 0x4B, 0x4B, 0x4C, 0x4C, 0x4C, 0x4C, 0x4C,
    0x4C, 0x4D, 0x4D, 0x4D, 0x4D, 0x4D, 0x4D, 0x4E, 0x4E, 0x4E, 0x4E, 0x4E, 0x4E, 0x4F, 0x4F, 0x4F,
    0x4F, 0x4F, 0x4F, 0x50, 0x50, 0x50, 0x50, 0x50, 0x51, 0x51, 0x51, 0x51, 0x51, 0x52, 0x52, 0x52,
    0x52, 0x52, 0x53, 0x53, 0x53, 0x53, 0x54, 0x54, 0x54, 0x54, 0x54, 0x55, 0x55, 0x55, 0x55, 0x56,
    0x56, 0x56, 0x56, 0x57, 0x57, 0x57, 0x57, 0x57, 0x58, 0x58, 0x58, 0x59, 0x59, 0x59, 0x59, 0x5A,
    0x5A, 0x5A, 0x5A, 0x5B, 0x5B, 0x5B, 0x5B, 0x5C, 0x5C, 0x5C, 0x5D, 0x5D, 0x5D, 0x5D, 0x5E, 0x5E,
    0x5E, 0x5F, 0x5F, 0x5F, 0x60, 0x60, 0x60, 0x61, 0x61, 0x61, 0x61, 0x62, 0x62, 0x62, 0x63, 0x63,
    0x63, 0x64, 0x64, 0x64, 0x65, 0x65, 0x66, 0x66, 0x66, 0x67, 0x67, 0x67, 0x68, 0x68, 0x68, 0x69,
    0x69, 0x6A, 0x6A, 0x6A, 0x6B, 0x6B, 0x6B, 0x6C, 0x6C, 0x6D, 0x6D, 0x6D, 0x6E, 0x6E, 0x6F, 0x6F,
    0x70, 0x70, 0x70, 0x71, 0x71, 0x72, 0x72, 0x73, 0x73, 0x73, 0x74, 0x74, 0x75, 0x75, 0x76, 0x76,
    0x77, 0x77, 0x78, 0x78, 0x78, 0x79, 0x79, 0x7A, 0x7A, 0x7B, 0x7B, 0x7C, 0x7C, 0x7D, 0x7D, 0x7E,
    0x7E, 0x7F, 0x7F, 0x80, 0x80, 0x81, 0x81, 0x82, 0x83, 0x83, 0x84, 0x84, 0x85, 0x85, 0x86, 0x86,
    0x87, 0x88, 0x88, 0x89, 0x89, 0x8A, 0x8A, 0x8B, 0x8C, 0x8C, 0x8D, 0x8D, 0x8E, 0x8F, 0x8F, 0x90,
    0x90, 0x91, 0x92, 0x92, 0x93, 0x94, 0x94, 0x95, 0x95, 0x96, 0x97, 0x97, 0x98, 0x99, 0x99, 0x9A,
    0x9B, 0x9B, 0x9C, 0x9D, 0x9D, 0x9E, 0x9F, 0xA0, 0xA0, 0xA1, 0xA2, 0xA2, 0xA3, 0xA4, 0xA5, 0xA5,
    0xA6, 0xA7, 0xA7, 0xA8, 0xA9, 0xAA, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAE, 0xAF, 0xB0, 0xB1, 0xB1,
    0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF,
    0xC0, 0xC1, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD,
    0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xDB, 0xDC, 0xDD,
    0xDE, 0xDF, 0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xEB, 0xED, 0xEE,
    0xEF, 0xF0, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF7, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFF, 0xFF,
];


/// `av_clip_intp2(a, p)`.
#[inline]
fn av_clip_intp2(a: i32, p: u32) -> i32 {
    let max = (1i32 << p) - 1;
    let min = -(1i32 << p);
    if a > max {
        max
    } else if a < min {
        min
    } else {
        a
    }
}

/// `av_clip_uintp2(a, p)`.
#[inline]
fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    let mask = (1i32 << p) - 1;
    if a & !mask != 0 {
        ((!a) >> 31) & mask
    } else {
        a
    }
}

/// `ChannelContext` from `hcadec.c`.
struct ChannelContext {
    base: [f32; 128],
    factors: [f32; 128],
    imdct_in: [f32; 128],
    imdct_out: [f32; 128],
    imdct_prev: [f32; 128],
    scale_factors: [i8; 128],
    scale: [u8; 128],
    intensity: [i8; 8],
    /// C: `int8_t *hfr_scale` = `&scale_factors[base_band_count + stereo_band_count]`.
    hfr_scale_offset: usize,
    count: usize,
    chan_type: i32,
}

impl ChannelContext {
    fn new() -> Self {
        Self {
            base: [0.0; 128],
            factors: [0.0; 128],
            imdct_in: [0.0; 128],
            imdct_out: [0.0; 128],
            imdct_prev: [0.0; 128],
            scale_factors: [0; 128],
            scale: [0; 128],
            intensity: [0; 8],
            hfr_scale_offset: 0,
            count: 0,
            chan_type: 0,
        }
    }

    /// `ch->hfr_scale[i]` (int8_t read of `scale_factors[base + stereo + i]`).
    #[inline]
    fn hfr_scale(&self, i: usize) -> i32 {
        self.scale_factors
            .get(self.hfr_scale_offset + i)
            .copied()
            .unwrap_or(0) as i32
    }
}

/// `HCAContext` from `hcadec.c` (fields zeroed by `init_flush`).
struct HcaContext {
    ch: Vec<ChannelContext>,
    ath: [u8; 128],
    cipher: [u8; 256],
    key: u64,
    subkey: u16,
    ath_type: i32,
    ciph_type: i32,
    hfr_group_count: u32,
    track_count: u8,
    channel_config: u8,
    total_band_count: u8,
    base_band_count: u8,
    stereo_band_count: u8,
    bands_per_hfr_group: u8,
    /// C: `crc_table != NULL` (set last by `init_hca` to signal completion).
    crc_ready: bool,
}

impl HcaContext {
    fn new() -> Self {
        Self {
            ch: (0..MAX_CHANNELS).map(|_| ChannelContext::new()).collect(),
            ath: [0; 128],
            cipher: [0; 256],
            key: 0,
            subkey: 0,
            ath_type: 0,
            ciph_type: 0,
            hfr_group_count: 0,
            track_count: 0,
            channel_config: 0,
            total_band_count: 0,
            base_band_count: 0,
            stereo_band_count: 0,
            bands_per_hfr_group: 0,
            crc_ready: false,
        }
    }

    /// `init_flush()`: `memset(c, 0, offsetof(HCAContext, tx_fn))`.
    fn init_flush(&mut self) {
        for ch in &mut self.ch {
            ch.base = [0.0; 128];
            ch.factors = [0.0; 128];
            ch.imdct_in = [0.0; 128];
            ch.imdct_out = [0.0; 128];
            ch.imdct_prev = [0.0; 128];
            ch.scale_factors = [0; 128];
            ch.scale = [0; 128];
            ch.intensity = [0; 8];
            ch.hfr_scale_offset = 0;
            ch.count = 0;
            ch.chan_type = 0;
        }
        self.ath = [0; 128];
        self.cipher = [0; 256];
        self.key = 0;
        self.subkey = 0;
        self.ath_type = 0;
        self.ciph_type = 0;
        self.hfr_group_count = 0;
        self.track_count = 0;
        self.channel_config = 0;
        self.total_band_count = 0;
        self.base_band_count = 0;
        self.stereo_band_count = 0;
        self.bands_per_hfr_group = 0;
        self.crc_ready = false;
    }

    /// `decode_flush()`.
    fn decode_flush(&mut self) {
        for ch in &mut self.ch {
            ch.imdct_prev = [0.0; 128];
        }
    }
}

/// `bytestream2` reader used by `init_hca` (zero fill past end, no panics).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn byte(&mut self) -> u8 {
        if self.pos >= self.data.len() {
            return 0;
        }
        let v = self.data[self.pos];
        self.pos += 1;
        v
    }

    fn peek_byte(&self) -> u8 {
        self.data.get(self.pos).copied().unwrap_or(0)
    }

    fn be16(&mut self) -> u16 {
        let a = self.byte() as u16;
        let b = self.byte() as u16;
        (a << 8) | b
    }

    fn be32(&mut self) -> u32 {
        let a = self.byte() as u32;
        let b = self.byte() as u32;
        let c = self.byte() as u32;
        let d = self.byte() as u32;
        (a << 24) | (b << 16) | (c << 8) | d
    }

    fn be64(&mut self) -> u64 {
        let hi = self.be32() as u64;
        let lo = self.be32() as u64;
        (hi << 32) | lo
    }

    /// `bytestream2_skip()` (checked: clamps at the end).
    fn skip(&mut self, n: usize) {
        self.pos = self
            .pos
            .saturating_add(n)
            .min(self.data.len());
    }

    /// `bytestream2_skipu()` (unchecked: may move past the end, reads then 0).
    fn skipu(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n);
    }
}

fn cipher_init56_create_table(r: &mut [u8; 16], key: u8) {
    let mul = i32::from(((key & 1) << 3) | 5);
    let add = i32::from((key & 0x0E) | 1);
    let mut key = i32::from(key >> 4);
    for v in r.iter_mut() {
        key = (key * mul + add) & 0xF;
        *v = key as u8;
    }
}

fn cipher_init56(cipher: &mut [u8; 256], keycode: u64) {
    // keycode = keycode - 1
    let mut keycode = if keycode != 0 { keycode - 1 } else { 0 };

    // init keycode table
    let mut kc = [0u8; 8];
    for v in kc.iter_mut().take(7) {
        *v = (keycode & 0xFF) as u8;
        keycode >>= 8;
    }

    // init seed table
    let seed: [u8; 16] = [
        kc[1],
        kc[1] ^ kc[6],
        kc[2] ^ kc[3],
        kc[2],
        kc[2] ^ kc[1],
        kc[3] ^ kc[4],
        kc[3],
        kc[3] ^ kc[2],
        kc[4] ^ kc[5],
        kc[4],
        kc[4] ^ kc[3],
        kc[5] ^ kc[6],
        kc[5],
        kc[5] ^ kc[4],
        kc[6] ^ kc[1],
        kc[6],
    ];

    // init base table
    let mut base = [0u8; 256];
    let mut base_r = [0u8; 16];
    cipher_init56_create_table(&mut base_r, kc[0]);
    for r in 0..16 {
        let mut base_c = [0u8; 16];
        cipher_init56_create_table(&mut base_c, seed[r]);
        let nb = base_r[r] << 4;
        for c in 0..16 {
            base[r * 16 + c] = nb | base_c[c];
        }
    }

    // final shuffle table
    let mut x: u32 = 0;
    let mut pos: usize = 1;
    for _ in 0..256 {
        x = (x + 17) & 0xFF;
        let v = base[x as usize];
        if v != 0 && v != 0xFF {
            if pos < 256 {
                cipher[pos] = v;
            }
            pos += 1;
        }
    }
    cipher[0] = 0;
    cipher[0xFF] = 0xFF;
}

fn cipher_init(cipher: &mut [u8; 256], ctype: i32, keycode: u64, subkey: u16) {
    match ctype {
        56 => {
            if keycode != 0 {
                let mut keycode = keycode;
                if subkey != 0 {
                    let mul = (u64::from(subkey) << 16) | u64::from((!subkey).wrapping_add(2));
                    keycode = keycode.wrapping_mul(mul);
                }
                cipher_init56(cipher, keycode);
            }
        }
        0 => {
            for (i, v) in cipher.iter_mut().enumerate() {
                *v = i as u8;
            }
        }
        _ => {}
    }
}

fn ath_init1(ath: &mut [u8; 128], sample_rate: u32) {
    let mut acc: u32 = 0;
    for i in 0..128 {
        acc = acc.wrapping_add(sample_rate);
        let index = acc >> 13;
        if index >= 654 {
            for v in ath[i..].iter_mut() {
                *v = 0xFF;
            }
            break;
        }
        ath[i] = ATH_BASE_CURVE[index as usize];
    }
}

fn ath_init(ath: &mut [u8; 128], atype: i32, sample_rate: i32) -> Result<(), i32> {
    match atype {
        0 => {}
        1 => ath_init1(ath, sample_rate as u32),
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(())
}

#[inline]
fn ceil2(a: u32, b: u32) -> u32 {
    if b > 0 {
        a / b + u32::from(a % b != 0)
    } else {
        0
    }
}

/// `init_hca()`: parse the HCA header/extradata.
fn init_hca(c: &mut HcaContext, nb_channels: usize, sample_rate: i32, extradata: &[u8]) -> Result<(), i32> {
    c.init_flush();

    if extradata.len() < 36 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut gb = ByteReader::new(extradata);

    gb.skipu(4);
    let version = gb.be16();
    gb.skipu(2);

    c.ath_type = i32::from(if version >= 0x200 { 0 } else { 1 });

    if (gb.be32() & HCA_MASK) != u32::from_be_bytes(*b"fmt\0") {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skipu(4);
    gb.skipu(4);
    gb.skipu(4);

    let chunk = gb.be32() & HCA_MASK;
    if chunk == u32::from_be_bytes(*b"comp") {
        gb.skipu(2);
        gb.skipu(1);
        gb.skipu(1);
        c.track_count = gb.byte();
        c.channel_config = gb.byte();
        c.total_band_count = gb.byte();
        c.base_band_count = gb.byte();
        c.stereo_band_count = gb.byte();
        c.bands_per_hfr_group = gb.byte();
        gb.skipu(2);
    } else if chunk == u32::from_be_bytes(*b"dec\0") {
        gb.skipu(2);
        gb.skipu(1);
        gb.skipu(1);
        c.total_band_count = gb.byte().wrapping_add(1);
        c.base_band_count = gb.byte().wrapping_add(1);
        c.track_count = gb.peek_byte() >> 4;
        c.channel_config = gb.byte() & 0xF;
        if gb.byte() == 0 {
            c.base_band_count = c.total_band_count;
        }
        c.stereo_band_count = c.total_band_count.wrapping_sub(c.base_band_count);
        c.bands_per_hfr_group = 0;
    } else {
        return Err(AVERROR_INVALIDDATA);
    }

    if usize::from(c.total_band_count) > 128 {
        return Err(AVERROR_INVALIDDATA);
    }

    while gb.bytes_left() >= 4 {
        let chunk = gb.be32() & HCA_MASK;
        if chunk == u32::from_be_bytes(*b"vbr\0") {
            gb.skip(2 + 2);
        } else if chunk == u32::from_be_bytes(*b"ath\0") {
            c.ath_type = i32::from(gb.be16());
        } else if chunk == u32::from_be_bytes(*b"rva\0") {
            gb.skip(4);
        } else if chunk == u32::from_be_bytes(*b"comm") {
            let skip = usize::from(gb.byte()) * 8;
            gb.skip(skip);
        } else if chunk == u32::from_be_bytes(*b"ciph") {
            c.ciph_type = i32::from(gb.be16());
        } else if chunk == u32::from_be_bytes(*b"loop") {
            gb.skip(4 + 4 + 2 + 2);
        } else if chunk == u32::from_be_bytes(*b"pad\0") {
            break;
        } else {
            break;
        }
    }

    if gb.bytes_left() >= 10 {
        let skip = gb.bytes_left() - 10;
        gb.skipu(skip);
        c.key = gb.be64();
        c.subkey = gb.be16();
    }

    cipher_init(&mut c.cipher, c.ciph_type, c.key, c.subkey);

    ath_init(&mut c.ath, c.ath_type, sample_rate)?;

    if c.track_count == 0 {
        c.track_count = 1;
    }

    let mut r = [0i8; 16];
    let b = (nb_channels / usize::from(c.track_count)) as u32;
    if c.stereo_band_count != 0 && b > 1 {
        let b_usize = b as usize;
        for i in 0..usize::from(c.track_count) {
            let x = i * b_usize;
            match b {
                2 | 3 => {
                    if x + 1 < r.len() {
                        r[x] = 1;
                        r[x + 1] = 2;
                    }
                }
                4 => {
                    if x + 1 < r.len() {
                        r[x] = 1;
                        r[x + 1] = 2;
                    }
                    if c.channel_config == 0 && x + 3 < r.len() {
                        r[x + 2] = 1;
                        r[x + 3] = 2;
                    }
                }
                5 => {
                    if x + 1 < r.len() {
                        r[x] = 1;
                        r[x + 1] = 2;
                    }
                    if c.channel_config <= 2 && x + 4 < r.len() {
                        r[x + 3] = 1;
                        r[x + 4] = 2;
                    }
                }
                6 | 7 => {
                    if x + 5 < r.len() {
                        r[x] = 1;
                        r[x + 1] = 2;
                        r[x + 4] = 1;
                        r[x + 5] = 2;
                    }
                }
                8 => {
                    if x + 7 < r.len() {
                        r[x] = 1;
                        r[x + 1] = 2;
                        r[x + 4] = 1;
                        r[x + 5] = 2;
                        r[x + 6] = 1;
                        r[x + 7] = 2;
                    }
                }
                _ => {}
            }
        }
    }

    if c.total_band_count < c.base_band_count {
        return Err(AVERROR_INVALIDDATA);
    }

    let num = u32::from(c.total_band_count)
        .wrapping_sub(u32::from(c.base_band_count).wrapping_add(u32::from(c.stereo_band_count)));
    let hfr_group_count = ceil2(num, u32::from(c.bands_per_hfr_group));

    if u64::from(c.base_band_count) + u64::from(c.stereo_band_count) + u64::from(hfr_group_count)
        > 128
    {
        return Err(AVERROR_INVALIDDATA);
    }
    c.hfr_group_count = hfr_group_count;

    let hfr_scale_offset = usize::from(c.base_band_count) + usize::from(c.stereo_band_count);
    let base_band_count = usize::from(c.base_band_count);
    let stereo_band_count = usize::from(c.stereo_band_count);
    for i in 0..nb_channels.min(MAX_CHANNELS) {
        let ch = &mut c.ch[i];
        ch.chan_type = i32::from(r[i]);
        ch.count = base_band_count
            + if r[i] != 2 {
                stereo_band_count
            } else {
                0
            };
        ch.hfr_scale_offset = hfr_scale_offset;
        if ch.count > 128 {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    // Done last to signal init() finished
    c.crc_ready = true;

    Ok(())
}

/// `run_imdct()`.
fn run_imdct(tx: &TxMdct, ch: &mut ChannelContext, out: &mut [f32]) {
    tx.imdct(&mut ch.imdct_out, &ch.imdct_in);

    // ff_vector_fmul_window_c(out, ch->imdct_prev + 64, ch->imdct_out, window, 64)
    let len = 64usize;
    let src0 = &ch.imdct_prev[64..128];
    let src1 = &ch.imdct_out;
    let win = &WINDOW;
    for i in 0..len {
        let j = len - 1 - i;
        let s0 = src0[i];
        let s1 = src1[j];
        let wi = win[i];
        let wj = win[len + j];
        out[i] = s0 * wj - s1 * wi;
        out[len + j] = s0 * wi + s1 * wj;
    }

    ch.imdct_prev.copy_from_slice(&ch.imdct_out);
}

fn apply_intensity_stereo(
    ch1: &mut ChannelContext,
    ch2: &mut ChannelContext,
    index: usize,
    band_count: u32,
    base_band_count: u32,
    stereo_band_count: u32,
) {
    let ratio_l = INTENSITY_RATIO_TABLE[(ch2.intensity[index] as usize) & 15];
    let ratio_r = ratio_l - 2.0f32;

    if ch1.chan_type != 1 || stereo_band_count == 0 {
        return;
    }

    let base = base_band_count as usize;
    for i in 0..band_count as usize {
        let idx = base + i;
        if idx < 128 {
            let v = ch1.imdct_in[idx];
            ch2.imdct_in[idx] = v * ratio_r;
            ch1.imdct_in[idx] = v * ratio_l;
        }
    }
}

fn reconstruct_hfr(
    ch: &mut ChannelContext,
    hfr_group_count: u32,
    bands_per_hfr_group: u32,
    start_band: u32,
    total_band_count: u32,
) {
    if ch.chan_type == 2 || bands_per_hfr_group == 0 {
        return;
    }

    let mut k = start_band as i32;
    let mut l = start_band as i32 - 1;
    for i in 0..hfr_group_count as usize {
        let mut j = 0u32;
        while j < bands_per_hfr_group && k < total_band_count as i32 && l >= 0 {
            let idx = SCALE_CONV_BIAS + av_clip_intp2(ch.hfr_scale(i) - i32::from(ch.scale_factors[l as usize]), 6);
            if (k as usize) < 128 && (idx as usize) < SCALE_CONVERSION_TABLE.len() {
                ch.imdct_in[k as usize] = SCALE_CONVERSION_TABLE[idx as usize] * ch.imdct_in[l as usize];
            }
            j += 1;
            k += 1;
            l -= 1;
        }
    }

    ch.imdct_in[127] = 0.0;
}

fn dequantize_coefficients(ch: &mut ChannelContext, gb: &mut GetBitContext) {
    for i in 0..ch.count {
        let scale = usize::from(ch.scale[i]);
        let nb_bits = i32::from(MAX_BITS_TABLE[scale]);
        let mut value = gb.get_bitsz(nb_bits) as i32;
        let factor: f32;

        if scale > 7 {
            value = (1 - ((value & 1) << 1)) * (value >> 1);
            if value == 0 {
                gb.skip_bits_long(-1);
            }
            factor = value as f32;
        } else {
            value += (scale as i32) << 4;
            let vi = (value as usize) & 127;
            gb.skip_bits_long(i32::from(QUANT_SPECTRUM_BITS[vi]) - nb_bits);
            factor = f32::from(QUANT_SPECTRUM_VALUE[vi]);
        }
        ch.factors[i] = factor;
    }

    for f in ch.factors.iter_mut().skip(ch.count) {
        *f = 0.0;
    }
    for i in 0..128 {
        ch.imdct_in[i] = ch.factors[i] * ch.base[i];
    }
}

fn unpack(
    ath: &[u8; 128],
    ch: &mut ChannelContext,
    gb: &mut GetBitContext,
    hfr_group_count: u32,
    packed_noise_level: i32,
) {
    let delta_bits = gb.get_bits(3) as i32;

    if delta_bits > 5 {
        for i in 0..ch.count {
            ch.scale_factors[i] = gb.get_bits(6) as i8;
        }
    } else if delta_bits > 0 {
        let mut factor = gb.get_bits(6) as i32;
        let max_value = (1 << delta_bits) - 1;
        let half_max = max_value >> 1;

        ch.scale_factors[0] = factor as i8;
        for i in 1..ch.count {
            let delta = gb.get_bits(delta_bits) as i32;
            if delta == max_value {
                factor = gb.get_bits(6) as i32;
            } else {
                factor += delta - half_max;
            }
            factor = av_clip_uintp2(factor, 6);
            ch.scale_factors[i] = factor as i8;
        }
    } else {
        ch.scale_factors = [0; 128];
    }

    if ch.chan_type == 2 {
        ch.intensity[0] = gb.get_bits(4) as i8;
        if ch.intensity[0] < 15 {
            for i in 1..8 {
                ch.intensity[i] = gb.get_bits(4) as i8;
            }
        }
    } else {
        for i in 0..hfr_group_count as usize {
            let v = gb.get_bits(6) as i8;
            if ch.hfr_scale_offset + i < 128 {
                ch.scale_factors[ch.hfr_scale_offset + i] = v;
            }
        }
    }

    for i in 0..ch.count {
        let mut scale = i32::from(ch.scale_factors[i]);
        if scale != 0 {
            scale = i32::from(ath[i]) + ((packed_noise_level + i as i32) >> 8) - ((scale * 5) >> 1)
                + 2;
            scale = i32::from(SCALE_TABLE[scale.clamp(0, 58) as usize]);
        }
        ch.scale[i] = scale as u8;
    }

    for s in ch.scale.iter_mut().skip(ch.count) {
        *s = 0;
    }

    for i in 0..ch.count {
        ch.base[i] = DEQUANTIZER_SCALING_TABLE[usize::from(ch.scale_factors[i] as u8)]
            * QUANT_STEP_SIZE[usize::from(ch.scale[i])];
    }
}

/// CRI HCA decoder (upstream `ff_hca_decoder`).
pub struct HcaDecoder {
    ctx: HcaContext,
    tx: TxMdct,
    channels: usize,
    sample_rate: i32,
    channel_layout: u64,
    err_recognition: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl HcaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: HcaContext::new(),
            tx: TxMdct::new(128, 1.0f32 / 8.0f32),
            channels: 0,
            sample_rate: 0,
            channel_layout: 0,
            err_recognition: 0,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// `AVCodecContext.err_recognition` (default 0).
    pub fn set_err_recognition(&mut self, v: i32) {
        self.err_recognition = v;
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let mut offset = 0usize;

        if data.len() <= 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        let rn16 = u16::from_ne_bytes([data[0], data[1]]);
        if rn16 != 0xFFFF {
            let rl32 = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            if rl32 != u32::from_le_bytes(*b"HCA\0") {
                return Err(AVERROR_INVALIDDATA);
            }
            let hdr_size = u16::from_be_bytes([data[6], data[7]]) as usize;
            if hdr_size <= data.len() {
                if let Err(e) = init_hca(
                    &mut self.ctx,
                    self.channels,
                    self.sample_rate,
                    &data[..hdr_size],
                ) {
                    self.ctx.crc_ready = false;
                    return Err(e);
                }
                offset = hdr_size;
                if offset == data.len() {
                    return Ok(None);
                }
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if !self.ctx.crc_ready {
            return Err(AVERROR_INVALIDDATA);
        }

        // Cipher: may rewrite the whole packet in place.
        let ciphered: Vec<u8>;
        let pkt: &[u8] = if self.ctx.key != 0 || self.ctx.subkey != 0 {
            ciphered = data
                .iter()
                .map(|&b| self.ctx.cipher[b as usize])
                .collect();
            &ciphered
        } else {
            data
        };

        if self.err_recognition & AV_EF_CRCCHECK != 0
            && av_crc_with(AvCrcId::Crc16Ansi, 0, &pkt[offset..]) != 0
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetBitContext::init_get_bits(&pkt[offset..]);

        if gb.get_bits(16) != 0xFFFF {
            return Err(AVERROR_INVALIDDATA);
        }

        let nb_channels = self.channels;
        let mut planes: Vec<Vec<f32>> = (0..nb_channels).map(|_| vec![0.0f32; 1024]).collect();

        let packed_noise_level = ((gb.get_bits(9) as i32) << 8) - gb.get_bits(7) as i32;

        let hfr_group_count = self.ctx.hfr_group_count;
        let bands_per_hfr_group = u32::from(self.ctx.bands_per_hfr_group);
        let total_band_count = u32::from(self.ctx.total_band_count);
        let base_band_count = u32::from(self.ctx.base_band_count);
        let stereo_band_count = u32::from(self.ctx.stereo_band_count);

        for ch in 0..nb_channels {
            unpack(
                &self.ctx.ath,
                &mut self.ctx.ch[ch],
                &mut gb,
                hfr_group_count,
                packed_noise_level,
            );
        }

        for i in 0..8 {
            for ch in 0..nb_channels {
                dequantize_coefficients(&mut self.ctx.ch[ch], &mut gb);
            }
            for ch in 0..nb_channels {
                reconstruct_hfr(
                    &mut self.ctx.ch[ch],
                    hfr_group_count,
                    bands_per_hfr_group,
                    stereo_band_count + base_band_count,
                    total_band_count,
                );
            }
            for ch in 0..nb_channels.saturating_sub(1) {
                let (head, tail) = self.ctx.ch.split_at_mut(ch + 1);
                apply_intensity_stereo(
                    &mut head[ch],
                    &mut tail[0],
                    i,
                    total_band_count - base_band_count,
                    base_band_count,
                    stereo_band_count,
                );
            }
            for ch in 0..nb_channels {
                run_imdct(&self.tx, &mut self.ctx.ch[ch], &mut planes[ch][i * 128..i * 128 + 128]);
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = nb_channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = 1024;
        frame.channel_layout = self.channel_layout;
        for (ch, plane) in planes.iter().enumerate() {
            let bytes: Vec<u8> = plane.iter().flat_map(|v| v.to_ne_bytes()).collect();
            if ch < 8 {
                frame.linesize[ch] = bytes.len() as i32;
                frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
            } else {
                frame.extended_buf.push(AVBuffer::from_bytes(&bytes));
            }
        }

        Ok(Some(frame))
    }
}

impl Default for HcaDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for HcaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels <= 0 || channels as usize > MAX_CHANNELS {
            return Err(AVERROR_EINVAL);
        }
        self.channels = channels as usize;
        self.sample_rate = par.sample_rate;
        self.channel_layout = par.ch_layout.mask;
        self.ctx = HcaContext::new();

        let extradata = &par.extradata;
        if !extradata.is_empty() && extradata.len() < 36 {
            return Err(AVERROR_INVALIDDATA);
        }
        if extradata.is_empty() {
            return Ok(());
        }
        init_hca(&mut self.ctx, self.channels, self.sample_rate, extradata)
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if let Some(frame) = self.decode_frame(pkt.data())? {
                    self.queue.push_back(frame);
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

    fn flush(&mut self) {
        self.ctx.decode_flush();
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_HCA
    }

    fn name(&self) -> &'static str {
        "hca"
    }
}
