//! CineForm HD encoder - literal port of `libavcodec/cfhdenc.c` and
//! `libavcodec/cfhdencdsp.c` (FFmpeg release/9.1).
//!
//! The encoder is intra-only: a 3-level 2D wavelet (the CineForm lifting
//! filters) per plane, per-subband dead-zone quantisation driven by the
//! `quality` option, run-length coded zero runs with a static codebook,
//! packed big-endian with `PutBitContext` into the CineForm chunk structure.
//!
//! Inputs: `yuv422p10le`, `gbrp12le`, `gbrap12le` (the three pixel formats
//! upstream advertises). Output packets are byte-identical to the C encoder
//! for the same input frames and options.
//!
//! Traps carried over from the C source:
//! * planes 1 and 2 are swapped when read from the frame (`act_plane`);
//! * `w8 = width/8 + 64` pads the wavelet width by 64 samples, and the
//!   `l_h[]` buffers are reused between levels with aliased indices
//!   (0/3/6), strictly one after another;
//! * `lut[FFABS(coef)]` can index one past the 1024-entry LUT for a quantised
//!   coefficient of -1024 (C reads out of bounds); this port clamps instead
//!   of panicking (documented safety deviation, unreachable for normal
//!   input).

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CFHD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P10LE;

/// `AV_PIX_FMT_GBRP12LE` / `AV_PIX_FMT_GBRAP12LE` (libavutil/pixfmt.h values;
/// rustmpeg-util has the names but not the constants).
const AV_PIX_FMT_GBRP12LE: i32 = 135;
const AV_PIX_FMT_GBRAP12LE: i32 = 161;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// libavcodec/cfhd.h constants
// ---------------------------------------------------------------------------

const SUBBAND_COUNT: usize = 10;
const DWT_LEVELS: usize = 3;

// enum CFHDParam (only the tags the encoder writes)
const SAMPLE_TYPE: i32 = 1;
const SAMPLE_INDEX_TABLE: i32 = 2;
const BITSTREAM_MARKER: i32 = 4;
const TRANSFORM_TYPE: i32 = 10;
const NUM_FRAMES: i32 = 11;
const CHANNEL_COUNT: i32 = 12;
const WAVELET_COUNT: i32 = 13;
const SUBBAND_COUNT_TAG: i32 = 14;
const NUM_SPATIAL: i32 = 15;
const FIRST_WAVELET: i32 = 16;
const GROUP_TRAILER: i32 = 18;
const IMAGE_WIDTH: i32 = 20;
const IMAGE_HEIGHT: i32 = 21;
const LOWPASS_SUBBAND: i32 = 25;
const NUM_LEVELS: i32 = 26;
const LOWPASS_WIDTH: i32 = 27;
const LOWPASS_HEIGHT: i32 = 28;
const PIXEL_OFFSET: i32 = 33;
const LOWPASS_QUANTIZATION: i32 = 34;
const LOWPASS_PRECISION: i32 = 35;
const WAVELET_TYPE: i32 = 37;
const WAVELET_NUMBER: i32 = 38;
const WAVELET_LEVEL: i32 = 39;
const NUM_BANDS: i32 = 40;
const HIGHPASS_WIDTH: i32 = 41;
const HIGHPASS_HEIGHT: i32 = 42;
const LOWPASS_BORDER: i32 = 43;
const HIGHPASS_BORDER: i32 = 44;
const LOWPASS_SCALE: i32 = 45;
const LOWPASS_DIVISOR: i32 = 46;
const SUBBAND_NUMBER: i32 = 48;
const BAND_WIDTH: i32 = 49;
const BAND_HEIGHT: i32 = 50;
const SUBBAND_BAND: i32 = 51;
const BAND_ENCODING: i32 = 52;
const QUANTIZATION: i32 = 53;
const BAND_SCALE: i32 = 54;
const BAND_HEADER: i32 = 55;
const BAND_TRAILER: i32 = 56;
const CHANNEL_NUMBER: i32 = 62;
const SAMPLE_FLAGS: i32 = 68;
const FRAME_NUMBER: i32 = 69;
const PRECISION: i32 = 70;
const BAND_CODING_FLAGS: i32 = 72;
const PRESCALE_TABLE: i32 = 83;
const ENCODED_FORMAT: i32 = 84;
const DISPLAY_HEIGHT: i32 = 85;

const LOW_PASS_SEGMENT: i32 = 0x1a4a;
const LOW_PASS_END_SEGMENT: i32 = 0x1b4b;
const HIGH_PASS_SEGMENT: i32 = 0x0d0d;
const BAND_SEGMENT: i32 = 0x0e0e;
const HIGH_PASS_END_SEGMENT: i32 = 0x0c0c;
const COEFFICIENT_SEGMENT: i32 = 0x0f0f;

// ---------------------------------------------------------------------------
// cfhdencdsp.c
// ---------------------------------------------------------------------------

#[inline]
fn av_clip_int16(a: i32) -> i16 {
    a.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// `filter()` from cfhdencdsp.c: one 1-D lifting step. Returns
/// `(low, high)`, each `len / 2` samples.
fn filter(input: &[i16]) -> (Vec<i16>, Vec<i16>) {
    let len = input.len();
    if len < 6 {
        // C would overread; keep the safe layer from panicking.
        return (vec![0i16; len / 2], vec![0i16; len / 2]);
    }
    let mut low = vec![0i16; len / 2];
    let mut high = vec![0i16; len / 2];

    low[0] = av_clip_int16(i32::from(input[0]) + i32::from(input[1]));
    high[0] = av_clip_int16(
        (5 * i32::from(input[0]) - 11 * i32::from(input[1]) + 4 * i32::from(input[2])
            + 4 * i32::from(input[3])
            - i32::from(input[4])
            - i32::from(input[5])
            + 4)
            >> 3,
    );

    let mut i = 2usize;
    while i < len - 2 {
        low[i >> 1] = av_clip_int16(i32::from(input[i]) + i32::from(input[i + 1]));
        high[i >> 1] = av_clip_int16(
            ((-i32::from(input[i - 2]) - i32::from(input[i - 1]) + i32::from(input[i + 2])
                + i32::from(input[i + 3])
                + 4)
                >> 3)
                + i32::from(input[i])
                - i32::from(input[i + 1]),
        );
        i += 2;
    }

    low[(len - 2) >> 1] = av_clip_int16(i32::from(input[len - 2]) + i32::from(input[len - 1]));
    high[(len - 2) >> 1] = av_clip_int16(
        (11 * i32::from(input[len - 2]) - 5 * i32::from(input[len - 1])
            - 4 * i32::from(input[len - 3])
            - 4 * i32::from(input[len - 4])
            + i32::from(input[len - 5])
            + i32::from(input[len - 6])
            + 4)
            >> 3,
    );

    (low, high)
}

// ---------------------------------------------------------------------------
// cfhdenc.c tables
// ---------------------------------------------------------------------------

/// `codebook[256][2]` (bits, code).
const CODEBOOK: [[u32; 2]; 256] = [
    [1, 0x00000000], [2, 0x00000002], [3, 0x00000007], [5, 0x00000019], [6, 0x00000030],
    [6, 0x00000036], [7, 0x00000063], [7, 0x0000006B], [7, 0x0000006F], [8, 0x000000D4],
    [8, 0x000000DC], [9, 0x00000189], [9, 0x000001A0], [9, 0x000001AB], [10, 0x00000310],
    [10, 0x00000316], [10, 0x00000354], [10, 0x00000375], [10, 0x00000377], [11, 0x00000623],
    [11, 0x00000684], [11, 0x000006AB], [11, 0x000006EC], [12, 0x00000C44], [12, 0x00000C5C],
    [12, 0x00000C5E], [12, 0x00000D55], [12, 0x00000DD1], [12, 0x00000DD3], [12, 0x00000DDB],
    [13, 0x0000188B], [13, 0x000018BB], [13, 0x00001AA8], [13, 0x00001BA0], [13, 0x00001BA4],
    [13, 0x00001BB5], [14, 0x00003115], [14, 0x00003175], [14, 0x0000317D], [14, 0x00003553],
    [14, 0x00003768], [15, 0x00006228], [15, 0x000062E8], [15, 0x000062F8], [15, 0x00006AA4],
    [15, 0x00006E85], [15, 0x00006E87], [15, 0x00006ED3], [16, 0x0000C453], [16, 0x0000C5D3],
    [16, 0x0000C5F3], [16, 0x0000DD08], [16, 0x0000DD0C], [16, 0x0000DDA4], [17, 0x000188A4],
    [17, 0x00018BA5], [17, 0x00018BE5], [17, 0x0001AA95], [17, 0x0001AA97], [17, 0x0001BA13],
    [17, 0x0001BB4A], [17, 0x0001BB4B], [18, 0x00031748], [18, 0x000317C8], [18, 0x00035528],
    [18, 0x0003552C], [18, 0x00037424], [18, 0x00037434], [18, 0x00037436], [19, 0x00062294],
    [19, 0x00062E92], [19, 0x00062F92], [19, 0x0006AA52], [19, 0x0006AA5A], [19, 0x0006E84A],
    [19, 0x0006E86A], [19, 0x0006E86E], [20, 0x000C452A], [20, 0x000C5D27], [20, 0x000C5F26],
    [20, 0x000D54A6], [20, 0x000D54B6], [20, 0x000DD096], [20, 0x000DD0D6], [20, 0x000DD0DE],
    [21, 0x00188A56], [21, 0x0018BA4D], [21, 0x0018BE4E], [21, 0x0018BE4F], [21, 0x001AA96E],
    [21, 0x001BA12E], [21, 0x001BA12F], [21, 0x001BA1AF], [21, 0x001BA1BF], [22, 0x00317498],
    [22, 0x0035529C], [22, 0x0035529D], [22, 0x003552DE], [22, 0x003552DF], [22, 0x0037435D],
    [22, 0x0037437D], [23, 0x0062295D], [23, 0x0062E933], [23, 0x006AA53D], [23, 0x006AA53E],
    [23, 0x006AA53F], [23, 0x006E86B9], [23, 0x006E86F8], [24, 0x00C452B8], [24, 0x00C5D265],
    [24, 0x00D54A78], [24, 0x00D54A79], [24, 0x00DD0D70], [24, 0x00DD0D71], [24, 0x00DD0DF2],
    [24, 0x00DD0DF3], [26, 0x03114BA2], [25, 0x0188A5B1], [25, 0x0188A58B], [25, 0x0188A595],
    [25, 0x0188A5D6], [25, 0x0188A5D7], [25, 0x0188A5A8], [25, 0x0188A5AE], [25, 0x0188A5AF],
    [25, 0x0188A5C4], [25, 0x0188A5C5], [25, 0x0188A587], [25, 0x0188A584], [25, 0x0188A585],
    [25, 0x0188A5C6], [25, 0x0188A5C7], [25, 0x0188A5CC], [25, 0x0188A5CD], [25, 0x0188A581],
    [25, 0x0188A582], [25, 0x0188A583], [25, 0x0188A5CE], [25, 0x0188A5CF], [25, 0x0188A5C2],
    [25, 0x0188A5C3], [25, 0x0188A5C1], [25, 0x0188A5B4], [25, 0x0188A5B5], [25, 0x0188A5E6],
    [25, 0x0188A5E7], [25, 0x0188A5E4], [25, 0x0188A5E5], [25, 0x0188A5AB], [25, 0x0188A5E0],
    [25, 0x0188A5E1], [25, 0x0188A5E2], [25, 0x0188A5E3], [25, 0x0188A5B6], [25, 0x0188A5B7],
    [25, 0x0188A5FD], [25, 0x0188A57E], [25, 0x0188A57F], [25, 0x0188A5EC], [25, 0x0188A5ED],
    [25, 0x0188A5FE], [25, 0x0188A5FF], [25, 0x0188A57D], [25, 0x0188A59C], [25, 0x0188A59D],
    [25, 0x0188A5E8], [25, 0x0188A5E9], [25, 0x0188A5EA], [25, 0x0188A5EB], [25, 0x0188A5EF],
    [25, 0x0188A57A], [25, 0x0188A57B], [25, 0x0188A578], [25, 0x0188A579], [25, 0x0188A5BA],
    [25, 0x0188A5BB], [25, 0x0188A5B8], [25, 0x0188A5B9], [25, 0x0188A588], [25, 0x0188A589],
    [25, 0x018BA4C8], [25, 0x018BA4C9], [25, 0x0188A5FA], [25, 0x0188A5FB], [25, 0x0188A5BC],
    [25, 0x0188A5BD], [25, 0x0188A598], [25, 0x0188A599], [25, 0x0188A5F4], [25, 0x0188A5F5],
    [25, 0x0188A59B], [25, 0x0188A5DE], [25, 0x0188A5DF], [25, 0x0188A596], [25, 0x0188A597],
    [25, 0x0188A5F8], [25, 0x0188A5F9], [25, 0x0188A5F1], [25, 0x0188A58E], [25, 0x0188A58F],
    [25, 0x0188A5DC], [25, 0x0188A5DD], [25, 0x0188A5F2], [25, 0x0188A5F3], [25, 0x0188A58C],
    [25, 0x0188A58D], [25, 0x0188A5A4], [25, 0x0188A5F0], [25, 0x0188A5A5], [25, 0x0188A5A6],
    [25, 0x0188A5A7], [25, 0x0188A59A], [25, 0x0188A5A2], [25, 0x0188A5A3], [25, 0x0188A58A],
    [25, 0x0188A5B0], [25, 0x0188A5A0], [25, 0x0188A5A1], [25, 0x0188A5DA], [25, 0x0188A5DB],
    [25, 0x0188A59E], [25, 0x0188A59F], [25, 0x0188A5D8], [25, 0x0188A5EE], [25, 0x0188A5D9],
    [25, 0x0188A5F6], [25, 0x0188A5F7], [25, 0x0188A57C], [25, 0x0188A5C8], [25, 0x0188A5C9],
    [25, 0x0188A594], [25, 0x0188A5FC], [25, 0x0188A5CA], [25, 0x0188A5CB], [25, 0x0188A5B2],
    [25, 0x0188A5AA], [25, 0x0188A5B3], [25, 0x0188A572], [25, 0x0188A573], [25, 0x0188A5C0],
    [25, 0x0188A5BE], [25, 0x0188A5BF], [25, 0x0188A592], [25, 0x0188A580], [25, 0x0188A593],
    [25, 0x0188A590], [25, 0x0188A591], [25, 0x0188A586], [25, 0x0188A5A9], [25, 0x0188A5D2],
    [25, 0x0188A5D3], [25, 0x0188A5D4], [25, 0x0188A5D5], [25, 0x0188A5AC], [25, 0x0188A5AD],
    [25, 0x0188A5D0],
];

/// `runbook[18][3]` (bits, code, run).
const RUNBOOK: [[u16; 3]; 18] = [
    [1, 0x0000, 1], [2, 0x0000, 2], [3, 0x0000, 3], [4, 0x0000, 4],
    [5, 0x0000, 5], [6, 0x0000, 6], [7, 0x0000, 7], [8, 0x0000, 8],
    [9, 0x0000, 9], [10, 0x0000, 10], [11, 0x0000, 11],
    [7, 0x0069, 12], [8, 0x00D1, 20], [9, 0x018A, 32],
    [10, 0x0343, 60], [11, 0x0685, 100], [13, 0x18BF, 180], [13, 0x1BA5, 320],
];

/// `quantization_per_subband[2][3][13][9]`.
const QUANTIZATION_PER_SUBBAND: [[[[u16; 9]; 13]; 3]; 2] = [
    [
        [
            [16, 16, 8, 4, 4, 2, 6, 6, 9],
            [16, 16, 8, 4, 4, 2, 6, 6, 9],
            [16, 16, 8, 4, 4, 2, 7, 7, 10],
            [16, 16, 8, 4, 4, 2, 8, 8, 12],
            [16, 16, 8, 4, 4, 2, 16, 16, 26],
            [24, 24, 12, 6, 6, 3, 24, 24, 36],
            [24, 24, 12, 6, 6, 3, 24, 24, 36],
            [32, 32, 24, 8, 8, 6, 32, 32, 48],
            [32, 32, 24, 8, 8, 6, 32, 32, 48],
            [48, 48, 32, 12, 12, 8, 64, 64, 96],
            [48, 48, 32, 12, 12, 8, 64, 64, 96],
            [64, 64, 48, 16, 16, 12, 96, 96, 144],
            [64, 64, 48, 16, 16, 12, 128, 128, 192],
        ],
        [
            [16, 16, 8, 4, 4, 2, 6, 6, 9],
            [16, 16, 8, 4, 4, 2, 6, 6, 12],
            [16, 16, 8, 4, 4, 2, 7, 7, 14],
            [16, 16, 8, 4, 4, 2, 8, 8, 16],
            [16, 16, 8, 4, 4, 2, 16, 16, 26],
            [24, 24, 12, 6, 6, 3, 24, 24, 36],
            [24, 24, 12, 6, 6, 3, 24, 24, 48],
            [32, 32, 24, 8, 8, 6, 32, 32, 48],
            [48, 48, 32, 12, 12, 8, 32, 32, 64],
            [48, 48, 32, 12, 12, 8, 64, 64, 96],
            [48, 48, 32, 12, 12, 8, 64, 64, 128],
            [64, 64, 48, 16, 16, 12, 96, 96, 160],
            [64, 64, 48, 16, 16, 12, 128, 128, 192],
        ],
        [
            [16, 16, 8, 4, 4, 2, 6, 6, 9],
            [16, 16, 8, 4, 4, 2, 6, 6, 12],
            [16, 16, 8, 4, 4, 2, 7, 7, 14],
            [16, 16, 8, 4, 4, 2, 8, 8, 16],
            [16, 16, 8, 4, 4, 2, 16, 16, 26],
            [24, 24, 12, 6, 6, 3, 24, 24, 36],
            [24, 24, 12, 6, 6, 3, 24, 24, 48],
            [32, 32, 24, 8, 8, 6, 32, 32, 48],
            [48, 48, 32, 12, 12, 8, 32, 32, 64],
            [48, 48, 32, 12, 12, 8, 64, 64, 96],
            [48, 48, 32, 12, 12, 8, 64, 64, 128],
            [64, 64, 48, 16, 16, 12, 96, 96, 160],
            [64, 64, 48, 16, 16, 12, 128, 128, 192],
        ],
    ],
    [
        [
            [16, 16, 8, 16, 16, 8, 24, 24, 36],
            [16, 16, 8, 16, 16, 8, 24, 24, 36],
            [16, 16, 8, 16, 16, 8, 32, 32, 48],
            [16, 16, 8, 16, 16, 8, 32, 32, 48],
            [16, 16, 8, 20, 20, 10, 80, 80, 128],
            [24, 24, 12, 24, 24, 12, 96, 96, 144],
            [24, 24, 12, 24, 24, 12, 96, 96, 144],
            [32, 32, 24, 32, 32, 24, 128, 128, 192],
            [32, 32, 24, 32, 32, 24, 128, 128, 192],
            [48, 48, 32, 48, 48, 32, 256, 256, 384],
            [48, 48, 32, 48, 48, 32, 256, 256, 384],
            [56, 56, 40, 56, 56, 40, 512, 512, 768],
            [64, 64, 48, 64, 64, 48, 512, 512, 768],
        ],
        [
            [16, 16, 8, 16, 16, 8, 24, 24, 36],
            [16, 16, 8, 16, 16, 8, 48, 48, 72],
            [16, 16, 8, 16, 16, 8, 48, 48, 72],
            [16, 16, 8, 16, 16, 8, 64, 64, 96],
            [16, 16, 8, 20, 20, 10, 80, 80, 128],
            [24, 24, 12, 24, 24, 12, 96, 96, 144],
            [24, 24, 12, 24, 24, 12, 192, 192, 288],
            [32, 32, 24, 32, 32, 24, 128, 128, 192],
            [32, 32, 24, 32, 32, 24, 256, 256, 384],
            [48, 48, 32, 48, 48, 32, 256, 256, 384],
            [48, 48, 32, 48, 48, 32, 512, 512, 768],
            [56, 56, 40, 56, 56, 40, 512, 512, 768],
            [64, 64, 48, 64, 64, 48, 1024, 1024, 1536],
        ],
        [
            [16, 16, 8, 16, 16, 8, 24, 24, 36],
            [16, 16, 8, 16, 16, 8, 48, 48, 72],
            [16, 16, 8, 16, 16, 8, 48, 48, 72],
            [16, 16, 8, 16, 16, 8, 64, 64, 96],
            [16, 16, 10, 20, 20, 10, 80, 80, 128],
            [24, 24, 12, 24, 24, 12, 96, 96, 144],
            [24, 24, 12, 24, 24, 12, 192, 192, 288],
            [32, 32, 24, 32, 32, 24, 128, 128, 192],
            [32, 32, 24, 32, 32, 24, 256, 256, 384],
            [48, 48, 32, 48, 48, 32, 256, 256, 384],
            [48, 48, 32, 48, 48, 32, 512, 512, 768],
            [56, 56, 40, 56, 56, 40, 512, 512, 768],
            [64, 64, 48, 64, 64, 48, 1024, 1024, 1536],
        ],
    ],
];

#[derive(Clone, Copy, Default)]
struct SubBand {
    a_width: usize,
    width: usize,
    a_height: usize,
    height: usize,
}

#[derive(Clone, Copy, Default)]
struct Codebook {
    bits: u32,
    size: u32,
}

#[derive(Clone, Copy, Default)]
struct Runbook {
    size: u32,
    bits: u32,
    run: u32,
}

/// A logical wavelet buffer of one plane. The C code aliases pointers inside
/// two allocations; here every logical buffer is separate (the aliased ones
/// are only used sequentially, so behaviour is identical).
#[derive(Clone, Copy)]
enum Buf {
    Sub(usize),
    Lh(usize),
}

struct PlaneEnc {
    size: u32,
    subband: [Vec<i16>; SUBBAND_COUNT],
    /// `l_h[0]`/`l_h[3]`/`l_h[6]` are the same C pointer, used in order.
    l_h0: Vec<i16>,
    l_h1: Vec<i16>,
    l_h4: Vec<i16>,
    l_h7: Vec<i16>,
    quantization: [u32; SUBBAND_COUNT],
    band: [[SubBand; 4]; DWT_LEVELS],
}

impl PlaneEnc {
    fn get(&self, buf: Buf, i: usize) -> i16 {
        match buf {
            Buf::Sub(k) => self.subband[k][i],
            Buf::Lh(0 | 3 | 6) => self.l_h0[i],
            Buf::Lh(1) => self.l_h1[i],
            Buf::Lh(4) => self.l_h4[i],
            Buf::Lh(7) => self.l_h7[i],
            Buf::Lh(_) => 0, // l_h[2]/l_h[5] are unused upstream
        }
    }

    fn set(&mut self, buf: Buf, i: usize, v: i16) {
        match buf {
            Buf::Sub(k) => self.subband[k][i] = v,
            Buf::Lh(0 | 3 | 6) => self.l_h0[i] = v,
            Buf::Lh(1) => self.l_h1[i] = v,
            Buf::Lh(4) => self.l_h4[i] = v,
            Buf::Lh(7) => self.l_h7[i] = v,
            Buf::Lh(_) => {} // l_h[2]/l_h[5] are unused upstream
        }
    }

    /// `horiz_filter` from cfhdencdsp.c with the source passed separately.
    #[allow(clippy::too_many_arguments)]
    fn horiz_filter(
        &mut self,
        input: &[i16],
        in_stride: usize,
        low: Buf,
        low_stride: usize,
        high: Buf,
        high_stride: usize,
        width: usize,
        height: usize,
    ) {
        for y in 0..height {
            let row: Vec<i16> = (0..width)
                .map(|x| input.get(y * in_stride + x).copied().unwrap_or(0))
                .collect();
            let (lo, hi) = filter(&row);
            for (k, &v) in lo.iter().enumerate() {
                self.set(low, y * low_stride + k, v);
            }
            for (k, &v) in hi.iter().enumerate() {
                self.set(high, y * high_stride + k, v);
            }
        }
    }

    /// `vert_filter` from cfhdencdsp.c with the source passed separately.
    #[allow(clippy::too_many_arguments)]
    fn vert_filter(
        &mut self,
        input: &[i16],
        in_stride: usize,
        low: Buf,
        low_stride: usize,
        high: Buf,
        high_stride: usize,
        width: usize,
        height: usize,
    ) {
        for x in 0..width {
            let col: Vec<i16> = (0..height)
                .map(|y| input.get(y * in_stride + x).copied().unwrap_or(0))
                .collect();
            let (lo, hi) = filter(&col);
            for (k, &v) in lo.iter().enumerate() {
                self.set(low, k * low_stride + x, v);
            }
            for (k, &v) in hi.iter().enumerate() {
                self.set(high, k * high_stride + x, v);
            }
        }
    }

    fn divide_by_4(&mut self, buf: Buf, stride: usize, width: usize, height: usize) {
        for i in 0..height {
            for j in 0..width {
                let v = self.get(buf, i * stride + j);
                self.set(buf, i * stride + j, v / 4);
            }
        }
    }

    fn copy_out(&self, buf: Buf, len: usize) -> Vec<i16> {
        (0..len).map(|i| self.get(buf, i)).collect()
    }
}

/// `ByteWriter`: the `PutByteContext` half of the C packet writer.
struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn put_byte(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn put_be16(&mut self, v: i32) {
        let v = v as u16;
        self.buf.push((v >> 8) as u8);
        self.buf.push(v as u8);
    }
    fn put_be32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn tell(&self) -> usize {
        self.buf.len()
    }
    fn extend(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }
    fn pad4(&mut self) {
        while self.buf.len() & 3 != 0 {
            self.buf.push(0);
        }
    }
}

fn av_clip_intp2(a: i32, p: u32) -> i32 {
    let min = -(1i32 << p);
    let max = (1i32 << p) - 1;
    a.clamp(min, max)
}

fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    if a & !((1i32 << p) - 1) != 0 {
        (!a >> 31) & ((1i32 << p) - 1)
    } else {
        a
    }
}

fn ffsign(x: i32) -> i32 {
    i32::from(x > 0) - i32::from(x < 0)
}

/// `quantize_band`.
fn quantize_band(data: &mut [i16], width: usize, a_width: usize, height: usize, quantization: u32) {
    let factor = ((1u32 << 15) / quantization) as i32;

    for i in 0..height {
        for j in 0..width {
            let v = i32::from(data[i * a_width + j]);
            data[i * a_width + j] =
                av_clip_intp2((v * factor + 16384 * ffsign(v)) / 32768, 10) as i16;
        }
    }
}

/// `process_alpha`.
fn process_alpha(src: &[i16], width: usize, height: usize, stride: usize, dst: &mut [i16]) {
    for i in 0..height {
        for j in 0..width {
            let mut alpha = i32::from(src.get(i * stride + j).copied().unwrap_or(0));
            if alpha > 0 && alpha < 4080 {
                alpha *= 223;
                alpha += 128;
                alpha >>= 8;
                alpha += 256;
            }
            dst[i * width + j] = av_clip_uintp2(alpha, 12) as i16;
        }
    }
}

/// CineForm HD encoder (`ff_cfhd_encoder`).
pub struct CfhdEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    planes: usize,
    chroma_h_shift: u32,
    chroma_v_shift: u32,
    /// `quality` option (0 = film3+, 12 = low).
    pub quality: i32,
    plane: Vec<PlaneEnc>,
    lut: [u16; 1024],
    rb: [Runbook; 321],
    cb: [Codebook; 513],
}

impl CfhdEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: -1,
            planes: 0,
            chroma_h_shift: 0,
            chroma_v_shift: 0,
            quality: 0,
            plane: Vec::new(),
            lut: [0; 1024],
            rb: [Runbook::default(); 321],
            cb: [Codebook::default(); 513],
        }
    }

    #[must_use]
    pub fn with_quality(mut self, quality: i32) -> Self {
        self.quality = quality;
        self
    }

    fn put_runcode(pb: &mut PutBitContext, mut count: i32, rb: &[Runbook; 321]) {
        while count > 0 {
            let index = (count as usize).min(320);
            pb.put_bits(rb[index].size as i32, u64::from(rb[index].bits));
            count -= rb[index].run as i32;
        }
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        let planes = self.planes;
        let width = self.width;
        let height = self.height;
        let pix_fmt = self.pix_fmt;
        let quality = self.quality.clamp(0, 12) as usize;

        for p in 0..planes {
            let h_shift = if p != 0 { self.chroma_h_shift } else { 0 };
            let mut width_band = self.plane[p].band[2][0].width;
            let mut a_width = self.plane[p].band[2][0].a_width;
            let mut height_band = self.plane[p].band[2][0].height;
            let act_plane = if p == 1 { 2 } else if p == 2 { 1 } else { p };

            let plane_bytes = frame.plane(act_plane);
            let in_stride = frame.linesize[act_plane].max(0) as usize / 2;
            let mut input: Vec<i16> = plane_bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            let mut in_width = in_stride;
            if p == 3 {
                let mut alpha = vec![0i16; width as usize * height as usize];
                process_alpha(
                    &input,
                    width as usize,
                    height as usize,
                    in_stride,
                    &mut alpha,
                );
                input = alpha;
                in_width = width as usize;
            }

            // dsp->horiz_filter(input, l_h[6], l_h[7], in_stride, a_width,
            //                   a_width, avctx->width >> h_shift, avctx->height)
            self.plane[p].horiz_filter(
                &input,
                in_width,
                Buf::Lh(6),
                a_width,
                Buf::Lh(7),
                a_width,
                (width >> h_shift) as usize,
                height as usize,
            );

            // dsp->vert_filter(l_h[7], subband[7], subband[9], a_width,
            //                  a_width, a_width, width, height*2)
            let src = self.plane[p].copy_out(Buf::Lh(7), self.plane[p].l_h7.len());
            self.plane[p].vert_filter(
                &src,
                a_width,
                Buf::Sub(7),
                a_width,
                Buf::Sub(9),
                a_width,
                width_band,
                height_band * 2,
            );

            // dsp->vert_filter(l_h[6], l_h[7], subband[8], ...)
            let src = self.plane[p].copy_out(Buf::Lh(6), self.plane[p].l_h0.len());
            self.plane[p].vert_filter(
                &src,
                a_width,
                Buf::Lh(7),
                a_width,
                Buf::Sub(8),
                a_width,
                width_band,
                height_band * 2,
            );

            a_width = self.plane[p].band[1][0].a_width;
            width_band = self.plane[p].band[1][0].width;
            height_band = self.plane[p].band[1][0].height;

            self.plane[p].divide_by_4(Buf::Lh(7), a_width * 2, width_band * 2, height_band * 2);

            // dsp->horiz_filter(l_h[7], l_h[3], l_h[4], a_width*2, a_width,
            //                   a_width, width*2, height*2)
            let src = self.plane[p].copy_out(Buf::Lh(7), self.plane[p].l_h7.len());
            self.plane[p].horiz_filter(
                &src,
                a_width * 2,
                Buf::Lh(3),
                a_width,
                Buf::Lh(4),
                a_width,
                width_band * 2,
                height_band * 2,
            );

            // dsp->vert_filter(l_h[4], subband[4], subband[6], ...)
            let src = self.plane[p].copy_out(Buf::Lh(4), self.plane[p].l_h4.len());
            self.plane[p].vert_filter(
                &src,
                a_width,
                Buf::Sub(4),
                a_width,
                Buf::Sub(6),
                a_width,
                width_band,
                height_band * 2,
            );

            // dsp->vert_filter(l_h[3], l_h[4], subband[5], ...)
            let src = self.plane[p].copy_out(Buf::Lh(3), self.plane[p].l_h0.len());
            self.plane[p].vert_filter(
                &src,
                a_width,
                Buf::Lh(4),
                a_width,
                Buf::Sub(5),
                a_width,
                width_band,
                height_band * 2,
            );

            a_width = self.plane[p].band[0][0].a_width;
            width_band = self.plane[p].band[0][0].width;
            height_band = self.plane[p].band[0][0].height;

            if pix_fmt != AV_PIX_FMT_YUV422P10LE {
                self.plane[p].divide_by_4(Buf::Lh(4), a_width * 2, width_band * 2, height_band * 2);
            }

            // dsp->horiz_filter(l_h[4], l_h[0], l_h[1], a_width*2, a_width,
            //                   a_width, width*2, height*2)
            let src = self.plane[p].copy_out(Buf::Lh(4), self.plane[p].l_h4.len());
            self.plane[p].horiz_filter(
                &src,
                a_width * 2,
                Buf::Lh(0),
                a_width,
                Buf::Lh(1),
                a_width,
                width_band * 2,
                height_band * 2,
            );

            // dsp->vert_filter(l_h[1], subband[1], subband[3], ...)
            let src = self.plane[p].copy_out(Buf::Lh(1), self.plane[p].l_h1.len());
            self.plane[p].vert_filter(
                &src,
                a_width,
                Buf::Sub(1),
                a_width,
                Buf::Sub(3),
                a_width,
                width_band,
                height_band * 2,
            );

            // dsp->vert_filter(l_h[0], subband[0], subband[2], ...)
            let src = self.plane[p].copy_out(Buf::Lh(0), self.plane[p].l_h0.len());
            self.plane[p].vert_filter(
                &src,
                a_width,
                Buf::Sub(0),
                a_width,
                Buf::Sub(2),
                a_width,
                width_band,
                height_band * 2,
            );
        }

        // ---- packet header and chunk structure ----
        let mut pby = ByteWriter::new();

        pby.put_be16(SAMPLE_TYPE);
        pby.put_be16(9);
        pby.put_be16(SAMPLE_INDEX_TABLE);
        pby.put_be16(planes as i32);
        for _ in 0..planes {
            pby.put_be32(0);
        }
        pby.put_be16(TRANSFORM_TYPE);
        pby.put_be16(0);
        pby.put_be16(NUM_FRAMES);
        pby.put_be16(1);
        pby.put_be16(CHANNEL_COUNT);
        pby.put_be16(planes as i32);
        pby.put_be16(ENCODED_FORMAT);
        pby.put_be16(if pix_fmt == AV_PIX_FMT_YUV422P10LE {
            1
        } else {
            3 + i32::from(planes == 4)
        });
        pby.put_be16(WAVELET_COUNT);
        pby.put_be16(3);
        pby.put_be16(SUBBAND_COUNT_TAG);
        pby.put_be16(SUBBAND_COUNT as i32);
        pby.put_be16(NUM_SPATIAL);
        pby.put_be16(2);
        pby.put_be16(FIRST_WAVELET);
        pby.put_be16(3);
        pby.put_be16(IMAGE_WIDTH);
        pby.put_be16(width);
        pby.put_be16(IMAGE_HEIGHT);
        pby.put_be16((height + 7) & !7);
        pby.put_be16(-DISPLAY_HEIGHT);
        pby.put_be16(height);
        pby.put_be16(-FRAME_NUMBER);
        pby.put_be16((frame.pts & 0xFFFF) as i32);
        pby.put_be16(PRECISION);
        pby.put_be16(if pix_fmt == AV_PIX_FMT_YUV422P10LE { 10 } else { 12 });
        pby.put_be16(PRESCALE_TABLE);
        pby.put_be16(if pix_fmt == AV_PIX_FMT_YUV422P10LE {
            0x2000
        } else {
            0x2800
        });
        pby.put_be16(SAMPLE_FLAGS);
        pby.put_be16(1);

        for p in 0..planes {
            let width = self.plane[p].band[0][0].width;
            let a_width = self.plane[p].band[0][0].a_width;
            let height = self.plane[p].band[0][0].height;

            if p != 0 {
                pby.put_be16(SAMPLE_TYPE);
                pby.put_be16(3);
                pby.put_be16(CHANNEL_NUMBER);
                pby.put_be16(p as i32);
            }

            pby.put_be16(BITSTREAM_MARKER);
            pby.put_be16(LOW_PASS_SEGMENT);
            let pos = pby.tell();

            pby.put_be16(LOWPASS_SUBBAND);
            pby.put_be16(0);
            pby.put_be16(NUM_LEVELS);
            pby.put_be16(3);
            pby.put_be16(LOWPASS_WIDTH);
            pby.put_be16(width as i32);
            pby.put_be16(LOWPASS_HEIGHT);
            pby.put_be16(height as i32);
            pby.put_be16(PIXEL_OFFSET);
            pby.put_be16(0);
            pby.put_be16(LOWPASS_QUANTIZATION);
            pby.put_be16(1);
            pby.put_be16(LOWPASS_PRECISION);
            pby.put_be16(16);
            pby.put_be16(BITSTREAM_MARKER);
            pby.put_be16(COEFFICIENT_SEGMENT);

            {
                let data = &self.plane[p].subband[0];
                for i in 0..height {
                    for j in 0..width {
                        pby.put_be16(i32::from(data[i * a_width + j]));
                    }
                }
            }

            pby.put_be16(BITSTREAM_MARKER);
            pby.put_be16(LOW_PASS_END_SEGMENT);

            for l in 0..3 {
                for i in 0..3 {
                    self.plane[p].quantization[1 + l * 3 + i] = u32::from(
                        QUANTIZATION_PER_SUBBAND[usize::from(pix_fmt != AV_PIX_FMT_YUV422P10LE)]
                            [if p >= 3 { 0 } else { p }][quality][l * 3 + i],
                    );
                }
            }

            for l in 0..3 {
                let a_width = self.plane[p].band[l][0].a_width;
                let width = self.plane[p].band[l][0].width;
                let stride = (width + 7) & !7;
                let height = self.plane[p].band[l][0].height;

                pby.put_be16(BITSTREAM_MARKER);
                pby.put_be16(HIGH_PASS_SEGMENT);
                pby.put_be16(WAVELET_TYPE);
                pby.put_be16(3 + 2 * i32::from(l == 2));
                pby.put_be16(WAVELET_NUMBER);
                pby.put_be16(3 - l as i32);
                pby.put_be16(WAVELET_LEVEL);
                pby.put_be16(3 - l as i32);
                pby.put_be16(NUM_BANDS);
                pby.put_be16(4);
                pby.put_be16(HIGHPASS_WIDTH);
                pby.put_be16(width as i32);
                pby.put_be16(HIGHPASS_HEIGHT);
                pby.put_be16(height as i32);
                pby.put_be16(LOWPASS_BORDER);
                pby.put_be16(0);
                pby.put_be16(HIGHPASS_BORDER);
                pby.put_be16(0);
                pby.put_be16(LOWPASS_SCALE);
                pby.put_be16(1);
                pby.put_be16(LOWPASS_DIVISOR);
                pby.put_be16(1);

                for i in 0..3 {
                    let mut count = 0i32;

                    pby.put_be16(BITSTREAM_MARKER);
                    pby.put_be16(BAND_SEGMENT);
                    pby.put_be16(SUBBAND_NUMBER);
                    pby.put_be16(i as i32 + 1);
                    pby.put_be16(BAND_CODING_FLAGS);
                    pby.put_be16(1);
                    pby.put_be16(BAND_WIDTH);
                    pby.put_be16(width as i32);
                    pby.put_be16(BAND_HEIGHT);
                    pby.put_be16(height as i32);
                    pby.put_be16(SUBBAND_BAND);
                    pby.put_be16(1 + l as i32 * 3 + i as i32);
                    pby.put_be16(BAND_ENCODING);
                    pby.put_be16(3);
                    pby.put_be16(QUANTIZATION);
                    pby.put_be16(self.plane[p].quantization[1 + l * 3 + i] as i32);
                    pby.put_be16(BAND_SCALE);
                    pby.put_be16(1);
                    pby.put_be16(BAND_HEADER);
                    pby.put_be16(0);

                    let quantization = self.plane[p].quantization[1 + l * 3 + i];
                    quantize_band(
                        &mut self.plane[p].subband[1 + l * 3 + i],
                        width,
                        a_width,
                        height,
                        quantization,
                    );

                    let mut pb = PutBitContext::new();
                    {
                        let data = &self.plane[p].subband[1 + l * 3 + i];
                        for m in 0..height {
                            for j in 0..stride {
                                let raw = if j >= width {
                                    0
                                } else {
                                    i32::from(data[m * a_width + j])
                                };
                                let abs = raw.unsigned_abs() as usize;
                                let lut = if abs < self.lut.len() {
                                    self.lut[abs]
                                } else {
                                    // C reads one past `lut`; clamp (see module docs).
                                    self.lut[self.lut.len() - 1]
                                };
                                let mut index = ffsign(raw) * i32::from(lut);
                                if index < 0 {
                                    index += 512;
                                }
                                let index = index as usize;
                                if index == 0 {
                                    count += 1;
                                    continue;
                                } else if count > 0 {
                                    Self::put_runcode(&mut pb, count, &self.rb);
                                    count = 0;
                                }
                                pb.put_bits(
                                    self.cb[index].size as i32,
                                    u64::from(self.cb[index].bits),
                                );
                            }
                        }
                    }

                    if count > 0 {
                        Self::put_runcode(&mut pb, count, &self.rb);
                    }

                    pb.put_bits(self.cb[512].size as i32, u64::from(self.cb[512].bits));
                    pb.flush_put_bits();
                    let out = pb.output().to_vec();
                    pby.extend(&out);
                    pby.pad4();
                    pby.put_be16(BAND_TRAILER);
                    pby.put_be16(0);
                }

                pby.put_be16(BITSTREAM_MARKER);
                pby.put_be16(HIGH_PASS_END_SEGMENT);
            }

            self.plane[p].size = (pby.tell() - pos) as u32;
        }

        pby.put_be16(GROUP_TRAILER);
        pby.put_be16(0);

        let end = pby.tell();
        let mut buf = pby.buf;
        buf.truncate(end);
        for i in 0..planes {
            let size = self.plane[i].size;
            let o = 8 + 4 * i;
            buf[o..o + 4].copy_from_slice(&size.to_be_bytes());
        }

        Ok(AVPacket::new(&buf))
    }
}

impl Default for CfhdEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder for CfhdEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;

        if self.height < 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.width & 15 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        match par.format {
            AV_PIX_FMT_YUV422P10LE => {
                self.planes = 3;
                self.chroma_h_shift = 1;
                self.chroma_v_shift = 0;
            }
            AV_PIX_FMT_GBRP12LE => {
                self.planes = 3;
                self.chroma_h_shift = 0;
                self.chroma_v_shift = 0;
            }
            AV_PIX_FMT_GBRAP12LE => {
                self.planes = 4;
                self.chroma_h_shift = 0;
                self.chroma_v_shift = 0;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        let sign_mask = 256;
        let twos_complement = -sign_mask;
        let mag_mask = sign_mask - 1;
        let mut last = 0u16;

        for i in 0..512usize {
            let value = if i as i32 & sign_mask != 0 {
                twos_complement + (i as i32 & mag_mask)
            } else {
                i as i32
            };
            let mag = value.unsigned_abs().min(255) as usize;
            if mag != 0 {
                self.cb[i].bits = (CODEBOOK[mag][1] << 1) | u32::from(value <= 0);
                self.cb[i].size = CODEBOOK[mag][0] + 1;
            } else {
                self.cb[i].bits = CODEBOOK[mag][1];
                self.cb[i].size = CODEBOOK[mag][0];
            }
        }
        self.cb[512].bits = 0x3114_ba3;
        self.cb[512].size = 26;

        self.rb[0].run = 0;
        let mut i = 1usize;
        let mut j = 0usize;
        while i < 320 && j < 17 {
            let run = u32::from(RUNBOOK[j][2]);
            let end = u32::from(RUNBOOK[j + 1][2]);
            while i < end as usize {
                self.rb[i].run = run;
                self.rb[i].bits = u32::from(RUNBOOK[j][1]);
                self.rb[i].size = u32::from(RUNBOOK[j][0]);
                i += 1;
            }
            j += 1;
        }
        self.rb[320].bits = u32::from(RUNBOOK[17][1]);
        self.rb[320].size = u32::from(RUNBOOK[17][0]);
        self.rb[320].run = 320;

        for i in 0..256usize {
            let idx = i + (768 * i * i * i) / (256 * 256 * 256);
            self.lut[idx] = i as u16;
        }
        for i in 0..1024usize {
            if self.lut[i] != 0 {
                last = self.lut[i];
            } else {
                self.lut[i] = last;
            }
        }

        self.plane = Vec::new();
        for p in 0..self.planes {
            let a_height = (self.height + 7) & !7;
            let width = if p != 0 {
                (self.width + (1 << self.chroma_h_shift) - 1) >> self.chroma_h_shift
            } else {
                self.width
            };
            let height = if p != 0 {
                a_height >> self.chroma_v_shift
            } else {
                a_height
            };
            let w8 = (width / 8 + 64) as usize;
            let h8 = (height / 8) as usize;

            let unit = w8 * h8;
            // Region sizes of the C pointer layout in units of w8*h8.
            let sub_sizes = [1, 1, 1, 1, 4, 4, 4, 16, 16, 16];
            let mut subband: [Vec<i16>; SUBBAND_COUNT] = Default::default();
            for (k, sb) in subband.iter_mut().enumerate() {
                *sb = vec![0i16; sub_sizes[k] * unit];
            }

            // l_h buffers: the C aliasing is only for 0/3/6 (sequential);
            // each buffer is sized to the whole temporary wavelet area.
            let tmp_size = 64 * unit;
            let mut band = [[SubBand::default(); 4]; DWT_LEVELS];
            for j in 0..DWT_LEVELS {
                for k in 0..4 {
                    band[j][k].width = ((width as usize) / 8) << j;
                    band[j][k].height = (height as usize) >> (DWT_LEVELS - j);
                    band[j][k].a_width = w8 << j;
                    band[j][k].a_height = h8 << j;
                }
            }

            self.plane.push(PlaneEnc {
                size: 0,
                subband,
                l_h0: vec![0i16; tmp_size],
                l_h1: vec![0i16; tmp_size],
                l_h4: vec![0i16; tmp_size],
                l_h7: vec![0i16; tmp_size],
                quantization: [0; SUBBAND_COUNT],
                band,
            });
        }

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
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CFHD
    }

    fn name(&self) -> &'static str {
        "cfhd"
    }
}

