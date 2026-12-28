//! DV (Digital Video) encoder - port of `libavcodec/dvenc.c`
//! (`ff_dvvideo_encoder`), FFmpeg release/9.1 (commit 08fe207).
//!
//! This is a self-contained, bit-exact port of the DV video encoder: the
//! SMPTE 314M / IEC 61834 / SMPTE 370M (DVCPRO HD) bitstream writer, the
//! run/level VLC encoder, the class-number (quantization) heuristics for
//! both the 25/50 Mbps SD formats and the 100 Mbps HD formats, the
//! islow/248 integer FDCTs, and the `dvvideo` codec registration surface.
//!
//! # Upstream layout
//!
//! ```text
//! libavcodec/dvenc.c          DVEncContext, dvvideo_encode_init/frame,
//!                             dv_encode_video_segment, dv_guess_qnos[_hd],
//!                             dv_set_class_number_sd/hd, dv_write_pack,
//!                             dv_format_frame, dv_options, ff_dvvideo_encoder
//! libavcodec/dv.c             ff_dv_init_dynamic_tables, dv_calc_mb_coordinates
//! libavcodec/dv_internal.h    DVwork_chunk, dv_work_pool_size,
//!                             dv_calculate_mb_xy
//! libavcodec/dv_profile.c     av_dv_codec_profile[2], dv_profiles[]
//! libavcodec/dvdata.c         ff_dv_zigzag248_direct, ff_dv_quant_shifts,
//!                             ff_dv_quant_offset, ff_dv_vlc_{len,run,level}
//! libavcodec/dv_tablegen.h    dv_vlc_map_tableinit (runtime VLC map build)
//! libavcodec/jfdctint_template.c  ff_jpeg_fdct_islow_8, ff_fdct248_islow_8
//! libavcodec/pixblockdsp.c    get_pixels_8_c
//! libavcodec/me_cmp.c         ff_me_cmp_init / ff_set_cmp (ildct_cmp path)
//! libavcodec/put_bits.h       PutBitContext (big-endian bit writer)
//! ```
//!
//! # Documented limits
//!
//! * The port models the encoder core only. `AVCodecContext`, `AVFrame`,
//!   `AVPacket`, the option system, `av_log`, frame/slice threading and
//!   `ff_get_encode_buffer` are replaced by the local [`DvEncParams`],
//!   [`DvFrame`] and [`DvEncContext`] types. The encoder is deterministic
//!   and single-threaded, so the serialized work-chunk loop
//!   (`avcodec_default_execute` with `thread_count == 1`) is reproduced
//!   literally.
//! * `AVCodecContext.frame_num` is `int64_t` upstream and is incremented by
//!   `avcodec_send_frame` *after* the frame is encoded; [`DvEncContext::encode`]
//!   uses the current value and then increments it, matching that order.
//! * The oracle build uses `ARCH=c` (`--disable-asm`), so `put_bits.h` picks
//!   `BUF_BITS == 32`. The port uses the canonical `BUF_BITS == 64` path;
//!   the emitted byte stream is provably identical (the number of unwritten
//!   bits is invariant and every `put_bits` write stays inside its cell).
//! * `dct_algo == FF_DCT_FASTINT` / `FF_DCT_FAAN` and
//!   `bits_per_raw_sample == 9/10` select different FDCTs upstream; the
//!   port implements the default `FF_DCT_AUTO`/`FF_DCT_INT` islow and 248
//!   paths (the only ones reachable for 8-bit DV) and documents the others.
//! * `av_log` diagnostics (chroma-location warning, "ac bitstream overflow",
//!   profile listing) are not modelled; error codes are.
//! * The `ildct_cmp` path is only reachable with
//!   `AV_CODEC_FLAG_INTERLACED_DCT`. Upstream `ff_set_cmp` can only produce a
//!   non-NULL `ildct_cmp[5]` for `FF_CMP_ZERO`, `FF_CMP_SATD`, `FF_CMP_VSAD`
//!   and `FF_CMP_VSSE` (every other type leaves slot 5 NULL, which
//!   `dvvideo_encode_init` rejects with `AVERROR(EINVAL)`); the port models
//!   exactly those four comparison functions.
//! * `quant_deadzone` is an `AV_OPT_TYPE_INT` with range 0..1024 and default
//!   7; the port does not re-validate the range (the option system does
//!   upstream).

// The port mirrors the C source statement for statement. The following
// clippy lints fire on intentional C-idiom constructs (pointer-walk index
// loops, `8 * 0 + i` address arithmetic, f64 literals that C rounds to
// float, C function signatures with many arguments, large static tables).
#![allow(
    clippy::erasing_op,
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::explicit_counter_loop,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::large_const_arrays,
    clippy::unnecessary_cast,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::unreadable_literal,
    clippy::identity_op,
)]

use rustmpeg_util::AVRational;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P};

/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;

/// `AV_CODEC_FLAG_INTERLACED_DCT` (libavcodec/avcodec.h).
pub const AV_CODEC_FLAG_INTERLACED_DCT: i32 = 1 << 18;
/// `AV_FRAME_FLAG_TOP_FIELD_FIRST` (libavutil/frame.h).
pub const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = 1 << 4;
/// `AVCHROMA_LOC_TOPLEFT` (libavutil/pixfmt.h).
pub const AVCHROMA_LOC_TOPLEFT: i32 = 3;
/// `FF_COMPLIANCE_NORMAL` (libavcodec/defs.h).
pub const FF_COMPLIANCE_NORMAL: i32 = 0;
/// `FF_COMPLIANCE_STRICT` (libavcodec/defs.h).
pub const FF_COMPLIANCE_STRICT: i32 = 1;

/// `FF_CMP_SAD` (libavcodec/avcodec.h).
pub const FF_CMP_SAD: i32 = 0;
/// `FF_CMP_SSE`.
pub const FF_CMP_SSE: i32 = 1;
/// `FF_CMP_SATD`.
pub const FF_CMP_SATD: i32 = 2;
/// `FF_CMP_DCT`.
pub const FF_CMP_DCT: i32 = 3;
/// `FF_CMP_PSNR`.
pub const FF_CMP_PSNR: i32 = 4;
/// `FF_CMP_BIT`.
pub const FF_CMP_BIT: i32 = 5;
/// `FF_CMP_RD`.
pub const FF_CMP_RD: i32 = 6;
/// `FF_CMP_ZERO`.
pub const FF_CMP_ZERO: i32 = 7;
/// `FF_CMP_VSAD`.
pub const FF_CMP_VSAD: i32 = 8;
/// `FF_CMP_VSSE`.
pub const FF_CMP_VSSE: i32 = 9;
/// `FF_CMP_NSSE`.
pub const FF_CMP_NSSE: i32 = 10;
/// `FF_CMP_W53`.
pub const FF_CMP_W53: i32 = 11;
/// `FF_CMP_W97`.
pub const FF_CMP_W97: i32 = 12;
/// `FF_CMP_DCTMAX`.
pub const FF_CMP_DCTMAX: i32 = 13;
/// `FF_CMP_DCT264`.
pub const FF_CMP_DCT264: i32 = 14;
/// `FF_CMP_MEDIAN_SAD`.
pub const FF_CMP_MEDIAN_SAD: i32 = 15;

/// `FF_DCT_AUTO` (libavcodec/avcodec.h).
pub const FF_DCT_AUTO: i32 = 0;
/// `FF_DCT_FASTINT`.
pub const FF_DCT_FASTINT: i32 = 1;
/// `FF_DCT_INT`.
pub const FF_DCT_INT: i32 = 2;
/// `FF_DCT_FAAN`.
pub const FF_DCT_FAAN: i32 = 6;

/// `DV_MAX_FRAME_SIZE` (libavcodec/dv.h): largest possible DV frame (1080i50).
pub const DV_MAX_FRAME_SIZE: usize = 576000;
/// `DV_MAX_BPM`: maximum number of blocks per macroblock in any DV format.
pub const DV_MAX_BPM: usize = 8;
/// `DV_VLC_MAP_RUN_SIZE` (libavcodec/dv_tablegen.h, non-`CONFIG_SMALL`).
pub const DV_VLC_MAP_RUN_SIZE: usize = 64;
/// `DV_VLC_MAP_LEV_SIZE` (libavcodec/dv_tablegen.h, non-`CONFIG_SMALL`).
pub const DV_VLC_MAP_LEV_SIZE: usize = 512;

/// `DV100_NUM_QLEVELS` (libavcodec/dvenc.c).
pub const DV100_NUM_QLEVELS: usize = 31;
/// `DV100_SACRIFICE_QUALITY_FOR_SPEED` (libavcodec/dvenc.c).
pub const DV100_SACRIFICE_QUALITY_FOR_SPEED: bool = true;
/// `DV100_ENABLE_FINER` (libavcodec/dvenc.c).
pub const DV100_ENABLE_FINER: bool = true;
/// `dv100_qlevel_inc` (libavcodec/dvenc.c).
pub const DV100_QLEVEL_INC: i32 = 4;
/// `dv100_min_bias` (libavcodec/dvenc.c).
pub const DV100_MIN_BIAS: i32 = 0;
/// `dv100_chroma_bias` (libavcodec/dvenc.c).
pub const DV100_CHROMA_BIAS: i32 = 0;
/// `dv100_starting_qno` (libavcodec/dvenc.c).
pub const DV100_STARTING_QNO: i32 = 1;
/// `dv100_qstep_bits` (libavcodec/dvenc.c).
pub const DV100_QSTEP_BITS: u32 = 16;
/// `dv_weight_bits` (libavcodec/dvenc.c).
pub const DV_WEIGHT_BITS: u32 = 18;

/// `DV_SECT_HEADER` (libavcodec/dv.h).
pub const DV_SECT_HEADER: u8 = 0x1f;
/// `DV_SECT_SUBCODE`.
pub const DV_SECT_SUBCODE: u8 = 0x3f;
/// `DV_SECT_VAUX`.
pub const DV_SECT_VAUX: u8 = 0x56;
/// `DV_SECT_AUDIO`.
pub const DV_SECT_AUDIO: u8 = 0x76;
/// `DV_SECT_VIDEO`.
pub const DV_SECT_VIDEO: u8 = 0x96;

/// `DV_HEADER525` (libavcodec/dv.h).
pub const DV_HEADER525: u8 = 0x3f;
/// `DV_HEADER625`.
pub const DV_HEADER625: u8 = 0xbf;
/// `DV_TIMECODE`.
pub const DV_TIMECODE: u8 = 0x13;
/// `DV_AUDIO_SOURCE`.
pub const DV_AUDIO_SOURCE: u8 = 0x50;
/// `DV_AUDIO_CONTROL`.
pub const DV_AUDIO_CONTROL: u8 = 0x51;
/// `DV_AUDIO_RECDATE`.
pub const DV_AUDIO_RECDATE: u8 = 0x52;
/// `DV_AUDIO_RECTIME`.
pub const DV_AUDIO_RECTIME: u8 = 0x53;
/// `DV_VIDEO_SOURCE`.
pub const DV_VIDEO_SOURCE: u8 = 0x60;
/// `DV_VIDEO_CONTROL`.
pub const DV_VIDEO_CONTROL: u8 = 0x61;
/// `DV_VIDEO_RECDATE`.
pub const DV_VIDEO_RECDATE: u8 = 0x62;
/// `DV_VIDEO_RECTIME`.
pub const DV_VIDEO_RECTIME: u8 = 0x63;
/// `DV_UNKNOWN_PACK`.
pub const DV_UNKNOWN_PACK: u8 = 0xff;

/// `mb_area_start` (libavcodec/dvenc.c).
pub const MB_AREA_START: [usize; 5] = [1, 6, 21, 43, 64];
/// `vs_total_ac_bits` (libavcodec/dvenc.c): bit budget for AC only in 5 MBs.
pub const VS_TOTAL_AC_BITS: i32 = (100 * 4 + 68 * 2) * 5;
/// `vs_total_ac_bits_hd` (libavcodec/dvenc.c).
pub const VS_TOTAL_AC_BITS_HD: i32 = (68 * 6 + 52 * 2) * 5;

/// `DV_PROFILE_IS_HD(p)` (libavcodec/dv.h).
#[must_use]
pub const fn dv_profile_is_hd(p: &AVDVProfile) -> bool {
    p.video_stype & 0x10 != 0
}
/// `DV_PROFILE_IS_1080i50(p)`.
#[must_use]
pub const fn dv_profile_is_1080i50(p: &AVDVProfile) -> bool {
    p.video_stype == 0x14 && p.dsf == 1
}
/// `DV_PROFILE_IS_1080i60(p)`.
#[must_use]
pub const fn dv_profile_is_1080i60(p: &AVDVProfile) -> bool {
    p.video_stype == 0x14 && p.dsf == 0
}
/// `DV_PROFILE_IS_720p50(p)`.
#[must_use]
pub const fn dv_profile_is_720p50(p: &AVDVProfile) -> bool {
    p.video_stype == 0x18 && p.dsf == 1
}

/// `AVDVProfile` (libavcodec/dv_profile.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AVDVProfile {
    /// `dsf`: value of the dsf in the DV header.
    pub dsf: i32,
    /// `video_stype`: stype for VAUX source pack.
    pub video_stype: i32,
    /// `frame_size`: total size of one frame in bytes.
    pub frame_size: i32,
    /// `difseg_size`: number of DIF segments per DIF channel.
    pub difseg_size: i32,
    /// `n_difchan`: number of DIF channels per frame.
    pub n_difchan: i32,
    /// `time_base`: 1/framerate.
    pub time_base: AVRational,
    /// `ltc_divisor`: FPS from the LTS standpoint.
    pub ltc_divisor: i32,
    /// `height`: picture height in pixels.
    pub height: i32,
    /// `width`: picture width in pixels.
    pub width: i32,
    /// `sar`: sample aspect ratios for 4:3 and 16:9.
    pub sar: [AVRational; 2],
    /// `pix_fmt`: picture pixel format.
    pub pix_fmt: i32,
    /// `bpm`: blocks per macroblock.
    pub bpm: i32,
    /// `block_sizes`: AC block sizes, in bits.
    pub block_sizes: &'static [u8; 8],
    /// `audio_stride`: size of audio_shuffle table.
    pub audio_stride: i32,
    /// `audio_min_samples`: min amount of audio samples for 48/44.1/32 kHz.
    pub audio_min_samples: [i32; 3],
    /// `audio_samples_dist`: samples per frame in a 5-frame window.
    pub audio_samples_dist: [i32; 5],
    /// `audio_shuffle`: PCM shuffling table.
    pub audio_shuffle: &'static [[u8; 9]],
}

/// `av_gcd` (libavutil/rational.c).
fn av_gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// `av_reduce` (libavutil/rational.c). Returns `(num, den, exact)`.
fn av_reduce(num: i64, den: i64, max: i64) -> (i32, i32, bool) {
    let mut a0 = (0i64, 1i64);
    let mut a1 = (1i64, 0i64);
    let sign = (num < 0) ^ (den < 0);
    let mut num = num;
    let mut den = den;
    let gcd = av_gcd(num.abs(), den.abs());
    if gcd != 0 {
        num = num.abs() / gcd;
        den = den.abs() / gcd;
    }
    if num <= max && den <= max {
        a1 = (num, den);
        den = 0;
    }
    while den != 0 {
        let x = num / den;
        let next_den = num - den * x;
        let a2n = x * a1.0 + a0.0;
        let a2d = x * a1.1 + a0.1;
        if a2n > max || a2d > max {
            let mut x = x;
            if a1.0 != 0 {
                x = (max - a0.0) / a1.0;
            }
            if a1.1 != 0 {
                x = x.min((max - a0.1) / a1.1);
            }
            if den.wrapping_mul(2i64.wrapping_mul(x).wrapping_mul(a1.1).wrapping_add(a0.1))
                > num.wrapping_mul(a1.1)
            {
                a1 = (x.wrapping_mul(a1.0).wrapping_add(a0.0), x.wrapping_mul(a1.1).wrapping_add(a0.1));
            }
            break;
        }
        a0 = a1;
        a1 = (a2n, a2d);
        num = den;
        den = next_den;
    }
    let n = if sign { -a1.0 } else { a1.0 };
    (n as i32, a1.1 as i32, den == 0)
}

/// `av_mul_q` (libavutil/rational.c).
fn av_mul_q(b: AVRational, c: AVRational) -> AVRational {
    let (num, den, _) = av_reduce(
        i64::from(b.num) * i64::from(c.num),
        i64::from(b.den) * i64::from(c.den),
        i64::from(i32::MAX),
    );
    AVRational { num, den }
}

/// `av_div_q` (libavutil/rational.c).
fn av_div_q(b: AVRational, c: AVRational) -> AVRational {
    av_mul_q(b, AVRational { num: c.den, den: c.num })
}

/// `av_q2d` (libavutil/rational.h).
fn av_q2d(a: AVRational) -> f64 {
    f64::from(a.num) / f64::from(a.den)
}

/// `av_dv_codec_profile` (libavcodec/dv_profile.c).
#[must_use]
pub fn av_dv_codec_profile(width: i32, height: i32, pix_fmt: i32) -> Option<&'static AVDVProfile> {
    av_dv_codec_profile2(width, height, pix_fmt, AVRational { num: 0, den: 0 })
}

/// `av_dv_codec_profile2` (libavcodec/dv_profile.c).
#[must_use]
pub fn av_dv_codec_profile2(
    width: i32,
    height: i32,
    pix_fmt: i32,
    frame_rate: AVRational,
) -> Option<&'static AVDVProfile> {
    let mut p: Option<&'static AVDVProfile> = None;
    let invalid_framerate = frame_rate.num == 0 || frame_rate.den == 0;
    for prof in DV_PROFILES.iter() {
        if height == prof.height && pix_fmt == prof.pix_fmt && width == prof.width {
            if invalid_framerate || av_div_q(prof.time_base, frame_rate).num == 1 {
                return Some(prof);
            }
            if p.is_none() {
                p = Some(prof);
            }
        }
    }
    p
}

/// `DVwork_chunk` (libavcodec/dv_internal.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DvWorkChunk {
    /// `buf_offset`.
    pub buf_offset: u16,
    /// `mb_coordinates[5]`.
    pub mb_coordinates: [u16; 5],
}

/// `dv_work_pool_size` (libavcodec/dv_internal.h).
#[must_use]
pub fn dv_work_pool_size(d: &AVDVProfile) -> usize {
    let mut size = d.n_difchan * d.difseg_size * 27;
    if dv_profile_is_1080i50(d) {
        size -= 3 * 27;
    }
    if dv_profile_is_720p50(d) {
        size -= 4 * 27;
    }
    size as usize
}

/// `dv_calculate_mb_xy` (libavcodec/dv_internal.h).
#[must_use]
pub fn dv_calculate_mb_xy(
    sys: &AVDVProfile,
    buf: &[u8],
    work_chunk: &DvWorkChunk,
    m: usize,
) -> (i32, i32) {
    let mb_x = i32::from(work_chunk.mb_coordinates[m] & 0xff);
    let mut mb_y = i32::from(work_chunk.mb_coordinates[m] >> 8);
    /* We work with 720p frames split in half.
     * The odd half-frame (chan == 2,3) is displaced :-( */
    if sys.height == 720 && buf[1] & 0x0C == 0 {
        /* shifting the Y coordinate down by 72/2 macro blocks */
        mb_y -= if mb_y > 17 { 18 } else { -72 };
    }
    (mb_x, mb_y)
}

/// `ff_dv_init_dynamic_tables` (libavcodec/dv.c).
pub fn ff_dv_init_dynamic_tables(d: &AVDVProfile) -> Vec<DvWorkChunk> {
    fn dv_calc_mb_coordinates(d: &AVDVProfile, chan: i32, seq: i32, slot: i32, tbl: &mut [u16; 5]) {
        const OFF: [i32; 5] = [2, 6, 8, 0, 4];
        const SHUF1: [i32; 5] = [36, 18, 54, 0, 72];
        const SHUF2: [i32; 5] = [24, 12, 36, 0, 48];
        const SHUF3: [i32; 5] = [18, 9, 27, 0, 36];
        const L_START: [i32; 10] = [0, 4, 9, 13, 18, 22, 27, 31, 36, 40];
        const L_START_SHUFFLED: [i32; 5] = [9, 4, 13, 0, 18];
        const SERPENT1: [i32; 27] = [
            0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1,
            2,
        ];
        const SERPENT2: [i32; 30] = [
            0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3,
            4, 5,
        ];
        const REMAP: [[i32; 2]; 64] = [
            [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [0, 2], [0, 3], [10, 0], [10, 1],
            [10, 2], [10, 3], [20, 0], [20, 1], [20, 2], [20, 3], [30, 0], [30, 1], [30, 2],
            [30, 3], [40, 0], [40, 1], [40, 2], [40, 3], [50, 0], [50, 1], [50, 2], [50, 3],
            [60, 0], [60, 1], [60, 2], [60, 3], [70, 0], [70, 1], [70, 2], [70, 3], [0, 64],
            [0, 65], [0, 66], [10, 64], [10, 65], [10, 66], [20, 64], [20, 65], [20, 66],
            [30, 64], [30, 65], [30, 66], [40, 64], [40, 65], [40, 66], [50, 64], [50, 65],
            [50, 66], [60, 64], [60, 65], [60, 66], [70, 64], [70, 65], [70, 66], [0, 67],
            [20, 67], [40, 67], [60, 67],
        ];

        for (m, t) in tbl.iter_mut().enumerate() {
            let m = m as i32;
            match d.width {
                1440 => {
                    let blk = (chan * 11 + seq) * 27 + slot;
                    let (x, y);
                    if chan == 0 && seq == 11 {
                        let mut x2 = m * 27 + slot;
                        if x2 < 90 {
                            x = x2;
                            y = 0;
                        } else {
                            x2 = (x2 - 90) * 2;
                            x = x2;
                            y = 67;
                        }
                    } else {
                        let i = (4 * chan + blk + OFF[m as usize]) % 11;
                        let k = (blk / 11) % 27;
                        x = SHUF1[m as usize] + (chan & 1) * 9 + k % 9;
                        y = (i * 3 + k / 9) * 2 + (chan >> 1) + 1;
                    }
                    *t = ((x << 1) | (y << 9)) as u16;
                }
                1280 => {
                    let blk = (chan * 10 + seq) * 27 + slot;
                    let i = (4 * chan + (seq / 5) + 2 * blk + OFF[m as usize]) % 10;
                    let k = (blk / 5) % 27;
                    let mut x = SHUF1[m as usize] + (chan & 1) * 9 + k % 9;
                    let mut y = (i * 3 + k / 9) * 2 + (chan >> 1) + 4;
                    if x >= 80 {
                        x = REMAP[y as usize][0] + ((x - 80) << i32::from(y > 59));
                        y = REMAP[y as usize][1];
                    }
                    *t = ((x << 1) | (y << 9)) as u16;
                }
                960 => {
                    let blk = (chan * 10 + seq) * 27 + slot;
                    let i = (4 * chan + (seq / 5) + 2 * blk + OFF[m as usize]) % 10;
                    let k = (blk / 5) % 27 + (i & 1) * 3;
                    let x = SHUF2[m as usize] + k % 6 + 6 * (chan & 1);
                    let y = L_START[i as usize] + k / 6 + 45 * (chan >> 1);
                    *t = ((x << 1) | (y << 9)) as u16;
                }
                720 => match d.pix_fmt {
                    f if f == AV_PIX_FMT_YUV422P => {
                        let x = SHUF3[m as usize] + slot / 3;
                        let y = SERPENT1[slot as usize]
                            + ((((seq + OFF[m as usize]) % d.difseg_size) << 1) + chan) * 3;
                        *t = ((x << 1) | (y << 8)) as u16;
                    }
                    f if f == AV_PIX_FMT_YUV420P => {
                        let x = SHUF3[m as usize] + slot / 3;
                        let y = SERPENT1[slot as usize]
                            + ((seq + OFF[m as usize]) % d.difseg_size) * 3;
                        *t = ((x << 1) | (y << 9)) as u16;
                    }
                    f if f == AV_PIX_FMT_YUV411P => {
                        let i = (seq + OFF[m as usize]) % d.difseg_size;
                        let k = slot + if m == 1 || m == 2 { 3 } else { 0 };
                        let x = L_START_SHUFFLED[m as usize] + k / 6;
                        let mut y = SERPENT2[k as usize] + i * 6;
                        if x > 21 {
                            y = y * 2 - i * 6;
                        }
                        *t = ((x << 2) | (y << 8)) as u16;
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    let mut work_chunks = vec![DvWorkChunk::default(); dv_work_pool_size(d)];
    let mut p: i32 = 0;
    let mut i: usize = 0;
    for c in 0..d.n_difchan {
        for s in 0..d.difseg_size {
            p += 6;
            for j in 0..27 {
                p += i32::from(j % 3 == 0);
                if !(dv_profile_is_1080i50(d) && c != 0 && s == 11)
                    && !(dv_profile_is_720p50(d) && s > 9)
                {
                    dv_calc_mb_coordinates(d, c, s, j, &mut work_chunks[i].mb_coordinates);
                    work_chunks[i].buf_offset = p as u16;
                    i += 1;
                }
                p += 5;
            }
        }
    }
    work_chunks
}

/// `PutBitContext` (libavcodec/put_bits.h), big-endian bit writer.
///
/// The C struct holds raw pointers into the packet buffer; the port keeps
/// byte indices into a shared `&mut [u8]` instead, which is exactly
/// equivalent for the pool-of-cells usage in `dv_encode_video_segment`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PutBitContext {
    /// `buf` (start index).
    pub buf: usize,
    /// `buf_end` (exclusive end index).
    pub buf_end: usize,
    /// `buf_ptr` (current index).
    pub buf_ptr: usize,
    /// `bit_left`.
    pub bit_left: i32,
    /// `bit_buf`.
    pub bit_buf: u64,
}

/// `BUF_BITS` for the canonical `ARCH_X86_64` build.
pub const BUF_BITS: i32 = 64;

/// `init_put_bits` (libavcodec/put_bits.h).
#[inline]
pub fn init_put_bits(s: &mut PutBitContext, buf: usize, buffer_size: usize) {
    s.buf = buf;
    s.buf_end = buf + buffer_size;
    s.buf_ptr = buf;
    s.bit_left = BUF_BITS;
    s.bit_buf = 0;
}

/// `put_bits_left` (libavcodec/put_bits.h).
#[must_use]
#[inline]
pub fn put_bits_left(s: &PutBitContext) -> i32 {
    ((s.buf_end - s.buf_ptr) as i64 * 8 - i64::from(BUF_BITS) + i64::from(s.bit_left)) as i32
}

/// `put_bytes_left` (libavcodec/put_bits.h).
#[must_use]
#[inline]
pub fn put_bytes_left(s: &PutBitContext, round_up: bool) -> usize {
    let round = usize::from(round_up) * 7;
    (s.buf_end - s.buf_ptr) - ((BUF_BITS - s.bit_left + round as i32) as usize >> 3)
}

/// `put_bits_ptr` (libavcodec/put_bits.h).
#[must_use]
#[inline]
pub fn put_bits_ptr(s: &PutBitContext) -> usize {
    s.buf_ptr
}

/// `av_zero_extend` (libavutil/common.h).
#[inline]
fn av_zero_extend(a: u32, p: u32) -> u32 {
    a & ((1u32 << p) - 1)
}

/// `put_bits` (libavcodec/put_bits.h).
#[inline]
pub fn put_bits(s: &mut PutBitContext, buf: &mut [u8], n: i32, value: u64) {
    debug_assert!(n <= 31);
    let mut bit_buf = s.bit_buf;
    let mut bit_left = s.bit_left;
    if n < bit_left {
        bit_buf = (bit_buf << n) | value;
        bit_left -= n;
    } else {
        bit_buf <<= bit_left;
        bit_buf |= value >> (n - bit_left);
        if s.buf_end - s.buf_ptr >= 8 {
            let b = bit_buf.to_be_bytes();
            buf[s.buf_ptr] = b[0];
            buf[s.buf_ptr + 1] = b[1];
            buf[s.buf_ptr + 2] = b[2];
            buf[s.buf_ptr + 3] = b[3];
            buf[s.buf_ptr + 4] = b[4];
            buf[s.buf_ptr + 5] = b[5];
            buf[s.buf_ptr + 6] = b[6];
            buf[s.buf_ptr + 7] = b[7];
            s.buf_ptr += 8;
        }
        bit_left += BUF_BITS - n;
        bit_buf = value;
    }
    s.bit_buf = bit_buf;
    s.bit_left = bit_left;
}

/// `put_sbits` (libavcodec/put_bits.h).
#[inline]
pub fn put_sbits(s: &mut PutBitContext, buf: &mut [u8], n: i32, value: i32) {
    debug_assert!((0..=31).contains(&n));
    put_bits(s, buf, n, u64::from(av_zero_extend(value as u32, n as u32)));
}

/// `flush_put_bits` (libavcodec/put_bits.h).
#[inline]
pub fn flush_put_bits(s: &mut PutBitContext, buf: &mut [u8]) {
    if s.bit_left < BUF_BITS {
        s.bit_buf <<= s.bit_left;
    }
    while s.bit_left < BUF_BITS {
        debug_assert!(s.buf_ptr < s.buf_end);
        buf[s.buf_ptr] = (s.bit_buf >> (BUF_BITS - 8)) as u8;
        s.buf_ptr += 1;
        s.bit_buf <<= 8;
        s.bit_left += 8;
    }
    s.bit_left = BUF_BITS;
    s.bit_buf = 0;
}

/// `ff_zigzag_direct` (libavcodec/mathtables.c).
pub const FF_ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `dv_vlc_pair` (libavcodec/dv_tablegen.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DvVlcPair {
    /// `vlc`.
    pub vlc: u32,
    /// `size`.
    pub size: u32,
}

/// `dv_vlc_map` (libavcodec/dv_tablegen.h), built at compile time by the
/// literal port of `dv_vlc_map_tableinit` (non-`CONFIG_SMALL`,
/// non-`CONFIG_HARDCODED_TABLES`).
pub const DV_VLC_MAP: [[DvVlcPair; DV_VLC_MAP_LEV_SIZE]; DV_VLC_MAP_RUN_SIZE] = build_dv_vlc_map();

/// `dv_vlc_map_tableinit` (libavcodec/dv_tablegen.h).
const fn build_dv_vlc_map() -> [[DvVlcPair; DV_VLC_MAP_LEV_SIZE]; DV_VLC_MAP_RUN_SIZE] {
    let mut map = [[DvVlcPair { vlc: 0, size: 0 }; DV_VLC_MAP_LEV_SIZE]; DV_VLC_MAP_RUN_SIZE];
    let mut code: u32 = 0;
    let mut i = 0;
    while i < FF_DV_VLC_LEN.len() {
        let len = FF_DV_VLC_LEN[i] as u32;
        let cur_code = code >> (32 - len);
        code = code.wrapping_add(1u32 << (32 - len));
        let run = FF_DV_VLC_RUN[i] as usize;
        let level = FF_DV_VLC_LEVEL[i] as usize;
        if run < DV_VLC_MAP_RUN_SIZE && map[run][level].size == 0 {
            map[run][level].vlc = cur_code << if level != 0 { 1 } else { 0 };
            map[run][level].size = len + if level != 0 { 1 } else { 0 };
        }
        i += 1;
    }
    let mut i = 0;
    while i < DV_VLC_MAP_RUN_SIZE {
        let mut j = 1;
        while j < DV_VLC_MAP_LEV_SIZE / 2 {
            if map[i][j].size == 0 {
                map[i][j].vlc = map[0][j].vlc | (map[i - 1][0].vlc << map[0][j].size);
                map[i][j].size = map[i - 1][0].size + map[0][j].size;
            }
            let neg = ((j as u16).wrapping_neg()) as usize & 0x1ff;
            map[i][neg].vlc = map[i][j].vlc | 1;
            map[i][neg].size = map[i][j].size;
            j += 1;
        }
        i += 1;
    }
    map
}

/// `dv_vlc_map` flat lookup with the upstream C memory model.
///
/// Upstream indexes the static `dv_vlc_map[64][512]` with a *signed* level.
/// The fast-int FDCT can overflow the `abs(level) * weight` product and
/// produce a negative weighted level; the C then reads before the array
/// (zero-filled BSS for the oracle build) or into the previous row. The
/// port models the flat `[64*512]` layout with zero padding on both sides,
/// which reproduces the oracle build bit for bit.
#[inline]
fn vlc_pair(run: i32, level: i32) -> (u32, u32) {
    if run >= 0
        && run < DV_VLC_MAP_RUN_SIZE as i32
        && level >= 0
        && level < DV_VLC_MAP_LEV_SIZE as i32
    {
        let p = DV_VLC_MAP[run as usize][level as usize];
        return (p.vlc, p.size);
    }
    let idx = i64::from(run) * DV_VLC_MAP_LEV_SIZE as i64 + i64::from(level);
    if (0..(DV_VLC_MAP_RUN_SIZE * DV_VLC_MAP_LEV_SIZE) as i64).contains(&idx) {
        let idx = idx as usize;
        let p = DV_VLC_MAP[idx / DV_VLC_MAP_LEV_SIZE][idx % DV_VLC_MAP_LEV_SIZE];
        (p.vlc, p.size)
    } else {
        (0, 0)
    }
}

/// `dv_rl2vlc` (libavcodec/dvenc.c, non-`CONFIG_SMALL`). Returns `(vlc, size)`.
#[must_use]
#[inline]
pub fn dv_rl2vlc(run: i32, level: i32, sign: u32) -> (u32, u32) {
    let (v, s) = vlc_pair(run, level);
    (v | sign, s)
}

/// `dv_rl2vlc_size` (libavcodec/dvenc.c, non-`CONFIG_SMALL`).
#[must_use]
#[inline]
pub fn dv_rl2vlc_size(run: i32, level: i32) -> u32 {
    vlc_pair(run, level).1
}

/// `EncBlockInfo` (libavcodec/dvenc.c).
#[derive(Clone, Copy, Debug)]
pub struct EncBlockInfo {
    /// `area_q[4]`.
    pub area_q: [i32; 4],
    /// `bit_size[4]`.
    pub bit_size: [i32; 4],
    /// `prev[5]`.
    pub prev: [i32; 5],
    /// `cur_ac`.
    pub cur_ac: i32,
    /// `cno`.
    pub cno: i32,
    /// `dct_mode`.
    pub dct_mode: i32,
    /// `mb[64]`.
    pub mb: [i16; 64],
    /// `next[64]`.
    pub next: [u8; 64],
    /// `sign[64]`.
    pub sign: [u8; 64],
    /// `partial_bit_count`.
    pub partial_bit_count: u8,
    /// `partial_bit_buffer`.
    pub partial_bit_buffer: u32,
    /// `save[64]` (DV100 only).
    pub save: [i16; 64],
    /// `min_qlevel` (DV100 only).
    pub min_qlevel: i32,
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

/// `get_pixels_8_c` (libavcodec/pixblockdsp.c).
#[inline]
fn get_pixels(block: &mut [i16; 64], pixels: &[u8], off: usize, stride: usize) {
    for i in 0..8 {
        for j in 0..8 {
            block[i * 8 + j] = i16::from(pixels[off + i * stride + j]);
        }
    }
}

// ---------------------------------------------------------------------------
// Integer FDCT (libavcodec/jfdctint_template.c, BIT_DEPTH == 8)
// ---------------------------------------------------------------------------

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

/// `DESCALE(x, n)` with 32-bit wrapping addition and arithmetic shift.
#[inline]
fn descale(x: i32, n: u32) -> i32 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// `DESCALE` for the unsigned `z` accumulators (cast to `int` first).
#[inline]
fn descale_u(x: u32, n: u32) -> i32 {
    descale(i32::from_ne_bytes(x.to_ne_bytes()), n)
}

/// `row_fdct` (libavcodec/jfdctint_template.c).
#[inline]
fn row_fdct(data: &mut [i16; 64]) {
    for ctr in 0..8 {
        let o = ctr * 8;
        let tmp0 = i32::from(data[o]) + i32::from(data[o + 7]);
        let tmp7 = i32::from(data[o]) - i32::from(data[o + 7]);
        let tmp1 = i32::from(data[o + 1]) + i32::from(data[o + 6]);
        let tmp6 = i32::from(data[o + 1]) - i32::from(data[o + 6]);
        let tmp2 = i32::from(data[o + 2]) + i32::from(data[o + 5]);
        let tmp5 = i32::from(data[o + 2]) - i32::from(data[o + 5]);
        let tmp3 = i32::from(data[o + 3]) + i32::from(data[o + 4]);
        let tmp4 = i32::from(data[o + 3]) - i32::from(data[o + 4]);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[o] = ((tmp10 + tmp11) * (1 << 4)) as i16;
        data[o + 4] = ((tmp10 - tmp11) * (1 << 4)) as i16;

        let z1 = (tmp12 + tmp13).wrapping_mul(FIX_0_541196100) as u32;
        data[o + 2] = descale_u(
            z1.wrapping_add((tmp13.wrapping_mul(FIX_0_765366865)) as u32),
            9,
        ) as i16;
        data[o + 6] = descale_u(
            z1.wrapping_add((tmp12.wrapping_mul(-FIX_1_847759065)) as u32),
            9,
        ) as i16;

        let z1 = (tmp4 + tmp7) as u32;
        let z2 = (tmp5 + tmp6) as u32;
        let z3 = (tmp4 + tmp6) as u32;
        let z4 = (tmp5 + tmp7) as u32;
        let z5 = z3
            .wrapping_add(z4)
            .wrapping_mul(FIX_1_175875602 as u32);

        let tmp4 = (tmp4.wrapping_mul(FIX_0_298631336)) as u32;
        let tmp5 = (tmp5.wrapping_mul(FIX_2_053119869)) as u32;
        let tmp6 = (tmp6.wrapping_mul(FIX_3_072711026)) as u32;
        let tmp7 = (tmp7.wrapping_mul(FIX_1_501321110)) as u32;
        let z1 = z1.wrapping_mul((-FIX_0_899976223) as u32);
        let z2 = z2.wrapping_mul((-FIX_2_562915447) as u32);
        let z3 = z3.wrapping_mul((-FIX_1_961570560) as u32);
        let z4 = z4.wrapping_mul((-FIX_0_390180644) as u32);

        let z3 = z3.wrapping_add(z5);
        let z4 = z4.wrapping_add(z5);

        data[o + 7] = descale_u(tmp4.wrapping_add(z1).wrapping_add(z3), 9) as i16;
        data[o + 5] = descale_u(tmp5.wrapping_add(z2).wrapping_add(z4), 9) as i16;
        data[o + 3] = descale_u(tmp6.wrapping_add(z2).wrapping_add(z3), 9) as i16;
        data[o + 1] = descale_u(tmp7.wrapping_add(z1).wrapping_add(z4), 9) as i16;
    }
}

/// `ff_jpeg_fdct_islow_8` (libavcodec/jfdctint_template.c).
#[inline]
pub fn fdct_islow(data: &mut [i16; 64]) {
    row_fdct(data);
    for ctr in 0..8 {
        let i0 = ctr;
        let i1 = ctr + 8;
        let i2 = ctr + 16;
        let i3 = ctr + 24;
        let i4 = ctr + 32;
        let i5 = ctr + 40;
        let i6 = ctr + 48;
        let i7 = ctr + 56;
        let tmp0 = i32::from(data[i0]) + i32::from(data[i7]);
        let tmp7 = i32::from(data[i0]) - i32::from(data[i7]);
        let tmp1 = i32::from(data[i1]) + i32::from(data[i6]);
        let tmp6 = i32::from(data[i1]) - i32::from(data[i6]);
        let tmp2 = i32::from(data[i2]) + i32::from(data[i5]);
        let tmp5 = i32::from(data[i2]) - i32::from(data[i5]);
        let tmp3 = i32::from(data[i3]) + i32::from(data[i4]);
        let tmp4 = i32::from(data[i3]) - i32::from(data[i4]);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[i0] = descale(tmp10 + tmp11, 4) as i16;
        data[i4] = descale(tmp10 - tmp11, 4) as i16;

        let z1 = (tmp12 + tmp13).wrapping_mul(FIX_0_541196100) as u32;
        data[i2] = descale_u(
            z1.wrapping_add((tmp13.wrapping_mul(FIX_0_765366865)) as u32),
            17,
        ) as i16;
        data[i6] = descale_u(
            z1.wrapping_add((tmp12.wrapping_mul(-FIX_1_847759065)) as u32),
            17,
        ) as i16;

        let z1 = (tmp4 + tmp7) as u32;
        let z2 = (tmp5 + tmp6) as u32;
        let z3 = (tmp4 + tmp6) as u32;
        let z4 = (tmp5 + tmp7) as u32;
        let z5 = z3
            .wrapping_add(z4)
            .wrapping_mul(FIX_1_175875602 as u32);

        let tmp4 = (tmp4.wrapping_mul(FIX_0_298631336)) as u32;
        let tmp5 = (tmp5.wrapping_mul(FIX_2_053119869)) as u32;
        let tmp6 = (tmp6.wrapping_mul(FIX_3_072711026)) as u32;
        let tmp7 = (tmp7.wrapping_mul(FIX_1_501321110)) as u32;
        let z1 = z1.wrapping_mul((-FIX_0_899976223) as u32);
        let z2 = z2.wrapping_mul((-FIX_2_562915447) as u32);
        let z3 = z3.wrapping_mul((-FIX_1_961570560) as u32);
        let z4 = z4.wrapping_mul((-FIX_0_390180644) as u32);

        let z3 = z3.wrapping_add(z5);
        let z4 = z4.wrapping_add(z5);

        data[i7] = descale_u(tmp4.wrapping_add(z1).wrapping_add(z3), 17) as i16;
        data[i5] = descale_u(tmp5.wrapping_add(z2).wrapping_add(z4), 17) as i16;
        data[i3] = descale_u(tmp6.wrapping_add(z2).wrapping_add(z3), 17) as i16;
        data[i1] = descale_u(tmp7.wrapping_add(z1).wrapping_add(z4), 17) as i16;
    }
}

/// `ff_fdct248_islow_8` (libavcodec/jfdctint_template.c).
#[inline]
pub fn fdct248_islow(data: &mut [i16; 64]) {
    row_fdct(data);
    for ctr in 0..8 {
        let i0 = ctr;
        let i1 = ctr + 8;
        let i2 = ctr + 16;
        let i3 = ctr + 24;
        let i4 = ctr + 32;
        let i5 = ctr + 40;
        let i6 = ctr + 48;
        let i7 = ctr + 56;
        let tmp0 = i32::from(data[i0]) + i32::from(data[i1]);
        let tmp1 = i32::from(data[i2]) + i32::from(data[i3]);
        let tmp2 = i32::from(data[i4]) + i32::from(data[i5]);
        let tmp3 = i32::from(data[i6]) + i32::from(data[i7]);
        let tmp4 = i32::from(data[i0]) - i32::from(data[i1]);
        let tmp5 = i32::from(data[i2]) - i32::from(data[i3]);
        let tmp6 = i32::from(data[i4]) - i32::from(data[i5]);
        let tmp7 = i32::from(data[i6]) - i32::from(data[i7]);

        let tmp10 = tmp0 + tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let tmp13 = tmp0 - tmp3;

        data[i0] = descale(tmp10 + tmp11, 4) as i16;
        data[i4] = descale(tmp10 - tmp11, 4) as i16;

        let z1 = tmp12.wrapping_add(tmp13).wrapping_mul(FIX_0_541196100);
        data[i2] = descale(
            z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)),
            17,
        ) as i16;
        data[i6] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            17,
        ) as i16;

        let tmp10 = tmp4 + tmp7;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp5 - tmp6;
        let tmp13 = tmp4 - tmp7;

        data[i1] = descale(tmp10 + tmp11, 4) as i16;
        data[i5] = descale(tmp10 - tmp11, 4) as i16;

        let z1 = tmp12.wrapping_add(tmp13).wrapping_mul(FIX_0_541196100);
        data[i3] = descale(
            z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)),
            17,
        ) as i16;
        data[i7] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            17,
        ) as i16;
    }
}

// ---------------------------------------------------------------------------
// ildct_cmp comparison functions (libavcodec/me_cmp.c)
// ---------------------------------------------------------------------------

/// `vsad_intra8_c` (libavcodec/me_cmp.c).
fn vsad_intra8(s: &[u8], stride: usize, h: usize) -> i32 {
    let mut score = 0i32;
    for y in 1..h {
        let base = (y - 1) * stride;
        for x in 0..8 {
            score += (i32::from(s[base + x]) - i32::from(s[base + stride + x])).abs();
        }
    }
    score
}

/// `vsse_intra8_c` (libavcodec/me_cmp.c).
fn vsse_intra8(s: &[u8], stride: usize, h: usize) -> i32 {
    let mut score = 0i32;
    for y in 1..h {
        let base = (y - 1) * stride;
        for x in 0..8 {
            let d = i32::from(s[base + x]) - i32::from(s[base + stride + x]);
            score += d * d;
        }
    }
    score
}

/// `hadamard8_intra8x8_c` (libavcodec/me_cmp.c).
fn hadamard8_intra8x8(src: &[u8], stride: usize, h: usize) -> i32 {
    let _ = h;
    let mut temp = [0i32; 64];
    let mut sum = 0i32;
    for i in 0..8 {
        macro_rules! butterfly2 {
            ($o1:expr, $o2:expr, $i1:expr, $i2:expr) => {{
                let (a, b) = ($i1, $i2);
                $o1 = a + b;
                $o2 = a - b;
            }};
        }
        macro_rules! butterfly1 {
            ($x:expr, $y:expr) => {{
                let a = $x;
                let b = $y;
                $x = a + b;
                $y = a - b;
            }};
        }
        butterfly2!(temp[8 * i + 0], temp[8 * i + 1], i32::from(src[stride * i + 0]), i32::from(src[stride * i + 1]));
        butterfly2!(temp[8 * i + 2], temp[8 * i + 3], i32::from(src[stride * i + 2]), i32::from(src[stride * i + 3]));
        butterfly2!(temp[8 * i + 4], temp[8 * i + 5], i32::from(src[stride * i + 4]), i32::from(src[stride * i + 5]));
        butterfly2!(temp[8 * i + 6], temp[8 * i + 7], i32::from(src[stride * i + 6]), i32::from(src[stride * i + 7]));

        butterfly1!(temp[8 * i + 0], temp[8 * i + 2]);
        butterfly1!(temp[8 * i + 1], temp[8 * i + 3]);
        butterfly1!(temp[8 * i + 4], temp[8 * i + 6]);
        butterfly1!(temp[8 * i + 5], temp[8 * i + 7]);

        butterfly1!(temp[8 * i + 0], temp[8 * i + 4]);
        butterfly1!(temp[8 * i + 1], temp[8 * i + 5]);
        butterfly1!(temp[8 * i + 2], temp[8 * i + 6]);
        butterfly1!(temp[8 * i + 3], temp[8 * i + 7]);
    }
    for i in 0..8 {
        macro_rules! butterfly1 {
            ($x:expr, $y:expr) => {{
                let a = $x;
                let b = $y;
                $x = a + b;
                $y = a - b;
            }};
        }
        butterfly1!(temp[8 * 0 + i], temp[8 * 1 + i]);
        butterfly1!(temp[8 * 2 + i], temp[8 * 3 + i]);
        butterfly1!(temp[8 * 4 + i], temp[8 * 5 + i]);
        butterfly1!(temp[8 * 6 + i], temp[8 * 7 + i]);

        butterfly1!(temp[8 * 0 + i], temp[8 * 2 + i]);
        butterfly1!(temp[8 * 1 + i], temp[8 * 3 + i]);
        butterfly1!(temp[8 * 4 + i], temp[8 * 6 + i]);
        butterfly1!(temp[8 * 5 + i], temp[8 * 7 + i]);

        macro_rules! butterflya {
            ($x:expr, $y:expr) => {
                ($x + $y).abs() + ($x - $y).abs()
            };
        }
        sum += butterflya!(temp[8 * 0 + i], temp[8 * 4 + i])
            + butterflya!(temp[8 * 1 + i], temp[8 * 5 + i])
            + butterflya!(temp[8 * 2 + i], temp[8 * 6 + i])
            + butterflya!(temp[8 * 3 + i], temp[8 * 7 + i]);
    }
    sum -= (temp[8 * 0] + temp[8 * 4]).abs(); // -mean
    sum
}

/// The four `ildct_cmp[5]` functions reachable through `ff_set_cmp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IldctCmp {
    /// `FF_CMP_ZERO` (`zero_cmp`).
    Zero,
    /// `FF_CMP_SATD` (`hadamard8_intra8x8_c`).
    Hadamard,
    /// `FF_CMP_VSAD` (`vsad_intra8_c`).
    Vsad,
    /// `FF_CMP_VSSE` (`vsse_intra8_c`).
    Vsse,
}

impl IldctCmp {
    /// `ff_set_cmp(&mecc, ildct_cmp, type, 0)` followed by the
    /// `!ildct_cmp[5]` check in `dvvideo_encode_init`.
    #[must_use]
    pub fn from_type(type_: i32) -> Option<Self> {
        match type_ & 0xff {
            FF_CMP_ZERO => Some(Self::Zero),
            FF_CMP_SATD => Some(Self::Hadamard),
            FF_CMP_VSAD => Some(Self::Vsad),
            FF_CMP_VSSE => Some(Self::Vsse),
            _ => None,
        }
    }

    /// Evaluate the comparison function on `s` (the `blk1` argument; the
    /// C code passes `blk2 = NULL` and every reachable function ignores it).
    #[must_use]
    pub fn eval(self, s: &[u8], off: usize, stride: usize, h: usize) -> i32 {
        match self {
            Self::Zero => 0,
            Self::Hadamard => hadamard8_intra8x8(&s[off..], stride, h),
            Self::Vsad => vsad_intra8(&s[off..], stride, h),
            Self::Vsse => vsse_intra8(&s[off..], stride, h),
        }
    }
}

// ---------------------------------------------------------------------------
// Class number / quantization (libavcodec/dvenc.c)
// ---------------------------------------------------------------------------

/// `dv_set_class_number_sd` (libavcodec/dvenc.c).
fn dv_set_class_number_sd(
    quant_deadzone: i32,
    blk: &[i16; 64],
    bi: &mut EncBlockInfo,
    zigzag_scan: &[u8; 64],
    weight: &[i32; 64],
    bias: i32,
) -> i32 {
    /* improved FFmpeg method */
    let classes = [-1i32, -1, 255, 0xffff];
    let mut max = classes[0];
    let mut prev: usize = 0;
    let deadzone = quant_deadzone as u32;
    let threshold = 2u32.wrapping_mul(deadzone);

    bi.mb[0] = blk[0];

    let mut i: usize = 0;
    for area in 0..4 {
        bi.prev[area] = prev as i32;
        bi.bit_size[area] = 1; // 4 areas 4 bits for EOB :)
        i = MB_AREA_START[area];
        while i < MB_AREA_START[area + 1] {
            let level = i32::from(blk[usize::from(zigzag_scan[i])]);

            if (level as u32).wrapping_add(deadzone) > threshold {
                bi.sign[i] = ((level >> 31) & 1) as u8;
                /* Weight it and shift down into range, adding for rounding.
                 * The extra division by a factor of 2^4 reverses the 8x
                 * expansion of the DCT AND the 2x doubling of the weights. */
                let level = level
                    .abs()
                    .wrapping_mul(weight[i])
                    .wrapping_add(1 << (DV_WEIGHT_BITS + 3))
                    >> (DV_WEIGHT_BITS + 4);
                if level == 0 {
                    i += 1;
                    continue;
                }
                bi.mb[i] = level as i16;
                if level > max {
                    max = level;
                }
                bi.bit_size[area] += dv_rl2vlc_size((i - prev - 1) as i32, level) as i32;
                bi.next[prev] = i as u8;
                prev = i;
            }
            i += 1;
        }
    }
    bi.next[prev] = i as u8;
    let mut cno: i32 = 0;
    while max > classes[cno as usize] {
        cno += 1;
    }

    bi.cno = cno + bias;

    if bi.cno >= 3 {
        bi.cno = 3;
        prev = 0;
        i = bi.next[prev] as usize;
        for area in 0..4 {
            bi.prev[area] = prev as i32;
            bi.bit_size[area] = 1; // 4 areas 4 bits for EOB :)
            while i < MB_AREA_START[area + 1] {
                bi.mb[i] >>= 1;

                if bi.mb[i] != 0 {
                    bi.bit_size[area] += dv_rl2vlc_size((i - prev - 1) as i32, i32::from(bi.mb[i])) as i32;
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

/// `dv_set_class_number_hd` (libavcodec/dvenc.c).
fn dv_set_class_number_hd(
    blk: &[i16; 64],
    bi: &mut EncBlockInfo,
    zigzag_scan: &[u8; 64],
    weight: &[i32; 64],
    bias: i32,
) {
    let _ = bias;
    let mut max: i32 = 0;

    /* the first quantization (none at all) */
    bi.area_q[0] = 1;

    /* weigh AC components and store to save[] */
    let mut i = 0;
    while i < 64 {
        /* get the AC component (in zig-zag order) */
        let level0 = i32::from(blk[usize::from(zigzag_scan[i])]);
        let level1 = i32::from(blk[usize::from(zigzag_scan[i + 1])]);

        /* extract sign and make it the lowest bit */
        bi.sign[i] = ((level0 >> 31) & 1) as u8;
        bi.sign[i + 1] = ((level1 >> 31) & 1) as u8;

        /* take absolute value of the level */
        let level0 = level0.abs();
        let level1 = level1.abs();

        /* weigh it */
        let level0 = level0
            .wrapping_mul(weight[i])
            .wrapping_add(4096)
            .wrapping_add(1 << 17)
            >> 18;
        let level1 = level1
            .wrapping_mul(weight[i + 1])
            .wrapping_add(4096)
            .wrapping_add(1 << 17)
            >> 18;

        /* save unquantized value */
        bi.save[i] = level0 as i16;
        bi.save[i + 1] = level1 as i16;

        /* find max component */
        if i32::from(bi.save[i]) > max {
            max = i32::from(bi.save[i]);
        }
        if i32::from(bi.save[i + 1]) > max {
            max = i32::from(bi.save[i + 1]);
        }
        i += 2;
    }

    /* copy DC component */
    bi.mb[0] = blk[0];

    /* the EOB code is 4 bits */
    bi.bit_size[0] = 4;
    bi.bit_size[1] = 0;
    bi.bit_size[2] = 0;
    bi.bit_size[3] = 0;

    /* ensure that no AC coefficients are cut off */
    bi.min_qlevel = (max + 256) >> 8;

    bi.area_q[0] = 25; /* set to an "impossible" value */
    bi.cno = 0;
}

/// `dv100_quantize` (libavcodec/dvenc.c).
#[inline]
fn dv100_quantize(level: i32, qsinv: i32) -> i32 {
    /* this code is equivalent to */
    /* return (level + qs/2) / qs; */
    level
        .wrapping_mul(qsinv)
        .wrapping_add(1024)
        .wrapping_add(1 << (DV100_QSTEP_BITS - 1))
        >> DV100_QSTEP_BITS
}

/// `dv100_actual_quantize` (libavcodec/dvenc.c).
fn dv100_actual_quantize(b: &mut EncBlockInfo, qlevel: usize) -> i32 {
    let qno = i32::from(DV100_QLEVELS[qlevel] >> 2);
    let cno = i32::from(DV100_QLEVELS[qlevel] & 0x3);

    if b.area_q[0] == qno && b.cno == cno {
        return b.bit_size[0];
    }

    let qsinv = DV100_QSTEP_INV[qno as usize];

    /* record the new qstep */
    b.area_q[0] = qno;
    b.cno = cno;

    /* reset encoded size (EOB = 4 bits) */
    b.bit_size[0] = 4;

    /* visit nonzero components and quantize */
    let mut prev: usize = 0;
    let mut k = 1;
    while k < 64 {
        /* quantize */
        let mut ac = dv100_quantize(i32::from(b.save[k]), qsinv) >> cno;
        if ac != 0 {
            if ac > 255 {
                ac = 255;
            }
            b.mb[k] = ac as i16;
            b.bit_size[0] += dv_rl2vlc_size((k - prev - 1) as i32, ac) as i32;
            b.next[prev] = k as u8;
            prev = k;
        }
        k += 1;
    }
    b.next[prev] = k as u8;

    b.bit_size[0]
}

/// `dv_guess_qnos_hd` (libavcodec/dvenc.c).
fn dv_guess_qnos_hd(blks: &mut [EncBlockInfo], qnos: &mut [i32; 5]) {
    let mut min_qlevel = [0i32; 5];
    let mut qlevels = [0i32; 5];
    let mut size = [0i32; 5];
    let mut size_cache = [[0u16; DV100_NUM_QLEVELS]; 5 * 8];

    /* get minimum qlevels */
    for i in 0..5 {
        min_qlevel[i] = 1;
        for j in 0..8 {
            if blks[8 * i + j].min_qlevel > min_qlevel[i] {
                min_qlevel[i] = blks[8 * i + j].min_qlevel;
            }
        }
    }

    /* initialize sizes */
    for i in 0..5 {
        qlevels[i] = DV100_STARTING_QNO;
        if qlevels[i] < min_qlevel[i] {
            qlevels[i] = min_qlevel[i];
        }

        qnos[i] = i32::from(DV100_QLEVELS[qlevels[i] as usize] >> 2);
        size[i] = 0;
        for j in 0..8 {
            size_cache[8 * i + j][qlevels[i] as usize] =
                dv100_actual_quantize(&mut blks[8 * i + j], qlevels[i] as usize) as u16;
            size[i] += i32::from(size_cache[8 * i + j][qlevels[i] as usize]);
        }
    }

    /* must we go coarser? */
    if size.iter().sum::<i32>() > VS_TOTAL_AC_BITS_HD {
        let mut largest = (size[0] % 5) as usize; /* 'random' number */
        let mut qlevels_done = 0;

        loop {
            /* find the macroblock with the lowest qlevel */
            for i in 0..5 {
                if qlevels[i] < qlevels[largest] {
                    largest = i;
                }
            }

            let i = largest;
            /* ensure that we don't enter infinite loop */
            largest = (largest + 1) % 5;

            /* quantize a little bit more */
            qlevels[i] += DV100_QLEVEL_INC;
            if qlevels[i] > DV100_NUM_QLEVELS as i32 - 1 {
                qlevels[i] = DV100_NUM_QLEVELS as i32 - 1;
                qlevels_done += 1;
            }

            qnos[i] = i32::from(DV100_QLEVELS[qlevels[i] as usize] >> 2);
            size[i] = 0;

            /* for each block */
            for j in 0..8 {
                /* accumulate block size into macroblock */
                if size_cache[8 * i + j][qlevels[i] as usize] == 0 {
                    /* it is safe to use actual_quantize() here because we only go from finer to coarser,
                       and it saves the final actual_quantize() down below */
                    size_cache[8 * i + j][qlevels[i] as usize] =
                        dv100_actual_quantize(&mut blks[8 * i + j], qlevels[i] as usize) as u16;
                }
                size[i] += i32::from(size_cache[8 * i + j][qlevels[i] as usize]);
            } /* for each block */

            if !(VS_TOTAL_AC_BITS_HD < size.iter().sum::<i32>() && qlevels_done < 5) {
                break;
            }
        }
        /* can we go finer? */
    } else if DV100_ENABLE_FINER && size.iter().sum::<i32>() < VS_TOTAL_AC_BITS_HD {
        let mut largest = (size[0] % 5) as usize; /* 'random' number */

        while qlevels[0] > min_qlevel[0]
            || qlevels[1] > min_qlevel[1]
            || qlevels[2] > min_qlevel[2]
            || qlevels[3] > min_qlevel[3]
            || qlevels[4] > min_qlevel[4]
        {
            /* find the macroblock with the highest qlevel */
            for i in 0..5 {
                if qlevels[i] > min_qlevel[i] && qlevels[i] > qlevels[largest] {
                    largest = i;
                }
            }

            let i = largest;

            /* ensure that we don't enter infinite loop */
            largest = (largest + 1) % 5;

            if qlevels[i] <= min_qlevel[i] {
                /* can't unquantize any more */
                continue;
            }
            /* quantize a little bit less */
            let save_qlevel = qlevels[i];
            qlevels[i] -= DV100_QLEVEL_INC;
            if qlevels[i] < min_qlevel[i] {
                qlevels[i] = min_qlevel[i];
            }

            qnos[i] = i32::from(DV100_QLEVELS[qlevels[i] as usize] >> 2);

            size[i] = 0;

            /* for each block */
            for j in 0..8 {
                /* accumulate block size into macroblock */
                if size_cache[8 * i + j][qlevels[i] as usize] == 0 {
                    size_cache[8 * i + j][qlevels[i] as usize] =
                        dv100_actual_quantize(&mut blks[8 * i + j], qlevels[i] as usize) as u16;
                }
                size[i] += i32::from(size_cache[8 * i + j][qlevels[i] as usize]);
            } /* for each block */

            /* did we bust the limit? */
            if VS_TOTAL_AC_BITS_HD < size.iter().sum::<i32>() {
                /* go back down and exit */
                qlevels[i] = save_qlevel;
                qnos[i] = i32::from(DV100_QLEVELS[qlevels[i] as usize] >> 2);
                break;
            }
        }
    }

    /* now do the actual quantization */
    for i in 0..5 {
        /* for each block */
        size[i] = 0;
        for j in 0..8 {
            /* accumulate block size into macroblock */
            size[i] += dv100_actual_quantize(&mut blks[8 * i + j], qlevels[i] as usize);
        } /* for each block */
    }
}

/// `dv_guess_qnos` (libavcodec/dvenc.c).
fn dv_guess_qnos(blks: &mut [EncBlockInfo], qnos: &mut [i32; 5]) {
    let mut size = [1i32 << 24; 5];
    loop {
        let mut b_idx: usize = 0;
        for i in 0..5 {
            if qnos[i] == 0 {
                continue;
            }

            qnos[i] -= 1;
            size[i] = 0;
            for _j in 0..6 {
                let b = &mut blks[b_idx];
                b_idx += 1;
                for a in 0..4 {
                    if b.area_q[a]
                        != i32::from(
                            FF_DV_QUANT_SHIFTS
                                [(qnos[i] + i32::from(FF_DV_QUANT_OFFSET[b.cno as usize])) as usize][a],
                        )
                    {
                        b.bit_size[a] = 1; // 4 areas 4 bits for EOB :)
                        b.area_q[a] += 1;
                        let mut prev = b.prev[a] as usize;
                        let mut k = b.next[prev] as usize;
                        while k < MB_AREA_START[a + 1] {
                            b.mb[k] >>= 1;
                            if b.mb[k] != 0 {
                                b.bit_size[a] +=
                                    dv_rl2vlc_size((k - prev - 1) as i32, i32::from(b.mb[k])) as i32;
                                prev = k;
                            } else {
                                if b.next[k] as usize >= MB_AREA_START[a + 1] && b.next[k] < 64 {
                                    let mut a2 = a + 1;
                                    while b.next[k] as usize >= MB_AREA_START[a2 + 1] {
                                        b.prev[a2] = prev as i32;
                                        a2 += 1;
                                    }
                                    debug_assert!(a2 < 4);
                                    debug_assert!(b.mb[b.next[k] as usize] != 0);
                                    let add = dv_rl2vlc_size(
                                        (b.next[k] as usize - prev - 1) as i32,
                                        i32::from(b.mb[b.next[k] as usize]),
                                    ) - dv_rl2vlc_size(
                                        (b.next[k] as usize - k - 1) as i32,
                                        i32::from(b.mb[b.next[k] as usize]),
                                    );
                                    b.bit_size[a2] += add as i32;
                                    debug_assert!(b.prev[a2] == k as i32
                                        && (a2 + 1 >= 4 || b.prev[a2 + 1] != k as i32));
                                    b.prev[a2] = prev as i32;
                                }
                                let nk = b.next[k];
                                b.next[prev] = nk;
                            }
                            k = b.next[k] as usize;
                        }
                        b.prev[a + 1] = prev as i32;
                    }
                    size[i] += b.bit_size[a];
                }
            }
            if VS_TOTAL_AC_BITS >= size.iter().sum::<i32>() {
                return;
            }
        }
        if qnos[0] | qnos[1] | qnos[2] | qnos[3] | qnos[4] == 0 {
            break;
        }
    }

    let mut a: i32 = 2;
    while a == 2 || VS_TOTAL_AC_BITS < size[0] {
        let mut b_idx: usize = 0;
        size[0] = 5 * 6 * 4; // EOB
        for _j in 0..6 * 5 {
            let b = &mut blks[b_idx];
            b_idx += 1;
            let mut prev = b.prev[0] as usize;
            let mut k = b.next[prev] as usize;
            while k < 64 {
                if i32::from(b.mb[k]) < a && i32::from(b.mb[k]) > -a {
                    let nk = b.next[k];
                    b.next[prev] = nk;
                } else {
                    size[0] += dv_rl2vlc_size((k - prev - 1) as i32, i32::from(b.mb[k])) as i32;
                    prev = k;
                }
                k = b.next[k] as usize;
            }
        }
        a += a;
    }
}

/// `dv_revise_cnos` (libavcodec/dvenc.c).
fn dv_revise_cnos(dif: &mut [u8], blk: &[EncBlockInfo], profile: &AVDVProfile) {
    for mb_index in 0..5 {
        let mut data = mb_index * 80 + 4;
        for i in 0..profile.bpm as usize {
            /* zero out the class number */
            dif[data + 1] &= 0xCF;
            /* add the new one */
            dif[data + 1] |= (blk[profile.bpm as usize * mb_index + i].cno << 4) as u8;

            data += usize::from(profile.block_sizes[i] >> 3);
        }
    }
}

/// `dv_guess_dct_mode` (libavcodec/dvenc.c).
#[inline]
fn dv_guess_dct_mode(ildct: Option<IldctCmp>, data: &[u8], off: usize, linesize: usize) -> i32 {
    if let Some(cmp) = ildct {
        let ps = cmp.eval(data, off, linesize, 8) - 400;
        if ps > 0 {
            let is = cmp.eval(data, off, linesize * 2, 4)
                + cmp.eval(data, off + linesize, linesize * 2, 4);
            return i32::from(ps > is);
        }
    }
    0
}

/// `dv_encode_ac` (libavcodec/dvenc.c).
///
/// `pbs[start..end]` is the pool of `PutBitContext` cells; the returned
/// value is the index of the final `pb` (the C function returns a pointer).
#[inline]
fn dv_encode_ac(
    bi: &mut EncBlockInfo,
    pbs: &mut [PutBitContext],
    start: usize,
    end: usize,
    buf: &mut [u8],
) -> usize {
    let mut pb = start;
    let mut size = i32::from(bi.partial_bit_count);
    let mut vlc = bi.partial_bit_buffer;

    bi.partial_bit_count = 0;
    bi.partial_bit_buffer = 0;
    loop {
        /* Find suitable storage space */
        loop {
            let bits_left = put_bits_left(&pbs[pb]);
            if size <= bits_left {
                break;
            }
            if bits_left != 0 {
                size -= bits_left;
                put_bits(&mut pbs[pb], buf, bits_left, u64::from(vlc >> size as u32));
                vlc = av_zero_extend(vlc, size as u32);
            }
            if pb + 1 >= end {
                bi.partial_bit_count = size as u8;
                bi.partial_bit_buffer = vlc;
                return pb;
            }
            pb += 1;
        }

        /* Store VLC */
        put_bits(&mut pbs[pb], buf, size, u64::from(vlc));

        if bi.cur_ac >= 64 {
            break;
        }

        /* Construct the next VLC */
        let prev = bi.cur_ac as usize;
        bi.cur_ac = i32::from(bi.next[prev]);
        if bi.cur_ac < 64 {
            let (v, s) = dv_rl2vlc(
                bi.cur_ac - prev as i32 - 1,
                i32::from(bi.mb[bi.cur_ac as usize]),
                u32::from(bi.sign[bi.cur_ac as usize]),
            );
            size = s as i32;
            vlc = v;
        } else {
            size = 4;
            vlc = 6; /* End Of Block stamp */
        }
    }
    pb
}

/// `dv_init_enc_block` (libavcodec/dvenc.c).
#[inline]
fn dv_init_enc_block(
    fdct: FdctKind,
    is_hd: bool,
    height: i32,
    ildct: Option<IldctCmp>,
    quant_deadzone: i32,
    bi: &mut EncBlockInfo,
    data: Option<(&[u8], usize)>,
    linesize: usize,
    chroma: usize,
) -> i32 {
    let mut blk = [0i16; 64];

    bi.area_q = [0; 4];
    bi.partial_bit_count = 0;
    bi.partial_bit_buffer = 0;
    bi.cur_ac = 0;

    if let Some((plane, off)) = data {
        if is_hd {
            get_pixels(&mut blk, plane, off, linesize * (1 << bi.dct_mode as usize));
            fdct.fdct(&mut blk);
        } else {
            bi.dct_mode = dv_guess_dct_mode(ildct, plane, off, linesize);
            get_pixels(&mut blk, plane, off, linesize);
            if bi.dct_mode != 0 {
                fdct.fdct248(&mut blk);
            } else {
                fdct.fdct(&mut blk);
            }
        }
    } else {
        /* We rely on the fact that encoding all zeros leads to an immediate EOB,
           which is precisely what the spec calls for in the "dummy" blocks. */
        blk = [0; 64];
        bi.dct_mode = 0;
    }

    if is_hd {
        let weights = if height == 1080 {
            &DV_WEIGHT_1080[chroma]
        } else {
            &DV_WEIGHT_720[chroma]
        };
        dv_set_class_number_hd(&blk, bi, &FF_ZIGZAG_DIRECT, weights, DV100_MIN_BIAS + chroma as i32 * DV100_CHROMA_BIAS);
    } else if bi.dct_mode != 0 {
        dv_set_class_number_sd(
            quant_deadzone,
            &blk,
            bi,
            &FF_DV_ZIGZAG248_DIRECT,
            &DV_WEIGHT_248,
            chroma as i32,
        );
    } else {
        dv_set_class_number_sd(
            quant_deadzone,
            &blk,
            bi,
            &FF_ZIGZAG_DIRECT,
            &DV_WEIGHT_88,
            chroma as i32,
        );
    }

    bi.bit_size[0] + bi.bit_size[1] + bi.bit_size[2] + bi.bit_size[3]
}

/// `dv_encode_video_segment` (libavcodec/dvenc.c).
fn dv_encode_video_segment(
    sys: &AVDVProfile,
    fdct: FdctKind,
    ildct: Option<IldctCmp>,
    quant_deadzone: i32,
    buf: &mut [u8],
    work_chunk: &DvWorkChunk,
    frame: &DvFrame,
) {
    let mut enc_blks: [EncBlockInfo; 5 * DV_MAX_BPM] =
        [EncBlockInfo::default(); 5 * DV_MAX_BPM];
    let mut pbs: [PutBitContext; 5 * DV_MAX_BPM] =
        [PutBitContext::default(); 5 * DV_MAX_BPM];
    let mut vs_bit_size: i32 = 0;
    let mut qnos = [0i32; 5];

    let hd = dv_profile_is_hd(sys);
    let dif_start: usize = usize::from(work_chunk.buf_offset) * 80;
    let mut p: usize = dif_start;
    let mut enc_blk: usize = 0;
    for mb_index in 0..5 {
        let (mb_x, mb_y) = dv_calculate_mb_xy(sys, buf, work_chunk, mb_index);

        qnos[mb_index] = if hd { 1 } else { 15 };

        let y_off = (mb_y as usize * frame.linesize[0] + mb_x as usize) * 8;
        let linesize = frame.linesize[0];

        let dct_mode = if sys.height == 1080 && mb_y < 134 {
            dv_guess_dct_mode(ildct, frame.data[0], y_off, linesize)
        } else {
            0
        };
        enc_blks[enc_blk].dct_mode = dct_mode;
        for i in 1..8 {
            enc_blks[enc_blk + i].dct_mode = dct_mode;
        }

        /* initializing luminance blocks */
        let y_stride = if sys.pix_fmt == AV_PIX_FMT_YUV420P
            || (sys.pix_fmt == AV_PIX_FMT_YUV411P && mb_x >= 704 / 8)
            || (sys.height >= 720 && mb_y != 134)
        {
            linesize * (1 << (3 * i32::from(dct_mode == 0)))
        } else {
            16
        };
        let y_ptr = y_off;

        if sys.video_stype == 4 {
            /* SD 422 */
            vs_bit_size += dv_init_enc_block(
                fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk + 0],
                Some((frame.data[0], y_ptr)), linesize, 0,
            );
            vs_bit_size += dv_init_enc_block(
                fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk + 1],
                None, linesize, 0,
            );
            vs_bit_size += dv_init_enc_block(
                fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk + 2],
                Some((frame.data[0], y_ptr + 8)), linesize, 0,
            );
            vs_bit_size += dv_init_enc_block(
                fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk + 3],
                None, linesize, 0,
            );
        } else {
            vs_bit_size += dv_init_enc_block(
                fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk + 0],
                Some((frame.data[0], y_ptr)), linesize, 0,
            );
            vs_bit_size += dv_init_enc_block(
                fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk + 1],
                Some((frame.data[0], y_ptr + 8)), linesize, 0,
            );
            vs_bit_size += dv_init_enc_block(
                fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk + 2],
                Some((frame.data[0], y_ptr + y_stride)), linesize, 0,
            );
            vs_bit_size += dv_init_enc_block(
                fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk + 3],
                Some((frame.data[0], y_ptr + 8 + y_stride)), linesize, 0,
            );
        }
        enc_blk += 4;

        /* initializing chrominance blocks */
        let c_offset = ((mb_y >> i32::from(sys.pix_fmt == AV_PIX_FMT_YUV420P)) as usize
            * frame.linesize[1]
            + (mb_x >> if sys.pix_fmt == AV_PIX_FMT_YUV411P { 2 } else { 1 }) as usize)
            * 8;
        for j in (1..=2).rev() {
            let mut c_ptr = c_offset;
            let mut c_linesize = frame.linesize[j];
            let c_y_stride = if mb_y == 134 {
                8
            } else {
                frame.linesize[j] * (1 << (3 * i32::from(enc_blks[enc_blk].dct_mode == 0)))
            };
            if sys.pix_fmt == AV_PIX_FMT_YUV411P && mb_x >= 704 / 8 {
                // C uses LOCAL_ALIGNED_8(uint8_t, scratch, [128]) and the
                // hadamard8_intra8x8_c comparison ignores `h`, so the SATD
                // path over-reads up to ~248 bytes. The over-read is stack
                // garbage in C but provably does not change the dct_mode
                // decision (the C oracle is byte-deterministic across runs);
                // zero-padding keeps the Rust port safe and equivalent.
                let mut scratch = [0u8; 512];
                let mut b = 0;
                for _i in 0..8 {
                    let d = c_ptr + c_linesize * 8;
                    scratch[b] = frame.data[j][c_ptr];
                    scratch[b + 1] = frame.data[j][c_ptr + 1];
                    scratch[b + 2] = frame.data[j][c_ptr + 2];
                    scratch[b + 3] = frame.data[j][c_ptr + 3];
                    scratch[b + 4] = frame.data[j][d];
                    scratch[b + 5] = frame.data[j][d + 1];
                    scratch[b + 6] = frame.data[j][d + 2];
                    scratch[b + 7] = frame.data[j][d + 3];
                    c_ptr += c_linesize;
                    b += 16;
                }
                c_linesize = 16;
                vs_bit_size += dv_init_enc_block(
                    fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk],
                    Some((&scratch, 0)), c_linesize, 1,
                );
                enc_blk += 1;
                if sys.bpm == 8 {
                    vs_bit_size += dv_init_enc_block(
                        fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk],
                        Some((&scratch, c_y_stride)), c_linesize, 1,
                    );
                    enc_blk += 1;
                }
            } else {
                vs_bit_size += dv_init_enc_block(
                    fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk],
                    Some((frame.data[j], c_ptr)), c_linesize, 1,
                );
                enc_blk += 1;
                if sys.bpm == 8 {
                    vs_bit_size += dv_init_enc_block(
                        fdct, hd, sys.height, ildct, quant_deadzone, &mut enc_blks[enc_blk],
                        Some((frame.data[j], c_ptr + c_y_stride)), c_linesize, 1,
                    );
                    enc_blk += 1;
                }
            }
        }
    }

    if hd {
        /* unconditional */
        dv_guess_qnos_hd(&mut enc_blks, &mut qnos);
    } else if VS_TOTAL_AC_BITS < vs_bit_size {
        dv_guess_qnos(&mut enc_blks, &mut qnos);
    }

    /* DIF encoding process */
    let bpm = sys.bpm as usize;
    let mut j: usize = 0;
    let mut qnosp: usize = 0;
    while j < 5 * bpm {
        let start_mb = j;

        buf[p + 3] = qnos[qnosp] as u8;
        qnosp += 1;
        p += 4;

        /* First pass over individual cells only */
        for i in 0..bpm {
            let sz = usize::from(sys.block_sizes[i] >> 3);

            init_put_bits(&mut pbs[j], p, sz);
            put_sbits(
                &mut pbs[j],
                buf,
                9,
                ((i32::from(enc_blks[j].mb[0]) >> 3) - 1024 + 2) >> 2,
            );
            put_bits(
                &mut pbs[j],
                buf,
                1,
                if hd && i != 0 { 1 } else { enc_blks[j].dct_mode as u64 },
            );
            put_bits(&mut pbs[j], buf, 2, enc_blks[j].cno as u64);

            dv_encode_ac(&mut enc_blks[j], &mut pbs, j, j + 1, buf);
            p += sz;
            j += 1;
        }

        /* Second pass over each MB space */
        let mut pb = start_mb;
        for i in 0..bpm {
            if enc_blks[start_mb + i].partial_bit_count != 0 {
                pb = dv_encode_ac(
                    &mut enc_blks[start_mb + i],
                    &mut pbs,
                    pb,
                    start_mb + bpm,
                    buf,
                );
            }
        }
    }

    /* Third and final pass over the whole video segment space */
    let mut pb: usize = 0;
    for j in 0..5 * bpm {
        if enc_blks[j].partial_bit_count != 0 {
            pb = dv_encode_ac(&mut enc_blks[j], &mut pbs, pb, bpm * 5, buf);
        }
        if enc_blks[j].partial_bit_count != 0 {
            // av_log(avctx, AV_LOG_ERROR, "ac bitstream overflow\n");
        }
    }

    for j in 0..5 * bpm {
        flush_put_bits(&mut pbs[j], buf);
        let left = put_bytes_left(&pbs[j], false);
        buf[pbs[j].buf_ptr..pbs[j].buf_ptr + left].fill(0xff);
    }

    if hd {
        dv_revise_cnos(&mut buf[dif_start..], &enc_blks, sys);
    }
}

/// `dv_write_pack` (libavcodec/dvenc.c).
fn dv_write_pack(pack_id: u8, c: &DvEncContext, frame: &DvFrame, buf: &mut [u8]) -> usize {
    let mut aspect: u8 = 0;
    let apt: u8 = u8::from(c.sys.pix_fmt != AV_PIX_FMT_YUV420P);
    let fs = if c.params.height >= 720 {
        if c.params.height == 720 || frame.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0 {
            0x40
        } else {
            0x00
        }
    } else if frame.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0 {
        0x00
    } else {
        0x40
    };

    if dv_profile_is_hd(c.sys)
        || (av_q2d(c.params.sample_aspect_ratio) * f64::from(c.params.width)
            / f64::from(c.params.height)
            * 10.0) as i32
            >= 17
    {
        /* HD formats are always 16:9 */
        aspect = 0x02;
    }

    buf[0] = pack_id;
    match pack_id {
        DV_HEADER525 | DV_HEADER625 => {
            /* I can't imagine why these two weren't defined as real */
            /* packs in SMPTE314M -- they definitely look like ones */
            buf[1] = 0xf8 | (apt & 0x07); /* APT: Track application ID */
            buf[2] = (0 << 7) | (0x0f << 3) | (apt & 0x07); /* AP1 */
            buf[3] = (0 << 7) | (0x0f << 3) | (apt & 0x07); /* AP2 */
            buf[4] = (0 << 7) | (0x0f << 3) | (apt & 0x07); /* AP3 */
        }
        DV_VIDEO_SOURCE => {
            buf[1] = 0xff; /* reserved -- always 1 */
            buf[2] = (1 << 7) | (1 << 6) | (3 << 4) | 0xf;
            buf[3] = (3 << 6) | ((c.sys.dsf as u8) << 5) | (c.sys.video_stype as u8);
            buf[4] = 0xff; /* VISC: 0xff -- no information */
        }
        DV_VIDEO_CONTROL => {
            buf[1] = (0 << 6) | 0x3f; /* CGMS 0 -- free */
            buf[2] = 0xc8 | aspect;
            buf[3] = (1 << 7) | fs | (1 << 5) | (1 << 4) | 0xc;
            buf[4] = 0xff; /* reserved -- always 1 */
        }
        _ => {
            buf[1] = 0xff;
            buf[2] = 0xff;
            buf[3] = 0xff;
            buf[4] = 0xff;
        }
    }
    5
}

/// `dv_write_dif_id` (libavcodec/dvenc.c).
fn dv_write_dif_id(t: u8, chan_num: u8, seq_num: u8, dif_num: u8, buf: &mut [u8]) -> usize {
    let fsc = chan_num & 1;
    let fsp = 1 - (chan_num >> 1);

    buf[0] = t; /* Section type */
    buf[1] = (seq_num << 4) | (fsc << 3) | (fsp << 2) | 3;
    buf[2] = dif_num; /* DIF block number Video: 0-134, Audio: 0-8 */
    3
}

/// `dv_write_ssyb_id` (libavcodec/dvenc.c).
fn dv_write_ssyb_id(syb_num: u8, fr: u8, buf: &mut [u8]) -> usize {
    if syb_num == 0 || syb_num == 6 {
        buf[0] = (fr << 7) | (0 << 4) | 0x0f;
    } else if syb_num == 11 {
        buf[0] = (fr << 7) | 0x7f;
    } else {
        buf[0] = (fr << 7) | (0 << 4) | 0x0f;
    }
    buf[1] = 0xf0 | (syb_num & 0x0f); /* SSYB number 0 - 11 */
    buf[2] = 0xff; /* reserved -- always 1 */
    3
}

/// `dv_format_frame` (libavcodec/dvenc.c).
fn dv_format_frame(c: &DvEncContext, frame: &DvFrame, buf: &mut [u8]) {
    /* We work with 720p frames split in half. The odd half-frame is chan 2,3 */
    let chan_offset =
        2 * usize::from(c.sys.height == 720 && c.frame_num & 1 != 0) as u8;
    let mut p: usize = 0;
    for chan in 0..c.sys.n_difchan as usize {
        for i in 0..c.sys.difseg_size as usize {
            buf[p..p + 80 * 6].fill(0xff); /* first 6 DIF blocks are for control data */

            /* DV header: 1DIF */
            p += dv_write_dif_id(
                DV_SECT_HEADER,
                chan as u8 + chan_offset,
                i as u8,
                0,
                &mut buf[p..],
            );
            p += dv_write_pack(
                if c.sys.dsf != 0 { DV_HEADER625 } else { DV_HEADER525 },
                c,
                frame,
                &mut buf[p..],
            );
            p += 72; /* unused bytes */

            /* DV subcode: 2DIFs */
            for j in 0..2 {
                p += dv_write_dif_id(
                    DV_SECT_SUBCODE,
                    chan as u8 + chan_offset,
                    i as u8,
                    j as u8,
                    &mut buf[p..],
                );
                for k in 0..6 {
                    p += dv_write_ssyb_id(
                        k as u8,
                        u8::from(i < c.sys.difseg_size as usize / 2),
                        &mut buf[p..],
                    ) + 5;
                }
                p += 29; /* unused bytes */
            }

            /* DV VAUX: 3DIFS */
            for j in 0..3 {
                p += dv_write_dif_id(
                    DV_SECT_VAUX,
                    chan as u8 + chan_offset,
                    i as u8,
                    j as u8,
                    &mut buf[p..],
                );
                p += dv_write_pack(DV_VIDEO_SOURCE, c, frame, &mut buf[p..]);
                p += dv_write_pack(DV_VIDEO_CONTROL, c, frame, &mut buf[p..]);
                p += 7 * 5;
                p += dv_write_pack(DV_VIDEO_SOURCE, c, frame, &mut buf[p..]);
                p += dv_write_pack(DV_VIDEO_CONTROL, c, frame, &mut buf[p..]);
                p += 4 * 5 + 2; /* unused bytes */
            }

            /* DV Audio/Video: 135 Video DIFs + 9 Audio DIFs */
            for j in 0..135 {
                if j % 15 == 0 {
                    buf[p..p + 80].fill(0xff);
                    p += dv_write_dif_id(
                        DV_SECT_AUDIO,
                        chan as u8 + chan_offset,
                        i as u8,
                        (j / 15) as u8,
                        &mut buf[p..],
                    );
                    p += 77; /* audio control & shuffled PCM audio */
                }
                p += dv_write_dif_id(
                    DV_SECT_VIDEO,
                    chan as u8 + chan_offset,
                    i as u8,
                    j as u8,
                    &mut buf[p..],
                );
                p += 77; /* 1 video macroblock */
            }
        }
    }
    debug_assert_eq!(p, c.sys.frame_size as usize);
}

/// FDCT selection (`ff_fdctdsp_init`, libavcodec/fdctdsp.c).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FdctKind {
    /// `ff_jpeg_fdct_islow_8` / `ff_fdct248_islow_8` (default).
    Islow,
    /// `ff_fdct_ifast` / `ff_fdct_ifast248` (`FF_DCT_FASTINT`).
    Ifast,
    /// `ff_faandct` / `ff_faandct248` (`FF_DCT_FAAN`).
    Faan,
}

impl FdctKind {
    fn fdct(self, data: &mut [i16; 64]) {
        match self {
            Self::Islow => fdct_islow(data),
            Self::Ifast => fdct_ifast(data),
            Self::Faan => fdct_faan(data),
        }
    }
    fn fdct248(self, data: &mut [i16; 64]) {
        match self {
            Self::Islow => fdct248_islow(data),
            Self::Ifast => fdct248_ifast(data),
            Self::Faan => fdct248_faan(data),
        }
    }
}

/// `ff_fdctdsp_init` selection (libavcodec/fdctdsp.c).
#[must_use]
pub fn fdct_kind(dct_algo: i32, bits_per_raw_sample: i32) -> FdctKind {
    if bits_per_raw_sample == 10 || bits_per_raw_sample == 9 {
        // ff_jpeg_fdct_islow_10 / ff_fdct248_islow_10 (not modelled)
        FdctKind::Islow
    } else if dct_algo == FF_DCT_FASTINT {
        FdctKind::Ifast
    } else if dct_algo == FF_DCT_FAAN {
        FdctKind::Faan
    } else {
        FdctKind::Islow
    }
}

/// `AVCodecContext` subset read by `dvvideo_encode_init` / `dvvideo_encode_frame`.
#[derive(Clone, Copy, Debug)]
pub struct DvEncParams {
    /// `width`.
    pub width: i32,
    /// `height`.
    pub height: i32,
    /// `pix_fmt` (`AV_PIX_FMT_YUV411P` / `YUV422P` / `YUV420P`).
    pub pix_fmt: i32,
    /// `time_base` (used to select 720p50 vs 720p60).
    pub time_base: AVRational,
    /// `flags` (`AV_CODEC_FLAG_*`).
    pub flags: i32,
    /// `strict_std_compliance` (`FF_COMPLIANCE_*`).
    pub strict_std_compliance: i32,
    /// `chroma_sample_location` (`AVCHROMA_LOC_*`).
    pub chroma_sample_location: i32,
    /// `sample_aspect_ratio`.
    pub sample_aspect_ratio: AVRational,
    /// `quant_deadzone` option (default 7, range 0..1024).
    pub quant_deadzone: i32,
    /// `ildct_cmp` option (`FF_CMP_*`, default `FF_CMP_VSAD`).
    pub ildct_cmp: i32,
    /// `dct_algo` option (`FF_DCT_*`, default `FF_DCT_AUTO`).
    pub dct_algo: i32,
    /// `bits_per_raw_sample`.
    pub bits_per_raw_sample: i32,
}

impl Default for DvEncParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            pix_fmt: 0,
            time_base: AVRational { num: 0, den: 0 },
            flags: 0,
            strict_std_compliance: FF_COMPLIANCE_NORMAL,
            chroma_sample_location: 0,
            sample_aspect_ratio: AVRational { num: 0, den: 1 },
            quant_deadzone: 7,
            ildct_cmp: FF_CMP_VSAD,
            dct_algo: FF_DCT_AUTO,
            bits_per_raw_sample: 0,
        }
    }
}

/// `AVFrame` subset read by the encoder.
///
/// Each plane slice starts at the plane's top-left pixel; `linesize` is the
/// stride in bytes. Slices must cover at least `linesize * height` bytes
/// (the encoder reads whole 8x8 blocks, so a few padding rows are
/// recommended, matching `av_frame_get_buffer`'s `FFALIGN(height, 32)`).
#[derive(Clone, Copy, Debug)]
pub struct DvFrame<'a> {
    /// `data[0..3]`.
    pub data: [&'a [u8]; 3],
    /// `linesize[0..3]` (non-negative).
    pub linesize: [usize; 3],
    /// `flags` (`AV_FRAME_FLAG_*`).
    pub flags: i32,
}

/// `DVEncContext` (libavcodec/dvenc.c) + `AVCodecContext` subset.
#[derive(Clone, Debug)]
pub struct DvEncContext {
    /// `sys` (`av_dv_codec_profile2` result).
    pub sys: &'static AVDVProfile,
    /// Encoder parameters.
    pub params: DvEncParams,
    /// `avctx->frame_num` (int64_t).
    pub frame_num: i64,
    /// `work_chunks` (`ff_dv_init_dynamic_tables`).
    pub work_chunks: Vec<DvWorkChunk>,
    /// Selected interlaced-DCT comparison function (only with
    /// `AV_CODEC_FLAG_INTERLACED_DCT`).
    pub ildct: Option<IldctCmp>,
    /// Selected FDCT (`ff_fdctdsp_init`).
    pub fdct: FdctKind,
}

impl DvEncContext {
    /// `dvvideo_encode_init` (libavcodec/dvenc.c).
    ///
    /// Returns `AVERROR(EINVAL)` for an unknown profile, a non-top-left
    /// chroma location with `strict_std_compliance > FF_COMPLIANCE_NORMAL`,
    /// or an unusable `ildct_cmp` selection.
    pub fn new(params: &DvEncParams) -> Result<Self, i32> {
        if params.chroma_sample_location != AVCHROMA_LOC_TOPLEFT {
            // av_log(AV_LOG_WARNING, "Only top-left chroma location ...")
            if params.strict_std_compliance > FF_COMPLIANCE_NORMAL {
                return Err(AVERROR_EINVAL);
            }
        }

        let sys = av_dv_codec_profile2(
            params.width,
            params.height,
            params.pix_fmt,
            params.time_base,
        )
        .ok_or(AVERROR_EINVAL)?;

        let work_chunks = ff_dv_init_dynamic_tables(sys);

        let ildct = if params.flags & AV_CODEC_FLAG_INTERLACED_DCT != 0 {
            Some(
                IldctCmp::from_type(params.ildct_cmp).ok_or(AVERROR_EINVAL)?,
            )
        } else {
            None
        };

        Ok(Self {
            sys,
            params: *params,
            frame_num: 0,
            work_chunks,
            ildct,
            fdct: fdct_kind(params.dct_algo, params.bits_per_raw_sample),
        })
    }

    /// `frame_size` (`sys->frame_size`).
    #[must_use]
    pub fn frame_size(&self) -> usize {
        self.sys.frame_size as usize
    }

    /// `dvvideo_encode_frame` (libavcodec/dvenc.c): encode one frame and
    /// return the `sys->frame_size`-byte packet.
    pub fn encode(&mut self, frame: &DvFrame) -> Result<Vec<u8>, i32> {
        let mut buf = vec![0u8; self.frame_size()];
        dv_format_frame(self, frame, &mut buf);
        for chunk in &self.work_chunks {
            dv_encode_video_segment(
                self.sys,
                self.fdct,
                self.ildct,
                self.params.quant_deadzone,
                &mut buf,
                chunk,
                frame,
            );
        }
        self.frame_num += 1;
        Ok(buf)
    }
}

// ---------------------------------------------------------------------------
// FF_DCT_FASTINT / FF_DCT_FAAN FDCTs
// ---------------------------------------------------------------------------
//
// These are ported below so that the `dct_algo` option is fully functional.
// They are only reachable with non-default options; the default DV path
// uses the islow FDCTs above.

// ---------------------------------------------------------------------------
// FF_DCT_FASTINT FDCT (libavcodec/jfdctfst.c, CONST_BITS == 8,
// DESCALE(x,n) == x >> n without rounding)
// ---------------------------------------------------------------------------

const IFIX_0_382683433: i32 = 98;
const IFIX_0_541196100: i32 = 139;
const IFIX_0_707106781: i32 = 181;
const IFIX_1_306562965: i32 = 334;

/// `MULTIPLY(var, const)` (libavcodec/jfdctfst.c):
/// `((int16_t) DESCALE((var) * (const), CONST_BITS))`.
#[inline]
fn imultiply(var: i32, const_: i32) -> i16 {
    (var.wrapping_mul(const_) >> 8) as i16
}

/// `row_fdct` (libavcodec/jfdctfst.c).
#[inline]
fn ifast_row_fdct(data: &mut [i16; 64]) {
    for ctr in 0..8 {
        let d = &mut data[ctr * 8..ctr * 8 + 8];
        let tmp0 = i32::from(d[0]) + i32::from(d[7]);
        let tmp7 = i32::from(d[0]) - i32::from(d[7]);
        let tmp1 = i32::from(d[1]) + i32::from(d[6]);
        let tmp6 = i32::from(d[1]) - i32::from(d[6]);
        let tmp2 = i32::from(d[2]) + i32::from(d[5]);
        let tmp5 = i32::from(d[2]) - i32::from(d[5]);
        let tmp3 = i32::from(d[3]) + i32::from(d[4]);
        let tmp4 = i32::from(d[3]) - i32::from(d[4]);

        /* Even part */
        let tmp10 = tmp0 + tmp3; /* phase 2 */
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        d[0] = (tmp10 + tmp11) as i16; /* phase 3 */
        d[4] = (tmp10 - tmp11) as i16;

        let z1 = imultiply(tmp12 + tmp13, IFIX_0_707106781); /* c4 */
        d[2] = (tmp13 + i32::from(z1)) as i16; /* phase 5 */
        d[6] = (tmp13 - i32::from(z1)) as i16;

        /* Odd part */
        let tmp10 = tmp4 + tmp5; /* phase 2 */
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp6 + tmp7;

        /* The rotator is modified from fig 4-8 to avoid extra negations. */
        let z5 = imultiply(tmp10 - tmp12, IFIX_0_382683433); /* c6 */
        let z2 = i32::from(imultiply(tmp10, IFIX_0_541196100)) + i32::from(z5); /* c2-c6 */
        let z4 = i32::from(imultiply(tmp12, IFIX_1_306562965)) + i32::from(z5); /* c2+c6 */
        let z3 = imultiply(tmp11, IFIX_0_707106781); /* c4 */

        let z11 = tmp7 + i32::from(z3); /* phase 5 */
        let z13 = tmp7 - i32::from(z3);

        d[5] = (z13 + z2) as i16; /* phase 6 */
        d[3] = (z13 - z2) as i16;
        d[1] = (z11 + z4) as i16;
        d[7] = (z11 - z4) as i16;
    }
}

/// `ff_fdct_ifast` (libavcodec/jfdctfst.c).
#[inline]
pub fn fdct_ifast(data: &mut [i16; 64]) {
    ifast_row_fdct(data);
    for ctr in 0..8 {
        let i0 = ctr;
        let i1 = ctr + 8;
        let i2 = ctr + 16;
        let i3 = ctr + 24;
        let i4 = ctr + 32;
        let i5 = ctr + 40;
        let i6 = ctr + 48;
        let i7 = ctr + 56;
        let tmp0 = i32::from(data[i0]) + i32::from(data[i7]);
        let tmp7 = i32::from(data[i0]) - i32::from(data[i7]);
        let tmp1 = i32::from(data[i1]) + i32::from(data[i6]);
        let tmp6 = i32::from(data[i1]) - i32::from(data[i6]);
        let tmp2 = i32::from(data[i2]) + i32::from(data[i5]);
        let tmp5 = i32::from(data[i2]) - i32::from(data[i5]);
        let tmp3 = i32::from(data[i3]) + i32::from(data[i4]);
        let tmp4 = i32::from(data[i3]) - i32::from(data[i4]);

        /* Even part */
        let tmp10 = tmp0 + tmp3; /* phase 2 */
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[i0] = (tmp10 + tmp11) as i16; /* phase 3 */
        data[i4] = (tmp10 - tmp11) as i16;

        let z1 = imultiply(tmp12 + tmp13, IFIX_0_707106781); /* c4 */
        data[i2] = (tmp13 + i32::from(z1)) as i16; /* phase 5 */
        data[i6] = (tmp13 - i32::from(z1)) as i16;

        /* Odd part */
        let tmp10 = tmp4 + tmp5; /* phase 2 */
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp6 + tmp7;

        /* The rotator is modified from fig 4-8 to avoid extra negations. */
        let z5 = imultiply(tmp10 - tmp12, IFIX_0_382683433); /* c6 */
        let z2 = i32::from(imultiply(tmp10, IFIX_0_541196100)) + i32::from(z5); /* c2-c6 */
        let z4 = i32::from(imultiply(tmp12, IFIX_1_306562965)) + i32::from(z5); /* c2+c6 */
        let z3 = imultiply(tmp11, IFIX_0_707106781); /* c4 */

        let z11 = tmp7 + i32::from(z3); /* phase 5 */
        let z13 = tmp7 - i32::from(z3);

        data[i5] = (z13 + z2) as i16; /* phase 6 */
        data[i3] = (z13 - z2) as i16;
        data[i1] = (z11 + z4) as i16;
        data[i7] = (z11 - z4) as i16;
    }
}

/// `ff_fdct_ifast248` (libavcodec/jfdctfst.c).
#[inline]
pub fn fdct248_ifast(data: &mut [i16; 64]) {
    ifast_row_fdct(data);
    for ctr in 0..8 {
        let i0 = ctr;
        let i1 = ctr + 8;
        let i2 = ctr + 16;
        let i3 = ctr + 24;
        let i4 = ctr + 32;
        let i5 = ctr + 40;
        let i6 = ctr + 48;
        let i7 = ctr + 56;
        let tmp0 = i32::from(data[i0]) + i32::from(data[i1]);
        let tmp1 = i32::from(data[i2]) + i32::from(data[i3]);
        let tmp2 = i32::from(data[i4]) + i32::from(data[i5]);
        let tmp3 = i32::from(data[i6]) + i32::from(data[i7]);
        let tmp4 = i32::from(data[i0]) - i32::from(data[i1]);
        let tmp5 = i32::from(data[i2]) - i32::from(data[i3]);
        let tmp6 = i32::from(data[i4]) - i32::from(data[i5]);
        let tmp7 = i32::from(data[i6]) - i32::from(data[i7]);

        /* Even part */
        let tmp10 = tmp0 + tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let tmp13 = tmp0 - tmp3;

        data[i0] = (tmp10 + tmp11) as i16;
        data[i4] = (tmp10 - tmp11) as i16;

        let z1 = imultiply(tmp12 + tmp13, IFIX_0_707106781);
        data[i2] = (tmp13 + i32::from(z1)) as i16;
        data[i6] = (tmp13 - i32::from(z1)) as i16;

        let tmp10 = tmp4 + tmp7;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp5 - tmp6;
        let tmp13 = tmp4 - tmp7;

        data[i1] = (tmp10 + tmp11) as i16;
        data[i5] = (tmp10 - tmp11) as i16;

        let z1 = imultiply(tmp12 + tmp13, IFIX_0_707106781);
        data[i3] = (tmp13 + i32::from(z1)) as i16;
        data[i7] = (tmp13 - i32::from(z1)) as i16;
    }
}

// ---------------------------------------------------------------------------
// FF_DCT_FAAN FDCT (libavcodec/faandct.c, FLOAT == float)
// ---------------------------------------------------------------------------

/// `B0..B7` (libavcodec/faandct.c), rounded to `f32` by the C compiler.
const FAAN_B: [f32; 8] = [
    1.000000000000000000000000000000000000,
    0.720959822006947913789091890943021267, // (cos(pi*1/16)sqrt(2))^-1
    0.765366864730179543456919968060797734, // (cos(pi*2/16)sqrt(2))^-1
    0.850430094767256448766702844371412325, // (cos(pi*3/16)sqrt(2))^-1
    1.000000000000000000000000000000000000, // (cos(pi*4/16)sqrt(2))^-1
    1.272758580572833938461007018281767032, // (cos(pi*5/16)sqrt(2))^-1
    1.847759065022573512256366378793576574, // (cos(pi*6/16)sqrt(2))^-1
    3.624509785411551372409941227504289587, // (cos(pi*7/16)sqrt(2))^-1
];
/// `A1` (`M_SQRT1_2`, cos(pi*4/16)).
const FAAN_A1: f32 = 0.70710678118654752440;
/// `A2` (cos(pi*6/16)sqrt(2)).
const FAAN_A2: f32 = 0.54119610014619698435;
/// `A5` (cos(pi*6/16)).
const FAAN_A5: f32 = 0.38268343236508977170;
/// `A4` (cos(pi*2/16)sqrt(2)).
const FAAN_A4: f32 = 1.30656296487637652774;

/// `postscale` (libavcodec/faandct.c), computed at compile time.
const fn build_faan_postscale() -> [f32; 64] {
    let mut t = [0.0f32; 64];
    let mut i = 0;
    while i < 8 {
        let mut j = 0;
        while j < 8 {
            t[i * 8 + j] = FAAN_B[i] * FAAN_B[j];
            j += 1;
        }
        i += 1;
    }
    t
}

/// `postscale` (libavcodec/faandct.c).
static FAAN_POSTSCALE: [f32; 64] = build_faan_postscale();

/// `lrintf` with the default (round-to-nearest-even) rounding mode, then
/// the C `long` -> `int16_t` truncation.
#[inline]
fn lrintf_i16(x: f32) -> i16 {
    x.round_ties_even() as i64 as i16
}

/// `row_fdct` (libavcodec/faandct.c).
#[inline]
fn faan_row_fdct(temp: &mut [f32; 64], data: &[i16; 64]) {
    let mut i = 0;
    while i < 8 * 8 {
        let tmp0 = f32::from(data[0 + i]) + f32::from(data[7 + i]);
        let tmp7 = f32::from(data[0 + i]) - f32::from(data[7 + i]);
        let tmp1 = f32::from(data[1 + i]) + f32::from(data[6 + i]);
        let tmp6 = f32::from(data[1 + i]) - f32::from(data[6 + i]);
        let tmp2 = f32::from(data[2 + i]) + f32::from(data[5 + i]);
        let tmp5 = f32::from(data[2 + i]) - f32::from(data[5 + i]);
        let tmp3 = f32::from(data[3 + i]) + f32::from(data[4 + i]);
        let tmp4 = f32::from(data[3 + i]) - f32::from(data[4 + i]);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        temp[0 + i] = tmp10 + tmp11;
        temp[4 + i] = tmp10 - tmp11;

        let mut tmp12 = tmp12;
        tmp12 += tmp13;
        tmp12 *= FAAN_A1;
        temp[2 + i] = tmp13 + tmp12;
        temp[6 + i] = tmp13 - tmp12;

        let mut tmp4 = tmp4;
        let mut tmp5 = tmp5;
        let mut tmp6 = tmp6;
        tmp4 += tmp5;
        tmp5 += tmp6;
        tmp6 += tmp7;

        let z2 = tmp4 * (FAAN_A2 + FAAN_A5) - tmp6 * FAAN_A5;
        let z4 = tmp6 * (FAAN_A4 - FAAN_A5) + tmp4 * FAAN_A5;

        tmp5 *= FAAN_A1;

        let z11 = tmp7 + tmp5;
        let z13 = tmp7 - tmp5;

        temp[5 + i] = z13 + z2;
        temp[3 + i] = z13 - z2;
        temp[1 + i] = z11 + z4;
        temp[7 + i] = z11 - z4;
        i += 8;
    }
}

/// `ff_faandct` (libavcodec/faandct.c).
#[inline]
pub fn fdct_faan(data: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    faan_row_fdct(&mut temp, data);
    for i in 0..8 {
        let tmp0 = temp[8 * 0 + i] + temp[8 * 7 + i];
        let tmp7 = temp[8 * 0 + i] - temp[8 * 7 + i];
        let tmp1 = temp[8 * 1 + i] + temp[8 * 6 + i];
        let tmp6 = temp[8 * 1 + i] - temp[8 * 6 + i];
        let tmp2 = temp[8 * 2 + i] + temp[8 * 5 + i];
        let tmp5 = temp[8 * 2 + i] - temp[8 * 5 + i];
        let tmp3 = temp[8 * 3 + i] + temp[8 * 4 + i];
        let tmp4 = temp[8 * 3 + i] - temp[8 * 4 + i];

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[8 * 0 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 0 + i] * (tmp10 + tmp11));
        data[8 * 4 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 4 + i] * (tmp10 - tmp11));

        let mut tmp12 = tmp12;
        tmp12 += tmp13;
        tmp12 *= FAAN_A1;
        data[8 * 2 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 2 + i] * (tmp13 + tmp12));
        data[8 * 6 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 6 + i] * (tmp13 - tmp12));

        let mut tmp4 = tmp4;
        let mut tmp5 = tmp5;
        let mut tmp6 = tmp6;
        tmp4 += tmp5;
        tmp5 += tmp6;
        tmp6 += tmp7;

        let z2 = tmp4 * (FAAN_A2 + FAAN_A5) - tmp6 * FAAN_A5;
        let z4 = tmp6 * (FAAN_A4 - FAAN_A5) + tmp4 * FAAN_A5;

        tmp5 *= FAAN_A1;

        let z11 = tmp7 + tmp5;
        let z13 = tmp7 - tmp5;

        data[8 * 5 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 5 + i] * (z13 + z2));
        data[8 * 3 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 3 + i] * (z13 - z2));
        data[8 * 1 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 1 + i] * (z11 + z4));
        data[8 * 7 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 7 + i] * (z11 - z4));
    }
}

/// `ff_faandct248` (libavcodec/faandct.c).
#[inline]
pub fn fdct248_faan(data: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    faan_row_fdct(&mut temp, data);
    for i in 0..8 {
        let tmp0 = temp[8 * 0 + i] + temp[8 * 1 + i];
        let tmp1 = temp[8 * 2 + i] + temp[8 * 3 + i];
        let tmp2 = temp[8 * 4 + i] + temp[8 * 5 + i];
        let tmp3 = temp[8 * 6 + i] + temp[8 * 7 + i];
        let tmp4 = temp[8 * 0 + i] - temp[8 * 1 + i];
        let tmp5 = temp[8 * 2 + i] - temp[8 * 3 + i];
        let tmp6 = temp[8 * 4 + i] - temp[8 * 5 + i];
        let tmp7 = temp[8 * 6 + i] - temp[8 * 7 + i];

        let tmp10 = tmp0 + tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let tmp13 = tmp0 - tmp3;

        data[8 * 0 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 0 + i] * (tmp10 + tmp11));
        data[8 * 4 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 4 + i] * (tmp10 - tmp11));

        let mut tmp12 = tmp12;
        tmp12 += tmp13;
        tmp12 *= FAAN_A1;
        data[8 * 2 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 2 + i] * (tmp13 + tmp12));
        data[8 * 6 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 6 + i] * (tmp13 - tmp12));

        let tmp10 = tmp4 + tmp7;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp5 - tmp6;
        let tmp13 = tmp4 - tmp7;

        data[8 * 1 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 0 + i] * (tmp10 + tmp11));
        data[8 * 5 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 4 + i] * (tmp10 - tmp11));

        let mut tmp12 = tmp12;
        tmp12 += tmp13;
        tmp12 *= FAAN_A1;
        data[8 * 3 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 2 + i] * (tmp13 + tmp12));
        data[8 * 7 + i] = lrintf_i16(FAAN_POSTSCALE[8 * 6 + i] * (tmp13 - tmp12));
    }
}
// Generated from FFmpeg release/9.1 libavcodec/dvdata.c, dv_profile.c and
// libavcodec/dvenc.c by tools/gen_dvenc_tables.py. Do not edit by hand.

/// `ff_dv_zigzag248_direct` (dvdata.c).
pub const FF_DV_ZIGZAG248_DIRECT: [u8; 64] = [
     0,  8,  1,  9, 16, 24,  2, 10,
    17, 25, 32, 40, 48, 56, 33, 41,
    18, 26,  3, 11,  4, 12, 19, 27,
    34, 42, 49, 57, 50, 58, 35, 43,
    20, 28,  5, 13,  6, 14, 21, 29,
    36, 44, 51, 59, 52, 60, 37, 45,
    22, 30,  7, 15, 23, 31, 38, 46,
    53, 61, 54, 62, 39, 47, 55, 63,
];

/// `ff_dv_quant_shifts` (dvdata.c).
pub const FF_DV_QUANT_SHIFTS: [[u8; 4]; 22] = [
    [3, 3, 4, 4,],
    [3, 3, 4, 4,],
    [2, 3, 3, 4,],
    [2, 3, 3, 4,],
    [2, 2, 3, 3,],
    [2, 2, 3, 3,],
    [1, 2, 2, 3,],
    [1, 2, 2, 3,],
    [1, 1, 2, 2,],
    [1, 1, 2, 2,],
    [0, 1, 1, 2,],
    [0, 1, 1, 2,],
    [0, 0, 1, 1,],
    [0, 0, 1, 1,],
    [0, 0, 0, 1,],
    [0, 0, 0, 0,],
    [0, 0, 0, 0,],
    [0, 0, 0, 0,],
    [0, 0, 0, 0,],
    [0, 0, 0, 0,],
    [0, 0, 0, 0,],
    [0, 0, 0, 0,],
];

/// `ff_dv_quant_offset` (dvdata.c).
pub const FF_DV_QUANT_OFFSET: [u8; 4] = [6, 3, 0, 1,];

/// `ff_dv_vlc_len` (dvdata.c), 409 entries.
pub const FF_DV_VLC_LEN: [u8; 409] = [
      2,   3,   4,   4,   4,   4,   5,   5,   5,   5,   6,   6,   6,   6,   7,   7,   7,   7,   7,   7,   7,   7,   8,   8,
      8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   9,   9,   9,   9,   9,   9,   9,   9,   9,   9,
      9,   9,   9,   9,   9,   9,  10,  10,  10,  10,  10,  10,  10,  11,  11,  11,  11,  11,  11,  11,  11,  12,  12,  12,
     12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  13,  13,  13,  13,  13,  13,  13,
     13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,
     13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,
     13,  13,  13,  13,  13,  13,  13,  13,  13,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,  15,
     15,
];

/// `ff_dv_vlc_run` (dvdata.c), 409 entries.
pub const FF_DV_VLC_RUN: [u8; 409] = [
      0,   0, 127,   1,   0,   0,   2,   1,   0,   0,   3,   4,   0,   0,   5,   6,   2,   1,   1,   0,   0,   0,   7,   8,
      9,  10,   3,   4,   2,   1,   1,   1,   0,   0,   0,   0,   0,   0,  11,  12,  13,  14,   5,   6,   3,   4,   2,   2,
      1,   0,   0,   0,   0,   0,   5,   3,   3,   2,   1,   1,   1,   0,   1,   6,   4,   3,   1,   1,   1,   2,   3,   4,
      5,   7,   8,   9,  10,   7,   8,   4,   3,   2,   2,   2,   2,   2,   1,   1,   1,   0,   1,   2,   3,   4,   5,   6,
      7,   8,   9,  10,  11,  12,  13,  14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,
     31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,
     55,  56,  57,  58,  59,  60,  61,  62,  63,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,
];

/// `ff_dv_vlc_level` (dvdata.c), 409 entries.
pub const FF_DV_VLC_LEVEL: [u8; 409] = [
      1,   2,   0,   1,   3,   4,   1,   2,   5,   6,   1,   1,   7,   8,   1,   1,   2,   3,   4,   9,  10,  11,   1,   1,
      1,   1,   2,   2,   3,   5,   6,   7,  12,  13,  14,  15,  16,  17,   1,   1,   1,   1,   2,   2,   3,   3,   4,   5,
      8,  18,  19,  20,  21,  22,   3,   4,   5,   6,   9,  10,  11,   0,   0,   3,   4,   6,  12,  13,  14,   0,   0,   0,
      0,   2,   2,   2,   2,   3,   3,   5,   7,   7,   8,   9,  10,  11,  15,  16,  17,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,
     15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,
     39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,
     63,  64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,
     87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
    111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134,
    135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158,
    159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182,
    183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206,
    207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230,
    231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254,
    255,
];

/// `dv_weight_88` (dvenc.c).
pub const DV_WEIGHT_88: [i32; 64] = [
    131072, 257107, 257107, 242189, 252167, 242189, 235923, 237536,
    237536, 235923, 229376, 231390, 223754, 231390, 229376, 222935,
    224969, 217965, 217965, 224969, 222935, 200636, 218652, 211916,
    212325, 211916, 218652, 200636, 188995, 196781, 205965, 206433,
    206433, 205965, 196781, 188995, 185364, 185364, 200636, 200704,
    200636, 185364, 185364, 174609, 180568, 195068, 195068, 180568,
    174609, 170091, 175557, 189591, 175557, 170091, 165371, 170627,
    170627, 165371, 160727, 153560, 160727, 144651, 144651, 136258,
];

/// `dv_weight_248` (dvenc.c).
pub const DV_WEIGHT_248: [i32; 64] = [
    131072, 262144, 257107, 257107, 242189, 242189, 242189, 242189,
    237536, 237536, 229376, 229376, 200636, 200636, 224973, 224973,
    223754, 223754, 235923, 235923, 229376, 229376, 217965, 217965,
    211916, 211916, 196781, 196781, 185364, 185364, 206433, 206433,
    211916, 211916, 222935, 222935, 200636, 200636, 205964, 205964,
    200704, 200704, 180568, 180568, 175557, 175557, 195068, 195068,
    185364, 185364, 188995, 188995, 174606, 174606, 175557, 175557,
    170627, 170627, 153560, 153560, 165371, 165371, 144651, 144651,
];

/// `dv_weight_1080` (dvenc.c).
pub const DV_WEIGHT_1080: [[i32; 64]; 2] = [
    [
      8192,  65536,  65536,  61681,  61681,  61681,  58254,  58254,
     58254,  58254,  58254,  58254,  55188,  58254,  58254,  55188,
     55188,  55188,  55188,  55188,  55188,  24966,  27594,  26214,
     26214,  26214,  27594,  24966,  23831,  24385,  25575,  25575,
     25575,  25575,  24385,  23831,  23302,  23302,  24966,  24966,
     24966,  23302,  23302,  21845,  22795,  24385,  24385,  22795,
     21845,  21400,  21845,  23831,  21845,  21400,  10382,  10700,
     10700,  10382,  10082,   9620,  10082,   9039,   9039,   8525,
    ],
    [
      8192,  65536,  65536,  61681,  61681,  61681,  41943,  41943,
     41943,  41943,  40330,  41943,  40330,  41943,  40330,  40330,
     40330,  38836,  38836,  40330,  40330,  24966,  27594,  26214,
     26214,  26214,  27594,  24966,  23831,  24385,  25575,  25575,
     25575,  25575,  24385,  23831,  11523,  11523,  12483,  12483,
     12483,  11523,  11523,  10923,  11275,  12193,  12193,  11275,
     10923,   5323,   5490,   5924,   5490,   5323,   5165,   5323,
      5323,   5165,   5017,   4788,   5017,   4520,   4520,   4263,
    ],
];

/// `dv_weight_720` (dvenc.c).
pub const DV_WEIGHT_720: [[i32; 64]; 2] = [
    [
      8192,  65536,  65536,  61681,  61681,  61681,  58254,  58254,
     58254,  58254,  58254,  58254,  55188,  58254,  58254,  55188,
     55188,  55188,  55188,  55188,  55188,  24966,  27594,  26214,
     26214,  26214,  27594,  24966,  23831,  24385,  25575,  25575,
     25575,  25575,  24385,  23831,  15420,  15420,  16644,  16644,
     16644,  15420,  15420,  10923,  11398,  12193,  12193,  11398,
     10923,  10700,  10923,  11916,  10923,  10700,   5191,   5350,
      5350,   5191,   5041,   4810,   5041,   4520,   4520,   4263,
    ],
    [
      8192,  43691,  43691,  40330,  40330,  40330,  29127,  29127,
     29127,  29127,  29127,  29127,  27594,  29127,  29127,  27594,
     27594,  27594,  27594,  27594,  27594,  12483,  13797,  13107,
     13107,  13107,  13797,  12483,  11916,  12193,  12788,  12788,
     12788,  12788,  12193,  11916,   5761,   5761,   6242,   6242,
      6242,   5761,   5761,   5461,   5638,   5461,   6096,   5638,
      5461,   2661,   2745,   2962,   2745,   2661,   2583,   2661,
      2661,   2583,   2509,   2394,   2509,   2260,   2260,   2131,
    ],
];

/// `dv100_qlevels` (dvenc.c), `DV100_MAKE_QLEVEL(q,c) = (q << 2) | c`.
pub const DV100_QLEVELS: [u8; 31] = [
      4,   4,   8,  12,  16,  20,  24,  28,  32,  21,  25,  29,  36,  40,  44,  48,
     52,  56,  37,  41,  45,  49,  53,  60,  57,  38,  42,  46,  50,  54,  63,
];

/// `dv100_qstep_inv` (dvenc.c).
pub const DV100_QSTEP_INV: [i32; 16] = [65536, 65536, 32768, 21845, 16384, 13107, 10923, 9362, 8192, 4096, 3641, 3277, 2979, 2731, 2341, 1260,];

/// `block_sizes_dv2550` (dv_profile.c).
pub const BLOCK_SIZES_DV2550: [u8; 8] = [112, 112, 112, 112, 80, 80, 0, 0,];

/// `block_sizes_dv100` (dv_profile.c).
pub const BLOCK_SIZES_DV100: [u8; 8] = [80, 80, 80, 80, 80, 80, 64, 64,];

/// `dv_audio_shuffle525` (dv_profile.c).
pub const DV_AUDIO_SHUFFLE525: [[u8; 9]; 10] = [
    [0, 30, 60, 20, 50, 80, 10, 40, 70,],
    [6, 36, 66, 26, 56, 86, 16, 46, 76,],
    [12, 42, 72, 2, 32, 62, 22, 52, 82,],
    [18, 48, 78, 8, 38, 68, 28, 58, 88,],
    [24, 54, 84, 14, 44, 74, 4, 34, 64,],
    [1, 31, 61, 21, 51, 81, 11, 41, 71,],
    [7, 37, 67, 27, 57, 87, 17, 47, 77,],
    [13, 43, 73, 3, 33, 63, 23, 53, 83,],
    [19, 49, 79, 9, 39, 69, 29, 59, 89,],
    [25, 55, 85, 15, 45, 75, 5, 35, 65,],
];

/// `dv_audio_shuffle625` (dv_profile.c).
pub const DV_AUDIO_SHUFFLE625: [[u8; 9]; 12] = [
    [0, 36, 72, 26, 62, 98, 16, 52, 88,],
    [6, 42, 78, 32, 68, 104, 22, 58, 94,],
    [12, 48, 84, 2, 38, 74, 28, 64, 100,],
    [18, 54, 90, 8, 44, 80, 34, 70, 106,],
    [24, 60, 96, 14, 50, 86, 4, 40, 76,],
    [30, 66, 102, 20, 56, 92, 10, 46, 82,],
    [1, 37, 73, 27, 63, 99, 17, 53, 89,],
    [7, 43, 79, 33, 69, 105, 23, 59, 95,],
    [13, 49, 85, 3, 39, 75, 29, 65, 101,],
    [19, 55, 91, 9, 45, 81, 35, 71, 107,],
    [25, 61, 97, 15, 51, 87, 5, 41, 77,],
    [31, 67, 103, 21, 57, 93, 11, 47, 83,],
];

/// `dv_profiles` (dv_profile.c), in source order.
pub static DV_PROFILES: [AVDVProfile; 10] = [
    AVDVProfile {
        dsf: 0,
        video_stype: 0,
        frame_size: 120000,
        difseg_size: 10,
        n_difchan: 1,
        time_base: AVRational { num: 1001, den: 30000 },
        ltc_divisor: 30,
        height: 480,
        width: 720,
        sar: [AVRational { num: 8, den: 9 }, AVRational { num: 32, den: 27 }],
        pix_fmt: 7,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 90,
        audio_min_samples: [1580, 1452, 1053,],
        audio_samples_dist: [1600, 1602, 1602, 1602, 1602,],
        audio_shuffle: &DV_AUDIO_SHUFFLE525,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 0,
        frame_size: 144000,
        difseg_size: 12,
        n_difchan: 1,
        time_base: AVRational { num: 1, den: 25 },
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: [AVRational { num: 16, den: 15 }, AVRational { num: 64, den: 45 }],
        pix_fmt: 0,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264,],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920,],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 0,
        frame_size: 144000,
        difseg_size: 12,
        n_difchan: 1,
        time_base: AVRational { num: 1, den: 25 },
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: [AVRational { num: 16, den: 15 }, AVRational { num: 64, den: 45 }],
        pix_fmt: 7,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264,],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920,],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 0,
        video_stype: 4,
        frame_size: 240000,
        difseg_size: 10,
        n_difchan: 2,
        time_base: AVRational { num: 1001, den: 30000 },
        ltc_divisor: 30,
        height: 480,
        width: 720,
        sar: [AVRational { num: 8, den: 9 }, AVRational { num: 32, den: 27 }],
        pix_fmt: 4,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 90,
        audio_min_samples: [1580, 1452, 1053,],
        audio_samples_dist: [1600, 1602, 1602, 1602, 1602,],
        audio_shuffle: &DV_AUDIO_SHUFFLE525,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 4,
        frame_size: 288000,
        difseg_size: 12,
        n_difchan: 2,
        time_base: AVRational { num: 1, den: 25 },
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: [AVRational { num: 16, den: 15 }, AVRational { num: 64, den: 45 }],
        pix_fmt: 4,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264,],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920,],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 0,
        video_stype: 20,
        frame_size: 480000,
        difseg_size: 10,
        n_difchan: 4,
        time_base: AVRational { num: 1001, den: 30000 },
        ltc_divisor: 30,
        height: 1080,
        width: 1280,
        sar: [AVRational { num: 1, den: 1 }, AVRational { num: 3, den: 2 }],
        pix_fmt: 4,
        bpm: 8,
        block_sizes: &BLOCK_SIZES_DV100,
        audio_stride: 90,
        audio_min_samples: [1580, 1452, 1053,],
        audio_samples_dist: [1600, 1602, 1602, 1602, 1602,],
        audio_shuffle: &DV_AUDIO_SHUFFLE525,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 20,
        frame_size: 576000,
        difseg_size: 12,
        n_difchan: 4,
        time_base: AVRational { num: 1, den: 25 },
        ltc_divisor: 25,
        height: 1080,
        width: 1440,
        sar: [AVRational { num: 1, den: 1 }, AVRational { num: 4, den: 3 }],
        pix_fmt: 4,
        bpm: 8,
        block_sizes: &BLOCK_SIZES_DV100,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264,],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920,],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 0,
        video_stype: 24,
        frame_size: 240000,
        difseg_size: 10,
        n_difchan: 2,
        time_base: AVRational { num: 1001, den: 60000 },
        ltc_divisor: 60,
        height: 720,
        width: 960,
        sar: [AVRational { num: 1, den: 1 }, AVRational { num: 4, den: 3 }],
        pix_fmt: 4,
        bpm: 8,
        block_sizes: &BLOCK_SIZES_DV100,
        audio_stride: 90,
        audio_min_samples: [1580, 1452, 1053,],
        audio_samples_dist: [1600, 1602, 1602, 1602, 1602,],
        audio_shuffle: &DV_AUDIO_SHUFFLE525,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 24,
        frame_size: 288000,
        difseg_size: 12,
        n_difchan: 2,
        time_base: AVRational { num: 1, den: 50 },
        ltc_divisor: 50,
        height: 720,
        width: 960,
        sar: [AVRational { num: 1, den: 1 }, AVRational { num: 4, den: 3 }],
        pix_fmt: 4,
        bpm: 8,
        block_sizes: &BLOCK_SIZES_DV100,
        audio_stride: 90,
        audio_min_samples: [1896, 1742, 1264,],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920,],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 1,
        frame_size: 144000,
        difseg_size: 12,
        n_difchan: 1,
        time_base: AVRational { num: 1, den: 25 },
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: [AVRational { num: 16, den: 15 }, AVRational { num: 64, den: 45 }],
        pix_fmt: 0,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264,],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920,],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
];
