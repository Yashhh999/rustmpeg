//! `libavformat/dv.c` + `libavcodec/dv_profile.c` + `libavcodec/dv.h` +
//! `libavformat/dv.h` -- the DV (Digital Video) shared helpers: the
//! `AVDVProfile` table, frame-profile detection, the DIF-pack / audio /
//! video / timecode extractors and the `DVDemuxContext` packet interface
//! used by the raw-DV demuxer and the DV muxer (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`AVDVProfile`], the ten [`DV_PROFILES`], [`dv_audio_shuffle525`],
//!   [`dv_audio_shuffle625`], the block-size tables,
//!   [`av_dv_frame_profile`], [`av_dv_codec_profile`],
//!   [`av_dv_codec_profile2`]
//! - the `DVPackType` / `DVSectionType` constants, `DV_PROFILE_BYTES`,
//!   `DV_MAX_FRAME_SIZE`, `DV_TIMESCALE_VIDEO`/`AUDIO`, `DV_PROFILE_IS_*`
//! - [`dv_audio_12to16`], [`dv_extract_pack`], [`dv_extract_audio`],
//!   [`dv_extract_audio_info`], [`dv_extract_video_info`],
//!   [`dv_extract_timecode`], [`dv_probe`]
//! - [`DVDemuxContext`], [`DVPacket`], [`avpriv_dv_init_demux`],
//!   [`avpriv_dv_get_packet`], [`avpriv_dv_produce_packet`],
//!   [`ff_dv_ts_reset`], [`dv_frame_offset`]
//!
//! # Rust model
//!
//! * The C `DVDemuxContext` holds `AVFormatContext *fctx` and
//!   `AVStream *vst` / `AVStream *ast[4]`. The local model stores the
//!   *stream indices* (`vst: Option<i32>`, `ast: [Option<i32>; 4]`) and
//!   every function takes `&mut AVFormatContext` explicitly (the streams
//!   live in `AVFormatContext.streams`).
//! * `c->sys` is an owned [`AVDVProfile`] clone (the C points into the
//!   static table or the previous frame's profile).
//! * `c->audio_buf[4][8192]` is four heap `Vec<u8>`; `DVPacket.data` (the
//!   C pointer into `audio_buf`) is not stored â€” [`avpriv_dv_get_packet`]
//!   copies the bytes into the `AVPacket`.
//! * `avpriv_dv_produce_packet`'s `AVPacket *pkt` is `Option<&mut AVPacket>`
//!   (C NULL = "don't return the video packet"). The video packet data is
//!   copied from the input frame (the C aliases the caller's buffer).
//! * `dv_frame_offset`'s `si->data_offset` is 0 for raw DV (documented).
//! * `ff_add_param_change` is [`ff_add_param_change_bytes`] +
//!   `av_packet_add_side_data` (the C adds the side data in place).
//!
//! # Documented skips
//!
//! * The raw-DV demuxer state machine (`dv_read_header`, `dv_read_packet`,
//!   `dv_read_seek`, `dv_read_timecode`, `ff_dv_demuxer`) and the DV muxer
//!   (`dvenc.c`) are container demuxers/muxers and are not ported.
//! * `av_log` calls are dropped.
//! * `av_assert0` checks are omitted.
//!
//! # Traps
//!
//! * [`dv_extract_audio`] advances the frame pointer by `6*80` per DIF
//!   segment and `16*80` per AV sequence, and the 12-bit path does `++d`
//!   *inside* the `d += 2` loop (so `d` advances by 3).
//! * [`dv_extract_audio_info`] counts *pairs* of channels (`ach`), and
//!   `ach == 1 && quant && freq == 2` promotes to 2.
//! * [`avpriv_dv_produce_packet`] resynchronizes audio when
//!   `|next_pts_video - next_pts_audio| >= duration`.
//! * [`av_dv_frame_profile`] has three special cases before the main
//!   `dsf`/`stype` loop (576i50 4:1:1, the PAL-dsf0 hack, and the
//!   QuickTime-3 hack).
//! * [`dv_probe`] returns `AVPROBE_SCORE_MAX * 3 / 4` or `MAX / 4`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_util::intreadwrite::{av_rb32, av_rl32};
use rustmpeg_util::mathematics::{av_rescale_q, av_rescale_q_rnd, AvRounding};
use rustmpeg_util::timecode::av_timecode_make_smpte_tc_string2;
use rustmpeg_util::{AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational};

use crate::aviobuf::{AV_INPUT_BUFFER_PADDING_SIZE, AVIOContext};
use crate::avformat::avpriv_set_pts_info;
use crate::context::{probe_score, AVFormatContext, AVStream, flags};
use crate::demux_utils::ff_add_param_change_bytes;
use crate::errno::ERANGE;

/// `DV_PROFILE_BYTES` (libavcodec/dv_profile.h): 6 DIF blocks.
pub const DV_PROFILE_BYTES: usize = 6 * 80;
/// `DV_MAX_FRAME_SIZE` (libavcodec/dv.h): largest frame (1080i50).
pub const DV_MAX_FRAME_SIZE: usize = 576000;
/// `DV_TIMESCALE_VIDEO` (libavcodec/dv.h): LCM of video framerate numerators.
pub const DV_TIMESCALE_VIDEO: i32 = 60000;
/// `DV_TIMESCALE_AUDIO` (libavcodec/dv.h): LCM of audio sample rates.
pub const DV_TIMESCALE_AUDIO: i32 = 14112000;
/// `DV_MAX_BPM` (libavcodec/dv.h).
pub const DV_MAX_BPM: i32 = 8;

/// `AV_PIX_FMT_YUV411P` (libavutil/pixfmt.h) = 6. Not re-exported by
/// `rustmpeg-util` (its pixfmt table is a subset).
pub const AV_PIX_FMT_YUV411P: i32 = 6;

/// `enum DVSectionType` (libavcodec/dv.h).
pub mod dv_section_type {
    pub const HEADER: i32 = 0x1f;
    pub const SUBCODE: i32 = 0x3f;
    pub const VAUX: i32 = 0x56;
    pub const AUDIO: i32 = 0x76;
    pub const VIDEO: i32 = 0x96;
}

/// `enum DVPackType` (libavcodec/dv.h).
pub mod dv_pack_type {
    pub const HEADER525: i32 = 0x3f;
    pub const HEADER625: i32 = 0xbf;
    pub const TIMECODE: i32 = 0x13;
    pub const AUDIO_SOURCE: i32 = 0x50;
    pub const AUDIO_CONTROL: i32 = 0x51;
    pub const AUDIO_RECDATE: i32 = 0x52;
    pub const AUDIO_RECTIME: i32 = 0x53;
    pub const VIDEO_SOURCE: i32 = 0x60;
    pub const VIDEO_CONTROL: i32 = 0x61;
    pub const VIDEO_RECDATE: i32 = 0x62;
    pub const VIDEO_RECTIME: i32 = 0x63;
    pub const UNKNOWN_PACK: i32 = 0xff;
}

/// `DV_PROFILE_IS_HD(p)` (libavcodec/dv.h).
#[must_use]
pub fn dv_profile_is_hd(p: &AVDVProfile) -> bool {
    p.video_stype & 0x10 != 0
}
/// `DV_PROFILE_IS_1080i50(p)`.
#[must_use]
pub fn dv_profile_is_1080i50(p: &AVDVProfile) -> bool {
    p.video_stype == 0x14 && p.dsf == 1
}
/// `DV_PROFILE_IS_1080i60(p)`.
#[must_use]
pub fn dv_profile_is_1080i60(p: &AVDVProfile) -> bool {
    p.video_stype == 0x14 && p.dsf == 0
}
/// `DV_PROFILE_IS_720p50(p)`.
#[must_use]
pub fn dv_profile_is_720p50(p: &AVDVProfile) -> bool {
    p.video_stype == 0x18 && p.dsf == 1
}

/// `AVDVProfile` (libavcodec/dv_profile.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVDVProfile {
    pub dsf: i32,
    pub video_stype: i32,
    pub frame_size: i32,
    pub difseg_size: i32,
    pub n_difchan: i32,
    pub time_base: AVRational,
    pub ltc_divisor: i32,
    pub height: i32,
    pub width: i32,
    pub sar: [AVRational; 2],
    pub pix_fmt: i32,
    pub bpm: i32,
    pub block_sizes: &'static [u8; 8],
    pub audio_stride: i32,
    pub audio_min_samples: [i32; 3],
    pub audio_samples_dist: [i32; 5],
    pub audio_shuffle: &'static [[u8; 9]],
}

/// `dv_audio_shuffle525[10][9]` (dv_profile.c).
pub const DV_AUDIO_SHUFFLE525: [[u8; 9]; 10] = [
    [0, 30, 60, 20, 50, 80, 10, 40, 70],
    [6, 36, 66, 26, 56, 86, 16, 46, 76],
    [12, 42, 72, 2, 32, 62, 22, 52, 82],
    [18, 48, 78, 8, 38, 68, 28, 58, 88],
    [24, 54, 84, 14, 44, 74, 4, 34, 64],
    [1, 31, 61, 21, 51, 81, 11, 41, 71],
    [7, 37, 67, 27, 57, 87, 17, 47, 77],
    [13, 43, 73, 3, 33, 63, 23, 53, 83],
    [19, 49, 79, 9, 39, 69, 29, 59, 89],
    [25, 55, 85, 15, 45, 75, 5, 35, 65],
];

/// `dv_audio_shuffle625[12][9]` (dv_profile.c).
pub const DV_AUDIO_SHUFFLE625: [[u8; 9]; 12] = [
    [0, 36, 72, 26, 62, 98, 16, 52, 88],
    [6, 42, 78, 32, 68, 104, 22, 58, 94],
    [12, 48, 84, 2, 38, 74, 28, 64, 100],
    [18, 54, 90, 8, 44, 80, 34, 70, 106],
    [24, 60, 96, 14, 50, 86, 4, 40, 76],
    [30, 66, 102, 20, 56, 92, 10, 46, 82],
    [1, 37, 73, 27, 63, 99, 17, 53, 89],
    [7, 43, 79, 33, 69, 105, 23, 59, 95],
    [13, 49, 85, 3, 39, 75, 29, 65, 101],
    [19, 55, 91, 9, 45, 81, 35, 71, 107],
    [25, 61, 97, 15, 51, 87, 5, 41, 77],
    [31, 67, 103, 21, 57, 93, 11, 47, 83],
];

/// `block_sizes_dv2550[8]` (dv_profile.c).
pub const BLOCK_SIZES_DV2550: [u8; 8] = [112, 112, 112, 112, 80, 80, 0, 0];
/// `block_sizes_dv100[8]` (dv_profile.c).
pub const BLOCK_SIZES_DV100: [u8; 8] = [80, 80, 80, 80, 80, 80, 64, 64];

/// `dv_profiles[10]` (dv_profile.c).
pub const DV_PROFILES: [AVDVProfile; 10] = [
    AVDVProfile {
        dsf: 0,
        video_stype: 0x0,
        frame_size: 120000, // IEC 61834, SMPTE-314M - 525/60 (NTSC)
        difseg_size: 10,
        n_difchan: 1,
        time_base: AVRational::new(1001, 30000),
        ltc_divisor: 30,
        height: 480,
        width: 720,
        sar: [AVRational::new(8, 9), AVRational::new(32, 27)],
        pix_fmt: AV_PIX_FMT_YUV411P,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 90,
        audio_min_samples: [1580, 1452, 1053], // for 48, 44.1 and 32kHz
        audio_samples_dist: [1600, 1602, 1602, 1602, 1602], // per SMPTE-314M
        audio_shuffle: &DV_AUDIO_SHUFFLE525,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 0x0,
        frame_size: 144000, // IEC 61834 - 625/50 (PAL)
        difseg_size: 12,
        n_difchan: 1,
        time_base: AVRational::new(1, 25),
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: [AVRational::new(16, 15), AVRational::new(64, 45)],
        pix_fmt: rustmpeg_util::AV_PIX_FMT_YUV420P,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 0x0,
        frame_size: 144000, // SMPTE-314M - 625/50 (PAL)
        difseg_size: 12,
        n_difchan: 1,
        time_base: AVRational::new(1, 25),
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: [AVRational::new(16, 15), AVRational::new(64, 45)],
        pix_fmt: AV_PIX_FMT_YUV411P,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 0,
        video_stype: 0x4,
        frame_size: 240000, // SMPTE-314M - 525/60 (NTSC) 50 Mbps
        difseg_size: 10,    // also known as "DVCPRO50"
        n_difchan: 2,
        time_base: AVRational::new(1001, 30000),
        ltc_divisor: 30,
        height: 480,
        width: 720,
        sar: [AVRational::new(8, 9), AVRational::new(32, 27)],
        pix_fmt: rustmpeg_util::AV_PIX_FMT_YUV422P,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 90,
        audio_min_samples: [1580, 1452, 1053],
        audio_samples_dist: [1600, 1602, 1602, 1602, 1602],
        audio_shuffle: &DV_AUDIO_SHUFFLE525,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 0x4,
        frame_size: 288000, // SMPTE-314M - 625/50 (PAL) 50 Mbps
        difseg_size: 12,    // also known as "DVCPRO50"
        n_difchan: 2,
        time_base: AVRational::new(1, 25),
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: [AVRational::new(16, 15), AVRational::new(64, 45)],
        pix_fmt: rustmpeg_util::AV_PIX_FMT_YUV422P,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 0,
        video_stype: 0x14,
        frame_size: 480000, // SMPTE-370M - 1080i60 100 Mbps
        difseg_size: 10,    // also known as "DVCPRO HD"
        n_difchan: 4,
        time_base: AVRational::new(1001, 30000),
        ltc_divisor: 30,
        height: 1080,
        width: 1280,
        sar: [AVRational::new(1, 1), AVRational::new(3, 2)],
        pix_fmt: rustmpeg_util::AV_PIX_FMT_YUV422P,
        bpm: 8,
        block_sizes: &BLOCK_SIZES_DV100,
        audio_stride: 90,
        audio_min_samples: [1580, 1452, 1053],
        audio_samples_dist: [1600, 1602, 1602, 1602, 1602],
        audio_shuffle: &DV_AUDIO_SHUFFLE525,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 0x14,
        frame_size: 576000, // SMPTE-370M - 1080i50 100 Mbps
        difseg_size: 12,    // also known as "DVCPRO HD"
        n_difchan: 4,
        time_base: AVRational::new(1, 25),
        ltc_divisor: 25,
        height: 1080,
        width: 1440,
        sar: [AVRational::new(1, 1), AVRational::new(4, 3)],
        pix_fmt: rustmpeg_util::AV_PIX_FMT_YUV422P,
        bpm: 8,
        block_sizes: &BLOCK_SIZES_DV100,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 0,
        video_stype: 0x18,
        frame_size: 240000, // SMPTE-370M - 720p60 100 Mbps
        difseg_size: 10,    // also known as "DVCPRO HD"
        n_difchan: 2,
        time_base: AVRational::new(1001, 60000),
        ltc_divisor: 60,
        height: 720,
        width: 960,
        sar: [AVRational::new(1, 1), AVRational::new(4, 3)],
        pix_fmt: rustmpeg_util::AV_PIX_FMT_YUV422P,
        bpm: 8,
        block_sizes: &BLOCK_SIZES_DV100,
        audio_stride: 90,
        audio_min_samples: [1580, 1452, 1053],
        audio_samples_dist: [1600, 1602, 1602, 1602, 1602],
        audio_shuffle: &DV_AUDIO_SHUFFLE525,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 0x18,
        frame_size: 288000, // SMPTE-370M - 720p50 100 Mbps
        difseg_size: 12,    // also known as "DVCPRO HD"
        n_difchan: 2,
        time_base: AVRational::new(1, 50),
        ltc_divisor: 50,
        height: 720,
        width: 960,
        sar: [AVRational::new(1, 1), AVRational::new(4, 3)],
        pix_fmt: rustmpeg_util::AV_PIX_FMT_YUV422P,
        bpm: 8,
        block_sizes: &BLOCK_SIZES_DV100,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
    AVDVProfile {
        dsf: 1,
        video_stype: 0x1,
        frame_size: 144000, // IEC 61883-5 - 625/50 (PAL)
        difseg_size: 12,
        n_difchan: 1,
        time_base: AVRational::new(1, 25),
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: [AVRational::new(16, 15), AVRational::new(64, 45)],
        pix_fmt: rustmpeg_util::AV_PIX_FMT_YUV420P,
        bpm: 6,
        block_sizes: &BLOCK_SIZES_DV2550,
        audio_stride: 108,
        audio_min_samples: [1896, 1742, 1264],
        audio_samples_dist: [1920, 1920, 1920, 1920, 1920],
        audio_shuffle: &DV_AUDIO_SHUFFLE625,
    },
];

/// `ff_dv_frame_profile()` (dv_profile.c). `codec` is NULL (the local model
/// has no AVCodecContext); the `SL25` special case is therefore unreachable
/// (documented).
pub fn av_dv_frame_profile<'a>(
    sys: Option<&'a AVDVProfile>,
    frame: &[u8],
    buf_size: u32,
) -> Option<&'a AVDVProfile> {
    let buf_size = buf_size as usize;
    if buf_size < DV_PROFILE_BYTES {
        return None;
    }

    let dsf = i32::from((frame[3] & 0x80) >> 7);
    let stype = i32::from(frame[80 * 5 + 48 + 3] & 0x1f);
    let pal = (frame[80 * 5 + 48 + 3] & 0x20) != 0;

    // 576i50 25Mbps 4:1:1 is a special case
    // (the `stype == 31 && codec->codec_tag == "SL25" && 720x576` branch is
    // unreachable: the local model has no AVCodecContext)
    if dsf == 1 && stype == 0 && frame[4] & 0x07 != 0 {
        return Some(&DV_PROFILES[2]);
    }

    // hack for trac issues #8333 and #2177, PAL DV files with dsf flag 0 -
    // detect via pal flag and buf_size
    if dsf == 0
        && pal
        && stype == DV_PROFILES[1].video_stype
        && buf_size == DV_PROFILES[1].frame_size as usize
    {
        return Some(&DV_PROFILES[1]);
    }

    for p in &DV_PROFILES {
        if dsf == p.dsf && stype == p.video_stype {
            return Some(p);
        }
    }

    // check if old sys matches and assumes corrupted input
    if let Some(s) = sys {
        if buf_size == s.frame_size as usize {
            return Some(s);
        }
    }

    // hack for trac issue #217, dv files created with QuickTime 3
    if (frame[3] & 0x7f) == 0x3f && frame[80 * 5 + 48 + 3] == 0xff {
        return Some(&DV_PROFILES[dsf as usize]);
    }
    None
}

/// `av_dv_codec_profile()` (dv_profile.c).
pub fn av_dv_codec_profile(width: i32, height: i32, pix_fmt: i32) -> Option<&'static AVDVProfile> {
    av_dv_codec_profile2(width, height, pix_fmt, AVRational::new(0, 0))
}

/// `av_dv_codec_profile2()` (dv_profile.c).
pub fn av_dv_codec_profile2(
    width: i32,
    height: i32,
    pix_fmt: i32,
    frame_rate: AVRational,
) -> Option<&'static AVDVProfile> {
    let mut p: Option<&'static AVDVProfile> = None;
    // frame rate is necessary to select between 720p50 and 720p60 profiles
    let invalid_framerate = frame_rate.num == 0 || frame_rate.den == 0;

    for prof in &DV_PROFILES {
        if height == prof.height && pix_fmt == prof.pix_fmt && width == prof.width {
            if invalid_framerate
                || av_div_q_num(prof.time_base, frame_rate) == 1
            {
                return Some(prof);
            }
            if p.is_none() {
                p = Some(prof);
            }
        }
    }
    p
}

/// `av_div_q(a, b).num` (the C checks `av_div_q(...).num == 1`).
fn av_div_q_num(a: AVRational, b: AVRational) -> i32 {
    // av_div_q = av_mul_q(a, av_inv_q(b)) then av_reduce.
    let inv = AVRational::new(b.den, b.num);
    let num = i64::from(a.num) * i64::from(inv.num);
    let den = i64::from(a.den) * i64::from(inv.den);
    let (n, _d, _exact) = rustmpeg_util::rational::av_reduce(num, den, i64::from(i32::MAX));
    n as i32
}

/// `dv_audio_12to16()` (dv.c).
#[must_use]
pub fn dv_audio_12to16(sample: u16) -> u16 {
    let mut sample = sample;
    let shift;
    let result;

    sample = if sample < 0x800 { sample } else { sample | 0xf000 };
    shift = (sample & 0xf00) >> 8;

    if shift < 0x2 || shift > 0xd {
        result = sample;
    } else if shift < 0x8 {
        let shift = shift - 1;
        result = (sample.wrapping_sub(256 * shift)) << shift;
    } else {
        let shift = 0xe - shift;
        result = ((sample.wrapping_add((256 * shift) + 1)) << shift).wrapping_sub(1);
    }

    result
}

/// `dv_extract_pack()` (dv.c): find a DIF pack of type `t` in `frame`.
pub fn dv_extract_pack(frame: &[u8], t: i32) -> Option<&[u8]> {
    let mut offs = 0usize;

    for c in 0..10 {
        match t {
            x if x == dv_pack_type::AUDIO_SOURCE => {
                offs = if c & 1 != 0 {
                    80 * 6 + 80 * 16 * 0 + 3 + c * 12000
                } else {
                    80 * 6 + 80 * 16 * 3 + 3 + c * 12000
                };
            }
            x if x == dv_pack_type::AUDIO_CONTROL => {
                offs = if c & 1 != 0 {
                    80 * 6 + 80 * 16 * 1 + 3 + c * 12000
                } else {
                    80 * 6 + 80 * 16 * 4 + 3 + c * 12000
                };
            }
            x if x == dv_pack_type::VIDEO_CONTROL => {
                offs = if c & 1 != 0 {
                    80 * 3 + 8 + c * 12000
                } else {
                    80 * 5 + 48 + 5 + c * 12000
                };
            }
            x if x == dv_pack_type::TIMECODE => {
                offs = 80 * 1 + 3 + 3;
            }
            _ => return None,
        }
        if frame.get(offs).copied() == Some(t as u8) {
            break;
        }
    }

    if frame.get(offs).copied() == Some(t as u8) {
        Some(&frame[offs..])
    } else {
        None
    }
}

/// `dv_audio_frequency[3]` (dv.c).
pub const DV_AUDIO_FREQUENCY: [i32; 3] = [48000, 44100, 32000];

/// `dv_extract_audio()` (dv.c): de-shuffle the DV audio into `audio_buf`
/// (the C `ppcm[5]`; indexed by `ipcm`, out-of-range = NULL = stop).
///
/// Returns the size in bytes, 0 (no audio), -1 (unsupported quantization)
/// or `AVERROR_INVALIDDATA`.
pub fn dv_extract_audio(frame: &[u8], audio_buf: &mut [Vec<u8>], sys: &AVDVProfile) -> i32 {
    let mut frame_off = 0usize;
    let size;
    let smpls;
    let freq;
    let quant;
    let half_ch;
    let mut ipcm;

    let as_pack = dv_extract_pack(frame, dv_pack_type::AUDIO_SOURCE);
    let Some(as_pack) = as_pack else {
        // No audio ?
        return 0;
    };

    smpls = i32::from(as_pack[1] & 0x3f); // samples in this frame - min. samples
    freq = i32::from(as_pack[4] >> 3 & 0x07); // 0 - 48kHz, 1 - 44,1kHz, 2 - 32kHz
    quant = i32::from(as_pack[4] & 0x07); // 0 - 16-bit linear, 1 - 12-bit nonlinear

    if quant > 1 {
        return -1; // unsupported quantization
    }

    if freq >= DV_AUDIO_FREQUENCY.len() as i32 {
        return AVERROR_INVALIDDATA;
    }

    size = (sys.audio_min_samples[freq as usize] + smpls) * 4; // 2ch, 2bytes
    half_ch = sys.difseg_size / 2;

    // We work with 720p frames split in half, thus even frames have
    // channels 0,1 and odd 2,3.
    ipcm = if sys.height == 720 && (frame[1] & 0x0C) == 0 { 2 } else { 0 };

    if ipcm + sys.n_difchan > if quant == 1 { 2 } else { 4 } {
        // av_log(... "too many dv pcm frames")
        return AVERROR_INVALIDDATA;
    }

    // for each DIF channel
    for _chan in 0..sys.n_difchan {
        let mut pcm_idx = ipcm;
        ipcm += 1;

        // for each DIF segment
        'seg: for i in 0..sys.difseg_size {
            frame_off += 6 * 80; // skip DIF segment header
            if quant == 1 && i == half_ch {
                // next stereo channel (12-bit mode only)
                pcm_idx = ipcm;
                ipcm += 1;
            }
            let pcm = match audio_buf.get_mut(pcm_idx as usize) {
                Some(p) => p,
                None => break 'seg,
            };

            // for each AV sequence
            for j in 0..9 {
                let mut d = 8;
                while d < 80 {
                    if quant == 0 {
                        // 16-bit quantization
                        let of = i32::from(sys.audio_shuffle[i as usize][j])
                            + (d - 8) / 2 * sys.audio_stride;
                        if of * 2 >= size {
                            d += 2;
                            continue;
                        }

                        // FIXME: maybe we have to admit that DV is a
                        // big-endian PCM
                        pcm[(of * 2) as usize] = frame[frame_off + d as usize + 1];
                        pcm[(of * 2 + 1) as usize] = frame[frame_off + d as usize];

                        if pcm[(of * 2 + 1) as usize] == 0x80 && pcm[(of * 2) as usize] == 0x00 {
                            pcm[(of * 2 + 1) as usize] = 0;
                        }
                    } else {
                        // 12-bit quantization
                        let mut lc = (u16::from(frame[frame_off + d as usize]) << 4)
                            | (u16::from(frame[frame_off + d as usize + 2]) >> 4);
                        let mut rc = (u16::from(frame[frame_off + d as usize + 1]) << 4)
                            | (u16::from(frame[frame_off + d as usize + 2]) & 0x0f);
                        lc = if lc == 0x800 { 0 } else { dv_audio_12to16(lc) };
                        rc = if rc == 0x800 { 0 } else { dv_audio_12to16(rc) };

                        let mut of = i32::from(sys.audio_shuffle[(i % half_ch) as usize][j])
                            + (d - 8) / 3 * sys.audio_stride;
                        if of * 2 >= size {
                            d += 2;
                            continue;
                        }

                        // FIXME: maybe we have to admit that DV is a
                        // big-endian PCM
                        pcm[(of * 2) as usize] = (lc & 0xff) as u8;
                        pcm[(of * 2 + 1) as usize] = (lc >> 8) as u8;
                        of = i32::from(sys.audio_shuffle[(i % half_ch + half_ch) as usize][j])
                            + (d - 8) / 3 * sys.audio_stride;
                        // FIXME: maybe we have to admit that DV is a
                        // big-endian PCM
                        pcm[(of * 2) as usize] = (rc & 0xff) as u8;
                        pcm[(of * 2 + 1) as usize] = (rc >> 8) as u8;
                        d += 1;
                    }
                    d += 2;
                }

                frame_off += 16 * 80; // 15 Video DIFs + 1 Audio DIF
            }
        }
    }

    size
}

/// `DVPacket` (dv.c): the queued audio packet (the C `data` pointer aliases
/// `DVDemuxContext.audio_buf[i]` and is not stored).
#[derive(Debug, Clone, Copy, Default)]
pub struct DVPacket {
    pub pts: i64,
    pub size: i32,
    pub stream_index: i32,
    pub flags: i32,
    pub duration: i64,
    pub pos: i64,
    pub sample_rate: i32,
    pub last_sample_rate: i32,
}

/// `DVDemuxContext` (dv.c). Stream pointers are indices into
/// `AVFormatContext.streams` (see module docs).
#[derive(Debug, Clone)]
pub struct DVDemuxContext {
    pub sys: Option<AVDVProfile>,
    pub vst: Option<i32>,
    pub ast: [Option<i32>; 4],
    pub audio_pkt: [DVPacket; 4],
    pub audio_buf: [Vec<u8>; 4],
    pub ach: i32,
    pub frames: i32,
    pub next_pts_video: i64,
    pub next_pts_audio: i64,
}

impl Default for DVDemuxContext {
    fn default() -> Self {
        // av_mallocz(sizeof(DVDemuxContext))
        Self {
            sys: None,
            vst: None,
            ast: [None; 4],
            audio_pkt: [DVPacket::default(); 4],
            audio_buf: [vec![0u8; 8192], vec![0u8; 8192], vec![0u8; 8192], vec![0u8; 8192]],
            ach: 0,
            frames: 0,
            next_pts_video: 0,
            next_pts_audio: 0,
        }
    }
}

/// `dv_extract_audio_info()` (dv.c).
fn dv_extract_audio_info(
    c: &mut DVDemuxContext,
    s: &mut AVFormatContext,
    frame: &[u8],
) -> i32 {
    let as_pack = dv_extract_pack(frame, dv_pack_type::AUDIO_SOURCE);
    let Some(as_pack) = as_pack else {
        // No audio ?
        c.ach = 0;
        return 0;
    };
    let sys = match &c.sys {
        Some(sys) => sys.clone(),
        None => {
            c.ach = 0;
            return 0;
        }
    };

    let smpls = i32::from(as_pack[1] & 0x3f); // samples in this frame - min. samples
    let freq = i32::from(as_pack[4] >> 3 & 0x07); // 0 - 48kHz, 1 - 44,1kHz, 2 - 32kHz
    let stype = i32::from(as_pack[3] & 0x1f); // 0 - 2CH, 2 - 4CH, 3 - 8CH
    let quant = i32::from(as_pack[4] & 0x07); // 0 - 16-bit linear, 1 - 12-bit nonlinear

    if freq >= DV_AUDIO_FREQUENCY.len() as i32 {
        // av_log(... "Unrecognized audio sample rate index")
        return 0;
    }
    let sr = DV_AUDIO_FREQUENCY[freq as usize];

    if stype > 3 {
        // av_log(... "stype %d is invalid")
        c.ach = 0;
        return 0;
    }

    // note: ach counts PAIRS of channels (i.e. stereo channels)
    let mut ach = [1, 0, 2, 4][stype as usize];
    if ach == 1 && quant != 0 && freq == 2 {
        ach = 2;
    }

    // Dynamic handling of the audio streams in DV
    c.ach = 0;
    for i in 0..ach {
        if c.ast[i as usize].is_none() {
            let st = s.new_stream();
            let idx = st.index;
            avpriv_set_pts_info(st, 64, 1, DV_TIMESCALE_AUDIO as u32);
            st.codecpar.codec_type = rustmpeg_util::AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S16LE;
            st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(0x3);
            st.start_time = 0;
            st.codecpar.bit_rate = i64::from(2 * sr * 16);
            st.codecpar.sample_rate = sr;
            c.audio_pkt[i as usize].last_sample_rate = sr;
            c.audio_pkt[i as usize].size = 0;
            c.audio_pkt[i as usize].stream_index = idx;
            c.audio_pkt[i as usize].flags |= 0x1; // AV_PKT_FLAG_KEY
            c.audio_pkt[i as usize].pts = AV_NOPTS_VALUE;
            c.audio_pkt[i as usize].duration = 0;
            c.audio_pkt[i as usize].pos = -1;
            c.ast[i as usize] = Some(idx);
        }
        c.audio_pkt[i as usize].sample_rate = sr;
    }
    c.ach = ach;

    (sys.audio_min_samples[freq as usize] + smpls) * 4 // 2ch, 2bytes
}

/// `dv_extract_video_info()` (dv.c).
fn dv_extract_video_info(c: &mut DVDemuxContext, s: &mut AVFormatContext, frame: &[u8]) -> i32 {
    let sys = c.sys.clone().unwrap();
    let vst_idx = c.vst.unwrap();
    let st = &mut s.streams[vst_idx as usize];
    let AVStream {
        codecpar: par,
        time_base,
        sample_aspect_ratio,
        avg_frame_rate,
        ..
    } = st;

    *avg_frame_rate = AVRational::new(time_base.den, time_base.num); // av_inv_q

    // finding out SAR is a little bit messy
    let vsc_pack = dv_extract_pack(frame, dv_pack_type::VIDEO_CONTROL);
    let apt = frame[4] & 0x07;
    let is16_9 = vsc_pack
        .map(|p| (p[2] & 0x07) == 0x02 || (apt == 0 && (p[2] & 0x07) == 0x07))
        .unwrap_or(false);
    *sample_aspect_ratio = sys.sar[usize::from(is16_9)];
    par.bit_rate = av_rescale_q(
        i64::from(sys.frame_size),
        AVRational::new(8, 1),
        sys.time_base,
    );
    sys.frame_size
}

/// `dv_extract_timecode()` (dv.c): write the SMPTE timecode into `tc`.
pub fn dv_extract_timecode(c: &DVDemuxContext, frame: &[u8], tc: &mut String) -> i32 {
    let sys = match &c.sys {
        Some(sys) => sys,
        None => return 0,
    };

    // For PAL systems, drop frame bit is replaced by an arbitrary
    // bit so its value should not be considered. Drop frame timecode
    // is only relevant for NTSC systems.
    let prevent_df = sys.ltc_divisor == 25 || sys.ltc_divisor == 50;

    let tc_pack = dv_extract_pack(frame, dv_pack_type::TIMECODE);
    let Some(tc_pack) = tc_pack else {
        return 0;
    };
    let rate = AVRational::new(sys.time_base.den, sys.time_base.num); // av_inv_q
    *tc = av_timecode_make_smpte_tc_string2(rate, av_rb32(&tc_pack[1..]), prevent_df, true);
    1
}

/// `avpriv_dv_init_demux()` (dv.c).
pub fn avpriv_dv_init_demux(s: &mut AVFormatContext) -> DVDemuxContext {
    let mut c = DVDemuxContext::default();

    let st = s.new_stream();
    let idx = st.index;
    st.codecpar.codec_type = rustmpeg_util::AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
    st.start_time = 0;
    avpriv_set_pts_info(st, 64, 1, DV_TIMESCALE_VIDEO as u32);
    c.vst = Some(idx);

    // Audio streams are added later as they are encountered.
    s.flags |= 0x0001; // AVFMTCTX_NOHEADER

    c
}

/// `avpriv_dv_get_packet()` (dv.c): return the next queued audio packet.
pub fn avpriv_dv_get_packet(
    c: &mut DVDemuxContext,
    pkt: &mut rustmpeg_util::frame::AVPacket,
) -> i32 {
    let mut size = -1;

    for i in 0..c.ach {
        if c.ast[i as usize].is_some() && c.audio_pkt[i as usize].size != 0 {
            let dpkt = &mut c.audio_pkt[i as usize];
            let n = dpkt.size as usize;

            pkt.buf = Some(rustmpeg_util::frame::AVBuffer::from_bytes(
                &c.audio_buf[i as usize][..n],
            ));
            pkt.offset = 0;
            pkt.stream_index = dpkt.stream_index;
            pkt.flags = dpkt.flags;
            pkt.pts = dpkt.pts;
            pkt.duration = dpkt.duration;
            pkt.pos = dpkt.pos;

            dpkt.size = 0;
            size = n as i32;

            if dpkt.last_sample_rate != dpkt.sample_rate {
                let payload = ff_add_param_change_bytes(None, None, Some(dpkt.sample_rate), None, None);
                let _ = rustmpeg_codec_core::packet::av_packet_add_side_data(
                    pkt,
                    rustmpeg_util::codec_par::AV_PKT_DATA_PARAM_CHANGE,
                    payload,
                );
                dpkt.last_sample_rate = dpkt.sample_rate;
            }

            break;
        }
    }

    size
}

/// `avpriv_dv_produce_packet()` (dv.c).
///
/// `pkt` is `None` for the C NULL (audio-only). The video packet data is
/// copied from `buf` (the C aliases it).
pub fn avpriv_dv_produce_packet(
    c: &mut DVDemuxContext,
    s: &mut AVFormatContext,
    pkt: Option<&mut rustmpeg_util::frame::AVPacket>,
    buf: &[u8],
    buf_size: i32,
    pos: i64,
) -> i32 {
    if buf_size < DV_PROFILE_BYTES as i32
        || {
            c.sys = av_dv_frame_profile(c.sys.as_ref(), buf, buf_size as u32).cloned();
            c.sys.is_none()
        }
        || buf_size < c.sys.as_ref().unwrap().frame_size
    {
        return AVERROR_INVALIDDATA;
    }

    // Queueing audio packet
    // FIXME: in case of no audio/bad audio we have to do something
    let size = dv_extract_audio_info(c, s, buf);
    if size < 0 {
        return size;
    }

    let (pts, duration) = if c.ach != 0 {
        let vst_tb = s.streams[c.vst.unwrap() as usize].time_base;
        let ast0_tb = s.streams[c.ast[0].unwrap() as usize].time_base;
        let next_pts_video = av_rescale_q(c.next_pts_video, vst_tb, ast0_tb);

        let duration = av_rescale_q(
            i64::from(size / 4),
            AVRational::new(1, c.audio_pkt[0].sample_rate),
            ast0_tb,
        );

        // if audio timestamps are more than one frame away from video,
        // assume desync happened (e.g. due to dropped audio frames) and
        // resynchronize
        let pts = if (next_pts_video - c.next_pts_audio).abs() >= duration {
            next_pts_video
        } else {
            c.next_pts_audio
        };

        c.next_pts_audio = pts + duration;
        (pts, duration)
    } else {
        (AV_NOPTS_VALUE, 0)
    };

    for i in 0..c.ach {
        let dpkt = &mut c.audio_pkt[i as usize];
        dpkt.pos = pos;
        dpkt.size = size;
        dpkt.pts = pts;
        dpkt.duration = duration;
    }
    if c.ach != 0 {
        let sys = c.sys.clone().unwrap();
        dv_extract_audio(buf, &mut c.audio_buf, &sys);
    }

    // We work with 720p frames split in half, thus even frames have
    // channels 0,1 and odd 2,3.
    if c.sys.as_ref().unwrap().height == 720 {
        if buf[1] & 0x0C != 0 {
            c.audio_pkt[2].size = 0;
            c.audio_pkt[3].size = 0;
        } else {
            c.audio_pkt[0].size = 0;
            c.audio_pkt[1].size = 0;
        }
    }

    // return the video packet, if the caller wants it
    let mut ret_size = size;
    if let Some(pkt) = pkt {
        let sys = c.sys.clone().unwrap();
        let vst_idx = c.vst.unwrap();
        let vst_tb = s.streams[vst_idx as usize].time_base;
        let vst_index = s.streams[vst_idx as usize].index;
        let size = dv_extract_video_info(c, s, buf);

        pkt.buf = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&buf[..size as usize]));
        pkt.offset = 0;
        pkt.pos = pos;
        pkt.flags |= 0x1; // AV_PKT_FLAG_KEY
        pkt.stream_index = vst_index;
        pkt.pts = c.next_pts_video;
        pkt.duration = av_rescale_q(1, sys.time_base, vst_tb);

        c.next_pts_video += pkt.duration;
        ret_size = size;
    }

    c.frames += 1;

    ret_size
}

/// `ff_dv_ts_reset()` (dv.c).
pub fn ff_dv_ts_reset(c: &mut DVDemuxContext, s: &AVFormatContext, ts: i64) {
    c.frames = if c.sys.is_none() {
        0
    } else {
        let vst_tb = s.streams[c.vst.unwrap() as usize].time_base;
        av_rescale_q(ts, vst_tb, c.sys.as_ref().unwrap().time_base) as i32
    };
    c.next_pts_video = ts;
    c.next_pts_audio = if c.sys.is_none() || c.ast[0].is_none() {
        AV_NOPTS_VALUE
    } else {
        let vst_tb = s.streams[c.vst.unwrap() as usize].time_base;
        let ast0_tb = s.streams[c.ast[0].unwrap() as usize].time_base;
        av_rescale_q(ts, vst_tb, ast0_tb)
    };

    c.audio_pkt[0].size = 0;
    c.audio_pkt[1].size = 0;
    c.audio_pkt[2].size = 0;
    c.audio_pkt[3].size = 0;
}

/// `dv_frame_offset()` (dv.c). `data_offset` is 0 for raw DV.
pub fn dv_frame_offset<O>(
    s: &mut AVFormatContext,
    c: &DVDemuxContext,
    timestamp: &mut i64,
    pb: &mut AVIOContext<O>,
) -> i64 {
    // FIXME: sys may be wrong if last dv_read_packet() failed (buffer is junk)
    let sys = c.sys.as_ref().unwrap();
    let frame_size = sys.frame_size;
    let vst_tb = s.streams[c.vst.unwrap() as usize].time_base;
    let frame_count = av_rescale_q(*timestamp, vst_tb, sys.time_base);
    let mut offset;
    let size = pb.avio_size() - 0; // si->data_offset == 0 for raw DV
    let max_offset = ((size - 1) / i64::from(frame_size)) * i64::from(frame_size);

    offset = i64::from(frame_size) * frame_count;

    if size >= 0 && offset > max_offset {
        offset = max_offset;
    } else if offset < 0 {
        offset = 0;
    }

    *timestamp = av_rescale_q(offset / i64::from(frame_size), sys.time_base, vst_tb);

    offset
}

/// `dv_probe()` (dv.c).
pub fn dv_probe(p: &[u8]) -> i32 {
    let mut marker_pos = 0usize;
    let mut matches = 0i32;
    let mut firstmatch = 0i32;
    let mut secondary_matches = 0i32;

    if p.len() < 5 {
        return 0;
    }

    let mut i = 0usize;
    while i + 4 < p.len() {
        let state = u32::from_be_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
        if (state & 0x0007_f840) == 0x0007_0000 {
            // any section header, also with seq/chan num != 0,
            // should appear around every 12000 bytes, at least 10 per frame
            if (state & 0xff07_ff7f) == 0x1f07_003f {
                secondary_matches += 1;
                if (state & 0xffff_ff7f) == 0x1f07_003f {
                    matches += 1;
                    if i == 0 {
                        firstmatch = 1;
                    }
                }
            }
            if state == 0x003f_0700 || state == 0xff3f_0700 {
                marker_pos = i;
            }
            if state == 0xff3f_0701 && i.wrapping_sub(marker_pos) == 80 {
                matches += 1;
            }
        }
        i += 1;
    }

    if matches != 0 && (p.len() as i32) / matches < 1024 * 1024 {
        if matches > 4
            || firstmatch != 0
            || (secondary_matches >= 10 && (p.len() as i32) / secondary_matches < 24000)
        {
            // not max to avoid dv in mov to match
            return probe_score::MAX * 3 / 4;
        }
        return probe_score::MAX / 4;
    }
    0
}

// Silence unused-import warnings for items only used by the oracle/tests.
#[allow(dead_code)]
fn _unused() {
    let _ = av_rescale_q_rnd(0, AVRational::new(1, 1), AVRational::new(1, 1), AvRounding::Zero);
    let _ = AV_INPUT_BUFFER_PADDING_SIZE;
    let _ = flags::GENPTS;
    let _ = ERANGE;
    let _ = av_rl32(&[0u8; 4]);
    let _ = dv_section_type::HEADER;
}
