//! `libavcodec/vc2enc.c` - SMPTE VC-2 (Dirac HQ) encoder.
//!
//! Literal port of the upstream VC-2 encoder:
//! * parse-info units (`encode_parse_info`), sequence header, auxiliary data
//!   unit, picture header, wavelet transform parameters and quantiser matrix;
//! * rate control (`calc_slice_sizes`, `rate_control`, `count_hq_slice`)
//!   including the slice-size redistribution loop;
//! * per-slice encoding (`encode_slices`, `encode_hq_slice`, `encode_subband`)
//!   with the interleaved unsigned Exp-Golomb code (`put_vc2_ue_uint`);
//! * the plane DWT driver (`dwt_plane`) using [`crate::vc2enc_dwt`].
//!
//! The encoder uses a local [`BitWriter`] that reproduces `PutBitContext`
//! (`BUF_BITS = 64`, big-endian) exactly, including the ability to patch
//! earlier output bytes (`AV_WB32(s->pb.buf + s->next_parse_offset + 5,
//! dist)` in `encode_parse_info`).
//!
//! Tables `ff_dirac_default_qmat` and `ff_dirac_qscale_tab` are copied from
//! `libavcodec/diractab.c` (the module is registered under
//! `vc2enc_dwt`/`dirac` elsewhere but this crate needs its own constants).

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_DIRAC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{
    av_clip, av_log2, av_pix_fmt_desc_get, av_rescale, AVRational, AVFrame, AVPacket,
    AVERROR_EOF, AVERROR_INVALIDDATA,
};

use crate::vc2enc_dwt::{
    Vc2TransformContext, VC2_TRANSFORM_5_3, VC2_TRANSFORM_9_7, VC2_TRANSFORM_HAAR,
    VC2_TRANSFORM_HAAR_S,
};

const AVERROR_EINVAL: i32 = -22;

// Pixel formats not all exported by rustmpeg-util.
const AV_PIX_FMT_YUV420P12LE: i32 = 123;
const AV_PIX_FMT_YUV422P12LE: i32 = 127;
const AV_PIX_FMT_YUV444P12LE: i32 = 131;

/// `MAX_DWT_LEVELS` (`libavcodec/dirac.h`).
const MAX_DWT_LEVELS: usize = 5;

/// `DIRAC_MAX_QUANT_INDEX` = number of entries in `ff_dirac_qscale_tab`.
const DIRAC_MAX_QUANT_INDEX: i32 = 116;

// Dirac parse codes (`libavcodec/dirac.h`).
const DIRAC_PCODE_SEQ_HEADER: i32 = 0x00;
const DIRAC_PCODE_END_SEQ: i32 = 0x10;
const DIRAC_PCODE_AUX: i32 = 0x20;
const DIRAC_PCODE_PICTURE_HQ: i32 = 0xE8;

/// `enum VC2_QM`.
const VC2_QM_DEF: i32 = 0;
const VC2_QM_COL: i32 = 1;
#[allow(dead_code)]
const VC2_QM_FLAT: i32 = 2;

/// `MAX_PLANES`.
const MAX_PLANES: usize = 3;

/// `SLICE_REDIST_TOTAL`.
const SLICE_REDIST_TOTAL: usize = 150;

/// `AVCOL_RANGE_*`.
const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
const AVCOL_RANGE_MPEG: i32 = 1;
const AVCOL_RANGE_JPEG: i32 = 2;

const AV_FIELD_UNKNOWN: i32 = 0;
const AV_FIELD_PROGRESSIVE: i32 = 1;

const FF_COMPLIANCE_STRICT: i32 = 1;

/// `ff_dirac_default_qmat[7][4][4]` (`diractab.c`).
const DIRAC_DEFAULT_QMAT: [[[u8; 4]; 4]; 7] = [
    [[5, 3, 3, 0], [0, 4, 4, 1], [0, 5, 5, 2], [0, 6, 6, 3]],
    [[4, 2, 2, 0], [0, 4, 4, 2], [0, 5, 5, 3], [0, 7, 7, 5]],
    [[5, 3, 3, 0], [0, 4, 4, 1], [0, 5, 5, 2], [0, 6, 6, 3]],
    [[8, 4, 4, 0], [0, 4, 4, 0], [0, 4, 4, 0], [0, 4, 4, 0]],
    [[8, 4, 4, 0], [0, 4, 4, 0], [0, 4, 4, 0], [0, 4, 4, 0]],
    [[0, 4, 4, 8], [0, 8, 8, 12], [0, 13, 13, 17], [0, 17, 17, 21]],
    [[3, 1, 1, 0], [0, 4, 4, 2], [0, 6, 6, 5], [0, 9, 9, 7]],
];

/// `ff_dirac_qscale_tab[116]` (`diractab.c`).
const DIRAC_QSCALE_TAB: [i32; 116] = [
    4, 5, 6, 7, 8, 10, 11, 13, 16, 19, 23, 27, 32, 38, 45, 54, 64, 76, 91, 108, 128, 152, 181,
    215, 256, 304, 362, 431, 512, 609, 724, 861, 1024, 1218, 1448, 1722, 2048, 2435, 2896, 3444,
    4096, 4871, 5793, 6889, 8192, 9742, 11585, 13777, 16384, 19484, 23170, 27554, 32768, 38968,
    46341, 55109, 65536, 77936, 92682, 110218, 131072, 155872, 185364, 220436, 262144, 311744,
    370728, 440872, 524288, 623487, 741455, 881744, 1048576, 1246974, 1482910, 1763488,
    2097152, 2493948, 2965821, 3526975, 4194304, 4987896, 5931642, 7053950, 8388608, 9975792,
    11863283, 14107901, 16777216, 19951585, 23726566, 28215802, 33554432, 39903169, 47453133,
    56431603, 67108864, 79806339, 94906266, 112863206, 134217728, 159612677, 189812531,
    225726413, 268435456, 319225354, 379625062, 451452825, 536870912, 638450708, 759250125,
    902905651, 1073741824, 1276901417, 1518500250, 1805811301,
];

const fn build_golomb_tables() -> ([u16; 256], [u16; 256], [u8; 256]) {
    let mut inter = [0u16; 256];
    let mut top = [0u16; 256];
    let mut glen = [0u8; 256];
    inter[1] = 1;
    let mut i = 2usize;
    while i < 256 {
        glen[i] = glen[i >> 1] + 2;
        inter[i] = (inter[i >> 1] << 2) | ((i & 1) as u16);
        top[i] = inter[i] ^ (1u16 << glen[i]);
        i += 1;
    }
    (inter, top, glen)
}

const GOLOMB_TABLES: ([u16; 256], [u16; 256], [u8; 256]) = build_golomb_tables();

const fn build_qscale_len_tab() -> [u8; 116] {
    let mut t = [0u8; 116];
    let mut i = 0usize;
    while i < 116 {
        t[i] = (av_log2(DIRAC_QSCALE_TAB[i] as u32) + 32) as u8;
        i += 1;
    }
    t
}

const QSCALE_LEN_TAB: [u8; 116] = build_qscale_len_tab();

const VC2_QM_COL_TAB: [[u8; 4]; 5] = [
    [20, 9, 15, 4],
    [0, 6, 6, 4],
    [0, 3, 3, 5],
    [0, 3, 5, 1],
    [0, 11, 10, 11],
];

const VC2_QM_FLAT_TAB: [[u8; 4]; 5] = [[0; 4]; 5];

struct Vc2BaseVideoFormat {
    pix_fmt: i32,
    time_base: AVRational,
    width: i32,
    height: i32,
    interlaced: bool,
    level: i32,
    #[allow(dead_code)]
    name: &'static str,
}

const BASE_VIDEO_FMTS: [Vc2BaseVideoFormat; 23] = [
    Vc2BaseVideoFormat {
        pix_fmt: 0,
        time_base: AVRational { num: 0, den: 0 },
        width: 0,
        height: 0,
        interlaced: false,
        level: 0,
        name: "",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV420P,
        time_base: AVRational { num: 1001, den: 15000 },
        width: 176,
        height: 120,
        interlaced: false,
        level: 1,
        name: "QSIF525",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV420P,
        time_base: AVRational { num: 2, den: 25 },
        width: 176,
        height: 144,
        interlaced: false,
        level: 1,
        name: "QCIF",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV420P,
        time_base: AVRational { num: 1001, den: 15000 },
        width: 352,
        height: 240,
        interlaced: false,
        level: 1,
        name: "SIF525",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV420P,
        time_base: AVRational { num: 2, den: 25 },
        width: 352,
        height: 288,
        interlaced: false,
        level: 1,
        name: "CIF",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV420P,
        time_base: AVRational { num: 1001, den: 15000 },
        width: 704,
        height: 480,
        interlaced: false,
        level: 1,
        name: "4SIF525",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV420P,
        time_base: AVRational { num: 2, den: 25 },
        width: 704,
        height: 576,
        interlaced: false,
        level: 1,
        name: "4CIF",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1001, den: 30000 },
        width: 720,
        height: 480,
        interlaced: true,
        level: 2,
        name: "SD480I-60",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1, den: 25 },
        width: 720,
        height: 576,
        interlaced: true,
        level: 2,
        name: "SD576I-50",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1001, den: 60000 },
        width: 1280,
        height: 720,
        interlaced: false,
        level: 3,
        name: "HD720P-60",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1, den: 50 },
        width: 1280,
        height: 720,
        interlaced: false,
        level: 3,
        name: "HD720P-50",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1001, den: 30000 },
        width: 1920,
        height: 1080,
        interlaced: true,
        level: 3,
        name: "HD1080I-60",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1, den: 25 },
        width: 1920,
        height: 1080,
        interlaced: true,
        level: 3,
        name: "HD1080I-50",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1001, den: 60000 },
        width: 1920,
        height: 1080,
        interlaced: false,
        level: 3,
        name: "HD1080P-60",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1, den: 50 },
        width: 1920,
        height: 1080,
        interlaced: false,
        level: 3,
        name: "HD1080P-50",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV444P12LE,
        time_base: AVRational { num: 1, den: 24 },
        width: 2048,
        height: 1080,
        interlaced: false,
        level: 4,
        name: "DC2K",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV444P12LE,
        time_base: AVRational { num: 1, den: 24 },
        width: 4096,
        height: 2160,
        interlaced: false,
        level: 5,
        name: "DC4K",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1001, den: 60000 },
        width: 3840,
        height: 2160,
        interlaced: false,
        level: 6,
        name: "UHDTV 4K-60",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1, den: 50 },
        width: 3840,
        height: 2160,
        interlaced: false,
        level: 6,
        name: "UHDTV 4K-50",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1001, den: 60000 },
        width: 7680,
        height: 4320,
        interlaced: false,
        level: 7,
        name: "UHDTV 8K-60",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1, den: 50 },
        width: 7680,
        height: 4320,
        interlaced: false,
        level: 7,
        name: "UHDTV 8K-50",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1001, den: 24000 },
        width: 1920,
        height: 1080,
        interlaced: false,
        level: 3,
        name: "HD1080P-24",
    },
    Vc2BaseVideoFormat {
        pix_fmt: AV_PIX_FMT_YUV422P10LE,
        time_base: AVRational { num: 1001, den: 30000 },
        width: 720,
        height: 486,
        interlaced: true,
        level: 2,
        name: "SD Pro486",
    },
];

// ---------------------------------------------------------------------------
// Local bit writer (PutBitContext, BUF_BITS = 64, big-endian)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct BitWriter {
    bit_buf: u64,
    bit_left: i32,
    buf: Vec<u8>,
    buf_ptr: usize,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            bit_buf: 0,
            bit_left: 64,
            buf: Vec::with_capacity(cap),
            buf_ptr: 0,
        }
    }

    fn put_bits_no_assert(&mut self, n: i32, value: u64) {
        if n <= 0 {
            return;
        }
        let mut bit_buf = self.bit_buf;
        let mut bit_left = self.bit_left;
        if n < bit_left {
            bit_buf = (bit_buf << n) | value;
            bit_left -= n;
        } else {
            bit_buf <<= bit_left;
            bit_buf |= value >> (n - bit_left);
            let pos = self.buf_ptr;
            if self.buf.len() < pos + 8 {
                self.buf.resize(pos + 8, 0);
            }
            self.buf[pos..pos + 8].copy_from_slice(&bit_buf.to_be_bytes());
            self.buf_ptr = pos + 8;
            bit_left += 64 - n;
            bit_buf = value;
        }
        self.bit_buf = bit_buf;
        self.bit_left = bit_left;
    }

    fn put_bits(&mut self, n: i32, value: u64) {
        if n <= 0 {
            return;
        }
        let masked = if n < 64 {
            value & ((1u64 << n) - 1)
        } else {
            value
        };
        self.put_bits_no_assert(n, masked);
    }

    fn put_bits32(&mut self, value: u32) {
        self.put_bits_no_assert(32, u64::from(value));
    }

    fn put_bits63(&mut self, n: i32, value: u64) {
        if n <= 0 {
            return;
        }
        let masked = if n < 64 {
            value & ((1u64 << n) - 1)
        } else {
            value
        };
        self.put_bits_no_assert(n, masked);
    }

    fn flush_put_bits(&mut self) {
        if self.bit_left < 64 {
            self.bit_buf <<= self.bit_left;
        }
        while self.bit_left < 64 {
            if self.buf.len() <= self.buf_ptr {
                self.buf.resize(self.buf_ptr + 1, 0);
            }
            self.buf[self.buf_ptr] = (self.bit_buf >> 56) as u8;
            self.buf_ptr += 1;
            self.bit_buf <<= 8;
            self.bit_left += 8;
        }
        self.bit_left = 64;
        self.bit_buf = 0;
    }

    fn put_bytes_count(&self, round_up: bool) -> i32 {
        self.buf_ptr as i32
            + ((64 - self.bit_left + if round_up { 7 } else { 0 }) >> 3)
    }

    fn put_bits_ptr(&self) -> usize {
        self.buf_ptr
    }

    fn align_put_bits(&mut self) {
        let n = self.bit_left & 7;
        self.put_bits(n, 0);
    }

    fn skip_put_bytes(&mut self, n: i32) {
        if n < 0 {
            return;
        }
        self.buf_ptr += n as usize;
        if self.buf.len() < self.buf_ptr {
            self.buf.resize(self.buf_ptr, 0);
        }
    }

    fn write_be32_at(&mut self, pos: usize, val: u32) {
        if self.buf.len() < pos + 4 {
            self.buf.resize(pos + 4, 0);
        }
        self.buf[pos..pos + 4].copy_from_slice(&val.to_be_bytes());
    }

    fn write_at(&mut self, pos: usize, data: &[u8]) {
        if self.buf.len() < pos + data.len() {
            self.buf.resize(pos + data.len(), 0);
        }
        self.buf[pos..pos + data.len()].copy_from_slice(data);
    }

    fn fill_at(&mut self, pos: usize, byte: u8, len: usize) {
        if self.buf.len() < pos + len {
            self.buf.resize(pos + len, 0);
        }
        self.buf[pos..pos + len].fill(byte);
    }

    fn output(&self) -> &[u8] {
        &self.buf[..self.buf_ptr.min(self.buf.len())]
    }

    fn finish(&mut self) -> Vec<u8> {
        self.flush_put_bits();
        self.output().to_vec()
    }
}

fn ff_put_string(pb: &mut BitWriter, string: &[u8], terminate_string: bool) {
    for &c in string {
        if c == 0 {
            break;
        }
        pb.put_bits(8, u64::from(c));
    }
    if terminate_string {
        pb.put_bits(8, 0);
    }
}

// ---------------------------------------------------------------------------
// Context structures
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug)]
struct SubBand {
    buf_offset: usize,
    stride: usize,
    width: usize,
    height: usize,
}

#[derive(Clone, Debug)]
struct Plane {
    band: [[SubBand; 4]; MAX_DWT_LEVELS],
    coef_buf: Vec<i32>,
    width: i32,
    height: i32,
    dwt_width: i32,
    dwt_height: i32,
    coef_stride: i32,
}

impl Default for Plane {
    fn default() -> Self {
        Self {
            band: [[SubBand::default(); 4]; MAX_DWT_LEVELS],
            coef_buf: Vec::new(),
            width: 0,
            height: 0,
            dwt_width: 0,
            dwt_height: 0,
            coef_stride: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct SliceArgs {
    cache: [i32; DIRAC_MAX_QUANT_INDEX as usize],
    x: i32,
    y: i32,
    quant_idx: i32,
    bits_ceil: i32,
    bits_floor: i32,
    bytes: i32,
    /// Byte offset in the packet buffer assigned by `encode_slices`.
    buf_offset: usize,
}

impl Default for SliceArgs {
    fn default() -> Self {
        Self {
            cache: [0; DIRAC_MAX_QUANT_INDEX as usize],
            x: 0,
            y: 0,
            quant_idx: 0,
            bits_ceil: 0,
            bits_floor: 0,
            bytes: 0,
            buf_offset: 0,
        }
    }
}

/// Options mirroring the `AVOption` table of `vc2enc` (names/defaults/range).
#[derive(Clone, Debug)]
pub struct Vc2EncOptions {
    /// `tolerance` (default 5.0, range 0..45).
    pub tolerance: f64,
    /// `slice_width` (default 32, range 32..1024).
    pub slice_width: i32,
    /// `slice_height` (default 16, range 8..1024).
    pub slice_height: i32,
    /// `wavelet_depth` (default 4, range 1..5).
    pub wavelet_depth: i32,
    /// `wavelet_type` (default `VC2_TRANSFORM_9_7` = 0).
    pub wavelet_type: i32,
    /// `qm` (default `VC2_QM_DEF` = 0).
    pub qm: i32,
    /// `AVCodecContext.time_base` (used by the rate control and header).
    pub time_base: AVRational,
    /// `AVCodecContext.strict_std_compliance` (default `FF_COMPLIANCE_NORMAL` = 0).
    pub strict_std_compliance: i32,
    /// `AV_CODEC_FLAG_BITEXACT`: use `"Lavc"` as the auxiliary ident.
    pub bitexact: bool,
    /// Auxiliary ident used when `bitexact` is false. Defaults to
    /// `"Lavc63.24.100"` (the system ffmpeg 9.1 oracle build).
    pub libavcodec_ident: String,
    /// `AVCodecContext.bit_rate` used when `AVCodecParameters.bit_rate` is 0
    /// (upstream codec default `"b" = 600000000`).
    pub bit_rate: i64,
}

impl Default for Vc2EncOptions {
    fn default() -> Self {
        Self {
            tolerance: 5.0,
            slice_width: 32,
            slice_height: 16,
            wavelet_depth: 4,
            wavelet_type: VC2_TRANSFORM_9_7 as i32,
            qm: VC2_QM_DEF,
            time_base: AVRational::new(1, 25),
            strict_std_compliance: 0,
            bitexact: false,
            libavcodec_ident: "Lavc63.24.100".to_string(),
            bit_rate: 600_000_000,
        }
    }
}

/// SMPTE VC-2 encoder (`ff_vc2_encoder`).
pub struct Vc2Encoder {
    pub opts: Vc2EncOptions,

    // AVCodecContext pieces
    width: i32,
    height: i32,
    pix_fmt: i32,
    time_base: AVRational,
    sample_aspect_ratio: AVRational,
    field_order: i32,
    color_range: i32,
    color_primaries: i32,
    color_trc: i32,
    colorspace: i32,
    bit_rate: i64,
    strict_std_compliance: i32,
    bitexact: bool,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVPacket>,

    // VC2EncContext
    ver_major: i32,
    ver_minor: i32,
    profile: i32,
    level: i32,
    base_vf: i32,
    strict_compliance: i32,
    interlaced: i32,
    diff_offset: i32,
    bpp: i32,
    bpp_idx: i32,
    picture_number: u32,
    quant: [[u8; 4]; MAX_DWT_LEVELS],
    custom_quant_matrix: i32,
    qmagic_lut: [[u32; 2]; DIRAC_MAX_QUANT_INDEX as usize],
    num_x: i32,
    num_y: i32,
    prefix_bytes: i32,
    size_scaler: i32,
    chroma_x_shift: i32,
    chroma_y_shift: i32,
    frame_max_bytes: i32,
    slice_max_bytes: i32,
    slice_min_bytes: i32,
    q_ceil: i32,
    q_avg: i32,
    wavelet_idx: i32,
    wavelet_depth: i32,
    quant_matrix: i32,
    next_parse_offset: u32,
    last_parse_code: i32,
    planes: [Plane; MAX_PLANES],
    transforms: Vec<Vc2TransformContext>,
    slice_args: Vec<SliceArgs>,
}

impl Default for Vc2Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vc2Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(Vc2EncOptions::default())
    }

    #[must_use]
    pub fn with_options(opts: Vc2EncOptions) -> Self {
        Self {
            opts,
            width: 0,
            height: 0,
            pix_fmt: -1,
            time_base: AVRational::new(0, 1),
            sample_aspect_ratio: AVRational::new(0, 1),
            field_order: AV_FIELD_UNKNOWN,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            color_primaries: 2,
            color_trc: 2,
            colorspace: 2,
            bit_rate: 0,
            strict_std_compliance: 0,
            bitexact: false,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
            ver_major: 2,
            ver_minor: 0,
            profile: 3,
            level: 3,
            base_vf: -1,
            strict_compliance: 1,
            interlaced: 0,
            diff_offset: 0,
            bpp: 0,
            bpp_idx: 0,
            picture_number: 0,
            quant: [[0; 4]; MAX_DWT_LEVELS],
            custom_quant_matrix: 0,
            qmagic_lut: [[0; 2]; DIRAC_MAX_QUANT_INDEX as usize],
            num_x: 0,
            num_y: 0,
            prefix_bytes: 0,
            size_scaler: 2,
            chroma_x_shift: 0,
            chroma_y_shift: 0,
            frame_max_bytes: 0,
            slice_max_bytes: 0,
            slice_min_bytes: 0,
            q_ceil: DIRAC_MAX_QUANT_INDEX,
            q_avg: 0,
            wavelet_idx: 0,
            wavelet_depth: 4,
            quant_matrix: VC2_QM_DEF,
            next_parse_offset: 0,
            last_parse_code: 0,
            planes: [Plane::default(), Plane::default(), Plane::default()],
            transforms: Vec::new(),
            slice_args: Vec::new(),
        }
    }

    /// `VC2ENC_FLAGS` option: is `pix_fmt` accepted by the encoder?
    fn allowed_pix_fmt(pix_fmt: i32) -> bool {
        matches!(
            pix_fmt,
            AV_PIX_FMT_YUV420P
                | AV_PIX_FMT_YUV422P
                | AV_PIX_FMT_YUV444P
                | AV_PIX_FMT_YUV420P10LE
                | AV_PIX_FMT_YUV422P10LE
                | AV_PIX_FMT_YUV444P10LE
                | AV_PIX_FMT_YUV420P12LE
                | AV_PIX_FMT_YUV422P12LE
                | AV_PIX_FMT_YUV444P12LE
        )
    }

    // -----------------------------------------------------------------------
    // Static helpers / Golomb
    // -----------------------------------------------------------------------

    /// `put_vc2_ue_uint_inline()`.
    fn put_vc2_ue_uint(pb: &mut BitWriter, val: u32) {
        let (inter, top, glen) = &GOLOMB_TABLES;
        let mut val = val.wrapping_add(1);
        let mut pbits: u64 = 1;
        let mut bits: i32 = 1;
        while (val >> 8) != 0 {
            pbits |= u64::from(inter[(val & 0xff) as usize]) << bits;
            val >>= 8;
            bits += 16;
        }
        pbits |= u64::from(top[val as usize]) << bits;
        bits += i32::from(glen[val as usize]);
        pb.put_bits63(bits, pbits);
    }

    /// `count_vc2_ue_uint()`.
    #[inline]
    fn count_vc2_ue_uint(val: u32) -> i32 {
        2 * av_log2(val.wrapping_add(1)) + 1
    }

    // -----------------------------------------------------------------------
    // Header encoding
    // -----------------------------------------------------------------------

    /// `encode_parse_info()`.
    fn encode_parse_info(&mut self, pb: &mut BitWriter, pcode: i32) {
        pb.align_put_bits();
        let cur_pos = pb.put_bytes_count(false) as u32;
        ff_put_string(pb, b"BBCD", false);
        pb.put_bits(8, pcode as u64);

        let dist = cur_pos.wrapping_sub(self.next_parse_offset);
        pb.write_be32_at(self.next_parse_offset as usize + 5, dist);
        self.next_parse_offset = cur_pos;
        pb.put_bits32(if pcode == DIRAC_PCODE_END_SEQ { 13 } else { 0 });
        pb.put_bits32(if self.last_parse_code == DIRAC_PCODE_END_SEQ {
            13
        } else {
            dist
        });
        self.last_parse_code = pcode;
    }

    /// `encode_parse_params()`.
    fn encode_parse_params(&self, pb: &mut BitWriter) {
        Self::put_vc2_ue_uint(pb, self.ver_major as u32);
        Self::put_vc2_ue_uint(pb, self.ver_minor as u32);
        Self::put_vc2_ue_uint(pb, self.profile as u32);
        Self::put_vc2_ue_uint(pb, self.level as u32);
    }

    /// `encode_frame_size()`.
    fn encode_frame_size(&self, pb: &mut BitWriter) {
        pb.put_bits(1, u64::from(!self.strict_compliance_bool()));
        if !self.strict_compliance_bool() {
            Self::put_vc2_ue_uint(pb, self.width as u32);
            Self::put_vc2_ue_uint(pb, self.height as u32);
        }
    }

    #[inline]
    fn strict_compliance_bool(&self) -> bool {
        self.strict_compliance != 0
    }

    /// `encode_sample_fmt()`.
    fn encode_sample_fmt(&self, pb: &mut BitWriter) {
        pb.put_bits(1, u64::from(!self.strict_compliance_bool()));
        if !self.strict_compliance_bool() {
            let idx = if self.chroma_x_shift == 1 && self.chroma_y_shift == 0 {
                1
            } else if self.chroma_x_shift == 1 && self.chroma_y_shift == 1 {
                2
            } else {
                0
            };
            Self::put_vc2_ue_uint(pb, idx as u32);
        }
    }

    /// `encode_scan_format()`.
    fn encode_scan_format(&self, pb: &mut BitWriter) {
        pb.put_bits(1, u64::from(!self.strict_compliance_bool()));
        if !self.strict_compliance_bool() {
            Self::put_vc2_ue_uint(pb, self.interlaced as u32);
        }
    }

    /// `encode_frame_rate()`.
    fn encode_frame_rate(&self, pb: &mut BitWriter) {
        pb.put_bits(1, u64::from(!self.strict_compliance_bool()));
        if !self.strict_compliance_bool() {
            Self::put_vc2_ue_uint(pb, 0);
            Self::put_vc2_ue_uint(pb, self.time_base.den as u32);
            Self::put_vc2_ue_uint(pb, self.time_base.num as u32);
        }
    }

    /// `encode_aspect_ratio()`.
    fn encode_aspect_ratio(&self, pb: &mut BitWriter) {
        pb.put_bits(1, u64::from(!self.strict_compliance_bool()));
        if !self.strict_compliance_bool() {
            Self::put_vc2_ue_uint(pb, 0);
            Self::put_vc2_ue_uint(pb, self.sample_aspect_ratio.num as u32);
            Self::put_vc2_ue_uint(pb, self.sample_aspect_ratio.den as u32);
        }
    }

    /// `encode_clean_area()`.
    fn encode_clean_area(pb: &mut BitWriter) {
        pb.put_bits(1, 0);
    }

    /// `encode_signal_range()`.
    fn encode_signal_range(&self, pb: &mut BitWriter) {
        pb.put_bits(1, u64::from(!self.strict_compliance_bool()));
        if !self.strict_compliance_bool() {
            Self::put_vc2_ue_uint(pb, self.bpp_idx as u32);
        }
    }

    /// `encode_color_spec()`.
    fn encode_color_spec(&self, pb: &mut BitWriter) {
        pb.put_bits(1, u64::from(!self.strict_compliance_bool()));
        if !self.strict_compliance_bool() {
            Self::put_vc2_ue_uint(pb, 0);

            // primaries
            pb.put_bits(1, 1);
            let val = if self.color_primaries == 5 {
                2
            } else if self.color_primaries == 6 || self.color_primaries == 7 {
                1
            } else {
                0
            };
            Self::put_vc2_ue_uint(pb, val);

            // color matrix
            pb.put_bits(1, 1);
            let val = if self.colorspace == 0 {
                3
            } else if self.colorspace == 8 {
                2
            } else if self.colorspace == 5 {
                1
            } else {
                0
            };
            Self::put_vc2_ue_uint(pb, val);

            // transfer function
            pb.put_bits(1, 1);
            let val = if self.color_trc == 8 {
                2
            } else if self.color_trc == 12 {
                1
            } else {
                0
            };
            Self::put_vc2_ue_uint(pb, val);
        }
    }

    /// `encode_source_params()`.
    fn encode_source_params(&self, pb: &mut BitWriter) {
        self.encode_frame_size(pb);
        self.encode_sample_fmt(pb);
        self.encode_scan_format(pb);
        self.encode_frame_rate(pb);
        self.encode_aspect_ratio(pb);
        Self::encode_clean_area(pb);
        self.encode_signal_range(pb);
        self.encode_color_spec(pb);
    }

    /// `encode_seq_header()`.
    fn encode_seq_header(&self, pb: &mut BitWriter) {
        pb.align_put_bits();
        self.encode_parse_params(pb);
        Self::put_vc2_ue_uint(pb, self.base_vf as u32);
        self.encode_source_params(pb);
        Self::put_vc2_ue_uint(pb, self.interlaced as u32); // Frames or fields coding
    }

    /// `encode_picture_header()`.
    fn encode_picture_header(&mut self, pb: &mut BitWriter) {
        pb.align_put_bits();
        pb.put_bits32(self.picture_number);
        self.picture_number = self.picture_number.wrapping_add(1);
    }

    /// `encode_slice_params()`.
    fn encode_slice_params(&self, pb: &mut BitWriter) {
        Self::put_vc2_ue_uint(pb, self.num_x as u32);
        Self::put_vc2_ue_uint(pb, self.num_y as u32);
        Self::put_vc2_ue_uint(pb, self.prefix_bytes as u32);
        Self::put_vc2_ue_uint(pb, self.size_scaler as u32);
    }

    /// `init_quant_matrix()`.
    fn init_quant_matrix(&mut self) {
        if self.wavelet_depth <= 4 && self.quant_matrix == VC2_QM_DEF {
            self.custom_quant_matrix = 0;
            for level in 0..self.wavelet_depth as usize {
                for o in 0..4 {
                    self.quant[level][o] = DIRAC_DEFAULT_QMAT[self.wavelet_idx as usize][level][o];
                }
            }
            return;
        }
        self.custom_quant_matrix = 1;
        if self.quant_matrix == VC2_QM_DEF {
            for level in 0..self.wavelet_depth as usize {
                for o in 0..4 {
                    self.quant[level][o] = if level <= 3 {
                        DIRAC_DEFAULT_QMAT[self.wavelet_idx as usize][level][o]
                    } else {
                        VC2_QM_COL_TAB[level][o]
                    };
                }
            }
        } else if self.quant_matrix == VC2_QM_COL {
            for level in 0..self.wavelet_depth as usize {
                for o in 0..4 {
                    self.quant[level][o] = VC2_QM_COL_TAB[level][o];
                }
            }
        } else {
            for level in 0..self.wavelet_depth as usize {
                for o in 0..4 {
                    self.quant[level][o] = VC2_QM_FLAT_TAB[level][o];
                }
            }
        }
    }

    /// `encode_quant_matrix()`.
    fn encode_quant_matrix(&self, pb: &mut BitWriter) {
        pb.put_bits(1, self.custom_quant_matrix as u64);
        if self.custom_quant_matrix != 0 {
            Self::put_vc2_ue_uint(pb, u32::from(self.quant[0][0]));
            for level in 0..self.wavelet_depth as usize {
                Self::put_vc2_ue_uint(pb, u32::from(self.quant[level][1]));
                Self::put_vc2_ue_uint(pb, u32::from(self.quant[level][2]));
                Self::put_vc2_ue_uint(pb, u32::from(self.quant[level][3]));
            }
        }
    }

    /// `encode_transform_params()`.
    fn encode_transform_params(&self, pb: &mut BitWriter) {
        Self::put_vc2_ue_uint(pb, self.wavelet_idx as u32);
        Self::put_vc2_ue_uint(pb, self.wavelet_depth as u32);
        self.encode_slice_params(pb);
        self.encode_quant_matrix(pb);
    }

    /// `encode_wavelet_transform()`.
    fn encode_wavelet_transform(&self, pb: &mut BitWriter) {
        self.encode_transform_params(pb);
        pb.align_put_bits();
    }

    /// `encode_picture_start()`.
    fn encode_picture_start(&mut self, pb: &mut BitWriter) {
        pb.align_put_bits();
        self.encode_picture_header(pb);
        pb.align_put_bits();
        self.encode_wavelet_transform(pb);
    }

    // -----------------------------------------------------------------------
    // Slice quantisation / bit counting
    // -----------------------------------------------------------------------

    #[inline]
    fn quant_coeff(c: i32, q_m: u64, q_a: u64, q_s: u32) -> u32 {
        let c_abs = c.wrapping_abs() as u64;
        (q_m.wrapping_mul(c_abs).wrapping_add(q_a) >> q_s) as u32
    }

    /// `count_hq_slice()`.
    fn count_hq_slice(&self, slice: &mut SliceArgs, quant_idx: i32) -> i32 {
        if slice.cache[quant_idx as usize] != 0 {
            return slice.cache[quant_idx as usize];
        }
        let mut bits: i32 = 0;
        bits += 8 * self.prefix_bytes;
        bits += 8; // quant_idx

        let mut quants = [[0u8; 4]; MAX_DWT_LEVELS];
        for level in 0..self.wavelet_depth as usize {
            let start = usize::from(level != 0);
            for orientation in start..4 {
                quants[level][orientation] =
                    (quant_idx - i32::from(self.quant[level][orientation])).max(0) as u8;
            }
        }

        for p in 0..3usize {
            let bytes_start = bits >> 3;
            bits += 8;
            for level in 0..self.wavelet_depth as usize {
                let start = usize::from(level != 0);
                for orientation in start..4 {
                    let b = self.planes[p].band[level][orientation];
                    let q_idx = quants[level][orientation] as usize;
                    let q_m = u64::from(self.qmagic_lut[q_idx][0]) << 2;
                    let q_a = u64::from(self.qmagic_lut[q_idx][1]);
                    let q_s = u32::from(QSCALE_LEN_TAB[q_idx]);
                    let left = b.width as i32 * slice.x / self.num_x;
                    let right = b.width as i32 * (slice.x + 1) / self.num_x;
                    let top = b.height as i32 * slice.y / self.num_y;
                    let bottom = b.height as i32 * (slice.y + 1) / self.num_y;
                    for y in top..bottom {
                        let row = b.buf_offset + y as usize * b.stride;
                        for x in left..right {
                            let coeff = self.planes[p]
                                .coef_buf
                                .get(row + x as usize)
                                .copied()
                                .unwrap_or(0);
                            let c_abs = Self::quant_coeff(coeff, q_m, q_a, q_s);
                            bits += Self::count_vc2_ue_uint(c_abs);
                            bits += i32::from(c_abs != 0);
                        }
                    }
                }
            }
            bits += ffalign_i32(bits, 8) - bits;
            let bytes_len = (bits >> 3) - bytes_start - 1;
            let pad_s = ffalign_i32(bytes_len, self.size_scaler) / self.size_scaler;
            let pad_c = pad_s * self.size_scaler - bytes_len;
            bits += pad_c * 8;
        }

        slice.cache[quant_idx as usize] = bits;
        bits
    }

    #[inline]
    fn ssize_round(&self, b: i32) -> i32 {
        ffalign_i32(b, self.size_scaler) + 4 + self.prefix_bytes
    }

    /// `rate_control()`.
    fn rate_control(&self, slice_dat: &mut SliceArgs) {
        let top = slice_dat.bits_ceil;
        let bottom = slice_dat.bits_floor;
        let mut quant_buf = [-1i32, -1i32];
        let mut quant = slice_dat.quant_idx;
        let mut step = 1i32;
        let mut bits_last: i32 = 0;
        let mut bits = self.count_hq_slice(slice_dat, quant);
        while bits > top || bits < bottom {
            let signed_step = if bits > top { step } else { -step };
            quant = av_clip(quant + signed_step, 0, self.q_ceil - 1);
            bits = self.count_hq_slice(slice_dat, quant);
            if quant_buf[1] == quant {
                quant = quant_buf[0].max(quant);
                bits = if quant == quant_buf[0] { bits_last } else { bits };
                break;
            }
            step = av_clip(step / 2, 1, (self.q_ceil - 1) / 2);
            quant_buf[1] = quant_buf[0];
            quant_buf[0] = quant;
            bits_last = bits;
        }
        slice_dat.quant_idx = av_clip(quant, 0, self.q_ceil - 1);
        slice_dat.bytes = self.ssize_round(bits >> 3);
    }

    /// `calc_slice_sizes()`: returns the total bytes needed for the slices.
    fn calc_slice_sizes(&mut self) -> i64 {
        self.init_quant_matrix();
        let mut enc_args = std::mem::take(&mut self.slice_args);
        let total_slices = (self.num_x * self.num_y).max(0) as usize;
        if enc_args.len() < total_slices {
            enc_args.resize(total_slices, SliceArgs::default());
        }

        for sy in 0..self.num_y {
            for sx in 0..self.num_x {
                let idx = (self.num_x * sy + sx) as usize;
                let args = &mut enc_args[idx];
                args.x = sx;
                args.y = sy;
                args.bits_ceil = self.slice_max_bytes << 3;
                args.bits_floor = self.slice_min_bytes << 3;
                for v in args.cache.iter_mut().take(self.q_ceil as usize) {
                    *v = 0;
                }
            }
        }

        // First pass - determine baseline slice sizes w.r.t. max_slice_size
        for i in 0..total_slices {
            let mut args = std::mem::replace(&mut enc_args[i], SliceArgs::default());
            self.rate_control(&mut args);
            enc_args[i] = args;
        }

        let mut bytes_top = [0i32; SLICE_REDIST_TOTAL];
        let mut top_loc: [Option<usize>; SLICE_REDIST_TOTAL] = [None; SLICE_REDIST_TOTAL];
        let slice_redist_range =
            (SLICE_REDIST_TOTAL.min(total_slices)) as usize;
        let mut bytes_left: i32 = 0;
        for i in 0..total_slices {
            let args = &enc_args[i];
            bytes_left += args.bytes;
            for j in 0..slice_redist_range {
                if args.bytes > bytes_top[j] {
                    bytes_top[j] = args.bytes;
                    top_loc[j] = Some(i);
                    break;
                }
            }
        }
        bytes_left = self.frame_max_bytes - bytes_left;

        // Second pass - distribute leftover bytes
        while bytes_left > 0 {
            let mut distributed = 0;
            for i in 0..slice_redist_range {
                if bytes_left <= 0 {
                    break;
                }
                let Some(slice_pos) = top_loc[i] else {
                    break;
                };
                if enc_args[slice_pos].quant_idx == 0 {
                    break;
                }
                let prev_bytes = enc_args[slice_pos].bytes;
                let new_idx = (enc_args[slice_pos].quant_idx - 1).max(0);
                let mut args = std::mem::replace(&mut enc_args[slice_pos], SliceArgs::default());
                let bits = self.count_hq_slice(&mut args, new_idx);
                let bytes = self.ssize_round(bits >> 3);
                let diff = bytes - prev_bytes;
                if (bytes_left - diff) > 0 {
                    args.quant_idx = new_idx;
                    args.bytes = bytes;
                    bytes_left -= diff;
                    distributed += 1;
                }
                enc_args[slice_pos] = args;
            }
            if distributed == 0 {
                break;
            }
        }

        let mut total_bytes_needed: i64 = 0;
        for i in 0..total_slices {
            let args = &enc_args[i];
            total_bytes_needed += i64::from(args.bytes);
            self.q_avg = (self.q_avg + args.quant_idx) / 2;
        }

        self.slice_args = enc_args;
        total_bytes_needed
    }

    // -----------------------------------------------------------------------
    // Slice encoding
    // -----------------------------------------------------------------------

    /// `encode_subband()`.
    fn encode_subband(
        &self,
        pb: &mut BitWriter,
        plane: &Plane,
        sx: i32,
        sy: i32,
        b: &SubBand,
        quant: i32,
    ) {
        let left = (b.width as i32 * sx) / self.num_x;
        let right = (b.width as i32 * (sx + 1)) / self.num_x;
        let top = (b.height as i32 * sy) / self.num_y;
        let bottom = (b.height as i32 * (sy + 1)) / self.num_y;

        let q_idx = quant as usize;
        let q_m = u64::from(self.qmagic_lut[q_idx][0]) << 2;
        let q_a = u64::from(self.qmagic_lut[q_idx][1]);
        let q_s = u32::from(QSCALE_LEN_TAB[q_idx]);

        for y in top..bottom {
            let row = b.buf_offset + y as usize * b.stride;
            for x in left..right {
                let coeff = plane.coef_buf.get(row + x as usize).copied().unwrap_or(0);
                let c_abs = Self::quant_coeff(coeff, q_m, q_a, q_s);
                Self::put_vc2_ue_uint(pb, c_abs);
                if c_abs != 0 {
                    pb.put_bits(1, u64::from(coeff < 0));
                }
            }
        }
    }

    /// `encode_hq_slice()`: returns the `slice_dat->bytes` slice payload.
    fn encode_hq_slice(&self, slice_dat: &SliceArgs) -> Vec<u8> {
        let slice_x = slice_dat.x;
        let slice_y = slice_dat.y;
        let quant_idx = slice_dat.quant_idx;
        let slice_bytes_max = slice_dat.bytes;

        let mut slice = BitWriter::with_capacity(slice_bytes_max.max(0) as usize);
        // prefix bytes (always 0 in vc2_encode_frame, kept for literalness)
        for _ in 0..self.prefix_bytes.max(0) {
            slice.put_bits(8, 0);
        }

        slice.put_bits(8, quant_idx as u64);

        let mut quants = [[0u8; 4]; MAX_DWT_LEVELS];
        for level in 0..self.wavelet_depth as usize {
            let start = usize::from(level != 0);
            for orientation in start..4 {
                quants[level][orientation] =
                    (quant_idx - i32::from(self.quant[level][orientation])).max(0) as u8;
            }
        }

        // Luma + 2 Chroma planes
        for p in 0..3usize {
            let bytes_start = slice.put_bytes_count(false);
            slice.put_bits(8, 0);
            for level in 0..self.wavelet_depth as usize {
                let start = usize::from(level != 0);
                for orientation in start..4 {
                    self.encode_subband(
                        &mut slice,
                        &self.planes[p],
                        slice_x,
                        slice_y,
                        &self.planes[p].band[level][orientation],
                        i32::from(quants[level][orientation]),
                    );
                }
            }
            slice.flush_put_bits();
            let bytes_len = slice.put_bytes_count(false) - bytes_start - 1;
            let (pad_s, pad_c) = if p == 2 {
                let len_diff = slice_bytes_max - slice.put_bytes_count(false);
                let pad_s = ffalign_i32(bytes_len + len_diff, self.size_scaler) / self.size_scaler;
                let pad_c = pad_s * self.size_scaler - bytes_len;
                (pad_s, pad_c)
            } else {
                let pad_s = ffalign_i32(bytes_len, self.size_scaler) / self.size_scaler;
                let pad_c = pad_s * self.size_scaler - bytes_len;
                (pad_s, pad_c)
            };
            let pad_pos = bytes_start as usize;
            if slice.buf.len() <= pad_pos {
                slice.buf.resize(pad_pos + 1, 0);
            }
            slice.buf[pad_pos] = pad_s as u8;
            // vc2-reference uses that padding that decodes to '0' coeffs
            let ptr = slice.put_bits_ptr();
            slice.fill_at(ptr, 0xFF, pad_c.max(0) as usize);
            slice.skip_put_bytes(pad_c);
        }

        let mut out = vec![0u8; self.prefix_bytes.max(0) as usize];
        out.extend_from_slice(slice.output());
        out
    }

    /// `encode_slices()`.
    fn encode_slices(&mut self, pb: &mut BitWriter) {
        pb.flush_put_bits();
        let base = pb.put_bits_ptr();
        let total_slices = (self.num_x * self.num_y).max(0) as usize;
        let mut enc_args = std::mem::take(&mut self.slice_args);
        if enc_args.len() < total_slices {
            enc_args.resize(total_slices, SliceArgs::default());
        }
        let mut skip: i32 = 0;
        for sy in 0..self.num_y {
            for sx in 0..self.num_x {
                let idx = (self.num_x * sy + sx) as usize;
                enc_args[idx].buf_offset = base + skip as usize;
                skip += enc_args[idx].bytes;
            }
        }
        for i in 0..total_slices {
            let bytes = self.encode_hq_slice(&enc_args[i]);
            let off = enc_args[i].buf_offset;
            pb.write_at(off, &bytes);
        }
        pb.skip_put_bytes(skip);
        self.slice_args = enc_args;
    }

    // -----------------------------------------------------------------------
    // DWT plane driver
    // -----------------------------------------------------------------------

    /// `dwt_plane()`.
    fn dwt_plane(&mut self, plane_idx: usize, frame: &AVFrame, field: i32) -> Result<(), i32> {
        let wavelet_idx = self.wavelet_idx as usize;
        let bpp = self.bpp;
        let diff_offset = self.diff_offset;

        let linesize = frame.linesize[plane_idx] as i64;
        let plane_data = frame.plane(plane_idx);

        let get_byte = |off: i64| -> u8 {
            if off < 0 {
                0
            } else {
                plane_data.get(off as usize).copied().unwrap_or(0)
            }
        };

        let mut pix_stride = linesize >> (bpp - 1);
        let offset = if field == 1 {
            pix_stride <<= 1;
            0
        } else if field == 2 {
            let o = pix_stride;
            pix_stride <<= 1;
            o
        } else {
            0
        };
        // Byte offset / byte row stride equivalent to C's typed pointer math.
        let element_size: i64 = if bpp == 1 { 1 } else { 2 };
        let start_byte = offset * element_size;
        let row_stride_bytes = pix_stride * element_size;

        let plane = &mut self.planes[plane_idx];
        let stride = plane.coef_stride as usize;
        let width = plane.width;
        let height = plane.height;

        for y in 0..height {
            let row_off = start_byte + i64::from(y) * row_stride_bytes;
            let row_base = y as usize * stride;
            if bpp == 1 {
                for x in 0..width {
                    let v = get_byte(row_off + i64::from(x));
                    let idx = row_base + x as usize;
                    if idx < plane.coef_buf.len() {
                        plane.coef_buf[idx] = i32::from(v) - diff_offset;
                    }
                }
            } else {
                for x in 0..width {
                    let o = row_off + i64::from(x) * 2;
                    let lo = get_byte(o);
                    let hi = get_byte(o + 1);
                    let v = u16::from_le_bytes([lo, hi]);
                    let idx = row_base + x as usize;
                    if idx < plane.coef_buf.len() {
                        plane.coef_buf[idx] = i32::from(v) - diff_offset;
                    }
                }
            }
            for x in width as usize..stride {
                let idx = row_base + x;
                if idx < plane.coef_buf.len() {
                    plane.coef_buf[idx] = 0;
                }
            }
        }
        let start_zero = height.max(0) as usize * stride;
        if start_zero < plane.coef_buf.len() {
            plane.coef_buf[start_zero..].fill(0);
        }

        let tctx = &mut self.transforms[plane_idx];
        for level in (0..self.wavelet_depth as usize).rev() {
            let b = plane.band[level][0];
            let _ = tctx.subband_dwt(
                wavelet_idx,
                &mut plane.coef_buf,
                stride,
                b.width,
                b.height,
            );
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Frame encoding
    // -----------------------------------------------------------------------

    /// `encode_frame()`: appends one field/frame into `out`.
    fn encode_frame(
        &mut self,
        out: &mut Option<BitWriter>,
        frame: &AVFrame,
        field: i32,
    ) -> Result<(), i32> {
        for i in 0..3usize {
            self.dwt_plane(i, frame, field)?;
        }

        // Calculate per-slice quantizers and sizes
        let max_frame_bytes = 100i64
            + self.effective_aux_data().len() as i64
            + 1
            + self.calc_slice_sizes();
        if field < 2 {
            let cap = if self.interlaced != 0 {
                max_frame_bytes << 1
            } else {
                max_frame_bytes
            };
            *out = Some(BitWriter::with_capacity(cap.max(0) as usize));
        }
        let pb = out.as_mut().ok_or(AVERROR_INVALIDDATA)?;

        let aux = self.effective_aux_data();

        // Sequence header
        self.encode_parse_info(pb, DIRAC_PCODE_SEQ_HEADER);
        self.encode_seq_header(pb);

        // Encoder version
        self.encode_parse_info(pb, DIRAC_PCODE_AUX);
        ff_put_string(pb, aux.as_bytes(), true);

        // Picture header
        self.encode_parse_info(pb, DIRAC_PCODE_PICTURE_HQ);
        self.encode_picture_start(pb);

        // Encode slices
        self.encode_slices(pb);

        // End sequence
        self.encode_parse_info(pb, DIRAC_PCODE_END_SEQ);

        Ok(())
    }

    fn effective_aux_data(&self) -> String {
        if self.bitexact {
            "Lavc".to_string()
        } else {
            self.opts.libavcodec_ident.clone()
        }
    }

    /// `vc2_encode_frame()`: returns the complete packet payload.
    fn encode_packet(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        self.size_scaler = 2;
        self.prefix_bytes = 0;
        self.last_parse_code = 0;
        self.next_parse_offset = 0;

        let r_bitrate = self.bit_rate >> self.interlaced;
        let aux_len = self.effective_aux_data().len() as i64 + 1;
        let header_size = 100i64 + aux_len;

        self.frame_max_bytes = ((av_rescale(
            r_bitrate,
            i64::from(self.time_base.num),
            i64::from(self.time_base.den),
        ) >> 3)
            - header_size) as i32;
        let slice_ceil = av_rescale(i64::from(self.frame_max_bytes), 1, i64::from(self.num_x * self.num_y)) as i32;
        self.slice_max_bytes = slice_ceil;

        // Find an appropriate size scaler
        let mut sig_size = 256i32;
        while sig_size > 255 {
            let mut r_size = self.ssize_round(self.slice_max_bytes);
            if r_size > slice_ceil {
                self.slice_max_bytes -= r_size - slice_ceil;
                r_size = self.ssize_round(self.slice_max_bytes);
            }
            sig_size = r_size / self.size_scaler;
            self.size_scaler <<= 1;
        }

        self.slice_min_bytes = (f64::from(self.slice_max_bytes)
            - f64::from(self.slice_max_bytes) * (self.opts.tolerance / 100.0))
            as i32;
        if self.slice_min_bytes < 0 || self.slice_max_bytes > (i32::MAX >> 3) {
            return Err(AVERROR_EINVAL);
        }

        let mut out: Option<BitWriter> = None;
        self.encode_frame(&mut out, frame, self.interlaced)?;
        if self.interlaced != 0 {
            self.encode_frame(&mut out, frame, 2)?;
        }
        Ok(out.unwrap().finish())
    }

    // -----------------------------------------------------------------------
    // Init
    // -----------------------------------------------------------------------

    /// `vc2_encode_init()`.
    fn vc2_encode_init(&mut self) -> Result<(), i32> {
        self.picture_number = 0;
        self.q_ceil = DIRAC_MAX_QUANT_INDEX;
        self.ver_major = 2;
        self.ver_minor = 0;
        self.profile = 3;
        self.level = 3;
        self.base_vf = -1;
        self.strict_compliance = 1;
        self.q_avg = 0;
        self.slice_max_bytes = 0;
        self.slice_min_bytes = 0;

        self.interlaced = i32::from(
            self.field_order != AV_FIELD_UNKNOWN && self.field_order != AV_FIELD_PROGRESSIVE,
        );

        for (i, fmt) in BASE_VIDEO_FMTS.iter().enumerate() {
            if self.pix_fmt != fmt.pix_fmt {
                continue;
            }
            if self.time_base.num != fmt.time_base.num {
                continue;
            }
            if self.time_base.den != fmt.time_base.den {
                continue;
            }
            if self.width != fmt.width {
                continue;
            }
            if self.height != fmt.height {
                continue;
            }
            if (self.interlaced != 0) != fmt.interlaced {
                continue;
            }
            self.base_vf = i as i32;
            self.level = fmt.level;
            break;
        }

        let sw = self.opts.slice_width;
        let sh = self.opts.slice_height;
        self.wavelet_depth = self.opts.wavelet_depth;
        self.wavelet_idx = self.opts.wavelet_type;
        self.quant_matrix = self.opts.qm;

        if sw <= 0 || sh <= 0 || (sw & (sw - 1)) != 0 || (sh & (sh - 1)) != 0 {
            return Err(AVERROR_EINVAL);
        }
        if sw > self.width || sh > self.height {
            return Err(AVERROR_EINVAL);
        }
        if !matches!(
            self.wavelet_idx,
            x if x == VC2_TRANSFORM_9_7 as i32
                || x == VC2_TRANSFORM_5_3 as i32
                || x == VC2_TRANSFORM_HAAR as i32
                || x == VC2_TRANSFORM_HAAR_S as i32
        ) {
            return Err(AVERROR_EINVAL);
        }
        if !(1..=5).contains(&self.wavelet_depth) {
            return Err(AVERROR_EINVAL);
        }

        if self.base_vf <= 0 {
            if self.strict_std_compliance < FF_COMPLIANCE_STRICT {
                self.strict_compliance = 0;
                self.base_vf = 0;
            } else {
                return Err(AVERROR_EINVAL);
            }
        }

        let desc = av_pix_fmt_desc_get(self.pix_fmt).ok_or(AVERROR_EINVAL)?;
        self.chroma_x_shift = i32::from(desc.log2_chroma_w);
        self.chroma_y_shift = i32::from(desc.log2_chroma_h);

        let depth = i32::from(desc.comp[0].depth);
        if depth == 8 && self.color_range == AVCOL_RANGE_JPEG {
            self.bpp = 1;
            self.bpp_idx = 1;
            self.diff_offset = 128;
        } else if depth == 8
            && (self.color_range == AVCOL_RANGE_MPEG
                || self.color_range == AVCOL_RANGE_UNSPECIFIED)
        {
            self.bpp = 1;
            self.bpp_idx = 2;
            self.diff_offset = 128;
        } else if depth == 10 {
            self.bpp = 2;
            self.bpp_idx = 3;
            self.diff_offset = 512;
        } else {
            self.bpp = 2;
            self.bpp_idx = 4;
            self.diff_offset = 2048;
        }

        // Planes initialization
        let mut transforms = Vec::new();
        for i in 0..3usize {
            let mut p = Plane::default();
            p.width = self.width >> if i != 0 { self.chroma_x_shift } else { 0 };
            p.height = self.height >> if i != 0 { self.chroma_y_shift } else { 0 };
            if self.interlaced != 0 {
                p.height >>= 1;
            }
            let mut w = ffalign_i32(p.width, 1 << self.wavelet_depth);
            let mut h = ffalign_i32(p.height, 1 << self.wavelet_depth);
            p.dwt_width = w;
            p.dwt_height = h;
            p.coef_stride = ffalign_i32(p.dwt_width, 32);
            let size = (p.coef_stride.max(0) as usize) * (p.dwt_height.max(0) as usize);
            p.coef_buf = vec![0i32; size];
            for level in (0..self.wavelet_depth as usize).rev() {
                w >>= 1;
                h >>= 1;
                for o in 0..4usize {
                    let b = &mut p.band[level][o];
                    b.width = w.max(0) as usize;
                    b.height = h.max(0) as usize;
                    b.stride = p.coef_stride.max(0) as usize;
                    let shift = (usize::from(o > 1)) * b.height * b.stride
                        + (o & 1) * b.width;
                    b.buf_offset = shift;
                }
            }
            transforms.push(Vc2TransformContext::init(
                p.coef_stride.max(0) as usize,
                p.dwt_height.max(0) as usize,
                sw as usize,
                sh as usize,
            ));
            self.planes[i] = p;
        }
        self.transforms = transforms;

        // Slices
        self.num_x = self.planes[0].dwt_width / sw;
        self.num_y = self.planes[0].dwt_height / sh;
        let total_slices = (self.num_x * self.num_y).max(0) as usize;
        self.slice_args = vec![SliceArgs::default(); total_slices];

        for i in 0..116usize {
            let qf = DIRAC_QSCALE_TAB[i] as u64;
            let m = av_log2(qf as u32) as u32;
            let t = ((1u64 << (m + 32)) / qf) as u32;
            let r = ((u64::from(t) * qf + qf) & u64::from(u32::MAX)) as u32;
            if (qf & (qf - 1)) == 0 {
                self.qmagic_lut[i][0] = 0xFFFF_FFFF;
                self.qmagic_lut[i][1] = 0xFFFF_FFFF;
            } else if u64::from(r) <= (1u64 << m) {
                self.qmagic_lut[i][0] = t + 1;
                self.qmagic_lut[i][1] = 0;
            } else {
                self.qmagic_lut[i][0] = t;
                self.qmagic_lut[i][1] = t;
            }
        }
        Ok(())
    }
}

#[inline]
const fn ffalign_i32(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

impl Encoder for Vc2Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_type != AVMEDIA_TYPE_VIDEO {
            return Err(AVERROR_EINVAL);
        }
        if !Self::allowed_pix_fmt(par.format) {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        self.time_base = self.opts.time_base;
        self.sample_aspect_ratio = par.sample_aspect_ratio;
        self.field_order = par.field_order;
        self.color_range = par.color_range;
        self.color_primaries = par.color_primaries;
        self.color_trc = par.color_trc;
        self.colorspace = par.color_space;
        self.bit_rate = if par.bit_rate != 0 {
            par.bit_rate
        } else {
            self.opts.bit_rate
        };
        self.strict_std_compliance = self.opts.strict_std_compliance;
        self.bitexact = self.opts.bitexact;
        self.queue.clear();
        self.flushed = false;
        self.vc2_encode_init()?;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                let data = self.encode_packet(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(p);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DIRAC
    }

    fn name(&self) -> &'static str {
        "vc2"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golomb_tables_match_upstream_init() {
        let (inter, top, glen) = &GOLOMB_TABLES;
        assert_eq!(glen[1], 0);
        assert_eq!(inter[1], 1);
        assert_eq!(top[1], 0);
        assert_eq!(glen[2], 2);
        assert_eq!(inter[2], 4);
        assert_eq!(top[2], 0);
        assert_eq!(glen[255], 14);
    }

    #[test]
    fn qscale_len_tab_values() {
        assert_eq!(QSCALE_LEN_TAB[0], 32 + 2);
        assert_eq!(QSCALE_LEN_TAB[115], 32 + 30);
    }

    #[test]
    fn bit_writer_matches_put_bits_golden() {
        let mut pb = BitWriter::with_capacity(16);
        pb.put_bits(3, 0b101);
        pb.put_bits(8, 0xAB);
        pb.put_bits63(11, 0x5A5);
        let out = pb.finish();
        assert_eq!(out.len(), 3);
        // 101 10101011 10110100101 -> 10110101 01110110 10010100 = B5 76 94
        assert_eq!(out, vec![0xB5, 0x76, 0x94]);
    }
}
