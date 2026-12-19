//! `libavcodec/jpegxl_parser.c` - JPEG XL codestream parser.
//!
//! Splits a JPEG XL stream (bare codestream or ISOBMFF container) into
//! complete image packets. To find the frame boundaries it parses the
//! codestream header (shared with the decoder through [`crate::jpegxl_parse`]),
//! skips the ICC profile and the frame headers, and decodes the modular
//! entropy-coded TOC permutation with the JPEG XL ANS/prefix-code entropy
//! decoder. All of that machinery is ported here.
//!
//! Fidelity notes:
//! * `GetBitContext` is the checked little-endian reader from
//!   `rustmpeg-bitstream`; past-the-end reads zero-fill and clamp exactly
//!   like the C checked reader.
//! * `VLC` tables are `Option<VlcTable>`: `None` is the C `vlc.bits == 0`
//!   (single-symbol) state.
//! * `AVCodecParserContext`/`AVCodecContext` fields written by the parser
//!   (`width`, `height`, `format`, `colorspace`, `color_primaries`,
//!   `color_trc`, `alpha_mode`) live directly on [`JXLParseContext`].

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{VLC_INIT_LE, VlcData, VlcTable, ff_vlc_init_from_lengths_flags};
use rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL;
use rustmpeg_util::{AVERROR_BUG, AVERROR_INVALIDDATA};

use crate::jpegxl_parse::{
    JxlMetadata, ff_jpegxl_collect_codestream_header, ff_jpegxl_parse_codestream_header,
};
use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;

const FF_JPEGXL_CODESTREAM_SIGNATURE_LE: u16 = 0x0aff;
const FF_JPEGXL_CONTAINER_SIGNATURE_LE: u64 = 0x204c_584a_0c00_0000;

// FFJXLFrameType (libavcodec/jpegxl.h).
const JPEGXL_FRAME_REGULAR: i32 = 0;
const JPEGXL_FRAME_LF: i32 = 1;
const JPEGXL_FRAME_REFERENCE_ONLY: i32 = 2;
const JPEGXL_FRAME_SKIP_PROGRESSIVE: i32 = 3;
// FFJXLFrameEncoding.
const JPEGXL_ENC_VARDCT: i32 = 0;
const JPEGXL_ENC_MODULAR: i32 = 1;
// FFJXLBlendMode.
const JPEGXL_BM_REPLACE: i32 = 0;
const JPEGXL_BM_BLEND: i32 = 2;
const JPEGXL_BM_MULADD: i32 = 3;
const JPEGXL_BM_MUL: i32 = 4;
// FFJXLColorSpace / WhitePoint / Primaries / TransferCharacteristic.
const JPEGXL_CS_GRAY: i32 = 1;
const JPEGXL_CS_RGB: i32 = 0;
const JPEGXL_CS_XYB: i32 = 2;
const JPEGXL_WP_D65: i32 = 1;
const JPEGXL_WP_DCI: i32 = 11;
const JPEGXL_PR_SRGB: i32 = 1;
const JPEGXL_PR_2100: i32 = 9;
const JPEGXL_PR_P3: i32 = 11;
const JPEGXL_TR_BT709: i32 = 1;
const JPEGXL_TR_LINEAR: i32 = 8;
const JPEGXL_TR_SRGB: i32 = 13;
const JPEGXL_TR_PQ: i32 = 16;
const JPEGXL_TR_DCI: i32 = 17;
const JPEGXL_TR_HLG: i32 = 18;
const JPEGXL_TR_GAMMA: i32 = 1 << 24;

// AVColorSpace / AVColorPrimaries / AVColorTransferCharacteristic.
const AVCOL_SPC_RGB: i32 = 0;
const AVCOL_SPC_UNSPECIFIED: i32 = 2;
const AVCOL_PRI_BT709: i32 = 1;
const AVCOL_PRI_UNSPECIFIED: i32 = 2;
const AVCOL_PRI_BT2020: i32 = 9;
const AVCOL_PRI_SMPTE431: i32 = 11;
const AVCOL_PRI_SMPTE432: i32 = 12;
const AVCOL_TRC_BT709: i32 = 1;
const AVCOL_TRC_UNSPECIFIED: i32 = 2;
const AVCOL_TRC_GAMMA22: i32 = 4;
const AVCOL_TRC_GAMMA28: i32 = 5;
const AVCOL_TRC_LINEAR: i32 = 8;
const AVCOL_TRC_IEC61966_2_1: i32 = 13;
const AVCOL_TRC_SMPTE2084: i32 = 16;
const AVCOL_TRC_SMPTE428: i32 = 17;
const AVCOL_TRC_ARIB_STD_B67: i32 = 18;

// AVPixelFormat (little-endian host values used by the C oracle).
const AV_PIX_FMT_NONE: i32 = -1;
const AV_PIX_FMT_GRAY8: i32 = 8;
const AV_PIX_FMT_YA8: i32 = 56;
const AV_PIX_FMT_GRAY16: i32 = 30; // GRAY16LE
const AV_PIX_FMT_RGB24: i32 = 2;
const AV_PIX_FMT_RGBA: i32 = 26;
const AV_PIX_FMT_YA16: i32 = 110; // YA16LE
const AV_PIX_FMT_RGB48: i32 = 35; // RGB48LE
const AV_PIX_FMT_RGBA64: i32 = 105; // RGBA64LE
const AV_PIX_FMT_GRAYF32: i32 = 183; // GRAYF32LE
const AV_PIX_FMT_RGBF32: i32 = 218; // RGBF32LE
const AV_PIX_FMT_RGBAF32: i32 = 220; // RGBAF32LE

const AVALPHA_MODE_PREMULTIPLIED: i32 = 1;
const AVALPHA_MODE_STRAIGHT: i32 = 2;

const JXL_FLAG_USE_LF_FRAME: u64 = 32;

const MAX_PREFIX_ALPHABET_SIZE: usize = 1 << 15;

/// `ff_log2()` (`av_log2`).
fn ff_log2(x: u32) -> i32 {
    if x == 0 {
        0
    } else {
        31 - x.leading_zeros() as i32
    }
}

/// `clog1p(x)`.
fn clog1p(x: i32) -> i32 {
    ff_log2(x as u32) + i32::from(x != 0)
}

/// LE `get_bitsz()`: `n ? get_bits(n) : 0` with the little-endian reader.
fn get_bitsz_le(gb: &mut GetBitContext, n: i32) -> u32 {
    if n == 0 { 0 } else { gb.get_bits_le(n) }
}

/// `unpack_signed(x)`: the C macro does the negation in `uint32_t`
/// arithmetic, so odd values go through the unsigned wrap before the
/// division (e.g. `x == 1` gives `0x7fffffff`, not `-1`).
fn unpack_signed(x: u32) -> i32 {
    let v = if x & 1 != 0 {
        x.wrapping_neg().wrapping_sub(1)
    } else {
        x
    };
    (v / 2) as i32
}

/// `div_ceil(x, y)`.
fn div_ceil(x: u32, y: u32) -> u32 {
    x.wrapping_sub(1) / y + 1
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct JXLHybridUintConf {
    split_exponent: i32,
    msb_in_token: u32,
    lsb_in_token: u32,
}

struct JXLSymbolDistribution {
    config: JXLHybridUintConf,
    log_bucket_size: i32,
    alphabet_size: i32,
    log_alphabet_size: i32,
    vlc: Option<VlcTable>,
    default_symbol: u32,
    freq: [u32; 258],
    cutoffs: [u16; 258],
    symbols: [u16; 258],
    offsets: [u16; 258],
    uniq_pos: i32,
}

impl Default for JXLSymbolDistribution {
    fn default() -> Self {
        Self {
            config: JXLHybridUintConf::default(),
            log_bucket_size: 0,
            alphabet_size: 0,
            log_alphabet_size: 0,
            vlc: None,
            default_symbol: 0,
            freq: [0; 258],
            cutoffs: [0; 258],
            symbols: [0; 258],
            offsets: [0; 258],
            uniq_pos: 0,
        }
    }
}

#[derive(Default)]
struct JXLDistributionBundle {
    lz77_enabled: i32,
    lz77_min_symbol: u32,
    lz77_min_length: u32,
    lz_len_conf: JXLHybridUintConf,
    cluster_map: Vec<u8>,
    num_dist: i32,
    dists: Vec<JXLSymbolDistribution>,
    num_clusters: i32,
    use_prefix_code: i32,
    log_alphabet_size: i32,
}

#[derive(Default)]
struct JXLEntropyDecoder {
    state: i64,
    num_to_copy: u32,
    copy_pos: u32,
    num_decoded: u32,
    window: Option<Vec<u32>>,
    bundle: JXLDistributionBundle,
}

#[derive(Default)]
struct JXLFrame {
    type_: i32,
    encoding: i32,
    is_last: i32,
    #[allow(dead_code)] // part of the C struct, never touched there either
    full_frame: i32,
    total_length: u32,
    body_length: u32,
}

#[derive(Default)]
struct JXLCodestream {
    meta: JxlMetadata,
    frame: JXLFrame,
}

/// `JXLParseContext`: the parser private context, plus the
/// `AVCodecParserContext`/`AVCodecContext` fields the C parser writes.
pub struct JXLParseContext {
    pub pc: ParseContext,
    codestream: JXLCodestream,
    pub container: i32,
    pub skip: i64,
    pub copied: i32,
    pub collected_size: i64,
    pub codestream_length: i64,
    pub skipped_icc: i32,
    pub next: i64,
    cs_buffer: [u8; 4096 + 64],
    // AVCodecParserContext
    pub width: i32,
    pub height: i32,
    pub format: i32,
    // AVCodecContext
    pub colorspace: i32,
    pub color_primaries: i32,
    pub color_trc: i32,
    pub alpha_mode: i32,
}

impl Default for JXLParseContext {
    fn default() -> Self {
        Self::new()
    }
}

impl JXLParseContext {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            codestream: JXLCodestream::default(),
            container: 0,
            skip: 0,
            copied: 0,
            collected_size: 0,
            codestream_length: 0,
            skipped_icc: 0,
            next: 0,
            cs_buffer: [0; 4096 + 64],
            width: 0,
            height: 0,
            format: 0,
            colorspace: 0,
            color_primaries: 0,
            color_trc: 0,
            alpha_mode: 0,
        }
    }
}

/// A static `VLCElem` table entry.
#[derive(Clone, Copy)]
struct VlcElem {
    sym: i16,
    len: i8,
}

const fn vlm(sym: i16, len: i8) -> VlcElem {
    VlcElem { sym, len }
}

/// `level0_table`.
const LEVEL0_TABLE: [VlcElem; 16] = [
    vlm(0, 2),
    vlm(4, 2),
    vlm(3, 2),
    vlm(2, 3),
    vlm(0, 2),
    vlm(4, 2),
    vlm(3, 2),
    vlm(1, 4),
    vlm(0, 2),
    vlm(4, 2),
    vlm(3, 2),
    vlm(2, 3),
    vlm(0, 2),
    vlm(4, 2),
    vlm(3, 2),
    vlm(5, 4),
];

/// `dist_prefix_table`.
const DIST_PREFIX_TABLE: [VlcElem; 128] = [
    vlm(10, 3),
    vlm(12, 7),
    vlm(7, 3),
    vlm(3, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(5, 4),
    vlm(10, 3),
    vlm(4, 4),
    vlm(7, 3),
    vlm(1, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(2, 4),
    vlm(10, 3),
    vlm(0, 5),
    vlm(7, 3),
    vlm(3, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(5, 4),
    vlm(10, 3),
    vlm(4, 4),
    vlm(7, 3),
    vlm(1, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(2, 4),
    vlm(10, 3),
    vlm(11, 6),
    vlm(7, 3),
    vlm(3, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(5, 4),
    vlm(10, 3),
    vlm(4, 4),
    vlm(7, 3),
    vlm(1, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(2, 4),
    vlm(10, 3),
    vlm(0, 5),
    vlm(7, 3),
    vlm(3, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(5, 4),
    vlm(10, 3),
    vlm(4, 4),
    vlm(7, 3),
    vlm(1, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(2, 4),
    vlm(10, 3),
    vlm(13, 7),
    vlm(7, 3),
    vlm(3, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(5, 4),
    vlm(10, 3),
    vlm(4, 4),
    vlm(7, 3),
    vlm(1, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(2, 4),
    vlm(10, 3),
    vlm(0, 5),
    vlm(7, 3),
    vlm(3, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(5, 4),
    vlm(10, 3),
    vlm(4, 4),
    vlm(7, 3),
    vlm(1, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(2, 4),
    vlm(10, 3),
    vlm(11, 6),
    vlm(7, 3),
    vlm(3, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(5, 4),
    vlm(10, 3),
    vlm(4, 4),
    vlm(7, 3),
    vlm(1, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(2, 4),
    vlm(10, 3),
    vlm(0, 5),
    vlm(7, 3),
    vlm(3, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(5, 4),
    vlm(10, 3),
    vlm(4, 4),
    vlm(7, 3),
    vlm(1, 4),
    vlm(6, 3),
    vlm(8, 3),
    vlm(9, 3),
    vlm(2, 4),
];

const PREFIX_CODELEN_MAP: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// `get_vlc2()` for the static single-level tables above (all code lengths
/// are <= the table's root bits, so no subtable is needed).
fn get_vlc2_static(gb: &mut GetBitContext, table: &[VlcElem], bits: i32) -> i32 {
    let index = (gb.show_bits_le(bits) as usize) & ((1usize << bits) - 1);
    let e = table[index];
    gb.skip_bits(i32::from(e.len));
    i32::from(e.sym)
}

/// `jxl_u8()`.
fn jxl_u8(gb: &mut GetBitContext) -> u8 {
    if gb.get_bits_le(1) == 0 {
        return 0;
    }
    let n = gb.get_bits_le(3) as i32;
    (get_bitsz_le(gb, n) | (1 << n)) as u8
}

/// `jxl_u32()`.
#[allow(clippy::too_many_arguments)]
fn jxl_u32(
    gb: &mut GetBitContext,
    c0: u32,
    c1: u32,
    c2: u32,
    c3: u32,
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
) -> u32 {
    let constants = [c0, c1, c2, c3];
    let ubits = [u0, u1, u2, u3];
    let choice = gb.get_bits_le(2) as usize;
    let mut ret = constants[choice];
    if ubits[choice] != 0 {
        ret = ret.wrapping_add(gb.get_bits_le(ubits[choice] as i32));
    }
    ret
}

/// `jxl_u64()`.
fn jxl_u64(gb: &mut GetBitContext) -> u64 {
    let mut shift: u32 = 12;
    let mut ret: u64;
    match gb.get_bits_le(2) {
        1 => ret = 1 + u64::from(gb.get_bits_le(4)),
        2 => ret = 17 + u64::from(gb.get_bits_le(8)),
        3 => {
            ret = u64::from(gb.get_bits_le(12));
            while gb.get_bits_le(1) != 0 {
                if shift < 60 {
                    ret |= u64::from(gb.get_bits_le(8)) << shift;
                    shift += 8;
                } else {
                    ret |= u64::from(gb.get_bits_le(4)) << shift;
                    break;
                }
            }
        }
        _ => ret = 0,
    }
    ret
}

/// `read_hybrid_uint_conf()`.
fn read_hybrid_uint_conf(
    gb: &mut GetBitContext,
    conf: &mut JXLHybridUintConf,
    log_alphabet_size: i32,
) -> i32 {
    conf.split_exponent = get_bitsz_le(gb, clog1p(log_alphabet_size)) as i32;
    if conf.split_exponent == log_alphabet_size {
        conf.msb_in_token = 0;
        conf.lsb_in_token = 0;
        return 0;
    }
    conf.msb_in_token = get_bitsz_le(gb, clog1p(conf.split_exponent));
    if conf.msb_in_token > conf.split_exponent as u32 {
        return AVERROR_INVALIDDATA;
    }
    conf.lsb_in_token = get_bitsz_le(gb, clog1p(conf.split_exponent - conf.msb_in_token as i32));
    if conf.msb_in_token + conf.lsb_in_token > conf.split_exponent as u32 {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `read_hybrid_uint()`.
fn read_hybrid_uint(
    gb: &mut GetBitContext,
    conf: &JXLHybridUintConf,
    token_in: u32,
    hybrid_uint: &mut u32,
) -> i32 {
    let mut token = token_in;
    let split = 1u32 << conf.split_exponent;
    if token < split {
        *hybrid_uint = token;
        return 0;
    }
    let n = (conf.split_exponent as u32)
        .wrapping_sub(conf.lsb_in_token)
        .wrapping_sub(conf.msb_in_token)
        .wrapping_add((token - split) >> (conf.msb_in_token + conf.lsb_in_token));
    if n >= 32 {
        return AVERROR_INVALIDDATA;
    }
    let low = token & ((1u32 << conf.lsb_in_token) - 1);
    token >>= conf.lsb_in_token;
    token &= (1u32 << conf.msb_in_token) - 1;
    token |= 1u32 << conf.msb_in_token;
    *hybrid_uint = (((token << n) | gb.get_bits_le(n as i32)) << conf.lsb_in_token) | low;
    0
}

/// `read_prefix_symbol()`.
fn read_prefix_symbol(gb: &mut GetBitContext, dist: &JXLSymbolDistribution) -> u32 {
    match &dist.vlc {
        None => dist.default_symbol,
        Some(vlc) => vlc.get_vlc2_le_depth(gb, 1) as u32,
    }
}

/// `read_ans_symbol()`.
fn read_ans_symbol(
    gb: &mut GetBitContext,
    dec: &mut JXLEntropyDecoder,
    dist: &JXLSymbolDistribution,
) -> u32 {
    if dec.state < 0 {
        dec.state = i64::from(gb.get_bits_le(32));
    }
    let index = (dec.state as u32) & 0xFFF;
    let i = (index >> dist.log_bucket_size) as usize;
    let pos = index & ((1u32 << dist.log_bucket_size) - 1);
    let symbol = if pos >= u32::from(dist.cutoffs[i]) {
        u32::from(dist.symbols[i])
    } else {
        i as u32
    };
    let offset = if pos >= u32::from(dist.cutoffs[i]) {
        u32::from(dist.offsets[i]) + pos
    } else {
        pos
    };
    dec.state = i64::from(dist.freq[symbol as usize]) * (dec.state >> 12) + i64::from(offset);
    if dec.state < (1 << 16) {
        dec.state = (dec.state << 16) | i64::from(gb.get_bits_le(16));
    }
    dec.state &= 0xFFFF_FFFF;
    symbol
}

/// `decode_hybrid_varlen_uint()`.
fn decode_hybrid_varlen_uint(
    gb: &mut GetBitContext,
    dec: &mut JXLEntropyDecoder,
    bundle: &JXLDistributionBundle,
    context: u32,
    hybrid_uint: &mut u32,
) -> i32 {
    if dec.num_to_copy > 0 {
        let Some(window) = dec.window.as_mut() else {
            return AVERROR_INVALIDDATA;
        };
        *hybrid_uint = window[dec.copy_pos as usize & 0xFFFFF];
        dec.copy_pos += 1;
        dec.num_to_copy -= 1;
        window[dec.num_decoded as usize & 0xFFFFF] = *hybrid_uint;
        dec.num_decoded += 1;
        return 0;
    }

    if context >= bundle.num_dist as u32 {
        return AVERROR_EINVAL;
    }
    if u32::from(bundle.cluster_map[context as usize]) >= bundle.num_clusters as u32 {
        return AVERROR_INVALIDDATA;
    }

    let dist = &bundle.dists[bundle.cluster_map[context as usize] as usize];
    let mut token = if bundle.use_prefix_code != 0 {
        read_prefix_symbol(gb, dist)
    } else {
        read_ans_symbol(gb, dec, dist)
    };

    if bundle.lz77_enabled != 0 && token >= bundle.lz77_min_symbol {
        let lz77dist = &bundle.dists[bundle.cluster_map[(bundle.num_dist - 1) as usize] as usize];
        if dec.num_decoded == 0 {
            return AVERROR_INVALIDDATA;
        }
        let mut ret = read_hybrid_uint(
            gb,
            &bundle.lz_len_conf,
            token - bundle.lz77_min_symbol,
            &mut dec.num_to_copy,
        );
        if ret < 0 {
            return ret;
        }
        dec.num_to_copy = dec.num_to_copy.wrapping_add(bundle.lz77_min_length);
        token = if bundle.use_prefix_code != 0 {
            read_prefix_symbol(gb, lz77dist)
        } else {
            read_ans_symbol(gb, dec, lz77dist)
        };
        let mut distance = 0u32;
        ret = read_hybrid_uint(gb, &lz77dist.config, token, &mut distance);
        if ret < 0 {
            return ret;
        }
        distance += 1;
        distance = distance.min(dec.num_decoded).min(1 << 20);
        dec.copy_pos = dec.num_decoded - distance;
        return decode_hybrid_varlen_uint(gb, dec, bundle, context, hybrid_uint);
    }
    let ret = read_hybrid_uint(gb, &dist.config, token, hybrid_uint);
    if ret < 0 {
        return ret;
    }
    if bundle.lz77_enabled != 0 {
        let Some(window) = dec.window.as_mut() else {
            return AVERROR_INVALIDDATA;
        };
        window[dec.num_decoded as usize & 0xFFFFF] = *hybrid_uint;
        dec.num_decoded += 1;
    }
    0
}

/// `populate_distribution()`.
fn populate_distribution(
    gb: &mut GetBitContext,
    dist: &mut JXLSymbolDistribution,
    log_alphabet_size: i32,
) -> i32 {
    let mut len = 0i32;
    let mut omit_log: i32 = -1;
    let mut omit_pos: i32 = -1;
    let mut prev: u32 = 0;
    let mut num_same: u8 = 0;
    let mut total_count: u32 = 0;
    let mut logcounts = [0u8; 258];
    let mut same = [0u8; 258];
    let table_size = 1i32 << log_alphabet_size;
    dist.uniq_pos = -1;

    if gb.get_bits_le(1) != 0 {
        // Simple code.
        if gb.get_bits_le(1) != 0 {
            let v1 = jxl_u8(gb);
            let v2 = jxl_u8(gb);
            if v1 == v2 {
                return AVERROR_INVALIDDATA;
            }
            dist.freq[v1 as usize] = gb.get_bits_le(12);
            dist.freq[v2 as usize] = (1 << 12) - dist.freq[v1 as usize];
            if dist.freq[v1 as usize] == 0 {
                dist.uniq_pos = i32::from(v2);
            }
            dist.alphabet_size = 1 + i32::from(v1.max(v2));
        } else {
            let x = jxl_u8(gb);
            dist.freq[x as usize] = 1 << 12;
            dist.uniq_pos = i32::from(x);
            dist.alphabet_size = 1 + i32::from(x);
        }
        if dist.alphabet_size > table_size {
            return AVERROR_INVALIDDATA;
        }
        return 0;
    }

    if gb.get_bits_le(1) != 0 {
        // Flat code.
        dist.alphabet_size = i32::from(jxl_u8(gb)) + 1;
        if dist.alphabet_size > table_size {
            return AVERROR_INVALIDDATA;
        }
        for i in 0..dist.alphabet_size as usize {
            dist.freq[i] = (1 << 12) / dist.alphabet_size as u32;
        }
        for i in 0..(1 << 12) % dist.alphabet_size as u32 {
            dist.freq[i as usize] += 1;
        }
        return 0;
    }

    loop {
        if gb.get_bits_le(1) == 0 {
            break;
        }
        len += 1;
        if len >= 3 {
            break;
        }
    }

    let shift = (get_bitsz_le(gb, len) | (1 << len)) as i32 - 1;
    if shift > 13 {
        return AVERROR_INVALIDDATA;
    }

    dist.alphabet_size = i32::from(jxl_u8(gb)) + 3;
    if dist.alphabet_size > table_size {
        return AVERROR_INVALIDDATA;
    }

    let mut i = 0usize;
    while i < dist.alphabet_size as usize {
        logcounts[i] = get_vlc2_static(gb, &DIST_PREFIX_TABLE, 7) as u8;
        if logcounts[i] == 13 {
            let rle = i32::from(jxl_u8(gb));
            same[i] = (rle + 5) as u8;
            i = (i as i32 + rle + 3) as usize;
            continue;
        }
        if i32::from(logcounts[i]) > omit_log {
            omit_log = i32::from(logcounts[i]);
            omit_pos = i as i32;
        }
        i += 1;
    }
    if omit_pos < 0 || (omit_pos + 1 < dist.alphabet_size && logcounts[omit_pos as usize + 1] == 13)
    {
        return AVERROR_INVALIDDATA;
    }

    for i in 0..dist.alphabet_size as usize {
        if same[i] != 0 {
            num_same = same[i] - 1;
            prev = if i > 0 { dist.freq[i - 1] } else { 0 };
        }
        if num_same != 0 {
            dist.freq[i] = prev;
            num_same -= 1;
        } else {
            if i == omit_pos as usize || logcounts[i] == 0 {
                continue;
            }
            if logcounts[i] == 1 {
                dist.freq[i] = 1;
            } else {
                let lc = i32::from(logcounts[i]);
                let bitcount = (shift - ((12 - lc + 1) >> 1)).clamp(0, lc - 1);
                dist.freq[i] =
                    (1u32 << (lc - 1)) + (get_bitsz_le(gb, bitcount) << (lc - 1 - bitcount));
            }
        }
        total_count = total_count.wrapping_add(dist.freq[i]);
    }
    dist.freq[omit_pos as usize] = 4096u32.wrapping_sub(total_count);
    0
}

/// `read_dist_clustering()`.
fn read_dist_clustering(
    gb: &mut GetBitContext,
    dec: &mut JXLEntropyDecoder,
    bundle: &mut JXLDistributionBundle,
) -> i32 {
    let mut cluster_map = Vec::new();
    if cluster_map
        .try_reserve_exact(bundle.num_dist.max(0) as usize)
        .is_err()
    {
        return AVERROR_ENOMEM;
    }
    cluster_map.resize(bundle.num_dist.max(0) as usize, 0);
    bundle.cluster_map = cluster_map;

    if bundle.num_dist == 1 {
        bundle.cluster_map[0] = 0;
        bundle.num_clusters = 1;
        return 0;
    }

    if gb.get_bits_le(1) != 0 {
        // Simple clustering.
        let nbits = gb.get_bits_le(2) as i32;
        for i in 0..bundle.num_dist as usize {
            bundle.cluster_map[i] = get_bitsz_le(gb, nbits) as u8;
        }
    } else {
        // Complex clustering.
        let use_mtf = gb.get_bits_le(1) != 0;
        let mut nested = JXLDistributionBundle::default();
        // num_dist == 1 prevents this from recursing again.
        let ret =
            read_distribution_bundle(gb, dec, &mut nested, 1, i32::from(bundle.num_dist <= 2));
        if ret < 0 {
            return ret;
        }
        for i in 0..bundle.num_dist as usize {
            let mut clust = 0u32;
            let ret = decode_hybrid_varlen_uint(gb, dec, &nested, 0, &mut clust);
            if ret < 0 {
                return ret;
            }
            bundle.cluster_map[i] = clust as u8;
        }
        dec.state = -1;
        // It's not going to necessarily be zero after reading.
        dec.num_to_copy = 0;
        dec.num_decoded = 0;
        drop(nested);
        if use_mtf {
            let mut mtf = [0u8; 256];
            for (i, v) in mtf.iter_mut().enumerate() {
                *v = i as u8;
            }
            for i in 0..bundle.num_dist as usize {
                let index = bundle.cluster_map[i] as usize;
                bundle.cluster_map[i] = mtf[index];
                if index != 0 {
                    let value = mtf[index];
                    for j in (1..=index).rev() {
                        mtf[j] = mtf[j - 1];
                    }
                    mtf[0] = value;
                }
            }
        }
    }
    for i in 0..bundle.num_dist as usize {
        if i32::from(bundle.cluster_map[i]) >= bundle.num_clusters {
            bundle.num_clusters = i32::from(bundle.cluster_map[i]) + 1;
        }
    }

    if bundle.num_clusters > bundle.num_dist {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `gen_alias_map()`.
fn gen_alias_map(
    dec: &mut JXLEntropyDecoder,
    dist: &mut JXLSymbolDistribution,
    log_alphabet_size: i32,
) -> i32 {
    let _ = &dec;
    let mut overfull = [0u8; 256];
    let mut underfull = [0u8; 256];
    let mut overfull_pos = 0usize;
    let mut underfull_pos = 0usize;
    dist.log_bucket_size = 12 - log_alphabet_size;
    let bucket_size = 1u32 << dist.log_bucket_size;
    let table_size = 1usize << log_alphabet_size;

    if dist.uniq_pos >= 0 {
        for i in 0..table_size {
            dist.symbols[i] = dist.uniq_pos as u16;
            dist.offsets[i] = (bucket_size * i as u32) as u16;
            dist.cutoffs[i] = 0;
        }
        return 0;
    }

    for i in 0..dist.alphabet_size as usize {
        dist.cutoffs[i] = dist.freq[i] as u16;
        dist.symbols[i] = i as u16;
        if u32::from(dist.cutoffs[i]) > bucket_size {
            overfull[overfull_pos] = i as u8;
            overfull_pos += 1;
        } else if u32::from(dist.cutoffs[i]) < bucket_size {
            underfull[underfull_pos] = i as u8;
            underfull_pos += 1;
        }
    }

    for i in dist.alphabet_size as usize..table_size {
        dist.cutoffs[i] = 0;
        underfull[underfull_pos] = i as u8;
        underfull_pos += 1;
    }

    while overfull_pos != 0 {
        if underfull_pos == 0 {
            return AVERROR_INVALIDDATA;
        }
        underfull_pos -= 1;
        let u = underfull[underfull_pos] as usize;
        overfull_pos -= 1;
        let o = overfull[overfull_pos] as usize;
        let by = bucket_size.wrapping_sub(u32::from(dist.cutoffs[u]));
        dist.cutoffs[o] = dist.cutoffs[o].wrapping_sub(by as u16);
        dist.symbols[u] = o as u16;
        dist.offsets[u] = dist.cutoffs[o];
        if u32::from(dist.cutoffs[o]) < bucket_size {
            underfull[underfull_pos] = o as u8;
            underfull_pos += 1;
        } else if u32::from(dist.cutoffs[o]) > bucket_size {
            overfull[overfull_pos] = o as u8;
            overfull_pos += 1;
        }
    }

    for i in 0..table_size {
        if u32::from(dist.cutoffs[i]) == bucket_size {
            dist.symbols[i] = i as u16;
            dist.offsets[i] = 0;
            dist.cutoffs[i] = 0;
        } else {
            dist.offsets[i] = dist.offsets[i].wrapping_sub(dist.cutoffs[i]);
        }
    }
    0
}

/// `read_simple_vlc_prefix()`.
fn read_simple_vlc_prefix(gb: &mut GetBitContext, dist: &mut JXLSymbolDistribution) -> i32 {
    let mut lens = [0i8; 4];
    let mut symbols = [0i16; 4];

    let nsym = 1 + gb.get_bits_le(2) as usize;
    for s in symbols.iter_mut().take(nsym) {
        *s = get_bitsz_le(gb, dist.log_alphabet_size) as i16;
    }
    let tree_select = if nsym == 4 { gb.get_bits_le(1) } else { 0 };
    let bits;
    match nsym {
        1 => {
            dist.vlc = None;
            dist.default_symbol = symbols[0] as i32 as u32;
            return 0;
        }
        2 => {
            bits = 1;
            lens[0] = 1;
            lens[1] = 1;
            if symbols[1] < symbols[0] {
                symbols.swap(0, 1);
            }
        }
        3 => {
            bits = 2;
            lens[0] = 1;
            lens[1] = 2;
            lens[2] = 2;
            if symbols[2] < symbols[1] {
                symbols.swap(1, 2);
            }
        }
        4 => {
            if tree_select != 0 {
                bits = 3;
                lens[0] = 1;
                lens[1] = 2;
                lens[2] = 3;
                lens[3] = 3;
                if symbols[3] < symbols[2] {
                    symbols.swap(2, 3);
                }
            } else {
                bits = 2;
                lens = [2, 2, 2, 2];
                loop {
                    if symbols[1] < symbols[0] {
                        symbols.swap(0, 1);
                    }
                    if symbols[3] < symbols[2] {
                        symbols.swap(2, 3);
                    }
                    if symbols[1] <= symbols[2] {
                        break;
                    }
                    symbols.swap(1, 2);
                }
            }
        }
        _ => return AVERROR_BUG,
    }

    match ff_vlc_init_from_lengths_flags(
        bits,
        nsym,
        &lens,
        1,
        Some(VlcData::I16(&symbols)),
        2,
        0,
        VLC_INIT_LE,
    ) {
        Ok(vlc) => {
            dist.vlc = Some(vlc);
            0
        }
        Err(e) => e,
    }
}

/// `read_vlc_prefix()`.
fn read_vlc_prefix(gb: &mut GetBitContext, dist: &mut JXLSymbolDistribution) -> i32 {
    let mut level1_lens = [0i8; 18];
    let mut level1_lens_s = [0i8; 18];
    let mut level1_syms = [0i16; 18];
    let mut level1_codecounts = [0u32; 19];

    let mut repeat_count_prev = 0i32;
    let mut repeat_count_zero = 0i32;
    let mut prev = 8i32;
    let mut total_code = 0i32;
    let mut num_codes = 0i32;

    if dist.alphabet_size == 1 {
        dist.vlc = None;
        dist.default_symbol = 0;
        return 0;
    }

    let hskip = gb.get_bits_le(2) as i32;
    if hskip == 1 {
        return read_simple_vlc_prefix(gb, dist);
    }

    level1_codecounts[0] = hskip as u32;
    let mut i = hskip as usize;
    while i < 18 {
        let len = get_vlc2_static(gb, &LEVEL0_TABLE, 4);
        level1_lens[PREFIX_CODELEN_MAP[i]] = len as i8;
        if len < 0 {
            return AVERROR_INVALIDDATA;
        }
        level1_codecounts[len as usize] = level1_codecounts[len as usize].wrapping_add(1);
        if len != 0 {
            total_code = total_code.wrapping_add(32 >> len);
            num_codes += 1;
        }
        if total_code >= 32 {
            level1_codecounts[0] = level1_codecounts[0].wrapping_add((18 - i - 1) as u32);
            break;
        }
        i += 1;
    }

    if (total_code != 32 && num_codes >= 2) || num_codes < 1 {
        return AVERROR_INVALIDDATA;
    }

    for i in 1..19 {
        level1_codecounts[i] = level1_codecounts[i].wrapping_add(level1_codecounts[i - 1]);
    }

    for i in (0..18).rev() {
        let c = level1_codecounts[level1_lens[i] as usize].wrapping_sub(1);
        level1_codecounts[level1_lens[i] as usize] = c;
        let idx = c as usize;
        if idx >= 18 {
            return AVERROR_INVALIDDATA;
        }
        level1_lens_s[idx] = level1_lens[i];
        level1_syms[idx] = i as i16;
    }

    let level1_vlc = match ff_vlc_init_from_lengths_flags(
        5,
        18,
        &level1_lens_s,
        1,
        Some(VlcData::I16(&level1_syms)),
        2,
        0,
        VLC_INIT_LE,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };

    let mut level2_lens = vec![0i8; MAX_PREFIX_ALPHABET_SIZE];
    let mut level2_lens_s = vec![0i8; MAX_PREFIX_ALPHABET_SIZE];
    let mut level2_syms = vec![0i16; MAX_PREFIX_ALPHABET_SIZE];
    let mut level2_codecounts = vec![0u32; MAX_PREFIX_ALPHABET_SIZE + 1];

    total_code = 0;
    let mut i = 0usize;
    while i < dist.alphabet_size as usize {
        let len = level1_vlc.get_vlc2_le_depth(gb, 1);
        if len < 0 {
            return AVERROR_INVALIDDATA;
        }
        if gb.bits_left() < 0 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        if len == 16 {
            let mut extra = 3 + gb.get_bits_le(2) as i32;
            if repeat_count_prev != 0 {
                extra = extra.wrapping_add(
                    4i32.wrapping_mul(repeat_count_prev.wrapping_sub(2))
                        .wrapping_sub(repeat_count_prev),
                );
            }
            extra = extra.min(dist.alphabet_size - i as i32);
            for j in 0..extra.max(0) as usize {
                level2_lens[i + j] = prev as i8;
            }
            total_code = total_code.wrapping_add(((32768u32 >> prev) as i32).wrapping_mul(extra));
            i = i.wrapping_add(extra as usize).wrapping_sub(1);
            repeat_count_prev = repeat_count_prev.wrapping_add(extra);
            repeat_count_zero = 0;
            level2_codecounts[prev as usize] =
                level2_codecounts[prev as usize].wrapping_add(extra as u32);
        } else if len == 17 {
            let mut extra = 3 + gb.get_bits_le(3) as i32;
            if repeat_count_zero > 0 {
                extra = extra.wrapping_add(
                    8i32.wrapping_mul(repeat_count_zero.wrapping_sub(2))
                        .wrapping_sub(repeat_count_zero),
                );
            }
            extra = extra.min(dist.alphabet_size - i as i32);
            i = i.wrapping_add(extra as usize).wrapping_sub(1);
            repeat_count_prev = 0;
            repeat_count_zero = repeat_count_zero.wrapping_add(extra);
            level2_codecounts[0] = level2_codecounts[0].wrapping_add(extra as u32);
        } else {
            level2_lens[i] = len as i8;
            repeat_count_prev = 0;
            repeat_count_zero = 0;
            if len != 0 {
                total_code = total_code.wrapping_add(32768 >> len);
                prev = len;
            }
            level2_codecounts[len as usize] = level2_codecounts[len as usize].wrapping_add(1);
        }
        if total_code >= 32768 {
            level2_codecounts[0] = level2_codecounts[0].wrapping_add(
                (dist.alphabet_size as u32)
                    .wrapping_sub(i as u32)
                    .wrapping_sub(1),
            );
            break;
        }
        i += 1;
    }

    if total_code != 32768 && level2_codecounts[0] < (dist.alphabet_size as u32).wrapping_sub(1) {
        return AVERROR_INVALIDDATA;
    }

    for i in 1..dist.alphabet_size as usize + 1 {
        level2_codecounts[i] = level2_codecounts[i].wrapping_add(level2_codecounts[i - 1]);
    }

    for i in (0..dist.alphabet_size as usize).rev() {
        let c = level2_codecounts[level2_lens[i] as usize].wrapping_sub(1);
        level2_codecounts[level2_lens[i] as usize] = c;
        let idx = c as usize;
        if idx >= MAX_PREFIX_ALPHABET_SIZE {
            return AVERROR_INVALIDDATA;
        }
        level2_lens_s[idx] = level2_lens[i];
        level2_syms[idx] = i as i16;
    }

    match ff_vlc_init_from_lengths_flags(
        15,
        dist.alphabet_size as usize,
        &level2_lens_s,
        1,
        Some(VlcData::I16(&level2_syms)),
        2,
        0,
        VLC_INIT_LE,
    ) {
        Ok(vlc) => {
            dist.vlc = Some(vlc);
            0
        }
        Err(e) => e,
    }
}

/// `read_distribution_bundle()`.
fn read_distribution_bundle(
    gb: &mut GetBitContext,
    dec: &mut JXLEntropyDecoder,
    bundle: &mut JXLDistributionBundle,
    num_dist: i32,
    disallow_lz77: i32,
) -> i32 {
    if num_dist <= 0 {
        return AVERROR_EINVAL;
    }

    bundle.num_dist = num_dist;
    bundle.lz77_enabled = i32::from(gb.get_bits_le(1) != 0);
    if bundle.lz77_enabled != 0 {
        if disallow_lz77 != 0 {
            return AVERROR_INVALIDDATA;
        }
        bundle.lz77_min_symbol = jxl_u32(gb, 224, 512, 4096, 8, 0, 0, 0, 15);
        bundle.lz77_min_length = jxl_u32(gb, 3, 4, 5, 9, 0, 0, 2, 8);
        bundle.num_dist += 1;
        let ret = read_hybrid_uint_conf(gb, &mut bundle.lz_len_conf, 8);
        if ret < 0 {
            return ret;
        }
    }

    if bundle.lz77_enabled != 0 && dec.window.is_none() {
        let mut window = Vec::new();
        if window.try_reserve_exact(1 << 20).is_err() {
            return AVERROR_ENOMEM;
        }
        window.resize(1 << 20, 0u32);
        dec.window = Some(window);
    }

    let mut ret = read_dist_clustering(gb, dec, bundle);
    if ret < 0 {
        return ret;
    }
    if gb.bits_left() < 0 {
        return AVERROR_BUFFER_TOO_SMALL;
    }

    let mut dists = Vec::new();
    if dists
        .try_reserve_exact(bundle.num_clusters.max(0) as usize)
        .is_err()
    {
        return AVERROR_ENOMEM;
    }
    dists.resize_with(
        bundle.num_clusters.max(0) as usize,
        JXLSymbolDistribution::default,
    );
    bundle.dists = dists;
    bundle.use_prefix_code = i32::from(gb.get_bits_le(1) != 0);
    bundle.log_alphabet_size = if bundle.use_prefix_code != 0 {
        15
    } else {
        5 + gb.get_bits_le(2) as i32
    };

    for i in 0..bundle.num_clusters as usize {
        ret = read_hybrid_uint_conf(gb, &mut bundle.dists[i].config, bundle.log_alphabet_size);
        if ret < 0 {
            return ret;
        }
        if gb.bits_left() < 0 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
    }

    if bundle.use_prefix_code != 0 {
        for i in 0..bundle.num_clusters as usize {
            let dist = &mut bundle.dists[i];
            if gb.get_bits_le(1) != 0 {
                let n = gb.get_bits_le(4) as i32;
                dist.alphabet_size = 1 + (1 << n) + get_bitsz_le(gb, n) as i32;
                if dist.alphabet_size as usize > MAX_PREFIX_ALPHABET_SIZE {
                    return AVERROR_INVALIDDATA;
                }
            } else {
                dist.alphabet_size = 1;
            }
            dist.log_alphabet_size = clog1p(dist.alphabet_size - 1);
        }
        for i in 0..bundle.num_clusters as usize {
            ret = read_vlc_prefix(gb, &mut bundle.dists[i]);
            if ret < 0 {
                return ret;
            }
            if gb.bits_left() < 0 {
                return AVERROR_BUFFER_TOO_SMALL;
            }
        }
    } else {
        for i in 0..bundle.num_clusters as usize {
            ret = populate_distribution(gb, &mut bundle.dists[i], bundle.log_alphabet_size);
            if ret < 0 {
                return ret;
            }
            if gb.bits_left() < 0 {
                return AVERROR_BUFFER_TOO_SMALL;
            }
        }
        for i in 0..bundle.num_clusters as usize {
            ret = gen_alias_map(dec, &mut bundle.dists[i], bundle.log_alphabet_size);
            if ret < 0 {
                return ret;
            }
        }
    }
    0
}

/// `entropy_decoder_init()`.
fn entropy_decoder_init(gb: &mut GetBitContext, dec: &mut JXLEntropyDecoder, num_dist: i32) -> i32 {
    *dec = JXLEntropyDecoder::default();
    dec.state = -1;
    // Split the borrow: the bundle is moved out while `dec` stays usable.
    let mut bundle = std::mem::take(&mut dec.bundle);
    let ret = read_distribution_bundle(gb, dec, &mut bundle, num_dist, 0);
    dec.bundle = bundle;
    if ret < 0 {
        return ret;
    }
    0
}

/// `entropy_decoder_read_symbol()`.
fn entropy_decoder_read_symbol(
    gb: &mut GetBitContext,
    dec: &mut JXLEntropyDecoder,
    context: u32,
) -> i64 {
    let mut hybrid_uint = 0u32;
    let bundle = std::mem::take(&mut dec.bundle);
    let ret = decode_hybrid_varlen_uint(gb, dec, &bundle, context, &mut hybrid_uint);
    dec.bundle = bundle;
    if ret < 0 {
        return i64::from(ret);
    }
    i64::from(hybrid_uint)
}

/// `icc_context()`.
fn icc_context(i: u64, b1: u32, b2: u32) -> u32 {
    let p1;
    let p2;
    if i <= 128 {
        return 0;
    }
    if (b'a' as u32..=b'z' as u32).contains(&b1) || (b'A' as u32..=b'Z' as u32).contains(&b1) {
        p1 = 0;
    } else if (b'0' as u32..=b'9' as u32).contains(&b1) || b1 == b'.' as u32 || b1 == b',' as u32 {
        p1 = 1;
    } else if b1 <= 1 {
        p1 = b1 + 2;
    } else if b1 > 1 && b1 < 16 {
        p1 = 4;
    } else if b1 > 240 && b1 < 255 {
        p1 = 5;
    } else if b1 == 255 {
        p1 = 6;
    } else {
        p1 = 7;
    }

    if (b'a' as u32..=b'z' as u32).contains(&b2) || (b'A' as u32..=b'Z' as u32).contains(&b2) {
        p2 = 0;
    } else if (b'0' as u32..=b'9' as u32).contains(&b2) || b2 == b'.' as u32 || b2 == b',' as u32 {
        p2 = 1;
    } else if b2 < 16 {
        p2 = 2;
    } else if b2 > 240 {
        p2 = 3;
    } else {
        p2 = 4;
    }

    1 + p1 + p2 * 8
}

/// `toc_context()`.
fn toc_context(x: u32) -> u32 {
    (clog1p(x as i32) as u32).min(7)
}

/// `populate_fields()`.
fn populate_fields(ctx: &mut JXLParseContext, meta: &JxlMetadata) {
    ctx.width = meta.width as i32;
    ctx.height = meta.height as i32;

    match meta.csp {
        JPEGXL_CS_RGB | JPEGXL_CS_XYB => ctx.colorspace = AVCOL_SPC_RGB,
        _ => ctx.colorspace = AVCOL_SPC_UNSPECIFIED,
    }

    if meta.wp == JPEGXL_WP_D65 {
        ctx.color_primaries = match meta.primaries {
            JPEGXL_PR_SRGB => AVCOL_PRI_BT709,
            JPEGXL_PR_P3 => AVCOL_PRI_SMPTE432,
            JPEGXL_PR_2100 => AVCOL_PRI_BT2020,
            _ => AVCOL_PRI_UNSPECIFIED,
        };
    } else if meta.wp == JPEGXL_WP_DCI && meta.primaries == JPEGXL_PR_P3 {
        ctx.color_primaries = AVCOL_PRI_SMPTE431;
    } else {
        ctx.color_primaries = AVCOL_PRI_UNSPECIFIED;
    }

    if meta.trc > JPEGXL_TR_GAMMA {
        match meta.trc - JPEGXL_TR_GAMMA {
            JPEGXL_TR_BT709 => ctx.color_trc = AVCOL_TRC_BT709,
            JPEGXL_TR_LINEAR => ctx.color_trc = AVCOL_TRC_LINEAR,
            JPEGXL_TR_SRGB => ctx.color_trc = AVCOL_TRC_IEC61966_2_1,
            JPEGXL_TR_PQ => ctx.color_trc = AVCOL_TRC_SMPTE2084,
            JPEGXL_TR_DCI => ctx.color_trc = AVCOL_TRC_SMPTE428,
            JPEGXL_TR_HLG => ctx.color_trc = AVCOL_TRC_ARIB_STD_B67,
            _ => ctx.color_trc = AVCOL_TRC_UNSPECIFIED,
        }
    } else if meta.trc > 0 {
        if meta.trc > 45355 && meta.trc < 45555 {
            ctx.color_trc = AVCOL_TRC_GAMMA22;
        } else if meta.trc > 35614 && meta.trc < 35814 {
            ctx.color_trc = AVCOL_TRC_GAMMA28;
        } else {
            ctx.color_trc = AVCOL_TRC_UNSPECIFIED;
        }
    } else {
        ctx.color_trc = AVCOL_TRC_UNSPECIFIED;
    }

    if meta.csp == JPEGXL_CS_GRAY {
        ctx.format = if meta.bit_depth <= 8 {
            if meta.have_alpha != 0 {
                AV_PIX_FMT_YA8
            } else {
                AV_PIX_FMT_GRAY8
            }
        } else if meta.bit_depth <= 16 {
            if meta.have_alpha != 0 {
                AV_PIX_FMT_YA16
            } else {
                AV_PIX_FMT_GRAY16
            }
        } else if meta.have_alpha != 0 {
            AV_PIX_FMT_NONE
        } else {
            AV_PIX_FMT_GRAYF32
        };
    } else {
        ctx.format = if meta.bit_depth <= 8 {
            if meta.have_alpha != 0 {
                AV_PIX_FMT_RGBA
            } else {
                AV_PIX_FMT_RGB24
            }
        } else if meta.bit_depth <= 16 {
            if meta.have_alpha != 0 {
                AV_PIX_FMT_RGBA64
            } else {
                AV_PIX_FMT_RGB48
            }
        } else if meta.have_alpha != 0 {
            AV_PIX_FMT_RGBAF32
        } else {
            AV_PIX_FMT_RGBF32
        };
    }

    if meta.have_alpha != 0 {
        ctx.alpha_mode = if meta.alpha_associated != 0 {
            AVALPHA_MODE_PREMULTIPLIED
        } else {
            AVALPHA_MODE_STRAIGHT
        };
    }
}

/// `skip_icc_profile()`.
fn skip_icc_profile(gb: &mut GetBitContext) -> i32 {
    let mut last = 0u32;
    let mut last2 = 0u32;
    let mut dec = JXLEntropyDecoder::default();
    let enc_size = jxl_u64(gb);
    let mut output_size = 0u64;
    let mut out_size_shift = 0i32;

    if enc_size == 0 || enc_size > (1 << 22) {
        return AVERROR_INVALIDDATA;
    }

    let mut ret = entropy_decoder_init(gb, &mut dec, 41);
    if ret < 0 {
        return ret;
    }

    if gb.bits_left() < 0 {
        return AVERROR_BUFFER_TOO_SMALL;
    }

    let mut read = 0u64;
    while read < enc_size {
        ret = entropy_decoder_read_symbol(gb, &mut dec, icc_context(read, last, last2)) as i32;
        if ret < 0 {
            return ret;
        }
        if ret > 255 {
            return AVERROR_INVALIDDATA;
        }
        if gb.bits_left() < 0 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        last2 = last;
        last = ret as u32;
        if out_size_shift < 63 {
            output_size += u64::from((ret as u32) & 0x7F) << out_size_shift;
            if (ret & 0x80) == 0 {
                out_size_shift = 63;
            } else {
                out_size_shift += 7;
                if out_size_shift > 56 {
                    return AVERROR_INVALIDDATA;
                }
            }
        } else if output_size < 132 {
            return AVERROR_INVALIDDATA;
        }
        read += 1;
    }
    0
}

/// `skip_extensions()`.
fn skip_extensions(gb: &mut GetBitContext) -> i32 {
    let extensions = jxl_u64(gb);
    let mut extensions_len = 0u64;

    if gb.bits_left() < 0 {
        return AVERROR_BUFFER_TOO_SMALL;
    }

    if extensions == 0 {
        return 0;
    }

    for i in 0..64 {
        if extensions & (1u64 << i) != 0 {
            extensions_len = extensions_len.wrapping_add(jxl_u64(gb));
        }
        if gb.bits_left() < 0 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
    }

    if extensions_len > i32::MAX as u64 || (gb.bits_left() as i64) < extensions_len as i64 {
        return AVERROR_BUFFER_TOO_SMALL;
    }

    gb.skip_bits_long(extensions_len as i32);
    0
}

/// `parse_frame_header()`.
fn parse_frame_header(ctx: &mut JXLParseContext, gb: &mut GetBitContext) -> i32 {
    let mut do_ycbcr = 0i32;
    let mut num_passes = 1i32;
    let mut group_size_shift = 1i32;
    let mut lf_level = 0i32;
    let mut save_as_ref = 0i32;
    let mut have_crop = 0i32;
    let mut full_frame = 1i32;
    let mut resets_canvas = 1i32;
    let mut upsampling = 1u32;
    let mut x0 = 0i32;
    let mut y0 = 0i32;
    let mut duration = 0u32;
    let meta = ctx.codestream.meta.clone();
    let mut width = meta.coded_width;
    let mut height = meta.coded_height;
    let start_len = gb.get_bits_count();

    ctx.codestream.frame = JXLFrame::default();
    ctx.codestream.frame.is_last = 1;

    let all_default = gb.get_bits_le(1) != 0;
    if !all_default {
        ctx.codestream.frame.type_ = gb.get_bits_le(2) as i32;
        ctx.codestream.frame.encoding = gb.get_bits_le(1) as i32;
        let flags = jxl_u64(gb);
        if meta.xyb_encoded == 0 {
            do_ycbcr = gb.get_bits_le(1) as i32;
        }
        if flags & JXL_FLAG_USE_LF_FRAME == 0 {
            if do_ycbcr != 0 {
                gb.skip_bits(6); // jpeg upsampling
            }
            upsampling = jxl_u32(gb, 1, 2, 4, 8, 0, 0, 0, 0);
            gb.skip_bits_long(2u32.wrapping_mul(meta.num_extra_channels) as i32);
            if gb.bits_left() < 0 {
                return AVERROR_BUFFER_TOO_SMALL;
            }
        }
        if ctx.codestream.frame.encoding == JPEGXL_ENC_MODULAR {
            group_size_shift = gb.get_bits_le(2) as i32;
        } else if meta.xyb_encoded != 0 {
            gb.skip_bits(6); // xqm and bqm scales
        }
        if ctx.codestream.frame.type_ != JPEGXL_FRAME_REFERENCE_ONLY {
            num_passes = jxl_u32(gb, 1, 2, 3, 4, 0, 0, 0, 3) as i32;
            if num_passes != 1 {
                let num_ds = jxl_u32(gb, 0, 1, 2, 3, 0, 0, 0, 1) as i32;
                gb.skip_bits(2 * (num_passes - 1)); // shift
                gb.skip_bits(2 * num_ds); // downsample
                for _ in 0..num_ds {
                    jxl_u32(gb, 0, 1, 2, 0, 0, 0, 0, 3);
                }
            }
        }
        if ctx.codestream.frame.type_ == JPEGXL_FRAME_LF {
            lf_level = 1 + gb.get_bits_le(2) as i32;
        } else {
            have_crop = i32::from(gb.get_bits_le(1) != 0);
        }
        if have_crop != 0 {
            if ctx.codestream.frame.type_ != JPEGXL_FRAME_REFERENCE_ONLY {
                let ux0 = jxl_u32(gb, 0, 256, 2304, 18688, 8, 11, 14, 30);
                let uy0 = jxl_u32(gb, 0, 256, 2304, 18688, 8, 11, 14, 30);
                x0 = unpack_signed(ux0);
                y0 = unpack_signed(uy0);
            }
            width = jxl_u32(gb, 0, 256, 2304, 18688, 8, 11, 14, 30);
            height = jxl_u32(gb, 0, 256, 2304, 18688, 8, 11, 14, 30);
            full_frame = i32::from(
                x0 <= 0
                    && y0 <= 0
                    && width.wrapping_add(x0 as u32) >= meta.coded_width
                    && height.wrapping_add(y0 as u32) >= meta.coded_height,
            );
        }
        if gb.bits_left() < 0 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        if ctx.codestream.frame.type_ == JPEGXL_FRAME_REGULAR
            || ctx.codestream.frame.type_ == JPEGXL_FRAME_SKIP_PROGRESSIVE
        {
            for i in 0..=meta.num_extra_channels {
                let mode = jxl_u32(gb, 0, 1, 2, 3, 0, 0, 0, 2) as i32;
                if meta.num_extra_channels != 0
                    && (mode == JPEGXL_BM_BLEND || mode == JPEGXL_BM_MULADD)
                {
                    jxl_u32(gb, 0, 1, 2, 3, 0, 0, 0, 2);
                }
                if meta.num_extra_channels != 0
                    && (mode == JPEGXL_BM_BLEND
                        || mode == JPEGXL_BM_MULADD
                        || mode == JPEGXL_BM_MUL)
                {
                    gb.skip_bits1();
                }
                if i == 0 {
                    resets_canvas = i32::from(mode == JPEGXL_BM_REPLACE && full_frame != 0);
                }
                if resets_canvas == 0 {
                    gb.skip_bits(2);
                }
                if gb.bits_left() < 0 {
                    return AVERROR_BUFFER_TOO_SMALL;
                }
            }
            if meta.animation_offset != 0 {
                duration = jxl_u32(gb, 0, 1, 0, 0, 0, 0, 8, 32);
            }
            if meta.have_timecodes != 0 {
                gb.skip_bits_long(32);
            }
            ctx.codestream.frame.is_last = i32::from(gb.get_bits_le(1) != 0);
        } else {
            ctx.codestream.frame.is_last = 0;
        }
        if ctx.codestream.frame.type_ != JPEGXL_FRAME_LF && ctx.codestream.frame.is_last == 0 {
            save_as_ref = gb.get_bits_le(2) as i32;
        }
        if ctx.codestream.frame.type_ == JPEGXL_FRAME_REFERENCE_ONLY
            || (resets_canvas != 0
                && ctx.codestream.frame.is_last == 0
                && (duration == 0 || save_as_ref != 0)
                && ctx.codestream.frame.type_ != JPEGXL_FRAME_LF)
        {
            gb.skip_bits1(); // save before color transform
        }
        let name_len = 8u32.wrapping_mul(jxl_u32(gb, 0, 0, 16, 48, 0, 4, 5, 10));
        if (gb.bits_left() as u32) < name_len {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        gb.skip_bits_long(name_len as i32);
    }

    if !all_default {
        let restd = gb.get_bits_le(1);
        let mut gab = 1;
        if restd == 0 {
            gab = gb.get_bits_le(1);
        }
        if gab != 0 && restd == 0 && gb.get_bits_le(1) != 0 {
            // gab custom
            gb.skip_bits_long(16 * 6);
        }
        if gb.bits_left() < 0 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        if restd == 0 {
            let epf = gb.get_bits_le(2);
            if epf != 0 {
                if ctx.codestream.frame.encoding == JPEGXL_ENC_VARDCT && gb.get_bits_le(1) != 0 {
                    gb.skip_bits_long(16 * 8); // custom epf sharpness
                    if gb.bits_left() < 0 {
                        return AVERROR_BUFFER_TOO_SMALL;
                    }
                }
                if gb.get_bits_le(1) != 0 {
                    gb.skip_bits_long(3 * 16 + 32); // custom epf weight
                    if gb.bits_left() < 0 {
                        return AVERROR_BUFFER_TOO_SMALL;
                    }
                }
                if gb.get_bits_le(1) != 0 {
                    // custom epf sigma
                    if ctx.codestream.frame.encoding == JPEGXL_ENC_VARDCT {
                        gb.skip_bits(16);
                    }
                    gb.skip_bits_long(16 * 3);
                    if gb.bits_left() < 0 {
                        return AVERROR_BUFFER_TOO_SMALL;
                    }
                }
                if ctx.codestream.frame.encoding == JPEGXL_ENC_MODULAR {
                    gb.skip_bits(16);
                }
            }
            let ret = skip_extensions(gb);
            if ret < 0 {
                return ret;
            }
        }
        let ret = skip_extensions(gb);
        if ret < 0 {
            return ret;
        }
    }

    width = div_ceil(div_ceil(width, upsampling), 1 << (3 * lf_level));
    height = div_ceil(div_ceil(height, upsampling), 1 << (3 * lf_level));
    let group_dim = 128u32 << group_size_shift;
    let lf_group_dim = group_dim << 3;
    let num_groups = div_ceil(width, group_dim).wrapping_mul(div_ceil(height, group_dim));
    let num_lf_groups = div_ceil(width, lf_group_dim).wrapping_mul(div_ceil(height, lf_group_dim));
    let toc_count = if num_groups == 1 && num_passes == 1 {
        1
    } else {
        2u32.wrapping_add(num_lf_groups)
            .wrapping_add(num_groups.wrapping_mul(num_passes as u32))
    };

    // Each TOC entry takes at least 12 bits.
    if i64::from(toc_count) * 12 > i64::from(gb.bits_left()) {
        return AVERROR_BUFFER_TOO_SMALL;
    }

    // Permuted TOC.
    if gb.get_bits_le(1) != 0 {
        let mut dec = JXLEntropyDecoder::default();
        // Parser sanity check to prevent TOC perm from spinning cpu.
        if width > meta.coded_width.wrapping_mul(8) || height > meta.coded_height.wrapping_mul(8) {
            return AVERROR_INVALIDDATA;
        }
        let ret = entropy_decoder_init(gb, &mut dec, 8);
        if ret < 0 {
            return ret;
        }
        if gb.bits_left() < 0 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        let end = entropy_decoder_read_symbol(gb, &mut dec, toc_context(toc_count));
        if end < 0 || end > i64::from(toc_count) {
            return AVERROR_INVALIDDATA;
        }
        let mut lehmer = 0u32;
        for _ in 0..end {
            let v = entropy_decoder_read_symbol(gb, &mut dec, toc_context(lehmer));
            if v < 0 || gb.bits_left() < 0 {
                return if v < 0 {
                    v as i32
                } else {
                    AVERROR_BUFFER_TOO_SMALL
                };
            }
            lehmer = v as u32;
        }
    }
    gb.align_get_bits();

    for _ in 0..toc_count {
        ctx.codestream.frame.body_length =
            ctx.codestream.frame.body_length.wrapping_add(
                8u32.wrapping_mul(jxl_u32(gb, 0, 1024, 17408, 4211712, 10, 14, 22, 30)),
            );
        if gb.bits_left() < 0 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
    }
    gb.align_get_bits();

    ctx.codestream.frame.total_length = ctx
        .codestream
        .frame
        .body_length
        .wrapping_add((gb.get_bits_count() - start_len) as u32);

    0
}

/// `skip_boxes()`.
fn skip_boxes(ctx: &mut JXLParseContext, buf: &[u8]) -> i32 {
    if ctx.skip > buf.len() as i64 {
        return AVERROR_BUFFER_TOO_SMALL;
    }
    let buf = &buf[ctx.skip as usize..];
    let mut pos = 0usize;

    let peek_le = |pos: usize, n: usize| -> u64 {
        let mut v = 0u64;
        for k in 0..n {
            v |= u64::from(buf.get(pos + k).copied().unwrap_or(0)) << (8 * k);
        }
        v
    };

    loop {
        let mut size: u64;
        let mut head_size: i64 = 8;

        if peek_le(pos, 2) as u16 == FF_JPEGXL_CODESTREAM_SIGNATURE_LE {
            break;
        }
        if peek_le(pos, 8) == FF_JPEGXL_CONTAINER_SIGNATURE_LE {
            break;
        }

        if buf.len() - pos < 8 {
            return AVERROR_BUFFER_TOO_SMALL;
        }

        size = u64::from(u32::from_be_bytes([
            buf[pos],
            buf[pos + 1],
            buf[pos + 2],
            buf[pos + 3],
        ]));
        pos += 4;
        pos += 4; // tag
        if size == 1 {
            if buf.len() - pos < 8 {
                return AVERROR_BUFFER_TOO_SMALL;
            }
            size = u64::from_be_bytes([
                buf[pos],
                buf[pos + 1],
                buf[pos + 2],
                buf[pos + 3],
                buf[pos + 4],
                buf[pos + 5],
                buf[pos + 6],
                buf[pos + 7],
            ]);
            pos += 8;
            head_size = 16;
        } else if size == 0 {
            // The box extends to the end of the file.
            return END_NOT_FOUND;
        }
        // Invalid ISOBMFF size.
        if size < head_size as u64 {
            return AVERROR_INVALIDDATA;
        }
        // C compares a uint64_t with the int64_t `INT_MAX - ctx->skip`, which
        // converts a negative value to a huge unsigned one.
        if size > (i64::from(i32::MAX) - ctx.skip) as u64 {
            return END_NOT_FOUND;
        }

        let new_skip = (ctx.skip as u64).wrapping_add(size) as i64;
        ctx.skip = new_skip;
        // bytestream2_skip() takes an unsigned int: truncate like C.
        let skip_n = (size - head_size as u64) as u32;
        pos += (skip_n as usize).min(buf.len() - pos);
        if buf.len() <= pos {
            return AVERROR_BUFFER_TOO_SMALL;
        }
    }
    0
}

/// `try_parse()`.
fn try_parse(ctx: &mut JXLParseContext, buf_in: &[u8]) -> i64 {
    if ctx.skip > buf_in.len() as i64 {
        return i64::from(AVERROR_BUFFER_TOO_SMALL);
    }
    let buf = &buf_in[ctx.skip as usize..];
    let buf_size = buf.len() as i32;

    let rl64 = {
        let mut v = 0u64;
        for k in 0..8 {
            v |= u64::from(buf.get(k).copied().unwrap_or(0)) << (8 * k);
        }
        v
    };
    let (cs_buffer, cs_buflen): (&[u8], i32);
    let mut cs_buf_copy: Vec<u8> = Vec::new();
    if ctx.container != 0 || rl64 == FF_JPEGXL_CONTAINER_SIGNATURE_LE {
        ctx.container = 1;
        let mut cs = ctx.cs_buffer;
        let ret = ff_jpegxl_collect_codestream_header(buf, &mut cs[..4096], &mut ctx.copied);
        ctx.cs_buffer = cs;
        let ret = match ret {
            Ok(v) => v,
            Err(e) => return i64::from(e),
        };
        ctx.collected_size = i64::from(ret);
        if ctx.copied == 0 {
            ctx.skip += i64::from(ret);
            return i64::from(AVERROR_BUFFER_TOO_SMALL);
        }
        cs_buflen = (4096).min(ctx.copied);
        // The C points straight into ctx->cs_buffer; a short copy keeps the
        // borrow checker happy without changing any value.
        cs_buf_copy.extend_from_slice(&ctx.cs_buffer[..cs_buflen as usize]);
        cs_buffer = &cs_buf_copy;
    } else {
        cs_buffer = buf;
        cs_buflen = buf_size;
    }

    if ctx.codestream_length == 0 {
        let mut meta = std::mem::take(&mut ctx.codestream.meta);
        let parse_len = cs_buflen.max(0) as usize;
        let header_skip =
            match ff_jpegxl_parse_codestream_header(&cs_buffer[..parse_len], Some(&mut meta), 0) {
                Ok(v) => v,
                Err(e) => {
                    ctx.codestream.meta = meta;
                    return i64::from(e);
                }
            };
        ctx.codestream.meta = meta;
        ctx.codestream_length = i64::from(header_skip);
        let meta = ctx.codestream.meta.clone();
        populate_fields(ctx, &meta);
    }

    if ctx.container != 0 {
        return ctx.collected_size;
    }

    let mut gb = GetBitContext::init_get_bits(cs_buffer);
    gb.skip_bits_long(ctx.codestream_length as i32);

    if ctx.skipped_icc == 0 && ctx.codestream.meta.have_icc_profile != 0 {
        let ret = skip_icc_profile(&mut gb);
        if ret < 0 {
            return i64::from(ret);
        }
        ctx.skipped_icc = 1;
        gb.align_get_bits();
        ctx.codestream_length = i64::from(gb.get_bits_count());
    }

    if gb.bits_left() <= 0 {
        return i64::from(AVERROR_BUFFER_TOO_SMALL);
    }

    loop {
        let ret = parse_frame_header(ctx, &mut gb);
        if ret < 0 {
            return i64::from(ret);
        }
        ctx.codestream_length += i64::from(ctx.codestream.frame.total_length);
        if ctx.codestream.frame.is_last != 0 {
            return ctx.codestream_length / 8;
        }
        if (gb.bits_left() as u32) <= ctx.codestream.frame.body_length {
            return i64::from(AVERROR_BUFFER_TOO_SMALL);
        }
        gb.skip_bits_long(ctx.codestream.frame.body_length as i32);
    }
}

/// What the C parser stored through `*poutbuf` / `*poutbuf_size`, plus the
/// parser's return value (`av_parser_parse2`'s index).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JxlParserOutput {
    pub data: Option<Vec<u8>>,
    pub ret: i32,
}

impl JXLParseContext {
    /// `jpegxl_parse()`.
    pub fn parse(&mut self, buf: &[u8]) -> JxlParserOutput {
        let Ok(buf_size) = i32::try_from(buf.len()) else {
            return JxlParserOutput {
                data: None,
                ret: i32::MAX,
            };
        };
        let mut next: i32 = END_NOT_FOUND;
        let mut goto_flush = false;

        if self.pc.index() == 0 {
            if self.pc.overread() != 0 {
                goto_flush = true;
            }
        }

        if !goto_flush {
            // The C code aliases pc.buffer here; it is only read before the
            // final ff_combine_frame(), so an owned copy is equivalent.
            let (pbuf, pindex): (Vec<u8>, i32) = if self.pc.index() == 0 {
                (buf.to_vec(), buf_size)
            } else {
                let idx = self.pc.index();
                (
                    self.pc.buffer().get(..idx).unwrap_or(&[]).to_vec(),
                    idx as i32,
                )
            };

            if (self.container == 0 || self.codestream_length == 0) && self.next == 0 {
                let ret64 = try_parse(self, &pbuf[..pindex.max(0) as usize]);
                if ret64 < 0 {
                    goto_flush = true;
                } else {
                    self.next = ret64;
                    if self.container != 0 {
                        self.skip += self.next;
                    }
                }
            }

            if !goto_flush && self.container != 0 && self.next >= 0 {
                let ret = skip_boxes(self, &pbuf[..pindex.max(0) as usize]);
                if ret == END_NOT_FOUND {
                    // The rest of the stream belongs to this image.
                    self.next = -1;
                    goto_flush = true;
                } else if ret == AVERROR_INVALIDDATA {
                    // End the image at the invalid box.
                    self.next = self.skip;
                } else if ret < 0 {
                    goto_flush = true;
                } else {
                    self.next = i64::from(ret) + self.skip;
                }
            }

            if !goto_flush && self.next >= 0 {
                next = (self.next - i64::from(self.pc.index() as i32)) as i32;
            }
        }

        // flush:
        if next > buf_size {
            next = END_NOT_FOUND;
        }

        let out = match self.pc.combine_frame(next, buf) {
            CombineResult::Error(_) => {
                return JxlParserOutput {
                    data: None,
                    ret: buf_size,
                };
            }
            CombineResult::Buffered => {
                return JxlParserOutput {
                    data: None,
                    ret: buf_size,
                };
            }
            CombineResult::Frame(frame) => frame,
        };

        self.codestream_length = 0;
        self.collected_size = 0;
        self.container = 0;
        self.copied = 0;
        self.skip = 0;
        self.skipped_icc = 0;
        self.next = 0;
        self.codestream = JXLCodestream::default();

        JxlParserOutput {
            data: Some(out),
            ret: next,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(clog1p(0), 0);
        assert_eq!(clog1p(1), 1);
        assert_eq!(clog1p(2), 2);
        assert_eq!(clog1p(3), 2);
        assert_eq!(clog1p(4), 3);
        assert_eq!(unpack_signed(0), 0);
        // The C macro negates in unsigned arithmetic: odd values wrap.
        assert_eq!(unpack_signed(1), 0x7fff_ffff);
        assert_eq!(unpack_signed(2), 1);
        assert_eq!(unpack_signed(3), 0x7fff_fffe);
        assert_eq!(div_ceil(0, 128), 0x0200_0000);
        assert_eq!(div_ceil(1, 128), 1);
        assert_eq!(div_ceil(128, 128), 1);
        assert_eq!(div_ceil(129, 128), 2);
    }

    #[test]
    fn icc_context_values() {
        assert_eq!(icc_context(128, 0, 0), 0);
        assert_eq!(icc_context(129, b'a' as u32, b'0' as u32), 1 + 0 + 1 * 8);
        assert_eq!(icc_context(129, 255, 255), 1 + 6 + 3 * 8);
        assert_eq!(icc_context(129, 2, 2), 1 + 4 + 2 * 8);
    }
}
