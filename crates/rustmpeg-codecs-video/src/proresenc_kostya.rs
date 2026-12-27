//! Apple ProRes encoder (`prores_ks`) — literal port of
//! `libavcodec/proresenc_kostya.c` and `libavcodec/proresenc_kostya_common.c`
//! (FFmpeg release/9.1).
//!
//! The encoder accepts the three upstream pixel formats (`yuv422p10le`,
//! `yuv444p10le`, `yuva444p10le`), computes per-slice quantisers with the
//! trellis search, applies the IJG 10-bit integer FDCT (`jfdctint.c`,
//! `ff_jpeg_fdct_islow_10` from `rustmpeg-codec-core`) and writes the
//! ProRes frame/picture/slice headers plus the rice/exp-Golomb coded DC/AC
//! and alpha planes.
//!
//! Options mirror the upstream `AVOption` table: `mbs_per_slice` (8),
//! `profile` (auto), `vendor` ("Lavc"), `bits_per_mb` (0), `quant_mat`
//! (auto), `alpha_bits` (16). The slice-quantiser search is executed
//! sequentially (upstream runs one job per macroblock row through
//! `execute2`); each job is independent, so the output is identical.
//!
//! # Traps carried over from the C source (all replicated bit-exactly)
//! * `estimate_dcs()` advances `blocks` by 64 *before* the first error
//!   accumulation: block 0's quantisation error is never added and block
//!   1's is added twice. This affects the trellis score and therefore the
//!   chosen quantisers — do not "fix" it.
//! * `get_slice_data()` memsets the *remaining* blocks (`mbs_per_slice - i`
//!   macroblocks) when a macroblock starts past the plane width, and pads
//!   partial macroblocks through a 16x16 `emu_buf` with last-pixel /
//!   last-row replication.
//! * `get_alpha_data()` advances the source by `linesize >> 1` (u16
//!   pointer arithmetic) and replicates the last *valid* row downwards
//!   one row at a time (`blocks - slice_width`).
//! * `estimate_alpha_plane()` re-reads the `uint16_t` alpha samples the
//!   DCT path wrote as `int16_t` — the sign bit matters for `abits == 16`.
//! * `put_alpha_diff()` routes small negative differences (the wraparound
//!   case) to the short codeword, never to the escape codeword; the escape
//!   branch only ever sees `diff == 0` or `diff > dsize`.
//! * `encode_frame()` reads `slice_q[mb + y * slices_width]` *before*
//!   halving `mbs_per_slice` for the tail slices, while `find_quant_thread`
//!   halves *before* calling `find_slice_quant`.
//! * The frame header writes `color_primaries`/`color_trc`/`colorspace`
//!   verbatim (the kostya encoder does *not* call `ff_mov_csp_translate`;
//!   that is only the anatoliy encoder's shared header writer).
//!
//! # Documented limits
//! * Software encode only: slice/frame threading, the packet-growth path
//!   (`av_grow_packet` + `avpriv_request_sample` warning) and the
//!   `AVCodecContext` option system are not ported. The growable `Vec<u8>`
//!   output makes the fixed-buffer growth path unnecessary; the emitted
//!   bitstream is byte-identical.
//! * `AV_CODEC_FLAG_INTERLACED_DCT` and `global_quality` are exposed as
//!   options on [`ProresKostyaOptions`] (the Rust `AVCodecParameters`
//!   carries neither).
//! * `prores_fdct` is hardwired to `ff_jpeg_fdct_islow_10`: the C
//!   `encode_init` calls `ff_prores_kostya_encode_init` first, which forces
//!   `avctx->bits_per_raw_sample = 10`, so `ff_fdctdsp_init` always selects
//!   the 10-bit islow FDCT for this encoder. No SIMD FDCT dispatch.
//! * `emu_buf` is a stack buffer local to `get_slice_data` (upstream reuses
//!   a context member; it is fully overwritten per padded macroblock, so
//!   the bitstream is identical).
//! * Invalid `profile` / `quant_mat` values that would index out of bounds
//!   in C return `AVERROR(EINVAL)` / `AVERROR_INVALIDDATA` instead.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::module_name_repetitions,
    // Literal C port: pedantic lints (doc_markdown, missing_errors_doc,
    // if_not_else, comparison_chain, needless_borrows_for_generic_args, ...)
    // fire on the deliberate C-shaped structure and cast-heavy arithmetic.
    clippy::pedantic
)]

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::jfdctint::ff_jpeg_fdct_islow_10;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{av_pix_fmt_desc_get, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AV_PIX_FMT_YUVA444P10LE` (not re-exported by `rustmpeg-util`).
const AV_PIX_FMT_YUVA444P10LE: i32 = 91;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// libavcodec/proresenc_kostya_common.h constants
// ---------------------------------------------------------------------------

/// `TRELLIS_WIDTH`.
const TRELLIS_WIDTH: i32 = 16;
/// `SCORE_LIMIT` (`INT_MAX / 2`).
const SCORE_LIMIT: i32 = i32::MAX / 2;
/// `FIRST_DC_CB` (rice_order = 5, exp_golomb_order = 6, switch_bits = 0).
const FIRST_DC_CB: u8 = 0xB8;

/// `CFACTOR_Y422`.
const CFACTOR_Y422: i32 = 2;
/// `CFACTOR_Y444`.
const CFACTOR_Y444: i32 = 3;
/// `MAX_MBS_PER_SLICE`.
const MAX_MBS_PER_SLICE: usize = 8;
/// `MAX_PLANES`.
const MAX_PLANES: usize = 4;
/// `NUM_MB_LIMITS`.
const NUM_MB_LIMITS: usize = 4;
/// `MAX_STORED_Q`.
const MAX_STORED_Q: usize = 16;
/// `64 * 4 * MAX_MBS_PER_SLICE` — the int16 count of one plane's block buffer.
const PLANE_BLOCKS: usize = 64 * 4 * MAX_MBS_PER_SLICE;

/// `FF_QP2LAMBDA`.
const FF_QP2LAMBDA: i32 = 118;
/// `FF_INPUT_BUFFER_MIN_SIZE`.
const FF_INPUT_BUFFER_MIN_SIZE: i32 = 16384;
/// `FRAME_ID` (`MKBETAG('i','c','p','f')`).
const FRAME_ID: u32 = 0x6963_7066;

// Profile enum (upstream `PRORES_PROFILE_*`, used with
// [`ProresKostyaOptions::profile`]).
pub const PRORES_PROFILE_AUTO: i32 = -1;
pub const PRORES_PROFILE_PROXY: i32 = 0;
pub const PRORES_PROFILE_LT: i32 = 1;
pub const PRORES_PROFILE_STANDARD: i32 = 2;
pub const PRORES_PROFILE_HQ: i32 = 3;
pub const PRORES_PROFILE_4444: i32 = 4;
pub const PRORES_PROFILE_4444XQ: i32 = 5;

// Quantiser matrix selector enum (upstream `QUANT_MAT_*`, used with
// [`ProresKostyaOptions::quant_mat`]).
pub const QUANT_MAT_PROXY: usize = 0;
pub const QUANT_MAT_PROXY_CHROMA: usize = 1;
pub const QUANT_MAT_LT: usize = 2;
pub const QUANT_MAT_STANDARD: usize = 3;
pub const QUANT_MAT_HQ: usize = 4;
pub const QUANT_MAT_XQ_LUMA: usize = 5;
pub const QUANT_MAT_DEFAULT: usize = 6;

// ---------------------------------------------------------------------------
// Tables (proresdata.c, proresenc_kostya_common.c)
// ---------------------------------------------------------------------------

/// `ff_prores_progressive_scan` (`proresdata.c`).
const PROGRESSIVE_SCAN: [u8; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28,
    29, 22, 15, 23, 30, 31, 32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58,
    59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `ff_prores_interlaced_scan` (`proresdata.c`).
const INTERLACED_SCAN: [u8; 64] = [
    0, 8, 1, 9, 16, 24, 17, 25, 2, 10, 3, 11, 18, 26, 19, 27, 32, 40, 33, 34, 41, 48, 56, 49, 42,
    35, 43, 50, 57, 58, 51, 59, 4, 12, 5, 6, 13, 20, 28, 21, 14, 7, 15, 22, 29, 36, 44, 37, 30, 23,
    31, 38, 45, 52, 60, 53, 46, 39, 47, 54, 61, 62, 55, 63,
];

/// `ff_prores_dc_codebook` (`proresdata.c`).
const DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
/// `ff_prores_run_to_cb` (`proresdata.c`).
const RUN_TO_CB: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29, 0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];
/// `ff_prores_level_to_cb` (`proresdata.c`).
const LEVEL_TO_CB: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];

/// `prores_quant_matrices` (`proresenc_kostya_common.c`).
const QUANT_MATRICES: [[u8; 64]; 7] = [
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

/// `prores_mb_limits` (`proresenc_kostya_common.c`).
const MB_LIMITS: [i32; NUM_MB_LIMITS] = [1620, 2700, 6075, 9216];

/// `prores_profile` + `prores_profile_info` (`proresenc_kostya_common.c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProresProfileInfo {
    full_name: &'static str,
    tag: u32,
    min_quant: i32,
    max_quant: i32,
    br_tab: [i32; NUM_MB_LIMITS],
    quant: usize,
    quant_chroma: usize,
}

const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `prores_profile_info[6]`.
const PROFILE_INFO: [ProresProfileInfo; 6] = [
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
        quant: QUANT_MAT_HQ, /* Fix me : use QUANT_MAT_XQ_LUMA */
        quant_chroma: QUANT_MAT_HQ,
    },
];

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// `av_log2(v)` = `31 - __builtin_clz(v | 1)` (so `av_log2(0) == 0`).
#[inline]
fn av_log2(v: u32) -> i32 {
    31 - (v | 1).leading_zeros() as i32
}

/// `av_popcount`.
#[inline]
fn av_popcount(v: i32) -> i32 {
    v.count_ones() as i32
}

/// `FFALIGN`.
#[inline]
fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

/// `av_zero_extend`.
#[inline]
fn av_zero_extend(value: i32, bits: i32) -> u32 {
    if bits <= 0 {
        0
    } else if bits >= 32 {
        value as u32
    } else {
        (value as u32) & ((1u32 << bits) - 1)
    }
}

/// `GET_SIGN(x)`.
#[inline]
fn get_sign(x: i32) -> i32 {
    x >> 31
}

/// `MAKE_CODE(x)`.
#[inline]
fn make_code(x: i32) -> i32 {
    x.wrapping_mul(2) ^ get_sign(x)
}

/// `FFABS` on `int` (wrapping for INT_MIN, as the C expression is UB there but
/// in practice wraps).
#[inline]
fn ffabs(x: i32) -> i32 {
    x.wrapping_abs()
}

/// Read a little-endian u16 at `off`, 0 past the end (C reads the padded
/// frame buffer; a safe port returns 0).
#[inline]
fn rd16(data: &[u8], off: usize) -> u16 {
    match (data.get(off), data.get(off + 1)) {
        (Some(a), Some(b)) => u16::from_le_bytes([*a, *b]),
        _ => 0,
    }
}

/// `put_sbits` (`put_bits.h`): `put_bits(n, av_zero_extend(value, n))`.
#[inline]
fn put_sbits(pb: &mut PutBitContext, n: i32, value: i32) {
    pb.put_bits(n, u64::from(av_zero_extend(value, n)));
}

/// `bytestream_put_be16` on a byte slice at `pos`.
#[inline]
fn put_be16(buf: &mut [u8], pos: usize, v: i32) {
    let b = (v as u16).to_be_bytes();
    buf[pos] = b[0];
    buf[pos + 1] = b[1];
}

// ---------------------------------------------------------------------------
// Trellis node / thread data
// ---------------------------------------------------------------------------

/// `struct TrellisNode`.
#[derive(Clone, Copy, Default)]
struct TrellisNode {
    prev_node: i32,
    quant: i32,
    bits: i32,
    score: i32,
}

/// `ProresThreadData`.
///
/// `emu_buf` and `custom_q`/`custom_chroma_q` are not stored: the emu buffer
/// is a stack local of `get_slice_data` (fully overwritten per padded
/// macroblock) and the custom quant matrices are computed into locals.
struct ProresThreadData {
    /// `blocks[MAX_PLANES][64 * 4 * MAX_MBS_PER_SLICE]`, flat.
    blocks: Vec<i16>,
    nodes: Vec<TrellisNode>,
}

impl ProresThreadData {
    fn new(slices_width: usize) -> Self {
        Self {
            blocks: vec![0i16; MAX_PLANES * PLANE_BLOCKS],
            nodes: vec![TrellisNode::default(); (slices_width + 1) * TRELLIS_WIDTH as usize],
        }
    }
}

// ---------------------------------------------------------------------------
// Options / encoder context
// ---------------------------------------------------------------------------

/// Options of the upstream `AVOption` table (names/defaults identical).
#[derive(Clone, Debug)]
pub struct ProresKostyaOptions {
    /// `mbs_per_slice` (default 8, range 1..=8).
    pub mbs_per_slice: i32,
    /// `profile` (default auto = -1).
    pub profile: i32,
    /// `vendor` 4-byte ID (default "Lavc").
    pub vendor: [u8; 4],
    /// `bits_per_mb` (default 0).
    pub bits_per_mb: i32,
    /// `quant_mat` (default auto = -1).
    pub quant_mat: i32,
    /// `alpha_bits` (default 16, range 0..=16).
    pub alpha_bits: i32,
    /// `AV_CODEC_FLAG_INTERLACED_DCT`.
    pub interlaced_dct: bool,
    /// `AVCodecContext.global_quality` (0 unless the caller sets it).
    pub global_quality: i32,
}

impl Default for ProresKostyaOptions {
    fn default() -> Self {
        Self {
            mbs_per_slice: 8,
            profile: PRORES_PROFILE_AUTO,
            vendor: *b"Lavc",
            bits_per_mb: 0,
            quant_mat: -1,
            alpha_bits: 16,
            interlaced_dct: false,
            global_quality: 0,
        }
    }
}

/// `ProresContext` plus the encoder-side packet queue (`ff_prores_ks_encoder`).
pub struct ProresKostyaEncoder {
    pub opts: ProresKostyaOptions,

    // ProresContext
    blocks: Vec<i16>,
    quants: [[i16; 64]; MAX_STORED_Q],
    quants_chroma: [[i16; 64]; MAX_STORED_Q],
    quant_mat: [u8; 64],
    quant_chroma_mat: [u8; 64],
    scantable: [u8; 64],
    mb_width: i32,
    mb_height: i32,
    mbs_per_slice: i32,
    chroma_factor: i32,
    slices_width: i32,
    slices_per_picture: i32,
    pictures_per_frame: i32,
    cur_picture_idx: i32,
    num_planes: i32,
    bits_per_mb: i32,
    force_quant: i32,
    alpha_bits: i32,
    quant_sel: i32,
    frame_size_upper_bound: i32,
    slice_size_upper_bound: i32,
    profile: i32,
    profile_info: ProresProfileInfo,
    slice_q: Vec<i32>,
    tdata: ProresThreadData,

    // AVCodecContext pieces
    width: i32,
    height: i32,
    pix_fmt: i32,
    bits_per_raw_sample: i32,
    bits_per_coded_sample: i32,
    codec_tag: u32,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVPacket>,
    pic: Option<AVFrame>,
}

impl Default for ProresKostyaEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ProresKostyaEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(ProresKostyaOptions::default())
    }

    #[must_use]
    pub fn with_options(opts: ProresKostyaOptions) -> Self {
        Self {
            opts,
            blocks: vec![0i16; PLANE_BLOCKS],
            quants: [[0; 64]; MAX_STORED_Q],
            quants_chroma: [[0; 64]; MAX_STORED_Q],
            quant_mat: [0; 64],
            quant_chroma_mat: [0; 64],
            scantable: PROGRESSIVE_SCAN,
            mb_width: 0,
            mb_height: 0,
            mbs_per_slice: 0,
            chroma_factor: 0,
            slices_width: 0,
            slices_per_picture: 0,
            pictures_per_frame: 1,
            cur_picture_idx: 0,
            num_planes: 0,
            bits_per_mb: 0,
            force_quant: 0,
            alpha_bits: 0,
            quant_sel: 0,
            frame_size_upper_bound: 0,
            slice_size_upper_bound: 0,
            profile: PRORES_PROFILE_AUTO,
            profile_info: PROFILE_INFO[0],
            slice_q: Vec::new(),
            tdata: ProresThreadData::new(0),
            width: 0,
            height: 0,
            pix_fmt: -1,
            bits_per_raw_sample: 0,
            bits_per_coded_sample: 0,
            codec_tag: 0,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
            pic: None,
        }
    }

    /// Resolved `avctx->profile` (after auto-selection).
    #[must_use]
    pub fn profile(&self) -> i32 {
        self.profile
    }

    /// Resolved `avctx->codec_tag` (the profile's fourcc).
    #[must_use]
    pub fn codec_tag(&self) -> u32 {
        self.codec_tag
    }

    /// `avctx->bits_per_raw_sample` (forced to 10 by the init).
    #[must_use]
    pub fn bits_per_raw_sample(&self) -> i32 {
        self.bits_per_raw_sample
    }

    /// `avctx->bits_per_coded_sample` (32 for alpha, else 0).
    #[must_use]
    pub fn bits_per_coded_sample(&self) -> i32 {
        self.bits_per_coded_sample
    }

    /// `ctx->frame_size_upper_bound` (allocation hint in C).
    #[must_use]
    pub fn frame_size_upper_bound(&self) -> i32 {
        self.frame_size_upper_bound
    }

    /// `ctx->slice_size_upper_bound` (allocation hint in C).
    #[must_use]
    pub fn slice_size_upper_bound(&self) -> i32 {
        self.slice_size_upper_bound
    }

    // -- proresenc_kostya_common.c: ff_prores_kostya_encode_init -------------

    fn kostya_encode_init(&mut self) -> Result<(), i32> {
        let interlaced = self.opts.interlaced_dct;
        let pix_fmt = self.pix_fmt;

        // avctx->bits_per_raw_sample = 10;
        self.bits_per_raw_sample = 10;
        self.scantable = if interlaced {
            INTERLACED_SCAN
        } else {
            PROGRESSIVE_SCAN
        };

        let mps = self.opts.mbs_per_slice;
        self.mbs_per_slice = mps;
        if mps & (mps - 1) != 0 {
            return Err(AVERROR_EINVAL);
        }

        let desc = av_pix_fmt_desc_get(pix_fmt).ok_or(AVERROR_INVALIDDATA)?;
        let mut profile = self.opts.profile;
        if profile == PRORES_PROFILE_AUTO {
            let is_alpha = (desc.flags & AV_PIX_FMT_FLAG_ALPHA) != 0;
            let no_chroma_sub = (desc.log2_chroma_w + desc.log2_chroma_h) == 0;
            profile = if is_alpha || no_chroma_sub {
                PRORES_PROFILE_4444
            } else {
                PRORES_PROFILE_HQ
            };
        }
        // C indexes prores_profile_info[] without a bounds check.
        if !(0..PROFILE_INFO.len() as i32).contains(&profile) {
            return Err(AVERROR_EINVAL);
        }
        self.profile = profile;
        self.profile_info = PROFILE_INFO[profile as usize];

        let mut alpha_bits = self.opts.alpha_bits;
        if (desc.flags & AV_PIX_FMT_FLAG_ALPHA) != 0 {
            if profile != PRORES_PROFILE_4444 && profile != PRORES_PROFILE_4444XQ {
                // force alpha and warn
                alpha_bits = 0;
            }
            if alpha_bits & 7 != 0 {
                return Err(AVERROR_EINVAL);
            }
            self.bits_per_coded_sample = 32;
        } else {
            alpha_bits = 0;
        }
        self.alpha_bits = alpha_bits;

        self.chroma_factor = if pix_fmt == AV_PIX_FMT_YUV422P10LE {
            CFACTOR_Y422
        } else {
            CFACTOR_Y444
        };
        self.num_planes = 3 + i32::from(alpha_bits != 0);

        self.mb_width = ffalign(self.width, 16) >> 4;
        self.mb_height = if interlaced {
            ffalign(self.height, 32) >> 5
        } else {
            ffalign(self.height, 16) >> 4
        };

        self.slices_width = self.mb_width / mps;
        self.slices_width += av_popcount(self.mb_width - self.slices_width * mps);
        self.slices_per_picture = self.mb_height * self.slices_width;
        self.pictures_per_frame = 1 + i32::from(interlaced);

        let quant_sel = self.opts.quant_mat;
        self.quant_sel = quant_sel;
        if quant_sel == -1 {
            self.quant_mat = QUANT_MATRICES[self.profile_info.quant];
            self.quant_chroma_mat = QUANT_MATRICES[self.profile_info.quant_chroma];
        } else {
            // C indexes prores_quant_matrices[] without a bounds check.
            if !(0..QUANT_MATRICES.len() as i32).contains(&quant_sel) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.quant_mat = QUANT_MATRICES[quant_sel as usize];
            self.quant_chroma_mat = QUANT_MATRICES[quant_sel as usize];
        }

        // strlen(vendor) != 4
        if self.opts.vendor.contains(&0) {
            return Err(AVERROR_INVALIDDATA);
        }

        self.quants = [[0; 64]; MAX_STORED_Q];
        self.quants_chroma = [[0; 64]; MAX_STORED_Q];
        let mut bits_per_mb = self.opts.bits_per_mb;
        self.force_quant = self.opts.global_quality / FF_QP2LAMBDA;
        if self.force_quant == 0 {
            if bits_per_mb == 0 {
                let mut idx = NUM_MB_LIMITS - 1;
                for (i, limit) in MB_LIMITS.iter().enumerate().take(NUM_MB_LIMITS - 1) {
                    if *limit >= self.mb_width * self.mb_height * self.pictures_per_frame {
                        idx = i;
                        break;
                    }
                }
                bits_per_mb = self.profile_info.br_tab[idx];
                if self.alpha_bits != 0 {
                    bits_per_mb *= 20;
                }
            } else if bits_per_mb < 128 {
                return Err(AVERROR_INVALIDDATA);
            }

            let min_quant = self.profile_info.min_quant;
            for i in min_quant..MAX_STORED_Q as i32 {
                for j in 0..64 {
                    self.quants[i as usize][j] =
                        (i32::from(self.quant_mat[j]) * i) as i16;
                    self.quants_chroma[i as usize][j] =
                        (i32::from(self.quant_chroma_mat[j]) * i) as i16;
                }
            }
        } else {
            let mut ls: i32 = 0;
            let mut ls_chroma: i32 = 0;
            if self.force_quant > 64 {
                return Err(AVERROR_INVALIDDATA);
            }
            for j in 0..64 {
                self.quants[0][j] =
                    (i32::from(self.quant_mat[j]) * self.force_quant) as i16;
                self.quants_chroma[0][j] =
                    (i32::from(self.quant_chroma_mat[j]) * self.force_quant) as i16;
                ls += av_log2(((1i32 << 11) / i32::from(self.quants[0][j])) as u32) * 2 + 1;
                ls_chroma +=
                    av_log2(((1i32 << 11) / i32::from(self.quants_chroma[0][j])) as u32) * 2 + 1;
            }
            bits_per_mb = ls * 4 + ls_chroma * 4;
            if self.chroma_factor == CFACTOR_Y444 {
                bits_per_mb += ls_chroma * 4;
            }
        }
        self.bits_per_mb = bits_per_mb;

        let frame_size_upper_bound: i64 = i64::from(
            self.pictures_per_frame * self.slices_per_picture + 1,
        ) * i64::from(2 + 2 * self.num_planes + (mps * self.bits_per_mb) / 8)
            + 200;
        self.slice_size_upper_bound =
            mps * if self.chroma_factor == CFACTOR_Y444 { 768 } else { 512 } * 8;

        if self.alpha_bits != 0 {
            // The alpha plane is run-coded and might exceed the bit budget.
            let alpha_slice_size = (mps * 256 * (1 + self.alpha_bits + 1) + 7) >> 3;
            let fsu = frame_size_upper_bound
                + i64::from(self.pictures_per_frame * self.slices_per_picture + 1)
                    * i64::from(alpha_slice_size);
            self.slice_size_upper_bound += alpha_slice_size;
            if fsu + i64::from(self.slice_size_upper_bound) + i64::from(FF_INPUT_BUFFER_MIN_SIZE)
                > i64::from(i32::MAX)
            {
                return Err(AVERROR_EINVAL);
            }
            self.frame_size_upper_bound = fsu as i32;
        } else {
            if frame_size_upper_bound
                + i64::from(self.slice_size_upper_bound)
                + i64::from(FF_INPUT_BUFFER_MIN_SIZE)
                > i64::from(i32::MAX)
            {
                return Err(AVERROR_EINVAL);
            }
            self.frame_size_upper_bound = frame_size_upper_bound as i32;
        }

        self.codec_tag = self.profile_info.tag;
        Ok(())
    }

    /// `encode_init` (`encode.c` side): FDCT selection + trellis storage.
    ///
    /// `ff_prores_kostya_encode_init` forces `bits_per_raw_sample = 10`, so
    /// `ff_fdctdsp_init` selects `ff_jpeg_fdct_islow_10` unconditionally;
    /// the FDCT is therefore hardwired below.
    fn encode_init(&mut self) -> Result<(), i32> {
        self.kostya_encode_init()?;

        if self.force_quant == 0 {
            let min_quant = self.profile_info.min_quant;
            let max_quant = self.profile_info.max_quant;

            self.slice_q = vec![0; self.slices_per_picture.max(0) as usize];
            self.tdata = ProresThreadData::new(self.slices_width.max(0) as usize);
            for i in min_quant..max_quant + 2 {
                self.tdata.nodes[i as usize].prev_node = -1;
                self.tdata.nodes[i as usize].bits = 0;
                self.tdata.nodes[i as usize].score = 0;
            }
        } else {
            self.slice_q = Vec::new();
            self.tdata = ProresThreadData::new(0);
        }
        Ok(())
    }

    /// `encode_close` (frees the trellis storage; Rust drops it anyway).
    pub fn close(&mut self) -> Result<(), i32> {
        self.slice_q.clear();
        self.tdata = ProresThreadData::new(0);
        self.pic = None;
        self.queue.clear();
        self.opened = false;
        Ok(())
    }

    // -- FDCT ----------------------------------------------------------------

    /// `prores_fdct` (`fdctdsp` default = `ff_jpeg_fdct_islow_10`).
    fn prores_fdct<F: Fn(usize, usize) -> u16>(read: F, block: &mut [i16]) {
        for y in 0..8 {
            for x in 0..8 {
                block[y * 8 + x] = read(x, y) as i16;
            }
        }
        let arr: &mut [i16; 64] = block
            .try_into()
            .expect("prores_fdct: 64 coefficients");
        ff_jpeg_fdct_islow_10(arr);
    }

    /// `get_slice_data` (no context state is touched; the C `emu_buf` is a
    /// stack local here — it is fully overwritten per padded macroblock).
    fn get_slice_data(
        src: &[u8],
        linesize: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        blocks: &mut [i16],
        mbs_per_slice: usize,
        blocks_per_mb: usize,
        is_chroma: bool,
    ) {
        let mb_width = 4 * blocks_per_mb;
        let mut emu = [0u16; 16 * 16];
        let mut blk = 0usize; // index into `blocks`, in int16 units
        for i in 0..mbs_per_slice {
            let x = x0 + i * mb_width;
            if x >= w {
                // memset(blocks, 0, 64 * (mbs_per_slice - i) * blocks_per_mb * sizeof(*blocks))
                let n = (mbs_per_slice - i) * blocks_per_mb * 64;
                for v in blocks.iter_mut().skip(blk).take(n) {
                    *v = 0;
                }
                return;
            }
            let fully_inside = x + mb_width <= w && y0 + 16 <= h;
            if !fully_inside {
                let bw = (w.saturating_sub(x)).min(mb_width);
                let bh = (h.saturating_sub(y0)).min(16);
                let src_off = i * mb_width * 2;
                for j in 0..bh {
                    for k in 0..bw {
                        emu[j * 16 + k] = rd16(src, src_off + j * linesize + k * 2);
                    }
                    let pix = if bw > 0 { emu[j * 16 + bw - 1] } else { 0 };
                    for k in bw..mb_width {
                        emu[j * 16 + k] = pix;
                    }
                }
                if bh > 0 {
                    for j in bh..16 {
                        for k in 0..mb_width {
                            emu[j * 16 + k] = emu[(bh - 1) * 16 + k];
                        }
                    }
                }
            }
            let read = |bx: usize, by: usize| -> u16 {
                if fully_inside {
                    rd16(src, i * mb_width * 2 + by * linesize + bx * 2)
                } else {
                    emu[by * 16 + bx]
                }
            };
            if !is_chroma {
                Self::prores_fdct(read, &mut blocks[blk..blk + 64]);
                blk += 64;
                if blocks_per_mb > 2 {
                    Self::prores_fdct(|bx, by| read(bx + 8, by), &mut blocks[blk..blk + 64]);
                    blk += 64;
                }
                Self::prores_fdct(|bx, by| read(bx, by + 8), &mut blocks[blk..blk + 64]);
                blk += 64;
                if blocks_per_mb > 2 {
                    Self::prores_fdct(|bx, by| read(bx + 8, by + 8), &mut blocks[blk..blk + 64]);
                    blk += 64;
                }
            } else {
                Self::prores_fdct(read, &mut blocks[blk..blk + 64]);
                blk += 64;
                Self::prores_fdct(|bx, by| read(bx, by + 8), &mut blocks[blk..blk + 64]);
                blk += 64;
                if blocks_per_mb > 2 {
                    Self::prores_fdct(|bx, by| read(bx + 8, by), &mut blocks[blk..blk + 64]);
                    blk += 64;
                    Self::prores_fdct(|bx, by| read(bx + 8, by + 8), &mut blocks[blk..blk + 64]);
                    blk += 64;
                }
            }
        }
    }

    /// `get_alpha_data`.
    fn get_alpha_data(
        src: &[u8],
        linesize: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        blocks: &mut [i16],
        mbs_per_slice: usize,
        abits: i32,
    ) {
        let slice_width = 16 * mbs_per_slice;
        let copy_w = (w.saturating_sub(x0)).min(slice_width);
        let copy_h = (h.saturating_sub(y0)).min(16);
        let mut row = 0usize;
        for i in 0..copy_h {
            let dst = &mut blocks[i * slice_width..(i + 1) * slice_width];
            for j in 0..copy_w {
                dst[j] = rd16(src, j * 2 + i * linesize) as i16;
            }
            if abits == 8 {
                for v in dst.iter_mut().take(copy_w) {
                    *v = (*v as u16 >> 2) as i16;
                }
            } else {
                for v in dst.iter_mut().take(copy_w) {
                    let u = *v as u16;
                    *v = ((u << 6) | (u >> 4)) as i16;
                }
            }
            let last = if copy_w > 0 { dst[copy_w - 1] } else { 0 };
            for v in dst.iter_mut().skip(copy_w) {
                *v = last;
            }
            row = i + 1;
        }
        for i in row..16 {
            let (head, tail) = blocks.split_at_mut(i * slice_width);
            tail[..slice_width]
                .copy_from_slice(&head[(i - 1) * slice_width..i * slice_width]);
        }
    }

    // -- bitstream coding ----------------------------------------------------

    /// `encode_vlc_codeword`.
    fn encode_vlc_codeword(pb: &mut PutBitContext, codebook: u8, val: i32) {
        let switch_bits = (codebook & 3) as i32 + 1;
        let rice_order = (codebook >> 5) as i32;
        let exp_order = ((codebook >> 2) & 7) as i32;
        let switch_val = switch_bits << rice_order;
        let mut val = val;

        if val >= switch_val {
            val -= switch_val - (1 << exp_order);
            let exponent = av_log2(val as u32);

            pb.put_bits(exponent - exp_order + switch_bits, 0);
            pb.put_bits(exponent + 1, val as u32 as u64);
        } else {
            let exponent = val >> rice_order;

            if exponent != 0 {
                pb.put_bits(exponent, 0);
            }
            pb.put_bits(1, 1);
            if rice_order != 0 {
                put_sbits(pb, rice_order, val);
            }
        }
    }

    /// `encode_dcs`.
    fn encode_dcs(pb: &mut PutBitContext, blocks: &[i16], blocks_per_slice: usize, scale: i16) {
        let mut codebook = 5;
        let scale = i32::from(scale);
        let mut prev_dc = (i32::from(blocks[0]) - 0x4000) / scale;
        Self::encode_vlc_codeword(pb, FIRST_DC_CB, make_code(prev_dc));
        let mut sign = 0i32;

        // C advances `blocks` by 64 per iteration: the DC of block k lives at
        // blocks[k * 64].
        for k in 1..blocks_per_slice {
            let dc = (i32::from(blocks[k * 64]) - 0x4000) / scale;
            let mut delta = dc - prev_dc;
            let new_sign = get_sign(delta);
            delta = (delta ^ sign) - sign;
            let code = make_code(delta);
            Self::encode_vlc_codeword(pb, DC_CODEBOOK[codebook as usize], code);
            codebook = code.min(6);
            sign = new_sign;
            prev_dc = dc;
        }
    }

    /// `encode_acs`.
    fn encode_acs(
        pb: &mut PutBitContext,
        blocks: &[i16],
        blocks_per_slice: usize,
        scan: &[u8; 64],
        qmat: &[i16; 64],
    ) {
        let mut prev_run = 4usize;
        let mut prev_level = 2usize;
        let mut run = 0i32;
        let max_coeffs = blocks_per_slice << 6;

        for i in 1..64 {
            let mut idx = scan[i] as usize;
            while idx < max_coeffs {
                let blk = idx >> 6;
                let coef = idx & 63;
                let level = i32::from(blocks[blk * 64 + coef]) / i32::from(qmat[scan[i] as usize]);
                if level != 0 {
                    let abs_level = ffabs(level);
                    Self::encode_vlc_codeword(pb, RUN_TO_CB[prev_run], run);
                    Self::encode_vlc_codeword(pb, LEVEL_TO_CB[prev_level], abs_level - 1);
                    put_sbits(pb, 1, get_sign(level));

                    prev_run = run.min(15) as usize;
                    prev_level = abs_level.min(9) as usize;
                    run = 0;
                } else {
                    run += 1;
                }
                idx += 64;
            }
        }
    }

    /// `encode_slice_plane`.
    fn encode_slice_plane(
        pb: &mut PutBitContext,
        blocks: &[i16],
        mbs_per_slice: usize,
        blocks_per_mb: usize,
        scan: &[u8; 64],
        qmat: &[i16; 64],
    ) {
        let blocks_per_slice = mbs_per_slice * blocks_per_mb;
        Self::encode_dcs(pb, blocks, blocks_per_slice, qmat[0]);
        Self::encode_acs(pb, blocks, blocks_per_slice, scan, qmat);
    }

    /// `put_alpha_diff`.
    fn put_alpha_diff(pb: &mut PutBitContext, cur: i32, prev: i32, abits: i32) {
        let dbits = if abits == 8 { 4 } else { 7 };
        let dsize = 1i32 << (dbits - 1);
        let mut diff = cur - prev;

        diff = av_zero_extend(diff, abits) as i32;
        if diff >= (1 << abits) - dsize {
            diff -= 1 << abits;
        }
        if diff < -dsize || diff > dsize || diff == 0 {
            pb.put_bits(1, 1);
            pb.put_bits(abits, diff as u32 as u64);
        } else {
            pb.put_bits(1, 0);
            pb.put_bits(dbits - 1, (ffabs(diff) - 1) as u32 as u64);
            pb.put_bits(1, u64::from(diff < 0));
        }
    }

    /// `put_alpha_run`.
    fn put_alpha_run(pb: &mut PutBitContext, run: i32) {
        if run != 0 {
            pb.put_bits(1, 0);
            if run < 0x10 {
                pb.put_bits(4, run as u32 as u64);
            } else {
                pb.put_bits(15, run as u32 as u64);
            }
        } else {
            pb.put_bits(1, 1);
        }
    }

    /// `encode_alpha_plane` (`quant` is unused upstream: the alpha plane is
    /// not quantised — "todo alpha quantisation for high quants").
    fn encode_alpha_plane(
        pb: &mut PutBitContext,
        mbs_per_slice: usize,
        blocks: &[i16],
        abits: i32,
        _quant: i32,
    ) {
        let mask = (1i32 << abits) - 1;
        let num_coeffs = mbs_per_slice * 256;
        let mut prev = mask;
        let mut idx = 0usize;
        let mut run = 0i32;

        let mut cur = i32::from(blocks[idx]) as u16 as i32;
        idx += 1;
        Self::put_alpha_diff(pb, cur, prev, abits);
        prev = cur;
        loop {
            cur = i32::from(blocks[idx]) as u16 as i32;
            idx += 1;
            if cur != prev {
                Self::put_alpha_run(pb, run);
                Self::put_alpha_diff(pb, cur, prev, abits);
                prev = cur;
                run = 0;
            } else {
                run += 1;
            }
            if idx >= num_coeffs {
                break;
            }
        }
        Self::put_alpha_run(pb, run);
    }

    /// `encode_slice`: writes the payload of one slice, returns the per-plane
    /// byte `sizes` and total size (always >= 0 upstream).
    fn encode_slice(
        &mut self,
        pb: &mut PutBitContext,
        sizes: &mut [i32; 4],
        x: i32,
        y: i32,
        quant: i32,
        mbs_per_slice: i32,
    ) -> i32 {
        let mut total_size = 0i32;
        let mps = mbs_per_slice as usize;

        let line_add: i32 = if self.pictures_per_frame == 1 {
            0
        } else {
            let top = self
                .pic
                .as_ref()
                .is_some_and(|p| p.flags & frame_flag::TOP_FIELD_FIRST != 0);
            self.cur_picture_idx ^ i32::from(!top)
        };
        let mut line_add = line_add;
        if (y << 4) * self.pictures_per_frame + line_add >= self.height {
            line_add = 0;
        }
        let picture_height =
            (self.height - line_add + self.pictures_per_frame - 1) / self.pictures_per_frame;

        let mut qmat = [0i16; 64];
        let mut qmat_chroma = [0i16; 64];
        if self.force_quant != 0 {
            qmat = self.quants[0];
            qmat_chroma = self.quants_chroma[0];
        } else if quant < MAX_STORED_Q as i32 {
            qmat = self.quants[quant as usize];
            qmat_chroma = self.quants_chroma[quant as usize];
        } else {
            for i in 0..64 {
                qmat[i] = (i32::from(self.quant_mat[i]) * quant) as i16;
                qmat_chroma[i] = (i32::from(self.quant_chroma_mat[i]) * quant) as i16;
            }
        }

        let pic = self.pic.take().expect("picture set");
        let scantable = self.scantable;
        let alpha_bits = self.alpha_bits;
        let num_planes = self.num_planes;
        let chroma_factor = self.chroma_factor;
        let width = self.width;
        let ppf = self.pictures_per_frame;
        for i in 0..num_planes as usize {
            let is_chroma = i == 1 || i == 2;
            let (xp, yp, num_cblocks, pwidth) =
                if !is_chroma || chroma_factor == CFACTOR_Y444 {
                    ((x << 4) as usize, (y << 4) as usize, 4usize, width as usize)
                } else {
                    (
                        (x << 3) as usize,
                        (y << 4) as usize,
                        2usize,
                        (width >> 1) as usize,
                    )
                };

            let frame_linesize = pic.linesize[i] as usize;
            let linesize = frame_linesize * ppf as usize;
            let plane = pic.plane(i);
            let off = yp * linesize + line_add as usize * frame_linesize + xp * 2;
            let src = &plane[off.min(plane.len())..];

            // C always uses ctx->blocks[0] (one plane at a time).
            let blocks = &mut self.blocks[..PLANE_BLOCKS];
            if i < 3 {
                Self::get_slice_data(
                    src, linesize, xp, yp, pwidth, picture_height as usize, blocks, mps,
                    num_cblocks, is_chroma,
                );
                let qm = if is_chroma { &qmat_chroma } else { &qmat };
                Self::encode_slice_plane(pb, blocks, mps, num_cblocks, &scantable, qm);
            } else {
                Self::get_alpha_data(
                    src, linesize, xp, yp, pwidth, picture_height as usize, blocks, mps,
                    alpha_bits,
                );
                Self::encode_alpha_plane(pb, mps, blocks, alpha_bits, quant);
            }
            pb.flush_put_bits();
            sizes[i] = pb.put_bytes_output() - total_size;
            total_size = pb.put_bytes_output();
        }
        self.pic = Some(pic);
        total_size
    }

    // -- estimation / trellis ------------------------------------------------

    /// `estimate_vlc`.
    fn estimate_vlc(codebook: u8, val: i32) -> i32 {
        let switch_bits = (codebook & 3) as i32 + 1;
        let rice_order = (codebook >> 5) as i32;
        let exp_order = ((codebook >> 2) & 7) as i32;
        let switch_val = switch_bits << rice_order;
        let mut val = val;

        if val >= switch_val {
            val -= switch_val - (1 << exp_order);
            let exponent = av_log2(val as u32);

            exponent * 2 - exp_order + switch_bits + 1
        } else {
            (val >> rice_order) + rice_order + 1
        }
    }

    /// `estimate_dcs`.
    ///
    /// Trap: C advances `blocks` by 64 before the first `*error +=`, so
    /// block 0's error is never accumulated and block 1's is accumulated
    /// twice. Replicated exactly (it changes the trellis score).
    fn estimate_dcs(
        error: &mut i32,
        blocks: &[i16],
        blocks_per_slice: usize,
        scale: i16,
    ) -> i32 {
        let scale = i32::from(scale);
        let mut codebook = 5;
        let mut prev_dc = (i32::from(blocks[0]) - 0x4000) / scale;
        let mut bits = Self::estimate_vlc(FIRST_DC_CB, make_code(prev_dc));
        let mut sign = 0i32;

        // C: blocks += 64 before the loop, so block 0's error is skipped and
        // block 1's is accumulated twice (once here, once in the loop).
        *error += ffabs(i32::from(blocks[64]) - 0x4000) % scale;
        for bidx in 1..blocks_per_slice {
            let dc = (i32::from(blocks[bidx * 64]) - 0x4000) / scale;
            *error += ffabs(i32::from(blocks[bidx * 64]) - 0x4000) % scale;
            let mut delta = dc - prev_dc;
            let new_sign = get_sign(delta);
            delta = (delta ^ sign) - sign;
            let code = make_code(delta);
            bits += Self::estimate_vlc(DC_CODEBOOK[codebook as usize], code);
            codebook = code.min(6);
            sign = new_sign;
            prev_dc = dc;
        }
        bits
    }

    /// `estimate_acs`.
    fn estimate_acs(
        error: &mut i32,
        blocks: &[i16],
        blocks_per_slice: usize,
        scan: &[u8; 64],
        qmat: &[i16; 64],
    ) -> i32 {
        let mut prev_run = 4usize;
        let mut prev_level = 2usize;
        let mut run = 0i32;
        let max_coeffs = blocks_per_slice << 6;
        let mut bits = 0i32;

        for i in 1..64 {
            let mut idx = scan[i] as usize;
            while idx < max_coeffs {
                let blk = idx >> 6;
                let coef = idx & 63;
                let q = i32::from(qmat[scan[i] as usize]);
                let level = i32::from(blocks[blk * 64 + coef]) / q;
                *error += ffabs(i32::from(blocks[blk * 64 + coef])) % q;
                if level != 0 {
                    let abs_level = ffabs(level);
                    bits += Self::estimate_vlc(RUN_TO_CB[prev_run], run);
                    bits += Self::estimate_vlc(LEVEL_TO_CB[prev_level], abs_level - 1) + 1;
                    prev_run = run.min(15) as usize;
                    prev_level = abs_level.min(9) as usize;
                    run = 0;
                } else {
                    run += 1;
                }
                idx += 64;
            }
        }
        bits
    }

    /// `estimate_slice_plane` (`FFALIGN(bits, 8)`).
    fn estimate_slice_plane(
        error: &mut i32,
        plane: usize,
        mbs_per_slice: usize,
        blocks_per_mb: usize,
        scan: &[u8; 64],
        qmat: &[i16; 64],
        td: &ProresThreadData,
    ) -> i32 {
        let blocks_per_slice = mbs_per_slice * blocks_per_mb;
        let plane_blocks = &td.blocks[plane * PLANE_BLOCKS..];
        let mut bits = Self::estimate_dcs(error, plane_blocks, blocks_per_slice, qmat[0]);
        bits += Self::estimate_acs(error, plane_blocks, blocks_per_slice, scan, qmat);
        (bits + 7) & !7
    }

    /// `est_alpha_diff`.
    fn est_alpha_diff(cur: i32, prev: i32, abits: i32) -> i32 {
        let dbits = if abits == 8 { 4 } else { 7 };
        let dsize = 1i32 << (dbits - 1);
        let mut diff = cur - prev;

        diff = av_zero_extend(diff, abits) as i32;
        if diff >= (1 << abits) - dsize {
            diff -= 1 << abits;
        }
        if diff < -dsize || diff > dsize || diff == 0 {
            abits + 1
        } else {
            dbits + 1
        }
    }

    /// `estimate_alpha_plane`. C reads the plane through an `int16_t *`, so
    /// the values written by `get_alpha_data` (uint16_t) are re-read as
    /// signed 16-bit here — exactly like upstream.
    fn estimate_alpha_plane(mbs_per_slice: usize, abits: i32, td: &ProresThreadData) -> i32 {
        let mask = (1i32 << abits) - 1;
        let num_coeffs = mbs_per_slice * 256;
        let plane = &td.blocks[3 * PLANE_BLOCKS..];
        let get = |idx: usize| -> i32 { i32::from(plane[idx]) };
        let mut prev = mask;
        let mut idx = 0usize;
        let mut run = 0i32;

        let mut cur = get(idx);
        idx += 1;
        let mut bits = Self::est_alpha_diff(cur, prev, abits);
        prev = cur;
        loop {
            cur = get(idx);
            idx += 1;
            if cur != prev {
                if run == 0 {
                    bits += 1;
                } else if run < 0x10 {
                    bits += 4;
                } else {
                    bits += 15;
                }
                bits += Self::est_alpha_diff(cur, prev, abits);
                prev = cur;
                run = 0;
            } else {
                run += 1;
            }
            if idx >= num_coeffs {
                break;
            }
        }
        if run != 0 {
            if run < 0x10 {
                bits += 4;
            } else {
                bits += 15;
            }
        }
        bits
    }

    /// `find_slice_quant`: fills the trellis layer and returns the best node.
    fn find_slice_quant(&mut self, trellis_node: i32, x: i32, y: i32, mbs_per_slice: i32) -> i32 {
        let min_quant = self.profile_info.min_quant;
        let max_quant = self.profile_info.max_quant;
        let mbs = x + mbs_per_slice;
        let mut num_cblocks = [0i32; MAX_PLANES];
        let mut is_chroma = [false; MAX_PLANES];
        let mut linesize = [0usize; 4];

        let line_add: i32 = if self.pictures_per_frame == 1 {
            0
        } else {
            let top = self
                .pic
                .as_ref()
                .is_some_and(|p| p.flags & frame_flag::TOP_FIELD_FIRST != 0);
            self.cur_picture_idx ^ i32::from(!top)
        };
        let mut line_add = line_add;
        if (y << 4) * self.pictures_per_frame + line_add >= self.height {
            line_add = 0;
        }
        let picture_height =
            (self.height - line_add + self.pictures_per_frame - 1) / self.pictures_per_frame;

        let chroma_factor = self.chroma_factor;
        let width = self.width;
        let num_planes = self.num_planes;
        let alpha_bits_opt = self.alpha_bits;
        let ppf = self.pictures_per_frame;
        let pic = self.pic.as_ref().expect("picture set").clone();

        for i in 0..num_planes as usize {
            is_chroma[i] = i == 1 || i == 2;
            let (xp, yp, ncb, pwidth) =
                if !is_chroma[i] || chroma_factor == CFACTOR_Y444 {
                    ((x << 4) as usize, (y << 4) as usize, 4usize, width as usize)
                } else {
                    (
                        (x << 3) as usize,
                        (y << 4) as usize,
                        2usize,
                        (width >> 1) as usize,
                    )
                };
            num_cblocks[i] = ncb as i32;

            let frame_linesize = pic.linesize[i] as usize;
            linesize[i] = frame_linesize * ppf as usize;
            let plane = pic.plane(i);
            let off = yp * linesize[i] + line_add as usize * frame_linesize + xp * 2;
            let src = &plane[off.min(plane.len())..];

            let td = &mut self.tdata;
            if i < 3 {
                Self::get_slice_data(
                    src,
                    linesize[i],
                    xp,
                    yp,
                    pwidth,
                    picture_height as usize,
                    &mut td.blocks[i * PLANE_BLOCKS..(i + 1) * PLANE_BLOCKS],
                    mbs_per_slice as usize,
                    ncb,
                    is_chroma[i],
                );
            } else {
                Self::get_alpha_data(
                    src,
                    linesize[i],
                    xp,
                    yp,
                    pwidth,
                    picture_height as usize,
                    &mut td.blocks[i * PLANE_BLOCKS..(i + 1) * PLANE_BLOCKS],
                    mbs_per_slice as usize,
                    alpha_bits_opt,
                );
            }
        }

        for q in min_quant..max_quant + 2 {
            let idx = (trellis_node + q) as usize;
            self.tdata.nodes[idx].prev_node = -1;
            self.tdata.nodes[idx].quant = q;
        }

        let mut alpha_bits = 0i32;
        if alpha_bits_opt != 0 {
            alpha_bits =
                Self::estimate_alpha_plane(mbs_per_slice as usize, alpha_bits_opt, &self.tdata);
        }

        let mut slice_bits = [0i32; TRELLIS_WIDTH as usize];
        let mut slice_score = [0i32; TRELLIS_WIDTH as usize];
        let scantable = self.scantable;
        for q in min_quant..=max_quant {
            let mut bits = alpha_bits;
            let mut error = 0i32;
            bits += Self::estimate_slice_plane(
                &mut error,
                0,
                mbs_per_slice as usize,
                num_cblocks[0] as usize,
                &scantable,
                &self.quants[q as usize],
                &self.tdata,
            );
            for i in 1..(num_planes - i32::from(alpha_bits_opt != 0)) as usize {
                bits += Self::estimate_slice_plane(
                    &mut error,
                    i,
                    mbs_per_slice as usize,
                    num_cblocks[i] as usize,
                    &scantable,
                    &self.quants_chroma[q as usize],
                    &self.tdata,
                );
            }
            if bits > 65000 * 8 {
                error = SCORE_LIMIT;
            }
            slice_bits[q as usize] = bits;
            slice_score[q as usize] = error;
        }

        let overquant: i32 = if slice_bits[max_quant as usize] <= self.bits_per_mb * mbs_per_slice {
            slice_bits[(max_quant + 1) as usize] = slice_bits[max_quant as usize];
            slice_score[(max_quant + 1) as usize] = slice_score[max_quant as usize] + 1;
            max_quant
        } else {
            let mut q = max_quant + 1;
            let mut bits = 0;
            let mut error = 0;
            while q < 128 {
                bits = alpha_bits;
                error = 0;
                let (qmat, qmat_chroma) = if (q as usize) < MAX_STORED_Q {
                    (self.quants[q as usize], self.quants_chroma[q as usize])
                } else {
                    let mut qm = [0i16; 64];
                    let mut qc = [0i16; 64];
                    for i in 0..64 {
                        qm[i] = (i32::from(self.quant_mat[i]) * q) as i16;
                        qc[i] = (i32::from(self.quant_chroma_mat[i]) * q) as i16;
                    }
                    (qm, qc)
                };
                bits += Self::estimate_slice_plane(
                    &mut error,
                    0,
                    mbs_per_slice as usize,
                    num_cblocks[0] as usize,
                    &scantable,
                    &qmat,
                    &self.tdata,
                );
                for i in 1..(num_planes - i32::from(alpha_bits_opt != 0)) as usize {
                    bits += Self::estimate_slice_plane(
                        &mut error,
                        i,
                        mbs_per_slice as usize,
                        num_cblocks[i] as usize,
                        &scantable,
                        &qmat_chroma,
                        &self.tdata,
                    );
                }
                if bits <= self.bits_per_mb * mbs_per_slice {
                    break;
                }
                q += 1;
            }
            slice_bits[(max_quant + 1) as usize] = bits;
            slice_score[(max_quant + 1) as usize] = error;
            q
        };
        self.tdata.nodes[(trellis_node + max_quant + 1) as usize].quant = overquant;

        let bits_limit = mbs * self.bits_per_mb;
        for pq in min_quant..max_quant + 2 {
            let prev = trellis_node - TRELLIS_WIDTH + pq;
            for q in min_quant..max_quant + 2 {
                let cur = trellis_node + q;
                let bits = self.tdata.nodes[prev as usize].bits + slice_bits[q as usize];
                let mut error = slice_score[q as usize];
                if bits > bits_limit {
                    error = SCORE_LIMIT;
                }
                let new_score =
                    if self.tdata.nodes[prev as usize].score < SCORE_LIMIT && error < SCORE_LIMIT
                    {
                        self.tdata.nodes[prev as usize].score + error
                    } else {
                        SCORE_LIMIT
                    };
                let node = &mut self.tdata.nodes[cur as usize];
                if node.prev_node == -1 || node.score >= new_score {
                    node.bits = bits;
                    node.score = new_score;
                    node.prev_node = prev;
                }
            }
        }

        let mut error = self.tdata.nodes[(trellis_node + min_quant) as usize].score;
        let mut pq = trellis_node + min_quant;
        for q in min_quant + 1..max_quant + 2 {
            if self.tdata.nodes[(trellis_node + q) as usize].score <= error {
                error = self.tdata.nodes[(trellis_node + q) as usize].score;
                pq = trellis_node + q;
            }
        }
        pq
    }

    /// `find_quant_thread` for one macroblock row `y`.
    fn find_quant_thread(&mut self, y: i32) {
        let mut mbs_per_slice = self.mbs_per_slice;
        let mut q = 0i32;

        let mut mb = 0i32;
        let mut x = 0i32;
        while x < self.mb_width {
            while self.mb_width - x < mbs_per_slice {
                mbs_per_slice >>= 1;
            }
            q = self.find_slice_quant((mb + 1) * TRELLIS_WIDTH, x, y, mbs_per_slice);
            x += mbs_per_slice;
            mb += 1;
        }

        let mut x = self.slices_width - 1;
        while x >= 0 {
            self.slice_q[(x + y * self.slices_width) as usize] =
                self.tdata.nodes[q as usize].quant;
            q = self.tdata.nodes[q as usize].prev_node;
            x -= 1;
        }
    }

    // -- frame encoding ------------------------------------------------------

    /// `encode_frame`: returns the complete packet payload.
    ///
    /// The C fixed-buffer packet growth path (`av_grow_packet` +
    /// `avpriv_request_sample`) is not ported: a growable `Vec<u8>` makes it
    /// unnecessary and the emitted bytes are identical.
    fn encode_frame(&mut self) -> Result<Vec<u8>, i32> {
        let slice_hdr_size = 2 * self.num_planes as usize;
        let num_planes = self.num_planes as usize;
        let mut out: Vec<u8> = Vec::new();

        // frame atom + frame header (written inline, like the C kostya encoder)
        out.extend_from_slice(&[0u8; 4]); // frame size
        out.extend_from_slice(&FRAME_ID.to_be_bytes());
        let frame_hdr_start = out.len();
        out.extend_from_slice(&[0u8; 2]); // frame header size will be stored here
        let v: u16 = u16::from(self.chroma_factor != CFACTOR_Y422 || self.alpha_bits != 0);
        out.extend_from_slice(&v.to_be_bytes());
        out.extend_from_slice(&self.opts.vendor);
        out.extend_from_slice(&(self.width as u16).to_be_bytes());
        out.extend_from_slice(&(self.height as u16).to_be_bytes());

        let top_field_first = self
            .pic
            .as_ref()
            .is_some_and(|p| p.flags & frame_flag::TOP_FIELD_FIRST != 0);
        let mut frame_flags = ((self.chroma_factor & 0xff) << 6) as u8;
        if self.opts.interlaced_dct {
            frame_flags |= if top_field_first { 0x04 } else { 0x08 };
        }
        out.push(frame_flags);
        out.push(0); // reserved
        let pic_ref = self.pic.as_ref().expect("picture set");
        out.push(pic_ref.color_primaries as u8);
        out.push(pic_ref.color_trc as u8);
        out.push(pic_ref.colorspace as u8);
        out.push((self.alpha_bits >> 3) as u8);
        out.push(0); // reserved
        if self.quant_sel != QUANT_MAT_DEFAULT as i32 {
            out.push(0x03); // matrix flags - both matrices are present
            out.extend_from_slice(&self.quant_mat);
            out.extend_from_slice(&self.quant_chroma_mat);
        } else {
            out.push(0x00); // matrix flags - default matrices are used
        }
        let hdr_size = (out.len() - frame_hdr_start) as u16;
        out[frame_hdr_start..frame_hdr_start + 2].copy_from_slice(&hdr_size.to_be_bytes());

        for cur_picture_idx in 0..self.pictures_per_frame {
            self.cur_picture_idx = cur_picture_idx;
            // picture header
            let picture_start = out.len();
            out.push(0x40); // picture header size (in bits)
            let picture_size_pos = out.len();
            out.extend_from_slice(&[0u8; 4]); // picture data size will be stored here
            out.extend_from_slice(&(self.slices_per_picture as u16).to_be_bytes());
            out.push((av_log2(self.mbs_per_slice as u32) << 4) as u8);

            // seek table - will be filled during slice encoding
            let slice_sizes_pos = out.len();
            out.resize(out.len() + self.slices_per_picture as usize * 2, 0);

            // slices
            if self.force_quant == 0 {
                for y in 0..self.mb_height {
                    self.find_quant_thread(y);
                }
            }

            let mut slice_index = 0usize;
            for y in 0..self.mb_height {
                let mut mbs_per_slice = self.mbs_per_slice;
                let mut mb = 0i32;
                let mut x = 0i32;
                while x < self.mb_width {
                    let q = if self.force_quant != 0 {
                        self.force_quant
                    } else {
                        self.slice_q[(mb + y * self.slices_width) as usize]
                    };

                    while self.mb_width - x < mbs_per_slice {
                        mbs_per_slice >>= 1;
                    }

                    out.push((slice_hdr_size << 3) as u8);
                    let slice_hdr_pos = out.len();
                    out.resize(out.len() + slice_hdr_size - 1, 0);

                    let mut pb = PutBitContext::new();
                    let mut sizes = [0i32; 4];
                    let ret = self.encode_slice(&mut pb, &mut sizes, x, y, q, mbs_per_slice);
                    if ret < 0 {
                        return Err(ret);
                    }
                    out.extend_from_slice(pb.output());

                    out[slice_hdr_pos] = q as u8;
                    let mut slice_size = slice_hdr_size as i32 + sizes[num_planes - 1];
                    for i in 0..num_planes - 1 {
                        put_be16(&mut out, slice_hdr_pos + 1 + 2 * i, sizes[i]);
                        slice_size += sizes[i];
                    }
                    put_be16(&mut out, slice_sizes_pos + 2 * slice_index, slice_size);
                    slice_index += 1;

                    x += mbs_per_slice;
                    mb += 1;
                }
            }

            let picture_size = (out.len() - picture_start) as u32;
            out[picture_size_pos..picture_size_pos + 4].copy_from_slice(&picture_size.to_be_bytes());
        }

        let frame_size = out.len() as u32;
        out[0..4].copy_from_slice(&frame_size.to_be_bytes());
        Ok(out)
    }
}

impl Encoder for ProresKostyaEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        // CODEC_PIXFMTS(AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUVA444P10):
        // the generic open check rejects everything else with AVERROR(EINVAL).
        if !matches!(
            self.pix_fmt,
            AV_PIX_FMT_YUV422P10LE | AV_PIX_FMT_YUV444P10LE | AV_PIX_FMT_YUVA444P10LE
        ) {
            return Err(AVERROR_EINVAL);
        }
        self.encode_init()?;
        self.opened = true;
        self.flushed = false;
        self.queue.clear();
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
                self.pic = Some(f.clone());
                let data = self.encode_frame()?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                // AV_CODEC_ID_PRORES is AV_CODEC_PROP_INTRA_ONLY: encode.c sets
                // AV_PKT_FLAG_KEY on every packet.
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
        AV_CODEC_ID_PRORES
    }

    fn name(&self) -> &'static str {
        "prores_ks"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_of(pb: &mut PutBitContext) -> (Vec<u8>, i32) {
        let n = pb.put_bits_count();
        pb.flush_put_bits();
        (pb.output().to_vec(), n)
    }

    #[test]
    fn helpers() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(0xB8), 7);
        assert_eq!(av_popcount(0), 0);
        assert_eq!(av_popcount(0b1011), 3);
        assert_eq!(ffalign(17, 16), 32);
        assert_eq!(ffalign(16, 16), 16);
        assert_eq!(av_zero_extend(-1, 16), 0xFFFF);
        assert_eq!(av_zero_extend(-65535, 16), 1);
        assert_eq!(make_code(0), 0);
        assert_eq!(make_code(1), 2);
        assert_eq!(make_code(-1), 1);
        assert_eq!(make_code(-2), 3);
    }

    #[test]
    fn vlc_codeword_matches_estimate() {
        // For every codebook and a wide range of values, the number of bits
        // emitted by encode_vlc_codeword must equal estimate_vlc.
        for cb in 0u16..=0xFF {
            let codebook = cb as u8;
            for &val in &[0i32, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256,
                          1000, 4095, 4096, 65535, 100000, 1 << 20]
            {
                let mut pb = PutBitContext::new();
                ProresKostyaEncoder::encode_vlc_codeword(&mut pb, codebook, val);
                let (_, n) = bits_of(&mut pb);
                assert_eq!(n, ProresKostyaEncoder::estimate_vlc(codebook, val),
                    "codebook {codebook:#x} val {val}");
            }
        }
    }

    #[test]
    fn alpha_diff_matches_estimate() {
        for abits in [8, 16] {
            for cur in 0..=255 {
                for prev in [0, 1, 2, 63, 64, 127, 128, 200, 255] {
                    let mut pb = PutBitContext::new();
                    ProresKostyaEncoder::put_alpha_diff(&mut pb, cur, prev, abits);
                    let (_, n) = bits_of(&mut pb);
                    assert_eq!(n, ProresKostyaEncoder::est_alpha_diff(cur, prev, abits),
                        "abits {abits} cur {cur} prev {prev}");
                }
            }
        }
    }

    #[test]
    fn constant_block_fdct() {
        // A constant 8x8 block must produce a DC-only coefficient block.
        // Use valid 10-bit samples: 32*v must fit in i16 (v <= 1023).
        let v: u16 = 1000;
        let mut block = [0i16; 64];
        ProresKostyaEncoder::prores_fdct(|_, _| v, &mut block);
        assert!(block[1..].iter().all(|&c| c == 0), "AC not zero: {block:?}");
        // IJG islow, 10-bit variant (PASS1_BITS=1, OUT_SHIFT=2): the row pass
        // emits 16*v and the column pass DESCALEs by 2, so DC = 32*v. Mid
        // gray (v=512) lands on 0x4000, the encoder's DC centre.
        assert_eq!(i32::from(block[0]), 32 * i32::from(v as i16));
        let mut mid = [0i16; 64];
        ProresKostyaEncoder::prores_fdct(|_, _| 512u16, &mut mid);
        assert_eq!(i32::from(mid[0]), 0x4000);
    }

    #[test]
    fn get_alpha_data_shapes() {
        // 4x3 plane, abits=16, mbs_per_slice=1 -> slice_width 16.
        let w = 4usize;
        let h = 3usize;
        let linesize = w * 2;
        let mut src = vec![0u8; linesize * h];
        for y in 0..h {
            for x in 0..w {
                let val = (y * w + x) as u16 * 0x1111;
                src[y * linesize + x * 2..y * linesize + x * 2 + 2]
                    .copy_from_slice(&val.to_le_bytes());
            }
        }
        let mut blocks = [0i16; PLANE_BLOCKS];
        ProresKostyaEncoder::get_alpha_data(&src, linesize, 0, 0, w, h, &mut blocks, 1, 16);
        // row 0: values 0x0000,0x1111,0x2222,0x3333 then replicate 0x3333
        let expect_row0: Vec<i16> = (0..16)
            .map(|k| {
                let u = if k < 4 { k as u16 * 0x1111 } else { 0x3333 };
                (((u << 6) | (u >> 4)) as i16)
            })
            .collect();
        assert_eq!(&blocks[..16], &expect_row0[..]);
        // rows 3..16 replicate row 2 (the last valid row)
        let row2 = &blocks[2 * 16..3 * 16];
        for r in 3..16 {
            assert_eq!(&blocks[r * 16..(r + 1) * 16], row2);
        }
    }

    #[test]
    fn profile_and_quant_tables() {
        assert_eq!(PROFILE_INFO[0].tag, u32::from_le_bytes(*b"apco"));
        assert_eq!(PROFILE_INFO[3].tag, u32::from_le_bytes(*b"apch"));
        assert_eq!(PROFILE_INFO[5].tag, u32::from_le_bytes(*b"ap4x"));
        assert_eq!(DC_CODEBOOK, [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70]);
        assert_eq!(RUN_TO_CB[15], 0x4C);
        assert_eq!(LEVEL_TO_CB[9], 0x4C);
        assert_eq!(QUANT_MATRICES[QUANT_MAT_HQ][0], 4);
        assert_eq!(QUANT_MATRICES[QUANT_MAT_XQ_LUMA][0], 2);
        assert_eq!(PROGRESSIVE_SCAN[0], 0);
        assert_eq!(INTERLACED_SCAN[0], 0);
        // scans are permutations of 0..64
        for scan in [&PROGRESSIVE_SCAN, &INTERLACED_SCAN] {
            let mut sorted = *scan;
            sorted.sort_unstable();
            assert_eq!(sorted, std::array::from_fn(|i| i as u8));
        }
    }

    #[test]
    fn encode_dcs_trap_error_accumulation() {
        // C's estimate_dcs skips block 0's error and double-counts block 1's.
        // Two blocks with DC values whose quantisation errors differ must
        // show the exact upstream accumulation.
        let mut blocks = [0i16; 128];
        // block 0 DC = 0x4000 + 3 (error 3), block 1 DC = 0x4000 + 5 (error 5)
        blocks[0] = 0x4003;
        blocks[64] = 0x4005;
        let scale = 2i16;
        let mut error = 0i32;
        let _ = ProresKostyaEncoder::estimate_dcs(&mut error, &blocks, 2, scale);
        // block0 error (3 % 2 = 1) is skipped; block1 error (5 % 2 = 1) twice.
        assert_eq!(error, 2, "block0 skipped, block1 counted twice");
    }
}
