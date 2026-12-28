//! Snow video encoder - literal port of `libavcodec/snowenc.c`
//! (FFmpeg release/9.1), together with the `snow.c` / `snow.h` /
//! `snowdata.h` support code and the motion-estimation core
//! (`motion_est.c` / `motion_est_template.c` / `me_cmp.c` /
//! `ituh263enc.c` / `ratecontrol.c`) that the encoder drives.
//!
//! # Coverage
//!
//! Every function of `snowenc.c` is ported under its C name:
//!
//! * `put_symbol`, `put_symbol2` - range-coder symbol encoders.
//! * `encode_q_branch`, `encode_q_branch2` - the recursive quadtree
//!   block decision / bitstream writer.
//! * `get_dc`, `get_block_bits`, `get_block_rd`, `get_4block_rd`,
//!   `check_block_intra`, `check_block_inter`, `check_4block_inter`,
//!   `iterative_me` - the iterative motion-estimation / RD loop.
//! * `encode_blocks`, `quantize`, `dequantize`, `decorrelate`,
//!   `correlate`, `encode_qlogs`, `encode_header`,
//!   `update_last_header_values`, `qscale2qlog`, `ratecontrol_1pass`,
//!   `calculate_visual_weight`, `encode_subband_c0run`,
//!   `encode_subband`, `pix_sum`, `pix_norm1`, `get_penalty_factor`,
//!   `get_encode_buffer`, `encode_init`, `encode_frame`, `encode_end`.
//!
//! The `snow.c` common code (`ff_snow_common_init`,
//! `ff_snow_common_init_after_header`, `ff_snow_alloc_blocks`,
//! `ff_snow_frames_prepare`, `ff_snow_reset_contexts`,
//! `ff_snow_common_end`, `set_blocks`, `pred_mv`, `same_block`,
//! `add_yblock`, `ff_snow_pred_block`, `mc_block`, `predict_plane`,
//! `emulated_edge_mc`, `init_qpel`) and the scalar H.264 quarter-pel /
//! half-pel / edge-emulation kernels are included because `snowenc.c`
//! has no standalone entry point without them.  The spatial DWT
//! (`ff_spatial_dwt` / `ff_spatial_idwt`) is reused from
//! [`crate::snow_dwt`].
//!
//! # Bit-exactness
//!
//! All integer arithmetic follows the C source: two's-complement
//! wrapping where C relies on `int`/`unsigned` conversion, arithmetic
//! shifts, and the exact `av_clip` / `mid_pred` / `av_log2` semantics.
//! The scalar H.264 quarter-pel and half-pel kernels are the C scalar
//! paths; no SIMD is used.  The reference oracle is the verbatim
//! release/9.1 C compiled with gcc `-O2 -fwrapv`.
//!
//! # Safe-Rust strategy (the crate forbids `unsafe`)
//!
//! The C code walks raw pointers whose `dst`/`src`/`ref` arguments alias
//! arbitrarily.  This port replaces pointers with element offsets into
//! flat slices/`Vec`s, exactly like the sibling `snowdec.rs` port:
//!
//! * The range coder is a local `RangeCoder` with C pointer semantics
//!   (a flat output `Vec<u8>` plus `bytestream_start`/`bytestream`/
//!   `bytestream_end` offsets) so the encoder's scratch-buffer commit
//!   (`memcpy(pbbak, p_buffer, p_len); s->c = pc; ...`) is reproduced
//!   literally.
//! * `SubBand.buf`/`ibuf` are element offsets into the flat
//!   `spatial_dwt_buffer` / `spatial_idwt_buffer`.
//! * Motion estimation addresses the edge-padded source/reference planes
//!   with `isize` byte offsets; negative MV deltas stay inside the
//!   padding, matching the C pointer arithmetic.
//!
//! # Documented limits
//!
//! * Threading, `avctx->debug` paths, PSNR side-data export and the
//!   `AV_CODEC_FLAG_RECON_FRAME` recon-frame copy are not modelled (the
//!   crate's `AVFrame`/`AVCodecContext` mirrors do not carry them).
//! * `memc_only` / `no_bitstream` are ported but only exercised by the
//!   oracle where noted.
//! * The `ff_rate_control_init` / `ff_rate_estimate_qscale` /
//!   `ff_write_pass1_stats` rate-control layer is reused from
//!   [`crate::ratecontrol`]; its floating-point predictor math is
//!   bit-identical to the C `float`/`double` path on x86-64.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::manual_div_ceil,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::wildcard_imports,
    clippy::float_cmp,
    clippy::excessive_precision,
    clippy::module_name_repetitions,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::unused_self,
    clippy::bool_to_int_with_if,
    clippy::let_and_return,
    clippy::needless_late_init,
    clippy::clone_on_copy,
    clippy::borrow_as_ptr,
    clippy::unnecessary_cast,
    clippy::unused_assignments,
    clippy::unused_mut,
    clippy::dead_code
)]

// ============================================================================
// Imports
// ============================================================================

use crate::h264qpel::{ff_h264qpel_init, H264QpelContext};
use crate::ituh263enc::ff_h263_get_mv_penalty;
use crate::mathtables::FF_SQUARE_TAB;
use crate::me_cmp::ff_me_cmp_init;
use crate::mpegvideo_enc::{
    ff_set_cmp, Avctx, MECmpContext, MeCmpFunc, MPVEncContext, MPVMainEncContext,
    MotionEstContext, MpegEncContext,
};
use crate::motion_est::{
    ff_epzs_motion_search, ff_get_mb_score, ff_me_init, ff_me_init_pic, ff_sqrt, AV_CODEC_FLAG_4MV, AV_CODEC_FLAG_QPEL, FF_CMP_BIT, FF_CMP_CHROMA, FF_CMP_DCT,
    FF_CMP_DCT264, FF_CMP_NSSE, FF_CMP_PSNR, FF_CMP_RD, FF_CMP_SAD, FF_CMP_SATD, FF_CMP_SSE,
    FF_CMP_W53, FF_CMP_W97, FF_LAMBDA_SHIFT, FF_ME_EPZS, FF_ME_ZERO, FF_ME_XONE,
    FF_MPV_FLAG_MV0, FLAG_CHROMA, FLAG_DIRECT, FLAG_QPEL, MAX_DMV, MAX_MV, MAX_SAB_SIZE,
    ME_MAP_MV_BITS, ME_MAP_SHIFT, ME_MAP_SIZE,
};
use rustmpeg_codec_core::videodsp::ff_videodsp_init;
use crate::ratecontrol::{
    ff_rate_control_init, ff_rate_control_uninit, ff_rate_estimate_qscale,
    ff_write_pass1_stats,
};
use crate::snow_dwt::{
    ff_spatial_dwt, ff_spatial_idwt, ff_w53_32_c, ff_w97_32_c, w53_8_c, w53_16_c, w97_8_c,
    w97_16_c,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SNOW;
use rustmpeg_codec_core::hpeldsp::{ff_hpeldsp_init, HpelDSPContext};
use rustmpeg_codec_core::mpegvideoencdsp::{ff_mpegvideoencdsp_init, MpegvideoEncDSPContext};
use rustmpeg_codec_core::qpeldsp::{ff_qpeldsp_init, QpelDSPContext, QpelMcFunc};
use rustmpeg_codec_core::videodsp::{emulated_edge_mc_8, VideoDSPContext};
use rustmpeg_util::frame_flag;
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV410P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AV_NOPTS_VALUE};

// ============================================================================
// Constants (snow.h / snow_dwt.h / snowdata.h / avcodec.h / h263enc.h)
// ============================================================================

const FF_ME_ITER: i32 = 3; // snowenc.c local #define
const MAX_DECOMPOSITIONS: i32 = 8;
const MAX_PLANES: i32 = 4;
const MAX_REF_FRAMES: i32 = 8;
const QSHIFT: i32 = 5;
const QROOT: i32 = 1 << QSHIFT;
const LOSSLESS_QLOG: i32 = -128;
const FRAC_BITS: i32 = 4;
const LOG2_OBMC_MAX: i32 = 6;
const LOG2_MB_SIZE: i32 = 4;
const MB_SIZE: i32 = 1 << LOG2_MB_SIZE;
const HTAPS_MAX: i32 = 8;
const QBIAS_SHIFT: i32 = 3;
const QEXPSHIFT: i32 = 7 - FRAC_BITS + 8;
const ENCODER_EXTRA_BITS: i32 = 4;
const MID_STATE: u8 = 128;
const BLOCK_INTRA: u8 = 1;
const BLOCK_OPT: u8 = 2;
pub const DWT_97: i32 = 0;
pub const DWT_53: i32 = 1;
const EDGE_WIDTH: i32 = 16;
const EDGE_TOP: i32 = 1;
const EDGE_BOTTOM: i32 = 2;
const FF_QP2LAMBDA: i32 = 118;
const FF_LAMBDA_SCALE: i32 = 1 << FF_LAMBDA_SHIFT;
const FF_INPUT_BUFFER_MIN_SIZE: i32 = 16384;
const SNOW_MAX_PLANES: i32 = 4;
const ME_CACHE_SIZE: usize = 1024;
const MAX_DMV_I: i32 = 2 * MAX_MV;
const FMT_H263: i32 = 2;
const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_CODEC_FLAG_QSCALE: i32 = 1 << 1;
const AV_CODEC_FLAG_PASS1: i32 = 1 << 9;
const AV_CODEC_FLAG_PASS2: i32 = 1 << 10;
const AV_CODEC_FLAG_PSNR: i32 = 1 << 15;
const AV_CODEC_FLAG_RECON_FRAME: i32 = 1 << 6;
const AVERROR_EINVAL: i32 = -22;
const AVERROR_ENOMEM: i32 = -12;
const AVERROR_INVALIDDATA: i32 = -1094995529;
const INT_MAX: i32 = i32::MAX;
const INT_MIN: i32 = i32::MIN;

const W_AM: i32 = 3;
const W_AO: i32 = 0;
const W_AS: i32 = 1;
const W_BM: i32 = 1;
const W_BO: i32 = 8;
const W_BS: i32 = 4;
const W_CM: i32 = 1;
const W_CO: i32 = 0;
const W_CS: i32 = 0;
const W_DM: i32 = 3;
const W_DO: i32 = 4;
const W_DS: i32 = 3;

// ============================================================================
// Tables (snowdata.h)
// ============================================================================

const OBMC32: [u8; 1024] = [
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1,
    1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6,
    6, 5, 5, 5, 4, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 1, 2, 2, 3, 3, 4, 5,
    5, 6, 7, 7, 8, 8, 9, 10, 10, 9, 8, 8, 7, 7, 6, 5, 5, 4, 3, 3, 2, 2, 1, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 14, 13, 12, 11, 10, 9, 8, 7,
    7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17,
    17, 16, 15, 14, 13, 12, 11, 10, 8, 7, 6, 5, 4, 3, 2, 1, 1, 2, 3, 5, 6, 8, 9, 10,
    12, 13, 14, 16, 17, 19, 20, 21, 21, 20, 19, 17, 16, 14, 13, 12, 10, 9, 8, 6, 5, 3, 2, 1,
    1, 2, 4, 6, 7, 9, 11, 12, 14, 15, 17, 19, 20, 22, 24, 25, 25, 24, 22, 20, 19, 17, 15, 14,
    12, 11, 9, 7, 6, 4, 2, 1, 1, 3, 5, 7, 8, 10, 12, 14, 16, 18, 20, 22, 23, 25, 27, 29,
    29, 27, 25, 23, 22, 20, 18, 16, 14, 12, 10, 8, 7, 5, 3, 1, 1, 3, 5, 7, 10, 12, 14, 16,
    18, 20, 22, 24, 27, 29, 31, 33, 33, 31, 29, 27, 24, 22, 20, 18, 16, 14, 12, 10, 7, 5, 3, 1,
    1, 4, 6, 8, 11, 13, 15, 18, 20, 23, 25, 27, 30, 32, 34, 37, 37, 34, 32, 30, 27, 25, 23, 20,
    18, 15, 13, 11, 8, 6, 4, 1, 1, 4, 7, 9, 12, 14, 17, 20, 22, 25, 28, 30, 33, 35, 38, 41,
    41, 38, 35, 33, 30, 28, 25, 22, 20, 17, 14, 12, 9, 7, 4, 1, 1, 4, 7, 10, 13, 16, 19, 22,
    24, 27, 30, 33, 36, 39, 42, 45, 45, 42, 39, 36, 33, 30, 27, 24, 22, 19, 16, 13, 10, 7, 4, 1,
    2, 5, 8, 11, 14, 17, 20, 23, 27, 30, 33, 36, 39, 42, 45, 48, 48, 45, 42, 39, 36, 33, 30, 27,
    23, 20, 17, 14, 11, 8, 5, 2, 2, 5, 8, 12, 15, 19, 22, 25, 29, 32, 35, 39, 42, 46, 49, 52,
    52, 49, 46, 42, 39, 35, 32, 29, 25, 22, 19, 15, 12, 8, 5, 2, 2, 5, 9, 13, 16, 20, 24, 27,
    31, 34, 38, 42, 45, 49, 53, 56, 56, 53, 49, 45, 42, 38, 34, 31, 27, 24, 20, 16, 13, 9, 5, 2,
    2, 6, 10, 14, 17, 21, 25, 29, 33, 37, 41, 45, 48, 52, 56, 60, 60, 56, 52, 48, 45, 41, 37, 33,
    29, 25, 21, 17, 14, 10, 6, 2, 2, 6, 10, 14, 17, 21, 25, 29, 33, 37, 41, 45, 48, 52, 56, 60,
    60, 56, 52, 48, 45, 41, 37, 33, 29, 25, 21, 17, 14, 10, 6, 2, 2, 5, 9, 13, 16, 20, 24, 27,
    31, 34, 38, 42, 45, 49, 53, 56, 56, 53, 49, 45, 42, 38, 34, 31, 27, 24, 20, 16, 13, 9, 5, 2,
    2, 5, 8, 12, 15, 19, 22, 25, 29, 32, 35, 39, 42, 46, 49, 52, 52, 49, 46, 42, 39, 35, 32, 29,
    25, 22, 19, 15, 12, 8, 5, 2, 2, 5, 8, 11, 14, 17, 20, 23, 27, 30, 33, 36, 39, 42, 45, 48,
    48, 45, 42, 39, 36, 33, 30, 27, 23, 20, 17, 14, 11, 8, 5, 2, 1, 4, 7, 10, 13, 16, 19, 22,
    24, 27, 30, 33, 36, 39, 42, 45, 45, 42, 39, 36, 33, 30, 27, 24, 22, 19, 16, 13, 10, 7, 4, 1,
    1, 4, 7, 9, 12, 14, 17, 20, 22, 25, 28, 30, 33, 35, 38, 41, 41, 38, 35, 33, 30, 28, 25, 22,
    20, 17, 14, 12, 9, 7, 4, 1, 1, 4, 6, 8, 11, 13, 15, 18, 20, 23, 25, 27, 30, 32, 34, 37,
    37, 34, 32, 30, 27, 25, 23, 20, 18, 15, 13, 11, 8, 6, 4, 1, 1, 3, 5, 7, 10, 12, 14, 16,
    18, 20, 22, 24, 27, 29, 31, 33, 33, 31, 29, 27, 24, 22, 20, 18, 16, 14, 12, 10, 7, 5, 3, 1,
    1, 3, 5, 7, 8, 10, 12, 14, 16, 18, 20, 22, 23, 25, 27, 29, 29, 27, 25, 23, 22, 20, 18, 16,
    14, 12, 10, 8, 7, 5, 3, 1, 1, 2, 4, 6, 7, 9, 11, 12, 14, 15, 17, 19, 20, 22, 24, 25,
    25, 24, 22, 20, 19, 17, 15, 14, 12, 11, 9, 7, 6, 4, 2, 1, 1, 2, 3, 5, 6, 8, 9, 10,
    12, 13, 14, 16, 17, 19, 20, 21, 21, 20, 19, 17, 16, 14, 13, 12, 10, 9, 8, 6, 5, 3, 2, 1,
    1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 17, 16, 15, 14, 13, 12, 11, 10,
    8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14,
    14, 13, 12, 11, 10, 9, 8, 7, 7, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 2, 3, 3, 4, 5,
    5, 6, 7, 7, 8, 8, 9, 10, 10, 9, 8, 8, 7, 7, 6, 5, 5, 4, 3, 3, 2, 2, 1, 0,
    0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 5, 5, 5, 4, 4, 4, 3,
    3, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
    2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0,
];

const OBMC16: [u8; 256] = [
    0, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 2, 2, 1, 1, 0, 1, 2, 4, 5, 7, 8, 10, 11,
    11, 10, 8, 7, 5, 4, 2, 1, 1, 4, 6, 9, 11, 14, 16, 19, 19, 16, 14, 11, 9, 6, 4, 1,
    2, 5, 9, 12, 16, 19, 23, 26, 26, 23, 19, 16, 12, 9, 5, 2, 2, 7, 11, 16, 20, 25, 29, 34,
    34, 29, 25, 20, 16, 11, 7, 2, 3, 8, 14, 19, 25, 30, 36, 41, 41, 36, 30, 25, 19, 14, 8, 3,
    3, 10, 16, 23, 29, 36, 42, 49, 49, 42, 36, 29, 23, 16, 10, 3, 4, 11, 19, 26, 34, 41, 49, 56,
    56, 49, 41, 34, 26, 19, 11, 4, 4, 11, 19, 26, 34, 41, 49, 56, 56, 49, 41, 34, 26, 19, 11, 4,
    3, 10, 16, 23, 29, 36, 42, 49, 49, 42, 36, 29, 23, 16, 10, 3, 3, 8, 14, 19, 25, 30, 36, 41,
    41, 36, 30, 25, 19, 14, 8, 3, 2, 7, 11, 16, 20, 25, 29, 34, 34, 29, 25, 20, 16, 11, 7, 2,
    2, 5, 9, 12, 16, 19, 23, 26, 26, 23, 19, 16, 12, 9, 5, 2, 1, 4, 6, 9, 11, 14, 16, 19,
    19, 16, 14, 11, 9, 6, 4, 1, 1, 2, 4, 5, 7, 8, 10, 11, 11, 10, 8, 7, 5, 4, 2, 1,
    0, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 2, 2, 1, 1, 0,
];

const OBMC8: [u8; 64] = [
    1, 3, 5, 7, 7, 5, 3, 1, 3, 9, 15, 21, 21, 15, 9, 3,
    5, 15, 25, 35, 35, 25, 15, 5, 7, 21, 35, 49, 49, 35, 21, 7,
    7, 21, 35, 49, 49, 35, 21, 7, 5, 15, 25, 35, 35, 25, 15, 5,
    3, 9, 15, 21, 21, 15, 9, 3, 1, 3, 5, 7, 7, 5, 3, 1,
];

const OBMC4: [u8; 16] = [
    4, 12, 12, 4, 12, 36, 36, 12,
    12, 36, 36, 12, 4, 12, 12, 4,
];

const FF_QUANT3BA: [i8; 256] = [
    0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
];

const FF_QEXP: [u8; 32] = [
    128, 131, 134, 137, 140, 143, 146, 149, 152, 156, 159, 162, 166, 170, 173, 177,
    181, 185, 189, 193, 197, 202, 206, 211, 215, 220, 225, 230, 235, 240, 245, 251,
];

const OBMC_TAB: [&[u8]; 4] = [&OBMC32, &OBMC16, &OBMC8, &OBMC4];

// ============================================================================
// Local range coder (libavcodec/rangecoder.h + rangecoder.c)
// ============================================================================
//
// The crate's `rustmpeg_bitstream::RangeCoder` owns its output window and
// hides `bytestream`, so the encoder's scratch-buffer commit
// (`memcpy(pbbak, p_buffer, p_len); s->c = pc; s->c.bytestream = pbbak + p_len;`)
// cannot be expressed.  This local port keeps the C struct layout: a flat
// output `Vec<u8>` plus `bytestream_start` / `bytestream` / `bytestream_end`
// offsets.  All arithmetic is C `int` two's-complement wrapping.

#[derive(Clone)]
struct RangeCoder {
    low: i32,
    range: i32,
    outstanding_count: i32,
    outstanding_byte: i32,
    zero_state: [u8; 256],
    one_state: [u8; 256],
    bytestream_start: usize,
    bytestream: usize,
    bytestream_end: usize,
    buffer: Vec<u8>,
    overread: i32,
}

impl RangeCoder {
    fn new_encoder(buf: Vec<u8>) -> Self {
        let mut c = Self {
            low: 0,
            range: 0,
            outstanding_count: 0,
            outstanding_byte: 0,
            zero_state: [0; 256],
            one_state: [0; 256],
            bytestream_start: 0,
            bytestream: 0,
            bytestream_end: 0,
            buffer: Vec::new(),
            overread: 0,
        };
        c.init_range_encoder(buf);
        c
    }

    /// `ff_init_range_encoder`.
    fn init_range_encoder(&mut self, buf: Vec<u8>) {
        self.bytestream_start = 0;
        self.bytestream = 0;
        self.bytestream_end = buf.len();
        self.buffer = buf;
        self.low = 0;
        self.range = 0xFF00;
        self.outstanding_count = 0;
        self.outstanding_byte = -1;
        self.overread = 0;
    }

    /// `ff_init_range_encoder(c, buf, size)` with the *same* buffer (the
    /// scene-change / rate-control reset path).
    fn reset_encoder(&mut self) {
        self.bytestream_start = 0;
        self.bytestream = 0;
        self.low = 0;
        self.range = 0xFF00;
        self.outstanding_count = 0;
        self.outstanding_byte = -1;
        self.overread = 0;
    }

    /// Bytes written so far (`bytestream - bytestream_start`).
    #[must_use]
    fn written(&self) -> i32 {
        (self.bytestream - self.bytestream_start) as i32
    }

    /// Encoded output (`buf[0 .. bytestream]`).
    #[must_use]
    fn output(&self) -> &[u8] {
        &self.buffer[..self.bytestream.min(self.buffer.len())]
    }

    fn write_at(&mut self, pos: usize, b: u8) {
        if pos < self.buffer.len() {
            self.buffer[pos] = b;
        } else {
            if pos > self.buffer.len() {
                self.buffer.resize(pos, 0);
            }
            self.buffer.push(b);
        }
    }

    /// `renorm_encoder`.
    fn renorm_encoder(&mut self) {
        if self.low.wrapping_sub(0xFF01) as u32 >= 0xFF {
            let mask = self.low.wrapping_sub(0xFF01) >> 31; // 0 or -1
            let byte = self.outstanding_byte.wrapping_add(1).wrapping_add(mask) as u8;
            self.write_at(self.bytestream, byte);
            if self.outstanding_byte >= 0 {
                self.bytestream += 1;
            }
            while self.outstanding_count > 0 {
                self.write_at(self.bytestream, mask as u8);
                self.bytestream += 1;
                self.outstanding_count -= 1;
            }
            self.outstanding_byte = self.low >> 8;
        } else {
            self.outstanding_count += 1;
        }
        self.low = (self.low & 0xFF) << 8;
        self.range = self.range.wrapping_shl(8);
    }

    /// `get_rac_count`.
    #[must_use]
    fn get_rac_count(&self) -> i32 {
        let mut x = (self.bytestream - self.bytestream_start) as i32 + self.outstanding_count;
        if self.outstanding_byte >= 0 {
            x += 1;
        }
        8 * x - av_log2_u32(self.range as u32)
    }

    /// `put_rac`.
    fn put_rac(&mut self, state: &mut u8, bit: i32) {
        let range1 = self.range.wrapping_mul(*state as i32) >> 8;
        if bit == 0 {
            self.range = self.range.wrapping_sub(range1);
            *state = self.zero_state[*state as usize];
        } else {
            self.low = self.low.wrapping_add(self.range.wrapping_sub(range1));
            self.range = range1;
            *state = self.one_state[*state as usize];
        }
        if self.range < 0x100 {
            self.renorm_encoder();
        }
    }

    /// `ff_build_rac_states`.
    fn build_rac_states(&mut self, factor: i32, max_p: i32) {
        let one: i64 = 1 << 32;
        let mut p: i64;
        let mut last_p8: i32;
        self.zero_state = [0; 256];
        self.one_state = [0; 256];
        last_p8 = 0;
        p = one / 2;
        for _ in 0..128 {
            let mut p8 = ((256 * p + one / 2) >> 32) as i32;
            if p8 <= last_p8 {
                p8 = last_p8 + 1;
            }
            if last_p8 != 0 && last_p8 < 256 && p8 <= max_p {
                self.one_state[last_p8 as usize] = p8 as u8;
            }
            p += ((one - p) * factor as i64 + one / 2) >> 32;
            last_p8 = p8;
        }
        for i in 256i32.wrapping_sub(max_p)..=max_p {
            if !(0..256).contains(&i) {
                continue;
            }
            if self.one_state[i as usize] != 0 {
                continue;
            }
            p = (i as i64 * one + 128) >> 8;
            p += ((one - p) * factor as i64 + one / 2) >> 32;
            let mut p8 = ((256 * p + one / 2) >> 32) as i32;
            if p8 <= i {
                p8 = i + 1;
            }
            if p8 > max_p {
                p8 = max_p;
            }
            self.one_state[i as usize] = p8 as u8;
        }
        for i in 1..255 {
            let j = 256 - i;
            if !(0..256).contains(&j) {
                continue;
            }
            self.zero_state[i as usize] = (256 - self.one_state[j as usize] as i32) as u8;
        }
    }

    /// `ff_rac_terminate`; returns the number of bytes written.
    fn rac_terminate(&mut self, version: i32) -> i32 {
        if version == 1 {
            let mut state = 129u8;
            self.put_rac(&mut state, 0);
        }
        self.range = 0xFF;
        self.low = self.low.wrapping_add(0xFF);
        self.renorm_encoder();
        self.range = 0xFF;
        self.renorm_encoder();
        self.written()
    }

    /// `pc = s->c; pc.bytestream_start = pc.bytestream = p_buffer;` — a
    /// copy of the coder state writing into a fresh `size`-byte scratch
    /// buffer (the C stack `p_buffer[1024]` / `i_buffer[1024]`).
    fn scratch(&self, size: usize) -> Self {
        Self {
            low: self.low,
            range: self.range,
            outstanding_count: self.outstanding_count,
            outstanding_byte: self.outstanding_byte,
            zero_state: self.zero_state,
            one_state: self.one_state,
            bytestream_start: 0,
            bytestream: 0,
            bytestream_end: self.bytestream_end,
            buffer: vec![0u8; size],
            overread: self.overread,
        }
    }

    /// Commit a scratch coder: the C
    /// `memcpy(pbbak, p_buffer, p_len); s->c = pc; s->c.bytestream_start =
    /// pbbak_start; s->c.bytestream = pbbak + p_len;` sequence.  Only the
    /// coder state is copied from `scratch`; the output buffer stays the
    /// original packet buffer.
    fn commit(&mut self, scratch: &Self, pbbak: usize, pbbak_start: usize, p_len: usize) {
        self.buffer[pbbak..pbbak + p_len].copy_from_slice(&scratch.buffer[..p_len]);
        self.low = scratch.low;
        self.range = scratch.range;
        self.outstanding_count = scratch.outstanding_count;
        self.outstanding_byte = scratch.outstanding_byte;
        self.zero_state = scratch.zero_state;
        self.one_state = scratch.one_state;
        self.bytestream_end = scratch.bytestream_end;
        self.bytestream_start = pbbak_start;
        self.bytestream = pbbak + p_len;
    }
}

/// `av_log2` for the range coder (floor of log2, 0 for 0).
#[inline]
fn av_log2_u32(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

// __PART3B__

// ============================================================================
// put_symbol / put_symbol2 (snowenc.c)
// ============================================================================

#[inline]
fn put_symbol(c: &mut RangeCoder, state: &mut [u8], v: i32, is_signed: bool) {
    if v != 0 {
        let a = v.abs();
        let e = av_log2_u32(a as u32);
        let el = e.min(10);
        let mut i;
        put_rac(c, &mut state[0], 0);
        i = 0;
        while i < el {
            put_rac(c, &mut state[1 + i as usize], 1); //1..10
            i += 1;
        }
        while i < e {
            put_rac(c, &mut state[1 + 9], 1); //1..10
            i += 1;
        }
        put_rac(c, &mut state[1 + i.min(9) as usize], 0);
        i = e - 1;
        while i >= el {
            put_rac(c, &mut state[22 + 9], (a >> i) & 1); //22..31
            i -= 1;
        }
        while i >= 0 {
            put_rac(c, &mut state[22 + i as usize], (a >> i) & 1); //22..31
            i -= 1;
        }
        if is_signed {
            put_rac(c, &mut state[11 + el as usize], i32::from(v < 0)); //11..21
        }
    } else {
        put_rac(c, &mut state[0], 1);
    }
}

#[inline]
fn put_symbol2(c: &mut RangeCoder, state: &mut [u8], v: i32, log2: i32) {
    let mut r = if log2 >= 0 { 1 << log2 } else { 1 };
    let mut log2 = log2;
    let mut v = v;
    while v >= r {
        put_rac(c, &mut state[(4 + log2) as usize], 1);
        v -= r;
        log2 += 1;
        if log2 > 0 {
            r += r;
        }
    }
    put_rac(c, &mut state[(4 + log2) as usize], 0);
    let mut i = log2 - 1;
    while i >= 0 {
        put_rac(c, &mut state[31 - i as usize], (v >> i) & 1);
        i -= 1;
    }
}

#[inline]
fn put_rac(c: &mut RangeCoder, state: &mut u8, bit: i32) {
    c.put_rac(state, bit);
}

// ============================================================================
// Structures (snow.h)
// ============================================================================

/// `x_and_coeff` (snow.h).  The encoder never reads `x_coeff`; the field is
/// kept so `common_init_after_header` mirrors the C allocation.
#[derive(Clone, Copy, Default)]
struct XAndCoeff {
    x: i16,
    coeff: u16,
}

/// `SubBand` (snow.h).  `buf_off` / `ibuf_off` are element offsets into
/// `SnowContext::spatial_dwt_buffer` / `spatial_idwt_buffer` (C keeps raw
/// pointers).  `parent` is the flat `plane.band` index of the parent band
/// (`level-1`, same orientation) or `None`.
#[derive(Clone)]
struct SubBand {
    level: i32,
    stride: i32,
    width: i32,
    height: i32,
    qlog: i32,
    buf_off: i32,
    ibuf_off: i32,
    buf_x_offset: i32,
    buf_y_offset: i32,
    stride_line: i32,
    x_coeff: Vec<XAndCoeff>,
    parent: Option<usize>,
    state: Vec<u8>,
}

impl Default for SubBand {
    fn default() -> Self {
        Self {
            level: 0,
            stride: 0,
            width: 0,
            height: 0,
            qlog: 0,
            buf_off: 0,
            ibuf_off: 0,
            buf_x_offset: 0,
            buf_y_offset: 0,
            stride_line: 0,
            x_coeff: Vec::new(),
            parent: None,
            state: vec![0u8; 34 * 32],
        }
    }
}

/// `Plane` (snow.h).  `band` is flattened `[level * 4 + orientation]`.
#[derive(Clone)]
struct Plane {
    width: i32,
    height: i32,
    band: Vec<SubBand>,
    htaps: i32,
    hcoeff: [i8; 4],
    diag_mc: i32,
    fast_mc: i32,
    last_htaps: i32,
    last_hcoeff: [i8; 4],
    last_diag_mc: i32,
}

impl Default for Plane {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            band: (0..(MAX_DECOMPOSITIONS * 4) as usize)
                .map(|_| SubBand::default())
                .collect(),
            htaps: 0,
            hcoeff: [0; 4],
            diag_mc: 0,
            fast_mc: 0,
            last_htaps: 0,
            last_hcoeff: [0; 4],
            last_diag_mc: 0,
        }
    }
}

/// `BlockNode` (snow.h).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct BlockNode {
    mx: i16,
    my: i16,
    ref_: u8,
    color: [u8; 3],
    type_: u8,
    level: u8,
}

/// `null_block` (snow.h).
fn null_block() -> BlockNode {
    BlockNode {
        mx: 0,
        my: 0,
        ref_: 0,
        color: [128, 128, 128],
        type_: 0,
        level: 0,
    }
}

/// `same_block` (snow.h).
fn same_block(a: &BlockNode, b: &BlockNode) -> bool {
    if (a.type_ & BLOCK_INTRA) != 0 && (b.type_ & BLOCK_INTRA) != 0 {
        let d = (a.color[0] as i32 - b.color[0] as i32)
            | (a.color[1] as i32 - b.color[1] as i32)
            | (a.color[2] as i32 - b.color[2] as i32);
        d == 0
    } else {
        let d = (a.mx as i32 - b.mx as i32)
            | (a.my as i32 - b.my as i32)
            | (a.ref_ as i32 - b.ref_ as i32)
            | (((a.type_ ^ b.type_) & BLOCK_INTRA) as i32);
        d == 0
    }
}

/// Internal reference frame (C: `AVFrame *` with 3 planes).  The planes are
/// edge-padded; `data_off[i]` is the picture-origin byte offset inside
/// `data[i]` (C's `data[i]` after the `get_encode_buffer` shift).
#[derive(Clone, Default)]
struct SnowFrame {
    data: [Vec<u8>; 3],
    data_off: [usize; 3],
    linesize: [i32; 3],
    format: i32,
    key: bool,
    pict_type: i32,
    pts: i64,
    quality: i32,
    width: i32,
    height: i32,
}

impl SnowFrame {
    fn has_data(&self) -> bool {
        !self.data[0].is_empty()
    }
}

// __PART3C__

/// `SnowContext` (snow.h) — the common context shared by the encoder and
/// decoder.  All C pointer fields are element offsets into flat buffers.
#[derive(Clone)]
struct SnowContext {
    avctx: Avctx,
    c: RangeCoder,
    hdsp: HpelDSPContext,
    vdsp: VideoDSPContext,
    h264qpel: H264QpelContext,
    /// The `put_snow_qpel_pixels_tab[3]` row of the C union (the snow 2x2
    /// qpel kernels); rows 0..2 alias `h264qpel`.
    snow_qpel2: [QpelMcFunc; 16],
    input_picture: SnowFrame,
    current_picture: SnowFrame,
    last_picture: Vec<Option<SnowFrame>>,
    header_state: [u8; 32],
    block_state: Vec<u8>,
    keyframe: i32,
    always_reset: i32,
    version: i32,
    spatial_decomposition_type: i32,
    last_spatial_decomposition_type: i32,
    temporal_decomposition_type: i32,
    spatial_decomposition_count: i32,
    last_spatial_decomposition_count: i32,
    temporal_decomposition_count: i32,
    max_ref_frames: i32,
    ref_frames: i32,
    ref_mvs: Vec<Option<Vec<[i16; 2]>>>,
    ref_scores: Vec<Option<Vec<u32>>>,
    spatial_dwt_buffer: Vec<i32>,
    temp_dwt_buffer: Vec<i32>,
    spatial_idwt_buffer: Vec<i16>,
    temp_idwt_buffer: Vec<i16>,
    run_buffer: Vec<i32>,
    colorspace_type: i32,
    chroma_h_shift: i32,
    chroma_v_shift: i32,
    spatial_scalability: i32,
    qlog: i32,
    last_qlog: i32,
    mv_scale: i32,
    last_mv_scale: i32,
    qbias: i32,
    last_qbias: i32,
    b_width: i32,
    b_height: i32,
    block_max_depth: i32,
    last_block_max_depth: i32,
    nb_planes: i32,
    plane: Vec<Plane>,
    block: Vec<BlockNode>,
    scratchbuf: Vec<u8>,
    width: i32,
    height: i32,
    pix_fmt: i32,
    scale_mv_ref: [[i32; MAX_REF_FRAMES as usize]; MAX_REF_FRAMES as usize],
}

impl SnowContext {
    fn new() -> Self {
        let mut scale_mv_ref = [[0i32; MAX_REF_FRAMES as usize]; MAX_REF_FRAMES as usize];
        for i in 0..MAX_REF_FRAMES as usize {
            for j in 0..MAX_REF_FRAMES as usize {
                scale_mv_ref[i][j] = 256 * (i as i32 + 1) / (j as i32 + 1);
            }
        }
        Self {
            avctx: Avctx::default(),
            c: RangeCoder::new_encoder(Vec::new()),
            hdsp: HpelDSPContext::default(),
            vdsp: VideoDSPContext::default(),
            h264qpel: H264QpelContext::default(),
            snow_qpel2: [put_snow_qpel2_mc00_8_c; 16],
            input_picture: SnowFrame::default(),
            current_picture: SnowFrame::default(),
            last_picture: (0..MAX_REF_FRAMES as usize).map(|_| None).collect(),
            header_state: [0; 32],
            block_state: vec![0u8; 128 + 32 * 128],
            keyframe: 0,
            always_reset: 0,
            version: 0,
            spatial_decomposition_type: 0,
            last_spatial_decomposition_type: 0,
            temporal_decomposition_type: 0,
            spatial_decomposition_count: 1,
            last_spatial_decomposition_count: 0,
            temporal_decomposition_count: 0,
            max_ref_frames: 1,
            ref_frames: 0,
            ref_mvs: (0..MAX_REF_FRAMES as usize).map(|_| None).collect(),
            ref_scores: (0..MAX_REF_FRAMES as usize).map(|_| None).collect(),
            spatial_dwt_buffer: Vec::new(),
            temp_dwt_buffer: Vec::new(),
            spatial_idwt_buffer: Vec::new(),
            temp_idwt_buffer: Vec::new(),
            run_buffer: Vec::new(),
            colorspace_type: 0,
            chroma_h_shift: 0,
            chroma_v_shift: 0,
            spatial_scalability: 0,
            qlog: 0,
            last_qlog: 0,
            mv_scale: 0,
            last_mv_scale: 0,
            qbias: 0,
            last_qbias: 0,
            b_width: 0,
            b_height: 0,
            block_max_depth: 0,
            last_block_max_depth: 0,
            nb_planes: 0,
            plane: (0..MAX_PLANES as usize).map(|_| Plane::default()).collect(),
            block: Vec::new(),
            scratchbuf: Vec::new(),
            width: 0,
            height: 0,
            pix_fmt: AV_PIX_FMT_YUV420P,
            scale_mv_ref,
        }
    }
}

/// `SnowEncContext` (snowenc.c).
struct SnowEncContext {
    com: SnowContext,
    qdsp: QpelDSPContext,
    mpvencdsp: MpegvideoEncDSPContext,
    lambda: i32,
    lambda2: i32,
    pass1_rc: i32,
    pred: i32,
    memc_only: i32,
    no_bitstream: i32,
    intra_penalty: i32,
    motion_est: i32,
    iterative_dia_size: i32,
    scenechange_threshold: i32,
    mecc: MECmpContext,
    m: MPVMainEncContext,
    cur_pic: std::rc::Rc<std::cell::RefCell<crate::mpegvideo_enc::MPVPicture>>,
    last_pic: std::rc::Rc<std::cell::RefCell<crate::mpegvideo_enc::MPVPicture>>,
    me_cache: [u32; ME_CACHE_SIZE],
    me_cache_generation: u32,
    encoding_error: [u64; SNOW_MAX_PLANES as usize],
    emu_edge_buffer: Vec<u8>,
    obmc_scratchpad: Vec<i16>,
    // avctx mirrors not present in `Avctx`
    frame_num: i32,
    refs: i32,
    global_quality: i32,
    // edge-padded plane storage for ME (src / refs)
    me_src_buf: [Vec<u8>; 3],
    me_ref_buf: [Vec<u8>; 3],
    me_pad: i32,
}

impl SnowEncContext {
    fn new() -> Self {
        Self {
            com: SnowContext::new(),
            qdsp: QpelDSPContext::default(),
            mpvencdsp: MpegvideoEncDSPContext::default(),
            lambda: 0,
            lambda2: 0,
            pass1_rc: 0,
            pred: DWT_97,
            memc_only: 0,
            no_bitstream: 0,
            intra_penalty: 0,
            motion_est: FF_ME_EPZS,
            iterative_dia_size: 0,
            scenechange_threshold: 0,
            mecc: MECmpContext::default(),
            m: MPVMainEncContext::default(),
            cur_pic: std::rc::Rc::new(std::cell::RefCell::new(crate::mpegvideo_enc::MPVPicture::default())),
            last_pic: std::rc::Rc::new(std::cell::RefCell::new(crate::mpegvideo_enc::MPVPicture::default())),
            me_cache: [0; ME_CACHE_SIZE],
            me_cache_generation: 0,
            encoding_error: [0; SNOW_MAX_PLANES as usize],
            emu_edge_buffer: Vec::new(),
            obmc_scratchpad: vec![0i16; MB_SIZE as usize * MB_SIZE as usize * 12 * 2],
            frame_num: 0,
            refs: 1,
            global_quality: 0,
            me_src_buf: Default::default(),
            me_ref_buf: Default::default(),
            me_pad: 0,
        }
    }
}


// ============================================================================
// snow.c common helpers
// ============================================================================

#[inline]
fn avpriv_mirror(mut x: i32, w: i32) -> i32 {
    while x >= w {
        x = 2 * w - 1 - x;
    }
    while x < 0 {
        x = -x - 1;
    }
    x
}

#[inline]
fn av_log2(v: u32) -> i32 {
    av_log2_u32(v)
}

#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if c > b {
            if a > c { c } else { a }
        } else {
            b
        }
    } else if a > c {
        a
    } else if b > c {
        c
    } else {
        b
    }
}

#[inline]
fn clip_uint8(v: i32) -> u8 {
    if v & !0xFF != 0 {
        (!(v >> 31)) as u8
    } else {
        v as u8
    }
}

#[inline]
fn ffabs_i32(v: i32) -> i32 {
    v.abs()
}

#[inline]
fn ffmax_i32(a: i32, b: i32) -> i32 {
    a.max(b)
}

#[inline]
fn ffmin_i32(a: i32, b: i32) -> i32 {
    a.min(b)
}

/// `av_clip_uint8`.
#[inline]
fn av_clip_uint8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

/// `set_blocks` (snow.h).
#[allow(clippy::too_many_arguments)]
fn set_blocks(
    s: &mut SnowContext,
    level: i32,
    x: i32,
    y: i32,
    l: i32,
    cb: i32,
    cr: i32,
    mx: i32,
    my: i32,
    ref_: i32,
    type_: u8,
) {
    let w = s.b_width << s.block_max_depth;
    let rem_depth = s.block_max_depth - level;
    let index = ((x + y * w) << rem_depth) as usize;
    let block_w = 1 << rem_depth;
    let block_h = 1 << rem_depth;
    let block = BlockNode {
        mx: mx as i16,
        my: my as i16,
        ref_: ref_ as u8,
        color: [l as u8, cb as u8, cr as u8],
        type_,
        level: level as u8,
    };
    for j in 0..block_h {
        for i in 0..block_w {
            let idx = index + (i + j * w) as usize;
            if let Some(slot) = s.block.get_mut(idx) {
                *slot = block;
            }
        }
    }
}

/// `pred_mv` (snow.h).
fn pred_mv(
    s: &SnowContext,
    mx: &mut i32,
    my: &mut i32,
    ref_: i32,
    left: &BlockNode,
    top: &BlockNode,
    tr: &BlockNode,
) {
    if s.ref_frames == 1 {
        *mx = mid_pred(left.mx as i32, top.mx as i32, tr.mx as i32);
        *my = mid_pred(left.my as i32, top.my as i32, tr.my as i32);
    } else {
        let scale = s.scale_mv_ref[ref_ as usize];
        *mx = mid_pred(
            (left.mx as i32 * scale[left.ref_ as usize] + 128) >> 8,
            (top.mx as i32 * scale[top.ref_ as usize] + 128) >> 8,
            (tr.mx as i32 * scale[tr.ref_ as usize] + 128) >> 8,
        );
        *my = mid_pred(
            (left.my as i32 * scale[left.ref_ as usize] + 128) >> 8,
            (top.my as i32 * scale[top.ref_ as usize] + 128) >> 8,
            (tr.my as i32 * scale[tr.ref_ as usize] + 128) >> 8,
        );
    }
}

// ============================================================================
// mc_block (snow.c) — the Snow OBMC motion-compensation kernel
// ============================================================================

const MC_WEIGHT: [u8; 64] = [
    8, 7, 6, 5, 4, 3, 2, 1, 7, 7, 0, 0, 0, 0, 0, 1, 6, 0, 6, 0, 0, 0, 2, 0, 5, 0, 0, 5, 0, 3, 0, 0,
    4, 0, 0, 0, 4, 0, 0, 0, 3, 0, 0, 5, 0, 3, 0, 0, 2, 0, 6, 0, 0, 0, 2, 0, 1, 7, 0, 0, 0, 0, 0, 1,
];

const MC_BRANE: [u8; 256] = [
    0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x11, 0x12, 0x12, 0x12, 0x12, 0x12, 0x12, 0x12,
    0x04, 0x05, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x41, 0x15, 0x16, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x52,
    0x04, 0xcc, 0x05, 0xcc, 0xcc, 0xcc, 0x41, 0xcc, 0x15, 0xcc, 0x16, 0xcc, 0xcc, 0xcc, 0x52, 0xcc,
    0x04, 0xcc, 0xcc, 0x05, 0xcc, 0x41, 0xcc, 0xcc, 0x15, 0xcc, 0xcc, 0x16, 0xcc, 0x52, 0xcc, 0xcc,
    0x04, 0xcc, 0xcc, 0xcc, 0x41, 0xcc, 0xcc, 0xcc, 0x15, 0xcc, 0xcc, 0xcc, 0x16, 0xcc, 0xcc, 0xcc,
    0x04, 0xcc, 0xcc, 0x41, 0xcc, 0x05, 0xcc, 0xcc, 0x15, 0xcc, 0xcc, 0x52, 0xcc, 0x16, 0xcc, 0xcc,
    0x04, 0xcc, 0x41, 0xcc, 0xcc, 0xcc, 0x05, 0xcc, 0x15, 0xcc, 0x52, 0xcc, 0xcc, 0xcc, 0x16, 0xcc,
    0x04, 0x41, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x05, 0x15, 0x52, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x16,
    0x44, 0x45, 0x45, 0x45, 0x45, 0x45, 0x45, 0x45, 0x55, 0x56, 0x56, 0x56, 0x56, 0x56, 0x56, 0x56,
    0x48, 0x49, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x85, 0x59, 0x5a, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x96,
    0x48, 0xcc, 0x49, 0xcc, 0xcc, 0xcc, 0x85, 0xcc, 0x59, 0xcc, 0x5a, 0xcc, 0xcc, 0xcc, 0x96, 0xcc,
    0x48, 0xcc, 0xcc, 0x49, 0xcc, 0x85, 0xcc, 0xcc, 0x59, 0xcc, 0xcc, 0x5a, 0xcc, 0x96, 0xcc, 0xcc,
    0x48, 0xcc, 0xcc, 0xcc, 0x49, 0xcc, 0xcc, 0xcc, 0x59, 0xcc, 0xcc, 0xcc, 0x96, 0xcc, 0xcc, 0xcc,
    0x48, 0xcc, 0xcc, 0x85, 0xcc, 0x49, 0xcc, 0xcc, 0x59, 0xcc, 0xcc, 0x96, 0xcc, 0x5a, 0xcc, 0xcc,
    0x48, 0xcc, 0x85, 0xcc, 0xcc, 0xcc, 0x49, 0xcc, 0x59, 0xcc, 0x96, 0xcc, 0xcc, 0xcc, 0x5a, 0xcc,
    0x48, 0x85, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x49, 0x59, 0x96, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x5a,
];

const MC_NEEDS: [u8; 16] = [0, 1, 0, 0, 2, 4, 2, 0, 0, 1, 0, 0, 15, 0, 0, 0];

/// A half-pel source pointer: either into the frame `src` (with a byte
/// offset) or into one of the three `tmp2t` scratch rows.
#[derive(Clone, Copy)]
enum HpelPtr {
    Src(usize),
    T0(usize),
    T1(usize),
    T2(usize),
}

#[inline]
fn hpel_get(h: HpelPtr, src: &[u8], tmp2t: &[[u8; 2560]; 3], stride: usize, row: usize, col: usize) -> u8 {
    match h {
        HpelPtr::Src(off) => src[off + row * stride + col],
        HpelPtr::T0(off) => tmp2t[0][off + row * 64 + col],
        HpelPtr::T1(off) => tmp2t[1][off + row * 64 + col],
        HpelPtr::T2(off) => tmp2t[2][off + row * 64 + col],
    }
}

/// `mc_block` (snow.c).  `src` is the source plane slice; the C `src`
/// pointer arithmetic is reproduced with explicit byte offsets.
#[allow(clippy::too_many_arguments)]
fn mc_block(
    p: Option<&Plane>,
    dst: &mut [u8],
    src: &[u8],
    stride: i32,
    b_w: i32,
    b_h: i32,
    dx: i32,
    dy: i32,
) {
    let mut tmp_it = [0i16; 2560];
    let mut tmp2t = [[0u8; 2560]; 3];
    let r = (MC_BRANE[(dx + 16 * dy) as usize] & 15) as usize;
    let l = (MC_BRANE[(dx + 16 * dy) as usize] >> 4) as usize;
    let mut b = (MC_NEEDS[l] | MC_NEEDS[r]) as i32;
    if let Some(pp) = p {
        if pp.diag_mc == 0 {
            b = 15;
        }
    }
    let stride = stride.max(0) as usize;
    let bw = b_w.max(0) as usize;
    let bh = b_h.max(0) as usize;
    // Horizontal pass: rows 0..bh+HTAPS_MAX-1, columns x..x+7.
    if b & 5 != 0 {
        let mut tmp_i = 0usize;
        let mut tmp2 = 0usize;
        for y in 0..(bh + HTAPS_MAX as usize - 1) {
            for x in 0..bw {
                let base = y * stride + x;
                let a_1 = src[base + 0] as i32;
                let a0 = src[base + 1] as i32;
                let a1 = src[base + 2] as i32;
                let a2 = src[base + 3] as i32;
                let a3 = src[base + 4] as i32;
                let a4 = src[base + 5] as i32;
                let a5 = src[base + 6] as i32;
                let a6 = src[base + 7] as i32;
                let mut am;
                if p.is_none() || p.unwrap().fast_mc != 0 {
                    am = 20 * (a2 + a3) - 5 * (a1 + a4) + (a0 + a5);
                    tmp_it[tmp_i + x] = am as i16;
                    am = (am + 16) >> 5;
                } else {
                    let hc = &p.unwrap().hcoeff;
                    am = hc[0] as i32 * (a2 + a3)
                        + hc[1] as i32 * (a1 + a4)
                        + hc[2] as i32 * (a0 + a5)
                        + hc[3] as i32 * (a_1 + a6);
                    tmp_it[tmp_i + x] = am as i16;
                    am = (am + 32) >> 6;
                }
                if am & !255 != 0 {
                    am = !(am >> 31);
                }
                tmp2t[0][tmp2 + x] = am as u8;
            }
            tmp_i += 64;
            tmp2 += 64;
        }
    }
    // Vertical pass: src is now at original + (HTAPS_MAX/2 - 1) = +3.
    let src_v = HTAPS_MAX as usize / 2 - 1;
    if b & 2 != 0 {
        let mut tmp2 = 0usize;
        for y in 0..bh {
            for x in 0..(bw + 1) {
                let base = src_v + x + (0usize);
                let a_1 = src[base + (HTAPS_MAX as usize / 2 - 4) * stride + y * stride] as i32;
                let a0 = src[base + (HTAPS_MAX as usize / 2 - 3) * stride + y * stride] as i32;
                let a1 = src[base + (HTAPS_MAX as usize / 2 - 2) * stride + y * stride] as i32;
                let a2 = src[base + (HTAPS_MAX as usize / 2 - 1) * stride + y * stride] as i32;
                let a3 = src[base + (HTAPS_MAX as usize / 2 + 0) * stride + y * stride] as i32;
                let a4 = src[base + (HTAPS_MAX as usize / 2 + 1) * stride + y * stride] as i32;
                let a5 = src[base + (HTAPS_MAX as usize / 2 + 2) * stride + y * stride] as i32;
                let a6 = src[base + (HTAPS_MAX as usize / 2 + 3) * stride + y * stride] as i32;
                let am;
                if p.is_none() || p.unwrap().fast_mc != 0 {
                    am = (20 * (a2 + a3) - 5 * (a1 + a4) + (a0 + a5) + 16) >> 5;
                } else {
                    let hc = &p.unwrap().hcoeff;
                    am = (hc[0] as i32 * (a2 + a3)
                        + hc[1] as i32 * (a1 + a4)
                        + hc[2] as i32 * (a0 + a5)
                        + hc[3] as i32 * (a_1 + a6)
                        + 32)
                        >> 6;
                }
                let am = if am & !255 != 0 { !(am >> 31) } else { am };
                tmp2t[1][tmp2 + x] = am as u8;
            }
            tmp2 += 64;
        }
    }
    // Combined pass: src is now at original + 3 + 3*stride.
    if b & 4 != 0 {
        let mut tmp_i = 0usize;
        let mut tmp2 = 0usize;
        for y in 0..bh {
            for x in 0..bw {
                let a_1 = tmp_it[tmp_i + x + (HTAPS_MAX as usize / 2 - 4) * 64] as i32;
                let a0 = tmp_it[tmp_i + x + (HTAPS_MAX as usize / 2 - 3) * 64] as i32;
                let a1 = tmp_it[tmp_i + x + (HTAPS_MAX as usize / 2 - 2) * 64] as i32;
                let a2 = tmp_it[tmp_i + x + (HTAPS_MAX as usize / 2 - 1) * 64] as i32;
                let a3 = tmp_it[tmp_i + x + (HTAPS_MAX as usize / 2 + 0) * 64] as i32;
                let a4 = tmp_it[tmp_i + x + (HTAPS_MAX as usize / 2 + 1) * 64] as i32;
                let a5 = tmp_it[tmp_i + x + (HTAPS_MAX as usize / 2 + 2) * 64] as i32;
                let a6 = tmp_it[tmp_i + x + (HTAPS_MAX as usize / 2 + 3) * 64] as i32;
                let am;
                if p.is_none() || p.unwrap().fast_mc != 0 {
                    am = (20 * (a2 + a3) - 5 * (a1 + a4) + (a0 + a5) + 512) >> 10;
                } else {
                    let hc = &p.unwrap().hcoeff;
                    am = (hc[0] as i32 * (a2 + a3)
                        + hc[1] as i32 * (a1 + a4)
                        + hc[2] as i32 * (a0 + a5)
                        + hc[3] as i32 * (a_1 + a6)
                        + 2048)
                        >> 12;
                }
                let am = if am & !255 != 0 { !(am >> 31) } else { am };
                tmp2t[2][tmp2 + x] = am as u8;
            }
            tmp_i += 64;
            tmp2 += 64;
        }
    }
    // hpel[] setup.  src is at original + 3 + 3*stride.
    let src_f = 3 + 3 * stride;
    let mut hpel = [HpelPtr::Src(0); 11];
    hpel[0] = HpelPtr::Src(src_f);
    hpel[1] = HpelPtr::T0(64 * (HTAPS_MAX as usize / 2 - 1));
    hpel[2] = HpelPtr::Src(src_f + 1);
    hpel[4] = HpelPtr::T1(0);
    hpel[5] = HpelPtr::T2(0);
    hpel[6] = HpelPtr::T1(1);
    hpel[8] = HpelPtr::Src(src_f + stride);
    hpel[9] = HpelPtr::T0(64 * (HTAPS_MAX as usize / 2 - 1) + 64);
    hpel[10] = HpelPtr::Src(src_f + stride + 1);
    // MC_STRIDE(x) = needs[x] ? 64 : stride
    let mc_stride = |idx: usize| -> usize {
        if MC_NEEDS[idx] != 0 {
            64
        } else {
            stride
        }
    };
    if b == 15 {
        let dxy = dx / 8 + dy / 8 * 4;
        let h1 = hpel[dxy as usize];
        let h2 = hpel[dxy as usize + 1];
        let h3 = hpel[dxy as usize + 4];
        let h4 = hpel[dxy as usize + 5];
        let s1 = mc_stride(dxy as usize);
        let s2 = mc_stride(dxy as usize + 1);
        let s3 = mc_stride(dxy as usize + 4);
        let s4 = mc_stride(dxy as usize + 5);
        let dx = dx & 7;
        let dy = dy & 7;
        for y in 0..bh {
            for x in 0..bw {
                let v = ((8 - dx) * (8 - dy) * hpel_get(h1, src, &tmp2t, s1, y, x) as i32
                    + dx * (8 - dy) * hpel_get(h2, src, &tmp2t, s2, y, x) as i32
                    + (8 - dx) * dy * hpel_get(h3, src, &tmp2t, s3, y, x) as i32
                    + dx * dy * hpel_get(h4, src, &tmp2t, s4, y, x) as i32
                    + 32)
                    >> 6;
                dst[y * stride + x] = clip_uint8(v);
            }
        }
    } else {
        let h1 = hpel[l];
        let h2 = hpel[r];
        let s1 = mc_stride(l);
        let s2 = mc_stride(r);
        let a = MC_WEIGHT[((dx & 7) + 8 * (dy & 7)) as usize] as i32;
        let bb = 8 - a;
        for y in 0..bh {
            for x in 0..bw {
                let v = (a * hpel_get(h1, src, &tmp2t, s1, y, x) as i32
                    + bb * hpel_get(h2, src, &tmp2t, s2, y, x) as i32
                    + 4)
                    >> 3;
                dst[y * stride + x] = clip_uint8(v);
            }
        }
    }
}

// __PART4B__

// ============================================================================
// init_qpel / mc_block_hpel / hdsp override (snow.c)
// ============================================================================
//
// The C `mc_block_hpel{dx}{dy}{b_w}` wrappers call
// `mc_block(NULL, dst, src - 3 - 3*stride, stride, b_w, b_w, dx, dy)`.
// To keep the `fn(&mut [u8], &[u8], isize, i32)` callback shape we pass
// every hpel callback a source slice that starts **3 rows + 3 pixels
// before the block origin** (the C pointer the wrapper would compute).
// The Snow `mc_block_hpel` kernels use that slice directly; the plain
// hpeldsp kernels are wrapped to skip the prefix.

use rustmpeg_codec_core::hpeldsp::{
    put_pixels2_8_c, put_pixels2_xy2_8_c, put_pixels2_x2_8_c, put_pixels2_y2_8_c, put_pixels4_8_c,
    put_pixels4_xy2_8_c, put_pixels4_x2_8_c, put_pixels4_y2_8_c, put_pixels8_8_c, put_pixels16_8_c,
};

const HPEL_PREFIX: i32 = 3; // HTAPS_MAX/2 - 1

#[inline]
fn hpel_prefix(stride: isize) -> usize {
    (HPEL_PREFIX + HPEL_PREFIX * stride.max(0) as i32) as usize
}

macro_rules! snow_mca {
    ($name:ident, $dx:expr, $dy:expr, $bw:expr) => {
        fn $name(dst: &mut [u8], src: &[u8], stride: isize, _h: i32) {
            mc_block(None, dst, src, stride.max(0) as i32, $bw, $bw, $dx, $dy);
        }
    };
}

snow_mca!(mc_block_hpel80_16, 8, 0, 16);
snow_mca!(mc_block_hpel08_16, 0, 8, 16);
snow_mca!(mc_block_hpel88_16, 8, 8, 16);
snow_mca!(mc_block_hpel80_8, 8, 0, 8);
snow_mca!(mc_block_hpel08_8, 0, 8, 8);
snow_mca!(mc_block_hpel88_8, 8, 8, 8);

// Plain hpeldsp kernels wrapped to skip the 3+3*stride prefix.
macro_rules! wrap_hpel {
    ($name:ident, $std:ident) => {
        fn $name(dst: &mut [u8], src: &[u8], stride: isize, h: i32) {
            let p = hpel_prefix(stride);
            $std(dst, &src[p.min(src.len())..], stride, h);
        }
    };
}

wrap_hpel!(w_put_pixels16_8_c, put_pixels16_8_c);
wrap_hpel!(w_put_pixels8_8_c, put_pixels8_8_c);
wrap_hpel!(w_put_pixels4_8_c, put_pixels4_8_c);
wrap_hpel!(w_put_pixels2_8_c, put_pixels2_8_c);
wrap_hpel!(w_put_pixels4_x2_8_c, put_pixels4_x2_8_c);
wrap_hpel!(w_put_pixels4_y2_8_c, put_pixels4_y2_8_c);
wrap_hpel!(w_put_pixels4_xy2_8_c, put_pixels4_xy2_8_c);
wrap_hpel!(w_put_pixels2_x2_8_c, put_pixels2_x2_8_c);
wrap_hpel!(w_put_pixels2_y2_8_c, put_pixels2_y2_8_c);
wrap_hpel!(w_put_pixels2_xy2_8_c, put_pixels2_xy2_8_c);

// ============================================================================
// Snow 2x2 qpel kernels (snow.c `H264_QPEL(put_, snow, 2)`)
// ============================================================================
//
// `snow.c` instantiates `h264qpel_template.c` once more with `SNOW` defined
// and `BIT_DEPTH 8`, generating the 16 `put_snow_qpel2_mc{xy}_8_c` kernels
// from the three snow low-pass filters below.  They occupy the
// `put_snow_qpel_pixels_tab[3]` row of the C union (rows 0..2 alias the
// H.264 tables).  Only `b_w == 2` (YUV410P + 4MV chroma) reaches them.
//
// Safe-Rust convention (same as `crate::h264qpel`): `src` starts exactly
// 2 rows + 2 pixels before the block top-left, so the block sits at pixel
// index `base = 2*stride + 2`; the C caller's `src + 3 + 3*stride` maps to
// `src_off + 1 + stride` here.

#[inline]
fn snow_rd(src: &[u8], i: isize) -> i32 {
    src[i as usize] as i32
}

/// `put_snow_qpel2_h_lowpass_8`: 2 rows x 2 outputs, 6-tap horizontal.
fn snow_h_lowpass2(dst: &mut [u8], dst_stride: isize, src: &[u8], src_stride: isize, base_d: isize, base_s: isize) {
    for y in 0..2 {
        let s = base_s + y as isize * src_stride;
        let d = base_d + y as isize * dst_stride;
        for x in 0..2 {
            let v = if x == 0 {
                (snow_rd(src, s) + snow_rd(src, s + 1)) * 20
                    - (snow_rd(src, s - 1) + snow_rd(src, s + 2)) * 5
                    + (snow_rd(src, s - 2) + snow_rd(src, s + 3))
                    + 16
            } else {
                (snow_rd(src, s + 1) + snow_rd(src, s + 2)) * 20
                    - (snow_rd(src, s) + snow_rd(src, s + 3)) * 5
                    + (snow_rd(src, s - 1) + snow_rd(src, s + 4))
                    + 16
            };
            dst[(d + x) as usize] = clip_uint8(v >> 5);
        }
    }
}

/// `put_snow_qpel2_v_lowpass_8`: 2 columns x 2 outputs, 6-tap vertical.
fn snow_v_lowpass2(dst: &mut [u8], dst_stride: isize, src: &[u8], src_stride: isize, base_d: isize, base_s: isize) {
    for x in 0..2 {
        let s = base_s + x as isize;
        let d = base_d + x as isize;
        let src_b = snow_rd(src, s - 2 * src_stride);
        let src_a = snow_rd(src, s - src_stride);
        let src0 = snow_rd(src, s);
        let src1 = snow_rd(src, s + src_stride);
        let src2 = snow_rd(src, s + 2 * src_stride);
        let src3 = snow_rd(src, s + 3 * src_stride);
        let src4 = snow_rd(src, s + 4 * src_stride);
        dst[d as usize] = clip_uint8((src0 + src1) * 20 - (src_a + src2) * 5 + (src_b + src3) + 16 >> 5);
        dst[(d + dst_stride) as usize] =
            clip_uint8((src1 + src2) * 20 - (src0 + src3) * 5 + (src_a + src4) + 16 >> 5);
    }
}

/// `put_snow_qpel2_hv_lowpass_8`: combined 6-tap horizontal + vertical.
fn snow_hv_lowpass2(dst: &mut [u8], dst_stride: isize, src: &[u8], src_stride: isize, base_d: isize, base_s: isize) {
    let ts = 2isize; // tmpStride = SIZE*sizeof(pixel)
    let mut tmp = [0i16; 14]; // (h+5)*ts = 7*2
    // Horizontal pass: src -= 2*srcStride, then h+5 = 7 rows.
    for i in 0..7 {
        let s = base_s + (i - 2) as isize * src_stride;
        for x in 0..2 {
            let v = if x == 0 {
                (snow_rd(src, s) + snow_rd(src, s + 1)) * 20
                    - (snow_rd(src, s - 1) + snow_rd(src, s + 2)) * 5
                    + (snow_rd(src, s - 2) + snow_rd(src, s + 3))
            } else {
                (snow_rd(src, s + 1) + snow_rd(src, s + 2)) * 20
                    - (snow_rd(src, s) + snow_rd(src, s + 3)) * 5
                    + (snow_rd(src, s - 1) + snow_rd(src, s + 4))
            };
            tmp[(i * ts + x) as usize] = v as i16;
        }
    }
    // Vertical pass: tmp -= tmpStride*(h+5-2) -> row 2 == block row 0.
    for x in 0..2 {
        let d = base_d + x as isize;
        let t = |r: isize| -> i32 { i32::from(tmp[((2 + r) * ts + x) as usize]) };
        let tmp_b = t(-2);
        let tmp_a = t(-1);
        let tmp0 = t(0);
        let tmp1 = t(1);
        let tmp2 = t(2);
        let tmp3 = t(3);
        let tmp4 = t(4);
        dst[d as usize] = clip_uint8((tmp0 + tmp1) * 20 - (tmp_a + tmp2) * 5 + (tmp_b + tmp3) + 512 >> 10);
        dst[(d + dst_stride) as usize] =
            clip_uint8((tmp1 + tmp2) * 20 - (tmp0 + tmp3) * 5 + (tmp_a + tmp4) + 512 >> 10);
    }
}

/// `OPNAME_pixels2_l2`: `dst = (src1 + src2 + 1) >> 1` over a 2x2 block.
fn snow_l2(dst: &mut [u8], dst_stride: isize, src1: &[u8], ss1: isize, src2: &[u8], ss2: isize, base_d: isize, base1: isize, base2: isize) {
    for y in 0..2 {
        for x in 0..2 {
            let a = snow_rd(src1, base1 + y as isize * ss1 + x);
            let b = snow_rd(src2, base2 + y as isize * ss2 + x);
            dst[(base_d + y as isize * dst_stride + x) as usize] = ((a + b + 1) >> 1) as u8;
        }
    }
}

/// `copy_block2`: 7 rows x 2 bytes into `full` (stride 2).
fn snow_copy_block2(full: &mut [u8], src: &[u8], src_stride: isize, base_s: isize) {
    for i in 0..7 {
        for x in 0..2 {
            full[(i * 2 + x) as usize] = src[(base_s + i as isize * src_stride + x) as usize];
        }
    }
}

/// One `put_snow_qpel2_mc{xy}_8_c` kernel (`mc` = table slot 0..=15).
fn snow_qpel2_mc(mc: usize, dst: &mut [u8], src: &[u8], stride: isize) {
    let ss = stride;
    let base = 2 * ss + 2;
    let sp = 2isize; // half/full buffer stride (SIZE*sizeof(pixel))
    let full_mid = 4isize; // full + SIZE*2
    let mut half = [0u8; 4];
    let mut full = [0u8; 14];
    let mut half_h = [0u8; 4];
    let mut half_v = [0u8; 4];
    let mut half_hv = [0u8; 4];
    match mc {
        0 => {
            // H264_FPEL: put_pixels2(dst, src, stride, 2)
            for y in 0..2 {
                for x in 0..2 {
                    dst[(y * ss + x) as usize] = src[(base + y * ss + x) as usize];
                }
            }
        }
        1 => {
            snow_h_lowpass2(&mut half, sp, src, ss, 0, base);
            snow_l2(dst, ss, src, ss, &half, sp, 0, base, 0);
        }
        2 => {
            snow_h_lowpass2(dst, ss, src, ss, 0, base);
        }
        3 => {
            snow_h_lowpass2(&mut half, sp, src, ss, 0, base);
            snow_l2(dst, ss, src, ss, &half, sp, 0, base + 1, 0);
        }
        4 => {
            snow_copy_block2(&mut full, src, ss, base - 2 * ss);
            snow_v_lowpass2(&mut half, sp, &full, sp, 0, full_mid);
            snow_l2(dst, ss, &full, sp, &half, sp, 0, full_mid, 0);
        }
        5 => {
            snow_h_lowpass2(&mut half_h, sp, src, ss, 0, base);
            snow_copy_block2(&mut full, src, ss, base - 2 * ss);
            snow_v_lowpass2(&mut half_v, sp, &full, sp, 0, full_mid);
            snow_l2(dst, ss, &half_h, sp, &half_v, sp, 0, 0, 0);
        }
        6 => {
            snow_h_lowpass2(&mut half_h, sp, src, ss, 0, base);
            snow_hv_lowpass2(&mut half_hv, sp, src, ss, 0, base);
            snow_l2(dst, ss, &half_h, sp, &half_hv, sp, 0, 0, 0);
        }
        7 => {
            snow_h_lowpass2(&mut half_h, sp, src, ss, 0, base);
            snow_copy_block2(&mut full, src, ss, base - 2 * ss + 1);
            snow_v_lowpass2(&mut half_v, sp, &full, sp, 0, full_mid);
            snow_l2(dst, ss, &half_h, sp, &half_v, sp, 0, 0, 0);
        }
        8 => {
            snow_copy_block2(&mut full, src, ss, base - 2 * ss);
            snow_v_lowpass2(dst, ss, &full, sp, 0, full_mid);
        }
        9 => {
            snow_copy_block2(&mut full, src, ss, base - 2 * ss);
            snow_v_lowpass2(&mut half_v, sp, &full, sp, 0, full_mid);
            snow_hv_lowpass2(&mut half_hv, sp, src, ss, 0, base);
            snow_l2(dst, ss, &half_v, sp, &half_hv, sp, 0, 0, 0);
        }
        10 => {
            snow_hv_lowpass2(dst, ss, src, ss, 0, base);
        }
        11 => {
            snow_copy_block2(&mut full, src, ss, base - 2 * ss + 1);
            snow_v_lowpass2(&mut half_v, sp, &full, sp, 0, full_mid);
            snow_hv_lowpass2(&mut half_hv, sp, src, ss, 0, base);
            snow_l2(dst, ss, &half_v, sp, &half_hv, sp, 0, 0, 0);
        }
        12 => {
            snow_copy_block2(&mut full, src, ss, base - 2 * ss);
            snow_v_lowpass2(&mut half, sp, &full, sp, 0, full_mid);
            snow_l2(dst, ss, &full, sp, &half, sp, 0, full_mid + 2, 0);
        }
        13 => {
            snow_h_lowpass2(&mut half_h, sp, src, ss, 0, base + ss);
            snow_copy_block2(&mut full, src, ss, base - 2 * ss);
            snow_v_lowpass2(&mut half_v, sp, &full, sp, 0, full_mid);
            snow_l2(dst, ss, &half_h, sp, &half_v, sp, 0, 0, 0);
        }
        14 => {
            snow_h_lowpass2(&mut half_h, sp, src, ss, 0, base + ss);
            snow_hv_lowpass2(&mut half_hv, sp, src, ss, 0, base);
            snow_l2(dst, ss, &half_h, sp, &half_hv, sp, 0, 0, 0);
        }
        _ => {
            snow_h_lowpass2(&mut half_h, sp, src, ss, 0, base + ss);
            snow_copy_block2(&mut full, src, ss, base - 2 * ss + 1);
            snow_v_lowpass2(&mut half_v, sp, &full, sp, 0, full_mid);
            snow_l2(dst, ss, &half_h, sp, &half_v, sp, 0, 0, 0);
        }
    }
}

macro_rules! def_snow_qpel2 {
    ($name:ident, $mc:expr) => {
        fn $name(dst: &mut [u8], src: &[u8], stride: isize) {
            snow_qpel2_mc($mc, dst, src, stride);
        }
    };
}

def_snow_qpel2!(put_snow_qpel2_mc00_8_c, 0);
def_snow_qpel2!(put_snow_qpel2_mc10_8_c, 1);
def_snow_qpel2!(put_snow_qpel2_mc20_8_c, 2);
def_snow_qpel2!(put_snow_qpel2_mc30_8_c, 3);
def_snow_qpel2!(put_snow_qpel2_mc01_8_c, 4);
def_snow_qpel2!(put_snow_qpel2_mc11_8_c, 5);
def_snow_qpel2!(put_snow_qpel2_mc21_8_c, 6);
def_snow_qpel2!(put_snow_qpel2_mc31_8_c, 7);
def_snow_qpel2!(put_snow_qpel2_mc02_8_c, 8);
def_snow_qpel2!(put_snow_qpel2_mc12_8_c, 9);
def_snow_qpel2!(put_snow_qpel2_mc22_8_c, 10);
def_snow_qpel2!(put_snow_qpel2_mc32_8_c, 11);
def_snow_qpel2!(put_snow_qpel2_mc03_8_c, 12);
def_snow_qpel2!(put_snow_qpel2_mc13_8_c, 13);
def_snow_qpel2!(put_snow_qpel2_mc23_8_c, 14);
def_snow_qpel2!(put_snow_qpel2_mc33_8_c, 15);

/// `init_qpel` + the `mcfh` hdsp override (snow.c `ff_snow_common_init`).
fn init_qpel_hdsp(s: &mut SnowContext) {
    ff_h264qpel_init(&mut s.h264qpel, 8);
    s.snow_qpel2 = [
        put_snow_qpel2_mc00_8_c,
        put_snow_qpel2_mc10_8_c,
        put_snow_qpel2_mc20_8_c,
        put_snow_qpel2_mc30_8_c,
        put_snow_qpel2_mc01_8_c,
        put_snow_qpel2_mc11_8_c,
        put_snow_qpel2_mc21_8_c,
        put_snow_qpel2_mc31_8_c,
        put_snow_qpel2_mc02_8_c,
        put_snow_qpel2_mc12_8_c,
        put_snow_qpel2_mc22_8_c,
        put_snow_qpel2_mc32_8_c,
        put_snow_qpel2_mc03_8_c,
        put_snow_qpel2_mc13_8_c,
        put_snow_qpel2_mc23_8_c,
        put_snow_qpel2_mc33_8_c,
    ];
    // mcfh(8,0) / mcfh(0,8) / mcfh(8,8): rows 0 and 1, columns 1..3.
    s.hdsp.put_pixels_tab[0][0] = w_put_pixels16_8_c;
    s.hdsp.put_pixels_tab[0][1] = mc_block_hpel80_16;
    s.hdsp.put_pixels_tab[0][2] = mc_block_hpel08_16;
    s.hdsp.put_pixels_tab[0][3] = mc_block_hpel88_16;
    s.hdsp.put_pixels_tab[1][0] = w_put_pixels8_8_c;
    s.hdsp.put_pixels_tab[1][1] = mc_block_hpel80_8;
    s.hdsp.put_pixels_tab[1][2] = mc_block_hpel08_8;
    s.hdsp.put_pixels_tab[1][3] = mc_block_hpel88_8;
    s.hdsp.put_pixels_tab[2][0] = w_put_pixels4_8_c;
    s.hdsp.put_pixels_tab[2][1] = w_put_pixels4_x2_8_c;
    s.hdsp.put_pixels_tab[2][2] = w_put_pixels4_y2_8_c;
    s.hdsp.put_pixels_tab[2][3] = w_put_pixels4_xy2_8_c;
    s.hdsp.put_pixels_tab[3][0] = w_put_pixels2_8_c;
    s.hdsp.put_pixels_tab[3][1] = w_put_pixels2_x2_8_c;
    s.hdsp.put_pixels_tab[3][2] = w_put_pixels2_y2_8_c;
    s.hdsp.put_pixels_tab[3][3] = w_put_pixels2_xy2_8_c;
    for i in 0..3 {
        for j in 0..4 {
            let v = s.hdsp.put_pixels_tab[i][j];
            s.hdsp.put_no_rnd_pixels_tab[i][j] = Some(v);
        }
    }
}

// __PART4C__

// ============================================================================
// ff_snow_pred_block / add_yblock / predict_plane (snow.c / snow.h)
// ============================================================================

/// Read-only view of the `SnowContext` fields the prediction kernels need.
///
/// The flat pixel/coefficient buffers (`spatial_idwt_buffer`,
/// `scratchbuf`, `current_picture.data`, ...) are also `SnowContext`
/// fields; passing them as `&mut` alongside a `&SnowContext` would alias.
/// This struct borrows only the scalar/table fields, so the buffers can be
/// borrowed mutably at the call site (disjoint field borrows).
struct PredCtx<'a> {
    block: &'a [BlockNode],
    b_width: i32,
    b_height: i32,
    block_max_depth: i32,
    chroma_h_shift: i32,
    chroma_v_shift: i32,
    mv_scale: i32,
    keyframe: i32,
    plane: &'a [Plane],
    last_picture: &'a [Option<SnowFrame>],
    h264qpel: &'a H264QpelContext,
    snow_qpel2: &'a [QpelMcFunc; 16],
}

/// Build a [`PredCtx`] from disjoint field borrows of `com`.
macro_rules! pred_ctx {
    ($com:expr) => {
        PredCtx {
            block: &$com.block,
            b_width: $com.b_width,
            b_height: $com.b_height,
            block_max_depth: $com.block_max_depth,
            chroma_h_shift: $com.chroma_h_shift,
            chroma_v_shift: $com.chroma_v_shift,
            mv_scale: $com.mv_scale,
            keyframe: $com.keyframe,
            plane: &$com.plane,
            last_picture: &$com.last_picture,
            h264qpel: &$com.h264qpel,
            snow_qpel2: &$com.snow_qpel2,
        }
    };
}

/// The mc_block / qpel kernels of `ff_snow_pred_block`.  `src` is the full
/// source buffer and `src_off` the absolute byte offset of the C `src`
/// pointer (the block origin).
#[allow(clippy::too_many_arguments)]
fn pred_block_kernels(
    pc: &PredCtx,
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    dx: i32,
    dy: i32,
    b_w: i32,
    b_h: i32,
    tab_index: i32,
    plane_index: usize,
) {
    let bw = b_w.max(0) as usize;
    let bh = b_h.max(0) as usize;
    let use_mc = (dx & 3) != 0
        || (dy & 3) != 0
        || !(b_w == b_h || 2 * b_w == b_h || b_w == 2 * b_h)
        || (b_w & (b_w - 1)) != 0
        || b_w == 1
        || b_h == 1
        || pc.plane[plane_index.min(2)].fast_mc == 0;
    if use_mc {
        let sl = src_off.min(src.len());
        mc_block(
            Some(&pc.plane[plane_index.min(2)]),
            &mut dst[dst_off..],
            &src[sl..],
            stride as i32,
            b_w,
            b_h,
            dx,
            dy,
        );
        return;
    }
    // qpel path: the C passes `src + 3 + 3*stride` to the snow qpel
    // kernels; the Rust h264qpel kernels want `block_origin - 2 - 2*stride`.
    // Row 3 of the C union is the snow 2x2 table (`snow_qpel2`).
    let h264 = pc.h264qpel;
    let snow2 = pc.snow_qpel2;
    let mc = (dy + (dx >> 2)) as usize;
    let qpel = |extra: isize| -> usize {
        (src_off as isize + 3 + 3 * stride as isize + extra - 2 - 2 * stride as isize) as usize
    };
    let get = |row: usize| -> QpelMcFunc {
        if row == 3 {
            snow2[mc]
        } else {
            h264.put_h264_qpel_pixels_tab[row][mc]
        }
    };
    let d = &mut dst[dst_off..];
    if b_w == 32 {
        // C `src + 3 + (y+3)*stride` = (src + 3 + 3*stride) + y*stride;
        // the `qpel` closure already folds in the `3 + 3*stride` H.264
        // prefix, so only the chunk's `y*stride` row offset is added.
        let f = get(0);
        let mut y = 0usize;
        while y < bh {
            let s1 = qpel(y as isize * stride as isize).min(src.len());
            let s2 = qpel(16 + y as isize * stride as isize).min(src.len());
            f(&mut d[y * stride..], &src[s1..], stride as isize);
            f(&mut d[y * stride + 16..], &src[s2..], stride as isize);
            y += 16;
        }
    } else if b_w == b_h {
        let f = get(tab_index as usize);
        let sl = qpel(0).min(src.len());
        f(d, &src[sl..], stride as isize);
    } else if b_w == 2 * b_h {
        let f = get((tab_index + 1) as usize);
        let sl = qpel(0).min(src.len());
        let sl2 = qpel(b_h as isize).min(src.len());
        f(&mut d[..], &src[sl..], stride as isize);
        f(&mut d[bh..], &src[sl2..], stride as isize);
    } else {
        // 2*b_w == b_h
        let f = get(tab_index as usize);
        let sl = qpel(0).min(src.len());
        let sl2 = qpel(bw as isize * stride as isize).min(src.len());
        f(&mut d[..], &src[sl..], stride as isize);
        f(&mut d[bw * stride..], &src[sl2..], stride as isize);
    }
}

/// `ff_snow_pred_block` (snow.c).  `dst` is the full destination plane
/// buffer, `dst_off` the absolute block-origin offset inside it.
#[allow(clippy::too_many_arguments)]
fn pred_block(
    pc: &PredCtx,
    dst: &mut [u8],
    dst_off: usize,
    edge_tmp: &mut [u8],
    stride: i32,
    sx: i32,
    sy: i32,
    b_w: i32,
    b_h: i32,
    block: BlockNode,
    plane_index: usize,
    w: i32,
    h: i32,
) {
    let stride = stride.max(0) as usize;
    if block.type_ & BLOCK_INTRA != 0 {
        let color = block.color[plane_index.min(2)];
        for y in 0..b_h.max(0) as usize {
            for x in 0..b_w.max(0) as usize {
                let o = dst_off + y * stride + x;
                if o < dst.len() {
                    dst[o] = color;
                }
            }
        }
        return;
    }
    let ref_idx = block.ref_ as usize;
    let scale = if plane_index != 0 {
        (2 * pc.mv_scale) >> pc.chroma_h_shift
    } else {
        2 * pc.mv_scale
    };
    let mx = block.mx as i32 * scale;
    let my = block.my as i32 * scale;
    let dx = mx & 15;
    let dy = my & 15;
    let tab_index = 3 - (b_w >> 2) + (b_w >> 4);
    let sx = sx + (mx >> 4) - (HTAPS_MAX / 2 - 1);
    let sy = sy + (my >> 4) - (HTAPS_MAX / 2 - 1);
    let (ref_buf, ref_off, ref_stride) = match pc.last_picture.get(ref_idx).and_then(|f| f.as_ref()) {
        Some(f) => (
            &f.data[plane_index.min(2)],
            f.data_off[plane_index.min(2)],
            f.linesize[plane_index.min(2)].max(0) as usize,
        ),
        None => {
            for y in 0..b_h.max(0) as usize {
                for x in 0..b_w.max(0) as usize {
                    let o = dst_off + y * stride + x;
                    if o < dst.len() {
                        dst[o] = 0;
                    }
                }
            }
            return;
        }
    };
    let wlim = ffmax_i32(w - b_w - (HTAPS_MAX - 2), 0) as u32;
    let hlim = ffmax_i32(h - b_h - (HTAPS_MAX - 2), 0) as u32;
    let edge = (sx as u32) >= wlim || (sy as u32) >= hlim;
    let block_abs = ref_off as isize + sx as isize + sy as isize * ref_stride as isize;
    if edge {
        let bw = b_w + HTAPS_MAX - 1;
        let bh = b_h + HTAPS_MAX - 1;
        emulated_edge_mc_8(
            &mut edge_tmp[MB_SIZE as usize..],
            &ref_buf[ref_off.min(ref_buf.len())..],
            ref_stride as isize,
            ref_stride as isize,
            bw,
            bh,
            sx,
            sy,
            w,
            h,
        );
        pred_block_kernels(
            pc, dst, dst_off, edge_tmp, MB_SIZE as usize, stride, dx, dy, b_w, b_h, tab_index,
            plane_index,
        );
    } else {
        let sl = block_abs.max(0) as usize;
        pred_block_kernels(
            pc, dst, dst_off, ref_buf, sl, stride, dx, dy, b_w, b_h, tab_index, plane_index,
        );
    }
}

/// `add_yblock` (snow.h), non-sliced path (`sliced == 0`).
///
/// C parameter mapping:
/// * `buf` / `buf_off` — the IDWTELEM `dst` pointer (spatial_idwt_buffer,
///   `obmc_scratchpad` or the `zero_dst` scratch).
/// * `dst8` / `dst8_off` — the uint8 `dst8` plane (C `dst8` is NULL for
///   `get_dc`; `dst8_off` is the plane-origin offset inside the buffer).
/// * `tmp` — `s->scratchbuf` (holds the four predicted block buffers).
/// * `edge_tmp` — `enc->emu_edge_buffer` (the `tmp + MB_SIZE` edge buffer
///   of `ff_snow_pred_block`; a separate allocation keeps the Rust borrows
///   disjoint, the C aliases both into `scratchbuf`).
/// * `dst_stride` / `src_stride` / `obmc_stride` — the three strides.
/// * `offset_dst` — C's `offset_dst` flag.
#[allow(clippy::too_many_arguments)]
fn add_yblock(
    pc: &PredCtx,
    buf: &mut [i16],
    buf_off: usize,
    mut dst8: Option<&mut [u8]>,
    dst8_off: usize,
    tmp: &mut [u8],
    edge_tmp: &mut [u8],
    obmc: &[u8],
    src_x_in: i32,
    src_y_in: i32,
    b_w_in: i32,
    b_h_in: i32,
    w: i32,
    h: i32,
    dst_stride: i32,
    src_stride: i32,
    obmc_stride: i32,
    b_x: i32,
    b_y: i32,
    add: bool,
    offset_dst: bool,
    plane_index: usize,
) {
    let b_width = pc.b_width << pc.block_max_depth;
    let b_height = pc.b_height << pc.block_max_depth;
    let b_stride = b_width;
    let mut lt_idx = b_x + b_y * b_stride;
    let mut rt_idx = lt_idx + 1;
    let mut lb_idx = lt_idx + b_stride;
    let mut rb_idx = lb_idx + 1;
    if b_x < 0 {
        lt_idx = rt_idx;
        lb_idx = rb_idx;
    } else if b_x + 1 >= b_width {
        rt_idx = lt_idx;
        rb_idx = lb_idx;
    }
    if b_y < 0 {
        lt_idx = lb_idx;
        rt_idx = rb_idx;
    } else if b_y + 1 >= b_height {
        lb_idx = lt_idx;
        rb_idx = rt_idx;
    }
    let lt = pc.block.get(lt_idx.max(0) as usize).copied().unwrap_or_else(null_block);
    let rt = pc.block.get(rt_idx.max(0) as usize).copied().unwrap_or_else(null_block);
    let lb = pc.block.get(lb_idx.max(0) as usize).copied().unwrap_or_else(null_block);
    let rb = pc.block.get(rb_idx.max(0) as usize).copied().unwrap_or_else(null_block);

    let mut src_x = src_x_in;
    let mut src_y = src_y_in;
    let mut b_w = b_w_in;
    let mut b_h = b_h_in;
    let mut obmc_off = 0i32;
    let mut buf_off = buf_off as i32;
    if src_x < 0 {
        obmc_off -= src_x;
        b_w += src_x;
        if !offset_dst {
            buf_off -= src_x;
        }
        src_x = 0;
    }
    if src_x + b_w > w {
        b_w = w - src_x;
    }
    if src_y < 0 {
        obmc_off -= src_y * obmc_stride;
        b_h += src_y;
        if !offset_dst {
            buf_off -= src_y * dst_stride;
        }
        src_y = 0;
    }
    if src_y + b_h > h {
        b_h = h - src_y;
    }
    if b_w <= 0 || b_h <= 0 {
        return;
    }
    if offset_dst {
        buf_off += src_x + src_y * dst_stride;
    }
    let dst8_off = if add {
        dst8_off as i32 + src_x + src_y * src_stride
    } else {
        dst8_off as i32
    };

    let src_stride = src_stride.max(0) as usize;
    let obmc_stride = obmc_stride.max(0) as usize;
    let dst_stride = dst_stride.max(0) as usize;
    let tmp_step = if src_stride >= 7 * MB_SIZE as usize {
        MB_SIZE as usize
    } else {
        MB_SIZE as usize * src_stride
    };
    let mut block_off = [0usize; 4];
    block_off[0] = 3 * tmp_step;
    let mut ptmp = block_off[0] + tmp_step;
    pred_block(
        pc, tmp, block_off[0], edge_tmp, src_stride as i32, src_x, src_y, b_w, b_h, lt, plane_index,
        w, h,
    );
    if same_block(&lt, &rt) {
        block_off[1] = block_off[0];
    } else {
        block_off[1] = ptmp;
        ptmp += tmp_step;
        pred_block(
            pc, tmp, block_off[1], edge_tmp, src_stride as i32, src_x, src_y, b_w, b_h, rt,
            plane_index, w, h,
        );
    }
    if same_block(&lt, &lb) {
        block_off[2] = block_off[0];
    } else if same_block(&rt, &lb) {
        block_off[2] = block_off[1];
    } else {
        block_off[2] = ptmp;
        ptmp += tmp_step;
        pred_block(
            pc, tmp, block_off[2], edge_tmp, src_stride as i32, src_x, src_y, b_w, b_h, lb,
            plane_index, w, h,
        );
    }
    if same_block(&lt, &rb) {
        block_off[3] = block_off[0];
    } else if same_block(&rt, &rb) {
        block_off[3] = block_off[1];
    } else if same_block(&lb, &rb) {
        block_off[3] = block_off[2];
    } else {
        block_off[3] = ptmp;
        pred_block(
            pc, tmp, block_off[3], edge_tmp, src_stride as i32, src_x, src_y, b_w, b_h, rb,
            plane_index, w, h,
        );
    }

    let bw = b_w as usize;
    let bh = b_h as usize;
    let buf_off = buf_off.max(0) as usize;
    let dst8_off = dst8_off.max(0) as usize;
    for y in 0..bh {
        let o1 = obmc_off as usize + y * obmc_stride;
        let o2 = o1 + (obmc_stride >> 1);
        let o3 = o1 + obmc_stride * (obmc_stride >> 1);
        let o4 = o3 + (obmc_stride >> 1);
        for x in 0..bw {
            let getblk = |bo: usize| -> i32 {
                let o = bo + y * src_stride + x;
                tmp.get(o).copied().unwrap_or(0) as i32
            };
            let mut v = obmc.get(o1 + x).copied().unwrap_or(0) as i32 * getblk(block_off[3])
                + obmc.get(o2 + x).copied().unwrap_or(0) as i32 * getblk(block_off[2])
                + obmc.get(o3 + x).copied().unwrap_or(0) as i32 * getblk(block_off[1])
                + obmc.get(o4 + x).copied().unwrap_or(0) as i32 * getblk(block_off[0]);
            v <<= 8 - LOG2_OBMC_MAX;
            if FRAC_BITS != 8 {
                v >>= 8 - FRAC_BITS;
            }
            let o = buf_off + x + y * dst_stride;
            if add {
                let d = buf.get(o).copied().unwrap_or(0) as i32;
                v += d;
                v = (v + (1 << (FRAC_BITS - 1))) >> FRAC_BITS;
                if v & !255 != 0 {
                    v = !(v >> 31);
                }
                if let Some(d8) = dst8.as_deref_mut() {
                    let d = dst8_off + x + y * src_stride;
                    if d < d8.len() {
                        d8[d] = v as u8;
                    }
                }
            } else if o < buf.len() {
                buf[o] = (buf[o] as i32 - v) as i16;
            }
        }
    }
}

/// `predict_slice` (snow.h).
#[allow(clippy::too_many_arguments)]
fn predict_slice(
    pc: &PredCtx,
    buf: &mut [i16],
    mut dst8: Option<&mut [u8]>,
    dst8_off: usize,
    tmp: &mut [u8],
    edge_tmp: &mut [u8],
    plane_index: usize,
    add: bool,
    mb_y: i32,
    ref_stride: i32,
) {
    let mb_w = pc.b_width << pc.block_max_depth;
    let mb_h = pc.b_height << pc.block_max_depth;
    let block_size = MB_SIZE >> pc.block_max_depth;
    let block_w = if plane_index != 0 {
        block_size >> pc.chroma_h_shift
    } else {
        block_size
    };
    let block_h = if plane_index != 0 {
        block_size >> pc.chroma_v_shift
    } else {
        block_size
    };
    let obmc: &[u8] = if plane_index != 0 {
        OBMC_TAB[(pc.block_max_depth + pc.chroma_h_shift) as usize]
    } else {
        OBMC_TAB[pc.block_max_depth as usize]
    };
    let obmc_stride = if plane_index != 0 {
        (2 * block_size) >> pc.chroma_h_shift
    } else {
        2 * block_size
    };
    let ref_stride = ref_stride.max(0);
    let w = pc.plane[plane_index.min(2)].width;
    let h = pc.plane[plane_index.min(2)].height;
    if pc.keyframe != 0 {
        if mb_y == mb_h {
            return;
        }
        let y0 = (block_h * mb_y).max(0) as usize;
        let y1 = ffmin_i32(h, block_h * (mb_y + 1)).max(0) as usize;
        let ww = w.max(0) as usize;
        let rs = ref_stride.max(0) as usize;
        if add {
            if let Some(d8) = dst8.as_deref_mut() {
                for y in y0..y1 {
                    for x in 0..ww {
                        let o = y * ww + x;
                        let v = buf.get(o).copied().unwrap_or(0) as i32
                            + (128 << FRAC_BITS)
                            + (1 << (FRAC_BITS - 1));
                        let v = v >> FRAC_BITS;
                        let v = if v & !255 != 0 { !(v >> 31) } else { v };
                        let d = dst8_off + y * rs + x;
                        if d < d8.len() {
                            d8[d] = v as u8;
                        }
                    }
                }
            }
        } else {
            for y in y0..y1 {
                for x in 0..ww {
                    let o = y * ww + x;
                    if o < buf.len() {
                        buf[o] -= 128 << FRAC_BITS;
                    }
                }
            }
        }
        return;
    }
    let mut mb_x = 0;
    while mb_x <= mb_w {
        add_yblock(
            pc, buf, 0, dst8.as_deref_mut(), dst8_off, tmp, edge_tmp, obmc,
            block_w * mb_x - block_w / 2, block_h * mb_y - block_h / 2, block_w, block_h,
            w, h, w, ref_stride, obmc_stride, mb_x - 1, mb_y - 1, add, true, plane_index,
        );
        mb_x += 1;
    }
}

/// `predict_plane` (snow.h).
fn predict_plane(
    pc: &PredCtx,
    buf: &mut [i16],
    mut dst8: Option<&mut [u8]>,
    dst8_off: usize,
    tmp: &mut [u8],
    edge_tmp: &mut [u8],
    plane_index: usize,
    add: bool,
    ref_stride: i32,
) {
    let mb_h = pc.b_height << pc.block_max_depth;
    let mut mb_y = 0;
    while mb_y <= mb_h {
        predict_slice(pc, buf, dst8.as_deref_mut(), dst8_off, tmp, edge_tmp, plane_index, add, mb_y, ref_stride);
        mb_y += 1;
    }
}

// __PART4E__

// ============================================================================
// ff_snow_common_init / common_init_after_header / alloc_blocks /
// frames_prepare / reset_contexts / common_end / get_encode_buffer
// ============================================================================

#[inline]
fn av_ceil_rshift(v: i32, shift: i32) -> i32 {
    (v + (1 << shift) - 1) >> shift
}

/// `ff_snow_common_init` (snow.c), encoder-relevant parts.
fn common_init(s: &mut SnowContext) {
    s.max_ref_frames = 1;
    s.spatial_decomposition_count = 1;
    ff_videodsp_init(&mut s.vdsp, 8);
    init_qpel_hdsp(s);
    let w = s.width;
    let h = s.height;
    let n = w.max(0) as usize * h.max(0) as usize;
    s.spatial_idwt_buffer = vec![0i16; n];
    s.spatial_dwt_buffer = vec![0i32; n];
    s.temp_dwt_buffer = vec![0i32; w.max(0) as usize];
    s.temp_idwt_buffer = vec![0i16; w.max(0) as usize];
    let rn = av_ceil_rshift(w, 1).max(0) as usize * av_ceil_rshift(h, 1).max(0) as usize + 1;
    s.run_buffer = vec![0i32; rn];
}

/// `ff_snow_common_init_after_header` (snow.c).
fn common_init_after_header(s: &mut SnowContext) -> Result<(), i32> {
    let linesize0 = s.current_picture.linesize[0].max(0) as usize;
    let need = linesize0.max((2 * s.width + 256).max(0) as usize) * 7 * MB_SIZE as usize;
    if s.scratchbuf.len() < need {
        s.scratchbuf = vec![0u8; need];
    }
    for plane_index in 0..s.nb_planes.max(0) as usize {
        let mut w = s.width;
        let mut h = s.height;
        if plane_index != 0 {
            w = av_ceil_rshift(w, s.chroma_h_shift);
            h = av_ceil_rshift(h, s.chroma_v_shift);
        }
        s.plane[plane_index].width = w;
        s.plane[plane_index].height = h;
        let mut level = s.spatial_decomposition_count - 1;
        while level >= 0 {
            let start = if level != 0 { 1 } else { 0 };
            for orientation in start..4 {
                let idx = (level * 4 + orientation) as usize;
                let plane_width = s.plane[plane_index].width;
                let dec_shift = s.spatial_decomposition_count - level;
                let b = &mut s.plane[plane_index].band[idx];
                b.level = level;
                b.stride = plane_width << dec_shift;
                b.width = (w + if orientation & 1 == 0 { 1 } else { 0 }) >> 1;
                b.height = (h + if orientation > 1 { 0 } else { 1 }) >> 1;
                b.stride_line = 1 << dec_shift;
                b.buf_x_offset = 0;
                b.buf_y_offset = 0;
                let mut buf_off = 0i32;
                if orientation & 1 != 0 {
                    buf_off += (w + 1) >> 1;
                    b.buf_x_offset = (w + 1) >> 1;
                }
                if orientation > 1 {
                    buf_off += b.stride >> 1;
                    b.buf_y_offset = b.stride_line >> 1;
                }
                b.buf_off = buf_off;
                b.ibuf_off = buf_off;
                b.parent = if level != 0 {
                    Some(((level - 1) * 4 + orientation) as usize)
                } else {
                    None
                };
                let xc = (b.width + 1) * b.height + 1;
                b.x_coeff = vec![XAndCoeff::default(); xc.max(0) as usize];
            }
            w = (w + 1) >> 1;
            h = (h + 1) >> 1;
            level -= 1;
        }
    }
    Ok(())
}

/// `ff_snow_alloc_blocks` (snow.c).
fn alloc_blocks(s: &mut SnowContext) {
    let w = av_ceil_rshift(s.width, LOG2_MB_SIZE);
    let h = av_ceil_rshift(s.height, LOG2_MB_SIZE);
    s.b_width = w;
    s.b_height = h;
    let count = ((w * h).max(0) as usize) << ((s.block_max_depth * 2) as usize);
    s.block = vec![BlockNode::default(); count];
}

/// `ff_snow_frames_prepare` (snow.c).
fn frames_prepare(s: &mut SnowContext) -> Result<(), i32> {
    let max_ref = s.max_ref_frames.clamp(1, MAX_REF_FRAMES) as usize;
    for i in (1..max_ref).rev() {
        s.last_picture[i] = s.last_picture[i - 1].take();
    }
    s.last_picture[0] = Some(std::mem::replace(
        &mut s.current_picture,
        SnowFrame::default(),
    ));
    if s.keyframe != 0 {
        s.ref_frames = 0;
        s.current_picture.key = true;
        Ok(())
    } else {
        let mut i = 0usize;
        while i < max_ref
            && s.last_picture[i]
                .as_ref()
                .map_or(false, |f| f.has_data())
        {
            if i != 0 && s.last_picture[i - 1].as_ref().map_or(false, |f| f.key) {
                break;
            }
            i += 1;
        }
        s.ref_frames = i as i32;
        if s.ref_frames == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        s.current_picture.key = false;
        Ok(())
    }
}

/// `ff_snow_reset_contexts` (snow.c).
fn reset_contexts(s: &mut SnowContext) {
    for plane_index in 0..3 {
        for level in 0..MAX_DECOMPOSITIONS {
            let start = if level != 0 { 1 } else { 0 };
            for orientation in start..4 {
                let b = &mut s.plane[plane_index].band[(level * 4 + orientation) as usize];
                b.state.fill(MID_STATE);
            }
        }
    }
    s.header_state.fill(MID_STATE);
    s.block_state.fill(MID_STATE);
}

/// `get_encode_buffer` (snowenc.c).  Allocates the edge-padded planes of
/// `frame` (width + 2*EDGE_WIDTH, height + 2*EDGE_WIDTH) and records the
/// picture-origin offset in `data_off`.
fn get_encode_buffer(
    w: i32,
    h: i32,
    nb_planes: i32,
    chroma_h_shift: i32,
    chroma_v_shift: i32,
    frame: &mut SnowFrame,
) {
    let nb = nb_planes.max(1) as usize;
    for i in 0..3 {
        let (pw, ph, ew, eh) = if i == 0 {
            (w, h, EDGE_WIDTH, EDGE_WIDTH)
        } else if i < nb {
            (
                av_ceil_rshift(w, chroma_h_shift),
                av_ceil_rshift(h, chroma_v_shift),
                EDGE_WIDTH >> chroma_h_shift,
                EDGE_WIDTH >> chroma_v_shift,
            )
        } else {
            (0, 0, 0, 0)
        };
        if pw <= 0 || ph <= 0 {
            frame.data[i] = Vec::new();
            frame.data_off[i] = 0;
            frame.linesize[i] = 0;
            continue;
        }
        let linesize = (pw + 2 * ew + 31) & !31;
        let total = (ph + 2 * eh) * linesize + 2 * ew;
        frame.data[i] = vec![0u8; total.max(0) as usize];
        frame.data_off[i] = (eh * linesize + ew) as usize;
        frame.linesize[i] = linesize;
    }
    frame.width = w;
    frame.height = h;
}

/// `draw_edges_8_c` (mpegvideoencdsp.c).  `full` is the padded plane
/// buffer, `origin` the picture-origin offset inside it (C's `buf`).
/// The C function always draws the left/right edges and then the
/// requested top/bottom edges (including the corners).
fn draw_edges(
    full: &mut [u8],
    origin: usize,
    wrap: usize,
    width: usize,
    height: usize,
    w: usize,
    h: usize,
    sides: i32,
) {
    // left and right
    for i in 0..height {
        let p = origin + i * wrap;
        let left_val = full[p];
        for k in 0..w {
            full[p - w + k] = left_val;
        }
        let right_val = full[p + width - 1];
        for k in 0..w {
            full[p + width + k] = right_val;
        }
    }
    // top and bottom + corners
    if sides & EDGE_TOP != 0 {
        for i in 0..h {
            let src = origin - w;
            let dst = origin - w - (i + 1) * wrap;
            full.copy_within(src..src + width + 2 * w, dst);
        }
    }
    if sides & EDGE_BOTTOM != 0 {
        let last_line = origin - w + (height - 1) * wrap;
        for i in 0..h {
            let dst = last_line + (i + 1) * wrap;
            full.copy_within(last_line..last_line + width + 2 * w, dst);
        }
    }
}

// __PART5__

// ============================================================================
// snowenc.c — helpers
// ============================================================================

/// `init_ref` (snowenc.c).  The C `src[3]` are the block-origin pointers
/// (already offset); the Rust `current_data` are the absolute byte offsets
/// inside `me.src_buf`.  `ref_off` are the plane-origin offsets inside
/// `me.ref_buf`.
#[allow(clippy::too_many_arguments)]
fn init_ref(
    s: &SnowContext,
    c: &mut MotionEstContext,
    current_data: [usize; 3],
    ref_off: [usize; 3],
    x: i32,
    y: i32,
) {
    let offset = [
        y as isize * c.stride as isize + x as isize,
        (y as isize * c.uvstride as isize + x as isize) >> s.chroma_h_shift,
        (y as isize * c.uvstride as isize + x as isize) >> s.chroma_h_shift,
    ];
    for i in 0..3 {
        c.src[0][i] = current_data[i];
        c.refp[0][i] = (ref_off[i] as isize + offset[i]) as usize;
    }
}

/// `pix_sum` (snowenc.c).  `pix_off` is the byte offset of the C `pix`.
fn pix_sum(pix: &[u8], pix_off: usize, line_size: i32, w: i32, h: i32) -> i32 {
    let mut s = 0i32;
    let ls = line_size as isize;
    for i in 0..h {
        for j in 0..w {
            let o = pix_off as isize + i as isize * ls + j as isize;
            s = s.wrapping_add(pix.get(o.max(0) as usize).copied().unwrap_or(0) as i32);
        }
    }
    s
}

/// `pix_norm1` (snowenc.c).  `sq = ff_square_tab + 256`.
fn pix_norm1(pix: &[u8], pix_off: usize, line_size: i32, w: i32) -> i32 {
    let mut s = 0i32;
    let ls = line_size as isize;
    for i in 0..w {
        for j in 0..w {
            let o = pix_off as isize + i as isize * ls + j as isize;
            let v = pix.get(o.max(0) as usize).copied().unwrap_or(0) as usize;
            s = s.wrapping_add(FF_SQUARE_TAB[256 + v] as i32);
        }
    }
    s
}

/// `get_penalty_factor` (snowenc.c).
fn get_penalty_factor(lambda: i32, lambda2: i32, typ: i32) -> i32 {
    match typ & 0xFF {
        FF_CMP_DCT => (3 * lambda) >> (FF_LAMBDA_SHIFT + 1),
        FF_CMP_W53 => (4 * lambda) >> FF_LAMBDA_SHIFT,
        FF_CMP_W97 => (2 * lambda) >> FF_LAMBDA_SHIFT,
        FF_CMP_SATD | FF_CMP_DCT264 => (2 * lambda) >> FF_LAMBDA_SHIFT,
        FF_CMP_RD | FF_CMP_PSNR | FF_CMP_SSE | FF_CMP_NSSE => lambda2 >> FF_LAMBDA_SHIFT,
        FF_CMP_BIT => 1,
        _ => lambda >> FF_LAMBDA_SHIFT, // default + FF_CMP_SAD
    }
}

/// `ROUNDED_DIV(a, b)` (libavutil/common.h), b > 0.
#[inline]
fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

/// `quantize` (snowenc.c).  `dst` is IDWTELEM (i16), `src` DWTELEM (i32).
fn quantize(s_qlog: i32, b: &SubBand, dst: &mut [i16], src: &[i32], stride: i32, bias: i32) {
    let w = b.width;
    let h = b.height;
    let qlog = (s_qlog + b.qlog).clamp(0, QROOT * 16);
    let qmul = (FF_QEXP[(qlog & (QROOT - 1)) as usize] as i32)
        .wrapping_shl(((qlog >> QSHIFT) + ENCODER_EXTRA_BITS) as u32);
    if s_qlog == LOSSLESS_QLOG {
        for y in 0..h {
            for x in 0..w {
                let o = (x + y * stride) as usize;
                if o < dst.len() && o < src.len() {
                    dst[o] = src[o] as i16;
                }
            }
        }
        return;
    }
    let bias = if bias != 0 { 0 } else { (3 * qmul) >> 3 };
    let thres1 = ((qmul - bias) >> QEXPSHIFT) - 1;
    let thres2 = 2 * thres1;
    for y in 0..h {
        for x in 0..w {
            let o = (x + y * stride) as usize;
            if o >= dst.len() || o >= src.len() {
                continue;
            }
            let mut i = src[o];
            if (i.wrapping_add(thres1) as u32) > thres2 as u32 {
                if i >= 0 {
                    i = i.wrapping_shl(QEXPSHIFT as u32);
                    i = if bias != 0 { (i + bias) / qmul } else { i / qmul };
                    dst[o] = i as i16;
                } else {
                    i = i.wrapping_neg();
                    i = i.wrapping_shl(QEXPSHIFT as u32);
                    i = if bias != 0 { (i + bias) / qmul } else { i / qmul };
                    dst[o] = i.wrapping_neg() as i16;
                }
            } else {
                dst[o] = 0;
            }
        }
    }
}

/// `dequantize` (snowenc.c).  `src` is IDWTELEM (i16), in place.
fn dequantize(s_qlog: i32, s_qbias: i32, b: &SubBand, src: &mut [i16], stride: i32) {
    let w = b.width;
    let h = b.height;
    let qlog = (s_qlog + b.qlog).clamp(0, QROOT * 16);
    let qmul = (FF_QEXP[(qlog & (QROOT - 1)) as usize] as i32)
        .wrapping_shl((qlog >> QSHIFT) as u32);
    let qadd = (s_qbias * qmul) >> QBIAS_SHIFT;
    if s_qlog == LOSSLESS_QLOG {
        return;
    }
    for y in 0..h {
        for x in 0..w {
            let o = (x + y * stride) as usize;
            if o >= src.len() {
                continue;
            }
            let i = src[o] as i32;
            if i < 0 {
                let v = (i.wrapping_neg() * qmul + qadd) >> QEXPSHIFT;
                src[o] = v.wrapping_neg() as i16;
            } else if i > 0 {
                let v = (i * qmul + qadd) >> QEXPSHIFT;
                src[o] = v as i16;
            }
        }
    }
}

/// `decorrelate` (snowenc.c).  `src` is IDWTELEM (i16), in place.
fn decorrelate(
    b: &SubBand,
    src: &mut [i16],
    stride: i32,
    _inverse: i32,
    use_median: i32,
) {
    let w = b.width;
    let h = b.height;
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = x + y * stride;
            let ii = i as usize;
            if x != 0 {
                if use_median != 0 {
                    if y != 0 && x + 1 < w {
                        let v = mid_pred(
                            src[ii - 1] as i32,
                            src[ii - stride as usize] as i32,
                            src[ii - stride as usize + 1] as i32,
                        );
                        src[ii] = (src[ii] as i32 - v) as i16;
                    } else {
                        src[ii] = (src[ii] as i32 - src[ii - 1] as i32) as i16;
                    }
                } else if y != 0 {
                    let v = mid_pred(
                        src[ii - 1] as i32,
                        src[ii - stride as usize] as i32,
                        src[ii - 1] as i32 + src[ii - stride as usize] as i32
                            - src[ii - stride as usize - 1] as i32,
                    );
                    src[ii] = (src[ii] as i32 - v) as i16;
                } else {
                    src[ii] = (src[ii] as i32 - src[ii - 1] as i32) as i16;
                }
            } else if y != 0 {
                src[ii] = (src[ii] as i32 - src[ii - stride as usize] as i32) as i16;
            }
        }
    }
}

/// `correlate` (snowenc.c).  `src` is IDWTELEM (i16), in place.
fn correlate(
    b: &SubBand,
    src: &mut [i16],
    stride: i32,
    _inverse: i32,
    use_median: i32,
) {
    let w = b.width;
    let h = b.height;
    for y in 0..h {
        for x in 0..w {
            let i = x + y * stride;
            let ii = i as usize;
            if x != 0 {
                if use_median != 0 {
                    if y != 0 && x + 1 < w {
                        let v = mid_pred(
                            src[ii - 1] as i32,
                            src[ii - stride as usize] as i32,
                            src[ii - stride as usize + 1] as i32,
                        );
                        src[ii] = (src[ii] as i32 + v) as i16;
                    } else {
                        src[ii] = (src[ii] as i32 + src[ii - 1] as i32) as i16;
                    }
                } else if y != 0 {
                    let v = mid_pred(
                        src[ii - 1] as i32,
                        src[ii - stride as usize] as i32,
                        src[ii - 1] as i32 + src[ii - stride as usize] as i32
                            - src[ii - stride as usize - 1] as i32,
                    );
                    src[ii] = (src[ii] as i32 + v) as i16;
                } else {
                    src[ii] = (src[ii] as i32 + src[ii - 1] as i32) as i16;
                }
            } else if y != 0 {
                src[ii] = (src[ii] as i32 + src[ii - stride as usize] as i32) as i16;
            }
        }
    }
}

/// `encode_qlogs` (snowenc.c).
fn encode_qlogs(s: &mut SnowContext) {
    for plane_index in 0..s.nb_planes.min(2).max(0) as usize {
        for level in 0..s.spatial_decomposition_count {
            let start = if level != 0 { 1 } else { 0 };
            for orientation in start..4 {
                if orientation == 2 {
                    continue;
                }
                let qlog = s.plane[plane_index].band[(level * 4 + orientation) as usize].qlog;
                put_symbol(&mut s.c, &mut s.header_state, qlog, true);
            }
        }
    }
}

/// `encode_header` (snowenc.c).
fn encode_header(s: &mut SnowContext) {
    let mut kstate = [MID_STATE; 32];
    put_rac(&mut s.c, &mut kstate[0], s.keyframe);
    if s.keyframe != 0 || s.always_reset != 0 {
        reset_contexts(s);
        s.last_spatial_decomposition_type = 0;
        s.last_qlog = 0;
        s.last_qbias = 0;
        s.last_mv_scale = 0;
        s.last_block_max_depth = 0;
        for plane_index in 0..2 {
            let p = &mut s.plane[plane_index];
            p.last_htaps = 0;
            p.last_diag_mc = 0;
            p.last_hcoeff = [0; 4];
        }
    }
    if s.keyframe != 0 {
        put_symbol(&mut s.c, &mut s.header_state, s.version, false);
        put_rac(&mut s.c, &mut s.header_state[0], s.always_reset);
        put_symbol(&mut s.c, &mut s.header_state, s.temporal_decomposition_type, false);
        put_symbol(&mut s.c, &mut s.header_state, s.temporal_decomposition_count, false);
        put_symbol(&mut s.c, &mut s.header_state, s.spatial_decomposition_count, false);
        put_symbol(&mut s.c, &mut s.header_state, s.colorspace_type, false);
        if s.nb_planes > 2 {
            put_symbol(&mut s.c, &mut s.header_state, s.chroma_h_shift, false);
            put_symbol(&mut s.c, &mut s.header_state, s.chroma_v_shift, false);
        }
        put_rac(&mut s.c, &mut s.header_state[0], s.spatial_scalability);
        put_symbol(&mut s.c, &mut s.header_state, s.max_ref_frames - 1, false);
        encode_qlogs(s);
    }
    if s.keyframe == 0 {
        let mut update_mc = 0;
        for plane_index in 0..s.nb_planes.min(2).max(0) as usize {
            let p = &s.plane[plane_index];
            update_mc |= i32::from(p.last_htaps != p.htaps);
            update_mc |= i32::from(p.last_diag_mc != p.diag_mc);
            update_mc |= i32::from(p.last_hcoeff != p.hcoeff);
        }
        put_rac(&mut s.c, &mut s.header_state[0], update_mc);
        if update_mc != 0 {
            for plane_index in 0..s.nb_planes.min(2).max(0) as usize {
                let p = &s.plane[plane_index];
                put_rac(&mut s.c, &mut s.header_state[0], p.diag_mc);
                put_symbol(&mut s.c, &mut s.header_state, p.htaps / 2 - 1, false);
                let mut i = p.htaps / 2;
                while i != 0 {
                    put_symbol(&mut s.c, &mut s.header_state, ffabs_i32(p.hcoeff[i as usize] as i32), false);
                    i -= 1;
                }
            }
        }
        if s.last_spatial_decomposition_count != s.spatial_decomposition_count {
            put_rac(&mut s.c, &mut s.header_state[0], 1);
            put_symbol(&mut s.c, &mut s.header_state, s.spatial_decomposition_count, false);
            encode_qlogs(s);
        } else {
            put_rac(&mut s.c, &mut s.header_state[0], 0);
        }
    }
    put_symbol(&mut s.c, &mut s.header_state, s.spatial_decomposition_type - s.last_spatial_decomposition_type, true);
    put_symbol(&mut s.c, &mut s.header_state, s.qlog - s.last_qlog, true);
    put_symbol(&mut s.c, &mut s.header_state, s.mv_scale - s.last_mv_scale, true);
    put_symbol(&mut s.c, &mut s.header_state, s.qbias - s.last_qbias, true);
    put_symbol(&mut s.c, &mut s.header_state, s.block_max_depth - s.last_block_max_depth, true);
}

/// `update_last_header_values` (snowenc.c).
fn update_last_header_values(s: &mut SnowContext) {
    if s.keyframe == 0 {
        for plane_index in 0..2 {
            let p = &mut s.plane[plane_index];
            p.last_diag_mc = p.diag_mc;
            p.last_htaps = p.htaps;
            p.last_hcoeff = p.hcoeff;
        }
    }
    s.last_spatial_decomposition_type = s.spatial_decomposition_type;
    s.last_qlog = s.qlog;
    s.last_qbias = s.qbias;
    s.last_mv_scale = s.mv_scale;
    s.last_block_max_depth = s.block_max_depth;
    s.last_spatial_decomposition_count = s.spatial_decomposition_count;
}

/// `qscale2qlog` (snowenc.c).
fn qscale2qlog(qscale: i32) -> i32 {
    let f = qscale as f32 / FF_QP2LAMBDA as f32;
    let v = QROOT as f64 * (f as f64).log2();
    v.round_ties_even() as i32 + 61 * QROOT / 8
}

/// `ratecontrol_1pass` (snowenc.c).  Returns `delta_qlog` or `INT_MIN`.
fn ratecontrol_1pass(enc: &mut SnowEncContext, pict_type: i32) -> i32 {
    let s = &mut enc.com;
    let mut coef_sum: u32 = 0;
    for level in 0..s.spatial_decomposition_count {
        let start = if level != 0 { 1 } else { 0 };
        for orientation in start..4 {
            let (w, h, stride, bqlog, buf_off) = {
                let b = &s.plane[0].band[(level * 4 + orientation) as usize];
                (b.width, b.height, b.stride, b.qlog, b.buf_off.max(0) as usize)
            };
            let qlog = (2 * QROOT + bqlog).clamp(0, QROOT * 16);
            let qmul = (FF_QEXP[(qlog & (QROOT - 1)) as usize] as i32)
                .wrapping_shl((qlog >> QSHIFT) as u32);
            let qdiv = (1 << 16) / qmul;
            // buf = b->ibuf (offset into spatial_idwt_buffer)
            let ibuf_off = {
                let b = &s.plane[0].band[(level * 4 + orientation) as usize];
                b.ibuf_off.max(0) as usize
            };
            let (bw, bh, bstride) = (w, h, stride);
            for y in 0..bh {
                for x in 0..bw {
                    let o = (x + y * bstride) as usize;
                    let src_o = buf_off + o;
                    let dst_o = ibuf_off + o;
                    if dst_o < s.spatial_idwt_buffer.len() && src_o < s.spatial_dwt_buffer.len() {
                        s.spatial_idwt_buffer[dst_o] = s.spatial_dwt_buffer[src_o] as i16;
                    }
                }
            }
            if orientation == 0 {
                let b = &s.plane[0].band[(level * 4 + orientation) as usize];
                let b = &s.plane[0].band[(level * 4 + orientation) as usize];
                let src = &mut s.spatial_idwt_buffer;
                decorrelate(b, src, bstride, 1, 0);
            }
            for y in 0..bh {
                for x in 0..bw {
                    let o = (x + y * bstride) as usize;
                    let v = s.spatial_idwt_buffer.get(o).copied().unwrap_or(0) as i32;
                    let term = (v.abs() * qdiv) >> 16;
                    coef_sum = coef_sum.wrapping_add(term as u32);
                }
            }
        }
    }
    // emms_c();
    debug_assert!(coef_sum < INT_MAX as u32);
    coef_sum = ((coef_sum as u64 * coef_sum as u64) >> 16) as u32;
    if pict_type == AV_PICTURE_TYPE_I {
        enc.m.mb_var_sum = coef_sum as i64;
        enc.m.mc_mb_var_sum = 0;
    } else {
        enc.m.mc_mb_var_sum = coef_sum as i64;
        enc.m.mb_var_sum = 0;
    }
    let quality = ff_rate_estimate_qscale(&mut enc.m, true) as i32;
    if quality < 0 {
        return INT_MIN;
    }
    enc.lambda = quality * 3 / 2;
    let delta_qlog = qscale2qlog(quality) - s.qlog;
    s.qlog += delta_qlog;
    delta_qlog
}

/// `calculate_visual_weight` (snowenc.c).
fn calculate_visual_weight(s: &mut SnowContext, plane_index: usize) {
    let width = s.plane[plane_index].width;
    let height = s.plane[plane_index].height;
    for level in 0..s.spatial_decomposition_count {
        let mut error: i64 = 0;
        let start = if level != 0 { 1 } else { 0 };
        for orientation in start..4 {
            let (bw, bh, bstride, ibuf_off) = {
                let b = &s.plane[plane_index].band[(level * 4 + orientation) as usize];
                (b.width, b.height, b.stride, b.ibuf_off.max(0) as usize)
            };
            for v in s.spatial_idwt_buffer.iter_mut().take((width * height).max(0) as usize) {
                *v = 0;
            }
            let impulse = ibuf_off + (bw / 2 + bh / 2 * bstride).max(0) as usize;
            if impulse < s.spatial_idwt_buffer.len() {
                s.spatial_idwt_buffer[impulse] = 256 * 16;
            }
            ff_spatial_idwt(
                &mut s.spatial_idwt_buffer,
                &mut s.temp_idwt_buffer,
                width,
                height,
                width,
                s.spatial_decomposition_type,
                s.spatial_decomposition_count,
            );
            for y in 0..height {
                for x in 0..width {
                    let o = (x + y * width) as usize;
                    let d = s.spatial_idwt_buffer.get(o).copied().unwrap_or(0) as i64 * 16;
                    error += d * d;
                }
            }
            if orientation == 2 {
                error /= 2;
            }
            let qlog = (QROOT as f64 * (352256.0 / (error as f64).sqrt()).log2() + 0.5) as i32;
            s.plane[plane_index].band[(level * 4 + orientation) as usize].qlog = qlog;
            if orientation != 1 {
                error = 0;
            }
        }
        let q1 = s.plane[plane_index].band[(level * 4 + 1) as usize].qlog;
        let q2 = s.plane[plane_index].band[(level * 4 + 2) as usize].qlog;
        s.plane[plane_index].band[(level * 4 + 1) as usize].qlog = q2;
        let _ = q1;
    }
}

/// Neighbour context for `encode_subband_c0run` (the C recomputes it in
/// both passes).  `parent` is `(buffer, width, height)` of `b->parent`.
#[inline]
fn c0run_neigh(
    src: &[i16],
    parent: Option<(&[i16], i32, i32)>,
    x: i32,
    y: i32,
    w: i32,
    stride: i32,
) -> (i32, i32, i32, i32, i32, i32) {
    let mut p = 0i32;
    let mut l = 0i32;
    let mut lt = 0i32;
    let mut t = 0i32;
    let mut rt = 0i32;
    let v = src.get((x + y * stride) as usize).copied().unwrap_or(0) as i32;
    if y != 0 {
        t = src.get((x + (y - 1) * stride) as usize).copied().unwrap_or(0) as i32;
        if x != 0 {
            lt = src.get((x - 1 + (y - 1) * stride) as usize).copied().unwrap_or(0) as i32;
        }
        if x + 1 < w {
            rt = src.get((x + 1 + (y - 1) * stride) as usize).copied().unwrap_or(0) as i32;
        }
    }
    if x != 0 {
        l = src.get((x - 1 + y * stride) as usize).copied().unwrap_or(0) as i32;
    }
    if let Some((par, pw, ph)) = parent {
        let px = x >> 1;
        let py = y >> 1;
        if px < pw && py < ph {
            p = par.get((px + py * 2 * stride) as usize).copied().unwrap_or(0) as i32;
        }
    }
    (v, p, l, lt, t, rt)
}

/// `encode_subband_c0run` (snowenc.c).  `src` / `parent` are the band
/// buffers (C `b->ibuf` / `b->parent->ibuf`); `b.state` rows are
/// `b.state[row*32 .. row*32+32]`.
fn encode_subband_c0run(
    c: &mut RangeCoder,
    b: &mut SubBand,
    src: &[i16],
    parent: Option<(&[i16], i32, i32)>,
    stride: i32,
    _orientation: i32,
) -> Result<(), i32> {
    let w = b.width;
    let h = b.height;
    let mut runs: Vec<i32> = Vec::new();
    let mut run_index = 0usize;
    let max_index: usize;
    let mut run = 0i32;
    {
        for y in 0..h {
            for x in 0..w {
                let (_v, p, l, lt, t, rt) = c0run_neigh(src, parent, x, y, w, stride);
                if l | lt | t | rt | p == 0 {
                    let v = src.get((x + y * stride) as usize).copied().unwrap_or(0) as i32;
                    if v != 0 {
                        runs.push(run);
                        run = 0;
                    } else {
                        run += 1;
                    }
                }
            }
        }
        max_index = runs.len();
        runs.push(run);
        run_index = 0;
        run = runs[run_index];
        run_index += 1;
        put_symbol2(c, &mut b.state[30 * 32..31 * 32], max_index as i32, 0);
        if run_index <= max_index {
            put_symbol2(c, &mut b.state[1 * 32..2 * 32], run, 3);
        }
    }
    for y in 0..h {
        if (c.bytestream_end as i32 - c.bytestream as i32) < w * 40 {
            return Err(AVERROR_ENOMEM);
        }
        for x in 0..w {
            let (v, p, l, lt, t, rt) = c0run_neigh(src, parent, x, y, w, stride);
            if l | lt | t | rt | p != 0 {
                let context = av_log2((3 * ffabs_i32(l) + ffabs_i32(lt) + 2 * ffabs_i32(t) + ffabs_i32(rt) + ffabs_i32(p)) as u32);
                put_rac(c, &mut b.state[context as usize], i32::from(v != 0));
            } else {
                if run == 0 {
                    run = runs[run_index];
                    run_index += 1;
                    if run_index <= max_index {
                        put_symbol2(c, &mut b.state[1 * 32..2 * 32], run, 3);
                    }
                } else {
                    run -= 1;
                }
            }
            if v != 0 {
                let context = av_log2((3 * ffabs_i32(l) + ffabs_i32(lt) + 2 * ffabs_i32(t) + ffabs_i32(rt) + ffabs_i32(p)) as u32);
                let l2 = 2 * ffabs_i32(l) + i32::from(l < 0);
                let t2 = 2 * ffabs_i32(t) + i32::from(t < 0);
                put_symbol2(c, &mut b.state[(context + 2) as usize * 32..(context + 3) as usize * 32], ffabs_i32(v) - 1, context - 4);
                let idx = 16 + 1 + 3 + FF_QUANT3BA[(l2 & 0xFF) as usize] as i32
                    + 3 * FF_QUANT3BA[(t2 & 0xFF) as usize] as i32;
                put_rac(c, &mut b.state[idx as usize], i32::from(v < 0));
            }
        }
    }
    Ok(())
}

/// `encode_subband` (snowenc.c).
fn encode_subband(
    c: &mut RangeCoder,
    b: &mut SubBand,
    src: &[i16],
    parent: Option<(&[i16], i32, i32)>,
    stride: i32,
    orientation: i32,
) -> Result<(), i32> {
    encode_subband_c0run(c, b, src, parent, stride, orientation)
}

/// `get_block_bits` (snowenc.c).
fn get_block_bits(s: &SnowContext, x: i32, y: i32, w: i32) -> i32 {
    let b_stride = s.b_width << s.block_max_depth;
    let b_height = s.b_height << s.block_max_depth;
    let index = x + y * b_stride;
    let b = s.block.get(index.max(0) as usize).copied().unwrap_or_else(null_block);
    let blk = |i: i32| s.block.get(i.max(0) as usize).copied().unwrap_or_else(null_block);
    let left = if x != 0 { blk(index - 1) } else { null_block() };
    let top = if y != 0 { blk(index - b_stride) } else { null_block() };
    let tl = if y != 0 && x != 0 { blk(index - b_stride - 1) } else { left };
    let tr = if y != 0 && x + w < b_stride { blk(index - b_stride + w) } else { tl };
    if x < 0 || x >= b_stride || y >= b_height {
        return 0;
    }
    if b.type_ & BLOCK_INTRA != 0 {
        return 3 + 2 * (av_log2((2 * ffabs_i32(left.color[0] as i32 - b.color[0] as i32)) as u32)
            + av_log2((2 * ffabs_i32(left.color[1] as i32 - b.color[1] as i32)) as u32)
            + av_log2((2 * ffabs_i32(left.color[2] as i32 - b.color[2] as i32)) as u32));
    }
    let mut dmx = 0;
    let mut dmy = 0;
    pred_mv(s, &mut dmx, &mut dmy, b.ref_ as i32, &left, &top, &tr);
    dmx -= b.mx as i32;
    dmy -= b.my as i32;
    2 * (1 + av_log2((2 * ffabs_i32(dmx)) as u32)
        + av_log2((2 * ffabs_i32(dmy)) as u32)
        + av_log2((2 * b.ref_ as i32) as u32))
}

/// `ff_snow_common_end` (snow.c).
fn common_end(s: &mut SnowContext) {
    s.spatial_dwt_buffer = Vec::new();
    s.temp_dwt_buffer = Vec::new();
    s.spatial_idwt_buffer = Vec::new();
    s.temp_idwt_buffer = Vec::new();
    s.run_buffer = Vec::new();
    s.block = Vec::new();
    s.scratchbuf = Vec::new();
    for i in 0..MAX_REF_FRAMES as usize {
        s.last_picture[i] = None;
    }
    for plane_index in 0..MAX_PLANES as usize {
        for level in (0..MAX_DECOMPOSITIONS).rev() {
            let start = if level != 0 { 1 } else { 0 };
            for orientation in start..4 {
                let b = &mut s.plane[plane_index].band[(level * 4 + orientation) as usize];
                b.x_coeff = Vec::new();
            }
        }
    }
}



// ============================================================================
// snowenc.c — the recursive block decision / bitstream writer
// ============================================================================

/// `encode_q_branch` (snowenc.c) — the recursive quadtree block decision
/// and bitstream writer.  Returns the RD score of the chosen split.
#[allow(clippy::too_many_arguments)]
fn encode_q_branch(enc: &mut SnowEncContext, level: i32, x: i32, y: i32) -> i32 {
    let (left, top, right, bottom, tl, tr, pl, pcb, pcr, current_data, last_mv, ref_context, mx_context, my_context, s_context) = {
        let com = &enc.com;
        let w = com.b_width << com.block_max_depth;
        let h = com.b_height << com.block_max_depth;
        let rem_depth = com.block_max_depth - level;
        let index = ((x + y * w) << rem_depth) as usize;
        let block_w = 1 << (LOG2_MB_SIZE - level);
        let trx = (x + 1) << rem_depth;
        let try_ = (y + 1) << rem_depth;
        let blk = |i: isize| -> BlockNode {
            if i >= 0 {
                com.block.get(i as usize).copied().unwrap_or_else(null_block)
            } else {
                null_block()
            }
        };
        let left = if x != 0 { blk(index as isize - 1) } else { null_block() };
        let top = if y != 0 { blk(index as isize - w as isize) } else { null_block() };
        let right = if trx < w { blk(index as isize + 1) } else { null_block() };
        let bottom = if try_ < h { blk(index as isize + w as isize) } else { null_block() };
        let tl = if y != 0 && x != 0 { blk(index as isize - w as isize - 1) } else { left };
        let tr = if y != 0 && trx < w && ((x & 1) == 0 || level == 0) {
            blk(index as isize - w as isize + (1 << rem_depth) as isize)
        } else {
            tl
        };
        let pl = left.color[0] as i32;
        let pcb = left.color[1] as i32;
        let pcr = left.color[2] as i32;
        let stride = com.current_picture.linesize[0];
        let uvstride = com.current_picture.linesize[1];
        let current_data = [
            com.input_picture.data_off[0] + ((x + y * stride) * block_w) as usize,
            com.input_picture.data_off[1]
                + (((x * block_w) >> com.chroma_h_shift)
                    + ((y * uvstride * block_w) >> com.chroma_v_shift)) as usize,
            com.input_picture.data_off[2]
                + (((x * block_w) >> com.chroma_h_shift)
                    + ((y * uvstride * block_w) >> com.chroma_v_shift)) as usize,
        ];
        let mut last_mv = [[0i16; 2]; 3];
        last_mv[0] = [com.block[index].mx, com.block[index].my];
        last_mv[1] = [right.mx, right.my];
        last_mv[2] = [bottom.mx, bottom.my];
        let qpel = i32::from(com.avctx.flags & AV_CODEC_FLAG_QPEL != 0);
        let ref_context =
            av_log2((2 * left.ref_ as i32) as u32) + av_log2((2 * top.ref_ as i32) as u32);
        let mx_context = av_log2((2 * ffabs_i32(left.mx as i32 - top.mx as i32)) as u32);
        let my_context = av_log2((2 * ffabs_i32(left.my as i32 - top.my as i32)) as u32);
        let s_context = 2 * left.level as i32 + 2 * top.level as i32 + tl.level as i32 + tr.level as i32;
        (
            left, top, right, bottom, tl, tr, pl, pcb, pcr, current_data, last_mv, ref_context,
            mx_context, my_context, s_context,
        )
    };

    if enc.com.keyframe != 0 {
        set_blocks(&mut enc.com, level, x, y, pl, pcb, pcr, 0, 0, 0, BLOCK_INTRA);
        return 0;
    }

    let w = enc.com.b_width << enc.com.block_max_depth;
    let h = enc.com.b_height << enc.com.block_max_depth;
    let block_w = 1 << (LOG2_MB_SIZE - level);
    let stride = enc.com.current_picture.linesize[0];
    let uvstride = enc.com.current_picture.linesize[1];
    let qpel = i32::from(enc.com.avctx.flags & AV_CODEC_FLAG_QPEL != 0);
    let shift = 1 + qpel;
    let range = MAX_MV >> (1 + qpel);
    let ref_frames = enc.com.ref_frames;
    let block_max_depth = enc.com.block_max_depth;
    let nb_planes = enc.com.nb_planes;
    let chroma_h_shift = enc.com.chroma_h_shift;
    let chroma_v_shift = enc.com.chroma_v_shift;

    let mut p = [[0i32; 2]; 10];
    p[1] = [left.mx as i32, left.my as i32];
    p[2] = [top.mx as i32, top.my as i32];
    p[3] = [tr.mx as i32, tr.my as i32];

    // Motion-estimation context setup (snowenc.c encode_q_branch).
    enc.m.s.c.mb_stride = 2;
    enc.m.s.c.mb_x = 0;
    enc.m.s.c.mb_y = 0;
    enc.m.s.me.skip = 0;
    enc.m.s.me.penalty_factor =
        get_penalty_factor(enc.lambda, enc.lambda2, enc.m.s.me.avctx_me_cmp);
    enc.m.s.me.sub_penalty_factor =
        get_penalty_factor(enc.lambda, enc.lambda2, enc.m.s.me.avctx_me_sub_cmp);
    enc.m.s.me.mb_penalty_factor =
        get_penalty_factor(enc.lambda, enc.lambda2, enc.m.s.me.avctx_mb_cmp);
    enc.m.s.f_code = 1;
    enc.m.s.me.current_mv_penalty = enc.m.s.me.mv_penalty[1].to_vec();
    enc.m.s.me.xmin = -x * block_w - 16 + 3;
    enc.m.s.me.ymin = -y * block_w - 16 + 3;
    enc.m.s.me.xmax = -(x + 1) * block_w + (w << (LOG2_MB_SIZE - block_max_depth)) + 16 - 3;
    enc.m.s.me.ymax = -(y + 1) * block_w + (h << (LOG2_MB_SIZE - block_max_depth)) + 16 - 3;
    enc.m.s.me.xmin = enc.m.s.me.xmin.max(-range);
    enc.m.s.me.xmax = enc.m.s.me.xmax.min(range);
    enc.m.s.me.ymin = enc.m.s.me.ymin.max(-range);
    enc.m.s.me.ymax = enc.m.s.me.ymax.min(range);

    if p[1][0] > (enc.m.s.me.xmax << shift) {
        p[1][0] = enc.m.s.me.xmax << shift;
    }
    if p[1][1] > (enc.m.s.me.ymax << shift) {
        p[1][1] = enc.m.s.me.ymax << shift;
    }
    if p[2][0] > (enc.m.s.me.xmax << shift) {
        p[2][0] = enc.m.s.me.xmax << shift;
    }
    if p[2][1] > (enc.m.s.me.ymax << shift) {
        p[2][1] = enc.m.s.me.ymax << shift;
    }
    if p[3][0] < (enc.m.s.me.xmin * (1 << shift)) {
        p[3][0] = enc.m.s.me.xmin * (1 << shift);
    }
    if p[3][0] > (enc.m.s.me.xmax << shift) {
        p[3][0] = enc.m.s.me.xmax << shift;
    }
    if p[3][1] > (enc.m.s.me.ymax << shift) {
        p[3][1] = enc.m.s.me.ymax << shift;
    }
    p[4][0] = mid_pred(p[1][0], p[2][0], p[3][0]);
    p[4][1] = mid_pred(p[1][1], p[2][1], p[3][1]);
    if y == 0 {
        enc.m.s.me.pred_x = p[1][0];
        enc.m.s.me.pred_y = p[1][1];
    } else {
        enc.m.s.me.pred_x = p[4][0];
        enc.m.s.me.pred_y = p[4][1];
    }

    // Motion-estimation loop over the reference frames.
    let mut score = i32::MAX;
    let mut best_ref = 0;
    let mut mx = 0;
    let mut my = 0;
    for ref_idx in 0..ref_frames {
        {
            let com = &enc.com;
            let me = &mut enc.m.s.me;
            let mstride = me.stride;
            let muvstride = me.uvstride;
            let ch = com.chroma_h_shift;
            let offset = [
                (block_w * y) as isize * mstride as isize + (block_w * x) as isize,
                ((block_w * y) as isize * muvstride as isize + (block_w * x) as isize) >> ch,
                ((block_w * y) as isize * muvstride as isize + (block_w * x) as isize) >> ch,
            ];
            for i in 0..3 {
                me.src[0][i] = current_data[i];
                let ref_off = com.last_picture[ref_idx as usize]
                    .as_ref()
                    .map(|f| f.data_off[i])
                    .unwrap_or(0);
                me.refp[0][i] = (ref_off as isize + offset[i]) as usize;
                me.ref_buf[i] = com.last_picture[ref_idx as usize]
                    .as_ref()
                    .map(|f| f.data[i].clone())
                    .unwrap_or_default();
            }
        }
        let mut ref_mx = 0i32;
        let mut ref_my = 0i32;
        let mut ref_score = ff_epzs_motion_search(
            &mut enc.m.s,
            &mut ref_mx,
            &mut ref_my,
            &mut p,
            0,
            0,
            &last_mv,
            (1 << 16) >> shift,
            level - LOG2_MB_SIZE + 4,
            block_w,
        );
        let sub = enc.m.s.me.sub_motion_search.unwrap();
        ref_score = sub(
            &mut enc.m.s,
            &mut ref_mx,
            &mut ref_my,
            ref_score,
            0,
            0,
            level - LOG2_MB_SIZE + 4,
            block_w,
        );
        ref_score = ff_get_mb_score(
            &mut enc.m.s,
            ref_mx,
            ref_my,
            0,
            0,
            level - LOG2_MB_SIZE + 4,
            block_w,
            0,
        );
        ref_score += 2 * av_log2((2 * ref_idx) as u32) * enc.m.s.me.penalty_factor;
        if enc.com.ref_mvs[ref_idx as usize].is_some() {
            let index = ((x + y * w) << (block_max_depth - level)) as usize;
            if let Some(mvs) = enc.com.ref_mvs[ref_idx as usize].as_mut() {
                mvs[index][0] = ref_mx as i16;
                mvs[index][1] = ref_my as i16;
            }
            if let Some(scores) = enc.com.ref_scores[ref_idx as usize].as_mut() {
                scores[index] = ref_score as u32;
            }
        }
        if score > ref_score {
            score = ref_score;
            best_ref = ref_idx;
            mx = ref_mx;
            my = ref_my;
        }
    }

    // Inter (pc) scratch encoding.
    let base_bits = enc.com.c.get_rac_count() - 8 * (enc.com.c.bytestream - enc.com.c.bytestream_start) as i32;
    let pbbak = enc.com.c.bytestream;
    let pbbak_start = enc.com.c.bytestream_start;
    let mut pc = enc.com.c.scratch(1024);
    let mut p_state = enc.com.block_state.clone();
    if level != block_max_depth {
        put_rac(&mut pc, &mut p_state[4 + s_context as usize], 1);
    }
    put_rac(
        &mut pc,
        &mut p_state[1 + left.type_ as usize + top.type_ as usize],
        0,
    );
    if ref_frames > 1 {
        put_symbol(
            &mut pc,
            &mut p_state[128 + 1024 + 32 * ref_context as usize..],
            best_ref,
            false,
        );
    }
    let mut pmx = 0;
    let mut pmy = 0;
    pred_mv(&enc.com, &mut pmx, &mut pmy, best_ref, &left, &top, &tr);
    put_symbol(
        &mut pc,
        &mut p_state[128 + 32 * (mx_context + 16 * i32::from(best_ref != 0)) as usize..],
        mx - pmx,
        true,
    );
    put_symbol(
        &mut pc,
        &mut p_state[128 + 32 * (my_context + 16 * i32::from(best_ref != 0)) as usize..],
        my - pmy,
        true,
    );
    let p_len = pc.bytestream - pc.bytestream_start;
    score += (enc.lambda2 * (pc.get_rac_count() - base_bits)) >> FF_LAMBDA_SHIFT;

    let block_s = block_w * block_w;
    let sum = pix_sum(&enc.com.input_picture.data[0], current_data[0], stride, block_w, block_w);
    let l = (sum + block_s / 2) / block_s;
    let mut iscore =
        pix_norm1(&enc.com.input_picture.data[0], current_data[0], stride, block_w)
            - 2 * l * sum
            + l * l * block_s;
    let (mut cb, mut cr) = (0, 0);
    if nb_planes > 2 {
        let block_s2 = (block_w * block_w) >> (chroma_h_shift + chroma_v_shift);
        let sum1 = pix_sum(
            &enc.com.input_picture.data[1],
            current_data[1],
            uvstride,
            block_w >> chroma_h_shift,
            block_w >> chroma_v_shift,
        );
        cb = (sum1 + block_s2 / 2) / block_s2;
        let sum2 = pix_sum(
            &enc.com.input_picture.data[2],
            current_data[2],
            uvstride,
            block_w >> chroma_h_shift,
            block_w >> chroma_v_shift,
        );
        cr = (sum2 + block_s2 / 2) / block_s2;
    }

    // Intra (ic) scratch encoding.
    let mut ic = enc.com.c.scratch(1024);
    let mut i_state = enc.com.block_state.clone();
    if level != block_max_depth {
        put_rac(&mut ic, &mut i_state[4 + s_context as usize], 1);
    }
    put_rac(
        &mut ic,
        &mut i_state[1 + left.type_ as usize + top.type_ as usize],
        1,
    );
    put_symbol(&mut ic, &mut i_state[32..], l - pl, true);
    if nb_planes > 2 {
        put_symbol(&mut ic, &mut i_state[64..], cb - pcb, true);
        put_symbol(&mut ic, &mut i_state[96..], cr - pcr, true);
    }
    let i_len = ic.bytestream - ic.bytestream_start;
    iscore += (enc.lambda2 * (ic.get_rac_count() - base_bits)) >> FF_LAMBDA_SHIFT;

    if level == 0 {
        let varc = iscore >> 8;
        let vard = score >> 8;
        if vard <= 64 || vard < varc {
            let d = ff_sqrt(vard as u32).wrapping_sub(ff_sqrt(varc as u32)) as i32;
            enc.m.s.me.scene_change_score = enc.m.s.me.scene_change_score.wrapping_add(d);
        } else {
            enc.m.s.me.scene_change_score =
                enc.m.s.me.scene_change_score.wrapping_add(enc.m.s.c.qscale);
        }
    }

    if level != block_max_depth {
        put_rac(&mut enc.com.c, &mut enc.com.block_state[4 + s_context as usize], 0);
        let score2 = encode_q_branch(enc, level + 1, 2 * x, 2 * y)
            + encode_q_branch(enc, level + 1, 2 * x + 1, 2 * y)
            + encode_q_branch(enc, level + 1, 2 * x, 2 * y + 1)
            + encode_q_branch(enc, level + 1, 2 * x + 1, 2 * y + 1)
            + (enc.lambda2 >> FF_LAMBDA_SHIFT);
        if score2 < score && score2 < iscore {
            return score2;
        }
    }

    if iscore < score {
        pred_mv(&enc.com, &mut pmx, &mut pmy, 0, &left, &top, &tr);
        enc.com.c.commit(&ic, pbbak, pbbak_start, i_len);
        set_blocks(&mut enc.com, level, x, y, l, cb, cr, pmx, pmy, 0, BLOCK_INTRA);
        enc.com.block_state.copy_from_slice(&i_state);
        iscore
    } else {
        enc.com.c.commit(&pc, pbbak, pbbak_start, p_len);
        set_blocks(&mut enc.com, level, x, y, pl, pcb, pcr, mx, my, best_ref, 0);
        enc.com.block_state.copy_from_slice(&p_state);
        score
    }
}

/// `encode_q_branch2` (snowenc.c) — the bitstream-only rewrite used when
/// `motion_est == FF_ME_ITER` (the block decisions are already in
/// `s->block`).
fn encode_q_branch2(s: &mut SnowContext, level: i32, x: i32, y: i32) {
    let (b, left, top, tl, tr, pl, pcb, pcr, ref_context, mx_context, my_context, s_context) = {
        let w = s.b_width << s.block_max_depth;
        let rem_depth = s.block_max_depth - level;
        let index = ((x + y * w) << rem_depth) as usize;
        let trx = (x + 1) << rem_depth;
        let b = s.block[index];
        let blk = |i: isize| -> BlockNode {
            if i >= 0 {
                s.block.get(i as usize).copied().unwrap_or_else(null_block)
            } else {
                null_block()
            }
        };
        let left = if x != 0 { blk(index as isize - 1) } else { null_block() };
        let top = if y != 0 { blk(index as isize - w as isize) } else { null_block() };
        let tl = if y != 0 && x != 0 { blk(index as isize - w as isize - 1) } else { left };
        let tr = if y != 0 && trx < w && ((x & 1) == 0 || level == 0) {
            blk(index as isize - w as isize + (1 << rem_depth) as isize)
        } else {
            tl
        };
        let pl = left.color[0] as i32;
        let pcb = left.color[1] as i32;
        let pcr = left.color[2] as i32;
        let ref_context =
            av_log2((2 * left.ref_ as i32) as u32) + av_log2((2 * top.ref_ as i32) as u32);
        let mx_context = av_log2((2 * ffabs_i32(left.mx as i32 - top.mx as i32)) as u32)
            + 16 * i32::from(b.ref_ != 0);
        let my_context = av_log2((2 * ffabs_i32(left.my as i32 - top.my as i32)) as u32)
            + 16 * i32::from(b.ref_ != 0);
        let s_context = 2 * left.level as i32 + 2 * top.level as i32 + tl.level as i32 + tr.level as i32;
        (b, left, top, tl, tr, pl, pcb, pcr, ref_context, mx_context, my_context, s_context)
    };

    if s.keyframe != 0 {
        set_blocks(s, level, x, y, pl, pcb, pcr, 0, 0, 0, BLOCK_INTRA);
        return;
    }

    let w = s.b_width << s.block_max_depth;
    let rem_depth = s.block_max_depth - level;
    let index = ((x + y * w) << rem_depth) as usize;
    let block_max_depth = s.block_max_depth;

    if level != block_max_depth {
        let same = same_block(&b, &s.block[index + 1])
            && same_block(&b, &s.block[index + w as usize])
            && same_block(&b, &s.block[index + w as usize + 1]);
        if same {
            put_rac(&mut s.c, &mut s.block_state[4 + s_context as usize], 1);
        } else {
            put_rac(&mut s.c, &mut s.block_state[4 + s_context as usize], 0);
            encode_q_branch2(s, level + 1, 2 * x, 2 * y);
            encode_q_branch2(s, level + 1, 2 * x + 1, 2 * y);
            encode_q_branch2(s, level + 1, 2 * x, 2 * y + 1);
            encode_q_branch2(s, level + 1, 2 * x + 1, 2 * y + 1);
            return;
        }
    }

    let mut pmx = 0;
    let mut pmy = 0;
    if b.type_ & BLOCK_INTRA != 0 {
        pred_mv(s, &mut pmx, &mut pmy, 0, &left, &top, &tr);
        put_rac(
            &mut s.c,
            &mut s.block_state[1 + (left.type_ & 1) as usize + (top.type_ & 1) as usize],
            1,
        );
        put_symbol(&mut s.c, &mut s.block_state[32..], b.color[0] as i32 - pl, true);
        if s.nb_planes > 2 {
            put_symbol(&mut s.c, &mut s.block_state[64..], b.color[1] as i32 - pcb, true);
            put_symbol(&mut s.c, &mut s.block_state[96..], b.color[2] as i32 - pcr, true);
        }
        set_blocks(
            s, level, x, y,
            b.color[0] as i32, b.color[1] as i32, b.color[2] as i32,
            pmx, pmy, 0, BLOCK_INTRA,
        );
    } else {
        pred_mv(s, &mut pmx, &mut pmy, b.ref_ as i32, &left, &top, &tr);
        put_rac(
            &mut s.c,
            &mut s.block_state[1 + (left.type_ & 1) as usize + (top.type_ & 1) as usize],
            0,
        );
        if s.ref_frames > 1 {
            put_symbol(
                &mut s.c,
                &mut s.block_state[128 + 1024 + 32 * ref_context as usize..],
                b.ref_ as i32,
                false,
            );
        }
        put_symbol(
            &mut s.c,
            &mut s.block_state[128 + 32 * mx_context as usize..],
            b.mx as i32 - pmx,
            true,
        );
        put_symbol(
            &mut s.c,
            &mut s.block_state[128 + 32 * my_context as usize..],
            b.my as i32 - pmy,
            true,
        );
        set_blocks(s, level, x, y, pl, pcb, pcr, b.mx as i32, b.my as i32, b.ref_ as i32, 0);
    }
}

/// `get_dc` (snowenc.c) — the intra (black) DC prediction of one block:
/// the neighbours' OBMC contribution.  Returns the clipped DC.
fn get_dc(enc: &mut SnowEncContext, mb_x: i32, mb_y: i32, plane_index: usize) -> i32 {
    let block_size = MB_SIZE >> enc.com.block_max_depth;
    let block_w = if plane_index != 0 { block_size >> enc.com.chroma_h_shift } else { block_size };
    let block_h = if plane_index != 0 { block_size >> enc.com.chroma_v_shift } else { block_size };
    let obmc: &[u8] = if plane_index != 0 {
        OBMC_TAB[(enc.com.block_max_depth + enc.com.chroma_h_shift) as usize]
    } else {
        OBMC_TAB[enc.com.block_max_depth as usize]
    };
    let obmc_stride = if plane_index != 0 { (2 * block_size) >> enc.com.chroma_h_shift } else { 2 * block_size };
    let ref_stride = enc.com.current_picture.linesize[plane_index.min(2)];
    let src_off = enc.com.input_picture.data_off[plane_index.min(2)];
    let dst_base = plane_index as i32 * block_size * block_size * 4;
    let b_stride = enc.com.b_width << enc.com.block_max_depth;
    let w = enc.com.plane[plane_index.min(2)].width;
    let h = enc.com.plane[plane_index.min(2)].height;
    let index = (mb_x + mb_y * b_stride) as usize;
    let backup = enc.com.block[index];
    let mut ab = 0i32;
    let mut aa = 0i32;

    enc.com.block[index].type_ |= BLOCK_INTRA;
    enc.com.block[index].color[plane_index.min(2)] = 0;
    let dst_len = (obmc_stride * obmc_stride).max(0) as usize;
    for v in enc.obmc_scratchpad.iter_mut().skip(dst_base.max(0) as usize).take(dst_len) {
        *v = 0;
    }

    for i in 0..4 {
        let mb_x2 = mb_x + (i & 1) - 1;
        let mb_y2 = mb_y + (i >> 1) - 1;
        let x = block_w * mb_x2 + block_w / 2;
        let y = block_h * mb_y2 + block_h / 2;
        let dst_off = dst_base + (i & 1) * block_w + (i >> 1) * obmc_stride * block_h;
        {
            let pc = pred_ctx!(enc.com);
            let scratchbuf = &mut enc.com.scratchbuf;
            let emu = &mut enc.emu_edge_buffer;
            add_yblock(
                &pc, &mut enc.obmc_scratchpad, dst_off as usize, None, 0, scratchbuf, emu, obmc,
                x, y, block_w, block_h, w, h, obmc_stride, ref_stride, obmc_stride, mb_x2, mb_y2,
                false, false, plane_index,
            );
        }
        let src = &enc.com.input_picture.data[plane_index.min(2)];
        for y2 in y.max(0)..h.min(y + block_h) {
            for x2 in x.max(0)..w.min(x + block_w) {
                let col = x2 - (block_w * mb_x - block_w / 2);
                let row = y2 - (block_h * mb_y - block_h / 2);
                let idx = col + row * obmc_stride;
                let mut obmc_v = obmc.get(idx as usize).copied().unwrap_or(0) as i32;
                if y < 0 {
                    obmc_v += obmc.get((idx + block_h * obmc_stride) as usize).copied().unwrap_or(0) as i32;
                }
                if x < 0 {
                    obmc_v += obmc.get((idx + block_w) as usize).copied().unwrap_or(0) as i32;
                }
                if y + block_h > h && row - block_h >= 0 {
                    obmc_v += obmc.get((idx - block_h * obmc_stride) as usize).copied().unwrap_or(0) as i32;
                }
                if x + block_w > w && col - block_w >= 0 {
                    obmc_v += obmc.get((idx - block_w) as usize).copied().unwrap_or(0) as i32;
                }
                // C reads/writes `dst[index]` where `dst` is the *plane base*
                // (no per-quadrant `i` offset); `index` already locates the
                // pixel.  `dst_off` (used for the add_yblock call above)
                // additionally carries the `(i&1)*block_w + (i>>1)*...`
                // quadrant origin, so it must NOT be added here.
                let o = dst_base as usize + idx as usize;
                let d = -enc.obmc_scratchpad.get(o).copied().unwrap_or(0) as i32 + (1 << (FRAC_BITS - 1));
                if o < enc.obmc_scratchpad.len() {
                    enc.obmc_scratchpad[o] = d as i16;
                }
                let src_v = src
                    .get(src_off + x2 as usize + y2 as usize * ref_stride as usize)
                    .copied()
                    .unwrap_or(0) as i32;
                ab += (src_v - (d >> FRAC_BITS)) * obmc_v;
                aa += obmc_v * obmc_v;
            }
        }
    }
    enc.com.block[index] = backup;
    if aa == 0 {
        return 0;
    }
    av_clip_uint8(rounded_div((ab as i64) << LOG2_OBMC_MAX, aa as i64) as i32) as i32
}

/// `get_block_rd` (snowenc.c) — the RD cost of one block with the current
/// `s->block[...]` decision (OBMC blend + distortion + rate).
fn get_block_rd(
    enc: &mut SnowEncContext,
    mb_x: i32,
    mb_y: i32,
    plane_index: usize,
    obmc_edged: &[[u8; MB_SIZE as usize * 2]; MB_SIZE as usize * 2],
) -> i32 {
    let block_size = MB_SIZE >> enc.com.block_max_depth;
    let block_w = if plane_index != 0 { block_size >> enc.com.chroma_h_shift } else { block_size };
    let block_h = if plane_index != 0 { block_size >> enc.com.chroma_v_shift } else { block_size };
    let obmc_stride = if plane_index != 0 { (2 * block_size) >> enc.com.chroma_h_shift } else { 2 * block_size };
    let ref_stride = enc.com.current_picture.linesize[plane_index.min(2)];
    let w = enc.com.plane[plane_index.min(2)].width;
    let h = enc.com.plane[plane_index.min(2)].height;
    let b_stride = enc.com.b_width << enc.com.block_max_depth;
    let b_height = enc.com.b_height << enc.com.block_max_depth;
    let block_idx = (mb_x + mb_y * b_stride) as usize;
    let block_node = enc.com.block[block_idx];
    let penalty_factor = get_penalty_factor(enc.lambda, enc.lambda2, enc.com.avctx.me_cmp);
    let sx = block_w * mb_x - block_w / 2;
    let sy = block_h * mb_y - block_h / 2;
    let mut x0 = 0.max(-sx);
    let mut y0 = 0.max(-sy);
    let mut x1 = (block_w * 2).min(w - sx);
    let mut y1 = (block_h * 2).min(h - sy);
    let src_off = enc.com.input_picture.data_off[plane_index.min(2)];
    let dst_off = enc.com.current_picture.data_off[plane_index.min(2)];
    let pred_base = plane_index as i32 * block_size * block_size * 4;
    let me_cmp = enc.m.s.me.me_cmp[0];
    let me_cmp_w97 = enc.com.avctx.me_cmp == FF_CMP_W97;
    let me_cmp_w53 = enc.com.avctx.me_cmp == FF_CMP_W53;

    // ff_snow_pred_block(s, cur, tmp, ref_stride, sx, sy, block_w*2, block_h*2, &s->block[...], plane_index, w, h)
    {
        let pc = pred_ctx!(enc.com);
        let cur = &mut enc.com.scratchbuf;
        let tmp = &mut enc.emu_edge_buffer;
        pred_block(
            &pc, cur, 0, tmp, ref_stride, sx, sy, block_w * 2, block_h * 2, block_node,
            plane_index, w, h,
        );
    }
    // OBMC blend into the current picture.
    {
        let cur = &enc.com.scratchbuf;
        let pred = &enc.obmc_scratchpad;
        let dst = &mut enc.com.current_picture.data[plane_index.min(2)];
        for y in y0..y1 {
            let obmc1 = &obmc_edged[y as usize];
            let pred1 = &pred[pred_base.max(0) as usize + y as usize * obmc_stride as usize..];
            let cur1 = &cur[y as usize * ref_stride as usize..];
            let dst1_off = dst_off as isize + sx as isize + (sy + y) as isize * ref_stride as isize;
            for x in x0..x1 {
                let v = (cur1[x as usize] as i32 * obmc1[x as usize] as i32
                    + (1 << (LOG2_OBMC_MAX - FRAC_BITS - 1)))
                    >> (LOG2_OBMC_MAX - FRAC_BITS);
                let v = (v + pred1[x as usize] as i32) >> FRAC_BITS;
                let v = if v & !255 != 0 { !(v >> 31) } else { v };
                let o = (dst1_off + x as isize) as usize;
                if o < dst.len() {
                    dst[o] = v as u8;
                }
            }
        }
        // copy the regions where obmc[] = (1<<LOG2_OBMC_MAX)
        if (mb_x == 0 || mb_x == b_stride - 1) && (mb_y == 0 || mb_y == b_height - 1) {
            if mb_x == 0 {
                x1 = x1.min(block_w);
            } else {
                x0 = x0.max(block_w);
            }
            if mb_y == 0 {
                y1 = y1.min(block_h);
            } else {
                y0 = y0.max(block_h);
            }
            x0 = x0.min(x1);
            for y in y0..y1 {
                let soff = (x0 + y * ref_stride) as usize;
                let doff = (dst_off as isize + sx as isize + x0 as isize
                    + (sy + y) as isize * ref_stride as isize) as usize;
                let n = (x1 - x0) as usize;
                if doff + n <= dst.len() && soff + n <= cur.len() {
                    dst[doff..doff + n].copy_from_slice(&cur[soff..soff + n]);
                }
            }
        }
    }
    // Distortion.
    let distortion = {
        let src = &enc.com.input_picture.data[plane_index.min(2)];
        let dst = &enc.com.current_picture.data[plane_index.min(2)];
        let off = src_off as isize + sx as isize + sy as isize * ref_stride as isize;
        let doff = dst_off as isize + sx as isize + sy as isize * ref_stride as isize;
        if block_w == 16 {
            if me_cmp_w97 {
                ff_w97_32_c(&src[off.max(0) as usize..], &dst[doff.max(0) as usize..], ref_stride, 32)
            } else if me_cmp_w53 {
                ff_w53_32_c(&src[off.max(0) as usize..], &dst[doff.max(0) as usize..], ref_stride, 32)
            } else {
                let mut d = 0;
                for i in 0..4 {
                    let o = off + 16 * (i & 1) + (16 * (i >> 1)) * ref_stride as isize;
                    let doo = doff + 16 * (i & 1) + (16 * (i >> 1)) * ref_stride as isize;
                    d += me_cmp.unwrap()(None, &src[o.max(0) as usize..], &dst[doo.max(0) as usize..], ref_stride as isize, 16);
                }
                d
            }
        } else {
            me_cmp.unwrap()(None, &src[off.max(0) as usize..], &dst[doff.max(0) as usize..], ref_stride as isize, block_w * 2)
        }
    };
    // Rate.
    let mut rate = 0;
    if plane_index == 0 {
        for i in 0..4 {
            rate += get_block_bits(&enc.com, mb_x + (i & 1) - (i >> 1), mb_y + (i >> 1), 1);
        }
        if mb_x == b_stride - 2 {
            rate += get_block_bits(&enc.com, mb_x + 1, mb_y + 1, 1);
        }
    }
    distortion + rate * penalty_factor
}

/// `get_4block_rd` (snowenc.c) — the RD cost of a 2x2 group of 8x8 blocks
/// (the 4MV path).
fn get_4block_rd(enc: &mut SnowEncContext, mb_x: i32, mb_y: i32, plane_index: usize) -> i32 {
    let block_size = MB_SIZE >> enc.com.block_max_depth;
    let block_w = if plane_index != 0 { block_size >> enc.com.chroma_h_shift } else { block_size };
    let block_h = if plane_index != 0 { block_size >> enc.com.chroma_v_shift } else { block_size };
    let obmc: &[u8] = if plane_index != 0 {
        OBMC_TAB[(enc.com.block_max_depth + enc.com.chroma_h_shift) as usize]
    } else {
        OBMC_TAB[enc.com.block_max_depth as usize]
    };
    let obmc_stride = if plane_index != 0 { (2 * block_size) >> enc.com.chroma_h_shift } else { 2 * block_size };
    let ref_stride = enc.com.current_picture.linesize[plane_index.min(2)];
    let src_off = enc.com.input_picture.data_off[plane_index.min(2)];
    let dst_off = enc.com.current_picture.data_off[plane_index.min(2)];
    let b_stride = enc.com.b_width << enc.com.block_max_depth;
    let w = enc.com.plane[plane_index.min(2)].width;
    let h = enc.com.plane[plane_index.min(2)].height;
    let mut distortion = 0;
    let mut rate = 0;
    let penalty_factor = get_penalty_factor(enc.lambda, enc.lambda2, enc.com.avctx.me_cmp);
    let mut zero_dst = vec![0i16; 4096];

    for i in 0..9 {
        let mb_x2 = mb_x + (i % 3) - 1;
        let mb_y2 = mb_y + (i / 3) - 1;
        let x = block_w * mb_x2 + block_w / 2;
        let y = block_h * mb_y2 + block_h / 2;
        {
            let pc = pred_ctx!(enc.com);
            let dst = &mut enc.com.current_picture.data[plane_index.min(2)];
            let scratchbuf = &mut enc.com.scratchbuf;
            let emu = &mut enc.emu_edge_buffer;
            add_yblock(
                &pc, &mut zero_dst, 0, Some(dst), dst_off, scratchbuf, emu, obmc, x, y, block_w,
                block_h, w, h, 0, ref_stride, obmc_stride, mb_x2, mb_y2, true, true, plane_index,
            );
        }
        // skip the outside stuff
        {
            let dst = &mut enc.com.current_picture.data[plane_index.min(2)];
            let src = &enc.com.input_picture.data[plane_index.min(2)];
            for y2 in y..0 {
                let d = dst_off as isize + x as isize + y2 as isize * ref_stride as isize;
                let s = src_off as isize + x as isize + y2 as isize * ref_stride as isize;
                let n = block_w as usize;
                if d >= 0 && s >= 0 {
                    dst[d as usize..d as usize + n].copy_from_slice(&src[s as usize..s as usize + n]);
                }
            }
            for y2 in h..y + block_h {
                let d = dst_off as isize + x as isize + y2 as isize * ref_stride as isize;
                let s = src_off as isize + x as isize + y2 as isize * ref_stride as isize;
                let n = block_w as usize;
                if d >= 0 && s >= 0 {
                    dst[d as usize..d as usize + n].copy_from_slice(&src[s as usize..s as usize + n]);
                }
            }
            if x < 0 {
                for y2 in y..y + block_h {
                    let d = dst_off as isize + x as isize + y2 as isize * ref_stride as isize;
                    let s = src_off as isize + x as isize + y2 as isize * ref_stride as isize;
                    let n = (-x) as usize;
                    if d >= 0 && s >= 0 {
                        dst[d as usize..d as usize + n].copy_from_slice(&src[s as usize..s as usize + n]);
                    }
                }
            }
            if x + block_w > w {
                for y2 in y..y + block_h {
                    let d = dst_off as isize + w as isize + y2 as isize * ref_stride as isize;
                    let s = src_off as isize + w as isize + y2 as isize * ref_stride as isize;
                    let n = (x + block_w - w) as usize;
                    if d >= 0 && s >= 0 {
                        dst[d as usize..d as usize + n].copy_from_slice(&src[s as usize..s as usize + n]);
                    }
                }
            }
        }
        {
            let src = &enc.com.input_picture.data[plane_index.min(2)];
            let dst = &enc.com.current_picture.data[plane_index.min(2)];
            let me_cmp = enc.m.s.me.me_cmp[usize::from(block_w == 8)];
            let o = src_off as isize + x as isize + y as isize * ref_stride as isize;
            let doo = dst_off as isize + x as isize + y as isize * ref_stride as isize;
            distortion += me_cmp.unwrap()(None, &src[o.max(0) as usize..], &dst[doo.max(0) as usize..], ref_stride as isize, block_h);
        }
    }

    if plane_index == 0 {
        let b_idx = (mb_x + mb_y * b_stride) as usize;
        let b = enc.com.block[b_idx];
        let merged = same_block(&b, &enc.com.block[b_idx + 1])
            && same_block(&b, &enc.com.block[b_idx + b_stride as usize])
            && same_block(&b, &enc.com.block[b_idx + b_stride as usize + 1]);
        if merged {
            rate = get_block_bits(&enc.com, mb_x, mb_y, 2);
        }
        const DXY: [[i32; 2]; 9] = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [2, 1], [-1, 2], [0, 2], [1, 2]];
        // C `for(i=merged?4:0; i<9; i++)`: when the 2x2 group is merged the
        // four member blocks are already counted by the w=2 call above.
        if merged { rate = get_block_bits(&enc.com, mb_x, mb_y, 2); }
        for i in usize::from(merged) * 4..9 {
            rate += get_block_bits(&enc.com, mb_x + DXY[i][0], mb_y + DXY[i][1], 1);
        }
    }
    distortion + rate * penalty_factor
}

/// `check_block_intra` (snowenc.c).
fn check_block_intra(
    enc: &mut SnowEncContext,
    mb_x: i32,
    mb_y: i32,
    p: [i32; 3],
    obmc_edged: &[[u8; MB_SIZE as usize * 2]; MB_SIZE as usize * 2],
    best_rd: &mut i32,
) -> bool {
    let b_stride = enc.com.b_width << enc.com.block_max_depth;
    let index = (mb_x + mb_y * b_stride) as usize;
    let backup = enc.com.block[index];
    enc.com.block[index].color[0] = p[0] as u8;
    enc.com.block[index].color[1] = p[1] as u8;
    enc.com.block[index].color[2] = p[2] as u8;
    enc.com.block[index].type_ |= BLOCK_INTRA;
    let rd = get_block_rd(enc, mb_x, mb_y, 0, obmc_edged) + enc.intra_penalty;
    if rd < *best_rd {
        *best_rd = rd;
        true
    } else {
        enc.com.block[index] = backup;
        false
    }
}

/// `check_block_inter` (snowenc.c).
fn check_block_inter(
    enc: &mut SnowEncContext,
    mb_x: i32,
    mb_y: i32,
    p0: i32,
    p1: i32,
    obmc_edged: &[[u8; MB_SIZE as usize * 2]; MB_SIZE as usize * 2],
    best_rd: &mut i32,
) -> bool {
    let b_stride = enc.com.b_width << enc.com.block_max_depth;
    let index = (mb_x + mb_y * b_stride) as usize;
    let backup = enc.com.block[index];
    let value = enc
        .me_cache_generation
        .wrapping_add((p0 >> 10) as u32)
        .wrapping_add((p1 * (1 << 6)) as u32)
        .wrapping_add((enc.com.block[index].ref_ as u32) << 12);
    let cache_index = ((p0 + 31 * p1) & (ME_CACHE_SIZE as i32 - 1)) as usize;
    if enc.me_cache[cache_index] == value {
        return false;
    }
    enc.me_cache[cache_index] = value;
    enc.com.block[index].mx = p0 as i16;
    enc.com.block[index].my = p1 as i16;
    enc.com.block[index].type_ &= !BLOCK_INTRA;
    let rd = get_block_rd(enc, mb_x, mb_y, 0, obmc_edged);
    if rd < *best_rd {
        *best_rd = rd;
        true
    } else {
        enc.com.block[index] = backup;
        false
    }
}

/// `check_4block_inter` (snowenc.c).
fn check_4block_inter(
    enc: &mut SnowEncContext,
    mb_x: i32,
    mb_y: i32,
    p0: i32,
    p1: i32,
    ref_: i32,
    best_rd: &mut i32,
) -> bool {
    let b_stride = enc.com.b_width << enc.com.block_max_depth;
    let index = (mb_x + mb_y * b_stride) as usize;
    let bs = b_stride as usize;
    let backup = [
        enc.com.block[index],
        enc.com.block[index + 1],
        enc.com.block[index + bs],
        enc.com.block[index + bs + 1],
    ];
    let value = enc
        .me_cache_generation
        .wrapping_add((p0 >> 10) as u32)
        .wrapping_add((p1 << 6) as u32)
        .wrapping_add((enc.com.block[index].ref_ as u32) << 12);
    let cache_index = ((p0 + 31 * p1) & (ME_CACHE_SIZE as i32 - 1)) as usize;
    if enc.me_cache[cache_index] == value {
        return false;
    }
    enc.me_cache[cache_index] = value;
    enc.com.block[index].mx = p0 as i16;
    enc.com.block[index].my = p1 as i16;
    enc.com.block[index].ref_ = ref_ as u8;
    enc.com.block[index].type_ &= !BLOCK_INTRA;
    let bv = enc.com.block[index];
    enc.com.block[index + 1] = bv;
    enc.com.block[index + bs] = bv;
    enc.com.block[index + bs + 1] = bv;
    let rd = get_4block_rd(enc, mb_x, mb_y, 0);
    if rd < *best_rd {
        *best_rd = rd;
        true
    } else {
        enc.com.block[index] = backup[0];
        enc.com.block[index + 1] = backup[1];
        enc.com.block[index + bs] = backup[2];
        enc.com.block[index + bs + 1] = backup[3];
        false
    }
}

/// `iterative_me` (snowenc.c) — the `motion_est == FF_ME_ITER` path.
fn iterative_me(enc: &mut SnowEncContext) {
    let b_width = enc.com.b_width << enc.com.block_max_depth;
    let b_height = enc.com.b_height << enc.com.block_max_depth;
    let b_stride = b_width;
    let mut color = [0i32; 3];

    {
        let r = enc.com.c.clone();
        let state = enc.com.block_state.clone();
        for mb_y in 0..enc.com.b_height {
            for mb_x in 0..enc.com.b_width {
                encode_q_branch(enc, 0, mb_x, mb_y);
            }
        }
        enc.com.c = r;
        enc.com.block_state.copy_from_slice(&state);
    }

    for pass in 0..25 {
        let mut change = 0;
        for mb_y in 0..b_height {
            for mb_x in 0..b_width {
                let index = mb_x + mb_y * b_stride;
                let ius = index as usize;
                let tb = if mb_y != 0 { Some(index - b_stride) } else { None };
                let lb = if mb_x != 0 { Some(index - 1) } else { None };
                let rb = if mb_x + 1 < b_width { Some(index + 1) } else { None };
                let bb = if mb_y + 1 < b_height { Some(index + b_stride) } else { None };
                let tlb = if mb_x != 0 && mb_y != 0 { Some(index - b_stride - 1) } else { None };
                let trb = if mb_x + 1 < b_width && mb_y != 0 { Some(index - b_stride + 1) } else { None };
                let blb = if mb_x != 0 && mb_y + 1 < b_height { Some(index + b_stride - 1) } else { None };
                let brb = if mb_x + 1 < b_width && mb_y + 1 < b_height { Some(index + b_stride + 1) } else { None };
                let b_w = MB_SIZE >> enc.com.block_max_depth;
                let mut obmc_edged = [[0u8; MB_SIZE as usize * 2]; MB_SIZE as usize * 2];

                if pass != 0 && (enc.com.block[ius].type_ & BLOCK_OPT) != 0 {
                    continue;
                }
                enc.com.block[ius].type_ |= BLOCK_OPT;
                let backup = enc.com.block[ius];

                if enc.me_cache_generation == 0 {
                    enc.me_cache = [0; ME_CACHE_SIZE];
                }
                enc.me_cache_generation = enc.me_cache_generation.wrapping_add(1 << 22);

                // obmc_edged setup
                {
                    let obmc = OBMC_TAB[enc.com.block_max_depth as usize];
                    let bw2 = (b_w * 2) as usize;
                    for y in 0..bw2 {
                        obmc_edged[y][..bw2].copy_from_slice(&obmc[y * bw2..y * bw2 + bw2]);
                    }
                    if mb_x == 0 {
                        for y in 0..bw2 {
                            let v = obmc_edged[y][0].wrapping_add(obmc_edged[y][b_w as usize - 1]);
                            for x in 0..b_w as usize {
                                obmc_edged[y][x] = v;
                            }
                        }
                    }
                    if mb_x == b_stride - 1 {
                        for y in 0..bw2 {
                            let v = obmc_edged[y][b_w as usize].wrapping_add(obmc_edged[y][bw2 - 1]);
                            for x in 0..b_w as usize {
                                obmc_edged[y][b_w as usize + x] = v;
                            }
                        }
                    }
                    if mb_y == 0 {
                        for x in 0..bw2 {
                            obmc_edged[0][x] = obmc_edged[0][x].wrapping_add(obmc_edged[b_w as usize - 1][x]);
                        }
                        let row0 = obmc_edged[0];
                        for y in 1..b_w as usize {
                            obmc_edged[y] = row0;
                        }
                    }
                    if mb_y == b_height - 1 {
                        for x in 0..bw2 {
                            obmc_edged[bw2 - 1][x] = obmc_edged[bw2 - 1][x].wrapping_add(obmc_edged[b_w as usize][x]);
                        }
                        let rowl = obmc_edged[bw2 - 1];
                        for y in b_w as usize..bw2 - 1 {
                            obmc_edged[y] = rowl;
                        }
                    }
                }

                // skip stuff outside the picture
                if mb_x == 0 || mb_y == 0 || mb_x == b_width - 1 || mb_y == b_height - 1 {
                    let block_w = MB_SIZE >> enc.com.block_max_depth;
                    let block_h = MB_SIZE >> enc.com.block_max_depth;
                    let sx = block_w * mb_x - block_w / 2;
                    let sy = block_h * mb_y - block_h / 2;
                    let w = enc.com.plane[0].width;
                    let h = enc.com.plane[0].height;
                    let stride = enc.com.current_picture.linesize[0];
                    let src_off = enc.com.input_picture.data_off[0];
                    let dst_off = enc.com.current_picture.data_off[0];
                    let src = &enc.com.input_picture.data[0];
                    let dst = &mut enc.com.current_picture.data[0];
                    for y in sy..0 {
                        let d = dst_off as isize + sx as isize + y as isize * stride as isize;
                        let s = src_off as isize + sx as isize + y as isize * stride as isize;
                        let n = (block_w * 2) as usize;
                        if d >= 0 && s >= 0 {
                            dst[d as usize..d as usize + n].copy_from_slice(&src[s as usize..s as usize + n]);
                        }
                    }
                    for y in h..sy + block_h * 2 {
                        let d = dst_off as isize + sx as isize + y as isize * stride as isize;
                        let s = src_off as isize + sx as isize + y as isize * stride as isize;
                        let n = (block_w * 2) as usize;
                        if d >= 0 && s >= 0 {
                            dst[d as usize..d as usize + n].copy_from_slice(&src[s as usize..s as usize + n]);
                        }
                    }
                    if sx < 0 {
                        for y in sy..sy + block_h * 2 {
                            let d = dst_off as isize + sx as isize + y as isize * stride as isize;
                            let s = src_off as isize + sx as isize + y as isize * stride as isize;
                            let n = (-sx) as usize;
                            if d >= 0 && s >= 0 {
                                dst[d as usize..d as usize + n].copy_from_slice(&src[s as usize..s as usize + n]);
                            }
                        }
                    }
                    if sx + block_w * 2 > w {
                        for y in sy..sy + block_h * 2 {
                            let d = dst_off as isize + w as isize + y as isize * stride as isize;
                            let s = src_off as isize + w as isize + y as isize * stride as isize;
                            let n = (sx + block_w * 2 - w) as usize;
                            if d >= 0 && s >= 0 {
                                dst[d as usize..d as usize + n].copy_from_slice(&src[s as usize..s as usize + n]);
                            }
                        }
                    }
                }

                // intra(black) = neighbours' contribution to the current block
                for i in 0..enc.com.nb_planes {
                    color[i as usize] = get_dc(enc, mb_x, mb_y, i as usize);
                }

                // get previous score (cannot be cached due to OBMC)
                let mut best_rd = i32::MAX;
                if pass > 0 && (enc.com.block[ius].type_ & BLOCK_INTRA) != 0 {
                    let color0 = [
                        enc.com.block[ius].color[0] as i32,
                        enc.com.block[ius].color[1] as i32,
                        enc.com.block[ius].color[2] as i32,
                    ];
                    check_block_intra(enc, mb_x, mb_y, color0, &obmc_edged, &mut best_rd);
                } else {
                    let mx = enc.com.block[ius].mx as i32;
                    let my = enc.com.block[ius].my as i32;
                    check_block_inter(enc, mb_x, mb_y, mx, my, &obmc_edged, &mut best_rd);
                }

                let mut ref_b = enc.com.block[ius];
                let mut ref_rd = best_rd;
                for ref_idx in 0..enc.com.ref_frames {
                    let mvr = |i: isize| -> [i16; 2] {
                        enc.com
                            .ref_mvs[ref_idx as usize]
                            .as_ref()
                            .and_then(|v| v.get((index as isize + i) as usize))
                            .copied()
                            .unwrap_or([0, 0])
                    };
                    let ref_score_cur = enc.com.ref_scores[ref_idx as usize].as_ref().and_then(|v| v.get(index as usize)).copied().unwrap_or(0);
                    let ref_b_ref = ref_b.ref_ as usize;
                    let ref_score_best = enc.com.ref_scores[ref_b_ref].as_ref().and_then(|v| v.get(index as usize)).copied().unwrap_or(0);
                    if ref_score_cur > ref_score_best.wrapping_mul(3) / 2 {
                        continue;
                    }
                    enc.com.block[ius].ref_ = ref_idx as u8;
                    best_rd = i32::MAX;
                    let mvr0 = mvr(0);
                    let mvr_tb = if tb.is_some() { mvr(-(b_stride as isize)) } else { [0, 0] };
                    let mvr_lb = if lb.is_some() { mvr(-1) } else { [0, 0] };
                    let mvr_rb = if rb.is_some() { mvr(1) } else { [0, 0] };
                    let mvr_bb = if bb.is_some() { mvr(b_stride as isize) } else { [0, 0] };
                    drop(mvr);
                    check_block_inter(enc, mb_x, mb_y, mvr0[0] as i32, mvr0[1] as i32, &obmc_edged, &mut best_rd);
                    check_block_inter(enc, mb_x, mb_y, 0, 0, &obmc_edged, &mut best_rd);
                    if tb.is_some() {
                        check_block_inter(enc, mb_x, mb_y, mvr_tb[0] as i32, mvr_tb[1] as i32, &obmc_edged, &mut best_rd);
                    }
                    if lb.is_some() {
                        check_block_inter(enc, mb_x, mb_y, mvr_lb[0] as i32, mvr_lb[1] as i32, &obmc_edged, &mut best_rd);
                    }
                    if rb.is_some() {
                        check_block_inter(enc, mb_x, mb_y, mvr_rb[0] as i32, mvr_rb[1] as i32, &obmc_edged, &mut best_rd);
                    }
                    if bb.is_some() {
                        check_block_inter(enc, mb_x, mb_y, mvr_bb[0] as i32, mvr_bb[1] as i32, &obmc_edged, &mut best_rd);
                    }

                    // fullpel ME
                    loop {
                        let newx = enc.com.block[ius].mx as i32;
                        let newy = enc.com.block[ius].my as i32;
                        let dia_size = if enc.iterative_dia_size != 0 {
                            enc.iterative_dia_size
                        } else {
                            enc.com.avctx.dia_size.max(1)
                        };
                        let mut dia_change = false;
                        for i in 0..dia_size {
                            for j in 0..i {
                                dia_change |= check_block_inter(enc, mb_x, mb_y, newx + 4 * (i - j), newy + 4 * j, &obmc_edged, &mut best_rd);
                                dia_change |= check_block_inter(enc, mb_x, mb_y, newx - 4 * (i - j), newy - 4 * j, &obmc_edged, &mut best_rd);
                                dia_change |= check_block_inter(enc, mb_x, mb_y, newx - 4 * j, newy + 4 * (i - j), &obmc_edged, &mut best_rd);
                                dia_change |= check_block_inter(enc, mb_x, mb_y, newx + 4 * j, newy - 4 * (i - j), &obmc_edged, &mut best_rd);
                            }
                        }
                        if !dia_change {
                            break;
                        }
                    }
                    // subpel ME
                    const SQUARE: [[i32; 2]; 8] = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]];
                    loop {
                        let mut dia_change = false;
                        for i in 0..8 {
                            let mx = enc.com.block[ius].mx as i32 + SQUARE[i][0];
                            let my = enc.com.block[ius].my as i32 + SQUARE[i][1];
                            dia_change |= check_block_inter(enc, mb_x, mb_y, mx, my, &obmc_edged, &mut best_rd);
                        }
                        if !dia_change {
                            break;
                        }
                    }

                    if let Some(mvs) = enc.com.ref_mvs[ref_idx as usize].as_mut() {
                        let mx = enc.com.block[ius].mx;
                        let my = enc.com.block[ius].my;
                        if let Some(slot) = mvs.get_mut(index as usize) {
                            *slot = [mx, my];
                        }
                    }
                    if ref_rd > best_rd {
                        ref_rd = best_rd;
                        ref_b = enc.com.block[ius];
                    }
                }
                let best_rd = ref_rd;
                enc.com.block[ius] = ref_b;
                let mut best_rd2 = best_rd;
                check_block_intra(enc, mb_x, mb_y, color, &obmc_edged, &mut best_rd2);
                if !same_block(&enc.com.block[ius], &backup) {
                    for nb in [tb, lb, rb, bb, tlb, trb, blb, brb].into_iter().flatten() {
                        enc.com.block[nb as usize].type_ &= !BLOCK_OPT;
                    }
                    change += 1;
                }
            }
        }
        if change == 0 {
            break;
        }
    }

    if enc.com.block_max_depth == 1 {
        let mut change = 0;
        for mb_y in (0..b_height).step_by(2) {
            for mb_x in (0..b_width).step_by(2) {
                let index = mb_x + mb_y * b_stride;
                let ius = index as usize;
                let bs = b_stride as usize;
                let b0 = enc.com.block[ius];
                let b1 = enc.com.block[ius + 1];
                let b2 = enc.com.block[ius + bs];
                let b3 = enc.com.block[ius + bs + 1];
                if same_block(&b0, &b1) && same_block(&b0, &b2) && same_block(&b0, &b3) {
                    continue;
                }
                if enc.me_cache_generation == 0 {
                    enc.me_cache = [0; ME_CACHE_SIZE];
                }
                enc.me_cache_generation = enc.me_cache_generation.wrapping_add(1 << 22);
                let init_rd = get_4block_rd(enc, mb_x, mb_y, 0);
                let mut best_rd = init_rd;
                let avg_mx = (b0.mx as i32 + b1.mx as i32 + b2.mx as i32 + b3.mx as i32 + 2) >> 2;
                let avg_my = (b0.my as i32 + b1.my as i32 + b2.my as i32 + b3.my as i32 + 2) >> 2;
                check_4block_inter(enc, mb_x, mb_y, avg_mx, avg_my, 0, &mut best_rd);
                for off in [0usize, 1, bs, bs + 1] {
                    let bi = enc.com.block[ius + off];
                    if bi.type_ & BLOCK_INTRA == 0 {
                        check_4block_inter(enc, mb_x, mb_y, bi.mx as i32, bi.my as i32, bi.ref_ as i32, &mut best_rd);
                    }
                }
                if init_rd != best_rd {
                    change += 1;
                }
            }
        }
        let _ = change;
    }
}

/// `encode_blocks` (snowenc.c).
fn encode_blocks(enc: &mut SnowEncContext, search: bool) {
    let w = enc.com.b_width;
    let h = enc.com.b_height;
    if enc.motion_est == FF_ME_ITER && enc.com.keyframe == 0 && search {
        iterative_me(enc);
    }
    for y in 0..h {
        if (enc.com.c.bytestream_end as i32 - enc.com.c.bytestream as i32) < w * MB_SIZE * MB_SIZE * 3 {
            return;
        }
        for x in 0..w {
            if enc.motion_est == FF_ME_ITER || !search {
                encode_q_branch2(&mut enc.com, 0, x, y);
            } else {
                encode_q_branch(enc, 0, x, y);
            }
        }
    }
}

// ============================================================================
// snowenc.c — encode_init / encode_frame / encode_end
// ============================================================================

/// `av_pix_fmt_get_chroma_sub_sample` for the snow pixel formats.
fn chroma_sub_sample(pix_fmt: i32) -> (i32, i32) {
    match pix_fmt {
        AV_PIX_FMT_YUV444P | AV_PIX_FMT_GRAY8 => (0, 0),
        AV_PIX_FMT_YUV420P => (1, 1),
        AV_PIX_FMT_YUV410P => (2, 2),
        _ => (0, 0),
    }
}

// `ff_dsputil_init_dwt` (snow_dwt.c) adapters: the DWT comparators drop
// the unused `MPVEncContext*` and take a positive i32 stride.
fn me_w53_16(_s: Option<&mut MPVEncContext>, a: &[u8], b: &[u8], stride: isize, h: i32) -> i32 {
    w53_16_c(a, b, stride as i32, h)
}
fn me_w53_8(_s: Option<&mut MPVEncContext>, a: &[u8], b: &[u8], stride: isize, h: i32) -> i32 {
    w53_8_c(a, b, stride as i32, h)
}
fn me_w97_16(_s: Option<&mut MPVEncContext>, a: &[u8], b: &[u8], stride: isize, h: i32) -> i32 {
    w97_16_c(a, b, stride as i32, h)
}
fn me_w97_8(_s: Option<&mut MPVEncContext>, a: &[u8], b: &[u8], stride: isize, h: i32) -> i32 {
    w97_8_c(a, b, stride as i32, h)
}

/// `encode_init` (snowenc.c).
fn encode_init(enc: &mut SnowEncContext, avctx: &Avctx, cfg: &SnowEncConfig) -> Result<(), i32> {
    let SnowEncContext {
        com: s,
        qdsp,
        mecc,
        m,
        pred,
        motion_est,
        emu_edge_buffer,
        ..
    } = enc;

    if *pred == DWT_97 && avctx.flags & AV_CODEC_FLAG_QSCALE != 0 && cfg.global_quality == 0 {
        return Err(AVERROR_EINVAL);
    }
    s.spatial_decomposition_type = *pred;
    s.mv_scale = if avctx.flags & AV_CODEC_FLAG_QPEL != 0 { 2 } else { 4 };
    s.block_max_depth = if avctx.flags & AV_CODEC_FLAG_4MV != 0 { 1 } else { 0 };
    s.width = avctx.width;
    s.height = avctx.height;
    s.avctx = avctx.clone();
    for plane_index in 0..3 {
        s.plane[plane_index].diag_mc = 1;
        s.plane[plane_index].htaps = 6;
        s.plane[plane_index].hcoeff[0] = 40;
        s.plane[plane_index].hcoeff[1] = -10;
        s.plane[plane_index].hcoeff[2] = 2;
        s.plane[plane_index].fast_mc = 1;
    }
    ff_hpeldsp_init(&mut s.hdsp, avctx.flags);
    common_init(s);
    // mcf(dx,dy): enc->qdsp = the H.264 qpel tables.
    for i in 0..2 {
        for j in 0..16 {
            qdsp.put_qpel_pixels_tab[i][j] = s.h264qpel.put_h264_qpel_pixels_tab[i][j];
            qdsp.put_no_rnd_qpel_pixels_tab[i][j] = s.h264qpel.put_h264_qpel_pixels_tab[i][j];
        }
    }
    ff_me_cmp_init(mecc, avctx);
    // ff_dsputil_init_dwt (snow_dwt.c): the Snow DWT comparators.  The
    // generic me_cmp port leaves w53/w97 unset, so wire them here.
    mecc.w53[0] = Some(me_w53_16);
    mecc.w53[1] = Some(me_w53_8);
    mecc.w97[0] = Some(me_w97_16);
    mecc.w97[1] = Some(me_w97_8);
    let mut avctx_me = avctx.clone();
    let ret = ff_me_init(&mut m.s.me, &mut avctx_me, mecc, false);
    if ret < 0 {
        return Err(ret);
    }
    // ff_mpegvideoencdsp_init is not needed: the draw_edges kernel is the
    // local `draw_edges` (the crate's mpegvideoencdsp stub is a no-op).
    alloc_blocks(s);
    s.version = 0;
    m.s.c.avctx = avctx.clone();
    m.bit_rate = avctx.bit_rate;
    m.lmin = cfg.mb_lmin;
    m.lmax = cfg.mb_lmax;
    m.s.c.mb_num = (avctx.width * avctx.height + 255) / 256;
    let scratch_size = (avctx.width + 64).max(0) as usize * 2 * 16 * 2;
    m.s.me.scratchpad = vec![0u8; scratch_size];
    m.s.me.temp = m.s.me.scratchpad.clone();
    m.s.me.map = vec![0u32; ME_MAP_SIZE];
    m.s.me.score_map = vec![0i32; ME_MAP_SIZE];
    let statics = ff_h263_get_mv_penalty();
    m.s.me.mv_penalty = statics
        .iter()
        .map(|row| {
            let mut r = [0i32; (2 * MAX_DMV + 1) as usize];
            for (i, &v) in row.iter().enumerate() {
                r[i] = i32::from(v);
            }
            r
        })
        .collect();
    s.max_ref_frames = cfg.refs.clamp(1, MAX_REF_FRAMES);
    if avctx.flags & AV_CODEC_FLAG_PASS2 != 0 || avctx.flags & AV_CODEC_FLAG_QSCALE == 0 {
        let ret = ff_rate_control_init(m);
        if ret < 0 {
            return Err(ret);
        }
    }
    enc.pass1_rc = i32::from(avctx.flags & (AV_CODEC_FLAG_QSCALE | AV_CODEC_FLAG_PASS2) == 0);
    match avctx.pix_fmt {
        AV_PIX_FMT_YUV444P | AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUV410P => {
            s.nb_planes = 3;
            s.colorspace_type = 0;
        }
        AV_PIX_FMT_GRAY8 => {
            s.nb_planes = 1;
            s.colorspace_type = 1;
        }
        _ => {}
    }
    let (ch, cv) = chroma_sub_sample(avctx.pix_fmt);
    s.chroma_h_shift = ch;
    s.chroma_v_shift = cv;
    get_encode_buffer(s.width, s.height, s.nb_planes, s.chroma_h_shift, s.chroma_v_shift, &mut s.input_picture);
    let emu_size = (avctx.width + 128).max(0) as usize * 2 * (2 * MB_SIZE + HTAPS_MAX - 1) as usize;
    *emu_edge_buffer = vec![0u8; emu_size];
    if *motion_est == FF_ME_ITER {
        let size = (s.b_width * s.b_height) << (2 * s.block_max_depth);
        for i in 0..s.max_ref_frames.max(0) as usize {
            s.ref_mvs[i] = Some(vec![[0i16; 2]; size.max(0) as usize]);
            s.ref_scores[i] = Some(vec![0u32; size.max(0) as usize]);
        }
    }
    Ok(())
}

/// `encode_end` (snowenc.c).
fn encode_end(enc: &mut SnowEncContext) {
    common_end(&mut enc.com);
    ff_rate_control_uninit(&mut enc.m.rc_context);
    enc.com.input_picture = SnowFrame::default();
    for i in 0..MAX_REF_FRAMES as usize {
        enc.com.ref_mvs[i] = None;
        enc.com.ref_scores[i] = None;
    }
    enc.m.s.me.temp = Vec::new();
    enc.m.s.me.scratchpad = Vec::new();
    enc.emu_edge_buffer = Vec::new();
}

/// `encode_frame` (snowenc.c).  Returns the packet bytes.
fn encode_frame(enc: &mut SnowEncContext, avctx: &mut Avctx, pict: &AVFrame) -> Result<Vec<u8>, i32> {
    let width = avctx.width;
    let height = avctx.height;
    let frame_num = enc.frame_num;
    let pkt_size = enc.com.b_width * enc.com.b_height * MB_SIZE * MB_SIZE * 3 + FF_INPUT_BUFFER_MIN_SIZE;
    let buf = vec![0u8; pkt_size.max(0) as usize];
    enc.com.c.init_range_encoder(buf);
    enc.com.c.build_rac_states(((1i64 << 32) / 20) as i32, 256 - 8);

    // Copy the input planes into the edge-padded input_picture and draw edges.
    for i in 0..enc.com.nb_planes.max(0) as usize {
        let hshift = if i != 0 { enc.com.chroma_h_shift } else { 0 };
        let vshift = if i != 0 { enc.com.chroma_v_shift } else { 0 };
        let pw = av_ceil_rshift(width, hshift);
        let ph = av_ceil_rshift(height, vshift);
        let ls = enc.com.input_picture.linesize[i];
        let src_ls = pict.linesize[i];
        let src = pict.plane(i);
        let dst = &mut enc.com.input_picture.data[i];
        let off = enc.com.input_picture.data_off[i];
        for y in 0..ph.max(0) {
            let d = off + y as usize * ls.max(0) as usize;
            let s = y as usize * src_ls.max(0) as usize;
            let n = pw.max(0) as usize;
            if d + n <= dst.len() && s + n <= src.len() {
                dst[d..d + n].copy_from_slice(&src[s..s + n]);
            }
        }
        let ew = (EDGE_WIDTH >> hshift).max(0) as usize;
        let eh = (EDGE_WIDTH >> vshift).max(0) as usize;
        let origin = enc.com.input_picture.data_off[i];
        let dst = &mut enc.com.input_picture.data[i];
        draw_edges(
            dst, origin, ls.max(0) as usize, pw.max(0) as usize, ph.max(0) as usize, ew, eh,
            EDGE_TOP | EDGE_BOTTOM,
        );
    }
    enc.com.input_picture.pict_type = pict.pict_type;
    enc.com.input_picture.quality = pict.quality;
    enc.com.input_picture.pts = pict.pts;
    // The motion-estimation kernels read the input picture through
    // `me.src_buf` (the C reads `input_picture->data` directly).
    for i in 0..3 {
        enc.m.s.me.src_buf[i] = enc.com.input_picture.data[i].clone();
    }

    enc.m.s.picture_number = frame_num;
    if avctx.flags & AV_CODEC_FLAG_PASS2 != 0 {
        if frame_num >= enc.m.rc_context.num_entries {
            return Err(AVERROR_INVALIDDATA);
        }
        let new_pt = enc.m.rc_context.entry[frame_num as usize].new_pict_type;
        enc.m.s.c.pict_type = new_pt;
        enc.com.input_picture.pict_type = new_pt;
        enc.com.keyframe = i32::from(new_pt == AV_PICTURE_TYPE_I);
        if avctx.flags & AV_CODEC_FLAG_QSCALE == 0 {
            let q = ff_rate_estimate_qscale(&mut enc.m, false) as i32;
            if q < 0 {
                return Err(-1);
            }
            enc.com.input_picture.quality = q;
        }
    } else {
        let keyframe = i32::from(avctx.gop_size == 0 || frame_num % avctx.gop_size == 0);
        enc.com.keyframe = keyframe;
        let pt = if keyframe != 0 { AV_PICTURE_TYPE_I } else { AV_PICTURE_TYPE_P };
        enc.m.s.c.pict_type = pt;
        enc.com.input_picture.pict_type = pt;
    }
    if enc.pass1_rc != 0 && frame_num == 0 {
        enc.com.input_picture.quality = 2 * FF_QP2LAMBDA;
    }
    let pic_quality = enc.com.input_picture.quality;
    if pic_quality != 0 {
        enc.com.qlog = qscale2qlog(pic_quality);
        enc.lambda = pic_quality * 3 / 2;
    }
    if enc.com.qlog < 0 || (pic_quality == 0 && avctx.flags & AV_CODEC_FLAG_QSCALE != 0) {
        enc.com.qlog = LOSSLESS_QLOG;
        enc.lambda = 0;
    }

    // Draw the edges of the previous current_picture (it becomes a reference).
    if enc.com.current_picture.has_data() {
        let w = width;
        let h = height;
        let origin = enc.com.current_picture.data_off[0];
        let ls = enc.com.current_picture.linesize[0];
        let dst = &mut enc.com.current_picture.data[0];
        draw_edges(
            dst, origin, ls.max(0) as usize, w.max(0) as usize, h.max(0) as usize,
            EDGE_WIDTH as usize, EDGE_WIDTH as usize, EDGE_TOP | EDGE_BOTTOM,
        );
        if !enc.com.current_picture.data[2].is_empty() {
            let ch = enc.com.chroma_h_shift;
            let cv = enc.com.chroma_v_shift;
            let pw = av_ceil_rshift(w, ch);
            let ph = av_ceil_rshift(h, cv);
            for i in 1..3 {
                let origin = enc.com.current_picture.data_off[i];
                let ls = enc.com.current_picture.linesize[i];
                let dst = &mut enc.com.current_picture.data[i];
                draw_edges(
                    dst, origin, ls.max(0) as usize, pw.max(0) as usize, ph.max(0) as usize,
                    (EDGE_WIDTH >> ch).max(0) as usize, (EDGE_WIDTH >> cv).max(0) as usize,
                    EDGE_TOP | EDGE_BOTTOM,
                );
            }
        }
    }

    frames_prepare(&mut enc.com)?;
    let (gw, gh, gnb, gch, gcv) = (enc.com.width, enc.com.height, enc.com.nb_planes, enc.com.chroma_h_shift, enc.com.chroma_v_shift);
    get_encode_buffer(gw, gh, gnb, gch, gcv, &mut enc.com.current_picture);

    // cur_pic / last_pic wiring for the motion-estimation / rate-control layer.
    enc.m.s.c.cur_pic.ptr = Some(enc.cur_pic.clone());
    enc.cur_pic.borrow_mut().f.pts = pict.pts;
    let pic_pict_type = enc.com.input_picture.pict_type;
    if pic_pict_type == AV_PICTURE_TYPE_P {
        let block_width = (width + 15) >> 4;
        let block_height = (height + 15) >> 4;
        let stride = enc.com.current_picture.linesize[0];
        enc.m.s.c.avctx = avctx.clone();
        enc.m.s.c.last_pic.ptr = Some(enc.last_pic.clone());
        enc.m.s.c.linesize = stride as isize;
        enc.m.s.c.uvlinesize = enc.com.current_picture.linesize[1] as isize;
        enc.m.s.c.width = width;
        enc.m.s.c.height = height;
        enc.m.s.c.mb_width = block_width;
        enc.m.s.c.mb_height = block_height;
        enc.m.s.c.mb_stride = block_width + 1;
        enc.m.s.c.b8_stride = 2 * block_width + 1;
        enc.m.s.f_code = 1;
        enc.m.s.c.pict_type = pic_pict_type;
        enc.m.s.me.motion_est = enc.motion_est;
        enc.m.s.me.dia_size = avctx.dia_size;
        enc.m.s.c.quarter_sample = i32::from(avctx.flags & AV_CODEC_FLAG_QPEL != 0);
        enc.m.s.c.out_format = FMT_H263;
        enc.m.s.me.unrestricted_mv = 1;
        let lambda = enc.lambda;
        enc.m.s.lambda = lambda as u32;
        enc.m.s.c.qscale = (lambda * 139 + FF_LAMBDA_SCALE * 64) >> (FF_LAMBDA_SHIFT + 7);
        enc.lambda2 = (lambda * lambda + FF_LAMBDA_SCALE / 2) >> FF_LAMBDA_SHIFT;
        enc.m.s.lambda2 = enc.lambda2 as u32;
        enc.m.s.c.qdsp = enc.qdsp;
        enc.m.s.c.hdsp = enc.com.hdsp;
        ff_me_init_pic(&mut enc.m.s);
        enc.com.hdsp = enc.m.s.c.hdsp;
    }

    let rc_header_bak = enc.com.header_state;
    let rc_block_bak = enc.com.block_state.clone();

    'redo: loop {
        enc.com.spatial_decomposition_count = 5;
        while (width >> (enc.com.chroma_h_shift + enc.com.spatial_decomposition_count) == 0)
            || (height >> (enc.com.chroma_v_shift + enc.com.spatial_decomposition_count) == 0)
        {
            enc.com.spatial_decomposition_count -= 1;
        }
        if enc.com.spatial_decomposition_count <= 0 {
            return Err(AVERROR_EINVAL);
        }
        enc.m.s.c.pict_type = enc.com.input_picture.pict_type;
        enc.com.qbias = if enc.com.input_picture.pict_type == AV_PICTURE_TYPE_P { 2 } else { 0 };
        common_init_after_header(&mut enc.com)?;
        if enc.com.last_spatial_decomposition_count != enc.com.spatial_decomposition_count {
            for plane_index in 0..enc.com.nb_planes.max(0) as usize {
                calculate_visual_weight(&mut enc.com, plane_index);
            }
        }
        encode_header(&mut enc.com);
        enc.m.s.misc_bits = 8 * (enc.com.c.bytestream - enc.com.c.bytestream_start) as i32;
        encode_blocks(enc, true);
        enc.m.s.mv_bits = 8 * (enc.com.c.bytestream - enc.com.c.bytestream_start) as i32 - enc.m.s.misc_bits;

        let nb_planes = enc.com.nb_planes;
        for plane_index in 0..nb_planes.max(0) as usize {
            let (w, h) = {
                let p = &enc.com.plane[plane_index];
                (p.width, p.height)
            };
            let memc_only = enc.memc_only != 0;
            let no_bitstream = enc.no_bitstream != 0;
            let pict_type = enc.com.input_picture.pict_type;
            let ref_stride = enc.com.current_picture.linesize[plane_index.min(2)];
            if !memc_only {
                // spatial_idwt_buffer = pict << FRAC_BITS
                {
                    let src = pict.plane(plane_index.min(2));
                    let src_ls = pict.linesize[plane_index.min(2)];
                    let idwt = &mut enc.com.spatial_idwt_buffer;
                    for y in 0..h.max(0) {
                        for x in 0..w.max(0) {
                            let s = y as usize * src_ls.max(0) as usize + x as usize;
                            let d = y as usize * w.max(0) as usize + x as usize;
                            let v = src.get(s).copied().unwrap_or(0) as i32;
                            if d < idwt.len() {
                                idwt[d] = (v << FRAC_BITS) as i16;
                            }
                        }
                    }
                }
                // predict_plane(add=0)
                {
                    let pc = pred_ctx!(enc.com);
                    let idwt = &mut enc.com.spatial_idwt_buffer;
                    let cur = &mut enc.com.current_picture.data[plane_index.min(2)];
                    let cur_off = enc.com.current_picture.data_off[plane_index.min(2)];
                    let scratchbuf = &mut enc.com.scratchbuf;
                    let emu = &mut enc.emu_edge_buffer;
                    predict_plane(
                        &pc, idwt, Some(cur), cur_off, scratchbuf, emu, plane_index, false,
                        ref_stride,
                    );
                }
                // scene change?
                if plane_index == 0
                    && pict_type == AV_PICTURE_TYPE_P
                    && avctx.flags & AV_CODEC_FLAG_PASS2 == 0
                    && enc.m.s.me.scene_change_score > enc.scenechange_threshold
                {
                    enc.com.c.reset_encoder();
                    enc.com.c.build_rac_states(((1i64 << 32) / 20) as i32, 256 - 8);
                    enc.com.input_picture.pict_type = AV_PICTURE_TYPE_I;
                    enc.com.keyframe = 1;
                    enc.com.current_picture.key = true;
                    continue 'redo;
                }
                // spatial_dwt_buffer
                {
                    let idwt = &enc.com.spatial_idwt_buffer;
                    let dwt = &mut enc.com.spatial_dwt_buffer;
                    let lossless = enc.com.qlog == LOSSLESS_QLOG;
                    for y in 0..h.max(0) {
                        for x in 0..w.max(0) {
                            let o = y as usize * w.max(0) as usize + x as usize;
                            if o < dwt.len() && o < idwt.len() {
                                dwt[o] = if lossless {
                                    (idwt[o] as i32 + (1 << (FRAC_BITS - 1)) - 1) >> FRAC_BITS
                                } else {
                                    idwt[o] as i32 * (1 << ENCODER_EXTRA_BITS)
                                };
                            }
                        }
                    }
                }
                let (dwt_type, dwt_count) = (enc.com.spatial_decomposition_type, enc.com.spatial_decomposition_count);
                ff_spatial_dwt(
                    &mut enc.com.spatial_dwt_buffer,
                    &mut enc.com.temp_dwt_buffer,
                    w, h, w, dwt_type, dwt_count,
                );
                if enc.pass1_rc != 0 && plane_index == 0 {
                    let delta_qlog = ratecontrol_1pass(enc, pict_type);
                    if delta_qlog <= INT_MIN {
                        return Err(-1);
                    }
                    if delta_qlog != 0 {
                        enc.com.c.reset_encoder();
                        enc.com.header_state = rc_header_bak;
                        enc.com.block_state.copy_from_slice(&rc_block_bak);
                        encode_header(&mut enc.com);
                        encode_blocks(enc, false);
                    }
                }
                // quantize / decorrelate / encode_subband / correlate
                for level in 0..enc.com.spatial_decomposition_count {
                    let start = if level != 0 { 1 } else { 0 };
                    for orientation in start..4 {
                        let idx = (level * 4 + orientation) as usize;
                        let (stride, ibuf_off, buf_off, parent_info) = {
                            let b = &enc.com.plane[plane_index].band[idx];
                            let parent_info = b.parent.map(|pi| {
                                let pb = &enc.com.plane[plane_index].band[pi];
                                (pb.ibuf_off.max(0) as usize, pb.width, pb.height)
                            });
                            (b.stride, b.ibuf_off.max(0) as usize, b.buf_off.max(0) as usize, parent_info)
                        };
                        let qbias = enc.com.qbias;
                        let qlog = enc.com.qlog;
                        // quantize(s, b, b->ibuf, b->buf, b->stride, s->qbias)
                        {
                            let b = &enc.com.plane[plane_index].band[idx];
                            let src = &enc.com.spatial_dwt_buffer[buf_off..];
                            let dst = &mut enc.com.spatial_idwt_buffer[ibuf_off..];
                            quantize(qlog, b, dst, src, stride, qbias);
                        }
                        if orientation == 0 {
                            let b = &enc.com.plane[plane_index].band[idx];
                            let src = &mut enc.com.spatial_idwt_buffer[ibuf_off..];
                            decorrelate(b, src, stride, i32::from(pict_type == AV_PICTURE_TYPE_P), 0);
                        }
                        if !no_bitstream {
                            let parent_slice = parent_info.map(|(po, pw, ph)| {
                                (&enc.com.spatial_idwt_buffer[po..], pw, ph)
                            });
                            let b = &mut enc.com.plane[plane_index].band[idx];
                            let src = &enc.com.spatial_idwt_buffer[ibuf_off..];
                            encode_subband(&mut enc.com.c, b, src, parent_slice, stride, orientation)?;
                        }
                        if orientation == 0 {
                            let b = &enc.com.plane[plane_index].band[idx];
                            let src = &mut enc.com.spatial_idwt_buffer[ibuf_off..];
                            correlate(b, src, stride, 1, 0);
                        }
                    }
                }
                // dequantize
                for level in 0..enc.com.spatial_decomposition_count {
                    let start = if level != 0 { 1 } else { 0 };
                    for orientation in start..4 {
                        let idx = (level * 4 + orientation) as usize;
                        let stride = enc.com.plane[plane_index].band[idx].stride;
                        let ibuf_off = enc.com.plane[plane_index].band[idx].ibuf_off.max(0) as usize;
                        let b = &enc.com.plane[plane_index].band[idx];
                        let src = &mut enc.com.spatial_idwt_buffer[ibuf_off..];
                        dequantize(enc.com.qlog, enc.com.qbias, b, src, stride);
                    }
                }
                let (idwt_type, idwt_count) = (enc.com.spatial_decomposition_type, enc.com.spatial_decomposition_count);
                ff_spatial_idwt(
                    &mut enc.com.spatial_idwt_buffer,
                    &mut enc.com.temp_idwt_buffer,
                    w, h, w, idwt_type, idwt_count,
                );
                if enc.com.qlog == LOSSLESS_QLOG {
                    let idwt = &mut enc.com.spatial_idwt_buffer;
                    for y in 0..h.max(0) {
                        for x in 0..w.max(0) {
                            let o = y as usize * w.max(0) as usize + x as usize;
                            if o < idwt.len() {
                                idwt[o] = (idwt[o] as i32 * (1 << FRAC_BITS)) as i16;
                            }
                        }
                    }
                }
                {
                    let pc = pred_ctx!(enc.com);
                    let idwt = &mut enc.com.spatial_idwt_buffer;
                    let cur = &mut enc.com.current_picture.data[plane_index.min(2)];
                    let cur_off = enc.com.current_picture.data_off[plane_index.min(2)];
                    let scratchbuf = &mut enc.com.scratchbuf;
                    let emu = &mut enc.emu_edge_buffer;
                    predict_plane(
                        &pc, idwt, Some(cur), cur_off, scratchbuf, emu, plane_index, true,
                        ref_stride,
                    );
                }
            } else {
                // ME/MC only
                if pict_type == AV_PICTURE_TYPE_I {
                    let src = pict.plane(plane_index.min(2));
                    let src_ls = pict.linesize[plane_index.min(2)];
                    let dst = &mut enc.com.current_picture.data[plane_index.min(2)];
                    let dst_ls = enc.com.current_picture.linesize[plane_index.min(2)];
                    let dst_off = enc.com.current_picture.data_off[plane_index.min(2)];
                    for y in 0..h.max(0) {
                        for x in 0..w.max(0) {
                            let s = y as usize * src_ls.max(0) as usize + x as usize;
                            let d = dst_off as usize + y as usize * dst_ls.max(0) as usize + x as usize;
                            let v = src.get(s).copied().unwrap_or(0);
                            if d < dst.len() {
                                dst[d] = v;
                            }
                        }
                    }
                } else {
                    for v in enc.com.spatial_idwt_buffer.iter_mut().take((w * h).max(0) as usize) {
                        *v = 0;
                    }
                    let pc = pred_ctx!(enc.com);
                    let idwt = &mut enc.com.spatial_idwt_buffer;
                    let cur = &mut enc.com.current_picture.data[plane_index.min(2)];
                    let cur_off = enc.com.current_picture.data_off[plane_index.min(2)];
                    let scratchbuf = &mut enc.com.scratchbuf;
                    let emu = &mut enc.emu_edge_buffer;
                    predict_plane(
                        &pc, idwt, Some(cur), cur_off, scratchbuf, emu, plane_index, true,
                        ref_stride,
                    );
                }
            }
            // PSNR
            if avctx.flags & AV_CODEC_FLAG_PSNR != 0 {
                let mut error: i64 = 0;
                let src = pict.plane(plane_index.min(2));
                let src_ls = pict.linesize[plane_index.min(2)];
                let dst = &enc.com.current_picture.data[plane_index.min(2)];
                let dst_ls = enc.com.current_picture.linesize[plane_index.min(2)];
                for y in 0..h.max(0) {
                    for x in 0..w.max(0) {
                        let s = y as usize * src_ls.max(0) as usize + x as usize;
                        let d = y as usize * dst_ls.max(0) as usize + x as usize;
                        let sv = src.get(s).copied().unwrap_or(0) as i64;
                        let dv = dst.get(d).copied().unwrap_or(0) as i64;
                        let dd = dv - sv;
                        error += dd * dd;
                    }
                }
                avctx.error[plane_index] += error;
                enc.encoding_error[plane_index] = error as u64;
            }
        }
        break;
    }

    update_last_header_values(&mut enc.com);
    enc.com.last_picture[(enc.com.max_ref_frames - 1).max(0) as usize] = None;
    enc.com.current_picture.pict_type = enc.com.input_picture.pict_type;
    enc.com.current_picture.quality = enc.com.input_picture.quality;
    enc.m.frame_bits = 8 * (enc.com.c.bytestream - enc.com.c.bytestream_start) as i32;
    enc.m.s.p_tex_bits = enc.m.frame_bits - enc.m.s.misc_bits - enc.m.s.mv_bits;
    enc.m.total_bits += 8 * (enc.com.c.bytestream - enc.com.c.bytestream_start) as i64;
    enc.cur_pic.borrow_mut().display_picture_number = frame_num;
    enc.cur_pic.borrow_mut().coded_picture_number = frame_num;
    enc.cur_pic.borrow_mut().f.quality = enc.com.input_picture.quality;
    if enc.pass1_rc != 0 {
        let ret = ff_rate_estimate_qscale(&mut enc.m, false) as i32;
        if ret < 0 {
            return Err(ret);
        }
    }
    if avctx.flags & AV_CODEC_FLAG_PASS1 != 0 {
        ff_write_pass1_stats(&mut enc.m);
    }
    enc.m.last_pict_type = enc.m.s.c.pict_type;

    let size = enc.com.c.rac_terminate(0);
    let out = enc.com.c.buffer[..size.max(0) as usize].to_vec();
    Ok(out)
}

// ============================================================================
// Public API
// ============================================================================

/// Snow encoder configuration: the `AVCodecContext` fields the encoder
/// reads plus the `AVOption` values (`pred`, `motion_est`, ...).
///
/// The defaults mirror FFmpeg's `options_table.h` / `snowenc.c` options.
#[derive(Clone, Debug)]
pub struct SnowEncConfig {
    pub width: i32,
    pub height: i32,
    pub pix_fmt: i32,
    pub gop_size: i32,
    pub bit_rate: i64,
    pub flags: i32,
    pub global_quality: i32,
    pub refs: i32,
    pub dia_size: i32,
    pub me_cmp: i32,
    pub me_sub_cmp: i32,
    pub mb_cmp: i32,
    pub mb_lmin: i32,
    pub mb_lmax: i32,
    pub time_base: AVRational,
    pub framerate: AVRational,
    /// Spatial decomposition type: `DWT_97` (0) or `DWT_53` (1).
    pub pred: i32,
    /// Motion estimation: `FF_ME_ZERO` / `FF_ME_EPZS` / `FF_ME_XONE` / `FF_ME_ITER`.
    pub motion_est: i32,
    pub memc_only: bool,
    pub no_bitstream: bool,
    pub intra_penalty: i32,
    pub iterative_dia_size: i32,
    pub scenechange_threshold: i32,
}

impl Default for SnowEncConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            pix_fmt: AV_PIX_FMT_YUV420P,
            gop_size: 12,
            bit_rate: 200_000,
            flags: 0,
            global_quality: 0,
            refs: 1,
            dia_size: 0,
            me_cmp: FF_CMP_SAD,
            me_sub_cmp: FF_CMP_SAD,
            mb_cmp: FF_CMP_SAD,
            mb_lmin: FF_QP2LAMBDA * 2,
            mb_lmax: FF_QP2LAMBDA * 31,
            time_base: AVRational::new(1, 25),
            framerate: AVRational::new(25, 1),
            pred: DWT_97,
            motion_est: FF_ME_EPZS,
            memc_only: false,
            no_bitstream: false,
            intra_penalty: 0,
            iterative_dia_size: 0,
            scenechange_threshold: 0,
        }
    }
}

/// Build the `Avctx` mirror from the configuration.
fn make_avctx(cfg: &SnowEncConfig) -> Avctx {
    let mut a = Avctx::default();
    a.codec_type = 1; // AVMEDIA_TYPE_VIDEO
    a.codec_id = AV_CODEC_ID_SNOW;
    a.width = cfg.width;
    a.height = cfg.height;
    a.pix_fmt = cfg.pix_fmt;
    a.gop_size = cfg.gop_size;
    a.bit_rate = cfg.bit_rate;
    a.flags = cfg.flags;
    a.dia_size = cfg.dia_size;
    a.me_cmp = cfg.me_cmp;
    a.me_sub_cmp = cfg.me_sub_cmp;
    a.mb_cmp = cfg.mb_cmp;
    // FFmpeg's options_table.h default is 256 (the crate's Avctx::default
    // mirror carries 256*256, which would trip the EPZS mv0 early-out).
    a.mv0_threshold = 256;
    a.time_base = cfg.time_base;
    a.framerate = cfg.framerate;
    a
}

/// The Snow video encoder (literal port of `libavcodec/snowenc.c`).
///
/// Drive it with [`SnowEncoder::new`], then one
/// [`SnowEncoder::encode_frame`] per input frame.  The returned `Vec<u8>`
/// is the raw Snow packet (the range-coded bitstream, no container).
pub struct SnowEncoder {
    enc: SnowEncContext,
    avctx: Avctx,
    opened: bool,
}

impl SnowEncoder {
    /// `avcodec_open2` + `encode_init`.
    pub fn new(cfg: &SnowEncConfig) -> Result<Self, i32> {
        if cfg.width <= 0 || cfg.height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        let avctx = make_avctx(cfg);
        let mut enc = SnowEncContext::new();
        enc.com.avctx = avctx.clone();
        enc.frame_num = 0;
        enc.refs = cfg.refs;
        enc.global_quality = cfg.global_quality;
        enc.pred = cfg.pred;
        enc.motion_est = cfg.motion_est;
        enc.memc_only = i32::from(cfg.memc_only);
        enc.no_bitstream = i32::from(cfg.no_bitstream);
        enc.intra_penalty = cfg.intra_penalty;
        enc.iterative_dia_size = cfg.iterative_dia_size;
        enc.scenechange_threshold = cfg.scenechange_threshold;
        encode_init(&mut enc, &avctx, cfg)?;
        Ok(Self {
            enc,
            avctx,
            opened: true,
        })
    }

    /// Whether the encoder is open.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.opened
    }

    /// `avcodec_send_frame` + `avcodec_receive_packet`: encode one frame and
    /// return the raw Snow packet bytes.
    pub fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        if !self.opened {
            return Err(AVERROR_EINVAL);
        }
        let out = encode_frame(&mut self.enc, &mut self.avctx, frame)?;
        self.enc.frame_num += 1;
        Ok(out)
    }

    /// The input frame counter (`avctx->frame_num`).
    #[must_use]
    pub fn frame_num(&self) -> i32 {
        self.enc.frame_num
    }

    /// `avcodec_close` + `encode_end`.
    pub fn encode_end(&mut self) {
        if self.opened {
            encode_end(&mut self.enc);
            self.opened = false;
        }
    }
}

impl Drop for SnowEncoder {
    fn drop(&mut self) {
        self.encode_end();
    }
}
