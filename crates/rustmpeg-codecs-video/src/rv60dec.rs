//! `libavcodec/rv60dec.c` (FFmpeg release/9.1) — RealVideo 6.0 decoder.
//!
//! # Provenance
//!
//! Ported verbatim from FFmpeg release/9.1:
//! * `libavcodec/rv60dec.c` — every function in the file (`gen_vlc`,
//!   `build_coeff_vlc`, `rv60_init_static_data`, `progress_init`,
//!   `rv60_decode_init`, `update_dimensions_clear_info`, `read_code012`,
//!   `read_frame_header`, `read_slice_sizes`, `read_intra_mode`,
//!   `has_top_block`, `has_left_block`, `has_top_right_block`,
//!   `has_left_down_block`, `ipred_init`, `populate_ipred`, `pred_plane`,
//!   `pred_dc`, `filter_weak`, `filter_bilin32`, `pred_hor_angle`,
//!   `pred_ver_angle`, `pred_angle`, `pu_is_intra`, `ipm_compar`,
//!   `reconstruct_intra`, `get_skip_mv_index`, `add_if_valid`,
//!   `fill_mv_skip_cand`, `get_mv_dimensions`, `has_hor_split`,
//!   `has_ver_split`, `pu_type_num_parts`, `get_next_mv`, `mv_is_ref0`,
//!   `mv_is_forward`, `mv_is_backward`, `mvinfo_matches_forward`,
//!   `mvinfo_matches_backward`, `mvinfo_is_deblock_cand`, `mv_pred`,
//!   `predict_mv`, `reconstruct`, `read_mv`, `read_mv_info`, `luma_mc`,
//!   `chroma_mc`, `check_pos`, `mc`, `avg_plane`, `avg`, `get_c4x4_set`,
//!   `quant`, `decode_coeff`, `decode_2x2_dc`, `decode_2x2`,
//!   `decode_4x4_block_dc`, `decode_4x4_block`, `decode_cu_4x4in16x16`,
//!   `decode_cbp8`, `decode_cu_8x8`, `decode_cu_16x16`,
//!   `decode_super_cbp`, `decode_cbp16`, `decode_cu_r`, `deblock_get_pos`,
//!   `deblock_set_strength`, `deblock_get_top_strength`,
//!   `deblock_get_left_strength`, `deblock_set_top_strength`,
//!   `deblock_set_left_strength`, `derive_deblock_strength`,
//!   `filter_luma_edge`, `filter_chroma_edge`, `deblock_edge_ver`,
//!   `deblock_edge_hor`, `deblock8x8`, `deblock`, `deblock_cu_r`,
//!   `read_qp_offset`, `calc_sel_qp`, `decode_slice`, `rv60_decode_frame`,
//!   `rv60_flush`, `rv60_decode_end`).
//! * `libavcodec/rv60data.h` — all tables (`rv60_candidate_intra_angles`,
//!   `rv60_ipred_angle`, `rv60_ipred_inv_angle`, `rv60_avail_mask`,
//!   `rv60_edge1`, `rv60_edge2`, `rv60_qp_to_idx`, `rv60_quants_b`,
//!   `rv60_chroma_quant_dc`, `rv60_chroma_quant_ac`, `rv60_dsc_to_lx`,
//!   `rv60_deblock_limits`).
//! * `libavcodec/rv60vlcs.h` — `rv60_cbp8_lens`, `rv60_cbp16_lens`,
//!   `rv60_intra_lens`, `rv60_inter_lens` (the `CoeffLens` code-length
//!   tables) and the `CoeffLens` struct.
//! * `libavcodec/rv60dsp.c` — `ff_rv60_idct4x4_add`,
//!   `ff_rv60_idct8x8_add`, `ff_rv60_idct16x16_add` (vendored; see below).
//! * `libavcodec/unary.h` — `get_unary` (from `rustmpeg-bitstream`).
//! * `libavcodec/golomb.h` — `get_interleaved_se_golomb` (from
//!   `rustmpeg-bitstream`).
//! * `libavcodec/vlc.h` / `vlc.c` — `ff_vlc_init_tables` /
//!   `get_vlc2` (from `rustmpeg-bitstream`'s literal `vlc.c` port).
//!
//! The following cross-file dependencies are ported locally (their own
//! modules are ported by other agents; the local copies keep this module
//! self-contained and are marked with the upstream file they mirror):
//! * `ff_rv60_idct4x4_add` / `ff_rv60_idct8x8_add` /
//!   `ff_rv60_idct16x16_add` — `libavcodec/rv60dsp.c`.  `rv60dsp.rs` is a
//!   separate module (the DSP port); these scalar kernels are vendored
//!   here so the decoder is functional and bit-exact without it
//!   (same convention as `rv40.rs` vendoring the RV40 DSP kernels).
//! * `ff_videodsp_init(&s->vdsp, 8)` installs `emulated_edge_mc_8` for
//!   bpc == 8; the crate's `rustmpeg-codec-core::videodsp::emulated_edge_mc_8`
//!   is used directly.
//!
//! # Rust mapping of the C struct
//!
//! * `RV60Context` → [`Rv60Context`].  The three `AVFrame *last_frame[3]`
//!   pointers are owned by the decoder ([`Rv60Decoder::last_frame`]) and
//!   passed to the slice decoder as a `&[Frame; 3]` parameter (the C
//!   `execute2` callback receives the current frame as `tdata` while the
//!   reference frames live in the context; Rust's borrow checker requires
//!   the split).  `AVFrame` → the module-local [`Frame`] (three plane
//!   `Vec<u8>`s + linesizes + the fields `rv60dec.c` touches: `width`,
//!   `height`, `pict_type`, `flags`, `pts`); the public API converts to
//!   the crate's `AVFrame` on output.
//! * `ThreadContext` → [`ThreadContext`]; `avg_data[3]` /
//!   `avg_linesize[3]` are the fixed views into `avg_buffer`
//!   (`[0..4096]` stride 64, `[4096..5120]` stride 32, `[5120..6144]`
//!   stride 32) that `decode_slice` sets up in C.
//! * `Slice::data` is a byte offset into the packet rather than a raw
//!   pointer; `decode_slice` builds the `GetBitContext` from
//!   `&packet[data..data + data_size]`.
//! * The `VLCInitState` / `table_data[129148]` pool is replaced by owned
//!   `VlcTable`s built once into a `OnceLock` (decode results are
//!   identical; the C pool is a memory-sharing device only).
//! * `progress_init` / `ff_thread_progress_*` are no-ops: the progress
//!   objects only synchronise FF_THREAD_SLICE workers, and this port
//!   decodes single-threaded (`active_thread_type == 0`, so the C
//!   `ff_thread_progress_await/report` calls are never reached either).
//! * `av_log` calls are omitted (crate convention).
//! * `avctx->skip_frame` is modelled as a field defaulting to
//!   `AVDISCARD_DEFAULT` (0); the three-way skip test in
//!   `rv60_decode_frame` is ported literally.
//! * `avctx->width` / `avctx->height` are mirrored by [`Rv60Context::width`]
//!   / [`Rv60Context::height`]; the dimension-change branch of
//!   `update_dimensions_clear_info` unrefs the three reference frames and
//!   validates the new dimensions (`ff_set_dimensions` ->
//!   `av_image_check_size2`, `AVERROR(EINVAL)` on `w <= 0 || h <= 0`).
//!   The three frames are passed in as `&mut [Frame; 3]` (same split as
//!   `decode_slice`).  Like the C `avctx->width` / `avctx->height` (set by
//!   the caller / demuxer before `avcodec_open2`, validated by
//!   `ff_decode_preinit`), [`Rv60Decoder::open`] initialises them from the
//!   `AVCodecParameters` when both are positive — otherwise the first
//!   packet would always take the dimension-change branch and unref the
//!   frames (losing the `pict_type` / `AV_FRAME_FLAG_KEY` set just
//!   before, exactly like the C `av_frame_unref` reset).
//! * The `Decoder::open` contract: `avcodec_open2` runs `rv60_decode_init`
//!   once; the port's `open` only mirrors the dimensions and marks the
//!   decoder open (the static VLC data is built lazily by
//!   [`static_vlcs`]).
//!
//! # Traps
//!
//! * `read_slice_sizes`: `int diff = get_bits_long(gb, nbits)` truncates
//!   the u32 to i32 (sign-extended into the i64 accumulator); the
//!   `last_size < 0` test can therefore never fire for slice 0 but the
//!   `> INT32_MAX` test can.  Ported with `as i32 as i64`.
//! * `read_frame_header`: `s->deblock_chroma = s->deblock && !get_bits1(gb);`
//!   short-circuits — the bit is NOT consumed when `deblock == 0`.  Ported
//!   with an explicit `if` (a literal `& !(get_bits1())` would consume the
//!   bit and desynchronise the header).
//! * `read_mv_info`: `(size <= 8 && (size != 8 || pu_type != PU_FULL)) ||
//!   get_bits1(gb)` — Rust's `||` short-circuits like C's, so the bit is
//!   only consumed when the size/pu_type condition is false.
//! * `rv60_decode_frame` ignores `execute2`'s return value: slice decode
//!   errors are swallowed and the (partially decoded) frame is still
//!   output.  The port reproduces this.
//! * The B-frame PTS formula `ref_pts[0] + (ts - ref_ts[0]) * ts_scale`
//!   is *unsigned* arithmetic in C (`ref_pts` is u64, `ref_ts` u32,
//!   `ts` int converted to u32): negative packet PTS wrap.  Ported with
//!   `wrapping_*`.
//! * I/P frames are output with a one-frame delay (the frame decoded by
//!   packet N is output when packet N+1 arrives); the flush packet
//!   (size 0) outputs the last `NEXT_PIC`.  B frames are output
//!   immediately.  The port models the `AVCodec` send/receive queue
//!   accordingly.
//! * `chroma_mc` reproduces an upstream bug: `x == 3 && y == 3` clamps
//!   `y = 2` ("tested with realplayer version 18.1.7.344 and 22.0.0.321").
//! * `luma_mc`'s `(cx != 3 || cy != 3)` path filters through a
//!   `70*64` scratch buffer with a 2-pixel border; the `cx == 3 && cy == 3`
//!   path is a plain 2x2 average.  The scratch reads at
//!   `src_base - 2*stride - 2` are always in-bounds: the direct path is
//!   guarded by `check_pos` (edge1/edge2 >= 2 for nonzero cx/cy) and the
//!   emulated path copies into a bordered buffer first.
//! * `pred_angle` returns `AVERROR_INVALIDDATA` for `imode > 34`;
//!   `decode_cu_r` propagates it.
//! * `decode_cu_r`'s `cu_split[1+4+16+64]` ring is written *before* the
//!   split check and read back by `deblock_cu_r` in the same order.
//! * `get_mv_dimensions` leaves `dim` untouched for `pu_type` values
//!   outside 0..=7 (unreachable: `pu_type` comes from `get_bits(2|3)`).
//! * `mv_pred`'s MEDIAN macro is a nested-ternary median; ported as a
//!   helper with the exact same comparison tree.
//! * `reconstruct_intra`'s `qsort(ipm_cand.list, 3, ...)` sorts all three
//!   slots even when `size < 3` (the tail is zero-initialised); the port
//!   sorts `[..3]`.
//! * `ff_rv60_idct16x16_add`'s first pass clips through
//!   `av_clip_intp2(x, 15)` (int16_t scratch); the 4x4/8x8 first passes
//!   do not clip.
//! * `quant` stores into `int16_t` coefficients: the C truncation
//!   (`coeffs[i] = quant(...)`) is reproduced with `as i16`.
//!
//! # Documented limits
//!
//! * **No slice threading.**  `AV_CODEC_CAP_SLICE_THREADS` is not modelled;
//!   `decode_slice` runs sequentially for `cu_y` in `0..cu_height`.
//! * **No frame threading / update_thread_context** (the C decoder does
//!   not implement it either).
//! * **`ff_rv60_decoder`** (the `FFCodec` registration struct) is not
//!   modelled; [`Rv60Decoder`] implements the crate's `Decoder` trait
//!   instead.
//! * **Out-of-contract buffer access panics.**  C reads/writes out of
//!   bounds for corrupt streams (e.g. a CU whose motion vector escapes
//!   the `check_pos`/emulated-edge guards — impossible for valid streams
//!   because `mc` always routes through one of the two guards); the
//!   safe-Rust port panics instead (crate convention, see `rv40.rs`).
//! * The VLC tables are built into owned `VlcTable`s rather than packed
//!   into the C `table_data[129148]` pool; decode results are identical.

// This is a literal port: C-style casts, single-letter names, long
// functions and many-argument signatures mirror libavcodec/rv60dec.c /
// rv60dsp.c on purpose.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::erasing_op,
    clippy::explicit_iter_loop,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::many_single_char_names,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::nonminimal_bool,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::unnecessary_cast
)]

use std::collections::VecDeque;
use std::sync::OnceLock;

use rustmpeg_bitstream::golomb::get_interleaved_se_golomb;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::unary::get_unary;
use rustmpeg_bitstream::vlc::{
    ff_vlc_init_sparse_flags, VlcData, VlcTable,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RV60;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_codec_core::videodsp::emulated_edge_mc_8;
use rustmpeg_util::char::av_clip_uint8;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// `AVERROR(EINVAL)` (libavutil/error.h) — returned by
/// `ff_set_dimensions` / `av_image_check_size2` for invalid dimensions.
pub const AVERROR_EINVAL: i32 = -22;
use rustmpeg_util::frame::AVFrame;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVPacket, AVERROR_EOF};

pub use crate::h263_tables::{AV_PICTURE_TYPE_B, AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P};

// ============================================================================
// libavcodec/avcodec.h / defs.h / libavutil/frame.h — constants
// ============================================================================

/// `AV_PICTURE_TYPE_NONE` (libavutil/avutil.h).
pub const AV_PICTURE_TYPE_NONE: i32 = 0;

/// `AV_FRAME_FLAG_KEY` (libavutil/frame.h).
pub const AV_FRAME_FLAG_KEY: i32 = 1 << 1;

/// `AVDISCARD_NONREF` (libavcodec/defs.h).
pub const AVDISCARD_NONREF: i32 = 8;
/// `AVDISCARD_NONKEY` (libavcodec/defs.h).
pub const AVDISCARD_NONKEY: i32 = 32;
/// `AVDISCARD_ALL` (libavcodec/defs.h).
pub const AVDISCARD_ALL: i32 = 48;

/// `AV_NOPTS_VALUE` (libavutil/avutil.h).
pub const AV_NOPTS_VALUE: i64 = i64::MIN;

/// `FFALIGN(x, a)` (libavutil/common.h).
#[inline]
pub const fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

/// `ff_log2(x)` for the power-of-two sizes used here (libavutil/intmath.h).
#[inline]
pub const fn ff_log2(x: i32) -> i32 {
    31 - x.leading_zeros() as i32
}

// ============================================================================
// libavcodec/rv60dec.c — frame_types / enums
// ============================================================================

/// `frame_types[4]` (rv60dec.c).
pub const FRAME_TYPES: [i32; 4] = [
    AV_PICTURE_TYPE_I,
    AV_PICTURE_TYPE_P,
    AV_PICTURE_TYPE_B,
    AV_PICTURE_TYPE_NONE,
];

/// `enum CUType` (rv60dec.c).
pub const CU_INTRA: i32 = 0;
/// `CU_INTER_MV`.
pub const CU_INTER_MV: i32 = 1;
/// `CU_SKIP`.
pub const CU_SKIP: i32 = 2;
/// `CU_INTER`.
pub const CU_INTER: i32 = 3;

/// `enum PUType` (rv60dec.c).
pub const PU_FULL: i32 = 0;
/// `PU_N2HOR`.
pub const PU_N2HOR: i32 = 1;
/// `PU_N2VER`.
pub const PU_N2VER: i32 = 2;
/// `PU_QUARTERS`.
pub const PU_QUARTERS: i32 = 3;
/// `PU_N4HOR`.
pub const PU_N4HOR: i32 = 4;
/// `PU_N34HOR`.
pub const PU_N34HOR: i32 = 5;
/// `PU_N4VER`.
pub const PU_N4VER: i32 = 6;
/// `PU_N34VER`.
pub const PU_N34VER: i32 = 7;

/// `enum IntraMode` (rv60dec.c).
pub const INTRAMODE_INDEX: i32 = 0;
/// `INTRAMODE_DC64`.
pub const INTRAMODE_DC64: i32 = 1;
/// `INTRAMODE_PLANE64`.
pub const INTRAMODE_PLANE64: i32 = 2;
/// `INTRAMODE_MODE`.
pub const INTRAMODE_MODE: i32 = 3;

/// `enum MVRefEnum` (rv60dec.c).
pub const MVREF_NONE: i32 = 0;
/// `MVREF_REF0`.
pub const MVREF_REF0: i32 = 1;
/// `MVREF_REF1`.
pub const MVREF_REF1: i32 = 2;
/// `MVREF_BREF`.
pub const MVREF_BREF: i32 = 4;
/// `MVREF_REF0ANDBREF`.
pub const MVREF_REF0ANDBREF: i32 = 5;
/// `MVREF_SKIP0`.
pub const MVREF_SKIP0: i32 = 6;
/// `MVREF_SKIP1`.
pub const MVREF_SKIP1: i32 = 7;
/// `MVREF_SKIP2`.
pub const MVREF_SKIP2: i32 = 8;
/// `MVREF_SKIP3`.
pub const MVREF_SKIP3: i32 = 9;

/// `skip_mv_ref[4]` (rv60dec.c).
pub const SKIP_MV_REF: [i32; 4] = [MVREF_SKIP0, MVREF_SKIP1, MVREF_SKIP2, MVREF_SKIP3];

/// `enum { TRANSFORM_* }` (rv60dec.c).
pub const TRANSFORM_NONE: i32 = 0;
/// `TRANSFORM_16X16`.
pub const TRANSFORM_16X16: i32 = 1;
/// `TRANSFORM_8X8`.
pub const TRANSFORM_8X8: i32 = 2;
/// `TRANSFORM_4X4`.
pub const TRANSFORM_4X4: i32 = 3;

/// `CUR_PIC` / `LAST_PIC` / `NEXT_PIC` (rv60dec.c).
pub const CUR_PIC: usize = 0;
/// `LAST_PIC`.
pub const LAST_PIC: usize = 1;
/// `NEXT_PIC`.
pub const NEXT_PIC: usize = 2;

/// `MAX_VLC_SIZE` (rv60dec.c).
pub const MAX_VLC_SIZE: usize = 864;

// ============================================================================
// libavcodec/rv60data.h — tables
// ============================================================================

/// `rv60_candidate_intra_angles[6]` (rv60data.h).
pub const RV60_CANDIDATE_INTRA_ANGLES: [u8; 6] = [0, 1, 10, 26, 18, 2];

/// `rv60_ipred_angle[9]` (rv60data.h).
pub const RV60_IPRED_ANGLE: [u8; 9] = [0, 2, 5, 9, 13, 17, 21, 26, 32];

/// `rv60_ipred_inv_angle[9]` (rv60data.h).
pub const RV60_IPRED_INV_ANGLE: [u16; 9] = [0, 4096, 1638, 910, 630, 482, 390, 315, 256];

/// `rv60_avail_mask[64]` (rv60data.h).
pub const RV60_AVAIL_MASK: [u8; 64] = [
    0, 1, 0, 3, 0, 1, 0, 7, 0, 1, 0, 3, 0, 1, 0, 0xF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0,
];

/// `rv60_edge1[4]` (rv60data.h).
pub const RV60_EDGE1: [u8; 4] = [0, 2, 2, 2];

/// `rv60_edge2[4]` (rv60data.h).
pub const RV60_EDGE2: [u8; 4] = [0, 3, 3, 3];

/// `rv60_qp_to_idx[64]` (rv60data.h).
pub const RV60_QP_TO_IDX: [u8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 0, 0,
];

/// `rv60_quants_b[32]` (rv60data.h).
pub const RV60_QUANTS_B: [u16; 32] = [
    60, 67, 76, 85, 96, 108, 121, 136, 152, 171, 192, 216, 242, 272, 305, 341, 383, 432, 481,
    544, 606, 683, 767, 854, 963, 1074, 1212, 1392, 1566, 1708, 1978, 2211,
];

/// `rv60_chroma_quant_dc[32]` (rv60data.h).
pub const RV60_CHROMA_QUANT_DC: [u8; 32] = [
    0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 17, 18, 18, 19, 20, 20,
    21, 21, 22, 22, 23, 23,
];

/// `rv60_chroma_quant_ac[32]` (rv60data.h).
pub const RV60_CHROMA_QUANT_AC: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 22, 22,
    23, 23, 24, 24, 25, 25,
];

/// `rv60_dsc_to_lx[][4]` (rv60data.h), flattened.
pub const RV60_DSC_TO_LX: [[u8; 4]; 107] = [
    [0, 0, 0, 1],
    [0, 0, 0, 2],
    [0, 0, 1, 0],
    [0, 0, 1, 1],
    [0, 0, 1, 2],
    [0, 0, 2, 0],
    [0, 0, 2, 1],
    [0, 0, 2, 2],
    [0, 1, 0, 0],
    [0, 1, 0, 1],
    [0, 1, 0, 2],
    [0, 1, 1, 0],
    [0, 1, 1, 1],
    [0, 1, 1, 2],
    [0, 1, 2, 0],
    [0, 1, 2, 1],
    [0, 1, 2, 2],
    [0, 2, 0, 0],
    [0, 2, 0, 1],
    [0, 2, 0, 2],
    [0, 2, 1, 0],
    [0, 2, 1, 1],
    [0, 2, 1, 2],
    [0, 2, 2, 0],
    [0, 2, 2, 1],
    [0, 2, 2, 2],
    [1, 0, 0, 0],
    [1, 0, 0, 1],
    [1, 0, 0, 2],
    [1, 0, 1, 0],
    [1, 0, 1, 1],
    [1, 0, 1, 2],
    [1, 0, 2, 0],
    [1, 0, 2, 1],
    [1, 0, 2, 2],
    [1, 1, 0, 0],
    [1, 1, 0, 1],
    [1, 1, 0, 2],
    [1, 1, 1, 0],
    [1, 1, 1, 1],
    [1, 1, 1, 2],
    [1, 1, 2, 0],
    [1, 1, 2, 1],
    [1, 1, 2, 2],
    [1, 2, 0, 0],
    [1, 2, 0, 1],
    [1, 2, 0, 2],
    [1, 2, 1, 0],
    [1, 2, 1, 1],
    [1, 2, 1, 2],
    [1, 2, 2, 0],
    [1, 2, 2, 1],
    [1, 2, 2, 2],
    [2, 0, 0, 0],
    [2, 0, 0, 1],
    [2, 0, 0, 2],
    [2, 0, 1, 0],
    [2, 0, 1, 1],
    [2, 0, 1, 2],
    [2, 0, 2, 0],
    [2, 0, 2, 1],
    [2, 0, 2, 2],
    [2, 1, 0, 0],
    [2, 1, 0, 1],
    [2, 1, 0, 2],
    [2, 1, 1, 0],
    [2, 1, 1, 1],
    [2, 1, 1, 2],
    [2, 1, 2, 0],
    [2, 1, 2, 1],
    [2, 1, 2, 2],
    [2, 2, 0, 0],
    [2, 2, 0, 1],
    [2, 2, 0, 2],
    [2, 2, 1, 0],
    [2, 2, 1, 1],
    [2, 2, 1, 2],
    [2, 2, 2, 0],
    [2, 2, 2, 1],
    [2, 2, 2, 2],
    [3, 0, 0, 0],
    [3, 0, 0, 1],
    [3, 0, 0, 2],
    [3, 0, 1, 0],
    [3, 0, 1, 1],
    [3, 0, 1, 2],
    [3, 0, 2, 0],
    [3, 0, 2, 1],
    [3, 0, 2, 2],
    [3, 1, 0, 0],
    [3, 1, 0, 1],
    [3, 1, 0, 2],
    [3, 1, 1, 0],
    [3, 1, 1, 1],
    [3, 1, 1, 2],
    [3, 1, 2, 0],
    [3, 1, 2, 1],
    [3, 1, 2, 2],
    [3, 2, 0, 0],
    [3, 2, 0, 1],
    [3, 2, 0, 2],
    [3, 2, 1, 0],
    [3, 2, 1, 1],
    [3, 2, 1, 2],
    [3, 2, 2, 0],
    [3, 2, 2, 1],
    [3, 2, 2, 2],
];

/// `rv60_deblock_limits[32][4]` (rv60data.h).
pub const RV60_DEBLOCK_LIMITS: [[u8; 4]; 32] = [
    [0, 0, 128, 0],
    [0, 0, 128, 0],
    [0, 0, 128, 0],
    [0, 0, 128, 0],
    [0, 0, 128, 0],
    [0, 0, 128, 0],
    [0, 0, 128, 0],
    [0, 0, 128, 0],
    [0, 0, 128, 3],
    [0, 1, 128, 3],
    [0, 1, 122, 3],
    [1, 1, 96, 4],
    [1, 1, 75, 4],
    [1, 1, 59, 4],
    [1, 1, 47, 6],
    [1, 1, 37, 6],
    [1, 1, 29, 6],
    [1, 2, 23, 7],
    [1, 2, 18, 8],
    [1, 2, 15, 8],
    [1, 2, 13, 9],
    [2, 3, 11, 9],
    [2, 3, 10, 10],
    [2, 3, 9, 10],
    [2, 4, 8, 11],
    [3, 4, 7, 11],
    [3, 5, 6, 12],
    [3, 5, 5, 13],
    [3, 5, 4, 14],
    [4, 7, 3, 15],
    [5, 8, 2, 16],
    [5, 9, 1, 17],
];

// ============================================================================
// libavcodec/rv60dsp.c — vendored IDCT kernels
// ============================================================================

/// `ff_rv60_idct4x4_add` (rv60dsp.c) — 4x4 inverse DCT + rounded add.
///
/// Vendored from `libavcodec/rv60dsp.c` (the `rv60dsp.rs` module is ported
/// separately; this copy keeps the decoder self-contained, same convention
/// as `rv40.rs`).  `block` is the 16 i16 coefficients, `dst` the block
/// origin, `dst_stride` the byte stride.
pub fn ff_rv60_idct4x4_add(block: &[i16], dst: &mut [u8], dst_stride: isize) {
    let mut tmp = [0i32; 16];
    // IDCT4X4(block, 1, 4, tmp, 1, 4) with STORE(a,b) = a = b
    for y in 0..4 {
        let a = i32::from(block[y + 0 * 4]);
        let b = i32::from(block[y + 1 * 4]);
        let c = i32::from(block[y + 2 * 4]);
        let d = i32::from(block[y + 3 * 4]);
        let t0 = 13 * (a + c);
        let t1 = 13 * (a - c);
        let t2 = 7 * b - 17 * d;
        let t3 = 7 * d + 17 * b;
        tmp[y * 1 + 0 * 4] = (t0 + t3 + 16) >> 5;
        tmp[y * 1 + 1 * 4] = (t1 + t2 + 16) >> 5;
        tmp[y * 1 + 2 * 4] = (t1 - t2 + 16) >> 5;
        tmp[y * 1 + 3 * 4] = (t0 - t3 + 16) >> 5;
    }
    // IDCT4X4(tmp, 4, 1, dst, dst_stride, 1) with STORE(a,b) = a = clip_uint8(a+b)
    let stride = dst_stride as usize;
    for y in 0..4 {
        let a = tmp[y * 4 + 0];
        let b = tmp[y * 4 + 1];
        let c = tmp[y * 4 + 2];
        let d = tmp[y * 4 + 3];
        let t0 = 13 * (a + c);
        let t1 = 13 * (a - c);
        let t2 = 7 * b - 17 * d;
        let t3 = 7 * d + 17 * b;
        dst[y * stride + 0] = av_clip_uint8(dst[y * stride + 0] as i32 + ((t0 + t3 + 16) >> 5));
        dst[y * stride + 1] = av_clip_uint8(dst[y * stride + 1] as i32 + ((t1 + t2 + 16) >> 5));
        dst[y * stride + 2] = av_clip_uint8(dst[y * stride + 2] as i32 + ((t1 - t2 + 16) >> 5));
        dst[y * stride + 3] = av_clip_uint8(dst[y * stride + 3] as i32 + ((t0 - t3 + 16) >> 5));
    }
}

/// `ff_rv60_idct8x8_add` (rv60dsp.c) — 8x8 inverse DCT + rounded add.
pub fn ff_rv60_idct8x8_add(block: &[i16], dst: &mut [u8], dst_stride: isize) {
    let mut tmp = [0i32; 64];
    // IDCT8X8(block, 1, 8, tmp, 1, 8) with STORE(a,b) = a = b
    for y in 0..8 {
        let a = i32::from(block[y + 0 * 8]);
        let b = i32::from(block[y + 1 * 8]);
        let c = i32::from(block[y + 2 * 8]);
        let d = i32::from(block[y + 3 * 8]);
        let e = i32::from(block[y + 4 * 8]);
        let f = i32::from(block[y + 5 * 8]);
        let g = i32::from(block[y + 6 * 8]);
        let h = i32::from(block[y + 7 * 8]);
        let t0 = 37 * (a + e);
        let t1 = 37 * (a - e);
        let t2 = 48 * c + 20 * g;
        let t3 = 20 * c - 48 * g;
        let t4 = t0 + t2;
        let t5 = t0 - t2;
        let t6 = t1 + t3;
        let t7 = t1 - t3;
        let t8 = 51 * b + 43 * d + 29 * f + 10 * h;
        let t9 = 43 * b - 10 * d - 51 * f - 29 * h;
        let ta = 29 * b - 51 * d + 10 * f + 43 * h;
        let tb = 10 * b - 29 * d + 43 * f - 51 * h;
        tmp[y * 1 + 0 * 8] = (t4 + t8 + 64) >> 7;
        tmp[y * 1 + 1 * 8] = (t6 + t9 + 64) >> 7;
        tmp[y * 1 + 2 * 8] = (t7 + ta + 64) >> 7;
        tmp[y * 1 + 3 * 8] = (t5 + tb + 64) >> 7;
        tmp[y * 1 + 4 * 8] = (t5 - tb + 64) >> 7;
        tmp[y * 1 + 5 * 8] = (t7 - ta + 64) >> 7;
        tmp[y * 1 + 6 * 8] = (t6 - t9 + 64) >> 7;
        tmp[y * 1 + 7 * 8] = (t4 - t8 + 64) >> 7;
    }
    // IDCT8X8(tmp, 8, 1, dst, dst_stride, 1) with STORE(a,b) = a = clip_uint8(a+b)
    let stride = dst_stride as usize;
    for y in 0..8 {
        let a = tmp[y * 8 + 0];
        let b = tmp[y * 8 + 1];
        let c = tmp[y * 8 + 2];
        let d = tmp[y * 8 + 3];
        let e = tmp[y * 8 + 4];
        let f = tmp[y * 8 + 5];
        let g = tmp[y * 8 + 6];
        let h = tmp[y * 8 + 7];
        let t0 = 37 * (a + e);
        let t1 = 37 * (a - e);
        let t2 = 48 * c + 20 * g;
        let t3 = 20 * c - 48 * g;
        let t4 = t0 + t2;
        let t5 = t0 - t2;
        let t6 = t1 + t3;
        let t7 = t1 - t3;
        let t8 = 51 * b + 43 * d + 29 * f + 10 * h;
        let t9 = 43 * b - 10 * d - 51 * f - 29 * h;
        let ta = 29 * b - 51 * d + 10 * f + 43 * h;
        let tb = 10 * b - 29 * d + 43 * f - 51 * h;
        dst[y * stride + 0] = av_clip_uint8(dst[y * stride + 0] as i32 + ((t4 + t8 + 64) >> 7));
        dst[y * stride + 1] = av_clip_uint8(dst[y * stride + 1] as i32 + ((t6 + t9 + 64) >> 7));
        dst[y * stride + 2] = av_clip_uint8(dst[y * stride + 2] as i32 + ((t7 + ta + 64) >> 7));
        dst[y * stride + 3] = av_clip_uint8(dst[y * stride + 3] as i32 + ((t5 + tb + 64) >> 7));
        dst[y * stride + 4] = av_clip_uint8(dst[y * stride + 4] as i32 + ((t5 - tb + 64) >> 7));
        dst[y * stride + 5] = av_clip_uint8(dst[y * stride + 5] as i32 + ((t7 - ta + 64) >> 7));
        dst[y * stride + 6] = av_clip_uint8(dst[y * stride + 6] as i32 + ((t6 - t9 + 64) >> 7));
        dst[y * stride + 7] = av_clip_uint8(dst[y * stride + 7] as i32 + ((t4 - t8 + 64) >> 7));
    }
}

/// `ff_rv60_idct16x16_add` (rv60dsp.c) — 16x16 inverse DCT + rounded add.
///
/// The first pass clips through `av_clip_intp2(x, 15)` (int16_t scratch).
pub fn ff_rv60_idct16x16_add(block: &[i16], dst: &mut [u8], dst_stride: isize) {
    let mut tmp = [0i16; 256];
    // IDCT16X16(block, 1, 16, tmp, 1, 16) with STORE(a,x) = a = av_clip_intp2(x, 15)
    for y in 0..16 {
        let a = i32::from(block[y + 0 * 16]);
        let b = i32::from(block[y + 1 * 16]);
        let c = i32::from(block[y + 2 * 16]);
        let d = i32::from(block[y + 3 * 16]);
        let e = i32::from(block[y + 4 * 16]);
        let f = i32::from(block[y + 5 * 16]);
        let g = i32::from(block[y + 6 * 16]);
        let h = i32::from(block[y + 7 * 16]);
        let i = i32::from(block[y + 8 * 16]);
        let j = i32::from(block[y + 9 * 16]);
        let k = i32::from(block[y + 10 * 16]);
        let l = i32::from(block[y + 11 * 16]);
        let m = i32::from(block[y + 12 * 16]);
        let n = i32::from(block[y + 13 * 16]);
        let o = i32::from(block[y + 14 * 16]);
        let p = i32::from(block[y + 15 * 16]);
        let t0 = 26 * (a + i);
        let t1 = 26 * (a - i);
        let t2 = 14 * e - 34 * m;
        let t3 = 34 * e + 14 * m;
        let t4 = t0 + t3;
        let t5 = t0 - t3;
        let t6 = t1 + t2;
        let t7 = t1 - t2;
        let tmp00 = 31 * c - 7 * g - 36 * k - 20 * o;
        let tmp01 = 36 * c + 31 * g + 20 * k + 7 * o;
        let tmp02 = 20 * c - 36 * g + 7 * k + 31 * o;
        let tmp03 = 7 * c - 20 * g + 31 * k - 36 * o;
        let tm0 = t4 + tmp01;
        let tm1 = t4 - tmp01;
        let tm2 = t5 + tmp03;
        let tm3 = t5 - tmp03;
        let tm4 = t6 + tmp00;
        let tm5 = t6 - tmp00;
        let tm6 = t7 + tmp02;
        let tm7 = t7 - tmp02;
        let tt0 = 37 * b + 35 * d + 32 * f + 28 * h + 23 * j + 17 * l + 11 * n + 4 * p;
        let tt1 = 35 * b + 23 * d + 4 * f - 17 * h - 32 * j - 37 * l - 28 * n - 11 * p;
        let tt2 = 32 * b + 4 * d - 28 * f - 35 * h - 11 * j + 23 * l + 37 * n + 17 * p;
        let tt3 = 28 * b - 17 * d - 35 * f + 4 * h + 37 * j + 11 * l - 32 * n - 23 * p;
        let tt4 = 23 * b - 32 * d - 11 * f + 37 * h - 4 * j - 35 * l + 17 * n + 28 * p;
        let tt5 = 17 * b - 37 * d + 23 * f + 11 * h - 35 * j + 28 * l + 4 * n - 32 * p;
        let tt6 = 11 * b - 28 * d + 37 * f - 32 * h + 17 * j + 4 * l - 23 * n + 35 * p;
        let tt7 = 4 * b - 11 * d + 17 * f - 23 * h + 28 * j - 32 * l + 35 * n - 37 * p;
        tmp[y * 1 + 0 * 16] = av_clip_intp2(tm0 + tt0 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 1 * 16] = av_clip_intp2(tm4 + tt1 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 2 * 16] = av_clip_intp2(tm6 + tt2 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 3 * 16] = av_clip_intp2(tm2 + tt3 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 4 * 16] = av_clip_intp2(tm3 + tt4 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 5 * 16] = av_clip_intp2(tm7 + tt5 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 6 * 16] = av_clip_intp2(tm5 + tt6 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 7 * 16] = av_clip_intp2(tm1 + tt7 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 8 * 16] = av_clip_intp2(tm1 - tt7 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 9 * 16] = av_clip_intp2(tm5 - tt6 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 10 * 16] = av_clip_intp2(tm7 - tt5 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 11 * 16] = av_clip_intp2(tm3 - tt4 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 12 * 16] = av_clip_intp2(tm2 - tt3 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 13 * 16] = av_clip_intp2(tm6 - tt2 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 14 * 16] = av_clip_intp2(tm4 - tt1 + 64 >> 7, 15) as i16;
        tmp[y * 1 + 15 * 16] = av_clip_intp2(tm0 - tt0 + 64 >> 7, 15) as i16;
    }
    // IDCT16X16(tmp, 16, 1, dst, dst_stride, 1) with STORE(a,x) = a = clip_uint8(a+x)
    let stride = dst_stride as usize;
    for y in 0..16 {
        let a = i32::from(tmp[y * 16 + 0]);
        let b = i32::from(tmp[y * 16 + 1]);
        let c = i32::from(tmp[y * 16 + 2]);
        let d = i32::from(tmp[y * 16 + 3]);
        let e = i32::from(tmp[y * 16 + 4]);
        let f = i32::from(tmp[y * 16 + 5]);
        let g = i32::from(tmp[y * 16 + 6]);
        let h = i32::from(tmp[y * 16 + 7]);
        let i = i32::from(tmp[y * 16 + 8]);
        let j = i32::from(tmp[y * 16 + 9]);
        let k = i32::from(tmp[y * 16 + 10]);
        let l = i32::from(tmp[y * 16 + 11]);
        let m = i32::from(tmp[y * 16 + 12]);
        let n = i32::from(tmp[y * 16 + 13]);
        let o = i32::from(tmp[y * 16 + 14]);
        let p = i32::from(tmp[y * 16 + 15]);
        let t0 = 26 * (a + i);
        let t1 = 26 * (a - i);
        let t2 = 14 * e - 34 * m;
        let t3 = 34 * e + 14 * m;
        let t4 = t0 + t3;
        let t5 = t0 - t3;
        let t6 = t1 + t2;
        let t7 = t1 - t2;
        let tmp00 = 31 * c - 7 * g - 36 * k - 20 * o;
        let tmp01 = 36 * c + 31 * g + 20 * k + 7 * o;
        let tmp02 = 20 * c - 36 * g + 7 * k + 31 * o;
        let tmp03 = 7 * c - 20 * g + 31 * k - 36 * o;
        let tm0 = t4 + tmp01;
        let tm1 = t4 - tmp01;
        let tm2 = t5 + tmp03;
        let tm3 = t5 - tmp03;
        let tm4 = t6 + tmp00;
        let tm5 = t6 - tmp00;
        let tm6 = t7 + tmp02;
        let tm7 = t7 - tmp02;
        let tt0 = 37 * b + 35 * d + 32 * f + 28 * h + 23 * j + 17 * l + 11 * n + 4 * p;
        let tt1 = 35 * b + 23 * d + 4 * f - 17 * h - 32 * j - 37 * l - 28 * n - 11 * p;
        let tt2 = 32 * b + 4 * d - 28 * f - 35 * h - 11 * j + 23 * l + 37 * n + 17 * p;
        let tt3 = 28 * b - 17 * d - 35 * f + 4 * h + 37 * j + 11 * l - 32 * n - 23 * p;
        let tt4 = 23 * b - 32 * d - 11 * f + 37 * h - 4 * j - 35 * l + 17 * n + 28 * p;
        let tt5 = 17 * b - 37 * d + 23 * f + 11 * h - 35 * j + 28 * l + 4 * n - 32 * p;
        let tt6 = 11 * b - 28 * d + 37 * f - 32 * h + 17 * j + 4 * l - 23 * n + 35 * p;
        let tt7 = 4 * b - 11 * d + 17 * f - 23 * h + 28 * j - 32 * l + 35 * n - 37 * p;
        dst[y * stride + 0] = av_clip_uint8(dst[y * stride + 0] as i32 + (tm0 + tt0 + 64 >> 7));
        dst[y * stride + 1] = av_clip_uint8(dst[y * stride + 1] as i32 + (tm4 + tt1 + 64 >> 7));
        dst[y * stride + 2] = av_clip_uint8(dst[y * stride + 2] as i32 + (tm6 + tt2 + 64 >> 7));
        dst[y * stride + 3] = av_clip_uint8(dst[y * stride + 3] as i32 + (tm2 + tt3 + 64 >> 7));
        dst[y * stride + 4] = av_clip_uint8(dst[y * stride + 4] as i32 + (tm3 + tt4 + 64 >> 7));
        dst[y * stride + 5] = av_clip_uint8(dst[y * stride + 5] as i32 + (tm7 + tt5 + 64 >> 7));
        dst[y * stride + 6] = av_clip_uint8(dst[y * stride + 6] as i32 + (tm5 + tt6 + 64 >> 7));
        dst[y * stride + 7] = av_clip_uint8(dst[y * stride + 7] as i32 + (tm1 + tt7 + 64 >> 7));
        dst[y * stride + 8] = av_clip_uint8(dst[y * stride + 8] as i32 + (tm1 - tt7 + 64 >> 7));
        dst[y * stride + 9] = av_clip_uint8(dst[y * stride + 9] as i32 + (tm5 - tt6 + 64 >> 7));
        dst[y * stride + 10] = av_clip_uint8(dst[y * stride + 10] as i32 + (tm7 - tt5 + 64 >> 7));
        dst[y * stride + 11] = av_clip_uint8(dst[y * stride + 11] as i32 + (tm3 - tt4 + 64 >> 7));
        dst[y * stride + 12] = av_clip_uint8(dst[y * stride + 12] as i32 + (tm2 - tt3 + 64 >> 7));
        dst[y * stride + 13] = av_clip_uint8(dst[y * stride + 13] as i32 + (tm6 - tt2 + 64 >> 7));
        dst[y * stride + 14] = av_clip_uint8(dst[y * stride + 14] as i32 + (tm4 - tt1 + 64 >> 7));
        dst[y * stride + 15] = av_clip_uint8(dst[y * stride + 15] as i32 + (tm0 - tt0 + 64 >> 7));
    }
}

/// `av_clip_intp2(a, p)` (libavutil/common.h) — clip to a signed p-bit range.
///
/// The unsigned wrap-around test is what makes `a = -32768` / `a = 32767`
/// (the `int16_t` extremes) pass through unclipped for `p = 15`.
#[inline]
pub fn av_clip_intp2(a: i32, p: u32) -> i32 {
    if (a as u32).wrapping_add(1u32 << p) & !((2u32 << p) - 1) != 0 {
        (a >> 31) ^ ((1i32 << p) - 1)
    } else {
        a
    }
}

// ============================================================================
// libavcodec/rv60vlcs.h — tables (generated)
// ============================================================================

// Auto-generated from libavcodec/rv60vlcs.h (FFmpeg release/9.1).
// Do not edit by hand; regenerate with gen_rv60vlcs.py.

/// `rv60_cbp8_lens[7][4][64]` (rv60vlcs.h), flattened.
pub const RV60_CBP8_LENS: [u8; 7 * 4 * 64] = [
    7, 7, 7, 7, 7, 7, 8, 6, 7, 7, 7, 6, 7, 6, 6, 4,
    8, 8, 8, 7, 8, 7, 8, 6, 8, 8, 7, 6, 7, 6, 6, 3,
    9, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 4,
    9, 9, 9, 7, 9, 7, 8, 5, 9, 8, 7, 5, 7, 5, 5, 2,
    7, 4, 9, 4, 12, 6, 10, 5, 14, 9, 12, 8, 12, 7, 11, 3,
    9, 5, 11, 6, 12, 6, 11, 4, 14, 9, 13, 8, 12, 7, 11, 3,
    10, 5, 12, 6, 14, 6, 13, 6, 15, 11, 15, 10, 15, 9, 13, 5,
    11, 5, 14, 5, 13, 5, 12, 4, 15, 10, 14, 8, 14, 7, 12, 3,
    5, 6, 6, 6, 6, 6, 7, 6, 6, 7, 6, 6, 6, 6, 6, 3,
    7, 7, 7, 7, 7, 7, 8, 6, 7, 8, 7, 6, 7, 6, 6, 3,
    9, 9, 9, 9, 9, 9, 10, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    9, 9, 10, 8, 9, 8, 9, 7, 9, 9, 9, 7, 8, 7, 7, 2,
    8, 4, 7, 4, 10, 5, 9, 4, 12, 8, 10, 7, 11, 7, 9, 4,
    9, 5, 10, 5, 10, 6, 11, 5, 14, 9, 13, 8, 12, 7, 10, 3,
    11, 6, 12, 6, 13, 7, 13, 6, 15, 11, 14, 9, 14, 10, 13, 5,
    11, 6, 12, 6, 12, 6, 13, 5, 15, 10, 14, 9, 14, 8, 12, 2,
    7, 7, 7, 7, 7, 7, 8, 6, 7, 7, 7, 6, 7, 6, 6, 4,
    8, 8, 8, 7, 8, 7, 8, 6, 8, 8, 7, 6, 7, 6, 6, 3,
    9, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 4,
    9, 9, 9, 7, 9, 7, 8, 5, 9, 8, 7, 5, 7, 5, 5, 2,
    7, 4, 9, 4, 12, 6, 10, 5, 14, 9, 12, 8, 12, 7, 11, 3,
    9, 5, 11, 6, 12, 6, 11, 4, 14, 9, 13, 8, 12, 7, 11, 3,
    10, 5, 12, 6, 14, 6, 13, 6, 15, 11, 15, 10, 15, 9, 13, 5,
    11, 5, 14, 5, 13, 5, 12, 4, 15, 10, 14, 8, 14, 7, 12, 3,
    5, 6, 6, 6, 6, 6, 7, 6, 6, 7, 6, 6, 6, 6, 6, 3,
    7, 7, 7, 7, 7, 7, 8, 6, 7, 8, 7, 6, 7, 6, 6, 3,
    9, 9, 9, 9, 9, 9, 10, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    9, 9, 10, 8, 9, 8, 9, 7, 9, 9, 9, 7, 8, 7, 7, 2,
    8, 4, 7, 4, 10, 5, 9, 4, 12, 8, 10, 7, 11, 7, 9, 4,
    9, 5, 10, 5, 10, 6, 11, 5, 14, 9, 13, 8, 12, 7, 10, 3,
    11, 6, 12, 6, 13, 7, 13, 6, 15, 11, 14, 9, 14, 10, 13, 5,
    11, 6, 12, 6, 12, 6, 13, 5, 15, 10, 14, 9, 14, 8, 12, 2,
    5, 6, 6, 6, 6, 6, 7, 6, 6, 7, 6, 5, 6, 6, 5, 4,
    7, 7, 7, 7, 7, 7, 8, 6, 7, 8, 7, 6, 7, 6, 6, 4,
    8, 8, 8, 8, 8, 8, 9, 7, 8, 9, 8, 7, 8, 7, 7, 5,
    8, 8, 9, 7, 8, 7, 8, 6, 9, 8, 7, 6, 7, 6, 6, 2,
    5, 2, 9, 5, 9, 5, 10, 4, 9, 7, 10, 6, 10, 6, 9, 3,
    8, 4, 11, 6, 9, 5, 11, 5, 11, 8, 12, 8, 11, 8, 11, 5,
    9, 5, 13, 7, 13, 7, 14, 7, 14, 10, 14, 9, 14, 9, 13, 6,
    10, 5, 14, 6, 12, 5, 14, 5, 14, 10, 14, 9, 14, 8, 14, 5,
    4, 5, 6, 5, 5, 6, 6, 5, 5, 6, 5, 5, 5, 5, 5, 3,
    7, 7, 8, 7, 7, 7, 8, 6, 7, 8, 7, 6, 7, 6, 6, 3,
    9, 9, 10, 9, 9, 9, 10, 8, 9, 10, 9, 8, 8, 8, 8, 5,
    10, 10, 10, 9, 10, 9, 10, 7, 10, 10, 9, 7, 9, 7, 7, 4,
    6, 3, 7, 4, 8, 4, 8, 4, 9, 7, 9, 6, 8, 6, 7, 3,
    9, 5, 10, 6, 9, 5, 10, 5, 12, 9, 11, 8, 10, 6, 9, 3,
    10, 5, 12, 7, 12, 7, 12, 7, 14, 11, 13, 9, 13, 9, 11, 5,
    10, 6, 12, 7, 11, 7, 13, 6, 14, 11, 13, 9, 13, 8, 11, 4,
    4, 5, 5, 5, 6, 6, 7, 6, 5, 6, 5, 5, 6, 5, 5, 4,
    7, 7, 7, 7, 8, 7, 8, 6, 8, 8, 7, 6, 7, 6, 6, 4,
    8, 8, 8, 8, 8, 8, 9, 7, 8, 9, 7, 7, 8, 7, 7, 5,
    8, 8, 9, 7, 8, 7, 9, 6, 9, 9, 7, 6, 7, 6, 6, 3,
    3, 2, 9, 4, 9, 4, 11, 5, 9, 7, 10, 7, 11, 7, 10, 5,
    7, 4, 12, 6, 10, 5, 13, 6, 13, 9, 14, 9, 13, 9, 14, 6,
    7, 4, 13, 6, 12, 6, 14, 7, 14, 10, 14, 10, 14, 10, 15, 8,
    9, 4, 13, 6, 12, 6, 15, 6, 14, 10, 15, 9, 15, 9, 14, 6,
    3, 5, 5, 5, 5, 5, 6, 5, 5, 6, 5, 5, 4, 5, 5, 3,
    7, 7, 8, 7, 7, 7, 8, 6, 7, 8, 7, 7, 7, 7, 6, 4,
    8, 9, 9, 8, 9, 8, 9, 8, 9, 9, 8, 8, 8, 8, 8, 6,
    10, 10, 10, 9, 9, 8, 10, 8, 10, 10, 9, 8, 8, 8, 8, 5,
    5, 2, 7, 4, 7, 4, 8, 4, 9, 6, 8, 6, 8, 5, 7, 3,
    8, 4, 10, 6, 9, 6, 10, 6, 12, 9, 11, 8, 10, 7, 9, 5,
    9, 5, 11, 7, 11, 7, 12, 7, 14, 10, 12, 9, 13, 9, 11, 6,
    10, 6, 12, 7, 11, 7, 12, 7, 14, 11, 13, 9, 13, 9, 12, 6,
    4, 5, 5, 5, 5, 5, 6, 6, 5, 6, 5, 5, 5, 5, 5, 4,
    7, 7, 7, 7, 7, 7, 8, 6, 7, 8, 7, 6, 7, 7, 6, 4,
    7, 8, 8, 8, 8, 8, 9, 7, 8, 9, 7, 7, 8, 7, 7, 5,
    8, 8, 8, 7, 8, 7, 9, 6, 9, 8, 7, 6, 7, 6, 6, 4,
    3, 1, 9, 5, 10, 5, 13, 6, 11, 9, 12, 8, 15, 10, 14, 8,
    7, 4, 13, 6, 12, 6, 15, 7, 15, 11, 15, 11, 15, 11, 15, 8,
    7, 4, 13, 7, 13, 7, 15, 8, 15, 12, 15, 11, 15, 12, 15, 9,
    9, 5, 14, 6, 13, 7, 15, 7, 15, 12, 15, 11, 15, 11, 15, 7,
    3, 4, 4, 4, 4, 5, 6, 5, 4, 6, 5, 5, 4, 5, 5, 4,
    7, 8, 8, 7, 7, 7, 8, 7, 7, 8, 7, 7, 7, 7, 7, 6,
    8, 8, 8, 8, 8, 8, 9, 8, 8, 9, 8, 8, 8, 8, 8, 6,
    10, 10, 10, 9, 9, 9, 10, 9, 10, 10, 9, 9, 9, 9, 9, 7,
    5, 1, 7, 4, 7, 4, 8, 5, 10, 7, 8, 6, 8, 6, 7, 4,
    8, 5, 10, 6, 10, 7, 11, 7, 12, 10, 11, 9, 11, 9, 10, 7,
    9, 5, 11, 7, 11, 7, 11, 8, 13, 11, 12, 9, 12, 10, 11, 8,
    9, 7, 11, 8, 12, 8, 13, 8, 14, 12, 13, 10, 14, 11, 12, 8,
    3, 5, 5, 5, 5, 5, 6, 6, 4, 6, 5, 5, 5, 5, 5, 4,
    6, 7, 7, 7, 7, 7, 8, 7, 7, 8, 7, 7, 7, 7, 7, 5,
    7, 8, 8, 8, 8, 8, 9, 8, 8, 9, 7, 7, 8, 7, 7, 6,
    8, 8, 8, 7, 8, 7, 9, 6, 8, 9, 7, 7, 8, 7, 7, 4,
    2, 1, 10, 5, 10, 6, 15, 8, 14, 11, 14, 10, 15, 11, 15, 9,
    7, 4, 13, 7, 13, 7, 15, 8, 15, 13, 15, 12, 15, 12, 15, 10,
    7, 5, 13, 8, 13, 8, 15, 10, 15, 14, 15, 12, 15, 13, 15, 10,
    9, 5, 14, 7, 14, 8, 15, 8, 15, 13, 15, 12, 15, 12, 15, 9,
    2, 4, 4, 5, 4, 5, 6, 5, 4, 6, 5, 5, 4, 5, 5, 5,
    7, 8, 8, 8, 7, 8, 9, 8, 7, 9, 8, 8, 8, 8, 8, 7,
    7, 8, 8, 8, 8, 8, 9, 8, 8, 10, 8, 9, 8, 9, 9, 7,
    9, 10, 10, 10, 9, 9, 11, 9, 10, 11, 10, 10, 9, 10, 10, 8,
    4, 1, 6, 4, 6, 4, 8, 5, 9, 8, 8, 7, 8, 7, 7, 6,
    8, 4, 9, 6, 9, 7, 11, 8, 12, 10, 11, 10, 11, 10, 11, 8,
    8, 5, 10, 7, 10, 8, 11, 9, 13, 11, 11, 10, 12, 10, 11, 9,
    9, 6, 11, 8, 12, 9, 13, 9, 14, 13, 13, 11, 14, 11, 13, 9,
    2, 4, 4, 5, 4, 5, 6, 6, 4, 6, 5, 6, 5, 6, 5, 5,
    6, 7, 7, 7, 7, 8, 8, 8, 7, 8, 7, 8, 7, 8, 8, 7,
    7, 8, 8, 8, 8, 8, 9, 8, 8, 9, 8, 8, 8, 8, 8, 7,
    8, 8, 8, 8, 8, 8, 9, 8, 8, 9, 8, 8, 8, 8, 8, 7,
    1, 2, 9, 5, 9, 6, 14, 8, 14, 11, 14, 11, 14, 11, 14, 10,
    6, 4, 12, 7, 13, 8, 14, 10, 14, 14, 14, 13, 14, 13, 14, 12,
    6, 5, 13, 8, 13, 9, 14, 11, 14, 14, 14, 13, 14, 14, 14, 12,
    7, 5, 14, 8, 14, 9, 14, 11, 14, 14, 14, 14, 14, 14, 14, 12,
    1, 4, 4, 6, 4, 5, 6, 7, 4, 6, 5, 7, 5, 7, 7, 7,
    7, 8, 9, 9, 8, 9, 10, 10, 8, 10, 9, 11, 9, 10, 10, 10,
    7, 9, 9, 10, 9, 9, 10, 10, 9, 11, 10, 11, 10, 10, 10, 10,
    9, 11, 11, 11, 10, 11, 12, 12, 11, 12, 11, 12, 11, 12, 12, 11,
    2, 1, 6, 4, 7, 5, 9, 8, 10, 9, 9, 8, 10, 9, 9, 8,
    8, 5, 11, 8, 11, 9, 13, 11, 14, 13, 13, 12, 14, 12, 14, 11,
    8, 5, 11, 8, 12, 9, 13, 11, 14, 13, 14, 12, 13, 13, 13, 12,
    9, 6, 12, 9, 13, 10, 14, 12, 14, 14, 14, 13, 14, 14, 14, 12,
];

/// `rv60_cbp16_lens[7][3][4][64]` (rv60vlcs.h), flattened.
pub const RV60_CBP16_LENS: [u8; 7 * 3 * 4 * 64] = [
    9, 6, 7, 4, 11, 6, 10, 5, 11, 8, 10, 6, 12, 8, 11, 5,
    10, 6, 9, 5, 12, 6, 11, 5, 12, 9, 11, 7, 13, 8, 11, 4,
    10, 7, 8, 5, 12, 7, 11, 5, 12, 9, 11, 7, 14, 9, 12, 3,
    11, 6, 10, 5, 13, 5, 13, 4, 14, 9, 13, 7, 13, 7, 12, 2,
    1, 3, 6, 3, 6, 5, 8, 5, 9, 8, 10, 8, 9, 7, 10, 6,
    6, 7, 9, 6, 9, 8, 10, 8, 11, 11, 11, 10, 11, 8, 10, 7,
    6, 7, 11, 7, 11, 10, 14, 11, 15, 15, 15, 14, 15, 13, 16, 12,
    10, 9, 12, 8, 12, 10, 14, 9, 16, 14, 14, 11, 15, 11, 13, 9,
    1, 3, 6, 5, 6, 5, 8, 6, 7, 8, 9, 7, 8, 7, 8, 5,
    6, 6, 10, 8, 9, 7, 10, 7, 11, 10, 12, 9, 11, 8, 9, 5,
    5, 6, 10, 9, 10, 8, 12, 10, 12, 12, 14, 12, 13, 11, 14, 10,
    9, 8, 12, 9, 11, 7, 13, 8, 13, 12, 14, 11, 14, 9, 13, 6,
    1, 4, 6, 6, 4, 4, 7, 5, 7, 7, 9, 8, 7, 5, 8, 5,
    7, 8, 10, 9, 9, 6, 9, 6, 11, 9, 10, 8, 9, 5, 8, 5,
    7, 12, 13, 13, 13, 11, 13, 12, 13, 13, 13, 13, 13, 13, 13, 11,
    12, 12, 13, 12, 13, 11, 12, 10, 13, 12, 12, 10, 12, 10, 10, 8,
    4, 6, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6, 6, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 6, 7, 6, 6, 3,
    8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    8, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 2,
    4, 6, 6, 6, 6, 6, 7, 6, 5, 7, 6, 6, 6, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 8, 6, 7, 8, 7, 6, 7, 6, 6, 3,
    8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    8, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 2,
    4, 6, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6, 6, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 6, 7, 6, 6, 3,
    8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    8, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 2,
    4, 6, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6, 6, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 6, 7, 6, 6, 3,
    8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    8, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 2,
    9, 6, 7, 4, 10, 7, 9, 5, 10, 7, 9, 6, 11, 7, 8, 3,
    10, 7, 9, 6, 10, 6, 10, 5, 12, 8, 10, 6, 11, 6, 9, 3,
    11, 8, 9, 7, 13, 8, 12, 7, 13, 10, 12, 8, 13, 9, 11, 4,
    11, 8, 10, 7, 12, 6, 11, 4, 13, 8, 12, 7, 12, 6, 10, 2,
    2, 3, 6, 4, 5, 4, 7, 4, 7, 7, 9, 7, 8, 5, 8, 4,
    5, 6, 8, 7, 7, 6, 8, 6, 10, 9, 11, 9, 10, 7, 10, 5,
    7, 6, 11, 8, 9, 7, 11, 8, 13, 12, 14, 12, 13, 10, 13, 7,
    9, 8, 11, 9, 10, 8, 12, 7, 13, 12, 14, 10, 12, 9, 13, 5,
    2, 3, 5, 4, 6, 5, 7, 5, 7, 7, 8, 6, 8, 7, 8, 4,
    5, 5, 7, 6, 8, 6, 9, 6, 9, 8, 10, 8, 10, 8, 9, 4,
    6, 6, 9, 7, 10, 8, 11, 8, 11, 10, 11, 9, 12, 10, 11, 7,
    9, 8, 10, 8, 10, 7, 11, 7, 12, 10, 12, 9, 12, 9, 11, 5,
    1, 3, 5, 6, 5, 5, 7, 5, 7, 7, 9, 7, 8, 5, 9, 5,
    6, 8, 10, 10, 9, 7, 11, 6, 11, 10, 12, 9, 11, 6, 11, 5,
    8, 10, 12, 11, 11, 10, 13, 10, 14, 13, 14, 12, 14, 11, 14, 8,
    11, 12, 14, 13, 13, 11, 14, 9, 14, 14, 14, 12, 14, 10, 13, 6,
    9, 6, 7, 4, 11, 6, 10, 5, 11, 8, 10, 6, 12, 8, 11, 5,
    10, 6, 9, 5, 12, 6, 11, 5, 12, 9, 11, 7, 13, 8, 11, 4,
    10, 7, 8, 5, 12, 7, 11, 5, 12, 9, 11, 7, 14, 9, 12, 3,
    11, 6, 10, 5, 13, 5, 13, 4, 14, 9, 13, 7, 13, 7, 12, 2,
    1, 3, 6, 3, 6, 5, 8, 5, 9, 8, 10, 8, 9, 7, 10, 6,
    6, 7, 9, 6, 9, 8, 10, 8, 11, 11, 11, 10, 11, 8, 10, 7,
    6, 7, 11, 7, 11, 10, 14, 11, 15, 15, 15, 14, 15, 13, 16, 12,
    10, 9, 12, 8, 12, 10, 14, 9, 16, 14, 14, 11, 15, 11, 13, 9,
    1, 3, 6, 5, 6, 5, 8, 6, 7, 8, 9, 7, 8, 7, 8, 5,
    6, 6, 10, 8, 9, 7, 10, 7, 11, 10, 12, 9, 11, 8, 9, 5,
    5, 6, 10, 9, 10, 8, 12, 10, 12, 12, 14, 12, 13, 11, 14, 10,
    9, 8, 12, 9, 11, 7, 13, 8, 13, 12, 14, 11, 14, 9, 13, 6,
    1, 4, 6, 6, 4, 4, 7, 5, 7, 7, 9, 8, 7, 5, 8, 5,
    7, 8, 10, 9, 9, 6, 9, 6, 11, 9, 10, 8, 9, 5, 8, 5,
    7, 12, 13, 13, 13, 11, 13, 12, 13, 13, 13, 13, 13, 13, 13, 11,
    12, 12, 13, 12, 13, 11, 12, 10, 13, 12, 12, 10, 12, 10, 10, 8,
    4, 6, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6, 6, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 6, 7, 6, 6, 3,
    8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    8, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 2,
    4, 6, 6, 6, 6, 6, 7, 6, 5, 7, 6, 6, 6, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 8, 6, 7, 8, 7, 6, 7, 6, 6, 3,
    8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    8, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 2,
    4, 6, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6, 6, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 6, 7, 6, 6, 3,
    8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    8, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 2,
    4, 6, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6, 6, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 6, 7, 6, 6, 3,
    8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 5,
    8, 9, 9, 8, 9, 8, 9, 7, 9, 9, 8, 7, 8, 7, 7, 2,
    9, 6, 7, 4, 10, 7, 9, 5, 10, 7, 9, 6, 11, 7, 8, 3,
    10, 7, 9, 6, 10, 6, 10, 5, 12, 8, 10, 6, 11, 6, 9, 3,
    11, 8, 9, 7, 13, 8, 12, 7, 13, 10, 12, 8, 13, 9, 11, 4,
    11, 8, 10, 7, 12, 6, 11, 4, 13, 8, 12, 7, 12, 6, 10, 2,
    2, 3, 6, 4, 5, 4, 7, 4, 7, 7, 9, 7, 8, 5, 8, 4,
    5, 6, 8, 7, 7, 6, 8, 6, 10, 9, 11, 9, 10, 7, 10, 5,
    7, 6, 11, 8, 9, 7, 11, 8, 13, 12, 14, 12, 13, 10, 13, 7,
    9, 8, 11, 9, 10, 8, 12, 7, 13, 12, 14, 10, 12, 9, 13, 5,
    2, 3, 5, 4, 6, 5, 7, 5, 7, 7, 8, 6, 8, 7, 8, 4,
    5, 5, 7, 6, 8, 6, 9, 6, 9, 8, 10, 8, 10, 8, 9, 4,
    6, 6, 9, 7, 10, 8, 11, 8, 11, 10, 11, 9, 12, 10, 11, 7,
    9, 8, 10, 8, 10, 7, 11, 7, 12, 10, 12, 9, 12, 9, 11, 5,
    1, 3, 5, 6, 5, 5, 7, 5, 7, 7, 9, 7, 8, 5, 9, 5,
    6, 8, 10, 10, 9, 7, 11, 6, 11, 10, 12, 9, 11, 6, 11, 5,
    8, 10, 12, 11, 11, 10, 13, 10, 14, 13, 14, 12, 14, 11, 14, 8,
    11, 12, 14, 13, 13, 11, 14, 9, 14, 14, 14, 12, 14, 10, 13, 6,
    7, 4, 7, 4, 9, 5, 10, 4, 9, 7, 10, 7, 11, 7, 12, 5,
    7, 4, 9, 5, 8, 5, 10, 4, 9, 8, 11, 7, 10, 7, 11, 5,
    8, 5, 10, 6, 10, 6, 12, 5, 12, 9, 14, 8, 12, 8, 13, 5,
    9, 5, 11, 5, 10, 5, 11, 3, 11, 8, 12, 7, 11, 7, 14, 4,
    1, 3, 4, 4, 4, 5, 6, 6, 6, 8, 7, 8, 8, 8, 8, 7,
    6, 7, 8, 7, 8, 8, 10, 8, 9, 10, 10, 11, 10, 10, 11, 10,
    8, 9, 12, 9, 12, 11, 14, 11, 14, 14, 14, 14, 14, 13, 14, 13,
    10, 9, 13, 9, 14, 10, 14, 10, 14, 14, 14, 13, 14, 13, 14, 10,
    1, 3, 5, 5, 5, 5, 7, 7, 6, 7, 7, 7, 7, 7, 7, 7,
    6, 6, 8, 8, 7, 6, 8, 6, 8, 8, 9, 8, 8, 6, 8, 6,
    7, 8, 11, 11, 11, 10, 14, 12, 13, 14, 14, 12, 14, 13, 14, 11,
    10, 9, 13, 11, 11, 8, 13, 9, 14, 13, 14, 12, 13, 10, 14, 9,
    1, 3, 5, 6, 3, 4, 7, 7, 6, 7, 9, 10, 7, 7, 10, 9,
    5, 7, 8, 9, 7, 7, 9, 10, 8, 9, 10, 11, 9, 9, 12, 10,
    11, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 13,
    3, 4, 5, 5, 4, 5, 6, 5, 5, 6, 5, 5, 5, 5, 5, 4,
    6, 7, 7, 7, 7, 7, 8, 6, 7, 8, 7, 7, 7, 7, 7, 4,
    8, 9, 9, 8, 9, 9, 10, 8, 9, 10, 9, 8, 9, 8, 8, 6,
    9, 10, 10, 8, 10, 8, 10, 7, 10, 10, 9, 8, 9, 8, 8, 4,
    3, 5, 4, 5, 5, 5, 6, 5, 4, 6, 5, 5, 5, 5, 5, 4,
    6, 7, 7, 7, 7, 7, 8, 7, 7, 8, 7, 6, 7, 7, 7, 4,
    8, 9, 9, 9, 9, 9, 10, 8, 9, 10, 9, 8, 9, 8, 8, 6,
    9, 10, 10, 8, 10, 9, 10, 7, 10, 10, 9, 7, 9, 8, 8, 4,
    3, 4, 5, 5, 4, 5, 6, 5, 5, 6, 5, 5, 5, 5, 5, 4,
    6, 7, 7, 7, 7, 7, 8, 7, 7, 8, 7, 7, 7, 7, 7, 4,
    7, 9, 9, 9, 9, 9, 10, 8, 9, 10, 9, 8, 8, 8, 8, 6,
    9, 9, 10, 9, 9, 9, 10, 7, 10, 10, 9, 8, 8, 7, 8, 4,
    3, 5, 4, 5, 5, 5, 6, 6, 4, 6, 5, 5, 5, 5, 5, 4,
    6, 7, 7, 7, 7, 7, 8, 7, 7, 8, 7, 7, 7, 7, 6, 4,
    7, 9, 9, 9, 9, 9, 10, 8, 9, 10, 9, 8, 9, 8, 8, 5,
    9, 10, 10, 9, 10, 9, 10, 8, 10, 10, 9, 8, 8, 8, 7, 4,
    7, 4, 6, 4, 8, 5, 8, 4, 9, 6, 8, 5, 9, 6, 7, 3,
    8, 4, 9, 5, 9, 5, 9, 5, 10, 7, 10, 6, 10, 7, 9, 4,
    9, 6, 10, 7, 11, 6, 11, 5, 13, 9, 11, 8, 12, 8, 10, 5,
    9, 6, 11, 6, 10, 6, 11, 5, 13, 8, 12, 7, 12, 7, 11, 4,
    1, 3, 5, 5, 4, 4, 8, 5, 8, 8, 9, 7, 8, 7, 9, 5,
    6, 7, 9, 8, 8, 7, 11, 8, 11, 10, 12, 11, 11, 9, 12, 7,
    8, 9, 13, 10, 11, 9, 13, 10, 14, 14, 15, 13, 14, 11, 14, 8,
    10, 10, 12, 9, 12, 10, 13, 9, 15, 14, 15, 11, 15, 11, 14, 7,
    1, 3, 5, 5, 6, 6, 7, 6, 6, 7, 7, 6, 7, 7, 7, 5,
    6, 6, 9, 8, 9, 7, 9, 7, 10, 9, 10, 8, 9, 7, 8, 5,
    7, 8, 11, 10, 11, 9, 13, 10, 11, 12, 11, 11, 13, 11, 12, 8,
    9, 8, 12, 10, 11, 8, 12, 9, 14, 12, 14, 11, 13, 10, 12, 7,
    1, 3, 6, 6, 4, 3, 7, 5, 7, 7, 9, 8, 8, 6, 9, 6,
    7, 8, 10, 10, 8, 7, 10, 8, 10, 9, 12, 10, 10, 8, 11, 7,
    10, 11, 13, 12, 11, 10, 14, 11, 14, 14, 14, 13, 14, 12, 13, 9,
    13, 13, 14, 13, 14, 11, 14, 11, 14, 13, 14, 13, 14, 11, 14, 9,
    7, 3, 7, 4, 9, 4, 11, 4, 10, 8, 11, 7, 13, 7, 13, 5,
    6, 4, 9, 5, 9, 5, 12, 5, 11, 9, 13, 8, 13, 8, 15, 6,
    8, 5, 11, 5, 12, 6, 14, 6, 14, 10, 15, 9, 15, 9, 15, 6,
    8, 4, 12, 4, 12, 4, 15, 4, 13, 9, 15, 8, 15, 8, 15, 5,
    1, 3, 4, 3, 5, 5, 7, 5, 8, 9, 8, 8, 9, 8, 9, 7,
    6, 7, 10, 7, 10, 8, 13, 9, 12, 13, 13, 13, 13, 13, 13, 11,
    9, 9, 12, 9, 12, 11, 13, 12, 13, 13, 13, 13, 13, 13, 13, 12,
    11, 9, 12, 9, 13, 11, 13, 10, 13, 13, 13, 13, 13, 13, 13, 11,
    1, 3, 5, 5, 5, 5, 7, 7, 5, 7, 7, 7, 7, 8, 7, 8,
    4, 6, 8, 8, 6, 6, 9, 9, 8, 9, 11, 10, 9, 9, 11, 9,
    7, 9, 13, 12, 12, 9, 13, 12, 13, 14, 13, 12, 14, 14, 14, 12,
    10, 9, 13, 11, 12, 9, 13, 11, 13, 13, 13, 13, 13, 12, 13, 11,
    1, 3, 5, 6, 3, 4, 7, 7, 6, 7, 10, 9, 8, 7, 10, 8,
    4, 9, 11, 11, 8, 10, 11, 12, 10, 11, 12, 12, 12, 12, 12, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    2, 4, 4, 5, 4, 5, 6, 5, 5, 6, 5, 5, 5, 6, 6, 4,
    6, 7, 7, 7, 7, 7, 8, 7, 7, 8, 8, 7, 7, 7, 8, 6,
    7, 9, 9, 8, 9, 9, 10, 8, 9, 10, 9, 9, 9, 9, 9, 6,
    9, 10, 10, 9, 10, 9, 10, 8, 10, 10, 9, 9, 9, 9, 9, 6,
    2, 4, 4, 5, 5, 5, 6, 5, 4, 6, 5, 5, 5, 6, 5, 4,
    6, 7, 7, 7, 8, 8, 9, 7, 8, 9, 8, 7, 7, 8, 7, 6,
    7, 9, 9, 9, 9, 9, 10, 9, 9, 10, 9, 8, 9, 9, 8, 6,
    9, 10, 10, 9, 10, 9, 10, 9, 10, 10, 9, 8, 9, 9, 9, 6,
    2, 4, 4, 5, 4, 5, 6, 5, 4, 6, 5, 6, 5, 5, 6, 4,
    6, 7, 8, 7, 7, 8, 9, 7, 8, 9, 8, 8, 7, 7, 8, 6,
    7, 9, 9, 9, 9, 9, 10, 9, 9, 10, 9, 9, 9, 8, 9, 7,
    9, 10, 10, 9, 10, 9, 11, 9, 10, 11, 10, 9, 9, 8, 9, 6,
    2, 5, 4, 5, 4, 5, 6, 6, 4, 6, 5, 5, 5, 6, 5, 4,
    6, 7, 7, 8, 7, 8, 8, 8, 7, 8, 8, 8, 7, 8, 7, 5,
    7, 9, 9, 9, 9, 9, 10, 9, 9, 10, 9, 8, 9, 9, 8, 6,
    9, 10, 10, 9, 10, 9, 10, 9, 10, 10, 9, 9, 9, 9, 8, 6,
    6, 2, 6, 4, 7, 4, 8, 4, 9, 6, 8, 6, 9, 6, 8, 4,
    7, 4, 9, 5, 9, 5, 10, 6, 11, 8, 10, 7, 11, 7, 10, 5,
    8, 5, 10, 6, 10, 6, 11, 6, 12, 9, 12, 8, 12, 9, 11, 6,
    9, 6, 11, 7, 10, 6, 11, 6, 12, 10, 12, 8, 12, 9, 11, 6,
    1, 3, 5, 4, 4, 5, 6, 5, 7, 8, 9, 7, 8, 7, 8, 5,
    6, 7, 10, 8, 9, 8, 11, 8, 12, 12, 13, 10, 13, 10, 12, 8,
    8, 9, 12, 9, 11, 10, 13, 9, 14, 14, 14, 11, 14, 12, 13, 9,
    10, 10, 11, 9, 12, 11, 13, 9, 14, 14, 14, 11, 14, 12, 13, 8,
    1, 3, 5, 5, 5, 5, 7, 6, 6, 7, 6, 6, 7, 7, 7, 5,
    6, 6, 9, 8, 7, 7, 9, 7, 9, 9, 10, 9, 9, 8, 9, 7,
    7, 9, 11, 11, 11, 9, 12, 11, 11, 12, 12, 11, 13, 11, 12, 9,
    9, 8, 12, 11, 10, 9, 13, 10, 13, 13, 13, 12, 13, 11, 12, 9,
    1, 3, 5, 6, 3, 4, 7, 5, 7, 7, 9, 8, 8, 6, 9, 6,
    6, 8, 11, 11, 9, 9, 12, 10, 11, 10, 13, 11, 12, 11, 12, 9,
    9, 11, 12, 11, 11, 10, 13, 11, 13, 13, 12, 12, 12, 12, 12, 10,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 10,
    8, 2, 7, 4, 9, 4, 12, 4, 12, 9, 14, 8, 14, 8, 15, 5,
    7, 4, 10, 5, 11, 5, 14, 5, 13, 10, 15, 9, 15, 9, 15, 6,
    8, 4, 12, 6, 12, 6, 15, 6, 15, 11, 15, 10, 15, 10, 15, 7,
    9, 4, 13, 5, 13, 5, 15, 5, 15, 10, 15, 9, 15, 8, 15, 5,
    1, 2, 4, 4, 5, 6, 8, 6, 10, 10, 11, 9, 11, 10, 12, 8,
    7, 7, 11, 8, 12, 9, 13, 9, 13, 13, 13, 13, 13, 13, 13, 9,
    8, 8, 12, 9, 13, 11, 13, 10, 13, 13, 13, 13, 13, 13, 13, 12,
    10, 9, 13, 9, 13, 10, 13, 10, 13, 13, 13, 13, 13, 12, 13, 11,
    1, 2, 5, 5, 5, 5, 9, 7, 6, 8, 8, 8, 8, 9, 10, 8,
    6, 6, 11, 9, 8, 7, 12, 9, 13, 11, 13, 11, 12, 10, 13, 9,
    7, 8, 13, 11, 13, 9, 13, 11, 13, 13, 13, 11, 13, 12, 13, 11,
    10, 9, 13, 11, 13, 9, 13, 10, 13, 13, 13, 13, 13, 12, 13, 11,
    1, 2, 6, 7, 3, 5, 9, 7, 8, 10, 10, 10, 10, 9, 11, 9,
    7, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 10,
    2, 4, 4, 5, 4, 5, 6, 5, 4, 6, 5, 5, 5, 5, 5, 4,
    6, 7, 8, 7, 8, 8, 9, 8, 8, 9, 8, 8, 8, 8, 8, 7,
    7, 8, 9, 8, 8, 8, 10, 8, 8, 10, 9, 9, 9, 9, 9, 7,
    9, 10, 10, 9, 10, 9, 11, 9, 10, 11, 10, 10, 10, 10, 10, 8,
    2, 4, 4, 4, 4, 5, 6, 5, 4, 6, 5, 5, 5, 6, 5, 4,
    6, 8, 8, 8, 8, 8, 9, 8, 8, 9, 8, 8, 8, 8, 8, 7,
    7, 8, 8, 8, 9, 9, 10, 9, 9, 10, 9, 9, 9, 9, 9, 7,
    9, 10, 10, 10, 10, 10, 11, 10, 10, 11, 10, 9, 10, 10, 10, 8,
    2, 4, 4, 5, 4, 5, 6, 5, 4, 6, 5, 6, 4, 5, 5, 4,
    6, 8, 8, 8, 8, 8, 9, 8, 8, 9, 8, 8, 8, 8, 8, 7,
    7, 8, 9, 9, 8, 8, 10, 9, 9, 10, 9, 9, 9, 9, 9, 7,
    9, 10, 10, 10, 10, 9, 11, 10, 10, 11, 10, 10, 10, 10, 10, 8,
    2, 4, 4, 5, 4, 5, 6, 5, 4, 6, 5, 5, 4, 6, 5, 4,
    6, 8, 8, 8, 8, 8, 9, 8, 8, 9, 8, 8, 8, 8, 8, 7,
    7, 9, 9, 9, 8, 9, 10, 9, 8, 10, 9, 9, 9, 9, 8, 7,
    9, 10, 10, 10, 10, 10, 11, 10, 10, 11, 10, 10, 10, 10, 9, 8,
    7, 1, 7, 4, 7, 4, 9, 5, 9, 7, 9, 6, 10, 7, 9, 5,
    7, 4, 9, 6, 9, 6, 10, 7, 11, 9, 11, 8, 11, 9, 11, 7,
    8, 5, 10, 7, 10, 7, 11, 7, 12, 10, 11, 9, 12, 10, 11, 7,
    9, 6, 11, 7, 11, 8, 12, 8, 13, 10, 12, 9, 13, 10, 12, 8,
    1, 3, 4, 4, 4, 5, 6, 5, 8, 8, 8, 7, 9, 8, 8, 6,
    7, 8, 9, 8, 10, 9, 11, 8, 13, 12, 12, 10, 13, 11, 12, 8,
    7, 9, 10, 8, 11, 10, 12, 9, 14, 14, 13, 10, 14, 12, 12, 9,
    9, 10, 11, 9, 12, 11, 14, 9, 14, 14, 14, 11, 14, 12, 13, 9,
    1, 3, 4, 5, 5, 5, 7, 6, 6, 7, 6, 6, 7, 7, 7, 5,
    6, 6, 9, 8, 8, 8, 11, 9, 10, 10, 11, 10, 11, 10, 11, 9,
    7, 8, 10, 11, 10, 9, 13, 11, 11, 12, 12, 12, 12, 11, 12, 10,
    8, 9, 12, 11, 10, 9, 13, 12, 13, 13, 13, 13, 13, 12, 13, 11,
    1, 2, 5, 6, 4, 4, 7, 7, 7, 8, 8, 8, 8, 7, 8, 7,
    8, 10, 12, 12, 12, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 10,
    9, 11, 12, 12, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    9, 2, 7, 4, 9, 4, 13, 5, 12, 10, 14, 9, 14, 9, 15, 6,
    7, 3, 11, 5, 12, 5, 15, 6, 15, 11, 15, 10, 15, 10, 15, 7,
    7, 4, 12, 6, 12, 6, 15, 7, 15, 11, 15, 11, 15, 11, 15, 8,
    9, 3, 13, 5, 13, 5, 15, 6, 15, 11, 15, 10, 15, 10, 15, 6,
    1, 2, 4, 4, 6, 5, 9, 6, 10, 11, 12, 10, 11, 9, 12, 8,
    8, 7, 10, 8, 12, 9, 12, 9, 12, 12, 12, 12, 12, 12, 12, 10,
    7, 8, 12, 9, 12, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    10, 9, 12, 8, 12, 11, 12, 11, 12, 12, 12, 12, 12, 12, 12, 12,
    1, 2, 5, 5, 6, 4, 10, 7, 8, 9, 9, 8, 10, 11, 11, 7,
    6, 6, 10, 9, 10, 8, 11, 10, 11, 11, 11, 10, 11, 11, 11, 10,
    7, 8, 11, 10, 11, 10, 11, 11, 11, 11, 10, 11, 11, 11, 11, 11,
    10, 8, 11, 10, 11, 9, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    1, 3, 7, 5, 4, 5, 8, 7, 8, 7, 8, 8, 8, 8, 8, 7,
    7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    1, 4, 4, 5, 4, 5, 6, 6, 5, 7, 6, 7, 5, 7, 7, 6,
    6, 8, 8, 8, 8, 9, 10, 9, 8, 10, 9, 10, 9, 9, 9, 9,
    7, 9, 9, 9, 9, 9, 11, 9, 9, 10, 10, 10, 10, 10, 10, 9,
    9, 10, 10, 10, 10, 10, 12, 10, 11, 12, 11, 11, 11, 11, 11, 10,
    1, 4, 4, 5, 5, 6, 6, 6, 4, 7, 5, 6, 5, 7, 6, 6,
    7, 8, 8, 9, 9, 9, 10, 9, 8, 10, 9, 9, 9, 10, 10, 9,
    7, 9, 9, 9, 9, 10, 10, 10, 9, 11, 9, 10, 10, 10, 10, 9,
    9, 10, 10, 11, 11, 11, 12, 11, 11, 12, 11, 11, 11, 11, 11, 10,
    1, 4, 5, 5, 4, 5, 7, 6, 4, 7, 6, 7, 5, 6, 6, 6,
    6, 8, 9, 9, 8, 9, 10, 9, 8, 10, 9, 10, 9, 9, 10, 9,
    7, 9, 9, 10, 9, 9, 11, 10, 9, 11, 10, 10, 9, 10, 10, 9,
    9, 10, 11, 11, 10, 10, 12, 11, 11, 12, 11, 11, 11, 11, 11, 10,
    1, 4, 4, 5, 5, 6, 6, 7, 4, 7, 5, 6, 5, 7, 6, 6,
    6, 8, 8, 9, 8, 9, 10, 10, 8, 10, 9, 10, 9, 10, 9, 9,
    7, 9, 9, 10, 9, 10, 10, 10, 9, 11, 9, 10, 9, 10, 10, 9,
    9, 11, 11, 11, 11, 11, 12, 11, 10, 12, 11, 12, 11, 12, 11, 10,
    6, 1, 6, 4, 7, 4, 8, 5, 9, 7, 9, 6, 10, 7, 9, 6,
    6, 4, 9, 6, 9, 6, 10, 7, 11, 9, 11, 9, 12, 9, 11, 7,
    7, 5, 9, 7, 10, 7, 11, 8, 12, 10, 11, 9, 12, 10, 12, 8,
    8, 6, 10, 8, 10, 8, 12, 8, 12, 10, 12, 10, 13, 11, 13, 9,
    1, 3, 4, 3, 5, 5, 7, 6, 8, 9, 8, 7, 9, 9, 9, 7,
    7, 7, 9, 7, 10, 9, 11, 9, 12, 12, 12, 10, 13, 12, 12, 10,
    7, 8, 10, 8, 11, 10, 12, 10, 13, 13, 12, 10, 13, 13, 12, 10,
    8, 9, 10, 8, 12, 12, 13, 10, 13, 13, 13, 11, 13, 13, 13, 11,
    1, 3, 4, 6, 5, 4, 7, 7, 5, 7, 7, 7, 7, 7, 7, 6,
    5, 6, 9, 10, 9, 8, 12, 11, 10, 11, 11, 11, 12, 11, 11, 10,
    6, 9, 11, 12, 10, 10, 13, 11, 11, 13, 12, 12, 12, 11, 12, 11,
    8, 9, 12, 13, 11, 10, 13, 12, 13, 13, 13, 13, 13, 12, 13, 12,
    1, 2, 5, 6, 4, 5, 7, 7, 7, 7, 8, 7, 7, 7, 8, 6,
    8, 10, 11, 11, 11, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    8, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    9, 1, 8, 5, 8, 4, 14, 7, 13, 10, 13, 10, 15, 10, 15, 8,
    6, 3, 12, 7, 11, 6, 15, 8, 14, 12, 15, 11, 15, 11, 15, 9,
    6, 4, 12, 7, 12, 7, 15, 9, 15, 12, 15, 11, 15, 12, 15, 10,
    7, 4, 13, 6, 12, 6, 15, 8, 15, 12, 15, 11, 15, 11, 15, 8,
    1, 2, 5, 4, 6, 5, 10, 6, 10, 10, 10, 10, 10, 10, 10, 10,
    7, 7, 10, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    6, 8, 10, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 8, 10, 8, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11,
    1, 2, 5, 5, 6, 5, 9, 8, 8, 8, 8, 8, 9, 8, 9, 8,
    6, 6, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10,
    6, 8, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    1, 4, 7, 8, 6, 7, 8, 8, 8, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 7, 7, 7, 7, 8, 8,
    1, 3, 4, 5, 4, 6, 7, 7, 4, 7, 6, 8, 6, 8, 8, 8,
    6, 9, 9, 10, 9, 9, 11, 11, 9, 11, 10, 11, 10, 11, 11, 11,
    6, 9, 9, 10, 9, 10, 12, 11, 9, 11, 10, 12, 11, 11, 12, 11,
    8, 11, 11, 10, 11, 11, 12, 12, 11, 13, 12, 13, 12, 13, 13, 12,
    1, 4, 4, 5, 4, 6, 6, 7, 4, 7, 5, 7, 5, 7, 7, 7,
    6, 8, 8, 9, 9, 9, 11, 10, 9, 11, 9, 11, 10, 11, 11, 11,
    6, 9, 9, 10, 9, 10, 11, 11, 9, 11, 10, 11, 10, 12, 12, 11,
    8, 11, 10, 11, 11, 11, 13, 12, 11, 12, 11, 12, 12, 13, 12, 11,
    1, 4, 4, 5, 4, 5, 7, 7, 4, 7, 6, 7, 5, 7, 7, 7,
    6, 8, 9, 10, 8, 9, 11, 10, 8, 11, 10, 11, 9, 11, 11, 10,
    6, 8, 9, 10, 8, 10, 11, 11, 9, 11, 10, 12, 10, 10, 11, 11,
    8, 10, 11, 11, 10, 11, 12, 12, 10, 12, 11, 12, 11, 11, 12, 11,
    1, 4, 4, 5, 4, 6, 6, 7, 4, 7, 5, 7, 5, 7, 7, 7,
    6, 9, 9, 10, 8, 10, 11, 11, 8, 12, 9, 11, 9, 11, 10, 11,
    6, 9, 9, 10, 9, 10, 11, 11, 9, 11, 10, 11, 10, 11, 11, 11,
    8, 11, 11, 12, 10, 11, 12, 12, 10, 12, 11, 12, 11, 12, 12, 11,
    6, 1, 6, 4, 6, 4, 9, 6, 9, 8, 10, 8, 10, 8, 11, 8,
    5, 4, 9, 7, 9, 7, 11, 9, 11, 10, 12, 10, 12, 11, 14, 10,
    5, 4, 9, 7, 9, 7, 12, 9, 12, 10, 13, 11, 13, 12, 14, 11,
    7, 5, 10, 8, 10, 8, 13, 10, 12, 11, 13, 11, 14, 12, 14, 11,
    1, 2, 4, 4, 5, 7, 8, 8, 8, 9, 8, 8, 9, 9, 9, 8,
    6, 8, 10, 8, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    7, 9, 10, 9, 12, 12, 12, 12, 12, 12, 12, 11, 11, 11, 11, 11,
    9, 11, 11, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    1, 2, 5, 7, 5, 5, 9, 9, 5, 7, 6, 7, 7, 7, 8, 8,
    6, 8, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    6, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    9, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    1, 3, 5, 6, 4, 5, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9,
];

/// `CoeffLens` (rv60vlcs.h): the code-length tables for one
/// coefficient VLC family.
#[derive(Clone, Copy)]
pub struct CoeffLens {
    pub l0: [[u8; 864]; 2],
    pub l12: [[u8; 108]; 2],
    pub l3: [[u8; 108]; 2],
    pub esc: [u8; 32],
}

/// `rv60_intra_lens` (rv60vlcs.h).
pub const RV60_INTRA_LENS: [CoeffLens; 5] = [
    CoeffLens {
        l0: [
            [
    0, 7, 5, 7, 5, 7, 6, 6, 7, 9, 7, 8, 8, 9, 7, 7,
    10, 13, 10, 12, 11, 12, 10, 10, 6, 9, 6, 8, 7, 8, 7, 7,
    9, 11, 8, 9, 9, 10, 8, 8, 12, 14, 12, 13, 13, 13, 11, 10,
    9, 12, 9, 11, 10, 11, 9, 9, 12, 14, 10, 11, 12, 12, 10, 9,
    12, 15, 12, 13, 13, 14, 11, 10, 6, 9, 7, 8, 7, 8, 7, 7,
    8, 11, 9, 9, 9, 9, 8, 8, 12, 14, 12, 13, 12, 13, 11, 10,
    8, 10, 8, 9, 9, 9, 8, 7, 10, 12, 10, 10, 10, 10, 9, 8,
    14, 15, 13, 13, 13, 13, 11, 10, 11, 13, 11, 11, 12, 12, 10, 9,
    13, 15, 11, 12, 13, 13, 11, 10, 15, 15, 13, 13, 14, 15, 12, 10,
    9, 12, 10, 11, 9, 11, 9, 9, 12, 14, 12, 12, 11, 12, 10, 9,
    12, 15, 12, 14, 12, 13, 11, 10, 11, 14, 11, 12, 11, 12, 10, 9,
    13, 15, 12, 13, 12, 12, 11, 10, 15, 15, 14, 14, 13, 14, 12, 10,
    12, 15, 12, 13, 12, 13, 11, 10, 14, 15, 13, 13, 13, 14, 11, 10,
    14, 15, 13, 14, 14, 14, 11, 9, 5, 8, 6, 7, 7, 8, 7, 7,
    8, 10, 8, 9, 9, 9, 8, 8, 12, 14, 11, 12, 12, 13, 11, 10,
    6, 10, 7, 8, 8, 9, 8, 7, 9, 11, 9, 10, 10, 10, 9, 8,
    13, 15, 12, 13, 13, 13, 11, 10, 10, 13, 10, 11, 11, 12, 10, 9,
    12, 14, 11, 11, 12, 13, 10, 9, 14, 15, 12, 13, 14, 14, 12, 10,
    7, 10, 8, 9, 8, 9, 8, 7, 9, 11, 9, 10, 9, 10, 9, 8,
    13, 15, 13, 13, 13, 13, 11, 10, 8, 11, 9, 10, 9, 10, 8, 8,
    10, 12, 10, 11, 10, 11, 9, 8, 14, 15, 13, 13, 13, 14, 12, 11,
    11, 14, 11, 11, 12, 12, 10, 9, 12, 15, 11, 12, 12, 13, 10, 9,
    15, 15, 13, 13, 14, 15, 12, 10, 10, 13, 11, 12, 10, 11, 10, 9,
    12, 14, 12, 13, 11, 12, 10, 10, 14, 15, 13, 14, 13, 13, 12, 10,
    11, 14, 12, 12, 11, 12, 10, 9, 12, 15, 12, 13, 12, 12, 11, 10,
    15, 15, 14, 14, 13, 13, 11, 10, 13, 15, 12, 13, 13, 13, 11, 10,
    14, 15, 13, 13, 13, 13, 11, 10, 15, 15, 13, 13, 13, 14, 10, 9,
    7, 10, 8, 10, 9, 10, 9, 8, 10, 12, 10, 11, 11, 11, 10, 9,
    12, 15, 12, 14, 13, 14, 12, 11, 9, 12, 9, 10, 10, 11, 9, 9,
    11, 13, 11, 11, 11, 12, 10, 9, 15, 15, 14, 14, 14, 14, 13, 11,
    11, 14, 10, 12, 11, 12, 10, 9, 13, 15, 12, 12, 13, 13, 11, 10,
    14, 15, 13, 14, 14, 15, 12, 10, 9, 12, 9, 10, 10, 11, 9, 9,
    11, 13, 11, 11, 11, 12, 10, 9, 15, 15, 14, 14, 14, 14, 13, 11,
    10, 12, 10, 11, 10, 11, 10, 9, 11, 14, 11, 12, 11, 12, 11, 10,
    15, 15, 14, 14, 14, 15, 12, 11, 12, 15, 11, 12, 12, 13, 11, 10,
    13, 15, 12, 13, 13, 13, 11, 10, 15, 15, 13, 14, 15, 15, 12, 10,
    11, 14, 11, 12, 11, 12, 10, 10, 13, 15, 13, 13, 12, 13, 11, 10,
    14, 15, 14, 15, 13, 14, 12, 11, 12, 15, 12, 13, 11, 13, 11, 10,
    13, 15, 13, 13, 12, 13, 11, 10, 15, 15, 14, 15, 13, 14, 12, 10,
    13, 15, 12, 13, 13, 13, 11, 10, 14, 15, 13, 13, 13, 14, 11, 10,
    15, 15, 13, 13, 13, 14, 10, 9, 10, 13, 10, 11, 11, 11, 10, 9,
    12, 14, 12, 12, 12, 12, 10, 9, 15, 15, 14, 14, 14, 14, 12, 10,
    10, 13, 10, 11, 10, 11, 10, 9, 12, 14, 12, 12, 12, 12, 10, 9,
    15, 15, 14, 14, 14, 14, 12, 10, 11, 14, 11, 11, 11, 12, 10, 8,
    13, 15, 11, 12, 12, 12, 10, 9, 15, 15, 13, 13, 13, 14, 10, 8,
    10, 13, 10, 11, 11, 12, 10, 9, 12, 14, 11, 12, 12, 12, 10, 9,
    15, 15, 14, 14, 14, 14, 12, 10, 10, 13, 10, 11, 11, 12, 10, 9,
    12, 15, 11, 12, 12, 12, 10, 9, 15, 15, 14, 14, 14, 14, 12, 10,
    11, 14, 11, 11, 11, 12, 10, 8, 12, 15, 11, 12, 12, 12, 10, 8,
    15, 15, 12, 12, 13, 13, 10, 8, 11, 14, 11, 12, 11, 12, 10, 9,
    13, 15, 12, 12, 12, 12, 10, 9, 15, 15, 13, 14, 13, 13, 10, 9,
    11, 14, 11, 12, 11, 12, 10, 9, 12, 15, 12, 12, 11, 12, 10, 9,
    15, 15, 13, 13, 12, 13, 10, 8, 12, 14, 11, 11, 11, 12, 9, 8,
    11, 14, 10, 11, 11, 12, 9, 7, 13, 15, 10, 11, 10, 11, 8, 6,
            ],
            [
    0, 7, 4, 8, 5, 9, 8, 9, 6, 10, 8, 10, 9, 12, 10, 11,
    14, 15, 14, 14, 15, 15, 14, 13, 5, 10, 6, 10, 8, 11, 9, 10,
    9, 12, 9, 11, 11, 13, 11, 11, 15, 15, 14, 15, 15, 15, 14, 14,
    10, 14, 10, 12, 12, 14, 11, 12, 12, 15, 11, 13, 14, 15, 12, 13,
    15, 15, 14, 15, 15, 15, 14, 14, 5, 10, 8, 10, 7, 11, 9, 10,
    9, 12, 10, 11, 10, 13, 11, 11, 15, 15, 14, 15, 15, 15, 14, 14,
    8, 12, 9, 11, 10, 12, 10, 11, 10, 14, 11, 12, 11, 14, 11, 12,
    15, 15, 14, 15, 15, 15, 14, 14, 12, 15, 11, 13, 13, 15, 12, 13,
    13, 15, 12, 14, 14, 15, 13, 13, 15, 15, 15, 15, 15, 15, 14, 14,
    10, 14, 12, 13, 10, 13, 11, 12, 12, 15, 13, 14, 12, 14, 12, 13,
    15, 15, 15, 15, 15, 15, 14, 14, 12, 15, 12, 14, 12, 14, 12, 13,
    13, 15, 13, 14, 12, 15, 13, 13, 15, 15, 15, 15, 15, 15, 14, 14,
    14, 15, 14, 15, 14, 15, 13, 13, 15, 15, 14, 15, 14, 15, 13, 14,
    15, 15, 15, 15, 15, 15, 14, 13, 2, 8, 5, 9, 6, 10, 8, 10,
    7, 11, 8, 10, 9, 12, 10, 11, 15, 15, 14, 14, 14, 15, 13, 13,
    5, 10, 7, 10, 8, 11, 9, 10, 9, 12, 9, 11, 11, 13, 11, 11,
    15, 15, 14, 14, 15, 15, 14, 14, 10, 14, 9, 12, 12, 14, 11, 12,
    12, 15, 11, 13, 13, 15, 12, 13, 15, 15, 14, 15, 15, 15, 14, 14,
    5, 10, 8, 10, 8, 11, 9, 10, 9, 13, 10, 12, 10, 13, 11, 11,
    15, 15, 14, 15, 15, 15, 14, 14, 7, 12, 9, 11, 10, 12, 10, 11,
    10, 14, 10, 12, 11, 13, 11, 12, 15, 15, 14, 15, 15, 15, 14, 14,
    11, 15, 11, 13, 13, 15, 12, 12, 13, 15, 12, 14, 14, 15, 12, 13,
    15, 15, 14, 15, 15, 15, 14, 14, 10, 14, 12, 13, 10, 13, 11, 12,
    12, 15, 13, 14, 12, 14, 12, 13, 15, 15, 15, 15, 14, 15, 14, 14,
    11, 15, 12, 13, 12, 14, 12, 12, 13, 15, 13, 14, 12, 14, 12, 13,
    15, 15, 15, 15, 14, 15, 14, 14, 14, 15, 14, 15, 14, 15, 13, 13,
    14, 15, 14, 15, 14, 15, 13, 13, 15, 15, 15, 15, 15, 15, 13, 13,
    4, 10, 7, 10, 8, 11, 9, 10, 9, 12, 10, 12, 10, 13, 11, 11,
    15, 15, 14, 15, 15, 15, 14, 14, 7, 12, 8, 11, 10, 12, 10, 11,
    10, 13, 10, 12, 12, 14, 11, 12, 15, 15, 15, 15, 15, 15, 14, 14,
    10, 15, 10, 13, 12, 15, 12, 12, 12, 15, 12, 13, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 14, 14, 7, 12, 9, 11, 9, 12, 10, 11,
    10, 14, 11, 12, 11, 13, 11, 12, 15, 15, 15, 15, 15, 15, 14, 14,
    8, 13, 10, 12, 10, 13, 11, 12, 10, 14, 11, 13, 12, 14, 12, 12,
    15, 15, 15, 15, 15, 15, 14, 14, 11, 15, 11, 13, 13, 15, 12, 13,
    12, 15, 12, 14, 14, 15, 13, 13, 15, 15, 14, 15, 15, 15, 14, 14,
    10, 15, 12, 13, 10, 14, 12, 12, 12, 15, 13, 14, 12, 14, 12, 13,
    15, 15, 15, 15, 15, 15, 14, 14, 11, 15, 12, 14, 12, 14, 12, 13,
    12, 15, 13, 15, 12, 15, 13, 13, 15, 15, 15, 15, 14, 15, 14, 14,
    14, 15, 14, 15, 14, 15, 13, 13, 14, 15, 14, 15, 14, 15, 13, 13,
    15, 15, 14, 15, 14, 15, 13, 13, 7, 11, 8, 11, 9, 12, 10, 10,
    10, 13, 10, 12, 11, 13, 11, 11, 15, 15, 14, 14, 14, 15, 13, 13,
    8, 12, 9, 11, 10, 12, 10, 11, 10, 14, 11, 12, 11, 13, 11, 12,
    15, 15, 14, 14, 14, 15, 13, 13, 10, 14, 10, 12, 11, 13, 10, 11,
    12, 15, 11, 13, 12, 14, 11, 12, 15, 15, 14, 14, 14, 15, 12, 12,
    8, 12, 9, 11, 9, 12, 10, 11, 10, 14, 11, 12, 11, 13, 11, 12,
    15, 15, 14, 14, 14, 15, 13, 13, 8, 13, 10, 12, 10, 13, 10, 11,
    10, 14, 11, 12, 11, 14, 11, 12, 15, 15, 14, 15, 14, 15, 13, 13,
    10, 14, 10, 12, 11, 14, 11, 11, 11, 15, 11, 13, 12, 14, 11, 11,
    15, 15, 13, 14, 14, 15, 12, 12, 9, 14, 10, 12, 10, 13, 10, 11,
    12, 15, 12, 13, 11, 13, 11, 11, 15, 15, 14, 15, 13, 14, 12, 12,
    10, 14, 11, 13, 10, 13, 10, 11, 11, 15, 12, 13, 11, 13, 11, 11,
    14, 15, 14, 15, 13, 14, 12, 12, 11, 15, 11, 13, 11, 13, 10, 10,
    11, 15, 11, 13, 11, 13, 10, 10, 13, 15, 11, 12, 11, 12, 10, 9,
            ],
        ],
        l12: [
            [
    0, 4, 7, 3, 5, 9, 6, 8, 9, 3, 5, 9, 5, 6, 9, 8,
    9, 10, 6, 8, 9, 7, 9, 10, 9, 10, 10, 3, 5, 8, 4, 6,
    9, 7, 8, 10, 5, 6, 9, 6, 7, 10, 8, 9, 10, 7, 8, 10,
    8, 9, 10, 9, 10, 10, 6, 8, 9, 7, 8, 11, 8, 9, 10, 7,
    8, 11, 8, 9, 11, 9, 10, 11, 8, 10, 10, 9, 10, 11, 10, 10,
    10, 8, 9, 10, 8, 9, 10, 8, 9, 9, 8, 9, 11, 8, 9, 10,
    8, 9, 9, 9, 9, 10, 9, 9, 9, 8, 8, 7,
            ],
            [
    0, 4, 10, 2, 6, 10, 7, 9, 12, 3, 6, 10, 6, 8, 11, 9,
    10, 12, 8, 9, 12, 9, 10, 13, 12, 12, 13, 2, 6, 10, 4, 7,
    11, 8, 10, 12, 5, 7, 11, 6, 8, 11, 9, 10, 13, 8, 10, 12,
    10, 11, 13, 12, 12, 13, 6, 8, 12, 7, 9, 12, 9, 11, 13, 7,
    9, 12, 8, 10, 13, 10, 11, 13, 10, 11, 13, 11, 11, 13, 12, 12,
    13, 8, 10, 12, 9, 10, 13, 10, 11, 12, 9, 11, 13, 9, 11, 13,
    10, 11, 12, 10, 11, 13, 11, 11, 13, 11, 11, 12,
            ],
        ],
        l3: [
            [
    0, 4, 6, 3, 5, 8, 5, 8, 9, 4, 6, 8, 5, 7, 9, 8,
    9, 11, 6, 9, 9, 8, 9, 10, 9, 10, 10, 2, 5, 8, 4, 6,
    9, 7, 9, 10, 5, 7, 9, 6, 7, 10, 9, 9, 11, 8, 9, 10,
    9, 10, 11, 10, 11, 11, 5, 8, 9, 7, 9, 11, 8, 10, 11, 7,
    9, 11, 8, 9, 11, 10, 11, 12, 8, 11, 11, 10, 11, 12, 10, 11,
    11, 8, 10, 11, 9, 10, 11, 10, 10, 11, 9, 10, 11, 10, 10, 11,
    10, 10, 11, 10, 11, 11, 10, 11, 11, 10, 10, 9,
            ],
            [
    0, 5, 12, 2, 7, 13, 8, 11, 15, 4, 8, 13, 7, 9, 13, 11,
    12, 15, 10, 12, 15, 11, 12, 15, 13, 13, 15, 1, 7, 12, 4, 8,
    13, 9, 12, 15, 6, 9, 13, 8, 10, 13, 11, 12, 15, 11, 12, 15,
    11, 13, 15, 13, 14, 14, 7, 9, 13, 8, 10, 14, 11, 13, 15, 9,
    11, 14, 10, 11, 14, 12, 13, 15, 12, 13, 15, 12, 13, 15, 14, 14,
    15, 11, 11, 13, 11, 12, 14, 13, 14, 15, 12, 12, 14, 12, 13, 14,
    13, 14, 15, 13, 14, 15, 13, 14, 15, 14, 14, 14,
            ],
        ],
        esc: [
    1, 2, 4, 4, 5, 6, 6, 6, 7, 7, 8, 8, 8, 8, 9, 9,
    9, 9, 10, 10, 10, 11, 11, 11, 10, 10, 10, 12, 13, 15, 15, 14,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 6, 4, 7, 5, 7, 6, 6, 6, 9, 7, 9, 8, 9, 8, 8,
    12, 15, 13, 14, 13, 14, 12, 11, 5, 9, 6, 8, 7, 8, 7, 7,
    8, 11, 8, 10, 9, 10, 9, 9, 14, 15, 13, 14, 14, 14, 12, 12,
    10, 13, 9, 11, 11, 12, 10, 10, 12, 15, 10, 12, 12, 13, 11, 10,
    15, 15, 13, 13, 14, 15, 12, 11, 5, 9, 7, 8, 7, 8, 7, 7,
    8, 11, 9, 10, 9, 10, 8, 9, 14, 15, 13, 14, 13, 14, 12, 11,
    7, 11, 8, 10, 8, 10, 8, 8, 9, 12, 10, 11, 10, 11, 9, 9,
    15, 15, 13, 14, 13, 14, 12, 11, 11, 14, 11, 12, 12, 13, 11, 10,
    12, 15, 11, 13, 13, 14, 11, 11, 15, 15, 13, 14, 14, 15, 12, 11,
    10, 13, 11, 12, 9, 11, 10, 10, 12, 14, 12, 13, 10, 12, 11, 10,
    14, 15, 14, 15, 13, 13, 12, 11, 12, 14, 12, 13, 11, 12, 10, 10,
    12, 15, 12, 14, 11, 13, 11, 11, 15, 15, 14, 15, 13, 14, 12, 10,
    13, 15, 13, 14, 13, 14, 11, 10, 14, 15, 13, 14, 13, 14, 11, 10,
    15, 15, 13, 14, 13, 14, 11, 9, 4, 8, 6, 8, 6, 8, 7, 7,
    8, 10, 8, 10, 9, 10, 8, 8, 14, 15, 13, 14, 13, 14, 12, 11,
    6, 10, 7, 9, 8, 9, 8, 8, 9, 12, 9, 11, 10, 11, 9, 9,
    15, 15, 13, 14, 14, 14, 12, 11, 10, 13, 10, 11, 11, 13, 10, 10,
    12, 15, 11, 12, 12, 13, 11, 10, 15, 15, 13, 14, 14, 15, 12, 11,
    6, 10, 8, 9, 7, 9, 8, 8, 9, 12, 9, 11, 9, 11, 9, 9,
    15, 15, 14, 14, 13, 14, 12, 11, 8, 11, 9, 10, 9, 10, 9, 9,
    10, 12, 10, 11, 10, 11, 10, 10, 15, 15, 13, 14, 13, 14, 12, 11,
    11, 14, 11, 12, 12, 13, 10, 10, 12, 15, 11, 12, 12, 14, 11, 10,
    15, 15, 12, 14, 14, 15, 11, 10, 10, 14, 11, 12, 10, 11, 10, 10,
    12, 15, 12, 13, 11, 12, 11, 10, 15, 15, 14, 15, 13, 13, 12, 11,
    11, 14, 12, 13, 11, 12, 11, 10, 12, 15, 12, 13, 11, 13, 11, 10,
    15, 15, 14, 15, 12, 13, 11, 10, 13, 15, 13, 14, 13, 14, 11, 10,
    14, 15, 12, 14, 12, 14, 11, 10, 15, 15, 13, 14, 13, 14, 10, 9,
    7, 11, 8, 10, 9, 11, 9, 9, 10, 13, 10, 12, 11, 12, 10, 10,
    15, 15, 14, 15, 14, 15, 13, 12, 8, 12, 9, 11, 9, 11, 10, 10,
    11, 13, 11, 12, 11, 12, 11, 10, 15, 15, 14, 15, 15, 15, 13, 12,
    11, 14, 10, 12, 12, 13, 11, 10, 12, 15, 11, 13, 13, 14, 11, 11,
    15, 15, 13, 14, 15, 15, 12, 11, 9, 12, 10, 11, 9, 11, 10, 10,
    11, 14, 11, 12, 11, 12, 11, 10, 15, 15, 15, 15, 14, 15, 13, 12,
    9, 13, 10, 12, 10, 12, 10, 10, 11, 14, 11, 13, 11, 13, 11, 11,
    15, 15, 14, 15, 14, 15, 13, 12, 12, 15, 11, 13, 12, 13, 11, 11,
    12, 15, 11, 13, 13, 14, 11, 11, 15, 15, 13, 14, 14, 15, 12, 11,
    11, 15, 12, 13, 11, 12, 11, 10, 12, 15, 13, 14, 11, 13, 11, 11,
    15, 15, 15, 15, 13, 14, 12, 11, 12, 15, 12, 14, 11, 13, 11, 11,
    12, 15, 13, 14, 11, 13, 11, 11, 15, 15, 14, 15, 13, 14, 12, 11,
    13, 15, 13, 14, 13, 14, 11, 10, 13, 15, 12, 14, 12, 14, 11, 10,
    15, 15, 12, 13, 13, 14, 10, 9, 10, 13, 10, 11, 10, 12, 10, 10,
    12, 15, 12, 13, 12, 13, 11, 10, 15, 15, 14, 14, 14, 15, 12, 11,
    10, 13, 10, 12, 10, 12, 10, 10, 12, 15, 11, 12, 11, 13, 11, 10,
    15, 15, 14, 14, 14, 14, 12, 11, 11, 14, 10, 12, 11, 12, 10, 9,
    12, 15, 11, 12, 11, 13, 10, 9, 15, 15, 13, 13, 13, 14, 10, 9,
    10, 14, 10, 12, 10, 12, 10, 10, 12, 15, 11, 13, 12, 13, 11, 10,
    15, 15, 14, 14, 14, 14, 12, 11, 10, 14, 10, 12, 10, 12, 10, 10,
    11, 15, 11, 13, 11, 13, 11, 10, 15, 15, 14, 14, 14, 14, 12, 10,
    11, 14, 10, 12, 11, 12, 10, 9, 11, 15, 10, 12, 11, 13, 10, 9,
    14, 15, 11, 13, 13, 14, 10, 9, 11, 14, 11, 12, 10, 12, 10, 9,
    12, 15, 11, 13, 11, 12, 10, 9, 15, 15, 13, 14, 13, 13, 10, 9,
    11, 15, 11, 12, 10, 12, 10, 9, 12, 15, 11, 13, 11, 12, 10, 9,
    14, 15, 13, 13, 12, 13, 10, 9, 11, 15, 10, 12, 10, 12, 9, 8,
    11, 15, 10, 12, 10, 12, 9, 8, 12, 15, 9, 11, 10, 11, 8, 6,
            ],
            [
    0, 8, 5, 9, 5, 10, 8, 10, 7, 11, 8, 11, 9, 12, 11, 12,
    14, 15, 14, 15, 15, 15, 15, 15, 4, 10, 6, 10, 9, 12, 10, 11,
    9, 13, 9, 12, 11, 14, 12, 13, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 10, 13, 12, 15, 12, 14, 12, 15, 12, 15, 14, 15, 13, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 11, 8, 11, 7, 11, 10, 11,
    9, 13, 10, 13, 10, 13, 11, 13, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 12, 9, 12, 10, 13, 11, 13, 10, 14, 11, 14, 11, 14, 12, 13,
    15, 15, 15, 15, 15, 15, 14, 15, 11, 15, 12, 15, 13, 15, 13, 14,
    13, 15, 12, 15, 14, 15, 13, 14, 15, 15, 15, 15, 15, 15, 14, 15,
    10, 15, 12, 14, 10, 14, 12, 14, 12, 15, 13, 15, 11, 14, 13, 14,
    15, 15, 15, 15, 14, 15, 15, 15, 11, 15, 13, 15, 12, 15, 13, 14,
    12, 15, 14, 15, 12, 15, 13, 14, 15, 15, 15, 15, 14, 15, 14, 15,
    14, 15, 14, 15, 14, 15, 13, 14, 15, 15, 14, 15, 14, 15, 13, 14,
    15, 15, 15, 15, 15, 15, 14, 14, 2, 9, 6, 9, 6, 11, 9, 11,
    7, 11, 9, 11, 10, 12, 11, 12, 15, 15, 15, 15, 15, 15, 14, 15,
    5, 11, 7, 11, 9, 12, 10, 12, 9, 13, 10, 12, 11, 14, 12, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 9, 14, 12, 15, 12, 13,
    12, 15, 11, 14, 14, 15, 13, 14, 15, 15, 14, 15, 15, 15, 15, 15,
    5, 11, 8, 11, 7, 12, 10, 12, 9, 13, 10, 13, 10, 13, 11, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 7, 13, 9, 12, 10, 13, 11, 13,
    9, 14, 10, 14, 11, 14, 12, 13, 15, 15, 14, 15, 15, 15, 14, 15,
    11, 15, 11, 14, 13, 15, 13, 14, 12, 15, 12, 15, 14, 15, 13, 14,
    15, 15, 14, 15, 15, 15, 14, 15, 9, 15, 12, 14, 9, 14, 12, 13,
    12, 15, 13, 15, 11, 14, 13, 14, 15, 15, 15, 15, 14, 15, 14, 15,
    11, 15, 13, 15, 11, 15, 12, 14, 12, 15, 13, 15, 11, 15, 13, 14,
    15, 15, 15, 15, 14, 15, 14, 14, 14, 15, 14, 15, 14, 15, 13, 14,
    14, 15, 14, 15, 14, 15, 13, 14, 15, 15, 14, 15, 14, 15, 13, 13,
    4, 11, 7, 11, 8, 12, 10, 12, 9, 13, 10, 12, 10, 13, 12, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 12, 8, 12, 9, 13, 11, 12,
    10, 14, 11, 13, 11, 14, 12, 13, 15, 15, 15, 15, 15, 15, 15, 15,
    9, 15, 10, 14, 12, 15, 12, 13, 12, 15, 12, 15, 14, 15, 13, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 12, 9, 12, 8, 13, 11, 12,
    10, 14, 11, 14, 11, 14, 12, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 13, 10, 13, 10, 14, 11, 13, 10, 14, 11, 14, 11, 14, 12, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 11, 15, 13, 15, 13, 14,
    12, 15, 12, 15, 14, 15, 13, 14, 15, 15, 14, 15, 15, 15, 14, 14,
    10, 15, 12, 15, 10, 14, 12, 13, 12, 15, 13, 15, 11, 15, 13, 14,
    15, 15, 15, 15, 14, 15, 15, 15, 11, 15, 13, 15, 11, 15, 13, 14,
    12, 15, 13, 15, 11, 15, 13, 14, 15, 15, 15, 15, 14, 15, 14, 14,
    13, 15, 13, 15, 14, 15, 13, 14, 13, 15, 14, 15, 13, 15, 13, 14,
    15, 15, 14, 15, 14, 15, 13, 13, 6, 12, 8, 12, 9, 12, 10, 12,
    10, 14, 10, 13, 11, 13, 11, 13, 15, 15, 14, 15, 14, 15, 13, 13,
    7, 13, 9, 13, 9, 13, 10, 12, 10, 14, 11, 13, 11, 14, 11, 13,
    15, 15, 14, 15, 14, 15, 13, 13, 9, 15, 9, 13, 10, 13, 11, 12,
    11, 15, 11, 14, 12, 14, 11, 12, 15, 15, 14, 15, 14, 15, 13, 12,
    7, 13, 9, 12, 9, 13, 10, 12, 10, 14, 11, 14, 11, 14, 11, 13,
    15, 15, 14, 15, 14, 15, 13, 13, 8, 13, 10, 13, 10, 13, 11, 12,
    10, 14, 11, 14, 11, 14, 11, 13, 15, 15, 14, 15, 14, 15, 13, 13,
    9, 15, 10, 13, 11, 14, 11, 12, 10, 15, 10, 13, 11, 14, 11, 12,
    14, 15, 13, 14, 14, 15, 12, 12, 9, 14, 10, 13, 9, 13, 10, 12,
    11, 15, 12, 14, 11, 14, 11, 12, 15, 15, 14, 15, 13, 15, 13, 12,
    9, 15, 11, 14, 10, 13, 11, 12, 10, 15, 11, 14, 10, 13, 11, 12,
    14, 15, 14, 15, 12, 14, 12, 12, 10, 15, 11, 13, 11, 13, 10, 11,
    10, 14, 11, 13, 10, 13, 10, 11, 12, 14, 11, 12, 11, 12, 10, 10,
            ],
        ],
        l12: [
            [
    0, 4, 9, 3, 5, 10, 7, 9, 10, 3, 5, 10, 5, 6, 10, 8,
    9, 10, 7, 8, 10, 8, 9, 10, 10, 10, 10, 3, 5, 10, 4, 6,
    10, 7, 8, 10, 4, 6, 10, 6, 7, 10, 8, 9, 10, 7, 9, 10,
    8, 9, 10, 9, 10, 9, 6, 8, 11, 7, 8, 11, 8, 9, 11, 7,
    8, 11, 8, 9, 11, 9, 9, 10, 9, 10, 11, 9, 10, 10, 10, 10,
    9, 8, 9, 10, 8, 9, 10, 8, 8, 9, 8, 9, 10, 8, 9, 10,
    8, 8, 9, 8, 9, 9, 8, 9, 9, 8, 8, 7,
            ],
            [
    0, 5, 12, 3, 7, 13, 8, 11, 14, 3, 7, 13, 6, 9, 14, 11,
    12, 14, 9, 11, 15, 11, 12, 15, 13, 14, 15, 1, 6, 13, 4, 8,
    13, 9, 11, 14, 5, 8, 13, 7, 9, 13, 11, 11, 14, 10, 12, 14,
    11, 12, 15, 13, 13, 15, 6, 9, 13, 8, 10, 14, 10, 12, 14, 8,
    11, 14, 9, 11, 14, 11, 12, 15, 11, 13, 15, 12, 13, 15, 13, 13,
    15, 9, 11, 13, 10, 11, 13, 11, 12, 14, 10, 11, 14, 10, 12, 14,
    11, 12, 14, 11, 13, 15, 12, 13, 14, 12, 13, 14,
            ],
        ],
        l3: [
            [
    0, 4, 9, 3, 5, 10, 7, 9, 11, 3, 5, 10, 5, 7, 11, 9,
    10, 12, 8, 9, 11, 9, 10, 11, 10, 11, 11, 2, 5, 10, 4, 7,
    11, 8, 9, 11, 4, 7, 11, 6, 8, 11, 9, 10, 11, 9, 10, 11,
    9, 10, 11, 10, 10, 10, 6, 8, 11, 7, 9, 12, 9, 10, 12, 7,
    9, 12, 8, 9, 12, 10, 10, 12, 9, 10, 12, 10, 11, 12, 11, 11,
    11, 8, 10, 11, 9, 10, 11, 9, 10, 10, 9, 10, 11, 9, 10, 11,
    9, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 9,
            ],
            [
    0, 5, 12, 2, 7, 13, 10, 12, 15, 4, 7, 14, 6, 9, 14, 11,
    12, 15, 10, 12, 15, 11, 12, 15, 13, 13, 15, 1, 6, 12, 5, 8,
    14, 10, 12, 15, 5, 8, 13, 8, 9, 13, 11, 12, 15, 11, 12, 15,
    11, 12, 15, 13, 13, 15, 7, 9, 12, 9, 11, 14, 12, 13, 15, 9,
    10, 14, 10, 11, 13, 13, 13, 15, 12, 13, 15, 12, 14, 15, 14, 15,
    15, 11, 11, 12, 12, 12, 13, 14, 15, 15, 12, 13, 14, 12, 13, 14,
    14, 14, 15, 13, 14, 15, 14, 14, 15, 14, 14, 15,
            ],
        ],
        esc: [
    1, 3, 3, 4, 4, 5, 6, 6, 6, 7, 7, 7, 8, 8, 9, 9,
    9, 9, 10, 10, 10, 11, 11, 11, 10, 10, 10, 12, 14, 14, 14, 14,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 9, 5, 9, 5, 9, 8, 9, 7, 11, 8, 11, 8, 11, 9, 10,
    14, 15, 13, 14, 13, 14, 12, 11, 5, 11, 6, 10, 8, 11, 9, 10,
    8, 12, 9, 11, 9, 12, 10, 10, 14, 15, 13, 14, 13, 14, 12, 11,
    9, 15, 9, 12, 11, 14, 10, 10, 11, 15, 9, 12, 12, 14, 10, 11,
    14, 15, 12, 13, 13, 14, 11, 11, 5, 11, 8, 11, 6, 10, 9, 10,
    8, 12, 9, 12, 9, 11, 10, 10, 14, 15, 13, 14, 13, 14, 12, 11,
    7, 13, 8, 12, 9, 12, 9, 10, 9, 13, 9, 12, 9, 12, 10, 10,
    14, 15, 13, 14, 12, 14, 12, 11, 11, 15, 10, 13, 12, 14, 10, 11,
    11, 15, 10, 13, 12, 14, 10, 11, 14, 15, 12, 13, 13, 14, 11, 10,
    9, 15, 11, 13, 8, 12, 10, 10, 10, 15, 12, 14, 9, 12, 10, 11,
    14, 15, 13, 15, 12, 13, 11, 11, 11, 15, 11, 14, 10, 13, 10, 10,
    11, 15, 12, 14, 10, 13, 10, 11, 14, 15, 13, 14, 12, 13, 11, 10,
    13, 15, 12, 14, 12, 14, 11, 10, 13, 15, 12, 14, 12, 14, 10, 10,
    15, 15, 12, 13, 12, 13, 10, 9, 3, 10, 6, 10, 6, 10, 9, 10,
    8, 12, 9, 11, 9, 11, 10, 10, 14, 15, 13, 14, 13, 14, 12, 11,
    5, 12, 7, 11, 8, 11, 9, 10, 8, 13, 9, 12, 9, 12, 10, 10,
    14, 15, 13, 14, 13, 14, 12, 11, 9, 15, 9, 12, 11, 13, 10, 10,
    11, 15, 9, 12, 12, 14, 10, 11, 14, 15, 12, 13, 13, 15, 11, 10,
    6, 12, 8, 11, 7, 11, 9, 10, 8, 13, 10, 12, 9, 11, 10, 10,
    14, 15, 13, 14, 13, 13, 12, 11, 7, 13, 9, 12, 9, 12, 10, 10,
    9, 13, 9, 12, 9, 12, 10, 10, 14, 15, 13, 14, 13, 14, 12, 11,
    10, 15, 10, 13, 11, 14, 10, 10, 11, 15, 10, 12, 12, 14, 10, 10,
    14, 15, 11, 13, 13, 14, 11, 10, 9, 15, 11, 13, 8, 12, 10, 10,
    11, 15, 12, 14, 9, 12, 10, 10, 14, 15, 13, 15, 12, 13, 11, 10,
    10, 15, 11, 14, 10, 13, 10, 10, 11, 15, 11, 14, 10, 13, 10, 11,
    14, 15, 13, 14, 11, 13, 11, 10, 13, 15, 12, 14, 12, 14, 10, 10,
    13, 15, 11, 13, 12, 13, 10, 10, 14, 15, 11, 13, 12, 13, 10, 9,
    6, 13, 8, 12, 8, 12, 10, 10, 10, 14, 10, 12, 10, 12, 11, 11,
    15, 15, 14, 14, 14, 14, 12, 12, 7, 13, 8, 12, 9, 12, 10, 11,
    10, 14, 10, 12, 11, 13, 11, 11, 15, 15, 14, 14, 14, 14, 12, 12,
    10, 15, 9, 13, 11, 13, 10, 10, 11, 15, 10, 13, 12, 14, 11, 11,
    15, 15, 12, 14, 14, 15, 11, 11, 7, 13, 9, 12, 9, 12, 10, 11,
    10, 14, 10, 13, 10, 13, 11, 11, 15, 15, 14, 14, 14, 14, 12, 12,
    8, 14, 9, 12, 9, 13, 10, 11, 10, 14, 10, 13, 10, 13, 11, 11,
    15, 15, 13, 14, 13, 14, 12, 11, 10, 15, 10, 13, 11, 14, 10, 11,
    10, 15, 9, 13, 12, 14, 11, 11, 14, 15, 11, 13, 13, 15, 11, 10,
    10, 15, 11, 13, 9, 12, 10, 10, 11, 15, 12, 14, 10, 13, 11, 11,
    14, 15, 14, 15, 12, 13, 11, 11, 10, 15, 11, 14, 10, 13, 10, 11,
    10, 15, 12, 14, 10, 13, 11, 11, 14, 15, 13, 15, 11, 13, 11, 10,
    12, 15, 12, 14, 12, 14, 10, 10, 11, 15, 11, 13, 11, 13, 10, 10,
    13, 15, 11, 12, 11, 13, 9, 9, 9, 14, 10, 13, 10, 13, 10, 10,
    11, 15, 11, 13, 11, 13, 10, 11, 15, 15, 14, 14, 13, 14, 12, 10,
    9, 14, 10, 13, 9, 13, 10, 10, 11, 15, 11, 13, 11, 13, 10, 10,
    15, 15, 14, 14, 13, 14, 12, 10, 10, 14, 9, 12, 10, 12, 9, 9,
    11, 15, 10, 13, 11, 13, 9, 9, 14, 15, 12, 13, 13, 13, 10, 9,
    9, 15, 9, 13, 10, 13, 10, 10, 11, 15, 11, 13, 11, 13, 11, 11,
    15, 15, 14, 14, 13, 14, 12, 10, 8, 15, 9, 13, 9, 13, 10, 10,
    10, 15, 11, 13, 10, 13, 10, 11, 15, 15, 13, 14, 13, 14, 11, 10,
    9, 15, 9, 12, 10, 12, 9, 9, 10, 15, 9, 12, 10, 13, 9, 9,
    13, 15, 11, 12, 12, 13, 10, 9, 10, 15, 10, 12, 9, 12, 9, 9,
    11, 15, 10, 13, 10, 13, 9, 9, 14, 15, 13, 13, 12, 13, 10, 9,
    10, 15, 10, 12, 9, 12, 9, 9, 10, 15, 10, 12, 9, 12, 9, 9,
    14, 15, 12, 13, 11, 12, 10, 9, 10, 15, 9, 12, 10, 12, 8, 8,
    9, 14, 9, 11, 9, 11, 8, 8, 10, 14, 8, 10, 9, 10, 7, 6,
            ],
            [
    0, 11, 6, 13, 6, 12, 11, 14, 8, 13, 11, 14, 10, 14, 13, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 5, 14, 8, 14, 10, 15, 12, 14,
    9, 15, 11, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 11, 15, 14, 15, 14, 15, 13, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 14, 10, 15, 8, 14, 12, 15,
    9, 15, 12, 15, 11, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 15, 11, 15, 11, 15, 13, 15, 10, 15, 12, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 13, 15, 14, 15, 14, 15,
    13, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 14, 15, 11, 15, 14, 15, 12, 15, 15, 15, 12, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 14, 15, 12, 15, 14, 15,
    13, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 1, 12, 7, 13, 7, 13, 12, 13,
    8, 13, 11, 14, 10, 14, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    5, 14, 8, 14, 10, 15, 12, 14, 9, 15, 11, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 15, 10, 15, 13, 15, 13, 15,
    13, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    5, 14, 10, 15, 8, 14, 12, 14, 9, 15, 12, 15, 11, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 7, 15, 11, 15, 10, 15, 13, 15,
    9, 15, 12, 15, 11, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 12, 15, 14, 15, 14, 15, 13, 15, 13, 15, 14, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 15, 13, 15, 10, 15, 14, 15,
    12, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    11, 15, 14, 15, 12, 15, 14, 15, 12, 15, 15, 15, 12, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    4, 14, 9, 14, 8, 14, 12, 14, 9, 14, 11, 15, 11, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 15, 9, 15, 10, 15, 13, 14,
    10, 15, 12, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 10, 15, 13, 15, 13, 15, 13, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 15, 10, 15, 9, 15, 13, 15,
    10, 15, 13, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 15, 11, 15, 11, 15, 13, 15, 10, 15, 12, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 12, 15, 14, 15, 14, 15,
    12, 15, 12, 15, 14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    9, 15, 13, 15, 10, 15, 13, 15, 12, 15, 15, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 14, 15, 12, 15, 14, 15,
    12, 15, 14, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 14, 10, 15, 9, 15, 12, 14,
    10, 15, 12, 15, 11, 15, 13, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 15, 10, 15, 10, 15, 12, 14, 11, 15, 12, 15, 12, 15, 13, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 10, 15, 11, 15, 12, 14,
    12, 15, 12, 15, 13, 15, 13, 14, 15, 15, 15, 15, 15, 15, 14, 15,
    7, 15, 10, 15, 10, 15, 12, 14, 11, 15, 12, 15, 11, 15, 13, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 8, 15, 11, 15, 10, 15, 12, 14,
    10, 15, 12, 15, 11, 15, 13, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    9, 15, 10, 15, 12, 15, 12, 14, 11, 15, 11, 15, 12, 15, 12, 14,
    15, 15, 14, 15, 15, 15, 14, 15, 9, 15, 11, 15, 10, 15, 12, 14,
    12, 15, 13, 15, 12, 15, 13, 14, 15, 15, 15, 15, 15, 15, 14, 15,
    9, 15, 12, 15, 10, 15, 12, 14, 11, 15, 12, 15, 11, 15, 12, 14,
    15, 15, 15, 15, 14, 15, 14, 15, 11, 15, 12, 15, 12, 15, 11, 13,
    11, 15, 12, 14, 12, 14, 12, 13, 13, 15, 13, 14, 12, 14, 12, 13,
            ],
        ],
        l12: [
            [
    0, 5, 10, 3, 6, 10, 7, 8, 10, 4, 6, 10, 6, 7, 10, 8,
    8, 10, 8, 9, 10, 9, 9, 10, 9, 9, 10, 2, 6, 10, 4, 6,
    10, 7, 8, 10, 5, 7, 10, 6, 7, 10, 8, 8, 10, 8, 9, 10,
    9, 9, 10, 9, 9, 9, 5, 7, 10, 6, 8, 10, 7, 8, 10, 6,
    8, 11, 7, 8, 11, 8, 8, 10, 8, 9, 10, 9, 9, 10, 9, 9,
    9, 7, 8, 10, 7, 8, 10, 7, 8, 9, 7, 9, 10, 7, 8, 10,
    8, 8, 9, 8, 9, 9, 8, 9, 9, 8, 8, 7,
            ],
            [
    0, 6, 14, 3, 7, 15, 8, 11, 15, 3, 8, 14, 7, 9, 15, 10,
    12, 15, 9, 12, 15, 11, 13, 15, 13, 14, 14, 1, 6, 13, 4, 8,
    14, 8, 11, 15, 5, 9, 15, 7, 9, 14, 10, 12, 15, 10, 12, 15,
    11, 12, 15, 15, 15, 15, 5, 9, 14, 7, 10, 14, 10, 12, 15, 7,
    10, 15, 8, 11, 15, 11, 13, 15, 11, 13, 15, 12, 13, 15, 15, 14,
    15, 8, 11, 14, 9, 11, 15, 11, 13, 15, 9, 12, 15, 10, 12, 15,
    12, 13, 15, 12, 13, 15, 12, 13, 15, 14, 13, 15,
            ],
        ],
        l3: [
            [
    0, 5, 10, 3, 7, 10, 7, 9, 11, 3, 7, 10, 5, 7, 11, 8,
    9, 11, 8, 9, 11, 8, 9, 11, 9, 10, 10, 2, 6, 10, 4, 7,
    10, 7, 9, 11, 4, 7, 10, 6, 8, 10, 8, 9, 11, 8, 9, 11,
    8, 9, 11, 9, 10, 10, 5, 7, 10, 6, 8, 11, 8, 9, 11, 6,
    8, 11, 7, 9, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 10, 10,
    10, 7, 8, 10, 8, 9, 10, 9, 10, 10, 8, 9, 10, 8, 9, 10,
    9, 10, 10, 9, 10, 10, 9, 10, 10, 9, 9, 9,
            ],
            [
    0, 4, 12, 3, 8, 13, 10, 14, 14, 3, 7, 14, 6, 8, 13, 10,
    12, 13, 9, 12, 14, 10, 13, 14, 12, 13, 14, 1, 5, 12, 5, 9,
    13, 11, 13, 14, 5, 8, 12, 7, 9, 14, 12, 12, 14, 10, 14, 14,
    11, 12, 13, 14, 12, 14, 6, 8, 10, 9, 10, 13, 14, 13, 13, 8,
    11, 13, 10, 12, 13, 13, 14, 14, 12, 12, 14, 12, 14, 14, 14, 14,
    14, 10, 10, 12, 14, 14, 14, 14, 14, 14, 12, 12, 13, 12, 11, 14,
    14, 14, 14, 14, 14, 14, 13, 14, 14, 14, 14, 14,
            ],
        ],
        esc: [
    1, 2, 3, 5, 5, 6, 6, 7, 7, 8, 8, 9, 10, 10, 10, 11,
    11, 11, 12, 12, 13, 13, 13, 13, 13, 13, 13, 15, 15, 15, 16, 16,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 9, 5, 10, 5, 10, 8, 9, 7, 11, 8, 11, 8, 11, 9, 10,
    14, 15, 13, 14, 13, 14, 12, 12, 5, 12, 6, 10, 8, 11, 9, 10,
    8, 13, 8, 11, 9, 12, 10, 10, 14, 15, 13, 14, 13, 14, 12, 12,
    9, 15, 9, 12, 11, 14, 10, 11, 11, 15, 9, 12, 12, 14, 11, 11,
    14, 15, 12, 13, 13, 15, 11, 11, 4, 11, 8, 11, 6, 10, 9, 10,
    8, 12, 9, 12, 8, 11, 10, 10, 14, 15, 13, 14, 13, 14, 12, 12,
    7, 13, 9, 11, 9, 12, 9, 10, 8, 13, 9, 12, 9, 12, 10, 10,
    14, 15, 13, 14, 12, 14, 12, 11, 11, 15, 10, 13, 12, 14, 10, 11,
    11, 15, 10, 13, 12, 14, 11, 11, 15, 15, 12, 13, 13, 15, 11, 11,
    9, 15, 11, 14, 9, 12, 10, 10, 10, 15, 12, 14, 9, 12, 10, 11,
    14, 15, 13, 15, 12, 13, 11, 11, 11, 15, 12, 14, 10, 13, 10, 11,
    11, 15, 12, 14, 10, 13, 11, 11, 14, 15, 13, 14, 12, 13, 11, 11,
    13, 15, 12, 14, 12, 14, 11, 11, 13, 15, 12, 14, 12, 14, 11, 10,
    15, 15, 12, 14, 12, 14, 11, 10, 3, 11, 6, 10, 6, 10, 9, 10,
    8, 12, 9, 11, 9, 11, 10, 10, 15, 15, 13, 14, 13, 13, 12, 12,
    5, 12, 7, 11, 8, 11, 9, 10, 8, 13, 9, 12, 9, 12, 10, 10,
    15, 15, 13, 14, 13, 14, 12, 12, 9, 15, 9, 12, 11, 14, 10, 10,
    11, 15, 9, 12, 12, 14, 10, 11, 14, 15, 12, 13, 13, 15, 11, 11,
    5, 12, 8, 11, 7, 11, 9, 10, 8, 13, 10, 12, 9, 12, 10, 10,
    15, 15, 13, 14, 13, 13, 12, 12, 7, 13, 9, 12, 8, 12, 9, 10,
    8, 13, 9, 12, 9, 12, 10, 10, 14, 15, 12, 14, 13, 14, 12, 11,
    10, 15, 10, 13, 11, 14, 10, 11, 11, 15, 9, 12, 12, 14, 10, 11,
    14, 15, 11, 13, 13, 14, 11, 11, 9, 15, 11, 13, 8, 12, 10, 10,
    11, 15, 12, 14, 9, 12, 10, 11, 14, 15, 13, 15, 12, 13, 11, 11,
    11, 15, 11, 14, 10, 13, 10, 11, 11, 15, 11, 14, 9, 13, 10, 11,
    14, 15, 13, 14, 11, 13, 11, 11, 13, 15, 12, 14, 12, 14, 11, 10,
    12, 15, 12, 14, 12, 14, 10, 10, 14, 15, 11, 13, 12, 13, 10, 9,
    6, 13, 8, 12, 8, 12, 10, 10, 10, 14, 10, 12, 10, 12, 11, 11,
    15, 15, 14, 14, 14, 14, 12, 12, 7, 13, 8, 12, 9, 12, 10, 11,
    10, 14, 10, 12, 10, 13, 11, 11, 15, 15, 14, 14, 14, 15, 12, 12,
    10, 15, 9, 13, 11, 13, 10, 11, 11, 15, 10, 13, 12, 14, 11, 11,
    15, 15, 13, 14, 14, 15, 12, 11, 7, 14, 9, 12, 9, 12, 10, 11,
    10, 14, 10, 13, 10, 13, 11, 11, 15, 15, 14, 14, 14, 14, 13, 12,
    8, 14, 9, 12, 9, 13, 10, 11, 9, 14, 10, 13, 10, 13, 11, 11,
    15, 15, 13, 15, 13, 15, 12, 12, 10, 15, 10, 13, 11, 14, 10, 11,
    10, 15, 9, 13, 12, 14, 11, 11, 14, 15, 11, 13, 13, 15, 11, 11,
    10, 15, 11, 14, 9, 13, 10, 11, 11, 15, 12, 14, 10, 13, 11, 11,
    15, 15, 14, 15, 13, 14, 12, 11, 10, 15, 12, 14, 10, 13, 11, 11,
    10, 15, 12, 14, 10, 13, 10, 11, 14, 15, 13, 15, 12, 13, 11, 11,
    12, 15, 12, 14, 12, 14, 11, 10, 11, 15, 11, 13, 11, 14, 10, 10,
    13, 15, 11, 13, 11, 13, 10, 9, 8, 15, 10, 13, 10, 13, 10, 11,
    11, 15, 11, 13, 11, 13, 11, 11, 15, 15, 14, 14, 13, 14, 12, 11,
    9, 15, 10, 13, 9, 13, 10, 11, 11, 15, 11, 13, 11, 13, 11, 11,
    15, 15, 14, 14, 14, 14, 12, 11, 10, 15, 9, 12, 10, 13, 9, 10,
    12, 15, 10, 13, 11, 13, 10, 10, 15, 15, 13, 13, 13, 14, 10, 10,
    9, 15, 10, 13, 10, 13, 10, 11, 11, 15, 11, 13, 11, 13, 11, 11,
    15, 15, 14, 14, 14, 14, 12, 11, 8, 15, 10, 13, 9, 13, 10, 11,
    10, 15, 11, 13, 10, 13, 10, 11, 15, 15, 13, 14, 14, 14, 12, 11,
    9, 15, 9, 12, 10, 13, 9, 10, 10, 15, 9, 12, 10, 13, 9, 10,
    14, 15, 11, 12, 12, 13, 10, 9, 10, 15, 10, 13, 9, 13, 9, 10,
    11, 15, 11, 13, 10, 13, 10, 10, 14, 15, 13, 14, 12, 13, 10, 9,
    10, 15, 10, 13, 9, 13, 9, 10, 10, 15, 11, 13, 9, 13, 10, 10,
    14, 15, 13, 13, 11, 13, 10, 9, 10, 15, 10, 12, 10, 12, 8, 8,
    9, 14, 9, 11, 9, 12, 8, 8, 10, 14, 9, 10, 9, 11, 8, 7,
            ],
            [
    0, 11, 7, 13, 7, 13, 12, 14, 8, 13, 11, 15, 11, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 14, 8, 15, 10, 15, 13, 15,
    9, 15, 11, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 11, 15, 14, 15, 15, 15, 13, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 14, 10, 15, 8, 14, 13, 15,
    9, 14, 13, 15, 11, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 15, 11, 15, 11, 15, 13, 15, 10, 15, 12, 15, 12, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 13, 15, 15, 15, 15, 15,
    14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 14, 15, 11, 15, 14, 15, 13, 15, 15, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 13, 15, 15, 15,
    14, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 1, 12, 7, 13, 7, 13, 12, 14,
    8, 13, 11, 15, 11, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    5, 15, 8, 15, 10, 15, 13, 15, 9, 15, 11, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 15, 11, 15, 14, 15, 15, 15,
    13, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    5, 15, 10, 15, 8, 14, 13, 15, 9, 15, 13, 15, 11, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 7, 15, 11, 15, 11, 15, 13, 15,
    9, 15, 12, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 13, 15, 14, 15, 14, 15, 13, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 15, 14, 15, 10, 15, 14, 15,
    13, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 14, 15, 12, 15, 15, 15, 13, 15, 15, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    4, 14, 9, 15, 9, 15, 13, 15, 9, 14, 12, 15, 11, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 15, 9, 15, 10, 15, 13, 15,
    10, 15, 12, 15, 13, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 11, 15, 13, 15, 14, 15, 13, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 15, 10, 15, 9, 15, 13, 15,
    10, 15, 13, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 15, 11, 15, 11, 15, 13, 15, 10, 15, 13, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 12, 15, 14, 15, 14, 15,
    12, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    9, 15, 13, 15, 10, 15, 14, 15, 13, 15, 15, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 14, 15, 12, 15, 15, 15,
    12, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 15, 10, 15, 9, 15, 12, 15,
    10, 15, 12, 15, 11, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 15, 10, 15, 10, 15, 12, 15, 11, 15, 12, 15, 12, 15, 13, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 10, 15, 12, 15, 12, 15,
    12, 15, 12, 15, 13, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 15, 10, 15, 10, 15, 12, 15, 11, 15, 12, 15, 12, 15, 13, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 8, 15, 11, 15, 10, 15, 12, 15,
    10, 15, 12, 15, 12, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 11, 15, 12, 15, 12, 15, 11, 15, 11, 15, 13, 15, 13, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 12, 15, 10, 15, 12, 15,
    12, 15, 14, 15, 12, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 12, 15, 11, 15, 13, 15, 11, 15, 13, 15, 11, 15, 13, 15,
    15, 15, 15, 15, 14, 15, 15, 15, 11, 15, 12, 15, 12, 15, 12, 14,
    11, 15, 12, 15, 12, 15, 12, 14, 14, 15, 13, 15, 13, 15, 13, 14,
            ],
        ],
        l12: [
            [
    0, 5, 10, 3, 6, 10, 7, 8, 11, 4, 6, 10, 6, 7, 10, 8,
    9, 10, 8, 9, 10, 9, 9, 10, 10, 10, 10, 2, 6, 10, 4, 6,
    10, 7, 8, 10, 4, 7, 10, 6, 7, 10, 8, 8, 10, 8, 9, 10,
    8, 9, 10, 10, 9, 10, 5, 7, 10, 6, 8, 11, 7, 9, 11, 6,
    8, 11, 7, 8, 11, 8, 9, 11, 8, 9, 11, 9, 9, 11, 10, 9,
    10, 7, 8, 10, 7, 9, 10, 8, 9, 10, 7, 9, 10, 8, 8, 10,
    8, 8, 9, 8, 9, 10, 8, 9, 10, 8, 8, 8,
            ],
            [
    0, 6, 14, 3, 7, 14, 8, 11, 14, 3, 8, 14, 7, 9, 14, 10,
    12, 14, 9, 12, 14, 11, 13, 14, 14, 14, 14, 1, 6, 13, 4, 8,
    14, 9, 11, 14, 5, 8, 14, 7, 9, 14, 11, 12, 14, 9, 12, 14,
    12, 13, 14, 14, 14, 14, 5, 8, 14, 7, 10, 14, 10, 13, 14, 7,
    10, 14, 9, 11, 14, 12, 12, 14, 11, 13, 14, 12, 14, 14, 14, 14,
    14, 8, 11, 14, 9, 12, 14, 11, 14, 14, 9, 12, 14, 10, 12, 14,
    13, 13, 14, 12, 14, 14, 13, 14, 14, 14, 13, 14,
            ],
        ],
        l3: [
            [
    0, 5, 10, 3, 6, 11, 7, 9, 12, 3, 6, 11, 5, 7, 11, 8,
    9, 11, 8, 9, 11, 8, 9, 11, 10, 10, 11, 2, 5, 10, 4, 7,
    10, 8, 9, 12, 4, 7, 11, 6, 7, 11, 8, 9, 11, 8, 9, 11,
    9, 9, 11, 10, 10, 11, 5, 7, 10, 6, 8, 11, 9, 10, 12, 6,
    8, 11, 7, 9, 11, 9, 10, 12, 9, 10, 12, 9, 10, 12, 10, 11,
    11, 8, 9, 10, 8, 9, 11, 10, 10, 11, 8, 9, 11, 9, 10, 11,
    10, 10, 11, 10, 10, 11, 10, 10, 11, 10, 10, 10,
            ],
            [
    0, 4, 14, 3, 7, 14, 11, 15, 15, 3, 7, 15, 6, 9, 12, 11,
    12, 15, 11, 14, 14, 12, 14, 14, 14, 14, 14, 1, 5, 9, 5, 9,
    14, 11, 14, 14, 5, 8, 14, 7, 9, 14, 12, 14, 14, 14, 12, 14,
    14, 14, 14, 12, 14, 14, 6, 7, 10, 8, 10, 14, 12, 12, 14, 9,
    11, 14, 11, 12, 14, 14, 14, 14, 12, 14, 14, 11, 14, 14, 14, 14,
    14, 12, 10, 12, 12, 12, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
            ],
        ],
        esc: [
    1, 2, 3, 4, 5, 6, 8, 8, 9, 9, 10, 10, 11, 12, 12, 12,
    13, 13, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 15,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 9, 5, 10, 5, 10, 9, 10, 7, 11, 8, 11, 8, 11, 10, 11,
    15, 15, 14, 15, 14, 14, 13, 13, 4, 12, 6, 11, 8, 11, 9, 10,
    8, 13, 9, 12, 9, 12, 10, 11, 15, 15, 13, 14, 14, 15, 13, 13,
    10, 15, 9, 13, 12, 14, 11, 12, 11, 15, 10, 13, 12, 15, 11, 12,
    15, 15, 13, 14, 14, 15, 13, 13, 4, 11, 8, 11, 6, 11, 9, 10,
    8, 12, 9, 12, 9, 11, 10, 11, 15, 15, 14, 15, 14, 14, 13, 13,
    7, 13, 9, 12, 9, 12, 10, 11, 8, 13, 9, 12, 9, 12, 10, 11,
    14, 15, 13, 15, 13, 14, 12, 13, 11, 15, 11, 14, 12, 15, 11, 12,
    12, 15, 10, 14, 12, 15, 11, 12, 15, 15, 13, 14, 14, 15, 13, 13,
    9, 15, 12, 14, 9, 13, 11, 11, 11, 15, 13, 15, 10, 13, 11, 12,
    15, 15, 15, 15, 13, 14, 13, 13, 11, 15, 12, 14, 10, 14, 11, 12,
    12, 15, 13, 15, 11, 14, 11, 12, 15, 15, 15, 15, 13, 14, 12, 12,
    14, 15, 13, 15, 13, 15, 12, 12, 14, 15, 13, 15, 13, 15, 12, 12,
    15, 15, 14, 15, 14, 15, 12, 12, 2, 11, 6, 11, 6, 10, 9, 10,
    8, 12, 9, 12, 9, 11, 10, 11, 15, 15, 14, 14, 14, 14, 13, 13,
    5, 12, 7, 11, 8, 11, 9, 10, 8, 13, 9, 12, 10, 12, 10, 11,
    15, 15, 13, 14, 14, 15, 13, 13, 9, 15, 9, 13, 11, 14, 10, 11,
    11, 15, 10, 13, 12, 14, 11, 12, 15, 15, 13, 14, 15, 15, 13, 12,
    5, 12, 8, 12, 7, 11, 9, 10, 8, 13, 10, 12, 9, 12, 10, 11,
    15, 15, 14, 15, 13, 14, 13, 13, 7, 13, 9, 12, 9, 12, 10, 11,
    8, 13, 9, 12, 9, 12, 10, 11, 15, 15, 13, 14, 13, 15, 12, 13,
    11, 15, 10, 14, 12, 14, 11, 12, 11, 15, 10, 13, 12, 14, 11, 12,
    15, 15, 12, 14, 14, 15, 12, 12, 9, 15, 12, 14, 8, 13, 10, 11,
    11, 15, 12, 15, 10, 13, 11, 12, 15, 15, 15, 15, 13, 14, 13, 12,
    11, 15, 12, 14, 10, 14, 11, 12, 11, 15, 12, 15, 10, 13, 11, 12,
    15, 15, 14, 15, 12, 14, 12, 12, 13, 15, 13, 15, 13, 15, 12, 12,
    13, 15, 12, 14, 13, 15, 12, 12, 15, 15, 13, 14, 13, 14, 12, 11,
    6, 13, 8, 12, 8, 12, 10, 11, 10, 14, 10, 13, 10, 13, 11, 12,
    15, 15, 15, 15, 14, 15, 13, 13, 7, 14, 8, 13, 9, 13, 10, 11,
    10, 15, 10, 13, 11, 13, 11, 12, 15, 15, 14, 15, 15, 15, 14, 13,
    10, 15, 9, 13, 11, 14, 11, 12, 12, 15, 11, 14, 13, 15, 12, 12,
    15, 15, 14, 15, 15, 15, 13, 13, 7, 14, 9, 13, 9, 13, 10, 11,
    10, 14, 11, 14, 10, 13, 11, 12, 15, 15, 15, 15, 14, 15, 13, 13,
    8, 14, 10, 13, 9, 13, 11, 12, 9, 15, 10, 13, 10, 13, 11, 12,
    15, 15, 14, 15, 14, 15, 13, 13, 10, 15, 10, 14, 12, 14, 11, 12,
    10, 15, 9, 14, 12, 14, 11, 12, 15, 15, 12, 14, 15, 15, 13, 12,
    10, 15, 11, 14, 9, 13, 11, 11, 12, 15, 13, 15, 11, 14, 11, 12,
    15, 15, 15, 15, 14, 15, 13, 13, 11, 15, 12, 15, 10, 14, 11, 12,
    11, 15, 12, 15, 10, 13, 11, 12, 15, 15, 15, 15, 13, 14, 13, 12,
    13, 15, 13, 15, 13, 15, 12, 12, 12, 15, 12, 14, 12, 14, 12, 12,
    13, 15, 12, 13, 12, 14, 11, 11, 8, 15, 10, 14, 10, 14, 11, 12,
    11, 15, 12, 14, 11, 14, 11, 12, 15, 15, 15, 15, 14, 15, 13, 12,
    9, 15, 10, 14, 10, 13, 11, 12, 11, 15, 11, 14, 11, 14, 11, 12,
    15, 15, 15, 15, 15, 15, 13, 12, 10, 15, 10, 13, 11, 13, 10, 11,
    12, 15, 11, 14, 11, 14, 11, 11, 15, 15, 14, 14, 14, 15, 12, 11,
    9, 15, 10, 14, 10, 14, 11, 12, 12, 15, 11, 14, 11, 14, 11, 12,
    15, 15, 15, 15, 15, 15, 13, 12, 9, 15, 10, 14, 10, 14, 11, 12,
    11, 15, 11, 14, 11, 14, 11, 12, 15, 15, 14, 15, 14, 15, 13, 12,
    9, 15, 9, 13, 11, 13, 10, 11, 11, 15, 9, 13, 11, 14, 10, 11,
    15, 15, 12, 14, 13, 14, 12, 11, 10, 15, 11, 13, 10, 14, 10, 11,
    12, 15, 12, 14, 11, 14, 11, 11, 15, 15, 14, 15, 14, 14, 12, 11,
    10, 15, 11, 14, 10, 14, 10, 11, 11, 15, 11, 14, 10, 14, 10, 11,
    15, 15, 14, 14, 13, 14, 12, 11, 10, 15, 10, 13, 11, 13, 9, 10,
    10, 15, 10, 12, 10, 13, 10, 10, 12, 15, 11, 11, 11, 12, 10, 9,
            ],
            [
    0, 12, 7, 14, 7, 14, 13, 14, 8, 13, 11, 14, 11, 15, 14, 15,
    15, 15, 14, 14, 14, 14, 14, 14, 5, 14, 8, 14, 11, 14, 14, 14,
    10, 14, 12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    11, 14, 11, 14, 14, 14, 14, 14, 13, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 15, 15, 15, 4, 15, 11, 15, 8, 15, 14, 15,
    10, 15, 13, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 15, 12, 15, 12, 15, 13, 15, 10, 15, 13, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 13, 15, 14, 15, 15, 15, 15, 15,
    14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 15, 15, 11, 15, 15, 15, 14, 15, 15, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 13, 15, 15, 15, 13, 15, 15, 15,
    14, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 1, 13, 8, 14, 7, 15, 13, 15,
    8, 13, 12, 15, 11, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    5, 15, 9, 15, 10, 15, 13, 15, 10, 15, 12, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 15, 11, 15, 15, 15, 15, 15,
    14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    5, 15, 11, 15, 8, 15, 14, 15, 10, 15, 13, 15, 12, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 8, 15, 12, 15, 11, 15, 14, 15,
    9, 15, 13, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 13, 15, 15, 15, 15, 15, 13, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 15, 15, 15, 11, 15, 15, 15,
    13, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 15, 15, 13, 15, 15, 15, 13, 15, 15, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    3, 15, 9, 15, 9, 15, 13, 15, 9, 14, 12, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 15, 10, 15, 10, 15, 14, 15,
    11, 15, 13, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 11, 15, 14, 15, 15, 15, 13, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 15, 11, 15, 9, 15, 13, 15,
    11, 15, 14, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 15, 12, 15, 11, 15, 14, 15, 10, 15, 13, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 13, 15, 15, 15, 15, 15,
    13, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 15, 15, 10, 15, 15, 15, 13, 15, 15, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 12, 15, 15, 15,
    12, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 6, 15, 10, 15, 10, 15, 13, 15,
    10, 15, 12, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 15, 10, 15, 10, 15, 13, 15, 11, 15, 13, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 15, 11, 15, 12, 15, 13, 15,
    14, 15, 13, 15, 13, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 15, 11, 15, 10, 15, 13, 15, 11, 15, 13, 15, 12, 15, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 8, 14, 11, 14, 10, 14, 13, 14,
    11, 14, 13, 14, 12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    10, 14, 11, 14, 13, 14, 13, 14, 12, 14, 12, 14, 13, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 9, 14, 12, 14, 10, 14, 13, 14,
    13, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    10, 14, 13, 14, 11, 14, 13, 14, 12, 14, 13, 14, 11, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 11, 14, 13, 14, 13, 14, 13, 14,
    12, 14, 14, 14, 12, 14, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14,
            ],
        ],
        l12: [
            [
    0, 6, 12, 3, 7, 12, 8, 10, 13, 4, 7, 12, 6, 8, 12, 9,
    10, 12, 9, 10, 12, 10, 10, 12, 11, 12, 13, 1, 6, 11, 4, 7,
    12, 8, 9, 13, 5, 8, 12, 6, 8, 12, 9, 10, 12, 8, 10, 12,
    10, 10, 12, 11, 11, 12, 6, 8, 12, 7, 9, 12, 9, 10, 13, 7,
    9, 12, 7, 9, 12, 10, 10, 13, 9, 11, 12, 10, 10, 13, 11, 11,
    12, 8, 10, 12, 9, 10, 12, 9, 10, 12, 9, 10, 12, 9, 10, 12,
    10, 10, 12, 10, 11, 12, 10, 10, 12, 10, 11, 11,
            ],
            [
    0, 6, 14, 3, 8, 15, 9, 12, 15, 3, 8, 15, 7, 9, 15, 11,
    12, 15, 10, 13, 14, 12, 14, 15, 15, 15, 15, 1, 7, 12, 4, 8,
    13, 10, 12, 13, 4, 9, 15, 8, 9, 15, 12, 13, 15, 10, 13, 15,
    12, 14, 15, 14, 15, 14, 5, 9, 13, 7, 10, 15, 11, 12, 13, 7,
    11, 15, 9, 12, 15, 12, 15, 15, 10, 13, 14, 13, 13, 14, 13, 15,
    15, 9, 11, 14, 10, 13, 15, 11, 13, 14, 9, 13, 15, 11, 12, 15,
    13, 15, 15, 13, 13, 15, 12, 13, 14, 14, 14, 14,
            ],
        ],
        l3: [
            [
    0, 5, 12, 3, 7, 12, 9, 11, 13, 3, 7, 12, 6, 8, 12, 9,
    11, 13, 9, 10, 13, 10, 10, 14, 11, 12, 13, 1, 6, 11, 5, 7,
    12, 9, 11, 13, 5, 8, 11, 6, 8, 12, 10, 11, 13, 9, 11, 13,
    10, 11, 13, 12, 12, 13, 6, 8, 12, 8, 9, 12, 10, 12, 13, 8,
    9, 12, 8, 10, 12, 11, 12, 14, 10, 12, 13, 11, 12, 13, 12, 13,
    14, 9, 10, 12, 10, 11, 12, 13, 13, 13, 10, 11, 12, 11, 12, 13,
    12, 13, 13, 12, 12, 13, 12, 12, 14, 12, 13, 13,
            ],
            [
    0, 5, 14, 3, 10, 14, 14, 14, 14, 3, 8, 14, 6, 8, 14, 9,
    14, 14, 9, 14, 14, 14, 14, 14, 14, 14, 14, 1, 5, 14, 5, 9,
    14, 8, 14, 14, 4, 9, 14, 7, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 5, 7, 14, 9, 9, 14, 14, 14, 14, 14,
    14, 14, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 10, 14, 14, 14, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14,
            ],
        ],
        esc: [
    1, 2, 3, 4, 5, 6, 8, 8, 9, 9, 10, 10, 11, 12, 12, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 14,
        ],
    },
];

/// `rv60_inter_lens` (rv60vlcs.h).
pub const RV60_INTER_LENS: [CoeffLens; 7] = [
    CoeffLens {
        l0: [
            [
    0, 6, 4, 6, 5, 6, 5, 5, 6, 8, 7, 8, 7, 8, 7, 6,
    11, 13, 11, 11, 12, 11, 10, 8, 6, 8, 6, 7, 7, 8, 7, 6,
    8, 10, 8, 9, 9, 9, 8, 7, 13, 14, 12, 12, 13, 12, 11, 9,
    10, 12, 9, 10, 11, 11, 9, 8, 12, 14, 11, 11, 12, 12, 10, 9,
    14, 15, 13, 13, 14, 14, 12, 10, 6, 8, 7, 8, 7, 8, 7, 6,
    8, 10, 9, 9, 9, 9, 8, 7, 13, 14, 12, 12, 13, 12, 11, 9,
    8, 10, 8, 9, 9, 9, 8, 7, 10, 12, 10, 10, 10, 10, 9, 8,
    14, 15, 13, 12, 13, 13, 11, 9, 12, 14, 11, 11, 12, 12, 10, 9,
    14, 15, 12, 12, 13, 13, 11, 9, 15, 15, 14, 14, 14, 14, 12, 10,
    10, 12, 10, 11, 10, 11, 9, 8, 12, 14, 12, 12, 12, 12, 10, 9,
    14, 15, 13, 13, 14, 13, 11, 9, 12, 14, 11, 12, 12, 12, 10, 9,
    14, 15, 13, 12, 13, 12, 11, 9, 15, 15, 14, 14, 14, 14, 12, 10,
    13, 15, 12, 13, 13, 13, 11, 9, 15, 15, 14, 14, 14, 14, 12, 10,
    15, 15, 14, 14, 15, 14, 12, 9, 5, 8, 6, 7, 6, 8, 7, 6,
    8, 10, 8, 9, 9, 9, 8, 7, 12, 14, 12, 12, 12, 12, 11, 9,
    7, 10, 8, 9, 8, 9, 8, 7, 10, 12, 10, 10, 10, 10, 9, 8,
    14, 15, 12, 12, 13, 13, 11, 9, 11, 13, 10, 11, 12, 12, 10, 9,
    13, 15, 12, 12, 13, 13, 11, 9, 15, 15, 13, 13, 14, 14, 12, 10,
    7, 10, 8, 9, 8, 9, 8, 7, 10, 12, 10, 10, 10, 10, 9, 8,
    14, 15, 13, 13, 13, 13, 11, 9, 9, 11, 9, 10, 10, 10, 9, 8,
    11, 13, 11, 11, 11, 11, 10, 8, 15, 15, 13, 13, 14, 13, 12, 10,
    13, 14, 11, 12, 13, 13, 11, 9, 14, 15, 12, 13, 13, 13, 11, 9,
    15, 15, 14, 14, 15, 14, 12, 10, 11, 13, 11, 11, 11, 11, 10, 8,
    13, 15, 12, 12, 12, 12, 11, 9, 15, 15, 14, 14, 14, 13, 12, 10,
    13, 15, 12, 12, 12, 12, 11, 9, 14, 15, 13, 13, 13, 13, 11, 9,
    15, 15, 14, 14, 14, 14, 12, 10, 14, 15, 13, 13, 14, 14, 12, 10,
    15, 15, 14, 14, 14, 14, 12, 10, 15, 15, 14, 14, 15, 14, 12, 9,
    8, 11, 9, 10, 9, 10, 9, 8, 11, 13, 11, 11, 11, 12, 10, 9,
    14, 15, 13, 13, 14, 14, 12, 10, 10, 12, 10, 11, 11, 11, 10, 9,
    13, 14, 12, 12, 12, 12, 11, 9, 15, 15, 14, 14, 15, 14, 12, 10,
    12, 15, 11, 12, 13, 13, 11, 10, 14, 15, 13, 13, 14, 14, 12, 10,
    15, 15, 14, 14, 15, 15, 13, 11, 10, 13, 11, 11, 10, 11, 10, 9,
    13, 14, 12, 12, 12, 12, 11, 9, 15, 15, 14, 14, 15, 14, 12, 10,
    12, 14, 11, 12, 12, 12, 11, 9, 13, 15, 13, 13, 13, 13, 11, 10,
    15, 15, 15, 14, 15, 14, 13, 11, 14, 15, 12, 13, 14, 14, 12, 10,
    15, 15, 13, 13, 14, 14, 12, 10, 15, 15, 15, 15, 15, 15, 13, 10,
    12, 15, 12, 13, 12, 12, 11, 10, 14, 15, 14, 14, 13, 13, 12, 10,
    15, 15, 15, 15, 15, 14, 13, 10, 14, 15, 13, 13, 13, 13, 12, 10,
    15, 15, 14, 14, 14, 14, 12, 10, 15, 15, 15, 15, 15, 15, 13, 10,
    15, 15, 14, 14, 14, 14, 12, 10, 15, 15, 14, 14, 15, 15, 12, 10,
    15, 15, 15, 14, 15, 15, 12, 10, 11, 13, 11, 12, 11, 12, 11, 10,
    13, 15, 13, 13, 13, 13, 12, 10, 15, 15, 14, 14, 15, 15, 13, 11,
    12, 14, 12, 12, 12, 13, 11, 10, 14, 15, 13, 13, 14, 14, 12, 10,
    15, 15, 15, 15, 15, 15, 13, 11, 13, 15, 12, 13, 13, 14, 11, 10,
    15, 15, 13, 13, 14, 14, 12, 10, 15, 15, 14, 14, 15, 15, 12, 10,
    12, 14, 12, 13, 12, 13, 11, 10, 14, 15, 13, 14, 13, 13, 12, 10,
    15, 15, 15, 15, 15, 15, 13, 11, 13, 15, 13, 13, 13, 13, 12, 10,
    15, 15, 14, 14, 14, 14, 12, 11, 15, 15, 15, 15, 15, 15, 13, 11,
    14, 15, 13, 13, 14, 14, 12, 10, 15, 15, 13, 14, 15, 14, 12, 10,
    15, 15, 14, 14, 15, 15, 12, 10, 13, 15, 13, 14, 12, 13, 11, 10,
    15, 15, 14, 14, 13, 13, 12, 10, 15, 15, 15, 15, 15, 14, 12, 10,
    14, 15, 14, 14, 13, 13, 12, 10, 15, 15, 14, 14, 14, 14, 12, 10,
    15, 15, 15, 15, 15, 14, 12, 10, 15, 15, 13, 14, 14, 14, 11, 9,
    15, 15, 14, 14, 14, 14, 11, 9, 15, 15, 13, 13, 14, 13, 11, 8,
            ],
            [
    0, 6, 3, 7, 4, 7, 6, 7, 5, 9, 7, 9, 8, 10, 8, 9,
    13, 15, 13, 13, 14, 14, 12, 12, 4, 9, 6, 8, 7, 10, 8, 9,
    8, 11, 9, 10, 10, 11, 10, 10, 15, 15, 14, 14, 14, 15, 13, 12,
    11, 14, 11, 12, 13, 14, 11, 11, 13, 15, 12, 13, 14, 15, 12, 12,
    15, 15, 15, 15, 15, 15, 15, 14, 5, 9, 7, 9, 7, 9, 8, 9,
    8, 11, 9, 10, 10, 11, 10, 10, 15, 15, 14, 14, 14, 15, 13, 12,
    8, 11, 9, 10, 10, 11, 10, 10, 11, 13, 11, 11, 11, 12, 11, 11,
    15, 15, 14, 14, 15, 15, 13, 13, 13, 15, 12, 13, 14, 15, 12, 12,
    15, 15, 14, 14, 15, 15, 13, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    12, 14, 12, 13, 11, 13, 12, 11, 14, 15, 13, 14, 13, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 15, 14, 13, 15, 13, 14, 13, 14, 12, 12,
    15, 15, 14, 14, 14, 15, 13, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 14, 14, 15, 15, 15, 15, 15, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 5, 8, 6, 9, 7, 8,
    7, 10, 8, 10, 9, 10, 9, 9, 14, 15, 13, 13, 14, 14, 13, 12,
    6, 10, 7, 9, 8, 10, 9, 9, 9, 12, 10, 11, 11, 12, 10, 10,
    15, 15, 14, 14, 15, 15, 13, 12, 12, 14, 11, 12, 13, 14, 12, 11,
    14, 15, 13, 13, 14, 15, 13, 12, 15, 15, 15, 15, 15, 15, 15, 14,
    6, 10, 8, 10, 8, 10, 9, 9, 9, 12, 10, 11, 10, 12, 10, 10,
    15, 15, 14, 14, 15, 15, 13, 13, 9, 12, 9, 11, 10, 12, 10, 10,
    11, 13, 11, 12, 12, 13, 11, 11, 15, 15, 14, 14, 15, 15, 14, 13,
    14, 15, 13, 13, 14, 15, 13, 12, 15, 15, 13, 14, 15, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 12, 15, 12, 13, 11, 13, 12, 12,
    14, 15, 14, 14, 13, 14, 13, 12, 15, 15, 15, 15, 15, 15, 15, 14,
    14, 15, 13, 14, 13, 14, 13, 12, 15, 15, 14, 15, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 14,
    7, 11, 9, 10, 9, 11, 10, 10, 11, 13, 11, 12, 12, 13, 11, 11,
    15, 15, 15, 15, 15, 15, 14, 13, 9, 13, 10, 11, 11, 13, 11, 11,
    12, 14, 12, 13, 13, 14, 12, 12, 15, 15, 15, 15, 15, 15, 14, 14,
    13, 15, 12, 14, 14, 15, 13, 12, 15, 15, 14, 14, 15, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 13, 10, 12, 10, 12, 11, 11,
    12, 14, 12, 13, 12, 13, 12, 12, 15, 15, 15, 15, 15, 15, 14, 14,
    11, 14, 12, 12, 12, 13, 12, 11, 13, 15, 13, 13, 13, 14, 12, 12,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 14, 14, 15, 15, 14, 13,
    15, 15, 14, 15, 15, 15, 14, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    13, 15, 14, 14, 12, 14, 13, 12, 15, 15, 15, 15, 14, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 13, 13,
    15, 15, 15, 15, 14, 15, 14, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 14, 10, 14, 11, 13, 12, 14, 12, 12,
    13, 15, 13, 14, 14, 15, 13, 12, 15, 15, 15, 15, 15, 15, 15, 14,
    12, 15, 12, 13, 13, 14, 12, 12, 14, 15, 14, 14, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 14, 15, 13, 14, 15, 15, 13, 13,
    15, 15, 14, 15, 15, 15, 14, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    12, 15, 13, 13, 12, 14, 12, 12, 14, 15, 14, 14, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 13, 15, 13, 14, 13, 15, 13, 13,
    15, 15, 14, 15, 15, 15, 13, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    14, 15, 14, 15, 15, 15, 14, 13, 15, 15, 14, 15, 15, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 13, 15, 14, 15, 12, 15, 13, 13,
    15, 15, 15, 15, 14, 15, 14, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    14, 15, 15, 15, 14, 15, 13, 13, 15, 15, 15, 15, 14, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 14, 13, 15, 15, 15, 15, 15, 15, 13, 12,
            ],
        ],
        l12: [
            [
    0, 4, 7, 3, 5, 8, 6, 8, 9, 3, 5, 8, 5, 6, 8, 8,
    8, 9, 6, 7, 9, 7, 8, 9, 8, 9, 9, 3, 5, 8, 4, 6,
    9, 7, 8, 9, 5, 6, 8, 6, 7, 9, 8, 9, 9, 7, 8, 9,
    8, 9, 9, 9, 9, 9, 6, 8, 9, 7, 8, 10, 8, 9, 10, 7,
    8, 10, 8, 9, 10, 9, 10, 10, 8, 9, 10, 9, 10, 10, 10, 10,
    10, 8, 10, 10, 9, 10, 11, 9, 10, 10, 9, 10, 10, 9, 10, 11,
    10, 10, 10, 9, 10, 10, 9, 10, 10, 9, 9, 9,
            ],
            [
    0, 4, 9, 2, 6, 10, 8, 9, 12, 3, 6, 10, 5, 7, 10, 9,
    10, 12, 8, 9, 11, 9, 10, 12, 11, 12, 13, 2, 5, 10, 4, 7,
    10, 8, 10, 12, 5, 7, 10, 6, 8, 11, 10, 10, 12, 8, 10, 12,
    9, 10, 12, 12, 12, 13, 7, 9, 11, 8, 9, 12, 10, 11, 13, 8,
    9, 12, 9, 10, 12, 11, 12, 13, 10, 11, 13, 11, 12, 13, 13, 13,
    13, 10, 11, 13, 11, 12, 14, 12, 13, 14, 10, 12, 13, 11, 12, 14,
    12, 13, 14, 11, 12, 14, 12, 13, 14, 13, 13, 13,
            ],
        ],
        l3: [
            [
    0, 4, 7, 3, 5, 8, 6, 8, 9, 3, 5, 8, 5, 6, 9, 7,
    8, 9, 6, 8, 9, 8, 8, 9, 8, 9, 9, 3, 5, 8, 4, 6,
    8, 7, 8, 9, 5, 6, 8, 6, 7, 9, 8, 9, 10, 7, 8, 9,
    8, 9, 10, 9, 10, 9, 5, 8, 9, 7, 8, 10, 8, 9, 10, 7,
    8, 10, 8, 9, 10, 9, 10, 10, 8, 10, 10, 9, 10, 10, 10, 10,
    10, 8, 10, 11, 9, 10, 11, 9, 10, 10, 9, 10, 11, 10, 10, 11,
    10, 10, 10, 10, 11, 11, 10, 11, 11, 10, 10, 9,
            ],
            [
    0, 3, 10, 2, 6, 11, 7, 10, 13, 3, 6, 11, 5, 8, 12, 9,
    11, 14, 9, 10, 13, 10, 11, 14, 13, 13, 15, 2, 6, 11, 4, 7,
    12, 8, 10, 14, 5, 8, 12, 7, 9, 12, 10, 11, 14, 10, 11, 14,
    11, 12, 14, 13, 14, 15, 7, 9, 12, 8, 10, 13, 11, 13, 15, 9,
    10, 13, 10, 11, 14, 12, 13, 15, 12, 13, 15, 12, 13, 15, 14, 14,
    15, 11, 12, 14, 12, 13, 15, 14, 14, 15, 12, 13, 15, 13, 14, 15,
    14, 15, 15, 14, 14, 15, 14, 14, 15, 15, 15, 15,
            ],
        ],
        esc: [
    1, 2, 3, 4, 6, 6, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11,
    11, 12, 12, 12, 12, 12, 13, 13, 12, 12, 12, 13, 15, 15, 15, 15,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 6, 4, 6, 5, 6, 5, 5, 6, 8, 7, 8, 7, 8, 7, 6,
    11, 13, 11, 11, 12, 11, 10, 8, 6, 8, 6, 7, 7, 8, 7, 6,
    8, 10, 8, 9, 9, 9, 8, 7, 13, 14, 12, 12, 13, 12, 11, 9,
    10, 12, 9, 10, 11, 11, 9, 8, 12, 14, 11, 11, 12, 12, 10, 9,
    14, 15, 13, 13, 14, 14, 12, 10, 6, 8, 7, 8, 7, 8, 7, 6,
    8, 10, 9, 9, 9, 9, 8, 7, 13, 14, 12, 12, 13, 12, 11, 9,
    8, 10, 8, 9, 9, 9, 8, 7, 10, 12, 10, 10, 10, 10, 9, 8,
    14, 15, 13, 12, 13, 13, 11, 9, 12, 14, 11, 11, 12, 12, 10, 9,
    14, 15, 12, 12, 13, 13, 11, 9, 15, 15, 14, 14, 14, 14, 12, 10,
    10, 12, 10, 11, 10, 11, 9, 8, 12, 14, 12, 12, 12, 12, 10, 9,
    14, 15, 13, 13, 14, 13, 11, 9, 12, 14, 11, 12, 12, 12, 10, 9,
    14, 15, 13, 12, 13, 12, 11, 9, 15, 15, 14, 14, 14, 14, 12, 10,
    13, 15, 12, 13, 13, 13, 11, 9, 15, 15, 14, 14, 14, 14, 12, 10,
    15, 15, 14, 14, 15, 14, 12, 9, 5, 8, 6, 7, 6, 8, 7, 6,
    8, 10, 8, 9, 9, 9, 8, 7, 12, 14, 12, 12, 12, 12, 11, 9,
    7, 10, 8, 9, 8, 9, 8, 7, 10, 12, 10, 10, 10, 10, 9, 8,
    14, 15, 12, 12, 13, 13, 11, 9, 11, 13, 10, 11, 12, 12, 10, 9,
    13, 15, 12, 12, 13, 13, 11, 9, 15, 15, 13, 13, 14, 14, 12, 10,
    7, 10, 8, 9, 8, 9, 8, 7, 10, 12, 10, 10, 10, 10, 9, 8,
    14, 15, 13, 13, 13, 13, 11, 9, 9, 11, 9, 10, 10, 10, 9, 8,
    11, 13, 11, 11, 11, 11, 10, 8, 15, 15, 13, 13, 14, 13, 12, 10,
    13, 14, 11, 12, 13, 13, 11, 9, 14, 15, 12, 13, 13, 13, 11, 9,
    15, 15, 14, 14, 15, 14, 12, 10, 11, 13, 11, 11, 11, 11, 10, 8,
    13, 15, 12, 12, 12, 12, 11, 9, 15, 15, 14, 14, 14, 13, 12, 10,
    13, 15, 12, 12, 12, 12, 11, 9, 14, 15, 13, 13, 13, 13, 11, 9,
    15, 15, 14, 14, 14, 14, 12, 10, 14, 15, 13, 13, 14, 14, 12, 10,
    15, 15, 14, 14, 14, 14, 12, 10, 15, 15, 14, 14, 15, 14, 12, 9,
    8, 11, 9, 10, 9, 10, 9, 8, 11, 13, 11, 11, 11, 12, 10, 9,
    14, 15, 13, 13, 14, 14, 12, 10, 10, 12, 10, 11, 11, 11, 10, 9,
    13, 14, 12, 12, 12, 12, 11, 9, 15, 15, 14, 14, 15, 14, 12, 10,
    12, 15, 11, 12, 13, 13, 11, 10, 14, 15, 13, 13, 14, 14, 12, 10,
    15, 15, 14, 14, 15, 15, 13, 11, 10, 13, 11, 11, 10, 11, 10, 9,
    13, 14, 12, 12, 12, 12, 11, 9, 15, 15, 14, 14, 15, 14, 12, 10,
    12, 14, 11, 12, 12, 12, 11, 9, 13, 15, 13, 13, 13, 13, 11, 10,
    15, 15, 15, 14, 15, 14, 13, 11, 14, 15, 12, 13, 14, 14, 12, 10,
    15, 15, 13, 13, 14, 14, 12, 10, 15, 15, 15, 15, 15, 15, 13, 10,
    12, 15, 12, 13, 12, 12, 11, 10, 14, 15, 14, 14, 13, 13, 12, 10,
    15, 15, 15, 15, 15, 14, 13, 10, 14, 15, 13, 13, 13, 13, 12, 10,
    15, 15, 14, 14, 14, 14, 12, 10, 15, 15, 15, 15, 15, 15, 13, 10,
    15, 15, 14, 14, 14, 14, 12, 10, 15, 15, 14, 14, 15, 15, 12, 10,
    15, 15, 15, 14, 15, 15, 12, 10, 11, 13, 11, 12, 11, 12, 11, 10,
    13, 15, 13, 13, 13, 13, 12, 10, 15, 15, 14, 14, 15, 15, 13, 11,
    12, 14, 12, 12, 12, 13, 11, 10, 14, 15, 13, 13, 14, 14, 12, 10,
    15, 15, 15, 15, 15, 15, 13, 11, 13, 15, 12, 13, 13, 14, 11, 10,
    15, 15, 13, 13, 14, 14, 12, 10, 15, 15, 14, 14, 15, 15, 12, 10,
    12, 14, 12, 13, 12, 13, 11, 10, 14, 15, 13, 14, 13, 13, 12, 10,
    15, 15, 15, 15, 15, 15, 13, 11, 13, 15, 13, 13, 13, 13, 12, 10,
    15, 15, 14, 14, 14, 14, 12, 11, 15, 15, 15, 15, 15, 15, 13, 11,
    14, 15, 13, 13, 14, 14, 12, 10, 15, 15, 13, 14, 15, 14, 12, 10,
    15, 15, 14, 14, 15, 15, 12, 10, 13, 15, 13, 14, 12, 13, 11, 10,
    15, 15, 14, 14, 13, 13, 12, 10, 15, 15, 15, 15, 15, 14, 12, 10,
    14, 15, 14, 14, 13, 13, 12, 10, 15, 15, 14, 14, 14, 14, 12, 10,
    15, 15, 15, 15, 15, 14, 12, 10, 15, 15, 13, 14, 14, 14, 11, 9,
    15, 15, 14, 14, 14, 14, 11, 9, 15, 15, 13, 13, 14, 13, 11, 8,
            ],
            [
    0, 6, 3, 7, 4, 7, 6, 7, 5, 9, 7, 9, 8, 10, 8, 9,
    13, 15, 13, 13, 14, 14, 12, 12, 4, 9, 6, 8, 7, 10, 8, 9,
    8, 11, 9, 10, 10, 11, 10, 10, 15, 15, 14, 14, 14, 15, 13, 12,
    11, 14, 11, 12, 13, 14, 11, 11, 13, 15, 12, 13, 14, 15, 12, 12,
    15, 15, 15, 15, 15, 15, 15, 14, 5, 9, 7, 9, 7, 9, 8, 9,
    8, 11, 9, 10, 10, 11, 10, 10, 15, 15, 14, 14, 14, 15, 13, 12,
    8, 11, 9, 10, 10, 11, 10, 10, 11, 13, 11, 11, 11, 12, 11, 11,
    15, 15, 14, 14, 15, 15, 13, 13, 13, 15, 12, 13, 14, 15, 12, 12,
    15, 15, 14, 14, 15, 15, 13, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    12, 14, 12, 13, 11, 13, 12, 11, 14, 15, 13, 14, 13, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 15, 14, 13, 15, 13, 14, 13, 14, 12, 12,
    15, 15, 14, 14, 14, 15, 13, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 14, 14, 15, 15, 15, 15, 15, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 5, 8, 6, 9, 7, 8,
    7, 10, 8, 10, 9, 10, 9, 9, 14, 15, 13, 13, 14, 14, 13, 12,
    6, 10, 7, 9, 8, 10, 9, 9, 9, 12, 10, 11, 11, 12, 10, 10,
    15, 15, 14, 14, 15, 15, 13, 12, 12, 14, 11, 12, 13, 14, 12, 11,
    14, 15, 13, 13, 14, 15, 13, 12, 15, 15, 15, 15, 15, 15, 15, 14,
    6, 10, 8, 10, 8, 10, 9, 9, 9, 12, 10, 11, 10, 12, 10, 10,
    15, 15, 14, 14, 15, 15, 13, 13, 9, 12, 9, 11, 10, 12, 10, 10,
    11, 13, 11, 12, 12, 13, 11, 11, 15, 15, 14, 14, 15, 15, 14, 13,
    14, 15, 13, 13, 14, 15, 13, 12, 15, 15, 13, 14, 15, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 12, 15, 12, 13, 11, 13, 12, 12,
    14, 15, 14, 14, 13, 14, 13, 12, 15, 15, 15, 15, 15, 15, 15, 14,
    14, 15, 13, 14, 13, 14, 13, 12, 15, 15, 14, 15, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 14,
    7, 11, 9, 10, 9, 11, 10, 10, 11, 13, 11, 12, 12, 13, 11, 11,
    15, 15, 15, 15, 15, 15, 14, 13, 9, 13, 10, 11, 11, 13, 11, 11,
    12, 14, 12, 13, 13, 14, 12, 12, 15, 15, 15, 15, 15, 15, 14, 14,
    13, 15, 12, 14, 14, 15, 13, 12, 15, 15, 14, 14, 15, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 13, 10, 12, 10, 12, 11, 11,
    12, 14, 12, 13, 12, 13, 12, 12, 15, 15, 15, 15, 15, 15, 14, 14,
    11, 14, 12, 12, 12, 13, 12, 11, 13, 15, 13, 13, 13, 14, 12, 12,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 14, 14, 15, 15, 14, 13,
    15, 15, 14, 15, 15, 15, 14, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    13, 15, 14, 14, 12, 14, 13, 12, 15, 15, 15, 15, 14, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 13, 13,
    15, 15, 15, 15, 14, 15, 14, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 14, 10, 14, 11, 13, 12, 14, 12, 12,
    13, 15, 13, 14, 14, 15, 13, 12, 15, 15, 15, 15, 15, 15, 15, 14,
    12, 15, 12, 13, 13, 14, 12, 12, 14, 15, 14, 14, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 14, 15, 13, 14, 15, 15, 13, 13,
    15, 15, 14, 15, 15, 15, 14, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    12, 15, 13, 13, 12, 14, 12, 12, 14, 15, 14, 14, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 13, 15, 13, 14, 13, 15, 13, 13,
    15, 15, 14, 15, 15, 15, 13, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    14, 15, 14, 15, 15, 15, 14, 13, 15, 15, 14, 15, 15, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 13, 15, 14, 15, 12, 15, 13, 13,
    15, 15, 15, 15, 14, 15, 14, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    14, 15, 15, 15, 14, 15, 13, 13, 15, 15, 15, 15, 14, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 14, 13, 15, 15, 15, 15, 15, 15, 13, 12,
            ],
        ],
        l12: [
            [
    0, 4, 7, 3, 5, 8, 6, 8, 9, 3, 5, 8, 5, 6, 8, 8,
    8, 9, 6, 7, 9, 7, 8, 9, 8, 9, 9, 3, 5, 8, 4, 6,
    9, 7, 8, 9, 5, 6, 8, 6, 7, 9, 8, 9, 9, 7, 8, 9,
    8, 9, 9, 9, 9, 9, 6, 8, 9, 7, 8, 10, 8, 9, 10, 7,
    8, 10, 8, 9, 10, 9, 10, 10, 8, 9, 10, 9, 10, 10, 10, 10,
    10, 8, 10, 10, 9, 10, 11, 9, 10, 10, 9, 10, 10, 9, 10, 11,
    10, 10, 10, 9, 10, 10, 9, 10, 10, 9, 9, 9,
            ],
            [
    0, 4, 9, 2, 6, 10, 8, 9, 12, 3, 6, 10, 5, 7, 10, 9,
    10, 12, 8, 9, 11, 9, 10, 12, 11, 12, 13, 2, 5, 10, 4, 7,
    10, 8, 10, 12, 5, 7, 10, 6, 8, 11, 10, 10, 12, 8, 10, 12,
    9, 10, 12, 12, 12, 13, 7, 9, 11, 8, 9, 12, 10, 11, 13, 8,
    9, 12, 9, 10, 12, 11, 12, 13, 10, 11, 13, 11, 12, 13, 13, 13,
    13, 10, 11, 13, 11, 12, 14, 12, 13, 14, 10, 12, 13, 11, 12, 14,
    12, 13, 14, 11, 12, 14, 12, 13, 14, 13, 13, 13,
            ],
        ],
        l3: [
            [
    0, 4, 7, 3, 5, 8, 6, 8, 9, 3, 5, 8, 5, 6, 9, 7,
    8, 9, 6, 8, 9, 8, 8, 9, 8, 9, 9, 3, 5, 8, 4, 6,
    8, 7, 8, 9, 5, 6, 8, 6, 7, 9, 8, 9, 10, 7, 8, 9,
    8, 9, 10, 9, 10, 9, 5, 8, 9, 7, 8, 10, 8, 9, 10, 7,
    8, 10, 8, 9, 10, 9, 10, 10, 8, 10, 10, 9, 10, 10, 10, 10,
    10, 8, 10, 11, 9, 10, 11, 9, 10, 10, 9, 10, 11, 10, 10, 11,
    10, 10, 10, 10, 11, 11, 10, 11, 11, 10, 10, 9,
            ],
            [
    0, 3, 10, 2, 6, 11, 7, 10, 13, 3, 6, 11, 5, 8, 12, 9,
    11, 14, 9, 10, 13, 10, 11, 14, 13, 13, 15, 2, 6, 11, 4, 7,
    12, 8, 10, 14, 5, 8, 12, 7, 9, 12, 10, 11, 14, 10, 11, 14,
    11, 12, 14, 13, 14, 15, 7, 9, 12, 8, 10, 13, 11, 13, 15, 9,
    10, 13, 10, 11, 14, 12, 13, 15, 12, 13, 15, 12, 13, 15, 14, 14,
    15, 11, 12, 14, 12, 13, 15, 14, 14, 15, 12, 13, 15, 13, 14, 15,
    14, 15, 15, 14, 14, 15, 14, 14, 15, 15, 15, 15,
            ],
        ],
        esc: [
    1, 2, 3, 4, 6, 6, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11,
    11, 12, 12, 12, 12, 12, 13, 13, 12, 12, 12, 13, 15, 15, 15, 15,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 5, 4, 5, 4, 5, 5, 5, 6, 8, 7, 8, 7, 8, 7, 6,
    12, 14, 12, 12, 12, 12, 11, 10, 5, 8, 6, 7, 7, 8, 7, 6,
    8, 10, 8, 9, 9, 9, 8, 8, 13, 15, 13, 13, 13, 13, 12, 10,
    11, 13, 10, 11, 11, 12, 10, 9, 13, 15, 12, 12, 13, 13, 11, 10,
    15, 15, 14, 14, 15, 15, 13, 11, 5, 8, 6, 8, 6, 7, 7, 6,
    8, 10, 9, 9, 9, 9, 8, 8, 13, 15, 13, 13, 13, 13, 12, 10,
    8, 10, 8, 9, 9, 9, 8, 8, 10, 12, 10, 11, 10, 11, 10, 9,
    15, 15, 14, 14, 14, 14, 12, 11, 12, 15, 12, 12, 13, 13, 11, 10,
    14, 15, 13, 13, 14, 14, 12, 11, 15, 15, 15, 15, 15, 15, 13, 11,
    11, 13, 11, 12, 10, 11, 10, 9, 13, 14, 12, 13, 12, 12, 11, 10,
    15, 15, 14, 14, 14, 14, 13, 11, 12, 15, 12, 13, 12, 12, 11, 10,
    14, 15, 13, 13, 13, 13, 12, 11, 15, 15, 15, 15, 15, 15, 13, 11,
    15, 15, 14, 14, 14, 15, 13, 11, 15, 15, 15, 15, 15, 15, 13, 11,
    15, 15, 15, 15, 15, 15, 13, 11, 4, 8, 6, 7, 6, 7, 7, 6,
    8, 10, 8, 9, 9, 9, 8, 8, 13, 15, 13, 13, 13, 13, 12, 10,
    7, 10, 8, 9, 8, 9, 8, 8, 10, 12, 10, 10, 10, 11, 9, 9,
    14, 15, 14, 14, 14, 14, 12, 11, 11, 14, 10, 12, 12, 13, 11, 10,
    13, 15, 12, 13, 13, 14, 12, 10, 15, 15, 15, 15, 15, 15, 13, 11,
    7, 10, 8, 9, 8, 9, 8, 8, 10, 12, 10, 11, 10, 10, 9, 9,
    14, 15, 14, 14, 14, 14, 12, 11, 9, 12, 10, 10, 10, 10, 9, 9,
    11, 13, 11, 12, 11, 12, 10, 9, 15, 15, 14, 14, 14, 14, 13, 11,
    13, 15, 12, 13, 13, 13, 12, 10, 14, 15, 13, 13, 14, 14, 12, 11,
    15, 15, 15, 15, 15, 15, 13, 11, 12, 14, 12, 12, 11, 12, 11, 10,
    13, 15, 13, 13, 12, 13, 12, 10, 15, 15, 15, 15, 15, 14, 13, 11,
    13, 15, 13, 13, 12, 13, 11, 10, 14, 15, 14, 14, 13, 13, 12, 11,
    15, 15, 15, 15, 15, 15, 13, 11, 15, 15, 14, 15, 15, 15, 13, 11,
    15, 15, 15, 15, 15, 15, 13, 11, 15, 15, 15, 15, 15, 15, 13, 11,
    8, 11, 9, 11, 10, 11, 10, 9, 11, 14, 11, 12, 12, 12, 11, 10,
    15, 15, 15, 15, 15, 15, 14, 12, 10, 13, 10, 12, 11, 12, 11, 10,
    13, 15, 12, 13, 13, 13, 12, 11, 15, 15, 15, 15, 15, 15, 14, 12,
    13, 15, 12, 13, 14, 14, 12, 11, 15, 15, 13, 14, 15, 15, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 12, 10, 13, 11, 12, 11, 12, 11, 10,
    13, 15, 13, 13, 12, 13, 12, 11, 15, 15, 15, 15, 15, 15, 14, 12,
    12, 14, 12, 13, 12, 13, 11, 11, 13, 15, 13, 14, 13, 14, 12, 11,
    15, 15, 15, 15, 15, 15, 14, 12, 14, 15, 13, 14, 14, 15, 13, 12,
    15, 15, 14, 14, 15, 15, 13, 12, 15, 15, 15, 15, 15, 15, 14, 12,
    13, 15, 13, 14, 12, 13, 12, 11, 15, 15, 14, 15, 13, 14, 13, 11,
    15, 15, 15, 15, 15, 15, 14, 12, 14, 15, 14, 15, 13, 14, 13, 11,
    15, 15, 15, 15, 14, 14, 13, 12, 15, 15, 15, 15, 15, 15, 14, 12,
    15, 15, 15, 15, 15, 15, 13, 12, 15, 15, 15, 15, 15, 15, 13, 12,
    15, 15, 15, 15, 15, 15, 13, 11, 11, 13, 11, 13, 12, 13, 11, 11,
    13, 15, 13, 14, 13, 14, 12, 12, 15, 15, 15, 15, 15, 15, 14, 12,
    12, 15, 12, 13, 13, 14, 12, 11, 14, 15, 14, 14, 14, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 12, 13, 15, 12, 13, 14, 14, 12, 11,
    15, 15, 13, 14, 15, 15, 13, 11, 15, 15, 15, 15, 15, 15, 13, 11,
    12, 15, 13, 14, 12, 13, 12, 11, 14, 15, 14, 15, 14, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 12, 13, 15, 13, 14, 13, 14, 12, 12,
    15, 15, 14, 15, 14, 15, 13, 12, 15, 15, 15, 15, 15, 15, 14, 12,
    14, 15, 13, 14, 14, 15, 12, 11, 15, 15, 14, 14, 15, 15, 13, 11,
    15, 15, 15, 15, 15, 15, 13, 11, 13, 15, 14, 14, 12, 13, 12, 11,
    15, 15, 15, 15, 13, 14, 12, 11, 15, 15, 15, 15, 15, 15, 13, 11,
    14, 15, 14, 15, 13, 14, 12, 11, 15, 15, 15, 15, 13, 14, 13, 11,
    15, 15, 15, 15, 15, 15, 13, 11, 15, 15, 14, 14, 14, 14, 12, 10,
    15, 15, 14, 14, 14, 14, 12, 10, 15, 15, 13, 14, 14, 14, 11, 9,
            ],
            [
    0, 5, 3, 7, 4, 7, 6, 8, 5, 9, 7, 9, 8, 10, 9, 10,
    13, 15, 13, 14, 14, 15, 14, 14, 4, 9, 6, 9, 7, 10, 8, 9,
    8, 11, 9, 11, 10, 12, 10, 11, 15, 15, 14, 15, 15, 15, 15, 15,
    11, 14, 11, 13, 13, 15, 13, 13, 14, 15, 13, 15, 15, 15, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 9, 7, 9, 7, 9, 8, 9,
    8, 11, 9, 11, 9, 11, 10, 11, 15, 15, 14, 15, 15, 15, 14, 15,
    8, 11, 9, 11, 10, 12, 10, 11, 10, 13, 11, 13, 11, 13, 12, 12,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 13, 15, 14, 15, 14, 14,
    15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 12, 14, 11, 14, 12, 13, 14, 15, 14, 15, 13, 15, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 14, 15, 13, 15, 14, 14,
    15, 15, 15, 15, 14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 5, 8, 6, 9, 7, 9,
    7, 10, 8, 10, 9, 11, 10, 11, 14, 15, 14, 15, 15, 15, 14, 14,
    6, 10, 7, 10, 9, 11, 9, 10, 9, 12, 10, 12, 11, 13, 11, 12,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 11, 14, 14, 15, 13, 13,
    14, 15, 13, 15, 15, 15, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    6, 10, 8, 10, 8, 11, 9, 10, 9, 12, 10, 12, 10, 12, 11, 12,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 12, 10, 12, 10, 12, 11, 12,
    11, 14, 11, 13, 12, 14, 12, 13, 15, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 13, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 13, 15, 11, 14, 13, 13,
    14, 15, 15, 15, 13, 15, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 14, 15, 13, 15, 14, 14, 15, 15, 15, 15, 14, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 11, 9, 11, 9, 12, 10, 11, 10, 13, 11, 13, 12, 13, 12, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 13, 10, 12, 11, 13, 11, 12,
    12, 15, 12, 14, 13, 15, 13, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 12, 15, 14, 15, 14, 14, 15, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 13, 10, 13, 10, 13, 11, 12,
    12, 15, 13, 14, 12, 14, 13, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    11, 15, 12, 14, 12, 14, 13, 13, 12, 15, 13, 15, 13, 15, 13, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 14, 15, 12, 15, 13, 14, 15, 15, 15, 15, 14, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 14, 15, 14, 15,
    15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 10, 14, 12, 14, 12, 14, 13, 13,
    13, 15, 13, 15, 14, 15, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    11, 15, 12, 15, 13, 15, 13, 14, 14, 15, 14, 15, 14, 15, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 13, 15, 13, 15, 14, 15, 14, 14,
    15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    11, 15, 13, 15, 12, 15, 13, 14, 14, 15, 14, 15, 14, 15, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 13, 15, 13, 15, 14, 14,
    14, 15, 14, 15, 14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 14, 15, 15, 15, 14, 14, 15, 15, 14, 15, 15, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 14, 15, 12, 15, 13, 14,
    15, 15, 15, 15, 14, 15, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 15, 15, 13, 15, 14, 14, 14, 15, 15, 15, 13, 15, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 14,
    14, 15, 15, 15, 14, 15, 14, 14, 15, 15, 15, 15, 14, 15, 14, 13,
            ],
        ],
        l12: [
            [
    0, 3, 8, 3, 5, 9, 7, 9, 10, 3, 5, 9, 5, 7, 9, 9,
    9, 11, 7, 8, 10, 8, 9, 10, 10, 11, 11, 2, 5, 9, 5, 7,
    10, 8, 9, 11, 5, 6, 9, 6, 7, 10, 9, 10, 11, 8, 9, 10,
    9, 9, 11, 10, 11, 11, 7, 8, 11, 8, 9, 11, 9, 10, 12, 8,
    9, 11, 9, 10, 11, 10, 11, 12, 9, 10, 11, 10, 11, 11, 11, 11,
    11, 9, 11, 12, 10, 11, 12, 10, 11, 11, 10, 11, 12, 10, 11, 12,
    11, 11, 11, 10, 11, 11, 10, 11, 11, 11, 10, 10,
            ],
            [
    0, 3, 10, 2, 6, 11, 9, 10, 14, 3, 6, 11, 6, 8, 12, 10,
    12, 14, 8, 10, 13, 10, 11, 14, 13, 14, 15, 2, 5, 11, 5, 7,
    12, 9, 11, 14, 4, 7, 12, 7, 8, 12, 11, 12, 14, 9, 11, 13,
    11, 11, 14, 13, 14, 15, 7, 9, 13, 9, 11, 14, 11, 13, 15, 8,
    10, 14, 10, 11, 14, 12, 13, 15, 10, 12, 14, 12, 13, 14, 14, 14,
    14, 11, 12, 14, 12, 13, 14, 13, 14, 14, 11, 13, 14, 12, 13, 14,
    13, 14, 15, 12, 14, 15, 13, 14, 14, 14, 14, 14,
            ],
        ],
        l3: [
            [
    0, 3, 8, 3, 5, 9, 7, 9, 10, 3, 5, 9, 5, 7, 10, 9,
    10, 11, 7, 9, 10, 9, 10, 11, 10, 11, 11, 2, 5, 9, 4, 7,
    10, 8, 9, 11, 5, 7, 10, 6, 8, 10, 9, 10, 11, 8, 9, 11,
    9, 10, 11, 11, 11, 11, 6, 9, 11, 8, 9, 11, 10, 11, 12, 8,
    10, 11, 9, 10, 12, 11, 11, 12, 10, 11, 12, 11, 11, 12, 12, 12,
    12, 10, 11, 12, 11, 11, 12, 11, 12, 12, 11, 12, 13, 11, 12, 13,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 11,
            ],
            [
    0, 5, 12, 2, 7, 13, 10, 12, 16, 3, 8, 13, 7, 10, 14, 12,
    13, 16, 11, 12, 16, 12, 14, 16, 15, 16, 16, 1, 7, 13, 5, 9,
    14, 11, 13, 16, 6, 9, 14, 8, 11, 15, 13, 14, 16, 12, 13, 16,
    13, 14, 16, 15, 15, 16, 9, 11, 14, 11, 12, 16, 14, 15, 16, 11,
    13, 16, 12, 13, 16, 15, 16, 16, 14, 15, 16, 15, 15, 16, 16, 16,
    16, 14, 15, 16, 15, 15, 16, 16, 16, 16, 15, 16, 16, 15, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 15,
            ],
        ],
        esc: [
    1, 2, 3, 4, 6, 6, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11,
    11, 12, 12, 12, 12, 13, 13, 13, 12, 12, 12, 13, 14, 14, 14, 14,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 5, 3, 5, 4, 5, 5, 5, 5, 8, 6, 8, 7, 8, 7, 7,
    13, 14, 12, 13, 13, 13, 12, 11, 5, 8, 6, 7, 7, 8, 7, 7,
    8, 10, 8, 10, 9, 10, 9, 9, 14, 15, 13, 14, 14, 14, 12, 11,
    11, 14, 10, 12, 12, 13, 11, 10, 13, 15, 12, 13, 13, 14, 12, 11,
    15, 15, 14, 15, 15, 15, 13, 12, 5, 8, 6, 8, 6, 7, 7, 7,
    8, 10, 9, 10, 9, 9, 9, 9, 14, 15, 13, 13, 13, 13, 12, 11,
    8, 10, 8, 10, 9, 10, 9, 9, 10, 12, 10, 11, 10, 11, 10, 10,
    15, 15, 14, 14, 14, 14, 13, 12, 12, 15, 12, 13, 13, 14, 12, 11,
    14, 15, 13, 14, 14, 15, 12, 12, 15, 15, 15, 15, 15, 15, 13, 12,
    11, 13, 11, 12, 10, 11, 10, 10, 12, 15, 13, 13, 12, 12, 11, 11,
    15, 15, 14, 15, 14, 14, 13, 12, 12, 15, 13, 13, 12, 13, 12, 11,
    14, 15, 13, 14, 13, 14, 12, 11, 15, 15, 15, 15, 15, 15, 13, 12,
    15, 15, 14, 15, 14, 15, 13, 12, 15, 15, 15, 15, 15, 15, 13, 12,
    15, 15, 15, 15, 15, 15, 13, 12, 4, 7, 6, 7, 6, 8, 7, 7,
    8, 10, 8, 10, 9, 10, 9, 9, 14, 15, 13, 14, 14, 14, 13, 11,
    7, 10, 7, 9, 8, 10, 8, 8, 10, 12, 10, 11, 10, 11, 10, 10,
    15, 15, 14, 14, 14, 14, 13, 12, 11, 14, 10, 12, 12, 13, 11, 11,
    13, 15, 12, 13, 14, 14, 12, 11, 15, 15, 15, 15, 15, 15, 13, 12,
    7, 10, 8, 10, 8, 9, 8, 8, 10, 12, 10, 11, 10, 11, 10, 10,
    15, 15, 14, 14, 14, 14, 13, 12, 9, 12, 10, 11, 10, 11, 10, 10,
    11, 13, 11, 12, 11, 12, 11, 10, 15, 15, 14, 15, 14, 15, 13, 12,
    13, 15, 12, 13, 13, 14, 12, 11, 14, 15, 13, 14, 14, 15, 13, 12,
    15, 15, 15, 15, 15, 15, 13, 12, 11, 14, 12, 13, 10, 12, 11, 11,
    13, 15, 13, 14, 12, 13, 12, 11, 15, 15, 15, 15, 15, 15, 13, 12,
    13, 15, 13, 14, 12, 13, 12, 11, 14, 15, 14, 15, 13, 14, 12, 12,
    15, 15, 15, 15, 15, 15, 13, 12, 15, 15, 14, 15, 14, 15, 13, 12,
    15, 15, 15, 15, 15, 15, 13, 12, 15, 15, 15, 15, 15, 15, 13, 11,
    8, 12, 9, 11, 10, 11, 10, 10, 11, 14, 12, 13, 12, 13, 12, 11,
    15, 15, 15, 15, 15, 15, 14, 13, 10, 13, 10, 12, 11, 12, 11, 11,
    12, 15, 12, 13, 13, 14, 12, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    12, 15, 11, 13, 13, 15, 12, 12, 14, 15, 13, 14, 15, 15, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 10, 13, 11, 12, 10, 12, 11, 11,
    12, 15, 13, 14, 12, 13, 12, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    11, 14, 12, 13, 12, 13, 12, 11, 13, 15, 13, 14, 13, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 14, 15, 13, 14, 14, 15, 13, 12,
    14, 15, 13, 15, 15, 15, 13, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    12, 15, 13, 14, 11, 13, 12, 11, 14, 15, 14, 15, 13, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 14, 15, 14, 15, 13, 14, 13, 12,
    14, 15, 15, 15, 13, 14, 13, 12, 15, 15, 15, 15, 15, 15, 14, 12,
    15, 15, 15, 15, 15, 15, 14, 12, 15, 15, 15, 15, 15, 15, 13, 12,
    15, 15, 14, 15, 15, 15, 13, 11, 10, 13, 11, 13, 11, 13, 12, 12,
    13, 15, 13, 14, 13, 14, 13, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    11, 15, 12, 14, 12, 14, 12, 12, 14, 15, 13, 15, 14, 15, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 12, 15, 12, 14, 13, 15, 12, 11,
    15, 15, 13, 14, 14, 15, 13, 12, 15, 15, 15, 15, 15, 15, 13, 12,
    11, 15, 12, 14, 12, 13, 12, 12, 14, 15, 14, 15, 13, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 12, 15, 13, 14, 13, 14, 13, 12,
    14, 15, 14, 15, 14, 15, 13, 13, 15, 15, 15, 15, 15, 15, 14, 13,
    13, 15, 13, 14, 14, 15, 12, 12, 14, 15, 13, 14, 14, 15, 13, 12,
    15, 15, 14, 15, 15, 15, 13, 11, 12, 15, 13, 15, 11, 13, 12, 11,
    14, 15, 14, 15, 13, 14, 12, 12, 15, 15, 15, 15, 15, 15, 13, 11,
    13, 15, 14, 15, 12, 14, 12, 11, 14, 15, 14, 15, 13, 14, 12, 12,
    15, 15, 15, 15, 14, 15, 13, 11, 14, 15, 13, 14, 13, 14, 12, 11,
    14, 15, 13, 14, 13, 14, 12, 11, 15, 15, 13, 14, 13, 13, 11, 9,
            ],
            [
    0, 6, 3, 7, 3, 7, 7, 9, 5, 9, 7, 10, 8, 10, 10, 11,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 9, 6, 10, 8, 11, 9, 11,
    8, 12, 10, 12, 10, 13, 11, 13, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 12, 15, 14, 15, 14, 15, 14, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 9, 7, 10, 6, 10, 9, 11,
    8, 12, 10, 13, 10, 12, 11, 13, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 12, 10, 13, 10, 13, 11, 13, 10, 14, 12, 14, 12, 14, 13, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 14, 15, 11, 15, 13, 15, 14, 15, 15, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 5, 9, 6, 9, 8, 10,
    7, 11, 9, 12, 9, 12, 11, 12, 15, 15, 15, 15, 15, 15, 15, 15,
    6, 11, 7, 11, 9, 12, 10, 12, 9, 13, 11, 13, 11, 14, 12, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 12, 15, 14, 15, 14, 15,
    14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    6, 11, 8, 12, 8, 11, 10, 12, 9, 13, 11, 14, 10, 13, 12, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 13, 11, 13, 10, 13, 12, 13,
    10, 15, 12, 15, 12, 14, 13, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 14, 15, 11, 15, 13, 15,
    14, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    6, 12, 9, 13, 9, 13, 11, 13, 11, 14, 12, 14, 12, 14, 13, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 14, 10, 14, 11, 14, 12, 14,
    12, 15, 13, 15, 13, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 12, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 14, 11, 14, 10, 14, 12, 13,
    12, 15, 13, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 12, 15, 12, 15, 13, 14, 12, 15, 13, 15, 13, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 14, 15, 11, 15, 14, 15, 15, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15,
    14, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 12, 15, 12, 15, 13, 14,
    13, 15, 14, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    11, 15, 12, 15, 13, 15, 13, 14, 14, 15, 14, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 12, 15, 14, 15, 14, 15,
    15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 13, 15, 12, 15, 13, 14, 13, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 13, 15, 13, 15, 14, 15,
    14, 15, 14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 14, 15, 15, 15, 15, 15, 14, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 14, 15, 11, 15, 13, 14,
    15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 15, 15, 13, 15, 14, 15, 14, 15, 15, 15, 13, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 15, 15, 14, 15, 15, 15, 15, 15, 14, 15, 14, 15, 14, 14,
            ],
        ],
        l12: [
            [
    0, 3, 8, 3, 5, 9, 8, 9, 11, 3, 5, 9, 5, 7, 10, 9,
    10, 11, 7, 8, 10, 9, 10, 11, 11, 11, 11, 2, 5, 9, 5, 7,
    10, 8, 9, 11, 4, 7, 10, 6, 8, 11, 9, 10, 11, 8, 9, 11,
    9, 10, 11, 11, 11, 11, 7, 9, 11, 8, 9, 12, 10, 11, 12, 8,
    9, 12, 9, 10, 12, 10, 11, 12, 9, 10, 12, 10, 11, 12, 11, 11,
    11, 9, 11, 12, 10, 11, 12, 10, 11, 12, 10, 11, 12, 10, 11, 12,
    11, 11, 11, 10, 11, 12, 10, 11, 12, 11, 11, 10,
            ],
            [
    0, 4, 12, 3, 7, 13, 10, 12, 15, 3, 6, 13, 6, 9, 14, 12,
    13, 15, 9, 11, 14, 11, 12, 15, 15, 15, 15, 1, 6, 12, 5, 8,
    14, 10, 12, 15, 4, 8, 14, 8, 10, 14, 12, 13, 15, 9, 12, 15,
    12, 13, 15, 15, 15, 15, 8, 10, 14, 9, 12, 15, 12, 13, 15, 9,
    11, 15, 11, 12, 15, 13, 13, 15, 11, 13, 15, 13, 14, 15, 15, 15,
    15, 11, 13, 15, 13, 14, 15, 14, 15, 15, 12, 14, 15, 13, 14, 15,
    14, 15, 15, 13, 15, 15, 14, 15, 15, 15, 15, 15,
            ],
        ],
        l3: [
            [
    0, 3, 9, 2, 6, 10, 8, 10, 12, 3, 5, 10, 5, 7, 11, 9,
    10, 12, 8, 10, 12, 10, 10, 12, 11, 12, 13, 2, 6, 10, 5, 7,
    11, 9, 10, 12, 5, 7, 11, 7, 9, 11, 10, 11, 12, 9, 10, 12,
    10, 11, 12, 12, 12, 13, 7, 9, 12, 9, 10, 12, 11, 12, 13, 9,
    10, 12, 10, 11, 13, 11, 12, 13, 11, 12, 13, 12, 12, 13, 13, 13,
    13, 11, 12, 13, 11, 12, 13, 12, 13, 13, 11, 12, 13, 12, 13, 13,
    12, 13, 13, 12, 13, 13, 12, 13, 13, 13, 13, 13,
            ],
            [
    0, 4, 14, 2, 8, 15, 12, 14, 16, 3, 8, 15, 7, 11, 16, 13,
    15, 16, 12, 14, 16, 13, 15, 16, 16, 16, 16, 1, 7, 14, 6, 11,
    15, 13, 15, 16, 6, 10, 15, 10, 12, 15, 14, 16, 16, 13, 15, 16,
    14, 16, 16, 16, 16, 16, 10, 12, 15, 12, 14, 16, 15, 16, 16, 12,
    14, 16, 13, 15, 16, 16, 16, 16, 15, 16, 16, 16, 16, 16, 16, 16,
    16, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
            ],
        ],
        esc: [
    1, 2, 3, 4, 6, 6, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11,
    11, 11, 12, 12, 12, 13, 13, 13, 13, 12, 12, 13, 15, 15, 15, 15,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 5, 3, 6, 3, 6, 5, 6, 5, 8, 7, 8, 7, 8, 8, 8,
    13, 15, 13, 13, 13, 13, 12, 12, 5, 8, 6, 8, 7, 9, 8, 8,
    8, 11, 9, 10, 9, 11, 10, 10, 14, 15, 14, 14, 13, 14, 13, 12,
    11, 14, 10, 12, 12, 14, 11, 11, 12, 15, 12, 13, 13, 14, 12, 12,
    15, 15, 14, 15, 14, 15, 13, 12, 5, 8, 7, 8, 6, 8, 8, 8,
    8, 11, 9, 10, 9, 10, 9, 10, 14, 15, 13, 14, 13, 14, 13, 12,
    8, 11, 9, 10, 9, 11, 9, 10, 10, 13, 10, 12, 11, 12, 11, 11,
    15, 15, 14, 15, 14, 15, 13, 12, 12, 15, 12, 14, 13, 14, 12, 12,
    14, 15, 13, 14, 14, 15, 13, 12, 15, 15, 15, 15, 15, 15, 13, 13,
    10, 14, 12, 13, 10, 12, 11, 11, 12, 15, 13, 14, 11, 13, 12, 12,
    15, 15, 14, 15, 14, 15, 13, 12, 12, 15, 13, 14, 12, 13, 12, 12,
    13, 15, 13, 15, 13, 14, 12, 12, 15, 15, 15, 15, 14, 15, 13, 12,
    14, 15, 14, 15, 14, 15, 13, 12, 15, 15, 14, 15, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 13, 12, 3, 8, 6, 8, 6, 8, 7, 8,
    8, 11, 9, 10, 9, 10, 10, 10, 14, 15, 14, 14, 14, 14, 13, 12,
    6, 10, 7, 10, 8, 10, 9, 9, 10, 13, 10, 12, 11, 12, 11, 11,
    15, 15, 14, 15, 14, 15, 13, 13, 11, 15, 10, 13, 12, 14, 11, 11,
    13, 15, 12, 14, 13, 15, 12, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    6, 10, 8, 10, 8, 10, 9, 9, 10, 12, 10, 12, 10, 11, 11, 11,
    15, 15, 14, 15, 14, 15, 13, 12, 9, 12, 10, 12, 10, 12, 10, 11,
    10, 14, 11, 13, 11, 13, 11, 11, 15, 15, 14, 15, 14, 15, 13, 13,
    13, 15, 12, 14, 13, 15, 12, 12, 13, 15, 12, 14, 14, 15, 13, 12,
    15, 15, 14, 15, 15, 15, 13, 13, 11, 14, 12, 14, 10, 12, 11, 11,
    13, 15, 13, 14, 12, 13, 12, 12, 15, 15, 15, 15, 14, 15, 13, 12,
    13, 15, 13, 14, 12, 14, 12, 12, 13, 15, 14, 15, 12, 14, 12, 12,
    15, 15, 15, 15, 14, 15, 13, 12, 15, 15, 14, 15, 14, 15, 13, 12,
    15, 15, 14, 15, 14, 15, 13, 12, 15, 15, 15, 15, 14, 15, 13, 12,
    7, 12, 9, 12, 9, 12, 10, 11, 11, 14, 12, 13, 11, 13, 12, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 9, 13, 10, 13, 11, 13, 11, 11,
    12, 15, 12, 14, 13, 14, 12, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    12, 15, 11, 14, 13, 15, 12, 12, 14, 15, 13, 15, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 14, 13, 9, 13, 11, 13, 10, 12, 11, 11,
    12, 15, 12, 14, 12, 14, 12, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    11, 15, 12, 14, 12, 14, 12, 12, 12, 15, 13, 14, 13, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 13, 15, 13, 15, 14, 15, 13, 13,
    14, 15, 13, 15, 14, 15, 13, 13, 15, 15, 14, 15, 15, 15, 14, 13,
    12, 15, 13, 15, 11, 13, 12, 12, 14, 15, 14, 15, 13, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 13, 15, 14, 15, 13, 14, 13, 12,
    14, 15, 14, 15, 13, 14, 13, 13, 15, 15, 15, 15, 14, 15, 14, 13,
    15, 15, 15, 15, 15, 15, 13, 13, 14, 15, 14, 15, 14, 15, 13, 13,
    15, 15, 14, 15, 14, 15, 13, 12, 9, 14, 11, 14, 11, 13, 12, 12,
    13, 15, 13, 15, 13, 14, 13, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    11, 15, 12, 14, 12, 14, 12, 12, 13, 15, 13, 15, 13, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 14, 13, 12, 15, 11, 14, 13, 15, 12, 12,
    14, 15, 13, 14, 14, 15, 12, 12, 15, 15, 15, 15, 15, 15, 13, 12,
    11, 15, 12, 14, 11, 14, 12, 12, 13, 15, 14, 15, 13, 14, 13, 13,
    15, 15, 15, 15, 15, 15, 14, 13, 11, 15, 13, 15, 12, 14, 13, 12,
    13, 15, 14, 15, 13, 15, 13, 13, 15, 15, 15, 15, 15, 15, 14, 13,
    12, 15, 12, 14, 13, 15, 12, 12, 13, 15, 12, 15, 14, 15, 12, 12,
    15, 15, 14, 15, 15, 15, 13, 12, 12, 15, 13, 15, 11, 13, 12, 11,
    14, 15, 14, 15, 12, 14, 12, 12, 15, 15, 15, 15, 14, 15, 13, 12,
    12, 15, 13, 15, 12, 14, 12, 12, 13, 15, 14, 15, 12, 14, 12, 12,
    15, 15, 15, 15, 14, 15, 13, 12, 13, 15, 13, 14, 13, 14, 12, 11,
    13, 15, 12, 14, 12, 14, 12, 11, 14, 15, 12, 13, 12, 13, 11, 10,
            ],
            [
    0, 6, 4, 9, 4, 9, 8, 10, 5, 10, 9, 12, 8, 12, 11, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 11, 7, 11, 8, 12, 11, 13,
    9, 13, 11, 14, 11, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 11, 8, 12, 7, 11, 10, 13,
    9, 13, 11, 14, 10, 14, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    8, 14, 11, 15, 11, 14, 13, 14, 11, 15, 13, 15, 13, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 1, 9, 6, 11, 6, 11, 10, 12,
    7, 11, 10, 13, 10, 13, 12, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    6, 12, 8, 13, 10, 13, 12, 13, 10, 15, 12, 15, 12, 15, 13, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 13, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    6, 12, 10, 13, 8, 13, 11, 13, 10, 15, 12, 15, 11, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 12, 15, 11, 15, 13, 15,
    11, 15, 13, 15, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 12, 15, 15, 15,
    15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 14, 10, 14, 10, 14, 13, 14, 11, 15, 13, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 11, 15, 12, 15, 13, 15,
    12, 15, 14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 12, 15, 11, 15, 13, 15,
    12, 15, 14, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    11, 15, 13, 15, 13, 15, 14, 15, 12, 15, 14, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 15, 15, 12, 15, 14, 15, 15, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15,
    14, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 13, 15, 12, 15, 14, 15,
    13, 15, 14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    11, 15, 13, 15, 13, 15, 14, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 13, 15, 12, 15, 14, 15, 14, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 14, 15, 14, 15, 15, 15,
    14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 14, 15, 15, 15, 15, 15, 14, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 14, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 15, 15, 13, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
            ],
        ],
        l12: [
            [
    0, 3, 9, 3, 6, 10, 8, 9, 12, 2, 6, 10, 6, 7, 11, 10,
    10, 12, 7, 9, 11, 9, 10, 12, 11, 12, 12, 2, 6, 10, 5, 7,
    11, 8, 10, 12, 5, 7, 11, 7, 8, 11, 10, 10, 12, 8, 10, 12,
    10, 10, 12, 11, 12, 12, 7, 9, 12, 8, 10, 12, 10, 11, 13, 8,
    10, 12, 9, 10, 13, 11, 11, 13, 9, 11, 13, 11, 11, 13, 12, 12,
    12, 9, 11, 12, 10, 11, 13, 10, 11, 12, 10, 11, 13, 11, 11, 13,
    11, 11, 12, 10, 11, 12, 11, 11, 12, 11, 11, 11,
            ],
            [
    0, 5, 14, 3, 8, 15, 11, 13, 15, 2, 7, 15, 7, 10, 15, 13,
    14, 15, 10, 12, 15, 13, 14, 15, 15, 15, 15, 1, 7, 14, 6, 10,
    15, 12, 14, 15, 5, 10, 15, 9, 11, 15, 13, 14, 15, 10, 13, 15,
    13, 14, 15, 15, 15, 15, 8, 11, 15, 10, 13, 15, 13, 15, 15, 10,
    13, 15, 11, 13, 15, 14, 15, 15, 12, 14, 15, 14, 15, 15, 15, 15,
    15, 12, 15, 15, 13, 15, 15, 15, 15, 15, 13, 15, 15, 14, 15, 15,
    15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15,
            ],
        ],
        l3: [
            [
    0, 3, 9, 2, 6, 10, 8, 10, 12, 3, 6, 10, 5, 7, 11, 9,
    10, 12, 8, 10, 12, 10, 11, 12, 12, 12, 13, 2, 5, 10, 5, 7,
    11, 9, 10, 12, 5, 7, 11, 7, 9, 11, 10, 11, 13, 9, 10, 12,
    10, 11, 13, 12, 12, 13, 7, 9, 12, 8, 10, 12, 11, 12, 14, 9,
    10, 12, 10, 11, 13, 12, 12, 14, 11, 12, 13, 12, 12, 13, 13, 13,
    14, 11, 12, 13, 11, 12, 13, 12, 13, 14, 11, 12, 13, 12, 13, 14,
    13, 13, 14, 12, 13, 14, 13, 13, 14, 13, 13, 13,
            ],
            [
    0, 4, 14, 2, 8, 16, 13, 16, 16, 3, 8, 16, 7, 11, 16, 14,
    16, 16, 12, 14, 16, 13, 15, 16, 16, 16, 16, 1, 7, 14, 6, 10,
    16, 13, 16, 16, 6, 10, 15, 10, 12, 16, 15, 16, 16, 14, 16, 16,
    14, 16, 16, 16, 16, 16, 10, 12, 15, 12, 14, 16, 16, 16, 16, 12,
    14, 16, 13, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
            ],
        ],
        esc: [
    1, 2, 3, 4, 6, 6, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11,
    11, 12, 12, 12, 12, 13, 13, 13, 12, 12, 12, 13, 14, 14, 14, 14,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 5, 4, 6, 3, 6, 6, 7, 5, 8, 7, 9, 7, 9, 8, 9,
    13, 15, 13, 14, 13, 14, 12, 12, 4, 9, 6, 9, 7, 9, 8, 9,
    8, 11, 9, 11, 9, 11, 10, 10, 14, 15, 14, 14, 13, 14, 13, 12,
    10, 15, 10, 13, 12, 14, 11, 12, 12, 15, 12, 13, 13, 14, 12, 12,
    15, 15, 14, 15, 14, 15, 13, 13, 4, 8, 7, 9, 6, 8, 8, 8,
    8, 11, 9, 11, 8, 10, 10, 10, 14, 15, 13, 14, 13, 14, 13, 12,
    7, 11, 9, 11, 9, 11, 10, 10, 9, 13, 10, 12, 10, 12, 11, 11,
    14, 15, 14, 15, 14, 14, 13, 13, 12, 15, 12, 14, 13, 14, 12, 12,
    13, 15, 12, 14, 13, 15, 13, 12, 15, 15, 14, 15, 14, 15, 13, 13,
    10, 14, 11, 13, 9, 12, 11, 11, 12, 15, 12, 14, 11, 13, 12, 12,
    15, 15, 14, 15, 13, 15, 13, 12, 12, 15, 13, 14, 11, 13, 12, 12,
    13, 15, 13, 15, 12, 14, 12, 12, 15, 15, 14, 15, 14, 15, 13, 13,
    14, 15, 14, 15, 14, 15, 13, 13, 15, 15, 14, 15, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 13, 12, 3, 8, 6, 8, 6, 8, 8, 8,
    7, 11, 9, 11, 9, 10, 10, 10, 14, 15, 14, 14, 13, 14, 13, 12,
    6, 11, 7, 10, 8, 10, 9, 10, 9, 12, 10, 12, 10, 12, 10, 11,
    15, 15, 14, 15, 14, 15, 13, 13, 10, 15, 10, 13, 12, 14, 11, 12,
    13, 15, 12, 14, 13, 15, 12, 12, 15, 15, 14, 15, 15, 15, 13, 13,
    6, 10, 8, 10, 7, 10, 9, 10, 9, 12, 10, 12, 10, 11, 10, 11,
    15, 15, 14, 15, 14, 14, 13, 13, 8, 12, 10, 12, 9, 12, 10, 11,
    10, 13, 10, 13, 10, 12, 11, 11, 15, 15, 14, 15, 14, 15, 13, 13,
    12, 15, 12, 14, 13, 14, 12, 12, 13, 15, 12, 14, 13, 15, 12, 12,
    15, 15, 14, 15, 15, 15, 13, 13, 10, 15, 12, 14, 9, 12, 11, 11,
    12, 15, 13, 14, 11, 13, 12, 12, 15, 15, 15, 15, 14, 15, 13, 12,
    12, 15, 13, 15, 11, 13, 12, 12, 12, 15, 13, 15, 12, 14, 12, 12,
    15, 15, 15, 15, 14, 15, 13, 12, 14, 15, 14, 15, 14, 15, 13, 13,
    14, 15, 14, 15, 14, 15, 13, 12, 15, 15, 14, 15, 14, 15, 13, 12,
    7, 12, 9, 12, 9, 12, 10, 11, 10, 14, 11, 13, 11, 13, 12, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 8, 13, 10, 13, 10, 13, 11, 11,
    11, 15, 12, 14, 12, 14, 12, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    11, 15, 11, 14, 12, 15, 12, 12, 13, 15, 12, 15, 14, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 14, 13, 8, 13, 10, 13, 10, 12, 11, 11,
    11, 15, 12, 14, 11, 13, 12, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    10, 14, 11, 13, 11, 13, 12, 12, 11, 15, 12, 14, 12, 14, 12, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 12, 15, 12, 14, 13, 15, 12, 13,
    13, 15, 12, 15, 14, 15, 13, 13, 15, 15, 14, 15, 15, 15, 14, 13,
    11, 15, 12, 14, 10, 13, 11, 12, 13, 15, 14, 15, 12, 14, 12, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 12, 15, 13, 15, 12, 14, 12, 12,
    13, 15, 14, 15, 12, 14, 13, 12, 15, 15, 15, 15, 14, 15, 13, 13,
    14, 15, 14, 15, 14, 15, 13, 13, 14, 15, 14, 15, 14, 15, 13, 13,
    15, 15, 13, 15, 13, 15, 12, 12, 9, 14, 11, 13, 10, 13, 11, 12,
    12, 15, 12, 14, 12, 14, 12, 12, 15, 15, 15, 15, 15, 15, 14, 13,
    10, 14, 11, 14, 11, 14, 12, 12, 13, 15, 13, 15, 13, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 11, 15, 11, 14, 12, 14, 11, 12,
    13, 15, 12, 14, 13, 15, 12, 12, 15, 15, 14, 15, 15, 15, 13, 12,
    10, 14, 12, 14, 11, 13, 12, 12, 13, 15, 13, 15, 12, 14, 13, 12,
    15, 15, 15, 15, 15, 15, 14, 13, 11, 15, 12, 14, 12, 14, 12, 12,
    13, 15, 13, 15, 13, 15, 13, 13, 15, 15, 15, 15, 15, 15, 14, 13,
    11, 15, 12, 14, 12, 15, 12, 12, 13, 15, 12, 14, 13, 15, 12, 12,
    15, 15, 14, 15, 15, 15, 13, 12, 11, 15, 12, 14, 10, 13, 11, 11,
    13, 15, 13, 15, 12, 14, 12, 12, 15, 15, 15, 15, 14, 15, 13, 12,
    11, 15, 13, 14, 11, 14, 12, 12, 13, 15, 13, 15, 12, 14, 12, 12,
    15, 15, 15, 15, 14, 14, 13, 12, 12, 15, 12, 15, 12, 14, 11, 11,
    12, 15, 12, 14, 12, 14, 11, 11, 13, 15, 12, 13, 12, 13, 11, 10,
            ],
            [
    0, 7, 4, 9, 4, 9, 9, 11, 5, 10, 9, 12, 9, 12, 12, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 11, 7, 12, 9, 13, 11, 13,
    9, 14, 11, 14, 12, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 4, 11, 9, 13, 7, 12, 11, 13,
    9, 14, 12, 15, 11, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    9, 14, 11, 15, 11, 15, 13, 15, 11, 15, 13, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 1, 10, 6, 11, 6, 11, 10, 12,
    8, 12, 10, 14, 10, 14, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    6, 13, 8, 14, 10, 14, 12, 14, 10, 15, 12, 15, 13, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 13, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    5, 13, 10, 14, 8, 13, 12, 14, 10, 15, 13, 15, 12, 15, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 12, 15, 12, 15, 14, 15,
    10, 15, 13, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 12, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    6, 14, 10, 15, 10, 14, 13, 14, 11, 15, 13, 15, 13, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 9, 15, 11, 15, 12, 15, 14, 15,
    12, 15, 14, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 8, 15, 12, 15, 11, 15, 14, 15,
    12, 15, 15, 15, 13, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 13, 15, 13, 15, 15, 15, 12, 15, 14, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    12, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 8, 15, 12, 15, 12, 15, 14, 15,
    13, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 13, 15, 13, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 13, 15, 12, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 14, 15, 13, 15, 15, 15,
    14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 14, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 14, 15, 12, 15, 15, 15,
    15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15, 15, 15,
    14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
            ],
        ],
        l12: [
            [
    0, 3, 9, 3, 6, 10, 8, 9, 12, 3, 5, 10, 6, 7, 11, 9,
    10, 12, 7, 9, 11, 9, 10, 12, 11, 12, 12, 2, 5, 10, 4, 7,
    11, 8, 10, 12, 4, 7, 11, 6, 8, 11, 10, 10, 12, 8, 9, 12,
    10, 10, 12, 11, 11, 12, 6, 9, 12, 7, 9, 12, 9, 11, 13, 7,
    9, 12, 9, 10, 12, 10, 11, 13, 9, 11, 13, 10, 11, 13, 12, 12,
    12, 9, 11, 12, 10, 11, 13, 10, 11, 12, 9, 11, 12, 10, 11, 13,
    11, 11, 12, 10, 11, 12, 11, 11, 12, 11, 11, 11,
            ],
            [
    0, 5, 14, 3, 8, 15, 11, 14, 15, 2, 7, 15, 7, 10, 15, 13,
    15, 15, 10, 13, 15, 13, 15, 15, 15, 15, 15, 1, 7, 15, 6, 10,
    15, 12, 15, 15, 5, 10, 15, 9, 11, 15, 14, 14, 15, 10, 14, 15,
    14, 15, 15, 15, 15, 15, 8, 11, 15, 10, 13, 15, 13, 15, 15, 9,
    13, 15, 12, 13, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 15,
    15, 12, 15, 15, 14, 15, 15, 15, 15, 15, 13, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
            ],
        ],
        l3: [
            [
    0, 3, 9, 2, 6, 10, 8, 10, 12, 3, 6, 11, 5, 7, 11, 10,
    11, 13, 8, 10, 12, 10, 11, 13, 12, 12, 13, 2, 5, 10, 5, 7,
    11, 9, 11, 13, 5, 7, 11, 7, 9, 12, 10, 11, 13, 9, 10, 13,
    10, 11, 13, 12, 13, 13, 7, 9, 12, 8, 10, 13, 11, 12, 14, 8,
    10, 13, 9, 11, 13, 12, 12, 14, 11, 12, 14, 12, 12, 14, 13, 13,
    14, 10, 11, 13, 11, 12, 13, 12, 13, 14, 11, 12, 13, 12, 13, 14,
    13, 13, 14, 12, 13, 14, 13, 13, 14, 13, 13, 13,
            ],
            [
    0, 4, 14, 2, 8, 16, 13, 16, 16, 3, 8, 16, 7, 11, 16, 15,
    15, 16, 12, 15, 16, 13, 15, 16, 15, 16, 16, 1, 6, 16, 7, 10,
    16, 15, 16, 16, 6, 10, 16, 10, 13, 16, 16, 16, 16, 14, 16, 16,
    14, 16, 16, 16, 16, 16, 10, 11, 15, 12, 15, 16, 16, 16, 16, 12,
    13, 16, 13, 15, 16, 16, 16, 16, 16, 16, 16, 15, 16, 16, 16, 16,
    16, 16, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 15,
            ],
        ],
        esc: [
    1, 2, 3, 4, 6, 6, 7, 7, 8, 9, 9, 9, 10, 10, 10, 11,
    11, 12, 12, 12, 13, 13, 13, 13, 13, 12, 13, 14, 14, 15, 15, 14,
        ],
    },
    CoeffLens {
        l0: [
            [
    0, 6, 4, 8, 4, 7, 7, 8, 6, 9, 8, 10, 7, 10, 9, 10,
    14, 15, 14, 15, 13, 15, 13, 14, 4, 10, 6, 10, 7, 10, 9, 10,
    7, 12, 9, 12, 9, 12, 10, 11, 14, 15, 14, 15, 14, 15, 14, 14,
    10, 15, 10, 14, 12, 14, 12, 13, 12, 15, 12, 14, 13, 15, 13, 14,
    15, 15, 15, 15, 15, 15, 14, 14, 4, 9, 7, 10, 6, 9, 9, 10,
    7, 11, 9, 12, 9, 11, 10, 11, 14, 15, 14, 15, 14, 15, 14, 14,
    7, 12, 9, 12, 9, 12, 10, 11, 9, 13, 10, 13, 10, 13, 11, 12,
    15, 15, 14, 15, 14, 15, 14, 14, 12, 15, 12, 15, 13, 15, 12, 13,
    13, 15, 13, 15, 14, 15, 13, 14, 15, 15, 15, 15, 15, 15, 14, 15,
    10, 15, 12, 14, 10, 13, 11, 12, 11, 15, 13, 15, 11, 14, 13, 13,
    15, 15, 15, 15, 14, 15, 14, 14, 11, 15, 13, 15, 12, 14, 12, 13,
    13, 15, 14, 15, 12, 14, 13, 13, 15, 15, 15, 15, 15, 15, 14, 14,
    14, 15, 14, 15, 14, 15, 14, 14, 15, 15, 15, 15, 15, 15, 14, 14,
    15, 15, 15, 15, 15, 15, 14, 14, 2, 9, 6, 9, 6, 9, 8, 9,
    7, 11, 9, 11, 9, 11, 10, 11, 14, 15, 14, 15, 14, 15, 14, 14,
    5, 11, 7, 11, 8, 11, 9, 11, 9, 13, 10, 12, 10, 13, 11, 12,
    15, 15, 15, 15, 14, 15, 14, 14, 10, 15, 10, 14, 12, 15, 12, 13,
    12, 15, 12, 15, 13, 15, 13, 14, 15, 15, 15, 15, 15, 15, 15, 14,
    5, 11, 8, 11, 7, 11, 9, 11, 8, 13, 10, 13, 9, 12, 11, 12,
    15, 15, 15, 15, 14, 15, 14, 14, 7, 12, 9, 13, 9, 12, 11, 12,
    9, 13, 10, 13, 10, 13, 11, 12, 14, 15, 14, 15, 14, 15, 14, 14,
    12, 15, 12, 15, 13, 15, 13, 14, 12, 15, 11, 15, 13, 15, 13, 14,
    15, 15, 14, 15, 15, 15, 14, 14, 10, 15, 12, 14, 9, 13, 11, 12,
    12, 15, 13, 15, 11, 14, 12, 13, 15, 15, 15, 15, 14, 15, 14, 14,
    11, 15, 13, 15, 11, 14, 12, 13, 12, 15, 13, 15, 11, 14, 13, 13,
    15, 15, 15, 15, 14, 15, 14, 14, 14, 15, 14, 15, 14, 15, 14, 14,
    14, 15, 14, 15, 14, 15, 13, 14, 15, 15, 15, 15, 14, 15, 14, 14,
    6, 12, 9, 12, 8, 12, 10, 11, 10, 14, 11, 13, 11, 13, 12, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 8, 14, 9, 13, 10, 13, 11, 12,
    11, 15, 12, 14, 12, 14, 12, 13, 15, 15, 15, 15, 15, 15, 15, 15,
    10, 15, 10, 14, 12, 15, 12, 13, 13, 15, 12, 15, 14, 15, 13, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 8, 13, 10, 13, 9, 13, 11, 12,
    11, 15, 12, 14, 11, 14, 12, 13, 15, 15, 15, 15, 15, 15, 15, 15,
    9, 14, 11, 14, 11, 14, 12, 13, 11, 15, 12, 14, 12, 14, 12, 13,
    15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 12, 15, 13, 15, 13, 14,
    12, 15, 11, 15, 13, 15, 13, 14, 15, 15, 13, 15, 15, 15, 14, 15,
    10, 15, 12, 15, 10, 14, 12, 13, 13, 15, 13, 15, 12, 14, 13, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 11, 15, 13, 15, 12, 15, 13, 13,
    12, 15, 13, 15, 11, 14, 13, 14, 15, 15, 15, 15, 14, 15, 14, 14,
    14, 15, 15, 15, 14, 15, 14, 14, 13, 15, 14, 15, 14, 15, 13, 14,
    14, 15, 13, 15, 14, 15, 13, 14, 8, 14, 11, 14, 10, 14, 12, 13,
    12, 15, 12, 15, 12, 14, 13, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    9, 15, 11, 14, 11, 14, 12, 13, 13, 15, 13, 15, 13, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 14, 14, 10, 15, 10, 14, 12, 15, 12, 13,
    13, 15, 12, 15, 14, 15, 13, 13, 15, 15, 15, 15, 15, 15, 14, 14,
    9, 15, 12, 14, 11, 14, 12, 13, 12, 15, 13, 15, 12, 15, 13, 13,
    15, 15, 15, 15, 15, 15, 14, 14, 10, 15, 12, 15, 11, 15, 12, 13,
    12, 15, 13, 15, 13, 15, 13, 13, 15, 15, 15, 15, 15, 15, 15, 14,
    11, 15, 11, 15, 12, 15, 12, 13, 12, 15, 11, 15, 13, 15, 13, 13,
    15, 15, 14, 15, 15, 15, 14, 13, 10, 15, 12, 15, 10, 14, 11, 12,
    13, 15, 14, 15, 12, 14, 12, 13, 15, 15, 15, 15, 15, 15, 14, 14,
    11, 15, 12, 15, 11, 14, 12, 13, 12, 15, 13, 15, 12, 15, 12, 13,
    15, 15, 15, 15, 14, 15, 14, 13, 12, 15, 12, 15, 13, 15, 12, 13,
    12, 15, 12, 15, 12, 15, 12, 12, 13, 15, 12, 13, 13, 14, 12, 12,
            ],
            [
    0, 7, 5, 10, 4, 10, 9, 12, 6, 11, 10, 13, 10, 13, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 4, 12, 7, 13, 10, 14, 12, 14,
    9, 14, 12, 14, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 4, 12, 10, 14, 7, 13, 12, 14,
    9, 14, 13, 14, 12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    9, 14, 12, 14, 12, 14, 14, 14, 11, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    12, 14, 14, 14, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 1, 11, 7, 12, 6, 12, 11, 13,
    7, 12, 11, 14, 11, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    5, 13, 9, 14, 10, 14, 13, 14, 10, 14, 12, 14, 13, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 13, 14, 13, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    5, 14, 11, 14, 8, 14, 13, 14, 10, 14, 14, 14, 13, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 9, 14, 12, 14, 13, 14, 14, 14,
    10, 14, 14, 14, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 12, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    5, 14, 10, 14, 9, 14, 13, 14, 10, 14, 13, 14, 12, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 8, 14, 11, 14, 12, 14, 14, 14,
    12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    12, 14, 12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 7, 14, 12, 14, 10, 14, 14, 14,
    12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    10, 14, 14, 14, 13, 14, 14, 14, 11, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    11, 14, 14, 14, 11, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 7, 14, 12, 14, 11, 14, 14, 14,
    12, 14, 14, 14, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    10, 14, 12, 14, 13, 14, 14, 14, 13, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 12, 14, 12, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    9, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 11, 14, 14, 14, 13, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 11, 14, 14, 14, 12, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    12, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 14,
            ],
        ],
        l12: [
            [
    0, 4, 11, 3, 7, 12, 9, 11, 14, 3, 7, 12, 6, 8, 13, 11,
    12, 14, 9, 10, 13, 11, 12, 14, 13, 14, 15, 1, 6, 12, 5, 8,
    13, 9, 11, 14, 5, 8, 13, 7, 9, 14, 11, 12, 14, 9, 11, 14,
    11, 12, 14, 13, 14, 15, 6, 9, 13, 8, 10, 14, 10, 12, 15, 8,
    10, 14, 9, 11, 15, 11, 12, 15, 10, 12, 15, 12, 12, 15, 14, 13,
    15, 10, 11, 14, 11, 12, 14, 11, 13, 15, 10, 12, 14, 11, 12, 15,
    12, 13, 15, 11, 13, 15, 12, 13, 14, 13, 13, 14,
            ],
            [
    0, 5, 14, 3, 7, 15, 11, 13, 15, 2, 8, 15, 7, 10, 15, 15,
    15, 15, 11, 13, 15, 14, 15, 15, 15, 15, 15, 1, 7, 13, 6, 9,
    15, 12, 14, 15, 5, 10, 15, 9, 11, 15, 14, 14, 15, 11, 14, 15,
    15, 15, 15, 15, 15, 15, 8, 10, 15, 11, 13, 15, 15, 15, 15, 9,
    11, 15, 13, 13, 15, 14, 14, 15, 12, 15, 15, 15, 15, 15, 15, 15,
    15, 14, 14, 15, 14, 15, 15, 15, 15, 15, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
            ],
        ],
        l3: [
            [
    0, 4, 12, 3, 6, 12, 10, 12, 15, 3, 6, 12, 6, 8, 13, 11,
    13, 15, 9, 11, 14, 10, 12, 15, 14, 14, 15, 1, 5, 11, 5, 8,
    13, 11, 13, 15, 5, 8, 13, 8, 9, 14, 12, 13, 15, 10, 12, 14,
    11, 12, 15, 14, 14, 15, 7, 9, 12, 9, 11, 14, 13, 14, 15, 9,
    11, 14, 11, 12, 15, 13, 14, 15, 12, 14, 15, 13, 14, 15, 15, 15,
    15, 12, 13, 14, 13, 14, 15, 15, 15, 15, 12, 13, 15, 13, 14, 15,
    15, 15, 15, 14, 14, 15, 15, 15, 15, 15, 15, 15,
            ],
            [
    0, 4, 14, 3, 8, 14, 15, 15, 15, 2, 9, 15, 7, 10, 15, 15,
    15, 15, 11, 15, 15, 15, 12, 15, 15, 15, 15, 1, 6, 15, 7, 11,
    15, 15, 15, 15, 6, 10, 15, 9, 12, 15, 15, 15, 15, 12, 15, 15,
    15, 15, 15, 15, 15, 15, 11, 11, 15, 15, 15, 15, 15, 15, 15, 12,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 14,
            ],
        ],
        esc: [
    1, 2, 3, 4, 5, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12, 14,
    14, 15, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14, 15, 15, 14,
        ],
    },
];


// ============================================================================
// libavcodec/rv60dec.c — VLC construction
// ============================================================================

/// `CoeffVLCs` (rv60dec.c): the five VLC tables of one coefficient set.
pub struct CoeffVlcs {
    pub l0: [VlcTable; 2],
    pub l12: [VlcTable; 2],
    pub l3: [VlcTable; 2],
    pub esc: VlcTable,
}

/// The static VLC tables (`cbp8_vlc`, `cbp16_vlc`, `intra_coeff_vlc`,
/// `inter_coeff_vlc`), built once.
pub struct StaticVlcs {
    pub cbp8: [[VlcTable; 4]; 7],
    pub cbp16: [[[VlcTable; 4]; 4]; 7],
    pub intra: [CoeffVlcs; 5],
    pub inter: [CoeffVlcs; 7],
}

static STATIC_VLCS: OnceLock<StaticVlcs> = OnceLock::new();

/// `rv60_init_static_data` — the process-wide VLC tables.
#[must_use]
pub fn static_vlcs() -> &'static StaticVlcs {
    STATIC_VLCS.get_or_init(|| {
        let cbp8 = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                gen_vlc(&RV60_CBP8_LENS[i * 4 * 64 + j * 64..i * 4 * 64 + j * 64 + 64])
            })
        });
        // cbp16_vlc[i][0][j] aliases cbp8_vlc[i][j] (C pointer copy);
        // cbp16_vlc[i][j + 1][k] = gen_vlc(rv60_cbp16_lens[i][j][k]).
        let cbp16 = std::array::from_fn(|i| {
            let mut row: [[VlcTable; 4]; 4] = std::array::from_fn(|j| {
                std::array::from_fn(|k| cbp8[i][j].clone())
            });
            for j in 0..3 {
                for k in 0..4 {
                    row[j + 1][k] = gen_vlc(
                        &RV60_CBP16_LENS[i * 3 * 4 * 64 + j * 4 * 64 + k * 64
                            ..i * 3 * 4 * 64 + j * 4 * 64 + k * 64 + 64],
                    );
                }
            }
            row
        });
        let intra = std::array::from_fn(|i| build_coeff_vlc(&RV60_INTRA_LENS[i]));
        let inter = std::array::from_fn(|i| build_coeff_vlc(&RV60_INTER_LENS[i]));
        StaticVlcs {
            cbp8,
            cbp16,
            intra,
            inter,
        }
    })
}

/// `gen_vlc` (rv60dec.c) — 32-bit canonical-code VLC builder.
///
/// The C version packs the tables into the shared `table_data` pool; this
/// returns an owned `VlcTable` (decode results are identical).
pub fn gen_vlc(bits: &[u8]) -> VlcTable {
    let size = bits.len();
    let mut counts = [0u32; 17];
    let mut codes = [0u32; 18];
    let mut cw = vec![0u32; size];

    for &b in bits {
        counts[b as usize] += 1;
    }

    codes[0] = 0;
    counts[0] = 0;
    for i in 0..17 {
        codes[i + 1] = (codes[i] + counts[i]) << 1;
    }

    for i in 0..size {
        cw[i] = codes[bits[i] as usize];
        codes[bits[i] as usize] += 1;
    }

    ff_vlc_init_sparse_flags(
        9,
        size,
        VlcData::U8(bits),
        1,
        VlcData::U32(&cw),
        1,
        None,
        0,
        0,
    )
    .unwrap_or_else(|e| panic!("gen_vlc: VLC init failed: {e}"))
}

/// `build_coeff_vlc` (rv60dec.c) — one `CoeffVLCs` from a `CoeffLens`.
pub fn build_coeff_vlc(lens: &CoeffLens) -> CoeffVlcs {
    let l0 = std::array::from_fn(|j| gen_vlc(&lens.l0[j]));
    let l12 = std::array::from_fn(|j| gen_vlc(&lens.l12[j]));
    let l3 = std::array::from_fn(|j| gen_vlc(&lens.l3[j]));
    let esc = gen_vlc(&lens.esc);
    CoeffVlcs { l0, l12, l3, esc }
}

// ============================================================================
// libavcodec/rv60dec.c — structs
// ============================================================================

/// `Slice` (rv60dec.c).  `data` is a byte offset into the packet.
#[derive(Clone, Copy, Default)]
pub struct Slice {
    pub sign: i32,
    pub size: i32,
    pub data: usize,
    pub data_size: i32,
}

/// `ThreadContext` (rv60dec.c).  `avg_data[3]` / `avg_linesize[3]` are the
/// fixed views into `avg_buffer` that `decode_slice` sets up in C.
pub struct ThreadContext {
    pub cu_split_pos: usize,
    pub cu_split: [u8; 1 + 4 + 16 + 64],
    pub coded_blk: [u8; 64],
    pub avg_buffer: [u8; 64 * 64 + 32 * 32 * 2],
}

impl Default for ThreadContext {
    fn default() -> Self {
        Self {
            cu_split_pos: 0,
            cu_split: [0; 1 + 4 + 16 + 64],
            coded_blk: [0; 64],
            avg_buffer: [0; 64 * 64 + 32 * 32 * 2],
        }
    }
}

impl ThreadContext {
    /// `thread.avg_data[0..3]` views (decode_slice).
    fn avg_data(&mut self) -> [&mut [u8]; 3] {
        let (a0, rest) = self.avg_buffer.split_at_mut(64 * 64);
        let (a1, a2) = rest.split_at_mut(32 * 32);
        [a0, a1, a2]
    }
    /// `thread.avg_linesize[3]` (decode_slice).
    const AVG_LINESIZE: [i32; 3] = [64, 32, 32];
}

/// `MV` (rv60dec.c).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

/// `MVInfo` (rv60dec.c).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct MvInfo {
    pub mvref: i32,
    pub f_mv: Mv,
    pub b_mv: Mv,
}

/// `BlockInfo` (rv60dec.c).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct BlockInfo {
    pub imode: i32,
    pub mv: MvInfo,
}

/// `PUInfo` (rv60dec.c).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct PuInfo {
    pub cu_type: i32,
    pub pu_type: i32,
}

/// `IntraPredContext` (rv60dec.c).
#[derive(Clone, Copy)]
pub struct IntraPredContext {
    pub t: [u8; 129],
    pub l: [u8; 129],
    pub has_t: i32,
    pub has_tr: i32,
    pub has_l: i32,
    pub has_ld: i32,
}

impl Default for IntraPredContext {
    fn default() -> Self {
        Self {
            t: [0; 129],
            l: [0; 129],
            has_t: 0,
            has_tr: 0,
            has_l: 0,
            has_ld: 0,
        }
    }
}

/// `CUContext` (rv60dec.c).
pub struct CuContext {
    pub xpos: i32,
    pub ypos: i32,
    pub pu_pos: usize,
    pub blk_pos: usize,
    pub cu_type: i32,
    pub pu_type: i32,
    pub imode: [i32; 4],
    pub imode_param: [i32; 4],
    pub mv: [MvInfo; 4],
    pub ipred: IntraPredContext,
}

impl Default for CuContext {
    fn default() -> Self {
        Self {
            xpos: 0,
            ypos: 0,
            pu_pos: 0,
            blk_pos: 0,
            cu_type: 0,
            pu_type: 0,
            imode: [0; 4],
            imode_param: [0; 4],
            mv: [MvInfo::default(); 4],
            ipred: IntraPredContext::default(),
        }
    }
}

/// `Dimensions` (rv60dec.c).
#[derive(Clone, Copy, Default)]
pub struct Dimensions {
    pub w: i32,
    pub h: i32,
}

/// `unique_list_intramode` (rv60dec.c MK_UNIQUELIST).
#[derive(Clone, Copy)]
pub struct UniqueListIntraMode {
    pub list: [i32; 3],
    pub size: usize,
}

impl UniqueListIntraMode {
    /// `unique_list_intramode_init`.
    pub fn init(&mut self) {
        self.list = [0; 3];
        self.size = 0;
    }
    /// `unique_list_intramode_add`.
    pub fn add(&mut self, cand: i32) {
        if self.size == 3 {
            return;
        }
        for i in 0..self.size {
            if self.list[i] == cand {
                return;
            }
        }
        self.list[self.size] = cand;
        self.size += 1;
    }
}

/// `unique_list_mvinfo` (rv60dec.c MK_UNIQUELIST).
#[derive(Clone, Copy)]
pub struct UniqueListMvInfo {
    pub list: [MvInfo; 4],
    pub size: usize,
}

impl UniqueListMvInfo {
    /// `unique_list_mvinfo_init`.
    pub fn init(&mut self) {
        self.list = [MvInfo::default(); 4];
        self.size = 0;
    }
    /// `unique_list_mvinfo_add`.
    pub fn add(&mut self, cand: MvInfo) {
        if self.size == 4 {
            return;
        }
        for i in 0..self.size {
            if self.list[i] == cand {
                return;
            }
        }
        self.list[self.size] = cand;
        self.size += 1;
    }
}

/// The module-local frame model (see the module docs).  `data` holds the
/// three planes; `linesize` the byte strides; `width`/`height` the visible
/// dimensions; `pict_type`/`flags`/`pts` mirror the C `AVFrame` fields the
/// decoder touches.
#[derive(Clone)]
pub struct Frame {
    pub data: [Vec<u8>; 3],
    pub linesize: [i32; 3],
    pub width: i32,
    pub height: i32,
    pub pict_type: i32,
    pub flags: i32,
    pub pts: i64,
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            data: [Vec::new(), Vec::new(), Vec::new()],
            linesize: [0; 3],
            width: 0,
            height: 0,
            pict_type: 0,
            flags: 0,
            pts: AV_NOPTS_VALUE,
        }
    }
}

impl Frame {
    /// `AVFrame` with `data[0] != NULL`?
    #[must_use]
    pub fn is_allocated(&self) -> bool {
        !self.data[0].is_empty()
    }
    /// `av_frame_unref`.
    pub fn unref(&mut self) {
        *self = Self::default();
    }
    /// `ff_get_buffer` (YUV420P, buffers sized to the aligned dimensions
    /// the decoder writes).  Sets `pts` from the current packet, like
    /// `ff_decode_frame_props` does inside `ff_get_buffer`.
    pub fn alloc(&mut self, width: i32, height: i32, pts: i64) -> Result<(), i32> {
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let aw = ffalign(width, 16);
        let ah = ffalign(height, 16);
        let cw = aw / 2;
        let ch = ah / 2;
        self.linesize = [aw, cw, cw];
        self.data[0] = vec![0u8; aw as usize * ah as usize];
        self.data[1] = vec![0u8; cw as usize * ch as usize];
        self.data[2] = vec![0u8; cw as usize * ch as usize];
        self.width = width;
        self.height = height;
        self.pts = pts;
        Ok(())
    }
    /// Convert to the crate's `AVFrame` (copies the planes).
    #[must_use]
    pub fn to_avframe(&self) -> AVFrame {
        let mut out = AVFrame::new();
        out.format = AV_PIX_FMT_YUV420P;
        out.width = self.width;
        out.height = self.height;
        out.pict_type = self.pict_type;
        out.flags = self.flags;
        out.pts = self.pts;
        for i in 0..3 {
            out.linesize[i] = self.linesize[i];
            out.buf[i] = Some(AVBuffer::from_bytes(&self.data[i]));
            out.data_offset[i] = 0;
        }
        out
    }
}

/// `RV60Context` (rv60dec.c).  The three `AVFrame *last_frame[3]` are
/// owned by [`Rv60Decoder`] and passed in as a `&[Frame; 3]`.
pub struct Rv60Context {
    /// `avctx->width` / `avctx->height` (set by `ff_set_dimensions` inside
    /// `update_dimensions_clear_info`; the dimension-change branch unrefs
    /// the reference frames).
    pub width: i32,
    pub height: i32,
    pub pict_type: i32,
    pub qp: i32,
    pub osvquant: i32,
    pub ts: i32,
    pub two_f_refs: i32,
    pub qp_off_type: i32,
    pub deblock: i32,
    pub deblock_chroma: i32,
    pub awidth: i32,
    pub aheight: i32,
    pub cu_width: i32,
    pub cu_height: i32,
    pub slice: Vec<Slice>,
    pub pu_stride: i32,
    pub pu_info: Vec<PuInfo>,
    pub blk_stride: i32,
    pub blk_info: Vec<BlockInfo>,
    pub dblk_stride: i32,
    pub left_str: Vec<u8>,
    pub top_str: Vec<u8>,
    pub ref_pts: [u64; 2],
    pub ts_scale: u64,
    pub ref_ts: [u32; 2],
}

impl Default for Rv60Context {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            pict_type: 0,
            qp: 0,
            osvquant: 0,
            ts: 0,
            two_f_refs: 0,
            qp_off_type: 0,
            deblock: 0,
            deblock_chroma: 0,
            awidth: 0,
            aheight: 0,
            cu_width: 0,
            cu_height: 0,
            slice: Vec::new(),
            pu_stride: 0,
            pu_info: Vec::new(),
            blk_stride: 0,
            blk_info: Vec::new(),
            dblk_stride: 0,
            left_str: Vec::new(),
            top_str: Vec::new(),
            ref_pts: [0; 2],
            ts_scale: 0,
            ref_ts: [0; 2],
        }
    }
}

// ============================================================================
// libavcodec/rv60dec.c — progress_init (no-op, single-threaded)
// ============================================================================

/// `progress_init` (rv60dec.c).  The thread-progress objects only
/// synchronise FF_THREAD_SLICE workers; this port decodes single-threaded
/// (`active_thread_type == 0`), so the C `ff_thread_progress_await/report`
/// calls are never reached and the init is a no-op.
pub fn progress_init(_count: u32) -> i32 {
    0
}

// ============================================================================
// libavcodec/rv60dec.c — rv60_decode_init / update_dimensions_clear_info
// ============================================================================

impl Rv60Context {
    /// `rv60_decode_init` (the per-context part; the static VLC data is
    /// built lazily by [`static_vlcs`]).
    pub fn new() -> Self {
        let _ = static_vlcs();
        Self::default()
    }

    /// `update_dimensions_clear_info` (rv60dec.c).  `last_frame` is the C
    /// `s->last_frame[3]` array (owned by [`Rv60Decoder`]); the C function
    /// unrefs all three frames when the dimensions change.
    pub fn update_dimensions_clear_info(
        &mut self,
        width: i32,
        height: i32,
        last_frame: &mut [Frame; 3],
    ) -> i32 {
        if width != self.width || height != self.height {
            // av_log(..., "changing dimensions to %dx%d") — omitted.
            for f in last_frame.iter_mut() {
                f.unref();
            }
            // ff_set_dimensions -> av_image_check_size2(w, h, 0,
            // AV_PIX_FMT_NONE, ...): only the (int)w <= 0 / (int)h <= 0
            // tests can fire for header-derived dimensions (w >= 4,
            // h <= 8188), and they return AVERROR(EINVAL).
            if width <= 0 || height <= 0 {
                return AVERROR_EINVAL;
            }
            self.width = width;
            self.height = height;
        }

        self.awidth = ffalign(width, 16);
        self.aheight = ffalign(height, 16);

        self.cu_width = (width + 63) >> 6;
        self.cu_height = (height + 63) >> 6;

        self.pu_stride = self.cu_width << 3;
        self.blk_stride = self.cu_width << 4;

        self.slice
            .resize(self.cu_height as usize, Slice::default());
        self.pu_info.resize(
            (self.pu_stride * (self.cu_height << 3)) as usize,
            PuInfo::default(),
        );
        self.blk_info.resize(
            (self.blk_stride * (self.cu_height << 4)) as usize,
            BlockInfo::default(),
        );
        for p in &mut self.pu_info {
            *p = PuInfo::default();
        }
        for b in &mut self.blk_info {
            *b = BlockInfo::default();
        }

        for j in 0..(self.cu_height << 4) {
            for i in 0..(self.cu_width << 4) {
                self.blk_info[(j * self.blk_stride + i) as usize]
                    .mv
                    .mvref = MVREF_NONE;
            }
        }

        if self.deblock != 0 {
            self.dblk_stride = self.awidth >> 2;
            let size = (self.dblk_stride * (self.aheight >> 2)) as usize;
            self.top_str = vec![0u8; size];
            self.left_str = vec![0u8; size];
        }

        0
    }
}

// ============================================================================
// libavcodec/rv60dec.c — read_code012 / read_frame_header / read_slice_sizes
// ============================================================================

/// `read_code012` (rv60dec.c).
pub fn read_code012(gb: &mut GetBitContext) -> i32 {
    if gb.get_bits1() == 0 {
        return 0;
    }
    gb.get_bits1() as i32 + 1
}

impl Rv60Context {
    /// `read_frame_header` (rv60dec.c).
    pub fn read_frame_header(
        &mut self,
        gb: &mut GetBitContext,
        width: &mut i32,
        height: &mut i32,
    ) -> i32 {
        if gb.get_bits(2) != 3 {
            return AVERROR_INVALIDDATA;
        }

        gb.skip_bits(2);
        gb.skip_bits(4);

        self.pict_type = FRAME_TYPES[gb.get_bits(2) as usize];
        if self.pict_type == AV_PICTURE_TYPE_NONE {
            return AVERROR_INVALIDDATA;
        }

        self.qp = gb.get_bits(6) as i32;
        gb.skip_bits1();
        gb.skip_bits(2);
        self.osvquant = gb.get_bits(2) as i32;
        gb.skip_bits1();
        gb.skip_bits(2);
        self.ts = gb.get_bits(24) as i32;
        *width = (gb.get_bits(11) + 1) as i32 * 4;
        *height = gb.get_bits(11) as i32 * 4;
        gb.skip_bits1();
        if self.pict_type == AV_PICTURE_TYPE_I {
            self.two_f_refs = 0;
        } else {
            if gb.get_bits1() != 0 {
                gb.skip_bits(3);
            }
            self.two_f_refs = gb.get_bits1() as i32;
        }
        read_code012(gb);
        read_code012(gb);
        self.qp_off_type = read_code012(gb);
        self.deblock = gb.get_bits1() as i32;
        // C: `s->deblock_chroma = s->deblock && !get_bits1(gb);` — the
        // `&&` short-circuits, so the bit is NOT consumed when deblock==0.
        self.deblock_chroma = if self.deblock != 0 {
            1 - gb.get_bits1() as i32
        } else {
            0
        };

        if gb.get_bits1() != 0 {
            let count = gb.get_bits(2);
            if count != 0 {
                gb.skip_bits(2);
                for i in 0..count {
                    for _j in 0..(2 << i) {
                        gb.skip_bits(8);
                    }
                }
            }
        }

        0
    }

    /// `read_slice_sizes` (rv60dec.c).
    pub fn read_slice_sizes(&mut self, gb: &mut GetBitContext) -> i32 {
        let nbits = gb.get_bits(5) as i32 + 1;

        for i in 0..self.cu_height as usize {
            self.slice[i].sign = gb.get_bits1() as i32;
        }

        let mut last_size = gb.get_bits_long(nbits) as i64;
        self.slice[0].size = last_size as i32;

        if last_size < 0 || last_size > i32::MAX as i64 {
            return AVERROR_INVALIDDATA;
        }

        for i in 1..self.cu_height as usize {
            let diff = gb.get_bits_long(nbits) as i32 as i64;
            if self.slice[i].sign != 0 {
                last_size += diff;
            } else {
                last_size -= diff;
            }
            if last_size <= 0 || last_size > i32::MAX as i64 {
                return AVERROR_INVALIDDATA;
            }
            self.slice[i].size = last_size as i32;
        }

        gb.align_get_bits();
        0
    }
}

/// `read_intra_mode` (rv60dec.c).
pub fn read_intra_mode(gb: &mut GetBitContext, param: &mut i32) -> i32 {
    if gb.get_bits1() != 0 {
        *param = read_code012(gb);
        return INTRAMODE_INDEX;
    }
    *param = gb.get_bits(5) as i32;
    INTRAMODE_MODE
}

// ============================================================================
// libavcodec/rv60dec.c — has_top_block / has_left_block / ...
// ============================================================================

/// `has_top_block` (rv60dec.c).
pub fn has_top_block(s: &Rv60Context, xpos: i32, ypos: i32, dx: i32, dy: i32, size: i32) -> i32 {
    (ypos + dy != 0 && xpos + dx + size <= s.awidth) as i32
}

/// `has_left_block` (rv60dec.c).
pub fn has_left_block(s: &Rv60Context, xpos: i32, ypos: i32, dx: i32, dy: i32, size: i32) -> i32 {
    (xpos + dx != 0 && ypos + dy + size <= s.aheight) as i32
}

/// `has_top_right_block` (rv60dec.c).
pub fn has_top_right_block(s: &Rv60Context, xpos: i32, ypos: i32, dx: i32, dy: i32, size: i32) -> i32 {
    if has_top_block(s, xpos, ypos, dx, dy, size * 2) != 0 {
        let cxpos = ((xpos + dx) & 63) >> ff_log2(size);
        let cypos = ((ypos + dy) & 63) >> ff_log2(size);
        return (RV60_AVAIL_MASK[cxpos as usize] as i32 & cypos == 0) as i32;
    }
    0
}

/// `has_left_down_block` (rv60dec.c).
pub fn has_left_down_block(s: &Rv60Context, xpos: i32, ypos: i32, dx: i32, dy: i32, size: i32) -> i32 {
    if has_left_block(s, xpos, ypos, dx, dy, size * 2) != 0 {
        let cxpos = (!(xpos + dx) & 63) >> ff_log2(size);
        let cypos = (!(ypos + dy) & 63) >> ff_log2(size);
        return (RV60_AVAIL_MASK[cxpos as usize] as i32 & cypos != 0) as i32;
    }
    0
}

// ============================================================================
// libavcodec/rv60dec.c — ipred_init / populate_ipred
// ============================================================================

/// `ipred_init` (rv60dec.c).
pub fn ipred_init(i: &mut IntraPredContext) {
    i.t = [0x80; 129];
    i.l = [0x80; 129];
    i.has_t = 0;
    i.has_tr = 0;
    i.has_l = 0;
    i.has_ld = 0;
}

/// `populate_ipred` (rv60dec.c).  `src` is the whole plane; `base` is the
/// byte offset of the block origin (the C `src` pointer arithmetic).
pub fn populate_ipred(
    s: &Rv60Context,
    cu: &mut CuContext,
    src: &[u8],
    stride: i32,
    xoff: i32,
    yoff: i32,
    size: i32,
    is_luma: bool,
) {
    let base = if is_luma {
        (cu.ypos + yoff) * stride + cu.xpos + xoff
    } else {
        (cu.ypos >> 1) * stride + (cu.xpos >> 1)
    };
    let stride = stride as usize;
    let base = base as usize;
    let size = size as usize;

    ipred_init(&mut cu.ipred);

    if cu.ypos + yoff > 0 {
        cu.ipred.has_t = 1;

        cu.ipred.t[1..1 + size].copy_from_slice(&src[base - stride..base - stride + size]);

        if (is_luma
            && has_top_right_block(s, cu.xpos, cu.ypos, xoff, yoff, size as i32) != 0)
            || (!is_luma
                && has_top_right_block(s, cu.xpos, cu.ypos, 0, 0, (size as i32) << 1) != 0)
        {
            cu.ipred.has_tr = 1;
            cu.ipred.t[size + 1..size + 1 + size]
                .copy_from_slice(&src[base - stride + size..base - stride + size + size]);
        } else {
            let v = cu.ipred.t[size];
            cu.ipred.t[size + 1..size + 1 + size].fill(v);
        }

        if cu.xpos + xoff > 0 {
            cu.ipred.t[0] = src[base - stride - 1];
        }
    }

    if cu.xpos + xoff > 0 {
        cu.ipred.has_l = 1;

        for y in 0..size {
            cu.ipred.l[y + 1] = src[base + y * stride - 1];
        }

        if (is_luma
            && has_left_down_block(s, cu.xpos, cu.ypos, xoff, yoff, size as i32) != 0)
            || (!is_luma
                && has_left_down_block(s, cu.xpos, cu.ypos, 0, 0, (size as i32) << 1) != 0)
        {
            cu.ipred.has_ld = 1;
            for y in size..size * 2 {
                cu.ipred.l[y + 1] = src[base + y * stride - 1];
            }
        } else {
            let v = cu.ipred.l[size];
            cu.ipred.l[size + 1..size + 1 + size].fill(v);
        }

        if cu.ypos + yoff > 0 {
            cu.ipred.l[0] = src[base - stride - 1];
        }
    }
}

// ============================================================================
// libavcodec/rv60dec.c — pred_plane / pred_dc / filter_weak / filter_bilin32
// ============================================================================

/// `pred_plane` (rv60dec.c).
pub fn pred_plane(p: &IntraPredContext, dst: &mut [u8], stride: i32, size: i32) {
    let size = size as usize;
    let stride = stride as usize;
    let lastl = p.l[size + 1] as i32;
    let lastt = p.t[size + 1] as i32;
    let mut tmp1 = [0i32; 64];
    let mut tmp2 = [0i32; 64];
    let mut top_ref = [0i32; 64];
    let mut left_ref = [0i32; 64];

    for i in 0..size {
        tmp1[i] = lastl - p.t[i + 1] as i32;
        tmp2[i] = lastt - p.l[i + 1] as i32;
    }

    let shift = ff_log2(size as i32) + 1;
    for i in 0..size {
        top_ref[i] = (p.t[i + 1] as i32) << (shift - 1);
        left_ref[i] = (p.l[i + 1] as i32) << (shift - 1);
    }

    for y in 0..size {
        let add = tmp2[y];
        let mut sum = left_ref[y] + size as i32;
        for x in 0..size {
            let v = tmp1[x] + top_ref[x];
            sum += add;
            top_ref[x] = v;
            dst[y * stride + x] = ((sum + v) >> shift) as u8;
        }
    }
}

/// `pred_dc` (rv60dec.c).
pub fn pred_dc(p: &IntraPredContext, dst: &mut [u8], stride: i32, size: i32, filter: i32) {
    let size = size as usize;
    let stride = stride as usize;
    let dc: i32;

    if p.has_t == 0 && p.has_l == 0 {
        dc = 0x80;
    } else {
        let mut sum = 0;
        if p.has_t != 0 {
            for x in 0..size {
                sum += p.t[x + 1] as i32;
            }
        }
        if p.has_l != 0 {
            for y in 0..size {
                sum += p.l[y + 1] as i32;
            }
        }
        if p.has_t != 0 && p.has_l != 0 {
            dc = (sum + size as i32) / (size as i32 * 2);
        } else {
            dc = (sum + size as i32 / 2) / size as i32;
        }
    }

    for y in 0..size {
        dst[y * stride..y * stride + size].fill(dc as u8);
    }

    if filter != 0 && p.has_t != 0 && p.has_l != 0 {
        dst[0] = av_clip_uint8(p.t[1] as i32 + p.l[1] as i32 + 2 * dst[0] as i32 + 2 >> 2);
        for x in 1..size {
            dst[x] = av_clip_uint8(p.t[x + 1] as i32 + 3 * dst[x] as i32 + 2 >> 2);
        }
        for y in 1..size {
            dst[y * stride] =
                av_clip_uint8(p.l[y + 1] as i32 + 3 * dst[y * stride] as i32 + 2 >> 2);
        }
    }
}

/// `filter_weak` (rv60dec.c).
pub fn filter_weak(dst: &mut [u8], src: &[u8], size: i32) {
    let size = size as usize;
    dst[0] = src[0];
    for i in 1..size - 1 {
        dst[i] = ((src[i - 1] as i32 + 2 * src[i] as i32 + src[i + 1] as i32 + 2) >> 2) as u8;
    }
    dst[size - 1] = src[size - 1];
}

/// `filter_bilin32` (rv60dec.c).
pub fn filter_bilin32(dst: &mut [u8], v0: i32, v1: i32, size: i32) {
    let size = size as usize;
    let diff = v1 - v0;
    let mut sum = (v0 << 5) + (1 << (5 - 1));
    for i in 0..size {
        dst[i] = (sum >> 5) as u8;
        sum += diff;
    }
}

/// `pred_hor_angle` (rv60dec.c).
pub fn pred_hor_angle(dst: &mut [u8], stride: i32, size: i32, weight: i32, src: &[u8]) {
    let size = size as usize;
    let stride = stride as usize;
    let mut sum = 0i32;
    for x in 0..size {
        sum += weight;
        let off = (sum >> 5) + 32;
        let frac = sum & 0x1F;
        if frac == 0 {
            for y in 0..size {
                dst[y * stride + x] = src[(off + y as i32) as usize];
            }
        } else {
            for y in 0..size {
                let a = src[(off + y as i32) as usize] as i32;
                let b = src[(off + y as i32 + 1) as usize] as i32;
                dst[y * stride + x] = (((32 - frac) * a + frac * b + 16) >> 5) as u8;
            }
        }
    }
}

/// `pred_ver_angle` (rv60dec.c).
pub fn pred_ver_angle(dst: &mut [u8], stride: i32, size: i32, weight: i32, src: &[u8]) {
    let size = size as usize;
    let stride = stride as usize;
    let mut sum = 0i32;
    for y in 0..size {
        sum += weight;
        let off = (sum >> 5) + 32;
        let frac = sum & 0x1F;
        if frac == 0 {
            dst[y * stride..y * stride + size]
                .copy_from_slice(&src[off as usize..off as usize + size]);
        } else {
            for x in 0..size {
                let a = src[(off + x as i32) as usize] as i32;
                let b = src[(off + x as i32 + 1) as usize] as i32;
                dst[y * stride + x] = (((32 - frac) * a + frac * b + 16) >> 5) as u8;
            }
        }
    }
}

/// `pred_angle` (rv60dec.c).
pub fn pred_angle(
    p: &IntraPredContext,
    dst: &mut [u8],
    stride: i32,
    size: i32,
    imode: i32,
    filter: i32,
) -> i32 {
    let mut filtered1 = [0u8; 96];
    let mut filtered2 = [0u8; 96];

    if imode == 0 {
        pred_plane(p, dst, stride, size);
    } else if imode == 1 {
        pred_dc(p, dst, stride, size, filter);
    } else if imode <= 9 {
        let ang_weight = RV60_IPRED_ANGLE[(10 - imode) as usize] as i32;
        let add_size = (size * ang_weight + 31) >> 5;
        if size <= 16 {
            filter_weak(&mut filtered1[32..], &p.l[1..], size + add_size);
        } else {
            filter_bilin32(&mut filtered1[32..], p.l[1] as i32, p.l[33] as i32, 32);
            filter_bilin32(
                &mut filtered1[64..],
                p.l[32] as i32,
                p.l[64] as i32,
                add_size,
            );
        }
        pred_hor_angle(dst, stride, size, ang_weight, &filtered1);
    } else if imode == 10 {
        if size <= 16 {
            filter_weak(&mut filtered1[32..], &p.l[1..], size);
        } else {
            filter_bilin32(&mut filtered1[32..], p.l[1] as i32, p.l[33] as i32, 32);
        }
        for y in 0..size as usize {
            for x in 0..size as usize {
                dst[y * stride as usize + x] = filtered1[32 + y];
            }
        }
        if filter != 0 {
            let tl = p.t[0] as i32;
            for x in 0..size as usize {
                dst[x] = av_clip_uint8(
                    dst[x] as i32 + ((p.t[x + 1] as i32 - tl) >> 1),
                );
            }
        }
    } else if imode <= 17 {
        let ang_weight = RV60_IPRED_ANGLE[(imode - 10) as usize] as i32;
        let inv_angle = RV60_IPRED_INV_ANGLE[(imode - 10) as usize] as i32;
        let add_size = (size * ang_weight + 31) >> 5;
        if size <= 16 {
            filtered1[31..31 + size as usize + 1].copy_from_slice(&p.l[..size as usize + 1]);
            filtered2[31..31 + size as usize + 1].copy_from_slice(&p.t[..size as usize + 1]);
        } else {
            filtered1[32 - 1] = p.l[0];
            filter_bilin32(&mut filtered1[32..], p.l[0] as i32, p.l[32] as i32, 32);
            filtered2[32 - 1] = p.t[0];
            filter_bilin32(&mut filtered2[32..], p.t[0] as i32, p.t[32] as i32, 32);
        }
        if add_size > 1 {
            let mut sum = 0x80;
            for i in 1..add_size as usize {
                sum += inv_angle;
                filtered1[32 - 1 - i] = filtered2[32 - 1 + (sum >> 8) as usize];
            }
        }
        pred_hor_angle(dst, stride, size, -ang_weight, &filtered1);
    } else if imode <= 25 {
        let ang_weight = RV60_IPRED_ANGLE[(26 - imode) as usize] as i32;
        let inv_angle = RV60_IPRED_INV_ANGLE[(26 - imode) as usize] as i32;
        let add_size = (size * ang_weight + 31) >> 5;
        if size <= 16 {
            filtered1[31..31 + size as usize + 1].copy_from_slice(&p.t[..size as usize + 1]);
            filtered2[31..31 + size as usize + 1].copy_from_slice(&p.l[..size as usize + 1]);
        } else {
            filtered1[32 - 1] = p.t[0];
            filter_bilin32(&mut filtered1[32..], p.t[0] as i32, p.t[32] as i32, 32);
            filtered2[32 - 1] = p.l[0];
            filter_bilin32(&mut filtered2[32..], p.l[0] as i32, p.l[32] as i32, 32);
        }
        if add_size > 1 {
            let mut sum = 0x80;
            for i in 1..add_size as usize {
                sum += inv_angle;
                filtered1[32 - 1 - i] = filtered2[32 - 1 + (sum >> 8) as usize];
            }
        }
        pred_ver_angle(dst, stride, size, -ang_weight, &filtered1);
    } else if imode == 26 {
        if size <= 16 {
            filter_weak(&mut filtered1[32..], &p.t[1..], size);
        } else {
            filter_bilin32(&mut filtered1[32..], p.t[1] as i32, p.t[33] as i32, 32);
        }
        for i in 0..size as usize {
            dst[i * stride as usize..i * stride as usize + size as usize]
                .copy_from_slice(&filtered1[32..32 + size as usize]);
        }
        if filter != 0 {
            let tl = p.l[0] as i32;
            for y in 0..size as usize {
                dst[y * stride as usize] = av_clip_uint8(
                    dst[y * stride as usize] as i32 + ((p.l[y + 1] as i32 - tl) >> 1),
                );
            }
        }
    } else if imode <= 34 {
        let ang_weight = RV60_IPRED_ANGLE[(imode - 26) as usize] as i32;
        let add_size = (size * ang_weight + 31) >> 5;
        if size <= 16 {
            filter_weak(&mut filtered1[32..], &p.t[1..], size + add_size);
        } else {
            filter_bilin32(&mut filtered1[32..], p.t[1] as i32, p.t[33] as i32, 32);
            filter_bilin32(
                &mut filtered1[64..],
                p.t[32] as i32,
                p.t[64] as i32,
                add_size,
            );
        }
        pred_ver_angle(dst, stride, size, ang_weight, &filtered1);
    } else {
        return AVERROR_INVALIDDATA;
    }
    0
}

// ============================================================================
// libavcodec/rv60dec.c — pu_is_intra / ipm_compar / reconstruct_intra
// ============================================================================

/// `pu_is_intra` (rv60dec.c).
pub fn pu_is_intra(pu: &PuInfo) -> bool {
    pu.cu_type == CU_INTRA
}

/// `reconstruct_intra` (rv60dec.c).
pub fn reconstruct_intra(s: &Rv60Context, cu: &CuContext, size: i32, sub: i32) -> i32 {
    let mut ipm_cand = UniqueListIntraMode {
        list: [0; 3],
        size: 0,
    };

    if cu.imode[0] == INTRAMODE_DC64 {
        return 1;
    }

    if cu.imode[0] == INTRAMODE_PLANE64 {
        return 0;
    }

    ipm_cand.init();

    if has_top_block(s, cu.xpos, cu.ypos, (sub & 1) * 4, 0, size) != 0 {
        let pu = &s.pu_info[cu.pu_pos - s.pu_stride as usize];
        if pu_is_intra(pu) {
            ipm_cand.add(
                s.blk_info[cu.blk_pos - s.blk_stride as usize + (sub & 1) as usize]
                    .imode,
            );
        }
    }

    let blk_pos = cu.blk_pos + (sub >> 1) as usize * s.blk_stride as usize + (sub & 1) as usize;

    if has_left_block(s, cu.xpos, cu.ypos, 0, (sub & 2) * 2, size) != 0 {
        let pu = &s.pu_info[cu.pu_pos - 1];
        if pu_is_intra(pu) {
            ipm_cand.add(s.blk_info[blk_pos - 1 - (sub & 1) as usize].imode);
        }
    }

    let tl_x = if sub & 2 == 0 {
        cu.xpos + (sub & 1) * 4
    } else {
        cu.xpos
    };
    let tl_y = cu.ypos + (sub & 2) * 4;
    if tl_x > 0 && tl_y > 0 {
        let pu = match sub {
            0 => &s.pu_info[cu.pu_pos - s.pu_stride as usize - 1],
            1 => &s.pu_info[cu.pu_pos - s.pu_stride as usize],
            _ => &s.pu_info[cu.pu_pos - 1],
        };
        if pu_is_intra(pu) {
            if sub != 3 {
                ipm_cand.add(
                    s.blk_info[blk_pos - s.blk_stride as usize - 1].imode,
                );
            } else {
                ipm_cand.add(
                    s.blk_info[blk_pos - s.blk_stride as usize - 2].imode,
                );
            }
        }
    }

    for &angle in RV60_CANDIDATE_INTRA_ANGLES.iter() {
        ipm_cand.add(angle as i32);
    }

    if cu.imode[sub as usize] == INTRAMODE_INDEX {
        return ipm_cand.list[cu.imode_param[sub as usize] as usize];
    }

    if cu.imode[sub as usize] == INTRAMODE_MODE {
        let mut imode = cu.imode_param[sub as usize];
        ipm_cand.list[..3].sort();
        for i in 0..3 {
            if imode >= ipm_cand.list[i] {
                imode += 1;
            }
        }
        return imode;
    }

    // av_assert0(0) — should never reach here
    0
}

// ============================================================================
// libavcodec/rv60dec.c — get_skip_mv_index / add_if_valid / fill_mv_skip_cand
// ============================================================================

/// `get_skip_mv_index` (rv60dec.c).
pub fn get_skip_mv_index(mvref: i32) -> usize {
    match mvref {
        MVREF_SKIP1 => 1,
        MVREF_SKIP2 => 2,
        MVREF_SKIP3 => 3,
        _ => 0,
    }
}

/// `add_if_valid` (rv60dec.c).
pub fn add_if_valid(skip_cand: &mut UniqueListMvInfo, mvi: &MvInfo) {
    if mvi.mvref != MVREF_NONE {
        skip_cand.add(*mvi);
    }
}

/// `fill_mv_skip_cand` (rv60dec.c).
pub fn fill_mv_skip_cand(
    s: &Rv60Context,
    cu: &CuContext,
    skip_cand: &mut UniqueListMvInfo,
    size: i32,
) {
    let mv_size = size >> 2;
    let bs = s.blk_stride as usize;

    if cu.xpos != 0 {
        add_if_valid(skip_cand, &s.blk_info[cu.blk_pos - 1].mv);
    }
    if cu.ypos != 0 {
        add_if_valid(skip_cand, &s.blk_info[cu.blk_pos - bs].mv);
    }
    if cu.ypos != 0 && cu.xpos + size < s.awidth {
        add_if_valid(skip_cand, &s.blk_info[cu.blk_pos - bs + mv_size as usize].mv);
    }
    if cu.xpos != 0 && cu.ypos + size < s.aheight {
        add_if_valid(
            skip_cand,
            &s.blk_info[cu.blk_pos + bs * mv_size as usize - 1].mv,
        );
    }
    if cu.xpos != 0 {
        add_if_valid(
            skip_cand,
            &s.blk_info[cu.blk_pos + bs * (mv_size as usize - 1) - 1].mv,
        );
    }
    if cu.ypos != 0 {
        add_if_valid(
            skip_cand,
            &s.blk_info[cu.blk_pos - bs + mv_size as usize - 1].mv,
        );
    }
    if cu.xpos != 0 && cu.ypos != 0 {
        add_if_valid(skip_cand, &s.blk_info[cu.blk_pos - bs - 1].mv);
    }

    for i in skip_cand.size..4 {
        skip_cand.list[i] = MvInfo {
            mvref: MVREF_REF0,
            f_mv: Mv::default(),
            b_mv: Mv::default(),
        };
    }
}

// ============================================================================
// libavcodec/rv60dec.c — get_mv_dimensions / has_hor_split / has_ver_split
// ============================================================================

/// `get_mv_dimensions` (rv60dec.c).
pub fn get_mv_dimensions(dim: &mut Dimensions, pu_type: i32, part_no: i32, size: i32) {
    let mv_size = size >> 2;
    match pu_type {
        PU_FULL => {
            dim.w = mv_size;
            dim.h = mv_size;
        }
        PU_N2HOR => {
            dim.w = mv_size;
            dim.h = mv_size >> 1;
        }
        PU_N2VER => {
            dim.w = mv_size >> 1;
            dim.h = mv_size;
        }
        PU_QUARTERS => {
            dim.w = mv_size >> 1;
            dim.h = mv_size >> 1;
        }
        PU_N4HOR => {
            dim.w = mv_size;
            dim.h = if part_no == 0 {
                mv_size >> 2
            } else {
                (3 * mv_size) >> 2
            };
        }
        PU_N34HOR => {
            dim.w = mv_size;
            dim.h = if part_no == 0 {
                (3 * mv_size) >> 2
            } else {
                mv_size >> 2
            };
        }
        PU_N4VER => {
            dim.w = if part_no == 0 {
                mv_size >> 2
            } else {
                (3 * mv_size) >> 2
            };
            dim.h = mv_size;
        }
        PU_N34VER => {
            dim.w = if part_no == 0 {
                (3 * mv_size) >> 2
            } else {
                mv_size >> 2
            };
            dim.h = mv_size;
        }
        _ => {}
    }
}

/// `has_hor_split` (rv60dec.c).
pub fn has_hor_split(pu_type: i32) -> bool {
    pu_type == PU_N2HOR || pu_type == PU_N4HOR || pu_type == PU_N34HOR || pu_type == PU_QUARTERS
}

/// `has_ver_split` (rv60dec.c).
pub fn has_ver_split(pu_type: i32) -> bool {
    pu_type == PU_N2VER || pu_type == PU_N4VER || pu_type == PU_N34VER || pu_type == PU_QUARTERS
}

/// `pu_type_num_parts` (rv60dec.c).
pub fn pu_type_num_parts(pu_type: i32) -> i32 {
    match pu_type {
        PU_FULL => 1,
        PU_QUARTERS => 4,
        _ => 2,
    }
}

/// `get_next_mv` (rv60dec.c).
pub fn get_next_mv(
    s: &Rv60Context,
    dim: &Dimensions,
    pu_type: i32,
    part_no: i32,
    mv_pos: &mut usize,
    mv_x: &mut i32,
    mv_y: &mut i32,
) {
    if pu_type == PU_QUARTERS {
        if part_no != 1 {
            *mv_pos += dim.w as usize;
            *mv_x += dim.w;
        } else {
            *mv_pos += dim.h as usize * s.blk_stride as usize - dim.w as usize;
            *mv_x -= dim.w;
            *mv_y += dim.h;
        }
    } else if has_hor_split(pu_type) {
        *mv_pos += dim.h as usize * s.blk_stride as usize;
        *mv_y += dim.h;
    } else if has_ver_split(pu_type) {
        *mv_pos += dim.w as usize;
        *mv_x += dim.w;
    }
}

// ============================================================================
// libavcodec/rv60dec.c — mv_is_ref0 / ... / mv_pred / predict_mv
// ============================================================================

/// `mv_is_ref0` (rv60dec.c).
pub fn mv_is_ref0(mvref: i32) -> bool {
    mvref == MVREF_REF0 || mvref == MVREF_REF0ANDBREF
}

/// `mv_is_forward` (rv60dec.c).
pub fn mv_is_forward(mvref: i32) -> bool {
    mvref == MVREF_REF0 || mvref == MVREF_REF1 || mvref == MVREF_REF0ANDBREF
}

/// `mv_is_backward` (rv60dec.c).
pub fn mv_is_backward(mvref: i32) -> bool {
    mvref == MVREF_BREF || mvref == MVREF_REF0ANDBREF
}

/// `mvinfo_matches_forward` (rv60dec.c).
pub fn mvinfo_matches_forward(a: &MvInfo, b: &MvInfo) -> bool {
    a.mvref == b.mvref || (mv_is_ref0(a.mvref) && mv_is_ref0(b.mvref))
}

/// `mvinfo_matches_backward` (rv60dec.c).
pub fn mvinfo_matches_backward(a: &MvInfo, b: &MvInfo) -> bool {
    mv_is_backward(a.mvref) && mv_is_backward(b.mvref)
}

/// `mvinfo_is_deblock_cand` (rv60dec.c).
pub fn mvinfo_is_deblock_cand(a: &MvInfo, b: &MvInfo) -> bool {
    if a.mvref != b.mvref {
        return true;
    }

    let mut diff = 0;
    if mv_is_forward(a.mvref) {
        let dx = i32::from(a.f_mv.x) - i32::from(b.f_mv.x);
        let dy = i32::from(a.f_mv.y) - i32::from(b.f_mv.y);
        diff += dx.abs() + dy.abs();
    }
    if mv_is_backward(a.mvref) {
        let dx = i32::from(a.b_mv.x) - i32::from(b.b_mv.x);
        let dy = i32::from(a.b_mv.y) - i32::from(b.b_mv.y);
        diff += dx.abs() + dy.abs();
    }
    diff > 4
}

/// `mv_pred` (rv60dec.c) — the MEDIAN macro.
pub fn mv_pred(ret: &mut Mv, a: Mv, b: Mv, c: Mv) {
    macro_rules! median {
        ($x:ident) => {
            if a.$x < b.$x {
                if b.$x < c.$x {
                    ret.$x = b.$x;
                } else {
                    ret.$x = if a.$x < c.$x { c.$x } else { a.$x };
                }
            } else if b.$x < c.$x {
                ret.$x = if a.$x < c.$x { a.$x } else { c.$x };
            } else {
                ret.$x = b.$x;
            }
        };
    }
    median!(x);
    median!(y);
}

/// `predict_mv` (rv60dec.c).
pub fn predict_mv(
    s: &Rv60Context,
    dst: &mut MvInfo,
    mv_x: i32,
    mv_y: i32,
    mv_w: i32,
    src: &MvInfo,
) {
    let bs = s.blk_stride as usize;
    let mv_pos = mv_y as usize * bs + mv_x as usize;
    let mut f_mv = Mv::default();
    let mut b_mv = Mv::default();

    dst.mvref = src.mvref;

    if mv_is_forward(src.mvref) {
        let mut cand = [Mv::default(); 3];
        let mut cand_size = 0;
        if mv_x > 0 {
            let mv = &s.blk_info[mv_pos - 1].mv;
            if mvinfo_matches_forward(mv, src) {
                cand[cand_size] = mv.f_mv;
                cand_size += 1;
            }
        }
        if mv_y > 0 {
            let mv = &s.blk_info[mv_pos - bs].mv;
            if mvinfo_matches_forward(mv, src) {
                cand[cand_size] = mv.f_mv;
                cand_size += 1;
            }
        }
        if has_top_block(s, mv_x << 2, mv_y << 2, mv_w << 2, 0, 4) != 0 {
            let mv = &s.blk_info[mv_pos - bs + mv_w as usize].mv;
            if mvinfo_matches_forward(mv, src) {
                cand[cand_size] = mv.f_mv;
                cand_size += 1;
            }
        }

        match cand_size {
            1 => f_mv = cand[0],
            2 => {
                f_mv.x = ((i32::from(cand[0].x) + i32::from(cand[1].x)) >> 1) as i16;
                f_mv.y = ((i32::from(cand[0].y) + i32::from(cand[1].y)) >> 1) as i16;
            }
            3 => mv_pred(&mut f_mv, cand[0], cand[1], cand[2]),
            _ => f_mv = Mv::default(),
        }
    }

    dst.f_mv.x = src.f_mv.x.wrapping_add(f_mv.x);
    dst.f_mv.y = src.f_mv.y.wrapping_add(f_mv.y);

    if mv_is_backward(src.mvref) {
        let mut cand = [Mv::default(); 3];
        let mut cand_size = 0;
        if mv_x > 0 {
            let mv = &s.blk_info[mv_pos - 1].mv;
            if mvinfo_matches_backward(mv, src) {
                cand[cand_size] = mv.b_mv;
                cand_size += 1;
            }
        }
        if mv_y > 0 {
            let mv = &s.blk_info[mv_pos - bs].mv;
            if mvinfo_matches_backward(mv, src) {
                cand[cand_size] = mv.b_mv;
                cand_size += 1;
            }
        }
        if has_top_block(s, mv_x << 2, mv_y << 2, mv_w << 2, 0, 4) != 0 {
            let mv = &s.blk_info[mv_pos - bs + mv_w as usize].mv;
            if mvinfo_matches_backward(mv, src) {
                cand[cand_size] = mv.b_mv;
                cand_size += 1;
            }
        }

        match cand_size {
            1 => b_mv = cand[0],
            2 => {
                b_mv.x = ((i32::from(cand[0].x) + i32::from(cand[1].x)) >> 1) as i16;
                b_mv.y = ((i32::from(cand[0].y) + i32::from(cand[1].y)) >> 1) as i16;
            }
            3 => mv_pred(&mut b_mv, cand[0], cand[1], cand[2]),
            _ => b_mv = Mv::default(),
        }
    }

    dst.b_mv.x = src.b_mv.x.wrapping_add(b_mv.x);
    dst.b_mv.y = src.b_mv.y.wrapping_add(b_mv.y);
}

// ============================================================================
// libavcodec/rv60dec.c — reconstruct
// ============================================================================

impl Rv60Context {
    /// `reconstruct` (rv60dec.c).
    pub fn reconstruct(&mut self, cu: &CuContext, size: i32) {
        let pu_size = size >> 3;
        let pui = PuInfo {
            cu_type: cu.cu_type,
            pu_type: cu.pu_type,
        };

        if cu.cu_type == CU_INTRA && cu.pu_type == PU_QUARTERS {
            self.pu_info[cu.pu_pos] = pui;
            for y in 0..2 {
                for x in 0..2 {
                    self.blk_info[cu.blk_pos + y * self.blk_stride as usize + x].imode =
                        reconstruct_intra(self, cu, 4, (y * 2 + x) as i32);
                }
            }
            return;
        }

        match cu.cu_type {
            CU_INTRA => {
                let imode = reconstruct_intra(self, cu, size, 0);
                for y in 0..(size >> 2) as usize {
                    for x in 0..(size >> 2) as usize {
                        self.blk_info
                            [cu.blk_pos + y * self.blk_stride as usize + x]
                            .imode = imode;
                    }
                }
            }
            CU_INTER_MV => {
                let mut mv_x = cu.xpos >> 2;
                let mut mv_y = cu.ypos >> 2;
                let mut mv_pos = cu.blk_pos;
                let count = pu_type_num_parts(cu.pu_type);
                for part_no in 0..count {
                    let mut dim = Dimensions::default();
                    get_mv_dimensions(&mut dim, cu.pu_type, part_no, size);
                    let mut mv = MvInfo::default();
                    predict_mv(self, &mut mv, mv_x, mv_y, dim.w, &cu.mv[part_no as usize]);
                    for y in 0..dim.h as usize {
                        for x in 0..dim.w as usize {
                            self.blk_info[mv_pos + y * self.blk_stride as usize + x].mv = mv;
                        }
                    }
                    get_next_mv(
                        self,
                        &dim,
                        cu.pu_type,
                        part_no,
                        &mut mv_pos,
                        &mut mv_x,
                        &mut mv_y,
                    );
                }
            }
            _ => {
                let mut skip_cand = UniqueListMvInfo {
                    list: [MvInfo::default(); 4],
                    size: 0,
                };
                skip_cand.init();
                fill_mv_skip_cand(self, cu, &mut skip_cand, size);
                let mv = skip_cand.list[get_skip_mv_index(cu.mv[0].mvref)];
                let mv_size = size >> 2;
                for y in 0..mv_size as usize {
                    for x in 0..mv_size as usize {
                        self.blk_info
                            [cu.blk_pos + y * self.blk_stride as usize + x]
                            .mv = mv;
                    }
                }
            }
        }

        for y in 0..pu_size as usize {
            for x in 0..pu_size as usize {
                self.pu_info[cu.pu_pos + y * self.pu_stride as usize + x] = pui;
            }
        }
    }
}

// ============================================================================
// libavcodec/rv60dec.c — read_mv / read_mv_info
// ============================================================================

/// `read_mv` (rv60dec.c).
pub fn read_mv(gb: &mut GetBitContext, mv: &mut Mv) {
    mv.x = get_interleaved_se_golomb(gb) as i16;
    mv.y = get_interleaved_se_golomb(gb) as i16;
}

impl Rv60Context {
    /// `read_mv_info` (rv60dec.c).
    pub fn read_mv_info(
        &self,
        gb: &mut GetBitContext,
        mvinfo: &mut MvInfo,
        size: i32,
        pu_type: i32,
    ) {
        if self.pict_type != AV_PICTURE_TYPE_B {
            if self.two_f_refs != 0 && gb.get_bits1() != 0 {
                mvinfo.mvref = MVREF_REF1;
            } else {
                mvinfo.mvref = MVREF_REF0;
            }
            read_mv(gb, &mut mvinfo.f_mv);
            mvinfo.b_mv.x = 0;
            mvinfo.b_mv.y = 0;
        } else if (size <= 8 && (size != 8 || pu_type != PU_FULL)) || gb.get_bits1() != 0 {
            if gb.get_bits1() == 0 {
                mvinfo.mvref = MVREF_REF0;
                read_mv(gb, &mut mvinfo.f_mv);
                mvinfo.b_mv.x = 0;
                mvinfo.b_mv.y = 0;
            } else {
                mvinfo.mvref = MVREF_BREF;
                mvinfo.f_mv.x = 0;
                mvinfo.f_mv.y = 0;
                read_mv(gb, &mut mvinfo.b_mv);
            }
        } else {
            mvinfo.mvref = MVREF_REF0ANDBREF;
            read_mv(gb, &mut mvinfo.f_mv);
            read_mv(gb, &mut mvinfo.b_mv);
        }
    }
}

// ============================================================================
// libavcodec/rv60dec.c — FILTER1/2/3 / luma_mc / chroma_mc / check_pos / mc
// ============================================================================

/// `FILTER1` (rv60dec.c).
#[inline]
fn filter1(src: &[u8], src_stride: usize, src_y_ofs: usize, y: usize, x: i32, step: usize) -> i32 {
    let base = src_y_ofs * src_stride + y * src_stride;
    let xi = x as usize;
    src[base + xi.wrapping_sub(2 * step)] as i32
        - 5 * src[base + xi.wrapping_sub(step)] as i32
        + 52 * src[base + xi] as i32
        + 20 * src[base + xi + step] as i32
        - 5 * src[base + xi + 2 * step] as i32
        + src[base + xi + 3 * step] as i32
        + 32
        >> 6
}

/// `FILTER2` (rv60dec.c).
#[inline]
fn filter2(src: &[u8], src_stride: usize, src_y_ofs: usize, y: usize, x: i32, step: usize) -> i32 {
    let base = src_y_ofs * src_stride + y * src_stride;
    let xi = x as usize;
    src[base + xi.wrapping_sub(2 * step)] as i32
        - 5 * src[base + xi.wrapping_sub(step)] as i32
        + 20 * src[base + xi] as i32
        + 20 * src[base + xi + step] as i32
        - 5 * src[base + xi + 2 * step] as i32
        + src[base + xi + 3 * step] as i32
        + 16
        >> 5
}

/// `FILTER3` (rv60dec.c).
#[inline]
fn filter3(src: &[u8], src_stride: usize, src_y_ofs: usize, y: usize, x: i32, step: usize) -> i32 {
    let base = src_y_ofs * src_stride + y * src_stride;
    let xi = x as usize;
    src[base + xi.wrapping_sub(2 * step)] as i32
        - 5 * src[base + xi.wrapping_sub(step)] as i32
        + 20 * src[base + xi] as i32
        + 52 * src[base + xi + step] as i32
        - 5 * src[base + xi + 2 * step] as i32
        + src[base + xi + 3 * step] as i32
        + 32
        >> 6
}

/// `FILTER_BLOCK` (rv60dec.c): `cond` selects FILTER1/2/3.
#[inline]
fn filter_block(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_base: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    cond: i32,
    step: usize,
) {
    for y in 0..h {
        for x in 0..w {
            let v = match cond {
                1 => filter1(src, src_stride, 0, y, src_base as i32 + x as i32, step),
                2 => filter2(src, src_stride, 0, y, src_base as i32 + x as i32, step),
                _ => filter3(src, src_stride, 0, y, src_base as i32 + x as i32, step),
            };
            dst[y * dst_stride + x] = av_clip_uint8(v);
        }
    }
}

/// `luma_mc` (rv60dec.c).  `src` is the whole source plane (or scratch
/// buffer); `src_base` is the byte offset of the block origin.
pub fn luma_mc(
    dst: &mut [u8],
    dst_stride: i32,
    src: &[u8],
    src_base: i32,
    src_stride: i32,
    w: i32,
    h: i32,
    cx: i32,
    cy: i32,
) {
    let dst_stride = dst_stride as usize;
    let src_stride = src_stride as usize;
    let w = w as usize;
    let h = h as usize;
    let src_base = src_base as usize;

    if cx == 0 && cy == 0 {
        for y in 0..h {
            dst[y * dst_stride..y * dst_stride + w]
                .copy_from_slice(&src[src_base + y * src_stride..src_base + y * src_stride + w]);
        }
    } else if cy == 0 {
        filter_block(dst, dst_stride, src, src_base, src_stride, w, h, cx, 1);
    } else if cx == 0 {
        filter_block(dst, dst_stride, src, src_base, src_stride, w, h, cy, src_stride);
    } else if cx != 3 || cy != 3 {
        let mut tmp = [0u8; 70 * 64];
        filter_block(
            &mut tmp,
            64,
            src,
            src_base - 2 * src_stride,
            src_stride,
            w,
            h + 5,
            cx,
            1,
        );
        filter_block(dst, dst_stride, &tmp, 2 * 64, 64, w, h, cy, 64);
    } else {
        for j in 0..h {
            for i in 0..w {
                dst[j * dst_stride + i] = ((src[src_base + j * src_stride + i] as i32
                    + src[src_base + j * src_stride + i + 1] as i32
                    + src[src_base + (j + 1) * src_stride + i] as i32
                    + src[src_base + (j + 1) * src_stride + i + 1] as i32
                    + 2)
                    >> 2) as u8;
            }
        }
    }
}

/// `chroma_mc` (rv60dec.c).
pub fn chroma_mc(
    dst: &mut [u8],
    dst_stride: i32,
    src: &[u8],
    src_stride: i32,
    w: i32,
    h: i32,
    x: i32,
    y: i32,
) {
    let dst_stride = dst_stride as usize;
    let src_stride = src_stride as usize;
    let w = w as usize;
    let h = h as usize;

    if x == 0 && y == 0 {
        for j in 0..h {
            dst[j * dst_stride..j * dst_stride + w]
                .copy_from_slice(&src[j * src_stride..j * src_stride + w]);
        }
    } else if x > 0 && y > 0 {
        let y = if x == 3 && y == 3 { 2 } else { y }; // reproduce bug in rv60 decoder
        let a = (4 - x) * (4 - y);
        let b = x * (4 - y);
        let c = (4 - x) * y;
        let d = x * y;
        for j in 0..h {
            for i in 0..w {
                dst[j * dst_stride + i] = ((a * src[j * src_stride + i] as i32
                    + b * src[j * src_stride + i + 1] as i32
                    + c * src[(j + 1) * src_stride + i] as i32
                    + d * src[(j + 1) * src_stride + i + 1] as i32
                    + 8)
                    >> 4) as u8;
            }
        }
    } else {
        let a = (4 - x) * (4 - y);
        let e = x * (4 - y) + (4 - x) * y;
        let step = if y > 0 { src_stride } else { 1 };
        for j in 0..h {
            for i in 0..w {
                dst[j * dst_stride + i] = ((a * src[j * src_stride + i] as i32
                    + e * src[j * src_stride + i + step] as i32
                    + 8)
                    >> 4) as u8;
            }
        }
    }
}

/// `check_pos` (rv60dec.c).
pub fn check_pos(
    x: i32,
    y: i32,
    cw: i32,
    ch: i32,
    w: i32,
    h: i32,
    dx: i32,
    dy: i32,
    e0: i32,
    e1: i32,
    e2: i32,
    e3: i32,
) -> bool {
    let x2 = x + dx;
    let y2 = y + dy;
    x2 - e0 >= 0 && x2 + cw + e1 <= w && y2 - e2 >= 0 && y2 + ch + e3 <= h
}

/// `mc` (rv60dec.c).  `dst` are the three destination planes (the frame
/// or the `avg_buffer` views); `ref_frame` is the reference frame.
#[allow(clippy::too_many_arguments)]
pub fn mc(
    awidth: i32,
    aheight: i32,
    dst: [&mut [u8]; 3],
    dst_linesize: [i32; 3],
    ref_frame: &Frame,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    mv: Mv,
    avg: i32,
) {
    {
        let off = if avg == 0 {
            y * dst_linesize[0] + x
        } else {
            0
        } as usize;
        let fw = awidth;
        let fh = aheight;
        let dx = i32::from(mv.x) >> 2;
        let cx = i32::from(mv.x) & 3;
        let dy = i32::from(mv.y) >> 2;
        let cy = i32::from(mv.y) & 3;

        if check_pos(
            x,
            y,
            w,
            h,
            fw,
            fh,
            dx,
            dy,
            RV60_EDGE1[cx as usize] as i32,
            RV60_EDGE2[cx as usize] as i32,
            RV60_EDGE1[cy as usize] as i32,
            RV60_EDGE2[cy as usize] as i32,
        ) {
            let src_base = (y + dy) * ref_frame.linesize[0] + x + dx;
            luma_mc(
                &mut dst[0][off..],
                dst_linesize[0],
                &ref_frame.data[0],
                src_base,
                ref_frame.linesize[0],
                w,
                h,
                cx,
                cy,
            );
        } else {
            let mut buf = [0u8; 70 * 70];
            let xoff = x + dx - 2;
            let yoff = y + dy - 2;
            emulated_edge_mc_8(
                &mut buf,
                &ref_frame.data[0],
                70,
                ref_frame.linesize[0] as isize,
                w + 5,
                h + 5,
                xoff,
                yoff,
                fw,
                fh,
            );
            luma_mc(
                &mut dst[0][off..],
                dst_linesize[0],
                &buf,
                70 * 2 + 2,
                70,
                w,
                h,
                cx,
                cy,
            );
        }
    }
    {
        let fw = awidth >> 1;
        let fh = aheight >> 1;
        let mvx = i32::from(mv.x) / 2;
        let mvy = i32::from(mv.y) / 2;
        let dx = mvx >> 2;
        let cx = mvx & 3;
        let dy = mvy >> 2;
        let cy = mvy & 3;
        let cw = w >> 1;
        let ch = h >> 1;

        for plane in 1..3 {
            let off = if avg == 0 {
                (y >> 1) * dst_linesize[plane] + (x >> 1)
            } else {
                0
            } as usize;
            if check_pos(x >> 1, y >> 1, cw, ch, fw, fh, dx, dy, 0, 1, 0, 1) {
                let src_base = ((y >> 1) + dy) * ref_frame.linesize[plane] + (x >> 1) + dx;
                chroma_mc(
                    &mut dst[plane][off..],
                    dst_linesize[plane],
                    &ref_frame.data[plane][src_base as usize..],
                    ref_frame.linesize[plane],
                    cw,
                    ch,
                    cx,
                    cy,
                );
            } else {
                let mut buf = [0u8; 40 * 40];
                emulated_edge_mc_8(
                    &mut buf,
                    &ref_frame.data[plane],
                    40,
                    ref_frame.linesize[plane] as isize,
                    cw + 1,
                    ch + 1,
                    (x >> 1) + dx,
                    (y >> 1) + dy,
                    fw,
                    fh,
                );
                chroma_mc(
                    &mut dst[plane][off..],
                    dst_linesize[plane],
                    &buf,
                    40,
                    cw,
                    ch,
                    cx,
                    cy,
                );
            }
        }
    }
}

// ============================================================================
// libavcodec/rv60dec.c — avg_plane / avg
// ============================================================================

/// `avg_plane` (rv60dec.c).
pub fn avg_plane(dst: &mut [u8], dst_stride: i32, src: &[u8], src_stride: i32, w: i32, h: i32) {
    let dst_stride = dst_stride as usize;
    let src_stride = src_stride as usize;
    let w = w as usize;
    let h = h as usize;
    for j in 0..h {
        for i in 0..w {
            dst[j * dst_stride + i] =
                ((dst[j * dst_stride + i] as i32 + src[j * src_stride + i] as i32) >> 1) as u8;
        }
    }
}

/// `avg` (rv60dec.c).
pub fn avg(
    frame: &mut Frame,
    prev_data: [&[u8]; 3],
    prev_linesize: [i32; 3],
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) {
    for plane in 0..3 {
        let shift = if plane == 0 { 0 } else { 1 };
        let off = (y >> shift) * frame.linesize[plane] + (x >> shift);
        avg_plane(
            &mut frame.data[plane][off as usize..],
            frame.linesize[plane],
            prev_data[plane],
            prev_linesize[plane],
            w >> shift,
            h >> shift,
        );
    }
}

// ============================================================================
// libavcodec/rv60dec.c — get_c4x4_set / quant / decode_coeff / ...
// ============================================================================

/// `get_c4x4_set` (rv60dec.c).
pub fn get_c4x4_set(qp: i32, is_intra: bool) -> usize {
    if is_intra {
        RV60_QP_TO_IDX[(qp + 32) as usize] as usize
    } else {
        RV60_QP_TO_IDX[qp as usize] as usize
    }
}

/// `quant` (rv60dec.c).
#[inline]
pub fn quant(v: i32, q: i32) -> i32 {
    (v.wrapping_mul(q) + 8) >> 4
}

/// `decode_coeff` (rv60dec.c).
pub fn decode_coeff(gb: &mut GetBitContext, vlcs: &CoeffVlcs, inval: i32, val: i32) -> i32 {
    if inval != val {
        return if inval != 0 && gb.get_bits1() != 0 {
            -inval
        } else {
            inval
        };
    }

    let esc_sym = vlcs.esc.get_vlc2(gb, 2);
    let mut val = val;
    if esc_sym > 23 {
        let esc_bits = esc_sym - 23;
        val += (1 << esc_bits) + gb.get_bits(esc_bits) as i32 + 22;
    } else {
        val += esc_sym;
    }

    if gb.get_bits1() != 0 {
        -val
    } else {
        val
    }
}

/// `decode_2x2_dc` (rv60dec.c).
pub fn decode_2x2_dc(
    gb: &mut GetBitContext,
    vlcs: &CoeffVlcs,
    coeffs: &mut [i16],
    stride: usize,
    block2: i32,
    dsc: i32,
    q_dc: i32,
    q_ac: i32,
) {
    if dsc == 0 {
        return;
    }

    let lx = &RV60_DSC_TO_LX[(dsc - 1) as usize];

    coeffs[0] = quant(decode_coeff(gb, vlcs, lx[0] as i32, 3), q_dc) as i16;
    if block2 == 0 {
        coeffs[1] = quant(decode_coeff(gb, vlcs, lx[1] as i32, 2), q_ac) as i16;
        coeffs[stride] = quant(decode_coeff(gb, vlcs, lx[2] as i32, 2), q_ac) as i16;
    } else {
        coeffs[stride] = quant(decode_coeff(gb, vlcs, lx[1] as i32, 2), q_ac) as i16;
        coeffs[1] = quant(decode_coeff(gb, vlcs, lx[2] as i32, 2), q_ac) as i16;
    }
    coeffs[stride + 1] = quant(decode_coeff(gb, vlcs, lx[3] as i32, 2), q_ac) as i16;
}

/// `decode_2x2` (rv60dec.c).
pub fn decode_2x2(
    gb: &mut GetBitContext,
    vlcs: &CoeffVlcs,
    coeffs: &mut [i16],
    stride: usize,
    block2: i32,
    dsc: i32,
    q_ac: i32,
) {
    if dsc == 0 {
        return;
    }

    let lx = &RV60_DSC_TO_LX[(dsc - 1) as usize];

    coeffs[0] = quant(decode_coeff(gb, vlcs, lx[0] as i32, 3), q_ac) as i16;
    if block2 == 0 {
        coeffs[1] = quant(decode_coeff(gb, vlcs, lx[1] as i32, 2), q_ac) as i16;
        coeffs[stride] = quant(decode_coeff(gb, vlcs, lx[2] as i32, 2), q_ac) as i16;
    } else {
        coeffs[stride] = quant(decode_coeff(gb, vlcs, lx[1] as i32, 2), q_ac) as i16;
        coeffs[1] = quant(decode_coeff(gb, vlcs, lx[2] as i32, 2), q_ac) as i16;
    }
    coeffs[stride + 1] = quant(decode_coeff(gb, vlcs, lx[3] as i32, 2), q_ac) as i16;
}

/// `decode_4x4_block_dc` (rv60dec.c).
pub fn decode_4x4_block_dc(
    gb: &mut GetBitContext,
    vlcs: &CoeffVlcs,
    is_luma: i32,
    coeffs: &mut [i16],
    stride: usize,
    q_dc: i32,
    q_ac: i32,
) {
    let sym0 = vlcs.l0[(1 - is_luma) as usize].get_vlc2(gb, 2);
    let grp0 = sym0 >> 3;

    if grp0 != 0 {
        decode_2x2_dc(gb, vlcs, coeffs, stride, 0, grp0, q_dc, q_ac);
    }

    if sym0 & 4 != 0 {
        let grp = vlcs.l12[(1 - is_luma) as usize].get_vlc2(gb, 2);
        decode_2x2(gb, vlcs, &mut coeffs[2..], stride, 0, grp, q_ac);
    }
    if sym0 & 2 != 0 {
        let grp = vlcs.l12[(1 - is_luma) as usize].get_vlc2(gb, 2);
        decode_2x2(gb, vlcs, &mut coeffs[2 * stride..], stride, 1, grp, q_ac);
    }
    if sym0 & 1 != 0 {
        let grp = vlcs.l3[(1 - is_luma) as usize].get_vlc2(gb, 2);
        decode_2x2(gb, vlcs, &mut coeffs[2 * stride + 2..], stride, 0, grp, q_ac);
    }
}

/// `decode_4x4_block` (rv60dec.c).
pub fn decode_4x4_block(
    gb: &mut GetBitContext,
    vlcs: &CoeffVlcs,
    is_luma: i32,
    coeffs: &mut [i16],
    stride: usize,
    q_ac: i32,
) {
    let sym0 = vlcs.l0[(1 - is_luma) as usize].get_vlc2(gb, 2);
    let grp0 = sym0 >> 3;

    if grp0 != 0 {
        decode_2x2(gb, vlcs, coeffs, stride, 0, grp0, q_ac);
    }

    if sym0 & 4 != 0 {
        let grp = vlcs.l12[(1 - is_luma) as usize].get_vlc2(gb, 2);
        decode_2x2(gb, vlcs, &mut coeffs[2..], stride, 0, grp, q_ac);
    }
    if sym0 & 2 != 0 {
        let grp = vlcs.l12[(1 - is_luma) as usize].get_vlc2(gb, 2);
        decode_2x2(gb, vlcs, &mut coeffs[2 * stride..], stride, 1, grp, q_ac);
    }
    if sym0 & 1 != 0 {
        let grp = vlcs.l3[(1 - is_luma) as usize].get_vlc2(gb, 2);
        decode_2x2(gb, vlcs, &mut coeffs[2 * stride + 2..], stride, 0, grp, q_ac);
    }
}

/// `decode_cu_4x4in16x16` (rv60dec.c).
pub fn decode_cu_4x4in16x16(
    gb: &mut GetBitContext,
    is_intra: bool,
    qp: i32,
    sel_qp: i32,
    y_coeffs: &mut [i16],
    u_coeffs: &mut [i16],
    v_coeffs: &mut [i16],
    cbp: i32,
) {
    let cb_set = get_c4x4_set(sel_qp, is_intra);
    let vlcs = if is_intra {
        &static_vlcs().intra[cb_set]
    } else {
        &static_vlcs().inter[cb_set]
    };
    let q_y = RV60_QUANTS_B[qp as usize] as i32;
    let q_c_dc = RV60_QUANTS_B[RV60_CHROMA_QUANT_DC[qp as usize] as usize] as i32;
    let q_c_ac = RV60_QUANTS_B[RV60_CHROMA_QUANT_AC[qp as usize] as usize] as i32;

    y_coeffs[..256].fill(0);
    for i in 0..16 {
        if (cbp >> i) & 1 != 0 {
            decode_4x4_block(gb, vlcs, 1, &mut y_coeffs[i * 16..], 4, q_y);
        }
    }

    u_coeffs[..64].fill(0);
    for i in 0..4 {
        if (cbp >> (16 + i)) & 1 != 0 {
            decode_4x4_block_dc(gb, vlcs, 0, &mut u_coeffs[i * 16..], 4, q_c_dc, q_c_ac);
        }
    }

    v_coeffs[..64].fill(0);
    for i in 0..4 {
        if (cbp >> (20 + i)) & 1 != 0 {
            decode_4x4_block_dc(gb, vlcs, 0, &mut v_coeffs[i * 16..], 4, q_c_dc, q_c_ac);
        }
    }
}

/// `decode_cbp8` (rv60dec.c).
pub fn decode_cbp8(gb: &mut GetBitContext, subset: usize, qp: i32) -> i32 {
    let cb_set = RV60_QP_TO_IDX[qp as usize] as usize;
    static_vlcs().cbp8[cb_set][subset].get_vlc2(gb, 2)
}

/// `decode_cu_8x8` (rv60dec.c).
pub fn decode_cu_8x8(
    gb: &mut GetBitContext,
    is_intra: bool,
    qp: i32,
    sel_qp: i32,
    y_coeffs: &mut [i16],
    u_coeffs: &mut [i16],
    v_coeffs: &mut [i16],
    ccbp: i32,
    mode4x4: i32,
) {
    let cb_set = get_c4x4_set(sel_qp, is_intra);
    let vlcs = if is_intra {
        &static_vlcs().intra[cb_set]
    } else {
        &static_vlcs().inter[cb_set]
    };
    let q_y = RV60_QUANTS_B[qp as usize] as i32;
    let q_c_dc = RV60_QUANTS_B[RV60_CHROMA_QUANT_DC[qp as usize] as usize] as i32;
    let q_c_ac = RV60_QUANTS_B[RV60_CHROMA_QUANT_AC[qp as usize] as usize] as i32;

    y_coeffs[..64].fill(0);
    for i in 0..4 {
        if (ccbp >> i) & 1 != 0 {
            let (offset, stride);
            if mode4x4 != 0 {
                offset = i * 16;
                stride = 4;
            } else {
                offset = (i & 1) * 4 + (i & 2) * 2 * 8;
                stride = 8;
            }
            decode_4x4_block(gb, vlcs, 1, &mut y_coeffs[offset..], stride, q_y);
        }
    }

    if (ccbp >> 4) & 1 != 0 {
        u_coeffs[..16].fill(0);
        decode_4x4_block_dc(gb, vlcs, 0, u_coeffs, 4, q_c_dc, q_c_ac);
    }

    if (ccbp >> 5) & 1 != 0 {
        v_coeffs[..16].fill(0);
        decode_4x4_block_dc(gb, vlcs, 0, v_coeffs, 4, q_c_dc, q_c_ac);
    }
}

/// `decode_cu_16x16` (rv60dec.c).
pub fn decode_cu_16x16(
    gb: &mut GetBitContext,
    is_intra: bool,
    qp: i32,
    sel_qp: i32,
    y_coeffs: &mut [i16],
    u_coeffs: &mut [i16],
    v_coeffs: &mut [i16],
    ccbp: i32,
) {
    let cb_set = get_c4x4_set(sel_qp, is_intra);
    let vlcs = if is_intra {
        &static_vlcs().intra[cb_set]
    } else {
        &static_vlcs().inter[cb_set]
    };
    let q_y = RV60_QUANTS_B[qp as usize] as i32;
    let q_c_dc = RV60_QUANTS_B[RV60_CHROMA_QUANT_DC[qp as usize] as usize] as i32;
    let q_c_ac = RV60_QUANTS_B[RV60_CHROMA_QUANT_AC[qp as usize] as usize] as i32;

    y_coeffs[..256].fill(0);
    for i in 0..16 {
        if (ccbp >> i) & 1 != 0 {
            let off = (i & 3) * 4 + (i >> 2) * 4 * 16;
            decode_4x4_block(gb, vlcs, 1, &mut y_coeffs[off..], 16, q_y);
        }
    }

    u_coeffs[..64].fill(0);
    for i in 0..4 {
        if (ccbp >> (16 + i)) & 1 != 0 {
            let off = (i & 1) * 4 + (i & 2) * 2 * 8;
            if i == 0 {
                decode_4x4_block_dc(gb, vlcs, 0, &mut u_coeffs[off..], 8, q_c_dc, q_c_ac);
            } else {
                decode_4x4_block(gb, vlcs, 0, &mut u_coeffs[off..], 8, q_c_ac);
            }
        }
    }

    v_coeffs[..64].fill(0);
    for i in 0..4 {
        if (ccbp >> (20 + i)) & 1 != 0 {
            let off = (i & 1) * 4 + (i & 2) * 2 * 8;
            if i == 0 {
                decode_4x4_block_dc(gb, vlcs, 0, &mut v_coeffs[off..], 8, q_c_dc, q_c_ac);
            } else {
                decode_4x4_block(gb, vlcs, 0, &mut v_coeffs[off..], 8, q_c_ac);
            }
        }
    }
}

/// `decode_super_cbp` (rv60dec.c).
pub fn decode_super_cbp(gb: &mut GetBitContext, vlc: [&VlcTable; 4]) -> i32 {
    let sym0 = vlc[0].get_vlc2(gb, 2);
    let sym1 = vlc[1].get_vlc2(gb, 2);
    let sym2 = vlc[2].get_vlc2(gb, 2);
    let sym3 = vlc[3].get_vlc2(gb, 2);
    0 + ((sym0 & 0x03) << 0)
        + ((sym0 & 0x0C) << 2)
        + ((sym0 & 0x10) << 12)
        + ((sym0 & 0x20) << 15)
        + ((sym1 & 0x03) << 2)
        + ((sym1 & 0x0C) << 4)
        + ((sym1 & 0x10) << 13)
        + ((sym1 & 0x20) << 16)
        + ((sym2 & 0x03) << 8)
        + ((sym2 & 0x0C) << 10)
        + ((sym2 & 0x10) << 14)
        + ((sym2 & 0x20) << 17)
        + ((sym3 & 0x03) << 10)
        + ((sym3 & 0x0C) << 12)
        + ((sym3 & 0x10) << 15)
        + ((sym3 & 0x20) << 18)
}

/// `decode_cbp16` (rv60dec.c).
pub fn decode_cbp16(gb: &mut GetBitContext, subset: usize, qp: i32) -> i32 {
    let cb_set = RV60_QP_TO_IDX[qp as usize] as usize;
    let vlcs = &static_vlcs().cbp16[cb_set][subset];
    let vlc = [&vlcs[0], &vlcs[1], &vlcs[2], &vlcs[3]];
    decode_super_cbp(gb, vlc)
}

// ============================================================================
// libavcodec/rv60dec.c — decode_cu_r
// ============================================================================

impl Rv60Context {
    /// `decode_cu_r` (rv60dec.c).  `last_frames` is the C
    /// `s->last_frame[3]` array; `frame` is the current (CUR_PIC) frame.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_cu_r(
        &mut self,
        frame: &mut Frame,
        last_frames: &[Frame; 3],
        thread: &mut ThreadContext,
        gb: &mut GetBitContext,
        xpos: i32,
        ypos: i32,
        log_size: i32,
        qp: i32,
        sel_qp: i32,
    ) -> i32 {
        let mut size = 1 << log_size;
        if xpos >= self.awidth || ypos >= self.aheight {
            return 0;
        }

        let split = xpos + size > self.awidth
            || ypos + size > self.aheight
            || (size > 8 && gb.get_bits1() != 0);
        thread.cu_split[thread.cu_split_pos] = split as u8;
        thread.cu_split_pos += 1;
        if split {
            size >>= 1;
            let log_size = log_size - 1;
            let ret = self.decode_cu_r(
                frame,
                last_frames,
                thread,
                gb,
                xpos,
                ypos,
                log_size,
                qp,
                sel_qp,
            );
            if ret < 0 {
                return ret;
            }
            let ret = self.decode_cu_r(
                frame,
                last_frames,
                thread,
                gb,
                xpos + size,
                ypos,
                log_size,
                qp,
                sel_qp,
            );
            if ret < 0 {
                return ret;
            }
            let ret = self.decode_cu_r(
                frame,
                last_frames,
                thread,
                gb,
                xpos,
                ypos + size,
                log_size,
                qp,
                sel_qp,
            );
            if ret < 0 {
                return ret;
            }
            let ret = self.decode_cu_r(
                frame,
                last_frames,
                thread,
                gb,
                xpos + size,
                ypos + size,
                log_size,
                qp,
                sel_qp,
            );
            if ret < 0 {
                return ret;
            }
            return 0;
        }

        let mut cu = CuContext::default();
        cu.xpos = xpos;
        cu.ypos = ypos;
        cu.pu_pos = (xpos >> 3) as usize + (ypos >> 3) as usize * self.pu_stride as usize;
        cu.blk_pos = (xpos >> 2) as usize + (ypos >> 2) as usize * self.blk_stride as usize;
        cu.cu_type = if self.pict_type != AV_PICTURE_TYPE_I {
            gb.get_bits(2) as i32
        } else {
            CU_INTRA
        };

        match cu.cu_type {
            CU_INTRA => {
                cu.pu_type = if size == 8 && gb.get_bits1() != 0 {
                    PU_QUARTERS
                } else {
                    PU_FULL
                };
                if cu.pu_type == PU_QUARTERS {
                    for i in 0..4 {
                        cu.imode[i] = read_intra_mode(gb, &mut cu.imode_param[i]);
                    }
                } else if size <= 32 {
                    cu.imode[0] = read_intra_mode(gb, &mut cu.imode_param[0]);
                } else {
                    cu.imode[0] = if gb.get_bits1() != 0 {
                        INTRAMODE_PLANE64
                    } else {
                        INTRAMODE_DC64
                    };
                }
            }
            CU_INTER_MV => {
                cu.pu_type = gb.get_bits(if size == 8 { 2 } else { 3 }) as i32;
                let count = pu_type_num_parts(cu.pu_type);
                for i in 0..count as usize {
                    self.read_mv_info(gb, &mut cu.mv[i], size, cu.pu_type);
                }
            }
            _ => {
                cu.pu_type = PU_FULL;
                cu.mv[0].mvref = SKIP_MV_REF[get_unary(gb, 0, 3) as usize];
            }
        }

        self.reconstruct(&cu, size);

        let split_i4x4 = cu.cu_type == CU_INTRA && size == 8 && cu.pu_type == PU_QUARTERS;

        match cu.cu_type {
            CU_INTRA => {
                let imode = self.blk_info[cu.blk_pos].imode;
                if !split_i4x4 {
                    let off = ypos * frame.linesize[0] + xpos;
                    populate_ipred(
                        self,
                        &mut cu,
                        &frame.data[0],
                        frame.linesize[0],
                        0,
                        0,
                        size,
                        true,
                    );
                    if pred_angle(
                        &cu.ipred,
                        &mut frame.data[0][off as usize..],
                        frame.linesize[0],
                        size,
                        imode,
                        1,
                    ) < 0
                    {
                        return AVERROR_INVALIDDATA;
                    }
                }
                for plane in 1..3 {
                    let off = (ypos >> 1) * frame.linesize[plane] + (xpos >> 1);
                    populate_ipred(
                        self,
                        &mut cu,
                        &frame.data[plane],
                        frame.linesize[plane],
                        0,
                        0,
                        size >> 1,
                        false,
                    );
                    if pred_angle(
                        &cu.ipred,
                        &mut frame.data[plane][off as usize..],
                        frame.linesize[plane],
                        size >> 1,
                        imode,
                        0,
                    ) < 0
                    {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
            _ => {
                let mut mv_x = xpos >> 2;
                let mut mv_y = ypos >> 2;
                let mut mv_pos = mv_y as usize * self.blk_stride as usize + mv_x as usize;
                let count = pu_type_num_parts(cu.pu_type);
                for part_no in 0..count {
                    let mv = self.blk_info[mv_pos].mv;
                    let mut dim = Dimensions::default();
                    get_mv_dimensions(&mut dim, cu.pu_type, part_no, size);
                    let bw = dim.w << 2;
                    let bh = dim.h << 2;
                    let bx = mv_x << 2;
                    let by = mv_y << 2;

                    if mv.mvref & 2 == 0 && !last_frames[LAST_PIC].is_allocated() {
                        return AVERROR_INVALIDDATA;
                    }
                    if mv.mvref & 6 != 0 && !last_frames[NEXT_PIC].is_allocated() {
                        return AVERROR_INVALIDDATA;
                    }

                    let data = &mut frame.data;
                    let (d0, r) = data.split_at_mut(1);
                    let (d1, d2) = r.split_at_mut(1);
                    let dst = [&mut d0[0][..], &mut d1[0][..], &mut d2[0][..]];
                    let ls = frame.linesize;

                    match mv.mvref {
                        MVREF_REF0 => mc(
                            self.awidth,
                            self.aheight,
                            dst,
                            ls,
                            &last_frames[LAST_PIC],
                            bx,
                            by,
                            bw,
                            bh,
                            mv.f_mv,
                            0,
                        ),
                        MVREF_REF1 => mc(
                            self.awidth,
                            self.aheight,
                            dst,
                            ls,
                            &last_frames[NEXT_PIC],
                            bx,
                            by,
                            bw,
                            bh,
                            mv.f_mv,
                            0,
                        ),
                        MVREF_BREF => mc(
                            self.awidth,
                            self.aheight,
                            dst,
                            ls,
                            &last_frames[NEXT_PIC],
                            bx,
                            by,
                            bw,
                            bh,
                            mv.b_mv,
                            0,
                        ),
                        MVREF_REF0ANDBREF => {
                            mc(
                                self.awidth,
                                self.aheight,
                                dst,
                                ls,
                                &last_frames[LAST_PIC],
                                bx,
                                by,
                                bw,
                                bh,
                                mv.f_mv,
                                0,
                            );
                            let avg_data = thread.avg_data();
                            let avg_ls = ThreadContext::AVG_LINESIZE;
                            mc(
                                self.awidth,
                                self.aheight,
                                avg_data,
                                avg_ls,
                                &last_frames[NEXT_PIC],
                                bx,
                                by,
                                bw,
                                bh,
                                mv.b_mv,
                                1,
                            );
                            let prev = [
                                &thread.avg_buffer[0..64 * 64],
                                &thread.avg_buffer[64 * 64..64 * 64 + 32 * 32],
                                &thread.avg_buffer[64 * 64 + 32 * 32..],
                            ];
                            avg(
                                frame,
                                prev,
                                avg_ls,
                                bx,
                                by,
                                bw,
                                bh,
                            );
                        }
                        _ => {
                            // av_assert0(0) — should never reach here
                        }
                    }
                    get_next_mv(
                        self,
                        &dim,
                        cu.pu_type,
                        part_no,
                        &mut mv_pos,
                        &mut mv_x,
                        &mut mv_y,
                    );
                }
            }
        }

        let ttype = if cu.cu_type == CU_SKIP {
            TRANSFORM_NONE
        } else if size >= 32 {
            TRANSFORM_16X16
        } else if size == 16 {
            if cu.cu_type == CU_INTRA || cu.pu_type == PU_FULL {
                TRANSFORM_16X16
            } else {
                TRANSFORM_4X4
            }
        } else if cu.pu_type == PU_FULL {
            TRANSFORM_8X8
        } else {
            TRANSFORM_4X4
        };

        let is_intra = cu.cu_type == CU_INTRA;
        if qp >= 32 {
            return AVERROR_INVALIDDATA;
        }
        let cu_pos = ((xpos & 63) >> 3) as usize + ((ypos & 63) >> 3) as usize * 8;

        let mut y_coeffs = [0i16; 16 * 16];
        let mut u_coeffs = [0i16; 8 * 8];
        let mut v_coeffs = [0i16; 8 * 8];

        match ttype {
            TRANSFORM_4X4 => {
                let subset = if is_intra { 0 } else { 2 };
                if size == 16 {
                    let cbp16 = if gb.get_bits1() != 0 {
                        decode_cbp16(gb, subset as usize, sel_qp)
                    } else {
                        0
                    };
                    if cbp16 != 0 {
                        decode_cu_4x4in16x16(
                            gb,
                            is_intra,
                            qp,
                            sel_qp,
                            &mut y_coeffs,
                            &mut u_coeffs,
                            &mut v_coeffs,
                            cbp16,
                        );
                        for y in 0..4 {
                            for x in 0..4 {
                                let i = y * 4 + x;
                                if (cbp16 >> i) & 1 != 0 {
                                    let off = (ypos + y * 4) * frame.linesize[0] + xpos + x * 4;
                                    ff_rv60_idct4x4_add(
                                        &y_coeffs[(i * 16) as usize..],
                                        &mut frame.data[0][off as usize..],
                                        frame.linesize[0] as isize,
                                    );
                                    thread.coded_blk[cu_pos + (y as usize / 2) * 8 + (x as usize / 2)] = 1;
                                }
                            }
                        }
                        for y in 0..2 {
                            for x in 0..2 {
                                let i = y * 2 + x;
                                let xoff = (xpos >> 1) + x * 4;
                                let yoff = (ypos >> 1) + y * 4;
                                if (cbp16 >> (16 + i)) & 1 != 0 {
                                    let off = yoff * frame.linesize[1] + xoff;
                                    ff_rv60_idct4x4_add(
                                        &u_coeffs[(i * 16) as usize..],
                                        &mut frame.data[1][off as usize..],
                                        frame.linesize[1] as isize,
                                    );
                                    thread.coded_blk[cu_pos + y as usize * 8 + x as usize] = 1;
                                }
                                if (cbp16 >> (20 + i)) & 1 != 0 {
                                    let off = yoff * frame.linesize[2] + xoff;
                                    ff_rv60_idct4x4_add(
                                        &v_coeffs[(i * 16) as usize..],
                                        &mut frame.data[2][off as usize..],
                                        frame.linesize[2] as isize,
                                    );
                                    thread.coded_blk[cu_pos + y as usize * 8 + x as usize] = 1;
                                }
                            }
                        }
                    }
                } else {
                    let cbp8 = decode_cbp8(gb, subset as usize, sel_qp);
                    if cbp8 != 0 {
                        thread.coded_blk[cu_pos] = 1;
                        decode_cu_8x8(
                            gb,
                            is_intra,
                            qp,
                            sel_qp,
                            &mut y_coeffs,
                            &mut u_coeffs,
                            &mut v_coeffs,
                            cbp8,
                            1,
                        );
                    }
                    for i in 0..4 {
                        let xoff = (i & 1) << 2;
                        let yoff = (i & 2) << 1;
                        if split_i4x4 {
                            let off = (ypos + yoff) * frame.linesize[0] + xpos + xoff;
                            let imode = self.blk_info
                                [cu.blk_pos + (i as usize >> 1) * self.blk_stride as usize + (i as usize & 1)]
                                .imode;
                            populate_ipred(
                                self,
                                &mut cu,
                                &frame.data[0],
                                frame.linesize[0],
                                xoff,
                                yoff,
                                4,
                                true,
                            );
                            if pred_angle(
                                &cu.ipred,
                                &mut frame.data[0][off as usize..],
                                frame.linesize[0],
                                4,
                                imode,
                                1,
                            ) < 0
                            {
                                return AVERROR_INVALIDDATA;
                            }
                        }
                        if (cbp8 >> i) & 1 != 0 {
                            let off = (ypos + yoff) * frame.linesize[0] + xpos + xoff;
                            ff_rv60_idct4x4_add(
                                &y_coeffs[(i * 16) as usize..],
                                &mut frame.data[0][off as usize..],
                                frame.linesize[0] as isize,
                            );
                        }
                    }
                    if (cbp8 >> 4) & 1 != 0 {
                        let off = (ypos >> 1) * frame.linesize[1] + (xpos >> 1);
                        ff_rv60_idct4x4_add(
                            &u_coeffs,
                            &mut frame.data[1][off as usize..],
                            frame.linesize[1] as isize,
                        );
                    }
                    if (cbp8 >> 5) & 1 != 0 {
                        let off = (ypos >> 1) * frame.linesize[2] + (xpos >> 1);
                        ff_rv60_idct4x4_add(
                            &v_coeffs,
                            &mut frame.data[2][off as usize..],
                            frame.linesize[2] as isize,
                        );
                    }
                }
            }
            TRANSFORM_8X8 => {
                let subset = if is_intra { 1 } else { 3 };
                let cbp8 = decode_cbp8(gb, subset as usize, sel_qp);
                if cbp8 != 0 {
                    thread.coded_blk[cu_pos] = 1;
                    decode_cu_8x8(
                        gb,
                        is_intra,
                        qp,
                        sel_qp,
                        &mut y_coeffs,
                        &mut u_coeffs,
                        &mut v_coeffs,
                        cbp8,
                        0,
                    );
                    if cbp8 & 0xF != 0 {
                        let off = ypos * frame.linesize[0] + xpos;
                        ff_rv60_idct8x8_add(
                            &y_coeffs,
                            &mut frame.data[0][off as usize..],
                            frame.linesize[0] as isize,
                        );
                    }
                    if (cbp8 >> 4) & 1 != 0 {
                        let off = (ypos >> 1) * frame.linesize[1] + (xpos >> 1);
                        ff_rv60_idct4x4_add(
                            &u_coeffs,
                            &mut frame.data[1][off as usize..],
                            frame.linesize[1] as isize,
                        );
                    }
                    if (cbp8 >> 5) & 1 != 0 {
                        let off = (ypos >> 1) * frame.linesize[2] + (xpos >> 1);
                        ff_rv60_idct4x4_add(
                            &v_coeffs,
                            &mut frame.data[2][off as usize..],
                            frame.linesize[2] as isize,
                        );
                    }
                }
            }
            TRANSFORM_16X16 => {
                let subset = if is_intra { 1 } else { 3 };
                let num_clusters = size >> 4;
                let cl_cbp = gb.get_bits(num_clusters * num_clusters);
                for y in 0..num_clusters {
                    for x in 0..num_clusters {
                        if (cl_cbp >> (y * num_clusters + x)) & 1 == 0 {
                            continue;
                        }
                        thread.coded_blk[cu_pos + y as usize * 2 * 8 + x as usize * 2 + 0] = 1;
                        thread.coded_blk[cu_pos + y as usize * 2 * 8 + x as usize * 2 + 1] = 1;
                        thread.coded_blk[cu_pos + y as usize * 2 * 8 + x as usize * 2 + 8] = 1;
                        thread.coded_blk[cu_pos + y as usize * 2 * 8 + x as usize * 2 + 9] = 1;
                        let super_cbp = decode_cbp16(gb, subset as usize, sel_qp);
                        if super_cbp != 0 {
                            decode_cu_16x16(
                                gb,
                                is_intra,
                                qp,
                                sel_qp,
                                &mut y_coeffs,
                                &mut u_coeffs,
                                &mut v_coeffs,
                                super_cbp,
                            );
                            if super_cbp & 0xFFFF != 0 {
                                let off = (ypos + y * 16) * frame.linesize[0] + xpos + x * 16;
                                ff_rv60_idct16x16_add(
                                    &y_coeffs,
                                    &mut frame.data[0][off as usize..],
                                    frame.linesize[0] as isize,
                                );
                            }
                            if (super_cbp >> 16) & 0xF != 0 {
                                let off = ((ypos >> 1) + y * 8) * frame.linesize[1]
                                    + (xpos >> 1)
                                    + x * 8;
                                ff_rv60_idct8x8_add(
                                    &u_coeffs,
                                    &mut frame.data[1][off as usize..],
                                    frame.linesize[1] as isize,
                                );
                            }
                            if (super_cbp >> 20) & 0xF != 0 {
                                let off = ((ypos >> 1) + y * 8) * frame.linesize[2]
                                    + (xpos >> 1)
                                    + x * 8;
                                ff_rv60_idct8x8_add(
                                    &v_coeffs,
                                    &mut frame.data[2][off as usize..],
                                    frame.linesize[2] as isize,
                                );
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        0
    }
}

// ============================================================================
// libavcodec/rv60dec.c — deblock_get_pos / deblock_set_strength / ...
// ============================================================================

impl Rv60Context {
    /// `deblock_get_pos` (rv60dec.c).
    pub fn deblock_get_pos(&self, xpos: i32, ypos: i32) -> usize {
        (ypos >> 2) as usize * self.dblk_stride as usize + (xpos >> 2) as usize
    }

    /// `deblock_set_strength` (rv60dec.c).
    pub fn deblock_set_strength(&mut self, xpos: i32, ypos: i32, size: i32, q: i32, strength: i32) {
        let pos = self.deblock_get_pos(xpos, ypos);
        let dsize = (size >> 2) as usize;
        let dval = ((q << 2) + strength) as u8;
        let dblk_stride = self.dblk_stride as usize;

        for x in 0..dsize {
            self.top_str[pos + x] = dval;
            self.top_str[pos + (dsize - 1) * dblk_stride + x] = dval;
        }

        for y in 0..dsize {
            self.left_str[pos + y * dblk_stride] = dval;
            self.left_str[pos + y * dblk_stride + dsize - 1] = dval;
        }
    }

    /// `deblock_get_top_strength` (rv60dec.c).
    pub fn deblock_get_top_strength(&self, pos: usize) -> i32 {
        (self.top_str[pos] & 3) as i32
    }

    /// `deblock_get_left_strength` (rv60dec.c).
    pub fn deblock_get_left_strength(&self, pos: usize) -> i32 {
        (self.left_str[pos] & 3) as i32
    }

    /// `deblock_set_top_strength` (rv60dec.c).
    pub fn deblock_set_top_strength(&mut self, pos: usize, strength: u8) {
        self.top_str[pos] |= strength;
    }

    /// `deblock_set_left_strength` (rv60dec.c).
    pub fn deblock_set_left_strength(&mut self, pos: usize, strength: u8) {
        self.left_str[pos] |= strength;
    }

    /// `derive_deblock_strength` (rv60dec.c).
    pub fn derive_deblock_strength(&mut self, xpos: i32, ypos: i32, size: i32) {
        let blk_pos = (ypos >> 2) as usize * self.blk_stride as usize + (xpos >> 2) as usize;
        let dblk_pos = self.deblock_get_pos(xpos, ypos);
        let bs = self.blk_stride as usize;
        let dbs = self.dblk_stride as usize;
        if ypos > 0 {
            for i in 0..size as usize {
                if self.deblock_get_top_strength(dblk_pos - dbs + i) == 0
                    && mvinfo_is_deblock_cand(
                        &self.blk_info[blk_pos + i].mv,
                        &self.blk_info[blk_pos - bs + i].mv,
                    )
                {
                    self.deblock_set_top_strength(dblk_pos + i, 1);
                }
            }
        }
        if xpos > 0 {
            for i in 0..size as usize {
                if self.deblock_get_left_strength(dblk_pos + i * dbs - 1) == 0
                    && mvinfo_is_deblock_cand(
                        &self.blk_info[blk_pos + i * bs].mv,
                        &self.blk_info[blk_pos + i * bs - 1].mv,
                    )
                {
                    self.deblock_set_left_strength(dblk_pos + i * dbs, 1);
                }
            }
        }
    }
}

/// `STRENGTH(el, lim)` (rv60dec.c).
#[inline]
fn strength(el: i32, lim: i32) -> i32 {
    if el.abs() < lim {
        3
    } else {
        1
    }
}

/// `CLIP_SYMM(a, b)` (rv60dec.c).
#[inline]
fn clip_symm(a: i32, b: i32) -> i32 {
    a.clamp(-b, b)
}

/// `filter_luma_edge` (rv60dec.c).
pub fn filter_luma_edge(
    dst: &mut [u8],
    base: usize,
    step: usize,
    stride: usize,
    mode1: i32,
    mode2: i32,
    lim1: i32,
    lim2: i32,
) {
    let mut diff_q1q0 = [0i16; 4];
    let mut diff_p1p0 = [0i16; 4];

    for i in 0..4 {
        let row = base + i * stride;
        diff_q1q0[i] = (dst[row - 2 * step] as i32 - dst[row - step] as i32) as i16;
        diff_p1p0[i] = (dst[row + step] as i32 - dst[row] as i32) as i16;
    }

    let str_p = strength(
        i32::from(diff_q1q0[0]) + i32::from(diff_q1q0[1]) + i32::from(diff_q1q0[2]) + i32::from(diff_q1q0[3]),
        lim2,
    );
    let str_q = strength(
        i32::from(diff_p1p0[0]) + i32::from(diff_p1p0[1]) + i32::from(diff_p1p0[2]) + i32::from(diff_p1p0[3]),
        lim2,
    );

    if str_p + str_q <= 2 {
        return;
    }

    let msum = (mode1 + mode2 + str_q + str_p) >> 1;
    let (maxprod, weak) = if str_q == 1 || str_p == 1 {
        (384, 1)
    } else {
        (256, 0)
    };

    for y in 0..4 {
        let row = base + y * stride;
        let diff_p0q0 = dst[row] as i32 - dst[row - step] as i32;
        let result = (lim1 * diff_p0q0.abs()) & -128;
        if diff_p0q0 != 0 && result <= maxprod {
            let diff_q1q2 = dst[row - 2 * step] as i32 - dst[row - 3 * step] as i32;
            let diff_p1p2 = dst[row + step] as i32 - dst[row + 2 * step] as i32;
            let delta;
            if weak != 0 {
                delta = clip_symm((diff_p0q0 + 1) >> 1, msum >> 1);
            } else {
                let diff_strg = (dst[row - 2 * step] as i32 - dst[row + step] as i32
                    + 4 * diff_p0q0
                    + 4)
                    >> 3;
                delta = clip_symm(diff_strg, msum);
            }
            dst[row - step] = av_clip_uint8(dst[row - step] as i32 + delta);
            dst[row] = av_clip_uint8(dst[row] as i32 - delta);
            if str_p != 1 && diff_q1q2.abs() <= (lim2 >> 2) {
                let diff = (i32::from(diff_q1q0[y]) + diff_q1q2 - delta) >> 1;
                let delta_q1 = if weak != 0 {
                    clip_symm(diff, mode1 >> 1)
                } else {
                    clip_symm(diff, mode1)
                };
                dst[row - 2 * step] = av_clip_uint8(dst[row - 2 * step] as i32 - delta_q1);
            }
            if str_q != 1 && diff_p1p2.abs() <= (lim2 >> 2) {
                let diff = (i32::from(diff_p1p0[y]) + diff_p1p2 + delta) >> 1;
                let delta_p1 = if weak != 0 {
                    clip_symm(diff, mode2 >> 1)
                } else {
                    clip_symm(diff, mode2)
                };
                dst[row + step] = av_clip_uint8(dst[row + step] as i32 - delta_p1);
            }
        }
    }
}

/// `filter_chroma_edge` (rv60dec.c).
pub fn filter_chroma_edge(
    dst: &mut [u8],
    base: usize,
    step: usize,
    stride: usize,
    mode1: i32,
    mode2: i32,
    lim1: i32,
    lim2: i32,
) {
    let diff_q = 4 * (dst[base - 2 * step] as i32 - dst[base - step] as i32).abs();
    let diff_p = 4 * (dst[base + step] as i32 - dst[base] as i32).abs();
    let str_q = strength(diff_q, lim2);
    let str_p = strength(diff_p, lim2);

    if str_p + str_q <= 2 {
        return;
    }

    let msum = (mode1 + mode2 + str_q + str_p) >> 1;
    let (maxprod, weak) = if str_q == 1 || str_p == 1 {
        (384, 1)
    } else {
        (256, 0)
    };

    for y in 0..2 {
        let row = base + y * stride;
        let diff_pq = dst[row] as i32 - dst[row - step] as i32;
        let result = (lim1 * diff_pq.abs()) & -128;
        if diff_pq != 0 && result <= maxprod {
            let delta;
            if weak != 0 {
                delta = clip_symm((diff_pq + 1) >> 1, msum >> 1);
            } else {
                let diff_strg = (dst[row - 2 * step] as i32 - dst[row + step] as i32
                    + 4 * diff_pq
                    + 4)
                    >> 3;
                delta = clip_symm(diff_strg, msum);
            }
            dst[row - step] = av_clip_uint8(dst[row - step] as i32 + delta);
            dst[row] = av_clip_uint8(dst[row] as i32 - delta);
        }
    }
}

/// `deblock_edge_ver` (rv60dec.c).
pub fn deblock_edge_ver(
    frame: &mut Frame,
    xpos: i32,
    ypos: i32,
    dblk_l: i32,
    dblk_r: i32,
    deblock_chroma: i32,
) {
    let qp_l = dblk_l >> 2;
    let str_l = dblk_l & 3;
    let qp_r = dblk_r >> 2;
    let str_r = dblk_r & 3;
    let dl_l = &RV60_DEBLOCK_LIMITS[qp_l as usize];
    let dl_r = &RV60_DEBLOCK_LIMITS[qp_r as usize];
    let mode_l = if str_l != 0 {
        dl_l[(str_l - 1) as usize] as i32
    } else {
        0
    };
    let mode_r = if str_r != 0 {
        dl_r[(str_r - 1) as usize] as i32
    } else {
        0
    };
    let lim1 = dl_r[2] as i32;
    let lim2 = dl_r[3] as i32 * 4;

    let off = (ypos * frame.linesize[0] + xpos) as usize;
    filter_luma_edge(
        &mut frame.data[0],
        off,
        1,
        frame.linesize[0] as usize,
        mode_l,
        mode_r,
        lim1,
        lim2,
    );
    if (str_l | str_r) >= 2 && deblock_chroma != 0 {
        for plane in 1..3 {
            let off = ((ypos >> 1) * frame.linesize[plane] + (xpos >> 1)) as usize;
            filter_chroma_edge(
                &mut frame.data[plane],
                off,
                1,
                frame.linesize[plane] as usize,
                mode_l,
                mode_r,
                lim1,
                lim2,
            );
        }
    }
}

/// `deblock_edge_hor` (rv60dec.c).
pub fn deblock_edge_hor(
    frame: &mut Frame,
    xpos: i32,
    ypos: i32,
    dblk_t: i32,
    dblk_d: i32,
    deblock_chroma: i32,
) {
    let qp_t = dblk_t >> 2;
    let str_t = dblk_t & 3;
    let qp_d = dblk_d >> 2;
    let str_d = dblk_d & 3;
    let dl_t = &RV60_DEBLOCK_LIMITS[qp_t as usize];
    let dl_d = &RV60_DEBLOCK_LIMITS[qp_d as usize];
    let mode_t = if str_t != 0 {
        dl_t[(str_t - 1) as usize] as i32
    } else {
        0
    };
    let mode_d = if str_d != 0 {
        dl_d[(str_d - 1) as usize] as i32
    } else {
        0
    };
    let lim1 = dl_d[2] as i32;
    let lim2 = dl_d[3] as i32 * 4;

    let off = (ypos * frame.linesize[0] + xpos) as usize;
    filter_luma_edge(
        &mut frame.data[0],
        off,
        frame.linesize[0] as usize,
        1,
        mode_t,
        mode_d,
        lim1,
        lim2,
    );
    if (str_t | str_d) >= 2 && deblock_chroma != 0 {
        for plane in 1..3 {
            let off = ((ypos >> 1) * frame.linesize[plane] + (xpos >> 1)) as usize;
            filter_chroma_edge(
                &mut frame.data[plane],
                off,
                frame.linesize[plane] as usize,
                1,
                mode_t,
                mode_d,
                lim1,
                lim2,
            );
        }
    }
}

impl Rv60Context {
    /// `deblock8x8` (rv60dec.c).
    pub fn deblock8x8(&self, frame: &mut Frame, xpos: i32, ypos: i32, dblkpos: usize) {
        let dbs = self.dblk_stride as usize;
        if xpos > 0 {
            if ypos > 0 {
                let str_l = self.left_str[dblkpos - dbs - 1];
                let str_r = self.left_str[dblkpos - dbs];
                if (str_l | str_r) & 3 != 0 {
                    deblock_edge_ver(
                        frame,
                        xpos,
                        ypos - 4,
                        str_l as i32,
                        str_r as i32,
                        self.deblock_chroma,
                    );
                }
            }
            {
                let str_l = self.left_str[dblkpos - 1];
                let str_r = self.left_str[dblkpos];
                if (str_l | str_r) & 3 != 0 {
                    deblock_edge_ver(
                        frame,
                        xpos,
                        ypos,
                        str_l as i32,
                        str_r as i32,
                        self.deblock_chroma,
                    );
                }
            }
            if ypos + 8 >= self.aheight {
                let str_l = self.left_str[dblkpos + dbs - 1];
                let str_r = self.left_str[dblkpos + dbs];
                if (str_l | str_r) & 3 != 0 {
                    deblock_edge_ver(
                        frame,
                        xpos,
                        ypos + 4,
                        str_l as i32,
                        str_r as i32,
                        self.deblock_chroma,
                    );
                }
            }
        }
        if ypos > 0 {
            if xpos > 0 {
                let str_t = self.top_str[dblkpos - dbs - 1];
                let str_d = self.top_str[dblkpos - 1];
                if (str_t | str_d) & 3 != 0 {
                    deblock_edge_hor(
                        frame,
                        xpos - 4,
                        ypos,
                        str_t as i32,
                        str_d as i32,
                        self.deblock_chroma,
                    );
                }
            }
            {
                let str_t = self.top_str[dblkpos - dbs];
                let str_d = self.top_str[dblkpos];
                if (str_t | str_d) & 3 != 0 {
                    deblock_edge_hor(
                        frame,
                        xpos,
                        ypos,
                        str_t as i32,
                        str_d as i32,
                        self.deblock_chroma,
                    );
                }
            }
            if xpos + 8 >= self.awidth {
                let str_t = self.top_str[dblkpos - dbs + 1];
                let str_d = self.top_str[dblkpos + 1];
                if (str_t | str_d) & 3 != 0 {
                    deblock_edge_hor(
                        frame,
                        xpos + 4,
                        ypos,
                        str_t as i32,
                        str_d as i32,
                        self.deblock_chroma,
                    );
                }
            }
        }
    }

    /// `deblock` (rv60dec.c).
    pub fn deblock(&self, frame: &mut Frame, xpos: i32, ypos: i32, size: i32, dpos: usize) {
        for x in 0..size >> 3 {
            self.deblock8x8(frame, xpos + x * 8, ypos, dpos + x as usize * 2);
        }

        for y in 1..size >> 3 {
            self.deblock8x8(
                frame,
                xpos,
                ypos + y * 8,
                dpos + y as usize * 2 * self.dblk_stride as usize,
            );
        }
    }

    /// `deblock_cu_r` (rv60dec.c).
    pub fn deblock_cu_r(
        &mut self,
        frame: &mut Frame,
        thread: &mut ThreadContext,
        xpos: i32,
        ypos: i32,
        log_size: i32,
        qp: i32,
    ) {
        if xpos >= self.awidth || ypos >= self.aheight {
            return;
        }

        if thread.cu_split[thread.cu_split_pos] != 0 {
            thread.cu_split_pos += 1;
            let hsize = 1 << (log_size - 1);
            let log_size = log_size - 1;
            self.deblock_cu_r(frame, thread, xpos, ypos, log_size, qp);
            self.deblock_cu_r(frame, thread, xpos + hsize, ypos, log_size, qp);
            self.deblock_cu_r(frame, thread, xpos, ypos + hsize, log_size, qp);
            self.deblock_cu_r(frame, thread, xpos + hsize, ypos + hsize, log_size, qp);
            return;
        }
        thread.cu_split_pos += 1;

        let pu_pos = (ypos >> 3) as usize * self.pu_stride as usize + (xpos >> 3) as usize;
        let cu_type = self.pu_info[pu_pos].cu_type;
        let tsize = match log_size {
            3 => 3,
            4 => {
                if cu_type != 0 && self.pu_info[pu_pos].pu_type != 0 {
                    3
                } else {
                    4
                }
            }
            5 | 6 => 4,
            _ => 0,
        };
        let ntiles = 1 << (log_size - tsize);

        for ty in 0..ntiles {
            for tx in 0..ntiles {
                let x = xpos + (tx << tsize);
                let y = ypos + (ty << tsize);
                let cu_pos = ((y & 63) >> 3) as usize * 8 + ((x & 63) >> 3) as usize;

                if cu_type == CU_INTRA {
                    self.deblock_set_strength(x, y, 1 << tsize, qp, 2);
                } else if cu_type != CU_SKIP && thread.coded_blk[cu_pos] != 0 {
                    self.deblock_set_strength(x, y, 1 << tsize, qp, 1);
                } else {
                    self.deblock_set_strength(x, y, 1 << tsize, qp, 0);
                    self.derive_deblock_strength(x, y, 1 << (tsize - 2));
                }

                let dpos = self.deblock_get_pos(x, y);
                self.deblock(frame, x, y, 1 << tsize, dpos);
            }
        }
    }
}

// ============================================================================
// libavcodec/rv60dec.c — read_qp_offset / calc_sel_qp
// ============================================================================

/// `read_qp_offset` (rv60dec.c).
pub fn read_qp_offset(gb: &mut GetBitContext, qp_off_type: i32) -> i32 {
    match qp_off_type {
        0 => 0,
        1 => {
            let val = read_code012(gb);
            if val != 2 {
                val
            } else {
                -1
            }
        }
        _ => {
            if gb.get_bits1() == 0 {
                return 0;
            }
            let val = gb.get_bits(2);
            if val & 2 == 0 {
                val as i32 + 1
            } else {
                -((val & 1) as i32 + 1)
            }
        }
    }
}

/// `calc_sel_qp` (rv60dec.c).
pub fn calc_sel_qp(osvquant: i32, qp: i32) -> i32 {
    match osvquant {
        0 => qp,
        1 => {
            if qp <= 25 {
                qp + 5
            } else {
                qp
            }
        }
        _ => {
            if qp <= 18 {
                qp + 10
            } else if qp <= 25 {
                qp + 5
            } else {
                qp
            }
        }
    }
}

// ============================================================================
// libavcodec/rv60dec.c — decode_slice
// ============================================================================

impl Rv60Context {
    /// `decode_slice` (rv60dec.c).  `packet` is the whole packet (the C
    /// `s->slice[cu_y].data` points into it).
    pub fn decode_slice(
        &mut self,
        frame: &mut Frame,
        last_frames: &[Frame; 3],
        packet: &[u8],
        cu_y: i32,
    ) -> i32 {
        let mut thread = ThreadContext::default();

        let slice = &self.slice[cu_y as usize];
        let data = &packet[slice.data..slice.data + slice.data_size as usize];
        let mut gb = GetBitContext::init_get_bits(data);

        for cu_x in 0..self.cu_width {
            let qp = self.qp + read_qp_offset(&mut gb, self.qp_off_type);
            if qp < 0 || qp >= 64 {
                return AVERROR_INVALIDDATA;
            }
            let sel_qp = calc_sel_qp(self.osvquant, qp);

            thread.coded_blk = [0; 64];
            thread.cu_split_pos = 0;

            let ret = self.decode_cu_r(
                frame,
                last_frames,
                &mut thread,
                &mut gb,
                cu_x << 6,
                cu_y << 6,
                6,
                qp,
                sel_qp,
            );
            if ret < 0 {
                return ret;
            }

            if self.deblock != 0 {
                thread.cu_split_pos = 0;
                self.deblock_cu_r(frame, &mut thread, cu_x << 6, cu_y << 6, 6, qp);
            }
        }

        0
    }
}

// ============================================================================
// libavcodec/rv60dec.c — rv60_decode_frame / rv60_flush / rv60_decode_end
// ============================================================================

/// `rv60_flush` (rv60dec.c) — unref all three reference frames.
pub fn rv60_flush(last_frame: &mut [Frame; 3]) {
    for i in 0..3 {
        last_frame[i].unref();
    }
}

/// The RealVideo 6.0 decoder (`ff_rv60_decoder`).
pub struct Rv60Decoder {
    ctx: Rv60Context,
    last_frame: [Frame; 3],
    queue: VecDeque<Frame>,
    flushed: bool,
    opened: bool,
    skip_frame: i32,
}

impl Default for Rv60Decoder {
    fn default() -> Self {
        Self {
            ctx: Rv60Context::new(),
            last_frame: [Frame::default(), Frame::default(), Frame::default()],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            skip_frame: 0,
        }
    }
}

impl Rv60Decoder {
    /// `rv60_decode_init`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avctx->skip_frame` setter (default `AVDISCARD_DEFAULT` = 0).
    pub fn set_skip_frame(&mut self, skip_frame: i32) {
        self.skip_frame = skip_frame;
    }

    /// `rv60_decode_frame` — decode one packet, returning the output frame
    /// (if any).  `pkt` is the raw packet payload; `pkt_pts` is
    /// `avpkt->pts`.
    pub fn decode_packet(&mut self, pkt: &[u8], pkt_pts: i64) -> Result<Option<Frame>, i32> {
        if pkt.is_empty() {
            if self.last_frame[NEXT_PIC].is_allocated() {
                let f = std::mem::replace(&mut self.last_frame[NEXT_PIC], Frame::default());
                return Ok(Some(f));
            }
            return Ok(None);
        }

        if pkt.len() < 9 {
            return Err(AVERROR_INVALIDDATA);
        }

        let header_size = pkt[0] as usize * 8 + 9;
        if pkt.len() < header_size {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetBitContext::init_get_bits(&pkt[header_size..]);

        let mut width = 0i32;
        let mut height = 0i32;
        let ret = self.ctx.read_frame_header(&mut gb, &mut width, &mut height);
        if ret < 0 {
            return Err(ret);
        }

        if (self.skip_frame >= AVDISCARD_NONREF && self.ctx.pict_type == AV_PICTURE_TYPE_B)
            || (self.skip_frame >= AVDISCARD_NONKEY
                && self.ctx.pict_type != AV_PICTURE_TYPE_I)
            || self.skip_frame >= AVDISCARD_ALL
        {
            return Ok(None);
        }

        if self.ctx.pict_type != AV_PICTURE_TYPE_B {
            self.last_frame.swap(NEXT_PIC, LAST_PIC);
        }

        if (self.ctx.pict_type == AV_PICTURE_TYPE_P && !self.last_frame[LAST_PIC].is_allocated())
            || (self.ctx.pict_type == AV_PICTURE_TYPE_B
                && (!self.last_frame[LAST_PIC].is_allocated()
                    || !self.last_frame[NEXT_PIC].is_allocated()))
        {
            return Err(AVERROR_INVALIDDATA);
        }

        self.last_frame[CUR_PIC].pict_type = self.ctx.pict_type;
        if self.ctx.pict_type == AV_PICTURE_TYPE_I {
            self.last_frame[CUR_PIC].flags |= AV_FRAME_FLAG_KEY;
        }

        let ret = self
            .ctx
            .update_dimensions_clear_info(width, height, &mut self.last_frame);
        if ret < 0 {
            return Err(ret);
        }

        if !self.last_frame[CUR_PIC].is_allocated() {
            self.last_frame[CUR_PIC]
                .alloc(width, height, pkt_pts)
                .map_err(|_| AVERROR_INVALIDDATA)?;
        }

        let ret = self.ctx.read_slice_sizes(&mut gb);
        if ret < 0 {
            return Err(ret);
        }

        let mut ofs = (gb.get_bits_count() / 8) as usize;

        for i in 0..self.ctx.cu_height as usize {
            if ofs >= pkt.len() - header_size {
                return Err(AVERROR_INVALIDDATA);
            }
            self.ctx.slice[i].data = header_size + ofs;
            self.ctx.slice[i].data_size = self.ctx.slice[i]
                .size
                .min((pkt.len() - header_size - ofs) as i32);
            if self.ctx.slice[i].size > i32::MAX - ofs as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            ofs += self.ctx.slice[i].size as usize;
        }

        let _ = progress_init(self.ctx.cu_height as u32);

        // execute2 (return value ignored, as in C)
        let cu_height = self.ctx.cu_height;
        for cu_y in 0..cu_height {
            let mut frame = std::mem::replace(&mut self.last_frame[CUR_PIC], Frame::default());
            let _ = self
                .ctx
                .decode_slice(&mut frame, &self.last_frame, pkt, cu_y);
            self.last_frame[CUR_PIC] = frame;
        }

        let mut out: Option<Frame> = None;
        if self.ctx.pict_type == AV_PICTURE_TYPE_B {
            out = Some(std::mem::replace(
                &mut self.last_frame[CUR_PIC],
                Frame::default(),
            ));
        } else if self.last_frame[LAST_PIC].is_allocated() {
            out = Some(self.last_frame[LAST_PIC].clone());
        }

        if self.ctx.pict_type != AV_PICTURE_TYPE_B {
            self.last_frame[NEXT_PIC].unref();
            self.last_frame.swap(CUR_PIC, NEXT_PIC);
        }

        if self.ctx.pict_type != AV_PICTURE_TYPE_B {
            self.ctx.ref_pts[0] = self.ctx.ref_pts[1];
            self.ctx.ref_pts[1] = pkt_pts as u64;

            self.ctx.ref_ts[0] = self.ctx.ref_ts[1];
            self.ctx.ref_ts[1] = self.ctx.ts as u32;

            if self.ctx.ref_pts[1] > self.ctx.ref_pts[0] && self.ctx.ref_ts[1] > self.ctx.ref_ts[0]
            {
                self.ctx.ts_scale = (self.ctx.ref_pts[1] - self.ctx.ref_pts[0])
                    / (self.ctx.ref_ts[1] - self.ctx.ref_ts[0]) as u64;
            }
        } else if let Some(f) = out.as_mut() {
            // frame->pts = ref_pts[0] + (ts - ref_ts[0]) * ts_scale (unsigned)
            let d = (self.ctx.ts as u32).wrapping_sub(self.ctx.ref_ts[0]) as u64;
            f.pts = self
                .ctx
                .ref_pts[0]
                .wrapping_add(d.wrapping_mul(self.ctx.ts_scale)) as i64;
        }

        Ok(out)
    }
}

impl Decoder for Rv60Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // avctx->width / avctx->height are set by the caller (demuxer)
        // before avcodec_open2; ff_decode_preinit validates them via
        // ff_set_dimensions when both are positive.  The first
        // update_dimensions_clear_info compares against them, so they
        // must be mirrored here (otherwise the first packet would take
        // the dimension-change branch and unref the frames).
        if par.width > 0 && par.height > 0 {
            self.ctx.width = par.width;
            self.ctx.height = par.height;
        }
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                let frame = self.decode_packet(&[], AV_NOPTS_VALUE)?;
                if let Some(f) = frame {
                    self.queue.push_back(f);
                }
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame = self.decode_packet(pkt.data(), pkt.pts)?;
                if let Some(f) = frame {
                    self.queue.push_back(f);
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f.to_avframe()),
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
        // rv60_flush only unrefs the three reference frames; the rest of
        // the context (ref_pts / ref_ts / ts_scale, ...) persists across
        // avcodec_flush_buffers exactly like in C.
        rv60_flush(&mut self.last_frame);
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RV60
    }

    fn name(&self) -> &'static str {
        "rv60"
    }
}
