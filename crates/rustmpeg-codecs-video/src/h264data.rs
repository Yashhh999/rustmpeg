//! H.264/AVC/JVT/14496-10 codec data tables - port of
//! `libavcodec/h264data.c` (`FFmpeg` release/9.1).
//!
//! The C file consists only of `const` tables (no functions), so the port is
//! the same tables, entry for entry, under the exact C symbol names:
//!
//! - `ff_h264_golomb_to_pict_type`: CAVLC `mb_type` golomb index -> picture
//!   type (`h264_cavlc.c`).
//! - `ff_h264_golomb_to_intra4x4_cbp` / `ff_h264_golomb_to_inter_cbp`:
//!   golomb index -> coded block pattern (`h264_cavlc.c`).
//! - `ff_h264_chroma_dc_scan` / `ff_h264_chroma422_dc_scan`: chroma DC
//!   coefficient scan orders (`h264_cavlc.c`).
//! - `ff_h264_i_mb_type_info` / `ff_h264_p_mb_type_info` /
//!   `ff_h264_p_sub_mb_type_info` / `ff_h264_b_mb_type_info` /
//!   `ff_h264_b_sub_mb_type_info`: macroblock type descriptors
//!   (`h264_cavlc.c`, `h264_cabac.c`).
//! - `ff_h264_dequant4_coeff_init` / `ff_h264_dequant8_coeff_init_scan` /
//!   `ff_h264_dequant8_coeff_init`: dequantisation initialisers
//!   (`h264_ps.c`).
//! - `ff_h264_quant_rem6` / `ff_h264_quant_div6`: QP modulo/division helpers
//!   (`h264_ps.c`).
//! - `ff_h264_chroma_qp`: chroma QP mapping for bit depths 8..=14
//!   (`h264_ps.c`).
//!
//! Oracle: the fixtures in `tests/oracle_video_h264data.rs` were hex-dumped
//! from the pinned release/9.1 C file compiled verbatim with gcc (stub
//! headers reproduce only the types/macros the translation unit needs), and
//! every table was additionally located byte for byte inside the shipped
//! ffmpeg 9.1 binary.

use rustmpeg_util::frame::picture_type::{B, I, P, SI, SP};

/// `QP_MAX_NUM` (h264.h): `51 + 6*6`, the maximum supported QP.
pub const QP_MAX_NUM: usize = 51 + 6 * 6;

/// `IMbInfo` (h264data.h): intra macroblock type descriptor.
///
/// C layout: `uint16_t type; uint8_t pred_mode; uint8_t cbp;` (4 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IMbInfo {
    pub typ: u16,
    pub pred_mode: u8,
    pub cbp: u8,
}

/// `PMbInfo` (h264data.h): inter macroblock type descriptor.
///
/// C layout: `uint16_t type; uint8_t partition_count;` (4 bytes with the
/// trailing padding byte).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PMbInfo {
    pub typ: u16,
    pub partition_count: u8,
}

// MB_TYPE_* flags (mpegutils.h + h264_parse.h), narrowed to the `uint16_t`
// field type of `IMbInfo` / `PMbInfo`.
const MB_TYPE_INTRA4X4: u16 = 1 << 0;
const MB_TYPE_INTRA16X16: u16 = 1 << 1;
const MB_TYPE_INTRA_PCM: u16 = 1 << 2;
const MB_TYPE_16X16: u16 = 1 << 3;
const MB_TYPE_16X8: u16 = 1 << 4;
const MB_TYPE_8X16: u16 = 1 << 5;
const MB_TYPE_8X8: u16 = 1 << 6;
const MB_TYPE_DIRECT2: u16 = 1 << 8;
const MB_TYPE_REF0: u16 = 1 << 9;
const MB_TYPE_P0L0: u16 = 1 << 12;
const MB_TYPE_P1L0: u16 = 1 << 13;
const MB_TYPE_P0L1: u16 = 1 << 14;
const MB_TYPE_P1L1: u16 = 1 << 15;
const MB_TYPE_L0: u16 = MB_TYPE_P0L0 | MB_TYPE_P1L0;
const MB_TYPE_L1: u16 = MB_TYPE_P0L1 | MB_TYPE_P1L1;
const MB_TYPE_L0L1: u16 = MB_TYPE_L0 | MB_TYPE_L1;

/// `ff_h264_golomb_to_pict_type[5]` (h264data.c): CAVLC `mb_type` golomb
/// index -> picture type.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
#[allow(clippy::cast_possible_truncation)] // AV_PICTURE_TYPE_* are i32 in the crate
pub const ff_h264_golomb_to_pict_type: [u8; 5] = [P as u8, B as u8, I as u8, SP as u8, SI as u8];

/// `ff_h264_golomb_to_intra4x4_cbp[48]` (h264data.c): golomb index ->
/// intra 4x4 coded block pattern.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_golomb_to_intra4x4_cbp: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// `ff_h264_golomb_to_inter_cbp[48]` (h264data.c): golomb index -> inter
/// coded block pattern.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_golomb_to_inter_cbp: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// `ff_h264_chroma_dc_scan[4]` (h264data.c): 4:2:0 chroma DC scan order.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
#[allow(clippy::erasing_op, clippy::identity_op)] // literal C scan expressions
pub const ff_h264_chroma_dc_scan: [u8; 4] = [
    (0 + 0 * 2) * 16,
    (1 + 0 * 2) * 16,
    (0 + 1 * 2) * 16,
    (1 + 1 * 2) * 16,
];

/// `ff_h264_chroma422_dc_scan[8]` (h264data.c): 4:2:2 chroma DC scan order.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
#[allow(clippy::erasing_op, clippy::identity_op)] // literal C scan expressions
pub const ff_h264_chroma422_dc_scan: [u8; 8] = [
    (0 + 0 * 2) * 16,
    (0 + 1 * 2) * 16,
    (1 + 0 * 2) * 16,
    (0 + 2 * 2) * 16,
    (0 + 3 * 2) * 16,
    (1 + 1 * 2) * 16,
    (1 + 2 * 2) * 16,
    (1 + 3 * 2) * 16,
];

/// `ff_h264_i_mb_type_info[26]` (h264data.c): intra macroblock type
/// descriptors, indexed by the CAVLC/CABAC `mb_type`.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
#[allow(clippy::identity_op)] // literal C "15 + 0" etc.
pub const ff_h264_i_mb_type_info: [IMbInfo; 26] = [
    // C: { MB_TYPE_INTRA4x4, -1, -1 }
    IMbInfo {
        typ: MB_TYPE_INTRA4X4,
        pred_mode: u8::MAX,
        cbp: u8::MAX,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 2,
        cbp: 0,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 1,
        cbp: 0,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 0,
        cbp: 0,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 3,
        cbp: 0,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 2,
        cbp: 16,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 1,
        cbp: 16,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 0,
        cbp: 16,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 3,
        cbp: 16,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 2,
        cbp: 32,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 1,
        cbp: 32,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 0,
        cbp: 32,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 3,
        cbp: 32,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 2,
        cbp: 15 + 0,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 1,
        cbp: 15 + 0,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 0,
        cbp: 15 + 0,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 3,
        cbp: 15 + 0,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 2,
        cbp: 15 + 16,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 1,
        cbp: 15 + 16,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 0,
        cbp: 15 + 16,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 3,
        cbp: 15 + 16,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 2,
        cbp: 15 + 32,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 1,
        cbp: 15 + 32,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 0,
        cbp: 15 + 32,
    },
    IMbInfo {
        typ: MB_TYPE_INTRA16X16,
        pred_mode: 3,
        cbp: 15 + 32,
    },
    // C: { MB_TYPE_INTRA_PCM, -1, -1 }
    IMbInfo {
        typ: MB_TYPE_INTRA_PCM,
        pred_mode: u8::MAX,
        cbp: u8::MAX,
    },
];

/// `ff_h264_p_mb_type_info[5]` (h264data.c): P macroblock type descriptors.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_p_mb_type_info: [PMbInfo; 5] = [
    PMbInfo {
        typ: MB_TYPE_16X16 | MB_TYPE_P0L0,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        partition_count: 4,
    },
    PMbInfo {
        typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_REF0,
        partition_count: 4,
    },
];

/// `ff_h264_p_sub_mb_type_info[4]` (h264data.c): P sub-macroblock type
/// descriptors.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_p_sub_mb_type_info: [PMbInfo; 4] = [
    PMbInfo {
        typ: MB_TYPE_16X16 | MB_TYPE_P0L0,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X8 | MB_TYPE_P0L0,
        partition_count: 4,
    },
];

/// `ff_h264_b_mb_type_info[23]` (h264data.c): B macroblock type descriptors.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_b_mb_type_info: [PMbInfo; 23] = [
    PMbInfo {
        typ: MB_TYPE_DIRECT2 | MB_TYPE_L0L1,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X16 | MB_TYPE_P0L0,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X16 | MB_TYPE_P0L1,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 4,
    },
];

/// `ff_h264_b_sub_mb_type_info[13]` (h264data.c): B sub-macroblock type
/// descriptors.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_b_sub_mb_type_info: [PMbInfo; 13] = [
    PMbInfo {
        typ: MB_TYPE_DIRECT2,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X16 | MB_TYPE_P0L0,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X16 | MB_TYPE_P0L1,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        partition_count: 1,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 2,
    },
    PMbInfo {
        typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        partition_count: 4,
    },
    PMbInfo {
        typ: MB_TYPE_8X8 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        partition_count: 4,
    },
    PMbInfo {
        typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        partition_count: 4,
    },
];

/// `ff_h264_dequant4_coeff_init[6][3]` (h264data.c): 4x4 dequantisation
/// initialiser, indexed by QP / 6.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_dequant4_coeff_init: [[u8; 3]; 6] = [
    [10, 13, 16],
    [11, 14, 18],
    [13, 16, 20],
    [14, 18, 23],
    [16, 20, 25],
    [18, 23, 29],
];

/// `ff_h264_dequant8_coeff_init_scan[16]` (h264data.c): 8x8 dequantisation
/// initialiser scan.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_dequant8_coeff_init_scan: [u8; 16] =
    [0, 3, 4, 3, 3, 1, 5, 1, 4, 5, 2, 5, 3, 1, 5, 1];

/// `ff_h264_dequant8_coeff_init[6][6]` (h264data.c): 8x8 dequantisation
/// initialiser, indexed by QP / 6.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_dequant8_coeff_init: [[u8; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// `ff_h264_quant_rem6[QP_MAX_NUM + 1]` (h264data.c): `qp % 6`.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_quant_rem6: [u8; QP_MAX_NUM + 1] = [
    0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1,
    2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3,
    4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3,
];

/// `ff_h264_quant_div6[QP_MAX_NUM + 1]` (h264data.c): `qp / 6`.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_quant_div6: [u8; QP_MAX_NUM + 1] = [
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5,
    5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 10, 10, 10,
    10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 14, 14, 14,
    14,
];

/// `#define QP(qP, depth) ((qP) + 6 * ((depth) - 8))` (h264data.c).
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // the C result is assigned to uint8_t
const fn qp(q_p: i32, depth: i32) -> u8 {
    (q_p + 6 * (depth - 8)) as u8
}

/// The 52 `qP` arguments of `CHROMA_QP_TABLE_END`, in source order.
const CHROMA_QP_TABLE_END_QP: [i32; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39,
    39, 39,
];

/// One row of `ff_h264_chroma_qp`: `6 * (depth - 8)` identity entries
/// followed by `CHROMA_QP_TABLE_END(depth)`, zero-padded to `QP_MAX_NUM + 1`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // the C result is assigned to uint8_t
const fn chroma_qp_row(depth: i32) -> [u8; QP_MAX_NUM + 1] {
    let mut row = [0u8; QP_MAX_NUM + 1];
    let lead = 6 * (depth - 8);
    let mut i = 0usize;
    while i < lead as usize {
        row[i] = i as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 52 {
        row[lead as usize + j] = qp(CHROMA_QP_TABLE_END_QP[j], depth);
        j += 1;
    }
    row
}

/// `ff_h264_chroma_qp[7][QP_MAX_NUM + 1]` (h264data.c): chroma QP mapping
/// for bit depths 8..=14. Row `depth - 8` starts with `6 * (depth - 8)`
/// identity entries, then the 52-entry `CHROMA_QP_TABLE_END(depth)` tail; the
/// remaining entries are zero (the C initialiser is shorter than the row).
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_h264_chroma_qp: [[u8; QP_MAX_NUM + 1]; 7] = [
    chroma_qp_row(8),
    chroma_qp_row(9),
    chroma_qp_row(10),
    chroma_qp_row(11),
    chroma_qp_row(12),
    chroma_qp_row(13),
    chroma_qp_row(14),
];

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn table_invariants() {
        // ff_h264_golomb_to_pict_type is P, B, I, SP, SI.
        assert_eq!(ff_h264_golomb_to_pict_type, [2, 3, 1, 6, 5]);

        // Both CBP tables are permutations of 0..=47.
        for (name, table) in [
            ("intra4x4", &ff_h264_golomb_to_intra4x4_cbp[..]),
            ("inter", &ff_h264_golomb_to_inter_cbp[..]),
        ] {
            let mut seen = [false; 48];
            for &v in table {
                assert!((v as usize) < 48, "{name} cbp value {v} out of range");
                seen[v as usize] = true;
            }
            assert!(
                seen.iter().all(|&s| s),
                "{name} cbp table is a permutation of 0..=47"
            );
        }

        // Chroma DC scan orders.
        assert_eq!(ff_h264_chroma_dc_scan, [0, 16, 32, 48]);
        assert_eq!(ff_h264_chroma422_dc_scan, [0, 32, 16, 64, 96, 48, 80, 112]);

        // Struct layout matches the C headers (uint16_t + uint8_t + uint8_t).
        assert_eq!(size_of::<IMbInfo>(), 4);
        assert_eq!(align_of::<IMbInfo>(), 2);
        assert_eq!(offset_of!(IMbInfo, typ), 0);
        assert_eq!(offset_of!(IMbInfo, pred_mode), 2);
        assert_eq!(offset_of!(IMbInfo, cbp), 3);
        assert_eq!(size_of::<PMbInfo>(), 4);
        assert_eq!(align_of::<PMbInfo>(), 2);
        assert_eq!(offset_of!(PMbInfo, typ), 0);
        assert_eq!(offset_of!(PMbInfo, partition_count), 2);

        // The first and last intra descriptors are the -1 sentinels.
        assert_eq!(
            ff_h264_i_mb_type_info[0],
            IMbInfo {
                typ: MB_TYPE_INTRA4X4,
                pred_mode: u8::MAX,
                cbp: u8::MAX
            }
        );
        assert_eq!(
            ff_h264_i_mb_type_info[25],
            IMbInfo {
                typ: MB_TYPE_INTRA_PCM,
                pred_mode: u8::MAX,
                cbp: u8::MAX
            }
        );
        for entry in &ff_h264_i_mb_type_info[1..25] {
            assert_eq!(entry.typ, MB_TYPE_INTRA16X16);
        }

        // ff_h264_quant_rem6 / ff_h264_quant_div6 are qp % 6 / qp / 6.
        for (i, (&rem, &div)) in ff_h264_quant_rem6
            .iter()
            .zip(&ff_h264_quant_div6)
            .enumerate()
        {
            assert_eq!(rem, (i % 6) as u8, "quant_rem6[{i}]");
            assert_eq!(div, (i / 6) as u8, "quant_div6[{i}]");
        }

        // Every chroma QP row is the identity lead + the 52-entry tail.
        for (depth, row) in (8i32..=14).zip(&ff_h264_chroma_qp) {
            let lead = (6 * (depth - 8)) as usize;
            for (i, &v) in row.iter().enumerate() {
                let want = if i < lead {
                    i as u8
                } else if i < lead + 52 {
                    let q_p = CHROMA_QP_TABLE_END_QP[i - lead];
                    (q_p + 6 * (depth - 8)) as u8
                } else {
                    0
                };
                assert_eq!(v, want, "chroma_qp[{depth}][{i}]");
            }
        }
    }
}
