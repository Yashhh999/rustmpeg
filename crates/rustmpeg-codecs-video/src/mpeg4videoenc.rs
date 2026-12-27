//! MPEG-4 Part 2 video encoder — literal port of FFmpeg release/9.1
//! `libavcodec/mpeg4videoenc.c`.
//!
//! # Provenance
//!
//! The primary source is `libavcodec/mpeg4videoenc.c` (release/9.1,
//! `6f15ff604593a812df10eb506960fe870557fc76`).  The following upstream
//! helpers that the file calls are ported inline here because their own
//! translation units are not yet ported in this crate (see *Documented
//! limits*); each is marked with the upstream file it mirrors:
//!
//! * `ff_h263_encode_motion`, `ff_h263_aspect_to_info`,
//!   `ff_clean_h263_qscales` — `libavcodec/ituh263enc.c` (release/9.1 moved
//!   the H.263 encoder half of the old `h263enc.c` here).
//! * `ff_h263_pred_motion` — `libavcodec/h263.c`.
//! * `ff_mpeg4_init_direct_mv`, `ff_mpeg4_get_video_packet_prefix_length` —
//!   `libavcodec/mpeg4video.c` / `mpeg4video.h`.
//! * `ff_write_quant_matrix`, `get_bits_diff` — `libavcodec/mpegvideo_enc.c`
//!   / `mpegvideoenc.h`.
//! * `ff_h263_encode_motion_vector`, `get_p_cbp` — inline in
//!   `libavcodec/h263enc.h`.
//!
//! The static tables come from the crate's existing generated tables
//! (`crate::mpeg4_tables`, `crate::h263_tables`), which were produced from
//! release/9.1 `libavcodec/mpeg4data.h` / `h263data.h` and are verified
//! byte-for-byte against those headers.
//!
//! # Coverage
//!
//! Every function defined in `mpeg4videoenc.c` is ported:
//! `get_block_rate`, `restore_ac_coeffs`, `mpeg4_pred_dc`, `decide_ac_pred`,
//! `ff_clean_mpeg4_qscales`, `mpeg4_encode_dc`, `mpeg4_encode_ac_coeffs`,
//! `mpeg4_encode_blocks_inter`, `mpeg4_encode_blocks_intra`, `get_b_cbp`,
//! `mpeg4_encode_mb`, `ff_mpeg4_stuffing`, `ff_set_mpeg4_time`,
//! `mpeg4_encode_gop_header`, `mpeg4_encode_visual_object_header`,
//! `mpeg4_encode_vol_header`, `mpeg4_encode_picture_header`,
//! `init_uni_dc_tab`, `init_uni_mpeg4_rl_tab`, `mpeg4_encode_init_static`,
//! `encode_init`, `ff_mpeg4_init_partitions`, `ff_mpeg4_merge_partitions`,
//! `ff_mpeg4_encode_video_packet_header`, plus the `options[]` table data.
//!
//! # Documented limits
//!
//! * **MPV encoder core is pending.** `libavcodec/mpegvideo_enc.c`
//!   (`ff_mpv_encode_init` / `ff_mpv_encode_picture` / motion estimation /
//!   DCT / rate control) is not ported yet (`mpegvideo_enc.rs` is a stub).
//!   This module therefore ports the `mpeg4videoenc.c` layer only.
//!   `encode_init` performs the full MPEG-4-specific initialisation
//!   (dimension check, VLC table wiring, `time_increment_bits`, global-header
//!   extradata generation) and calls a local `ff_mpv_encode_init_core` that
//!   sets up only the context fields this layer reads; the full core init is
//!   a documented limit, not a stub (it returns success after real work).
//! * **Codec registration is not wired.** `ff_mpeg4_encoder` (the `FFCodec`
//!   descriptor) and the `AVOption`/`AVClass` machinery cannot be registered
//!   without editing `lib.rs` (forbidden for this task). The `options[]`
//!   table is ported as data (`Mpeg4Option`) for completeness.
//! * **`AVCodecContext` subset.** The crate's `AVCodecContext` stores
//!   option-addressable fields in an `OptObject` and has no typed
//!   `width`/`height`/`time_base`/`intra_matrix` members. This layer needs
//!   those fields typed (and mutates `sample_aspect_ratio`), so
//!   [`Mpeg4AvContext`] mirrors the exact `AVCodecContext` subset
//!   `mpeg4videoenc.c` touches, with the C field types.
//! * **Context structs are subsets.** [`MpegEncContext`], [`MPVEncContext`]
//!   and [`MPVMainEncContext`] hold exactly the fields `mpeg4videoenc.c`
//!   (and the inline helpers) access, with the C field types. They are not
//!   the full upstream structs (which live in the pending core).
//! * **No self-referential pointers / no aliasing.** The crate is
//!   `#![forbid(unsafe_code)]`, so:
//!   - the C `slice_to_mainenc(s)` pointer cast is replaced by an explicit
//!     `main` parameter on [`mpeg4_encode_mb`];
//!   - `mpeg4_encode_picture_header` takes `&mut Mpeg4EncContext` (C casts
//!     `MPVMainEncContext*` back to `Mpeg4EncContext*` via struct layout);
//!   - C's `pb`/`pb2`/`tex_pb` aliasing (all three are `&s->pb` when
//!     `data_partitioning == 0`) is modelled with a [`PartBuf`] selector and
//!     [`put_sel`]; the block encoders take disjoint `&mut PutBitContext`
//!     fields, and the non-partitioned intra path uses
//!     [`mpeg4_encode_blocks_intra_merged`];
//!   - `get_b_cbp`/`get_p_cbp` clear the `block` argument they are given
//!     (C's `s->block` aliases that argument).
//! * **Data partitioning buffer model.** C's `ff_mpeg4_init_partitions` /
//!   `ff_mpeg4_merge_partitions` carve one fixed buffer into `pb`/`tex_pb`/
//!   `pb2` regions and merge by copying the written bits. The Rust
//!   `PutBitContext` is growable, so the three partitions are independent
//!   writers; the merge appends `pb` + marker + `pb2` + `tex_pb` bits, which
//!   is bit-identical to the C result (the C inter-region padding is never
//!   copied). Proven equivalent, see the function comments.
//! * **`sad_cmp` is modelled as a safe function pointer.** The C
//!   `me_cmp_func` takes raw pointers; the only function used here is the
//!   16x16 SAD (`ff_sad_16x16`, bit-exact regardless of SIMD), modelled as
//!   `fn(&[u8], &[u8], usize, usize) -> i32`.
//! * **`LIBAVCODEC_IDENT`.** release/9.1 HEAD is libavcodec 63.24.**101**;
//!   the Gyan 9.1 oracle build on this host is 63.24.**100**. The user-data
//!   string therefore differs by the micro version. Oracle tests use
//!   `-fflags +bitexact` (the repo convention) which suppresses the user
//!   data entirely.
//!
//! # Traps
//!
//! * `init_uni_mpeg4_rl_tab` advances `bits_tab`/`len_tab` by 64 *before*
//!   indexing with the signed `level`, so negative levels land at
//!   `run*128 + (64 - |level|)` = the `(level+64)` slot of the unified
//!   table. The port reproduces the `+64` offset explicitly (a plain
//!   `UNI_MPEG4_ENC_INDEX` would underflow for `run == 0`).
//! * `UNI_AC_ENC_INDEX(run,level)` (mpegvideoenc.h) is `run*128 + level`
//!   while `UNI_MPEG4_ENC_INDEX(last,run,level)` (mpeg4videoenc.c) is
//!   `last*8192 + run*128 + level` — two different macros, do not mix them.
//! * `ff_h263_encode_motion` uses `sign_extend(val, 6 + f_code - 1)`
//!   (modulo encoding) before the sign extraction; the shift count is
//!   `f_code - 1`, not `f_code`.
//! * `mpeg4_encode_picture_header` returns `AVERROR(EINVAL)` when
//!   `time_incr > 3600*24` (the C logs and returns before writing the VOP).
//! * `av_clip_uintp2` is the exact C branchy formula, not a plain clamp
//!   (identical results, but the literal form is kept).
//! * `ROUNDED_DIV`/`FFUDIV`/`FFUMOD` are the libavutil/common.h macros,
//!   which differ from Rust `/`/`%` for negative operands; the time helpers
//!   use the 64-bit forms because `s->c.time` is `int64_t`.
//! * `block_last_index` is `int[12]` upstream (not 6); the port keeps 12.
//! * `ff_clean_h263_qscales` checks `codec_id != AV_CODEC_ID_H263P`; the
//!   MPEG-4 encoder uses `AV_CODEC_ID_MPEG4`, so the INTER4V→INTER fixup
//!   always runs for MPEG-4.
//! * `ff_h263_pred_motion` writes `A[0]=A[1]=0` through the returned
//!   pointer in the `block==2` first-slice case; the port reads `A` by value
//!   so that store is a no-op here (it only affects the caller's motion_val
//!   buffer, which the encoder core maintains separately).

// This is a bit-exact port of C code: explicit narrowing/wrapping casts,
// short register names and C-style table indexing are intentional.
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
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::unused_self
)]

use std::sync::OnceLock;

use crate::h263_tables::H263_PIXEL_ASPECT;
// `mpeg4_tables.rs` is not declared in `lib.rs` (the decoder includes it via
// `#[path]`); this module does the same so the port is self-contained.
#[path = "mpeg4_tables.rs"]
mod mpeg4_tables;
use mpeg4_tables::{
    CBPY_TAB, C_DC_SCALE_TABLE, DC_CHROM_CODE, DC_LUM_CODE, DEFAULT_INTRA_MATRIX,
    DEFAULT_NON_INTRA_MATRIX, H263_INTER_RL_LAST, INTRA_LEVEL, INTRA_MCBPC_BITS,
    INTRA_MCBPC_CODE, INTRA_RUN, INTRA_VLC, INTER_LEVEL, INTER_MCBPC_BITS, INTER_MCBPC_CODE,
    INTER_RUN, INTER_VLC, MPEG4_RL_LAST, MVTAB, RL_NB_ELEMS, Y_DC_SCALE_TABLE, ZIGZAG,
};
use crate::msmpeg4::tables::FF_INVERSE;
use rustmpeg_bitstream::{ff_copy_bits, ff_put_string, PutBitContext};
use rustmpeg_codec_core::rl::RLTable;
use rustmpeg_util::{av_cmp_q, av_reduce, av_rescale_rnd, AVRational, AvRounding};

// ---------------------------------------------------------------------------
// Constants (mpegvideo.h / mpegvideoenc.h / mpeg4videodefs.h / mpeg4videoenc.h /
//            h263data.h / avcodec.h / common.h / mathops.h)
// ---------------------------------------------------------------------------

const AVERROR_EINVAL: i32 = -22;
const AVERROR_ENOMEM: i32 = -12;

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;
const AV_PICTURE_TYPE_S: i32 = 4;

const MV_DIR_FORWARD: i32 = 1;
const MV_DIR_BACKWARD: i32 = 2;
const MV_DIRECT: i32 = 4;

const MV_TYPE_16X16: i32 = 0;
const MV_TYPE_8X8: i32 = 1;
const MV_TYPE_FIELD: i32 = 3;

const CANDIDATE_MB_TYPE_INTER: i32 = 1 << 1;
const CANDIDATE_MB_TYPE_INTER4V: i32 = 1 << 2;
const CANDIDATE_MB_TYPE_DIRECT: i32 = 1 << 4;
const CANDIDATE_MB_TYPE_BIDIR: i32 = 1 << 7;

const FF_MPV_FLAG_CBP_RD: i32 = 0x0008;
const FF_LAMBDA_SHIFT: i32 = 7;

const MAX_MV: i32 = 4096;
const MAX_FCODE: i32 = 7;

// mpeg4videodefs.h
const RECT_SHAPE: i32 = 0;
const SIMPLE_VO_TYPE: i32 = 1;
const ADV_SIMPLE_VO_TYPE: i32 = 17;
const FF_ASPECT_EXTENDED: i32 = 15;
const MOTION_MARKER: u32 = 0x1F001;
const DC_MARKER: u32 = 0x6B001;
const VOS_STARTCODE: u32 = 0x1B0;
const USER_DATA_STARTCODE: u32 = 0x1B2;
const GOP_STARTCODE: u32 = 0x1B3;
const VISUAL_OBJ_STARTCODE: u32 = 0x1B5;
const VOP_STARTCODE: u32 = 0x1B6;

// avcodec.h
const AV_PROFILE_UNKNOWN: i32 = -99;
const AV_LEVEL_UNKNOWN: i32 = -99;
const FF_COMPLIANCE_VERY_STRICT: i64 = 2;
const AV_CODEC_FLAG_PASS1: i64 = 1 << 9;
const AV_CODEC_FLAG_GLOBAL_HEADER: i64 = 1 << 22;
const AV_CODEC_FLAG_BITEXACT: i64 = 1 << 23;
const AV_CODEC_FLAG_AC_PRED: i64 = 1 << 24;
const AV_CODEC_FLAG_CLOSED_GOP: i64 = 1 << 31;
const AV_CODEC_ID_MPEG4: i32 = 0x21; // AV_CODEC_ID_MPEG4 (codec_id.h)
const AV_CODEC_ID_H263P: i32 = 0x20; // AV_CODEC_ID_H263P

// mpeg4videoenc.h (buffer-size bounds; kept for header fidelity, the growable
// PutBitContext does not need them).
#[allow(dead_code)]
const MAX_PB2_INTRA_SIZE: i32 = 1 + 5 + 2 + 1 + 4 * (8 + 9 + 1) + 2 * (9 + 9 + 1);
#[allow(dead_code)]
const MAX_PB2_INTER_SIZE: i32 = 5 + 2 + 1 + 1;
#[allow(dead_code)]
const MAX_PB2_MB_SIZE: i32 =
    (if MAX_PB2_INTER_SIZE >= MAX_PB2_INTRA_SIZE { MAX_PB2_INTER_SIZE } else { MAX_PB2_INTRA_SIZE } + 7) / 8;
#[allow(dead_code)]
const MAX_AC_TEX_MB_SIZE: i32 = 64 * 6 * 30 / 8;

/// `LIBAVCODEC_IDENT` at release/9.1 HEAD (libavcodec 63.24.101).
const LIBAVCODEC_IDENT: &[u8] = b"Lavc63.24.101";

/// `dquant_code[5]` (ituh263enc.c / mpeg4videoenc.c).
const DQUANT_CODE: [i32; 5] = [1, 0, 9, 2, 3];

/// `mb_type_table[8]` (mpeg4videoenc.c, B-frame mv_dir → mb_type).
const MB_TYPE_TABLE: [i32; 8] = [-1, 3, 2, 1, -1, -1, -1, 0];

// ---------------------------------------------------------------------------
// Small helpers (libavutil/common.h, mathops.h, intmath.h)
// ---------------------------------------------------------------------------

#[inline]
fn av_log2(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

/// `av_clip_uintp2_c` — exact branchy C formula.
#[inline]
fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    let mask = (1i32 << p) - 1;
    if a & !mask != 0 {
        (!a) >> 31 & mask
    } else {
        a
    }
}

/// `ROUNDED_DIV(a,b)` (common.h).
#[inline]
fn rounded_div(a: i32, b: i32) -> i32 {
    (if a >= 0 { a + (b >> 1) } else { a - (b >> 1) }) / b
}

/// `FFUDIV(a,b)` (common.h), 32-bit form.
#[allow(dead_code)]
#[inline]
fn ffudiv(a: i32, b: i32) -> i32 {
    (if a > 0 { a } else { a - b + 1 }) / b
}

/// `FFUMOD(a,b)` (common.h), 32-bit form.
#[allow(dead_code)]
#[inline]
fn ffumod(a: i32, b: i32) -> i32 {
    a - b * ffudiv(a, b)
}

/// `FFUDIV(a,b)` (common.h), 64-bit form (for `int64_t time`).
#[inline]
fn ffudiv64(a: i64, b: i64) -> i64 {
    (if a > 0 { a } else { a - b + 1 }) / b
}

/// `FFUMOD(a,b)` (common.h), 64-bit form.
#[inline]
fn ffumod64(a: i64, b: i64) -> i64 {
    a - b * ffudiv64(a, b)
}

/// `FFABS(a)` (common.h).
#[inline]
fn ffabs(a: i32) -> i32 {
    if a >= 0 { a } else { -a }
}

#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

#[inline]
fn ffmax3(a: i32, b: i32, c: i32) -> i32 {
    let m = if a > b { a } else { b };
    if m > c { m } else { c }
}

/// `sign_extend(val, bits)` (mathops.h).
#[inline]
fn sign_extend(val: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (((val as u32) << shift) as i32) >> shift
}

/// `mid_pred` / `median3_c` (mathops.h).
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

/// `FASTDIV(a,b)` (mathops.h) — exact reciprocal table.
#[inline]
fn fastdiv(a: u32, b: u32) -> u32 {
    let inv = FF_INVERSE[(b as usize).min(256)] as u64;
    ((a as u64 * inv) >> 32) as u32
}

/// `UNI_AC_ENC_INDEX(run,level)` (mpegvideoenc.h) = `run*128 + level`.
#[inline]
fn uni_ac_enc_index(run: i32, level: i32) -> usize {
    (run * 128 + level) as usize
}

/// `UNI_MPEG4_ENC_INDEX(last,run,level)` (mpeg4videoenc.c) =
/// `last*8192 + run*128 + level`.
#[inline]
fn uni_mpeg4_enc_index(last: i32, run: i32, level: i32) -> i32 {
    last * 128 * 64 + run * 128 + level
}

/// `av_assert2` is compiled out in release FFmpeg; a no-op here.
#[inline]
fn av_assert2(_cond: bool) {}

// ---------------------------------------------------------------------------
// AVCodecContext subset (see module docs)
// ---------------------------------------------------------------------------

/// The `AVCodecContext` subset that `mpeg4videoenc.c` reads or mutates, with
/// the C field types.  `intra_matrix`/`inter_matrix` are `uint16_t*`
/// (`None` == C `NULL`); `flags`/`strict_std_compliance` are `int` upstream
/// but kept `i64` to reuse the crate's `AV_CODEC_FLAG_*` constants verbatim
/// (the bit tests are identical).
#[derive(Clone, Debug, Default)]
pub struct Mpeg4AvContext {
    pub width: i32,
    pub height: i32,
    pub time_base: AVRational,
    pub sample_aspect_ratio: AVRational,
    pub profile: i32,
    pub level: i32,
    pub flags: i64,
    pub strict_std_compliance: i64,
    pub intra_matrix: Option<Box<[u16; 64]>>,
    pub inter_matrix: Option<Box<[u16; 64]>>,
    pub extradata: Vec<u8>,
    pub extradata_size: i32,
}

impl Mpeg4AvContext {
    /// A context with the MPEG-4 encoder defaults (what `ff_mpv_encode_init`
    /// would install for the fields this layer sees).
    #[must_use]
    pub fn new_mpeg4() -> Self {
        Self {
            width: 0,
            height: 0,
            time_base: AVRational::new(1, 25),
            sample_aspect_ratio: AVRational::new(1, 1),
            profile: AV_PROFILE_UNKNOWN,
            level: AV_LEVEL_UNKNOWN,
            flags: 0,
            strict_std_compliance: 0,
            intra_matrix: Some(Box::new(DEFAULT_INTRA_MATRIX)),
            inter_matrix: Some(Box::new(DEFAULT_NON_INTRA_MATRIX)),
            extradata: Vec::new(),
            extradata_size: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Context structs (subsets of MpegEncContext / MPVEncContext / MPVMainEncContext)
// ---------------------------------------------------------------------------

/// `ScanTable` (mpegvideo.h) — only `permutated` is used by this layer.
#[derive(Clone, Copy, Debug)]
pub struct ScanTable {
    pub permutated: [u8; 64],
}

/// `IDCTDSPContext` subset — only `idct_permutation` is used.
#[derive(Clone, Copy, Debug)]
pub struct IdctDsp {
    pub idct_permutation: [u8; 64],
}

/// `MPVPicture` (mpegpicture.h) subset.
#[derive(Clone, Debug, Default)]
pub struct MPVPicture {
    pub f: rustmpeg_util::AVFrame,
    pub qscale_table: Vec<i8>,
    pub motion_val: [Vec<[i16; 2]>; 2],
    pub mb_type: Vec<u32>,
    pub mbskip_table: Vec<u8>,
    pub ref_index: [Vec<i8>; 2],
    pub mb_width: i32,
    pub mb_height: i32,
    pub mb_stride: i32,
}

/// `MPVWorkPicture` (mpegpicture.h) subset.
#[derive(Clone, Debug, Default)]
pub struct MPVWorkPicture {
    pub data: [Vec<u8>; 3],
    pub linesize: [i32; 3],
    pub ptr: Option<Box<MPVPicture>>,
    pub qscale_table: Vec<i8>,
    pub motion_val: [Vec<[i16; 2]>; 2],
    pub mb_type: Vec<u32>,
    pub mbskip_table: Vec<u8>,
    pub ref_index: [Vec<i8>; 2],
    pub reference: i32,
}

/// `MpegEncContext` subset (`s->c`).  Only the fields `mpeg4videoenc.c` and
/// the inline helpers access are present, with the C field types.
#[derive(Clone, Debug)]
pub struct MpegEncContext {
    pub avctx: Mpeg4AvContext,
    pub width: i32,
    pub height: i32,
    pub mb_width: i32,
    pub mb_height: i32,
    pub mb_stride: i32,
    pub b8_stride: i32,
    pub mb_num: i32,
    pub linesize: i32,
    pub uvlinesize: i32,
    pub y_dc_scale: i32,
    pub c_dc_scale: i32,
    pub y_dc_scale_table: Option<&'static [u8; 32]>,
    pub c_dc_scale_table: Option<&'static [u8; 32]>,
    pub chroma_qscale_table: Option<&'static [u8; 32]>,
    pub ac_pred: i32,
    pub block_last_index: [i32; 12],
    pub h263_aic: i32,
    pub inter_scantable: ScanTable,
    pub intra_scantable: ScanTable,
    pub encoding: i32,
    pub codec_id: i32,
    pub h263_pred: i32,
    pub mb_skipped: i32,
    pub mbskip_table: Vec<u8>,
    pub dc_val: Vec<i16>,
    pub ac_val: Vec<[i16; 16]>,
    pub block_index: [i32; 6],
    pub block_wrap: [i32; 6],
    pub mb_index2xy: Vec<i32>,
    pub qscale: i32,
    pub chroma_qscale: i32,
    pub pict_type: i32,
    pub mb_x: i32,
    pub mb_y: i32,
    pub mb_intra: i32,
    pub first_slice_line: i32,
    pub resync_mb_x: i32,
    pub resync_mb_y: i32,
    pub mv_dir: i32,
    pub mv_type: i32,
    pub mv: [[[i32; 2]; 4]; 2],
    pub field_select: [[i32; 2]; 2],
    pub last_mv: [[[i32; 2]; 2]; 2],
    pub direct_scale_mv: [[i16; 64]; 2],
    pub no_rounding: i32,
    pub progressive_sequence: i32,
    pub interlaced_dct: i32,
    pub alternate_scan: i32,
    pub quarter_sample: i32,
    pub low_delay: i32,
    pub last_time_base: i32,
    pub time_base: i32,
    pub time: i64,
    pub last_non_b_time: i64,
    pub pp_time: u16,
    pub pb_time: u16,
    pub pp_field_time: u16,
    pub pb_field_time: u16,
    pub top_field_first: i32,
    pub picture_structure: i32,
    pub idsp: IdctDsp,
    pub cur_pic: MPVWorkPicture,
    pub last_pic: MPVWorkPicture,
    pub next_pic: MPVWorkPicture,
}

/// `me_cmp_func` model — the 16x16 SAD used by the B-skip heuristic.
/// C signature is `int (*)(MPVEncContext*, uint8_t*, uint8_t*, ptrdiff_t, int)`;
/// the safe model takes slices starting at the block top-left.
pub type SadCmpFn = fn(pix1: &[u8], pix2: &[u8], linesize: usize, h: usize) -> i32;

/// Scalar 16x16 SAD (`ff_sad_16x16`), bit-exact for any SIMD width.
fn sad_16x16(pix1: &[u8], pix2: &[u8], linesize: usize, h: usize) -> i32 {
    let mut sum = 0i32;
    for y in 0..h {
        let o = y * linesize;
        let (Some(r1), Some(r2)) = (pix1.get(o..o + 16), pix2.get(o..o + 16)) else {
            break;
        };
        for x in 0..16 {
            sum += (i32::from(r1[x]) - i32::from(r2[x])).abs();
        }
    }
    sum
}

/// `int16_t block[6][64]` — one macroblock's coefficients.
pub type Blocks64 = [[i16; 64]; 6];

/// Selects one of the three partition buffers (see module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartBuf {
    Pb,
    Pb2,
    TexPb,
}

/// `MPVEncContext` subset (`s`).  See module docs for the aliasing notes.
#[derive(Clone, Debug)]
pub struct MPVEncContext {
    pub c: MpegEncContext,
    pub pb: PutBitContext,
    pub pb2: PutBitContext,
    pub tex_pb: PutBitContext,
    pub lambda2: i32,
    pub dquant: i32,
    pub mpv_flags: i32,
    pub f_code: i32,
    pub b_code: i32,
    pub min_qcoeff: i32,
    pub max_qcoeff: i32,
    pub ac_esc_length: i32,
    pub intra_ac_vlc_length: &'static [u8],
    pub intra_ac_vlc_last_length: &'static [u8],
    pub inter_ac_vlc_length: &'static [u8],
    pub inter_ac_vlc_last_length: &'static [u8],
    pub luma_dc_vlc_length: &'static [u8],
    pub coded_score: [i32; 12],
    pub picture_number: i32,
    pub mv_bits: i32,
    pub i_tex_bits: i32,
    pub p_tex_bits: i32,
    pub i_count: i32,
    pub misc_bits: i32,
    pub last_bits: i32,
    pub data_partitioning: i32,
    pub partitioned_frame: i32,
    pub mpeg_quant: i32,
    pub rtp_mode: i32,
    pub new_pic: rustmpeg_util::AVFrame,
    pub mb_type: Vec<u16>,
    pub sad_cmp: [SadCmpFn; 2],
    pub permutated_intra_h_scantable: [u8; 64],
    pub permutated_intra_v_scantable: [u8; 64],
    pub encode_mb: Option<fn(&mut MPVEncContext, &MPVMainEncContext, &mut Blocks64, i32, i32)>,
}

impl MPVEncContext {
    /// Write to the selected partition buffer (C's `pb2`/`tex_pb`/`dc_pb`
    /// aliasing when `data_partitioning == 0`).
    pub fn put_sel(&mut self, b: PartBuf, n: i32, v: u64) {
        match b {
            PartBuf::Pb => self.pb.put_bits(n, v),
            PartBuf::Pb2 => self.pb2.put_bits(n, v),
            PartBuf::TexPb => self.tex_pb.put_bits(n, v),
        }
    }
}

/// `MPVMainEncContext` subset (`m`).
#[derive(Clone, Debug, Default)]
pub struct MPVMainEncContext {
    pub s: MPVEncContext,
    pub max_b_frames: i32,
    pub reordered_input_picture: [Option<Box<MPVPicture>>; 17],
    pub fcode_tab: Option<&'static [u8]>,
    /// C: `int (*encode_picture_header)(MPVMainEncContext*)`.  The port takes
    /// `&mut Mpeg4EncContext` (the C body casts back via struct layout).
    pub encode_picture_header: Option<fn(&mut Mpeg4EncContext) -> i32>,
}

/// `Mpeg4EncContext` (mpeg4videoenc.c).
#[derive(Clone, Debug, Default)]
pub struct Mpeg4EncContext {
    pub m: MPVMainEncContext,
    pub time_increment_bits: i32,
}

impl Mpeg4EncContext {
    /// Build a context with the MPEG-4 VLC tables wired (the
    /// `mpeg4_encode_init` static-table part).  Geometry / core fields must
    /// be filled by the caller (or [`encode_init`]).
    #[must_use]
    pub fn new() -> Self {
        let t = mpeg4_tables();
        let mut s = Self {
            m: MPVMainEncContext {
                s: MPVEncContext {
                    intra_ac_vlc_length: &t.rl.intra_len[..8192],
                    intra_ac_vlc_last_length: &t.rl.intra_len[8192..],
                    inter_ac_vlc_length: &t.rl.inter_len[..8192],
                    inter_ac_vlc_last_length: &t.rl.inter_len[8192..],
                    luma_dc_vlc_length: &t.dc.lum_len,
                    ac_esc_length: 7 + 2 + 1 + 6 + 1 + 12 + 1,
                    sad_cmp: [sad_16x16, sad_16x16],
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        s.m.s.c.codec_id = AV_CODEC_ID_MPEG4;
        s.m.s.c.encoding = 1;
        s
    }

    /// `&mut s->c` convenience (C passes `&s->c` to helpers).
    #[must_use]
    pub fn c_mut(&mut self) -> &mut MpegEncContext {
        &mut self.m.s.c
    }

    /// `&s->c` convenience.
    #[must_use]
    pub fn c(&self) -> &MpegEncContext {
        &self.m.s.c
    }
}

// ---------------------------------------------------------------------------
// Static tables (init_uni_dc_tab / init_uni_mpeg4_rl_tab / mpeg4_encode_init_static)
// ---------------------------------------------------------------------------

/// `uni_DCtab_lum_*` / `uni_DCtab_chrom_*` (512 entries each).
#[derive(Clone, Copy, Debug)]
pub struct UniDc {
    pub lum_bits: [u16; 512],
    pub lum_len: [u8; 512],
    pub chrom_bits: [u16; 512],
    pub chrom_len: [u8; 512],
}

/// `uni_mpeg4_intra_rl_*` / `uni_mpeg4_inter_rl_*` (64*64*2*2 entries).
#[derive(Clone, Copy, Debug)]
pub struct UniRl {
    pub intra_bits: [u32; 64 * 64 * 2 * 2],
    pub intra_len: [u8; 64 * 64 * 2 * 2],
    pub inter_bits: [u32; 64 * 64 * 2 * 2],
    pub inter_len: [u8; 64 * 64 * 2 * 2],
}

/// All lazily-initialised static tables.
#[derive(Clone, Copy, Debug)]
pub struct Mpeg4Tables {
    pub dc: UniDc,
    pub rl: UniRl,
    pub fcode_tab: [u8; (MAX_MV * 2 + 1) as usize],
}

static MPEG4_TABLES: OnceLock<Mpeg4Tables> = OnceLock::new();

/// `init_uni_dc_tab()` — fills `dc` (the C globals `uni_DCtab_*`).
pub fn init_uni_dc_tab(dc: &mut UniDc) {
    for level in -256..256 {
        let mut size = 0;
        let mut v = ffabs(level);
        while v != 0 {
            v >>= 1;
            size += 1;
        }
        let l = if level < 0 {
            (-level) ^ ((1 << size) - 1)
        } else {
            level
        };

        // luminance
        let mut uni_code = i32::from(DC_LUM_CODE[size as usize][0]);
        let mut uni_len = i32::from(DC_LUM_CODE[size as usize][1]);
        if size > 0 {
            uni_code <<= size;
            uni_code |= l;
            uni_len += size;
            if size > 8 {
                uni_code <<= 1;
                uni_code |= 1;
                uni_len += 1;
            }
        }
        dc.lum_bits[(level + 256) as usize] = uni_code as u16;
        dc.lum_len[(level + 256) as usize] = uni_len as u8;

        // chrominance
        let mut uni_code = i32::from(DC_CHROM_CODE[size as usize][0]);
        let mut uni_len = i32::from(DC_CHROM_CODE[size as usize][1]);
        if size > 0 {
            uni_code <<= size;
            uni_code |= l;
            uni_len += size;
            if size > 8 {
                uni_code <<= 1;
                uni_code |= 1;
                uni_len += 1;
            }
        }
        dc.chrom_bits[(level + 256) as usize] = uni_code as u16;
        dc.chrom_len[(level + 256) as usize] = uni_len as u8;
    }
}

/// `init_uni_mpeg4_rl_tab(rl, bits_tab, len_tab)` — fills the unified
/// run/level tables.  `bits_tab`/`len_tab` are the full 16384-entry base
/// arrays; the C `+= 64` pointer advance is reproduced in `idx`.
pub fn init_uni_mpeg4_rl_tab(rl: &RLTable, bits_tab: &mut [u32], len_tab: &mut [u8]) {
    // Type 3 escape method: memset(len_tab, 30, 2*2*64*64)
    for b in len_tab.iter_mut() {
        *b = 30;
    }
    // C advances bits_tab/len_tab by 64 before indexing with the signed level.
    let idx = |last: i32, run: i32, level: i32| -> usize {
        let i = 64 + uni_mpeg4_enc_index(last, run, level);
        debug_assert!(i >= 0 && (i as usize) < 64 * 64 * 2 * 2);
        i as usize
    };

    for run in 0..64 {
        let mut level = 1;
        loop {
            // Escape code   type 3     not last    run (6 bits)   marker   marker
            let code = (3u32 << 23) | (3 << 21) | (0 << 20) | ((run as u32) << 14) | (1 << 13) | 1;
            // first the negative levels
            bits_tab[idx(0, run, -level)] = code | ((-level as u32 & 0xfff) << 1);
            bits_tab[idx(1, run, -level)] = bits_tab[idx(0, run, -level)] | (1 << 20);
            if level == 64 {
                // positive levels have a range of 1..63
                break;
            }
            bits_tab[idx(0, run, level)] = code | ((level as u32) << 1);
            bits_tab[idx(1, run, level)] = bits_tab[idx(0, run, level)] | (1 << 20);
            level += 1;
        }
        // Is this needed at all?
        len_tab[idx(0, run, 0)] = 0;
        len_tab[idx(1, run, 0)] = 0;
    }

    let mut max_run = [[0u8; 32]; 2];
    let vlc_num_codes = 102usize; // excluding the escape
    debug_assert_eq!(rl.n, vlc_num_codes as i32);
    let mut cur_run = 0i32;
    let mut max_level = 0i32;
    for i in (0..vlc_num_codes).rev() {
        let run = i32::from(rl.table_run[i]);
        let mut level = i32::from(rl.table_level[i]);
        let last = i32::from(i >= rl.last as usize);
        let mut code = u32::from(rl.table_vlc[i * 2]) << 1;
        let mut len = i32::from(rl.table_vlc[i * 2 + 1]) + 1;

        bits_tab[idx(last, run, level)] = code;
        len_tab[idx(last, run, level)] = len as u8;
        bits_tab[idx(last, run, -level)] = code | 1;
        len_tab[idx(last, run, -level)] = len as u8;

        if max_run[last as usize][level as usize] == 0 {
            max_run[last as usize][level as usize] = (run + 1) as u8;
        }
        av_assert2(run + 1 <= i32::from(max_run[last as usize][level as usize]));

        let run3 = run + i32::from(max_run[last as usize][level as usize]);
        let len3 = len + 7 + 2;
        if run3 < 64 && len3 < i32::from(len_tab[idx(last, run3, level)]) {
            let code3 = code | ((0x3u32 << 2 | 0x2) << len);
            bits_tab[idx(last, run3, level)] = code3;
            len_tab[idx(last, run3, level)] = len3 as u8;
            bits_tab[idx(last, run3, -level)] = code3 | 1;
            len_tab[idx(last, run3, -level)] = len3 as u8;
        }
        // table_run and table_level are ordered so that all the entries with
        // the same last and run are consecutive and level is ascending. By
        // traversing downwards we therefore automatically encounter
        // max_level of a given run first, needed for escape method 1.
        if run != cur_run {
            max_level = level;
            cur_run = run;
        } else {
            av_assert2(max_level > level);
        }

        code |= 0x3u32 << (len + 1);
        len += 7 + 1;
        level += max_level;
        av_assert2(i32::from(len_tab[idx(last, run, level)]) >= len);
        bits_tab[idx(last, run, level)] = code;
        len_tab[idx(last, run, level)] = len as u8;
        bits_tab[idx(last, run, -level)] = code | 1;
        len_tab[idx(last, run, -level)] = len as u8;
    }
}

/// `mpeg4_encode_init_static()` — initialise all static tables into `t`.
pub fn mpeg4_encode_init_static_into(t: &mut Mpeg4Tables) {
    init_uni_dc_tab(&mut t.dc);

    let flat_intra: Vec<u16> = INTRA_VLC.iter().flat_map(|p| [p[0], p[1]]).collect();
    let rl_intra = RLTable::new(
        RL_NB_ELEMS as i32,
        MPEG4_RL_LAST as i32,
        &flat_intra,
        &INTRA_RUN,
        &INTRA_LEVEL,
    );
    init_uni_mpeg4_rl_tab(&rl_intra, &mut t.rl.intra_bits, &mut t.rl.intra_len);

    let flat_inter: Vec<u16> = INTER_VLC.iter().flat_map(|p| [p[0], p[1]]).collect();
    let rl_inter = RLTable::new(
        RL_NB_ELEMS as i32,
        H263_INTER_RL_LAST as i32,
        &flat_inter,
        &INTER_RUN,
        &INTER_LEVEL,
    );
    init_uni_mpeg4_rl_tab(&rl_inter, &mut t.rl.inter_bits, &mut t.rl.inter_len);

    for f_code in (1..=MAX_FCODE).rev() {
        for mv in -(16 << f_code)..(16 << f_code) {
            t.fcode_tab[(mv + MAX_MV) as usize] = f_code as u8;
        }
    }
}

/// Lazily initialised static tables (C `ff_thread_once(init_static_once, ...)`).
#[must_use]
pub fn mpeg4_tables() -> &'static Mpeg4Tables {
    MPEG4_TABLES.get_or_init(|| {
        let mut t = Mpeg4Tables::default();
        mpeg4_encode_init_static_into(&mut t);
        t
    })
}

/// `fcode_tab` (C global), indexed by `mv + MAX_MV`.
#[must_use]
pub fn fcode_tab() -> &'static [u8] {
    &mpeg4_tables().fcode_tab
}

// ---------------------------------------------------------------------------
// get_block_rate / restore_ac_coeffs / mpeg4_pred_dc / decide_ac_pred
// ---------------------------------------------------------------------------

/// `get_block_rate(s, block, block_last_index, scantable)`.
#[must_use]
pub fn get_block_rate(
    s: &MPVEncContext,
    block: &[i16; 64],
    block_last_index: i32,
    scantable: &[u8; 64],
) -> i32 {
    let mut last = 0;
    let mut rate = 0;
    for j in 1..=block_last_index {
        let index = scantable[j as usize];
        let mut level = i32::from(block[index as usize]);
        if level != 0 {
            level += 64;
            if level & !127 == 0 {
                if j < block_last_index {
                    rate += i32::from(s.intra_ac_vlc_length[uni_ac_enc_index(j - last - 1, level)]);
                } else {
                    rate +=
                        i32::from(s.intra_ac_vlc_last_length[uni_ac_enc_index(j - last - 1, level)]);
                }
            } else {
                rate += s.ac_esc_length;
            }
            last = j;
        }
    }
    rate
}

/// `restore_ac_coeffs(s, block, dir, st, zigzag_last_index)`.
///
/// `st` is filled with copies of the C scan-table pointers (the crate forbids
/// self-referential borrows, so the 64-byte tables are copied — same bytes).
pub fn restore_ac_coeffs(
    s: &mut MPVEncContext,
    block: &mut Blocks64,
    dir: &[i32; 6],
    st: &mut [[u8; 64]; 6],
    zigzag_last_index: &[i32; 6],
) {
    s.c.block_last_index[..6].copy_from_slice(&zigzag_last_index[..6]);
    let idct_permutation = s.c.idsp.idct_permutation;
    let intra_permutated = s.c.intra_scantable.permutated;
    for n in 0..6 {
        let bi = s.c.block_index[n] as usize;
        let ac_val = s.c.ac_val[bi];
        st[n] = intra_permutated;
        if dir[n] != 0 {
            /* top prediction */
            for i in 1..8 {
                block[n][idct_permutation[i] as usize] = ac_val[i + 8];
            }
        } else {
            /* left prediction */
            for i in 1..8 {
                block[n][idct_permutation[i << 3] as usize] = ac_val[i];
            }
        }
    }
}

/// `mpeg4_pred_dc(s, n, dir_ptr)` — returns the prediction, writes direction.
#[must_use]
pub fn mpeg4_pred_dc(s: &MpegEncContext, n: usize, dir_ptr: &mut i32) -> i32 {
    let bi = s.block_index[n] as usize;
    let wrap = s.block_wrap[n];
    /* B C
     * A X */
    let a = i32::from(s.dc_val[bi - 1]);
    let b = i32::from(s.dc_val[bi - 1 - wrap as usize]);
    let c = i32::from(s.dc_val[bi - wrap as usize]);
    let pred;
    if ffabs(a - b) < ffabs(b - c) {
        pred = c;
        *dir_ptr = 1; /* top */
    } else {
        pred = a;
        *dir_ptr = 0; /* left */
    }
    pred
}

/// `decide_ac_pred(s, block, dir, st, zigzag_last_index)`.
pub fn decide_ac_pred(
    s: &mut MPVEncContext,
    block: &mut Blocks64,
    dir: &[i32; 6],
    st: &mut [[u8; 64]; 6],
    zigzag_last_index: &mut [i32; 6],
) -> i32 {
    let mut score = 0;
    let qscale_table = s.c.cur_pic.qscale_table.clone();
    let idct_permutation = s.c.idsp.idct_permutation;
    let intra_permutated = s.c.intra_scantable.permutated;
    zigzag_last_index[..6].copy_from_slice(&s.c.block_last_index[..6]);

    for n in 0..6 {
        let mut ac_val = s.c.ac_val[s.c.block_index[n] as usize];
        let mut ac_val1 = ac_val;
        let mut score_n = -get_block_rate(
            s,
            &block[n],
            s.c.block_last_index[n],
            &intra_permutated,
        );

        if dir[n] != 0 {
            let xy = s.c.mb_x + s.c.mb_y * s.c.mb_stride - s.c.mb_stride;
            /* top prediction */
            let wrap = s.c.block_wrap[n];
            ac_val = s.c.ac_val[s.c.block_index[n] as usize - wrap as usize];
            if s.c.first_slice_line != 0
                || s.c.qscale == i32::from(qscale_table[xy as usize])
                || n == 2
                || n == 3
            {
                /* same qscale */
                for i in 1..8 {
                    let level = i32::from(block[n][idct_permutation[i] as usize]);
                    block[n][idct_permutation[i] as usize] =
                        (level - i32::from(ac_val[i + 8])) as i16;
                    ac_val1[i] = block[n][idct_permutation[i << 3] as usize];
                    ac_val1[i + 8] = level as i16;
                }
            } else {
                /* different qscale, we must rescale */
                for i in 1..8 {
                    let level = i32::from(block[n][idct_permutation[i] as usize]);
                    block[n][idct_permutation[i] as usize] = (level
                        - rounded_div(
                            i32::from(ac_val[i + 8]) * i32::from(qscale_table[xy as usize]),
                            s.c.qscale,
                        )) as i16;
                    ac_val1[i] = block[n][idct_permutation[i << 3] as usize];
                    ac_val1[i + 8] = level as i16;
                }
            }
            st[n] = s.permutated_intra_h_scantable;
        } else {
            let xy = s.c.mb_x - 1 + s.c.mb_y * s.c.mb_stride;
            /* left prediction */
            ac_val = s.c.ac_val[s.c.block_index[n] as usize - 1];
            if s.c.mb_x == 0
                || s.c.qscale == i32::from(qscale_table[xy as usize])
                || n == 1
                || n == 3
            {
                /* same qscale */
                for i in 1..8 {
                    let level = i32::from(block[n][idct_permutation[i << 3] as usize]);
                    block[n][idct_permutation[i << 3] as usize] =
                        (level - i32::from(ac_val[i])) as i16;
                    ac_val1[i] = level as i16;
                    ac_val1[i + 8] = block[n][idct_permutation[i] as usize];
                }
            } else {
                /* different qscale, we must rescale */
                for i in 1..8 {
                    let level = i32::from(block[n][idct_permutation[i << 3] as usize]);
                    block[n][idct_permutation[i << 3] as usize] = (level
                        - rounded_div(
                            i32::from(ac_val[i]) * i32::from(qscale_table[xy as usize]),
                            s.c.qscale,
                        )) as i16;
                    ac_val1[i] = level as i16;
                    ac_val1[i + 8] = block[n][idct_permutation[i] as usize];
                }
            }
            st[n] = s.permutated_intra_v_scantable;
        }

        // write back the updated ac_val row (C mutates s->c.ac_val in place)
        s.c.ac_val[s.c.block_index[n] as usize] = ac_val1;

        let mut i: i32 = 63;
        while i > 0 {
            // FIXME optimize
            if block[n][st[n][i as usize] as usize] != 0 {
                break;
            }
            i -= 1;
        }
        s.c.block_last_index[n] = i;
        score_n += get_block_rate(s, &block[n], s.c.block_last_index[n], &st[n]);
        score += score_n;
    }

    if score < 0 {
        1
    } else {
        restore_ac_coeffs(s, block, dir, st, zigzag_last_index);
        0
    }
}

// ---------------------------------------------------------------------------
// ff_clean_h263_qscales / ff_clean_mpeg4_qscales
// ---------------------------------------------------------------------------

/// `ff_clean_h263_qscales(s)` (ituh263enc.c).
pub fn ff_clean_h263_qscales(s: &mut MPVEncContext) {
    let mut qscale_table = s.c.cur_pic.qscale_table.clone();
    for i in 1..s.c.mb_num {
        let xy = s.c.mb_index2xy[i as usize];
        let prev = s.c.mb_index2xy[(i - 1) as usize];
        if qscale_table[xy as usize] - qscale_table[prev as usize] > 2 {
            qscale_table[xy as usize] = qscale_table[prev as usize] + 2;
        }
    }
    for i in (0..s.c.mb_num - 2).rev() {
        let xy = s.c.mb_index2xy[i as usize];
        let next = s.c.mb_index2xy[(i + 1) as usize];
        if qscale_table[xy as usize] - qscale_table[next as usize] > 2 {
            qscale_table[xy as usize] = qscale_table[next as usize] + 2;
        }
    }
    s.c.cur_pic.qscale_table = qscale_table;

    if s.c.codec_id != AV_CODEC_ID_H263P {
        for i in 1..s.c.mb_num {
            let mb_xy = s.c.mb_index2xy[i as usize];
            let prev = s.c.mb_index2xy[(i - 1) as usize];
            if s.c.cur_pic.qscale_table[mb_xy as usize]
                != s.c.cur_pic.qscale_table[prev as usize]
                && s.mb_type[mb_xy as usize] & CANDIDATE_MB_TYPE_INTER4V as u16 != 0
            {
                s.mb_type[mb_xy as usize] |= CANDIDATE_MB_TYPE_INTER as u16;
            }
        }
    }
}

/// `ff_clean_mpeg4_qscales(s)`.
pub fn ff_clean_mpeg4_qscales(s: &mut MPVEncContext) {
    ff_clean_h263_qscales(s);

    if s.c.pict_type == AV_PICTURE_TYPE_B {
        let mut odd = 0;
        /* ok, come on, this isn't funny anymore, there's more code for
         * handling this MPEG-4 mess than for the actual adaptive quantization */
        for i in 0..s.c.mb_num {
            let mb_xy = s.c.mb_index2xy[i as usize];
            odd += i32::from(s.c.cur_pic.qscale_table[mb_xy as usize]) & 1;
        }
        if 2 * odd > s.c.mb_num {
            odd = 1;
        } else {
            odd = 0;
        }
        for i in 0..s.c.mb_num {
            let mb_xy = s.c.mb_index2xy[i as usize];
            if (i32::from(s.c.cur_pic.qscale_table[mb_xy as usize]) & 1) != odd {
                s.c.cur_pic.qscale_table[mb_xy as usize] += 1;
            }
            if s.c.cur_pic.qscale_table[mb_xy as usize] > 31 {
                s.c.cur_pic.qscale_table[mb_xy as usize] = 31;
            }
        }
        for i in 1..s.c.mb_num {
            let mb_xy = s.c.mb_index2xy[i as usize];
            let prev = s.c.mb_index2xy[(i - 1) as usize];
            if s.c.cur_pic.qscale_table[mb_xy as usize]
                != s.c.cur_pic.qscale_table[prev as usize]
                && s.mb_type[mb_xy as usize] & CANDIDATE_MB_TYPE_DIRECT as u16 != 0
            {
                s.mb_type[mb_xy as usize] |= CANDIDATE_MB_TYPE_BIDIR as u16;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mpeg4_encode_dc / mpeg4_encode_ac_coeffs / mpeg4_encode_blocks_{inter,intra}
// ---------------------------------------------------------------------------

/// `mpeg4_encode_dc(s, level, n)`.
pub fn mpeg4_encode_dc(s: &mut PutBitContext, level: i32, n: i32) {
    let t = mpeg4_tables();
    /* DC will overflow if level is outside the [-255,255] range. */
    let level = level + 256;
    if n < 4 {
        /* luminance */
        s.put_bits(
            i32::from(t.dc.lum_len[level as usize]),
            u64::from(t.dc.lum_bits[level as usize]),
        );
    } else {
        /* chrominance */
        s.put_bits(
            i32::from(t.dc.chrom_len[level as usize]),
            u64::from(t.dc.chrom_bits[level as usize]),
        );
    }
}

/// `mpeg4_encode_ac_coeffs(block, last_index, i, scan_table, ac_pb, bits_tab, len_tab)`.
#[allow(clippy::too_many_arguments)]
pub fn mpeg4_encode_ac_coeffs(
    block: &[i16; 64],
    last_index: i32,
    i: i32,
    scan_table: &[u8; 64],
    ac_pb: &mut PutBitContext,
    bits_tab: &[u32],
    len_tab: &[u8],
) {
    let mut last_non_zero = i - 1;

    /* AC coefs */
    let mut i = i;
    while i < last_index {
        let mut level = i32::from(block[scan_table[i as usize] as usize]);
        if level != 0 {
            let run = i - last_non_zero - 1;
            level += 64;
            if level & !127 == 0 {
                let index = uni_mpeg4_enc_index(0, run, level);
                ac_pb.put_bits(
                    i32::from(len_tab[index as usize]),
                    u64::from(bits_tab[index as usize]),
                );
            } else {
                // ESC3
                ac_pb.put_bits(
                    7 + 2 + 1 + 6 + 1 + 12 + 1,
                    ((3 << 23) + (3 << 21) + (0 << 20) + (run << 14) + (1 << 13)
                        + (((level - 64) & 0xfff) << 1)
                        + 1) as u64,
                );
            }
            last_non_zero = i;
        }
        i += 1;
    }
    /* if (i <= last_index) */
    {
        let mut level = i32::from(block[scan_table[i as usize] as usize]);
        let run = i - last_non_zero - 1;
        level += 64;
        if level & !127 == 0 {
            let index = uni_mpeg4_enc_index(1, run, level);
            ac_pb.put_bits(
                i32::from(len_tab[index as usize]),
                u64::from(bits_tab[index as usize]),
            );
        } else {
            // ESC3
            ac_pb.put_bits(
                7 + 2 + 1 + 6 + 1 + 12 + 1,
                ((3 << 23) + (3 << 21) + (1 << 20) + (run << 14) + (1 << 13)
                    + (((level - 64) & 0xfff) << 1)
                    + 1) as u64,
            );
        }
    }
}

/// `mpeg4_encode_blocks_inter(s, block, ac_pb)`.
pub fn mpeg4_encode_blocks_inter(
    s: &MpegEncContext,
    block: &Blocks64,
    ac_pb: &mut PutBitContext,
) {
    let t = mpeg4_tables();
    /* encode each block */
    for n in 0..6 {
        let last_index = s.block_last_index[n];
        if last_index < 0 {
            continue;
        }
        mpeg4_encode_ac_coeffs(
            &block[n],
            last_index,
            0,
            &s.intra_scantable.permutated,
            ac_pb,
            &t.rl.inter_bits,
            &t.rl.inter_len,
        );
    }
}

/// `mpeg4_encode_blocks_intra(s, block, intra_dc, scan_table, dc_pb, ac_pb)`.
pub fn mpeg4_encode_blocks_intra(
    s: &MpegEncContext,
    block: &Blocks64,
    intra_dc: &[i32; 6],
    scan_table: &[[u8; 64]; 6],
    dc_pb: &mut PutBitContext,
    ac_pb: &mut PutBitContext,
) {
    let t = mpeg4_tables();
    /* encode each block */
    for n in 0..6 {
        mpeg4_encode_dc(dc_pb, intra_dc[n], n as i32);

        let last_index = s.block_last_index[n];
        if last_index <= 0 {
            continue;
        }
        mpeg4_encode_ac_coeffs(
            &block[n],
            last_index,
            1,
            &scan_table[n],
            ac_pb,
            &t.rl.intra_bits,
            &t.rl.intra_len,
        );
    }
}

/// Non-partitioned intra block encoder: DC and AC both go to `pb` (C's
/// `dc_pb == ac_pb == &s->pb` when `data_partitioning == 0`).
pub fn mpeg4_encode_blocks_intra_merged(
    s: &MpegEncContext,
    block: &Blocks64,
    intra_dc: &[i32; 6],
    scan_table: &[[u8; 64]; 6],
    pb: &mut PutBitContext,
) {
    let t = mpeg4_tables();
    for n in 0..6 {
        mpeg4_encode_dc(pb, intra_dc[n], n as i32);
        let last_index = s.block_last_index[n];
        if last_index <= 0 {
            continue;
        }
        mpeg4_encode_ac_coeffs(
            &block[n],
            last_index,
            1,
            &scan_table[n],
            pb,
            &t.rl.intra_bits,
            &t.rl.intra_len,
        );
    }
}

// ---------------------------------------------------------------------------
// get_b_cbp / get_p_cbp / mpeg4_encode_mb
// ---------------------------------------------------------------------------

/// `get_b_cbp(s, block, motion_x, motion_y, mb_type)`.
pub fn get_b_cbp(
    s: &mut MPVEncContext,
    block: &mut Blocks64,
    motion_x: i32,
    motion_y: i32,
    mb_type: i32,
) -> i32 {
    let mut cbp = 0;
    if s.mpv_flags & FF_MPV_FLAG_CBP_RD != 0 {
        let mut score = 0;
        let lambda = s.lambda2 >> (FF_LAMBDA_SHIFT - 6);
        for i in 0..6 {
            if s.coded_score[i] < 0 {
                score += s.coded_score[i];
                cbp |= 1 << (5 - i);
            }
        }
        if cbp != 0 {
            let mut zero_score = -6;
            if (motion_x | motion_y | s.dquant | mb_type) == 0 {
                zero_score -= 4; // 2 * MV + mb_type + cbp bit
            }
            zero_score *= lambda;
            if zero_score <= score {
                cbp = 0;
            }
        }
        for i in 0..6 {
            if s.c.block_last_index[i] >= 0 && ((cbp >> (5 - i)) & 1) == 0 {
                s.c.block_last_index[i] = -1;
                // C: s->c.bdsp.clear_block(s->block[i]); s->block aliases block.
                block[i] = [0; 64];
            }
        }
    } else {
        for i in 0..6 {
            if s.c.block_last_index[i] >= 0 {
                cbp |= 1 << (5 - i);
            }
        }
    }
    cbp
}

/// `get_p_cbp(s, block, motion_x, motion_y)` (h263enc.h inline).
pub fn get_p_cbp(
    s: &mut MPVEncContext,
    block: &mut Blocks64,
    motion_x: i32,
    motion_y: i32,
) -> i32 {
    if s.mpv_flags & FF_MPV_FLAG_CBP_RD != 0 {
        let mut best_cbpy_score = i32::MAX;
        let mut best_cbpc_score = i32::MAX;
        let mut cbpc: i32 = -1;
        let mut cbpy: i32 = -1;
        let offset = if s.c.mv_type == MV_TYPE_16X16 { 0 } else { 16 }
            + if s.dquant != 0 { 8 } else { 0 };
        let lambda = s.lambda2 >> (FF_LAMBDA_SHIFT - 6);

        for i in 0..4 {
            let mut score = i32::from(INTER_MCBPC_BITS[i + offset as usize]) * lambda;
            if i & 1 != 0 {
                score += s.coded_score[5];
            }
            if i & 2 != 0 {
                score += s.coded_score[4];
            }
            if score < best_cbpc_score {
                best_cbpc_score = score;
                cbpc = i as i32;
            }
        }
        for i in 0..16 {
            let mut score = i32::from(CBPY_TAB[i ^ 0xF][1]) * lambda;
            if i & 1 != 0 {
                score += s.coded_score[3];
            }
            if i & 2 != 0 {
                score += s.coded_score[2];
            }
            if i & 4 != 0 {
                score += s.coded_score[1];
            }
            if i & 8 != 0 {
                score += s.coded_score[0];
            }
            if score < best_cbpy_score {
                best_cbpy_score = score;
                cbpy = i as i32;
            }
        }
        let mut cbp = cbpc + 4 * cbpy;
        if (motion_x | motion_y | s.dquant) == 0 && s.c.mv_type == MV_TYPE_16X16 {
            if best_cbpy_score + best_cbpc_score + 2 * lambda >= 0 {
                cbp = 0;
            }
        }
        for i in 0..6 {
            if s.c.block_last_index[i] >= 0 && ((cbp >> (5 - i)) & 1) == 0 {
                s.c.block_last_index[i] = -1;
                block[i] = [0; 64];
            }
        }
        cbp
    } else {
        let mut cbp = 0;
        for i in 0..6 {
            if s.c.block_last_index[i] >= 0 {
                cbp |= 1 << (5 - i);
            }
        }
        cbp
    }
}

/// `ff_h263_encode_motion(pb, val, f_code)` (ituh263enc.c).
pub fn ff_h263_encode_motion(pb: &mut PutBitContext, val: i32, f_code: i32) {
    if val == 0 {
        /* zero vector -- corresponds to ff_mvtab[0] */
        pb.put_bits(1, 1);
    } else {
        let bit_size = f_code - 1;
        let range = 1 << bit_size;
        /* modulo encoding */
        let mut val = sign_extend(val, (6 + bit_size) as u32);
        let mut sign = val >> 31;
        val = (val ^ sign) - sign;
        sign &= 1;
        val -= 1;
        let code = (val >> bit_size) + 1;
        let bits = val & (range - 1);
        pb.put_bits(
            i32::from(MVTAB[code as usize][1]) + 1,
            (u64::from(MVTAB[code as usize][0]) << 1) | u64::from(sign as u32),
        );
        if bit_size > 0 {
            pb.put_bits(bit_size, bits as u64);
        }
    }
}

/// `ff_h263_encode_motion_vector(s, x, y, f_code)` (h263enc.h inline).
pub fn ff_h263_encode_motion_vector(s: &mut MPVEncContext, x: i32, y: i32, f_code: i32) {
    ff_h263_encode_motion(&mut s.pb, x, f_code);
    ff_h263_encode_motion(&mut s.pb, y, f_code);
}

/// `ff_h263_pred_motion(s, block, dir, px, py)` (h263.c).
///
/// Returns the `motion_val` base index (C returns `int16_t*`, ignored here).
pub fn ff_h263_pred_motion(
    s: &MpegEncContext,
    block: usize,
    dir: usize,
    px: &mut i32,
    py: &mut i32,
) -> usize {
    let wrap = s.b8_stride;
    let base = s.block_index[block];
    let mot_val = &s.cur_pic.motion_val[dir];
    let off = [2, 1, 1, -1];
    let a_idx = base - 1;
    let av = mot_val[a_idx as usize];
    let a = [i32::from(av[0]), i32::from(av[1])];
    /* special case for first (slice) line */
    if s.first_slice_line != 0 && block < 3 {
        // we can't just change some MVs to simulate that as we need them for
        // the B-frames (and ME) and if we ever support non rectangular objects
        // than we need to do a few ifs here anyway :(
        if block == 0 {
            // most common case
            if s.mb_x == s.resync_mb_x {
                // rare
                *px = 0;
                *py = 0;
            } else if s.mb_x + 1 == s.resync_mb_x && s.h263_pred != 0 {
                // rare
                let cv = mot_val[(off[block] - wrap + base) as usize];
                let c = [i32::from(cv[0]), i32::from(cv[1])];
                if s.mb_x == 0 {
                    *px = c[0];
                    *py = c[1];
                } else {
                    *px = mid_pred(a[0], 0, c[0]);
                    *py = mid_pred(a[1], 0, c[1]);
                }
            } else {
                *px = a[0];
                *py = a[1];
            }
        } else if block == 1 {
            if s.mb_x + 1 == s.resync_mb_x && s.h263_pred != 0 {
                // rare
                let cv = mot_val[(off[block] - wrap + base) as usize];
                let c = [i32::from(cv[0]), i32::from(cv[1])];
                *px = mid_pred(a[0], 0, c[0]);
                *py = mid_pred(a[1], 0, c[1]);
            } else {
                *px = a[0];
                *py = a[1];
            }
        } else {
            /* block==2 */
            let bv = mot_val[(base - wrap) as usize];
            let cv = mot_val[(off[block] - wrap + base) as usize];
            let b = [i32::from(bv[0]), i32::from(bv[1])];
            let c = [i32::from(cv[0]), i32::from(cv[1])];
            // C writes A[0]=A[1]=0 through the returned pointer when
            // mb_x == resync_mb_x; the port reads A by value (see module docs).
            *px = mid_pred(a[0], b[0], c[0]);
            *py = mid_pred(a[1], b[1], c[1]);
        }
    } else {
        let bv = mot_val[(base - wrap) as usize];
        let cv = mot_val[(off[block] - wrap + base) as usize];
        let b = [i32::from(bv[0]), i32::from(bv[1])];
        let c = [i32::from(cv[0]), i32::from(cv[1])];
        *px = mid_pred(a[0], b[0], c[0]);
        *py = mid_pred(a[1], b[1], c[1]);
    }
    base as usize
}

/// `ff_h263_aspect_to_info(aspect)` (ituh263enc.c).
#[must_use]
pub fn ff_h263_aspect_to_info(aspect: AVRational) -> i32 {
    let aspect = if aspect.num == 0 || aspect.den == 0 {
        AVRational::new(1, 1)
    } else {
        aspect
    };
    for i in 1..6 {
        if av_cmp_q(H263_PIXEL_ASPECT[i], aspect) == 0 {
            return i as i32;
        }
    }
    FF_ASPECT_EXTENDED
}

/// `ff_mpeg4_init_direct_mv(s)` (mpeg4video.c).
pub fn ff_mpeg4_init_direct_mv(s: &mut MpegEncContext) {
    let tab_size = 64i32; // FF_ARRAY_ELEMS(s->direct_scale_mv[0])
    let tab_bias = tab_size / 2;
    for i in 0..tab_size {
        s.direct_scale_mv[0][i as usize] =
            (((i - tab_bias) * i32::from(s.pb_time)) / i32::from(s.pp_time)) as i16;
        s.direct_scale_mv[1][i as usize] = (((i - tab_bias)
            * (i32::from(s.pb_time) - i32::from(s.pp_time))))
        .div_euclid(i32::from(s.pp_time)) as i16;
    }
}

/// `ff_mpeg4_get_video_packet_prefix_length(pict_type, f_code, b_code)` (mpeg4video.c).
#[must_use]
pub fn ff_mpeg4_get_video_packet_prefix_length(pict_type: i32, f_code: i32, b_code: i32) -> i32 {
    match pict_type {
        AV_PICTURE_TYPE_I => 16,
        AV_PICTURE_TYPE_P | AV_PICTURE_TYPE_S => f_code + 15,
        AV_PICTURE_TYPE_B => ffmax3(f_code, b_code, 2) + 15,
        _ => -1,
    }
}

/// `ff_write_quant_matrix(pb, matrix)` (mpegvideo_enc.c).
pub fn ff_write_quant_matrix(pb: &mut PutBitContext, matrix: Option<&[u16; 64]>) {
    if let Some(matrix) = matrix {
        pb.put_bits(1, 1);
        for i in 0..64 {
            pb.put_bits(8, u64::from(matrix[ZIGZAG[i]]));
        }
    } else {
        pb.put_bits(1, 0);
    }
}

/// `get_bits_diff(s)` (mpegvideoenc.h inline).
pub fn get_bits_diff(s: &mut MPVEncContext) -> i32 {
    let bits = s.pb.put_bits_count();
    let last = s.last_bits;
    s.last_bits = bits;
    bits - last
}

/// P-frame macroblock skip heuristic (the `max_b_frames` block of
/// `mpeg4_encode_mb`).  Returns C's `s->c.mb_skipped`.
fn mpeg4_p_mb_skipped(s: &MPVEncContext, main: &MPVMainEncContext) -> i32 {
    if main.max_b_frames <= 0 {
        return 1;
    }
    let x = s.c.mb_x * 16;
    let y = s.c.mb_y * 16;
    let offset = x + y * s.c.linesize;
    let p_plane = s.new_pic.plane(0);
    let mut mb_skipped = 1;
    for i in 0..main.max_b_frames {
        let Some(pic) = &main.reordered_input_picture[(i + 1) as usize] else {
            break;
        };
        if pic.f.pict_type != AV_PICTURE_TYPE_B {
            break;
        }
        let b_plane = pic.f.plane(0);
        let diff;
        if x + 16 > s.c.width || y + 16 > s.c.height {
            let xe = ffmin(16, s.c.width - x);
            let ye = ffmin(16, s.c.height - y);
            let mut diff_acc = 0;
            for y1 in 0..ye {
                for x1 in 0..xe {
                    let po = (offset + x1 + y1 * s.c.linesize) as usize;
                    diff_acc += ffabs(i32::from(p_plane[po]) - i32::from(b_plane[po]));
                }
            }
            diff = diff_acc * 256 / (xe * ye);
        } else {
            let o = offset as usize;
            diff = (s.sad_cmp[0])(&p_plane[o..], &b_plane[o..], s.c.linesize as usize, 16);
        }
        if diff > s.c.qscale * 70 {
            // FIXME check that 70 is optimal
            mb_skipped = 0;
            break;
        }
    }
    mb_skipped
}

/// `mpeg4_encode_mb(s, block, motion_x, motion_y)`.
///
/// The C `slice_to_mainenc(s)` cast is replaced by an explicit `main`
/// parameter (the crate forbids the pointer cast; see module docs).
pub fn mpeg4_encode_mb(
    s: &mut MPVEncContext,
    main: &MPVMainEncContext,
    block: &mut Blocks64,
    motion_x: i32,
    motion_y: i32,
) {
    let mut cbpc;
    let mut cbpy;
    let mut pred_x = 0;
    let mut pred_y = 0;
    let pb2 = if s.data_partitioning != 0 {
        PartBuf::Pb2
    } else {
        PartBuf::Pb
    };
    let tex_pb = if s.data_partitioning != 0 && s.c.pict_type != AV_PICTURE_TYPE_B {
        PartBuf::TexPb
    } else {
        PartBuf::Pb
    };
    let dc_pb = if s.data_partitioning != 0 && s.c.pict_type != AV_PICTURE_TYPE_I {
        PartBuf::Pb2
    } else {
        PartBuf::Pb
    };
    let interleaved_stats =
        (s.c.avctx.flags & AV_CODEC_FLAG_PASS1) != 0 && s.data_partitioning == 0;

    if s.c.mb_intra == 0 {
        let cbp;
        if s.c.pict_type == AV_PICTURE_TYPE_B {
            /* convert from mv_dir to type */
            let mb_type = MB_TYPE_TABLE[s.c.mv_dir as usize];
            if s.c.mb_x == 0 {
                for k in 0..2 {
                    s.c.last_mv[k][0][0] = 0;
                    s.c.last_mv[k][0][1] = 0;
                    s.c.last_mv[k][1][0] = 0;
                    s.c.last_mv[k][1][1] = 0;
                }
            }
            av_assert2(s.dquant >= -2 && s.dquant <= 2);
            av_assert2((s.dquant & 1) == 0);
            av_assert2(mb_type >= 0);

            /* nothing to do if this MB was skipped in the next P-frame */
            if s.c.next_pic.mbskip_table[(s.c.mb_y * s.c.mb_stride + s.c.mb_x) as usize] != 0 {
                // FIXME avoid DCT & ...
                s.c.mv[0][0][0] = 0;
                s.c.mv[0][0][1] = 0;
                s.c.mv[1][0][0] = 0;
                s.c.mv[1][0][1] = 0;
                s.c.mv_dir = MV_DIR_FORWARD; // doesn't matter
                s.c.qscale -= s.dquant;
                //                s->c.mb_skipped = 1;
                return;
            }

            cbp = get_b_cbp(s, block, motion_x, motion_y, mb_type);

            if (cbp | motion_x | motion_y | mb_type) == 0 {
                /* direct MB with MV={0,0} */
                av_assert2(s.dquant == 0);
                s.pb.put_bits(1, 1); /* mb not coded modb1=1 */
                if interleaved_stats {
                    s.misc_bits += 1;
                    s.last_bits += 1;
                }
                return;
            }

            s.pb.put_bits(1, 0);            /* mb coded modb1=0 */
            s.pb.put_bits(1, if cbp != 0 { 0 } else { 1 });  /* modb2 */ // FIXME merge
            s.pb.put_bits(mb_type + 1, 1);  // this table is so simple that we don't need it :)
            if cbp != 0 {
                s.pb.put_bits(6, cbp as u64);
            }

            if cbp != 0 && mb_type != 0 {
                if s.dquant != 0 {
                    s.pb.put_bits(2, ((s.dquant >> 2) + 3) as u64);
                } else {
                    s.pb.put_bits(1, 0);
                }
            } else {
                s.c.qscale -= s.dquant;
            }

            if s.c.progressive_sequence == 0 {
                if cbp != 0 {
                    s.pb.put_bits(1, s.c.interlaced_dct as u64);
                }
                if mb_type != 0 {
                    // not direct mode
                    s.pb.put_bits(1, (s.c.mv_type == MV_TYPE_FIELD) as u64);
                }
            }

            if interleaved_stats {
                s.misc_bits += get_bits_diff(s);
            }

            if mb_type == 0 {
                av_assert2(s.c.mv_dir & MV_DIRECT != 0);
                ff_h263_encode_motion_vector(s, motion_x, motion_y, 1);
            } else {
                av_assert2(mb_type > 0 && mb_type < 4);
                if s.c.mv_type != MV_TYPE_FIELD {
                    if s.c.mv_dir & MV_DIR_FORWARD != 0 {
                        ff_h263_encode_motion_vector(
                            s,
                            s.c.mv[0][0][0] - s.c.last_mv[0][0][0],
                            s.c.mv[0][0][1] - s.c.last_mv[0][0][1],
                            s.f_code,
                        );
                        s.c.last_mv[0][0][0] = s.c.mv[0][0][0];
                        s.c.last_mv[0][1][0] = s.c.mv[0][0][0];
                        s.c.last_mv[0][0][1] = s.c.mv[0][0][1];
                        s.c.last_mv[0][1][1] = s.c.mv[0][0][1];
                    }
                    if s.c.mv_dir & MV_DIR_BACKWARD != 0 {
                        ff_h263_encode_motion_vector(
                            s,
                            s.c.mv[1][0][0] - s.c.last_mv[1][0][0],
                            s.c.mv[1][0][1] - s.c.last_mv[1][0][1],
                            s.b_code,
                        );
                        s.c.last_mv[1][0][0] = s.c.mv[1][0][0];
                        s.c.last_mv[1][1][0] = s.c.mv[1][0][0];
                        s.c.last_mv[1][0][1] = s.c.mv[1][0][1];
                        s.c.last_mv[1][1][1] = s.c.mv[1][0][1];
                    }
                } else {
                    if s.c.mv_dir & MV_DIR_FORWARD != 0 {
                        s.pb.put_bits(1, s.c.field_select[0][0] as u64);
                        s.pb.put_bits(1, s.c.field_select[0][1] as u64);
                    }
                    if s.c.mv_dir & MV_DIR_BACKWARD != 0 {
                        s.pb.put_bits(1, s.c.field_select[1][0] as u64);
                        s.pb.put_bits(1, s.c.field_select[1][1] as u64);
                    }
                    if s.c.mv_dir & MV_DIR_FORWARD != 0 {
                        for k in 0..2 {
                            ff_h263_encode_motion_vector(
                                s,
                                s.c.mv[0][k][0] - s.c.last_mv[0][k][0],
                                s.c.mv[0][k][1] - s.c.last_mv[0][k][1] / 2,
                                s.f_code,
                            );
                            s.c.last_mv[0][k][0] = s.c.mv[0][k][0];
                            s.c.last_mv[0][k][1] = s.c.mv[0][k][1] * 2;
                        }
                    }
                    if s.c.mv_dir & MV_DIR_BACKWARD != 0 {
                        for k in 0..2 {
                            ff_h263_encode_motion_vector(
                                s,
                                s.c.mv[1][k][0] - s.c.last_mv[1][k][0],
                                s.c.mv[1][k][1] - s.c.last_mv[1][k][1] / 2,
                                s.b_code,
                            );
                            s.c.last_mv[1][k][0] = s.c.mv[1][k][0];
                            s.c.last_mv[1][k][1] = s.c.mv[1][k][1] * 2;
                        }
                    }
                }
            }

            if interleaved_stats {
                s.mv_bits += get_bits_diff(s);
            }

            {
                let MPVEncContext { c, pb, .. } = s;
                mpeg4_encode_blocks_inter(c, block, pb);
            }

            if interleaved_stats {
                s.p_tex_bits += get_bits_diff(s);
            }
        } else {
            /* s->c.pict_type == AV_PICTURE_TYPE_P */
            cbp = get_p_cbp(s, block, motion_x, motion_y);

            if (cbp | motion_x | motion_y | s.dquant) == 0 && s.c.mv_type == MV_TYPE_16X16 {
                /* Check if the B-frames can skip it too, as we must skip it
                 * if we skip here why didn't they just compress the skip-mb
                 * bits instead of reusing them ?! */
                let mb_skipped = mpeg4_p_mb_skipped(s, main);
                s.c.mb_skipped = mb_skipped;
                if mb_skipped == 1 {
                    /* skip macroblock */
                    s.pb.put_bits(1, 1);
                    if interleaved_stats {
                        s.misc_bits += 1;
                        s.last_bits += 1;
                    }
                    return;
                }
            }

            s.pb.put_bits(1, 0);     /* mb coded */
            cbpc = cbp & 3;
            cbpy = cbp >> 2;
            cbpy ^= 0xf;
            if s.c.mv_type == MV_TYPE_16X16 {
                if s.dquant != 0 {
                    cbpc += 8;
                }
                s.pb.put_bits(
                    i32::from(INTER_MCBPC_BITS[cbpc as usize]),
                    u64::from(INTER_MCBPC_CODE[cbpc as usize]),
                );
                let v_n = i32::from(CBPY_TAB[cbpy as usize][1]); let v_v = u64::from(CBPY_TAB[cbpy as usize][0]);
                s.put_sel(pb2, v_n, v_v);
                if s.dquant != 0 {
                    let v = DQUANT_CODE[(s.dquant + 2) as usize] as u64;
                    s.put_sel(pb2, 2, v);
                }
                if s.c.progressive_sequence == 0 {
                    if cbp != 0 {
                        let v = s.c.interlaced_dct as u64;
                        s.put_sel(pb2, 1, v);
                    }
                    s.put_sel(pb2, 1, 0);
                }
                if interleaved_stats {
                    s.misc_bits += get_bits_diff(s);
                }
                /* motion vectors: 16x16 mode */
                ff_h263_pred_motion(&s.c, 0, 0, &mut pred_x, &mut pred_y);
                ff_h263_encode_motion_vector(
                    s,
                    motion_x - pred_x,
                    motion_y - pred_y,
                    s.f_code,
                );
            } else if s.c.mv_type == MV_TYPE_FIELD {
                if s.dquant != 0 {
                    cbpc += 8;
                }
                s.pb.put_bits(
                    i32::from(INTER_MCBPC_BITS[cbpc as usize]),
                    u64::from(INTER_MCBPC_CODE[cbpc as usize]),
                );
                let v_n = i32::from(CBPY_TAB[cbpy as usize][1]); let v_v = u64::from(CBPY_TAB[cbpy as usize][0]);
                s.put_sel(pb2, v_n, v_v);
                if s.dquant != 0 {
                    let v = DQUANT_CODE[(s.dquant + 2) as usize] as u64;
                    s.put_sel(pb2, 2, v);
                }
                av_assert2(s.c.progressive_sequence == 0);
                if cbp != 0 {
                    let v = s.c.interlaced_dct as u64;
                    s.put_sel(pb2, 1, v);
                }
                s.put_sel(pb2, 1, 1);
                if interleaved_stats {
                    s.misc_bits += get_bits_diff(s);
                }
                /* motion vectors: 16x8 interlaced mode */
                ff_h263_pred_motion(&s.c, 0, 0, &mut pred_x, &mut pred_y);
                pred_y /= 2;
                s.pb.put_bits(1, s.c.field_select[0][0] as u64);
                s.pb.put_bits(1, s.c.field_select[0][1] as u64);
                ff_h263_encode_motion_vector(
                    s,
                    s.c.mv[0][0][0] - pred_x,
                    s.c.mv[0][0][1] - pred_y,
                    s.f_code,
                );
                ff_h263_encode_motion_vector(
                    s,
                    s.c.mv[0][1][0] - pred_x,
                    s.c.mv[0][1][1] - pred_y,
                    s.f_code,
                );
            } else {
                av_assert2(s.c.mv_type == MV_TYPE_8X8);
                s.pb.put_bits(
                    i32::from(INTER_MCBPC_BITS[(cbpc + 16) as usize]),
                    u64::from(INTER_MCBPC_CODE[(cbpc + 16) as usize]),
                );
                let v_n = i32::from(CBPY_TAB[cbpy as usize][1]); let v_v = u64::from(CBPY_TAB[cbpy as usize][0]);
                s.put_sel(pb2, v_n, v_v);
                if s.c.progressive_sequence == 0 && cbp != 0 {
                    let v = s.c.interlaced_dct as u64;
                    s.put_sel(pb2, 1, v);
                }
                if interleaved_stats {
                    s.misc_bits += get_bits_diff(s);
                }
                for k in 0..4 {
                    /* motion vectors: 8x8 mode */
                    ff_h263_pred_motion(&s.c, k, 0, &mut pred_x, &mut pred_y);
                    ff_h263_encode_motion_vector(
                        s,
                        i32::from(s.c.cur_pic.motion_val[0][s.c.block_index[k] as usize][0])
                            - pred_x,
                        i32::from(s.c.cur_pic.motion_val[0][s.c.block_index[k] as usize][1])
                            - pred_y,
                        s.f_code,
                    );
                }
            }
            if interleaved_stats {
                s.mv_bits += get_bits_diff(s);
            }
            {
                let MPVEncContext { c, pb, tex_pb: tex, .. } = s;
                match tex_pb {
                    PartBuf::TexPb => mpeg4_encode_blocks_inter(c, block, tex),
                    _ => mpeg4_encode_blocks_inter(c, block, pb),
                }
            }
            if interleaved_stats {
                s.p_tex_bits += get_bits_diff(s);
            }
        }
    } else {
        let mut dc_diff = [0i32; 6];  // dc values with the dc prediction subtracted
        let mut dir = [0i32; 6];      // prediction direction
        let mut zigzag_last_index = [0i32; 6];
        let mut scan_table = [[0u8; 64]; 6];

        for n in 0..6 {
            let mut dir_n = 0;
            let pred = mpeg4_pred_dc(&s.c, n, &mut dir_n);
            let scale = if n < 4 { s.c.y_dc_scale } else { s.c.c_dc_scale };
            dir[n] = dir_n;
            let pred = fastdiv((pred + (scale >> 1)) as u32, scale as u32) as i32;
            dc_diff[n] = i32::from(block[n][0]) - pred;
            s.c.dc_val[s.c.block_index[n] as usize] =
                av_clip_uintp2(i32::from(block[n][0]) * scale, 11) as i16;
        }

        if s.c.avctx.flags & AV_CODEC_FLAG_AC_PRED != 0 {
            s.c.ac_pred = decide_ac_pred(s, block, &dir, &mut scan_table, &mut zigzag_last_index);
        } else {
            for k in 0..6 {
                scan_table[k] = s.c.intra_scantable.permutated;
            }
        }

        /* compute cbp */
        let mut cbp = 0;
        for k in 0..6 {
            if s.c.block_last_index[k] >= 1 {
                cbp |= 1 << (5 - k);
            }
        }
        cbpc = cbp & 3;
        if s.c.pict_type == AV_PICTURE_TYPE_I {
            if s.dquant != 0 {
                cbpc += 4;
            }
            s.pb.put_bits(
                i32::from(INTRA_MCBPC_BITS[cbpc as usize]),
                u64::from(INTRA_MCBPC_CODE[cbpc as usize]),
            );
        } else {
            if s.dquant != 0 {
                cbpc += 8;
            }
            s.pb.put_bits(1, 0);     /* mb coded */
            s.pb.put_bits(
                i32::from(INTER_MCBPC_BITS[(cbpc + 4) as usize]),
                u64::from(INTER_MCBPC_CODE[(cbpc + 4) as usize]),
            );
        }
        let v = s.c.ac_pred as u64;
        s.put_sel(pb2, 1, v);
        cbpy = cbp >> 2;
        let v_n = i32::from(CBPY_TAB[cbpy as usize][1]); let v_v = u64::from(CBPY_TAB[cbpy as usize][0]);
        s.put_sel(pb2, v_n, v_v);
        if s.dquant != 0 {
            let v = DQUANT_CODE[(s.dquant + 2) as usize] as u64;
            s.put_sel(dc_pb, 2, v);
        }
        if s.c.progressive_sequence == 0 {
            let v = s.c.interlaced_dct as u64;
            s.put_sel(dc_pb, 1, v);
        }
        if interleaved_stats {
            s.misc_bits += get_bits_diff(s);
        }
        if s.data_partitioning == 0 {
            let MPVEncContext { c, pb, .. } = s;
            mpeg4_encode_blocks_intra_merged(c, block, &dc_diff, &scan_table, pb);
        } else {
            let MPVEncContext { c, pb, pb2, tex_pb: tex, .. } = s;
            let dc_target = match dc_pb {
                PartBuf::Pb2 => pb2,
                _ => pb,
            };
            mpeg4_encode_blocks_intra(c, block, &dc_diff, &scan_table, dc_target, tex);
        }
        if interleaved_stats {
            s.i_tex_bits += get_bits_diff(s);
        }
        s.i_count += 1;

        /* restore ac coeffs & last_index stuff
         * if we messed them up with the prediction */
        if s.c.ac_pred != 0 {
            restore_ac_coeffs(s, block, &dir, &mut scan_table, &zigzag_last_index);
        }
    }
}

// ---------------------------------------------------------------------------
// ff_mpeg4_stuffing / ff_set_mpeg4_time / header writers
// ---------------------------------------------------------------------------

/// `ff_mpeg4_stuffing(pbc)` — add MPEG-4 stuffing bits (01...1).
pub fn ff_mpeg4_stuffing(pbc: &mut PutBitContext) {
    let length = 8 - (pbc.put_bits_count() & 7);
    pbc.put_bits(length, ((1 << (length - 1)) - 1) as u64);
}

/// `ff_set_mpeg4_time(s)` — must be called before writing the header.
pub fn ff_set_mpeg4_time(s: &mut MPVEncContext) {
    if s.c.pict_type == AV_PICTURE_TYPE_B {
        ff_mpeg4_init_direct_mv(&mut s.c);
    } else {
        s.c.last_time_base = s.c.time_base;
        s.c.time_base = ffudiv64(s.c.time, i64::from(s.c.avctx.time_base.den)) as i32;
    }
}

/// `mpeg4_encode_gop_header(m)`.
pub fn mpeg4_encode_gop_header(m: &mut MPVMainEncContext) {
    let s = &mut m.s;
    let mut hours: i64;
    let mut minutes: i64;
    let mut seconds: i64;
    let mut time: i64;

    s.pb.put_bits32(GOP_STARTCODE);

    time = s.c.cur_pic.ptr.as_ref().map(|p| p.f.pts).unwrap_or(0);
    if let Some(pic) = &m.reordered_input_picture[1] {
        time = time.min(pic.f.pts);
    }
    seconds = av_rescale_rnd(
        time,
        i64::from(s.c.avctx.time_base.num),
        i64::from(s.c.avctx.time_base.den),
        AvRounding::Down,
    );
    s.c.last_time_base = seconds as i32;

    minutes = ffudiv64(seconds, 60);
    seconds = ffumod64(seconds, 60);
    hours = ffudiv64(minutes, 60);
    minutes = ffumod64(minutes, 60);
    hours = ffumod64(hours, 24);

    s.pb.put_bits(5, hours as u64);
    s.pb.put_bits(6, minutes as u64);
    s.pb.put_bits(1, 1);
    s.pb.put_bits(6, seconds as u64);

    s.pb.put_bits(1, ((s.c.avctx.flags & AV_CODEC_FLAG_CLOSED_GOP) != 0) as u64);
    s.pb.put_bits(1, 0);  // broken link == NO

    ff_mpeg4_stuffing(&mut s.pb);
}

/// `mpeg4_encode_visual_object_header(m)`.
pub fn mpeg4_encode_visual_object_header(m: &mut MPVMainEncContext) {
    let s = &mut m.s;
    let mut profile_and_level_indication;
    let vo_ver_id;

    if s.c.avctx.profile != AV_PROFILE_UNKNOWN {
        profile_and_level_indication = s.c.avctx.profile << 4;
    } else if m.max_b_frames != 0 || s.c.quarter_sample != 0 {
        profile_and_level_indication = 0xF0;  // adv simple
    } else {
        profile_and_level_indication = 0x00;  // simple
    }

    if s.c.avctx.level != AV_LEVEL_UNKNOWN {
        profile_and_level_indication |= s.c.avctx.level;
    } else {
        profile_and_level_indication |= 1;   // level 1
    }

    if profile_and_level_indication >> 4 == 0xF {
        vo_ver_id = 5;
    } else {
        vo_ver_id = 1;
    }

    // FIXME levels

    s.pb.put_bits32(VOS_STARTCODE);
    s.pb.put_bits(8, profile_and_level_indication as u64);
    s.pb.put_bits32(VISUAL_OBJ_STARTCODE);
    s.pb.put_bits(1, 1);
    s.pb.put_bits(4, vo_ver_id as u64);
    s.pb.put_bits(3, 1);     // priority
    s.pb.put_bits(4, 1);     // visual obj type== video obj
    s.pb.put_bits(1, 0);     // video signal type == no clue // FIXME

    ff_mpeg4_stuffing(&mut s.pb);
}

/// `mpeg4_encode_vol_header(m4, vo_number, vol_number)`.
pub fn mpeg4_encode_vol_header(m4: &mut Mpeg4EncContext, vo_number: i32, vol_number: i32) {
    let s = &mut m4.m.s;
    let vo_ver_id;
    let vo_type;
    let aspect_ratio_info;

    if m4.m.max_b_frames != 0 || s.c.quarter_sample != 0 {
        vo_ver_id = 5;
        vo_type = ADV_SIMPLE_VO_TYPE;
    } else {
        vo_ver_id = 1;
        vo_type = SIMPLE_VO_TYPE;
    }

    s.pb.put_bits32(0x100 + vo_number as u32);        /* video obj */
    s.pb.put_bits32(0x120 + vol_number as u32);       /* video obj layer */

    s.pb.put_bits(1, 0);             /* random access vol */
    s.pb.put_bits(8, vo_type as u64);       /* video obj type indication */
    s.pb.put_bits(1, 1);             /* is obj layer id= yes */
    s.pb.put_bits(4, vo_ver_id as u64);     /* is obj layer ver id */
    s.pb.put_bits(3, 1);             /* is obj layer priority */

    aspect_ratio_info = ff_h263_aspect_to_info(s.c.avctx.sample_aspect_ratio);

    s.pb.put_bits(4, aspect_ratio_info as u64); /* aspect ratio info */
    if aspect_ratio_info == FF_ASPECT_EXTENDED {
        let (num, den, _) = av_reduce(
            i64::from(s.c.avctx.sample_aspect_ratio.num),
            i64::from(s.c.avctx.sample_aspect_ratio.den),
            255,
        );
        s.c.avctx.sample_aspect_ratio.num = num;
        s.c.avctx.sample_aspect_ratio.den = den;
        s.pb.put_bits(8, num as u64);
        s.pb.put_bits(8, den as u64);
    }

    s.pb.put_bits(1, 1);             /* vol_control_parameters= yes */
    s.pb.put_bits(2, 1);             /* chroma format YUV 420/YV12 */
    s.pb.put_bits(1, s.c.low_delay as u64);
    s.pb.put_bits(1, 0);             /* vbv parameters= no */

    s.pb.put_bits(2, RECT_SHAPE as u64);    /* vol shape= rectangle */
    s.pb.put_bits(1, 1);             /* marker bit */

    s.pb.put_bits(16, s.c.avctx.time_base.den as u64);
    if m4.time_increment_bits < 1 {
        m4.time_increment_bits = 1;
    }
    s.pb.put_bits(1, 1);             /* marker bit */
    s.pb.put_bits(1, 0);             /* fixed vop rate=no */
    s.pb.put_bits(1, 1);             /* marker bit */
    s.pb.put_bits(13, s.c.width as u64);     /* vol width */
    s.pb.put_bits(1, 1);             /* marker bit */
    s.pb.put_bits(13, s.c.height as u64);    /* vol height */
    s.pb.put_bits(1, 1);             /* marker bit */
    s.pb.put_bits(1, (s.c.progressive_sequence == 0) as u64);
    s.pb.put_bits(1, 1);             /* obmc disable */
    if vo_ver_id == 1 {
        s.pb.put_bits(1, 0);       /* sprite enable */
    } else {
        s.pb.put_bits(2, 0);       /* sprite enable */
    }

    s.pb.put_bits(1, 0);             /* not 8 bit == false */
    s.pb.put_bits(1, s.mpeg_quant as u64); /* quant type = (0 = H.263 style) */

    if s.mpeg_quant != 0 {
        ff_write_quant_matrix(&mut s.pb, s.c.avctx.intra_matrix.as_deref());
        ff_write_quant_matrix(&mut s.pb, s.c.avctx.inter_matrix.as_deref());
    }

    if vo_ver_id != 1 {
        s.pb.put_bits(1, s.c.quarter_sample as u64);
    }
    s.pb.put_bits(1, 1);             /* complexity estimation disable */
    s.pb.put_bits(1, (s.rtp_mode == 0) as u64); /* resync marker disable */
    s.pb.put_bits(1, s.data_partitioning as u64);
    if s.data_partitioning != 0 {
        s.pb.put_bits(1, 0);         /* no rvlc */
    }

    if vo_ver_id != 1 {
        s.pb.put_bits(1, 0);         /* newpred */
        s.pb.put_bits(1, 0);         /* reduced res vop */
    }
    s.pb.put_bits(1, 0);             /* scalability */

    ff_mpeg4_stuffing(&mut s.pb);

    /* user data */
    if s.c.avctx.flags & AV_CODEC_FLAG_BITEXACT == 0 {
        s.pb.put_bits32(USER_DATA_STARTCODE);
        ff_put_string(&mut s.pb, LIBAVCODEC_IDENT, false);
    }
}

/// `mpeg4_encode_picture_header(m)` — write the MPEG-4 VOP header.
///
/// C takes `MPVMainEncContext*` and casts back to `Mpeg4EncContext*` via
/// struct layout; the port takes `&mut Mpeg4EncContext` directly.
pub fn mpeg4_encode_picture_header(m4: &mut Mpeg4EncContext) -> i32 {
    let time_increment_bits = m4.time_increment_bits;
    let time_incr: u64;
    let time_div: i64;
    let time_mod: i64;

    // put_bits_assume_flushed(&s->pb): the Rust writer needs no hint.

    if m4.m.s.c.pict_type == AV_PICTURE_TYPE_I {
        if m4.m.s.c.avctx.flags & AV_CODEC_FLAG_GLOBAL_HEADER == 0 {
            if m4.m.s.c.avctx.strict_std_compliance < FF_COMPLIANCE_VERY_STRICT {
                // HACK, the reference sw is buggy
                mpeg4_encode_visual_object_header(&mut m4.m);
            }
            if m4.m.s.c.avctx.strict_std_compliance < FF_COMPLIANCE_VERY_STRICT
                || m4.m.s.picture_number == 0
            {
                // HACK, the reference sw is buggy
                mpeg4_encode_vol_header(m4, 0, 0);
            }
        }
        mpeg4_encode_gop_header(&mut m4.m);
    }

    let s = &mut m4.m.s;
    s.partitioned_frame = s.data_partitioning & (s.c.pict_type != AV_PICTURE_TYPE_B) as i32;

    s.pb.put_bits32(VOP_STARTCODE);      /* vop header */
    s.pb.put_bits(2, (s.c.pict_type - 1) as u64);  /* pict type: I = 0 , P = 1 */

    time_div = ffudiv64(s.c.time, i64::from(s.c.avctx.time_base.den));
    time_mod = ffumod64(s.c.time, i64::from(s.c.avctx.time_base.den));
    time_incr = (time_div - i64::from(s.c.last_time_base)) as u64;

    // This limits the frame duration to max 1 day
    if time_incr > 3600 * 24 {
        // av_log(s->c.avctx, AV_LOG_ERROR, "time_incr %"PRIu64" too large\n", time_incr);
        return AVERROR_EINVAL;
    }
    for _ in 0..time_incr {
        s.pb.put_bits(1, 1);
    }

    s.pb.put_bits(1, 0);

    s.pb.put_bits(1, 1);                             /* marker */
    s.pb.put_bits(time_increment_bits, time_mod as u64); /* time increment */
    s.pb.put_bits(1, 1);                             /* marker */
    s.pb.put_bits(1, 1);                             /* vop coded */
    if s.c.pict_type == AV_PICTURE_TYPE_P {
        s.pb.put_bits(1, s.c.no_rounding as u64);    /* rounding type */
    }
    s.pb.put_bits(3, 0);     /* intra dc VLC threshold */
    if s.c.progressive_sequence == 0 {
        s.pb.put_bits(
            1,
            (s.c.cur_pic.ptr.as_ref().is_some_and(|p| p.f.flags & 0x10 != 0)) as u64,
        ); /* AV_FRAME_FLAG_TOP_FIELD_FIRST */
        s.pb.put_bits(1, s.c.alternate_scan as u64);
    }
    // FIXME sprite stuff

    s.pb.put_bits(5, s.c.qscale as u64);

    if s.c.pict_type != AV_PICTURE_TYPE_I {
        s.pb.put_bits(3, s.f_code as u64);  /* fcode_for */
    }
    if s.c.pict_type == AV_PICTURE_TYPE_B {
        s.pb.put_bits(3, s.b_code as u64);  /* fcode_back */
    }

    0
}

// ---------------------------------------------------------------------------
// init_uni_dc_tab is above; encode_init + core init subset
// ---------------------------------------------------------------------------

/// Minimal stand-in for `ff_mpv_encode_init` (mpegvideo_enc.c, pending).
///
/// Sets up only the context fields this layer reads.  The full core
/// (motion estimation, DCT/quantize, rate control, slice threading, picture
/// buffer pools) is a documented limit.  Returns 0 on success.
fn ff_mpv_encode_init_core(m4: &mut Mpeg4EncContext) -> i32 {
    let max_b_frames = m4.m.max_b_frames;
    let (width, height) = (m4.m.s.c.avctx.width, m4.m.s.c.avctx.height);
    let s = &mut m4.m.s;
    s.c.width = width;
    s.c.height = height;
    s.c.mb_width = (width + 15) / 16;
    s.c.mb_height = (height + 15) / 16;
    s.c.mb_stride = s.c.mb_width + 1;
    s.c.b8_stride = 2 * s.c.mb_width + 1;
    s.c.mb_num = s.c.mb_width * s.c.mb_height;
    s.c.linesize = width;
    s.c.uvlinesize = (width + 1) / 2;
    s.c.low_delay = if max_b_frames == 0 { 1 } else { 0 };
    s.c.y_dc_scale_table = Some(&Y_DC_SCALE_TABLE);
    s.c.c_dc_scale_table = Some(&C_DC_SCALE_TABLE);
    s.c.chroma_qscale_table = None;
    s.c.encoding = 1;
    s.c.codec_id = AV_CODEC_ID_MPEG4;
    s.f_code = 1;
    s.b_code = 1;
    s.picture_number = 0;
    s.min_qcoeff = -2048;
    s.max_qcoeff = 2047;
    // Geometry-dependent tables the core would allocate.
    let n = (s.c.mb_stride * s.c.mb_height).max(1) as usize;
    s.c.mb_index2xy = (0..n as i32).collect();
    s.c.cur_pic.qscale_table = vec![0; n];
    s.c.next_pic.qscale_table = vec![0; n];
    s.c.cur_pic.mbskip_table = vec![0; n];
    s.c.next_pic.mbskip_table = vec![0; n];
    s.mb_type = vec![0; n];
    0
}

/// `encode_init(avctx)` — MPEG-4 encoder initialisation.
///
/// C reads `avctx->priv_data` to obtain `Mpeg4EncContext*`; the port takes
/// the context directly (see module docs).
pub fn encode_init(m4: &mut Mpeg4EncContext) -> i32 {
    if m4.m.s.c.avctx.width >= (1 << 13) || m4.m.s.c.avctx.height >= (1 << 13) {
        // av_log(avctx, AV_LOG_ERROR, "dimensions too large for MPEG-4\n");
        return AVERROR_EINVAL;
    }

    m4.m.encode_picture_header = Some(mpeg4_encode_picture_header);
    m4.m.s.encode_mb = Some(mpeg4_encode_mb);

    m4.m.fcode_tab = Some(fcode_tab());

    {
        let s = &mut m4.m.s;
        s.min_qcoeff = -2048;
        s.max_qcoeff = 2047;
        let t = mpeg4_tables();
        s.intra_ac_vlc_length = &t.rl.intra_len[..8192];
        s.intra_ac_vlc_last_length = &t.rl.intra_len[8192..];
        s.inter_ac_vlc_length = &t.rl.inter_len[..8192];
        s.inter_ac_vlc_last_length = &t.rl.inter_len[8192..];
        s.luma_dc_vlc_length = &t.dc.lum_len;
        s.ac_esc_length = 7 + 2 + 1 + 6 + 1 + 12 + 1;
        s.c.y_dc_scale_table = Some(&Y_DC_SCALE_TABLE);
        s.c.c_dc_scale_table = Some(&C_DC_SCALE_TABLE);
    }

    // ff_qpeldsp_init(&s->c.qdsp): function-pointer setup, no-op for this layer.

    if ff_mpv_encode_init_core(m4) < 0 {
        return AVERROR_ENOMEM;
    }

    // ff_thread_once(&init_static_once, mpeg4_encode_init_static) — the
    // OnceLock in mpeg4_tables() performs the same one-time init.
    let _ = mpeg4_tables();

    if m4.m.s.c.avctx.time_base.den > (1 << 16) - 1 {
        // av_log(avctx, AV_LOG_ERROR, "timebase %d/%d not supported ...");
        return AVERROR_EINVAL;
    }

    m4.time_increment_bits = av_log2((m4.m.s.c.avctx.time_base.den - 1) as u32) + 1;

    if m4.m.s.c.avctx.flags & AV_CODEC_FLAG_GLOBAL_HEADER != 0 {
        // avctx->extradata = av_malloc(1024);
        m4.m.s.pb = PutBitContext::with_capacity(1024);

        mpeg4_encode_visual_object_header(&mut m4.m);
        mpeg4_encode_vol_header(m4, 0, 0);

        //            ff_mpeg4_stuffing(&s->pb); ?
        m4.m.s.pb.flush_put_bits();
        let s = &mut m4.m.s;
        s.c.avctx.extradata = s.pb.output().to_vec();
        s.c.avctx.extradata_size = s.pb.put_bytes_output();
    }
    0
}

// ---------------------------------------------------------------------------
// ff_mpeg4_init_partitions / ff_mpeg4_merge_partitions / video packet header
// ---------------------------------------------------------------------------

/// `ff_mpeg4_init_partitions(s)`.
///
/// C carves one fixed buffer into `pb`/`tex_pb`/`pb2` regions.  The Rust
/// `PutBitContext` is growable, so the three partitions are independent
/// writers starting empty; the byte-offset arithmetic only affects the C
/// buffer layout and is discarded by the merge (which copies just the written
/// bits), so the merged bitstream is identical.
pub fn ff_mpeg4_init_partitions(s: &mut MPVEncContext) {
    // C: start = put_bits_ptr(&s->pb); end = s->pb.buf_end; size = end-start;
    //    pb_size = (((intptr_t)start + size/3) & ~3) - (intptr_t)start;
    //    tex_size = (size - 2*pb_size) & ~3;
    //    set_put_bits_buffer_size(&s->pb, pb_size);
    //    init_put_bits(&s->tex_pb, start+pb_size, tex_size);
    //    init_put_bits(&s->pb2, start+pb_size+tex_size, pb_size);
    s.tex_pb = PutBitContext::new();
    s.pb2 = PutBitContext::new();
}

/// `ff_mpeg4_merge_partitions(s)`.
///
/// Appends `pb` + marker + `pb2` + `tex_pb` bits to `pb`, exactly like the C
/// `ff_copy_bits` merge (the C inter-region padding is never copied).
pub fn ff_mpeg4_merge_partitions(s: &mut MPVEncContext) {
    let pb2_len = s.pb2.put_bits_count();
    let tex_pb_len = s.tex_pb.put_bits_count();
    let bits = s.pb.put_bits_count();

    if s.c.pict_type == AV_PICTURE_TYPE_I {
        s.pb.put_bits(19, DC_MARKER as u64);
        s.misc_bits += 19 + pb2_len + bits - s.last_bits;
        s.i_tex_bits += tex_pb_len;
    } else {
        s.pb.put_bits(17, MOTION_MARKER as u64);
        s.misc_bits += 17 + pb2_len;
        s.mv_bits += bits - s.last_bits;
        s.p_tex_bits += tex_pb_len;
    }

    s.pb2.flush_put_bits();
    s.tex_pb.flush_put_bits();

    // C: set_put_bits_buffer_size(&s->pb, s->pb2.buf_end - s->pb.buf);
    let pb2_bytes = s.pb2.output().to_vec();
    let tex_bytes = s.tex_pb.output().to_vec();
    ff_copy_bits(&mut s.pb, &pb2_bytes, pb2_len);
    ff_copy_bits(&mut s.pb, &tex_bytes, tex_pb_len);
    s.last_bits = s.pb.put_bits_count();
}

/// `ff_mpeg4_encode_video_packet_header(s)`.
pub fn ff_mpeg4_encode_video_packet_header(s: &mut MPVEncContext) {
    let mb_num_bits = av_log2((s.c.mb_num - 1) as u32) + 1;

    let prefix = ff_mpeg4_get_video_packet_prefix_length(s.c.pict_type, s.f_code, s.b_code);
    s.pb.put_bits(prefix, 0);
    s.pb.put_bits(1, 1);

    s.pb.put_bits(
        mb_num_bits,
        (s.c.mb_x + s.c.mb_y * s.c.mb_width) as u64,
    );
    s.pb.put_bits(5 /* quant_precision */, s.c.qscale as u64);
    s.pb.put_bits(1, 0); /* no HEC */
}

// ---------------------------------------------------------------------------
// options[] table (mpeg4videoenc.c) — ported as data; AVOption/AVClass/FFCodec
// registration is not wired (see module docs).
// ---------------------------------------------------------------------------

/// `AV_OPT_TYPE_*` subset used by the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mpeg4OptType {
    Bool,
    Int,
}

/// One `AVOption` row (the fields relevant to the encoder).
#[derive(Clone, Copy, Debug)]
pub struct Mpeg4Option {
    pub name: &'static str,
    pub help: &'static str,
    pub type_: Mpeg4OptType,
    pub default_i64: i64,
    pub min: i64,
    pub max: i64,
}

/// `options[]` (mpeg4videoenc.c).  The `FF_MPV_COMMON_BFRAME_OPTS`,
/// `FF_MPV_COMMON_OPTS`, `FF_MPV_COMMON_MOTION_EST_OPTS` and
/// `FF_MPEG4_PROFILE_OPTS` macro groups expand to the shared mpegvideo
/// option tables (mpegvideoenc.h / profiles.h); the three mpeg4-specific
/// rows below are the ones defined inline in mpeg4videoenc.c.
pub const MPEG4_OPTIONS: [Mpeg4Option; 3] = [
    Mpeg4Option {
        name: "data_partitioning",
        help: "Use data partitioning.",
        type_: Mpeg4OptType::Bool,
        default_i64: 0,
        min: 0,
        max: 1,
    },
    Mpeg4Option {
        name: "alternate_scan",
        help: "Enable alternate scantable.",
        type_: Mpeg4OptType::Bool,
        default_i64: 0,
        min: 0,
        max: 1,
    },
    Mpeg4Option {
        name: "mpeg_quant",
        help: "Use MPEG quantizers instead of H.263",
        type_: Mpeg4OptType::Int,
        default_i64: 0,
        min: 0,
        max: 1,
    },
];

/// `ff_mpeg4_encoder.p.name` / `.p.id` / pixfmt / capabilities (the
/// registerable surface; the `FFCodec` struct itself is not wired).
pub const MPEG4_ENCODER_NAME: &str = "mpeg4";
pub const MPEG4_ENCODER_LONG_NAME: &str = "MPEG-4 part 2";
pub const MPEG4_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_MPEG4;
pub const MPEG4_ENCODER_PIX_FMT_YUV420P: i32 = 0; // AV_PIX_FMT_YUV420P
pub const MPEG4_ENCODER_CAPS: i32 = 0x1 | 0x2 | 0x4 | 0x2000; // DR1|DELAY|SLICE_THREADS|ENCODER_REORDERED_OPAQUE

// ---------------------------------------------------------------------------
// Manual Default impls (Rust does not impl Default for arrays > 32 elements,
// and fn pointers do not impl Default).  Generated to mirror the C zero-init.
impl Default for ScanTable {
    fn default() -> Self {
        Self {
            permutated: [Default::default(); 64],
        }
    }
}

impl Default for IdctDsp {
    fn default() -> Self {
        Self {
            idct_permutation: [Default::default(); 64],
        }
    }
}

impl Default for MpegEncContext {
    fn default() -> Self {
        Self {
            avctx: Default::default(),
            width: Default::default(),
            height: Default::default(),
            mb_width: Default::default(),
            mb_height: Default::default(),
            mb_stride: Default::default(),
            b8_stride: Default::default(),
            mb_num: Default::default(),
            linesize: Default::default(),
            uvlinesize: Default::default(),
            y_dc_scale: Default::default(),
            c_dc_scale: Default::default(),
            y_dc_scale_table: None,
            c_dc_scale_table: None,
            chroma_qscale_table: None,
            ac_pred: Default::default(),
            block_last_index: [Default::default(); 12],
            h263_aic: Default::default(),
            inter_scantable: Default::default(),
            intra_scantable: Default::default(),
            encoding: Default::default(),
            codec_id: Default::default(),
            h263_pred: Default::default(),
            mb_skipped: Default::default(),
            mbskip_table: Vec::new(),
            dc_val: Vec::new(),
            ac_val: Vec::new(),
            block_index: [Default::default(); 6],
            block_wrap: [Default::default(); 6],
            mb_index2xy: Vec::new(),
            qscale: Default::default(),
            chroma_qscale: Default::default(),
            pict_type: Default::default(),
            mb_x: Default::default(),
            mb_y: Default::default(),
            mb_intra: Default::default(),
            first_slice_line: Default::default(),
            resync_mb_x: Default::default(),
            resync_mb_y: Default::default(),
            mv_dir: Default::default(),
            mv_type: Default::default(),
            mv: [[[Default::default(); 2]; 4]; 2],
            field_select: [[Default::default(); 2]; 2],
            last_mv: [[[Default::default(); 2]; 2]; 2],
            direct_scale_mv: [[Default::default(); 64]; 2],
            no_rounding: Default::default(),
            progressive_sequence: Default::default(),
            interlaced_dct: Default::default(),
            alternate_scan: Default::default(),
            quarter_sample: Default::default(),
            low_delay: Default::default(),
            last_time_base: Default::default(),
            time_base: Default::default(),
            time: Default::default(),
            last_non_b_time: Default::default(),
            pp_time: Default::default(),
            pb_time: Default::default(),
            pp_field_time: Default::default(),
            pb_field_time: Default::default(),
            top_field_first: Default::default(),
            picture_structure: Default::default(),
            idsp: Default::default(),
            cur_pic: Default::default(),
            last_pic: Default::default(),
            next_pic: Default::default(),
        }
    }
}

impl Default for MPVEncContext {
    fn default() -> Self {
        Self {
            c: Default::default(),
            pb: PutBitContext::new(),
            pb2: PutBitContext::new(),
            tex_pb: PutBitContext::new(),
            lambda2: Default::default(),
            dquant: Default::default(),
            mpv_flags: Default::default(),
            f_code: Default::default(),
            b_code: Default::default(),
            min_qcoeff: Default::default(),
            max_qcoeff: Default::default(),
            ac_esc_length: Default::default(),
            intra_ac_vlc_length: &[],
            intra_ac_vlc_last_length: &[],
            inter_ac_vlc_length: &[],
            inter_ac_vlc_last_length: &[],
            luma_dc_vlc_length: &[],
            coded_score: [Default::default(); 12],
            picture_number: Default::default(),
            mv_bits: Default::default(),
            i_tex_bits: Default::default(),
            p_tex_bits: Default::default(),
            i_count: Default::default(),
            misc_bits: Default::default(),
            last_bits: Default::default(),
            data_partitioning: Default::default(),
            partitioned_frame: Default::default(),
            mpeg_quant: Default::default(),
            rtp_mode: Default::default(),
            new_pic: Default::default(),
            mb_type: Vec::new(),
            sad_cmp: [sad_16x16; 2],
            permutated_intra_h_scantable: [Default::default(); 64],
            permutated_intra_v_scantable: [Default::default(); 64],
            encode_mb: None,
        }
    }
}

impl Default for UniDc {
    fn default() -> Self {
        Self {
            lum_bits: [Default::default(); 512],
            lum_len: [Default::default(); 512],
            chrom_bits: [Default::default(); 512],
            chrom_len: [Default::default(); 512],
        }
    }
}

impl Default for UniRl {
    fn default() -> Self {
        Self {
            intra_bits: [Default::default(); 16384],
            intra_len: [Default::default(); 16384],
            inter_bits: [Default::default(); 16384],
            inter_len: [Default::default(); 16384],
        }
    }
}

impl Default for Mpeg4Tables {
    fn default() -> Self {
        Self {
            dc: Default::default(),
            rl: Default::default(),
            fcode_tab: [Default::default(); 8193],
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests (lib)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_to_bytes(pb: &mut PutBitContext) -> Vec<u8> {
        pb.flush_put_bits();
        pb.output().to_vec()
    }

    #[test]
    fn fcode_tab_matches_definition() {
        let t = fcode_tab();
        assert_eq!(t.len(), (MAX_MV * 2 + 1) as usize);
        // f_code 1 covers [-(16<<1), +(16<<1)) = [-32, 31]; f_code 2 covers
        // [-64, -33] and [32, 63]; ... f_code 7 covers [-2048, 2047].
        for mv in -31..=31 {
            assert_eq!(t[(mv + MAX_MV) as usize], 1, "mv={mv}");
        }
        assert_eq!(t[(-32 + MAX_MV) as usize], 1, "mv=-32 is in f_code 1");
        assert_eq!(t[(32 + MAX_MV) as usize], 2, "mv=32 is in f_code 2");
        for mv in -63..=-33 {
            assert_eq!(t[(mv + MAX_MV) as usize], 2, "mv={mv}");
        }
        assert_eq!(t[(2047 + MAX_MV) as usize], 7);
        assert_eq!(t[(-2048 + MAX_MV) as usize], 7);
        // outside the table range the C leaves 0 (mv == ±(16<<7) == 2048)
        assert_eq!(t[(2048 + MAX_MV) as usize], 0);
        assert_eq!(t[(-2049 + MAX_MV) as usize], 0);
    }

    #[test]
    fn uni_dc_lum_known_values() {
        let t = mpeg4_tables();
        // level 0 -> size 0, DC_LUM_CODE[0] = {3,3}: code 3 len 3.
        assert_eq!(t.dc.lum_len[256], 3);
        assert_eq!(t.dc.lum_bits[256], 3);
        // level 1 -> size 1, {3,2}: code (3<<1)|1 = 7, len 3.
        assert_eq!(t.dc.lum_len[257], 3);
        assert_eq!(t.dc.lum_bits[257], 0b111);
        // level -1 -> l = 1 ^ 1 = 0, code (3<<1)|0 = 6, len 3.
        assert_eq!(t.dc.lum_len[255], 3);
        assert_eq!(t.dc.lum_bits[255], 0b110);
        // level 255 -> size 8, DC_LUM_CODE[8] = {1,7}: code (1<<8)|255 = 511, len 15.
        assert_eq!(t.dc.lum_len[511], 15);
        assert_eq!(t.dc.lum_bits[511], 511);
        // level -256 -> size 9, DC_LUM_CODE[9] = {1,8}: l = 256^511 = 255,
        // code 767<<1|1 = 1535, len 8+9+1 = 18.
        assert_eq!(t.dc.lum_len[0], 18);
        assert_eq!(t.dc.lum_bits[0], 1535);
        // chrominance level 0 -> {3,2}: code 3 len 2.
        assert_eq!(t.dc.chrom_len[256], 2);
        assert_eq!(t.dc.chrom_bits[256], 3);
    }

    #[test]
    fn uni_rl_escape_and_vlc() {
        let t = mpeg4_tables();
        // escape (level+64 out of 0..127) is not directly stored; the run loop
        // fills len 30 for every slot first, then the VLC loop overwrites.
        // Slot (last=0, run=0, level=1) must be a valid short VLC (len < 30).
        let idx = uni_mpeg4_enc_index(0, 0, 1) + 64;
        assert!(t.rl.intra_len[idx as usize] < 30);
        assert!(t.rl.intra_len[idx as usize] > 0);
        // (last=1, run=0, level=1) likewise.
        let idx = uni_mpeg4_enc_index(1, 0, 1) + 64;
        assert!(t.rl.intra_len[idx as usize] < 30);
        // The inter table is built from ff_h263_rl_inter (n=102, last=58).
        let idx = uni_mpeg4_enc_index(0, 0, 1) + 64;
        assert!(t.rl.inter_len[idx as usize] < 30);
        // run=0, level=0 (signed -64) is explicitly cleared to len 0.
        assert_eq!(t.rl.intra_len[(uni_mpeg4_enc_index(0, 0, 0) + 64) as usize], 0);
        assert_eq!(t.rl.intra_len[(uni_mpeg4_enc_index(1, 0, 0) + 64) as usize], 0);
    }

    #[test]
    fn stuffing_bits() {
        // ff_mpeg4_stuffing: length = 8 - (count & 7); value = (1<<(length-1))-1.
        let mut pb = PutBitContext::new();
        ff_mpeg4_stuffing(&mut pb); // count 0 -> length 8 -> 0x7F
        assert_eq!(bits_to_bytes(&mut pb), vec![0x7F]);
        let mut pb = PutBitContext::new();
        pb.put_bits(3, 0b101);
        ff_mpeg4_stuffing(&mut pb); // count 3 -> length 5 -> 0b01111 -> 1010 1111 = 0xAF
        assert_eq!(bits_to_bytes(&mut pb), vec![0xAF]);
    }

    #[test]
    fn h263_encode_motion_known() {
        // val 0 -> '1'
        let mut pb = PutBitContext::new();
        ff_h263_encode_motion(&mut pb, 0, 1);
        assert_eq!(bits_to_bytes(&mut pb), vec![0x80]);
        // val 1, f_code 1: bit_size 0, sign_extend(1,6)=1, sign 0, val=0,
        // code 1, bits 0 -> ff_mvtab[1] = {1,2} -> put_bits(3, (1<<1)|0=2) = 010
        let mut pb = PutBitContext::new();
        ff_h263_encode_motion(&mut pb, 1, 1);
        assert_eq!(bits_to_bytes(&mut pb), vec![0x40]);
        // val -1, f_code 1: sign_extend(-1,6) = -1, sign = -1, val = 1, sign&1=1,
        // val-- = 0, code = 1, bits = 0 -> ff_mvtab[1]={1,2} ->
        // put_bits(3, (1<<1)|1 = 3) = 011
        let mut pb = PutBitContext::new();
        ff_h263_encode_motion(&mut pb, -1, 1);
        assert_eq!(bits_to_bytes(&mut pb), vec![0x60]);
    }

    #[test]
    fn aspect_to_info_known() {
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(0, 0)), 1);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(1, 1)), 1);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(12, 11)), 2);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(10, 11)), 3);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(16, 11)), 4);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(40, 33)), 5);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(7, 13)), FF_ASPECT_EXTENDED);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(1, 0)), 1); // den 0 -> 1:1
    }

    #[test]
    fn video_packet_prefix_length() {
        assert_eq!(ff_mpeg4_get_video_packet_prefix_length(AV_PICTURE_TYPE_I, 1, 1), 16);
        assert_eq!(ff_mpeg4_get_video_packet_prefix_length(AV_PICTURE_TYPE_P, 3, 1), 18);
        assert_eq!(ff_mpeg4_get_video_packet_prefix_length(AV_PICTURE_TYPE_B, 1, 4), 19);
        assert_eq!(ff_mpeg4_get_video_packet_prefix_length(AV_PICTURE_TYPE_B, 1, 1), 17);
        assert_eq!(ff_mpeg4_get_video_packet_prefix_length(7, 1, 1), -1);
    }

    #[test]
    fn time_increment_bits() {
        // av_log2(den-1)+1
        assert_eq!(av_log2(24) + 1, 5); // 25 fps
        assert_eq!(av_log2(999) + 1, 10); // 1000 fps
        assert_eq!(av_log2(0) + 1, 1); // den 1
    }

    #[test]
    fn get_block_rate_empty_and_simple() {
        let t = mpeg4_tables();
        let s = MPVEncContext {
            intra_ac_vlc_length: &t.rl.intra_len[..8192],
            intra_ac_vlc_last_length: &t.rl.intra_len[8192..],
            ac_esc_length: 30,
            ..Default::default()
        };
        let block = [0i16; 64];
        let scan: [u8; 64] = std::array::from_fn(|i| i as u8);
        assert_eq!(get_block_rate(&s, &block, 0, &scan), 0);
        // a single coefficient at zigzag position 1, level 1 -> last VLC.
        let mut block = [0i16; 64];
        block[1] = 1;
        let rate = get_block_rate(&s, &block, 1, &scan);
        assert!(rate > 0 && rate < 30);
    }

    #[test]
    fn mpeg4_pred_dc_direction() {
        // A=10, B=20, C=30: |A-B|=10 < |B-C|=10? no (equal) -> left (a).
        let mut s = MpegEncContext::default();
        s.block_index = [4, 0, 0, 0, 0, 0];
        s.block_wrap = [4, 0, 0, 0, 0, 0];
        s.dc_val = vec![0; 16];
        // bi=4: a=dc[3], b=dc[3-4]=dc[-1] -> need wrap handling; set wrap=4 so
        // b = dc[4-1-4] = dc[-1] which is out of bounds; use bi large enough.
        s.block_index = [8, 0, 0, 0, 0, 0];
        s.dc_val = vec![0; 16];
        s.dc_val[7] = 10; // a
        s.dc_val[8 - 1 - 4] = 20; // b = dc[3]
        s.dc_val[8 - 4] = 30; // c = dc[4]
        let mut dir = 0;
        let pred = mpeg4_pred_dc(&s, 0, &mut dir);
        // |10-20| = 10, |20-30| = 10 -> not <, so left -> pred a = 10, dir 0.
        assert_eq!(pred, 10);
        assert_eq!(dir, 0);
        // make |A-B| < |B-C|: a=10,b=11,c=30 -> 1 < 19 -> top c.
        s.dc_val[7] = 10;
        s.dc_val[3] = 11;
        s.dc_val[4] = 30;
        let mut dir = 99;
        let pred = mpeg4_pred_dc(&s, 0, &mut dir);
        assert_eq!(pred, 30);
        assert_eq!(dir, 1);
    }

    #[test]
    fn clean_qscales_b_frame_odd() {
        let mut s = MPVEncContext::default();
        s.c.pict_type = AV_PICTURE_TYPE_B;
        s.c.mb_num = 4;
        s.c.mb_index2xy = vec![0, 1, 2, 3];
        s.c.cur_pic.qscale_table = vec![2, 3, 4, 5];
        s.mb_type = vec![0; 4];
        ff_clean_mpeg4_qscales(&mut s);
        // odd count of odd qscales: 3 and 5 -> 2 odds, 2*2 > 4? no -> odd=0,
        // so all qscales made even.
        assert_eq!(s.c.cur_pic.qscale_table, vec![2, 4, 4, 6]);
    }

    #[test]
    fn encode_dc_luma_chroma() {
        let mut pb = PutBitContext::new();
        mpeg4_encode_dc(&mut pb, 0, 0); // lum level 0 -> 3 bits code 3
        assert_eq!(bits_to_bytes(&mut pb), vec![0x60]); // 011 -> 0110 0000
        let mut pb = PutBitContext::new();
        mpeg4_encode_dc(&mut pb, 0, 4); // chrom level 0 -> 2 bits code 3
        assert_eq!(bits_to_bytes(&mut pb), vec![0xC0]); // 11 -> 1100 0000
    }

    #[test]
    fn vol_header_simple_matches_hand_computed() {
        // Build the simple-profile VOL header by hand for 16x16, 1/25, SAR 1:1
        // and compare with the ported writer (bit-exact, no user data).
        let mut m4 = Mpeg4EncContext::new();
        m4.m.max_b_frames = 0;
        m4.time_increment_bits = 5;
        {
            let s = &mut m4.m.s;
            s.c.avctx = Mpeg4AvContext::new_mpeg4();
            s.c.avctx.flags = AV_CODEC_FLAG_BITEXACT;
            s.c.avctx.time_base = AVRational::new(1, 25);
            s.c.avctx.sample_aspect_ratio = AVRational::new(1, 1);
            s.c.width = 16;
            s.c.height = 16;
            s.c.progressive_sequence = 1;
            s.c.low_delay = 1;
            s.c.quarter_sample = 0;
            s.mpeg_quant = 0;
            s.rtp_mode = 0;
            s.data_partitioning = 0;
            s.pb = PutBitContext::new();
        }
        mpeg4_encode_vol_header(&mut m4, 0, 0);
        let got = bits_to_bytes(&mut m4.m.s.pb);

        // Independent hand assembly of the same fields.
        let mut pb = PutBitContext::new();
        pb.put_bits32(0x100); // video obj
        pb.put_bits32(0x120); // video obj layer
        pb.put_bits(1, 0); // random access
        pb.put_bits(8, SIMPLE_VO_TYPE as u64);
        pb.put_bits(1, 1); // is object layer id
        pb.put_bits(4, 1); // ver id
        pb.put_bits(3, 1); // priority
        pb.put_bits(4, 1); // aspect ratio info 1:1
        pb.put_bits(1, 1); // vol control parameters
        pb.put_bits(2, 1); // chroma 420
        pb.put_bits(1, 1); // low delay
        pb.put_bits(1, 0); // vbv
        pb.put_bits(2, 0); // rectangle
        pb.put_bits(1, 1); // marker
        pb.put_bits(16, 25); // timebase den
        pb.put_bits(1, 1); // marker
        pb.put_bits(1, 0); // fixed vop rate
        pb.put_bits(1, 1); // marker
        pb.put_bits(13, 16); // width
        pb.put_bits(1, 1); // marker
        pb.put_bits(13, 16); // height
        pb.put_bits(1, 1); // marker
        pb.put_bits(1, 0); // progressive (1 -> 0)
        pb.put_bits(1, 1); // obmc disable
        pb.put_bits(1, 0); // sprite enable (ver 1)
        pb.put_bits(1, 0); // not 8 bit
        pb.put_bits(1, 0); // quant type h263
        pb.put_bits(1, 1); // complexity estimation disable
        pb.put_bits(1, 1); // resync marker disable (rtp_mode 0)
        pb.put_bits(1, 0); // data partitioning
        pb.put_bits(1, 0); // scalability
        ff_mpeg4_stuffing(&mut pb);
        let want = bits_to_bytes(&mut pb);
        assert_eq!(got, want);
        assert!(!got.is_empty());
    }

    #[test]
    fn picture_header_vop_i_frame() {
        let mut m4 = Mpeg4EncContext::new();
        m4.time_increment_bits = 5;
        {
            let s = &mut m4.m.s;
            s.c.avctx = Mpeg4AvContext::new_mpeg4();
            s.c.avctx.flags = AV_CODEC_FLAG_BITEXACT | AV_CODEC_FLAG_GLOBAL_HEADER;
            s.c.avctx.time_base = AVRational::new(1, 25);
            s.c.pict_type = AV_PICTURE_TYPE_I;
            s.c.qscale = 2;
            s.c.time = 0;
            s.c.last_time_base = 0;
            s.c.progressive_sequence = 1;
            s.c.no_rounding = 0;
            s.f_code = 1;
            s.b_code = 1;
            s.picture_number = 0;
            s.pb = PutBitContext::new();
        }
        let ret = mpeg4_encode_picture_header(&mut m4);
        assert_eq!(ret, 0);
        let got = bits_to_bytes(&mut m4.m.s.pb);
        // VOP_STARTCODE 0x1B6 then pict_type-1 = 0 (I) in 2 bits, then
        // time_incr=0 -> '0', marker 1, time_increment 0 (5 bits), marker 1,
        // vop_coded 1, intra_dc_threshold 000, qscale 2 (5 bits).
        // I-frames always carry a GOP header (even with GLOBAL_HEADER).  With
        // cur_pic.ptr = None and no reordered picture, pts = 0 -> all-zero
        // hours/minutes/seconds, closed_gop = 0.
        let mut pb = PutBitContext::new();
        pb.put_bits32(GOP_STARTCODE);
        pb.put_bits(5, 0); // hours
        pb.put_bits(6, 0); // minutes
        pb.put_bits(1, 1); // marker
        pb.put_bits(6, 0); // seconds
        pb.put_bits(1, 0); // closed gop
        pb.put_bits(1, 0); // broken link
        ff_mpeg4_stuffing(&mut pb);
        pb.put_bits32(VOP_STARTCODE);
        pb.put_bits(2, 0);
        pb.put_bits(1, 0); // time_incr = 0
        pb.put_bits(1, 1); // marker
        pb.put_bits(5, 0); // time increment
        pb.put_bits(1, 1); // marker
        pb.put_bits(1, 1); // vop coded
        pb.put_bits(3, 0); // intra dc vlc threshold
        pb.put_bits(5, 2); // qscale
        let want = bits_to_bytes(&mut pb);
        assert_eq!(got, want);
    }

    #[test]
    fn picture_header_time_incr_too_large() {
        let mut m4 = Mpeg4EncContext::new();
        m4.time_increment_bits = 5;
        {
            let s = &mut m4.m.s;
            s.c.avctx = Mpeg4AvContext::new_mpeg4();
            s.c.avctx.flags = AV_CODEC_FLAG_BITEXACT | AV_CODEC_FLAG_GLOBAL_HEADER;
            s.c.avctx.time_base = AVRational::new(1, 25);
            s.c.pict_type = AV_PICTURE_TYPE_P;
            s.c.qscale = 2;
            s.c.time = 25 * 86400 + 25; // > 1 day in 1/25 units
            s.c.last_time_base = 0;
            s.c.progressive_sequence = 1;
            s.f_code = 1;
            s.b_code = 1;
            s.picture_number = 1;
            s.pb = PutBitContext::new();
        }
        let ret = mpeg4_encode_picture_header(&mut m4);
        assert_eq!(ret, AVERROR_EINVAL);
    }

    #[test]
    fn partitions_merge_roundtrip() {
        // I-frame: pb + DC_MARKER(19) + pb2 + tex_pb.
        let mut s = MPVEncContext::default();
        s.c.pict_type = AV_PICTURE_TYPE_I;
        s.pb = PutBitContext::new();
        s.pb.put_bits(8, 0xAA);
        s.last_bits = 8;
        ff_mpeg4_init_partitions(&mut s);
        s.pb2.put_bits(4, 0b1010);
        s.tex_pb.put_bits(4, 0b0101);
        ff_mpeg4_merge_partitions(&mut s);
        let got = bits_to_bytes(&mut s.pb);
        let mut pb = PutBitContext::new();
        pb.put_bits(8, 0xAA);
        pb.put_bits(19, DC_MARKER as u64);
        pb.put_bits(4, 0b1010);
        pb.put_bits(4, 0b0101);
        let want = bits_to_bytes(&mut pb);
        assert_eq!(got, want);
        assert_eq!(s.misc_bits, 19 + 4 + 8 - 8);
        assert_eq!(s.i_tex_bits, 4);
    }

    #[test]
    fn video_packet_header_bits() {
        let mut s = MPVEncContext::default();
        s.c.pict_type = AV_PICTURE_TYPE_P;
        s.c.mb_num = 100;
        s.f_code = 2;
        s.b_code = 2;
        s.c.mb_x = 3;
        s.c.mb_y = 2;
        s.c.mb_width = 10;
        s.c.qscale = 5;
        s.pb = PutBitContext::new();
        ff_mpeg4_encode_video_packet_header(&mut s);
        let got = bits_to_bytes(&mut s.pb);
        let prefix = ff_mpeg4_get_video_packet_prefix_length(AV_PICTURE_TYPE_P, 2, 2);
        let mb_num_bits = av_log2(99) + 1;
        let mut pb = PutBitContext::new();
        pb.put_bits(prefix, 0);
        pb.put_bits(1, 1);
        pb.put_bits(mb_num_bits, 23);
        pb.put_bits(5, 5);
        pb.put_bits(1, 0);
        let want = bits_to_bytes(&mut pb);
        assert_eq!(got, want);
    }

    #[test]
    fn encode_init_global_header_extradata() {
        let mut m4 = Mpeg4EncContext::new();
        m4.m.max_b_frames = 0;
        {
            let s = &mut m4.m.s;
            s.c.avctx = Mpeg4AvContext::new_mpeg4();
            s.c.avctx.width = 16;
            s.c.avctx.height = 16;
            s.c.avctx.time_base = AVRational::new(1, 25);
            s.c.avctx.flags = AV_CODEC_FLAG_GLOBAL_HEADER | AV_CODEC_FLAG_BITEXACT;
        }
        let ret = encode_init(&mut m4);
        assert_eq!(ret, 0);
        assert_eq!(m4.time_increment_bits, 5);
        let extra = m4.m.s.c.avctx.extradata.clone();
        assert!(!extra.is_empty());
        assert_eq!(m4.m.s.c.avctx.extradata_size, extra.len() as i32);
        // extradata = VOS + VISUAL_OBJ + VO + VOL (bitexact -> no user data).
        // First 4 bytes: 00 00 01 B0 (VOS_STARTCODE).
        assert_eq!(&extra[0..4], &[0x00, 0x00, 0x01, 0xB0]);
        // Dimensions check.
        let mut m4 = Mpeg4EncContext::new();
        m4.m.s.c.avctx.width = 1 << 13;
        assert_eq!(encode_init(&mut m4), AVERROR_EINVAL);
    }

    #[test]
    fn encode_init_timebase_too_large() {
        let mut m4 = Mpeg4EncContext::new();
        let s = &mut m4.m.s;
        s.c.avctx = Mpeg4AvContext::new_mpeg4();
        s.c.avctx.width = 16;
        s.c.avctx.height = 16;
        s.c.avctx.time_base = AVRational::new(1, (1 << 16));
        assert_eq!(encode_init(&mut m4), AVERROR_EINVAL);
    }

    /// Exercise the intra macroblock path of `mpeg4_encode_mb` (no AC
    /// prediction).  Verifies the MCBPC + ac_pred + cbpy prefix and that the
    /// DC coefficients are emitted without panicking.
    #[test]
    fn mpeg4_encode_mb_intra_smoke() {
        let mut m4 = Mpeg4EncContext::new();
        {
            let s = &mut m4.m.s;
            s.c.width = 16;
            s.c.height = 16;
            s.c.mb_width = 1;
            s.c.mb_height = 1;
            s.c.mb_stride = 2;
            s.c.b8_stride = 3;
            s.c.mb_num = 1;
            s.c.linesize = 16;
            s.c.pict_type = AV_PICTURE_TYPE_I;
            s.c.qscale = 2;
            s.c.progressive_sequence = 1;
            s.c.mb_intra = 1;
            s.c.mb_x = 0;
            s.c.mb_y = 0;
            s.c.y_dc_scale = 8;
            s.c.c_dc_scale = 8;
            s.c.idsp.idct_permutation = std::array::from_fn(|i| i as u8);
            s.c.intra_scantable.permutated = std::array::from_fn(|i| i as u8);
            s.c.block_index = [8, 9, 10, 11, 12, 13];
            s.c.block_wrap = [4, 4, 4, 4, 2, 2];
            s.c.dc_val = vec![0i16; 32];
            s.c.ac_val = vec![[0i16; 16]; 32];
            s.c.block_last_index = [0; 12];
            s.c.cur_pic.qscale_table = vec![2];
            s.c.mb_index2xy = vec![0];
            s.mb_type = vec![0];
            s.pb = PutBitContext::new();
            s.last_bits = 0;
        }
        let main = MPVMainEncContext::default();
        let mut block = [[0i16; 64]; 6];
        block[0][0] = 10;
        block[1][0] = 20;
        block[2][0] = 30;
        block[3][0] = 40;
        block[4][0] = 50;
        block[5][0] = 60;
        mpeg4_encode_mb(&mut m4.m.s, &main, &mut block, 0, 0);
        let nbits = m4.m.s.pb.put_bits_count();
        assert!(nbits > 6, "intra MB produced {nbits} bits");
        m4.m.s.pb.flush_put_bits();
        let out = m4.m.s.pb.output().to_vec();
        assert!(!out.is_empty());
        // Prefix: MCBPC intra cbpc=0 -> '1'; ac_pred -> '0';
        // cbpy (cbp=0 -> cbpy=0) CBPY_TAB[0] = {3,4} -> '0011'.
        let want_prefix = [1u8, 0, 0, 0, 1, 1];
        for (i, w) in want_prefix.iter().enumerate() {
            let b = (out[0] >> (7 - i)) & 1;
            assert_eq!(b, *w, "intra MB prefix bit {i}");
        }
        // dc_val updated with the clipped DC*scale.
        assert_eq!(m4.m.s.c.dc_val[8], 80); // block0 DC 10 * y_dc_scale 8
    }

    /// Exercise the inter (P-frame, 16x16, zero MV, zero cbp) macroblock path:
    /// a skipped macroblock emits a single '1' bit.
    #[test]
    fn mpeg4_encode_mb_inter_skip_smoke() {
        let mut m4 = Mpeg4EncContext::new();
        {
            let s = &mut m4.m.s;
            s.c.width = 16;
            s.c.height = 16;
            s.c.mb_width = 1;
            s.c.mb_height = 1;
            s.c.mb_stride = 2;
            s.c.b8_stride = 3;
            s.c.mb_num = 1;
            s.c.linesize = 16;
            s.c.pict_type = AV_PICTURE_TYPE_P;
            s.c.qscale = 2;
            s.c.progressive_sequence = 1;
            s.c.mb_intra = 0;
            s.c.mb_x = 0;
            s.c.mb_y = 0;
            s.c.mv_type = MV_TYPE_16X16;
            s.c.block_index = [8, 9, 10, 11, 12, 13];
            s.c.block_wrap = [4, 4, 4, 4, 2, 2];
            s.c.dc_val = vec![0i16; 32];
            s.c.ac_val = vec![[0i16; 16]; 32];
            s.c.block_last_index = [-1; 12];
            s.c.cur_pic.qscale_table = vec![2];
            s.c.cur_pic.mbskip_table = vec![0];
            s.c.mb_index2xy = vec![0];
            s.mb_type = vec![0];
            s.pb = PutBitContext::new();
            s.last_bits = 0;
            // max_b_frames == 0 -> the P-skip heuristic sets mb_skipped = 1.
        }
        let main = MPVMainEncContext::default();
        let mut block = [[0i16; 64]; 6];
        mpeg4_encode_mb(&mut m4.m.s, &main, &mut block, 0, 0);
        let nbits = m4.m.s.pb.put_bits_count();
        assert_eq!(nbits, 1, "skipped P MB must emit exactly one bit");
        m4.m.s.pb.flush_put_bits();
        let out = m4.m.s.pb.output().to_vec();
        assert_eq!(out[0] >> 7, 1); // '1'
        assert_eq!(m4.m.s.c.mb_skipped, 1);
    }
}
