//! RealVideo 3.0 decoder — port of `libavcodec/rv30.c` (FFmpeg release/9.1).
//!
//! This module is a clean-room, bit-exact Rust port of the RV30-specific
//! decoder layer: the slice-header parser, the 4x4 intra-type decoder, the
//! macroblock-info decoder, the weak loop filter, the RV30 deblock loop
//! filter, the decoder initialisation and the `rv30data.h` tables, plus the
//! `rv34.h` context definitions (`SliceInfo`, `RV34DecContext`, the
//! `RV34_MB_*` macroblock types) that `rv30.c` operates on.
//!
//! # Scope / integration notes (documented limits)
//!
//! * `rv30.c` is a thin specialisation of the shared RV34 engine
//!   (`libavcodec/rv34.c`).  The shared engine — `ff_rv34_decode_init`,
//!   `ff_rv34_decode_frame`, the VLC tables (`rv34data.h` / `rv34vlc.h`),
//!   the macroblock reconstruction, `rv34dsp.c` / `rv30dsp.c` motion
//!   compensation and `h264pred.c` intra prediction — lives in the
//!   `rv34` / `rv34dsp` / `rv40` / `h264pred` modules, which are **not yet
//!   ported** (empty stubs at the time of this port).  Consequently:
//!
//!   - [`rv30_decode_init`] performs the RV30-specific initialisation
//!     (extradata validation, `max_rpr`, the function-pointer wiring and
//!     the DC-quantizer tables) but does **not** call `ff_rv34_decode_init`
//!     / `ff_rv30dsp_init`; those hooks are documented no-ops here until the
//!     shared engine lands.
//!   - [`Rv30Decoder::send_packet`] returns `AVERROR_PATCHWELCOME`: a full
//!     frame decode requires the RV34 macroblock engine.  The decoder
//!     struct exists so the module is registrable and its `open()` path
//!     (the RV30 init) is exercised.
//!
//! * `ff_rv34_get_start_offset` (from `rv34.c`) is ported here because
//!   `rv30_parse_slice_header` calls it; it is the only cross-file helper
//!   the RV30 layer needs.
//!
//! # Rust adaptations (documented deviations)
//!
//! * The crate is `#![forbid(unsafe_code)]`, so every raw-pointer walk in C
//!   is expressed with owned buffers plus byte offsets:
//!
//!   - `rv30_weak_loop_filter(uint8_t *src, ...)` becomes
//!     [`rv30_weak_loop_filter`] over the whole plane buffer plus the byte
//!     offset of `src[0]` (C reads `src[-2*step]` before the pointer).
//!   - `rv30_decode_intra_types(..., int8_t *dst)` becomes
//!     [`rv30_decode_intra_types`] over the whole `intra_types_hist`
//!     buffer plus the byte offset of `dst` (C reads `dst[-stride]` and
//!     `dst[-1]`).
//!   - `rv30_loop_filter` reaches the picture planes through
//!     `MpegEncContext::cur_pic`; the crate models `cur_pic` as an
//!     `Rc<RefCell<MPVPicture>>` with per-plane byte offsets, so the
//!     tables (`mb_type`, `qscale_table`) are snapshotted and the planes
//!     are obtained as mutable slices via [`frame_planes_mut`] (a local
//!     copy of the private helper in `mpegvideo_dec.rs`).
//!   - `rv30_decode_mb_info` reads `r->gb` in C; the Rust port takes the
//!     [`GetBitContext`] explicitly (`&mut GetBitContext`) because the
//!     crate's bit reader is a borrowing view and `RV34DecContext` owns no
//!     packet storage.  This is the only signature deviation.
//! * C `int8_t *` / `uint8_t *` history buffers become `Vec<i8>` /
//!   `Vec<u8>`; C pointers into them become `usize` offsets (the crate's
//!   standard offset model).
//! * `av_log` calls are preserved verbatim (message text, level and
//!   argument order) so the error paths are observable through the crate's
//!   log callback exactly like upstream.
//! * Out-of-range history bytes make C read out of bounds (undefined
//!   behaviour); the Rust port panics on the slice index instead.  The
//!   oracle fixtures therefore only use in-range (`-1..=8`) history, which
//!   is what the real RV34 caller produces.
//!
//! # Verification
//!
//! * `tests/oracle_video_rv30.rs` embeds a gcc-compiled C oracle transcript
//!   (the verbatim release/9.1 function bodies over minimal stand-ins) and
//!   mirrors the case battery bit-for-bit, plus live `ffmpeg` 9.1 checks.
//! * In-module unit tests cover hand-computed golden vectors for every
//!   function (see [`tests`]).

// Clippy pedantic is warn at the workspace level; the literal C port needs
// the usual cast/name allowances (same convention as mpegutils.rs).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::missing_panics_doc,
    clippy::type_complexity, // the C function-pointer fields
    clippy::too_many_lines,  // rv30_loop_filter is a literal port of a long C fn
    clippy::explicit_counter_loop, // C `for(mb_x=...; mb_x++; mb_pos++)`
    clippy::needless_late_init,    // C declarations at the top of the block
    clippy::if_not_else,           // C `if (pict_type != B) ... else ...`
    clippy::must_use_candidate,    // C functions have no must_use
    clippy::assigning_clones,      // C `dst = src` assignment
    clippy::borrow_as_ptr,         // std::ptr::eq on slice vs array
    non_upper_case_globals // RV34_MB_* mirror the C enum spelling
)]

use crate::mathtables::FF_CROP_TAB;
use crate::mpegvideo_dec::{MpegEncContext, PicRef};
use rustmpeg_bitstream::golomb::get_interleaved_ue_golomb;
use rustmpeg_bitstream::mathops_extra::MAX_NEG_CROP;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RV30;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::mpegutils::is_intra;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::char::{av_clip, av_log2};
use rustmpeg_util::error::{averror, AVERROR_INVALIDDATA};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_WARNING};
use rustmpeg_util::{AVERROR_EOF, AVFrame, AVMEDIA_TYPE_VIDEO};
use rustmpeg_util::AVPacket;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

// ============================================================================
// rv34.h — macroblock types and helpers
// ============================================================================

/// `MB_TYPE_SEPARATE_DC` (rv34.h).
pub const MB_TYPE_SEPARATE_DC: u32 = 0x0100_0000;

/// `IS_SEPARATE_DC(a)` (rv34.h).
#[inline]
pub const fn is_separate_dc(a: u32) -> bool {
    a & MB_TYPE_SEPARATE_DC != 0
}

/// `RV34_MB_TYPE_INTRA` — intra macroblock (rv34.h `enum RV40BlockTypes`).
pub const RV34_MB_TYPE_INTRA: i32 = 0;
/// `RV34_MB_TYPE_INTRA16x16` — intra with DCs in a separate 4x4 block.
pub const RV34_MB_TYPE_INTRA16x16: i32 = 1;
/// `RV34_MB_P_16x16` — P-frame, one motion frame.
pub const RV34_MB_P_16x16: i32 = 2;
/// `RV34_MB_P_8x8` — P-frame, 8x8 partitions.
pub const RV34_MB_P_8x8: i32 = 3;
/// `RV34_MB_B_FORWARD` — B-frame, forward prediction.
pub const RV34_MB_B_FORWARD: i32 = 4;
/// `RV34_MB_B_BACKWARD` — B-frame, backward prediction.
pub const RV34_MB_B_BACKWARD: i32 = 5;
/// `RV34_MB_SKIP` — skipped block.
pub const RV34_MB_SKIP: i32 = 6;
/// `RV34_MB_B_DIRECT` — B-frame, no motion vectors.
pub const RV34_MB_B_DIRECT: i32 = 7;
/// `RV34_MB_P_16x8` — P-frame, 16x8 partitions.
pub const RV34_MB_P_16x8: i32 = 8;
/// `RV34_MB_P_8x16` — P-frame, 8x16 partitions.
pub const RV34_MB_P_8x16: i32 = 9;
/// `RV34_MB_B_BIDIR` — B-frame, two motion vectors.
pub const RV34_MB_B_BIDIR: i32 = 10;
/// `RV34_MB_P_MIX16x16` — P-frame, separate DC, one motion vector.
pub const RV34_MB_P_MIX16x16: i32 = 11;
/// `RV34_MB_TYPES` — number of RV34 macroblock types.
pub const RV34_MB_TYPES: i32 = 12;

// ============================================================================
// rv30data.h — tables (verbatim)
// ============================================================================

/// `rv30_luma_dc_quant[32]` — DC quantizer mapping for RV30.
pub static RV30_LUMA_DC_QUANT: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 22, 22, 23, 23, 23, 24, 24,
    25, 25,
];
/// `rv30_itype_code[9*9*2]` — differences between predicted and real
/// intra type.
pub static RV30_ITYPE_CODE: [u8; 9 * 9 * 2] = [
    0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 2, 0, 0, 3, 3, 0, 1, 2, 2, 1, 0, 4, 4, 0, 3, 1, 1, 3, 0, 5,
    5, 0, 2, 2, 1, 4, 4, 1, 0, 6, 3, 2, 1, 5, 2, 3, 5, 1, 6, 0, 0, 7, 4, 2, 2, 4, 3, 3, 6, 1,
    1, 6, 7, 0, 0, 8, 5, 2, 4, 3, 2, 5, 3, 4, 1, 7, 4, 4, 7, 1, 8, 0, 6, 2, 3, 5, 5, 3, 2, 6,
    1, 8, 2, 7, 7, 2, 8, 1, 5, 4, 4, 5, 3, 6, 6, 3, 8, 2, 4, 6, 5, 5, 6, 4, 2, 8, 7, 3, 3, 7,
    6, 5, 5, 6, 7, 4, 4, 7, 8, 3, 3, 8, 7, 5, 8, 4, 5, 7, 4, 8, 6, 6, 7, 6, 5, 8, 8, 5, 6, 7,
    8, 6, 7, 7, 6, 8, 8, 7, 7, 8, 8, 8,
];
/// `rv30_itype_from_context[900]` — current intra type from its neighbours
/// and the decoded adjustment.  Three-dimensional matrix
/// `[-1..9][-1..9][0..9]`; the first two coordinates are the top and left
/// neighbours (-1 if unavailable).
pub static RV30_ITYPE_FROM_CONTEXT: [u8; 900] = [
    0, 9, 9, 9, 9, 9, 9, 9, 9, 0, 2, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 2, 0, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    0, 1, 9, 9, 9, 9, 9, 9, 9, 0, 2, 1, 6, 4, 8, 5, 7, 3, 1, 0, 2, 6, 5, 4, 3, 8, 7, 2, 8, 0,
    1, 7, 4, 3, 6, 5, 2, 0, 1, 3, 8, 5, 4, 7, 6, 2, 0, 1, 4, 6, 7, 8, 3, 5, 0, 1, 5, 2, 6, 3,
    8, 4, 7, 0, 1, 6, 2, 4, 7, 5, 8, 3, 2, 7, 0, 1, 4, 8, 6, 3, 5, 2, 8, 0, 1, 7, 3, 4, 5, 6,
    1, 0, 9, 9, 9, 9, 9, 9, 9, 1, 2, 5, 6, 3, 0, 4, 8, 7, 1, 6, 2, 5, 3, 0, 4, 8, 7, 2, 1, 7,
    6, 8, 3, 5, 0, 4, 1, 2, 5, 3, 6, 8, 4, 7, 0, 1, 6, 2, 0, 4, 5, 8, 7, 3, 1, 5, 2, 6, 3, 8,
    4, 0, 7, 1, 6, 0, 2, 4, 5, 7, 3, 8, 2, 1, 7, 6, 0, 8, 5, 4, 3, 1, 2, 7, 8, 3, 4, 5, 6, 0,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 2, 1, 8, 7, 6, 5, 4, 3, 1, 2, 0, 6, 5, 7, 4, 8, 3, 2, 8, 7,
    1, 0, 6, 4, 3, 5, 2, 0, 8, 1, 3, 7, 5, 4, 6, 2, 0, 4, 1, 7, 8, 6, 3, 5, 2, 0, 1, 5, 8, 4,
    6, 7, 3, 2, 0, 6, 1, 4, 7, 8, 5, 3, 2, 7, 8, 1, 0, 5, 4, 6, 3, 2, 8, 7, 1, 0, 4, 3, 6, 5,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 2, 1, 3, 5, 8, 6, 4, 7, 1, 0, 2, 5, 3, 6, 4, 8, 7, 2, 8, 1,
    0, 3, 5, 7, 6, 4, 3, 2, 5, 8, 1, 4, 6, 7, 0, 4, 2, 0, 6, 1, 5, 8, 3, 7, 5, 3, 1, 2, 8, 6,
    4, 0, 7, 1, 6, 0, 2, 4, 5, 8, 3, 7, 2, 7, 0, 1, 5, 4, 8, 6, 3, 2, 8, 3, 5, 1, 0, 7, 6, 4,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 2, 0, 6, 1, 4, 7, 5, 8, 3, 1, 6, 2, 0, 4, 5, 3, 7, 8, 2, 8, 7,
    6, 4, 0, 1, 5, 3, 4, 2, 1, 0, 6, 8, 3, 5, 7, 4, 2, 6, 0, 1, 5, 7, 8, 3, 1, 2, 5, 0, 6, 3,
    4, 7, 8, 6, 4, 0, 1, 2, 7, 5, 3, 8, 2, 7, 4, 6, 0, 1, 8, 5, 3, 2, 8, 7, 4, 6, 1, 3, 5, 0,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 5, 1, 2, 3, 6, 8, 0, 4, 7, 1, 5, 6, 3, 2, 0, 4, 8, 7, 2, 1, 5,
    3, 6, 8, 7, 4, 0, 5, 3, 1, 2, 6, 8, 4, 7, 0, 1, 6, 2, 4, 5, 8, 0, 3, 7, 5, 1, 3, 6, 2, 0,
    8, 4, 7, 1, 6, 5, 2, 0, 4, 3, 7, 8, 2, 7, 1, 6, 5, 0, 8, 3, 4, 2, 5, 1, 3, 6, 8, 4, 0, 7,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 1, 6, 2, 0, 5, 4, 3, 7, 8, 1, 6, 5, 4, 2, 3, 0, 7, 8, 2, 1, 6,
    7, 4, 8, 5, 3, 0, 2, 1, 6, 5, 8, 4, 3, 0, 7, 6, 4, 1, 2, 0, 5, 7, 8, 3, 1, 6, 5, 2, 3, 0,
    4, 8, 7, 6, 1, 4, 0, 2, 7, 5, 3, 8, 2, 7, 4, 6, 1, 5, 0, 8, 3, 2, 1, 6, 8, 4, 7, 3, 5, 0,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 2, 0, 4, 7, 6, 1, 8, 5, 3, 6, 1, 2, 0, 4, 7, 5, 8, 3, 2, 7, 8,
    0, 1, 6, 4, 3, 5, 2, 4, 0, 8, 3, 1, 7, 6, 5, 4, 2, 7, 0, 6, 1, 8, 5, 3, 2, 1, 0, 8, 5, 6,
    7, 4, 3, 2, 6, 4, 1, 7, 0, 5, 8, 3, 2, 7, 4, 0, 8, 6, 1, 5, 3, 2, 8, 7, 4, 1, 0, 3, 6, 5,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 2, 0, 8, 1, 3, 4, 6, 5, 7, 1, 2, 0, 6, 8, 5, 7, 3, 4, 2, 8, 7,
    1, 0, 3, 6, 5, 4, 8, 3, 2, 5, 1, 0, 4, 7, 6, 2, 0, 4, 8, 5, 1, 7, 6, 3, 2, 1, 0, 8, 5, 3,
    6, 4, 7, 2, 1, 6, 0, 8, 4, 5, 7, 3, 2, 7, 8, 4, 0, 6, 1, 5, 3, 2, 8, 3, 0, 7, 4, 1, 6, 5,
];
/// `rv30_loop_filt_lim[32]` — loop filter limits.
pub static RV30_LOOP_FILT_LIM: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5,
    5, 5,
];


// ============================================================================
// rv34data.h — slice-offset tables (used by ff_rv34_get_start_offset)
// ============================================================================

/// `rv34_mb_max_sizes[6]` — maximum macroblock count per slice-offset size.
static RV34_MB_MAX_SIZES: [u16; 6] = [0x2F, 0x62, 0x18B, 0x62F, 0x18BF, 0x23FF];
/// `rv34_mb_bits_sizes[6]` — bits needed to code the slice offset.
static RV34_MB_BITS_SIZES: [u8; 6] = [6, 7, 9, 11, 13, 14];

// ============================================================================
// rv34.h — SliceInfo / RV34DecContext
// ============================================================================

/// `SliceInfo` (rv34.h) — essential slice information.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SliceInfo {
    /// `int type` — slice type (intra, inter).  C field name `type`.
    pub type_: i32,
    /// `int quant` — quantizer used for this slice.
    pub quant: i32,
    /// `int vlc_set` — VLCs used for this slice.
    pub vlc_set: i32,
    /// `int start` — start macroblock of the slice.
    pub start: i32,
    /// `int end` — end macroblock of the slice.
    pub end: i32,
    /// `int width` — coded width.
    pub width: i32,
    /// `int height` — coded height.
    pub height: i32,
    /// `int pts` — frame timestamp.
    pub pts: i32,
}

/// `RV34DecContext` (rv34.h) — decoder context.
///
/// The field set mirrors the C struct; fields owned by the not-yet-ported
/// RV34 engine (`cur_vlcs`, `h`, `rdsp`, `tmp_b_block_*`) are omitted and
/// documented in the module header.  C pointers into owned allocations are
/// modelled as offsets (`intra_types`) or `Vec`s, per the crate convention.
pub struct RV34DecContext {
    /// `MpegEncContext s`.
    pub s: MpegEncContext,
    /// `int8_t *intra_types_hist` — old block types, used for prediction.
    pub intra_types_hist: Vec<i8>,
    /// `int8_t *intra_types` — offset into `intra_types_hist`
    /// (C: `intra_types_hist + intra_types_stride * 4`).
    pub intra_types: usize,
    /// `int intra_types_stride`.
    pub intra_types_stride: i32,
    /// `const uint8_t *luma_dc_quant_i`.
    pub luma_dc_quant_i: &'static [u8],
    /// `const uint8_t *luma_dc_quant_p`.
    pub luma_dc_quant_p: &'static [u8],
    /// `SliceInfo si` — current slice information.
    pub si: SliceInfo,
    /// `int mb_num_left` — number of MBs left in this video packet.
    pub mb_num_left: i32,
    /// `int mb_skip_run`.
    pub mb_skip_run: i32,
    /// `int *mb_type` — internal macroblock types.
    pub mb_type: Vec<i32>,
    /// `int block_type` — current block type.
    pub block_type: i32,
    /// `int luma_vlc` — which VLC set decodes luma blocks.
    pub luma_vlc: i32,
    /// `int chroma_vlc` — which VLC set decodes chroma blocks.
    pub chroma_vlc: i32,
    /// `int is16` — current block has 16x16-specific features.
    pub is16: i32,
    /// `int dmv[4][2]` — differential motion vectors.
    pub dmv: [[i32; 2]; 4],
    /// `int rv30` — indicates which RV variant is decoded (1 = RV30).
    pub rv30: i32,
    /// `int max_rpr`.
    pub max_rpr: i32,
    /// `int cur_pts`.
    pub cur_pts: i32,
    /// `int last_pts`.
    pub last_pts: i32,
    /// `int next_pts`.
    pub next_pts: i32,
    /// `int scaled_weight`.
    pub scaled_weight: i32,
    /// `int weight1` — B-frame distance fraction (0.14).
    pub weight1: i32,
    /// `int weight2` — B-frame distance fraction (0.14).
    pub weight2: i32,
    /// `int mv_weight1`.
    pub mv_weight1: i32,
    /// `int mv_weight2`.
    pub mv_weight2: i32,
    /// `int orig_width`.
    pub orig_width: i32,
    /// `int orig_height`.
    pub orig_height: i32,
    /// `uint16_t *cbp_luma` — CBP values for luma subblocks.
    pub cbp_luma: Vec<u16>,
    /// `uint8_t *cbp_chroma` — CBP values for chroma subblocks.
    pub cbp_chroma: Vec<u8>,
    /// `uint16_t *deblock_coefs` — deblock coefficients per macroblock.
    pub deblock_coefs: Vec<u16>,
    /// `DECLARE_ALIGNED_16(int16_t, block)[16]`.
    pub block: [i16; 16],
    /// `DECLARE_ALIGNED(8, uint32_t, avail_cache)[3*4]`.
    pub avail_cache: [u32; 12],
    /// `int (*parse_slice_header)(RV34DecContext*, GetBitContext*, SliceInfo*)`.
    pub parse_slice_header: Option<fn(&mut RV34DecContext, &mut GetBitContext, &mut SliceInfo) -> i32>,
    /// `int (*decode_mb_info)(RV34DecContext*)` — Rust signature takes the
    /// bit reader explicitly (see module docs).
    pub decode_mb_info: Option<fn(&mut RV34DecContext, &mut GetBitContext) -> i32>,
    /// `int (*decode_intra_types)(RV34DecContext*, GetBitContext*, int8_t*)`
    /// — Rust signature takes the history buffer plus the `dst` offset.
    pub decode_intra_types: Option<fn(&mut RV34DecContext, &mut GetBitContext, &mut [i8], usize) -> i32>,
    /// `void (*loop_filter)(RV34DecContext*, int row)`.
    pub loop_filter: Option<fn(&mut RV34DecContext, i32)>,
}

impl RV34DecContext {
    /// Zeroed context over a live `MpegEncContext` (the C `memset` of
    /// `avctx->priv_data` followed by field assignment).
    #[must_use]
    pub fn new(s: MpegEncContext) -> Self {
        Self {
            s,
            intra_types_hist: Vec::new(),
            intra_types: 0,
            intra_types_stride: 0,
            luma_dc_quant_i: &[],
            luma_dc_quant_p: &[],
            si: SliceInfo::default(),
            mb_num_left: 0,
            mb_skip_run: 0,
            mb_type: Vec::new(),
            block_type: 0,
            luma_vlc: 0,
            chroma_vlc: 0,
            is16: 0,
            dmv: [[0; 2]; 4],
            rv30: 0,
            max_rpr: 0,
            cur_pts: 0,
            last_pts: 0,
            next_pts: 0,
            scaled_weight: 0,
            weight1: 0,
            weight2: 0,
            mv_weight1: 0,
            mv_weight2: 0,
            orig_width: 0,
            orig_height: 0,
            cbp_luma: Vec::new(),
            cbp_chroma: Vec::new(),
            deblock_coefs: Vec::new(),
            block: [0; 16],
            avail_cache: [0; 12],
            parse_slice_header: None,
            decode_mb_info: None,
            decode_intra_types: None,
            loop_filter: None,
        }
    }
}

// ============================================================================
// rv34.c — ff_rv34_get_start_offset (ported here: rv30_parse_slice_header
// calls it; it is the only cross-file helper the RV30 layer needs)
// ============================================================================

/// `ff_rv34_get_start_offset` (rv34.c) — decode the starting slice
/// position.  `mb_size` is the macroblock count of the coded frame.
pub fn ff_rv34_get_start_offset(gb: &mut GetBitContext, mb_size: i32) -> i32 {
    let mut i = 5;
    for (k, &max_size) in RV34_MB_MAX_SIZES.iter().enumerate().take(5) {
        if i32::from(max_size) >= mb_size.wrapping_sub(1) {
            i = k;
            break;
        }
    }
    gb.get_bits(i32::from(RV34_MB_BITS_SIZES[i])) as i32
}

// ============================================================================
// rv30.c — slice header
// ============================================================================

/// `rv30_parse_slice_header` (rv30.c, static).
///
/// Parses the RV30 slice header into `si`.  Returns 0 on success, -1 on a
/// bitstream error, `AVERROR_INVALIDDATA` when `rpr > max_rpr`, or
/// `AVERROR(EINVAL)` when the resolution-change extradata is too small.
//
// `w`/`h` start at `s.width`/`s.height` exactly like the C locals; both
// are always overwritten below (the initialiser is dead upstream too).
// `mb_size`/`rpr` are late-bound like the C declarations.
#[allow(unused_assignments, clippy::needless_late_init)]
pub fn rv30_parse_slice_header(
    r: &mut RV34DecContext,
    gb: &mut GetBitContext,
    si: &mut SliceInfo,
) -> i32 {
    let avctx = r.s.avctx.borrow();
    let mut w = r.s.width;
    let mut h = r.s.height;
    let mb_size;
    let rpr;

    *si = SliceInfo::default();
    if gb.get_bits(3) != 0 {
        return -1;
    }
    si.type_ = gb.get_bits(2) as i32;
    if si.type_ == 1 {
        si.type_ = 0;
    }
    if gb.get_bits1() != 0 {
        return -1;
    }
    si.quant = gb.get_bits(5) as i32;
    gb.skip_bits1();
    si.pts = gb.get_bits(13) as i32;
    rpr = gb.get_bits(av_log2(r.max_rpr as u32) + 1);
    if rpr != 0 {
        if rpr > r.max_rpr as u32 {
            av_log(Some(&avctx.opts), AV_LOG_ERROR, "rpr too large\n");
            return AVERROR_INVALIDDATA;
        }

        if avctx.extradata_size < rpr as i32 * 2 + 8 {
            av_log(
                Some(&avctx.opts),
                AV_LOG_ERROR,
                &format!(
                    "Insufficient extradata - need at least {} bytes, got {}\n",
                    8 + rpr as i32 * 2,
                    avctx.extradata_size
                ),
            );
            return averror(22);
        }

        w = i32::from(avctx.extradata[6 + rpr as usize * 2]) << 2;
        h = i32::from(avctx.extradata[7 + rpr as usize * 2]) << 2;
    } else {
        w = r.orig_width;
        h = r.orig_height;
    }
    si.width = w;
    si.height = h;
    mb_size = ((w + 15) >> 4) * ((h + 15) >> 4);
    si.start = ff_rv34_get_start_offset(gb, mb_size);
    gb.skip_bits1();
    0
}

// ============================================================================
// rv30.c — 4x4 intra types
// ============================================================================

/// `rv30_decode_intra_types` (rv30.c, static).
///
/// Decodes a 4x4 intra-types array into `hist[dst_pos..dst_pos+16]` (C
/// passes a pointer into the middle of `intra_types_hist`; Rust passes the
/// buffer plus the byte offset of `dst`).  Returns 0 on success, -1 on an
/// incorrect prediction code or mode.
///
/// Panics if the history bytes are outside `-1..=8` (C would read the
/// context table out of bounds — undefined behaviour; the real RV34 caller
/// only produces in-range values).
pub fn rv30_decode_intra_types(
    r: &mut RV34DecContext,
    gb: &mut GetBitContext,
    hist: &mut [i8],
    dst_pos: usize,
) -> i32 {
    let stride = r.intra_types_stride as usize;
    let avctx = r.s.avctx.borrow();
    let mut dst = dst_pos;
    for _i in 0..4 {
        for _j in 0..2 {
            let code = get_interleaved_ue_golomb(gb) << 1;
            if code > 80u32 * 2 {
                av_log(
                    Some(&avctx.opts),
                    AV_LOG_ERROR,
                    "Incorrect intra prediction code\n",
                );
                return -1;
            }
            for k in 0..2u32 {
                let a = i32::from(hist[dst - stride]) + 1;
                let b = i32::from(hist[dst - 1]) + 1;
                let idx = a * 90 + b * 9 + i32::from(RV30_ITYPE_CODE[(code + k) as usize]);
                hist[dst] = RV30_ITYPE_FROM_CONTEXT[idx as usize] as i8;
                dst += 1;
                if hist[dst - 1] == 9 {
                    av_log(
                        Some(&avctx.opts),
                        AV_LOG_ERROR,
                        "Incorrect intra prediction mode\n",
                    );
                    return -1;
                }
            }
        }
        dst += stride - 4;
    }
    0
}

// ============================================================================
// rv30.c — macroblock information
// ============================================================================

/// `rv30_decode_mb_info` (rv30.c, static).
///
/// Decodes the macroblock type.  Returns the `RV34_MB_*` type, or -1 on an
/// incorrect code.  `pict_type` selects the P-frame or B-frame table.
pub fn rv30_decode_mb_info(r: &mut RV34DecContext, gb: &mut GetBitContext) -> i32 {
    const RV30_P_TYPES: [i32; 6] = [
        RV34_MB_SKIP,
        RV34_MB_P_16x16,
        RV34_MB_P_8x8,
        -1,
        RV34_MB_TYPE_INTRA,
        RV34_MB_TYPE_INTRA16x16,
    ];
    const RV30_B_TYPES: [i32; 6] = [
        RV34_MB_SKIP,
        RV34_MB_B_DIRECT,
        RV34_MB_B_FORWARD,
        RV34_MB_B_BACKWARD,
        RV34_MB_TYPE_INTRA,
        RV34_MB_TYPE_INTRA16x16,
    ];
    let avctx = r.s.avctx.borrow();
    let mut code = get_interleaved_ue_golomb(gb);

    if code > 11 {
        av_log(Some(&avctx.opts), AV_LOG_ERROR, "Incorrect MB type code\n");
        return -1;
    }
    if code > 5 {
        av_log(Some(&avctx.opts), AV_LOG_ERROR, "dquant needed\n");
        code -= 6;
    }
    if r.s.pict_type != picture_type::B {
        RV30_P_TYPES[code as usize]
    } else {
        RV30_B_TYPES[code as usize]
    }
}

// ============================================================================
// rv30.c — loop filters
// ============================================================================

/// `rv30_weak_loop_filter` (rv30.c, static inline).
///
/// Filters 4 samples along `step`, advancing by `stride`.  C walks a raw
/// pointer with negative offsets; Rust takes the whole buffer plus the byte
/// offset of `src[0]`.  `step`/`stride`/`lim` are the C `int` parameters
/// (call sites pass 1 or the plane linesize, and a limit from
/// [`RV30_LOOP_FILT_LIM`]).
pub fn rv30_weak_loop_filter(buf: &mut [u8], pos: usize, step: isize, stride: isize, lim: i32) {
    let mut p = pos as isize;
    for _ in 0..4 {
        let i_m2 = (p - 2 * step) as usize;
        let i_m1 = (p - step) as usize;
        let i_0 = p as usize;
        let i_p1 = (p + step) as usize;
        let mut diff = ((i32::from(buf[i_m2]) - i32::from(buf[i_p1]))
            - (i32::from(buf[i_m1]) - i32::from(buf[i_0])) * 4)
            >> 3;
        diff = av_clip(diff, -lim, lim);
        buf[i_m1] = FF_CROP_TAB[(i32::from(buf[i_m1]) + diff + MAX_NEG_CROP as i32) as usize];
        buf[i_0] = FF_CROP_TAB[(i32::from(buf[i_0]) - diff + MAX_NEG_CROP as i32) as usize];
        p += stride;
    }
}

/// `rv30_loop_filter` (rv30.c, static).
///
/// Deblocks one macroblock row: vertical edges first, then horizontal.
/// Requires `s->cur_pic.ptr` to be a live picture with `mb_type`,
/// `qscale_table` and the three planes allocated (the RV34 engine sets
/// this up before calling the filter).
///
/// Reproduces the upstream quirks exactly, including the horizontal-chroma
/// pass testing the **full** `cbp_chroma[mb_pos]` byte (not the nibble)
/// for the first branch.
//
// `mb_pos` is a manual loop counter exactly like the C
// `for(mb_x = 0; mb_x < s->mb_width; mb_x++, mb_pos++)`.
#[allow(clippy::explicit_counter_loop)]
pub fn rv30_loop_filter(r: &mut RV34DecContext, row: i32) {
    let mb_stride = r.s.mb_stride;
    let mb_width = r.s.mb_width;
    let mb_height = r.s.mb_height;
    let linesize = r.s.linesize;
    let uvlinesize = r.s.uvlinesize;
    let n = (mb_stride * mb_height).max(0) as usize;
    let pic: PicRef = r
        .s
        .cur_pic
        .ptr
        .as_ref()
        .expect("rv30_loop_filter: cur_pic.ptr must be set")
        .clone();
    // Snapshot the per-MB tables (C reads them through cur_pic pointers;
    // the crate stores them in the RefCell-owned MPVPicture).
    let (mb_types, qscales) = {
        let p = pic.borrow();
        (
            p.mb_type_base[p.mb_type..p.mb_type + n].to_vec(),
            p.qscale_table_base[p.qscale_table..p.qscale_table + n].to_vec(),
        )
    };

    // First pass: intra / separate-DC MBs force full deblock coefficients
    // and full chroma CBP (C: the loop over mb_x at the top of the function).
    let mut mb_pos = row * mb_stride;
    for _mb_x in 0..mb_width {
        let mbtype = mb_types[mb_pos as usize];
        if is_intra(mbtype) || is_separate_dc(mbtype) {
            r.deblock_coefs[mb_pos as usize] = 0xFFFF;
        }
        if is_intra(mbtype) {
            r.cbp_chroma[mb_pos as usize] = 0xFF;
        }
        mb_pos += 1;
    }

    // The filtering passes only read the tables and write the planes.
    let deblock = &r.deblock_coefs;
    let cbp = &r.cbp_chroma;
    let mut p = pic.borrow_mut();
    let (yp, up, vp) = frame_planes_mut(&mut p.f);

    // ---- vertical edges (all MBs, then chroma) ----
    let mut mb_pos = row * mb_stride;
    for mb_x in 0..mb_width {
        let cur_lim = i32::from(RV30_LOOP_FILT_LIM[qscales[mb_pos as usize] as u8 as usize]);
        let mut left_lim = 0;
        if mb_x != 0 {
            left_lim = i32::from(RV30_LOOP_FILT_LIM[qscales[(mb_pos - 1) as usize] as u8 as usize]);
        }
        let dcur = u32::from(deblock[mb_pos as usize]);
        let dleft = if mb_x != 0 {
            u32::from(deblock[(mb_pos - 1) as usize])
        } else {
            0
        };
        let mb_x_isz = mb_x as isize;
        let row_isz = row as isize;
        for j in (0..16i32).step_by(4) {
            let j_isz = j as isize;
            let mut y = (mb_x_isz * 16 + (row_isz * 16 + j_isz) * linesize) as usize
                + usize::from(mb_x == 0) * 4;
            let mut i = isize::from(mb_x == 0);
            while i < 4 {
                let ij = i + j_isz;
                let mut loc_lim = 0;
                if dcur & (1u32 << ij) != 0 {
                    loc_lim = cur_lim;
                } else if i == 0 && dleft & (1u32 << (ij + 3)) != 0 {
                    loc_lim = left_lim;
                } else if i != 0 && dcur & (1u32 << (ij - 1)) != 0 {
                    loc_lim = cur_lim;
                }
                if loc_lim != 0 {
                    rv30_weak_loop_filter(yp, y, 1, linesize, loc_lim);
                }
                i += 1;
                y += 4;
            }
        }
        for k in 0..2 {
            let cur_cbp = u32::from(cbp[mb_pos as usize] >> (k * 4)) & 0xF;
            let mut left_cbp = 0;
            if mb_x != 0 {
                left_cbp = u32::from(cbp[(mb_pos - 1) as usize] >> (k * 4)) & 0xF;
            }
            for j in (0..8i32).step_by(4) {
                let j_isz = j as isize;
                let plane = if k == 0 { &mut *up } else { &mut *vp };
                let mut c = (mb_x_isz * 8 + (row_isz * 8 + j_isz) * uvlinesize) as usize
                    + usize::from(mb_x == 0) * 4;
                let mut i = isize::from(mb_x == 0);
                while i < 2 {
                    let ij = i + (j_isz >> 1);
                    let mut loc_lim = 0;
                    if cur_cbp & (1u32 << ij) != 0 {
                        loc_lim = cur_lim;
                    } else if i == 0 && left_cbp & (1u32 << (ij + 1)) != 0 {
                        loc_lim = left_lim;
                    } else if i != 0 && cur_cbp & (1u32 << (ij - 1)) != 0 {
                        loc_lim = cur_lim;
                    }
                    if loc_lim != 0 {
                        rv30_weak_loop_filter(plane, c, 1, uvlinesize, loc_lim);
                    }
                    i += 1;
                    c += 4;
                }
            }
        }
        mb_pos += 1;
    }

    // ---- horizontal edges ----
    let mut mb_pos = row * mb_stride;
    for mb_x in 0..mb_width {
        let cur_lim = i32::from(RV30_LOOP_FILT_LIM[qscales[mb_pos as usize] as u8 as usize]);
        let mut top_lim = 0;
        if row != 0 {
            top_lim = i32::from(RV30_LOOP_FILT_LIM[qscales[(mb_pos - mb_stride) as usize] as u8 as usize]);
        }
        let dcur = u32::from(deblock[mb_pos as usize]);
        let dtop = if row != 0 {
            u32::from(deblock[(mb_pos - mb_stride) as usize])
        } else {
            0
        };
        let mb_x_isz = mb_x as isize;
        let row_isz = row as isize;
        let j_start = 4 * isize::from(row == 0);
        for j in (j_start..16).step_by(4) {
            let mut y = (mb_x_isz * 16 + (row_isz * 16 + j) * linesize) as usize;
            for i in 0..4 {
                let ij = i as isize + j;
                let mut loc_lim = 0;
                if dcur & (1u32 << ij) != 0 {
                    loc_lim = cur_lim;
                } else if j == 0 && dtop & (1u32 << (ij + 12)) != 0 {
                    loc_lim = top_lim;
                } else if j != 0 && dcur & (1u32 << (ij - 4)) != 0 {
                    loc_lim = cur_lim;
                }
                if loc_lim != 0 {
                    rv30_weak_loop_filter(yp, y, linesize, 1, loc_lim);
                }
                y += 4;
            }
        }
        for k in 0..2 {
            let cur_cbp = u32::from(cbp[mb_pos as usize] >> (k * 4)) & 0xF;
            let mut top_cbp = 0;
            if row != 0 {
                top_cbp = u32::from(cbp[(mb_pos - mb_stride) as usize] >> (k * 4)) & 0xF;
            }
            let full_cbp = u32::from(cbp[mb_pos as usize]);
            for j in (j_start..8).step_by(4) {
                let plane = if k == 0 { &mut *up } else { &mut *vp };
                let mut c = (mb_x_isz * 8 + (row_isz * 8 + j) * uvlinesize) as usize;
                for i in 0..2 {
                    let ij = i as isize + (j >> 1);
                    let mut loc_lim = 0;
                    // Upstream tests the FULL cbp_chroma byte here (not the
                    // nibble) — reproduced verbatim.
                    if full_cbp & (1u32 << ij) != 0 {
                        loc_lim = cur_lim;
                    } else if j == 0 && top_cbp & (1u32 << (ij + 2)) != 0 {
                        loc_lim = top_lim;
                    } else if j != 0 && cur_cbp & (1u32 << (ij - 2)) != 0 {
                        loc_lim = cur_lim;
                    }
                    if loc_lim != 0 {
                        rv30_weak_loop_filter(plane, c, uvlinesize, 1, loc_lim);
                    }
                    c += 4;
                }
            }
        }
        mb_pos += 1;
    }
}

/// Safe-Rust plane access (local copy of the private `frame_planes_mut`
/// helper in `mpegvideo_dec.rs`).
///
/// Returns the three plane slices, each starting at its `data_offset` (the
/// visible origin, i.e. C `cur_pic.data[i]`).  Supports both the
/// per-plane-buffer layout (`buf[i]`) and the single-allocation layout
/// (`buf[0]`).  Missing planes yield empty slices.
fn frame_planes_mut(f: &mut AVFrame) -> (&mut [u8], &mut [u8], &mut [u8]) {
    if f.buf[1].is_some() || f.buf[2].is_some() {
        // Per-plane buffers: slice each at its data_offset.
        let AVFrame {
            buf, data_offset, ..
        } = f;
        let d0 = data_offset[0];
        let d1 = data_offset[1];
        let d2 = data_offset[2];
        // Disjoint element borrows via split_at_mut.
        let (head, rest) = buf.split_at_mut(1);
        let (h1, rest) = rest.split_at_mut(1);
        let b0 = &mut head[0];
        let b1 = &mut h1[0];
        let b2 = &mut rest[0];
        let p0 = b0.as_mut().map(|b| {
            let d = b.make_mut();
            let o = d0.min(d.len());
            &mut d[o..]
        });
        let p1 = b1.as_mut().map(|b| {
            let d = b.make_mut();
            let o = d1.min(d.len());
            &mut d[o..]
        });
        let p2 = b2.as_mut().map(|b| {
            let d = b.make_mut();
            let o = d2.min(d.len());
            &mut d[o..]
        });
        return (
            p0.unwrap_or(&mut []),
            p1.unwrap_or(&mut []),
            p2.unwrap_or(&mut []),
        );
    }
    // Single-allocation layout: split at the data_offsets.
    let d0o = f.data_offset[0];
    let d1o = f.data_offset[1];
    let d2o = f.data_offset[2];
    let pe1 = f.plane_exists(1);
    let pe2 = f.plane_exists(2);
    let Some(buf) = f.buf[0].as_mut() else {
        return (&mut [], &mut [], &mut []);
    };
    let data = buf.make_mut();
    let len = data.len();
    let d0 = d0o.min(len);
    let d1 = if pe1 { d1o.min(len) } else { len }.max(d0);
    let d2 = if pe2 { d2o.min(len) } else { len }.max(d1);
    let (a, rest) = data.split_at_mut(d1);
    let (b, c) = rest.split_at_mut(d2 - d1);
    (&mut a[d0..], b, c)
}

// ============================================================================
// rv30.c — init
// ============================================================================

/// `rv30_decode_init` (rv30.c, static).
///
/// RV30-specific initialisation.  `avctx` is the C `AVCodecContext *`
/// (whose `priv_data` is `r`); the Rust port passes the context explicitly.
///
/// **Documented limit:** the C body calls `ff_rv34_decode_init(avctx)`
/// (shared RV34 engine: MpegEncContext/VLC/H264Pred setup) and
/// `ff_rv30dsp_init(&r->rdsp)` (motion-compensation DSP).  Both live in
/// the not-yet-ported `rv34` / `rv34dsp` modules and are no-ops here; the
/// RV30-specific state (`orig_width/height`, `rv30`, `max_rpr`, the
/// function pointers and the DC-quantizer tables) is fully initialised.
///
/// Returns 0 on success, `AVERROR(EINVAL)` when `extradata_size < 2`.
pub fn rv30_decode_init(r: &mut RV34DecContext, avctx: &AVCodecContext) -> i32 {
    r.orig_width = avctx.coded_width;
    r.orig_height = avctx.coded_height;

    if avctx.extradata_size < 2 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "Extradata is too small.\n",
        );
        return averror(22);
    }
    r.rv30 = 1;
    // ff_rv34_decode_init(avctx) — shared RV34 engine, not yet ported.

    r.max_rpr = i32::from(avctx.extradata[1] & 7);
    if avctx.extradata_size < 2 * r.max_rpr + 8 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_WARNING,
            &format!(
                "Insufficient extradata - need at least {} bytes, got {}\n",
                2 * r.max_rpr + 8,
                avctx.extradata_size
            ),
        );
    }

    r.parse_slice_header = Some(rv30_parse_slice_header);
    r.decode_intra_types = Some(rv30_decode_intra_types);
    r.decode_mb_info = Some(rv30_decode_mb_info);
    r.loop_filter = Some(rv30_loop_filter);
    r.luma_dc_quant_i = &RV30_LUMA_DC_QUANT;
    r.luma_dc_quant_p = &RV30_LUMA_DC_QUANT;
    // ff_rv30dsp_init(&r.rdsp) — RV30 DSP, not yet ported.
    0
}

// ============================================================================
// ff_rv30_decoder — the decoder struct
// ============================================================================

/// RealVideo 3.0 decoder (`ff_rv30_decoder`).
///
/// `open()` runs the full RV30 initialisation ([`rv30_decode_init`]).
/// Frame decoding requires the shared RV34 engine (`rv34.c`), which is not
/// yet ported; [`Decoder::send_packet`] therefore returns
/// `AVERROR_PATCHWELCOME` until it lands (documented limit, see module
/// header).
pub struct Rv30Decoder {
    ctx: Option<RV34DecContext>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Rv30Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Rv30Decoder {
    /// `AV_CODEC_ID_RV30` decoder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: None,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// The initialised context (after a successful [`Decoder::open`]).
    #[must_use]
    pub fn context(&self) -> Option<&RV34DecContext> {
        self.ctx.as_ref()
    }
}

impl Decoder for Rv30Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        avctx.codec_id = AV_CODEC_ID_RV30;
        avctx.coded_width = par.width;
        avctx.coded_height = par.height;
        avctx.extradata.clone_from(&par.extradata);
        avctx.extradata_size = par.extradata.len() as i32;
        let avctx_rc = Rc::new(RefCell::new(avctx));
        let s = MpegEncContext::new(avctx_rc);
        let mut ctx = RV34DecContext::new(s);
        let avctx_rc = ctx.s.avctx.clone();
        let avctx_ref = avctx_rc.borrow();
        let ret = rv30_decode_init(&mut ctx, &avctx_ref);
        if ret < 0 {
            return Err(ret);
        }
        self.ctx = Some(ctx);
        self.opened = true;
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(_pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                // Full RV30 frame decode needs the shared RV34 macroblock
                // engine (rv34.c), not yet ported.  See the module docs.
                Err(rustmpeg_util::error::AVERROR_PATCHWELCOME)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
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
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RV30
    }

    fn name(&self) -> &'static str {
        "rv30"
    }
}

// ============================================================================
// Unit tests — hand-computed golden vectors (independent of the C oracle)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_util::AVBuffer;

    /// Build a minimal AVCodecContext with the given extradata.
    fn avctx_with(extradata: &[u8], w: i32, h: i32) -> AVCodecContext {
        let mut a = avcodec_alloc_context3(None);
        a.codec_type = AVMEDIA_TYPE_VIDEO;
        a.codec_id = AV_CODEC_ID_RV30;
        a.coded_width = w;
        a.coded_height = h;
        a.extradata = extradata.to_vec();
        a.extradata_size = extradata.len() as i32;
        a
    }

    /// Build a context whose `s.avctx` is a live AVCodecContext.
    fn ctx_with(extradata: &[u8], w: i32, h: i32) -> (RV34DecContext, AVCodecContext) {
        let a = avctx_with(extradata, w, h);
        let rc = Rc::new(RefCell::new(avctx_with(extradata, w, h)));
        let s = MpegEncContext::new(rc);
        (RV34DecContext::new(s), a)
    }

    fn bits(bytes: &[u8]) -> GetBitContext<'_> {
        GetBitContext::init_get_bits(bytes)
    }

    /// BE bit writer helper for hand-crafted headers.
    struct BitWriter {
        bytes: Vec<u8>,
        bp: u32,
    }

    impl BitWriter {
        fn new(nbytes: usize) -> Self {
            Self {
                bytes: vec![0u8; nbytes],
                bp: 0,
            }
        }

        fn w(&mut self, v: u32, n: u32) {
            for i in 0..n {
                let b = (v >> (n - 1 - i)) & 1;
                if b != 0 {
                    self.bytes[(self.bp >> 3) as usize] |= 0x80 >> (self.bp & 7);
                }
                self.bp += 1;
            }
        }
    }

    #[test]
    fn tables_match_rv30data_h() {
        assert_eq!(RV30_LUMA_DC_QUANT.len(), 32);
        assert_eq!(RV30_LUMA_DC_QUANT[0], 0);
        assert_eq!(RV30_LUMA_DC_QUANT[22], 22);
        assert_eq!(RV30_LUMA_DC_QUANT[23], 22);
        assert_eq!(RV30_LUMA_DC_QUANT[31], 25);
        assert_eq!(RV30_ITYPE_CODE.len(), 162);
        assert_eq!(&RV30_ITYPE_CODE[..6], &[0, 0, 0, 1, 1, 0]);
        assert_eq!(&RV30_ITYPE_CODE[156..], &[8, 7, 7, 8, 8, 8]);
        assert_eq!(RV30_ITYPE_FROM_CONTEXT.len(), 900);
        assert_eq!(&RV30_ITYPE_FROM_CONTEXT[..9], &[0, 9, 9, 9, 9, 9, 9, 9, 9]);
        assert_eq!(
            &RV30_ITYPE_FROM_CONTEXT[90..99],
            &[0, 1, 9, 9, 9, 9, 9, 9, 9]
        );
        assert_eq!(
            &RV30_ITYPE_FROM_CONTEXT[99..108],
            &[0, 2, 1, 6, 4, 8, 5, 7, 3]
        );
        assert_eq!(RV30_LOOP_FILT_LIM.len(), 32);
        assert_eq!(&RV30_LOOP_FILT_LIM[..11], &[0; 11]);
        assert_eq!(&RV30_LOOP_FILT_LIM[11..16], &[1; 5]);
        assert_eq!(&RV30_LOOP_FILT_LIM[29..], &[5, 5, 5]);
    }

    #[test]
    fn mb_type_constants() {
        assert_eq!(MB_TYPE_SEPARATE_DC, 0x0100_0000);
        assert!(is_separate_dc(MB_TYPE_SEPARATE_DC));
        assert!(!is_separate_dc(0xFFFF));
        assert_eq!(RV34_MB_TYPES, 12);
        assert_eq!(RV34_MB_TYPE_INTRA, 0);
        assert_eq!(RV34_MB_SKIP, 6);
    }

    #[test]
    fn get_start_offset_bit_widths() {
        // rv34_mb_max_sizes = {0x2F,0x62,0x18B,0x62F,0x18BF,0x23FF},
        // rv34_mb_bits_sizes = {6,7,9,11,13,14}.  The C loop breaks at the
        // first i with max_sizes[i] >= mb_size-1, so the boundaries are
        // mb_size <= 48 / 99 / 396 / 1584 / 6400 (verified against the
        // compiled-C oracle transcript).
        let cases: &[(i32, i32, i32)] = &[
            (1, 6, 63),
            (2, 6, 63),
            (47, 6, 63),
            (48, 6, 63),
            (49, 7, 127),
            (98, 7, 127),
            (99, 7, 127),
            (100, 9, 511),
            (395, 9, 511),
            (396, 9, 511),
            (397, 11, 2047),
            (1583, 11, 2047),
            (1584, 11, 2047),
            (1585, 13, 8191),
            (6336, 13, 8191),
            (6337, 14, 16383),
            (6399, 14, 16383),
            (6400, 14, 16383),
            (6401, 14, 16383),
            (9215, 14, 16383),
            (9216, 14, 16383),
            (100000, 14, 16383),
        ];
        for &(mb_size, bits_n, want) in cases {
            let buf = [0xFFu8; 4];
            let mut gb = bits(&buf);
            let v = ff_rv34_get_start_offset(&mut gb, mb_size);
            assert_eq!(v, want, "mb_size={mb_size}");
            assert_eq!(gb.get_bits_count(), bits_n, "mb_size={mb_size}");
        }
        // mb_size = 0 -> mb_size-1 = -1 -> first entry matches.
        let buf = [0xFFu8; 4];
        let mut gb = bits(&buf);
        assert_eq!(ff_rv34_get_start_offset(&mut gb, 0), 63);
        assert_eq!(gb.get_bits_count(), 6);
    }

    #[test]
    fn weak_loop_filter_hand_computed() {
        // step=1, stride=1, lim=1: one call filters 4 consecutive samples
        // (the C loop runs 4 iterations, advancing src by stride each).
        // buf[4..12] = [10,20,30,40,50,60,70,80], pos=6.
        // iter0 p=6: diff=((10-40)-(20-30)*4)>>3=1 -> buf[5]=21 buf[6]=29
        // iter1 p=7: diff=((21-50)-(29-40)*4)>>3=1 -> buf[6]=30 buf[7]=39
        // iter2 p=8: diff=((30-60)-(39-50)*4)>>3=1 -> buf[7]=40 buf[8]=49
        // iter3 p=9: diff=((40-70)-(49-60)*4)>>3=1 -> buf[8]=50 buf[9]=59
        let mut buf = [0u8; 16];
        buf[4..12].copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        rv30_weak_loop_filter(&mut buf, 6, 1, 1, 1);
        assert_eq!(&buf[4..12], &[10, 21, 30, 40, 50, 59, 70, 80]);
    }

    #[test]
    fn weak_loop_filter_clip_and_crop() {
        // lim=0 -> no change.
        let mut buf = [0u8; 16];
        buf[4..12].copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        let orig = buf;
        rv30_weak_loop_filter(&mut buf, 6, 1, 1, 0);
        assert_eq!(buf, orig);
        // huge diffs clip to lim=5; all 4 iterations run.
        let mut buf = [0u8; 16];
        buf[4..12].copy_from_slice(&[0, 0, 255, 255, 0, 0, 0, 0]);
        rv30_weak_loop_filter(&mut buf, 6, 1, 1, 5);
        // iter0 p=6: diff=95->5 -> buf[5]=5 buf[6]=250
        // iter1 p=7: diff=((5-0)-(250-255)*4)>>3=3 -> buf[6]=253 buf[7]=252
        // iter2 p=8: diff=((253-0)-(252-0)*4)>>3=-95->-5 -> buf[7]=247 buf[8]=5
        // iter3 p=9: diff=((247-0)-(5-0)*4)>>3=28->5 -> buf[8]=10 buf[9]=0
        assert_eq!(&buf[4..12], &[0, 5, 253, 247, 10, 0, 0, 0]);
    }

    #[test]
    fn weak_loop_filter_vertical_stride() {
        // step=stride=4: the 4 iterations touch indices
        // {p-8,p-4,p,p+4} for p in {20,24,28,32} = {12,16,20,24,28,32,36}.
        let mut buf = [0u8; 64];
        for (i, v) in buf.iter_mut().enumerate() {
            *v = (i * 3) as u8;
        }
        let orig = buf;
        rv30_weak_loop_filter(&mut buf, 20, 4, 4, 2);
        let touched = [12usize, 16, 20, 24, 28, 32, 36];
        for i in 0..64 {
            if !touched.contains(&i) {
                assert_eq!(buf[i], orig[i], "i={i}");
            }
        }
        // and the touched ones did change (diff != 0 for this ramp).
        assert!(touched.iter().any(|&i| buf[i] != orig[i]));
    }

    #[test]
    fn parse_slice_header_basic() {
        // Hand-crafted header: 3 zero bits, type=2, guard 0, quant=10,
        // skip 0, pts=100, rpr=0 (max_rpr=0 -> 1 bit), 6 start bits, guard.
        // A 16x16 frame has mb_size=1 -> 6-bit start offset.
        let mut bw = BitWriter::new(16);
        bw.w(0, 3);
        bw.w(2, 2);
        bw.w(0, 1);
        bw.w(10, 5);
        bw.w(0, 1);
        bw.w(100, 13);
        bw.w(0, 1); // rpr = 0 (max_rpr = 0)
        bw.w(7, 6); // start offset (6 bits for mb_size <= 48)
        bw.w(0, 1);
        let mut gb = bits(&bw.bytes);
        let (mut r, _a) = ctx_with(&[], 16, 16);
        r.max_rpr = 0;
        r.orig_width = 16;
        r.orig_height = 16;
        let mut si = SliceInfo::default();
        let ret = rv30_parse_slice_header(&mut r, &mut gb, &mut si);
        assert_eq!(ret, 0);
        assert_eq!(si.type_, 2);
        assert_eq!(si.quant, 10);
        assert_eq!(si.pts, 100);
        assert_eq!(si.width, 16);
        assert_eq!(si.height, 16);
        assert_eq!(si.start, 7);
        assert_eq!(gb.get_bits_count(), 3 + 2 + 1 + 5 + 1 + 13 + 1 + 6 + 1);
    }

    #[test]
    fn parse_slice_header_errors() {
        let (mut r, _a) = ctx_with(&[], 320, 240);
        r.max_rpr = 0;
        r.orig_width = 320;
        r.orig_height = 240;
        // first 3 bits nonzero -> -1
        let mut gb = bits(&[0x80u8, 0, 0, 0]);
        let mut si = SliceInfo::default();
        assert_eq!(rv30_parse_slice_header(&mut r, &mut gb, &mut si), -1);
        // type=1 maps to 0; guard bit set -> -1
        let mut bw = BitWriter::new(8);
        bw.w(0, 3);
        bw.w(1, 2); // type = 1 -> maps to 0
        bw.w(1, 1); // guard bit set -> -1
        let mut gb = bits(&bw.bytes);
        assert_eq!(rv30_parse_slice_header(&mut r, &mut gb, &mut si), -1);
    }

    #[test]
    fn parse_slice_header_rpr_errors() {
        // rpr > max_rpr -> AVERROR_INVALIDDATA.  max_rpr=2 -> 2-bit rpr
        // field; rpr=3 (binary 11) exceeds it.
        let extra = [0u8; 64];
        let (mut r, _a) = ctx_with(&extra, 320, 240);
        r.max_rpr = 2;
        r.orig_width = 320;
        r.orig_height = 240;
        let mut bw = BitWriter::new(16);
        bw.w(0, 3);
        bw.w(0, 2);
        bw.w(0, 1);
        bw.w(0, 5);
        bw.w(0, 1);
        bw.w(0, 13);
        bw.w(3, 2); // rpr = 3 > max_rpr = 2
        let mut gb = bits(&bw.bytes);
        let mut si = SliceInfo::default();
        assert_eq!(
            rv30_parse_slice_header(&mut r, &mut gb, &mut si),
            AVERROR_INVALIDDATA
        );
        // rpr <= max_rpr but extradata short -> AVERROR(EINVAL) = -22.
        // max_rpr=7 -> 3-bit rpr field; rpr=7 needs 2*7+8 = 22 bytes.
        let (mut r2, _a2) = ctx_with(&extra[..8], 320, 240);
        r2.max_rpr = 7;
        r2.orig_width = 320;
        r2.orig_height = 240;
        let mut bw = BitWriter::new(16);
        bw.w(0, 3);
        bw.w(0, 2);
        bw.w(0, 1);
        bw.w(0, 5);
        bw.w(0, 1);
        bw.w(0, 13);
        bw.w(7, 3); // rpr = 7, extradata_size = 8 < 22
        let mut gb = bits(&bw.bytes);
        assert_eq!(rv30_parse_slice_header(&mut r2, &mut gb, &mut si), -22);
    }

    #[test]
    fn parse_slice_header_rpr_resolution() {
        // rpr=1 with extradata: w = extra[8]<<2, h = extra[9]<<2.
        let mut extra = [0u8; 64];
        extra[8] = 20;
        extra[9] = 15;
        let (mut r, _a) = ctx_with(&extra, 320, 240);
        r.max_rpr = 7;
        r.orig_width = 320;
        r.orig_height = 240;
        let mut bw = BitWriter::new(16);
        bw.w(0, 3);
        bw.w(0, 2);
        bw.w(0, 1);
        bw.w(0, 5);
        bw.w(0, 1);
        bw.w(0, 13);
        bw.w(1, 3); // rpr = 1 (3-bit field, max_rpr=7)
        let mut gb = bits(&bw.bytes);
        let mut si = SliceInfo::default();
        assert_eq!(rv30_parse_slice_header(&mut r, &mut gb, &mut si), 0);
        assert_eq!(si.width, 20 << 2);
        assert_eq!(si.height, 15 << 2);
    }

    #[test]
    fn decode_mb_info_tables() {
        // Interleaved-ue-golomb bit patterns (Dirac code, NOT standard ue;
        // verified by simulating the C table machine):
        //   code 0="1", 1="001", 2="011", 3="00001", 4="00011",
        //   5="01001", 6="01011", 11="0100001", 12="0100011".
        // P table: [SKIP,P_16x16,P_8x8,-1,INTRA,INTRA16x16]
        // B table: [SKIP,B_DIRECT,B_FORWARD,B_BACKWARD,INTRA,INTRA16x16]
        let (mut r, _a) = ctx_with(&[], 16, 16);
        let cases: &[(u8, i32, i32)] = &[
            (0x80, RV34_MB_SKIP, RV34_MB_SKIP),           // code 0
            (0x20, RV34_MB_P_16x16, RV34_MB_B_DIRECT),    // code 1
            (0x60, RV34_MB_P_8x8, RV34_MB_B_FORWARD),     // code 2
            (0x08, -1, RV34_MB_B_BACKWARD),               // code 3
            (0x18, RV34_MB_TYPE_INTRA, RV34_MB_TYPE_INTRA), // code 4
            (0x48, RV34_MB_TYPE_INTRA16x16, RV34_MB_TYPE_INTRA16x16), // code 5
            (0x58, RV34_MB_SKIP, RV34_MB_SKIP),           // code 6 -> dquant -> 0
            (0x42, RV34_MB_TYPE_INTRA16x16, RV34_MB_TYPE_INTRA16x16), // code 11 -> 5
            (0x46, -1, -1),                               // code 12 -> error
        ];
        for &(byte, want_p, want_b) in cases {
            let arr = [byte];
            r.s.pict_type = picture_type::P;
            let mut gb = bits(&arr);
            assert_eq!(
                rv30_decode_mb_info(&mut r, &mut gb),
                want_p,
                "byte={byte:02x} P"
            );
            r.s.pict_type = picture_type::B;
            let mut gb = bits(&arr);
            assert_eq!(
                rv30_decode_mb_info(&mut r, &mut gb),
                want_b,
                "byte={byte:02x} B"
            );
        }
        // I-frame (pict_type != B) uses the P table.
        r.s.pict_type = picture_type::I;
        let mut gb = bits(&[0x20u8]);
        assert_eq!(rv30_decode_mb_info(&mut r, &mut gb), RV34_MB_P_16x16);
    }

    #[test]
    fn decode_intra_types_all_unavailable() {
        // History all -1 (neighbours unavailable): A=B=0.
        // code 0 (ue=0 -> "1"): rv30_itype_code[0..2] = 0,0
        //   idx = 0*90+0*9+0 = 0 -> table[0] = 0
        // 8 ue(0) codes (4 rows x 2) -> all zeros.
        let (mut r, _a) = ctx_with(&[], 16, 16);
        r.intra_types_stride = 8;
        let mut hist = vec![-1i8; 64];
        let mut gb = bits(&[0xFFu8, 0xFFu8, 0xFFu8, 0xFFu8]);
        let ret = rv30_decode_intra_types(&mut r, &mut gb, &mut hist, 8 * 4 + 4);
        assert_eq!(ret, 0);
        assert_eq!(gb.get_bits_count(), 8);
        for i in 0..16 {
            let row = i / 4;
            let col = i % 4;
            assert_eq!(hist[36 + row * 8 + col], 0, "i={i}");
        }
    }

    #[test]
    fn decode_intra_types_context_driven() {
        // stride=8, dst_pos=36. History all 0 except hist[28]=1 (above the
        // first cell -> A=2) and hist[35]=1 (left of the first cell -> B=2).
        // ue(0) codes (8 x '1' bit); code 0 -> itype_code[0]=0, so the first
        // cell is rv30_itype_from_context[2*90 + 2*9 + 0] = 1.  The full
        // 4x4 output is all 1s (verified against the C oracle, dit c=70).
        let (mut r, _a) = ctx_with(&[], 16, 16);
        r.intra_types_stride = 8;
        let mut hist = vec![0i8; 64];
        hist[28] = 1;
        hist[35] = 1;
        let mut gb = bits(&[0xFFu8, 0xFFu8, 0xFFu8, 0xFFu8]);
        let ret = rv30_decode_intra_types(&mut r, &mut gb, &mut hist, 36);
        assert_eq!(ret, 0);
        let want = RV30_ITYPE_FROM_CONTEXT[2 * 90 + 2 * 9] as i8;
        assert_eq!(hist[36], want);
        let out: Vec<i8> = (0..16)
            .map(|i| hist[36 + (i / 4) * 8 + (i % 4)])
            .collect();
        assert_eq!(out, vec![1i8; 16]);
    }

    #[test]
    fn decode_intra_types_bad_code() {
        // All-zero input: the interleaved-ue slow path accumulates 4 bits
        // per 8-bit group, so the first code is huge (> 80) -> -1.
        let (mut r, _a) = ctx_with(&[], 16, 16);
        r.intra_types_stride = 8;
        let mut hist = vec![-1i8; 64];
        let mut gb = bits(&[0x00u8; 8]);
        let ret = rv30_decode_intra_types(&mut r, &mut gb, &mut hist, 36);
        assert_eq!(ret, -1);
    }

    #[test]
    fn decode_init_extradata() {
        // too small -> -22
        let (mut r, a) = ctx_with(&[0u8], 320, 240);
        assert_eq!(rv30_decode_init(&mut r, &a), -22);
        assert_eq!(r.orig_width, 320);
        // valid: max_rpr = extradata[1] & 7
        let extra = [0x00u8, 0x05, 0x11, 0x22];
        let (mut r, a) = ctx_with(&extra, 320, 240);
        assert_eq!(rv30_decode_init(&mut r, &a), 0);
        assert_eq!(r.rv30, 1);
        assert_eq!(r.max_rpr, 5);
        assert_eq!(r.orig_width, 320);
        assert_eq!(r.orig_height, 240);
        assert!(r.parse_slice_header.is_some());
        assert!(r.decode_intra_types.is_some());
        assert!(r.decode_mb_info.is_some());
        assert!(r.loop_filter.is_some());
        assert!(std::ptr::eq(r.luma_dc_quant_i, &RV30_LUMA_DC_QUANT[..]));
        assert!(std::ptr::eq(r.luma_dc_quant_p, &RV30_LUMA_DC_QUANT[..]));
        // warning path: extradata too small for max_rpr (no error)
        let extra = [0x00u8, 0x07];
        let (mut r, a) = ctx_with(&extra, 320, 240);
        assert_eq!(rv30_decode_init(&mut r, &a), 0);
        assert_eq!(r.max_rpr, 7);
    }

    #[test]
    fn decoder_open_and_flush() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RV30);
        par.width = 320;
        par.height = 240;
        par.extradata = vec![0x00, 0x00];
        let mut d = Rv30Decoder::new();
        assert_eq!(d.name(), "rv30");
        assert_eq!(d.codec_id(), AV_CODEC_ID_RV30);
        d.open(&par).unwrap();
        let ctx = d.context().unwrap();
        assert_eq!(ctx.rv30, 1);
        assert_eq!(ctx.orig_width, 320);
        assert_eq!(ctx.max_rpr, 0);
        // send_packet -> PATCHWELCOME (RV34 engine not ported)
        let pkt = AVPacket::new(&[0u8; 16]);
        assert_eq!(
            d.send_packet(Some(&pkt)).unwrap_err(),
            rustmpeg_util::error::AVERROR_PATCHWELCOME
        );
        // flush semantics
        d.send_packet(None).unwrap();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
        d.flush();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        // open with too-small extradata -> EINVAL
        let mut par2 = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RV30);
        par2.width = 16;
        par2.height = 16;
        let mut d2 = Rv30Decoder::new();
        assert_eq!(d2.open(&par2).unwrap_err(), -22);
    }

    /// Build a 1-row picture with the given plane bytes and per-MB tables.
    #[allow(
        clippy::too_many_arguments,
        clippy::field_reassign_with_default,
        clippy::needless_pass_by_value
    )]
    fn loop_filter_ctx(
        mb_w: i32,
        mb_h: i32,
        linesize: isize,
        uvlinesize: isize,
        mb_types: Vec<u32>,
        qscales: Vec<i8>,
        deblock: Vec<u16>,
        cbp: Vec<u8>,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    ) -> RV34DecContext {
        let mb_stride = mb_w + 1;
        let n = (mb_stride * mb_h) as usize;
        assert_eq!(mb_types.len(), n);
        assert_eq!(qscales.len(), n);
        assert_eq!(deblock.len(), n);
        assert_eq!(cbp.len(), n);
        let mut pic = crate::mpegvideo_dec::MPVPicture::default();
        pic.mb_type_base = mb_types;
        pic.mb_type = 0;
        pic.qscale_table_base = qscales;
        pic.qscale_table = 0;
        pic.f.buf[0] = Some(AVBuffer::from_bytes(&y));
        pic.f.buf[1] = Some(AVBuffer::from_bytes(&u));
        pic.f.buf[2] = Some(AVBuffer::from_bytes(&v));
        pic.f.data_offset = [0; 8];
        pic.f.linesize = [
            linesize as i32,
            uvlinesize as i32,
            uvlinesize as i32,
            0, 0, 0, 0, 0,
        ];
        let pic_ref: PicRef = Rc::new(RefCell::new(pic));
        let mut s = MpegEncContext::new(Rc::new(RefCell::new(avctx_with(&[], 16, 16))));
        s.mb_width = mb_w;
        s.mb_height = mb_h;
        s.mb_stride = mb_stride;
        s.linesize = linesize;
        s.uvlinesize = uvlinesize;
        s.cur_pic.ptr = Some(pic_ref);
        let mut r = RV34DecContext::new(s);
        r.deblock_coefs = deblock;
        r.cbp_chroma = cbp;
        r
    }

    #[test]
    fn loop_filter_intra_forces_full_deblock() {
        // 1x1 MB frame, intra MB type: deblock_coefs becomes 0xFFFF and
        // cbp_chroma 0xFF regardless of the input tables.
        let mut r = loop_filter_ctx(
            1,
            1,
            16,
            8,
            vec![1, 0],       // MB_TYPE_INTRA4x4 (mb_stride = 2)
            vec![10, 0],
            vec![0x1234, 0],
            vec![0x00, 0],
            vec![0u8; 16 * 32],
            vec![0u8; 8 * 16],
            vec![0u8; 8 * 16],
        );
        rv30_loop_filter(&mut r, 0);
        assert_eq!(r.deblock_coefs[0], 0xFFFF);
        assert_eq!(r.cbp_chroma[0], 0xFF);
    }

    #[test]
    fn loop_filter_weak_edge_matches_c_formula() {
        // 2x1 MBs, qscale 12 (lim 1), deblock bit 0 set on MB 1 only.
        // The vertical edge between MB0 and MB1 (column 16) is filtered.
        let mut y = vec![100u8; 32 * 32];
        y[14] = 90;
        y[17] = 110;
        let mut r = loop_filter_ctx(
            2,
            1,
            32,
            16,
            vec![0, 0, 0],
            vec![12, 12, 12],
            vec![0, 1, 0],
            vec![0, 0, 0],
            y,
            vec![100u8; 16 * 16],
            vec![100u8; 16 * 16],
        );
        rv30_loop_filter(&mut r, 0);
        let out = {
            let p = r.s.cur_pic.ptr.as_ref().unwrap().borrow();
            p.f.buf[0].as_ref().unwrap().as_slice().to_vec()
        };
        // diff = ((y[14]-y[17]) - (y[15]-y[16])*4)>>3
        //      = ((90-110) - (100-100)*4)>>3 = -20>>3 = -3 -> clip -1
        // y[15] = clip(100 + (-1)) = 99 ; y[16] = clip(100 - (-1)) = 101
        assert_eq!(out[15], 99);
        assert_eq!(out[16], 101);
        // untouched pixels stay
        assert_eq!(out[14], 90);
        assert_eq!(out[17], 110);
    }

    #[test]
    fn loop_filter_horizontal_chroma_full_byte_quirk() {
        // Upstream's horizontal-chroma pass tests the FULL cbp_chroma byte
        // for the first branch (not the k-nibble).  With cbp_chroma = 0x04
        // (bit 2, low nibble) the k=1 (V-plane) pass has cur_cbp == 0 yet
        // still fires via full_cbp & (1<<2) -- the quirk.
        //
        // 1x1 MB, qscale 12 (lim 1), row 0.  Horizontal chroma for k=1,
        // j=4, i=0 sits at c = mb_x*8 + (row*8+j)*uvlinesize (NO +4 term in
        // the horizontal pass) = 0 + 4*16 = 64; the weak filter
        // (step=16, stride=1) reads v[32], v[48], v[64], v[80] and writes
        // v[48], v[64].
        let mut v = vec![100u8; 16 * 16];
        v[32] = 100;
        v[48] = 100;
        v[64] = 100;
        v[80] = 120;
        let mut r = loop_filter_ctx(
            1,
            1,
            16,
            16,
            vec![0, 0],
            vec![12, 0],
            vec![0, 0],
            vec![0x04, 0],
            vec![0u8; 16 * 32],
            vec![100u8; 16 * 16],
            v,
        );
        rv30_loop_filter(&mut r, 0);
        let out = {
            let p = r.s.cur_pic.ptr.as_ref().unwrap().borrow();
            p.f.buf[2].as_ref().unwrap().as_slice().to_vec()
        };
        // iter0: diff = ((100-120) - (100-100)*4)>>3 = -20>>3 = -3 -> clip -1
        //   v[48] = clip(100-1) = 99 ; v[64] = clip(100+1) = 101
        // iters 1..3 read all-100 neighbourhoods -> diff 0, no change.
        assert_eq!(out[48], 99);
        assert_eq!(out[64], 101);
        assert_eq!(out[32], 100);
        assert_eq!(out[80], 120);
    }
}
